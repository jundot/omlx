"""LoRA adapters: PEFT and mlx formats, refusals and compatibility."""

import json
import os

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from omlx.cache.paged_ssd_cache import numerics_revision_for_model  # noqa: E402
from omlx.lora_adapters import (  # noqa: E402
    AdapterError,
    LoRALinear,
    MultiLoRALinear,
    adapter_info,
    apply_adapter,
    apply_adapter_set,
    compatibility_problem,
    set_adapter,
)
from omlx.patches.inkling2.model import Inkling2Attention, TextArgs  # noqa: E402

DIMS, HIDDEN, RANK = 64, 128, 4


class _Attn(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(DIMS, DIMS, bias=False)


class _MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.down_proj = nn.QuantizedLinear(HIDDEN, DIMS, bias=False)
        self.gate = nn.Linear(DIMS, 8, bias=False)  # A MoE router


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = _Attn()
        self.mlp = _MLP()


class _Inner(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [_Layer(), _Layer()]


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = _Inner()
        self.set_dtype(mx.bfloat16)

    @property
    def layers(self):
        return self.model.layers


def _factors():
    mx.random.seed(0)
    return {
        "layers.1.self_attn.q_proj": (
            mx.random.normal((RANK, DIMS)) * 0.1,
            mx.random.normal((DIMS, RANK)) * 0.1,
        ),
        "layers.0.mlp.down_proj": (
            mx.random.normal((RANK, HIDDEN)) * 0.1,
            mx.random.normal((DIMS, RANK)) * 0.1,
        ),
    }


def _write(path, fmt, factors, *, prefix="model.", **config):
    """Write factors given as PEFT [r, in] / [out, r] in the requested format."""
    path.mkdir()
    if fmt == "peft":
        tensors = {}
        for name, (a, b) in factors.items():
            key = f"base_model.model.{prefix}{name}"
            tensors[f"{key}.lora_A.weight"] = a
            tensors[f"{key}.lora_B.weight"] = b
        weights = "adapter_model.safetensors"
        config = {"peft_type": "LORA", "r": RANK, "lora_alpha": 8, **config}
    else:
        tensors = {}
        for name, (a, b) in factors.items():
            tensors[f"{prefix}{name}.lora_a"] = a.T
            tensors[f"{prefix}{name}.lora_b"] = b.T
        weights = "adapters.safetensors"
        params = {"rank": RANK, "scale": 0.5, "dropout": 0.0}
        config = {"fine_tune_type": "lora", "lora_parameters": params, **config}
    (path / "adapter_config.json").write_text(json.dumps(config))
    mx.save_safetensors(str(path / weights), tensors)
    return path


def _rel(a, b):
    a, b = a.astype(mx.float32), b.astype(mx.float32)
    return (mx.abs(a - b).max() / mx.abs(b).max()).item()


def test_multi_lora_selects_active_adapter():
    # The wrapper holds N (a, b) pairs with the scale already folded into b.
    mx.random.seed(1)
    base = nn.Linear(DIMS, DIMS, bias=False)
    pairs = {
        "one": (
            mx.random.normal((RANK, DIMS)).astype(mx.bfloat16),
            mx.random.normal((RANK, DIMS)).astype(mx.bfloat16),
        ),
        "two": (
            mx.random.normal((RANK, DIMS)).astype(mx.bfloat16),
            mx.random.normal((RANK, DIMS)).astype(mx.bfloat16),
        ),
    }
    m = MultiLoRALinear(base, pairs)
    x = mx.random.normal((2, DIMS)).astype(mx.bfloat16)
    y = base(x)
    mx.eval(y)
    assert m.active is None
    assert _rel(m(x), y) < 1e-5  # no active name: the plain base
    m.active = "one"
    assert _rel(m(x), y + (x @ pairs["one"][0].T) @ pairs["one"][1]) < 0.02
    m.active = "two"
    assert _rel(m(x), y + (x @ pairs["two"][0].T) @ pairs["two"][1]) < 0.02


def test_apply_adapter_set_wraps_targets_once(tmp_path):
    # Adapter "one" touches q_proj and down_proj; "two" touches only q_proj.
    all_targets = _factors()
    mx.random.seed(2)
    q_only = {
        "layers.1.self_attn.q_proj": (
            mx.random.normal((RANK, DIMS)) * 0.1,
            mx.random.normal((DIMS, RANK)) * 0.1,
        )
    }
    pa = _write(tmp_path / "one", "peft", all_targets, alpha_pattern={"down_proj": 4})
    pb = _write(tmp_path / "two", "peft", q_only)
    model = _Model()
    scales = {"one": (2.0, 1.0), "two": (2.0,)}
    x = mx.random.normal((1, 3, DIMS)).astype(mx.bfloat16)
    h = mx.random.normal((1, 3, HIDDEN)).astype(mx.bfloat16)

    assert apply_adapter_set(model, {"one": pa, "two": pb}) == 2
    q = model.layers[1].self_attn.q_proj
    down = model.layers[0].mlp.down_proj
    assert isinstance(q, MultiLoRALinear)  # both adapters hit it
    assert isinstance(down, MultiLoRALinear)  # "two" skips it: None pair
    assert set(q.adapters) == {"one", "two"}

    (qa, qb) = q_only["layers.1.self_attn.q_proj"]
    (da, db) = all_targets["layers.0.mlp.down_proj"]
    (oa, ob) = all_targets["layers.1.self_attn.q_proj"]
    assert _rel(q(x), model.layers[1].self_attn.q_proj.base(x)) < 1e-5
    set_adapter(model, "one")
    assert _rel(q(x), q.base(x) + scales["one"][0] * (x @ oa.T) @ ob.T) < 0.02
    # "one" alone targets down_proj: live under "one", silent under "two".
    assert _rel(down(h), down.base(h) + scales["one"][1] * (h @ da.T) @ db.T) < 0.02
    set_adapter(model, "two")
    assert _rel(q(x), q.base(x) + scales["two"][0] * (x @ qa.T) @ qb.T) < 0.02
    assert _rel(down(h), down.base(h)) < 1e-5
    assert numerics_revision_for_model(model).startswith("lora-")


def test_apply_adapter_set_refuses_atomically(tmp_path):
    pa = _write(tmp_path / "good", "peft", _factors())
    bad = _write(tmp_path / "bad", "peft", _factors())
    cfg = json.loads((bad / "adapter_config.json").read_text())
    cfg["use_dora"] = True  # refused by _PEFT_UNSUPPORTED
    (bad / "adapter_config.json").write_text(json.dumps(cfg))
    model = _Model()
    with pytest.raises(AdapterError):
        apply_adapter_set(model, {"good": pa, "bad": bad})
    assert isinstance(model.layers[1].self_attn.q_proj, nn.Linear)  # untouched


def test_unknown_adapter_on_base_or_static_model(tmp_path):
    model = _Model()
    with pytest.raises(AdapterError, match="no adapter named 'tone'"):
        set_adapter(model, "tone")

    path = _write(tmp_path / "static", "peft", _factors())
    apply_adapter_set(model, {"default": path})
    assert set_adapter(model, "default") == 0
    with pytest.raises(AdapterError, match="no adapter named 'tone'"):
        set_adapter(model, "tone")


def test_set_adapter_switches_every_wrapper(tmp_path):
    all_targets = _factors()
    mx.random.seed(2)
    q_only = {
        "layers.1.self_attn.q_proj": (
            mx.random.normal((RANK, DIMS)) * 0.1,
            mx.random.normal((DIMS, RANK)) * 0.1,
        )
    }
    pa = _write(tmp_path / "one", "peft", all_targets, alpha_pattern={"down_proj": 4})
    pb = _write(tmp_path / "two", "peft", q_only)
    model = _Model()
    apply_adapter_set(model, {"one": pa, "two": pb})
    x = mx.random.normal((1, DIMS)).astype(mx.bfloat16)

    q = model.layers[1].self_attn.q_proj
    # The single-adapter down_proj has no switch knob; the set does.
    assert set_adapter(model, "two") == 2
    assert q.active == "two"
    assert set_adapter(model, "one") == 2
    assert q.active == "one"
    assert set_adapter(model, None) == 2
    assert q.active is None
    with pytest.raises(AdapterError):
        set_adapter(model, "nope")


@pytest.mark.parametrize("fmt", ["peft", "mlx"])
def test_adapter_adds_the_scaled_update(tmp_path, fmt):
    # PEFT: alpha / r = 2, and alpha_pattern gives down_proj 4 / r = 1.
    factors = _factors()
    path = _write(tmp_path / "a", fmt, factors, alpha_pattern={"down_proj": 4})
    scales = {"peft": (2.0, 1.0), "mlx": (0.5, 0.5)}[fmt]
    model = _Model()
    q = model.layers[1].self_attn.q_proj
    down = model.layers[0].mlp.down_proj
    x = mx.random.normal((1, 3, DIMS)).astype(mx.bfloat16)
    h = mx.random.normal((1, 3, HIDDEN)).astype(mx.bfloat16)
    (qa, qb), (da, db) = factors.values()
    want_q = q(x) + scales[0] * (x @ qa.T) @ qb.T
    want_down = down(h) + scales[1] * (h @ da.T) @ db.T

    assert apply_adapter(model, path) == 2
    assert isinstance(model.layers[1].self_attn.q_proj, LoRALinear)
    assert model.layers[1].self_attn.q_proj.lora_a.dtype == mx.bfloat16
    assert _rel(model.layers[1].self_attn.q_proj(x), want_q) < 0.02
    assert _rel(model.layers[0].mlp.down_proj(h), want_down) < 0.02
    # The SSD cache must not reuse KV computed without this adapter.
    assert numerics_revision_for_model(model).startswith("lora-")


def test_refused_adapter_leaves_the_model_unchanged(tmp_path):
    factors = _factors()
    a, b = factors["layers.0.mlp.down_proj"]
    factors["layers.0.mlp.down_proj"] = (a[:, :96], b)
    model = _Model()

    with pytest.raises(AdapterError, match=r"layers.0.mlp.down_proj is 128 -> 64"):
        apply_adapter(model, _write(tmp_path / "a", "peft", factors))
    # Decode paths read router weights directly, so a wrapper would break them.
    router = {"layers.0.mlp.gate": (a[:, :DIMS], b[:8])}
    with pytest.raises(AdapterError, match="MoE router"):
        apply_adapter(model, _write(tmp_path / "b", "peft", router))
    assert isinstance(model.layers[1].self_attn.q_proj, nn.Linear)
    assert numerics_revision_for_model(model) is None


def test_adapter_info_and_compatibility(tmp_path):
    info = adapter_info(
        _write(tmp_path / "a", "peft", _factors(), base_model_name_or_path="org/base")
    )
    assert (info.format, info.base_model, info.rank, info.num_layers) == (
        "peft",
        "org/base",
        RANK,
        2,
    )
    assert info.targets == ("down_proj", "q_proj")
    assert info.resident_bytes == 2 * RANK * (2 * DIMS + HIDDEN + DIMS)
    assert info.problem is None
    assert (
        compatibility_problem(info, {"num_hidden_layers": 2, "hidden_size": DIMS})
        is None
    )
    assert "has 1" in compatibility_problem(
        info, {"text_config": {"num_hidden_layers": 1, "hidden_size": DIMS}}
    )
    assert "width 32" in compatibility_problem(
        info, {"num_hidden_layers": 2, "hidden_size": 32}
    )
    assert "does not describe" in compatibility_problem(info, {})
    # A malformed header is a problem to show, not an error for the listing.
    header = b'["not", "a", "dict"]'
    (tmp_path / "a" / "adapter_model.safetensors").write_bytes(
        len(header).to_bytes(8, "little") + header
    )
    assert "malformed" in adapter_info(tmp_path / "a").problem


@pytest.mark.parametrize(
    "config, extra, problem",
    [
        ({"use_dora": True}, None, "DoRA"),
        ({"modules_to_save": ["lm_head"]}, None, "modules_to_save"),
        ({"init_lora_weights": "pissa_niter_4"}, None, "residual base"),
        ({"loftq_config": {"loftq_bits": 4}}, None, "LoftQ"),
        ({}, "embed_tokens", "decoder layers"),
        ({}, "lm_head", "decoder layers"),
        ({}, "visual.layers.0.qkv", "decoder layers"),
    ],
)
def test_unsupported_adapters_report_why(tmp_path, config, extra, problem):
    factors = _factors()
    if extra:
        factors = {extra: factors["layers.1.self_attn.q_proj"]}
    info = adapter_info(_write(tmp_path / "a", "peft", factors, **config))
    assert problem in info.problem
    with pytest.raises(AdapterError):
        apply_adapter(_Model(), tmp_path / "a")


def test_lm_head_adapters_apply_only_to_qwen4(tmp_path):
    a = mx.random.normal((RANK, DIMS)) * 0.1
    b = mx.random.normal((HIDDEN, RANK)) * 0.1
    tmp_path.joinpath("adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": RANK, "lora_alpha": 8})
    )
    mx.save_safetensors(
        str(tmp_path / "adapter_model.safetensors"),
        {
            "base_model.model.lm_head.lora_A.weight": a,
            "base_model.model.lm_head.lora_B.weight": b,
        },
    )
    info = adapter_info(tmp_path)
    config = {"model_type": "qwen4_moe", "num_hidden_layers": 2, "hidden_size": DIMS}
    model = _Model()
    model.lm_head = nn.Linear(DIMS, HIDDEN, bias=False)
    x = mx.random.normal((1, 3, DIMS))
    want = model.lm_head(x) + 2.0 * (x @ a.T) @ b.T

    assert (info.targets, info.num_layers) == (("lm_head",), 0)
    assert compatibility_problem(info, config) is None
    tied = {**config, "tie_word_embeddings": True}
    assert "embeddings" in compatibility_problem(info, tied)
    assert "LM head" in compatibility_problem(info, {**config, "model_type": "llama"})
    with pytest.raises(AdapterError, match="LM head"):
        apply_adapter(model, tmp_path)
    model.model_type = "qwen4_moe_text"
    assert apply_adapter_set(model, {"default": tmp_path}) == 1
    assert set_adapter(model, "default") == 0
    assert _rel(model.lm_head(x), want) < 0.02
    assert numerics_revision_for_model(model) is None


def test_single_named_qwen4_head_keeps_decoder_cache_valid(tmp_path):
    pair = _factors()["layers.1.self_attn.q_proj"]
    path = _write(tmp_path / "head", "peft", {"lm_head": pair}, prefix="")
    model = _Model()
    model.model_type = "qwen4_moe_text"
    with pytest.raises(AdapterError, match="no projection lm_head"):
        apply_adapter_set(model, {"tone": path})

    model.lm_head = nn.Linear(DIMS, DIMS, bias=False)
    x = mx.random.normal((1, 3, DIMS))
    plain = model.lm_head(x)
    a, b = pair
    assert apply_adapter_set(model, {"tone": path}) == 1
    assert set_adapter(model, "tone") == 1
    assert _rel(model.lm_head(x), plain + 2 * (x @ a.T) @ b.T) < 0.02
    assert numerics_revision_for_model(model) is None
    assert set_adapter(model, None) == 1
    assert mx.array_equal(model.lm_head(x), plain).item()


def test_named_qwen4_head_can_share_a_model_with_decoder_adapters(tmp_path):
    factors = _factors()
    head = "language_model.lm_head"
    a, b = factors["layers.1.self_attn.q_proj"]
    head_path = _write(tmp_path / "head", "mlx", {head: (a, b)}, prefix="")
    model = nn.Module()
    lm = _Model()
    model.language_model = lm
    lm.model_type = "qwen4_exp_text"
    lm.lm_head = nn.Linear(DIMS, DIMS, bias=False)
    x = mx.random.normal((1, 3, DIMS)).astype(mx.bfloat16)
    plain = lm.lm_head(x)
    projected = lm.layers[1].self_attn.q_proj(x)

    decoder = _write(tmp_path / "decoder", "peft", factors)
    both = _write(tmp_path / "both", "peft", {**factors, head: (a, b)}, prefix="")
    adapters = {"head": head_path, "decoder": decoder, "both": both}
    assert apply_adapter_set(model, adapters) == 3
    revision = numerics_revision_for_model(model, include_active_adapter=False)
    assert revision.startswith("lora-set-")
    delta = (x @ a.T) @ b.T
    for name, head_scale, decoder_scale in (
        ("head", 0.5, 0),
        ("decoder", 0, 2),
        ("both", 2, 2),
        (None, 0, 0),
    ):
        assert set_adapter(model, name) == 3
        assert _rel(lm.lm_head(x), plain + head_scale * delta) < 0.02
        q = lm.layers[1].self_attn.q_proj
        assert _rel(q(x), projected + decoder_scale * delta) < 0.02
        assert (
            numerics_revision_for_model(model, include_active_adapter=False) == revision
        )


def test_qwen4_head_aliases_cannot_overwrite_each_other(tmp_path):
    pair = _factors()["layers.1.self_attn.q_proj"]
    targets = {"lm_head": pair, "language_model.lm_head": pair}
    path = _write(tmp_path / "duplicate", "peft", targets, prefix="")
    model = _Model()
    model.model_type = "qwen4_moe_text"
    model.lm_head = nn.Linear(DIMS, DIMS, bias=False)
    head = model.lm_head
    with pytest.raises(AdapterError, match="duplicate"):
        apply_adapter_set(model, {"tone": path})
    assert model.lm_head is head


_INKLING_ARGS = TextArgs(
    hidden_size=32,
    num_attention_heads=2,
    num_key_value_heads=1,
    head_dim=32,
    swa_num_attention_heads=2,
    swa_num_key_value_heads=1,
    swa_head_dim=32,
    d_rel=2,
    sconv_kernel_size=2,
)


class _InklingModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [nn.Module(), nn.Module()]
        self.layers[0].attn = Inkling2Attention(_INKLING_ARGS, 0)
        self.layers[1].attn = Inkling2Attention(_INKLING_ARGS, 5)


def _project(attn, xq, xk=None, xv=None):
    state = mx.zeros((1, 1, attn.dkv))
    return attn.project(xq, xk, xv, state, state, None)


def _inkling_key(layer, segment):
    return f"language_model.layers.{layer}.self_attn.{segment}.linear"


def test_single_named_adapter_switches_between_base_and_static_outputs(tmp_path):
    factors = {
        _inkling_key(0, "k_proj"): (mx.ones((RANK, 32)), mx.ones((32, RANK))),
        _inkling_key(0, "o_proj"): (mx.ones((RANK, 64)), mx.ones((32, RANK))),
    }
    path = _write(tmp_path / "adapter", "peft", factors)
    model = _InklingModel()
    static = _InklingModel()
    static.update(model.parameters())
    x = mx.ones((1, 3, 32))
    heads = mx.ones((1, 3, 64))

    def outputs(attn):
        return _project(attn, x)[1], attn.o_proj(heads)

    attn = model.layers[0].attn
    base = outputs(attn)
    apply_adapter_set(static, {"default": path})
    adapted = outputs(static.layers[0].attn)
    assert isinstance(static.layers[0].attn.o_proj, LoRALinear)
    assert all(not mx.array_equal(a, b) for a, b in zip(base, adapted, strict=True))

    apply_adapter_set(model, {"tone": path})
    for expected, name in ((base, None), (adapted, "tone"), (base, None)):
        set_adapter(model, name)
        for actual, wanted in zip(outputs(attn), expected, strict=True):
            assert mx.array_equal(actual, wanted)


def test_inkling_looped_inputs_select_sidecar_with_another_fused_adapter(tmp_path):
    model = _InklingModel()
    static = _InklingModel()
    static.update(model.parameters())
    attn = model.layers[0].attn
    width = attn.in_proj.weight.shape[0]
    fused = {
        "language_model.layers.0.attn.in_proj": (
            mx.ones((RANK, 32)),
            mx.ones((width, RANK)),
        )
    }
    segment = {_inkling_key(0, "k_proj"): (mx.ones((RANK, 32)), mx.ones((32, RANK)))}
    path = _write(tmp_path / "segment", "peft", segment)
    apply_adapter(static, path)
    other = _write(tmp_path / "fused", "peft", fused)
    apply_adapter_set(model, {"fused": other, "segment": path})
    set_adapter(model, "segment")

    x = mx.ones((1, 3, 32))
    expected = _project(static.layers[0].attn, x, 2 * x, 3 * x)[1]
    assert mx.allclose(_project(attn, x, 2 * x, 3 * x)[1], expected, atol=1e-4)


def test_inkling_adapter_matches_merged_weights(tmp_path):
    mx.random.seed(1)
    shapes = {"q_proj": (32, 64), "k_proj": (32, 32), "v_proj": (32, 32)}
    shapes["o_proj"] = (64, 32)
    factors = {
        (layer, segment): (
            mx.random.normal((RANK, in_dims)) * 0.1,
            mx.random.normal((out_dims, RANK)) * 0.1,
        )
        for layer in (0, 1)
        for segment, (in_dims, out_dims) in shapes.items()
    }
    model = _InklingModel()
    merged = _InklingModel()
    merged.update(model.parameters())
    rows = {"q_proj": 0, "k_proj": 64, "v_proj": 96}
    for (layer, segment), (a, b) in factors.items():
        attn = merged.layers[layer].attn
        if segment == "o_proj":
            linear, start = attn.o_proj, 0
        elif attn.sliding:
            linear, start = attn.in_proj, rows[segment]
        else:
            linear, start = getattr(attn, segment), 0
        end = start + b.shape[0]
        w = linear.weight
        linear.weight = mx.concatenate([w[:start], w[start:end] + 2 * b @ a, w[end:]])
    path = _write(
        tmp_path / "a",
        "peft",
        {_inkling_key(*target): pair for target, pair in factors.items()},
    )

    assert adapter_info(path).targets == ("k_proj", "o_proj", "q_proj", "v_proj")
    assert apply_adapter(model, path) == 8
    xq, xk, xv = (mx.random.normal((1, 3, 32)) for _ in range(3))
    heads = mx.random.normal((1, 3, 64))
    for layer, inputs in (
        (0, (xq,)),
        (0, (xq, xk, xv)),
        (1, (xq, xk, xv)),
    ):
        got = _project(model.layers[layer].attn, *inputs)
        want = _project(merged.layers[layer].attn, *inputs)
        for g, w in zip(got, want, strict=True):
            assert mx.allclose(g, w, atol=1e-4)
        assert mx.allclose(
            model.layers[layer].attn.o_proj(heads),
            merged.layers[layer].attn.o_proj(heads),
            atol=1e-4,
        )


def test_inkling_adapter_on_quantized_fused_projection(tmp_path):
    model = _InklingModel()
    attn = model.layers[0].attn
    nn.quantize(attn, group_size=32, bits=4)
    x = mx.random.normal((1, 3, 32))
    before = _project(attn, x)
    factors = {_inkling_key(0, "k_proj"): (mx.ones((RANK, 32)), mx.ones((32, RANK)))}

    assert apply_adapter(model, _write(tmp_path / "a", "peft", factors)) == 1
    after = _project(attn, x)
    assert not mx.allclose(after[1], before[1])
    for index in (0, 2, 3, 4, 5):
        assert mx.array_equal(after[index], before[index])
    assert numerics_revision_for_model(model).startswith("lora-")


def test_refused_inkling_adapter_leaves_the_model_unchanged(tmp_path):
    model = _InklingModel()
    attn = model.layers[0].attn
    x = mx.random.normal((1, 3, 32))
    before = _project(attn, x)
    wide = {_inkling_key(0, "k_proj"): (mx.ones((RANK, 32)), mx.ones((33, RANK)))}

    with pytest.raises(AdapterError, match="is 32 -> 32; the adapter expects 32 -> 33"):
        apply_adapter(model, _write(tmp_path / "a", "peft", wide))
    width = attn.in_proj.weight.shape[0]
    mixed = {
        _inkling_key(0, "k_proj"): (mx.ones((RANK, 32)), mx.ones((32, RANK))),
        "language_model.layers.0.attn.in_proj": (
            mx.ones((RANK, 32)),
            mx.ones((width, RANK)),
        ),
    }
    with pytest.raises(AdapterError, match="cannot combine"):
        apply_adapter(model, _write(tmp_path / "b", "peft", mixed))
    assert isinstance(attn.in_proj, nn.Linear)
    assert numerics_revision_for_model(model) is None
    for got, want in zip(_project(attn, x), before, strict=True):
        assert mx.array_equal(got, want)


def test_cache_revision_tracks_named_set_across_switches_and_replacement(tmp_path):
    factors = _factors()
    path = _write(tmp_path / "first", "peft", factors)
    changed = {key: (a, -b) for key, (a, b) in factors.items()}
    replacement = _write(tmp_path / "second", "peft", changed)
    # Checkpoints unpacked from an archive can share a size and timestamp.
    for folder in (path, replacement):
        os.utime(folder / "adapter_model.safetensors", (1000, 1000))
    static, named, replaced = _Model(), _Model(), _Model()
    apply_adapter(static, path)
    apply_adapter_set(named, {"tone": path})
    apply_adapter_set(replaced, {"tone": replacement})

    revision = numerics_revision_for_model(named, include_active_adapter=False)
    assert revision != numerics_revision_for_model(static, include_active_adapter=False)
    assert revision != numerics_revision_for_model(replaced, include_active_adapter=False)
    set_adapter(named, "tone")
    assert numerics_revision_for_model(named, include_active_adapter=False) == revision


def test_numerics_revision_tracks_active_adapter(tmp_path):
    # The SSD cache must not reuse KV computed under another adapter.
    all_targets = _factors()
    pa = _write(tmp_path / "one", "peft", all_targets, alpha_pattern={"down_proj": 4})
    pb = _write(tmp_path / "two", "peft", all_targets)
    model = _Model()
    apply_adapter_set(model, {"one": pa, "two": pb})
    set_adapter(model, "one")
    one = numerics_revision_for_model(model)
    set_adapter(model, "two")
    two = numerics_revision_for_model(model)
    set_adapter(model, None)
    plain = numerics_revision_for_model(model)
    assert one != two != plain != one
    assert all(r.startswith("lora-") for r in (one, two, plain))
