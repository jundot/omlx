"""LoRA adapters: PEFT and mlx formats, refusals and compatibility."""

import json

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


def _write(path, fmt, factors, **config):
    """Write factors given as PEFT [r, in] / [out, r] in the requested format."""
    path.mkdir()
    if fmt == "peft":
        tensors = {}
        for name, (a, b) in factors.items():
            key = f"base_model.model.model.{name}"
            tensors[f"{key}.lora_A.weight"] = a
            tensors[f"{key}.lora_B.weight"] = b
        weights = "adapter_model.safetensors"
        config = {"peft_type": "LORA", "r": RANK, "lora_alpha": 8, **config}
    else:
        tensors = {}
        for name, (a, b) in factors.items():
            tensors[f"model.{name}.lora_a"] = a.T
            tensors[f"model.{name}.lora_b"] = b.T
        weights = "adapters.safetensors"
        params = {"rank": RANK, "scale": 0.5, "dropout": 0.0}
        config = {"fine_tune_type": "lora", "lora_parameters": params, **config}
    (path / "adapter_config.json").write_text(json.dumps(config))
    mx.save_safetensors(str(path / weights), tensors)
    return path


def _rel(a, b):
    a, b = a.astype(mx.float32), b.astype(mx.float32)
    return (mx.abs(a - b).max() / mx.abs(b).max()).item()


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


def test_adapter_set_switches_adapters_and_leaves_out_a_refused_one(tmp_path):
    factors = _factors()
    (qa, qb), (da, db) = factors.values()
    one = str(_write(tmp_path / "one", "peft", factors))
    q_only = {"layers.1.self_attn.q_proj": (-qa, qb)}
    two = str(_write(tmp_path / "two", "peft", q_only))
    bad = _write(tmp_path / "bad", "peft", factors) / "adapter_model.safetensors"
    bad.write_bytes(bad.read_bytes()[:-8])
    bad = str(bad.parent)
    model = _Model()
    x = mx.random.normal((1, 3, DIMS)).astype(mx.bfloat16)
    h = mx.random.normal((1, 3, HIDDEN)).astype(mx.bfloat16)
    q_plain = model.layers[1].self_attn.q_proj(x)
    down_plain = model.layers[0].mlp.down_proj(h)

    wrappers, errors = apply_adapter_set(model, [None, bad, one, two])
    assert list(errors) == [bad] and "Cannot read" in errors[bad]
    q, down = model.layers[1].self_attn.q_proj, model.layers[0].mlp.down_proj
    assert isinstance(q, MultiLoRALinear) and set(q.adapters) == {one, two}
    revision = numerics_revision_for_model(model)
    assert revision.startswith("lora-")
    for adapter, q_scale, down_scale in ((one, 2, 2), (two, -2, 0), (None, 0, 0)):
        set_adapter(wrappers, adapter)
        assert _rel(q(x), q_plain + q_scale * (x @ qa.T) @ qb.T) < 0.02
        assert _rel(down(h), down_plain + down_scale * (h @ da.T) @ db.T) < 0.02
        assert numerics_revision_for_model(model) == revision
    with pytest.raises(AdapterError, match="not loaded"):
        set_adapter(wrappers, bad)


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

    assert compatibility_problem(info, config) is None
    tied = {**config, "tie_word_embeddings": True}
    assert "embeddings" in compatibility_problem(info, tied)
    assert "LM head" in compatibility_problem(info, {**config, "model_type": "llama"})
    with pytest.raises(AdapterError, match="LM head"):
        apply_adapter(model, tmp_path)
    model.model_type = "qwen4_moe_text"
    assert apply_adapter(model, tmp_path) == 1
    assert _rel(model.lm_head(x), want) < 0.02
    assert numerics_revision_for_model(model) is None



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


def test_inkling_sidecar_applies_beside_another_adapters_in_proj(tmp_path):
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
    path = str(_write(tmp_path / "segment", "peft", segment))
    apply_adapter(static, path)
    other = str(_write(tmp_path / "fused", "peft", fused))
    wrappers, _ = apply_adapter_set(model, [other, path])
    set_adapter(wrappers, path)

    x = mx.ones((1, 3, 32))
    expected = _project(static.layers[0].attn, x, 2 * x, 3 * x)[1]
    assert mx.allclose(_project(attn, x, 2 * x, 3 * x)[1], expected, atol=1e-4)


def test_release_wrapped_replans_v41_fused_forwards():
    """A wrapped projection drops the fused plans cached on the V4.1 model."""
    from omlx.oqh.runtime import release_wrapped
    from omlx.patches.deepseek_v41 import decode_fused
    from omlx.patches.deepseek_v41.language import LanguageModel
    from tests.test_deepseek_v41 import tiny

    model = LanguageModel(tiny())
    block = model.layers[0]
    block._fused_decode_ok = True
    block.ffn._trellis_block = True
    model._fused_stages = True
    assert decode_fused.supported(block, model._config) is True
    assert block.ffn.trellis_block() is not None
    assert model._stages_decode_fused() is True

    release_wrapped(model)

    assert decode_fused.supported(block, model._config) is False
    assert block.ffn.trellis_block() is None
    assert model._stages_decode_fused() is False


def test_wrapped_wo_a_keeps_the_v41_unfused_decode():
    from types import SimpleNamespace

    from omlx.patches.deepseek_v41 import decode_fused

    base = nn.Linear(32, 32, bias=False)
    att = SimpleNamespace(
        wo_a=LoRALinear(base, mx.zeros((RANK, 32)), mx.zeros((32, RANK)))
    )
    assert decode_fused._woa_mxfp8(att) is None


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


@pytest.mark.parametrize(
    ("fmt", "name", "a_shape", "b_shape", "problem"),
    [
        ("mlx", "attn.wo_b", (1, 1, 32), (32, 1), "two 2-dimensional"),
        ("peft", "attn.wo_b", (1, 32), (1, 32, 1), "two 2-dimensional"),
        ("peft", "ffn.experts.w2", (4, 1, 32), (32, 1), "two 3-dimensional"),
        ("mlx", "ffn.experts.w2", (4, 1, 32), (1, 32, 1), "needs PEFT"),
        ("peft", "ffn.experts.w2", (4, 1, 32), (4, 32, 1), "one shared B"),
        ("peft", "ffn.experts.w2", (3, 1, 32), (1, 32, 1), "expected 1 or 4"),
    ],
)
def test_v41_rejects_malformed_expert_and_projection_factors(
    tmp_path, fmt, name, a_shape, b_shape, problem
):
    from omlx.lora_deltas import expert_delta
    from tests.test_deepseek_v41 import LanguageModel, tiny

    model = LanguageModel(tiny())
    layer = model.layers[0]
    wo_b = layer.attn.wo_b
    factors = {"layers.0.attn.wo_b": (mx.ones((1, 32)), mx.ones((32, 1)))}
    factors[f"layers.0.{name}"] = (mx.ones(a_shape), mx.ones(b_shape))
    path = _write(tmp_path / "adapter", fmt, factors)

    with pytest.raises(AdapterError, match=problem):
        apply_adapter(model, path)
    assert layer.attn.wo_b is wo_b
    assert not getattr(wo_b, "_omlx_proj_delta_reader", False)
    assert expert_delta(layer.ffn) is None
    assert numerics_revision_for_model(model) is None


@pytest.mark.parametrize("quantized", [False, True])
def test_v41_packed_gate_up_broadcasts_against_routed_geometry(tmp_path, quantized):
    from omlx.lora_deltas import expert_delta
    from omlx.patches.deepseek_v41.quantization import QuantizedProjection
    from tests.test_deepseek_v41 import LanguageModel, tiny

    model = LanguageModel(tiny(moe_inter_dim=64))
    moe = model.layers[0].ffn
    moe.shared_experts.w1 = nn.Linear(32, 32, bias=False)
    if quantized:
        for name in ("w1", "w3"):
            weight, scales = mx.quantize(
                moe.experts[name].weight.astype(mx.bfloat16),
                group_size=32,
                bits=4,
                mode="mxfp4",
            )
            setattr(moe.experts, name, QuantizedProjection(weight, scales, 4, "mxfp4"))

    path = _write(
        tmp_path / "adapter",
        "peft",
        {
            "layers.0.ffn.experts.w1": (
                mx.ones((1, 1, 32)),
                mx.ones((1, 64, 1)),
            ),
            "layers.0.ffn.experts.w3": (
                mx.arange(1, 5).reshape(4, 1, 1) * mx.ones((1, 1, 32)),
                2 * mx.ones((1, 64, 1)),
            ),
        },
        r=1,
        lora_alpha=1,
    )

    assert apply_adapter(model, path) == 1
    delta = expert_delta(moe.experts)
    x = mx.ones((1, 32))
    gate, up = delta.gate_up(x, mx.array([[3, 1]]))
    assert mx.array_equal(gate, mx.full((1, 2, 64), 32))
    assert mx.array_equal(
        up, mx.broadcast_to(mx.array([[[256], [128]]]), (1, 2, 64))
    )


def test_v41_trellis_packed_adapter_validates_and_broadcasts(tmp_path):
    import numpy as np

    from omlx.lora_deltas import expert_delta
    from omlx.oqh.trellis import TrellisExperts
    from tests.test_deepseek_v41 import LanguageModel, tiny
    from tests.test_oqh import _sign_bits, _trellis_experts

    model = LanguageModel(tiny(n_routed_experts=8))
    moe = model.layers[0].ffn
    rng = np.random.default_rng(5)
    weights = {}
    for name, n, signs in (
        ("gate_up_proj", 256, _sign_bits(rng, 128)),
        ("down_proj", 128, None),
    ):
        tensors, _ = _trellis_experts(rng, "t4", n, 128, signs)
        weights.update(
            {f"e.{name}.{key}": mx.array(value) for key, value in tensors.items()}
        )
    moe.experts = TrellisExperts(moe.experts, "e", weights)
    factors = {
        f"layers.0.ffn.experts.{name}": (mx.ones((1, 1, 128)), mx.ones((1, 128, 1)))
        for name in ("w1", "w3", "w2")
    }
    unequal = _write(
        tmp_path / "unequal",
        "peft",
        {
            **factors,
            "layers.0.ffn.experts.w2": (mx.ones((1, 2, 128)), mx.ones((1, 128, 2))),
        },
        alpha_pattern={"w2": 16},
    )
    with pytest.raises(AdapterError, match="gate/up and down expert deltas differ in rank"):
        apply_adapter(model, unequal)
    assert expert_delta(moe.experts) is None

    path = _write(tmp_path / "compatible", "peft", factors, r=1, lora_alpha=1)
    assert apply_adapter(model, path) == 1
    gate, up = expert_delta(moe.experts).gate_up(mx.ones((1, 128)), mx.array([[7]]))
    expected = mx.full((1, 1, 128), 128)
    assert mx.array_equal(gate, expected)
    assert mx.array_equal(up, expected)


def test_v41_expert_adapter_refused_for_per_request_switching(tmp_path):
    """Expert deltas are baked into the trellis kernel blocks, so there is
    nothing to flip per request; apply_adapter_set refuses such an adapter
    instead of silently ignoring its experts."""
    from omlx.lora_deltas import expert_delta
    from tests.test_deepseek_v41 import LanguageModel, tiny

    model = LanguageModel(tiny(moe_inter_dim=64))
    path = _write(
        tmp_path / "adapter",
        "peft",
        {
            "layers.0.ffn.experts.w1": (mx.ones((1, 1, 32)), mx.ones((1, 64, 1))),
            "layers.0.ffn.experts.w3": (mx.ones((1, 1, 32)), mx.ones((1, 64, 1))),
        },
        r=1,
        lora_alpha=1,
    )
    wrappers, errors = apply_adapter_set(model, [path])
    assert wrappers == []
    assert errors[path] == (
        "an adapter on routed experts cannot be switched per request; "
        "set it as the model's own lora_adapter"
    )
    assert expert_delta(model.layers[0].ffn.experts) is None


def test_v41_packed_expert_adapter_attaches_a_delta(tmp_path):
    """Packed expert tensors parse, and nothing is wrapped."""
    from omlx.lora_deltas import expert_delta
    from omlx.patches.deepseek_v41.loading import load as load_v41
    from tests.test_deepseek_v41 import write_checkpoint

    source, _ = write_checkpoint(tmp_path, vision=False)
    model, _ = load_v41(source)
    experts, hidden, inter, rank, layer = 4, 32, 32, 1, 0
    tensors = {}

    def put(name, a, b):
        key = f"base_model.model.language_model.layers.{layer}.{name}"
        tensors[f"{key}.lora_A.weight"] = a
        tensors[f"{key}.lora_B.weight"] = b

    mx.random.seed(2)
    put("ffn.experts.w1", mx.random.normal((1, rank, hidden)), mx.random.normal((experts, inter, rank)))
    put("ffn.experts.w3", mx.random.normal((1, rank, hidden)), mx.random.normal((experts, inter, rank)))
    put("ffn.experts.w2", mx.random.normal((experts, rank, inter)), mx.random.normal((1, hidden, rank)))
    put("ffn.shared_experts.down_proj", mx.random.normal((rank, inter)), mx.random.normal((hidden, rank)))
    put("attn.wo_b", mx.random.normal((rank, 32)), mx.random.normal((32, rank)))
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": rank, "lora_alpha": 1})
    )
    mx.save_safetensors(str(adapter / "adapter_model.safetensors"), tensors)

    moe = model.language_model.layers[layer].ffn
    before = model.language_model(mx.array([[3, 4, 5, 6]]), cache=model.language_model.make_cache())[0]
    assert apply_adapter(model, adapter) == 3
    delta = expert_delta(moe)
    assert delta is not None
    assert expert_delta(moe.experts) is delta
    assert delta.a_gu.shape == (2, rank, hidden)
    assert delta.b_gu.shape == (2, experts, inter, rank)
    assert delta.a_dn.shape == (experts, rank, inter)
    assert delta.b_dn.shape == (hidden, rank)
    after = model.language_model(mx.array([[3, 4, 5, 6]]), cache=model.language_model.make_cache())[0]
    mx.eval(before, after)
    assert mx.abs(after - before).max() > 0
    info = adapter_info(adapter)
    assert info is not None and info.problem is None
    assert 32 in info.dims
