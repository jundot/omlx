"""LoRA adapters: PEFT and mlx formats, refusals and compatibility."""

import json

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from omlx.cache.paged_ssd_cache import numerics_revision_for_model  # noqa: E402
from omlx.lora_adapters import (  # noqa: E402
    AdapterError,
    LoRALinear,
    _linear_dims,
    adapter_info,
    apply_adapter,
    apply_adapter_set,
    compatibility_problem,
)
from omlx.patches import mlx_vlm_glm5_next_compat  # noqa: E402
from omlx.patches.hy_v4.language import set_dspark_verify_armed  # noqa: E402
from omlx.patches.inkling2.model import Inkling2Attention, TextArgs  # noqa: E402
from omlx.patches.mlx_lm_mtp import cache_rollback  # noqa: E402
from omlx.patches.mlx_vlm_minimax_m3_compat import (  # noqa: E402
    apply_mlx_vlm_minimax_m3_compat_patch,
)
from tests import (  # noqa: E402
    test_dory2_patch,
    test_hy_v4,
    test_inkling_vlm_mtp,
    test_mistral_large5,
    test_mlx_vlm_glm5_next_compat,
    test_mlx_vlm_minimax_m3_compat,
    test_mlx_vlm_qwen4_exp_compat,
    test_raon1_mini_patch,
)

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

    switch, errors = apply_adapter_set(model, [None, bad, one, two])
    assert list(errors) == [bad] and "Cannot read" in errors[bad]
    revision = numerics_revision_for_model(model)
    assert revision.startswith("lora-")
    for adapter, q_scale, down_scale in ((one, 2, 2), (two, -2, 0), (None, 0, 0)):
        switch.select(adapter)
        q, down = model.layers[1].self_attn.q_proj, model.layers[0].mlp.down_proj
        assert _rel(q(x), q_plain + q_scale * (x @ qa.T) @ qb.T) < 0.02
        assert _rel(down(h), down_plain + down_scale * (h @ da.T) @ db.T) < 0.02
        assert numerics_revision_for_model(model) == revision
    with pytest.raises(AdapterError, match="not loaded"):
        switch.select(bad)


def test_adapter_set_keeps_the_projections_the_load_replaced(tmp_path):
    adapter = str(_write(tmp_path / "one", "peft", _factors()))
    model = _Model()
    switch, _ = apply_adapter_set(model, [None, adapter])
    mlp = model.layers[0].mlp
    packed = mlp.down_proj = nn.Linear(HIDDEN, DIMS, bias=False)
    switch.select(adapter)
    assert mlp.down_proj.base is packed
    switch.select(None)
    assert mlp.down_proj is packed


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


def test_compatibility_uses_declared_projection_widths(tmp_path):
    # Hyper-connected models run attention on the widened stream: a q/k/v-only
    # adapter never touches hidden_size but is still for this model.
    config = {
        "text_config": {
            "num_hidden_layers": 40,
            "hidden_size": 2048,
            "hc_count": 4,
            "head_dim": 256,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "moe_intermediate_size": 512,
        }
    }
    factors = {
        "layers.0.self_attn.q_proj": (
            mx.random.normal((RANK, 8192)) * 0.1,
            mx.random.normal((4096, RANK)) * 0.1,
        ),
        "layers.0.self_attn.k_proj": (
            mx.random.normal((RANK, 8192)) * 0.1,
            mx.random.normal((512, RANK)) * 0.1,
        ),
    }
    info = adapter_info(_write(tmp_path / "a", "peft", factors))
    assert info.problem is None
    assert compatibility_problem(info, config) is None
    # An adapter for a different model still shares no width with it.
    foreign = {
        "layers.0.self_attn.q_proj": (
            mx.random.normal((RANK, 96)) * 0.1,
            mx.random.normal((48, RANK)) * 0.1,
        ),
    }
    info = adapter_info(_write(tmp_path / "b", "peft", foreign))
    assert "width" in compatibility_problem(info, config)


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
    switch, _ = apply_adapter_set(model, [other, path])
    switch.select(path)

    x = mx.ones((1, 3, 32))
    expected = _project(static.layers[0].attn, x, 2 * x, 3 * x)[1]
    assert mx.allclose(_project(attn, x, 2 * x, 3 * x)[1], expected, atol=1e-4)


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


def _mistral():
    config = test_mistral_large5._tiny_config(pattern="M-ME")
    model = test_mistral_large5.Model(config)
    model.set_dtype(mx.bfloat16)
    model.eval()
    return model.language_model, [("layers.0.self_attn.o_proj", 32, 64)]


def _glm():
    mlx_vlm_glm5_next_compat.apply_mlx_vlm_glm5_next_compat_patch()
    from mlx_vlm.models.glm5_next.language import LanguageModel

    config = test_mlx_vlm_glm5_next_compat._tiny_config()
    return LanguageModel(config.text_config, config), [
        ("layers.0.mlp.down_proj", 64, 32)
    ]


def _glm_quantized():
    model, _ = _glm()
    model.set_dtype(mx.bfloat16)
    nn.quantize(
        model,
        32,
        4,
        class_predicate=lambda _, m: type(m) is nn.Linear and m.weight.shape[1] == 32,
    )
    return model, [
        ("layers.0.mlp.gate_proj", 32, 64),
        ("layers.0.self_attn.q_proj", 32, 64),
    ]


def _inkling():
    model = test_inkling_vlm_mtp._inkling2_tiny(**test_inkling_vlm_mtp._TINY_PLAIN)
    return model, [("layers.0.attn.o_proj", 128, 128)]


def _inkling_segment():
    targets = [
        (f"layers.0.self_attn.{name}.linear", 128, 64) for name in ("k_proj", "v_proj")
    ]
    return _inkling()[0], targets


def _qwen4_hyper_connection():
    config = test_mlx_vlm_qwen4_exp_compat._tiny_config()
    text = config.text_config
    text.linear_key_head_dim = text.linear_value_head_dim = 32
    from mlx_vlm.models.qwen4_exp import Model
    from mlx_vlm.models.qwen4_exp.language import compile_hyper_connections

    model = Model(config)
    model.set_dtype(mx.bfloat16)
    model.eval()
    compile_hyper_connections(model)
    name = "layers.0.attn_hyper_connection.input_mix_weight_down"
    return model.language_model, [(name, 64, 8)]


def _raon():
    raon = test_raon1_mini_patch._load_patch_module()
    args = raon.ModelArgs.from_dict(test_raon1_mini_patch._minimal_config())
    model = raon.Model(args)
    model.set_dtype(mx.bfloat16)
    nn.quantize(
        model,
        32,
        4,
        class_predicate=lambda _, m: type(m) is nn.Linear and m.weight.shape[1] == 64,
    )
    model.eval()
    return model, [("layers.0.mlp.gate_proj", 64, 64)]


def _kimi():
    from mlx_vlm.models.cache import ArraysCache
    from mlx_vlm.models.kimi_k3.config import TextConfig
    from mlx_vlm.models.kimi_k3.language import KimiK3DeltaAttention

    config = TextConfig(
        hidden_size=64,
        linear_attn_config={
            "num_heads": 2,
            "head_dim": 32,
            "short_conv_kernel_size": 4,
        },
    )

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = KimiK3DeltaAttention(config, 0)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [Layer()]
            self.embed = mx.random.normal((100, 64))

        def make_cache(self):
            return ArraysCache(size=2)

        def __call__(self, ids, cache):
            return self.layers[0].self_attn(self.embed[ids], cache=cache)

    model = Model()
    model.eval()
    return model, [("layers.0.self_attn.o_proj", 64, 64)]


def _dory2():
    config = test_dory2_patch.small_config()
    model = test_dory2_patch.Model(test_dory2_patch.ModelArgs.from_dict(config))
    model.eval()
    return model, [("layers.3.loop_conditioning.gamma_head", 8, 16)]


def _write_random_adapter(path, seed, name, in_dims, out_dims):
    keys = mx.random.split(mx.random.key(seed))
    a = mx.random.normal((RANK, in_dims), key=keys[0])
    b = mx.random.normal((out_dims, RANK), key=keys[1])
    return str(_write(path, "peft", {name: (a, b)}))


@pytest.mark.parametrize(
    "build",
    [
        _dory2,
        _mistral,
        _glm,
        _glm_quantized,
        _inkling,
        _inkling_segment,
        _kimi,
        _qwen4_hyper_connection,
        _raon,
    ],
)
def test_switching_adapters_reaches_compiled_layers(tmp_path, build):
    def load():
        mx.random.seed(3)
        return build()

    model, targets = load()
    one, two = (
        _write_random_adapter(tmp_path / str(seed), seed, *target)
        for seed, target in enumerate((targets[0], targets[-1]))
    )

    def decode(model):
        cache = model.make_cache()
        outputs = [model(mx.array([[2, 3, 4, 5, 6, 7]]), cache=cache)]
        for token in (8, 9, 10):
            outputs.append(model(mx.array([[token]]), cache=cache))
        outputs = [getattr(output, "logits", output) for output in outputs]
        mx.eval(outputs)
        return outputs

    switch, errors = apply_adapter_set(model, [None, one, two])
    assert not errors
    last = {}
    for adapter in (None, one, None, two, one):
        switch.select(adapter)
        got = decode(model)
        alone, _ = load()
        if adapter:
            apply_adapter(alone, adapter)
        for actual, expected in zip(got, decode(alone), strict=True):
            assert mx.array_equal(actual, expected).item()
        last[adapter] = got[-1]
    assert not mx.array_equal(last[one], last[two]).item()
    assert not mx.array_equal(last[one], last[None]).item()


def test_switching_adapters_reaches_the_hy4_verify_stack(tmp_path):
    test_hy_v4.apply_verify_qmm_patch()
    adapters = [
        _write_random_adapter(
            tmp_path / str(seed), seed, "layers.3.self_attn.o_proj", 128, 128
        )
        for seed in range(2)
    ]
    ids = mx.array(test_hy_v4._ids(7)[None], dtype=mx.int32)

    def verify(model):
        cache = model.make_cache()
        model(ids[:, :28], cache=cache)
        cache_rollback.set_undo_armed(True)
        set_dspark_verify_armed(True)
        try:
            return model(ids[:, 28:32], cache=cache).logits
        finally:
            set_dspark_verify_armed(False)
            cache_rollback.set_undo_armed(False)

    def load():
        model = test_hy_v4._quantized_model("hy4", 4).language_model
        model.eval()
        return model

    model = load()
    switch, _ = apply_adapter_set(model, [None, *adapters])
    for adapter in (None, *adapters):
        switch.select(adapter)
        alone = load()
        if adapter:
            apply_adapter(alone, adapter)
        assert mx.array_equal(verify(model), verify(alone)).item()


def test_base_requests_run_the_original_modules(tmp_path):
    model = test_hy_v4._quantized_model("flash", 4).language_model
    names = [
        "layers.1.engram_layer.key_projs.1",
        "layers.1.self_attn.o_proj",
        "layers.1.self_attn.compressed_indexer.key_gate_projection",
    ]
    modules = dict(model.model.named_modules())
    factors = {}
    for name in names:
        out_dims, in_dims = _linear_dims(modules[name])[::-1]
        factors[name] = (mx.ones((RANK, in_dims)), mx.ones((out_dims, RANK)))
    adapter = str(_write(tmp_path / "one", "peft", factors))
    switch, errors = apply_adapter_set(model, [None, adapter])
    assert not errors
    for selected in (None, adapter, None):
        switch.select(selected)
        current = dict(model.model.named_modules())
        for name in names:
            assert isinstance(current[name], LoRALinear) == (selected == adapter)
    assert all(current[name] is module for name, module in modules.items())
    assert numerics_revision_for_model(model) is not None


def test_base_requests_get_the_fused_minimax_projections_back(tmp_path):
    apply_mlx_vlm_minimax_m3_compat_patch()
    from mlx_vlm.models.minimax_m3_vl.language import LanguageModel

    config = test_mlx_vlm_minimax_m3_compat._tiny_text_config(pack_shared_expert=False)
    model = LanguageModel(config)
    model.set_dtype(mx.bfloat16)
    attn = model.layers[0].self_attn
    nn.quantize(attn, 32, 4)
    factors = {"layers.0.self_attn.q_proj": (mx.ones((RANK, 64)), mx.ones((64, RANK)))}
    adapter = str(_write(tmp_path / "one", "peft", factors))
    switch, _ = apply_adapter_set(model, [None, adapter])
    for selected in (None, adapter, None):
        switch.select(selected)
        attn._input_projections(mx.ones((1, 1, 64), mx.bfloat16))
    fused = attn.__dict__["_omlx_fused_projections"]
    assert [group.names for group in fused] == [("q_proj", "k_proj", "v_proj")]


@pytest.mark.parametrize(
    "shape", [(1, 8), (2, 8), (8,)], ids=["one-row", "two-rows", "2d"]
)
@pytest.mark.parametrize(
    "rank, k, n", [(32, 2048, 8192), (32, 4096, 1024), (256, 1024, 512)]
)
def test_row_exact_verify_delta_matches_decode(shape, rank, k, n):
    from omlx.patches.qwen35_verify_qmm import set_verify_qmm_armed

    mx.random.seed(0)
    a = (mx.random.normal((rank, k)) * 0.02).astype(mx.bfloat16)
    b = (mx.random.normal((rank, n)) * 0.02).astype(mx.bfloat16)
    wrapper = LoRALinear(nn.Identity(), a, b)
    x = (mx.random.normal((*shape, k)) * 0.5).astype(mx.bfloat16)
    y = mx.zeros((*shape, n), dtype=mx.bfloat16)
    steps = shape[-1]
    decode = mx.concatenate(
        [
            wrapper.add_delta(x[..., i : i + 1, :], y[..., i : i + 1, :])
            for i in range(steps)
        ],
        axis=-2,
    )
    set_verify_qmm_armed(True, row_exact=True)
    try:
        verify = wrapper.add_delta(x, y)
    finally:
        set_verify_qmm_armed(False)
    assert mx.array_equal(verify, decode)


@pytest.mark.parametrize("rows", [4, 8])
def test_verify_swiglu_takes_a_lora_down_proj(monkeypatch, rows):
    from mlx_vlm.models.qwen3_5.speculative_verifier import (
        Qwen3_5BatchInvariantForward,
    )

    from omlx.patches import qwen35_verify_qmm as vq

    vq._patch_verify_swiglu()
    monkeypatch.setattr(vq, "_m1_route", lambda *args: None)
    k, n, rank = 2048, 4096, 8
    mx.random.seed(0)

    def quantized(i, o):
        linear = nn.Linear(i, o, bias=False)
        linear.weight = (mx.random.normal((o, i)) * 0.02).astype(mx.bfloat16)
        return nn.QuantizedLinear.from_linear(linear, group_size=64, bits=4)

    mlp = nn.Module()
    mlp.gate_proj, mlp.up_proj, mlp.down_proj = (
        quantized(k, n),
        quantized(k, n),
        quantized(n, k),
    )
    x = (mx.random.normal((1, rows, k)) * 0.5).astype(mx.bfloat16)
    forward = Qwen3_5BatchInvariantForward()
    vq.set_verify_qmm_armed(True)
    try:
        assert vq.sg8_swiglu_eligible(mlp.gate_proj, mlp.up_proj, x)
        want = forward._feed_forward(mlp, x)
        # A zero adapter on down_proj must leave the fused path's output as is.
        mlp.down_proj = LoRALinear(
            mlp.down_proj,
            mx.zeros((rank, n), mx.bfloat16),
            mx.zeros((rank, k), mx.bfloat16),
        )
        got = forward._feed_forward(mlp, x)
    finally:
        vq.set_verify_qmm_armed(False)
    assert mx.array_equal(got, want)
