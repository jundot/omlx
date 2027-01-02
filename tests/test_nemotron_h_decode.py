# SPDX-License-Identifier: Apache-2.0
"""The fused one-token Nemotron-H decode keeps the bits of the mlx-lm layers."""

import json

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx_lm.models import nemotron_h as nh
from mlx_lm.models.switch_layers import SwitchMLP

from omlx.patches import nemotron_h_decode as fused
from omlx.utils.model_loading import maybe_apply_pre_load_patches

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")


@pytest.fixture(autouse=True)
def _apply_patch():
    fused.apply_nemotron_h_decode_patch()


def _model(dtype=mx.bfloat16, bits=(4, 4), group_size=64, hidden=256, **config):
    mx.random.seed(7)
    args = nh.ModelArgs.from_dict(
        {
            "model_type": "nemotron_h",
            "vocab_size": 256,
            "hidden_size": hidden,
            "intermediate_size": 256,
            "num_hidden_layers": 5,
            "max_position_embeddings": 512,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "attention_bias": False,
            "mamba_num_heads": 8,
            "mamba_head_dim": 64,
            "mamba_proj_bias": False,
            "ssm_state_size": 64,
            "conv_kernel": 4,
            "n_groups": 2,
            "mlp_bias": False,
            "layer_norm_epsilon": 1e-5,
            "use_bias": False,
            "use_conv_bias": True,
            "hybrid_override_pattern": ["M", "E", "*", "M", "E"],
            "n_routed_experts": 64,
            "num_experts_per_tok": 6,
            "moe_intermediate_size": 192,
            "moe_shared_expert_intermediate_size": 384,
            "n_shared_experts": 1,
            "n_group": 1,
            "topk_group": 1,
            "norm_topk_prob": True,
            "routed_scaling_factor": 2.5,
            **config,
        }
    )
    model = nh.Model(args)
    for layer in model.layers:
        if layer.block_type == "M":
            conv = layer.mixer.conv1d
            if "bias" in conv:
                conv.bias = mx.random.normal(conv.bias.shape)
            layer.mixer.dt_bias = mx.random.normal(layer.mixer.dt_bias.shape)
            layer.mixer.D = mx.random.normal(layer.mixer.D.shape)
        elif layer.block_type == "E":
            gate = layer.mixer.gate
            gate.weight = mx.random.normal(gate.weight.shape) * 0.05
            gate.e_score_correction_bias = (
                mx.random.normal(gate.e_score_correction_bias.shape) * 0.01
            )
    model.set_dtype(dtype)
    for layer in model.layers:
        if layer.block_type == "E":
            experts = layer.mixer.switch_mlp
            for name, b in zip(("fc1", "fc2"), bits, strict=True):
                if b is not None:
                    experts[name] = experts[name].to_quantized(group_size, b)
    model.eval()
    mx.eval(model.parameters())
    return model


def _decode(model, rows=1, steps=8):
    cache = model.make_cache()
    tokens = mx.arange(rows * 12).reshape(rows, 12) * 7 % 256
    model(tokens[:, :8], cache=cache)
    model(tokens[:, 8:], cache=cache)
    out = []
    for step in range(steps):
        out.append(model(tokens[:, step : step + 1], cache=cache))
    for entry in cache:
        out.extend(entry.state[0] if isinstance(entry, nh.ArraysCache) else entry.state)
    out = [a for a in out if isinstance(a, mx.array)]
    mx.eval(out)
    return out


def _raw(a):
    return a.view(mx.uint16 if a.itemsize == 2 else mx.uint32)


def _assert_same_bits(run):
    # Returns the layers that ran the fused launches.
    ran, plan = [], fused._plan

    def recorded(module, *args, **kwargs):
        step = plan(module, *args, **kwargs)
        return step and (lambda *a: ran.append(module) or step(*a))

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(fused, "_plan", recorded)
        got = run()
        patch.setattr(fused, "_plan", lambda *args, **kwargs: None)
        want = run()
    for a, b in zip(got, want, strict=True):
        assert a.dtype == b.dtype
        assert mx.array_equal(_raw(a), _raw(b)).item()
    return ran


def _check(model, layers, rows=1, steps=8):
    """Same bits as mlx-lm, with the fused launches in exactly these layers."""
    ran = _assert_same_bits(lambda: _decode(model, rows, steps))
    mixers = [model.layers[i].mixer for i in layers]
    assert [id(m) for m in ran] == [id(m) for m in mixers] * steps


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize(
    "bits,group_size,hidden",
    [
        ((4, 4), 64, 256),
        ((4, 4), 64, 512),
        ((3, 5), 64, 256),
        ((8, 6), 32, 512),
    ],
)
def test_one_request_keeps_the_mlx_lm_bits(dtype, bits, group_size, hidden):
    _check(_model(dtype, bits, group_size, hidden), [0, 1, 3, 4])


@pytest.mark.parametrize(
    "config",
    [
        {"num_experts_per_tok": 8},
        {"n_shared_experts": None},
        {"mamba_num_heads": 6, "mamba_head_dim": 32},
        {"time_step_limit": (0.5, 1.0)},
    ],
    ids=["top8", "no_shared", "head_32", "time_steps"],
)
def test_other_layouts_keep_the_mlx_lm_bits(config):
    _check(_model(**config), [0, 1, 3, 4])


def test_several_requests_keep_the_mlx_lm_bits():
    _check(_model(), [0, 3], rows=3)


def test_sums_round_in_mlx_order():
    # float16 without a shared expert shows a wrong order only once in a while.
    model = _model(mx.float16, n_shared_experts=None)
    mixer, moe = model.layers[0].mixer, model.layers[1].mixer
    x = mx.random.normal((2000, 5, 256)).astype(mx.float16)

    def run():
        cache = nh.ArraysCache(size=2)
        mixer(x[:, :4], None, cache)
        y = mixer(x[:, 4:], None, cache)
        return [y, cache[0], cache[1], *(moe(row[None, :1]) for row in x[:400])]

    assert len(_assert_same_bits(run)) == 401


def test_a_float32_skip_weight_keeps_the_mlx_lm_bits():
    model = _model()
    mixer = model.layers[0].mixer
    mixer.D = mx.random.normal(mixer.D.shape)
    _check(model, [0, 1, 3, 4])


def test_tied_experts_are_picked_in_mlx_order():
    # Groups of four equal experts: the fifth pick splits one.
    model = _model(num_experts_per_tok=5)
    for layer in (model.layers[1], model.layers[4]):
        gate = layer.mixer.gate
        gate.weight = mx.repeat(gate.weight[:16], 4, axis=0)
        gate.e_score_correction_bias = mx.zeros_like(gate.e_score_correction_bias)
    _check(model, [0, 1, 3, 4])


@pytest.mark.parametrize(
    "index,value", [(5, mx.nan), (6, -mx.finfo(mx.float32).max)], ids=["nan", "lowest"]
)
def test_router_orders_extreme_keys(index, value):
    moe = _model(n_shared_experts=None).layers[1].mixer
    moe.gate.weight = mx.zeros_like(moe.gate.weight)
    bias = mx.full((64,), -mx.inf, dtype=mx.float32)
    bias[:5] = 0
    # Five experts are usable, and expert 6 outranks 5 for the sixth slot.
    bias[index] = value
    moe.gate.e_score_correction_bias = bias
    x = mx.ones((1, 1, 256), dtype=mx.bfloat16)
    assert _assert_same_bits(lambda: [moe(x)]) == [moe]


@pytest.mark.parametrize("value", [mx.nan, -mx.inf], ids=["nan", "inf"])
@pytest.mark.parametrize("usable", [0, 3, 63])
@pytest.mark.parametrize("part", ["bias", "router", "experts"])
def test_broken_weights_give_the_mlx_lm_bits(part, usable, value):
    moe = _model(n_shared_experts=None).layers[1].mixer
    # The best experts come first, so a wrong rank changes the selection.
    moe.gate.e_score_correction_bias = mx.arange(64.0, 0, -1)
    module, name = {
        "bias": (moe.gate, "e_score_correction_bias"),
        "router": (moe.gate, "weight"),
        "experts": (moe.switch_mlp.fc1, "biases"),
    }[part]
    module[name][: 64 - usable] = value
    x = mx.random.normal((1, 1, 256)).astype(mx.bfloat16)
    assert _assert_same_bits(lambda: [moe(x)]) == [moe]


@pytest.mark.parametrize(
    "config",
    [
        {"moe_latent_size": 256},
        {"norm_topk_prob": False},
        {"num_experts_per_tok": 9},
        {"num_experts_per_tok": 1},
        {"n_group": 4, "topk_group": 2},
        {"n_routed_experts": 48},
        {"bits": (None, 4)},
        {"bits": (4, None)},
    ],
    ids=[
        "latent",
        "unnormalized",
        "top9",
        "top1",
        "grouped",
        "48_experts",
        "dense_fc1",
        "dense_fc2",
    ],
)
def test_other_moe_layouts_keep_the_mlx_lm_code(config):
    _check(_model(**config), [0, 3])


@pytest.mark.parametrize(
    "config",
    [
        {"use_conv_bias": False},
        {"mamba_num_heads": 64, "mamba_head_dim": 20},
    ],
    ids=["no_bias", "head_20"],
)
def test_other_mamba_layouts_keep_the_mlx_lm_code(config):
    _check(_model(**config), [1, 4])


@pytest.mark.parametrize(
    "layer,path,names,dtype",
    [
        (3, "conv1d", ["weight"], mx.float32),
        (3, "conv1d", ["bias"], mx.float32),
        (3, "in_proj", ["weight"], mx.float32),
        (4, "switch_mlp.fc2", ["scales", "biases"], mx.float16),
    ],
    ids=["conv_weight", "conv_bias", "in_proj", "scales"],
)
def test_mixed_dtypes_keep_the_mlx_lm_code(layer, path, names, dtype):
    model = _model()
    module = model.layers[layer].mixer
    for name in path.split("."):
        module = module[name]
    for name in names:
        module[name] = module[name].astype(dtype)
    _check(model, [i for i in (0, 1, 3) if i < layer])


def test_replaced_experts_drop_the_fused_launches():
    class Offloaded(SwitchMLP):
        pass

    model = _model()
    _check(model, [0, 1, 3, 4])
    moe = model.layers[1].mixer
    experts = Offloaded(256, 192, 64, activation=nn.ReLU2())
    experts.fc1, experts.fc2 = moe.switch_mlp.fc1, moe.switch_mlp.fc2
    moe.switch_mlp = experts
    _check(model, [0, 3, 4])
    model.layers[4].mixer.switch_mlp.activation = nn.ReLU()
    _check(model, [0, 3])


def test_new_weights_rebuild_the_fused_launches():
    model = _model()
    _decode(model)
    experts = model.layers[1].mixer.switch_mlp
    experts.fc1.biases = experts.fc1.biases * 2
    conv = model.layers[0].mixer.conv1d
    conv.weight = conv.weight * 2
    _check(model, [0, 1, 3, 4])


def test_float32_keeps_the_mlx_lm_code():
    _check(_model(mx.float32), [])
    moe = _model().layers[1].mixer
    x = mx.random.normal((1, 1, 256))
    assert _assert_same_bits(lambda: [moe(x)]) == []


def test_cpu_keeps_the_mlx_lm_code():
    model = _model()
    with mx.stream(mx.cpu):
        _check(model, [], steps=2)


def test_masked_rows_and_empty_caches_keep_the_mlx_lm_code():
    mixer = _model().layers[0].mixer
    x = mx.random.normal((2, 1, 256)).astype(mx.bfloat16)
    mask = mx.array([[True], [False]])

    def run():
        cache = nh.ArraysCache(size=2)
        return [
            mixer(x, None),
            mixer(x, None, cache),
            mixer(x, mask, cache),
            cache[0],
            cache[1],
        ]

    assert _assert_same_bits(run) == []


def test_what_another_patch_added_to_the_mixer_stays(monkeypatch):
    def mtp_call(self, hidden_states, mask, cache=None, n_confirmed=0):
        return n_confirmed

    mtp_call.marker = True
    mixer = _model().layers[0].mixer
    monkeypatch.setattr(nh.NemotronHMamba2Mixer, "__call__", mtp_call)
    monkeypatch.setattr(nh.NemotronHMoE, "__call__", nh.NemotronHMoE.__call__)
    monkeypatch.delattr(nh.NemotronHMoE, "_omlx_fused_decode")
    fused.apply_nemotron_h_decode_patch()
    patched = nh.NemotronHMamba2Mixer.__call__
    assert patched is not mtp_call and patched.marker
    assert mixer(mx.zeros((1, 4, 256)), None, None, n_confirmed=1) == 1


def test_loading_a_nemotron_h_checkpoint_applies_the_patch(tmp_path, monkeypatch):
    applied = []
    monkeypatch.setattr(
        fused, "apply_nemotron_h_decode_patch", lambda: applied.append(1) or True
    )
    for model_type in ("nemotron_h", "llama"):
        (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type}))
        maybe_apply_pre_load_patches(str(tmp_path))
    assert applied == [1]
