# SPDX-License-Identifier: Apache-2.0
"""Checkpoint-layout regressions for the Hy4.1 Flash DFly2.1 drafter."""

import json
from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from omlx.patches.hy_v4.dfly import DFlyModel  # noqa: E402
from omlx.patches.hy_v4.model import (  # noqa: E402
    Model,
    ModelConfig,
    TextConfig,
    _dfly_config,
)

_RAW = "model.dfly_layers."
_MLX = "language_model.dfly."


class _SanitizeProxy:
    """Exercise the same sanitizer used by oQ without allocating target weights."""

    def __init__(self, **overrides):
        self.language_model = SimpleNamespace()
        self.config = ModelConfig(
            **{
                "text_config": TextConfig(
                    model_type="hy_v4_flash",
                    hidden_size=8,
                    vocab_size=32,
                    num_hidden_layers=2,
                    layer_types=["sliding_attention", "deepseek_sparse_attention"],
                    num_attention_heads=2,
                    swa_num_attention_heads=4,
                    qk_nope_head_dim=3,
                    qk_rope_head_dim=2,
                    v_head_dim=4,
                    kv_lora_rank=5,
                    q_lora_rank=6,
                ),
                "vision_config": None,
                "dfly_num_hidden_layers": 2,
                "dfly_block_size": 8,
                "dfly_mask_token_id": 31,
                "dfly_target_kv_layers": [1, 1],
                "dfly_target_index_layer": [1, 1],
                "dfly_enable_lm_head_fp32": False,
                "dfly_mtp_fusion": "fuse012",
                "dfly_use_mtp_fuse012": True,
                "dfly_sample_from_anchor": True,
                "dfly_enable_hidden_correction": False,
                "dfly_enable_logit_correction": True,
                "dfly_logit_correction_intermediate_size": 9,
                "dfly_logit_correction_rank": 3,
                "dfly_logit_correction_num_slots": 7,
                "dfly_enable_confidence_head": True,
                "dfly_confidence_head_with_lc": True,
                **overrides,
            }
        )

    def __getattr__(self, name):
        return getattr(Model, name).__get__(self, type(self))


def _native_weights(d=8, vocab=32, correction_width=9, rank=3):
    # Released HY4.1 Flash header, scaled down to two layers with asymmetric
    # dimensions to expose transposition errors. Correction width differs
    # from hidden size to catch an accidental legacy 1x-width assumption.
    layer = {
        "input_layernorm.weight": (d,),
        "mlp.down_proj.weight": (d, 3 * d),
        "mlp.gate_proj.weight": (3 * d, d),
        "mlp.up_proj.weight": (3 * d, d),
        "post_attention_layernorm.weight": (d,),
        "self_attn.kv_a_layernorm.weight": (5,),
        "self_attn.kv_a_proj_with_mqa.weight": (7, d),
        "self_attn.kv_b_proj.weight": (14, 5),
        "self_attn.learnable_sink_param": (2,),
        "self_attn.linear_gate.weight": (8, d),
        "self_attn.o_proj.weight": (d, 8),
        "self_attn.post_proj_norm.weight": (d,),
        "self_attn.q_a_layernorm.weight": (6,),
        "self_attn.q_a_proj.weight": (6, d),
        "self_attn.q_b_proj.weight": (10, 6),
    }
    root = {
        "final_norm.weight": (d,),
        "mtp_fusion.eh_proj.weight": (d, 2 * d),
        "mtp_fusion.enorm.weight": (d,),
        "mtp_fusion.gate": (d,),
        "mtp_fusion.gate1": (d,),
        "mtp_fusion.gate2": (d,),
        "mtp_fusion.hnorm.weight": (d,),
        "logit_correction.down_proj.weight": (rank, correction_width),
        "logit_correction.embed_norm.weight": (d,),
        "logit_correction.gate_proj.weight": (correction_width, 2 * d),
        "logit_correction.hidden_norm.weight": (d,),
        "logit_correction.out_proj.weight": (vocab, rank),
        "logit_correction.slot_scale": (7,),
        "logit_correction.up_proj.weight": (correction_width, 2 * d),
        "confidence_head.proj.weight": (1, d + rank),
        "confidence_head.proj.bias": (1,),
    }
    root.update({f"{i}.{k}": v for i in range(2) for k, v in layer.items()})
    weights = {_RAW + k: mx.zeros(v, dtype=mx.bfloat16) for k, v in root.items()}
    for i in range(2):
        weights[f"{_RAW}{i}.self_attn.kv_b_proj.weight"] = (
            mx.arange(70).astype(mx.bfloat16).reshape(14, 5) + i
        )
    return weights


@pytest.mark.parametrize(
    "converted, has_draft", [(False, False), (True, True), (True, False)]
)
def test_sanitize_detaches_only_absent_drafter(converted, has_draft):
    proxy = _SanitizeProxy()
    proxy.config.text_config.n_routed_experts = 2
    proxy.config.text_config.num_experts_per_tok = 1
    lm = Model(proxy.config).language_model
    proxy.language_model = lm
    lm.configure_mtp(True)
    attn = lm.layers[1].self_attn
    captured = mx.zeros((1, 1, 1, 2), dtype=mx.int32)
    attn._captured_topk = captured
    cache = lm._dfly_cache = lm.make_cache()
    key = "model.embed_tokens.weight"
    weights = {("language_model." if converted else "") + key: mx.zeros((32, 8))}
    if has_draft:
        weights.update(_SanitizeProxy().sanitize(_native_weights()))
    result = proxy.sanitize(weights)
    if converted:
        assert result is weights
    assert ("dfly" in lm) is has_draft
    assert lm._omlx_mtp_decode_enabled is has_draft
    assert attn._capture_topk is has_draft
    assert attn._captured_topk is (captured if has_draft else None)
    assert lm._dfly_cache is (cache if has_draft else None)


def test_native_draft_is_remapped_alongside_presanitized_target():
    target = "language_model.model.embed_tokens.weight"
    weights = {target: mx.zeros((32, 8)), **_native_weights()}
    model = _SanitizeProxy()
    result = model.sanitize(weights)
    assert result[target] is weights[target]
    assert result[_MLX + "mtp_fusion.gate1"] is weights[_RAW + "mtp_fusion.gate1"]
    assert result[_MLX + "logit_correction.slot_scale"] is weights[
        _RAW + "logit_correction.slot_scale"
    ]
    assert result[_MLX + "confidence_head.proj.weight"] is weights[
        _RAW + "confidence_head.proj.weight"
    ]
    assert not any(k.startswith(_RAW) for k in result)
    assert model.sanitize(result) is result


@pytest.mark.parametrize(
    "name, shape",
    [
        ("1.mlp.up_proj.weight", (24, 7)),
        ("1.self_attn.kv_b_proj.weight", (10, 7)),  # same element count
        ("mtp_fusion.gate2", (1, 8)),
        ("logit_correction.down_proj.weight", (9, 3)),
        ("logit_correction.out_proj.weight", (31, 3)),
        ("logit_correction.slot_scale", (8,)),
        ("confidence_head.proj.weight", (1, 8)),
    ],
)
def test_native_draft_rejects_wrong_shapes(name, shape):
    weights = _native_weights()
    weights[_RAW + name] = mx.zeros(shape, dtype=mx.bfloat16)
    with pytest.raises(ValueError, match=rf"{name}.*shape"):
        _SanitizeProxy().sanitize(weights)


@pytest.mark.parametrize(
    "name",
    ["mtp_fusion.gate1", "logit_correction.out_proj.weight", "confidence_head.proj.bias"],
)
def test_native_draft_rejects_missing_weight(name):
    weights = _native_weights()
    del weights[_RAW + name]
    with pytest.raises(ValueError, match=rf"Missing.*{name}"):
        _SanitizeProxy().sanitize(weights)


def test_native_draft_rejects_unexpected_legacy_correction():
    weights = _native_weights()
    weights[_RAW + "hidden_correction.gate_proj.weight"] = mx.zeros((8, 16))
    with pytest.raises(ValueError, match=r"Unexpected.*hidden_correction"):
        _SanitizeProxy().sanitize(weights)


def test_native_draft_without_slot_scaling_does_not_require_scale_weight():
    weights = _native_weights()
    del weights[_RAW + "logit_correction.slot_scale"]
    result = _SanitizeProxy(dfly_logit_correction_num_slots=0).sanitize(weights)
    assert _MLX + "logit_correction.slot_scale" not in result


def test_native_draft_splits_each_layer_kv_b_in_head_order():
    weights = _native_weights()
    result = _SanitizeProxy().sanitize(weights)
    expected = set()
    for raw_name, value in weights.items():
        name = raw_name.removeprefix(_RAW)
        if name[0].isdigit():
            name = "layers." + name
        if name.endswith("kv_b_proj.weight"):
            prefix = _MLX + name.removesuffix("kv_b_proj.weight")
            query, output = prefix + "embed_q.weight", prefix + "unembed_out.weight"
            laid_out = value.reshape(2, 7, 5)
            assert mx.array_equal(result[query], laid_out[:, :3].swapaxes(-1, -2)).item()
            assert mx.array_equal(result[output], laid_out[:, 3:]).item()
            expected.update((query, output))
        else:
            key = _MLX + name
            assert result[key] is value
            expected.add(key)
    assert set(result) == expected


@pytest.mark.parametrize("fusion, fallback", [(None, False), ("slot0", True)])
def test_legacy_dfly_keeps_slot0_and_hidden_correction(fusion, fallback):
    model = _SanitizeProxy(
        dfly_mtp_fusion=fusion,
        dfly_use_mtp_fuse012=fallback,
        dfly_sample_from_anchor=False,
        dfly_enable_hidden_correction=True,
        dfly_enable_logit_correction=False,
    )
    weights = {
        k: v
        for k, v in _native_weights().items()
        if not k.startswith(_RAW + "logit_correction.")
        and not k.endswith((".gate1", ".gate2"))
    }
    weights[_RAW + "hidden_correction.gate_proj.weight"] = mx.zeros((8, 16))
    result = model.sanitize(weights)
    assert result[_MLX + "mtp_fusion.gate"] is weights[_RAW + "mtp_fusion.gate"]
    assert result[_MLX + "hidden_correction.gate_proj.weight"] is weights[
        _RAW + "hidden_correction.gate_proj.weight"
    ]
    assert result[_MLX + "layers.0.self_attn.embed_q.weight"].shape == (2, 5, 3)
    assert not any("confidence_head" in k for k in result)
    assert not _dfly_config(model.config).enable_confidence_head


def test_legacy_hidden_correction_uses_configured_width():
    proxy = _SanitizeProxy(
        dfly_mtp_fusion="slot0",
        dfly_use_mtp_fuse012=False,
        dfly_sample_from_anchor=False,
        dfly_enable_hidden_correction=True,
        dfly_hidden_correction_intermediate_size=11,
        dfly_enable_logit_correction=False,
    )
    key = "hidden_correction.gate_proj.weight"
    gate = mx.zeros((11, 16))
    assert proxy.sanitize({_RAW + key: gate})[_MLX + key] is gate
    with pytest.raises(ValueError, match="hidden_correction.*8 rows, expected 11"):
        proxy.sanitize({_RAW + key: mx.zeros((8, 16))})


def test_native_remapped_weights_strict_load_into_drafter():
    proxy = _SanitizeProxy()
    args = proxy.config.text_config
    drafter = DFlyModel(args, _dfly_config(proxy.config), args.hidden_size)
    sanitized = proxy.sanitize(_native_weights())
    drafter.load_weights(
        [(key.removeprefix(_MLX), value) for key, value in sanitized.items()],
        strict=True,
    )


def test_native_bf16_draft_keeps_oq_streaming_sanitize_plan(tmp_path):
    from omlx.oq import _DiscoveredPlan, _LazyTensorIndex, _discover_sanitize_plan

    weights = _native_weights()
    path = tmp_path / "draft.safetensors"
    mx.save_safetensors(str(path), weights)
    source = _LazyTensorIndex([str(path)])
    proxy = _SanitizeProxy()
    plan = _discover_sanitize_plan(proxy.sanitize, source)
    replay = _DiscoveredPlan(plan, source)
    expected = proxy.sanitize(weights)
    assert set(plan) == set(expected)
    for key, value in expected.items():
        assert mx.array_equal(replay.pop(key), value).item()


def test_mixed_raw_and_sanitized_draft_is_rejected():
    weights = _native_weights()
    weights[_MLX + "mtp_fusion.gate1"] = mx.zeros((8,))
    with pytest.raises(ValueError, match=r"mixes raw and sanitized DFly"):
        _SanitizeProxy().sanitize(weights)


def test_private_draft_head_strict_load_preserves_target_head():
    proxy = _SanitizeProxy(dfly_has_own_lm_head=True)
    args = proxy.config.text_config
    cfg = _dfly_config(proxy.config)
    assert cfg.has_own_lm_head
    drafter = DFlyModel(args, cfg, args.hidden_size)
    target = "language_model.lm_head.weight"
    head = mx.ones((32, 8), dtype=mx.bfloat16)
    weights = {target: mx.zeros((32, 8)), _RAW + "lm_head.weight": head}
    result = proxy.sanitize({**weights, **_native_weights()})
    assert result[target] is weights[target]
    assert result[_MLX + "lm_head.weight"] is head
    assert proxy.sanitize(result) is result
    drafter.load_weights(
        [(k.removeprefix(_MLX), v) for k, v in result.items() if k.startswith(_MLX)],
        strict=True,
    )
    assert mx.array_equal(drafter.lm_head.weight, head).item()


@pytest.mark.parametrize("prefix", [_RAW, _MLX])
@pytest.mark.parametrize(
    "defect", ["missing", "transposed", "fp32", "packed", "fp8", "scale"]
)
def test_private_head_rejects_unsupported_checkpoint_storage(prefix, defect):
    proxy = _SanitizeProxy(dfly_has_own_lm_head=True)
    weights = _native_weights()
    if prefix == _MLX:
        weights = _SanitizeProxy().sanitize(weights)
    key = prefix + "lm_head.weight"
    if defect == "transposed":
        weights[key] = mx.zeros((8, 32), dtype=mx.bfloat16)
    elif defect == "fp32":
        weights[key] = mx.zeros((32, 8), dtype=mx.float32)
    elif defect in ("packed", "fp8"):
        weights[key] = mx.zeros((32, 8), dtype=mx.uint8)
        if defect == "fp8":
            weights[key + "_scale_inv"] = mx.ones((1, 1))
    elif defect == "scale":
        weights[key] = mx.zeros((32, 8), dtype=mx.bfloat16)
        weights[prefix + "lm_head.scales"] = mx.ones((32, 1))
    with pytest.raises(ValueError, match="lm_head"):
        proxy.sanitize(weights)


@pytest.mark.parametrize("prefix", [_RAW, _MLX])
def test_shared_head_rejects_undeclared_draft_head(prefix):
    proxy = _SanitizeProxy(
        dfly_use_mtp_fuse012=False,
        dfly_mtp_fusion="slot0",
        dfly_sample_from_anchor=False,
        dfly_enable_logit_correction=False,
    )
    with pytest.raises(ValueError, match="lm_head"):
        proxy.sanitize({prefix + "lm_head.weight": mx.ones((32, 8), dtype=mx.bfloat16)})


@pytest.mark.parametrize("defect", ["orphan", "grid", "scale_dtype", "duplicate", "converted"])
def test_draft_fp8_rejects_missing_or_invalid_scale_grid(defect):
    proxy = _SanitizeProxy()
    name = "0.mlp.gate_proj.weight"
    weights = _native_weights()
    key = _RAW + name
    if defect == "converted":
        weights = proxy.sanitize(weights)
        key = _MLX + "layers." + name
    weights[key] = mx.zeros((24, 8), dtype=mx.uint8)
    if defect == "grid":
        weights[key + "_scale"] = mx.ones((1, 1, 1), dtype=mx.bfloat16)
    elif defect == "scale_dtype":
        weights[key + "_scale"] = mx.ones((1, 1), dtype=mx.int32)
    elif defect == "duplicate":
        weights[key + "_scale"] = weights[key + "_scale_inv"] = mx.ones((1, 1))
    with pytest.raises(ValueError, match=r"mlp.gate_proj.weight.*(FP8|dtype|scale)"):
        proxy.sanitize(weights)


_CORRECTIONS = ("gate_proj", "up_proj", "down_proj", "out_proj")
_TARGET_Q8 = {"bits": 8, "group_size": 64, "mode": "affine"}
_MIXED_QUANTIZATION = {
    "quant_method": "compressed-tensors",
    "format": "mixed-precision",
    "config_groups": {
        "fp8": {
            "format": "float-quantized",
            "weights": {"type": "float", "num_bits": 8, "strategy": "block",
                        "block_structure": [128, 128]},
        },
        "int4": {
            "format": "pack-quantized",
            "weights": {"type": "int", "num_bits": 4, "strategy": "group",
                        "group_size": 128, "symmetric": True},
        },
    },
}


def _mixed_draft(width=128):
    proxy = _SanitizeProxy(
        dfly_has_own_lm_head=True, dfly_logit_correction_rank=128,
        dfly_logit_correction_intermediate_size=width,
    )
    args = proxy.config.text_config
    args.hidden_size, args.vocab_size = 128, 129
    raw = _native_weights(128, 129, width, 128)
    head = _RAW + "lm_head.weight"
    raw[head] = mx.full((129, 128), 0x38, dtype=mx.uint8)  # E4M3 1.0
    raw[head + "_scale"] = mx.array([[0.5], [2.0]], dtype=mx.bfloat16)
    raw[_RAW + "0.self_attn.kv_b_proj.weight"] = mx.full((14, 5), 0x40, dtype=mx.uint8)
    raw[_RAW + "0.self_attn.kv_b_proj.weight_scale"] = mx.full((1, 1), 0.25, dtype=mx.bfloat16)
    for name in _CORRECTIONS:
        base = _RAW + f"logit_correction.{name}."
        rows, cols = raw.pop(base + "weight").shape
        groups = (cols + 127) // 128
        codes = mx.array([0xFEDCBA98, 0x76543210], dtype=mx.uint32)
        raw[base + "weight_packed"] = mx.tile(codes, (rows, groups * 8)).view(mx.int32)
        raw[base + "weight_shape"] = mx.array([rows, cols], dtype=mx.int64)
        raw[base + "weight_scale"] = mx.broadcast_to(
            mx.arange(1, groups + 1).astype(mx.bfloat16) * 0.125, (rows, groups)
        )
    return proxy, raw


@pytest.mark.parametrize("layout", ["raw", "transformed", "converted"])
def test_mixed_draft_strict_install_keeps_target_q8(layout, tmp_path):
    from mlx_vlm.utils import load_model_weights, transform_quantized_weights

    proxy, raw = _mixed_draft()
    if layout == "transformed":
        raw, _ = transform_quantized_weights(raw, _MIXED_QUANTIZATION)
    elif layout == "converted":
        raw = proxy.sanitize(raw)

    args = proxy.config.text_config
    model = nn.Module()
    lm = model.language_model = proxy.language_model = nn.Module()
    lm.dfly = DFlyModel(args, _dfly_config(proxy.config), args.hidden_size)
    lm.lm_head = nn.Linear(128, 129, bias=False)
    target = "language_model.lm_head."
    x = mx.arange(128).astype(mx.bfloat16)[None] / 128
    verify = mx.quantize(mx.broadcast_to(x, (129, 128)), **_TARGET_Q8)
    raw.update({target + n: v for n, v in zip(("weight", "scales", "biases"), verify)})
    clean = proxy.sanitize(raw)
    load_model_weights(model, {"quantization": _TARGET_Q8}, clean, tmp_path, strict=True)
    assert (lm.lm_head.bits, lm.lm_head.group_size) == (8, 64)
    assert mx.array_equal(lm.lm_head.scales, verify[1]).item()
    assert isinstance(lm.dfly.lm_head, nn.Linear)
    logits = lm.dfly.lm_head(mx.ones_like(x))
    assert logits[0, [0, 127, 128]].tolist() == [64.0, 64.0, 256.0]
    kv = lm.dfly.layers[0].self_attn.embed_q.weight
    assert mx.array_equal(kv, mx.full((2, 5, 3), 0.5, dtype=mx.bfloat16)).item()
    for name in _CORRECTIONS:
        module = getattr(lm.dfly.logit_correction, name)
        assert isinstance(module, nn.QuantizedLinear)
        assert (module.bits, module.group_size, module.mode) == (4, 128, "affine")
        dense = mx.dequantize(module.weight, module.scales, module.biases, bits=4, group_size=128)
        row = [i * group / 8 for group in range(1, dense.shape[1] // 128 + 1)
               for _ in range(8) for i in (*range(8), *range(-8, 0))]
        assert dense[-1].tolist() == row
        select = (mx.arange(dense.shape[1]) == 8).astype(mx.bfloat16)[None]
        assert module(select)[0, -1].item() == -1.0
    gate = lm.dfly.logit_correction.gate_proj.weight
    assert proxy.sanitize(clean) is clean
    assert lm.dfly.logit_correction.gate_proj.weight is gate


@pytest.mark.parametrize("quantized", [False, True])
def test_full_loader_preserves_target_quantization(tmp_path, quantized):
    from mlx.utils import tree_flatten
    from mlx_vlm.utils import load_model

    from omlx.patches.hy_v4 import apply_patch

    apply_patch()
    proxy, raw = _mixed_draft()
    config = proxy.config
    config.model_type = "hy_v4_flash"
    config.text_config.mlp_layer_types = ["dense", "dense"]
    target = {
        k: v for k, v in tree_flatten(Model(config).parameters()) if not k.startswith(_MLX)
    }
    head = "language_model.lm_head."
    payload = {
        **config.to_dict(), "text_config": config.text_config.to_dict(),
        "quantization_config": _MIXED_QUANTIZATION,
    }
    if quantized:
        pack = mx.quantize(target[head + "weight"], **_TARGET_Q8)
        target.update({head + n: v for n, v in zip(("weight", "scales", "biases"), pack)})
        payload["quantization"] = _TARGET_Q8
    else:
        payload.pop("quantization", None)
    mx.save_safetensors(str(tmp_path / "model.safetensors"), {**target, **raw})
    (tmp_path / "config.json").write_text(json.dumps(payload))

    lm = load_model(tmp_path, strict=True).language_model
    if quantized:
        assert (lm.lm_head.bits, lm.lm_head.group_size) == (8, 64)
    else:
        assert isinstance(lm.lm_head, nn.Linear)
    assert mx.array_equal(lm.lm_head.weight, target[head + "weight"]).item()
    gate = lm.dfly.logit_correction.gate_proj
    assert (gate.bits, gate.group_size) == (4, 128)


def test_draft_affine_sidecars_do_not_trigger_target_mxfp8():
    proxy, raw = _mixed_draft()
    root = "model.layers.0.mlp."
    raw[root + "experts.gate_up_proj"] = mx.ones((2, 256, 128), dtype=mx.bfloat16)
    raw[root + "experts.down_proj"] = mx.ones((2, 128, 128), dtype=mx.bfloat16)
    result = proxy.sanitize(raw)
    key = "language_model." + root + "switch_mlp.gate_proj."
    assert result[key + "weight"].dtype == mx.bfloat16
    assert key + "scales" not in result


@pytest.mark.parametrize("defect", ["shape", "shape_dtype", "word_dtype", "partial_group", "scale", "mixed"])
def test_raw_packed_correction_rejects_malformed_storage(defect):
    proxy, raw = _mixed_draft(129 if defect == "partial_group" else 128)
    base = _RAW + "logit_correction.down_proj."
    if defect == "shape":
        raw[base + "weight_shape"] = mx.array([128, 256], dtype=mx.int64)
    elif defect == "shape_dtype":
        raw[base + "weight_shape"] = mx.array([128, 128], dtype=mx.float32)
    elif defect == "word_dtype":
        raw[base + "weight_packed"] = raw[base + "weight_packed"].view(mx.uint32)
    elif defect == "scale":
        raw[base + "weight_scale"] = mx.full((128, 1), float("nan"), dtype=mx.bfloat16)
    elif defect == "mixed":
        raw[base + "weight"] = mx.zeros((128, 128), dtype=mx.bfloat16)
    with pytest.raises(ValueError, match=base):
        proxy.sanitize(raw)


@pytest.mark.parametrize("defect", ["missing_bias", "bad_bias", "wrong_group", "dense_bias"])
def test_converted_packed_correction_requires_valid_triplet(defect):
    proxy, raw = _mixed_draft()
    weights = proxy.sanitize(raw)
    base = _MLX + "logit_correction.down_proj."
    if defect == "missing_bias":
        del weights[base + "biases"]
    elif defect == "bad_bias":
        weights[base + "biases"] = mx.full((128, 1), float("inf"), dtype=mx.bfloat16)
    elif defect == "wrong_group":
        weights[base + "scales"] = mx.ones((128, 2), dtype=mx.bfloat16)
    elif defect == "dense_bias":
        weights[base + "weight"] = mx.ones((128, 128), dtype=mx.bfloat16)
    with pytest.raises(ValueError, match=base):
        proxy.sanitize(weights)


@pytest.mark.parametrize("anchor", [False, True])
@pytest.mark.parametrize("slots", [-1, 6, 7.5, True, "7"])
def test_slot_scales_must_cover_every_draft_index(anchor, slots):
    proxy = _SanitizeProxy(
        dfly_sample_from_anchor=anchor, dfly_logit_correction_num_slots=slots
    )
    with pytest.raises(ValueError, match="slots"):
        _dfly_config(proxy.config)


@pytest.mark.parametrize("slots", [None, 0, 7, 8])
def test_slot_scaling_can_be_absent_exact_or_overprovisioned(slots):
    proxy = _SanitizeProxy(dfly_logit_correction_num_slots=slots)
    assert _dfly_config(proxy.config).logit_correction_num_slots == (slots or 0)


@pytest.mark.parametrize(
    "flag",
    [
        "dfly_enable_hidden_correction",
        "dfly_enable_logit_correction",
        "dfly_sample_from_anchor",
        "dfly_has_own_lm_head",
        "dfly_enable_lm_head_fp32",
    ],
)
def test_draft_flags_reject_truthy_strings(flag):
    proxy = _SanitizeProxy(**{flag: "false"})
    with pytest.raises(ValueError, match=flag):
        _dfly_config(proxy.config)


@pytest.mark.parametrize("anchor", [False, True])
@pytest.mark.parametrize(
    "hidden, logit, expected_hidden",
    [
        (None, False, True),
        (None, True, False),
        (False, False, False),
        (True, False, True),
    ],
)
def test_anchor_does_not_select_correction(anchor, hidden, logit, expected_hidden):
    proxy = _SanitizeProxy(
        dfly_sample_from_anchor=anchor,
        dfly_enable_hidden_correction=hidden,
        dfly_enable_logit_correction=logit,
    )
    cfg = _dfly_config(proxy.config)
    assert cfg.sample_from_anchor is anchor
    assert cfg.enable_hidden_correction is expected_hidden
    assert cfg.enable_logit_correction is logit
    assert not cfg.has_own_lm_head


def test_private_head_does_not_allow_two_corrections():
    proxy = _SanitizeProxy(
        dfly_has_own_lm_head=True, dfly_enable_hidden_correction=True
    )
    with pytest.raises(ValueError, match="cannot enable both"):
        _dfly_config(proxy.config)
