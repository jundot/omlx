# SPDX-License-Identifier: Apache-2.0
"""Checkpoint-layout regressions for the Hy4.1 Flash DFly2.1 drafter."""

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


def _native_weights():
    # Released HY4.1 Flash header, scaled down to two layers with asymmetric
    # dimensions to expose transposition errors. Correction width differs
    # from hidden size to catch an accidental legacy 1x-width assumption.
    layer = {
        "input_layernorm.weight": (8,),
        "mlp.down_proj.weight": (8, 24),
        "mlp.gate_proj.weight": (24, 8),
        "mlp.up_proj.weight": (24, 8),
        "post_attention_layernorm.weight": (8,),
        "self_attn.kv_a_layernorm.weight": (5,),
        "self_attn.kv_a_proj_with_mqa.weight": (7, 8),
        "self_attn.kv_b_proj.weight": (14, 5),
        "self_attn.learnable_sink_param": (2,),
        "self_attn.linear_gate.weight": (8, 8),
        "self_attn.o_proj.weight": (8, 8),
        "self_attn.post_proj_norm.weight": (8,),
        "self_attn.q_a_layernorm.weight": (6,),
        "self_attn.q_a_proj.weight": (6, 8),
        "self_attn.q_b_proj.weight": (10, 6),
    }
    root = {
        "final_norm.weight": (8,),
        "mtp_fusion.eh_proj.weight": (8, 16),
        "mtp_fusion.enorm.weight": (8,),
        "mtp_fusion.gate": (8,),
        "mtp_fusion.gate1": (8,),
        "mtp_fusion.gate2": (8,),
        "mtp_fusion.hnorm.weight": (8,),
        "logit_correction.down_proj.weight": (3, 9),
        "logit_correction.embed_norm.weight": (8,),
        "logit_correction.gate_proj.weight": (9, 16),
        "logit_correction.hidden_norm.weight": (8,),
        "logit_correction.out_proj.weight": (32, 3),
        "logit_correction.slot_scale": (7,),
        "logit_correction.up_proj.weight": (9, 16),
        "confidence_head.proj.weight": (1, 11),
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
    class Target(nn.Module):
        def configure_mtp(self, enabled):
            self.enabled = enabled

    proxy = _SanitizeProxy()
    lm = proxy.language_model = Target()
    lm["dfly"] = nn.Module()
    lm.configure_mtp(True)
    key = "model.embed_tokens.weight"
    weights = {("language_model." if converted else "") + key: mx.zeros((32, 8))}
    if has_draft:
        weights.update(_SanitizeProxy().sanitize(_native_weights()))
    result = proxy.sanitize(weights)
    if converted:
        assert result is weights
    assert ("dfly" in lm) is has_draft
    assert lm.enabled is has_draft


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
def test_private_head_requires_dense_bf16(prefix, defect):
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
