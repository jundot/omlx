# SPDX-License-Identifier: Apache-2.0
"""Tests for Mistral Large 5 (NemoChonk) INT8-activation (A8) prefill."""

import copy

import mlx.core as mx
import mlx.nn as nn
import pytest

from omlx.cache.paged_ssd_cache import numerics_revision_for_model
from omlx.custom_kernels.quant_matmul import fast as quant_fast
from omlx.patches.deepseek_v41.a8 import _PLAN
from omlx.patches.mistral_large5 import a8 as ml5_a8
from omlx.patches.mistral_large5.config import ModelConfig, TextConfig, VisionConfig
from omlx.patches.mistral_large5.model import Model
from omlx.patches.mistral_large5.moe import SwitchClampedReLU2MLP

needs_a8 = pytest.mark.skipif(
    not quant_fast.oq_a8_available() or mx.default_device() != mx.gpu,
    reason="requires native oQ A8 NAX kernels on GPU",
)


def _a8_test_config(*, with_vision: bool = True) -> ModelConfig:
    text = TextConfig(
        vocab_size=256,
        hidden_size=128,
        num_attention_heads=4,
        head_dim=64,
        intermediate_size=256,
        hybrid_layer_pattern="M-M*E",
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        n_routed_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        moe_latent_size=128,
        index_topk=64,
        index_head_dim=64,
        mtp_config={
            "n_layers": 1,
            "depth": 3,
            "norm_strategy": "megatron",
            "is_moe": True,
            "shortcut_moe": True,
            "dsa": {"topk": 64, "n_heads": 4, "head_dim": 64, "norm_eps": 1e-6},
        },
    )
    vis = (
        VisionConfig(
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=1,
            num_attention_heads=4,
            head_dim=16,
            image_size=56,
        )
        if with_vision
        else None
    )
    return ModelConfig(text_config=text, vision_config=vis)


def _quantize_like_oq4e(model: Model, *, routed_mode: str = "mxfp4") -> None:
    model.set_dtype(mx.bfloat16)
    skip_suffixes = (
        ".mlp.gate",
        ".self_attn.w_decay_beta",
        ".self_attn.conv1d",
        ".indexer.wk",
        ".indexer.weights_proj",
    )

    def predicate(path: str, module: nn.Module):
        if path.startswith(("vision_tower", "multi_modal_projector")):
            return False
        if path.endswith(skip_suffixes):
            return False
        if path.endswith((".switch_mlp.w1", ".switch_mlp.w2")):
            if routed_mode == "mxfp4":
                return {"group_size": 32, "bits": 4, "mode": "mxfp4"}
            return {"group_size": 64, "bits": 4, "mode": "affine"}
        if isinstance(module, (nn.Linear, nn.Embedding)):
            return {"group_size": 64, "bits": 8, "mode": "affine"}
        return False

    nn.quantize(model, class_predicate=predicate)
    mx.eval(model.parameters())


def _clone_model(model: Model) -> Model:
    clone = Model(copy.deepcopy(model.config))
    if "mtp" in model.language_model:
        clone.language_model.attach_mtp()
    _quantize_like_oq4e(clone)
    clone.load_weights(list(nn.utils.tree_flatten(model.parameters())), strict=True)
    mx.eval(clone.parameters())
    clone.eval()
    return clone


@needs_a8
def test_tag_selects_expected_backbone_modules_only() -> None:
    model = Model(_a8_test_config(with_vision=True))
    model.language_model.attach_mtp()
    _quantize_like_oq4e(model)

    tagged = ml5_a8.tag(model, min_tokens=128)

    dense_tagged = sorted(
        name for name, m in model.named_modules() if hasattr(m, _PLAN)
    )
    routed_tagged = sorted(
        name for name, m in model.named_modules() if hasattr(m, ml5_a8._ROUTED)
    )

    expected_dense = sorted(
        [
            "language_model.model.layers.0.self_attn.wqkv_gate",
            "language_model.model.layers.0.self_attn.o_proj",
            "language_model.model.layers.0.mlp.w1",
            "language_model.model.layers.0.mlp.w2",
            "language_model.model.layers.1.self_attn.wqkv_gate",
            "language_model.model.layers.1.self_attn.o_proj",
            "language_model.model.layers.2.self_attn.qkv_proj",
            "language_model.model.layers.2.self_attn.o_proj",
            "language_model.model.layers.2.mlp.routed_expert_down_proj",
            "language_model.model.layers.2.mlp.routed_expert_up_proj",
            "language_model.model.layers.2.mlp.shared_experts.w1",
            "language_model.model.layers.2.mlp.shared_experts.w2",
        ]
    )
    assert dense_tagged == expected_dense
    assert routed_tagged == ["language_model.model.layers.2.mlp.switch_mlp"]
    assert tagged == len(expected_dense) + 1

    lm = model.language_model
    assert not hasattr(lm.lm_head, _PLAN)
    assert not hasattr(lm.model.layers[2].self_attn.indexer.wq_b, _PLAN)
    assert not hasattr(lm.model.layers[2].mlp.gate, _PLAN)
    assert not any(hasattr(m, _PLAN) for _, m in lm.mtp.named_modules())
    assert not any(hasattr(m, ml5_a8._ROUTED) for _, m in lm.mtp.named_modules())
    assert not any(hasattr(m, _PLAN) for _, m in model.vision_tower.named_modules())

    model_skip = Model(_a8_test_config(with_vision=False))
    _quantize_like_oq4e(model_skip)
    switch = model_skip.language_model.model.layers[2].mlp.switch_mlp
    switch.offloaded = True
    ml5_a8.tag(model_skip, min_tokens=128)
    assert not hasattr(switch, ml5_a8._ROUTED)

    class _CompactLike(SwitchClampedReLU2MLP):
        pass

    switch.offloaded = False
    switch.__class__ = _CompactLike
    ml5_a8.tag(model_skip, min_tokens=128)
    assert not hasattr(switch, ml5_a8._ROUTED)


@needs_a8
def test_cache_numerics_revision_stamps_a8_prefill() -> None:
    model = Model(_a8_test_config(with_vision=False))
    _quantize_like_oq4e(model)
    assert numerics_revision_for_model(model) is None

    ml5_a8.tag(model, min_tokens=128)
    assert numerics_revision_for_model(model) == "a8-prefill-1"

    model2 = Model(_a8_test_config(with_vision=False))
    _quantize_like_oq4e(model2)
    object.__setattr__(
        model2.language_model.model.layers[2].mlp.switch_mlp,
        ml5_a8._ROUTED,
        (128, "mxfp4"),
    )
    assert numerics_revision_for_model(model2) == "a8-prefill-1"


@needs_a8
@pytest.mark.parametrize("routed_mode", ["mxfp4", "affine"])
def test_switch_mlp_a8_matches_a16_and_falls_back_for_short_rows(
    routed_mode: str,
) -> None:
    mx.random.seed(7)
    switch_ref = SwitchClampedReLU2MLP(128, 256, 8, clamp_scale=16.0)
    if routed_mode == "mxfp4":
        q_spec = {"group_size": 32, "bits": 4, "mode": "mxfp4"}
    else:
        q_spec = {"group_size": 64, "bits": 4, "mode": "affine"}
    nn.quantize(switch_ref, class_predicate=lambda _p, _m: q_spec)
    mx.eval(switch_ref.parameters())
    switch_ref.eval()

    switch_a8 = SwitchClampedReLU2MLP(128, 256, 8, clamp_scale=16.0)
    nn.quantize(switch_a8, class_predicate=lambda _p, _m: q_spec)
    switch_a8.load_weights(
        list(nn.utils.tree_flatten(switch_ref.parameters())), strict=True
    )
    mx.eval(switch_a8.parameters())
    switch_a8.eval()
    object.__setattr__(switch_a8, ml5_a8._ROUTED, (128, routed_mode))

    x_short = (mx.random.normal((1, 4, 128)) * 0.5).astype(mx.bfloat16)
    idx_short = mx.random.randint(0, 8, (1, 4, 2)).astype(mx.uint32)
    sc_short = mx.full((1, 4, 2), 0.5, dtype=mx.float32)
    y_ref_s = switch_ref(x_short, idx_short, scores=sc_short, weighted_sum=True)
    y_a8_s = switch_a8(x_short, idx_short, scores=sc_short, weighted_sum=True)
    mx.eval(y_ref_s, y_a8_s)
    assert mx.array_equal(y_ref_s, y_a8_s).item()

    x_long = (mx.random.normal((1, 128, 128)) * 0.5).astype(mx.bfloat16)
    idx_long = mx.random.randint(0, 8, (1, 128, 2)).astype(mx.uint32)
    sc_long = mx.full((1, 128, 2), 0.5, dtype=mx.float32)
    y_ref_l = switch_ref(x_long, idx_long, scores=sc_long, weighted_sum=True).astype(
        mx.float32
    )
    y_a8_l = switch_a8(x_long, idx_long, scores=sc_long, weighted_sum=True).astype(
        mx.float32
    )
    mx.eval(y_ref_l, y_a8_l)
    assert not mx.any(mx.isnan(y_a8_l)).item()
    rel_l2 = (
        mx.linalg.norm(y_a8_l - y_ref_l) / mx.maximum(mx.linalg.norm(y_ref_l), 1e-6)
    ).item()
    assert rel_l2 < 0.05


@needs_a8
def test_full_model_prefill_a8_and_decode_bit_exact() -> None:
    mx.random.seed(13)
    model_ref = Model(_a8_test_config(with_vision=False))
    _quantize_like_oq4e(model_ref, routed_mode="mxfp4")
    model_ref.eval()
    model_a8 = _clone_model(model_ref)
    assert ml5_a8.tag(model_a8, min_tokens=128) == 13

    toks_short = mx.random.randint(0, 256, (1, 4))
    out_ref_s = model_ref(toks_short).logits
    out_a8_s = model_a8(toks_short).logits
    mx.eval(out_ref_s, out_a8_s)
    assert mx.array_equal(out_ref_s, out_a8_s).item()

    toks_long = mx.random.randint(0, 256, (1, 128))
    h_in = model_ref.language_model.model.embed_tokens(toks_long)
    s_ref = mx.broadcast_to(mx.expand_dims(h_in, -2), (1, 128, 3, 128))
    s_a8 = s_ref
    for i in range(2):
        s_ref, _ = model_ref.language_model.layers[i](s_ref)
        s_a8, _ = model_a8.language_model.layers[i](s_a8)
        mx.eval(s_ref, s_a8)
        r_l = s_ref.astype(mx.float32)
        a_l = s_a8.astype(mx.float32)
        cos_l = (mx.sum(r_l * a_l) / (mx.linalg.norm(r_l) * mx.linalg.norm(a_l))).item()
        assert cos_l > 0.999

    out_ref_l = model_ref(toks_long).logits.astype(mx.float32)
    out_a8_l = model_a8(toks_long).logits.astype(mx.float32)
    mx.eval(out_ref_l, out_a8_l)
    assert not mx.any(mx.isnan(out_a8_l)).item()
    cos = (
        mx.sum(out_ref_l * out_a8_l)
        / (mx.linalg.norm(out_ref_l) * mx.linalg.norm(out_a8_l))
    ).item()
    assert cos > 0.98
