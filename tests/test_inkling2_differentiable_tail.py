# SPDX-License-Identifier: Apache-2.0
"""Tests for Inkling 2 pure-MLX differentiable tail autograd mode."""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from omlx.lora_adapters import InklingLoRASegment  # noqa: E402
from omlx.patches.inkling2 import differentiable_tail, is_differentiable  # noqa: E402
from omlx.patches.inkling2.model import Inkling2TextModel, TextArgs  # noqa: E402


def test_inkling2_differentiable_tail_autograd():
    mx.random.seed(19)
    text_args = TextArgs(
        hidden_size=32,
        num_hidden_layers=2,
        vocab_size=64,
        unpadded_vocab_size=64,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        swa_num_attention_heads=2,
        swa_num_key_value_heads=1,
        swa_head_dim=16,
        sliding_window_size=8,
        d_rel=4,
        rel_extent=8,
        local_layer_ids=[0],
        sconv_kernel_size=2,
        n_layers_per_attn_res_block=2,
        n_routed_experts=4,
        num_experts_per_tok=2,
        intermediate_size=16,
        expert_formats=["nvfp4", "nvfp4"],
    )
    body = Inkling2TextModel(text_args)
    mx.eval(body.parameters())

    lora_params = {
        idx: {
            name: (
                mx.full((2, in_d), 0.05, dtype=mx.bfloat16),
                mx.full((2, out_d), 0.05, dtype=mx.bfloat16),
            )
            for name, in_d, out_d in (
                ("q_proj", 32, 32),
                ("k_proj", 32, 16),
                ("v_proj", 32, 16),
            )
        }
        for idx in (0, 1)
    }
    toks = mx.array([[1, 2, 3, 4]], dtype=mx.int32)

    def loss_fn(params):
        for idx, projs in params.items():
            for name, (a, b) in projs.items():
                setattr(body.layers[idx].attn, f"lora_{name}", InklingLoRASegment(a, b))
        try:
            with differentiable_tail():
                assert is_differentiable() is True
                h = body(toks, None, None, capture={})
            return mx.mean(h.astype(mx.float32) ** 2)
        finally:
            for idx, projs in params.items():
                for name in projs:
                    setattr(body.layers[idx].attn, f"lora_{name}", None)

    assert is_differentiable() is False
    loss, grads = mx.value_and_grad(loss_fn)(lora_params)
    mx.eval(loss, grads)
    assert is_differentiable() is False
    assert np.isfinite(float(loss.item()))
    for layer_g in grads.values():
        for ga, gb in layer_g.values():
            for g in (ga, gb):
                assert not bool(mx.any(mx.isnan(g)).item())
                assert float(mx.max(mx.abs(g)).item()) > 0.0


def test_inkling2_differentiable_tail_matches_metal_forward_bit_exact():
    mx.random.seed(23)
    text_args = TextArgs(
        hidden_size=32,
        num_hidden_layers=2,
        vocab_size=64,
        unpadded_vocab_size=64,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        swa_num_attention_heads=2,
        swa_num_key_value_heads=1,
        swa_head_dim=16,
        sliding_window_size=8,
        d_rel=4,
        rel_extent=8,
        local_layer_ids=[0],
        sconv_kernel_size=2,
        n_layers_per_attn_res_block=2,
        n_routed_experts=32,
        num_experts_per_tok=4,
        intermediate_size=16,
        expert_formats=["nvfp4", "nvfp4"],
    )
    body = Inkling2TextModel(text_args)
    mx.eval(body.parameters())

    toks = mx.array([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]], dtype=mx.int32)
    h_metal = body(toks, None, None, capture={})
    with differentiable_tail():
        h_diff = body(toks, None, None, capture={})
    mx.eval(h_metal, h_diff)
    assert float(mx.max(mx.abs(h_metal.astype(mx.float32) - h_diff.astype(mx.float32))).item()) == 0.0
