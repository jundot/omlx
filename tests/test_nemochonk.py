# SPDX-License-Identifier: Apache-2.0
"""Tests for NemoChonk (Mistral 5) mlx-lm registration and native MTP support."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import pytest

from omlx.patches.mlx_lm_mtp import (
    apply_mlx_lm_mtp_patch,
    set_mtp_active,
    set_mtp_depth,
)
from omlx.patches.nemochonk import apply_nemochonk_patch
from omlx.utils.model_loading import _has_mtp_heads, _is_mtp_compatible


def _tiny_config(with_mtp: bool = True) -> dict:
    cfg = {
        "model_type": "nemochonk",
        "vocab_size": 256,
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 6,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "head_dim": 32,
        "rms_norm_eps": 1e-5,
        "hybrid_layer_pattern": "M-*EME",
        "gdp": {
            "n_qk_heads": 2,
            "n_v_heads": 2,
            "qk_head_dim": 32,
            "v_head_dim": 32,
            "conv_kernel_size": 4,
            "num_householder": 3,
            "decay": {"activation": "softplus", "lower_bound": None},
        },
        "dsa": {"topk": 4, "n_heads": 2, "head_dim": 32, "norm_eps": 1e-6},
        "moe": {
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "routed_scale": 3.16,
            "expert_hidden_dim": 64,
            "expert_latent_dim": 32,
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "router_bias_space": "score",
        },
        "residual": {
            "wide_residual": {
                "num_residuals": 3,
                "retention": {"init": 0.999, "max_forget": 0.1},
            }
        },
    }
    if with_mtp:
        cfg["mtp"] = {
            "n_layers": 1,
            "depth": 3,
            "dsa": {"topk": 4, "n_heads": 2, "head_dim": 32, "norm_eps": 1e-6},
        }
    return cfg


def test_nemochonk_mtp_config_detection():
    cfg_mtp = _tiny_config(with_mtp=True)
    cfg_no = _tiny_config(with_mtp=False)
    assert _has_mtp_heads(cfg_mtp)
    assert _is_mtp_compatible(cfg_mtp, "nemochonk")
    assert not _has_mtp_heads(cfg_no)
    assert not _is_mtp_compatible(cfg_no, "nemochonk")


def test_nemochonk_forward_sparse_and_quant():
    apply_nemochonk_patch()
    import mlx_lm.models.nemochonk as nc

    set_mtp_active(False)
    args = nc.ModelArgs.from_dict(_tiny_config(with_mtp=False))
    model = nc.Model(args)
    mx.eval(model.parameters())

    x = mx.array([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=mx.int32)
    full = model(x)
    cache = model.make_cache()
    _ = model(x[:, :-1], cache=cache)
    step = model(x[:, -1:], cache=cache)
    mx.eval(full, step)
    assert mx.allclose(full[:, -1, :], step[:, 0, :], atol=1e-2).item()

    nn.quantize(
        model,
        group_size=32,
        bits=4,
        mode="mxfp4",
        class_predicate=lambda p, m: hasattr(m, "to_quantized") and "switch_mlp" in p,
    )
    q_out = model(x)
    mx.eval(q_out)
    assert q_out.shape == (1, 8, 256)
    assert mx.all(mx.isfinite(q_out)).item()


def test_nemochonk_mtp_hooks_and_partial_rollback():
    apply_nemochonk_patch()
    assert apply_mlx_lm_mtp_patch()
    import mlx_lm.models.nemochonk as nc

    set_mtp_active(True)
    set_mtp_depth(3)
    try:
        args = nc.ModelArgs.from_dict(_tiny_config(with_mtp=True))
        model = nc.Model(args)
        mx.eval(model.parameters())
    finally:
        set_mtp_active(False)

    assert hasattr(model, "mtp")
    assert getattr(model, "_omlx_mtp_decode_enabled", False)
    assert getattr(model, "_omlx_mtp_chain", False)

    # Verify partial rollback after a 4-token verify batch matches running 2 tokens directly.
    prefix = mx.array([[1, 2, 3, 4, 5, 6]], dtype=mx.int32)
    verify_batch = mx.array([[7, 8, 9, 10]], dtype=mx.int32)
    next_tok = mx.array([[11]], dtype=mx.int32)

    cache_ref = model.make_cache()
    _ = model(prefix, cache=cache_ref)
    _ = model(verify_batch[:, :2], cache=cache_ref)
    ref_next = model(next_tok, cache=cache_ref)

    cache_rb = model.make_cache()
    _ = model(prefix, cache=cache_rb)
    v_logits, v_hidden = model(verify_batch, cache=cache_rb, return_hidden=True)
    mx.eval(v_logits, v_hidden)
    assert model.mtp_partial_rollback(cache_rb, accepted=1, num_drafts=3)
    rb_next = model(next_tok, cache=cache_rb)
    mx.eval(ref_next, rb_next)
    assert mx.allclose(ref_next, rb_next, atol=1e-2).item()

    # Verify mtp_forward runs and returns (logits, hidden).
    mtp_cache = model.make_mtp_cache()
    m_logits, m_hidden = model.mtp_forward(
        v_hidden[:, :1, :], verify_batch[:, :1], mtp_cache, return_hidden=True
    )
    mx.eval(m_logits, m_hidden)
    assert m_logits.shape == (1, 1, 256)
    assert m_hidden.shape == (1, 1, 128)


def test_mistral_think_tags_streaming():
    from omlx.api.thinking import ThinkingParser, extract_thinking

    # Non-streaming extraction
    t, c = extract_thinking("[THINK]step 1[/THINK]answer [1, 2]")
    assert t == "step 1"
    assert c == "answer [1, 2]"

    # Streaming across split tag boundaries and normal brackets
    parser = ThinkingParser()
    chunks = ["[TH", "INK]plan [a]", " done[/TH", "INK]result [1, 2] [link](x)"]
    t_parts, c_parts = [], []
    for ch in chunks:
        td, cd = parser.feed(ch)
        t_parts.append(td)
        c_parts.append(cd)
    td, cd = parser.finish()
    t_parts.append(td)
    c_parts.append(cd)
    assert "".join(t_parts) == "plan [a] done"
    assert "".join(c_parts) == "result [1, 2] [link](x)"


def test_nemochonk_uses_native_reasoning_content():
    from omlx.api.utils import uses_native_reasoning_content

    assert uses_native_reasoning_content(config_model_type="nemochonk")
    assert uses_native_reasoning_content(engine_model_type="nemochonk")
