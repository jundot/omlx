# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Qwen4-Exp QSA INT8 KV cache (QSAQuantizedKVCache & BatchQSAQuantizedKVCache)."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import pytest

from omlx.cache.paged_ssd_cache import (
    _QSA_QUANTIZED_FORMAT_VERSION,
    PagedSSDBlockMetadata,
    PagedSSDCacheManager,
    _cache_compat_signature,
)
from omlx.cache.type_handlers import (
    CacheType,
    Qwen4BatchQSAQuantizedKVCacheHandler,
    Qwen4QSAQuantizedKVCacheHandler,
)
from omlx.cache.type_registry import CacheTypeRegistry
from omlx.memory_monitor import (
    collect_kv_layer_specs,
    estimate_qwen4_exp_kv_bytes_per_token,
)
from omlx.model_settings import ModelSettings
from omlx.patches.mlx_vlm_qwen4_exp_compat import (
    apply_mlx_vlm_qwen4_exp_compat_patch,
)

apply_mlx_vlm_qwen4_exp_compat_patch()

from mlx_vlm.models.qwen4_exp import language as q4_language  # noqa: E402
from mlx_vlm.models.qwen4_exp import qsa_fast, qsa_nax  # noqa: E402
from mlx_vlm.models.qwen4_exp.cache import BatchQuantizedKVCache  # noqa: E402
from mlx_vlm.models.qwen4_exp.config import TextConfig  # noqa: E402
from mlx_vlm.models.qwen4_exp.language import (  # noqa: E402
    BatchQSAKVCache,
    BatchQSAQuantizedKVCache,
    LanguageModel,
    QSAKVCache,
    QSAQuantizedKVCache,
    Qwen4ExpAttention,
    configure_qsa_kv_runtime,
)


def _make_small_text_config(
    *,
    num_attention_heads: int = 16,
    num_key_value_heads: int = 2,
    head_dim: int = 256,
    indexer_budget: int = 2048,
    indexer_compress_ratio: int = 4,
) -> TextConfig:
    return TextConfig(
        model_type="qwen4_exp",
        hidden_size=512,
        num_hidden_layers=2,
        num_attention_heads=num_attention_heads,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        linear_conv_kernel_dim=4,
        num_experts=4,
        num_experts_per_tok=2,
        shared_expert_intermediate_size=256,
        moe_intermediate_size=256,
        rms_norm_eps=1e-6,
        vocab_size=1024,
        num_key_value_heads=num_key_value_heads,
        max_position_embeddings=262144,
        head_dim=head_dim,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=indexer_budget,
        indexer_compress_ratio=indexer_compress_ratio,
        layer_types=["linear_attention", "full_attention"],
        ple_layer_ids=[],
    )


def _forbid_unfused_qsdpa(*args, **kwargs):
    raise AssertionError(
        "Unfused quantized_scaled_dot_product_attention must not be called"
    )


# ---------------------------------------------------------------------------
# 1. 1-pass Metal _gather_dequant_q8_kv_rows bit-exactness (strided + 2D/3D)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("ndim", [2, 3])
def test_gather_dequant_q8_kv_rows_bit_exact_strided(batch: int, ndim: int):
    mx.random.seed(42 + batch * 10 + ndim)
    kvh, capacity, used, dim = 2, 1024, 600, 256
    raw = mx.random.normal((batch, kvh, capacity, dim)).astype(mx.bfloat16)
    w, s, b = mx.quantize(raw, group_size=64, bits=8, mode="affine")
    # Non-contiguous strided slice (simulates cache spare capacity)
    kv_strided = (w[..., :used, :], s[..., :used, :], b[..., :used, :])

    if ndim == 2:
        indices = mx.random.randint(0, used, shape=(batch, 129), dtype=mx.int32)
    else:
        indices = mx.random.randint(0, used, shape=(batch, 5, 37), dtype=mx.int32)

    got = qsa_fast._gather_dequant_q8_kv_rows(
        kv_strided, indices, out_dtype=mx.bfloat16
    )
    ref = qsa_fast._portable_gather_dequant_q8_kv_rows(
        kv_strided, indices, out_dtype=mx.bfloat16
    )
    mx.eval(got, ref)
    assert got.shape == ref.shape
    assert got.dtype == mx.bfloat16
    max_diff = float(
        mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item()
    )
    assert max_diff == 0.0


# ---------------------------------------------------------------------------
# 2. M5 Max NAX sparse_gqa_attention_q8 parity (including strided views)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not qsa_nax.nax_available(), reason="NAX tensor units unavailable")
@pytest.mark.parametrize("gqa", [8, 12])
@pytest.mark.parametrize("lq,tail", [(1, 0), (2, 1), (32, 2), (64, 3)])
def test_qsa_nax_sparse_gqa_attention_q8_parity(gqa: int, lq: int, tail: int):
    mx.random.seed(100 + gqa * 17 + lq * 3 + tail)
    kvh = 2
    heads = kvh * gqa
    kl = 4096 + tail
    capacity = 8192  # strided spare capacity
    q_offset = kl - lq

    q = (mx.random.normal((1, heads, lq, 256)) * 0.25).astype(mx.bfloat16)
    k_full = (mx.random.normal((1, kvh, capacity, 256)) * 0.25).astype(mx.bfloat16)
    v_full = (mx.random.normal((1, kvh, capacity, 256)) * 0.25).astype(mx.bfloat16)

    kw, ks, kb = mx.quantize(k_full, group_size=64, bits=8, mode="affine")
    vw, vs, vb = mx.quantize(v_full, group_size=64, bits=8, mode="affine")
    k_q8 = (kw[..., :kl, :], ks[..., :kl, :], kb[..., :kl, :])
    v_q8 = (vw[..., :kl, :], vs[..., :kl, :], vb[..., :kl, :])

    # Reference uses exact dequantized K/V on the existing BF16 NAX kernel
    k_deq = mx.dequantize(*k_q8, group_size=64, bits=8, mode="affine").astype(
        mx.bfloat16
    )
    v_deq = mx.dequantize(*v_q8, group_size=64, bits=8, mode="affine").astype(
        mx.bfloat16
    )

    max_complete = (q_offset + 1) // 4
    sel_rows = []
    for row in range(lq):
        complete = (q_offset + row + 1) // 4
        # Pick 512 distinct ascending blocks within [0, complete)
        step = max(1, complete // 512)
        picks = [min(complete - 1, i * step) for i in range(512)]
        sel_rows.append(picks)
    sel = mx.array([sel_rows], dtype=mx.int32)
    assert max_complete >= 512

    got = qsa_nax.sparse_gqa_attention_q8(q, k_q8, v_q8, sel, q_offset=q_offset)
    ref = qsa_nax.sparse_gqa_attention(q, k_deq, v_deq, sel, q_offset=q_offset)
    mx.eval(got, ref)
    assert got.shape == ref.shape
    max_diff = float(
        mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item()
    )
    assert max_diff < 1e-3, f"max_diff={max_diff} (gqa={gqa}, lq={lq}, tail={tail})"


# ---------------------------------------------------------------------------
# 3. Non-NAX (M1-M4) portable fallback query_chunk & parity check
# ---------------------------------------------------------------------------


def test_non_nax_portable_q8_path_keeps_bounded_chunk_and_matches():
    mx.random.seed(7)
    kvh, heads, dim, idx_dim = 2, 16, 256, 128
    key_tokens, query_tokens = 2200, 32

    q = (mx.random.normal((1, heads, query_tokens, dim)) * 0.2).astype(mx.bfloat16)
    k_f = (mx.random.normal((1, kvh, key_tokens, dim)) * 0.2).astype(mx.bfloat16)
    v_f = (mx.random.normal((1, kvh, key_tokens, dim)) * 0.2).astype(mx.bfloat16)
    k_q8 = mx.quantize(k_f, group_size=64, bits=8, mode="affine")
    v_q8 = mx.quantize(v_f, group_size=64, bits=8, mode="affine")
    k_deq = mx.dequantize(*k_q8, group_size=64, bits=8, mode="affine").astype(
        mx.bfloat16
    )
    v_deq = mx.dequantize(*v_q8, group_size=64, bits=8, mode="affine").astype(
        mx.bfloat16
    )

    index_q = (mx.random.normal((1, query_tokens, 4, idx_dim)) * 0.2).astype(
        mx.bfloat16
    )
    index_k = (mx.random.normal((1, key_tokens, idx_dim)) * 0.2).astype(mx.bfloat16)
    pos = mx.arange(key_tokens, dtype=mx.int32)[None]
    pooled = (mx.random.normal((1, key_tokens // 4, idx_dim)) * 0.2).astype(mx.bfloat16)

    seen_chunks: list[int] = []
    orig_gather = qsa_fast._gather_dequant_q8_kv_rows

    def _spy_gather(kv, indices, out_dtype=mx.bfloat16):
        if indices.ndim == 3:
            seen_chunks.append(int(indices.shape[1]))
        return orig_gather(kv, indices, out_dtype=out_dtype)

    with (
        patch.object(qsa_nax, "nax_available", return_value=False),
        patch.object(qsa_fast, "_gather_dequant_q8_kv_rows", side_effect=_spy_gather),
    ):
        out_q8 = qsa_fast.contiguous_causal_gathered_qsa(
            q,
            k_q8,
            v_q8,
            index_q,
            index_k,
            pos,
            num_query_heads=heads,
            num_key_value_heads=kvh,
            head_dim=dim,
            indexer_head_dim=idx_dim,
            compress_ratio=4,
            token_budget=2048,
            index_key_norm=lambda x: x,
            apply_index_rope=lambda x, p: x,
            pooled_index_keys=pooled,
        )

    out_ref = qsa_fast.contiguous_causal_gathered_qsa(
        q,
        k_deq,
        v_deq,
        index_q,
        index_k,
        pos,
        num_query_heads=heads,
        num_key_value_heads=kvh,
        head_dim=dim,
        indexer_head_dim=idx_dim,
        compress_ratio=4,
        token_budget=2048,
        index_key_norm=lambda x: x,
        apply_index_rope=lambda x, p: x,
        pooled_index_keys=pooled,
    )
    mx.eval(out_q8, out_ref)
    assert seen_chunks and max(seen_chunks) <= 32
    max_diff = float(
        mx.max(mx.abs(out_q8.astype(mx.float32) - out_ref.astype(mx.float32))).item()
    )
    assert max_diff < 2e-2


# ---------------------------------------------------------------------------
# 4. Qwen4ExpAttention all paths: parity & 0 unfused Q-SDPA calls
# ---------------------------------------------------------------------------


def test_qwen4_attention_all_paths_zero_unfused_qsdpa():
    mx.random.seed(123)
    cfg = _make_small_text_config()
    attn = Qwen4ExpAttention(cfg)
    attn.set_dtype(mx.bfloat16)

    import mlx_lm.models.base as mlxlm_base
    import mlx_vlm.models.base as mlxvlm_base

    with (
        patch.object(
            mlxlm_base,
            "quantized_scaled_dot_product_attention",
            side_effect=_forbid_unfused_qsdpa,
        ),
        patch.object(
            mlxvlm_base,
            "quantized_scaled_dot_product_attention",
            side_effect=_forbid_unfused_qsdpa,
        ),
    ):
        # A. Dense <= 2K prefill + decode + short MTP verify
        cache_q8 = QSAQuantizedKVCache(group_size=64, bits=8)
        cache_bf16 = QSAKVCache()

        x_prefill = (mx.random.normal((1, 64, cfg.hidden_size)) * 0.1).astype(
            mx.bfloat16
        )
        y_q8 = attn(x_prefill, mask="causal", cache=cache_q8)
        y_bf = attn(x_prefill, mask="causal", cache=cache_bf16)
        mx.eval(y_q8, y_bf)
        assert (
            float(
                mx.max(mx.abs(y_q8.astype(mx.float32) - y_bf.astype(mx.float32))).item()
            )
            < 5e-2
        )

        # Short decode (<= 2K)
        x_dec = (mx.random.normal((1, 1, cfg.hidden_size)) * 0.1).astype(mx.bfloat16)
        yd_q8 = attn(x_dec, mask=None, cache=cache_q8)
        yd_bf = attn(x_dec, mask=None, cache=cache_bf16)
        mx.eval(yd_q8, yd_bf)
        assert (
            float(
                mx.max(
                    mx.abs(yd_q8.astype(mx.float32) - yd_bf.astype(mx.float32))
                ).item()
            )
            < 5e-2
        )

        # Short MTP verify (<= 2K, target_verify=True — previously fell into _VERIFIER._attention)
        x_ver = (mx.random.normal((1, 3, cfg.hidden_size)) * 0.1).astype(mx.bfloat16)
        yv_q8 = attn(x_ver, mask="causal", cache=cache_q8, target_verify=True)
        yv_bf = attn(x_ver, mask="causal", cache=cache_bf16, target_verify=True)
        mx.eval(yv_q8, yv_bf)
        assert (
            float(
                mx.max(
                    mx.abs(yv_q8.astype(mx.float32) - yv_bf.astype(mx.float32))
                ).item()
            )
            < 5e-2
        )

        # B. Short batched left_padded_decode (<= 2K, B=2)
        c0 = QSAQuantizedKVCache(group_size=64, bits=8)
        c1 = QSAQuantizedKVCache(group_size=64, bits=8)
        attn(
            (mx.random.normal((1, 20, cfg.hidden_size)) * 0.1).astype(mx.bfloat16),
            mask="causal",
            cache=c0,
        )
        attn(
            (mx.random.normal((1, 12, cfg.hidden_size)) * 0.1).astype(mx.bfloat16),
            mask="causal",
            cache=c1,
        )
        b_q8 = BatchQSAQuantizedKVCache.merge([c0, c1])
        x_bdec = (mx.random.normal((2, 1, cfg.hidden_size)) * 0.1).astype(mx.bfloat16)
        yb_q8 = attn(x_bdec, mask="left_padded_decode", cache=b_q8)
        mx.eval(yb_q8)
        assert yb_q8.shape == (2, 1, cfg.hidden_size)
        assert not bool(mx.any(mx.isnan(yb_q8)).item())

        # C. Long (> 2,051) gathered prefill, short 2..15 follow-up, decode, row-exact verify,
        #    3-D non-broadcast MRoPE fallback, and B=2 gathered batch + wide batch prefill
        cache_long_q8 = QSAQuantizedKVCache(group_size=64, bits=8)
        cache_long_bf = QSAKVCache()
        x_2100 = (mx.random.normal((1, 2100, cfg.hidden_size)) * 0.08).astype(
            mx.bfloat16
        )
        y_lp_q8 = attn(x_2100, mask="causal", cache=cache_long_q8)
        y_lp_bf = attn(x_2100, mask="causal", cache=cache_long_bf)
        mx.eval(y_lp_q8, y_lp_bf)
        assert getattr(cache_long_q8, "_omlx_last_prefill_gathered", False) is True
        assert (
            float(
                mx.max(
                    mx.abs(y_lp_q8.astype(mx.float32) - y_lp_bf.astype(mx.float32))
                ).item()
            )
            < 5e-2
        )

        # Short multi-turn continuation (L=4 in 2..15 at >2K context)
        x_short_turn = (mx.random.normal((1, 4, cfg.hidden_size)) * 0.08).astype(
            mx.bfloat16
        )
        y_st_q8 = attn(x_short_turn, mask="causal", cache=cache_long_q8)
        y_st_bf = attn(x_short_turn, mask="causal", cache=cache_long_bf)
        mx.eval(y_st_q8, y_st_bf)
        assert getattr(cache_long_q8, "_omlx_last_prefill_gathered", False) is True
        assert (
            float(
                mx.max(
                    mx.abs(y_st_q8.astype(mx.float32) - y_st_bf.astype(mx.float32))
                ).item()
            )
            < 5e-2
        )

        # Sparse gathered decode (L=1 at >2K context)
        x_sdec = (mx.random.normal((1, 1, cfg.hidden_size)) * 0.08).astype(mx.bfloat16)
        y_sd_q8 = attn(x_sdec, mask=None, cache=cache_long_q8)
        y_sd_bf = attn(x_sdec, mask=None, cache=cache_long_bf)
        mx.eval(y_sd_q8, y_sd_bf)
        assert (
            float(
                mx.max(
                    mx.abs(y_sd_q8.astype(mx.float32) - y_sd_bf.astype(mx.float32))
                ).item()
            )
            < 5e-2
        )

        # Row-exact gathered MTP verify (L=4 at >2K context)
        x_sver = (mx.random.normal((1, 4, cfg.hidden_size)) * 0.08).astype(mx.bfloat16)
        with patch.object(q4_language, "_row_exact_verify_armed", return_value=True):
            y_sv_q8 = attn(
                x_sver, mask="causal", cache=cache_long_q8, target_verify=True
            )
            y_sv_bf = attn(
                x_sver, mask="causal", cache=cache_long_bf, target_verify=True
            )
        mx.eval(y_sv_q8, y_sv_bf)
        assert (
            float(
                mx.max(
                    mx.abs(y_sv_q8.astype(mx.float32) - y_sv_bf.astype(mx.float32))
                ).item()
            )
            < 5e-2
        )

        # >2K multimodal 3-D non-broadcast MRoPE fallback
        mm_len = 6
        start_pos = cache_long_q8.offset
        base_p = mx.arange(start_pos, start_pos + mm_len, dtype=mx.int32)[None, :]
        mrope_3d = mx.stack([base_p, base_p, base_p + 1], axis=0)
        x_mm = (mx.random.normal((1, mm_len, cfg.hidden_size)) * 0.08).astype(
            mx.bfloat16
        )
        y_mm_q8 = attn(x_mm, mask="causal", cache=cache_long_q8, position_ids=mrope_3d)
        mx.eval(y_mm_q8)
        assert y_mm_q8.shape == (1, mm_len, cfg.hidden_size)
        assert not bool(mx.any(mx.isnan(y_mm_q8)).item())

        # >2K B=2 gathered batch (decode L=1, verify L=3, and wide batch prefill L=18)
        b_long = BatchQSAQuantizedKVCache.merge([cache_long_q8, c0])
        y_bg_dec = attn(
            (mx.random.normal((2, 1, cfg.hidden_size)) * 0.08).astype(mx.bfloat16),
            mask="left_padded_decode",
            cache=b_long,
        )
        y_bg_ver = attn(
            (mx.random.normal((2, 3, cfg.hidden_size)) * 0.08).astype(mx.bfloat16),
            mask="causal",
            cache=b_long,
            target_verify=True,
        )
        y_bg_wide = attn(
            (mx.random.normal((2, 18, cfg.hidden_size)) * 0.08).astype(mx.bfloat16),
            mask="causal",
            cache=b_long,
        )
        mx.eval(y_bg_dec, y_bg_ver, y_bg_wide)
        assert y_bg_dec.shape == (2, 1, cfg.hidden_size)
        assert y_bg_ver.shape == (2, 3, cfg.hidden_size)
        assert y_bg_wide.shape == (2, 18, cfg.hidden_size)
        assert not bool(mx.any(mx.isnan(y_bg_wide)).item())


# ---------------------------------------------------------------------------
# 5. BatchQuantizedKVCache & BatchQSAQuantizedKVCache lifecycle
# ---------------------------------------------------------------------------


def test_quantized_batch_one_token_verify_uses_packed_attention():
    mx.random.seed(58)
    config = _make_small_text_config()
    attention = Qwen4ExpAttention(config)
    attention.set_dtype(mx.bfloat16)

    rows = [QSAQuantizedKVCache(), QSAQuantizedKVCache()]
    lengths = (2101, 55)
    for length, cache in zip(lengths, rows, strict=True):
        prompt = (mx.random.normal((1, length, config.hidden_size)) * 0.08).astype(
            mx.bfloat16
        )
        mx.eval(attention(prompt, mask="causal", cache=cache))
    sparse_cache = BatchQSAQuantizedKVCache.merge(rows)
    dense_cache = BatchQSAQuantizedKVCache.merge(rows)
    x = (mx.random.normal((2, 1, config.hidden_size)) * 0.08).astype(mx.bfloat16)
    position_ids = mx.broadcast_to(mx.array(lengths)[None, :, None], (3, 2, 1))
    mask = q4_language._create_qwen3_5_attention_mask(x, sparse_cache)
    assert mask == "left_padded_decode"

    with patch.object(q4_language, "_row_exact_verify_armed", return_value=False):
        with patch.object(q4_language, "_GATHERED_BATCH_DISABLED", True):
            dense = attention(
                x,
                mask=mask,
                cache=dense_cache,
                position_ids=position_ids,
                target_verify=True,
            )
            mx.eval(dense)
        with patch.object(
            attention,
            "_quantized_dequant_fallback",
            side_effect=AssertionError("one-token batch verify dequantized full KV"),
        ):
            sparse = attention(
                x,
                mask=mask,
                cache=sparse_cache,
                position_ids=position_ids,
                target_verify=True,
            )
            mx.eval(sparse)

    assert mx.allclose(sparse, dense, atol=0.002, rtol=0.01).item()
    assert sparse_cache.offset.tolist() == [2102, 56]
    assert sparse_cache.index_offset == sparse_cache._idx == 2102


@pytest.mark.parametrize(("width", "verify"), [(1, False), (3, True)])
def test_quantized_batch_survivor_matches_singleton_attention(width, verify):
    mx.random.seed(47)
    config = _make_small_text_config()
    attention = Qwen4ExpAttention(config)
    attention.set_dtype(mx.bfloat16)

    long_cache = QSAQuantizedKVCache()
    short_cache = QSAQuantizedKVCache()
    for length, cache in ((2101, long_cache), (29, short_cache)):
        prompt = (mx.random.normal((1, length, config.hidden_size)) * 0.08).astype(
            mx.bfloat16
        )
        mx.eval(attention(prompt, mask="causal", cache=cache))
    survivor = BatchQSAQuantizedKVCache.merge([long_cache, short_cache])
    survivor.filter(mx.array([0]))
    assert survivor.left_padding.tolist() == [0]

    x = (mx.random.normal((1, width, config.hidden_size)) * 0.08).astype(mx.bfloat16)
    positions = mx.arange(2101, 2101 + width, dtype=mx.int32)[None, :]
    mask = q4_language._create_qwen3_5_attention_mask(x, survivor)
    with (
        patch.object(q4_language, "_row_exact_verify_armed", return_value=verify),
        patch.object(
            attention,
            "_quantized_dequant_fallback",
            side_effect=AssertionError("compact row dequantized full KV"),
        ),
    ):
        single_result = attention(
            x,
            mask="causal",
            cache=long_cache,
            position_ids=positions,
            target_verify=verify,
        )
        batch_result = attention(
            x,
            mask=mask,
            cache=survivor,
            position_ids=mx.broadcast_to(positions, (3, 1, width)),
            target_verify=verify,
        )
        mx.eval(single_result, batch_result)

    assert mx.array_equal(single_result, batch_result).item()
    assert long_cache.offset == survivor._idx == 2101 + width
    assert survivor.index_offset == survivor._idx
    assert isinstance(survivor.make_mask(3, return_array=True), mx.array)
    assert isinstance(long_cache.to_batch([16]).make_mask(3), mx.array)


def test_quantized_shorter_survivor_rejoins_with_aligned_positions():
    mx.random.seed(701)
    config = _make_small_text_config()
    attention = Qwen4ExpAttention(config)
    attention.set_dtype(mx.bfloat16)

    lengths = (2173, 2101, 47)
    original, shorter, newcomer = (QSAQuantizedKVCache() for _ in lengths)
    for length, cache in zip(lengths, (original, shorter, newcomer), strict=True):
        prompt = (mx.random.normal((1, length, config.hidden_size)) * 0.08).astype(
            mx.bfloat16
        )
        mx.eval(attention(prompt, mask="causal", cache=cache))

    batch = BatchQSAQuantizedKVCache.merge([original, shorter])
    assert batch.left_padding.tolist() == [0, 72]
    x = (mx.random.normal((2, 1, config.hidden_size)) * 0.08).astype(mx.bfloat16)
    mask = q4_language._create_qwen3_5_attention_mask(x, batch)
    positions = mx.broadcast_to(mx.array(lengths[:2])[None, :, None], (3, 2, 1))
    mx.eval(attention(x, mask=mask, cache=batch, position_ids=positions))

    reference = batch.extract(1)
    batch.filter(mx.array([1]))
    assert batch.left_padding.tolist() == [0]
    assert batch.offset.tolist() == [2102]
    assert batch._idx == batch.index_offset == reference.offset == 2102

    verify = (mx.random.normal((1, 3, config.hidden_size)) * 0.08).astype(mx.bfloat16)
    positions = mx.arange(2102, 2105, dtype=mx.int32)[None, :]
    with (
        patch.object(q4_language, "_row_exact_verify_armed", return_value=True),
        patch.object(
            attention,
            "_quantized_dequant_fallback",
            side_effect=AssertionError("shorter survivor dequantized full KV"),
        ),
    ):
        expected = attention(
            verify,
            mask="causal",
            cache=reference,
            position_ids=positions,
            target_verify=True,
        )
        actual = attention(
            verify,
            mask=q4_language._create_qwen3_5_attention_mask(verify, batch),
            cache=batch,
            position_ids=mx.broadcast_to(positions, (3, 1, 3)),
            target_verify=True,
        )
        mx.eval(expected, actual)
    assert mx.array_equal(actual, expected).item()
    assert batch._idx == batch.index_offset == reference.offset == 2105

    batch.extend(newcomer.to_batch([0]))
    assert batch.offset.tolist() == [2105, 47]
    assert batch.left_padding.tolist() == [0, 2058]
    capacity = batch.kv_cache.keys[0].shape[2]
    x = (mx.random.normal((2, 1, config.hidden_size)) * 0.08).astype(mx.bfloat16)
    positions = mx.broadcast_to(mx.array([2105, 47])[None, :, None], (3, 2, 1))
    with (
        patch.object(q4_language, "_row_exact_verify_armed", return_value=False),
        patch.object(
            attention,
            "_quantized_dequant_fallback",
            side_effect=AssertionError("rejoined batch dequantized full KV"),
        ),
    ):
        mx.eval(
            attention(
                x,
                mask=q4_language._create_qwen3_5_attention_mask(x, batch),
                cache=batch,
                position_ids=positions,
                target_verify=True,
            )
        )
    assert batch.kv_cache.keys[0].shape[2] == capacity
    assert batch.offset.tolist() == [2106, 48]
    assert batch._idx == batch.index_offset == 2106
    for index, length in enumerate((2106, 48)):
        extracted = batch.extract(index)
        positions = extracted.index_position_ids
        assert extracted.offset == length
        assert mx.array_equal(
            positions, mx.broadcast_to(mx.arange(length), positions.shape)
        ).item()


def test_quantized_batch_join_has_capacity_for_first_append():
    mx.random.seed(124)
    lengths = (2101, 73)
    rows = [QSAQuantizedKVCache(), QSAQuantizedKVCache()]
    for length, row in zip(lengths, rows, strict=True):
        keys = mx.random.normal((1, 2, length, 256)).astype(mx.bfloat16)
        values = mx.random.normal((1, 2, length, 256)).astype(mx.bfloat16)
        row.update_and_fetch(keys, values)

    host = rows[0].to_batch([0]).kv_cache
    donor = rows[1].to_batch([0]).kv_cache
    host.extend(donor)
    before = host.keys[0].shape[2]
    assert host.offset.tolist() == list(lengths)
    assert host.left_padding.tolist() == [0, lengths[0] - lengths[1]]
    assert host.state[0][0].shape[2] == lengths[0]

    keys = mx.random.normal((2, 2, 1, 256)).astype(mx.bfloat16)
    values = mx.random.normal((2, 2, 1, 256)).astype(mx.bfloat16)
    host.update_and_fetch(keys, values)
    assert host.keys[0].shape[2] == before
    assert host.state[0][0].shape[2] == lengths[0] + 1

    for index, row in enumerate(rows):
        row.update_and_fetch(keys[index : index + 1], values[index : index + 1])
        survivor = host.extract(index)
        assert survivor.offset == lengths[index] + 1
        actual = (*survivor.state[0], *survivor.state[1])
        expected = (*row.state[0], *row.state[1])
        assert all(
            mx.array_equal(left, right).item()
            for left, right in zip(actual, expected, strict=True)
        )


def test_batch_qsa_quantized_kv_cache_lifecycle():
    mx.random.seed(9)
    kvh, dim, idx_dim = 2, 256, 128

    c1 = QSAQuantizedKVCache(group_size=64, bits=8)
    c2 = QSAQuantizedKVCache(group_size=64, bits=8)

    k1 = mx.random.normal((1, kvh, 10, dim)).astype(mx.bfloat16)
    v1 = mx.random.normal((1, kvh, 10, dim)).astype(mx.bfloat16)
    c1.update_and_fetch(k1, v1)
    c1.update_indexer(
        mx.random.normal((1, 10, idx_dim)).astype(mx.bfloat16),
        mx.arange(10, dtype=mx.int32)[None],
    )

    # reserve_prefill_capacity pre-allocates 6 tensors and turns off geometric_growth
    added = c1.prefill_capacity_bytes(20000)
    assert added > 0
    reserved = c1.reserve_prefill_capacity(20000)
    assert len(reserved) == 6
    assert c1.geometric_growth is False
    assert c1.keys[0].shape[2] == ((-(-20000 // c1.step) + 1) * c1.step)
    assert c1.prefill_spare_bytes() > 0

    k2 = mx.random.normal((1, kvh, 6, dim)).astype(mx.bfloat16)
    v2 = mx.random.normal((1, kvh, 6, dim)).astype(mx.bfloat16)
    c2.update_and_fetch(k2, v2)
    c2.update_indexer(
        mx.random.normal((1, 6, idx_dim)).astype(mx.bfloat16),
        mx.arange(6, dtype=mx.int32)[None],
    )

    # to_batch + extend (no BF16 promotion)
    b1 = c1.to_batch([0])
    b2 = c2.to_batch([0])
    assert isinstance(b1, BatchQSAQuantizedKVCache)
    assert isinstance(b1.kv_cache, BatchQuantizedKVCache)
    b1.extend(b2)
    assert b1.size() == 10
    assert b1.left_padding.tolist() == [0, 4]
    assert b1.nbytes > 0

    # Type safety: cannot mix BF16 and INT8 batch caches
    bf_batch = BatchQSAKVCache([0])
    with pytest.raises(TypeError):
        b1.extend(bf_batch)
    with pytest.raises(TypeError):
        BatchQSAQuantizedKVCache.merge([c1, QSAKVCache()])
    with pytest.raises(TypeError):
        BatchQSAKVCache.merge([QSAKVCache(), c1])

    # prepare + update + finalize (logical prefix roll with spare capacity)
    b1.prepare(right_padding=[0, 2])
    b1.update_and_fetch(
        mx.random.normal((2, kvh, 3, dim)).astype(mx.bfloat16),
        mx.random.normal((2, kvh, 3, dim)).astype(mx.bfloat16),
    )
    b1.update_indexer(
        mx.random.normal((2, 3, idx_dim)).astype(mx.bfloat16),
        mx.array([[10, 11, 12], [6, 7, 8]], dtype=mx.int32),
    )
    b1.finalize()
    assert b1.left_padding.tolist() == [0, 6]
    assert b1.offset.tolist() == [13, 7]

    # trim + extract + filter
    trimmed = b1.trim(2)
    assert trimmed == 2
    assert b1.offset.tolist() == [11, 5]

    extracted = b1.extract(1)
    assert isinstance(extracted, QSAQuantizedKVCache)
    assert extracted.offset == 5
    assert extracted.keys[0].shape == (1, kvh, 5, 64)
    assert extracted.index_keys.shape == (1, 5, idx_dim)

    b1.filter(mx.array([1], dtype=mx.int32))
    assert b1.left_padding.tolist() == [0]
    assert b1.size() == 5


# ---------------------------------------------------------------------------
# 6. SSD 8-tensor handler roundtrip + compatibility signature sweep
# ---------------------------------------------------------------------------


def test_qwen4_qsa_quantized_handler_8_tensor_roundtrip_and_signature():
    mx.random.seed(21)
    kvh, seq, dim, idx_dim = 2, 16, 256, 128
    cache = QSAQuantizedKVCache(group_size=64, bits=8)
    cache.update_and_fetch(
        mx.random.normal((1, kvh, seq, dim)).astype(mx.bfloat16),
        mx.random.normal((1, kvh, seq, dim)).astype(mx.bfloat16),
    )
    cache.update_indexer(
        mx.random.normal((1, seq, idx_dim)).astype(mx.bfloat16),
        mx.arange(seq, dtype=mx.int32)[None],
    )

    handler = CacheTypeRegistry.get_handler_by_class_name("QSAQuantizedKVCache")
    assert isinstance(handler, Qwen4QSAQuantizedKVCacheHandler)
    assert handler.supports_block_slicing is True
    assert len(handler.get_state_axis_info()) == 8

    extracted = handler.extract_state(cache)
    assert handler.get_seq_len(extracted) == seq
    assert len(extracted["states"]) == 8

    s0 = handler.slice_state(extracted, 0, 8)
    s1 = handler.slice_state(extracted, 8, 16)
    merged = handler.concatenate_states([s0, s1])
    restored = handler.reconstruct_cache(merged, None)

    assert isinstance(restored, QSAQuantizedKVCache)
    assert restored.offset == seq
    assert restored.group_size == 64 and restored.bits == 8
    for a, b in zip(cache.state[0], restored.state[0]):
        assert bool(mx.array_equal(a, b).item())
    for a, b in zip(cache.state[1], restored.state[1]):
        assert bool(mx.array_equal(a, b).item())
    assert bool(mx.array_equal(cache.index_keys, restored.index_keys).item())
    assert bool(
        mx.array_equal(cache.index_position_ids, restored.index_position_ids).item()
    )

    # Batch handler registration & roundtrip
    batch_handler = CacheTypeRegistry.get_handler_by_class_name(
        "BatchQSAQuantizedKVCache"
    )
    assert isinstance(batch_handler, Qwen4BatchQSAQuantizedKVCacheHandler)
    assert batch_handler.cache_type == CacheType.QWEN4_BATCH_QSA_QUANTIZED_KVCACHE
    bcache = cache.to_batch([0])
    bstate = batch_handler.extract_state(bcache)
    brestored = batch_handler.reconstruct_cache(bstate, None)
    assert isinstance(brestored, BatchQSAQuantizedKVCache)
    assert brestored.size() == seq

    # SSD signature: stamped for QSAQuantizedKVCache, absent for BF16 QSAKVCache
    sig_q8 = _cache_compat_signature(
        model_name="qwen4",
        num_layers=2,
        block_size=256,
        layer_cache_types=["ArraysCache", "QSAQuantizedKVCache"],
    )
    sig_bf16 = _cache_compat_signature(
        model_name="qwen4",
        num_layers=2,
        block_size=256,
        layer_cache_types=["ArraysCache", "QSAKVCache"],
    )
    assert json.loads(sig_q8)["qsa_quantized_format"] == _QSA_QUANTIZED_FORMAT_VERSION
    assert "qsa_quantized_format" not in json.loads(sig_bf16)

    # Legacy 4-tensor QSAQuantizedKVCache signature (no qsa_quantized_format) must be rejected
    legacy_payload = json.loads(sig_q8)
    legacy_payload.pop("qsa_quantized_format")
    legacy_sig = json.dumps(legacy_payload, sort_keys=True, separators=(",", ":"))

    mgr = object.__new__(PagedSSDCacheManager)
    mgr._payload_layout = "embedded"
    mgr._expected_model_name = "qwen4"
    mgr._expected_num_layers = 2
    mgr._expected_block_size = 256
    mgr._expected_layer_cache_types = ["ArraysCache", "QSAQuantizedKVCache"]
    mgr._expected_cachelist_subtypes = None
    mgr._expected_turboquant_kv_bits = None
    mgr._expected_numerics = None
    mgr._expected_numerics_known = False

    good_meta = PagedSSDBlockMetadata(
        block_hash=b"a" * 32,
        file_path="/tmp/a.safetensors",
        file_size=1,
        token_count=256,
        created_at=0.0,
        last_access=0.0,
        num_layers=2,
        cache_signature=sig_q8,
        layer_cache_types=["ArraysCache", "QSAQuantizedKVCache"],
    )
    legacy_meta = PagedSSDBlockMetadata(
        block_hash=b"b" * 32,
        file_path="/tmp/b.safetensors",
        file_size=1,
        token_count=256,
        created_at=0.0,
        last_access=0.0,
        num_layers=2,
        cache_signature=legacy_sig,
        layer_cache_types=["ArraysCache", "QSAQuantizedKVCache"],
    )
    empty_meta = PagedSSDBlockMetadata(
        block_hash=b"c" * 32,
        file_path="/tmp/c.safetensors",
        file_size=1,
        token_count=256,
        created_at=0.0,
        last_access=0.0,
        num_layers=2,
        cache_signature="",
        layer_cache_types=["ArraysCache", "QSAQuantizedKVCache"],
    )
    assert mgr._is_compatible_cache_signature(good_meta) is True
    assert mgr._is_compatible_cache_signature(legacy_meta) is False
    assert mgr._is_compatible_cache_signature(empty_meta) is False


# ---------------------------------------------------------------------------
# 7. Runtime SSOT make_cache / make_mtp_cache + ModelSettings + memory_monitor
# ---------------------------------------------------------------------------


def test_runtime_ssot_cache_settings_and_memory_monitor():
    # ModelSettings validation
    assert ModelSettings().qwen4_qsa_kv_bits is None
    assert ModelSettings(qwen4_qsa_kv_bits=8).qwen4_qsa_kv_bits == 8
    with pytest.raises(ValueError):
        ModelSettings(qwen4_qsa_kv_bits=4)
    with pytest.raises(ValueError):
        ModelSettings(qwen4_qsa_kv_bits=True)

    # LanguageModel SSOT make_cache & make_mtp_cache
    cfg = _make_small_text_config()
    prev = q4_language.get_qsa_kv_bits()
    try:
        configure_qsa_kv_runtime(8)
        lm = LanguageModel(cfg)
        lm.mtp = SimpleNamespace(layers=[object()])
        caches = lm.make_cache()
        mtp_caches = lm.make_mtp_cache()
    finally:
        configure_qsa_kv_runtime(prev)

    assert type(caches[1]) is QSAQuantizedKVCache
    assert caches[1].group_size == 64 and caches[1].bits == 8
    assert len(mtp_caches) == 1 and type(mtp_caches[0]) is QSAQuantizedKVCache

    # memory_monitor: K/V uses 1.0625 B/elem, indexer stays BF16 (2.0 B/elem)
    full_cnt, _, arrays_cnt = collect_kv_layer_specs(
        [caches[0], BatchQSAQuantizedKVCache([0], group_size=64, bits=8)]
    )
    assert full_cnt == 1 and arrays_cnt == 1

    bf16_bpt = estimate_qwen4_exp_kv_bytes_per_token(cfg, [QSAKVCache()], 2.0)
    q8_bpt = estimate_qwen4_exp_kv_bytes_per_token(
        cfg, [QSAQuantizedKVCache(group_size=64, bits=8)], 2.0
    )
    bq8_bpt = estimate_qwen4_exp_kv_bytes_per_token(
        cfg, [BatchQSAQuantizedKVCache([0], group_size=64, bits=8)], 2.0
    )
    expected_bf16 = 2 * 2 * 256 * 2.0 + 128 * 2.0 + 24
    expected_q8 = 2 * 2 * 256 * 1.0625 + 128 * 2.0 + 24
    assert bf16_bpt == pytest.approx(expected_bf16)
    assert q8_bpt == pytest.approx(expected_q8)
    assert bq8_bpt == pytest.approx(expected_q8)
