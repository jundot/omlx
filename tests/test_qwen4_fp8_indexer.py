# SPDX-License-Identifier: Apache-2.0
"""Unit tests for opt-in Qwen4 FP8 pooled QSA indexer and fused kernels."""

import math

import mlx.core as mx
import numpy as np
import pytest

from omlx.model_settings import ModelSettings
from omlx.patches.mlx_vlm_qwen4_exp_compat import apply_mlx_vlm_qwen4_exp_compat_patch


def _load_qwen4_modules():
    apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp import language as q4_lang
    from mlx_vlm.models.qwen4_exp import qsa_fast

    return q4_lang, qsa_fast


class _Tag:
    pass


def _identity_norm(x):
    return x


def _identity_rope(x, pos):
    return x


def test_fp8_indexer_opt_in_default_is_bf16():
    assert ModelSettings().qwen4_qsa_indexer_kv_dtype == "bf16"
    assert ModelSettings(qwen4_qsa_indexer_kv_dtype="fp8").qwen4_qsa_indexer_kv_dtype == "fp8"
    with pytest.raises(ValueError):
        ModelSettings(qwen4_qsa_indexer_kv_dtype="int4")


def test_fp8_pooled_bank_halves_pooled_memory_and_preserves_bf16_default():
    q4_lang, _ = _load_qwen4_modules()
    tag = _Tag()
    ik = mx.random.normal((1, 256, 128)).astype(mx.bfloat16)
    pos = mx.arange(256, dtype=mx.int32)[None]

    try:
        q4_lang.configure_qsa_indexer_runtime(indexer_kv_dtype="bf16")
        c_bf = q4_lang.QSAKVCache()
        c_bf.update_indexer(ik, pos)
        p_bf = c_bf.pooled_indexer_keys(4, _identity_norm, _identity_rope, cache_tag=tag)
        mx.eval(p_bf)
        assert p_bf.dtype == mx.bfloat16

        q4_lang.configure_qsa_indexer_runtime(indexer_kv_dtype="fp8")
        c_fp = q4_lang.QSAKVCache()
        c_fp.update_indexer(ik, pos)
        p_fp = c_fp.pooled_indexer_keys(4, _identity_norm, _identity_rope, cache_tag=tag)
        mx.eval(p_fp)
        assert p_fp.dtype == mx.uint8
        assert p_fp.shape == p_bf.shape == (1, 64, 128)
        assert p_fp.nbytes == p_bf.nbytes // 2
    finally:
        q4_lang.configure_qsa_indexer_runtime(indexer_kv_dtype="bf16")


def test_fp8_fused_kernels_match_fp32_reference():
    _, qsa_fast = _load_qwen4_modules()
    mx.random.seed(11)
    for P in (64, 2048):
        pk_b = (mx.random.normal((1, P, 128)) * 0.5).astype(mx.bfloat16)
        pk_f = mx.to_fp8(pk_b)
        pk_ref = mx.from_fp8(pk_f, dtype=mx.float32)

        for R in (1, 4):
            q = (mx.random.normal((1, R, 4, 128)) * 0.5).astype(mx.bfloat16)
            ref_h = (
                q.astype(mx.float32).reshape(1, R * 4, 128) @ pk_ref.swapaxes(-1, -2)
            ).reshape(1, R, 4, P)
            ref_b = mx.sum(mx.maximum(ref_h, 0), axis=-2) / math.sqrt(128)

            got_h = qsa_fast._fp8_indexer_head_scores(q, pk_f, 128)
            got_b = qsa_fast._fp8_indexer_block_scores(q, pk_f, 128)
            mx.eval(ref_h, ref_b, got_h, got_b)
            assert float(mx.max(mx.abs(ref_h - got_h)).item()) < 1e-4
            assert float(mx.max(mx.abs(ref_b - got_b)).item()) < 1e-4

    S, P, before, ratio = 64, 512, 1024, 4
    q = (mx.random.normal((1, S, 4, 128)) * 0.5).astype(mx.bfloat16)
    pk_b = (mx.random.normal((1, P, 128)) * 0.5).astype(mx.bfloat16)
    pk_f = mx.to_fp8(pk_b)
    pk_ref = mx.from_fp8(pk_f, dtype=mx.float32)
    ref_h = (
        q.astype(mx.float32).reshape(1, S * 4, 128) @ pk_ref.swapaxes(-1, -2)
    ).reshape(1, S, 4, P)
    ref_b = mx.sum(mx.maximum(ref_h, 0), axis=-2) / math.sqrt(128)
    valid = (mx.arange(P)[None, :] + 1) * ratio - 1 <= (before + mx.arange(S)[:, None])
    got_sg = qsa_fast._fp8_indexer_prefill_sg_scores(
        q, pk_f, head_dim=128, compress_ratio=ratio, mask_q_offset=before
    )
    mx.eval(ref_b, got_sg)
    assert got_sg is not None
    assert float(mx.max(mx.where(valid[None], mx.abs(ref_b - got_sg), 0.0)).item()) < 1e-2
    assert bool(mx.all(mx.where(valid[None], got_sg > -1e30, got_sg < -1e30)).item())


def test_qsa_rows_select_blocks_supports_fp8_pooled_keys():
    apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp import qsa_rows

    mx.random.seed(17)
    past, rows, blocks, topk = 8190, 4, 2048, 512
    queries = (mx.random.normal((1, 4, rows, 128)) * 0.5).astype(mx.bfloat16)
    pooled_bf = (mx.random.normal((1, blocks, 128)) * 0.5).astype(mx.bfloat16)
    pooled_fp8 = mx.to_fp8(pooled_bf)
    pooled_ref = mx.from_fp8(pooled_fp8, dtype=mx.float32)

    selected = np.array(qsa_rows.select_blocks(queries, pooled_fp8, past, topk))
    scores = queries.astype(mx.float32) @ pooled_ref[:, None].mT
    scores = np.array(mx.maximum(scores, 0).sum(axis=1)[0])
    for row in range(rows):
        order = np.argsort(scores[row, : (past + row + 1) // qsa_rows.RATIO], kind="stable")
        assert np.array_equal(selected[row], np.sort(order[-topk:]))
