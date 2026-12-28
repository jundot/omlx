# SPDX-License-Identifier: Apache-2.0
"""Bit-exact packed affine K/V attention for Qwen4 QSA prefill."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from omlx.custom_kernels.attention import fast as attention_fast
from omlx.patches import mlx_vlm_qwen4_exp_compat as compat

compat.apply_mlx_vlm_qwen4_exp_compat_patch()
from mlx_vlm.models.qwen4_exp import qsa_fast, qsa_nax, qsa_rows  # noqa: E402

nax_only = pytest.mark.skipif(
    not qsa_nax.nax_available(), reason="tensor-unit (NAX) GPU required"
)
TENSOR_UNITS = [False, pytest.param(True, marks=nax_only)]


def _view_of_larger_buffer(array, extra=300):
    shape = (*array.shape[:2], array.shape[2] + extra, array.shape[3])
    buffer = mx.zeros(shape, array.dtype)
    buffer[:, :, : array.shape[2]] = array
    mx.eval(buffer)
    return buffer[:, :, : array.shape[2]]


def _cache_kv(tokens, bits, dtype):
    keys = (mx.random.normal((1, 2, tokens, 256)) * 3).astype(dtype)
    values = (mx.random.normal((1, 2, tokens, 256)) * 3).astype(dtype)
    packed = [
        tuple(
            _view_of_larger_buffer(part)
            for part in mx.quantize(x, group_size=64, bits=bits)
        )
        for x in (keys, values)
    ]
    dense = [
        mx.dequantize(*part, group_size=64, bits=bits, dtype=dtype) for part in packed
    ]
    return packed, dense


def _selected_blocks(q_offset, query_tokens, seed=5):
    rng = np.random.default_rng(seed)
    rows = []
    for position in range(q_offset, q_offset + query_tokens):
        complete = (position + 1) // 4
        if complete <= 512:
            rows.append(np.arange(512))
        else:
            rows.append(np.sort(rng.choice(complete, size=512, replace=False)))
    return mx.array(np.stack(rows).astype(np.uint32))


@pytest.mark.parametrize(
    ("bits", "dtype", "first_chunk", "prompt"),
    [
        (4, mx.bfloat16, False, True),
        (8, mx.bfloat16, False, True),
        (4, mx.float16, False, True),
        (8, mx.bfloat16, True, True),
        (4, mx.bfloat16, False, False),
    ],
)
def test_qsa_rows_affine_equals_dense(bits, dtype, first_chunk, prompt):
    mx.random.seed(17)
    tokens, query_tokens = (2304, 41) if first_chunk else (4103, 37)
    q_offset = 0 if first_chunk else tokens - query_tokens
    queries = mx.random.normal((1, 16, query_tokens, 256)).astype(dtype)
    (packed_k, packed_v), (dense_k, dense_v) = _cache_kv(tokens, bits, dtype)
    blocks = _selected_blocks(q_offset, query_tokens)
    scale = 256**-0.5

    dense = qsa_rows.attend_blocks(
        queries, dense_k, dense_v, blocks, q_offset, scale, prompt=prompt
    )
    packed = qsa_rows.attend_blocks_affine(
        queries, packed_k, packed_v, blocks, q_offset, scale, bits=bits, prompt=prompt
    )
    mx.eval(dense, packed)

    assert bool(mx.all(mx.isfinite(packed)))
    assert float(mx.max(mx.abs(packed.astype(mx.float32)))) > 0.1
    assert bool(mx.array_equal(packed, dense))


def test_qsa_rows_affine_matches_emulated_bf16_operand(monkeypatch):
    monkeypatch.setattr(qsa_rows, "operand", lambda _dtype: mx.float16)
    mx.random.seed(19)
    tokens, query_tokens = 4103, 37
    q_offset = tokens - query_tokens
    queries = mx.random.normal((1, 16, query_tokens, 256)).astype(mx.bfloat16)
    (packed_k, packed_v), (dense_k, dense_v) = _cache_kv(tokens, 4, mx.bfloat16)
    blocks = _selected_blocks(q_offset, query_tokens)
    scale = 256**-0.5

    dense = qsa_rows.attend_blocks(
        queries, dense_k, dense_v, blocks, q_offset, scale, prompt=True
    )
    packed = qsa_rows.attend_blocks_affine(
        queries, packed_k, packed_v, blocks, q_offset, scale, bits=4, prompt=True
    )
    mx.eval(dense, packed)
    assert bool(mx.array_equal(packed, dense))


@nax_only
@pytest.mark.parametrize(
    ("bits", "query_heads", "first_chunk"),
    [
        (4, 16, False),
        (8, 24, False),
        (4, 16, True),
    ],
)
def test_qsa_nax_affine_equals_dense(bits, query_heads, first_chunk):
    mx.random.seed(31)
    tokens, query_tokens = (2304, 41) if first_chunk else (4103, 57)
    q_offset = 0 if first_chunk else tokens - query_tokens
    queries = mx.random.normal((1, query_heads, query_tokens, 256)).astype(mx.bfloat16)
    (packed_k, packed_v), (dense_k, dense_v) = _cache_kv(tokens, bits, mx.bfloat16)
    blocks = _selected_blocks(q_offset, query_tokens)[None]

    dense = qsa_nax.sparse_gqa_attention(
        queries, dense_k, dense_v, blocks, q_offset=q_offset
    )
    packed = qsa_nax.sparse_gqa_attention_affine(
        queries, packed_k, packed_v, blocks, q_offset=q_offset, bits=bits
    )
    mx.eval(dense, packed)

    assert bool(mx.all(mx.isfinite(packed)))
    assert float(mx.max(mx.abs(packed.astype(mx.float32)))) > 0.1
    assert bool(mx.array_equal(packed, dense))


@pytest.mark.parametrize("tensor_units", TENSOR_UNITS)
def test_gathered_prefill_skips_dense_copy_above_threshold(monkeypatch, tensor_units):
    monkeypatch.setattr(attention_fast, "is_native_available", lambda: False)
    if not tensor_units:
        monkeypatch.setattr(qsa_nax, "nax_available", lambda: False)
    mx.random.seed(29)
    tokens, query_tokens = 6000, 200
    queries = mx.random.normal((1, 16, query_tokens, 256)).astype(mx.bfloat16)
    (packed_k, packed_v), _ = _cache_kv(tokens, 4, mx.bfloat16)
    index_queries = mx.random.normal((1, query_tokens, 4, 128)).astype(mx.bfloat16)
    pooled = mx.random.normal((1, tokens // 4, 128)).astype(mx.bfloat16)
    mx.eval(queries, index_queries, pooled)

    copies = 0
    dense_copy = qsa_fast._dequantize_qsa_kv

    def counted(*args):
        nonlocal copies
        copies += 1
        return dense_copy(*args)

    monkeypatch.setattr(qsa_fast, "_dequantize_qsa_kv", counted)

    def run(limit):
        nonlocal copies
        copies = 0
        monkeypatch.setattr(
            qsa_fast,
            "qwen4_dense_kv_max_tokens",
            lambda _bits, *, tensor_units, query_tokens: limit,
        )
        out = qsa_fast.contiguous_causal_gathered_qsa(
            queries,
            packed_k,
            packed_v,
            index_queries,
            mx.zeros((1, tokens, 128), dtype=mx.bfloat16),
            mx.broadcast_to(mx.arange(tokens, dtype=mx.int32), (1, tokens)),
            num_query_heads=16,
            num_key_value_heads=2,
            head_dim=256,
            indexer_head_dim=128,
            compress_ratio=4,
            token_budget=2048,
            index_key_norm=lambda x: x,
            apply_index_rope=lambda x, positions: x,
            pooled_index_keys=pooled,
            query_chunk=64,
            kv_group_size=64,
            kv_bits=4,
        )
        mx.eval(out)
        return out, copies

    dense_out, dense_copies = run(tokens)
    packed_out, packed_copies = run(tokens - 1)
    assert dense_copies == 1
    assert packed_copies == 0
    assert bool(mx.array_equal(packed_out, dense_out))


def test_native_sparse_gqa_ready_keeps_pure_metal_when_cpp_disabled(monkeypatch):
    monkeypatch.setattr(attention_fast, "is_native_available", lambda: False)
    monkeypatch.setattr(qsa_fast, "_NATIVE_QSA_MAIN_DISABLED", True)
    monkeypatch.setattr(qsa_fast, "_NAX_QSA_MAIN_DISABLED", False)
    monkeypatch.setattr(qsa_nax, "nax_available", lambda: False)

    for dtype in (mx.bfloat16, mx.float16):
        assert qsa_fast._native_sparse_gqa_ready(
            mx.zeros((1, 16, 32, 256), dtype=dtype), 2
        )
    assert not qsa_fast._native_sparse_gqa_ready(
        mx.zeros((1, 24, 32, 256), dtype=mx.bfloat16), 2
    )

    monkeypatch.setattr(qsa_nax, "nax_available", lambda: True)
    assert qsa_fast._native_sparse_gqa_ready(
        mx.zeros((1, 24, 32, 256), dtype=mx.bfloat16), 2
    )
