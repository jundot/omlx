# SPDX-License-Identifier: Apache-2.0
"""Batched QSA decode core (``qsa_batch_rows``) against an FP32 reference."""

import mlx.core as mx
import numpy as np
import pytest

from omlx.patches.mlx_vlm_qwen4_exp_compat import (  # noqa: E402
    apply_mlx_vlm_qwen4_exp_compat_patch,
)

apply_mlx_vlm_qwen4_exp_compat_patch()

from mlx_vlm.models.qwen4_exp.qsa_batch_rows import (  # noqa: E402
    batched_rows_attention,
)

RATIO = 4
HEADS, KV_HEADS, DIM = 16, 2, 256
INDEX_HEADS, INDEX_DIM = 4, 128

needs_metal = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal is required")


def _inputs(batch, length, width, seed):
    keys = mx.random.split(mx.random.key(seed), 5)
    index_queries = mx.random.normal((batch, INDEX_HEADS, length, INDEX_DIM), key=keys[0])
    pooled = mx.random.normal((batch, width // RATIO, INDEX_DIM), key=keys[1])
    queries = mx.random.normal((batch, HEADS, length, DIM), key=keys[2])
    k = mx.random.normal((batch, KV_HEADS, width, DIM), key=keys[3])
    v = mx.random.normal((batch, KV_HEADS, width, DIM), key=keys[4])
    return [a.astype(mx.bfloat16) for a in (index_queries, pooled, queries, k, v)]


def _reference(index_queries, pooled, queries, k, v, paddings, width, topk):
    iq, pk, q, kk, vv = (np.array(a.astype(mx.float32), dtype=np.float64) for a in
                         (index_queries, pooled, queries, k, v))
    batch, _, length, _ = q.shape
    out = np.zeros((batch, length, HEADS, DIM))
    for b, pad in enumerate(paddings):
        for row in range(length):
            key_len = width - pad - length + 1 + row
            blocks = key_len // RATIO
            # Blocks live at the sequence's own (row-relative) positions.
            scores = np.maximum(iq[b, :, row] @ pk[b, :blocks].T, 0).sum(0) / np.sqrt(INDEX_DIM)
            top = np.sort(np.argsort(-scores, kind="stable")[:topk])
            tokens = np.concatenate(
                [(top[:, None] * RATIO + np.arange(RATIO)).ravel(), np.arange(blocks * RATIO, key_len)]
            ) + pad
            for h in range(HEADS):
                s = kk[b, h // (HEADS // KV_HEADS), tokens] @ q[b, h, row] / np.sqrt(DIM)
                e = np.exp(s - s.max())
                out[b, row, h] = (e / e.sum()) @ vv[b, h // (HEADS // KV_HEADS), tokens]
    return out


@needs_metal
@pytest.mark.parametrize(
    ("length", "paddings", "width"),
    # Decode steps of ragged sequences, and a three-row verify window.
    [(1, [0, 37, 120], 400), (3, [9, 0], 333)],
)
def test_batched_rows_attention_matches_fp32_reference(length, paddings, width):
    topk = 16
    index_queries, pooled, queries, k, v = _inputs(len(paddings), length, width, seed=length)
    out = batched_rows_attention(
        index_queries, pooled, queries, k, v, paddings, width,
        compress_ratio=RATIO, block_topk=topk, scale=DIM**-0.5,
    )
    mx.eval(out)
    ref = _reference(index_queries, pooled, queries, k, v, paddings, width, topk)
    got = np.array(out.astype(mx.float32))
    assert got.shape == ref.shape
    # One bf16 rounding of an FP32 result.
    assert np.max(np.abs(got - ref) / (np.abs(ref) + 2.0**-6)) <= 2.0**-7


@needs_metal
def test_rows_within_the_block_budget_keep_the_dense_selection():
    index_queries, pooled, queries, k, v = _inputs(2, 1, 400, seed=3)
    # The second sequence's row has exactly block_topk completed blocks.
    paddings = [0, 400 - 16 * RATIO]
    assert batched_rows_attention(
        index_queries, pooled, queries, k, v, paddings, 400,
        compress_ratio=RATIO, block_topk=16, scale=DIM**-0.5,
    ) is None
