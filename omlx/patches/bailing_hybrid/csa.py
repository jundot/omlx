# SPDX-License-Identifier: Apache-2.0
"""Ling 3.3 compressed sparse attention prefill on the shared sparse kernels."""

import mlx.core as mx

from omlx.custom_kernels.sparse_index import fast
from omlx.patches.glm_moe_dsa.indexer_nax import (
    indexer_scores_nax,
    max_rows_per_call,
    nax_indexer_available,
)
from omlx.patches.glm_moe_dsa.sparse_mla import sparse_mla_attention
from omlx.patches.glm_moe_dsa.sparse_mla_nax import sparse_mla_attention_nax
from omlx.patches.mlx_vlm_glm5_next_compat.decode_kernels import (
    dsa_attention_rows,
    dsa_decode_scores,
)

_TILE = 64
_TOPK = 512
_LATENT = 512
_DECODE_ROWS = 8


def _pad_rows(x, axis):
    width = [(0, 0)] * x.ndim
    width[axis] = (0, -x.shape[axis] % _TILE)
    return mx.pad(x, width) if width[axis][1] else x


def _scores(q, keys, weights, before, ratio):
    if q.shape[2] <= _DECODE_ROWS:
        rows = q.swapaxes(1, 2)
        pool = keys.shape[1]
        return dsa_decode_scores(
            rows, keys, weights, before, pool, ratio, out_dtype=mx.float32
        )[0]
    if nax_indexer_available():
        rows = q[0].swapaxes(0, 1)
        pool = keys.shape[1]
        return indexer_scores_nax(
            rows, keys[0], weights[0], before, pool, ratio, out_dtype=mx.float32
        )
    scores = fast.dsa_indexer_scores(
        _pad_rows(q, 2),
        _pad_rows(keys, 1)[:, None],
        _pad_rows(weights, 1),
        causal=False,
        mask_ratio=ratio,
        mask_q_offset=before,
        fp32_scores=True,
    )
    return scores[0, 0, : q.shape[2], : keys.shape[1]]


def select_tokens(q, keys, weights, before, ratio):
    """Token rows each prompt row attends: its top complete blocks, then its open block.

    ``q`` [1, heads, L, 128], ``keys`` [1, P, 128] and ``weights`` [1, L, heads]
    are bf16. Returns int32 [1, 1, L, 512 * ratio + ratio - 1] with -1 in unused
    slots, or None without the native kernels.
    """
    if not (
        fast.has_symbol("fp32_topk_indices") and fast.has_symbol("dsa_indexer_scores")
    ):
        return None
    length, step = q.shape[2], max_rows_per_call(keys.shape[1])
    blocks = []
    for i in range(0, length, step):
        scores = _scores(
            mx.contiguous(q[:, :, i : i + step]),
            keys,
            mx.contiguous(weights[:, i : i + step]),
            before + i,
            ratio,
        )
        blocks.append(fast.fp32_topk_indices(mx.contiguous(scores), _TOPK))
    block = mx.concatenate(blocks, axis=0).astype(mx.int32)[..., None]
    ends = (before + 1 + mx.arange(length, dtype=mx.int32))[:, None]
    tokens = (block * ratio + mx.arange(ratio, dtype=mx.int32)).flatten(1)
    complete = mx.repeat(block[..., 0] < ends // ratio, ratio, axis=-1)
    tail = ends // ratio * ratio + mx.arange(ratio - 1, dtype=mx.int32)
    tokens = mx.concatenate([tokens, tail], axis=-1)
    valid = mx.concatenate([complete, tail < ends], axis=-1)
    return mx.where(valid, tokens, -1)[None, None]


def sparse_attention(query, key, tokens, scale):
    """Latent attention of each query row over its ``tokens``, or None."""
    rows, total = query.shape[2], key.shape[2]
    if rows <= _DECODE_ROWS:
        ends = total - rows + 1 + mx.arange(rows, dtype=mx.int32)
        out = dsa_attention_rows(
            query[0].swapaxes(0, 1),
            key[0, 0],
            tokens[0, 0],
            ends,
            scale,
            fp32_scores=True,
            value_dim=_LATENT,
        )
        return None if out is None else out.swapaxes(0, 1)[None]
    q, q_pe = mx.split(query, [_LATENT], axis=-1)
    kv, k_pe = mx.split(key, [_LATENT], axis=-1)
    out = sparse_mla_attention_nax(q, kv, tokens, scale, q_pe=q_pe, k_pe=k_pe)
    if out is None:
        out = sparse_mla_attention(q, q_pe, kv, k_pe, tokens, scale)
    return out
