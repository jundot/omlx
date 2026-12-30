# SPDX-License-Identifier: Apache-2.0
"""NoPE Sparse MQA and DSA Lightning Indexer for Mistral Large 5."""

from typing import Any

import mlx.core as mx
import mlx.nn as nn

from ...custom_kernels.nax import is_nax_available
from ...custom_kernels.sparse_index import fast as index_fast
from .. import qwen35_verify_qmm
from ..glm_moe_dsa.indexer_nax import indexer_scores_nax, max_rows_per_call
from . import kv_affine8, sparse_mqa_metal3, sparse_mqa_nax
from .config import TextConfig
from .kernels import decode_exact_linear, indexer_scores_d128, project
from .mtp_chain import ChainTail

_NATIVE_TOPK_SIZES = (512, 2048)
_NAX_INDEXER_MIN_ROWS = 8
_SPARSE_MQA_MICRO_CHUNK = 16
_SPARSE_MQA_BATCHED_ROWS = 64


def _select_topk(scores: mx.array, topk: int) -> mx.array:
    if (
        mx.default_device() == mx.gpu
        and index_fast.is_native_available()
        and topk in _NATIVE_TOPK_SIZES
        and scores.dtype in (mx.bfloat16, mx.float16)
    ):
        idx = index_fast.dsa_topk_indices(
            scores[:, None, :, :], topk, causal_valid_prefix=False
        )
        return idx[:, 0, :, :].astype(mx.int32)
    return mx.argpartition(-scores, kth=topk - 1, axis=-1)[..., :topk].astype(mx.int32)


class MistralLarge5Indexer(nn.Module):
    """NoPE DSA lightning indexer (4 or 8 heads, dim 128, topk 2048)."""

    def __init__(
        self,
        hidden_size: int,
        n_heads: int,
        head_dim: int,
        topk: int,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.index_topk = topk
        self.weights_scale = (head_dim**-0.5) * (n_heads**-0.5)

        self.q_input_norm = nn.LayerNorm(hidden_size, eps=norm_eps)
        self.wq_b = nn.Linear(hidden_size, n_heads * head_dim, bias=False)
        self.wk = nn.Linear(hidden_size, head_dim, bias=False)
        self.weights_proj = nn.Linear(hidden_size, n_heads, bias=False)
        self.k_norm = nn.LayerNorm(head_dim, eps=norm_eps)

    def _score_chunk(
        self,
        q_chunk: mx.array,
        k: mx.array,
        w_chunk: mx.array,
        q_offset: int,
        mask_chunk: Any | None,
    ) -> mx.array:
        batch, lc, _, head_dim = q_chunk.shape
        kv_len = k.shape[2]

        decode_scores = (
            lc < _NAX_INDEXER_MIN_ROWS or qwen35_verify_qmm.is_row_exact_armed()
        )
        if (
            mx.default_device() == mx.gpu
            and batch == 1
            and mask_chunk is None
            and head_dim == 128
            and not decode_scores
            and q_chunk.dtype == mx.bfloat16
            and k.dtype == mx.bfloat16
            and is_nax_available()
        ):
            out = indexer_scores_nax(
                mx.contiguous(q_chunk[0]),
                mx.contiguous(k[0, 0]),
                mx.contiguous(w_chunk[0].astype(mx.bfloat16)),
                q_offset,
                kv_len,
                1,
            )
            if out is not None:
                return out[None, :, :]

        if (
            mx.default_device() == mx.gpu
            and mask_chunk is None
            and not decode_scores
            and not is_nax_available()
            and sparse_mqa_metal3.supports_indexer(q_chunk, k, w_chunk)
        ):
            use_native_topk = (
                index_fast.is_native_available()
                and self.index_topk in _NATIVE_TOPK_SIZES
            )
            return sparse_mqa_metal3.indexer_scores_tiled(
                q_chunk,
                k,
                w_chunk,
                q_offset,
                out_dtype=q_chunk.dtype if use_native_topk else mx.float32,
                sentinel=-1e30 if use_native_topk else -float("inf"),
            )

        if (
            mx.default_device() == mx.gpu
            and mask_chunk is None
            and decode_scores
            and head_dim == 128
            and q_chunk.shape[2] in (4, 8)
            and q_chunk.dtype == k.dtype
            and q_chunk.dtype in (mx.bfloat16, mx.float16)
        ):
            use_native_topk = (
                index_fast.is_native_available()
                and self.index_topk in _NATIVE_TOPK_SIZES
            )
            return indexer_scores_d128(
                q_chunk,
                k,
                w_chunk,
                q_offset,
                out_dtype=q_chunk.dtype if use_native_topk else mx.float32,
                sentinel=-1e30 if use_native_topk else -float("inf"),
            )

        q_h = q_chunk.transpose(0, 2, 1, 3)
        dots = mx.matmul(q_h, k.swapaxes(-1, -2)).astype(mx.float32)
        scores = mx.sum(
            mx.maximum(dots, 0.0) * w_chunk.transpose(0, 2, 1)[..., None],
            axis=1,
        )

        q_pos = mx.arange(q_offset, q_offset + lc, dtype=mx.int32)[None, :, None]
        k_pos = mx.arange(kv_len, dtype=mx.int32)[None, None, :]
        causal_allowed = k_pos <= q_pos
        neg_inf = mx.array(-float("inf"), dtype=mx.float32)
        scores = mx.where(causal_allowed, scores, neg_inf)

        if isinstance(mask_chunk, mx.array):
            if mask_chunk.dtype == mx.bool_:
                scores = mx.where(mask_chunk.squeeze(1), scores, neg_inf)
            else:
                scores = scores + mask_chunk.squeeze(1).astype(mx.float32)

        if (
            mx.default_device() == mx.gpu
            and index_fast.is_native_available()
            and self.index_topk in _NATIVE_TOPK_SIZES
            and q_chunk.dtype in (mx.bfloat16, mx.float16)
        ):
            sentinel = mx.array(-1e30, dtype=mx.float32)
            scores = mx.where(mx.isfinite(scores), scores, sentinel).astype(q_chunk.dtype)
        return scores

    def __call__(
        self,
        x: mx.array,
        mask: Any | None = None,
        cache: Any | None = None,
    ) -> mx.array | None:
        batch, q_len, _ = x.shape
        q = decode_exact_linear(self.wq_b, self.q_input_norm(x)).reshape(
            batch, q_len, self.n_heads, self.head_dim
        )
        k = self.k_norm(decode_exact_linear(self.wk, x))
        k = k.reshape(batch, 1, q_len, self.head_dim)
        weights = decode_exact_linear(self.weights_proj, x).astype(mx.float32)
        weights = weights * self.weights_scale

        if cache is not None:
            k, _ = cache.update_and_fetch(
                k, mx.zeros((batch, 1, q_len, 0), dtype=k.dtype)
            )

        kv_len = k.shape[2]
        if self.index_topk >= kv_len:
            return None

        offset = kv_len - q_len
        step = max_rows_per_call(kv_len)
        picks: list[mx.array] = []
        for lo in range(0, q_len, step):
            hi = min(q_len, lo + step)
            mask_chunk = (
                mask[:, :, lo:hi, :]
                if isinstance(mask, mx.array) and mask.ndim == 4
                else None
            )
            scores = self._score_chunk(
                q[:, lo:hi],
                k,
                weights[:, lo:hi],
                offset + lo,
                mask_chunk,
            )
            picks.append(_select_topk(scores, self.index_topk))
            if hi < q_len:
                mx.eval(picks[-1])
        return picks[0] if len(picks) == 1 else mx.concatenate(picks, axis=1)

    def chain_topk(self, x: mx.array, cache: ChainTail) -> mx.array | None:
        """``__call__`` for one row over a draft-chain cache: same picks, no cache copy."""
        q = decode_exact_linear(self.wq_b, self.q_input_norm(x)).reshape(
            1, 1, self.n_heads, self.head_dim
        )
        k = self.k_norm(decode_exact_linear(self.wk, x)).reshape(1, 1, 1, self.head_dim)
        weights = decode_exact_linear(self.weights_proj, x).astype(mx.float32)
        weights = weights * self.weights_scale

        base_k, _ = cache.base_view()
        tail_k, _ = cache.push(k, mx.zeros((1, 1, 1, 0), dtype=k.dtype))
        n_base, n_tail = base_k.shape[2], tail_k.shape[2]
        kv_len = n_base + n_tail
        if self.index_topk >= kv_len:
            return None
        # Scores are per key, so the cache and the tail can be scored apart.
        scores = mx.concatenate(
            [
                self._score_chunk(q, base_k, weights, kv_len - 1, None),
                self._score_chunk(q, tail_k, weights, n_tail - 1, None),
            ],
            axis=-1,
        )
        return _select_topk(scores, self.index_topk)


class MistralSparseMQAAttention(nn.Module):
    """NoPE Multi-Query Attention with optional DSA top-k sparse selection."""

    kv_affine8 = False

    def __init__(
        self,
        config: TextConfig,
        *,
        has_indexer: bool = True,
        index_topk: int | None = None,
        index_n_heads: int | None = None,
        index_head_dim: int | None = None,
        indexer_norm_eps: float | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.v_head_dim = config.v_head_dim or config.head_dim
        self.q_size = self.num_heads * self.head_dim
        self.k_size = self.num_kv_heads * self.head_dim
        self.v_size = self.num_kv_heads * self.v_head_dim
        self.scale = self.head_dim**-0.5

        self.qkv_proj = nn.Linear(
            self.hidden_size, self.q_size + self.k_size + self.v_size, bias=False
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.v_head_dim, self.hidden_size, bias=False
        )

        topk = index_topk if index_topk is not None else config.index_topk
        self.has_indexer = bool(has_indexer and topk is not None)
        if self.has_indexer:
            assert topk is not None
            self.indexer: MistralLarge5Indexer | None = MistralLarge5Indexer(
                hidden_size=config.hidden_size,
                n_heads=index_n_heads or config.index_n_heads,
                head_dim=index_head_dim or config.index_head_dim,
                topk=topk,
                norm_eps=indexer_norm_eps or config.indexer_norm_eps,
            )
        else:
            self.indexer = None

    def _sparse_mqa(
        self,
        queries: mx.array,
        keys: mx.array,
        values: mx.array,
        topk_idx: mx.array,
        mask: Any | None,
    ) -> mx.array:
        batch, _, q_len, _ = queries.shape
        kv_len = keys.shape[2]

        offset = kv_len - q_len
        q_pos = mx.arange(offset, kv_len, dtype=mx.int32)[None, :, None]
        valid = topk_idx <= q_pos
        if isinstance(mask, mx.array) and mask.ndim == 4:
            valid = valid & mx.take_along_axis(mask[:, 0], topk_idx, axis=-1)

        packed = keys.dtype == mx.uint8
        if packed and q_len >= _SPARSE_MQA_BATCHED_ROWS:
            keys = kv_affine8.unpack(keys, queries.dtype)
            values = kv_affine8.unpack(values, queries.dtype)
            packed = False

        if q_len == 1 and not packed:
            idx_1 = topk_idx[:, 0, :]
            k_sel = mx.take_along_axis(keys.squeeze(1), idx_1[:, :, None], axis=1)[
                :, None, :, :
            ]
            v_sel = mx.take_along_axis(values.squeeze(1), idx_1[:, :, None], axis=1)[
                :, None, :, :
            ]
            sel_mask = valid[:, None, :, :]
            return mx.fast.scaled_dot_product_attention(
                queries, k_sel, v_sel, scale=self.scale, mask=sel_mask
            )

        if (
            mx.default_device() == mx.gpu
            and not isinstance(mask, mx.array)
            and q_len >= _SPARSE_MQA_BATCHED_ROWS
            and sparse_mqa_nax.supports(queries, keys, values, topk_idx)
        ):
            kernel = sparse_mqa_nax if is_nax_available() else sparse_mqa_metal3
            return kernel.sparse_mqa_attention(
                queries, keys, values, topk_idx, self.scale
            )

        outs: list[mx.array] = []
        k_flat = keys.squeeze(1)
        v_flat = values.squeeze(1)
        topk = topk_idx.shape[-1]
        b_idx = (
            mx.arange(batch, dtype=mx.int32)[:, None, None] if batch > 1 else None
        )
        for start in range(0, q_len, _SPARSE_MQA_MICRO_CHUNK):
            end = min(start + _SPARSE_MQA_MICRO_CHUNK, q_len)
            chunk_len = end - start
            q_c = queries[:, :, start:end, :].transpose(0, 2, 1, 3)
            idx_c = topk_idx[:, start:end, :]
            val_c = valid[:, start:end, :]
            if packed:
                k_sel = kv_affine8.gather(k_flat, idx_c, queries.dtype)
                v_sel = kv_affine8.gather(v_flat, idx_c, queries.dtype)
            elif b_idx is None:
                k_sel = mx.take(k_flat.reshape(-1, k_flat.shape[-1]), idx_c, axis=0)
                v_sel = mx.take(v_flat.reshape(-1, v_flat.shape[-1]), idx_c, axis=0)
            else:
                k_sel = k_flat[b_idx, idx_c]
                v_sel = v_flat[b_idx, idx_c]

            if q_len >= _SPARSE_MQA_BATCHED_ROWS:
                scores = (
                    mx.matmul(q_c, k_sel.swapaxes(-1, -2)).astype(mx.float32)
                    * self.scale
                )
                scores = mx.where(val_c[:, :, None, :], scores, -mx.inf)
                probs = mx.softmax(scores, axis=-1).astype(v_sel.dtype)
                outs.append(mx.matmul(probs, v_sel).transpose(0, 2, 1, 3))
                continue

            eff_b = batch * chunk_len
            out_c = mx.fast.scaled_dot_product_attention(
                q_c.reshape(eff_b, self.num_heads, 1, self.head_dim),
                k_sel.reshape(eff_b, 1, topk, self.head_dim),
                v_sel.reshape(eff_b, 1, topk, self.v_head_dim),
                scale=self.scale,
                mask=val_c.reshape(eff_b, 1, 1, topk),
            )
            out_c = out_c.reshape(
                batch, chunk_len, self.num_heads, self.v_head_dim
            ).transpose(0, 2, 1, 3)
            outs.append(out_c)
        return outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=2)

    def _chain_step(
        self,
        x: mx.array,
        queries: mx.array,
        keys: mx.array,
        values: mx.array,
        kv_cache: ChainTail,
        idx_cache: ChainTail,
    ) -> tuple[mx.array, mx.array | None]:
        """One draft-chain row: the one-row path of ``__call__``, cache left as it is."""
        base_k, base_v = kv_cache.base_view()
        tail_k, tail_v = kv_cache.push(keys, values)
        topk_idx = self.indexer.chain_topk(x, idx_cache)
        n_base = base_k.shape[2]
        if topk_idx is None:
            output = self._full_attention(
                queries,
                mx.concatenate([base_k, tail_k], axis=2),
                mx.concatenate([base_v, tail_v], axis=2),
                None,
            )
        else:
            kv_len = n_base + tail_k.shape[2]
            valid = topk_idx <= kv_len - 1
            idx_1 = topk_idx[:, 0, :]
            in_base = (idx_1 < n_base)[:, :, None]
            base_at = mx.minimum(idx_1, n_base - 1)[:, :, None]
            tail_at = mx.maximum(idx_1 - n_base, 0)[:, :, None]

            def pick(base, tail):
                return mx.where(
                    in_base,
                    mx.take_along_axis(base.squeeze(1), base_at, axis=1),
                    mx.take_along_axis(tail.squeeze(1), tail_at, axis=1),
                )[:, None, :, :]

            output = mx.fast.scaled_dot_product_attention(
                queries,
                pick(base_k, tail_k),
                pick(base_v, tail_v),
                scale=self.scale,
                mask=valid[:, None, :, :],
            )
        output = output.transpose(0, 2, 1, 3).reshape(1, 1, self.num_heads * self.v_head_dim)
        return project(self.o_proj, output), topk_idx

    def _full_attention(
        self, queries: mx.array, keys: mx.array, values: mx.array, mask: Any | None
    ) -> mx.array:
        if keys.dtype == mx.uint8:
            keys = kv_affine8.unpack(keys, queries.dtype)
            values = kv_affine8.unpack(values, queries.dtype)
        return mx.fast.scaled_dot_product_attention(
            queries, keys, values, scale=self.scale, mask=mask
        )

    def __call__(
        self,
        x: mx.array,
        mask: Any | None = None,
        cache: Any | None = None,
        shared_topk_idx: mx.array | None = None,
    ) -> tuple[mx.array, mx.array | None]:
        batch, q_len, _ = x.shape

        qkv = project(self.qkv_proj, x)
        queries, keys, values = mx.split(
            qkv, [self.q_size, self.q_size + self.k_size], axis=-1
        )
        queries = queries.reshape(batch, q_len, self.num_heads, self.head_dim).transpose(
            0, 2, 1, 3
        )
        keys = keys.reshape(batch, q_len, self.num_kv_heads, self.head_dim).transpose(
            0, 2, 1, 3
        )
        values = values.reshape(
            batch, q_len, self.num_kv_heads, self.v_head_dim
        ).transpose(0, 2, 1, 3)

        kv_cache = cache[0] if (cache is not None and self.indexer is not None) else cache
        idx_cache = cache[1] if (cache is not None and self.indexer is not None) else None

        if (
            batch == 1
            and q_len == 1
            and type(kv_cache) is ChainTail
            and type(idx_cache) is ChainTail
            and not self.kv_affine8
        ):
            return self._chain_step(x, queries, keys, values, kv_cache, idx_cache)

        if kv_cache is not None:
            if self.kv_affine8:
                keys, values = kv_affine8.pack(keys), kv_affine8.pack(values)
            keys, values = kv_cache.update_and_fetch(keys, values)

        topk_idx = shared_topk_idx
        if self.indexer is not None:
            topk_idx = self.indexer(x, mask=mask, cache=idx_cache)

        if (
            q_len > 1
            and qwen35_verify_qmm.is_row_exact_armed()
            and (topk_idx is None or keys.shape[2] - q_len < topk_idx.shape[-1])
        ):
            rows = []
            for i in range(q_len):
                length = keys.shape[2] - q_len + i + 1
                q = queries[:, :, i : i + 1]
                k, v = keys[:, :, :length], values[:, :, :length]
                row_mask = (
                    mask[..., i : i + 1, :length]
                    if isinstance(mask, mx.array)
                    else None
                )
                if topk_idx is None or length <= topk_idx.shape[-1]:
                    rows.append(self._full_attention(q, k, v, row_mask))
                else:
                    rows.append(
                        self._sparse_mqa(q, k, v, topk_idx[:, i : i + 1], row_mask)
                    )
            output = mx.concatenate(rows, axis=2)
        elif topk_idx is not None:
            output = self._sparse_mqa(queries, keys, values, topk_idx, mask)
        else:
            output = self._full_attention(queries, keys, values, mask)

        output = output.transpose(0, 2, 1, 3).reshape(
            batch, q_len, self.num_heads * self.v_head_dim
        )
        return project(self.o_proj, output), topk_idx
