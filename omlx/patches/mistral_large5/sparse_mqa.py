# SPDX-License-Identifier: Apache-2.0
"""NoPE Sparse MQA and DSA Lightning Indexer for Mistral Large 5."""

from typing import Any

import mlx.core as mx
import mlx.nn as nn

from .config import TextConfig


class MistralLarge5Indexer(nn.Module):
    """NoPE DSA lightning indexer (4 heads, dim 128, topk 2048)."""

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

    def __call__(
        self,
        x: mx.array,
        mask: Any | None = None,
        cache: Any | None = None,
    ) -> mx.array | None:
        batch, q_len, _ = x.shape
        q = self.wq_b(self.q_input_norm(x)).reshape(
            batch, q_len, self.n_heads, self.head_dim
        )
        k = self.k_norm(self.wk(x)).reshape(batch, 1, q_len, self.head_dim)
        weights = self.weights_proj(x).astype(mx.float32) * self.weights_scale

        if cache is not None:
            k, _ = cache.update_and_fetch(
                k, mx.zeros((batch, 1, q_len, 0), dtype=k.dtype)
            )

        kv_len = k.shape[2]
        if self.index_topk >= kv_len:
            return None

        k_mat = k.squeeze(1).astype(mx.float32)
        q_mat = q.astype(mx.float32)
        dots = mx.einsum("blhd,bsd->blhs", q_mat, k_mat)
        scores = mx.sum(mx.maximum(dots, 0.0) * weights[..., None], axis=-2)

        offset = kv_len - q_len
        q_pos = mx.arange(offset, kv_len, dtype=mx.int32)[None, :, None]
        k_pos = mx.arange(kv_len, dtype=mx.int32)[None, None, :]
        causal_allowed = k_pos <= q_pos
        scores = mx.where(
            causal_allowed, scores, mx.array(-float("inf"), dtype=mx.float32)
        )

        if isinstance(mask, mx.array):
            if mask.dtype == mx.bool_:
                scores = mx.where(
                    mask.squeeze(1), scores, mx.array(-float("inf"), dtype=mx.float32)
                )
            else:
                scores = scores + mask.squeeze(1).astype(mx.float32)

        topk_idx = mx.argpartition(-scores, kth=self.index_topk - 1, axis=-1)[
            ..., : self.index_topk
        ]
        return topk_idx


class MistralSparseMQAAttention(nn.Module):
    """NoPE Multi-Query Attention with optional DSA top-k sparse selection."""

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
        """Exact top-k sparse MQA attention over selected key/value rows."""
        batch, _, q_len, _ = queries.shape
        kv_len = keys.shape[2]

        offset = kv_len - q_len
        q_pos = mx.arange(offset, kv_len, dtype=mx.int32)[None, :, None]
        valid = topk_idx <= q_pos

        if q_len == 1:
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

        chunk_size = 256
        outs = []
        k_flat = keys.squeeze(1)
        v_flat = values.squeeze(1)
        for start in range(0, q_len, chunk_size):
            end = min(start + chunk_size, q_len)
            q_c = queries[:, :, start:end, :]
            idx_c = topk_idx[:, start:end, :]
            val_c = valid[:, start:end, :]
            lc = end - start
            sel_mask = mx.zeros((batch, lc, kv_len), dtype=mx.bool_)
            b_idx = mx.arange(batch, dtype=mx.int32)[:, None, None]
            l_idx = mx.arange(lc, dtype=mx.int32)[None, :, None]
            sel_mask = sel_mask.at[b_idx, l_idx, idx_c].add(val_c)
            if isinstance(mask, mx.array) and mask.dtype == mx.bool_:
                sel_mask = sel_mask & mask[:, 0, start:end, :]
            out_c = mx.fast.scaled_dot_product_attention(
                q_c,
                k_flat[:, None, :, :],
                v_flat[:, None, :, :],
                scale=self.scale,
                mask=sel_mask[:, None, :, :],
            )
            outs.append(out_c)
        return mx.concatenate(outs, axis=2)

    def __call__(
        self,
        x: mx.array,
        mask: Any | None = None,
        cache: Any | None = None,
        shared_topk_idx: mx.array | None = None,
    ) -> tuple[mx.array, mx.array | None]:
        batch, q_len, _ = x.shape

        qkv = self.qkv_proj(x)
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

        if kv_cache is not None:
            keys, values = kv_cache.update_and_fetch(keys, values)

        topk_idx = shared_topk_idx
        if self.indexer is not None:
            topk_idx = self.indexer(x, mask=mask, cache=idx_cache)

        if topk_idx is not None:
            output = self._sparse_mqa(queries, keys, values, topk_idx, mask)
        else:
            output = mx.fast.scaled_dot_product_attention(
                queries, keys, values, scale=self.scale, mask=mask
            )

        output = output.transpose(0, 2, 1, 3).reshape(
            batch, q_len, self.num_heads * self.v_head_dim
        )
        return self.o_proj(output), topk_idx
