# SPDX-License-Identifier: Apache-2.0
"""LFM3 verify of a draft tree: every row reads the cache and its own ancestors.

The forward leaves the caches as they were and returns each layer's new rows;
``TreeRows.commit`` then appends the accepted path, so nothing is rolled back.
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import mlx.nn as nn

from ..qwen35_verify_qmm import set_verify_qmm_armed

try:
    from mlx_vlm.models import cache as vlm_cache
except ImportError:  # Cluster ranks can run without mlx-vlm.
    vlm_cache = None

# Row t's window ends at its own input and runs back along its ancestors, then
# into the inputs before the block.
_CONV_SOURCE = """
    const uint c = thread_position_in_grid.x;
    const uint r = thread_position_in_grid.y;
    const int d = depths[r];
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        const int t = d - (K - 1) + k;
        const T v = t < 0 ? state[(K - 1 + t) * H + c] : x[lineage[r * R + t] * H + c];
        acc += float(weight[c * K + k]) * float(v);
    }
    out[r * H + c] = T(acc);
"""
_CONV_KERNEL = None


def _convolve(conv, x, state, tree):
    global _CONV_KERNEL
    if _CONV_KERNEL is None:
        _CONV_KERNEL = mx.fast.metal_kernel(
            name="omlx_lfm3_tree_conv",
            input_names=["x", "state", "weight", "depths", "lineage"],
            output_names=["out"],
            source=_CONV_SOURCE,
        )
    _, rows, width = x.shape
    (out,) = _CONV_KERNEL(
        inputs=[x, state, conv.conv.weight, tree.depths, tree.lineage],
        template=[("T", x.dtype), ("H", width), ("R", rows), ("K", conv.L_cache)],
        grid=(width, rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )
    return out


class TreeRows:
    """What each layer's cache would gain from the verified rows."""

    def __init__(self) -> None:
        self.layers: list[tuple] = []
        self.path: mx.array | None = None

    def commit(self, caches: list[Any], kept: int) -> None:
        """Append the first ``kept`` rows of the accepted path."""
        rows = self.path[:kept]
        for cache, new in zip(caches, self.layers):
            if len(new) == 2:
                inputs, state = new
                joined = mx.concatenate([state, mx.take(inputs, rows, axis=1)], axis=1)
                cache[0] = joined[:, -state.shape[1] :]
                cache.advance(kept)
            else:
                keys, values, _ = new
                cache.update_and_fetch(
                    mx.take(keys, rows, axis=2), mx.take(values, rows, axis=2)
                )


def supports(caches: list[Any]) -> bool:
    """One request's caches, with nothing padded."""
    return vlm_cache is not None and all(
        isinstance(cache, (vlm_cache.KVCache, vlm_cache.RotatingKVCache))
        or (
            isinstance(cache, vlm_cache.ArraysCache)
            and cache.left_padding is None
            and cache.lengths is None
        )
        for cache in caches
    )


def _slot_positions(cache) -> mx.array:
    """Token position in each slot of a rotating cache."""
    slots = cache.keys.shape[2]
    index = mx.arange(slots)
    if cache.offset < slots:
        return mx.where(index < cache.offset, index, -1)
    newest = cache.offset - cache._idx
    return index + mx.where(index < cache._idx, newest, newest - slots)


def _attend(attn, x, cache, tree, window):
    _, rows, _ = x.shape
    heads, kv_heads, dim = attn.n_heads, attn.n_kv_heads, attn.head_dim
    positions = tree.depths + cache.offset

    def rotate(y):  # Every row has its own position: rows become the batch.
        return attn.rope(y.transpose(1, 2, 0, 3), positions).transpose(2, 1, 0, 3)

    q = rotate(attn.q_norm(attn.q_proj(x).reshape(1, rows, heads, dim)))
    k = rotate(attn.k_norm(attn.k_proj(x).reshape(1, rows, kv_heads, dim)))
    v = attn.v_proj(x).reshape(1, rows, kv_heads, dim).transpose(0, 2, 1, 3)
    if cache.keys is None:
        keys, values, mask = k, v, tree.seen
    elif window is None:
        keys, values = cache.update_and_fetch(k, v)
        cache.trim(rows)
        past = mx.ones((rows, cache.offset), dtype=mx.bool_)
        mask = mx.concatenate([past, tree.seen], axis=1)
    else:
        slots = _slot_positions(cache)
        past = (slots >= 0) & (slots > positions[:, None] - window)
        keys = mx.concatenate([cache.keys, k], axis=2)
        values = mx.concatenate([cache.values, v], axis=2)
        mask = mx.concatenate([past, tree.seen], axis=1)
    out = mx.fast.scaled_dot_product_attention(
        q, keys, values, scale=attn.scale, mask=mask
    ).transpose(0, 2, 1, 3)
    out = out * mx.sigmoid(attn.gate_proj(x))[..., None]
    return attn.o_proj(out.reshape(1, rows, -1)), (k, v, None)


def _short_conv(conv, x, cache, tree):
    b, c, x = mx.split(conv.in_proj(x), 3, axis=-1)
    x = b * x
    state = cache[0]
    if state is None:
        state = mx.zeros((1, conv.L_cache - 1, x.shape[-1]), dtype=x.dtype)
    return conv.out_proj(c * _convolve(conv, x, state, tree)), (x, state)


def verify(language_model: nn.Module, tokens, caches, tree, capture_layer_ids):
    """``(logits, captured layer outputs, TreeRows)`` for the anchor and tree."""
    set_verify_qmm_armed(True)
    try:
        return _forward(language_model, tokens, caches, tree, capture_layer_ids)
    finally:
        set_verify_qmm_armed(False)


def _forward(language_model, tokens, caches, tree, capture_layer_ids):
    model = language_model.model
    wanted, captured, rows = set(capture_layer_ids), {}, TreeRows()
    h = model.embed_tokens(tokens.reshape(1, -1))
    for index, (layer, cache) in enumerate(zip(model.layers, caches)):
        x = layer.operator_norm(h)
        if layer.is_attention_layer:
            sliding = layer.layer_type == "sliding_attention"
            window = model.config.sliding_window if sliding else None
            x, new = _attend(layer.self_attn, x, cache, tree, window)
        else:
            x, new = _short_conv(layer.conv, x, cache, tree)
        rows.layers.append(new)
        h = h + (layer.post_operator_norm(x) if layer.use_sandwich_norm else x)
        x = layer.feed_forward(layer.ffn_norm(h))
        h = h + (layer.post_ffn_norm(x) if layer.use_sandwich_norm else x)
        if index in wanted:
            captured[index] = h
    h = model.embedding_norm(h)
    head = getattr(language_model, "lm_head", None) or model.embed_tokens.as_linear
    return head(h), [captured[i] for i in capture_layer_ids], rows
