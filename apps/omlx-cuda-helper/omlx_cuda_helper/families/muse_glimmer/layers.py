# SPDX-License-Identifier: Apache-2.0
"""Prefill forward of the Muse Glimmer blocks, batch one and text only.

Each block follows the path the oMLX host takes for a prefill chunk, op by op
and in the same dtypes, so 16-bit activations round as they do there.
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import mlx.nn as nn

from ..inkling2 import kernels as inkling2
from ..qwen3_5 import kernels
from ..qwen3_5 import layers as qwen3_5
from ..qwen3_5.layers import Weights

_NO_SINK = -1e30


def centered_norm(x: mx.array, weight: mx.array, eps: float) -> mx.array:
    """RMS norm with the gain ``1 + weight``, in float32 and rounded once."""
    gain = 1.0 + weight.astype(mx.float32)
    return mx.fast.rms_norm(x, gain, eps).astype(x.dtype)


class KVCache(qwen3_5.KVCache):
    """Keys and values of one layer; with a ``window`` only its last rows stay."""

    def __init__(self, window: int | None):
        super().__init__()
        self.window = window

    def append(self, keys: mx.array, values: mx.array) -> None:
        end = self.offset + keys.shape[2]
        super().append(keys, values)
        self.offset = end

    def drop_unreachable(self) -> None:
        if self.window:
            newest = slice(-self.window, None)
            self.appended = tuple(a[:, :, newest] for a in self.appended)
            self.keys = mx.contiguous(self.keys[:, :, newest])
            self.values = mx.contiguous(self.values[:, :, newest])


class Attention(qwen3_5.Attention):
    """Gated attention over every cached token, or over a sliding window of them."""

    def __init__(self, w: Weights, text: dict[str, Any], index: int):
        self.heads = text["num_attention_heads"]
        self.kv_heads = text["num_key_value_heads"]
        self.head_dim = text["head_dim"]
        self.eps = text["rms_norm_eps"]
        self.query_gain = text["qk_scale_factor"]
        self.rope_base = text["layer_rope_theta"][index]
        sliding = text["layer_types"][index] == "sliding_attention"
        self.window = text["sliding_window"] if sliding else None
        self.q_proj = w.linear("q_proj")
        self.k_proj = w.linear("k_proj")
        self.v_proj = w.linear("v_proj")
        self.gate_proj = w.linear("gate_proj")
        self.o_proj = w.linear("o_proj")
        self.fused = self.windowed = False

    def parameters(self) -> list[mx.array]:
        own = (self.q_proj, self.k_proj, self.v_proj, self.gate_proj, self.o_proj)
        return [a for layer in own for a in layer.parameters()]

    def enable_kernels(self) -> None:
        super().enable_kernels()
        dtype = self.q_proj.dtype
        if not self.window or dtype != mx.bfloat16 or self.head_dim != 128:
            return
        shape = (1, self.kv_heads, self.window + 40, self.head_dim)
        keys = mx.random.normal(shape).astype(dtype)
        values = mx.random.normal(shape).astype(dtype)
        queries = mx.random.normal((1, self.heads, 72, self.head_dim)).astype(dtype)
        self.windowed = False
        want = self.attend(queries, keys, values)
        self.windowed = True
        got = self.attend(queries, keys, values)
        self.windowed = kernels.attention_matches(got, want)

    def attend(
        self, queries: mx.array, keys: mx.array, values: mx.array, step: int = 0
    ) -> mx.array:
        if not self.window or keys.shape[2] <= self.window:
            return super().attend(queries, keys, values, step)
        scale = self.head_dim**-0.5
        if self.windowed:
            queries = queries.transpose(0, 2, 1, 3)
            bias = mx.zeros((*queries.shape[:3], 1), dtype=queries.dtype)
            sink = mx.full(queries.shape[:3], _NO_SINK)
            return inkling2.attention(
                queries, keys, values, bias, sink, scale, self.window
            )
        out = mx.fast.scaled_dot_product_attention(
            *(a.astype(mx.float32) for a in (queries, keys, values)),
            scale=scale,
            mask="causal",
            window_size=self.window,
        )
        return out.astype(queries.dtype).transpose(0, 2, 1, 3)

    def __call__(self, x: mx.array, cache: KVCache) -> mx.array:
        def heads(y: mx.array, count: int) -> mx.array:
            return y.reshape(*x.shape[:2], count, self.head_dim).transpose(0, 2, 1, 3)

        queries = heads(self.q_proj(x), self.heads)
        keys = heads(self.k_proj(x), self.kv_heads)
        queries = mx.fast.rms_norm(queries, None, self.eps).astype(mx.float32)
        queries = (queries * self.query_gain).astype(x.dtype)
        keys = mx.fast.rms_norm(keys, None, self.eps)
        if self.rope_base:
            queries, keys = (
                mx.fast.rope(
                    a,
                    self.head_dim,
                    traditional=False,
                    base=self.rope_base,
                    scale=1.0,
                    offset=cache.offset,
                )
                for a in (queries, keys)
            )
        cache.append(keys, heads(self.v_proj(x), self.kv_heads))
        output = self.attend(queries, cache.keys, cache.values)
        cache.drop_unreachable()
        gate = mx.sigmoid(self.gate_proj(x))
        return self.o_proj(output.reshape(gate.shape) * gate)


class Layer:
    """One decoder layer: attention and the MLP, each between two norms."""

    linear = False

    def __init__(self, w: Weights, text: dict[str, Any], index: int):
        self.eps, self.post_eps = text["rms_norm_eps"], text["post_norm_eps"]
        self.input_norm = w["input_layernorm.weight"]
        self.post_attention_norm = w["post_attention_layernorm.weight"]
        self.pre_mlp_norm = w["pre_feedforward_layernorm.weight"]
        self.post_mlp_norm = w["post_feedforward_layernorm.weight"]
        self.attention = Attention(w.at("self_attn"), text, index)
        self.gate = w.linear("mlp.gate_proj")
        self.up = w.linear("mlp.up_proj")
        self.down = w.linear("mlp.down_proj")

    def parameters(self) -> list[mx.array]:
        linears = (self.gate, self.up, self.down)
        norms = [self.input_norm, self.post_attention_norm]
        norms += [self.pre_mlp_norm, self.post_mlp_norm]
        own = [*norms, *self.attention.parameters()]
        return own + [a for layer in linears for a in layer.parameters()]

    def enable_kernels(self) -> None:
        self.attention.enable_kernels()

    def new_cache(self) -> KVCache:
        return KVCache(self.attention.window)

    def __call__(
        self, x: mx.array, cache: KVCache, frequencies: mx.array | None = None
    ) -> mx.array:
        y = self.attention(centered_norm(x, self.input_norm, self.eps), cache)
        h = x + centered_norm(y, self.post_attention_norm, self.post_eps)
        y = centered_norm(h, self.pre_mlp_norm, self.eps)
        y = self.down(nn.silu(self.gate(y)) * self.up(y))
        return h + centered_norm(y, self.post_mlp_norm, self.post_eps)
