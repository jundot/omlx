# SPDX-License-Identifier: Apache-2.0
# Follows the Dory2.0 model NVIDIA wrote for vLLM (vllm-project/vllm#69214).
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved. Apache-2.0.
"""Nemotron-Labs Dory2.0: gated delta product and attention layers in a loop.

The input layers run once, the recurrent layers ``n_recurrent_loops`` times and
the output layers once. Every loop has its own caches, in execution order.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import (
    BaseModelArgs,
    create_attention_mask,
    create_ssm_mask,
    scaled_dot_product_attention,
)
from mlx_lm.models.cache import ArraysCache, KVCache
from mlx_lm.models.gated_delta import gated_delta_update, normalize_qk

from .delta_rule import delta_rule

_NO_DECAY = -1e4


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    layer_types: list[str]
    n_input_layers: int
    n_recurrent_layers: int
    n_recurrent_loops: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    linear_num_value_heads: int
    linear_value_head_dim: int
    linear_num_key_heads: int
    linear_key_head_dim: int
    linear_conv_kernel_dim: int
    linear_num_householder: int
    loop_conditioning_hidden_size: int
    loop_conditioning_max_loops: int
    loop_adapter_rank: int
    rms_norm_eps: float
    recurrent_kv_cache_mode: str = "per_loop"

    def __post_init__(self):
        if self.n_recurrent_loops < 1:
            raise ValueError("Dory2 needs n_recurrent_loops of at least 1")
        if self.recurrent_kv_cache_mode != "per_loop":
            raise ValueError("Dory2 supports recurrent_kv_cache_mode per_loop only")


class GatedGroupNorm(nn.Module):
    """RMS norm of ``x * silu(gate)`` within each of ``groups`` equal slices."""

    def __init__(self, dims: int, groups: int, eps: float):
        super().__init__()
        self.weight = mx.ones((dims,))
        self.groups = groups
        self.eps = eps

    def __call__(self, x: mx.array, gate: mx.array) -> mx.array:
        y = x.astype(mx.float32) * nn.silu(gate.astype(mx.float32))
        y = mx.fast.rms_norm(mx.unflatten(y, -1, (self.groups, -1)), None, self.eps)
        return (mx.flatten(y, -2) * self.weight).astype(x.dtype)


class GatedDeltaProduct(nn.Module):
    """Gated delta rule with ``linear_num_householder`` writes per token.

    The writes run as consecutive steps of one gated delta sequence. The state
    decays on a token's first step and the query reads it after the last.
    """

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.steps = args.linear_num_householder
        self.num_value_heads = args.linear_num_value_heads
        self.num_key_heads = args.linear_num_key_heads
        self.value_head_dim = args.linear_value_head_dim
        self.key_head_dim = args.linear_key_head_dim
        self.value_dim = self.num_value_heads * self.value_head_dim
        self.key_dim = self.num_key_heads * self.key_head_dim
        self.conv_kernel_size = args.linear_conv_kernel_dim
        self.conv_dim = self.steps * self.value_dim + (self.steps + 1) * self.key_dim

        dims = args.hidden_size
        self.z_proj = nn.Linear(dims, self.value_dim, bias=False)
        self.v_proj = nn.Linear(dims, self.steps * self.value_dim, bias=False)
        self.k_proj = nn.Linear(dims, self.steps * self.key_dim, bias=False)
        self.q_proj = nn.Linear(dims, self.key_dim, bias=False)
        self.b_proj = nn.Linear(dims, self.steps * self.num_value_heads, bias=False)
        self.a_proj = nn.Linear(dims, self.num_value_heads, bias=False)
        self.conv1d = nn.Conv1d(
            self.conv_dim,
            self.conv_dim,
            self.conv_kernel_size,
            groups=self.conv_dim,
            bias=False,
        )
        self.A_log = mx.zeros((self.num_value_heads,))
        self.dt_bias = mx.ones((self.num_value_heads,))
        self.norm = GatedGroupNorm(
            self.value_dim, self.num_key_heads, args.rms_norm_eps
        )
        self.out_proj = nn.Linear(self.value_dim, dims, bias=False)

    def _convolve(
        self, x: mx.array, mask: mx.array | None, cache: ArraysCache | None
    ) -> mx.array:
        if mask is not None:
            x = mx.where(mask[..., None], x, 0)
        batch, length, _ = x.shape
        keep = self.conv_kernel_size - 1
        if cache is None or cache[0] is None:
            state = mx.zeros((batch, keep, self.conv_dim), x.dtype)
        else:
            state = cache[0]
        x = mx.concatenate([state, x], axis=1)
        if cache is not None:
            if cache.lengths is None:
                cache[0] = mx.contiguous(x[:, -keep:])
            else:
                ends = mx.clip(cache.lengths, 0, length)
                positions = (ends[:, None] + mx.arange(keep))[..., None]
                cache[0] = mx.take_along_axis(x, positions, axis=1)
        return nn.silu(self.conv1d(x))

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | None = None,
        cache: ArraysCache | None = None,
    ) -> mx.array:
        batch, length, _ = x.shape
        steps = length * self.steps

        vkq = mx.concatenate([self.v_proj(x), self.k_proj(x), self.q_proj(x)], axis=-1)
        v, k, q = mx.split(
            self._convolve(vkq, mask, cache),
            [self.steps * self.value_dim, self.conv_dim - self.key_dim],
            axis=-1,
        )
        q, k = normalize_qk(
            q.reshape(batch, length, 1, self.num_key_heads, self.key_head_dim),
            k.reshape(batch, steps, self.num_key_heads, self.key_head_dim),
            inv_scale=self.key_head_dim**-0.5,
            eps=1e-6,
        )
        a = mx.pad(
            self.a_proj(x).astype(mx.float32)[:, :, None],
            [(0, 0), (0, 0), (0, self.steps - 1), (0, 0)],
            constant_values=_NO_DECAY,
        )
        v = v.reshape(batch, steps, self.num_value_heads, self.value_head_dim)
        a = a.reshape(batch, steps, self.num_value_heads)
        b = self.b_proj(x).reshape(batch, steps, self.num_value_heads)
        if self.training and cache is None:
            out = mx.checkpoint(delta_rule)(
                q[:, :, 0], k, v, a, b, self.A_log, self.dt_bias
            )
        else:
            out, state = gated_delta_update(
                mx.repeat(q, self.steps, axis=2).reshape(k.shape),
                k,
                v,
                a,
                b,
                self.A_log,
                self.dt_bias,
                None if cache is None else cache[1],
                None if mask is None else mx.repeat(mask, self.steps, axis=1),
            )
            if cache is not None:
                cache[1] = state
                cache.advance(length)
            out = out[:, self.steps - 1 :: self.steps]

        out = out.reshape(batch, length, -1).astype(x.dtype)
        return self.out_proj(self.norm(out, self.z_proj(x)))


class Attention(nn.Module):
    """Grouped-query attention without positional embeddings."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.num_heads = args.num_attention_heads
        self.num_kv_heads = args.num_key_value_heads
        self.scale = args.head_dim**-0.5
        dims = args.hidden_size
        self.q_proj = nn.Linear(dims, self.num_heads * args.head_dim, bias=False)
        self.k_proj = nn.Linear(dims, self.num_kv_heads * args.head_dim, bias=False)
        self.v_proj = nn.Linear(dims, self.num_kv_heads * args.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * args.head_dim, dims, bias=False)

    def __call__(
        self, x: mx.array, mask: mx.array | str | None = None, cache: Any = None
    ) -> mx.array:
        q = mx.unflatten(self.q_proj(x), -1, (self.num_heads, -1)).swapaxes(1, 2)
        k = mx.unflatten(self.k_proj(x), -1, (self.num_kv_heads, -1)).swapaxes(1, 2)
        v = mx.unflatten(self.v_proj(x), -1, (self.num_kv_heads, -1)).swapaxes(1, 2)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        out = scaled_dot_product_attention(
            q, k, v, cache=cache, scale=self.scale, mask=mask
        )
        return self.o_proj(out.swapaxes(1, 2).flatten(-2))


class MLP(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.up_proj = nn.Linear(args.hidden_size, args.intermediate_size, bias=False)
        self.down_proj = nn.Linear(args.intermediate_size, args.hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(mx.square(nn.relu(self.up_proj(x))))


class LoopConditioning(nn.Module):
    """Scale, shift, low-rank adapter and output gate of a layer in one loop."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        dims, cond_dims = args.hidden_size, args.loop_conditioning_hidden_size
        self.gamma_head = nn.Linear(cond_dims, dims)
        self.beta_head = nn.Linear(cond_dims, dims)
        self.gate_head = nn.Linear(cond_dims, dims)
        self.adapter_gate = nn.Linear(cond_dims, args.loop_adapter_rank)
        self.down_proj = nn.Linear(dims, args.loop_adapter_rank, bias=False)
        self.up_proj = nn.Linear(args.loop_adapter_rank, dims, bias=False)

    def vectors(self, condition: mx.array) -> tuple[mx.array, ...]:
        return (
            1 + self.gamma_head(condition),
            self.beta_head(condition),
            self.adapter_gate(condition),
            1 + self.gate_head(condition),
        )

    def __call__(self, x: mx.array, vectors: tuple[mx.array, ...]) -> mx.array:
        scale, shift, adapter_gate, _ = vectors
        x = scale * x + shift
        return x + self.up_proj(adapter_gate * self.down_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, args: ModelArgs, layer_idx: int):
        super().__init__()
        self.layer_type = args.layer_types[layer_idx]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        if self.layer_type == "linear_attention":
            self.mixer = GatedDeltaProduct(args)
        elif self.layer_type == "full_attention":
            self.mixer = Attention(args)
        else:
            self.mixer = MLP(args)
        if layer_idx >= args.n_input_layers:
            self.loop_conditioning = LoopConditioning(args)

    def __call__(
        self,
        x: mx.array,
        masks: dict[str, Any],
        caches: Iterator[Any],
        vectors: tuple[mx.array, ...] | None = None,
    ) -> mx.array:
        h = self.norm(x)
        if vectors is not None:
            h = self.loop_conditioning(h, vectors)
        if self.layer_type == "mlp":
            h = self.mixer(h)
        else:
            h = self.mixer(h, masks[self.layer_type], next(caches))
        if vectors is not None:
            h = h * vectors[-1]
        return x + h


def _sinusoidal_embedding(value: float, dims: int) -> mx.array:
    half = dims // 2
    freqs = mx.exp(-math.log(100.0) * mx.arange(half, dtype=mx.float32) / half)
    angles = value * freqs * 100.0
    return mx.concatenate([mx.cos(angles), mx.sin(angles)])


class LoopConditioner(nn.Module):
    """Embed a loop's progress and the loop budget, both fractions of 1."""

    def __init__(self, dims: int):
        super().__init__()
        self.dims = dims
        self.mlp = [nn.Linear(2 * dims, dims), nn.SiLU(), nn.Linear(dims, dims)]

    def __call__(self, progress: float, budget: float) -> mx.array:
        x = mx.concatenate(
            [
                _sinusoidal_embedding(progress, self.dims),
                _sinusoidal_embedding(budget, self.dims),
            ]
        ).astype(self.mlp[0].bias.dtype)
        for layer in self.mlp:
            x = layer(x)
        return x


class LoopSeam(nn.Module):
    """Conditioned entry into and exit from one loop of the recurrent layers."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        dims, cond_dims = args.hidden_size, args.loop_conditioning_hidden_size
        self.entry_norm = nn.RMSNorm(dims, eps=args.rms_norm_eps)
        self.entry_gamma = nn.Linear(cond_dims, dims)
        self.entry_beta = nn.Linear(cond_dims, dims)
        self.input_mix = nn.Linear(cond_dims, dims)
        self.exit_gate = nn.Linear(cond_dims, dims)

    def vectors(self, condition: mx.array, loop: int) -> tuple[mx.array, ...]:
        exit_gate = self.exit_gate(condition)
        return (
            1 + self.entry_gamma(condition),
            self.entry_beta(condition),
            self.input_mix(condition),
            1 + exit_gate if loop == 0 else exit_gate,
        )

    def entry(
        self, loop_input: mx.array, input_h: mx.array, vectors: tuple[mx.array, ...]
    ) -> mx.array:
        scale, shift, input_mix, _ = vectors
        return scale * self.entry_norm(loop_input) + shift + input_mix * input_h


class StateUpdate(nn.Module):
    def __init__(self, dims: int):
        super().__init__()
        self.proj = nn.Linear(dims, dims)
        self.base_alpha_raw = mx.zeros((dims,))

    def __call__(
        self, state: mx.array, new_state: mx.array, loop_input: mx.array
    ) -> mx.array:
        rate = mx.sigmoid(self.proj(loop_input)) * nn.softplus(self.base_alpha_raw)
        return state + rate * (new_state - state)


class Dory2Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [DecoderLayer(args, i) for i in range(args.num_hidden_layers)]
        self.norm_f = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.loop_conditioner = LoopConditioner(args.loop_conditioning_hidden_size)
        self.loop_seam = LoopSeam(args)
        self.state_update = StateUpdate(args.hidden_size)
        self._loop_vectors = None

    @property
    def blocks(self) -> tuple[list[DecoderLayer], ...]:
        """The input, recurrent and output layers."""
        first = self.args.n_input_layers
        last = first + self.args.n_recurrent_layers
        return self.layers[:first], self.layers[first:last], self.layers[last:]

    @property
    def cache_types(self) -> list[str]:
        """Layer type behind each cache, in execution order."""
        input_layers, recurrent_layers, output_layers = self.blocks
        loops = recurrent_layers * self.args.n_recurrent_loops
        return [
            layer.layer_type
            for layer in input_layers + loops + output_layers
            if layer.layer_type != "mlp"
        ]

    def loop_conditions(self) -> list[mx.array]:
        loops = self.args.n_recurrent_loops
        max_loops = self.args.loop_conditioning_max_loops
        budget = min(loops, max_loops) / max_loops
        return [
            self.loop_conditioner((loop + 1) / loops, budget) for loop in range(loops)
        ]

    def _condition_loops(self) -> tuple[list, list, list]:
        conditions = self.loop_conditions()
        _, recurrent_layers, output_layers = self.blocks
        return (
            [self.loop_seam.vectors(c, loop) for loop, c in enumerate(conditions)],
            [
                [layer.loop_conditioning.vectors(c) for layer in recurrent_layers]
                for c in conditions
            ],
            [
                layer.loop_conditioning.vectors(conditions[-1])
                for layer in output_layers
            ],
        )

    def loop_vectors(self) -> tuple[list, list, list]:
        """Conditioning of the seam, the recurrent layers and the output layers.

        It depends on the weights alone, so inference computes it only once.
        """
        if self.training:
            return self._condition_loops()
        if self._loop_vectors is None:
            self._loop_vectors = self._condition_loops()
            mx.eval(self._loop_vectors)
        return self._loop_vectors

    def reset_projection_state(self) -> None:
        self._loop_vectors = None

    def enter_loop(
        self,
        loop: int,
        state: mx.array,
        input_h: mx.array,
        seam: tuple[mx.array, ...],
    ) -> mx.array:
        h = state + input_h
        return self.loop_seam.entry(h, input_h, seam) if loop > 0 else h

    def leave_loop(
        self,
        state: mx.array,
        input_h: mx.array,
        h: mx.array,
        seam: tuple[mx.array, ...],
    ) -> mx.array:
        new_state = self.state_update(state, h, state + input_h)
        return state + seam[-1] * (new_state - state)

    def __call__(
        self,
        inputs: mx.array,
        cache: list[Any] | None = None,
        input_embeddings: mx.array | None = None,
    ) -> mx.array:
        h = self.embed_tokens(inputs) if input_embeddings is None else input_embeddings
        types = self.cache_types
        if cache is None:
            cache = [None] * len(types)
        masks = {
            "full_attention": create_attention_mask(
                h, cache[types.index("full_attention")]
            ),
            "linear_attention": create_ssm_mask(
                h, cache[types.index("linear_attention")]
            ),
        }
        caches = iter(cache)
        input_layers, recurrent_layers, output_layers = self.blocks
        seam_vectors, loop_vectors, output_vectors = self.loop_vectors()

        for layer in input_layers:
            h = layer(h, masks, caches)
        input_h = state = h
        for loop, (seam, vectors) in enumerate(zip(seam_vectors, loop_vectors)):
            h = self.enter_loop(loop, state, input_h, seam)
            for layer, layer_vectors in zip(recurrent_layers, vectors):
                h = layer(h, masks, caches, layer_vectors)
            state = self.leave_loop(state, input_h, h, seam)
        h = state
        for layer, layer_vectors in zip(output_layers, output_vectors):
            h = layer(h, masks, caches, layer_vectors)
        return self.norm_f(h)


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = Dory2Model(args)
        self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    def __call__(
        self,
        inputs: mx.array,
        cache: list[Any] | None = None,
        input_embeddings: mx.array | None = None,
    ) -> mx.array:
        return self.lm_head(self.model(inputs, cache, input_embeddings))

    @property
    def layers(self) -> list[DecoderLayer]:
        return self.model.layers

    @property
    def cast_predicate(self):
        return lambda path: not path.endswith(("A_log", "dt_bias"))

    def make_cache(self) -> list[KVCache | ArraysCache]:
        return [
            KVCache() if layer_type == "full_attention" else ArraysCache(size=2)
            for layer_type in self.model.cache_types
        ]

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        return {
            name: (
                weight.swapaxes(1, 2)
                if name.endswith("conv1d.weight") and weight.shape[-1] != 1
                else weight
            )
            for name, weight in weights.items()
        }
