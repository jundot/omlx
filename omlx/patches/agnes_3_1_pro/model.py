# SPDX-License-Identifier: Apache-2.0
# Port of the Agnes-3.1-Pro text decoder (Agnes Team, Apache 2.0) for oMLX.
# Text-only: no vision tower and no MTP weights; the model-level
# hyper-connection mixer replaces the final norm.

import math
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.activations import swiglu
from mlx_lm.models.base import (
    BaseModelArgs,
    create_attention_mask,
    create_ssm_mask,
    scaled_dot_product_attention,
)
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache
from mlx_lm.models.gated_delta import gated_delta_update, normalize_qk
from mlx_lm.models.rope_utils import initialize_rope
from mlx_lm.models.switch_layers import SwitchGLU

from .ngram_ssd import (
    is_ple_shard_key,
    ngram_ssd_active,
    open_ngram_embeddings,
)

_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    return all(value % divisor != 0 for divisor in range(3, math.isqrt(value) + 1, 2))


def _find_nth_prime_after(start: int, count: int) -> int:
    prime = start
    for _ in range(count):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    return prime


def _build_layer_multipliers(
    unigram_vocab_size: int, ngram_size: int, ple_layer_index: int, seed: int
) -> list[int]:
    max_long = (1 << 63) - 1
    multiplier_max = max_long // max(unigram_vocab_size, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index
    multipliers = []
    for index in range(ngram_size):
        value = (base_seed + _SPLITMIX_GAMMA * (index + 1)) & _MASK64
        multipliers.append(2 * (_splitmix64(value) % half_bound) + 1)
    return multipliers


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str = "agnes_pro"
    vocab_size: int = 248320
    hidden_size: int = 2560
    num_hidden_layers: int = 56
    num_attention_heads: int = 24
    num_key_value_heads: int = 2
    head_dim: int = 256
    hidden_act: str = "silu"
    max_position_embeddings: int = 1000000
    rms_norm_eps: float = 1e-6
    attention_bias: bool = False
    layer_types: list = None
    linear_conv_kernel_dim: int = 4
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 48
    moe_intermediate_size: int = 640
    shared_expert_intermediate_size: int = 640
    num_experts: int = 512
    num_experts_per_tok: int = 10
    norm_topk_prob: bool = True
    hc_count: int = 4
    hc_lowrank: int = 320
    ple_layer_ids: list = None
    ple_embed_dim: int = 2560
    ple_conv_kernel_size: int = 4
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ngram_vocab_size_base: int = 20000000
    make_ngram_vocab_size_divisible_by: int = 128
    seed: int = 1234
    split_ngram_parts: int = 128
    indexer_n_heads: int = 4
    indexer_kv_heads: int = 1
    indexer_head_dim: int = 128
    indexer_budget: int = 2048
    indexer_compress_ratio: int = 4
    output_gate_type: str = "sigmoid"
    partial_rotary_factor: float = 0.25
    rope_parameters: dict = None
    eos_token_id: int = 248044

    @classmethod
    def from_dict(cls, params):
        text = params.get("text_config")
        if isinstance(text, dict):
            params = {**text, **params}
            # generation_config stops on a list of ids; the PLE n-gram mask
            # needs the language model's scalar eos.
            if isinstance(params.get("eos_token_id"), list) and isinstance(
                text.get("eos_token_id"), int
            ):
                params["eos_token_id"] = text["eos_token_id"]
        return super().from_dict(params)


def _update_conv_state(
    cache: ArraysCache, index: int, conv_input: mx.array, n_keep: int
):
    if cache.lengths is not None:
        ends = mx.clip(cache.lengths, 0, conv_input.shape[1] - n_keep)
        positions = (ends[:, None] + mx.arange(n_keep))[..., None]
        cache[index] = mx.take_along_axis(conv_input, positions, axis=1)
    else:
        cache[index] = mx.contiguous(conv_input[:, -n_keep:, :])


class RMSNorm(nn.Module):
    """Agnes RMSNorm: checkpoint weights are centered at zero (1 + weight)."""

    def __init__(self, dim: int, group_size: int | None = None, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.group_size = group_size
        self.weight = mx.zeros(dim)

    def __call__(self, x: mx.array) -> mx.array:
        dtype = x.dtype
        scale = 1.0 + self.weight.astype(mx.float32)
        if self.group_size is None:
            return mx.fast.rms_norm(x, scale, self.eps).astype(dtype)
        y = x.astype(mx.float32).reshape(*x.shape[:-1], -1, self.group_size)
        y = mx.fast.rms_norm(y, None, self.eps) * scale.reshape(-1, self.group_size)
        return y.reshape(x.shape).astype(dtype)


class RMSNormGated(nn.Module):
    def __init__(self, dim: int, eps: float, activation: str):
        super().__init__()
        self.eps = eps
        self.activation = activation
        self.weight = mx.ones(dim)

    def __call__(self, x: mx.array, gate: mx.array) -> mx.array:
        dtype = x.dtype
        y = mx.fast.rms_norm(x, self.weight, self.eps).astype(mx.float32)
        gate = gate.astype(mx.float32)
        gate = mx.sigmoid(gate) if self.activation == "sigmoid" else nn.silu(gate)
        return (y * gate).astype(dtype)


class GatedResidual(nn.Module):
    """Hyper-connection: low-rank input mixer over hc_count residual streams."""

    def __init__(self, args: ModelArgs, use_combine: bool = True):
        super().__init__()
        self.hc_count = args.hc_count
        self.hidden_size = args.hidden_size
        hc_hidden_size = self.hc_count * self.hidden_size
        self.hc_norm = RMSNorm(
            hc_hidden_size, group_size=self.hidden_size, eps=args.rms_norm_eps
        )
        self.input_mix_weight_down = nn.Linear(
            hc_hidden_size, args.hc_lowrank, bias=False
        )
        self.input_mix_weight_up = nn.Linear(
            args.hc_lowrank, hc_hidden_size, bias=False
        )
        self.block_inject_weight = (
            nn.Linear(hc_hidden_size, self.hc_count, bias=False)
            if use_combine
            else None
        )

    def __call__(self, hyper_input: mx.array):
        normed = self.hc_norm(hyper_input)
        mix = nn.silu(self.input_mix_weight_down(normed) / self.hc_count)
        mix = mx.sigmoid(self.input_mix_weight_up(mix))
        mix = mix.reshape(*mix.shape[:-1], self.hc_count, self.hidden_size)
        streams = normed.reshape(*normed.shape[:-1], self.hc_count, self.hidden_size)
        mixed_input = mx.mean(mix * streams, axis=-2)
        if self.block_inject_weight is None:
            return mixed_input
        injection_weights = 2 * mx.sigmoid(
            self.block_inject_weight(normed) / self.hc_count
        )
        return mixed_input, hyper_input, injection_weights


class ShardedNGramEmbedding(nn.Module):
    """PLE table kept in checkpoint-sized row shards to avoid a 100 GB join."""

    def __init__(self, shard_rows: int, num_shards: int, dims: int, readers=None):
        super().__init__()
        self.shard_rows = shard_rows
        self.num_shards = num_shards
        self.dims = dims
        self._disk = readers is not None
        for index in range(num_shards):
            shard = readers[index] if self._disk else nn.Embedding(shard_rows, dims)
            setattr(self, f"shard_{index}", shard)

    def __call__(self, indices: mx.array) -> mx.array:
        flat = indices.reshape(-1)
        shard = flat // self.shard_rows
        local = flat - shard * self.shard_rows
        # Group positions by shard so each shard reads only its own rows:
        # reading every index per shard and masking afterwards would multiply
        # the disk reads by num_shards.
        order = mx.argsort(shard)
        bounds = mx.searchsorted(shard[order], mx.arange(self.num_shards))
        bounds = mx.concatenate([bounds, mx.full((1,), flat.size, dtype=bounds.dtype)])
        mx.eval(bounds)
        blocks = mx.split(local[order], bounds.tolist()[1:-1])
        gathered = [
            getattr(self, f"shard_{index}")(block) for index, block in enumerate(blocks)
        ]
        # Gather back with the inverse permutation: this mlx has no scatter.
        out = mx.concatenate(gathered)[mx.argsort(order)]
        return out.reshape(*indices.shape, self.dims)


class NGramEmbedding(nn.Module):
    def __init__(self, args: ModelArgs, embedding_dim: int, ple_layer_index: int):
        super().__init__()
        self.ngram_size = args.ngram_size
        self.context_len = args.ngram_size - 1
        self.heads_per_ngram = args.heads_per_ngram
        self.ngram_heads = (args.ngram_size - 1) * args.heads_per_ngram
        self.ple_layer_index = ple_layer_index
        self.eos_token_id = args.eos_token_id
        head_dim_per_ngram = embedding_dim // self.ngram_heads
        first_head = ple_layer_index * self.ngram_heads
        head_vocab_sizes = [
            _find_nth_prime_after(args.ngram_vocab_size_base - 1, head + 1)
            for head in range(first_head, first_head + self.ngram_heads)
        ]
        head_offsets = [0]
        for size in head_vocab_sizes:
            head_offsets.append(head_offsets[-1] + size)
        total_vocab_size = head_offsets[-1]
        divisor = args.make_ngram_vocab_size_divisible_by
        padded_vocab_size = -(-total_vocab_size // divisor) * divisor
        self.ngram_embedding = ShardedNGramEmbedding(
            padded_vocab_size // args.split_ngram_parts,
            args.split_ngram_parts,
            head_dim_per_ngram,
            readers=open_ngram_embeddings(ple_layer_index),
        )
        self.layer_multipliers = mx.array(
            _build_layer_multipliers(
                args.vocab_size, args.ngram_size, ple_layer_index, args.seed
            ),
            dtype=mx.int64,
        )
        self.ngram_heads_vocab_sizes = mx.array(head_vocab_sizes, dtype=mx.int64)
        self.ngram_heads_offsets = mx.array(head_offsets[:-1], dtype=mx.int64)

    def _shift_right_ignore_eos(self, token_ids: mx.array, shift: int) -> mx.array:
        # Position p keeps token p-shift only when no eos lies in [p-shift, p-1];
        # that window check is equivalent to the reference eos-segment restart.
        if shift == 0:
            return token_ids
        batch_size, seq_len = token_ids.shape
        positions = mx.arange(seq_len)
        source = positions - shift
        shifted = mx.take_along_axis(
            token_ids,
            mx.broadcast_to(mx.maximum(source, 0), (batch_size, seq_len)),
            axis=1,
        )
        valid = source[None, :] >= 0
        for k in range(1, shift + 1):
            prev = positions - k
            prev_ids = mx.take_along_axis(
                token_ids,
                mx.broadcast_to(mx.maximum(prev, 0), (batch_size, seq_len)),
                axis=1,
            )
            valid = valid & (prev_ids != self.eos_token_id)
        return mx.where(
            valid,
            shifted,
            mx.full((batch_size, seq_len), self.eos_token_id, dtype=token_ids.dtype),
        )

    def __call__(self, input_ids: mx.array, cache: Any) -> mx.array:
        input_ids = input_ids.astype(mx.int32)
        batch_size, seq_len = input_ids.shape
        if cache is not None and cache[3] is not None:
            previous_context = cache[3]
            full = mx.concatenate([cache[3], input_ids], axis=1)
        else:
            previous_context = mx.full(
                (batch_size, self.context_len), self.eos_token_id, dtype=mx.int32
            )
            full = input_ids
            if seq_len < self.context_len:
                full = mx.pad(
                    input_ids,
                    ((0, 0), (self.context_len - seq_len, 0)),
                    constant_values=self.eos_token_id,
                )
        if cache is not None:
            cache[3] = mx.contiguous(full[:, -self.context_len :])
        token_history = mx.concatenate([previous_context, input_ids], axis=1)
        shifted_tokens = [
            self._shift_right_ignore_eos(token_history, shift)
            for shift in range(self.ngram_size)
        ]
        blocks = []
        for ngram in range(2, self.ngram_size + 1):
            start = (ngram - 2) * self.heads_per_ngram
            end = start + self.heads_per_ngram
            mixed = shifted_tokens[0].astype(mx.int64) * self.layer_multipliers[0]
            for position in range(1, ngram):
                mixed = mx.bitwise_xor(
                    mixed,
                    shifted_tokens[position].astype(mx.int64)
                    * self.layer_multipliers[position],
                )
            sizes = mx.reshape(self.ngram_heads_vocab_sizes[start:end], (1, 1, -1))
            offsets = mx.reshape(self.ngram_heads_offsets[start:end], (1, 1, -1))
            ids = mx.remainder(mx.expand_dims(mixed, -1), sizes)
            blocks.append(ids + offsets)
        ngram_ids = mx.concatenate(blocks, axis=-1)[:, -seq_len:]
        return self.ngram_embedding(ngram_ids).flatten(-2)


class PLELayer(nn.Module):
    """Inject hashed n-gram features into every hyper-connection stream."""

    def __init__(self, args: ModelArgs, layer_idx: int, ple_layer_index: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = args.hidden_size
        self.hc_count = args.hc_count
        hc_hidden_size = self.hidden_size * self.hc_count
        self.ple_embedding = NGramEmbedding(args, args.ple_embed_dim, ple_layer_index)
        conv_kernel_size = args.ple_conv_kernel_size
        conv_dilation = args.ngram_size
        self.short_conv_state_len = (conv_kernel_size - 1) * conv_dilation
        self.key_proj = nn.Linear(args.ple_embed_dim, hc_hidden_size, bias=False)
        self.value_proj = nn.Linear(args.ple_embed_dim, self.hidden_size, bias=False)
        self.norm_key = RMSNorm(
            hc_hidden_size, group_size=self.hidden_size, eps=args.rms_norm_eps
        )
        self.norm_query = RMSNorm(
            hc_hidden_size, group_size=self.hidden_size, eps=args.rms_norm_eps
        )
        self.norm_conv = RMSNorm(
            hc_hidden_size, group_size=self.hidden_size, eps=args.rms_norm_eps
        )
        self.conv1d = nn.Conv1d(
            hc_hidden_size,
            hc_hidden_size,
            kernel_size=conv_kernel_size,
            groups=hc_hidden_size,
            dilation=conv_dilation,
            bias=False,
        )

    def _short_conv(self, hidden_states: mx.array, cache: Any) -> mx.array:
        batch_size = hidden_states.shape[0]
        if cache is not None and cache[2] is not None:
            conv_state = cache[2]
        else:
            conv_state = mx.zeros(
                (batch_size, self.short_conv_state_len, hidden_states.shape[-1]),
                dtype=hidden_states.dtype,
            )
        conv_input = mx.concatenate([conv_state, hidden_states], axis=1)
        if cache is not None:
            _update_conv_state(cache, 2, conv_input, self.short_conv_state_len)
        return nn.silu(self.conv1d(conv_input))

    def __call__(
        self,
        hidden_states: mx.array,
        input_ids: mx.array,
        cache: Any,
        conv_mask: mx.array | None = None,
    ) -> mx.array:
        embeddings = self.ple_embedding(input_ids, cache)
        key_normed = self.norm_key(self.key_proj(embeddings)).reshape(
            *embeddings.shape[:-1], self.hc_count, self.hidden_size
        )
        value = self.value_proj(embeddings)
        query_normed = self.norm_query(hidden_states).reshape(
            *hidden_states.shape[:-1], self.hc_count, self.hidden_size
        )
        gate = (key_normed * query_normed).sum(axis=-1, keepdims=True) / math.sqrt(
            self.hidden_size
        )
        gate = mx.maximum(mx.abs(gate), 1e-6).sqrt() * mx.sign(gate)
        gated_value = mx.sigmoid(gate) * mx.expand_dims(value, -2)
        gated_value_normed = self.norm_conv(
            gated_value.reshape(*gated_value.shape[:-2], -1)
        )
        gated_value = gated_value.reshape(*gated_value.shape[:-2], -1)
        if conv_mask is not None and conv_mask.ndim == 2:
            gated_value = mx.where(conv_mask[..., None], gated_value, 0)
            gated_value_normed = mx.where(conv_mask[..., None], gated_value_normed, 0)
        return gated_value + self._short_conv(gated_value_normed, cache)


class GatedDeltaNet(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.hidden_size = args.hidden_size
        self.num_v_heads = args.linear_num_value_heads
        self.num_k_heads = args.linear_num_key_heads
        self.head_k_dim = args.linear_key_head_dim
        self.head_v_dim = args.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        self.conv_kernel_size = args.linear_conv_kernel_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=0,
        )
        self.in_proj_qkv = nn.Linear(self.hidden_size, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.dt_bias = mx.ones(self.num_v_heads)
        self.A_log = mx.log(
            mx.random.uniform(low=0, high=16, shape=(self.num_v_heads,))
        )
        self.norm = RMSNormGated(
            self.head_v_dim,
            eps=args.rms_norm_eps,
            activation=args.output_gate_type or args.hidden_act,
        )
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)

    def __call__(
        self,
        inputs: mx.array,
        mask: mx.array | None = None,
        cache: Any = None,
    ):
        batch_size, seq_len, _ = inputs.shape
        # A causal mask (3-D/4-D) is handled by the scan and the kernels; only
        # a 2-D padding mask zeroes conv inputs, as in the HF reference.
        if mask is not None and mask.ndim == 2:
            inputs = mx.where(mask[..., None], inputs, 0)
        qkv = self.in_proj_qkv(inputs)
        z = self.in_proj_z(inputs).reshape(
            batch_size, seq_len, self.num_v_heads, self.head_v_dim
        )
        b = self.in_proj_b(inputs)
        a = self.in_proj_a(inputs)
        if cache is not None and cache[0] is not None:
            conv_state = cache[0]
        else:
            conv_state = mx.zeros(
                (batch_size, self.conv_kernel_size - 1, self.conv_dim),
                dtype=inputs.dtype,
            )
        conv_input = mx.concatenate([conv_state, qkv], axis=1)
        if cache is not None:
            _update_conv_state(cache, 0, conv_input, self.conv_kernel_size - 1)
        conv_out = nn.silu(self.conv1d(conv_input))
        q, k, v = [
            t.reshape(batch_size, seq_len, h, d)
            for t, h, d in zip(
                mx.split(conv_out, [self.key_dim, 2 * self.key_dim], -1),
                [self.num_k_heads, self.num_k_heads, self.num_v_heads],
                [self.head_k_dim, self.head_k_dim, self.head_v_dim],
            )
        ]
        state = cache[1] if cache else None
        q, k = normalize_qk(q, k, inv_scale=self.head_k_dim**-0.5, eps=1e-6)
        out, state = gated_delta_update(
            q,
            k,
            v,
            a,
            b,
            self.A_log,
            self.dt_bias,
            state,
            # The delta-rule kernel takes no mask in this mlx-lm version;
            # causality lives in the scan, padding zeroed above.
            None,
            use_kernel=not self.training,
        )
        if cache is not None:
            cache[1] = state
            cache.advance(seq_len)
        out = self.norm(out, z)
        return self.out_proj(out.reshape(batch_size, seq_len, -1))


class QSAIndexer(nn.Module):
    """Select QSA token indices from compressed key blocks."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.n_heads = args.indexer_n_heads
        self.kv_heads = args.indexer_kv_heads
        self.head_dim = args.indexer_head_dim
        self.token_budget = args.indexer_budget
        self.compress_ratio = args.indexer_compress_ratio
        self.block_topk = self.token_budget // self.compress_ratio
        self.index_qk_proj = nn.Linear(
            args.hidden_size,
            (self.n_heads + self.kv_heads) * self.head_dim,
            bias=False,
        )
        self.q_layernorm = RMSNorm(self.head_dim, eps=args.rms_norm_eps)
        self.k_layernorm = RMSNorm(self.head_dim, eps=args.rms_norm_eps)
        self.rope = initialize_rope(
            dims=int(args.head_dim * args.partial_rotary_factor),
            base=args.rope_parameters["rope_theta"],
            traditional=False,
            scaling_config=args.rope_parameters,
            max_position_embeddings=args.max_position_embeddings,
        )

    def __call__(self, x: mx.array, cache: Any):
        batch_size, seq_len, _ = x.shape
        qk = self.index_qk_proj(x)
        q, raw_keys = mx.split(qk, [self.n_heads * self.head_dim], axis=-1)
        q = self.q_layernorm(
            q.reshape(batch_size, seq_len, self.n_heads, self.head_dim)
        ).transpose(0, 2, 1, 3)
        raw_keys = raw_keys.reshape(
            batch_size, seq_len, self.kv_heads, self.head_dim
        ).squeeze(2)
        past_len = cache[1].offset if cache is not None else 0
        if cache is not None:
            keys = mx.expand_dims(raw_keys, 1)
            cache[1].update_and_fetch(keys, mx.zeros_like(keys))
            full_keys = cache[1].keys[..., : cache[1].offset, :].squeeze(1)
        else:
            full_keys = raw_keys
        key_len = full_keys.shape[1]
        n_blocks = key_len // self.compress_ratio
        if n_blocks <= self.block_topk:
            return None
        q = self.rope(q, offset=past_len)
        pooled = full_keys[:, : n_blocks * self.compress_ratio].reshape(
            batch_size, n_blocks, self.compress_ratio, self.head_dim
        )
        pooled = mx.mean(pooled.astype(mx.float32), axis=-2).astype(full_keys.dtype)
        pooled = self.k_layernorm(pooled)
        block_offsets = mx.tile(
            mx.arange(0, n_blocks * self.compress_ratio, self.compress_ratio),
            batch_size,
        )
        pooled = self.rope(
            pooled.reshape(batch_size * n_blocks, 1, 1, self.head_dim),
            offset=block_offsets,
        ).reshape(batch_size, n_blocks, self.head_dim)
        scores = mx.sum(
            mx.maximum(
                q.astype(mx.float32)
                @ mx.expand_dims(pooled.astype(mx.float32), 1).transpose(0, 1, 3, 2),
                0,
            ),
            axis=1,
        ) / math.sqrt(self.head_dim)
        return self._selection_mask(scores, past_len, key_len)

    def _selection_mask(
        self, scores: mx.array, past_len: int, key_len: int
    ) -> mx.array:
        batch_size, seq_len, n_blocks = scores.shape
        query_ends = past_len + mx.arange(seq_len) + 1
        complete_counts = query_ends // self.compress_ratio
        valid = mx.arange(n_blocks)[None, None, :] < complete_counts[:, None]
        scores = mx.where(valid, scores, -mx.inf)
        selected = mx.argpartition(scores, kth=-self.block_topk, axis=-1)[
            ..., -self.block_topk :
        ]
        block_hits = mx.put_along_axis(
            mx.zeros((batch_size, seq_len, n_blocks), dtype=mx.bool_),
            selected,
            mx.array(True),
            axis=-1,
        )
        selected_tokens = mx.repeat(block_hits, self.compress_ratio, axis=-1)
        complete_key_len = n_blocks * self.compress_ratio
        if complete_key_len < key_len:
            selected_tokens = mx.concatenate(
                [
                    selected_tokens,
                    mx.zeros(
                        (batch_size, seq_len, key_len - complete_key_len),
                        dtype=mx.bool_,
                    ),
                ],
                axis=-1,
            )
        token_indices = mx.arange(key_len)
        tail_starts = complete_counts * self.compress_ratio
        tail = (token_indices[None, :] >= tail_starts[:, None]) & (
            token_indices[None, :] < query_ends[:, None]
        )
        causal = token_indices[None, :] < query_ends[:, None]
        use_sparse = complete_counts > self.block_topk
        selected_tokens = mx.where(use_sparse[:, None], selected_tokens | tail, causal)
        return selected_tokens[:, None]


class Attention(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.num_heads = args.num_attention_heads
        self.num_key_value_heads = args.num_key_value_heads
        self.head_dim = args.head_dim
        self.scale = self.head_dim**-0.5
        self.q_proj = nn.Linear(
            args.hidden_size,
            self.num_heads * self.head_dim * 2,
            bias=args.attention_bias,
        )
        self.k_proj = nn.Linear(
            args.hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=args.attention_bias,
        )
        self.v_proj = nn.Linear(
            args.hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=args.attention_bias,
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, args.hidden_size, bias=args.attention_bias
        )
        self.q_norm = RMSNorm(self.head_dim, eps=args.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=args.rms_norm_eps)
        self.indexer = QSAIndexer(args)
        self.rope = initialize_rope(
            dims=int(self.head_dim * args.partial_rotary_factor),
            base=args.rope_parameters["rope_theta"],
            traditional=False,
            scaling_config=args.rope_parameters,
            max_position_embeddings=args.max_position_embeddings,
        )

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | None = None,
        cache: Any = None,
    ):
        batch_size, seq_len, _ = x.shape
        qsa_mask = self.indexer(x, cache)
        if qsa_mask is not None:
            mask = qsa_mask
        queries, gate = mx.split(
            self.q_proj(x).reshape(batch_size, seq_len, self.num_heads, -1), 2, axis=-1
        )
        gate = gate.reshape(batch_size, seq_len, -1)
        keys = self.k_proj(x)
        values = self.v_proj(x)
        queries = self.q_norm(queries).transpose(0, 2, 1, 3)
        keys = self.k_norm(
            keys.reshape(batch_size, seq_len, self.num_key_value_heads, -1)
        ).transpose(0, 2, 1, 3)
        values = values.reshape(
            batch_size, seq_len, self.num_key_value_heads, -1
        ).transpose(0, 2, 1, 3)
        if cache is not None:
            queries = self.rope(queries, offset=cache[0].offset)
            keys = self.rope(keys, offset=cache[0].offset)
            keys, values = cache[0].update_and_fetch(keys, values)
        else:
            queries = self.rope(queries)
            keys = self.rope(keys)
        output = scaled_dot_product_attention(
            queries, keys, values, cache=cache, scale=self.scale, mask=mask
        )
        output = output.transpose(0, 2, 1, 3).reshape(batch_size, seq_len, -1)
        return self.o_proj(output * mx.sigmoid(gate))


class MLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))


class SparseMoeBlock(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.top_k = args.num_experts_per_tok
        self.norm_topk_prob = args.norm_topk_prob
        self.gate = nn.Linear(args.hidden_size, args.num_experts, bias=False)
        self.switch_mlp = SwitchGLU(
            args.hidden_size, args.moe_intermediate_size, args.num_experts
        )
        self.shared_expert = MLP(args.hidden_size, args.shared_expert_intermediate_size)
        self.shared_expert_gate = nn.Linear(args.hidden_size, 1, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        gates = mx.softmax(self.gate(x), axis=-1, precise=True)
        k = self.top_k
        inds = mx.stop_gradient(mx.argpartition(gates, kth=-k, axis=-1)[..., -k:])
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if self.norm_topk_prob:
            scores = scores / scores.sum(axis=-1, keepdims=True)
        y = self.switch_mlp(x, inds)
        y = (y * scores[..., None]).sum(axis=-2)
        shared_y = self.shared_expert(x)
        return y + mx.sigmoid(self.shared_expert_gate(x)) * shared_y


class DecoderLayer(nn.Module):
    def __init__(self, args: ModelArgs, layer_idx: int):
        super().__init__()
        self.layer_type = args.layer_types[layer_idx]
        self.is_global = self.layer_type == "agnes_global_attention"
        self.hidden_size = args.hidden_size
        self.hc_count = args.hc_count
        if self.is_global:
            self.self_attn = Attention(args)
        else:
            self.linear_attn = GatedDeltaNet(args)
        self.mlp = SparseMoeBlock(args)
        ple_layer_index = (
            args.ple_layer_ids.index(layer_idx + 1)
            if args.ple_layer_ids and layer_idx + 1 in args.ple_layer_ids
            else None
        )
        self.ple = (
            PLELayer(args, layer_idx, ple_layer_index)
            if ple_layer_index is not None
            else None
        )
        self.attn_hyper_connection = GatedResidual(args)
        self.mlp_hyper_connection = GatedResidual(args)

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | None = None,
        cache: Any = None,
        input_ids: mx.array | None = None,
    ):
        # The oQ calibration collector feeds raw embeddings per block; layers
        # consume hc-stacked streams.
        if x.shape[-1] == self.hidden_size:
            x = mx.tile(x, (1, 1, self.hc_count))
        if self.ple is not None:
            x = x + self.ple(x, input_ids, cache, conv_mask=mask)
        mixed, hyper_input, injection = self.attn_hyper_connection(x)
        if self.is_global:
            h = self.self_attn(mixed, mask, cache)
        else:
            h = self.linear_attn(mixed, mask, cache)
        x = hyper_input + (
            mx.expand_dims(h, -2) * mx.expand_dims(injection, -1)
        ).flatten(-2)
        mixed, hyper_input, injection = self.mlp_hyper_connection(x)
        h = self.mlp(mixed)
        x = hyper_input + (
            mx.expand_dims(h, -2) * mx.expand_dims(injection, -1)
        ).flatten(-2)
        return x


class Backbone(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.vocab_size = args.vocab_size
        self.hc_count = args.hc_count
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [DecoderLayer(args, idx) for idx in range(args.num_hidden_layers)]
        self.hyper_connection_mixer = GatedResidual(args, use_combine=False)
        self.fa_idx = next(
            (i for i, layer in enumerate(self.layers) if layer.is_global), None
        )
        self.ssm_idx = next(
            (i for i, layer in enumerate(self.layers) if not layer.is_global), None
        )

    def __call__(
        self,
        inputs: mx.array,
        cache: Any = None,
        input_ids: mx.array | None = None,
    ):
        hidden_states = mx.tile(self.embed_tokens(inputs), (1, 1, self.hc_count))
        if cache is None:
            cache = [None] * len(self.layers)
        fa_mask = None
        ssm_mask = None
        if self.fa_idx is not None:
            fa_mask = create_attention_mask(hidden_states, cache[self.fa_idx])
        if self.ssm_idx is not None:
            ssm_mask = create_ssm_mask(hidden_states, cache[self.ssm_idx])
        for layer, c in zip(self.layers, cache):
            if layer.is_global:
                hidden_states = layer(hidden_states, mask=fa_mask, cache=c)
            else:
                hidden_states = layer(
                    hidden_states, mask=ssm_mask, cache=c, input_ids=input_ids
                )
        return self.hyper_connection_mixer(hidden_states)


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = Backbone(args)
        self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    def __call__(self, inputs: mx.array, cache: Any = None):
        out = self.model(inputs, cache, input_ids=inputs)
        return self.lm_head(out)

    @property
    def layers(self):
        return self.model.layers

    def make_cache(self):
        return [
            (
                CacheList(KVCache(), KVCache())
                if layer.is_global
                else ArraysCache(size=4 if layer.ple is not None else 2)
            )
            for layer in self.layers
        ]

    def sanitize(self, weights):
        weights = {k: v for k, v in weights.items() if not k.startswith("mtp.")}
        if ngram_ssd_active():
            weights = {k: v for k, v in weights.items() if not is_ple_shard_key(k)}
        out = {}
        for k, v in weights.items():
            if k.startswith("model.language_model."):
                k = "model." + k[len("model.language_model.") :]
            out[k] = v
        for k, v in out.items():
            if k.endswith("conv1d.weight") and v.shape[-1] != 1:
                out[k] = v.moveaxis(2, 1)
        for layer in range(self.args.num_hidden_layers):
            prefix = f"model.layers.{layer}.mlp"
            gate_up = out.pop(f"{prefix}.experts.gate_up_proj", None)
            if gate_up is None:
                continue
            gate, up = mx.split(gate_up, 2, axis=-2)
            out[f"{prefix}.switch_mlp.gate_proj.weight"] = gate
            out[f"{prefix}.switch_mlp.up_proj.weight"] = up
            out[f"{prefix}.switch_mlp.down_proj.weight"] = out.pop(
                f"{prefix}.experts.down_proj"
            )
        return out
