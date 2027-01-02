# SPDX-License-Identifier: MIT
"""Token-normalized Engram lookup with request-local lookback."""

import math
from functools import cache

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from omlx.steering import rows as steering_rows

from .gemv import mxfp8_gemv_each
from .quantization import QuantizedProjection, quantize_activation
from .storage import DECODE_ROWS, dedupe_tuple_ids


def build_compressed_token_map(tokenizer) -> tuple[list[int], int]:
    """Map every token id onto a smaller id space where tokens that normalize alike collapse together.

    N-grams are hashed over these compressed ids, so " The", "the" and "THE" all hash the same way.
    Returns the lookup plus the size of the compressed vocab -- and that size matters beyond bounds
    checking, because every hash multiplier is derived from it.
    """
    from tokenizers import Regex, normalizers

    # a private-use char, so a token that is exactly one space survives Strip() instead of
    # collapsing to the empty string and merging with unrelated tokens
    sentinel = "\ue000"
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )

    # the raw Rust tokenizer, matching what training decodes with (no clean_up_tokenization_spaces)
    backend = tokenizer.backend_tokenizer
    key_to_new: dict[str, int] = {}
    lookup = [0] * len(tokenizer)
    for token_id in range(len(tokenizer)):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            # a partial UTF-8 byte token: nothing to normalize, so key it by its raw form
            key = backend.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text

        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id

    return lookup, len(key_to_new)


def _prime(n):
    return n >= 2 and all(n % d for d in range(2, math.isqrt(n) + 1))


class NgramHash:
    """CPU int64 hashing matches the official NumPy RNG, not Qwen's SplitMix64.

    Only the last n-1 compressed token ids live in the request cache. Image
    positions stop lookback; they are not removed from the token timeline.
    """

    def __init__(self, config, token_map):
        self.config = config
        self.token_map = np.asarray(token_map, dtype=np.int64)
        vocab = int(self.token_map.max()) + 1
        if vocab != config.engram_compressed_vocab_size:
            raise ValueError(f"Engram compressed vocabulary mismatch: {vocab}")
        self.pad_id = int(self.token_map[config.engram_pad_id])
        primes, multipliers, seen = [], [], set()
        for layer_id in config.engram_layer_ids:
            groups = []
            for _ in range(config.engram_max_ngram_size - 1):
                current, group = config.engram_vocab_size - 1, []
                for _ in range(config.engram_n_heads):
                    current += 1
                    while not _prime(current) or current in seen:
                        current += 1
                    seen.add(current)
                    group.append(current)
                groups.append(group)
            primes.append(groups)
            rng = np.random.default_rng(10007 * layer_id)
            bound = max(1, (np.iinfo(np.int64).max // vocab) // 2)
            multipliers.append(
                rng.integers(0, bound, config.engram_max_ngram_size, dtype=np.int64) * 2
                + 1
            )
        self.primes = np.array(primes, dtype=np.int64)
        self.multipliers = np.array(multipliers, dtype=np.int64)
        flat = self.primes.reshape(len(primes), -1)
        self.offsets = np.cumsum(
            np.concatenate(
                [np.zeros((len(primes), 1), dtype=np.int64), flat[:, :-1]], -1
            ),
            -1,
        )
        if list(flat.sum(-1)) != list(config.engram_num_embeddings):
            raise ValueError("Engram table rows do not match the official prime layout")

    def __call__(self, ids, history=None, image_mask=None):
        ids = np.asarray(ids, dtype=np.int64)
        if ids.min() < 0 or ids.max() >= len(self.token_map):
            raise ValueError("Token id outside Engram tokenizer vocabulary")
        tokens = self.token_map[ids]
        if image_mask is not None:
            tokens = np.where(np.asarray(image_mask), -1, tokens)
        depth = self.config.engram_max_ngram_size - 1
        if history is None:
            history = np.full((len(ids), depth), -1, dtype=np.int64)
        joined = np.concatenate([np.asarray(history), tokens], axis=1)
        positions = np.arange(tokens.shape[1]) + depth
        blocked = np.zeros_like(tokens, dtype=bool)
        lookback = []
        for shift in range(depth + 1):
            source = joined[:, positions - shift]
            blocked |= source == -1
            lookback.append(np.where(blocked, self.pad_id, source))
        product = np.stack(lookback, -1)[:, :, None, :] * self.multipliers
        rolling, hashes = product[..., 0], []
        for shift in range(1, depth + 1):
            rolling = np.bitwise_xor(rolling, product[..., shift])
            hashes.append(rolling[..., None] % self.primes[:, shift - 1])
        return np.concatenate(hashes, -1) + self.offsets, joined[:, -depth:]


# Inputs of up to this many rows (batched decode, MTP verify) are projected row by row.
def _project_each(p, flat):
    """p applied to each row of flat ([count, k]) on its own, with one weight read for all
    rows (mxfp8_gemv_each), or None if p is not an MXFP8 projection."""
    if not (isinstance(p, QuantizedProjection) and p.mode == "mxfp8" and p.group_size == 32):
        return None
    x = quantize_activation(flat) if p.quantize_input else flat
    parts = [mxfp8_gemv_each(x[i : i + 8], p.weight, p.scales) for i in range(0, x.shape[0], 8)]
    if any(part is None for part in parts):
        return None
    return parts[0] if len(parts) == 1 else mx.concatenate(parts, 0)


_GATE_SOURCE = r"""
    const uint row = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint simd = simdgroup_index_in_threadgroup;
    const uint stream = row % S;
    const device T* x = h + size_t(row) * D;
    const device T* joined = kv + size_t(rows[row / S]) * ((S + 1) * D);
    const device T* key = joined + stream * D;
    const device T* value = joined + S * D;
    const device float* w = weight + stream * D;
    threadgroup float3 sums[8];
    float3 total = 0.0f;
    for (uint d = tid; d < D; d += 256) {
        const float a = float(x[d]), b = float(key[d]);
        total += float3(a * a, b * b, a * w[d] * b);
    }
    total = simd_sum(total);
    if (simd_is_first()) sums[simd] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    total = 0.0f;
    for (uint i = 0; i < 8; ++i) total += sums[i];
    const float norms = rsqrt(total.x / float(D) + eps[0]) * rsqrt(total.y / float(D) + eps[0]);
    const float dot = total.z * norms * rsqrt(float(D));
    const float z = dot == 0.0f ? 0.001f : sign(dot) * sqrt(max(abs(dot), 1e-6f));
    const float gate = 1.0f / (1.0f + exp(-z));
    for (uint d = tid; d < D; d += 256) y[size_t(row) * D + d] = T(float(x[d]) + gate * float(value[d]));
"""


@cache
def _gate_kernel():
    return mx.fast.metal_kernel(
        name="deepseek_v41_engram_gate",
        input_names=["h", "kv", "rows", "weight", "eps"],
        output_names=["y"],
        source=_GATE_SOURCE,
    )


def _gated_sum(h, kv, inverse, weight, eps):
    streams, width = h.shape[-2:]
    count = h.shape[0] * h.shape[1]
    rows = mx.arange(count) if inverse is None else mx.array(inverse.reshape(-1))
    return _gate_kernel()(
        inputs=[h, kv, rows.astype(mx.uint32), weight, mx.array([eps], mx.float32)],
        template=[("T", h.dtype), ("D", width), ("S", streams)],
        grid=(count * streams * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[h.shape],
        output_dtypes=[h.dtype],
    )[0]


class Engram(nn.Module):
    def __init__(self, config, table_index):
        super().__init__()
        self.embed = nn.Embedding(
            config.engram_num_embeddings[table_index], config.engram_head_dim
        )
        self.wkv = nn.Linear(
            (config.engram_max_ngram_size - 1)
            * config.engram_n_heads
            * config.engram_head_dim,
            config.dim * (config.hc_mult + 1),
            bias=False,
        )
        self.q_weight = mx.ones((config.hc_mult, config.dim))
        self.k_weight = mx.ones((config.hc_mult, config.dim))
        self._config = config
        self._layer = config.engram_layer_ids[table_index]

    def __call__(self, h, ids, image_mask=None, verify=False):
        c = self._config
        ids_np = np.asarray(ids, dtype=np.int64)
        ids_host, inverse = dedupe_tuple_ids(ids_np, verify)
        rows = self.embed(mx.array(ids_host)).flatten(-2)
        count = math.prod(ids_np.shape[:-1]) if ids_np.ndim >= 2 else 1
        requests = ids_np.shape[0] if ids_np.ndim >= 2 else 1
        if 1 < count <= 8 or ((requests > 1 or verify) and count <= DECODE_ROWS):
            # Decode-sized inputs (one token for each of B requests, or an MTP verify block
            # of one request): project each row on its own, exactly as a single-token
            # decode does. A multi-row quantized_matmul runs a different MLX kernel whose
            # fp32 sums round differently (the reference leaves GEMM order free, but a
            # token's output would then depend on its batch or on speculation).
            kv = _project_each(self.wkv, rows.reshape(count, -1))
            if kv is None:
                flat = rows.reshape(count, 1, -1)
                kv = mx.concatenate([self.wkv(flat[r : r + 1]) for r in range(count)])
            kv = kv.reshape(*rows.shape[:2], -1)
        else:
            kv = self.wkv(rows)
        unique = kv
        if inverse is not None:
            kv = kv[mx.array(inverse, dtype=mx.int32)]
        key, value = mx.split(kv, [c.dim * c.hc_mult], axis=-1)
        steered = steering_rows.project(value, self._layer, "engram")
        if steered is not value:
            # _gated_sum reads the joined rows, here one for each token.
            value, unique, inverse = steered, mx.concatenate([key, steered], -1), None
        key = key.astype(mx.float32).reshape(*h.shape)
        x = h.astype(mx.float32)
        inv = mx.rsqrt(mx.mean(x * x, -1) + c.norm_eps) * mx.rsqrt(
            mx.mean(key * key, -1) + c.norm_eps
        )
        # Reference: weight = q_weight.float() * k_weight.float(); dot = (h * weight * key).sum(-1)
        weight = self.q_weight.astype(mx.float32) * self.k_weight.astype(mx.float32)
        if (
            image_mask is None
            and h.dtype == unique.dtype == mx.bfloat16
            and mx.default_device() == mx.gpu
        ):
            return _gated_sum(h, unique, inverse, weight, c.norm_eps)
        dot = mx.sum(x * weight * key, -1) * inv * c.dim**-0.5
        gate = mx.sigmoid(mx.sign(dot) * mx.sqrt(mx.maximum(mx.abs(dot), 1e-6)))
        # copysign(+sqrt, 0) is positive in the official reference.
        gate = mx.where(dot == 0, mx.sigmoid(mx.array(0.001)), gate)
        if image_mask is not None:
            gate = mx.where(image_mask[..., None], 0, gate)
        return (x + gate[..., None] * value.astype(mx.float32)[..., None, :]).astype(
            h.dtype
        )
