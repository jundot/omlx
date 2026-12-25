# SPDX-License-Identifier: MIT
"""Token-normalized Engram lookup with request-local lookback."""

from functools import cache
import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .gemv import mxfp8_gemv_each
from .quantization import QuantizedProjection, quantize_activation
from .storage import DECODE_ROWS, dedupe_tuple_ids


# Fused Engram normalized-dot gate + residual add: replaces ~20 separate MLX dispatches
# and multi-MB FP32 intermediate buffers with one Metal kernel per Engram layer, strictly
# batch-invariant across B=1..16 (one 256-thread TG per (token, hc_stream)).
_ENGRAM_GATE_ADD_SRC = r"""
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tok = threadgroup_position_in_grid.y;
    const uint stream = threadgroup_position_in_grid.z;
    const size_t h_base = (size_t(tok) * uint(HC) + stream) * uint(DIM);
    const size_t k_base = (size_t(tok) * uint(HC + 1) + stream) * uint(DIM);
    const size_t v_base = (size_t(tok) * uint(HC + 1) + uint(HC)) * uint(DIM);
    const size_t w_base = size_t(stream) * uint(DIM);

    float sx = 0.0f, sk = 0.0f, sd = 0.0f;
    for (uint d = tid; d < uint(DIM); d += 256u) {
        const float xv = float(h[h_base + d]);
        const float kv_i = float(kv[k_base + d]);
        const float wt = float(qw[w_base + d]) * float(kw[w_base + d]);
        sx += xv * xv;
        sk += kv_i * kv_i;
        sd += xv * wt * kv_i;
    }
    sx = simd_sum(sx);
    sk = simd_sum(sk);
    sd = simd_sum(sd);
    threadgroup float red[3][8];
    if (lane == 0u) {
        red[0][sg] = sx;
        red[1][sg] = sk;
        red[2][sg] = sd;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tx = 0.0f, tk = 0.0f, td = 0.0f;
        for (uint s = 0u; s < 8u; ++s) {
            tx += red[0][s];
            tk += red[1][s];
            td += red[2][s];
        }
        const float inv = (1.0f / metal::precise::sqrt(tx / float(DIM) + eps[0]))
                        * (1.0f / metal::precise::sqrt(tk / float(DIM) + eps[0]));
        const float dot = td * inv * (1.0f / metal::precise::sqrt(float(DIM)));
        float arg;
        if (dot == 0.0f) {
            arg = 0.001f;
        } else {
            const float mag = metal::precise::sqrt(max(abs(dot), 1e-6f));
            arg = (dot > 0.0f) ? mag : -mag;
        }
        red[0][0] = 1.0f / (1.0f + metal::precise::exp(-arg));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gate = red[0][0];
    for (uint d = tid; d < uint(DIM); d += 256u) {
        out[h_base + d] = T(float(h[h_base + d]) + gate * float(kv[v_base + d]));
    }
"""


@cache
def _engram_gate_add_kernel():
    return mx.fast.metal_kernel(
        name="v41_engram_gate_add",
        input_names=["h", "kv", "qw", "kw", "eps"],
        output_names=["out"],
        source=_ENGRAM_GATE_ADD_SRC,
    )


@cache
def _eps_arr(eps: float):
    a = mx.array([float(eps)], dtype=mx.float32)
    mx.eval(a)
    return a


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

    def __call__(self, ids, history=None, image_mask=None, parent_idx=None):
        ids = np.asarray(ids, dtype=np.int64)
        if ids.min() < 0 or ids.max() >= len(self.token_map):
            raise ValueError("Token id outside Engram tokenizer vocabulary")
        tokens = self.token_map[ids]
        if image_mask is not None:
            tokens = np.where(np.asarray(image_mask), -1, tokens)
        depth = self.config.engram_max_ngram_size - 1
        if history is None:
            history = np.full((len(ids), depth), -1, dtype=np.int64)
        hist_arr = np.asarray(history, dtype=np.int64)
        if parent_idx is not None:
            from .speculative_tree import build_tree_engram_lookback

            lookback_arr = build_tree_engram_lookback(
                tokens, parent_idx, hist_arr, depth, self.pad_id
            )
            product = lookback_arr[:, :, None, :] * self.multipliers
            rolling, hashes = product[..., 0], []
            for shift in range(1, depth + 1):
                rolling = np.bitwise_xor(rolling, product[..., shift])
                hashes.append(rolling[..., None] % self.primes[:, shift - 1])
            return np.concatenate(hashes, -1) + self.offsets, hist_arr
        joined = np.concatenate([hist_arr, tokens], axis=1)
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
    parts = [mxfp8_gemv_each(x[i : i + 16], p.weight, p.scales) for i in range(0, x.shape[0], 16)]
    if any(part is None for part in parts):
        return None
    return parts[0] if len(parts) == 1 else mx.concatenate(parts, 0)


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
        if inverse is not None:
            kv = kv[mx.array(inverse, dtype=mx.int32)]
        if (
            image_mask is None
            and mx.default_device() == mx.gpu
            and h.ndim == 4
            and h.size > 0
            and h.dtype in (mx.bfloat16, mx.float16, mx.float32)
            and kv.dtype in (mx.bfloat16, mx.float16, mx.float32)
            and self.q_weight.dtype in (mx.bfloat16, mx.float16, mx.float32)
            and self.k_weight.dtype == self.q_weight.dtype
        ):
            n_tok = int(h.shape[0]) * int(h.shape[1])
            return _engram_gate_add_kernel()(
                inputs=[h, kv, self.q_weight, self.k_weight, _eps_arr(c.norm_eps)],
                template=[("T", h.dtype), ("HC", c.hc_mult), ("DIM", c.dim)],
                grid=(256, n_tok, c.hc_mult),
                threadgroup=(256, 1, 1),
                output_shapes=[h.shape],
                output_dtypes=[h.dtype],
            )[0]
        key, value = mx.split(kv, [c.dim * c.hc_mult], axis=-1)
        key = key.astype(mx.float32).reshape(*h.shape)
        x = h.astype(mx.float32)
        inv = mx.rsqrt(mx.mean(x * x, -1) + c.norm_eps) * mx.rsqrt(
            mx.mean(key * key, -1) + c.norm_eps
        )
        # Reference: weight = q_weight.float() * k_weight.float(); dot = (h * weight * key).sum(-1)
        weight = self.q_weight.astype(mx.float32) * self.k_weight.astype(mx.float32)
        dot = mx.sum(x * weight * key, -1) * inv * c.dim**-0.5
        gate = mx.sigmoid(mx.sign(dot) * mx.sqrt(mx.maximum(mx.abs(dot), 1e-6)))
        # copysign(+sqrt, 0) is positive in the official reference.
        gate = mx.where(dot == 0, mx.sigmoid(mx.array(0.001)), gate)
        if image_mask is not None:
            gate = mx.where(image_mask[..., None], 0, gate)
        return (x + gate[..., None] * value.astype(mx.float32)[..., None, :]).astype(
            h.dtype
        )
