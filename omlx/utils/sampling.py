# SPDX-License-Identifier: Apache-2.0
"""omlx sampling utilities — mx.compile-free re-implementation of mlx-lm samplers.

mlx-lm decorates ``categorical_sampling`` and the apply_* helpers with
``@partial(mx.compile, inputs=mx.random.state, outputs=mx.random.state)``.
Before mlx 0.32.1 (mlx#3828) that decorator froze the RNG state when called
from a thread other than the one that imported mlx-lm, so identical prompts
produced character-identical output even at temperature > 1.

This module mirrors the mlx-lm implementation without the ``mx.compile``
wrappers and adds the fused top-p/top-k, chunked top-k and MTP acceptance
helpers the server paths use. ``make_sampler`` matches
``mlx_lm.sample_utils.make_sampler`` so it can replace the import in scheduler
without further changes.
"""

from __future__ import annotations

import functools
import math
import secrets
from typing import Callable, List, Optional, Sequence

import mlx.core as mx
import numpy as np


def seed_request_stream(seed: int | None) -> None:
    mx.random.seed(secrets.randbits(64) if seed is None else seed)


def apply_top_p(logprobs: mx.array, top_p: float) -> mx.array:
    """Top-p (nucleus) filtering — keep the smallest set of tokens whose
    cumulative probability mass is at least ``top_p``.

    Matches mlx-lm #1912: the mass is summed in float32 from the top, the most
    likely token always survives, and tokens tied at the cutoff are kept.
    """
    sorted_logprobs = mx.sort(logprobs, axis=-1)
    sorted_probs = mx.exp(sorted_logprobs.astype(mx.float32))
    mass_above = mx.cumsum(sorted_probs, axis=-1, reverse=True, inclusive=False)
    total_mass = mass_above[..., :1] + sorted_probs[..., :1]
    num_dropped = (mass_above >= top_p * total_mass).sum(axis=-1, keepdims=True)
    threshold = mx.take_along_axis(sorted_logprobs, num_dropped, axis=-1)
    return mx.where(logprobs < threshold, -float("inf"), logprobs)


def apply_min_p(
    logprobs: mx.array,
    min_p: float,
    min_tokens_to_keep: int = 1,
) -> mx.array:
    """Min-p filtering — drop tokens with probability below
    ``max(p) * min_p``, while always keeping ``min_tokens_to_keep`` tokens."""
    if not (0 <= min_p <= 1.0):
        raise ValueError(
            f"`min_p` has to be a float in the [0, 1] interval, but is {min_p}"
        )
    if not isinstance(min_tokens_to_keep, int) or (min_tokens_to_keep < 1):
        raise ValueError(
            f"`min_tokens_to_keep` has to be a positive integer, but is {min_tokens_to_keep}"
        )

    top_logprobs = mx.max(logprobs, axis=-1, keepdims=True)
    scaled_min_p = top_logprobs + math.log(min_p)
    tokens_to_remove = logprobs < scaled_min_p

    if min_tokens_to_keep > 1:
        top_indices = mx.argpartition(logprobs, kth=-min_tokens_to_keep, axis=-1)
        top_indices = top_indices[..., -min_tokens_to_keep:]
        tokens_to_remove = mx.put_along_axis(
            tokens_to_remove,
            top_indices,
            mx.array(False),
            axis=-1,
        )

    return mx.where(tokens_to_remove, -float("inf"), logprobs)


# The k largest entries of a row lie in the k chunks with the largest maxima,
# so ranking V / chunk maxima and k * chunk candidates finds them exactly.
# MLX argpartition sorts the whole row, which costs more at vocab scale.
_TOP_K_CHUNK = 128


def _chunked_top_k(values: mx.array, k: int, chunk: int) -> mx.array:
    vocab = values.shape[-1]
    lead = values.shape[:-1]
    blocks = values.reshape(-1, vocab // chunk, chunk)
    best = mx.argpartition(-blocks.max(axis=-1), kth=k - 1, axis=-1)[:, :k]
    cand = mx.take_along_axis(blocks, best[:, :, None], axis=1)
    pick = mx.argpartition(-cand.reshape(-1, k * chunk), kth=k - 1, axis=-1)[:, :k]
    picked = mx.take_along_axis(best, pick // chunk, axis=-1)
    return (picked * chunk + pick % chunk).reshape(*lead, k)


def top_k_indices(values: mx.array, k: int) -> mx.array:
    """Indices of the ``k`` largest entries along the last axis, unordered."""
    vocab = values.shape[-1]
    if k > 64 or vocab % _TOP_K_CHUNK or vocab < 64 * _TOP_K_CHUNK:
        return mx.argpartition(-values, kth=k - 1, axis=-1)[..., :k]
    return _chunked_top_k(values, k, _TOP_K_CHUNK)


def top_k_indices_wide(values: mx.array, k: int) -> mx.array:
    """``top_k_indices`` for ``k`` up to a few hundred, with 64-wide chunks."""
    vocab = values.shape[-1]
    if vocab % 64 or vocab // 64 <= k:
        return mx.argpartition(-values, kth=k - 1, axis=-1)[..., :k]
    return _chunked_top_k(values, k, 64)


def apply_top_k(logprobs: mx.array, top_k: int) -> mx.array:
    """Top-k filtering — keep only the ``top_k`` highest-probability tokens."""
    vocab_size = logprobs.shape[-1]
    if not isinstance(top_k, int) or not (0 < top_k < vocab_size):
        raise ValueError(
            f"`top_k` has to be an integer in the (0, {vocab_size}] interval,"
            f" but is {top_k}."
        )
    keep = top_k_indices(logprobs, top_k)
    out = mx.full(logprobs.shape, -float("inf"), dtype=logprobs.dtype)
    return mx.put_along_axis(
        out, keep, mx.take_along_axis(logprobs, keep, axis=-1), axis=-1
    )


def apply_top_p_top_k(logprobs: mx.array, top_p: float, top_k: int) -> mx.array:
    """``apply_top_k(apply_top_p(logprobs, top_p), top_k)`` without a vocab sort.

    Top-p keeps a prefix of the descending order and top-k keeps the first k
    survivors, so only the k highest tokens can remain. For those, the top-p
    test needs the mass of higher-ranked tokens, which are also among the k.
    ``logprobs`` must be normalized over the vocabulary.
    """
    vocab_size = logprobs.shape[-1]
    if top_k >= vocab_size:
        return apply_top_p(logprobs, top_p)
    idx = top_k_indices(logprobs, top_k)
    vals = mx.take_along_axis(logprobs, idx, axis=-1).astype(mx.float32)
    order = mx.argsort(-vals, axis=-1)
    vals = mx.take_along_axis(vals, order, axis=-1)
    idx = mx.take_along_axis(idx, order, axis=-1)
    probs = mx.exp(vals)
    mass_above = mx.cumsum(probs, axis=-1) - probs
    vals = mx.where(mass_above < top_p, vals, -float("inf"))
    out = mx.full(logprobs.shape, -float("inf"), dtype=logprobs.dtype)
    return mx.put_along_axis(out, idx, vals.astype(logprobs.dtype), axis=-1)


def apply_xtc(
    logits: mx.array,
    xtc_probability: float,
    xtc_threshold: float,
    xtc_special_tokens: List[int],
) -> mx.array:
    """XTC sampling — with ``xtc_probability``, mask out all but the lowest
    above-threshold token to encourage diversity."""
    if not (0 <= xtc_threshold <= 0.5):
        raise ValueError(
            f"`threshold` has to be a float in the [0, 0.5] interval, but is {xtc_threshold}"
        )
    if not (0 <= xtc_probability <= 1.0):
        raise ValueError(
            f"`probability` has to be a float in the [0, 1] interval, but is {xtc_probability}"
        )

    probs = mx.softmax(logits, -1)
    mask = probs > mx.where(probs > xtc_threshold, probs, mx.inf).min(
        axis=-1, keepdims=True
    )
    if xtc_special_tokens:
        mask[..., xtc_special_tokens] = False

    return mx.where(
        mx.random.uniform(0, 1) > xtc_probability,
        logits,
        mx.where(mask, -mx.inf, logits),
    )


def make_no_repeat_ngram_processor(
    ngram_size: int, window: int = 0
) -> Callable[[mx.array, mx.array], mx.array]:
    """Ban tokens that would repeat an n-gram already in ``tokens``.

    A nonzero ``window`` searches only the last ``window`` tokens.
    Lazy ops only, so the decode step does not wait on the host.
    """

    def no_repeat_ngram_processor(tokens: mx.array, logits: mx.array) -> mx.array:
        start = max(0, len(tokens) - window) if window else 0
        recent = tokens[start:]
        count = len(recent) - ngram_size + 1
        if count <= 0:
            return logits
        # Row i is the prefix of the n-gram starting at i; compare it to the tail.
        prefixes = mx.as_strided(recent, (count, ngram_size - 1), (1, 1))
        matches = (prefixes == recent[count:]).all(axis=1)
        last = recent[ngram_size - 1 :]
        # Unmatched n-grams, and ids past the vocab, go to a spare slot.
        vocab = logits.shape[-1]
        target = mx.where(matches & (last < vocab), last, vocab)
        banned = mx.zeros((vocab + 1,), dtype=mx.bool_)
        banned[target] = True
        return mx.where(banned[:vocab], -mx.inf, logits)

    return no_repeat_ngram_processor


_FUSED_TOPK_SAMPLE_SOURCE = """
    uint lane = thread_position_in_threadgroup.x;
    uint row = threadgroup_position_in_grid.y;
    float temp = params[0];
    float top_p = params[1];
    float min_p = params[2];
    threadgroup float sv[64];
    threadgroup int si[64];
    for (int i = int(lane); i < K; i += 32) {
        sv[i] = float(vals[row * K + i]);
        si[i] = int(idx[row * K + i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (K <= 32) {
        bool live = int(lane) < K;
        float lp = live ? sv[lane] : -INFINITY;
        int id = live ? si[lane] : 0;
        if (top_p > 0.0f && top_p < 1.0f) {
            float mass_above = 0.0f;
            for (int j = 0; j < K; ++j) {
                float o = simd_shuffle(lp, ushort(j));
                if (o > lp || (o == lp && j < int(lane)))
                    mass_above += exp(o);
            }
            if (!(mass_above < top_p))
                lp = -INFINITY;
        }
        if (min_p > 0.0f) {
            float floor_ = simd_max(lp) + log(min_p);
            if (lp < floor_)
                lp = -INFINITY;
        }
        float scaled = lp == -INFINITY ? -INFINITY : lp / temp;
        float sm = simd_max(scaled);
        float e = scaled == -INFINITY ? 0.0f : exp(scaled - sm);
        float total = simd_sum(e);
        float log_z = total > 0.0f ? (sm + log(total)) : sm;
        if (int(lane) < K)
            out_density[row * uint(K) + lane] = scaled == -INFINITY ? -INFINITY : (scaled - log_z);
        float cdf = total > 0.0f ? simd_prefix_inclusive_sum(e) / total : 0.0f;
        float u = uniforms[row];
        int first = simd_min((e > 0.0f && cdf > u) ? int(lane) : K);
        int last = simd_max(e > 0.0f ? int(lane) : -1);
        int pick = first < K ? first : (last >= 0 ? last : 0);
        int chosen = simd_shuffle(id, ushort(pick));
        if (lane == 0)
            out[row] = chosen;
    } else {
        float lp0 = sv[lane];
        float lp1 = (int(lane) + 32 < K) ? sv[lane + 32] : -INFINITY;
        if (top_p > 0.0f && top_p < 1.0f) {
            float m0 = 0.0f, m1 = 0.0f;
            for (int j = 0; j < K; ++j) {
                float o = sv[j];
                float eo = exp(o);
                if (o > lp0 || (o == lp0 && j < int(lane)))
                    m0 += eo;
                if (int(lane) + 32 < K && (o > lp1 || (o == lp1 && j < int(lane) + 32)))
                    m1 += eo;
            }
            if (!(m0 < top_p))
                lp0 = -INFINITY;
            if (!(m1 < top_p))
                lp1 = -INFINITY;
        }
        if (min_p > 0.0f) {
            float mx = simd_max(max(lp0, lp1));
            float floor_ = mx + log(min_p);
            if (lp0 < floor_) lp0 = -INFINITY;
            if (lp1 < floor_) lp1 = -INFINITY;
        }
        float s0 = lp0 == -INFINITY ? -INFINITY : lp0 / temp;
        float s1 = lp1 == -INFINITY ? -INFINITY : lp1 / temp;
        float sm = simd_max(max(s0, s1));
        float e0 = s0 == -INFINITY ? 0.0f : exp(s0 - sm);
        float e1 = s1 == -INFINITY ? 0.0f : exp(s1 - sm);
        float sum0 = simd_sum(e0);
        float total = sum0 + simd_sum(e1);
        float log_z = total > 0.0f ? (sm + log(total)) : sm;
        out_density[row * uint(K) + lane] = s0 == -INFINITY ? -INFINITY : (s0 - log_z);
        if (int(lane) + 32 < K)
            out_density[row * uint(K) + lane + 32] = s1 == -INFINITY ? -INFINITY : (s1 - log_z);
        float u = uniforms[row] * total;
        if (u < sum0) {
            float cdf = simd_prefix_inclusive_sum(e0);
            int first = simd_min((e0 > 0.0f && cdf > u) ? int(lane) : 32);
            int last = simd_max(e0 > 0.0f ? int(lane) : -1);
            int pick = first < 32 ? first : (last >= 0 ? last : 0);
            if (lane == 0)
                out[row] = si[pick];
        } else {
            float cdf = sum0 + simd_prefix_inclusive_sum(e1);
            int first = simd_min((e1 > 0.0f && cdf > u) ? int(lane) : 32);
            int last = simd_max(e1 > 0.0f ? int(lane) : -1);
            int pick = first < 32 ? first : (last >= 0 ? last : 0);
            if (lane == 0)
                out[row] = si[pick + 32];
        }
    }
"""

_FUSED_TOPK_KERNEL = None


def _get_fused_topk_kernel():
    global _FUSED_TOPK_KERNEL
    if _FUSED_TOPK_KERNEL is None:
        _FUSED_TOPK_KERNEL = mx.fast.metal_kernel(
            name="omlx_fused_topk_sample",
            input_names=["vals", "idx", "params", "uniforms"],
            output_names=["out", "out_density"],
            source=_FUSED_TOPK_SAMPLE_SOURCE,
        )
    return _FUSED_TOPK_KERNEL


def _fused_topk_with_density(
    vals: mx.array,
    idx: mx.array,
    params: mx.array,
    uniforms: mx.array,
) -> tuple[mx.array, mx.array]:
    lead = vals.shape[:-1]
    k = int(vals.shape[-1])
    rows = int(vals.size // k)
    out, density_k = _get_fused_topk_kernel()(
        inputs=[vals.reshape(rows, k), idx.reshape(rows, k), params, uniforms],
        template=[("K", k)],
        grid=(32, rows, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(rows,), (rows, k)],
        output_dtypes=[mx.uint32, mx.float32],
    )
    return out.reshape(lead), density_k.reshape(*lead, k)


def fused_topk_sample(
    logprobs: mx.array,
    temp: float,
    top_p: float,
    top_k: int,
    min_p: float = 0.0,
    *,
    params: mx.array | None = None,
) -> mx.array:
    vocab = logprobs.shape[-1]
    k = min(int(top_k), vocab)
    idx = top_k_indices(logprobs, k).astype(mx.int32)
    vals = mx.take_along_axis(logprobs, idx, axis=-1)
    rows = int(vals.size // k)
    if params is None:
        params = mx.array([float(temp), float(top_p), float(min_p)], dtype=mx.float32)
    uniforms = mx.random.uniform(shape=(rows,))
    out, _ = _fused_topk_with_density(vals, idx, params, uniforms)
    return out


def categorical_sampling(logits: mx.array, temp: float) -> mx.array:
    """Sample a token id from the categorical distribution defined by
    ``logits / temp``. RNG state is advanced through ``mx.random.categorical``."""
    return mx.random.categorical(logits * (1 / temp))


def make_sampler(
    temp: float = 0.0,
    top_p: float = 0.0,
    min_p: float = 0.0,
    min_tokens_to_keep: int = 1,
    top_k: int = 0,
    xtc_probability: float = 0.0,
    xtc_threshold: float = 0.0,
    xtc_special_tokens: Optional[List[int]] = None,
) -> Callable[[mx.array], mx.array]:
    """Build a sampler callable matching ``mlx_lm.sample_utils.make_sampler``.

    Returns ``argmax`` when ``temp == 0``; otherwise composes optional
    top-p / min-p / xtc / top-k filters and finishes with categorical sampling.
    """
    if xtc_special_tokens is None:
        xtc_special_tokens = []
    if temp == 0:
        sampler = lambda x: mx.argmax(x, axis=-1)
    else:
        sampling_methods = []
        if 0 < top_p < 1.0 and top_k > 0 and min_p == 0.0 and xtc_probability <= 0.0:
            sampling_methods.append(lambda x: apply_top_p_top_k(x, top_p, top_k))
        else:
            if top_p > 0 and top_p < 1.0:
                sampling_methods.append(lambda x: apply_top_p(x, top_p))
            if min_p != 0.0:
                sampling_methods.append(
                    lambda x: apply_min_p(x, min_p, min_tokens_to_keep)
                )
            if xtc_probability > 0.0:
                sampling_methods.append(
                    lambda x: apply_xtc(
                        x, xtc_probability, xtc_threshold, xtc_special_tokens
                    )
                )
            if top_k > 0:
                sampling_methods.append(lambda x: apply_top_k(x, top_k))

        use_fused_topk = (
            0 < top_k <= 64
            and xtc_probability <= 0.0
            and min_tokens_to_keep == 1
        )
        fused_params = (
            mx.array([float(temp), float(top_p), float(min_p)], dtype=mx.float32)
            if use_fused_topk
            else None
        )
        if use_fused_topk:
            def sampler(logprobs: mx.array) -> mx.array:
                if top_k >= logprobs.shape[-1]:
                    for method in sampling_methods:
                        logprobs = method(logprobs)
                    return categorical_sampling(logprobs, temp)
                return fused_topk_sample(
                    logprobs, temp, top_p, top_k, min_p, params=fused_params
                )
        else:
            def sampler(logprobs: mx.array) -> mx.array:
                for method in sampling_methods:
                    logprobs = method(logprobs)
                return categorical_sampling(logprobs, temp)

    if temp > 0 and xtc_probability == 0:

        def sampling_logits(logprobs: mx.array):
            if use_fused_topk and top_k < logprobs.shape[-1]:
                idx = top_k_indices(logprobs, top_k).astype(mx.int32)
                vals = mx.take_along_axis(logprobs, idx, axis=-1)
                rows = int(vals.size // top_k)
                _, density_k = _fused_topk_with_density(
                    vals, idx, fused_params, mx.zeros((rows,), dtype=mx.float32)
                )
                out = mx.full(logprobs.shape, -float("inf"), dtype=mx.float32)
                return mx.put_along_axis(out, idx, density_k, axis=-1)
            for method in sampling_methods:
                logprobs = method(logprobs)
            return logprobs * (1 / temp)

        def sample_with_logprobs(logprobs: mx.array, *, rowwise: bool = False):
            # Draft sampling and its acceptance density share the same filters.
            if use_fused_topk and top_k < logprobs.shape[-1]:
                idx = top_k_indices(logprobs, top_k).astype(mx.int32)
                vals = mx.take_along_axis(logprobs, idx, axis=-1)
                rows = int(vals.size // top_k)
                if rowwise:
                    uniforms = mx.concatenate(
                        [mx.random.uniform(shape=(1,)) for _ in range(rows)]
                    )
                else:
                    uniforms = mx.random.uniform(shape=(rows,))
                token, density_k = _fused_topk_with_density(
                    vals, idx, fused_params, uniforms
                )
                density = mx.full(logprobs.shape, -float("inf"), dtype=mx.float32)
                density = mx.put_along_axis(density, idx, density_k, axis=-1)
                return token, density
            scaled = sampling_logits(logprobs)
            if rowwise:
                token = mx.concatenate(
                    [
                        mx.random.categorical(scaled[row : row + 1])
                        for row in range(scaled.shape[0])
                    ]
                )
            else:
                token = mx.random.categorical(scaled)
            density = scaled.astype(mx.float32)
            density = density - mx.logsumexp(density, axis=-1, keepdims=True)
            return token, density

        sampler._mtp_sampling_logits = sampling_logits
        if use_fused_topk:
            sampler._mtp_sampling_density = sampling_logits
        sampler.sample_with_logprobs = sample_with_logprobs
        if 0 < top_p < 1 or min_p > 0 or top_k > 0:
            sampler._mtp_batch_sampling_key = (
                temp,
                top_p,
                min_p,
                min_tokens_to_keep,
                top_k,
            )

    # Expose sampling params on the returned callable so downstream code
    # (e.g. MTP acceptance check) can rebuild the filtered distribution
    # without re-plumbing the params through the BatchGenerator contract.
    # Lambda functions accept attribute assignment in CPython.
    sampler.temp = temp
    sampler.top_p = top_p
    sampler.min_p = min_p
    sampler.top_k = top_k
    sampler.min_tokens_to_keep = min_tokens_to_keep
    sampler.xtc_probability = xtc_probability
    return sampler


# mlx-lm samples a decode batch in one call only when every row holds the same
# sampler object, so equal parameters reuse one. XTC flips one coin per call.
@functools.lru_cache(maxsize=256)
def _shared_sampler(
    temp: float, top_p: float, min_p: float, min_tokens_to_keep: int, top_k: int
) -> Callable[[mx.array], mx.array]:
    return make_sampler(
        temp=temp,
        top_p=top_p,
        min_p=min_p,
        min_tokens_to_keep=min_tokens_to_keep,
        top_k=top_k,
    )


def make_shared_sampler(
    temp: float = 0.0,
    top_p: float = 0.0,
    min_p: float = 0.0,
    min_tokens_to_keep: int = 1,
    top_k: int = 0,
    xtc_probability: float = 0.0,
    xtc_threshold: float = 0.0,
    xtc_special_tokens: Sequence[int] = (),
) -> Callable[[mx.array], mx.array]:
    """``make_sampler`` that hands equal parameters the same sampler object."""
    if xtc_probability > 0.0:
        return make_sampler(
            temp=temp,
            top_p=top_p,
            min_p=min_p,
            min_tokens_to_keep=min_tokens_to_keep,
            top_k=top_k,
            xtc_probability=xtc_probability,
            xtc_threshold=xtc_threshold,
            xtc_special_tokens=list(xtc_special_tokens or ()),
        )
    return _shared_sampler(
        float(temp),
        float(top_p),
        float(min_p),
        int(min_tokens_to_keep),
        int(top_k or 0),
    )


def select_logprobs(
    logprobs: mx.array, token_id: int, top_n: int
) -> tuple[float, list[tuple[int, float]]]:
    """Return the logprob of ``token_id`` and the ``top_n`` most likely tokens.

    The row is read on the host: an MLX op here would wait behind the decode
    step BatchGenerator has already queued. The row is in the model dtype, so
    it is renormalized in float32.
    """
    if logprobs.dtype == mx.bfloat16:
        raw = np.frombuffer(memoryview(logprobs), dtype=np.uint16)
        values = (raw.astype(np.uint32) << 16).view(np.float32)
    else:
        values = np.asarray(memoryview(logprobs)).astype(np.float32)
    peak = values.max()
    values = values - (peak + np.log(np.exp(values - peak).sum()))
    chosen = float(values[token_id])
    top_n = min(top_n, values.size)
    if top_n <= 0:
        return chosen, []
    top_ids = np.argpartition(-values, top_n - 1)[:top_n]
    top_ids = top_ids[np.argsort(-values[top_ids], kind="stable")]
    # Tokens masked by a logits processor are not alternatives.
    top_ids = top_ids[np.isfinite(values[top_ids])]
    return chosen, [(int(i), float(values[i])) for i in top_ids]
