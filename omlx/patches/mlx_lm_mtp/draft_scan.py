# SPDX-License-Identifier: Apache-2.0
"""Shared one-bit draft lm_head scan kernels for speculative decoding."""

from typing import Any

import mlx.core as mx

DRAFT_SCAN_GROUP = 128

_KERNELS: dict[str, Any] = {}

# Invariant: one 32-input word is 10 uints, eight bit planes then step and sum.
_DRAFT_SCAN_PLANES = """
    const uint p = thread_position_in_grid.x;
    const uint m = thread_position_in_grid.y;
    const device float *row = x + m * uint(K) + p * 32u;
    float top = 0.f, total = 0.f;
    for (uint i = 0; i < 32; ++i) {
        top = max(top, fabs(row[i]));
        total += row[i];
    }
    const float step = top > 0.f ? top / 127.f : 1.f;
    uint plane[8] = {};
    for (uint i = 0; i < 32; ++i) {
        const uint y = uint(int(rint(row[i] / step)) + 128);
        #pragma unroll
        for (uint b = 0; b < 8; ++b) plane[b] |= ((y >> b) & 1u) << i;
    }
    const size_t o = (size_t(m) * uint(K / 32) + p) * 10u;
    #pragma unroll
    for (uint b = 0; b < 8; ++b) out[o + b] = plane[b];
    out[o + 8] = as_type<uint>(step);
    out[o + 9] = as_type<uint>(total);
"""

_DRAFT_SCAN = """
    constexpr uint R = 4;
    const uint tid = thread_position_in_grid.x;
    const uint lane = tid & 31u;
    const uint base = (tid >> 5) * R;
    const uint vocab = uint(bits_shape[0]);
    if (base >= vocab) return;
    float acc[R][M] = {};
    for (uint p = lane; p < uint(K / 32); p += 32u) {
        uint plane[M][8];
        float step[M], total[M];
        #pragma unroll
        for (uint m = 0; m < M; ++m) {
            const size_t o = (size_t(m) * uint(K / 32) + p) * 10u;
            #pragma unroll
            for (uint b = 0; b < 8; ++b) plane[m][b] = planes[o + b];
            step[m] = as_type<float>(planes[o + 8]);
            total[m] = as_type<float>(planes[o + 9]);
        }
        const uint g = p / uint(G / 32);
        #pragma unroll
        for (uint r = 0; r < R; ++r) {
            const size_t row = size_t(base + r);
            const uint u = bits[row * uint(K / 32) + p];
            const int offset = int(popcount(u)) << 7;
            const size_t at = row * uint(2 * K / G) + 2u * g;
            const float gap = float(meta[at]);
            const float low = float(meta[at + 1]);
            #pragma unroll
            for (uint m = 0; m < M; ++m) {
                uint c = 0u;
                #pragma unroll
                for (uint b = 0; b < 8; ++b) c += popcount(u & plane[m][b]) << b;
                const float picked = step[m] * float(int(c) - offset);
                acc[r][m] = fma(gap, picked, fma(low, total[m], acc[r][m]));
            }
        }
    }
    #pragma unroll
    for (uint r = 0; r < R; ++r) {
        #pragma unroll
        for (uint m = 0; m < M; ++m) {
            const float v = simd_sum(acc[r][m]);
            if (lane == 0u) out[size_t(m) * vocab + base + r] = v;
        }
    }
"""


def _get_kernel(name: str, inputs: list[str], outputs: list[str], source: str) -> Any:
    k = _KERNELS.get(name)
    if k is None:
        k = mx.fast.metal_kernel(
            name=name,
            input_names=inputs,
            output_names=outputs,
            source=source,
        )
        _KERNELS[name] = k
    return k


def draft_scan_rows(weight: mx.array) -> tuple[mx.array, mx.array]:
    """The one-bit copy of float rows ``[rows, K]`` that ``draft_scan`` reads.

    Returns the bits, 32 a word, and per group the gap between the mean of the
    weights above the group's mean and the mean of the rest, then that lower mean.
    """
    rows, width = weight.shape
    group = DRAFT_SCAN_GROUP
    w = weight.astype(mx.float32).reshape(rows, width // group, group)
    high = w > mx.mean(w, axis=-1, keepdims=True)
    count = mx.sum(high.astype(mx.float32), axis=-1)
    above = mx.sum(mx.where(high, w, 0.0), axis=-1)
    upper = above / mx.maximum(count, 1.0)
    lower = (mx.sum(w, axis=-1) - above) / mx.maximum(group - count, 1.0)
    meta = mx.stack([upper - lower, lower], axis=-1).reshape(rows, -1)
    place = mx.left_shift(mx.array(1, dtype=mx.uint32), mx.arange(32, dtype=mx.uint32))
    zero = mx.array(0, dtype=mx.uint32)
    bits = mx.sum(mx.where(high.reshape(rows, width // 32, 32), place, zero), axis=-1)
    return bits, meta.astype(mx.bfloat16)


def draft_scan(x: mx.array, bits: mx.array, meta: mx.array) -> mx.array:
    """Approximate logits ``[M, vocab]`` of FP32 rows ``[1, M, K]``.

    ``bits`` and ``meta`` come from ``draft_scan_rows``. Each row is rounded to
    eight bits a 32-input word before it meets the bits, which moves a score by
    a few percent of the scores' spread.
    """
    rows, width, vocab = x.shape[1], x.shape[2], bits.shape[0]
    planes = _get_kernel("ml5_draft_scan_planes", ["x"], ["out"], _DRAFT_SCAN_PLANES)(
        inputs=[x],
        template=[("K", width)],
        grid=(width // 32, rows, 1),
        threadgroup=(width // 32, 1, 1),
        output_shapes=[(rows, width // 32, 10)],
        output_dtypes=[mx.uint32],
    )[0]
    kernel = _get_kernel(
        "ml5_draft_scan", ["planes", "bits", "meta"], ["out"], _DRAFT_SCAN
    )
    return kernel(
        inputs=[planes, bits, meta],
        template=[("K", width), ("G", DRAFT_SCAN_GROUP), ("M", rows)],
        grid=((((vocab // 4) * 32 + 63) // 64) * 64, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(rows, vocab)],
        output_dtypes=[mx.float32],
    )[0]
