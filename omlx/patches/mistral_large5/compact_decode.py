# SPDX-License-Identifier: Apache-2.0
"""Ordered MXFP4 decode for compact Mistral Large 5 routed experts."""

from functools import cache

import mlx.core as mx

from .kernels import MXFP4_SHARED_HEADER, mxfp4_shared_slots

_HEADER = (
    MXFP4_SHARED_HEADER
    + r"""
// ml5_mxfp4_rows for rows of a compact down-projection: a lane's sixteen columns are
// the live ones of its original segment, and the scale is that segment's.
template <int NS, int R>
inline void ml5_compact_down(
    const device bfloat* act, const device uint* weight, const device uint8_t* scales,
    const device uint* segments, device bfloat* out, uint expert, uint base, uint words,
    uint cap, uint row, uint lane, const thread uint* dst) {
    const uint scale_base = (expert * 1536u + row) * 224u;
    float sums[NS][R];
    uint from[NS];
    #pragma unroll
    for (int t = 0; t < NS; ++t) {
        from[t] = dst[t] * cap;
        #pragma unroll
        for (int j = 0; j < R; ++j) sums[t][j] = 0.f;
    }
    for (uint p = lane; p < 448u; p += 32u) {
        const uint segment = segments[expert * 448u + p];
        const uint begin = segment & 65535u;
        const uint mask = segment >> 16u;
        if (mask == 0u) continue;

        const uint q = begin >> 3u;
        const uint shift = (begin & 7u) * 4u;
        const uint q1 = min(q + 1u, words - 1u);
        const uint q2 = min(q + 2u, words - 1u);
        float a[NS][16];
        uint ranks[16];
        #pragma unroll
        for (uint k = 0; k < 16; ++k) {
            const bool live = (mask & (1u << k)) != 0u;
            ranks[k] = popcount(mask & ((1u << k) - 1u));
            #pragma unroll
            for (int t = 0; t < NS; ++t)
                a[t][k] = live ? float(act[from[t] + begin + ranks[k]]) : 0.f;
        }
        #pragma unroll
        for (uint j = 0; j < uint(R); ++j) {
            const uint at = base + j * words;
            const uint w0 = weight[at + q];
            const uint w1 = weight[at + q1];
            const uint w2 = weight[at + q2];
            const uint lo = (w0 >> shift) | (shift ? w1 << (32u - shift) : 0u);
            const uint hi = (w1 >> shift) | (shift ? w2 << (32u - shift) : 0u);
            const float scale = ml5_e8m0(scales[scale_base + j * 224u + (p >> 1u)]);
            float dot[NS];
            #pragma unroll
            for (int t = 0; t < NS; ++t) dot[t] = 0.f;
            // mlx: products are summed in fours, also across gaps in the mask.
            #pragma unroll
            for (uint k = 0; k < 16; k += 4) {
                float d[4];
                #pragma unroll
                for (uint m = 0; m < 4; ++m) {
                    const uint rank = ranks[k + m];
                    d[m] = ml5_fp4((rank < 8u ? lo : hi) >> ((rank & 7u) * 4u));
                }
                #pragma unroll
                for (int t = 0; t < NS; ++t)
                    dot[t] += a[t][k] * d[0] + a[t][k + 1] * d[1]
                            + a[t][k + 2] * d[2] + a[t][k + 3] * d[3];
            }
            #pragma unroll
            for (int t = 0; t < NS; ++t) sums[t][j] += dot[t] * scale;
        }
    }
    #pragma unroll
    for (int t = 0; t < NS; ++t) {
        #pragma unroll
        for (uint j = 0; j < uint(R); ++j) {
            const float value = simd_sum(sums[t][j]);
            if (lane == 0u) out[dst[t] * 1536u + row + j] = bfloat(value);
        }
    }
}
"""
)

_SLOT = r"""
    const uint lane = thread_position_in_grid.x & 31u;
    const uint row = (thread_position_in_grid.x >> 5u) * uint(R);
    const uint slot = thread_position_in_grid.y;
    const uint expert = ids[slot];
    const uint start = uint(offsets[expert]);
    const uint width = uint(offsets[expert + 1]) - start;
"""

_UP = (
    _SLOT
    + r"""
    const uint cap = threads_per_grid.x / (32u / uint(R));
    #define CALL(NS) \
        if (row < width) { \
            ml5_shared_relu2<NS, 1536, R>( \
                x, weight, scales, act, 16.f, start + row, cap, row, lane, dst); \
        } else if (lane == 0u) { \
            for (int t = 0; t < NS; ++t) \
                for (uint j = 0; j < uint(R); ++j) act[dst[t] * cap + row + j] = bfloat(0.f); \
        }
"""
    + mxfp4_shared_slots(4)
)

_DOWN = (
    _SLOT
    + r"""
    const uint words = width >> 3u;
    #define CALL(NS) ml5_compact_down<NS, R>( \
        act, weight, scales, segments, out, expert, start * 192u + row * words, words, \
        uint(act_shape[1]), row, lane, dst)
"""
    + mxfp4_shared_slots(2)
)


@cache
def _kernels():
    up = mx.fast.metal_kernel(
        name="ml5_compact_up_relu2",
        input_names=["x", "weight", "scales", "offsets", "ids"],
        output_names=["act"],
        header=_HEADER,
        source=_UP,
        ensure_row_contiguous=True,
    )
    down = mx.fast.metal_kernel(
        name="ml5_compact_down",
        input_names=["act", "weight", "scales", "offsets", "segments", "ids"],
        output_names=["out"],
        header=_HEADER,
        source=_DOWN,
        ensure_row_contiguous=True,
    )
    return up, down


def decode(
    x: mx.array, indices: mx.array, tensors: tuple[mx.array, ...], cap: int
) -> mx.array:
    """Return unweighted BF16 [batch, tokens, 10, 1536] for up to 204 token rows.

    The router supplies valid expert IDs. The packer supplies the six tensors
    through segments and the maximum padded width, excluding the rank map.
    """
    batch, tokens, dim = x.shape
    if (
        not 1 <= batch * tokens <= 204
        or dim != 1536
        or x.dtype != mx.bfloat16
        or indices.shape != (batch, tokens, 10)
        or indices.dtype != mx.uint32
        or not 0 < cap <= 7168
        or cap % 8
    ):
        raise ValueError("Unsupported compact decode inputs")
    w1, s1, w2, s2, offsets, segments = tensors
    up, down = _kernels()
    ids = indices.reshape(-1)
    (act,) = up(
        inputs=[x, w1, s1, offsets, ids],
        template=[("R", 2)],
        grid=(cap * 16, indices.size, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(indices.size, cap)],
        output_dtypes=[mx.bfloat16],
    )
    (out,) = down(
        inputs=[act, w2, s2, offsets, segments, ids],
        template=[("R", 4)],
        grid=(1536 * 8, indices.size, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(batch, tokens, 10, 1536)],
        output_dtypes=[mx.bfloat16],
    )
    return out
