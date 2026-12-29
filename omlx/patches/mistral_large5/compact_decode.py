# SPDX-License-Identifier: Apache-2.0
"""Ordered MXFP4 decode for compact Mistral Large 5 routed experts."""

from functools import cache

import mlx.core as mx

from .column_down import sparse_down

_HEADER = r"""
inline float fp4(uint q) {
    // Place E2M1 in binary16, then compensate for the exponent bias.
    const ushort bits = ushort(((q & 7u) << 9u) | ((q & 8u) << 12u));
    return float(as_type<half>(bits) * half(16384));
}

inline float e8m0(uint e) {
    // Exponent byte zero represents 2^-127. The packer rejects 255.
    return as_type<float>(e == 0u ? 0x400000u : e << 23u);
}
"""

_UP = r"""
    const uint lane = thread_position_in_grid.x & 31u;
    const uint row = (thread_position_in_grid.x >> 5u) * 4u;
    const uint slot = thread_position_in_grid.y;
    const uint expert = ids[slot];
    const uint start = uint(offsets[expert]);
    const uint width = uint(offsets[expert + 1]) - start;
    const uint dst = slot * (threads_per_grid.x / 8u) + row;
    if (row >= width) {
        if (lane == 0) {
            for (uint j = 0; j < 4; ++j) act[dst + j] = bfloat(0.f);
        }
        return;
    }

    const uint token = slot / 10u;
    float sums[4] = {};
    for (uint p = lane; p < 96u; p += 32u) {
        float a[16];
        #pragma unroll
        for (uint k = 0; k < 16; ++k) {
            a[k] = float(x[token * 1536u + p * 16u + k]);
        }
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            const uint r = start + row + j;
            const uint at = r * 192u + 2u * p;
            float dot = 0.f;
            #pragma unroll
            for (uint k = 0; k < 16; k += 4) {
                const uint v = weight[at + (k >> 3u)] >> ((k & 7u) * 4u);
                dot += a[k] * fp4(v) + a[k + 1] * fp4(v >> 4u)
                     + a[k + 2] * fp4(v >> 8u) + a[k + 3] * fp4(v >> 12u);
            }
            sums[j] += dot * e8m0(scales[r * 48u + (p >> 1u)]);
        }
    }
    #pragma unroll
    for (uint j = 0; j < 4; ++j) {
        const float value = simd_sum(sums[j]);
        if (lane == 0) {
            // Match the BF16 stores between projection, clamp and square.
            const float z = float(bfloat(value));
            const float clamped = float(bfloat(16.f * tanh(z / 16.f)));
            const float relu = clamped > 0.f ? clamped : 0.f;
            act[dst + j] = bfloat(relu * relu);
        }
    }
"""

_DOWN = r"""
    const uint lane = thread_position_in_grid.x & 31u;
    const uint row = (thread_position_in_grid.x >> 5u) * 4u;
    const uint slot = thread_position_in_grid.y;
    const uint expert = ids[slot];
    const uint start = uint(offsets[expert]);
    const uint words = (uint(offsets[expert + 1]) - start) >> 3u;
    const uint base = start * 192u + row * words;
    const uint scale_base = (expert * 1536u + row) * 224u;
    float sums[4] = {};
    // Lane and scale belong to the original segment, not its compact word.
    for (uint p = lane; p < 448u; p += 32u) {
        const uint segment = segments[expert * 448u + p];
        const uint begin = segment & 65535u;
        const uint mask = segment >> 16u;
        if (mask == 0u) continue;

        const uint q = begin >> 3u;
        const uint shift = (begin & 7u) * 4u;
        const uint q1 = min(q + 1u, words - 1u);
        const uint q2 = min(q + 2u, words - 1u);
        const uint src = slot * uint(act_shape[1]) + begin;
        float a[16];
        uint ranks[16];
        #pragma unroll
        for (uint k = 0; k < 16; ++k) {
            const bool live = (mask & (1u << k)) != 0u;
            ranks[k] = popcount(mask & ((1u << k) - 1u));
            a[k] = live ? float(act[src + ranks[k]]) : 0.f;
        }
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            const uint at = base + j * words;
            const uint w0 = weight[at + q];
            const uint w1 = weight[at + q1];
            const uint w2 = weight[at + q2];
            const uint lo = (w0 >> shift) | (shift ? w1 << (32u - shift) : 0u);
            const uint hi = (w1 >> shift) | (shift ? w2 << (32u - shift) : 0u);
            float dot = 0.f;
            // Preserve MLX's four-term groups even across gaps in the mask.
            #pragma unroll
            for (uint k = 0; k < 16; k += 4) {
                float prod[4];
                #pragma unroll
                for (uint m = 0; m < 4; ++m) {
                    const uint rank = ranks[k + m];
                    const uint v = (rank < 8u ? lo : hi) >> ((rank & 7u) * 4u);
                    prod[m] = a[k + m] * fp4(v);
                }
                dot += prod[0] + prod[1] + prod[2] + prod[3];
            }
            sums[j] += dot * e8m0(scales[scale_base + j * 224u + (p >> 1u)]);
        }
    }
    #pragma unroll
    for (uint j = 0; j < 4; ++j) {
        const float value = simd_sum(sums[j]);
        if (lane == 0) out[slot * 1536u + row + j] = bfloat(value);
    }
"""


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
    x: mx.array,
    indices: mx.array,
    tensors: tuple[mx.array, ...],
    cap: int,
    columns: bool = False,
) -> mx.array:
    """Return unweighted BF16 [batch, tokens, 10, 1536] for up to 204 token rows.

    The router supplies valid expert IDs. The packer supplies the six tensors
    through segments and the maximum padded width, excluding the rank map.
    With ``columns`` the down-projection bank is column-major and only the
    columns of non-zero activations are read (see ``column_down``).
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
    (act,) = up(
        inputs=[x, w1, s1, offsets, indices],
        grid=(cap * 8, indices.size, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(indices.size, cap)],
        output_dtypes=[mx.bfloat16],
    )
    if columns:
        return sparse_down(act, w2, s2, indices, offsets, segments)
    (out,) = down(
        inputs=[act, w2, s2, offsets, segments, indices],
        grid=(1536 * 8, indices.size, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(batch, tokens, 10, 1536)],
        output_dtypes=[mx.bfloat16],
    )
    return out
