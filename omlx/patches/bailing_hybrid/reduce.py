# SPDX-License-Identifier: Apache-2.0
"""Ling 3.3 top-8 expert reduction in the router's original order."""

from functools import cache

import mlx.core as mx


@cache
def _kernel():
    return mx.fast.metal_kernel(
        name="ling33_top8_sum",
        input_names=["xs", "inv", "scores"],
        output_names=["out"],
        # MLX rounds each FP32 product before summing. Contracting changes BF16 bits.
        header="#pragma clang fp reassociate(off)\n#pragma clang fp contract(off)\n",
        source="""
            const uint col = thread_position_in_grid.x * 4;
            const uint tok = thread_position_in_grid.y;
            float4 y = float4(0.0f);
            #pragma unroll
            for (uint k = 0; k < 8; ++k) {
                const uint r = tok * 8 + k;
                const size_t pos = size_t(inv[r]) * D + col;
                const float4 v = float4(float(xs[pos]), float(xs[pos+1]),
                                        float(xs[pos+2]), float(xs[pos+3]));
                y += v * scores[r];
            }
            #pragma unroll
            for (uint j = 0; j < 4; ++j)
                out[size_t(tok) * D + col + j] = bfloat(y[j]);
        """,
    )


def weighted_sum(x_sorted, inv_order, scores):
    """Reduce eight sorted BF16 routes per token using the inverse permutation."""
    width = x_sorted.shape[-1]
    return _kernel()(
        inputs=[x_sorted, inv_order, scores],
        template=[("D", width)],
        grid=(width // 4, scores.size // 8, 1),
        threadgroup=(min(256, width // 4), 1, 1),
        output_shapes=[(*scores.shape[:-1], width)],
        output_dtypes=[mx.bfloat16],
    )[0]
