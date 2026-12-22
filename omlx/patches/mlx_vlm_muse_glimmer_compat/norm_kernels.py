# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import functools

import mlx.core as mx

_THREADS = 1024

_HEADER = """
template <int D, int GROUPS>
float row_scale(
    float total,
    float eps,
    uint lane,
    uint group,
    threadgroup float* sums,
    threadgroup float* scale) {
    total = simd_sum(total);
    if (lane == 0) sums[group] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (group == 0) {
        total = simd_sum(lane < GROUPS ? sums[lane] : 0.0f);
        if (lane == 0) scale[0] = metal::precise::rsqrt(total / float(D) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return scale[0];
}
"""

_NORM_ADD = """
    using V = vec<T, 4>;
    constexpr int CELLS = D / 4;
    constexpr int STEPS = (CELLS + THREADS - 1) / THREADS;
    const long row = long(threadgroup_position_in_grid.x) * CELLS;
    const int first = int(thread_position_in_threadgroup.x);
    const uint lane = thread_index_in_simdgroup;
    const uint group = simdgroup_index_in_threadgroup;
    threadgroup float sums[32];
    threadgroup float scale[1];
    const device V* in = (const device V*)y + row;
    const device V* residual = (const device V*)r + row;
    device V* hidden = (device V*)h_out + row;
    float4 held[STEPS];

    float total = 0.0f;
    for (int s = 0; s < STEPS; ++s) {
        const int cell = s * THREADS + first;
        held[s] = cell < CELLS ? float4(in[cell]) : float4(0.0f);
        total += dot(held[s], held[s]);
    }
    float by = row_scale<D, THREADS / 32>(total, eps1, lane, group, sums, scale);
    total = 0.0f;
    for (int s = 0; s < STEPS; ++s) {
        const int cell = s * THREADS + first;
        if (cell >= CELLS) break;
        const float4 gain = 1.0f + float4(((const device vec<W, 4>*)w1)[cell]);
        V value = V(held[s] * by * gain);
        if (HAS_R) value = V(float4(residual[cell]) + float4(value));
        hidden[cell] = value;
        held[s] = float4(value);
        total += dot(held[s], held[s]);
    }
"""

_NORM_AGAIN = """
    device V* next = (device V*)n_out + row;
    by = row_scale<D, THREADS / 32>(total, eps2, lane, group, sums, scale);
    for (int s = 0; s < STEPS; ++s) {
        const int cell = s * THREADS + first;
        if (cell >= CELLS) break;
        const float4 gain = 1.0f + float4(((const device vec<W, 4>*)w2)[cell]);
        next[cell] = V(held[s] * by * gain);
    }
"""


@functools.cache
def _kernel(pair: bool):
    return mx.fast.metal_kernel(
        name="omlx_muse_norm_pair" if pair else "omlx_muse_norm",
        input_names=["r", "y", "w1", "eps1"] + ["w2", "eps2"] * pair,
        output_names=["h_out"] + ["n_out"] * pair,
        header=_HEADER,
        source=_NORM_ADD + _NORM_AGAIN * pair,
    )


def fits(x: mx.array) -> bool:
    return (
        x.dtype in (mx.bfloat16, mx.float16)
        # mlx: kernel inputs under 8 elements arrive in the constant address space
        and x.shape[-1] % 8 == 0
        and mx.default_device() == mx.gpu
    )


def norm_add_norm(residual, y, first, second=None):
    """``h = residual + first(y)``, and ``second(h)`` when a second norm is given."""
    norms = [first] if second is None else [first, second]
    result = _kernel(len(norms) == 2)(
        inputs=[
            y if residual is None else residual,
            y,
            *(value for norm in norms for value in (norm.weight, norm.eps)),
        ],
        template=[
            ("T", y.dtype),
            ("W", first.weight.dtype),
            ("D", y.shape[-1]),
            ("THREADS", _THREADS),
            ("HAS_R", residual is not None),
        ],
        grid=(_THREADS * (y.size // y.shape[-1]), 1, 1),
        threadgroup=(_THREADS, 1, 1),
        output_shapes=[y.shape] * len(norms),
        output_dtypes=[y.dtype] * len(norms),
    )
    return result[0] if second is None else result
