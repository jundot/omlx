# SPDX-License-Identifier: Apache-2.0
"""Row-masked projection ``y_i <- y_i - alpha_i * R_i^T (R_i y_i)``.

``y`` is ``[n, ..., D]``: ``n`` batch rows, each with its own directions and
alpha. A row with alpha 0 is copied unchanged, so a stock row of a mixed
batch keeps its exact values. One threadgroup projects one token.
"""

from __future__ import annotations

from functools import cache

import mlx.core as mx

_SOURCE = r"""
    const uint row = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint g = row / M;
    const float a = alpha[g];
    const device T* yr = y + (size_t)row * D;
    device T* outr = out + (size_t)row * D;
    if (a == 0.0f) {
        for (uint d = tid; d < D; d += TPG) outr[d] = yr[d];
        return;
    }
    const device float* rg = r + (size_t)g * K * D;
    float part[K];
    for (int k = 0; k < K; ++k) part[k] = 0.0f;
    for (uint d = tid; d < D; d += TPG) {
        const float v = float(yr[d]);
        for (int k = 0; k < K; ++k) part[k] = fma(v, rg[k * D + d], part[k]);
    }
    threadgroup float sums[TPG / 32][K];
    threadgroup float coef[K];
    for (int k = 0; k < K; ++k) {
        const float s = simd_sum(part[k]);
        if (lane == 0) sums[sg][k] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < K) {
        float total = 0.0f;
        for (uint i = 0; i < TPG / 32; ++i) total += sums[i][tid];
        coef[tid] = a * total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint d = tid; d < D; d += TPG) {
        float v = float(yr[d]);
        for (int k = 0; k < K; ++k) v = fma(-coef[k], rg[k * D + d], v);
        outr[d] = T(v);
    }
"""

_TPG = 256


@cache
def _kernel():
    return mx.fast.metal_kernel(
        name="omlx_steering_project",
        input_names=["y", "r", "alpha"],
        output_names=["out"],
        source=_SOURCE,
    )


def _stack(dirs, width):
    k = max(d.shape[0] for d in dirs if d is not None)
    parts = []
    for d in dirs:
        if d is None:
            d = mx.zeros((k, width), mx.float32)
        elif d.shape[0] < k:
            d = mx.concatenate([d, mx.zeros((k - d.shape[0], width), mx.float32)])
        parts.append(d)
    return mx.stack(parts)


def project(y, dirs, alphas):
    """Project the rows of ``y``; ``dirs[i]`` (``[k, D]`` or None) and ``alphas[i]`` per row."""
    if all(d is None for d in dirs):
        return y
    shape, width = y.shape, y.shape[-1]
    rows = y.size // width
    r = _stack(dirs, width)
    alpha = mx.array(
        [0.0 if d is None else a for d, a in zip(dirs, alphas)], mx.float32
    )
    return _kernel()(
        inputs=[mx.contiguous(y.reshape(rows, width)), r, alpha],
        template=[
            ("T", y.dtype),
            ("D", width),
            ("K", r.shape[1]),
            ("M", rows // len(dirs)),
            ("TPG", _TPG),
        ],
        grid=(rows * _TPG, 1, 1),
        threadgroup=(_TPG, 1, 1),
        output_shapes=[(rows, width)],
        output_dtypes=[y.dtype],
    )[0].reshape(shape)


def project_reference(y, dirs, alphas):
    """The same projection in MLX ops, for tests."""
    width = y.shape[-1]
    rows = y.reshape(len(dirs), -1, width)
    out = []
    for row, d, a in zip(rows, dirs, alphas):
        if d is None or a == 0.0:
            out.append(row)
            continue
        f = row.astype(mx.float32)
        out.append((f - a * ((f @ d.T) @ d)).astype(y.dtype))
    return mx.stack(out).reshape(y.shape)
