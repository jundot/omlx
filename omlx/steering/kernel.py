# SPDX-License-Identifier: Apache-2.0
"""Row-masked projection ``y_i <- y_i - alpha_i * R_i^T (R_i y_i)``.

``y`` is ``[n, ..., D]``: ``n`` batch rows, each with its own directions and
alpha. A row without directions is copied unchanged, so a stock row of a mixed
batch keeps its exact values. One threadgroup projects one token.
"""

from __future__ import annotations

from functools import cache

import mlx.core as mx

_SOURCE = r"""
    const uint token = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint row = token / tokens_per_row[0];
    const float a = alpha[row];
    const device T* in = y + (size_t)token * D;
    device T* res = out + (size_t)token * D;
    if (a == 0.0f) {
        for (uint d = tid; d < D; d += TPG) res[d] = in[d];
        return;
    }
    const device float* r = directions + (size_t)row * K * D;
    float part[K];
    for (int k = 0; k < K; ++k) part[k] = 0.0f;
    for (uint d = tid; d < D; d += TPG) {
        const float v = float(in[d]);
        for (int k = 0; k < K; ++k) part[k] = fma(v, r[k * D + d], part[k]);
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
        float v = float(in[d]);
        for (int k = 0; k < K; ++k) v = fma(-coef[k], r[k * D + d], v);
        res[d] = T(v);
    }
"""

_TPG = 256


@cache
def _kernel():
    return mx.fast.metal_kernel(
        name="omlx_steering_project",
        input_names=["y", "directions", "alpha", "tokens_per_row"],
        output_names=["out"],
        source=_SOURCE,
    )


def _stack(steps, width):
    """``[n, K, D]`` directions; missing ones are zero, which projects nothing."""
    k = max(step[0].shape[0] for step in steps if step)
    rows = [step[0] if step else mx.zeros((k, width)) for step in steps]
    return mx.stack([mx.pad(r, [(0, k - r.shape[0]), (0, 0)]) for r in rows])


def project(y, steps):
    """Project the rows of ``y``; ``steps[i]`` is row i's ``([k, D], alpha)`` or None."""
    if not any(steps):
        return y
    width = y.shape[-1]
    tokens = y.size // width
    if tokens % len(steps):
        raise ValueError(f"{tokens} tokens do not split into {len(steps)} rows")
    directions = _stack(steps, width)
    # The row length is an input: as a template argument every new prompt length
    # would compile another kernel.
    return _kernel()(
        inputs=[
            mx.contiguous(y.reshape(tokens, width)),
            directions,
            mx.array([step[1] if step else 0.0 for step in steps], mx.float32),
            mx.array([tokens // len(steps)], mx.uint32),
        ],
        template=[
            ("T", y.dtype),
            ("D", width),
            ("K", directions.shape[1]),
            ("TPG", _TPG),
        ],
        grid=(tokens * _TPG, 1, 1),
        threadgroup=(_TPG, 1, 1),
        output_shapes=[(tokens, width)],
        output_dtypes=[y.dtype],
    )[0].reshape(y.shape)
