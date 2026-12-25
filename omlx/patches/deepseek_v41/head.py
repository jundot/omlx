# SPDX-License-Identifier: MIT
"""Vocabulary projection with BF16 storage and FP32 accumulation/output."""

from functools import cache

import mlx.core as mx

from . import decode_nax

# Each output row: KL lanes stride the K dimension four elements at a time and reduce with
# simd_shuffle_down. All NQ query rows share each weight load (the weight matrix is read once
# per call); every query keeps that same per-row accumulation order, so a row's logits do
# not depend on how many rows are projected with it.
_SOURCE = r"""
    const uint row = thread_position_in_grid.x / KL;
    if (row >= N) return;
    const uint lane = thread_index_in_simdgroup % KL;
    float sum[NQ];
    for (int q = 0; q < NQ; ++q) sum[q] = 0;
    for (uint k = lane * 4; k < K; k += KL * 4) {
        const size_t offset = size_t(row) * K + k;
        const float4 a = float4(as_type<bfloat4>(*(const device uint2*)(w + offset)));
        for (int q = 0; q < NQ; ++q) {
            const float4 b = *(const device float4*)(x + size_t(q) * K + k);
            sum[q] += dot(a, b);
        }
    }
    for (uint offset = KL / 2; offset > 0; offset /= 2) {
        for (int q = 0; q < NQ; ++q) sum[q] += simd_shuffle_down(sum[q], offset);
    }
    if (lane == 0) for (int q = 0; q < NQ; ++q) y[q * N + row] = sum[q];
"""
_SOURCE_BF16 = _SOURCE.replace(
    "const float4 b = *(const device float4*)(x + size_t(q) * K + k);",
    "const float4 b = float4(as_type<bfloat4>(*(const device uint2*)(x + size_t(q) * K + k)));",
)
# Vectorized V2 LM head: 128-bit uint4 weight loads, KL=32 lanes/simdgroup, R=2 output rows
# per simdgroup, and K-tiled (256-elem) threadgroup-cached x to eliminate L1D contention while
# reusing each x tile across 2*NSG=16 output rows. Every query q keeps identical per-lane
# accumulation and simd_sum reduction order, so NQ=1 and NQ=2..16 are bitwise identical.
_SOURCE_V2_BF16 = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tid = thread_index_in_threadgroup;
    alignas(16) threadgroup bfloat16_t xs[NQ * 256];
    const uint row0 = (threadgroup_position_in_grid.x * NSG + sg) * 2u;
    const bool v0 = row0 < uint(N), v1 = (row0 + 1u) < uint(N);
    float s0[NQ], s1[NQ];
    #pragma clang loop unroll(full)
    for (int q = 0; q < NQ; ++q) { s0[q] = 0.0f; s1[q] = 0.0f; }
    for (uint kb = 0; kb < uint(K); kb += 256u) {
        if (kb > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid * 8u; i < uint(NQ * 256); i += NSG * 32u * 8u) {
            const uint k_off = kb + (i & 255u);
            if (k_off < uint(K)) {
                *(threadgroup uint4*)(xs + i) = *(const device uint4*)(x + size_t(i >> 8) * K + k_off);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint k = kb + lane * 8u;
        if (v0 && k < uint(K)) {
            const uint4 w0 = *(const device uint4*)(w + size_t(row0) * K + k);
            const float4 a0 = float4(as_type<bfloat4>(w0.xy));
            const float4 a1 = float4(as_type<bfloat4>(w0.zw));
            float4 b0 = float4(0.0f), b1 = float4(0.0f);
            if (v1) {
                const uint4 w1 = *(const device uint4*)(w + size_t(row0 + 1u) * K + k);
                b0 = float4(as_type<bfloat4>(w1.xy));
                b1 = float4(as_type<bfloat4>(w1.zw));
            }
            #pragma clang loop unroll(full)
            for (int q = 0; q < NQ; ++q) {
                const uint4 xr = *(const threadgroup uint4*)(xs + q * 256u + lane * 8u);
                const float4 x0 = float4(as_type<bfloat4>(xr.xy));
                const float4 x1 = float4(as_type<bfloat4>(xr.zw));
                s0[q] += dot(a0, x0) + dot(a1, x1);
                if (v1) s1[q] += dot(b0, x0) + dot(b1, x1);
            }
        }
    }
    if (!v0) return;
    #pragma clang loop unroll(full)
    for (int q = 0; q < NQ; ++q) {
        const float r0 = simd_sum(s0[q]);
        if (lane == 0) y[size_t(q) * N + row0] = r0;
        if (v1) {
            const float r1 = simd_sum(s1[q]);
            if (lane == 0) y[size_t(q) * N + row0 + 1u] = r1;
        }
    }
"""
_SOURCE_V2_FP32 = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tid = thread_index_in_threadgroup;
    alignas(16) threadgroup float xs[NQ * 256];
    const uint row0 = (threadgroup_position_in_grid.x * NSG + sg) * 2u;
    const bool v0 = row0 < uint(N), v1 = (row0 + 1u) < uint(N);
    float s0[NQ], s1[NQ];
    #pragma clang loop unroll(full)
    for (int q = 0; q < NQ; ++q) { s0[q] = 0.0f; s1[q] = 0.0f; }
    for (uint kb = 0; kb < uint(K); kb += 256u) {
        if (kb > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid * 4u; i < uint(NQ * 256); i += NSG * 32u * 4u) {
            const uint k_off = kb + (i & 255u);
            if (k_off < uint(K)) {
                *(threadgroup float4*)(xs + i) = *(const device float4*)(x + size_t(i >> 8) * K + k_off);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint k = kb + lane * 8u;
        if (v0 && k < uint(K)) {
            const uint4 w0 = *(const device uint4*)(w + size_t(row0) * K + k);
            const float4 a0 = float4(as_type<bfloat4>(w0.xy));
            const float4 a1 = float4(as_type<bfloat4>(w0.zw));
            float4 b0 = float4(0.0f), b1 = float4(0.0f);
            if (v1) {
                const uint4 w1 = *(const device uint4*)(w + size_t(row0 + 1u) * K + k);
                b0 = float4(as_type<bfloat4>(w1.xy));
                b1 = float4(as_type<bfloat4>(w1.zw));
            }
            #pragma clang loop unroll(full)
            for (int q = 0; q < NQ; ++q) {
                const float4 x0 = *(const threadgroup float4*)(xs + q * 256u + lane * 8u);
                const float4 x1 = *(const threadgroup float4*)(xs + q * 256u + lane * 8u + 4u);
                s0[q] += dot(a0, x0) + dot(a1, x1);
                if (v1) s1[q] += dot(b0, x0) + dot(b1, x1);
            }
        }
    }
    if (!v0) return;
    #pragma clang loop unroll(full)
    for (int q = 0; q < NQ; ++q) {
        const float r0 = simd_sum(s0[q]);
        if (lane == 0) y[size_t(q) * N + row0] = r0;
        if (v1) {
            const float r1 = simd_sum(s1[q]);
            if (lane == 0) y[size_t(q) * N + row0 + 1u] = r1;
        }
    }
"""
# R=4 V2 LM head: reuses each 256-elem threadgroup-cached x tile across 4 rows/simdgroup
# (halving TG SRAM reads and barriers vs R=2) while keeping identical per-lane accumulation
# and simd_sum order (0.0 ULP bit-exact with R=2 and batch-invariant across NQ=1..16).
_SOURCE_V2_R4_BF16 = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tid = thread_index_in_threadgroup;
    alignas(16) threadgroup bfloat16_t xs[NQ * 256];
    const uint row0 = (threadgroup_position_in_grid.x * NSG + sg) * 4u;
    const bool v0 = row0 < uint(N), v1 = (row0 + 1u) < uint(N);
    const bool v2 = (row0 + 2u) < uint(N), v3 = (row0 + 3u) < uint(N);
    float s0[NQ], s1[NQ], s2[NQ], s3[NQ];
    #pragma clang loop unroll(full)
    for (int q = 0; q < NQ; ++q) { s0[q] = 0.0f; s1[q] = 0.0f; s2[q] = 0.0f; s3[q] = 0.0f; }
    for (uint kb = 0; kb < uint(K); kb += 256u) {
        if (kb > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid * 8u; i < uint(NQ * 256); i += NSG * 32u * 8u) {
            const uint k_off = kb + (i & 255u);
            if (k_off < uint(K)) {
                *(threadgroup uint4*)(xs + i) = *(const device uint4*)(x + size_t(i >> 8) * K + k_off);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint k = kb + lane * 8u;
        if (v0 && k < uint(K)) {
            const uint4 w0 = *(const device uint4*)(w + size_t(row0) * K + k);
            const uint4 w1 = v1 ? *(const device uint4*)(w + size_t(row0 + 1u) * K + k) : uint4(0u);
            const uint4 w2 = v2 ? *(const device uint4*)(w + size_t(row0 + 2u) * K + k) : uint4(0u);
            const uint4 w3 = v3 ? *(const device uint4*)(w + size_t(row0 + 3u) * K + k) : uint4(0u);
            const float4 a0 = float4(as_type<bfloat4>(w0.xy)), a1 = float4(as_type<bfloat4>(w0.zw));
            const float4 b0 = float4(as_type<bfloat4>(w1.xy)), b1 = float4(as_type<bfloat4>(w1.zw));
            const float4 c0 = float4(as_type<bfloat4>(w2.xy)), c1 = float4(as_type<bfloat4>(w2.zw));
            const float4 d0 = float4(as_type<bfloat4>(w3.xy)), d1 = float4(as_type<bfloat4>(w3.zw));
            #pragma clang loop unroll(full)
            for (int q = 0; q < NQ; ++q) {
                const uint4 xr = *(const threadgroup uint4*)(xs + q * 256u + lane * 8u);
                const float4 x0 = float4(as_type<bfloat4>(xr.xy));
                const float4 x1 = float4(as_type<bfloat4>(xr.zw));
                s0[q] += dot(a0, x0) + dot(a1, x1);
                s1[q] += dot(b0, x0) + dot(b1, x1);
                s2[q] += dot(c0, x0) + dot(c1, x1);
                s3[q] += dot(d0, x0) + dot(d1, x1);
            }
        }
    }
    if (!v0) return;
    #pragma clang loop unroll(full)
    for (int q = 0; q < NQ; ++q) {
        const float r0 = simd_sum(s0[q]);
        if (lane == 0) y[size_t(q) * N + row0] = r0;
        if (v1) { const float r1 = simd_sum(s1[q]); if (lane == 0) y[size_t(q) * N + row0 + 1u] = r1; }
        if (v2) { const float r2 = simd_sum(s2[q]); if (lane == 0) y[size_t(q) * N + row0 + 2u] = r2; }
        if (v3) { const float r3 = simd_sum(s3[q]); if (lane == 0) y[size_t(q) * N + row0 + 3u] = r3; }
    }
"""
_SOURCE_V2_R4_FP32 = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tid = thread_index_in_threadgroup;
    alignas(16) threadgroup float xs[NQ * 256];
    const uint row0 = (threadgroup_position_in_grid.x * NSG + sg) * 4u;
    const bool v0 = row0 < uint(N), v1 = (row0 + 1u) < uint(N);
    const bool v2 = (row0 + 2u) < uint(N), v3 = (row0 + 3u) < uint(N);
    float s0[NQ], s1[NQ], s2[NQ], s3[NQ];
    #pragma clang loop unroll(full)
    for (int q = 0; q < NQ; ++q) { s0[q] = 0.0f; s1[q] = 0.0f; s2[q] = 0.0f; s3[q] = 0.0f; }
    for (uint kb = 0; kb < uint(K); kb += 256u) {
        if (kb > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid * 4u; i < uint(NQ * 256); i += NSG * 32u * 4u) {
            const uint k_off = kb + (i & 255u);
            if (k_off < uint(K)) {
                *(threadgroup float4*)(xs + i) = *(const device float4*)(x + size_t(i >> 8) * K + k_off);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint k = kb + lane * 8u;
        if (v0 && k < uint(K)) {
            const uint4 w0 = *(const device uint4*)(w + size_t(row0) * K + k);
            const uint4 w1 = v1 ? *(const device uint4*)(w + size_t(row0 + 1u) * K + k) : uint4(0u);
            const uint4 w2 = v2 ? *(const device uint4*)(w + size_t(row0 + 2u) * K + k) : uint4(0u);
            const uint4 w3 = v3 ? *(const device uint4*)(w + size_t(row0 + 3u) * K + k) : uint4(0u);
            const float4 a0 = float4(as_type<bfloat4>(w0.xy)), a1 = float4(as_type<bfloat4>(w0.zw));
            const float4 b0 = float4(as_type<bfloat4>(w1.xy)), b1 = float4(as_type<bfloat4>(w1.zw));
            const float4 c0 = float4(as_type<bfloat4>(w2.xy)), c1 = float4(as_type<bfloat4>(w2.zw));
            const float4 d0 = float4(as_type<bfloat4>(w3.xy)), d1 = float4(as_type<bfloat4>(w3.zw));
            #pragma clang loop unroll(full)
            for (int q = 0; q < NQ; ++q) {
                const float4 x0 = *(const threadgroup float4*)(xs + q * 256u + lane * 8u);
                const float4 x1 = *(const threadgroup float4*)(xs + q * 256u + lane * 8u + 4u);
                s0[q] += dot(a0, x0) + dot(a1, x1);
                s1[q] += dot(b0, x0) + dot(b1, x1);
                s2[q] += dot(c0, x0) + dot(c1, x1);
                s3[q] += dot(d0, x0) + dot(d1, x1);
            }
        }
    }
    if (!v0) return;
    #pragma clang loop unroll(full)
    for (int q = 0; q < NQ; ++q) {
        const float r0 = simd_sum(s0[q]);
        if (lane == 0) y[size_t(q) * N + row0] = r0;
        if (v1) { const float r1 = simd_sum(s1[q]); if (lane == 0) y[size_t(q) * N + row0 + 1u] = r1; }
        if (v2) { const float r2 = simd_sum(s2[q]); if (lane == 0) y[size_t(q) * N + row0 + 2u] = r2; }
        if (v3) { const float r3 = simd_sum(s3[q]); if (lane == 0) y[size_t(q) * N + row0 + 3u] = r3; }
    }
"""
MAX_ROWS = decode_nax.MAX_ROWS


@cache
def _kernel(bf16_x=False):
    return mx.fast.metal_kernel(
        name="v41_bf16_head_fp32_output_bf16x" if bf16_x else "v41_bf16_head_fp32_output",
        input_names=["x", "w"],
        output_names=["y"],
        source=_SOURCE_BF16 if bf16_x else _SOURCE,
    )


@cache
def _kernel_v2(bf16_x=False):
    return mx.fast.metal_kernel(
        name="v41_bf16_head_v2_fp32_output_bf16x" if bf16_x else "v41_bf16_head_v2_fp32_output",
        input_names=["x", "w"],
        output_names=["y"],
        source=_SOURCE_V2_BF16 if bf16_x else _SOURCE_V2_FP32,
    )


@cache
def _kernel_v2_r4(bf16_x=False):
    return mx.fast.metal_kernel(
        name="v41_bf16_head_v2_r4_fp32_output_bf16x" if bf16_x else "v41_bf16_head_v2_r4_fp32_output",
        input_names=["x", "w"],
        output_names=["y"],
        source=_SOURCE_V2_R4_BF16 if bf16_x else _SOURCE_V2_R4_FP32,
    )


def project_logits(x, weight):
    """Keep the full logits contract for prefill and multi-token verification."""
    y = decode_nax.head_bf16_nax(x, weight)
    if y is not None:
        return y
    rows, width = weight.shape
    if (
        weight.dtype != mx.bfloat16
        or x.shape[-1] != width
        or not 1 <= x.size // width <= MAX_ROWS
        or width % 4
        or width < 256
        or mx.default_device() == mx.cpu
    ):
        return x.astype(mx.float32) @ weight.astype(mx.float32).T
    bf16_x = x.dtype == mx.bfloat16
    x_in = x if (bf16_x or x.dtype == mx.float32) else x.astype(mx.float32)
    nq = x.size // width
    if width % 8 == 0:
        if nq <= 8:
            nsg = 4 if nq == 8 else 8
            n_tg = ((rows + 3) // 4 + nsg - 1) // nsg
            return _kernel_v2_r4(bf16_x)(
                inputs=[x_in, weight],
                template=[("N", rows), ("K", width), ("NQ", nq), ("NSG", nsg)],
                grid=(n_tg * nsg * 32, 1, 1),
                threadgroup=(nsg * 32, 1, 1),
                output_shapes=[(*x.shape[:-1], rows)],
                output_dtypes=[mx.float32],
            )[0]
        nsg = 8
        n_tg = ((rows + 1) // 2 + nsg - 1) // nsg
        return _kernel_v2(bf16_x)(
            inputs=[x_in, weight],
            template=[("N", rows), ("K", width), ("NQ", nq), ("NSG", nsg)],
            grid=(n_tg * nsg * 32, 1, 1),
            threadgroup=(nsg * 32, 1, 1),
            output_shapes=[(*x.shape[:-1], rows)],
            output_dtypes=[mx.float32],
        )[0]
    lanes = 16
    return _kernel(bf16_x)(
        inputs=[x_in, weight],
        template=[("N", rows), ("K", width), ("KL", lanes), ("NQ", nq)],
        grid=(((rows * lanes + 63) // 64) * 64, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(*x.shape[:-1], rows)],
        output_dtypes=[mx.float32],
    )[0]
