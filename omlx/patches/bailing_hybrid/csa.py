# SPDX-License-Identifier: Apache-2.0
"""Indexed Ling 3.3 prefill with MLX's QK precision and M5 NAX value product."""

from functools import cache

import mlx.core as mx

from omlx.custom_kernels.nax import is_nax_available

_HEADER = r"""
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
"""

_SOURCE = r"""
    // Each SIMD group owns a whole head for softmax and 32 channels for PV.
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32;
    const uint lane = tid % 32;
    const uint row = threadgroup_position_in_grid.y;
    const uint head = threadgroup_position_in_grid.x * 16;
    const uint n = ids_shape[2];
    const uint base = row * n;
    const uint h = ((lane >> 2) & 4) | ((lane >> 1) & 3);
    const uint col = ((lane >> 1) & 4) | ((lane & 1) << 1);
    const uint fn = col * 2;
    threadgroup T queries[16 * 576];
    threadgroup float scores[16][128];
    threadgroup T weights[16][128];
    for (uint at = tid * 2; at < 16 * 576; at += 1024) {
        *(threadgroup vec<T, 2>*)(queries + at) =
            *(const device vec<T, 2>*)(q + (row * 64 + head) * 576 + at);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Each lane retains four consecutive positions per 128-key chunk.
    // Unroll the chunk index, not the reduction, for static register slots.
    float4 row_vals[CHUNKS];
    float peak = -FLT_MAX;
    #pragma clang loop unroll(full)
    for (int chunk = 0; chunk < CHUNKS; ++chunk) {
        const uint first = chunk * 128;
        // Match MLX's selected float matmul: the two paths group products
        // differently even when the operands were widened from BF16.
        if constexpr (TF32) {
            if (sg < 4) {
                constexpr auto qt = matmul2d_descriptor(
                    16, 32, 16, false, true, true,
                    matmul2d_descriptor::mode::multiply_accumulate);
                matmul2d<qt, execution_simdgroup> dot;
                auto left = dot.template get_left_input_cooperative_tensor<float, float, float>();
                auto right = dot.template get_right_input_cooperative_tensor<float, float, float>();
                auto sum = dot.template get_destination_cooperative_tensor<
                    metal::remove_addrspace_t<decltype(left)>,
                    metal::remove_addrspace_t<decltype(right)>, float>();
                for (int i = 0; i < 16; ++i) sum[i] = 0.0f;
                uint offsets[4];
                for (int r = 0; r < 4; ++r) {
                    const uint pos = first + sg * 32 + r * 8 + h;
                    offsets[r] = pos < n && keep[base + pos] ? ids[base + pos] * 576 : 0;
                }
                #pragma clang loop unroll(disable)
                for (uint d = 0; d < 576; d += 16) {
                    for (int j = 0; j < 4; ++j) {
                        const uint c = d + fn + j;
                        left[j] = float(queries[h * 576 + c]);
                        left[j + 4] = float(queries[(h + 8) * 576 + c]);
                        for (int r = 0; r < 4; ++r)
                            right[r * 4 + j] = float(kv[offsets[r] + c]);
                    }
                    dot.run(left, right, sum);
                }
                for (int i = 0; i < 16; ++i) {
                    const uint y = h + ((i & 4) << 1);
                    const uint x = sg * 32 + fn + (i / 8) * 16 + i % 4;
                    scores[y][x] = sum[i] * scale[0];
                }
            }
        } else {
            const uint slot = first + sg * 8 + col;
            const uint k0 = slot < n && keep[base + slot] ? ids[base + slot] : 0;
            const uint k1 = slot + 1 < n && keep[base + slot + 1] ? ids[base + slot + 1] : 0;
            auto a = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            auto b = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(disable)
            for (uint d = 0; d < 576; d += 8) {
                simdgroup_float8x8 qa, qb, kt;
                const uint at = h * 576 + d + col;
                qa.thread_elements()[0] = float(queries[at]);
                qa.thread_elements()[1] = float(queries[at + 1]);
                qb.thread_elements()[0] = float(queries[at + 8 * 576]);
                qb.thread_elements()[1] = float(queries[at + 8 * 576 + 1]);
                kt.thread_elements()[0] = float(kv[k0 * 576 + d + h]);
                kt.thread_elements()[1] = float(kv[k1 * 576 + d + h]);
                simdgroup_multiply_accumulate(a, qa, kt, a);
                simdgroup_multiply_accumulate(b, qb, kt, b);
            }
            for (int i = 0; i < 2; ++i) {
                scores[h][sg * 8 + col + i] = a.thread_elements()[i] * scale[0];
                scores[h + 8][sg * 8 + col + i] = b.thread_elements()[i] * scale[0];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = 0; i < 4; ++i) {
            const uint pos = first + lane * 4 + i;
            const float x = scores[sg][lane * 4 + i];
            row_vals[chunk][i] = pos < n && keep[base + pos] ? x : -FLT_MAX;
            peak = max(peak, row_vals[chunk][i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    peak = simd_max(peak);
    // Emulate MLX's two-level SIMD tree. Lane c retains the sum from
    // chunk c; lanes with no corresponding chunk contribute positive zero.
    float partial = 0.0f;
    #pragma clang loop unroll(full)
    for (int chunk = 0; chunk < CHUNKS; ++chunk) {
        float mass = 0.0f;
        for (int i = 0; i < 4; ++i) {
            const uint pos = chunk * 128 + lane * 4 + i;
            const float e = pos < n && keep[base + pos]
                ? fast::exp(row_vals[chunk][i] - peak) : 0.0f;
            row_vals[chunk][i] = e;
            mass += e;
        }
        const float total = simd_broadcast_first(simd_sum(mass));
        if (lane == uint(chunk)) partial = total;
    }
    const float denom = simd_broadcast_first(simd_sum(partial));
    const float inv = denom > 0.0f ? 1.0f / denom : 0.0f;

    // MLX's NAX GEMM accumulates in pairs of 16-key fragments, padding
    // both operands with zero in the last incomplete 32-key step.
    constexpr auto desc = matmul2d_descriptor(
        16, 32, 16, false, false, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> pv;
    auto pfrag = pv.template get_left_input_cooperative_tensor<T, T, float>();
    auto vfrag = pv.template get_right_input_cooperative_tensor<T, T, float>();
    auto acc = pv.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pfrag)>,
        metal::remove_addrspace_t<decltype(vfrag)>, float>();
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;
    #pragma clang loop unroll(full)
    for (int chunk = 0; chunk < CHUNKS; ++chunk) {
        for (int i = 0; i < 4; ++i) {
            const float p = row_vals[chunk][i] * inv;
            weights[sg][lane * 4 + i] = T(p);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint first = chunk * 128;
        const uint limit = min(128u, (n - first + 31u) & ~31u);
        #pragma clang loop unroll(disable)
        for (uint k = 0; k < limit; k += 16) {
            #pragma clang loop unroll(full)
            for (int r = 0; r < 2; ++r) {
                const uint y = h + r * 8;
                const uint pos = first + k + y;
                const bool live = pos < n && keep[base + pos];
                const uint index = live ? ids[base + pos] : 0;
                const uint v = index * 576 + sg * 32 + fn;
                for (int i = 0; i < 4; ++i) {
                    const int e = r * 4 + i;
                    pfrag[e] = weights[y][k + fn + i];
                    vfrag[e] = live ? kv[v + i] : T(0);
                    vfrag[e + 8] = live ? kv[v + 16 + i] : T(0);
                }
            }
            pv.run(pfrag, vfrag, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int r = 0; r < 2; ++r) {
        const uint dst = (row * 64 + head + h + 8 * r) * 512 + sg * 32 + fn;
        for (int i = 0; i < 4; ++i) {
            out[dst + i] = T(acc[4 * r + i]);
            out[dst + 16 + i] = T(acc[8 + 4 * r + i]);
        }
    }
"""


@cache
def _kernel():
    return mx.fast.metal_kernel(
        name="ling33_csa_nax_pv",
        input_names=["q", "kv", "ids", "keep", "scale"],
        output_names=["out"],
        header=_HEADER,
        source=_SOURCE,
        ensure_row_contiguous=True,
    )


def supports_csa_prefill(query, key, rotary_dim, slots):
    """Restrict the fixed matrix layout to single-sequence M5 prefill."""
    return (
        1 < query.shape[2] <= 512
        and 0 < slots <= 32 * 128  # Each lane holds one chunk sum.
        and query.shape == (1, 64, query.shape[2], 576)
        and key.shape == (1, 1, key.shape[2], 576)
        and key.shape[2] * key.shape[3] <= 2**32  # Metal offsets are uint32.
        and rotary_dim == 64
        and query.dtype == key.dtype
        and query.dtype in (mx.float16, mx.bfloat16)
        and mx.default_device() == mx.gpu
        and mx.metal.is_available()
        and is_nax_available()
    )


def csa_prefill(query, key, ids, keep, scale):
    """Apply the indexer's final token list and mask, returning [B, L, H, V]."""
    length = query.shape[2]
    width = ids.shape[-1]
    return _kernel()(
        inputs=[query.swapaxes(1, 2), key, ids, keep, mx.array([scale], mx.float32)],
        template=[
            ("T", query.dtype),
            ("CHUNKS", (width + 127) // 128),
            ("TF32", bool(mx.config.get("MLX_ENABLE_TF32", 1))),
        ],
        grid=(4 * 512, length, 1),
        threadgroup=(512, 1, 1),
        output_shapes=[(1, length, 64, 512)],
        output_dtypes=[query.dtype],
    )[0]
