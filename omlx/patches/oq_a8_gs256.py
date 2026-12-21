# SPDX-License-Identifier: Apache-2.0
# Sigmoid follows ml-explore/mlx unary_ops.h, Copyright 2023 Apple Inc.
# MIT license in omlx/custom_kernels/quant_matmul/csrc/MLX_LICENSE.txt.
"""NAX prefill on affine Q4 layers with four equal GS64 metadata entries.

The INT8 lane order follows oMLX oq_a8_nax.metal. The gated path follows the
BF16 rounding points in MLX's Sigmoid and mlx-lm's SwiGLU.
"""

from __future__ import annotations

from functools import cache

import mlx.core as mx

from omlx.custom_kernels.nax_tiles import NAX_TILE_HEADER

_ROW = r"""
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint row = threadgroup_position_in_grid.x;
    const uint m = x_shape[0];
    constexpr uint width = K / 8;
    constexpr uint rounds = (width + TGS - 1) / TGS;
    using V = metal::vec<T,4>;
    const device V *src = reinterpret_cast<const device V *>(x) + row * 2 * width;
    const device V *rhs = reinterpret_cast<const device V *>(up) + row * 2 * width;
    device char4 *q = reinterpret_cast<device char4 *>(qa) + row * 2 * width;
    V buf[2 * rounds];
    threadgroup float maxima[TGS / 32];
    float4 peak(0.f);
    auto glu = [](T g, T v) {
        auto z = 1 / (1 + metal::precise::exp(metal::abs(g)));
        T s = g < 0 ? z : 1 - z;
        return T(T(g * s) * v);
    };

    #pragma clang loop unroll(full)
    for (uint j = 0; j < rounds; ++j) {
        uint i = j * TGS + tid;
        if (i < width) {
            V a = src[2*i], b = src[2*i+1];
            if constexpr (GATED) {
                V c = rhs[2*i], d = rhs[2*i+1];
                #pragma clang loop unroll(full)
                for (uint h = 0; h < 4; ++h) {
                    a[h] = glu(a[h], c[h]);
                    b[h] = glu(b[h], d[h]);
                }
            }
            buf[2*j] = a;
            buf[2*j+1] = b;
            peak = metal::max(peak, metal::max(metal::abs(float4(a)), metal::abs(float4(b))));
        }
    }
    float top = simd_max(metal::max(metal::max(peak.x, peak.y), metal::max(peak.z, peak.w)));
    if (!lane) maxima[sg] = top;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    top = 0.f;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < TGS/32; ++i) top = metal::max(top, maxima[i]);
    const float inv = top > 0.f ? 127.f / top : 0.f;
    if (!tid) sa[row] = top / 127.f;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < rounds; ++j) {
        uint i = j * TGS + tid;
        if (i < width) {
            char4 a = char4(metal::clamp(metal::rint(float4(buf[2*j])*inv), -127.f, 127.f));
            char4 b = char4(metal::clamp(metal::rint(float4(buf[2*j+1])*inv), -127.f, 127.f));
            q[2*i] = char4(a.x, a.z, b.x, b.z);
            q[2*i+1] = char4(a.y, a.w, b.y, b.w);
            int4 s = int4(a) + int4(b);
            int v = s.x + s.y + s.z + s.w;
            // The input width is a multiple of 256. A full SIMD group
            // sums 256 rounded codes, at most 32512 in magnitude.
            v = simd_sum(v);
            if (!lane) ra[(i/32)*m + row] = short(v);
        }
    }
"""

_DOT = r"""
    using Op = mpp::tensor_ops::matmul2d_descriptor;
    constexpr auto desc = Op(16, 32, 32, false, true, false, Op::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto a = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto b = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto acc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a)>,
        metal::remove_addrspace_t<decltype(b)>, int32_t>();
    const short2 xy = omlx_nax::BaseNAXFrag::get_coord();
    const int col = 32*(2*int(threadgroup_position_in_grid.x) + int(simdgroup_index_in_threadgroup));
    const int row = 16*int(threadgroup_position_in_grid.y) + xy.y;
    const int M = qa_shape[0];
    const int lane4 = xy.x/4;
    const device uint4 *codes = reinterpret_cast<const device uint4 *>(w);
    const device char4 *input = reinterpret_cast<const device char4 *>(qa);
    float4 result[2][2] = {};

    // GS64 units keep the two 128-element iterations on adjacent
    // uint4 loads, with the same metadata for all eight NAX products.
    OMLX_NAX_NO_UNROLL
    for (int base = 0; base < K/64; base += 4) {
        bfloat4 scale[2], bias[2];
        OMLX_NAX_UNROLL
        for (int h = 0; h < 2; ++h) {
            const int ix = (base/4)*N + col + xy.x + 16*h;
            scale[h] = *reinterpret_cast<const device bfloat4 *>(sc + ix);
            bias[h] = *reinterpret_cast<const device bfloat4 *>(bi + ix);
        }
        OMLX_NAX_UNROLL
        for (int i = 0; i < 16; ++i) acc[i] = 0;
        OMLX_NAX_UNROLL
        for (int sub = 0; sub < 2; ++sub) {
            const int g = base/2 + sub;
            uint4 words[4];
            OMLX_NAX_UNROLL
            for (int i = 0; i < 4; ++i) {
                const int n = col + xy.y + 8*i;
                words[i] = codes[(n*(K/128) + g)*4 + lane4];
            }
            OMLX_NAX_UNROLL
            for (int step = 0; step < 4; ++step) {
                OMLX_NAX_UNROLL
                for (int part = 0; part < 2; ++part) {
                    OMLX_NAX_UNROLL
                    for (int i = 0; i < 4; ++i) {
                        const uint u = words[i][step] >> (4*part);
                        char4 q = as_type<char4>(u & 0x0f0f0f0fu);
                        OMLX_NAX_UNROLL
                        for (int j = 0; j < 4; ++j) b[16*part + 4*i + j] = q[j];
                    }
                    OMLX_NAX_UNROLL
                    for (int i = 0; i < 2; ++i) {
                        const int m = min(row + 8*i, M-1);
                        int ix = ((m*(K/128) + g)*4 + lane4)*8 + step*2 + part;
                        char4 x = input[ix];
                        OMLX_NAX_UNROLL
                        for (int j = 0; j < 4; ++j) a[8*part + 4*i + j] = x[j];
                    }
                }
                op.run(a, b, acc);
            }
        }
        OMLX_NAX_UNROLL
        for (int r = 0; r < 2; ++r) {
            const int m = min(row + 8*r, M-1);
            const float sum = float(ra[(base/4)*M + m]);
            OMLX_NAX_UNROLL
            for (int h = 0; h < 2; ++h) {
                OMLX_NAX_UNROLL
                for (int j = 0; j < 4; ++j) {
                    float x = metal::fma(float(bias[h][j]), sum, result[r][h][j]);
                    result[r][h][j] = metal::fma(float(scale[h][j]), float(acc[8*h+4*r+j]), x);
                }
            }
        }
    }
    OMLX_NAX_UNROLL
    for (int r = 0; r < 2; ++r) {
        const int m = row + 8*r;
        if (m < M) {
            OMLX_NAX_UNROLL
            for (int h = 0; h < 2; ++h) {
                device bfloat4 *dst = reinterpret_cast<device bfloat4 *>(out + m*N + col + xy.x + 16*h);
                *dst = bfloat4(result[r][h] * sa[m]);
            }
        }
    }
"""


@cache
def _row_kernel():
    return mx.fast.metal_kernel(
        name="oq_a8_gs256_row",
        input_names=["x", "up"],
        output_names=["qa", "sa", "ra"],
        source=_ROW,
    )


@cache
def _dot_kernel():
    return mx.fast.metal_kernel(
        name="oq_a8_gs256_qmm",
        input_names=["qa", "sa", "ra", "w", "sc", "bi"],
        output_names=["out"],
        header=NAX_TILE_HEADER,
        source=_DOT,
    )


def quantize(
    x: mx.array, up: mx.array | None = None
) -> tuple[mx.array, mx.array, mx.array]:
    """Make v8 activation codes and GS256 sums, optionally from a SwiGLU pair."""
    k = x.shape[-1]
    if (
        not 0 < k <= 19968
        or k % 256
        or not 0 < x.size < 2**31
        or x.dtype not in (mx.bfloat16, mx.float16)
    ):
        raise ValueError("Unsupported Muse QAD input shape")
    m = x.size // k
    if up is not None and (up.shape != x.shape or up.dtype != x.dtype):
        raise ValueError("Incompatible SwiGLU inputs")
    tgs = 512 if up is not None else 256
    flat = x.reshape(m, k)
    qa, sa, ra = _row_kernel()(
        inputs=[flat, flat if up is None else up.reshape(m, k)],
        template=[
            ("K", k),
            ("T", x.dtype),
            ("TGS", tgs),
            ("GATED", int(up is not None)),
        ],
        grid=(tgs * m, 1, 1),
        threadgroup=(tgs, 1, 1),
        output_shapes=[x.shape, (m,), (k // 256, m)],
        output_dtypes=[mx.int8, mx.float32, mx.int16],
    )
    return qa, sa, ra


def project(
    qa: mx.array,
    sa: mx.array,
    ra: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
) -> mx.array:
    """Multiply native Q4 codes with rowwise A8 and compact affine metadata."""
    k, n = qa.shape[-1], weight.shape[0]
    if not k or not n:
        raise ValueError("Empty Muse QAD projection")
    m = qa.size // k
    if not (
        m > 0
        and k % 256 == 0
        and n % 64 == 0
        and qa.dtype == mx.int8
        and sa.dtype == mx.float32
        and sa.shape == (m,)
        and ra.dtype == mx.int16
        and ra.shape == (k // 256, m)
        and weight.dtype == mx.uint32
        and weight.shape == (n, k // 8)
        and scales.shape == biases.shape == (k // 256, n)
        and scales.dtype == biases.dtype == mx.bfloat16
        and max(m * k, m * n, n * k // 8) < 2**31
    ):
        raise ValueError("Invalid Muse QAD projection layout")
    (out,) = _dot_kernel()(
        inputs=[qa.reshape(m, k), sa, ra, weight, scales, biases],
        template=[("K", k), ("N", n)],
        grid=(n, (m + 15) // 16, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(m, n)],
        output_dtypes=[mx.bfloat16],
    )
    return out.reshape(*qa.shape[:-1], n)
