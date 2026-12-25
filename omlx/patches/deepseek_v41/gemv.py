# SPDX-License-Identifier: MIT
"""MXFP8 GEMV for decode rows and short verify blocks.

Both kernels repeat the arithmetic of MLX's fp_qmv_fast (one row) and
fp_qmv_wide (four or five rows), so results match mx.quantized_matmul bit for
bit. Only the mapping of output rows to SIMD groups and vectorized load/decode
change.
"""

from functools import cache

import mlx.core as mx

_HEADER = r"""
inline float v41_fp8_e4m3(uchar bits) {
    ushort v = bits & 127;
    ushort sign_bit = ((ushort)((bits >> 7) & 1)) << 15;
    ushort u = (v << 7) | (((v + 1) >> 7) << 14) | sign_bit;
    half converted = as_type<half>(u);
    half scaled = converted * 256.0;
    return static_cast<float>(scaled);
}
inline float v41_e8m0(uchar bits) {
    uint32_t out = (bits == 0 ? 0x400000 : (static_cast<uint16_t>(bits) << 23));
    return as_type<float>(out);
}
// Vectorized 2-byte FP8 E4M3FN decode via half2 bit pattern. Bit-identical to
// v41_fp8_e4m3 across all 256 byte values (0x00..0xFF), including NaN (0x7F/0xFF).
inline float2 v41_fp8_decode2(uint p) {
    const uint v = p & 0x007F007Fu;
    const uint nan_bits = ((v + 0x00010001u) & 0x00800080u) << 7;
    const uint u = ((p & 0x00800080u) << 8) | (v << 7) | nan_bits;
    return float2(as_type<half2>(u) * half2(256.0h));
}
inline void v41_fp8_decode4(uint p, thread float* out) {
    const float2 f02 = v41_fp8_decode2(p);
    const float2 f13 = v41_fp8_decode2(p >> 8);
    out[0] = f02.x;
    out[1] = f13.x;
    out[2] = f02.y;
    out[3] = f13.y;
}
template <typename T>
inline float4 v41_unpack4(uint2 raw);
template <>
inline float4 v41_unpack4<bfloat16_t>(uint2 raw) {
    return float4(as_type<bfloat4>(raw));
}
template <>
inline float4 v41_unpack4<half>(uint2 raw) {
    return float4(as_type<half4>(raw));
}
inline uint4 v41_load8_raw(const device bfloat16_t* p) {
    return *(const device uint4*)p;
}
inline uint4 v41_load8_raw(const device half* p) {
    return *(const device uint4*)p;
}
// MLX qdot for 8-bit values, kept as a separate function like the original.
inline float v41_qdot8(
    const device uint8_t* w, const thread float* x_thread, float scale) {
    float accum = 0;
    for (int i = 0; i < 8; i++) {
        accum += x_thread[i] * v41_fp8_e4m3(w[i]);
    }
    return scale * accum;
}
"""

# fp_qmv_fast with R output rows per SIMD group (R=1 for thin N, R=2 for wide N).
# Each lane keeps its 8-value slice of every 256-value block and the exact same
# FP32 accumulation order, using 128-bit activation loads and half2 FP8 decode.
_ONE_ROW_SOURCE = r"""
    const uint3 tid = threadgroup_position_in_grid;
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    constexpr int G = K / 32;
    const int row0 = (tid.y * 2 + simd_gid) * R;
    const device uint8_t* ws[R];
    const device uint8_t* sl[R];
    for (int r = 0; r < R; r++) {
        ws[r] = (const device uint8_t*)w + size_t(row0 + r) * K + simd_lid * 8;
        sl[r] = scales + size_t(row0 + r) * G + simd_lid / 4;
    }
    const device T* xp = x + simd_lid * 8;
    float result[R];
    for (int r = 0; r < R; r++) result[r] = 0;
    for (int k = 0; k < K; k += 256) {
        const uint4 xraw = v41_load8_raw(xp);
        const float4 x0 = v41_unpack4<T>(xraw.xy);
        const float4 x1 = v41_unpack4<T>(xraw.zw);
        for (int r = 0; r < R; r++) {
            const uint2 w2 = *(const device uint2*)ws[r];
            const float s = v41_e8m0(sl[r][0]);
            float wv[8];
            v41_fp8_decode4(w2.x, wv);
            v41_fp8_decode4(w2.y, wv + 4);
            float accum = 0;
            accum += x0.x * wv[0];
            accum += x0.y * wv[1];
            accum += x0.z * wv[2];
            accum += x0.w * wv[3];
            accum += x1.x * wv[4];
            accum += x1.y * wv[5];
            accum += x1.z * wv[6];
            accum += x1.w * wv[7];
            result[r] += s * accum;
            ws[r] += 256;
            sl[r] += 8;
        }
        xp += 256;
    }
    for (int r = 0; r < R; r++) {
        const float res = simd_sum(result[r]);
        if (simd_lid == 0) y[row0 + r] = static_cast<T>(res);
    }
"""

# _ONE_ROW_SOURCE for M vectors: each lane's 8-byte weight slice per row is loaded
# and decoded once per K block and shared across all M vectors in 4-way / 2-way / 1-way
# interleaved tiles, keeping exact one-row accumulation order (0.0 ULP bit-exact).
_ONE_ROW_EACH_SOURCE = r"""
    const uint3 tid = threadgroup_position_in_grid;
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    constexpr int G = K / 32;
    const int row0 = (tid.y * 2 + simd_gid) * R;
    const device uint8_t* ws[R];
    const device uint8_t* sl[R];
    for (int r = 0; r < R; r++) {
        ws[r] = (const device uint8_t*)w + size_t(row0 + r) * K + simd_lid * 8;
        sl[r] = scales + size_t(row0 + r) * G + simd_lid / 4;
    }
    const device T* xp = x + simd_lid * 8;
    float result[R][M];
    for (int r = 0; r < R; r++)
        for (int v = 0; v < M; v++) result[r][v] = 0;
    for (int k = 0; k < K; k += 256) {
        float wv[R][8];
        float s[R];
        for (int r = 0; r < R; r++) {
            const uint2 w2 = *(const device uint2*)ws[r];
            s[r] = v41_e8m0(sl[r][0]);
            v41_fp8_decode4(w2.x, wv[r]);
            v41_fp8_decode4(w2.y, wv[r] + 4);
            ws[r] += 256;
            sl[r] += 8;
        }
        int v = 0;
        for (; v + 3 < M; v += 4) {
            const uint4 x0 = v41_load8_raw(xp + size_t(v + 0) * K);
            const uint4 x1 = v41_load8_raw(xp + size_t(v + 1) * K);
            const uint4 x2 = v41_load8_raw(xp + size_t(v + 2) * K);
            const uint4 x3 = v41_load8_raw(xp + size_t(v + 3) * K);
            const float4 f0 = v41_unpack4<T>(x0.xy);
            const float4 f1 = v41_unpack4<T>(x1.xy);
            const float4 f2 = v41_unpack4<T>(x2.xy);
            const float4 f3 = v41_unpack4<T>(x3.xy);
            float a0[R], a1[R], a2[R], a3[R];
            for (int r = 0; r < R; r++) {
                float t0 = 0, t1 = 0, t2 = 0, t3 = 0;
                t0 += f0.x * wv[r][0]; t1 += f1.x * wv[r][0]; t2 += f2.x * wv[r][0]; t3 += f3.x * wv[r][0];
                t0 += f0.y * wv[r][1]; t1 += f1.y * wv[r][1]; t2 += f2.y * wv[r][1]; t3 += f3.y * wv[r][1];
                t0 += f0.z * wv[r][2]; t1 += f1.z * wv[r][2]; t2 += f2.z * wv[r][2]; t3 += f3.z * wv[r][2];
                t0 += f0.w * wv[r][3]; t1 += f1.w * wv[r][3]; t2 += f2.w * wv[r][3]; t3 += f3.w * wv[r][3];
                a0[r] = t0; a1[r] = t1; a2[r] = t2; a3[r] = t3;
            }
            const float4 g0 = v41_unpack4<T>(x0.zw);
            const float4 g1 = v41_unpack4<T>(x1.zw);
            const float4 g2 = v41_unpack4<T>(x2.zw);
            const float4 g3 = v41_unpack4<T>(x3.zw);
            for (int r = 0; r < R; r++) {
                float t0 = a0[r], t1 = a1[r], t2 = a2[r], t3 = a3[r];
                t0 += g0.x * wv[r][4]; t1 += g1.x * wv[r][4]; t2 += g2.x * wv[r][4]; t3 += g3.x * wv[r][4];
                t0 += g0.y * wv[r][5]; t1 += g1.y * wv[r][5]; t2 += g2.y * wv[r][5]; t3 += g3.y * wv[r][5];
                t0 += g0.z * wv[r][6]; t1 += g1.z * wv[r][6]; t2 += g2.z * wv[r][6]; t3 += g3.z * wv[r][6];
                t0 += g0.w * wv[r][7]; t1 += g1.w * wv[r][7]; t2 += g2.w * wv[r][7]; t3 += g3.w * wv[r][7];
                result[r][v + 0] += s[r] * t0;
                result[r][v + 1] += s[r] * t1;
                result[r][v + 2] += s[r] * t2;
                result[r][v + 3] += s[r] * t3;
            }
        }
        if (v + 1 < M) {
            const uint4 x0 = v41_load8_raw(xp + size_t(v + 0) * K);
            const uint4 x1 = v41_load8_raw(xp + size_t(v + 1) * K);
            const float4 f0 = v41_unpack4<T>(x0.xy), g0 = v41_unpack4<T>(x0.zw);
            const float4 f1 = v41_unpack4<T>(x1.xy), g1 = v41_unpack4<T>(x1.zw);
            for (int r = 0; r < R; r++) {
                float t0 = 0, t1 = 0;
                t0 += f0.x * wv[r][0]; t1 += f1.x * wv[r][0];
                t0 += f0.y * wv[r][1]; t1 += f1.y * wv[r][1];
                t0 += f0.z * wv[r][2]; t1 += f1.z * wv[r][2];
                t0 += f0.w * wv[r][3]; t1 += f1.w * wv[r][3];
                t0 += g0.x * wv[r][4]; t1 += g1.x * wv[r][4];
                t0 += g0.y * wv[r][5]; t1 += g1.y * wv[r][5];
                t0 += g0.z * wv[r][6]; t1 += g1.z * wv[r][6];
                t0 += g0.w * wv[r][7]; t1 += g1.w * wv[r][7];
                result[r][v + 0] += s[r] * t0;
                result[r][v + 1] += s[r] * t1;
            }
            v += 2;
        }
        if (v < M) {
            const uint4 x0 = v41_load8_raw(xp + size_t(v) * K);
            const float4 f0 = v41_unpack4<T>(x0.xy), g0 = v41_unpack4<T>(x0.zw);
            for (int r = 0; r < R; r++) {
                float t0 = 0;
                t0 += f0.x * wv[r][0];
                t0 += f0.y * wv[r][1];
                t0 += f0.z * wv[r][2];
                t0 += f0.w * wv[r][3];
                t0 += g0.x * wv[r][4];
                t0 += g0.y * wv[r][5];
                t0 += g0.z * wv[r][6];
                t0 += g0.w * wv[r][7];
                result[r][v] += s[r] * t0;
            }
        }
        xp += 256;
    }
    for (int r = 0; r < R; r++) {
        for (int v = 0; v < M; v++) {
            const float res = simd_sum(result[r][v]);
            if (simd_lid == 0) y[v * N + row0 + r] = static_cast<T>(res);
        }
    }
"""

# Low-register variant of _ONE_ROW_EACH_SOURCE for R=2 and M=13..16: holds packed
# uint2 weights (4 regs instead of 16 floats) to avoid spilling result[2][13..16].
_ONE_ROW_EACH_RAW_SOURCE = r"""
    const uint3 tid = threadgroup_position_in_grid;
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    constexpr int G = K / 32;
    const int row0 = (tid.y * 2 + simd_gid) * R;
    const device uint8_t* ws[R];
    const device uint8_t* sl[R];
    for (int r = 0; r < R; r++) {
        ws[r] = (const device uint8_t*)w + size_t(row0 + r) * K + simd_lid * 8;
        sl[r] = scales + size_t(row0 + r) * G + simd_lid / 4;
    }
    const device T* xp = x + simd_lid * 8;
    float result[R][M];
    for (int r = 0; r < R; r++)
        for (int v = 0; v < M; v++) result[r][v] = 0;
    for (int k = 0; k < K; k += 256) {
        uint2 wraw[R];
        float s[R];
        for (int r = 0; r < R; r++) {
            wraw[r] = *(const device uint2*)ws[r];
            s[r] = v41_e8m0(sl[r][0]);
            ws[r] += 256;
            sl[r] += 8;
        }
        int v = 0;
        for (; v + 3 < M; v += 4) {
            const uint4 x0 = v41_load8_raw(xp + size_t(v + 0) * K);
            const uint4 x1 = v41_load8_raw(xp + size_t(v + 1) * K);
            const uint4 x2 = v41_load8_raw(xp + size_t(v + 2) * K);
            const uint4 x3 = v41_load8_raw(xp + size_t(v + 3) * K);
            for (int r = 0; r < R; r++) {
                float wv[4];
                v41_fp8_decode4(wraw[r].x, wv);
                const float4 f0 = v41_unpack4<T>(x0.xy);
                const float4 f1 = v41_unpack4<T>(x1.xy);
                const float4 f2 = v41_unpack4<T>(x2.xy);
                const float4 f3 = v41_unpack4<T>(x3.xy);
                float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                a0 += f0.x * wv[0]; a1 += f1.x * wv[0]; a2 += f2.x * wv[0]; a3 += f3.x * wv[0];
                a0 += f0.y * wv[1]; a1 += f1.y * wv[1]; a2 += f2.y * wv[1]; a3 += f3.y * wv[1];
                a0 += f0.z * wv[2]; a1 += f1.z * wv[2]; a2 += f2.z * wv[2]; a3 += f3.z * wv[2];
                a0 += f0.w * wv[3]; a1 += f1.w * wv[3]; a2 += f2.w * wv[3]; a3 += f3.w * wv[3];
                v41_fp8_decode4(wraw[r].y, wv);
                const float4 g0 = v41_unpack4<T>(x0.zw);
                const float4 g1 = v41_unpack4<T>(x1.zw);
                const float4 g2 = v41_unpack4<T>(x2.zw);
                const float4 g3 = v41_unpack4<T>(x3.zw);
                a0 += g0.x * wv[0]; a1 += g1.x * wv[0]; a2 += g2.x * wv[0]; a3 += g3.x * wv[0];
                a0 += g0.y * wv[1]; a1 += g1.y * wv[1]; a2 += g2.y * wv[1]; a3 += g3.y * wv[1];
                a0 += g0.z * wv[2]; a1 += g1.z * wv[2]; a2 += g2.z * wv[2]; a3 += g3.z * wv[2];
                a0 += g0.w * wv[3]; a1 += g1.w * wv[3]; a2 += g2.w * wv[3]; a3 += g3.w * wv[3];
                result[r][v + 0] += s[r] * a0;
                result[r][v + 1] += s[r] * a1;
                result[r][v + 2] += s[r] * a2;
                result[r][v + 3] += s[r] * a3;
            }
        }
        if (v + 1 < M) {
            const uint4 x0 = v41_load8_raw(xp + size_t(v + 0) * K);
            const uint4 x1 = v41_load8_raw(xp + size_t(v + 1) * K);
            for (int r = 0; r < R; r++) {
                float wv[4];
                v41_fp8_decode4(wraw[r].x, wv);
                const float4 f0 = v41_unpack4<T>(x0.xy);
                const float4 f1 = v41_unpack4<T>(x1.xy);
                float a0 = 0, a1 = 0;
                a0 += f0.x * wv[0]; a1 += f1.x * wv[0];
                a0 += f0.y * wv[1]; a1 += f1.y * wv[1];
                a0 += f0.z * wv[2]; a1 += f1.z * wv[2];
                a0 += f0.w * wv[3]; a1 += f1.w * wv[3];
                v41_fp8_decode4(wraw[r].y, wv);
                const float4 g0 = v41_unpack4<T>(x0.zw);
                const float4 g1 = v41_unpack4<T>(x1.zw);
                a0 += g0.x * wv[0]; a1 += g1.x * wv[0];
                a0 += g0.y * wv[1]; a1 += g1.y * wv[1];
                a0 += g0.z * wv[2]; a1 += g1.z * wv[2];
                a0 += g0.w * wv[3]; a1 += g1.w * wv[3];
                result[r][v + 0] += s[r] * a0;
                result[r][v + 1] += s[r] * a1;
            }
            v += 2;
        }
        if (v < M) {
            const uint4 x0 = v41_load8_raw(xp + size_t(v) * K);
            for (int r = 0; r < R; r++) {
                float wv[4];
                v41_fp8_decode4(wraw[r].x, wv);
                const float4 f0 = v41_unpack4<T>(x0.xy);
                float a0 = 0;
                a0 += f0.x * wv[0]; a0 += f0.y * wv[1]; a0 += f0.z * wv[2]; a0 += f0.w * wv[3];
                v41_fp8_decode4(wraw[r].y, wv);
                const float4 g0 = v41_unpack4<T>(x0.zw);
                a0 += g0.x * wv[0]; a0 += g0.y * wv[1]; a0 += g0.z * wv[2]; a0 += g0.w * wv[3];
                result[r][v] += s[r] * a0;
            }
        }
        xp += 256;
    }
    for (int r = 0; r < R; r++) {
        for (int v = 0; v < M; v++) {
            const float res = simd_sum(result[r][v]);
            if (simd_lid == 0) y[v * N + row0 + r] = static_cast<T>(res);
        }
    }
"""

# fp_qmv_wide (16 K lanes, one tile of M vectors) where each lane serves two
# consecutive rows, so every activation chunk it loads feeds both rows. Group
# order, expressions and the shuffle-down reduction are unchanged.
_ROWS_SOURCE = r"""
    const uint3 tid = threadgroup_position_in_grid;
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    constexpr int G = K / 32;
    constexpr int R = 2;
    const short k_lane = simd_lid % 16;
    const short half_id = simd_lid / 16;
    const int row0 = tid.y * (4 * R) + simd_gid * (2 * R) + half_id * R;
    const device uint8_t* wrow[R];
    const device uint8_t* srow[R];
    for (int r = 0; r < R; r++) {
        const int row = min(row0 + r, N - 1);
        wrow[r] = (const device uint8_t*)w + size_t(row) * K;
        srow[r] = scales + size_t(row) * G;
    }
    const device T* xv[M];
    for (int v = 0; v < M; v++) xv[v] = x + v * K;
    float result[R][M];
    for (int r = 0; r < R; r++) for (int v = 0; v < M; v++) result[r][v] = 0;
    for (int g = k_lane; g < G; g += 16) {
        const int k0 = g * 32;
        float s[R];
        for (int r = 0; r < R; r++) s[r] = v41_e8m0(srow[r][g]);
        float acc[R][M];
        for (int r = 0; r < R; r++) for (int v = 0; v < M; v++) acc[r][v] = 0;
        for (int j = 0; j < 8; j++) {
            float4 xq[M];
            for (int v = 0; v < M; v++)
                xq[v] = float4(((const device vec<T, 4>*)(xv[v] + k0))[j]);
            for (int r = 0; r < R; r++) {
                const uint wp = *(const device uint*)(wrow[r] + k0 + 4 * j);
                float wv[4];
                v41_fp8_decode4(wp, wv);
                const float4 w4 = float4(wv[0], wv[1], wv[2], wv[3]);
                for (int v = 0; v < M; v++) acc[r][v] += dot(w4, xq[v]);
            }
        }
        for (int r = 0; r < R; r++)
            for (int v = 0; v < M; v++) result[r][v] += s[r] * acc[r][v];
    }
    for (int r = 0; r < R; r++) {
        for (int v = 0; v < M; v++) {
            result[r][v] += simd_shuffle_down(result[r][v], 8);
            result[r][v] += simd_shuffle_down(result[r][v], 4);
            result[r][v] += simd_shuffle_down(result[r][v], 2);
            result[r][v] += simd_shuffle_down(result[r][v], 1);
        }
    }
    if (k_lane == 0)
        for (int r = 0; r < R; r++)
            if (row0 + r < N)
                for (int v = 0; v < M; v++)
                    y[v * N + row0 + r] = static_cast<T>(result[r][v]);
"""


@cache
def _kernel(rows):
    names = {
        False: "one_row",
        True: "rows",
        "each": "each_row",
        "each_raw": "each_row_raw",
    }
    sources = {
        False: _ONE_ROW_SOURCE,
        True: _ROWS_SOURCE,
        "each": _ONE_ROW_EACH_SOURCE,
        "each_raw": _ONE_ROW_EACH_RAW_SOURCE,
    }
    return mx.fast.metal_kernel(
        name=f"v41_mxfp8_gemv_{names[rows]}",
        input_names=["w", "scales", "x"],
        output_names=["y"],
        source=sources[rows],
        header=_HEADER,
    )


def mxfp8_gemv(x, weight, scales):
    """Return ``mx.quantized_matmul(x, weight, scales, mode="mxfp8")`` for one,
    four or five rows, or None when MLX would pick another kernel."""
    k = x.shape[-1]
    n = weight.shape[0]
    rows = x.shape[-2] if x.ndim > 1 else 1
    if (
        x.dtype not in (mx.bfloat16, mx.float16)
        or x.size != rows * k
        or weight.ndim != 2
        or weight.dtype != mx.uint32
        or weight.shape[1] * 4 != k
        or scales.shape != (n, k // 32)
        or k % 256
        or mx.default_device() != mx.gpu
    ):
        return None
    if rows == 1:
        # One row per SIMD group pays off for long rows and few outputs; MLX
        # already fills the GPU when the output is wide.
        if n % 8 or n > 8192 or k < 4096:
            return None
        r = 2 if n >= 512 else 1
        return _kernel(False)(
            inputs=[weight, scales, x],
            template=[("T", x.dtype), ("K", k), ("R", r)],
            grid=(32, n // r, 1),
            threadgroup=(32, 2, 1),
            output_shapes=[(*x.shape[:-1], n)],
            output_dtypes=[x.dtype],
        )[0]
    # Two and three rows run fewer threadgroups than MLX and measure slower.
    if rows not in (4, 5):
        return None
    return _kernel(True)(
        inputs=[weight, scales, x],
        template=[("T", x.dtype), ("K", k), ("N", n), ("M", rows)],
        grid=(32, (n + 7) // 8 * 2, 1),
        threadgroup=(32, 2, 1),
        output_shapes=[(*x.shape[:-1], n)],
        output_dtypes=[x.dtype],
    )[0]


def mxfp8_gemv_each(x, weight, scales):
    """Rows of x ([M, K], 1 <= M <= 16) projected one by one with MLX's one-row
    arithmetic (fp_qmv_fast): row r equals ``mx.quantized_matmul(x[r : r + 1], ...)``
    bit for bit, while the weights are read once for all rows. None when the layout
    does not fit."""
    k = x.shape[-1]
    n = weight.shape[0]
    if (
        x.ndim != 2
        or not 1 <= x.shape[0] <= 16
        or x.dtype not in (mx.bfloat16, mx.float16)
        or weight.ndim != 2
        or weight.dtype != mx.uint32
        or weight.shape[1] * 4 != k
        or scales.shape != (n, k // 32)
        or k % 256
        or n % 8
        or mx.default_device() != mx.gpu
    ):
        return None
    m = x.shape[0]
    r = 2 if n >= 512 else 1
    if m == 1:
        return _kernel(False)(
            inputs=[weight, scales, x],
            template=[("T", x.dtype), ("K", k), ("R", r)],
            grid=(32, n // r, 1),
            threadgroup=(32, 2, 1),
            output_shapes=[(1, n)],
            output_dtypes=[x.dtype],
        )[0]
    kind = "each_raw" if (r == 2 and m > 12) else "each"
    return _kernel(kind)(
        inputs=[weight, scales, x],
        template=[("T", x.dtype), ("K", k), ("N", n), ("M", m), ("R", r)],
        grid=(32, n // r, 1),
        threadgroup=(32, 2, 1),
        output_shapes=[(m, n)],
        output_dtypes=[x.dtype],
    )[0]
