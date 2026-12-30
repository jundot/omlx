# SPDX-License-Identifier: Apache-2.0
"""Prefill-time trellis matrix multiply (many input rows).

The input rows are rotated once (``ROTATE``: signs, then a normalized
Hadamard of block ``ROT``) into fp16 with per-512-column sums, then a GEMM
decodes each 128 x 32/64 weight tile into threadgroup fp16 and multiplies it:
M5 GPUs use the tensor unit (``GEMM_NAX``), others simdgroup 8x8 matrices
(``GEMM_SIMD``). The epilogue subtracts ``centre * sum(x~)``, applies the row
scale, the output Hadamard and the output signs. Small batches split K and the
last threadgroup of a tile sums the splits.

On M5 GPUs from ``EXPAND_ROWS`` rows (and non-NAX GPUs from
``EXPAND_ROWS_SIMD`` rows), the matrix is instead decoded once per
call into its input basis (``EXPAND``: centre, row scale, output Hadamard and
signs into fp16; ``UNROTATE``: input Hadamard and signs into bf16) and the
rows run through one MLX matmul, so no input rotation and no per-row-tile
decode remain.

``quantize`` and ``a8`` serve A8 prefill in the rotated basis with one scale
per 512 columns. ``GEMM_A8`` decodes short products in registers. Larger
products reuse the code bytes from ``EXPAND_BYTES`` across row tiles.
"""

from __future__ import annotations

import functools

import mlx.core as mx
import mlx.nn as nn

from ...utils.hardware import get_apple_gpu_generation
from ..nax import is_nax_available
from ..nax_tiles import NAX_TILE_HEADER
from . import codes
from .gemv import int_input

_ROTATE_INPUT = r"""
    constexpr int T = ROT / 16;
    constexpr int G = ROT / 512;
    threadgroup float xs[ROT];
    threadgroup float csum[T / 32][G];
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int m = int(threadgroup_position_in_grid.x);
    const int b = int(threadgroup_position_in_grid.y);
    const int rb = b * ROT;
    const device uint16_t* xm = (const device uint16_t*)x + size_t(m) * K + rb;
    device half* om = (device half*)y + size_t(m) * K + rb;
    float v[16];
    const device uint4* xp = (const device uint4*)(xm + tid * 16);
    const uint4 p0 = xp[0], p1 = xp[1];
    const uint pw[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
    const uint sbits = (isign[(rb + int(tid) * 16) >> 5] >> ((tid & 1u) * 16u)) & 0xFFFFu;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[2 * j] = as_type<float>((pw[j] & 0xFFFFu) << 16);
        v[2 * j + 1] = as_type<float>(pw[j] & 0xFFFF0000u);
    }
    #pragma unroll
    for (int j = 0; j < 16; ++j) v[j] = ((sbits >> j) & 1u) ? -v[j] : v[j];
    fwht16(v);
    #pragma unroll
    for (uint dl = 1; dl < 32u; dl <<= 1) {
        const bool up = (lane & dl) != 0u;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float t = simd_shuffle_xor(v[j], dl);
            v[j] = up ? t - v[j] : v[j] + t;
        }
    }
    #pragma unroll
    for (int j = 0; j < 16; ++j) xs[tid * 16 + j] = v[j];
"""

_ROTATE_SUM = r"""
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sc = rsqrt(float(ROT));
    float gs[G];
    #pragma unroll
    for (int g = 0; g < G; ++g) gs[g] = 0.0f;
    for (int p = int(tid); p < 512; p += T) {
        float o[G];
        #pragma unroll
        for (int g = 0; g < G; ++g) o[g] = xs[g * 512 + p];
        #pragma unroll
        for (int h = 1; h < G; h <<= 1) {
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                if ((g & h) == 0) {
                    const float a = o[g], c = o[g + h];
                    o[g] = a + c;
                    o[g + h] = a - c;
                }
            }
        }
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            const half hv = half(o[g] * sc);
            om[g * 512 + p] = hv;
            gs[g] += float(hv);
        }
    }
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        const float t = simd_sum(gs[g]);
        if (lane == 0) csum[sg][g] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(tid) < G) {
        float t = 0.0f;
        for (int q = 0; q < T / 32; ++q) t += csum[q][tid];
        xsumo[m * (K / 512) + rb / 512 + int(tid)] = t;
    }
"""

ROTATE = _ROTATE_INPUT + _ROTATE_SUM

ROTATE_SMALL = r"""
    constexpr int T = ROT / 16;
    const uint tid = thread_position_in_grid.x % T;
    const int block = int(thread_position_in_grid.x / T);
    const int m = block / (K / ROT), b = block % (K / ROT);
    const int rb = b * ROT;
    const device uint16_t* xm = (const device uint16_t*)x + size_t(m) * K + rb;
    device half* om = (device half*)y + size_t(m) * K + rb;
    float v[16];
    const device uint4* xp = (const device uint4*)(xm + tid * 16);
    const uint4 p0 = xp[0], p1 = xp[1];
    const uint pw[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
    const uint sbits = (isign[(rb + int(tid) * 16) >> 5] >> ((tid & 1u) * 16u)) & 0xFFFFu;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[2 * j] = as_type<float>((pw[j] & 0xFFFFu) << 16);
        v[2 * j + 1] = as_type<float>(pw[j] & 0xFFFF0000u);
    }
    #pragma unroll
    for (int j = 0; j < 16; ++j) v[j] = ((sbits >> j) & 1u) ? -v[j] : v[j];
    fwht16(v);
    #pragma unroll
    for (uint dl = 1; dl < uint(T); dl <<= 1) {
        const bool up = (tid & dl) != 0u;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float t = simd_shuffle_xor(v[j], dl);
            v[j] = up ? t - v[j] : v[j] + t;
        }
    }
    const float sc = rsqrt(float(ROT));
    float s = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const half hv = half(v[j] * sc);
        om[tid * 16 + j] = hv;
        s += float(hv);
    }
    #pragma unroll
    for (uint dl = 1; dl < uint(T); dl <<= 1) s += simd_shuffle_xor(s, dl);
    if (tid == 0) xsumo[m * (K / ROT) + b] = s;
"""

SPLIT_SUM = r"""
    if (S > 1) {
        threadgroup int* lastf = (threadgroup int*)(smem);
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        if (thread_position_in_threadgroup.x == 0) {
            const uint old = atomic_fetch_add_explicit((device atomic_uint*)scratch + tile, 1u, memory_order_relaxed);
            lastf[0] = old == uint(S - 1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!lastf[0]) return;
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        for (int rr = 0; rr < BM / 4; ++rr) {
            const int row = int(sgid) * (BM / 4) + rr;
            if (row >= MV) break;
            float4 a = float4(0.0f);
            for (int s2 = 0; s2 < S; ++s2)
                a += *(device coherent(device) float4*)(slp + size_t(s2) * (BM * BN) + row * BN + 4 * slid);
            device uint* o = (device uint*)(y + size_t(y_row + row) * N + y_col + 4 * slid);
            o[0] = f2bf(a.x) | (f2bf(a.y) << 16);
            o[1] = f2bf(a.z) | (f2bf(a.w) << 16);
        }
    }
"""

GEMM_NAX = (
    r"""
    using namespace omlx_nax;
    constexpr int BM = BMT, BN = 128, BK = 64, WM = BM / 16, WN = 4 / WM;
    constexpr int BKP = BK + 8;
    constexpr int SM = BM / WM, SN = BN / WN, SK = 32;
    constexpr int TM = SM / 16, TN = SN / 16, TK = SK / 16;
    constexpr int W4 = W / 4, NB = W4 - 4;
    #define BWORDG(tp, i, gw) (((const device uint*)((tp) + (4 + ((i) >> 2)) * (gw)))[(i) & 3])
    threadgroup float smem[BN * BKP / 2 > 32 * BN ? BN * BKP / 2 : 32 * BN];
    threadgroup half* Ws = (threadgroup half*)smem;
    threadgroup float* Cs = smem;

    const uint lid = thread_position_in_threadgroup.x;
    const uint sgid = simdgroup_index_in_threadgroup;
    const uint slid = thread_index_in_simdgroup;
    const int y_row = int(threadgroup_position_in_grid.y) * BM;
    const int y_col = int(threadgroup_position_in_grid.x) * BN;
    const int dtr = int(lid) >> 4, dtc = (int(lid) >> 2) & 3, dg = int(lid) & 3;
    const int R = y_col / 16 + dtr;
    const short tm = SM * (int(sgid) / WN), tn = SN * (int(sgid) % WN);
    const device half* xa = (const device half*)x + size_t(y_row + tm) * K;

    const int split = int(threadgroup_position_in_grid.z);
    const int kbeg = split * (K / S), kend = kbeg + K / S;
    const int MV = int(rows[0]) - y_row;
    NAXTile<float, TM, TN> Dtile;
    Dtile.clear();
    for (int k = kbeg; k < kend; k += BK) {
        const int C = k / 16 + dtc;
        const int gw = (REM > 0 && (C >> 5) == K / 512) ? REM : 32;
        const device uint4* tp = (const device uint4*)w + size_t(R) * (K / 16) * W4 + (C >> 5) * (W4 * 32) + (C & 31);
        const uint4 c = tp[dg * gw];
        const uint pv = NB > 0 ? BWORDG(tp, dg == 0 ? 4 * NB - 1 : NB * dg - 1, gw) : tp[((dg + 3) & 3) * gw].w;
        uint e[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) e[i] = i < NB ? BWORDG(tp, NB * dg + i, gw) : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        group_store(pv, c, e, Ws + (16 * dtr + 4 * dg) * BKP + 16 * dtc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tm >= MV) continue;
        OMLX_NAX_NO_UNROLL
        for (int kk1 = 0; kk1 < BK; kk1 += SK) {
            NAXTile<half, TM, TK> Atile;
            NAXTile<half, TN, TK> Btile;
            Atile.load(xa + k + kk1, K);
            Btile.template load<half, BKP, 1>(Ws + tn * BKP + kk1);
            tile_matmad_nax(Dtile, Atile, metal::bool_constant<false>{}, Btile, metal::bool_constant<true>{});
        }
    }

    const float cen = cf[0];
    const int tile = int(threadgroup_position_in_grid.y) * (N / BN) + int(threadgroup_position_in_grid.x);
    threadgroup float xsr_t[BM];
    if (int(thread_position_in_threadgroup.x) < BM) {
        float t = 0.0f;
        const device float* xp = xsum + size_t(y_row + int(thread_position_in_threadgroup.x)) * (K / XG);
        for (int bb = kbeg / XG; bb < kend / XG; ++bb) t += xp[bb];
        xsr_t[thread_position_in_threadgroup.x] = t * cen;
    }
    device float* scratch = (device float*)(y + size_t(threadgroups_per_grid.y) * BM * N);
    device float* slp = scratch + ((N / BN) * int(threadgroups_per_grid.y) + 3) / 4 * 4 + (size_t(tile) * S) * (BM * BN);
    for (int part = 0; part < WM && part * SM < MV; ++part) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(sgid) / WN == part) {
            OMLX_NAX_UNROLL
            for (short i = 0; i < TM; ++i) {
                OMLX_NAX_UNROLL
                for (short j = 0; j < TN; ++j) {
                    const thread auto& fr = Dtile.frag_at(i, j);
                    OMLX_NAX_UNROLL
                    for (short e = 0; e < 8; ++e) {
                        const short2 sc = BaseNAXFrag::get_coord();
                        const int r = i * 16 + sc.y + (e >> 2) * 8, cc = tn + j * 16 + sc.x + (e & 3);
                        Cs[r * BN + cc] = (fr[e] - xsr_t[tm + r]) * rs[y_col + cc];
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint sb = (osign[(y_col >> 5) + (slid >> 3)] >> ((4 * slid) & 31)) & 15u;
        for (int rr = 0; rr < SM / 4; ++rr) {
            const int r = int(sgid) * (SM / 4) + rr;
            const float4 v = *(threadgroup float4*)(Cs + r * BN + 4 * slid);
            float z[4] = {v.x, v.y, v.z, v.w};
            fwht128_simd(z, slid);
            #pragma unroll
            for (int q = 0; q < 4; ++q) z[q] = ((sb >> q) & 1u) ? -z[q] : z[q];
            const int row = part * SM + r;
            if (S > 1) {
                device coherent(device) float4* sc4 = (device coherent(device) float4*)(slp + size_t(split) * (BM * BN) + row * BN + 4 * slid);
                *sc4 = float4(z[0], z[1], z[2], z[3]);
            } else {
                device uint* o = (device uint*)(y + size_t(y_row + row) * N + y_col + 4 * slid);
                o[0] = f2bf(z[0]) | (f2bf(z[1]) << 16);
                o[1] = f2bf(z[2]) | (f2bf(z[3]) << 16);
            }
        }
    }
"""
    + SPLIT_SUM
)

GEMM_SIMD = (
    r"""
    constexpr int BM = 32, BN = 128, BK = 32;
    constexpr int BKP = BK + 8;
    constexpr int W4 = W / 4, NB = W4 - 4;
    #define BWORDG(tp, i, gw) (((const device uint*)((tp) + (4 + ((i) >> 2)) * (gw)))[(i) & 3])
    threadgroup float smem[32 * BN];
    threadgroup half* Ws = (threadgroup half*)smem;
    threadgroup half* As = Ws + BN * BKP;
    threadgroup float* Cs = smem;
    threadgroup float xsr_t[BM];

    const uint lid = thread_position_in_threadgroup.x;
    const uint sgid = simdgroup_index_in_threadgroup;
    const uint slid = thread_index_in_simdgroup;
    const int y_row = int(threadgroup_position_in_grid.y) * BM;
    const int y_col = int(threadgroup_position_in_grid.x) * BN;
    const int split = int(threadgroup_position_in_grid.z);
    const int kbeg = split * (K / S), kend = kbeg + K / S;
    const int MV = int(rows[0]) - y_row;
    const int dh = int(sgid) >> 1;
    const int item = (int(sgid) & 1) * 32 + int(slid);
    const int dtr = item >> 3, dtc = (item >> 2) & 1, dg = item & 3;
    const int R = y_col / 16 + dtr;
    const int tn = 32 * int(sgid);
    const int ar = int(lid) >> 2, ac = (int(lid) & 3) * 8;
    const device half* xg = (const device half*)x + size_t(y_row + ar) * K + ac;

    simdgroup_float8x8 Cf[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) Cf[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (int k = kbeg; k < kend; k += BK) {
        const int C = k / 16 + dtc;
        const int gw = (REM > 0 && (C >> 5) == K / 512) ? REM : 32;
        const device uint4* tp = (const device uint4*)w + size_t(R) * (K / 16) * W4 + (C >> 5) * (W4 * 32) + (C & 31);
        const uint4 c = tp[dg * gw];
        const uint pv = NB > 0 ? BWORDG(tp, dg == 0 ? 4 * NB - 1 : NB * dg - 1, gw) : tp[((dg + 3) & 3) * gw].w;
        uint e[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) e[i] = i < NB ? BWORDG(tp, NB * dg + i, gw) : 0u;
        const uint4 av = *(const device uint4*)(xg + k);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        group_store(dh, pv, c, e, Ws + (16 * dtr + 4 * dg + 2 * dh) * BKP + 16 * dtc);
        *(threadgroup uint4*)(As + ar * BKP + ac) = av;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 8) {
            simdgroup_half8x8 Af[4];
            simdgroup_half8x8 Bf[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) simdgroup_load(Af[i], As + (i * 8) * BKP + kk, BKP);
            #pragma unroll
            for (int j = 0; j < 4; ++j) simdgroup_load(Bf[j], Ws + (tn + j * 8) * BKP + kk, BKP, ulong2(0, 0), true);
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) simdgroup_multiply_accumulate(Cf[i][j], Af[i], Bf[j], Cf[i][j]);
        }
    }

    const float cen = cf[0];
    const int tile = int(threadgroup_position_in_grid.y) * (N / BN) + int(threadgroup_position_in_grid.x);
    if (int(lid) < BM) {
        float t = 0.0f;
        const device float* xp = xsum + size_t(y_row + int(lid)) * (K / XG);
        for (int bb = kbeg / XG; bb < kend / XG; ++bb) t += xp[bb];
        xsr_t[lid] = t * cen;
    }
    device float* scratch = (device float*)(y + size_t(threadgroups_per_grid.y) * BM * N);
    device float* slp = scratch + ((N / BN) * int(threadgroups_per_grid.y) + 3) / 4 * 4 + (size_t(tile) * S) * (BM * BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) simdgroup_store(Cf[i][j], Cs + (i * 8) * BN + tn + j * 8, BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint sb = (osign[(y_col >> 5) + (slid >> 3)] >> ((4 * slid) & 31)) & 15u;
    for (int rr = 0; rr < 8; ++rr) {
        const int row = int(sgid) * 8 + rr;
        if (row >= MV) break;
        const float4 v = *(threadgroup float4*)(Cs + row * BN + 4 * slid);
        const float xr = xsr_t[row];
        float z[4] = {(v.x - xr) * rs[y_col + 4 * slid], (v.y - xr) * rs[y_col + 4 * slid + 1],
                      (v.z - xr) * rs[y_col + 4 * slid + 2], (v.w - xr) * rs[y_col + 4 * slid + 3]};
        fwht128_simd(z, slid);
        #pragma unroll
        for (int q = 0; q < 4; ++q) z[q] = ((sb >> q) & 1u) ? -z[q] : z[q];
        if (S > 1) {
            device coherent(device) float4* sc4 = (device coherent(device) float4*)(slp + size_t(split) * (BM * BN) + row * BN + 4 * slid);
            *sc4 = float4(z[0], z[1], z[2], z[3]);
        } else {
            device uint* o = (device uint*)(y + size_t(y_row + row) * N + y_col + 4 * slid);
            o[0] = f2bf(z[0]) | (f2bf(z[1]) << 16);
            o[1] = f2bf(z[2]) | (f2bf(z[3]) << 16);
        }
    }
"""
    + SPLIT_SUM
)

EXPAND = r"""
    constexpr int BN = 128, BK = 64, BKP = BK + 8;
    constexpr int W4 = W / 4, NB = W4 - 4;
    #define BWORDG(tp, i, gw) (((const device uint*)((tp) + (4 + ((i) >> 2)) * (gw)))[(i) & 3])
    threadgroup half Ws[BN * BKP];
    const uint lid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int y_col = int(threadgroup_position_in_grid.y) * BN;
    const int k = int(threadgroup_position_in_grid.z) * BK;
    const int dtr = int(lid) >> 4, dtc = (int(lid) >> 2) & 3, dg = int(lid) & 3;
    const int R = y_col / 16 + dtr;
    const int C = k / 16 + dtc;
    const int gw = (REM > 0 && (C >> 5) == K / 512) ? REM : 32;
    const device uint4* tp = (const device uint4*)w + size_t(R) * (K / 16) * W4 + (C >> 5) * (W4 * 32) + (C & 31);
    const uint4 c = tp[dg * gw];
    const uint pv = NB > 0 ? BWORDG(tp, dg == 0 ? 4 * NB - 1 : NB * dg - 1, gw) : tp[((dg + 3) & 3) * gw].w;
    uint e[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) e[i] = i < NB ? BWORDG(tp, NB * dg + i, gw) : 0u;
    group_store(pv, c, e, Ws + (16 * dtr + 4 * dg) * BKP + 16 * dtc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int n0 = y_col + 4 * int(lane);
    const float r4[4] = {rs[n0], rs[n0 + 1], rs[n0 + 2], rs[n0 + 3]};
    const uint sb = (osign[(y_col >> 5) + (lane >> 3)] >> ((4 * lane) & 31)) & 15u;
    float z[16][4];
    #pragma unroll
    for (int cc = 0; cc < 16; ++cc) {
        const int col = int(sg) * 16 + cc;
        #pragma unroll
        for (int q = 0; q < 4; ++q) z[cc][q] = (float(Ws[(4 * int(lane) + q) * BKP + col]) - CENTRE) * r4[q];
        fwht128_simd(z[cc], lane);
        #pragma unroll
        for (int q = 0; q < 4; ++q) z[cc][q] = ((sb >> q) & 1u) ? -z[cc][q] : z[cc][q];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (int cc = 0; cc < 16; ++cc)
        #pragma unroll
        for (int q = 0; q < 4; ++q) Ws[(4 * int(lane) + q) * BKP + int(sg) * 16 + cc] = half(z[cc][q]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const threadgroup uint4* src = (const threadgroup uint4*)(Ws + int(lid) * BKP);
    device uint4* dst = (device uint4*)(y + size_t(y_col + int(lid)) * K + k);
    #pragma unroll
    for (int j = 0; j < BK / 8; ++j) dst[j] = src[j];
"""

UNROTATE = r"""
    constexpr int T = ROT / 16;
    constexpr int G = ROT / 512;
    threadgroup float xs[ROT];
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const int n = int(threadgroup_position_in_grid.x);
    const int rb = int(threadgroup_position_in_grid.y) * ROT;
    const device half4* xp = (const device half4*)(x + size_t(n) * K + rb + tid * 16);
    float v[16];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const half4 hv = xp[j];
        v[4 * j] = hv.x;
        v[4 * j + 1] = hv.y;
        v[4 * j + 2] = hv.z;
        v[4 * j + 3] = hv.w;
    }
    fwht16(v);
    #pragma unroll
    for (uint dl = 1; dl < 32u; dl <<= 1) {
        const bool up = (lane & dl) != 0u;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float t = simd_shuffle_xor(v[j], dl);
            v[j] = up ? t - v[j] : v[j] + t;
        }
    }
    #pragma unroll
    for (int j = 0; j < 16; ++j) xs[tid * 16 + j] = v[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sc = rsqrt(float(ROT));
    device bfloat* om = y + size_t(n) * K + rb;
    for (int p = int(tid); p < 512; p += T) {
        float o[G];
        #pragma unroll
        for (int g = 0; g < G; ++g) o[g] = xs[g * 512 + p];
        #pragma unroll
        for (int h = 1; h < G; h <<= 1) {
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                if ((g & h) == 0) {
                    const float a = o[g], c = o[g + h];
                    o[g] = a + c;
                    o[g + h] = a - c;
                }
            }
        }
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            const int col = rb + g * 512 + p;
            om[g * 512 + p] = bfloat(((isign[col >> 5] >> (col & 31)) & 1u) ? -o[g] * sc : o[g] * sc);
        }
    }
"""

UNROTATE_SMALL = r"""
    constexpr int T = ROT / 16;
    const uint tid = thread_position_in_grid.x % T;
    const int block = int(thread_position_in_grid.x / T);
    const int n = block / (K / ROT), rb = block % (K / ROT) * ROT;
    const device half4* xp = (const device half4*)(x + size_t(n) * K + rb + tid * 16);
    float v[16];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const half4 hv = xp[j];
        v[4 * j] = hv.x;
        v[4 * j + 1] = hv.y;
        v[4 * j + 2] = hv.z;
        v[4 * j + 3] = hv.w;
    }
    fwht16(v);
    #pragma unroll
    for (uint dl = 1; dl < uint(T); dl <<= 1) {
        const bool up = (tid & dl) != 0u;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float t = simd_shuffle_xor(v[j], dl);
            v[j] = up ? t - v[j] : v[j] + t;
        }
    }
    const float sc = rsqrt(float(ROT));
    const uint sbits = (isign[(rb + int(tid) * 16) >> 5] >> ((tid & 1u) * 16u)) & 0xFFFFu;
    device bfloat* om = y + size_t(n) * K + rb + tid * 16;
    #pragma unroll
    for (int j = 0; j < 16; ++j) om[j] = bfloat(((sbits >> j) & 1u) ? -v[j] * sc : v[j] * sc);
"""

_BYTE_GROUP = r"""
    uint quads[16];
    constexpr int W4 = W / 4, NB = W4 - 4;
    #define BWORDG(tp, i, gw) (((const device uint*)((tp) + (4 + ((i) >> 2)) * (gw)))[(i) & 3])
    const device uint4* tp = (const device uint4*)w + size_t(R) * (K / 16) * W4 + (C >> 5) * (W4 * 32) + (C & 31);
    const uint4 c = tp[dg * 32];
    const uint pv = NB > 0 ? BWORDG(tp, dg == 0 ? 4 * NB - 1 : NB * dg - 1, 32) : tp[((dg + 3) & 3) * 32].w;
    uint e[8];
    if constexpr (NB == 6) {
        const int offset = 4 + (NB * dg) / 4;
        const uint4 a = tp[offset * 32], b = tp[(offset + 1) * 32];
        const uint4 u = (dg & 1) ? uint4(a.zw, b.xy) : a;
        const uint2 v = (dg & 1) ? b.zw : b.xy;
        for (int i = 0; i < 4; ++i) e[i] = u[i];
        e[4] = v.x; e[5] = v.y;
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) e[i] = i < NB ? BWORDG(tp, NB * dg + i, 32) : 0u;
    }
STORE
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        o[t * STRIDE] = uint4(quads[t], quads[t + 4], quads[t + 8], quads[t + 12]);
    }
"""

EXPAND_BYTES = r"""
    const int R = int(thread_position_in_grid.y);
    const int C = int(thread_position_in_grid.x) >> 2, dg = int(thread_position_in_grid.x) & 3;
    const int lane = ((R & 1) * 4 + dg) * 4 + (C & 3);
    device uint4* o = (device uint4*)(y + size_t(R / 2) * 32 * K) + (C / 4) * 128 + lane;
    constexpr int STRIDE = 32;
"""

_NORM = r"""
        float ss = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) ss += float(y[i]) * float(y[i]);
        const float inv = metal::precise::rsqrt(simd_sum(ss) / 128.0f + float(eps));
        const bfloat4 w = *(const device bfloat4*)(norm_w + lane * 4);
        y = w * bfloat4(float4(y) * inv);
"""

_GATE = r"""
        const ushort4 ids = *(const device ushort4*)(gate + at);
        #pragma unroll
        for (int i = 0; i < 4; ++i) y[i] = bfloat(float(y[i]) * float(silu[ids[i]]));
"""

_ROTATE_512 = r"""
    constexpr int G = (ROT + 511) / 512, T = 32 * G;
    threadgroup float xs[ROT];
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const int m = int(pos.x);
    const int b = int(pos.y) * G + int(sg);
    float v[16];
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const int col = b * 512 + h * 128 + int(lane) * 4;
        const size_t at = size_t(m) * K + col;
        const uint bits = isign[col / 32] >> (col % 32);
        bfloat4 y = *(const device bfloat4*)(x + at);
        ACTIVATE
        float u[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) u[i] = ((bits >> i) & 1u) ? -float(y[i]) : float(y[i]);
        fwht128_simd<ROT>(u, lane);
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[h * 4 + i] = u[i];
    }
    #pragma unroll
    for (int h = 4; h < 16 && h * 32 < ROT; h <<= 1) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            if ((i & h) == 0) {
                const float a = v[i], c = v[i + h];
                v[i] = a + c;
                v[i + h] = a - c;
            }
        }
    }
"""

_GATED_ROTATE = (
    "    const uint2 pos = threadgroup_position_in_grid.yx;\n"
    + _ROTATE_512.replace("ACTIVATE", _GATE)
    + r"""
    #pragma unroll
    for (int j = 0; j < 16; ++j) xs[sg * 512 + (j / 4) * 128 + lane * 4 + j % 4] = v[j];
    const int rb = int(pos.y) * ROT;
    device half* om = y + size_t(m) * K + rb;
    threadgroup float csum[T / 32][G];
"""
    + _ROTATE_SUM
)

_QUANTIZE_PACKED = (
    "    const uint2 pos = threadgroup_position_in_grid.xy;\n"
    + _ROTATE_512
    + r"""
    #pragma unroll
    for (int h = 1; h < G; h <<= 1) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) xs[i * T + tid] = v[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float t = xs[i * T + (tid ^ (h * 32))];
            v[i] = (sg & h) ? t - v[i] : v[i] + t;
        }
        if (2 * h < G) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    half4 values[4];
    half top = 0.0h;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 z = float4(v[4*i], v[4*i+1], v[4*i+2], v[4*i+3]);
        values[i] = half4(z * rsqrt(float(ROT)));
        const half4 a = abs(values[i]);
        top = max(top, max(max(a.x, a.y), max(a.z, a.w)));
    }
    const float scale = max(float(simd_max(top)), 1e-8f) / 127.0f;
    int sum = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int4 c = int4(rint(float4(values[i]) / scale));
        sum += c.x + c.y + c.z + c.w;
        // Each NAX lane reads four rows eight apart for the same four K columns.
        const int g = b * 8 + i * 2 + lane / 16;
        const int frag = (lane % 4) * 32 + (m % 8) * 4 + (lane / 4) % 4;
        const size_t dst = size_t(m / BM) * BM * K + g * BM * 64 + frag * 16 + (m % BM / 8) * 4;
        *(device char4*)(q + dst) = char4(c);
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        qs[m * (K / 512) + b] = scale;
        qsum[m * (K / 512) + b] = scale * float(sum);
    }
"""
)

QUANTIZE = r"""
    constexpr int V = G / 128;
    const uint lane = thread_index_in_simdgroup;
    const size_t group = thread_position_in_grid.x / 32;
    const device half4* p = (const device half4*)x + (group * 32 + lane) * V;
    half4 v[V];
    half top = 0.0h;
    #pragma unroll
    for (int i = 0; i < V; ++i) {
        v[i] = p[i];
        const half4 a = abs(v[i]);
        top = max(top, max(max(a.x, a.y), max(a.z, a.w)));
    }
    const float scale = max(float(simd_max(top)), 1e-8f) / 127.0f;
    device char4* o = (device char4*)q + (group * 32 + lane) * V;
    int sum = 0;
    #pragma unroll
    for (int i = 0; i < V; ++i) {
        const int4 c = int4(rint(float4(v[i]) / scale));
        sum += c.x + c.y + c.z + c.w;
        o[i] = char4(c);
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        qs[group] = scale;
        qsum[group] = scale * float(sum);
    }
"""

GEMM_A8 = r"""
    using namespace omlx_nax;
    constexpr int BN = 128, G = K / 512;
    threadgroup float Cs[BM * BN];
    threadgroup float xsr_t[BM];
    const uint lid = thread_position_in_threadgroup.x;
    const uint slid = thread_index_in_simdgroup;
    const int sgid = int(simdgroup_index_in_threadgroup);
    const int y_row = int(threadgroup_position_in_grid.y) * BM;
    const int y_col = int(threadgroup_position_in_grid.x) * BN;
    const short2 sc = BaseNAXFrag::get_coord();
    const device int8_t* xp = x + size_t(y_row) * K + sc.y * 64 + 4 * sc.x;
    const int base = y_col + 32 * sgid;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ct_a = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_b = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    using CA = metal::remove_addrspace_t<decltype(ct_a)>;
    using CB = metal::remove_addrspace_t<decltype(ct_b)>;
    auto acc0 = op.template get_destination_cooperative_tensor<CA, CB, int32_t>();
    auto acc1 = op.template get_destination_cooperative_tensor<CA, CB, int32_t>();
    float cf[2][16];
    OMLX_NAX_UNROLL
    for (int i = 0; i < 16; ++i) { cf[0][i] = 0.0f; cf[1][i] = 0.0f; }
    for (int b = 0; b < G; ++b) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 16; ++i) { acc0[i] = 0; acc1[i] = 0; }
        UNROLL_GROUPS
        for (int g = 8 * b; g < 8 * b + 8; ++g) {
            uint4 o[4];
            if constexpr (DIRECT) {
                constexpr int STRIDE = 1;
                const int R = (base >> 4) + (sc.y >> 2);
                const int C = 4 * g + (sc.x >> 2), dg = sc.y & 3;
                LOAD_GROUP
            } else {
                const int lane = 4 * sc.y + (sc.x >> 2);
                const device uint4* wp = (const device uint4*)w + size_t(base) * (K / 16) + g * 128 + lane;
                OMLX_NAX_UNROLL
                for (int t = 0; t < 4; ++t) o[t] = wp[t * 32];
            }
            OMLX_NAX_UNROLL
            for (int t = 0; t < 4; ++t) {
                OMLX_NAX_UNROLL
                for (int q = 0; q < 4; ++q) {
                    const char4 v = as_type<char4>(o[t][q]);
                    ct_b[4 * q] = v.x; ct_b[4 * q + 1] = v.y; ct_b[4 * q + 2] = v.z; ct_b[4 * q + 3] = v.w;
                }
                OMLX_NAX_UNROLL
                for (int h = 0; h < 2; ++h) {
                    OMLX_NAX_UNROLL
                    for (int q = 0; q < 2; ++q) {
                        const char4 v = as_type<char4>(((const device uint*)(xp + (BM * g + 8 * t) * 64))[2 * h + q]);
                        ct_a[4 * q] = v.x; ct_a[4 * q + 1] = v.y; ct_a[4 * q + 2] = v.z; ct_a[4 * q + 3] = v.w;
                    }
                    if (h == 0) op.run(ct_a, ct_b, acc0); else op.run(ct_a, ct_b, acc1);
                }
            }
        }
        float s[4];
        OMLX_NAX_UNROLL
        for (int q = 0; q < 4; ++q) s[q] = xs[size_t(y_row + sc.y + 8 * q) * G + b];
        OMLX_NAX_UNROLL
        for (int i = 0; i < 16; ++i) {
            cf[0][i] = fma(float(acc0[i]), s[(i & 7) >> 2], cf[0][i]);
            cf[1][i] = fma(float(acc1[i]), s[2 + ((i & 7) >> 2)], cf[1][i]);
        }
    }
    if (int(lid) < BM) {
        float t = 0.0f;
        for (int b = 0; b < G; ++b) t += xsum[size_t(y_row + int(lid)) * G + b];
        xsr_t[lid] = t * CENTRE;
    }
    OMLX_NAX_UNROLL
    for (int i = 0; i < 32; ++i) {
        const int row = 16 * (i >> 4) + sc.y + 8 * ((i & 7) >> 2);
        const int j = 16 * ((i & 15) >> 3) + sc.x + (i & 3);
        Cs[row * BN + 32 * sgid + j] = cf[i >> 4][i & 15];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint sb = (osign[(y_col >> 5) + (slid >> 3)] >> ((4 * slid) & 31)) & 15u;
    const float4 scales = *(const device float4*)(rs + y_col + 4 * slid);
    for (int row = sgid; row < BM; row += 4) {
        // Each Trellis group decodes four adjacent rows, while NAX places them eight columns apart.
        const int col = (slid / 8) * 32 + slid % 8;
        float z[4];
        OMLX_NAX_UNROLL
        for (int i = 0; i < 4; ++i) z[i] = (Cs[row * BN + col + 8 * i] - xsr_t[row]) * scales[i];
        fwht128_simd(z, slid);
        OMLX_NAX_UNROLL
        for (int q = 0; q < 4; ++q) z[q] = ((sb >> q) & 1u) ? -z[q] : z[q];
        device uint* o = (device uint*)(y + size_t(y_row + row) * N + y_col + 4 * slid);
        o[0] = f2bf(z[0]) | (f2bf(z[1]) << 16);
        o[1] = f2bf(z[2]) | (f2bf(z[3]) << 16);
    }
"""

_KERNELS: dict = {}


def rotate_kernel(small: bool, gated: bool = False):
    key = "rotate_gate" if gated else "rotate_small" if small else "rotate"
    if key not in _KERNELS:
        _KERNELS[key] = mx.fast.metal_kernel(
            name=f"omlx_trellis_{key}",
            input_names=["x", "isign"] + (["gate", "silu"] if gated else []),
            output_names=["y", "xsumo"],
            header=codes.HELPERS,
            source=_GATED_ROTATE if gated else ROTATE_SMALL if small else ROTATE,
        )
    return _KERNELS[key]


def rotation_launch(rows: int, k: int, rot: int) -> dict:
    """The threads that rotate ``rows`` rows of ``k`` columns in blocks of ``rot``."""
    if rot < 512:
        return dict(grid=(rows * k // 16, 1, 1), threadgroup=(256, 1, 1))
    return dict(grid=(rows * (rot // 16), k // rot, 1), threadgroup=(rot // 16, 1, 1))


def _expand_kernel(code: str):
    key = ("expand", code)
    if key not in _KERNELS:
        _KERNELS[key] = mx.fast.metal_kernel(
            name=f"omlx_trellis_expand_{code}",
            input_names=["w", "rs", "osign"],
            output_names=["y"],
            header=codes.HELPERS + codes.group_to_threadgroup(code, 72, halves=False),
            source=EXPAND.replace(
                "CENTRE", f"{codes.threadgroup_centre(code, halves=False)!r}f"
            ),
        )
    return _KERNELS[key]


def _unrotate_kernel(small: bool):
    key = ("unrotate", small)
    if key not in _KERNELS:
        _KERNELS[key] = mx.fast.metal_kernel(
            name=f"omlx_trellis_unrotate{'_small' if small else ''}",
            input_names=["x", "isign"],
            output_names=["y"],
            header=codes.HELPERS,
            source=UNROTATE_SMALL if small else UNROTATE,
        )
    return _KERNELS[key]


def _gemm_kernel(code: str, nax: bool):
    key = ("gemm", code, nax)
    if key not in _KERNELS:
        if nax:
            header = (
                NAX_TILE_HEADER
                + codes.HELPERS
                + codes.group_to_threadgroup(code, 72, halves=False)
            )
        else:
            header = codes.HELPERS + codes.group_to_threadgroup(code, 40, halves=True)
        _KERNELS[key] = mx.fast.metal_kernel(
            name=f"omlx_trellis_gemm_{code}_{'nax' if nax else 'simd'}",
            input_names=[
                "w",
                "x",
                "xsum",
                "rs",
                "osign",
                "cf",
                "rows",
            ],
            output_names=["y"],
            header=header,
            source=GEMM_NAX if nax else GEMM_SIMD,
        )
    return _KERNELS[key]


def _byte_group(code: str) -> str:
    stores = "\n".join(
        f"    {{ {codes.quad_d(code, i)} quads[{i}] = d ^ 0x80808080u; }}"
        for i in range(16)
    )
    return _BYTE_GROUP.replace("STORE", stores)


def _bytes_kernel(code: str):
    key = ("bytes", code)
    if key not in _KERNELS:
        _KERNELS[key] = mx.fast.metal_kernel(
            name=f"omlx_trellis_bytes_{code}",
            input_names=["w"],
            output_names=["y"],
            source=EXPAND_BYTES + _byte_group(code),
        )
    return _KERNELS[key]


def quantize_rows(x: mx.array, group: int) -> tuple[mx.array, mx.array, mx.array]:
    """fp16 rows [M, K] as int8, with a scale and a scaled sum per ``group`` columns."""
    if "quantize" not in _KERNELS:
        _KERNELS["quantize"] = mx.fast.metal_kernel(
            name="omlx_trellis_quantize_rows",
            input_names=["x"],
            output_names=["q", "qs", "qsum"],
            source=QUANTIZE,
        )
    m, k = x.shape
    return _KERNELS["quantize"](
        inputs=[x],
        template=[("G", group)],
        grid=(x.size // group * 32, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(m, k), (m, k // group), (m, k // group)],
        output_dtypes=[mx.int8, mx.float32, mx.float32],
    )


@functools.cache
def _silu_table(normalized: bool) -> mx.array:
    # MLX computes the GDN gate in fp32, but rounds the MLP gate to bf16.
    gate = mx.arange(65536, dtype=mx.uint16).view(mx.bfloat16)
    silu = nn.silu(gate.astype(mx.float32) if normalized else gate)
    mx.eval(silu)
    return silu


@functools.cache
def _quantize_kernel(gated: bool, normalized: bool):
    names = ["x", "isign"]
    activation = ""
    if gated:
        names.extend(["gate", "silu"])
        if normalized:
            names.extend(["norm_w", "eps"])
            activation = _NORM
        activation += _GATE
    return mx.fast.metal_kernel(
        name=f"omlx_trellis_quantize_{len(names)}",
        input_names=names,
        output_names=["q", "qs", "qsum"],
        header=codes.HELPERS,
        source=_QUANTIZE_PACKED.replace("ACTIVATE", activation),
    )


def _a8_kernel(code: str, direct: bool):
    key = ("a8", code, direct)
    if key not in _KERNELS:
        source = GEMM_A8.replace("LOAD_GROUP", _byte_group(code) if direct else "")
        source = source.replace(
            "UNROLL_GROUPS", "" if direct else "#pragma clang loop unroll_count(2)"
        )
        _KERNELS[key] = mx.fast.metal_kernel(
            name=f"omlx_trellis_gemm_a8_{code}{'_direct' if direct else ''}",
            input_names=["w", "x", "xs", "xsum", "rs", "osign"],
            output_names=["y"],
            header=NAX_TILE_HEADER + codes.HELPERS,
            source=source.replace("CENTRE", f"({codes.CENTRE[code] - 128.0!r}f)"),
        )
    return _KERNELS[key]


EXPAND_ROWS = 4096
EXPAND_ROWS_SIMD = 1536
_M3_GENERATION = 15
A8_ROWS = 256
_A8_BM = 32
_A8_DIRECT_ROWS = 640


@functools.cache
def _splits(k: int, tiles: int) -> int:
    if k % 512:
        return 1
    chunks = k // 512
    best = 1
    for sp in range(1, chunks + 1):
        if chunks % sp:
            continue
        if k // sp < 1024 and tiles * best >= 256:
            break
        best = sp
        if tiles * sp >= 1024:
            break
    return best


class DensePrefill:
    """``x [M, K] bf16 -> y [M, N] bf16`` for any M through one trellis matrix."""

    def __init__(self, code, n, k, words, rs, isign, osign, rot_in):
        self.code, self.n, self.k, self.rot_in = code, n, k, rot_in
        self.nax = is_nax_available()
        self.words, self.rs, self.isign, self.osign = words, rs, isign, osign
        self.cf = mx.array(
            [codes.threadgroup_centre(code, halves=not self.nax)], dtype=mx.float32
        )

    def expands(self, m: int) -> bool:
        """Whether ``m`` rows run as one bf16 matmul on the decoded matrix."""
        if self.nax:
            return m >= EXPAND_ROWS
        # Metal: M3 GPUs run GEMM_SIMD as fast as the matmul, so a tall matrix does not repay its decode.
        tall = get_apple_gpu_generation() == _M3_GENERATION and self.n > 2 * m
        return m >= EXPAND_ROWS_SIMD and not tall

    def weight(self) -> mx.array:
        """The matrix in the input basis, ``[N, K]`` bf16, decoded for one call."""
        (t,) = _expand_kernel(self.code)(
            inputs=[self.words, self.rs, self.osign],
            template=[
                ("K", self.k),
                ("W", codes.SPEC[self.code]["W"]),
                ("REM", self.k // 16 % 32),
            ],
            grid=(128, self.n // 128, self.k // 64),
            threadgroup=(128, 1, 1),
            output_shapes=[(self.n, self.k)],
            output_dtypes=[mx.float16],
        )
        ro = self.rot_in
        (w,) = _unrotate_kernel(ro < 512)(
            inputs=[t, self.isign],
            template=[("K", self.k), ("ROT", ro)],
            **rotation_launch(self.n, self.k, ro),
            output_shapes=[(self.n, self.k)],
            output_dtypes=[mx.bfloat16],
        )
        return w

    def takes_a8(self, m: int) -> bool:
        """Whether ``m`` rows run faster as int8 on the matrix decoded to bytes.

        ``t6`` stays on fp16: int8 rows add a quarter to its rounding error."""
        return self.nax and m >= A8_ROWS and self.k % 512 == 0 and self.code != "t6"

    def quantize(
        self, x: mx.array, gate: mx.array | None = None, norm: nn.Module | None = None
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Pack rotated A8 tiles, optionally applying the MLP or normalized GDN gate."""
        m = x.shape[0]
        mp = (m + _A8_BM - 1) // _A8_BM * _A8_BM
        g = self.k // 512
        kernel = _quantize_kernel(gate is not None, norm is not None)
        inputs = [x, self.isign]
        if gate is not None:
            inputs.extend([gate, _silu_table(norm is not None)])
        if norm is not None:
            inputs.extend([norm.weight, mx.array(norm.eps, dtype=mx.float32)])
        block = max(512, self.rot_in)
        threads = block // 16
        return kernel(
            inputs=inputs,
            template=[("K", self.k), ("BM", _A8_BM), ("ROT", self.rot_in)],
            grid=(m * threads, self.k // block, 1),
            threadgroup=(threads, 1, 1),
            output_shapes=[(mp, self.k), (mp, g), (mp, g)],
            output_dtypes=[mx.int8, mx.float32, mx.float32],
        )

    def a8(self, m: int, quantized: tuple[mx.array, mx.array, mx.array]) -> mx.array:
        """Multiply the ``m`` rows ``quantize`` packed by the trellis matrix."""
        mp = quantized[0].shape[0]
        direct = mp <= _A8_DIRECT_ROWS
        dims = [("K", self.k), ("W", codes.SPEC[self.code]["W"])]
        w = self.words
        if not direct:
            (w,) = _bytes_kernel(self.code)(
                inputs=[w],
                template=dims,
                grid=(self.k // 4, self.n // 16, 1),
                threadgroup=(32, 8, 1),
                output_shapes=[(self.n, self.k)],
                output_dtypes=[mx.int8],
            )
        (y,) = _a8_kernel(self.code, direct)(
            inputs=[w, *quantized, self.rs, self.osign],
            template=[*dims, ("N", self.n), ("BM", _A8_BM), ("DIRECT", direct)],
            grid=(self.n, mp // _A8_BM, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(mp, self.n)],
            output_dtypes=[mx.bfloat16],
        )
        return y[:m]

    def _bm(self, m: int) -> int:
        if not self.nax:
            return 32
        return 16 if m <= 16 else 32 if m <= 32 else 64

    def rotate(
        self, x: mx.array, gate: mx.array | None = None
    ) -> tuple[mx.array, mx.array]:
        """``x~`` and its per-512-column sums, padded to whole row tiles."""
        m, ro = x.shape[0], self.rot_in
        bm = self._bm(m)
        mp = (m + bm - 1) // bm * bm
        if gate is None:
            inputs = [x.view(mx.uint16), self.isign]
            launch = rotation_launch(m, self.k, ro)
        else:
            inputs = [x, self.isign, gate, _silu_table(False)]
            launch = dict(grid=(self.k // 16, m, 1), threadgroup=(ro // 16, 1, 1))
        return rotate_kernel(ro < 512, gate is not None)(
            inputs=inputs,
            template=[("K", self.k), ("ROT", ro)],
            **launch,
            output_shapes=[(mp, self.k), (mp * (self.k // min(ro, 512)),)],
            output_dtypes=[mx.float16, mx.float32],
        )

    def __call__(self, x: mx.array, rotated=None) -> mx.array:
        m = x.shape[0]
        xr, xs = self.rotate(x) if rotated is None else rotated
        mp, bm = xr.shape[0], self._bm(m)
        tiles = (mp // bm) * (self.n // 128)
        s = _splits(self.k, tiles)
        floats = (tiles + 3) // 4 * 4 + tiles * s * bm * 128 if s > 1 else 0
        (y,) = _gemm_kernel(self.code, self.nax)(
            inputs=[
                self.words,
                xr,
                xs,
                self.rs,
                self.osign,
                self.cf,
                int_input(m),
            ],
            template=[
                ("N", self.n),
                ("K", self.k),
                ("W", codes.SPEC[self.code]["W"]),
                ("S", s),
                ("BMT", bm),
                ("REM", self.k // 16 % 32),
                ("XG", min(self.rot_in, 512)),
            ],
            grid=(self.n // 128 * 128, mp // bm, s),
            threadgroup=(128, 1, 1),
            output_shapes=[(mp + (2 * floats + self.n - 1) // self.n, self.n)],
            output_dtypes=[mx.bfloat16],
            init_value=0 if floats else None,
        )
        return y[:m]
