# SPDX-License-Identifier: Apache-2.0
"""Trellis routed-expert MoE blocks (top-k experts plus an optional shared expert).

Decode (up to ``DECODE_ROWS`` rows) runs three launches with no cross-threadgroup sync:
``gate_up`` writes each row's output-rotated gate+up partial sums per expert
slot and K split (plus the shared-gate logit), ``down`` sums them, applies
SwiGLU and the expert's input rotation in every threadgroup and writes the
slot's weighted contribution, and ``combine`` adds the residual and the
contributions. Prefill sorts the (token, expert) pairs by expert, rotates the
pair rows once, and runs one gather GEMM each for gate+up and down over
tiles of one expert's rows; the shared expert is expert ``NE`` in the pair
list.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from functools import cache

import mlx.core as mx

from ..nax import is_nax_available
from ..nax_tiles import NAX_TILE_HEADER
from . import codes, gemm, gemv

DECODE_ROWS = 64

HEAD = r"""
    constexpr int TR = 8;
    constexpr int T = 256;
    constexpr int ROWS = 128;
    constexpr int NB = W / 4 - 4;
    #define BWORDG(tp, i, gw) (((const device uint*)((tp) + (4 + ((i) >> 2)) * (gw)))[(i) & 3])
    constexpr int NSPLIT = K / KR;
    constexpr int MI = (KR + 511) / 512;
    constexpr int W4 = W / 4;
    constexpr int W4S = WS / 4;
    constexpr int NBS = W4S - 4;
    constexpr int PPT = KR / 256;
    constexpr int NSB = ROT / KR;
    constexpr int M8 = KR / 8;
    constexpr int MPT = (M8 + T - 1) / T;
    constexpr int NBLK = N / ROWS;
    threadgroup float xs[KR];
    threadgroup half xh[KR];
    threadgroup float zp[ROWS];
    threadgroup float xsum_t;

    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    int tg = int(threadgroup_position_in_grid.x);
    const int M = int(mrows[0]);
"""

GU_SHGATE = r"""
    if (HAS_SH) {
        if (tg < M) {
            const device bfloat* xr = x + size_t(tg) * K;
            float acc = 0.0f;
            for (int k = int(tid); k < K; k += T) acc += float(xr[k]) * float(gw[k]);
            acc = simd_sum(acc);
            if (lane == 0u) zp[sg] = acc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                float t = 0.0f;
                for (int i = 0; i < T / 32; ++i) t += zp[i];
                y[size_t(M) * NSEL * NSPLIT * N + tg] = t;
            }
            return;
        }
        tg -= M;
    }
"""

SELECT = r"""
    const int row = tg % M;
    const int rest0 = tg / M;
    const int split = rest0 % NSPLIT;
    const int rest = rest0 / NSPLIT;
    const int blk = rest % NBLK;
    const int s = rest / NBLK;
    const bool sh = HAS_SH && s == NSEL - 1;
    const uint e = sh ? 0u : idx[row * TOPK + s];
    const device uint4* wp = (const device uint4*)(sh ? wsh : w) + size_t(e) * (size_t(N / 16) * (K / 16) * W4);
    const uint ei = sh ? uint(NE) : e;
    const device float* rsp = rs + size_t(ei) * N;
    const device uint* osp = os + size_t(ei) * (N / 32);
    ISP_XP
    const int k0 = split * KR;
    const int rbase = (k0 / ROT) * ROT;
    const int kh = (k0 - rbase) / KR;
    const int tr = int(sg);
    const int R = blk * TR + tr;
    const device uint4* tbase = wp + size_t(R) * (K / 16) * (sh ? W4S : W4) + (k0 >> 9) * ((sh ? W4S : W4) * 32) + lane;
"""

GU_ISP = r"""const auto isp = isg;
    const device bfloat* xp0 = x + size_t(row) * K;"""

DN_ISP = r"""const device uint* isp = isx + size_t(ei) * (K / 32);"""

FWHT_TAIL = r"""
        #pragma unroll
        for (int hh = 1; hh < PPT; hh <<= 1) {
            #pragma unroll
            for (int r = 0; r < PPT; ++r) {
                if ((r & hh) == 0) {
                    const float a = u[r], b = u[r + hh];
                    u[r] = a + b;
                    u[r + hh] = a - b;
                }
            }
        }
        #pragma unroll
        for (uint dl = 1; dl < 32u; dl <<= 1) {
            const bool up = (lane & dl) != 0u;
            #pragma unroll
            for (int r = 0; r < PPT; ++r) {
                const float y2 = simd_shuffle_xor(u[r], dl);
                u[r] = up ? y2 - u[r] : u[r] + y2;
            }
        }
        #pragma unroll
        for (int r = 0; r < PPT; ++r) xs[jl + r] = u[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        float o[MPT][8];
        #pragma unroll
        for (int mi = 0; mi < MPT; ++mi) {
            const int m = int(tid) + mi * T;
            if (m < M8) {
                #pragma unroll
                for (int g = 0; g < 8; ++g) o[mi][g] = xs[g * M8 + m];
                #pragma unroll
                for (int hh = 1; hh < 8; hh <<= 1) {
                    #pragma unroll
                    for (int g = 0; g < 8; ++g) {
                        if ((g & hh) == 0) {
                            const float a = o[mi][g], b = o[mi][g + hh];
                            o[mi][g] = a + b;
                            o[mi][g + hh] = a - b;
                        }
                    }
                }
                #pragma unroll
                for (int g = 0; g < 8; ++g) xh[g * M8 + m] = half(o[mi][g] * (1.0f / 64.0f));
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""

GU_ROT_HEAD = r"""
    {
        float u[PPT];
        const int jl = (int(tid) >> 5) * M8 + int(lane) * PPT;
        #pragma unroll
        for (int r = 0; r < PPT; ++r) u[r] = 0.0f;
        #pragma unroll
        for (int sb = 0; sb < NSB; ++sb) {
            const int j0 = rbase + sb * KR + jl;
            const uint sbits = isp[j0 >> 5] >> (j0 & 31);
            const uint nb = popcount(uint(kh & sb)) & 1u;
            const device uint* xq = (const device uint*)(xp0 + j0);
            #pragma unroll
            for (int r2 = 0; r2 < PPT / 2; ++r2) {
                const uint p = xq[r2];
                const float v0 = as_type<float>(p << 16), v1 = as_type<float>(p & 0xFFFF0000u);
                u[2 * r2] += (((sbits >> (2 * r2)) & 1u) ^ nb) ? -v0 : v0;
                u[2 * r2 + 1] += (((sbits >> (2 * r2 + 1)) & 1u) ^ nb) ? -v1 : v1;
            }
        }
        if (tid == 0) xsum_t = float(KR) * u[0];
"""

DN_ROT_HEAD = r"""
    {
        float u[PPT];
        const int jl = (int(tid) >> 5) * M8 + int(lane) * PPT;
        const device float* hp = h + (size_t(row) * NSEL + s) * NSPG * (2 * K);
        #pragma unroll
        for (int r = 0; r < PPT; ++r) u[r] = 0.0f;
        #pragma unroll
        for (int sb = 0; sb < NSB; ++sb) {
            const int j0 = rbase + sb * KR + jl;
            const uint sbits = isp[j0 >> 5] >> (j0 & 31);
            const uint nb = popcount(uint(kh & sb)) & 1u;
            #pragma unroll
            for (int r = 0; r < PPT; ++r) {
                float g = 0.0f, uu = 0.0f;
                for (int sp = 0; sp < NSPG; ++sp) {
                    g += hp[sp * (2 * K) + j0 + r];
                    uu += hp[sp * (2 * K) + K + j0 + r];
                }
                const float hv = act(g, uu);
                u[r] += (((sbits >> r) & 1u) ^ nb) ? -hv : hv;
            }
        }
        if (tid == 0) xsum_t = float(KR) * u[0];
"""

ROT_SMALL = r"""
    {
        constexpr int VPL = ROT / 32;
        float part = 0.0f;
        for (int b = int(sg); b < KR / ROT; b += T / 32) {
            const int j0 = rbase + b * ROT + int(lane) * VPL;
            const uint sbits = isp[j0 >> 5] >> (j0 & 31);
            float u[VPL];
            #pragma unroll
            for (int r = 0; r < VPL; ++r) {
                VALUE
                u[r] = ((sbits >> r) & 1u) ? -hv : hv;
            }
            part += float(ROT) * u[0];
            #pragma unroll
            for (int hh = 1; hh < VPL; hh <<= 1) {
                #pragma unroll
                for (int r = 0; r < VPL; ++r) {
                    if ((r & hh) == 0) {
                        const float a = u[r], c2 = u[r + hh];
                        u[r] = a + c2;
                        u[r + hh] = a - c2;
                    }
                }
            }
            #pragma unroll
            for (uint dl = 1; dl < 32u; dl <<= 1) {
                const bool up = (lane & dl) != 0u;
                #pragma unroll
                for (int r = 0; r < VPL; ++r) {
                    const float y2 = simd_shuffle_xor(u[r], dl);
                    u[r] = up ? y2 - u[r] : u[r] + y2;
                }
            }
            #pragma unroll
            for (int r = 0; r < VPL; ++r) xh[j0 - rbase + r] = half(u[r] * (1.0f / 64.0f));
        }
        if (lane == 0u) xs[sg] = part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float t = 0.0f;
            for (int q = 0; q < T / 32; ++q) t += xs[q];
            xsum_t = t;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

GU_ROT_SMALL = ROT_SMALL.replace("VALUE", "const float hv = float(xp0[j0 + r]);")

DN_ROT_SMALL = r"""
    const device float* hp = h + (size_t(row) * NSEL + s) * NSPG * (2 * K);
""" + ROT_SMALL.replace(
    "VALUE",
    """float g = 0.0f, uu = 0.0f;
                for (int sp = 0; sp < NSPG; ++sp) {
                    g += hp[sp * (2 * K) + j0 + r];
                    uu += hp[sp * (2 * K) + K + j0 + r];
                }
                const float hv = act(g, uu);""",
)

PRE_Z = r"""
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float centre = sh ? CENTRE_S : CENTRE;
    if (sg != 0u) return;
    const int rb = 4 * int(lane);
    const int row0 = blk * ROWS + rb;
    float z[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) z[q] = (64.0f * zp[rb + q] * 16777216.0f - centre * xsum_t) * rsp[row0 + q];
    fwht128_simd(z, lane);
    const uint sbb = (osp[row0 >> 5] >> (row0 & 31)) & 15u;
"""

GU_TAIL = r"""
    #pragma unroll
    for (int q = 0; q < 4; ++q) z[q] = ((sbb >> q) & 1u) ? -z[q] : z[q];
    *((device float4*)(y + ((size_t(row) * NSEL + s) * NSPLIT + split) * N + row0)) = float4(z[0], z[1], z[2], z[3]);
"""

DN_TAIL = r"""
    float wgt;
    if (sh) {
        const float gl = h[size_t(M) * NSEL * NSPG * (2 * K) + row];
        wgt = 1.0f / (1.0f + metal::precise::exp(-gl));
    } else {
        wgt = float(scores[row * TOPK + s]);
    }
    #pragma unroll
    for (int q = 0; q < 4; ++q) z[q] = (((sbb >> q) & 1u) ? -z[q] : z[q]) * wgt;
    *((device bfloat4*)(y + (size_t(row) * NSEL + s) * N + row0)) = bfloat4(float4(z[0], z[1], z[2], z[3]));
"""

DN_PARTS_TAIL = DN_TAIL.replace(
    "*((device bfloat4*)(y + (size_t(row) * NSEL + s) * N + row0)) = bfloat4(float4(z[0], z[1], z[2], z[3]));",
    "*((device float4*)(y + ((size_t(row) * NSEL + s) * NSPLIT + split) * N + row0)) = float4(z[0], z[1], z[2], z[3]);",
)

COMBINE = r"""
    const uint i = thread_position_in_grid.x * 4;
    const uint r = i / N, j = i % N;
    float4 a = float4(float(res[i]), float(res[i + 1]), float(res[i + 2]), float(res[i + 3]));
    #pragma unroll
    for (int s = 0; s < NSEL; ++s) a += float4(*((const device bfloat4*)(c + (size_t(r) * NSEL + s) * N + j)));
    y[i] = bfloat(a.x);
    y[i + 1] = bfloat(a.y);
    y[i + 2] = bfloat(a.z);
    y[i + 3] = bfloat(a.w);
"""

COMBINE_NO_RESIDUAL = COMBINE.replace(
    "float4 a = float4(float(res[i]), float(res[i + 1]), float(res[i + 2]), float(res[i + 3]));",
    "float4 a = float4(0.0f);",
)

PLAN = r"""
    const uint P = sizes[0], TMAX = sizes[1];
    threadgroup uint scan[1024];
    const uint tid = thread_position_in_threadgroup.x;
    const int e = int(tid);
    uint lo = 0, cnt = 0;
    if (e <= NE) {
        uint a = 0, b = P;
        while (a < b) { const uint mid = (a + b) >> 1; if (int(flat[order[mid]]) < e) a = mid + 1; else b = mid; }
        lo = a;
        uint a2 = a, b2 = P;
        while (a2 < b2) { const uint mid = (a2 + b2) >> 1; if (int(flat[order[mid]]) <= e) a2 = mid + 1; else b2 = mid; }
        cnt = a2 - a;
    }
    const uint n = (cnt + BM - 1) / BM;
    scan[tid] = n;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint d = 1; d < 1024; d <<= 1) {
        const uint v = tid >= d ? scan[tid - d] : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        scan[tid] += v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint off = scan[tid] - n;
    const uint total = scan[1023];
    for (uint j = 0; j < n; ++j) {
        const uint t = off + j;
        tiles[4 * t] = uint(e);
        tiles[4 * t + 1] = lo + j * BM;
        tiles[4 * t + 2] = min(uint(BM), cnt - j * BM);
        tiles[4 * t + 3] = 0u;
    }
    for (uint t = total + tid; t < TMAX; t += 1024) {
        tiles[4 * t] = 0u; tiles[4 * t + 1] = 0u; tiles[4 * t + 2] = 0u; tiles[4 * t + 3] = 0u;
    }
    for (uint p = tid; p < P; p += 1024) inv[order[p]] = p;
"""

GEMM_SIMD = r"""
    constexpr int BM = BMT, BN = 128, BK = 32;
    constexpr int RB = BM / 8, APT = BM * BK / 128, ACT = BK / APT;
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
    const int tile = int(threadgroup_position_in_grid.y);
    const uint4 tt = ((const device uint4*)tiles)[tile];
    const int len = int(tt.z);
    if (len == 0) return;
    const int ex = int(tt.x), start = int(tt.y);
    const bool sh = HAS_SH && ex == NE;
    const int y_col = int(threadgroup_position_in_grid.x) * BN;
    const int dh = int(sgid) >> 1;
    const int item = (int(sgid) & 1) * 32 + int(slid);
    const int dtr = item >> 3, dtc = (item >> 2) & 1, dg = item & 3;
    const int R = y_col / 16 + dtr;
    const int tn = 32 * int(sgid);
    const int ar = int(lid) / ACT, ac = (int(lid) % ACT) * APT;
    const int prow = start + min(ar, len - 1);
    const device half* xg = (const device half*)x + size_t(prow) * K + ac;
    const device uint4* wb = sh ? (const device uint4*)wsh : (const device uint4*)w + size_t(ex) * (size_t(N / 16) * (K / 16) * W4);
    const device float* rsp = sh ? rssh : rs + size_t(ex) * N;
    const device uint* osp = sh ? ossh : os + size_t(ex) * (N / 32);

    simdgroup_float8x8 Cf[RB][4];
    #pragma unroll
    for (int i = 0; i < RB; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) Cf[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (int k = 0; k < K; k += BK) {
        const int C = k / 16 + dtc;
        const int gw = (REM > 0 && (C >> 5) == K / 512) ? REM : 32;
        const device uint4* tp = wb + size_t(R) * (K / 16) * W4 + (C >> 5) * (W4 * 32) + (C & 31);
        const uint4 c = tp[dg * gw];
        const uint pv = NB > 0 ? BWORDG(tp, dg == 0 ? 4 * NB - 1 : NB * dg - 1, gw) : tp[((dg + 3) & 3) * gw].w;
        uint e[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) e[i] = i < NB ? BWORDG(tp, NB * dg + i, gw) : 0u;
        uint4 av;
        if (APT == 8) av = *(const device uint4*)(xg + k);
        else { const uint2 a2 = *(const device uint2*)(xg + k); av = uint4(a2.x, a2.y, 0u, 0u); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        group_store(dh, pv, c, e, Ws + (16 * dtr + 4 * dg + 2 * dh) * BKP + 16 * dtc);
        if (APT == 8) *(threadgroup uint4*)(As + ar * BKP + ac) = av;
        else *(threadgroup uint2*)(As + ar * BKP + ac) = uint2(av.x, av.y);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 8) {
            simdgroup_half8x8 Af[RB];
            simdgroup_half8x8 Bf[4];
            #pragma unroll
            for (int i = 0; i < RB; ++i) simdgroup_load(Af[i], As + (i * 8) * BKP + kk, BKP);
            #pragma unroll
            for (int j = 0; j < 4; ++j) simdgroup_load(Bf[j], Ws + (tn + j * 8) * BKP + kk, BKP, ulong2(0, 0), true);
            #pragma unroll
            for (int i = 0; i < RB; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) simdgroup_multiply_accumulate(Cf[i][j], Af[i], Bf[j], Cf[i][j]);
        }
    }

    const float cen = cf[0];
    if (int(lid) < BM) {
        const int pr = start + min(int(lid), len - 1);
        float t = 0.0f;
        const device float* xp = xsum + size_t(pr) * (K / XG);
        for (int bb = 0; bb < K / XG; ++bb) t += xp[bb];
        xsr_t[lid] = t * cen;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (int i = 0; i < RB; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) simdgroup_store(Cf[i][j], Cs + (i * 8) * BN + tn + j * 8, BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint sb = (osp[(y_col >> 5) + (slid >> 3)] >> ((4 * slid) & 31)) & 15u;
    for (int rr = 0; rr < BM / 4; ++rr) {
        const int row = int(sgid) * (BM / 4) + rr;
        const float4 v = *(threadgroup float4*)(Cs + row * BN + 4 * slid);
        const float xr = xsr_t[row];
        float z[4] = {(v.x - xr) * rsp[y_col + 4 * slid], (v.y - xr) * rsp[y_col + 4 * slid + 1],
                      (v.z - xr) * rsp[y_col + 4 * slid + 2], (v.w - xr) * rsp[y_col + 4 * slid + 3]};
        fwht128_simd(z, slid);
        if (row >= len) continue;
        const int p = start + row;
        float wgt = 1.0f;
        if (DN) {
            const int o = int(order[p]);
            const int t = o / TOPK1, j = o % TOPK1;
            wgt = (HAS_SH && j == TOPK1 - 1) ? 1.0f / (1.0f + metal::precise::exp(-sgl[t])) : float(scores[t * (TOPK1 - HAS_SH) + j]);
        }
        #pragma unroll
        for (int q = 0; q < 4; ++q) z[q] = (((sb >> q) & 1u) ? -z[q] : z[q]) * wgt;
        device uint* o = (device uint*)(y + size_t(p) * N + y_col + 4 * slid);
        o[0] = f2bf(z[0]) | (f2bf(z[1]) << 16);
        o[1] = f2bf(z[2]) | (f2bf(z[3]) << 16);
    }
"""

GEMM_NAX = r"""
    using namespace omlx_nax;
    constexpr int BM = BMT, BN = 128, BK = 64, WM = 2, WN = 2;
    constexpr int BKP = BK + 8;
    constexpr int SM = BM / WM, SN = BN / WN, SK = 32;
    constexpr int TM = SM / 16, TN = SN / 16, TK = SK / 16;
    constexpr int W4 = W / 4, NB = W4 - 4;
    #define BWORDG(tp, i, gw) (((const device uint*)((tp) + (4 + ((i) >> 2)) * (gw)))[(i) & 3])
    threadgroup float smem[BN * BKP / 2 > 32 * BN ? BN * BKP / 2 : 32 * BN];
    threadgroup half* Ws = (threadgroup half*)smem;
    threadgroup float* Cs = smem;
    threadgroup float xsr_t[BM];

    const uint lid = thread_position_in_threadgroup.x;
    const uint sgid = simdgroup_index_in_threadgroup;
    const uint slid = thread_index_in_simdgroup;
    const int tile = int(threadgroup_position_in_grid.y);
    const uint4 tt = ((const device uint4*)tiles)[tile];
    const int len = int(tt.z);
    if (len == 0) return;
    const int ex = int(tt.x), start = int(tt.y);
    const bool sh = HAS_SH && ex == NE;
    const int y_col = int(threadgroup_position_in_grid.x) * BN;
    const int dtr = int(lid) >> 4, dtc = (int(lid) >> 2) & 3, dg = int(lid) & 3;
    const int R = y_col / 16 + dtr;
    const short tm = SM * (int(sgid) / WN), tn = SN * (int(sgid) % WN);
    const device half* xa = (const device half*)x + size_t(start + tm) * K;
    const device uint4* wb = sh ? (const device uint4*)wsh : (const device uint4*)w + size_t(ex) * (size_t(N / 16) * (K / 16) * W4);
    const device float* rsp = sh ? rssh : rs + size_t(ex) * N;
    const device uint* osp = sh ? ossh : os + size_t(ex) * (N / 32);

    NAXTile<float, TM, TN> Dtile;
    Dtile.clear();
    for (int k = 0; k < K; k += BK) {
        const int C = k / 16 + dtc;
        const int gw = (REM > 0 && (C >> 5) == K / 512) ? REM : 32;
        const device uint4* tp = wb + size_t(R) * (K / 16) * W4 + (C >> 5) * (W4 * 32) + (C & 31);
        const uint4 c = tp[dg * gw];
        const uint pv = NB > 0 ? BWORDG(tp, dg == 0 ? 4 * NB - 1 : NB * dg - 1, gw) : tp[((dg + 3) & 3) * gw].w;
        uint e[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) e[i] = i < NB ? BWORDG(tp, NB * dg + i, gw) : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        group_store(pv, c, e, Ws + (16 * dtr + 4 * dg) * BKP + 16 * dtc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        OMLX_NAX_NO_UNROLL
        for (int kk1 = 0; kk1 < BK; kk1 += SK) {
            NAXTile<half, TM, TK> Atile;
            NAXTile<half, TN, TK> Btile;
            volatile int compiler_barrier;
            Atile.load(xa + k + kk1, K);
            Btile.template load<half, BKP, 1>(Ws + tn * BKP + kk1);
            tile_matmad_nax(Dtile, Atile, metal::bool_constant<false>{}, Btile, metal::bool_constant<true>{});
            (void)compiler_barrier;
        }
    }

    const float cen = cf[0];
    if (int(lid) < BM) {
        float t = 0.0f;
        const device float* xp = xsum + size_t(start + int(lid)) * (K / XG);
        for (int bb = 0; bb < K / XG; ++bb) t += xp[bb];
        xsr_t[lid] = t * cen;
    }
    for (int half_m = 0; half_m < 2; ++half_m) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(sgid) / WN == half_m) {
            OMLX_NAX_UNROLL
            for (short i = 0; i < TM; ++i) {
                OMLX_NAX_UNROLL
                for (short j = 0; j < TN; ++j) {
                    const thread auto& fr = Dtile.frag_at(i, j);
                    OMLX_NAX_UNROLL
                    for (short e = 0; e < 8; ++e) {
                        const short2 sc = BaseNAXFrag::get_coord();
                        const int r = i * 16 + sc.y + (e >> 2) * 8, cc = tn + j * 16 + sc.x + (e & 3);
                        Cs[r * BN + cc] = (fr[e] - xsr_t[tm + r]) * rsp[y_col + cc];
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint sb = (osp[(y_col >> 5) + (slid >> 3)] >> ((4 * slid) & 31)) & 15u;
        for (int rr = 0; rr < SM / 4; ++rr) {
            const int r = int(sgid) * (SM / 4) + rr;
            const float4 v = *(threadgroup float4*)(Cs + r * BN + 4 * slid);
            float z[4] = {v.x, v.y, v.z, v.w};
            fwht128_simd(z, slid);
            const int row = half_m * SM + r;
            if (row >= len) continue;
            const int p = start + row;
            float wgt = 1.0f;
            if (DN) {
                const int o = int(order[p]);
                const int t = o / TOPK1, j = o % TOPK1;
                wgt = (HAS_SH && j == TOPK1 - 1) ? 1.0f / (1.0f + metal::precise::exp(-sgl[t])) : float(scores[t * (TOPK1 - HAS_SH) + j]);
            }
            #pragma unroll
            for (int q = 0; q < 4; ++q) z[q] = (((sb >> q) & 1u) ? -z[q] : z[q]) * wgt;
            device uint* o = (device uint*)(y + size_t(p) * N + y_col + 4 * slid);
            o[0] = f2bf(z[0]) | (f2bf(z[1]) << 16);
            o[1] = f2bf(z[2]) | (f2bf(z[3]) << 16);
        }
    }
"""

ACT_ROTATE_512 = r"""
    const uint lane = thread_index_in_simdgroup;
    const int p = int(threadgroup_position_in_grid.x) * 4 + int(simdgroup_index_in_threadgroup);
    if (p >= int(sizes[0])) return;
    const int ex = int(flat[order[p]]);
    const device uint* isp = isx + size_t(ex) * (K / 32);
    const device bfloat* gp = gu + size_t(p) * (2 * K) + 16 * lane;
    const uint sbits = isp[lane >> 1] >> ((lane & 1u) * 16u);
    float v[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float g = float(gp[j]), u = float(gp[K + j]);
        const float h = act(g, u);
        v[j] = ((sbits >> j) & 1u) ? -h : h;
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
    const float sc = rsqrt(float(K));
    device half* op = (device half*)y + size_t(p) * K + 16 * lane;
    float s = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const half hv = half(v[j] * sc);
        op[j] = hv;
        s += float(hv);
    }
    s = simd_sum(s);
    if (lane == 0) xsumo[p] = s;
"""

ACT_ROTATE = r"""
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
    const int ex = int(flat[order[m]]);
    const device uint* isp = isx + size_t(ex) * (K / 32);
    const device bfloat* gp = gu + size_t(m) * (2 * K) + rb + int(tid) * 16;
    device half* om = (device half*)y + size_t(m) * K + rb;
    const uint sbits = (isp[(rb + int(tid) * 16) >> 5] >> ((tid & 1u) * 16u)) & 0xFFFFu;
    float v[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float hv = act(float(gp[j]), float(gp[K + j]));
        v[j] = ((sbits >> j) & 1u) ? -hv : hv;
    }
""" + gemm.ROTATE[gemm.ROTATE.index("    fwht16(v);") :]

ACT_ROTATE_SMALL = r"""
    constexpr int T = ROT / 16;
    const uint tid = thread_position_in_threadgroup.x;
    const int m = int(threadgroup_position_in_grid.x);
    const int b = int(threadgroup_position_in_grid.y);
    const int rb = b * ROT;
    const int ex = int(flat[order[m]]);
    const device uint* isp = isx + size_t(ex) * (K / 32);
    const device bfloat* gp = gu + size_t(m) * (2 * K) + rb + int(tid) * 16;
    device half* om = (device half*)y + size_t(m) * K + rb;
    const uint sbits = (isp[(rb + int(tid) * 16) >> 5] >> ((tid & 1u) * 16u)) & 0xFFFFu;
    float v[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float hv = act(float(gp[j]), float(gp[K + j]));
        v[j] = ((sbits >> j) & 1u) ? -hv : hv;
    }
""" + gemm.ROTATE_SMALL[gemm.ROTATE_SMALL.index("    fwht16(v);") :]

PREFILL_COMBINE = r"""
    const uint i = thread_position_in_grid.x * 4;
    const uint t = i / N, j = i % N;
    float4 a = float4(float(res[i]), float(res[i + 1]), float(res[i + 2]), float(res[i + 3]));
    #pragma unroll
    for (int k = 0; k < TOPK1; ++k) a += float4(*((const device bfloat4*)(c + size_t(inv[t * TOPK1 + k]) * N + j)));
    y[i] = bfloat(a.x);
    y[i + 1] = bfloat(a.y);
    y[i + 2] = bfloat(a.z);
    y[i + 3] = bfloat(a.w);
"""

_KERNELS: dict = {}
_METAL_TYPE = {mx.bfloat16: "bfloat", mx.float16: "half", mx.float32: "float"}


def _kernel(name: str, **kw):
    if name not in _KERNELS:
        _KERNELS[name] = mx.fast.metal_kernel(name=name, **kw)
    return _KERNELS[name]


def _shared_constants(source: str) -> str:
    return re.sub(r"\bNB\b", "NBS", re.sub(r"\bW4\b", "W4S", source))


def _activation(activation: tuple) -> str:
    kind, *params = activation
    literals = [f"{float(v)!r}f" for v in params]
    if kind == "silu" and not literals:
        body = "return g / (1.0f + metal::precise::exp(-g)) * u;"
    elif kind == "silu":
        (lim,) = literals
        body = (
            f"const float gc = metal::min(g, {lim}), uc = metal::clamp(u, -{lim}, {lim}); "
            "return gc / (1.0f + metal::precise::exp(-gc)) * uc;"
        )
    else:
        beta, linear = literals
        body = (
            f"return {beta} * metal::precise::tanh(g / {beta}) / (1.0f + metal::precise::exp(-g)) "
            f"* ({linear} * metal::precise::tanh(u / {linear}));"
        )
    return "inline float act(float g, float u) { " + body + " }\n"


def _decode_body(mode: str, mixed: bool, small: bool) -> str:
    gu = mode == "gu"
    select = SELECT.replace("ISP_XP", GU_ISP if gu else DN_ISP)
    if small:
        rot = GU_ROT_SMALL if gu else DN_ROT_SMALL
    else:
        rot = (GU_ROT_HEAD if gu else DN_ROT_HEAD) + FWHT_TAIL
    tail = {"gu": GU_TAIL, "dn": DN_TAIL, "dn_parts": DN_PARTS_TAIL}[mode]
    main = gemv.PREFETCH + rot + gemv.MAIN_1
    if mixed:
        main_s = re.sub(r"(?<!\w)group_fma\(", "group_fma_s(", _shared_constants(main))
        main = "    if (sh) {\n" + main_s + "    } else {\n" + main + "    }\n"
    return HEAD + (GU_SHGATE if gu else "") + select + main + PRE_Z + tail


def _gemm_source(source: str) -> str:
    a = source.index("    for (int k = 0; k < K; k += BK) {")
    b = source.index("    const float cen = cf[0];")
    loop = source[a:b]
    loop_s = re.sub(r"(?<!\w)group_store\(", "group_store_s(", _shared_constants(loop))
    loop_s = loop_s.replace("wb +", "wbs +")
    head = source[:a].replace(
        "    constexpr int W4 = W / 4, NB = W4 - 4;",
        "    constexpr int W4 = W / 4, NB = W4 - 4;\n    constexpr int W4S = WS / 4, NBS = W4S - 4;",
    )
    head += "    const device uint4* wbs = (const device uint4*)wsh;\n"
    tail = source[b:].replace(
        "const float cen = cf[0];", "const float cen = sh ? cf[1] : cf[0];", 1
    )
    return (
        head + "    if (sh) {\n" + loop_s + "    } else {\n" + loop + "    }\n" + tail
    )


def _renamed(source: str, name: str) -> str:
    return source.replace(f"inline void {name}(", f"inline void {name}_s(", 1)


@cache
def _gemm_kernel(code: str, shared_code: str, nax: bool):
    stride, halves = (72, False) if nax else (40, True)
    header = (
        (NAX_TILE_HEADER if nax else "")
        + codes.HELPERS
        + codes.group_to_threadgroup(code, stride, halves)
    )
    source = GEMM_NAX if nax else GEMM_SIMD
    if shared_code != code:
        header += "\n" + _renamed(
            codes.group_to_threadgroup(shared_code, stride, halves), "group_store"
        )
        source = _gemm_source(source)
    return mx.fast.metal_kernel(
        name=f"omlx_trellis_moe_gemm_{'nax' if nax else 'simd'}_{code}_{shared_code}",
        input_names=[
            "w",
            "wsh",
            "x",
            "xsum",
            "rs",
            "rssh",
            "os",
            "ossh",
            "cf",
            "tiles",
            "order",
            "scores",
            "sgl",
        ],
        output_names=["y"],
        header=header,
        source=source,
    )


@cache
def _decode_kernel(
    mode: str, code: str, shared_code: str, activation=("silu",), small=False
):
    gu = mode == "gu"
    mixed = shared_code != code
    body = (
        _decode_body(mode, mixed, small)
        .replace("CENTRE_S", codes.centre_literal(shared_code))
        .replace("CENTRE", codes.centre_literal(code))
    )
    header = codes.HELPERS + _activation(activation) + codes.group_fma(code, 1)
    if mixed:
        header += _renamed(codes.group_fma(shared_code, 1), "group_fma")
    if gu:
        inputs = ["w", "rs", "os", "wsh", "isg", "x", "idx", "gw", "mrows"]
    else:
        inputs = [
            "w",
            "rs",
            "os",
            "isx",
            "wsh",
            "h",
            "idx",
            "scores",
            "mrows",
        ]
    tag = "_".join(str(v).replace(".", "p") for v in activation)
    return mx.fast.metal_kernel(
        name=f"omlx_trellis_moe_{mode}_{code}_{shared_code}_{tag}{'_s' if small else ''}",
        input_names=inputs,
        output_names=["y"],
        header=header,
        source=body,
    )


@cache
def _act_rotate_kernel(activation: tuple, kind: str):
    tag = "_".join(str(v).replace(".", "p") for v in activation)
    source = {"512": ACT_ROTATE_512, "small": ACT_ROTATE_SMALL, "blocks": ACT_ROTATE}
    names = ["gu", "order", "flat", "isx"] + (["sizes"] if kind == "512" else [])
    return mx.fast.metal_kernel(
        name=f"omlx_trellis_moe_act_rotate_{kind}_{tag}",
        input_names=names,
        output_names=["y", "xsumo"],
        header=codes.HELPERS + _activation(activation),
        source=source[kind],
    )


def _one_expert_view(a: mx.array) -> mx.array:
    view = a[:1]
    mx.eval(view)
    return view


@dataclass
class Experts:
    """Stacked trellis matrices [E, N, K] of one projection kind.

    ``words`` [E, n_words] uint32 in ``codes.repack`` order, ``rscale``
    [E, N] float32 row scales with the code unit folded in, ``osign``
    [E, N / 32] and ``isign`` [K / 32] (shared by all experts) or [E, K / 32]
    sign bits."""

    words: mx.array
    rscale: mx.array
    osign: mx.array
    isign: mx.array


@dataclass
class Shared:
    """The shared expert's stacked gate+up [2I, H] and down [H, I] matrices."""

    gate_up_words: mx.array
    gate_up_rscale: mx.array
    gate_up_osign: mx.array
    down_words: mx.array
    down_rscale: mx.array
    down_osign: mx.array
    down_isign: mx.array
    gate_weight: mx.array


class MoEBlock:
    """``residual + moe(x)`` for a routed MoE block whose experts are trellis coded.

    Row scales carry the code unit. ``shared`` is a gated shared expert, or None
    for a block without one in the launches; it may use another code than the
    routed experts. ``activation`` is ``("silu",)``, ``("silu", limit)`` (gate
    at most ``limit``, up within ``[-limit, limit]``) or ``("situ", beta,
    linear_beta)``. ``slots`` returns each selected expert's output instead of
    the weighted sum."""

    def __init__(
        self,
        code,
        shared_code,
        hidden,
        inter,
        top_k,
        gate_up: Experts,
        down: Experts,
        shared: Shared | None = None,
        activation: tuple = ("silu",),
    ):
        n_experts = gate_up.words.shape[0]
        if hidden % 128 or inter % 128:
            raise ValueError(
                f"trellis MoE supports hidden sizes and expert widths that are multiples "
                f"of 128, got {hidden} and {inter}"
            )
        if n_experts >= 1024 or down.isign.shape != (n_experts, inter // 32):
            raise ValueError(
                f"trellis MoE needs fewer than 1024 experts with one input sign vector each for down, got "
                f"{n_experts} experts and down signs {tuple(down.isign.shape)}"
            )
        self.has_sh = shared is not None
        self.code = code
        self.shared_code = shared_code if self.has_sh else code
        self.activation = tuple(activation)
        self.hidden, self.inter, self.top_k = hidden, inter, top_k
        self.nsel = top_k + self.has_sh
        self.n_experts = n_experts
        self.rot_gu, self.rot_dn = min(hidden & -hidden, 4096), min(
            inter & -inter, 4096
        )
        self.kr = hidden if hidden % 512 else min(1024, self.rot_gu)
        self.kr_dn = inter if inter % 512 else min(2048, self.rot_dn)
        self.v_gu, self.v_dn = _one_expert_view(gate_up.words), _one_expert_view(
            down.words
        )
        self.os_gu, self.os_dn, self.isg, self.is_dn = (
            gate_up.osign,
            down.osign,
            gate_up.isign,
            down.isign,
        )
        decode_scale = 1 / math.sqrt(128)
        rs_gu, rs_dn = [gate_up.rscale.reshape(-1)], [down.rscale.reshape(-1)]
        osd_gu, osd_dn = [self.os_gu.reshape(-1)], [self.os_dn.reshape(-1)]
        isd_dn = [self.is_dn.reshape(-1)]
        self.prs_gu, self.prs_dn = (
            gate_up.rscale * decode_scale,
            down.rscale * decode_scale,
        )
        if self.has_sh:
            self.wsh_gu, self.wsh_dn = shared.gate_up_words, shared.down_words
            self.ossh_gu, self.ossh_dn = shared.gate_up_osign, shared.down_osign
            self.gw = shared.gate_weight.reshape(-1).astype(mx.bfloat16)
            rs_gu.append(shared.gate_up_rscale)
            rs_dn.append(shared.down_rscale)
            osd_gu.append(self.ossh_gu)
            osd_dn.append(self.ossh_dn)
            isd_dn.append(shared.down_isign)
            self.prssh_gu = shared.gate_up_rscale * decode_scale
            self.prssh_dn = shared.down_rscale * decode_scale
        else:
            self.wsh_gu, self.wsh_dn = self.v_gu, self.v_dn
            self.ossh_gu, self.ossh_dn = self.os_gu, self.os_dn
            self.gw = mx.zeros((1,), dtype=mx.bfloat16)
            self.prssh_gu, self.prssh_dn = self.prs_gu, self.prs_dn
        self.rs_gu = mx.concatenate(rs_gu) * (decode_scale / math.sqrt(self.rot_gu))
        self.rs_dn = mx.concatenate(rs_dn) * (decode_scale / math.sqrt(self.rot_dn))
        self.osd_gu = mx.concatenate(osd_gu)
        self.osd_dn = mx.concatenate(osd_dn)
        self.isd_dn = mx.concatenate(isd_dn)
        self.nax = is_nax_available()
        centres = [
            codes.threadgroup_centre(c, halves=not self.nax)
            for c in (code, self.shared_code)
        ]
        self.cf_prefill = mx.array(centres, dtype=mx.float32)
        self.bm = 32 if self.nax else 16
        self._tmpl_gu = self._tmpl(hidden, self.kr, self.rot_gu, 2 * inter)
        self._tmpl_dn = self._tmpl(inter, self.kr_dn, self.rot_dn, hidden) + [
            ("NSPG", hidden // self.kr)
        ]
        names = (
            "os_gu",
            "os_dn",
            "isg",
            "is_dn",
            "wsh_gu",
            "wsh_dn",
            "ossh_gu",
            "ossh_dn",
            "gw",
            "rs_gu",
            "rs_dn",
            "osd_gu",
            "osd_dn",
            "isd_dn",
            "prs_gu",
            "prs_dn",
            "prssh_gu",
            "prssh_dn",
        )
        for name in names:
            setattr(self, name, mx.contiguous(getattr(self, name)))
        mx.eval(
            *(getattr(self, name) for name in names),
            self.cf_prefill,
        )

    def _tmpl(self, k, kr, rot, n):
        return [
            ("K", k),
            ("KR", kr),
            ("ROT", rot),
            ("REM", k // 16 % 32),
            ("N", n),
            ("W", codes.SPEC[self.code]["W"]),
            ("WS", codes.SPEC[self.shared_code]["W"]),
            ("NSEL", self.nsel),
            ("HAS_SH", int(self.has_sh)),
            ("TOPK", self.top_k),
            ("NE", self.n_experts),
        ]

    def _contributions(self, x, inds, scores) -> mx.array:
        h, i, kr = self.hidden, self.inter, self.kr
        rows, nsel, sh = x.size // h, self.nsel, int(self.has_sh)
        nsplit = i // self.kr_dn
        mrows = gemv.int_input(rows)
        (parts,) = _decode_kernel(
            "gu", self.code, self.shared_code, small=self.rot_gu < 512
        )(
            inputs=[
                self.v_gu,
                self.rs_gu,
                self.osd_gu,
                self.wsh_gu,
                self.isg,
                x,
                inds,
                self.gw,
                mrows,
            ],
            template=self._tmpl_gu,
            grid=((rows * sh + rows * nsel * (2 * i // 128) * (h // kr)) * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(rows * nsel * (h // kr) * 2 * i + rows * sh,)],
            output_dtypes=[mx.float32],
        )
        mode = "dn" if nsplit == 1 else "dn_parts"
        (contrib,) = _decode_kernel(
            mode, self.code, self.shared_code, self.activation, self.rot_dn < 512
        )(
            inputs=[
                self.v_dn,
                self.rs_dn,
                self.osd_dn,
                self.isd_dn,
                self.wsh_dn,
                parts,
                inds,
                scores,
                mrows,
            ],
            template=self._tmpl_dn,
            grid=(rows * nsel * (h // 128) * nsplit * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(rows * nsel * nsplit * h,)],
            output_dtypes=[mx.bfloat16 if nsplit == 1 else mx.float32],
        )
        return contrib.reshape(rows, nsel * nsplit, h)

    def decode(self, x, inds, scores, residual, dtype=mx.bfloat16):
        """Rows of ``x`` [M, hidden] (M <= ``DECODE_ROWS``), ``inds`` / ``scores`` [M, top_k].

        The output has ``dtype``. With ``residual`` None it holds only the expert
        contributions."""
        h = self.hidden
        rows = x.size // h
        contrib = self._contributions(x, inds, scores)
        float_parts = contrib.dtype == mx.float32
        if residual is None:
            inputs, source = [contrib], COMBINE_NO_RESIDUAL
        else:
            inputs, source = [residual, contrib], COMBINE
        if float_parts:
            source = source.replace("const device bfloat4*", "const device float4*")
        out = _METAL_TYPE[dtype]
        name = "omlx_trellis_moe_combine" + ("" if residual is not None else "_c")
        (y,) = _kernel(
            f"{name}{'_f' if float_parts else ''}_{out}",
            input_names=["res", "c"][-len(inputs) :],
            output_names=["y"],
            source=source.replace("bfloat(a.", f"{out}(a."),
        )(
            inputs=inputs,
            template=[("N", h), ("NSEL", contrib.shape[1])],
            grid=(rows * h // 4, 1, 1),
            threadgroup=(min(256, rows * h // 4), 1, 1),
            output_shapes=[x.shape],
            output_dtypes=[dtype],
        )
        return y

    def _prefill_contributions(self, x, inds, scores):
        h, i, e, bm = self.hidden, self.inter, self.n_experts, self.bm
        m, t1 = x.shape[0], self.nsel
        cols = [inds.astype(mx.uint32)]
        if self.has_sh:
            cols.append(mx.full((m, 1), e, dtype=mx.uint32))
        flat = mx.concatenate(cols, axis=1).reshape(-1)
        sgl = (x @ self.gw).astype(mx.float32) if self.has_sh else self.cf_prefill
        p = m * t1
        pad = 128
        order = mx.argsort(flat).astype(mx.uint32)
        tmax = (p + bm - 1) // bm + e + 1
        sizes = gemv.int_input(p, tmax)
        tiles, inv = _kernel(
            "omlx_trellis_moe_plan",
            input_names=["order", "flat", "sizes"],
            output_names=["tiles", "inv"],
            source=PLAN,
        )(
            inputs=[order, flat, sizes],
            template=[("NE", e), ("BM", bm)],
            grid=(1024, 1, 1),
            threadgroup=(1024, 1, 1),
            output_shapes=[(tmax * 4,), (p,)],
            output_dtypes=[mx.uint32, mx.uint32],
        )
        ro = self.rot_gu
        xr, xs = gemm.rotate_kernel(ro < 512)(
            inputs=[x.view(mx.uint16), self.isg, order],
            template=[("K", h), ("ROT", ro), ("PAIRS", 1), ("TOPK1", t1)],
            grid=(p * (ro // 16), h // ro, 1),
            threadgroup=(ro // 16, 1, 1),
            output_shapes=[(p + pad, h), ((p + pad) * (h // min(ro, 512)),)],
            output_dtypes=[mx.float16, mx.float32],
        )
        gemm_k = _gemm_kernel(self.code, self.shared_code, self.nax)
        common = [
            ("W", codes.SPEC[self.code]["W"]),
            ("WS", codes.SPEC[self.shared_code]["W"]),
            ("NE", e),
            ("HAS_SH", int(self.has_sh)),
            ("TOPK1", t1),
            ("BMT", bm),
        ]
        (gu,) = gemm_k(
            inputs=[
                self.v_gu,
                self.wsh_gu,
                xr,
                xs,
                self.prs_gu,
                self.prssh_gu,
                self.os_gu,
                self.ossh_gu,
                self.cf_prefill,
                tiles,
                order,
                scores,
                sgl,
            ],
            template=[("N", 2 * i), ("K", h), ("DN", 0)]
            + [("REM", h // 16 % 32), ("XG", min(ro, 512))]
            + common,
            grid=(2 * i // 128 * 128, tmax, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(p, 2 * i)],
            output_dtypes=[mx.uint16],
        )
        rd = self.rot_dn
        args = [gu.view(mx.bfloat16), order, flat, self.isd_dn]
        outputs = [(p + pad, i), ((p + pad) * (i // min(rd, 512)),)]
        if i == 512:
            hr, hs = _act_rotate_kernel(self.activation, "512")(
                inputs=args + [sizes],
                template=[("K", i), ("NE", e), ("HAS_SH", int(self.has_sh))],
                grid=((p + 3) // 4 * 128, 1, 1),
                threadgroup=(128, 1, 1),
                output_shapes=outputs,
                output_dtypes=[mx.float16, mx.float32],
            )
        else:
            hr, hs = _act_rotate_kernel(
                self.activation, "small" if rd < 512 else "blocks"
            )(
                inputs=args,
                template=[
                    ("K", i),
                    ("ROT", rd),
                    ("NE", e),
                    ("HAS_SH", int(self.has_sh)),
                ],
                grid=(p * (rd // 16), i // rd, 1),
                threadgroup=(rd // 16, 1, 1),
                output_shapes=outputs,
                output_dtypes=[mx.float16, mx.float32],
            )
        (contrib,) = gemm_k(
            inputs=[
                self.v_dn,
                self.wsh_dn,
                hr,
                hs,
                self.prs_dn,
                self.prssh_dn,
                self.os_dn,
                self.ossh_dn,
                self.cf_prefill,
                tiles,
                order,
                scores,
                sgl,
            ],
            template=[("N", h), ("K", i), ("DN", 1)]
            + [("REM", i // 16 % 32), ("XG", min(rd, 512))]
            + common,
            grid=(h // 128 * 128, tmax, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(p, h)],
            output_dtypes=[mx.uint16],
        )
        return contrib.view(mx.bfloat16), inv

    def prefill(self, x, inds, scores, residual, dtype=mx.bfloat16):
        """Any number of rows: ``x`` [M, hidden], ``inds`` / ``scores`` [M, top_k].

        The output has ``dtype``."""
        h, m = self.hidden, x.shape[0]
        contrib, inv = self._prefill_contributions(x, inds, scores)
        out = _METAL_TYPE[dtype]
        (y,) = _kernel(
            f"omlx_trellis_moe_prefill_combine_{out}",
            input_names=["res", "c", "inv"],
            output_names=["y"],
            source=PREFILL_COMBINE.replace("bfloat(a.", f"{out}(a."),
        )(
            inputs=[residual, contrib, inv],
            template=[("N", h), ("TOPK1", self.nsel)],
            grid=(m * h // 4, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(m, h)],
            output_dtypes=[dtype],
        )
        return y

    def __call__(self, x, inds, scores, residual=None):
        rows = x.size // self.hidden
        dtype = x.dtype
        if rows == 0:
            return mx.zeros(x.shape, dtype)
        x, scores = x.astype(mx.bfloat16), scores.astype(mx.bfloat16)
        if rows <= DECODE_ROWS:
            return self.decode(x, inds, scores, residual, dtype)
        res = mx.zeros_like(x) if residual is None else residual
        return self.prefill(
            x.reshape(rows, self.hidden),
            inds.reshape(rows, -1),
            scores.reshape(rows, -1),
            res.reshape(rows, self.hidden),
            dtype,
        ).reshape(x.shape)

    def slots(self, x, inds):
        """``x [..., hidden]``, ``inds [..., top_k]`` -> each expert's output ``[..., top_k, hidden]``."""
        h, k = self.hidden, self.top_k
        rows = x.size // h
        if rows == 0:
            return mx.zeros((*inds.shape, h), x.dtype)
        flat_x = x.reshape(rows, h).astype(mx.bfloat16)
        flat_i = inds.reshape(rows, k).astype(mx.uint32)
        ones = mx.ones((rows, k), dtype=mx.bfloat16)
        if rows <= DECODE_ROWS:
            y = self._contributions(flat_x, flat_i, ones)
            if y.dtype == mx.float32:
                y = y.reshape(rows, k, -1, h).sum(axis=2)
        else:
            contrib, inv = self._prefill_contributions(flat_x, flat_i, ones)
            y = contrib[inv]
        return y.reshape(*inds.shape, h).astype(x.dtype)
