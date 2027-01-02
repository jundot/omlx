# SPDX-License-Identifier: Apache-2.0
"""Decode-time trellis matrix-vector kernels.

Compute ``y = osign * H128(s_row * unit * (q - centre) @ x~)``
with ``x~ = H_rot(isign * x)``. Each threadgroup decodes 128 output rows x KR
inputs of trellis words, and the last threadgroup of a row block to finish
sums the K splits and applies the row scale, output Hadamard and signs.
Passes of up to four rows rotate their inputs in the threadgroup. Wider
passes share a separate rotation across output blocks with the same K split.
"""

from __future__ import annotations

import functools
import itertools
import math

import mlx.core as mx
import mlx.nn as nn

from ...patches import live_rows
from . import codes

ROTATION_SETUP = r"""
    constexpr int T = 256;
    constexpr int PPT = KR / 256;
    constexpr int NSB = ROT / KR;
    constexpr int M8 = KR / 8;
    constexpr int MPT = (M8 + T - 1) / T;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const int k0 = split * KR;
    const int rbase = (k0 / ROT) * ROT;
    const int kh = (k0 - rbase) / KR;
    threadgroup float xs[KR];
"""

ROTATE = r"""
    for (int mt = 0; mt < MT; ++mt) {
        const device uint16_t* xm = (const device uint16_t*)x + size_t(PASSES > 1 ? min(prow + mt, RT - 1) : mt) * K;
        {
            float u[PPT];
            const int jl = (int(tid) >> 5) * M8 + int(lane) * PPT;
            #pragma unroll
            for (int r = 0; r < PPT; ++r) u[r] = 0.0f;
            #pragma unroll
            for (int sb = 0; sb < NSB; ++sb) {
                const int j0 = rbase + sb * KR + jl;
                const uint sbits = signs[j0 >> 5] >> (j0 & 31);
                const uint nb = popcount(uint(kh & sb)) & 1u;
                const device uint* xp = (const device uint*)(xm + j0);
                #pragma unroll
                for (int r2 = 0; r2 < PPT / 2; ++r2) {
                    const uint p = xp[r2];
                    const float v0 = as_type<float>(p << 16), v1 = as_type<float>(p & 0xFFFF0000u);
                    u[2 * r2] += (((sbits >> (2 * r2)) & 1u) ^ nb) ? -v0 : v0;
                    u[2 * r2 + 1] += (((sbits >> (2 * r2 + 1)) & 1u) ^ nb) ? -v1 : v1;
                }
            }
            if (tid == 0) xsum_t[mt] = float(KR) * u[0];
            #pragma unroll
            for (int h = 1; h < PPT; h <<= 1) {
                #pragma unroll
                for (int r = 0; r < PPT; ++r) {
                    if ((r & h) == 0) {
                        const float a = u[r], b = u[r + h];
                        u[r] = a + b;
                        u[r + h] = a - b;
                    }
                }
            }
            #pragma unroll
            for (uint dl = 1; dl < 32u; dl <<= 1) {
                const bool up = (lane & dl) != 0u;
                #pragma unroll
                for (int r = 0; r < PPT; ++r) {
                    const float yv = simd_shuffle_xor(u[r], dl);
                    u[r] = up ? yv - u[r] : u[r] + yv;
                }
            }
            #pragma unroll
            for (int r = 0; r < PPT; ++r) xs[jl + r] = u[r];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int mi = 0; mi < MPT; ++mi) {
            const int m = int(tid) + mi * T;
            if (m < M8) {
                float o[8];
                #pragma unroll
                for (int g = 0; g < 8; ++g) o[g] = xs[g * M8 + m];
                #pragma unroll
                for (int h = 1; h < 8; h <<= 1) {
                    #pragma unroll
                    for (int g = 0; g < 8; ++g) {
                        if ((g & h) == 0) {
                            const float a = o[g], b = o[g + h];
                            o[g] = a + b;
                            o[g + h] = a - b;
                        }
                    }
                }
                #pragma unroll
                for (int g = 0; g < 8; ++g) xh[mt * KR + g * M8 + m] = half(o[g] * (1.0f / 64.0f));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

ROTATE_ONCE = (
    r"""
    constexpr int MT = 1, PASSES = 1, prow = 0;
    const int tg = int(threadgroup_position_in_grid.x);
    const int split = tg / PADDED;
    const int row = min(tg % PADDED, RT - 1);
    const device bfloat* x = input + size_t(row) * K;
    device half* xh = xd + size_t(tg) * KR;
    device float* xsum_t = xsd + tg;
"""
    + ROTATION_SETUP
    + ROTATE
)

ROTATE_SMALL = r"""
    for (int mt = 0; mt < MT; ++mt) {
        const device uint16_t* xm = (const device uint16_t*)x + size_t(PASSES > 1 ? min(prow + mt, RT - 1) : mt) * K;
        constexpr int VPL = ROT / 32;
        float part = 0.0f;
        for (int b = int(sg); b < KR / ROT; b += T / 32) {
            const int j0 = b * ROT + int(lane) * VPL;
            const uint sbits = signs[j0 >> 5] >> (j0 & 31);
            float u[VPL];
            #pragma unroll
            for (int r = 0; r < VPL; ++r) {
                const float v = as_type<float>(uint(xm[j0 + r]) << 16);
                u[r] = ((sbits >> r) & 1u) ? -v : v;
            }
            part += float(ROT) * u[0];
            #pragma unroll
            for (int h = 1; h < VPL; h <<= 1) {
                #pragma unroll
                for (int r = 0; r < VPL; ++r) {
                    if ((r & h) == 0) {
                        const float a = u[r], b2 = u[r + h];
                        u[r] = a + b2;
                        u[r + h] = a - b2;
                    }
                }
            }
            #pragma unroll
            for (uint dl = 1; dl < 32u; dl <<= 1) {
                const bool up = (lane & dl) != 0u;
                #pragma unroll
                for (int r = 0; r < VPL; ++r) {
                    const float yv = simd_shuffle_xor(u[r], dl);
                    u[r] = up ? yv - u[r] : u[r] + yv;
                }
            }
            #pragma unroll
            for (int r = 0; r < VPL; ++r) xh[mt * KR + j0 + r] = half(u[r] * (1.0f / 64.0f));
        }
        if (lane == 0u) xs[sg] = part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float t = 0.0f;
            for (int q = 0; q < T / 32; ++q) t += xs[q];
            xsum_t[mt] = t;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

PREFETCH = r"""
    const int gw0 = (REM > 0 && MI == 1) ? REM : 32;
    const bool live0 = gw0 == 32 || int(lane) < REM;
    uint4 cn = live0 ? tbase[0] : uint4(0u);
    uint pn = live0 ? BWORDG(tbase, 4 * NB - 1, gw0) : 0u;
    uint en[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) en[i] = (live0 && i < NB) ? BWORDG(tbase, i, gw0) : 0u;
"""

NEXT_GROUP = r"""
        const uint4 c = cn;
        const uint pv = pn;
        uint e[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) e[i] = en[i];
        if (it + 1 < 4 * MI) {
            const int g1 = (it + 1) / MI, m1 = (it + 1) % MI;
            const int gw = (REM > 0 && m1 == MI - 1) ? REM : 32;
            const bool live1 = gw == 32 || int(lane) < REM;
            const device uint4* tp = tbase + m1 * (W4 * 32);
            cn = live1 ? tp[g1 * gw] : uint4(0u);
            pn = !live1 ? 0u : NB > 0 ? BWORDG(tp, g1 == 0 ? 4 * NB - 1 : NB * g1 - 1, gw) : tp[((g1 + 3) & 3) * gw].w;
            #pragma unroll
            for (int i = 0; i < 8; ++i) en[i] = (live1 && i < NB) ? BWORDG(tp, NB * g1 + i, gw) : 0u;
        }
"""

REDUCE_QUADS = r"""
                float r2[2];
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const float sd = g4 ? a4[ACC + i] : a4[ACC + i + 2];
                    const float kp = g4 ? a4[ACC + i + 2] : a4[ACC + i];
                    r2[i] = kp + simd_shuffle_xor(sd, 16);
                }
                float r1 = (g3 ? r2[1] : r2[0]) + simd_shuffle_xor(g3 ? r2[0] : r2[1], 8);
                r1 += simd_shuffle_xor(r1, 4);
                r1 += simd_shuffle_xor(r1, 2);
                r1 += simd_shuffle_xor(r1, 1);
                if ((lane & 7u) == 0u) zp[ZROW * ROWS + tr * 16 + 4 * g + int((lane >> 3) & 3u)] = r1;
                a4[ACC] = 0.0f; a4[ACC + 1] = 0.0f; a4[ACC + 2] = 0.0f; a4[ACC + 3] = 0.0f;
"""

MAIN_1 = (
    r"""
    float a4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool g4 = (lane & 16u) != 0u, g3 = (lane & 8u) != 0u;
    for (int it = 0; it < 4 * MI; ++it) {
        const int g = it / MI, m = it % MI;
"""
    + NEXT_GROUP
    + r"""
        if (REM == 0 || m != MI - 1 || int(lane) < REM) {
            const threadgroup uint4* xq = (const threadgroup uint4*)(xh + 16 * (32 * m + int(lane)));
            const uint4 h0 = xq[0], h1 = xq[1];
            const uint hw[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
            float xv[16];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const half2 hv = as_type<half2>(hw[j]);
                xv[2 * j] = float(hv.x);
                xv[2 * j + 1] = float(hv.y);
            }
            group_fma(pv, c, e, xv, a4);
        }
        if (m == MI - 1) {
"""
    + REDUCE_QUADS.replace("ACC", "0").replace("ZROW", "0")
    + r"""
        }
    }
"""
)

MAIN_M = (
    r"""
    float a4[MT * 4];
    #pragma unroll
    for (int i = 0; i < MT * 4; ++i) a4[i] = 0.0f;
    const bool g4 = (lane & 16u) != 0u, g3 = (lane & 8u) != 0u;
    for (int it = 0; it < 4 * MI; ++it) {
        const int g = it / MI, m = it % MI;
"""
    + NEXT_GROUP
    + r"""
        if (REM == 0 || m != MI - 1 || int(lane) < REM) {
            const int cc = 32 * m + int(lane);
            half xv[MT * 16];
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const threadgroup uint4* xq = (const threadgroup uint4*)(xh + mt * KR + 16 * cc);
                const uint4 h0 = xq[0], h1 = xq[1];
                const uint hw[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const half2 hv = as_type<half2>(hw[j]);
                    xv[mt * 16 + 2 * j] = hv.x;
                    xv[mt * 16 + 2 * j + 1] = hv.y;
                }
            }
            group_fma(pv, c, e, xv, a4);
        }
        if (m == MI - 1) {
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
"""
    + REDUCE_QUADS.replace("ACC", "mt * 4").replace("ZROW", "mt")
    + r"""
            }
        }
    }
"""
)

SOURCE = r"""
    constexpr int TR = 8;
    constexpr int ROWS = 128;
    constexpr int NSPLIT = K / KR;
    constexpr int NBLK4 = (N / ROWS + 3) / 4 * 4;
    constexpr int MI = (KR + 511) / 512;
    constexpr int W4 = W / 4;
    constexpr int NB = W4 - 4;
    #define BWORDG(tp, i, gw) (((const device uint*)((tp) + (4 + ((i) >> 2)) * (gw)))[(i) & 3])
    threadgroup float zp[MT * ROWS];

    const uint sg = simdgroup_index_in_threadgroup;
    const int tg0 = int(threadgroup_position_in_grid.x);
    const int pass = PASSES > 1 ? tg0 / (N / ROWS * NSPLIT) : 0;
    const int tg = PASSES > 1 ? tg0 % (N / ROWS * NSPLIT) : tg0;
    const int prow = pass * MT;
    device float* scratch = (device float*)(y + RT * N)
        + size_t(pass) * (NBLK4 + N / ROWS * NSPLIT * MT * ROWS);
    const int blk = tg / NSPLIT, split = tg % NSPLIT;
SETUP
    const int tr = int(sg);
    const int R = blk * TR + tr;
    const device uint4* tbase = (const device uint4*)w + size_t(R) * (K / 16) * W4 + (k0 >> 9) * (W4 * 32) + lane;
PREFETCH
ROTATE
MAIN
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0u) return;
    const int rb = 4 * int(lane);
    float z[MT * 4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        #pragma unroll
        for (int q = 0; q < 4; ++q) z[mt * 4 + q] = 64.0f * zp[mt * ROWS + rb + q] * 16777216.0f - CENTRE * xsum_t[mt];
    }
    if (NSPLIT > 1) {
        device coherent(device) float4* slc =
            (device coherent(device) float4*)(scratch + NBLK4 + (size_t(blk) * NSPLIT) * (MT * ROWS) + rb);
        device atomic_uint* ct = (device atomic_uint*)scratch;
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt)
            slc[(size_t(split) * MT + mt) * 32] = float4(z[mt * 4], z[mt * 4 + 1], z[mt * 4 + 2], z[mt * 4 + 3]);
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        simdgroup_barrier(mem_flags::mem_device);
        uint old = 0u;
        if (lane == 0u) old = atomic_fetch_add_explicit(ct + blk, 1u, memory_order_relaxed);
        old = simd_broadcast(old, 0);
        if (old != uint(NSPLIT - 1)) return;
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            float4 acc = float4(0.0f);
            for (int s2 = 0; s2 < NSPLIT; ++s2) acc += slc[(size_t(s2) * MT + mt) * 32];
            z[mt * 4] = acc.x; z[mt * 4 + 1] = acc.y; z[mt * 4 + 2] = acc.z; z[mt * 4 + 3] = acc.w;
        }
    }
    const int row0 = blk * ROWS + rb;
    const uint sbo = (signs[K / 32 + (row0 >> 5)] >> (row0 & 31)) & 15u;
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        float zz[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) zz[q] = z[mt * 4 + q] * rs[row0 + q];
        fwht128_simd(zz, lane);
        #pragma unroll
        for (int q = 0; q < 4; ++q) zz[q] = ((sbo >> q) & 1u) ? -zz[q] : zz[q];
        device uint* o = (device uint*)(y + size_t(prow + mt) * N + row0);
        if (PASSES == 1 || prow + mt < RT) {
            o[0] = f2bf(zz[0]) | (f2bf(zz[1]) << 16);
            o[1] = f2bf(zz[2]) | (f2bf(zz[3]) << 16);
        }
    }
"""

DENSE_ROWS = r"""
    const uint lane = thread_position_in_threadgroup.x;
    const int n = int(threadgroup_position_in_grid.x);
    const int r = int(threadgroup_position_in_grid.y);
    const device bfloat4* xr = (const device bfloat4*)(x + size_t(r) * K);
    const device bfloat4* wr = (const device bfloat4*)(w + size_t(n) * K);
    float acc = 0.0f;
    for (int i = int(lane); i < K / 4; i += 32) {
        const float4 a = float4(xr[i]), b = float4(wr[i]);
        acc = fma(a.x, b.x, acc);
        acc = fma(a.y, b.y, acc);
        acc = fma(a.z, b.z, acc);
        acc = fma(a.w, b.w, acc);
    }
    acc = simd_sum(acc);
    if (lane == 0) OUT = bfloat(acc);
"""

MAX_ROWS = 4
_WIDE_ROWS = 8
TARGET_TGS = 192
MAX_PASSES = 4
_KERNELS: dict = {}


_PART_OUTPUT = {
    2: "row0 < N0 ? (device uint*)(y + size_t(prow + mt) * N0 + row0) : (device uint*)(y + RT * N0 + size_t(prow + mt) * (N - N0) + row0 - N0)",
    3: "row0 < N0 ? (device uint*)(y + size_t(prow + mt) * N0 + row0) : row0 < N0 + N1 ? (device uint*)(y + RT * N0 + size_t(prow + mt) * N1 + row0 - N0) : (device uint*)(y + RT * (N0 + N1) + size_t(prow + mt) * (N - N0 - N1) + row0 - N0 - N1)",
    4: "row0 < N0 ? (device uint*)(y + size_t(prow + mt) * N0 + row0) : row0 < N0 + N1 ? (device uint*)(y + RT * N0 + size_t(prow + mt) * N1 + row0 - N0) : row0 < N0 + N1 + N2 ? (device uint*)(y + RT * (N0 + N1) + size_t(prow + mt) * N2 + row0 - N0 - N1) : (device uint*)(y + RT * (N0 + N1 + N2) + size_t(prow + mt) * (N - N0 - N1 - N2) + row0 - N0 - N1 - N2)",
}


def part_output(parts: int, row: str, total: str) -> str:
    """Metal output pointer expression for ``parts`` (2..4) stacked sibling matrices."""
    return _PART_OUTPUT[parts].replace("prow + mt", row).replace("RT", total)


def replace_once(source: str, old: str, new: str) -> str:
    """``source`` with ``new`` in place of ``old``, which must occur exactly once."""
    count = source.count(old)
    if count != 1:
        raise ValueError(f"trellis kernel source has {count} copies of {old!r}")
    return source.replace(old, new)


def passes(rows: int, width: int = MAX_ROWS) -> int:
    """How many passes of at most ``width`` rows one launch runs for ``rows``
    rows, or 0 for more rows than one launch takes."""
    return -(-rows // width) if rows <= MAX_ROWS * MAX_PASSES else 0


@functools.cache
def _rotate_kernel():
    return mx.fast.metal_kernel(
        name="omlx_trellis_gemv_rotate",
        input_names=["input", "signs"],
        output_names=["xd", "xsd"],
        source=ROTATE_ONCE,
    )


def _kernel(code: str, rows: int, parts: int = 1, small: bool = False):
    key = (code, rows, parts, small)
    if key not in _KERNELS:
        main = MAIN_1 if rows == 1 else MAIN_M
        if rows > MAX_ROWS:
            setup = r"""
    const uint lane = thread_index_in_simdgroup;
    const int k0 = split * KR;
    const int offset = (split * PASSES + pass) * MT;
    const device half* xh = xd + offset * KR;
    const auto xsum_t = xsd + offset;
"""
            rotate = ""
            main = main.replace("threadgroup uint4", "device uint4")
            inputs = ["w", "xd", "xsd", "signs", "rs"]
        else:
            setup = (
                ROTATION_SETUP
                + r"""
    threadgroup half xh[MT * KR];
    threadgroup float xsum_t[MT];
"""
            )
            rotate = ROTATE_SMALL if small else ROTATE
            inputs = ["w", "x", "signs", "rs"]
        source = (
            SOURCE.replace("SETUP", setup)
            .replace("PREFETCH", PREFETCH)
            .replace("ROTATE", rotate)
            .replace("MAIN", main)
            .replace("CENTRE", codes.centre_literal(code))
        )
        if parts > 1:
            source = replace_once(
                source,
                "(device uint*)(y + size_t(prow + mt) * N + row0)",
                _PART_OUTPUT[parts],
            )
        _KERNELS[key] = live_rows.kernel(
            row="int(threadgroup_position_in_grid.x) / (N / 128 * (K / KR)) * MT",
            rows=live_rows.template_rows("RT"),
            name=f"omlx_trellis_gemv_{code}_m{rows}_p{parts}{'_s' if small else ''}",
            input_names=inputs,
            output_names=["y"],
            header=codes.HELPERS + codes.group_fma(code, rows),
            source=source,
        )
    return _KERNELS[key]


def row_scales(rscale, rot_in: int, rot_out: int) -> mx.array:
    rs = mx.array(rscale).astype(mx.float32) * (
        1 / math.sqrt(rot_in) / math.sqrt(rot_out)
    )
    mx.eval(rs)
    return rs


@functools.lru_cache(maxsize=4096)
def int_input(*values: int) -> mx.array:
    """A small int32 kernel input holding ``values``, made once per value tuple."""
    a = mx.array(values, dtype=mx.int32)
    mx.eval(a)
    return a


class DenseDecode:
    """``x [..., K] bf16 -> y [..., N] bf16`` through one trellis matrix, for
    the row counts ``passes`` accepts. Every pass decodes the matrix for its
    own rows (the last pass may hold fewer), and in a live verify window a pass
    past the live rows is skipped."""

    def __init__(self, code, n, k, words, rs, isign, osign, rot_in, parts=None):
        self.parts = parts or (n,)
        if (
            any(p % 128 for p in self.parts)
            or n % 128
            or k % 128
            or k % rot_in
            or rot_in & (rot_in - 1)
            or not 128 <= rot_in <= 4096
            or (k % 512 == 0 and rot_in < 512)
            or (k % 512 and k > 2560)
        ):
            raise ValueError(
                f"trellis decode needs N % 128 == 0, K % 128 == 0 (below 2560 when "
                f"K % 512 != 0) and a power-of-two input rotation of 128..4096 "
                f"dividing K (512 and up when it can), got [{n}, {k}] rot {rot_in}"
            )
        self.code, self.n, self.k, self.rot_in = code, n, k, rot_in
        self.kr = k if k % 512 else min(2048 if k >= 8192 else 1024, rot_in)
        self._wide = k % 512 == 0 and n // 128 * (k // self.kr) >= TARGET_TGS
        self.words, self.rs = words, rs
        self.signs = mx.concatenate([isign, osign])
        mx.eval(self.signs)
        self._plans = {}
        self._starts = (0, *itertools.accumulate(self.parts))[:-1]

    def __call__(self, x: mx.array) -> mx.array:
        return self._launch(x)[0]

    def _plan(self, rows: int, live: bool) -> tuple:
        wide = rows > MAX_ROWS and self._wide and not live
        key = (rows, wide)
        plan = self._plans.get(key)
        if plan is None:
            nblk, nsplit = self.n // 128, self.k // self.kr
            count = passes(rows, _WIDE_ROWS if wide else MAX_ROWS)
            each = -(-rows // count)
            rotation = None
            if wide:
                padded = count * each
                rotation = dict(
                    template=[
                        ("K", self.k),
                        ("KR", self.kr),
                        ("ROT", self.rot_in),
                        ("RT", rows),
                        ("PADDED", padded),
                    ],
                    grid=(padded * nsplit * 256, 1, 1),
                    threadgroup=(256, 1, 1),
                    output_shapes=[(padded * self.k,), (padded * nsplit,)],
                    output_dtypes=[mx.float16, mx.float32],
                )
            floats = (nblk + 3) // 4 * 4 + nblk * nsplit * each * 128
            plan = self._plans[key] = (
                rotation,
                _kernel(self.code, each, len(self.parts), self.rot_in < 512),
                [
                    ("N", self.n),
                    ("K", self.k),
                    ("KR", self.kr),
                    ("ROT", self.rot_in),
                    ("REM", self.k // 16 % 32),
                    ("W", codes.SPEC[self.code]["W"]),
                    ("MT", each),
                    ("RT", rows),
                    ("PASSES", count),
                    ("N0", self.parts[0]),
                    ("N1", self.parts[1] if len(self.parts) > 2 else 0),
                    ("N2", self.parts[2] if len(self.parts) > 3 else 0),
                ],
                (count * nblk * nsplit * 256, 1, 1),
                count * floats if nsplit > 1 else 0,
            )
        return plan

    def _launch(self, x: mx.array) -> list[mx.array]:
        rows = x.size // self.k
        live = live_rows.active(rows)
        rotation, kernel, tmpl, grid, floats = self._plan(rows, live)
        inputs = (
            _rotate_kernel()(inputs=[x, self.signs], **rotation) if rotation else [x]
        )
        (out,) = kernel(
            inputs=[self.words, *inputs, self.signs, self.rs],
            template=tmpl,
            grid=grid,
            threadgroup=(256, 1, 1),
            output_shapes=[(rows * self.n + 2 * floats,)],
            output_dtypes=[mx.bfloat16],
            init_value=0 if floats or live else None,
        )
        lead = x.shape[:-1]
        return [
            mx.as_strided(out, (*lead, p), offset=rows * start)
            for p, start in zip(self.parts, self._starts)
        ]


class GroupDecode(DenseDecode):
    """Sibling matrices stacked along N with one input: ``x [..., K] -> (y_i [..., N_i])`` in one launch."""

    def __call__(self, x: mx.array) -> list[mx.array]:
        return self._launch(x)


class DenseRows(nn.Module):
    """``x @ weight.T`` for a narrow bf16 projection, every row with the arithmetic of one row."""

    def __init__(self, weight: mx.array, parts: tuple[int, ...] | None = None):
        super().__init__()
        self.weight = weight
        object.__setattr__(self, "_parts", parts or (weight.shape[0],))

    def __call__(self, x: mx.array) -> mx.array:
        return self.launch(x)[0]

    def launch(self, x: mx.array) -> list[mx.array]:
        """One output per part of the rows of ``weight``, in one launch."""
        n, k = self.weight.shape
        rows, parts = x.size // k, self._parts
        key = ("dense_rows", len(parts))
        if key not in _KERNELS:
            out = (
                "y[size_t(r) * N + n]"
                if len(parts) == 1
                else "*(n < N0 ? y + size_t(r) * N0 + n : y1 + size_t(r) * (N - N0) + n - N0)"
            )
            _KERNELS[key] = live_rows.kernel(
                row="int(threadgroup_position_in_grid.y)",
                rows=live_rows.grid_rows(1),
                name=f"omlx_trellis_dense_rows_p{len(parts)}",
                input_names=["x", "w"],
                output_names=["y", "y1"][: len(parts)],
                source=DENSE_ROWS.replace("OUT", out),
            )
        ys = _KERNELS[key](
            inputs=[x.reshape(rows, k).astype(mx.bfloat16), self.weight],
            template=[("K", k), ("N", n), ("N0", parts[0])],
            grid=(32 * n, rows, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(rows, p) for p in parts],
            output_dtypes=[mx.bfloat16] * len(parts),
        )
        return [y.reshape(*x.shape[:-1], p).astype(x.dtype) for y, p in zip(ys, parts)]
