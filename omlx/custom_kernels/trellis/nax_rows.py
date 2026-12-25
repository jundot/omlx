# SPDX-License-Identifier: Apache-2.0
"""Trellis matrix times up to 16 rows on the tensor unit, one arithmetic for every row count.

The rows always fill one 16-row tile, so a row's output does not depend on how
many rows share the launch. The input rotation runs inside the launch when
the rotated rows fit in threadgroup memory, otherwise in a launch of its own
that runs the same code one row at a time and copies the result out.

Each simdgroup streams one 16-row band of the matrix in the decode kernels'
coalesced word order (lane = group x tile column), decodes 8 tiles per step
into its own threadgroup slot as bytes, and runs 16x16x32 tensor-unit products
with the bytes as fp16 subnormals (byte * 2^-24). The epilogue matches the
decode kernels': scale back, subtract ``centre * sum(x~)``, row scale, output
Hadamard and signs. Long K splits across threadgroups and the last one of a
block sums the splits in order. At 16 rows the partial sums of a 512-input
split are half the bytes of its 4-bit weights, so a 512 rotation takes longer
splits.
"""

from __future__ import annotations

import mlx.core as mx

from ..nax_tiles import NAX_TILE_HEADER
from . import codes
from .gemv import PART_OUTPUT, ROTATE, replace_once

ROWS = 16
_STAGE_BYTES = 8 * 128 * 16
_TG_BYTES = 32768 - 256
# Fewer threadgroups leave cores of a 40-core GPU idle.
_MIN_THREADGROUPS = 64

CONSTANTS = r"""
    constexpr int T = 256;
    constexpr int W4 = W / 4, NB = W4 - 4;
    constexpr int STEPS = KR / 128;
    constexpr int NCT = (N / 128 * 8 + 3) / 4 * 4;
    constexpr int PPT = KR / 256;
    constexpr int NSB = ROT / KR;
    constexpr int M8 = KR / 8;
    constexpr int MPT = (M8 + T - 1) / T;
    constexpr int PASSES = 1;
    constexpr int RT = 1;
    const int prow = 0;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
"""

ROTATE_ONLY = r"""
    threadgroup float xs[KR];
    threadgroup half xh[XHS];
    threadgroup float xsum_t[1];
    const int tg = int(threadgroup_position_in_grid.x);
    const int split = tg % NSPLIT, row = tg / NSPLIT;
    const int k0 = split * KR;
    const int rbase = (k0 / ROT) * ROT;
    const int kh = (k0 - rbase) / KR;
    {
        constexpr int MT = 1;
        const device bfloat* x = x_in + size_t(row) * K;
ROTATE
    }
    for (int j = int(tid); j < KR; j += T) xd[size_t(row) * K + k0 + j] = xh[j];
    if (tid == 0) xsd[row * NSPLIT + split] = xsum_t[0];
"""

MAIN = r"""
    using namespace omlx_nax;
    #define BWORDG(tp, i, gw) (((const device uint*)((tp) + (4 + ((i) >> 2)) * (gw)))[(i) & 3])
    threadgroup uint4 stage[8 * 128];
    threadgroup float xsum_t[M];
    const int tg = int(threadgroup_position_in_grid.x);
    const int blk = tg / NSPLIT, split = tg % NSPLIT;
    const int k0 = split * KR;
    threadgroup uint4* st = stage + sg * 128;
    threadgroup uint2* st2 = (threadgroup uint2*)st;
    const int dg = int(lane) >> 3, dt = int(lane) & 7;
    const int wsw = (dg & 1) << 2;
    const device uint4* wrow = (const device uint4*)w + size_t(blk * 8 + int(sg)) * (K / 16) * W4;
    const short2 sc = BaseNAXFrag::get_coord();
    const int fm = sc.y, fn = sc.x;
    const int rbase_s = (fm >> 1) * 8, rlow = (4 * (fm & 1)) | (fn >> 2), rsw = ((fm >> 1) & 1) << 2;

    uint4 c; uint pv; uint e[8];
    #define LOADW(kbase) { \
        const int C = (kbase) / 16 + dt; \
        const int gw = (REM > 0 && (C >> 5) == K / 512) ? REM : 32; \
        const device uint4* tp = wrow + (C >> 5) * (W4 * 32) + (C & 31); \
        c = tp[dg * gw]; \
        pv = NB > 0 ? BWORDG(tp, dg == 0 ? 4 * NB - 1 : NB * dg - 1, gw) : tp[((dg + 3) & 3) * gw].w; \
        _Pragma("unroll") for (int i = 0; i < 8; ++i) e[i] = i < NB ? BWORDG(tp, NB * dg + i, gw) : 0u; }
    LOADW(k0)
XSOURCE
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 16, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ct_a = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto ct_c = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();
    #pragma unroll
    for (int i = 0; i < 8; ++i) ct_c[i] = 0.0f;
    for (int s = 0; s < STEPS; ++s) {
        const int kb = s * 128;
STORE
        if (s + 1 < STEPS) LOADW(k0 + kb + 128)
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const half4 a0 = *(XSPACE const half4*)(xa0 + kb + 32 * j + 16 * h);
                const half4 a1 = *(XSPACE const half4*)(xa1 + kb + 32 * j + 16 * h);
                ct_a[8 * h] = a0.x; ct_a[8 * h + 1] = a0.z; ct_a[8 * h + 2] = a0.y; ct_a[8 * h + 3] = a0.w;
                ct_a[8 * h + 4] = a1.x; ct_a[8 * h + 5] = a1.z; ct_a[8 * h + 6] = a1.y; ct_a[8 * h + 7] = a1.w;
            }
            const uint4 wq = st[j * 32 + rbase_s + (rlow ^ (rsw | j))];
            const uint wv[4] = {wq.x, wq.y, wq.z, wq.w};
            #pragma unroll
            for (int f = 0; f < 4; ++f) {
                const half2 l = as_type<half2>(wv[f] & 0x00FF00FFu);
                const half2 hh = as_type<half2>((wv[f] >> 8u) & 0x00FF00FFu);
                ct_b[4 * f] = l.x; ct_b[4 * f + 1] = l.y; ct_b[4 * f + 2] = hh.x; ct_b[4 * f + 3] = hh.y;
            }
            op.run(ct_a, ct_b, ct_c);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* zs = (threadgroup float*)stage;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m = fm + 8 * (i >> 2), rho = fn + (i & 3);
        if (m < M) zs[m * 128 + 16 * int(sg) + (rho < 8 ? 2 * rho : 2 * rho - 15)] = ct_c[i] * (64.0f * 16777216.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(sg) >= M) return;
    constexpr int MS = (M + 7) / 8;
    const int rb = 4 * int(lane);
    float z[MS][4];
    #pragma unroll
    for (int r = 0; r < MS; ++r) {
        const int m = int(sg) + 8 * r;
        if (m >= M) break;
        const float xr = CENTRE * xsum_t[m];
        const float4 v = *(threadgroup float4*)(zs + m * 128 + rb);
        z[r][0] = v.x - xr; z[r][1] = v.y - xr; z[r][2] = v.z - xr; z[r][3] = v.w - xr;
    }
    if (NSPLIT > 1) {
        device coherent(device) float4* slc = (device coherent(device) float4*)(scratch + NCT) + size_t(blk) * NSPLIT * M * 32 + lane;
        #pragma unroll
        for (int r = 0; r < MS; ++r) {
            const int m = int(sg) + 8 * r;
            if (m >= M) break;
            slc[(size_t(split) * M + m) * 32] = float4(z[r][0], z[r][1], z[r][2], z[r][3]);
        }
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        simdgroup_barrier(mem_flags::mem_device);
        uint old = 0u;
        if (lane == 0u) old = atomic_fetch_add_explicit((device atomic_uint*)scratch + blk * 8 + int(sg), 1u, memory_order_relaxed);
        old = simd_broadcast(old, 0);
        if (old != uint(NSPLIT - 1)) return;
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        #pragma unroll
        for (int r = 0; r < MS; ++r) {
            const int m = int(sg) + 8 * r;
            if (m >= M) break;
            float4 acc = float4(0.0f);
            for (int s2 = 0; s2 < NSPLIT; ++s2) acc += slc[(size_t(s2) * M + m) * 32];
            z[r][0] = acc.x; z[r][1] = acc.y; z[r][2] = acc.z; z[r][3] = acc.w;
        }
    }
    const int row0 = blk * 128 + rb;
    const uint sbo = (signs[K / 32 + (row0 >> 5)] >> (row0 & 31)) & 15u;
    #pragma unroll
    for (int r = 0; r < MS; ++r) {
        const int m = int(sg) + 8 * r;
        if (m >= M) break;
        float zz[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) zz[q] = z[r][q] * rs[row0 + q];
        fwht128_simd(zz, lane);
        #pragma unroll
        for (int q = 0; q < 4; ++q) zz[q] = ((sbo >> q) & 1u) ? -zz[q] : zz[q];
        device uint* o = (device uint*)(y + size_t(m) * N + row0);
        o[0] = f2bf(zz[0]) | (f2bf(zz[1]) << 16);
        o[1] = f2bf(zz[2]) | (f2bf(zz[3]) << 16);
    }
"""

FUSED_SOURCE = r"""
    threadgroup half xh[M * XHS];
    {
        threadgroup float* xs = (threadgroup float*)stage;
        const int rbase = (k0 / ROT) * ROT;
        const int kh = (k0 - rbase) / KR;
        constexpr int MT = M;
ROTATE
    }
    const threadgroup half* xa0 = xh + min(fm, M - 1) * XHS + fn;
    const threadgroup half* xa1 = xh + min(fm + 8, M - 1) * XHS + fn;
"""

DEVICE_SOURCE = r"""
    if (tid < uint(M)) {
        float t = 0.0f;
        for (int p = 0; p < XPARTS; ++p) t += xsd[(int(tid) * NSPLIT + split) * XPARTS + p];
        xsum_t[tid] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device half* xa0 = xd + size_t(min(fm, M - 1)) * K + k0 + fn;
    const device half* xa1 = xd + size_t(min(fm + 8, M - 1)) * K + k0 + fn;
"""

ROTATE_ROWS = r"""
    {
        constexpr int VPL = ROT / 32;
        constexpr int NBK = KR / ROT;
        for (int t = int(sg); t < MT * NBK; t += T / 32) {
            const int mt = t / NBK;
            const device uint16_t* xm = (const device uint16_t*)x + size_t(mt) * K;
            const int j0 = (t % NBK) * ROT + int(lane) * VPL;
            const uint sbits = signs[j0 >> 5] >> (j0 & 31);
            float u[VPL];
            #pragma unroll
            for (int r = 0; r < VPL; ++r) {
                const float v = as_type<float>(uint(xm[j0 + r]) << 16);
                u[r] = ((sbits >> r) & 1u) ? -v : v;
            }
            if (lane == 0u) xs[t] = float(ROT) * u[0];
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
            for (int r = 0; r < VPL; ++r) xh[mt * XHS + j0 + r] = half(u[r] * (1.0f / 64.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < uint(MT)) {
            float t = 0.0f;
            for (int b = 0; b < NBK; ++b) t += xs[tid * NBK + b];
            xsum_t[tid] = t;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

_KERNELS: dict = {}


def _rotate(small: bool) -> str:
    return ROTATE_ROWS if small else ROTATE.replace("xh[mt * KR", "xh[mt * XHS")


def _store(code: str) -> str:
    lines = []
    for pair in range(2):
        for kq in range(4):
            first, second = 8 * pair + kq, 8 * pair + 4 + kq
            lines.append(
                f"        {{ uint d0, d1; {{ {codes.quad_d(code, first)} d0 = d; }} "
                f"{{ {codes.quad_d(code, second)} d1 = d; }}\n"
                f"          st2[2 * ((dt >> 1) * 32 + dg * 8 + ({4 * pair | kq} ^ (wsw | (dt >> 1)))) + (dt & 1)] = uint2(d0, d1); }}"
            )
    return "\n".join(lines)


def _kernel(code: str, small: bool, fused: bool, parts: int):
    key = (code, small, fused, parts)
    if key not in _KERNELS:
        if fused:
            xsource = FUSED_SOURCE.replace("ROTATE", _rotate(small))
            inputs, space = ["w", "x", "signs", "rs"], "threadgroup"
        else:
            xsource, space = DEVICE_SOURCE, "device"
            inputs = ["w", "xd", "xsd", "signs", "rs"]
        source = MAIN.replace("XSOURCE", xsource).replace("XSPACE", space)
        source = source.replace("STORE", _store(code))
        source = CONSTANTS + source.replace("CENTRE", codes.centre_literal(code))
        if parts > 1:
            source = replace_once(
                source,
                "(device uint*)(y + size_t(m) * N + row0)",
                PART_OUTPUT[parts].replace("prow + mt", "m").replace("RT", "M"),
            )
        _KERNELS[key] = mx.fast.metal_kernel(
            name=f"omlx_trellis_nax_rows_{code}_p{parts}{'_s' if small else ''}{'_f' if fused else ''}",
            input_names=inputs,
            output_names=["y", "scratch"],
            header=NAX_TILE_HEADER + codes.HELPERS,
            source=source,
        )
    return _KERNELS[key]


def _rotate_kernel(small: bool):
    key = ("rotate", small)
    if key not in _KERNELS:
        _KERNELS[key] = mx.fast.metal_kernel(
            name=f"omlx_trellis_nax_rows_rotate{'_s' if small else ''}",
            input_names=["x_in", "signs"],
            output_names=["xd", "xsd"],
            header=codes.HELPERS,
            source=CONSTANTS + ROTATE_ONLY.replace("ROTATE", _rotate(small)),
        )
    return _KERNELS[key]


def _slice(n: int, k: int, kr: int) -> int:
    if kr != 512:
        return kr
    return max(
        s
        for s in range(kr, k + 1, kr)
        if k % s == 0 and (s == kr or n // 128 * (k // s) >= _MIN_THREADGROUPS)
    )


class NaxRows:
    """``x [m, K] bf16 -> y [m, N] bf16`` through one trellis matrix on
    the tensor unit, with the input rotation, row scales and signs of
    ``gemv.DenseDecode`` ``decode``."""

    def __init__(self, decode):
        self.decode = decode
        self.kr = _slice(decode.n, decode.k, decode.kr)
        self.xhs = decode.kr + 8

    def _fused(self, m: int) -> bool:
        return (
            self.kr == self.decode.kr
            and _STAGE_BYTES + m * (2 * self.xhs + 4) <= _TG_BYTES
        )

    def __call__(self, x: mx.array) -> mx.array:
        return self.parts(x)[0]

    def parts(self, x: mx.array) -> list[mx.array]:
        """One output per part of the matrix ``gemv.GroupDecode`` stacks."""
        if x.shape[0] <= ROWS:
            return self._tile(x)
        tiles = [self._tile(x[i : i + ROWS]) for i in range(0, x.shape[0], ROWS)]
        return [mx.concatenate(part) for part in zip(*tiles)]

    def _tile(self, x: mx.array) -> list[mx.array]:
        d = self.decode
        m, nblk, nsplit = x.shape[0], d.n // 128, d.k // self.kr
        nrot = d.k // d.kr
        small = d.rot_in < 512
        shared = [
            ("N", d.n),
            ("K", d.k),
            ("W", codes.SPEC[d.code]["W"]),
            ("REM", d.k // 16 % 32),
            ("ROT", d.rot_in),
            ("XHS", self.xhs),
        ]
        if self._fused(m):
            inputs = [x]
        else:
            inputs = _rotate_kernel(small)(
                inputs=[x, d.signs],
                template=[*shared, ("KR", d.kr), ("NSPLIT", nrot)],
                grid=(m * nrot * 256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(m, d.k), (m * nrot,)],
                output_dtypes=[mx.float16, mx.float32],
            )
        floats = (nblk * 8 + 3) // 4 * 4 + nblk * nsplit * m * 128 if nsplit > 1 else 0
        y = _kernel(d.code, small, self._fused(m), len(d.parts))(
            inputs=[d.words, *inputs, d.signs, d.rs],
            template=[
                *shared,
                ("KR", self.kr),
                ("NSPLIT", nsplit),
                ("XPARTS", nrot // nsplit),
                ("M", m),
                ("N0", d.parts[0]),
                ("N1", d.parts[1] if len(d.parts) > 2 else 0),
                ("N2", d.parts[2] if len(d.parts) > 3 else 0),
            ],
            grid=(nblk * nsplit * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(m * d.n,), (max(floats, 1),)],
            output_dtypes=[mx.bfloat16, mx.float32],
            init_value=0 if floats else None,
        )[0]
        return d.views(y, (m,))
