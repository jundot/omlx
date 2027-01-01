# SPDX-License-Identifier: Apache-2.0
"""Trellis matrix times up to 16 rows on the tensor unit, one arithmetic for every row count.

The rows always fill one 16-row tile, so a row's output does not depend on how
many rows share the launch. For ``K % 512 == 0``, a rotate launch writes the
rotated fp16 input once (shared across siblings with the same input signs) and
the tensor-unit launch sweeps K with adaptive 512-block splitting. Narrower
``K % 512 != 0`` matrices keep their single-split rotation path.
"""

from __future__ import annotations

import itertools

import mlx.core as mx

from ..nax_tiles import NAX_TILE_HEADER
from . import codes, gemv

ROWS = 16
_STAGE_BYTES = 8 * 128 * 16
_TG_BYTES = 32768 - 256
_TARGET_TGS = 192

ROT_FULL = r"""
    constexpr int KR = 512;
    constexpr int PPT = 2;
    constexpr int NSB = ROT / KR;
    constexpr int M8 = 64;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const int tg = int(threadgroup_position_in_grid.x);
    const int nblk_k = K / 512;
    const int bk = tg % nblk_k, row = tg / nblk_k;
    const int k0 = bk * 512;
    const int rbase = (k0 / ROT) * ROT;
    const int kh = (k0 - rbase) / 512;
    threadgroup float xs[512];
    const device uint16_t* xm = (const device uint16_t*)x_in + size_t(row) * K;
    float u[PPT];
    const int jl = (int(tid) >> 5) * M8 + int(lane) * PPT;
    #pragma unroll
    for (int r = 0; r < PPT; ++r) u[r] = 0.0f;
    #pragma unroll
    for (int sb = 0; sb < NSB; ++sb) {
        const int j0 = rbase + sb * KR + jl;
        const uint sbits = signs[j0 >> 5] >> (j0 & 31);
        const uint nb = popcount(uint(kh & sb)) & 1u;
        const uint p = ((const device uint*)(xm + j0))[0];
        const float v0 = as_type<float>(p << 16), v1 = as_type<float>(p & 0xFFFF0000u);
        u[0] += ((sbits & 1u) ^ nb) ? -v0 : v0;
        u[1] += (((sbits >> 1) & 1u) ^ nb) ? -v1 : v1;
    }
    if (tid == 0) xsd[row * nblk_k + bk] = 512.0f * u[0];
    { const float a = u[0], b = u[1]; u[0] = a + b; u[1] = a - b; }
    #pragma unroll
    for (uint dl = 1; dl < 32u; dl <<= 1) {
        const bool up = (lane & dl) != 0u;
        #pragma unroll
        for (int r = 0; r < PPT; ++r) {
            const float yv = simd_shuffle_xor(u[r], dl);
            u[r] = up ? yv - u[r] : u[r] + yv;
        }
    }
    xs[jl] = u[0]; xs[jl + 1] = u[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(tid) < M8) {
        float o[8];
        #pragma unroll
        for (int g = 0; g < 8; ++g) o[g] = xs[g * M8 + int(tid)];
        #pragma unroll
        for (int h = 1; h < 8; h <<= 1)
            #pragma unroll
            for (int g = 0; g < 8; ++g)
                if ((g & h) == 0) { const float a = o[g], b = o[g + h]; o[g] = a + b; o[g + h] = a - b; }
        #pragma unroll
        for (int g = 0; g < 8; ++g) xd[size_t(row) * K + k0 + g * M8 + int(tid)] = half(o[g] * (1.0f / 64.0f));
    }
"""

ROTATE_ROWS = r"""
    {
        constexpr int VPL = ROT / 32;
        constexpr int NBK = K / ROT;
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

ROTATE_SMALL_ONLY = (
    r"""
    constexpr int T = 256;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup float xs[K];
    threadgroup half xh[XHS];
    threadgroup float xsum_t[1];
    const int row = int(threadgroup_position_in_grid.x);
    {
        constexpr int MT = 1;
        const device bfloat* x = x_in + size_t(row) * K;
"""
    + ROTATE_ROWS
    + r"""
    }
    for (int j = int(tid); j < K; j += T) xd[size_t(row) * K + j] = xh[j];
    if (tid == 0) xsd[row] = xsum_t[0];
"""
)

FUSED_SMALL_SOURCE = (
    r"""
    threadgroup half xh[(ONE ? 1 : FUSED) * XHS];
    {
        threadgroup float* xs = (threadgroup float*)stage;
        const int MT = M;
"""
    + ROTATE_ROWS
    + r"""
    }
    const threadgroup half* xa0 = xh + min(fm, M - 1) * XHS + fn;
    const threadgroup half* xa1 = xh + min(fm + 8, M - 1) * XHS + fn;
"""
)

DEVICE_SOURCE = r"""
    if (tid < uint(M)) {
        float acc = 0.0f;
        for (int b = b_begin; b < b_end; ++b) acc += xsd[tid * NBLK_SUM + b];
        xsum_t[tid] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device half* xa0 = xd + size_t(min(fm, M - 1)) * K + k_begin + fn;
    const device half* xa1 = xd + size_t(min(fm + 8, M - 1)) * K + k_begin + fn;
"""

MAIN = r"""
    using namespace omlx_nax;
    const int M = ONE ? 1 : XROWS;
    constexpr int T = 256;
    constexpr int W4 = W / 4, NB = W4 - 4;
    constexpr int NCT = (N / 128 * 8 + 3) / 4 * 4;
    #define BWORDG(tp, i, gw) (((const device uint*)((tp) + (4 + ((i) >> 2)) * (gw)))[(i) & 3])
    threadgroup uint4 stage[8 * 128];
    threadgroup float xsum_t[ONE ? 1 : 16];
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int tg = int(threadgroup_position_in_grid.x);
    const int blk = NSPLIT > 1 ? tg / NSPLIT : tg;
    const int split = NSPLIT > 1 ? tg % NSPLIT : 0;
    const int base_b = NBLK_SUM / NSPLIT, rem_b = NBLK_SUM % NSPLIT;
    const int b_begin = split * base_b + min(split, rem_b);
    const int b_end = b_begin + base_b + (split < rem_b ? 1 : 0);
    const int k_begin = NSPLIT > 1 ? b_begin * 512 : 0;
    const int steps = NSPLIT > 1 ? (b_end - b_begin) * 4 : K / 128;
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
    LOADW(k_begin)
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

    for (int s = 0; s < steps; ++s) {
        const int kb = s * 128;
STORE
        if (s + 1 < steps) LOADW(k_begin + kb + 128)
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
    constexpr int MS = ONE ? 1 : 2;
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
        device coherent(device) float4* slc =
            (device coherent(device) float4*)(scratch + NCT) + size_t(blk) * NSPLIT * M * 32 + lane;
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

ROPE = r"""
        const int d = row0 % HD;
        if (d >= HD - RD) {
            const int p = m * (RD / 2) + (d - (HD - RD)) / 2;
            for (int j = 0; j < 4; j += 2) {
                const float cs = cosv[p + j / 2], sn = sinv[p + j / 2];
                const float a = as_type<float>(f2bf(zz[j]) << 16);
                const float b = as_type<float>(f2bf(zz[j + 1]) << 16);
                zz[j] = a * cs - b * sn;
                zz[j + 1] = a * sn + b * cs;
            }
        }
"""

_KERNELS: dict = {}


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


def _kernel(code: str, fused: bool, parts: int = 1, rope: bool = False):
    key = (code, fused, parts, rope)
    if key not in _KERNELS:
        if fused:
            xsource, space, rows = FUSED_SMALL_SOURCE, "threadgroup", "x_shape[0]"
            inputs = ["w", "x", "signs", "rs"]
        else:
            xsource, space, rows = DEVICE_SOURCE, "device", "xd_shape[0]"
            inputs = ["w", "xd", "xsd", "signs", "rs"]
        source = MAIN.replace("XSOURCE", xsource).replace("XSPACE", space)
        source = source.replace("XROWS", rows).replace("STORE", _store(code))
        source = source.replace("CENTRE", codes.centre_literal(code))
        if parts > 1:
            source = gemv.replace_once(
                source,
                "(device uint*)(y + size_t(m) * N + row0)",
                gemv.part_output(parts, "m", "M"),
            )
        if rope:
            store = "        device uint* o ="
            source = gemv.replace_once(source, store, ROPE + store)
            inputs = [*inputs, "cosv", "sinv"]
        _KERNELS[key] = mx.fast.metal_kernel(
            name=f"omlx_trellis_nax_rows_{code}{'_f' if fused else ''}_p{parts}{'_rope' if rope else ''}",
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
            source=ROTATE_SMALL_ONLY if small else ROT_FULL,
        )
    return _KERNELS[key]


def nsplit_for(n: int, k: int, kr: int) -> int:
    """Balanced K-block split count targeting full GPU occupancy without excess scratch."""
    nblk, nblk_k = n // 128, k // kr
    want = min(nblk_k, max(1, (_TARGET_TGS + nblk - 1) // nblk))
    if want == 1 or nblk_k % want == 0:
        return want
    lo, hi = max(2, want - 1), min(nblk_k, want + 2)
    divisors = [s for s in range(lo, hi + 1) if nblk_k % s == 0]
    return min(divisors, key=lambda s: abs(s - want)) if divisors else want


class NaxRows:
    """``x [m <= 16, K] bf16 -> y [m, N] bf16`` through one trellis matrix or
    stacked sibling group on the tensor unit, using ``decode``'s tensors."""

    def __init__(self, decode):
        self.decode = decode
        self.small = decode.rot_in < 512
        self.xhs = decode.k + 8
        room = (_TG_BYTES - _STAGE_BYTES) // (2 * self.xhs + 4)
        self.fused_rows = min(ROWS, room) if self.small else 0
        self.nsplit = nsplit_for(decode.n, decode.k, decode.kr)
        self._starts = (0, *itertools.accumulate(decode.parts))[:-1]

    def _fused(self, m: int) -> bool:
        return m <= self.fused_rows

    def rotate(self, x: mx.array) -> tuple[mx.array, mx.array]:
        """Rotate ``x [m, K] bf16`` once into ``(xd [m, K] fp16, xsd)``."""
        d = self.decode
        m = x.shape[0]
        if self.small:
            return _rotate_kernel(True)(
                inputs=[x, d.signs],
                template=[("K", d.k), ("ROT", d.rot_in), ("XHS", self.xhs)],
                grid=(m * 256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(m, d.k), (m,)],
                output_dtypes=[mx.float16, mx.float32],
            )
        nblk_k = d.k // 512
        return _rotate_kernel(False)(
            inputs=[x, d.signs],
            template=[("K", d.k), ("ROT", d.rot_in)],
            grid=(m * nblk_k * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(m, d.k), (m * nblk_k,)],
            output_dtypes=[mx.float16, mx.float32],
        )

    def launch(
        self,
        x: mx.array,
        rotated: tuple[mx.array, mx.array] | None = None,
        rope: tuple[mx.array, mx.array, int] | None = None,
    ) -> list[mx.array]:
        """The outputs of every stacked matrix. ``rope`` (cos, sin [m, RD / 2], HD)
        turns the last RD of every HD columns of a lone matrix, pair by pair."""
        d = self.decode
        m, nblk, nsplit = x.shape[0], d.n // 128, self.nsplit
        fused = rotated is None and self._fused(m)
        inputs = (
            [x] if fused else list(rotated if rotated is not None else self.rotate(x))
        )
        parts = d.parts
        tmpl = [
            ("N", d.n),
            ("K", d.k),
            ("W", codes.SPEC[d.code]["W"]),
            ("REM", d.k // 16 % 32),
            ("ROT", d.rot_in),
            ("XHS", self.xhs),
            ("NBLK_SUM", 1 if self.small else d.k // 512),
            ("NSPLIT", nsplit),
            ("FUSED", self.fused_rows),
            ("ONE", m == 1),
            ("N0", parts[0]),
            ("N1", parts[1] if len(parts) > 2 else 0),
            ("N2", parts[2] if len(parts) > 3 else 0),
        ]
        floats = (nblk * 8 + 3) // 4 * 4 + nblk * nsplit * m * 128 if nsplit > 1 else 0
        inputs = [d.words, *inputs, d.signs, d.rs]
        if rope:
            cos, sin, width = rope
            inputs += [cos, sin]
            tmpl += [("HD", width), ("RD", 2 * cos.shape[-1])]
        out = _kernel(d.code, fused, len(parts), rope is not None)(
            inputs=inputs,
            template=tmpl,
            grid=(nblk * nsplit * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(m * d.n,), (max(floats, 1),)],
            output_dtypes=[mx.bfloat16, mx.float32],
            init_value=0 if floats else None,
        )[0]
        if len(parts) == 1:
            return [out.reshape(m, d.n)]
        return [
            mx.as_strided(out, (m, p), offset=m * start)
            for p, start in zip(parts, self._starts)
        ]

    def __call__(
        self, x: mx.array, rotated: tuple[mx.array, mx.array] | None = None
    ) -> mx.array:
        return self.launch(x, rotated)[0]
