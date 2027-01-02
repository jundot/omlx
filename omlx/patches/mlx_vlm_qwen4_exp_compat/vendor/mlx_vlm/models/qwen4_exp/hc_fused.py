# SPDX-License-Identifier: Apache-2.0
"""Metal kernels for Qwen4 hyper-connection inputs.

Decode (at most 16 BF16 or FP16 rows) fuses per-stream RMS norm, down/inject
projections with activation, and the up projection with stream mixing.
Prefill fuses the stream norm, silu(down / HC), and the mixing/inject
epilogue around the down/up projections; on GPUs with tensor units (M5) those
projections run in hc_prefill_nax's kernels with the epilogues folded in
(bit-identical to the MLX matmul path), elsewhere on MLX's quantized matmul.
Both need four streams and affine group-size-32 or -64 projections with 4/5/6/8-bit
weights. FP32 epilogues can round differently from the canonical 16-bit
operations. The rows, norm weight and projection scales share one dtype.

A pending residual write (previous block's branch times its injection gate)
can be applied inside the stream norm, which also stores the written
residual; it rounds exactly like the eager multiply and add.

Each kernel specialization is evaluated once to catch lazy compilation errors.
A failure falls back for the current call only; the NAX prefill projections
instead fall back to MLX for the process after a failure or a bitwise
mismatch on first use. Later evaluation errors propagate.
Where the geometry allows, small decode batches take two launches in place of
the three-launch kernels (norm, down/inject, up/mix); both produce the same bits.
"""

from __future__ import annotations

import functools
import logging
from itertools import chain
from operator import is_

import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.speculative.ops.linear import _target_verify_linear

from omlx.custom_kernels import matrix_rows_qmm
from omlx.patches import live_rows
from omlx.patches.module_cache import cached_per_module, stacked_weights
from omlx.patches.qwen35_verify_qmm import _is_armed as is_verify_armed

from . import hc_prefill_nax
from .hc_projection import _HEADER

logger = logging.getLogger(__name__)

MAX_ROWS = 16
_MATRIX_ROWS_8_BIT = 6
# Each projection's group size is a template parameter (GS_D, GS_I, GS_U): the
# traversal is the same for every group size, only the scale/bias index moves.
_GROUP_SIZES = (32, 64)
_SUPPORTED_BITS = (4, 5, 6, 8)
_DTYPES = (mx.bfloat16, mx.float16)
# Tests flip the flags below to reach the reference paths.
_DISABLED = False
_WRITE_DISABLED = False
# Prefill rows on the tensor units (hc_prefill_nax): three dispatches instead of
# six, bit-identical.
_NAX_DISABLED = False
_NAX_AVAILABLE: bool | None = None
_NAX_BROKEN = False
_DECODE_V2 = True
_KERNELS: dict[str, object] = {}
_VALIDATED: set[tuple] = set()
_FAILURE_LOGGED = False
_INELIGIBLE_LOGGED = False

_N_SOURCE = r"""
    const uint row = threadgroup_position_in_grid.z;
    const uint s = threadgroup_position_in_grid.y;
    const uint t = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    threadgroup float part[8];
    constexpr int PER = (H + 255) / 256;
    const device T* xp = x + (size_t)row * K + (size_t)s * H;
    const device T* wp = w + (size_t)s * H;
    device T* op = xn + (size_t)row * K + (size_t)s * H;
    float v[PER];
    float ss = 0.0f;
    for (int i = 0; i < PER; ++i) {
        const int k = t + i * 256;
        v[i] = (k < H) ? float(xp[k]) : 0.0f;
        ss += v[i] * v[i];
    }
    ss = simd_sum(ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (int i = 0; i < 8; ++i) tot += part[i];
    const float inv = metal::rsqrt(tot / float(H) + eps[0]);
    for (int i = 0; i < PER; ++i) {
        const int k = t + i * 256;
        if (k < H) op[k] = T(v[i] * inv * (1.0f + float(wp[k])));
    }
"""

_D_SOURCE = r"""
    const uint tg = threadgroup_position_in_grid.y;
    const uint row = threadgroup_position_in_grid.z;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    constexpr int KS = 4;
    constexpr int SLICE = K / KS;
    constexpr int GROUPS = K / GS_D;
    threadgroup float part[KS][8];
    const device T* x = xn + (size_t)row * K;
    const int rg = int(sg & 1);
    const int ks = int(sg >> 1);
    if (tg < R / 8) {
        constexpr int PF = hc_pack_factor<BITS_D>();
        constexpr int BP = hc_bytes_per_pack<BITS_D>();
        constexpr int ROW_BYTES = K * BP / PF;
        constexpr int PPT = 2;
        constexpr int VPT = PF * PPT;
        constexpr int BLOCK = VPT * 32;
        constexpr int SCALE_STEP = GS_D / VPT;
        const int out_row = int(tg) * 8 + rg * 4;
        const device uint8_t* wp = (const device uint8_t*)down_w
            + out_row * ROW_BYTES + ks * (SLICE * BP / PF) + int(lane) * PPT * BP;
        const device T* sp = down_s + out_row * GROUPS + ks * (SLICE / GS_D)
            + int(lane) / SCALE_STEP;
        const device T* bp = down_b + out_row * GROUPS + ks * (SLICE / GS_D)
            + int(lane) / SCALE_STEP;
        const device T* xp = x + ks * SLICE + int(lane) * VPT;
        float result[4] = {0.0f};
        float xv[VPT];
        constexpr int TAIL = SLICE % BLOCK;
        for (int k = 0; k < SLICE - TAIL; k += BLOCK) {
            float sum = hc_load_vector<T, VPT, BITS_D>(xp, xv);
            for (int r = 0; r < 4; ++r) {
                result[r] += hc_qdot<VPT, BITS_D>(
                    wp + r * ROW_BYTES, xv,
                    float(sp[r * GROUPS]), float(bp[r * GROUPS]), sum);
            }
            wp += BLOCK * BP / PF;
            sp += BLOCK / GS_D;
            bp += BLOCK / GS_D;
            xp += BLOCK;
        }
        // Load only lanes inside the tail; all lanes must join simd_sum.
        if (TAIL > 0 && int(lane) * VPT < TAIL) {
            float sum = hc_load_vector<T, VPT, BITS_D>(xp, xv);
            for (int r = 0; r < 4; ++r) {
                result[r] += hc_qdot<VPT, BITS_D>(
                    wp + r * ROW_BYTES, xv,
                    float(sp[r * GROUPS]), float(bp[r * GROUPS]), sum);
            }
        }
        for (int r = 0; r < 4; ++r) {
            float v = simd_sum(result[r]);
            if (lane == 0) part[ks][rg * 4 + r] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < 2 && lane < 4) {
            const int r = int(lane);
            float v = part[0][sg * 4 + r] + part[1][sg * 4 + r]
                + part[2][sg * 4 + r] + part[3][sg * 4 + r];
            v = v / float(HC);
            act[(size_t)row * R + int(tg) * 8 + int(sg) * 4 + r]
                = T(v / (1.0f + metal::exp(-v)));
        }
        return;
    }
    if (INJ == 0 || rg != 0) return;
    {
        constexpr int PF = hc_pack_factor<BITS_I>();
        constexpr int BP = hc_bytes_per_pack<BITS_I>();
        constexpr int ROW_BYTES = K * BP / PF;
        constexpr int PPT = 1;
        constexpr int VPT = PF;
        constexpr int BLOCK = VPT * 32;
        constexpr int GROUPS_I = K / GS_I;
        constexpr int SCALE_STEP = GS_I / VPT;
        const device uint8_t* wp = (const device uint8_t*)inject_w
            + ks * (SLICE * BP / PF) + int(lane) * BP;
        const device T* sp = inject_s + ks * (SLICE / GS_I) + int(lane) / SCALE_STEP;
        const device T* bp = inject_b + ks * (SLICE / GS_I) + int(lane) / SCALE_STEP;
        const device T* xp = x + ks * SLICE + int(lane) * VPT;
        float result[HC] = {0.0f};
        float xv[VPT];
        constexpr int TAIL = SLICE % BLOCK;
        for (int k = 0; k < SLICE - TAIL; k += BLOCK) {
            float sum = hc_load_vector<T, VPT, BITS_I>(xp, xv);
            for (int r = 0; r < HC; ++r) {
                result[r] += hc_qdot<VPT, BITS_I>(
                    wp + r * ROW_BYTES, xv,
                    float(sp[r * GROUPS_I]), float(bp[r * GROUPS_I]), sum);
            }
            wp += BLOCK * BP / PF;
            sp += BLOCK / GS_I;
            bp += BLOCK / GS_I;
            xp += BLOCK;
        }
        if (TAIL > 0 && int(lane) * VPT < TAIL) {
            float sum = hc_load_vector<T, VPT, BITS_I>(xp, xv);
            for (int r = 0; r < HC; ++r) {
                result[r] += hc_qdot<VPT, BITS_I>(
                    wp + r * ROW_BYTES, xv,
                    float(sp[r * GROUPS_I]), float(bp[r * GROUPS_I]), sum);
            }
        }
        for (int r = 0; r < HC; ++r) {
            float v = simd_sum(result[r]);
            if (lane == 0) part[ks][r] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0 && lane < HC) {
            const int r = int(lane);
            float v = part[0][r] + part[1][r] + part[2][r] + part[3][r];
            v = v / float(HC);
            inj[(size_t)row * HC + r] = T(2.0f / (1.0f + metal::exp(-v)));
        }
    }
"""

# Ten-row M5 Pro verification. Each group reads the quantized weights once for
# five activation rows. The lane dots and four K-slice sums keep their original order.
_D_Q8_VERIFY_SOURCE = r"""
    constexpr int ROWS = 5;

    const uint tg = threadgroup_position_in_grid.y;
    const uint row = threadgroup_position_in_grid.z * ROWS;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    constexpr int KS = 4;
    constexpr int SLICE = K / KS;
    constexpr int GROUPS = K / GS_D;
    threadgroup float part[ROWS][KS][8];
    const device T *x = xn + (size_t)row * K;
    const int rg = int(sg & 1);
    const int ks = int(sg >> 1);
    if (tg < R / 8) {
        constexpr int PF = hc_pack_factor<BITS_D>();
        constexpr int BP = hc_bytes_per_pack<BITS_D>();
        constexpr int ROW_BYTES = K * BP / PF;
        constexpr int PPT = 2;
        constexpr int VPT = PF * PPT;
        constexpr int BLOCK = VPT * 32;
        constexpr int SCALE_STEP = GS_D / VPT;
        const int out_row = int(tg) * 8 + rg * 4;
        const device uint8_t *wp = (const device uint8_t *)down_w + out_row * ROW_BYTES +
                                   ks * (SLICE * BP / PF) + int(lane) * PPT * BP;
        const device T *sp =
            down_s + out_row * GROUPS + ks * (SLICE / GS_D) + int(lane) / SCALE_STEP;
        const device T *bp =
            down_b + out_row * GROUPS + ks * (SLICE / GS_D) + int(lane) / SCALE_STEP;
        const device T *xp = x + ks * SLICE + int(lane) * VPT;
        float result[ROWS][4] = {};

        static_assert(SLICE % BLOCK == 0, "Q8 verify slice must contain whole SIMD blocks");
        for (int k = 0; k < SLICE; k += BLOCK) {
            float values[ROWS][VPT], sums[ROWS];
            for (int m = 0; m < ROWS; m++)
                sums[m] = hc_load_vector<T, VPT, BITS_D>(xp + m * K, values[m]);
            for (int r = 0; r < 4; r++) {
                const float scale = float(sp[r * GROUPS]), bias = float(bp[r * GROUPS]);
                uint8_t weights[VPT];
                for (int j = 0; j < VPT; j++)
                    weights[j] = wp[r * ROW_BYTES + j];
                for (int m = 0; m < ROWS; m++) {
                    float dot = 0;
                    for (int j = 0; j < VPT; j++)
                        dot += values[m][j] * float(weights[j]);
                    result[m][r] += scale * dot + sums[m] * bias;
                }
            }
            wp += BLOCK * BP / PF;
            sp += BLOCK / GS_D;
            bp += BLOCK / GS_D;
            xp += BLOCK;
        }
        for (int r = 0; r < 4; ++r) {
            for (int m = 0; m < ROWS; m++) {
                float v = simd_sum(result[m][r]);
                if (lane == 0)
                    part[m][ks][rg * 4 + r] = v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < 2 && lane < 4) {
            const int r = int(lane);
            for (int m = 0; m < ROWS; m++) {
                float v = part[m][0][sg * 4 + r] + part[m][1][sg * 4 + r] + part[m][2][sg * 4 + r] +
                          part[m][3][sg * 4 + r];
                v = v / float(HC);
                act[(size_t)(row + m) * R + int(tg) * 8 + int(sg) * 4 + r] =
                    T(v / (1.0f + metal::exp(-v)));
            }
        }
        return;
    }
    if (INJ == 0)
        return;
    {
        constexpr int PF = hc_pack_factor<BITS_I>();
        constexpr int BP = hc_bytes_per_pack<BITS_I>();
        constexpr int ROW_BYTES = K * BP / PF;
        constexpr int PPT = 1;
        constexpr int VPT = PF;
        constexpr int BLOCK = VPT * 32;
        constexpr int GROUPS_I = K / GS_I;
        constexpr int SCALE_STEP = GS_I / VPT;
        const device uint8_t *wp =
            (const device uint8_t *)inject_w + ks * (SLICE * BP / PF) + int(lane) * BP;
        const device T *sp = inject_s + ks * (SLICE / GS_I) + int(lane) / SCALE_STEP;
        const device T *bp = inject_b + ks * (SLICE / GS_I) + int(lane) / SCALE_STEP;
        const device T *xp = x + ks * SLICE + int(lane) * VPT;
        float result[ROWS][HC] = {};

        static_assert(SLICE % BLOCK == 0, "Q8 verify slice must contain whole SIMD blocks");
        for (int k = 0; k < SLICE; k += BLOCK) {
            float values[ROWS][VPT], sums[ROWS];
            for (int m = 0; m < ROWS; m++)
                sums[m] = hc_load_vector<T, VPT, BITS_I>(xp + m * K, values[m]);
            for (int r = 0; r < HC; r++) {
                const float scale = float(sp[r * GROUPS_I]), bias = float(bp[r * GROUPS_I]);
                uint8_t weights[VPT];
                for (int j = 0; j < VPT; j++)
                    weights[j] = wp[r * ROW_BYTES + j];
                for (int m = 0; m < ROWS; m++) {
                    float dot = 0;
                    for (int j = 0; j < VPT; j++)
                        dot += values[m][j] * float(weights[j]);
                    result[m][r] += scale * dot + sums[m] * bias;
                }
            }
            wp += BLOCK * BP / PF;
            sp += BLOCK / GS_I;
            bp += BLOCK / GS_I;
            xp += BLOCK;
        }
        for (int r = 0; r < HC; ++r) {
            for (int m = 0; m < ROWS; m++) {
                float v = simd_sum(result[m][r]);
                if (rg == 0 && lane == 0)
                    part[m][ks][r] = v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0 && lane < HC) {
            const int r = int(lane);
            for (int m = 0; m < ROWS; m++) {
                float v = part[m][0][r] + part[m][1][r] + part[m][2][r] + part[m][3][r];
                v = v / float(HC);
                inj[(size_t)(row + m) * HC + r] = T(2.0f / (1.0f + metal::exp(-v)));
            }
        }
    }
"""

_U_SOURCE = r"""
    const uint g = threadgroup_position_in_grid.y;
    const uint t = thread_index_in_threadgroup;
    const int h = int(g) * 64 + int(t >> 2);
    const int s = int(t & 3);
    const int n = s * H + h;
    constexpr int PF = hc_pack_factor<BITS_U>();
    constexpr int BP = hc_bytes_per_pack<BITS_U>();
    constexpr int ROW_BYTES = R * BP / PF;
    constexpr int GROUPS_R = R / GS_U;
    constexpr int CH = 2 * PF;
    constexpr int CPG = GS_U / CH;
    const device uint8_t* w = (const device uint8_t*)up_w + (size_t)n * ROW_BYTES;
    const device T* sp = up_s + (size_t)n * GROUPS_R;
    const device T* bp = up_b + (size_t)n * GROUPS_R;
    float xv[CH];
    const int r = threadgroup_position_in_grid.z;
    const device T* a = act + (size_t)r * R;
    float acc = 0.0f;
    for (int gq = 0; gq < GROUPS_R; ++gq) {
        const float sc = float(sp[gq]);
        const float bi = float(bp[gq]);
        for (int c = 0; c < CPG; ++c) {
            const int e = gq * GS_U + c * CH;
            float sum = hc_load_vector<T, CH, BITS_U>(a + e, xv);
            acc += hc_qdot<CH, BITS_U>(w + e * BP / PF, xv, sc, bi, sum);
        }
    }
    float gate = 1.0f / (1.0f + metal::exp(-acc));
    float v = gate * float(xn[(size_t)r * K + n]);
    v += simd_shuffle_down(v, 1);
    v += simd_shuffle_down(v, 2);
    if (s == 0) mixed[(size_t)r * H + h] = T(v / float(HC));
"""

# Each thread reads a block of eight Q8 weights once for five verify rows. Each
# activation keeps the stock lane dot and four-stream shuffle reduction.
_U_Q8_VERIFY_SOURCE = r"""
    constexpr int ROWS = 5, CH = 8;
    const int row = int(threadgroup_position_in_grid.z) * ROWS;
    const int t = int(thread_index_in_threadgroup);
    const int h = int(threadgroup_position_in_grid.y) * 64 + (t >> 2);
    const int stream = t & 3, col = stream * H + h;
    const device uint8_t* w = (const device uint8_t*)up_w + size_t(col) * R;
    float acc[ROWS] = {};
    for (int g = 0; g < R / GS_U; ++g) {
        float scale = float(up_s[col * (R / GS_U) + g]);
        float bias = float(up_b[col * (R / GS_U) + g]);
        for (int c = 0; c < GS_U; c += CH) {
            int offset = g * GS_U + c;
            uint8_t packed[CH];
            for (int i = 0; i < CH; ++i) packed[i] = w[offset + i];
            for (int m = 0; m < ROWS; ++m) {
                float values[CH];
                float sum = hc_load_vector<T, CH, 8>(act + size_t(row + m) * R + offset, values);
                float dot = 0.0f;
                for (int i = 0; i < CH; ++i) dot += values[i] * float(packed[i]);
                acc[m] += scale * dot + bias * sum;
            }
        }
    }
    for (int m = 0; m < ROWS; ++m) {
        float gate = 1.0f / (1.0f + metal::exp(-acc[m]));
        float value = gate * float(xn[size_t(row + m) * K + col]);
        value += simd_shuffle_down(value, 1);
        value += simd_shuffle_down(value, 2);
        if (stream == 0) mixed[size_t(row + m) * H + h] = T(value / float(HC));
    }
"""

# Two-launch decode, bit-identical to _N_SOURCE/_WND_SOURCE -> _D_SOURCE -> _U_SOURCE.
# A dependent launch costs ~2 us of GPU time on its own, and the three-launch
# kernels ran on 4, 41 and 40 threadgroups of an 80-core GPU. With four streams
# the down projection's K slice ks is stream ks, so the stream norm folds into
# the down launch: one 256-thread threadgroup per (row group g, slice ks)
# normalizes only its own stream. Device stores come last in both kernels: a
# device load after a store the compiler cannot prove disjoint waits for it.
#
# _NDN_SOURCE: threadgroup (g, ks) normalizes stream ks (and applies the pending
# write) exactly like the norm kernels (element k = t + i * 256, simd_sum, then
# the eight partials in order) into threadgroup memory. Simdgroup sg then runs the
# _D_SOURCE lanes, block order and simd_sum of down rows g * 8 * RPS + sg * RPS + r
# over slice ks (RPS only sets how many rows share one pass over x); the extra row
# group g = R / (8 * RPS) runs the inject rows. Each simd_sum goes to
# parts[row][ks][out], and threadgroup (g, ks) stores strip i = g of stream ks.
_NDN_SOURCE_TEMPLATE = r"""
    const uint gy = threadgroup_position_in_grid.y;
    const uint row = threadgroup_position_in_grid.z;
    const uint t = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint s = gy & 3;
    const uint g = gy >> 2;
    constexpr int PER = (H + 255) / 256;
    constexpr int KS = 4;
    constexpr int SLICE = K / KS;
    constexpr int GROUPS = K / GS_D;
    constexpr int GROUPS_I = K / GS_I;
    constexpr int PR = R + HC;
    constexpr int ROWS_TG = 8 * RPS;
    constexpr int NDG = R / ROWS_TG;
    static_assert(HC == 4 && K == 4 * H && R % ROWS_TG == 0, "down K slice ks is stream ks");
    static_assert(PER <= NDG + INJ, "one stored strip per threadgroup");
    threadgroup T xs[H];
    threadgroup float npart[8];
    float v[PER];
    T y_mine = T(0.0f);
    T n_mine = T(0.0f);
    const size_t base = (size_t)row * K + (size_t)s * H;
    // The norm weights do not depend on the sum of squares: load them with x.
    const device T* wp = w + (size_t)s * H;
    float wv[PER];
    for (int i = 0; i < PER; ++i) {
        const int k = t + i * 256;
        wv[i] = (k < H) ? float(wp[k]) : 0.0f;
    }
    const float e = eps[0];
    float ss = 0.0f;
    // LOAD
    ss = simd_sum(ss);
    if (lane == 0) npart[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (int i = 0; i < 8; ++i) tot += npart[i];
    const float inv = metal::rsqrt(tot / float(H) + e);
    for (int i = 0; i < PER; ++i) {
        const int k = t + i * 256;
        if (k < H) {
            const T y = T(v[i] * inv * (1.0f + wv[i]));
            xs[k] = y;
            if (i == int(g)) n_mine = y;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool down_tg = g < NDG;
    const int ks = int(s);
    device float* pp = parts + ((size_t)row * KS + ks) * PR;
    if (down_tg) {
        constexpr int PF = hc_pack_factor<BITS_D>();
        constexpr int BP = hc_bytes_per_pack<BITS_D>();
        constexpr int ROW_BYTES = K * BP / PF;
        constexpr int PPT = 2;
        constexpr int VPT = PF * PPT;
        constexpr int BLOCK = VPT * 32;
        constexpr int SCALE_STEP = GS_D / VPT;
        const int out_row = int(g) * ROWS_TG + int(sg) * RPS;
        const device uint8_t* wq = (const device uint8_t*)down_w
            + out_row * ROW_BYTES + ks * (SLICE * BP / PF) + int(lane) * PPT * BP;
        const device T* sp = down_s + out_row * GROUPS + ks * (SLICE / GS_D)
            + int(lane) / SCALE_STEP;
        const device T* bp = down_b + out_row * GROUPS + ks * (SLICE / GS_D)
            + int(lane) / SCALE_STEP;
        const threadgroup T* xp = xs + int(lane) * VPT;
        float result[RPS] = {0.0f};
        float xv[VPT];
        constexpr int TAIL = SLICE % BLOCK;
        for (int k = 0; k < SLICE - TAIL; k += BLOCK) {
            float sum = hc_load_vector_tg<T, VPT, BITS_D>(xp, xv);
            for (int r = 0; r < RPS; ++r) {
                result[r] += hc_qdot<VPT, BITS_D>(
                    wq + r * ROW_BYTES, xv,
                    float(sp[r * GROUPS]), float(bp[r * GROUPS]), sum);
            }
            wq += BLOCK * BP / PF;
            sp += BLOCK / GS_D;
            bp += BLOCK / GS_D;
            xp += BLOCK;
        }
        // Load only lanes inside the tail; all lanes must join simd_sum.
        if (TAIL > 0 && int(lane) * VPT < TAIL) {
            float sum = hc_load_vector_tg<T, VPT, BITS_D>(xp, xv);
            for (int r = 0; r < RPS; ++r) {
                result[r] += hc_qdot<VPT, BITS_D>(
                    wq + r * ROW_BYTES, xv,
                    float(sp[r * GROUPS]), float(bp[r * GROUPS]), sum);
            }
        }
        for (int r = 0; r < RPS; ++r) {
            float v = simd_sum(result[r]);
            if (lane == 0) pp[out_row + r] = v;
        }
    } else if (INJ != 0 && int(sg) < HC) {
        constexpr int PF = hc_pack_factor<BITS_I>();
        constexpr int BP = hc_bytes_per_pack<BITS_I>();
        constexpr int ROW_BYTES = K * BP / PF;
        constexpr int VPT = PF;
        constexpr int BLOCK = VPT * 32;
        constexpr int SCALE_STEP = GS_I / VPT;
        const int r = int(sg);
        const device uint8_t* wq = (const device uint8_t*)inject_w
            + r * ROW_BYTES + ks * (SLICE * BP / PF) + int(lane) * BP;
        const device T* sp = inject_s + r * GROUPS_I + ks * (SLICE / GS_I)
            + int(lane) / SCALE_STEP;
        const device T* bp = inject_b + r * GROUPS_I + ks * (SLICE / GS_I)
            + int(lane) / SCALE_STEP;
        const threadgroup T* xp = xs + int(lane) * VPT;
        float result = 0.0f;
        float xv[VPT];
        constexpr int TAIL = SLICE % BLOCK;
        for (int k = 0; k < SLICE - TAIL; k += BLOCK) {
            float sum = hc_load_vector_tg<T, VPT, BITS_I>(xp, xv);
            result += hc_qdot<VPT, BITS_I>(wq, xv, float(sp[0]), float(bp[0]), sum);
            wq += BLOCK * BP / PF;
            sp += BLOCK / GS_I;
            bp += BLOCK / GS_I;
            xp += BLOCK;
        }
        if (TAIL > 0 && int(lane) * VPT < TAIL) {
            float sum = hc_load_vector_tg<T, VPT, BITS_I>(xp, xv);
            result += hc_qdot<VPT, BITS_I>(wq, xv, float(sp[0]), float(bp[0]), sum);
        }
        float v = simd_sum(result);
        if (lane == 0) pp[R + r] = v;
    }
    if (int(g) < PER && int(t) + int(g) * 256 < H) {
        const size_t at = base + int(t) + int(g) * 256;
        xn[at] = n_mine;
        // WRITE
    }
"""

_NDN_LOAD = r"""
    const device T* xp = x + base;
    for (int i = 0; i < PER; ++i) {
        const int k = t + i * 256;
        v[i] = (k < H) ? float(xp[k]) : 0.0f;
        ss += v[i] * v[i];
    }
"""

_NDN_WRITE_LOAD = r"""
    const device T* bq = branch + (size_t)row * H;
    const float g_s = float(gate[(size_t)row * HC + s]);
    for (int i = 0; i < PER; ++i) {
        const int k = t + i * 256;
        v[i] = 0.0f;
        if (k < H) {
            const T y = T(float(x[base + k]) + float(T(float(bq[k]) * g_s)));
            if (i == int(g)) y_mine = y;
            v[i] = float(y);
        }
        ss += v[i] * v[i];
    }
"""


def _ndn_source(load: str, write: bool) -> str:
    return _NDN_SOURCE_TEMPLATE.replace("    // LOAD\n", load).replace(
        "        // WRITE\n", "        y_out[at] = y_mine;\n" if write else ""
    )


_NDN_SOURCE = _ndn_source(_NDN_LOAD, write=False)
_NDNW_SOURCE = _ndn_source(_NDN_WRITE_LOAD, write=True)

# _U2_SOURCE: threadgroup y owns up rows j = s * HB + hh (n = s * H + y * HB + hh).
# Every threadgroup combines the slice sums as _D_SOURCE does (part[0] + part[1]
# + part[2] + part[3], then / HC and the BF16-rounded silu; 2 * sigmoid for the
# inject rows in threadgroup 0) into threadgroup memory. Thread t then owns chunk
# c = t % NC of rows j = t / NC, t / NC + TGS / NC, ... and stages each hc_qdot;
# one thread per output adds its NC chunks in chunk order from 0.0f, and the
# sigmoid gate / shuffle-down stream mix is _U_SOURCE's.
_U2_SOURCE = r"""
    constexpr int PF = hc_pack_factor<BITS_U>();
    constexpr int BP = hc_bytes_per_pack<BITS_U>();
    constexpr int ROW_BYTES = R * BP / PF;
    constexpr int GROUPS_R = R / GS_U;
    constexpr int CH = 2 * PF;
    constexpr int CPG = GS_U / CH;
    constexpr int NC = R / CH;
    constexpr int NCP = NC + 1;
    constexpr int HB = NO / HC;
    constexpr int JS = TGS / NC;
    constexpr int KS = 4;
    constexpr int PR = R + HC;
    static_assert(HC == 4 && NO % 32 == 0 && TGS % NC == 0 && JS > 0,
                  "up tiles: four streams, whole simdgroups, whole chunk rows");
    threadgroup T acts[R];
    threadgroup float q[NO * NCP];
    const uint t = thread_index_in_threadgroup;
    const int r = threadgroup_position_in_grid.z;
    const int h0 = int(threadgroup_position_in_grid.y) * HB;
    const int s = int(t & 3);
    const int h = h0 + int(t >> 2);
    const int n = s * H + h;
    // Epilogue threads fetch their normed element before the weights.
    const float xnv = int(t) < NO ? float(xn[(size_t)r * K + n]) : 0.0f;
    const device float* pp = parts + (size_t)r * KS * PR;
    for (int i = int(t); i < R; i += TGS) {
        float v = pp[i] + pp[PR + i] + pp[2 * PR + i] + pp[3 * PR + i];
        v = v / float(HC);
        acts[i] = T(v / (1.0f + metal::exp(-v)));
    }
    const bool inj_thread = INJ != 0 && threadgroup_position_in_grid.y == 0 && int(t) < HC;
    T injv = T(0.0f);
    if (inj_thread) {
        const int i = R + int(t);
        float v = pp[i] + pp[PR + i] + pp[2 * PR + i] + pp[3 * PR + i];
        v = v / float(HC);
        injv = T(2.0f / (1.0f + metal::exp(-v)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const int c = int(t) % NC;
        const int gq = c / CPG;
        const int e = c * CH;
        float xv[CH];
        float sum = hc_load_vector_tg<T, CH, BITS_U>(acts + e, xv);
        for (int j = int(t) / NC; j < NO; j += JS) {
            const int nj = (j / HB) * H + h0 + j % HB;
            const device uint8_t* w = (const device uint8_t*)up_w + (size_t)nj * ROW_BYTES;
            const float sc = float(up_s[(size_t)nj * GROUPS_R + gq]);
            const float bi = float(up_b[(size_t)nj * GROUPS_R + gq]);
            q[j * NCP + c] = hc_qdot<CH, BITS_U>(w + e * BP / PF, xv, sc, bi, sum);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(t) >= NO) return;
    const threadgroup float* qp = q + (s * HB + int(t >> 2)) * NCP;
    float acc = 0.0f;
    for (int c = 0; c < NC; ++c) {
        acc += qp[c];
    }
    float gate = 1.0f / (1.0f + metal::exp(-acc));
    float v = gate * xnv;
    v += simd_shuffle_down(v, 1);
    v += simd_shuffle_down(v, 2);
    if (s == 0) mixed[(size_t)r * H + h] = T(v / float(HC));
    if (inj_thread) inj[(size_t)r * HC + int(t)] = injv;
"""


# Prefill epilogue for one row per threadgroup:
# - mixed = mean over streams of sigmoid(up) * normed, with BF16 rounding after
#   each gate, product and partial sum.
# - inj = 2 * sigmoid(normed . inject / HC) from the quantized four-row bank.
# The normed row is read once: each stream is staged in threadgroup memory and
# its inject dot runs from there. The inject sum keeps one fixed order: virtual
# thread v = s * VT + t (t < VT) sums elements [v * PER, (v + 1) * PER) of the
# row, then simd_sum per 32 virtual threads, then the 8 partials in order.
_TI_SOURCE = r"""
    const uint row = threadgroup_position_in_grid.z;
    const uint t = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    constexpr int PER_H = (H + 255) / 256;
    constexpr int PF = hc_pack_factor<BITS_I>();
    constexpr int BP = hc_bytes_per_pack<BITS_I>();
    constexpr int ROW_BYTES = K * BP / PF;
    constexpr int GROUPS = K / GS_I;
    constexpr int PER = K / 256;
    constexpr int VT = H / PER;
    static_assert(K == HC * H && H % PER == 0 && VT % 32 == 0 && HC * VT == 256,
                  "inject chunks must tile each stream");
    threadgroup T xs[H];
    threadgroup float part[HC][8];
    const device T* up_r = up + (size_t)row * K;
    const device T* xn_r = xn + (size_t)row * K;
    float acc[PER_H];
    for (int s = 0; s < HC; ++s) {
        for (int i = 0; i < PER_H; ++i) {
            const int h = int(t) + i * 256;
            if (h < H) {
                const int n = s * H + h;
                const T x = xn_r[n];
                xs[h] = x;
                const T g = T(1.0f / (1.0f + metal::exp(-float(up_r[n]))));
                const T p = T(float(g) * float(x));
                acc[i] = s == 0 ? float(p) : float(T(acc[i] + float(p)));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(t) < VT) {
            float res[HC] = {0.0f};
            float xv[PF];
            const int e0 = int(t) * PER;
            for (int e = e0; e < e0 + PER; e += PF) {
                const float sum = hc_load_vector_tg<T, PF, BITS_I>(xs + e, xv);
                const int ge = s * H + e;
                const int g = ge / GS_I;
                for (int r = 0; r < HC; ++r) {
                    res[r] += hc_qdot<PF, BITS_I>(
                        (const device uint8_t*)inject_w + r * ROW_BYTES + ge * BP / PF,
                        xv, float(inject_s[r * GROUPS + g]), float(inject_b[r * GROUPS + g]),
                        sum);
                }
            }
            for (int r = 0; r < HC; ++r) {
                const float v = simd_sum(res[r]);
                if (lane == 0) part[r][s * (VT / 32) + int(sg)] = v;
            }
        }
        // Stream s + 1 overwrites xs only after every inject read of stream s.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int i = 0; i < PER_H; ++i) {
        const int h = int(t) + i * 256;
        if (h < H) mixed[(size_t)row * H + h] = T(acc[i] * (1.0f / float(HC)));
    }
    if (t < HC) {
        float v = 0.0f;
        for (int i = 0; i < 8; ++i) v += part[t][i];
        const float q = float(T(float(T(v)) / float(HC)));
        const float gate = float(T(1.0f / (1.0f + metal::exp(-q))));
        inj[(size_t)row * HC + t] = T(2.0f * gate);
    }
"""

_ROW_TAIL_MAX_HIDDEN = 3072
_ROW_TAIL_SOURCE = r"""
    const uint row = threadgroup_position_in_grid.y;
    const uint h = 4 * thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    threadgroup float part[HC][H / 128];
    float4 mix = 0.0f;
    float dots[HC] = {0.0f};
    for (int s = 0; s < HC; ++s) {
        const uint n = s * H + h;
        const float4 x = float4(((const device vec<T, 4>*)(xn + row * HC * H + n))[0]);
        const float4 u = float4(((const device vec<T, 4>*)(up + row * HC * H + n))[0]);
        mix += x / (1.0f + metal::exp(-u));
        for (int r = 0; r < HC; ++r) {
            const uint g = (r * HC * H + n) / GS_I;
            const float4 q = float4(((const device uchar4*)((const device uchar*)inject_w + r * HC * H + n))[0]);
            dots[r] += metal::dot(x, float(inject_s[g]) * q + float(inject_b[g]));
        }
    }
    vec<T, 4> mean = vec<T, 4>(mix / float(HC));
    ((device vec<T, 4>*)(mixed + row * H + h))[0] = mean;
    for (int r = 0; r < HC; ++r) {
        const float v = simd_sum(dots[r]);
        if (lane == 0) part[r][simdgroup_index_in_threadgroup] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint r = thread_index_in_threadgroup;
    if (r < HC) {
        float v = 0.0f;
        for (int i = 0; i < H / 128; ++i) v += part[r][i];
        inj[row * HC + r] = T(2.0f / (1.0f + metal::exp(-v / float(HC))));
    }
"""

# hc_load_vector for a threadgroup-staged vector; same arithmetic as the device form.
_TG_HEADER = r"""
template <typename T, int N, int bits>
inline float hc_load_vector_tg(const threadgroup T* x, thread float* xt) {
    float sum = 0.0f;
    if (bits == 4) {
        for (int i = 0; i < N; i += 4) {
            sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
            xt[i] = x[i];
            xt[i + 1] = x[i + 1] / 16.0f;
            xt[i + 2] = x[i + 2] / 256.0f;
            xt[i + 3] = x[i + 3] / 4096.0f;
        }
    } else if (bits == 5) {
        for (int i = 0; i < N; i += 8) {
            sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3])
                + float(x[i + 4]) + float(x[i + 5]) + float(x[i + 6]) + float(x[i + 7]);
            xt[i] = x[i];
            xt[i + 1] = x[i + 1] / 32.0f;
            xt[i + 2] = x[i + 2] / 4.0f;
            xt[i + 3] = x[i + 3] / 128.0f;
            xt[i + 4] = x[i + 4] / 16.0f;
            xt[i + 5] = x[i + 5] / 2.0f;
            xt[i + 6] = x[i + 6] / 64.0f;
            xt[i + 7] = x[i + 7] / 8.0f;
        }
    } else if (bits == 6) {
        for (int i = 0; i < N; i += 4) {
            sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
            xt[i] = x[i];
            xt[i + 1] = x[i + 1] / 64.0f;
            xt[i + 2] = x[i + 2] / 16.0f;
            xt[i + 3] = x[i + 3] / 4.0f;
        }
    } else if (bits == 8) {
        for (int i = 0; i < N; ++i) {
            sum += x[i];
            xt[i] = x[i];
        }
    }
    return sum;
}
"""

_V2_HEADER = _HEADER + _TG_HEADER
_GRID_ROW = "int(threadgroup_position_in_grid.z)"


def _kernel(
    name: str,
    input_names: list[str],
    output_names: list[str],
    source: str,
    header: str = "",
    row: str | None = None,
):
    kernel = _KERNELS.get(name)
    if kernel is None:
        options = dict(
            name=name,
            input_names=input_names,
            output_names=output_names,
            header=header,
            source=source,
            ensure_row_contiguous=True,
        )
        if row is None:
            kernel = mx.fast.metal_kernel(**options)
        else:
            kernel = live_rows.kernel(row=row, rows=live_rows.grid_rows(2), **options)
        _KERNELS[name] = kernel
    return kernel


def enabled() -> bool:
    return not _DISABLED


def write_enabled() -> bool:
    """Whether residual writes may be deferred into the next fused stream norm."""
    return not (_DISABLED or _WRITE_DISABLED)


def _quantized_ok(projection, dtype) -> bool:
    return (
        type(projection) is nn.QuantizedLinear
        and getattr(projection, "group_size", None) in _GROUP_SIZES
        and getattr(projection, "bits", None) in _SUPPORTED_BITS
        and getattr(projection, "mode", "affine") == "affine"
        and "bias" not in projection
        and isinstance(getattr(projection, "weight", None), mx.array)
        and projection.weight.dtype == mx.uint32
        and isinstance(getattr(projection, "scales", None), mx.array)
        and isinstance(getattr(projection, "biases", None), mx.array)
        and projection.scales.dtype == dtype
        and projection.biases.dtype == dtype
    )


def _ineligible(reason: str) -> bool:
    """Log the first unsupported model layout per process."""
    global _INELIGIBLE_LOGGED
    if not _INELIGIBLE_LOGGED:
        _INELIGIBLE_LOGGED = True
        logger.info(
            "Qwen4 fused hyper-connection kernels not used for this model (%s); "
            "the canonical path stays in effect",
            reason,
        )
    return False


def _rows_of(hyper_input) -> int | None:
    if not (
        isinstance(hyper_input, mx.array)
        and hyper_input.ndim == 3
        and hyper_input.dtype in _DTYPES
    ):
        return None
    return hyper_input.shape[0] * hyper_input.shape[1]


def compatible(module, hyper_input) -> bool:
    """Whether ``module`` (a Qwen4ExpGatedResidual) can take the fused path for ``hyper_input``."""
    # Runs for every hyper-connection of every decode step: the row gate
    # first (prefill rows must not reach the layout checks), then the
    # cached layout verdict.
    if _DISABLED or not isinstance(hyper_input, mx.array):
        return False
    shape = hyper_input.shape
    return (
        len(shape) == 3
        and 1 <= shape[0] * shape[1] <= MAX_ROWS
        and not _shares_matrix_rows(module, shape[0] * shape[1])
        and _layout_compatible(module, hyper_input)
    )


def _fewest_matrix_rows(projection) -> int:
    eight_bit = getattr(projection, "bits", None) == 8
    return _MATRIX_ROWS_8_BIT if eight_bit else matrix_rows_qmm.MIN_ROWS


def _shares_matrix_rows(module, rows: int) -> bool:
    """Whether a verify's projections read each weight once for all ``rows``."""
    return (
        rows >= _fewest_matrix_rows(module.input_mix_weight_up)
        and is_verify_armed()
        and matrix_rows_qmm.runs_here()
    )


def prefill_compatible(module, hyper_input) -> bool:
    """Whether the rows can use the compiled prefill mean."""
    rows = _rows_of(hyper_input)
    return (
        enabled()
        and rows is not None
        and (rows > MAX_ROWS or _shares_matrix_rows(module, rows))
        and _layout_compatible(module, hyper_input)
    )


def _layout_compatible(module, hyper_input) -> bool:
    if _static_layout_dtype(module) != hyper_input.dtype:
        return False
    if hyper_input.shape[2] != module.hc_count * module.hidden_size:
        return _ineligible(f"input width {hyper_input.shape[2]}")
    return mx.default_device() == mx.gpu and mx.metal.is_available()


def _static_layout_dtype(module):
    """The module's compute dtype, or False for an unsupported layout.

    Cached per module; any reassigned child, weight, scale or bias re-checks.

    The key is the identity of every value of the module and of its child
    modules, compared with ``is`` (``id()`` raises an audit event per call).
    The cache keeps those objects alive so a match cannot come from a new
    object reusing a freed one's address.
    """
    cached = module.__dict__.get("_omlx_hc_layout")
    if cached is not None:
        children, refs, dtype = cached
        current = tuple(chain(dict.values(module), *map(dict.values, children)))
        if len(current) == len(refs) and all(map(is_, current, refs)):
            return dtype
    dtype = _check_static_layout(module)
    children = [value for value in dict.values(module) if isinstance(value, nn.Module)]
    refs = tuple(chain(dict.values(module), *map(dict.values, children)))
    module.__dict__["_omlx_hc_layout"] = (children, refs, dtype)
    return dtype


def _check_static_layout(module):
    """The hc_norm weight dtype when the whole layout is supported, else False."""
    if hasattr(module, "input_inject_weight"):
        return _ineligible("combined input projection layout")
    hc_count = getattr(module, "hc_count", None)
    hidden = getattr(module, "hidden_size", None)
    lowrank = getattr(module, "hc_lowrank", None)
    if not (
        isinstance(hc_count, int)
        and isinstance(hidden, int)
        and isinstance(lowrank, int)
        and hc_count == 4
        # The up grid and quantization groups require 64-element alignment.
        and hidden % 64 == 0
        and lowrank % 64 == 0
    ):
        return _ineligible(
            f"geometry hidden_size={hidden} hc_lowrank={lowrank} hc_count={hc_count}"
        )
    norm = getattr(module, "hc_norm", None)
    if not (
        norm is not None
        and getattr(norm, "group_size", None) == hidden
        and isinstance(getattr(norm, "weight", None), mx.array)
        and norm.weight.dtype in _DTYPES
        and norm.weight.shape == (hc_count * hidden,)
    ):
        return _ineligible("hc_norm layout")
    dtype = norm.weight.dtype
    if not (
        _quantized_ok(getattr(module, "input_mix_weight_down", None), dtype)
        and _quantized_ok(getattr(module, "input_mix_weight_up", None), dtype)
    ):
        return _ineligible(
            "projection quantisation (need affine group-size-32/64 4/5/6/8-bit "
            "with scales in the hc_norm dtype)"
        )
    if "block_inject_weight" in module and not _quantized_ok(
        module.block_inject_weight, dtype
    ):
        return _ineligible("block_inject_weight quantisation")
    return dtype


def _eps_array(module) -> mx.array:
    eps = getattr(module, "_omlx_hc_fused_eps", None)
    if eps is None:
        eps = mx.array([float(module.hc_norm.eps)], dtype=mx.float32)
        mx.eval(eps)
        module._omlx_hc_fused_eps = eps
    return eps


# Prefill keeps Qwen4ExpRMSNorm's precise rsqrt; only the f32 sum order differs.
_NP_SOURCE = _N_SOURCE.replace("metal::rsqrt", "metal::precise::rsqrt")

# The previous block's residual write fused into the stream norm:
# - y = T(x + T(branch * gate[s])) rounds like the eager multiply and add.
# - y is stored as the new residual stream and normalized as in _NP_SOURCE
#   (prefill) or _N_SOURCE (decode, _WND_SOURCE below).
_WN_SOURCE = r"""
    const uint row = threadgroup_position_in_grid.z;
    const uint s = threadgroup_position_in_grid.y;
    const uint t = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    threadgroup float part[8];
    constexpr int PER = (H + 255) / 256;
    const size_t base = (size_t)row * K + (size_t)s * H;
    const device T* bp = branch + (size_t)row * H;
    const float g = float(gate[(size_t)row * HC + s]);
    const device T* wp = w + (size_t)s * H;
    float v[PER];
    float ss = 0.0f;
    for (int i = 0; i < PER; ++i) {
        const int k = t + i * 256;
        v[i] = 0.0f;
        if (k < H) {
            const T y = T(float(x[base + k]) + float(T(float(bp[k]) * g)));
            y_out[base + k] = y;
            v[i] = float(y);
        }
        ss += v[i] * v[i];
    }
    ss = simd_sum(ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (int i = 0; i < 8; ++i) tot += part[i];
    const float inv = metal::precise::rsqrt(tot / float(H) + eps[0]);
    for (int i = 0; i < PER; ++i) {
        const int k = t + i * 256;
        if (k < H) xn[base + k] = T(v[i] * inv * (1.0f + float(wp[k])));
    }
"""

# Decode keeps _N_SOURCE's fast rsqrt so rows match the unfused decode norm.
_WND_SOURCE = _WN_SOURCE.replace("metal::precise::rsqrt", "metal::rsqrt")


def _kernel_norm(module, flat, rows, hc, hidden, dtype, precise=False):
    width = hc * hidden
    name = "omlx_qwen4_hc_prefill_norm" if precise else "omlx_qwen4_hc_fused_norm"
    return _kernel(
        name, ["x", "w", "eps"], ["xn"], _NP_SOURCE if precise else _N_SOURCE
    )(
        inputs=[flat, module.hc_norm.weight, _eps_array(module)],
        template=[("T", dtype), ("K", width), ("H", hidden)],
        grid=(256, hc, rows),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, width)],
        output_dtypes=[dtype],
    )[0]


def _write_operands(hyper_input, write, hidden, hc):
    """Flattened (branch, gate) for the write-norm kernels, or None if they cannot take it.

    Mixed dtypes would promote the eager write, so only same-dtype operands qualify.
    """
    branch, gate = write
    lead = hyper_input.shape[:-1]
    dtype = hyper_input.dtype
    if not (
        isinstance(branch, mx.array)
        and isinstance(gate, mx.array)
        and branch.shape == (*lead, hidden)
        and gate.shape == (*lead, hc)
        and branch.dtype == dtype
        and gate.dtype == dtype
    ):
        return None
    rows = _rows_of(hyper_input)
    return branch.reshape(rows, hidden), gate.reshape(rows, hc)


def _kernel_write_norm(
    module, flat, branch, gate, rows, hc, hidden, dtype, precise=True
):
    width = hc * hidden
    return _kernel(
        "omlx_qwen4_hc_prefill_write_norm"
        if precise
        else "omlx_qwen4_hc_fused_write_norm",
        ["x", "branch", "gate", "w", "eps"],
        ["y_out", "xn"],
        _WN_SOURCE if precise else _WND_SOURCE,
    )(
        inputs=[flat, branch, gate, module.hc_norm.weight, _eps_array(module)],
        template=[("T", dtype), ("K", width), ("H", hidden), ("HC", hc)],
        grid=(256, hc, rows),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, width), (rows, width)],
        output_dtypes=[dtype, dtype],
    )


def _pack_factor(bits: int) -> int:
    return 8 if bits == 5 else (4 if bits == 6 else 32 // bits)


# Two-launch decode geometry, tuned on an 80-core M5 Ultra and a 40-core M5 Max
# (GPU class 's'); none of it changes an output bit. Down rows per simdgroup: 1
# for one or two rows (more threadgroups), 2 above; on the M5 Max 2 from two rows
# and 4 from four. Up rows per threadgroup: 32; on the M5 Max 128 from two rows, a
# quarter of the threadgroups, each combining the slice sums once for four times
# the rows. From 7 rows on, the per-row threadgroups re-read the weights more
# often than the three-launch kernels, which are then as fast or faster.
_V2_MAX_ROWS = 6
_V2_UP_THREADS = 320
_TG_MEMORY_BYTES = 32768


@functools.lru_cache(maxsize=None)
def _gpu_class() -> str:
    try:
        return str(mx.device_info().get("architecture", ""))[-1:]
    except Exception:
        return ""


def _up_chunks(bits: int, lowrank: int) -> int:
    return lowrank // (2 * _pack_factor(bits))


def _down_rps(rows: int) -> int:
    if _gpu_class() == "s":
        return 1 if rows == 1 else (2 if rows < 4 else 4)
    return 1 if rows <= 2 else 2


@functools.lru_cache(maxsize=1)
def _device_name() -> str:
    return mx.device_info().get("device_name", "")


def _up_outputs(rows: int) -> int:
    return 128 if rows > 1 and _gpu_class() == "s" else 32


def _down_row_groups(lowrank: int, inject: bool, rps: int) -> int:
    return lowrank // (8 * rps) + int(inject)


def _decode_v2_tile(
    rows: int, hc: int, hidden: int, lowrank: int, up_bits: int, inject: bool
) -> tuple[int, int] | None:
    if (
        rows in (2, 3)
        and hidden == 2048
        and lowrank == 256
        and up_bits == 8
        and _device_name() == "Apple M5 Pro"
    ):
        rps, up_threads = 4, 256
    else:
        rps, up_threads = _down_rps(rows), _V2_UP_THREADS
    chunks = _up_chunks(up_bits, lowrank)
    if (
        _DECODE_V2
        and (rows <= _V2_MAX_ROWS or live_rows.active(rows))
        and hc == 4
        and lowrank % (8 * rps) == 0
        and -(-hidden // 256) <= _down_row_groups(lowrank, inject, rps)
        and hidden * 2 + 32 <= _TG_MEMORY_BYTES
        and lowrank * 2 + _up_outputs(rows) * (chunks + 1) * 4 <= _TG_MEMORY_BYTES
        and chunks <= up_threads
    ):
        return rps, up_threads
    return None


def _kernel_norm_down(module, flat, operands, rows, hc, hidden, lowrank, dtype, down, inject, rps):
    """(written or None, normed, parts): the stream norm (with the pending write)
    and the per-slice down/inject simd sums, parts[row][slice][R + HC], in one launch."""
    width = hc * hidden
    tensors = inject if inject is not None else down
    inputs = [
        module["hc_norm"]["weight"],
        _eps_array(module),
        down["weight"],
        down["scales"],
        down["biases"],
        tensors["weight"],
        tensors["scales"],
        tensors["biases"],
    ]
    names = ["w", "eps", "down_w", "down_s", "down_b", "inject_w", "inject_s", "inject_b"]
    launch = dict(
        template=[
            ("T", dtype),
            ("BITS_D", down.bits),
            ("BITS_I", tensors.bits),
            ("GS_D", down.group_size),
            ("GS_I", tensors.group_size),
            ("K", width),
            ("H", hidden),
            ("R", lowrank),
            ("HC", hc),
            ("INJ", 1 if inject is not None else 0),
            ("RPS", rps),
        ],
        grid=(256, hc * _down_row_groups(lowrank, inject is not None, rps), rows),
        threadgroup=(256, 1, 1),
    )
    shapes = [(rows, width), (rows, hc, lowrank + hc)]
    types = [dtype, mx.float32]
    if operands is None:
        normed, parts = _kernel(
            "omlx_qwen4_hc_decode_norm_down",
            ["x", *names],
            ["xn", "parts"],
            _NDN_SOURCE,
            header=_V2_HEADER,
            row=_GRID_ROW,
        )(inputs=[flat, *inputs], output_shapes=shapes, output_dtypes=types, **launch)
        return None, normed, parts
    written, normed, parts = _kernel(
        "omlx_qwen4_hc_decode_write_norm_down",
        ["x", "branch", "gate", *names],
        ["y_out", "xn", "parts"],
        _NDNW_SOURCE,
        header=_V2_HEADER,
        row=_GRID_ROW,
    )(
        inputs=[flat, *operands, *inputs],
        output_shapes=[(rows, width), *shapes],
        output_dtypes=[dtype, *types],
        **launch,
    )
    return written, normed, parts


def _kernel_up_mix(normed, parts, rows, hc, hidden, lowrank, dtype, up, inject: bool, up_threads):
    """(mixed, inj): slice-sum combine and activations, then the up projection and stream mix."""
    chunks = _up_chunks(up.bits, lowrank)
    threads = chunks * (up_threads // chunks)
    outputs = _up_outputs(rows)
    return _kernel(
        "omlx_qwen4_hc_decode_up",
        ["xn", "parts", "up_w", "up_s", "up_b"],
        ["mixed", "inj"],
        _U2_SOURCE,
        header=_V2_HEADER,
        row=_GRID_ROW,
    )(
        inputs=[normed, parts, up["weight"], up["scales"], up["biases"]],
        template=[
            ("T", dtype),
            ("BITS_U", up.bits),
            ("GS_U", up.group_size),
            ("K", hc * hidden),
            ("R", lowrank),
            ("HC", hc),
            ("H", hidden),
            ("INJ", int(inject)),
            ("NO", outputs),
            ("TGS", threads),
        ],
        grid=(threads, hc * hidden // outputs, rows),
        threadgroup=(threads, 1, 1),
        output_shapes=[(rows, hidden), (rows, hc)],
        output_dtypes=[dtype, dtype],
    )


_TAILS: dict[tuple[int, int], object] = {}
_ACTS: dict[int, object] = {}
_INJ_ACTS: dict[int, object] = {}


def _act(hc: int):
    """Compiled silu(down / hc): one launch that rounds like the two eager ops."""
    fn = _ACTS.get(hc)
    if fn is None:
        fn = mx.compile(lambda y: nn.silu(y / hc), shapeless=True)
        _ACTS[hc] = fn
    return fn


def _matrix_product(projection, x, rows: int, silu: int = 0):
    width, outputs = x.shape[-1], projection.weight.shape[0]
    if not (
        is_verify_armed()
        and matrix_rows_qmm.eligible(
            rows,
            width,
            outputs,
            projection.bits,
            projection.group_size,
            x.dtype,
            _fewest_matrix_rows(projection),
        )
    ):
        return None
    out = matrix_rows_qmm.multiply(
        x.reshape(rows, width),
        projection.weight,
        projection.scales,
        projection.biases,
        bits=projection.bits,
        group_size=projection.group_size,
        silu=silu,
    )
    return out.reshape(*x.shape[:-1], outputs)


def _down_silu(down, normed, rows: int, hc: int):
    mix = _matrix_product(down, normed, rows, silu=hc)
    return _act(hc)(down(normed)) if mix is None else mix


def _inj_act(hc: int):
    """Compiled 2 * sigmoid(inj / hc): one launch that rounds like the eager ops."""
    fn = _INJ_ACTS.get(hc)
    if fn is None:
        fn = mx.compile(lambda y: 2 * mx.sigmoid(y / hc), shapeless=True)
        _INJ_ACTS[hc] = fn
    return fn


def _tail(hc: int, hidden: int):
    """Compiled mean over the streams as slice products: one fused pass instead of a strided reduce."""
    fn = _TAILS.get((hc, hidden))
    if fn is None:

        def tail(up, normed):
            gate = mx.sigmoid(up)
            acc = gate[..., :hidden] * normed[..., :hidden]
            for g in range(1, hc):
                lo = g * hidden
                acc = acc + gate[..., lo : lo + hidden] * normed[..., lo : lo + hidden]
            return acc * (1.0 / hc)

        fn = mx.compile(tail)
        _TAILS[(hc, hidden)] = fn
    return fn


def _nax_available() -> bool:
    global _NAX_AVAILABLE
    if _NAX_AVAILABLE is None:
        try:
            from omlx.custom_kernels.nax import is_nax_available

            _NAX_AVAILABLE = bool(is_nax_available())
        except Exception:  # noqa: BLE001 - no tensor units: keep MLX's kernels
            _NAX_AVAILABLE = False
    return _NAX_AVAILABLE


def _nax_layout_ok(module, width: int, inject) -> bool:
    """Whether the tensor-unit HC kernels support this module's layout."""
    return (
        not _NAX_DISABLED
        and not _NAX_BROKEN
        and inject is not None
        and width % (256 * _pack_factor(inject.bits)) == 0
        and all(
            projection.group_size == hc_prefill_nax.GROUP_SIZE
            for projection in (
                module.input_mix_weight_down,
                module.input_mix_weight_up,
                inject,
            )
        )
        and module.hidden_size % hc_prefill_nax.UP_COLS == 0
        and _nax_available()
    )


def _nax_prefill_ok(module, rows: int, width: int, inject) -> bool:
    """Whether the tensor-unit kernels reproduce this prefill call bit for bit.

    They repeat MLX's unsplit NAX quantized matmul, so the up projection must
    take that kernel in MLX too, every projection must use the tile loop's
    group size, and the inject partials need the tail kernel's whole-pack
    thread slices.
    """
    return _nax_layout_ok(module, width, inject) and hc_prefill_nax.plain_qmm_nax(
        rows, width
    )


def _nax_prefill(
    module,
    hyper_input,
    flat,
    write,
    rows,
    hc,
    hidden,
    dtype,
    inject,
    *,
    bitwise_validate: bool = True,
):
    """Three-dispatch HC forward on the tensor units; None to use the MLX path."""
    global _NAX_BROKEN
    lead = hyper_input.shape[:-1]
    pending = None
    if write is not None:
        pending = _write_operands(hyper_input, write, hidden, hc)
        if pending is None:
            return None
    down, up = module.input_mix_weight_down, module.input_mix_weight_up
    try:
        fused_down = hc_prefill_nax.plain_qmm_nax(rows, module.hc_lowrank)
        if fused_down:
            written, inv, inj_part = hc_prefill_nax.norm_inject(
                module, flat, pending, rows, hc, hidden, dtype, _eps_array(module),
                inject, inv=True,
            )
            residual = flat if written is None else written
            norm_w = module.hc_norm.weight
            act = hc_prefill_nax.down_silu(residual, down, rows, hc, inv, norm_w)
            mixed, injection = hc_prefill_nax.up_tail(
                act, up, residual, inj_part, rows, hc, hidden, inv, norm_w
            )
        else:
            written, normed, inj_part = hc_prefill_nax.norm_inject(
                module, flat, pending, rows, hc, hidden, dtype, _eps_array(module), inject
            )
            if bitwise_validate:
                # MLX splits K for this few row tiles: keep its kernel.
                act = nn.silu(down(normed) / hc)
            else:
                act = hc_prefill_nax.few_rows_down_silu(normed, down, rows, hc)
            if act is None:
                down_out = down(normed.reshape(*lead, hc * hidden)).reshape(
                    rows, module.hc_lowrank
                )
                act = _act(hc)(down_out)
            mixed, injection = hc_prefill_nax.up_tail(
                act, up, normed, inj_part, rows, hc, hidden
            )
        passthrough = (
            hyper_input if written is None else written.reshape(hyper_input.shape)
        )
        out = (
            mixed.reshape(*lead, hidden),
            passthrough,
            injection.reshape(*lead, hc),
        )
        signature = (
            "prefill_nax" if bitwise_validate else "verify_nax",
            dtype,
            hc,
            hidden,
            module.hc_lowrank,
            down.bits,
            up.bits,
            inject.bits,
            write is not None,
            fused_down,
        )
        if signature not in _VALIDATED:
            if bitwise_validate:
                # The kernels repeat MLX's quantized matmul arithmetic: check
                # the first call of each specialization against the MLX path
                # bit for bit (an MLX with a different qmm would fail here)
                # and keep the MLX path for good if they differ.
                reference = prefill_forward(module, hyper_input, write, nax=False)
                mx.eval(out, reference)
                if not all(
                    mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item()
                    for a, b in zip(out, reference)
                ):
                    _NAX_BROKEN = True
                    logger.warning(
                        "Qwen4 tensor-unit hyper-connection prefill kernels differ "
                        "from this MLX's quantized matmul; using the MLX matmul path"
                    )
                    return reference
            else:
                mx.eval(out)
            _VALIDATED.add(signature)
    except Exception as exc:  # noqa: BLE001 - optional native path
        _NAX_BROKEN = True
        logger.warning(
            "Qwen4 tensor-unit hyper-connection prefill kernels failed; using "
            "the MLX matmul path: %s",
            exc,
        )
        return None
    return out


def verify_forward(module, hyper_input, write=None):
    """Fused hyper-connection forward for armed non-row-exact verify (> MAX_ROWS).

    On M5 NAX hosts, runs norm_inject, the split-K/verify down projection, and
    NAX up_tail (128+ column tiles saturating the GPU, avoiding the 4-tile
    down_silu occupancy cliff at <= 64 rows). Elsewhere falls back to the
    4-dispatch MLX prefill path (fused write-norm and tail+inject).
    """
    hc, hidden = module.hc_count, module.hidden_size
    width = hc * hidden
    rows = _rows_of(hyper_input)
    inject = module.block_inject_weight if "block_inject_weight" in module else None
    if _nax_layout_ok(module, width, inject):
        flat = hyper_input.reshape(rows, width)
        fused = _nax_prefill(
            module,
            hyper_input,
            flat,
            write,
            rows,
            hc,
            hidden,
            hyper_input.dtype,
            inject,
            bitwise_validate=False,
        )
        if fused is not None:
            return fused
    return prefill_forward(module, hyper_input, write, nax=False)


def prefill_forward(module, hyper_input, write=None, nax=True):
    """Prefill with the fused stream norm and tail/inject epilogue; None on failure.

    ``write`` is a pending ``(branch, gate)`` residual write onto ``hyper_input``.
    The norm kernel applies it and returns the written stream as the passthrough;
    a module without inject weights then returns ``(mixed, written)``. With
    ``nax`` the projections run in hc_prefill_nax's kernels where they
    reproduce this path bit for bit.
    """
    global _FAILURE_LOGGED
    try:
        hc, hidden = module.hc_count, module.hidden_size
        width = hc * hidden
        dtype = hyper_input.dtype
        rows = _rows_of(hyper_input)
        flat = hyper_input.reshape(rows, width)
        inject = module.block_inject_weight if "block_inject_weight" in module else None
        if nax and _nax_prefill_ok(module, rows, width, inject):
            fused = _nax_prefill(
                module, hyper_input, flat, write, rows, hc, hidden, dtype, inject
            )
            if fused is not None:
                return fused
        if write is None:
            normed = _kernel_norm(module, flat, rows, hc, hidden, dtype, precise=True)
        else:
            operands = _write_operands(hyper_input, write, hidden, hc)
            if operands is None:
                return None
            written, normed = _kernel_write_norm(
                module, flat, *operands, rows, hc, hidden, dtype
            )
            hyper_input = written.reshape(hyper_input.shape)
        normed = normed.reshape(hyper_input.shape)
        mix = _down_silu(module.input_mix_weight_down, normed, rows, hc)
        up = _matrix_product(module.input_mix_weight_up, mix, rows)
        if up is None:
            up = module.input_mix_weight_up(mix)
        if inject is None or width % (256 * _pack_factor(inject.bits)):
            # Each of the 256 threads dots whole packs of the inject row.
            mixed = _tail(hc, hidden)(up, normed)
            injection = None if inject is None else 2 * mx.sigmoid(inject(normed) / hc)
        else:
            per_row = (
                _shares_matrix_rows(module, rows)
                and inject.bits == 8
                and hidden % 128 == 0
                and hidden <= _ROW_TAIL_MAX_HIDDEN
            )
            mixed, injection = _kernel(
                "omlx_qwen4_hc_row_tail"
                if per_row
                else "omlx_qwen4_hc_prefill_tail_inject",
                ["up", "xn", "inject_w", "inject_s", "inject_b"],
                ["mixed", "inj"],
                _ROW_TAIL_SOURCE if per_row else _TI_SOURCE,
                header=_HEADER + _TG_HEADER,
            )(
                inputs=[
                    up.reshape(rows, width),
                    normed.reshape(rows, width),
                    inject.weight,
                    inject.scales,
                    inject.biases,
                ],
                template=[
                    ("T", dtype),
                    ("BITS_I", inject.bits),
                    ("GS_I", inject.group_size),
                    ("K", width),
                    ("H", hidden),
                    ("HC", hc),
                ],
                grid=(hidden // 4, rows, 1) if per_row else (256, 1, rows),
                threadgroup=(hidden // 4 if per_row else 256, 1, 1),
                output_shapes=[(rows, hidden), (rows, hc)],
                output_dtypes=[dtype, dtype],
            )
            mixed = mixed.reshape(*hyper_input.shape[:-1], hidden)
            injection = injection.reshape(*hyper_input.shape[:-1], hc)
        signature = (
            "prefill",
            dtype,
            hc,
            hidden,
            module.hc_lowrank,
            module.input_mix_weight_down.bits,
            inject.bits if inject is not None else None,
            inject.group_size if inject is not None else None,
            write is not None,
        )
        if signature not in _VALIDATED:
            mx.eval(mixed) if injection is None else mx.eval(mixed, injection)
            _VALIDATED.add(signature)
        if injection is None:
            return mixed if write is None else (mixed, hyper_input)
        return mixed, hyper_input, injection
    except Exception as exc:  # noqa: BLE001 - optional native path
        if not _FAILURE_LOGGED:
            _FAILURE_LOGGED = True
            logger.warning(
                "Qwen4 fused hyper-connection kernels failed closed; using the "
                "canonical path: %s",
                exc,
            )
        return None


def fused_forward(module, hyper_input, write=None):
    """Return fused outputs, or None on construction or first-evaluation failure.

    ``write`` is a pending ``(branch, gate)`` residual write onto ``hyper_input``,
    applied inside the norm kernel as in :func:`prefill_forward`; the written
    stream is the passthrough, and a module without inject weights returns
    ``(mixed, written)``.
    """
    global _FAILURE_LOGGED
    try:
        hc, hidden, lowrank = module.hc_count, module.hidden_size, module.hc_lowrank
        width = hc * hidden
        batch, seq, _ = hyper_input.shape
        rows = batch * seq
        down, up = module["input_mix_weight_down"], module["input_mix_weight_up"]
        inject = module.get("block_inject_weight")
        flat = hyper_input.reshape(rows, width)
        dtype = hyper_input.dtype
        operands = None
        if write is not None:
            operands = _write_operands(hyper_input, write, hidden, hc)
            if operands is None:
                return None
        tile = _decode_v2_tile(rows, hc, hidden, lowrank, up.bits, inject is not None)
        if tile is not None:
            rps, up_threads = tile
            written, normed, parts = _kernel_norm_down(
                module, flat, operands, rows, hc, hidden, lowrank, dtype, down, inject, rps
            )
            mixed, injection = _kernel_up_mix(
                normed, parts, rows, hc, hidden, lowrank, dtype, up, inject is not None, up_threads
            )
        else:
            written, normed = (
                (None, _kernel_norm(module, flat, rows, hc, hidden, dtype))
                if operands is None
                else _kernel_write_norm(
                    module, flat, *operands, rows, hc, hidden, dtype, precise=False
                )
            )
            if inject is not None:
                inject_tensors = (inject.weight, inject.scales, inject.biases)
            else:
                inject_tensors = (down.weight, down.scales, down.biases)
            share_verify_weights = (
                rows == 10 and hc == 4 and hidden == 2048 and lowrank == 256
                and dtype == mx.bfloat16
                and down.bits == up.bits == 8 and down.group_size == up.group_size == 64
                and (inject is None or (inject.bits == 8 and inject.group_size == 64))
                and _device_name() == "Apple M5 Pro"
            )
            act, injection = _kernel(
                "omlx_qwen4_hc_verify_q8_down" if share_verify_weights else "omlx_qwen4_hc_fused_down",
                ["xn", "down_w", "down_s", "down_b", "inject_w", "inject_s", "inject_b"],
                ["act", "inj"],
                _D_Q8_VERIFY_SOURCE if share_verify_weights else _D_SOURCE,
                header=_HEADER,
            )(
                inputs=[normed, down.weight, down.scales, down.biases, *inject_tensors],
                template=[
                    ("T", dtype),
                    ("BITS_D", down.bits),
                    ("BITS_I", inject.bits if inject is not None else down.bits),
                    ("GS_D", down.group_size),
                    ("GS_I", inject.group_size if inject is not None else down.group_size),
                    ("K", width),
                    ("R", lowrank),
                    ("HC", hc),
                    ("INJ", 1 if inject is not None else 0),
                ],
                grid=(32, 8 * (lowrank // 8 + 1), rows // 5 if share_verify_weights else rows),
                threadgroup=(32, 8, 1),
                output_shapes=[(rows, lowrank), (rows, hc)],
                output_dtypes=[dtype, dtype],
            )
            mixed = _kernel(
                "omlx_qwen4_hc_verify_q8_up" if share_verify_weights else "omlx_qwen4_hc_fused_up",
                ["xn", "act", "up_w", "up_s", "up_b"],
                ["mixed"],
                _U_Q8_VERIFY_SOURCE if share_verify_weights else _U_SOURCE,
                header=_HEADER,
            )(
                inputs=[normed, act, up.weight, up.scales, up.biases],
                template=[
                    ("T", dtype),
                    ("BITS_U", up.bits),
                    ("GS_U", up.group_size),
                    ("K", width),
                    ("R", lowrank),
                    ("HC", hc),
                    ("H", hidden),
                ],
                grid=(256, hidden // 64, rows // 5 if share_verify_weights else rows),
                threadgroup=(256, 1, 1),
                output_shapes=[(rows, hidden)],
                output_dtypes=[dtype],
            )[0]
        if written is not None:
            hyper_input = written.reshape(hyper_input.shape)
        signature = (
            dtype,
            hc,
            hidden,
            lowrank,
            rows,
            down.bits,
            up.bits,
            inject.bits if inject is not None else None,
            down.group_size,
            up.group_size,
            inject.group_size if inject is not None else None,
            write is not None,
            tile,
        )
        if signature not in _VALIDATED:
            # Metal compilation is lazy. Validate once, without synchronizing
            # subsequent layers or decode steps using the same specialization.
            if inject is None:
                mx.eval(mixed)
            else:
                mx.eval(mixed, injection)
            _VALIDATED.add(signature)
        mixed = mixed.reshape(batch, seq, hidden)
        if inject is None:
            return mixed if write is None else (mixed, hyper_input)
        return mixed, hyper_input, injection.reshape(batch, seq, hc)
    except Exception as exc:  # noqa: BLE001 - optional native path
        if not _FAILURE_LOGGED:
            _FAILURE_LOGGED = True
            logger.warning(
                "Qwen4 fused hyper-connection kernels failed closed; using the "
                "canonical path: %s",
                exc,
            )
        return None


def _dense_ok(linear, dtype) -> bool:
    return (
        type(linear) is nn.Linear
        and isinstance(getattr(linear, "weight", None), mx.array)
        and linear.weight.dtype == dtype
        and "bias" not in linear
    )


def _check_dense_static_layout(module):
    hidden = getattr(module, "hidden_size", None)
    lowrank = getattr(module, "hc_lowrank", None)
    hc_count = getattr(module, "hc_count", None)
    if not (
        isinstance(hidden, int)
        and isinstance(lowrank, int)
        and isinstance(hc_count, int)
        and hidden > 0
        and lowrank > 0
        and hc_count > 0
        and hidden % 64 == 0
        and lowrank % 64 == 0
    ):
        return False
    norm = getattr(module, "hc_norm", None)
    if not (
        norm is not None
        and getattr(norm, "group_size", None) == hidden
        and isinstance(getattr(norm, "weight", None), mx.array)
        and norm.weight.dtype in _DTYPES
        and norm.weight.shape == (hc_count * hidden,)
    ):
        return False
    dtype = norm.weight.dtype
    if not (
        _dense_ok(getattr(module, "input_mix_weight_down", None), dtype)
        and _dense_ok(getattr(module, "input_mix_weight_up", None), dtype)
    ):
        return False
    if "block_inject_weight" in module and not _dense_ok(
        module.block_inject_weight, dtype
    ):
        return False
    return dtype


def dense_compatible(module, hyper_input: mx.array) -> bool:
    rows = _rows_of(hyper_input)
    if not enabled() or hyper_input.ndim != 3 or rows is None or rows <= 0:
        return False
    if mx.default_device() != mx.gpu:
        return False
    dtype = cached_per_module(
        module, "_omlx_hc_dense_layout", _check_dense_static_layout
    )
    return (
        hyper_input.dtype == dtype
        and hyper_input.shape[-1] == module.hc_count * module.hidden_size
    )


_DENSE_V2_MAX_ROWS = MAX_ROWS
_DENSE_UP_HPS = 2

# Exact MLX 0.32 Sigmoid in T (verified across all 65,536 bf16 and fp16 values).
_DENSE_V2_HEADER = r"""
inline half omlx_hc_sigmoid(half x) {
    auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
    return (x < 0) ? y : 1 - y;
}

inline bfloat omlx_hc_sigmoid(bfloat x) {
    const float g = float(x);
    const bfloat e = bfloat(1.0f + float(bfloat(metal::precise::exp(metal::abs(g)))));
    const bfloat sy = bfloat(metal::precise::divide(1.0f, float(e)));
    return g < 0.0f ? sy : bfloat(1.0f - float(sy));
}
"""

# Dense BF16/FP16 down/inject + activation (MLX gemv_t BN=8, K >= 16*R,
# K % 1024 == 0) and up + stream mix (MLX gemv_t BN=1 + _tail), bit-identical
# to canonical dense_forward across 1..16 decode/verify rows.
# Threadgroup (y=row, z=g) keeps consecutive verify rows on the same weight
# rows back to back for L1/L2 reuse without templating M or dividing gy.
_DENSE_DOWN_SOURCE = r"""
    const int row = int(threadgroup_position_in_grid.y);
    const int g = int(threadgroup_position_in_grid.z);
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    constexpr int NDG = R / RPS;
    constexpr int MAXR = RPS > HC ? RPS : HC;
    static_assert(K % 1024 == 0 && R % RPS == 0 && MAXR <= 32, "dense HC down geometry");
    threadgroup float tgp_res[8 * MAXR];
    const bool is_down = g < NDG;
    if (!is_down && INJ == 0) return;
    const int out_row = g * RPS;
    const device T* xrow = xn + (size_t)row * K;
    const device T* wbase = is_down ? (down_w + (size_t)out_row * K) : inject_w;
    const int nrows = is_down ? RPS : HC;
    float res[MAXR];
    for (int r = 0; r < MAXR; ++r) res[r] = 0.0f;
    for (int i = 0; i < K / 1024; ++i) {
        const int bn = i * 1024 + (int(sg) * 32 + int(lane)) * 4;
        float vc[4];
        for (int tn = 0; tn < 4; ++tn) vc[tn] = static_cast<float>(xrow[bn + tn]);
        for (int r = 0; r < nrows; ++r) {
            const device T* wl = wbase + (size_t)r * K + bn;
            T inter[4];
            for (int tn = 0; tn < 4; ++tn) inter[tn] = wl[tn];
            for (int tn = 0; tn < 4; ++tn) res[r] += inter[tn] * vc[tn];
        }
    }
    for (int r = 0; r < nrows; ++r) {
        for (ushort sn = 16; sn >= 1; sn >>= 1) {
            res[r] += simd_shuffle_down(res[r], sn);
        }
    }
    if (lane == 0) {
        for (int r = 0; r < nrows; ++r) tgp_res[sg * MAXR + r] = res[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && int(lane) < nrows) {
        const int r = int(lane);
        float total = tgp_res[r];
        for (int sgn = 1; sgn < 8; ++sgn) total += tgp_res[sgn * MAXR + r];
        const T d = static_cast<T>(total);
        const T q = static_cast<T>(float(d) / float(HC));
        if (is_down) {
            act[(size_t)row * R + out_row + r] = q * omlx_hc_sigmoid(q);
        } else {
            inj[(size_t)row * HC + r] = static_cast<T>(2.0f * float(omlx_hc_sigmoid(q)));
        }
    }
"""

_DENSE_U2_SOURCE = r"""
    constexpr int NSG = 4;
    const int row = int(threadgroup_position_in_grid.y);
    const int hb = int(threadgroup_position_in_grid.z);
    const uint t = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    threadgroup T acts[R];
    const device T* act_row = act + (size_t)row * R;
    for (int i = int(t); i < R; i += NSG * 32) {
        acts[i] = act_row[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int h0 = (hb * NSG + int(sg)) * HPS;
    float acc[HPS][HC];
    for (int j = 0; j < HPS; ++j) {
        for (int s = 0; s < HC; ++s) acc[j][s] = 0.0f;
    }
    for (int i = 0; i < R / 128; ++i) {
        const int bn = i * 128 + int(lane) * 4;
        float vc[4];
        for (int tn = 0; tn < 4; ++tn) vc[tn] = static_cast<float>(acts[bn + tn]);
        for (int j = 0; j < HPS; ++j) {
            const int h = h0 + j;
            for (int s = 0; s < HC; ++s) {
                const device T* wl = up_w + ((size_t)s * H + h) * R + bn;
                T inter[4];
                for (int tn = 0; tn < 4; ++tn) inter[tn] = wl[tn];
                for (int tn = 0; tn < 4; ++tn) acc[j][s] += inter[tn] * vc[tn];
            }
        }
    }
    if (R % 128 != 0) {
        const int bn = (R / 128) * 128 + int(lane) * 4;
        if (bn < R) {
            float vc[4];
            for (int tn = 0; tn < 4; ++tn) vc[tn] = static_cast<float>(acts[bn + tn]);
            for (int j = 0; j < HPS; ++j) {
                const int h = h0 + j;
                for (int s = 0; s < HC; ++s) {
                    const device T* wl = up_w + ((size_t)s * H + h) * R + bn;
                    T inter[4];
                    for (int tn = 0; tn < 4; ++tn) inter[tn] = wl[tn];
                    for (int tn = 0; tn < 4; ++tn) acc[j][s] += inter[tn] * vc[tn];
                }
            }
        }
    }
    for (int j = 0; j < HPS; ++j) {
        for (int s = 0; s < HC; ++s) {
            for (ushort sn = 16; sn >= 1; sn >>= 1) {
                acc[j][s] += simd_shuffle_down(acc[j][s], sn);
            }
        }
    }
    if (lane == 0) {
        for (int j = 0; j < HPS; ++j) {
            const int h = h0 + j;
            const device T* xnr = xn + (size_t)row * K + h;
            T mix_acc = T(0.0f);
            for (int s = 0; s < HC; ++s) {
                const T g = omlx_hc_sigmoid(static_cast<T>(acc[j][s]));
                const T p = T(float(g) * float(xnr[(size_t)s * H]));
                mix_acc = (s == 0) ? p : T(float(mix_acc) + float(p));
            }
            mixed[(size_t)row * H + h] = T(float(mix_acc) * (1.0f / float(HC)));
        }
    }
"""


_DENSE_DOWN_RPS = 4


def _dense_decode_v2(rows: int, hc: int, hidden: int, lowrank: int) -> bool:
    width = hc * hidden
    return (
        _DECODE_V2
        and 1 <= rows <= _DENSE_V2_MAX_ROWS
        and hc == 4
        and width % 1024 == 0
        and width >= 16 * lowrank
        and lowrank % _DENSE_DOWN_RPS == 0
        and 64 < lowrank < 16 * width
        and lowrank % 4 == 0
        and lowrank * 2 <= _TG_MEMORY_BYTES
        and hidden % (4 * _DENSE_UP_HPS) == 0
    )


def _kernel_dense_down(normed, rows, hc, hidden, lowrank, dtype, down, inject):
    width = hc * hidden
    ndg = lowrank // _DENSE_DOWN_RPS
    inj_w = inject["weight"] if inject is not None else down["weight"]
    return _kernel(
        "omlx_qwen4_hc_dense_decode_down",
        ["xn", "down_w", "inject_w"],
        ["act", "inj"],
        _DENSE_DOWN_SOURCE,
        header=_DENSE_V2_HEADER,
    )(
        inputs=[normed, down["weight"], inj_w],
        template=[
            ("T", dtype),
            ("K", width),
            ("R", lowrank),
            ("HC", hc),
            ("INJ", 1 if inject is not None else 0),
            ("RPS", _DENSE_DOWN_RPS),
        ],
        grid=(256, rows, ndg + int(inject is not None)),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, lowrank), (rows, hc)],
        output_dtypes=[dtype, dtype],
    )


def _kernel_dense_up_mix(normed, act, rows, hc, hidden, lowrank, dtype, up):
    return _kernel(
        "omlx_qwen4_hc_dense_decode_up",
        ["xn", "act", "up_w"],
        ["mixed"],
        _DENSE_U2_SOURCE,
        header=_DENSE_V2_HEADER,
    )(
        inputs=[normed, act, up["weight"]],
        template=[
            ("T", dtype),
            ("K", hc * hidden),
            ("H", hidden),
            ("R", lowrank),
            ("HC", hc),
            ("HPS", _DENSE_UP_HPS),
        ],
        grid=(128, rows, hidden // (4 * _DENSE_UP_HPS)),
        threadgroup=(128, 1, 1),
        output_shapes=[(rows, hidden)],
        output_dtypes=[dtype],
    )[0]


def _nax_dense_prefill_ok(rows: int, hc: int, hidden: int, lowrank: int) -> bool:
    return (
        not _NAX_DISABLED
        and not _NAX_BROKEN
        and hc == 4
        and hidden % hc_prefill_nax.UP_COLS == 0
        and lowrank % 32 == 0
        and hc_prefill_nax.plain_qmm_nax(rows, hc * hidden)
        and _nax_available()
    )


def _nax_dense_up_tail(mix, up, normed, rows: int, hc: int, hidden: int):
    global _NAX_BROKEN
    dtype = mix.dtype
    lowrank = mix.shape[-1]
    width = hc * hidden
    try:
        mixed = hc_prefill_nax.up_tail_dense(
            mix.reshape(rows, lowrank),
            up,
            normed.reshape(rows, width),
            rows,
            hc,
            hidden,
        ).reshape(*mix.shape[:-1], hidden)
        signature = ("dense_prefill_nax", dtype, hc, hidden, lowrank)
        if signature not in _VALIDATED:
            reference = _tail(hc, hidden)(up(mix), normed)
            mx.eval(mixed, reference)
            if not mx.array_equal(
                mixed.view(mx.uint16), reference.view(mx.uint16)
            ).item():
                _NAX_BROKEN = True
                logger.warning(
                    "Qwen4 tensor-unit dense hyper-connection prefill kernel "
                    "differs from this MLX's matmul; using the MLX matmul path"
                )
                return reference
            _VALIDATED.add(signature)
        return mixed
    except Exception as exc:
        _NAX_BROKEN = True
        logger.warning(
            "Qwen4 tensor-unit dense hyper-connection prefill kernel failed; "
            "using the MLX matmul path: %s",
            exc,
        )
        return None


def dense_forward(module, hyper_input, write=None, target_verify=False, nax=True):
    global _FAILURE_LOGGED
    try:
        hc, hidden, lowrank = module.hc_count, module.hidden_size, module.hc_lowrank
        width = hc * hidden
        dtype = hyper_input.dtype
        rows = _rows_of(hyper_input)
        flat = hyper_input.reshape(rows, width)
        inject = module.block_inject_weight if "block_inject_weight" in module else None
        if write is None:
            normed = _kernel_norm(module, flat, rows, hc, hidden, dtype, precise=True)
        else:
            operands = _write_operands(hyper_input, write, hidden, hc)
            if operands is None:
                return None
            written, normed = _kernel_write_norm(
                module, flat, *operands, rows, hc, hidden, dtype, precise=True
            )
            hyper_input = written.reshape(hyper_input.shape)
        down, up = module.input_mix_weight_down, module.input_mix_weight_up
        if (rows == 1 or target_verify) and _dense_decode_v2(
            rows, hc, hidden, lowrank
        ):
            act, inj = _kernel_dense_down(
                normed, rows, hc, hidden, lowrank, dtype, down, inject
            )
            mixed = _kernel_dense_up_mix(normed, act, rows, hc, hidden, lowrank, dtype, up)
            signature = (
                "dense_v2",
                dtype,
                hc,
                hidden,
                lowrank,
                inject is not None,
            )
            if signature not in _VALIDATED:
                mx.eval(mixed) if inject is None else mx.eval(mixed, inj)
                _VALIDATED.add(signature)
            lead = hyper_input.shape[:-1]
            mixed = mixed.reshape(*lead, hidden)
            if inject is None:
                return mixed if write is None else (mixed, hyper_input)
            return mixed, hyper_input, inj.reshape(*lead, hc)
        normed = normed.reshape(hyper_input.shape)
        if target_verify:
            down_out = _target_verify_linear(down, normed)
            mix = _act(hc)(down_out)
            up_out = _target_verify_linear(up, mix)
            inj_out = None if inject is None else _target_verify_linear(inject, normed)
            mixed = _tail(hc, hidden)(up_out, normed)
        else:
            if inject is not None:
                combined_w, (d_rows,) = stacked_weights(
                    (down, inject), "_omlx_hc_dense_down_inject"
                )
                combined = mx.matmul(normed, combined_w.swapaxes(-1, -2))
                mix = _act(hc)(combined[..., :d_rows])
                inj_out = combined[..., d_rows:]
            else:
                mix = _act(hc)(down(normed))
                inj_out = None
            mixed = None
            if nax and _nax_dense_prefill_ok(rows, hc, hidden, lowrank):
                mixed = _nax_dense_up_tail(mix, up, normed, rows, hc, hidden)
            if mixed is None:
                mixed = _tail(hc, hidden)(up(mix), normed)
        if inj_out is None:
            return mixed if write is None else (mixed, hyper_input)
        injection = _inj_act(hc)(inj_out)
        return mixed, hyper_input, injection
    except Exception as exc:  # noqa: BLE001
        if not _FAILURE_LOGGED:
            _FAILURE_LOGGED = True
            logger.warning(
                "Qwen4 fused hyper-connection kernels failed closed; using the "
                "canonical path: %s",
                exc,
            )
        return None


__all__ = [
    "MAX_ROWS",
    "compatible",
    "dense_compatible",
    "dense_forward",
    "enabled",
    "fused_forward",
    "prefill_compatible",
    "prefill_forward",
    "verify_forward",
    "write_enabled",
]
