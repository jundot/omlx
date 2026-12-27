# SPDX-License-Identifier: Apache-2.0
"""The 512 best blocks of each QSA prompt row, reading its scores once.

A floor taken from evenly spaced samples leaves a few times 512 candidates, and
the winners are selected among those. A row whose floor leaves fewer than 512 or
more than ``CAP`` candidates is selected from all of its scores instead.
"""

from __future__ import annotations

import functools

import mlx.core as mx

TOPK = 512
THREADS = 256
CAP = 3072
SAMPLES = 2048
# M5 Max: the six-pass selector is as fast at 8,192 blocks.
MIN_BLOCKS = 12288

_HEADER = r"""
inline uint okey(float x) {
    uint b = as_type<uint>(x);
    if ((b & 0x7fffffffu) == 0u) b = 0u;
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
inline uint4 okey4(float4 x) {
    uint4 b = as_type<uint4>(x);
    b = select(b, uint4(0), (b & 0x7fffffffu) == 0u);
    return select(b | 0x80000000u, ~b, (b & 0x80000000u) != 0u);
}
"""

_SOURCE = r"""
    constexpr uint SG = THREADS / 32;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint row = threadgroup_position_in_grid.x;
    const uint K = uint(params[0]);
    threadgroup atomic_uint hist[256];
    threadgroup uint state[2];
    threadgroup uint pa[SG];
    threadgroup uint pb[SG];
    threadgroup uint ck[CAP];
    threadgroup uint ci[CAP];
    const device float* s = scores + size_t(row) * K;
    device int* o = out + size_t(row) * TOPK;
    constexpr uint PT = SAMPLES / THREADS;

    // Two radix passes fix the floor's top 16 key bits; the rest are zero.
    uint mine[PT];
    for (uint j = 0; j < PT; ++j) {
        mine[j] = okey(s[(uint64_t(tid * PT + j) * K) / SAMPLES]);
    }
    uint floor_key = 0;
    {
        uint need = uint(params[1]);
        for (int shift = 24; shift >= 16; shift -= 8) {
            atomic_store_explicit(&hist[tid], 0, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint j = 0; j < PT; ++j) {
                if (shift == 24 || (mine[j] >> 24) == (floor_key >> 24)) {
                    atomic_fetch_add_explicit(&hist[(mine[j] >> uint(shift)) & 255u], 1, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                uint b = 255;
                for (;; --b) {
                    const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                    if (c >= need || b == 0) break;
                    need -= c;
                }
                state[0] = b; state[1] = need;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            floor_key |= state[0] << uint(shift);
            need = state[1];
        }
    }

    // Each thread reads one contiguous segment and packs its candidates in index order.
    const uint seg = (K + THREADS - 1) / THREADS;
    const uint start = min(tid * seg, K), stop = min(start + seg, K);
    uint mask[MASKW];
    uint cnt = 0;
    for (uint m = 0; m < MASKW; ++m) {
        uint bits = 0;
        const uint a = start + m * 32;
        if (a + 32 <= stop) {
            for (uint q = 0; q < 8; ++q) {
                const uint4 k4 = okey4(*(const device packed_float4*)(s + a + q * 4));
                const bool4 hit = k4 >= floor_key;
                bits |= (uint(hit.x) | (uint(hit.y) << 1) | (uint(hit.z) << 2) | (uint(hit.w) << 3)) << (q * 4);
            }
        } else {
            for (uint e = a; e < stop; ++e) bits |= uint(okey(s[e]) >= floor_key) << (e - a);
        }
        mask[m] = bits;
        cnt += popcount(bits);
    }
    uint pos = simd_prefix_exclusive_sum(cnt);
    if (lane == 31) pa[sg] = pos + cnt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint total = 0;
    for (uint g = 0; g < SG; ++g) {
        if (g == sg) pos += total;
        total += pa[g];
    }

    if (total >= TOPK && total <= CAP) {
        for (uint m = 0; m < MASKW; ++m) {
            uint bits = mask[m];
            while (bits != 0) {
                const uint e = start + m * 32 + ctz(bits);
                bits &= bits - 1;
                ck[pos] = okey(s[e]);
                ci[pos] = e;
                ++pos;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint cseg = (total + THREADS - 1) / THREADS;
        const uint c0 = min(tid * cseg, total), c1 = min(c0 + cseg, total);
        uint prefix = 0, greater = 0;
        for (int shift = 24; shift >= 0; shift -= 8) {
            atomic_store_explicit(&hist[tid], 0, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint c = c0; c < c1; ++c) {
                const uint k = ck[c];
                if (shift == 24 || (k >> uint(shift + 8)) == (prefix >> uint(shift + 8))) {
                    atomic_fetch_add_explicit(&hist[(k >> uint(shift)) & 255u], 1, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                uint g = greater, b = 255;
                for (;; --b) {
                    const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                    if (g + c >= TOPK || b == 0) break;
                    g += c;
                }
                state[0] = b; state[1] = g;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            prefix |= state[0] << uint(shift);
            greater = state[1];
        }
        uint ng = 0, nt = 0;
        for (uint c = c0; c < c1; ++c) {
            ng += uint(ck[c] > prefix);
            nt += uint(ck[c] == prefix);
        }
        // The highest indices win a tie at the cutoff.
        uint pg = simd_prefix_exclusive_sum(ng), pt = simd_prefix_exclusive_sum(nt);
        if (lane == 31) { pa[sg] = pg + ng; pb[sg] = pt + nt; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint tg_ = 0, tt = 0;
        for (uint g = 0; g < SG; ++g) {
            if (g == sg) { pg += tg_; pt += tt; }
            tg_ += pa[g]; tt += pb[g];
        }
        const uint skip = tt - (TOPK - greater);
        for (uint c = c0; c < c1; ++c) {
            const uint k = ck[c];
            if (k > prefix) {
                o[pg + (pt > skip ? pt - skip : 0)] = int(ci[c]);
                ++pg;
            } else if (k == prefix) {
                if (pt >= skip) o[pg + pt - skip] = int(ci[c]);
                ++pt;
            }
        }
        return;
    }

    // The floor missed: select from the whole row.
    uint prefix = 0, greater = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        atomic_store_explicit(&hist[tid], 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = start; e < stop; ++e) {
            const uint k = okey(s[e]);
            if (shift == 24 || (k >> uint(shift + 8)) == (prefix >> uint(shift + 8))) {
                atomic_fetch_add_explicit(&hist[(k >> uint(shift)) & 255u], 1, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            uint g = greater, b = 255;
            for (;; --b) {
                const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (g + c >= TOPK || b == 0) break;
                g += c;
            }
            state[0] = b; state[1] = g;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix |= state[0] << uint(shift);
        greater = state[1];
    }
    uint ng = 0, nt = 0;
    for (uint e = start; e < stop; ++e) {
        const uint k = okey(s[e]);
        ng += uint(k > prefix);
        nt += uint(k == prefix);
    }
    uint pg = simd_prefix_exclusive_sum(ng), pt = simd_prefix_exclusive_sum(nt);
    if (lane == 31) { pa[sg] = pg + ng; pb[sg] = pt + nt; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tg_ = 0, tt = 0;
    for (uint g = 0; g < SG; ++g) {
        if (g == sg) { pg += tg_; pt += tt; }
        tg_ += pa[g]; tt += pb[g];
    }
    const uint skip = tt - (TOPK - greater);
    for (uint e = start; e < stop; ++e) {
        const uint k = okey(s[e]);
        if (k > prefix) {
            o[pg + (pt > skip ? pt - skip : 0)] = int(e);
            ++pg;
        } else if (k == prefix) {
            if (pt >= skip) o[pg + pt - skip] = int(e);
            ++pt;
        }
    }
"""


@functools.cache
def _kernel():
    return mx.fast.metal_kernel(
        name="omlx_qwen4_qsa_prefill_topk",
        input_names=["scores", "params"],
        output_names=["out"],
        source=_SOURCE,
        header=_HEADER,
    )


def _sample_rank(blocks: int) -> int:
    expected = SAMPLES * TOPK / blocks
    return max(1, int(min(expected * 1.6 + 8, SAMPLES * CAP / blocks * 0.7)))


def topk_indices(scores: mx.array) -> mx.array:
    """``scores`` [1, rows, blocks] fp32 -> int32 [1, rows, 512], ascending."""
    _, rows, blocks = scores.shape
    segment = (blocks + THREADS - 1) // THREADS
    words = max(8, 1 << ((segment + 31) // 32 - 1).bit_length())
    params = mx.array([blocks, _sample_rank(blocks)], dtype=mx.int32)
    return _kernel()(
        inputs=[scores, params],
        template=[
            ("TOPK", TOPK),
            ("THREADS", THREADS),
            ("CAP", CAP),
            ("SAMPLES", SAMPLES),
            ("MASKW", words),
        ],
        grid=(rows * THREADS, 1, 1),
        threadgroup=(THREADS, 1, 1),
        output_shapes=[(1, rows, TOPK)],
        output_dtypes=[mx.int32],
    )[0]
