# SPDX-License-Identifier: Apache-2.0
# Portions Copyright 2026 Morrowmake (https://github.com/Morrowmake/fitq), adapted for oMLX.
# Licensed under the Apache License, Version 2.0. Search rules and code tables from FITQ fitq/convert/enc/pm_viterbi.cu, pmsplit.cu and fitq/format/specs; the Metal kernel is new.
"""Trellis tile search: the code states of a 16 x 16 tile with the lowest squared error.

A tile is a ring of 64 steps of 4 values. A beam search keeps the ``KEEP[code]``
cheapest partial state sequences per step; the next beam is the cheapest
successors by (cost bits, state), the parent of each the first of its bucket
in beam order. Pass 1 runs on the ring rolled by 32 steps, pass 2 starts and
ends on the group pass 1 left at that step, so the stored ring closes. One
threadgroup searches one tile. Each step collects candidates in ascending beam
cost and stops once none can get below the working threshold; hits go to a
buffer that spills to device memory, and a histogram of them lowers the
threshold mid-pass once the beam is full. Radix passes sort the beam buckets
and pick the cheapest survivors. Every threshold is exact, so the states equal
the full search. Status -2 marks a tile whose cost ties defeat every
threshold, -1 one with no surviving candidate.

The states decode as in ``codes``; ``tile_words`` stores them in the tile
word order ``codes.repack`` reads.
"""

from __future__ import annotations

import functools
import re

import mlx.core as mx
import numpy as np

from . import codes

UNIT = {
    "t2": 0.01878814958035946,
    "t2p5": 0.020539404824376106,
    "t3": 0.02089974470436573,
    "t3p5": 0.14546477794647217,
    "t4": 0.12019883841276169,
    "t5": 0.033017490059137344,
    "t6": 0.036778420209884644,
}
KEEP = {
    "t2": 1024,
    "t2p5": 512,
    "t3": 128,
    "t3p5": 1024,
    "t4": 1024,
    "t5": 1024,
    "t6": 1024,
}
_SPILL = {
    "t2": 16384,
    "t2p5": 8192,
    "t3": 2048,
    "t3p5": 12288,
    "t4": 12288,
    "t5": 12288,
    "t6": 12288,
}
_LAUNCH = {
    14: {
        "t2": dict(threads=576, buf=1280, jc=2, bal=1, trigs=128),
        "t2p5": dict(threads=256, buf=1024, jc=2, bal=1, trigs=32),
        "t3": dict(threads=128, buf=512, jc=1, bal=1, trigs=32),
        "t3p5": dict(threads=768, buf=1280, jc=2, bal=0, trigs=128),
        "t4": dict(threads=768, buf=1280, jc=2, bal=1, trigs=128),
        "t5": dict(threads=768, buf=1280, jc=2, bal=1, trigs=128),
        "t6": dict(threads=704, buf=1280, jc=2, bal=1, trigs=128),
    },
    15: {
        "t2": dict(threads=1024, buf=1280, jc=2, bal=1, trigs=128),
        "t2p5": dict(threads=256, buf=1024, jc=2, bal=1, trigs=32),
        "t3": dict(threads=128, buf=512, jc=1, bal=1, trigs=32),
        "t3p5": dict(threads=1024, buf=1280, jc=2, bal=0, trigs=128),
        "t4": dict(threads=1024, buf=1280, jc=2, bal=1, trigs=128),
        "t5": dict(threads=1024, buf=1280, jc=2, bal=1, trigs=128),
        "t6": dict(threads=1024, buf=1280, jc=2, bal=1, trigs=128),
    },
    17: {
        "t2": dict(threads=768, buf=1280, jc=2, bal=1, trigs=128),
        "t2p5": dict(threads=128, buf=1024, jc=2, bal=1, trigs=32),
        "t3": dict(threads=64, buf=320, jc=1, bal=1, trigs=32),
        "t3p5": dict(threads=1024, buf=1280, jc=2, bal=0, trigs=128),
        "t4": dict(threads=768, buf=1280, jc=2, bal=1, trigs=128),
        "t5": dict(threads=768, buf=1280, jc=2, bal=1, trigs=128),
        "t6": dict(threads=768, buf=1280, jc=2, bal=1, trigs=128),
    },
}
# mlx: array sizes are int32, so one launch keeps its back-pointer words below 2^31.
_BP_WORDS = 1 << 29
_MAX_TILES = 16384

_HEADER = r"""
#define QINF as_type<float>(0x7f800000u)
constant uint SYK[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
constant uint SK0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
constant uint SK1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
inline ulong shx(ulong v, ushort m) { uint2 u = as_type<uint2>(v); u.x = simd_shuffle_xor(u.x, m); u.y = simd_shuffle_xor(u.y, m); return as_type<ulong>(u); }
inline uint shx(uint v, ushort m) { return simd_shuffle_xor(v, m); }
inline uint hist_shift(uint span) { if (span <= 256u) return 0u; const uint bits = 32u - clz(span - 1u); return bits > 8u ? bits - 8u : 0u; }
template <typename T> inline T sg_step(T v, uint lane, ushort j, bool asc) {
  const T o = shx(v, j);
  const bool tmin = ((lane & j) == 0) == asc;
  return tmin ? (o < v ? o : v) : (o < v ? v : o);
}
template <typename T, typename P> inline void sg_sort32(P p, uint n, uint lane, T maxv) {
  T v = lane < n ? p[lane] : maxv;
  const ushort top = n <= 4 ? 4 : n <= 8 ? 8 : n <= 16 ? 16 : 32;
  for (ushort k2 = 2; k2 <= top; k2 <<= 1) {
    const bool asc = (k2 == top) || ((lane & k2) == 0);
    for (ushort j2 = k2 >> 1; j2 > 0; j2 >>= 1) v = sg_step(v, lane, j2, asc);
  }
  if (lane < n) p[lane] = v;
}
template <typename T, typename P> inline void sg_sort64(P p, uint n, uint lane, T maxv) {
  T ka = p[lane];
  T kb = lane + 32 < n ? p[lane + 32] : maxv;
  for (ushort k2 = 2; k2 <= 16; k2 <<= 1) {
    const bool asc = (lane & k2) == 0;
    for (ushort j2 = k2 >> 1; j2 > 0; j2 >>= 1) { ka = sg_step(ka, lane, j2, asc); kb = sg_step(kb, lane, j2, asc); }
  }
  for (ushort j2 = 16; j2 > 0; j2 >>= 1) { ka = sg_step(ka, lane, j2, true); kb = sg_step(kb, lane, j2, false); }
  const T lo = kb < ka ? kb : ka, hi = kb < ka ? ka : kb;
  ka = lo; kb = hi;
  for (ushort j2 = 16; j2 > 0; j2 >>= 1) { ka = sg_step(ka, lane, j2, true); kb = sg_step(kb, lane, j2, true); }
  p[lane] = ka;
  if (lane + 32 < n) p[lane + 32] = kb;
}
"""

_SOURCE = r"""
constexpr uint SPLIT = @SPLIT@, L = @L@, KS = @KS@, K = @K@, BUF = @BUF@, TPB = @TPB@, NT = 64, DEVB = @DEVB@, NOFREE = @NOFREE@;
constexpr uint Q2 = @Q2@, NF = @NF@, SC = @SC@, DELTA = @DELTA@, CMAX = @CMAX@;
constexpr uint LG = L - KS, LB = LG - KS, R = 1u << KS;
constexpr uint maskG = (1u << LG) - 1u, maskB = (1u << LB) - 1u, maskL = (L == 32) ? 0xFFFFFFFFu : ((1u << L) - 1u);
constexpr uint HB = (KS > 8) ? KS - 8 : 0, HMASK = (1u << HB) - 1u;
constexpr uint LOWB = (KS < 8) ? 8 - KS : 0, LOWMASK = (1u << LOWB) - 1u;
constexpr float CEN = @CEN@, UNIT = @UNIT@;
constexpr uint NSG = TPB / 32;
#define U2F(q) (as_type<float>(0x4B000000u | (q)) - 8388608.0f)
#define SBK(x) (SPLIT ? (uint)(bG[mem[sst[x]]] & maskB) : (uint)sbk[x])
#define BAR threadgroup_barrier(DEVB ? (mem_flags::mem_threadgroup | mem_flags::mem_device) : mem_flags::mem_threadgroup)
#define BARD threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device)
#define RLX memory_order_relaxed
constexpr uint MAXPASS = 24, SPILL = @SPILL@;
constexpr float TMUL = @TMUL@;
constexpr uint SB = SPLIT ? 1u : 65536u / R;
constexpr uint MS = SPLIT ? 1u : (uint)(((ulong)(K + BUF) / 2 * SB * R + (1ul << LG) - 1) >> LG);
constexpr uint BKSH = (LB > 8) ? LB - 8 : 0;
constexpr uint NKR = (BUF + TPB - 1) / TPB;
constexpr uint VPAIR = (!SPLIT && KS <= 10) ? 1u : 0u;
constexpr uint BAL = @BAL@, JC = @JC@, TRIG0 = K + K / 8, TRIGS = @TRIGS@;
constexpr ushort NONE = 0xFFFF;
constexpr uint SCX = 3 * NSG;

threadgroup float xs[256];
threadgroup uint bGt[DEVB ? 1 : K];
threadgroup float bMt[DEVB ? 1 : K];
threadgroup ushort mem[K];
threadgroup ushort sbk[SPLIT ? 1 : K];
threadgroup uint symK[SPLIT ? 512 : 256];
threadgroup ushort sst[K + 1];
threadgroup float elb[256];
threadgroup float e0s[256];
threadgroup uchar ro[256];
threadgroup float tab[SPLIT ? 256 : 4];
threadgroup atomic_uint hist[256];
threadgroup ulong buft[DEVB ? 512 : BUF];
threadgroup uint bk32t[DEVB ? K : 1];
threadgroup ushort jslt[DEVB ? 1 : K];
threadgroup atomic_uint cnt_a, work_a, tw_a, trig_a, lock_a, aux_a, aux_b;
threadgroup uint sc[3 * NSG + 8];

const uint tile = threadgroup_position_in_grid.x;
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
device uint* bpt = bp + (size_t)tile * NT * K;
device uint* bGd = scr + (size_t)tile * (2 * K + 2 * BUF);
device ulong* spl_t = (device ulong*)(spl + (size_t)tile * (SPILL + BUF) * 2);
threadgroup atomic_uint* bcnt = (threadgroup atomic_uint*)elb;
threadgroup uint* boff = (threadgroup uint*)e0s;
threadgroup atomic_uint* bcur = (threadgroup atomic_uint*)symK;

#define bG bGt
#define bM bMt
#define buf buft
threadgroup uint* bk32 = (threadgroup uint*)buft;
threadgroup ushort* jslot = jslt;

#define BITONIC(TY, P, N) { \
  uint P2 = 1; while (P2 < (N)) P2 <<= 1; \
  for (uint k2 = 2; k2 <= P2; k2 <<= 1) { \
    for (uint i = tid; i < P2 / 2; i += TPB) { \
      const uint h = k2 >> 1, blk = i / h, off = i % h; \
      const uint a = blk * k2 + off, b = blk * k2 + k2 - 1 - off; \
      if (b < (N)) { const TY A = P[a], Bv = P[b]; if (A > Bv) { P[a] = Bv; P[b] = A; } } \
    } \
    BAR; \
    for (uint j2 = k2 >> 2; j2 > 0; j2 >>= 1) { \
      for (uint i = tid; i < P2 / 2; i += TPB) { \
        const uint blk = i / j2, off = i % j2; \
        const uint a = blk * 2 * j2 + off, b = a + j2; \
        if (b < (N)) { const TY A = P[a], Bv = P[b]; if (A > Bv) { P[a] = Bv; P[b] = A; } } \
      } \
      BAR; \
    } \
  } }

#define HSCAN(HP, ACC0, WANT, EB, CLE) { \
  uint acc_ = (ACC0); EB = 255; CLE = 0; bool f_ = false; \
  for (uint b_ = 0; b_ < 256 && !f_; b_ += 32) { \
    const uint hv_ = atomic_load_explicit(&HP[b_ + lane], RLX); \
    const uint inc_ = simd_prefix_inclusive_sum(hv_); \
    const bool rc_ = acc_ + inc_ >= (WANT); \
    if (simd_any(rc_)) { const uint l_ = simd_min(rc_ ? lane : 32u); EB = b_ + l_; CLE = acc_ + simd_shuffle(inc_, (ushort)l_); f_ = true; } \
    else acc_ += simd_broadcast(inc_, 31); \
  } \
  if (!f_) CLE = acc_; }

#define COMMIT(HIT, BEST, U) \
  if (simd_any(HIT)) { \
    uint pre, tot; \
    if (BAL) { const uint bm_ = uint(simd_vote::vote_t(simd_ballot(HIT))); pre = popcount(bm_ & ((1u << lane) - 1u)); tot = popcount(bm_); } \
    else { pre = simd_prefix_exclusive_sum((uint)(HIT)); tot = simd_sum((uint)(HIT)); } \
    uint b0 = 0; \
    if (lane == 0) b0 = atomic_fetch_add_explicit(&cnt_a, tot, RLX); \
    b0 = simd_broadcast(b0, 0); \
    if (HIT) { \
      const uint ix = b0 + pre; \
      const uint uc = as_type<uint>(BEST); \
      const ulong key = ((ulong)uc << 32) | (ulong)(U); \
      if (ix < BUF) buf[ix] = key; \
      else if (ix < BUF + SPILL) spl_t[ix - BUF] = key; \
      if (useh) atomic_fetch_add_explicit(&hist[min(uc > u_base ? (uc - u_base) >> sh : 0u, 255u)], 1u, RLX); \
    } \
    if (useh) { \
      uint go = 0; \
      if (lane == 0 && b0 + tot >= atomic_load_explicit(&trig_a, RLX)) { \
        uint ex = 0; \
        if (atomic_compare_exchange_weak_explicit(&lock_a, &ex, 1u, RLX, RLX)) go = 1; \
      } \
      if (simd_broadcast(go, 0)) { \
        uint eb, cle; \
        HSCAN(hist, 0u, K, eb, cle); \
        uint utw = 0; \
        if (lane == 0) { \
          if (eb < 255) { const uint un = u_base + ((eb + 1) << sh); if (un > u_base && un < uT0) atomic_fetch_min_explicit(&tw_a, un, RLX); } \
          atomic_fetch_add_explicit(&trig_a, TRIGS, RLX); \
          atomic_store_explicit(&lock_a, 0u, RLX); \
          utw = atomic_load_explicit(&tw_a, RLX); \
        } \
        Tw = as_type<float>(simd_broadcast(utw, 0)); \
      } \
    } \
  }

for (uint i = tid; i < 256; i += TPB) xs[i] = X[(size_t)tile * 256 + i];
BAR;

uint npass_total = 0;
int status_v = 0;
uint o_group = 0;

for (uint pass = 1; pass <= 2; pass++) {
  const bool free0 = (pass == 1) && (SPLIT == 0) && !NOFREE;
  const bool cend = (pass == 2);
  const uint en = o_group;
  const bool fused = SPLIT && cend;
  const uint n_loop = fused ? NT - 4 : NT;
  uint Kcur;
  if (free0) {
    Kcur = 0;
  } else {
    if (tid == 0) { bG[0] = (pass == 1) ? 0u : (o_group & maskG); bM[0] = 0.0f; }
    Kcur = 1;
  }
  float spread = 4.0f;
  BAR;

  for (uint t = 0; t < n_loop; t++) {
    const bool virt = free0 && t == 0;
    const uint xt = (pass == 1) ? ((t + NT / 2) & (NT - 1)) : t;
    const float x0 = xs[4 * xt], x1 = xs[4 * xt + 1], x2 = xs[4 * xt + 2], x3 = xs[4 * xt + 3];
    const uint ph = t & 3;
    uint nnb = 0;
    if (virt) {
      nnb = 1u << LB;
    } else {
      for (uint i = tid; i < 256; i += TPB) atomic_store_explicit(&bcnt[i], 0u, RLX);
      BAR;
      for (uint j = tid; j < Kcur; j += TPB) atomic_fetch_add_explicit(&bcnt[(bG[j] & maskB) >> BKSH], 1u, RLX);
      BAR;
      if (sg == 0) {
        uint acc = 0, mxc = 0;
        for (uint b0 = 0; b0 < 256; b0 += 32) {
          const uint c = atomic_load_explicit(&bcnt[b0 + lane], RLX);
          mxc = max(mxc, c);
          const uint ex = simd_prefix_exclusive_sum(c);
          boff[b0 + lane] = acc + ex;
          atomic_store_explicit(&bcur[b0 + lane], acc + ex, RLX);
          acc += simd_sum(c);
        }
        mxc = simd_max(mxc);
        if (lane == 0) sc[SCX] = mxc;
      }
      BAR;
      for (uint j = tid; j < Kcur; j += TPB) {
        const uint bk = bG[j] & maskB;
        const uint pos = atomic_fetch_add_explicit(&bcur[bk >> BKSH], 1u, RLX);
        bk32[pos] = (bk << 16) | j;
      }
      BAR;
      if (sc[SCX] <= 64) {
        for (uint b = sg; b < 256; b += NSG) {
          const uint cb = atomic_load_explicit(&bcnt[b], RLX);
          if (cb <= 1) continue;
          if (cb <= 32) sg_sort32<uint>(bk32 + boff[b], cb, lane, 0xFFFFFFFFu);
          else sg_sort64<uint>(bk32 + boff[b], cb, lane, 0xFFFFFFFFu);
        }
        BAR;
      } else BITONIC(uint, bk32, Kcur);
      for (uint base = 0; base < Kcur; base += TPB) {
        const uint i = base + tid;
        bool isnew = false;
        uint key = 0;
        if (i < Kcur) {
          key = bk32[i];
          mem[i] = (ushort)(key & 0xFFFFu);
          isnew = (i == 0) || ((key >> 16) != (bk32[i - 1] >> 16));
        }
        const uint pre = simd_prefix_exclusive_sum((uint)isnew);
        const uint tot = simd_sum((uint)isnew);
        if (lane == 0) sc[sg] = tot;
        BAR;
        uint off = nnb;
        for (uint w = 0; w < sg; w++) off += sc[w];
        uint all = nnb;
        for (uint w = 0; w < NSG; w++) all += sc[w];
        if (isnew) { if (!SPLIT) sbk[off + pre] = (ushort)(key >> 16); sst[off + pre] = (ushort)i; }
        nnb = all;
        BAR;
      }
      if (tid == 0) sst[nnb] = (ushort)Kcur;
      for (uint j = tid; j < Kcur; j += TPB) jslot[j] = NONE;
      BAR;
      for (uint s = tid; s < nnb; s += TPB) jslot[mem[sst[s]]] = (ushort)s;
    }
    threadgroup ulong* sk = buft;
    if (SPLIT) {
      float pm1 = QINF, pm2 = QINF, pm3 = QINF;
      for (uint i = tid; i < 256; i += TPB) {
        const uint v = i >> 6, c = i & 63;
        float best = QINF;
        if (c <= CMAX) {
          const float xv = v == 0 ? x0 : v == 1 ? x1 : v == 2 ? x2 : x3;
          for (uint f = 0; f < NF; f++) {
            const float a = float(SC * c + DELTA * f) - CEN;
            const float d = fma(-a, UNIT, xv);
            const float e = d * d;
            if (e < best) best = e;
          }
        }
        tab[i] = best;
        if (v == 1) pm1 = fmin(pm1, best); else if (v == 2) pm2 = fmin(pm2, best); else if (v == 3) pm3 = fmin(pm3, best);
      }
      pm1 = simd_min(pm1); pm2 = simd_min(pm2); pm3 = simd_min(pm3);
      if (lane == 0) { sc[3 * sg] = as_type<uint>(pm1); sc[3 * sg + 1] = as_type<uint>(pm2); sc[3 * sg + 2] = as_type<uint>(pm3); }
      BAR;
      float em1 = QINF, em2 = QINF, em3 = QINF;
      for (uint w = 0; w < NSG; w++) {
        em1 = fmin(em1, as_type<float>(sc[3 * w])); em2 = fmin(em2, as_type<float>(sc[3 * w + 1]));
        em3 = fmin(em3, as_type<float>(sc[3 * w + 2]));
      }
      for (uint i = tid; i < 256; i += TPB) {
        const uint A = i * SK0[ph];
        uint c0 = (A & 0xFu) + ((A >> 4) & 0xFu);
        if (!Q2) c0 += (i * SK1[ph]) & 0xFu;
        const float e0 = tab[c0];
        float lb = e0 + em1; lb = lb + em2; lb = lb + em3;
        sk[i] = ((ulong)(i >> KS) << 40) | ((ulong)as_type<uint>(lb) << 8) | (ulong)i;
      }
    } else {
      float p1 = QINF, p2 = QINF, p3 = QINF;
      for (uint i = tid; i < 256; i += TPB) {
        const uint r1 = i * SYK[ph];
        const uint q0 = (((r1 & 0x87u) * 0x11u) + r1) & 0xFFu;
        const float d0 = fma(-(float(q0) - CEN), UNIT, x0);
        elb[i] = d0 * d0;
        const float a = float(i) - CEN;
        p1 = fmin(p1, fabs(fma(-a, UNIT, x1)));
        p2 = fmin(p2, fabs(fma(-a, UNIT, x2)));
        p3 = fmin(p3, fabs(fma(-a, UNIT, x3)));
      }
      p1 = simd_min(p1); p2 = simd_min(p2); p3 = simd_min(p3);
      if (lane == 0) { sc[3 * sg] = as_type<uint>(p1); sc[3 * sg + 1] = as_type<uint>(p2); sc[3 * sg + 2] = as_type<uint>(p3); }
      BAR;
      float m1 = QINF, m2 = QINF, m3 = QINF;
      for (uint w = 0; w < NSG; w++) {
        m1 = fmin(m1, as_type<float>(sc[3 * w])); m2 = fmin(m2, as_type<float>(sc[3 * w + 1]));
        m3 = fmin(m3, as_type<float>(sc[3 * w + 2]));
      }
      if (tid == 0) { sc[SCX + 3] = as_type<uint>(m2); sc[SCX + 4] = as_type<uint>(m3); }
      for (uint i = tid; i < 256; i += TPB) {
        const float lb = fma(m3, m3, fma(m2, m2, fma(m1, m1, elb[i])));
        sk[i] = ((ulong)as_type<uint>(lb) << 8) | (ulong)i;
      }
    }
    BAR;
    BITONIC(ulong, sk, 256u);
    for (uint i = tid; i < 256; i += TPB) {
      const uint lowb = (uint)(sk[i] & 0xFFu);
      const uint cc = SPLIT ? (lowb & (R - 1u)) : lowb;
      ro[i] = (uchar)cc; elb[i] = as_type<float>((uint)(sk[i] >> 8));
      if (SPLIT) {
        symK[2 * i] = cc * SK0[ph]; symK[2 * i + 1] = cc * SK1[ph];
        const uint A = lowb * SK0[ph];
        uint c0 = (A & 0xFu) + ((A >> 4) & 0xFu);
        if (!Q2) c0 += (lowb * SK1[ph]) & 0xFu;
        e0s[i] = tab[c0];
      } else {
        symK[i] = cc * SYK[ph];
        const uint r1 = lowb * SYK[ph];
        const uint q0 = (((r1 & 0x87u) * 0x11u) + r1) & 0xFFu;
        const float d0 = fma(-(float(q0) - CEN), UNIT, x0);
        e0s[i] = d0 * d0;
      }
    }
    BAR;
    const float Mmin = virt ? 0.0f : bM[0];
    const float emin = (SPLIT && KS < 8) ? fmin(fmin(elb[0], elb[64]), fmin(elb[128], elb[192])) : elb[0];
    const float base_f = Mmin + emin;
    const uint u_base = as_type<uint>(fmax(base_f, 0.0f));
    const bool end_exact = cend && !SPLIT && t == NT - 1;
    const uint cdd = NT - 1 - t;
    const int cbits = (cend && !SPLIT && cdd >= 1) ? (int)LG - (int)(cdd * KS) : 0;
    const uint cmask = cbits > 0 ? ((1u << cbits) - 1u) : 0u;
    const uint cval = cbits > 0 ? ((en >> (cdd * KS)) & cmask) : 0u;
    const bool cons = cend && !SPLIT && (end_exact || cbits > 0);
    float T;
    if (cons ? nnb * ((end_exact || cbits >= (int)KS) ? 1u : (R >> cbits)) <= BUF : nnb * R <= BUF) {
      T = QINF;
    } else {
      T = base_f + fmax(spread * TMUL, fmax(1e-6f, base_f * 1e-6f));
      if (!(T > base_f)) T = as_type<float>(min(u_base + 1u, 0x7F800000u));
    }
    if (virt) {
      float Ts = 4.0f;
      for (uint zoom = 0; zoom < 4; zoom++) {
        for (uint i = tid; i < 256; i += TPB) atomic_store_explicit(&hist[i], 0u, RLX);
        BAR;
        for (uint i = tid; i < SB * R; i += TPB) {
          const uint b = (i / R) * (nnb / SB), idx = i % R;
          const uint c = ((idx & HMASK) << 8) | ro[idx >> HB];
          const uint r1 = ((b << KS) | c) * SYK[ph];
          const uint w = ((r1 & 0x87878787u) * 0x11u) + r1;
          const float d0 = fma(-(float(w & 0xFFu) - CEN), UNIT, x0);
          const float d1 = fma(-(float((w >> 8) & 0xFFu) - CEN), UNIT, x1);
          const float d2 = fma(-(float((w >> 16) & 0xFFu) - CEN), UNIT, x2);
          const float d3 = fma(-(float(w >> 24) - CEN), UNIT, x3);
          float e = d0 * d0;
          e = fma(d1, d1, e);
          e = fma(d2, d2, e);
          e = fma(d3, d3, e);
          if (e < Ts) {
            int bin = (int)(e / Ts * 256.0f);
            bin = bin < 0 ? 0 : bin > 255 ? 255 : bin;
            atomic_fetch_add_explicit(&hist[bin], 1u, RLX);
          }
        }
        BAR;
        uint acc = 0, jb = 256;
        for (uint i = 0; i < 256; i++) { acc += atomic_load_explicit(&hist[i], RLX); if (acc >= MS) { jb = i; break; } }
        BAR;
        if (jb == 256) break;
        if (jb > 0 || zoom == 3) { T = Ts * (float)(jb + 1) / 256.0f; break; }
        Ts = Ts / 256.0f;
      }
    }
    BAR;
    uint cnt = 0;
    bool done = false;
    for (uint ps = 0; ps < MAXPASS && !done; ps++) {
      npass_total++;
      const uint uT0 = as_type<uint>(T);
      const bool useh = (T < QINF) && (uT0 > u_base);
      const uint sh = useh ? hist_shift(uT0 - u_base) : 0u;
      if (tid == 0) {
        atomic_store_explicit(&cnt_a, 0u, RLX); atomic_store_explicit(&work_a, 0u, RLX);
        atomic_store_explicit(&tw_a, uT0, RLX); atomic_store_explicit(&trig_a, TRIG0, RLX);
        atomic_store_explicit(&lock_a, 0u, RLX);
      }
      for (uint i = tid; i < 256; i += TPB) atomic_store_explicit(&hist[i], 0u, RLX);
      BAR;
      if (virt && VPAIR) {
        float Tw = T;
        const float mm2 = as_type<float>(sc[SCX + 3]), mm3 = as_type<float>(sc[SCX + 4]);
        uint nr = 0;
        { uint lo = 0, hi = 256; while (lo < hi) { const uint mid = (lo + hi) >> 1; if (elb[mid] < T) lo = mid + 1; else hi = mid; } nr = lo; }
        constexpr uint PLO = 16 - KS, NG = (1u << PLO) / 32, NHI = 1u << (LB - PLO);
        const uint NW = (nr << HB) * NG;
        while (true) {
          uint s0 = 0, utw = 0;
          if (lane == 0) { s0 = atomic_fetch_add_explicit(&work_a, 1u, RLX); utw = atomic_load_explicit(&tw_a, RLX); }
          const uint wi = simd_broadcast(s0, 0);
          if (wi >= NW) break;
          Tw = as_type<float>(simd_broadcast(utw, 0));
          const uint idx = wi / NG, bl = (wi % NG) * 32 + lane;
          if (!(elb[idx >> HB] < Tw)) break;
          const uint p = (bl << KS) | ((idx & HMASK) << 8) | ro[idx >> HB];
          const uint r1 = p * SYK[ph];
          const uint w = ((r1 & 0x87878787u) * 0x11u) + r1;
          const float d1 = fma(-(float((w >> 8) & 0xFFu) - CEN), UNIT, x1);
          const float e01 = fma(d1, d1, e0s[idx >> HB]);
          const float lb01 = fma(mm3, mm3, fma(mm2, mm2, e01));
          bool pend = lb01 < Tw;
          while (simd_any(pend)) {
            const uint l = simd_min(pend ? lane : 32u);
            if (lane == l) pend = false;
            const uint ps = simd_shuffle(p, (ushort)l);
            const float es = simd_shuffle(e01, (ushort)l);
            const float lbs = simd_shuffle(lb01, (ushort)l);
            for (uint hc = 0; hc < NHI; hc += 32) {
              if (!(lbs < Tw)) break;
              const uint u = ((hc + lane) << 16) | ps;
              const uint r1b = u * SYK[ph];
              const uint wb = ((r1b & 0x87878787u) * 0x11u) + r1b;
              const float d2 = fma(-(float((wb >> 16) & 0xFFu) - CEN), UNIT, x2);
              const float d3 = fma(-(float(wb >> 24) - CEN), UNIT, x3);
              float best = fma(d2, d2, es);
              best = fma(d3, d3, best);
              const bool hit = best < Tw;
              COMMIT(hit, best, u);
            }
          }
        }
      } else if (virt) {
        float Tw = T;
        uint nr = 0;
        { uint lo = 0, hi = 256; while (lo < hi) { const uint mid = (lo + hi) >> 1; if (elb[mid] < T) lo = mid + 1; else hi = mid; } nr = lo; }
        const uint NBK = nnb / 32, NW = (nr << HB) * NBK;
        while (true) {
          uint s0 = 0, utw = 0;
          if (lane == 0) { s0 = atomic_fetch_add_explicit(&work_a, 1u, RLX); utw = atomic_load_explicit(&tw_a, RLX); }
          const uint wi = simd_broadcast(s0, 0);
          if (wi >= NW) break;
          Tw = as_type<float>(simd_broadcast(utw, 0));
          const uint idx = wi / NBK, b = (wi % NBK) * 32 + lane;
          if (!(elb[idx >> HB] < Tw)) break;
          const uint c = ((idx & HMASK) << 8) | ro[idx >> HB];
          const uint u = (b << KS) | c;
          const uint r1 = u * SYK[ph];
          const uint w = ((r1 & 0x87878787u) * 0x11u) + r1;
          const float d1 = fma(-(float((w >> 8) & 0xFFu) - CEN), UNIT, x1);
          const float d2 = fma(-(float((w >> 16) & 0xFFu) - CEN), UNIT, x2);
          const float d3 = fma(-(float(w >> 24) - CEN), UNIT, x3);
          float best = e0s[idx >> HB];
          best = fma(d1, d1, best);
          best = fma(d2, d2, best);
          best = fma(d3, d3, best);
          const bool hit = best < Tw;
          COMMIT(hit, best, u);
        }
      } else if (cons) {
        float Tw = T;
        const uint nv = (end_exact || cbits >= (int)KS) ? 1u : (R >> cbits);
        const uint NQ = nnb * nv;
        while (true) {
          uint s0 = 0, utw = 0;
          if (lane == 0) { s0 = atomic_fetch_add_explicit(&work_a, 1u, RLX); utw = atomic_load_explicit(&tw_a, RLX); }
          const uint wi = simd_broadcast(s0, 0);
          if (wi * 32 >= NQ) break;
          Tw = as_type<float>(simd_broadcast(utw, 0));
          const uint q = wi * 32 + lane;
          bool hit = false;
          float best = Tw;
          uint u = 0;
          if (q < NQ) {
            const uint sl = q / nv, k = q % nv;
            const uint bkt = SBK(sl);
            uint c;
            bool ok;
            if (end_exact) { c = en & (R - 1); ok = bkt == ((en & maskG) >> KS); }
            else if (cbits >= (int)KS) { c = cval & (R - 1); ok = (bkt & ((1u << (cbits - KS)) - 1u)) == (cval >> KS); }
            else { c = (k << cbits) | cval; ok = true; }
            u = (bkt << KS) | c;
            if (ok) {
              for (uint m = sst[sl]; m < sst[sl + 1]; m++) {
                const uint jm = mem[m];
                const uint s = (bG[jm] << KS) | c;
                const uint r1 = s * SYK[ph];
                const uint w = ((r1 & 0x87878787u) * 0x11u) + r1;
                const float d0 = fma(-(float(w & 0xFFu) - CEN), UNIT, x0);
                const float d1 = fma(-(float((w >> 8) & 0xFFu) - CEN), UNIT, x1);
                const float d2 = fma(-(float((w >> 16) & 0xFFu) - CEN), UNIT, x2);
                const float d3 = fma(-(float(w >> 24) - CEN), UNIT, x3);
                float e = d0 * d0;
                e = fma(d1, d1, e);
                e = fma(d2, d2, e);
                e = fma(d3, d3, e);
                const float cst = bM[jm] + e;
                if (cst < best) best = cst;
              }
              hit = best < Tw;
            }
          }
          COMMIT(hit, best, u);
        }
      } else {
        while (true) {
          uint j0 = 0, utw = 0;
          if (lane == 0) { j0 = atomic_fetch_add_explicit(&work_a, JC, RLX); utw = atomic_load_explicit(&tw_a, RLX); }
          j0 = simd_broadcast(j0, 0);
          float Tw = as_type<float>(simd_broadcast(utw, 0));
          if (j0 >= Kcur) break;
          if (!(bM[j0] + emin < Tw)) break;
          const uint j1 = min(j0 + JC, Kcur);
          for (uint j = j0; j < j1; j++) {
            const uint sl = jslot[j];
            if (sl == NONE) continue;
            const float mmin = bM[j];
            if (!(mmin + emin < Tw)) break;
            const uint m0 = sst[sl], m1 = sst[sl + 1];
            const uint g1 = bG[j];
            const uint bkt = g1 & maskB;
            const bool one = (m1 == m0 + 1);
            const uint gA = (g1 << KS) * (SPLIT ? SK0[ph] : SYK[ph]);
            const uint gB = SPLIT ? (Q2 ? 0u : (g1 << KS) * SK1[ph]) : (lane & HMASK) * (SYK[ph] << 8);
            const uint rofs = SPLIT ? ((bkt & LOWMASK) << KS) : 0u;
            for (uint base = 0; base < R; base += 32) {
              if (!(mmin + elb[SPLIT ? rofs + base : (base >> HB)] < Tw)) break;
              const uint idx = base + lane;
              const uint r = SPLIT ? rofs + idx : idx >> HB;
              const float lbv = elb[r];
              const bool alive = mmin + lbv < Tw;
              float best = Tw;
              if (alive && !SPLIT && (KS == 10 || KS == 12)) {
                // The bucket and symbol fix the low 32-KS bits through the SYAV map,
                // so every parent has the same first two errors.
                const uint tail = gB + symK[r];
                const uint a0 = gA + tail;
                const uint w0 = ((a0 & 0x87878787u) * 0x11u) + a0;
                const float d1 = fma(-(U2F((w0 >> 8) & 0xFFu) - CEN), UNIT, x1);
                const float e01 = fma(d1, d1, e0s[r]);
                const float d2 = fma(-(U2F((w0 >> 16) & 0xFFu) - CEN), UNIT, x2);
                const float d3 = fma(-(U2F(w0 >> 24) - CEN), UNIT, x3);
                best = min(Tw, mmin + fma(d3, d3, fma(d2, d2, e01)));
                if (!one) {
                  // jslot selected the first parent. Costs are nondecreasing within the bucket.
                  const float bound = max(lbv, e01);
                  for (uint m = m0 + 1; m < m1; m++) {
                    const uint jm = mem[m];
                    const float Mj = bM[jm];
                    if (!(Mj + bound < best)) break;
                    const uint a = (bG[jm] << KS) * SYK[ph] + tail;
                    const uint w = ((a & 0x87878787u) * 0x11u) + a;
                    const float y2 = fma(-(U2F((w >> 16) & 0xFFu) - CEN), UNIT, x2);
                    const float y3 = fma(-(U2F(w >> 24) - CEN), UNIT, x3);
                    best = min(best, Mj + fma(y3, y3, fma(y2, y2, e01)));
                  }
                }
              } else if (alive && one) {
                float e;
                if (SPLIT) {
                  const uint2 sk2 = ((threadgroup uint2*)symK)[r];
                  const uint A = gA + sk2.x;
                  uint cw = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
                  if (!Q2) cw += (gB + sk2.y) & 0x0F0F0F0Fu;
                  e = e0s[r] + tab[64 + ((cw >> 8) & 0xFFu)];
                  e = e + tab[128 + ((cw >> 16) & 0xFFu)];
                  e = e + tab[192 + (cw >> 24)];
                } else {
                  const uint r1 = gA + gB + symK[r];
                  const uint w = ((r1 & 0x87878787u) * 0x11u) + r1;
                  const float d1 = fma(-(U2F((w >> 8) & 0xFFu) - CEN), UNIT, x1);
                  const float d2 = fma(-(U2F((w >> 16) & 0xFFu) - CEN), UNIT, x2);
                  const float d3 = fma(-(U2F(w >> 24) - CEN), UNIT, x3);
                  e = e0s[r];
                  e = fma(d1, d1, e);
                  e = fma(d2, d2, e);
                  e = fma(d3, d3, e);
                }
                best = mmin + e;
              } else if (alive) {
                const float e0 = e0s[r];
                const uint c = SPLIT ? (uint)ro[r] : (((idx & HMASK) << 8) | ro[r]);
                for (uint m = m0; m < m1; m++) {
                  const uint jm = mem[m];
                  const float Mj = bM[jm];
                  if (!(Mj + lbv < best)) break;
                  const uint s = (bG[jm] << KS) | c;
                  float e;
                  if (SPLIT) {
                    const uint A = s * SK0[ph];
                    uint cw = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
                    if (!Q2) cw += (s * SK1[ph]) & 0x0F0F0F0Fu;
                    e = e0 + tab[64 + ((cw >> 8) & 0xFFu)];
                    e = e + tab[128 + ((cw >> 16) & 0xFFu)];
                    e = e + tab[192 + (cw >> 24)];
                  } else {
                    const uint r1 = s * SYK[ph];
                    const uint w = ((r1 & 0x87878787u) * 0x11u) + r1;
                    const float d1 = fma(-(float((w >> 8) & 0xFFu) - CEN), UNIT, x1);
                    const float d2 = fma(-(float((w >> 16) & 0xFFu) - CEN), UNIT, x2);
                    const float d3 = fma(-(float(w >> 24) - CEN), UNIT, x3);
                    e = e0;
                    e = fma(d1, d1, e);
                    e = fma(d2, d2, e);
                    e = fma(d3, d3, e);
                  }
                  const float cst = Mj + e;
                  if (cst < best) best = cst;
                }
              }
              const bool hit = alive && best < Tw;
              COMMIT(hit, best, (bkt << KS) | (SPLIT ? (uint)ro[r] : (((idx & HMASK) << 8) | ro[r])));
            }
          }
        }
      }
      BARD;
      cnt = atomic_load_explicit(&cnt_a, RLX);
      const uint uTf = atomic_load_explicit(&tw_a, RLX);
      if (cnt <= BUF && (cnt >= K || T == QINF)) {
        done = true;
      } else if (cnt < K) {
        if (ps >= 6) T = QINF;
        else {
          const float span = fmax(T - base_f, fmax(1e-3f, base_f * 1e-5f));
          float Tn = base_f + span * 4.0f;
          if (!(Tn > T)) Tn = as_type<float>(min(uT0 + 1u, 0x7F800000u));
          T = Tn;
        }
      } else if (cnt <= BUF + SPILL) {
        uint lo = u_base, hi = uTf;
        bool ok = false;
        for (uint it = 0; it < 6 && !ok && lo + 1u < hi; it++) {
          const uint shr = hist_shift(hi - lo);
          for (uint i = tid; i < 256; i += TPB) atomic_store_explicit(&hist[i], 0u, RLX);
          if (tid == 0) atomic_store_explicit(&aux_a, 0u, RLX);
          BAR;
          uint nl = 0;
          for (uint i = tid; i < cnt; i += TPB) {
            const uint uc = (uint)((i < BUF ? buf[i] : spl_t[i - BUF]) >> 32);
            if (uc < hi) { if (uc < lo) nl++; else atomic_fetch_add_explicit(&hist[(uc - lo) >> shr], 1u, RLX); }
          }
          nl = simd_sum(nl);
          if (lane == 0 && nl) atomic_fetch_add_explicit(&aux_a, nl, RLX);
          BAR;
          if (sg == 0) {
            uint eb, cle;
            HSCAN(hist, atomic_load_explicit(&aux_a, RLX), K, eb, cle);
            if (lane == 0) { sc[SCX + 1] = eb; sc[SCX + 2] = cle; }
          }
          BAR;
          const uint eb = sc[SCX + 1], cle = sc[SCX + 2];
          const uint nlo = lo + (eb << shr);
          uint nhi = lo + ((eb + 1) << shr);
          if (nhi > hi) nhi = hi;
          if (nhi <= nlo) nhi = nlo + 1u;
          lo = nlo; hi = nhi;
          ok = cle <= BUF;
        }
        if (ok) {
          ulong kr[NKR];
          uint km = 0;
          for (uint q = 0; q < NKR; q++) {
            const uint i = q * TPB + tid;
            kr[q] = 0;
            if (i < BUF) { kr[q] = buf[i]; if ((uint)(kr[q] >> 32) < hi) km |= 1u << q; }
          }
          if (tid == 0) atomic_store_explicit(&cnt_a, 0u, RLX);
          BARD;
          for (uint q = 0; q < NKR; q++) {
            const bool keep = (km >> q) & 1u;
            const uint pre = simd_prefix_exclusive_sum((uint)keep);
            const uint tot = simd_sum((uint)keep);
            uint b0 = 0;
            if (lane == 0 && tot) b0 = atomic_fetch_add_explicit(&cnt_a, tot, RLX);
            b0 = simd_broadcast(b0, 0);
            if (keep) buf[b0 + pre] = kr[q];
          }
          for (uint i0 = BUF; i0 < cnt; i0 += TPB) {
            const uint i = i0 + tid;
            ulong v = 0;
            bool keep = false;
            if (i < cnt) { v = spl_t[i - BUF]; keep = (uint)(v >> 32) < hi; }
            const uint pre = simd_prefix_exclusive_sum((uint)keep);
            const uint tot = simd_sum((uint)keep);
            uint b0 = 0;
            if (lane == 0 && tot) b0 = atomic_fetch_add_explicit(&cnt_a, tot, RLX);
            b0 = simd_broadcast(b0, 0);
            if (keep) buf[b0 + pre] = v;
          }
          BARD;
          cnt = atomic_load_explicit(&cnt_a, RLX);
          done = true;
        } else if (lo + 1u >= hi) {
          status_v = -2; done = true; cnt = BUF;
        } else {
          T = as_type<float>(hi);
        }
      } else {
        if (sg == 0) {
          uint eb = 255, cle = 0;
          if (useh) { HSCAN(hist, 0u, K + (BUF - K) / 2, eb, cle); }
          if (lane == 0) sc[SCX + 1] = eb;
        }
        BAR;
        const uint eb = sc[SCX + 1];
        uint un = useh && eb < 255 ? u_base + ((eb + 1) << sh) : 0x7F800000u;
        if (un > uTf) un = uTf;
        if (useh && un < uT0 && un > u_base) T = as_type<float>(un);
        else { status_v = -2; done = true; cnt = BUF; }
      }
      BAR;
    }
    if (cnt > BUF) cnt = BUF;
    uint cle = cnt;
    if (cnt > 64) {
      ulong kr[NKR];
      uint lmin = 0xFFFFFFFFu, lmax = 0;
      for (uint q = 0; q < NKR; q++) {
        const uint i = q * TPB + tid;
        kr[q] = 0;
        if (i < cnt) { kr[q] = buf[i]; const uint uc = (uint)(kr[q] >> 32); lmin = min(lmin, uc); lmax = max(lmax, uc); }
      }
      lmin = simd_min(lmin); lmax = simd_max(lmax);
      for (uint i = tid; i < 256; i += TPB) atomic_store_explicit(&bcnt[i], 0u, RLX);
      if (tid == 0) { atomic_store_explicit(&aux_a, 0xFFFFFFFFu, RLX); atomic_store_explicit(&aux_b, 0u, RLX); }
      BAR;
      if (lane == 0) { atomic_fetch_min_explicit(&aux_a, lmin, RLX); atomic_fetch_max_explicit(&aux_b, lmax, RLX); }
      BAR;
      const uint umin = atomic_load_explicit(&aux_a, RLX), umax = atomic_load_explicit(&aux_b, RLX);
      if (umax > umin) {
        const uint shr = hist_shift(umax - umin + 1u);
        for (uint q = 0; q < NKR; q++) {
          if (q * TPB + tid < cnt) atomic_fetch_add_explicit(&bcnt[((uint)(kr[q] >> 32) - umin) >> shr], 1u, RLX);
        }
        BAR;
        if (sg == 0) {
          const uint want = min(cnt, K);
          uint acc = 0, eb = 255, mxc = 0;
          bool found = false;
          for (uint b0 = 0; b0 < 256; b0 += 32) {
            const uint c = atomic_load_explicit(&bcnt[b0 + lane], RLX);
            const uint inc = simd_prefix_inclusive_sum(c);
            boff[b0 + lane] = acc + inc - c;
            atomic_store_explicit(&bcur[b0 + lane], acc + inc - c, RLX);
            if (!found) {
              const bool rc = acc + inc >= want;
              if (simd_any(rc)) {
                const uint l = simd_min(rc ? lane : 32u);
                eb = b0 + l; found = true;
                mxc = max(mxc, lane <= l ? c : 0u);
              } else mxc = max(mxc, c);
            }
            acc += simd_broadcast(inc, 31);
          }
          mxc = simd_max(mxc);
          if (lane == 0) { sc[SCX + 1] = eb; sc[SCX + 2] = mxc; }
        }
        BAR;
        const uint eb = sc[SCX + 1], mxc = sc[SCX + 2];
        cle = boff[eb] + atomic_load_explicit(&bcnt[eb], RLX);
        BARD;
        for (uint q = 0; q < NKR; q++) {
          if (q * TPB + tid < cnt) {
            const uint b = ((uint)(kr[q] >> 32) - umin) >> shr;
            if (b <= eb) buf[atomic_fetch_add_explicit(&bcur[b], 1u, RLX)] = kr[q];
          }
        }
        BARD;
        if (mxc <= 64) {
          for (uint b = sg; b <= eb; b += NSG) {
            const uint cb = atomic_load_explicit(&bcnt[b], RLX);
            if (cb <= 1) continue;
            if (cb <= 32) sg_sort32<ulong>(buf + boff[b], cb, lane, 0xFFFFFFFFFFFFFFFFul);
            else sg_sort64<ulong>(buf + boff[b], cb, lane, 0xFFFFFFFFFFFFFFFFul);
          }
          BAR;
        } else BITONIC(ulong, buf, cle);
      } else BITONIC(ulong, buf, cnt);
    } else BITONIC(ulong, buf, cnt);
    const uint Kn = cnt < K ? cnt : K;
    uint nu[(K + TPB - 1) / TPB];
    float nm[(K + TPB - 1) / TPB];
    for (uint q = 0; q < (K + TPB - 1) / TPB; q++) {
      const uint k = tid + q * TPB;
      if (k < Kn) {
        const ulong kv = buf[k];
        const uint u = (uint)(kv & 0xFFFFFFFFu);
        const uint bkt = u >> KS, c = u & (R - 1);
        uint par = 0;
        if (virt) {
          par = bkt;
        } else {
          uint lo = 0, hi = nnb - 1;
          while (lo < hi) { const uint mid = (lo + hi) >> 1; if (SBK(mid) < bkt) lo = mid + 1; else hi = mid; }
          const uint m0 = sst[lo], m1 = sst[lo + 1];
          if (m1 == m0 + 1) {
            par = mem[m0];
          } else {
            float best = QINF;
            for (uint m = m0; m < m1; m++) {
              const uint j = mem[m];
              const uint s = (bG[j] << KS) | c;
              float e;
              if (SPLIT) {
                const uint A = s * SK0[ph];
                uint cw = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
                if (!Q2) cw += (s * SK1[ph]) & 0x0F0F0F0Fu;
                e = tab[cw & 0xFFu] + tab[64 + ((cw >> 8) & 0xFFu)];
                e = e + tab[128 + ((cw >> 16) & 0xFFu)];
                e = e + tab[192 + (cw >> 24)];
              } else {
                const uint r1 = s * SYK[ph];
                const uint w = ((r1 & 0x87878787u) * 0x11u) + r1;
                const float d0 = fma(-(float(w & 0xFFu) - CEN), UNIT, x0);
                const float d1 = fma(-(float((w >> 8) & 0xFFu) - CEN), UNIT, x1);
                const float d2 = fma(-(float((w >> 16) & 0xFFu) - CEN), UNIT, x2);
                const float d3 = fma(-(float(w >> 24) - CEN), UNIT, x3);
                e = d0 * d0;
                e = fma(d1, d1, e);
                e = fma(d2, d2, e);
                e = fma(d3, d3, e);
              }
              const float cst = bM[j] + e;
              if (cst < best) { best = cst; par = j; }
            }
          }
        }
        bpt[t * K + k] = (par << KS) | c;
        nu[q] = u;
        nm[q] = as_type<float>((uint)(kv >> 32));
      }
    }
    BARD;
    for (uint q = 0; q < (K + TPB - 1) / TPB; q++) {
      const uint k = tid + q * TPB;
      if (k < Kn) { bG[k] = nu[q] & maskG; bM[k] = nm[q]; }
    }
    Kcur = Kn;
    if (Kn > 0) spread = fmax(as_type<float>((uint)(buf[Kn - 1] >> 32)) - as_type<float>((uint)(buf[0] >> 32)), 1e-6f);
    if (Kn == 0) status_v = -1;
    BAR;
    if (status_v != 0) break;
  }
  if (status_v != 0) break;
  uint jfin = 0, csym = 0;
  if (fused) {
    threadgroup float* t4 = (threadgroup float*)buft;
    threadgroup uint* tq = (threadgroup uint*)elb;
    for (uint i = tid; i < 1024; i += TPB) {
      const uint rr = i >> 8, v = (i >> 6) & 3, c = i & 63;
      float best = QINF;
      if (c <= CMAX) {
        const float xv = xs[4 * (NT - 4 + rr) + v];
        for (uint f = 0; f < NF; f++) {
          const float d = fma(-(float(SC * c + DELTA * f) - CEN), UNIT, xv);
          const float e = d * d;
          if (e < best) best = e;
        }
      }
      t4[i] = best;
    }
    BAR;
    const uint gend = en & maskG;
    const uint f0 = (gend >> (2 * KS)) & (R - 1), f1 = (gend >> KS) & (R - 1), f2 = gend & (R - 1);
    float bc = QINF;
    uint bpair = 0xFFFFFFFFu;
    for (uint i = tid; i < Kcur * R; i += TPB) {
      const uint j = i >> KS, sy = i & (R - 1);
      const uint s0 = (bG[j] << KS) | sy, s1 = ((s0 << KS) | f0) & maskL, s2 = ((s1 << KS) | f1) & maskL;
      const uint s3 = ((s2 << KS) | f2) & maskL;
      const uint ss[4] = {s0, s1, s2, s3};
      float tot = bM[j];
      for (uint rr = 0; rr < 4; rr++) {
        const uint p4 = (NT - 4 + rr) & 3;
        const uint A = ss[rr] * SK0[p4];
        uint cw = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
        if (!Q2) cw += (ss[rr] * SK1[p4]) & 0x0F0F0F0Fu;
        threadgroup float* tb = t4 + 256 * rr;
        float e = tb[cw & 0xFFu] + tb[64 + ((cw >> 8) & 0xFFu)];
        e = e + tb[128 + ((cw >> 16) & 0xFFu)];
        e = e + tb[192 + (cw >> 24)];
        tot = tot + e;
      }
      const uint pair = (j << 8) | sy;
      if (tot < bc || (tot == bc && pair < bpair)) { bc = tot; bpair = pair; }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
      const float oc = simd_shuffle_xor(bc, off);
      const uint op = simd_shuffle_xor(bpair, off);
      if (oc < bc || (oc == bc && op < bpair)) { bc = oc; bpair = op; }
    }
    BAR;
    if (lane == 0) { sc[sg] = as_type<uint>(bc); tq[sg] = bpair; }
    BAR;
    if (tid == 0) {
      float b2 = QINF; uint p2 = 0xFFFFFFFFu;
      for (uint w = 0; w < NSG; w++) {
        const float oc = as_type<float>(sc[w]); const uint op = tq[w];
        if (oc < b2 || (oc == b2 && op < p2)) { b2 = oc; p2 = op; }
      }
      sc[NSG] = p2;
      if (!(b2 < QINF)) status_v = -1;
    }
    BAR;
    const uint p2 = sc[NSG];
    jfin = p2 >> 8; csym = p2 & 0xFFu;
    if (tid == 0) {
      bpt[(NT - 4) * K + 0] = (jfin << KS) | csym;
      bpt[(NT - 3) * K + 0] = (0u << KS) | f0;
      bpt[(NT - 2) * K + 0] = (0u << KS) | f1;
      bpt[(NT - 1) * K + 0] = (0u << KS) | f2;
    }
  }
  BARD;
  threadgroup uint* syms = (threadgroup uint*)buft;
  if (tid == 0 && status_v == 0) {
    uint j = 0;
    for (int tt = NT - 1; tt >= 0; tt--) {
      const uint e = bpt[tt * K + j];
      syms[tt] = e & (R - 1);
      j = e >> KS;
    }
    uint g = free0 ? j : ((pass == 1) ? 0u : (o_group & maskG));
    for (uint tt = 0; tt < NT; tt++) {
      const uint st = ((g << KS) | syms[tt]) & maskL;
      syms[64 + tt] = st;
      g = st & maskG;
    }
    sc[NSG + 1] = (syms[64 + NT / 2 - 1]) & maskG;
  }
  BAR;
  if (pass == 1) {
    o_group = sc[NSG + 1];
  } else if (status_v == 0) {
    for (uint tt = tid; tt < NT; tt += TPB) {
      const uint st = syms[64 + tt];
      states[(size_t)tile * NT + tt] = st;
      uint fp = 0;
      if (SPLIT) {
        const uint p4 = tt & 3;
        const uint A = st * SK0[p4];
        uint cw = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
        if (!Q2) cw += (st * SK1[p4]) & 0x0F0F0F0Fu;
        for (uint v = 0; v < 4; v++) {
          const uint cv = (cw >> (8 * v)) & 0xFFu;
          const float xv = xs[4 * tt + v];
          float best = QINF; uint bf = 0;
          for (uint f = 0; f < NF; f++) {
            const float d = fma(-(float(SC * cv + DELTA * f) - CEN), UNIT, xv);
            const float e = d * d;
            if (e < best) { best = e; bf = f; }
          }
          fp |= bf << (4 * v);
        }
      }
      fine[(size_t)tile * NT + tt] = fp;
    }
  }
  BAR;
}
if (tid == 0) { status[tile] = status_v; npass[tile] = npass_total; }
"""

_DECODE = r"""
const uint i = thread_position_in_grid.x;
if (i >= n_steps[0]) return;
const uint ph = i & 3u;
const uint s = states[i];
uint w;
if (SPLIT) {
  const uint A = s * SK0[ph];
  uint cw = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
  if (!Q2) cw += (s * SK1[ph]) & 0x0F0F0F0Fu;
  const uint f = fine[i];
  const uint fw = (f & 0xFu) | ((f & 0xF0u) << 4) | ((f & 0xF00u) << 8) | ((f & 0xF000u) << 12);
  w = SC * cw + DELTA * fw;
} else {
  const uint r1 = s * SYK[ph];
  w = ((r1 & 0x87878787u) * 0x11u) + r1;
}
for (uint v = 0; v < 4; v++) out[4 * i + v] = (float((w >> (8 * v)) & 0xFFu) - CEN) * UNIT;
"""


def _constants(code: str) -> dict:
    spec = codes.SPEC[code]
    split = spec["kind"] == "step"
    q2 = split and spec["NN"] == 2
    return {
        "SPLIT": int(split),
        "L": spec.get("L", 32),
        "KS": spec["KS"],
        "K": KEEP[code],
        "Q2": int(q2),
        "NF": 1 << spec["F"] if split else 1,
        "SC": spec["SC"] if split else 1,
        "DELTA": spec["DELTA"] if split else 0,
        "CMAX": (30 if q2 else 45) if split else 0,
        "CEN": codes.centre_literal(code),
        "UNIT": f"{UNIT[code]!r}f",
    }


@functools.cache
def _launch(code: str) -> dict:
    found = re.search(r"g(\d+)", mx.device_info().get("architecture", ""))
    gen = int(found[1]) if found else 15
    return _LAUNCH[17 if gen >= 17 else 15 if gen >= 15 else 14][code]


@functools.cache
def _search_kernel(code: str):
    launch = _launch(code)
    values = {
        **_constants(code),
        "BUF": launch["buf"],
        "TPB": launch["threads"],
        "DEVB": 0,
        "NOFREE": 0,
        "SPILL": _SPILL[code],
        "TMUL": "2.0f",
        "JC": launch["jc"],
        "BAL": launch["bal"],
        "TRIGS": launch["trigs"],
    }
    source = _SOURCE
    for key, value in values.items():
        source = source.replace(f"@{key}@", str(value))
    return mx.fast.metal_kernel(
        name=f"omlx_trellis_search_{code}_{launch['threads']}",
        input_names=["X"],
        output_names=["states", "fine", "status", "npass", "bp", "scr", "spl"],
        source=source,
        header=_HEADER,
        ensure_row_contiguous=True,
    )


def chunk_tiles(code: str) -> int:
    """Tiles one search launch takes at most."""
    return min(_MAX_TILES, _BP_WORDS // (64 * KEEP[code]))


def search(targets: mx.array, code: str) -> tuple[mx.array, mx.array, mx.array]:
    """``targets [B, 64, 4]`` fp32 tiles in code units -> ``(states, fine, status)``.

    ``states`` and ``fine`` are ``[B, 64]`` uint32 (``fine`` holds the fine
    values of split codes, 4 bits per lane), ``status`` ``[B]`` int32, 0 for a
    finished tile. B must not exceed ``chunk_tiles(code)``.
    """
    launch = _launch(code)
    threads, b = launch["threads"], targets.shape[0]
    out = _search_kernel(code)(
        inputs=[targets.astype(mx.float32)],
        grid=(b * threads, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[
            (b, 64),
            (b, 64),
            (b,),
            (b,),
            (b * 64 * KEEP[code],),
            (1,),
            (b * (_SPILL[code] + launch["buf"]) * 2,),
        ],
        output_dtypes=[mx.uint32, mx.uint32, mx.int32] + [mx.uint32] * 4,
    )
    return out[0], out[1], out[2]


@functools.cache
def _decode_kernel(code: str):
    c = _constants(code)
    consts = "".join(
        f"constexpr uint {k} = {c[k]};\n" for k in ("SPLIT", "Q2", "SC", "DELTA")
    )
    consts += f"constexpr float CEN = {c['CEN']}, UNIT = {c['UNIT']};\n"
    return mx.fast.metal_kernel(
        name=f"omlx_trellis_values_{code}",
        input_names=["states", "fine", "n_steps"],
        output_names=["out"],
        source=consts + _DECODE,
        header=_HEADER,
    )


def values(states: mx.array, fine: mx.array, code: str) -> mx.array:
    """The decoded weights ``[B, 64, 4]`` of ``search`` states, in code units."""
    n = states.size
    out = _decode_kernel(code)(
        inputs=[states.reshape(-1), fine.reshape(-1), mx.array([n], mx.uint32)],
        grid=(n, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(n * 4,)],
        output_dtypes=[mx.float32],
    )
    return out[0].reshape(-1, 64, 4)


def _fine_words(fine: np.ndarray, bits: int) -> np.ndarray:
    f = fine.astype(np.uint32)
    lanes = (f & 0xF) | ((f & 0xF0) << 4) | ((f & 0xF00) << 8) | ((f & 0xF000) << 12)
    b = lanes.shape[0]
    if bits == 2:
        g = lanes.reshape(b, -1, 4)
        return g[..., 0] | (g[..., 1] << 2) | (g[..., 2] << 4) | (g[..., 3] << 6)
    if bits == 4:
        g = lanes.reshape(b, -1, 2)
        return g[..., 0] | (g[..., 1] << 4)
    g = [lanes.reshape(b, -1, 8)[..., i] for i in range(8)]
    m1, m3 = np.uint32(0x01010101), np.uint32(0x03030303)
    b0 = g[0] | (g[1] << 3) | ((g[6] & m3) << 6)
    b1 = g[2] | (g[3] << 3) | (((g[6] >> 2) & m1) << 6) | ((g[7] & m1) << 7)
    b2 = g[4] | (g[5] << 3) | (((g[7] >> 1) & m3) << 6)
    return np.stack([b0, b1, b2], -1).reshape(b, -1)


def tile_words(states: np.ndarray, fine: np.ndarray, code: str) -> np.ndarray:
    """``[B, 64]`` search states (and fine values) -> the ``[B, W]`` words of each tile.

    The low ``KS`` bits of the 64 states form one bit stream, most significant
    bit first; split codes append their fine values.
    """
    spec = codes.SPEC[code]
    ks = spec["KS"]
    sym = np.asarray(states, np.uint64) & np.uint64((1 << ks) - 1)
    words = np.zeros((sym.shape[0], 2 * ks), np.uint64)
    for t in range(64):
        i, r = (t * ks) >> 5, (t * ks) & 31
        if r + ks <= 32:
            words[:, i] |= sym[:, t] << np.uint64(32 - r - ks)
        else:
            words[:, i] |= sym[:, t] >> np.uint64(r + ks - 32)
            words[:, i + 1] |= (sym[:, t] << np.uint64(64 - r - ks)) & np.uint64(
                0xFFFFFFFF
            )
    words = words.astype(np.uint32)
    if spec["kind"] == "step":
        words = np.concatenate([words, _fine_words(fine, spec["F"])], 1)
    return words
