# SPDX-License-Identifier: Apache-2.0
# Portions Copyright 2026 Morrowmake (https://github.com/Morrowmake/fitq), adapted for oMLX.
# Licensed under the Apache License, Version 2.0. Search rules and code tables from FITQ fitq/convert/enc/pm_viterbi.cu, pmsplit.cu and fitq/format/specs; the kernel is a CUDA port of the Metal kernel in omlx/custom_kernels/trellis/encode.py.
"""oQh trellis search on one GPU: the worker of an oQh search session.

``search`` gives each 16 x 16 tile the code states, fine nibbles and status
that the Metal encoder of oMLX gives it, bit for bit. The daemon starts one
worker per GPU with its end of a socket pair as stdin and sends it ``wire``
frames: ``{"code"}`` with ``tiles``, answered by ``states``, ``fine`` and
``status``, or by an error.
"""

from __future__ import annotations

import functools
import socket
import sys

import mlx.core as mx
import numpy as np

from . import tensors, wire
from .trellis import CENTRE, SPEC

_UNIT = {
    "t2": 0.01878814958035946,
    "t2p5": 0.020539404824376106,
    "t3": 0.02089974470436573,
    "t3p5": 0.14546477794647217,
    "t4": 0.12019883841276169,
    "t5": 0.033017490059137344,
    "t6": 0.036778420209884644,
}
_KEEP = {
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
    "t2": dict(threads=512, buf=1280, jc=2, trigs=128, minb=3),
    "t2p5": dict(threads=256, buf=1024, jc=2, trigs=32, minb=4),
    "t3": dict(threads=128, buf=512, jc=1, trigs=32, minb=8),
    "t3p5": dict(threads=512, buf=1280, jc=2, trigs=128, minb=2),
    "t4": dict(threads=512, buf=1280, jc=2, trigs=128, minb=2),
    "t5": dict(threads=512, buf=1280, jc=2, trigs=128, minb=2),
    "t6": dict(threads=512, buf=1280, jc=2, trigs=128, minb=2),
}
_BP_WORDS = 1 << 29

_HEADER = r"""
typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short u16;
typedef unsigned char u8;
#define QINF __int_as_float(0x7f800000)
#define FULLM 0xFFFFFFFFu
#define LDV(p) (*(volatile u32*)(p))
__constant__ u32 SYK[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
__constant__ u32 SK0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
__constant__ u32 SK1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
__device__ __forceinline__ u32 hist_shift(u32 span) {
  if (span <= 256u) return 0u;
  const u32 bits = 32u - (u32)__clz((int)(span - 1u));
  return bits > 8u ? bits - 8u : 0u;
}
__device__ __forceinline__ u32 wincl(u32 v, u32 lane) {
#pragma unroll
  for (u32 o = 1; o < 32; o <<= 1) { const u32 y = __shfl_up_sync(FULLM, v, o); if (lane >= o) v += y; }
  return v;
}
__device__ __forceinline__ float wminf(float v) {
#pragma unroll
  for (u32 o = 16; o > 0; o >>= 1) v = fminf(v, __shfl_xor_sync(FULLM, v, o));
  return v;
}
template <typename T> __device__ __forceinline__ T sg_step(T v, u32 lane, u32 j, bool asc) {
  const T o = __shfl_xor_sync(FULLM, v, j);
  const bool tmin = ((lane & j) == 0) == asc;
  return tmin ? (o < v ? o : v) : (o < v ? v : o);
}
template <typename T> __device__ __forceinline__ void sg_sort32(T* p, u32 n, u32 lane, T maxv) {
  T v = lane < n ? p[lane] : maxv;
  const u32 top = n <= 4 ? 4 : n <= 8 ? 8 : n <= 16 ? 16 : 32;
  for (u32 k2 = 2; k2 <= top; k2 <<= 1) {
    const bool asc = (k2 == top) || ((lane & k2) == 0);
    for (u32 j2 = k2 >> 1; j2 > 0; j2 >>= 1) v = sg_step(v, lane, j2, asc);
  }
  if (lane < n) p[lane] = v;
}
template <typename T> __device__ __forceinline__ void sg_sort64(T* p, u32 n, u32 lane, T maxv) {
  T ka = p[lane];
  T kb = lane + 32 < n ? p[lane + 32] : maxv;
  for (u32 k2 = 2; k2 <= 16; k2 <<= 1) {
    const bool asc = (lane & k2) == 0;
    for (u32 j2 = k2 >> 1; j2 > 0; j2 >>= 1) { ka = sg_step(ka, lane, j2, asc); kb = sg_step(kb, lane, j2, asc); }
  }
  for (u32 j2 = 16; j2 > 0; j2 >>= 1) { ka = sg_step(ka, lane, j2, true); kb = sg_step(kb, lane, j2, false); }
  const T lo = kb < ka ? kb : ka, hi = kb < ka ? ka : kb;
  ka = lo; kb = hi;
  for (u32 j2 = 16; j2 > 0; j2 >>= 1) { ka = sg_step(ka, lane, j2, true); kb = sg_step(kb, lane, j2, true); }
  p[lane] = ka;
  if (lane + 32 < n) p[lane + 32] = kb;
}
"""

# CUDA: NVRTC fuses a * b + c into one fma by default (--fmad=true), so every product, sum and fma the Metal kernel rounds once is written __fmul_rn, __fadd_rn or __fmaf_rn.
_SOURCE = r"""
constexpr u32 SPLIT = @SPLIT@, L = @L@, KS = @KS@, K = @K@, BUF = @BUF@, TPB = @TPB@, NT = 64, NOFREE = 0;
constexpr u32 Q2 = @Q2@, NF = @NF@, SC = @SC@, DELTA = @DELTA@, CMAX = @CMAX@;
constexpr u32 LG = L - KS, LB = LG - KS, R = 1u << KS;
constexpr u32 maskG = (1u << LG) - 1u, maskB = (1u << LB) - 1u, maskL = (L == 32) ? 0xFFFFFFFFu : ((1u << (L & 31)) - 1u);
constexpr u32 HB = (KS > 8) ? KS - 8 : 0, HMASK = (1u << HB) - 1u;
constexpr u32 LOWB = (KS < 8) ? 8 - KS : 0, LOWMASK = (1u << LOWB) - 1u;
constexpr float CEN = @CEN@, UNIT = @UNIT@;
constexpr u32 NSG = TPB / 32;
constexpr u32 MAXPASS = 24, SPILL = @SPILL@;
constexpr float TMUL = 2.0f;
constexpr u32 SB = SPLIT ? 1u : 65536u / R;
constexpr u32 MS = SPLIT ? 1u : (u32)(((u64)(K + BUF) / 2 * SB * R + (1ull << LG) - 1) >> LG);
constexpr u32 BKSH = (LB > 8) ? LB - 8 : 0;
constexpr u32 NKR = (BUF + TPB - 1) / TPB;
constexpr u32 NQK = (K + TPB - 1) / TPB;
constexpr u32 VPAIR = (!SPLIT && KS <= 10) ? 1u : 0u;
constexpr u32 JC = @JC@, TRIG0 = K + K / 8, TRIGS = @TRIGS@;
constexpr u16 NONE = 0xFFFF;
constexpr u32 SCX = 3 * NSG;
#define U2F(q) (__uint_as_float(0x4B000000u | (q)) - 8388608.0f)
#define SBK(x) (SPLIT ? (u32)(bG[mem[sst[x]]] & maskB) : (u32)sbk[x])

extern __shared__ __align__(16) unsigned char smem[];
u64* const buf = (u64*)(smem + @O_BUF@);
float* const xs = (float*)(smem + @O_XS@);
u32* const bG = (u32*)(smem + @O_BG@);
float* const bM = (float*)(smem + @O_BM@);
u32* const symK = (u32*)(smem + @O_SYMK@);
float* const elb = (float*)(smem + @O_ELB@);
float* const e0s = (float*)(smem + @O_E0S@);
u32* const hist = (u32*)(smem + @O_HIST@);
float* const tab = (float*)(smem + @O_TAB@);
u32* const sc = (u32*)(smem + @O_SC@);
u32* const at = (u32*)(smem + @O_AT@);
u16* const mem = (u16*)(smem + @O_MEM@);
u16* const sbk = (u16*)(smem + @O_SBK@);
u16* const sst = (u16*)(smem + @O_SST@);
u16* const jslot = (u16*)(smem + @O_JSLOT@);
u8* const ro = (u8*)(smem + @O_RO@);
u32* const bcnt = (u32*)elb;
u32* const boff = (u32*)e0s;
u32* const bcur = symK;
u32* const bk32 = (u32*)buf;

const u32 tile = blockIdx.x;
const u32 tid = threadIdx.x;
const u32 lane = tid & 31u;
const u32 sg = tid >> 5;
const u32 lmask = (1u << lane) - 1u;
u32* const bpt = bp + (size_t)tile * NT * K;
u64* const spl_t = (u64*)(spl + (size_t)tile * (SPILL + BUF) * 2);

#define BITONIC(TY, P, N) { \
  u32 P2 = 1; while (P2 < (N)) P2 <<= 1; \
  for (u32 k2 = 2; k2 <= P2; k2 <<= 1) { \
    for (u32 i = tid; i < P2 / 2; i += TPB) { \
      const u32 h = k2 >> 1, blk = i / h, off = i % h; \
      const u32 a = blk * k2 + off, b = blk * k2 + k2 - 1 - off; \
      if (b < (N)) { const TY A = P[a], Bv = P[b]; if (A > Bv) { P[a] = Bv; P[b] = A; } } \
    } \
    __syncthreads(); \
    for (u32 j2 = k2 >> 2; j2 > 0; j2 >>= 1) { \
      for (u32 i = tid; i < P2 / 2; i += TPB) { \
        const u32 blk = i / j2, off = i % j2; \
        const u32 a = blk * 2 * j2 + off, b = a + j2; \
        if (b < (N)) { const TY A = P[a], Bv = P[b]; if (A > Bv) { P[a] = Bv; P[b] = A; } } \
      } \
      __syncthreads(); \
    } \
  } }

#define HSCAN(HP, ACC0, WANT, EB, CLE) { \
  u32 acc_ = (ACC0); EB = 255; CLE = 0; bool f_ = false; \
  for (u32 b_ = 0; b_ < 256 && !f_; b_ += 32) { \
    const u32 hv_ = LDV(&HP[b_ + lane]); \
    const u32 inc_ = wincl(hv_, lane); \
    const u32 rb_ = __ballot_sync(FULLM, acc_ + inc_ >= (WANT)); \
    if (rb_) { const u32 l_ = (u32)__ffs(rb_) - 1u; EB = b_ + l_; CLE = acc_ + __shfl_sync(FULLM, inc_, l_); f_ = true; } \
    else acc_ += __shfl_sync(FULLM, inc_, 31); \
  } \
  if (!f_) CLE = acc_; }

#define COMMIT(HIT, BEST, U) \
  { const u32 bm_ = __ballot_sync(FULLM, HIT); \
  if (bm_) { \
    const u32 pre = __popc(bm_ & lmask), tot = __popc(bm_); \
    u32 b0 = 0; \
    if (lane == 0) b0 = atomicAdd(&at[0], tot); \
    b0 = __shfl_sync(FULLM, b0, 0); \
    if (HIT) { \
      const u32 ix = b0 + pre; \
      const u32 uc = __float_as_uint(BEST); \
      const u64 key = ((u64)uc << 32) | (u64)(U); \
      if (ix < BUF) buf[ix] = key; \
      else if (ix < BUF + SPILL) spl_t[ix - BUF] = key; \
      if (useh) atomicAdd(&hist[min(uc > u_base ? (uc - u_base) >> sh : 0u, 255u)], 1u); \
    } \
    if (useh) { \
      u32 go = 0; \
      if (lane == 0 && b0 + tot >= LDV(&at[3])) { \
        if (atomicCAS(&at[4], 0u, 1u) == 0u) go = 1; \
      } \
      if (__shfl_sync(FULLM, go, 0)) { \
        u32 eb, cle; \
        HSCAN(hist, 0u, K, eb, cle); \
        u32 utw = 0; \
        if (lane == 0) { \
          if (eb < 255) { const u32 un = u_base + ((eb + 1) << sh); if (un > u_base && un < uT0) atomicMin(&at[2], un); } \
          atomicAdd(&at[3], TRIGS); \
          atomicExch(&at[4], 0u); \
          utw = LDV(&at[2]); \
        } \
        Tw = __uint_as_float(__shfl_sync(FULLM, utw, 0)); \
      } \
    } \
  } }

for (u32 i = tid; i < 256; i += TPB) xs[i] = X[(size_t)tile * 256 + i];
__syncthreads();

u32 npass_total = 0;
int status_v = 0;
u32 o_group = 0;

for (u32 pass = 1; pass <= 2; pass++) {
  const bool free0 = (pass == 1) && (SPLIT == 0) && !NOFREE;
  const bool cend = (pass == 2);
  const u32 en = o_group;
  const bool fused = SPLIT && cend;
  const u32 n_loop = fused ? NT - 4 : NT;
  u32 Kcur;
  if (free0) {
    Kcur = 0;
  } else {
    if (tid == 0) { bG[0] = (pass == 1) ? 0u : (o_group & maskG); bM[0] = 0.0f; }
    Kcur = 1;
  }
  float spread = 4.0f;
  __syncthreads();

  for (u32 t = 0; t < n_loop; t++) {
    const bool virt = free0 && t == 0;
    const u32 xt = (pass == 1) ? ((t + NT / 2) & (NT - 1)) : t;
    const float x0 = xs[4 * xt], x1 = xs[4 * xt + 1], x2 = xs[4 * xt + 2], x3 = xs[4 * xt + 3];
    const u32 ph = t & 3;
    u32 nnb = 0;
    if (virt) {
      nnb = 1u << LB;
    } else {
      for (u32 i = tid; i < 256; i += TPB) bcnt[i] = 0u;
      __syncthreads();
      for (u32 j = tid; j < Kcur; j += TPB) atomicAdd(&bcnt[(bG[j] & maskB) >> BKSH], 1u);
      __syncthreads();
      if (sg == 0) {
        u32 acc = 0, mxc = 0;
        for (u32 b0 = 0; b0 < 256; b0 += 32) {
          const u32 c = bcnt[b0 + lane];
          mxc = max(mxc, c);
          const u32 inc = wincl(c, lane);
          boff[b0 + lane] = acc + inc - c;
          bcur[b0 + lane] = acc + inc - c;
          acc += __shfl_sync(FULLM, inc, 31);
        }
        mxc = __reduce_max_sync(FULLM, mxc);
        if (lane == 0) sc[SCX] = mxc;
      }
      __syncthreads();
      for (u32 j = tid; j < Kcur; j += TPB) {
        const u32 bk = bG[j] & maskB;
        const u32 pos = atomicAdd(&bcur[bk >> BKSH], 1u);
        bk32[pos] = (bk << 16) | j;
      }
      __syncthreads();
      if (sc[SCX] <= 64) {
        for (u32 b = sg; b < 256; b += NSG) {
          const u32 cb = bcnt[b];
          if (cb <= 1) continue;
          if (cb <= 32) sg_sort32<u32>(bk32 + boff[b], cb, lane, 0xFFFFFFFFu);
          else sg_sort64<u32>(bk32 + boff[b], cb, lane, 0xFFFFFFFFu);
        }
        __syncthreads();
      } else BITONIC(u32, bk32, Kcur);
      for (u32 base = 0; base < Kcur; base += TPB) {
        const u32 i = base + tid;
        bool isnew = false;
        u32 key = 0;
        if (i < Kcur) {
          key = bk32[i];
          mem[i] = (u16)(key & 0xFFFFu);
          isnew = (i == 0) || ((key >> 16) != (bk32[i - 1] >> 16));
        }
        const u32 bm = __ballot_sync(FULLM, isnew);
        const u32 pre = __popc(bm & lmask);
        if (lane == 0) sc[sg] = __popc(bm);
        __syncthreads();
        u32 off = nnb;
        for (u32 w = 0; w < sg; w++) off += sc[w];
        u32 all = nnb;
        for (u32 w = 0; w < NSG; w++) all += sc[w];
        if (isnew) { if (!SPLIT) sbk[off + pre] = (u16)(key >> 16); sst[off + pre] = (u16)i; }
        nnb = all;
        __syncthreads();
      }
      if (tid == 0) sst[nnb] = (u16)Kcur;
      for (u32 j = tid; j < Kcur; j += TPB) jslot[j] = NONE;
      __syncthreads();
      for (u32 s = tid; s < nnb; s += TPB) jslot[mem[sst[s]]] = (u16)s;
    }
    u64* const sk = buf;
    if (SPLIT) {
      float pm1 = QINF, pm2 = QINF, pm3 = QINF;
      for (u32 i = tid; i < 256; i += TPB) {
        const u32 v = i >> 6, c = i & 63;
        float best = QINF;
        if (c <= CMAX) {
          const float xv = v == 0 ? x0 : v == 1 ? x1 : v == 2 ? x2 : x3;
          for (u32 f = 0; f < NF; f++) {
            const float a = (float)(SC * c + DELTA * f) - CEN;
            const float d = __fmaf_rn(-a, UNIT, xv);
            const float e = __fmul_rn(d, d);
            if (e < best) best = e;
          }
        }
        tab[i] = best;
        if (v == 1) pm1 = fminf(pm1, best); else if (v == 2) pm2 = fminf(pm2, best); else if (v == 3) pm3 = fminf(pm3, best);
      }
      pm1 = wminf(pm1); pm2 = wminf(pm2); pm3 = wminf(pm3);
      if (lane == 0) { sc[3 * sg] = __float_as_uint(pm1); sc[3 * sg + 1] = __float_as_uint(pm2); sc[3 * sg + 2] = __float_as_uint(pm3); }
      __syncthreads();
      float em1 = QINF, em2 = QINF, em3 = QINF;
      for (u32 w = 0; w < NSG; w++) {
        em1 = fminf(em1, __uint_as_float(sc[3 * w])); em2 = fminf(em2, __uint_as_float(sc[3 * w + 1]));
        em3 = fminf(em3, __uint_as_float(sc[3 * w + 2]));
      }
      for (u32 i = tid; i < 256; i += TPB) {
        const u32 A = i * SK0[ph];
        u32 c0 = (A & 0xFu) + ((A >> 4) & 0xFu);
        if (!Q2) c0 += (i * SK1[ph]) & 0xFu;
        const float e0 = tab[c0];
        float lb = __fadd_rn(e0, em1); lb = __fadd_rn(lb, em2); lb = __fadd_rn(lb, em3);
        sk[i] = ((u64)(i >> KS) << 40) | ((u64)__float_as_uint(lb) << 8) | (u64)i;
      }
    } else {
      float p1 = QINF, p2 = QINF, p3 = QINF;
      for (u32 i = tid; i < 256; i += TPB) {
        const u32 r1 = i * SYK[ph];
        const u32 q0 = (((r1 & 0x87u) * 0x11u) + r1) & 0xFFu;
        const float d0 = __fmaf_rn(-((float)q0 - CEN), UNIT, x0);
        elb[i] = __fmul_rn(d0, d0);
        const float a = (float)i - CEN;
        p1 = fminf(p1, fabsf(__fmaf_rn(-a, UNIT, x1)));
        p2 = fminf(p2, fabsf(__fmaf_rn(-a, UNIT, x2)));
        p3 = fminf(p3, fabsf(__fmaf_rn(-a, UNIT, x3)));
      }
      p1 = wminf(p1); p2 = wminf(p2); p3 = wminf(p3);
      if (lane == 0) { sc[3 * sg] = __float_as_uint(p1); sc[3 * sg + 1] = __float_as_uint(p2); sc[3 * sg + 2] = __float_as_uint(p3); }
      __syncthreads();
      float m1 = QINF, m2 = QINF, m3 = QINF;
      for (u32 w = 0; w < NSG; w++) {
        m1 = fminf(m1, __uint_as_float(sc[3 * w])); m2 = fminf(m2, __uint_as_float(sc[3 * w + 1]));
        m3 = fminf(m3, __uint_as_float(sc[3 * w + 2]));
      }
      if (tid == 0) { sc[SCX + 3] = __float_as_uint(m2); sc[SCX + 4] = __float_as_uint(m3); }
      for (u32 i = tid; i < 256; i += TPB) {
        const float lb = __fmaf_rn(m3, m3, __fmaf_rn(m2, m2, __fmaf_rn(m1, m1, elb[i])));
        sk[i] = ((u64)__float_as_uint(lb) << 8) | (u64)i;
      }
    }
    __syncthreads();
    BITONIC(u64, sk, 256u);
    for (u32 i = tid; i < 256; i += TPB) {
      const u32 lowb = (u32)(sk[i] & 0xFFu);
      const u32 cc = SPLIT ? (lowb & (R - 1u)) : lowb;
      ro[i] = (u8)cc; elb[i] = __uint_as_float((u32)(sk[i] >> 8));
      if (SPLIT) {
        symK[2 * i] = cc * SK0[ph]; symK[2 * i + 1] = cc * SK1[ph];
        const u32 A = lowb * SK0[ph];
        u32 c0 = (A & 0xFu) + ((A >> 4) & 0xFu);
        if (!Q2) c0 += (lowb * SK1[ph]) & 0xFu;
        e0s[i] = tab[c0];
      } else {
        symK[i] = cc * SYK[ph];
        const u32 r1 = lowb * SYK[ph];
        const u32 q0 = (((r1 & 0x87u) * 0x11u) + r1) & 0xFFu;
        const float d0 = __fmaf_rn(-((float)q0 - CEN), UNIT, x0);
        e0s[i] = __fmul_rn(d0, d0);
      }
    }
    __syncthreads();
    const float Mmin = virt ? 0.0f : bM[0];
    const float emin = (SPLIT && KS < 8) ? fminf(fminf(elb[0], elb[64]), fminf(elb[128], elb[192])) : elb[0];
    const float base_f = __fadd_rn(Mmin, emin);
    const u32 u_base = __float_as_uint(fmaxf(base_f, 0.0f));
    const bool end_exact = cend && !SPLIT && t == NT - 1;
    const u32 cdd = NT - 1 - t;
    const int cbits = (cend && !SPLIT && cdd >= 1) ? (int)LG - (int)(cdd * KS) : 0;
    const u32 cmask = cbits > 0 ? ((1u << cbits) - 1u) : 0u;
    const u32 cval = cbits > 0 ? ((en >> (cdd * KS)) & cmask) : 0u;
    const bool cons = cend && !SPLIT && (end_exact || cbits > 0);
    float T;
    if (cons ? nnb * ((end_exact || cbits >= (int)KS) ? 1u : (R >> cbits)) <= BUF : nnb * R <= BUF) {
      T = QINF;
    } else {
      T = __fadd_rn(base_f, fmaxf(__fmul_rn(spread, TMUL), fmaxf(1e-6f, __fmul_rn(base_f, 1e-6f))));
      if (!(T > base_f)) T = __uint_as_float(min(u_base + 1u, 0x7F800000u));
    }
    if (virt) {
      float Ts = 4.0f;
      for (u32 zoom = 0; zoom < 4; zoom++) {
        for (u32 i = tid; i < 256; i += TPB) hist[i] = 0u;
        __syncthreads();
        for (u32 i = tid; i < SB * R; i += TPB) {
          const u32 b = (i / R) * (nnb / SB), idx = i % R;
          const u32 c = ((idx & HMASK) << 8) | ro[idx >> HB];
          const u32 r1 = ((b << KS) | c) * SYK[ph];
          const u32 w = ((r1 & 0x87878787u) * 0x11u) + r1;
          const float d0 = __fmaf_rn(-((float)(w & 0xFFu) - CEN), UNIT, x0);
          const float d1 = __fmaf_rn(-((float)((w >> 8) & 0xFFu) - CEN), UNIT, x1);
          const float d2 = __fmaf_rn(-((float)((w >> 16) & 0xFFu) - CEN), UNIT, x2);
          const float d3 = __fmaf_rn(-((float)(w >> 24) - CEN), UNIT, x3);
          float e = __fmul_rn(d0, d0);
          e = __fmaf_rn(d1, d1, e);
          e = __fmaf_rn(d2, d2, e);
          e = __fmaf_rn(d3, d3, e);
          if (e < Ts) {
            int bin = (int)__fmul_rn(__fdiv_rn(e, Ts), 256.0f);
            bin = bin < 0 ? 0 : bin > 255 ? 255 : bin;
            atomicAdd(&hist[bin], 1u);
          }
        }
        __syncthreads();
        u32 acc = 0, jb = 256;
        for (u32 i = 0; i < 256; i++) { acc += hist[i]; if (acc >= MS) { jb = i; break; } }
        __syncthreads();
        if (jb == 256) break;
        if (jb > 0 || zoom == 3) { T = __fdiv_rn(__fmul_rn(Ts, (float)(jb + 1)), 256.0f); break; }
        Ts = __fdiv_rn(Ts, 256.0f);
      }
    }
    __syncthreads();
    u32 cnt = 0;
    bool done = false;
    for (u32 ps = 0; ps < MAXPASS && !done; ps++) {
      npass_total++;
      const u32 uT0 = __float_as_uint(T);
      const bool useh = (T < QINF) && (uT0 > u_base);
      const u32 sh = useh ? hist_shift(uT0 - u_base) : 0u;
      if (tid == 0) { at[0] = 0u; at[1] = 0u; at[2] = uT0; at[3] = TRIG0; at[4] = 0u; }
      for (u32 i = tid; i < 256; i += TPB) hist[i] = 0u;
      __syncthreads();
      if (virt && VPAIR) {
        float Tw = T;
        const float mm2 = __uint_as_float(sc[SCX + 3]), mm3 = __uint_as_float(sc[SCX + 4]);
        u32 nr = 0;
        { u32 lo = 0, hi = 256; while (lo < hi) { const u32 mid = (lo + hi) >> 1; if (elb[mid] < T) lo = mid + 1; else hi = mid; } nr = lo; }
        constexpr u32 PLO = 16 - KS, NG = VPAIR ? (1u << PLO) / 32 : 1u, NHI = 1u << (LB - PLO);
        const u32 NW = (nr << HB) * NG;
        while (true) {
          u32 s0 = 0, utw = 0;
          if (lane == 0) { s0 = atomicAdd(&at[1], 1u); utw = LDV(&at[2]); }
          const u32 wi = __shfl_sync(FULLM, s0, 0);
          if (wi >= NW) break;
          Tw = __uint_as_float(__shfl_sync(FULLM, utw, 0));
          const u32 idx = wi / NG, bl = (wi % NG) * 32 + lane;
          if (!(elb[idx >> HB] < Tw)) break;
          const u32 p = (bl << KS) | ((idx & HMASK) << 8) | ro[idx >> HB];
          const u32 r1 = p * SYK[ph];
          const u32 w = ((r1 & 0x87878787u) * 0x11u) + r1;
          const float d1 = __fmaf_rn(-((float)((w >> 8) & 0xFFu) - CEN), UNIT, x1);
          const float e01 = __fmaf_rn(d1, d1, e0s[idx >> HB]);
          const float lb01 = __fmaf_rn(mm3, mm3, __fmaf_rn(mm2, mm2, e01));
          bool pend = lb01 < Tw;
          u32 pb;
          while ((pb = __ballot_sync(FULLM, pend)) != 0u) {
            const u32 l = (u32)__ffs(pb) - 1u;
            if (lane == l) pend = false;
            const u32 pss = __shfl_sync(FULLM, p, l);
            const float es = __shfl_sync(FULLM, e01, l);
            const float lbs = __shfl_sync(FULLM, lb01, l);
            for (u32 hc = 0; hc < NHI; hc += 32) {
              if (!(lbs < Tw)) break;
              const u32 u = ((hc + lane) << 16) | pss;
              const u32 r1b = u * SYK[ph];
              const u32 wb = ((r1b & 0x87878787u) * 0x11u) + r1b;
              const float d2 = __fmaf_rn(-((float)((wb >> 16) & 0xFFu) - CEN), UNIT, x2);
              const float d3 = __fmaf_rn(-((float)(wb >> 24) - CEN), UNIT, x3);
              float best = __fmaf_rn(d2, d2, es);
              best = __fmaf_rn(d3, d3, best);
              const bool hit = best < Tw;
              COMMIT(hit, best, u);
            }
          }
        }
      } else if (virt) {
        float Tw = T;
        u32 nr = 0;
        { u32 lo = 0, hi = 256; while (lo < hi) { const u32 mid = (lo + hi) >> 1; if (elb[mid] < T) lo = mid + 1; else hi = mid; } nr = lo; }
        const u32 NBK = nnb / 32, NW = (nr << HB) * NBK;
        while (true) {
          u32 s0 = 0, utw = 0;
          if (lane == 0) { s0 = atomicAdd(&at[1], 1u); utw = LDV(&at[2]); }
          const u32 wi = __shfl_sync(FULLM, s0, 0);
          if (wi >= NW) break;
          Tw = __uint_as_float(__shfl_sync(FULLM, utw, 0));
          const u32 idx = wi / NBK, b = (wi % NBK) * 32 + lane;
          if (!(elb[idx >> HB] < Tw)) break;
          const u32 c = ((idx & HMASK) << 8) | ro[idx >> HB];
          const u32 u = (b << KS) | c;
          const u32 r1 = u * SYK[ph];
          const u32 w = ((r1 & 0x87878787u) * 0x11u) + r1;
          const float d1 = __fmaf_rn(-((float)((w >> 8) & 0xFFu) - CEN), UNIT, x1);
          const float d2 = __fmaf_rn(-((float)((w >> 16) & 0xFFu) - CEN), UNIT, x2);
          const float d3 = __fmaf_rn(-((float)(w >> 24) - CEN), UNIT, x3);
          float best = e0s[idx >> HB];
          best = __fmaf_rn(d1, d1, best);
          best = __fmaf_rn(d2, d2, best);
          best = __fmaf_rn(d3, d3, best);
          const bool hit = best < Tw;
          COMMIT(hit, best, u);
        }
      } else if (cons) {
        float Tw = T;
        const u32 nv = (end_exact || cbits >= (int)KS) ? 1u : (R >> cbits);
        const u32 NQ = nnb * nv;
        while (true) {
          u32 s0 = 0, utw = 0;
          if (lane == 0) { s0 = atomicAdd(&at[1], 1u); utw = LDV(&at[2]); }
          const u32 wi = __shfl_sync(FULLM, s0, 0);
          if (wi * 32 >= NQ) break;
          Tw = __uint_as_float(__shfl_sync(FULLM, utw, 0));
          const u32 q = wi * 32 + lane;
          bool hit = false;
          float best = Tw;
          u32 u = 0;
          if (q < NQ) {
            const u32 sl = q / nv, k = q % nv;
            const u32 bkt = SBK(sl);
            u32 c;
            bool ok;
            if (end_exact) { c = en & (R - 1); ok = bkt == ((en & maskG) >> KS); }
            else if (cbits >= (int)KS) { c = cval & (R - 1); ok = (bkt & ((1u << (cbits - KS)) - 1u)) == (cval >> KS); }
            else { c = (k << cbits) | cval; ok = true; }
            u = (bkt << KS) | c;
            if (ok) {
              for (u32 m = sst[sl]; m < sst[sl + 1]; m++) {
                const u32 jm = mem[m];
                const u32 s = (bG[jm] << KS) | c;
                const u32 r1 = s * SYK[ph];
                const u32 w = ((r1 & 0x87878787u) * 0x11u) + r1;
                const float d0 = __fmaf_rn(-((float)(w & 0xFFu) - CEN), UNIT, x0);
                const float d1 = __fmaf_rn(-((float)((w >> 8) & 0xFFu) - CEN), UNIT, x1);
                const float d2 = __fmaf_rn(-((float)((w >> 16) & 0xFFu) - CEN), UNIT, x2);
                const float d3 = __fmaf_rn(-((float)(w >> 24) - CEN), UNIT, x3);
                float e = __fmul_rn(d0, d0);
                e = __fmaf_rn(d1, d1, e);
                e = __fmaf_rn(d2, d2, e);
                e = __fmaf_rn(d3, d3, e);
                const float cst = __fadd_rn(bM[jm], e);
                if (cst < best) best = cst;
              }
              hit = best < Tw;
            }
          }
          COMMIT(hit, best, u);
        }
      } else {
        while (true) {
          u32 j0 = 0, utw = 0;
          if (lane == 0) { j0 = atomicAdd(&at[1], JC); utw = LDV(&at[2]); }
          j0 = __shfl_sync(FULLM, j0, 0);
          float Tw = __uint_as_float(__shfl_sync(FULLM, utw, 0));
          if (j0 >= Kcur) break;
          if (!(__fadd_rn(bM[j0], emin) < Tw)) break;
          const u32 j1 = min(j0 + JC, Kcur);
          for (u32 j = j0; j < j1; j++) {
            const u32 sl = jslot[j];
            if (sl == NONE) continue;
            const float mmin = bM[j];
            if (!(__fadd_rn(mmin, emin) < Tw)) break;
            const u32 m0 = sst[sl], m1 = sst[sl + 1];
            const u32 g1 = bG[j];
            const u32 bkt = g1 & maskB;
            const bool one = (m1 == m0 + 1);
            const u32 gA = (g1 << KS) * (SPLIT ? SK0[ph] : SYK[ph]);
            const u32 gB = SPLIT ? (Q2 ? 0u : (g1 << KS) * SK1[ph]) : (lane & HMASK) * (SYK[ph] << 8);
            const u32 rofs = SPLIT ? ((bkt & LOWMASK) << KS) : 0u;
            for (u32 base = 0; base < R; base += 32) {
              if (!(__fadd_rn(mmin, elb[SPLIT ? rofs + base : (base >> HB)]) < Tw)) break;
              const u32 idx = base + lane;
              const u32 r = SPLIT ? rofs + idx : idx >> HB;
              const float lbv = elb[r];
              const bool alive = __fadd_rn(mmin, lbv) < Tw;
              float best = Tw;
              if (alive && one) {
                float e;
                if (SPLIT) {
                  const uint2 sk2 = ((const uint2*)symK)[r];
                  const u32 A = gA + sk2.x;
                  u32 cw = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
                  if (!Q2) cw += (gB + sk2.y) & 0x0F0F0F0Fu;
                  e = __fadd_rn(e0s[r], tab[64 + ((cw >> 8) & 0xFFu)]);
                  e = __fadd_rn(e, tab[128 + ((cw >> 16) & 0xFFu)]);
                  e = __fadd_rn(e, tab[192 + (cw >> 24)]);
                } else {
                  const u32 r1 = gA + gB + symK[r];
                  const u32 w = ((r1 & 0x87878787u) * 0x11u) + r1;
                  const float d1 = __fmaf_rn(-(U2F((w >> 8) & 0xFFu) - CEN), UNIT, x1);
                  const float d2 = __fmaf_rn(-(U2F((w >> 16) & 0xFFu) - CEN), UNIT, x2);
                  const float d3 = __fmaf_rn(-(U2F(w >> 24) - CEN), UNIT, x3);
                  e = e0s[r];
                  e = __fmaf_rn(d1, d1, e);
                  e = __fmaf_rn(d2, d2, e);
                  e = __fmaf_rn(d3, d3, e);
                }
                best = __fadd_rn(mmin, e);
              } else if (alive) {
                const float e0 = e0s[r];
                const u32 c = SPLIT ? (u32)ro[r] : (((idx & HMASK) << 8) | ro[r]);
                for (u32 m = m0; m < m1; m++) {
                  const u32 jm = mem[m];
                  const float Mj = bM[jm];
                  if (!(__fadd_rn(Mj, lbv) < best)) break;
                  const u32 s = (bG[jm] << KS) | c;
                  float e;
                  if (SPLIT) {
                    const u32 A = s * SK0[ph];
                    u32 cw = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
                    if (!Q2) cw += (s * SK1[ph]) & 0x0F0F0F0Fu;
                    e = __fadd_rn(e0, tab[64 + ((cw >> 8) & 0xFFu)]);
                    e = __fadd_rn(e, tab[128 + ((cw >> 16) & 0xFFu)]);
                    e = __fadd_rn(e, tab[192 + (cw >> 24)]);
                  } else {
                    const u32 r1 = s * SYK[ph];
                    const u32 w = ((r1 & 0x87878787u) * 0x11u) + r1;
                    const float d1 = __fmaf_rn(-((float)((w >> 8) & 0xFFu) - CEN), UNIT, x1);
                    const float d2 = __fmaf_rn(-((float)((w >> 16) & 0xFFu) - CEN), UNIT, x2);
                    const float d3 = __fmaf_rn(-((float)(w >> 24) - CEN), UNIT, x3);
                    e = e0;
                    e = __fmaf_rn(d1, d1, e);
                    e = __fmaf_rn(d2, d2, e);
                    e = __fmaf_rn(d3, d3, e);
                  }
                  const float cst = __fadd_rn(Mj, e);
                  if (cst < best) best = cst;
                }
              }
              const bool hit = alive && best < Tw;
              COMMIT(hit, best, (bkt << KS) | (SPLIT ? (u32)ro[r] : (((idx & HMASK) << 8) | ro[r])));
            }
          }
        }
      }
      __syncthreads();
      cnt = at[0];
      const u32 uTf = at[2];
      if (cnt <= BUF && (cnt >= K || T == QINF)) {
        done = true;
      } else if (cnt < K) {
        if (ps >= 6) T = QINF;
        else {
          const float span = fmaxf(T - base_f, fmaxf(1e-3f, __fmul_rn(base_f, 1e-5f)));
          float Tn = __fadd_rn(base_f, __fmul_rn(span, 4.0f));
          if (!(Tn > T)) Tn = __uint_as_float(min(uT0 + 1u, 0x7F800000u));
          T = Tn;
        }
      } else if (cnt <= BUF + SPILL) {
        u32 lo = u_base, hi = uTf;
        bool ok = false;
        for (u32 it = 0; it < 6 && !ok && lo + 1u < hi; it++) {
          const u32 shr = hist_shift(hi - lo);
          for (u32 i = tid; i < 256; i += TPB) hist[i] = 0u;
          if (tid == 0) at[5] = 0u;
          __syncthreads();
          u32 nl = 0;
          for (u32 i = tid; i < cnt; i += TPB) {
            const u32 uc = (u32)((i < BUF ? buf[i] : spl_t[i - BUF]) >> 32);
            if (uc < hi) { if (uc < lo) nl++; else atomicAdd(&hist[(uc - lo) >> shr], 1u); }
          }
          nl = __reduce_add_sync(FULLM, nl);
          if (lane == 0 && nl) atomicAdd(&at[5], nl);
          __syncthreads();
          if (sg == 0) {
            u32 eb, cle;
            HSCAN(hist, at[5], K, eb, cle);
            if (lane == 0) { sc[SCX + 1] = eb; sc[SCX + 2] = cle; }
          }
          __syncthreads();
          const u32 eb = sc[SCX + 1], cle = sc[SCX + 2];
          const u32 nlo = lo + (eb << shr);
          u32 nhi = lo + ((eb + 1) << shr);
          if (nhi > hi) nhi = hi;
          if (nhi <= nlo) nhi = nlo + 1u;
          lo = nlo; hi = nhi;
          ok = cle <= BUF;
        }
        if (ok) {
          u64 kr[NKR];
          u32 km = 0;
          for (u32 q = 0; q < NKR; q++) {
            const u32 i = q * TPB + tid;
            kr[q] = 0;
            if (i < BUF) { kr[q] = buf[i]; if ((u32)(kr[q] >> 32) < hi) km |= 1u << q; }
          }
          if (tid == 0) at[0] = 0u;
          __syncthreads();
          for (u32 q = 0; q < NKR; q++) {
            const bool keep = (km >> q) & 1u;
            const u32 bm = __ballot_sync(FULLM, keep);
            const u32 pre = __popc(bm & lmask), tot = __popc(bm);
            u32 b0 = 0;
            if (lane == 0 && tot) b0 = atomicAdd(&at[0], tot);
            b0 = __shfl_sync(FULLM, b0, 0);
            if (keep) buf[b0 + pre] = kr[q];
          }
          for (u32 i0 = BUF; i0 < cnt; i0 += TPB) {
            const u32 i = i0 + tid;
            u64 v = 0;
            bool keep = false;
            if (i < cnt) { v = spl_t[i - BUF]; keep = (u32)(v >> 32) < hi; }
            const u32 bm = __ballot_sync(FULLM, keep);
            const u32 pre = __popc(bm & lmask), tot = __popc(bm);
            u32 b0 = 0;
            if (lane == 0 && tot) b0 = atomicAdd(&at[0], tot);
            b0 = __shfl_sync(FULLM, b0, 0);
            if (keep) buf[b0 + pre] = v;
          }
          __syncthreads();
          cnt = at[0];
          done = true;
        } else if (lo + 1u >= hi) {
          status_v = -2; done = true; cnt = BUF;
        } else {
          T = __uint_as_float(hi);
        }
      } else {
        if (sg == 0) {
          u32 eb = 255, cle = 0;
          if (useh) { HSCAN(hist, 0u, K + (BUF - K) / 2, eb, cle); }
          if (lane == 0) sc[SCX + 1] = eb;
        }
        __syncthreads();
        const u32 eb = sc[SCX + 1];
        u32 un = useh && eb < 255 ? u_base + ((eb + 1) << sh) : 0x7F800000u;
        if (un > uTf) un = uTf;
        if (useh && un < uT0 && un > u_base) T = __uint_as_float(un);
        else { status_v = -2; done = true; cnt = BUF; }
      }
      __syncthreads();
    }
    if (cnt > BUF) cnt = BUF;
    u32 cle = cnt;
    if (cnt > 64) {
      u64 kr[NKR];
      u32 lmin = 0xFFFFFFFFu, lmax = 0;
      for (u32 q = 0; q < NKR; q++) {
        const u32 i = q * TPB + tid;
        kr[q] = 0;
        if (i < cnt) { kr[q] = buf[i]; const u32 uc = (u32)(kr[q] >> 32); lmin = min(lmin, uc); lmax = max(lmax, uc); }
      }
      lmin = __reduce_min_sync(FULLM, lmin); lmax = __reduce_max_sync(FULLM, lmax);
      for (u32 i = tid; i < 256; i += TPB) bcnt[i] = 0u;
      if (tid == 0) { at[5] = 0xFFFFFFFFu; at[6] = 0u; }
      __syncthreads();
      if (lane == 0) { atomicMin(&at[5], lmin); atomicMax(&at[6], lmax); }
      __syncthreads();
      const u32 umin = at[5], umax = at[6];
      if (umax > umin) {
        const u32 shr = hist_shift(umax - umin + 1u);
        for (u32 q = 0; q < NKR; q++) {
          if (q * TPB + tid < cnt) atomicAdd(&bcnt[((u32)(kr[q] >> 32) - umin) >> shr], 1u);
        }
        __syncthreads();
        if (sg == 0) {
          const u32 want = min(cnt, K);
          u32 acc = 0, eb = 255, mxc = 0;
          bool found = false;
          for (u32 b0 = 0; b0 < 256; b0 += 32) {
            const u32 c = bcnt[b0 + lane];
            const u32 inc = wincl(c, lane);
            boff[b0 + lane] = acc + inc - c;
            bcur[b0 + lane] = acc + inc - c;
            if (!found) {
              const u32 rb = __ballot_sync(FULLM, acc + inc >= want);
              if (rb) {
                const u32 l = (u32)__ffs(rb) - 1u;
                eb = b0 + l; found = true;
                mxc = max(mxc, lane <= l ? c : 0u);
              } else mxc = max(mxc, c);
            }
            acc += __shfl_sync(FULLM, inc, 31);
          }
          mxc = __reduce_max_sync(FULLM, mxc);
          if (lane == 0) { sc[SCX + 1] = eb; sc[SCX + 2] = mxc; }
        }
        __syncthreads();
        const u32 eb = sc[SCX + 1], mxc = sc[SCX + 2];
        cle = boff[eb] + bcnt[eb];
        __syncthreads();
        for (u32 q = 0; q < NKR; q++) {
          if (q * TPB + tid < cnt) {
            const u32 b = ((u32)(kr[q] >> 32) - umin) >> shr;
            if (b <= eb) buf[atomicAdd(&bcur[b], 1u)] = kr[q];
          }
        }
        __syncthreads();
        if (mxc <= 64) {
          for (u32 b = sg; b <= eb; b += NSG) {
            const u32 cb = bcnt[b];
            if (cb <= 1) continue;
            if (cb <= 32) sg_sort32<u64>(buf + boff[b], cb, lane, 0xFFFFFFFFFFFFFFFFull);
            else sg_sort64<u64>(buf + boff[b], cb, lane, 0xFFFFFFFFFFFFFFFFull);
          }
          __syncthreads();
        } else BITONIC(u64, buf, cle);
      } else BITONIC(u64, buf, cnt);
    } else BITONIC(u64, buf, cnt);
    const u32 Kn = cnt < K ? cnt : K;
    u32 nu[NQK];
    float nm[NQK];
    for (u32 q = 0; q < NQK; q++) {
      const u32 k = tid + q * TPB;
      if (k < Kn) {
        const u64 kv = buf[k];
        const u32 u = (u32)(kv & 0xFFFFFFFFu);
        const u32 bkt = u >> KS, c = u & (R - 1);
        u32 par = 0;
        if (virt) {
          par = bkt;
        } else {
          u32 lo = 0, hi = nnb - 1;
          while (lo < hi) { const u32 mid = (lo + hi) >> 1; if (SBK(mid) < bkt) lo = mid + 1; else hi = mid; }
          const u32 m0 = sst[lo], m1 = sst[lo + 1];
          if (m1 == m0 + 1) {
            par = mem[m0];
          } else {
            float best = QINF;
            for (u32 m = m0; m < m1; m++) {
              const u32 j = mem[m];
              const u32 s = (bG[j] << KS) | c;
              float e;
              if (SPLIT) {
                const u32 A = s * SK0[ph];
                u32 cw = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
                if (!Q2) cw += (s * SK1[ph]) & 0x0F0F0F0Fu;
                e = __fadd_rn(tab[cw & 0xFFu], tab[64 + ((cw >> 8) & 0xFFu)]);
                e = __fadd_rn(e, tab[128 + ((cw >> 16) & 0xFFu)]);
                e = __fadd_rn(e, tab[192 + (cw >> 24)]);
              } else {
                const u32 r1 = s * SYK[ph];
                const u32 w = ((r1 & 0x87878787u) * 0x11u) + r1;
                const float d0 = __fmaf_rn(-((float)(w & 0xFFu) - CEN), UNIT, x0);
                const float d1 = __fmaf_rn(-((float)((w >> 8) & 0xFFu) - CEN), UNIT, x1);
                const float d2 = __fmaf_rn(-((float)((w >> 16) & 0xFFu) - CEN), UNIT, x2);
                const float d3 = __fmaf_rn(-((float)(w >> 24) - CEN), UNIT, x3);
                e = __fmul_rn(d0, d0);
                e = __fmaf_rn(d1, d1, e);
                e = __fmaf_rn(d2, d2, e);
                e = __fmaf_rn(d3, d3, e);
              }
              const float cst = __fadd_rn(bM[j], e);
              if (cst < best) { best = cst; par = j; }
            }
          }
        }
        bpt[t * K + k] = (par << KS) | c;
        nu[q] = u;
        nm[q] = __uint_as_float((u32)(kv >> 32));
      }
    }
    __syncthreads();
    for (u32 q = 0; q < NQK; q++) {
      const u32 k = tid + q * TPB;
      if (k < Kn) { bG[k] = nu[q] & maskG; bM[k] = nm[q]; }
    }
    Kcur = Kn;
    if (Kn > 0) spread = fmaxf(__uint_as_float((u32)(buf[Kn - 1] >> 32)) - __uint_as_float((u32)(buf[0] >> 32)), 1e-6f);
    if (Kn == 0) status_v = -1;
    __syncthreads();
    if (status_v != 0) break;
  }
  if (status_v != 0) break;
  u32 jfin = 0, csym = 0;
  if (fused) {
    float* const t4 = (float*)buf;
    u32* const tq = (u32*)elb;
    for (u32 i = tid; i < 1024; i += TPB) {
      const u32 rr = i >> 8, v = (i >> 6) & 3, c = i & 63;
      float best = QINF;
      if (c <= CMAX) {
        const float xv = xs[4 * (NT - 4 + rr) + v];
        for (u32 f = 0; f < NF; f++) {
          const float d = __fmaf_rn(-((float)(SC * c + DELTA * f) - CEN), UNIT, xv);
          const float e = __fmul_rn(d, d);
          if (e < best) best = e;
        }
      }
      t4[i] = best;
    }
    __syncthreads();
    const u32 gend = en & maskG;
    const u32 f0 = (gend >> (2 * KS)) & (R - 1), f1 = (gend >> KS) & (R - 1), f2 = gend & (R - 1);
    float bc = QINF;
    u32 bpair = 0xFFFFFFFFu;
    for (u32 i = tid; i < Kcur * R; i += TPB) {
      const u32 j = i >> KS, sy = i & (R - 1);
      const u32 s0 = (bG[j] << KS) | sy, s1 = ((s0 << KS) | f0) & maskL, s2 = ((s1 << KS) | f1) & maskL;
      const u32 s3 = ((s2 << KS) | f2) & maskL;
      const u32 ss[4] = {s0, s1, s2, s3};
      float tot = bM[j];
#pragma unroll
      for (u32 rr = 0; rr < 4; rr++) {
        const u32 p4 = (NT - 4 + rr) & 3;
        const u32 A = ss[rr] * SK0[p4];
        u32 cw = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
        if (!Q2) cw += (ss[rr] * SK1[p4]) & 0x0F0F0F0Fu;
        const float* tb = t4 + 256 * rr;
        float e = __fadd_rn(tb[cw & 0xFFu], tb[64 + ((cw >> 8) & 0xFFu)]);
        e = __fadd_rn(e, tb[128 + ((cw >> 16) & 0xFFu)]);
        e = __fadd_rn(e, tb[192 + (cw >> 24)]);
        tot = __fadd_rn(tot, e);
      }
      const u32 pair = (j << 8) | sy;
      if (tot < bc || (tot == bc && pair < bpair)) { bc = tot; bpair = pair; }
    }
    for (u32 off = 16; off > 0; off >>= 1) {
      const float oc = __shfl_xor_sync(FULLM, bc, off);
      const u32 op = __shfl_xor_sync(FULLM, bpair, off);
      if (oc < bc || (oc == bc && op < bpair)) { bc = oc; bpair = op; }
    }
    __syncthreads();
    if (lane == 0) { sc[sg] = __float_as_uint(bc); tq[sg] = bpair; }
    __syncthreads();
    if (tid == 0) {
      float b2 = QINF; u32 p2 = 0xFFFFFFFFu;
      for (u32 w = 0; w < NSG; w++) {
        const float oc = __uint_as_float(sc[w]); const u32 op = tq[w];
        if (oc < b2 || (oc == b2 && op < p2)) { b2 = oc; p2 = op; }
      }
      sc[NSG] = p2;
      if (!(b2 < QINF)) status_v = -1;
    }
    __syncthreads();
    const u32 p2 = sc[NSG];
    jfin = p2 >> 8; csym = p2 & 0xFFu;
    if (tid == 0) {
      bpt[(NT - 4) * K + 0] = (jfin << KS) | csym;
      bpt[(NT - 3) * K + 0] = (0u << KS) | f0;
      bpt[(NT - 2) * K + 0] = (0u << KS) | f1;
      bpt[(NT - 1) * K + 0] = (0u << KS) | f2;
    }
  }
  __syncthreads();
  u32* const syms = (u32*)buf;
  if (tid == 0 && status_v == 0) {
    u32 j = 0;
    for (int tt = NT - 1; tt >= 0; tt--) {
      const u32 e = bpt[tt * K + j];
      syms[tt] = e & (R - 1);
      j = e >> KS;
    }
    u32 g = free0 ? j : ((pass == 1) ? 0u : (o_group & maskG));
    for (u32 tt = 0; tt < NT; tt++) {
      const u32 st = ((g << KS) | syms[tt]) & maskL;
      syms[64 + tt] = st;
      g = st & maskG;
    }
    sc[NSG + 1] = (syms[64 + NT / 2 - 1]) & maskG;
  }
  __syncthreads();
  if (pass == 1) {
    o_group = sc[NSG + 1];
  } else if (status_v == 0) {
    for (u32 tt = tid; tt < NT; tt += TPB) {
      const u32 st = syms[64 + tt];
      states[(size_t)tile * NT + tt] = st;
      u32 fp = 0;
      if (SPLIT) {
        const u32 p4 = tt & 3;
        const u32 A = st * SK0[p4];
        u32 cw = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
        if (!Q2) cw += (st * SK1[p4]) & 0x0F0F0F0Fu;
        for (u32 v = 0; v < 4; v++) {
          const u32 cv = (cw >> (8 * v)) & 0xFFu;
          const float xv = xs[4 * tt + v];
          float best = QINF; u32 bf = 0;
          for (u32 f = 0; f < NF; f++) {
            const float d = __fmaf_rn(-((float)(SC * cv + DELTA * f) - CEN), UNIT, xv);
            const float e = __fmul_rn(d, d);
            if (e < best) { best = e; bf = f; }
          }
          fp |= bf << (4 * v);
        }
      }
      fine[(size_t)tile * NT + tt] = fp;
    }
  }
  __syncthreads();
}
if (tid == 0) { status[tile] = status_v; npass[tile] = npass_total; }
"""


def _constants(code: str) -> dict[str, object]:
    spec = SPEC[code]
    split = spec["kind"] == "step"
    q2 = split and spec["NN"] == 2
    return {
        "SPLIT": int(split),
        "L": spec.get("L", 32),
        "KS": spec["KS"],
        "K": _KEEP[code],
        "Q2": int(q2),
        "NF": 1 << spec["F"] if split else 1,
        "SC": spec["SC"] if split else 1,
        "DELTA": spec["DELTA"] if split else 0,
        "CMAX": (30 if q2 else 45) if split else 0,
        "CEN": f"{float(CENTRE[code])!r}f",
        "UNIT": f"{_UNIT[code]!r}f",
    }


def _layout(code: str) -> tuple[dict[str, int], int]:
    launch = _LAUNCH[code]
    k, buf, nsg = _KEEP[code], launch["buf"], launch["threads"] // 32
    split = SPEC[code]["kind"] == "step"
    arrays = [
        ("BUF", max(8 * buf, 8 * 256, 4 * k, 4 * 1024 if split else 0, 4 * 128)),
        ("XS", 4 * 256),
        ("BG", 4 * k),
        ("BM", 4 * k),
        ("SYMK", 4 * (512 if split else 256)),
        ("ELB", 4 * 256),
        ("E0S", 4 * 256),
        ("HIST", 4 * 256),
        ("TAB", 4 * (256 if split else 4)),
        ("SC", 4 * (3 * nsg + 8)),
        ("AT", 4 * 8),
        ("MEM", 2 * k),
        ("SBK", 2 * (1 if split else k)),
        ("SST", 2 * (k + 1)),
        ("JSLOT", 2 * k),
        ("RO", 256),
    ]
    offsets, offset = {}, 0
    for name, size in arrays:
        offsets[name] = offset
        offset += (size + 15) & ~15
    return offsets, offset


@functools.cache
def _kernel(code: str):
    launch = _LAUNCH[code]
    offsets, shared = _layout(code)
    values = {
        **_constants(code),
        "BUF": launch["buf"],
        "TPB": launch["threads"],
        "SPILL": _SPILL[code],
        "JC": launch["jc"],
        "TRIGS": launch["trigs"],
        **{f"O_{name}": offset for name, offset in offsets.items()},
    }
    source = _SOURCE
    for key, value in values.items():
        source = source.replace(f"@{key}@", str(value))
    # mlx: mx.fast.cuda_kernel writes "__global__ void custom_kernel_<name>(...)" right after the header, so a __global__ redefined at its end reaches only this kernel.
    bounds = f"__launch_bounds__({launch['threads']}, {launch['minb']})"
    header = f"{_HEADER}#undef __global__\n#define __global__ __location__(global) {bounds}\n"
    return mx.fast.cuda_kernel(
        name=f"trellis_search_{code}",
        input_names=["X"],
        output_names=["states", "fine", "status", "npass", "bp", "spl"],
        source=source,
        header=header,
        ensure_row_contiguous=True,
        shared_memory=shared,
    )


def search(tiles: np.ndarray, code: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """States and fine nibbles (uint32 [n, 64]) and status (int32 [n], 0 =
    finished) of float32 tiles [n, 64, 4] in units of *code*."""
    kernel = _kernel(code)
    threads = _LAUNCH[code]["threads"]
    spill = (_SPILL[code] + _LAUNCH[code]["buf"]) * 2
    step = _BP_WORDS // (64 * _KEEP[code])
    n = len(tiles)
    states = np.empty((n, 64), np.uint32)
    fine = np.empty((n, 64), np.uint32)
    status = np.empty(n, np.int32)
    for start in range(0, n, step):
        part = mx.array(tiles[start : start + step])
        b = part.shape[0]
        out = kernel(
            inputs=[part],
            grid=(b * threads, 1, 1),
            threadgroup=(threads, 1, 1),
            output_shapes=[
                (b, 64),
                (b, 64),
                (b,),
                (b,),
                (b * 64 * _KEEP[code],),
                (b * spill,),
            ],
            output_dtypes=[
                mx.uint32,
                mx.uint32,
                mx.int32,
                mx.uint32,
                mx.uint32,
                mx.uint32,
            ],
        )
        mx.eval(out)
        states[start : start + b] = np.array(out[0])
        fine[start : start + b] = np.array(out[1])
        status[start : start + b] = np.array(out[2])
    return states, fine, status


def main() -> int:
    tensors.check_backend()
    sock = socket.socket(fileno=sys.stdin.fileno())
    wire.send(sock, {"op": "ready"})
    while True:
        try:
            meta, arrays = wire.recv(sock)
        except ConnectionError:
            return 0
        try:
            states, fine, status = search(arrays["tiles"][0], str(meta["code"]))
        except (RuntimeError, ValueError) as error:
            wire.send(sock, {"op": "error", "error": str(error)})
            continue
        wire.send(
            sock,
            {"op": "ok"},
            {
                "states": (states, "uint32"),
                "fine": (fine, "uint32"),
                "status": (status, "int32"),
            },
        )


if __name__ == "__main__":
    sys.exit(main())
