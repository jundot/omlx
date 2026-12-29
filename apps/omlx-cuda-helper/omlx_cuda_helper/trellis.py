# SPDX-License-Identifier: Apache-2.0
"""oQh format version 2: trellis-coded linears.

A trellis linear ``<p>`` stores ``<p>.tq_words`` (uint32 [N, K * W / 256]:
16 x 16 weight tiles of W words each, in the group order of the host's
kernels), ``<p>.tq_rscale`` (float32 [N], the row scale with the code unit
folded in) and the sign bits of its two rotations, ``<p>.tq_isign``
[K / rot_in, rot_in / 32] and ``<p>.tq_osign`` [N / 128, 4]. The words per
tile name the code type. A tile decodes to bytes q, and with ``H_b`` the
normalized Walsh-Hadamard transform of each block of b values:

    x~ = fp16(H_rot_in(x * isign))
    y  = bf16(osign * H_128((x~ @ q.T - centre * sum(x~)) * rscale))

The transforms run in the butterfly order of the host's kernels, so x~ has
the host's bits and y differs only by the order of the float32 sums. Code
types and values: FITQ FORMAT.md section 6 (https://github.com/Morrowmake/fitq,
CC BY 4.0).
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import numpy as np

from .checkpoint import TRELLIS_PARTS as _PARTS

SPEC = {
    "t2": dict(kind="syav", KS=8, W=16),
    "t2p5": dict(kind="syav", KS=10, W=20),
    "t3": dict(kind="syav", KS=12, W=24),
    "t3p5": dict(kind="step", L=24, KS=6, F=2, NN=2, SC=1, DELTA=4, W=28),
    "t4": dict(kind="step", L=32, KS=8, F=2, NN=3, SC=1, DELTA=4, W=32),
    "t5": dict(kind="step", L=32, KS=8, F=3, NN=3, SC=4, DELTA=7, W=40),
    "t6": dict(kind="step", L=32, KS=8, F=4, NN=3, SC=4, DELTA=3, W=48),
}
CENTRE = {
    "t2": 32347 / 256,
    "t2p5": 32347 / 256,
    "t3": 32347 / 256,
    "t3p5": 21.0,
    "t4": 28.5,
    "t5": 114.5,
    "t6": 112.5,
}
_SYAV_K = (0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED)
_STEP_K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
_STEP_K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)
_CODE_BY_WORDS = {spec["W"]: code for code, spec in SPEC.items()}
ROT_OUT = 128
_ROT_IN = (128, 256, 512, 1024, 2048, 4096, 8192)
_UNPACK_ROWS = 4096


def is_trellis(weights: dict[str, Any], prefix: str) -> bool:
    return f"{prefix}.tq_words" in weights


def _window(words: list[str], step: int, ql: int, mask: int = 0) -> str:
    st = step * (ql + 1)
    i0, r = st >> 5, st & 31
    if r == 0:
        win = words[i0]
    else:
        win = f"(({words[i0]} << {r}u) | ({words[i0 + 1]} >> {32 - r}u))"
    return f"({win} & 0x{mask:08X}u)" if mask else win


def _quad(code: str, ql: int) -> str:
    s = SPEC[code]
    if s["kind"] == "syav":
        words = ["pv", "c.x", "c.y", "c.z", "c.w", "e[0]", "e[1]"][: 1 + s["W"] // 4]
        return (
            f"const unsigned r1 = {_window(words, s['KS'], ql)} * "
            f"0x{_SYAV_K[ql & 3]:08X}u; "
            "const unsigned d = (r1 & 0x87878787u) * 0x11u + r1;"
        )
    fine_bits, step = s["F"], s["KS"]
    nf = 2 * fine_bits
    fine = ["c.x", "c.y", "c.z", "c.w"] + [f"e[{i}]" for i in range(nf - 4)]
    coarse = ["pv"] + [f"e[{nf - 4 + i}]" for i in range(step // 2)]
    mask = (1 << s["L"]) - 1 if s["L"] < 32 else 0
    p = ql & 3
    body = (
        f"const unsigned xw = {_window(coarse, step, ql, mask)}; "
        f"const unsigned ak = xw * 0x{_STEP_K0[p]:08X}u; "
    )
    value = "ak - 15u * ((ak >> 4u) & 0x0F0F0F0Fu)"
    if s["NN"] == 3:
        body += f"const unsigned bk = xw * 0x{_STEP_K1[p]:08X}u; "
        value += " + (bk & 0x0F0F0F0Fu)"
    if fine_bits == 2:
        fw, shift = fine[ql >> 2], 2 * (ql & 3)
        part = {
            0: f"(({fw} << 2u) & 0x0C0C0C0Cu)",
            2: f"({fw} & 0x0C0C0C0Cu)",
            4: f"(({fw} >> 2u) & 0x0C0C0C0Cu)",
            6: f"(({fw} >> 4u) & 0x0C0C0C0Cu)",
        }[shift]
        return body + f"const unsigned d = {value} + {part};"
    if fine_bits == 4:
        fw = fine[ql >> 1]
        part = f"(({fw} >> 4u) & 0x0F0F0F0Fu)" if ql & 1 else f"({fw} & 0x0F0F0F0Fu)"
    else:
        g, sl = ql >> 3, ql & 7
        b0, b1, b2 = fine[3 * g], fine[3 * g + 1], fine[3 * g + 2]
        part = [
            f"({b0} & 0x07070707u)",
            f"(({b0} >> 3u) & 0x07070707u)",
            f"({b1} & 0x07070707u)",
            f"(({b1} >> 3u) & 0x07070707u)",
            f"({b2} & 0x07070707u)",
            f"(({b2} >> 3u) & 0x07070707u)",
            f"((({b0} >> 6u) & 0x03030303u) | (({b1} >> 4u) & 0x04040404u))",
            f"((({b1} >> 7u) & 0x01010101u) | (({b2} >> 5u) & 0x06060606u))",
        ][sl]
    return (
        body + f"const unsigned d = (({value}) * {s['SC']}u) + {part} * {s['DELTA']}u;"
    )


def _store_source(code: str, name: str) -> str:
    out = [
        f"__device__ __forceinline__ void {name}(int h, unsigned pv, uint4 c, "
        "const unsigned* e, __half* o) {",
        "  if (h == 0) {",
    ]
    for hh in range(2):
        if hh:
            out.append("  } else {")
        for ql in range(8 * hh, 8 * hh + 8):
            f, i = (ql >> 2) - 2 * hh, 4 * (ql & 3)
            out.append(f"    {{ {_quad(code, ql)} tq_put(o + {f} * TQ_AP + {i}, d); }}")
    out.append("  }")
    out.append("}")
    return "\n".join(out)


_HEADER = r"""
#include <cuda_fp16.h>
constexpr int TQ_AP = 72;
__device__ __forceinline__ unsigned tq_smem(const void* p) {
  return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void tq_cp16(void* dst, const void* src, bool read) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(tq_smem(dst)), "l"(src),
               "r"(read ? 16 : 0));
}
__device__ __forceinline__ void tq_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void tq_wait0() { asm volatile("cp.async.wait_group 0;\n" ::); }
__device__ __forceinline__ void tq_ldm4(unsigned (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(tq_smem(p)));
}
__device__ __forceinline__ void tq_mma(float (&d)[4], const unsigned (&a)[4], unsigned b0,
                                       unsigned b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
      "{%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void tq_put(__half* o, unsigned d) {
  const unsigned lo = __byte_perm(d, 0x64646464u, 0x4140u);
  const unsigned hi = __byte_perm(d, 0x64646464u, 0x4342u);
  const __half2 k = __halves2half2(__ushort_as_half(0x6400), __ushort_as_half(0x6400));
  const __half2 a = __hsub2(*reinterpret_cast<const __half2*>(&lo), k);
  const __half2 b = __hsub2(*reinterpret_cast<const __half2*>(&hi), k);
  uint2 v;
  v.x = *reinterpret_cast<const unsigned*>(&a);
  v.y = *reinterpret_cast<const unsigned*>(&b);
  *reinterpret_cast<uint2*>(o) = v;
}
"""

_LOOP = r"""
struct TqWords {
  uint4 c;
  unsigned pv;
  unsigned e[8];
};

template <int W>
__device__ __forceinline__ TqWords tq_fetch(const uint4* tp, int dg, int stride) {
  constexpr int NB = W / 4 - 4;
  TqWords q;
  q.c = tp[dg * stride];
  if constexpr (NB > 0) {
    const int last = dg == 0 ? 4 * NB - 1 : NB * dg - 1;
    q.pv = reinterpret_cast<const unsigned*>(tp + (4 + (last >> 2)) * stride)[last & 3];
  } else {
    q.pv = tp[((dg + 3) & 3) * stride].w;
  }
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int j = NB * dg + i;
    q.e[i] = i < NB ? reinterpret_cast<const unsigned*>(tp + (4 + (j >> 2)) * stride)[j & 3] : 0u;
  }
  return q;
}

template <int K, int W, int S>
__device__ __forceinline__ void tq_mainloop(float (&acc)[4][4][4], const unsigned* w,
                                            const __half* x, int m0, int mv, int n0,
                                            unsigned char* smem) {
  constexpr int BM = 128, BN = 128, BK = 64, KT = K / BK, W4 = W / 4;
  constexpr int FULL = K / 512, TAIL = (K % 512) / 16;
  __half (*sa)[BM][TQ_AP] = reinterpret_cast<__half (*)[BM][TQ_AP]>(smem);
  __half (*sb)[BN][TQ_AP] = reinterpret_cast<__half (*)[BN][TQ_AP]>(smem + 2 * BM * TQ_AP * 2);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp >> 2, wn = warp & 3;
  const int hh = tid & 1, dg = (tid >> 1) & 3, dtc = (tid >> 3) & 3, dtr = tid >> 5;
  const uint4* wb = reinterpret_cast<const uint4*>(w) + size_t(n0 / 16 + dtr) * (K / 16) * W4;
  auto fetch = [&](int t) {
    const int C = t * (BK / 16) + dtc, g = C >> 5;
    return tq_fetch<W>(wb + g * (W4 * 32) + (C & 31), dg, g < FULL ? 32 : TAIL);
  };
  auto decode = [&](int s, const TqWords& q) {
    __half* o = &sb[s][16 * dtr + 4 * dg + 2 * hh][16 * dtc];
    if constexpr (S) {
      tq_store_s(hh, q.pv, q.c, q.e, o);
    } else {
      tq_store(hh, q.pv, q.c, q.e, o);
    }
  };
  auto load_rows = [&](int t) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int e = tid + i * 256, r = e >> 3, cc = e & 7;
      const bool ok = r < mv;
      tq_cp16(&sa[t & 1][r][8 * cc], x + size_t(m0 + (ok ? r : 0)) * K + t * BK + 8 * cc, ok);
    }
  };
  #pragma unroll
  for (int i = 0; i < 4; ++i)
    #pragma unroll
    for (int j = 0; j < 4; ++j)
      #pragma unroll
      for (int v = 0; v < 4; ++v) acc[i][j][v] = 0.0f;
  load_rows(0);
  tq_commit();
  TqWords next = fetch(0);
  decode(0, next);
  if (KT > 1) next = fetch(1);
  for (int t = 0; t < KT; ++t) {
    tq_wait0();
    __syncthreads();
    if (t + 1 < KT) {
      load_rows(t + 1);
      decode((t + 1) & 1, next);
      if (t + 2 < KT) next = fetch(t + 2);
    }
    tq_commit();
    const int s = t & 1;
    #pragma unroll
    for (int kk = 0; kk < BK / 16; ++kk) {
      unsigned bf[2][4];
      #pragma unroll
      for (int p = 0; p < 2; ++p)
        tq_ldm4(bf[p], &sb[s][wn * 32 + p * 16 + (lane & 7) + ((lane >> 4) << 3)][kk * 16 + ((lane >> 3) & 1) * 8]);
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        unsigned a[4];
        tq_ldm4(a, &sa[s][wm * 64 + i * 16 + (lane & 15)][kk * 16 + (lane >> 4) * 8]);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
          tq_mma(acc[i][2 * p], a, bf[p][0], bf[p][1]);
          tq_mma(acc[i][2 * p + 1], a, bf[p][2], bf[p][3]);
        }
      }
    }
  }
  __syncthreads();
}

template <int N, int XS>
__device__ __forceinline__ void tq_epilogue(const float (&acc)[4][4][4], const float* xsum,
                                            const float* rs, const unsigned* osign, float centre,
                                            const float* wts, const unsigned* order, int m0,
                                            int mv, int n0, __nv_bfloat16* y,
                                            unsigned char* smem) {
  constexpr int BM = 128, CP = 132;
  float (*cs)[CP] = reinterpret_cast<float (*)[CP]>(smem);
  float* xsr = reinterpret_cast<float*>(smem + 2 * 2 * BM * TQ_AP * 2);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp >> 2, wn = warp & 3;
  if (tid < BM) {
    float t = 0.0f;
    if (tid < mv) {
      const float* xp = xsum + size_t(m0 + tid) * XS;
      for (int bb = 0; bb < XS; ++bb) t += xp[bb];
    }
    xsr[tid] = t * centre;
  }
  __syncthreads();
  const int g = lane >> 2, q4 = lane & 3;
  #pragma unroll
  for (int i = 0; i < 4; ++i)
    #pragma unroll
    for (int j = 0; j < 4; ++j)
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r = wm * 64 + i * 16 + g + 8 * h, c = wn * 32 + j * 8 + 2 * q4;
        cs[r][c] = (acc[i][j][2 * h] - xsr[r]) * rs[n0 + c];
        cs[r][c + 1] = (acc[i][j][2 * h + 1] - xsr[r]) * rs[n0 + c + 1];
      }
  __syncthreads();
  const unsigned sbits = (osign[(n0 >> 5) + (lane >> 3)] >> ((4 * lane) & 31)) & 15u;
  for (int rr = 0; rr < BM / 8; ++rr) {
    const int r = warp * (BM / 8) + rr;
    if (r >= mv) break;
    const float4 v4 = *reinterpret_cast<const float4*>(&cs[r][4 * lane]);
    float z[4] = {v4.x, v4.y, v4.z, v4.w};
    float a, c;
    a = z[0]; c = z[1]; z[0] = a + c; z[1] = a - c;
    a = z[2]; c = z[3]; z[2] = a + c; z[3] = a - c;
    a = z[0]; c = z[2]; z[0] = a + c; z[2] = a - c;
    a = z[1]; c = z[3]; z[1] = a + c; z[3] = a - c;
    #pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
      const bool up = (lane & s) != 0;
      #pragma unroll
      for (int k2 = 0; k2 < 4; ++k2) {
        const float t2 = __shfl_xor_sync(0xffffffffu, z[k2], s);
        z[k2] = up ? t2 - z[k2] : z[k2] + t2;
      }
    }
    const float wgt = wts == nullptr ? 1.0f : wts[order[m0 + r]];
    #pragma unroll
    for (int k2 = 0; k2 < 4; ++k2) z[k2] = (((sbits >> k2) & 1u) ? -z[k2] : z[k2]) * wgt;
    __nv_bfloat162 o[2] = {__floats2bfloat162_rn(z[0], z[1]), __floats2bfloat162_rn(z[2], z[3])};
    *reinterpret_cast<uint2*>(y + size_t(m0 + r) * N + n0 + 4 * lane) = *reinterpret_cast<const uint2*>(o);
  }
}
"""

_ROTATE = r"""
  constexpr int T = ROT / 16, SMALL = ROT < 512, G = SMALL ? 1 : ROT / 512, NBK = K / ROT;
  constexpr int XS = SMALL ? NBK : K / 512;
  __shared__ float xs[SMALL ? 1 : ROT];
  __shared__ float csum[(T + 31) / 32][G];
  const int lane = threadIdx.x & 31, sg = threadIdx.x >> 5;
  const int rows = GATHER ? int(order_shape[0]) : int(x_shape[0]);
  int m, b, tid;
  bool valid = true;
  if constexpr (SMALL) {
    const size_t unit = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) / T;
    valid = unit < size_t(rows) * NBK;
    m = valid ? int(unit / NBK) : 0;
    b = valid ? int(unit % NBK) : 0;
    tid = threadIdx.x % T;
  } else {
    m = blockIdx.x;
    b = blockIdx.y;
    tid = threadIdx.x;
  }
  const int rb = b * ROT;
  float v[16];
  if constexpr (ACT == 0) {
    const int src = GATHER ? int(order[m]) / TOPK1 : m;
    const uint4* xp = reinterpret_cast<const uint4*>(x + size_t(src) * K + rb + tid * 16);
    const uint4 p0 = xp[0], p1 = xp[1];
    const unsigned pw[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      v[2 * j] = __uint_as_float(pw[j] << 16);
      v[2 * j + 1] = __uint_as_float(pw[j] & 0xFFFF0000u);
    }
  } else {
    const __nv_bfloat16* gp = x + size_t(m) * (2 * K) + rb + tid * 16;
    const float wgt = WEIGHTED ? wts[order[m]] : 1.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
      float g = __bfloat162float(gp[j]), u = __bfloat162float(gp[K + j]);
      if (ACT == 2) {
        g = fminf(g, lim[0]);
        u = fminf(fmaxf(u, -lim[0]), lim[0]);
      }
      const float h = g / (1.0f + expf(-g)) * u;
      v[j] = WEIGHTED ? __bfloat162float(__float2bfloat16(h * wgt)) : h;
    }
  }
  const unsigned* sp = PER_EXPERT ? isign + size_t(flat[order[m]]) * (K / 32) : isign;
  const unsigned sbits = (sp[(rb + tid * 16) >> 5] >> ((tid & 1) * 16)) & 0xFFFFu;
  #pragma unroll
  for (int j = 0; j < 16; ++j) v[j] = ((sbits >> j) & 1u) ? -v[j] : v[j];
  #pragma unroll
  for (int h = 1; h < 16; h <<= 1) {
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      if ((i & h) == 0) {
        const float a = v[i], c = v[i + h];
        v[i] = a + c;
        v[i + h] = a - c;
      }
    }
  }
  #pragma unroll
  for (int s = 1; s < (SMALL ? T : 32); s <<= 1) {
    const bool up = (lane & s) != 0;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
      const float t = __shfl_xor_sync(0xffffffffu, v[j], s);
      v[j] = up ? t - v[j] : v[j] + t;
    }
  }
  __half* ym = y + size_t(m) * K + rb;
  if constexpr (SMALL) {
    float t = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
      const __half hv = __float2half_rn(v[j] * SCALE);
      if (valid) ym[tid * 16 + j] = hv;
      t += __half2float(hv);
    }
    #pragma unroll
    for (int s = T / 2; s > 0; s >>= 1) t += __shfl_xor_sync(0xffffffffu, t, s);
    if (valid && tid == 0) xsum[size_t(m) * XS + b] = t;
    return;
  }
  #pragma unroll
  for (int j = 0; j < 16; ++j) xs[tid * 16 + j] = v[j];
  __syncthreads();
  float gs[G];
  #pragma unroll
  for (int g = 0; g < G; ++g) gs[g] = 0.0f;
  for (int p = tid; p < 512; p += T) {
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
      const __half hv = __float2half_rn(o[g] * SCALE);
      ym[g * 512 + p] = hv;
      gs[g] += __half2float(hv);
    }
  }
  #pragma unroll
  for (int g = 0; g < G; ++g) {
    float t = gs[g];
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) t += __shfl_xor_sync(0xffffffffu, t, s);
    if (lane == 0) csum[sg][g] = t;
  }
  __syncthreads();
  if (tid < G) {
    float t = 0.0f;
    for (int q = 0; q < T / 32; ++q) t += csum[q][tid];
    xsum[size_t(m) * XS + b * G + tid] = t;
  }
"""

_GEMM = r"""
  extern __shared__ __align__(16) unsigned char smem[];
  const int M = x_shape[0];
  const int nb = gridDim.x, mb = gridDim.y, id = blockIdx.y * nb + blockIdx.x;
  const int first = id / (8 * nb) * 8, span = mb - first < 8 ? mb - first : 8;
  const int m0 = (first + id % (8 * nb) % span) * 128;
  const int n0 = (id % (8 * nb) / span) * 128;
  const int mv = M - m0 < 128 ? M - m0 : 128;
  float acc[4][4][4];
  tq_mainloop<K, W, 0>(acc, w, x, m0, mv, n0, smem);
  tq_epilogue<N, XS>(acc, xsum, rs, osign, CENTRE, nullptr, nullptr, m0, mv, n0, y, smem);
"""

_EXPERT_GEMM = r"""
  extern __shared__ __align__(16) unsigned char smem[];
  const uint4 tt = reinterpret_cast<const uint4*>(tiles)[blockIdx.y];
  const int mv = int(tt.z);
  if (mv == 0) return;
  const int ex = int(tt.x), m0 = int(tt.y), n0 = blockIdx.x * 128;
  const float* weight = WEIGHT ? wts : nullptr;
  float acc[4][4][4];
  if (HAS_SH && ex == NE) {
    tq_mainloop<K, WS, 1>(acc, wsh, x, m0, mv, n0, smem);
    tq_epilogue<N, XS>(acc, xsum, rssh, ossh, CENTRE_S, weight, order, m0, mv, n0, y, smem);
  } else {
    tq_mainloop<K, W, 0>(acc, w + size_t(ex) * (size_t(N) * K * W / 256), x, m0, mv, n0, smem);
    tq_epilogue<N, XS>(acc, xsum, rs + size_t(ex) * N, os + size_t(ex) * (N / 32), CENTRE,
                      weight, order, m0, mv, n0, y, smem);
  }
"""

_PLAN = r"""
  const unsigned P = sizes[0], TMAX = sizes[1];
  __shared__ unsigned scan[1024];
  const unsigned tid = threadIdx.x;
  const int e = int(tid);
  unsigned lo = 0, cnt = 0;
  if (e <= NE) {
    unsigned a = 0, b = P;
    while (a < b) {
      const unsigned mid = (a + b) >> 1;
      if (int(flat[order[mid]]) < e) a = mid + 1; else b = mid;
    }
    lo = a;
    unsigned a2 = a, b2 = P;
    while (a2 < b2) {
      const unsigned mid = (a2 + b2) >> 1;
      if (int(flat[order[mid]]) <= e) a2 = mid + 1; else b2 = mid;
    }
    cnt = a2 - a;
  }
  const unsigned n = (cnt + 127) / 128;
  scan[tid] = n;
  __syncthreads();
  for (unsigned d = 1; d < 1024; d <<= 1) {
    const unsigned v = tid >= d ? scan[tid - d] : 0u;
    __syncthreads();
    scan[tid] += v;
    __syncthreads();
  }
  const unsigned off = scan[tid] - n, total = scan[1023];
  for (unsigned j = 0; j < n; ++j) {
    const unsigned t = off + j;
    tiles[4 * t] = unsigned(e);
    tiles[4 * t + 1] = lo + j * 128;
    tiles[4 * t + 2] = min(128u, cnt - j * 128);
    tiles[4 * t + 3] = 0u;
  }
  for (unsigned t = total + tid; t < TMAX; t += 1024) {
    tiles[4 * t] = tiles[4 * t + 1] = tiles[4 * t + 2] = tiles[4 * t + 3] = 0u;
  }
  for (unsigned p = tid; p < P; p += 1024) inv[order[p]] = p;
"""

_COMBINE = r"""
  const size_t i = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
  if (i >= size_t(inv_shape[0]) / TOPK1 * N) return;
  const size_t t = i / N, j = i % N;
  float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (RES) {
    #pragma unroll
    for (int q = 0; q < 4; ++q) a[q] = __bfloat162float(res[i + q]);
  }
  #pragma unroll
  for (int k = 0; k < TOPK1; ++k) {
    const __nv_bfloat16* c = y + size_t(inv[t * TOPK1 + k]) * N + j;
    #pragma unroll
    for (int q = 0; q < 4; ++q) a[q] += __bfloat162float(c[q]);
  }
  #pragma unroll
  for (int q = 0; q < 4; ++q) out[i + q] = __float2bfloat16(a[q]);
"""
_GEMM_SHARED = 2 * (128 + 128) * 72 * 2 + 128 * 4

_KERNELS: dict = {}


def _activation_source(activation: tuple) -> str:
    if activation == ("silu",):
        body = "return g / (1.0f + expf(-g)) * u;"
    elif len(activation) == 2 and activation[0] == "silu":
        (limit,) = [f"{float(v)!r}f" for v in activation[1:]]
        body = (
            f"const float gc = fminf(g, {limit}), "
            f"uc = fminf(fmaxf(u, -{limit}), {limit}); "
            "return gc / (1.0f + expf(-gc)) * uc;"
        )
    elif len(activation) == 3 and activation[0] == "situ":
        beta, linear = [f"{float(v)!r}f" for v in activation[1:]]
        body = (
            f"return {beta} * tanhf(g / {beta}) / (1.0f + expf(-g)) "
            f"* ({linear} * tanhf(u / {linear}));"
        )
    else:
        raise ValueError(f"oQh trellis experts do not support activation {activation!r}")
    return (
        "__device__ __forceinline__ float tq_activation(float g, float u) { "
        f"{body} "
        "}"
    )


def _rotate_kernel(rot: int, activation: tuple | None = None):
    key = ("rotate", rot) if activation is None else ("rotate", rot, activation)
    if key not in _KERNELS:
        scale = repr(float(np.float32(1.0 / np.sqrt(rot))))
        source = _ROTATE.replace("SCALE", f"{scale}f")
        header = _HEADER
        name = f"tq_rotate_{rot}"
        if activation is not None:
            tag = "_".join(
                str(value).replace(".", "p").replace("-", "m")
                for value in activation
            )
            source = source.replace(
                "const float h = g / (1.0f + expf(-g)) * u;",
                "const float h = tq_activation(g, u);",
            )
            header += _activation_source(activation)
            name = f"tq_rotate_{rot}_{tag}"
        _KERNELS[key] = mx.fast.cuda_kernel(
            name=name,
            input_names=["x", "isign", "order", "flat", "wts", "lim"],
            output_names=["y", "xsum"],
            source=source,
            header=header,
        )
    return _KERNELS[key]


def _gemm_kernel(code: str, shared_code: str | None = None):
    key = ("gemm", code, shared_code)
    if key not in _KERNELS:
        header = _HEADER + _store_source(code, "tq_store")
        header += _store_source(shared_code or code, "tq_store_s") + _LOOP
        if shared_code is None:
            inputs, source = ["w", "x", "xsum", "rs", "osign"], _GEMM
        else:
            inputs = ["w", "wsh", "x", "xsum", "rs", "rssh", "os", "ossh", "tiles"]
            inputs += ["order", "wts"]
            source = _EXPERT_GEMM.replace("CENTRE_S", f"{CENTRE[shared_code]!r}f")
        _KERNELS[key] = mx.fast.cuda_kernel(
            name=f"tq_gemm_{code}_{shared_code or 'dense'}",
            input_names=inputs,
            output_names=["y"],
            source=source.replace("CENTRE", f"{CENTRE[code]!r}f"),
            header=header,
            shared_memory=_GEMM_SHARED,
        )
    return _KERNELS[key]


def _small_kernel(name: str, inputs: list[str], outputs: list[str], source: str):
    if name not in _KERNELS:
        _KERNELS[name] = mx.fast.cuda_kernel(
            name=name, input_names=inputs, output_names=outputs, source=source
        )
    return _KERNELS[name]


def _sums(k: int, rot: int) -> int:
    return k // min(rot, 512)


def _rotate_rows(
    x, isign, k, rot, rows, extra, template, activation: tuple | None = None
):
    if rot < 512:
        threads = rows * (k // rot) * (rot // 16)
        grid, group = (-(-threads // 256) * 256, 1, 1), (256, 1, 1)
    else:
        grid, group = (rows * (rot // 16), k // rot, 1), (rot // 16, 1, 1)
    kernel = (
        _rotate_kernel(rot)
        if activation is None
        else _rotate_kernel(rot, activation)
    )
    return kernel(
        inputs=[x, isign, *extra],
        template=[("K", k), ("ROT", rot), *template],
        grid=grid,
        threadgroup=group,
        output_shapes=[(rows, k), (rows * _sums(k, rot),)],
        output_dtypes=[mx.float16, mx.float32],
    )


def rotate(x: mx.array, isign: mx.array, rot: int) -> tuple[mx.array, mx.array]:
    """(x~ fp16 [M, K], its float32 sums [M, K / min(rot, 512)] over blocks of
    512 columns or of ``rot``) of bf16 rows x [M, K] for sign bits ``isign``
    [K / 32] and rotation blocks of ``rot``."""
    m, k = x.shape
    one = mx.zeros((1,), mx.uint32)
    flags = [("GATHER", 0), ("TOPK1", 1), ("ACT", 0), ("WEIGHTED", 0)]
    return _rotate_rows(
        x,
        isign,
        k,
        rot,
        m,
        [one, one, one.astype(mx.float32), one.astype(mx.float32)],
        [*flags, ("PER_EXPERT", 0)],
    )


def _format(prefix: str, words, isign, osign) -> tuple[str, int, int, int]:
    n, k = int(words.shape[-2]), int(isign.shape[-2] * isign.shape[-1]) * 32
    rot_in = int(isign.shape[-1]) * 32
    code = _CODE_BY_WORDS.get(int(words.shape[-1]) * 256 // k)
    if (
        code is None
        or int(osign.shape[-1]) * 32 != ROT_OUT
        or rot_in not in _ROT_IN
        or k % rot_in
        or n % ROT_OUT
    ):
        raise ValueError(
            f"oQh trellis tensor {prefix}: {words.shape[-1]} words a row of {k} inputs "
            f"with rotations {rot_in} / {int(osign.shape[-1]) * 32} is not supported "
            f"(codes {sorted(SPEC)}, input rotation {_ROT_IN}, output rotation "
            f"{ROT_OUT})"
        )
    return code, n, k, rot_in


def _parts(weights: dict[str, mx.array], prefix: str) -> list[mx.array]:
    missing = [p for p in _PARTS if f"{prefix}.{p}" not in weights]
    if missing:
        raise ValueError(f"oQh trellis tensor {prefix} lacks {', '.join(missing)}")
    return [weights[f"{prefix}.{p}"] for p in _PARTS]


def _sign_bytes(signs: mx.array) -> bytes:
    # mlx: numpy moves the whole buffer that an array views to managed memory.
    return np.asarray(signs + 0).tobytes()


class Matrix:
    """``x @ W.T`` for a trellis-coded matrix ``<prefix>.tq_*``, bf16 in and out.

    Readers of one input with equal input signs share its rotation: pass the
    result of ``rotated`` to each.
    """

    def __init__(self, weights: dict[str, mx.array], prefix: str):
        words, rscale, isign, osign = _parts(weights, prefix)
        self.code, self.n, self.k, self.rot_in = _format(prefix, words, isign, osign)
        self.words = words
        self.rs = rscale.astype(mx.float32) * (1.0 / np.sqrt(ROT_OUT))
        self.isign = isign.reshape(-1)
        self.osign = osign.reshape(-1)
        self.key = (self.rot_in, _sign_bytes(self.isign))

    def parameters(self) -> list[mx.array]:
        return [self.words, self.rs, self.isign, self.osign]

    def rotated(self, x: mx.array) -> tuple:
        """x in this matrix's input basis, for every reader with its signs."""
        flat = x.reshape(-1, x.shape[-1]).astype(mx.bfloat16)
        return (self.key, *rotate(flat, self.isign, self.rot_in))

    def __call__(self, x: mx.array, rotated: tuple | None = None) -> mx.array:
        if rotated is None or rotated[0] != self.key:
            rotated = self.rotated(x)
        _, xr, xs = rotated
        rows = xr.shape[0]
        y = _gemm_kernel(self.code)(
            inputs=[self.words, xr, xs, self.rs, self.osign],
            template=[
                ("N", self.n),
                ("K", self.k),
                ("W", SPEC[self.code]["W"]),
                ("XS", _sums(self.k, self.rot_in)),
            ],
            grid=(self.n // 128 * 256, -(-rows // 128), 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(rows, self.n)],
            output_dtypes=[mx.bfloat16],
        )[0]
        return y.reshape(*x.shape[:-1], self.n)

    def dense(self) -> mx.array:
        """The bf16 weight [N, K] in the input's own basis: this matrix applied
        to the unit rows, so each weight rounds once from the product's sums."""
        rows = []
        for start in range(0, self.k, _UNPACK_ROWS):
            count = min(_UNPACK_ROWS, self.k - start)
            unit = mx.eye(count, self.k, start, dtype=mx.bfloat16)
            rows.append(self(unit))
            mx.eval(rows[-1])
        return mx.contiguous(mx.concatenate(rows).T)


class Experts:
    """One projection of every routed expert, trellis-coded and stacked:
    ``<prefix>.tq_*`` with words [E, N, K * W / 256], row scales [E, N],
    output signs [E, N / 128, 4] and input signs shared [K / rot, rot / 32] or
    one set an expert [E, K / rot, rot / 32]."""

    def __init__(self, weights: dict[str, mx.array], prefix: str):
        words, rscale, isign, osign = _parts(weights, prefix)
        self.code, self.n, self.k, self.rot_in = _format(prefix, words, isign, osign)
        self.count = int(words.shape[0])
        self.words = words
        self.rs = rscale.astype(mx.float32) * (1.0 / np.sqrt(ROT_OUT))
        self.osign = osign.reshape(self.count, -1)
        self.isign = isign.reshape(self.count if isign.ndim == 3 else 1, -1)

    def parameters(self) -> list[mx.array]:
        return [self.words, self.rs, self.isign, self.osign]


def load_experts(weights: dict[str, mx.array], prefix: str) -> Experts | None:
    """The trellis bank ``<prefix>``, None when its experts are not trellis-coded."""
    return Experts(weights, prefix) if is_trellis(weights, prefix) else None


class Routed:
    """The routed experts of one MoE block on trellis banks, as the host runs
    them for a prefill chunk.

    ``gate_up`` holds the gate rows and then the up rows of each expert and
    reads the block's input, ``down`` reads silu(gate) * up. Each route's
    rows are rotated once with the input signs of ``gate_up``; the activation
    is float32 until it is rotated for ``down`` with that expert's signs.
    ``limit`` clamps the gate from above and the up rows on both sides before
    the activation. A route's weight multiplies its ``down`` output before it
    rounds, or with ``weight_input`` the activation, rounded to bf16 before it
    is rotated. ``shared`` (gate_up, down) is one more expert that every token
    takes, in the same launches; its gate_up must read the input with the
    routed experts' signs.
    ``activation``, when provided, is compiled from the host descriptor instead
    of the default silu.

    A call on rows x [m, hidden] and their experts [m, k] returns (y, inverse):
    y [m * kk, hidden] bf16 holds the routes sorted by expert, kk = k plus one
    for the shared expert, route (t, j) at row inverse[t * kk + j]. The route
    weights ``weights`` [m, k] and ``shared_weight`` [m] are 1 when left out.
    """

    def __init__(
        self,
        gate_up: Experts,
        down: Experts,
        *,
        activation: tuple | None = None,
        limit: float | None = None,
        weight_input: bool = False,
        shared: tuple[Matrix, Matrix] | None = None,
    ):
        hidden, inner = gate_up.k, down.k
        if (
            gate_up.count != down.count
            or gate_up.n != 2 * inner
            or down.n != hidden
            or gate_up.isign.shape[0] != 1
            or gate_up.count >= 1024
        ):
            raise ValueError(
                f"oQh trellis experts: gate_up {gate_up.count} x [{gate_up.n}, "
                f"{gate_up.k}] and down {down.count} x [{down.n}, {down.k}] do not "
                "form one MoE block of fewer than 1024 experts with one input "
                "rotation for gate_up"
            )
        if activation is not None and limit is not None:
            raise ValueError("oQh trellis experts accept activation or limit, not both")
        if activation is not None:
            _activation_source(activation)
        self.gate_up, self.down = gate_up, down
        self.limit, self.weight_input, self.shared = limit, weight_input, shared
        self.activation = activation
        down_signs = mx.broadcast_to(down.isign, (down.count, inner // 32))
        if shared is not None:
            sgu, sdn = shared
            if (
                (sgu.n, sgu.k, sdn.n, sdn.k) != (gate_up.n, hidden, hidden, inner)
                or sgu.key != (gate_up.rot_in, _sign_bytes(gate_up.isign))
                or sdn.rot_in != down.rot_in
            ):
                raise ValueError(
                    "oQh trellis shared expert: its projections must have the routed "
                    "experts' shapes and rotation blocks, and its gate_up the routed "
                    "experts' input signs"
                )
            down_signs = mx.concatenate([down_signs, sdn.isign[None]])
        self.down_signs = mx.contiguous(down_signs)
        self.lim = mx.array([0.0 if limit is None else limit], mx.float32)

    def parameters(self) -> list[mx.array]:
        own = [*self.gate_up.parameters(), *self.down.parameters(), self.down_signs]
        if self.shared is not None:
            own += [a for m in self.shared for a in m.parameters()]
        return own + [self.lim]

    def _gemm(self, bank: Experts, other, x, xs, tiles, order, wts, weighted):
        sh = bank if other is None else other
        return _gemm_kernel(bank.code, sh.code)(
            inputs=[bank.words, sh.words, x, xs, bank.rs, sh.rs, bank.osign, sh.osign]
            + [tiles, order, wts],
            template=[
                ("N", bank.n),
                ("K", bank.k),
                ("W", SPEC[bank.code]["W"]),
                ("WS", SPEC[sh.code]["W"]),
                ("XS", _sums(bank.k, bank.rot_in)),
                ("NE", bank.count),
                ("HAS_SH", other is not None),
                ("WEIGHT", weighted),
            ],
            grid=(bank.n // 128 * 256, tiles.size // 4, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(order.size, bank.n)],
            output_dtypes=[mx.bfloat16],
        )[0]

    def __call__(
        self,
        x: mx.array,
        experts: mx.array,
        weights: mx.array | None = None,
        shared_weight: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        m, k = experts.shape
        hidden, inner = self.gate_up.k, self.down.k
        count, sh = self.gate_up.count, self.shared
        flat = experts.astype(mx.uint32)
        weighted = weights is not None or shared_weight is not None
        wts = mx.zeros((1, 1), mx.float32)
        if weighted:
            ones = mx.ones((m, k), mx.float32)
            wts = ones if weights is None else weights.astype(mx.float32)
        if sh is not None:
            flat = mx.concatenate([flat, mx.full((m, 1), count, mx.uint32)], axis=1)
            if weighted:
                extra = (
                    mx.ones((m,), mx.float32)
                    if shared_weight is None
                    else shared_weight
                )
                wts = mx.concatenate([wts, extra.astype(mx.float32)[:, None]], axis=1)
        kk = flat.shape[1]
        flat = flat.reshape(-1)
        wts = wts.reshape(-1)
        order = mx.argsort(flat).astype(mx.uint32)
        p = m * kk
        tmax = -(-p // 128) + count + 1
        tiles, inverse = _small_kernel(
            "tq_plan", ["order", "flat", "sizes"], ["tiles", "inv"], _PLAN
        )(
            inputs=[order, flat, mx.array([p, tmax], mx.uint32)],
            template=[("NE", count)],
            grid=(1024, 1, 1),
            threadgroup=(1024, 1, 1),
            output_shapes=[(tmax * 4,), (p,)],
            output_dtypes=[mx.uint32, mx.uint32],
        )
        nothing = mx.zeros((1,), mx.float32)
        xr, xs = _rotate_rows(
            x.astype(mx.bfloat16),
            self.gate_up.isign,
            hidden,
            self.gate_up.rot_in,
            p,
            [order, flat, nothing, nothing],
            [("GATHER", 1), ("TOPK1", kk), ("ACT", 0), ("WEIGHTED", 0)]
            + [("PER_EXPERT", 0)],
        )
        gu = self._gemm(
            self.gate_up,
            None if sh is None else sh[0],
            xr,
            xs,
            tiles,
            order,
            nothing,
            False,
        )
        hr, hs = _rotate_rows(
            gu,
            self.down_signs,
            inner,
            self.down.rot_in,
            p,
            [order, flat, wts, self.lim],
            [
                ("GATHER", 0),
                ("TOPK1", kk),
                ("ACT", 1 if self.limit is None else 2),
                ("WEIGHTED", self.weight_input and weighted),
                ("PER_EXPERT", 1),
            ],
            activation=self.activation,
        )
        epilogue = weighted and not self.weight_input
        y = self._gemm(
            self.down,
            None if sh is None else sh[1],
            hr,
            hs,
            tiles,
            order,
            wts,
            epilogue,
        )
        return y, inverse


def combine(
    y: mx.array, inverse: mx.array, per_token: int, residual: mx.array | None = None
) -> mx.array:
    """Each token's ``per_token`` routes of ``Routed`` added in float32 to
    ``residual`` and rounded once: [m, hidden] bf16."""
    m, n = inverse.size // per_token, y.shape[-1]
    res = mx.zeros((1,), mx.bfloat16) if residual is None else residual
    return _small_kernel("tq_combine", ["y", "inv", "res"], ["out"], _COMBINE)(
        inputs=[y, inverse, res.astype(mx.bfloat16)],
        template=[("N", n), ("TOPK1", per_token), ("RES", residual is not None)],
        grid=(-(-(m * n // 4) // 256) * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(m, n)],
        output_dtypes=[mx.bfloat16],
    )[0]
