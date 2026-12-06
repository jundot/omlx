# SPDX-License-Identifier: MIT
"""M5 tensor-unit (NAX) decode and verify kernels for DeepSeek V4.1.

On M5+ GPUs (is_nax_available()), the 8-vector simdgroup_matrix kernels in
decode_layer.py and decode_moe.py leave most of the tensor-unit throughput on
the table and split 9..16-row verify batches into two column tiles. The NAX
matmul2d 16x32x16 kernels below process up to MAX_ROWS (16) rows per tile with
one weight pass per call.

Numerics and batch invariance:
- Inputs are act_quant FP8-in-bf16 activations (or plain bf16 for the indexer
  weight projection and LM head), exact in bfloat16_t.
- Affine codes (2..8 bits) are integers in 0..255, also exact in bfloat16_t;
  each quant group runs part = A @ Q^T in FP32 and folds scale * part + bias *
  sum(x) in FP32, matching aff8_rows / aff_mma8 without rounding dequantized
  weights to bf16.
- MXFP8 codes (E4M3, 3 mantissa bits) are exact in bfloat16_t; each 32-element
  group runs part = A @ W^T in FP32 and multiplies by the power-of-two e8m0
  scale.
- The K split S depends on the matrix shape and the GPU, never on NB, so every
  row gets identical bits at NB = 1 and inside any multi-row decode or verify batch.
"""

from functools import cache

import mlx.core as mx

from omlx.custom_kernels.nax import is_nax_available
from omlx.custom_kernels.nax_skinny_qmm import split as _nax_split
from omlx.custom_kernels.nax_tiles import NAX_TILE_HEADER

from .packed_attention import _READ

MAX_ROWS = 16
ATTN_BLOCK_KEYS = 128
MXFP8 = ("mxfp8", 8, 32)

ACT_QUANT_HEADER = r"""
constant float FP4_VALUES[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                                 -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
inline float e8m0(uchar s) { return s == 0 ? 0x1p-127f : as_type<float>(uint(s) << 23); }
inline float e4m3(uint code) {
    const uint a = code & 127u, e = a >> 3, m = a & 7u;
    const float v = e == 0 ? float(m) * 0x1p-9f : as_type<float>(((e + 120u) << 23) | (m << 20));
    return (code & 128u) ? -v : v;
}
// act_quant scale for an amax already floored at 1e-4 (kernel.py fast_round_scale).
inline float act_scale(float amax) {
    const uint b = as_type<uint>(amax * (1.0f / 448.0f));
    const int e = int((b >> 23) & 0xFFu) - 127 + int((b & 0x7FFFFFu) != 0u);
    return as_type<float>(uint(e + 127) << 23);
}
// E4M3FN round-to-nearest-even of a value already clamped to [-448, 448].
inline float round_e4m3(float v) {
    const float a = abs(v);
    const int step_e = max(int((as_type<uint>(a) >> 23) & 0xFFu) - 127 - 3, -9);
    const float step = as_type<float>(uint(step_e + 127) << 23);
    const float q = min(rint(a / step) * step, 448.0f);
    return v < 0.0f ? -q : q;
}
// One act_quant(inplace) element: x / s clamped, cast to fp8, times s, cast to bf16.
inline float act_quant_value(float x, float s) {
    return float(bfloat16_t(round_e4m3(clamp(x / s, -448.0f, 448.0f)) * s));
}
inline void store_aq(device float& dst, float v) { dst = v; }
inline void store_aq(device bfloat16_t& dst, float v) { dst = bfloat16_t(v); }
// Exact FP8 E4M3 / FP4 E2M1 decode via fp16 bit patterns: shifting the code's exponent and
// mantissa bits into an fp16 encoding gives value * 2^-8 (E4M3) or value * 2^-14 (E2M1) for
// normal and subnormal codes alike. Products with act_quant-ed inputs (<= 4 significant bits,
// magnitude >= 2^-31) are exact in fp32 either way, and multiplying the group partial by 2^8 /
// 2^14 before the e8m0 scale is exact (no overflow or underflow at these magnitudes), so the
// per-group partial equals the reference's partial * scale for the same summation order.
// Codes are decoded two at a time: two codes 16 bits apart in a packed word become the two
// fp16 halves of one half2 with the same 32-bit masks and shifts, half the integer work of
// decoding them one by one (decode issue bounds these GEMVs: B=1..8 decode +4..9%).
// v[j] = E2M1 code j (bits 4j..4j+3) of p, times 2^-14.
inline void fp4_decode8(uint p, thread float* v) {
    for (int j = 0; j < 4; ++j) {
        const uint q = p >> (4 * j);
        const float2 f = float2(as_type<half2>(((q & 0x00080008u) << 12) | ((q & 0x00070007u) << 9)));
        v[j] = f.x; v[j + 4] = f.y;
    }
}
// v[j] = E4M3 code j (bits 8j..8j+7) of p, times 2^-8.
inline void fp8_decode4(uint p, thread float* v) {
    const float2 f02 = float2(as_type<half2>(((p & 0x00800080u) << 8) | ((p & 0x007F007Fu) << 7)));
    const uint q = p >> 8;
    const float2 f13 = float2(as_type<half2>(((q & 0x00800080u) << 8) | ((q & 0x007F007Fu) << 7)));
    v[0] = f02.x; v[1] = f13.x; v[2] = f02.y; v[3] = f13.y;
}
"""


def nax_enabled():
    """Whether M5+ NAX tensor-unit decode kernels are available on this GPU."""
    return mx.default_device() == mx.gpu and is_nax_available()


def format_tag(formats):
    """Short identifier for a tuple of (mode, bits, group_size) weight formats."""
    return "_".join(f"{m[0]}{b}g{g}" for m, b, g in formats)


def _k_split(total_n, groups):
    s = min(_nax_split(total_n), 8)
    while s > 1 and s > groups:
        s //= 2
    return s


def format_supported(fmt, n, k):
    """Whether a projection with format fmt fits the NAX kernels."""
    if fmt is None or n % 32 != 0:
        return False
    mode, bits, gs = fmt
    if mode == "mxfp8":
        return gs == 32 and k % 32 == 0
    if mode == "affine":
        return bits in (2, 3, 4, 5, 6, 8) and gs in (32, 64, 128) and k % gs == 0
    return False


_HEADER = NAX_TILE_HEADER + ACT_QUANT_HEADER + r"""
inline void nax_fp8_decode4(uint p, thread bfloat16_t* out) {
    float v[4];
    fp8_decode4(p, v);
    out[0] = bfloat16_t(v[0]); out[1] = bfloat16_t(v[1]);
    out[2] = bfloat16_t(v[2]); out[3] = bfloat16_t(v[3]);
}
// Exact decode of 16 contiguous BITS-bit affine codes (2 * BITS bytes) into bfloat16_t.
template <int BITS>
inline void nax_aff_decode16(const device uchar* p, thread bfloat16_t* out) {
    constexpr uint MASK = (1u << BITS) - 1u;
    if constexpr (BITS == 2) {
        const uint v = *(const device uint*)p;
        OMLX_NAX_UNROLL
        for (int c = 0; c < 16; ++c) out[c] = bfloat16_t(float((v >> (2 * c)) & 3u));
    } else if constexpr (BITS == 6) {
        const device uint* pu = (const device uint*)p;
        const uint wv[3] = {pu[0], pu[1], pu[2]};
        OMLX_NAX_UNROLL
        for (int k = 0; k < 16; ++k) {
            const int bit = 6 * k, wi = bit >> 5, sh = bit & 31;
            uint v = wv[wi] >> sh;
            if (sh + 6 > 32) v |= wv[wi + 1] << (32 - sh);
            out[k] = bfloat16_t(float(v & MASK));
        }
    } else if constexpr (BITS == 5) {
        const device ushort* hp = (const device ushort*)p;
        const uint wv[3] = {
            uint(hp[0]) | (uint(hp[1]) << 16),
            uint(hp[2]) | (uint(hp[3]) << 16),
            uint(hp[4]),
        };
        OMLX_NAX_UNROLL
        for (int k = 0; k < 16; ++k) {
            const int bit = 5 * k, wi = bit >> 5, sh = bit & 31;
            uint v = wv[wi] >> sh;
            if (sh + 5 > 32) v |= wv[wi + 1] << (32 - sh);
            out[k] = bfloat16_t(float(v & MASK));
        }
    } else { // BITS == 3: 6 bytes
        const device ushort* hp = (const device ushort*)p;
        const uint wv[2] = {uint(hp[0]) | (uint(hp[1]) << 16), uint(hp[2])};
        OMLX_NAX_UNROLL
        for (int k = 0; k < 16; ++k) {
            const int bit = 3 * k, wi = bit >> 5, sh = bit & 31;
            uint v = wv[wi] >> sh;
            if (sh + 3 > 32) v |= wv[wi + 1] << (32 - sh);
            out[k] = bfloat16_t(float(v & MASK));
        }
    }
}
// Exact decode of 8 contiguous BITS-bit affine codes (BITS bytes, for GS == 32).
template <int BITS>
inline void nax_aff_decode8(const device uchar* p, thread bfloat16_t* out) {
    constexpr uint MASK = (1u << BITS) - 1u;
    if constexpr (BITS == 8) {
        const device uchar4* p4 = (const device uchar4*)p;
        const uchar4 u0 = p4[0], u1 = p4[1];
        out[0] = bfloat16_t(float(u0[0])); out[1] = bfloat16_t(float(u0[1]));
        out[2] = bfloat16_t(float(u0[2])); out[3] = bfloat16_t(float(u0[3]));
        out[4] = bfloat16_t(float(u1[0])); out[5] = bfloat16_t(float(u1[1]));
        out[6] = bfloat16_t(float(u1[2])); out[7] = bfloat16_t(float(u1[3]));
    } else if constexpr (BITS == 4) {
        const uint v = *(const device uint*)p;
        OMLX_NAX_UNROLL
        for (int c = 0; c < 8; ++c) out[c] = bfloat16_t(float((v >> (4 * c)) & 15u));
    } else if constexpr (BITS == 2) {
        const uint v = uint(*(const device ushort*)p);
        OMLX_NAX_UNROLL
        for (int c = 0; c < 8; ++c) out[c] = bfloat16_t(float((v >> (2 * c)) & 3u));
    } else {
        uint lo = 0, hi = 0;
        OMLX_NAX_UNROLL
        for (int i = 0; i < (BITS < 4 ? BITS : 4); ++i) lo |= uint(p[i]) << (8 * i);
        OMLX_NAX_UNROLL
        for (int i = 4; i < BITS; ++i) hi |= uint(p[i]) << (8 * (i - 4));
        OMLX_NAX_UNROLL
        for (int k = 0; k < 8; ++k) {
            const int bit = BITS * k;
            const uint v = bit + BITS <= 32 ? (lo >> bit) : bit >= 32 ? (hi >> (bit - 32)) : ((lo >> bit) | (hi << (32 - bit)));
            out[k] = bfloat16_t(float(v & MASK));
        }
    }
}

// Affine NAX accumulator: 32 output rows starting at n0, NB <= 16 input vectors,
// K split across S simdgroups. Exact per-group scale * (A @ Q^T) + bias * sum(x) in FP32.
template <int K, int BITS, int GS, int S, int NB, typename W_PTR, typename S_PTR, typename B_PTR>
__attribute__((always_inline)) inline void aff_nax_accum(
    const device bfloat16_t* x, W_PTR w, S_PTR sc, B_PTR bi,
    int n0, int sg, int fm, int fn, int q4,
    thread omlx_nax::BaseNAXFrag::dtype_frag_t<float> (&acc)[2])
{
    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    static_assert(NB >= 1 && NB <= 16, "NB must fit in one 16-row NAX tile");
    constexpr int GROUPS = K / GS;
    constexpr int ROW_BYTES = K * BITS / 8;

    acc[0] = Frag::dtype_frag_t<float>(0);
    acc[1] = Frag::dtype_frag_t<float>(0);

    if constexpr (GS == 32) {
        const device uchar* wrow[2][2];
        OMLX_NAX_UNROLL
        for (int f = 0; f < 2; ++f)
            for (int i = 0; i < 2; ++i)
                wrow[f][i] = (const device uchar*)w + ulong(n0 + 16 * f + fm + 8 * i) * ROW_BYTES + BITS * q4;
        const device bfloat16_t* xrow[2];
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i)
            xrow[i] = x + ulong(min(fm + 8 * i, NB - 1)) * K + 8 * q4;

        for (int g = sg; g < GROUPS; g += S) {
            bfloat16_t wq[2][2][8];
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2; ++f)
                for (int i = 0; i < 2; ++i)
                    nax_aff_decode8<BITS>(wrow[f][i] + g * (4 * BITS), wq[f][i]);
            Frag::dtype_frag_t<float> part[2];
            part[0] = Frag::dtype_frag_t<float>(0);
            part[1] = Frag::dtype_frag_t<float>(0);
            float xsum[2] = {0.0f, 0.0f};
            OMLX_NAX_UNROLL
            for (int j = 0; j < 2; ++j) {
                Frag::dtype_frag_t<bfloat16_t> A;
                OMLX_NAX_UNROLL
                for (int i = 0; i < 2; ++i) {
                    const vec<bfloat16_t, 4> xv = *(const device vec<bfloat16_t, 4>*)(xrow[i] + 32 * g + 4 * j);
                    xsum[i] += (float(xv[0]) + float(xv[1])) + (float(xv[2]) + float(xv[3]));
                    OMLX_NAX_UNROLL
                    for (int c = 0; c < 4; ++c) A[4 * i + c] = xv[c];
                }
                Frag::dtype_frag_t<bfloat16_t> B[2];
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f)
                    for (int i = 0; i < 2; ++i)
                        for (int c = 0; c < 4; ++c) B[f][4 * i + c] = wq[f][i][4 * j + c];
                Frag::mma(part[0], part[1], A, metal::false_type{}, B[0], B[1], metal::true_type{});
            }
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i) {
                float xs = xsum[i];
                xs += simd_shuffle_xor(xs, 1u);
                xs += simd_shuffle_xor(xs, 8u);
                xsum[i] = xs;
            }
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2; ++f) {
                float sc4[4], bi4[4];
                OMLX_NAX_UNROLL
                for (int c = 0; c < 4; ++c) {
                    const ulong gi = ulong(n0 + 16 * f + fn + c) * GROUPS + g;
                    sc4[c] = float(sc[gi]); bi4[c] = float(bi[gi]);
                }
                OMLX_NAX_UNROLL
                for (int i = 0; i < 2; ++i)
                    for (int c = 0; c < 4; ++c)
                        acc[f][4 * i + c] = fma(sc4[c], part[f][4 * i + c], fma(bi4[c], xsum[i], acc[f][4 * i + c]));
            }
        }
    } else { // GS == 64 or 128
        constexpr int SUBS = GS / 64;
        const device uchar* wrow[2][2];
        OMLX_NAX_UNROLL
        for (int f = 0; f < 2; ++f)
            for (int i = 0; i < 2; ++i)
                wrow[f][i] = (const device uchar*)w + ulong(n0 + 16 * f + fm + 8 * i) * ROW_BYTES + (2 * BITS) * q4;
        const device bfloat16_t* xrow[2];
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i)
            xrow[i] = x + ulong(min(fm + 8 * i, NB - 1)) * K + 16 * q4;

        for (int g = sg; g < GROUPS; g += S) {
            Frag::dtype_frag_t<float> part[2];
            part[0] = Frag::dtype_frag_t<float>(0);
            part[1] = Frag::dtype_frag_t<float>(0);
            float xsum[2] = {0.0f, 0.0f};
            OMLX_NAX_UNROLL
            for (int sb = 0; sb < SUBS; ++sb) {
                const int kbase = g * GS + sb * 64;
                const int woff = (g * SUBS + sb) * (8 * BITS);
                if constexpr (BITS == 8) {
                    uchar4 wv[2][2][4];
                    OMLX_NAX_UNROLL
                    for (int f = 0; f < 2; ++f)
                        for (int i = 0; i < 2; ++i) {
                            const device uchar4* p4 = (const device uchar4*)(wrow[f][i] + woff);
                            wv[f][i][0] = p4[0]; wv[f][i][1] = p4[1]; wv[f][i][2] = p4[2]; wv[f][i][3] = p4[3];
                        }
                    OMLX_NAX_UNROLL
                    for (int j = 0; j < 4; ++j) {
                        Frag::dtype_frag_t<bfloat16_t> A;
                        OMLX_NAX_UNROLL
                        for (int i = 0; i < 2; ++i) {
                            const vec<bfloat16_t, 4> xv = *(const device vec<bfloat16_t, 4>*)(xrow[i] + kbase + 4 * j);
                            xsum[i] += (float(xv[0]) + float(xv[1])) + (float(xv[2]) + float(xv[3]));
                            OMLX_NAX_UNROLL
                            for (int c = 0; c < 4; ++c) A[4 * i + c] = xv[c];
                        }
                        Frag::dtype_frag_t<bfloat16_t> B[2];
                        OMLX_NAX_UNROLL
                        for (int f = 0; f < 2; ++f)
                            for (int i = 0; i < 2; ++i) {
                                const uchar4 u = wv[f][i][j];
                                B[f][4 * i + 0] = bfloat16_t(float(u[0]));
                                B[f][4 * i + 1] = bfloat16_t(float(u[1]));
                                B[f][4 * i + 2] = bfloat16_t(float(u[2]));
                                B[f][4 * i + 3] = bfloat16_t(float(u[3]));
                            }
                        Frag::mma(part[0], part[1], A, metal::false_type{}, B[0], B[1], metal::true_type{});
                    }
                } else if constexpr (BITS == 4) {
                    uint2 wv[2][2];
                    OMLX_NAX_UNROLL
                    for (int f = 0; f < 2; ++f)
                        for (int i = 0; i < 2; ++i)
                            wv[f][i] = *(const device uint2*)(wrow[f][i] + woff);
                    OMLX_NAX_UNROLL
                    for (int j = 0; j < 4; ++j) {
                        Frag::dtype_frag_t<bfloat16_t> A;
                        OMLX_NAX_UNROLL
                        for (int i = 0; i < 2; ++i) {
                            const vec<bfloat16_t, 4> xv = *(const device vec<bfloat16_t, 4>*)(xrow[i] + kbase + 4 * j);
                            xsum[i] += (float(xv[0]) + float(xv[1])) + (float(xv[2]) + float(xv[3]));
                            OMLX_NAX_UNROLL
                            for (int c = 0; c < 4; ++c) A[4 * i + c] = xv[c];
                        }
                        Frag::dtype_frag_t<bfloat16_t> B[2];
                        OMLX_NAX_UNROLL
                        for (int f = 0; f < 2; ++f)
                            for (int i = 0; i < 2; ++i) {
                                const uint word = (j < 2) ? wv[f][i].x : wv[f][i].y;
                                const int sh0 = (j & 1) * 16;
                                OMLX_NAX_UNROLL
                                for (int c = 0; c < 4; ++c)
                                    B[f][4 * i + c] = bfloat16_t(float((word >> (sh0 + 4 * c)) & 15u));
                            }
                        Frag::mma(part[0], part[1], A, metal::false_type{}, B[0], B[1], metal::true_type{});
                    }
                } else {
                    bfloat16_t wq[2][2][16];
                    OMLX_NAX_UNROLL
                    for (int f = 0; f < 2; ++f)
                        for (int i = 0; i < 2; ++i)
                            nax_aff_decode16<BITS>(wrow[f][i] + woff, wq[f][i]);
                    OMLX_NAX_UNROLL
                    for (int j = 0; j < 4; ++j) {
                        Frag::dtype_frag_t<bfloat16_t> A;
                        OMLX_NAX_UNROLL
                        for (int i = 0; i < 2; ++i) {
                            const vec<bfloat16_t, 4> xv = *(const device vec<bfloat16_t, 4>*)(xrow[i] + kbase + 4 * j);
                            xsum[i] += (float(xv[0]) + float(xv[1])) + (float(xv[2]) + float(xv[3]));
                            OMLX_NAX_UNROLL
                            for (int c = 0; c < 4; ++c) A[4 * i + c] = xv[c];
                        }
                        Frag::dtype_frag_t<bfloat16_t> B[2];
                        OMLX_NAX_UNROLL
                        for (int f = 0; f < 2; ++f)
                            for (int i = 0; i < 2; ++i)
                                for (int c = 0; c < 4; ++c) B[f][4 * i + c] = wq[f][i][4 * j + c];
                        Frag::mma(part[0], part[1], A, metal::false_type{}, B[0], B[1], metal::true_type{});
                    }
                }
            }
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i) {
                float xs = xsum[i];
                xs += simd_shuffle_xor(xs, 1u);
                xs += simd_shuffle_xor(xs, 8u);
                xsum[i] = xs;
            }
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2; ++f) {
                float sc4[4], bi4[4];
                OMLX_NAX_UNROLL
                for (int c = 0; c < 4; ++c) {
                    const ulong gi = ulong(n0 + 16 * f + fn + c) * GROUPS + g;
                    sc4[c] = float(sc[gi]); bi4[c] = float(bi[gi]);
                }
                OMLX_NAX_UNROLL
                for (int i = 0; i < 2; ++i)
                    for (int c = 0; c < 4; ++c)
                        acc[f][4 * i + c] = fma(sc4[c], part[f][4 * i + c], fma(bi4[c], xsum[i], acc[f][4 * i + c]));
            }
        }
    }
}

// MXFP8 NAX accumulator (group_size = 32): supports both dense (x_stride = K, x_off = 0)
// and grouped projections like wo_a (x_stride = G * K, x_off = grp * K).
template <int K, int S, int NB, typename W_PTR, typename S_PTR>
__attribute__((always_inline)) inline void mxfp8_nax_accum(
    const device bfloat16_t* x, W_PTR w, S_PTR sc,
    int n0, int sg, int fm, int fn, int q4,
    ulong x_stride, ulong x_off,
    thread omlx_nax::BaseNAXFrag::dtype_frag_t<float> (&acc)[2])
{
    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    static_assert(NB >= 1 && NB <= 16, "NB must fit in one 16-row NAX tile");
    constexpr int GROUPS = K / 32;

    const device uchar* wrow[2][2];
    OMLX_NAX_UNROLL
    for (int f = 0; f < 2; ++f)
        for (int i = 0; i < 2; ++i)
            wrow[f][i] = (const device uchar*)w + ulong(n0 + 16 * f + fm + 8 * i) * K + 8 * q4;
    const device bfloat16_t* xrow[2];
    OMLX_NAX_UNROLL
    for (int i = 0; i < 2; ++i)
        xrow[i] = x + ulong(min(fm + 8 * i, NB - 1)) * x_stride + x_off + 8 * q4;

    acc[0] = Frag::dtype_frag_t<float>(0);
    acc[1] = Frag::dtype_frag_t<float>(0);

    for (int g = sg; g < GROUPS; g += S) {
        uint2 wv[2][2];
        OMLX_NAX_UNROLL
        for (int f = 0; f < 2; ++f)
            for (int i = 0; i < 2; ++i)
                wv[f][i] = *(const device uint2*)(wrow[f][i] + g * 32);
        Frag::dtype_frag_t<float> part[2];
        part[0] = Frag::dtype_frag_t<float>(0);
        part[1] = Frag::dtype_frag_t<float>(0);
        OMLX_NAX_UNROLL
        for (int j = 0; j < 2; ++j) {
            Frag::dtype_frag_t<bfloat16_t> A;
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i) {
                const vec<bfloat16_t, 4> xv = *(const device vec<bfloat16_t, 4>*)(xrow[i] + 32 * g + 4 * j);
                OMLX_NAX_UNROLL
                for (int c = 0; c < 4; ++c) A[4 * i + c] = xv[c];
            }
            Frag::dtype_frag_t<bfloat16_t> B[2];
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2; ++f)
                for (int i = 0; i < 2; ++i) {
                    bfloat16_t tmp[4];
                    nax_fp8_decode4((j == 0) ? wv[f][i].x : wv[f][i].y, tmp);
                    OMLX_NAX_UNROLL
                    for (int c = 0; c < 4; ++c) B[f][4 * i + c] = tmp[c];
                }
            Frag::mma(part[0], part[1], A, metal::false_type{}, B[0], B[1], metal::true_type{});
        }
        OMLX_NAX_UNROLL
        for (int f = 0; f < 2; ++f) {
            float sc4[4];
            OMLX_NAX_UNROLL
            for (int c = 0; c < 4; ++c) {
                const ulong gi = ulong(n0 + 16 * f + fn + c) * GROUPS + g;
                sc4[c] = e8m0(sc[gi]) * 256.0f;
            }
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i)
                for (int c = 0; c < 4; ++c)
                    acc[f][4 * i + c] += part[f][4 * i + c] * sc4[c];
        }
    }
}

// Reduce S K-split accumulators into simdgroup 0.
template <int S>
__attribute__((always_inline)) inline void nax_reduce_tile(
    int sg, uint lane,
    thread omlx_nax::BaseNAXFrag::dtype_frag_t<float> (&acc)[2],
    threadgroup float* red)
{
    if constexpr (S > 1) {
        if (sg > 0) {
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2; ++f)
                for (int e = 0; e < 8; ++e)
                    red[(((sg - 1) * 2 + f) * 8 + e) * 32 + lane] = acc[f][e];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            for (int o = 0; o < S - 1; ++o)
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f)
                    for (int e = 0; e < 8; ++e)
                        acc[f][e] += red[((o * 2 + f) * 8 + e) * 32 + lane];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
"""


def _nax_role_macros(roles):
    lines = []
    for role, (mode, bits, gs) in roles:
        if mode == "affine":
            call = f"aff_nax_accum<K_, {bits}, {gs}, S_, NB_>(x_, w_, s_, b_, n0_, sg_, fm_, fn_, q4_, acc_)"
        else:
            call = "mxfp8_nax_accum<K_, S_, NB_>(x_, w_, s_, n0_, sg_, fm_, fn_, q4_, ulong(K_), 0ul, acc_)"
        lines.append(
            f"#define {role}_NAX(K_, S_, NB_, x_, w_, s_, b_, n0_, sg_, fm_, fn_, q4_, acc_) {call}"
        )
    return "\n".join(lines) + "\n"


_GEMV_PAIR_SOURCE = r"""
    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const short2 coord = Frag::get_coord();
    const int fm = coord.y, fn = coord.x, q4 = fn >> 2;
    const int n0_all = int(threadgroup_position_in_grid.x) * 32;
    const bool in_b = n0_all >= NA;
    const int n0 = in_b ? (n0_all - NA) : n0_all;
    const int N_CUR = in_b ? NB_ROWS : NA;

    Frag::dtype_frag_t<float> acc[2];
    if (in_b) {
        B_NAX(K, S, NB, x, wb, sb, bb, n0, sg, fm, fn, q4, acc);
    } else {
        A_NAX(K, S, NB, x, wa, sa, ba, n0, sg, fm, fn, q4, acc);
    }

    threadgroup float red[(S > 1 ? S - 1 : 1) * 2 * 8 * 32];
    nax_reduce_tile<S>(sg, lane, acc, red);
    if (sg == 0) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int r = fm + 8 * i;
            if (r < NB) {
                const ulong base = ulong(r) * N_CUR + n0 + fn;
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f)
                    for (int c = 0; c < 4; ++c) {
                        if (in_b) store_aq(yb[base + 16 * f + c], acc[f][4 * i + c]);
                        else store_aq(ya[base + 16 * f + c], acc[f][4 * i + c]);
                    }
            }
        }
    }
"""

_WQB_ROPE_SOURCE = r"""
    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const short2 coord = Frag::get_coord();
    const int fm = coord.y, fn = coord.x, q4 = fn >> 2;
    const int n0 = int(threadgroup_position_in_grid.x) * 32;

    Frag::dtype_frag_t<float> acc[2];
    W_NAX(K, S, NB, x, w, sc, bi, n0, sg, fm, fn, q4, acc);

    threadgroup float red[(S > 1 ? S - 1 : 1) * 2 * 8 * 32];
    nax_reduce_tile<S>(sg, lane, acc, red);
    if (sg == 0) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int r = fm + 8 * i;
            if (r < NB) {
                device bfloat16_t* yp = y + ulong(r) * N + n0 + fn;
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f)
                    for (int pr = 0; pr < 2; ++pr) {
                        float a = float(bfloat16_t(acc[f][4 * i + 2 * pr]));
                        float cv = float(bfloat16_t(acc[f][4 * i + 2 * pr + 1]));
                        const uint d = uint(n0 + 16 * f + fn + 2 * pr) % uint(HD);
                        if (d >= uint(HD - RD)) {
                            const uint p = (d - uint(HD - RD)) / 2;
                            const float cs = cosv[r * (RD / 2) + p], sn = sinv[r * (RD / 2) + p];
                            const float ra = a * cs - cv * sn, rc = a * sn + cv * cs;
                            a = ra; cv = rc;
                        }
                        yp[16 * f + 2 * pr] = bfloat16_t(a);
                        yp[16 * f + 2 * pr + 1] = bfloat16_t(cv);
                    }
            }
        }
    }
"""

_WOA_SOURCE = r"""
    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const short2 coord = Frag::get_coord();
    const int fm = coord.y, fn = coord.x, q4 = fn >> 2;
    const int n0 = int(threadgroup_position_in_grid.x) * 32;
    const int grp = n0 / R;

    Frag::dtype_frag_t<float> acc[2];
    mxfp8_nax_accum<K, S, NB>(x, w, sc, n0, sg, fm, fn, q4, ulong(G * K), ulong(grp * K), acc);

    threadgroup float red[(S > 1 ? S - 1 : 1) * 2 * 8 * 32];
    threadgroup float yb[16][32];
    nax_reduce_tile<S>(sg, lane, acc, red);
    if (sg == 0) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int lr = fm + 8 * i;
            if (lr < NB)
                for (int f = 0; f < 2; ++f)
                    for (int c = 0; c < 4; ++c)
                        yb[lr][16 * f + fn + c] = float(bfloat16_t(acc[f][4 * i + c]));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int lr = sg; lr < NB; lr += S) {
        const float yv = yb[lr][lane];
        const float s = act_scale(max(simd_max(abs(yv)), 1e-4f));
        store_aq(yq[ulong(lr) * (G * R) + n0 + lane], act_quant_value(yv, s));
    }
"""

_WOA_BF16_SOURCE = r"""
    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const short2 coord = Frag::get_coord();
    const int fm = coord.y, fn = coord.x, q4 = fn >> 2;
    const int n0 = int(threadgroup_position_in_grid.x) * 32;
    const int grp = n0 / R;

    Frag::dtype_frag_t<float> acc[2];
    mxfp8_nax_accum<K, S, NB>(x, w, sc, n0, sg, fm, fn, q4, ulong(G * K), ulong(grp * K), acc);

    threadgroup float red[(S > 1 ? S - 1 : 1) * 2 * 8 * 32];
    nax_reduce_tile<S>(sg, lane, acc, red);
    if (sg == 0) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int lr = fm + 8 * i;
            if (lr < NB)
                for (int f = 0; f < 2; ++f)
                    for (int c = 0; c < 4; ++c)
                        y[ulong(lr) * (G * R) + n0 + 16 * f + fn + c] = bfloat16_t(acc[f][4 * i + c]);
        }
    }
"""

_WOA_RAW_SOURCE = _WOA_SOURCE.replace(
    "        const float s = act_scale(",
    "        y_raw[ulong(lr) * (G * R) + n0 + lane] = bfloat16_t(yv);\n        const float s = act_scale(",
    1,
)

_SHARED_DOWN_SOURCE = r"""
    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const short2 coord = Frag::get_coord();
    const int fm = coord.y, fn = coord.x, q4 = fn >> 2;
    const int n0 = int(threadgroup_position_in_grid.x) * 32;

    Frag::dtype_frag_t<float> acc[2];
    S2_NAX(INTER, S, NB, hqs, sw2, ss2, sb2, n0, sg, fm, fn, q4, acc);

    threadgroup float red[(S > 1 ? S - 1 : 1) * 2 * 8 * 32];
    nax_reduce_tile<S>(sg, lane, acc, red);
    if (sg == 0) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int r = fm + 8 * i;
            if (r < NB) {
                const ulong base = ulong(r) * DIM + n0 + fn;
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f)
                    for (int c = 0; c < 4; ++c)
                        out[base + 16 * f + c] = bfloat16_t(
                            partial[base + 16 * f + c] + float(bfloat16_t(acc[f][4 * i + c])));
            }
        }
    }
"""

_SWIGLU_AQ_SOURCE = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint blk = threadgroup_position_in_grid.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint idx = row * INTER + blk * 32 + lane;
    float gate = float(g_in[idx]), up = float(u_in[idx]);
    const float lim = limit[0];
    if (lim > 0.0f) { up = clamp(up, -lim, lim); gate = min(gate, lim); }
    const float y = float(bfloat16_t(gate / (1.0f + metal::precise::exp(-gate)) * up));
    const float s = act_scale(max(simd_max(abs(y)), 1e-4f));
    hqs[idx] = bfloat16_t(act_quant_value(y, s));
"""

_HEAD_BF16_SOURCE = r"""
    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    static_assert(NB >= 1 && NB <= 16, "NB must fit in one 16-row NAX tile");
    constexpr int GROUPS = K / 64;
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const short2 coord = Frag::get_coord();
    const int fm = coord.y, fn = coord.x, q4 = fn >> 2;
    const int n0 = int(threadgroup_position_in_grid.x) * 32;

    const device bfloat16_t* wrow[2][2];
    OMLX_NAX_UNROLL
    for (int f = 0; f < 2; ++f)
        for (int i = 0; i < 2; ++i)
            wrow[f][i] = w + ulong(n0 + 16 * f + fm + 8 * i) * K + 16 * q4;
    const device bfloat16_t* xrow[2];
    OMLX_NAX_UNROLL
    for (int i = 0; i < 2; ++i)
        xrow[i] = x + ulong(min(fm + 8 * i, NB - 1)) * K + 16 * q4;

    Frag::dtype_frag_t<float> acc[2];
    acc[0] = Frag::dtype_frag_t<float>(0);
    acc[1] = Frag::dtype_frag_t<float>(0);

    for (int g = sg; g < GROUPS; g += S) {
        OMLX_NAX_UNROLL
        for (int j = 0; j < 4; ++j) {
            Frag::dtype_frag_t<bfloat16_t> A;
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i) {
                const vec<bfloat16_t, 4> xv = *(const device vec<bfloat16_t, 4>*)(xrow[i] + 64 * g + 4 * j);
                OMLX_NAX_UNROLL
                for (int c = 0; c < 4; ++c) A[4 * i + c] = xv[c];
            }
            Frag::dtype_frag_t<bfloat16_t> B[2];
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2; ++f)
                for (int i = 0; i < 2; ++i) {
                    const vec<bfloat16_t, 4> wv = *(const device vec<bfloat16_t, 4>*)(wrow[f][i] + 64 * g + 4 * j);
                    OMLX_NAX_UNROLL
                    for (int c = 0; c < 4; ++c) B[f][4 * i + c] = wv[c];
                }
            Frag::mma(acc[0], acc[1], A, metal::false_type{}, B[0], B[1], metal::true_type{});
        }
    }

    threadgroup float red[(S > 1 ? S - 1 : 1) * 2 * 8 * 32];
    nax_reduce_tile<S>(sg, lane, acc, red);
    if (sg == 0) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int r = fm + 8 * i;
            if (r < NB) {
                device float* yp = y + ulong(r) * N + n0 + fn;
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f)
                    for (int c = 0; c < 4; ++c)
                        yp[16 * f + c] = acc[f][4 * i + c];
            }
        }
    }
"""


@cache
def _pair_kernel(formats):
    header = _HEADER + _nax_role_macros(zip(("A", "B"), formats))
    tag = format_tag(formats)
    return mx.fast.metal_kernel(
        name=f"v41_decode_gemv_fp8_nax_{tag}",
        input_names=["x", "wa", "sa", "ba", "wb", "sb", "bb"],
        output_names=["ya", "yb"],
        source=_GEMV_PAIR_SOURCE,
        header=header,
    )


@cache
def _wqb_kernel(fmt):
    header = _HEADER + _nax_role_macros((("W", fmt),))
    tag = format_tag((fmt,))
    return mx.fast.metal_kernel(
        name=f"v41_decode_wqb_rope_nax_{tag}",
        input_names=["x", "w", "sc", "bi", "cosv", "sinv"],
        output_names=["y"],
        source=_WQB_ROPE_SOURCE,
        header=header,
    )


@cache
def _woa_kernel():
    return mx.fast.metal_kernel(
        name="v41_decode_woa_nax",
        input_names=["x", "w", "sc"],
        output_names=["yq"],
        source=_WOA_SOURCE,
        header=_HEADER,
    )


@cache
def _woa_bf16_kernel():
    return mx.fast.metal_kernel(
        name="v41_decode_woa_bf16_nax",
        input_names=["x", "w", "sc"],
        output_names=["y"],
        source=_WOA_BF16_SOURCE,
        header=_HEADER,
    )


@cache
def _woa_raw_kernel():
    return mx.fast.metal_kernel(
        name="v41_decode_woa_raw_nax",
        input_names=["x", "w", "sc"],
        output_names=["yq", "y_raw"],
        source=_WOA_RAW_SOURCE,
        header=_HEADER,
    )


@cache
def _shared_down_kernel(fmt):
    header = _HEADER + _nax_role_macros((("S2", fmt),))
    tag = format_tag((fmt,))
    return mx.fast.metal_kernel(
        name=f"v41_decode_moe_down_shared_nax_{tag}",
        input_names=["hqs", "partial", "sw2", "ss2", "sb2"],
        output_names=["out"],
        source=_SHARED_DOWN_SOURCE,
        header=header,
    )


@cache
def _swiglu_aq_kernel():
    return mx.fast.metal_kernel(
        name="v41_decode_swiglu_aq_nax",
        input_names=["g_in", "u_in", "limit"],
        output_names=["hqs"],
        source=_SWIGLU_AQ_SOURCE,
        header=_HEADER,
    )


@cache
def _head_bf16_kernel():
    return mx.fast.metal_kernel(
        name="v41_bf16_head_nax_fp32_output",
        input_names=["x", "w"],
        output_names=["y"],
        source=_HEAD_BF16_SOURCE,
        header=_HEADER,
    )


@cache
def _dummy(dtype):
    a = mx.zeros((8,), dtype)
    mx.eval(a)
    return a


def _biases(p):
    return p.biases if "biases" in p else _dummy(mx.float32)


def raw_weight_format(p):
    """Like decode_moe.weight_format, but also accepts quantize_input=False
    projections (e.g. compressor and indexer weights) whose inputs are bf16."""
    mode = getattr(p, "mode", None)
    if mode == "mxfp8":
        return MXFP8 if p.group_size == 32 and "biases" not in p else None
    if (
        mode == "affine"
        and p.bits in (2, 3, 4, 5, 6, 8)
        and p.group_size in (32, 64, 128)
        and "biases" in p
        and p.scales.dtype in (mx.bfloat16, mx.float16)
        and p.biases.dtype == p.scales.dtype
    ):
        return ("affine", p.bits, p.group_size)
    return None


def gemv_pair_nax(x, a, b=None, out_dtype=mx.bfloat16):
    """One or two projections on NAX: x [NB, K] -> (ya [NB, NA], yb [NB, NB_ROWS] or None)."""
    nb_vecs = int(x.shape[0])
    na, k = int(a.weight.shape[0]), int(a.input_dims)
    nb_rows = 0 if b is None else int(b.weight.shape[0])
    fa = raw_weight_format(a)
    fb = fa if b is None else raw_weight_format(b)
    formats = (fa, fb)
    groups = k // max(fa[2], fb[2])
    s = _k_split(na + nb_rows, groups)
    dummy = (_dummy(mx.uint32), _dummy(a.scales.dtype), _dummy(_biases(a).dtype))
    inputs = [
        x.astype(mx.bfloat16),
        a.weight, a.scales, _biases(a),
        *((b.weight, b.scales, _biases(b)) if b is not None else dummy),
    ]
    ya, yb = _pair_kernel(formats)(
        inputs=inputs,
        template=[("NA", na), ("NB_ROWS", nb_rows), ("K", k), ("NB", nb_vecs), ("S", s)],
        grid=((na + nb_rows) // 32 * s * 32, 1, 1),
        threadgroup=(s * 32, 1, 1),
        output_shapes=[(nb_vecs * na,), (nb_vecs * nb_rows if b is not None else 1,)],
        output_dtypes=[out_dtype, out_dtype],
    )
    return ya.reshape(nb_vecs, na), (yb.reshape(nb_vecs, nb_rows) if b is not None else None)


def wqb_rope_nax(att, qrq, cos, sin, c):
    """wq_b + RoPE epilogue on NAX."""
    nb_vecs = int(qrq.shape[0])
    nq, k = c.n_heads * c.head_dim, c.q_lora_rank
    fmt = raw_weight_format(att.wq_b)
    s = _k_split(nq, k // fmt[2])
    return _wqb_kernel(fmt)(
        inputs=[qrq.astype(mx.bfloat16), att.wq_b.weight, att.wq_b.scales, _biases(att.wq_b), cos, sin],
        template=[("N", nq), ("K", k), ("HD", c.head_dim), ("RD", c.rope_head_dim), ("NB", nb_vecs), ("S", s)],
        grid=(nq // 32 * s * 32, 1, 1),
        threadgroup=(s * 32, 1, 1),
        output_shapes=[(nb_vecs * nq,)],
        output_dtypes=[mx.bfloat16],
    )[0].reshape(nb_vecs, nq)


def woa_nax(oq, wq, ws, c, *, quantize_out=True, return_y=False):
    """Grouped MXFP8 wo_a (+ optional act_quant epilogue) on NAX."""
    nb_vecs = int(oq.shape[0])
    rows = c.o_groups * c.o_lora_rank
    k = c.n_heads * c.head_dim // c.o_groups
    s = _k_split(rows, k // 32)
    tmpl = [("R", c.o_lora_rank), ("K", k), ("G", c.o_groups), ("NB", nb_vecs), ("S", s)]
    grid = (rows // 32 * s * 32, 1, 1)
    tg = (s * 32, 1, 1)
    inputs = [oq.astype(mx.bfloat16), wq, ws]
    if not quantize_out:
        return _woa_bf16_kernel()(
            inputs=inputs,
            template=tmpl,
            grid=grid,
            threadgroup=tg,
            output_shapes=[(nb_vecs * rows,)],
            output_dtypes=[mx.bfloat16],
        )[0].reshape(nb_vecs, rows)
    if return_y:
        yq, y_raw = _woa_raw_kernel()(
            inputs=inputs,
            template=tmpl,
            grid=grid,
            threadgroup=tg,
            output_shapes=[(nb_vecs * rows,), (nb_vecs * rows,)],
            output_dtypes=[mx.bfloat16, mx.bfloat16],
        )
        return yq.reshape(nb_vecs, rows), y_raw.reshape(nb_vecs, rows)
    return _woa_kernel()(
        inputs=inputs,
        template=tmpl,
        grid=grid,
        threadgroup=tg,
        output_shapes=[(nb_vecs * rows,)],
        output_dtypes=[mx.bfloat16],
    )[0].reshape(nb_vecs, rows)


def shared_up_nax(xq, shared, limit, c):
    """Shared expert w1 + w3 (one NAX launch) + SwiGLU + act_quant -> bf16 hqs [NB, INTER]."""
    nb_vecs = int(xq.shape[0])
    inter = c.moe_inter_dim
    gate, up = gemv_pair_nax(xq, shared.w1, shared.w3)
    return _swiglu_aq_kernel()(
        inputs=[gate, up, limit],
        template=[("INTER", inter)],
        grid=(inter // 32 * 32, nb_vecs, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(nb_vecs, inter)],
        output_dtypes=[mx.bfloat16],
    )[0]


def shared_down_nax(hqs, partial, shared, c):
    """Shared expert w2 + routed partial sum -> bf16 [NB, DIM]."""
    nb_vecs = int(hqs.shape[0])
    dim, inter = c.dim, c.moe_inter_dim
    fmt = raw_weight_format(shared.w2)
    s = _k_split(dim, inter // fmt[2])
    return _shared_down_kernel(fmt)(
        inputs=[hqs.astype(mx.bfloat16), partial, shared.w2.weight, shared.w2.scales, _biases(shared.w2)],
        template=[("DIM", dim), ("INTER", inter), ("NB", nb_vecs), ("S", s)],
        grid=(dim // 32 * s * 32, 1, 1),
        threadgroup=(s * 32, 1, 1),
        output_shapes=[(nb_vecs * dim,)],
        output_dtypes=[mx.bfloat16],
    )[0].reshape(nb_vecs, dim)


def head_bf16_nax(x, weight):
    """BF16 vocabulary head with FP32 accumulation/output on NAX for 1..MAX_ROWS rows.

    Uses a shape-only K split, so every row gets bit-identical FP32 logits across
    all decode, draft, and verify row counts (1..MAX_ROWS).
    """
    rows, width = int(weight.shape[0]), int(weight.shape[1])
    nb_vecs = x.size // width
    if (
        not nax_enabled()
        or x.dtype != mx.bfloat16
        or weight.dtype != mx.bfloat16
        or not 1 <= nb_vecs <= MAX_ROWS
        or rows < 4096
        or rows % 32 != 0
        or width % 64 != 0
    ):
        return None
    s = _k_split(rows, width // 64)
    return _head_bf16_kernel()(
        inputs=[x.reshape(nb_vecs, width), weight],
        template=[("N", rows), ("K", width), ("NB", nb_vecs), ("S", s)],
        grid=(rows // 32 * s * 32, 1, 1),
        threadgroup=(s * 32, 1, 1),
        output_shapes=[(*x.shape[:-1], rows)],
        output_dtypes=[mx.float32],
    )[0]


_ATTN_BLOCK_KV_HELPER = r"""
template <typename W_PTR, typename P_PTR>
inline void nax_read_kv_run32_bf16(
    W_PTR window, P_PTR pooled, int row, int d0, int dim, bool compressed,
    threadgroup bfloat16_t* dst)
{
    if (compressed) {
        const size_t base = size_t(row) * (dim / 2 + dim / 16);
        const device uint* c = (const device uint*)(pooled + base + d0 / 2);
        for (int g = 0; g < 4; ++g) {
            const float sc = rounded_fp8(pooled[base + dim / 2 + (d0 + 8 * g) / 16]) * 0x1p14f;
            float v[8];
            fp4_decode8(c[g], v);
            for (int j = 0; j < 8; ++j) dst[8 * g + j] = bfloat16_t(v[j] * sc);
        }
    } else {
        const size_t base = size_t(row) * (dim + dim / 32);
        const float sc = as_type<float>(uint(window[base + dim + d0 / 32] + 8) << 23);
        const device uint* c = (const device uint*)(window + base + d0);
        for (int g = 0; g < 8; ++g) {
            float v[4];
            fp8_decode4(c[g], v);
            for (int j = 0; j < 4; ++j) dst[4 * g + j] = bfloat16_t(v[j] * sc);
        }
    }
}
"""

_ATTN_BLOCK_NAX_SOURCE = r"""
    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    constexpr int BK = SUBS * 16;

    const uint REQ = threadgroup_position_in_grid.z;
    const device int* meta = meta_all + REQ * 9;
    const uint b = threadgroup_position_in_grid.y;
    if (int(b) >= meta[4]) return;
    const uint hg = threadgroup_position_in_grid.x;

    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const short2 coord = Frag::get_coord();
    const int fm = coord.y, fn = coord.x;

    const int W_LEN = meta[0], C_LEN = meta[1], NW = meta[2], NC = meta[3];
    const int count = W_LEN + C_LEN;
    const size_t cmax = size_t(meta[6]), nbmax = size_t(meta[7]);

    auto q = q_all + (size_t(REQ) * size_t(H) + size_t(hg) * 32) * size_t(D);
    auto window = window_all + size_t(meta[8]) * size_t(D + D / 32);
    auto pooled = pooled_all + size_t(meta[5]) * size_t(D / 2 + D / 16);
    auto wi = wi_all + size_t(REQ) * size_t(WIS);
    auto ci = ci_all + size_t(REQ) * cmax;
    auto PV = PV_all + (size_t(REQ) * size_t(H) + size_t(hg) * 32) * nbmax * size_t(D);
    auto DEN = DEN_all + (size_t(REQ) * size_t(H) + size_t(hg) * 32) * nbmax;
    auto BMAX = BMAX_all + (size_t(REQ) * size_t(H) + size_t(hg) * 32) * nbmax;

    threadgroup int rowidx[BK];
    threadgroup uchar iscomp[BK];
    threadgroup bfloat16_t KV[16][D];      // 16 KB for D = 512
    threadgroup float s_red[4][32][16];    // 8 KB
    threadgroup bfloat16_t P[32][16];      // 1 KB
    threadgroup float m_cur[32];
    threadgroup float den_cur[32];
    threadgroup float corr_tg[32];

    if (tid < uint(BK)) {
        const int j = int(b) * BK + int(tid);
        const bool compressed = j >= W_LEN;
        const int row = j >= count ? -1 : compressed ? ci[j - W_LEN] : wi[j];
        const bool ok = row >= 0 && row < (compressed ? NC : NW);
        rowidx[tid] = ok ? row : -1;
        iscomp[tid] = compressed ? 1 : 0;
    }
    if (tid < 32) {
        m_cur[tid] = -1e30f;
        den_cur[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    Frag::dtype_frag_t<float> pv_acc[2][2][2];
    OMLX_NAX_UNROLL
    for (int hh = 0; hh < 2; ++hh)
        for (int cp = 0; cp < 2; ++cp) {
            pv_acc[hh][cp][0] = Frag::dtype_frag_t<float>(0);
            pv_acc[hh][cp][1] = Frag::dtype_frag_t<float>(0);
        }

    const int d_base = int(sg) * 64;
    const float sc_val = scalep[0];

    for (int sub = 0; sub < SUBS; ++sub) {
        if (int(b) * BK + sub * 16 >= count) break;
        const int k_local = int(tid >> 4);
        const int d0 = int(tid & 15u) * 32;
        const int r = rowidx[sub * 16 + k_local];
        if (r >= 0) {
            nax_read_kv_run32_bf16(window, pooled, r, d0, D, iscomp[sub * 16 + k_local] != 0, KV[k_local] + d0);
        } else {
            for (int j = 0; j < 32; ++j) KV[k_local][d0 + j] = bfloat16_t(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        Frag::dtype_frag_t<float> s_acc[2];
        s_acc[0] = Frag::dtype_frag_t<float>(0);
        s_acc[1] = Frag::dtype_frag_t<float>(0);
        OMLX_NAX_UNROLL
        for (int kk = 0; kk < 64; kk += 16) {
            Frag::dtype_frag_t<bfloat16_t> A;
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i)
                for (int c = 0; c < 4; ++c)
                    A[4 * i + c] = KV[fm + 8 * i][d_base + kk + fn + c];
            Frag::dtype_frag_t<bfloat16_t> B[2];
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2; ++f)
                for (int i = 0; i < 2; ++i) {
                    const device bfloat16_t* qp = q + (16 * f + fm + 8 * i) * D + d_base + kk + fn;
                    const vec<bfloat16_t, 4> qv = *(const device vec<bfloat16_t, 4>*)qp;
                    for (int c = 0; c < 4; ++c) B[f][4 * i + c] = qv[c];
                }
            Frag::mma(s_acc[0], s_acc[1], A, metal::false_type{}, B[0], B[1], metal::true_type{});
        }
        if (sg >= 4) {
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2; ++f)
                for (int i = 0; i < 2; ++i)
                    for (int c = 0; c < 4; ++c)
                        s_red[sg - 4][16 * f + fn + c][fm + 8 * i] = s_acc[f][4 * i + c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < 4) {
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2; ++f)
                for (int i = 0; i < 2; ++i)
                    for (int c = 0; c < 4; ++c)
                        s_red[sg][16 * f + fn + c][fm + 8 * i] += s_acc[f][4 * i + c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint k16 = lane & 15u;
        const bool k_valid = rowidx[sub * 16 + k16] >= 0;
        OMLX_NAX_UNROLL
        for (int hp = 0; hp < 2; ++hp) {
            const uint head = sg * 4 + hp * 2 + (lane >> 4);
            const float dot = (s_red[0][head][k16] + s_red[1][head][k16]) + (s_red[2][head][k16] + s_red[3][head][k16]);
            const float sv = k_valid ? dot * sc_val : -INFINITY;
            float m_sub = sv;
            m_sub = max(m_sub, simd_shuffle_xor(m_sub, 8u));
            m_sub = max(m_sub, simd_shuffle_xor(m_sub, 4u));
            m_sub = max(m_sub, simd_shuffle_xor(m_sub, 2u));
            m_sub = max(m_sub, simd_shuffle_xor(m_sub, 1u));
            const float m_old = m_cur[head];
            const float m_new = max(m_old, m_sub);
            const float corr = (m_old > -1e29f && m_new > -1e29f) ? exp(m_old - m_new) : 0.0f;
            const float p = (k_valid && m_new > -1e29f) ? exp(sv - m_new) : 0.0f;
            float psum = p;
            psum += simd_shuffle_xor(psum, 8u);
            psum += simd_shuffle_xor(psum, 4u);
            psum += simd_shuffle_xor(psum, 2u);
            psum += simd_shuffle_xor(psum, 1u);
            P[head][k16] = bfloat16_t(p);
            if (k16 == 0) {
                m_cur[head] = m_new;
                den_cur[head] = den_cur[head] * corr + psum;
                corr_tg[head] = corr;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        OMLX_NAX_UNROLL
        for (int hh = 0; hh < 2; ++hh) {
            if (sub > 0) {
                const float c0 = corr_tg[16 * hh + fm];
                const float c1 = corr_tg[16 * hh + fm + 8];
                OMLX_NAX_UNROLL
                for (int cp = 0; cp < 2; ++cp)
                    for (int f = 0; f < 2; ++f)
                        for (int c = 0; c < 4; ++c) {
                            pv_acc[hh][cp][f][c] *= c0;
                            pv_acc[hh][cp][f][4 + c] *= c1;
                        }
            }
            Frag::dtype_frag_t<bfloat16_t> A;
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i)
                for (int c = 0; c < 4; ++c)
                    A[4 * i + c] = P[16 * hh + fm + 8 * i][fn + c];
            OMLX_NAX_UNROLL
            for (int cp = 0; cp < 2; ++cp) {
                const int d_cp = d_base + cp * 32;
                Frag::dtype_frag_t<bfloat16_t> B[2];
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f)
                    for (int i = 0; i < 2; ++i)
                        for (int c = 0; c < 4; ++c)
                            B[f][4 * i + c] = KV[fm + 8 * i][d_cp + 16 * f + fn + c];
                Frag::mma(pv_acc[hh][cp][0], pv_acc[hh][cp][1], A, metal::false_type{}, B[0], B[1], metal::false_type{});
            }
        }
        if (sub + 1 < SUBS) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    OMLX_NAX_UNROLL
    for (int hh = 0; hh < 2; ++hh)
        for (int i = 0; i < 2; ++i) {
            const uint head = uint(16 * hh + fm + 8 * i);
            const size_t base = (size_t(head) * nbmax + b) * D + d_base;
            OMLX_NAX_UNROLL
            for (int cp = 0; cp < 2; ++cp)
                for (int f = 0; f < 2; ++f)
                    for (int c = 0; c < 4; ++c)
                        PV[base + cp * 32 + 16 * f + fn + c] = pv_acc[hh][cp][f][4 * i + c];
        }
    if (tid < 32) {
        const float mm = m_cur[tid];
        BMAX[tid * nbmax + b] = mm > -1e29f ? mm : -INFINITY;
        DEN[tid * nbmax + b] = den_cur[tid];
    }
"""

_O_MERGE_LOCAL_SOURCE = r"""
    const uint REQ = threadgroup_position_in_grid.y;
    const device int* meta = meta_all + REQ * 9;
    const size_t nbmax = size_t(meta[7]);
    auto PV = PV_all + size_t(REQ) * size_t(NH) * nbmax * size_t(HD);
    auto DEN = DEN_all + size_t(REQ) * size_t(NH) * nbmax;
    auto BMAX = BMAX_all + size_t(REQ) * size_t(NH) * nbmax;
    auto cosv = cosv_all + size_t(REQ) * size_t(RD / 2);
    auto sinv = sinv_all + size_t(REQ) * size_t(RD / 2);
    auto oq = oq_all + size_t(REQ) * size_t(NH) * size_t(HD);

    const uint lane = thread_index_in_simdgroup;
    const uint grp = threadgroup_position_in_grid.x * (TPG / 32) + simdgroup_index_in_threadgroup;
    if (grp * 32 >= uint(NH * HD)) return;
    const int NB_L = meta[4];
    const uint idx = grp * 32 + lane, head = idx / HD, d = idx % HD;
    float m = -1e30f, den = 0.0f, acc = 0.0f;
    for (int b = 0; b < NB_L; ++b) {
        const float bm = BMAX[head * nbmax + b];
        if (bm <= -1e29f) continue;
        const float mb = max(m, bm);
        const float c_old = m > -1e29f ? exp(m - mb) : 0.0f;
        const float c_new = exp(bm - mb);
        den = den * c_old + DEN[head * nbmax + b] * c_new;
        acc = acc * c_old + PV[(size_t(head) * nbmax + b) * HD + d] * c_new;
        m = mb;
    }
    den += exp(float(sink[head]) - m);
    float v = float(bfloat16_t(acc / den));
    const float partner = simd_shuffle_xor(v, 1u);
    if (d >= uint(HD - RD)) {
        const uint p = (d - (HD - RD)) / 2;
        const float cs = cosv[p], sn = -sinv[p];
        const float a = (lane & 1u) ? partner : v, bv = (lane & 1u) ? v : partner;
        v = float(bfloat16_t((lane & 1u) ? a * sn + bv * cs : a * cs - bv * sn));
    }
    const float s = act_scale(max(simd_max(abs(v)), 1e-4f));
    store_aq(oq[idx], act_quant_value(v, s));
"""


_O_MERGE_LOCAL_RAW_SOURCE = _O_MERGE_LOCAL_SOURCE.replace(
    "    auto oq = oq_all + size_t(REQ) * size_t(NH) * size_t(HD);",
    "    auto oq = oq_all + size_t(REQ) * size_t(NH) * size_t(HD);\n"
    "    auto o_raw = o_raw_all + size_t(REQ) * size_t(NH) * size_t(HD);",
    1,
).replace(
    "    const float s = act_scale(",
    "    o_raw[idx] = bfloat16_t(v);\n    const float s = act_scale(",
    1,
)


@cache
def _attn_block_kernel():
    return mx.fast.metal_kernel(
        name="v41_decode_attn_block_nax",
        input_names=["q_all", "window_all", "pooled_all", "wi_all", "ci_all", "meta_all", "scalep"],
        output_names=["PV_all", "DEN_all", "BMAX_all"],
        source=_ATTN_BLOCK_NAX_SOURCE,
        header=NAX_TILE_HEADER + _READ + ACT_QUANT_HEADER + _ATTN_BLOCK_KV_HELPER,
    )


@cache
def _o_merge_local_kernel():
    return mx.fast.metal_kernel(
        name="v41_decode_o_merge_local_nax",
        input_names=["PV_all", "DEN_all", "BMAX_all", "sink", "meta_all", "cosv_all", "sinv_all"],
        output_names=["oq_all"],
        source=_O_MERGE_LOCAL_SOURCE,
        header=ACT_QUANT_HEADER,
    )


@cache
def _o_merge_local_raw_kernel():
    return mx.fast.metal_kernel(
        name="v41_decode_o_merge_local_raw_nax",
        input_names=["PV_all", "DEN_all", "BMAX_all", "sink", "meta_all", "cosv_all", "sinv_all"],
        output_names=["oq_all", "o_raw_all"],
        source=_O_MERGE_LOCAL_RAW_SOURCE,
        header=ACT_QUANT_HEADER,
    )


def sparse_attention_supported(h, d):
    """Whether fused 1-pass NAX sparse attention supports this head layout."""
    return nax_enabled() and h % 32 == 0 and d == 512


def sparse_attention_nax(q, window, pooled, wi, ci, sink, cos, sin, meta, d, h, rd, nbmax, scalep, *, return_o=False):
    """Fused 1-pass NAX sparse attention + local-max FlashDecoding merge for B >= 1 queries."""
    b_n = int(meta.shape[0])
    pv, den, bmax = _attn_block_kernel()(
        inputs=[q, window, pooled, wi, ci, meta, scalep],
        template=[("D", d), ("H", h), ("WIS", 0), ("SUBS", ATTN_BLOCK_KEYS // 16)],
        grid=((h // 32) * 256, nbmax, b_n),
        threadgroup=(256, 1, 1),
        output_shapes=[(b_n * h * nbmax * d,), (b_n * h * nbmax,), (b_n * h * nbmax,)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    if return_o:
        oq, o_raw = _o_merge_local_raw_kernel()(
            inputs=[pv, den, bmax, sink, meta, cos, sin],
            template=[("NH", h), ("HD", d), ("RD", rd), ("TPG", 1024)],
            grid=((h * d // 32 + 31) // 32 * 1024, b_n, 1),
            threadgroup=(1024, 1, 1),
            output_shapes=[(b_n * h * d,), (b_n * h * d,)],
            output_dtypes=[mx.bfloat16, mx.bfloat16],
        )
        return oq.reshape(b_n, h * d), o_raw.reshape(b_n, h * d)
    return _o_merge_local_kernel()(
        inputs=[pv, den, bmax, sink, meta, cos, sin],
        template=[("NH", h), ("HD", d), ("RD", rd), ("TPG", 1024)],
        grid=((h * d // 32 + 31) // 32 * 1024, b_n, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[(b_n * h * d,)],
        output_dtypes=[mx.bfloat16],
    )[0].reshape(b_n, h * d)
