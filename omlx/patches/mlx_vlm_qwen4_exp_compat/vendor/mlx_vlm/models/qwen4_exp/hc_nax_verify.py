# SPDX-License-Identifier: Apache-2.0
"""Metal 4 NAX Hyper-Connection verify kernels (M = 2..32) for Qwen4.

For armed non-row-exact verify windows (2 <= M <= 32, e.g. DFlash2 single-stream
M = 6..16 and multi-stream batched M = 17..32) on Apple M5 NAX GPUs, Qwen4-35B-A3B's
80+ quantized 8-bit g64 hyper-connection sites (~359 MB total) previously fell into:
  - scalar per-row ``hc_fused.fused_forward`` for M <= 16 (re-reading weights M times),
  - 4-dispatch ``hc_fused.verify_forward`` with a 64-row prefill tile for M > 16.

This module replaces both with a 3-launch Metal 4 NAX (16x32x16 ``matmul2d``) pipeline
that reads every weight once for M <= 16 (and stays spill-free via grid.z = ceil(M/16)
at M = 17..32):
  1. ``omlx_hc_nax_norm_v4``: 128-bit coalesced residual write + per-stream RMSNorm +
     8-bit g64 inject partials.
  2. ``omlx_hc_nax_down_v4``: Split-K Metal 4 NAX 16x32x16 8-bit g64 down projection
     (SK = 4 for M <= 16, SK = 2 for M = 17..32, NSG = 8 -> 32 TGs x 8 SGs = 256 SGs).
  3. ``omlx_hc_nax_up_v4``: 8 KB shared union TG memory (act_smem -> mix_smem),
     fusing split-K reduce + /4 + SiLU + Metal 4 NAX 16x32x16 up projection (4 simdgroups
     = 4 streams, 32 hidden cols/TG) + sigmoid gate + 4-stream mean + inject reduction.
"""

from __future__ import annotations

from functools import cache
import logging

import mlx.core as mx
import mlx.nn as nn

from omlx.custom_kernels.nax import is_nax_available
from omlx.custom_kernels.nax_tiles import NAX_TILE_HEADER

logger = logging.getLogger(__name__)

MIN_ROWS = 2
MAX_ROWS = 32
_DISABLED = False
_ENGAGED_LOGGED = False

_SIGMOID_HEADER = r"""
template <typename U>
inline float omlx_hc_sigmoid_f32(U x) {
    float fx = float(x);
    float y = 1.0f / (1.0f + metal::exp(metal::abs(fx)));
    return (fx < 0.0f) ? y : (1.0f - y);
}
"""

_NORM_INJ_SRC = r"""
    const uint row = threadgroup_position_in_grid.z;
    const uint s = threadgroup_position_in_grid.y;
    const uint t = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    constexpr int NSG_N = 8;
    constexpr int EPT = H / 256;
    constexpr int V4 = EPT / 4;
    constexpr int H_GROUPS = H / 64;
    const ulong w_off = ulong(s) * ulong(H) + ulong(t) * ulong(EPT);
    const ulong base = ulong(row) * ulong(K) + w_off;

    float yv[EPT];
#if HAS_WRITE
    const float gf = float(gate[ulong(row) * ulong(HC) + ulong(s)]);
    const ulong b_off = ulong(row) * ulong(H) + ulong(t) * ulong(EPT);
    #pragma clang loop unroll(full)
    for (int v = 0; v < V4; ++v) {
        const vec<T, 4> xv = *(const device vec<T, 4>*)(x + base + ulong(v * 4));
        const vec<T, 4> bv = *(const device vec<T, 4>*)(branch + b_off + ulong(v * 4));
        vec<T, 4> ov;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            const T yt = T(float(xv[i]) + float(T(float(bv[i]) * gf)));
            ov[i] = yt;
            yv[v * 4 + i] = float(yt);
        }
        *(device vec<T, 4>*)(y_out + base + ulong(v * 4)) = ov;
    }
#else
    #pragma clang loop unroll(full)
    for (int v = 0; v < V4; ++v) {
        const vec<T, 4> xv = *(const device vec<T, 4>*)(x + base + ulong(v * 4));
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            yv[v * 4 + i] = float(xv[i]);
        }
    }
#endif

    float ss = 0.0f;
    #pragma clang loop unroll(full)
    for (int i = 0; i < EPT; ++i) {
        ss = fma(yv[i], yv[i], ss);
    }
    ss = simd_sum(ss);
    threadgroup float tg_ss[NSG_N];
    if (lane == 0u) tg_ss[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot = tg_ss[0] + tg_ss[1] + tg_ss[2] + tg_ss[3]
              + tg_ss[4] + tg_ss[5] + tg_ss[6] + tg_ss[7];
    const float inv = metal::rsqrt(tot / float(H) + eps[0]);

    float nv[EPT];
    float nsum = 0.0f;
    #pragma clang loop unroll(full)
    for (int v = 0; v < V4; ++v) {
        const vec<T, 4> nwv = *(const device vec<T, 4>*)(nw + w_off + ulong(v * 4));
        vec<T, 4> out_n;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            const T nt = T(yv[v * 4 + i] * inv * (1.0f + float(nwv[i])));
            out_n[i] = nt;
            const float nf = float(nt);
            nv[v * 4 + i] = nf;
            nsum += nf;
        }
        *(device vec<T, 4>*)(xn + base + ulong(v * 4)) = out_n;
    }

#if HAS_INJ
    const uint g = s * uint(H_GROUPS) + (t * uint(EPT)) / 64u;
    const ulong K_GROUPS = ulong(K / 64);
    const device uchar* iw_bytes = (const device uchar*)inj_w;
    threadgroup float tg_inj[NSG_N * 4];
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
        const ulong row_w = ulong(j) * ulong(K) + w_off;
        const ulong row_g = ulong(j) * K_GROUPS + ulong(g);
        const float sc = float(inj_s[row_g]);
        const float bi = float(inj_b[row_g]);
        float dot = 0.0f;
        #pragma clang loop unroll(full)
        for (int v = 0; v < V4; ++v) {
            const uint word = *(const device uint*)(iw_bytes + row_w + ulong(v * 4));
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                dot = fma(nv[v * 4 + i], float((word >> (8 * i)) & 0xFFu), dot);
            }
        }
        float p = simd_sum(fma(sc, dot, bi * nsum));
        if (lane == 0u) tg_inj[sg * 4u + uint(j)] = p;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < 4u) {
        float acc = 0.0f;
        #pragma clang loop unroll(full)
        for (int k = 0; k < NSG_N; ++k) acc += tg_inj[k * 4 + int(t)];
        inj_part[ulong(row) * ulong(HC * 4) + ulong(s) * 4ul + ulong(t)] = acc;
    }
#endif
"""

_DOWN_SPLITK_SRC = r"""
    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    constexpr int GROUPS = K / 64;
    constexpr int G_PER_SK = GROUPS / SK;

    const int n0 = int(threadgroup_position_in_grid.y) * 32;
    const int z_idx = int(threadgroup_position_in_grid.z);
    const int m_tile = z_idx / SK;
    const int sk = z_idx % SK;
    const int m0 = m_tile * 16;
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;

    const short2 coord = Frag::get_coord();
    const int fm = coord.y;
    const int fn = coord.x;
    const int q4 = fn >> 2;

    Frag::dtype_frag_t<float> acc[2];
    acc[0] = Frag::dtype_frag_t<float>(0);
    acc[1] = Frag::dtype_frag_t<float>(0);

    const device uchar* wrow[2][2];
    const device T* srow[2][2];
    const device T* brow[2][2];
    OMLX_NAX_UNROLL
    for (int f = 0; f < 2; ++f) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const ulong row = ulong(n0 + f * 16 + fm + 8 * i);
            wrow[f][i] = (const device uchar*)down_w + row * ulong(K) + ulong(16 * q4);
            srow[f][i] = down_s + row * ulong(GROUPS);
            brow[f][i] = down_b + row * ulong(GROUPS);
        }
    }

    const device T* xrow[2];
    OMLX_NAX_UNROLL
    for (int i = 0; i < 2; ++i) {
        const ulong m_row = ulong(min(m0 + fm + 8 * i, M - 1));
        xrow[i] = xn + m_row * ulong(K) + ulong(16 * q4);
    }

    const int g_start = sk * G_PER_SK;
    const int g_end = g_start + G_PER_SK;
    for (int g = g_start + sg; g < g_end; g += NSG) {
        uint4 wv[2][2];
        float s[2][2], b[2][2];
        OMLX_NAX_UNROLL
        for (int f = 0; f < 2; ++f) {
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i) {
                wv[f][i] = *(const device uint4*)(wrow[f][i] + ulong(g) * 64ul);
                s[f][i] = float(srow[f][i][g]);
                b[f][i] = float(brow[f][i][g]);
            }
        }
        OMLX_NAX_UNROLL
        for (int j = 0; j < 4; ++j) {
            Frag::dtype_frag_t<T> B[2];
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2; ++f) {
                OMLX_NAX_UNROLL
                for (int i = 0; i < 2; ++i) {
                    const uint word = wv[f][i][j];
                    OMLX_NAX_UNROLL
                    for (int c = 0; c < 4; ++c) {
                        B[f][4 * i + c] = static_cast<T>(fma(s[f][i], float((word >> (8 * c)) & 0xFFu), b[f][i]));
                    }
                }
            }
            Frag::dtype_frag_t<T> A;
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i) {
                const vec<T, 4> xv = *(const device vec<T, 4>*)(xrow[i] + 64 * g + 4 * j);
                OMLX_NAX_UNROLL
                for (int c = 0; c < 4; ++c) A[4 * i + c] = xv[c];
            }
            Frag::mma(acc[0], acc[1], A, metal::false_type{}, B[0], B[1], metal::true_type{});
        }
    }

    if (NSG > 1) {
        threadgroup float red[(NSG > 1 ? NSG - 1 : 1) * 2 * 8 * 32];
        if (sg > 0) {
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2; ++f) {
                OMLX_NAX_UNROLL
                for (int e = 0; e < 8; ++e) {
                    red[(((sg - 1) * 2 + f) * 8 + e) * 32 + int(lane)] = acc[f][e];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg != 0) return;
        for (int k = 1; k < NSG; ++k) {
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2; ++f) {
                OMLX_NAX_UNROLL
                for (int e = 0; e < 8; ++e) {
                    acc[f][e] += red[((((k - 1) * 2 + f) * 8 + e) * 32) + int(lane)];
                }
            }
        }
    }

    const ulong sk_base = ulong(sk) * ulong(M * R);
    OMLX_NAX_UNROLL
    for (int i = 0; i < 2; ++i) {
        const int m = m0 + fm + 8 * i;
        if (m < M) {
            const ulong rb = sk_base + ulong(m) * ulong(R) + ulong(n0);
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2; ++f) {
                OMLX_NAX_UNROLL
                for (int c = 0; c < 4; ++c) {
                    parts[rb + ulong(f * 16 + fn + c)] = acc[f][4 * i + c];
                }
            }
        }
    }
"""

_UP_TAIL_SRC = r"""
    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    constexpr int GROUPS = R / 64;

    const int tg_y = int(threadgroup_position_in_grid.y);
    const int m_tile = int(threadgroup_position_in_grid.z);
    const int m0 = m_tile * 16;
    const int rows_here = min(16, M - m0);
    const int h0 = tg_y * 32;
    const int tid = int(thread_index_in_threadgroup);
    const int sg = int(simdgroup_index_in_threadgroup);
    const short2 coord = Frag::get_coord();
    const int fm = coord.y;
    const int fn = coord.x;
    const int q4 = fn >> 2;

    union TgBuf {
        T act[16 * R];
        float mix[4 * 8 * 32];
    };
    threadgroup TgBuf smem;

    const float inv_hc = 1.0f / float(HC);
    for (int ml = 0; ml < rows_here; ++ml) {
        const int m = m0 + ml;
        for (int r = tid; r < R; r += 128) {
            float sum = 0.0f;
            OMLX_NAX_UNROLL
            for (int sk = 0; sk < SK; ++sk) {
                sum += parts[(ulong(sk) * ulong(M) + ulong(m)) * ulong(R) + ulong(r)];
            }
            const float xd = float(T(sum)) * inv_hc;
            smem.act[ml * R + r] = T(xd * omlx_hc_sigmoid_f32(xd));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    Frag::dtype_frag_t<float> acc[2];
    acc[0] = Frag::dtype_frag_t<float>(0);
    acc[1] = Frag::dtype_frag_t<float>(0);

    const ulong stream_row_base = ulong(sg) * ulong(H) + ulong(h0);
    const device uchar* wrow[2][2];
    const device T* srow[2][2];
    const device T* brow[2][2];
    OMLX_NAX_UNROLL
    for (int f = 0; f < 2; ++f) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const ulong row = stream_row_base + ulong(f * 16 + fm + 8 * i);
            wrow[f][i] = (const device uchar*)up_w + row * ulong(R) + ulong(16 * q4);
            srow[f][i] = up_s + row * ulong(GROUPS);
            brow[f][i] = up_b + row * ulong(GROUPS);
        }
    }

    const int ml0 = min(fm, rows_here - 1);
    const int ml1 = min(fm + 8, rows_here - 1);

    OMLX_NAX_UNROLL
    for (int g = 0; g < GROUPS; ++g) {
        uint4 wv[2][2];
        float s[2][2], b[2][2];
        OMLX_NAX_UNROLL
        for (int f = 0; f < 2; ++f) {
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i) {
                wv[f][i] = *(const device uint4*)(wrow[f][i] + ulong(g) * 64ul);
                s[f][i] = float(srow[f][i][g]);
                b[f][i] = float(brow[f][i][g]);
            }
        }
        OMLX_NAX_UNROLL
        for (int j = 0; j < 4; ++j) {
            Frag::dtype_frag_t<T> B[2];
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2; ++f) {
                OMLX_NAX_UNROLL
                for (int i = 0; i < 2; ++i) {
                    const uint word = wv[f][i][j];
                    OMLX_NAX_UNROLL
                    for (int c = 0; c < 4; ++c) {
                        B[f][4 * i + c] = static_cast<T>(fma(s[f][i], float((word >> (8 * c)) & 0xFFu), b[f][i]));
                    }
                }
            }
            Frag::dtype_frag_t<T> A;
            const int k_off0 = ml0 * R + 64 * g + 16 * q4 + 4 * j;
            const int k_off1 = ml1 * R + 64 * g + 16 * q4 + 4 * j;
            OMLX_NAX_UNROLL
            for (int c = 0; c < 4; ++c) {
                A[c]     = smem.act[k_off0 + c];
                A[4 + c] = smem.act[k_off1 + c];
            }
            Frag::mma(acc[0], acc[1], A, metal::false_type{}, B[0], B[1], metal::true_type{});
        }
    }

    OMLX_NAX_UNROLL
    for (int i = 0; i < 2; ++i) {
        const int m_base = m0 + 8 * i;
        if (m_base >= M) break;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int m = m_base + fm;
        if (m < M) {
            const ulong xn_base = ulong(m) * ulong(K) + stream_row_base;
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2; ++f) {
                const int col_base = f * 16 + fn;
                const vec<T, 4> xnv = *(const device vec<T, 4>*)(xn + xn_base + ulong(col_base));
                OMLX_NAX_UNROLL
                for (int c = 0; c < 4; ++c) {
                    smem.mix[(sg * 8 + fm) * 32 + col_base + c] =
                        omlx_hc_sigmoid_f32(T(acc[f][4 * i + c])) * float(xnv[c]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int rh = min(8, M - m_base);
        for (int idx = tid; idx < rh * 32; idx += 128) {
            const int m_loc = idx >> 5;
            const int col = idx & 31;
            const float sum4 =
                  smem.mix[(0 * 8 + m_loc) * 32 + col]
                + smem.mix[(1 * 8 + m_loc) * 32 + col]
                + smem.mix[(2 * 8 + m_loc) * 32 + col]
                + smem.mix[(3 * 8 + m_loc) * 32 + col];
            mixed[ulong(m_base + m_loc) * ulong(H) + ulong(h0 + col)] = T(sum4 * inv_hc);
        }
    }

#if HAS_INJ
    if (tg_y == 0 && m_tile == 0 && tid < M * 4) {
        const int m = tid >> 2;
        const int j = tid & 3;
        const ulong base = ulong(m) * ulong(HC * 4) + ulong(j);
        const float sum4 = inj_part[base] + inj_part[base + 4ul]
                         + inj_part[base + 8ul] + inj_part[base + 12ul];
        inj_out[ulong(m) * 4ul + ulong(j)] = T(2.0f * omlx_hc_sigmoid_f32(T(sum4) * T(inv_hc)));
    }
#endif
"""


@cache
def _norm_kernel(has_write: bool, has_inj: bool):
    inputs = ["x"]
    if has_write:
        inputs += ["branch", "gate"]
    inputs += ["nw", "eps"]
    if has_inj:
        inputs += ["inj_w", "inj_s", "inj_b"]
    outputs = []
    if has_write:
        outputs.append("y_out")
    outputs.append("xn")
    if has_inj:
        outputs.append("inj_part")
    header = f"#define HAS_WRITE {int(has_write)}\n#define HAS_INJ {int(has_inj)}\n"
    return mx.fast.metal_kernel(
        name=f"omlx_hc_nax_verify_norm_w{int(has_write)}_i{int(has_inj)}",
        input_names=inputs,
        output_names=outputs,
        header=header,
        source=_NORM_INJ_SRC,
        ensure_row_contiguous=True,
    )


@cache
def _down_kernel():
    return mx.fast.metal_kernel(
        name="omlx_hc_nax_verify_down",
        input_names=["xn", "down_w", "down_s", "down_b"],
        output_names=["parts"],
        header=NAX_TILE_HEADER,
        source=_DOWN_SPLITK_SRC,
        ensure_row_contiguous=True,
    )


@cache
def _up_kernel(has_inj: bool):
    inputs = ["parts", "up_w", "up_s", "up_b", "xn"]
    outputs = ["mixed"]
    if has_inj:
        inputs.append("inj_part")
        outputs.append("inj_out")
    header = NAX_TILE_HEADER + _SIGMOID_HEADER + f"\n#define HAS_INJ {int(has_inj)}\n"
    return mx.fast.metal_kernel(
        name=f"omlx_hc_nax_verify_up_i{int(has_inj)}",
        input_names=inputs,
        output_names=outputs,
        header=header,
        source=_UP_TAIL_SRC,
        ensure_row_contiguous=True,
    )


def _q8_g64_ok(proj, dtype) -> bool:
    return (
        isinstance(proj, nn.QuantizedLinear)
        and proj.bits == 8
        and proj.group_size == 64
        and getattr(proj, "mode", "affine") == "affine"
        and "biases" in proj
        and "bias" not in proj
        and proj.scales.dtype == dtype
        and proj.biases.dtype == dtype
    )


def compatible(module, hyper_input: mx.array) -> bool:
    """Whether this HC site and row count can run the Metal 4 NAX verify pipeline."""
    if _DISABLED or hyper_input.ndim != 3 or hyper_input.dtype != mx.bfloat16:
        return False
    if not is_nax_available():
        return False
    hc = getattr(module, "hc_count", 0)
    hidden = getattr(module, "hidden_size", 0)
    lowrank = getattr(module, "hc_lowrank", 0)
    if hc != 4 or hidden % 256 != 0 or (hidden // 256) not in (4, 8, 16, 32):
        return False
    if lowrank % 64 != 0 or lowrank == 0 or lowrank > 512:
        return False
    width = hc * hidden
    if hyper_input.shape[-1] != width:
        return False
    rows = hyper_input.shape[0] * hyper_input.shape[1]
    if not (MIN_ROWS <= rows <= MAX_ROWS):
        return False
    down = module.get("input_mix_weight_down")
    up = module.get("input_mix_weight_up")
    norm = getattr(module, "hc_norm", None)
    if norm is None or getattr(norm, "weight", None) is None or norm.weight.dtype != mx.bfloat16:
        return False
    if not (_q8_g64_ok(down, mx.bfloat16) and _q8_g64_ok(up, mx.bfloat16)):
        return False
    inject = module.get("block_inject_weight")
    if inject is not None and not _q8_g64_ok(inject, mx.bfloat16):
        return False
    groups = width // 64
    if groups % 32 != 0:
        return False
    return True


def forward(module, hyper_input: mx.array, write=None):
    """Run the 3-launch Metal 4 NAX HC verify forward; returns None on fallback."""
    global _DISABLED, _ENGAGED_LOGGED
    try:
        hc, hidden, lowrank = module.hc_count, module.hidden_size, module.hc_lowrank
        width = hc * hidden
        lead = hyper_input.shape[:-1]
        rows = hyper_input.size // width
        nz = 1 if rows <= 16 else 2
        sk = 4 if nz == 1 else 2
        nsg = 8
        dtype = hyper_input.dtype
        flat = hyper_input.reshape(rows, width)

        down = module["input_mix_weight_down"]
        up = module["input_mix_weight_up"]
        inject = module.get("block_inject_weight")
        has_write = write is not None
        has_inj = inject is not None

        if has_write:
            branch, gate = write
            if not (
                isinstance(branch, mx.array)
                and isinstance(gate, mx.array)
                and branch.shape == (*lead, hidden)
                and gate.shape == (*lead, hc)
                and branch.dtype == dtype
                and gate.dtype == dtype
            ):
                return None

        eps = getattr(module, "_omlx_hc_nax_eps", None)
        if eps is None:
            eps = mx.array([float(module.hc_norm.eps)], dtype=mx.float32)
            module._omlx_hc_nax_eps = eps

        n_in = [flat]
        n_sh, n_dt = [], []
        if has_write:
            n_in += [branch.reshape(rows, hidden), gate.reshape(rows, hc)]
            n_sh.append((rows, width))
            n_dt.append(dtype)
        n_in += [module.hc_norm.weight, eps]
        n_sh.append((rows, width))
        n_dt.append(dtype)
        if has_inj:
            n_in += [inject.weight, inject.scales, inject.biases]
            n_sh.append((rows, hc, 4))
            n_dt.append(mx.float32)

        n_outs = _norm_kernel(has_write, has_inj)(
            inputs=n_in,
            template=[("T", dtype), ("K", width), ("H", hidden), ("HC", hc)],
            grid=(256, hc, rows),
            threadgroup=(256, 1, 1),
            output_shapes=n_sh,
            output_dtypes=n_dt,
        )
        idx = 0
        written = None
        if has_write:
            written = n_outs[idx]
            idx += 1
        xn = n_outs[idx]
        idx += 1
        inj_part = n_outs[idx] if has_inj else None

        parts = _down_kernel()(
            inputs=[xn, down.weight, down.scales, down.biases],
            template=[
                ("T", dtype),
                ("K", width),
                ("R", lowrank),
                ("M", rows),
                ("SK", sk),
                ("NSG", nsg),
            ],
            grid=(nsg * 32, lowrank // 32, sk * nz),
            threadgroup=(nsg * 32, 1, 1),
            output_shapes=[(sk, rows, lowrank)],
            output_dtypes=[mx.float32],
        )[0]

        u_in = [parts, up.weight, up.scales, up.biases, xn]
        u_sh, u_dt = [(rows, hidden)], [dtype]
        if has_inj:
            u_in.append(inj_part)
            u_sh.append((rows, hc))
            u_dt.append(dtype)

        u_outs = _up_kernel(has_inj)(
            inputs=u_in,
            template=[
                ("T", dtype),
                ("K", width),
                ("H", hidden),
                ("R", lowrank),
                ("HC", hc),
                ("M", rows),
                ("SK", sk),
            ],
            grid=(128, hidden // 32, nz),
            threadgroup=(128, 1, 1),
            output_shapes=u_sh,
            output_dtypes=u_dt,
        )
        mixed = u_outs[0].reshape(*lead, hidden)
        passthrough = hyper_input if written is None else written.reshape(hyper_input.shape)
        if not _ENGAGED_LOGGED:
            mx.eval(mixed)
            _ENGAGED_LOGGED = True
            logger.info("Qwen4 Metal 4 NAX hyper-connection verify engaged (M=%d)", rows)
        if not has_inj:
            return mixed if written is None else (mixed, passthrough)
        return mixed, passthrough, u_outs[1].reshape(*lead, hc)
    except Exception:
        _DISABLED = True
        logger.warning("Qwen4 Metal 4 NAX hyper-connection verify failed; fallback", exc_info=True)
        return None
