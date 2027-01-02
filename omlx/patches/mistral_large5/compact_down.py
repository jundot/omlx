# SPDX-License-Identifier: Apache-2.0
"""Sorted NAX down projection from the packed Flash MXFP4 bank."""

from functools import cache

import mlx.core as mx

from .. import m5_gather_qmm_nax as nax

_K = 7168
_N = 1536

_LOADER = r"""
namespace omlx_gqmm {

struct DownQ {
  using WT = Fp4Q<32>::WT;
  STEEL_CONST int kGroup = 32;
  STEEL_CONST int kBits = 4;
  Fp4Q<32> fp;
  const device uint* segments;
  uint base;
  uint stride;

  METAL_FUNC void advance(const size_t n) thread {
    fp.advance(n);
  }
};

template <typename G>
struct TileLoader<DownQ, G, false> {
  using FP = Fp4Q<32>;
  using WT = FP::WT;
  STEEL_CONST int kBKP = G::kBK + 16 / sizeof(WT);
  STEEL_CONST int kSegments = G::kVPT / 16;
  STEEL_CONST int kGroups = (kSegments + 1) / 2;
  static_assert(G::kVPT == 16 || G::kVPT == 32 || G::kVPT == 64, "loader geometry");

  const device uint* src;
  DownQ q;
  const short row;
  const short col;
  uint meta[kSegments];
  uint data[kSegments][3];
  FP::P p[kGroups];

  METAL_FUNC TileLoader(
      const device uint8_t* w, const int K, thread const DownQ& bank,
      const uint lid, const int) thread
      : q(bank),
        row(short((lid % G::kLT) / G::kTPR)),
        col(short((lid % G::kTPR) * G::kVPT)) {
    // Inactive loader lanes in a 96-row tile must still form valid pointers.
    src = (const device uint*)w + q.base + uint(row) * q.stride;
    q.advance(size_t(row) * (K / 32));
  }

  METAL_FUNC void fetch(const int kb) thread {
    const int k = kb * G::kBK + col;
    STEEL_PRAGMA_UNROLL
    for (short g = 0; g < kGroups; ++g) {
      p[g] = q.fp.params(k / 32 + g);
    }
    STEEL_PRAGMA_UNROLL
    for (short s = 0; s < kSegments; ++s) {
      const uint entry = q.segments[k / 16 + s];
      meta[s] = entry;
      const uint word = (entry & 65535u) >> 3u;
      // Even the first word can be one past the row for trailing empty masks.
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < 3; ++j) {
        data[s][j] = src[min(word + uint(j), q.stride - 1u)];
      }
    }
  }

  METAL_FUNC void store(threadgroup WT* Ws) const thread {
    threadgroup WT* dst = Ws + row * kBKP + col;
    STEEL_PRAGMA_UNROLL
    for (short s = 0; s < kSegments; ++s) {
      const uint mask = meta[s] >> 16u;
      STEEL_PRAGMA_UNROLL
      for (short h = 0; h < 2; ++h) {
        const uint begin = (meta[s] & 7u) + (h ? popcount(mask & 255u) : 0u);
        const uint lo = begin < 8u ? data[s][0] : data[s][1];
        const uint hi = begin < 8u ? data[s][1] : data[s][2];
        const uint shift = (begin & 7u) * 4u;
        const uint aligned = (lo >> shift) | (shift ? hi << (32u - shift) : 0u);
        const uint bits = mask >> (h * 8);
        vec<WT, 8> v;
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < 8; ++j) {
          const uint bit = 1u << j;
          const uint rank = popcount(bits & (bit - 1u));
          const uint code = (bits & bit) ? (aligned >> (4u * rank)) & 15u : 0u;
          v[j] = FP::dq(p[s / 2], code);
        }
        *(threadgroup vec<WT, 8>*)(dst + s * 16 + h * 8) = v;
      }
    }
  }

  METAL_FUNC void zero(threadgroup WT* Ws) const thread {
    threadgroup WT* dst = Ws + row * kBKP + col;
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < G::kVPT; ++j) dst[j] = WT(0);
  }
};

} // namespace omlx_gqmm
"""

_COLUMN_LOADER = r"""
namespace omlx_gqmm {

// Column-major bank (see column_down): a live column's 1536 codes are one row of
// 192 words, and the scale bytes are stored by 32-column group. DENSE: every
// column is live, so a column's rank is its index and segments is not read.
template <bool DENSE>
struct ColQ {
  using WT = Fp4Q<32>::WT;
  STEEL_CONST int kGroup = 32;
  STEEL_CONST int kBits = 4;
  const device uint* scales;
  const device uint* segments;
  uint base;
  uint scale_base;
  uint last;

  METAL_FUNC void advance(const size_t) thread {}
};

// A loader thread owns eight consecutive rows of kVPT / 8 adjacent tile columns:
// one word of each column holds the eight rows' codes, and two words hold their
// scale bytes, so each row's values are stored as one run. Scale bytes are at
// most 240 (column_down.supported), which keeps 2^14 * 2^(e - 127) a plain
// exponent.
template <typename G, bool DENSE>
struct TileLoader<ColQ<DENSE>, G, false> {
  using FP = Fp4Q<32>;
  using WT = FP::WT;
  STEEL_CONST int kBKP = G::kBK + 16 / sizeof(WT);
  STEEL_CONST int kCols = G::kVPT / 8;
  static_assert(G::kVPT == 16 || G::kVPT == 32 || G::kVPT == 64, "loader geometry");

  const device uint* src;
  ColQ<DENSE> q;
  const short row;
  const short col;
  uint data[kCols];
  uint scale[2];

  METAL_FUNC TileLoader(
      const device uint8_t* w, const int, thread const ColQ<DENSE>& bank,
      const uint lid, const int) thread
      : q(bank),
        row(short(((lid % G::kLT) % 8) * 8)),
        col(short(((lid % G::kLT) / 8) * kCols)) {
    src = (const device uint*)w + q.base + uint(row >> 3);
    q.scale_base += uint(row >> 2);
  }

  METAL_FUNC void fetch(const int kb) thread {
    const uint k = uint(kb * G::kBK + col);
    const uint at = q.scale_base + (k >> 5u) * 384u;
    scale[0] = q.scales[at];
    scale[1] = q.scales[at + 1u];
    if constexpr (DENSE) {
      STEEL_PRAGMA_UNROLL
      for (short c = 0; c < kCols; ++c) data[c] = src[(k + uint(c)) * 192u];
    } else {
      const uint entry = q.segments[k >> 4u];
      const uint mask = entry >> 16u;
      STEEL_PRAGMA_UNROLL
      for (short c = 0; c < kCols; ++c) {
        const uint bit = (k & 15u) + uint(c);
        // A dead column past the expert's last live one must still read in bounds.
        const uint rank =
            min((entry & 65535u) + popcount(mask & ((1u << bit) - 1u)), q.last);
        const uint word = src[rank * 192u];
        data[c] = ((mask >> bit) & 1u) != 0u ? word : 0u;
      }
    }
  }

  METAL_FUNC void store(threadgroup WT* Ws) const thread {
    threadgroup WT* dst = Ws + row * kBKP + col;
    // Fp4Q::dq_word of each column's word, every row with its own scale.
    constexpr uint kValue = 0x0E000E00u;
    constexpr uint kSign = 0x80008000u;
    float ps[8];
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < 8; ++j) {
      const uint e = (scale[j >> 2] >> uint((j & 3) * 8)) & 255u;
      ps[j] = as_type<float>((e + 14u) << 23u);
    }
    vec<WT, kCols> v[8];
    STEEL_PRAGMA_UNROLL
    for (short c = 0; c < kCols; ++c) {
      const uint w = data[c];
      const half2 h0 = as_type<half2>(((w << 9) & kValue) | ((w << 12) & kSign));
      const half2 h1 = as_type<half2>(((w << 5) & kValue) | ((w << 8) & kSign));
      const half2 h2 = as_type<half2>(((w << 1) & kValue) | ((w << 4) & kSign));
      const half2 h3 = as_type<half2>(((w >> 3) & kValue) | (w & kSign));
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < 2; ++i) {
        v[i * 4][c] = static_cast<WT>(ps[i * 4] * float(h0[i]));
        v[i * 4 + 1][c] = static_cast<WT>(ps[i * 4 + 1] * float(h1[i]));
        v[i * 4 + 2][c] = static_cast<WT>(ps[i * 4 + 2] * float(h2[i]));
        v[i * 4 + 3][c] = static_cast<WT>(ps[i * 4 + 3] * float(h3[i]));
      }
    }
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < 8; ++j) {
      *(threadgroup vec<WT, kCols>*)(dst + j * kBKP) = v[j];
    }
  }

  METAL_FUNC void zero(threadgroup WT* Ws) const thread {
    threadgroup WT* dst = Ws + row * kBKP + col;
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < 8; ++j) {
      STEEL_PRAGMA_UNROLL
      for (short c = 0; c < kCols; ++c) dst[j * kBKP + c] = WT(0);
    }
  }
};

} // namespace omlx_gqmm
"""

_COLUMN_INIT = r"""const uint start = uint(offsets[desc.y]);
    Q q{(const device uint*)scales, segments + desc.y * 448u,
        start * 192u + uint(y_col) / 8u, desc.y * 86016u + uint(y_col) / 4u,
        uint(offsets[desc.y + 1u]) - start - 1u};"""

_INIT = r"""const uint start = uint(offsets[desc.y]);
    const uint stride = (uint(offsets[desc.y + 1u]) - start) / 8u;
    Q q{omlx_gqmm::Fp4Q<32>{scales}, segments + desc.y * 448u,
        start * 192u + uint(y_col) * stride, stride};"""


def _header() -> str:
    header = nax._MM_HEADER
    for anchor, replacement, count in (
        ("w + w_row * K_w, K, q,", "w, K, q,", 2),
        ("if (!ALIGN_K) {", "if constexpr (!ALIGN_K) {", 1),
    ):
        if header.count(anchor) != count:
            raise RuntimeError(f"NAX compact down header mismatch: {anchor}")
        header = header.replace(anchor, replacement)
    return header + _LOADER


@cache
def _kernel(columns: bool = False):
    mlx_src = nax._read_mlx_headers(nax._MLX_MM_HEADERS)
    if mlx_src is None:
        raise RuntimeError("MLX NAX headers unavailable for compact down")
    name, loader, bank, init = "ml5_compact_nax_down", "", "DownQ", _INIT
    if columns:
        name, loader, bank, init = (
            "ml5_column_nax_down",
            _COLUMN_LOADER,
            "ColQ<DENSE>",
            _COLUMN_INIT,
        )
    return mx.fast.metal_kernel(
        name=name,
        input_names=[
            "x",
            "w",
            "scales",
            "offsets",
            "segments",
            "tiles",
            "tile_count",
            "params",
        ],
        output_names=["y"],
        header=mlx_src + _header() + loader,
        source=nax._mm_source(f"using Q = omlx_gqmm::{bank};", init, mapped=False),
    )


def project_down(
    h: mx.array,
    idx: mx.array,
    w2: mx.array,
    s2: mx.array,
    offsets: mx.array,
    segments: mx.array,
    columns: bool = False,
    dense: bool = False,
) -> mx.array:
    """Project sorted BF16 [M,1,7168] in original K order to [M,1,1536].

    The router supplies contiguous runs of valid uint32 IDs and zero dead
    activations. The other four arrays come from pack_experts, without ranks.
    With ``columns`` the bank is column-major (see ``column_down``); the weight
    tiles, and so the outputs, are the same. ``dense`` says that such a bank
    keeps every column, so its segments need not be read.
    """
    rows, experts = idx.size, offsets.size - 1
    plan = nax._plan(rows, experts, _K, _N)
    if _K % plan.bk or _N % nax._BN:
        raise ValueError("Compact down requires full K and N tiles")
    scan = nax._get_kernel("scan")
    if scan is None:
        raise RuntimeError("NAX tile scan unavailable for compact down")
    bm = plan.bm
    max_tiles = (rows + bm - 1) // bm + min(experts, rows)
    tiles, tile_count = scan(
        inputs=[idx, mx.array([rows, experts, max_tiles], dtype=mx.int32)],
        template=[("BM", bm), ("MAXE", nax._MAX_EXPERTS)],
        grid=(1024, 1, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[(max_tiles * 4,), (1,)],
        output_dtypes=[mx.uint32, mx.uint32],
    )
    cols = _N // nax._BN
    gx, gy = cols, max_tiles
    if plan.gx:
        gx = plan.gx
        gy = ((max_tiles + gx - 1) // gx) * cols
    return _kernel(columns)(
        inputs=[
            h,
            w2,
            s2,
            offsets,
            segments,
            tiles,
            tile_count,
            mx.array([_N, _K], dtype=mx.int32),
        ],
        template=[
            ("T", mx.bfloat16),
            ("SCHED", plan.sched),
            ("ALIGN_N", True),
            ("ALIGN_K", True),
            ("BM", bm),
            ("BK", plan.bk),
            ("GX", plan.gx),
            ("PAD", plan.pad),
        ]
        + ([("DENSE", dense)] if columns else []),
        grid=(gx * 32, gy * nax._WN, bm // 32),
        threadgroup=(32, nax._WN, bm // 32),
        output_shapes=[(rows, 1, _N)],
        output_dtypes=[mx.bfloat16],
    )[0]
