# SPDX-License-Identifier: Apache-2.0
"""Sorted expert matmuls for M2-class GPUs, compiled at runtime.

MLX's sorted ``gather_qmm`` dequantizes every weight tile into threadgroup
memory between two barriers. At MoE prefill sizes an expert has only tens of
rows to spread that cost over, and partial tiles leave whole simdgroups idle.

Here every simdgroup works alone on a tile of up to 32 rows of one expert by
32 output columns: it dequantizes its weights straight into registers, 32
weights per load, and runs only the 8-row blocks that hold rows. There is no
threadgroup memory and no barrier. The gate/up product applies its SwiGLU
before the store and reads the token rows through the row map, so neither the
replicated rows nor the split product is written.

Only float16 activations take this route: M2 emulates bfloat16, and there the
register dequantization loses to MLX's kernel.
"""

from __future__ import annotations

import mlx.core as mx

from omlx.utils.hardware import get_apple_gpu_generation

from .m5_gather_qmm import _swiglu_limit
from .m5_gather_qmm_nax import _SCAN_HEADER, _SCAN_SOURCE

_TILE_ROWS = 32
_TILE_COLS = 32
_SIMDGROUPS = 4
_SCAN_THREADS = 256
_MAX_EXPERTS = 2048

_HEADER = r"""
using namespace metal;

#define OMLX_UNROLL _Pragma("clang loop unroll(full)")

namespace omlx_m2 {

typedef vec<float, 2> frag;
typedef simdgroup_matrix<float, 8, 8> mat;

METAL_FUNC thread frag& elems(thread mat& m) {
  return reinterpret_cast<thread frag&>(m.thread_elements());
}

// Weight `lane_k` of each of the four 8-weight packs that start at `pack`.
template <typename T, int BITS>
METAL_FUNC vec<T, 4> load_packs(
    const device uint32_t* row, int pack, ushort lane_k) {
  if (BITS == 4) {
    const uint4 v = *(const device packed_uint4*)(row + pack);
    return vec<T, 4>((v >> (uint(lane_k) * 4)) & 15u);
  }
  const uint4 a = *(const device packed_uint4*)(row + 2 * pack);
  const uint4 b = *(const device packed_uint4*)(row + 2 * pack + 4);
  const uint4 v = (lane_k & 4) ? uint4(a.yw, b.yw) : uint4(a.xz, b.xz);
  return vec<T, 4>((v >> (uint(lane_k & 3) * 8)) & 255u);
}

template <int NR, int NC, bool SWIGLU, int BITS, int GS, typename T, typename RowMap>
METAL_FUNC void expert_tile(
    const device T* x,
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    device T* out,
    RowMap row_of,
    const int row0,
    const int rows,
    const size_t expert_row,
    const int col0,
    const int N,
    const int K,
    const short2 pos) {
  mat C[NR][NC];
  const device T* xp[NR];
  OMLX_UNROLL for (short i = 0; i < NR; i++) {
    OMLX_UNROLL for (short j = 0; j < NC; j++) C[i][j] = mat(0.0f);
    xp[i] = x + size_t(row_of(row0 + min(i * 8 + pos.y, rows - 1))) * K + pos.x;
  }
  const int w_stride = K * BITS / 32;
  const int groups = K / GS;
  const device uint32_t* wp[NC];
  const device T* sp[NC];
  const device T* bp[NC];
  OMLX_UNROLL for (short j = 0; j < NC; j++) {
    // SwiGLU tiles alternate 8 gate columns with their 8 up columns.
    const int col = SWIGLU
        ? col0 / 2 + (j / 2) * 8 + pos.x + ((j & 1) ? N / 2 : 0)
        : col0 + j * 8 + pos.x;
    const size_t row = expert_row + col;
    wp[j] = w + row * w_stride;
    sp[j] = scales + row * groups;
    bp[j] = biases + row * groups;
  }
  for (int g = 0; g < groups; g++) {
    vec<T, 2> s[NC], b[NC];
    OMLX_UNROLL for (short j = 0; j < NC; j++) {
      s[j] = vec<T, 2>(sp[j][g], sp[j][g + groups]);
      b[j] = vec<T, 2>(bp[j][g], bp[j][g + groups]);
    }
    for (int h = 0; h < GS / 32; h++) {
      const int k0 = g * GS + h * 32;
      vec<T, 4> q0[NC], q1[NC];
      OMLX_UNROLL for (short j = 0; j < NC; j++) {
        q0[j] = load_packs<T, BITS>(wp[j], k0 / 8, pos.y);
        q1[j] = load_packs<T, BITS>(wp[j] + w_stride, k0 / 8, pos.y);
      }
      OMLX_UNROLL for (short z = 0; z < 4; z++) {
        mat A[NR], B[NC];
        OMLX_UNROLL for (short i = 0; i < NR; i++) {
          const device T* a = xp[i] + k0 + z * 8;
          elems(A[i]) = frag(a[0], a[1]);
        }
        OMLX_UNROLL for (short j = 0; j < NC; j++) {
          elems(B[j]) = frag(vec<T, 2>(q0[j][z], q1[j][z]) * s[j] + b[j]);
        }
        OMLX_UNROLL for (short i = 0; i < NR; i++) {
          OMLX_UNROLL for (short j = 0; j < NC; j++) {
            simdgroup_multiply_accumulate(C[i][j], A[i], B[j], C[i][j]);
          }
        }
      }
    }
  }
  OMLX_UNROLL for (short i = 0; i < NR; i++) {
    const int r = i * 8 + pos.y;
    if (r >= rows) continue;
    if (SWIGLU) {
      OMLX_UNROLL for (short j = 0; j < NC / 2; j++) {
        const frag gate = elems(C[i][2 * j]);
        const frag y = gate / (1.0f + exp(-gate)) * elems(C[i][2 * j + 1]);
        device T* d = out + size_t(row0 + r) * (N / 2) + col0 / 2 + j * 8 + pos.x;
        d[0] = T(y[0]);
        d[1] = T(y[1]);
      }
    } else {
      OMLX_UNROLL for (short j = 0; j < NC; j++) {
        const frag y = elems(C[i][j]);
        device T* d = out + size_t(row0 + r) * N + col0 + j * 8 + pos.x;
        d[0] = T(y[0]);
        d[1] = T(y[1]);
      }
    }
  }
}

} // namespace omlx_m2
"""


def _source(row_of: str) -> str:
    cases = "".join(
        f"""
    case {n}:
      omlx_m2::expert_tile<{n}, NC, SWIGLU, BITS, GS>(
          x, w, scales, biases, out, row_of, t.x, t.z, expert_row, col0, N, K, pos);
      break;"""
        for n in range(1, _TILE_ROWS // 8 + 1)
    )
    return f"""
  const uint tile = thread_position_in_grid.y;
  if (tile >= tile_count[0]) return;
  const uint4 t = ((const device uint4*)tiles)[tile];
  const int N = dims[0];
  const int K = dims[1];
  const ushort lane = thread_index_in_simdgroup;
  const short quad = lane / 4;
  const short2 pos = short2(
      (quad & 2) * 2 + (lane % 2) * 2, (quad & 4) + (lane / 2) % 4);
  const int col0 = int(thread_position_in_grid.x / 32) * NC * 8;
  const size_t expert_row = size_t(t.y) * N;
  const auto row_of = [&](int r) -> uint {{ return {row_of}; }};
  switch ((t.z + 7) / 8) {{{cases}
  }}
"""


_INPUTS = ["x", "w", "scales", "biases", "tiles", "tile_count", "dims"]
_scan = mx.fast.metal_kernel(
    name="omlx_m2_expert_tiles",
    input_names=["idx", "params"],
    output_names=["tiles", "tile_count"],
    source=_SCAN_SOURCE,
    header=_SCAN_HEADER,
)
_gather = mx.fast.metal_kernel(
    name="omlx_m2_gather_qmm",
    input_names=_INPUTS,
    output_names=["out"],
    source=_source("uint(r)"),
    header=_HEADER,
)
_gather_mapped = mx.fast.metal_kernel(
    name="omlx_m2_gather_qmm_mapped",
    input_names=[*_INPUTS, "row_map"],
    output_names=["out"],
    source=_source("row_map[r]"),
    header=_HEADER,
)


def _supported(proj, dtype) -> bool:
    if dtype != mx.float16 or "bias" in proj:
        return False
    if getattr(proj, "mode", None) != "affine" or proj.bits not in (4, 8):
        return False
    experts, columns, _ = proj.weight.shape
    return (
        proj.group_size in (32, 64, 128)
        and proj.scales.dtype == dtype
        and experts <= _MAX_EXPERTS
        and columns % (_TILE_COLS * _SIMDGROUPS) == 0
    )


def _tiles(indices: mx.array, experts: int):
    rows = indices.size
    limit = (rows + _TILE_ROWS - 1) // _TILE_ROWS + min(experts, rows)
    tiles, count = _scan(
        inputs=[indices, mx.array([rows, experts, limit], dtype=mx.int32)],
        template=[("BM", _TILE_ROWS), ("MAXE", _MAX_EXPERTS)],
        grid=(_SCAN_THREADS, 1, 1),
        threadgroup=(_SCAN_THREADS, 1, 1),
        output_shapes=[(limit * 4,), (1,)],
        output_dtypes=[mx.uint32, mx.uint32],
    )
    return tiles, count, limit


def _matmul(proj, x, rows, tiles, row_map=None, swiglu=False):
    tiles, count, limit = tiles
    columns = proj.weight.shape[1]
    inputs = [x, proj.weight, proj.scales, proj.biases, tiles, count]
    inputs.append(mx.array([columns, x.shape[-1]], dtype=mx.int32))
    if row_map is not None:
        inputs.append(row_map)
    return (_gather if row_map is None else _gather_mapped)(
        inputs=inputs,
        template=[
            ("T", x.dtype),
            ("BITS", proj.bits),
            ("GS", proj.group_size),
            ("NC", _TILE_COLS // 8),
            ("SWIGLU", swiglu),
        ],
        grid=(32 * (columns // _TILE_COLS), limit, 1),
        threadgroup=(32 * _SIMDGROUPS, 1, 1),
        output_shapes=[(rows, 1, columns // 2 if swiglu else columns)],
        output_dtypes=[x.dtype],
    )[0]


def sorted_switch(switch_mlp, x_tok, row_map, indices):
    """The routed experts' output for the sorted routes, or None.

    Takes ``moe_routes.sort_routes``'s token rows, row map and sorted expert
    indices for a ``SwitchGLU`` whose gate and up are fused in
    ``gate_up_proj``. Returns None off M2-class GPUs, for a dtype or layout the
    kernel does not cover, or below 32 routes per expert on average.
    """
    if get_apple_gpu_generation() != 14:
        return None
    gate_up = getattr(switch_mlp, "gate_up_proj", None)
    if gate_up is None or _swiglu_limit(switch_mlp.activation) is not None:
        return None
    down = switch_mlp.down_proj
    if not (_supported(gate_up, x_tok.dtype) and _supported(down, x_tok.dtype)):
        return None
    experts, rows = gate_up.weight.shape[0], indices.size
    if rows < 32 * experts:
        return None
    tiles = _tiles(indices, experts)
    hidden = _matmul(gate_up, x_tok, rows, tiles, row_map=row_map, swiglu=True)
    return _matmul(down, hidden, rows, tiles)


__all__ = ["sorted_switch"]
