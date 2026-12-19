# SPDX-License-Identifier: Apache-2.0
"""Sorted MXFP4 up projection from packed expert rows."""

from functools import cache

import mlx.core as mx

from .. import m5_gather_qmm_nax as nax


# Use the mapped kernel with a single expert view based at this tile's expert.
# N stays the aligned activation stride, not the expert's packed row count.
_INIT = """
    const int first = offsets[desc.y];
    const int remaining = offsets[desc.y + 1u] - first - y_col;
    if (remaining <= 0) return;
    desc.y = 0u;
    const device uint32_t* w = packed_w + size_t(first) * 192;
    Q q{remaining - 1, scales + size_t(first) * 48};
"""

_RESTORE = """
    const uint col = thread_position_in_grid.x;
    const uint row = thread_position_in_grid.y;
    const int rank = ranks[idx[row] * 7168u + col];
    dst[size_t(row) * 7168u + col] = rank < 0
        ? T(0) : src[size_t(row) * src_shape[2] + uint(rank)];
"""


def _header():
    # Both schedules share TileLoader. Clamp only the source row (words and
    # scales); duplicate tail lanes have distinct destinations and no rank.
    header = nax._MM_HEADER
    fp4 = "struct Fp4Q {"
    offset = "const size_t w_off = PAIR ? size_t(pair_row(row, half_n)) : size_t(row);"
    if header.count(fp4) != 1 or header.count(offset) != 1:
        raise RuntimeError("Unexpected NAX FP4 tile loader")
    return header.replace(fp4, fp4 + "\n  int last_row;").replace(
        offset, "const size_t w_off = size_t(min(int(row), q_.last_row));"
    )


@cache
def _kernels():
    headers = nax._read_mlx_headers(nax._MLX_MM_HEADERS)
    scan = nax._get_kernel("scan")
    if headers is None or scan is None:
        raise RuntimeError("NAX sorted gather kernels unavailable")
    mm = mx.fast.metal_kernel(
        name="ml5_compact_up_nax",
        input_names=[
            "x",
            "packed_w",
            "scales",
            "tiles",
            "tile_count",
            "params",
            "rmap",
            "offsets",
        ],
        output_names=["y"],
        header=headers + _header(),
        source=nax._mm_source(nax._FP_MM_Q[0], _INIT, mapped=True),
    )
    restore = mx.fast.metal_kernel(
        name="ml5_compact_up_restore_rows",
        input_names=["src", "idx", "ranks"],
        output_names=["dst"],
        source=_RESTORE,
    )
    return scan, mm, restore


def project_up(x_tok, row_map, idx, w1, s1, offsets, ranks, cap):
    """Return sorted BF16 preactivations in original channel order, dead columns zero."""
    scan, mm, restore = _kernels()
    m, e = idx.size, offsets.size - 1
    plan = nax._plan(m, e, 1536, 7168)
    bm = plan.bm
    max_tiles = (m + bm - 1) // bm + min(e, m)
    tiles, tile_count = scan(
        inputs=[idx, mx.array([m, e, max_tiles], dtype=mx.int32)],
        template=[("BM", bm), ("MAXE", nax._MAX_EXPERTS)],
        grid=(1024, 1, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[(max_tiles * 4,), (1,)],
        output_dtypes=[mx.uint32, mx.uint32],
    )
    cols = (cap + nax._BN - 1) // nax._BN
    stride = cols * nax._BN
    gx, gy = cols, max_tiles
    if plan.gx:
        gx = plan.gx
        gy = ((max_tiles + gx - 1) // gx) * cols
    params = mx.array([stride, 1536], dtype=mx.int32)
    (packed,) = mm(
        inputs=[x_tok, w1, s1, tiles, tile_count, params, row_map, offsets],
        template=[
            ("T", x_tok.dtype),
            ("GS", 32),
            ("SCHED", plan.sched),
            ("ALIGN_N", True),
            ("ALIGN_K", True),
            ("BM", bm),
            ("BK", plan.bk),
            ("GX", plan.gx),
            ("PAD", plan.pad),
        ],
        grid=(gx * 32, gy * nax._WN, bm // 32),
        threadgroup=(32, nax._WN, bm // 32),
        output_shapes=[(m, 1, stride)],
        output_dtypes=[x_tok.dtype],
    )
    return restore(
        inputs=[packed, idx, ranks],
        template=[("T", x_tok.dtype)],
        grid=(7168, m, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(m, 1, 7168)],
        output_dtypes=[x_tok.dtype],
    )[0]
