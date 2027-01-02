# SPDX-License-Identifier: Apache-2.0
#
# Adapted from MTPLX (mtplx/verify_kernels.py)
#   Copyright 2026 Youssof Altoukhi
#   Licensed under the Apache License, Version 2.0
#   https://github.com/youssofal/mtplx
#   "Powered by MTPLX by Youssof Altoukhi"
#
# The split-K and multi-simdgroup (msg) kernel morphologies and their Metal
# source generation below are ported from MTPLX. The simdgroup-matrix tile
# kernel (``mma``) for 8..32 rows is adapted from dflash-mlx
# (dflash_mlx/verify_qmm.py, Copyright 2026 bstnxbt, Apache-2.0). The oMLX
# integration — thread-local armed routing through ``nn.QuantizedLinear``,
# the hybrid dispatch, and the row/N-floor gating — is original to oMLX.
#
# The ``sg8`` kernels' ``128 + q`` weight operand bits and per-group input
# sum correction are adapted from Splash
# (runtime/metal/kernels/decode/linear_q4_sgmatrix.metal, Apache-2.0,
# https://github.com/incoai/splash).
"""Verify-shape quantized-matmul kernels for native MTP.

Speculative verify multiplies a skinny row batch (M = 1 + draft depth)
against the model's quantized weights. Stock MLX qmm is tuned for M=1
(decode) and large-M (prefill); at M=3..6 it pays a steep per-row penalty —
measured on Qwen3.6-27B/M3 Ultra the lm_head scales linearly (1.2ms at M=1 →
4.3ms at M=4) and the summed MLP/GDN projections add ~15ms per verify call.

Two kernel morphologies:

- split-K: grid y = N/4 column tiles, K reduction split across 2..4
  simdgroups with a threadgroup reduction. Wins in-context (mixed scheduling
  with attention/GDN kernels) — deep occupancy queues + latency hiding.
- msg (multi-simdgroup): one threadgroup carries NSG barrier-free
  simdgroups, each owning a BN=4 column tile with the full-K reduction
  lane-strided over pack-interleaved weight words. Wins on huge-N (lm_head)
  where the split-K tiny-tile grid thrashes the scheduler.

Dispatch: split-K everywhere, msg for N >= 100k, and for 7..24 rows (batched
verify: rows = requests x block) the ``mma`` tile kernel, which dequantizes
16-column weight tiles into threadgroup memory once and multiplies them
against every row with simdgroup matrices, so a batch of rows costs one pass
over the weights. Routing is armed only around the MTP verify forward via a
thread-local flag (set by
``omlx.patches.mlx_lm_mtp.batch_generator._call_backbone``) so nothing else
in the process sees the patched ``nn.QuantizedLinear``.

Numerics: fp32 accumulation in lane-strided K order differs from stock qmm
at bf16 tail-ULP level. Greedy outputs can therefore occasionally diverge
from the unrouted path (the token is still trunk-verified — the divergence
class is the same as any kernel change).

Supported: 4-bit and 8-bit affine, group_size in {32, 64, 128}, bf16/fp16
activations, M in 3..6, K % 64 == 0, N % 4 == 0.
The mma path takes 2-, 3-, 4-, 5-, 6- and 8-bit affine, M in 7..24.
It needs K % 256 == 0 and N % 16 == 0. Everything else falls back to stock.

On M5 (NAX) GPUs, 4-, 5-, 6- and 8-bit group-64 weights with N >= 1024 take the
skinny tensor-unit kernel (``omlx.custom_kernels.nax_skinny_qmm``) at ``mma``'s
9..16-row shapes and at 17..48 rows. It reads each weight once for all rows.

Blocks of four to eight rows (DFlash and Lightning MTP verifies) take
``sg8`` instead: bf16 or fp16 rows, 2- to 6-bit weights, N >= 1024. Each lane builds its simdgroup-matrix
operands in registers from one packed word per 32 inputs (bf16 ``128 + q``,
exact), so no threadgroup dequant tile is needed; the group fold removes
``128 * sum(x)`` and applies scale and bias. The verifier's projection tuples
share one launch (``vk_group_sg8``, mixed 4/5-bit widths allowed) and the dense
MLP's gate/up/SiLU is one launch (``vk_swiglu_sg8``). On tensor-unit GPUs a single
projection below six rows stays on stock qmm, and the skinny kernel takes the
wide projections of this window where one timing on the running GPU finds it
clearly faster (``tensor_rows_route``).

The armed verifier also fuses each residual add with the next RMSNorm
(bit-exact to the separate ops) and submits the partial graph every few
layers, so the GPU starts while the host still builds the verify.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from functools import cache, wraps

import mlx.core as mx
import mlx.nn as nn

from omlx.custom_kernels import matrix_rows_qmm, nax_skinny_qmm, row_table_qmm
from omlx.custom_kernels.nax import is_nax_available
from omlx.utils.gpu_timing import faster_on_this_gpu

from . import m1_verify_mma, m1_verify_qmv

logger = logging.getLogger(__name__)

_KERNEL_CACHE: dict = {}
_ROUTE_ARMED = threading.local()

_MSG_NSG = 8  # simdgroups per threadgroup for the msg (lm_head) kernel

# Only route projections with N >= this. The vk kernels beat stock qmm on GPU
# time at every eligible shape, but each ``mx.fast.metal_kernel`` invocation
# pays more Python/dispatch overhead than the built-in fast path. With ~330
# projections per verify forward, routing the small GDN/attention shapes
# (~1.0x GPU win) costs more on the CPU than it saves; the large-N shapes are
# few calls with real wins (lm_head 2.6-3.3x at M=3-4).
_MIN_ROUTE_N = 16384
# The mma path wins from much smaller N because stock qmm reads the weights
# more than once (qmv_wide tiles) or wastes half a 32-row tile at these M.
_MIN_MMA_ROUTE_N = 4096
# On NAX GPUs stock MLX's tensor-unit qmm wins at 24 rows; mma still wins at 16.
_NAX_MMA_MAX_ROWS = 16
# Draft k/v and conv projections (N 1024..1280) also gain from sg8.
_MIN_SG8_ROUTE_N = 1024
_SG8_MIN_ROWS = 4
# On tensor-unit GPUs stock qmm beats sg8 for a single projection below 6 rows.
_SG8_SINGLE_MIN_ROWS_NAX = 6


def set_verify_qmm_armed(flag: bool, *, row_exact: bool = False) -> None:
    """Arm/disarm verify-qmm routing (MTP verify forwards only).

    ``row_exact`` arms the row-exact mode instead: every multi-row
    ``nn.QuantizedLinear`` call runs ``row_exact_qmv`` (one-row decode
    arithmetic per row) and the fast verify kernels below stay disarmed.
    """
    _ROUTE_ARMED.value = bool(flag) and not row_exact
    _ROUTE_ARMED.row_exact = bool(flag) and bool(row_exact)
    _ROUTE_ARMED.layers = 0


def _is_armed() -> bool:
    return getattr(_ROUTE_ARMED, "value", False)


def is_row_exact_armed() -> bool:
    """True inside a verify forward whose rows must equal serial decode rows."""
    return getattr(_ROUTE_ARMED, "row_exact", False)


# ---------------------------------------------------------------------------
# msg kernel — lm_head geometry.
# ---------------------------------------------------------------------------


def _fma_block(m: int, bits: int) -> str:
    per = 8 if bits == 4 else 4
    mask = "0xFu" if bits == 4 else "0xFFu"
    shift = 4 if bits == 4 else 8
    lines = [f"for (int ki = 0; ki < {per}; ++ki) {{"]
    for j in range(4):
        lines.append(
            f"    float w{j} = float((p{j} >> (ki * {shift})) & {mask}) * s{j} + b{j};"
        )
    for j in range(4):
        for r in range(m):
            lines.append(
                f"    acc[{j} * {m} + {r}] += "
                f"float(v{r}[ki{'' if bits == 4 else ' + koff'}]) * w{j};"
            )
    lines.append("}")
    return "\n            ".join(lines)


def _build_msg_kernel(m: int, bits: int, group_size: int, dtype, nsg: int):
    import mlx.core as mx

    key = ("msg", m, bits, group_size, dtype, nsg)
    if key in _KERNEL_CACHE:
        return _KERNEL_CACHE[key]

    xloads = "\n            ".join(
        f"Vec8 v{r} = xv[({r} * K + k_base) / 8];" for r in range(m)
    )
    if bits == 4:
        pack_setup = """
            int k_base = pack * 8;
            int gi = k_base / GS;
            uint32_t p0 = w_q[(n0 + 0) * K_by_p + pack];
            uint32_t p1 = w_q[(n0 + 1) * K_by_p + pack];
            uint32_t p2 = w_q[(n0 + 2) * K_by_p + pack];
            uint32_t p3 = w_q[(n0 + 3) * K_by_p + pack];
        """
        body = f"""
        for (int pack = int(lane); pack < K_by_p; pack += 32) {{
            {pack_setup}
            {xloads}
            float s0 = float(scales[(n0 + 0) * K_by_gs + gi]);
            float s1 = float(scales[(n0 + 1) * K_by_gs + gi]);
            float s2 = float(scales[(n0 + 2) * K_by_gs + gi]);
            float s3 = float(scales[(n0 + 3) * K_by_gs + gi]);
            float b0 = float(biases[(n0 + 0) * K_by_gs + gi]);
            float b1 = float(biases[(n0 + 1) * K_by_gs + gi]);
            float b2 = float(biases[(n0 + 2) * K_by_gs + gi]);
            float b3 = float(biases[(n0 + 3) * K_by_gs + gi]);
            _Pragma("unroll")
            {_fma_block(m, 4)}
        }}
        """
    else:
        body = f"""
        for (int pair = int(lane); pair < K_by_p; pair += 32) {{
            int k_base = pair * 8;
            int gi = k_base / GS;
            {xloads}
            _Pragma("unroll")
            for (int wsel = 0; wsel < 2; ++wsel) {{
                int koff = wsel * 4;
                uint32_t p0 = w_q[(n0 + 0) * (K / 4) + pair * 2 + wsel];
                uint32_t p1 = w_q[(n0 + 1) * (K / 4) + pair * 2 + wsel];
                uint32_t p2 = w_q[(n0 + 2) * (K / 4) + pair * 2 + wsel];
                uint32_t p3 = w_q[(n0 + 3) * (K / 4) + pair * 2 + wsel];
                float s0 = float(scales[(n0 + 0) * K_by_gs + gi]);
                float s1 = float(scales[(n0 + 1) * K_by_gs + gi]);
                float s2 = float(scales[(n0 + 2) * K_by_gs + gi]);
                float s3 = float(scales[(n0 + 3) * K_by_gs + gi]);
                float b0 = float(biases[(n0 + 0) * K_by_gs + gi]);
                float b1 = float(biases[(n0 + 1) * K_by_gs + gi]);
                float b2 = float(biases[(n0 + 2) * K_by_gs + gi]);
                float b3 = float(biases[(n0 + 3) * K_by_gs + gi]);
                _Pragma("unroll")
                {_fma_block(m, 8)}
            }}
        }}
        """

    n_acc = 4 * m
    source = f"""
        using namespace metal;
        constexpr int GS = {group_size};
        constexpr int NSG = {nsg};
        constexpr int MROWS = {m};

        uint sg = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int N = int(N_size);
        int K_by_p = {"K / 8" if bits == 4 else "K / 8"};
        int K_by_gs = K / GS;
        int n0 = (int(tg_n) * NSG + int(sg)) * 4;
        if (n0 + 3 >= N) {{ return; }}

        float acc[{n_acc}];
        _Pragma("unroll")
        for (int i = 0; i < {n_acc}; ++i) {{
            acc[i] = 0.0f;
        }}

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        {body}

        _Pragma("unroll")
        for (int i = 0; i < {n_acc}; ++i) {{
            acc[i] = simd_sum(acc[i]);
        }}

        if (lane < {n_acc}) {{
            int j = int(lane) / MROWS;
            int row = int(lane) - j * MROWS;
            y[row * N + n0 + j] = T(acc[int(lane)]);
        }}
    """

    dtype_tag = {mx.bfloat16: "bf16", mx.float16: "fp16"}.get(dtype, "unk")
    kernel = mx.fast.metal_kernel(
        name=f"omlx_vk_m{m}_q{bits}_nsg{nsg}_gs{group_size}_{dtype_tag}",
        input_names=["x", "w_q", "scales", "biases", "K_size", "N_size"],
        output_names=["y"],
        source=source,
    )
    _KERNEL_CACHE[key] = kernel
    return kernel


# ---------------------------------------------------------------------------
# split-K kernel — default.
# ---------------------------------------------------------------------------


def _pack_block(m: int, bits: int, sfx: str) -> str:
    p = f"pack{sfx}"
    lines = [f"int k_base{sfx} = {p} * 8;", f"int gi{sfx} = k_base{sfx} / GS;"]
    for r in range(m):
        lines.append(f"Vec8 v{sfx}_{r} = xv[({r} * K + k_base{sfx}) / 8];")
    if bits == 4:
        for j in range(4):
            lines.append(f"uint32_t p{sfx}_{j} = w_q[(n0 + {j}) * K_by_p + {p}];")
        for j in range(4):
            lines.append(
                f"float s{sfx}_{j} = float(scales[(n0 + {j}) * K_by_gs + gi{sfx}]);"
                f" float b{sfx}_{j} = float(biases[(n0 + {j}) * K_by_gs + gi{sfx}]);"
            )
        for j in range(4):
            block = [
                "{",
                f"    uint32_t packed = p{sfx}_{j};",
                f"    float s = s{sfx}_{j};",
                f"    float b = b{sfx}_{j};",
                "    for (int ki = 0; ki < 8; ++ki) {",
                "        float wv = float((packed >> (ki * 4)) & 0xFu) * s + b;",
            ]
            for r in range(m):
                block.append(
                    f"        acc[{j} * {m} + {r}] += float(v{sfx}_{r}[ki]) * wv;"
                )
            block.extend(["    }", "}"])
            lines.extend(block)
    else:
        for j in range(4):
            lines.append(
                f"uint32_t pa{sfx}_{j} = w_q[(n0 + {j}) * K_by_w + {p} * 2];"
                f" uint32_t pb{sfx}_{j} = w_q[(n0 + {j}) * K_by_w + {p} * 2 + 1];"
            )
        for j in range(4):
            lines.append(
                f"float s{sfx}_{j} = float(scales[(n0 + {j}) * K_by_gs + gi{sfx}]);"
                f" float b{sfx}_{j} = float(biases[(n0 + {j}) * K_by_gs + gi{sfx}]);"
            )
        for j in range(4):
            block = [
                "{",
                f"    uint32_t pa = pa{sfx}_{j};",
                f"    uint32_t pb = pb{sfx}_{j};",
                f"    float s = s{sfx}_{j};",
                f"    float b = b{sfx}_{j};",
                "    for (int ki = 0; ki < 4; ++ki) {",
                "        float wa = float((pa >> (ki * 8)) & 0xFFu) * s + b;",
                "        float wb = float((pb >> (ki * 8)) & 0xFFu) * s + b;",
            ]
            for r in range(m):
                block.append(
                    f"        acc[{j} * {m} + {r}] += float(v{sfx}_{r}[ki]) * wa;"
                )
                block.append(
                    f"        acc[{j} * {m} + {r}] += float(v{sfx}_{r}[ki + 4]) * wb;"
                )
            block.extend(["    }", "}"])
            lines.extend(block)
    return "\n            ".join(lines)


def _build_ksplit_kernel(m: int, bits: int, group_size: int, dtype, *, k_parts: int):
    import mlx.core as mx

    key = ("ksplit", m, bits, group_size, dtype, k_parts)
    if key in _KERNEL_CACHE:
        return _KERNEL_CACHE[key]

    n_acc = 4 * m
    loop = f"""
        for (int packA = p_start + int(lane); packA < p_end; packA += 32) {{
            {_pack_block(m, bits, "A")}
        }}
    """

    source = f"""
        using namespace metal;
        constexpr int GS = {group_size};
        constexpr int K_PARTS = {k_parts};

        uint part = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint tg_n = threadgroup_position_in_grid.y;

        int K = int(K_size);
        int K_by_p = K / 8;
        int K_by_w = K / 4;
        int K_by_gs = K / GS;
        int per_part = K_by_p / K_PARTS;
        int N = int(N_size);
        int n0 = int(tg_n) * 4;
        int p_start = int(part) * per_part;
        int p_end = (int(part) == K_PARTS - 1) ? K_by_p : p_start + per_part;

        float acc[{n_acc}];
        _Pragma("unroll")
        for (int i = 0; i < {n_acc}; ++i) {{
            acc[i] = 0.0f;
        }}

        using Vec8 = vec<T, 8>;
        const device Vec8 *xv = (const device Vec8*)x;

        {loop}

        _Pragma("unroll")
        for (int i = 0; i < {n_acc}; ++i) {{
            acc[i] = simd_sum(acc[i]);
        }}

        threadgroup float partials[K_PARTS * {n_acc}];
        if (lane == 0) {{
            _Pragma("unroll")
            for (int i = 0; i < {n_acc}; ++i) {{
                partials[int(part) * {n_acc} + i] = acc[i];
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (part == 0 && lane < {n_acc}) {{
            float total = 0.0f;
            _Pragma("unroll")
            for (int p = 0; p < K_PARTS; ++p) {{
                total += partials[p * {n_acc} + int(lane)];
            }}
            int j = int(lane) / {m};
            int row = int(lane) - j * {m};
            y[row * N + n0 + j] = T(total);
        }}
    """

    dtype_tag = {mx.bfloat16: "bf16", mx.float16: "fp16"}.get(dtype, "unk")
    kernel = mx.fast.metal_kernel(
        name=f"omlx_vk_ks_m{m}_q{bits}_kp{k_parts}_gs{group_size}_{dtype_tag}",
        input_names=["x", "w_q", "scales", "biases", "K_size", "N_size"],
        output_names=["y"],
        source=source,
    )
    _KERNEL_CACHE[key] = kernel
    return kernel


# ---------------------------------------------------------------------------
# mma kernel — 7..32 rows, simdgroup matrix tiles (adapted from dflash-mlx's
# combo_ktmpl morphology).
# ---------------------------------------------------------------------------

_MMA_BN = 16
_MMA_BK = 32
_MMA_NSG = 8


def _build_mma_kernel(
    row_tiles: int, k_val: int, group_size: int, dtype, bits: int = 4
):
    """Rows padded to ``8 * row_tiles`` x 16 columns per threadgroup.

    Eight simdgroups each own one K chunk: they dequantize their BK x BN
    weight tile into a private threadgroup buffer and multiply it against
    every row tile with simdgroup matrices, so no cross-simdgroup barrier
    sits in the K loop. Partial sums are reduced once at the end. K is a
    template constant so the chunking folds into the code.
    """
    import mlx.core as mx

    key = ("mma", row_tiles, int(k_val), group_size, dtype, bits)
    if key in _KERNEL_CACHE:
        return _KERNEL_CACHE[key]

    if bits == 4:
        # One uint32 holds the pack's eight nibbles.
        unpack = """
                uint32_t packed = w_q[n_global * K_by_8 + (k_base >> 3)];
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {
                    uint32_t nib = (packed >> (ki * 4)) & 0xFu;
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }"""
    else:
        # MLX affine packs eight values into ``bits`` little-endian bytes.
        load = {
            2: "uint64_t packed = uint64_t(*(const device ushort*)wb);",
            6: "const device ushort* wh = (const device ushort*)wb;\n"
            "                uint64_t packed = uint64_t(wh[0]) | (uint64_t(wh[1]) << 16)"
            " | (uint64_t(wh[2]) << 32);",
            8: "uint2 w2 = *(const device uint2*)wb;\n"
            "                uint64_t packed = uint64_t(w2.x) | (uint64_t(w2.y) << 32);",
        }.get(
            bits,
            "uint64_t packed = 0;\n"
            '                _Pragma("unroll")\n'
            f"                for (int i = 0; i < {bits}; ++i) "
            "packed |= uint64_t(wb[i]) << (8 * i);",
        )
        unpack = f"""
                const device uchar* wb = ((const device uchar*)w_q)
                    + (long(n_global) * K_by_8 + (k_base >> 3)) * {bits};
                {load}
                _Pragma("unroll")
                for (int ki = 0; ki < 8; ++ki) {{
                    uint32_t nib = uint32_t((packed >> (ki * {bits})) & {(1 << bits) - 1}u);
                    B_tile[sg_id][(dq_k * 8 + ki) * BN + dq_n] = T(float(nib) * s + b);
                }}"""

    decl = "\n        ".join(
        f"simdgroup_matrix<T, 8, 8> a{r};"
        f" simdgroup_matrix<float, 8, 8> c{r}L = simdgroup_matrix<float, 8, 8>(0.0f);"
        f" simdgroup_matrix<float, 8, 8> c{r}R = simdgroup_matrix<float, 8, 8>(0.0f);"
        for r in range(row_tiles)
    )
    loads = "\n                ".join(
        f"simdgroup_load(a{r}, x + {r} * 8 * K + k0 + ks * BK_SUB, K);"
        for r in range(row_tiles)
    )
    macs = "\n                ".join(
        f"simdgroup_multiply_accumulate(c{r}L, a{r}, b_L, c{r}L);"
        f" simdgroup_multiply_accumulate(c{r}R, a{r}, b_R, c{r}R);"
        for r in range(row_tiles)
    )
    stores = "\n        ".join(
        f"simdgroup_store(c{r}L, tg_partials[sg_id] + {r} * 8 * BN, BN);"
        f" simdgroup_store(c{r}R, tg_partials[sg_id] + {r} * 8 * BN + 8, BN);"
        for r in range(row_tiles)
    )
    source = f"""
        using namespace metal;
        constexpr int BM = {8 * row_tiles};
        constexpr int BN = {_MMA_BN};
        constexpr int BK = {_MMA_BK};
        constexpr int BK_SUB = 8;
        constexpr int NSG = {_MMA_NSG};
        constexpr int GS = {group_size};
        constexpr int K = {int(k_val)};
        constexpr int K_by_8 = K / 8;
        constexpr int K_by_gs = K / GS;
        constexpr int K_chunk = K / NSG;

        uint tid = thread_position_in_threadgroup.x;
        uint sg_id = tid / 32;
        uint lane = tid % 32;
        uint tg_n = threadgroup_position_in_grid.y;

        int N = int(N_size);
        int n0 = int(tg_n) * BN;
        int k_begin = int(sg_id) * K_chunk;
        int k_end = k_begin + K_chunk;

        threadgroup T B_tile[NSG][BK * BN];
        threadgroup float tg_partials[NSG][BM * BN];

        simdgroup_matrix<T, 8, 8> b_L, b_R;
        {decl}

        int dq_n = int(lane) % BN;
        int dq_k_lane = int(lane) / BN;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {{
            _Pragma("unroll")
            for (int pack_idx = 0; pack_idx < 2; ++pack_idx) {{
                int dq_k = pack_idx * 2 + dq_k_lane;
                int n_global = n0 + dq_n;
                int k_base = k0 + dq_k * 8;
                float s = float(scales[n_global * K_by_gs + (k_base / GS)]);
                float b = float(biases[n_global * K_by_gs + (k_base / GS)]);
                {unpack}
            }}
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int ks = 0; ks < BK / BK_SUB; ++ks) {{
                {loads}
                simdgroup_load(b_L, B_tile[sg_id] + ks * BK_SUB * BN, BN);
                simdgroup_load(b_R, B_tile[sg_id] + ks * BK_SUB * BN + 8, BN);
                {macs}
            }}
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }}

        {stores}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {{
            float acc = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < NSG; ++g) {{
                acc += tg_partials[g][off];
            }}
            int row = off / BN;
            int col = off - row * BN;
            y[row * N + n0 + col] = T(acc);
        }}
    """

    dtype_tag = {mx.bfloat16: "bf16", mx.float16: "fp16"}.get(dtype, "unk")
    kernel = mx.fast.metal_kernel(
        name=f"omlx_vk_mma_rt{row_tiles}_k{int(k_val)}_q{bits}_gs{group_size}_"
        f"{dtype_tag}",
        input_names=["x", "w_q", "scales", "biases", "N_size"],
        output_names=["y"],
        source=source,
    )
    _KERNEL_CACHE[key] = kernel
    return kernel


# ---------------------------------------------------------------------------
# sg8 kernel - up to eight rows on exact (128 + q) simdgroup operands.
# ---------------------------------------------------------------------------


# One simdgroup computes C^T = W X^T for CT x 8 columns and all rows. A lane
# (fm, fn) owns W[n0 + fm][k + fn, k + fn + 1] (one byte of a 4-bit word), so
# the MLX layout feeds the matrix operand directly. The operand bits encode
# 128 + q exactly; each group then folds
# s * (acc - 128 * sum(x)) + b * sum(x) into the fp32 output. The two-matrix
# form reads gate and up weights in one pass and writes silu(gate) * up.


def _operand_bits(pair: str, half: bool) -> str:
    """Bits of 128 + q for a code pair holding one code per 16 bits.

    bf16 is 0x4300 | q. fp16 has a 10-bit mantissa, so at exponent 7 one code
    step is 8 ulp: 0x5800 | q << 3.
    """
    if half:
        return f"(({pair}) << 3) | 0x58005800u"
    return f"{pair} | 0x43004300u"


def _sg8_source(mats: int, half: bool = False) -> str:
    pair4 = _operand_bits("((wds[0] >> (4 * j)) & 0x000F000Fu)", half)
    pair_split = _operand_bits(
        "((wds[0] >> (BITS * j)) & MASK) | (((wds[1] >> (BITS * j)) & MASK) << 16)",
        half,
    )
    names = [("w_q", "scales", "biases"), ("w_q2", "scales2", "biases2")][:mats]
    decl = "\n".join(
        f"    float2 out{m}[CT];\n"
        f"    for (int c = 0; c < CT; ++c) out{m}[c] = float2(0.0f);"
        for m in range(mats)
    )
    acc_decl = "\n".join(
        f"        simdgroup_matrix<float, 8, 8> acc{m}[CT];\n"
        f"        for (int c = 0; c < CT; ++c) acc{m}[c] = "
        f"simdgroup_matrix<float, 8, 8>(0.0f);"
        for m in range(mats)
    )
    mma = "\n".join(f"""                {{
                    const device uchar* wg =
                        (const device uchar*){w} + long(n) * ROW_BYTES + long(g) * WB;
                    uint wds[2];
                    load_words(wg, qd, wds);
                    for (int j = 0; j < 4; ++j) {{
                        simdgroup_matrix<T, 8, 8> a, b;
                        uint pair = operand_pair(wds, j);
                        a.thread_elements()[0] = as_type<T>(ushort(pair));
                        a.thread_elements()[1] = as_type<T>(ushort(pair >> 16));
                        b.thread_elements()[0] = xa[j];
                        b.thread_elements()[1] = xb[j];
                        simdgroup_multiply_accumulate(acc{m}[c], a, b, acc{m}[c]);
                    }}
                }}""" for m, (w, _, _) in enumerate(names))
    fold = "\n".join(f"""            {{
                float s = float({s}[n * GROUPS + g]);
                float bias = float({b}[n * GROUPS + g]);
                float2 a2 = float2(acc{m}[c].thread_elements()[0], acc{m}[c].thread_elements()[1]);
                out{m}[c] += s * a2 + (bias - 128.0f * s) * xsum;
            }}""" for m, (_, s, b) in enumerate(names))
    parts = "\n".join(
        f"    for (int c = 0; c < CT; ++c) part[(({m} * CT + c) * NSG + sg) * 32 + lane] = out{m}[c];"
        for m in range(mats)
    )
    if mats == 1:
        epilogue = """
            float2 t = sum_parts(part, 0, c, lane);
            float2 v = t;"""
    else:
        # Round gate and up to T like the separate projections, then swiglu.
        epilogue = """
            float2 g2 = float2(T(sum_parts(part, 0, c, lane).x), T(sum_parts(part, 0, c, lane).y));
            float2 u2 = float2(T(sum_parts(part, 1, c, lane).x), T(sum_parts(part, 1, c, lane).y));
            float2 v = g2 / (1.0f + exp(-g2)) * u2;"""
    return f"""
    uint tid = thread_position_in_threadgroup.x;
    uint sg = tid / 32;
    uint lane = tid % 32;
    uint qid = lane >> 2;
    uint fm = (qid & 4) | ((lane >> 1) & 3);
    uint fn = ((qid & 2) << 1) | ((lane & 1) << 1);
    constexpr int GROUPS = K / GS;
    constexpr int PER = GROUPS / NSG;
    constexpr int WB = GS * BITS / 8;
    constexpr long ROW_BYTES = long(K) * BITS / 8;
    int g_begin = int(sg) * PER;
    int nbase = int(threadgroup_position_in_grid.y) * 8 * CT;
    bool r0 = int(fn) < M;
    bool r1 = int(fn) + 1 < M;
    // Step j of a 32-wide k block: A columns 2i and 2i + 1 are values j and
    // j + 4 of the lane's eight packed values i * 8 .. i * 8 + 7, so both
    // operands come from one shift and mask. Its x values over j are adjacent.
    uint kx = (fm >> 1) * 8 + (fm & 1u) * 4;
    // Lanes past the last row read row M - 1 and never store, so the hot
    // loop has no row branches.
    const device T* x0 = x + min(int(fn), M - 1) * K + kx;
    const device T* x1 = x + min(int(fn) + 1, M - 1) * K + kx;
    auto load_words = [&](const device uchar* wg, int qd, thread uint* wds) {{
        if (BITS == 4) {{
            wds[0] = ((const device uint*)(wg + qd * 16))[fn >> 1];
        }} else {{
            // Pack i holds eight values in BITS bytes at byte BITS * i.
            // Read the second word only when the pack reaches it.
            // The last pack of a row then stays inside the block.
            const device uint* wp = (const device uint*)(wg + qd * 4 * BITS);
            uint at = (fn >> 1) * BITS;
            ulong v = ulong(wp[at / 4]);
            if ((at % 4) * 8 + 8 * BITS > 32)
                v |= ulong(wp[at / 4 + 1]) << 32;
            v >>= (at % 4) * 8;
            wds[0] = uint(v);
            wds[1] = uint(v >> (4 * BITS));
        }}
    }};
    constexpr uint MASK = (1u << BITS) - 1u;
    auto operand_pair = [&](thread uint* wds, int j) {{
        if (BITS == 4)
            return {pair4};
        return {pair_split};
    }};
{decl}
    for (int g = g_begin; g < g_begin + PER; ++g) {{
{acc_decl}
        float2 xsum = float2(0.0f);
        for (int qd = 0; qd < GS / 32; ++qd) {{
            int kq = g * GS + qd * 32;
            T xa[4], xb[4];
            vec<T, 4> va = *((const device vec<T, 4>*)(x0 + kq));
            vec<T, 4> vb = *((const device vec<T, 4>*)(x1 + kq));
            for (int j = 0; j < 4; ++j) {{
                xa[j] = va[j];
                xb[j] = vb[j];
                xsum += float2(float(xa[j]), float(xb[j]));
            }}
            for (int c = 0; c < CT; ++c) {{
                int n = nbase + c * 8 + int(fm);
{mma}
            }}
        }}
        // Lanes sharing fn differ only in the fm bits of the lane id.
        xsum += float2(simd_shuffle_xor(xsum.x, 2), simd_shuffle_xor(xsum.y, 2));
        xsum += float2(simd_shuffle_xor(xsum.x, 4), simd_shuffle_xor(xsum.y, 4));
        xsum += float2(simd_shuffle_xor(xsum.x, 16), simd_shuffle_xor(xsum.y, 16));
        for (int c = 0; c < CT; ++c) {{
            long n = nbase + c * 8 + int(fm);
{fold}
        }}
    }}
    threadgroup float2 part[{mats} * NSG * CT * 32];
{parts}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto sum_parts = [&](threadgroup float2* p, int m, int c, uint ln) {{
        float2 t = float2(0.0f);
        for (int i = 0; i < NSG; ++i) t += p[((m * CT + c) * NSG + i) * 32 + ln];
        return t;
    }};
    if (sg == 0) {{
        for (int c = 0; c < CT; ++c) {{
            int n = nbase + c * 8 + int(fm);{epilogue}
            if (r0) y[int(fn) * N + n] = T(v.x);
            if (r1) y[(int(fn) + 1) * N + n] = T(v.y);
        }}
    }}
"""


_XSUM_ACCUM = (
    "                xsum += float2(float(xa[j]), float(xb[j]));\n",
    "                xsum += float2(float(xa), float(xb));\n",
)
_XSUM_REDUCE = (
    "        xsum += float2(simd_shuffle_xor(xsum.x, 2), simd_shuffle_xor(xsum.y, 2));\n"
    "        xsum += float2(simd_shuffle_xor(xsum.x, 4), simd_shuffle_xor(xsum.y, 4));\n"
    "        xsum += float2(simd_shuffle_xor(xsum.x, 16), simd_shuffle_xor(xsum.y, 16));\n"
)


def _with_group_sums(source: str) -> str:
    """Read the per-group input sums from ``xs`` (M, K / GS) instead."""
    for line in _XSUM_ACCUM:
        source = source.replace(line, "")
    assert source.count(_XSUM_REDUCE) == 1
    source = source.replace(_XSUM_REDUCE, "")
    return source.replace(
        "        float2 xsum = float2(0.0f);\n",
        "        float2 xsum = float2(xs[min(int(fn), M - 1) * GROUPS + g],\n"
        "                             xs[min(int(fn) + 1, M - 1) * GROUPS + g]);\n",
    )


def _build_sg8_kernel(mats: int = 1, sums: bool = False, half: bool = False):
    import mlx.core as mx

    key = ("sg8", mats, sums, half)
    if key not in _KERNEL_CACHE:
        inputs = ["x", "w_q", "scales", "biases"]
        if mats == 2:
            inputs += ["w_q2", "scales2", "biases2"]
        source = _sg8_source(mats, half)
        if sums:
            inputs.append("xs")
            source = _with_group_sums(source)
        _KERNEL_CACHE[key] = mx.fast.metal_kernel(
            name=f"omlx_vk_sg8_m{mats}"
            + ("_xs" if sums else "")
            + ("_fp16" if half else ""),
            input_names=inputs,
            output_names=["y"],
            source=source,
        )
    return _KERNEL_CACHE[key]


def _sg8_geometry(K: int, N: int) -> tuple[int, int]:
    """Simdgroups per threadgroup (K split) and 8-column tiles per simdgroup.

    Measured with serialized dependent projections on M3 Ultra: vocab-size N
    fills the GPU with four simdgroups and four tiles; everything else wants
    eight K partitions, and fat-K down projections two tiles to reuse x.
    """
    if N >= 65536:
        return 4, 4
    return 8, 2 if K >= 16384 else 1


def sg8_eligible(M: int, K: int, N: int, bits: int, group_size: int, dtype) -> bool:
    import mlx.core as mx

    # On M1-class GPUs the M1 kernels beat sg8 inside their row windows; the
    # fused swiglu path keys off this check, so it falls back per-linear.
    if _m1_route(M, K, N, bits, group_size, dtype):
        return False
    nsg, ct = _sg8_geometry(int(K), int(N))
    return (
        # The operand holds 128 + q exactly only up to 7-bit codes.
        int(bits) in (2, 3, 4, 5, 6)
        and int(group_size) in (32, 64, 128)
        and dtype in (mx.bfloat16, mx.float16)
        # Two or three rows stay on split-K, which is faster there in context.
        and _SG8_MIN_ROWS <= int(M) <= 8
        and int(K) % (int(group_size) * nsg) == 0
        and int(N) % (8 * ct) == 0
        and int(N) >= _MIN_SG8_ROUTE_N
    )


def _sg8_call(x2, mats, weights, *, group_size: int, bits: int, sums=None):
    import mlx.core as mx

    M = int(x2.shape[0])
    K = int(x2.shape[1])
    N = int(weights[0].shape[0])
    nsg, ct = _sg8_geometry(K, N)
    if sums is not None and int(group_size) != _SUM_GROUP:
        sums = None
    extra = [] if sums is None else [sums]
    half = x2.dtype == mx.float16
    (y,) = _build_sg8_kernel(mats, sums is not None, half)(
        inputs=[x2, *weights, *extra],
        template=[
            ("T", x2.dtype),
            ("K", K),
            ("N", N),
            ("M", M),
            ("BITS", int(bits)),
            ("GS", int(group_size)),
            ("NSG", nsg),
            ("CT", ct),
        ],
        grid=(32 * nsg, N // (8 * ct), 1),
        threadgroup=(32 * nsg, 1, 1),
        output_shapes=[(M, N)],
        output_dtypes=[x2.dtype],
    )
    return y


def vk_qmm_sg8(x2, w_q, scales, biases, *, group_size: int, bits: int = 4, sums=None):
    """(M, K) x (N, K)^T -> (M, N) for M in 7..8 through the sg8 kernel."""
    return _sg8_call(
        x2, 1, (w_q, scales, biases), group_size=group_size, bits=bits, sums=sums
    )


def vk_swiglu_sg8(x2, gate, up, sums=None):
    """silu(x gate^T) * (x up^T) for M in 7..8 in one pass over both weights."""
    return _sg8_call(
        x2,
        2,
        (gate.weight, gate.scales, gate.biases, up.weight, up.scales, up.biases),
        group_size=gate.group_size,
        bits=gate.bits,
        sums=sums,
    )


# Inputs whose producer already wrote their per-64 group sums, by identity.
_SUM_GROUP = 64


def register_group_sums(x, sums) -> None:
    table = getattr(_ROUTE_ARMED, "sums", None)
    if table is None:
        table = _ROUTE_ARMED.sums = {}
    table[id(x)] = (x, sums)


def group_sums_for(x):
    entry = (getattr(_ROUTE_ARMED, "sums", None) or {}).get(id(x))
    return entry[1] if entry is not None and entry[0] is x else None


_GROUP_SUMS_SOURCE = """
    uint e = thread_position_in_grid.x;
    const device T* p = x + long(e) * 64;
    float acc = 0.0f;
    for (int i = 0; i < 64; i += 4) {
        vec<T, 4> v = *((const device vec<T, 4>*)(p + i));
        acc += float(v[0]) + float(v[1]) + float(v[2]) + float(v[3]);
    }
    xs[e] = acc;
"""


def group_sums(x):
    """Per-64 sums of a row-major ``(..., K)`` input, as ``(rows, K / 64)``."""
    import mlx.core as mx

    if "group_sums" not in _KERNEL_CACHE:
        _KERNEL_CACHE["group_sums"] = mx.fast.metal_kernel(
            name="omlx_verify_group_sums",
            input_names=["x"],
            output_names=["xs"],
            source=_GROUP_SUMS_SOURCE,
        )
    K = int(x.shape[-1])
    rows = x.size // K
    (sums,) = _KERNEL_CACHE["group_sums"](
        inputs=[x],
        template=[("T", x.dtype)],
        grid=(rows * K // 64, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, K // 64)],
        output_dtypes=[mx.float32],
    )
    return sums


def clear_group_sums() -> None:
    _ROUTE_ARMED.sums = None


def sg8_swiglu_eligible(gate, up, x) -> bool:
    """Gate and up share geometry and quantization, and rows fit sg8."""
    import mlx.nn as nn

    if not (
        _is_armed()
        and isinstance(gate, nn.QuantizedLinear)
        and isinstance(up, nn.QuantizedLinear)
        and x.ndim == 3
        and getattr(gate, "mode", "affine") == "affine"
        and getattr(up, "mode", "affine") == "affine"
        and "bias" not in gate
        and "bias" not in up
        and gate.weight.shape == up.weight.shape
        and gate.bits == up.bits
        and gate.group_size == up.group_size
    ):
        return False
    rows = x.shape[0] * x.shape[1]
    K = x.shape[2]
    N = gate.scales.shape[0]
    return sg8_eligible(
        rows, K, N, gate.bits, gate.group_size, x.dtype
    ) and not _tensor_swiglu(gate, up, rows, x.dtype)


_TENSOR_PROBE_LAUNCHES = 32
_TENSOR_PROBE_ROWS = 8
_TENSOR_PROBE_ROUNDS = 9
_TENSOR_MARGIN = 0.9
_TENSOR_MIN_SIDE = 4096
_STOCK_PROBE_SIZE = 1 << 29
_STOCK_PROBE_ROUNDS = 5
_TABLE_MARGIN = 0.95
_ROUTE_ROWS = (8, 16)
_ATTENTION_INPUTS = ("q_proj", "k_proj", "v_proj", "gate_proj")
_OTHER_LAUNCHES = (("o_proj",), ("gate_proj", "up_proj"), ("down_proj",))
_TIMED_ROUTES: dict = {}
_TABLE_ROUTES: dict = {}
_TENSOR_ROUTES: dict = {}


def _tensor_key(layer, dtype) -> tuple:
    return (
        layer.weight.shape,
        int(layer.bits),
        int(layer.group_size),
        getattr(layer, "mode", "affine"),
        layer.scales.dtype,
        layer.biases.dtype,
        dtype,
    )


def _tensor_sides(layer) -> tuple:
    bits = int(layer.bits)
    return layer.weight.shape[-1] * 32 // bits, int(layer.scales.shape[0])


def _tensor_capable(layer, dtype) -> bool:
    bits = int(layer.bits)
    width, outputs = _tensor_sides(layer)
    return (
        getattr(layer, "mode", "affine") == "affine"
        and sg8_eligible(
            _TENSOR_PROBE_ROWS, width, outputs, bits, layer.group_size, dtype
        )
        and bits in nax_skinny_qmm.BITS
        and int(layer.group_size) == _SUM_GROUP
        and layer.scales.dtype == dtype
        and layer.biases.dtype == dtype
        and outputs % 32 == 0
    )


def _tensor_linear(layer, x):
    width, outputs = _tensor_sides(layer)
    return nax_skinny_qmm.skinny_qmm(
        x, layer.weight, layer.scales, layer.biases, width, outputs, bits=layer.bits
    )


def _launch_chain(step, rows: int, width: int, dtype, launches: int):
    x = mx.random.normal((rows, width), key=mx.random.key(0)).astype(dtype)

    def build():
        h, outs = x, []
        for _ in range(launches):
            out = step(h)
            outs.append(out)
            lead = out[0] if isinstance(out, list) else out
            repeats = -(-width // lead.shape[1])
            h = (mx.tile(lead, (1, repeats))[:, :width] * 0.01).astype(dtype)
        return outs

    return build


def _probe_launches(width: int, outputs: int) -> int:
    launches = max(1, _STOCK_PROBE_SIZE // (width * outputs))
    return min(launches, _TENSOR_PROBE_LAUNCHES)


def _tensor_wins(kind: str, layers, dtype, tensor, sg8) -> bool:
    width = _tensor_sides(layers[0])[0]
    shape = (_TENSOR_PROBE_ROWS, width, dtype, _TENSOR_PROBE_LAUNCHES)
    key = (kind, *(_tensor_key(layer, dtype) for layer in layers))
    return faster_on_this_gpu(
        key,
        _launch_chain(tensor, *shape),
        _launch_chain(sg8, *shape),
        margin=_TENSOR_MARGIN,
        rounds=_TENSOR_PROBE_ROUNDS,
    )


def _tensor_rows(rows: int) -> bool:
    return _SG8_MIN_ROWS <= rows <= 8 and is_nax_available()


def _tensor_route(kind: str, layers, dtype, tensor, sg8) -> bool:
    key = (kind, *(_tensor_key(layer, dtype) for layer in layers))
    route = _TENSOR_ROUTES.get(key)
    if route is None:
        width, outputs = _tensor_sides(layers[0])
        try:
            route = (
                min(width, max(_tensor_sides(layer)[1] for layer in layers))
                >= _TENSOR_MIN_SIDE
                and all(_tensor_capable(layer, dtype) for layer in layers)
                and _tensor_wins(kind, layers, dtype, tensor, sg8)
            )
        except Exception:
            logger.warning("verify kernel timing failed, keeping sg8", exc_info=True)
            route = False
        _TENSOR_ROUTES[key] = route
    return route


def tensor_rows_route(layer, rows: int, dtype) -> bool:
    """Whether a 4..8-row armed call of ``layer`` runs on the tensor-unit kernel.

    ``sg8`` owns these row counts. On a tensor-unit GPU the skinny kernel is
    faster for projections at least 4096 wide on both sides. Each such shape is
    timed once at eight rows on the layer's own weights on the running GPU, as
    a chain of dependent launches like the verify forward's, and switches only
    where the skinny kernel is clearly faster.
    """
    if not _tensor_rows(rows):
        return False
    return _tensor_route(
        "verify_linear",
        [layer],
        dtype,
        lambda x: _tensor_linear(layer, x),
        lambda x: vk_qmm_sg8(
            x,
            layer.weight,
            layer.scales,
            layer.biases,
            group_size=layer.group_size,
            bits=layer.bits,
        ),
    )


def _tensor_swiglu(gate, up, rows: int, dtype) -> bool:
    if not _tensor_rows(rows):
        return False
    return _tensor_route(
        "verify_swiglu",
        [gate, up],
        dtype,
        lambda x: nn.silu(_tensor_linear(gate, x)) * _tensor_linear(up, x),
        lambda x: vk_swiglu_sg8(x, gate, up),
    )


def _tensor_group(linears, rows: int, dtype) -> bool:
    if not _tensor_rows(rows):
        return False
    return _tensor_route(
        "verify_group",
        list(linears),
        dtype,
        lambda x: [_tensor_linear(linear, x) for linear in linears],
        lambda x: list(vk_group_sg8(x, linears)),
    )


def mma_eligible(M: int, K: int, N: int, bits: int, group_size: int, dtype) -> bool:
    import mlx.core as mx

    return (
        int(bits) in (2, 3, 4, 5, 6, 8)
        and int(group_size) in (32, 64, 128)
        and dtype in (mx.bfloat16, mx.float16)
        # Above 24 rows stock qmm fills its 32-row tile and wins.
        and 7 <= int(M) <= (_NAX_MMA_MAX_ROWS if is_nax_available() else 24)
        and int(K) % (_MMA_BK * _MMA_NSG) == 0
        and int(N) % _MMA_BN == 0
        and int(N) >= _MIN_MMA_ROUTE_N
    )


def vk_qmm_mma(x2, w_q, scales, biases, *, group_size: int, bits: int = 4):
    """(M, K) x (N, K)^T -> (M, N) for M in 7..24 through the mma tile kernel."""
    import mlx.core as mx

    M = int(x2.shape[0])
    K = int(x2.shape[1])
    N = int(w_q.shape[0])
    row_tiles = (M + 7) // 8
    bm = 8 * row_tiles
    xm, M0 = _pad_rows(mx, x2, bm)
    kernel = _build_mma_kernel(row_tiles, K, group_size, x2.dtype, bits)
    (y,) = kernel(
        inputs=[xm, w_q, scales, biases, N],
        template=[("T", x2.dtype)],
        grid=(32 * _MMA_NSG, N // _MMA_BN, 1),
        threadgroup=(32 * _MMA_NSG, 1, 1),
        output_shapes=[(bm, N)],
        output_dtypes=[x2.dtype],
    )
    return y[:M0, :] if M0 < bm else y


# ---------------------------------------------------------------------------
# Dispatch.
# ---------------------------------------------------------------------------


def _pad_rows(mx, x2, m: int):
    # metal_kernel copies non-contiguous inputs itself, so aligned rows pass
    # through without an extra dispatch.
    M = int(x2.shape[0])
    if M < m:
        pad = mx.zeros((m - M, x2.shape[1]), dtype=x2.dtype)
        return mx.concatenate([x2, pad], axis=0), M
    return x2, M


def vk_qmm(x2, w_q, scales, biases, *, bits: int, group_size: int):
    """Verify-shape qmm: (M, K) x (N, K)^T -> (M, N), M in 2..6.

    Rows are padded up to the kernel's M template. split-K for regular
    shapes, msg tile for huge N (lm_head).
    """
    import mlx.core as mx

    M = int(x2.shape[0])
    K = int(x2.shape[1])
    N = int(w_q.shape[0])
    m = 4 if M <= 4 else 6

    if N >= 100000 and N % (4 * _MSG_NSG) == 0:
        xm, M0 = _pad_rows(mx, x2, m)
        kernel = _build_msg_kernel(m, bits, group_size, x2.dtype, _MSG_NSG)
        cols = 4 * _MSG_NSG
        (y,) = kernel(
            inputs=[xm, w_q, scales, biases, K, N],
            template=[("T", x2.dtype)],
            grid=(32 * _MSG_NSG, (N + cols - 1) // cols, 1),
            threadgroup=(32 * _MSG_NSG, 1, 1),
            output_shapes=[(m, N)],
            output_dtypes=[x2.dtype],
        )
        return y[:M0, :] if M0 < m else y

    # Small M gets a dedicated template (fewer wasted accumulators).
    m = max(2, min(6, M))
    xm, M0 = _pad_rows(mx, x2, m)
    k_parts = 2 if N >= 4096 else 4
    kernel = _build_ksplit_kernel(m, bits, group_size, x2.dtype, k_parts=k_parts)
    (y,) = kernel(
        inputs=[xm, w_q, scales, biases, K, N],
        template=[("T", x2.dtype)],
        grid=(32 * k_parts, N // 4, 1),
        threadgroup=(32 * k_parts, 1, 1),
        output_shapes=[(m, N)],
        output_dtypes=[x2.dtype],
    )
    return y[:M0, :] if M0 < m else y


def vk_eligible(M: int, K: int, N: int, bits: int, group_size: int, dtype) -> bool:
    import mlx.core as mx

    # M >= 3: at M=2 (depth-1 verify) the dispatch overhead eats the GPU win
    # AND skipping it keeps depth-1 greedy output bit-identical to the
    # unrouted path. Depth >= 2 verifies at M >= 3 where the kernels pay.
    return (
        int(bits) in (4, 8)
        and int(group_size) in (32, 64, 128)
        and dtype in (mx.bfloat16, mx.float16)
        and 3 <= int(M) <= 6
        and int(K) % 64 == 0
        and int(N) % 4 == 0
        and int(N) >= _MIN_ROUTE_N
    )


# ---------------------------------------------------------------------------
# QuantizedLinear routing patch.
# ---------------------------------------------------------------------------

_QL_PATCHED = False


def _sg8_group_source(ns: tuple, bits: tuple, half: bool = False) -> str:
    """One launch for projections sharing x; matrix i owns tiles [E_{i-1}, E_i).

    Matrices may mix 4- and 5-bit storage; the branch is uniform per
    threadgroup.
    """
    pair4 = _operand_bits("((w0 >> (4 * j)) & 0x000F000Fu)", half)
    pair5 = _operand_bits(
        "((w0 >> (5 * j)) & 0x1Fu) | (((w1 >> (5 * j)) & 0x1Fu) << 16)", half
    )
    select, end = [], 0
    for i, (n, b) in enumerate(zip(ns, bits)):
        start, end = end, end + n // 8
        head = "if" if i == 0 else "} else if"
        select.append(
            f"    {head} (tile < {end}) {{\n"
            f"        wbase = (const device uchar*)w{i};\n"
            f"        sp = s{i};\n"
            f"        bp = b{i};\n"
            f"        yp = y{i};\n"
            f"        n_out = {n};\n"
            f"        wbits = {b};\n"
            f"        n = (tile - {start}) * 8 + int(fm);"
        )
    select.append("    }")
    return f"""
    uint tid = thread_position_in_threadgroup.x;
    uint sg = tid / 32;
    uint lane = tid % 32;
    uint qid = lane >> 2;
    uint fm = (qid & 4) | ((lane >> 1) & 3);
    uint fn = ((qid & 2) << 1) | ((lane & 1) << 1);
    constexpr int GROUPS = K / GS;
    constexpr int PER = GROUPS / NSG;
    int tile = int(threadgroup_position_in_grid.y);
    const device uchar* wbase;
    const device T* sp;
    const device T* bp;
    device T* yp;
    int n_out = 0;
    int n = 0;
    int wbits = 4;
{chr(10).join(select)}
    const int WB = GS * wbits / 8;
    const long ROW_BYTES = long(K) * wbits / 8;
    int g_begin = int(sg) * PER;
    bool r0 = int(fn) < M;
    bool r1 = int(fn) + 1 < M;
    // Same operand order as the single-matrix kernel.
    uint kx = (fm >> 1) * 8 + (fm & 1u) * 4;
    // Lanes past the last row read row M - 1 and never store, so the hot
    // loop has no row branches.
    const device T* x0 = x + min(int(fn), M - 1) * K + kx;
    const device T* x1 = x + min(int(fn) + 1, M - 1) * K + kx;
    float2 out = float2(0.0f);
    for (int g = g_begin; g < g_begin + PER; ++g) {{
        simdgroup_matrix<float, 8, 8> acc = simdgroup_matrix<float, 8, 8>(0.0f);
        float2 xsum = float2(0.0f);
        const device uchar* wg = wbase + long(n) * ROW_BYTES + long(g) * WB;
        for (int qd = 0; qd < GS / 32; ++qd) {{
            int kq = g * GS + qd * 32;
            uint w0, w1 = 0;
            if (wbits == 4) {{
                w0 = ((const device uint*)(wg + qd * 16))[fn >> 1];
            }} else {{
                const device uint* wp = (const device uint*)(wg + qd * 20);
                uint at = (fn >> 1) * 5;
                ulong v = (ulong(wp[at / 4 + 1]) << 32) | ulong(wp[at / 4]);
                v >>= (at % 4) * 8;
                w0 = uint(v);
                w1 = uint(v >> 20);
            }}
            vec<T, 4> va = *((const device vec<T, 4>*)(x0 + kq));
            vec<T, 4> vb = *((const device vec<T, 4>*)(x1 + kq));
            for (int j = 0; j < 4; ++j) {{
                T xa = va[j];
                T xb = vb[j];
                xsum += float2(float(xa), float(xb));
                uint pair = wbits == 4
                    ? {pair4}
                    : {pair5};
                simdgroup_matrix<T, 8, 8> a, b;
                a.thread_elements()[0] = as_type<T>(ushort(pair));
                a.thread_elements()[1] = as_type<T>(ushort(pair >> 16));
                b.thread_elements()[0] = xa;
                b.thread_elements()[1] = xb;
                simdgroup_multiply_accumulate(acc, a, b, acc);
            }}
        }}
        xsum += float2(simd_shuffle_xor(xsum.x, 2), simd_shuffle_xor(xsum.y, 2));
        xsum += float2(simd_shuffle_xor(xsum.x, 4), simd_shuffle_xor(xsum.y, 4));
        xsum += float2(simd_shuffle_xor(xsum.x, 16), simd_shuffle_xor(xsum.y, 16));
        float s = float(sp[long(n) * GROUPS + g]);
        float bias = float(bp[long(n) * GROUPS + g]);
        float2 a2 = float2(acc.thread_elements()[0], acc.thread_elements()[1]);
        out += s * a2 + (bias - 128.0f * s) * xsum;
    }}
    threadgroup float2 part[NSG * 32];
    part[sg * 32 + lane] = out;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {{
        float2 t = float2(0.0f);
        for (int i = 0; i < NSG; ++i) t += part[i * 32 + lane];
        if (r0) yp[int(fn) * n_out + n] = T(t.x);
        if (r1) yp[(int(fn) + 1) * n_out + n] = T(t.y);
    }}
"""


_SG8_GROUP_NSG = 8


def sg8_group_eligible(linears, x) -> bool:
    """Projections of one input with a shared layout that fit one sg8 launch."""
    import mlx.core as mx
    import mlx.nn as nn

    if not (
        _is_armed()
        and len(linears) > 1
        and x.ndim == 3
        and x.dtype in (mx.bfloat16, mx.float16)
    ):
        return False
    rows = x.shape[0] * x.shape[1]
    K = x.shape[2]
    first = linears[0]
    if any(
        isinstance(linear, nn.QuantizedLinear)
        and _m1_route(
            rows, K, linear.scales.shape[0], linear.bits, linear.group_size, x.dtype
        )
        for linear in linears
    ):
        # Per-linear calls let the M1 route take the large projections.
        return False
    for linear in linears:
        if not (
            isinstance(linear, nn.QuantizedLinear)
            and getattr(linear, "mode", "affine") == "affine"
            and "bias" not in linear
            and int(linear.bits) in (4, 5)
            and linear.group_size == first.group_size
            and linear.weight.shape[1] * 32 // linear.bits == K
            and linear.scales.shape[0] % 8 == 0
            # The kernel binds every matrix's parameters to one pointer type.
            and linear.scales.dtype == x.dtype
            and linear.biases.dtype == x.dtype
        ):
            return False
    return (
        _SG8_MIN_ROWS <= rows <= 8
        and int(first.group_size) in (32, 64, 128)
        and K % (int(first.group_size) * _SG8_GROUP_NSG) == 0
        and max(linear.scales.shape[0] for linear in linears) >= _MIN_MMA_ROUTE_N
        and not _tensor_group(linears, rows, x.dtype)
    )


def vk_group_sg8(x2, linears, sums=None):
    """Every projection of ``x2`` (M, K) in one launch; returns their outputs."""
    import mlx.core as mx

    ns = tuple(int(linear.scales.shape[0]) for linear in linears)
    bits = tuple(int(linear.bits) for linear in linears)
    if sums is not None and int(linears[0].group_size) != _SUM_GROUP:
        sums = None
    half = x2.dtype == mx.float16
    key = ("sg8_group", ns, bits, sums is not None, half)
    if key not in _KERNEL_CACHE:
        inputs = ["x"]
        for i in range(len(ns)):
            inputs += [f"w{i}", f"s{i}", f"b{i}"]
        source = _sg8_group_source(ns, bits, half)
        if sums is not None:
            inputs.append("xs")
            source = _with_group_sums(source)
        _KERNEL_CACHE[key] = mx.fast.metal_kernel(
            name="omlx_vk_sg8_group_"
            + "_".join(f"{n}q{b}" for n, b in zip(ns, bits))
            + ("_xs" if sums is not None else "")
            + ("_fp16" if half else ""),
            input_names=inputs,
            output_names=[f"y{i}" for i in range(len(ns))],
            source=source,
        )
    M = int(x2.shape[0])
    K = int(x2.shape[1])
    first = linears[0]
    args = [x2]
    for linear in linears:
        args += [linear.weight, linear.scales, linear.biases]
    if sums is not None:
        args.append(sums)
    return _KERNEL_CACHE[key](
        inputs=args,
        template=[
            ("T", x2.dtype),
            ("K", K),
            ("M", M),
            ("GS", int(first.group_size)),
            ("NSG", _SG8_GROUP_NSG),
        ],
        grid=(32 * _SG8_GROUP_NSG, sum(ns) // 8, 1),
        threadgroup=(32 * _SG8_GROUP_NSG, 1, 1),
        output_shapes=[(M, n) for n in ns],
        output_dtypes=[x2.dtype] * len(ns),
    )


def _patch_verify_grouped_linears() -> None:
    """Serve the verifier's same-input projection tuples in one sg8 launch."""
    try:
        from mlx_vlm.models.qwen3_5.speculative_verifier import (
            Qwen3_5BatchInvariantForward,
        )
    except ImportError:
        return
    original = Qwen3_5BatchInvariantForward._linears
    if getattr(original, "_omlx_sg8_group", False):
        return

    def _linears(self, linears, x):
        linears = tuple(linears)
        if sg8_group_eligible(linears, x):
            batch, length, K = x.shape
            outs = vk_group_sg8(
                x.reshape(batch * length, K), linears, group_sums_for(x)
            )
            return tuple(out.reshape(batch, length, -1) for out in outs)
        return original(self, linears, x)

    _linears._omlx_sg8_group = True
    Qwen3_5BatchInvariantForward._linears = _linears


def _patch_verify_swiglu() -> None:
    """Fuse the dense verify MLP's gate/up projections and swiglu into sg8."""
    try:
        from mlx_vlm.models.qwen3_5.speculative_verifier import (
            Qwen3_5BatchInvariantForward,
        )
    except ImportError:
        return
    original = Qwen3_5BatchInvariantForward._feed_forward
    if getattr(original, "_omlx_sg8_swiglu", False):
        return
    import mlx.nn as nn

    from ..lora_adapters import lora_base

    # Keep the inner markers visible: the router patch checks the outermost
    # function on every load and would wrap over the verify window again.
    @wraps(original)
    def _feed_forward(self, feed_forward, x):
        gate = getattr(feed_forward, "gate_proj", None)
        up = getattr(feed_forward, "up_proj", None)
        down = getattr(feed_forward, "down_proj", None)
        if (
            down is not None
            and not hasattr(feed_forward, "switch_mlp")
            and sg8_swiglu_eligible(gate, up, x)
        ):
            batch, length, K = x.shape
            hidden = vk_swiglu_sg8(
                x.reshape(batch * length, K), gate, up, group_sums_for(x)
            )
            hidden = hidden.reshape(batch, length, -1)
            # A LoRA wrapper calls its base projection on the same hidden, so
            # the base still reads the group sums; a plain Linear has none.
            base = lora_base(down)
            if (
                isinstance(base, nn.QuantizedLinear)
                and getattr(base, "mode", "affine") == "affine"
                and base.group_size == _SUM_GROUP
                and sg8_eligible(
                    batch * length,
                    hidden.shape[-1],
                    base.scales.shape[0],
                    base.bits,
                    base.group_size,
                    hidden.dtype,
                )
            ):
                register_group_sums(hidden, group_sums(hidden))
            return self._linear(down, hidden)
        return original(self, feed_forward, x)

    _feed_forward._omlx_sg8_swiglu = True
    Qwen3_5BatchInvariantForward._feed_forward = _feed_forward


_FLUSH_LAYERS = 8

# Residual add then MLX rms_norm in one launch, one threadgroup per row.
# The sum is rounded like the separate add, and the square sums follow the
# per-thread order of MLX's rms kernels (four reads per step, 1024 lanes).
_ADD_RMS_SOURCE = """
    uint lid = thread_position_in_threadgroup.x;
    uint lsize = threads_per_threadgroup.x;
    uint sg = lid / 32;
    uint lane = lid % 32;
    uint row = threadgroup_position_in_grid.x;
    constexpr int STEPS = (D + 4095) / 4096;
    threadgroup float local_sums[32];
    threadgroup float local_inv[1];
    const device T* ap = a + long(row) * D;
    const device T* bp = b + long(row) * D;
    T vals[STEPS * 4];
    float acc = 0.0f;
    for (int st = 0; st < STEPS; ++st) {
        for (int i = 0; i < 4; ++i) {
            int idx = st * int(lsize) * 4 + int(lid) * 4 + i;
            T v = T(0);
            if (idx < D) {
                v = ap[idx] + bp[idx];
                s_out[long(row) * D + idx] = v;
                float xi = v;
                acc += xi * xi;
            }
            vals[st * 4 + i] = v;
        }
    }
    acc = simd_sum(acc);
    if (sg == 0)
        local_sums[lane] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0)
        local_sums[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        acc = simd_sum(local_sums[lane]);
        if (lane == 0)
            local_inv[0] = metal::precise::rsqrt(acc / D + eps[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = local_inv[0];
    for (int st = 0; st < STEPS; ++st) {
        float part = 0.0f;
        int base = st * int(lsize) * 4 + int(lid) * 4;
        for (int i = 0; i < 4; ++i) {
            int idx = base + i;
            if (idx < D) {
                T nv = w[idx] * static_cast<T>(vals[st * 4 + i] * inv);
                n_out[long(row) * D + idx] = nv;
                part += float(nv);
            }
        }
        // Sixteen lanes cover one 64-wide group of the normed row.
        for (int off = 1; off < 16; off <<= 1)
            part += simd_shuffle_xor(part, ushort(off));
        if ((lid & 15) == 0 && base < D)
            xs_out[long(row) * (D / 64) + base / 64] = part;
    }
"""


def add_rms_norm(a, b, norm):
    """``(a + b, rms_norm(a + b), group sums)``; the first two match the
    separate MLX ops bit for bit, the sums are per 64 normed values."""
    import mlx.core as mx

    if "add_rms" not in _KERNEL_CACHE:
        _KERNEL_CACHE["add_rms"] = mx.fast.metal_kernel(
            name="omlx_verify_add_rms",
            input_names=["a", "b", "w", "eps"],
            output_names=["s_out", "n_out", "xs_out"],
            source=_ADD_RMS_SOURCE,
        )
    D = int(a.shape[-1])
    rows = a.size // D
    return _KERNEL_CACHE["add_rms"](
        inputs=[a, b, norm.weight, mx.array([norm.eps], dtype=mx.float32)],
        template=[("T", a.dtype), ("D", D)],
        grid=(1024 * rows, 1, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[a.shape, a.shape, (rows, D // 64)],
        output_dtypes=[a.dtype, a.dtype, mx.float32],
    )


def _add_rms_eligible(a, b, norm) -> bool:
    import mlx.core as mx
    import mlx.nn as nn

    return (
        type(norm) is nn.RMSNorm
        and a.dtype in (mx.bfloat16, mx.float16)
        and b.dtype == a.dtype
        and a.shape == b.shape
        and norm.weight.dtype == a.dtype
        and norm.weight.shape == (a.shape[-1],)
        and 4096 < a.shape[-1] <= 16384
        and a.shape[-1] % 64 == 0
    )


def _patch_verify_layer_flush() -> None:
    """Fuse residual adds with the following RMSNorm and flush while building.

    An armed verify layer adds its mixer output and applies the MLP norm in
    one launch, and adds its MLP output together with the next layer's input
    norm. Every few layers the partial graph is submitted so the GPU starts
    while the host is still building the 27B verify.
    """
    try:
        from mlx_vlm.models.qwen3_5.speculative_verifier import (
            Qwen3_5BatchInvariantForward,
        )
    except ImportError:
        return
    original = Qwen3_5BatchInvariantForward._layer
    original_model = Qwen3_5BatchInvariantForward._model
    if getattr(original, "_omlx_flush", False):
        return
    import mlx.core as mx

    def _model(self, model, *args, **kwargs):
        layers = model.layers
        _ROUTE_ARMED.next_norm = {
            id(layer): nxt.input_layernorm for layer, nxt in zip(layers, layers[1:])
        }
        _ROUTE_ARMED.normed = None
        clear_group_sums()
        try:
            return original_model(self, model, *args, **kwargs)
        finally:
            _ROUTE_ARMED.next_norm = None
            _ROUTE_ARMED.normed = None
            clear_group_sums()

    def _mixed(self, layer, hidden, mask, cache, position_ids, position_embeddings):
        pending = getattr(_ROUTE_ARMED, "normed", None)
        if pending is not None and pending[0] is hidden:
            normed = pending[1]
        else:
            normed = layer.input_layernorm(hidden)
        if layer.is_linear:
            residual = self._gated_delta(layer.linear_attn, normed, mask, cache)
        else:
            residual = self._attention(
                layer.self_attn,
                normed,
                mask,
                cache,
                position_ids,
                position_embeddings,
            )
        post = layer.post_attention_layernorm
        if not _add_rms_eligible(hidden, residual, post):
            hidden = hidden + residual
            return hidden + self._feed_forward(layer.mlp, post(hidden))
        hidden, normed, sums = add_rms_norm(hidden, residual, post)
        register_group_sums(normed, sums)
        out = self._feed_forward(layer.mlp, normed)
        nxt = (getattr(_ROUTE_ARMED, "next_norm", None) or {}).get(id(layer))
        if nxt is None or not _add_rms_eligible(hidden, out, nxt):
            return hidden + out
        hidden, normed, sums = add_rms_norm(hidden, out, nxt)
        register_group_sums(normed, sums)
        _ROUTE_ARMED.normed = (hidden, normed)
        return hidden

    def _layer(self, layer, hidden, *args, **kwargs):
        if not _is_armed():
            return original(self, layer, hidden, *args, **kwargs)
        hidden = _mixed(self, layer, hidden, *args, **kwargs)
        count = getattr(_ROUTE_ARMED, "layers", 0) + 1
        _ROUTE_ARMED.layers = count
        if count % _FLUSH_LAYERS == 0:
            mx.async_eval(hidden)
        return hidden

    _model._omlx_flush = True
    _layer._omlx_flush = True
    Qwen3_5BatchInvariantForward._layer = _layer
    Qwen3_5BatchInvariantForward._model = _model


def _m1_route(rows: int, K: int, N: int, bits: int, group_size: int, dtype):
    """M1-class kernel for a verify projection ("m1", "m1_mma") or None."""
    if m1_verify_qmv.eligible(rows, K, N, bits, group_size, dtype):
        return "m1"
    if m1_verify_mma.eligible(rows, K, N, bits, group_size, dtype):
        return "m1_mma"
    return None


@cache
def _ordered_skinny(K, N, bits, dtype):
    return (
        4096 < K <= 8192
        and K % 512 == 0
        and N % 64 == 0
        and N >= 256
        and bits in nax_skinny_qmm.BITS
        and dtype in (mx.bfloat16, mx.float16)
        and nax_skinny_qmm.ordered_parts(K, N) == 4
    )


def skinny_eligible(M: int, K: int, N: int, bits: int, group_size: int, dtype) -> bool:
    """NAX skinny kernel (``nax_skinny_qmm``) for a 9..48-row verify projection.

    It rounds each dequantized weight to the row dtype like ``mma`` and stock's
    multi-row qmm, so it replaces only those: stock from 17 rows,
    and group-64 ``mma`` at 9..16. Group 128 needs the NAX qmm layout
    to match the reduction order. Only split-K projections save a launch.
    """
    if int(group_size) == 128:
        if not _NAX_MMA_MAX_ROWS < M <= 32:
            return False
        return _ordered_skinny(K, N, bits, dtype) and is_nax_available()
    if not nax_skinny_qmm.MIN_ROWS <= int(M) <= nax_skinny_qmm.MAX_ROWS:
        return False
    import mlx.core as mx

    if not (
        int(bits) in nax_skinny_qmm.BITS
        and int(group_size) == 64
        and dtype in (mx.bfloat16, mx.float16)
        and int(K) % 64 == 0
        and int(N) % 32 == 0
        and int(N) >= 1024
        and is_nax_available()
    ):
        return False
    return int(M) > _NAX_MMA_MAX_ROWS or mma_eligible(M, K, N, bits, group_size, dtype)


def stock_qmv_nax(K: int, N: int, bits: int) -> bool:
    """True for the affine shapes stock MLX serves with ``qmv_nax`` at 6 to 16 rows
    (mlx ``use_qmv_mma``)."""
    return (
        is_nax_available()
        and int(bits) != 2
        and int(K) >= 1024
        and int(K) % 128 == 0
        and int(N) % 32 == 0
    )


def _verify_route(rows: int, K: int, N: int, bits: int, group_size: int, dtype):
    """Kernel an armed verify projection runs ("m1", "m1_mma", "sg8", "skinny",
    "mma" or "vk"), or None for the stock qmm."""
    if 6 <= int(rows) <= 16 and stock_qmv_nax(K, N, bits):
        return None
    m1 = _m1_route(rows, K, N, bits, group_size, dtype)
    if m1:
        return m1
    if sg8_eligible(rows, K, N, bits, group_size, dtype):
        if rows < _SG8_SINGLE_MIN_ROWS_NAX and is_nax_available():
            return None
        return "sg8"
    if skinny_eligible(rows, K, N, bits, group_size, dtype):
        return "skinny"
    if matrix_rows_qmm.eligible(rows, K, N, bits, group_size, dtype):
        return "matrix_rows"
    if mma_eligible(rows, K, N, bits, group_size, dtype):
        return "mma"
    if rows <= 6 and vk_eligible(rows, K, N, bits, group_size, dtype):
        return "vk"
    return None


def _beats_stock(layer, key: tuple) -> bool:
    route, tiles, width, outputs, _bits, _group_size, dtype = key
    shape = (8 * tiles, width, dtype, _probe_launches(width, outputs))
    return faster_on_this_gpu(
        ("verify_stock", *key),
        _launch_chain(lambda x: run_route(layer, x, route), *shape),
        _launch_chain(lambda x: _stock_linear(layer, x), *shape),
        rounds=_STOCK_PROBE_ROUNDS,
    )


def _route_key(layer, rows: int, width: int, outputs: int, dtype) -> tuple:
    bits, group_size = layer.bits, layer.group_size
    route = _verify_route(rows, width, outputs, bits, group_size, dtype)
    return route, (rows + 7) // 8, width, outputs, bits, group_size, dtype


def _layer_route(layer, rows: int, width: int, outputs: int, dtype):
    key = _route_key(layer, rows, width, outputs, dtype)
    return key[0] if _TIMED_ROUTES.get(key, True) else None


def choose_routes(target, drafter) -> None:
    """Time the verify kernels for every projection of both models.

    Runs once at load. Requests only read the verdicts, and a shape that was never
    timed keeps its own kernel.
    """
    if mx.default_device() != mx.gpu:
        return
    started = time.perf_counter()
    set_verify_qmm_armed(True)
    try:
        language = getattr(target, "language_model", target)
        verified = [module for _, module in language.named_modules()]
        drafting = [module for _, module in drafter.named_modules()]
        if is_nax_available():
            for module in verified + drafting:
                if isinstance(module, nn.QuantizedLinear) and module.mode == "affine":
                    tensor_rows_route(module, _TENSOR_PROBE_ROWS, module.scales.dtype)
            return
        _time_routes(verified + drafting)
        for module in filter(_calls_project, verified):
            _time_shared_launches(module)
        for module in drafting:
            _time_shared_launches(module)
    except Exception:
        logger.warning("Verify kernel timing failed", exc_info=True)
    finally:
        set_verify_qmm_armed(False)
    logger.info("Verify kernels timed in %.1fs", time.perf_counter() - started)


def _time_routes(modules) -> None:
    untimed = {}
    for layer in modules:
        if not isinstance(layer, nn.QuantizedLinear) or layer.mode != "affine":
            continue
        for rows in _ROUTE_ROWS:
            key = _route_key(layer, rows, *_tensor_sides(layer), layer.scales.dtype)
            if key[0] in ("sg8", "mma") and key not in _TIMED_ROUTES:
                untimed[key] = layer
    for (route, tiles, width, *_, dtype), layer in untimed.items():
        x = mx.zeros((8 * tiles, width), dtype=dtype)
        mx.eval(run_route(layer, x, route), _stock_linear(layer, x))
    for key, layer in untimed.items():
        _TIMED_ROUTES[key] = _beats_stock(layer, key)


def _calls_project(module) -> bool:
    source = sys.modules.get(type(module).__module__)
    return getattr(source, "project", None) is project


def _time_shared_launches(module) -> None:
    groups = [names for names in _OTHER_LAUNCHES if all(n in module for n in names)]
    if "q_proj" in module:
        groups.append([name for name in _ATTENTION_INPUTS if name in module])
    for names in groups:
        linears = [module[name] for name in names]
        if all(isinstance(linear, nn.QuantizedLinear) for linear in linears):
            dtype = linears[0].scales.dtype
            key = _table_key(linears, dtype)
            if key not in _TABLE_ROUTES:
                _TABLE_ROUTES[key] = _time_row_table(linears, key)


def _stock_linear(layer, x):
    return mx.quantized_matmul(
        x,
        layer.weight,
        layer.scales,
        layer.biases,
        transpose=True,
        group_size=layer.group_size,
        bits=layer.bits,
    )


def shares_launch(x, *linears) -> bool:
    """Whether ``project`` runs ``linears`` in one launch for the rows of ``x``."""
    return _row_table_wins(linears, x.shape[0] * x.shape[1], x.dtype)


def _table_key(linears, dtype) -> tuple:
    return dtype, *(
        (one.weight.shape, one.scales.shape, one.bits, one.scales.dtype, "bias" in one)
        for one in linears
    )


def _row_table_wins(linears, rows: int, dtype) -> bool:
    return (
        row_table_qmm.MIN_ROWS <= rows <= row_table_qmm.MAX_ROWS
        and _is_armed()
        and not is_nax_available()
        and all(isinstance(linear, nn.QuantizedLinear) for linear in linears)
        and _TABLE_ROUTES.get(_table_key(linears, dtype), False)
    )


def _time_row_table(linears, key: tuple) -> bool:
    dtype = linears[0].scales.dtype
    if not (
        row_table_qmm.eligible(linears, row_table_qmm.MAX_ROWS, dtype)
        and row_table_qmm.runs(linears, dtype)
    ):
        return False
    width = _tensor_sides(linears[0])[0]
    launches = _probe_launches(width, sum(_tensor_sides(one)[1] for one in linears))
    shape = (row_table_qmm.MAX_ROWS, width, dtype, launches)
    return faster_on_this_gpu(
        ("row_table", *key),
        _launch_chain(lambda x: row_table_qmm.multiply(x, linears), *shape),
        _launch_chain(lambda x: [linear(x[None])[0] for linear in linears], *shape),
        margin=_TABLE_MARGIN,
        rounds=_STOCK_PROBE_ROUNDS,
    )


def _sharing_a_tensor_launch(linears, rows: int, dtype) -> list[int]:
    if (
        len(linears) < 2
        or not is_nax_available()
        or is_row_exact_armed()
        or not all(isinstance(linear, nn.QuantizedLinear) for linear in linears)
    ):
        return []
    cores = nax_skinny_qmm.gpu_cores()
    narrow = [i for i, one in enumerate(linears) if one.scales.shape[0] // 32 < cores]
    if rows <= nax_skinny_qmm.MAX_ROWS:
        armed = _is_armed() and rows >= _SG8_MIN_ROWS
        shared = list(range(len(linears))) if narrow and armed else []
    elif nax_skinny_qmm.underfills_gpu([linears[i] for i in narrow], rows):
        shared = narrow
    else:
        shared = []
    if shared and linears[shared[0]].group_size == 128:
        if not _NAX_MMA_MAX_ROWS < rows <= 32:
            return []
        width = linears[0].scales.shape[1] * 128
        # Every output has to use the same four contiguous K partitions.
        if all(
            nax_skinny_qmm.reads(one, dtype, 128)
            and one.scales.shape[1] * 128 == width
            and _ordered_skinny(width, one.scales.shape[0], one.bits, dtype)
            for one in linears
        ):
            return shared
        return []
    return shared if all(nax_skinny_qmm.reads(linears[i], dtype) for i in shared) else []


def project(x, *linears) -> list:
    """``x`` through every linear, side by side or, where faster, in one launch."""
    shared = _sharing_a_tensor_launch(linears, x.shape[0] * x.shape[1], x.dtype)
    if shared:
        together = nax_skinny_qmm.multiply(
            x.reshape(-1, x.shape[2]), [linears[i] for i in shared]
        )
        outs = dict(zip(shared, together))
        return [
            outs[i].reshape(*x.shape[:2], -1) if i in outs else linear(x)
            for i, linear in enumerate(linears)
        ]
    if not shares_launch(x, *linears):
        outs = [linear(x) for linear in linears]
        if len(outs) == 1 or is_nax_available():
            return outs
        # mlx: ops are encoded by distance from the output, which parts these launches.
        return mx.depends(outs, outs)
    batch, length, width = x.shape
    outs = row_table_qmm.multiply(x.reshape(batch * length, width), linears)
    return [out.reshape(batch, length, -1) for out in outs]


def run_route(layer, x2, route: str, *, sums=None):
    """``layer`` applied to the (rows, K) input ``x2`` through the ``route`` kernel.

    Returns None when the route cannot read the layer's scales dtype.
    """
    if (
        route in ("m1", "m1_mma", "skinny", "matrix_rows")
        and layer.scales.dtype != x2.dtype
    ):
        return None
    args = (x2, layer.weight, layer.scales, layer.biases)
    if route == "m1":
        return m1_verify_qmv.m1_qmm(*args, bits=layer.bits, group_size=layer.group_size)
    if route == "m1_mma":
        return m1_verify_mma.m1_mma_qmm(
            *args, bits=layer.bits, group_size=layer.group_size
        )
    if route == "sg8":
        return vk_qmm_sg8(
            *args, group_size=layer.group_size, bits=layer.bits, sums=sums
        )
    if route == "skinny":
        K, N = int(x2.shape[1]), int(layer.scales.shape[0])
        return nax_skinny_qmm.skinny_qmm(*args, K, N, bits=layer.bits)
    if route == "matrix_rows":
        return matrix_rows_qmm.multiply(
            *args, bits=layer.bits, group_size=layer.group_size
        )
    if route == "mma":
        return vk_qmm_mma(*args, group_size=layer.group_size, bits=layer.bits)
    return vk_qmm(*args, bits=layer.bits, group_size=layer.group_size)


def takes_verify_route(layer, rows: int, dtype) -> bool:
    """Whether a ``rows``-row call of ``layer`` (an ``nn.QuantizedLinear``)
    now leaves the stock qmm: row-exact mode, or an armed verify route."""
    if rows < 2 or not getattr(type(layer), "_omlx_verify_qmm_patched", False):
        return False
    if is_row_exact_armed():
        return True
    if not _is_armed() or getattr(layer, "mode", "affine") != "affine":
        return False
    return _layer_route(layer, rows, *_tensor_sides(layer), dtype) is not None


def apply_verify_qmm_patch() -> bool:
    """Route verify-shaped ``nn.QuantizedLinear`` calls to the vk kernels.

    Strictly gated: only while the MTP verify flag is armed
    (``set_verify_qmm_armed``), only rank-3 inputs whose rows (batch x block)
    fall in 3..6 (split-K) or 7..24 (mma), only affine layouts the kernels
    support. Everything else takes the stock path.
    """
    global _QL_PATCHED
    if _QL_PATCHED:
        return True

    import mlx.nn as nn

    cls = nn.QuantizedLinear
    if getattr(cls, "_omlx_verify_qmm_patched", False):
        _QL_PATCHED = True
        return True

    orig_call = cls.__call__

    from .row_exact_qmv import quantized_linear as row_exact_linear

    def patched_call(self, x):
        if is_row_exact_armed() and x.ndim >= 2 and x.size // x.shape[-1] > 1:
            return row_exact_linear(self, x)
        if (
            not _is_armed()
            or x.ndim != 3
            or getattr(self, "mode", "affine") != "affine"
            or (x.shape[0] == 1 and x.shape[1] < 2)
        ):
            return orig_call(self, x)
        batch, length, K = x.shape
        rows = batch * length
        N = self.scales.shape[0]
        if 6 <= rows <= 16 and stock_qmv_nax(K, N, self.bits):
            return orig_call(self, x)
        if tensor_rows_route(self, rows, x.dtype):
            route = "skinny"
        else:
            route = _layer_route(self, rows, K, N, x.dtype)
        if route is None:
            return orig_call(self, x)
        try:
            # Batched verify rows (requests x block) share one weight pass.
            y = run_route(self, x.reshape(rows, K), route, sums=group_sums_for(x))
            if y is None:
                return orig_call(self, x)
            if hasattr(self, "bias"):
                y = y + self.bias
            return y.reshape(batch, length, N)
        except Exception:
            logger.debug("verify qmm route failed; stock fallback", exc_info=True)
            return orig_call(self, x)

    cls.__call__ = patched_call
    cls._omlx_verify_qmm_patched = True
    _patch_verify_swiglu()
    _patch_verify_grouped_linears()
    _patch_verify_layer_flush()
    _QL_PATCHED = True
    logger.info(
        "MTP verify qmm patch applied (rows 2..6 split-K, 7..8 sg8, 9..24 mma%s%s)",
        "; NAX: skinny 9..48" if is_nax_available() else "",
        "; M1: qmv 2..4 (6/8-bit 3..4), mma 5..16" if m1_verify_qmv.enabled() else "",
    )
    return True
