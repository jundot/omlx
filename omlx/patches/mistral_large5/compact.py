# SPDX-License-Identifier: Apache-2.0
"""Exact-zero channel compaction for routed, non-gated MXFP4 experts."""

from copy import copy
from functools import cache

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.switch_layers import _scatter_unsort

from ...custom_kernels.quant_matmul import fast as quant_fast
from .. import m5_gather_qmm as m5
from .. import m5_gather_qmm_nax as nax
from ..moe_routes import sort_routes
from .column_down import (
    column_scales,
    identity_bank,
    restore_rows,
    row_scales,
    sparse_down,
    supported,
    to_columns,
    to_rows,
)
from .compact_decode import decode
from .compact_down import project_down
from .compact_pack import MIN_SAVING, pack_experts
from .compact_up import project_up
from .moe import (
    SwitchClampedReLU2MLP,
    _can_sum_routes,
    _combine_experts,
    _sort_experts,
    clamped_relu2,
)

_PREFILL_ROWS_PER_EXPERT = (16, 40, 64, 100)
_PREFILL_MAX_ROWS = (2**31 - 1) // 7168
RESTORE_MIN_TOKENS = _PREFILL_MAX_ROWS // 10 + 1


def _use_qmv(rows: int, experts: int) -> bool:
    # mlx: GatherQMM runs per-row qmv below 16 rows or 4 rows per expert.
    return rows < 16 or rows // experts < 4


def _can_prefill(rows: int, plan: nax.Plan) -> bool:
    if (
        rows > _PREFILL_MAX_ROWS
        or not getattr(mx.gather_qmm, "_omlx_m5_reroute", False)
        or not m5._on_nax_host()
    ):
        return False
    key = (mx.bfloat16, "mxfp4", 4, 32, plan, True, True)
    return nax._checked(key, nax._self_test) and nax._checked(
        key + ("map",), nax._self_test_map
    )


def _prefill_plan(rows: int, experts: int) -> nax.Plan | None:
    plan = nax._plan(rows, experts, 1536, 7168)
    if plan != nax._plan(rows, experts, 7168, 1536) or not _can_prefill(rows, plan):
        return None
    return plan


def down_path(rows: int, checked: frozenset[nax.Plan]) -> str:
    """The kernel stock dispatch runs for ``rows`` sorted routes over 512 experts."""
    if _use_qmv(rows, 512):
        return "rows"
    return "tiles" if _prefill_plan(rows, 512) in checked else "dense"


def prepare_compaction() -> frozenset[nax.Plan]:
    """Check prefill, packing, vector decode, and reconstruction before shard reads."""
    checked = prepare_prefill()
    if len(checked) != len(_PREFILL_ROWS_PER_EXPERT):
        return frozenset()

    experts = 8
    w1 = mx.full((experts, 7168, 192), 0x22222222, dtype=mx.uint32)
    s1 = mx.full((experts, 7168, 48), 127, dtype=mx.uint8)
    s1[-1, 7, -1] = 126
    w2 = mx.concatenate(
        [
            mx.full((experts, 1536, 1), 0x22222222, dtype=mx.uint32),
            mx.zeros((experts, 1536, 895), dtype=mx.uint32),
        ],
        axis=-1,
    )
    s2 = mx.full((experts, 1536, 224), 127, dtype=mx.uint8)
    packed = pack_experts(w1, s1, w2, s2)
    if packed is None or packed[-1] != 8:
        raise RuntimeError("Compact MXFP4 packing canary failed")
    x = mx.array([[[1] + [0] * 1535]], dtype=mx.bfloat16)
    indices = mx.array([[[*range(experts), 0, 7]]], dtype=mx.uint32)
    y = decode(x, indices, packed[:6], packed[-1])
    if y.shape != (1, 1, 10, 1536) or not mx.all(y == 8).item():
        raise RuntimeError("Compact MXFP4 decode canary failed")

    up, scales, down = _restore_weights(*packed[:3], packed[4], packed[6])
    good = (
        mx.array_equal(up[:, :8], w1[:, :8])
        & mx.all(up[:, 8:] == 0)
        & mx.array_equal(scales, s1)
        & mx.array_equal(down, w2)
    )
    if not good.item():
        raise RuntimeError("Compact MXFP4 reconstruction canary failed")
    return checked


def prepare_columns(checked: frozenset[nax.Plan]) -> bool:
    """Check the column-major kernels against the row-major ones on a small bank.

    Runs once at eager model load, after ``prepare_compaction``. Any mismatch
    keeps the row-major layout.
    """
    experts, per_expert = 8, 16
    key = mx.random.key(7)
    k1, k2, k3, k4, k5 = mx.random.split(key, 5)
    w1 = mx.random.randint(0, 1 << 30, (experts, 7168, 192), key=k1).astype(mx.uint32)
    w1 = w1 * 4
    s1 = mx.random.randint(118, 124, (experts, 7168, 48), key=k2).astype(mx.uint8)
    w2 = mx.random.randint(0, 1 << 30, (experts, 1536, 896), key=k3).astype(mx.uint32)
    # Hidden channels 0-2 and 5 of every eight are dead in every expert.
    w2 = (w2 * 4) & mx.array(0xFF0FF000, dtype=mx.uint32)
    s2 = mx.random.randint(118, 124, (experts, 1536, 224), key=k4).astype(mx.uint8)
    x = mx.random.normal((1, 4, 1536), key=k5).astype(mx.bfloat16)
    indices = mx.array(
        [[[(3 * t + j) % experts for j in range(10)] for t in range(4)]],
        dtype=mx.uint32,
    )
    rows = per_expert * experts
    ids = mx.arange(rows, dtype=mx.uint32) // per_expert
    row_map = mx.arange(rows, dtype=mx.uint32) % 4
    plan = _prefill_plan(rows, experts)

    # Packed bank: decode, prefill and reconstruction.
    old = pack_experts(w1, s1, w2, s2)
    new = pack_experts(w1, s1, w2, s2, columns=True)
    if old is None or new is None:
        return False
    # One token and four take different kernel variants.
    good = all(
        mx.array_equal(
            decode(x[:, :t], indices[:, :t], new[:6], new[-1], True),
            decode(x[:, :t], indices[:, :t], old[:6], old[-1]),
        ).item()
        for t in (1, 4)
    )
    if plan in checked:
        h = project_up(
            x.reshape(4, 1, 1536), row_map, ids, *old[:2], old[4], old[6], old[-1]
        )
        h = clamped_relu2(h, 16.0)
        good = (
            good
            and mx.array_equal(
                project_down(h, ids, *new[2:6], columns=True),
                project_down(h, ids, *old[2:6]),
            ).item()
        )
    restored = _restore_weights(*new[:3], new[4], new[6], True)[2]
    good = good and mx.array_equal(restored, w2).item()
    del old, new, restored

    # Unpacked bank: the layout round trip, decode and prefill.
    weight, scales = to_columns(w2), column_scales(s2)
    good = good and mx.array_equal(to_rows(weight), w2).item()
    h = mx.abs(mx.random.normal((40, 7168), key=k1)).astype(mx.bfloat16)
    h = mx.where(mx.arange(7168) % 5 == 0, h, 0).astype(mx.bfloat16)
    flat = indices.reshape(-1)
    # Ten slots and thirty take different kernel variants; mlx runs both per row.
    good = good and all(
        mx.array_equal(
            sparse_down(h[:n], weight, scales, flat[:n]),
            mx.gather_qmm(
                h[:n, None],
                w2,
                s2,
                None,
                rhs_indices=flat[:n],
                transpose=True,
                group_size=32,
                bits=4,
                mode="mxfp4",
            ).squeeze(-2),
        ).item()
        for n in (10, 30)
    )
    if plan in checked:
        # A bank that keeps every column is its own packed form in both layouts.
        offsets, segments = identity_bank()
        h = h[row_map][:, None]
        good = (
            good
            and mx.array_equal(
                project_down(h, ids, weight, scales, offsets, segments, True, True),
                project_down(h, ids, w2.reshape(-1), s2, offsets, segments),
            ).item()
        )
    return bool(good)


def prepare_prefill() -> frozenset[nax.Plan]:
    """Compile and check the four aligned schedules once at eager model load.

    MLX uses constant memory for inputs shorter than eight elements.
    Keep offsets in device memory as in the full bank. No model forward,
    prompt, random draw, or persistent GPU buffer is needed.
    """
    experts = 8
    offsets = mx.arange(experts + 1, dtype=mx.int32) * 8
    ranks = mx.array([[*range(8), *([-1] * (7168 - 8))]] * experts, dtype=mx.int32)
    segments = mx.array([[0x00FF0000] + [8] * 447] * experts, dtype=mx.uint32)
    w1 = mx.full((experts * 8, 192), 0x22222222, dtype=mx.uint32)
    s1 = mx.full((experts * 8, 48), 127, dtype=mx.uint8)
    w2 = mx.full((experts * 1536,), 0x22222222, dtype=mx.uint32)
    s2 = mx.full((experts, 1536, 224), 127, dtype=mx.uint8)
    x = mx.array([[[1] + [0] * 1535]], dtype=mx.bfloat16)
    checked = set()
    for per_expert in _PREFILL_ROWS_PER_EXPERT:
        rows = per_expert * experts
        plan = _prefill_plan(rows, experts)
        if plan is None:
            continue
        ids = mx.arange(rows, dtype=mx.uint32) // per_expert
        row_map = mx.zeros((rows,), dtype=mx.uint32)
        h = project_up(x, row_map, ids, w1, s1, offsets, ranks, 8)
        y = project_down(h, ids, w2, s2, offsets, segments)
        good = mx.all(h[..., :8] == 1) & mx.all(h[..., 8:] == 0) & mx.all(y == 8)
        if y.shape != (rows, 1, 1536) or not good.item():
            raise RuntimeError(f"Compact MXFP4 prefill canary failed at {rows} rows")
        checked.add(plan)
        del h, y, good
    return frozenset(checked)


def pack_available(
    weights: dict[str, mx.array],
    pending: dict[str, int],
    *,
    columns: bool = False,
) -> dict:
    """Release original banks as soon as all four tensors have arrived.

    A packed bank maps its layer to the ``pack_experts`` result. With ``columns``
    a bank that keeps every channel maps to its column-major down-projection
    weight and scales instead.
    """
    packed = {}
    for prefix in tuple(pending):
        keys = [
            prefix + name
            for name in ("w1.weight", "w1.scales", "w2.weight", "w2.scales")
        ]
        if not all(key in weights for key in keys):
            continue
        index = pending.pop(prefix)
        if weights[keys[0]].shape != (512, 7168, 192):
            continue
        result = pack_experts(
            *(weights[k] for k in keys), min_saving=MIN_SAVING, columns=columns
        )
        if result is None:
            if columns and supported(weights[keys[2]], weights[keys[3]]):
                bank = (to_columns(weights[keys[2]]), column_scales(weights[keys[3]]))
                mx.eval(*bank)
                weights[keys[2]], weights[keys[3]] = bank
                packed[index] = bank
            continue
        for key, tensor in zip(keys, result[:4]):
            weights[key] = tensor
        packed[index] = result
    return packed


@cache
def _expand_kernels():
    up = mx.fast.metal_kernel(
        name="ml5_restore_mxfp4_up",
        input_names=["src", "ranks", "offsets"],
        output_names=["dst"],
        source="""
            uint i = thread_position_in_grid.x;
            uint row = i / stride;
            uint e = row / 7168;
            int rank = ranks[row];
            dst[i] = rank < 0 ? blank : src[(uint(offsets[e]) + uint(rank)) * stride + i % stride];
        """,
    )
    down = mx.fast.metal_kernel(
        name="ml5_restore_mxfp4_down",
        input_names=["src", "ranks", "offsets"],
        output_names=["dst"],
        source="""
            uint i = thread_position_in_grid.x;
            uint row = i / 896;
            uint e = row / 1536;
            uint words = uint(offsets[e + 1] - offsets[e]) / 8;
            uint start = uint(offsets[e]) * 192 + (row % 1536) * words;
            uint col = e * 7168 + (i % 896) * 8;
            uint value = 0;
            for (uint k = 0; k < 8; ++k) {
                int rank = ranks[col + k];
                if (rank >= 0) {
                    uint word = src[start + uint(rank) / 8];
                    value |= ((word >> ((uint(rank) % 8) * 4)) & 15u) << (4 * k);
                }
            }
            dst[i] = value;
        """,
    )
    return up, down


def _restore_weights(w1, s1, w2, offsets, ranks, columns=False):
    up, down = _expand_kernels()
    experts = ranks.shape[0]

    def restore(source, shape, options):
        kernel = up if options else down
        return kernel(
            inputs=[source, ranks, offsets],
            template=options,
            grid=(shape[0] * shape[1] * shape[2], 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[shape],
            output_dtypes=[source.dtype],
        )[0]

    return (
        restore(w1, (experts, 7168, 192), [("stride", 192), ("blank", 0)]),
        restore(s1, (experts, 7168, 48), [("stride", 48), ("blank", 127)]),
        restore_rows(w2, ranks, offsets)
        if columns
        else restore(w2, (experts, 1536, 896), []),
    )


class CompactSwitch(nn.Module):
    """Match stock per-row and sorted arithmetic using compact routed weights."""

    offloaded = False

    def __init__(
        self,
        switch: SwitchClampedReLU2MLP,
        offsets: mx.array,
        segments: mx.array,
        ranks: mx.array,
        cap: int,
        checked_plans: frozenset[nax.Plan],
        columns: bool = False,
    ):
        super().__init__()
        self.switch = switch
        self.offsets = offsets
        self.segments = segments
        self.ranks = ranks
        self.cap = cap
        self._checked_plans = checked_plans
        # The down-projection bank is column-major (see column_down).
        self._columns = columns

    def _expanded(self):
        dense = copy(self.switch)
        dense.w1 = copy(self.switch.w1)
        dense.w2 = copy(self.switch.w2)
        dense.w1.weight, dense.w1.scales, dense.w2.weight = _restore_weights(
            self.switch.w1.weight,
            self.switch.w1.scales,
            self.switch.w2.weight,
            self.offsets,
            self.ranks,
            self._columns,
        )
        if self._columns:
            dense.w2.scales = row_scales(self.switch.w2.scales)
        return dense

    def _prefill(self, x, indices, scores, weighted_sum):
        x_tok, row_map, idx, inv = sort_routes(mx.expand_dims(x, (-2, -3)), indices)
        idx = idx.astype(mx.uint32)
        w1, w2 = self.switch.w1, self.switch.w2
        h = project_up(
            x_tok,
            row_map,
            idx,
            w1.weight,
            w1.scales,
            self.offsets,
            self.ranks,
            self.cap,
        )
        h = clamped_relu2(h, self.switch.clamp_scale)
        y = project_down(
            h, idx, w2.weight, w2.scales, self.offsets, self.segments, self._columns
        )
        if weighted_sum and _can_sum_routes(y, indices):
            return quant_fast.moe_weighted_sum(y, inv, scores)
        y = _scatter_unsort(y, inv, indices.shape).squeeze(-2)
        return _combine_experts(y, scores) if weighted_sum else y

    def __call__(self, x, indices, scores=None, weighted_sum=False):
        eligible = (
            not self.training
            and x.dtype == mx.bfloat16
            and x.ndim == 3
            and x.shape[-1] == 1536
            and indices.shape == (*x.shape[:2], 10)
            and indices.size > 0
        )
        experts = self.ranks.shape[0]
        if eligible and _use_qmv(indices.size, experts):
            w1, w2 = self.switch.w1, self.switch.w2
            bank = (
                w1.weight,
                w1.scales,
                w2.weight,
                w2.scales,
                self.offsets,
                self.segments,
            )
            ids = indices.astype(mx.uint32)
            if self._columns:
                y = decode(x, ids, bank, self.cap, columns=True)
            else:
                y = decode(x, ids, bank, self.cap)
            if not weighted_sum:
                return y
            if _sort_experts(indices) and _can_sum_routes(y, indices):
                inv_order = mx.arange(indices.size, dtype=mx.uint32)
                return quant_fast.moe_weighted_sum(
                    y.reshape(-1, 1, 1536), inv_order, scores
                )
            return _combine_experts(y, scores)

        if eligible and _prefill_plan(indices.size, experts) in self._checked_plans:
            return self._prefill(x, indices, scores, weighted_sum)

        y = self._expanded()(x, indices, scores, weighted_sum)
        # mlx: an unevaluated graph keeps every layer's expanded bank alive.
        mx.eval(y)
        return y
