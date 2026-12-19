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
from .compact_decode import decode
from .compact_down import project_down
from .compact_pack import pack_experts
from .compact_up import project_up
from .moe import SwitchClampedReLU2MLP, _combine_experts, clamped_relu2

_PREFILL_ROWS_PER_EXPERT = (16, 40, 64, 100)


def _use_qmv(rows: int, experts: int) -> bool:
    # Exactly the complement of m5._nax_rows_ok for the original 3-D bank.
    # The stock per-row and tiled reductions are not interchangeable.
    return rows < 16 or rows // experts < 4


def _can_prefill(rows: int, plan: nax.Plan) -> bool:
    if (
        rows * 7168 >= 2**31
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


def prepare_compaction() -> frozenset[nax.Plan]:
    """Check prefill, packing, vector decode, and reconstruction before shard reads."""
    checked = prepare_prefill()
    if len(checked) != len(_PREFILL_ROWS_PER_EXPERT):
        return frozenset()

    # Use the same eight live unit weights as the prefill canary, but build
    # them through the real packer. Nine offsets select device addressing.
    experts = 8
    w1 = mx.full((experts, 7168, 192), 0x22222222, dtype=mx.uint32)
    s1 = mx.full((experts, 7168, 48), 127, dtype=mx.uint8)
    # Mark a live scale outside the unit input so blank filling cannot pass.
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
    # At the BF16 clamp rounding point the unit input still rounds to one.
    y = decode(x, indices, packed[:6], packed[-1])
    if y.shape != (1, 1, 10, 1536) or not mx.all(y == 8).item():
        raise RuntimeError("Compact MXFP4 decode canary failed")

    # Unsupported routes need both restoration kernels after the original
    # weights are gone. Check the live rows and the canonical dead values.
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


def prepare_prefill() -> frozenset[nax.Plan]:
    """Compile and check the four aligned schedules once at eager model load.

    MLX uses constant memory for inputs shorter than eight elements.
    Keep offsets in device memory as in the full bank. No model forward,
    prompt, random draw, or persistent GPU buffer is needed.
    """
    # Eight live columns, at indices 0..7. E2M1 code 2 at E8M0 scale 127
    # is 1. The unit input selects one weight in each live W1 row; W2
    # must sum exactly eight ones at every output, including tail tiles.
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


def pack_available(weights: dict[str, mx.array], pending: dict[str, int]) -> dict:
    """Release original banks as soon as all four tensors have arrived."""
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
        result = pack_experts(*(weights[k] for k in keys), min_saving=0.10)
        if result is None:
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


def _restore_weights(w1, s1, w2, offsets, ranks):
    """Rebuild one dense layer from its packed banks and original column ranks."""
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
        restore(w2, (experts, 1536, 896), []),
    )


class CompactSwitch(nn.Module):
    """Match stock per-row and sorted arithmetic using compact routed weights."""

    def __init__(
        self,
        switch: SwitchClampedReLU2MLP,
        offsets: mx.array,
        segments: mx.array,
        ranks: mx.array,
        cap: int,
        checked_plans: frozenset[nax.Plan],
    ):
        super().__init__()
        self.switch = switch
        self.offsets = offsets
        self.segments = segments
        self.ranks = ranks
        self.cap = cap
        self._checked_plans = checked_plans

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
        )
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
        y = project_down(h, idx, w2.weight, w2.scales, self.offsets, self.segments)
        if weighted_sum and indices.shape[-1] in quant_fast.moe_weighted_sum_top_ks():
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
            y = decode(x, indices.astype(mx.uint32), bank, self.cap)
            if not weighted_sum:
                return y
            # Mirror the stock sorted path's FP32 accumulation. The output is
            # already in router order, so its inverse permutation is identity.
            sorted_path = indices.size >= 64 or indices.shape[-2] > 2
            if (
                sorted_path
                and indices.shape[-1] in quant_fast.moe_weighted_sum_top_ks()
            ):
                inv_order = mx.arange(indices.size, dtype=mx.uint32)
                return quant_fast.moe_weighted_sum(
                    y.reshape(-1, 1, 1536), inv_order, scores
                )
            return _combine_experts(y, scores)

        if eligible and _prefill_plan(indices.size, experts) in self._checked_plans:
            return self._prefill(x, indices, scores, weighted_sum)

        y = self._expanded()(x, indices, scores, weighted_sum)
        # Retaining the lazy graph across layers retains every expanded bank.
        mx.eval(y)
        return y
