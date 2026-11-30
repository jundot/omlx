# SPDX-License-Identifier: Apache-2.0
"""Expert offload for Inkling 2's routed experts.

``Inkling2Experts`` keeps its own forward (interleaved ``w13``, softcapped
SwiGLU, NVFP4 post-scales), so like the DeepSeek V4 adapter this one swaps
slot tensors into its ``w13``/``w2`` projections and translates expert ids to
slot ids through the shared ``moe_slot_cache.SlotCache``. Over-capacity prefill
runs expert-major chunks through ``routes`` with the kernel of the whole call,
overlaps next-chunk and next-layer reads, and takes the w2 post-scale from the
full ``global_scale`` table.
"""

from __future__ import annotations

import logging
import weakref
from collections import Counter
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ...custom_kernels.moe_staging import EXPERTS as _STAGING_MAX_EXPERTS
from ...custom_kernels.moe_staging import MAX_BYTES as _STAGING_MAX_BYTES
from ...custom_kernels.moe_staging import NATIVE_AVAILABLE as _STAGING_AVAILABLE
from ...custom_kernels.moe_staging import Staging
from ...scheduler import _sync_and_clear_cache
from ..moe_expert_offload import (
    CheckpointExpertStore,
    _GLUStoreView,
    _io_batch,
    _io_pool,
    _minimum_experts,
)
from ..moe_slot_cache import SlotCache, _drain_slot_pending
from .model import _NVFP4_DENOMINATOR, Inkling2Layer

logger = logging.getLogger(__name__)

_OVERLAP_MAX_ROUTES = 64


class OffloadedInkling2Experts(nn.Module):
    """``Inkling2Experts`` whose experts live in a shared ``SlotCache``."""

    def __init__(
        self,
        experts,
        capacity: int,
        view: _GLUStoreView,
        floor: int = 8,
        overlap: bool = True,
    ):
        super().__init__()
        self.cache = SlotCache(
            experts, capacity, view, projs=("w13", "w2"), floor=floor
        )
        self._overlap = overlap
        self._pending_ahead: dict = {}
        self._next_experts = None

    def drain_ahead(self) -> None:
        """Cancel or finish any pending cross-layer read-ahead futures."""
        ahead = self._pending_ahead
        self._pending_ahead = {}
        _drain_slot_pending(ahead)

    def _weighted(self, z: mx.array, inds: mx.array, weights: mx.array):
        c = self.cache
        scale = c.global_scales.get("w2")
        if scale is not None and not c.glu.w2.scales_in_kernel(z.dtype):
            weights = weights * (scale[inds] * (1.0 / _NVFP4_DENOMINATOR))
        return z, weights

    def _routes_subset(
        self,
        x: mx.array,
        flat: list[int],
        pos: list[int],
        n_tok: int,
        k: int,
        call: tuple[int, int, int],
    ) -> mx.array:
        c = self.cache
        slots = mx.take(c.map, mx.array([flat[p] for p in pos], dtype=mx.int32))
        if n_tok == 1:
            return c.glu.routes(x, slots[None, :], call)[0]
        xe = mx.take(x, mx.array([p // k for p in pos], dtype=mx.int32), axis=0)
        return c.glu.routes(xe, slots[:, None], call)[:, 0]

    def _unreduced_overlap(
        self,
        x: mx.array,
        inds: mx.array,
        weights: mx.array,
        call: tuple[int, int, int],
    ):
        c = self.cache
        n_tok, k = inds.shape
        flat = inds.reshape(-1).tolist()
        hit = [e in c.slot_of for e in flat]
        hit_pos = [p for p, h in enumerate(hit) if h]
        z_hit = None

        def on_slow_read():
            nonlocal z_hit
            if hit_pos:
                z_hit = self._routes_subset(x, flat, hit_pos, n_tok, k, call)
                mx.async_eval(z_hit)
            return z_hit

        slow = c.ensure_ids(flat, on_slow_read=on_slow_read)
        if z_hit is None:
            z = c.glu.routes(x, mx.take(c.map, inds), call)
        else:
            miss_pos = [p for p, h in enumerate(hit) if not h]
            z_miss = self._routes_subset(x, flat, miss_pos, n_tok, k, call)
            z_cat = mx.concatenate([z_hit, z_miss], axis=0)
            back = [0] * len(flat)
            for row, p in enumerate(hit_pos + miss_pos):
                back[p] = row
            z = mx.take(z_cat, mx.array(back, dtype=mx.int32), axis=0).reshape(
                n_tok, k, -1
            )
        if slow:
            mx.async_eval(z)
        return self._weighted(z, inds, weights)

    def unreduced(self, x: mx.array, inds: mx.array, weights: mx.array):
        """Expert outputs [N, K, H] and weights [N, K], as
        ``Inkling2Experts.unreduced``."""
        c = self.cache
        n_tok, k = inds.shape
        call = (inds.size, n_tok, c.n_experts)

        if (
            self._overlap
            and not c.warm
            and inds.size <= _OVERLAP_MAX_ROUTES
            and (n_tok * k <= c.capacity or n_tok == 1)
            and _io_pool() is not None
        ):
            return self._unreduced_overlap(x, inds, weights, call)

        ids = None
        fits = n_tok * k <= c.capacity or n_tok == 1
        if not fits:
            ids = inds.reshape(-1).tolist()
            fits = len(set(ids)) <= c.capacity
        if fits:
            if ids is not None:
                c.ensure_ids(ids)
            else:
                c.ensure(inds)
            z = c.glu.routes(x, mx.take(c.map, inds), call)
            return self._weighted(z, inds, weights)

        ids_np = np.asarray(ids, dtype=np.int64)
        resident = np.zeros(c.n_experts, dtype=bool)
        if c.slot_of:
            resident[list(c.slot_of)] = True
        order = np.argsort(ids_np + c.n_experts * ~resident[ids_np], kind="stable")
        sorted_ids = ids_np[order]
        run_starts = np.concatenate(([0], np.flatnonzero(np.diff(sorted_ids)) + 1))
        cuts = run_starts[:: c.capacity].tolist() + [len(ids)]
        chunks = list(zip(cuts[:-1], cuts[1:]))
        outs = []
        ahead: dict = self._pending_ahead
        self._pending_ahead = {}
        try:
            for idx_c, (start, end) in enumerate(chunks):
                chunk = sorted_ids[start:end]
                uniq = np.unique(chunk).tolist()
                if any(e not in c.slot_of for e in uniq):
                    c.ensure_ids(uniq, pending=ahead)
                    ahead = {}
                else:
                    c.ensure_ids(uniq)
                slots = mx.take(c.map, mx.array(chunk, dtype=mx.int32))
                xe = mx.take(
                    x, mx.array(order[start:end] // k, dtype=mx.int32), axis=0
                )
                o = c.glu.routes(xe, slots[:, None], call)[:, 0]
                if idx_c + 1 < len(chunks):
                    if not ahead:
                        s1, e1 = chunks[idx_c + 1]
                        ahead = c.read_ahead(
                            np.unique(sorted_ids[s1:e1]).tolist(), _io_batch()
                        )
                elif n_tok >= 256 and self._next_experts is not None:
                    nxt = self._next_experts
                    if isinstance(nxt, OffloadedInkling2Experts) and not nxt.cache.warm:
                        nxt.drain_ahead()
                        nc = nxt.cache
                        cold = [e for e in range(nc.n_experts) if e not in nc.slot_of]
                        if cold:
                            nxt._pending_ahead = nc.read_ahead(
                                cold, min(_io_batch(), 12)
                            )
                mx.eval(o)
                outs.append(o)
        finally:
            _drain_slot_pending(ahead)
        inverse = mx.array(np.argsort(order, kind="stable"), dtype=mx.int32)
        z = mx.take(mx.concatenate(outs), inverse, axis=0).reshape(n_tok, k, -1)
        return self._weighted(z, inds, weights)


def _post_with_eager_moe(layer):
    proxy = weakref.proxy(layer)
    attn = mx.compile(lambda *a: Inkling2Layer._post_attn(proxy, *a))
    mlp = mx.compile(lambda *a: Inkling2Layer._post_mlp(proxy, *a))

    def post(out, gate, h, mlp_blocks, s2, s3, messages=None):
        residual, x, x32, s2 = attn(out, gate, h, mlp_blocks, s2, messages)
        z, zw = proxy.mlp.unreduced(x, x32)
        h_out, s3 = mlp(residual, z, zw, s3, h)
        return h_out, s2, s3

    return post


def _configure_staging(
    store: CheckpointExpertStore, staging_sizes: dict[int, int]
) -> None:
    if not staging_sizes:
        return
    per_expert_padded = sum(
        ((size + 16383) // 16384 * 16384) * count
        for size, count in staging_sizes.items()
    )
    if per_expert_padded <= 0:
        return
    n_experts = min(_STAGING_MAX_EXPERTS, _STAGING_MAX_BYTES // per_expert_padded)
    if n_experts < 4:
        logger.warning(
            "inkling2 moe staging: per-expert footprint (%.2f MiB) exceeds "
            "128 MiB cap; using bytes",
            per_expert_padded / (1024 * 1024),
        )
        return
    sizes = [
        size
        for size, count in sorted(staging_sizes.items())
        for _ in range(count * n_experts)
    ]
    store._staging = Staging(sizes, store.read, store.to_mx)
    logger.info(
        "inkling2 moe staging: %d-expert pool (%.1f MiB)",
        n_experts,
        (per_expert_padded * n_experts) / (1024 * 1024),
    )


def apply_inkling2_moe_expert_offload(
    model, model_dir: Path, resident_fraction: float = 0.25
) -> int:
    """Wrap every Inkling 2 layer's routed experts; returns the number wrapped."""
    layers = [m for m in model.modules() if isinstance(m, Inkling2Layer)]
    if not layers:
        return 0
    store = CheckpointExpertStore(model_dir)
    minimum = _minimum_experts(model_dir)

    text_mod = getattr(model, "model", model)
    text_args = getattr(text_mod, "args", None)
    loop_cfg = getattr(text_args, "loop_config", None) or {}
    core_start = int(loop_cfg.get("core_start", -1))
    core_end = int(loop_cfg.get("core_end", -1))
    num_passes = int(loop_cfg.get("num_passes", 1))
    use_asym = (
        num_passes > 1
        and 0 <= core_start < core_end <= len(layers)
        and resident_fraction < 0.99
    )
    core_layers = [l for l in layers if core_start <= l.layer_idx < core_end]
    outer_layers = [l for l in layers if not (core_start <= l.layer_idx < core_end)]

    n0 = layers[0].mlp.experts.w13.weight.shape[0]
    uniform_cap = min(n0, max(minimum, round(n0 * resident_fraction)))
    if use_asym and core_layers and outer_layers:
        total_slots = uniform_cap * len(layers)
        outer_cap = min(n0, max(minimum, round(n0 * resident_fraction * 0.68)))
        core_cap = min(
            n0,
            max(
                minimum,
                round((total_slots - outer_cap * len(outer_layers)) / len(core_layers)),
            ),
        )
    else:
        core_cap = outer_cap = uniform_cap

    total_bytes = resident_bytes = 0
    staging_sizes: dict[int, int] = {}
    use_staging = resident_fraction < 1.0 and _STAGING_AVAILABLE

    for layer in layers:
        experts = layer.mlp.experts
        n_experts = experts.w13.weight.shape[0]
        is_core = use_asym and (core_start <= layer.layer_idx < core_end)
        capacity = min(n_experts, core_cap if is_core else outer_cap)
        layer_bytes = sum(
            a.nbytes for _, a in nn.utils.tree_flatten(experts.parameters())
        )
        total_bytes += layer_bytes
        resident_bytes += layer_bytes * capacity // n_experts
        path = f"model.layers.{layer.layer_idx}.mlp.experts"
        wrapped = OffloadedInkling2Experts(
            experts, capacity, _GLUStoreView(store, path), floor=minimum
        )
        if use_staging:
            for size, count in Counter(
                p.nbytes for _, p in wrapped.cache._plans(0)
            ).items():
                staging_sizes[size] = max(staging_sizes.get(size, 0), count)
        layer.mlp.experts = wrapped
        layer._post_compiled = _post_with_eager_moe(layer)
        layer._post_exact = _post_with_eager_moe(layer)
        _sync_and_clear_cache()

    if use_staging:
        _configure_staging(store, staging_sizes)

    logger.info(
        "inkling2 moe expert offload: wrapped %d layers at %.1f%% avg residency "
        "(core=%d/%d [%.1f%%], outer=%d/%d [%.1f%%], expert tables: %.2f GB total, "
        "%.2f GB resident, overlap=True, staging=%s)",
        len(layers),
        100 * resident_fraction,
        core_cap,
        n0,
        100 * core_cap / n0,
        outer_cap,
        n0,
        100 * outer_cap / n0,
        total_bytes / 1e9,
        resident_bytes / 1e9,
        store._staging is not None,
    )
    return len(layers)


__all__ = ["OffloadedInkling2Experts", "apply_inkling2_moe_expert_offload"]
