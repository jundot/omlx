# SPDX-License-Identifier: Apache-2.0
"""Expert offload for Inkling 2's routed experts.

``Inkling2Experts`` keeps its own forward (interleaved ``w13``, softcapped
SwiGLU, NVFP4 post-scales), so like the DeepSeek V4 adapter this one swaps
slot tensors into its ``w13``/``w2`` projections and translates expert ids to
slot ids through ``SlotCache``. ``_Inkling2SlotCache`` extends ``SlotCache``
for Inkling 2 only (leaving DeepSeek V4 and GLM's shared LRU behavior
unchanged) with decay-scored eviction, native staging, overlapped decode,
within-layer prefill read-ahead, and memory-guard slot release/restore.
"""

from __future__ import annotations

import logging
import time
import weakref
from collections import Counter
from concurrent.futures import wait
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
    _OVERLAP_GRACE_S,
    _SCORE_DECAY,
    _SCORE_DECAY_EVERY,
    CheckpointExpertStore,
    _drain,
    _GLUStoreView,
    _gpu_keepalive,
    _io_batch,
    _io_pool,
    _minimum_experts,
)
from ..moe_slot_cache import INFLIGHT_BYTES, SlotCache, _fields
from .model import _NVFP4_DENOMINATOR, Inkling2Layer

logger = logging.getLogger(__name__)

_OVERLAP_MAX_ROUTES = 64


def _drain_slot_pending(pending: dict) -> None:
    if pending:
        _drain(
            {
                k: [(None, None, None, f) for _, _, f in grp]
                for k, grp in pending.items()
            }
        )


class _Inkling2SlotCache(SlotCache):
    """Inkling 2 slot cache with decay-scored eviction, staging, overlap,
    read-ahead, and memory-guard slot release/restore."""

    def __init__(
        self,
        glu,
        capacity: int,
        view: _GLUStoreView,
        projs,
        floor: int = 8,
    ):
        self.glu = glu
        self.view = view
        self.projs = tuple(projs)
        self.n_experts = glu[projs[0]]["weight"].shape[0]
        self.full_capacity = min(capacity, self.n_experts)
        self.floor = min(max(int(floor), 1), self.full_capacity)
        self.capacity = self.full_capacity
        self._staging = None

        self.resident: dict[str, list] = {}
        self.global_scales: dict[str, mx.array] = {}
        self._slot_specs: dict[str, list[tuple[str, tuple[int, ...], mx.Dtype]]] = {}
        for proj in self.projs:
            lin = glu[proj]
            specs = []
            for field in _fields(lin):
                src = lin[field]
                specs.append((field, tuple(src.shape[1:]), src.dtype))
            self._slot_specs[proj] = specs
            if "global_scale" in lin:
                self.global_scales[proj] = lin["global_scale"]

        self._writes = [
            (proj, field, proj)
            for proj in self.projs
            for field, _, _ in self._slot_specs[proj]
        ]
        self.expert_bytes = sum(
            view.plan(src, field, 0).nbytes for _, field, src in self._writes
        )
        self.score = np.zeros(self.n_experts, dtype=np.float32)
        self._calls = 0
        self.hits = self.misses = 0
        self.fetched_bytes = 0
        self._allocate(self.full_capacity)

    def _allocate(self, capacity: int) -> None:
        self.capacity = capacity
        self.resident = {}
        for proj in self.projs:
            lin = self.glu[proj]
            arrays = []
            for field, tail_shape, dtype in self._slot_specs[proj]:
                slots = mx.zeros((capacity, *tail_shape), dtype=dtype)
                setattr(lin, field, slots)
                arrays.append(slots)
            if proj in self.global_scales:
                gslots = mx.ones((capacity,), dtype=mx.float32)
                lin.global_scale = gslots
                arrays += [self.global_scales[proj], gslots]
            self.resident[proj] = arrays
        self.slot_of: dict[int, int] = {}
        self.slot_expert = np.full(capacity, -1, dtype=np.int64)
        self.free = list(range(capacity))
        self.map = mx.full((self.n_experts,), -1, dtype=mx.int32)
        self.warm = False

    def _resize(self, capacity: int) -> None:
        slots = np.flatnonzero(self.slot_expert >= 0)
        if len(slots) > capacity:
            counts = self.score[self.slot_expert[slots]]
            slots = np.sort(slots[np.argsort(-counts, kind="stable")[:capacity]])
        experts = self.slot_expert[slots]
        n = len(slots)
        in_place = n == 0 or int(slots[-1]) == n - 1
        index = mx.array(slots, dtype=mx.int32)

        def rows(a: mx.array) -> mx.array:
            if n == capacity and not in_place:
                return mx.take(a, index, axis=0)
            out = mx.zeros((capacity,) + a.shape[1:], dtype=a.dtype)
            if n:
                out[:n] = a[:n] if in_place else mx.take(a, index, axis=0)
            return out

        new_slot_expert = np.full(capacity, -1, dtype=np.int64)
        new_slot_expert[:n] = experts
        scale_rows = (
            mx.array(np.maximum(new_slot_expert, 0)) if self.global_scales else None
        )

        new_tensors: dict[str, dict[str, mx.array]] = {}
        eval_list = []
        for proj in self.projs:
            lin = self.glu[proj]
            proj_map = {}
            for field, _, _ in self._slot_specs[proj]:
                resized = rows(lin[field])
                proj_map[field] = resized
                eval_list.append(resized)
            if proj in self.global_scales:
                gout = self.global_scales[proj][scale_rows]
                proj_map["global_scale"] = gout
                eval_list.append(gout)
            new_tensors[proj] = proj_map

        slot_map = np.full(self.n_experts, -1, dtype=np.int32)
        slot_map[experts] = np.arange(n, dtype=np.int32)
        expert_map = mx.array(slot_map)
        mx.eval(expert_map, *eval_list)

        self.resident = {}
        for proj in self.projs:
            lin = self.glu[proj]
            arrays = []
            for field, _, _ in self._slot_specs[proj]:
                arr = new_tensors[proj][field]
                setattr(lin, field, arr)
                arrays.append(arr)
            if proj in self.global_scales:
                garr = new_tensors[proj]["global_scale"]
                lin.global_scale = garr
                arrays += [self.global_scales[proj], garr]
            self.resident[proj] = arrays

        self.map = expert_map
        self.capacity = capacity
        self.slot_of = {int(e): s for s, e in enumerate(experts.tolist())}
        self.slot_expert = new_slot_expert
        self.free = list(range(n, capacity))
        self.warm = n == self.n_experts

    def release_slots(self, capacity: int | None = None) -> int:
        """Shrink to ``capacity`` slots (default ``floor``); return bytes freed."""
        capacity = self.floor if capacity is None else max(int(capacity), self.floor)
        if capacity >= self.capacity:
            return 0
        freed = (self.capacity - capacity) * self.expert_bytes
        self._resize(capacity)
        return freed

    def restore_slots(self) -> int:
        """Grow back to full capacity, keeping resident experts."""
        if self.capacity >= self.full_capacity:
            return 0
        added = (self.full_capacity - self.capacity) * self.expert_bytes
        self._resize(self.full_capacity)
        return added

    def _bind_staging(self) -> None:
        staging = self.view._store._staging
        self._staging = staging.for_owner() if staging is not None else None

    def _plans(self, e: int) -> list:
        return [
            (write, self.view.plan(write[2], write[1], e)) for write in self._writes
        ]

    def _reserve(self, protected) -> int:
        if self.free:
            return self.free.pop()
        scores = self.score[self.slot_expert].copy()
        for e in protected:
            slot = self.slot_of.get(e)
            if slot is not None:
                scores[slot] = np.inf
        slot = int(np.argmin(scores))
        victim = int(self.slot_expert[slot])
        del self.slot_of[victim]
        self.slot_expert[slot] = -1
        self.map[victim] = -1
        return slot

    def _install(self, e: int, raws: list, protected) -> int:
        convert = self._staging.to_mx if self._staging else CheckpointExpertStore.to_mx
        slot = self._reserve(protected)
        try:
            for (proj, field, _), plan, raw in raws:
                self.glu[proj][field][slot] = convert(plan, raw)
        except BaseException:
            self.free.append(slot)
            raise
        self.slot_expert[slot] = e
        if self.global_scales:
            # mlx: a slot write chains onto the table until a read evaluates it
            rows = mx.array(np.maximum(self.slot_expert, 0))
            for proj, scale in self.global_scales.items():
                self.glu[proj]["global_scale"][:] = scale[rows]
        self.slot_of[e] = slot
        self.map[e] = slot
        self.fetched_bytes += sum(plan.nbytes for _, plan, _ in raws)
        self.warm = len(self.slot_of) == self.n_experts
        return slot

    def read_ahead(self, ids, limit: int) -> dict:
        """Start reading up to ``limit`` missing experts without mutating state."""
        self._bind_staging()
        pool = _io_pool()
        out: dict[int, list] = {}
        if pool is None or limit <= 0:
            return out
        read_fn = self._staging.read if self._staging else CheckpointExpertStore.read
        cap_limit = max(1, min(limit, INFLIGHT_BYTES // max(1, self.expert_bytes)))
        for e in dict.fromkeys(int(x) for x in ids):
            if len(out) >= cap_limit:
                break
            if e not in self.slot_of:
                out[e] = [
                    (write, plan, pool.submit(read_fn, plan))
                    for write, plan in self._plans(e)
                ]
        return out

    def ensure_ids(self, ids, on_slow_read=None, pending=None) -> bool:
        """Load missing experts through the shared reader and protect current hits."""
        self._bind_staging()
        pending = dict(pending or {})
        needed = list(dict.fromkeys(int(e) for e in ids))
        if len(needed) > self.capacity:
            _drain_slot_pending(pending)
            raise ValueError("SlotCache capacity is smaller than the call's routes")

        np.add.at(self.score, np.asarray(ids, dtype=np.int64), 1.0)
        self._calls += 1
        if self._calls % _SCORE_DECAY_EVERY == 0:
            self.score *= _SCORE_DECAY

        misses = []
        for e in needed:
            if e in self.slot_of:
                self.hits += 1
            else:
                misses.append(e)
        if not misses:
            _drain_slot_pending(pending)
            return False

        protected = frozenset(needed)
        pool = _io_pool()
        read_fn = self._staging.read if self._staging else CheckpointExpertStore.read
        window = 0
        if pool is not None:
            window = max(
                1, min(_io_batch(), INFLIGHT_BYTES // max(1, self.expert_bytes))
            )
        submitted = 0
        keepalive = barrier = None
        slow = False

        def submit(limit: int) -> None:
            nonlocal submitted
            if pool is None:
                return
            while submitted < min(limit, len(misses)):
                e = misses[submitted]
                submitted += 1
                if e not in pending:
                    pending[e] = [
                        (write, plan, pool.submit(read_fn, plan))
                        for write, plan in self._plans(e)
                    ]

        try:
            submit(window)
            deadline = time.perf_counter() + _OVERLAP_GRACE_S
            for done, e in enumerate(misses):
                self.misses += 1
                submit(done + window)
                group = pending.get(e)
                if on_slow_read is not None:
                    futures = [f for _, _, f in group or ()]
                    timeout = max(0.0, deadline - time.perf_counter())
                    if futures and wait(futures, timeout=timeout).not_done:
                        slow = True
                        barrier = on_slow_read()
                        keepalive = _gpu_keepalive()
                    on_slow_read = None

                if group is not None:
                    if keepalive is not None:
                        keepalive.wait([f for _, _, f in group])
                    if barrier is not None:
                        mx.eval(barrier)
                        barrier = None
                    raws = [(write, plan, f.result()) for write, plan, f in group]
                    pending.pop(e, None)
                else:
                    if barrier is not None:
                        mx.eval(barrier)
                        barrier = None
                    raws = [
                        (write, plan, read_fn(plan)) for write, plan in self._plans(e)
                    ]

                self._install(e, raws, protected)
                del raws
        finally:
            _drain_slot_pending(pending)
        return slow


class OffloadedInkling2Experts(nn.Module):
    """``Inkling2Experts`` whose experts live in an ``_Inkling2SlotCache``."""

    def __init__(
        self,
        experts,
        capacity: int,
        view: _GLUStoreView,
        floor: int = 8,
        overlap: bool = True,
    ):
        super().__init__()
        self.cache = _Inkling2SlotCache(
            experts, capacity, view, projs=("w13", "w2"), floor=floor
        )
        self._overlap = overlap

    def _weighted(self, z, inds, weights, sorted_rows: bool):
        c = self.cache
        scale = c.global_scales.get("w2")
        if scale is not None and not c.glu.w2.scales_in_kernel(z.dtype):
            weights = weights * (scale[inds] * (1.0 / _NVFP4_DENOMINATOR))
        return (z, weights, None) if sorted_rows else (z, weights)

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
        sorted_rows: bool,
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
        return self._weighted(z, inds, weights, sorted_rows)

    def unreduced(
        self,
        x: mx.array,
        inds: mx.array,
        weights: mx.array,
        sorted_rows: bool = False,
    ):
        """Expert outputs [N, K, H] and weights [N, K], as
        ``Inkling2Experts.unreduced``; the outputs are in route order."""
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
            return self._unreduced_overlap(x, inds, weights, call, sorted_rows)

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
            return self._weighted(z, inds, weights, sorted_rows)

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
        ahead: dict = {}
        try:
            for idx_c, (start, end) in enumerate(chunks):
                chunk = sorted_ids[start:end]
                uniq = np.unique(chunk).tolist()
                c.ensure_ids(uniq, pending=ahead)
                ahead = {}
                slots = mx.take(c.map, mx.array(chunk, dtype=mx.int32))
                xe = mx.take(
                    x, mx.array(order[start:end] // k, dtype=mx.int32), axis=0
                )
                o = c.glu.routes(xe, slots[:, None], call)[:, 0]
                if idx_c + 1 < len(chunks):
                    s1, e1 = chunks[idx_c + 1]
                    ahead = c.read_ahead(
                        np.unique(sorted_ids[s1:e1]).tolist(), _io_batch()
                    )
                mx.eval(o)
                outs.append(o)
        finally:
            _drain_slot_pending(ahead)
        inverse = mx.array(np.argsort(order, kind="stable"), dtype=mx.int32)
        z = mx.take(mx.concatenate(outs), inverse, axis=0).reshape(n_tok, k, -1)
        return self._weighted(z, inds, weights, sorted_rows)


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
    n_experts_set = {layer.mlp.experts.w13.weight.shape[0] for layer in layers}
    use_asym = (
        num_passes > 1
        and len(n_experts_set) == 1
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
        if use_asym:
            is_core = core_start <= layer.layer_idx < core_end
            capacity = min(n_experts, core_cap if is_core else outer_cap)
        else:
            capacity = min(
                n_experts, max(minimum, round(n_experts * resident_fraction))
            )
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
