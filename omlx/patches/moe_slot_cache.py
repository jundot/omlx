# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import time
from concurrent.futures import wait

import mlx.core as mx
import numpy as np

from .moe_expert_offload import (
    _OVERLAP_GRACE_S,
    _SCORE_DECAY,
    _SCORE_DECAY_EVERY,
    CheckpointExpertStore,
    _drain,
    _GLUStoreView,
    _gpu_keepalive,
    _io_batch,
    _io_pool,
)

INFLIGHT_BYTES = 512 * 1024 * 1024


def _fields(lin) -> tuple[str, ...]:
    return ("weight", "scales") + (
        ("biases",) if lin.get("biases") is not None else ()
    )


def _drain_slot_pending(pending: dict) -> None:
    if pending:
        _drain(
            {
                k: [(None, None, None, f) for _, _, f in grp]
                for k, grp in pending.items()
            }
        )


class SlotCache:
    """Decay-scored slots living inside the module's own projection tensors."""

    moe_offload_cache = True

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
                gout = mx.ones((capacity,), dtype=mx.float32)
                if n:
                    gsrc = lin["global_scale"]
                    gout[:n] = gsrc[:n] if in_place else mx.take(gsrc, index, axis=0)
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
        self.slot_expert = np.full(capacity, -1, dtype=np.int64)
        self.slot_expert[:n] = experts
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

    def ensure(self, idx: mx.array) -> None:
        if self.warm:
            return
        self.ensure_ids(idx.reshape(-1).tolist())

    def read_ahead(self, ids, limit: int) -> dict:
        """Start reading up to ``limit`` missing experts without mutating cache state."""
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
