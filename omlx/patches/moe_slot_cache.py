# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import threading
import time
from collections import deque
from concurrent.futures import wait

import mlx.core as mx
import numpy as np

INFLIGHT_BYTES = 512 * 1024 * 1024


def _fields(lin) -> tuple[str, ...]:
    return ("weight", "scales") + (("biases",) if lin.get("biases") is not None else ())


def expert_groups(cache, ids):
    order = np.lexsort((ids, ~np.isin(ids, list(cache.slot_of))))
    sorted_ids = ids[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_ids)) + 1]
    return order, sorted_ids, [*starts[:: cache.capacity], ids.size]


class SlotCache:
    """LRU slots living inside the module's own projection tensors."""

    moe_offload_cache = True

    def __init__(self, glu, capacity: int, view, projs):
        self.glu = glu
        self.view = view
        fields = (
            projs if isinstance(projs, dict) else {p: _fields(glu[p]) for p in projs}
        )
        first = next(iter(fields))
        self.n_experts = glu[first][fields[first][0]].shape[0]
        self.capacity = min(capacity, self.n_experts)
        self.resident: dict[str, list] = {}
        self.global_scales: dict[str, mx.array] = {}
        for proj in projs:
            lin = glu[proj]
            arrays = []
            for field in fields[proj]:
                src = lin[field]
                slots = mx.zeros((self.capacity, *src.shape[1:]), dtype=src.dtype)
                setattr(lin, field, slots)
                arrays.append(slots)
            if "global_scale" in lin:
                self.global_scales[proj] = lin["global_scale"]
                lin.global_scale = mx.ones((self.capacity,), dtype=mx.float32)
                arrays += [self.global_scales[proj], lin["global_scale"]]
            self.resident[proj] = arrays
        self.slot_of: dict[int, int] = {}
        self.slot_expert = [0] * self.capacity
        self.free = list(range(self.capacity))
        self.map = mx.full((self.n_experts,), -1, dtype=mx.int32)
        self.hits = self.misses = 0
        self.fetched_bytes = 0
        self.warm = False
        self._ahead: dict[int, list] = {}
        self._hot_staged: deque = deque()
        self._hot_lock = threading.Lock()
        self._writes = [(proj, field, proj) for proj in projs for field in fields[proj]]
        self.expert_bytes = sum(
            view.plan(src, field, 0).nbytes for _, field, src in self._writes
        )

    def _install_hot_bytes(self, e: int, raws: list) -> bool:
        """Install pre-read raw slabs into a free slot without evicting."""
        if not self.free or e in self.slot_of:
            return False
        store, _, _ = self.view.reader()
        slot = self.free.pop()
        try:
            for (proj, field, _), plan, raw in raws:
                self.glu[proj][field][slot] = store.to_mx(plan, raw)
        except BaseException:
            self.free.append(slot)
            raise
        self.slot_expert[slot] = e
        if self.global_scales:
            rows = mx.array(self.slot_expert)
            for proj, scale in self.global_scales.items():
                self.glu[proj]["global_scale"][:] = scale[rows]
        self.slot_of[e] = slot
        self.map[e] = slot
        self.fetched_bytes += sum(plan.nbytes for _, plan, _ in raws)
        self.warm = len(self.slot_of) == self.n_experts
        return True

    def _drain_hot_staged(self, needed: list[int] | None = None) -> int:
        """Install any background-staged hot experts into free slots."""
        if not self._hot_staged:
            return 0
        with self._hot_lock:
            items = list(self._hot_staged)
            self._hot_staged.clear()
        if not self.free:
            return 0
        needed_set = set(needed) if needed is not None else set()
        priority = [it for it in items if it[0] in needed_set]
        deferred = [it for it in items if it[0] not in needed_set]
        installed = 0
        for e, raws in priority:
            if not self.free:
                break
            if self._install_hot_bytes(e, raws):
                installed += 1
        reserve = sum(1 for e in needed_set if e not in self.slot_of)
        for e, raws in deferred:
            if len(self.free) <= reserve:
                break
            if self._install_hot_bytes(e, raws):
                installed += 1
        return installed

    def ensure(self, idx: mx.array) -> None:
        if self.warm:
            return
        self.ensure_ids(idx.reshape(-1).tolist())

    def route(self, idx):
        self.ensure(idx)
        return self.map[idx]

    def _plans(self, e):
        return [
            (write, self.view.plan(write[2], write[1], e)) for write in self._writes
        ]

    def read_ahead(self, ids) -> int:
        """Start reads a later ``ensure_ids`` would otherwise wait for.

        The window is the ``INFLIGHT_BYTES`` bound ``ensure_ids`` enforces, and
        carried entries count against it when that call consumes them.
        """
        store, pool, batch = self.view.reader()
        if pool is None:
            return 0
        window = max(1, min(batch, INFLIGHT_BYTES // max(1, self.expert_bytes)))
        room = window - len(self._ahead)
        started = 0
        for e in dict.fromkeys(int(v) for v in ids):
            if started >= room:
                break
            if e in self.slot_of or e in self._ahead:
                continue
            self._ahead[e] = [
                (write, plan, pool.submit(store.read, plan))
                for write, plan in self._plans(e)
            ]
            started += 1
        return started

    def release_read_ahead(self) -> None:
        """Drop every read-ahead entry a call did not consume."""
        ahead, self._ahead = self._ahead, {}
        futures = [f for group in ahead.values() for _, _, f in group]
        for future in futures:
            future.cancel()
        wait(futures)

    def ensure_ids(self, ids) -> None:
        """Load missing experts through the shared reader and protect current hits."""
        self._ensure_ids_impl(ids)

    def ensure_ids_overlap(
        self,
        ids,
        on_slow_read,
        *,
        grace_s: float = 0.5e-3,
        keepalive_fn=None,
    ) -> bool:
        """Load missing experts while optionally overlapping slow reads with GPU work."""
        return self._ensure_ids_impl(
            ids,
            on_slow_read=on_slow_read,
            grace_s=grace_s,
            keepalive_fn=keepalive_fn,
        )

    def _ensure_ids_impl(
        self,
        ids,
        *,
        on_slow_read=None,
        grace_s: float = 0.5e-3,
        keepalive_fn=None,
    ) -> bool:
        """Load missing experts through the shared reader and protect current hits."""
        needed = list(dict.fromkeys(int(e) for e in ids))
        if self._hot_staged:
            self._drain_hot_staged(needed)
        misses = []
        for e in needed:
            if e in self.slot_of:
                self.slot_of[e] = self.slot_of.pop(e)
                self.hits += 1
            else:
                misses.append(e)
        if not misses:
            return False
        protected = set(needed)
        pending: dict[int, list] = {}
        store, pool, batch = self.view.reader()
        window = 0
        if pool is not None:
            window = max(1, min(batch, INFLIGHT_BYTES // max(1, self.expert_bytes)))
        submitted = 0
        keepalive = barrier = None
        slow = False

        def submit(limit):
            nonlocal submitted
            if pool is None:
                return
            while submitted < min(limit, len(misses)):
                e = misses[submitted]
                submitted += 1
                pending[e] = self._ahead.pop(e, None) or [
                    (write, plan, pool.submit(store.read, plan))
                    for write, plan in self._plans(e)
                ]

        try:
            submit(window)
            deadline = time.perf_counter() + grace_s
            for done, e in enumerate(misses):
                submit(done + window)
                group = pending.get(e)
                if on_slow_read is not None:
                    futures = [f for _, _, f in group or ()]
                    timeout = max(0.0, deadline - time.perf_counter())
                    if futures and wait(futures, timeout=timeout).not_done:
                        slow = True
                        barrier = on_slow_read()
                        keepalive = keepalive_fn() if keepalive_fn is not None else None
                    on_slow_read = None
                if group is not None:
                    if keepalive is not None:
                        keepalive.wait([f for _, _, f in group])
                    if barrier is not None:
                        mx.eval(barrier)
                        barrier = None
                    raws = [(write, plan, f.result()) for write, plan, f in group]
                else:
                    if barrier is not None:
                        mx.eval(barrier)
                        barrier = None
                    raws = [
                        (write, plan, store.read(plan))
                        for write, plan in self._plans(e)
                    ]
                if self.free:
                    slot = self.free.pop()
                else:
                    victim = next(v for v in self.slot_of if v not in protected)
                    slot = self.slot_of.pop(victim)
                    self.map[victim] = -1
                for (proj, field, _), plan, raw in raws:
                    self.glu[proj][field][slot] = store.to_mx(plan, raw)
                self.slot_expert[slot] = e
                if self.global_scales:
                    # mlx: a slot write chains onto the table until a read evaluates it
                    rows = mx.array(self.slot_expert)
                    for proj, scale in self.global_scales.items():
                        self.glu[proj]["global_scale"][:] = scale[rows]
                self.slot_of[e] = slot
                self.map[e] = slot
                self.misses += 1
                self.fetched_bytes += sum(plan.nbytes for _, plan, _ in raws)
                pending.pop(e, None)
                del raws
        finally:
            futures = [f for group in pending.values() for _, _, f in group]
            for future in futures:
                future.cancel()
            if futures:
                wait(futures)
        self.warm = len(self.slot_of) == self.n_experts
        return slow
