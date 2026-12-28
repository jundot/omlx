# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from concurrent.futures import wait

import mlx.core as mx
import numpy as np

from ..custom_kernels.moe_staging import load_routes

INFLIGHT_BYTES = 512 * 1024 * 1024

# Eviction score decay (the best setting of a replayed-trace grid).
SCORE_DECAY = 0.7
SCORE_DECAY_EVERY = 4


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
        self.slot_expert = [-1] * self.capacity
        self.free = list(range(self.capacity))
        self.map = mx.full((self.n_experts,), -1, dtype=mx.int32)
        self.score = np.zeros(self.n_experts, dtype=np.float32)
        self._calls = 0
        self.hits = self.misses = 0
        self.fetched_bytes = 0
        self.warm = False
        self._ahead: dict[int, list] = {}
        self._writes = [(proj, field, proj) for proj in projs for field in fields[proj]]
        self.expert_bytes = sum(
            view.plan(src, field, 0).nbytes for _, field, src in self._writes
        )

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

    def _layout(self):
        """One (slot table, disk slab) pair per field, in :meth:`_plans` order.

        The native transport reads each expert's bytes straight into the table, so
        a slab must be exactly the table's per-expert size.
        """
        return [
            (self.glu[proj][field], (plan.fd, plan.offset, plan.nbytes))
            for (proj, field, _), (_, plan) in zip(self._writes, self._plans(0))
        ]

    def start_reads(self, indices):
        """Schedule this block's reads into the slot tables.

        Returns ``(slots, result)``: evaluating ``slots`` performs the reads, and
        ``result`` reports the cache state they produced. None when the native
        transport is unavailable or cannot take the tables.
        """
        if load_routes is None:
            return None
        layout = self._layout()
        decay = (self._calls + 1) % SCORE_DECAY_EVERY == 0
        return load_routes(
            mx.contiguous(indices),
            [table for table, _ in layout],
            [slab for _, slab in layout],
            list(self.slot_expert),
            list(self.free),
            self.score.tobytes(),
            SCORE_DECAY if decay else 1.0,
        )

    def finish_reads(self, slots, result):
        """Adopt the state a scheduled block of reads produced. The bytes are
        already in the tables, so this copies nothing."""
        try:
            mx.eval(slots)
            outcome = result()
            if outcome is not None:
                scores, hits, misses, update, error = outcome
                if update is not None:
                    self.free, self.slot_expert, assigned, self.map = update
                    self.slot_of = {int(e): int(s) for e, s in assigned.items()}
                    self.warm = len(self.slot_of) == self.n_experts
                    self._sync_global_scales()
                self.score = np.frombuffer(scores, dtype=np.float32).copy()
        except BaseException:
            self.reset()
            raise
        if outcome is None:
            raise ValueError("Invalid expert index or too many distinct experts")
        self._calls += 1
        self.hits += hits
        self.misses += misses
        self.fetched_bytes += misses * self.expert_bytes

    def reset(self) -> None:
        """Drop every slot after a failed read: no table row is reachable."""
        self.slot_of.clear()
        self.slot_expert = [-1] * self.capacity
        self.free = list(range(self.capacity))
        self.map = mx.full((self.n_experts,), -1, dtype=mx.int32)
        self.warm = False
        self.release_read_ahead()

    def _sync_global_scales(self) -> None:
        if not self.global_scales:
            return
        # mlx: a slot write chains onto the table until a read evaluates it
        rows = mx.maximum(mx.array(self.slot_expert), 0)
        for proj, scale in self.global_scales.items():
            self.glu[proj]["global_scale"][:] = scale[rows]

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
        """Load missing experts, native transport first, then the shared reader.

        The native reads each slab straight into its slot row; the reader path
        converts and copies it instead. Every caller passes at most ``capacity``
        routes, which is the whole-set bound the native enforces.
        """
        if len(ids):
            batch = self.start_reads(mx.array(ids, dtype=mx.uint32))
            if batch is not None:
                self.finish_reads(*batch)
                return
        needed = list(dict.fromkeys(int(e) for e in ids))
        np.add.at(self.score, np.asarray(ids, dtype=np.int64), 1.0)
        self._calls += 1
        if self._calls % SCORE_DECAY_EVERY == 0:
            self.score *= SCORE_DECAY
        misses = []
        for e in needed:
            if e in self.slot_of:
                self.slot_of[e] = self.slot_of.pop(e)
                self.hits += 1
            else:
                misses.append(e)
        if not misses:
            return
        protected = set(needed)
        pending: dict[int, list] = {}
        store, pool, batch = self.view.reader()
        window = 0
        if pool is not None:
            window = max(1, min(batch, INFLIGHT_BYTES // max(1, self.expert_bytes)))
        submitted = 0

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
            for done, e in enumerate(misses):
                submit(done + window)
                if e in pending:
                    raws = [(write, plan, f.result()) for write, plan, f in pending[e]]
                else:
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
                self._sync_global_scales()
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
