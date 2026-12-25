# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import threading
import time
from concurrent.futures import wait

import mlx.core as mx
import numpy as np

INFLIGHT_BYTES = 512 * 1024 * 1024

# Eviction score decay (shared with ExpertCache; best setting of trace grid).
_SCORE_DECAY = 0.7
_SCORE_DECAY_EVERY = 4

# Poll interval while the overlap path waits on reads (see _GpuKeepalive).
_KEEPALIVE_PERIOD_S = 50e-6
_KEEPALIVE_LOCAL = threading.local()
# A decode step overlaps only when its first missing expert is still being read
# this long after the reads were issued. Faster reads (page cache, fast internal
# storage) keep the serial order: an idle gap this short barely lowers the GPU
# clock, and splitting the gather in two would cost more than it hides.
_OVERLAP_GRACE_S = 0.5e-3


class _GpuKeepalive:
    """Keep the GPU clocked while the calling thread waits on expert reads.

    Apple GPUs lower their clock after a couple of milliseconds idle, and the
    next burst of work then runs slower until the clock recovers. A decode
    step's reads leave the GPU idle for that long, so the next layer's GPU
    work pays for it; one short gather at the start of the wait does not
    prevent it. While reads are in flight this submits a trivial kernel every
    ``_KEEPALIVE_PERIOD_S``, at most two in flight, so the GPU never goes
    fully idle. The kernels touch nothing the model reads. One per thread:
    engines on different threads use different streams.
    """

    def __init__(self):
        self._x = mx.zeros((8,), dtype=mx.float32)
        self._inflight: list = []

    def wait(self, futures) -> None:
        """Block until ``futures`` finish, keeping the GPU busy meanwhile."""
        while True:
            _, pending = wait(futures, timeout=_KEEPALIVE_PERIOD_S)
            if not pending:
                return
            y = self._x + 1
            mx.async_eval(y)
            self._inflight.append(y)
            if len(self._inflight) > 2:
                mx.eval(self._inflight.pop(0))


def _gpu_keepalive() -> _GpuKeepalive:
    ka = getattr(_KEEPALIVE_LOCAL, "ka", None)
    if ka is None:
        ka = _KEEPALIVE_LOCAL.ka = _GpuKeepalive()
    return ka


def _fields(lin) -> tuple[str, ...]:
    return ("weight", "scales") + (("biases",) if lin.get("biases") is not None else ())


def expert_groups(cache, ids):
    order = np.lexsort((ids, ~np.isin(ids, list(cache.slot_of))))
    sorted_ids = ids[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_ids)) + 1]
    return order, sorted_ids, [*starts[:: cache.capacity], ids.size]


class SlotCache:
    """Decayed-LFU slots living inside the module's own projection tensors."""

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
            if hasattr(lin, "__dict__"):
                # Prevent decode kernels from caching static [:1] buffer views
                # that would become stale and block in-place slot writes.
                object.__setattr__(lin, "_omlx_slot_backed", True)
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
        self.slot_expert = np.full(self.capacity, -1, dtype=np.int64)
        self.free = list(range(self.capacity))
        self.map = mx.full((self.n_experts,), -1, dtype=mx.int32)
        self.score = np.zeros(self.n_experts, dtype=np.float32)
        self._calls = 0
        self._staging = None
        self.hits = self.misses = 0
        self.fetched_bytes = 0
        self.warm = False
        self._ahead: dict[int, list] = {}
        self._writes = [(proj, field, proj) for proj in projs for field in fields[proj]]
        self.expert_bytes = sum(
            view.plan(src, field, 0).nbytes for _, field, src in self._writes
        )

    def _bind_staging(self, store) -> None:
        staging = getattr(store, "_staging", None)
        self._staging = staging.for_owner() if staging is not None else None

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
        self._bind_staging(store)
        read = self._staging.read if self._staging else store.read
        window = max(1, min(batch, INFLIGHT_BYTES // max(1, self.expert_bytes)))
        room = window - len(self._ahead)
        started = 0
        for e in dict.fromkeys(int(v) for v in ids):
            if started >= room:
                break
            if e in self.slot_of or e in self._ahead:
                continue
            self._ahead[e] = [
                (write, plan, pool.submit(read, plan))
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

    def _install(
        self, e: int, raws: list, convert, protected=frozenset()
    ) -> int:
        if self.free:
            slot = self.free.pop()
        else:
            scores = self.score
            # Lowest decayed routing score; ties break in LRU order (slot_of).
            victim = min(
                (v for v in self.slot_of if v not in protected),
                key=scores.__getitem__,
            )
            slot = self.slot_of.pop(victim)
            self.slot_expert[slot] = -1
            self.map[victim] = -1
        try:
            for (proj, field, _), plan, raw in raws:
                self.glu[proj][field][slot] = convert(plan, raw)
        except BaseException:
            # A partial write invalidates the evicted expert too.
            self.slot_expert[slot] = -1
            self.free.append(slot)
            raise
        self.slot_expert[slot] = e
        if self.global_scales:
            # mlx: a slot write chains onto the table until a read evaluates it
            rows = mx.array(np.maximum(self.slot_expert, 0), dtype=mx.int32)
            for proj, scale in self.global_scales.items():
                self.glu[proj]["global_scale"][:] = scale[rows]
        self.slot_of[e] = slot
        self.map[e] = slot
        self.misses += 1
        self.fetched_bytes += sum(plan.nbytes for _, plan, _ in raws)
        return slot

    def ensure_ids(self, ids, on_slow_read=None) -> bool:
        """Load missing experts through the shared reader and protect current hits.

        Evicts the lowest decayed-frequency resident expert (+1 per route,
        x``_SCORE_DECAY`` every ``_SCORE_DECAY_EVERY`` calls, breaking ties by
        LRU order).

        With ``on_slow_read`` (the decode overlap path), checks once at the
        first miss and before any slot write whether that expert's reads finish
        within ``_OVERLAP_GRACE_S`` of being issued. If they do not,
        ``on_slow_read()`` runs and may dispatch GPU work; what it returns is
        evaluated right before the first slot write, and the remaining reads
        are waited on with :class:`_GpuKeepalive`. Returns whether that
        happened.
        """
        raw_ids = [int(e) for e in ids]
        needed = list(dict.fromkeys(raw_ids))
        if len(needed) > self.capacity:
            raise ValueError("Expert cache capacity is smaller than the call's routes")
        if raw_ids:
            np.add.at(self.score, np.asarray(raw_ids, dtype=np.int64), 1.0)
        self._calls += 1
        if self._calls % _SCORE_DECAY_EVERY == 0:
            self.score *= _SCORE_DECAY
        misses = []
        for e in needed:
            if e in self.slot_of:
                self.slot_of[e] = self.slot_of.pop(e)
                self.hits += 1
            else:
                misses.append(e)
        if not misses:
            return False
        protected = frozenset(needed)
        pending: dict[int, list] = {}
        store, pool, batch = self.view.reader()
        self._bind_staging(store)
        read = self._staging.read if self._staging else store.read
        convert = self._staging.to_mx if self._staging else store.to_mx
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
                    (write, plan, pool.submit(read, plan))
                    for write, plan in self._plans(e)
                ]

        try:
            submit(window)
            deadline = time.perf_counter() + _OVERLAP_GRACE_S
            for done, e in enumerate(misses):
                submit(done + window)
                group = pending.get(e)
                if on_slow_read is not None:  # first miss: nothing written yet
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
                        mx.eval(barrier)  # right before the first slot write
                        barrier = None
                    raws = [(write, plan, f.result()) for write, plan, f in group]
                else:
                    raws = [
                        (write, plan, read(plan))
                        for write, plan in self._plans(e)
                    ]
                self._install(e, raws, convert, protected)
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
