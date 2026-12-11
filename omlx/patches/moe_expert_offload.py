# SPDX-License-Identifier: Apache-2.0
"""MoE expert offloading: stream non-resident experts from the checkpoint.

For Mixture-of-Experts models whose expert tables do not fit in memory, keep
only ``resident_fraction`` of each layer's experts in a contiguous slot tensor
and fetch the rest on demand from the model's own safetensors shards
(positional slab reads — no converted copy of the checkpoint, no write
path). Routing is computed exactly as shipped; a cache miss changes *when*
an expert's weights are read, never *which* expert runs. Accuracy is
therefore preserved by construction, at a latency cost (measured on a 26B/128-expert model: accuracy
flat down to 12% residency, throughput falling roughly as memory^0.5).

Applied once post-load, before lazy weights materialize: each stock
``SwitchGLU`` whose projections are quantized and fully covered by the
checkpoint is replaced with an ``OffloadSwitchGLU``. The original module —
and with it the lazy references to the full expert tensors — is dropped, so
the non-resident experts are never materialized at all. Instances that are
unsupported (non-quantized, fused ``gate_up_proj``, per-expert ``bias``, or
tensor names the checkpoint does not contain) are left untouched.

Numerical contract, measured against the pinned mlx-lm: decode and unsorted
prefill are bit-identical to the stock path at any residency; the sorted
prefill kernel (``indices.size >= 64``) is presentation-invariant at real
model dimensions, so full-residency prefill is bit-identical too. Partial
residency can legitimately chunk a prefill below the sort threshold, where
the sorted and unsorted gather_qmm kernels differ by ~4e-3 absolute on
~5-magnitude outputs — rounding, not routing (see the test suite's
assertion policy).
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import struct
import threading
import time
from collections import Counter, namedtuple
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.switch_layers import (
    SwitchGLU,
    _gather_sort,
    _scatter_unsort,
)

from ..custom_kernels.moe_staging import EXPERTS, MAX_BYTES, Staging
from ..custom_kernels.moe_staging import NATIVE_AVAILABLE as STAGING_AVAILABLE
from ..model_settings import is_qwen4_exp_model_type
from ..scheduler import _sync_and_clear_cache
from . import moe_offload_timeline as _timeline
from . import moe_route_capture as _capture
from . import moe_route_predictor as _predictor
from .moe_offload_mirror import MirrorRouter, ShardCopies, require_identical_mirrors

logger = logging.getLogger(__name__)

_PROJS = ("gate_proj", "up_proj", "down_proj")

_PER_EXPERT_PROJ_RE = re.compile(
    r"^(?P<parent>.+)\.experts\.(?P<idx>\d+)\."
    r"(?P<proj>gate_proj|up_proj|down_proj)\.(?P<field>weight|scales|biases)$"
)

# A pending slab read: everything needed to turn a byte range of a shard
# into an mx.array, and nothing that touches MLX or cache state — so the
# ``os.pread`` half can run on any thread. ``copies`` is the shard's
# descriptors in the model directory and its mirrors, or None without mirrors.
_ReadPlan = namedtuple(
    "_ReadPlan", "fd offset nbytes np_dtype mx_view shape copies", defaults=(None,)
)


def _pread_exact(fd: int, offset: int, nbytes: int) -> bytes:
    chunks = []
    got = 0
    while got < nbytes:
        chunk = os.pread(fd, nbytes - got, offset + got)
        if not chunk:
            raise OSError(f"short read of {nbytes} bytes at {offset}")
        chunks.append(chunk)
        got += len(chunk)
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def _pread_exact_into(fd: int, offset: int, dest: memoryview) -> int:
    got = 0
    while got < len(dest):
        n = os.preadv(fd, [dest[got:]], offset + got)
        if not n:
            raise OSError(f"short read of {len(dest)} bytes at {offset}")
        got += n
    return got


def _read_into(plan: _ReadPlan, dest: memoryview) -> int:
    """Read the plan's bytes into ``dest``; same replica routing as ``read``."""
    if plan.copies is None:
        return _pread_exact_into(plan.fd, plan.offset, dest)
    return plan.copies.read(
        plan.nbytes, lambda fd: _pread_exact_into(fd, plan.offset, dest)
    )


def _timed_read_into(layer: int, span: str):
    def timed(plan: _ReadPlan, dest: memoryview) -> int:
        start = _timeline.now()
        n = _read_into(plan, dest)
        _timeline.record(span, layer, plan.nbytes, start)
        return n

    return timed


# safetensors dtype tag -> (numpy transport dtype, mlx dtype to view as).
# bf16 has no numpy equivalent, so it travels as raw uint16 and is
# reinterpreted on the mlx side; everything else converts directly.
_DTYPES = {
    "BF16": (np.uint16, mx.bfloat16),
    "F16": (np.float16, None),
    "F32": (np.float32, None),
    "U32": (np.uint32, None),
    "I32": (np.int32, None),
    "U8": (np.uint8, None),
}


def _minimum_experts(model_dir):
    path = Path(model_dir) / "config.json"
    if not path.exists():
        return 8
    config = json.loads(path.read_text())
    text = config.get("text_config", config)
    return max(
        8,
        *(
            int(text.get(k) or 0)
            for k in (
                "num_experts_per_tok",
                "num_experts_per_token",
                "n_activated_experts",
            )
        ),
    )


class CheckpointExpertStore:
    """Per-expert slab reads from a model directory's safetensors shards.

    Expert tables are stored stacked with the expert axis leading
    (``[num_experts, ...]``), so one expert is a contiguous byte range in the
    shard. Each shard is opened once read-only and read with ``os.pread``,
    which takes the offset as an argument instead of carrying one on the
    descriptor — so reads of different experts are safe to run concurrently,
    off the calling thread. The read splits in two: :meth:`read` produces
    bytes and touches neither MLX nor cache state (any thread), :meth:`to_mx`
    turns those bytes into an array (the calling thread's stream).

    ``mirrors`` are other directories holding the same shards. A read then
    goes to whichever copy :class:`MirrorRouter` expects to finish it first.
    """

    def __init__(self, model_path: str | Path, mirrors: Sequence[str | Path] = ()):
        self._staging = None
        self._specs: dict[str, tuple[Path, str, tuple[int, ...], int]] = {}
        self._fds: dict[Path, int] = {}
        self._copies: dict[Path, ShardCopies] = {}
        self.router: MirrorRouter | None = None
        model_path = Path(model_path)
        for shard in sorted(model_path.glob("*.safetensors")):
            with open(shard, "rb") as f:
                header_len = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(header_len))
            data_base = 8 + header_len
            for name, spec in header.items():
                if name == "__metadata__":
                    continue
                self._specs[name] = (
                    shard,
                    spec["dtype"],
                    tuple(spec["shape"]),
                    data_base + spec["data_offsets"][0],
                )
            # Opened once here, read-only and never mutated afterwards: the
            # store is fully populated before any fetch, which is what makes
            # concurrent reads against it safe without a lock.
            self._fds[shard] = os.open(shard, os.O_RDONLY)
        if mirrors and self._fds:
            require_identical_mirrors(model_path, mirrors)
            self.router = MirrorRouter(1 + len(mirrors))
            for shard, fd in self._fds.items():
                copies = self._copies[shard] = ShardCopies(self.router, fd)
                for mirror in mirrors:
                    copies.fds.append(os.open(Path(mirror) / shard.name, os.O_RDONLY))
            _widen_io_pool(1 + len(mirrors))

    def __del__(self):
        mirrored = [fd for copies in self._copies.values() for fd in copies.fds[1:]]
        for fd in [*self._fds.values(), *mirrored]:
            try:
                os.close(fd)
            except Exception:
                pass

    def __bool__(self) -> bool:
        return bool(self._specs)

    def has(self, name: str) -> bool:
        return name in self._specs

    def spec(self, name: str) -> tuple[tuple[int, ...], str]:
        _, dtype, shape, _ = self._specs[name]
        return shape, dtype

    def _plan(
        self, name: str, start_elem: int, n_elems: int, out_shape: tuple[int, ...]
    ) -> _ReadPlan:
        shard, dtype, _, offset = self._specs[name]
        np_dtype, mx_view = _DTYPES[dtype]
        itemsize = np.dtype(np_dtype).itemsize
        return _ReadPlan(
            self._fds[shard],
            offset + start_elem * itemsize,
            n_elems * itemsize,
            np_dtype,
            mx_view,
            out_shape,
            self._copies.get(shard),
        )

    def plan_expert(self, name: str, expert: int) -> _ReadPlan:
        """Plan one expert's slab of a stacked ``[num_experts, ...]`` tensor."""
        _, _, shape, _ = self._specs[name]
        slab = math.prod(shape[1:])
        return self._plan(name, expert * slab, slab, shape[1:])

    def plan_tensor(self, name: str) -> _ReadPlan:
        """Plan a whole tensor (per-expert checkpoint layouts)."""
        _, _, shape, _ = self._specs[name]
        return self._plan(name, 0, math.prod(shape), shape)

    @staticmethod
    def read(plan: _ReadPlan) -> bytes:
        """The plan's raw bytes. Thread-safe: positional reads only."""
        if plan.copies is None:
            return _pread_exact(plan.fd, plan.offset, plan.nbytes)
        return plan.copies.read(
            plan.nbytes, lambda fd: _pread_exact(fd, plan.offset, plan.nbytes)
        )

    @staticmethod
    def to_mx(plan: _ReadPlan, raw: bytes) -> mx.array:
        """Reinterpret a plan's bytes as its array (host-side, one copy)."""
        out = mx.array(np.frombuffer(raw, dtype=plan.np_dtype).reshape(plan.shape))
        return out.view(plan.mx_view) if plan.mx_view is not None else out

    def fetch_expert(self, name: str, expert: int) -> mx.array:
        """One expert's slab of a stacked ``[num_experts, ...]`` tensor."""
        plan = self.plan_expert(name, expert)
        return self.to_mx(plan, self.read(plan))

    def fetch_tensor(self, name: str) -> mx.array:
        """A whole tensor (per-expert checkpoint layouts)."""
        plan = self.plan_tensor(name)
        return self.to_mx(plan, self.read(plan))


class _GLUStoreView:
    """Adapt the flat store to one SwitchGLU's checkpoint naming scheme.

    Two layouts exist in the wild. Newer conversions store experts stacked
    under the module-tree name (``<glu>.gate_proj.weight`` with shape
    ``[E, ...]``). Older ones store one tensor per expert under the GLU's
    parent (``<parent>.experts.<e>.gate_proj.weight``), which mlx-lm's
    ``sanitize()`` stacks at load — so the stacked names never exist in the
    file. The view hides the difference from :class:`ExpertCache`.
    """

    def __init__(self, store: CheckpointExpertStore, prefix: str,
                 per_expert: bool = False):
        self._store = store
        self._prefix = prefix  # stacked: the GLU path; per-expert: its parent
        self._per_expert = per_expert

    def _name(self, proj: str, field: str, expert: int) -> str:
        if self._per_expert:
            return f"{self._prefix}.experts.{expert}.{proj}.{field}"
        return f"{self._prefix}.{proj}.{field}"

    def has(self, proj: str, field: str) -> bool:
        return self._store.has(self._name(proj, field, 0))

    def plan(self, proj: str, field: str, expert: int) -> _ReadPlan:
        if self._per_expert:
            return self._store.plan_tensor(self._name(proj, field, expert))
        return self._store.plan_expert(self._name(proj, field, 0), expert)

    def fetch(self, proj: str, field: str, expert: int) -> mx.array:
        if self._per_expert:
            return self._store.fetch_tensor(self._name(proj, field, expert))
        return self._store.fetch_expert(self._name(proj, field, 0), expert)


# One reader pool for the whole process. A miss is IO, not compute: the
# useful width is the storage queue depth, so it is wider than the core
# count. ``_IO_WORKERS`` <= 1 keeps the serial path and creates no threads.
# ``_IO_WORKERS`` is one disk's worth of readers; with mirrors the pool gets
# that many per copy, so every disk has a full queue at once instead of the
# copies sharing one disk's depth. At most 4 x ``_IO_WORKERS`` experts'
# payloads are in flight whatever the copy count, which is what bounds the
# extra host memory the pipeline holds.
_IO_WORKERS = 12
_IO_LOCK = threading.Lock()
_IO_POOL: ThreadPoolExecutor | None = None
_IO_BATCH = 0
_IO_CONFIGURED = False
_IO_COPIES = 1


def _io_pool() -> ThreadPoolExecutor | None:
    """The shared reader pool, or ``None`` when reads must stay serial."""
    global _IO_POOL, _IO_BATCH, _IO_CONFIGURED
    with _IO_LOCK:
        if not _IO_CONFIGURED:
            _IO_CONFIGURED = True
            workers = _IO_WORKERS
            if workers > 1:
                _IO_BATCH = 4 * workers
                _IO_POOL = ThreadPoolExecutor(
                    max_workers=workers * _IO_COPIES, thread_name_prefix="omlx-moe-io"
                )
        return _IO_POOL


def _widen_io_pool(copies: int) -> None:
    """Give the pool ``_IO_WORKERS`` readers per copy of the widest store.

    A pool built for fewer copies is replaced. The old pool is shut down
    without waiting: reads already submitted to it still run to completion.
    """
    global _IO_POOL, _IO_CONFIGURED, _IO_COPIES
    with _IO_LOCK:
        if copies <= _IO_COPIES:
            return
        _IO_COPIES = copies
        old, _IO_POOL, _IO_CONFIGURED = _IO_POOL, None, False
    if old is not None:
        old.shutdown(wait=False)


def _io_batch() -> int:
    """Experts whose reads may be in flight at once."""
    _io_pool()
    return _IO_BATCH


def _shutdown_io_pool() -> None:
    """Drop the pool; the next fetch rebuilds it from ``_IO_WORKERS`` (tests)."""
    global _IO_POOL, _IO_BATCH, _IO_CONFIGURED, _IO_COPIES
    with _IO_LOCK:
        pool, _IO_POOL, _IO_BATCH, _IO_CONFIGURED = _IO_POOL, None, 0, False
        _IO_COPIES = 1
    if pool is not None:
        pool.shutdown(wait=True)


# Eviction score decay (the best setting of a replayed-trace grid).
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


def _drain(pending: dict) -> None:
    """Cancel or finish unused reads, so no read outlives the shard descriptors."""
    futures = [f for group in pending.values() for _, _, _, f in group]
    for future in futures:
        future.cancel()
    if futures:
        wait(futures)


class ExpertCache:
    """Contiguous resident slots over one layer's experts.

    A miss evicts the expert with the lowest decayed routing count (+1 per
    route, x``_SCORE_DECAY`` every ``_SCORE_DECAY_EVERY`` calls).

    Holds no reference to the wrapped module's expert tensors — only the
    resident slots and the store view. That is the difference between saving
    memory and adding it: keeping the source tensors referenced alongside the
    slots costs the full expert set *plus* the cache.
    """

    moe_offload_cache = True  # walked by materialize_offload_state / stats

    def __init__(
        self, glu: SwitchGLU, capacity: int, disk: _GLUStoreView, floor: int = 1
    ):
        self.n_experts = glu.gate_proj["weight"].shape[0]
        self.full_capacity = min(capacity, self.n_experts)
        # The capacity release_slots() shrinks to: the routing top-k floor.
        self.floor = min(max(floor, 1), self.full_capacity)
        self.projs = _PROJS
        self.disk = disk
        # Position among the wrapped layers, for the timeline only.
        self.layer = -1
        self._staging = None
        self._slot_specs = {
            name: [
                None if lin.get(f) is None else (lin[f].shape[1:], lin[f].dtype)
                for f in ("weight", "scales", "biases")
            ]
            for name in self.projs
            for lin in (getattr(glu, name),)
        }
        # Per-projection quantization metadata: mixed-bit checkpoints (e.g.
        # oQ profiles with 8-bit down_proj over 4-bit gate/up) are valid and
        # must not inherit gate_proj's parameters.
        self.qparams = {
            name: (
                getattr(glu, name).group_size,
                getattr(glu, name).bits,
                getattr(glu, name).mode,
            )
            for name in self.projs
        }
        self.score = np.zeros(self.n_experts, dtype=np.float32)
        self._calls = 0
        self.hits = self.misses = 0
        self.fetched_bytes = 0
        # Experts evicted since the last timeline route note.
        self.evicted: list[int] = []
        # Prefetch (decode only): expert -> (slot, reads) still landing in the
        # slot. Such a slot is reserved: no eviction picks it, no gather reads it.
        self.inflight: dict[int, tuple[int, list]] = {}
        # Prefetched experts published but not yet routed to.
        self.prefetched_unused: set[int] = set()
        # Wrong guesses cancelled while some of their reads were already
        # running: the slot holds a mix of experts until those reads finish.
        self.discarded: dict[int, list] = {}
        self.prefetch_issued = self.prefetch_used = self.prefetch_evicted_unused = 0
        self.prefetch_cancelled = 0
        # The last call's routes, over all its rows: a decode shrink keeps
        # them, since the next step's routes overlap them most. Kept as the
        # device array, since a warm cache never reads its routes back.
        self.last_routes: mx.array | None = None
        self._allocate(self.full_capacity)
        self.expert_bytes = sum(plan.nbytes for _, _, plan in self._plans(0))

    def _allocate(self, capacity: int) -> None:
        """Replace the slots with ``capacity`` empty ones, dropping every expert."""
        self.capacity = capacity
        self.resident: dict[str, list] = {
            name: [
                None if spec is None else mx.zeros((capacity,) + spec[0], dtype=spec[1])
                for spec in specs
            ]
            for name, specs in self._slot_specs.items()
        }
        self.slot_of: dict[int, int] = {}  # Expert id -> slot
        self.slot_expert = np.full(capacity, -1, dtype=np.int64)
        self.free = list(range(capacity))
        self.map = mx.full((self.n_experts,), -1, dtype=mx.int32)
        self.warm = False

    def _resize(self, capacity: int) -> None:
        """Resize, keeping the last call's routes first, then the hottest experts.

        Kept experts move to the first slots in slot order, so growing a full
        cache keeps every expert in its slot. A failed eval leaves the old state.
        """
        self._settle(wait_all=True)
        slots = np.flatnonzero(self.slot_expert >= 0)
        if len(slots) > capacity:
            counts = self.score[self.slot_expert[slots]]
            if self.last_routes is not None:
                routed = np.array(self.last_routes).reshape(-1)
                counts[np.isin(self.slot_expert[slots], routed)] = np.inf
            slots = np.sort(slots[np.argsort(-counts, kind="stable")[:capacity]])
        experts = self.slot_expert[slots]
        n = len(slots)
        in_place = n == 0 or int(slots[-1]) == n - 1  # slots 0..n-1
        index = mx.array(slots, dtype=mx.int32)

        def rows(a: mx.array) -> mx.array:
            if n == capacity and not in_place:
                return mx.take(a, index, axis=0)
            out = mx.zeros((capacity,) + a.shape[1:], dtype=a.dtype)
            if n:
                out[:n] = a[:n] if in_place else mx.take(a, index, axis=0)
            return out

        resident = {
            name: [None if a is None else rows(a) for a in triple]
            for name, triple in self.resident.items()
        }
        slot_map = np.full(self.n_experts, -1, dtype=np.int32)
        slot_map[experts] = np.arange(n, dtype=np.int32)
        expert_map = mx.array(slot_map)
        mx.eval(
            expert_map,
            *(a for triple in resident.values() for a in triple if a is not None),
        )
        self.resident = resident
        self.map = expert_map
        self.capacity = capacity
        self.slot_of = {int(e): s for s, e in enumerate(experts.tolist())}
        self.slot_expert = np.full(capacity, -1, dtype=np.int64)
        self.slot_expert[:n] = experts
        self.free = list(range(n, capacity))
        self.warm = n == self.n_experts

    def release_slots(self, capacity: int | None = None) -> int:
        """Shrink to ``capacity`` slots (default ``floor``); return the bytes given up.

        The resident experts with the highest routing counts stay resident."""
        capacity = self.floor if capacity is None else max(capacity, self.floor)
        if capacity >= self.capacity:
            return 0
        freed = (self.capacity - capacity) * self.expert_bytes
        self._resize(capacity)
        return freed

    def restore_slots(self, capacity: int | None = None) -> int:
        """Grow back to ``capacity`` (default the full capacity), keeping the resident experts.

        Returns the bytes the slots grew by."""
        target = self.full_capacity if capacity is None else min(capacity, self.full_capacity)
        if self.capacity >= target:
            return 0
        added = (target - self.capacity) * self.expert_bytes
        self._resize(target)
        return added

    def _plans(self, e: int) -> list:
        """Read plans for expert ``e``'s tensors, in slot-write order."""
        out = []
        for name in self.projs:
            rb = self.resident[name][2]
            out.append((name, 0, self.disk.plan(name, "weight", e)))
            out.append((name, 1, self.disk.plan(name, "scales", e)))
            if rb is not None and self.disk.has(name, "biases"):
                out.append((name, 2, self.disk.plan(name, "biases", e)))
        return out

    def _reader(self):
        """The read for this thread's transport, timed when the timeline is on."""
        read = self._staging.read if self._staging else CheckpointExpertStore.read
        if not _timeline.ON:
            return read
        layer = self.layer

        def timed(plan):
            start = _timeline.now()
            raw = read(plan)
            _timeline.record("read", layer, plan.nbytes, start)
            return raw

        return timed

    def _routes(self, idx: mx.array) -> list:
        """Read the routes back from the device, which waits for the router."""
        if not _timeline.ON:
            return idx.reshape(-1).tolist()
        start = _timeline.now()
        ids = idx.reshape(-1).tolist()
        _timeline.record("routing", self.layer, len(ids), start)
        return ids

    def _submit(self, pool, e: int) -> list:
        """Start reading expert ``e``; a task per tensor keeps its reads parallel."""
        read = self._reader()
        return [
            (name, field, plan, pool.submit(read, plan))
            for name, field, plan in self._plans(e)
        ]

    def _submit_into(self, pool, e: int, slot: int, span: str = "read") -> list:
        """Start reading expert ``e`` straight into ``slot`` of the resident tables.

        The bytes land in the arrays' own memory, past MLX: any graph that
        still reads the slot sees them, so the caller must hold the only
        pending reference to it (see :meth:`_ensure_ids`).
        """
        read = _timed_read_into(self.layer, span) if _timeline.ON else _read_into
        return [
            (
                name,
                field,
                plan,
                pool.submit(read, plan, self._slot_bytes(name, field, slot, plan)),
            )
            for name, field, plan in self._plans(e)
        ]

    def _slot_bytes(
        self, name: str, field: int, slot: int, plan: _ReadPlan
    ) -> memoryview:
        table = memoryview(self.resident[name][field]).cast("B")
        row = table.nbytes // self.capacity
        if row != plan.nbytes:
            raise ValueError(
                f"{name} field {field}: slot row is {row} bytes but the checkpoint "
                f"slab is {plan.nbytes}; the resident layout does not match the shard"
            )
        return table[slot * row : (slot + 1) * row]

    def _reserve(self, protected=frozenset(), wait: bool = True) -> int:
        """Claim a slot, evicting the lowest-count expert outside ``protected`` and in-flight prefetches.

        When every slot is protected or loading, ``wait`` lands the in-flight
        prefetches to free one; without it the call returns -1 instead.
        """
        if self.free:
            return self.free.pop()
        scores = self.score[self.slot_expert]
        # By slot owner rather than slot_of: a slot still loading belongs to
        # its expert before the expert is published.
        scores[np.isin(self.slot_expert, [*protected, *self.inflight])] = np.inf
        scores[list(self.discarded)] = np.inf
        if np.isinf(scores).all():
            if not wait:
                return -1
            # Prefetches hold every unprotected slot (a cache shrunk to its
            # floor): land them so they become ordinary residents.
            self._settle(wait_all=True)
            if self.free:
                return self.free.pop()
            scores = self.score[self.slot_expert]
            scores[np.isin(self.slot_expert, list(protected))] = np.inf
        slot = int(np.argmin(scores))
        old_e = int(self.slot_expert[slot])
        if _timeline.ON:
            self.evicted.append(old_e)
        del self.slot_of[old_e]
        if old_e in self.prefetched_unused:
            self.prefetched_unused.discard(old_e)
            self.prefetch_evicted_unused += 1
        self.slot_expert[slot] = -1
        self.map[old_e] = -1
        return slot

    def _write(self, slot: int, payload: list) -> None:
        """Copy one expert's fetched bytes into ``slot``."""
        # A slot assignment may copy the whole table when a graph still
        # references it; in-flight prefetch reads would then land in the old one.
        self._settle(wait_all=True)
        convert = self._staging.to_mx if self._staging else CheckpointExpertStore.to_mx
        start = _timeline.now() if _timeline.ON else 0
        for name, field, plan, raw in payload:
            self.resident[name][field][slot] = convert(plan, raw)
        if _timeline.ON:
            _timeline.record("install", self.layer, len(payload), start)

    def _install(
        self, e: int, payload: list | None = None, protected=frozenset()
    ) -> int:
        if payload is None:
            read = self._reader()
            payload = [(n, f, pl, read(pl)) for n, f, pl in self._plans(e)]
        slot = self._reserve(protected)
        try:
            self._write(slot, payload)
        except BaseException:
            # A partial write invalidates the evicted expert too.
            self.free.append(slot)
            raise
        self._publish(e, slot)
        return slot

    def _publish(self, e: int, slot: int) -> None:
        self.slot_of[e] = slot
        self.slot_expert[slot] = e
        self.map[e] = slot
        self.fetched_bytes += self.expert_bytes
        self.warm = len(self.slot_of) == self.n_experts

    def prefetch(self, ranked: list[list[int]], q: int) -> None:
        """Start reading each token's top ``q`` predicted experts straight into slots, without waiting.

        ``ranked`` holds each token's predicted experts, best first; every
        expert in it is protected from eviction by the guesses, and guesses
        are read best rank first across the tokens.

        Called from the previous layer's decode step, after its routing
        readback: this layer's routes for the step depend on that step's
        tokens, so every earlier gather over these slots has already run and
        nothing reads a slot being written (the same argument as the direct
        path of :meth:`_ensure_ids`). A wrong prediction costs a read and the
        evicted expert; it is never waited on unless a later call needs its slot.
        """
        if self.warm:
            return
        pool = _io_pool()
        if pool is None:
            return
        start = _timeline.now() if _timeline.ON else 0
        self._settle()
        guessed = dict.fromkeys(int(row[r]) for r in range(q) for row in ranked)
        protected = {int(e) for row in ranked for e in row}
        for e in guessed:
            if e in self.slot_of or e in self.inflight:
                continue
            # Half the slots stay evictable, so the next call's real misses
            # never have to wait for guesses to land.
            if len(self.inflight) >= self.capacity // 2:
                break
            # A guess never evicts a resident expert ranked within K for any
            # token, and never waits for a slot.
            slot = self._reserve(protected, wait=False)
            if slot < 0:
                break
            self.slot_expert[slot] = e
            self.inflight[e] = (slot, self._submit_into(pool, e, slot, "guess_read"))
            self.prefetch_issued += 1
        if _timeline.ON:
            _timeline.record("prefetch", self.layer, len(self.inflight), start)

    def _cancel_wrong(self, needed) -> None:
        """Drop in-flight guesses the call does not route to, once its routes are known.

        Queued reads are cancelled, so the call's real misses do not wait
        behind them on the IO pool; a guess whose reads all finished is kept.
        """
        for e, (slot, group) in list(self.inflight.items()):
            if e in needed:
                continue
            futures = [f for _, _, _, f in group]
            cancelled = [f.cancel() for f in futures]
            if not any(cancelled):
                continue
            del self.inflight[e]
            self.prefetch_cancelled += 1
            if all(f.done() for f in futures):
                self.slot_expert[slot] = -1
                self.free.append(slot)
            else:
                self.discarded[slot] = futures
        for slot, futures in list(self.discarded.items()):
            if all(f.done() for f in futures):
                del self.discarded[slot]
                self.slot_expert[slot] = -1
                self.free.append(slot)

    def _settle(self, need=frozenset(), wait_all: bool = False) -> None:
        """Publish in-flight prefetches that finished, waiting for those in ``need``."""
        if wait_all and self.discarded:
            wait([f for futures in self.discarded.values() for f in futures])
            for slot in self.discarded:
                self.slot_expert[slot] = -1
                self.free.append(slot)
            self.discarded.clear()
        for e, (slot, group) in list(self.inflight.items()):
            futures = [f for _, _, _, f in group]
            if not (wait_all or e in need) and not all(f.done() for f in futures):
                continue
            del self.inflight[e]
            try:
                for f in futures:
                    f.result()
            except BaseException:
                self.slot_expert[slot] = -1
                self.free.append(slot)
                raise
            self._publish(e, slot)
            self.prefetched_unused.add(e)

    def ensure(self, idx: mx.array) -> None:
        """Make every expert in ``idx`` resident; misses never evict the call's experts.

        Reads run on the IO pool; slot writes and eviction stay on this thread.
        """
        if self.warm:  # nothing can miss; skip it
            return
        self._ensure_ids(self._routes(idx))

    def _bind_staging(self) -> None:
        staging = self.disk._store._staging
        self._staging = staging.for_owner() if staging is not None else None

    def _read_ahead(self, ids, limit: int) -> dict:
        """Start the first ``limit`` misses' reads without touching cache state.

        Pass the result to :meth:`_ensure_ids` as ``pending``."""
        self._bind_staging()
        pool = _io_pool()
        out: dict[int, list] = {}
        if pool is None:
            return out
        for e in dict.fromkeys(int(e) for e in ids):
            if len(out) >= limit:
                break
            if e not in self.slot_of:
                out[e] = self._submit(pool, e)
        return out

    def _ensure_ids(self, ids, on_slow_read=None, pending=None) -> bool:
        """:meth:`ensure` for routes already read back from the device.

        With ``on_slow_read`` (the decode overlap path), the call checks once,
        at its first miss and before any slot write, whether that expert's
        reads finish within ``_OVERLAP_GRACE_S`` of being issued. If they do
        not, ``on_slow_read()`` runs and may dispatch GPU work; what it returns
        is evaluated right before the first slot write, and the rest of the
        call's reads are waited on with the GPU kept busy (see
        :meth:`OffloadSwitchGLU._forward_overlap`). Returns whether that
        happened. ``pending`` holds reads from :meth:`_read_ahead`.

        The decode overlap path reads each miss straight into a slot reserved
        when its read is issued, so there is no slot write to wait for and no
        barrier. That is safe only because the call starts with the routing
        readback, and the routes depend on the tokens the previous step
        sampled (or on the cache the previous prefill chunk evaluated): every
        earlier gather over this layer's slots has run by then. The only
        graph dispatched during the call, the resident routes' gather, never
        reads a slot being evicted. The expert-major prefill path builds
        several lazy gathers over the same slots before any is evaluated, so
        it keeps the copy-on-write slot writes.
        """
        start = _timeline.now() if _timeline.ON else 0
        self._bind_staging()
        pending = dict(pending or {})
        needed = list(dict.fromkeys(int(e) for e in ids))
        direct = on_slow_read is not None and _io_pool() is not None and not pending
        # Guesses the call routes to whose reads are still running. On the
        # direct path they are waited on with the call's own misses, after
        # those misses' reads are issued and the resident routes' GPU work is
        # dispatched; elsewhere they are waited on here.
        landing: dict[int, tuple[int, list]] = {}
        if self.inflight or self.discarded:
            waited = _timeline.now() if _timeline.ON else 0
            self._cancel_wrong(frozenset(needed))
            if direct:
                self._settle()
                landing = {
                    e: self.inflight.pop(e) for e in needed if e in self.inflight
                }
                self.prefetch_used += len(landing)
            else:
                self._settle(need=frozenset(needed))
            if _timeline.ON:
                _timeline.record("guess_wait", self.layer, len(landing), waited)
        if self.prefetched_unused:
            used = self.prefetched_unused.intersection(needed)
            self.prefetch_used += len(used)
            self.prefetched_unused -= used
        if len(needed) > self.capacity:
            _drain(pending)
            raise ValueError("Expert cache capacity is smaller than the call's routes")
        np.add.at(self.score, np.asarray(ids, dtype=np.int64), 1.0)
        self._calls += 1
        if self._calls % _SCORE_DECAY_EVERY == 0:
            self.score *= _SCORE_DECAY
        misses = [e for e in needed if e not in self.slot_of and e not in landing]
        self.hits += len(needed) - len(misses)
        # Fresh misses first, so their reads are issued before any wait.
        misses += landing
        if not misses:
            _drain(pending)
            if _timeline.ON:
                _timeline.record("ensure", self.layer, 0, start)
            return False
        protected = frozenset(needed)
        pool = _io_pool()
        window = _io_batch()
        sent = 0
        keepalive = barrier = None
        slow = False
        loading: dict[int, int] = {}  # expert -> slot its reads land in
        for e, (slot, group) in landing.items():
            loading[e] = slot
            pending[e] = group

        def prefetch(upto: int) -> None:
            nonlocal sent
            if pool is None:
                return
            while sent < min(upto, len(misses)):
                e = misses[sent]
                sent += 1
                if e in pending:
                    continue
                if direct:
                    slot = loading[e] = self._reserve(protected)
                    self.slot_expert[slot] = e
                    pending[e] = self._submit_into(pool, e, slot)
                else:
                    pending[e] = self._submit(pool, e)

        try:
            prefetch(window)
            deadline = time.perf_counter() + _OVERLAP_GRACE_S
            for done, e in enumerate(misses):
                if e not in landing:
                    self.misses += 1
                # Count the current payload in the window until its writes finish.
                prefetch(done + window)
                group = pending.get(e)
                if on_slow_read is not None:  # the first miss: nothing written yet
                    futures = [f for _, _, _, f in group or ()]
                    timeout = max(0.0, deadline - time.perf_counter())
                    if futures and wait(futures, timeout=timeout).not_done:
                        slow = True
                        barrier = on_slow_read()
                        keepalive = _gpu_keepalive()
                    on_slow_read = None
                if group is None:
                    self._install(e, protected=protected)
                    continue
                if keepalive is not None:
                    waited = _timeline.now() if _timeline.ON else 0
                    keepalive.wait([f for _, _, _, f in group])
                    if _timeline.ON:
                        _timeline.record("keepalive", self.layer, len(group), waited)
                if direct:
                    for _, _, _, f in group:
                        f.result()
                    self._publish(e, loading.pop(e))
                    del pending[e], group
                    continue
                if barrier is not None:
                    mx.eval(barrier)  # right before the first slot write
                    barrier = None
                self._install(
                    e,
                    [(name, field, plan, f.result()) for name, field, plan, f in group],
                    protected,
                )
                del pending[e], group
        finally:
            _drain(pending)
            # A slot whose reads did not all land holds a mix of two experts.
            for slot in loading.values():
                self.slot_expert[slot] = -1
                self.free.append(slot)
        # No mx.eval here: installs are already-materialized host arrays, and
        # evaluating every resident tensor on every miss measured 22% slower
        # at identical peak memory. Prefill's transient is bounded by the
        # per-chunk eval in __call__, which is a different mechanism.
        if _timeline.ON:
            _timeline.record("ensure", self.layer, len(misses), start)
        return slow

    def qmm(
        self, name: str, x: mx.array, slots: mx.array, sorted_indices: bool = False
    ) -> mx.array:
        # sorted_indices selects a different kernel; the wrapper mirrors the
        # stock SwitchGLU's sort decision so the kernel choice — and with it
        # the numerics — matches the path the resident model would take.
        rw, rs, rb = self.resident[name]
        group_size, bits, mode = self.qparams[name]
        return mx.gather_qmm(
            x,
            rw,
            rs,
            rb,
            rhs_indices=slots,
            transpose=True,
            group_size=group_size,
            bits=bits,
            mode=mode,
            sorted_indices=sorted_indices,
        )


# The stock SwitchGLU sorts routes from this many on (prefill); decode is below.
_SORT_MIN_ROUTES = 64


def _pad_floor(capacity: int) -> int:
    # GatherQMM uses sorted QMM only when B >= 16 and B / E >= 4
    # (E = resident slots); below that, padding would change kernels.
    return max(16, 4 * capacity)


def _expert_route_chunks(
    run_starts: np.ndarray, n_routes: int, capacity: int
) -> list[tuple[int, int]]:
    """Chunks of at most ``capacity`` experts, power-of-two sized if that pads less."""
    cuts = run_starts[::capacity].tolist() + [n_routes]
    whole = list(zip(cuts[:-1], cuts[1:]))
    floor = _pad_floor(capacity)
    if any(end - start < floor for start, end in whole):
        return whole
    packed = []
    start = 0
    while start < n_routes:
        first = int(np.searchsorted(run_starts, start, side="right")) - 1
        last = first + capacity
        limit = int(run_starts[last]) if last < len(run_starts) else n_routes
        size = 1 << ((limit - start).bit_length() - 1)
        tail = n_routes - start - size
        if 0 < tail < floor:
            size = size // 2 if size // 2 >= floor else limit - start
        if size < floor:
            return whole
        packed.append((start, start + size))
        start += size

    def padded_rows(chunks):
        return sum(1 << (end - start - 1).bit_length() for start, end in chunks)

    return packed if padded_rows(packed) < padded_rows(whole) else whole


class OffloadSwitchGLU(nn.Module):
    """SwitchGLU whose experts live in an :class:`ExpertCache`."""

    def __init__(
        self, glu: SwitchGLU, capacity: int, disk: _GLUStoreView, floor: int = 1
    ):
        super().__init__()
        self.cache = ExpertCache(glu, capacity, disk, floor)
        self.activation = glu.activation
        # Fetch/compute overlap in decode: the GPU stays busy while slow
        # reads of missing experts are pending.
        self._overlap = True
        # Timeline only: ``(gate, top_k)`` of the next wrapped layers, whose
        # routers are applied to this layer's input to record what a
        # look-ahead predictor would have fetched.
        self.lookahead: tuple = ()
        # Route capture only: this layer's own router, for its logits.
        self.router = None
        # Decode prefetch: scores the next wrapped layer's experts from this
        # layer's input, and that layer's cache (see moe_route_predictor).
        self.predict_next = None
        self.next_cache: ExpertCache | None = None

    def _glu(self, x: mx.array, slots: mx.array) -> mx.array:
        c = self.cache
        up = c.qmm("up_proj", x, slots)
        gate = c.qmm("gate_proj", x, slots)
        return c.qmm("down_proj", self.activation(up, gate), slots)

    def _glu_routes(self, flat_x: mx.array, flat: list, pos: list, k: int) -> mx.array:
        """The experts' output for the flat route positions ``pos`` only.

        Each route gets its token's row and its expert's slot, the layout of
        the expert-major prefill chunks: the same unsorted kernel as the full
        decode gather, so every row is bit-identical to it.
        """
        rows = mx.take(flat_x, mx.array([p // k for p in pos], dtype=mx.int32), axis=0)
        slots = mx.array([self.cache.slot_of[flat[p]] for p in pos], dtype=mx.int32)
        return self._glu(mx.expand_dims(rows, (-2, -3)), slots.reshape(-1, 1))

    def _forward_overlap(self, x: mx.array, indices: mx.array) -> mx.array:
        """Decode step that keeps the GPU busy while slow reads are pending.

        The serial step reads the route set back, reads the misses, then
        computes, and the GPU idles through the read. When the first missing
        expert arrives within ``_OVERLAP_GRACE_S`` of its reads being issued
        (page cache, fast storage) that is the right order, and this step
        takes it unchanged. When it does not, the GPU would idle for
        milliseconds, and Apple GPUs lower their clock after a couple of
        milliseconds idle, so the next layer's work runs slower too. Then the
        resident routes' ``gather_qmm`` is dispatched while the reads
        continue, a trivial kernel keeps the GPU clocked for the rest of the
        wait (:class:`_GpuKeepalive`), the missing routes are gathered once
        they are installed, and the layer's output is dispatched as soon as
        it is built. Every route is computed once, by the same kernel as the
        serial gather (``gather_qmm`` is per-row), so the output is
        bit-identical. The resident gather is evaluated right before the
        first slot write: while it still references the resident arrays a
        write cannot happen in place and copies the whole array (2.5 ms
        instead of 0.5 ms per expert at 2.8 MB experts).
        """
        c = self.cache
        predicted = ()
        if _timeline.ON and self.lookahead:
            # Submitted before the routing readback so it rides the same sync.
            predicted = tuple(
                mx.argpartition(gate(x), kth=-top_k, axis=-1)[..., -top_k:]
                for gate, top_k in self.lookahead
            )
            mx.async_eval(*predicted)
        guess = None
        if self.predict_next is not None and not self.next_cache.warm:
            started = _timeline.now() if _timeline.ON else 0
            scores = self.predict_next(x)
            guess = mx.argsort(-scores, axis=-1)[..., : _predictor.K]
            mx.async_eval(guess)
            if _timeline.ON:
                _timeline.record("predict", c.layer, 0, started)
        flat = c._routes(indices)  # the sync
        ranked = None
        if guess is not None:
            # Read back here, where the guesses are already computed: after
            # this layer's output is dispatched the readback would wait for
            # that output on the GPU, holding the next layer's dispatch.
            started = _timeline.now() if _timeline.ON else 0
            ranked = guess.reshape(-1, _predictor.K).tolist()
            if _timeline.ON:
                _timeline.record("guess_list", c.layer, 0, started)
        hit = [e in c.slot_of for e in flat]  # residency before any install
        if _timeline.ON:
            _timeline.sample_memory("routed", c.layer)
        hit_pos = [p for p, h in enumerate(hit) if h]
        flat_x = x.reshape(-1, x.shape[-1])
        k = indices.shape[-1]
        y_hit = None

        def on_slow_read():
            nonlocal y_hit
            if hit_pos:
                y_hit = self._glu_routes(flat_x, flat, hit_pos, k)
                mx.async_eval(y_hit)
            return y_hit

        slow = c._ensure_ids(flat, on_slow_read)
        if _timeline.ON:
            _timeline.sample_memory("ensured", c.layer)
            _timeline.note(
                "route",
                c.layer,
                k=k,
                routes=flat,
                misses=[e for e, h in zip(flat, hit) if not h],
                evicted=c.evicted,
                free=len(c.free),
                slow=slow,
                predicted=[p.reshape(-1).tolist() for p in predicted],
            )
            c.evicted = []
        if y_hit is None:  # fast reads, or no resident route: one gather
            out = self._glu(mx.expand_dims(x, (-2, -3)), mx.take(c.map, indices))
            out = out.squeeze(-2)
        else:
            miss_pos = [p for p, h in enumerate(hit) if not h]
            y = mx.concatenate([y_hit, self._glu_routes(flat_x, flat, miss_pos, k)])
            back = [0] * len(flat)  # route p's row in y
            for row, p in enumerate(hit_pos + miss_pos):
                back[p] = row
            out = mx.take(y, mx.array(back, dtype=mx.int32), axis=0)
            out = out.reshape(indices.shape + (y.shape[-1],))
        if slow or guess is not None:
            started = _timeline.now() if _timeline.ON else 0
            mx.async_eval(out)
            if _timeline.ON:
                _timeline.record("dispatch", c.layer, 0, started)
        if ranked is not None:
            # After this layer's own reads, so guesses never queue ahead of
            # its misses, and after its output is dispatched, so submitting
            # them overlaps the GPU instead of delaying it. The next layer
            # cancels the queued guesses it does not route to.
            self.next_cache.prefetch(ranked, _predictor.Q)
        return out

    def _forward(self, x: mx.array, indices: mx.array) -> mx.array:
        c = self.cache
        if (
            self._overlap
            and not c.warm
            and indices.size < _SORT_MIN_ROUTES
            and _io_pool() is not None
        ):
            return self._forward_overlap(x, indices)
        c.ensure(indices)
        slots = mx.take(c.map, indices)
        x = mx.expand_dims(x, (-2, -3))
        # Mirror the stock SwitchGLU's sort rule exactly (threshold and all):
        # decode calls are far below it, and forcing the sort there measured
        # slower than it saved.
        do_sort = indices.size >= _SORT_MIN_ROUTES
        inv = None
        if do_sort:
            x, slots, inv = _gather_sort(x, slots)
        up = c.qmm("up_proj", x, slots, do_sort)
        gate = c.qmm("gate_proj", x, slots, do_sort)
        out = c.qmm("down_proj", self.activation(up, gate), slots, do_sort)
        if do_sort:
            out = _scatter_unsort(out, inv, indices.shape)
        return out.squeeze(-2)

    def _forward_expert_major(
        self, flat_x: mx.array, ids: list[int], k: int, do_sort: bool
    ) -> mx.array:
        """Over-capacity prefill: chunk the routes on expert boundaries.

        ``ids[t * k + j]`` is the expert of token ``t``'s ``j``-th route. The
        routes are sorted by expert, resident experts first, and cut into
        chunks of up to ``capacity`` distinct experts (see
        :func:`_expert_route_chunks`), the same shape as the DeepSeek V4.1
        adapter's sorted prefill: each expert is installed at most once per call
        (the token-chunked path re-fetched an expert in every chunk that
        touched it, evicting on the way). Routes within a chunk are
        independent — the cross-expert weighted sum happens in the caller —
        so the chunk runs with one expert index per route, under the kernel
        the resident model would choose for the whole call (sorted at or
        above the stock threshold, else unsorted), and the outputs are put
        back in route order once at the end. Each chunk is evaluated before
        the next is built, which bounds the prefill transient. The next
        chunk's first reads start before that eval; their slot writes wait.
        """
        c = self.cache
        d_model = flat_x.shape[-1]
        ids_np = np.asarray(ids, dtype=np.int64)
        resident = np.zeros(c.n_experts, dtype=np.bool_)
        resident[c.slot_expert[c.slot_expert >= 0]] = True
        # Resident experts first: a miss evicts only experts already used.
        rank = ids_np + (~resident[ids_np]) * c.n_experts
        order = np.argsort(rank, kind="stable")  # routes grouped by expert
        sorted_ids = ids_np[order]
        # every position where a new expert's run begins, chunked by capacity
        run_starts = np.flatnonzero(np.diff(sorted_ids)) + 1
        run_starts = np.concatenate(([0], run_starts))
        chunks = _expert_route_chunks(run_starts, len(ids), c.capacity)
        outs = []
        ahead: dict = {}
        try:
            for n, (start, end) in enumerate(chunks):
                chunk_ids = sorted_ids[start:end]
                c._ensure_ids(np.unique(chunk_ids).tolist(), pending=ahead)
                ahead = {}
                n_routes = end - start
                padded_routes = n_routes
                if n_routes >= _pad_floor(c.capacity):
                    # Power-of-two sizes repeat across layers, so the Metal pool
                    # reuses those buffers instead of keeping one per size.
                    padded_routes = 1 << (n_routes - 1).bit_length()
                token_ids = order[start:end] // k
                if padded_routes != n_routes:
                    chunk_ids = np.pad(
                        chunk_ids, (0, padded_routes - n_routes), mode="edge"
                    )
                    token_ids = np.pad(
                        token_ids, (0, padded_routes - n_routes), mode="edge"
                    )
                slots = mx.take(c.map, mx.array(chunk_ids, dtype=mx.int32))
                slots = slots.reshape(-1, 1)
                t_idx = mx.array(token_ids, dtype=mx.int32)
                xe = mx.expand_dims(mx.take(flat_x, t_idx, axis=0), (-2, -3))
                inv = None
                if do_sort:
                    xe, slots, inv = _gather_sort(xe, slots)
                up = c.qmm("up_proj", xe, slots, do_sort)
                gate = c.qmm("gate_proj", xe, slots, do_sort)
                o = c.qmm("down_proj", self.activation(up, gate), slots, do_sort)
                if do_sort:
                    o = _scatter_unsort(o, inv, (padded_routes, 1))
                o = o.squeeze(-2)[:n_routes, 0, :]
                if n + 1 < len(chunks):
                    s1, e1 = chunks[n + 1]
                    ahead = c._read_ahead(
                        np.unique(sorted_ids[s1:e1]).tolist(), _io_batch()
                    )
                evaluated = _timeline.now() if _timeline.ON else 0
                mx.eval(o)
                if _timeline.ON:
                    _timeline.record("eval", c.layer, n_routes, evaluated)
                outs.append(o)
        finally:
            _drain(ahead)
        out = mx.concatenate(outs, axis=0)
        inverse = mx.array(np.argsort(order, kind="stable"), dtype=mx.int32)
        return mx.take(out, inverse, axis=0).reshape(-1, k, d_model)

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        if _capture.ON:
            c = self.cache
            _capture.record(c.layer, x, self.router(x), indices, list(c.slot_of))
        if not _timeline.ON:
            return self._dispatch(x, indices)
        start = _timeline.now()
        out = self._dispatch(x, indices)
        _timeline.record("layer", self.cache.layer, indices.size, start)
        _timeline.sample_memory("layer_end", self.cache.layer)
        return out

    def _dispatch(self, x: mx.array, indices: mx.array) -> mx.array:
        # A single _forward must have every expert it routes to resident AT
        # ONCE: a long prefill can route to more distinct experts than the
        # cache holds, in which case earlier installs would be evicted before
        # the gather runs and their slots would read garbage. Decode (working
        # set = batch x top_k) takes the no-sync fast path; larger calls pay
        # one readback to decide, and go expert-major only when the distinct
        # working set genuinely exceeds capacity.
        c = self.cache
        c.last_routes = indices
        flat_i = indices.reshape(-1, indices.shape[-1])
        n_tok, k = flat_i.shape
        if k > c.capacity:
            raise ValueError("Expert cache capacity is smaller than routing top-k")
        if n_tok * k <= c.capacity or n_tok == 1:
            return self._forward(x, indices)
        ids = c._routes(flat_i)
        if len(set(ids)) <= c.capacity:
            return self._forward(x, indices)
        flat_x = x.reshape(-1, x.shape[-1])
        # Mirror the stock SwitchGLU's sort rule for the call as a whole, so
        # every chunk runs the kernel the resident model would have used.
        out = self._forward_expert_major(flat_x, ids, k, indices.size >= 64)
        return out.reshape(indices.shape + (x.shape[-1],))


def _resolve_model_dir(model_path: str | Path) -> Path | None:
    """Resolve a model name to its local checkpoint directory.

    Local directories pass through; hub repo ids resolve against the local
    HF cache only (the model was just loaded from it, so it is present) —
    this never triggers a download.
    """
    p = Path(model_path)
    if p.is_dir():
        return p
    try:
        from huggingface_hub import snapshot_download

        # Restrict to the shards (all the store reads) so an mlx-lm-style
        # partial cache — model files only, no README etc. — resolves. A
        # patternless local_files_only lookup would demand the repo's full
        # file list and fail on exactly such caches.
        return Path(
            snapshot_download(
                str(model_path),
                allow_patterns=["*.safetensors"],
                local_files_only=True,
            )
        )
    except Exception:
        logger.warning(
            "moe expert offload: cannot resolve %r to a local " "checkpoint directory",
            str(model_path),
        )
        return None


def _is_mtp_path(path: str) -> bool:
    """Module path or checkpoint tensor name under an embedded MTP draft head.

    Matches ``mtp.*`` and ``*.mtp.*`` by path segment, so the wrappers and
    admission agree on which experts stay resident.
    """
    return "mtp" in path.split(".")


def _is_stock_switch_glu(obj) -> bool:
    # mlx-lm and mlx-vlm each define their own SwitchGLU class; match by
    # name + shape of the contract, not identity, so the VLM-served path
    # (the default for Gemma 4 checkpoints) is covered. OffloadSwitchGLU
    # has a different name, so re-wrapping is naturally excluded.
    # The GLM DSA package's SwitchGLU (fused gate/up, native weighted sum)
    # has its own adapter; see omlx.patches.glm_moe_dsa.moe_offload. The
    # DeepSeek V4 package's SwitchGLU (native block/pair kernels), shared by
    # glm5_next, has its own too; see omlx.patches.deepseek_v4.moe_offload.
    return (
        type(obj).__name__ == "SwitchGLU"
        and hasattr(obj, "activation")
        and type(obj).__module__ != "omlx.patches.glm_moe_dsa.switch_layers"
        and type(obj).__module__ != "omlx.patches.deepseek_v4.switch_layers"
    )


def _is_quantized_switch_linear(lin) -> bool:
    return type(lin).__name__ == "QuantizedSwitchLinear" and all(
        hasattr(lin, a) for a in ("group_size", "bits", "mode")
    )


def _iter_switch_glus(model):
    """Yield ``(parent, key, module, tree_path)`` for every stock SwitchGLU.

    mlx ``nn.Module`` subclasses ``dict`` — children are dict items, not
    attributes — so this walks ``.items()`` and list entries, building the
    same dotted paths ``tree_flatten`` produces (which is what checkpoint
    tensor names are matched against at load time).
    """
    seen = set()

    def walk(parent, key, obj, path):
        if id(obj) in seen:
            return
        seen.add(id(obj))
        if _is_stock_switch_glu(obj):
            yield (parent, key, obj, path)
            return
        if isinstance(obj, dict):  # includes nn.Module
            for k, v in obj.items():
                yield from walk(obj, k, v, f"{path}.{k}" if path else k)
        elif isinstance(obj, (list, tuple)):
            for i, v in enumerate(obj):
                yield from walk(obj, i, v, f"{path}.{i}")

    yield from walk(None, None, model, "")


def _qwen35_checkpoint_prefix(store, path):
    # Qwen's loader adds language_model. to text-only checkpoint keys.
    if path.startswith("language_model.model.layers.") and not store.has(
        path + ".gate_proj.weight"
    ):
        flat = path.removeprefix("language_model.")
        if store.has(flat + ".gate_proj.weight"):
            return flat
    return path


def _resolve_store_view(
    glu: SwitchGLU, store: CheckpointExpertStore, path: str
) -> tuple[_GLUStoreView | None, str | None]:
    """Validate coverage and return a view in whichever naming scheme the
    checkpoint uses, or ``(None, reason)``.

    Stacked scheme: tensors live under the GLU's own tree path with shape
    ``[E, ...]``. Per-expert scheme: one tensor per expert under the GLU's
    parent (``<parent>.experts.<e>.<proj>.<field>`` — the layout mlx-lm's
    ``sanitize()`` stacks at load, e.g. OLMoE / Qwen2-MoE conversions);
    every expert's tensor is verified. Anything else — including layouts
    that also rename the projections, like Mixtral's ``w1/w2/w3`` — is
    reported for a graceful skip. Unknown storage dtypes are rejected here
    so the failure mode stays "runs resident" instead of a fetch-time
    KeyError mid-generation.
    """
    if type(glu).__module__.startswith("omlx.patches.deepseek_v4"):
        return (
            None,
            "custom weighted expert kernels require a dedicated offload adapter",
        )
    n = None
    fields_of: dict[str, list[str]] = {}
    for proj in _PROJS:
        lin = getattr(glu, proj, None)
        if lin is None or not _is_quantized_switch_linear(lin):
            return None, f"{proj} is not a QuantizedSwitchLinear"
        if "bias" in lin:
            return None, f"{proj} has per-expert bias (unsupported)"
        if lin.get("global_scale") is not None:
            # The slot matmul does not pass the NVFP4 tensor scale.
            return None, f"{proj} has an NVFP4 global_scale (unsupported)"
        n = lin["weight"].shape[0] if n is None else n
        fields_of[proj] = ["weight", "scales"] + (
            ["biases"] if lin.get("biases") is not None else []
        )

    stacked = _GLUStoreView(store, path)
    parent = path.rsplit(".", 1)[0] if "." in path else ""
    view = (
        stacked
        if stacked.has("gate_proj", "weight")
        else _GLUStoreView(store, parent, per_expert=True)
    )

    for proj in _PROJS:
        lin = getattr(glu, proj)
        for field in fields_of[proj]:
            module_shape = tuple(lin[field].shape)
            if view is stacked:
                checks = [(view._name(proj, field, 0), module_shape)]
            else:
                checks = [
                    (view._name(proj, field, e), module_shape[1:]) for e in range(n)
                ]
            for name, want_shape in checks:
                if not store.has(name):
                    return None, f"checkpoint has no tensor {name!r}"
                shape, dtype = store.spec(name)
                if shape != want_shape:
                    return None, f"{name!r} shape {shape} != expected {want_shape}"
                if dtype not in _DTYPES:
                    return None, f"{name!r} has unsupported dtype {dtype!r}"
    return view, None


_LOOKAHEAD_LAYERS = 2


def _link_lookahead_routers(routers: list) -> None:
    """Give each wrapper the routers of the next wrapped layers (timeline only)."""
    for i, (wrapper, _, _) in enumerate(routers):
        ahead = routers[i + 1 : i + 1 + _LOOKAHEAD_LAYERS]
        if all(gate is not None and top_k for _, gate, top_k in ahead):
            wrapper.lookahead = tuple((gate, top_k) for _, gate, top_k in ahead)


def apply_moe_expert_offload(
    model,
    model_path: str | Path,
    resident_fraction: float = 0.25,
    *,
    mtp_resident: bool = False,
    mirrors: Sequence[str | Path] = (),
) -> int:
    """Replace covered SwitchGLU instances with offloaded ones.

    Returns the number of layers wrapped (0 when the model has no stock
    SwitchGLU or the checkpoint does not cover them). Must run before lazy
    weights are materialized for the memory saving to exist.

    ``mtp_resident`` keeps the embedded MTP draft head's experts resident
    (glm5_next Lightning MTP + offload; see
    ``omlx.patches.deepseek_v4.moe_offload``; qwen4_exp's native head under
    ``mtp.*`` is skipped by the generic traversal below). Other families
    reject the combination at validation.

    ``mirrors`` are byte-identical copies of the checkpoint on other disks;
    expert reads are spread over them (see ``omlx.patches.moe_offload_mirror``).
    A mirror that does not match the checkpoint raises ``ValueError``.
    """
    model_dir = _resolve_model_dir(model_path)
    if model_dir is None:
        return 0
    minimum = _minimum_experts(model_dir)
    config_path = Path(model_dir) / "config.json"
    kind = (
        json.loads(config_path.read_text()).get("model_type")
        if config_path.exists()
        else None
    )
    store = CheckpointExpertStore(model_dir, mirrors)
    if not store:
        logger.warning("moe expert offload: no safetensors under %s", model_dir)
        return 0

    # GLM DSA blocks have their own adapter (fused gate/up, native weighted
    # sum); it shares this store format and the same wrap-before-materialize
    # contract, so the engine sees one count. DeepSeek V4 / glm5_next blocks
    # (native block kernels, split projections) follow the same pattern; see
    # omlx.patches.deepseek_v4.moe_offload.
    from .glm_moe_dsa.moe_offload import apply_glm_moe_expert_offload

    wrapped = apply_glm_moe_expert_offload(
        model, model_dir, resident_fraction, mirrors=mirrors
    )
    from .deepseek_v4.moe_offload import apply_deepseek_v4_moe_expert_offload

    wrapped += apply_deepseek_v4_moe_expert_offload(
        model, model_dir, resident_fraction, mtp_resident=mtp_resident, mirrors=mirrors
    )
    if kind == "inkling2_loop":
        from .inkling2.moe_offload import apply_inkling2_moe_expert_offload

        wrapped += apply_inkling2_moe_expert_offload(
            model, model_dir, resident_fraction, mirrors=mirrors
        )
    total_bytes = resident_bytes = layers = 0
    routers = []  # (wrapper, its block's router, top_k), in layer order
    wrapped_paths = []
    staging_sizes = {}
    staging_requested = (
        is_qwen4_exp_model_type(kind)
        and not mtp_resident
        and resident_fraction < 1
        and STAGING_AVAILABLE
    )
    for parent, key, glu, path in list(_iter_switch_glus(model)):
        if mtp_resident and _is_mtp_path(path):
            # Lightning MTP drafts from this head every step; streaming its
            # experts would put SSD reads on the draft path. Admission counts
            # it as resident (estimate_offload_admission_bytes mtp_resident).
            logger.info("moe expert offload: keeping MTP head resident: %s", path)
            continue
        checkpoint_path = (
            _qwen35_checkpoint_prefix(store, path) if kind == "qwen3_5_moe" else path
        )
        view, reason = _resolve_store_view(glu, store, checkpoint_path)
        if view is None:
            logger.info("moe expert offload: skipping %s (%s)", path, reason)
            continue
        n_experts = glu.gate_proj["weight"].shape[0]
        capacity = min(n_experts, max(minimum, round(n_experts * resident_fraction)))
        layer_bytes = sum(
            int(np.prod(lin[f].shape)) * lin[f].dtype.size
            for p in _PROJS
            for lin in (getattr(glu, p),)
            for f in (
                ["weight", "scales"]
                + (["biases"] if lin.get("biases") is not None else [])
            )
        )
        total_bytes += layer_bytes
        resident_bytes += layer_bytes * capacity // n_experts
        new = OffloadSwitchGLU(glu, capacity, view, minimum)
        new.cache.layer = layers
        layers += 1
        # Keep children the model reads beside the projections (mlx-lm's Muse
        # Spark holds its post-expert norm on the experts module).
        for name, child in glu.children().items():
            if name not in (*_PROJS, "activation"):
                setattr(new, name, child)
        if staging_requested:
            for size, count in Counter(
                p.nbytes for _, _, p in new.cache._plans(0)
            ).items():
                staging_sizes[size] = max(staging_sizes.get(size, 0), count)
        block = (getattr(parent, "gate", None), getattr(parent, "top_k", None))
        new.router = block[0]
        routers.append((new, *block))
        wrapped_paths.append(path)
        if isinstance(parent, nn.Module):
            setattr(parent, key, new)  # registers via Module.__setattr__
        else:
            parent[key] = new  # plain list / plain dict
        wrapped += 1
        # Dropped source buffers land in the MLX pool, which the server pins
        # to total RAM, so drain per layer to bound the load transient
        # (same reasoning as the gate/up fusion patch, #2304).
        _sync_and_clear_cache()

    if _timeline.ON:
        _link_lookahead_routers(routers)
    if _predictor.ON:
        for (wrapper, _, _), (following, _, _), score in zip(
            routers,
            routers[1:],
            _predictor.scorers([gate for _, gate, _ in routers]),
            strict=False,
        ):
            wrapper.predict_next = score
            wrapper.next_cache = following.cache
    if _capture.ON:
        _capture.write_layers(wrapped_paths)

    if staging_sizes:
        sizes = [
            size
            for size, count in sorted(staging_sizes.items())
            for _ in range(count * EXPERTS)
        ]
        # MLX allocations round up to pages, so bound actual reserved memory.
        if sum((size + 16383) // 16384 * 16384 for size in sizes) <= MAX_BYTES:
            store._staging = Staging(sizes, store.read, store.to_mx)
        else:
            logger.warning("moe offload staging layout exceeds 128 MiB; using bytes")

    if total_bytes:
        logger.info(
            "moe expert offload: wrapped %d layers at %.1f%% residency "
            "(expert tables: %.2f GB total, %.2f GB resident)",
            wrapped,
            100 * resident_fraction,
            total_bytes / 1e9,
            resident_bytes / 1e9,
        )
    return wrapped


def estimate_offload_admission_bytes(
    model_path: str | Path,
    full_size: int,
    resident_fraction: float = 0.25,
    *,
    mtp_resident: bool = False,
) -> int:
    """Admission-time size estimate with offload active.

    Derived from the same structural rules ``apply_moe_expert_offload``
    enforces, so the estimate cannot promise savings the wrapper will not
    deliver: a container counts only when all three ``{gate,up,down}_proj``
    projections are present *with quantization scales* (unquantized
    checkpoints wrap nothing) in a supported layout — stacked 3-D tensors
    or per-expert ``.experts.<n>.<proj>.<field>`` names. Renamed layouts
    (Mixtral-style ``w1/w2/w3``) match neither and discount nothing. Each
    layer's savings honor the runtime's routing-aware capacity floor:
    ``capacity = min(E, max(8, top_k, round(E * fraction)))``, so tiny fractions
    do not under-report the resident share. Falls back to ``full_size`` on
    any failure — admission must never get more permissive by accident.
    """
    try:
        model_dir = _resolve_model_dir(model_path)
        if model_dir is None:
            return full_size
        minimum = _minimum_experts(model_dir)
        config_path = Path(model_dir) / "config.json"
        projs, nvfp4_ok = _PROJS, False
        if config_path.exists():
            kind = json.loads(config_path.read_text()).get("model_type", "")
            if kind == "deepseek_v41":
                # V4.1 admission is owned by its own adapter's estimator.
                return full_size
            if kind == "inkling2_loop":
                projs, nvfp4_ok = ("w13", "w2"), True
            if kind in ("qwen3_5_moe", "inkling2_loop"):
                from .moe_offload_compat import moe_offload_compatibility

                if not moe_offload_compatibility(model_dir)[0]:
                    return full_size
        # stacked: container -> {"bytes", "fields": {(proj, field)}, "e": set}
        # per-expert: container -> {"bytes", "per_e": {idx: {(proj, field)}}}
        # Field completeness is tracked PER EXPERT, not container-wide: the
        # wrapper verifies every expert's tensors, so one complete expert
        # must not vouch for 31 incomplete ones (reported: 1 complete + 31
        # gate-only experts estimated 972,736 from 1,000,000 while zero
        # modules wrapped).
        stacked: dict[str, dict] = {}
        per_expert: dict[str, dict] = {}
        nvfp4: set[str] = set()

        for shard in sorted(Path(model_dir).glob("*.safetensors")):
            with open(shard, "rb") as f:
                header_len = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(header_len))
            for name, spec in header.items():
                if name == "__metadata__":
                    continue
                if mtp_resident and _is_mtp_path(name):
                    # The draft head stays resident (glm5_next / qwen4_exp
                    # Lightning MTP + offload): its slab must not be discounted
                    # here, or admission overcommits by exactly the bytes the
                    # adapter refuses to offload.
                    continue
                b0, b1 = spec["data_offsets"]
                m = _PER_EXPERT_PROJ_RE.match(name)
                if m:
                    b = per_expert.setdefault(
                        m.group("parent"), {"bytes": 0, "per_e": {}}
                    )
                    b["bytes"] += b1 - b0
                    b["per_e"].setdefault(int(m.group("idx")), set()).add(
                        (m.group("proj"), m.group("field"))
                    )
                    continue
                shape = spec.get("shape", ())
                if name.endswith(".global_scale"):
                    # NVFP4 experts stay resident (see _resolve_store_view).
                    nvfp4.add(name.rsplit(".", 2)[0])
                elif len(shape) == 3:
                    parts = name.rsplit(".", 2)
                    if len(parts) == 3 and parts[1] in projs and parts[2] in (
                        "weight", "scales", "biases"
                    ):
                        b = stacked.setdefault(
                            parts[0], {"bytes": 0, "fields": set(), "e": set()}
                        )
                        b["bytes"] += b1 - b0
                        b["fields"].add((parts[1], parts[2]))
                        b["e"].add(int(shape[0]))

        required = {(p, f) for p in projs for f in ("weight", "scales")}
        saved = 0.0
        for container, b in stacked.items():
            if not required <= b["fields"] or (container in nvfp4 and not nvfp4_ok):
                continue  # unquantized, partial or NVFP4: wraps nothing
            if len(b["e"]) != 1:  # projections disagree on E
                continue
            n = next(iter(b["e"]))
            if n <= 0:
                continue
            capacity = min(n, max(minimum, round(n * resident_fraction)))
            saved += b["bytes"] * (1.0 - capacity / n)
        for b in per_expert.values():
            per_e = b["per_e"]
            if not per_e or any(not required <= s for s in per_e.values()):
                continue  # any incomplete expert: the wrapper rejects the layer
            n = len(per_e)
            capacity = min(n, max(minimum, round(n * resident_fraction)))
            saved += b["bytes"] * (1.0 - capacity / n)
        if saved <= 0:
            return full_size
        return full_size - int(saved)
    except Exception:
        logger.debug("offload admission estimate failed", exc_info=True)
        return full_size


def materialize_offload_state(model) -> int:
    """Evaluate every offload cache's arrays on the loading thread's stream.

    ``ExpertCache`` keeps its slot map and resident slots on plain object
    attributes, so the engine's ``materialize_lazy_state`` walk never reaches
    them. Left lazy, they stay bound to the loader thread's stream and the
    first request from another thread dies with ``RuntimeError: There is no
    Stream(gpu, N) in current thread``. Reproduced live on a 24GB M5 Pro the
    moment the VLM path ran with offload enabled. Call this right after
    ``apply_moe_expert_offload``; returns the number of layers materialized.
    """
    caches = moe_offload_caches(model)
    arrays = []
    for cache in caches:
        arrays.append(cache.map)
        for triple in cache.resident.values():
            arrays.extend(a for a in triple if a is not None)
    if arrays:
        mx.eval(*arrays)
    return len(caches)


def moe_offload_caches(model) -> list:
    """Every offload cache under ``model``, in no particular order."""
    caches = []
    stack = [model]
    seen = set()
    while stack:
        obj = stack.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        cache = getattr(obj, "cache", None)
        if getattr(cache, "moe_offload_cache", False):
            caches.append(cache)
            continue
        if isinstance(obj, dict):
            stack.extend(obj.values())
        elif isinstance(obj, (list, tuple)):
            stack.extend(obj)
    return caches


# A sized release gives up the smallest of these shares of every cache's
# slots above its floor whose bytes cover the shortfall.
_RELEASE_STEPS = (0.25, 0.5, 0.75, 1.0)

# Slots per cache a fit moves at least: every resize copies each layer's
# slots, so the caches move in steps of about 1 GB (48 layers of 5.2 MB
# experts) rather than following every token's KV growth.
_FIT_STEP = 4


def release_moe_offload_slots(caches, need_bytes=None, reclaim=None) -> int:
    """Shrink the caches for a prefill; return the bytes given up.

    Without ``need_bytes`` every cache shrinks to its floor. With it, every
    cache shrinks to the smallest :data:`_RELEASE_STEPS` share that frees
    ``need_bytes`` more in all, or to its floor. ``reclaim`` runs after each
    cache that shrank, so its old slots go back before the next one allocates."""
    caches = [c for c in caches if hasattr(c, "release_slots")]
    if need_bytes is None:
        targets = [c.floor for c in caches]
    elif need_bytes <= 0:
        return 0
    else:
        for step in _RELEASE_STEPS:
            targets = [
                c.capacity - math.ceil(step * (c.capacity - c.floor))
                for c in caches
            ]
            covered = sum(
                max(0, c.capacity - t) * c.expert_bytes
                for c, t in zip(caches, targets)
            )
            if covered >= need_bytes:
                break
    released = 0
    for c, target in zip(caches, targets):
        freed = c.release_slots(target)
        if freed and reclaim is not None:
            reclaim()
        released += freed
    return released


def releasable_moe_offload_bytes(caches) -> int:
    """Bytes the caches can still give up above their floors."""
    return sum(
        (c.capacity - c.floor) * c.expert_bytes
        for c in caches
        if hasattr(c, "release_slots")
    )


def restore_moe_offload_slots(caches, reclaim=None, budget=None) -> None:
    """Grow every cache shrunk by :func:`release_moe_offload_slots` back toward full size.

    ``budget`` caps the bytes the caches grow by in all, shared as the same
    slot count per cache: after a long prefill its KV cache stays for the
    decode, and a capacity sized for short contexts may no longer fit beside
    it. ``reclaim`` runs after each cache that grew, as in the release."""
    short = [
        c
        for c in caches
        if hasattr(c, "restore_slots") and c.capacity < c.full_capacity
    ]
    if not short:
        return
    per_cache = None
    if budget is not None:
        per_cache = max(0, budget) // sum(c.expert_bytes for c in short)
    for c in short:
        target = None if per_cache is None else c.capacity + per_cache
        if c.restore_slots(target) and reclaim is not None:
            reclaim()


def fit_moe_offload_slots(caches, budget: int, reclaim=None) -> None:
    """Resize every cache by the same slot count toward ``budget`` bytes of room.

    For the decode steps of a model whose slots fill the memory left beside
    the KV cache: ``budget`` is the memory limit minus the usage after the
    last step, MLX's buffer pool included, so the pool holding that step's
    transients stays reserved. A negative budget shrinks every cache by at
    least :data:`_FIT_STEP` slots, keeping each layer's last routes; room for
    :data:`_FIT_STEP` slots or more grows them, keeping room for the largest
    layer's new slots, which coexist with its old ones during the copy. Each
    cache stays within its floor and its expert count. ``reclaim`` runs after
    each cache that changed, so its old slots go back before the next copy.
    """
    caches = [c for c in caches if hasattr(c, "last_routes")]
    if not caches:
        return
    per_slot = sum(c.expert_bytes for c in caches)
    if budget < 0:
        step = -max(_FIT_STEP, math.ceil(-budget / per_slot))
    else:
        widest = max(c.expert_bytes for c in caches)
        copy = max(c.capacity for c in caches) * widest
        step = (budget - copy) // (per_slot + widest)
        if step < _FIT_STEP:
            return
    for c in caches:
        target = min(c.n_experts, max(c.floor, c.capacity + step))
        if target == c.capacity:
            continue
        c._resize(target)
        if reclaim is not None:
            reclaim()


def moe_offload_stats(model=None, caches=None) -> dict:
    """Aggregate hit/miss/byte counters over all offloaded layers."""
    if caches is None:
        caches = moe_offload_caches(model)
    hits = sum(c.hits for c in caches)
    misses = sum(c.misses for c in caches)
    total = hits + misses
    stats = {
        "layers": len(caches),
        "hits": hits,
        "misses": misses,
        "hit_rate": (hits / total) if total else None,
        "fetched_bytes": sum(getattr(c, "fetched_bytes", 0) for c in caches),
    }
    issued = sum(getattr(c, "prefetch_issued", 0) for c in caches)
    if issued:
        stats["prefetch"] = {
            "issued": issued,
            "used": sum(c.prefetch_used for c in caches),
            "evicted_unused": sum(c.prefetch_evicted_unused for c in caches),
            "cancelled": sum(c.prefetch_cancelled for c in caches),
        }
    copy_bytes = _copy_bytes(caches)
    if copy_bytes:  # only with mirrors
        stats["copy_bytes"] = copy_bytes
    return stats


def _copy_bytes(caches) -> list[int]:
    """Bytes each checkpoint copy has served, model directory first.

    Empty without mirrors. Each adapter opens its own store, so the caches of
    one model can sit behind more than one router over the same copies.
    """
    routers = {}
    for cache in caches:
        view = getattr(cache, "disk", None) or getattr(cache, "view", None)
        router = getattr(getattr(view, "_store", None), "router", None)
        if router is not None:
            routers[id(router)] = router
    return [
        sum(served) for served in zip(*(r.served_bytes() for r in routers.values()))
    ]


__all__ = [
    "CheckpointExpertStore",
    "OffloadSwitchGLU",
    "apply_moe_expert_offload",
    "fit_moe_offload_slots",
    "materialize_offload_state",
    "moe_offload_caches",
    "moe_offload_stats",
    "releasable_moe_offload_bytes",
    "release_moe_offload_slots",
    "restore_moe_offload_slots",
]
