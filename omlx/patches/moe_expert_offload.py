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

import contextlib
import hashlib
import json
import logging
import math
import os
import re
import struct
import sys
import threading
import time
from collections import Counter, deque, namedtuple
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX
    fcntl = None  # type: ignore[assignment]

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
from ..custom_kernels.quant_matmul import fast as quant_fast
from ..model_settings import is_qwen4_exp_model_type
from ..oqh import offload as trellis_offload
from ..scheduler import _sync_and_clear_cache
from .mistral_large5.config import TextConfig
from .mistral_large5.gdp import MistralGDPAttention
from .mistral_large5.kernels import (
    group_expert_routes,
    mxfp4_down,
    mxfp4_down_grouped,
    mxfp4_relu2,
    mxfp4_relu2_grouped,
)
from .mistral_large5.moe import (
    SwitchClampedReLU2MLP,
    _can_fuse_relu2,
    _can_sum_routes,
    _combine_experts,
    _sort_experts,
    clamped_relu2,
)
from .moe_offload_compat import mistral_expert_layout, oqh_switch_layout
from .moe_slot_cache import SlotCache

logger = logging.getLogger(__name__)

_PROJS = ("gate_proj", "up_proj", "down_proj")

# macOS fcntl constants for random expert slab I/O discipline:
# F_RDAHEAD=0 disables speculative sequential kernel read-ahead past slab ends;
# F_NOCACHE=1 (opt-in via OMLX_MOE_OFFLOAD_NOCACHE=1) bypasses UBC page cache.
_F_RDAHEAD = (
    getattr(fcntl, "F_RDAHEAD", 45)
    if (fcntl is not None and sys.platform == "darwin")
    else None
)
_F_NOCACHE = (
    getattr(fcntl, "F_NOCACHE", 48)
    if (fcntl is not None and sys.platform == "darwin")
    else None
)
_DEFAULT_HOT_MANIFEST_PATH = Path.home() / ".omlx" / "moe_hot_experts.json"
_HOT_INIT_DEFAULT_SYNC_K = 32
_HOT_INIT_DEFAULT_STAGE_BYTES = 256 * 1024 * 1024


def _configure_shard_fd(
    fd: int, *, disable_rdahead: bool = True, nocache: bool = False
) -> None:
    """Apply macOS random-slab fcntl hints (F_RDAHEAD=0, optional F_NOCACHE=1)."""
    if fcntl is None:
        return
    if disable_rdahead and _F_RDAHEAD is not None:
        with contextlib.suppress(OSError):
            fcntl.fcntl(fd, _F_RDAHEAD, 0)
    if nocache and _F_NOCACHE is not None:
        with contextlib.suppress(OSError):
            fcntl.fcntl(fd, _F_NOCACHE, 1)

_PER_EXPERT_PROJ_RE = re.compile(
    r"^(?P<parent>.+)\.experts\.(?P<idx>\d+)\."
    r"(?P<proj>gate_proj|up_proj|down_proj)\.(?P<field>weight|scales|biases)$"
)

# A pending slab read: everything needed to turn a byte range of a shard
# into an mx.array, and nothing that touches MLX or cache state — so the
# ``os.pread`` half can run on any thread.
_ReadPlan = namedtuple("_ReadPlan", "fd offset nbytes np_dtype mx_view shape")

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
    if config.get("model_type") == "mistral_large5":
        return max(8, text.get("num_experts_per_tok", TextConfig.num_experts_per_tok))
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
    """

    def __init__(self, model_path: str | Path):
        self._staging = None
        self._specs: dict[str, tuple[Path, str, tuple[int, ...], int]] = {}
        self._fds: dict[Path, int] = {}
        model_path = Path(model_path)
        self._model_path = model_path
        self._disable_rdahead = os.environ.get("OMLX_MOE_OFFLOAD_RDAHEAD", "0") == "0"
        self._use_nocache = os.environ.get("OMLX_MOE_OFFLOAD_NOCACHE", "0") != "0"
        shards = sorted(model_path.glob("*.safetensors"))
        index = model_path / "model.safetensors.index.json"
        if index.exists():
            names = set(json.loads(index.read_text())["weight_map"].values())
            paths = {model_path / name for name in names}
            shards = [shard for shard in shards if shard in paths]
        self._shard_paths = tuple(shards)
        for shard in shards:
            with open(shard, "rb") as f:
                header_len = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(header_len))
            data_base = 8 + header_len
            data_size = shard.stat().st_size - data_base
            for name, spec in header.items():
                if name == "__metadata__":
                    continue
                start, end = spec["data_offsets"]
                dtype = spec["dtype"]
                if not 0 <= start <= end <= data_size:
                    raise ValueError(f"Invalid tensor byte range: {name}")
                if dtype in _DTYPES:
                    itemsize = np.dtype(_DTYPES[dtype][0]).itemsize
                    if end - start != itemsize * math.prod(spec["shape"]):
                        raise ValueError(f"Invalid tensor byte length: {name}")
                self._specs[name] = (
                    shard,
                    dtype,
                    tuple(spec["shape"]),
                    data_base + start,
                )
            # Opened once here, read-only and never mutated afterwards: the
            # store is fully populated before any fetch, which is what makes
            # concurrent reads against it safe without a lock.
            fd = os.open(shard, os.O_RDONLY)
            _configure_shard_fd(
                fd,
                disable_rdahead=self._disable_rdahead,
                nocache=self._use_nocache,
            )
            self._fds[shard] = fd

    def checkpoint_signature(self) -> str | None:
        """Stable SHA-256 fingerprint of this store's safetensors shards."""
        if not self._shard_paths:
            return None
        try:
            sig = [
                (shard.name, st.st_size, st.st_mtime_ns)
                for shard in self._shard_paths
                for st in (shard.stat(),)
            ]
        except OSError:
            return None
        return hashlib.sha256(repr(sig).encode("utf-8")).hexdigest()[:16]

    def __del__(self):
        for fd in self._fds.values():
            try:
                os.close(fd)
            except Exception:
                pass

    def __bool__(self) -> bool:
        return bool(self._specs)

    def has(self, name: str) -> bool:
        return name in self._specs

    def names(self) -> list[str]:
        """The tensors in the shards that are present."""
        return list(self._specs)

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
        chunks = []
        got = 0
        while got < plan.nbytes:
            chunk = os.pread(plan.fd, plan.nbytes - got, plan.offset + got)
            if not chunk:
                raise OSError(f"short read of {plan.nbytes} bytes at {plan.offset}")
            chunks.append(chunk)
            got += len(chunk)
        return chunks[0] if len(chunks) == 1 else b"".join(chunks)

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

    def reader(self):
        return self._store, _io_pool(), _io_batch()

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
# At most 4 x workers experts' payloads are in flight, which is what bounds
# the extra host memory the pipeline holds.
_IO_WORKERS = 12
_IO_LOCK = threading.Lock()
_IO_POOL: ThreadPoolExecutor | None = None
_IO_BATCH = 0
_IO_CONFIGURED = False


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
                    max_workers=workers, thread_name_prefix="omlx-moe-io"
                )
        return _IO_POOL


def _io_batch() -> int:
    """Experts whose reads may be in flight at once."""
    _io_pool()
    return _IO_BATCH


def _shutdown_io_pool() -> None:
    """Drop the pool; the next fetch rebuilds it from ``_IO_WORKERS`` (tests)."""
    global _IO_POOL, _IO_BATCH, _IO_CONFIGURED
    with _IO_LOCK:
        pool, _IO_POOL, _IO_BATCH, _IO_CONFIGURED = _IO_POOL, None, 0, False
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
        self,
        glu: nn.Module,
        capacity: int,
        disk: _GLUStoreView,
        floor: int = 1,
        *,
        projs=_PROJS,
    ):
        self.n_experts = glu[projs[0]]["weight"].shape[0]
        self.full_capacity = min(capacity, self.n_experts)
        # The capacity release_slots() shrinks to: the routing top-k floor.
        self.floor = min(max(floor, 1), self.full_capacity)
        self.projs = projs
        self.disk = disk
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
        self._hot_staged: deque = deque()
        self._hot_lock = threading.Lock()
        self._allocate(self.full_capacity)
        self.expert_bytes = sum(plan.nbytes for _, _, plan in self._plans(0))

    def _install_hot_bytes(
        self, e: int, payload: list, seed_score: float = 1.0
    ) -> bool:
        """Install pre-read raw slabs into a free slot without evicting."""
        if not self.free or e in self.slot_of:
            return False
        slot = self.free.pop()
        try:
            for name, field, plan, raw in payload:
                self.resident[name][field][slot] = CheckpointExpertStore.to_mx(
                    plan, raw
                )
        except BaseException:
            self.free.append(slot)
            raise
        self.slot_of[e] = slot
        self.slot_expert[slot] = e
        self.map[e] = slot
        if seed_score > float(self.score[e]):
            self.score[e] = float(seed_score)
        self.fetched_bytes += self.expert_bytes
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
        for e, payload, seed_score in priority:
            if not self.free:
                break
            if self._install_hot_bytes(e, payload, seed_score):
                installed += 1
        reserve = sum(1 for e in needed_set if e not in self.slot_of)
        for e, payload, seed_score in deferred:
            if len(self.free) <= reserve:
                break
            if self._install_hot_bytes(e, payload, seed_score):
                installed += 1
        return installed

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
        """Change the slot count, keeping the hottest resident experts that fit.

        Kept experts move to the first slots in slot order, so growing a full
        cache keeps every expert in its slot. A failed eval leaves the old state.
        """
        slots = np.flatnonzero(self.slot_expert >= 0)
        if len(slots) > capacity:
            counts = self.score[self.slot_expert[slots]]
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

    def restore_slots(self) -> int:
        """Grow back to the full capacity, keeping the resident experts.

        Returns the bytes the slots grew by."""
        if self.capacity >= self.full_capacity:
            return 0
        added = (self.full_capacity - self.capacity) * self.expert_bytes
        self._resize(self.full_capacity)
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

    def _submit(self, pool, e: int) -> list:
        """Start reading expert ``e``; a task per tensor keeps its reads parallel."""
        read = self._staging.read if self._staging else CheckpointExpertStore.read
        return [
            (name, field, plan, pool.submit(read, plan))
            for name, field, plan in self._plans(e)
        ]

    def _reserve(self, protected=frozenset()) -> int:
        """Claim a slot, evicting the lowest-count expert outside ``protected``."""
        if self.free:
            return self.free.pop()
        scores = self.score[self.slot_expert]
        for e in protected:
            slot = self.slot_of.get(e)
            if slot is not None:
                scores[slot] = np.inf
        slot = int(np.argmin(scores))
        old_e = int(self.slot_expert[slot])
        del self.slot_of[old_e]
        self.slot_expert[slot] = -1
        self.map[old_e] = -1
        return slot

    def _write(self, slot: int, payload: list) -> None:
        """Copy one expert's fetched bytes into ``slot``."""
        convert = self._staging.to_mx if self._staging else CheckpointExpertStore.to_mx
        for name, field, plan, raw in payload:
            self.resident[name][field][slot] = convert(plan, raw)

    def _install(
        self, e: int, payload: list | None = None, protected=frozenset()
    ) -> int:
        if payload is None:
            read = self._staging.read if self._staging else CheckpointExpertStore.read
            payload = [(n, f, pl, read(pl)) for n, f, pl in self._plans(e)]
        slot = self._reserve(protected)
        try:
            self._write(slot, payload)
        except BaseException:
            # A partial write invalidates the evicted expert too.
            self.free.append(slot)
            raise
        self.slot_of[e] = slot
        self.slot_expert[slot] = e
        self.map[e] = slot
        self.fetched_bytes += self.expert_bytes
        self.warm = len(self.slot_of) == self.n_experts
        return slot

    def ensure(self, idx: mx.array) -> None:
        """Make every expert in ``idx`` resident; misses never evict the call's experts.

        Reads run on the IO pool; slot writes and eviction stay on this thread.
        """
        if self.warm:  # nothing can miss; skip it
            return
        self._ensure_ids(idx.reshape(-1).tolist())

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
        """
        self._bind_staging()
        pending = dict(pending or {})
        needed = list(dict.fromkeys(int(e) for e in ids))
        if self._hot_staged:
            self._drain_hot_staged(needed)
        if len(needed) > self.capacity:
            _drain(pending)
            raise ValueError("Expert cache capacity is smaller than the call's routes")
        np.add.at(self.score, np.asarray(ids, dtype=np.int64), 1.0)
        self._calls += 1
        if self._calls % _SCORE_DECAY_EVERY == 0:
            self.score *= _SCORE_DECAY
        misses = [e for e in needed if e not in self.slot_of]
        self.hits += len(needed) - len(misses)
        if not misses:
            _drain(pending)
            return False
        protected = frozenset(needed)
        pool = _io_pool()
        window = _io_batch()
        sent = 0
        keepalive = barrier = None
        slow = False

        def prefetch(upto: int) -> None:
            nonlocal sent
            if pool is None:
                return
            while sent < min(upto, len(misses)):
                e = misses[sent]
                sent += 1
                if e not in pending:
                    pending[e] = self._submit(pool, e)

        try:
            prefetch(window)
            deadline = time.perf_counter() + _OVERLAP_GRACE_S
            for done, e in enumerate(misses):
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
                    keepalive.wait([f for _, _, _, f in group])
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
        # No mx.eval here: installs are already-materialized host arrays, and
        # evaluating every resident tensor on every miss measured 22% slower
        # at identical peak memory. Prefill's transient is bounded by the
        # per-chunk eval in __call__, which is a different mechanism.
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


def _sorted_qmm(routes: int, experts: int) -> bool:
    return routes >= max(_SORT_MIN_ROUTES, _pad_floor(experts))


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

    def _glu(self, x: mx.array, slots: mx.array, do_sort=False) -> mx.array:
        c = self.cache
        up = c.qmm("up_proj", x, slots, do_sort)
        gate = c.qmm("gate_proj", x, slots, do_sort)
        return c.qmm("down_proj", self.activation(up, gate), slots, do_sort)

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
        flat = indices.reshape(-1).tolist()  # the sync
        hit = [e in c.slot_of for e in flat]  # residency before any install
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
        if slow:
            mx.async_eval(out)
        return out

    def _can_overlap(self, indices: mx.array) -> bool:
        return (
            self._overlap
            and not self.cache.warm
            and indices.size < _SORT_MIN_ROUTES
            and _io_pool() is not None
        )

    def _forward(self, x: mx.array, indices: mx.array) -> mx.array:
        c = self.cache
        if self._can_overlap(indices):
            return self._forward_overlap(x, indices)
        c.ensure(indices)
        slots = mx.take(c.map, indices)
        x = mx.expand_dims(x, (-2, -3))
        do_sort = _sorted_qmm(indices.size, c.n_experts)
        inv = None
        if do_sort:
            x, slots, inv = _gather_sort(x, slots)
        out = self._glu(x, slots, do_sort)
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
                if do_sort:
                    padded_routes = max(
                        _pad_floor(c.capacity), 1 << (n_routes - 1).bit_length()
                    )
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
                o = self._glu(xe, slots, do_sort)
                if do_sort:
                    o = _scatter_unsort(o, inv, (padded_routes, 1))
                o = o.squeeze(-2)[:n_routes, 0, :]
                if n + 1 < len(chunks):
                    s1, e1 = chunks[n + 1]
                    ahead = c._read_ahead(
                        np.unique(sorted_ids[s1:e1]).tolist(), _io_batch()
                    )
                mx.eval(o)
                outs.append(o)
        finally:
            _drain(ahead)
        out = mx.concatenate(outs, axis=0)
        inverse = np.empty(order.size, dtype=np.int32)
        inverse[order] = np.arange(order.size, dtype=np.int32)
        return mx.take(out, mx.array(inverse), axis=0).reshape(-1, k, d_model)

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        # A single _forward must have every expert it routes to resident AT
        # ONCE: a long prefill can route to more distinct experts than the
        # cache holds, in which case earlier installs would be evicted before
        # the gather runs and their slots would read garbage. Decode (working
        # set = batch x top_k) takes the no-sync fast path; larger calls pay
        # one readback to decide, and go expert-major only when the distinct
        # working set genuinely exceeds capacity.
        c = self.cache
        flat_i = indices.reshape(-1, indices.shape[-1])
        n_tok, k = flat_i.shape
        if k > c.capacity:
            raise ValueError("Expert cache capacity is smaller than routing top-k")
        if n_tok * k <= c.capacity or n_tok == 1:
            return self._forward(x, indices)
        ids = flat_i.reshape(-1).tolist()
        if len(set(ids)) <= c.capacity:
            return self._forward(x, indices)
        flat_x = x.reshape(-1, x.shape[-1])
        do_sort = _sorted_qmm(indices.size, c.n_experts)
        out = self._forward_expert_major(flat_x, ids, k, do_sort)
        return out.reshape(indices.shape + (x.shape[-1],))


class OffloadSwitchReLU2(OffloadSwitchGLU):
    """Mistral latent experts with the shared slot and route scheduler."""

    offloaded = True

    def __init__(self, mlp: SwitchClampedReLU2MLP, capacity, disk, floor):
        nn.Module.__init__(self)
        self.train(mlp.training)
        self.cache = ExpertCache(mlp, capacity, disk, floor, projs=("w1", "w2"))
        self.clamp_scale = mlp.clamp_scale
        self._overlap = True

    def _can_overlap(self, indices: mx.array) -> bool:
        c = self.cache
        return (
            self._overlap
            and not c.warm
            and indices.size <= 160
            and not _sorted_qmm(indices.size, c.n_experts)
            and _io_pool() is not None
        )

    def _glu(self, x, slots, do_sort=False):
        w, scales, _ = self.cache.resident["w1"]
        if not do_sort and _can_fuse_relu2(
            x, slots, w, scales, self.cache.qparams["w1"]
        ):
            use_grouped = (
                2 <= slots.size <= 256
                and (
                    (slots.ndim == 3 and slots.shape[0] * slots.shape[1] >= 2)
                    or (slots.ndim == 2 and slots.shape[0] >= 2)
                )
            )
            grouped = group_expert_routes(slots) if use_grouped else None
            if grouped is not None:
                h = mxfp4_relu2_grouped(
                    x, w, scales, slots, self.clamp_scale, grouped=grouped
                )
            else:
                h = mxfp4_relu2(x, w, scales, slots, self.clamp_scale)
            if self.cache.qparams["w2"] == (32, 4, "mxfp4"):
                down, down_scales, _ = self.cache.resident["w2"]
                if grouped is not None and h.shape[-1] % 1024 == 0 and down.shape[1] % 16 == 0:
                    return mxfp4_down_grouped(
                        h, down, down_scales, slots, grouped=grouped
                    )
                if h.shape[-1] % 512 == 0 and down.shape[1] % 8 == 0:
                    return mxfp4_down(h, down, down_scales, slots)
        else:
            h = clamped_relu2(self.cache.qmm("w1", x, slots, do_sort), self.clamp_scale)
        return self.cache.qmm("w2", h, slots, do_sort)

    def __call__(self, x, indices, scores=None, weighted_sum=False):
        out = super().__call__(x, indices)
        if not weighted_sum:
            return out
        if _sort_experts(indices) and _can_sum_routes(out, indices):
            w, scales, _ = self.cache.resident["w1"]
            if self.training or not _can_fuse_relu2(
                mx.expand_dims(x, (-2, -3)),
                indices,
                w,
                scales,
                self.cache.qparams["w1"],
            ):
                # Invariant: slot outputs are already in route order.
                return quant_fast.moe_weighted_sum(
                    out.reshape(indices.size, 1, -1),
                    mx.arange(indices.size, dtype=mx.uint32),
                    scores,
                )
        return _combine_experts(out, scores)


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


def _configure_staging(store, counts):
    if not counts:
        return
    # mlx: allocations round up to 16 KiB pages. Scale the pooled expert count
    # to fit within MAX_BYTES so large-slab models (e.g. Mistral-5 Flash) keep
    # zero-copy staging instead of dropping back to host bytes copies.
    expert_aligned = sum(
        ((size + 16383) // 16384) * 16384 * count for size, count in counts.items()
    )
    pooled_experts = (
        min(EXPERTS, MAX_BYTES // expert_aligned) if expert_aligned > 0 else 0
    )
    if pooled_experts < 1:
        logger.warning("moe offload staging layout exceeds 128 MiB; using bytes")
        return
    sizes = [
        size
        for size, count in sorted(counts.items())
        for _ in range(count * pooled_experts)
    ]
    store._staging = Staging(sizes, store.read, store.to_mx)


def apply_moe_expert_offload(
    model,
    model_path: str | Path,
    resident_fraction: float = 0.25,
    *,
    mtp_resident: bool = False,
) -> int:
    """Replace covered routed experts with offloaded ones.

    Returns the number of layers wrapped (0 when the model has no stock
    SwitchGLU or the checkpoint does not cover them). Must run before lazy
    weights are materialized for the memory saving to exist.

    ``mtp_resident`` keeps the embedded MTP draft head's experts resident
    (glm5_next Lightning MTP + offload; see
    ``omlx.patches.deepseek_v4.moe_offload``; qwen4_exp's native head under
    ``mtp.*`` is skipped by the generic traversal below). Other families
    reject the combination at validation.
    """
    model_dir = _resolve_model_dir(model_path)
    if model_dir is None:
        return 0
    minimum = _minimum_experts(model_dir)
    config_path = Path(model_dir) / "config.json"
    config = json.loads(config_path.read_text()) if config_path.exists() else {}
    kind = config.get("model_type")
    if kind == "deepseek_v41":
        return 0
    store = CheckpointExpertStore(model_dir)
    if not store:
        logger.warning("moe expert offload: no safetensors under %s", model_dir)
        return 0

    staging_sizes = Counter()
    if kind == "mistral_large5":
        count, layout = mistral_expert_layout(config, store)
        capacity = min(count, max(minimum, round(count * resident_fraction)))
        modules = dict(model.named_modules())
        for path in layout:
            mlp = modules[path.rsplit(".", 1)[0]]
            mlp.switch_mlp = OffloadSwitchReLU2(
                mlp.switch_mlp, capacity, _GLUStoreView(store, path), minimum
            )
            if STAGING_AVAILABLE and capacity < count:
                staging_sizes |= Counter(
                    plan.nbytes for _, _, plan in mlp.switch_mlp.cache._plans(0)
                )
        _configure_staging(store, staging_sizes)
        for layer in model.language_model.model.layers:
            if isinstance(layer.self_attn, MistralGDPAttention):
                layer.self_attn.offloaded_prefill = True
        return len(layout)

    layout = {}
    wrapped = 0
    if trellis_offload.is_trellis(config):
        count, layout = oqh_switch_layout(config, store)
        capacity = min(count, max(minimum, round(count * resident_fraction)))
        modules = dict(model.named_modules())
        for path in layout:
            if not store.has(f"{path}.gate_up_proj.tq_words"):
                continue
            target = path if path in modules else f"language_model.{path}"
            glu = modules[target]
            fields = trellis_offload.PAGED_FIELDS
            cache = SlotCache(
                {p: glu[p] for p in fields},
                capacity,
                _GLUStoreView(store, path),
                fields,
            )
            object.__setattr__(glu, "cache", cache)
            if kind == "inkling2_loop":
                layer = modules[target.rsplit(".", 2)[0]]
                layer.compile_around_experts()
            wrapped += 1
            _sync_and_clear_cache()
        if wrapped == len(layout):
            return wrapped
        del modules

    # GLM DSA blocks have their own adapter (fused gate/up, native weighted
    # sum); it shares this store format and the same wrap-before-materialize
    # contract, so the engine sees one count. DeepSeek V4 / glm5_next blocks
    # (native block kernels, split projections) follow the same pattern; see
    # omlx.patches.deepseek_v4.moe_offload.
    from .glm_moe_dsa.moe_offload import apply_glm_moe_expert_offload

    wrapped += apply_glm_moe_expert_offload(model, model_dir, resident_fraction)
    from .deepseek_v4.moe_offload import apply_deepseek_v4_moe_expert_offload

    wrapped += apply_deepseek_v4_moe_expert_offload(
        model, model_dir, resident_fraction, mtp_resident=mtp_resident or bool(layout)
    )
    if kind == "inkling2_loop":
        from .inkling2.moe_offload import apply_inkling2_moe_expert_offload

        wrapped += apply_inkling2_moe_expert_offload(
            model, model_dir, resident_fraction
        )
    total_bytes = resident_bytes = 0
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
            _qwen35_checkpoint_prefix(store, path)
            if layout or kind in ("qwen3_5_moe", "qwen4_moe")
            else path
        )
        if layout and checkpoint_path not in layout:
            continue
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
        # Keep children the model reads beside the projections (mlx-lm's Muse
        # Spark holds its post-expert norm on the experts module).
        for name, child in glu.children().items():
            if name not in (*_PROJS, "activation"):
                setattr(new, name, child)
        if staging_requested:
            staging_sizes |= Counter(p.nbytes for _, _, p in new.cache._plans(0))
        if isinstance(parent, nn.Module):
            setattr(parent, key, new)  # registers via Module.__setattr__
        else:
            parent[key] = new  # plain list / plain dict
        wrapped += 1
        # Dropped source buffers land in the MLX pool, which the server pins
        # to total RAM, so drain per layer to bound the load transient
        # (same reasoning as the gate/up fusion patch, #2304).
        _sync_and_clear_cache()

    if layout and wrapped != len(layout):
        raise ValueError("Not all oQh expert layers were bound to offload slots")
    _configure_staging(store, staging_sizes)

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
            config = json.loads(config_path.read_text())
            kind = config.get("model_type", "")
            if kind == "deepseek_v41":
                # V4.1 admission is owned by its own adapter's estimator.
                return full_size
            if kind == "mistral_large5" or trellis_offload.is_trellis(config):
                inspect = (
                    mistral_expert_layout
                    if kind == "mistral_large5"
                    else oqh_switch_layout
                )
                store = CheckpointExpertStore(model_dir)
                count, layout = inspect(config, store)
                capacity = min(count, max(minimum, round(count * resident_fraction)))
                saved = (count - capacity) * sum(layout.values())
                if kind == "mistral_large5" and not mtp_resident:
                    saved += sum(
                        store.plan_tensor(name).nbytes
                        for name in store._specs
                        if name.startswith("language_model.mtp.")
                    )
                return full_size - saved
            if kind == "inkling2_loop":
                projs, nvfp4_ok = ("w13", "w2"), True
            if kind in ("qwen3_5_moe", "qwen4_moe", "inkling2_loop", "flint"):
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


def _cache_prefix(cache) -> str | None:
    view = getattr(cache, "disk", None) or getattr(cache, "view", None)
    return getattr(view, "_prefix", None) if view is not None else None


def _cache_store(cache) -> CheckpointExpertStore | None:
    view = getattr(cache, "disk", None) or getattr(cache, "view", None)
    return getattr(view, "_store", None) if view is not None else None


def _hot_manifest_path(
    manifest_path: str | Path | None = None,
) -> tuple[Path, bool]:
    if manifest_path is not None:
        return Path(manifest_path).expanduser(), True
    raw = os.environ.get("OMLX_MOE_HOT_MANIFEST", "").strip()
    if raw:
        return Path(raw).expanduser(), True
    return _DEFAULT_HOT_MANIFEST_PATH, False


def _load_hot_manifest(
    store: CheckpointExpertStore,
    manifest_path: str | Path | None = None,
) -> dict[str, list[int]]:
    path, explicit = _hot_manifest_path(manifest_path)
    try:
        if not path.exists():
            return {}
        data = json.loads(path.read_text())
    except Exception:
        return {}
    if not isinstance(data, dict):
        return {}
    layers = data.get("layers")
    if isinstance(layers, dict):
        if not explicit:
            sig = store.checkpoint_signature()
            if sig is None or data.get("signature") != sig:
                return {}
        return layers
    if explicit:
        return {
            str(k): list(v)
            for k, v in data.items()
            if isinstance(v, list)
        }
    return {}


def save_offload_hot_manifest(
    model,
    manifest_path: str | Path | None = None,
    *,
    top_k: int | None = None,
) -> Path | None:
    """Persist each offloaded layer's hottest expert IDs scoped by checkpoint signature."""
    if manifest_path is None and os.environ.get("OMLX_MOE_HOT_SAVE", "1") == "0":
        return None
    caches = moe_offload_caches(model)
    if not caches:
        return None
    store = next((s for c in caches if (s := _cache_store(c)) is not None), None)
    if store is None:
        return None
    sig = store.checkpoint_signature()
    layers: dict[str, list[int]] = {}
    for cache in caches:
        prefix = _cache_prefix(cache)
        if not prefix or not cache.slot_of:
            continue
        limit = cache.capacity if top_k is None else max(1, min(int(top_k), cache.n_experts))
        if hasattr(cache, "score"):
            ranked = sorted(
                cache.slot_of.keys(),
                key=lambda e: (-float(cache.score[e]), cache.slot_of[e]),
            )
        else:
            # SlotCache keeps slot_of in LRU -> MRU insertion order.
            ranked = list(reversed(list(cache.slot_of.keys())))
        layers[prefix] = [int(e) for e in ranked[:limit]]
    if not layers:
        return None
    path, _ = _hot_manifest_path(manifest_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    payload = {
        "version": 1,
        "signature": sig,
        "layers": layers,
    }
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True))
    os.replace(tmp, path)
    return path


class _OffloadWarmFiller:
    """Background host-only slab reader for two-phase hot-expert warm-fill.

    Reads raw bytes off-thread via ``CheckpointExpertStore.read`` (positional
    ``os.pread``) into each cache's bounded ``_hot_staged`` queue without ever
    touching MLX arrays or GPU streams. The inference thread drains staged
    entries into free slots on the next ``ensure`` call (zero stream races,
    zero evictions).
    """

    def __init__(
        self,
        jobs: list[tuple[object, list[tuple[int, float]]]],
        max_stage_bytes: int,
    ):
        self._jobs = jobs
        self._max_stage_bytes = max(1, int(max_stage_bytes))
        self._cancel = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name="omlx-moe-hot-init", daemon=True
        )
        self._thread.start()

    def _staged_bytes(self, cache) -> int:
        with cache._hot_lock:
            return len(cache._hot_staged) * max(1, int(getattr(cache, "expert_bytes", 1)))

    def _run(self) -> None:
        pool = _io_pool()
        is_expert_cache = hasattr
        for cache, entries in self._jobs:
            if self._cancel.is_set():
                break
            expert_cache = is_expert_cache(cache, "score")
            for expert, seed_score in entries:
                if self._cancel.is_set():
                    return
                if not cache.free or expert in cache.slot_of:
                    continue
                if self._staged_bytes(cache) >= self._max_stage_bytes:
                    break
                plans = cache._plans(expert)
                try:
                    if expert_cache:
                        if pool is not None:
                            futs = [
                                (n, f, pl, pool.submit(CheckpointExpertStore.read, pl))
                                for n, f, pl in plans
                            ]
                            raws = [(n, f, pl, fut.result()) for n, f, pl, fut in futs]
                        else:
                            raws = [
                                (n, f, pl, CheckpointExpertStore.read(pl))
                                for n, f, pl in plans
                            ]
                    else:
                        if pool is not None:
                            futs = [
                                (w, pl, pool.submit(CheckpointExpertStore.read, pl))
                                for w, pl in plans
                            ]
                            raws = [(w, pl, fut.result()) for w, pl, fut in futs]
                        else:
                            raws = [
                                (w, pl, CheckpointExpertStore.read(pl))
                                for w, pl in plans
                            ]
                except Exception:
                    continue
                if self._cancel.is_set() or not cache.free or expert in cache.slot_of:
                    continue
                with cache._hot_lock:
                    if expert_cache:
                        cache._hot_staged.append((expert, raws, seed_score))
                    else:
                        cache._hot_staged.append((expert, raws))

    def wait(self, timeout: float | None = None) -> bool:
        self._thread.join(timeout=timeout)
        return not self._thread.is_alive()

    def cancel(self) -> None:
        self._cancel.set()
        if self._thread.is_alive():
            self._thread.join(timeout=5.0)


def warm_init_offload_caches(
    model,
    *,
    manifest_path: str | Path | None = None,
    hot_k: int | None = None,
    sync_k: int | None = None,
    async_fill: bool | None = None,
    max_stage_bytes: int | None = None,
) -> dict[str, object]:
    """Two-phase hot-expert warm-init for SlotCache and ExpertCache layers.

    Phase 1 synchronously loads up to ``sync_k`` hot experts per layer from a
    checkpoint-scoped manifest into free slots on the calling thread and
    materializes the updated slot tensors. Phase 2 (when ``async_fill`` is
    enabled) queues remaining manifest experts onto a host-only background
    reader whose staged bytes drain into free slots on active inference.
    Never evicts resident experts; strictly 0.0-ULP.
    """
    caches = moe_offload_caches(model)
    if not caches:
        return {"sync_loaded": 0, "async_queued": 0, "filler": None}
    store = next((s for c in caches if (s := _cache_store(c)) is not None), None)
    if store is None:
        return {"sync_loaded": 0, "async_queued": 0, "filler": None}
    layers_map = _load_hot_manifest(store, manifest_path=manifest_path)
    if not layers_map:
        return {"sync_loaded": 0, "async_queued": 0, "filler": None}

    env_hot_k = int(os.environ.get("OMLX_MOE_HOT_INIT_K", "0") or 0)
    eff_hot_k = hot_k if hot_k is not None else (env_hot_k if env_hot_k > 0 else None)
    eff_async = (
        async_fill
        if async_fill is not None
        else (os.environ.get("OMLX_MOE_HOT_INIT_ASYNC", "1") != "0")
    )
    env_sync_k = int(
        os.environ.get("OMLX_MOE_HOT_INIT_SYNC_K", str(_HOT_INIT_DEFAULT_SYNC_K))
        or 0
    )
    eff_sync_k = max(0, sync_k if sync_k is not None else env_sync_k)
    eff_stage = (
        max_stage_bytes
        if max_stage_bytes is not None
        else int(
            os.environ.get(
                "OMLX_MOE_HOT_INIT_STAGE_BYTES", str(_HOT_INIT_DEFAULT_STAGE_BYTES)
            )
            or _HOT_INIT_DEFAULT_STAGE_BYTES
        )
    )

    pool = _io_pool()
    sync_loaded = 0
    async_jobs: list[tuple[object, list[tuple[int, float]]]] = []
    touched_arrays = []

    for cache in caches:
        if cache.warm or not cache.free:
            continue
        prefix = _cache_prefix(cache)
        if not prefix:
            continue
        hot_ids = layers_map.get(prefix)
        if not hot_ids:
            continue
        cap_limit = (
            min(cache.capacity, eff_hot_k) if eff_hot_k is not None else cache.capacity
        )
        want = list(
            dict.fromkeys(
                int(e)
                for e in hot_ids
                if 0 <= int(e) < cache.n_experts and int(e) not in cache.slot_of
            )
        )[: min(cap_limit, len(cache.free))]
        if not want:
            continue
        n_total = max(1, len(want))
        split = min(eff_sync_k, len(want)) if eff_async else len(want)
        sync_want = want[:split]
        async_tail = want[split:]
        expert_cache = hasattr(cache, "score")

        if sync_want:
            pending = []
            for rank, e in enumerate(sync_want):
                plans = cache._plans(e)
                seed_score = 1.0 + 1.5 * (1.0 - rank / n_total)
                if expert_cache:
                    if pool is not None:
                        futs = [
                            (n, f, pl, pool.submit(CheckpointExpertStore.read, pl))
                            for n, f, pl in plans
                        ]
                        pending.append((e, seed_score, futs, True))
                    else:
                        raws = [
                            (n, f, pl, CheckpointExpertStore.read(pl))
                            for n, f, pl in plans
                        ]
                        pending.append((e, seed_score, raws, False))
                else:
                    if pool is not None:
                        futs = [
                            (w, pl, pool.submit(CheckpointExpertStore.read, pl))
                            for w, pl in plans
                        ]
                        pending.append((e, seed_score, futs, True))
                    else:
                        raws = [
                            (w, pl, CheckpointExpertStore.read(pl))
                            for w, pl in plans
                        ]
                        pending.append((e, seed_score, raws, False))

            layer_loaded = 0
            for e, seed_score, items, is_fut in pending:
                try:
                    if expert_cache:
                        raws = (
                            [(n, f, pl, fut.result()) for n, f, pl, fut in items]
                            if is_fut
                            else items
                        )
                        ok = cache._install_hot_bytes(e, raws, seed_score)
                    else:
                        raws = (
                            [(w, pl, fut.result()) for w, pl, fut in items]
                            if is_fut
                            else items
                        )
                        ok = cache._install_hot_bytes(e, raws)
                    if ok:
                        layer_loaded += 1
                except Exception:
                    logger.debug(
                        "moe offload hot-init skipped %s expert %d",
                        prefix,
                        e,
                        exc_info=True,
                    )
            if layer_loaded:
                sync_loaded += layer_loaded
                touched_arrays.append(cache.map)
                for triple in cache.resident.values():
                    touched_arrays.extend(a for a in triple if a is not None)

        if async_tail and cache.free:
            async_jobs.append(
                (
                    cache,
                    [
                        (e, 1.0 + 1.5 * max(0.0, 1.0 - (split + i) / n_total))
                        for i, e in enumerate(async_tail)
                    ],
                )
            )

    if touched_arrays:
        mx.eval(*touched_arrays)

    filler = None
    async_queued = sum(len(entries) for _, entries in async_jobs)
    if async_jobs:
        filler = _OffloadWarmFiller(async_jobs, max_stage_bytes=eff_stage)
        try:
            object.__setattr__(model, "_omlx_moe_warm_filler", filler)
        except Exception:
            pass

    if sync_loaded or async_queued:
        logger.info(
            "moe expert offload hot-init: %d experts preloaded synchronously, "
            "%d queued for async host-staged warm-fill",
            sync_loaded,
            async_queued,
        )
    return {
        "sync_loaded": sync_loaded,
        "async_queued": async_queued,
        "filler": filler,
    }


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
    if caches and os.environ.get("OMLX_MOE_HOT_INIT", "1") != "0":
        warm_init_offload_caches(model)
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
                c.full_capacity - math.ceil(step * (c.full_capacity - c.floor))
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


def restore_moe_offload_slots(caches, reclaim=None) -> None:
    """Return every cache shrunk by :func:`release_moe_offload_slots` to full size.

    ``reclaim`` runs after each cache that grew, as in the release."""
    for c in caches:
        if hasattr(c, "restore_slots") and c.restore_slots() and reclaim is not None:
            reclaim()


def moe_offload_stats(model=None, caches=None) -> dict:
    """Aggregate hit/miss/byte counters over all offloaded layers."""
    if caches is None:
        caches = moe_offload_caches(model)
    hits = sum(c.hits for c in caches)
    misses = sum(c.misses for c in caches)
    total = hits + misses
    return {
        "layers": len(caches),
        "hits": hits,
        "misses": misses,
        "hit_rate": (hits / total) if total else None,
        "fetched_bytes": sum(getattr(c, "fetched_bytes", 0) for c in caches),
    }


__all__ = [
    "CheckpointExpertStore",
    "OffloadSwitchGLU",
    "apply_moe_expert_offload",
    "materialize_offload_state",
    "moe_offload_caches",
    "moe_offload_stats",
    "releasable_moe_offload_bytes",
    "release_moe_offload_slots",
    "restore_moe_offload_slots",
    "save_offload_hot_manifest",
    "warm_init_offload_caches",
]
