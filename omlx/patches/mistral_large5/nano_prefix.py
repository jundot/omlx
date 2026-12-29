# SPDX-License-Identifier: Apache-2.0
"""One public, deployment-scoped Nano prefix checkpoint per rank."""

from __future__ import annotations

import ctypes
import struct
from hashlib import sha256
from time import monotonic
from typing import TYPE_CHECKING

import mlx.core as mx

if TYPE_CHECKING:
    from ...cluster.performance import ExecutionSettings
    from .nano_session import NanoRequest, NanoSession


def _normal_pressure() -> bool:
    value = ctypes.c_int()
    size = ctypes.c_size_t(ctypes.sizeof(value))
    try:
        rc = ctypes.CDLL(None).sysctlbyname(
            b"kern.memorystatus_vm_pressure_level",
            ctypes.byref(value),
            ctypes.byref(size),
            None,
            0,
        )
    except (AttributeError, OSError):
        return False
    return rc == 0 and value.value == 1


def _compact(x: mx.array, length: int) -> mx.array:
    # MLX KVCache.trim only changes the offset. A view would retain the
    # private suffix. Materialize the public rows and zero the block padding.
    size = ((length + 255) // 256) * 256
    if not x.shape[-1]:
        result = mx.zeros((*x.shape[:2], size, 0), dtype=x.dtype)
    elif size == length:
        result = mx.concatenate(
            [x[:, :, : length - 1], x[:, :, length - 1 : length]], axis=2
        )
    else:
        pad = mx.zeros((*x.shape[:2], size - length, x.shape[-1]), dtype=x.dtype)
        result = mx.concatenate([x[:, :, :length], pad], axis=2)
    mx.eval(result)
    return result


class NanoPrefixCache:
    """Retain only a verified public prefix and agree on reuse before admission."""

    def __init__(self, session: NanoSession, execution: ExecutionSettings):
        self.session = session
        self.length = execution.nano_prefix_tokens
        self.digest = execution.nano_prefix_sha256
        self.ttl = execution.nano_cache_ttl_s
        self.budget = execution.nano_cache_mib << 20
        self.reserve = execution.nano_reserve_mib << 20
        self.retained = 0
        self.evictions = 0
        self.expires = 0.0
        per_token, fixed = session.model._omlx_stage_cache_bytes(2)
        if session.head:
            per_token += session.head.bytes_per_token
        slots = ((self.length + 255) // 256) * 256
        self.estimate = slots * per_token + fixed + (2 << 20)

    def discard(self) -> None:
        if self.retained:
            self.evictions += 1
        self.retained = 0
        self.session.prefixes.clear()
        if self.session.head:
            self.session.head.reset()

    def _space(self) -> bool:
        additional = max(0, self.estimate - self.retained)
        return (
            max(self.estimate, self.retained) <= self.budget
            and _normal_pressure()
            and self.session.check() >= self.reserve + additional
        )

    def idle(self) -> None:
        if self.retained and (monotonic() >= self.expires or not self._space()):
            self.discard()
            mx.clear_cache()

    def choose(self, batch: list[NanoRequest]) -> tuple[int, int]:
        self.idle()
        n = self.length
        ids = batch[0]._prompt
        eligible = (
            len(batch) == 1
            and n < len(ids)
            and sha256(struct.pack(f">{n}I", *ids[:n])).hexdigest() == self.digest
            and self._space()
        )
        previous = self.session.prefixes.get(0)
        hit = eligible and previous is not None and previous[0] == ids[:n]
        vote = mx.array([int(eligible), int(hit)], dtype=mx.int32)
        votes = mx.distributed.all_gather(vote, group=self.session.group)
        first, first_hit, second, second_hit = votes.tolist()
        if first == second == first_hit == second_hit == 1:
            return n, n
        self.discard()
        return (n if first == second == 1 else 0), 0

    def _retain(self) -> None:
        checkpoint = self.session.prefixes[0][1]
        checkpoint.restore()
        entries = list(checkpoint.attention)
        head = self.session.head
        if head:
            head.restore_prefix()
            entries.extend(head._cache)
        peak = max((x.nbytes for e in entries for x in (e.keys, e.values)), default=0)
        if not _normal_pressure() or self.session.check() < self.reserve + peak:
            self.discard()
            return
        total = 0
        for entry in entries:
            entry.keys = _compact(entry.keys, entry.offset)
            entry.values = _compact(entry.values, entry.offset)
            total += entry.keys.nbytes + entry.values.nbytes
        total += sum(
            v.nbytes
            for _, rows, _, _ in checkpoint.recurrent
            for v in rows
            if v is not None
        )
        if head:
            row = head._pending
            head._pending = mx.concatenate([row[..., :1], row[..., 1:]], axis=-1)
            mx.eval(head._pending)
            head._prefix = head.position, head._pending
            total += head._pending.nbytes
        self.retained = total
        self.expires = monotonic() + self.ttl
        if not self._space():
            self.discard()

    def finish(self, completed: bool, rows: list[dict]) -> None:
        if completed and 0 in self.session.prefixes:
            try:
                self._retain()
            except (ValueError, RuntimeError, MemoryError) as exc:
                # Tokens have already been delivered. A unilateral eviction
                # forces a cold run on both ranks at the next paired vote.
                self.discard()
                rows[0]["pin_failure"] = type(exc).__name__
        else:
            self.discard()
        for row in rows:
            row.update(pin_retained_bytes=self.retained, pin_evictions=self.evictions)
