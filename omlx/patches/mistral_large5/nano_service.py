# SPDX-License-Identifier: Apache-2.0
"""Run a Nano session on each MLX-LM generation thread."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from threading import Condition
from time import monotonic, perf_counter
from typing import TYPE_CHECKING

import mlx.core as mx

from ...exceptions import PrefillMemoryExceededError
from .nano_prefix import NanoPrefixCache
from .nano_session import NanoAdmissionError, NanoRequest

if TYPE_CHECKING:
    from ...cluster.performance import ExecutionSettings
    from .pipeline import Model


class NanoService:
    """Own one queue on the output stage and replay dispatches on the input stage."""

    def __init__(
        self,
        model: Model,
        group: mx.distributed.Group,
        *,
        check: Callable[[], int],
        max_context: int,
        mtp_path: Path | None,
        bounded_priority: bool,
        execution: ExecutionSettings | None = None,
        admit: Callable[..., None] | None = None,
        on_start: Callable[[list[dict]], None] | None = None,
        on_token: Callable[[int], None] | None = None,
        on_batch: Callable[[list[dict]], None] | None = None,
    ):
        self._session = model.generation_session(
            group,
            check=check,
            max_context=max_context,
            mtp_path=mtp_path,
            execution=execution,
        )
        self._prefix = (
            NanoPrefixCache(self._session, execution)
            if execution is not None and execution.nano_prefix_tokens
            else None
        )
        self._priority = bounded_priority
        self._admit = admit
        self._on_start = on_start
        self._on_token = on_token
        self._on_batch = on_batch
        self._condition = Condition()
        self._closed = False
        self._pending: list[NanoRequest] = []
        self._sequence = 0

    @property
    def prediction_bytes(self) -> int:
        head = self._session.head
        return head.weight_bytes if head is not None else 0

    def submit(
        self, prompt: list[int], *, max_tokens: int, interactive: bool = False
    ) -> NanoRequest:
        """Queue a validated request from a rank-zero HTTP thread."""
        if not self._session.output:
            raise RuntimeError("Only the Nano output rank accepts requests")
        if (
            type(interactive) is not bool
            or (interactive and not self._priority)
            or type(max_tokens) is not int
            or max_tokens < 1
            or not isinstance(prompt, list)
        ):
            raise ValueError("Invalid Nano request settings")
        self._session._validate_prompt(prompt, 0, max_tokens)
        with self._condition:
            if self._closed:
                raise RuntimeError("Nano service closed")
            self._pending = [ticket for ticket in self._pending if not ticket._closed]
            if len(self._pending) >= 32:
                raise RuntimeError("Nano service queue full")
            ticket = NanoRequest(prompt, interactive, self._sequence, max_tokens)
            self._sequence += 1
            self._pending.append(ticket)
            self._condition.notify()
            return ticket

    def close(self) -> None:
        """Reject new work, abort waiting readers and drain any in-flight batch."""
        with self._condition:
            self._closed = True
            for ticket in self._pending:
                ticket.cancel()
            self._pending.clear()
            self._condition.notify()

    def _take(self):
        with self._condition:
            # The rank control channel times out if the output rank stays silent.
            timeout = 10.0
            if self._prefix and self._prefix.retained:
                timeout = min(timeout, max(0.0, self._prefix.expires - monotonic()))
            self._condition.wait_for(
                lambda: self._closed or self._pending, timeout=timeout
            )
            if self._closed:
                return None
            pending = [r for r in self._pending if not r._closed]
            batch, self._pending, passes = self._session._select_batch(pending)
            for request in self._pending:
                request._passed = passes[request]
            return batch

    def _dispatch(self, batch):
        rows = [
            dict(
                request_id=t.request_id,
                interactive=t._interactive,
                max_tokens=t._limit,
                prompt_tokens=len(t._prompt),
                completion_tokens=0,
            )
            for t in batch
        ]
        started = perf_counter()
        for ticket in batch:
            ticket._on_token = self._on_token
        prefix, hit = self._prefix.choose(batch) if self._prefix else (0, 0)
        for row in rows:
            row.update(cached_tokens=hit, pin_tokens=prefix)
        completed = False
        if self._on_start:
            self._on_start(rows)
        try:
            if self._admit:
                total = sum(row["prompt_tokens"] for row in rows)
                if hit:
                    self._admit(total, cached_tokens=hit)
                else:
                    self._admit(total)
            results = self._session._run_batch(batch, batch[0]._limit, prefix)
            completed = True
        except (PrefillMemoryExceededError, NanoAdmissionError) as exc:
            for ticket, row in zip(batch, rows, strict=True):
                ticket._close(MemoryError("Insufficient memory for Nano request"))
                row["error"] = "admission"
                row["guard"] = type(exc).__name__
        except BaseException:
            for row in rows:
                row["error"] = "aborted"
            raise
        else:
            for result, row in zip(results, rows, strict=True):
                row.update(
                    completion_tokens=len(result.tokens),
                    first_s=result.first - started,
                    finished_s=result.finished - started,
                    reused=result.reused,
                    proposed=result.proposed,
                    accepted=result.accepted,
                    discarded=result.discarded,
                )
                if self._session.output and (
                    self._session.cache_only or self._session.reuse_first
                ):
                    row.update(
                        cache_only_rows=result.cache_only_rows,
                        reused_first_rows=result.reused_first_rows,
                    )
        finally:
            if self._prefix:
                self._prefix.finish(completed, rows)
            elif self._session.head is not None:
                self._session.head.reset()
            if self._on_batch:
                self._on_batch(rows)

    def run(self, share_object: Callable) -> None:
        """Dispatch on both ranks through the MLX-LM request broadcast."""
        batch = []
        try:
            while True:
                if self._session.output:
                    batch = self._take()
                    if batch is None:
                        share_object(())
                        return
                    share_object(
                        tuple(
                            (t._prompt, t._interactive, t.request_id, t._limit)
                            for t in batch
                        )
                        or None
                    )
                else:
                    packet = share_object(None)
                    if packet is None:
                        if self._prefix:
                            self._prefix.idle()
                        continue
                    if not packet:
                        return
                    batch = [NanoRequest(*args) for args in packet]
                if batch:
                    self._dispatch(batch)
                    batch = []
                elif self._prefix:
                    self._prefix.idle()
        finally:
            if batch:
                for ticket in batch:
                    ticket.cancel()
            if self._prefix:
                self._prefix.discard()
            self.close()
