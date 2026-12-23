# SPDX-License-Identifier: Apache-2.0
"""A connected helper as the scheduler sees it.

The scheduler starts one job per accelerated request and takes one chunk per
grid step. Jobs whose request disappeared from the scheduler (abort, failure,
retry) are cancelled on the next step, so they never hold the helper's queue.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import wire
from .adapter import StageAdapter
from .client import Chunk, HelperClient, HelperJob

logger = logging.getLogger(__name__)

# Shorter prompts finish locally before the first chunk would come back.
MIN_TOKENS = 2048
# Short chunks (tails, block slivers) are dominated by fixed costs.
_OBSERVE_TOKENS = 1024
_EWMA = 0.5
# Until a prompt has been timed on this Mac alone, a split predicted to save
# less than this share of the time alone leaves one prompt here to time it.
_TIME_ALONE_BELOW = 0.1
_GROUPS = (1, 2, 4, 8)
GROUP_TOKENS = 16384
_WAITING_BYTES = 2 << 30
LONG_PROMPT_TOKENS = 1 << 17
_LONG_PROMPT = [2048] * (LONG_PROMPT_TOKENS // 2048)


def sent_bytes(token_bytes: dict[int, float], k: int) -> float:
    """Bytes per prompt token that a split at ``k`` sends, from the measured
    ``HelperClient.token_bytes``; 0 without any. A layer no job has used yet
    counts as an average one."""
    known = [size for layer, size in token_bytes.items() if layer >= 0]
    typical = sum(known) / len(known) if known else 0.0
    state = sum(token_bytes.get(layer, typical) for layer in range(k))
    return token_bytes.get(-1, 0.0) + state


def _blend(old: float | None, new: float) -> float:
    return new if old is None else _EWMA * new + (1 - _EWMA) * old


@dataclass
class HelperPrefill:
    """One request's progress through its helper job."""

    session: PrefillHelperSession
    job: HelperJob
    grid: list[int]
    layers: int
    # Block drafter layers and the first job row its window keeps.
    capture: tuple[list[int], int] | None = None
    index: int = 0
    chunk: Chunk | None = None

    def next_size(self) -> int:
        return self.grid[self.index] if self.index < len(self.grid) else 0


@dataclass
class PrefillHelperSession:
    """``layers`` is how many the helper holds; each job uses the first
    ``pick_layers()`` of them. Without a fixed choice the split follows the
    measured seconds per unit of work on each Mac (``work`` per layer)."""

    client: HelperClient
    adapter: StageAdapter
    lm: Any
    layers: int
    name: str
    work: list[float]
    fixed_layers: int | None = None
    min_tokens: int = MIN_TOKENS
    last_error: str | None = None
    last_prompt: dict[str, Any] | None = None
    unit_helper: float | None = None
    unit_host: float | None = None
    # Seconds per token a split adds on this Mac besides its layers: taking
    # in the helper's state and finishing the chunk.
    unit_extra: float | None = None
    # A prompt on this Mac alone over its estimate from the split's timings,
    # which assume ``work`` is right for the layers the helper takes.
    alone_ratio: float | None = None
    streamed: list[int] = field(default_factory=list)
    read_bps: float | None = None
    prompts: deque[list[int]] = field(default_factory=lambda: deque(maxlen=256))
    new_prompt: bool = False
    _saved: dict[int, tuple[float, float]] = field(default_factory=dict)
    _jobs: dict[str, HelperJob] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        hello = self.client.info
        seconds, tokens = hello.get("warm_seconds"), hello.get("warm_tokens")
        if seconds and tokens and self.unit_helper is None:
            self.unit_helper = seconds / (self._work(0, self.layers) * tokens)

    def _work(self, start: int, end: int) -> float:
        return max(sum(self.work[start:end]), 1e-6)

    def _link_seconds(self, k: int) -> float:
        """Seconds per token the link needs to carry a split at ``k``; 0 until
        a chunk measured it."""
        rate = getattr(self.client, "link_bps", None)
        return self._sent_bytes(k) / rate if rate else 0.0

    def _sent_bytes(self, k: int) -> float:
        return sent_bytes(getattr(self.client, "token_bytes", None) or {}, k)

    def _fastest_group(
        self, k: int, grid: list[int], helper: float, streamed: list[int]
    ) -> tuple[float, int]:
        compute, link = helper * self._work(0, k), self._link_seconds(k)
        rest = (self.unit_host or 0.0) * self._work(k, len(self.work))
        read = sum(streamed[:k]) / self.read_bps if self.read_bps else 0.0
        steady = sum(grid) * max(compute, rest + (self.unit_extra or 0.0), link)
        most, chunk, sent = 1.0, max(grid), self._sent_bytes(k)
        if read and sent:
            waiting = _WAITING_BYTES / (chunk * sent)
            most = min(GROUP_TOKENS / chunk, (waiting - wire.WINDOW) / 2)

        def seconds(group: int) -> float:
            first = max(sum(grid[:group]) * compute, read) + grid[0] * link
            return first + max(steady, -(-len(grid) // group) * read)

        return min((seconds(g), g) for g in _GROUPS if g <= max(1, most))

    @property
    def idle_after_prompt(self) -> bool:
        """Whether prompts came since the last ``better_plan`` and none runs."""
        return self.alive and self.new_prompt and not self.client.job_count()

    def better_plan(self, plans: list[list[int]]) -> list[int] | None:
        """Of ``plans``, the bytes each layer reads per group of chunks, the one
        that would have saved the most time on the prompts since it was last
        behind; None until that is a tenth of their time and pays for a start."""
        helper = self.unit_helper
        if not plans or None in (helper, self.unit_host) or not self.read_bps:
            return None

        def seconds(plan: list[int], grid: list[int]) -> float:
            layers = range(1, len(plan) + 1)
            return min(self._fastest_group(k, grid, helper, plan)[0] for k in layers)

        while self.prompts:
            grid = self.prompts.popleft()
            now = seconds(self.streamed, grid)
            for plan in plans:
                saved, spent = self._saved.get(len(plan), (0.0, 0.0))
                saved += now - seconds(plan, grid)
                ahead = (saved, spent + now) if saved > 0 else (0.0, 0.0)
                self._saved[len(plan)] = ahead
        best = max(plans, key=lambda plan: self._saved.get(len(plan), (0.0, 0.0)))
        saved, spent = self._saved.get(len(best), (0.0, 0.0))
        worth = max(spent / 10, self.client.info.get("start_seconds", 0.0))
        return best if saved > worth else None

    def pick_layers(self, grid: list[int] | None = None) -> int:
        """Layers the next job uses; 0 leaves the prompt on this Mac because the
        link or the helper's disk is too slow. A helper that timed slow keeps a
        job, so its next chunks can correct the estimate.

        ``grid`` is the prompt's chunk sizes, by default those of a long
        prompt. The choice also counts the wait for the first chunk, during
        which this Mac is idle.
        """
        if self.fixed_layers:
            return min(self.fixed_layers, self.layers)
        helper, host = self.unit_helper, self.unit_host
        if helper is None or host is None:
            # Until both Macs are timed the helper, usually the faster Mac,
            # takes all it holds; its first chunk times both.
            return self.layers
        grid = grid or _LONG_PROMPT

        def seconds(k: int, compute: float) -> float:
            return self._fastest_group(k, grid, compute, self.streamed)[0]

        best = min(range(1, self.layers + 1), key=lambda k: seconds(k, helper))
        alone = sum(grid) * host * self._work(0, len(self.work))
        if self.alone_ratio is None:
            alone *= 1 - _TIME_ALONE_BELOW
        else:
            alone *= self.alone_ratio
        return 0 if seconds(best, 0.0) > alone else best

    def observe(
        self,
        layers: int,
        tokens: int,
        helper_s: float,
        host_s: float,
        extra_s: float = 0.0,
    ) -> None:
        """Fold one chunk's timings into the per-unit estimates. ``host_s`` is
        this Mac's layers, ``extra_s`` the rest of its work on the chunk."""
        if tokens < _OBSERVE_TOKENS:
            return
        helper = helper_s / (self._work(0, layers) * tokens)
        host = host_s / (self._work(layers, len(self.work)) * tokens)
        self.unit_helper = _blend(self.unit_helper, helper)
        self.unit_host = _blend(self.unit_host, host)
        self.unit_extra = _blend(self.unit_extra, extra_s / tokens)

    def observe_alone(self, tokens: int, seconds: float) -> None:
        """Fold a prompt this Mac prefilled alone into its estimate."""
        if tokens < _OBSERVE_TOKENS or self.unit_host is None:
            return
        estimate = tokens * self.unit_host * self._work(0, len(self.work))
        self.alone_ratio = _blend(self.alone_ratio, seconds / estimate)

    @property
    def alive(self) -> bool:
        return self.client.alive

    def accepts(self, tokens: int) -> bool:
        return self.alive and tokens >= self.min_tokens

    def start(
        self,
        request_id: str,
        tokens: np.ndarray,
        grid: list[int],
        cache: list | None,
        capture: tuple[list[int], int] | None = None,
    ) -> HelperPrefill | None:
        """Queue a job; ``cache`` holds a restored prefix (None without one).

        ``capture`` names a block drafter's layers and the first job row of
        its window; the helper returns the ones it runs.
        """
        with self._lock:
            stale = self._jobs.pop(request_id, None)
        if stale is not None:
            # A retried request must not leave its old job holding the queue.
            stale.cancel()
        self.new_prompt = False
        layers = self.pick_layers(grid)
        if not layers:
            # Every split is slower than this Mac alone (a slow link).
            self._note(grid)
            return None
        wanted = None
        if capture is not None:
            below = [i for i in capture[0] if i < layers]
            wanted = {"layers": below, "from": int(capture[1])} if below else None
        try:
            prefix = self.adapter.prefix_state(cache, layers) if cache else None
            feed = self.adapter.job_feed(self.lm, cache, tokens, grid, layers)
            helper = self.unit_helper or 0.0
            _, g = self._fastest_group(layers, grid, helper, self.streamed)
            job = self.client.submit(
                tokens, grid, prefix, layers=layers, feed=feed, capture=wanted, group=g
            )
        except Exception as error:  # the request prefills here instead
            logger.warning("Prefill helper %s did not take a job: %s", self.name, error)
            self.note_failure(str(error))
            return None
        with self._lock:
            self._jobs[request_id] = job
        self._note(grid)
        return HelperPrefill(self, job, list(grid), layers, capture)

    def _note(self, grid: list[int]) -> None:
        self.prompts.append(grid)
        self.new_prompt = True

    def finish(self, request_id: str, tokens: int, seconds: float) -> None:
        with self._lock:
            self._jobs.pop(request_id, None)
        self.last_prompt = {
            "tokens": tokens,
            "seconds": seconds,
            "at": time.time(),
        }

    def drop(self, request_id: str, reason: str) -> None:
        with self._lock:
            job = self._jobs.pop(request_id, None)
        if job is not None:
            job.cancel()
        logger.warning(
            "Prefill helper %s left request %s to this Mac: %s",
            self.name,
            request_id,
            reason,
        )
        self.note_failure(reason)

    def sync(self, live_request_ids: Iterable[str]) -> None:
        """Cancel jobs whose request the scheduler no longer prefills."""
        live = set(live_request_ids)
        with self._lock:
            gone = [rid for rid in self._jobs if rid not in live]
            jobs = [self._jobs.pop(rid) for rid in gone]
        for job in jobs:
            job.cancel()

    def note_failure(self, reason: str) -> None:
        self.last_error = reason

    def close(self) -> None:
        self.client.close()
