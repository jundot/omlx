# SPDX-License-Identifier: Apache-2.0
"""Verify depth for a block drafter from shared costs and acceptance rates."""

from __future__ import annotations

import math
import os
import time
from collections import deque

import mlx.core as mx

from ...patches.mlx_lm_mtp import batch_generator as bg

VALID_CONF_MODES = ("per_step", "cumulative")
VALID_CONF_SOURCES = ("top16", "full_lse")
VALID_CONF_BATCH_AGGS = ("mean", "max", "min")
VALID_CONF_SYNC_MODES = ("sync", "zero_sync")


class AcceptanceRates:
    """Acceptance rate per position, apart after a block accepted in full."""

    LABELS = 512
    PRIOR_LABELS = 8.0

    def __init__(self, positions: int, after_reject: tuple, after_full: tuple):
        self.positions = int(positions)
        self._prior = {}
        self._labels = {}
        self._accepted = {}
        for full, rates in ((False, after_reject), (True, after_full)):
            for j in range(self.positions):
                key = (full, j)
                self._prior[key] = rates[min(j, len(rates) - 1)]
                self._labels[key] = deque(maxlen=self.LABELS)
                self._accepted[key] = 0

    def _key(self, position: int, full: bool) -> tuple:
        return bool(full), min(int(position), self.positions - 1)

    def rate(self, position: int, full: bool) -> float:
        key = self._key(position, full)
        labels = self._labels[key]
        return (self._accepted[key] + self.PRIOR_LABELS * self._prior[key]) / (
            len(labels) + self.PRIOR_LABELS
        )

    def add(self, position: int, full: bool, accepted: bool) -> None:
        key = self._key(position, full)
        labels = self._labels[key]
        if len(labels) == labels.maxlen:
            self._accepted[key] -= labels[0]
        labels.append(1 if accepted else 0)
        self._accepted[key] += labels[-1]


class CostTable:
    """Cycle time per verify depth over one context range."""

    def __init__(self, costs: dict | None = None, rollback: float = 0.0):
        self.clean: dict[int, float] = dict(costs or {})
        self.after_reject: dict[int, float] = {}
        self.counts: dict[tuple, int] = {}
        self.samples: dict[int, int] = {}
        self.measured_at: dict[int, float] = {}
        self.rollback = rollback

    @property
    def costs(self) -> dict:
        """Each measured depth's time without the rollback a rejection adds."""
        rollback = max(0.0, self.rollback)
        costs = {}
        for d in set(self.clean) | set(self.after_reject):
            clean = self.counts.get((d, False), 0) if d in self.clean else 0
            rejected = self.counts.get((d, True), 0) if d in self.after_reject else 0
            total = clean + rejected
            if not total:
                costs[d] = self.clean.get(d, self.after_reject.get(d, 0.0) - rollback)
                continue
            costs[d] = (
                clean * self.clean.get(d, 0.0)
                + rejected * (self.after_reject.get(d, 0.0) - rollback)
            ) / total
        return costs


class DepthStats:
    """Costs and acceptance one drafter's requests share."""

    RATES = ((0.72, 0.7, 0.69, 0.75), (0.91, 0.86, 0.82))
    CONTEXT_STEP = 4096
    CONTEXT_RANGES = 4

    def __init__(self, positions: int):
        self.positions = int(positions)
        self.tables: dict[int, CostTable] = {}
        self.clock_ms = 0.0
        self.acceptance = AcceptanceRates(self.positions, *self.RATES)

    def table(self, context: int) -> CostTable:
        """The cost table of ``context``'s range; each range is 4x wider."""
        index = 0
        while (
            index < self.CONTEXT_RANGES - 1
            and context >= self.CONTEXT_STEP * 4**index
        ):
            index += 1
        table = self.tables.get(index)
        if table is None:
            near = min(self.tables, key=lambda k: abs(k - index), default=None)
            table = (
                CostTable()
                if near is None
                else CostTable(self.tables[near].costs, self.tables[near].rollback)
            )
            self.tables[index] = table
        return table


class DraftDepthController:
    """Lightning MTP depth controller for a block drafter's greedy requests.

    Per-depth cycle times and per-position acceptance rates are shared by the
    drafter's requests, so a request does not sweep every depth; a depth is
    probed only while it could still win or its estimate has gone stale.
    """

    TAU_MS = bg._DepthController.TAU_MS
    SPIKE_RATIO = bg._DepthController.SPIKE_RATIO
    SPIKE_DAMP = bg._DepthController.SPIKE_DAMP
    ROW_COST = 0.15
    SETTLE_CYCLES = 16
    MIN_SAMPLES = 3
    PROBE_GAP = 8
    STALE_MS = 4000.0
    PROBE_WEIGHT = 0.5
    ROLLBACK_RATE = 0.02
    REQUEST_PRIOR = 8.0
    REQUEST_MEMORY = 0.97
    EXIT_MARGIN = bg._DepthController.EXIT_MARGIN
    EXIT_STREAK = bg._DepthController.EXIT_STREAK
    EXIT_CONFIRM = bg._DepthController.EXIT_CONFIRM

    def __init__(
        self,
        stats: DepthStats,
        max_depth: int,
        *,
        context: int = 0,
        exit_margin=None,
    ):
        if exit_margin:
            self.EXIT_MARGIN = min(bg._STD_TAX_MAX, max(1.0, float(exit_margin)))
        self.stats = stats
        self.max_depth = max(1, min(int(max_depth), stats.positions))
        self.rates = stats.acceptance
        self.started_ts = time.monotonic()
        self.cycles = 0
        self.exit_streak = 0
        self._streak_spec = 0
        self._warmup: list = [self.max_depth]
        self._plan: list = []
        self._last_probe = 0
        self._last_used = -1
        self._rejected = False
        self._rejecting = False
        self.context = int(context)
        self.table = stats.table(self.context)
        self.after_full = False
        self._own: dict[tuple, list] = {}
        self.cur = self._best()

    @property
    def t(self) -> dict:
        return dict(self.table.costs)

    def note_block(self, state, k: int, accepted, emitted: int) -> None:
        """Label the verified rows and the first unverified one."""
        self.context += 1 + (int(k) if accepted is None else accepted)
        self.table = self.stats.table(self.context)
        drafts = getattr(state, "block_drafts", None)
        full = False
        if drafts is not None and accepted is not None:
            tokens = drafts.tolist()
            k = min(int(k), len(tokens))
            for j in range(min(k, accepted + 1, self.max_depth)):
                self._label(j, j < accepted)
            if accepted == k < len(tokens):
                full = tokens[k] == emitted
                if k < self.max_depth:
                    self._label(k, full)
        self.after_full = full
        self._rejecting = accepted is not None and accepted < int(k)

    def _label(self, position: int, accepted: bool) -> None:
        own = self._own.setdefault((self.after_full, position), [0.0, 0.0])
        own[0] = own[0] * self.REQUEST_MEMORY + (1.0 if accepted else 0.0)
        own[1] = own[1] * self.REQUEST_MEMORY + 1.0
        self.rates.add(position, self.after_full, accepted)

    def _chance(self, position: int) -> float:
        shared = self.rates.rate(position, self.after_full)
        accepted, seen = self._own.get((self.after_full, position), (0.0, 0.0))
        return (accepted + self.REQUEST_PRIOR * shared) / (seen + self.REQUEST_PRIOR)

    def observe(self, used: int, accepted: int, cycle_ms: float, time_sample: bool = True) -> None:
        self.cycles += 1
        used = max(0, min(int(used), self.max_depth))
        if time_sample:
            self._measure(used, max(0.0, float(cycle_ms)))
        self._rejected = self._rejecting
        if self._losing():
            self.exit_streak += 1
            if used > 0 and time_sample:
                self._streak_spec += 1
        else:
            self.exit_streak = 0
            self._streak_spec = 0
        if self._plan:
            self._plan.pop(0)
            if self._plan:
                self.cur = self._plan[0]
                return
            self._last_probe = self.cycles
        self.cur = self._best()
        if (
            self.cycles >= self.SETTLE_CYCLES
            and self.cycles - self._last_probe >= self.PROBE_GAP
        ):
            self._plan = self._probe_plan()
            if self._plan:
                self.cur = self._plan[0]
        if not self._plan and self.cycles >= self.SETTLE_CYCLES:
            self._warmup = []

    def _probe_plan(self) -> list:
        table = self.table
        unmeasured = [d for d in range(self.max_depth, 0, -1) if not table.samples.get(d)]
        plain = table.samples.get(0, 0)
        if unmeasured or not plain:
            plan = unmeasured[:1] + [d for d in unmeasured for _ in range(2)]
            return plan + [0] * (0 if plain >= 2 else 3 - plain)
        costs = table.costs
        shallower = list(range(self.cur - 1, 0, -1))
        candidates = shallower + [d for d in self._plausible() if d > self.cur or not d]
        stale = [
            d
            for d in candidates
            if table.samples.get(d, 0) < self.MIN_SAMPLES
            or self.stats.clock_ms - table.measured_at.get(d, -math.inf) > self.STALE_MS
            or (d < self.cur and costs.get(d, 0.0) > costs.get(self.cur, math.inf))
        ]
        if not stale:
            return []
        d = stale[0]
        return [d] * (3 if d > self._last_used + 1 else 2)

    def _plausible(self) -> list:
        expected, costs = self._expected(), self._costs()
        best = max(expected[d] / costs[d] for d in range(1, self.max_depth + 1))
        floor = [min(costs[1], costs[0]) if self.table.samples.get(0) else costs[1]]
        for d in range(2, self.max_depth + 1):
            floor.append(min(costs[d], max(costs[1:d])))
        hopes = {
            d: expected[d] / max(1e-6, floor[d - 1])
            for d in range(1, self.max_depth + 1)
        }
        depths = sorted((d for d in hopes if hopes[d] >= best), key=hopes.get, reverse=True)
        return depths + [0]

    def _measure(self, depth: int, ms: float) -> None:
        table = self.table
        self.stats.clock_ms += ms
        steady, self._last_used = depth == self._last_used, depth
        if not steady:
            return
        count = table.samples.get(depth, 0)
        table.samples[depth] = count + 1
        table.measured_at[depth] = self.stats.clock_ms
        book = table.after_reject if self._rejected else table.clean
        key = (depth, self._rejected)
        seen = table.counts.get(key, 0)
        table.counts[key] = seen + 1
        if not seen or depth not in book:
            book[depth] = ms
        else:
            rate = max(1.0 - math.exp(-ms / self.TAU_MS), 1.0 / (seen + 1))
            if self._plan:
                rate = max(rate, self.PROBE_WEIGHT)
            if ms > self.SPIKE_RATIO * book[depth]:
                rate *= self.SPIKE_DAMP
            book[depth] += rate * (ms - book[depth])
        if depth in table.clean and depth in table.after_reject:
            gap = table.after_reject[depth] - table.clean[depth]
            table.rollback += self.ROLLBACK_RATE * (gap - table.rollback)

    def _cost(self, depth: int, costs: dict) -> float:
        if depth in costs:
            return costs[depth]
        known = sorted(d for d in costs if d > 0)
        if depth == 0:
            return min((costs[d] for d in known), default=1.0)
        lower = [d for d in known if d < depth]
        upper = [d for d in known if d > depth]
        if lower and upper:
            lo, hi = lower[-1], upper[0]
            return costs[lo] + (costs[hi] - costs[lo]) * (depth - lo) / (hi - lo)
        side = lower[-2:] if lower else upper[:2]
        if len(side) == 2 and costs[side[1]] > costs[side[0]]:
            slope = (costs[side[1]] - costs[side[0]]) / (side[1] - side[0])
        elif side:
            slope = self.ROW_COST * costs[side[0]]
        else:
            return 1.0 + self.ROW_COST * (depth - 1)
        ref = side[-1] if lower else side[0]
        return max(1e-3, costs[ref] + slope * (depth - ref))

    def _expected(self) -> list:
        expected = [1.0]
        run = 1.0
        for j in range(self.max_depth):
            run *= self._chance(j)
            expected.append(expected[-1] + run)
        return expected

    def _costs(self) -> list:
        costs = self.table.costs
        return [max(1e-6, self._cost(d, costs)) for d in range(self.max_depth + 1)]

    def _scores(self) -> list:
        costs = self._costs()
        rollback = max(0.0, self.table.rollback)
        scores = [1.0 / costs[0]]
        expected = run = 1.0
        for j in range(self.max_depth):
            run *= self._chance(j)
            expected += run
            scores.append(expected / (costs[j + 1] + rollback * (1.0 - run)))
        return scores

    def _best(self) -> int:
        scores = self._scores()
        return max(range(1, self.max_depth + 1), key=scores.__getitem__)

    def _losing(self) -> bool:
        if not self.table.samples.get(0):
            return False
        scores = self._scores()
        return max(scores[1:]) < scores[0] * self.EXIT_MARGIN

    def should_exit(self) -> bool:
        return (
            not self._warmup
            and self.exit_streak >= self.EXIT_STREAK
            and self._streak_spec >= self.EXIT_CONFIRM
        )


def resolve_min_conf(explicit: float | None = None) -> float:
    """Resolve per-step draft confidence threshold (0.0 disables truncation)."""
    if explicit is not None:
        if isinstance(explicit, bool) or not isinstance(explicit, (int, float)):
            raise ValueError(
                f"dflash_min_conf must be a float in [0, 1], got {explicit!r}"
            )
        value = float(explicit)
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"dflash_min_conf must be in [0, 1], got {value!r}")
        return value
    raw = os.environ.get("OMLX_DFLASH_MIN_CONF", "").strip()
    if not raw:
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        return 0.0
    return value if 0.0 < value <= 1.0 else 0.0


def _resolve_enum_opt(
    explicit: str | None, env_var: str, valid: tuple[str, ...], default: str, field: str
) -> str:
    if explicit is not None:
        val = explicit.strip().lower()
        if val not in valid:
            raise ValueError(f"{field} must be one of {valid}, got {explicit!r}")
        return val
    raw = os.environ.get(env_var, "").strip().lower()
    return raw if raw in valid else default


def resolve_conf_mode(explicit: str | None = None) -> str:
    return _resolve_enum_opt(
        explicit, "OMLX_DFLASH_CONF_MODE", VALID_CONF_MODES, "per_step", "dflash_conf_mode"
    )


def resolve_conf_source(explicit: str | None = None) -> str:
    return _resolve_enum_opt(
        explicit,
        "OMLX_DFLASH_CONF_SOURCE",
        VALID_CONF_SOURCES,
        "top16",
        "dflash_conf_source",
    )


def resolve_conf_batch_agg(explicit: str | None = None) -> str:
    return _resolve_enum_opt(
        explicit,
        "OMLX_DFLASH_CONF_BATCH_AGG",
        VALID_CONF_BATCH_AGGS,
        "mean",
        "dflash_conf_batch_agg",
    )


def resolve_conf_sync_mode(explicit: str | None = None) -> str:
    return _resolve_enum_opt(
        explicit,
        "OMLX_DFLASH_CONF_SYNC_MODE",
        VALID_CONF_SYNC_MODES,
        "sync",
        "dflash_conf_sync_mode",
    )


def resolve_conf_batch_ladder(
    explicit: str | tuple[int, ...] | list[int] | None = None,
) -> tuple[int, ...]:
    """Resolve discrete verified-depth ladder for multi-row batches (empty = disabled)."""
    if explicit is None:
        raw = os.environ.get("OMLX_DFLASH_CONF_BATCH_LADDER", "").strip()
        if not raw:
            return ()
        tokens = [part.strip() for part in raw.split(",") if part.strip()]
    elif isinstance(explicit, str):
        raw = explicit.strip()
        if not raw:
            return ()
        tokens = [part.strip() for part in raw.split(",") if part.strip()]
    else:
        tokens = list(explicit)
    ladder: set[int] = set()
    for tok in tokens:
        if isinstance(tok, bool):
            raise ValueError(f"dflash_conf_batch_ladder entries must be positive ints, got {tok!r}")
        try:
            val = int(tok)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid dflash_conf_batch_ladder entry {tok!r}") from exc
        if val <= 0:
            raise ValueError(f"dflash_conf_batch_ladder entries must be > 0, got {val!r}")
        ladder.add(val)
    return tuple(sorted(ladder))


def snap_conf_depth_to_ladder(
    depth: int,
    ladder: tuple[int, ...],
    *,
    floor: int = 1,
    cap: int | None = None,
) -> int:
    """Snap ``depth`` in log2(k + 1) space to a configured NAX-aligned depth ladder."""
    d = max(int(floor), int(depth))
    if cap is not None:
        d = min(d, int(cap))
    if not ladder:
        return d
    valid = [r for r in ladder if r >= floor and (cap is None or r <= cap)]
    if not valid:
        return d
    target = math.log2(d + 1)
    return min(valid, key=lambda r: (abs(math.log2(r + 1) - target), r))


def gpu_confidence_prefix_length(
    confs_2d: mx.array,
    *,
    min_conf: float,
    mode: str = "per_step",
    batch_agg: str = "mean",
    min_drafts: int = 0,
) -> mx.array:
    """Compute kept prefix length purely on GPU as an ``int32`` ``(1,)`` scalar."""
    if mode not in VALID_CONF_MODES:
        raise ValueError(f"unknown confidence mode {mode!r}")
    if batch_agg not in VALID_CONF_BATCH_AGGS:
        raise ValueError(f"unknown confidence batch_agg {batch_agg!r}")
    arr = confs_2d.reshape(1, -1) if confs_2d.ndim == 1 else confs_2d
    batch, length = arr.shape
    if length == 0 or min_conf <= 0.0:
        return mx.array([length], dtype=mx.int32)
    clean = mx.where(mx.isfinite(arr), arr.astype(mx.float32), 0.0)
    p = mx.clip(clean, 0.0, 1.0)
    scores = mx.cumprod(p, axis=1) if mode == "cumulative" else p
    if batch == 1:
        agg = scores[0]
    elif batch_agg == "mean":
        agg = mx.mean(scores, axis=0)
    elif batch_agg == "max":
        agg = mx.max(scores, axis=0)
    else:
        agg = mx.min(scores, axis=0)
    passed = (agg >= float(min_conf)).astype(mx.int32)
    keep = mx.sum(mx.cumprod(passed)).astype(mx.int32)
    floor = max(0, min(int(min_drafts), length))
    if floor > 0:
        keep = mx.maximum(keep, mx.array(floor, dtype=mx.int32))
    return keep.reshape(1)


def extract_draft_confidences(tokens: mx.array, accept_lps) -> mx.array | None:
    """Extract per-position proposal probabilities from sampled draft log-q."""
    if not accept_lps:
        return None
    tokens_1d = tokens.reshape(-1).astype(mx.int32)
    n = int(tokens_1d.shape[0])
    if n == 0:
        return mx.zeros((0,), dtype=mx.float32)
    if isinstance(accept_lps, bg.SparseDraftQ):
        ids = accept_lps.ids[:n]
        logq = accept_lps.logq[:n]
        hit = ids == tokens_1d[:, None]
        chosen_lq = mx.where(
            mx.any(hit, axis=-1),
            mx.sum(mx.where(hit, logq, 0.0), axis=-1),
            -float("inf"),
        )
        return mx.exp(chosen_lq.astype(mx.float32))
    q_rows = mx.stack(list(accept_lps)[:n])
    chosen_lq = mx.take_along_axis(q_rows, tokens_1d[:, None], axis=-1).squeeze(-1)
    return mx.exp(chosen_lq.astype(mx.float32))
