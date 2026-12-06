# SPDX-License-Identifier: Apache-2.0
"""Verify depth for a block drafter from shared costs and acceptance rates."""

from __future__ import annotations

import math
import time
from collections import deque

from ...patches.mlx_lm_mtp import batch_generator as bg


class AcceptanceRates:
    """Rate at which the target accepts a draft row whose earlier rows it accepted.

    Rows are told apart by position and by whether the block before them was
    accepted through its first unverified row. Each rate counts its newest
    labels on top of a prior worth a few labels.
    """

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

    @property
    def count(self) -> int:
        return sum(len(labels) for labels in self._labels.values())


class CostTable:
    """Cycle time of each verify depth over one context range, plus the extra
    time a cycle pays after its predecessor rejected a row."""

    def __init__(self, costs: dict | None = None, rollback: float = 0.0):
        self.clean: dict[int, float] = dict(costs or {})
        self.after_reject: dict[int, float] = {}
        self.counts: dict[tuple, int] = {}
        self.samples: dict[int, int] = {}
        self.measured_at: dict[int, float] = {}
        self.rollback = rollback

    @property
    def costs(self) -> dict:
        """Each measured depth's time without a rollback in it, weighing the
        cycles after a clean block and after a rejection by their counts."""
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
        self.tables: dict[tuple, CostTable] = {}
        self.clock_ms = 0.0
        self.acceptance = AcceptanceRates(self.positions, *self.RATES)

    def table(self, context: int, batched: bool = False) -> CostTable:
        """The cost table of ``context``'s range: each range is 4x wider.

        A verify shared by several requests prices its rows differently, so
        it keeps its own.
        """
        index = 0
        while (
            index < self.CONTEXT_RANGES - 1
            and context >= self.CONTEXT_STEP * 4**index
        ):
            index += 1
        key = (bool(batched), index)
        table = self.tables.get(key)
        if table is None:
            near = min(
                (k for k in self.tables if k[0] == key[0]),
                key=lambda k: abs(k[1] - index),
                default=None,
            )
            table = (
                CostTable()
                if near is None
                else CostTable(self.tables[near].costs, self.tables[near].rollback)
            )
            self.tables[key] = table
        return table


class DraftDepthController:
    """Lightning MTP depth controller for a block drafter's greedy requests.

    Each depth's cycle time is shared by the drafter's requests in one
    context range, so a request starts from what earlier requests measured
    instead of sweeping every depth. Once a request settles, depths its
    range never measured are swept from the deepest down, so every block
    already holds the rows its verify needs. Later a shallower depth, or a
    deeper one that could still win at the cost of a shallower one, is
    probed while it has fewer than three samples, has gone unmeasured for
    a while, or is shallower than the current depth yet priced above it.
    A sample counts only when the depth repeats: the cycle after a switch
    still drafts and rolls back for the old depth. A cycle after a
    rejection pays a rollback, which is learned apart and charged to the
    depth by its chance of a rejection. Probe samples replace half of the
    old estimate, so one slow cycle cannot price a depth out for good.

    A row's acceptance chance is a shared rate per position, split by
    whether the target accepted the last block through its first unverified
    row. A request weighs its own recent labels per position against that
    shared rate, so the content at hand sets how deep its rows hold. The
    unverified row is drafted for its free label.
    """

    TAU_MS = 400.0
    SPIKE_RATIO = 2.0
    SPIKE_DAMP = 0.25
    ROW_COST = 0.15
    SETTLE_CYCLES = 16
    MIN_SAMPLES = 3
    PROBE_GAP = 8
    STALE_MS = 4000.0
    PROBE_WEIGHT = 0.5
    ROLLBACK_RATE = 0.02
    REQUEST_PRIOR = 8.0
    REQUEST_MEMORY = 0.97
    EXIT_MARGIN = 1.15
    EXIT_STREAK = 16
    EXIT_CONFIRM = 16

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
        self._warmup: list = []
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

    def note_block(self, state, k: int, accepted, emitted: int, batched: bool = False) -> None:
        """Label the verified rows and the first unverified one."""
        self.context += 1 + (int(k) if accepted is None else accepted)
        self.table = self.stats.table(self.context, batched)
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
            self.exit_streak >= self.EXIT_STREAK
            and self._streak_spec >= self.EXIT_CONFIRM
        )

    def describe(self) -> str:
        costs = ", ".join(
            f"{d}:{c:.2f}/{self.table.samples.get(d, 0)}"
            for d, c in sorted(self.table.costs.items())
        )
        return (
            f"cur={self.cur} cycles={self.cycles} context={self.context} "
            f"cost_ms={{{costs}}} labels={self.rates.count} "
            f"after_full={self.after_full} "
            f"exit_streak={self.exit_streak}"
        )
