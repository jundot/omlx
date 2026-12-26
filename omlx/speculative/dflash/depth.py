# SPDX-License-Identifier: Apache-2.0
"""Verify depth for a block drafter from shared costs and acceptance rates."""

from __future__ import annotations

import math
import time
from collections import deque

import mlx.core as mx

from ...patches.mlx_lm_mtp import batch_generator as bg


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

    @classmethod
    def context_range(cls, context: int) -> int:
        """Index of ``context``'s range; each range is 4x wider."""
        index = 0
        while index < cls.CONTEXT_RANGES - 1 and context >= cls.CONTEXT_STEP * 4**index:
            index += 1
        return index

    def table(self, context: int) -> CostTable:
        """The cost table of ``context``'s range."""
        index = self.context_range(context)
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

    def observe(
        self, used: int, accepted: int, cycle_ms: float, time_sample: bool = True
    ) -> None:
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
        unmeasured = [
            d for d in range(self.max_depth, 0, -1) if not table.samples.get(d)
        ]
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
        depths = sorted(
            (d for d in hopes if hopes[d] >= best), key=hopes.get, reverse=True
        )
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


class SizerStats:
    """What one drafter's requests of a kind (greedy or sampled) share about
    sizing a verify from the block's confidences."""

    def __init__(self):
        self.costs: dict[int, tuple[dict, dict]] = {}
        self.sharp = 1.0
        self.expected = 0.0
        self.accepted = 0.0
        self.tokens = 0.0
        self.ms = 0.0

    def table(self, context: int) -> tuple[dict, dict]:
        """Cycle ms by depth in ``context``'s range: fixed cycles, live windows."""
        return self.costs.setdefault(DepthStats.context_range(context), ({}, {}))


class ConfidenceSizer:
    """Sizes a verify from its draft block's confidences on text that drafts well.

    The drafter reports, per position, how sure its candidates are before the
    position's draw. Verifying only the rows that are likely to be accepted
    spends more rows on a sure block and fewer on an unsure one. The depth is
    computed on the GPU and handed to a live verify window, so the host never
    waits for the confidences before it builds the verify.

    That needs a block wider than the fixed depth verifies, and a window as
    wide as that block, which cost more than the fixed cycle when few rows end
    up live. Text keeps its kind over many blocks and the drafts a cycle
    accepts tell the kinds apart, so the wide block is drafted while the
    running mean of accepted drafts is high and the fixed cycle runs otherwise.
    A sampled request starts wide once the fixed cycle has been timed at its
    context, and stays wide while the share of its drafts that is accepted gives
    the most tokens per ms to a depth past the fixed one, and no fewer than each
    fixed depth timed so far. ``CUT_GAIN`` is what cutting each block by its own
    confidences adds to the best single depth.
    Where a live window at the fixed depth costs much more than the fixed
    cycle itself, as on a target whose attention computes every row of a long
    context, no acceptance pays for it and the fixed cycle stays.

    With ``reads`` the block is always the drafter's full block, as for a
    draft whose leading proposals depend on the rows after them, and the host
    reads the confidences and clips the block with ``choose`` before it builds
    the verify. That suits a target whose cycle is long next to one host read.
    Such a drafter may offer a block wider than its default one. ``wide_block``
    asks for it while the running mean of accepted drafts is high and verifies
    deeper than the default block cost little more than its deepest one. Until
    a context range has measured that, the ranges that have decide. A greedy
    verify costs each depth's cycle from its own measurements, since a target
    can change kernels with the row count; a sampled one, whose rule looks one
    row ahead, costs them from the line through those measurements. Reading
    delays the verify by the wait
    for the confidences, so ``reading`` turns it off for the default block,
    and the depth controller keeps it, once the measured cycles show that its
    deepest verify costs little more than the shallowest (extended along a
    line from the depths measured so far), or, while so few drafts are
    accepted that the controller verifies a row or two anyway, that a second
    row costs little more than one.

    ``trusts_drafts`` tells whether enough drafts are accepted for a draft tree to beat
    ordinary decode, and ``wide_tree`` whether the tree takes the wide block. With
    ``cheap_rows`` it always does, and a tree pays from fewer accepted drafts.

    A greedy verify takes the depth with the most expected tokens per ms. A
    sampled one takes rows while the chance that a row is reached and accepted
    covers its measured cost at the rate the request already runs at. That
    chance is the product of the confidences up to the row, none of which
    depends on the row's own draw, and whether a block is wide is settled
    before it is drafted, so a sampled verify's length does not depend on the
    tokens it would cut.
    """

    COST_RATE = 0.05
    COST_WEIGHT = 32
    OUTLIER_RATIO = 2.0
    ROW_COST = 0.11
    RATE_MEMORY = 0.99
    SHARP_RANGE = (0.5, 1.8)
    READ_SHARP_RANGE = (0.5, 4.0)
    SHARP_RATE = 0.05
    SHARP_PRIOR = 16.0
    SHARP_MEMORY = 0.98
    HIT_START = 0.65
    HIT_RATE = 0.05
    WIDE_TRIALS = 4
    CUT_GAIN = 1.08
    ACCEPTED_RATE = 0.15
    ACCEPTED_START = 1.5
    WIDE_FROM = 1.9
    WIDE_UNTIL = 1.6
    WIDE_OVERHEAD = 1.25
    WIDE_SAMPLES = 8
    READ_WIDE_FROM = 0.5
    READ_WIDE_UNTIL = 0.4
    READ_COST_SAMPLES = 2
    READ_ROOM = 0.2
    READ_ROOM_SAMPLES = 4
    READ_SPARSE_ROOM = 0.1
    READ_ACCEPTED_FROM = 1.0
    READ_ACCEPTED_UNTIL = 0.8
    CHEAP_ACCEPTED_FROM = 0.8
    CHEAP_ACCEPTED_UNTIL = 0.5
    TREE_WIDE_FROM = 0.7

    def __init__(
        self,
        stats: SizerStats,
        max_depth: int,
        base_depth: int,
        greedy: bool = False,
        context: int = 0,
        reads: bool = False,
        cheap_rows: bool = False,
    ):
        self.stats = stats
        self.greedy = bool(greedy)
        self.reads = bool(reads)
        self.context = int(context)
        self.max_depth = max(1, int(max_depth))
        self.base_depth = max(1, min(int(base_depth), self.max_depth))
        self._hits = self.HIT_START
        self._trials = self.WIDE_TRIALS
        self.sizes_next = self.reads or (not self.greedy and self._window_pays())
        self.wide_block = False
        self._sparse = False
        self.cheap_rows = bool(cheap_rows)
        self.trusts_drafts = True
        self.wide_tree = self.cheap_rows
        self._accepted = self.ACCEPTED_START
        self._started: tuple | None = None
        self._block: tuple | None = None
        self._seen: set = set()
        self._wide = True

    def begin(self, earlier, drafts: int | None = None) -> None:
        """Start a cycle that verifies a wide block in a live window.

        ``earlier`` holds the confidences of the block the cycle before this
        one verified the same way, or None. A reading sizer passes the number
        of ``drafts`` in the block it is about to clip.
        """
        self._wide = (
            drafts is None
            or drafts > self.base_depth
            or self.max_depth <= self.base_depth
        )
        closed = self._start(self._wide)
        if closed is None:
            return
        block, ms, was_wide = closed
        if earlier is not None:
            self._calibrate(self._shares(earlier), block)
        if ms is not None and (was_wide or self.reads):
            stats = self.stats
            stats.tokens = stats.tokens * self.RATE_MEMORY + min(block) + 1
            stats.ms = stats.ms * self.RATE_MEMORY + ms

    def begin_fixed(self) -> None:
        """Start a cycle that verifies the fixed depth without a live window."""
        self._start(False)

    def _start(self, wide: bool):
        now = time.monotonic()
        started, self._started = self._started, (wide, now)
        block, self._block = self._block, None
        if started is None or block is None:
            return None
        was_wide, at = started
        return block, self._timed(was_wide, block[0], (now - at) * 1000), was_wide

    def depth(self, conf):
        """Lazy ``(1,)`` verify depth for the block with the confidences ``conf``."""
        count = self.max_depth
        costs = self._costs()
        shares = mx.clip(conf[:count].astype(mx.float32), 0.0, 1.0) ** self.stats.sharp
        reach = mx.cumprod(shares)
        if self.greedy:
            expected = 1.0 + mx.cumsum(reach)
            depth = mx.argmax(expected / mx.array(costs[1:])) + 1
        else:
            stats = self.stats
            rate = (
                stats.tokens / stats.ms
                if stats.ms > 0.0
                else 1.0 / costs[self.base_depth]
            )
            floors = [0.0] + [
                rate * max(costs[j] - costs[j - 1], 1e-3) for j in range(2, count + 1)
            ]
            covered = (reach >= mx.array(floors)).astype(mx.int32)
            depth = mx.cumprod(covered).sum()
        return depth.reshape(1).astype(mx.int32)

    def choose(self, conf) -> int:
        """Verify depth for the block whose confidences ``conf`` the host read.

        Until some context range can tell whether reading pays, shallow
        depths take turns so their costs get measured once.
        """
        depth = self._choose(conf)
        probe = self._room_probe()
        return depth if probe is None else min(depth, probe)

    def _room_probe(self) -> int | None:
        if all(self._room(deepest) is not None for deepest in {2, self.base_depth}):
            return None
        cycles = self.stats.table(self.context)[int(self.max_depth <= self.base_depth)]
        for low in (2, 1):
            if cycles.get(low, (0.0, 0))[1] < self.READ_ROOM_SAMPLES:
                return low
        return None

    def _choose(self, conf) -> int:
        shares = self._shares(conf)
        costs = self._costs()
        if self.greedy:
            best, best_score, total, run = 1, -1.0, 1.0, 1.0
            for j, share in enumerate(shares, start=1):
                run *= share
                total += run
                if total / costs[j] > best_score:
                    best, best_score = j, total / costs[j]
            return best
        stats = self.stats
        rate = (
            stats.tokens / stats.ms
            if stats.ms > 0.0
            else 1.0 / costs[min(self.base_depth, self.max_depth)]
        )
        depth, run = 0, 1.0
        for j, share in enumerate(shares, start=1):
            run *= share
            if j > 1 and run < rate * max(costs[j] - costs[j - 1], 1e-3):
                break
            depth = j
        return max(1, depth)

    def note(self, verified: int, accepted: int) -> None:
        """The cycle verified ``verified`` drafts and accepted ``accepted``."""
        self._block = (int(verified), int(accepted))
        self.context += 1 + int(accepted)
        self._accepted += self.ACCEPTED_RATE * (
            min(int(accepted), self.base_depth) - self._accepted
        )
        bars = (
            (self.CHEAP_ACCEPTED_FROM, self.CHEAP_ACCEPTED_UNTIL)
            if self.cheap_rows
            else (self.READ_ACCEPTED_FROM, self.READ_ACCEPTED_UNTIL)
        )
        self.trusts_drafts = self._accepted >= bars[self.trusts_drafts]
        fills = self._accepted >= self.TREE_WIDE_FROM * self.base_depth
        self.wide_tree = self.cheap_rows or fills
        if self.reads:
            share = self.READ_WIDE_UNTIL if self.wide_block else self.READ_WIDE_FROM
            self.wide_block = (
                self.max_depth > self.base_depth
                and self._accepted >= share * self.base_depth
                and self._deep_affordable()
            )
            return
        if not self.greedy:
            for hit in (1.0,) * int(accepted) + (0.0,) * (accepted < verified):
                self._hits += self.HIT_RATE * (hit - self._hits)
            self._trials -= self.sizes_next
            self.sizes_next = self._window_pays()
            return
        bar = self.WIDE_UNTIL if self.sizes_next else self.WIDE_FROM
        self.sizes_next = self._accepted >= bar and self._affordable()

    def _window_pays(self) -> bool:
        fixed = self.stats.table(self.context)[0]
        if self._trials > 0 or not fixed:
            return bool(fixed)
        expected = [1.0]
        for depth in range(1, self.max_depth + 1):
            expected.append(expected[-1] + self._hits**depth)
        costs = self._costs()
        rates = [expected[d] / costs[d] for d in range(1, self.max_depth + 1)]
        best = max(rates)
        return best > max(rates[: self.base_depth]) and self.CUT_GAIN * best >= max(
            expected[d] / ms for d, (ms, _) in fixed.items()
        )

    def _affordable(self) -> bool:
        fixed, wide = self.stats.table(self.context)
        known = fixed.get(self.base_depth)
        if known is None or sum(n for _, n in wide.values()) < self.WIDE_SAMPLES:
            return True
        return self._costs()[self.base_depth] <= self.WIDE_OVERHEAD * known[0]

    def reading(self, drafts: int) -> bool:
        """Whether clipping a block of ``drafts`` by its confidences can pay."""
        if drafts > self.base_depth:
            return True
        bar = self.READ_ACCEPTED_FROM if self._sparse else self.READ_ACCEPTED_UNTIL
        self._sparse = self._accepted < bar
        room = self._room(2 if self._sparse else self.base_depth)
        floor = self.READ_SPARSE_ROOM if self._sparse else self.READ_ROOM
        return room is None or room >= floor

    def whole_block(self) -> bool:
        """Whether an unread default block is best verified whole: drafts are
        mostly accepted and cycles measured at this context cost about the same
        at every depth up to the default block."""
        if self._sparse:
            return False
        room = self._read_room(self.stats.table(self.context), self.base_depth)
        return room is not None and room < self.READ_ROOM

    def _room(self, deepest: int) -> float | None:
        room = self._read_room(self.stats.table(self.context), deepest)
        if room is None:
            rooms = [
                self._read_room(tables, deepest) for tables in self.stats.costs.values()
            ]
            room = max((r for r in rooms if r is not None), default=None)
        return room

    def _read_room(self, tables, deepest: int) -> float | None:
        cycles = tables[int(self.max_depth <= self.base_depth)]
        measured = {
            d: c for d, (c, n) in cycles.items() if n >= self.READ_ROOM_SAMPLES
        }
        if not measured:
            return None
        low, high = min(measured), min(max(measured), deepest)
        if low > 2 or high not in measured or high - low < min(2, deepest - 1):
            return None
        rise = measured[high] / measured[low] - 1.0
        return rise * (deepest - low) / (high - low)

    def _deep_verdict(self, tables) -> bool | None:
        narrow, wide = tables
        known = narrow.get(self.base_depth) or wide.get(self.base_depth)
        deep = [(c, n) for d, (c, n) in wide.items() if d > self.base_depth]
        if known is None or not deep:
            return None
        cheapest = min(c for c, _ in deep)
        if cheapest > self.OUTLIER_RATIO * known[0]:
            return False
        if sum(n for _, n in deep) < self.READ_ROOM_SAMPLES:
            return None
        return cheapest <= self.WIDE_OVERHEAD * known[0]

    def _deep_affordable(self) -> bool:
        own = self._deep_verdict(self.stats.table(self.context))
        if own is not None:
            return own
        elsewhere = [self._deep_verdict(tables) for tables in self.stats.costs.values()]
        return True in elsewhere or False not in elsewhere

    def interrupt(self) -> None:
        """A cycle ran that was not a live window over a wide block."""
        self._started = None
        self._block = None

    def _timed(self, wide: bool, depth: int, ms: float):
        if (wide, depth) not in self._seen:
            # mlx: the first verify of a depth in a request may compile kernels.
            self._seen.add((wide, depth))
            return None
        table = self.stats.table(self.context)[int(wide)]
        known = table.get(depth)
        if known is None:
            table[depth] = [ms, 1]
        elif ms <= self.OUTLIER_RATIO * known[0]:
            known[0] += max(self.COST_RATE, 1.0 / (known[1] + 1)) * (ms - known[0])
            known[1] += 1
        else:
            return None
        return ms

    def _calibrate(self, shares, block) -> None:
        stats = self.stats
        verified, accepted = block
        expected = self._expected(shares, verified) - 1.0
        stats.expected = stats.expected * self.SHARP_MEMORY + expected
        stats.accepted = stats.accepted * self.SHARP_MEMORY + min(accepted, verified)
        ratio = (stats.accepted + self.SHARP_PRIOR) / (
            stats.expected + self.SHARP_PRIOR
        )
        low, high = self.READ_SHARP_RANGE if self.reads else self.SHARP_RANGE
        stats.sharp = min(high, max(low, stats.sharp * ratio**-self.SHARP_RATE))

    def _shares(self, conf) -> list:
        sharp = self.stats.sharp
        return [min(1.0, max(0.0, float(p))) ** sharp for p in conf[: self.max_depth]]

    def _measured_costs(self) -> list | None:
        tables = self.stats.table(self.context)
        own, other = (
            {d: c for d, (c, n) in table.items() if n >= self.READ_COST_SAMPLES}
            for table in (tables[int(self._wide)], tables[1 - int(self._wide)])
        )
        shared = own.keys() & other.keys()
        shift = sum(own[d] - other[d] for d in shared) / len(shared) if shared else 0.0
        known = sorted({**{d: c + shift for d, c in other.items()}, **own}.items())
        if not known:
            return None
        mean_d = sum(d for d, _ in known) / len(known)
        mean_c = sum(c for _, c in known) / len(known)
        spread = sum((d - mean_d) ** 2 for d, _ in known)
        slope = prior = self.ROW_COST * mean_c / (1.0 + self.ROW_COST * (mean_d - 1.0))
        if spread > 0.0:
            slope = sum((d - mean_d) * (c - mean_c) for d, c in known) / spread
            slope = min(3.0 * prior, max(0.3 * prior, slope))
        if not self.greedy:
            return [
                max(1e-3, mean_c + slope * (depth - mean_d))
                for depth in range(self.max_depth + 1)
            ]
        costs = []
        for depth in range(self.max_depth + 1):
            below = [point for point in known if point[0] <= depth]
            above = [point for point in known if point[0] >= depth]
            near, cost = below[-1] if below else above[0]
            if below and above and above[0][0] > near:
                far, far_cost = above[0]
                cost += (far_cost - cost) * (depth - near) / (far - near)
            else:
                cost += slope * (depth - near)
            costs.append(max(1e-3, cost))
        return costs

    def _costs(self) -> list:
        if self.reads and self.max_depth > self.base_depth:
            measured = self._measured_costs()
            if measured is not None:
                return measured
        wide = self.stats.table(self.context)[1]
        points = [(d, c, min(n, self.COST_WEIGHT)) for d, (c, n) in wide.items()]
        if not points:
            return [1.0 + self.ROW_COST * (d - 1) for d in range(self.max_depth + 1)]
        weight = sum(w for _, _, w in points)
        mean_d = sum(d * w for d, _, w in points) / weight
        mean_c = sum(c * w for _, c, w in points) / weight
        spread = sum(w * (d - mean_d) ** 2 for d, _, w in points)
        prior = self.ROW_COST * mean_c / (1.0 + self.ROW_COST * (mean_d - 1.0))
        slope = prior
        if spread > 0.0 and len(points) > 1:
            slope = sum(w * (d - mean_d) * (c - mean_c) for d, c, w in points) / spread
            slope = min(3.0 * prior, max(0.3 * prior, slope))
        return [
            max(1e-3, mean_c + slope * (d - mean_d)) for d in range(self.max_depth + 1)
        ]

    @staticmethod
    def _expected(shares, depth: int) -> float:
        total = run = 1.0
        for share in shares[:depth]:
            run *= share
            total += run
        return total
