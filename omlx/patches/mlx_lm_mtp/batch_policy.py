# SPDX-License-Identifier: Apache-2.0
"""Choose draft depth from whole-batch work and measured ordinary decode."""

import threading
from collections import deque
from statistics import median

# Four decisions in a row with MTP below this fraction of ordinary decode
# (expected tokens per ms) park at once instead of after 16 losing ones.
_CLEAR_LOSS = 0.9
_PRIOR = 0.8
_COST_TTL_TICKS = 256


class BatchPolicy:
    """A policy belongs to one UID cohort, never to a model or single row.

    Costs include the complete batch call. Acceptance is pooled by conditional
    prefix reach, so rows with different accepted lengths contribute once each.
    Ordinary decode supplies its own baseline; depth-zero MTP is not a proxy.
    """

    def __init__(self, uids, max_depth, *, fixed=False):
        self.uids = tuple(uids)
        self.max_depth = max(1, max_depth)
        # A fixed policy drafts max_depth every cycle: no ordinary-decode
        # calibration, no depth search and no parking. A fixed MTP depth and
        # a block drafter that verifies its whole block use it.
        self.fixed = bool(fixed)
        self.cur = self._initial_depth()
        self.standard = deque(maxlen=8)
        self.standard_warmup = 2
        # Ordinary samples measured by this cohort, not inherited from a seed.
        self._standard_live = 0
        self.costs = {}
        self.acceptance = [_PRIOR] * self.max_depth
        self.reached = [0] * self.max_depth
        self._uid_acceptance = {u: [_PRIOR] * self.max_depth for u in self.uids}
        self._uid_reached = {u: [0] * self.max_depth for u in self.uids}
        self.losing = 0
        self.clear_losing = 0
        self.cooldown = 128
        self.remaining = 0
        # Measured MTP decisions since activation or the last park.
        self.decisions = 0
        self.elapsed_ms = 0.0
        self.last_probe_ms = 0.0
        self.last_seen = {}
        self.finished_at = None
        self.last_mode = None
        self._timing_interrupted = False

    def _initial_depth(self):
        if self.fixed or self.max_depth <= 3 or len(self.uids) <= 1:
            return self.max_depth
        return self.max_depth // 2

    def interrupt_timing(self):
        self._timing_interrupted = True

    def cycle_time_ms(self, mode, started, finished):
        # Between calls, the scheduler handles responses while the previously
        # dispatched MLX work may still run. Include that interval exactly
        # once, rather than timing only the host's wait inside next().
        begin = self.finished_at if self.last_mode == mode else started
        self.finished_at = finished
        self.last_mode = mode
        if self._timing_interrupted:
            # Prefill may have consumed pending decode work as well as wall time.
            self._timing_interrupted = False
            return None
        return max(0.0, (finished - begin) * 1000)

    def needs_standard(self):
        if self.fixed:
            return False
        return self.standard_warmup > 0 or len(self.standard) < 3 or self.remaining > 0

    def observe_standard(self, milliseconds):
        if milliseconds is not None:
            if self.standard_warmup:
                self.standard_warmup -= 1
            else:
                self.standard.append(max(1e-6, milliseconds))
                self._standard_live += 1
        if self.remaining:
            self.remaining -= 1
            if not self.remaining:
                self.costs.clear()
                self.last_seen.clear()
                self.acceptance = [_PRIOR] * self.max_depth
                self.reached = [0] * self.max_depth
                self._uid_acceptance = {u: [_PRIOR] * self.max_depth for u in self.uids}
                self._uid_reached = {u: [0] * self.max_depth for u in self.uids}
                self.cur = self._initial_depth()
                self.losing = 0

    def score(self, depth):
        if depth == 0:
            return len(self.uids) / median(self.standard) if self.standard else 0.0
        costs = self.costs.get(depth)
        if not costs:
            return 0.0
        expected = reach = 1.0
        for probability in self.acceptance[:depth]:
            reach *= probability
            expected += reach
        return len(self.uids) * expected / median(costs)

    def observe_mtp(self, depth, accepted, milliseconds, *, stable):
        for position in range(depth):
            reached = sum(count >= position for count in accepted)
            if not reached:
                break
            rate = sum(count > position for count in accepted) / reached
            self.reached[position] += 1
            weight = max(0.08, 1.0 / (self.reached[position] + 1))
            self.acceptance[position] += weight * (rate - self.acceptance[position])
        for uid, count in zip(self.uids, accepted):
            uid_acc = self._uid_acceptance[uid]
            uid_reached = self._uid_reached[uid]
            for position in range(min(depth, count + 1)):
                uid_reached[position] += 1
                weight = max(0.08, 1.0 / (uid_reached[position] + 1))
                hit = 1.0 if count > position else 0.0
                uid_acc[position] += weight * (hit - uid_acc[position])
        if milliseconds is None or self.fixed:
            return
        self.elapsed_ms += milliseconds
        # A depth transition combines the previous asynchronous head and a new
        # CPU dispatch shape. Wait for a complete cycle at the same depth.
        if not stable:
            return
        self.costs.setdefault(depth, deque(maxlen=8)).append(max(1e-6, milliseconds))
        self.last_seen[depth] = self.elapsed_ms
        if self.max_depth <= 3 or len(self.uids) <= 1:
            pending = [
                d
                for d in range(self.max_depth, 0, -1)
                if len(self.costs.get(d, ())) < 3
            ]
            if pending:
                self.cur = pending[0]
                return
        else:
            mid = self.max_depth // 2
            low = max(1, mid // 2)
            high = min(self.max_depth, mid + (self.max_depth - mid + 1) // 2)
            if len(self.costs.get(mid, ())) < 3:
                self.cur = mid
                return
            if len(self.costs.get(low, ())) < 3:
                self.cur = low
                return
            if (
                len(self.costs.get(high, ())) < 3
                and self.score(mid) > self.score(low)
                and self.score(mid) >= self.score(0) * _CLEAR_LOSS
            ):
                self.cur = high
                return
        self.decisions += 1
        measured = [d for d in range(1, self.max_depth + 1) if self.costs.get(d)]
        best = max(measured, key=self.score)
        if self.score(best) > self.score(self.cur) * 1.03:
            self.cur = best
        self.losing = self.losing + 1 if self.score(best) <= self.score(0) * 1.03 else 0
        # A clear loss needs no long streak: at 8 rows on Qwen3.8-Flash-Next
        # the best depth reaches about 0.86x ordinary decode (M5 Ultra).
        clear = self.score(best) < self.score(0) * _CLEAR_LOSS
        self.clear_losing = self.clear_losing + 1 if clear else 0
        # Refresh stale alternatives without probing on every decision.
        if self.elapsed_ms - self.last_probe_ms >= 1000:
            neighbors = (
                [
                    d
                    for d in (self.cur + 1, self.cur - 1)
                    if 1 <= d <= self.max_depth and len(self.costs.get(d, ())) < 3
                ]
                if not clear
                else []
            )
            if neighbors:
                self.cur = min(neighbors, key=lambda d: len(self.costs.get(d, ())))
                self.last_probe_ms = self.elapsed_ms
            else:
                rival = min(self.last_seen, key=self.last_seen.get)
                stale = self.elapsed_ms - self.last_seen[rival]
                if rival != self.cur and (
                    self.score(rival) * 1.15 >= self.score(best) or stale >= 5000
                ):
                    self.cur = rival
                    self.last_probe_ms = self.elapsed_ms

    def should_park(self):
        return not self.fixed and (self.losing >= 16 or self.clear_losing >= 4)

    def park(self):
        self.start_parked(self.cooldown)
        self.standard_warmup = 2
        self._standard_live = 0
        self.losing = 0
        self.clear_losing = 0

    def start_parked(self, cooldown, next_cooldown=None):
        """Decode ordinarily for ``cooldown`` steps before measuring MTP again.

        ``next_cooldown`` is the cooldown of the next park (default: twice
        this one, up to 4096 steps).
        """
        self.remaining = cooldown
        self.cooldown = (
            min(4096, cooldown * 2) if next_cooldown is None else next_cooldown
        )
        self.decisions = 0

    def held_up(self):
        """Whether MTP ran long enough in this cohort without being parked."""
        return not self.fixed and self.decisions >= 32

    def inherit_acceptance(self, parent):
        """Carry per-UID acceptance priors from a retired parent cohort."""
        if self.fixed or parent.fixed or parent.remaining > 0:
            return False
        shared = [u for u in self.uids if u in parent._uid_acceptance]
        if not shared:
            return False
        for uid in shared:
            acc = list(parent._uid_acceptance[uid][: self.max_depth])
            reached = [min(r, 8) for r in parent._uid_reached[uid][: self.max_depth]]
            if len(acc) < self.max_depth:
                pad = self.max_depth - len(acc)
                acc.extend([_PRIOR] * pad)
                reached.extend([0] * pad)
            self._uid_acceptance[uid] = acc
            self._uid_reached[uid] = reached
        count = len(self.uids)
        self.acceptance = [
            (
                sum(
                    self._uid_acceptance[uid][pos] * self._uid_reached[uid][pos]
                    for uid in self.uids
                )
                / total
                if (total := sum(self._uid_reached[uid][pos] for uid in self.uids))
                else _PRIOR
            )
            for pos in range(self.max_depth)
        ]
        self.reached = [
            min(8, sum(self._uid_reached[uid][pos] for uid in self.uids) // count)
            for pos in range(self.max_depth)
        ]
        return True


class ParkMemory:
    """Parking verdicts of one model that outlive a cohort.

    Every join or finish starts a new cohort policy, which would measure
    ordinary decode and MTP again from scratch. Where MTP just lost at k rows,
    a new cohort of at least k rows starts parked (MTP does not get cheaper
    per row as rows are added) for what is left of that park. The park runs
    on one clock per model, counted in batched decode steps of any cohort,
    so cohorts that come and go neither restart nor extend it: once it
    expires, the next cohort measures MTP again, and if MTP loses again it
    parks for the doubled cooldown the verdict recorded, so the backoff
    grows across cohorts as it does within one. A cohort where MTP held up
    for 32 measured decisions clears the verdicts it contradicts (those at
    its row count or fewer). Measured ordinary and depth costs are cached
    per row count for 256 decoded steps and dropped when a park at that row
    count or fewer starts.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self.clock = 0
        # rows -> (clock value the park ends at, cooldown of the next park)
        self._verdicts = {}
        self._standard_costs = {}
        self._depth_costs = {}

    def tick(self):
        """Count one batched decode step (ordinary or MTP) of this model."""
        with self._lock:
            self.clock += 1

    def seed(self, policy):
        if policy.fixed:
            return
        with self._lock:
            rows = len(policy.uids)
            verdicts = [verdict for k, verdict in self._verdicts.items() if k <= rows]
            if verdicts:
                until = max(until for until, _ in verdicts)
                cooldown = max(cooldown for _, cooldown in verdicts)
                if until > self.clock:
                    policy.start_parked(until - self.clock, next_cooldown=cooldown)
                else:
                    policy.cooldown = cooldown
            if policy.remaining > 0:
                return
            std = self._standard_costs.get(rows)
            if std is not None and self.clock - std[0] <= _COST_TTL_TICKS:
                policy.standard.extend(std[1])
                policy.standard_warmup = 0
            for depth in range(1, policy.max_depth + 1):
                entry = self._depth_costs.get((rows, depth))
                if entry is not None and self.clock - entry[0] <= _COST_TTL_TICKS:
                    policy.costs[depth] = deque(entry[1], maxlen=8)
                    policy.last_seen[depth] = 0.0

    def parked(self, policy):
        with self._lock:
            rows = len(policy.uids)
            self._verdicts[rows] = (
                self.clock + policy.remaining,
                policy.cooldown,
            )
            for k in [k for k in self._standard_costs if k >= rows]:
                del self._standard_costs[k]
            for key in [key for key in self._depth_costs if key[0] >= rows]:
                del self._depth_costs[key]

    def retired(self, policy):
        with self._lock:
            rows = len(policy.uids)
            if policy.held_up():
                for k in [k for k in self._verdicts if k <= rows]:
                    del self._verdicts[k]
            if policy.fixed or policy.remaining:
                return
            if any(
                until > self.clock
                for k, (until, _) in self._verdicts.items()
                if k <= rows
            ):
                return
            if len(policy.standard) >= 3 and policy._standard_live >= 3:
                self._standard_costs[rows] = (
                    self.clock,
                    list(policy.standard)[-3:],
                )
            for depth, vals in policy.costs.items():
                if len(vals) >= 3:
                    self._depth_costs[(rows, depth)] = (
                        self.clock,
                        list(vals)[-2:],
                    )
