# SPDX-License-Identifier: Apache-2.0
"""Choose draft depth from whole-batch work and measured ordinary decode."""

from collections import deque
from statistics import median

# Four decisions in a row with MTP below this fraction of ordinary decode
# (expected tokens per ms) park at once instead of after 16 losing ones.
_CLEAR_LOSS = 0.9
_PRIOR = 0.8


class BatchPolicy:
    """A policy belongs to one UID cohort, never to a model or single row.

    Costs include the complete batch call. Acceptance is pooled by conditional
    prefix reach, so rows with different accepted lengths contribute once each.
    Ordinary decode supplies its own baseline; depth-zero MTP is not a proxy.
    """

    def __init__(self, uids, max_depth, *, fixed=False):
        self.uids = tuple(uids)
        self.max_depth = max(1, max_depth)
        self.cur = self.max_depth
        self.depth_limit = self.max_depth
        # A fixed policy drafts max_depth every cycle: no ordinary-decode
        # calibration, no depth search and no parking. A fixed MTP depth and
        # a block drafter that verifies its whole block use it.
        self.fixed = bool(fixed)
        self.standard = deque(maxlen=8)
        self.standard_warmup = 2
        self.costs = {}
        self.acceptance = [_PRIOR] * self.max_depth
        self.reached = [0] * self.max_depth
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

    def inherit_shrunk(self, parent: "BatchPolicy") -> bool:
        """Carry over warm calibration when a cohort shrinks (e.g. B=4->3->2).

        Avoids re-running standard-decode warmup and a full depth sweep every
        time a request finishes, while keeping baseline timings unscaled so
        transient GPU jitter does not trigger a false park.
        """
        if (
            self.fixed
            or parent.fixed
            or self.remaining > 0
            or parent.remaining > 0
            or self.max_depth != parent.max_depth
            or not (set(self.uids) < set(parent.uids))
            or len(parent.standard) < 3
        ):
            return False
        self.depth_limit = min(self.max_depth, parent.depth_limit)
        self.standard_warmup = 0
        self.standard = deque(parent.standard, maxlen=self.standard.maxlen)
        self.acceptance = list(parent.acceptance)
        self.reached = list(parent.reached)
        for depth, costs in parent.costs.items():
            if 1 <= depth <= self.depth_limit and costs:
                self.costs[depth] = deque(costs, maxlen=costs.maxlen)
                self.last_seen[depth] = 0.0
        if parent.cur in self.costs:
            self.cur = parent.cur
        else:
            self.cur = min(self.cur, self.depth_limit)
        self.losing = 0
        self.clear_losing = 0
        self.decisions = 0
        return True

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
        if self.remaining:
            self.remaining -= 1
            if not self.remaining:
                self.costs.clear()
                self.last_seen.clear()
                self.acceptance = [_PRIOR] * self.max_depth
                self.reached = [0] * self.max_depth
                self.cur = self.depth_limit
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

    def limit_depth(self, limit):
        self.depth_limit = min(self.max_depth, limit)
        self.cur = min(self.cur, self.depth_limit)

    def _plausible_unmeasured(self, depth):
        """Whether an unmeasured depth could still beat the best measured one."""
        if not self.standard or not self.costs:
            return True
        measured = [
            d
            for d, c in self.costs.items()
            if 1 <= d <= self.depth_limit and len(c) >= 3
        ]
        if not measured:
            return True
        best_score = max(self.score(d) for d in measured)
        # Verify latency is concave in depth (fixed draft + launch overhead
        # above ordinary decode), so any depth below ``ref`` costs at least the
        # chord between ordinary decode (depth 0) and the shallowest deeper
        # measured depth, with a 10% safety slack for timing jitter.
        std = median(self.standard)
        deeper = [d for d in measured if d > depth]
        if deeper:
            ref = min(deeper)
            ref_cost = median(self.costs[ref])
            floor = max(std, 0.90 * (std + max(0.0, ref_cost - std) * (depth / ref)))
        else:
            floor = std
        expected = reach = 1.0
        for probability in self.acceptance[:depth]:
            reach *= probability
            expected += reach
        return len(self.uids) * expected / max(1e-6, floor) > best_score

    def observe_mtp(self, depth, accepted, milliseconds, *, stable):
        for position in range(depth):
            reached = sum(count >= position for count in accepted)
            if not reached:
                break
            rate = sum(count > position for count in accepted) / reached
            self.reached[position] += 1
            weight = max(0.08, 1.0 / (self.reached[position] + 1))
            self.acceptance[position] += weight * (rate - self.acceptance[position])
        if milliseconds is None or self.fixed:
            return
        self.elapsed_ms += milliseconds
        # A depth transition combines the previous asynchronous head and a new
        # CPU dispatch shape. Wait for a complete cycle at the same depth.
        if not stable:
            return
        self.costs.setdefault(depth, deque(maxlen=8)).append(max(1e-6, milliseconds))
        self.last_seen[depth] = self.elapsed_ms
        depths = range(1, self.depth_limit + 1)
        for d in reversed(depths):
            if len(self.costs.get(d, ())) < 3 and self._plausible_unmeasured(d):
                self.cur = d
                return
        self.decisions += 1
        best = max(depths, key=self.score)
        if self.score(best) > self.score(self.cur) * 1.03:
            self.cur = best
        self.losing = self.losing + 1 if self.score(best) <= self.score(0) * 1.03 else 0
        # A clear loss needs no long streak: at 8 rows on Qwen3.8-Flash-Next
        # the best depth reaches about 0.86x ordinary decode (M5 Ultra).
        clear = self.score(best) < self.score(0) * _CLEAR_LOSS
        self.clear_losing = self.clear_losing + 1 if clear else 0
        # Refresh stale alternatives without probing on every decision.
        if self.elapsed_ms - self.last_probe_ms >= 1000:
            measured = [d for d in depths if d in self.last_seen]
            if measured:
                rival = min(measured, key=self.last_seen.__getitem__)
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
    its row count or fewer).
    """

    def __init__(self):
        self.clock = 0
        # rows -> (clock value the park ends at, cooldown of the next park)
        self._verdicts = {}

    def tick(self):
        """Count one batched decode step (ordinary or MTP) of this model."""
        self.clock += 1

    def seed(self, policy):
        if policy.fixed:
            return
        rows = len(policy.uids)
        verdicts = [verdict for k, verdict in self._verdicts.items() if k <= rows]
        if not verdicts:
            return
        until = max(until for until, _ in verdicts)
        cooldown = max(cooldown for _, cooldown in verdicts)
        if until > self.clock:
            policy.start_parked(until - self.clock, next_cooldown=cooldown)
        else:
            policy.cooldown = cooldown

    def parked(self, policy):
        self._verdicts[len(policy.uids)] = (
            self.clock + policy.remaining,
            policy.cooldown,
        )

    def retired(self, policy):
        if policy.held_up():
            rows = len(policy.uids)
            for k in [k for k in self._verdicts if k <= rows]:
                del self._verdicts[k]
