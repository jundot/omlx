# SPDX-License-Identifier: Apache-2.0
"""
Per-scheduler prefill memory observations.

Used by the adaptive prefill throttle in Scheduler: when current memory
enters the caution zone (>= hard_cap * safe_zone_ratio), the next chunk
is sized so its predicted transient stays under the remaining headroom.

Owned by each Scheduler instance (one EWMA per loaded model), distinct
from the global PrefillProgressTracker which feeds the admin dashboard.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class _TransientHistory:
    ewma_per_token: float = 0.0
    samples: int = 0
    last_delta_bytes: int = 0
    last_n_tokens: int = 0
    cut_short: bool = False
    # Request that measured the last sample when the EWMA rejected it.
    outlier_owner: str | None = None
    observed_max_bytes: int = 0
    flat_overhead_bytes: int = 0
    reclaim_debt_bytes: int = 0
    width_growth_bytes: dict[int, int] = field(default_factory=dict)


class PrefillTransientTracker:
    """Keep separate gathered and dense observations for one loaded model.

    Generic models use token-linear EWMA estimates. Qwen4 uses its static
    profile plus observed allocator overhead that must return after a pool release.
    """

    _EWMA_ALPHA = 0.3  # weight on the most recent chunk
    # Candidates above this are rejected from the running max: a one-off
    # Metal/pool spike this large is not a repeatable chunk transient, and
    # charging it at admission would refuse prompts that always fit. A
    # genuinely recurring giant transient still reaches the guard through
    # the last-delta/EWMA terms of _predicted_chunk_transient.
    _OBSERVED_MAX_CLAMP_BYTES = 4 * 1024**3
    # A sample whose per_token exceeds the current EWMA by more than this
    # ratio is treated as measurement noise (a tail/residual prefill chunk,
    # not a genuine cost-per-token regime change) and excluded from the EWMA
    # blend. Chosen from a real incident (2026-07-29, Qwen3.6-35B-A3B):
    # baseline samples ranged ~525-1867 KB/token (largest legitimate
    # fluctuation ~1.7x the running EWMA) before a single n=185 tail chunk
    # measured 10497.1 KB/token — a ~13.6x jump off an EWMA of 773.3 KB/token
    # — and pushed the EWMA to 3690.5 KB/token in one update, poisoning every
    # later admission check for the rest of the process lifetime. 8x sits
    # above the largest observed legitimate fluctuation and below the
    # observed outlier.
    _EWMA_OUTLIER_RATIO = 8.0
    _FLAT_OVERHEAD_NOISE_BYTES = 64 * 1024**2

    def __init__(self, model_id: str = "") -> None:
        self._model_id = model_id
        self._dense_history = _TransientHistory()
        self._gathered_history = _TransientHistory()
        # Net process footprint released by negative post-chunk deltas. MLX may
        # need to allocate that pool again on the next chunk, so the scheduler
        # prices it once until a positive measurement confirms reallocation.
        self._recent_reclaim_bytes: int = 0

    def _history(self, gathered_core: bool) -> _TransientHistory:
        return self._gathered_history if gathered_core is True else self._dense_history

    def record_reclaim(self, reclaimed_bytes: int) -> None:
        """Accumulate footprint released since the last positive sample.

        The pool-reallocation charge is bounded by ``reclaim_charge_ceiling_bytes``
        — what one next chunk can plausibly re-allocate. Without the bound a
        long-running server whose enforcer reclaims an idle 15-17 GB pool
        roughly every 20 s accumulates tens of GB between two positive samples
        and charges all of it to the next chunk: a 2-11x over-prediction that
        starts an idle-model eviction ladder which cannot succeed, because the
        prediction alone exceeds the target (#4417). The flat-overhead route
        already bounds its debit the same way (``record_flat_reclaim``).
        """
        if reclaimed_bytes <= 0:
            return
        self._recent_reclaim_bytes += int(reclaimed_bytes)
        ceiling = self.reclaim_charge_ceiling_bytes()
        if ceiling > 0:
            self._recent_reclaim_bytes = min(self._recent_reclaim_bytes, ceiling)

    def reclaim_charge_ceiling_bytes(self) -> int:
        """Ceiling for the accumulated reallocation charge (0 = no bound yet).

        A single next chunk can re-allocate no more than the largest chunk
        growth actually measured this session, itself clamped to
        ``_OBSERVED_MAX_CLAMP_BYTES`` (a transient above that is a one-off
        pool/Metal spike, not a repeatable per-chunk cost — the same clamp the
        running max uses). Both execution regimes are folded in so switching
        between the dense and gathered cores cannot reintroduce an unbounded
        charge. Returns 0 before any positive sample exists: nothing has been
        measured to bound by, so the ledger accumulates as it did before.
        """
        observed = max(
            self._dense_history.observed_max_bytes,
            self._dense_history.last_delta_bytes,
            self._gathered_history.observed_max_bytes,
            self._gathered_history.last_delta_bytes,
        )
        if observed <= 0:
            return 0
        return min(observed, self._OBSERVED_MAX_CLAMP_BYTES)

    def clear_reclaim(self) -> None:
        """Drop the charge once any positive measurement confirms realloc.

        Callers invoke this for every positive delta, including samples the
        EWMA gates skip (sub-floor tails, speed-priority partials) — the
        footprint has grown back, so keeping the charge would double count
        against the guard's gates.
        """
        self._recent_reclaim_bytes = 0

    def update(
        self,
        n_tokens: int,
        transient_bytes: int,
        *,
        floor_sample: bool = False,
        gathered_core: bool = False,
        request_id: str | None = None,
        cut_short: bool = False,
    ) -> None:
        """Record one chunk observation.

        Negative deltas (MLX cache pool reclaim larger than this chunk's
        allocation) are skipped — they would bias the EWMA toward zero
        and underestimate the next chunk's footprint.

        ``floor_sample`` marks a chunk at the throttle's floor size. Only
        those feed the running max: admission charges the floor chunk, and
        chunk-transient maxima are NOT size-invariant across models
        (Qwen3.6 measured ~3.0GB at 2048-token chunks vs far less at the
        floor; charging the big-chunk max at admission rejected every
        prompt at a 21GB ceiling). Big-chunk transients stay the throttle's
        domain via the EWMA/last-delta terms.

        A sample whose per-token rate exceeds the current EWMA by more than
        ``_EWMA_OUTLIER_RATIO`` is excluded from the EWMA blend (see that
        constant's docstring) — it still counts toward ``samples`` and
        still updates ``last_delta_bytes``/``last_n_tokens`` raw, so a
        genuine regime change remains visible via those fields even while
        the accumulated EWMA is protected from a single noisy reading.
        """
        if n_tokens <= 0:
            return
        if transient_bytes <= 0:
            return

        self._recent_reclaim_bytes = 0

        history = self._history(gathered_core)
        if cut_short and n_tokens < history.last_n_tokens:
            return
        widths = history.width_growth_bytes
        widths[n_tokens] = max(widths.get(n_tokens, 0), transient_bytes)
        first_rate = history.samples == 0 or (
            history.cut_short and n_tokens > history.last_n_tokens
        )
        history.cut_short = cut_short and (history.samples == 0 or history.cut_short)

        # The very first sample in each execution regime carries weight
        # page-fault and load-residue noise, so it seeds that regime's EWMA
        # but is excluded from its running max.
        if floor_sample and history.samples > 0:
            if transient_bytes <= self._OBSERVED_MAX_CLAMP_BYTES:
                history.observed_max_bytes = max(
                    history.observed_max_bytes, transient_bytes
                )
            else:
                logger.debug(
                    "PrefillTransientTracker(%s): rejected %d-byte outlier "
                    "from observed max (clamp %d)",
                    self._model_id,
                    transient_bytes,
                    self._OBSERVED_MAX_CLAMP_BYTES,
                )

        per_token = transient_bytes / n_tokens
        history.outlier_owner = None
        if first_rate:
            history.ewma_per_token = per_token
        elif per_token > history.ewma_per_token * self._EWMA_OUTLIER_RATIO:
            # Reject from the EWMA blend: a single sample this far above
            # the running rate is more likely a noisy phys_footprint()
            # delta (see _record_chunk_transient's docstring on
            # buffer-pool-driven noise) than a real per-token cost jump.
            # last_delta_bytes/last_n_tokens below still record it raw to
            # protect the owner's next chunk.
            history.outlier_owner = request_id
            logger.debug(
                "PrefillTransientTracker(%s): rejected %.1f-byte/token "
                "outlier from EWMA (current %.1f, ratio limit %.1fx)",
                self._model_id,
                per_token,
                history.ewma_per_token,
                self._EWMA_OUTLIER_RATIO,
            )
        else:
            history.ewma_per_token = (
                self._EWMA_ALPHA * per_token
                + (1.0 - self._EWMA_ALPHA) * history.ewma_per_token
            )
        history.samples += 1
        history.last_delta_bytes = transient_bytes
        history.last_n_tokens = n_tokens

    def observe_flat_overhead(
        self,
        n_tokens: int,
        delta_bytes: int,
        *,
        static_bytes: int,
        gathered_core: bool = False,
        representative: bool = True,
    ) -> None:
        """Track Qwen4 process-footprint noise as flat, never per-token work."""
        if n_tokens <= 0:
            return
        history = self._history(gathered_core)
        noise = max(self._FLAT_OVERHEAD_NOISE_BYTES, max(0, static_bytes) // 10)
        if delta_bytes < -noise:
            history.reclaim_debt_bytes += -delta_bytes
            return

        # A positive delta first repays a preceding pool release. Only net-new
        # growth beyond both that repayment and the static profile is overhead.
        reallocated = min(history.reclaim_debt_bytes, max(0, delta_bytes))
        history.reclaim_debt_bytes -= reallocated
        if representative and delta_bytes >= 0:
            # Whatever it repaid, the chunk's growth past the static profile is
            # what a chunk this wide allocates.
            widths = history.width_growth_bytes
            widths[n_tokens] = max(
                widths.get(n_tokens, 0), delta_bytes - max(0, static_bytes)
            )
        residual = delta_bytes - reallocated - max(0, static_bytes)
        if residual <= noise or not representative:
            return
        history.flat_overhead_bytes = max(history.flat_overhead_bytes, residual)
        history.samples += 1
        history.last_delta_bytes = delta_bytes
        history.last_n_tokens = n_tokens

    def flat_overhead_bytes_for(self, gathered_core: bool) -> int:
        return self._history(gathered_core).flat_overhead_bytes

    def reclaim_debt_bytes_for(self, gathered_core: bool) -> int:
        return self._history(gathered_core).reclaim_debt_bytes

    def record_flat_reclaim(self, reclaimed_bytes: int) -> None:
        """Record a process-wide pool release against each route's own overhead.

        A cache clear can release buffers from either route, regardless of the
        request that triggered it. Each route is bounded by its own observed
        overhead; dense observations never increase the gathered prediction.
        """
        if reclaimed_bytes <= 0:
            return
        for history in (self._dense_history, self._gathered_history):
            history.reclaim_debt_bytes = min(
                history.flat_overhead_bytes,
                history.reclaim_debt_bytes + int(reclaimed_bytes),
            )

    def flat_overhead_charge_for(self, gathered_core: bool, n_tokens: int = 0) -> int:
        history = self._history(gathered_core)
        # Retained pool growth is already present in the scheduler's current
        # physical-footprint reading. Charging it again double-counts it.
        # Only the portion actually reclaimed can be reallocated next chunk.
        charge = min(history.flat_overhead_bytes, history.reclaim_debt_bytes)
        # A chunk's overhead grows with its width (Qwen3.8-Flash-Next: about
        # 140 MB at 32 tokens, 1 GB at 2048, 2.9 GB at 8192), so a chunk is
        # charged at most the largest overhead measured up to the nearest
        # width at or above its own.
        return min(charge, self.width_limit_for(gathered_core, n_tokens))

    def width_limit_for(self, gathered_core: bool, n_tokens: int) -> float:
        """Return the growth bound that the measured widths set for a chunk."""
        widths = self._history(gathered_core).width_growth_bytes
        if n_tokens <= 0 or not widths:
            return float("inf")
        nearest = min((w for w in widths if w >= n_tokens), default=max(widths))
        largest = max(bytes_ for width, bytes_ in widths.items() if width <= nearest)
        return largest * max(1.0, n_tokens / nearest)

    def predict(
        self,
        n_tokens: int,
        *,
        safety_factor: float = 1.2,
        gathered_core: bool = False,
    ) -> int:
        """Predicted transient bytes for a chunk of `n_tokens`.

        Returns 0 when no samples have been observed yet — caller must
        fall back to a static estimator in that case.
        """
        samples = self.samples_for(gathered_core)
        if samples == 0 or n_tokens <= 0:
            return 0
        return int(self.bytes_per_token_for(gathered_core) * n_tokens * safety_factor)

    def bytes_per_token_for(self, gathered_core: bool) -> float:
        """Return the EWMA for the selected execution regime."""
        return self._history(gathered_core).ewma_per_token

    def scaled_tokens_for(self, gathered_core: bool, n_tokens: int) -> int:
        """Return how many tokens of a chunk the learned rate may be scaled to."""
        history = self._history(gathered_core)
        if history.cut_short:
            return min(n_tokens, history.last_n_tokens)
        return n_tokens

    def samples_for(self, gathered_core: bool) -> int:
        """Return the sample count for the selected execution regime."""
        return self._history(gathered_core).samples

    def last_delta_bytes_for(self, gathered_core: bool) -> int:
        """Return the latest measured delta for the selected regime."""
        return self._history(gathered_core).last_delta_bytes

    def last_n_tokens_for(self, gathered_core: bool) -> int:
        """Return the latest measured width for the selected regime."""
        return self._history(gathered_core).last_n_tokens

    def outlier_owner_for(self, gathered_core: bool) -> str | None:
        """Return the request that measured an EWMA-rejected last sample."""
        return self._history(gathered_core).outlier_owner

    def observed_max_bytes_for(self, gathered_core: bool) -> int:
        """Return the floor-size maximum for the selected regime."""
        return self._history(gathered_core).observed_max_bytes

    @property
    def bytes_per_token(self) -> float:
        """Current EWMA value (bytes per prefill token). 0.0 if no samples."""
        return self._dense_history.ewma_per_token

    @property
    def samples(self) -> int:
        """Number of chunks recorded since last reset."""
        return self._dense_history.samples

    @property
    def last_delta_bytes(self) -> int:
        """Bytes added by the most recently measured chunk."""
        return self._dense_history.last_delta_bytes

    @property
    def last_n_tokens(self) -> int:
        """Token count of the most recently measured chunk."""
        return self._dense_history.last_n_tokens

    @property
    def observed_max_bytes(self) -> int:
        """Largest accepted chunk transient this session (0 if none yet)."""
        return self._dense_history.observed_max_bytes

    @property
    def recent_reclaim_bytes(self) -> int:
        """Footprint released since the last positive chunk measurement."""
        return self._recent_reclaim_bytes

    def reset_history(self, *, gathered_core: bool = False) -> None:
        """Drop observations for one execution regime."""
        if gathered_core:
            self._gathered_history = _TransientHistory()
        else:
            self._dense_history = _TransientHistory()

    def reset(self) -> None:
        """Drop all observations (e.g. on model reload or after a long idle)."""
        self.reset_history()
        self.reset_history(gathered_core=True)
        self._recent_reclaim_bytes = 0
