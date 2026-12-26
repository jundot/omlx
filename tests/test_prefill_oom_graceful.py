# SPDX-License-Identifier: Apache-2.0
"""Tests for graceful prefill memory management (predictive throttle +
bounded requeue) added to keep coding-agent workloads from hard-failing
mid-prefill under memory pressure.

Covers:
  - MemoryMonitor.estimate_chunk_transient_bytes math (MLX SDPA dispatch)
  - Scheduler._adaptive_chunk_size predictive sizing (EWMA + static first chunk,
    early-return below the soft watermark, min-chunk floor, bucket clamp)
  - Scheduler._requeue_or_fail_prefill budget behavior + error-type gating

Sizing and requeue cases use lightweight scheduler fixtures. Loop accounting
cases execute a small initialized MLX model with controlled footprint readings;
no downloaded checkpoint is required.
"""

import dataclasses
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.models.llama import Model, ModelArgs

from omlx import scheduler as sched_mod
from omlx.exceptions import PrefillMemoryExceededError
from omlx.memory_monitor import (
    _SDPA_FALLBACK_SCORE_DTYPE_SIZE,
    MemoryMonitor,
    make_prefill_memory_profile,
)
from omlx.patches.moe_expert_offload import release_moe_offload_slots
from omlx.prefill_boundaries import spread_throttled_chunk
from omlx.prefill_transient_tracker import PrefillTransientTracker
from omlx.request import Request, RequestStatus, SamplingParams
from omlx.scheduler import (
    PrefillEvictionRequest,
    Scheduler,
    SchedulerConfig,
    _PrefillEvictionNeeded,
    _PrefillState,
)

_GB = 1024**3


# --------------------------------------------------------------------------
# MemoryMonitor.estimate_chunk_transient_bytes
# --------------------------------------------------------------------------


def _monitor(head_dim):
    m = MemoryMonitor(max_kv_cache_memory=_GB)
    m.set_model_info(
        num_layers=32,
        num_kv_heads=8,
        head_dim=head_dim,
        dtype_size=2,
        num_attention_heads=32,
    )
    return m


def _qwen4_monitor():
    config = SimpleNamespace(
        model_type="qwen4_exp",
        num_hidden_layers=48,
        num_attention_heads=24,
        num_key_value_heads=2,
        head_dim=256,
        indexer_n_heads=4,
        indexer_head_dim=128,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        full_attention_interval=4,
        layer_types=None,
    )
    monitor = MemoryMonitor(max_kv_cache_memory=_GB, eviction_enabled=False)
    monitor.set_model_info(
        num_layers=48,
        num_kv_heads=2,
        head_dim=256,
        dtype_size=2,
        num_attention_heads=24,
        prefill_memory_profile=make_prefill_memory_profile(
            config, compute_dtype_size=2
        ),
    )
    return monitor


def test_chunk_transient_unsupported_vector_head_dim_scales_with_kv_len():
    """head_dim=192 is unsupported by vector/full MLX SDPA and falls back."""
    m = _monitor(head_dim=192)
    n_q, hd = 32, 192
    n_tokens, kv_len = 4, 10_000
    expected = n_q * n_tokens * kv_len * _SDPA_FALLBACK_SCORE_DTYPE_SIZE
    expected += n_q * n_tokens * hd * 4
    assert m.estimate_chunk_transient_bytes(n_tokens, kv_len) == expected
    # Doubling kv_len roughly doubles the transient (kv term dominates).
    bigger = m.estimate_chunk_transient_bytes(n_tokens, kv_len * 2)
    assert bigger > expected


def test_chunk_transient_supported_vector_head_dim_is_kv_independent():
    """head_dim=128 short queries use the fused vector kernel."""
    m = _monitor(head_dim=128)
    n_q, hd, n_tokens = 32, 128, 4
    expected = n_q * n_tokens * hd * 4
    assert m.estimate_chunk_transient_bytes(n_tokens, 10_000) == expected
    # kv_len must not change the estimate for the fused path.
    assert m.estimate_chunk_transient_bytes(n_tokens, n_tokens) == expected


def test_chunk_transient_zero_when_model_info_missing():
    m = MemoryMonitor(max_kv_cache_memory=_GB)  # no set_model_info
    assert m.estimate_chunk_transient_bytes(4, 1000) == 0


# --------------------------------------------------------------------------
# Scheduler._adaptive_chunk_size
# --------------------------------------------------------------------------


def _throttle_ctx(
    *,
    current,
    hard,
    soft_ratio=0.80,
    samples_bpt=None,
    monitor=None,
    min_chunk=32,
    abort=None,
    reclaim_to=None,
    abort_margin=Scheduler._PREFILL_ABORT_MARGIN,
):
    """Build a minimal stand-in carrying the attributes / bound methods that
    _adaptive_chunk_size and _guard_prefill_chunk read. `_fake_current` is the
    value the patched memory probes report; `reclaim_to` (if set) is what a
    reclaim drops `current` to."""
    tracker = PrefillTransientTracker()
    if samples_bpt is not None:
        # Seed with one observation: sets last_delta/last_n AND the EWMA.
        tracker.update(1, int(samples_bpt))
    ns = SimpleNamespace(
        _memory_limit_bytes=int(hard * 0.85),  # soft = ceiling*0.85
        _memory_hard_limit_bytes=int(hard),
        _memory_abort_limit_bytes=int(abort if abort is not None else hard),
        # Component breakdown the enforcer propagates. Left at 0 here so the
        # guard's diagnostic falls back to "effective ceiling" + generic
        # advice; the binding-aware variants are covered in
        # tests/test_engine_preflight.py.
        _memory_static_ceiling_bytes=0,
        _memory_dynamic_ceiling_bytes=0,
        _memory_metal_cap_bytes=0,
        _memory_guard_tier="balanced",
        _prefill_safe_zone_ratio=soft_ratio,
        _prefill_min_chunk_tokens=min_chunk,
        _prefill_abort_margin=abort_margin,
        _prefill_headroom_safety=Scheduler._PREFILL_HEADROOM_SAFETY,
        _prefill_speed_priority=False,
        # Dedupes the once-per-request INFO throttle notice.
        _throttle_notified_requests=set(),
        _default_step_fallback=(0, 0),
        _prefill_transient_tracker=tracker,
        memory_monitor=monitor,
        _PREFILL_STEP_TIERS=Scheduler._PREFILL_STEP_TIERS,
        _PREFILL_HEADROOM_SAFETY=Scheduler._PREFILL_HEADROOM_SAFETY,
        _PREFILL_ABORT_MARGIN=Scheduler._PREFILL_ABORT_MARGIN,
        _PREFILL_TRANSIENT_SAFETY=Scheduler._PREFILL_TRANSIENT_SAFETY,
        _last_mlx_active_memory_bytes=0,
        _pool_release=None,
        config=SimpleNamespace(prefill_step_size=2048),
    )
    # Bind the real helper methods so the stand-in behaves like a Scheduler.
    ns._snap_chunk_size = Scheduler._snap_chunk_size.__get__(ns, Scheduler)
    ns._current_usage_bytes = Scheduler._current_usage_bytes.__get__(ns, Scheduler)
    ns._predicted_chunk_transient = Scheduler._predicted_chunk_transient.__get__(
        ns, Scheduler
    )
    ns._admission_transient_bound = Scheduler._admission_transient_bound.__get__(
        ns, Scheduler
    )
    ns._prefill_abort_cap = Scheduler._prefill_abort_cap.__get__(ns, Scheduler)
    ns._prefill_abort_description = Scheduler._prefill_abort_description.__get__(
        ns, Scheduler
    )
    ns._reclaim_to = reclaim_to

    def _reclaim():
        if ns._reclaim_to is not None:
            ns._fake_current = ns._reclaim_to
        return ns._fake_current

    ns._reclaim_prefill_headroom = _reclaim
    return ns


def _call(ns, requested, kv_len=0, *, gathered_core=False, probe=False):
    with (
        patch.object(sched_mod.mx, "get_active_memory", return_value=0),
        patch.object(sched_mod, "get_phys_footprint", return_value=ns._fake_current),
    ):
        return Scheduler._adaptive_chunk_size(
            ns,
            requested,
            request_id="r",
            loop_label="test",
            kv_len=kv_len,
            gathered_core=gathered_core,
            probe=probe,
        )


def test_adaptive_throttle_probe_neither_pauses_nor_notifies():
    ns = _throttle_ctx(
        current=50 * _GB,
        hard=58 * _GB,
        samples_bpt=2 * 1024**2,
    )
    ns._fake_current = 50 * _GB
    request = SimpleNamespace(prefill_eviction_retries=0)
    ns.requests = {"r": request}
    ns.config = SimpleNamespace(model_name="model-b", prefill_step_size=2048)
    ns._raise_prefill_eviction_if_available = (
        Scheduler._raise_prefill_eviction_if_available.__get__(ns, Scheduler)
    )
    # A packed forward only asks whether its rows fit.
    assert _call(ns, 2048, probe=True) < 2048
    assert request.prefill_eviction_retries == 0
    assert ns._throttle_notified_requests == set()


def test_adaptive_throttle_requests_eviction_before_shrinking():
    ns = _throttle_ctx(
        current=50 * _GB,
        hard=58 * _GB,
        samples_bpt=2 * 1024**2,
    )
    ns._fake_current = 50 * _GB
    request = SimpleNamespace(prefill_eviction_retries=0)
    ns.requests = {"r": request}
    ns.config = SimpleNamespace(model_name="model-b", prefill_step_size=2048)
    ns._raise_prefill_eviction_if_available = (
        Scheduler._raise_prefill_eviction_if_available.__get__(ns, Scheduler)
    )

    with pytest.raises(_PrefillEvictionNeeded) as exc:
        _call(ns, 2048)

    assert request.prefill_eviction_retries == 1
    assert exc.value.request.request_id == "r"
    assert exc.value.request.model_id == "model-b"
    assert exc.value.request.requested_tokens == 2048
    assert exc.value.request.reason == "adaptive_prefill_throttle"

    # A second pause is allowed: the first pass can be satisfied by a
    # marginal transient reclaim without ever reaching the durable rungs
    # (ANE bank release), so recurring pressure earns one more shot at the
    # ladder before the guard falls back to throttling for good.
    with pytest.raises(_PrefillEvictionNeeded):
        _call(ns, 2048)
    assert request.prefill_eviction_retries == 2

    # The third time the request does not loop on eviction; it throttles.
    result = _call(ns, 2048)
    assert result < 2048


def _guard_call(ns, n, kv_len=0, *, gathered_core=False):
    with (
        patch.object(sched_mod.mx, "get_active_memory", return_value=0),
        patch.object(sched_mod, "get_phys_footprint", return_value=ns._fake_current),
    ):
        return Scheduler._guard_prefill_chunk(
            ns,
            n,
            kv_len=kv_len,
            progress=0,
            loop_label="test",
            gathered_core=gathered_core,
        )


def _per_token(samples_bpt):
    """The throttle's effective per-token estimate for a seeded EWMA/last."""
    return samples_bpt * Scheduler._PREFILL_TRANSIENT_SAFETY


def test_throttle_noop_when_full_chunk_fits():
    """If the full requested chunk's predicted peak fits, it runs unchanged —
    even at a low baseline (gate is on predicted peak, not the watermark)."""
    hard = 40 * _GB
    # Small per-token transient (~1MB/tok): 2048 tokens ≈ 2.7GB, easily fits.
    ns = _throttle_ctx(current=int(hard * 0.5), hard=hard, samples_bpt=1024 * 1024)
    ns._fake_current = int(hard * 0.5)
    assert _call(ns, 2048, kv_len=5000) == 2048


def test_throttle_shrinks_big_chunk_from_low_baseline():
    """The regression that mattered: a huge per-token transient (MoE-like)
    must shrink the chunk even when current is well BELOW the soft watermark,
    and the result's predicted peak must fit the sizing target."""
    hard = 40 * _GB
    current = int(hard * 0.5)  # 20GB — below soft watermark (0.85*0.80*40=27.2GB)
    bpt = 18 * 1024 * 1024  # ~18 MB/token, matching the observed MoE prefill
    ns = _throttle_ctx(current=current, hard=hard, samples_bpt=bpt)
    ns._fake_current = current
    target = min(
        int(hard * Scheduler._PREFILL_HEADROOM_SAFETY),
        int(hard * Scheduler._PREFILL_ABORT_MARGIN),
    )
    n = _call(ns, 2048, kv_len=5000)
    assert n < 2048  # throttled despite low baseline
    assert n >= ns._prefill_min_chunk_tokens
    # The chosen chunk's predicted peak must fit under the sizing target.
    assert current + _per_token(bpt) * n <= target + _per_token(bpt)


@pytest.mark.parametrize("requested", [2048, 4096, 8192])
@pytest.mark.parametrize(("current_gb", "tier"), [(30, 1024), (35, 512)])
@pytest.mark.parametrize("fits", [2560, 2016, 640])
def test_wide_chunk_is_not_cut_below_a_default_step_that_fits(
    requested, current_gb, tier, fits
):
    """In the caution zone a wide request gets what a default one would."""
    hard = 40 * _GB
    current = current_gb * _GB
    headroom = int(hard * Scheduler._PREFILL_HEADROOM_SAFETY) - current
    bpt = headroom / (fits + 16) / Scheduler._PREFILL_TRANSIENT_SAFETY
    ns = _throttle_ctx(current=current, hard=hard, samples_bpt=bpt)
    ns._fake_current = current
    expected = 2048 if fits >= 2048 else min(fits, tier)
    assert _call(ns, requested, kv_len=5000) == expected


def _wide_pause_ctx():
    """A 4096-token chunk does not fit, a default step does."""
    hard = 40 * _GB
    current = 30 * _GB
    ns = _throttle_ctx(current=current, hard=hard, samples_bpt=1)
    ns._fake_current = current
    headroom = Scheduler._prefill_peak_target(ns) - current
    ns._predicted_chunk_transient = lambda n, *_, **__: headroom * n // 2560
    request = SimpleNamespace(prefill_eviction_retries=0, prefill_offload_pauses=0)
    ns.requests = {"r": request}
    ns.config = SimpleNamespace(model_name="model-b", prefill_step_size=2048)
    ns._raise_prefill_eviction_if_available = (
        Scheduler._raise_prefill_eviction_if_available.__get__(ns, Scheduler)
    )
    return ns, request


def test_wide_chunk_pauses_before_it_falls_back_to_the_default_step():
    """The fallback leaves the eviction pauses of a wide chunk alone."""
    ns, request = _wide_pause_ctx()
    for _ in range(Scheduler._MAX_PREFILL_EVICTION_RETRIES):
        with pytest.raises(_PrefillEvictionNeeded):
            _call(ns, 4096)
    assert _call(ns, 4096) == 2048

    # Without room for the default step the tier still applies.
    ns._fake_current += 4 * _GB
    assert _call(ns, 4096) == 512


@pytest.mark.parametrize("gathered", [False, True])
@pytest.mark.parametrize(("over", "expected"), [(0, 2048), (1, 1024)])
def test_default_step_after_a_wide_chunk_is_charged_its_whole_growth(
    over, expected, gathered
):
    """The rate of a wider chunk hides its fixed cost."""
    hard = 40 * _GB
    ns = _throttle_ctx(current=30 * _GB, hard=hard)
    ns._fake_current = 30 * _GB
    headroom = Scheduler._prefill_peak_target(ns) - ns._fake_current
    ns._prefill_transient_tracker.update(
        4096, headroom + over, gathered_core=gathered
    )
    assert _call(ns, 4096, gathered_core=gathered) == expected

    # A sample no wider than the default step already carries the fixed cost.
    ns._prefill_transient_tracker.update(
        2048, headroom // 2, gathered_core=gathered
    )
    assert _call(ns, 4096, gathered_core=gathered) == 2048


def test_first_wide_chunk_of_a_model_keeps_the_tier():
    """A static estimate alone does not lift the tier."""
    ns, _ = _wide_pause_ctx()
    ns._raise_prefill_eviction_if_available = lambda **_: None
    assert _call(ns, 4096) == 2048
    ns._prefill_transient_tracker.reset()
    assert _call(ns, 4096) == 1024
    assert _call(ns, 2048) == 2048


def test_wide_chunk_without_a_prediction_keeps_the_tier():
    """A default step is cut too when nothing predicts its peak."""
    ns, _ = _wide_pause_ctx()
    ns._predicted_chunk_transient = lambda *_, **__: 0.0
    ns._fake_current = 35 * _GB
    assert _call(ns, 2048) == _call(ns, 4096) == 512


@pytest.mark.parametrize("grid", [32, 256, 768, 1000])
@pytest.mark.parametrize("current_gb", [10, 30, 35])
def test_wide_chunk_keeps_the_default_step_on_its_grid(grid, current_gb):
    """The default step is rounded down to the grid, as the boundary split of
    a throttled span expects, and that split keeps it."""
    ns, request = _wide_pause_ctx()
    request.prefill_eviction_retries = Scheduler._MAX_PREFILL_EVICTION_RETRIES
    ns._prefill_min_chunk_tokens = grid
    ns._fake_current = current_gb * _GB
    headroom = Scheduler._prefill_peak_target(ns) - ns._fake_current
    ns._predicted_chunk_transient = lambda n, *_, **__: headroom * n // 2100
    aligned = 2048 // grid * grid
    chunk = _call(ns, 4096)
    assert aligned <= chunk <= 2100
    assert chunk % grid == 0
    assert aligned <= spread_throttled_chunk(chunk, 8192, grid) <= chunk


def test_short_chunk_is_not_raised_to_the_default_step():
    """The fallback is for wide requests, even if a wide chunk is priced lower."""
    ns, request = _wide_pause_ctx()
    fits = ns._predicted_chunk_transient
    ns._predicted_chunk_transient = lambda n, *_, **__: fits(n if n >= 2048 else 2 * n)
    with pytest.raises(_PrefillEvictionNeeded):
        _call(ns, 1500)
    request.prefill_eviction_retries = Scheduler._MAX_PREFILL_EVICTION_RETRIES
    assert _call(ns, 1500) <= 1024


def test_throttle_floors_at_min_chunk_when_over_ceiling():
    """At/over the cap, the smallest step is returned (the guard handles the
    rest)."""
    hard = 40 * _GB
    ns = _throttle_ctx(
        current=hard + _GB, hard=hard, samples_bpt=1_000_000, min_chunk=32
    )
    ns._fake_current = hard + _GB
    assert _call(ns, 2048, kv_len=5000) == 32


def test_throttle_emits_one_info_notice_per_request(caplog):
    """A throttled prefill has to be visible at the default log level.

    The per-chunk shrink line is DEBUG, so a request running an order of
    magnitude slower used to leave no trace in a normal server log — the
    gap that made a measured 2.6x slowdown undiagnosable. One INFO line
    per request, not per chunk: a 6k-token prompt floored at 32 tokens
    submits ~190 chunks.
    """
    hard = 40 * _GB
    ns = _throttle_ctx(
        current=hard + _GB, hard=hard, samples_bpt=1_000_000, min_chunk=32
    )
    ns._fake_current = hard + _GB

    with caplog.at_level(logging.INFO, logger="omlx.scheduler"):
        for _ in range(5):
            _call(ns, 2048, kv_len=5000)

    notices = [
        r
        for r in caplog.records
        if r.levelno == logging.INFO and "Prefill throttled" in r.getMessage()
    ]
    assert len(notices) == 1
    message = notices[0].getMessage()
    assert "chunk 2048 -> 32" in message
    assert "floor=32" in message


def test_throttle_notice_repeats_for_a_new_request():
    """The dedupe is per request id, not process-wide."""
    hard = 40 * _GB
    ns = _throttle_ctx(
        current=hard + _GB, hard=hard, samples_bpt=1_000_000, min_chunk=32
    )
    ns._fake_current = hard + _GB
    with (
        patch.object(sched_mod.mx, "get_active_memory", return_value=0),
        patch.object(sched_mod, "get_phys_footprint", return_value=ns._fake_current),
    ):
        for rid in ("r1", "r2"):
            Scheduler._adaptive_chunk_size(
                ns, 2048, request_id=rid, loop_label="test", kv_len=5000
            )
    assert ns._throttle_notified_requests == {"r1", "r2"}


def test_throttle_predictor_anchors_on_recent_measurement():
    """At large kv_len the per-token estimate must reflect the most RECENT
    measured transient (not a lagging long-run average) so chunks shrink
    enough to avoid the Metal-cap overshoot that crashed the server."""
    hard = 42 * _GB
    # Resident ~32GB (model + 122k-token KV), last chunk measured ~27MB/token.
    current = 32 * _GB
    bpt = 27 * 1024 * 1024
    ns = _throttle_ctx(current=current, hard=hard, samples_bpt=bpt)
    ns._fake_current = current
    n = _call(ns, 2048, kv_len=122_000)
    # Must shrink hard: the full 2048 chunk's transient (~54GB) is impossible.
    assert n < 2048
    assert n >= ns._prefill_min_chunk_tokens
    cap = int(hard * Scheduler._PREFILL_ABORT_MARGIN)
    # The chosen chunk's predicted peak stays under the margined physical cap.
    assert current + _per_token(bpt) * n <= cap + _per_token(bpt)


# --------------------------------------------------------------------------
# Scheduler._guard_prefill_chunk (the crash preventer)
# --------------------------------------------------------------------------


def test_guard_passes_through_when_chunk_fits():
    hard = 42 * _GB
    ns = _throttle_ctx(current=10 * _GB, hard=hard, samples_bpt=1024 * 1024)
    ns._fake_current = 10 * _GB
    assert _guard_call(ns, 512, kv_len=5000) == 512


def test_guard_shrinks_when_chunk_would_breach_cap():
    """A chunk predicted to breach the margined cap is shrunk to the largest
    safe size (after a reclaim), never raising while the floor still fits."""
    hard = 42 * _GB
    current = 30 * _GB
    bpt = 27 * 1024 * 1024
    # Reclaim doesn't free anything here (transient already cleared).
    ns = _throttle_ctx(current=current, hard=hard, samples_bpt=bpt, reclaim_to=current)
    ns._fake_current = current
    n = _guard_call(ns, 2048, kv_len=122_000)
    cap = int(hard * Scheduler._PREFILL_ABORT_MARGIN)
    assert n >= ns._prefill_min_chunk_tokens
    assert n < 2048
    assert current + _per_token(bpt) * n <= cap


def test_guard_raises_clean_error_when_even_floor_cannot_fit():
    """When resident alone is so high that even a min-chunk transient would
    breach the cap, the guard raises a CLEAN error that is NOT a 'Memory limit
    exceeded' string — so it fails fast instead of looping a doomed retry."""
    hard = 42 * _GB
    current = 41 * _GB  # resident already above the margined cap
    bpt = 27 * 1024 * 1024
    ns = _throttle_ctx(
        current=current, hard=hard, samples_bpt=bpt, reclaim_to=current
    )  # reclaim can't help
    ns._fake_current = current
    with pytest.raises(PrefillMemoryExceededError) as exc:
        _guard_call(ns, 256, kv_len=122_000)
    assert "too large for available memory" in str(exc.value)
    assert "Memory limit exceeded" not in str(exc.value)  # → fails fast, no requeue
    assert "prefill safety cap" in str(exc.value)
    assert "90% of effective ceiling 42.0GB" in str(exc.value)
    # The abort has to leave the user a knob, and it must point up the tier
    # ladder — "lower memory_guard_tier" shrinks the ceiling that just
    # rejected them.
    assert "Raise memory_guard_tier (safe → balanced → aggressive)" in str(exc.value)
    assert "lower memory_guard_tier" not in str(exc.value)
    assert exc.value.estimated_bytes is not None
    assert exc.value.limit_bytes == int(hard * Scheduler._PREFILL_ABORT_MARGIN)


def test_guard_rejection_logs_admission_terms_breakdown(caplog):
    """The Phase 0.1 diagnostic line (docs/qwen35-hardening-and-optimization.md)
    must break the admission bound down into its separate contributors on
    every rejection, so a rejection is diagnosable from one log line without
    re-deriving which term actually bound."""
    hard = 42 * _GB
    current = 41 * _GB
    bpt = 27 * 1024 * 1024
    ns = _throttle_ctx(current=current, hard=hard, samples_bpt=bpt, reclaim_to=current)
    ns._fake_current = current

    with caplog.at_level(logging.WARNING, logger="omlx.scheduler"):
        with pytest.raises(PrefillMemoryExceededError):
            _guard_call(ns, 256, kv_len=122_000)

    terms_records = [r for r in caplog.records if "admission terms" in r.getMessage()]
    assert len(terms_records) == 1
    msg = terms_records[0].getMessage()
    assert "current=" in msg
    assert "predicted_transient=" in msg
    assert "observed_max_bytes=" in msg
    assert "ane_prefill_transient_bytes=0.00GB" in msg  # ns.memory_monitor is None


def test_guard_requests_eviction_before_capacity_rejection():
    hard = 42 * _GB
    current = 41 * _GB
    bpt = 27 * 1024 * 1024
    ns = _throttle_ctx(current=current, hard=hard, samples_bpt=bpt, reclaim_to=current)
    ns._fake_current = current
    request = SimpleNamespace(prefill_eviction_retries=0)
    ns.requests = {"r": request}
    ns.config = SimpleNamespace(model_name="model-b")
    ns._raise_prefill_eviction_if_available = (
        Scheduler._raise_prefill_eviction_if_available.__get__(ns, Scheduler)
    )

    with pytest.raises(_PrefillEvictionNeeded) as exc:
        with (
            patch.object(sched_mod.mx, "get_active_memory", return_value=0),
            patch.object(sched_mod, "get_phys_footprint", return_value=current),
        ):
            Scheduler._guard_prefill_chunk(
                ns,
                256,
                kv_len=122_000,
                progress=0,
                loop_label="test",
                request_id="r",
            )

    assert request.prefill_eviction_retries == 1
    assert exc.value.request.reason == "prefill_safety_cap"


def test_guard_custom_margin_allows_95_percent_of_ceiling():
    """Custom tier propagates a looser prefill safety margin."""
    hard = 30 * _GB
    ns = _throttle_ctx(
        current=0,
        hard=hard,
        samples_bpt=1024 * 1024,
        abort_margin=0.95,
    )
    assert ns._prefill_abort_cap() == int(30 * _GB * 0.95)


def test_guard_recovers_after_reclaim_frees_memory():
    """If a reclaim drops resident back under the cap, the guard proceeds."""
    hard = 42 * _GB
    bpt = 1024 * 1024  # small per-token
    ns = _throttle_ctx(
        current=41 * _GB, hard=hard, samples_bpt=bpt, reclaim_to=20 * _GB
    )
    ns._fake_current = 41 * _GB
    n = _guard_call(ns, 512, kv_len=5000)
    assert n >= ns._prefill_min_chunk_tokens


# --------------------------------------------------------------------------
# Scheduler._predicted_chunk_transient
# --------------------------------------------------------------------------


def test_predicted_transient_takes_max_and_applies_safety():
    """The predictor takes the MAX of measured-last / EWMA / static and applies
    the safety factor — so it can't underestimate at growing kv_len."""
    monitor = _monitor(head_dim=192)
    ns = _throttle_ctx(
        current=0, hard=40 * _GB, samples_bpt=5 * 1024 * 1024, monitor=monitor
    )
    # static per-token at this kv_len: SDPA transient plus the chunk's KV growth.
    static = monitor.estimate_chunk_transient_bytes(1, 100_001)
    static += monitor.estimate_prompt_kv_bytes(1)
    measured = 5 * 1024 * 1024
    expected_per_token = max(measured, static) * Scheduler._PREFILL_TRANSIENT_SAFETY
    got = ns._predicted_chunk_transient(1, 100_000)
    assert got == pytest.approx(expected_per_token, rel=1e-6)


def test_predicted_transient_static_uses_candidate_chunk_size():
    """Static fallback must classify the actual prefill chunk, not query=1."""
    monitor = _monitor(head_dim=256)
    ns = _throttle_ctx(current=0, hard=40 * _GB, samples_bpt=None, monitor=monitor)
    n_tokens = 512
    kv_len = 100_000

    expected_static = monitor.estimate_chunk_transient_bytes(
        n_tokens, kv_len + n_tokens
    )
    expected_static += monitor.estimate_prompt_kv_bytes(n_tokens)
    expected = expected_static * Scheduler._PREFILL_TRANSIENT_SAFETY
    old_query_one_style = (
        monitor.estimate_chunk_transient_bytes(1, kv_len + 1)
        * n_tokens
        * Scheduler._PREFILL_TRANSIENT_SAFETY
    )

    got = ns._predicted_chunk_transient(n_tokens, kv_len)
    assert got == pytest.approx(expected, rel=1e-6)
    assert got > old_query_one_style


def test_predicted_transient_zero_without_signals():
    ns = _throttle_ctx(current=0, hard=40 * _GB, samples_bpt=None, monitor=None)
    assert ns._predicted_chunk_transient(4, 1000) == 0.0




def test_predicted_transient_drops_dense_ewma_when_qsa_static_is_cheaper():
    """A leftover dense last_delta must not refuse gathered QSA static."""
    from omlx.memory_monitor import make_prefill_memory_profile

    config = SimpleNamespace(
        model_type="qwen4_exp",
        num_hidden_layers=48,
        num_attention_heads=24,
        num_key_value_heads=2,
        head_dim=256,
        indexer_n_heads=4,
        indexer_head_dim=128,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        full_attention_interval=4,
        layer_types=None,
    )
    profile = make_prefill_memory_profile(config, compute_dtype_size=2)
    monitor = MemoryMonitor(max_kv_cache_memory=_GB, eviction_enabled=False)
    monitor.set_model_info(
        num_layers=48,
        num_kv_heads=2,
        head_dim=256,
        dtype_size=2,
        num_attention_heads=24,
        prefill_memory_profile=profile,
    )
    tracker = PrefillTransientTracker()
    tracker.update(4096, int(69.58 * _GB), gathered_core=False)
    ns = _throttle_ctx(current=0, hard=240 * _GB, samples_bpt=None, monitor=monitor)
    ns._prefill_transient_tracker = tracker
    predicted = ns._predicted_chunk_transient(4096, 233_472, gathered_core=True)
    dense_poison = 69.58 * _GB * Scheduler._PREFILL_TRANSIENT_SAFETY
    assert predicted < dense_poison / 8
    assert 147 * _GB + predicted < 214 * _GB
    # Recording the first gathered observation must not make the next
    # gathered chunk inherit the dense EWMA. Before the histories were split,
    # this second prediction jumped from ~5.47 GiB to ~64.96 GiB.
    tracker.update(
        4096,
        int(predicted / Scheduler._PREFILL_TRANSIENT_SAFETY),
        gathered_core=True,
    )
    next_predicted = ns._predicted_chunk_transient(4096, 233_472, gathered_core=True)
    assert next_predicted == pytest.approx(predicted, rel=1e-6)
    # Without gathered pricing, the larger of that gulp and dense fp32 static
    # pricing must bind.
    dense_predicted = ns._predicted_chunk_transient(4096, 233_472, gathered_core=False)
    dense_static = (
        monitor.estimate_chunk_transient_bytes(4096, 233_472 + 4096)
        + monitor.estimate_prompt_kv_bytes(4096)
    ) * Scheduler._PREFILL_TRANSIENT_SAFETY
    assert dense_predicted == pytest.approx(max(dense_poison, dense_static), rel=1e-3)


def test_qwen4_measured_excess_is_flat_not_scaled_to_the_next_chunk():
    monitor = _qwen4_monitor()
    tracker = PrefillTransientTracker()
    measured_tokens = 1600
    kv_len = 188_416
    measured_static = monitor.estimate_chunk_transient_bytes(
        measured_tokens, kv_len + measured_tokens, gathered_core=True
    ) + monitor.estimate_prompt_kv_bytes(measured_tokens)
    tracker.observe_flat_overhead(
        measured_tokens,
        20 * _GB,
        static_bytes=measured_static,
        gathered_core=True,
    )
    ns = _throttle_ctx(current=0, hard=240 * _GB, monitor=monitor)
    ns._prefill_transient_tracker = tracker

    candidate = 2048
    candidate_static = monitor.estimate_chunk_transient_bytes(
        candidate, kv_len + candidate, gathered_core=True
    ) + monitor.estimate_prompt_kv_bytes(candidate)
    predicted = ns._predicted_chunk_transient(candidate, kv_len, gathered_core=True)

    assert predicted == pytest.approx(
        candidate_static * Scheduler._PREFILL_TRANSIENT_SAFETY
        + tracker.flat_overhead_charge_for(True)
    )
    assert predicted < 20 * _GB / measured_tokens * candidate


def test_flat_overhead_throttle_keeps_the_chunk_its_prediction_fits():
    """Weights above the soft watermark put every chunk in a tier. Flat-overhead
    profiles size from their static profile and measured overhead, so a
    throttled chunk keeps the largest size that fits instead of a tier."""
    hard = 114 * _GB
    ns = _throttle_ctx(current=0, hard=hard, monitor=_qwen4_monitor())
    target = Scheduler._prefill_peak_target(ns)
    ns._fake_current = int(
        target - ns._predicted_chunk_transient(4096, 0, gathered_core=True)
    )
    assert ns._fake_current > ns._memory_limit_bytes * ns._prefill_safe_zone_ratio
    fits = Scheduler._largest_fitting_prefill_chunk(
        ns, 8192, 32, target - ns._fake_current, 0, gathered_core=True
    )
    assert 4096 <= fits < 8192
    assert _call(ns, 8192, gathered_core=True) == fits

    # A model sized by its EWMA is cut to the default step at the same usage.
    per_token = (target - ns._fake_current) / 4096 / Scheduler._PREFILL_TRANSIENT_SAFETY
    generic = _throttle_ctx(current=0, hard=hard, samples_bpt=per_token)
    generic._fake_current = ns._fake_current
    assert _call(generic, 8192) == generic.config.prefill_step_size


def test_qwen4_released_overhead_does_not_shrink_chunks_to_the_floor():
    """Replay sequential 34K-token prompts on a 128 GB M5 Max. Every pool clear
    re-armed the overhead an 8192-token chunk had shown, so each later chunk
    was charged it and the prefill ran at 32 tokens, and admission priced the
    32-token floor chunk at 2.9 GB. A chunk is charged what was measured up to
    its width."""
    ns = _throttle_ctx(current=0, hard=117.5 * _GB, monitor=_qwen4_monitor())
    for n_tokens, kv_len, delta_mb in (
        (8192, 0, 5130),
        (2048, 8192, 1580),
        (32, 10240, 148),
    ):
        Scheduler._record_chunk_transient(
            ns,
            n_tokens,
            0,
            delta_mb * 1024**2,
            request_id="earlier",
            loop_label="incident-replay",
            kv_len=kv_len,
            requested_step=8192,
            gathered_core=True,
        )
    ns._prefill_transient_tracker.record_flat_reclaim(8 * _GB)
    ns._fake_current = int(102.65 * _GB)

    assert _call(ns, 7552, kv_len=17024, gathered_core=True) >= 2048
    assert ns._admission_transient_bound(32, 34_000, gathered_core=True) < _GB / 2


@pytest.mark.parametrize(
    ("markers", "predicted", "expected"),
    [([], True, True), ([True, True], False, True), ([True, False], True, False)],
)
def test_qwen4_actual_route_uses_cache_markers_or_prediction(
    markers, predicted, expected
):
    cache = [SimpleNamespace(_omlx_last_prefill_gathered=value) for value in markers]
    assert Scheduler._qwen4_actual_gathered_pricing(cache, predicted) is expected


def test_qwen4_mask_dense_chunk_does_not_poison_gathered_admission():
    """Replay the 143k false rejection from the live server log."""
    monitor = _qwen4_monitor()
    ns = _throttle_ctx(current=84.27 * _GB, hard=121.6 * _GB, monitor=monitor)
    actual = Scheduler._qwen4_actual_gathered_pricing(
        [SimpleNamespace(_omlx_last_prefill_gathered=False)], True
    )

    Scheduler._record_chunk_transient(
        ns,
        2048,
        0,
        int(28_164.64 * 1024**2),
        request_id="dense-prefix",
        loop_label="incident-replay",
        kv_len=126_976,
        requested_step=2048,
        gathered_core=actual,
    )

    tracker = ns._prefill_transient_tracker
    assert tracker.flat_overhead_bytes_for(False) > 0
    assert tracker.flat_overhead_bytes_for(True) == 0

    # The 26 GB retained pool is already in current footprint, so the next
    # dense chunk pays only its static profile. If a clear really releases
    # 12.5 GB, only that released portion becomes a one-shot charge.
    dense_retained = ns._predicted_chunk_transient(2048, 141_312, gathered_core=False)
    static_prediction = (
        monitor.estimate_chunk_transient_bytes(2048, 143_360, gathered_core=False)
        + monitor.estimate_prompt_kv_bytes(2048)
    ) * Scheduler._PREFILL_TRANSIENT_SAFETY
    assert dense_retained == pytest.approx(static_prediction)
    tracker.record_flat_reclaim(int(12.5 * _GB))
    dense_reallocation = ns._predicted_chunk_transient(
        2048, 141_312, gathered_core=False
    )
    assert dense_reallocation == pytest.approx(
        static_prediction + tracker.flat_overhead_charge_for(False)
    )
    assert tracker.flat_overhead_charge_for(False) <= 12.5 * _GB

    gathered_floor = ns._predicted_chunk_transient(32, 142_784, gathered_core=True)
    assert 84.27 * _GB + gathered_floor < 0.90 * 121.6 * _GB


def test_non_qwen4_prediction_keeps_existing_measured_rate_behavior():
    monitor = _monitor(head_dim=192)
    tracker = PrefillTransientTracker()
    tracker.update(1600, 20 * _GB)
    ns = _throttle_ctx(current=0, hard=240 * _GB, monitor=monitor)
    ns._prefill_transient_tracker = tracker

    predicted = ns._predicted_chunk_transient(2048, 188_416)

    assert predicted >= 20 * _GB / 1600 * 2048


def test_qwen4_route_and_reclaim_accounting_are_model_scoped():
    generic = SimpleNamespace(
        memory_monitor=_monitor(head_dim=192),
        _prefill_transient_tracker=MagicMock(),
    )
    qwen4 = SimpleNamespace(memory_monitor=_qwen4_monitor())

    assert not Scheduler._qwen4_prefill_accounting_enabled(generic)
    assert Scheduler._qwen4_prefill_accounting_enabled(qwen4)
    generic._stream = None
    with patch.object(sched_mod, "_sync_and_clear_cache"):
        Scheduler._clear_cache(generic)
    generic._prefill_transient_tracker.record_flat_reclaim.assert_not_called()


def test_adaptive_throttle_charges_recently_reclaimed_footprint():
    """A pool drop must remain priced until the next chunk reallocates it."""
    static_prediction = 11.18 * _GB
    released = 6.34 * _GB
    monitor = SimpleNamespace(
        estimate_chunk_transient_bytes=lambda _n, _kv, *, gathered_core=False: (
            static_prediction / Scheduler._PREFILL_TRANSIENT_SAFETY
        ),
        estimate_prompt_kv_bytes=lambda _n: 0,
    )
    ns = _throttle_ctx(
        current=97.23 * _GB,
        hard=119.17 * _GB,
        soft_ratio=110.23 / 119.17,
        monitor=monitor,
        abort=200 * _GB,
    )
    ns._prefill_headroom_safety = 110.23 / 119.17
    ns._fake_current = 97.23 * _GB
    ns.requests = {}
    ns.config = SimpleNamespace(model_name="model-b", prefill_step_size=2048)
    ns._raise_prefill_eviction_if_available = (
        Scheduler._raise_prefill_eviction_if_available.__get__(ns, Scheduler)
    )
    ns._record_chunk_transient = Scheduler._record_chunk_transient.__get__(
        ns, Scheduler
    )

    assert _call(ns, 2048, kv_len=147_680) == 2048

    ns._record_chunk_transient(
        512,
        100 * _GB,
        100 * _GB - released,
        request_id="r",
        loop_label="test",
        requested_step=512,
    )

    assert _call(ns, 2048, kv_len=147_680) < 2048


@pytest.mark.parametrize("gathered_core", [False, True])
@pytest.mark.parametrize("path", ["adaptive", "guard", "adaptive_then_guard"])
def test_generic_chunk_sizing_preserves_fixed_reclaim_charge(path, gathered_core):
    """Shrinking token-scaled work must not discount released pool bytes."""
    mib = 1024**2
    hard = 20 * _GB
    cap = int(hard * Scheduler._PREFILL_ABORT_MARGIN)
    current = cap - 1000 * mib
    ns = _throttle_ctx(
        current=current,
        hard=hard,
        monitor=_monitor(head_dim=128),
        min_chunk=32,
    )
    ns._fake_current = current
    ns._prefill_transient_tracker.record_reclaim(960 * mib)

    chosen = 512
    if path != "guard":
        chosen = _call(ns, chosen, kv_len=90000, gathered_core=gathered_core)
    if path != "adaptive":
        chosen = _guard_call(ns, chosen, kv_len=90000, gathered_core=gathered_core)

    # Use the unchanged production admission predictor for each legal width.
    # The full requested width cannot fit; the floor and smaller widths can.
    fitting = [
        n
        for n in range(32, 513, 32)
        if ns._admission_transient_bound(n, 90000, gathered_core=gathered_core)
        <= cap - current
    ]
    assert fitting and max(fitting) < 512
    assert chosen == max(fitting)
    assert (
        current
        + ns._admission_transient_bound(chosen, 90000, gathered_core=gathered_core)
        <= cap
    )


@pytest.mark.parametrize("gathered_core", [False, True])
def test_generic_reclaim_that_cannot_fit_still_aborts(gathered_core):
    """Searching smaller chunks cannot evade a size-independent charge."""
    mib = 1024**2
    hard = 20 * _GB
    cap = int(hard * Scheduler._PREFILL_ABORT_MARGIN)
    current = cap - 1000 * mib
    ns = _throttle_ctx(
        current=current, hard=hard, monitor=_monitor(head_dim=128), min_chunk=32
    )
    ns._fake_current = current
    ns._prefill_transient_tracker.record_reclaim(1001 * mib)

    chosen = _call(ns, 512, kv_len=90000, gathered_core=gathered_core)
    assert chosen == 32
    with pytest.raises(PrefillMemoryExceededError):
        _guard_call(ns, chosen, kv_len=90000, gathered_core=gathered_core)


@pytest.mark.parametrize("path", ["adaptive", "guard"])
@pytest.mark.parametrize("budget_tokens", [32, 63, 64, 511, 512, 513])
def test_generic_linear_chunk_sizing_keeps_grid_and_exact_fits(path, budget_tokens):
    """A linear predictor keeps its previous sizes."""
    hard = 20 * _GB
    cap = int(hard * Scheduler._PREFILL_ABORT_MARGIN)
    # A 10-byte observation produces an exactly representable 13-byte
    # prediction after safety, making cap equality independent of rounding.
    current = cap - budget_tokens * 13
    ns = _throttle_ctx(current=current, hard=hard, samples_bpt=10, min_chunk=32)
    ns._fake_current = current
    call = _call if path == "adaptive" else _guard_call
    chosen = call(ns, 512)

    expected = min(512, budget_tokens) // 32 * 32
    assert chosen == expected
    assert current + ns._admission_transient_bound(chosen, 0) <= cap


@pytest.mark.parametrize(
    ("requested", "reclaim_mib"),
    [(1, 100), (16, 100), (31, 100), (500, 2000), (513, 2000)],
)
def test_generic_guard_keeps_requested_width_after_reclaim(requested, reclaim_mib):
    """Successful reclaim preserves a fitting tail or off-grid full slice."""
    mib = 1024**2
    hard = 20 * _GB
    cap = int(hard * Scheduler._PREFILL_ABORT_MARGIN)
    ns = _throttle_ctx(
        current=cap,
        hard=hard,
        samples_bpt=2 * mib,
        min_chunk=32,
        reclaim_to=cap - reclaim_mib * mib,
    )
    ns._fake_current = cap

    chosen = _guard_call(ns, requested)

    assert ns._fake_current == cap - reclaim_mib * mib
    assert chosen == requested
    assert ns._fake_current + ns._admission_transient_bound(chosen, 0) <= cap


def test_predicted_transient_does_not_double_count_reclaim_covered_by_raw():
    """A conservative raw-last sample may already cover pool reallocation."""
    raw_prediction = 11.83 * _GB
    static_prediction = 4.11 * _GB
    released = 6.86 * _GB
    raw_per_token = raw_prediction / (512 * Scheduler._PREFILL_TRANSIENT_SAFETY)
    monitor = SimpleNamespace(
        estimate_chunk_transient_bytes=lambda _n, _kv, *, gathered_core=False: (
            static_prediction / Scheduler._PREFILL_TRANSIENT_SAFETY
        ),
        estimate_prompt_kv_bytes=lambda _n: 0,
    )
    ns = _throttle_ctx(
        current=99.12 * _GB,
        hard=118.71 * _GB,
        samples_bpt=raw_per_token,
        monitor=monitor,
    )
    ns._record_chunk_transient = Scheduler._record_chunk_transient.__get__(
        ns, Scheduler
    )
    ns._record_chunk_transient(
        512,
        100 * _GB,
        100 * _GB - released,
        request_id="r",
        loop_label="test",
        requested_step=512,
    )

    predicted = ns._predicted_chunk_transient(512, 186_368)

    assert predicted == pytest.approx(raw_prediction)


def test_sub_floor_tail_release_is_charged():
    """A release on a tail below min_chunk still feeds the reclaim ledger."""
    released = 6 * _GB
    ns = _throttle_ctx(current=97 * _GB, hard=119 * _GB)
    ns._record_chunk_transient = Scheduler._record_chunk_transient.__get__(
        ns, Scheduler
    )

    ns._record_chunk_transient(
        17,
        100 * _GB,
        100 * _GB - released,
        request_id="r",
        loop_label="test",
        requested_step=2048,
    )

    assert ns._prefill_transient_tracker.recent_reclaim_bytes == released


def test_skipped_positive_sample_clears_reclaim_charge():
    """Any positive delta drops the charge, even on EWMA-skipped samples."""
    released = 6 * _GB
    ns = _throttle_ctx(current=97 * _GB, hard=119 * _GB)
    ns._record_chunk_transient = Scheduler._record_chunk_transient.__get__(
        ns, Scheduler
    )
    ns._record_chunk_transient(
        512,
        100 * _GB,
        100 * _GB - released,
        request_id="r",
        loop_label="test",
        requested_step=512,
    )
    assert ns._prefill_transient_tracker.recent_reclaim_bytes == released

    # Positive growth on a sub-floor tail is excluded from the EWMA but the
    # footprint recovered, so the one-shot charge must not stay armed.
    ns._record_chunk_transient(
        17,
        94 * _GB,
        99 * _GB,
        request_id="r",
        loop_label="test",
        requested_step=2048,
    )
    assert ns._prefill_transient_tracker.recent_reclaim_bytes == 0


def test_speed_partial_positive_clears_reclaim_charge():
    """Speed-priority partial chunks also confirm reallocation."""
    released = 6 * _GB
    ns = _throttle_ctx(current=97 * _GB, hard=119 * _GB)
    ns._prefill_speed_priority = True
    ns._record_chunk_transient = Scheduler._record_chunk_transient.__get__(
        ns, Scheduler
    )
    ns._record_chunk_transient(
        512,
        100 * _GB,
        100 * _GB - released,
        request_id="r",
        loop_label="test",
        requested_step=512,
    )
    assert ns._prefill_transient_tracker.recent_reclaim_bytes == released

    ns._record_chunk_transient(
        256,
        94 * _GB,
        99 * _GB,
        request_id="r",
        loop_label="test",
        requested_step=512,
    )
    assert ns._prefill_transient_tracker.recent_reclaim_bytes == 0


def test_record_chunk_transient_skips_tail_samples():
    tracker = PrefillTransientTracker()
    ns = SimpleNamespace(
        _prefill_min_chunk_tokens=256,
        _prefill_transient_tracker=tracker,
    )
    ns._record_chunk_transient = Scheduler._record_chunk_transient.__get__(
        ns, Scheduler
    )

    ns._record_chunk_transient(
        64,
        0,
        32 * 1024**2,
        request_id="req-tail",
        loop_label="unit",
    )
    assert tracker.samples == 0

    ns._record_chunk_transient(
        256,
        0,
        32 * 1024**2,
        request_id="req-full",
        loop_label="unit",
    )
    assert tracker.samples == 1
    assert tracker.last_delta_bytes == 32 * 1024**2


def test_record_chunk_transient_marks_floor_samples_only():
    """Only floor-size chunks may feed the observed max the admission
    charge uses; big-chunk transients stay EWMA-only."""
    tracker = PrefillTransientTracker()
    ns = SimpleNamespace(
        _prefill_min_chunk_tokens=32,
        _prefill_transient_tracker=tracker,
    )
    ns._record_chunk_transient = Scheduler._record_chunk_transient.__get__(
        ns, Scheduler
    )

    # First sample is always excluded from the max (seed noise).
    ns._record_chunk_transient(32, 0, 100, request_id="r", loop_label="unit")
    # Big chunk: EWMA only, never the max.
    ns._record_chunk_transient(2048, 0, 3 * 1024**3, request_id="r", loop_label="unit")
    assert tracker.observed_max_bytes == 0
    # Floor chunk: enters the max.
    ns._record_chunk_transient(32, 0, 200 * 1024**2, request_id="r", loop_label="unit")
    assert tracker.observed_max_bytes == 200 * 1024**2


def test_record_chunk_transient_skips_partial_speed_sample():
    """A speed tail must not replace the last representative full step."""
    tracker = PrefillTransientTracker()
    ns = SimpleNamespace(
        _prefill_min_chunk_tokens=32,
        _prefill_speed_priority=True,
        _prefill_transient_tracker=tracker,
        _PREFILL_TRANSIENT_SAFETY=Scheduler._PREFILL_TRANSIENT_SAFETY,
        memory_monitor=None,
    )
    ns._record_chunk_transient = Scheduler._record_chunk_transient.__get__(
        ns, Scheduler
    )

    full_delta = 512 * 1024**2
    ns._record_chunk_transient(
        2048,
        0,
        full_delta,
        request_id="req-full",
        loop_label="unit",
        requested_step=2048,
    )
    baseline_ewma = tracker.bytes_per_token

    ns._record_chunk_transient(
        185,
        0,
        int(10497.1 * 1024 * 185),
        request_id="req-tail",
        loop_label="unit",
        requested_step=2048,
    )

    assert tracker.samples == 1
    assert tracker.bytes_per_token == baseline_ewma
    assert tracker.last_n_tokens == 2048
    assert tracker.last_delta_bytes == full_delta
    predicted = Scheduler._predicted_chunk_transient(ns, 2048, 65_000)
    assert predicted == pytest.approx(full_delta * Scheduler._PREFILL_TRANSIENT_SAFETY)


def test_record_chunk_transient_keeps_full_speed_spike_as_last_sample():
    """A same-size spike protects the next full step until its prefill ends."""
    tracker = PrefillTransientTracker()
    owner = SimpleNamespace(status=RequestStatus.WAITING)
    ns = SimpleNamespace(
        _prefill_min_chunk_tokens=32,
        _prefill_speed_priority=True,
        _prefill_transient_tracker=tracker,
        _PREFILL_TRANSIENT_SAFETY=Scheduler._PREFILL_TRANSIENT_SAFETY,
        memory_monitor=None,
        requests={"req-spike": owner},
    )
    ns._record_chunk_transient = Scheduler._record_chunk_transient.__get__(
        ns, Scheduler
    )

    ns._record_chunk_transient(
        2048,
        0,
        256 * 1024**2,
        request_id="req-baseline",
        loop_label="unit",
        requested_step=2048,
    )
    spike = 3 * 1024**3
    ns._record_chunk_transient(
        2048,
        0,
        spike,
        request_id="req-spike",
        loop_label="unit",
        requested_step=2048,
    )

    assert tracker.samples == 2
    assert tracker.last_n_tokens == 2048
    assert tracker.last_delta_bytes == spike
    safety = Scheduler._PREFILL_TRANSIENT_SAFETY
    predicted = Scheduler._predicted_chunk_transient(ns, 2048, 0)
    assert predicted == pytest.approx(spike * safety)

    owner.status = RequestStatus.RUNNING
    predicted = Scheduler._predicted_chunk_transient(ns, 2048, 0)
    assert predicted == pytest.approx(256 * 1024**2 * safety)


def test_record_chunk_transient_keeps_partial_context_sample():
    """Context priority still learns from adaptively reduced chunks."""
    tracker = PrefillTransientTracker()
    ns = SimpleNamespace(
        _prefill_min_chunk_tokens=32,
        _prefill_speed_priority=False,
        _prefill_transient_tracker=tracker,
    )
    ns._record_chunk_transient = Scheduler._record_chunk_transient.__get__(
        ns, Scheduler
    )

    partial_delta = 128 * 1024**2
    ns._record_chunk_transient(
        512,
        0,
        partial_delta,
        request_id="req-context",
        loop_label="unit",
        requested_step=2048,
    )

    assert tracker.samples == 1
    assert tracker.last_n_tokens == 512
    assert tracker.last_delta_bytes == partial_delta


def test_chunk_backpressure_holds_mlx_at_the_peak_target(monkeypatch):
    """While a chunk runs, MLX memory is capped at the guard's peak target."""
    calls = []
    monkeypatch.setattr(
        sched_mod, "set_chunk_memory_limit", lambda owner, limit: calls.append(limit)
    )
    ns = _throttle_ctx(current=30 * _GB, hard=50 * _GB)
    ns._prefill_memory_guard = True
    ns._last_mlx_active_memory_bytes = 20 * _GB
    ns._current_usage_bytes = lambda: 30 * _GB
    target = Scheduler._prefill_peak_target(ns)

    with Scheduler._chunk_backpressure(ns):
        assert calls == [20 * _GB + target - 30 * _GB]
    assert calls[-1] is None

    # Past the target, the chunk still gets the floor instead of a stall.
    calls.clear()
    ns._current_usage_bytes = lambda: target + _GB
    with Scheduler._chunk_backpressure(ns):
        pass
    assert calls == [20 * _GB + Scheduler._CHUNK_BACKPRESSURE_FLOOR_BYTES, None]


def _filled_caches():
    from mlx_lm.models.cache import CacheList, KVCache, RotatingKVCache

    from omlx.patches.deepseek_v4.cache_extras import PoolingCache

    mx = sched_mod.mx
    keys = mx.arange(2 * 3 * 4, dtype=mx.float16).reshape(1, 2, 3, 4)
    kv, inner, rotating = KVCache(), KVCache(), RotatingKVCache(max_size=8)
    for c in (kv, inner, rotating):
        c.update_and_fetch(keys, keys)
    pool = PoolingCache(4)
    pool.update_and_fetch(mx.ones((1, 1, 4), dtype=mx.float16))
    return keys, kv, inner, rotating, pool, [kv, CacheList(inner, pool), rotating]


def _reserve_ctx(
    *, current=0, pool=0, cap=0, floor_transient=0, headroom=1.0, busy=False
):
    mx = sched_mod.mx
    charged = []
    return SimpleNamespace(
        charged=charged,
        running={"other": object()} if busy else {},
        _stream=mx.default_stream(mx.default_device()),
        _last_mlx_cache_memory_bytes=pool,
        _memory_hard_limit_bytes=cap,
        _prefill_headroom_safety=headroom,
        _PREFILL_HEADROOM_SAFETY=Scheduler._PREFILL_HEADROOM_SAFETY,
        _prefill_abort_cap=lambda: 0,
        _current_usage_bytes=lambda: current,
        _prefill_min_chunk_tokens=32,
        _admission_transient_bound=lambda n, kv_len, **kwargs: (
            charged.append(n) or floor_transient
        ),
    )


def test_prefill_reserve_sizes_growing_caches_once():
    """KV caches, including CacheList members, grow once and then fill in place."""
    mx = sched_mod.mx
    keys, kv, inner, rotating, pool, caches = _filled_caches()
    ns = _reserve_ctx()

    with patch.object(sched_mod, "_sync_and_clear_cache") as clear:
        assert Scheduler._reserve_prefill_capacity(ns, caches, 600) == 3
    # One release per grown cache, so a restored prefix is never held twice.
    assert clear.call_count == 3
    for c in (kv, inner):
        assert c.keys.shape[2] == c.values.shape[2] == 768
        assert c.offset == 3
        assert bool(mx.array_equal(c.keys[..., :3, :], keys))
    assert pool._pool_buf.shape[1] == 150
    assert rotating.keys.shape[2] == 3

    buffer = kv.keys
    kv.update_and_fetch(keys, keys)
    assert kv.keys is buffer
    assert Scheduler._reserve_prefill_capacity(ns, caches, 600) == 0


def test_prefill_reserve_adds_decode_headroom_for_long_prompts():
    mx = sched_mod.mx
    keys, kv, inner, rotating, pool, caches = _filled_caches()
    ns = _reserve_ctx()

    with patch.object(sched_mod, "_sync_and_clear_cache"):
        assert Scheduler._reserve_prefill_capacity(ns, caches, 290_000) == 3
    for c in (kv, inner):
        assert c.keys.shape[2] == c.values.shape[2] == 290_048 + 4352
        assert c.offset == 3
        assert bool(mx.array_equal(c.keys[..., :3, :], keys))
    assert pool._pool_buf.shape[1] == (290_000 + 4352) // 4
    assert rotating.keys.shape[2] == 3
    per_token = (kv.keys.nbytes + kv.values.nbytes) // kv.keys.shape[2]
    assert sched_mod._reserved_spare_bytes([kv]) == (294_400 - 3) * per_token
    assert sched_mod._reserved_spare_bytes([kv], 290_000) == (290_048 - 3) * per_token
    assert Scheduler._reserve_prefill_capacity(ns, caches, 290_000) == 0


def test_prefill_reserve_drops_decode_headroom_without_room_for_a_chunk():
    cap = 10 * _GB
    _, kv, _, _, _, caches = _filled_caches()
    per_token = (kv.keys.nbytes + kv.values.nbytes) // kv.keys.shape[2]
    exact = 2 * (290_048 - 256) * per_token
    pool = caches[1].caches[1]
    hook = pool.prefill_capacity_bytes(290_000)
    spare = 2 * 4352 * per_token + pool.prefill_capacity_bytes(294_352) - hook

    for room, capacity in ((1024, 290_048), (8192, 290_048 + 4352)):
        _, kv, _, _, _, caches = _filled_caches()
        ns = _reserve_ctx(
            current=cap - exact - hook - spare - room, cap=cap, floor_transient=4096
        )
        with patch.object(sched_mod, "_sync_and_clear_cache"):
            assert Scheduler._reserve_prefill_capacity(ns, caches, 290_000) == 3
        assert kv.keys.shape[2] == capacity


def test_prefill_reserve_keeps_room_for_a_floor_chunk():
    """With other requests in flight, a reserve that would starve their next
    chunk falls back to growth; a lone prompt only has to fit itself."""
    _, kv, _, _, pool, caches = _filled_caches()
    # The reserve itself (~34KB) fits under the cap; the floor chunk does not.
    ns = _reserve_ctx(
        current=10 * _GB - 1024**2, cap=10 * _GB, floor_transient=1024**2, busy=True
    )

    with patch.object(sched_mod, "_sync_and_clear_cache") as clear:
        assert Scheduler._reserve_prefill_capacity(ns, caches, 600) == 0
    clear.assert_not_called()
    assert ns.charged == [32]
    assert kv.keys.shape[2] == 256
    assert pool._pool_buf.shape[1] == 1

    # The reserve must fit under the peak target (hard x headroom), not the
    # hard limit.
    ns = _reserve_ctx(current=9.5 * _GB, cap=10 * _GB, headroom=0.9)
    with patch.object(sched_mod, "_sync_and_clear_cache"):
        assert Scheduler._reserve_prefill_capacity(ns, caches, 600) == 0

    ns = _reserve_ctx(current=10 * _GB - 1024**2, cap=10 * _GB, floor_transient=1024**2)
    with patch.object(sched_mod, "_sync_and_clear_cache"):
        assert Scheduler._reserve_prefill_capacity(ns, caches, 600) == 3


def test_prefill_reserve_releases_a_pool_that_blocks_it():
    _, kv, _, _, pool, caches = _filled_caches()
    usage = [10 * _GB]
    ns = _reserve_ctx(pool=_GB, cap=10 * _GB)
    ns._current_usage_bytes = lambda: usage[0]

    def release(stream=None):
        usage[0] = 9 * _GB

    with patch.object(sched_mod, "_sync_and_clear_cache", side_effect=release):
        assert Scheduler._reserve_prefill_capacity(ns, caches, 600) == 3
    assert kv.keys.shape[2] == 768
    assert pool._pool_buf.shape[1] == 150


@pytest.mark.parametrize(
    ("monitor", "expected_gathered"),
    [(_qwen4_monitor(), True), (_monitor(head_dim=192), False)],
)
def test_step_prefill_reclaims_before_first_guard(monitor, expected_gathered):
    events = []
    request = SimpleNamespace(request_id="req-prefill")
    state = _PrefillState(
        request=request,
        cache=[SimpleNamespace(state=None, _omlx_last_prefill_gathered=True)],
        tokens_remaining=sched_mod.mx.array([[1, 2, 3]]),
        last_token=[4],
        tokens_processed=0,
        base_size=0,
        emitted_boundaries={},
        boundary_enabled=False,
        block_size=0,
        total_length=4,
    )
    ns = SimpleNamespace(
        config=SimpleNamespace(prefill_step_size=2, model_name="qwen4"),
        memory_monitor=monitor,
        _stream="stream",
        _memory_limit_bytes=0,
        _glm_dsa_adaptive_prefill=None,
        model=lambda *args, **kwargs: events.append("model"),
        _supports_skip_lm_head=lambda: False,
        _adaptive_chunk_size=lambda n, **kwargs: events.append("adaptive") or n,
        _guard_prefill_chunk=lambda n, **kwargs: events.append("guard") or n,
        _default_step_fallback=(0, 0),
        _record_chunk_transient=MagicMock(),
        _maybe_record_fixed_state_bytes=MagicMock(),
        _note_memory_admission_progress=MagicMock(),
        _reserve_qsa_index_capacity=MagicMock(),
    )
    ns.running = {}
    ns._pool_release = None
    ns._decode_fairness = True
    ns._decode_time_owed_s = 0.0
    ns._decode_activity_key = "test-engine"
    ns._prefill_tps_best = None
    for _name in (
        "_prefill_step_size_for_progress",
        "_base_prefill_step_size",
        "_contended_prefill_cap",
        "_decode_contention",
        "_others_decoding",
        "_should_clear_after_chunk",
        "_accrue_decode_debt",
        "_dflash_prefill_capture",
        "_dflash_seed_prefill",
    ):
        setattr(ns, _name, getattr(Scheduler, _name).__get__(ns, Scheduler))
    ns._step_prefill_chunk = Scheduler._step_prefill_chunk.__get__(ns, Scheduler)
    ns._qwen4_text_gathered_pricing = Scheduler._qwen4_text_gathered_pricing.__get__(
        ns, Scheduler
    )

    with (
        patch.object(
            sched_mod,
            "_sync_and_clear_cache",
            side_effect=lambda stream=None: events.append("sync"),
        ),
        patch.object(sched_mod.mx, "stream"),
        patch.object(sched_mod.mx, "eval", lambda *args: events.append("eval")),
        patch.object(
            sched_mod.mx,
            "get_active_memory",
            side_effect=[10 * _GB, 10 * _GB + 64, 10 * _GB + 64],
        ),
        patch.object(
            sched_mod.mx,
            "get_cache_memory",
            side_effect=[0, 0, 2 * _GB, 2 * _GB, 2 * _GB],
        ),
        # The previous chunk's released pool still sits in both ledgers, so
        # only the MLX counters show this chunk's growth.
        patch.object(sched_mod, "get_phys_footprint", return_value=41 * _GB),
        patch.object(sched_mod, "get_graphics_footprint", return_value=40 * _GB),
        patch.object(
            Scheduler,
            "_reserve_prefill_capacity",
            lambda self, cache, tokens, rid=None: events.append(("reserve", tokens)),
        ),
    ):
        done = ns._step_prefill_chunk(state)

    assert done is False
    # The whole prompt (3 prefill tokens plus the last) is reserved before
    # the first guard reads current usage.
    assert events[:4] == ["sync", ("reserve", 4), "adaptive", "guard"]
    ns._record_chunk_transient.assert_called_once_with(
        2,
        11 * _GB,
        13 * _GB + 64,
        request_id="req-prefill",
        loop_label="chunked_step",
        kv_len=0,
        requested_step=2,
        gathered_core=expected_gathered,
        unowned_pool_bytes=0,
    )


# --------------------------------------------------------------------------
# Scheduler._requeue_or_fail_prefill
# --------------------------------------------------------------------------


def _requeue_ctx():
    """Minimal stand-in for the requeue helper's scheduler state."""
    from collections import deque

    ns = SimpleNamespace(
        requests={},
        waiting=deque(),
        _specprefill_active_request_id=None,
        model=SimpleNamespace(),  # no _language_model attr → rope restore skipped
        _MAX_PREFILL_OOM_RETRIES=2,
        _reclaim_prefill_headroom=lambda: 0,
    )
    ns._requeue_prefill_retry = Scheduler._requeue_prefill_retry.__get__(ns, Scheduler)
    return ns


def _fake_request(rid="req-1"):
    return SimpleNamespace(
        request_id=rid,
        prefill_oom_retries=0,
        prompt_token_ids=[1, 2, 3, 4],
        status=None,
        batch_uid="u",
        prompt_cache=object(),
        cached_tokens=128,
        remaining_tokens=None,
        block_table=object(),
        shared_prefix_blocks=2,
        output_token_ids=[9],
        output_text="x",
        num_computed_tokens=10,
        _extracted_cache=object(),
        _model_cache_config=object(),
        think_prefix_sent=True,
        _prefill_saved_rope_deltas=None,
    )


def test_requeue_non_memory_error_fails_immediately():
    ns = _requeue_ctx()
    req = _fake_request()
    out = Scheduler._requeue_or_fail_prefill(ns, req, RuntimeError("boom: bad weights"))
    assert out is False
    assert len(ns.waiting) == 0


def test_requeue_memory_error_requeues_then_resets_state():
    ns = _requeue_ctx()
    req = _fake_request()
    out = Scheduler._requeue_or_fail_prefill(
        ns, req, RuntimeError("Memory limit exceeded during prefill")
    )
    assert out is True
    assert req.prefill_oom_retries == 1
    # Re-registered + requeued, with cache state reset for a cold re-prefill.
    assert ns.requests[req.request_id] is req
    assert list(ns.waiting) == [req]
    assert req.prompt_cache is None
    assert req.cached_tokens == 0
    assert req.block_table is None
    assert req.remaining_tokens == req.prompt_token_ids
    assert req.output_token_ids == []


def test_requeue_budget_exhausts_to_clean_error():
    ns = _requeue_ctx()
    req = _fake_request()
    err = RuntimeError("Memory limit exceeded during prefill")
    # Two retries succeed (1, 2); the third is denied.
    assert Scheduler._requeue_or_fail_prefill(ns, req, err) is True
    assert Scheduler._requeue_or_fail_prefill(ns, req, err) is True
    assert Scheduler._requeue_or_fail_prefill(ns, req, err) is False
    assert req.prefill_oom_retries == 2


# --------------------------------------------------------------------------
# Scheduler._snap_chunk_size
# --------------------------------------------------------------------------


class TestSnapChunkSize:
    def _ns(self, min_chunk=32):
        ns = SimpleNamespace(_prefill_min_chunk_tokens=min_chunk)
        ns._snap_chunk_size = Scheduler._snap_chunk_size.__get__(ns, Scheduler)
        return ns

    def test_off_grid_sizes_snap_down_to_multiple(self):
        ns = self._ns()
        assert ns._snap_chunk_size(33, 2048) == 32
        assert ns._snap_chunk_size(63, 2048) == 32
        assert ns._snap_chunk_size(100, 2048) == 96
        assert ns._snap_chunk_size(1023, 2048) == 992

    def test_on_grid_sizes_unchanged(self):
        ns = self._ns()
        assert ns._snap_chunk_size(64, 2048) == 64
        assert ns._snap_chunk_size(512, 2048) == 512

    def test_at_or_below_floor_unchanged(self):
        """A short tail before a block boundary keeps its exact size."""
        ns = self._ns()
        assert ns._snap_chunk_size(32, 2048) == 32
        assert ns._snap_chunk_size(17, 2048) == 17

    def test_unthrottled_chunk_untouched(self):
        ns = self._ns()
        assert ns._snap_chunk_size(2048, 2048) == 2048
        assert ns._snap_chunk_size(2049, 2048) == 2049

    def test_respects_min_chunk_grid(self):
        ns = self._ns(min_chunk=256)
        assert ns._snap_chunk_size(300, 2048) == 256
        assert ns._snap_chunk_size(700, 2048) == 512


# --------------------------------------------------------------------------
# observed_max transient bound: guard/admission only, never chunk sizing
# --------------------------------------------------------------------------


def test_adaptive_chunk_size_ignores_observed_max():
    """FROZEN policy pin: the throttle's sizing must not move when the
    session records a large observed max transient."""
    hard = 40 * _GB
    ns = _throttle_ctx(current=int(hard * 0.9), hard=hard, samples_bpt=2 * 1024**2)
    ns._fake_current = int(hard * 0.9)
    before = _call(ns, 2048, kv_len=5000)
    assert before < 2048, "precondition: the throttle must actually shrink"

    ns._prefill_transient_tracker._dense_history.observed_max_bytes = 8 * _GB
    after = _call(ns, 2048, kv_len=5000)
    assert after == before


def test_guard_abort_gate_charges_observed_max():
    """The pre-chunk guard's abort gate prices the flat observed max, so a
    doomed prefill stops deterministically before the dangerous chunk."""
    hard = 40 * _GB  # cap = 36GB (0.9 margin)
    current = 35 * _GB
    ns = _throttle_ctx(current=current, hard=hard, samples_bpt=1024 * 1024)
    ns._fake_current = current

    # Without the observed max: min-chunk transient (~42MB) fits, so the
    # guard shrinks instead of aborting.
    assert _guard_call(ns, 2048, kv_len=50_000) < 2048

    # 2GB observed max no longer fits under the 1GB headroom: abort.
    ns._prefill_transient_tracker._dense_history.observed_max_bytes = 2 * _GB
    with pytest.raises(PrefillMemoryExceededError):
        _guard_call(ns, 2048, kv_len=50_000)


def test_guard_shrink_math_unchanged_by_observed_max():
    """When the observed max still fits, the shrink arithmetic stays on the
    frozen per-token predictor and returns the same chunk."""
    hard = 40 * _GB
    current = 35 * _GB
    ns = _throttle_ctx(current=current, hard=hard, samples_bpt=1024 * 1024)
    ns._fake_current = current
    before = _guard_call(ns, 2048, kv_len=50_000)
    assert before < 2048

    ns._prefill_transient_tracker._dense_history.observed_max_bytes = 512 * 1024**2
    after = _guard_call(ns, 2048, kv_len=50_000)
    assert after == before


# --------------------------------------------------------------------------
# Fixed recurrent-state one-shot probe
# --------------------------------------------------------------------------


class TestMaybeRecordFixedStateBytes:
    def _ns(self, armed=True):
        ns = SimpleNamespace(
            memory_monitor=MagicMock(),
            _fixed_state_measure_armed=armed,
            _fixed_state_recorded=False,
        )
        ns._maybe_record_fixed_state_bytes = (
            Scheduler._maybe_record_fixed_state_bytes.__get__(ns, Scheduler)
        )
        return ns

    def _arrays_cache(self, nbytes_list):
        cls = type(
            "ArraysCache",
            (),
            {"state": [SimpleNamespace(nbytes=n) for n in nbytes_list]},
        )
        return cls()

    def test_measures_once_and_sums_state_nbytes(self):
        ns = self._ns()
        caches = [self._arrays_cache([100, 200]), self._arrays_cache([300])]
        ns._maybe_record_fixed_state_bytes(caches)
        ns.memory_monitor.set_fixed_state_bytes.assert_called_once_with(600)
        assert ns._fixed_state_recorded is True
        # Second call is a no-op flag check.
        ns._maybe_record_fixed_state_bytes(caches)
        ns.memory_monitor.set_fixed_state_bytes.assert_called_once()

    def test_unarmed_never_measures(self):
        ns = self._ns(armed=False)
        ns._maybe_record_fixed_state_bytes([self._arrays_cache([100])])
        ns.memory_monitor.set_fixed_state_bytes.assert_not_called()
        assert ns._fixed_state_recorded is False

    def test_non_arrays_caches_contribute_zero(self):
        ns = self._ns()
        plain = type("KVCache", (), {"state": [SimpleNamespace(nbytes=999)]})()
        ns._maybe_record_fixed_state_bytes([plain, self._arrays_cache([50])])
        ns.memory_monitor.set_fixed_state_bytes.assert_called_once_with(50)

    def test_zero_total_marks_recorded_without_setting(self):
        ns = self._ns()
        ns._maybe_record_fixed_state_bytes([type("KVCache", (), {"state": []})()])
        ns.memory_monitor.set_fixed_state_bytes.assert_not_called()
        assert ns._fixed_state_recorded is True


# --------------------------------------------------------------------------
# Prefill speed priority (never shrink)
# --------------------------------------------------------------------------


def test_speed_priority_throttle_keeps_full_chunk_under_pressure():
    """Speed mode returns the requested chunk even when the predicted peak
    misses the sizing target — the guard/abort path handles overruns."""
    hard = 40 * _GB
    current = int(hard * 0.5)
    bpt = 18 * 1024 * 1024  # shrinks hard in context mode
    ns = _throttle_ctx(current=current, hard=hard, samples_bpt=bpt)
    ns._fake_current = current
    ns._prefill_speed_priority = True
    assert _call(ns, 2048, kv_len=5000) == 2048


def test_speed_priority_context_mode_shrink_unchanged():
    """Control: the same pressure with the default flag still shrinks."""
    hard = 40 * _GB
    current = int(hard * 0.5)
    bpt = 18 * 1024 * 1024
    ns = _throttle_ctx(current=current, hard=hard, samples_bpt=bpt)
    ns._fake_current = current
    assert _call(ns, 2048, kv_len=5000) < 2048


def test_speed_priority_guard_shrinks_when_full_chunk_breaches():
    """Speed priority shrinks unsafe chunks and rejects only a floor-size breach."""
    hard = 42 * _GB
    current = 30 * _GB
    bpt = 27 * 1024 * 1024
    ns = _throttle_ctx(current=current, hard=hard, samples_bpt=bpt, reclaim_to=current)
    ns._fake_current = current
    # Context-mode control on the identical setup shrinks (guard test above).
    assert _guard_call(ns, 2048, kv_len=122_000) < 2048
    ns._prefill_speed_priority = True
    n = _guard_call(ns, 2048, kv_len=122_000)
    assert ns._prefill_min_chunk_tokens <= n < 2048
    # The shrunk chunk's predicted peak fits under the safety cap.
    cap = ns._prefill_abort_cap()
    assert current + ns._admission_transient_bound(n, 122_000) <= cap


def test_speed_priority_guard_passes_full_chunk_that_fits():
    hard = 42 * _GB
    ns = _throttle_ctx(current=10 * _GB, hard=hard, samples_bpt=1024 * 1024)
    ns._fake_current = 10 * _GB
    ns._prefill_speed_priority = True
    assert _guard_call(ns, 2048, kv_len=5000) == 2048


@pytest.mark.parametrize("requested", [2048, 4096, 8192])
def test_qwen4_stable_prefill_keeps_configured_chunk_size(requested):
    ns = _throttle_ctx(current=0, hard=240 * _GB, monitor=_qwen4_monitor())
    ns._fake_current = 0
    for _ in range(12):
        assert _call(ns, requested, kv_len=180_000, gathered_core=True) == requested
        Scheduler._record_chunk_transient(
            ns,
            requested,
            50 * _GB,
            50 * _GB,
            request_id="r",
            loop_label="test",
            kv_len=180_000,
            requested_step=requested,
            gathered_core=True,
        )


def test_qwen4_recovers_configured_width_when_headroom_returns():
    ns = _throttle_ctx(current=0, hard=240 * _GB, monitor=_qwen4_monitor())
    ns._fake_current = ns._prefill_abort_cap() - int(
        ns._predicted_chunk_transient(512, 180_000, gathered_core=True)
    )
    smaller = _call(ns, 4096, kv_len=180_000, gathered_core=True)
    assert 32 <= smaller < 4096
    ns._fake_current = 0
    assert _call(ns, 4096, kv_len=180_000, gathered_core=True) == 4096


@pytest.mark.parametrize("route", [False, True])
def test_qwen4_local_reclaim_updates_next_guard_prediction(route):
    ns = _throttle_ctx(current=80 * _GB, hard=100 * _GB, monitor=_qwen4_monitor())
    ns._stream = None
    Scheduler._record_chunk_transient(
        ns,
        512,
        50 * _GB,
        80 * _GB,
        request_id="r",
        loop_label="test",
        kv_len=180_000,
        requested_step=4096,
        gathered_core=route,
    )
    before = ns._predicted_chunk_transient(512, 180_000, gathered_core=route)
    # macOS 27 keeps charging the released pool to phys_footprint for a
    # moment after the clear, so only the pool size shows what was released.
    with (
        patch.object(sched_mod, "_sync_and_clear_cache"),
        patch.object(sched_mod.mx, "get_cache_memory", return_value=30 * _GB),
        patch.object(sched_mod, "get_phys_footprint", return_value=80 * _GB),
    ):
        Scheduler._clear_cache(ns)
    charge = ns._prefill_transient_tracker.flat_overhead_charge_for(route)
    assert charge > 0
    assert ns._predicted_chunk_transient(
        512, 180_000, gathered_core=route
    ) == pytest.approx(before + charge)


@pytest.mark.parametrize("chunked", [False, True])
def test_generic_prefill_loop_submits_chunks_with_fixed_reclaim_charge(
    chunked, monkeypatch
):
    """Both loops submit only widths which fit the unchanged predictor."""
    model = Model(
        ModelArgs(
            model_type="llama",
            hidden_size=32,
            num_hidden_layers=2,
            intermediate_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            rms_norm_eps=1e-5,
            vocab_size=128,
        )
    )
    sched_mod.mx.eval(model.parameters())
    ns = Scheduler(
        model,
        SimpleNamespace(eos_token_id=2, encode=lambda s: [1]),
        SchedulerConfig(prefill_step_size=512, paged_cache_block_size=0),
    )
    # Use full-size generic metadata and controlled readings while executing
    # a tiny model, so this tests submission without approaching a real OOM.
    ns.memory_monitor = _monitor(head_dim=128)
    ns._memory_hard_limit_bytes = 20 * _GB
    ns._memory_limit_bytes = int(20 * _GB * 0.85)
    ns._memory_abort_limit_bytes = 20 * _GB
    ns._prefill_min_chunk_tokens = 32
    ns._prefill_speed_priority = False
    ns._prefill_abort_margin = Scheduler._PREFILL_ABORT_MARGIN
    ns._prefill_headroom_safety = Scheduler._PREFILL_HEADROOM_SAFETY
    cap = ns._prefill_abort_cap()
    current = cap - 1000 * 1024**2
    ns._prefill_transient_tracker.record_reclaim(960 * 1024**2)
    monkeypatch.setattr(sched_mod, "get_phys_footprint", lambda: current)
    # Chunk growth is read from MLX counters; hold them flat as well.
    monkeypatch.setattr(sched_mod.mx, "get_active_memory", lambda: 0)
    monkeypatch.setattr(sched_mod.mx, "get_cache_memory", lambda: 0)
    submitted = []

    def forward(tokens, *args, **kwargs):
        width = tokens.shape[1]
        assert current + ns._admission_transient_bound(width, sum(submitted)) <= cap
        submitted.append(width)
        return model(tokens, *args, **kwargs)

    ns.model = forward
    prompt = [10] * 1025
    req = Request(
        request_id="reclaim-loop", prompt=prompt, sampling_params=SamplingParams()
    )
    req.prompt_token_ids = prompt
    req.num_prompt_tokens = len(prompt)
    cache = make_prompt_cache(model)
    if chunked:
        state = _PrefillState(
            request=req,
            cache=cache,
            tokens_remaining=sched_mod.mx.array(prompt[:-1])[None],
            last_token=prompt[-1:],
            tokens_processed=0,
            base_size=0,
            emitted_boundaries={},
            boundary_enabled=False,
            block_size=0,
            total_length=len(prompt),
        )
        while not ns._step_prefill_chunk(state):
            pass
    else:
        ns._do_external_prefill(req, prompt, cache)

    assert submitted == [192, 192, 192, 160, 160, 128]
    assert all(layer.offset == len(prompt) - 1 for layer in cache)
    # Sized once for the whole prompt after the first chunk; step growth
    # would have ended at 1216.
    assert all(layer.keys.shape[2] == 1280 for layer in cache)


@pytest.mark.parametrize("chunked", [False, True])
def test_prefill_loop_records_pool_release_before_next_chunk(chunked, monkeypatch):
    model = Model(
        ModelArgs(
            model_type="llama",
            hidden_size=32,
            num_hidden_layers=2,
            intermediate_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            rms_norm_eps=1e-5,
            vocab_size=128,
        )
    )
    sched_mod.mx.eval(model.parameters())
    ns = Scheduler(
        model,
        SimpleNamespace(eos_token_id=2, encode=lambda s: [1]),
        SchedulerConfig(prefill_step_size=64, paged_cache_block_size=0),
    )
    ns.memory_monitor = _qwen4_monitor()
    ns._prefill_min_chunk_tokens = 32
    footprint = [50 * _GB]
    original_model = ns.model

    def forward(*args, **kwargs):
        footprint[0] += _GB
        return original_model(*args, **kwargs)

    ns.model = forward
    monkeypatch.setattr(sched_mod, "get_phys_footprint", lambda: footprint[0])
    monkeypatch.setattr(
        sched_mod,
        "_sync_and_clear_cache",
        lambda stream: footprint.__setitem__(0, 50 * _GB),
    )
    charges = []
    original_adaptive = ns._adaptive_chunk_size

    def adaptive(n, **kwargs):
        charges.append(ns._prefill_transient_tracker.flat_overhead_charge_for(False))
        return original_adaptive(n, **kwargs)

    ns._adaptive_chunk_size = adaptive
    prompt = [10] * 193
    req = Request(request_id="loop", prompt=prompt, sampling_params=SamplingParams())
    req.prompt_token_ids = prompt
    req.num_prompt_tokens = len(prompt)
    if chunked:
        state = _PrefillState(
            request=req,
            cache=make_prompt_cache(model),
            tokens_remaining=sched_mod.mx.array(prompt[:-1])[None],
            last_token=prompt[-1:],
            tokens_processed=0,
            base_size=0,
            emitted_boundaries={},
            boundary_enabled=False,
            block_size=0,
            total_length=len(prompt),
        )
        while not ns._step_prefill_chunk(state):
            pass
    else:
        ns._do_external_prefill(req, prompt, make_prompt_cache(model))
    assert len(charges) == 3
    assert charges[0] == 0
    assert all(charge > 0 for charge in charges[1:])


def test_prefill_rate_excludes_pool_the_chunk_did_not_fill(monkeypatch):
    """Decode buffers pooled between chunks are not prefill transient (#4587)."""
    model = Model(
        ModelArgs(
            model_type="llama",
            hidden_size=32,
            num_hidden_layers=2,
            intermediate_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            rms_norm_eps=1e-5,
            vocab_size=128,
        )
    )
    sched_mod.mx.eval(model.parameters())
    ns = Scheduler(
        model,
        SimpleNamespace(eos_token_id=2, encode=lambda s: [1]),
        SchedulerConfig(prefill_step_size=64, paged_cache_block_size=0),
    )
    ns._prefill_min_chunk_tokens = 32
    # Contended chunked prefill below soft keeps its pool between chunks.
    ns._should_clear_after_chunk = lambda: False
    mib = 1024**2
    pool = [0]
    cleared = [True]
    widths = []

    def clear(stream):
        pool[0] = 0
        cleared[0] = True

    monkeypatch.setattr(sched_mod, "_sync_and_clear_cache", clear)
    monkeypatch.setattr(sched_mod.mx, "get_active_memory", lambda: 0)
    monkeypatch.setattr(sched_mod.mx, "get_cache_memory", lambda: pool[0])
    monkeypatch.setattr(sched_mod, "get_phys_footprint", lambda: 0)
    monkeypatch.setattr(sched_mod, "get_graphics_footprint", lambda: 0)
    original_model = ns.model

    def forward(tokens, *args, **kwargs):
        width = tokens.shape[1]
        # A chunk reuses only a retained pool of its own width.
        if cleared[0] or widths[-1] != width:
            pool[0] += width * mib
        cleared[0] = False
        widths.append(width)
        return original_model(tokens, *args, **kwargs)

    ns.model = forward
    original_adaptive = ns._adaptive_chunk_size

    def adaptive(n, **kwargs):
        pool[0] += 512 * mib  # A decode step pooled its buffers.
        return original_adaptive(n, **kwargs)

    ns._adaptive_chunk_size = adaptive
    prompt = [10] * 233
    req = Request(request_id="pool", prompt=prompt, sampling_params=SamplingParams())
    req.prompt_token_ids = prompt
    req.num_prompt_tokens = len(prompt)
    state = _PrefillState(
        request=req,
        cache=make_prompt_cache(model),
        tokens_remaining=sched_mod.mx.array(prompt[:-1])[None],
        last_token=prompt[-1:],
        tokens_processed=0,
        base_size=0,
        emitted_boundaries={},
        boundary_enabled=False,
        block_size=0,
        total_length=len(prompt),
    )
    while not ns._step_prefill_chunk(state):
        pass

    tracker = ns._prefill_transient_tracker
    assert widths == [64, 64, 64, 40]
    assert tracker.last_delta_bytes_for(False) == 40 * mib
    assert tracker.bytes_per_token_for(False) == pytest.approx(mib)


def test_resumed_prefill_pausing_before_progress_skips_readmission():
    """A resumed run can pause for eviction again before its first chunk.
    It already passed admission, so its next resume must not be re-admitted
    against the remaining prompt (#4213)."""
    model = Model(
        ModelArgs(
            model_type="llama",
            hidden_size=32,
            num_hidden_layers=2,
            intermediate_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            rms_norm_eps=1e-5,
            vocab_size=128,
        )
    )
    ns = Scheduler(
        model,
        SimpleNamespace(eos_token_id=2, encode=lambda s: [1]),
        SchedulerConfig(prefill_step_size=64, paged_cache_block_size=0),
    )
    eviction = PrefillEvictionRequest(
        request_id="resumed",
        model_id="m",
        current_bytes=0,
        target_cap_bytes=1,
        predicted_transient_bytes=1,
        requested_tokens=64,
        reason="adaptive_prefill_throttle",
    )

    def pause(*args, **kwargs):
        raise _PrefillEvictionNeeded(eviction)

    ns._guard_prefill_chunk = pause
    prompt = [10] * 129
    req = Request(request_id="resumed", prompt=prompt, sampling_params=SamplingParams())
    req.prompt_token_ids = prompt
    req.num_prompt_tokens = len(prompt)
    req.prompt_cache = make_prompt_cache(model)

    with pytest.raises(_PrefillEvictionNeeded):
        ns._do_external_prefill(req, prompt, req.prompt_cache)

    assert req._prefill_resumed is True


@pytest.mark.parametrize("route", [False, True])
def test_qwen4_reallocation_charge_enforces_abort_cap_until_repaid(route):
    ns = _throttle_ctx(
        current=80 * _GB,
        hard=100 * _GB,
        monitor=_qwen4_monitor(),
        reclaim_to=80 * _GB,
    )
    ns._fake_current = 80 * _GB
    tracker = ns._prefill_transient_tracker
    tracker.observe_flat_overhead(
        512,
        31 * _GB,
        static_bytes=_GB,
        gathered_core=route,
    )
    tracker.record_flat_reclaim(30 * _GB)
    with pytest.raises(PrefillMemoryExceededError):
        _guard_call(ns, 512, kv_len=180_000, gathered_core=route)
    tracker.observe_flat_overhead(
        512,
        31 * _GB,
        static_bytes=_GB,
        gathered_core=route,
    )
    assert tracker.flat_overhead_charge_for(route) == 0
    chosen = _guard_call(ns, 512, kv_len=180_000, gathered_core=route)
    assert 32 <= chosen <= 512
    assert ns._fake_current + ns._predicted_chunk_transient(
        chosen, 180_000, gathered_core=route
    ) <= ns._prefill_abort_cap()


def test_adaptive_throttle_tail_below_floor_never_grows_chunk():
    """A throttled tail must not grow to the minimum chunk size."""
    hard = 40 * _GB
    ns = _throttle_ctx(
        current=39.5 * _GB, hard=hard, samples_bpt=2 * 1024**2, min_chunk=256
    )
    ns._fake_current = 39.5 * _GB
    # Pressure over the target: the shrink path runs and the floor (256) is
    # above the tail (152).
    n = _call(ns, 152, kv_len=122_000)
    assert n <= 152


def test_guard_rejects_image_prefix_that_cannot_fit_whole():
    hard = 42 * _GB
    current = 30 * _GB
    ns = _throttle_ctx(
        current=current, hard=hard, samples_bpt=27 * 1024 * 1024, reclaim_to=current
    )
    ns._fake_current = current
    with pytest.raises(PrefillMemoryExceededError):
        Scheduler._guard_prefill_chunk(
            ns,
            2048,
            kv_len=0,
            progress=0,
            loop_label="image-prefix",
            minimum_tokens=2048,
        )


# --------------------------------------------------------------------------
# GLM-5.x (glm5_next) DSA prefill: static profile + flat-overhead pricing
# --------------------------------------------------------------------------


def _glm5_next_config():
    # Real GLM-5.3-Flash text_config dims (head_dim=0 by design: NoPE MLA,
    # head width lives in qk_nope_head_dim). 45 layers: 34 GDN + 11 DSA.
    layer_types = [
        "deepseek_sparse_attention" if i % 4 == 3 else "linear_attention"
        for i in range(45)
    ]
    return SimpleNamespace(
        model_type="glm5_next_text",
        num_hidden_layers=45,
        num_attention_heads=64,
        head_dim=0,
        qk_nope_head_dim=256,
        v_head_dim=256,
        kv_lora_rank=512,
        index_n_heads=32,
        index_head_dim=128,
        index_topk=2048,
        index_kpool=4,
        linear_attn_config={"num_heads": 64, "head_dim": 128},
        num_experts_per_tok=8,
        hidden_size=4096,
        layer_types=layer_types,
    )


def _glm5_next_monitor():
    monitor = MemoryMonitor(max_kv_cache_memory=_GB, eviction_enabled=False)
    monitor.set_model_info(
        num_layers=45,
        num_kv_heads=64,
        head_dim=0,
        dtype_size=2,
        num_attention_heads=64,
        num_kv_cache_layers=11,
        prefill_memory_profile=make_prefill_memory_profile(
            _glm5_next_config(), compute_dtype_size=2
        ),
    )
    return monitor


def test_glm5_next_prefill_profile_registered():
    profile = make_prefill_memory_profile(
        _glm5_next_config(), compute_dtype_size=2
    )
    assert profile is not None
    # Resident KV: 11 sparse layers x (512 latent + 128/4 pooled index key)
    # x fp16 per token; GDN state is fixed and probed separately.
    assert profile.estimate_resident_kv_bytes(1000) == 11 * (512 + 32) * 2 * 1000
    dense = profile.estimate_prefill_transient_bytes(2048, 2048)
    assert dense > 0
    # Past index_topk the indexer + gathered-latent core take over and the
    # price stays bounded (does not fall back to dense Q x kv_len scoring).
    sparse = profile.estimate_prefill_transient_bytes(2048, 4096)
    assert sparse > 0
    gathered_bound = 2048 * 2048 * 512 * 2
    assert sparse <= gathered_bound * 2


def test_glm5_next_profile_prices_exact_block_expansion_for_small_chunks():
    """Exact-block pricing must include K/V expansion even for small query chunks."""
    profile = make_prefill_memory_profile(_glm5_next_config(), compute_dtype_size=2)
    MiB = 1 << 20

    # Expanded K/V includes FP32 projection outputs and FP16 kernel inputs.
    expansion_3072 = 3072 * 64 * (256 + 256) * (2 + 4)
    est_32_3072 = profile.estimate_prefill_transient_bytes(32, 3072)
    assert expansion_3072 == pytest.approx(576 * MiB, rel=0.01)
    assert est_32_3072 >= expansion_3072, (
        "exact-block regime must charge the full head-expanded K/V, not the "
        f"gathered bound ({est_32_3072 / MiB:.1f} MiB < {expansion_3072 / MiB:.1f})"
    )

    # Expansion cost must grow with KV length within the exact-block route.
    est_prev = 0
    for kv_len in (2049, 2560, 3072, 3584, 4095):
        est = profile.estimate_prefill_transient_bytes(32, kv_len)
        assert est > est_prev, f"price must grow with kv_len (got {kv_len})"
        est_prev = est

    # Larger query chunks must retain the full K/V expansion charge.
    est_big = profile.estimate_prefill_transient_bytes(256, 3072)
    assert est_big >= expansion_3072

    # The sparse-MLA route no longer needs full K/V expansion.
    native = profile.estimate_prefill_transient_bytes(32, 4096)
    assert native < est_prev, (
        "Kv>=4096 native route must price below the exact-block expansion"
    )


def test_glm5_next_fused_kernel_pricing_is_monotone_and_covers_short_routes():
    profile = make_prefill_memory_profile(_glm5_next_config(), compute_dtype_size=2)
    fused = dataclasses.replace(profile, fused_sparse_kernels=True)
    unfused = dataclasses.replace(profile, fused_sparse_kernels=False)

    long_fused = fused.estimate_prefill_transient_bytes(4096, 131072)
    long_unfused = unfused.estimate_prefill_transient_bytes(4096, 131072)
    assert long_fused < long_unfused / 4
    by_rows = [
        fused.estimate_prefill_transient_bytes(rows, 131072)
        for rows in (1, 8, 16, 31, 32, 64, 512, 4096)
    ]
    assert by_rows == sorted(by_rows)
    assert fused.estimate_prefill_transient_bytes(
        8, 131072
    ) >= unfused.estimate_prefill_transient_bytes(8, 131072)


def test_glm5_next_flat_overhead_guard_admits_full_chunk_at_1948_numbers():
    """Retained pool memory must not be charged twice during admission."""
    monitor = _glm5_next_monitor()
    assert monitor.uses_flat_overhead_accounting() is True
    assert monitor.is_qwen4_gathered_prefill_profile() is False
    hard = int(123.5 * _GB)
    current = int(80.67 * _GB)
    ns = _throttle_ctx(
        current=current, hard=hard, monitor=monitor, reclaim_to=current, min_chunk=512
    )
    ns._fake_current = current
    ns._prefill_speed_priority = True
    # Chunk 2 of pp=4096: 2047 remaining query tokens over kv_len=2048.
    n = _guard_call(ns, 2047, kv_len=2048)
    assert n == 2047


def test_glm5_next_flat_overhead_charges_pool_once_and_releases_on_reclaim():
    """Charge measured pool overhead only after reclamation releases it."""
    monitor = _glm5_next_monitor()
    ns = _throttle_ctx(
        current=0, hard=int(123.5 * _GB), monitor=monitor, min_chunk=512
    )
    ns._fake_current = 0
    predicted = ns._predicted_chunk_transient(2047, 2048)
    # Static profile pricing only — no EWMA term feeds this route.
    static = monitor.estimate_chunk_transient_bytes(
        2047, 2048 + 2047
    ) + monitor.estimate_prompt_kv_bytes(2047)
    assert predicted == pytest.approx(static * 1.3, rel=1e-6)
    # Retained overhead is already included in the current footprint.
    Scheduler._record_chunk_transient(
        ns,
        2047,
        pre_bytes=0,
        post_bytes=int(20 * _GB),
        request_id="r",
        loop_label="test",
        kv_len=2048,
    )
    retained = ns._predicted_chunk_transient(2047, 2048)
    assert retained == pytest.approx(static * 1.3, rel=1e-6)
    flat = ns._prefill_transient_tracker.flat_overhead_bytes_for(False)
    assert flat > 0
    # Released overhead must be charged once when it is allocated again.
    ns._prefill_transient_tracker.record_flat_reclaim(20 * _GB)
    charged = ns._predicted_chunk_transient(2047, 2048)
    assert charged == pytest.approx(static * 1.3 + flat, rel=1e-6)


def test_glm5_next_guard_rejects_exact_block_chunk_when_headroom_unavailable():
    """Reviewer #3808: in the exact-block regime (index_topk < kv_len < 4096)
    the core expands the full head-width K/V, so the required headroom is
    driven by kv_len and is essentially independent of the chunk size —
    shrinking the chunk cannot rescue the admission. At 3,072 cached KV tokens
    with a 32-token chunk the expansion measured ~577 MiB of extra GPU peak
    against a ~73 MiB gathered-static estimate; when the resident footprint
    leaves less than that under the safety cap the guard must REJECT the chunk
    rather than admit a doomed prefill. The same footprint admits the native
    sparse-MLA route (kv_len>=4096), which tiles the gather and stays within
    its estimate."""
    monitor = _glm5_next_monitor()
    assert monitor.uses_flat_overhead_accounting() is True
    hard = int(123.5 * _GB)
    current = int(110.6 * _GB)
    # Reclaim cannot help: the head-expanded K/V is live working set, not
    # reclaimable pool churn, so the guard's reclaim-and-recheck stays put.
    ns = _throttle_ctx(
        current=current, hard=hard, monitor=monitor, reclaim_to=current, min_chunk=32
    )
    ns._fake_current = current

    # The exact-block expansion is what tips the admission over the cap: the
    # charged transient carries at least the full head-expanded K/V, and it is
    # far above the native sparse-MLA bound for the same 32-token chunk.
    expansion = 3072 * 64 * (256 + 256) * (2 + 4)
    exact_bound = ns._admission_transient_bound(32, 3072)
    native_bound = ns._admission_transient_bound(32, 8192)
    assert exact_bound >= expansion
    assert exact_bound > native_bound * 4

    # Exact-block regime: reject, not admit.
    with pytest.raises(PrefillMemoryExceededError) as exc:
        _guard_call(ns, 32, kv_len=3072)
    assert "too large for available memory" in str(exc.value)
    assert exc.value.estimated_bytes > exc.value.limit_bytes

    # Shrinking is futile — a bigger chunk that stays inside the exact-block
    # regime (3072 + 512 < 4096) shrinks to the 32-token floor and still
    # breaches, because the expansion scales with kv_len, not the chunk.
    with pytest.raises(PrefillMemoryExceededError):
        _guard_call(ns, 512, kv_len=3072)

    # Contrast: the native sparse-MLA route tiles the gather, its bound
    # collapses, and the identical footprint admits the chunk.
    assert _guard_call(ns, 32, kv_len=8192) == 32


def _v41_text_dict():
    ratios = [0, 0] + [2] * 18 + [1] * 20 + [0, 0, 0]
    return {
        "model_type": "deepseek_v41",
        "text_config": {
            "vocab_size": 129280,
            "hidden_size": 5120,
            "moe_intermediate_size": 2304,
            "num_hidden_layers": 40,
            "num_attention_heads": 64,
            "head_dim": 512,
            "q_lora_rank": 1280,
            "o_lora_rank": 1024,
            "o_groups": 8,
            "sliding_window": 128,
            "compress_ratios": ratios,
            "kv_source_layer_ids": [2, 8, 14, 20],
            "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
            "index_n_heads": 32,
            "index_head_dim": 128,
            "index_topk": 512,
            "n_routed_experts": 384,
            "num_experts_per_tok": 6,
        },
    }


def _v41_config():
    from omlx.patches.deepseek_v41.config import ModelConfig

    return ModelConfig.from_dict(_v41_text_dict())


def _v41_monitor():
    monitor = MemoryMonitor(max_kv_cache_memory=_GB, eviction_enabled=False)
    monitor.set_model_info(
        num_layers=40,
        num_kv_heads=64,
        head_dim=512,
        dtype_size=2,
        num_attention_heads=64,
        num_kv_cache_layers=40,
        prefill_memory_profile=make_prefill_memory_profile(
            _v41_config(), compute_dtype_size=2
        ),
    )
    return monitor


def test_v41_prefill_profile_registered():
    profile = make_prefill_memory_profile(_v41_config(), compute_dtype_size=2)
    assert profile is not None
    # Four KV source layers store both latents and index keys at ratios 2, 2, 2, 1.
    per_token = (144 * 3 + 288) + (34 * 3 + 68)
    assert profile.estimate_resident_kv_bytes(1000) == per_token * 1000
    short = profile.estimate_prefill_transient_bytes(2048, 2048)
    long_ctx = profile.estimate_prefill_transient_bytes(2048, 32768)
    assert short > 0 and long_ctx > 0
    # The attention core runs inside the packed native kernel: the score
    # surface is priced as a gather over index_topk + window latents, never
    # as dense query x kv_len scoring — bounded as the context grows.
    gather_bound = 2048 * (512 + 128) * 512 * 2
    dense_scores = 64 * 2048 * 32768 * 2
    assert long_ctx < dense_scores
    assert long_ctx <= gather_bound * 4


def test_v41_flat_overhead_guard_admits_chunk_at_2337_numbers():
    """Regression for the 2026-09-21 23:00 abort path: v41 at 134-expert
    residency, footprint 102.93GB with the EWMA still charging 8.89GB of
    pool bytes the footprint already retained, crossing the 105.75GB
    throttle target after chunk 1. With the static packed-attention profile
    and flat-overhead accounting the same admission passes at full chunk."""
    monitor = _v41_monitor()
    assert monitor.uses_flat_overhead_accounting() is True
    assert monitor.is_qwen4_gathered_prefill_profile() is False
    hard = int(123.5 * _GB)
    current = int(102.93 * _GB)
    ns = _throttle_ctx(
        current=current, hard=hard, monitor=monitor, reclaim_to=current, min_chunk=512
    )
    ns._fake_current = current
    ns._prefill_speed_priority = True
    # Chunk 2 of pp=8192: 2048 query tokens over kv_len=2048.
    n = _guard_call(ns, 2048, kv_len=2048)
    assert n == 2048


def test_v41_flat_overhead_charges_pool_once_and_releases_on_reclaim():
    """The 8-14GB per-chunk IOAccelerator sawtooth is retained pool churn:
    the flat path must price it once from the measured residual and never
    re-charge it on top of a footprint that already contains it."""
    monitor = _v41_monitor()
    ns = _throttle_ctx(
        current=0, hard=int(123.5 * _GB), monitor=monitor, min_chunk=512
    )
    ns._fake_current = 0
    predicted = ns._predicted_chunk_transient(2047, 2048)
    static = monitor.estimate_chunk_transient_bytes(
        2047, 2048 + 2047
    ) + monitor.estimate_prompt_kv_bytes(2047)
    assert predicted == pytest.approx(static * 1.3, rel=1e-6)
    Scheduler._record_chunk_transient(
        ns,
        2047,
        pre_bytes=0,
        post_bytes=int(12 * _GB),
        request_id="r",
        loop_label="test",
        kv_len=2048,
    )
    retained = ns._predicted_chunk_transient(2047, 2048)
    assert retained == pytest.approx(static * 1.3, rel=1e-6)
    flat = ns._prefill_transient_tracker.flat_overhead_bytes_for(False)
    assert flat > 0
    ns._prefill_transient_tracker.record_flat_reclaim(12 * _GB)
    charged = ns._predicted_chunk_transient(2047, 2048)
    assert charged == pytest.approx(static * 1.3 + flat, rel=1e-6)


def test_v41_flat_overhead_ignores_pool_the_chunk_did_not_fill():
    monitor = _v41_monitor()
    clean = _throttle_ctx(current=0, hard=int(123.5 * _GB), monitor=monitor)
    mixed = _throttle_ctx(current=0, hard=int(123.5 * _GB), monitor=monitor)
    for ns, post, unowned in ((clean, 3 * _GB, 0), (mixed, 5 * _GB, 2 * _GB)):
        Scheduler._record_chunk_transient(
            ns,
            512,
            pre_bytes=0,
            post_bytes=post,
            request_id="r",
            loop_label="test",
            kv_len=2048,
            unowned_pool_bytes=unowned,
        )
    clean_tracker = clean._prefill_transient_tracker
    mixed_tracker = mixed._prefill_transient_tracker
    for tracker in (clean_tracker, mixed_tracker):
        tracker.record_flat_reclaim(16 * _GB)
    assert clean_tracker.flat_overhead_charge_for(False, 512) > 0
    assert mixed_tracker.flat_overhead_charge_for(
        False, 512
    ) == clean_tracker.flat_overhead_charge_for(False, 512)


def test_guard_reclaim_measures_after_the_kernel_releases_the_pool(monkeypatch):
    now = [100.0]
    mlx = {"active": 223 * _GB, "cache": int(7.75 * _GB)}
    graphics = [231 * _GB]

    def sleep(seconds):
        now[0] += seconds
        if now[0] >= 100.1:
            graphics[0] = int(223.25 * _GB)

    def sync_and_clear(stream):
        mlx["cache"] = 0

    ns = _throttle_ctx(current=0, hard=int(123.5 * _GB))
    ns._stream = None
    ns._reclaim_prefill_headroom = Scheduler._reclaim_prefill_headroom.__get__(
        ns, Scheduler
    )
    monkeypatch.setattr(sched_mod.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(sched_mod.time, "sleep", sleep)
    monkeypatch.setattr(sched_mod, "_sync_and_clear_cache", sync_and_clear)
    monkeypatch.setattr(sched_mod.mx, "get_active_memory", lambda: mlx["active"])
    monkeypatch.setattr(sched_mod.mx, "get_cache_memory", lambda: mlx["cache"])
    monkeypatch.setattr(sched_mod, "get_graphics_footprint", lambda: graphics[0])
    monkeypatch.setattr(
        sched_mod, "get_phys_footprint", lambda: graphics[0] + int(0.5 * _GB)
    )
    monkeypatch.setattr(sched_mod, "unreleased_graphics_bytes", lambda *a, **k: 0)
    Scheduler._clear_cache(ns)
    mlx["cache"] = 16 * 1024**2
    Scheduler._clear_cache(ns)
    assert Scheduler._reclaim_settled_headroom(ns) == int(223.75 * _GB)


# --------------------------------------------------------------------------
# Bounded SDPA256 route: what the guard sees
# --------------------------------------------------------------------------


def _register_sdpa256_route():
    from omlx import memory_monitor as mm
    from omlx.patches import sdpa256_attention as sdpa256

    mm._SDPA_TILED_PREFILL_HEAD_DIMS.pop(256, None)
    assert sdpa256._register_bounded_route(sdpa256._SDPA256_MIN_KV_LEN)
    return sdpa256


def test_second_resident_model_does_not_change_the_sdpa256_charge(monkeypatch):
    """A sibling engine's weights raise the guard's live baseline, but the
    route and the per-chunk charge are functions of the request alone, so the
    chunk the guard admits is priced for the route that will actually run."""
    from omlx import memory_monitor as mm

    monkeypatch.setitem(mm._SDPA_TILED_PREFILL_HEAD_DIMS, 256, ())
    _register_sdpa256_route()
    q_len, kv_len = 4096, 28672
    weights = 18 * _GB

    alone = _throttle_ctx(
        current=20 * _GB, hard=50 * _GB, monitor=_monitor(256), min_chunk=256
    )
    alone._fake_current = 20 * _GB
    both = _throttle_ctx(
        current=20 * _GB + weights, hard=50 * _GB, monitor=_monitor(256), min_chunk=256
    )
    both._fake_current = 20 * _GB + weights

    assert alone._predicted_chunk_transient(
        q_len, kv_len
    ) == both._predicted_chunk_transient(q_len, kv_len)
    assert _guard_call(alone, q_len, kv_len=kv_len) == q_len
    assert _guard_call(both, q_len, kv_len=kv_len) == q_len


def test_concurrent_admission_race_is_documented_not_fixed(monkeypatch):
    """Characterization, not a fix.

    Admission compares one instantaneous ``_current_usage_bytes()`` reading
    against a limit; nothing reserves the bytes a chunk has been admitted to
    allocate, so two chunks admitted before either transient lands both pass.
    Keeping head-dim-256 prefill on the bounded route shrinks the per-request
    attention transient by more than an order of magnitude, which reduces the
    exposure, but the race belongs to the admission design and is unchanged.
    """
    from omlx import memory_monitor as mm
    from omlx.memory_monitor import (
        SDPA256_UNFUSED_SCORE_DTYPE_SIZE,
        estimate_unfused_sdpa_call_bytes,
    )

    monkeypatch.setitem(mm._SDPA_TILED_PREFILL_HEAD_DIMS, 256, ())
    _register_sdpa256_route()
    q_len, kv_len = 4096, 28672
    ns = _throttle_ctx(
        current=20 * _GB, hard=50 * _GB, monitor=_monitor(256), min_chunk=256
    )
    ns._fake_current = 20 * _GB

    first = _guard_call(ns, q_len, kv_len=kv_len)
    # Live usage deliberately does not move: the first chunk is admitted but
    # has not allocated yet. This is the whole race.
    second = _guard_call(ns, q_len, kv_len=kv_len)
    assert first == q_len and second == q_len

    bounded_charge = ns._predicted_chunk_transient(q_len, kv_len)
    unfused = estimate_unfused_sdpa_call_bytes(
        32, q_len, kv_len, 256, SDPA256_UNFUSED_SCORE_DTYPE_SIZE
    )
    assert 2 * bounded_charge < unfused


# --------------------------------------------------------------------------
# MoE offload slot release vs the per-request pause limit
# --------------------------------------------------------------------------


class _SlotCache:
    """ExpertCache's release surface: capacity, floor and byte accounting."""

    def __init__(self, full, floor, expert_bytes):
        self.full_capacity = self.capacity = full
        self.floor = floor
        self.expert_bytes = expert_bytes

    def release_slots(self, capacity=None):
        capacity = self.floor if capacity is None else max(capacity, self.floor)
        if capacity >= self.capacity:
            return 0
        freed = (self.capacity - capacity) * self.expert_bytes
        self.capacity = capacity
        return freed


def _long_offloaded_prefill(sized, chunks=10, growth=3 * _GB):
    """Drive the pre-chunk guard through a long prompt with 32GB of slots above
    the floor, 0.5GB short at the start and ``growth`` more per chunk. Each
    pause runs the sized release (``sized``) or the release to the floor."""
    hard = 43 * _GB
    ns = _throttle_ctx(current=0, hard=hard, samples_bpt=1024 * 1024, min_chunk=256)
    caches = [_SlotCache(full=34, floor=2, expert_bytes=_GB)]
    min_transient = ns._admission_transient_bound(256, 0)
    ns._fake_current = ns._prefill_abort_cap() - min_transient + _GB // 2
    request = SimpleNamespace(prefill_eviction_retries=0)
    ns.requests = {"r": request}
    ns.running = {}
    ns.config = SimpleNamespace(model_name="model-b")
    ns.moe_offload_releasable = lambda: sum(
        (c.capacity - c.floor) * c.expert_bytes for c in caches
    )
    ns._raise_prefill_eviction_if_available = (
        Scheduler._raise_prefill_eviction_if_available.__get__(ns, Scheduler)
    )
    pauses = 0
    for _ in range(chunks):
        while True:
            try:
                with (
                    patch.object(sched_mod.mx, "get_active_memory", return_value=0),
                    patch.object(
                        sched_mod, "get_phys_footprint", return_value=ns._fake_current
                    ),
                ):
                    Scheduler._guard_prefill_chunk(
                        ns,
                        256,
                        kv_len=0,
                        progress=0,
                        loop_label="test",
                        request_id="r",
                    )
                break
            except _PrefillEvictionNeeded as e:
                pauses += 1
                ev = e.request
                short = (
                    ns._fake_current
                    + ev.predicted_transient_bytes
                    - ev.target_cap_bytes
                )
                freed = release_moe_offload_slots(caches, short if sized else None)
                ns._fake_current -= freed
        ns._fake_current += growth
    return pauses, request, caches[0]


def test_sized_slot_release_completes_a_prompt_main_completes():
    """The sized release takes four pauses to reach the floor. They must not
    spend the two-pause limit, or a later shortfall fails the prefill."""
    pauses, request, cache = _long_offloaded_prefill(sized=False)
    assert (pauses, cache.capacity) == (1, cache.floor)

    pauses, request, cache = _long_offloaded_prefill(sized=True)
    assert (pauses, cache.capacity) == (4, cache.floor)
    assert request.prefill_eviction_retries == 0


def _pause_ctx(releasable, running=()):
    ns = _throttle_ctx(current=50 * _GB, hard=58 * _GB, samples_bpt=2 * 1024**2)
    ns._fake_current = 50 * _GB
    request = SimpleNamespace(prefill_eviction_retries=0, prefill_offload_pauses=0)
    ns.requests = {"r": request}
    ns.running = {rid: object() for rid in running}
    ns.config = SimpleNamespace(model_name="model-b", prefill_step_size=2048)
    ns.moe_offload_releasable = lambda: releasable[0]
    ns._raise_prefill_eviction_if_available = (
        Scheduler._raise_prefill_eviction_if_available.__get__(ns, Scheduler)
    )
    return ns, request


def test_offload_slot_pauses_do_not_count_until_the_floor():
    """Slot pauses are free up to four; at the floor pauses count, then it throttles."""
    releasable = [32 * _GB]
    ns, request = _pause_ctx(releasable)
    for n in range(1, Scheduler._MAX_OFFLOAD_SLOT_PAUSES + 1):
        with pytest.raises(_PrefillEvictionNeeded):
            _call(ns, 2048)
        assert (request.prefill_offload_pauses, request.prefill_eviction_retries) == (
            n,
            0,
        )
    # At most one free pause per release step, even if slots remain.
    with pytest.raises(_PrefillEvictionNeeded):
        _call(ns, 2048)
    assert request.prefill_eviction_retries == 1
    releasable[0] = 0  # at the floor
    with pytest.raises(_PrefillEvictionNeeded):
        _call(ns, 2048)
    assert (request.prefill_offload_pauses, request.prefill_eviction_retries) == (4, 2)
    assert _call(ns, 2048) < 2048  # pauses spent: throttle


@pytest.mark.parametrize("releasable, running", [(32 * _GB, ("other",)), (0, ())])
def test_offload_slot_pause_counts_without_a_release(releasable, running):
    """The release is skipped while another request runs or at the floor."""
    ns, request = _pause_ctx([releasable], running=running)
    with pytest.raises(_PrefillEvictionNeeded):
        _call(ns, 2048)
    assert (request.prefill_offload_pauses, request.prefill_eviction_retries) == (0, 1)


def _default_step_after_a_wide_chunk(requested=8192):
    """A 4096-token chunk with a large fixed cost was measured, and its whole
    growth just fits: the default step runs."""
    ns = _throttle_ctx(current=0, hard=40 * _GB, abort=50 * _GB)
    whole = 5 * _GB
    ns._prefill_transient_tracker.update(4096, whole)
    ns._fake_current = Scheduler._prefill_peak_target(ns) - whole
    ns._raise_prefill_eviction_if_available = lambda **_: None
    assert _call(ns, requested) == 2048
    return ns


def _guard_route_call(ns, n):
    ns._guard_prefill_chunk = Scheduler._guard_prefill_chunk.__get__(ns, Scheduler)
    with (
        patch.object(sched_mod.mx, "get_active_memory", return_value=0),
        patch.object(sched_mod, "get_phys_footprint", return_value=ns._fake_current),
    ):
        return Scheduler._guard_prefill_chunk_route(
            ns, n, lambda _: False, kv_len=0, progress=0, loop_label="test"
        )[0]


@pytest.mark.parametrize(
    ("requested", "at_stop", "enlarged", "tier"),
    [(8192, False, 2048, 1024), (3200, True, 1600, 800)],
)
def test_final_guard_keeps_the_default_step_only_while_its_charge_fits(
    requested, at_stop, enlarged, tier
):
    """Usage can rise after a chunk is sized. The guard's own prediction is
    lower than the charge that allowed the default step, so the charge is
    checked again, and the tier applies once it no longer fits."""
    for rise, expected in ((0, enlarged), (64 * 1024**2, tier)):
        ns = _default_step_after_a_wide_chunk(requested)
        n = 2048
        if at_stop:
            n = Scheduler._spread_throttled_prefill(ns, n, requested)
        ns._fake_current += rise
        assert _guard_call(ns, n) == n
        assert _guard_route_call(ns, n) == expected


def test_default_step_charge_belongs_to_one_chunk():
    """The next chunk isn't held to it, and a probe leaves no charge behind."""
    ns = _default_step_after_a_wide_chunk()
    used = ns._fake_current
    assert _guard_route_call(ns, 2048) == 2048
    ns._fake_current += 64 * 1024**2
    assert _guard_route_call(ns, 2048) == 2048

    ns._fake_current = used
    assert _call(ns, 8192, probe=True) == 2048
    assert ns._default_step_fallback == (0, 0)


def test_default_step_fallback_does_not_admit_a_packed_forward():
    """A packed forward runs whole or not at all, so the fallback can't size it."""
    ns = _default_step_after_a_wide_chunk()
    ns._adaptive_chunk_size = Scheduler._adaptive_chunk_size.__get__(ns, Scheduler)
    plan = SimpleNamespace(
        tokens=2048,
        gathered_core=False,
        state=SimpleNamespace(
            base_size=0, tokens_processed=0, request=SimpleNamespace(request_id="r")
        ),
    )
    with (
        patch.object(sched_mod.mx, "get_active_memory", return_value=0),
        patch.object(sched_mod, "get_phys_footprint", return_value=ns._fake_current),
    ):
        assert not Scheduler._packed_prefill_fits(ns, [plan, plan])
