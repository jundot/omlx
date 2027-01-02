# SPDX-License-Identifier: Apache-2.0
"""Tests for ProcessMemoryEnforcer."""

import asyncio
import base64
import io
import logging
from contextlib import suppress
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from PIL import Image

import omlx.process_memory_enforcer as pme
import omlx.utils.image as images
import omlx.utils.psutil_compat as psutil_compat
from omlx.cache.paged_ssd_cache import SharedHotCacheBudget
from omlx.decode_activity import get_decode_activity
from omlx.engine.embedding import EmbeddingEngine
from omlx.engine.tts import TTSEngine
from omlx.engine_core import EngineCore
from omlx.process_memory_enforcer import ProcessMemoryEnforcer, tier_reserve_bytes
from omlx.scheduler import SchedulerConfig

# Readings the hard-pressure confirm window takes after the first one.
_CONFIRM_READS = ProcessMemoryEnforcer._HARD_READING_CONFIRM_READS


def _make_enforcer(
    engine_pool,
    ceiling: int = 10 * 1024**3,
    tier: str = "balanced",
    poll_interval: float = 0.1,
    soft_threshold: float = 1.0,
    hard_threshold: float = 1.0,
    breakdown: dict | None = None,
    **kwargs,
) -> ProcessMemoryEnforcer:
    """Build an enforcer with a deterministic hard ceiling.

    The new enforcer derives its ceiling from system_memory + tier +
    live available memory, which is impractical to mock per
    test. We replace `_get_hard_limit_bytes` AND `_get_ceiling_breakdown`
    with constants so tests can exercise the watermark logic without
    juggling system mocks. Pass ``breakdown`` to distinguish the three
    component ceilings (static/dynamic/metal_cap) for propagation tests;
    omit to use the same ``ceiling`` for all three (equivalent old
    behavior).

    Passing `ceiling=0` disables the limit.
    """
    enforcer = ProcessMemoryEnforcer(
        engine_pool=engine_pool,
        memory_guard_tier=tier,
        poll_interval=poll_interval,
        soft_threshold=soft_threshold,
        hard_threshold=hard_threshold,
        **kwargs,
    )
    enforcer._soft_threshold = soft_threshold
    enforcer._get_hard_limit_bytes = lambda: int(ceiling)
    enforcer._get_abort_limit_bytes = lambda: int(ceiling)
    if breakdown is None:
        breakdown = {
            "static": int(ceiling),
            "dynamic": int(ceiling),
            "metal_cap": int(ceiling),
            "hard_limit": int(ceiling),
        }
    enforcer._get_ceiling_breakdown = lambda: dict(breakdown)
    return enforcer


def _cycling(values):
    """side_effect helper: yield each value, then repeat the last forever.

    Lets tests express the meaningful sequence of mocked memory values
    without having to count exact call sites in _check_and_enforce (the
    new 2-watermark path re-reads phys_footprint after eviction).
    """
    if not values:
        raise ValueError("need at least one value")
    state = {"i": 0}

    def _next(*_args, **_kwargs):
        i = state["i"]
        if i < len(values) - 1:
            state["i"] = i + 1
        return values[i]

    return _next


def test_embedding_watermark_and_live_hot_cache_accounting(mock_engine_pool):
    config = SchedulerConfig()
    config.hot_cache_budget = SimpleNamespace(total_bytes=2 * 1024**3)
    engine = EmbeddingEngine("embedding-fixture", scheduler_config=config)
    mock_engine_pool._entries = {"embedding": _make_entry("embedding", engine)}
    enforcer = _make_enforcer(mock_engine_pool, ceiling=10 * 1024**3)
    enforcer._hot_cache_reserved_bytes = lambda: 3 * 1024**3
    enforcer._hot_cache_used_bytes = lambda: config.hot_cache_budget.total_bytes
    registry = get_decode_activity()
    registry.publish("chat-fixture", 1)
    try:
        enforcer._propagate_memory_limit()
        with (
            patch("omlx.engine.forward_fairness.mx") as fake_mx,
            patch(
                "omlx.engine.forward_fairness.get_phys_footprint",
                return_value=8 * 1024**3,
            ),
        ):
            fake_mx.get_active_memory.return_value = 4 * 1024**3
            # The 7 GiB watermark excludes the reserved hot-cache budget.
            assert not engine._fairness.should_clear_cache()
            # Read the current byte count, without waiting for an enforcer tick.
            config.hot_cache_budget.total_bytes = 0
            assert engine._fairness.should_clear_cache()
            enforcer._get_ceiling_breakdown = lambda: {"hard_limit": 0}
            enforcer._propagate_memory_limit()
            assert engine._fairness._memory_soft_limit_bytes == 0
            assert engine._fairness.should_clear_cache()
    finally:
        registry.remove("chat-fixture")


def _make_entry(model_id, engine=None, is_loading=False, is_pinned=False):
    """Create a mock EngineEntry."""
    entry = MagicMock()
    entry.model_id = model_id
    entry.engine = engine
    entry.is_loading = is_loading
    entry.is_pinned = is_pinned
    entry.abort_loading = False
    entry.in_use = 0
    entry.last_access = 0.0
    entry.pending_unload_reason = None
    entry.abort_requested = False
    return entry


def _close_coro(coro):
    """side_effect for patched asyncio.create_task that closes the coroutine.

    Tests that mock create_task to skip the background loop still pass the
    real `_enforcement_loop()` coroutine in. Closing it prevents the
    "coroutine was never awaited" RuntimeWarning at gc time.
    """
    if hasattr(coro, "close"):
        coro.close()
    return MagicMock()


class TestMacOSVMStats:
    """Tests for the host_statistics64 telemetry adapter."""

    def test_uses_layout_compatible_host_info64_count(self):
        class FakeLibc:
            def host_statistics64(self, host, flavor, stats, count):
                assert host == 123
                assert flavor == psutil_compat._HOST_VM_INFO64
                requested = count._obj.value
                assert requested <= 40
                # The kernel returns complete revisions, not partial fields.
                count._obj.value = 38 if requested >= 38 else 24
                stats[0] = 10
                stats[1] = 20
                stats[2] = 30
                stats[3] = 40
                stats[psutil_compat._VM_SPECULATIVE_INDEX] = 50
                if count._obj.value >= 38:
                    stats[psutil_compat._VM_COMPRESSOR_INDEX] = 60
                    stats[psutil_compat._VM_EXTERNAL_INDEX] = 70
                return 0

        with (
            patch.object(psutil_compat, "_libc", FakeLibc()),
            patch.object(psutil_compat, "_MACH_HOST", 123),
            patch.object(psutil_compat, "_VM_PAGE_SIZE", 4096),
        ):
            stats = pme.get_macos_vm_stats()

        assert stats == {
            "free": 10 * 4096,
            "active": 20 * 4096,
            "inactive": 30 * 4096,
            "wired": 40 * 4096,
            "speculative": 50 * 4096,
            "compressed": 60 * 4096,
            "external": 70 * 4096,
        }

    def test_short_host_info64_response_returns_none(self):
        class FakeLibc:
            def host_statistics64(self, host, flavor, stats, count):
                count._obj.value = 3
                return 0

        with (
            patch.object(psutil_compat, "_libc", FakeLibc()),
            patch.object(psutil_compat, "_MACH_HOST", 123),
        ):
            assert pme.get_macos_vm_stats() is None


@pytest.fixture
def mock_engine_pool():
    """Create a mock EnginePool with required methods."""
    pool = MagicMock()
    pool._lock = asyncio.Lock()
    pool._find_lru_victim = MagicMock(return_value="model-a")
    pool._unload_engine = AsyncMock()
    pool._entries = {}

    def _entry_busy(entry):
        if getattr(entry, "in_use", 0) > 0:
            return True
        engine = getattr(entry, "engine", None)
        has_active = getattr(engine, "has_active_requests", None)
        if callable(has_active):
            return has_active() is True
        return False

    def _find_pending_unload_ready_locked():
        candidates = []
        for mid, entry in pool._entries.items():
            if not getattr(entry, "pending_unload_reason", None):
                continue
            if (
                getattr(entry, "engine", None) is None
                or getattr(entry, "is_loading", False)
                or getattr(entry, "is_pinned", False)
                or _entry_busy(entry)
            ):
                continue
            candidates.append((getattr(entry, "last_access", 0.0), mid))
        if not candidates:
            return None
        candidates.sort()
        return candidates[0][1]

    async def _unload_pending_if_idle_locked(model_id):
        entry = pool._entries.get(model_id)
        if (
            entry is None
            or getattr(entry, "engine", None) is None
            or not getattr(entry, "pending_unload_reason", None)
            or getattr(entry, "is_loading", False)
            or getattr(entry, "is_pinned", False)
            or _entry_busy(entry)
        ):
            return False
        entry.pending_unload_reason = None
        entry.abort_requested = False
        await pool._unload_engine(model_id)
        return True

    def _mark_pending_unload_locked(model_id, reason, *, abort_requested=False):
        entry = pool._entries.get(model_id)
        if (
            entry is None
            or getattr(entry, "engine", None) is None
            or getattr(entry, "is_loading", False)
            or getattr(entry, "is_pinned", False)
        ):
            return False
        entry.pending_unload_reason = reason
        if abort_requested:
            entry.abort_requested = True
        return True

    pool._find_pending_unload_ready_locked = MagicMock(
        side_effect=_find_pending_unload_ready_locked
    )
    pool._unload_pending_if_idle_locked = AsyncMock(
        side_effect=_unload_pending_if_idle_locked
    )
    pool._mark_pending_unload_locked = MagicMock(
        side_effect=_mark_pending_unload_locked
    )
    pool._scheduled_pending_unloads = []
    pool._schedule_pending_unload_locked = MagicMock(
        side_effect=pool._scheduled_pending_unloads.append
    )
    return pool


@pytest.fixture(autouse=True)
def _empty_image_decode_cache():
    # Leftover images from other tests add a usage read to each pressure tick.
    images.clear_image_decode_cache()


@pytest.fixture
def enforcer(mock_engine_pool):
    """Create an enforcer with a fixed 10GB ceiling.

    Soft/hard thresholds default to 1.0 so legacy single-threshold tests
    keep treating the ceiling as the single trip point. Dedicated
    2-watermark tests construct their own enforcer with default thresholds.
    """
    return _make_enforcer(mock_engine_pool, ceiling=10 * 1024**3)


class TestAdaptivePolling:
    """Tests for adaptive ProcessMemoryEnforcer polling cadence."""

    def test_no_loaded_or_loading_models_uses_unloaded_idle_interval(self, enforcer):
        enforcer._engine_pool._entries = {
            f"model-{i}": _make_entry(f"model-{i}") for i in range(3)
        }

        assert enforcer._select_poll_interval() == 30.0

    def test_loading_model_uses_active_interval(self, enforcer):
        enforcer._engine_pool._entries = {
            "loading": _make_entry("loading", is_loading=True)
        }

        assert enforcer._select_poll_interval() == enforcer._active_poll_interval

    def test_loaded_idle_model_uses_loaded_idle_interval(self, enforcer):
        engine = MagicMock()
        engine.has_active_requests.return_value = False
        enforcer._engine_pool._entries = {
            "loaded": _make_entry("loaded", engine=engine)
        }

        assert enforcer._select_poll_interval() == 10.0

    def test_loaded_active_model_uses_active_interval(self, enforcer):
        engine = MagicMock()
        engine.has_active_requests.return_value = True
        enforcer._engine_pool._entries = {
            "active": _make_entry("active", engine=engine)
        }

        assert enforcer._select_poll_interval() == enforcer._active_poll_interval

    def test_pressure_uses_active_interval(self, enforcer):
        enforcer._pressure_level = "soft"

        assert enforcer._select_poll_interval() == enforcer._active_poll_interval

    def test_activity_hint_uses_active_interval(self, enforcer):
        enforcer._engine_pool._entries = {}
        enforcer.wake(active=True)

        assert enforcer._select_poll_interval() == enforcer._active_poll_interval

    @pytest.mark.asyncio
    async def test_wake_interrupts_idle_sleep(self, enforcer):
        enforcer._engine_pool._entries = {}
        enforcer._running = True
        enforcer._check_and_enforce = AsyncMock()
        enforcer._check_ttl = AsyncMock()

        task = asyncio.create_task(enforcer._enforcement_loop())
        try:
            for _ in range(20):
                if enforcer._check_and_enforce.await_count >= 1:
                    break
                await asyncio.sleep(0.01)
            assert enforcer._check_and_enforce.await_count >= 1

            enforcer.wake()
            for _ in range(20):
                if enforcer._check_and_enforce.await_count >= 2:
                    break
                await asyncio.sleep(0.01)

            assert enforcer._check_and_enforce.await_count >= 2
        finally:
            enforcer._running = False
            enforcer.wake()
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task


class TestCheckAndEnforce:
    """Tests for _check_and_enforce method."""

    @pytest.mark.asyncio
    async def test_no_action_when_under_limit(self, enforcer):
        """No eviction when memory is under limit."""
        with patch("omlx.process_memory_enforcer.mx") as mock_mx:
            mock_mx.get_active_memory.return_value = 5 * 1024**3
            await enforcer._check_and_enforce()
        enforcer._engine_pool._unload_engine.assert_not_called()

    @pytest.mark.asyncio
    async def test_no_action_at_exact_limit(self, enforcer):
        """No eviction when memory is exactly at limit."""
        with patch("omlx.process_memory_enforcer.mx") as mock_mx:
            mock_mx.get_active_memory.return_value = 10 * 1024**3
            await enforcer._check_and_enforce()
        enforcer._engine_pool._unload_engine.assert_not_called()

    @pytest.mark.asyncio
    async def test_evicts_when_over_limit(self, enforcer):
        """Evicts LRU model when over limit (multiple models loaded)."""
        # Need at least 2 loaded non-pinned models for eviction path
        engine_a = MagicMock()
        engine_a.abort_all_requests = AsyncMock(return_value=0)
        engine_b = MagicMock()
        engine_b.abort_all_requests = AsyncMock(return_value=0)
        entry_a = _make_entry("model-a", engine=engine_a)
        entry_b = _make_entry("model-b", engine=engine_b)
        enforcer._engine_pool._entries = {
            "model-a": entry_a,
            "model-b": entry_b,
        }
        enforcer._engine_pool._find_lru_victim.return_value = "model-a"

        async def fake_unload(model_id):
            enforcer._engine_pool._drop_engram_codes.assert_called_once_with()
            enforcer._engine_pool._entries[model_id].engine = None

        enforcer._engine_pool._unload_engine.side_effect = fake_unload

        with patch("omlx.process_memory_enforcer.mx") as mock_mx:
            mock_mx.get_active_memory.side_effect = _cycling(
                [
                    15 * 1024**3,  # Initial check (over limit)
                    *[15 * 1024**3] * _CONFIRM_READS,
                    15 * 1024**3,  # Re-check before eviction loop
                    8 * 1024**3,  # After eviction (under limit)
                ]
            )
            await enforcer._check_and_enforce()
        enforcer._engine_pool._unload_engine.assert_called_once_with("model-a")

    @pytest.mark.asyncio
    async def test_stops_when_all_pinned(self, enforcer):
        """Stops eviction when all models are pinned (no victim)."""
        enforcer._engine_pool._find_lru_victim.return_value = None
        # Add a pinned loaded model so the log says "pinned"
        engine = MagicMock()
        engine.abort_all_requests = AsyncMock(return_value=3)
        entry = _make_entry("pinned-model", engine=engine, is_pinned=True)
        enforcer._engine_pool._entries = {"pinned-model": entry}
        with patch("omlx.process_memory_enforcer.mx") as mock_mx:
            mock_mx.get_active_memory.side_effect = _cycling(
                [
                    11 * 1024**3,  # Initial check, over ceiling but not emergency
                    11 * 1024**3,  # Re-check in loop
                ]
            )
            await enforcer._check_and_enforce()
        enforcer._engine_pool._unload_engine.assert_not_called()
        engine.abort_all_requests.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_evicts_multiple_models(self, enforcer):
        """Evicts multiple models in sequence until under limit."""
        # Need 3 loaded non-pinned models for sequential eviction
        engine_a = MagicMock()
        engine_a.abort_all_requests = AsyncMock(return_value=0)
        engine_b = MagicMock()
        engine_b.abort_all_requests = AsyncMock(return_value=0)
        engine_c = MagicMock()
        engine_c.abort_all_requests = AsyncMock(return_value=0)
        entry_a = _make_entry("model-a", engine=engine_a)
        entry_b = _make_entry("model-b", engine=engine_b)
        entry_c = _make_entry("model-c", engine=engine_c)
        enforcer._engine_pool._entries = {
            "model-a": entry_a,
            "model-b": entry_b,
            "model-c": entry_c,
        }
        enforcer._engine_pool._find_lru_victim.side_effect = [
            "model-a",
            "model-b",
        ]

        async def fake_unload(model_id):
            enforcer._engine_pool._entries[model_id].engine = None

        enforcer._engine_pool._unload_engine.side_effect = fake_unload

        with patch("omlx.process_memory_enforcer.mx") as mock_mx:
            mock_mx.get_active_memory.side_effect = _cycling(
                [
                    20 * 1024**3,  # Initial check
                    *[20 * 1024**3] * _CONFIRM_READS,
                    20 * 1024**3,  # Re-check (still over)
                    15 * 1024**3,  # After first eviction (still over)
                    8 * 1024**3,  # After second eviction (under limit)
                ]
            )
            await enforcer._check_and_enforce()
        assert enforcer._engine_pool._unload_engine.call_count == 2

    @pytest.mark.asyncio
    async def test_aborts_loading_model_when_no_lru_victim(self, enforcer):
        """Aborts a loading model when no LRU victim is available."""
        enforcer._engine_pool._find_lru_victim.return_value = None
        loading_entry = _make_entry("loading-model", engine=None, is_loading=True)
        enforcer._engine_pool._entries = {"loading-model": loading_entry}

        with patch("omlx.process_memory_enforcer.mx") as mock_mx:
            mock_mx.get_active_memory.side_effect = _cycling(
                [
                    15 * 1024**3,  # Initial check
                    15 * 1024**3,  # Re-check in loop
                ]
            )
            await enforcer._check_and_enforce()

        assert loading_entry.abort_loading is True
        enforcer._engine_pool._unload_engine.assert_not_called()

    @pytest.mark.asyncio
    async def test_evicts_lru_before_aborting_loading(self, enforcer):
        """Evicts LRU models first, then aborts loading model."""
        # Need 2 loaded non-pinned so model-a gets evicted (not abort path)
        engine_a = MagicMock()
        engine_a.abort_all_requests = AsyncMock(return_value=0)
        engine_b = MagicMock()
        engine_b.abort_all_requests = AsyncMock(return_value=0)
        entry_a = _make_entry("model-a", engine=engine_a)
        entry_b = _make_entry("model-b", engine=engine_b)
        loading_entry = _make_entry("loading-model", engine=None, is_loading=True)
        enforcer._engine_pool._entries = {
            "model-a": entry_a,
            "model-b": entry_b,
            "loading-model": loading_entry,
        }

        async def fake_unload(model_id):
            enforcer._engine_pool._entries[model_id].engine = None

        enforcer._engine_pool._unload_engine.side_effect = fake_unload

        # First call returns victim, second call returns None
        enforcer._engine_pool._find_lru_victim.side_effect = [
            "model-a",
            None,
        ]

        with patch("omlx.process_memory_enforcer.mx") as mock_mx:
            mock_mx.get_active_memory.side_effect = _cycling(
                [
                    20 * 1024**3,  # Initial check
                    *[20 * 1024**3] * _CONFIRM_READS,
                    20 * 1024**3,  # Re-check (still over)
                    15 * 1024**3,  # After eviction (still over)
                ]
            )
            await enforcer._check_and_enforce()

        # LRU victim evicted first
        enforcer._engine_pool._unload_engine.assert_called_once_with("model-a")
        # Then loading model abort requested
        assert loading_entry.abort_loading is True

    @pytest.mark.asyncio
    async def test_no_models_loaded_or_loading(self, enforcer):
        """Logs correctly when no models are loaded or loading."""
        enforcer._engine_pool._find_lru_victim.return_value = None
        enforcer._engine_pool._entries = {}

        with patch("omlx.process_memory_enforcer.mx") as mock_mx:
            mock_mx.get_active_memory.side_effect = _cycling(
                [
                    15 * 1024**3,  # Initial check
                    15 * 1024**3,  # Re-check
                ]
            )
            await enforcer._check_and_enforce()
        # Should not raise, just log warning


class TestCurrentUsageTelemetry:
    """Tests for enforcer memory telemetry threading behavior."""

    def test_idle_usage_keeps_direct_mlx_telemetry(self, enforcer):
        """Idle accounting preserves the legacy max(active, phys_footprint)."""
        with (
            patch("omlx.process_memory_enforcer.mx") as mock_mx,
            patch(
                "omlx.process_memory_enforcer.get_phys_footprint",
                return_value=3 * 1024**3,
            ),
        ):
            mock_mx.get_active_memory.return_value = 5 * 1024**3
            assert enforcer._current_usage_bytes() == 5 * 1024**3
        mock_mx.get_active_memory.assert_called_once()

    def test_usage_includes_models_served_out_of_process(self, enforcer):
        """Splash memory counts: evicting the model frees it too."""
        enforcer._engine_pool.external_process_memory_bytes = MagicMock(
            return_value=6 * 1024**3
        )
        with (
            patch("omlx.process_memory_enforcer.mx") as mock_mx,
            patch(
                "omlx.process_memory_enforcer.get_phys_footprint",
                return_value=3 * 1024**3,
            ),
        ):
            mock_mx.get_active_memory.return_value = 5 * 1024**3
            assert enforcer._current_usage_bytes() == 11 * 1024**3

    def test_active_usage_uses_cached_executor_sample_without_mlx(self, enforcer):
        """Active decode ticks must not call MLX from the enforcer thread."""
        scheduler = MagicMock()
        scheduler.get_cached_mlx_active_memory_bytes.return_value = 7 * 1024**3
        engine = MagicMock()
        engine.has_active_requests.return_value = True
        engine.scheduler = scheduler
        enforcer._engine_pool._entries = {"m": _make_entry("m", engine=engine)}

        with (
            patch("omlx.process_memory_enforcer.mx") as mock_mx,
            patch(
                "omlx.process_memory_enforcer.get_phys_footprint",
                return_value=5 * 1024**3,
            ),
        ):
            mock_mx.get_active_memory.side_effect = AssertionError(
                "background enforcer touched MLX during active decode"
            )
            assert enforcer._current_usage_bytes() == 7 * 1024**3
        mock_mx.get_active_memory.assert_not_called()

    def test_active_usage_keeps_phys_footprint_when_it_dominates(self, enforcer):
        scheduler = MagicMock()
        scheduler.get_cached_mlx_active_memory_bytes.return_value = 4 * 1024**3
        engine = MagicMock()
        engine.has_active_requests.return_value = True
        engine.scheduler = scheduler
        enforcer._engine_pool._entries = {"m": _make_entry("m", engine=engine)}

        with (
            patch("omlx.process_memory_enforcer.mx") as mock_mx,
            patch(
                "omlx.process_memory_enforcer.get_phys_footprint",
                return_value=9 * 1024**3,
            ),
        ):
            assert enforcer._current_usage_bytes() == 9 * 1024**3
        mock_mx.get_active_memory.assert_not_called()

    def test_hard_limit_reuses_cached_metal_cap(self, mock_engine_pool):
        enforcer = ProcessMemoryEnforcer(
            engine_pool=mock_engine_pool,
            memory_guard_tier="custom",
            memory_guard_custom_ceiling_gb=1024.0,
        )
        enforcer._effective_metal_cap_bytes = 48 * 1024**3
        with (
            patch("omlx.settings.get_system_memory", return_value=64 * 1024**3),
            patch(
                "omlx.process_memory_enforcer.get_effective_metal_cap_bytes",
                side_effect=AssertionError("Metal cap cache was bypassed"),
            ),
        ):
            assert enforcer._get_hard_limit_bytes() == 48 * 1024**3

    @pytest.mark.asyncio
    async def test_poll_loop_picks_up_runtime_metal_cap_raise(self, mock_engine_pool):
        """A raised iogpu.wired_limit_mb reaches the scheduler without a restart."""
        enforcer = _make_enforcer(mock_engine_pool)
        enforcer._prefill_memory_guard = True
        enforcer._effective_metal_cap_bytes = 8 * 1024**3
        # _make_enforcer pins the breakdown, so expose the cached cap through it.
        enforcer._get_ceiling_breakdown = lambda: {
            "static": 0,
            "dynamic": 0,
            "metal_cap": enforcer._get_effective_metal_cap_bytes(),
            "hard_limit": 10 * 1024**3,
        }
        scheduler = MagicMock(spec=[])
        engine = MagicMock(spec=[])
        engine.scheduler = scheduler
        mock_engine_pool._entries = {"model-a": _make_entry("model-a", engine=engine)}

        with patch.object(
            pme, "get_effective_metal_cap_bytes", return_value=12 * 1024**3
        ):
            await enforcer._check_and_enforce()
        assert scheduler._memory_metal_cap_bytes == 12 * 1024**3

        with patch.object(
            pme, "get_effective_metal_cap_bytes", return_value=16 * 1024**3
        ) as reader:
            await enforcer._check_and_enforce()
        reader.assert_not_called()
        assert scheduler._memory_metal_cap_bytes == 12 * 1024**3


class TestDisabledWhenCeilingZero:
    """Tests for enforcement disabled when the ceiling is 0 (guard off)."""

    @pytest.mark.asyncio
    async def test_no_enforce_when_ceiling_zero(self, mock_engine_pool):
        """No enforcement when ceiling is 0 (guard disabled)."""
        enforcer = _make_enforcer(mock_engine_pool, ceiling=0)
        engine = MagicMock()
        engine.abort_all_requests = AsyncMock(return_value=0)
        entry = _make_entry("model-a", engine=engine)
        mock_engine_pool._entries = {"model-a": entry}

        with patch("omlx.process_memory_enforcer.mx") as mock_mx:
            mock_mx.get_active_memory.return_value = 50 * 1024**3
            await enforcer._check_and_enforce()

        engine.abort_all_requests.assert_not_awaited()
        mock_engine_pool._unload_engine.assert_not_called()

    @pytest.mark.asyncio
    async def test_no_enforce_when_guard_off(self, mock_engine_pool):
        """No enforcement when memory guard toggle is off."""
        enforcer = _make_enforcer(mock_engine_pool, ceiling=0)
        with patch("omlx.process_memory_enforcer.mx") as mock_mx:
            mock_mx.get_active_memory.return_value = 50 * 1024**3
            await enforcer._check_and_enforce()

        mock_engine_pool._unload_engine.assert_not_called()

    @pytest.mark.asyncio
    async def test_propagate_zero_disables_inline_prefill_check(self, mock_engine_pool):
        """Propagating ceiling=0 sets scheduler limit to 0 (disabled)."""
        enforcer = _make_enforcer(
            mock_engine_pool,
            ceiling=0,
            breakdown={
                "static": 0,
                "dynamic": 0,
                "metal_cap": 0,
                "hard_limit": 0,
            },
        )
        bg = MagicMock(spec=[])
        bg._memory_limit_bytes = 999
        bg._memory_hard_limit_bytes = 999
        scheduler = MagicMock(spec=[])
        scheduler._memory_limit_bytes = 999
        scheduler._memory_hard_limit_bytes = 999
        scheduler.batch_generator = bg
        engine = MagicMock(spec=[])
        engine.scheduler = scheduler
        entry = _make_entry("model-a", engine=engine)
        mock_engine_pool._entries = {"model-a": entry}

        enforcer._propagate_memory_limit()

        assert scheduler._memory_limit_bytes == 0
        assert scheduler._memory_hard_limit_bytes == 0
        assert bg._memory_limit_bytes == 0
        assert bg._memory_hard_limit_bytes == 0

    @pytest.mark.asyncio
    async def test_propagate_marks_guard_state_trustworthy(self, mock_engine_pool):
        """Propagation must reach the scheduler even when the guard is
        disabled and every ceiling propagates as 0."""
        enforcer = _make_enforcer(
            mock_engine_pool,
            ceiling=0,
            prefill_memory_guard=False,
            breakdown={
                "static": 0,
                "dynamic": 0,
                "metal_cap": 0,
                "hard_limit": 0,
            },
        )
        scheduler = MagicMock(spec=[])
        engine = MagicMock(spec=[])
        engine.scheduler = scheduler
        entry = _make_entry("model-a", engine=engine)
        mock_engine_pool._entries = {"model-a": entry}

        enforcer._propagate_memory_limit()

        assert scheduler._prefill_memory_guard is False
        assert scheduler._memory_hard_limit_bytes == 0

    @pytest.mark.asyncio
    async def test_propagate_ceiling_components_to_scheduler(self, mock_engine_pool):
        """All three component ceilings + the tier name must reach the
        scheduler so the binding-aware rejection message has the inputs
        it needs to identify which knob the operator should turn."""
        static_b = 64 * 1024**3
        dynamic_b = 16 * 1024**3
        metal_b = 48 * 1024**3
        enforcer = _make_enforcer(
            mock_engine_pool,
            tier="custom",
            ceiling=min(static_b, dynamic_b, metal_b),
            breakdown={
                "static": static_b,
                "dynamic": dynamic_b,
                "metal_cap": metal_b,
                "hard_limit": min(static_b, dynamic_b, metal_b),
            },
        )
        scheduler = MagicMock(spec=[])
        scheduler._memory_limit_bytes = 0
        scheduler._memory_hard_limit_bytes = 0
        scheduler._memory_static_ceiling_bytes = 0
        scheduler._memory_dynamic_ceiling_bytes = 0
        scheduler._memory_metal_cap_bytes = 0
        scheduler._memory_guard_tier = "balanced"
        scheduler._prefill_headroom_safety = 0.0
        scheduler.batch_generator = None
        engine = MagicMock(spec=[])
        engine.scheduler = scheduler
        entry = _make_entry("model-a", engine=engine)
        mock_engine_pool._entries = {"model-a": entry}

        enforcer._propagate_memory_limit()

        assert scheduler._memory_static_ceiling_bytes == static_b
        assert scheduler._memory_dynamic_ceiling_bytes == dynamic_b
        assert scheduler._memory_metal_cap_bytes == metal_b
        assert scheduler._memory_hot_cache_reserved_bytes == 0
        assert scheduler._memory_guard_tier == "custom", (
            "tier name must reach the scheduler so the advice ladder can "
            "distinguish dynamic-on-custom (raise custom_ceiling_bytes) "
            "from dynamic-on-reclaim-tier (close other apps)"
        )
        assert scheduler._prefill_headroom_safety == 0.95
        assert (
            scheduler._memory_hard_limit_bytes == dynamic_b
        ), "hard limit must be min of the three components"

    @pytest.mark.asyncio
    async def test_propagates_hot_cache_reservation_for_binding_messages(
        self, mock_engine_pool
    ):
        """The scheduler hard limit subtracts hot-cache reservation, so the
        rejection formatter needs the same reservation to identify which
        original component is binding."""
        static_b = 64 * 1024**3
        dynamic_b = 32 * 1024**3
        metal_b = 16 * 1024**3
        hot_reserved_b = 2 * 1024**3
        enforcer = _make_enforcer(
            mock_engine_pool,
            ceiling=metal_b,
            breakdown={
                "static": static_b,
                "dynamic": dynamic_b,
                "metal_cap": metal_b,
                "hard_limit": metal_b,
            },
        )
        enforcer._hot_cache_reserved_bytes = lambda: hot_reserved_b
        scheduler = MagicMock(spec=[])
        scheduler._memory_limit_bytes = 0
        scheduler._memory_hard_limit_bytes = 0
        scheduler._memory_hard_watermark_bytes = 0
        scheduler._memory_static_ceiling_bytes = 0
        scheduler._memory_dynamic_ceiling_bytes = 0
        scheduler._memory_metal_cap_bytes = 0
        scheduler._memory_hot_cache_reserved_bytes = 0
        scheduler.batch_generator = None
        engine = MagicMock(spec=[])
        engine.scheduler = scheduler
        entry = _make_entry("model-a", engine=engine)
        mock_engine_pool._entries = {"model-a": entry}

        enforcer._propagate_memory_limit()

        assert scheduler._memory_hard_limit_bytes == metal_b - hot_reserved_b
        assert scheduler._memory_hard_watermark_bytes == int(
            (metal_b - hot_reserved_b) * enforcer._hard_threshold
        )
        assert scheduler._memory_static_ceiling_bytes == static_b
        assert scheduler._memory_dynamic_ceiling_bytes == dynamic_b
        assert scheduler._memory_metal_cap_bytes == metal_b
        assert scheduler._memory_hot_cache_reserved_bytes == hot_reserved_b


class TestPrefillMemoryGuardToggle:
    """Tests for prefill_memory_guard setter and Metal limit management."""

    def test_enable_guard_is_noop_for_metal_limits(self, enforcer):
        """Enabling guard does NOT call Metal limits (no-op since #429)."""
        with patch("omlx.process_memory_enforcer.mx") as mock_mx:
            enforcer._running = True

            enforcer.prefill_memory_guard = True
            assert enforcer.prefill_memory_guard is True
            mock_mx.set_memory_limit.assert_not_called()
            mock_mx.set_cache_limit.assert_not_called()

    def test_disable_guard_is_noop_for_metal_limits(self, enforcer):
        """Disabling guard does NOT call Metal limits (no-op since #429)."""
        with patch("omlx.process_memory_enforcer.mx") as mock_mx:
            enforcer._running = True

            enforcer.prefill_memory_guard = True
            enforcer.prefill_memory_guard = False
            assert enforcer.prefill_memory_guard is False
            mock_mx.set_memory_limit.assert_not_called()
            mock_mx.set_cache_limit.assert_not_called()

    def test_disable_guard_noop_without_prior_limits(self, enforcer):
        """Disabling guard when no limits were set does not call mx."""
        with patch("omlx.process_memory_enforcer.mx") as mock_mx:
            enforcer._running = True

            # Disable without enabling first
            enforcer.prefill_memory_guard = False
            mock_mx.set_memory_limit.assert_not_called()
            mock_mx.set_cache_limit.assert_not_called()


class TestStaticCeiling:
    """Static ceiling = total RAM minus the tier reserve for other apps."""

    GB = 1024**3

    @pytest.mark.parametrize(
        "tier,total_gb,expected_reserve",
        [
            ("safe", 16, 6 * 1024**3),
            ("safe", 64, int(64 * 1024**3 * 0.20)),
            ("safe", 128, 16 * 1024**3),
            ("balanced", 16, 3 * 1024**3),
            ("balanced", 64, int(64 * 1024**3 * 0.08)),
            ("balanced", 128, 8 * 1024**3),
            ("aggressive", 16, int(1.5 * 1024**3)),
            ("aggressive", 128, int(128 * 1024**3 * 0.02)),
            ("aggressive", 512, 4 * 1024**3),
        ],
    )
    def test_tier_reserve(self, mock_engine_pool, tier, total_gb, expected_reserve):
        enforcer = ProcessMemoryEnforcer(
            engine_pool=mock_engine_pool, memory_guard_tier=tier
        )
        with patch("omlx.settings.get_system_memory") as mock_mem:
            mock_mem.return_value = total_gb * self.GB
            result = enforcer._get_static_ceiling()
        assert result == total_gb * self.GB - expected_reserve

    def test_custom_uses_2gb_reserve_on_large_system(self, mock_engine_pool):
        enforcer = ProcessMemoryEnforcer(
            engine_pool=mock_engine_pool,
            memory_guard_tier="custom",
            memory_guard_custom_ceiling_gb=50.0,
        )
        with patch("omlx.settings.get_system_memory") as mock_mem:
            mock_mem.return_value = 64 * 1024**3
            result = enforcer._get_static_ceiling()
        assert result == 62 * 1024**3

    def test_custom_uses_2gb_reserve_on_small_system(self, mock_engine_pool):
        enforcer = ProcessMemoryEnforcer(
            engine_pool=mock_engine_pool,
            memory_guard_tier="custom",
            memory_guard_custom_ceiling_gb=8.0,
        )
        with patch("omlx.settings.get_system_memory") as mock_mem:
            mock_mem.return_value = 12 * 1024**3
            result = enforcer._get_static_ceiling()
        assert result == 10 * 1024**3


class TestDynamicCeilingReserve:
    """Dynamic ceiling = phys + free + inactive + ratio * other apps' active
    - tier reserve (host_statistics64 path)."""

    GB = 1024**3
    STATS = {
        "free": 10 * 1024**3,
        "inactive": 4 * 1024**3,
        "active": 8 * 1024**3,
        "wired": 2 * 1024**3,
    }

    def _dynamic(
        self, mock_engine_pool, tier, *, phys, graphics=0, total=64, stats=None
    ):
        enforcer = ProcessMemoryEnforcer(
            engine_pool=mock_engine_pool, memory_guard_tier=tier
        )
        with (
            patch("omlx.settings.get_system_memory", return_value=total * self.GB),
            patch(
                "omlx.process_memory_enforcer.get_phys_footprint",
                return_value=phys,
            ),
            patch(
                "omlx.process_memory_enforcer.get_graphics_footprint",
                return_value=graphics,
            ),
            patch(
                "omlx.process_memory_enforcer.get_macos_vm_stats",
                return_value=stats or self.STATS,
            ),
        ):
            return enforcer._get_dynamic_ceiling()

    def test_safe_keeps_reserve_free_without_squeezing_other_apps(
        self, mock_engine_pool
    ):
        result = self._dynamic(mock_engine_pool, "safe", phys=1 * self.GB)
        reserve = tier_reserve_bytes("safe", 64 * self.GB)
        assert result == 1 * self.GB + 10 * self.GB + 4 * self.GB - reserve

    @pytest.mark.parametrize("tier,ratio", [("balanced", 0.25), ("aggressive", 0.5)])
    def test_tier_compresses_part_of_other_apps_active(
        self, mock_engine_pool, tier, ratio
    ):
        # 3 GB of oMLX's 5 GB footprint is Metal (wired); its 2 GB CPU part
        # sits in the active count and is not another app's memory.
        result = self._dynamic(
            mock_engine_pool, tier, phys=5 * self.GB, graphics=3 * self.GB
        )
        reserve = tier_reserve_bytes(tier, 64 * self.GB)
        other_active = 8 * self.GB - 2 * self.GB
        assert result == (
            5 * self.GB
            + 10 * self.GB
            + 4 * self.GB
            + int(other_active * ratio)
            - reserve
        )

    def test_active_file_cache_counts_as_reclaimable(self, mock_engine_pool):
        """A model file just read sits in the active queue but drops freely."""
        result = self._dynamic(
            mock_engine_pool,
            "safe",
            phys=1 * self.GB,
            stats={**self.STATS, "external": 12 * self.GB},
        )
        reserve = tier_reserve_bytes("safe", 64 * self.GB)
        # 12 GB of file cache, 4 GB of it already inactive.
        assert result == 1 * self.GB + 10 * self.GB + 12 * self.GB - reserve

    def test_safer_tier_never_allows_more(self, mock_engine_pool):
        ceilings = [
            self._dynamic(mock_engine_pool, tier, phys=1 * self.GB)
            for tier in ("safe", "balanced", "aggressive")
        ]
        assert ceilings[0] < ceilings[1] < ceilings[2]

    def test_macos_vm_stat_failure_uses_compat_available(self, mock_engine_pool):
        enforcer = ProcessMemoryEnforcer(
            engine_pool=mock_engine_pool, memory_guard_tier="balanced"
        )
        with (
            patch("omlx.settings.get_system_memory", return_value=64 * self.GB),
            patch(
                "omlx.process_memory_enforcer.get_phys_footprint",
                return_value=2 * 1024**3,
            ),
            patch(
                "omlx.process_memory_enforcer.get_macos_vm_stats",
                return_value=None,
            ),
            patch(
                "omlx.process_memory_enforcer.psutil_compat.virtual_memory",
                return_value=SimpleNamespace(available=15 * 1024**3),
            ) as mock_virtual_memory,
        ):
            result = enforcer._get_dynamic_ceiling()

        reserve = tier_reserve_bytes("balanced", 64 * self.GB)
        assert result == 2 * 1024**3 + 15 * 1024**3 - reserve
        mock_virtual_memory.assert_called_once()

    def test_compat_failure_falls_back_to_static_ceiling(self, mock_engine_pool):
        enforcer = ProcessMemoryEnforcer(
            engine_pool=mock_engine_pool, memory_guard_tier="balanced"
        )
        with (
            patch(
                "omlx.process_memory_enforcer.get_phys_footprint",
                return_value=2 * 1024**3,
            ),
            patch(
                "omlx.process_memory_enforcer.get_macos_vm_stats",
                return_value=None,
            ),
            patch(
                "omlx.process_memory_enforcer.psutil_compat.virtual_memory",
                side_effect=RuntimeError(
                    "host_statistics64(HOST_VM_INFO64) syscall failed"
                ),
            ),
            patch("omlx.settings.get_system_memory", return_value=64 * 1024**3),
        ):
            result = enforcer._get_dynamic_ceiling()

        assert result == 64 * self.GB - tier_reserve_bytes("balanced", 64 * self.GB)

    def _read_sequence(self, mock_engine_pool, samples):
        """Dynamic ceilings for successive (phys, free, now) reads."""
        enforcer = ProcessMemoryEnforcer(
            engine_pool=mock_engine_pool, memory_guard_tier="safe"
        )
        ceilings = []
        for phys, free, now in samples:
            with (
                patch("omlx.settings.get_system_memory", return_value=64 * self.GB),
                patch(
                    "omlx.process_memory_enforcer.get_phys_footprint",
                    return_value=phys * self.GB,
                ),
                patch(
                    "omlx.process_memory_enforcer.get_macos_vm_stats",
                    return_value={**self.STATS, "free": free * self.GB},
                ),
                patch("omlx.process_memory_enforcer.time.monotonic", return_value=now),
            ):
                ceilings.append(enforcer._get_dynamic_ceiling())
        return ceilings

    def test_released_memory_counts_until_vm_stat_frees_it(self, mock_engine_pool):
        """A Metal cache clear drops phys before vm_stat raises free (#4213)."""
        ceilings = self._read_sequence(
            mock_engine_pool,
            [(40, 10, 0.0), (25, 10, 0.5), (25, 18, 0.8), (25, 25, 1.2)],
        )
        assert ceilings == [ceilings[0]] * 4

    def test_release_credit_is_spent_and_expires(self, mock_engine_pool):
        ceilings = self._read_sequence(
            mock_engine_pool,
            [
                (40, 10, 0.0),
                # Another app takes 4 GB of free memory.
                (40, 6, 0.2),
                # oMLX releases 10 GB, then allocates 6 GB of it again.
                (30, 6, 0.4),
                (36, 6, 0.6),
                # A later release does not extend the first one's window.
                (35, 6, 1.6),
                (35, 6, 2.5),
            ],
        )
        base = 54 * self.GB - tier_reserve_bytes("safe", 64 * self.GB)
        assert ceilings == [
            base,
            base - 4 * self.GB,
            base - 4 * self.GB,
            base - 4 * self.GB,
            base - 4 * self.GB,
            base - 8 * self.GB,
        ]

    def test_free_rise_seen_before_release_adds_no_credit(self, mock_engine_pool):
        ceilings = self._read_sequence(
            mock_engine_pool, [(40, 10, 0.0), (40, 20, 0.3), (30, 20, 0.6)]
        )
        assert ceilings[2] == ceilings[0]


class TestDynamicCeilingCustom:
    """tier == custom: dynamic is the user-specified value, panic-safe via min()."""

    def test_custom_ceiling_returned_verbatim(self, mock_engine_pool):
        enforcer = ProcessMemoryEnforcer(
            engine_pool=mock_engine_pool,
            memory_guard_tier="custom",
            memory_guard_custom_ceiling_gb=24.0,
        )
        assert enforcer._get_dynamic_ceiling() == 24 * 1024**3

    def test_custom_setter_updates_ceiling(self, mock_engine_pool):
        enforcer = ProcessMemoryEnforcer(
            engine_pool=mock_engine_pool,
            memory_guard_tier="custom",
            memory_guard_custom_ceiling_gb=10.0,
        )
        enforcer.memory_guard_custom_ceiling_bytes = 30 * 1024**3
        assert enforcer._get_dynamic_ceiling() == 30 * 1024**3

    def test_custom_clamped_by_static_and_metal_cap(self, mock_engine_pool):
        """User can type any number; the final ceiling is still min(static,
        dynamic, metal_cap) so out-of-range values are panic-safe."""
        enforcer = ProcessMemoryEnforcer(
            engine_pool=mock_engine_pool,
            memory_guard_tier="custom",
            memory_guard_custom_ceiling_gb=1024.0,  # absurdly large
        )
        with (
            patch("omlx.settings.get_system_memory", return_value=64 * 1024**3),
            patch(
                "omlx.process_memory_enforcer.get_effective_metal_cap_bytes",
                return_value=48 * 1024**3,
            ),
        ):
            ceiling = enforcer._get_hard_limit_bytes()
        # static = 64 - 2 = 62 GB; metal = 48 GB; custom = 1024 GB
        # → clamped to metal 48 GB
        assert ceiling == 48 * 1024**3


class TestUsageAfterPoolRelease:
    def test_idle_usage_discounts_released_pool(self, mock_engine_pool):
        """The enforcer must not read a just-cleared pool as pressure."""
        gb = 1024**3
        enforcer = ProcessMemoryEnforcer(engine_pool=mock_engine_pool)
        mock_engine_pool._entries = {}
        with (
            patch("omlx.process_memory_enforcer.mx") as mock_mx,
            patch(
                "omlx.process_memory_enforcer.get_phys_footprint",
                return_value=40 * gb,
            ),
            patch(
                "omlx.utils.metal_sync.get_graphics_footprint",
                return_value=30 * gb,
            ),
        ):
            mock_mx.get_active_memory.return_value = 22 * gb
            mock_mx.get_cache_memory.side_effect = [8 * gb, 0]
            assert enforcer._current_usage_bytes() == 40 * gb
            assert enforcer._current_usage_bytes() == 32 * gb

    def test_busy_usage_reuses_the_last_fresh_lag(self, mock_engine_pool):
        """With requests running the enforcer has only cached MLX samples."""
        from omlx.utils import metal_sync

        gb = 1024**3
        enforcer = ProcessMemoryEnforcer(engine_pool=mock_engine_pool)
        with (
            patch.object(enforcer, "_has_active_requests", return_value=True),
            patch.object(
                enforcer,
                "_cached_executor_mlx_memory_bytes",
                return_value=(22 * gb, 22 * gb),
            ),
            patch(
                "omlx.process_memory_enforcer.get_phys_footprint",
                return_value=40 * gb,
            ),
            patch(
                "omlx.utils.metal_sync.get_graphics_footprint",
                return_value=30 * gb,
            ),
            patch("omlx.utils.metal_sync.time.monotonic", return_value=100.0),
        ):
            metal_sync._last_unreleased = (99.0, 8 * gb, 22 * gb)
            assert enforcer._current_usage_bytes() == 32 * gb
            metal_sync._last_unreleased = (90.0, 8 * gb, 22 * gb)
            assert enforcer._current_usage_bytes() == 40 * gb


class TestCustomCeilingUnset:
    def test_unset_custom_ceiling_keeps_static_and_metal_limits(self, mock_engine_pool):
        enforcer = ProcessMemoryEnforcer(
            engine_pool=mock_engine_pool,
            memory_guard_tier="custom",
            memory_guard_custom_ceiling_gb=0.0,
        )
        with (
            patch("omlx.settings.get_system_memory", return_value=64 * 1024**3),
            patch(
                "omlx.process_memory_enforcer.get_effective_metal_cap_bytes",
                return_value=48 * 1024**3,
            ),
        ):
            assert enforcer._get_hard_limit_bytes() == 48 * 1024**3


class TestHardLimitCalculation:
    """`_get_hard_limit_bytes` returns min(static, dynamic), or 0 when guard off."""

    def test_picks_static_when_smaller(self, mock_engine_pool):
        enforcer = ProcessMemoryEnforcer(
            engine_pool=mock_engine_pool, memory_guard_tier="balanced"
        )
        with (
            patch("omlx.settings.get_system_memory") as mock_mem,
            patch(
                "omlx.process_memory_enforcer.get_phys_footprint",
                return_value=2 * 1024**3,
            ),
            patch(
                "omlx.process_memory_enforcer.get_macos_vm_stats",
                return_value={
                    "free": 40 * 1024**3,
                    "inactive": 10 * 1024**3,
                    "active": 5 * 1024**3,
                    "wired": 1 * 1024**3,
                },
            ),
            patch(
                "omlx.process_memory_enforcer.get_effective_metal_cap_bytes",
                return_value=100 * 1024**3,
            ),
        ):
            mock_mem.return_value = 48 * 1024**3
            reserve = tier_reserve_bytes("balanced", 48 * 1024**3)
            # dynamic = 2 + 40 + 10 - reserve is above static = 48 - reserve.
            assert enforcer._get_hard_limit_bytes() == 48 * 1024**3 - reserve

    def test_picks_dynamic_when_smaller(self, mock_engine_pool):
        enforcer = ProcessMemoryEnforcer(
            engine_pool=mock_engine_pool, memory_guard_tier="balanced"
        )
        with (
            patch("omlx.settings.get_system_memory") as mock_mem,
            patch(
                "omlx.process_memory_enforcer.get_phys_footprint",
                return_value=1 * 1024**3,
            ),
            patch(
                "omlx.process_memory_enforcer.get_macos_vm_stats",
                return_value={
                    "free": 5 * 1024**3,
                    "inactive": 2 * 1024**3,
                    "active": 4 * 1024**3,
                    "wired": 1 * 1024**3,
                },
            ),
            patch(
                "omlx.process_memory_enforcer.get_effective_metal_cap_bytes",
                return_value=100 * 1024**3,
            ),
        ):
            mock_mem.return_value = 48 * 1024**3
            reserve = tier_reserve_bytes("balanced", 48 * 1024**3)
            # dynamic balanced = 1 + 5 + 2 + (4 - 1) * 0.25 - reserve → dynamic
            # wins; oMLX's 1 GB CPU part is not another app's active memory.
            assert enforcer._get_hard_limit_bytes() == (
                8 * 1024**3 + int(3 * 1024**3 * 0.25) - reserve
            )

    def test_dynamic_ceiling_counts_out_of_process_models_as_own(
        self, mock_engine_pool
    ):
        """Splash's wired memory is not free, but unloading it frees it."""
        mock_engine_pool.external_process_memory_bytes = MagicMock(
            return_value=2 * 1024**3
        )
        enforcer = ProcessMemoryEnforcer(
            engine_pool=mock_engine_pool, memory_guard_tier="balanced"
        )
        with (
            patch("omlx.settings.get_system_memory", return_value=48 * 1024**3),
            patch(
                "omlx.process_memory_enforcer.get_phys_footprint",
                return_value=1 * 1024**3,
            ),
            patch(
                "omlx.process_memory_enforcer.get_macos_vm_stats",
                return_value={
                    "free": 5 * 1024**3,
                    "inactive": 2 * 1024**3,
                    "active": 4 * 1024**3,
                    "wired": 3 * 1024**3,
                },
            ),
        ):
            terms = enforcer._dynamic_ceiling_terms()
        reserve = tier_reserve_bytes("balanced", 48 * 1024**3)
        assert terms["omlx"] == 3 * 1024**3
        assert terms["dynamic"] == (
            3 * 1024**3 + 7 * 1024**3 + int(3 * 1024**3 * 0.25) - reserve
        )


class TestAbortLimitCalculation:
    """`_get_abort_limit_bytes` = min(static, metal_cap); ignores the jittery
    dynamic ceiling so a transient dip can't kill an in-flight prefill."""

    def test_ignores_dynamic_ceiling(self, mock_engine_pool):
        """Even when the dynamic ceiling is tiny, the abort limit stays at the
        stable min(static, metal_cap)."""
        enforcer = ProcessMemoryEnforcer(
            engine_pool=mock_engine_pool, memory_guard_tier="balanced"
        )
        with (
            patch("omlx.settings.get_system_memory") as mock_mem,
            patch(
                "omlx.process_memory_enforcer.get_phys_footprint",
                return_value=1 * 1024**3,
            ),
            patch(
                "omlx.process_memory_enforcer.get_macos_vm_stats",
                return_value={  # dynamic would compute to ~10 GB (depressed)
                    "free": 5 * 1024**3,
                    "inactive": 2 * 1024**3,
                    "active": 4 * 1024**3,
                    "wired": 1 * 1024**3,
                },
            ),
            patch(
                "omlx.process_memory_enforcer.get_effective_metal_cap_bytes",
                return_value=100 * 1024**3,
            ),
        ):
            mock_mem.return_value = 48 * 1024**3
            reserve = tier_reserve_bytes("balanced", 48 * 1024**3)
            # dynamic (~5 GB) is far below, but the abort limit ignores it.
            assert enforcer._get_abort_limit_bytes() == 48 * 1024**3 - reserve
            # Sanity: the (jittery) hard limit DID drop to dynamic.
            assert enforcer._get_hard_limit_bytes() == (
                8 * 1024**3 + int(3 * 1024**3 * 0.25) - reserve
            )

    def test_picks_metal_cap_when_smaller_than_static(self, mock_engine_pool):
        enforcer = ProcessMemoryEnforcer(
            engine_pool=mock_engine_pool, memory_guard_tier="balanced"
        )
        with (
            patch("omlx.settings.get_system_memory", return_value=64 * 1024**3),
            patch(
                "omlx.process_memory_enforcer.get_effective_metal_cap_bytes",
                return_value=43 * 1024**3,
            ),
        ):
            # static = 64 - 5.12 = 58.88 GB; metal = 43 GB → min = 43 GB
            assert enforcer._get_abort_limit_bytes() == 43 * 1024**3

    def test_falls_back_to_static_when_metal_cap_unknown(self, mock_engine_pool):
        enforcer = ProcessMemoryEnforcer(
            engine_pool=mock_engine_pool, memory_guard_tier="aggressive"
        )
        with (
            patch("omlx.settings.get_system_memory", return_value=48 * 1024**3),
            patch(
                "omlx.process_memory_enforcer.get_effective_metal_cap_bytes",
                return_value=0,  # unknown
            ),
        ):
            # aggressive reserve = 1.5 GB floor → static = 46.5 GB
            assert enforcer._get_abort_limit_bytes() == int(46.5 * 1024**3)

    def test_abort_limit_zero_when_guard_disabled(self, mock_engine_pool):
        enforcer = ProcessMemoryEnforcer(
            engine_pool=mock_engine_pool, prefill_memory_guard=False
        )
        assert enforcer._get_abort_limit_bytes() == 0

    def test_hard_limit_zero_when_guard_disabled(self, mock_engine_pool):
        enforcer = ProcessMemoryEnforcer(
            engine_pool=mock_engine_pool,
            memory_guard_tier="balanced",
            prefill_memory_guard=False,
        )
        assert enforcer._get_hard_limit_bytes() == 0
        assert enforcer.get_final_ceiling() == 0

    def test_unknown_tier_falls_back_to_balanced(self, mock_engine_pool):
        enforcer = ProcessMemoryEnforcer(
            engine_pool=mock_engine_pool, memory_guard_tier="extreme"
        )
        assert enforcer.memory_guard_tier == "balanced"


class TestAdmissionCeiling:
    """#2290: the pre-load admission ceiling survives disabling the guard."""

    def test_guard_on_matches_final_ceiling(self, mock_engine_pool):
        enforcer = _make_enforcer(mock_engine_pool, ceiling=10 * 1024**3)
        assert enforcer.get_admission_ceiling() == enforcer.get_final_ceiling()
        assert enforcer.get_admission_ceiling() == 10 * 1024**3

    def test_guard_off_falls_back_to_static_ceiling(self, mock_engine_pool):
        enforcer = ProcessMemoryEnforcer(
            engine_pool=mock_engine_pool,
            memory_guard_tier="balanced",
            prefill_memory_guard=False,
        )
        with patch("omlx.settings.get_system_memory") as mock_mem:
            mock_mem.return_value = 128 * 1024**3
            assert enforcer.get_final_ceiling() == 0
            assert enforcer.get_admission_ceiling() == 120 * 1024**3

    def test_guard_off_ignores_metal_cap(self, mock_engine_pool):
        """Guard off leaves allocations pageable; the Metal cap must not
        shrink the best-effort admission ceiling."""
        enforcer = ProcessMemoryEnforcer(
            engine_pool=mock_engine_pool,
            memory_guard_tier="balanced",
            prefill_memory_guard=False,
        )
        enforcer._get_effective_metal_cap_bytes = lambda: 96 * 1024**3
        with patch("omlx.settings.get_system_memory") as mock_mem:
            mock_mem.return_value = 128 * 1024**3
            assert enforcer.get_admission_ceiling() == 120 * 1024**3


class TestAdmissionSoftTarget:
    """#2319: pre-load eviction targets the soft watermark, not the ceiling."""

    def test_guard_on_scales_admission_ceiling_by_soft_threshold(
        self, mock_engine_pool
    ):
        enforcer = _make_enforcer(
            mock_engine_pool, ceiling=10 * 1024**3, soft_threshold=0.9
        )
        assert enforcer.get_admission_soft_target() == int(10 * 1024**3 * 0.9)

    def test_guard_off_scales_static_fallback(self, mock_engine_pool):
        enforcer = ProcessMemoryEnforcer(
            engine_pool=mock_engine_pool,
            memory_guard_tier="balanced",
            prefill_memory_guard=False,
        )
        with patch("omlx.settings.get_system_memory") as mock_mem:
            mock_mem.return_value = 128 * 1024**3
            expected = int(120 * 1024**3 * enforcer._soft_threshold)
            assert enforcer.get_admission_soft_target() == expected

    def test_no_admission_ceiling_returns_zero(self, mock_engine_pool):
        enforcer = _make_enforcer(mock_engine_pool, ceiling=10 * 1024**3)
        enforcer.get_admission_ceiling = lambda: 0
        assert enforcer.get_admission_soft_target() == 0


class TestMetalWiredLimit:
    """enforcer.start() applies MLX wired limits only for explicit sysctl caps."""

    def test_start_calls_set_wired_limit_with_static_ceiling(self, mock_engine_pool):
        enforcer = ProcessMemoryEnforcer(
            engine_pool=mock_engine_pool, memory_guard_tier="balanced"
        )
        with (
            patch("omlx.settings.get_system_memory", return_value=48 * 1024**3),
            patch(
                "omlx.process_memory_enforcer.get_effective_metal_cap_bytes",
                return_value=64 * 1024**3,  # cap above static ceiling
            ),
            patch(
                "omlx.process_memory_enforcer.get_iogpu_wired_limit_bytes",
                return_value=64 * 1024**3,
            ),
            patch("omlx.process_memory_enforcer.mx") as mock_mx,
            patch.object(asyncio, "create_task", side_effect=_close_coro),
        ):
            mock_mx.set_wired_limit.return_value = 36 * 1024**3
            enforcer.start()
        # balanced @ 48 GB => static_ceiling = 48 - 3.84 GB
        static = 48 * 1024**3 - tier_reserve_bytes("balanced", 48 * 1024**3)
        mock_mx.set_wired_limit.assert_called_once_with(static)
        # Stored value is the desired ceiling (not the post-clamp value)
        # so the admin UI can detect a kernel cap that's below the
        # request and surface the sysctl-raise hint.
        assert enforcer._metal_wired_limit_request == static // 1024**2 * 1024**2

    def test_start_clamps_to_effective_cap_when_lower(self, mock_engine_pool):
        enforcer = ProcessMemoryEnforcer(
            engine_pool=mock_engine_pool, memory_guard_tier="aggressive"
        )
        with (
            patch("omlx.settings.get_system_memory", return_value=64 * 1024**3),
            patch(
                "omlx.process_memory_enforcer.get_effective_metal_cap_bytes",
                return_value=42 * 1024**3,  # cap < static ceiling
            ),
            patch(
                "omlx.process_memory_enforcer.get_iogpu_wired_limit_bytes",
                return_value=42 * 1024**3,
            ),
            patch("omlx.process_memory_enforcer.mx") as mock_mx,
            patch.object(asyncio, "create_task", side_effect=_close_coro),
        ):
            mock_mx.set_wired_limit.return_value = 48 * 1024**3
            enforcer.start()
        # aggressive @ 64 GB static = 62.5 GB, clamped to cap 42 GB
        mock_mx.set_wired_limit.assert_called_once_with(42 * 1024**3)
        # The recommendation (static, clamped to RAM - 5%) is stored, not the
        # post-clamp 42 GB.
        total = 64 * 1024**3
        assert enforcer._metal_wired_limit_request == (
            (total - total // 20) // 1024**2 * 1024**2
        )

    def test_start_skips_set_wired_limit_when_sysctl_unset(
        self, mock_engine_pool, caplog
    ):
        """sysctl=0 path: plan against Apple cap, but don't touch MLX state."""
        enforcer = ProcessMemoryEnforcer(
            engine_pool=mock_engine_pool, memory_guard_tier="balanced"
        )
        with caplog.at_level("WARNING", logger="omlx.process_memory_enforcer"):
            with (
                patch("omlx.settings.get_system_memory", return_value=512 * 1024**3),
                patch(
                    "omlx.process_memory_enforcer.get_effective_metal_cap_bytes",
                    return_value=128 * 1024**3,  # Apple default below static ceiling
                ),
                patch(
                    "omlx.process_memory_enforcer.get_iogpu_wired_limit_bytes",
                    return_value=0,  # sysctl unset; cap comes from working set
                ),
                patch("omlx.process_memory_enforcer.mx") as mock_mx,
                patch.object(asyncio, "create_task", side_effect=_close_coro),
            ):
                enforcer.start()
        # balanced @ 512 GB static = 506 GB, clamped to the 5%-of-RAM
        # recommendation reserve for the admin banner (#2184). The scheduler
        # still clamps to the 128 GB effective cap, but MLX's wired limit is
        # left untouched.
        mock_mx.set_wired_limit.assert_not_called()
        total = 512 * 1024**3
        expected = (total - total // 20) // (1024**2) * 1024**2
        assert enforcer._metal_wired_limit_request == expected
        assert "leaving Apple's default Metal cap active" in caplog.text

    def test_start_handles_set_wired_limit_error(self, mock_engine_pool):
        """Older macOS (<15) raises on the call; enforcer keeps going."""
        enforcer = ProcessMemoryEnforcer(
            engine_pool=mock_engine_pool, memory_guard_tier="balanced"
        )
        with (
            patch("omlx.settings.get_system_memory", return_value=48 * 1024**3),
            patch(
                "omlx.process_memory_enforcer.get_effective_metal_cap_bytes",
                return_value=64 * 1024**3,
            ),
            patch(
                "omlx.process_memory_enforcer.get_iogpu_wired_limit_bytes",
                return_value=64 * 1024**3,
            ),
            patch("omlx.process_memory_enforcer.mx") as mock_mx,
            patch.object(asyncio, "create_task", side_effect=_close_coro),
        ):
            mock_mx.set_wired_limit.side_effect = RuntimeError("unsupported")
            enforcer.start()  # must not raise
        # We store the desired static_ceiling even when the call fails,
        # so the admin UI can still surface a warning.
        static = 48 * 1024**3 - tier_reserve_bytes("balanced", 48 * 1024**3)
        assert enforcer._metal_wired_limit_request == static // 1024**2 * 1024**2

    def _start_custom(self, mock_engine_pool, caplog, cap_gb):
        enforcer = ProcessMemoryEnforcer(
            engine_pool=mock_engine_pool,
            memory_guard_tier="custom",
            memory_guard_custom_ceiling_gb=40.0,
        )
        with (
            caplog.at_level("WARNING", logger="omlx.process_memory_enforcer"),
            patch("omlx.settings.get_system_memory", return_value=48 * 1024**3),
            patch(
                "omlx.process_memory_enforcer.get_effective_metal_cap_bytes",
                return_value=cap_gb * 1024**3,
            ),
            patch(
                "omlx.process_memory_enforcer.get_iogpu_wired_limit_bytes",
                return_value=cap_gb * 1024**3,
            ),
            patch("omlx.process_memory_enforcer.mx") as mock_mx,
            patch.object(asyncio, "create_task", side_effect=_close_coro),
        ):
            mock_mx.set_wired_limit.return_value = 0
            enforcer.start()
            enforcer.memory_guard_custom_ceiling_bytes = 30 * 1024**3
            request_after_change = enforcer._metal_wired_limit_request
        return mock_mx, request_after_change

    def test_custom_tier_cap_above_custom_ceiling_not_nagged(
        self, mock_engine_pool, caplog
    ):
        mock_mx, request = self._start_custom(mock_engine_pool, caplog, cap_gb=44)
        mock_mx.set_wired_limit.assert_called_once_with(44 * 1024**3)
        assert "Raise it with" not in caplog.text
        assert request == 30 * 1024**3

    def test_custom_tier_cap_below_custom_ceiling_suggests_custom_ceiling(
        self, mock_engine_pool, caplog
    ):
        self._start_custom(mock_engine_pool, caplog, cap_gb=32)
        assert "iogpu.wired_limit_mb=40960" in caplog.text

    def test_start_skips_when_guard_disabled(self, mock_engine_pool):
        """Guard off means we should not touch Metal limits either."""
        enforcer = ProcessMemoryEnforcer(
            engine_pool=mock_engine_pool,
            memory_guard_tier="balanced",
            prefill_memory_guard=False,
        )
        with (
            patch("omlx.process_memory_enforcer.mx") as mock_mx,
            patch.object(asyncio, "create_task", side_effect=_close_coro),
        ):
            enforcer.start()
        mock_mx.set_wired_limit.assert_not_called()


class TestSingleModelMemoryPressure:
    """Tests for hard-pressure single-model memory handling.

    Hard pressure must reduce resident model memory quickly. Idle models are
    evicted immediately, including the final non-pinned model. Busy models are
    aborted first and kept loaded unless pressure reaches the emergency tier.
    """

    @pytest.mark.asyncio
    async def test_single_idle_model_unloads_at_hard_pressure(self, enforcer):
        """A final idle non-pinned model is unloaded at hard pressure."""
        engine = MagicMock()
        engine.has_active_requests.return_value = False
        engine.abort_all_requests = AsyncMock(return_value=0)
        entry = _make_entry("big-model", engine=engine)
        enforcer._engine_pool._entries = {"big-model": entry}
        enforcer._engine_pool._find_lru_victim.return_value = "big-model"

        async def fake_unload(model_id):
            enforcer._engine_pool._entries[model_id].engine = None

        enforcer._engine_pool._unload_engine.side_effect = fake_unload

        with patch("omlx.process_memory_enforcer.mx") as mock_mx:
            mock_mx.get_active_memory.side_effect = _cycling(
                [
                    15 * 1024**3,  # Initial check
                    *[15 * 1024**3] * _CONFIRM_READS,
                    15 * 1024**3,  # While loop check
                    8 * 1024**3,  # After unload
                ]
            )
            await enforcer._check_and_enforce()

        engine.abort_all_requests.assert_awaited_once()
        enforcer._engine_pool._unload_engine.assert_awaited_once_with("big-model")
        assert entry.engine is None

    @pytest.mark.asyncio
    async def test_single_busy_model_aborts_and_keeps_model_at_hard_pressure(
        self, enforcer
    ):
        """Hard pressure aborts the request first; the final busy model stays loaded."""
        engine = MagicMock()
        engine.has_active_requests.return_value = False
        engine.abort_all_requests = AsyncMock(return_value=3)
        entry = _make_entry("big-model", engine=engine)
        entry.in_use = 1
        enforcer._engine_pool._entries = {"big-model": entry}
        enforcer._engine_pool._find_lru_victim.return_value = None

        with patch("omlx.process_memory_enforcer.mx") as mock_mx:
            mock_mx.get_active_memory.side_effect = _cycling(
                [
                    11 * 1024**3,
                    11 * 1024**3,
                ]
            )
            await enforcer._check_and_enforce()

        engine.abort_all_requests.assert_awaited_once()
        enforcer._engine_pool._unload_engine.assert_not_awaited()
        assert entry.engine is not None
        assert entry.pending_unload_reason is None
        assert entry.abort_requested is False

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "usage_gb,requeued,requeue_calls,aborts",
        [(11, 2, 1, 0), (11, 0, 1, 1), (13, 2, 0, 1)],
    )
    async def test_single_busy_model_requeues_before_aborting(
        self, enforcer, usage_gb, requeued, requeue_calls, aborts
    ):
        """Hard pressure keeps the requests when the scheduler can requeue them;
        a declined requeue or the emergency tier aborts as before."""

        calls = []

        class RequeueScheduler(MagicMock):
            def request_memory_requeue(self):
                calls.append(1)
                return requeued

        engine = MagicMock()
        engine.scheduler = RequeueScheduler()
        engine.has_active_requests.return_value = False
        engine.abort_all_requests = AsyncMock(return_value=3)
        entry = _make_entry("big-model", engine=engine)
        entry.in_use = 1
        enforcer._engine_pool._entries = {"big-model": entry}
        enforcer._engine_pool._find_lru_victim.return_value = None

        with patch("omlx.process_memory_enforcer.mx") as mock_mx:
            mock_mx.get_active_memory.side_effect = _cycling(
                [usage_gb * 1024**3, usage_gb * 1024**3]
            )
            await enforcer._check_and_enforce()

        assert len(calls) == requeue_calls
        assert engine.abort_all_requests.await_count == aborts
        enforcer._engine_pool._unload_engine.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "admitting,error_code", [(False, None), (True, "prefill_memory_aborted")]
    )
    async def test_hard_pressure_keeps_requests_that_are_all_still_queued(
        self, enforcer, mock_model, mock_tokenizer, admitting, error_code
    ):
        with patch("omlx.engine_core.get_registry") as registry:
            registry.return_value.acquire.return_value = True
            core = EngineCore(model=mock_model, tokenizer=mock_tokenizer)
            try:
                ids = [await core.add_request(prompt=p) for p in ("a", "b", "c")]
                if admitting:
                    core.scheduler.waiting.popleft()
                engine = MagicMock()
                engine.scheduler = core.scheduler
                engine.abort_all_requests = core.abort_all_requests
                engine.has_active_requests.return_value = False
                entry = _make_entry("big-model", engine=engine)
                entry.in_use = 1
                enforcer._engine_pool._entries = {"big-model": entry}
                enforcer._engine_pool._find_lru_victim.return_value = None

                with patch("omlx.process_memory_enforcer.mx") as mock_mx:
                    mock_mx.get_active_memory.side_effect = _cycling([11 * 1024**3])
                    await enforcer._check_and_enforce()

                outputs = [core._output_collectors[rid].get_nowait() for rid in ids]
                assert [out and out.error_code for out in outputs] == [error_code] * 3
            finally:
                core.close()

    @pytest.mark.asyncio
    async def test_single_busy_model_pending_unload_at_emergency_pressure(
        self, enforcer
    ):
        """Emergency pressure can still unload the final busy model after drain."""
        engine = MagicMock()
        engine.has_active_requests.return_value = False
        engine.abort_all_requests = AsyncMock(return_value=3)
        entry = _make_entry("big-model", engine=engine)
        entry.in_use = 1
        enforcer._engine_pool._entries = {"big-model": entry}
        enforcer._engine_pool._find_lru_victim.return_value = None

        with patch("omlx.process_memory_enforcer.mx") as mock_mx:
            mock_mx.get_active_memory.side_effect = _cycling(
                [
                    13 * 1024**3,
                    13 * 1024**3,
                ]
            )
            await enforcer._check_and_enforce()

        engine.abort_all_requests.assert_awaited_once()
        enforcer._engine_pool._unload_engine.assert_not_awaited()
        assert entry.engine is not None
        assert entry.pending_unload_reason == "hard memory pressure"
        assert entry.abort_requested is True

        entry.in_use = 0
        await enforcer._engine_pool._unload_pending_if_idle_locked("big-model")
        enforcer._engine_pool._unload_engine.assert_awaited_once_with("big-model")

    @pytest.mark.asyncio
    async def test_single_busy_model_schedules_retry_when_still_busy_after_abort(
        self, enforcer
    ):
        """The pending-unload latch must not depend on a later manual drain check.

        _check_and_enforce()'s while loop is not revisited once pressure recovers
        to "ok" (an earlier branch returns before reaching it), so if the busy
        victim has not drained by the time this tick's single inline
        _unload_pending_if_idle_locked call runs, nothing else will ever retry it.
        """
        engine = MagicMock()
        engine.has_active_requests.return_value = False
        engine.abort_all_requests = AsyncMock(return_value=3)
        entry = _make_entry("big-model", engine=engine)
        entry.in_use = 1
        enforcer._engine_pool._entries = {"big-model": entry}
        enforcer._engine_pool._find_lru_victim.return_value = None

        with patch("omlx.process_memory_enforcer.mx") as mock_mx:
            mock_mx.get_active_memory.side_effect = _cycling(
                [13 * 1024**3, 13 * 1024**3]
            )
            await enforcer._check_and_enforce()

        assert entry.pending_unload_reason == "hard memory pressure"
        enforcer._engine_pool._schedule_pending_unload_locked.assert_called_once_with(
            "big-model"
        )

    @pytest.mark.asyncio
    async def test_two_models_one_inferring_evicts_idle(self, enforcer):
        """Scenario 1: Two models, only one inferring. Evict idle LRU."""
        engine_active = MagicMock()
        engine_active.abort_all_requests = AsyncMock(return_value=0)
        engine_idle = MagicMock()
        engine_idle.abort_all_requests = AsyncMock(return_value=0)

        entry_active = _make_entry("active-model", engine=engine_active)
        entry_idle = _make_entry("idle-model", engine=engine_idle)
        enforcer._engine_pool._entries = {
            "active-model": entry_active,
            "idle-model": entry_idle,
        }
        enforcer._engine_pool._find_lru_victim.return_value = "idle-model"

        async def fake_unload(model_id):
            enforcer._engine_pool._entries[model_id].engine = None

        enforcer._engine_pool._unload_engine.side_effect = fake_unload

        with patch("omlx.process_memory_enforcer.mx") as mock_mx:
            mock_mx.get_active_memory.side_effect = _cycling(
                [
                    15 * 1024**3,  # Initial check
                    *[15 * 1024**3] * _CONFIRM_READS,
                    15 * 1024**3,  # While loop check
                    8 * 1024**3,  # After eviction (under limit)
                ]
            )
            await enforcer._check_and_enforce()

        enforcer._engine_pool._unload_engine.assert_awaited_once_with("idle-model")
        # Idle model's requests aborted before eviction (0 requests)
        engine_idle.abort_all_requests.assert_awaited_once()
        # Active model's requests NOT aborted
        engine_active.abort_all_requests.assert_not_awaited()
        assert entry_active.engine is not None

    @pytest.mark.asyncio
    async def test_two_busy_models_abort_lru_without_pending_at_hard_pressure(
        self, enforcer
    ):
        """Hard pressure aborts the LRU busy model without scheduling unload."""
        engine_a = MagicMock()
        engine_a.has_active_requests.return_value = False
        engine_a.abort_all_requests = AsyncMock(return_value=2)
        engine_b = MagicMock()
        engine_b.has_active_requests.return_value = False
        engine_b.abort_all_requests = AsyncMock(return_value=1)

        entry_a = _make_entry("model-a", engine=engine_a)
        entry_b = _make_entry("model-b", engine=engine_b)
        entry_a.in_use = 1
        entry_b.in_use = 1
        entry_a.last_access = 20
        entry_b.last_access = 10
        enforcer._engine_pool._entries = {
            "model-a": entry_a,
            "model-b": entry_b,
        }
        enforcer._engine_pool._find_lru_victim.return_value = None

        with patch("omlx.process_memory_enforcer.mx") as mock_mx:
            # Memory stays over limit throughout
            mock_mx.get_active_memory.return_value = 11 * 1024**3
            await enforcer._check_and_enforce()

        engine_b.abort_all_requests.assert_awaited_once()
        engine_a.abort_all_requests.assert_not_awaited()
        enforcer._engine_pool._unload_engine.assert_not_awaited()
        assert entry_b.pending_unload_reason is None
        assert entry_b.abort_requested is False
        assert entry_a.pending_unload_reason is None


class TestMemoryLimitPropagation:
    """Tests for soft/hard memory limit propagation to schedulers."""

    def test_propagate_memory_limit(self, enforcer):
        """Propagates soft and hard limits to scheduler and batch_generator."""
        bg = MagicMock(spec=[])
        bg._memory_limit_bytes = 0
        bg._memory_hard_limit_bytes = 0
        scheduler = MagicMock(spec=[])
        scheduler.batch_generator = bg
        engine = MagicMock(spec=[])
        engine.scheduler = scheduler
        entry = _make_entry("model-a", engine=engine)
        enforcer._engine_pool._entries = {"model-a": entry}

        enforcer._propagate_memory_limit()

        # Fixture stubs the ceiling at 10 GB with soft_threshold = 1.0,
        # so the scheduler soft limit equals the ceiling.
        assert scheduler._memory_limit_bytes == 10 * 1024**3
        assert bg._memory_limit_bytes == 10 * 1024**3
        assert scheduler._memory_hard_limit_bytes == 10 * 1024**3
        assert bg._memory_hard_limit_bytes == 10 * 1024**3

    def test_propagate_reserves_hot_cache_used_plus_slack(self, mock_engine_pool):
        """Scheduler limits reserve actual hot-cache bytes plus slack."""
        budget = SimpleNamespace(
            total_bytes=int(5.5 * 1024**3),
            max_bytes=6 * 1024**3,
        )
        mock_engine_pool._scheduler_config = SimpleNamespace(hot_cache_budget=budget)
        enforcer = _make_enforcer(
            mock_engine_pool,
            ceiling=30 * 1024**3,
            soft_threshold=0.92,
        )
        enforcer._get_abort_limit_bytes = lambda: 30 * 1024**3

        bg = MagicMock(spec=[])
        bg._memory_limit_bytes = 0
        bg._memory_hard_limit_bytes = 0
        scheduler = MagicMock(spec=[])
        scheduler.batch_generator = bg
        engine = MagicMock(spec=[])
        engine.scheduler = scheduler
        mock_engine_pool._entries = {"model-a": _make_entry("model-a", engine=engine)}

        enforcer._propagate_memory_limit()

        expected_hard = 24 * 1024**3
        expected_soft = int(expected_hard * 0.92)
        assert scheduler._memory_hard_limit_bytes == expected_hard
        assert scheduler._memory_limit_bytes == expected_soft
        assert scheduler._memory_abort_limit_bytes == expected_hard
        assert bg._memory_hard_limit_bytes == expected_hard
        assert bg._memory_limit_bytes == expected_soft

    def test_propagate_charges_nothing_when_hot_cache_empty(self, mock_engine_pool):
        budget = SimpleNamespace(total_bytes=0, max_bytes=6 * 1024**3)
        mock_engine_pool._scheduler_config = SimpleNamespace(hot_cache_budget=budget)
        enforcer = _make_enforcer(mock_engine_pool, ceiling=30 * 1024**3)
        enforcer._get_abort_limit_bytes = lambda: 30 * 1024**3

        scheduler = MagicMock(spec=[])
        scheduler.batch_generator = None
        engine = MagicMock(spec=[])
        engine.scheduler = scheduler
        mock_engine_pool._entries = {"model-a": _make_entry("model-a", engine=engine)}

        enforcer._propagate_memory_limit()

        assert scheduler._memory_hot_cache_reserved_bytes == 0
        assert scheduler._memory_hard_limit_bytes == 30 * 1024**3

    def test_propagate_scheduler_limit_clamps_to_one_byte(self, mock_engine_pool):
        budget = SimpleNamespace(total_bytes=80 * 1024**3, max_bytes=80 * 1024**3)
        mock_engine_pool._scheduler_config = SimpleNamespace(hot_cache_budget=budget)
        enforcer = _make_enforcer(mock_engine_pool, ceiling=30 * 1024**3)
        enforcer._get_abort_limit_bytes = lambda: 30 * 1024**3

        scheduler = MagicMock(spec=[])
        scheduler.batch_generator = None
        engine = MagicMock(spec=[])
        engine.scheduler = scheduler
        mock_engine_pool._entries = {"model-a": _make_entry("model-a", engine=engine)}

        enforcer._propagate_memory_limit()

        assert scheduler._memory_hard_limit_bytes == 1
        assert scheduler._memory_abort_limit_bytes == 1

    @pytest.mark.asyncio
    async def test_release_hot_cache_for_prefill_raises_scheduler_limit(
        self, mock_engine_pool
    ):
        """Unprotected blocks go in LRU order once they can cover the drop,
        after their SSD writes, and the higher limit reaches the scheduler
        before the prefill retries (#4213)."""
        gb = 1024**3
        budget = SharedHotCacheBudget(6 * gb)
        removed = []

        class _Owner:
            def _hot_cache_remove(self, block_hash, update_budget=True):
                removed.append(block_hash)
                return {}

            def _handle_hot_cache_eviction(self, block_hash, entry):
                pass

        owner = _Owner()
        for block_hash in (b"old", b"held", b"mid", b"new"):
            budget.put(owner, block_hash, gb)
        mock_engine_pool._scheduler_config = SimpleNamespace(hot_cache_budget=budget)
        enforcer = _make_enforcer(mock_engine_pool, ceiling=30 * gb)
        enforcer._get_abort_limit_bytes = lambda: 30 * gb

        scheduler = MagicMock(spec=[])
        scheduler.batch_generator = None
        scheduler.get_active_hot_cache_block_hashes = lambda: {b"held"}
        scheduler.paged_ssd_cache_manager = SimpleNamespace(
            wait_for_pending_writes=MagicMock(return_value=True)
        )
        engine = MagicMock(spec=[])
        engine.scheduler = scheduler
        mock_engine_pool._entries = {"model-a": _make_entry("model-a", engine=engine)}
        enforcer._propagate_memory_limit()
        assert scheduler._memory_hard_limit_bytes == int(25.5 * gb)

        with patch.object(pme, "release_free_malloc_memory") as relief:
            # 3GB of unprotected blocks cannot cover a 3.5GB drop.
            assert await enforcer.release_hot_cache_for_prefill(int(3.5 * gb)) == 0
            assert removed == []
            released = await enforcer.release_hot_cache_for_prefill(int(1.5 * gb))

        assert removed == [b"old", b"mid"]
        assert released == 2 * gb
        assert scheduler._memory_hard_limit_bytes == int(27.5 * gb)
        scheduler.paged_ssd_cache_manager.wait_for_pending_writes.assert_called_once()
        # Freed blocks must leave phys_footprint, not wait in malloc's cache.
        relief.assert_called_once()

    def test_propagate_with_guard_disabled(self, enforcer):
        """When the guard is disabled the field reflects it; hard limit is
        still propagated for observability — the reader's early-return on
        ``prefill_memory_guard=False`` makes the value moot for the
        rejection path."""
        scheduler = MagicMock(spec=[])
        engine = MagicMock(spec=[])
        engine.scheduler = scheduler
        entry = _make_entry("model-a", engine=engine)
        enforcer._engine_pool._entries = {"model-a": entry}
        enforcer._prefill_memory_guard = False

        enforcer._propagate_memory_limit()

        assert scheduler._prefill_memory_guard is False
        # Hard limit is still propagated for observability — the reader's
        # early-return on ``prefill_memory_guard=False`` makes the value
        # moot for the rejection path. (The fixture's monkey-patched
        # ceiling stays at 10 GB; the production ``_get_hard_limit_bytes``
        # would return 0 when the guard is disabled, but the fixture
        # bypasses that branch — see ``_make_enforcer``.)
        assert scheduler._memory_hard_limit_bytes == 10 * 1024**3

    def test_propagates_on_tier_change(self, enforcer):
        """Changing the tier at runtime triggers re-propagation."""
        bg = MagicMock(spec=[])
        bg._memory_limit_bytes = 0
        bg._memory_hard_limit_bytes = 0
        scheduler = MagicMock(spec=[])
        scheduler.batch_generator = bg
        engine = MagicMock(spec=[])
        engine.scheduler = scheduler
        entry = _make_entry("model-a", engine=engine)
        enforcer._engine_pool._entries = {"model-a": entry}

        enforcer._running = True
        # Simulate the ceiling shrinking after the tier flip. The new
        # propagation path reads from ``_get_ceiling_breakdown``, not
        # ``_get_hard_limit_bytes`` — patch both for completeness.
        new_ceiling = 20 * 1024**3
        enforcer._get_hard_limit_bytes = lambda: new_ceiling
        enforcer._get_ceiling_breakdown = lambda: {
            "static": new_ceiling,
            "dynamic": new_ceiling,
            "metal_cap": new_ceiling,
            "hard_limit": new_ceiling,
        }
        enforcer.memory_guard_tier = "safe"

        assert scheduler._memory_limit_bytes == new_ceiling
        assert bg._memory_limit_bytes == new_ceiling

    def test_skips_engine_without_scheduler(self, enforcer):
        """Gracefully skips engines without scheduler attribute."""
        engine = MagicMock(spec=[])
        # No scheduler attribute (spec=[] prevents auto-creation)
        entry = _make_entry("model-a", engine=engine)
        enforcer._engine_pool._entries = {"model-a": entry}

        # Should not raise
        enforcer._propagate_memory_limit()

    def test_propagates_to_multiple_engines(self, enforcer):
        """Propagates to all engines."""
        schedulers = []
        entries = {}
        for i in range(3):
            bg = MagicMock(spec=[])
            bg._memory_limit_bytes = 0
            scheduler = MagicMock(spec=[])
            scheduler.batch_generator = bg
            schedulers.append(scheduler)
            engine = MagicMock(spec=[])
            engine.scheduler = scheduler
            entry = _make_entry(f"model-{i}", engine=engine)
            entries[f"model-{i}"] = entry
        enforcer._engine_pool._entries = entries

        enforcer._propagate_memory_limit()

        for scheduler in schedulers:
            assert scheduler._memory_limit_bytes == 10 * 1024**3

    async def test_check_and_enforce_propagates_every_poll(self, enforcer):
        """Regression: a fresh engine loaded AFTER enforcer.start() must pick
        up its limits within one poll interval — even when pressure stays
        "ok" the whole time.

        Before this guarantee the propagation only fired on pressure-level
        changes. On a host where the first prefill stayed below soft until
        a few seconds in, the scheduler kept _prefill_memory_guard=False /
        _memory_hard_limit_bytes=0 (their __init__ defaults), the guard
        short-circuited, the request entered prefill, and the underlying
        Apple IOGPUFamily bug (FB22091885) panicked the kernel mid-chunk.
        """
        # Engine pool starts empty (mirrors real startup: lazy load on first
        # request, well after enforcer.start()).
        enforcer._engine_pool._entries = {}
        # Engine loads at t1 — the enforcer hasn't seen it yet.
        bg = MagicMock(spec=[])
        bg._memory_limit_bytes = 0
        bg._memory_hard_limit_bytes = 0
        scheduler = MagicMock(spec=[])
        scheduler.batch_generator = bg
        engine = MagicMock(spec=[])
        engine.scheduler = scheduler
        entry = _make_entry("model-a", engine=engine)
        enforcer._engine_pool._entries = {"model-a": entry}

        # One poll iteration with pressure well below soft — pressure level
        # does NOT change. Before the fix this returned without propagating.
        with patch.object(enforcer, "_current_usage_bytes", return_value=1 * 1024**3):
            await enforcer._check_and_enforce()

        # Within one poll, the freshly-loaded engine has the user-configured
        # ceiling and the guard flag.
        assert scheduler._memory_hard_limit_bytes == 10 * 1024**3
        assert scheduler._memory_limit_bytes == 10 * 1024**3
        assert scheduler._prefill_memory_guard is True

    def test_propagates_through_batched_engine_wrapper(self, enforcer):
        """Regression: live engines in EnginePool don't expose ``.scheduler``
        on the top-level wrapper — BatchedEngine and VLMBatchedEngine both
        hold the real Scheduler at ``self._engine.engine.scheduler``. The
        propagation must traverse that chain, otherwise the prefill memory
        guard flag never reaches the scheduler and the guard short-circuits
        on every request (observed end-to-end 2026-05-15: three kernel
        panics from 110k-token Qwen3.6-VL prefills the guard "should" have
        rejected).
        """
        # Build the real wrapper shape:
        #   entry.engine                  → BatchedEngine / VLMBatchedEngine
        #   entry.engine._engine          → AsyncEngineCore
        #   entry.engine._engine.engine   → EngineCore
        #   entry.engine._engine.engine.scheduler → Scheduler  ← target
        scheduler = MagicMock(spec=[])
        scheduler.batch_generator = None
        engine_core = MagicMock(spec=["scheduler"])
        engine_core.scheduler = scheduler
        async_engine_core = MagicMock(spec=["engine"])
        async_engine_core.engine = engine_core
        # Wrapper deliberately does NOT expose top-level ``.scheduler`` — only
        # ``._engine`` like the real BatchedEngine.
        wrapper = MagicMock(spec=["_engine"])
        wrapper._engine = async_engine_core

        entry = _make_entry("model-a", engine=wrapper)
        enforcer._engine_pool._entries = {"model-a": entry}

        enforcer._propagate_memory_limit()

        assert scheduler._memory_limit_bytes == 10 * 1024**3
        assert scheduler._memory_hard_limit_bytes == 10 * 1024**3
        assert scheduler._prefill_memory_guard is True

    def test_unresolvable_scheduler_logs_warning_once(self, enforcer, caplog):
        """If the wrapper-chain traversal fails (no ``scheduler`` anywhere
        in the chain), ``_propagate_memory_limit`` must log a WARNING
        naming the engine type so the silent no-op failure mode that
        originally hid the dead memory guard is loud in CI / oncall. The
        warning is rate-limited per engine type so a misconfigured
        engine polled every second doesn't spam.
        """
        # Wrapper chain that bottoms out without a scheduler.
        wrapper = MagicMock(spec=["_engine"])
        wrapper._engine = MagicMock(spec=["engine"])
        wrapper._engine.engine = MagicMock(spec=[])  # no .scheduler
        wrapper.__class__.__name__ = "BrokenEngine"

        entry = _make_entry("model-broken", engine=wrapper)
        enforcer._engine_pool._entries = {"model-broken": entry}

        with caplog.at_level("WARNING", logger="omlx.process_memory_enforcer"):
            enforcer._propagate_memory_limit()
            # Second call: no extra log line — rate limit holds.
            enforcer._propagate_memory_limit()

        matching = [
            r for r in caplog.records if "could not resolve scheduler" in r.message
        ]
        assert (
            len(matching) == 1
        ), f"expected 1 warning, got {[r.message for r in matching]}"


class TestUnresolvableSchedulerWarning:
    """``_propagate_memory_limit`` must complain when a wrapper-chain
    change makes the scheduler unreachable via ``_resolve_scheduler``.

    Silent no-op was the failure mode that originally hid the
    dead-memory-guard bug for months — surfacing it as a per-engine-type
    rate-limited warning closes that gap without spamming logs at
    request rate.
    """

    def test_warns_once_per_engine_type(self, enforcer, caplog):
        """Three propagation calls with an unreachable scheduler emit
        exactly one WARNING (not three)."""
        # Engine wrapper with no resolvable scheduler chain: spec=[]
        # blocks both ``.scheduler`` and ``._engine`` lookups so
        # ``_resolve_scheduler`` returns None.
        engine = MagicMock(spec=[])
        entry = _make_entry("model-broken", engine=engine)
        enforcer._engine_pool._entries = {"model-broken": entry}

        with caplog.at_level("WARNING", logger="omlx.process_memory_enforcer"):
            enforcer._propagate_memory_limit()
            enforcer._propagate_memory_limit()
            enforcer._propagate_memory_limit()

        warnings = [
            r for r in caplog.records if "could not resolve scheduler" in r.getMessage()
        ]
        assert len(warnings) == 1, (
            f"Expected exactly one warning per engine type per lifetime, "
            f"got {len(warnings)}"
        )

    def test_diffusion_engine_without_scheduler_does_not_warn(self, enforcer, caplog):
        """Diffusion VLMs intentionally bypass AsyncEngineCore schedulers."""
        engine = MagicMock(spec=["is_diffusion_model"])
        engine.is_diffusion_model = True
        entry = _make_entry("model-diffusion", engine=engine)
        enforcer._engine_pool._entries = {"model-diffusion": entry}

        with caplog.at_level("WARNING", logger="omlx.process_memory_enforcer"):
            enforcer._propagate_memory_limit()

        warnings = [
            r for r in caplog.records if "could not resolve scheduler" in r.getMessage()
        ]
        assert warnings == []

    def test_externally_managed_guard_without_scheduler_does_not_warn(
        self, enforcer, caplog
    ):
        """Distributed coordinators delegate the guard to rank processes."""
        engine = MagicMock(spec=["_prefill_memory_guard_managed_externally"])
        engine._prefill_memory_guard_managed_externally = True
        entry = _make_entry("model-distributed", engine=engine)
        enforcer._engine_pool._entries = {"model-distributed": entry}

        with caplog.at_level("WARNING", logger="omlx.process_memory_enforcer"):
            enforcer._propagate_memory_limit()

        warnings = [
            r for r in caplog.records if "could not resolve scheduler" in r.getMessage()
        ]
        assert warnings == []

    def test_non_streaming_engine_without_scheduler_does_not_warn(
        self, enforcer, caplog
    ):
        """TTS/STT/STS/Embedding/Reranker engines have no Scheduler by
        design (they run on the MLX executor), so the wrapper-break
        warning must not fire for them — it misreads as a memory guard
        regression (#2312)."""
        engine = TTSEngine("dummy-tts-model")
        entry = _make_entry("model-tts", engine=engine)
        enforcer._engine_pool._entries = {"model-tts": entry}

        with caplog.at_level("WARNING", logger="omlx.process_memory_enforcer"):
            enforcer._propagate_memory_limit()

        warnings = [
            r for r in caplog.records if "could not resolve scheduler" in r.getMessage()
        ]
        assert warnings == [], (
            "Non-streaming engines must not trigger the unresolvable-"
            f"scheduler warning, got {[r.message for r in warnings]}"
        )

    def test_unresolvable_does_not_block_other_engines(self, enforcer):
        """If engine A is unresolvable but engine B has a real scheduler,
        B must still receive the propagation."""
        # A: unresolvable (no .scheduler / no ._engine).
        engine_a = MagicMock(spec=[])
        entry_a = _make_entry("model-a", engine=engine_a)

        # B: real scheduler chain.
        scheduler_b = MagicMock(spec=[])
        scheduler_b._memory_limit_bytes = 0
        scheduler_b._memory_hard_limit_bytes = 0
        scheduler_b._prefill_memory_guard = False
        scheduler_b._admission_paused = False
        scheduler_b._prefill_safe_zone_ratio = 0.0
        scheduler_b._prefill_min_chunk_tokens = 0
        scheduler_b.batch_generator = None
        engine_b = MagicMock(spec=[])
        engine_b.scheduler = scheduler_b
        entry_b = _make_entry("model-b", engine=engine_b)

        enforcer._engine_pool._entries = {
            "model-a": entry_a,
            "model-b": entry_b,
        }

        enforcer._propagate_memory_limit()

        # B got it; A's resolve-failure didn't poison the loop.
        assert scheduler_b._memory_limit_bytes == 10 * 1024**3
        assert scheduler_b._prefill_memory_guard is True

    def test_no_warning_for_unloaded_engine(self, enforcer, caplog):
        """A discovered-but-unloaded entry (``engine is None``) is a normal
        state, not a wrapper break, so it must not emit the warning. The
        pool keeps these entries for every model it has discovered but not
        yet loaded, so warning here would fire on a routine startup."""
        entry = _make_entry("model-unloaded", engine=None)
        enforcer._engine_pool._entries = {"model-unloaded": entry}

        with caplog.at_level("WARNING", logger="omlx.process_memory_enforcer"):
            enforcer._propagate_memory_limit()
            enforcer._propagate_memory_limit()

        warnings = [
            r for r in caplog.records if "could not resolve scheduler" in r.getMessage()
        ]
        assert (
            warnings == []
        ), f"Unloaded engine must not warn, got {len(warnings)} warning(s)"

    def test_no_warning_for_stopped_engine_during_unload(self, enforcer, caplog):
        """During EnginePool unload there is a short window where the engine
        object still sits on the entry but its scheduler has already been
        released. That is teardown, not a broken wrapper chain.
        """
        engine = MagicMock(spec=["_loaded"])
        engine._loaded = False
        entry = _make_entry("model-stopped", engine=engine)
        enforcer._engine_pool._entries = {"model-stopped": entry}

        with caplog.at_level("WARNING", logger="omlx.process_memory_enforcer"):
            enforcer._propagate_memory_limit()

        warnings = [
            r for r in caplog.records if "could not resolve scheduler" in r.getMessage()
        ]
        assert warnings == []


class TestStoreCacheCapWalk:
    """Tests for _walk_store_cache_caps — store-cache gate adjustment (#1383)."""

    def _scheduler_with_adjust(self):
        scheduler = MagicMock(spec=[])
        scheduler.adjust_store_cache_cap = MagicMock()
        return scheduler

    def test_calls_adjust_with_current_pressure(self, enforcer):
        scheduler = self._scheduler_with_adjust()
        engine = MagicMock(spec=[])
        engine.scheduler = scheduler
        enforcer._engine_pool._entries = {"m": _make_entry("m", engine=engine)}
        enforcer._pressure_level = "soft"

        enforcer._walk_store_cache_caps()

        scheduler.adjust_store_cache_cap.assert_called_once_with("soft")

    def test_no_op_when_engine_missing(self, enforcer):
        entry = _make_entry("m", engine=None)
        enforcer._engine_pool._entries = {"m": entry}
        # Should not raise.
        enforcer._walk_store_cache_caps()

    def test_no_op_when_scheduler_lacks_method(self, enforcer):
        engine = MagicMock(spec=[])  # no scheduler attr
        entry = _make_entry("m", engine=engine)
        enforcer._engine_pool._entries = {"m": entry}
        # Should not raise.
        enforcer._walk_store_cache_caps()

    @pytest.mark.asyncio
    async def test_check_and_enforce_walks_caps_on_ok(self, enforcer):
        scheduler = self._scheduler_with_adjust()
        engine = MagicMock(spec=[])
        engine.scheduler = scheduler
        enforcer._engine_pool._entries = {"m": _make_entry("m", engine=engine)}

        with (
            patch("omlx.process_memory_enforcer.mx") as mock_mx,
            patch("omlx.process_memory_enforcer.get_phys_footprint", return_value=0),
        ):
            mock_mx.get_active_memory.return_value = 1 * 1024**3  # ok
            await enforcer._check_and_enforce()

        scheduler.adjust_store_cache_cap.assert_called_with("ok")

    @pytest.mark.asyncio
    async def test_check_and_enforce_walks_caps_on_soft(self, enforcer):
        # Force a 0.85/0.95 split so 9GB lands in the soft band.
        enforcer._soft_threshold = 0.85
        enforcer._hard_threshold = 0.95
        scheduler = self._scheduler_with_adjust()
        engine = MagicMock(spec=[])
        engine.scheduler = scheduler
        enforcer._engine_pool._entries = {"m": _make_entry("m", engine=engine)}
        enforcer._engine_pool._find_lru_victim = MagicMock(return_value=None)

        with (
            patch("omlx.process_memory_enforcer.mx") as mock_mx,
            patch("omlx.process_memory_enforcer.get_phys_footprint", return_value=0),
        ):
            mock_mx.get_active_memory.return_value = 9 * 1024**3  # soft
            await enforcer._check_and_enforce()

        scheduler.adjust_store_cache_cap.assert_called_with("soft")


class TestProperties:
    """Tests for enforcer properties."""

    def test_memory_guard_tier_default(self, enforcer):
        """Default tier from `_make_enforcer` is balanced."""
        assert enforcer.memory_guard_tier == "balanced"

    def test_memory_guard_tier_setter(self, enforcer):
        """Setting a new tier updates the internal state."""
        enforcer.memory_guard_tier = "safe"
        assert enforcer.memory_guard_tier == "safe"

    def test_memory_guard_tier_setter_ignores_unknown_value(self, enforcer):
        """Unknown tier values normalize to balanced."""
        enforcer.memory_guard_tier = "extreme"
        assert enforcer.memory_guard_tier == "balanced"

    def test_get_final_ceiling_matches_hard_limit(self, enforcer):
        assert enforcer.get_final_ceiling() == enforcer._get_hard_limit_bytes()

    def test_is_running_initially_false(self, enforcer):
        """Test is_running is False before start."""
        assert enforcer.is_running is False

    def test_get_status_when_not_running(self, enforcer):
        """Test get_status when enforcer is not running."""
        status = enforcer.get_status()
        assert status["enabled"] is False
        assert status["ceiling_bytes"] == 0
        assert status["current_bytes"] == 0
        assert status["memory_guard_tier"] == "balanced"


class TestLifecycle:
    """Tests for start/stop lifecycle."""

    @pytest.mark.asyncio
    async def test_start_stop(self, enforcer):
        """Test start and stop lifecycle."""
        with patch("omlx.process_memory_enforcer.mx") as mock_mx:
            mock_mx.get_active_memory.return_value = 0
            enforcer.start()
            assert enforcer.is_running is True
            await asyncio.sleep(0.05)
            await enforcer.stop()
            assert enforcer.is_running is False

    @pytest.mark.asyncio
    async def test_double_start_is_noop(self, enforcer):
        """Test calling start twice doesn't create duplicate tasks."""
        with patch("omlx.process_memory_enforcer.mx") as mock_mx:
            mock_mx.get_active_memory.return_value = 0
            enforcer.start()
            task1 = enforcer._task
            enforcer.start()
            task2 = enforcer._task
            assert task1 is task2
            await enforcer.stop()

    @pytest.mark.asyncio
    async def test_stop_when_not_started(self, enforcer):
        """Test stop when not started is safe."""
        await enforcer.stop()  # Should not raise

    @pytest.mark.asyncio
    async def test_get_status_when_running(self, enforcer):
        """Test get_status reflects running state."""
        with patch("omlx.process_memory_enforcer.mx") as mock_mx:
            mock_mx.get_active_memory.return_value = 5 * 1024**3
            enforcer.start()
            status = enforcer.get_status()
            assert status["enabled"] is True
            assert status["current_bytes"] == 5 * 1024**3
            await enforcer.stop()


class TestTwoWatermarkPressureLevels:
    """Tests for 2-watermark soft/hard pressure level handling."""

    @pytest.fixture
    def pool(self):
        p = MagicMock()
        p._lock = asyncio.Lock()
        p._find_lru_victim = MagicMock(return_value=None)
        p._unload_engine = AsyncMock()
        p._find_pending_unload_ready_locked = MagicMock(return_value=None)
        p._unload_pending_if_idle_locked = AsyncMock(return_value=False)
        p._mark_pending_unload_locked = MagicMock(return_value=False)
        p._entries = {}
        return p

    @pytest.fixture
    def enforcer_2wm(self, pool):
        return _make_enforcer(
            pool,
            ceiling=100 * 1024**3,
            soft_threshold=0.85,
            hard_threshold=0.95,
        )

    def test_soft_hard_bytes_computed(self, enforcer_2wm):
        assert enforcer_2wm._soft_bytes() == int(100 * 1024**3 * 0.85)
        assert enforcer_2wm._hard_bytes() == int(100 * 1024**3 * 0.95)

    def test_prefill_abort_margin_is_tier_specific(self, pool):
        balanced = _make_enforcer(pool, tier="balanced")
        aggressive = _make_enforcer(pool, tier="aggressive")
        custom = _make_enforcer(pool, tier="custom")

        assert balanced._get_prefill_abort_margin() == 0.93
        assert aggressive._get_prefill_abort_margin() == 0.97
        assert custom._get_prefill_abort_margin() == 0.95

    @pytest.mark.parametrize(
        "tier,expected",
        [("safe", 0.85), ("balanced", 0.90), ("aggressive", 0.95)],
    )
    def test_legacy_default_soft_threshold_is_tier_specific(self, pool, tier, expected):
        enforcer = ProcessMemoryEnforcer(
            pool,
            memory_guard_tier=tier,
            soft_threshold=0.85,
        )
        assert enforcer._soft_threshold == expected

    def test_legacy_default_hard_threshold_uses_the_tier_default(self, pool):
        enforcer = ProcessMemoryEnforcer(
            pool,
            memory_guard_tier="aggressive",
            hard_threshold=0.95,
        )
        assert enforcer._hard_threshold == 0.98

    def test_explicit_soft_threshold_override_is_preserved(self, pool):
        enforcer = ProcessMemoryEnforcer(
            pool,
            memory_guard_tier="aggressive",
            soft_threshold=0.92,
        )
        assert enforcer._soft_threshold == 0.92

    def test_tier_change_refreshes_wired_limit_recommendation(self, pool):
        enforcer = ProcessMemoryEnforcer(pool, memory_guard_tier="safe")
        enforcer._running = True
        with (
            patch("omlx.settings.get_system_memory", return_value=64 * 1024**3),
            patch(
                "omlx.process_memory_enforcer.get_effective_metal_cap_bytes",
                return_value=52 * 1024**3,
            ),
            patch.object(enforcer, "_propagate_memory_limit"),
        ):
            enforcer.memory_guard_tier = "aggressive"
        total = 64 * 1024**3
        # aggressive static (62.5 GB) is clamped to the RAM - 5% suggestion.
        assert enforcer._metal_wired_limit_request == (
            (total - total // 20) // 1024**2 * 1024**2
        )

    def test_tier_change_refreshes_soft_threshold_and_prefill_headroom(self, pool):
        enforcer = ProcessMemoryEnforcer(pool, memory_guard_tier="safe")

        assert enforcer._soft_threshold == 0.85
        assert enforcer._get_prefill_headroom_safety() == 0.90

        enforcer.memory_guard_tier = "aggressive"

        assert enforcer._soft_threshold == 0.95
        assert enforcer._hard_threshold == 0.98
        assert enforcer._get_prefill_headroom_safety() == 0.97

    def test_prefill_headroom_safety_is_tier_specific(self, pool):
        balanced = ProcessMemoryEnforcer(pool, memory_guard_tier="balanced")
        aggressive = ProcessMemoryEnforcer(pool, memory_guard_tier="aggressive")

        assert balanced._get_prefill_headroom_safety() == 0.92
        assert aggressive._get_prefill_headroom_safety() == 0.97

    def test_get_pressure_level_when_not_running(self, enforcer_2wm):
        # _running=False → always ok regardless of cached level
        enforcer_2wm._pressure_level = "hard"
        assert enforcer_2wm.get_pressure_level() == "ok"

    def test_get_pressure_level_when_running_returns_cached(self, enforcer_2wm):
        enforcer_2wm._running = True
        enforcer_2wm._pressure_level = "soft"
        assert enforcer_2wm.get_pressure_level() == "soft"

    @pytest.mark.asyncio
    async def test_ok_when_below_soft(self, enforcer_2wm):
        with (
            patch("omlx.process_memory_enforcer.mx") as mock_mx,
            patch("omlx.process_memory_enforcer.get_phys_footprint") as gpf,
        ):
            mock_mx.get_active_memory.return_value = 50 * 1024**3
            gpf.return_value = 50 * 1024**3
            await enforcer_2wm._check_and_enforce()
        assert enforcer_2wm._pressure_level == "ok"
        enforcer_2wm._engine_pool._unload_engine.assert_not_called()

    @pytest.mark.asyncio
    async def test_soft_when_active_low_but_phys_high(self, enforcer_2wm):
        """phys_footprint dominates active — the #702 case."""
        with (
            patch("omlx.process_memory_enforcer.mx") as mock_mx,
            patch("omlx.process_memory_enforcer.get_phys_footprint") as gpf,
        ):
            # active well below soft, phys above soft but below hard
            mock_mx.get_active_memory.return_value = 50 * 1024**3
            gpf.return_value = 88 * 1024**3
            await enforcer_2wm._check_and_enforce()
        assert enforcer_2wm._pressure_level == "soft"

    @pytest.mark.asyncio
    async def test_hard_when_phys_at_hard_threshold(self, enforcer_2wm):
        with (
            patch("omlx.process_memory_enforcer.mx") as mock_mx,
            patch("omlx.process_memory_enforcer.get_phys_footprint") as gpf,
        ):
            mock_mx.get_active_memory.return_value = 60 * 1024**3
            gpf.return_value = 98 * 1024**3
            await enforcer_2wm._check_and_enforce()
        assert enforcer_2wm._pressure_level == "hard"

    @pytest.mark.asyncio
    async def test_hard_reading_gone_within_confirm_window_is_not_hard(
        self, enforcer_2wm, caplog
    ):
        """A freed Metal buffer still charged to phys_footprint lifts one reading only."""
        readings = iter([98 * 1024**3])
        with (
            patch("omlx.process_memory_enforcer.mx") as mock_mx,
            patch("omlx.process_memory_enforcer.get_phys_footprint") as gpf,
            caplog.at_level(logging.INFO, logger="omlx.process_memory_enforcer"),
        ):
            mock_mx.get_active_memory.return_value = 60 * 1024**3
            gpf.side_effect = lambda: next(readings, 88 * 1024**3)
            await enforcer_2wm._check_and_enforce()
        assert "-> hard" not in caplog.text, caplog.text
        assert "Hard memory reading not confirmed" in caplog.text, caplog.text
        assert enforcer_2wm._pressure_level == "soft"
        enforcer_2wm._engine_pool._unload_engine.assert_not_called()

    @pytest.mark.asyncio
    async def test_hard_pressure_without_reachable_scheduler_shrinks_hot_cache(
        self, mock_engine_pool
    ):
        budget = MagicMock()
        budget.total_bytes = 20 * 1024**3
        budget.max_bytes = 20 * 1024**3
        budget.shrink_to.return_value = 8 * 1024**3
        mock_engine_pool._scheduler_config = SimpleNamespace(hot_cache_budget=budget)
        enforcer = _make_enforcer(
            mock_engine_pool,
            ceiling=100 * 1024**3,
            soft_threshold=0.90,
            hard_threshold=0.95,
        )
        to_thread_calls = []

        async def run_inline(fn, *args, **kwargs):
            to_thread_calls.append((fn, args, kwargs))
            return fn(*args, **kwargs)

        with (
            patch.object(
                enforcer,
                "_current_usage_bytes",
                side_effect=[98 * 1024**3] * (1 + _CONFIRM_READS) + [80 * 1024**3],
            ),
            patch(
                "omlx.process_memory_enforcer.asyncio.to_thread",
                side_effect=run_inline,
            ),
        ):
            await enforcer._check_and_enforce()

        assert to_thread_calls
        assert any(
            call[0] == enforcer._shrink_hot_cache_for_pressure
            for call in to_thread_calls
        )
        budget.shrink_to.assert_called_once()
        target_hot = budget.shrink_to.call_args.args[0]
        assert target_hot == 12 * 1024**3
        assert enforcer._pressure_level == "ok"
        mock_engine_pool._unload_engine.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_propagates_admission_paused_on_soft(self, enforcer_2wm, pool):
        # Wire a scheduler-like mock so propagate has something to set.
        engine = MagicMock()
        scheduler = MagicMock()
        engine.scheduler = scheduler
        entry = _make_entry("m", engine=engine)
        pool._entries = {"m": entry}

        with (
            patch("omlx.process_memory_enforcer.mx") as mock_mx,
            patch("omlx.process_memory_enforcer.get_phys_footprint") as gpf,
        ):
            mock_mx.get_active_memory.return_value = 50 * 1024**3
            gpf.return_value = 88 * 1024**3
            await enforcer_2wm._check_and_enforce()

        assert scheduler._admission_paused is True

    @pytest.mark.asyncio
    async def test_clears_admission_paused_on_recovery(self, enforcer_2wm, pool):
        engine = MagicMock()
        scheduler = MagicMock()
        scheduler._admission_paused = True
        engine.scheduler = scheduler
        entry = _make_entry("m", engine=engine, is_pinned=True)
        pool._entries = {"m": entry}

        # Force into soft first
        enforcer_2wm._pressure_level = "soft"

        with (
            patch("omlx.process_memory_enforcer.mx") as mock_mx,
            patch("omlx.process_memory_enforcer.get_phys_footprint") as gpf,
        ):
            mock_mx.get_active_memory.return_value = 30 * 1024**3
            gpf.return_value = 40 * 1024**3
            await enforcer_2wm._check_and_enforce()

        assert enforcer_2wm._pressure_level == "ok"
        assert scheduler._admission_paused is False

    @pytest.mark.asyncio
    async def test_propagates_abort_limit_to_scheduler(self, enforcer_2wm, pool):
        """The stable abort ceiling is pushed to scheduler._memory_abort_limit_bytes
        every tick, independent of the (jittery) dynamic hard limit."""
        engine = MagicMock()
        scheduler = MagicMock()
        scheduler._memory_limit_bytes = 0
        scheduler._memory_hard_limit_bytes = 0
        scheduler._memory_abort_limit_bytes = 0
        scheduler._prefill_memory_guard = False
        scheduler._admission_paused = False
        engine.scheduler = scheduler
        pool._entries = {"m": _make_entry("m", engine=engine)}

        # Stub the abort ceiling to a known stable value.
        enforcer_2wm._get_abort_limit_bytes = lambda: 42 * 1024**3

        with (
            patch("omlx.process_memory_enforcer.mx") as mock_mx,
            patch("omlx.process_memory_enforcer.get_phys_footprint") as gpf,
        ):
            mock_mx.get_active_memory.return_value = 50 * 1024**3
            gpf.return_value = 50 * 1024**3
            await enforcer_2wm._check_and_enforce()

        assert scheduler._memory_abort_limit_bytes == 42 * 1024**3

    @pytest.mark.asyncio
    async def test_propagates_prefill_abort_margin_to_scheduler(self, pool):
        enforcer = _make_enforcer(pool, ceiling=100 * 1024**3, tier="custom")
        engine = MagicMock()
        scheduler = MagicMock()
        scheduler._memory_limit_bytes = 0
        scheduler._memory_hard_limit_bytes = 0
        scheduler._memory_abort_limit_bytes = 0
        scheduler._prefill_abort_margin = 0.90
        scheduler._prefill_memory_guard = False
        scheduler._admission_paused = False
        engine.scheduler = scheduler
        pool._entries = {"m": _make_entry("m", engine=engine)}

        with (
            patch("omlx.process_memory_enforcer.mx") as mock_mx,
            patch("omlx.process_memory_enforcer.get_phys_footprint") as gpf,
        ):
            mock_mx.get_active_memory.return_value = 50 * 1024**3
            gpf.return_value = 50 * 1024**3
            await enforcer._check_and_enforce()

        assert scheduler._prefill_abort_margin == 0.95

    @pytest.mark.asyncio
    async def test_hard_below_ceiling_does_not_abort_all_pinned(
        self, enforcer_2wm, pool
    ):
        engine = MagicMock()
        engine.abort_all_requests = AsyncMock(return_value=3)
        entry = _make_entry("pinned", engine=engine, is_pinned=True)
        pool._entries = {"pinned": entry}
        # Single pinned model means find_lru_victim returns None (pinned not victim).
        pool._find_lru_victim.return_value = None

        with (
            patch("omlx.process_memory_enforcer.mx") as mock_mx,
            patch("omlx.process_memory_enforcer.get_phys_footprint") as gpf,
        ):
            mock_mx.get_active_memory.return_value = 60 * 1024**3
            gpf.return_value = 99 * 1024**3
            await enforcer_2wm._check_and_enforce()

        # No in-progress loads to abort, all pinned → enforcer just logs warning,
        # doesn't crash.
        assert enforcer_2wm._pressure_level == "hard"
        engine.abort_all_requests.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_emergency_margin_aborts_all_pinned_requests(
        self, enforcer_2wm, pool
    ):
        engine = MagicMock()
        engine.abort_all_requests = AsyncMock(return_value=3)
        entry = _make_entry("pinned", engine=engine, is_pinned=True)
        pool._entries = {"pinned": entry}
        pool._find_lru_victim.return_value = None

        with (
            patch("omlx.process_memory_enforcer.mx") as mock_mx,
            patch("omlx.process_memory_enforcer.get_phys_footprint") as gpf,
        ):
            mock_mx.get_active_memory.return_value = 60 * 1024**3
            gpf.return_value = 103 * 1024**3
            await enforcer_2wm._check_and_enforce()

        engine.abort_all_requests.assert_awaited_once()
        pool._unload_engine.assert_not_awaited()
        assert entry.engine is engine

    @pytest.mark.asyncio
    async def test_emergency_consecutive_over_ceiling_polls_abort_all_pinned(
        self, enforcer_2wm, pool
    ):
        engine = MagicMock()
        engine.abort_all_requests = AsyncMock(return_value=2)
        entry = _make_entry("pinned", engine=engine, is_pinned=True)
        pool._entries = {"pinned": entry}
        pool._find_lru_victim.return_value = None

        with (
            patch("omlx.process_memory_enforcer.mx") as mock_mx,
            patch("omlx.process_memory_enforcer.get_phys_footprint") as gpf,
        ):
            mock_mx.get_active_memory.return_value = 60 * 1024**3
            gpf.return_value = 101 * 1024**3
            await enforcer_2wm._check_and_enforce()

        engine.abort_all_requests.assert_not_awaited()
        engine.abort_all_requests.reset_mock()

        with (
            patch("omlx.process_memory_enforcer.mx") as mock_mx,
            patch("omlx.process_memory_enforcer.get_phys_footprint") as gpf,
        ):
            mock_mx.get_active_memory.return_value = 60 * 1024**3
            gpf.return_value = 101 * 1024**3
            await enforcer_2wm._check_and_enforce()

        engine.abort_all_requests.assert_awaited_once()
        pool._unload_engine.assert_not_awaited()
        assert entry.engine is engine

    @pytest.mark.asyncio
    async def test_soft_does_not_abort_loading(self, enforcer_2wm, pool):
        loading_entry = _make_entry("loading", engine=None, is_loading=True)
        pool._entries = {"loading": loading_entry}
        pool._find_lru_victim.return_value = None

        with (
            patch("omlx.process_memory_enforcer.mx") as mock_mx,
            patch("omlx.process_memory_enforcer.get_phys_footprint") as gpf,
        ):
            mock_mx.get_active_memory.return_value = 50 * 1024**3
            gpf.return_value = 88 * 1024**3  # soft
            await enforcer_2wm._check_and_enforce()

        assert loading_entry.abort_loading is False  # soft must not abort load

    @pytest.mark.asyncio
    async def test_hard_aborts_loading(self, enforcer_2wm, pool):
        loading_entry = _make_entry("loading", engine=None, is_loading=True)
        pool._entries = {"loading": loading_entry}
        pool._find_lru_victim.return_value = None

        with (
            patch("omlx.process_memory_enforcer.mx") as mock_mx,
            patch("omlx.process_memory_enforcer.get_phys_footprint") as gpf,
        ):
            mock_mx.get_active_memory.return_value = 60 * 1024**3
            gpf.return_value = 99 * 1024**3  # hard
            await enforcer_2wm._check_and_enforce()

        assert loading_entry.abort_loading is True

    def test_get_status_uses_max_active_and_phys(self, enforcer_2wm):
        """get_status must report the same value enforcer compares against,
        so admin UI / /health utilization matches the watermark logic."""
        enforcer_2wm._running = True
        with (
            patch("omlx.process_memory_enforcer.mx") as mock_mx,
            patch("omlx.process_memory_enforcer.get_phys_footprint") as gpf,
        ):
            mock_mx.get_active_memory.return_value = 50 * 1024**3
            gpf.return_value = 88 * 1024**3  # phys dominates
            status = enforcer_2wm.get_status()
        assert status["current_bytes"] == 88 * 1024**3
        # Utilization computed against the max value
        assert abs(status["utilization"] - 0.88) < 0.01


class TestResolveScheduler:
    """Scheduler resolution for engines that expose ``.scheduler`` directly."""

    def test_direct_scheduler_resolves(self, enforcer):
        scheduler = MagicMock(spec=[])
        engine = MagicMock(spec=["scheduler"])
        engine.scheduler = scheduler
        entry = _make_entry("model-a", engine=engine)
        assert enforcer._resolve_scheduler(entry) is scheduler


class TestWiredLimitSuggestionClamp:
    """The recommended iogpu.wired_limit_mb must leave the OS headroom (#2184)."""

    def _with_total(self, total):
        return patch("omlx.settings.get_system_memory", return_value=total)

    def test_suggestion_below_reserve_unchanged(self):
        total = 512 * 1024**3
        desired = 400 * 1024**3
        with self._with_total(total):
            assert pme._wired_limit_suggestion_bytes(desired) == desired

    def test_near_physical_suggestion_clamped(self):
        total = 512 * 1024**3
        desired = total - 8 * 1024**3  # safe-tier static ceiling: 504 GiB
        with self._with_total(total):
            clamped = pme._wired_limit_suggestion_bytes(desired)
        # 5% of 512 GiB = 25.6 GiB reserve
        expected = (total - total // 20) // (1024**2) * 1024**2
        assert clamped == expected
        assert clamped < desired

    def test_small_mac_recommendation_unchanged(self):
        """Small-memory Macs keep the tier recommendation: 5% of RAM stays
        below the tier static reserve there, so the clamp does not bite and
        users can wire as much as before (#2184 targets large boxes)."""
        total = 32 * 1024**3
        desired = total - 2 * 1024**3  # custom tier ceiling: RAM - 2 GiB
        with self._with_total(total):
            assert pme._wired_limit_suggestion_bytes(desired) == desired

    def test_desired_above_cap_clamps_to_cap(self):
        total = 4 * 1024**3
        with self._with_total(total):
            clamped = pme._wired_limit_suggestion_bytes(8 * 1024**3)
        expected = (total - total // 20) // (1024**2) * 1024**2
        assert clamped == expected

    def test_128_gib_suggestion_floors_to_whole_mib(self):
        """The sysctl accepts whole MiB, so the 95% threshold must not be
        rounded up past the safe byte limit in the admin UI."""
        total = 128 * 1024**3
        desired = 122 * 1024**3
        with self._with_total(total):
            suggestion = pme._wired_limit_suggestion_bytes(desired)
        assert suggestion == 124518 * 1024**2

    def test_log_hint_uses_clamped_value(self, caplog):
        total = 512 * 1024**3
        desired = total - 8 * 1024**3
        with (
            self._with_total(total),
            patch.object(pme, "get_iogpu_wired_limit_bytes", return_value=0),
            patch.object(
                pme,
                "_get_max_metal_working_set_bytes",
                return_value=384 * 1024**3,
            ),
            caplog.at_level("WARNING", logger="omlx.process_memory_enforcer"),
        ):
            pme._apply_metal_wired_limit(desired)
        hints = [r for r in caplog.records if "iogpu.wired_limit_mb=" in r.message]
        assert hints
        suggested_mb = (total - total // 20) // (1024**2)
        assert f"iogpu.wired_limit_mb={suggested_mb}" in hints[0].getMessage()

    def test_reasonable_user_cap_not_nagged(self, caplog):
        """A user cap at the recommended level must not trigger the raise hint
        even when the static ceiling is higher (the #2184 report followed the
        old hint into a jetsam crash-loop)."""
        total = 128 * 1024**3
        desired = 122 * 1024**3
        user_cap = 124518 * 1024**2  # highest whole-MiB value below 95%
        with (
            self._with_total(total),
            patch.object(
                pme, "get_iogpu_wired_limit_bytes", return_value=user_cap
            ),
            patch.object(pme.mx, "set_wired_limit", return_value=0),
            caplog.at_level("WARNING", logger="omlx.process_memory_enforcer"),
        ):
            pme._apply_metal_wired_limit(desired)
        assert not [r for r in caplog.records if "Raise it with" in r.message]

    def test_near_physical_user_cap_warns_jetsam(self, caplog):
        total = 512 * 1024**3
        user_cap = total - 2 * 1024**3  # 510 GiB, the crash-loop setting
        with (
            self._with_total(total),
            patch.object(
                pme, "get_iogpu_wired_limit_bytes", return_value=user_cap
            ),
            patch.object(pme.mx, "set_wired_limit", return_value=0),
            caplog.at_level("WARNING", logger="omlx.process_memory_enforcer"),
        ):
            pme._apply_metal_wired_limit(400 * 1024**3)
        assert [r for r in caplog.records if "jetsam" in r.message]


class TestPressureCacheReclaim:
    """_request_scheduler_cache_reclaim — the under-load drain trigger."""

    def _enforcer(self, schedulers):
        pool = MagicMock()
        pool._entries = {
            f"model-{i}": SimpleNamespace(engine=SimpleNamespace(scheduler=s))
            for i, s in enumerate(schedulers)
        }
        return _make_enforcer(engine_pool=pool)

    def test_fires_when_shrink_freed_refs(self):
        schedulers = [MagicMock(), MagicMock()]
        enforcer = self._enforcer(schedulers)
        with patch.object(pme.mx, "get_cache_memory", return_value=0):
            requested = enforcer._request_scheduler_cache_reclaim(1 * 1024**3)
        for s in schedulers:
            s.request_pressure_reclaim.assert_called_once()
        assert requested == 2

    def test_skips_when_nothing_reclaimable(self):
        schedulers = [MagicMock()]
        enforcer = self._enforcer(schedulers)
        with patch.object(pme.mx, "get_cache_memory", return_value=1 * 1024**3):
            requested = enforcer._request_scheduler_cache_reclaim(0)
        schedulers[0].request_pressure_reclaim.assert_not_called()
        assert requested == 0

    def test_fires_on_stranded_pool_without_hot_cache(self):
        """The already-wedged case: hot cache empty, bytes parked in the pool."""
        schedulers = [MagicMock()]
        enforcer = self._enforcer(schedulers)
        with patch.object(pme.mx, "get_cache_memory", return_value=3 * 1024**3):
            requested = enforcer._request_scheduler_cache_reclaim(0)
        schedulers[0].request_pressure_reclaim.assert_called_once()
        assert requested == 1

    def test_tolerates_non_numeric_pool_reading(self):
        """A wholesale-mocked mx (as the wider suite uses) must not break
        enforcement — a non-numeric cache reading is treated as empty."""
        schedulers = [MagicMock()]
        enforcer = self._enforcer(schedulers)
        with patch.object(pme.mx, "get_cache_memory", return_value=object()):
            requested = enforcer._request_scheduler_cache_reclaim(0)
        schedulers[0].request_pressure_reclaim.assert_not_called()
        assert requested == 0


class TestPublicCeilingBreakdown:
    """`get_ceiling_breakdown()` is what the engine pool reads to name the
    ceiling that refused a load, so it has to describe the same computation
    `get_final_ceiling()` returns."""

    def _enforcer(self, tier: str) -> ProcessMemoryEnforcer:
        pool = MagicMock()
        pool._entries = {}
        return ProcessMemoryEnforcer(engine_pool=pool, memory_guard_tier=tier)

    def test_components_agree_with_the_final_ceiling(self):
        """A 16 GB Mac on `safe` is dynamic-bound well below its static and
        Metal caps — the case the load-refusal message has to explain."""
        with (
            patch("omlx.settings.get_system_memory", return_value=16 * 1024**3),
            patch.object(pme, "get_phys_footprint", return_value=0),
            patch.object(
                pme.psutil_compat,
                "get_macos_vm_stats",
                return_value={
                    "free": 3 * 1024**3,
                    "inactive": 6 * 1024**3,
                    "active": 7 * 1024**3,
                    "wired": 4 * 1024**3,
                },
            ),
            patch.object(
                pme, "get_effective_metal_cap_bytes", return_value=12 * 1024**3
            ),
        ):
            enforcer = self._enforcer("safe")
            breakdown = enforcer.get_ceiling_breakdown()
            ceiling = enforcer.get_final_ceiling()

        # safe keeps 6 GB (its floor) free on a 16 GB Mac.
        assert breakdown["static"] == 10 * 1024**3
        assert breakdown["metal_cap"] == 12 * 1024**3
        # free + inactive - reserve; safe never squeezes other apps' active.
        assert breakdown["dynamic"] == 3 * 1024**3
        assert breakdown["hard_limit"] == breakdown["dynamic"] == ceiling

    def test_reserve_above_available_keeps_guard_enabled(self):
        """Other apps holding the reserve must not read as guard disabled."""
        with (
            patch("omlx.settings.get_system_memory", return_value=16 * 1024**3),
            patch.object(pme, "get_phys_footprint", return_value=0),
            patch.object(
                pme.psutil_compat,
                "get_macos_vm_stats",
                return_value={
                    "free": 1 * 1024**3,
                    "inactive": 2 * 1024**3,
                    "active": 9 * 1024**3,
                    "wired": 4 * 1024**3,
                },
            ),
            patch.object(
                pme, "get_effective_metal_cap_bytes", return_value=12 * 1024**3
            ),
        ):
            ceiling = self._enforcer("safe").get_final_ceiling()
        assert 0 < ceiling < 1024**2

    def test_metal_cap_limits_gpu_memory_only(self):
        """The CPU footprint rides on top of the Metal cap (#3917)."""
        with (
            patch("omlx.settings.get_system_memory", return_value=64 * 1024**3),
            patch.object(pme, "get_phys_footprint", return_value=40 * 1024**3),
            patch.object(pme, "get_graphics_footprint", return_value=32 * 1024**3),
            patch.object(
                pme.psutil_compat,
                "get_macos_vm_stats",
                return_value={
                    "free": 20 * 1024**3,
                    "inactive": 4 * 1024**3,
                    "active": 4 * 1024**3,
                    "wired": 36 * 1024**3,
                },
            ),
            patch.object(
                pme, "get_effective_metal_cap_bytes", return_value=48 * 1024**3
            ),
        ):
            breakdown = self._enforcer("aggressive").get_ceiling_breakdown()
        assert breakdown["metal_cap"] == 56 * 1024**3

    def test_compressed_metal_pages_do_not_lift_the_metal_cap(self):
        gb = 1024**3
        with (
            patch("omlx.settings.get_system_memory", return_value=32 * gb),
            patch.object(pme, "get_phys_footprint", return_value=24 * gb),
            patch.object(pme, "get_graphics_footprint", return_value=20 * gb),
            patch.object(
                pme, "get_graphics_footprint_compressed", return_value=int(3.5 * gb)
            ),
            patch.object(
                pme.psutil_compat,
                "get_macos_vm_stats",
                return_value={
                    "free": 8 * gb,
                    "inactive": 2 * gb,
                    "active": 2 * gb,
                    "wired": 20 * gb,
                },
            ),
            patch.object(pme, "get_effective_metal_cap_bytes", return_value=25 * gb),
        ):
            breakdown = self._enforcer("aggressive").get_ceiling_breakdown()
        assert breakdown["metal_cap"] == int(25.5 * gb)

    def test_disabled_guard_reports_zero_components(self):
        enforcer = self._enforcer("balanced")
        enforcer._prefill_memory_guard = False
        assert enforcer.get_ceiling_breakdown() == {
            "static": 0,
            "dynamic": 0,
            "metal_cap": 0,
            "hard_limit": 0,
        }


class TestPressureReclaimGrace:
    """Reclaim-first grace gives pooled Metal buffers a bounded chance to
    drain before destructive hot-cache shrinking or request aborts."""

    def _busy_setup(self, enforcer):
        engine = MagicMock()
        engine.has_active_requests.return_value = False
        engine.abort_all_requests = AsyncMock(return_value=1)
        entry = _make_entry("big-model", engine=engine)
        entry.in_use = 1
        enforcer._engine_pool._entries = {"big-model": entry}
        enforcer._engine_pool._find_lru_victim.return_value = None
        return engine

    @pytest.mark.parametrize("hard_threshold", [1.0, 1.2])
    @pytest.mark.asyncio
    async def test_kept_turn_cache_goes_before_an_idle_model(
        self, enforcer, hard_threshold
    ):
        enforcer._hard_threshold = hard_threshold
        engine = MagicMock()
        engine.scheduler.holds_kept_turn_cache = True
        pool = enforcer._engine_pool
        pool._entries = {"idle": _make_entry("idle", engine=engine)}
        pool._find_lru_victim.return_value = "idle"
        with (
            patch("omlx.process_memory_enforcer.mx") as mock_mx,
            patch.object(enforcer, "_current_usage_bytes", return_value=11 * 1024**3),
        ):
            mock_mx.get_cache_memory.return_value = 0
            await enforcer._check_and_enforce()
        engine.scheduler.request_pressure_reclaim.assert_called_once()
        pool._unload_engine.assert_not_called()

    @pytest.mark.asyncio
    async def test_dynamic_dip_reclaims_below_stable_abort_cap(self, enforcer):
        engine = self._busy_setup(enforcer)
        enforcer._get_abort_limit_bytes = lambda: 12 * 1024**3
        with (
            patch("omlx.process_memory_enforcer.mx") as mock_mx,
            patch.object(
                enforcer, "_current_usage_bytes", return_value=int(11.5 * 1024**3)
            ) as usage,
        ):
            mock_mx.get_cache_memory.return_value = 3 * 1024**3
            await enforcer._check_and_enforce()
            engine.scheduler.request_pressure_reclaim.assert_called_once()
            engine.abort_all_requests.assert_not_awaited()
            usage.return_value = 9 * 1024**3
            await enforcer._check_and_enforce()
        assert enforcer._pressure_level == "ok"
        assert enforcer._pressure_reclaim_grace_polls == 0

    @pytest.mark.asyncio
    async def test_stable_physical_cap_still_aborts(self, enforcer):
        engine = self._busy_setup(enforcer)
        enforcer._get_abort_limit_bytes = lambda: 12 * 1024**3
        with (
            patch("omlx.process_memory_enforcer.mx") as mock_mx,
            patch.object(
                enforcer, "_current_usage_bytes", return_value=int(14.5 * 1024**3)
            ),
        ):
            mock_mx.get_cache_memory.return_value = 3 * 1024**3
            await enforcer._check_and_enforce()
        engine.abort_all_requests.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_reclaim_defers_hot_cache_shrink_and_abort(self, enforcer):
        engine = self._busy_setup(enforcer)
        scheduler = engine.scheduler
        with (
            patch("omlx.process_memory_enforcer.mx") as mock_mx,
            patch.object(
                enforcer, "_shrink_hot_cache_for_pressure", return_value=0
            ) as shrink,
        ):
            # Fixture thresholds are 1.0: 11GB is over the 10GB watermark
            # but not emergency (needs ceiling + 2GB or 2 polls over).
            mock_mx.get_active_memory.return_value = 11 * 1024**3
            mock_mx.get_cache_memory.return_value = 3 * 1024**3
            await enforcer._check_and_enforce()
        engine.abort_all_requests.assert_not_awaited()
        scheduler.request_pressure_reclaim.assert_called_once()
        scheduler.adjust_store_cache_cap.assert_called_once_with("hard")
        shrink.assert_not_called()
        mock_mx.get_cache_memory.assert_called()
        assert enforcer._pressure_reclaim_grace_polls == 1

    @pytest.mark.asyncio
    async def test_destructive_enforcement_fires_after_grace_exhausted(self, enforcer):
        engine = self._busy_setup(enforcer)
        with (
            patch("omlx.process_memory_enforcer.mx") as mock_mx,
            patch.object(
                enforcer, "_shrink_hot_cache_for_pressure", return_value=0
            ) as shrink,
        ):
            enforcer._soft_threshold = 0.90
            enforcer._hard_threshold = 0.95
            mock_mx.get_active_memory.return_value = int(9.6 * 1024**3)
            mock_mx.get_cache_memory.return_value = 3 * 1024**3
            for _ in range(enforcer._PRESSURE_RECLAIM_GRACE_POLLS_MAX):
                await enforcer._check_and_enforce()

            engine.abort_all_requests.assert_not_awaited()
            shrink.assert_not_called()
            assert enforcer._pressure_reclaim_grace_polls == (
                enforcer._PRESSURE_RECLAIM_GRACE_POLLS_MAX
            )

            await enforcer._check_and_enforce()
        engine.abort_all_requests.assert_awaited_once()
        shrink.assert_called_once()

    @pytest.mark.asyncio
    async def test_destructive_enforcement_is_immediate_when_pool_below_floor(
        self, enforcer
    ):
        """Nothing worth draining means no deferral."""
        engine = self._busy_setup(enforcer)
        with (
            patch("omlx.process_memory_enforcer.mx") as mock_mx,
            patch.object(
                enforcer, "_shrink_hot_cache_for_pressure", return_value=0
            ) as shrink,
        ):
            mock_mx.get_active_memory.return_value = 11 * 1024**3
            mock_mx.get_cache_memory.return_value = 1 * 1024**3
            await enforcer._check_and_enforce()
        engine.abort_all_requests.assert_awaited_once()
        shrink.assert_called_once()
        assert enforcer._pressure_reclaim_grace_polls == 0

    @pytest.mark.asyncio
    async def test_pool_below_floor_that_covers_the_overage_defers_abort(
        self, enforcer
    ):
        gb = 1024**3
        engine = self._busy_setup(enforcer)
        with (
            patch("omlx.process_memory_enforcer.mx") as mock_mx,
            patch(
                "omlx.process_memory_enforcer.get_phys_footprint",
                return_value=11 * gb,
            ),
            patch.object(
                enforcer, "_shrink_hot_cache_for_pressure", return_value=0
            ) as shrink,
        ):
            mock_mx.get_active_memory.return_value = int(9.5 * gb)
            mock_mx.get_cache_memory.return_value = int(1.5 * gb)
            await enforcer._check_and_enforce()
        engine.abort_all_requests.assert_not_awaited()
        shrink.assert_not_called()
        engine.scheduler.request_pressure_reclaim.assert_called_once()
        assert enforcer._pressure_reclaim_grace_polls == 1

    @pytest.mark.asyncio
    async def test_pool_cleared_after_the_usage_reading_does_not_abort(
        self, mock_engine_pool
    ):
        gb = 1024**3
        enforcer = _make_enforcer(
            mock_engine_pool, ceiling=10 * gb, soft_threshold=0.85, hard_threshold=0.95
        )
        engine = self._busy_setup(enforcer)
        with (
            patch("omlx.process_memory_enforcer.mx") as mock_mx,
            patch(
                "omlx.process_memory_enforcer.get_phys_footprint",
                return_value=11 * gb,
            ) as phys,
            patch.object(enforcer, "_shrink_hot_cache_for_pressure", return_value=0),
        ):

            def engine_clears_pool():
                mock_mx.get_cache_memory.return_value = 0
                phys.return_value = 9 * gb

            mock_mx.get_active_memory.return_value = 8 * gb
            mock_mx.get_cache_memory.return_value = int(2.5 * gb)
            with patch(
                "omlx.process_memory_enforcer.clear_image_decode_cache",
                side_effect=engine_clears_pool,
            ):
                await enforcer._check_and_enforce()
        engine.abort_all_requests.assert_not_awaited()
        # The confirm window re-reads the usage and finds the pool already
        # returned, so there is nothing left for a reclaim to drain.
        assert enforcer._pressure_level == "soft"
        engine.scheduler.request_pressure_reclaim.assert_not_called()

    @pytest.mark.asyncio
    async def test_pool_cleared_after_the_usage_reading_evicts_only_idle_models(
        self, mock_engine_pool
    ):
        """The re-read usage is soft pressure, so the soft policy applies at once."""
        gb = 1024**3
        enforcer = _make_enforcer(
            mock_engine_pool, ceiling=10 * gb, soft_threshold=0.85, hard_threshold=0.95
        )
        engine = self._busy_setup(enforcer)
        idle_engine = MagicMock()
        idle_engine.abort_all_requests = AsyncMock(return_value=0)
        mock_engine_pool._entries["idle-model"] = _make_entry(
            "idle-model", engine=idle_engine
        )
        mock_engine_pool._find_lru_victim.return_value = "idle-model"
        with (
            patch("omlx.process_memory_enforcer.mx") as mock_mx,
            patch(
                "omlx.process_memory_enforcer.get_phys_footprint",
                return_value=11 * gb,
            ) as phys,
            patch.object(enforcer, "_shrink_hot_cache_for_pressure", return_value=0),
        ):

            def engine_clears_pool():
                mock_mx.get_cache_memory.return_value = 0
                phys.return_value = 9 * gb

            async def unload(model_id):
                mock_engine_pool._entries.pop(model_id)
                mock_engine_pool._find_lru_victim.return_value = None
                phys.return_value = 8 * gb

            mock_engine_pool._unload_engine.side_effect = unload
            mock_mx.get_active_memory.return_value = 8 * gb
            mock_mx.get_cache_memory.return_value = int(2.5 * gb)
            with patch(
                "omlx.process_memory_enforcer.clear_image_decode_cache",
                side_effect=engine_clears_pool,
            ):
                await enforcer._check_and_enforce()
        mock_engine_pool._unload_engine.assert_awaited_once_with("idle-model")
        engine.abort_all_requests.assert_not_awaited()
        engine.scheduler.request_pressure_reclaim.assert_not_called()

    @pytest.mark.asyncio
    async def test_soft_pressure_reclaims_pool_before_evicting_idle_model(
        self, mock_engine_pool
    ):
        """A pool that a clear can return must not evict an idle model (#3338)."""
        gb = 1024**3
        enforcer = _make_enforcer(
            mock_engine_pool, ceiling=100 * gb, soft_threshold=0.85, hard_threshold=0.95
        )
        engine = MagicMock()
        engine.has_active_requests.return_value = False
        mock_engine_pool._entries = {
            "model-a": _make_entry("model-a", engine=engine),
            "model-b": _make_entry("model-b", engine=MagicMock()),
        }
        with (
            patch("omlx.process_memory_enforcer.mx") as mock_mx,
            patch(
                "omlx.process_memory_enforcer.get_phys_footprint",
                return_value=90 * gb,
            ),
        ):
            mock_mx.get_active_memory.return_value = 60 * gb
            mock_mx.get_cache_memory.return_value = 20 * gb
            await enforcer._check_and_enforce()

        assert enforcer._pressure_level == "soft"
        engine.scheduler.request_pressure_reclaim.assert_called_once()
        mock_engine_pool._unload_engine.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_grace_counter_resets_on_recovery(self, enforcer):
        self._busy_setup(enforcer)
        enforcer._pressure_reclaim_grace_polls = 3
        with patch("omlx.process_memory_enforcer.mx") as mock_mx:
            mock_mx.get_active_memory.return_value = 1 * 1024**3
            mock_mx.get_cache_memory.return_value = 0
            await enforcer._check_and_enforce()
        assert enforcer._pressure_reclaim_grace_polls == 0

    @pytest.mark.asyncio
    async def test_grace_counter_resets_when_stopped(self, enforcer):
        enforcer._pressure_reclaim_grace_polls = 3

        await enforcer.stop()

        assert enforcer._pressure_reclaim_grace_polls == 0

    @pytest.mark.asyncio
    async def test_emergency_aborts_despite_pool(self, enforcer):
        """At/over the ceiling the grace never applies."""
        engine = self._busy_setup(enforcer)
        with (
            patch("omlx.process_memory_enforcer.mx") as mock_mx,
            patch.object(
                enforcer, "_shrink_hot_cache_for_pressure", return_value=0
            ) as shrink,
        ):
            # 13GB: >= ceiling + 2GB -> emergency on the first poll.
            mock_mx.get_active_memory.return_value = 13 * 1024**3
            mock_mx.get_cache_memory.return_value = 3 * 1024**3
            await enforcer._check_and_enforce()
        engine.abort_all_requests.assert_awaited()
        shrink.assert_called_once()

    @pytest.mark.asyncio
    async def test_no_reachable_scheduler_falls_through_to_shrink_and_abort(
        self, enforcer
    ):
        engine = SimpleNamespace(
            has_active_requests=lambda: False,
            abort_all_requests=AsyncMock(return_value=1),
        )
        entry = _make_entry("big-model", engine=engine)
        entry.in_use = 1
        enforcer._engine_pool._entries = {"big-model": entry}
        enforcer._engine_pool._find_lru_victim.return_value = None
        with (
            patch("omlx.process_memory_enforcer.mx") as mock_mx,
            patch.object(
                enforcer, "_shrink_hot_cache_for_pressure", return_value=0
            ) as shrink,
        ):
            mock_mx.get_active_memory.return_value = 11 * 1024**3
            mock_mx.get_cache_memory.return_value = 3 * 1024**3
            await enforcer._check_and_enforce()
        shrink.assert_called_once()
        engine.abort_all_requests.assert_awaited_once()


@pytest.mark.parametrize("initial_usage", [95_000, 105_000])
async def test_image_cache_reclaimed_before_model_eviction(
    mock_engine_pool, initial_usage
):
    buffer = io.BytesIO()
    Image.new("RGB", (120, 120), "red").save(buffer, format="PNG")
    source = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
    images.load_image(source)
    retained_bytes = images._image_decode_cache_bytes
    enforcer = _make_enforcer(
        mock_engine_pool, ceiling=100_000, soft_threshold=0.9, hard_threshold=1.0
    )
    try:
        # Simulate the footprint dropping when unowned cache entries are released.
        with patch.object(
            enforcer,
            "_current_usage_bytes",
            side_effect=lambda: initial_usage
            - retained_bytes
            + images._image_decode_cache_bytes,
        ):
            await enforcer._check_and_enforce()
        assert not images._image_decode_cache
        assert enforcer._pressure_level == "ok"
        mock_engine_pool._unload_engine.assert_not_called()
    finally:
        images.clear_image_decode_cache()


async def test_image_cache_reclaim_remeasures_retained_request_memory(mock_engine_pool):
    buffer = io.BytesIO()
    Image.new("RGB", (120, 120), "blue").save(buffer, format="PNG")
    source = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
    active_image = images.load_image(source)
    enforcer = _make_enforcer(
        mock_engine_pool, ceiling=100_000, soft_threshold=0.9, hard_threshold=1.0
    )
    try:
        # The request still owns the pixels, so dropping the cache frees no RAM.
        with patch.object(enforcer, "_current_usage_bytes", return_value=95_000):
            await enforcer._check_and_enforce()
        assert not images._image_decode_cache
        assert enforcer._pressure_level == "soft"
        assert active_image.getpixel((0, 0)) == (0, 0, 255)
    finally:
        images.clear_image_decode_cache()
