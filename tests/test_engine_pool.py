# SPDX-License-Identifier: Apache-2.0
"""Tests for EnginePool functionality."""

import asyncio
import concurrent.futures
import json
import logging
import shutil
import threading
import time
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import mlx.core as mx
import pytest

import omlx.engine_pool as engine_pool_module
from omlx.engine.batched import BatchedEngine
from omlx.engine_core import AsyncEngineCore
from omlx.engine_pool import (
    EngineEntry,
    EnginePool,
    VLMBatchedEngine,
    _qwen35_cpu_share_estimated_bytes,
)
from omlx.exceptions import (
    InsufficientMemoryError,
    ModelBusyError,
    ModelLoadingError,
    ModelNotFoundError,
    ModelTooLargeError,
    ModelUnavailableError,
    RequestAbortedError,
    is_metal_out_of_memory,
)
from omlx.model_settings import ModelSettings, ModelSettingsManager
from omlx.patches.mlx_vlm_qwen4_exp_compat.residency import (
    Qwen4ExpResidencyEstimate,
)
from omlx.scheduler import PrefillEvictionRequest, SchedulerConfig
from tests.test_cluster_engine_pool import _deployment


def _make_pool(ceiling: int | None = None, **kwargs) -> EnginePool:
    """Helper: create an EnginePool with a stubbed final-ceiling callback.

    Tests historically constructed EnginePool with `max_model_memory=X`. The
    pre-load admission ceiling now comes from the ProcessMemoryEnforcer via
    a callback, so tests inject a fake callback that returns the desired
    ceiling. `ceiling=None` (or 0) disables the limit (callback returns 0).
    """
    pool = EnginePool(**kwargs)
    if ceiling is None or ceiling <= 0:
        pool._get_final_ceiling = lambda: 0
    else:
        pool._get_final_ceiling = lambda c=int(ceiling): c
    return pool


@pytest.fixture
def small_mock_model_dir(tmp_path):
    """Create a mock model directory with small models for fast tests."""
    # Create model-a (1KB)
    model_a = tmp_path / "model-a"
    model_a.mkdir()
    (model_a / "config.json").write_text(json.dumps({"model_type": "llama"}))
    (model_a / "model.safetensors").write_bytes(b"0" * 1024)

    # Create model-b (2KB)
    model_b = tmp_path / "model-b"
    model_b.mkdir()
    (model_b / "config.json").write_text(json.dumps({"model_type": "qwen"}))
    (model_b / "model.safetensors").write_bytes(b"0" * 2048)

    return tmp_path


class TestEnginePoolInit:
    """Tests for EnginePool initialization."""

    def test_init_default_config(self):
        """Test initialization with default config."""
        pool = _make_pool(ceiling=32 * 1024**3)
        assert pool._current_ceiling() == 32 * 1024**3
        assert pool.current_model_memory == 0
        assert pool.model_count == 0
        assert pool.loaded_model_count == 0

    def test_init_disabled_memory(self):
        """Test initialization with disabled (None) memory limit."""
        pool = _make_pool(ceiling=None)
        assert pool._current_ceiling() == 0
        assert pool.current_model_memory == 0

    def test_model_too_large_skipped_when_disabled(self, small_mock_model_dir):
        """Test that ModelTooLargeError is NOT raised when memory is disabled."""
        pool = _make_pool(ceiling=None)
        pool.discover_models(str(small_mock_model_dir))
        # With None (disabled), the size check should be skipped entirely
        # Model loading will fail for other reasons (mock), but ModelTooLargeError
        # should not be raised
        entry = pool.get_entry("model-a")
        assert entry is not None
        # Verify the entry has a nonzero estimated size
        assert entry.estimated_size > 0

    def test_discover_models(self, small_mock_model_dir):
        """Test model discovery."""
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(small_mock_model_dir))

        assert pool.model_count == 2
        assert "model-a" in pool.get_model_ids()
        assert "model-b" in pool.get_model_ids()

    def test_discover_models_missing_sole_dir(self, tmp_path):
        """A sole unavailable model dir is skipped instead of failing startup."""
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(tmp_path / "missing"))
        assert pool.model_count == 0

    def test_discover_models_with_pinned(self, small_mock_model_dir):
        """Test model discovery with pinned models."""
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(small_mock_model_dir), pinned_models=["model-a"])

        entry = pool.get_entry("model-a")
        assert entry is not None
        assert entry.is_pinned is True

        entry_b = pool.get_entry("model-b")
        assert entry_b is not None
        assert entry_b.is_pinned is False


class TestExposedProfileModelResolution:
    """Tests for exposed profile model IDs that share a physical engine."""

    def _manager_with_exposed_profile(self, tmp_path):
        from omlx.model_settings import ModelSettingsManager

        manager = ModelSettingsManager(tmp_path)
        manager.save_profile(
            model_id="model-b",
            name="thinking",
            display_name="Thinking",
            description=None,
            settings={"enable_thinking": True},
            expose_as_model=True,
        )
        return manager

    def test_resolve_model_id_maps_exposed_profile_to_source_model(
        self, small_mock_model_dir, tmp_path
    ):
        """Exposed profile model IDs resolve to their base model for loading."""
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(small_mock_model_dir))
        manager = self._manager_with_exposed_profile(tmp_path)

        resolved = pool.resolve_model_id("model-b:thinking", manager)

        assert resolved == "model-b"

    def test_resolve_model_id_maps_provider_prefixed_exposed_profile_to_source(
        self, small_mock_model_dir, tmp_path
    ):
        """Provider prefixes do not prevent exposed profile resolution."""
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(small_mock_model_dir))
        manager = self._manager_with_exposed_profile(tmp_path)

        resolved = pool.resolve_model_id("omlx/model-b:thinking", manager)

        assert resolved == "model-b"


class TestDiscoverModelsMerge:
    """Tests for discover_models merge behavior (issue #89)."""

    def test_rediscover_preserves_loaded_engine(self, small_mock_model_dir):
        """Test that re-discovery preserves loaded engine state."""
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(small_mock_model_dir))

        # Simulate loaded model-a
        entry_a = pool.get_entry("model-a")
        mock_engine = MagicMock()
        entry_a.engine = mock_engine
        entry_a.last_access = 42.0
        pool._current_model_memory = entry_a.estimated_size

        original_size = entry_a.estimated_size

        # Re-discover (simulates model deletion or download completion)
        pool.discover_models(str(small_mock_model_dir))

        # Loaded model should be preserved
        entry_a_after = pool.get_entry("model-a")
        assert entry_a_after is entry_a  # Same object
        assert entry_a_after.engine is mock_engine
        assert entry_a_after.last_access == 42.0
        assert entry_a_after.estimated_size == original_size
        assert pool._current_model_memory == original_size
        assert pool.model_count == 2

    def test_rediscover_removes_stale_unloaded(self, small_mock_model_dir):
        """Test that unloaded models missing from disk are removed."""
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(small_mock_model_dir))
        assert "model-a" in pool.get_model_ids()
        assert "model-b" in pool.get_model_ids()

        # Delete model-b from disk
        import shutil

        shutil.rmtree(small_mock_model_dir / "model-b")

        # Re-discover
        pool.discover_models(str(small_mock_model_dir))

        assert "model-a" in pool.get_model_ids()
        assert "model-b" not in pool.get_model_ids()
        assert pool.model_count == 1

    def test_rediscover_keeps_loaded_model_missing_from_disk(
        self, small_mock_model_dir
    ):
        """Test that loaded models are kept even if missing from disk."""
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(small_mock_model_dir))

        # Simulate loaded model-b
        entry_b = pool.get_entry("model-b")
        entry_b.engine = MagicMock()
        entry_b.last_access = 99.0

        # Delete model-b from disk
        import shutil

        shutil.rmtree(small_mock_model_dir / "model-b")

        # Re-discover
        pool.discover_models(str(small_mock_model_dir))

        # model-b should still be in entries (loaded in memory)
        assert "model-b" in pool.get_model_ids()
        assert pool.get_entry("model-b").engine is not None
        assert pool.get_entry("model-b").last_access == 99.0

    def test_rediscover_updates_pinned_flag_on_loaded(self, small_mock_model_dir):
        """Test that pinned flag is updated on loaded models during re-discovery."""
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(small_mock_model_dir))

        # Simulate loaded model-a (not pinned)
        entry_a = pool.get_entry("model-a")
        entry_a.engine = MagicMock()
        assert entry_a.is_pinned is False

        # Re-discover with model-a pinned
        pool.discover_models(str(small_mock_model_dir), pinned_models=["model-a"])

        # Pinned flag should be updated, engine preserved
        assert pool.get_entry("model-a").is_pinned is True
        assert pool.get_entry("model-a").engine is not None

        # Re-discover without pinning
        pool.discover_models(str(small_mock_model_dir), pinned_models=[])
        assert pool.get_entry("model-a").is_pinned is False
        assert pool.get_entry("model-a").engine is not None

    def test_rediscover_preserves_loading_entry(self, small_mock_model_dir):
        """Re-discovery must not replace an entry with an in-flight load (#2307)."""
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(small_mock_model_dir))

        # Simulate an in-flight load: entry exists, engine not yet assigned
        entry_a = pool.get_entry("model-a")
        entry_a.is_loading = True

        # Re-discover (simulates a download completing mid-load)
        pool.discover_models(str(small_mock_model_dir), pinned_models=["model-a"])

        entry_a_after = pool.get_entry("model-a")
        assert entry_a_after is entry_a  # Same object
        assert entry_a_after.is_loading is True
        assert entry_a_after.is_pinned is True

    def test_rediscover_keeps_loading_entry_missing_from_disk(
        self, small_mock_model_dir
    ):
        """The stale sweep must not drop an entry whose load is in flight."""
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(small_mock_model_dir))

        entry_b = pool.get_entry("model-b")
        entry_b.is_loading = True

        shutil.rmtree(small_mock_model_dir / "model-b")

        pool.discover_models(str(small_mock_model_dir))

        assert pool.get_entry("model-b") is entry_b

    def test_rediscover_preserves_unloading_entry(self, small_mock_model_dir):
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(small_mock_model_dir))

        entry_a = pool.get_entry("model-a")
        pool._unloading_models["model-a"] = MagicMock()

        pool.discover_models(str(small_mock_model_dir))

        assert pool.get_entry("model-a") is entry_a

    def test_rediscover_keeps_unloading_entry_missing_from_disk(
        self, small_mock_model_dir
    ):
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(small_mock_model_dir))

        entry_b = pool.get_entry("model-b")
        pool._unloading_models["model-b"] = MagicMock()

        shutil.rmtree(small_mock_model_dir / "model-b")

        pool.discover_models(str(small_mock_model_dir))

        assert pool.get_entry("model-b") is entry_b


class TestOrphanedLoadSafetyNet:
    """Tests for the post-load registry consistency check (#2307)."""

    @pytest.mark.asyncio
    async def test_orphaned_engine_released_when_entry_replaced_mid_load(
        self, small_mock_model_dir
    ):
        """An engine loaded into a replaced entry is stopped, not stranded."""
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(small_mock_model_dir))

        mock_engine = MagicMock()
        mock_engine.stop = AsyncMock()

        async def start_and_swap_entry():
            # Simulate the runtime model-directory reload landing at an
            # await point mid-load: entries cleared, then re-discovered
            pool._entries.clear()
            pool.discover_models(str(small_mock_model_dir))

        mock_engine.start = AsyncMock(side_effect=start_and_swap_entry)

        with (
            patch("omlx.engine_pool.BatchedEngine", return_value=mock_engine),
            pytest.raises(ModelLoadingError, match="removed or replaced"),
        ):
            await pool._load_engine("model-a")

        mock_engine.stop.assert_called_once()
        assert pool._current_model_memory == 0
        assert pool.get_entry("model-a").engine is None
        # The replaced entry must be loadable again afterwards
        assert pool.get_entry("model-a").is_loading is False
        assert pool.get_entry("model-a").load_failure_message is None


class TestEnginePoolErrors:
    """Tests for EnginePool error handling."""

    def test_model_not_found_error(self, small_mock_model_dir):
        """Test ModelNotFoundError when model doesn't exist."""
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(small_mock_model_dir))

        with pytest.raises(ModelNotFoundError) as exc_info:
            asyncio.run(pool.get_engine("nonexistent"))

        assert exc_info.value.model_id == "nonexistent"
        assert "model-a" in exc_info.value.available_models

    def test_model_too_large_error(self, small_mock_model_dir):
        """Test ModelTooLargeError when model exceeds memory limit."""
        # Set very small memory limit
        pool = _make_pool(ceiling=100)  # 100 bytes
        pool.discover_models(str(small_mock_model_dir))

        with pytest.raises(ModelTooLargeError) as exc_info:
            asyncio.run(pool.get_engine("model-a"))

        assert exc_info.value.model_id == "model-a"
        assert exc_info.value.ceiling == 100

    def test_text_only_size_admits_force_lm(self, small_mock_model_dir):
        """A VLM checkpoint too large by full size must admit by the
        text-only estimate when force_lm serves it on the text engine, and
        still refuse on the VLM engine (#2385)."""
        pool = _make_pool(ceiling=1500)
        pool.discover_models(str(small_mock_model_dir))
        entry = pool.get_entry("model-a")
        entry.model_type = "vlm"
        entry.engine_type = "vlm"
        entry.estimated_size = 2000
        entry.text_only_size = 1200

        with (
            patch("omlx.engine_pool.mx.get_active_memory", return_value=0),
            patch("omlx.engine_pool.get_phys_footprint", return_value=0),
        ):
            with pytest.raises(ModelTooLargeError):
                asyncio.run(pool.get_engine("model-a"))

            mock_engine = MagicMock()
            mock_engine.start = AsyncMock()
            with patch("omlx.engine_pool.BatchedEngine", return_value=mock_engine):
                asyncio.run(pool.get_engine("model-a", force_lm=True))
            assert pool._entries["model-a"].engine is mock_engine

    def test_text_only_size_admits_override_to_batched(self, small_mock_model_dir):
        """model_type_override flips engine_type to batched before admission;
        the text-only estimate must drive the memory check then too."""
        pool = _make_pool(ceiling=1500)
        pool.discover_models(str(small_mock_model_dir))
        entry = pool.get_entry("model-a")
        entry.model_type = "llm"
        entry.engine_type = "batched"
        entry.estimated_size = 2000
        entry.text_only_size = 1200

        mock_engine = MagicMock()
        mock_engine.start = AsyncMock()
        with (
            patch("omlx.engine_pool.mx.get_active_memory", return_value=0),
            patch("omlx.engine_pool.get_phys_footprint", return_value=0),
            patch("omlx.engine_pool.BatchedEngine", return_value=mock_engine),
        ):
            asyncio.run(pool.get_engine("model-a"))
        assert pool._entries["model-a"].engine is mock_engine

    def test_moe_offload_admits_oversized_moe(self, small_mock_model_dir):
        """An MoE checkpoint over the ceiling must admit by the offload-
        adjusted estimate when expert offload is enabled for the model, and
        still refuse when it is not (#2595 review). The estimator only counts
        containers where all three projections carry weight AND scales — an
        unquantized or partial container wraps nothing — and floors capacity
        at 8 experts, so the fixture is a 32-expert quantized container:
        2400 expert bytes at 25% residency keeps 8 of 32 and saves 1800,
        so the 2000-byte model admits under the 1500 ceiling."""
        from types import SimpleNamespace

        import mlx.core as mx

        experts = {}
        for proj in ("gate_proj", "up_proj", "down_proj"):
            experts[f"model.layers.0.mlp.switch_glu.{proj}.weight"] = mx.zeros(
                (32, 5, 4), dtype=mx.uint8
            )
            experts[f"model.layers.0.mlp.switch_glu.{proj}.scales"] = mx.zeros(
                (32, 5, 1), dtype=mx.uint8
            )
        mx.save_safetensors(
            str(small_mock_model_dir / "model-a" / "model.safetensors"),
            {
                **experts,
                "model.layers.0.attn.q_proj.weight": mx.zeros((20, 20), dtype=mx.uint8),
            },
        )
        pool = _make_pool(ceiling=1500)
        pool.discover_models(str(small_mock_model_dir))
        entry = pool.get_entry("model-a")
        entry.estimated_size = 2000

        with (
            patch("omlx.engine_pool.mx.get_active_memory", return_value=0),
            patch("omlx.engine_pool.get_phys_footprint", return_value=0),
        ):
            with pytest.raises(ModelTooLargeError):
                asyncio.run(pool.get_engine("model-a"))

            pool._settings_manager = SimpleNamespace(
                get_settings=lambda mid: SimpleNamespace(
                    moe_expert_offload_enabled=True,
                    moe_expert_offload_resident_fraction=0.25,
                ),
                get_exposed_profile_runtime_settings=lambda mid: [],
            )
            mock_engine = MagicMock()
            mock_engine.start = AsyncMock()
            with patch("omlx.engine_pool.BatchedEngine", return_value=mock_engine):
                asyncio.run(pool.get_engine("model-a"))
            assert pool._entries["model-a"].engine is mock_engine

    def test_moe_offload_fit_leaves_prompt_reserve(self, small_mock_model_dir):
        """The residency hint is sized by admission arithmetic against the
        prompt line (ceiling x headroom) less other loaded models and the
        prompt reserve. Same fixture as above: size = 75 * capacity - 400
        bytes, capacity floored at 8."""
        experts = {}
        for proj in ("gate_proj", "up_proj", "down_proj"):
            for field, width in (("weight", 4), ("scales", 1)):
                experts[f"model.layers.0.mlp.switch_glu.{proj}.{field}"] = mx.zeros(
                    (32, 5, width), dtype=mx.uint8
                )
        mx.save_safetensors(
            str(small_mock_model_dir / "model-a" / "model.safetensors"), experts
        )
        pool = _make_pool()
        pool.discover_models(str(small_mock_model_dir))
        entry = pool.get_entry("model-a")
        entry.estimated_size = 2000
        settings = ModelSettings()
        assert pool.moe_offload_fit(entry, settings, 2000)["status"] == "unknown"

        pool._process_memory_enforcer = SimpleNamespace(_prefill_headroom_safety=0.9)
        # Line 1800. Budget 1100 = capacity 20 = 64%, since 65% rounds to
        # capacity 21 (1175 bytes). Another loaded model's 75 bytes -> 60%.
        for reserve, others, expected in (
            (700, 0, {"status": "fit", "max_percent": 64, "bytes": 1100}),
            (700, 75, {"status": "fit", "max_percent": 60, "bytes": 1025}),
            (1700, 0, {"status": "no_fit", "max_percent": None, "bytes": 0}),
            (-300, 0, {"status": "resident", "max_percent": None, "bytes": 0}),
        ):
            pool._current_model_memory = others
            with patch("omlx.engine_pool._MOE_OFFLOAD_PROMPT_RESERVE", reserve):
                fit = pool.moe_offload_fit(entry, settings, 2000)
                # A loaded entry carries its offload-adjusted runtime size.
                entry.engine = MagicMock()
                entry.runtime_estimated_size = 500
                pool._current_model_memory = others + 500
                assert pool.moe_offload_fit(entry, settings, 2000) == fit
                entry.engine = entry.runtime_estimated_size = None
            assert fit == {**expected, "reserve_bytes": reserve}
        assert settings.moe_expert_offload_enabled is False

    def test_moe_offload_fit_prefers_resident_table(self, tmp_path):
        """A Qwen4 PLE table the load forces to mmap shrinks larger percents.
        The hint keeps the table where the settings put it when that fits,
        and falls back to the forced mmap only when nothing else does."""
        entry = EngineEntry(
            model_id="qwen4",
            model_path=str(tmp_path),
            model_type="vlm",
            engine_type="vlm",
            config_model_type="qwen4_exp",
            estimated_size=2700,
        )
        pool = _make_pool()
        pool._process_memory_enforcer = SimpleNamespace(_prefill_headroom_safety=0.9)

        def status(entry, p, *, ceiling=None, log_decision=True):
            pct = round(p.moe_expert_offload_resident_fraction * 100)
            if not p.moe_expert_offload_enabled:
                pct = 100
            resident, mmap = 1700 + 10 * pct, 200 + 10 * pct
            forced = resident > 1800 >= mmap
            return p.qwen4_ple_ssd_offload or forced, forced, (resident, mmap)

        def size(entry, p, **_):
            enabled, _, (resident, mmap) = status(entry, p)
            return mmap if enabled else resident

        # Line 1800; the table is forced above 10%.
        with (
            patch.object(pool, "_qwen4_ple_offload_status", status),
            patch.object(pool, "_entry_runtime_resident_size", size),
        ):
            for reserve, requested, expected in (
                (0, False, (10, 1800)),
                (300, False, (95, 1150)),
                (1700, False, (None, 0)),
                (700, True, (90, 1100)),
            ):
                settings = ModelSettings(qwen4_ple_ssd_offload=requested)
                with patch("omlx.engine_pool._MOE_OFFLOAD_PROMPT_RESERVE", reserve):
                    fit = pool.moe_offload_fit(entry, settings, 2000)
                assert (fit["max_percent"], fit["bytes"]) == expected

    def test_missing_model_path_removes_unloaded_entry(self, small_mock_model_dir):
        """A deleted model directory is removed and reported as not found."""
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(small_mock_model_dir))

        shutil.rmtree(small_mock_model_dir / "model-a")

        with pytest.raises(ModelNotFoundError) as exc_info:
            asyncio.run(pool.get_engine("model-a"))

        assert exc_info.value.model_id == "model-a"
        assert pool.get_entry("model-a") is None


class TestEnginePoolStatus:
    """Tests for EnginePool status reporting."""

    def test_get_status(self, small_mock_model_dir):
        """Test get_status returns correct information."""
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(small_mock_model_dir), pinned_models=["model-a"])

        status = pool.get_status()

        assert status["final_ceiling"] == 10 * 1024**3
        assert status["current_model_memory"] == 0
        assert status["model_count"] == 2
        assert status["loaded_count"] == 0
        assert len(status["models"]) == 2

        # Check model details
        model_ids = {m["id"] for m in status["models"]}
        assert model_ids == {"model-a", "model-b"}

        # Check pinned status
        model_a_status = next(m for m in status["models"] if m["id"] == "model-a")
        assert model_a_status["pinned"] is True
        assert model_a_status["loaded"] is False

    def test_get_model_ids(self, small_mock_model_dir):
        """Test get_model_ids returns all model IDs."""
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(small_mock_model_dir))

        ids = pool.get_model_ids()
        assert set(ids) == {"model-a", "model-b"}

    def test_get_loaded_model_ids_empty(self, small_mock_model_dir):
        """Test get_loaded_model_ids when no models loaded."""
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(small_mock_model_dir))

        assert pool.get_loaded_model_ids() == []


class TestEngineEntry:
    """Tests for EngineEntry dataclass."""

    def test_entry_defaults(self):
        """Test EngineEntry default values."""
        entry = EngineEntry(
            model_id="test",
            model_path="/path/to/model",
            model_type="llm",
            engine_type="batched",
            estimated_size=1000,
        )

        assert entry.engine is None
        assert entry.last_access == 0.0
        assert entry.is_loading is False
        assert entry.is_pinned is False

    def test_entry_with_values(self):
        """Test EngineEntry with custom values."""
        entry = EngineEntry(
            model_id="test",
            model_path="/path/to/model",
            model_type="embedding",
            engine_type="embedding",
            estimated_size=2000,
            is_pinned=True,
        )

        assert entry.model_type == "embedding"
        assert entry.engine_type == "embedding"
        assert entry.is_pinned is True


class TestQwenCpuShareMemoryEstimate:
    @staticmethod
    def _write_config(path):
        path.mkdir()
        (path / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "qwen3_5",
                    "text_config": {
                        "model_type": "qwen3_5_text",
                        "hidden_size": 256,
                        "intermediate_size": 512,
                        "num_hidden_layers": 4,
                        "layer_types": [
                            "linear_attention",
                            "full_attention",
                            "linear_attention",
                            "linear_attention",
                        ],
                        "linear_num_key_heads": 1,
                        "linear_key_head_dim": 64,
                        "linear_num_value_heads": 2,
                        "linear_value_head_dim": 64,
                    },
                }
            )
        )

    def test_estimate_covers_gate_down_suffix_and_gdn_materialization(self, tmp_path):
        from omlx.model_settings import ModelSettings

        model = tmp_path / "qwen"
        self._write_config(model)
        settings = ModelSettings(
            qwen35_ane_prefill_enabled=True,
            qwen35_ane_prefill_max_layers=3,
            qwen35_ane_prefill_gdn=True,
            qwen35_ane_prefill_gdn_max_layers=2,
            qwen35_ane_prefill_cpu_enabled=True,
            qwen35_ane_prefill_cpu_fraction=0.25,
            qwen35_ane_prefill_cpu_down_fraction=0.25,
            qwen35_ane_prefill_cpu_gdn_fraction=0.25,
        )

        estimated = _qwen35_cpu_share_estimated_bytes(str(model), settings)

        gate = 3 * 2 * 128 * 256 * 2
        down = int(3 * ((64 * 512 * 2) + (192 * 512 * 1.0625)))
        gdn = 2 * 64 * 256 * 2
        assert estimated == int((gate + down + gdn) * 1.5)

    def test_runtime_estimate_feeds_resident_memory_accounting(self, tmp_path):
        from omlx.model_settings import ModelSettings

        model = tmp_path / "qwen"
        self._write_config(model)
        settings = ModelSettings(
            qwen35_ane_prefill_enabled=True,
            qwen35_ane_prefill_cpu_enabled=True,
            qwen35_ane_prefill_cpu_fraction=0.25,
        )
        entry = EngineEntry(
            model_id="qwen",
            model_path=str(model),
            model_type="llm",
            engine_type="batched",
            estimated_size=1000,
        )
        pool = _make_pool()

        projected = pool._entry_runtime_resident_size(entry, settings)
        extra = _qwen35_cpu_share_estimated_bytes(str(model), settings)

        assert extra is not None and extra > 0
        assert projected == entry.estimated_size + extra

    @pytest.mark.asyncio
    async def test_cpu_share_projection_participates_in_preload_admission(
        self, tmp_path
    ):
        from omlx.model_settings import ModelSettings

        model = tmp_path / "qwen"
        self._write_config(model)
        settings = ModelSettings(
            qwen35_ane_prefill_enabled=True,
            qwen35_ane_prefill_cpu_enabled=True,
            qwen35_ane_prefill_cpu_down_fraction=0.25,
        )
        pool = _make_pool(ceiling=100_000)
        pool._entries["qwen"] = EngineEntry(
            model_id="qwen",
            model_path=str(model),
            model_type="llm",
            engine_type="batched",
            estimated_size=1000,
        )

        with (
            patch("omlx.engine_pool.get_phys_footprint", return_value=0),
            patch("omlx.engine_pool.mx.get_active_memory", return_value=0),
            pytest.raises(ModelTooLargeError) as exc_info,
        ):
            await pool.get_engine("qwen", runtime_settings=settings)

        assert exc_info.value.model_size > 100_000

    def test_enabled_cpu_share_fails_closed_when_geometry_is_unreadable(self, tmp_path):
        from omlx.model_settings import ModelSettings

        model = tmp_path / "qwen"
        model.mkdir()
        (model / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}))
        settings = ModelSettings(
            qwen35_ane_prefill_enabled=True,
            qwen35_ane_prefill_cpu_enabled=True,
        )
        entry = EngineEntry(
            model_id="qwen",
            model_path=str(model),
            model_type="llm",
            engine_type="batched",
            estimated_size=1000,
        )
        pool = _make_pool()

        assert pool._entry_runtime_resident_size(entry, settings) == 2000

    @pytest.mark.parametrize("family", ["mistral_large5", "muse_glimmer"])
    def test_skipped_vision_encoder_is_not_charged(self, family):
        entry = EngineEntry(
            model_id="ml5",
            model_path="/tmp/ml5",
            model_type="vlm",
            engine_type="vlm",
            estimated_size=1000,
            text_only_size=700,
            config_model_type=family,
        )
        pool = _make_pool()
        skip = ModelSettings(skip_vision_encoder=True)

        assert pool._entry_runtime_resident_size(entry, ModelSettings()) == 1000
        assert pool._entry_runtime_resident_size(entry, skip) == 700

    def test_mistral5_packed_experts_are_not_charged(self, monkeypatch):
        entry = EngineEntry(
            model_id="ml5",
            model_path="/tmp/ml5",
            model_type="vlm",
            engine_type="vlm",
            estimated_size=1000,
            text_only_size=700,
            config_model_type="mistral_large5",
        )
        pool = _make_pool()
        monkeypatch.setattr(
            engine_pool_module, "compaction_saving_bytes", lambda path: 250
        )
        monkeypatch.setattr(engine_pool_module, "is_nax_available", lambda: True)
        text_only = ModelSettings(skip_vision_encoder=True)
        offload = ModelSettings(moe_expert_offload_enabled=True)

        assert pool._entry_runtime_resident_size(entry, None) == 750
        assert pool._entry_runtime_resident_size(entry, text_only) == 450
        assert pool._entry_runtime_resident_size(entry, offload) == 1000

        monkeypatch.setattr(engine_pool_module, "is_nax_available", lambda: False)
        assert pool._entry_runtime_resident_size(entry, None) == 1000

    @pytest.mark.parametrize("config_model_type", ["qwen4_exp", "qwen4_moe"])
    def test_qwen4_ple_offload_reduces_resident_projection(
        self, tmp_path, config_model_type
    ):
        from omlx.model_settings import ModelSettings
        from omlx.patches.mlx_vlm_qwen4_exp_compat.residency import (
            Qwen4ExpResidencyEstimate,
        )

        model = tmp_path / "qwen4"
        model.mkdir()
        settings = ModelSettings(qwen4_ple_ssd_offload=False)
        entry = EngineEntry(
            model_id="qwen4",
            model_path=str(model),
            model_type="vlm",
            engine_type="vlm",
            config_model_type=config_model_type,
            estimated_size=1000,
        )
        estimate = Qwen4ExpResidencyEstimate(
            supported=True,
            checkpoint_bytes=950,
            ple_bytes=550,
            resident_bytes=1000,
            mmap_bytes=400,
        )
        pool = _make_pool(ceiling=500)
        pool._entries[entry.model_id] = entry

        with patch(
            "omlx.patches.mlx_vlm_qwen4_exp_compat.residency."
            "qwen4_exp_residency_estimate",
            return_value=estimate,
        ):
            projected = pool._entry_runtime_resident_size(entry, settings)
            effective = pool._effective_qwen4_model_settings(entry, settings)
            signature = dict(pool._engine_runtime_signature("qwen4", settings))

        assert projected == 400
        assert settings.qwen4_ple_ssd_offload is False
        assert effective.qwen4_ple_ssd_offload is True
        assert signature["qwen4_ple_ssd_offload"] == "True"

    @pytest.mark.asyncio
    async def test_qwen4_forced_offload_logs_again_on_load(self, tmp_path, caplog):
        model = tmp_path / "qwen4"
        model.mkdir()
        entry = EngineEntry(
            model_id="qwen4",
            model_path=str(model),
            model_type="llm",
            engine_type="batched",
            config_model_type="qwen4_exp",
            estimated_size=400,
        )
        estimate = Qwen4ExpResidencyEstimate(
            supported=True,
            checkpoint_bytes=950,
            ple_bytes=550,
            resident_bytes=1000,
            mmap_bytes=400,
        )
        pool = _make_pool(ceiling=10 * 1024**3)
        pool._get_residency_ceiling = lambda: 500
        pool._entries[entry.model_id] = entry
        engine = MagicMock()
        engine.start = AsyncMock()

        with (
            patch(
                "omlx.patches.mlx_vlm_qwen4_exp_compat.residency."
                "qwen4_exp_residency_estimate",
                return_value=estimate,
            ),
            patch("omlx.engine_pool.BatchedEngine", return_value=engine),
            caplog.at_level(logging.WARNING, logger="omlx.engine_pool"),
        ):
            pool._qwen4_ple_offload_status(entry, None)
            await pool._load_engine("qwen4")

        assert entry.engine is engine
        assert (
            sum("Qwen4-Exp PLE forced" in r.getMessage() for r in caplog.records) == 2
        )

    def test_forced_offload_warning_dedup_is_scoped_per_caller(
        self, tmp_path, caplog
    ):
        """Admission (live ceiling) and residency (stable ceiling) can disagree.
        Each scope warns once per real change, not once per retry pass."""
        model = tmp_path / "qwen4"
        model.mkdir()
        entry = EngineEntry(
            model_id="qwen4",
            model_path=str(model),
            model_type="llm",
            engine_type="batched",
            config_model_type="qwen4_exp",
            estimated_size=400,
        )
        estimate = Qwen4ExpResidencyEstimate(
            supported=True,
            checkpoint_bytes=950,
            ple_bytes=550,
            resident_bytes=1000,
            mmap_bytes=400,
        )
        pool = _make_pool(ceiling=10 * 1024**3)
        pool._entries[entry.model_id] = entry

        def count():
            return sum("Qwen4-Exp PLE forced" in r.getMessage() for r in caplog.records)

        with (
            patch(
                "omlx.patches.mlx_vlm_qwen4_exp_compat.residency."
                "qwen4_exp_residency_estimate",
                return_value=estimate,
            ),
            caplog.at_level(logging.WARNING, logger="omlx.engine_pool"),
        ):
            # Admission sees a small live ceiling (forced), residency a big one.
            for _ in range(5):
                pool._qwen4_ple_offload_status(
                    entry, None, ceiling=500, log_scope="admission"
                )
                pool._qwen4_ple_offload_status(entry, None, ceiling=10**6)
            assert count() == 1
            # Admission state really changes: not forced, then forced again.
            pool._qwen4_ple_offload_status(
                entry, None, ceiling=10**6, log_scope="admission"
            )
            pool._qwen4_ple_offload_status(
                entry, None, ceiling=500, log_scope="admission"
            )
            assert count() == 2

    def test_glm5_next_offload_admission_threads_mtp_resident(self, tmp_path):
        # glm5_next Lightning MTP + expert offload: the admission estimate
        # must be told the draft head stays resident, or it discounts the
        # head's expert slab the adapter refuses to offload and the load
        # OOMs.
        from omlx.model_settings import ModelSettings

        model = tmp_path / "glm"
        model.mkdir()
        settings = ModelSettings(
            moe_expert_offload_enabled=True,
            moe_expert_offload_resident_fraction=0.8,
            mtp_enabled=True,
        )
        entry = EngineEntry(
            model_id="glm",
            model_path=str(model),
            model_type="vlm",
            engine_type="vlm",
            config_model_type="glm5_next",
            estimated_size=1000,
        )
        pool = _make_pool()
        seen = []

        def fake_estimate(path, full, fraction, *, mtp_resident=False):
            seen.append(mtp_resident)
            return full - 100

        with patch(
            "omlx.patches.moe_expert_offload.estimate_offload_admission_bytes",
            side_effect=fake_estimate,
        ):
            projected = pool._entry_runtime_resident_size(
                entry, settings, base_size=1000
            )

        assert seen == [True]
        extra = _qwen35_cpu_share_estimated_bytes(str(model), settings)
        assert projected == 900 + (extra if extra is not None else 1000)

    @pytest.mark.asyncio
    async def test_qwen4_live_admission_keeps_viable_mmap_fallback(self, tmp_path):
        """Real pressure may select mmap without making that override sticky."""
        from omlx.model_settings import ModelSettings
        from omlx.patches.mlx_vlm_qwen4_exp_compat.residency import (
            Qwen4ExpResidencyEstimate,
        )

        model = tmp_path / "qwen4"
        model.mkdir()
        (model / "config.json").write_text(json.dumps({"model_type": "qwen4_exp"}))
        settings = ModelSettings(qwen4_ple_ssd_offload=False)
        entry = EngineEntry(
            model_id="qwen4",
            model_path=str(model),
            model_type="llm",
            engine_type="batched",
            config_model_type="qwen4_exp",
            estimated_size=1000,
        )
        estimate = Qwen4ExpResidencyEstimate(
            supported=True,
            checkpoint_bytes=950,
            ple_bytes=550,
            resident_bytes=1000,
            mmap_bytes=400,
        )
        pool = _make_pool(ceiling=500)
        pool._get_admission_soft_target = lambda: 500
        pool._get_residency_ceiling = lambda: 1000
        pool._entries[entry.model_id] = entry
        mock_engine = MagicMock()
        mock_engine.start = AsyncMock()

        with (
            patch("omlx.engine_pool.BatchedEngine", return_value=mock_engine) as cls,
            patch("omlx.engine_pool.get_phys_footprint", return_value=0),
            patch("omlx.engine_pool.mx.get_active_memory", return_value=0),
            patch(
                "omlx.patches.mlx_vlm_qwen4_exp_compat.residency."
                "qwen4_exp_residency_estimate",
                return_value=estimate,
            ),
        ):
            loaded = await pool.get_engine("qwen4", runtime_settings=settings)
            reused = await pool.get_engine("qwen4", runtime_settings=settings)

        assert loaded is mock_engine
        assert reused is mock_engine
        cls.assert_called_once()
        effective = cls.call_args.kwargs["model_settings"]
        assert effective.qwen4_ple_ssd_offload is True
        assert settings.qwen4_ple_ssd_offload is False
        assert entry.runtime_estimated_size == 400
        signature = dict(entry.runtime_settings_signature or ())
        assert signature["qwen4_ple_ssd_offload"] == "False"

    def test_v41_ple_offload_reduces_resident_projection(self, tmp_path):
        from omlx.model_settings import ModelSettings
        from omlx.patches.deepseek_v41.residency import (
            EngramResidencyEstimate,
        )

        model = tmp_path / "v41"
        model.mkdir()
        settings = ModelSettings(deepseek_v41_engram_ssd_offload=False)
        entry = EngineEntry(
            model_id="v41",
            model_path=str(model),
            model_type="vlm",
            engine_type="vlm",
            config_model_type="deepseek_v41",
            estimated_size=1000,
        )
        estimate = EngramResidencyEstimate(
            supported=True,
            engram_bytes=550,
            resident_bytes=1000,
            mmap_bytes=400,
        )
        pool = _make_pool(ceiling=500)
        pool._entries[entry.model_id] = entry

        with patch(
            "omlx.patches.deepseek_v41.residency." "deepseek_v41_residency_estimate",
            return_value=estimate,
        ):
            projected = pool._entry_runtime_resident_size(entry, settings)
            effective = pool._effective_deepseek_v41_model_settings(entry, settings)
            signature = dict(pool._engine_runtime_signature("v41", settings))

        assert projected == 400
        assert settings.deepseek_v41_engram_ssd_offload is False
        assert effective.deepseek_v41_engram_ssd_offload is True
        assert signature["deepseek_v41_engram_ssd_offload"] == "True"

    def test_v41_ced_setting_changes_engine_signature(self, tmp_path):
        from omlx.model_settings import ModelSettings

        pool = _make_pool(ceiling=500)
        entry = EngineEntry(
            model_id="v41", model_path=str(tmp_path), model_type="vlm",
            engine_type="vlm", config_model_type="deepseek_v41", estimated_size=100,
        )
        pool._entries[entry.model_id] = entry
        settings = ModelSettings()
        # Unset means on.
        on = pool._engine_runtime_signature("v41", settings)
        assert dict(on)["deepseek_v41_ced_prefill_enabled"] == "True"
        settings.deepseek_v41_ced_prefill_enabled = False
        off = pool._engine_runtime_signature("v41", settings)
        assert off != on
        settings.deepseek_v41_ced_prefill_enabled = True
        assert pool._engine_runtime_signature("v41", settings) == on

    def test_activation_fp16_setting_changes_engine_signature(self, tmp_path):
        from omlx.model_settings import ModelSettings

        pool = _make_pool(ceiling=500)
        entry = EngineEntry(
            model_id="m", model_path=str(tmp_path), model_type="llm",
            engine_type="batched", estimated_size=100,
        )
        pool._entries[entry.model_id] = entry
        settings = ModelSettings()
        off = pool._engine_runtime_signature("m", settings)
        settings.activation_fp16_enabled = True
        on = pool._engine_runtime_signature("m", settings)
        assert off != on
        assert dict(on)["activation_fp16_enabled"] == "True"

    @pytest.mark.asyncio
    async def test_v41_live_admission_keeps_viable_mmap_fallback(self, tmp_path):
        """Real pressure may select mmap without making that override sticky."""
        from omlx.model_settings import ModelSettings
        from omlx.patches.deepseek_v41.residency import (
            EngramResidencyEstimate,
        )

        model = tmp_path / "v41"
        model.mkdir()
        (model / "config.json").write_text(json.dumps({"model_type": "deepseek_v41"}))
        settings = ModelSettings(deepseek_v41_engram_ssd_offload=False)
        entry = EngineEntry(
            model_id="v41",
            model_path=str(model),
            model_type="vlm",
            engine_type="vlm",
            config_model_type="deepseek_v41",
            estimated_size=1000,
        )
        estimate = EngramResidencyEstimate(
            supported=True,
            engram_bytes=550,
            resident_bytes=1000,
            mmap_bytes=400,
        )
        pool = _make_pool(ceiling=500)
        pool._get_admission_soft_target = lambda: 500
        pool._get_residency_ceiling = lambda: 1000
        pool._entries[entry.model_id] = entry
        mock_engine = MagicMock()
        mock_engine.start = AsyncMock()

        with (
            patch("omlx.engine_pool.VLMBatchedEngine", return_value=mock_engine) as cls,
            patch("omlx.engine_pool.get_phys_footprint", return_value=0),
            patch("omlx.engine_pool.mx.get_active_memory", return_value=0),
            patch(
                "omlx.patches.deepseek_v41.residency."
                "deepseek_v41_residency_estimate",
                return_value=estimate,
            ),
        ):
            loaded = await pool.get_engine("v41", runtime_settings=settings)
            reused = await pool.get_engine("v41", runtime_settings=settings)

        assert loaded is mock_engine
        assert reused is mock_engine
        cls.assert_called_once()
        effective = cls.call_args.kwargs["model_settings"]
        assert effective.deepseek_v41_engram_ssd_offload is True
        assert settings.deepseek_v41_engram_ssd_offload is False
        assert entry.runtime_estimated_size == 400
        signature = dict(entry.runtime_settings_signature or ())
        assert signature["deepseek_v41_engram_ssd_offload"] == "False"


class TestApplySettingsOverrides:
    """Tests for apply_settings_overrides method."""

    def test_override_changes_model_type(self, small_mock_model_dir):
        """Test that model_type_override changes entry model_type and engine_type."""
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(small_mock_model_dir))

        # Verify auto-detected types
        assert pool.get_entry("model-a").model_type == "llm"
        assert pool.get_entry("model-a").engine_type == "batched"

        # Mock settings manager
        from omlx.model_settings import ModelSettings

        settings_manager = MagicMock()
        settings_manager.get_settings.side_effect = lambda mid: (
            ModelSettings(model_type_override="vlm")
            if mid == "model-a"
            else ModelSettings()
        )

        pool.apply_settings_overrides(settings_manager)

        # model-a should be overridden to vlm
        assert pool.get_entry("model-a").model_type == "vlm"
        assert pool.get_entry("model-a").engine_type == "vlm"

        # model-b should remain unchanged (no override)
        assert pool.get_entry("model-b").model_type == "llm"
        assert pool.get_entry("model-b").engine_type == "batched"

    def test_decision_override_selects_decision_engine(self, small_mock_model_dir):
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(small_mock_model_dir))

        from omlx.model_settings import ModelSettings

        settings_manager = MagicMock()
        settings_manager.get_settings.return_value = ModelSettings(
            model_type_override="decision"
        )
        pool.apply_settings_overrides(settings_manager)

        assert pool.get_entry("model-a").model_type == "decision"
        assert pool.get_entry("model-a").engine_type == "decision"

    def test_no_override_leaves_entry_unchanged(self, small_mock_model_dir):
        """Test that None override doesn't change entry types."""
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(small_mock_model_dir))

        from omlx.model_settings import ModelSettings

        settings_manager = MagicMock()
        settings_manager.get_settings.return_value = ModelSettings()

        pool.apply_settings_overrides(settings_manager)

        assert pool.get_entry("model-a").model_type == "llm"
        assert pool.get_entry("model-a").engine_type == "batched"

    def test_new_models_get_recommended_sampling(self, tmp_path):
        models = tmp_path / "models"
        for name, model_type, generation in (
            (
                "plain",
                "llama",
                {"do_sample": False, "temperature": 0.6, "top_p": 0.9, "top_k": -1},
            ),
            ("family", "qwen3", None),
            ("custom", "llama", {"temperature": 0.3}),
            ("bare", "llama", None),
        ):
            path = models / name
            path.mkdir(parents=True)
            (path / "config.json").write_text(json.dumps({"model_type": model_type}))
            (path / "model.safetensors").write_bytes(b"0" * 1024)
            if generation is not None:
                (path / "generation_config.json").write_text(json.dumps(generation))
        manager = ModelSettingsManager(tmp_path / "settings")
        manager.set_settings("custom", ModelSettings(model_alias="mine"))
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(models))

        pool.apply_settings_overrides(manager)

        # do_sample is ignored and top_k -1 means disabled.
        assert manager.get_settings("plain").to_dict() == (
            ModelSettings(temperature=0.6, top_p=0.9, top_k=0).to_dict()
        )
        assert manager.get_settings("family").to_dict() == (
            ModelSettings(top_k=20, top_p=0.95).to_dict()
        )
        assert manager.get_settings("custom").temperature is None
        assert not manager.has_settings("bare")

        # A value the user clears stays cleared on the next discovery.
        manager.set_settings("plain", ModelSettings())
        pool.apply_settings_overrides(manager)
        assert manager.get_settings("plain").temperature is None
        reloaded = ModelSettingsManager(tmp_path / "settings")
        assert reloaded.get_settings("family").top_k == 20

    def test_new_lightning_mtp_checkpoints_start_with_mtp_on(self, tmp_path):
        models = tmp_path / "models"
        config = {"model_type": "qwen3_5", "text_config": {"mtp_num_hidden_layers": 1}}
        builds = (("mtp", True), ("stripped", False), ("saved", True))
        for name, has_mtp_weights in builds:
            path = models / name
            path.mkdir(parents=True)
            (path / "config.json").write_text(json.dumps(config))
            (path / "model.safetensors").write_bytes(b"0" * 1024)
            weight_map = {
                "language_model.model.embed_tokens.weight": "model.safetensors"
            }
            if has_mtp_weights:
                weight_map["language_model.mtp.fc.weight"] = "model.safetensors"
            (path / "model.safetensors.index.json").write_text(
                json.dumps({"metadata": {}, "weight_map": weight_map})
            )
        manager = ModelSettingsManager(tmp_path / "settings")
        manager.set_settings("saved", ModelSettings(model_alias="mine"))
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(models))

        pool.apply_settings_overrides(manager)

        assert manager.get_settings("mtp").mtp_enabled is True
        # Config heads without MTP tensors cannot run Lightning MTP.
        assert not manager.get_settings("stripped").mtp_enabled
        # Saved settings are the user's; discovery does not touch them.
        assert not manager.get_settings("saved").mtp_enabled

    def test_recommended_sampling_keeps_ocr_defaults(self, tmp_path):
        (tmp_path / "generation_config.json").write_text(
            json.dumps({"temperature": 0.7, "top_p": 0.8})
        )
        entry = EngineEntry(
            model_id="ocr",
            model_path=str(tmp_path),
            model_type="vlm",
            engine_type="vlm",
            estimated_size=0,
            config_model_type="glm_ocr",
        )

        assert EnginePool.recommended_sampling_settings(entry) == {
            "temperature": 0.0,
            "top_p": 0.8,
            "repetition_penalty": 1.1,
        }
        entry.config_model_type = "diffusion_gemma"
        assert EnginePool.recommended_sampling_settings(entry) == {"temperature": 0.7}
        entry.model_type = "embedding"
        assert EnginePool.recommended_sampling_settings(entry) == {}


class TestVLMFallback:
    """Tests for VLM-to-LLM fallback during engine loading."""

    @pytest.mark.asyncio
    async def test_vlm_fallback_to_llm_on_start_failure(self, small_mock_model_dir):
        """Test that VLM loading failure falls back to LLM BatchedEngine."""
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(small_mock_model_dir))

        # Force model-a to be VLM type
        entry = pool.get_entry("model-a")
        entry.model_type = "vlm"
        entry.engine_type = "vlm"

        # VLM engine that fails on start
        mock_vlm_engine = MagicMock()
        mock_vlm_engine.start = AsyncMock(
            side_effect=Exception("Missing vision_tower parameters")
        )
        mock_vlm_engine.stop = AsyncMock()

        # Batched engine that succeeds
        mock_batched_engine = MagicMock()
        mock_batched_engine.start = AsyncMock()

        with (
            patch("omlx.engine_pool.VLMBatchedEngine", return_value=mock_vlm_engine),
            patch("omlx.engine_pool.BatchedEngine", return_value=mock_batched_engine),
        ):
            await pool._load_engine("model-a")

        # Should have fallen back to LLM
        assert entry.model_type == "llm"
        assert entry.engine_type == "batched"
        assert entry.engine is mock_batched_engine

    @pytest.mark.asyncio
    async def test_cluster_deployment_runs_a_vlm_checkpoint_distributed(
        self, small_mock_model_dir
    ):
        """A coordinator holding a VLM checkpoint serves it through its ranks."""
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(small_mock_model_dir))
        entry = pool.get_entry("model-a")
        entry.model_type = entry.engine_type = "vlm"
        deployment = _deployment(entry.model_path)
        pool._cluster_registry = SimpleNamespace(get_for_model=lambda _: deployment)
        distributed = MagicMock()
        distributed.start = AsyncMock()

        with (
            patch(
                "omlx.engine.distributed.DistributedBatchedEngine",
                return_value=distributed,
            ) as cls,
            patch("omlx.engine_pool.VLMBatchedEngine") as local,
        ):
            await pool._load_engine("model-a")

        assert entry.engine is distributed
        assert cls.call_args.kwargs["vision_checkpoint"] is True
        local.assert_not_called()

    @pytest.mark.asyncio
    async def test_non_vlm_failure_still_raises(self, small_mock_model_dir):
        """Test that non-VLM engine failures propagate normally."""
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(small_mock_model_dir))

        entry = pool.get_entry("model-a")
        assert entry.engine_type == "batched"  # LLM, not VLM

        mock_engine = MagicMock()
        mock_engine.start = AsyncMock(side_effect=Exception("Load failed"))

        with (
            patch("omlx.engine_pool.BatchedEngine", return_value=mock_engine),
            pytest.raises(Exception, match="Load failed"),
        ):
            await pool._load_engine("model-a")

    @pytest.mark.asyncio
    async def test_force_lm_fallback_to_vlm_on_start_failure(
        self, small_mock_model_dir
    ):
        """Test that force_lm failure for VLM model falls back to VLMBatchedEngine."""
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(small_mock_model_dir))

        # Force model-a to be VLM type
        entry = pool.get_entry("model-a")
        entry.model_type = "vlm"
        entry.engine_type = "vlm"

        # BatchedEngine (force_lm) fails on start
        mock_batched_engine = MagicMock()
        mock_batched_engine.start = AsyncMock(
            side_effect=TypeError(
                "ModelArgs.__init__() missing 1 required positional argument: "
                "'tie_word_embeddings'"
            )
        )
        mock_batched_engine.stop = AsyncMock()

        # VLMBatchedEngine succeeds
        mock_vlm_engine = MagicMock()
        mock_vlm_engine.start = AsyncMock()

        with (
            patch("omlx.engine_pool.BatchedEngine", return_value=mock_batched_engine),
            patch("omlx.engine_pool.VLMBatchedEngine", return_value=mock_vlm_engine),
        ):
            await pool._load_engine("model-a", force_lm=True)

        # Should have fallen back to VLM
        assert entry.model_type == "vlm"
        assert entry.engine_type == "vlm"
        assert entry.engine is mock_vlm_engine

    @pytest.mark.asyncio
    async def test_force_lm_no_fallback_for_non_vlm(self, small_mock_model_dir):
        """Test that force_lm failure for non-VLM model still raises."""
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(small_mock_model_dir))

        entry = pool.get_entry("model-a")
        assert entry.engine_type == "batched"  # LLM, not VLM

        mock_engine = MagicMock()
        mock_engine.start = AsyncMock(side_effect=Exception("Load failed"))

        with (
            patch("omlx.engine_pool.BatchedEngine", return_value=mock_engine),
            pytest.raises(Exception, match="Load failed"),
        ):
            await pool._load_engine("model-a", force_lm=True)

    @pytest.mark.asyncio
    async def test_force_lm_keeps_vlm_engine_for_vlm_native_text_model(
        self, small_mock_model_dir
    ):
        """glm5_next has no mlx-lm class: force_lm loads the VLM engine directly
        and never unloads a resident VLM engine to retry the LM load (#3959)."""
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(small_mock_model_dir))
        entry = pool.get_entry("model-a")
        entry.model_type = "vlm"
        entry.engine_type = "vlm"
        entry.config_model_type = "glm5_next"

        mock_vlm_engine = MagicMock()
        mock_vlm_engine.start = AsyncMock()
        with (
            patch("omlx.engine_pool.VLMBatchedEngine", return_value=mock_vlm_engine),
            patch("omlx.engine_pool.BatchedEngine") as batched_cls,
        ):
            assert await pool.get_engine("model-a", force_lm=True) is mock_vlm_engine
        batched_cls.assert_not_called()

        resident = MagicMock(spec=VLMBatchedEngine)
        resident.tokenizer = MagicMock()
        entry.engine = resident
        pool._unload_engine = AsyncMock()
        assert pool._force_lm_replaces_engine("model-a") is False
        assert await pool.get_engine("model-a", force_lm=True) is resident
        pool._unload_engine.assert_not_awaited()

        entry.config_model_type = "qwen3_vl"
        assert pool._force_lm_replaces_engine("model-a") is True

    @pytest.mark.asyncio
    async def test_vlm_native_text_model_skips_llm_fallback(self, small_mock_model_dir):
        """A glm5_next VLM start failure surfaces as-is instead of an LLM
        fallback error that can never succeed (#3956)."""
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(small_mock_model_dir))
        entry = pool.get_entry("model-a")
        entry.model_type = "vlm"
        entry.engine_type = "vlm"
        entry.config_model_type = "glm5_next"

        mock_vlm_engine = MagicMock()
        mock_vlm_engine.start = AsyncMock(side_effect=RuntimeError("bad expert table"))
        with (
            patch("omlx.engine_pool.VLMBatchedEngine", return_value=mock_vlm_engine),
            patch("omlx.engine_pool.BatchedEngine") as batched_cls,
            pytest.raises(ModelUnavailableError) as excinfo,
        ):
            await pool._load_engine("model-a")

        batched_cls.assert_not_called()
        assert "bad expert table" in str(excinfo.value)
        assert "LLM fallback" not in str(excinfo.value)

    @pytest.mark.asyncio
    async def test_vlm_fallback_to_llm_both_fail_surfaces_both_errors(
        self, small_mock_model_dir
    ):
        """When VLM start fails AND the LLM fallback also fails, the raised
        unavailable error should embed both messages and preserve the original
        fallback RuntimeError in the cause chain (PR #1283)."""
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(small_mock_model_dir))

        entry = pool.get_entry("model-a")
        entry.model_type = "vlm"
        entry.engine_type = "vlm"

        mock_vlm_engine = MagicMock()
        mock_vlm_engine.start = AsyncMock(
            side_effect=Exception("Missing vision_tower parameters")
        )
        mock_vlm_engine.stop = AsyncMock()

        mock_batched_engine = MagicMock()
        mock_batched_engine.start = AsyncMock(
            side_effect=Exception("Model type lfm2_vl not supported")
        )

        with (
            patch("omlx.engine_pool.VLMBatchedEngine", return_value=mock_vlm_engine),
            patch("omlx.engine_pool.BatchedEngine", return_value=mock_batched_engine),
            pytest.raises(ModelUnavailableError) as excinfo,
        ):
            await pool._load_engine("model-a")

        msg = str(excinfo.value)
        assert "VLM load failed" in msg
        assert "Missing vision_tower parameters" in msg
        assert "LLM fallback also failed" in msg
        assert "Model type lfm2_vl not supported" in msg
        assert excinfo.value.__cause__ is not None
        assert isinstance(excinfo.value.__cause__, RuntimeError)
        assert excinfo.value.__cause__.__cause__ is not None
        assert "Missing vision_tower parameters" in str(
            excinfo.value.__cause__.__cause__
        )

    @pytest.mark.asyncio
    async def test_force_lm_fallback_to_vlm_both_fail_surfaces_both_errors(
        self, small_mock_model_dir
    ):
        """force_lm path: LM start fails AND VLM fallback also fails. Both
        error messages should land in the unavailable error, with the LM
        error preserved in the cause chain (PR #1283)."""
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(small_mock_model_dir))

        entry = pool.get_entry("model-a")
        entry.model_type = "vlm"
        entry.engine_type = "vlm"

        mock_batched_engine = MagicMock()
        mock_batched_engine.start = AsyncMock(
            side_effect=TypeError(
                "ModelArgs.__init__() missing 1 required positional argument: "
                "'tie_word_embeddings'"
            )
        )
        mock_batched_engine.stop = AsyncMock()

        mock_vlm_engine = MagicMock()
        mock_vlm_engine.start = AsyncMock(
            side_effect=Exception("vision encoder weights missing")
        )

        with (
            patch("omlx.engine_pool.BatchedEngine", return_value=mock_batched_engine),
            patch("omlx.engine_pool.VLMBatchedEngine", return_value=mock_vlm_engine),
            pytest.raises(ModelUnavailableError) as excinfo,
        ):
            await pool._load_engine("model-a", force_lm=True)

        msg = str(excinfo.value)
        assert "LM load failed" in msg
        assert "force_lm=True" in msg
        assert "tie_word_embeddings" in msg
        assert "VLM fallback also failed" in msg
        assert "vision encoder weights missing" in msg
        assert isinstance(excinfo.value.__cause__, RuntimeError)
        assert isinstance(excinfo.value.__cause__.__cause__, TypeError)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("force_lm", [False, True])
    async def test_fallback_starts_after_failed_load_is_freed(
        self, small_mock_model_dir, force_lm
    ):
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(small_mock_model_dir))
        entry = pool.get_entry("model-a")
        entry.model_type = "vlm"
        entry.engine_type = "vlm"

        class Weights:
            pass

        loaded = []
        alive_at_cache_clear = []

        class FailedEngine:
            def __init__(self, **kwargs):
                loaded.append(weakref.ref(self))

            async def start(self):
                weights = Weights()
                loaded.append(weakref.ref(weights))
                try:
                    _ = weights.language_model
                except AttributeError as e:
                    raise RuntimeError("load failed") from e

            async def stop(self):
                raise RuntimeError("stop failed")

        def clear_cache():
            alive_at_cache_clear.append([ref() is not None for ref in loaded])

        fallback = MagicMock()
        fallback.start = AsyncMock()
        fallback_factory = MagicMock(return_value=fallback)
        engines = (FailedEngine, fallback_factory)
        batched, vlm = engines if force_lm else reversed(engines)

        with (
            patch("omlx.engine_pool.BatchedEngine", batched),
            patch("omlx.engine_pool.VLMBatchedEngine", vlm),
            patch("omlx.engine_pool.mx.clear_cache", side_effect=clear_cache),
        ):
            await pool._load_engine("model-a", force_lm=force_lm)

        assert alive_at_cache_clear[0] == [False, False]


class TestEnginePoolLRU:
    """Tests for LRU eviction logic."""

    @pytest.fixture
    def pool_with_entries(self, small_mock_model_dir):
        """Create pool with mock entries for LRU testing."""
        pool = _make_pool(ceiling=5000)  # 5KB limit
        pool.discover_models(str(small_mock_model_dir))
        return pool

    def test_find_lru_victim_no_loaded(self, pool_with_entries):
        """Test finding LRU victim when no models loaded."""
        victim = pool_with_entries._find_lru_victim()
        assert victim is None

    def test_find_lru_victim_all_pinned(self, pool_with_entries):
        """Test finding LRU victim when all loaded models are pinned."""
        # Mark both as pinned
        pool_with_entries._entries["model-a"].is_pinned = True
        pool_with_entries._entries["model-b"].is_pinned = True

        # Simulate loaded state
        pool_with_entries._entries["model-a"].engine = MagicMock()
        pool_with_entries._entries["model-a"].last_access = 100

        victim = pool_with_entries._find_lru_victim()
        assert victim is None

    def test_find_lru_victim_oldest_first(self, pool_with_entries):
        """Test that oldest (lowest last_access) is selected."""
        # Simulate loaded state with different access times
        mock_a = MagicMock()
        mock_a.has_active_requests.return_value = False
        pool_with_entries._entries["model-a"].engine = mock_a
        pool_with_entries._entries["model-a"].last_access = 100  # Older

        mock_b = MagicMock()
        mock_b.has_active_requests.return_value = False
        pool_with_entries._entries["model-b"].engine = mock_b
        pool_with_entries._entries["model-b"].last_access = 200  # Newer

        victim = pool_with_entries._find_lru_victim()
        assert victim == "model-a"

    def test_pinned_model_skipped_for_eviction(self, pool_with_entries):
        """Test that pinned models are skipped during eviction."""
        # model-a is pinned and older
        pool_with_entries._entries["model-a"].is_pinned = True
        mock_a = MagicMock()
        mock_a.has_active_requests.return_value = False
        pool_with_entries._entries["model-a"].engine = mock_a
        pool_with_entries._entries["model-a"].last_access = 50

        # model-b is not pinned and newer
        mock_b = MagicMock()
        mock_b.has_active_requests.return_value = False
        pool_with_entries._entries["model-b"].engine = mock_b
        pool_with_entries._entries["model-b"].last_access = 200

        victim = pool_with_entries._find_lru_victim()
        # model-a is skipped (pinned), model-b is selected
        assert victim == "model-b"

    def test_find_lru_victim_skips_active_requests(self, pool_with_entries):
        """Test that models with active requests are skipped during eviction."""
        # model-a has active requests
        mock_engine_a = MagicMock()
        mock_engine_a.has_active_requests.return_value = True
        pool_with_entries._entries["model-a"].engine = mock_engine_a
        pool_with_entries._entries["model-a"].last_access = 50  # Older

        # model-b has no active requests
        mock_engine_b = MagicMock()
        mock_engine_b.has_active_requests.return_value = False
        pool_with_entries._entries["model-b"].engine = mock_engine_b
        pool_with_entries._entries["model-b"].last_access = 200  # Newer

        victim = pool_with_entries._find_lru_victim()
        # model-a skipped (active requests), model-b selected
        assert victim == "model-b"

    def test_find_lru_victim_all_active(self, pool_with_entries):
        """Test that None is returned when all models have active requests."""
        for mid in ("model-a", "model-b"):
            mock_engine = MagicMock()
            mock_engine.has_active_requests.return_value = True
            pool_with_entries._entries[mid].engine = mock_engine
            pool_with_entries._entries[mid].last_access = 100

        victim = pool_with_entries._find_lru_victim()
        assert victim is None

    def test_find_lru_victim_no_has_active_requests(self, pool_with_entries):
        """Test graceful handling when engine lacks has_active_requests."""
        mock_engine = MagicMock(spec=[])  # No has_active_requests
        pool_with_entries._entries["model-a"].engine = mock_engine
        pool_with_entries._entries["model-a"].last_access = 100

        victim = pool_with_entries._find_lru_victim()
        assert victim == "model-a"


class TestEnginePoolAsync:
    """Async tests for EnginePool (mocked)."""

    @pytest.fixture
    def pool_with_mock_engines(self, small_mock_model_dir):
        """Create pool with mocked engine loading."""
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(small_mock_model_dir))
        return pool

    @pytest.mark.asyncio
    async def test_get_engine_loads_model(self, pool_with_mock_engines):
        """Test that get_engine loads the model."""
        pool = pool_with_mock_engines

        # Mock the engine loading
        mock_engine = MagicMock()
        mock_engine.start = AsyncMock()
        mock_engine.stop = AsyncMock()

        with patch("omlx.engine_pool.BatchedEngine", return_value=mock_engine):
            engine = await pool.get_engine("model-a")

        assert engine == mock_engine
        mock_engine.start.assert_called_once()
        assert pool.loaded_model_count == 1
        assert pool.current_model_memory > 0

    @pytest.mark.asyncio
    @pytest.mark.parametrize("startup_fails", [False, True])
    async def test_cancelled_startup_drains_loader_before_stopping(
        self, pool_with_mock_engines, startup_fails
    ):
        pool = pool_with_mock_engines
        entry = pool.get_entry("model-a")
        loop = asyncio.get_running_loop()
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        loading, release_loader = asyncio.Event(), threading.Event()
        core_task = None
        startup_settled = False

        async def start():
            nonlocal core_task, startup_settled
            # BatchedEngine starts its core before loading a SpecPrefill draft.
            core_task = asyncio.create_task(asyncio.Event().wait())
            loading.set()
            await loop.run_in_executor(executor, release_loader.wait, 5)
            startup_settled = True
            if startup_fails:
                raise RuntimeError("draft startup failed")

        async def stop():
            assert startup_settled
            core_task.cancel()
            await asyncio.gather(core_task, return_exceptions=True)

        engine = MagicMock(
            start=AsyncMock(side_effect=start), stop=AsyncMock(side_effect=stop)
        )
        task = asyncio.create_task(pool.get_engine("model-a"))
        try:
            with (
                patch("omlx.engine_pool.BatchedEngine", return_value=engine),
                patch.object(pool, "_schedule_failed_load_reclaim") as reclaim,
            ):
                await asyncio.wait_for(loading.wait(), 2)
                for _ in range(2):
                    task.cancel()
                    await asyncio.sleep(0)
                    assert not task.done()
                    assert entry.is_loading and pool._lock.locked()
                    engine.stop.assert_not_awaited()
                release_loader.set()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, 2)
            engine.stop.assert_awaited_once()
            assert core_task.done()
            reclaim.assert_called_once()
            assert entry.engine is None and not entry.is_loading
            assert not entry.load_failed
            assert pool.current_model_memory == 0
            assert not pool._lock.locked()
        finally:
            release_loader.set()
            await asyncio.gather(task, return_exceptions=True)
            executor.shutdown(wait=True)

    @pytest.mark.asyncio
    async def test_load_failure_is_cached_until_discovery_refresh(
        self, pool_with_mock_engines, small_mock_model_dir
    ):
        """A failed model load is not retried until the model list is refreshed."""
        pool = pool_with_mock_engines

        mock_engine = MagicMock()
        mock_engine.start = AsyncMock(side_effect=RuntimeError("broken weights"))
        mock_engine.stop = AsyncMock()

        with patch("omlx.engine_pool.BatchedEngine", return_value=mock_engine):
            with pytest.raises(ModelUnavailableError):
                await pool.get_engine("model-a")
            with pytest.raises(ModelUnavailableError):
                await pool.get_engine("model-a")

        assert mock_engine.start.await_count == 1
        entry = pool.get_entry("model-a")
        assert entry is not None
        assert entry.load_failed is True
        assert "broken weights" in (entry.load_failure_message or "")

        pool.discover_models(str(small_mock_model_dir))
        refreshed = pool.get_entry("model-a")
        assert refreshed is not None
        assert refreshed.load_failed is False

    @pytest.mark.asyncio
    async def test_metal_oom_load_failure_is_not_cached(self, pool_with_mock_engines):
        """Metal OOM depends on what else is resident, so the next request
        retries the load instead of hitting a cached 409 (#3956)."""
        pool = pool_with_mock_engines

        mock_engine = MagicMock()
        mock_engine.start = AsyncMock(
            side_effect=RuntimeError(
                "[METAL] Command buffer execution failed: Insufficient Memory "
                "(00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)"
            )
        )
        mock_engine.stop = AsyncMock()

        with patch("omlx.engine_pool.BatchedEngine", return_value=mock_engine):
            for _ in range(2):
                with pytest.raises(
                    InsufficientMemoryError, match="ran out of GPU memory"
                ):
                    await pool.get_engine("model-a")

        assert mock_engine.start.await_count == 2
        assert pool.get_entry("model-a").load_failed is False

    @pytest.mark.asyncio
    async def test_runtime_settings_signature_reload(self, pool_with_mock_engines):
        """A profile runtime variant with engine fields reloads the base engine."""
        from omlx.model_settings import ModelSettings

        pool = pool_with_mock_engines
        pool._settings_manager = MagicMock()
        pool._settings_manager.get_settings.return_value = ModelSettings(
            mtp_enabled=False
        )

        base_engine = MagicMock()
        base_engine.start = AsyncMock()
        base_engine.stop = AsyncMock()
        profile_engine = MagicMock()
        profile_engine.start = AsyncMock()
        profile_engine.stop = AsyncMock()

        with patch(
            "omlx.engine_pool.BatchedEngine",
            side_effect=[base_engine, profile_engine],
        ):
            first = await pool.get_engine("model-a")
            second = await pool.get_engine(
                "model-a",
                runtime_settings=ModelSettings(mtp_enabled=True),
            )

        assert first is base_engine
        assert second is profile_engine
        base_engine.stop.assert_awaited_once()
        assert pool.get_entry("model-a").runtime_settings_signature == (
            pool._engine_runtime_signature(
                "model-a",
                ModelSettings(mtp_enabled=True),
            )
        )

    @pytest.mark.asyncio
    async def test_dflash_enabled_without_resolvable_draft_warns_and_falls_back(
        self, pool_with_mock_engines, caplog
    ):
        """dflash_enabled without a resolvable draft warns and loads normally."""
        from omlx.model_settings import ModelSettings

        pool = pool_with_mock_engines
        mock_engine = MagicMock()
        mock_engine.start = AsyncMock()
        mock_engine.stop = AsyncMock()

        with (
            patch("omlx.engine_pool.BatchedEngine", return_value=mock_engine),
            caplog.at_level(logging.WARNING, logger="omlx.engine_pool"),
        ):
            engine = await pool.get_engine(
                "model-a", runtime_settings=ModelSettings(dflash_enabled=True)
            )

        assert engine is mock_engine
        mock_engine.start.assert_called_once()
        assert any(
            "no draft model is set" in r.getMessage()
            for r in caplog.records
        )

    @pytest.mark.asyncio
    async def test_dflash_bare_draft_name_resolves_to_local_path(
        self, pool_with_mock_engines
    ):
        pool = pool_with_mock_engines
        pool.get_entry("model-a").config_model_type = "qwen3"
        # The drafter estimate charges a context ring per scheduler row.
        pool._scheduler_config.max_num_seqs = 8
        engine = MagicMock()
        engine.start = AsyncMock()

        with (
            patch("omlx.engine_pool.BatchedEngine", return_value=engine),
            patch("omlx.engine_pool.load_dflash_drafter") as load,
        ):
            await pool.get_engine(
                "model-a",
                runtime_settings=ModelSettings(
                    dflash_enabled=True, dflash_draft_model="model-b"
                ),
            )

        assert load.call_args.args[0] == pool.get_entry("model-b").model_path
        assert load.call_args.kwargs["quant_enabled"] is True
        engine.set_dflash_drafter.assert_called_once_with(load.return_value)

    def test_dflash_drafter_estimate_shrinks_only_a_draft_that_load_quantizes(
        self, tmp_path
    ):
        pool = _make_pool()
        (tmp_path / "model.safetensors").write_bytes(bytes(1_000_000))

        def estimate(config, **fields):
            (tmp_path / "config.json").write_text(json.dumps(config))
            return pool._dflash_drafter_estimated_bytes(
                str(tmp_path), ModelSettings(**fields)
            )

        full = estimate({}, dflash_draft_quant_enabled=False)
        assert estimate({}) == full - 660_000
        assert estimate({"quantization": {"bits": 4, "group_size": 64}}) == full

    @pytest.mark.asyncio
    async def test_runtime_settings_reload_rejected_while_leased(
        self, pool_with_mock_engines
    ):
        """A profile variant switch must not unload an engine held by a request."""
        from omlx.model_settings import ModelSettings

        pool = pool_with_mock_engines
        pool._settings_manager = MagicMock()
        pool._settings_manager.get_settings.return_value = ModelSettings(
            mtp_enabled=False
        )

        base_engine = MagicMock()
        base_engine.start = AsyncMock()
        base_engine.stop = AsyncMock()

        with patch("omlx.engine_pool.BatchedEngine", return_value=base_engine):
            first = await pool.get_engine("model-a")
            pool.get_entry("model-a").in_use = 1
            with pytest.raises(ModelBusyError, match="runtime settings variant"):
                await pool.get_engine(
                    "model-a",
                    runtime_settings=ModelSettings(mtp_enabled=True),
                )

        assert first is base_engine
        assert pool.get_entry("model-a").engine is base_engine
        base_engine.stop.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_dflash_without_a_draft_uses_the_bundled_draft(
        self, pool_with_mock_engines, small_mock_model_dir
    ):
        """MiMo ships its DFlash draft in ``dflash/`` inside the checkpoint."""
        pool = pool_with_mock_engines
        pool._scheduler_config.max_num_seqs = 8
        entry = pool.get_entry("model-a")
        entry.config_model_type = "mimo_v2"
        draft_path = small_mock_model_dir / "model-a" / "dflash"
        draft_path.mkdir()
        (draft_path / "config.json").write_text("{}")
        (draft_path / "model.safetensors").touch()
        engine = MagicMock()
        engine.start = AsyncMock()

        with (
            patch("omlx.engine_pool.BatchedEngine", return_value=engine),
            patch("omlx.engine_pool.load_dflash_drafter") as load,
        ):
            await pool.get_engine(
                "model-a", runtime_settings=ModelSettings(dflash_enabled=True)
            )

        assert load.call_args.args[0] == str(draft_path)
        engine.set_dflash_drafter.assert_called_once_with(load.return_value)
        assert entry.runtime_settings_signature == pool._engine_runtime_signature(
            "model-a", ModelSettings(dflash_enabled=True)
        )

    def test_ernie55_draft_head_is_charged_with_mtp(
        self, pool_with_mock_engines, small_mock_model_dir
    ):
        pool = pool_with_mock_engines
        entry = pool.get_entry("model-a")
        entry.config_model_type = "ernie5_5_moe"
        (small_mock_model_dir / "model-a" / "config.json").write_text(
            json.dumps(
                {
                    "vocab_size": 201216,
                    "hidden_size": 4096,
                    "dspark_target_layer_ids": [40, 41, 42],
                }
            )
        )
        assert pool._entry_runtime_resident_size(
            entry, ModelSettings(mtp_enabled=True)
        ) - pool._entry_runtime_resident_size(entry, ModelSettings()) == (
            437_846_016
        )

    @pytest.mark.asyncio
    async def test_minimax_bundled_dspark_is_charged_and_takes_the_mtp_depth(
        self, pool_with_mock_engines, small_mock_model_dir
    ):
        pool = pool_with_mock_engines
        pool._scheduler_config.max_num_seqs = 8
        entry = pool.get_entry("model-a")
        entry.config_model_type = "minimax_m3_vl"
        draft_path = small_mock_model_dir / "model-a" / "dspark"
        draft_path.mkdir()
        text_config = {
            "hidden_size": 64,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "num_hidden_layers": 2,
            "sliding_window": 32,
            "dflash_config": {"target_layer_ids": [1, 3]},
        }
        (draft_path / "config.json").write_text(
            json.dumps(
                {
                    "architectures": ["DSparkMiniMaxDraftModel"],
                    "text_config": text_config,
                }
            )
        )
        (draft_path / "model-dspark-00001.safetensors").write_bytes(b"0" * 1000)
        settings = ModelSettings(mtp_enabled=True, mtp_adaptive_max_depth=3)
        # Per window token: two layers' K/V, the projected row and two captures.
        row_bytes = 32 * 2 * (2 * 2 * 2 * 16 + 64 + 2 * 64)
        assert pool._entry_runtime_resident_size(
            entry, settings
        ) - pool._entry_runtime_resident_size(entry, ModelSettings()) == (
            1000 + 8 * row_bytes
        )

        engine = MagicMock()
        engine.start = AsyncMock()
        with (
            patch("omlx.engine_pool.BatchedEngine", return_value=engine),
            patch("omlx.engine_pool.load_minimax_dspark_drafter") as load,
        ):
            await pool.get_engine("model-a", runtime_settings=settings)

        assert load.call_args.args[0] == draft_path
        assert load.call_args.args[2:] == (3, False)
        engine.set_dflash_drafter.assert_called_once_with(load.return_value)

    @pytest.mark.asyncio
    async def test_dflash_drafter_failure_reuses_requested_variant_while_leased(
        self, pool_with_mock_engines
    ):
        """Identical DFlash requests must reuse a fail-soft engine (#2406)."""
        from omlx.model_settings import ModelSettings

        pool = pool_with_mock_engines
        pool.get_entry("model-a").config_model_type = "qwen3"
        pool._scheduler_config.max_num_seqs = 8
        settings = ModelSettings(
            dflash_enabled=True,
            dflash_draft_model="/draft",
        )
        engine = MagicMock()
        engine.start = AsyncMock()
        engine.stop = AsyncMock()

        with (
            patch("omlx.engine_pool.BatchedEngine", return_value=engine),
            patch(
                "omlx.engine_pool.load_dflash_drafter",
                side_effect=RuntimeError("draft load failed"),
            ) as load,
        ):
            first = await pool.get_engine(
                "model-a",
                runtime_settings=settings,
                _lease=True,
            )
            second = await pool.get_engine(
                "model-a",
                runtime_settings=settings,
                _lease=True,
            )

        entry = pool.get_entry("model-a")
        assert first is engine
        assert second is engine
        assert entry.in_use == 2
        assert entry.runtime_settings_signature == pool._engine_runtime_signature(
            "model-a", settings
        )
        load.assert_called_once()
        engine.start.assert_awaited_once()
        engine.set_dflash_drafter.assert_not_called()
        engine.stop.assert_not_awaited()
        assert pool.get_status()["models"][0]["drafter_error"] == (
            "DFlash is off because its draft model failed to load: draft load failed"
        )

    @pytest.mark.asyncio
    async def test_vlm_mtp_fallback_reuses_requested_variant_while_leased(
        self, pool_with_mock_engines
    ):
        """A failed optional VLM MTP drafter must not create a reload loop."""
        from omlx.model_settings import ModelSettings

        pool = pool_with_mock_engines
        settings = ModelSettings(
            vlm_mtp_enabled=True,
            vlm_mtp_draft_model="/assistant",
        )

        class VlmMtpFallbackEngine:
            def __init__(self):
                self.start = AsyncMock()
                self.stop = AsyncMock()
                self.set_vlm_mtp_drafter = MagicMock()

            def vlm_mtp_drafter(self):
                return None

        fallback_engine = VlmMtpFallbackEngine()

        with (
            patch("omlx.engine_pool.BatchedEngine", return_value=fallback_engine),
            patch(
                "omlx.speculative.vlm_mtp.load_vlm_mtp_drafter",
                side_effect=ValueError("not an MTP drafter"),
            ),
        ):
            first = await pool.get_engine(
                "model-a",
                runtime_settings=settings,
                _lease=True,
            )
            second = await pool.get_engine(
                "model-a",
                runtime_settings=settings,
                _lease=True,
            )

        entry = pool.get_entry("model-a")
        assert first is fallback_engine
        assert second is fallback_engine
        assert entry.in_use == 2
        assert entry.runtime_settings_signature == pool._engine_runtime_signature(
            "model-a", settings
        )
        fallback_engine.start.assert_awaited_once()
        fallback_engine.stop.assert_not_awaited()
        fallback_engine.set_vlm_mtp_drafter.assert_not_called()
        assert pool.get_status()["models"][0]["drafter_error"] == (
            "VLM MTP is off because its draft model failed to load: not an MTP drafter"
        )

    @pytest.mark.asyncio
    async def test_runtime_sampling_only_profile_reuses_loaded_engine(
        self, pool_with_mock_engines
    ):
        from omlx.model_settings import ModelSettings

        pool = pool_with_mock_engines
        pool._settings_manager = MagicMock()
        pool._settings_manager.get_settings.return_value = ModelSettings(
            mtp_enabled=False
        )

        base_engine = MagicMock()
        base_engine.start = AsyncMock()
        base_engine.stop = AsyncMock()

        with patch("omlx.engine_pool.BatchedEngine", return_value=base_engine):
            first = await pool.get_engine("model-a")
            second = await pool.get_engine(
                "model-a",
                runtime_settings=ModelSettings(temperature=0.9, mtp_enabled=False),
            )

        assert first is base_engine
        assert second is base_engine
        base_engine.stop.assert_not_awaited()

    def test_oq_a8_forces_a_separate_engine(self, pool_with_mock_engines, monkeypatch):
        """The patch replaces MLP.__call__ process-wide, registers process-wide
        projection backends, and caches a plan on every module it classifies;
        none of that can be undone in place, so a change here has to land on a
        fresh engine rather than a live toggle."""
        from omlx.model_settings import ModelSettings

        pool = pool_with_mock_engines
        off = ModelSettings(a8_prefill_enabled=False)
        on = ModelSettings(a8_prefill_enabled=True)
        other_floor = ModelSettings(a8_prefill_enabled=True, a8_prefill_min_tokens=1024)

        sig = lambda s: pool._engine_runtime_signature("model-a", s)  # noqa: E731
        monkeypatch.setattr(
            engine_pool_module.quant_fast, "oq_a8_available", lambda: True
        )
        assert sig(off) != sig(on)
        assert sig(on) != sig(other_floor)
        # Without INT8 tensor units only a Prefill Accelerator Mac uses it.
        monkeypatch.setattr(
            engine_pool_module.quant_fast, "oq_a8_available", lambda: False
        )
        assert sig(off) == sig(on)
        # DeepSeek V4.1 tensor-parallel ranks load A8 by their own hardware.
        tensor = SimpleNamespace(tensor_parallel_size=2)
        monkeypatch.setattr(
            pool, "_distributed_deployment_for_entry", lambda entry: tensor
        )
        assert sig(off) == sig(on)
        pool._entries["model-a"].config_model_type = "deepseek_v41"
        assert sig(off) != sig(on)

    def test_oq_a8_toggle_changes_qwen4_exp_signature(
        self, pool_with_mock_engines, monkeypatch
    ):
        """Flash-Next reloads on the same toggle, so routed-expert tags never
        outlive an OFF request (OFF -> ON -> OFF -> ON each get a new engine)."""
        from omlx.model_settings import ModelSettings

        pool = pool_with_mock_engines
        pool._entries["model-a"].config_model_type = "qwen4_exp"
        monkeypatch.setattr(
            engine_pool_module.quant_fast, "oq_a8_available", lambda: True
        )
        sig = lambda enabled: pool._engine_runtime_signature(  # noqa: E731
            "model-a", ModelSettings(a8_prefill_enabled=enabled)
        )
        assert sig(False) != sig(True)
        assert sig(True) == sig(True)
        assert sig(False) == sig(False)

    def test_oq_a8_tuning_is_ignored_while_disabled(self, pool_with_mock_engines):
        """A stale floor on a disabled feature must not split the engine."""
        from omlx.model_settings import ModelSettings

        pool = pool_with_mock_engines
        a = ModelSettings(a8_prefill_enabled=False, a8_prefill_min_tokens=512)
        b = ModelSettings(a8_prefill_enabled=False, a8_prefill_min_tokens=2048)
        assert pool._engine_runtime_signature(
            "model-a", a
        ) == pool._engine_runtime_signature("model-a", b)

    def test_runtime_signature_ignores_turboquant_bits_spelling(
        self, pool_with_mock_engines
    ):
        from omlx.model_settings import ModelSettings

        pool = pool_with_mock_engines

        def signature(bits=None):
            settings = ModelSettings(turboquant_kv_enabled=True)
            if bits is not None:
                settings.turboquant_kv_bits = bits
            return pool._engine_runtime_signature("model-a", settings)

        # Legacy profiles and the dataclass default store ints; the API stores floats.
        assert signature() == signature(4.0)
        assert signature(8) == signature(8.0)
        assert signature(3) != signature(3.5)

    def test_runtime_signature_ignores_request_only_profile_fields(
        self, pool_with_mock_engines
    ):
        from omlx.model_settings import ModelSettings

        pool = pool_with_mock_engines

        pure = ModelSettings(
            enable_thinking=False,
            dflash_enabled=False,
            dflash_draft_model="/stale/draft",
            vlm_mtp_enabled=False,
            vlm_mtp_draft_model="/stale/assistant",
        )
        pure_think = ModelSettings(
            enable_thinking=True,
            dflash_enabled=False,
            dflash_draft_model=None,
            vlm_mtp_enabled=False,
            vlm_mtp_draft_model=None,
        )
        dflash = ModelSettings(
            dflash_enabled=True,
            dflash_draft_model="/draft",
        )
        vlm_mtp = ModelSettings(
            vlm_mtp_enabled=True,
            vlm_mtp_draft_model="/assistant",
        )

        pure_signature = pool._engine_runtime_signature("model-a", pure)
        pure_think_signature = pool._engine_runtime_signature("model-a", pure_think)

        assert pure_signature == pure_think_signature
        assert pool._engine_runtime_signature("model-a", dflash) != pure_signature
        assert pool._engine_runtime_signature("model-a", vlm_mtp) != pure_signature

    @pytest.mark.asyncio
    async def test_base_request_reloads_after_profile_variant(
        self, pool_with_mock_engines
    ):
        from omlx.model_settings import ModelSettings

        pool = pool_with_mock_engines
        pool._settings_manager = MagicMock()
        pool._settings_manager.get_settings.return_value = ModelSettings(
            mtp_enabled=False
        )

        profile_engine = MagicMock()
        profile_engine.start = AsyncMock()
        profile_engine.stop = AsyncMock()
        base_engine = MagicMock()
        base_engine.start = AsyncMock()
        base_engine.stop = AsyncMock()

        with patch(
            "omlx.engine_pool.BatchedEngine",
            side_effect=[profile_engine, base_engine],
        ):
            first = await pool.get_engine(
                "model-a",
                runtime_settings=ModelSettings(mtp_enabled=True),
            )
            second = await pool.get_engine("model-a")

        assert first is profile_engine
        assert second is base_engine
        profile_engine.stop.assert_awaited_once()

    def test_k2_ane_prefill_keeps_specprefill_in_the_signature(
        self, pool_with_mock_engines
    ):
        """The reload is what rejects this combination."""
        pool = pool_with_mock_engines
        pool.get_entry("model-a").config_model_type = "k2_horizon"

        def signature(**specprefill):
            settings = ModelSettings(qwen35_ane_prefill_enabled=True, **specprefill)
            return pool._engine_runtime_signature("model-a", settings)

        assert signature() != signature(
            specprefill_enabled=True, specprefill_draft_model="/draft"
        )

    @pytest.mark.asyncio
    async def test_specprefill_draft_attaches_without_reload(
        self, pool_with_mock_engines
    ):
        """An alias adds its draft to a busy engine, which then serves both."""
        pool = pool_with_mock_engines
        pool._settings_manager = MagicMock()
        pool._settings_manager.get_settings.return_value = ModelSettings()
        alias, other_draft = (
            ModelSettings(specprefill_enabled=True, specprefill_draft_model=draft)
            for draft in ("/draft", "/other")
        )
        engine = MagicMock(specprefill_draft_path=None)
        engine.start = AsyncMock()
        engine.stop = AsyncMock()

        def attach(engine, draft_path):
            assert pool.get_entry("model-a").in_use == 2
            engine.specprefill_draft_path = draft_path

        with (
            patch("omlx.engine_pool.BatchedEngine", return_value=engine),
            patch(
                "omlx.engine_pool.attach_specprefill_draft", side_effect=attach
            ) as attach_mock,
        ):
            await pool.get_engine("model-a", _lease=True)
            for settings in (alias, None, alias):
                served = await pool.get_engine("model-a", runtime_settings=settings)
                assert served is engine
            with pytest.raises(ModelBusyError):
                await pool.get_engine("model-a", runtime_settings=other_draft)

        attach_mock.assert_called_once_with(engine, "/draft")
        engine.start.assert_awaited_once()
        engine.stop.assert_not_awaited()
        assert pool.get_entry("model-a").in_use == 1

    @pytest.mark.asyncio
    async def test_embedding_engine_receives_scheduler_config(self, tmp_path):
        """Embedding chunk sizing should come from the shared scheduler config."""
        from omlx.scheduler import SchedulerConfig

        model_path = tmp_path / "embed-model"
        model_path.mkdir()
        (model_path / "config.json").write_text(json.dumps({"model_type": "bert"}))
        scheduler_config = SchedulerConfig(
            completion_batch_size=6,
            embedding_batch_size=4,
        )
        pool = _make_pool(
            ceiling=10 * 1024**3,
            scheduler_config=scheduler_config,
        )
        pool._entries["embed-model"] = EngineEntry(
            model_id="embed-model",
            model_path=str(model_path),
            model_type="embedding",
            engine_type="embedding",
            estimated_size=1024,
        )

        mock_engine = MagicMock()
        mock_engine.start = AsyncMock()

        with patch(
            "omlx.engine_pool.EmbeddingEngine",
            return_value=mock_engine,
        ) as MockEmbeddingEngine:
            engine = await pool.get_engine("embed-model")

        assert engine is mock_engine
        MockEmbeddingEngine.assert_called_once_with(
            model_name=str(model_path),
            trust_remote_code=False,
            scheduler_config=scheduler_config,
            audio_enabled=False,
            audio_max_seconds=None,
            transformers=False,
        )

    @pytest.mark.asyncio
    async def test_embedding_engine_receives_fallback_scheduler_config(self, tmp_path):
        """A bare EnginePool should pass its fallback scheduler config consistently."""
        model_path = tmp_path / "embed-model"
        model_path.mkdir()
        (model_path / "config.json").write_text(json.dumps({"model_type": "bert"}))
        pool = _make_pool(ceiling=10 * 1024**3)
        pool._entries["embed-model"] = EngineEntry(
            model_id="embed-model",
            model_path=str(model_path),
            model_type="embedding",
            engine_type="embedding",
            estimated_size=1024,
        )

        mock_engine = MagicMock()
        mock_engine.start = AsyncMock()

        with patch(
            "omlx.engine_pool.EmbeddingEngine",
            return_value=mock_engine,
        ) as MockEmbeddingEngine:
            engine = await pool.get_engine("embed-model")

        assert engine is mock_engine
        MockEmbeddingEngine.assert_called_once_with(
            model_name=str(model_path),
            trust_remote_code=False,
            scheduler_config=pool._scheduler_config,
            audio_enabled=False,
            audio_max_seconds=None,
            transformers=False,
        )

    @pytest.mark.asyncio
    async def test_decision_engine_ignores_saved_dflash_settings(self, tmp_path):
        """A checkpoint once served as a VLM may keep DFlash settings; a decision
        load must still build the decision engine."""
        from omlx.model_settings import ModelSettings

        model_path = tmp_path / "clef"
        model_path.mkdir()
        (model_path / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}))
        pool = _make_pool(ceiling=10 * 1024**3)
        pool._settings_manager = MagicMock()
        pool._settings_manager.get_settings.return_value = ModelSettings(
            dflash_enabled=True, dflash_draft_model="draft"
        )
        pool._entries["clef"] = EngineEntry(
            model_id="clef",
            model_path=str(model_path),
            model_type="decision",
            engine_type="decision",
            estimated_size=1024,
        )
        mock_engine = MagicMock()
        mock_engine.start = AsyncMock()

        with (
            patch(
                "omlx.engine_pool.DecisionEngine", return_value=mock_engine
            ) as MockDecisionEngine,
            patch("omlx.engine_pool.load_dflash_drafter") as load_drafter,
        ):
            engine = await pool.get_engine("clef")

        assert engine is mock_engine
        load_drafter.assert_not_called()
        MockDecisionEngine.assert_called_once_with(
            model_name=str(model_path),
            trust_remote_code=False,
            scheduler_config=pool._scheduler_config,
        )

    @pytest.mark.asyncio
    async def test_apply_embedding_batch_size_updates_loaded_embedding_engines(self):
        """Runtime setting changes should update pool config and loaded embedding engines."""
        from omlx.engine.embedding import EmbeddingEngine
        from omlx.scheduler import SchedulerConfig

        engine = EmbeddingEngine("embed-model", batch_size=8)
        pool = _make_pool(
            ceiling=10 * 1024**3,
            scheduler_config=SchedulerConfig(embedding_batch_size=8),
        )
        pool._entries["embed-model"] = EngineEntry(
            model_id="embed-model",
            model_path="/tmp/embed-model",
            model_type="embedding",
            engine_type="embedding",
            estimated_size=1024,
            engine=engine,
        )

        await pool.apply_embedding_batch_size(5)

        assert pool._scheduler_config.embedding_batch_size == 5
        assert engine.get_stats()["batch_size"] == 5

    @staticmethod
    def _engine_with_scheduler(executor, prefill_batch_size=1):
        scheduler = SimpleNamespace(
            config=SchedulerConfig(max_num_seqs=1, completion_batch_size=1),
            batch_generator=SimpleNamespace(
                completion_batch_size=1, prefill_batch_size=prefill_batch_size
            ),
        )
        core = SimpleNamespace(scheduler=scheduler, _mlx_executor=executor)
        return SimpleNamespace(_engine=SimpleNamespace(engine=core)), scheduler

    @staticmethod
    def _add_entry(pool, model_id, engine):
        pool._entries[model_id] = EngineEntry(
            model_id=model_id,
            model_path=f"/tmp/{model_id}",
            model_type="llm",
            engine_type="batched",
            estimated_size=1024,
            engine=engine,
        )

    @pytest.mark.asyncio
    async def test_apply_max_concurrent_requests_updates_loaded_engines(self):
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        stopped = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        stopped.shutdown()
        pool = _make_pool(
            scheduler_config=SchedulerConfig(max_num_seqs=1, completion_batch_size=1)
        )
        batched, scheduler = self._engine_with_scheduler(executor, prefill_batch_size=6)
        stopping, stopping_scheduler = self._engine_with_scheduler(stopped)
        cluster_config = SchedulerConfig(max_num_seqs=1, completion_batch_size=1)
        cluster = SimpleNamespace(
            _scheduler_config=cluster_config,
            _prefill_memory_guard_managed_externally=True,
        )
        for model_id, engine in (
            ("batched", batched),
            ("stopping", stopping),
            ("cluster", cluster),
        ):
            self._add_entry(pool, model_id, engine)

        await pool.apply_max_concurrent_requests(4)
        executor.shutdown(wait=True)

        for config in (
            pool._scheduler_config,
            scheduler.config,
            stopping_scheduler.config,
        ):
            assert (config.max_num_seqs, config.completion_batch_size) == (4, 4)
        # The generator cap keeps the BatchGenerator floor of prefill rows.
        assert scheduler.batch_generator.completion_batch_size == 6
        assert (cluster_config.max_num_seqs, cluster_config.completion_batch_size) == (
            1,
            1,
        )

    @pytest.mark.asyncio
    async def test_apply_max_concurrent_requests_writes_decode_cap_between_steps(
        self,
    ):
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        step_running = threading.Event()
        finish_step = threading.Event()
        executor.submit(lambda: (step_running.set(), finish_step.wait(5)))
        assert step_running.wait(5)
        pool = _make_pool(scheduler_config=SchedulerConfig())
        engine, scheduler = self._engine_with_scheduler(executor)
        self._add_entry(pool, "batched", engine)

        await pool.apply_max_concurrent_requests(4)

        assert scheduler.config.completion_batch_size == 4
        assert scheduler.batch_generator.completion_batch_size == 1
        finish_step.set()
        executor.shutdown(wait=True)
        assert scheduler.batch_generator.completion_batch_size == 4

    @pytest.mark.asyncio
    async def test_get_engine_returns_cached(self, pool_with_mock_engines):
        """Test that get_engine returns cached engine on second call."""
        pool = pool_with_mock_engines

        mock_engine = MagicMock()
        mock_engine.start = AsyncMock()

        with patch("omlx.engine_pool.BatchedEngine", return_value=mock_engine):
            engine1 = await pool.get_engine("model-a")
            engine2 = await pool.get_engine("model-a")

        assert engine1 is engine2
        # start() should only be called once
        assert mock_engine.start.call_count == 1

    @pytest.mark.asyncio
    async def test_unload_engine(self, pool_with_mock_engines):
        """Test unloading an engine."""
        pool = pool_with_mock_engines

        mock_engine = MagicMock()
        mock_engine.start = AsyncMock()
        mock_engine.stop = AsyncMock()

        with patch("omlx.engine_pool.BatchedEngine", return_value=mock_engine):
            await pool.get_engine("model-a")
            initial_memory = pool.current_model_memory

            await pool._unload_engine("model-a")

        mock_engine.stop.assert_called_once()
        assert pool.current_model_memory < initial_memory
        assert pool._entries["model-a"].engine is None

    @pytest.mark.asyncio
    async def test_shutdown_unloads_all(self, pool_with_mock_engines):
        """Test that shutdown unloads all engines."""
        pool = pool_with_mock_engines

        mock_engine_a = MagicMock()
        mock_engine_a.start = AsyncMock()
        mock_engine_a.stop = AsyncMock()

        mock_engine_b = MagicMock()
        mock_engine_b.start = AsyncMock()
        mock_engine_b.stop = AsyncMock()

        engines = [mock_engine_a, mock_engine_b]
        engine_idx = [0]

        def create_engine(*args, **kwargs):
            engine = engines[engine_idx[0]]
            engine_idx[0] += 1
            return engine

        with (
            patch("omlx.engine_pool.BatchedEngine", side_effect=create_engine),
            patch("omlx.engine_pool.shutdown_mlx_executor") as shutdown_executor,
        ):
            await pool.get_engine("model-a")
            await pool.get_engine("model-b")

            await pool.shutdown()

        mock_engine_a.stop.assert_called_once()
        mock_engine_b.stop.assert_called_once()
        shutdown_executor.assert_called_once_with()
        assert pool.loaded_model_count == 0

    @pytest.mark.asyncio
    async def test_shutdown_cancels_failed_load_reclaim_before_global_worker(self):
        pool = _make_pool(ceiling=10 * 1024**3)
        pool._schedule_failed_load_reclaim("failed-model", pre_load_memory=0)
        reclaim_task = pool._failed_load_reclaim_task
        assert reclaim_task is not None

        with patch("omlx.engine_pool.shutdown_mlx_executor") as shutdown_executor:
            await pool.shutdown()

        assert reclaim_task.cancelled()
        assert not pool._failed_load_reclaim_tasks
        shutdown_executor.assert_called_once_with()


class TestEnginePoolEviction:
    """Tests for memory-based eviction."""

    @pytest.fixture
    def tight_memory_pool(self, small_mock_model_dir, monkeypatch):
        """Create pool with tight memory limit.

        Admission compares `phys_footprint + model_size` against the
        ceiling. For these byte-sized synthetic ceilings we proxy
        phys_footprint to the pool's tracked model weight sum so loading
        a second model triggers eviction the same way the original
        max_model_memory logic did.
        """
        # Model-a is ~1KB (1024 bytes + overhead ~1.1KB)
        # Model-b is ~2KB (2048 bytes + overhead ~2.1KB)
        # Set limit to allow each model individually but not both together
        pool = _make_pool(ceiling=2500)  # Allows each but not both
        pool.discover_models(str(small_mock_model_dir))
        monkeypatch.setattr(
            "omlx.engine_pool.get_phys_footprint",
            lambda: pool._current_model_memory,
        )
        monkeypatch.setattr("omlx.engine_pool.mx.get_active_memory", lambda: 0)
        return pool

    @pytest.mark.asyncio
    async def test_eviction_before_load(self, tight_memory_pool):
        """Test that eviction happens before loading new model."""
        pool = tight_memory_pool

        mock_engine_a = MagicMock()
        mock_engine_a.start = AsyncMock()
        mock_engine_a.stop = AsyncMock()
        mock_engine_a.has_active_requests.return_value = False

        mock_engine_b = MagicMock()
        mock_engine_b.start = AsyncMock()
        mock_engine_b.has_active_requests.return_value = False

        call_count = [0]

        def create_engine(*args, **kwargs):
            call_count[0] += 1
            if "model-a" in str(kwargs.get("model_name", args[0] if args else "")):
                return mock_engine_a
            return mock_engine_b

        with patch("omlx.engine_pool.BatchedEngine", side_effect=create_engine):
            # Load model-a first
            await pool.get_engine("model-a")
            assert pool.loaded_model_count == 1

            # Load model-b - should evict model-a first
            await pool.get_engine("model-b")

        # model-a should have been unloaded
        mock_engine_a.stop.assert_called_once()
        assert pool._entries["model-a"].engine is None
        assert pool._entries["model-b"].engine is not None

    @pytest.fixture
    def undercounting_memory_pool(self, small_mock_model_dir, monkeypatch):
        """Pool where live Metal memory under-reports the committed footprint.

        The #1623 condition: after a model settles/idles, both
        `mx.get_active_memory()` and `get_phys_footprint()` can read well below
        the model's true resident size, while the tracked accumulator
        (`_current_model_memory`) still reflects it. Unlike `tight_memory_pool`,
        this fixture does NOT proxy phys_footprint to the accumulator — it leaves
        live memory at 0 so admission has to consult the accumulator itself.
        """
        pool = _make_pool(ceiling=2500)  # each model fits alone, not both
        pool.discover_models(str(small_mock_model_dir))
        monkeypatch.setattr("omlx.engine_pool.get_phys_footprint", lambda: 0)
        monkeypatch.setattr("omlx.engine_pool.mx.get_active_memory", lambda: 0)
        return pool

    @pytest.mark.asyncio
    async def test_eviction_when_live_memory_undercounts(
        self, undercounting_memory_pool
    ):
        """#1623: a second model must still evict the first when live memory
        under-reports but the tracked accumulator shows the pair over-commits.

        Without consulting `_current_model_memory`, admission sees
        `current = max(0, 0) = 0`, projects `0 + model-b` under the ceiling, and
        loads model-b alongside model-a — over-committing past the ceiling.
        """
        pool = undercounting_memory_pool

        mock_engine_a = MagicMock()
        mock_engine_a.start = AsyncMock()
        mock_engine_a.stop = AsyncMock()
        mock_engine_a.has_active_requests.return_value = False

        mock_engine_b = MagicMock()
        mock_engine_b.start = AsyncMock()
        mock_engine_b.has_active_requests.return_value = False

        def create_engine(*args, **kwargs):
            if "model-a" in str(kwargs.get("model_name", args[0] if args else "")):
                return mock_engine_a
            return mock_engine_b

        with patch("omlx.engine_pool.BatchedEngine", side_effect=create_engine):
            await pool.get_engine("model-a")
            assert pool.loaded_model_count == 1

            # Load model-b: the pair exceeds the ceiling, so model-a must be
            # evicted first even though live memory reads 0.
            await pool.get_engine("model-b")

        mock_engine_a.stop.assert_called_once()
        assert pool._entries["model-a"].engine is None
        assert pool._entries["model-b"].engine is not None
        assert pool.loaded_model_count == 1

    @pytest.fixture
    def residue_memory_pool(self, small_mock_model_dir, monkeypatch):
        """Pool where phys_footprint lags high after an eviction.

        Reproduces the false-507-on-swap bug: the macOS phys_footprint ledger
        still counts reclaimable residue (dirty file-backed / IOAccelerator
        pages from a just-evicted model) that the kernel has not yet reaped,
        while both `mx.get_active_memory()` and the tracked accumulator
        (`_current_model_memory`) have already dropped. We model that as a
        high-water mark that never falls on its own.
        """
        pool = _make_pool(ceiling=2500)  # each model fits alone, not both
        pool.discover_models(str(small_mock_model_dir))
        hwm = {"v": 0}

        def lagging_footprint():
            hwm["v"] = max(hwm["v"], pool._current_model_memory)
            return hwm["v"]

        monkeypatch.setattr(
            "omlx.engine_pool.get_phys_footprint", lagging_footprint
        )
        monkeypatch.setattr("omlx.engine_pool.mx.get_active_memory", lambda: 0)
        return pool

    @pytest.mark.asyncio
    async def test_swap_admits_when_footprint_lags_after_eviction(
        self, residue_memory_pool
    ):
        """A model that fits cleanly must load after eviction even when
        phys_footprint still reflects the evicted model's reclaimable residue.

        Without the committed-baseline recheck, admission sees
        `current = max(0, lagging_footprint, 0)` still pinned at the evicted
        model's size, projects past the ceiling with nothing left to evict, and
        wrongly raises InsufficientMemoryError (the 507 on swap).
        """
        pool = residue_memory_pool

        mock_engine_a = MagicMock()
        mock_engine_a.start = AsyncMock()
        mock_engine_a.stop = AsyncMock()
        mock_engine_a.has_active_requests.return_value = False

        mock_engine_b = MagicMock()
        mock_engine_b.start = AsyncMock()
        mock_engine_b.has_active_requests.return_value = False

        def create_engine(*args, **kwargs):
            if "model-a" in str(kwargs.get("model_name", args[0] if args else "")):
                return mock_engine_a
            return mock_engine_b

        with patch("omlx.engine_pool.BatchedEngine", side_effect=create_engine):
            await pool.get_engine("model-a")
            assert pool.loaded_model_count == 1

            # Swap to model-b: model-a is evicted, but phys_footprint still
            # reports model-a's residue. model-b fits alone, so it must load.
            await pool.get_engine("model-b")

        mock_engine_a.stop.assert_called_once()
        assert pool._entries["model-a"].engine is None
        assert pool._entries["model-b"].engine is not None
        assert pool.loaded_model_count == 1

    @pytest.mark.asyncio
    async def test_high_footprint_without_eviction_still_blocks_first_load(
        self, small_mock_model_dir
    ):
        """Do not discount phys_footprint unless this admission evicted a model.

        A high footprint with no evicted victim may be unrelated process pressure,
        not reclaimable model residue. The committed-baseline retry must not let
        the first model load past the process memory ceiling.
        """
        pool = _make_pool(ceiling=2500)
        pool.discover_models(str(small_mock_model_dir))

        mock_engine = MagicMock()
        mock_engine.start = AsyncMock()

        with (
            patch("omlx.engine_pool.BatchedEngine", return_value=mock_engine) as cls,
            patch("omlx.engine_pool.get_phys_footprint", return_value=2000),
            patch("omlx.engine_pool.mx.get_active_memory", return_value=0),
        ):
            with pytest.raises(InsufficientMemoryError) as exc_info:
                await pool.get_engine("model-a")

        assert exc_info.value.current == 2000
        cls.assert_not_called()
        assert pool.loaded_model_count == 0

    @pytest.mark.asyncio
    async def test_insufficient_memory_all_pinned(self, tight_memory_pool):
        """Test InsufficientMemoryError when all models are pinned."""
        pool = tight_memory_pool

        # Pin model-a
        pool._entries["model-a"].is_pinned = True

        mock_engine = MagicMock()
        mock_engine.start = AsyncMock()

        with patch("omlx.engine_pool.BatchedEngine", return_value=mock_engine):
            # Load pinned model-a
            await pool.get_engine("model-a")

            # Try to load model-b - should fail (can't evict pinned model-a)
            with pytest.raises(InsufficientMemoryError):
                await pool.get_engine("model-b")


class TestCrossModelAdmissionRetry:
    """#1970: a request whose model was evicted by a concurrent cross-model
    load must retry admission instead of failing immediately with 507.

    With a ceiling that admits only one model, a request for resident model-a
    is starved while a concurrent request loads model-b (evicting model-a);
    model-a's admission then finds model-b holding a request lease, so the LRU
    sweep has nothing to evict and used to raise InsufficientMemoryError
    (HTTP 507) even though model-b's lease could still drain. The pool now
    re-attempts admission for a bounded budget, re-acquiring the lock per
    attempt and never sleeping while holding it.
    """

    @pytest.fixture
    def retry_pool(self, small_mock_model_dir, monkeypatch):
        """Ceiling that admits either model alone, never both.

        model-a = 1075 bytes, model-b = 2150 bytes, ceiling = 2500 bytes.
        """
        pool = _make_pool(ceiling=2500)
        pool.discover_models(str(small_mock_model_dir))
        monkeypatch.setattr(
            "omlx.engine_pool.get_phys_footprint",
            lambda: pool._current_model_memory,
        )
        monkeypatch.setattr("omlx.engine_pool.mx.get_active_memory", lambda: 0)
        return pool

    @staticmethod
    def _mock_engine() -> MagicMock:
        engine = MagicMock()
        engine.start = AsyncMock()
        engine.stop = AsyncMock()
        engine.has_active_requests.return_value = False
        return engine

    # A regression that retries where it must fail fast waits for the whole
    # window. A 30 s window and a 5 s limit separate the two on a loaded host.
    SLOW_RETRY_S = 30.0
    FAST_FAIL_LIMIT_S = 5.0

    @classmethod
    def _slow_retry(cls, monkeypatch) -> None:
        monkeypatch.setattr(
            "omlx.engine_pool._ADMISSION_RETRY_BUDGET_S", cls.SLOW_RETRY_S
        )
        monkeypatch.setattr(
            "omlx.engine_pool._ADMISSION_RETRY_BUSY_GRACE_S", cls.SLOW_RETRY_S
        )

    @staticmethod
    def _count_lru_sweeps(pool: EnginePool) -> list[int]:
        """Count admission attempts by counting LRU sweeps."""
        sweeps: list[int] = []
        original = pool._find_lru_victim

        def counting_find():
            sweeps.append(1)
            return original()

        pool._find_lru_victim = counting_find
        return sweeps

    @staticmethod
    def _count_admission_attempts(pool: EnginePool) -> list[int]:
        """Count real admission attempts: a second attempt *is* the retry.

        LRU sweeps are a weak proxy - the competing load sweeps the LRU list
        too - so tests that must prove the loop iterated count this instead.
        """
        attempts: list[int] = []
        original = pool._admit_engine_locked

        async def counting_admit(*args, **kwargs):
            attempts.append(1)
            return await original(*args, **kwargs)

        pool._admit_engine_locked = counting_admit
        return attempts

    def test_may_improve_reads_in_flight_state(self, retry_pool):
        """Only in-flight work justifies a retry: a resident, idle, unpinned
        model is already evictable, so waiting for it changes nothing."""
        pool = retry_pool
        pool._entries["model-a"].engine = self._mock_engine()

        assert pool._admission_may_improve_locked("model-b") is False

        pool._entries["model-b"].is_loading = True
        assert pool._admission_may_improve_locked("model-a") is True
        pool._entries["model-b"].is_loading = False

        pool._entries["model-a"].in_use = 1
        assert pool._admission_may_improve_locked("model-b") is True
        pool._entries["model-a"].in_use = 0

        pool._unloading_models["model-b"] = MagicMock()
        assert pool._admission_may_improve_locked("model-a") is True

    @pytest.mark.asyncio
    async def test_retry_admits_when_competing_model_becomes_evictable(
        self, retry_pool
    ):
        """Unit-level reprex: request for model-a must not 507 while the
        competing request's lease on model-b is still draining."""
        pool = retry_pool
        engine_a = self._mock_engine()
        engine_b = self._mock_engine()
        sweeps = self._count_lru_sweeps(pool)
        attempts = self._count_admission_attempts(pool)

        def create_engine(*args, **kwargs):
            name = str(kwargs.get("model_name", args[0] if args else ""))
            return engine_a if "model-a" in name else engine_b

        with patch("omlx.engine_pool.BatchedEngine", side_effect=create_engine):
            # model-a is resident; the competing request loads model-b under a
            # lease, which evicts model-a to make room.
            await pool.get_engine("model-a")
            await pool.get_engine("model-b", _lease=True)
            assert pool._entries["model-a"].engine is None

            async def drain_competing_lease():
                await asyncio.sleep(0.05)
                await pool.release_engine("model-b")

            drainer = asyncio.create_task(drain_competing_lease())
            engine = await asyncio.wait_for(
                pool.get_engine("model-a", _lease=True), timeout=5.0
            )
            await drainer
            await pool.release_engine("model-a")

        assert engine is engine_a
        assert pool._entries["model-a"].engine is engine_a
        assert pool._entries["model-b"].engine is None
        # A second admission attempt is the proof the retry loop iterated;
        # `sweeps` alone would also grow while the competing load evicts.
        assert len(attempts) >= 2
        assert len(sweeps) >= 2

    @pytest.mark.asyncio
    async def test_parked_request_counts_in_swap_waiting(self, retry_pool):
        """A request parked in admission retry has no engine yet. It must
        show in get_status()["swap_waiting"] until it is admitted."""
        pool = retry_pool
        engine_a = self._mock_engine()
        engine_b = self._mock_engine()
        seen: list[int] = []

        def create_engine(*args, **kwargs):
            name = str(kwargs.get("model_name", args[0] if args else ""))
            return engine_a if "model-a" in name else engine_b

        with patch("omlx.engine_pool.BatchedEngine", side_effect=create_engine):
            await pool.get_engine("model-a")
            await pool.get_engine("model-b", _lease=True)
            assert pool.get_status()["swap_waiting"] == 0

            async def drain_competing_lease():
                await asyncio.sleep(0.05)
                seen.append(pool.get_status()["swap_waiting"])
                await pool.release_engine("model-b")

            drainer = asyncio.create_task(drain_competing_lease())
            await asyncio.wait_for(pool.get_engine("model-a", _lease=True), timeout=5.0)
            await drainer
            await pool.release_engine("model-a")

        assert seen == [1]
        assert pool.get_status()["swap_waiting"] == 0

    @pytest.mark.asyncio
    async def test_swap_waiting_released_when_retry_gives_up(
        self, retry_pool, monkeypatch
    ):
        """The count drops back to 0 when the retry deadline raises."""
        pool = retry_pool
        monkeypatch.setattr("omlx.engine_pool._ADMISSION_RETRY_BUDGET_S", 0.2)
        monkeypatch.setattr("omlx.engine_pool._ADMISSION_RETRY_BUSY_GRACE_S", 0.2)
        engine_a = self._mock_engine()
        engine_b = self._mock_engine()

        def create_engine(*args, **kwargs):
            name = str(kwargs.get("model_name", args[0] if args else ""))
            return engine_a if "model-a" in name else engine_b

        with patch("omlx.engine_pool.BatchedEngine", side_effect=create_engine):
            await pool.get_engine("model-a")
            # The lease on model-b is never released, so model-a cannot load.
            await pool.get_engine("model-b", _lease=True)
            with pytest.raises(InsufficientMemoryError):
                await pool.get_engine("model-a", _lease=True)

        assert pool.get_status()["swap_waiting"] == 0

    @pytest.mark.asyncio
    async def test_quiescent_pool_fails_fast_with_unchanged_message(
        self, retry_pool, monkeypatch
    ):
        """Nothing loading, unloading, or serving means nothing can free the
        memory on its own: fail at once, with the exact pre-existing message."""
        pool = retry_pool
        self._slow_retry(monkeypatch)
        pool._entries["model-a"].is_pinned = True
        engine_a = self._mock_engine()

        with patch("omlx.engine_pool.BatchedEngine", return_value=engine_a):
            await pool.get_engine("model-a")
            started = time.monotonic()
            with pytest.raises(InsufficientMemoryError) as exc_info:
                await pool.get_engine("model-b")
            elapsed = time.monotonic() - started

        expected = (
            "Cannot load model-b: projected memory 3.15KB would exceed the memory "
            "ceiling 2.44KB (current: 1.05KB, model: 2.10KB). Free system memory "
            "or raise memory_guard_tier (safe → balanced → aggressive)."
        )
        assert str(exc_info.value) == expected
        assert exc_info.value.required == 2150
        assert exc_info.value.current == 1075
        assert elapsed < self.FAST_FAIL_LIMIT_S  # no retry: the pool is static

    @pytest.mark.asyncio
    async def test_retry_wait_never_blocks_other_models(self, retry_pool):
        """The retry must release the pool lock while it waits: a request for a
        different, admissible model has to make progress while the first is
        still retry-pending (sleeping under `self._lock` would serialize it)."""
        pool = retry_pool
        engine_a = self._mock_engine()
        engine_b = self._mock_engine()
        engine_c = self._mock_engine()
        model_c_dir = Path(pool._entries["model-a"].model_path).parent / "model-c"
        model_c_dir.mkdir()
        (model_c_dir / "config.json").write_text(json.dumps({"model_type": "llama"}))
        (model_c_dir / "model.safetensors").write_bytes(b"0" * 50)
        pool._entries["model-c"] = EngineEntry(
            model_id="model-c",
            model_path=str(model_c_dir),
            model_type="llm",
            engine_type="batched",
            estimated_size=50,  # fits beside the resident model-b
        )

        def create_engine(*args, **kwargs):
            name = str(kwargs.get("model_name", args[0] if args else ""))
            if "model-a" in name:
                return engine_a
            if "model-c" in name:
                return engine_c
            return engine_b

        with patch("omlx.engine_pool.BatchedEngine", side_effect=create_engine):
            await pool.get_engine("model-a")
            await pool.get_engine("model-b", _lease=True)

            waiter = asyncio.create_task(pool.get_engine("model-a", _lease=True))
            # Let the waiter take its first (refused) attempt and park.
            await asyncio.sleep(0.05)
            assert not waiter.done()

            # A model that needs the admission lock must still complete while
            # the first request is parked between retries. The competing lease
            # drains only after model-c has loaded, so a retry wait that held
            # `self._lock` would park this load until the timeout.
            loaded_c = await asyncio.wait_for(pool.get_engine("model-c"), timeout=5.0)
            assert loaded_c is engine_c
            assert not waiter.done()  # the lease has not drained yet

            await pool.release_engine("model-b")
            loaded_a = await asyncio.wait_for(waiter, timeout=10.0)

        assert loaded_a is engine_a

    @pytest.mark.asyncio
    async def test_model_too_large_is_not_retried(self, retry_pool, monkeypatch):
        """A model that can never fit raises ModelTooLargeError immediately,
        even mid-swap with a hopeful-looking competing lease live."""
        pool = retry_pool
        self._slow_retry(monkeypatch)
        engine_b = self._mock_engine()

        with patch("omlx.engine_pool.BatchedEngine", return_value=engine_b):
            # A competing request holds model-b under a lease — the state the
            # retry loop would otherwise wait on.
            await pool.get_engine("model-b", _lease=True)
            pool._entries["model-a"].estimated_size = 3000  # 3.15KB > 2.44KB

            started = time.monotonic()
            with pytest.raises(ModelTooLargeError):
                await pool.get_engine("model-a")
            elapsed = time.monotonic() - started

        assert elapsed < self.FAST_FAIL_LIMIT_S
        assert pool._entries["model-b"].engine is engine_b

    @pytest.mark.asyncio
    async def test_retry_is_bounded_by_the_busy_grace(self, retry_pool, monkeypatch):
        """The retry loop must terminate. When the only hope is another
        request's lease - possibly a minutes-long generation - the wait is
        capped by the busy grace, not the full budget."""
        pool = retry_pool
        engine_a = self._mock_engine()

        # Hope that never resolves, whatever the pool state.
        monkeypatch.setattr(
            pool, "_admission_hope_kind_locked", lambda model_id: "busy"
        )
        monkeypatch.setattr("omlx.engine_pool._ADMISSION_RETRY_BUDGET_S", 30.0)
        monkeypatch.setattr("omlx.engine_pool._ADMISSION_RETRY_BUSY_GRACE_S", 0.2)

        with patch("omlx.engine_pool.BatchedEngine", return_value=engine_a):
            await pool.get_engine("model-a", _lease=True)
            started = time.monotonic()
            with pytest.raises(InsufficientMemoryError):
                await pool.get_engine("model-b")
            elapsed = time.monotonic() - started

        assert 0.2 <= elapsed < 5.0  # bounded by the grace, not by the 30 s budget

    @pytest.mark.asyncio
    async def test_load_hope_gets_the_full_budget(self, retry_pool, monkeypatch):
        """A load or unload in flight settles in seconds, so it earns the full
        budget rather than the short busy grace."""
        pool = retry_pool
        engine_a = self._mock_engine()

        monkeypatch.setattr(
            pool, "_admission_hope_kind_locked", lambda model_id: "load"
        )
        monkeypatch.setattr("omlx.engine_pool._ADMISSION_RETRY_BUDGET_S", 0.6)
        monkeypatch.setattr("omlx.engine_pool._ADMISSION_RETRY_BUSY_GRACE_S", 0.1)

        with patch("omlx.engine_pool.BatchedEngine", return_value=engine_a):
            await pool.get_engine("model-a", _lease=True)
            started = time.monotonic()
            with pytest.raises(InsufficientMemoryError):
                await pool.get_engine("model-b")
            elapsed = time.monotonic() - started

        assert 0.6 <= elapsed < 10.0  # past the grace, up to the full budget

    @pytest.mark.asyncio
    async def test_model_not_found_is_not_retried(self, retry_pool, monkeypatch):
        """A model that vanished mid-retry propagates, it is never waited on."""
        pool = retry_pool
        self._slow_retry(monkeypatch)
        pool._entries["model-a"].is_pinned = True
        engine_a = self._mock_engine()
        monkeypatch.setattr(
            pool, "_admission_hope_kind_locked", lambda model_id: "load"
        )

        with patch("omlx.engine_pool.BatchedEngine", return_value=engine_a):
            await pool.get_engine("model-a")
            started = time.monotonic()
            with pytest.raises(ModelNotFoundError):
                await pool.get_engine("no-such-model")
            elapsed = time.monotonic() - started

        assert elapsed < self.FAST_FAIL_LIMIT_S

    @staticmethod
    def _add_small_model(pool: EnginePool, name: str, size: int = 50) -> None:
        model_dir = Path(pool._entries["model-a"].model_path).parent / name
        model_dir.mkdir()
        (model_dir / "config.json").write_text(json.dumps({"model_type": "llama"}))
        (model_dir / "model.safetensors").write_bytes(b"0" * size)
        pool._entries[name] = EngineEntry(
            model_id=name,
            model_path=str(model_dir),
            model_type="llm",
            engine_type="batched",
            estimated_size=size,
        )

    @pytest.mark.asyncio
    async def test_swap_wait_timeout_defaults_to_builtin_window(
        self, retry_pool, monkeypatch
    ):
        pool = retry_pool
        assert pool._swap_wait_timeout_s == 0.0
        monkeypatch.setattr(
            pool, "_admission_hope_kind_locked", lambda model_id: "busy"
        )
        monkeypatch.setattr("omlx.engine_pool._ADMISSION_RETRY_BUDGET_S", 30.0)
        monkeypatch.setattr("omlx.engine_pool._ADMISSION_RETRY_BUSY_GRACE_S", 0.2)

        with patch("omlx.engine_pool.BatchedEngine", return_value=self._mock_engine()):
            await pool.get_engine("model-a", _lease=True)
            started = time.monotonic()
            with pytest.raises(InsufficientMemoryError):
                await pool.get_engine("model-b")
            elapsed = time.monotonic() - started

        assert 0.2 <= elapsed < 5.0

    @pytest.mark.asyncio
    async def test_swap_wait_timeout_replaces_busy_grace(self, retry_pool, monkeypatch):
        pool = retry_pool
        pool.configure_swap_wait_timeout(0.6)
        monkeypatch.setattr(
            pool, "_admission_hope_kind_locked", lambda model_id: "busy"
        )
        monkeypatch.setattr("omlx.engine_pool._ADMISSION_RETRY_BUDGET_S", 30.0)
        monkeypatch.setattr("omlx.engine_pool._ADMISSION_RETRY_BUSY_GRACE_S", 0.1)

        with patch("omlx.engine_pool.BatchedEngine", return_value=self._mock_engine()):
            await pool.get_engine("model-a", _lease=True)
            started = time.monotonic()
            with pytest.raises(InsufficientMemoryError):
                await pool.get_engine("model-b")
            elapsed = time.monotonic() - started

        assert 0.6 <= elapsed < 5.0

    def test_configure_swap_wait_timeout_clamps(self, retry_pool):
        pool = retry_pool
        for value, expected in [(-5, 0.0), (None, 0.0), ("x", 0.0), (99999, 3600.0)]:
            pool.configure_swap_wait_timeout(value)
            assert pool._swap_wait_timeout_s == expected

    @pytest.mark.asyncio
    async def test_pinned_floor_fails_fast_without_retry_or_eviction(
        self, retry_pool, monkeypatch
    ):
        """Pinned models alone leave no room for model-b: no wait, and the
        idle model-c must not be evicted for nothing."""
        pool = retry_pool
        self._slow_retry(monkeypatch)
        pool._entries["model-a"].is_pinned = True
        self._add_small_model(pool, "model-c")
        monkeypatch.setattr(
            pool, "_admission_hope_kind_locked", lambda model_id: "busy"
        )

        with patch("omlx.engine_pool.BatchedEngine", return_value=self._mock_engine()):
            await pool.get_engine("model-a")
            await pool.get_engine("model-c")
            started = time.monotonic()
            with pytest.raises(InsufficientMemoryError):
                await pool.get_engine("model-b")
            elapsed = time.monotonic() - started

        assert elapsed < self.FAST_FAIL_LIMIT_S
        assert pool._entries["model-c"].engine is not None

    @pytest.mark.asyncio
    async def test_too_large_fails_before_evicting_idle_models(self, retry_pool):
        pool = retry_pool
        with patch("omlx.engine_pool.BatchedEngine", return_value=self._mock_engine()):
            await pool.get_engine("model-b")
            pool._entries["model-a"].estimated_size = 3000  # 3.15KB > 2.44KB
            with pytest.raises(ModelTooLargeError):
                await pool.get_engine("model-a")

        assert pool._entries["model-b"].engine is not None

    @pytest.mark.asyncio
    async def test_never_fits_check_defers_to_rechecks_when_dynamic_ceiling_binds(
        self, retry_pool, monkeypatch
    ):
        pool = retry_pool
        monkeypatch.setattr(pool, "_dynamic_ceiling_binds", lambda: True)
        monkeypatch.setattr("omlx.engine_pool._ADMISSION_CEILING_RECHECK_S", 0.01)
        with patch("omlx.engine_pool.BatchedEngine", return_value=self._mock_engine()):
            await pool.get_engine("model-b")
            pool._entries["model-a"].estimated_size = 3000
            with pytest.raises(ModelTooLargeError):
                await pool.get_engine("model-a")

        # The late path is unchanged: it evicts first, then refuses.
        assert pool._entries["model-b"].engine is None

    @pytest.mark.asyncio
    async def test_retry_attempts_skip_ceiling_rechecks(self, retry_pool, monkeypatch):
        pool = retry_pool
        monkeypatch.setattr(
            pool, "_admission_hope_kind_locked", lambda model_id: "busy"
        )
        monkeypatch.setattr("omlx.engine_pool._ADMISSION_RETRY_BUSY_GRACE_S", 0.2)
        calls: list[bool] = []
        original = pool._admit_engine_locked

        async def recording_admit(*args, **kwargs):
            calls.append(kwargs["allow_ceiling_rechecks"])
            return await original(*args, **kwargs)

        pool._admit_engine_locked = recording_admit

        with patch("omlx.engine_pool.BatchedEngine", return_value=self._mock_engine()):
            await pool.get_engine("model-a", _lease=True)
            calls.clear()
            with pytest.raises(InsufficientMemoryError):
                await pool.get_engine("model-b")

        assert len(calls) >= 2
        assert calls[0] is True
        assert all(c is False for c in calls[1:])

    @pytest.mark.asyncio
    async def test_retry_after_foreign_unload_uses_committed_baseline(
        self, retry_pool, monkeypatch
    ):
        """An unload by another request leaves footprint residue that the
        committed baseline must ignore for a request that was waiting."""
        pool = retry_pool
        # Residue shows up only once an unload has completed.
        monkeypatch.setattr(
            "omlx.engine_pool.get_phys_footprint",
            lambda: pool._current_model_memory
            + (1500 if pool._unload_epoch > 0 else 0),
        )
        engine_a = self._mock_engine()
        engine_b = self._mock_engine()

        def create_engine(*args, **kwargs):
            name = str(kwargs.get("model_name", args[0] if args else ""))
            return engine_a if "model-a" in name else engine_b

        with patch("omlx.engine_pool.BatchedEngine", side_effect=create_engine):
            await pool.get_engine("model-b", _lease=True)
            waiter = asyncio.create_task(pool.get_engine("model-a", _lease=True))
            await asyncio.sleep(0.15)
            assert not waiter.done()

            # No yield between the lease drop and the unload taking the lock,
            # so the waiter cannot evict model-b itself first.
            pool._entries["model-b"].in_use = 0
            assert await pool.unload_if_idle_unpinned("model-b") is True

            engine = await asyncio.wait_for(waiter, timeout=5.0)

        assert engine is engine_a

    @pytest.mark.asyncio
    async def test_cancelled_waiter_leaves_no_state(self, retry_pool):
        """Cancelling a request parked between retries releases the lock and
        leaves lease counts unchanged."""
        pool = retry_pool
        self._add_small_model(pool, "model-c")

        with patch("omlx.engine_pool.BatchedEngine", return_value=self._mock_engine()):
            await pool.get_engine("model-b", _lease=True)
            waiter = asyncio.create_task(pool.get_engine("model-a", _lease=True))
            await asyncio.sleep(0.15)
            assert not waiter.done()

            waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter

            assert not pool._lock.locked()
            assert pool._entries["model-a"].in_use == 0
            assert pool._entries["model-a"].engine is None
            assert pool._entries["model-b"].in_use == 1
            await asyncio.wait_for(pool.get_engine("model-c"), timeout=5.0)
            await pool.release_engine("model-b")

    @pytest.mark.asyncio
    async def test_waiter_does_not_load_after_shutdown(self, retry_pool):
        """A request parked between retries must not load a model once
        shutdown() has unloaded the pool."""
        pool = retry_pool

        with (
            patch("omlx.engine_pool.BatchedEngine", return_value=self._mock_engine()),
            patch("omlx.engine_pool.shutdown_mlx_executor"),
        ):
            await pool.get_engine("model-b", _lease=True)
            waiter = asyncio.create_task(pool.get_engine("model-a", _lease=True))
            await asyncio.sleep(0.15)
            assert not waiter.done()

            pool._entries["model-b"].in_use = 0
            await pool.shutdown()
            with pytest.raises(ModelUnavailableError):
                await asyncio.wait_for(waiter, timeout=5.0)

        assert pool._entries["model-a"].engine is None
        assert pool._entries["model-b"].engine is None

    @pytest.mark.asyncio
    async def test_retry_that_evicts_still_rechecks_ceiling(
        self, retry_pool, monkeypatch
    ):
        """A retry attempt skips the ceiling rechecks only when it evicted
        nothing: after its own eviction the dynamic ceiling can read low."""
        pool = retry_pool
        self._add_small_model(pool, "model-c")
        pool._entries["model-c"].is_pinned = True
        monkeypatch.setattr(pool, "_dynamic_ceiling_binds", lambda: True)
        monkeypatch.setattr("omlx.engine_pool._ADMISSION_CEILING_RECHECK_S", 0)
        engine_a = self._mock_engine()

        def create_engine(*args, **kwargs):
            name = str(kwargs.get("model_name", args[0] if args else ""))
            return engine_a if "model-a" in name else self._mock_engine()

        with patch("omlx.engine_pool.BatchedEngine", side_effect=create_engine):
            await pool.get_engine("model-c")
            await pool.get_engine("model-b")
            # The ceiling reads low until model-b is gone, then recovers.
            pool._get_final_ceiling = lambda: (
                1100 if pool._entries["model-b"].engine is not None else 2500
            )
            async with pool._lock:
                engine = await pool._admit_engine_locked(
                    "model-a",
                    force_lm=False,
                    _lease=False,
                    runtime_settings=None,
                    allow_ceiling_rechecks=False,
                )

        assert engine is engine_a
        assert pool._entries["model-b"].engine is None

    @pytest.mark.asyncio
    async def test_busy_pinned_only_blocker_fails_fast(self, retry_pool, monkeypatch):
        """A leased pinned model cannot be evicted, so waiting for it is
        pointless: fail at once instead of burning the busy window."""
        pool = retry_pool
        self._slow_retry(monkeypatch)
        pool._entries["model-a"].is_pinned = True
        self._add_small_model(pool, "model-c")
        footprint = {"value": 0}
        monkeypatch.setattr(
            "omlx.engine_pool.get_phys_footprint", lambda: footprint["value"]
        )

        with patch("omlx.engine_pool.BatchedEngine", return_value=self._mock_engine()):
            await pool.get_engine("model-a", _lease=True)
            footprint["value"] = 2490
            started = time.monotonic()
            with pytest.raises(InsufficientMemoryError):
                await pool.get_engine("model-c")
            elapsed = time.monotonic() - started

        assert elapsed < self.FAST_FAIL_LIMIT_S


class TestExclusiveGroup:
    """exclusive_group: loading a model unloads idle same-group models and
    waits (bounded, 409 on timeout) for busy ones."""

    # Wake-up tests set every fallback delay to 30 s or more, so only the
    # notify can finish inside this limit. A normal wake takes milliseconds.
    NOTIFY_WAKE_LIMIT_S = 5.0

    def _pool(self, small_mock_model_dir, monkeypatch, groups, ceiling=None):
        pool = _make_pool(ceiling=ceiling)
        pool.discover_models(str(small_mock_model_dir))
        pool._settings_manager = SimpleNamespace(
            get_settings=lambda mid: SimpleNamespace(exclusive_group=groups.get(mid)),
            get_exposed_profile_runtime_settings=lambda mid: [],
        )
        monkeypatch.setattr(
            "omlx.engine_pool.get_phys_footprint",
            lambda: pool._current_model_memory,
        )
        monkeypatch.setattr("omlx.engine_pool.mx.get_active_memory", lambda: 0)
        return pool

    @staticmethod
    def _mock_engine() -> MagicMock:
        engine = MagicMock()
        engine.start = AsyncMock()
        engine.stop = AsyncMock()
        engine.has_active_requests.return_value = False
        return engine

    @pytest.mark.asyncio
    async def test_idle_member_unloaded_even_when_memory_fits(
        self, small_mock_model_dir, monkeypatch, caplog
    ):
        groups = {"model-a": "g", "model-b": "g"}
        pool = self._pool(small_mock_model_dir, monkeypatch, groups, ceiling=10**9)
        with patch(
            "omlx.engine_pool.BatchedEngine",
            side_effect=lambda *a, **k: self._mock_engine(),
        ):
            await pool.get_engine("model-a")
            with caplog.at_level(logging.INFO, logger="omlx.engine_pool"):
                await pool.get_engine("model-b")
        assert pool._entries["model-a"].engine is None
        assert pool._entries["model-b"].engine is not None
        assert (
            "Evicting 'model-a' for exclusive group 'g' before loading 'model-b'"
            in caplog.text
        )

    @pytest.mark.asyncio
    async def test_busy_member_makes_b_wait_then_swap(
        self, small_mock_model_dir, monkeypatch
    ):
        groups = {"model-a": "g", "model-b": "g"}
        pool = self._pool(small_mock_model_dir, monkeypatch, groups)
        with patch(
            "omlx.engine_pool.BatchedEngine",
            side_effect=lambda *a, **k: self._mock_engine(),
        ):
            await pool.get_engine("model-a", _lease=True)

            async def release_later():
                await asyncio.sleep(0.1)
                await pool.release_engine("model-a")

            task = asyncio.create_task(release_later())
            await asyncio.wait_for(pool.get_engine("model-b"), timeout=5.0)
            await task
        assert pool._entries["model-a"].engine is None
        assert pool._entries["model-b"].engine is not None

    @pytest.mark.asyncio
    async def test_member_leased_during_group_unload_is_not_unloaded(
        self, small_mock_model_dir, monkeypatch
    ):
        groups: dict[str, str] = {}
        pool = self._pool(small_mock_model_dir, monkeypatch, groups)
        self._add_model_c(small_mock_model_dir, pool)
        unloaded: list[tuple[str, int]] = []
        original_unload = pool._unload_engine

        async def unload_with_lease(mid, **kwargs):
            unloaded.append((mid, pool._entries[mid].in_use))
            if mid == "model-a":
                # Drain marks keep the fast path off the remaining members
                # while A unloads, so no lease can start on model-b.
                assert pool._acquire_loaded_engine("model-b", False, True, None) is None
            await original_unload(mid, **kwargs)

        with patch(
            "omlx.engine_pool.BatchedEngine",
            side_effect=lambda *a, **k: self._mock_engine(),
        ):
            await pool.get_engine("model-a")
            await pool.get_engine("model-b")
            groups.update({"model-a": "g", "model-b": "g", "model-c": "g"})
            pool._unload_engine = unload_with_lease
            await asyncio.wait_for(pool.get_engine("model-c"), timeout=5.0)

        assert [mid for mid, _ in unloaded] == ["model-a", "model-b"]
        assert all(in_use == 0 for _, in_use in unloaded)
        assert pool._entries["model-b"].engine is None
        assert pool._entries["model-c"].engine is not None
        assert pool._entries["model-b"].drain_ticket is None

    @pytest.mark.asyncio
    async def test_busy_member_timeout_raises_busy_409(
        self, small_mock_model_dir, monkeypatch
    ):
        groups = {"model-a": "g", "model-b": "g"}
        pool = self._pool(small_mock_model_dir, monkeypatch, groups)
        monkeypatch.setattr("omlx.engine_pool._ADMISSION_RETRY_BUSY_GRACE_S", 0.2)
        with patch(
            "omlx.engine_pool.BatchedEngine",
            side_effect=lambda *a, **k: self._mock_engine(),
        ):
            await pool.get_engine("model-a", _lease=True)
            started = time.monotonic()
            with pytest.raises(ModelBusyError) as exc_info:
                await pool.get_engine("model-b")
            elapsed = time.monotonic() - started
        assert elapsed >= 0.2
        assert str(exc_info.value) == (
            "Cannot load 'model-b': exclusive group 'g' member 'model-a' is busy"
        )
        assert pool._entries["model-a"].engine is not None
        assert pool._entries["model-a"].pending_unload_reason is None

    @pytest.mark.asyncio
    async def test_swap_wait_timeout_bounds_group_wait(
        self, small_mock_model_dir, monkeypatch
    ):
        groups = {"model-a": "g", "model-b": "g"}
        pool = self._pool(small_mock_model_dir, monkeypatch, groups)
        pool.configure_swap_wait_timeout(0.5)
        monkeypatch.setattr("omlx.engine_pool._ADMISSION_RETRY_BUSY_GRACE_S", 0.1)
        with patch(
            "omlx.engine_pool.BatchedEngine",
            side_effect=lambda *a, **k: self._mock_engine(),
        ):
            await pool.get_engine("model-a", _lease=True)
            started = time.monotonic()
            with pytest.raises(ModelBusyError):
                await pool.get_engine("model-b")
            elapsed = time.monotonic() - started
        assert elapsed >= 0.5

    @pytest.mark.asyncio
    async def test_pinned_member_not_affected(self, small_mock_model_dir, monkeypatch):
        groups = {"model-a": "g", "model-b": "g"}
        pool = self._pool(small_mock_model_dir, monkeypatch, groups)
        pool._entries["model-a"].is_pinned = True
        with patch(
            "omlx.engine_pool.BatchedEngine",
            side_effect=lambda *a, **k: self._mock_engine(),
        ):
            await pool.get_engine("model-a", _lease=True)
            await pool.get_engine("model-b")
        assert pool._entries["model-a"].engine is not None
        assert pool._entries["model-b"].engine is not None

    @pytest.mark.asyncio
    async def test_pinned_b_ignores_group(self, small_mock_model_dir, monkeypatch):
        groups = {"model-a": "g", "model-b": "g"}
        pool = self._pool(small_mock_model_dir, monkeypatch, groups)
        pool._entries["model-b"].is_pinned = True
        with patch(
            "omlx.engine_pool.BatchedEngine",
            side_effect=lambda *a, **k: self._mock_engine(),
        ):
            await pool.get_engine("model-a", _lease=True)
            await pool.get_engine("model-b")
        assert pool._entries["model-a"].engine is not None
        assert pool._entries["model-b"].engine is not None

    @pytest.mark.asyncio
    async def test_other_group_and_none_untouched(
        self, small_mock_model_dir, monkeypatch
    ):
        groups = {"model-a": "g", "model-b": "h"}
        pool = self._pool(small_mock_model_dir, monkeypatch, groups)
        with patch(
            "omlx.engine_pool.BatchedEngine",
            side_effect=lambda *a, **k: self._mock_engine(),
        ):
            await pool.get_engine("model-a")
            await pool.get_engine("model-b")
            assert pool._entries["model-a"].engine is not None
            groups.clear()
            await pool.get_engine("model-b")
        assert pool._entries["model-a"].engine is not None

    @pytest.mark.asyncio
    async def test_never_fits_b_does_not_unload_member(
        self, small_mock_model_dir, monkeypatch
    ):
        groups = {"model-a": "g", "model-b": "g"}
        # model-b is 2150 bytes, model-a 1075: b can never fit under 1500.
        pool = self._pool(small_mock_model_dir, monkeypatch, groups, ceiling=1500)
        with patch(
            "omlx.engine_pool.BatchedEngine",
            side_effect=lambda *a, **k: self._mock_engine(),
        ):
            await pool.get_engine("model-a")
            with pytest.raises(ModelTooLargeError):
                await pool.get_engine("model-b")
        assert pool._entries["model-a"].engine is not None

    @pytest.mark.asyncio
    async def test_group_change_applies_at_next_admission(
        self, small_mock_model_dir, monkeypatch
    ):
        groups = {"model-a": "g", "model-b": "h"}
        pool = self._pool(small_mock_model_dir, monkeypatch, groups)
        with patch(
            "omlx.engine_pool.BatchedEngine",
            side_effect=lambda *a, **k: self._mock_engine(),
        ):
            await pool.get_engine("model-a")
            await pool.get_engine("model-b")
            assert pool._entries["model-a"].engine is not None
            await pool._unload_engine("model-b")
            groups["model-b"] = "g"
            await pool.get_engine("model-b")
        assert pool._entries["model-a"].engine is None

    @pytest.mark.asyncio
    async def test_group_step_runs_with_guard_off(
        self, small_mock_model_dir, monkeypatch
    ):
        groups = {"model-a": "g", "model-b": "g"}
        pool = self._pool(small_mock_model_dir, monkeypatch, groups, ceiling=None)
        assert pool._get_final_ceiling() == 0
        with patch(
            "omlx.engine_pool.BatchedEngine",
            side_effect=lambda *a, **k: self._mock_engine(),
        ):
            await pool.get_engine("model-a")
            await pool.get_engine("model-b")
        assert pool._entries["model-a"].engine is None

    def test_group_none_for_mock_settings_manager(self):
        pool = _make_pool()
        pool._settings_manager = MagicMock()
        assert pool._exclusive_group_for("model-a") is None

    # ---- Splash members (external process) -------------------------------

    @staticmethod
    def _splash_member(pool, tmp_path, model_id, busy):
        """Make ``model_id`` a resident Splash engine. ``busy[0]`` is its
        has_active_requests() value. Returns the AsyncMock that replaces stop()."""
        from tests.test_splash_engine import _engine as splash_engine

        engine = splash_engine(tmp_path / "splash")
        engine.has_active_requests = lambda: busy[0]
        engine.stop = AsyncMock()
        entry = pool._entries[model_id]
        entry.engine = engine
        entry.actual_size = entry.estimated_size
        pool._current_model_memory += entry.estimated_size
        return engine.stop

    @pytest.mark.asyncio
    async def test_busy_splash_member_makes_b_wait_then_unloads_its_process(
        self, small_mock_model_dir, tmp_path, monkeypatch, caplog
    ):
        groups = {"model-a": "g", "model-b": "g"}
        pool = self._pool(small_mock_model_dir, monkeypatch, groups)
        pool.configure_swap_wait_timeout(5.0)
        busy = [True]
        stop = self._splash_member(pool, tmp_path, "model-a", busy)
        epoch = pool._unload_epoch
        with (
            self._engines(),
            caplog.at_level(logging.INFO, logger="omlx.engine_pool"),
        ):
            waiter = asyncio.create_task(pool.get_engine("model-b"))
            await asyncio.sleep(0.3)
            assert not waiter.done()
            assert pool._entries["model-a"].engine is not None
            stop.assert_not_awaited()
            busy[0] = False
            await asyncio.wait_for(waiter, timeout=5.0)
        stop.assert_awaited_once()
        assert pool._entries["model-a"].engine is None
        assert pool._entries["model-b"].engine is not None
        assert pool._unload_epoch == epoch + 1
        assert "Admission for 'model-b' refused" in caplog.text
        assert "Unloaded Splash model: model-a, released its process" in caplog.text

    @pytest.mark.asyncio
    async def test_quiet_pool_with_pinned_splash_model_fails_fast(
        self, small_mock_model_dir, tmp_path, monkeypatch
    ):
        # model-a 1075 + model-b 2150 bytes do not fit under 2500.
        pool = self._pool(small_mock_model_dir, monkeypatch, {}, ceiling=2500)
        pool.configure_swap_wait_timeout(30.0)
        pool._entries["model-a"].is_pinned = True
        stop = self._splash_member(pool, tmp_path, "model-a", [False])
        started = time.monotonic()
        with self._engines():
            with pytest.raises(InsufficientMemoryError):
                await pool.get_engine("model-b")
        assert time.monotonic() - started < 2.0
        stop.assert_not_awaited()
        assert pool._entries["model-a"].engine is not None
        assert pool._entries["model-b"].engine is None

    @pytest.mark.asyncio
    async def test_splash_unload_bumps_unload_epoch(
        self, small_mock_model_dir, tmp_path, monkeypatch
    ):
        pool = self._pool(small_mock_model_dir, monkeypatch, {})
        self._splash_member(pool, tmp_path, "model-a", [False])
        epoch = pool._unload_epoch
        await pool._unload_engine("model-a")
        assert pool._unload_epoch == epoch + 1
        assert pool._current_model_memory == 0

    # ---- draining (#1855) -------------------------------------------------

    @staticmethod
    def _add_model_c(model_dir, pool):
        model_c = model_dir / "model-c"
        model_c.mkdir()
        (model_c / "config.json").write_text(json.dumps({"model_type": "llama"}))
        (model_c / "model.safetensors").write_bytes(b"0" * 50)
        pool.discover_models(str(model_dir))

    def _engines(self):
        return patch(
            "omlx.engine_pool.BatchedEngine",
            side_effect=lambda *a, **k: self._mock_engine(),
        )

    @staticmethod
    async def _stop(*tasks):
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    @pytest.mark.asyncio
    async def test_draining_member_refuses_new_fast_path_lease(
        self, small_mock_model_dir, monkeypatch
    ):
        groups = {"model-a": "g", "model-b": "g"}
        pool = self._pool(small_mock_model_dir, monkeypatch, groups)
        with self._engines():
            await pool.get_engine("model-a", _lease=True)
            waiter = asyncio.create_task(pool.get_engine("model-b"))
            await asyncio.sleep(0.1)
            try:
                assert pool._acquire_loaded_engine("model-a", False, True, None) is None
                status = {m["id"]: m for m in pool.get_status()["models"]}
                assert status["model-a"]["draining"] is True
                assert status["model-b"]["exclusive_waiters"] == 1
                entry = pool._entries["model-a"]
                assert entry.pending_unload_reason is None
                assert pool.is_abort_requested("model-a") is False
                assert pool._find_pending_unload_ready_locked() is None
            finally:
                await self._stop(waiter)

    @pytest.mark.asyncio
    async def test_new_a_request_queues_behind_b_then_swaps_back(
        self, small_mock_model_dir, monkeypatch
    ):
        groups = {"model-a": "g", "model-b": "g"}
        pool = self._pool(small_mock_model_dir, monkeypatch, groups)
        monkeypatch.setattr("omlx.engine_pool._ADMISSION_RETRY_BUSY_GRACE_S", 5.0)
        order: list[str] = []
        with self._engines():
            await pool.get_engine("model-a", _lease=True)

            async def request_b():
                engine = await pool.get_engine("model-b")
                order.append("b")
                assert pool._entries["model-a"].engine is None
                return engine

            async def request_a2():
                engine = await pool.get_engine("model-a", _lease=True)
                order.append("a2")
                return engine

            task_b = asyncio.create_task(request_b())
            await asyncio.sleep(0.05)
            task_a2 = asyncio.create_task(request_a2())
            await asyncio.sleep(0.2)
            assert not task_a2.done()
            await pool.release_engine("model-a")
            await asyncio.wait_for(task_b, timeout=5.0)
            await asyncio.wait_for(task_a2, timeout=5.0)
        assert order == ["b", "a2"]
        assert pool._entries["model-a"].engine is not None
        assert pool._entries["model-b"].engine is None

    @pytest.mark.asyncio
    async def test_overlapping_a_traffic_does_not_starve_b(
        self, small_mock_model_dir, monkeypatch
    ):
        groups = {"model-a": "g", "model-b": "g"}
        pool = self._pool(small_mock_model_dir, monkeypatch, groups)
        monkeypatch.setattr("omlx.engine_pool._ADMISSION_RETRY_BUSY_GRACE_S", 60.0)

        async def a_request():
            try:
                await pool.get_engine("model-a", _lease=True)
            except ModelBusyError:
                return
            await asyncio.sleep(0.2)
            await pool.release_engine("model-a")

        with self._engines():
            await pool.get_engine("model-a", _lease=True)
            a_tasks: list[asyncio.Task] = []

            async def traffic():
                # Nominal 30 s of overlapping A traffic. A starved B can only
                # load after it ends, and wait_for below gives up at 10 s.
                for _ in range(600):
                    a_tasks.append(asyncio.create_task(a_request()))
                    await asyncio.sleep(0.05)

            gen = asyncio.create_task(traffic())
            await asyncio.sleep(0.1)
            task_b = asyncio.create_task(pool.get_engine("model-b"))
            await asyncio.sleep(0.15)
            await pool.release_engine("model-a")
            try:
                engine = await asyncio.wait_for(task_b, timeout=10.0)
                traffic_running = not gen.done()
            finally:
                await self._stop(gen)
                await asyncio.gather(*a_tasks, return_exceptions=True)
        assert engine is not None
        assert traffic_running  # B got in while A traffic was still arriving
        assert pool.is_abort_requested("model-a") is False

    @pytest.mark.asyncio
    async def test_b_timeout_clears_drain_and_releases_queued_a(
        self, small_mock_model_dir, monkeypatch
    ):
        groups = {"model-a": "g", "model-b": "g"}
        pool = self._pool(small_mock_model_dir, monkeypatch, groups)
        monkeypatch.setattr("omlx.engine_pool._ADMISSION_RETRY_BUSY_GRACE_S", 0.3)
        with self._engines():
            engine_a = await pool.get_engine("model-a", _lease=True)
            task_b = asyncio.create_task(pool.get_engine("model-b"))
            await asyncio.sleep(0.1)
            task_a2 = asyncio.create_task(pool.get_engine("model-a", _lease=True))
            await asyncio.sleep(0.1)
            assert not task_a2.done()
            with pytest.raises(ModelBusyError):
                await task_b
            assert await asyncio.wait_for(task_a2, timeout=0.4) is engine_a
        status = {m["id"]: m for m in pool.get_status()["models"]}
        assert status["model-a"]["draining"] is False
        assert pool._entries["model-a"].drain_ticket is None
        assert pool._group_queues == {}
        assert pool._entries["model-a"].engine is engine_a

    @pytest.mark.asyncio
    async def test_only_head_ticket_runs_admission(
        self, small_mock_model_dir, monkeypatch
    ):
        groups = {"model-a": "g", "model-b": "g", "model-c": "g"}
        pool = self._pool(small_mock_model_dir, monkeypatch, groups)
        self._add_model_c(small_mock_model_dir, pool)
        monkeypatch.setattr("omlx.engine_pool._ADMISSION_RETRY_BUSY_GRACE_S", 5.0)
        admitted: list[str] = []
        original = pool._admit_engine_locked

        async def spy(model_id, **kwargs):
            admitted.append(model_id)
            return await original(model_id, **kwargs)

        with self._engines():
            await pool.get_engine("model-a", _lease=True)
            pool._admit_engine_locked = spy
            task_b = asyncio.create_task(pool.get_engine("model-b"))
            await asyncio.sleep(0.05)
            task_c = asyncio.create_task(pool.get_engine("model-c"))
            await asyncio.sleep(0.5)
            try:
                assert "model-b" in admitted
                assert "model-c" not in admitted
                await pool.release_engine("model-a")
                await asyncio.wait_for(task_b, timeout=5.0)
                await asyncio.wait_for(task_c, timeout=5.0)
            finally:
                await self._stop(task_b, task_c)
        assert pool._entries["model-c"].engine is not None

    @pytest.mark.asyncio
    async def test_cancelled_head_clears_drain(self, small_mock_model_dir, monkeypatch):
        groups = {"model-a": "g", "model-b": "g"}
        pool = self._pool(small_mock_model_dir, monkeypatch, groups)
        with self._engines():
            await pool.get_engine("model-a", _lease=True)
            task_b = asyncio.create_task(pool.get_engine("model-b"))
            await asyncio.sleep(0.1)
            assert pool._acquire_loaded_engine("model-a", False, False, None) is None
            task_b.cancel()
            await asyncio.gather(task_b, return_exceptions=True)
            engine = pool._acquire_loaded_engine("model-a", False, False, None)
        assert engine is pool._entries["model-a"].engine
        assert pool._group_queues == {}

    @pytest.mark.asyncio
    async def test_pin_drained_member_mid_wait_serves_queued_requests(
        self, small_mock_model_dir, monkeypatch
    ):
        groups = {"model-a": "g", "model-b": "g"}
        pool = self._pool(small_mock_model_dir, monkeypatch, groups)
        monkeypatch.setattr("omlx.engine_pool._ADMISSION_RETRY_BUSY_GRACE_S", 5.0)
        with self._engines():
            engine_a = await pool.get_engine("model-a", _lease=True)
            task_b = asyncio.create_task(pool.get_engine("model-b"))
            await asyncio.sleep(0.05)
            task_a2 = asyncio.create_task(pool.get_engine("model-a", _lease=True))
            await asyncio.sleep(0.1)
            try:
                assert not task_a2.done()
                pool.set_pinned("model-a", True)
                assert await asyncio.wait_for(task_a2, timeout=0.5) is engine_a
                await asyncio.wait_for(task_b, timeout=2.0)
            finally:
                await self._stop(task_b, task_a2)
        assert pool._entries["model-a"].engine is engine_a
        assert pool._entries["model-b"].engine is not None

    @pytest.mark.asyncio
    async def test_pin_waiter_mid_wait_drops_ticket(
        self, small_mock_model_dir, monkeypatch
    ):
        groups = {"model-a": "g", "model-b": "g"}
        pool = self._pool(small_mock_model_dir, monkeypatch, groups)
        monkeypatch.setattr("omlx.engine_pool._ADMISSION_RETRY_BUSY_GRACE_S", 5.0)
        with self._engines():
            await pool.get_engine("model-a", _lease=True)
            task_b = asyncio.create_task(pool.get_engine("model-b"))
            await asyncio.sleep(0.1)
            try:
                assert pool._entries["model-a"].drain_ticket is not None
                pool.set_pinned("model-b", True)
                await asyncio.wait_for(task_b, timeout=1.0)
            finally:
                await self._stop(task_b)
        assert pool._group_queues == {}
        assert pool._entries["model-a"].drain_ticket is None
        assert pool._entries["model-a"].engine is not None
        assert pool._entries["model-b"].engine is not None

    @pytest.mark.asyncio
    async def test_group_change_of_drained_member_mid_wait(
        self, small_mock_model_dir, monkeypatch
    ):
        groups = {"model-a": "g", "model-b": "g"}
        pool = self._pool(small_mock_model_dir, monkeypatch, groups)
        monkeypatch.setattr("omlx.engine_pool._ADMISSION_RETRY_BUSY_GRACE_S", 5.0)
        with self._engines():
            engine_a = await pool.get_engine("model-a", _lease=True)
            task_b = asyncio.create_task(pool.get_engine("model-b"))
            await asyncio.sleep(0.05)
            task_a2 = asyncio.create_task(pool.get_engine("model-a", _lease=True))
            await asyncio.sleep(0.1)
            try:
                assert not task_a2.done()
                groups["model-a"] = None
                assert await asyncio.wait_for(task_a2, timeout=1.0) is engine_a
                await asyncio.wait_for(task_b, timeout=2.0)
            finally:
                await self._stop(task_b, task_a2)
        assert pool._entries["model-a"].engine is engine_a

    @pytest.mark.asyncio
    async def test_release_of_drained_lease_wakes_head_promptly(
        self, small_mock_model_dir, monkeypatch
    ):
        groups = {"model-a": "g", "model-b": "g"}
        pool = self._pool(small_mock_model_dir, monkeypatch, groups)
        # Only a notify can wake the head in time: every fallback (grace,
        # retry delay, poll) is 30 s or more, the limit is NOTIFY_WAKE_LIMIT_S.
        monkeypatch.setattr("omlx.engine_pool._ADMISSION_RETRY_BUSY_GRACE_S", 60.0)
        monkeypatch.setattr("omlx.engine_pool._ADMISSION_RETRY_INITIAL_DELAY_S", 30.0)
        monkeypatch.setattr("omlx.engine_pool._ADMISSION_RETRY_MAX_DELAY_S", 30.0)
        monkeypatch.setattr("omlx.engine_pool._GROUP_WAIT_POLL_S", 30.0)
        with self._engines():
            await pool.get_engine("model-a", _lease=True)
            task_b = asyncio.create_task(pool.get_engine("model-b"))
            await asyncio.sleep(0.3)
            released = time.monotonic()
            await pool.release_engine("model-a")
            try:
                await asyncio.wait_for(task_b, timeout=10.0)
                elapsed = time.monotonic() - released
            finally:
                await self._stop(task_b)
        assert elapsed < self.NOTIFY_WAKE_LIMIT_S

    @pytest.mark.asyncio
    async def test_shutdown_wakes_group_waiters(
        self, small_mock_model_dir, monkeypatch
    ):
        groups = {"model-a": "g", "model-b": "g"}
        pool = self._pool(small_mock_model_dir, monkeypatch, groups)
        # Only a notify can wake the head in time: every fallback (grace,
        # retry delay, poll) is 30 s or more, the limit is NOTIFY_WAKE_LIMIT_S.
        monkeypatch.setattr("omlx.engine_pool._ADMISSION_RETRY_BUSY_GRACE_S", 60.0)
        monkeypatch.setattr("omlx.engine_pool._ADMISSION_RETRY_INITIAL_DELAY_S", 30.0)
        monkeypatch.setattr("omlx.engine_pool._ADMISSION_RETRY_MAX_DELAY_S", 30.0)
        monkeypatch.setattr("omlx.engine_pool._GROUP_WAIT_POLL_S", 30.0)
        with self._engines():
            await pool.get_engine("model-a", _lease=True)
            task_b = asyncio.create_task(pool.get_engine("model-b"))
            await asyncio.sleep(0.05)
            task_a2 = asyncio.create_task(pool.get_engine("model-a", _lease=True))
            await asyncio.sleep(0.1)
            assert not task_a2.done()
            started = time.monotonic()
            try:
                await pool.shutdown()
                results = await asyncio.wait_for(
                    asyncio.gather(task_b, task_a2, return_exceptions=True),
                    timeout=10.0,
                )
                elapsed = time.monotonic() - started
            finally:
                await self._stop(task_b, task_a2)
        assert all(isinstance(r, ModelUnavailableError) for r in results)
        assert elapsed < self.NOTIFY_WAKE_LIMIT_S
        assert pool._group_queues == {}
        assert all(e.drain_ticket is None for e in pool._entries.values())

    @pytest.mark.asyncio
    async def test_queued_waiter_times_out_with_busy_and_leaves_head_intact(
        self, small_mock_model_dir, monkeypatch
    ):
        groups = {"model-a": "g", "model-b": "g", "model-c": "g"}
        pool = self._pool(small_mock_model_dir, monkeypatch, groups)
        self._add_model_c(small_mock_model_dir, pool)
        with self._engines():
            await pool.get_engine("model-a", _lease=True)
            pool.configure_swap_wait_timeout(0.6)
            task_b = asyncio.create_task(pool.get_engine("model-b"))
            await asyncio.sleep(0.05)
            pool.configure_swap_wait_timeout(0.15)
            started = time.monotonic()
            try:
                with pytest.raises(ModelBusyError) as exc_info:
                    await pool.get_engine("model-c")
                elapsed = time.monotonic() - started
                assert "queued behind 'model-b'" in str(exc_info.value)
                assert elapsed >= 0.15
                assert not task_b.done()
                assert pool._group_queues["g"][0].model_id == "model-b"
                assert pool._drain_blocks(pool._entries["model-a"])
            finally:
                await asyncio.gather(task_b, return_exceptions=True)

    @pytest.mark.asyncio
    async def test_queued_waiters_count_in_swap_waiting(
        self, small_mock_model_dir, monkeypatch
    ):
        """The head and a queued waiter have no engine yet. Both must show in
        swap_waiting, and the count must drop back to 0 when they finish."""
        groups = {"model-a": "g", "model-b": "g", "model-c": "g"}
        pool = self._pool(small_mock_model_dir, monkeypatch, groups)
        self._add_model_c(small_mock_model_dir, pool)
        with self._engines():
            await pool.get_engine("model-a", _lease=True)
            task_b = asyncio.create_task(pool.get_engine("model-b"))
            await asyncio.sleep(0.05)
            task_c = asyncio.create_task(pool.get_engine("model-c"))
            await asyncio.sleep(0.05)
            try:
                assert pool.get_status()["swap_waiting"] == 2
            finally:
                await pool.release_engine("model-a")
                await self._stop(task_b, task_c)
        assert pool.get_status()["swap_waiting"] == 0

    @pytest.mark.asyncio
    async def test_admin_unload_of_drained_member_wakes_head(
        self, small_mock_model_dir, monkeypatch
    ):
        groups = {"model-a": "g", "model-b": "g"}
        pool = self._pool(small_mock_model_dir, monkeypatch, groups)
        # Only a notify can wake the head in time: every fallback (grace,
        # retry delay, poll) is 30 s or more, the limit is NOTIFY_WAKE_LIMIT_S.
        monkeypatch.setattr("omlx.engine_pool._ADMISSION_RETRY_BUSY_GRACE_S", 60.0)
        monkeypatch.setattr("omlx.engine_pool._ADMISSION_RETRY_INITIAL_DELAY_S", 30.0)
        monkeypatch.setattr("omlx.engine_pool._ADMISSION_RETRY_MAX_DELAY_S", 30.0)
        monkeypatch.setattr("omlx.engine_pool._GROUP_WAIT_POLL_S", 30.0)
        with self._engines():
            await pool.get_engine("model-a", _lease=True)
            task_b = asyncio.create_task(pool.get_engine("model-b"))
            await asyncio.sleep(0.2)
            # MagicMock engines look like they still have scheduler work.
            pool._entry_has_scheduler_work = lambda entry: False
            assert not await pool.request_unload("model-a", abort_active=False)
            released = time.monotonic()
            await pool.release_engine("model-a")
            try:
                await asyncio.wait_for(task_b, timeout=10.0)
                elapsed = time.monotonic() - released
            finally:
                await self._stop(task_b)
        assert elapsed < self.NOTIFY_WAKE_LIMIT_S
        assert pool._entries["model-a"].drain_ticket is None
        assert pool._entries["model-a"].engine is None


class TestAdmissionSoftTargetEviction:
    """#2319: idle-model eviction starts at the soft watermark, before load.

    Admitting a second model into the soft..ceiling band kept both models
    resident through the load (hard-pressure swap for minutes) only for
    the first request's prefill guard to evict the old one anyway.
    Eviction must fire once the projected total exceeds the soft target;
    refusing a load still requires exceeding the ceiling.
    """

    @pytest.fixture
    def soft_band_pool(self, small_mock_model_dir, monkeypatch):
        """Pool where model-a + model-b land between soft target and ceiling.

        Estimated sizes: model-a = 1075 (1024 * 1.05 overhead), model-b =
        2150. With model-a resident, loading model-b projects 3225 bytes:
        over the 2500 soft target, under the 4000 ceiling.
        """
        pool = _make_pool(ceiling=4000)
        pool._get_admission_soft_target = lambda: 2500
        pool.discover_models(str(small_mock_model_dir))
        monkeypatch.setattr(
            "omlx.engine_pool.get_phys_footprint",
            lambda: pool._current_model_memory,
        )
        monkeypatch.setattr("omlx.engine_pool.mx.get_active_memory", lambda: 0)
        return pool

    @pytest.mark.asyncio
    async def test_soft_band_swap_evicts_idle_model_before_load(
        self, soft_band_pool
    ):
        """Projected total in the soft..ceiling band must evict the idle
        LRU model before the new one loads, not admit both."""
        pool = soft_band_pool

        mock_engine_a = MagicMock()
        mock_engine_a.start = AsyncMock()
        mock_engine_a.stop = AsyncMock()
        mock_engine_a.has_active_requests.return_value = False

        mock_engine_b = MagicMock()
        mock_engine_b.start = AsyncMock()
        mock_engine_b.has_active_requests.return_value = False

        def create_engine(*args, **kwargs):
            name = str(kwargs.get("model_name", args[0] if args else ""))
            return mock_engine_a if "model-a" in name else mock_engine_b

        with patch("omlx.engine_pool.BatchedEngine", side_effect=create_engine):
            await pool.get_engine("model-a")
            assert pool.loaded_model_count == 1

            await pool.get_engine("model-b")

        mock_engine_a.stop.assert_called_once()
        assert pool._entries["model-a"].engine is None
        assert pool._entries["model-b"].engine is not None
        assert pool.loaded_model_count == 1

    @pytest.mark.asyncio
    async def test_over_soft_with_nothing_evictable_admits_under_ceiling(
        self, soft_band_pool, caplog
    ):
        """The soft target only decides when eviction starts; with no idle
        victim a load that fits the ceiling must still be admitted."""
        pool = soft_band_pool
        pool._entries["model-a"].is_pinned = True

        mock_engine = MagicMock()
        mock_engine.start = AsyncMock()
        mock_engine.has_active_requests.return_value = False

        with patch("omlx.engine_pool.BatchedEngine", return_value=mock_engine):
            await pool.get_engine("model-a")
            with caplog.at_level(logging.INFO, logger="omlx.engine_pool"):
                await pool.get_engine("model-b")

        assert pool._entries["model-a"].engine is not None
        assert pool._entries["model-b"].engine is not None
        assert any(
            "above the admission soft target" in r.message for r in caplog.records
        )

    @pytest.mark.asyncio
    async def test_pair_under_soft_target_keeps_both_loaded(
        self, small_mock_model_dir, monkeypatch
    ):
        """No eviction when the projected total stays under the soft target."""
        pool = _make_pool(ceiling=8000)
        pool._get_admission_soft_target = lambda: 4000
        pool.discover_models(str(small_mock_model_dir))
        monkeypatch.setattr(
            "omlx.engine_pool.get_phys_footprint",
            lambda: pool._current_model_memory,
        )
        monkeypatch.setattr("omlx.engine_pool.mx.get_active_memory", lambda: 0)

        mock_engine = MagicMock()
        mock_engine.start = AsyncMock()
        mock_engine.has_active_requests.return_value = False

        with patch("omlx.engine_pool.BatchedEngine", return_value=mock_engine):
            await pool.get_engine("model-a")
            await pool.get_engine("model-b")

        assert pool._entries["model-a"].engine is not None
        assert pool._entries["model-b"].engine is not None
        assert pool.loaded_model_count == 2


class TestGuardOffBestEffortAdmission:
    """#2290: model-swap eviction must survive disabling the memory guard.

    With the guard off `_get_final_ceiling` reads 0; the pool falls back
    to `_get_admission_ceiling` (enforcer static ceiling) for LRU
    eviction, but never refuses a load under it.
    """

    @pytest.fixture
    def guard_off_pool(self, small_mock_model_dir, monkeypatch):
        pool = _make_pool(ceiling=None)  # guard off: final ceiling reads 0
        pool._get_admission_ceiling = lambda: 2500
        pool.discover_models(str(small_mock_model_dir))
        monkeypatch.setattr(
            "omlx.engine_pool.get_phys_footprint",
            lambda: pool._current_model_memory,
        )
        monkeypatch.setattr("omlx.engine_pool.mx.get_active_memory", lambda: 0)
        return pool

    @pytest.mark.asyncio
    async def test_swap_evicts_lru_with_guard_off(self, guard_off_pool):
        """Loading a second model evicts the LRU one despite guard off."""
        pool = guard_off_pool

        mock_engine_a = MagicMock()
        mock_engine_a.start = AsyncMock()
        mock_engine_a.stop = AsyncMock()
        mock_engine_a.has_active_requests.return_value = False

        mock_engine_b = MagicMock()
        mock_engine_b.start = AsyncMock()
        mock_engine_b.has_active_requests.return_value = False

        def create_engine(*args, **kwargs):
            name = str(kwargs.get("model_name", args[0] if args else ""))
            return mock_engine_a if "model-a" in name else mock_engine_b

        with patch("omlx.engine_pool.BatchedEngine", side_effect=create_engine):
            await pool.get_engine("model-a")
            await pool.get_engine("model-b")

        mock_engine_a.stop.assert_called_once()
        assert pool._entries["model-a"].engine is None
        assert pool._entries["model-b"].engine is not None

    @pytest.mark.asyncio
    async def test_nothing_evictable_admits_over_ceiling(
        self, guard_off_pool, caplog
    ):
        """Guard off + nothing to evict: warn and load anyway, never raise."""
        pool = guard_off_pool
        pool._entries["model-a"].is_pinned = True

        mock_engine = MagicMock()
        mock_engine.start = AsyncMock()
        mock_engine.has_active_requests.return_value = False

        with patch("omlx.engine_pool.BatchedEngine", return_value=mock_engine):
            await pool.get_engine("model-a")
            with caplog.at_level(logging.WARNING, logger="omlx.engine_pool"):
                await pool.get_engine("model-b")

        assert pool._entries["model-a"].engine is not None
        assert pool._entries["model-b"].engine is not None
        assert any("memory guard disabled" in r.message for r in caplog.records)

    @pytest.mark.asyncio
    async def test_no_admission_callback_admits_unconditionally(
        self, small_mock_model_dir, monkeypatch
    ):
        """Standalone pools (no enforcer wired) keep admitting everything."""
        pool = _make_pool(ceiling=None)
        pool.discover_models(str(small_mock_model_dir))
        monkeypatch.setattr(
            "omlx.engine_pool.get_phys_footprint",
            lambda: pool._current_model_memory,
        )
        monkeypatch.setattr("omlx.engine_pool.mx.get_active_memory", lambda: 0)

        mock_engine = MagicMock()
        mock_engine.start = AsyncMock()
        mock_engine.has_active_requests.return_value = False

        with patch("omlx.engine_pool.BatchedEngine", return_value=mock_engine):
            await pool.get_engine("model-a")
            await pool.get_engine("model-b")

        assert pool._entries["model-a"].engine is not None
        assert pool._entries["model-b"].engine is not None


class TestEnginePoolPrefillEviction:
    """Tests for request-time idle LRU eviction before prefill throttling."""

    @staticmethod
    def _entry(
        model_id: str,
        size: int,
        *,
        active: bool = False,
        scheduler=None,
        executor=None,
    ) -> EngineEntry:
        engine = MagicMock()
        engine.has_active_requests.return_value = active
        engine.scheduler = scheduler
        engine._engine = None
        engine._mlx_executor = executor
        return EngineEntry(
            model_id=model_id,
            model_path=f"/models/{model_id}",
            model_type="llm",
            engine_type="batched",
            estimated_size=size,
            engine=engine,
            last_access=0.0,
        )

    @staticmethod
    def _reclaim_scheduler(reclaim_fn) -> MagicMock:
        """Scheduler stub for the helpers the pool calls; no MoE offload."""
        scheduler = MagicMock()
        scheduler._reclaim_prefill_headroom = MagicMock(side_effect=reclaim_fn)
        scheduler.release_moe_offload_slots = MagicMock(return_value=0)
        return scheduler

    @pytest.mark.asyncio
    async def test_prefill_eviction_evicts_idle_lru_until_target(self):
        gb = 1024**3
        pool = _make_pool(ceiling=0)
        pool._entries = {
            "idle-a": self._entry("idle-a", 20 * gb),
            "idle-b": self._entry("idle-b", 15 * gb),
            "target": self._entry("target", 25 * gb),
        }
        pool._entries["idle-a"].last_access = 1.0
        pool._entries["idle-b"].last_access = 2.0
        pool._entries["target"].last_access = 3.0
        pool._current_model_memory = 60 * gb
        unloaded = []

        async def fake_unload(model_id):
            unloaded.append(model_id)
            entry = pool._entries[model_id]
            entry.engine = None
            pool._current_model_memory -= entry.estimated_size

        pool._unload_engine = fake_unload
        req = PrefillEvictionRequest(
            request_id="req-1",
            model_id="target",
            current_bytes=60 * gb,
            target_cap_bytes=40 * gb,
            predicted_transient_bytes=10 * gb,
            requested_tokens=2048,
            reason="adaptive_prefill_throttle",
        )

        with (
            patch("omlx.engine_pool.mx.get_active_memory", return_value=0),
            patch("omlx.engine_pool.get_phys_footprint", return_value=0),
        ):
            evicted = await pool._evict_idle_lru_for_prefill("target", req)

        assert evicted is True
        assert unloaded == ["idle-a", "idle-b"]
        assert pool._entries["target"].engine is not None

    @pytest.mark.asyncio
    async def test_prefill_eviction_skips_active_pinned_loading_and_current(self):
        gb = 1024**3
        pool = _make_pool(ceiling=0)
        pool._entries = {
            "active": self._entry("active", 20 * gb, active=True),
            "pinned": self._entry("pinned", 20 * gb),
            "loading": self._entry("loading", 20 * gb),
            "target": self._entry("target", 25 * gb),
        }
        pool._entries["pinned"].is_pinned = True
        pool._entries["loading"].is_loading = True
        pool._current_model_memory = 85 * gb
        pool._unload_engine = AsyncMock()
        req = PrefillEvictionRequest(
            request_id="req-1",
            model_id="target",
            current_bytes=85 * gb,
            target_cap_bytes=40 * gb,
            predicted_transient_bytes=10 * gb,
            requested_tokens=2048,
            reason="adaptive_prefill_throttle",
        )

        with (
            patch("omlx.engine_pool.mx.get_active_memory", return_value=0),
            patch("omlx.engine_pool.get_phys_footprint", return_value=0),
        ):
            evicted = await pool._evict_idle_lru_for_prefill("target", req)

        assert evicted is False
        pool._unload_engine.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("case", "reason", "phys_gb", "pool_gb", "releases", "unloaded_expected"),
        [
            ("held", "prefill_preflight", 50, 0, True, []),
            ("route", "prefill_preflight", 50, 0, False, ["idle-a"]),
            ("throttle", "adaptive_prefill_throttle", 50, 0, False, ["idle-a"]),
            ("pool", "prefill_preflight", 48, 8, False, []),
        ],
    )
    async def test_prefill_eviction_hot_cache_rung(
        self, case, reason, phys_gb, pool_gb, releases, unloaded_expected
    ):
        """Hot cache gives way before idle models, but only after the free
        pool and only when the request would otherwise be rejected and its
        prefix blocks are protected (#4213)."""
        gb = 1024**3
        hot = [10 * gb]
        phys = [phys_gb * gb]
        pool = [pool_gb * gb]

        async def release(reserved_bytes):
            hot[0] -= 6 * gb
            phys[0] -= 6 * gb
            return 6 * gb

        def reclaim():
            phys[0] -= pool[0]
            pool[0] = 0

        class _Budget:
            @property
            def total_bytes(self):
                return hot[0]

        scheduler = self._reclaim_scheduler(reclaim)
        scheduler.requests = {} if case == "route" else {"req-1": object()}
        scheduler._hot_cache_limit_factor = MagicMock(return_value=0.9)
        scheduler._prefill_speed_priority = False
        release_mock = AsyncMock(side_effect=release)
        unloaded = []

        async def fake_unload(model_id):
            unloaded.append(model_id)
            pool_obj._entries[model_id].engine = None
            phys[0] -= 20 * gb

        req = PrefillEvictionRequest(
            request_id="req-1",
            model_id="target",
            current_bytes=40 * gb,
            target_cap_bytes=45 * gb,
            predicted_transient_bytes=10 * gb,
            requested_tokens=2048,
            reason=reason,
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            pool_obj = _make_pool(ceiling=0)
            pool_obj._entries = {
                "idle-a": self._entry("idle-a", 20 * gb),
                "target": self._entry(
                    "target", 25 * gb, scheduler=scheduler, executor=executor
                ),
            }
            pool_obj._current_model_memory = 30 * gb
            pool_obj._scheduler_config.hot_cache_budget = _Budget()
            pool_obj._process_memory_enforcer = SimpleNamespace(
                release_hot_cache_for_prefill=release_mock
            )
            pool_obj._unload_engine = fake_unload
            with (
                patch("omlx.engine_pool.mx.get_active_memory", return_value=0),
                patch(
                    "omlx.engine_pool.mx.get_cache_memory", side_effect=lambda: pool[0]
                ),
                patch("omlx.engine_pool.get_phys_footprint", side_effect=lambda: phys[0]),
            ):
                admitted = await pool_obj._evict_idle_lru_for_prefill("target", req)

        assert admitted is True
        if releases:
            # Usage is 50 - 10 hot = 40GB, 5GB short of the 45GB target.
            release_mock.assert_awaited_once_with(int(5 * gb / 0.9) + 1)
        else:
            release_mock.assert_not_awaited()
        assert unloaded == unloaded_expected

    @pytest.mark.asyncio
    async def test_prefill_reclaims_pooled_buffers_when_no_idle_victim(self):
        """No idle model, but pooled Metal buffers are reclaimable -> reclaim
        on the requesting engine's own MLX thread, then admit (the
        crept-baseline bug: reject-before-reclaim)."""
        gb = 1024**3
        pool = _make_pool(ceiling=0)

        # phys_footprint starts at a crept 45GB and drops to 25GB once the
        # scheduler's stream-synchronized reclaim clears the pooled buffers
        # (freed by finished requests).
        phys = [45 * gb]

        def reclaim():
            phys[0] = 25 * gb

        scheduler = self._reclaim_scheduler(reclaim)
        req = PrefillEvictionRequest(
            request_id="req-1",
            model_id="target",
            current_bytes=45 * gb,
            target_cap_bytes=40 * gb,
            predicted_transient_bytes=10 * gb,
            requested_tokens=2048,
            reason="prefill_safety_cap",
        )

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            # Only the requesting model is loaded: no idle LRU victim.
            pool._entries = {
                "target": self._entry(
                    "target", 25 * gb, scheduler=scheduler, executor=executor
                )
            }
            pool._current_model_memory = 25 * gb
            pool._unload_engine = AsyncMock()

            with (
                patch("omlx.engine_pool.mx.get_active_memory", return_value=0),
                patch(
                    "omlx.engine_pool.get_phys_footprint",
                    side_effect=lambda: phys[0],
                ),
            ):
                admitted = await pool._evict_idle_lru_for_prefill("target", req)

        # 45GB -> 25GB reclaim brings 25 + 10 (predicted) under the 40GB cap.
        assert admitted is True
        scheduler._reclaim_prefill_headroom.assert_called_once()
        pool._unload_engine.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_prefill_rejects_when_reclaim_frees_nothing(self):
        """No idle victim and nothing reclaimable -> reject exactly as before
        (fail-loud, no admission)."""
        gb = 1024**3
        pool = _make_pool(ceiling=0)

        # The reclaim frees nothing: every resident byte is live.
        phys = [45 * gb]
        scheduler = self._reclaim_scheduler(lambda: None)
        req = PrefillEvictionRequest(
            request_id="req-1",
            model_id="target",
            current_bytes=45 * gb,
            target_cap_bytes=40 * gb,
            predicted_transient_bytes=10 * gb,
            requested_tokens=2048,
            reason="prefill_safety_cap",
        )

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            pool._entries = {
                "target": self._entry(
                    "target", 25 * gb, scheduler=scheduler, executor=executor
                )
            }
            pool._current_model_memory = 25 * gb
            pool._unload_engine = AsyncMock()

            with (
                patch("omlx.engine_pool.mx.get_active_memory", return_value=0),
                patch(
                    "omlx.engine_pool.get_phys_footprint",
                    side_effect=lambda: phys[0],
                ),
            ):
                admitted = await pool._evict_idle_lru_for_prefill("target", req)

        assert admitted is False
        # Reclaim was attempted exactly once, then plain rejection.
        scheduler._reclaim_prefill_headroom.assert_called_once()
        pool._unload_engine.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_prefill_releases_ane_banks_when_reclaim_is_not_enough(self):
        """No idle victim and the pooled reclaim frees nothing, but the
        requesting model carries ANE prefill banks -> shed them on the
        engine thread (latching GPU fallback), then admit."""
        gb = 1024**3
        pool = _make_pool(ceiling=0)

        # 45GB resident against a 40GB target with a 10GB transient: the
        # pooled reclaim frees nothing, then shedding the banks drops the
        # footprint to 29GB and 29 + 10 fits under the cap.
        phys = [45 * gb]
        scheduler = self._reclaim_scheduler(lambda: None)
        req = PrefillEvictionRequest(
            request_id="req-1",
            model_id="target",
            current_bytes=45 * gb,
            target_cap_bytes=40 * gb,
            predicted_transient_bytes=10 * gb,
            requested_tokens=2048,
            reason="adaptive_prefill_throttle",
        )

        target_model = object()
        released_on = []

        def release(model):
            released_on.append(model)
            phys[0] = 29 * gb
            return 96, 2

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            entry = self._entry(
                "target", 25 * gb, scheduler=scheduler, executor=executor
            )
            entry.engine._model = target_model
            pool._entries = {"target": entry}
            pool._current_model_memory = 25 * gb
            pool._unload_engine = AsyncMock()

            with (
                patch("omlx.engine_pool.mx.get_active_memory", return_value=0),
                patch(
                    "omlx.engine_pool.get_phys_footprint",
                    side_effect=lambda: phys[0],
                ),
                patch(
                    "omlx.patches.qwen35_ane_prefill.release_qwen35_ane_prefill",
                    side_effect=release,
                ),
            ):
                admitted = await pool._evict_idle_lru_for_prefill("target", req)

        assert admitted is True
        # The ladder ran in order: reclaim first, then the bank release on
        # the requesting model itself; no model was unloaded.
        scheduler._reclaim_prefill_headroom.assert_called_once()
        assert released_on == [target_model]
        pool._unload_engine.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_prefill_releases_offload_slots_before_hot_cache_and_models(self):
        """Offload slots go right after the pooled reclaim, on the engine
        thread, and their bytes leave the admitted size; the hot cache, idle
        models and ANE banks stay."""
        gb = 1024**3
        phys = [52 * gb]
        pool = [2 * gb]
        threads = []

        def reclaim():
            phys[0] -= pool[0]
            pool[0] = 0

        def release_slots(request_id, need_bytes):
            threads.append(threading.current_thread())
            phys[0] = 33 * gb
            return 16 * gb

        scheduler = self._reclaim_scheduler(reclaim)
        scheduler.release_moe_offload_slots = MagicMock(side_effect=release_slots)
        scheduler.requests = {"req-1": object()}
        scheduler._hot_cache_limit_factor = MagicMock(return_value=0.9)
        scheduler._prefill_speed_priority = False
        release_hot_cache = AsyncMock(return_value=4 * gb)

        async def unload(model_id):
            pool_obj._entries[model_id].engine = None
        req = PrefillEvictionRequest(
            request_id="req-1",
            model_id="target",
            current_bytes=48 * gb,
            target_cap_bytes=40 * gb,
            predicted_transient_bytes=10 * gb,
            requested_tokens=8192,
            reason="prefill_preflight",
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            pool_obj = _make_pool(ceiling=0)
            pool_obj._entries = {
                "idle-a": self._entry("idle-a", 20 * gb),
                "target": self._entry(
                    "target", 25 * gb, scheduler=scheduler, executor=executor
                ),
            }
            # The admitted size counts the slots; without them it is 29GB.
            pool_obj._current_model_memory = 45 * gb
            pool_obj._scheduler_config.hot_cache_budget = SimpleNamespace(
                total_bytes=4 * gb
            )
            pool_obj._process_memory_enforcer = SimpleNamespace(
                release_hot_cache_for_prefill=release_hot_cache
            )
            pool_obj._release_ane_prefill_for_headroom = AsyncMock(return_value=0)
            pool_obj._unload_engine = AsyncMock(side_effect=unload)
            with (
                patch("omlx.engine_pool.mx.get_active_memory", return_value=0),
                patch(
                    "omlx.engine_pool.mx.get_cache_memory", side_effect=lambda: pool[0]
                ),
                patch(
                    "omlx.engine_pool.get_phys_footprint", side_effect=lambda: phys[0]
                ),
            ):
                admitted = await pool_obj._evict_idle_lru_for_prefill("target", req)

        assert admitted is True
        scheduler._reclaim_prefill_headroom.assert_called_once()
        # The shortfall after the reclaim: 46GB footprint + 10GB - 40GB.
        scheduler.release_moe_offload_slots.assert_called_once_with("req-1", 16 * gb)
        assert threads and threads[0] is not threading.current_thread()
        release_hot_cache.assert_not_awaited()
        pool_obj._unload_engine.assert_not_awaited()
        pool_obj._release_ane_prefill_for_headroom.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("steps_left", [3, 1])
    async def test_offload_slot_release_repeats_until_the_prefill_step_fits(
        self, steps_left
    ):
        """The slot rung repeats on the shortfall left, then the hot cache is next."""
        gb = 1024**3
        phys = [52 * gb]
        needs = []

        def release_slots(request_id, need_bytes):
            needs.append(need_bytes)
            if len(needs) > steps_left:
                return 0  # at the floor
            phys[0] -= 4 * gb
            return 4 * gb

        scheduler = self._reclaim_scheduler(lambda: None)
        scheduler.release_moe_offload_slots = MagicMock(side_effect=release_slots)
        scheduler.requests = {"req-1": object()}
        scheduler._hot_cache_limit_factor = MagicMock(return_value=1.0)
        scheduler._prefill_speed_priority = False
        release_hot_cache = AsyncMock(return_value=8 * gb)
        req = PrefillEvictionRequest(
            request_id="req-1",
            model_id="target",
            current_bytes=52 * gb,
            target_cap_bytes=50 * gb,
            predicted_transient_bytes=10 * gb,
            requested_tokens=8192,
            reason="prefill_preflight",
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            pool_obj = _make_pool(ceiling=0)
            pool_obj._entries = {
                "target": self._entry(
                    "target", 40 * gb, scheduler=scheduler, executor=executor
                ),
            }
            pool_obj._current_model_memory = 40 * gb
            pool_obj._process_memory_enforcer = SimpleNamespace(
                release_hot_cache_for_prefill=release_hot_cache
            )
            pool_obj._release_ane_prefill_for_headroom = AsyncMock(return_value=0)
            with (
                patch("omlx.engine_pool.mx.get_active_memory", return_value=0),
                patch("omlx.engine_pool.mx.get_cache_memory", return_value=0),
                patch(
                    "omlx.engine_pool.get_phys_footprint", side_effect=lambda: phys[0]
                ),
            ):
                admitted = await pool_obj._evict_idle_lru_for_prefill("target", req)

        assert admitted is True
        if steps_left == 3:  # 12GB short: three 4GB steps, then it fits
            assert needs == [12 * gb, 8 * gb, 4 * gb]
            release_hot_cache.assert_not_awaited()
        else:  # one step, then the floor: the hot cache covers the rest
            assert needs == [12 * gb, 8 * gb]
            release_hot_cache.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_recurring_headroom_pressure_escalates_to_bank_release(self):
        """A long prompt refills the buffer cache continuously, so the
        pooled reclaim can 'succeed' marginally on every pass and starve
        the durable rung. The second pass for the same request must go
        straight to the bank release instead of reclaiming again first."""
        gb = 1024**3
        pool = _make_pool(ceiling=0)

        phys = [45 * gb]

        def reclaim():
            phys[0] = 38 * gb  # marginal: 38 + 10 fits the 49GB target

        scheduler = self._reclaim_scheduler(reclaim)

        def make_req():
            return PrefillEvictionRequest(
                request_id="req-long",
                model_id="target",
                current_bytes=phys[0],
                target_cap_bytes=49 * gb,
                predicted_transient_bytes=10 * gb,
                requested_tokens=2048,
                reason="adaptive_prefill_throttle",
            )

        target_model = object()
        released_on = []

        def release(model):
            released_on.append(model)
            phys[0] -= 13 * gb  # the banks
            return 96, 2

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            entry = self._entry(
                "target", 25 * gb, scheduler=scheduler, executor=executor
            )
            entry.engine._model = target_model
            pool._entries = {"target": entry}
            pool._current_model_memory = 20 * gb
            pool._unload_engine = AsyncMock()

            with (
                patch("omlx.engine_pool.mx.get_active_memory", return_value=0),
                patch(
                    "omlx.engine_pool.get_phys_footprint",
                    side_effect=lambda: phys[0],
                ),
                patch(
                    "omlx.patches.qwen35_ane_prefill.release_qwen35_ane_prefill",
                    side_effect=release,
                ),
            ):
                # Pass 1: the marginal reclaim satisfies the target check.
                first = await pool._evict_idle_lru_for_prefill(
                    "target", make_req()
                )
                # KV growth brings the pressure back on the same request.
                phys[0] = 45 * gb
                second = await pool._evict_idle_lru_for_prefill(
                    "target", make_req()
                )

        assert first is True and second is True
        # One reclaim (pass 1 only); pass 2 escalated straight to release.
        scheduler._reclaim_prefill_headroom.assert_called_once()
        assert released_on == [target_model]
        pool._unload_engine.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_prefill_admits_when_reclaim_delta_is_masked(self):
        """A reclaim whose footprint delta is masked by concurrent allocation
        must not be treated as a failed reclaim: the loop re-measures with a
        fresh reading after the attempt and admits when the target is
        satisfied."""
        gb = 1024**3
        pool = _make_pool(ceiling=0)

        # The helper's before/after reads both see 45GB (another engine
        # allocates while the reclaim frees, masking the delta as 0), but
        # the loop's next reading sees the real 25GB baseline. The log uses
        # that same sample without taking another measurement.
        phys = iter([45 * gb, 45 * gb, 45 * gb, 25 * gb])
        scheduler = self._reclaim_scheduler(lambda: None)
        req = PrefillEvictionRequest(
            request_id="req-1",
            model_id="target",
            current_bytes=45 * gb,
            target_cap_bytes=40 * gb,
            predicted_transient_bytes=10 * gb,
            requested_tokens=2048,
            reason="prefill_safety_cap",
        )

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            pool._entries = {
                "target": self._entry(
                    "target", 25 * gb, scheduler=scheduler, executor=executor
                )
            }
            pool._current_model_memory = 25 * gb
            pool._unload_engine = AsyncMock()

            with (
                patch("omlx.engine_pool.mx.get_active_memory", return_value=0),
                patch(
                    "omlx.engine_pool.get_phys_footprint",
                    side_effect=lambda: next(phys),
                ),
            ):
                admitted = await pool._evict_idle_lru_for_prefill("target", req)

        assert admitted is True
        scheduler._reclaim_prefill_headroom.assert_called_once()
        pool._unload_engine.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_prefill_reclaim_failure_rejects_as_before(self):
        """A raising reclaim (#435 class: Metal already in an error state) is
        contained: the admission decision is the plain rejection, the
        exception never escapes into the eviction callback."""
        gb = 1024**3
        pool = _make_pool(ceiling=0)

        phys = [45 * gb]

        def broken_reclaim():
            raise RuntimeError("Metal in error state")

        scheduler = self._reclaim_scheduler(broken_reclaim)
        req = PrefillEvictionRequest(
            request_id="req-1",
            model_id="target",
            current_bytes=45 * gb,
            target_cap_bytes=40 * gb,
            predicted_transient_bytes=10 * gb,
            requested_tokens=2048,
            reason="prefill_safety_cap",
        )

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            pool._entries = {
                "target": self._entry(
                    "target", 25 * gb, scheduler=scheduler, executor=executor
                )
            }
            pool._current_model_memory = 25 * gb
            pool._unload_engine = AsyncMock()

            with (
                patch("omlx.engine_pool.mx.get_active_memory", return_value=0),
                patch(
                    "omlx.engine_pool.get_phys_footprint",
                    side_effect=lambda: phys[0],
                ),
            ):
                admitted = await pool._evict_idle_lru_for_prefill("target", req)

        assert admitted is False
        scheduler._reclaim_prefill_headroom.assert_called_once()
        pool._unload_engine.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_prefill_reclaim_skipped_when_engine_unresolvable(self):
        """An entry mid-teardown (no scheduler / executor dropped at close)
        skips the reclaim and rejects exactly as before -- no crash."""
        gb = 1024**3
        pool = _make_pool(ceiling=0)
        # Default _entry: scheduler=None, _mlx_executor=None.
        pool._entries = {"target": self._entry("target", 25 * gb)}
        pool._current_model_memory = 25 * gb
        pool._unload_engine = AsyncMock()

        phys = [45 * gb]
        req = PrefillEvictionRequest(
            request_id="req-1",
            model_id="target",
            current_bytes=45 * gb,
            target_cap_bytes=40 * gb,
            predicted_transient_bytes=10 * gb,
            requested_tokens=2048,
            reason="prefill_safety_cap",
        )

        with (
            patch("omlx.engine_pool.mx.get_active_memory", return_value=0),
            patch(
                "omlx.engine_pool.get_phys_footprint",
                side_effect=lambda: phys[0],
            ),
        ):
            admitted = await pool._evict_idle_lru_for_prefill("target", req)

        assert admitted is False
        pool._unload_engine.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_prefill_reclaim_never_evicts_inflight_model(self):
        """The only other model is busy with in-flight work: reclaim pooled
        buffers but never evict it. (Stream-synchronize-before-clear lives
        inside the scheduler's _sync_and_clear_cache, which the reclaim
        helper delegates to.)"""
        gb = 1024**3
        pool = _make_pool(ceiling=0)

        phys = [48 * gb]

        def reclaim():
            phys[0] = 30 * gb

        scheduler = self._reclaim_scheduler(reclaim)
        req = PrefillEvictionRequest(
            request_id="req-1",
            model_id="target",
            current_bytes=48 * gb,
            target_cap_bytes=40 * gb,
            predicted_transient_bytes=10 * gb,
            requested_tokens=2048,
            reason="prefill_safety_cap",
        )

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            pool._entries = {
                "busy": self._entry("busy", 20 * gb, active=True),
                "target": self._entry(
                    "target", 25 * gb, scheduler=scheduler, executor=executor
                ),
            }
            # Resident model weights (45GB) sit above target-predicted, so
            # buffer reclaim alone cannot fit -- the busy model must NOT be
            # sacrificed.
            pool._current_model_memory = 45 * gb
            pool._unload_engine = AsyncMock()

            with (
                patch("omlx.engine_pool.mx.get_active_memory", return_value=0),
                patch(
                    "omlx.engine_pool.get_phys_footprint",
                    side_effect=lambda: phys[0],
                ),
            ):
                admitted = await pool._evict_idle_lru_for_prefill("target", req)

        # Resident weights keep it over cap -> reject, but the busy model lives.
        assert admitted is False
        scheduler._reclaim_prefill_headroom.assert_called_once()
        pool._unload_engine.assert_not_awaited()
        assert pool._entries["busy"].engine is not None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("released_gb, expected_fit", [(25, True), (35, False)])
    async def test_noop_first_pass_escalates_second_pass_to_ane_release(
        self, caplog, released_gb, expected_fit
    ):
        """A no-op callback still counts toward bank-release escalation."""
        gb = 1024**3
        pool = _make_pool(ceiling=0)

        state = {"pressure": 20 * gb, "released": False}

        def _phys():
            return released_gb * gb if state["released"] else state["pressure"]

        async def _release_ane(model_id, request_id):
            state["released"] = True
            return (45 - released_gb) * gb

        req = PrefillEvictionRequest(
            request_id="req-1",
            model_id="target",
            current_bytes=20 * gb,
            target_cap_bytes=40 * gb,
            predicted_transient_bytes=10 * gb,
            requested_tokens=2048,
            reason="prefill_safety_cap",
        )

        pool._entries = {"target": self._entry("target", 25 * gb)}
        pool._current_model_memory = 15 * gb
        pool._unload_engine = AsyncMock()
        pool._release_ane_prefill_for_headroom = AsyncMock(side_effect=_release_ane)
        pool._reclaim_pooled_buffers_for_prefill = AsyncMock(return_value=0)

        with (
            patch("omlx.engine_pool.mx.get_active_memory", return_value=0),
            patch("omlx.engine_pool.get_phys_footprint", side_effect=_phys),
            caplog.at_level(logging.INFO, logger="omlx.engine_pool"),
        ):
            first = await pool._evict_idle_lru_for_prefill("target", req)
            # Pressure returns after the first callback found enough headroom.
            state["pressure"] = 45 * gb
            second = await pool._evict_idle_lru_for_prefill("target", req)

        assert first is False
        assert second is expected_fit
        if expected_fit:
            pool._reclaim_pooled_buffers_for_prefill.assert_not_awaited()
        else:
            pool._reclaim_pooled_buffers_for_prefill.assert_awaited_once()
        pool._release_ane_prefill_for_headroom.assert_awaited_once()
        pool._unload_engine.assert_not_awaited()
        decisions = [
            record.getMessage()
            for record in caplog.records
            if "[prefill-eviction]" in record.getMessage()
        ]
        assert len(decisions) == 2
        assert "action=already_fit" in decisions[0]
        assert "retry=1" in decisions[0]
        assert "action=release_ane" in decisions[1]
        assert "retry=2" in decisions[1]

        outcome = "headroom_available" if expected_fit else "insufficient_headroom"
        assert "outcome=headroom_available" in decisions[0]
        assert f"outcome={outcome}" in decisions[1]
        assert f"phys_footprint={released_gb:.2f}GB" in decisions[1]


class TestEnginePoolStatusIsLoading:
    """Tests for get_status is_loading field."""

    def test_get_status_includes_is_loading(self, small_mock_model_dir):
        """Test get_status includes is_loading field."""
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(small_mock_model_dir))

        status = pool.get_status()
        for model in status["models"]:
            assert "is_loading" in model
            assert model["is_loading"] is False


class TestSingleModelMode:
    @pytest.fixture
    def pool(self, small_mock_model_dir):
        pool = _make_pool()
        pool.discover_models(str(small_mock_model_dir))
        pool.single_model_mode = True
        return pool

    @staticmethod
    def _engine_factory():
        engines = {}

        def create_engine(*args, **kwargs):
            name = str(kwargs.get("model_name", args[0] if args else ""))
            engine = MagicMock()
            engine.start = AsyncMock()
            engine.stop = AsyncMock()
            engine.has_active_requests.return_value = False
            engines["model-a" if "model-a" in name else "model-b"] = engine
            return engine

        return engines, create_engine

    @pytest.mark.asyncio
    async def test_unloads_idle_model_before_loading_another(self, pool):
        engines, create_engine = self._engine_factory()
        with patch("omlx.engine_pool.BatchedEngine", side_effect=create_engine):
            await pool.get_engine("model-a")
            await pool.get_engine("model-b")

        engines["model-a"].stop.assert_awaited_once()
        assert pool.get_loaded_model_ids() == ["model-b"]

    @pytest.mark.asyncio
    async def test_busy_model_unloads_after_it_finishes(self, pool):
        engines, create_engine = self._engine_factory()
        with patch("omlx.engine_pool.BatchedEngine", side_effect=create_engine):
            await pool.get_engine("model-a")
            engines["model-a"].has_active_requests.return_value = True
            await pool.get_engine("model-b")

        engines["model-a"].stop.assert_not_awaited()
        assert pool.get_loaded_model_ids() == ["model-a", "model-b"]

        settings_manager = MagicMock()
        settings_manager.get_settings.return_value.ttl_seconds = None
        engines["model-a"].has_active_requests.return_value = False
        expired = await pool.check_ttl_expirations(settings_manager)

        assert expired == ["model-a"]
        assert pool.get_loaded_model_ids() == ["model-b"]


class TestEnginePoolTTL:
    """Tests for TTL expiration checking."""

    @pytest.fixture
    def pool_with_loaded_model(self, small_mock_model_dir):
        """Create pool with a mock-loaded model."""
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(small_mock_model_dir))

        # Mock-load model-a
        entry = pool._entries["model-a"]
        entry.engine = MagicMock(spec=[])
        entry.engine.stop = AsyncMock()
        entry.engine.has_active_requests = MagicMock(return_value=False)
        entry.last_access = 100.0  # Old access time
        pool._current_model_memory = entry.estimated_size
        return pool

    @pytest.mark.asyncio
    async def test_ttl_expires_idle_model(self, pool_with_loaded_model):
        """Test that TTL unloads idle model."""
        pool = pool_with_loaded_model
        settings_manager = MagicMock()
        settings = MagicMock()
        settings.ttl_seconds = 60
        settings_manager.get_settings.return_value = settings

        with patch("time.time", return_value=200.0):  # 100s idle > 60s TTL
            expired = await pool.check_ttl_expirations(settings_manager)

        assert "model-a" in expired
        assert pool._entries["model-a"].engine is None

    @pytest.mark.asyncio
    async def test_ttl_skips_model_within_ttl(self, pool_with_loaded_model):
        """Test that TTL does not unload model within TTL."""
        pool = pool_with_loaded_model
        settings_manager = MagicMock()
        settings = MagicMock()
        settings.ttl_seconds = 300
        settings_manager.get_settings.return_value = settings

        with patch("time.time", return_value=200.0):  # 100s idle < 300s TTL
            expired = await pool.check_ttl_expirations(settings_manager)

        assert expired == []
        assert pool._entries["model-a"].engine is not None

    @pytest.mark.asyncio
    async def test_ttl_skips_no_ttl_model(self, pool_with_loaded_model):
        """Test that models without TTL are not unloaded."""
        pool = pool_with_loaded_model
        settings_manager = MagicMock()
        settings = MagicMock()
        settings.ttl_seconds = None
        settings_manager.get_settings.return_value = settings

        with patch("time.time", return_value=99999.0):
            expired = await pool.check_ttl_expirations(settings_manager)

        assert expired == []
        assert pool._entries["model-a"].engine is not None

    @pytest.mark.asyncio
    async def test_ttl_skips_pinned_model(self, pool_with_loaded_model):
        """Test that pinned models are not unloaded by TTL."""
        pool = pool_with_loaded_model
        pool._entries["model-a"].is_pinned = True

        settings_manager = MagicMock()
        settings = MagicMock()
        settings.ttl_seconds = 60
        settings_manager.get_settings.return_value = settings

        with patch("time.time", return_value=200.0):
            expired = await pool.check_ttl_expirations(settings_manager)

        assert expired == []
        assert pool._entries["model-a"].engine is not None

    @pytest.mark.asyncio
    async def test_ttl_skips_model_with_active_requests(self, pool_with_loaded_model):
        """Test that TTL does not unload model with active requests."""
        pool = pool_with_loaded_model

        # Mock an engine that reports active requests
        mock_engine = MagicMock()
        mock_engine.has_active_requests.return_value = True

        pool._entries["model-a"].engine = mock_engine

        settings_manager = MagicMock()
        settings = MagicMock()
        settings.ttl_seconds = 60
        settings_manager.get_settings.return_value = settings

        with patch("time.time", return_value=200.0):
            expired = await pool.check_ttl_expirations(settings_manager)

        assert expired == []
        # last_access should be refreshed
        assert pool._entries["model-a"].last_access == 200.0

    @pytest.mark.asyncio
    async def test_ttl_falls_back_to_global_idle_timeout(self, pool_with_loaded_model):
        """Per-model TTL None falls back to global idle timeout."""
        pool = pool_with_loaded_model
        settings_manager = MagicMock()
        settings = MagicMock()
        settings.ttl_seconds = None
        settings_manager.get_settings.return_value = settings

        with patch("time.time", return_value=200.0):  # 100s idle > 60s global
            expired = await pool.check_ttl_expirations(
                settings_manager, global_idle_timeout_seconds=60
            )

        assert "model-a" in expired
        assert pool._entries["model-a"].engine is None

    @pytest.mark.asyncio
    async def test_ttl_global_disabled_when_none(self, pool_with_loaded_model):
        """Per-model None + global None keeps model loaded."""
        pool = pool_with_loaded_model
        settings_manager = MagicMock()
        settings = MagicMock()
        settings.ttl_seconds = None
        settings_manager.get_settings.return_value = settings

        with patch("time.time", return_value=99999.0):
            expired = await pool.check_ttl_expirations(
                settings_manager, global_idle_timeout_seconds=None
            )

        assert expired == []
        assert pool._entries["model-a"].engine is not None

    @pytest.mark.asyncio
    async def test_per_model_ttl_overrides_global(self, pool_with_loaded_model):
        """Per-model TTL wins over global idle timeout."""
        pool = pool_with_loaded_model
        settings_manager = MagicMock()
        settings = MagicMock()
        settings.ttl_seconds = 300  # per-model wider than global
        settings_manager.get_settings.return_value = settings

        with patch("time.time", return_value=200.0):  # 100s idle < 300s per-model
            expired = await pool.check_ttl_expirations(
                settings_manager, global_idle_timeout_seconds=60
            )

        assert expired == []
        assert pool._entries["model-a"].engine is not None


class TestHasActiveRequests:
    """Tests for has_active_requests() on engine types."""

    def test_base_non_streaming_engine_active_count(self):
        """Test BaseNonStreamingEngine active request tracking."""
        from omlx.engine.base import BaseNonStreamingEngine

        class DummyEngine(BaseNonStreamingEngine):
            @property
            def model_name(self):
                return "dummy"

            async def start(self):
                pass

            async def stop(self):
                pass

            def get_stats(self):
                return {}

        engine = DummyEngine()
        assert engine.has_active_requests() is False
        assert engine.active_request_count() == 0

        with engine._active_lock:
            engine._active_count += 1
        assert engine.has_active_requests() is True
        assert engine.active_request_count() == 1

        with engine._active_lock:
            engine._active_count -= 1
        assert engine.has_active_requests() is False
        assert engine.active_request_count() == 0

    def test_batched_engine_has_active_requests(self):
        """Test BatchedEngine.has_active_requests() via _output_collectors."""
        from omlx.engine.batched import BatchedEngine

        engine = BatchedEngine.__new__(BatchedEngine)
        engine._engine = None
        assert engine.has_active_requests() is False
        assert engine.active_request_count() == 0

        # Simulate engine with active collectors
        mock_engine_core = MagicMock()
        mock_inner = MagicMock()
        mock_inner._output_collectors = {"req1": MagicMock()}
        mock_engine_core.engine = mock_inner
        engine._engine = mock_engine_core
        assert engine.has_active_requests() is True
        assert engine.active_request_count() == 1

        mock_inner._output_collectors = {"req1": MagicMock(), "req2": MagicMock()}
        assert engine.active_request_count() == 2

        # Empty collectors
        mock_inner._output_collectors = {}
        assert engine.has_active_requests() is False
        assert engine.active_request_count() == 0

    def test_vlm_engine_has_active_requests(self):
        """Test VLMBatchedEngine.has_active_requests() via _output_collectors."""
        from omlx.engine.vlm import VLMBatchedEngine

        engine = VLMBatchedEngine.__new__(VLMBatchedEngine)
        engine._engine = None
        assert engine.has_active_requests() is False
        assert engine.active_request_count() == 0

        mock_engine_core = MagicMock()
        mock_inner = MagicMock()
        mock_inner._output_collectors = {"req1": MagicMock()}
        mock_engine_core.engine = mock_inner
        engine._engine = mock_engine_core
        assert engine.has_active_requests() is True
        assert engine.active_request_count() == 1


class TestResolveModelId:
    """Tests for resolve_model_id method."""

    def test_direct_match(self, small_mock_model_dir):
        """Test direct model_id match returns immediately."""
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(small_mock_model_dir))

        result = pool.resolve_model_id("model-a", settings_manager=None)
        assert result == "model-a"

    def test_alias_match(self, small_mock_model_dir, tmp_path):
        """Test alias resolution returns real model_id."""
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(small_mock_model_dir))

        settings_manager = ModelSettingsManager(tmp_path)
        settings_manager.set_settings("model-a", ModelSettings(model_alias="gpt-4"))
        settings_manager.set_settings("model-b", ModelSettings())

        result = pool.resolve_model_id("gpt-4", settings_manager)
        assert result == "model-a"

    def test_no_match_returns_original(self, small_mock_model_dir, tmp_path):
        """Test unresolved name returns original string."""
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(small_mock_model_dir))

        settings_manager = ModelSettingsManager(tmp_path)
        settings_manager.set_settings("model-a", ModelSettings())

        result = pool.resolve_model_id("nonexistent", settings_manager)
        assert result == "nonexistent"

    def test_alias_match_no_settings_manager(self, small_mock_model_dir):
        """Test with None settings_manager falls back to direct match only."""
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(small_mock_model_dir))

        result = pool.resolve_model_id("some-alias", settings_manager=None)
        assert result == "some-alias"

    def test_provider_prefix_alias_match(self, small_mock_model_dir, tmp_path):
        """Test alias resolution with provider prefix (e.g. omlx/alias)."""
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(small_mock_model_dir))

        settings_manager = ModelSettingsManager(tmp_path)
        settings_manager.set_settings("model-a", ModelSettings(model_alias="gpt-4"))
        settings_manager.set_settings("model-b", ModelSettings())

        result = pool.resolve_model_id("omlx/gpt-4", settings_manager)
        assert result == "model-a"

    def test_provider_prefix_direct_match(self, small_mock_model_dir):
        """Test direct match with provider prefix (e.g. provider/model-a)."""
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(small_mock_model_dir))

        result = pool.resolve_model_id("provider/model-a", settings_manager=None)
        assert result == "model-a"

    def test_provider_prefix_no_match(self, small_mock_model_dir, tmp_path):
        """Test prefix strip still returns original when no match found."""
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(small_mock_model_dir))

        settings_manager = ModelSettingsManager(tmp_path)
        settings_manager.set_settings("model-a", ModelSettings())

        result = pool.resolve_model_id("omlx/nonexistent", settings_manager)
        assert result == "omlx/nonexistent"

    def test_case_insensitive_match(self, small_mock_model_dir):
        """Test case-insensitive fallback when exact match fails."""
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(small_mock_model_dir))

        result = pool.resolve_model_id("MODEL-A", settings_manager=None)
        assert result == "model-a"

    def test_case_insensitive_with_provider_prefix(self, small_mock_model_dir):
        """Test case-insensitive match after stripping provider prefix."""
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(small_mock_model_dir))

        result = pool.resolve_model_id("omlx/MODEL-B", settings_manager=None)
        assert result == "model-b"

    def test_claude_tier_alias_never_shadows_models_or_aliases(
        self, small_mock_model_dir, tmp_path
    ):
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(small_mock_model_dir))
        settings_manager = ModelSettingsManager(tmp_path)
        settings_manager.set_settings(
            "model-a", ModelSettings(model_alias="claude-haiku")
        )
        tiers = {
            "claude-sonnet": "model-b",
            "claude-haiku": "model-b",
            "model-a": "model-b",
        }

        def resolve(name):
            return pool.resolve_model_id(name, settings_manager, tiers)

        assert resolve("claude-sonnet") == "model-b"
        assert resolve("omlx/claude-sonnet") == "model-b"
        assert resolve("claude-haiku") == "model-a"
        assert resolve("model-a") == "model-a"

class TestMemorySettleBarrier:
    """Tests for memory settle barrier in _unload_engine()."""

    @pytest.fixture
    def pool_with_loaded_model(self, small_mock_model_dir, monkeypatch):
        """Create pool with a mock-loaded model for settle barrier testing.

        Sets estimated_size to 5GB. With scaled tolerance
        (max(2GB, 5% of 5GB) = max(2GB, 0.25GB) = 2GB), the barrier
        requires at least 3GB freed.
        """
        monkeypatch.setattr("omlx.engine_pool.gc", MagicMock())
        pool = _make_pool(ceiling=100 * 1024**3)
        pool.discover_models(str(small_mock_model_dir))

        entry = pool._entries["model-a"]
        entry.estimated_size = 5 * 1024**3  # 5GB (> 2GB tolerance)
        mock_engine = MagicMock()
        mock_engine.stop = AsyncMock()
        mock_engine.has_active_requests = MagicMock(return_value=False)
        entry.engine = mock_engine
        entry.last_access = 100.0
        pool._current_model_memory = entry.estimated_size
        return pool

    @pytest.mark.asyncio
    async def test_settle_succeeds_first_round(self, pool_with_loaded_model):
        """Test that settle barrier passes on first round when memory is freed."""
        pool = pool_with_loaded_model
        est_size = pool._entries["model-a"].estimated_size  # 5GB
        initial_memory = pool._current_model_memory

        # Pre-unload: 10GB active. After GC: drops to 5GB (5GB freed >= 3GB needed).
        active_memory_values = [10 * 1024**3, 5 * 1024**3]
        call_idx = [0]

        def mock_get_active():
            val = active_memory_values[min(call_idx[0], len(active_memory_values) - 1)]
            call_idx[0] += 1
            return val

        with (
            patch("omlx.engine_pool.mx") as mock_mx,
            patch("omlx.engine_pool.get_mlx_executor", return_value=None),
            patch("asyncio.sleep", new_callable=AsyncMock),
        ):
            mock_mx.get_active_memory = mock_get_active
            mock_mx.synchronize = MagicMock()
            mock_mx.clear_cache = MagicMock()

            await pool._unload_engine("model-a")

        assert pool._entries["model-a"].engine is None
        assert pool._current_model_memory == initial_memory - est_size

    @pytest.mark.asyncio
    @pytest.mark.parametrize("offload", [False, True])
    async def test_v41_settle_tracks_metal_engram_and_admission(
        self, pool_with_loaded_model, offload, caplog
    ):
        from omlx.model_settings import ModelSettings
        from omlx.patches.deepseek_v41.residency import EngramResidencyEstimate

        pool = pool_with_loaded_model
        entry = pool._entries["model-a"]
        entry.config_model_type = "deepseek_v41"
        gib = 1024**3
        estimate = EngramResidencyEstimate(True, 80 * gib, 50 * gib, 30 * gib)
        settings = ModelSettings(deepseek_v41_engram_ssd_offload=offload)
        with patch(
            "omlx.patches.deepseek_v41.residency.deepseek_v41_residency_estimate",
            return_value=estimate,
        ):
            entry.runtime_estimated_size = pool._entry_runtime_resident_size(
                entry, settings
            )
            entry.runtime_settle_size = pool._entry_runtime_resident_size(
                entry, settings, include_ane_reservation=False,
            )
        charge = (50 if offload else 80) * gib
        assert entry.runtime_estimated_size == charge
        assert entry.runtime_settle_size == charge
        pool._current_model_memory = charge

        def active_memory():
            assert pool._current_model_memory == charge
            return next(readings)

        readings = iter([charge + gib, gib])
        with (
            patch("omlx.engine_pool.mx") as mock_mx,
            patch("omlx.engine_pool.get_mlx_executor", return_value=None),
            patch("asyncio.sleep", new_callable=AsyncMock) as sleep,
        ):
            mock_mx.get_active_memory.side_effect = active_memory
            await pool._unload_engine("model-a")
        assert pool._current_model_memory == 0
        assert "Settle barrier timed out" not in caplog.text
        assert mock_mx.get_active_memory.call_count == 2
        assert not any(call.args == (0.1,) for call in sleep.call_args_list)

    @pytest.mark.asyncio
    async def test_settle_bails_when_freed_plateaus_short(
        self, pool_with_loaded_model, caplog
    ):
        """A non-zero plateau short of the bar ends the barrier (#2757)."""
        pool = pool_with_loaded_model
        # Need >= 3GB freed; 0.6GB is freed and then stays flat.
        freed_short = 10 * 1024**3 - int(0.6 * 1024**3)
        sleep_calls = []

        async def mock_sleep(duration):
            sleep_calls.append(duration)

        with (
            caplog.at_level(logging.INFO),
            patch("omlx.engine_pool.mx") as mock_mx,
            patch("omlx.engine_pool.get_mlx_executor", return_value=None),
            patch("asyncio.sleep", side_effect=mock_sleep),
        ):
            mock_mx.get_active_memory = MagicMock(
                side_effect=[10 * 1024**3] + [freed_short] * 12
            )
            mock_mx.synchronize = MagicMock()
            mock_mx.clear_cache = MagicMock()

            await pool._unload_engine("model-a")

        assert "stalled at" in caplog.text
        assert "Settle barrier timed out" not in caplog.text
        # Pre-unload sample + 2 settle rounds, and no emergency reclaim.
        assert mock_mx.get_active_memory.call_count == 3
        assert 1.0 not in sleep_calls
        assert pool._current_model_memory == 0
        assert pool._entries["model-a"].engine is None

    @pytest.mark.asyncio
    async def test_settle_keeps_waiting_while_footprint_pending(
        self, pool_with_loaded_model
    ):
        """A plateau does not end the barrier while the footprint lags."""
        pool = pool_with_loaded_model
        freed_short = 10 * 1024**3 - int(0.6 * 1024**3)

        with (
            patch("omlx.engine_pool.mx") as mock_mx,
            patch("omlx.engine_pool.get_phys_footprint", return_value=50 * 1024**3),
            patch("omlx.engine_pool.get_mlx_executor", return_value=None),
            patch("asyncio.sleep", new_callable=AsyncMock),
        ):
            mock_mx.get_active_memory = MagicMock(
                side_effect=[10 * 1024**3] + [freed_short] * 12
            )
            mock_mx.synchronize = MagicMock()
            mock_mx.clear_cache = MagicMock()

            await pool._unload_engine("model-a")

        # Pre-unload + 10 settle rounds + the emergency reclaim's own check.
        assert mock_mx.get_active_memory.call_count == 12

    @pytest.mark.asyncio
    async def test_settle_takes_multiple_rounds(self, pool_with_loaded_model):
        """Test settle barrier succeeds after multiple rounds of GC."""
        pool = pool_with_loaded_model
        # est_size = 5GB, tolerance = 2GB, so need >= 3GB freed
        # Pre-unload: 10GB. Need active <= 7GB to settle.
        # Round 1: 9GB (freed=1GB < 3GB), Round 2: 8GB (freed=2GB < 3GB),
        # Round 3: 5GB (freed=5GB >= 3GB) → settled
        active_memory_values = [10 * 1024**3, 9 * 1024**3, 8 * 1024**3, 5 * 1024**3]
        call_idx = [0]

        def mock_get_active():
            val = active_memory_values[min(call_idx[0], len(active_memory_values) - 1)]
            call_idx[0] += 1
            return val

        sleep_calls = []

        async def mock_sleep(duration):
            sleep_calls.append(duration)

        with (
            patch("omlx.engine_pool.mx") as mock_mx,
            patch("omlx.engine_pool.get_mlx_executor", return_value=None),
            patch("asyncio.sleep", side_effect=mock_sleep),
        ):
            mock_mx.get_active_memory = mock_get_active
            mock_mx.synchronize = MagicMock()
            mock_mx.clear_cache = MagicMock()

            await pool._unload_engine("model-a")

        # Should have slept at least once (0.5s between rounds)
        assert any(d == 0.5 for d in sleep_calls)
        assert pool._entries["model-a"].engine is None
        assert pool._current_model_memory == 0

    @pytest.mark.asyncio
    async def test_settle_timeout_triggers_emergency(self, pool_with_loaded_model):
        """Test emergency reclaim is triggered when settle barrier times out."""
        pool = pool_with_loaded_model
        # est_size = 5GB, tolerance = 2GB, need >= 3GB freed
        # Memory stays at 10GB during all 10 settle rounds (0GB freed < 3GB)
        # After emergency reclaim: drops to safe level
        settle_calls = [0]

        def mock_get_active():
            settle_calls[0] += 1
            # 1 pre-unload + 10 settle rounds (each calls once) = 11
            # After emergency: return safe level
            if settle_calls[0] <= 11:
                return 10 * 1024**3
            return 0

        sleep_calls = []

        async def mock_sleep(duration):
            sleep_calls.append(duration)

        with (
            patch("omlx.engine_pool.mx") as mock_mx,
            patch("omlx.engine_pool.get_mlx_executor", return_value=None),
            patch("asyncio.sleep", side_effect=mock_sleep),
        ):
            mock_mx.get_active_memory = mock_get_active
            mock_mx.synchronize = MagicMock()
            mock_mx.clear_cache = MagicMock()

            await pool._unload_engine("model-a")

        # Emergency reclaim uses 1.0s sleeps (3 rounds)
        assert sleep_calls.count(1.0) == 3
        assert pool._entries["model-a"].engine is None

    @pytest.mark.asyncio
    async def test_emergency_reclaim_failure_logs_error(self, pool_with_loaded_model):
        """Test error is logged when emergency reclaim fails to free enough memory."""
        pool = pool_with_loaded_model

        # Memory never drops — stays at 10GB throughout (well above 5GB threshold)
        with (
            patch("omlx.engine_pool.mx") as mock_mx,
            patch("omlx.engine_pool.get_mlx_executor", return_value=None),
            patch("asyncio.sleep", new_callable=AsyncMock),
        ):
            mock_mx.get_active_memory = MagicMock(return_value=10 * 1024**3)
            mock_mx.synchronize = MagicMock()
            mock_mx.clear_cache = MagicMock()

            with patch("omlx.engine_pool.logger") as mock_logger:
                await pool._unload_engine("model-a")

            # Should have logged an error about emergency reclaim failure
            error_calls = [str(c) for c in mock_logger.error.call_args_list]
            assert any("Emergency reclaim failed" in s for s in error_calls)

    @pytest.mark.asyncio
    async def test_memory_counter_decremented_after_barrier(
        self, pool_with_loaded_model
    ):
        """Regression test: _current_model_memory must not be decremented
        before the settle barrier completes."""
        pool = pool_with_loaded_model
        est_size = pool._entries["model-a"].estimated_size  # 5GB
        original_memory = pool._current_model_memory

        memory_during_settle = []

        def mock_get_active():
            # Record the pool's memory counter state during settle polling
            memory_during_settle.append(pool._current_model_memory)
            # Return high value for 3 rounds, then settle
            # Need >= 3GB freed (5GB - 2GB tolerance)
            if len(memory_during_settle) <= 3:
                return 10 * 1024**3  # 0GB freed
            return 5 * 1024**3  # 5GB freed >= 3GB needed

        with (
            patch("omlx.engine_pool.mx") as mock_mx,
            patch("omlx.engine_pool.get_mlx_executor", return_value=None),
            patch("asyncio.sleep", new_callable=AsyncMock),
        ):
            mock_mx.get_active_memory = mock_get_active
            mock_mx.synchronize = MagicMock()
            mock_mx.clear_cache = MagicMock()

            await pool._unload_engine("model-a")

        # During settle barrier, memory counter should NOT have been decremented
        for mem in memory_during_settle[:-1]:
            assert mem == original_memory, (
                f"Memory counter was {mem} during settle, expected {original_memory}. "
                "Counter must not be decremented before barrier completes."
            )

        # After barrier, it should be decremented
        assert pool._current_model_memory == original_memory - est_size

    @pytest.mark.asyncio
    async def test_settle_large_model_proportional_tolerance(
        self, small_mock_model_dir
    ):
        """Test that settle tolerance scales with model size for large models.

        For a 60GB model, 5% = 3GB > 2GB floor, so tolerance = 3GB.
        min_expected_freed = 60GB - 3GB = 57GB.
        """
        pool = _make_pool(ceiling=200 * 1024**3)
        pool.discover_models(str(small_mock_model_dir))

        entry = pool._entries["model-a"]
        entry.estimated_size = 60 * 1024**3  # 60GB
        mock_engine = MagicMock()
        mock_engine.stop = AsyncMock()
        mock_engine.has_active_requests = MagicMock(return_value=False)
        entry.engine = mock_engine
        entry.last_access = 100.0
        pool._current_model_memory = entry.estimated_size

        # Freed = 80 - 23 = 57GB. With proportional tolerance (3GB) this
        # settles, but would fail with the old fixed 2GB tolerance (needed 58GB).
        active_memory_values = [80 * 1024**3, 23 * 1024**3]
        call_idx = [0]

        def mock_get_active():
            val = active_memory_values[min(call_idx[0], len(active_memory_values) - 1)]
            call_idx[0] += 1
            return val

        with (
            patch("omlx.engine_pool.mx") as mock_mx,
            patch("omlx.engine_pool.get_mlx_executor", return_value=None),
            patch("asyncio.sleep", new_callable=AsyncMock),
        ):
            mock_mx.get_active_memory = mock_get_active
            mock_mx.synchronize = MagicMock()
            mock_mx.clear_cache = MagicMock()

            await pool._unload_engine("model-a")

        assert pool._entries["model-a"].engine is None
        assert pool._current_model_memory == 0

    @pytest.mark.asyncio
    async def test_settle_small_model_uses_floor_tolerance(self, small_mock_model_dir):
        """Test that 2GB floor tolerance applies for small models.

        For a 1GB model, 5% = 0.05GB << 2GB, so tolerance = 2GB floor.
        min_expected_freed = max(0, 1GB - 2GB) = 0, settle is trivially true.
        """
        pool = _make_pool(ceiling=100 * 1024**3)
        pool.discover_models(str(small_mock_model_dir))

        entry = pool._entries["model-a"]
        entry.estimated_size = 1 * 1024**3  # 1GB
        mock_engine = MagicMock()
        mock_engine.stop = AsyncMock()
        mock_engine.has_active_requests = MagicMock(return_value=False)
        entry.engine = mock_engine
        entry.last_access = 100.0
        pool._current_model_memory = entry.estimated_size

        # Even 0 freed should settle (min_expected_freed = 0)
        active_memory_values = [10 * 1024**3, 10 * 1024**3]
        call_idx = [0]

        def mock_get_active():
            val = active_memory_values[min(call_idx[0], len(active_memory_values) - 1)]
            call_idx[0] += 1
            return val

        with (
            patch("omlx.engine_pool.mx") as mock_mx,
            patch("omlx.engine_pool.get_mlx_executor", return_value=None),
            patch("asyncio.sleep", new_callable=AsyncMock),
        ):
            mock_mx.get_active_memory = mock_get_active
            mock_mx.synchronize = MagicMock()
            mock_mx.clear_cache = MagicMock()

            await pool._unload_engine("model-a")

        assert pool._entries["model-a"].engine is None
        assert pool._current_model_memory == 0

    @pytest.mark.asyncio
    @pytest.mark.parametrize("concurrent", [False, True])
    async def test_settle_waits_for_delayed_footprint(
        self, pool_with_loaded_model, concurrent
    ):
        pool = pool_with_loaded_model
        entry = pool._entries["model-a"]
        entry.runtime_settle_size = 10 * 1024**3
        if concurrent:
            other = MagicMock()
            other.has_active_requests.return_value = True
            pool._entries["model-b"].engine = other
        sleeps = []

        async def record_sleep(duration):
            sleeps.append(duration)

        with (
            patch("omlx.engine_pool.mx") as mx,
            patch("omlx.engine_pool.get_mlx_executor", return_value=None),
            patch(
                "omlx.engine_pool.get_phys_footprint",
                side_effect=[12 * 1024**3, 9 * 1024**3, 1 * 1024**3],
            ),
            patch("asyncio.sleep", side_effect=record_sleep),
        ):
            mx.get_active_memory.side_effect = [10 * 1024**3, 0, 0]
            await pool._unload_engine("model-a")
        assert sleeps.count(0.5) == (0 if concurrent else 1)
        assert entry.engine is None

    @pytest.mark.asyncio
    async def test_settle_bails_out_under_concurrent_activity(
        self, pool_with_loaded_model, caplog
    ):
        """1774 regression: with another engine serving, the global freed
        delta is unmeasurable (it can read negative as the other engine
        allocates). The barrier must bail after one sample instead of burning
        10 settle rounds + emergency reclaim — ~8s of gc/synchronize/
        clear_cache serialized against live decode, under the pool lock.
        """
        pool = pool_with_loaded_model

        # Second entry actively serving.
        other_engine = MagicMock()
        other_engine.has_active_requests = MagicMock(return_value=True)
        pool._entries["model-b"].engine = other_engine

        # Global gauge RISES during settle (concurrent prefill/KV growth),
        # so freed = pre_unload - active_now is negative every round.
        call_idx = [0]

        def rising_gauge():
            val = (10 + call_idx[0]) * 1024**3
            call_idx[0] += 1
            return val

        sleep_calls: list[float] = []

        async def record_sleep(duration, *args, **kwargs):
            sleep_calls.append(duration)

        with (
            patch("omlx.engine_pool.mx") as mock_mx,
            patch("omlx.engine_pool.get_mlx_executor", return_value=None),
            patch("asyncio.sleep", side_effect=record_sleep),
            caplog.at_level(logging.DEBUG, logger="omlx.engine_pool"),
        ):
            mock_mx.get_active_memory = rising_gauge
            mock_mx.synchronize = MagicMock()
            mock_mx.clear_cache = MagicMock()

            await pool._unload_engine("model-a")

        assert "indeterminate under concurrent activity" in caplog.text
        # No settle-round burn, no timeout warning, no emergency reclaim.
        assert sleep_calls.count(0.5) == 0
        assert "Settle barrier timed out" not in caplog.text
        assert "Emergency reclaim" not in caplog.text
        # Only the initial pre-barrier release cycle touched the executor.
        assert mock_mx.synchronize.call_count == 1
        assert mock_mx.clear_cache.call_count == 1
        # The unload itself still completes and is accounted.
        assert pool._entries["model-a"].engine is None
        assert pool._current_model_memory == 0

    @pytest.mark.asyncio
    async def test_settle_bails_out_while_another_model_loads(
        self, pool_with_loaded_model, caplog
    ):
        """#2312: a loading entry (``is_loading=True``, ``engine`` still
        None) allocates weights concurrently, so the freed delta is just as
        unmeasurable as with a serving entry — the reporter's restart log
        showed freed=-27.46GB while a large model loaded next to a TTS
        unload. The barrier must take the indeterminate bail, not the
        negative-freed timeout + emergency reclaim path.
        """
        pool = pool_with_loaded_model

        entry_b = pool._entries["model-b"]
        entry_b.engine = None
        entry_b.is_loading = True

        call_idx = [0]

        def rising_gauge():
            val = (10 + call_idx[0]) * 1024**3
            call_idx[0] += 1
            return val

        sleep_calls: list[float] = []

        async def record_sleep(duration, *args, **kwargs):
            sleep_calls.append(duration)

        with (
            patch("omlx.engine_pool.mx") as mock_mx,
            patch("omlx.engine_pool.get_mlx_executor", return_value=None),
            patch("asyncio.sleep", side_effect=record_sleep),
            caplog.at_level(logging.DEBUG, logger="omlx.engine_pool"),
        ):
            mock_mx.get_active_memory = rising_gauge
            mock_mx.synchronize = MagicMock()
            mock_mx.clear_cache = MagicMock()

            await pool._unload_engine("model-a")

        assert "indeterminate under concurrent activity" in caplog.text
        assert sleep_calls.count(0.5) == 0
        assert "Settle barrier timed out" not in caplog.text
        assert "Emergency reclaim" not in caplog.text
        assert pool._entries["model-a"].engine is None
        assert pool._current_model_memory == 0

    @pytest.mark.asyncio
    async def test_settle_still_waits_when_pool_otherwise_idle(
        self, pool_with_loaded_model, caplog
    ):
        """Idle-pool behavior is unchanged (#768 protection): with no other
        entry serving, an unsatisfied barrier still burns its settle rounds
        and escalates to emergency reclaim.
        """
        pool = pool_with_loaded_model

        call_idx = [0]

        def rising_gauge():
            val = (10 + call_idx[0]) * 1024**3
            call_idx[0] += 1
            return val

        with (
            patch("omlx.engine_pool.mx") as mock_mx,
            patch("omlx.engine_pool.get_mlx_executor", return_value=None),
            patch("asyncio.sleep", new_callable=AsyncMock),
            caplog.at_level(logging.DEBUG, logger="omlx.engine_pool"),
        ):
            mock_mx.get_active_memory = rising_gauge
            mock_mx.synchronize = MagicMock()
            mock_mx.clear_cache = MagicMock()

            await pool._unload_engine("model-a")

        assert "indeterminate under concurrent activity" not in caplog.text
        assert "Settle barrier timed out" in caplog.text
        # Full barrier behavior preserved: 1 initial release cycle + 10 settle
        # rounds + 3 emergency-reclaim rounds on the executor.
        assert mock_mx.synchronize.call_count == 14
        assert mock_mx.clear_cache.call_count == 14

    def test_other_entries_serving_in_use_lease_counts(self, pool_with_loaded_model):
        """The in-use lease (acquired but not yet active) also marks the pool
        as serving — eviction paths already treat it as activity (#1667).
        """
        pool = pool_with_loaded_model
        entry_b = pool._entries["model-b"]

        assert pool._other_entries_serving("model-a") is False

        entry_b.engine = MagicMock()
        entry_b.engine.has_active_requests = MagicMock(return_value=False)
        assert pool._other_entries_serving("model-a") is False

        entry_b.in_use = 1
        assert pool._other_entries_serving("model-a") is True

    @pytest.mark.asyncio
    async def test_unload_survives_metal_command_buffer_error(
        self, pool_with_loaded_model
    ):
        """A pending Metal error at unload must not leak the memory accounting."""
        pool = pool_with_loaded_model
        est_size = pool._entries["model-a"].estimated_size  # 5GB
        initial_memory = pool._current_model_memory
        oom_error = RuntimeError(
            "[METAL] Command buffer execution failed: Insufficient Memory "
            "(00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)"
        )

        with (
            patch("omlx.engine_pool.mx") as mock_mx,
            patch("omlx.engine_pool.get_mlx_executor", return_value=None),
            patch("omlx.engine_pool.get_phys_footprint", return_value=0),
            patch("asyncio.sleep", new_callable=AsyncMock),
        ):
            mock_mx.get_active_memory = MagicMock(
                side_effect=[10 * 1024**3, 5 * 1024**3]
            )
            mock_mx.synchronize = MagicMock(side_effect=[oom_error, None])
            mock_mx.clear_cache = MagicMock()

            await pool._unload_engine("model-a")

        assert pool._entries["model-a"].engine is None
        assert pool._current_model_memory == initial_memory - est_size

    @pytest.mark.asyncio
    async def test_unload_exits_on_submissions_ignored(self, pool_with_loaded_model):
        """SubmissionsIgnored at unload exits instead of retrying."""
        pool = pool_with_loaded_model
        sub_ignored = RuntimeError(
            "[METAL] Command buffer execution failed: GPU submissions ignored "
            "(00000008:kIOGPUCommandBufferCallbackErrorSubmissionsIgnored)"
        )

        with (
            patch("omlx.engine_pool.mx") as mock_mx,
            patch("omlx.engine_pool.get_mlx_executor", return_value=None),
            patch("omlx.engine_pool.get_phys_footprint", return_value=0),
            patch("asyncio.sleep", new_callable=AsyncMock),
            patch("omlx.utils.fatal.fatal_exit", side_effect=SystemExit) as fatal_exit,
        ):
            mock_mx.get_active_memory = MagicMock(return_value=0)
            mock_mx.synchronize = MagicMock(side_effect=[sub_ignored])
            mock_mx.clear_cache = MagicMock()

            with pytest.raises(SystemExit):
                await pool._stop_and_unload_engine("model-a")

        fatal_exit.assert_called_once()
        assert str(sub_ignored) in str(fatal_exit.call_args.args[0])


class TestEnginePoolInUseLease:
    """Tests for the acquire-vs-use in-use lease (#1667).

    The memory enforcer must never evict an engine that a request has
    acquired but not yet registered activity on. The lease is taken under the
    pool lock at acquire time and skipped by every eviction path, in addition
    to the existing has_active_requests() gate.
    """

    @staticmethod
    def _loaded_entry(model_id: str, last_access: float = 0.0) -> EngineEntry:
        engine = MagicMock()
        engine.has_active_requests.return_value = False  # looks idle
        engine.stop = AsyncMock()
        # Mirror TestEnginePoolPrefillEviction: no scheduler → prefill-idle.
        engine.scheduler = None
        engine._engine = None
        return EngineEntry(
            model_id=model_id,
            model_path=f"/models/{model_id}",
            model_type="embedding",
            engine_type="embedding",
            estimated_size=1024,
            engine=engine,
            last_access=last_access,
        )

    def test_engine_entry_in_use_default_zero(self):
        """EngineEntry exposes an in_use lease counter defaulting to 0."""
        entry = EngineEntry(
            model_id="x",
            model_path="/p",
            model_type="embedding",
            engine_type="embedding",
            estimated_size=1,
        )
        assert entry.in_use == 0

    def test_find_lru_victim_skips_in_use_engine(self):
        """An idle-looking engine with in_use > 0 must not be an LRU victim."""
        pool = _make_pool(ceiling=0)
        pool._entries = {
            "leased": self._loaded_entry("leased", last_access=1.0),  # oldest
            "free": self._loaded_entry("free", last_access=2.0),
        }
        pool._entries["leased"].in_use = 1

        victim = pool._find_lru_victim()
        # Without the lease the older "leased" would be picked; lease forces "free".
        assert victim == "free"

    def test_find_lru_victim_none_when_only_in_use(self):
        """If the only loaded engine is leased, there is no LRU victim."""
        pool = _make_pool(ceiling=0)
        pool._entries = {"leased": self._loaded_entry("leased", last_access=1.0)}
        pool._entries["leased"].in_use = 2

        assert pool._find_lru_victim() is None

    def test_is_idle_for_prefill_eviction_skips_in_use(self):
        """Prefill-pressure eviction must skip a leased (in_use > 0) engine."""
        pool = _make_pool(ceiling=0)
        entry = self._loaded_entry("leased")
        # Idle-looking → would be evictable, but the lease blocks it.
        assert pool._is_idle_for_prefill_eviction(entry) is True
        entry.in_use = 1
        assert pool._is_idle_for_prefill_eviction(entry) is False

    @pytest.mark.asyncio
    async def test_check_ttl_expirations_skips_in_use(self):
        """TTL eviction must not unload a leased engine even when idle past TTL."""
        pool = _make_pool(ceiling=0)
        entry = self._loaded_entry("leased", last_access=100.0)
        entry.in_use = 1
        pool._entries = {"leased": entry}

        settings_manager = MagicMock()
        settings = MagicMock()
        settings.ttl_seconds = 60
        settings_manager.get_settings.return_value = settings

        with patch("time.time", return_value=200.0):  # 100s idle > 60s TTL
            expired = await pool.check_ttl_expirations(settings_manager)

        assert expired == []
        assert pool._entries["leased"].engine is not None
        # in_use counts as activity → last_access refreshed
        assert pool._entries["leased"].last_access == 200.0

    @pytest.mark.asyncio
    async def test_release_engine_floors_at_zero(self):
        """release_engine decrements under lock and never goes below 0."""
        pool = _make_pool(ceiling=0)
        entry = self._loaded_entry("leased")
        entry.in_use = 1
        pool._entries = {"leased": entry}

        with patch("time.time", return_value=700.0):
            await pool.release_engine("leased")
        assert entry.in_use == 0
        assert entry.last_access == 700.0
        # Extra release is a no-op (floor at 0), not a negative count.
        with patch("time.time", return_value=705.0):
            await pool.release_engine("leased")
        assert entry.in_use == 0
        assert entry.last_access == 700.0
        # Unknown model id is a harmless no-op.
        await pool.release_engine("nope")

    @pytest.mark.asyncio
    async def test_release_starts_idle_ttl_at_completion(self):
        """A request longer than the TTL still gets the full TTL after it ends."""
        pool = _make_pool(ceiling=0)
        entry = self._loaded_entry("leased", last_access=100.0)
        entry.in_use = 1
        pool._entries = {"leased": entry}
        pool._unload_engine = AsyncMock()
        settings_manager = MagicMock()
        settings_manager.get_settings.return_value = SimpleNamespace(ttl_seconds=60)

        with patch("time.time", return_value=700.0):
            await pool.release_engine("leased")
        with patch("time.time", return_value=701.0):
            assert await pool.check_ttl_expirations(settings_manager) == []
        pool._unload_engine.assert_not_awaited()

        with patch("time.time", return_value=761.0):
            assert await pool.check_ttl_expirations(settings_manager) == ["leased"]
        pool._unload_engine.assert_awaited_once_with("leased")

    @pytest.mark.asyncio
    async def test_release_engine_survives_caller_cancellation_while_lock_waits(self):
        """A cancelled caller must not strand a lease behind the pool lock."""
        pool = _make_pool(ceiling=0)
        entry = self._loaded_entry("leased")
        entry.in_use = 1
        entry.pending_unload_reason = "manual unload"
        pool._unload_engine = AsyncMock()
        pool._entries = {"leased": entry}

        await pool._lock.acquire()
        caller = asyncio.create_task(pool.release_engine("leased"))
        try:
            await asyncio.sleep(0)
            assert len(pool._lease_release_tasks) == 1

            caller.cancel()
            with pytest.raises(asyncio.CancelledError):
                await caller

            assert entry.in_use == 1
            assert len(pool._lease_release_tasks) == 1
        finally:
            pool._lock.release()

        with patch("time.time", return_value=700.0):
            await pool._drain_lease_release_tasks()

        assert entry.in_use == 0
        assert entry.last_access == 700.0
        assert pool._lease_release_tasks == set()
        assert pool._find_lru_victim() == "leased"

    @pytest.mark.asyncio
    async def test_release_engine_unloads_pending_after_lease_drains(self):
        """Pending hard-pressure unload runs as soon as the lease drains."""
        pool = _make_pool(ceiling=0)
        entry = self._loaded_entry("leased")
        entry.in_use = 1
        entry.pending_unload_reason = "hard memory pressure"
        entry.abort_requested = True
        pool._entries = {"leased": entry}
        pool._unload_engine = AsyncMock()

        await pool.release_engine("leased")

        assert entry.in_use == 0
        assert entry.pending_unload_reason is None
        assert entry.abort_requested is False
        pool._unload_engine.assert_awaited_once_with("leased")

    @pytest.mark.asyncio
    async def test_release_engine_keeps_pending_while_scheduler_active(self):
        """A drained lease is not enough if scheduler requests are still active."""
        pool = _make_pool(ceiling=0)
        entry = self._loaded_entry("leased")
        entry.in_use = 1
        entry.engine.has_active_requests.return_value = True
        entry.pending_unload_reason = "hard memory pressure"
        entry.abort_requested = True
        pool._entries = {"leased": entry}
        pool._unload_engine = AsyncMock()

        with patch("time.time", return_value=700.0):
            await pool.release_engine("leased")

        assert entry.in_use == 0
        assert entry.last_access == 700.0
        assert entry.pending_unload_reason == "hard memory pressure"
        assert entry.abort_requested is True
        pool._unload_engine.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_manual_unload_waits_for_scheduler_quiescence(self):
        """Admin unload must not queue teardown behind a running MLX step."""
        pool = _make_pool(ceiling=0)
        entry = self._loaded_entry("leased")
        entry.is_pinned = True
        entry.in_use = 1
        entry.engine.has_active_requests.return_value = True
        scheduler = MagicMock()
        scheduler.has_requests.return_value = True
        scheduler.running = {"request-1": object()}
        scheduler.waiting = []
        scheduler.prefilling = []
        scheduler.requests = {"request-1": object()}
        entry.engine.scheduler = scheduler
        entry.engine.abort_all_requests = AsyncMock(return_value=1)
        pool._entries = {"leased": entry}
        pool._unload_engine = AsyncMock()

        unloaded = await pool.request_unload("leased")

        assert unloaded is False
        assert entry.pending_unload_reason == "manual unload"
        assert entry.pending_unload_allow_pinned is True
        assert entry.abort_requested is True
        entry.engine.abort_all_requests.assert_awaited_once_with(
            reason="Request aborted because model 'leased' is being unloaded",
            error_code="model_unloading",
        )
        pool._unload_engine.assert_not_awaited()
        with pytest.raises(ModelBusyError, match="unload is pending"):
            await pool.get_engine("leased")

        # The response collector can disappear before the executor applies the
        # deferred scheduler abort. Neither that nor the lease drain is enough.
        entry.engine.has_active_requests.return_value = False
        await pool.release_engine("leased")
        pool._unload_engine.assert_not_awaited()

        scheduler.has_requests.return_value = False
        scheduler.running = {}
        scheduler.requests = {}
        task = pool._pending_unload_tasks["leased"]
        await asyncio.wait_for(task, timeout=1)

        pool._unload_engine.assert_awaited_once_with("leased")
        assert entry.pending_unload_reason is None
        assert entry.pending_unload_allow_pinned is False
        assert entry.abort_requested is False

    @pytest.mark.asyncio
    async def test_manual_unload_stops_idle_engine_immediately(self):
        pool = _make_pool(ceiling=0)
        entry = self._loaded_entry("idle")
        entry.engine.abort_all_requests = AsyncMock(return_value=0)
        pool._entries = {"idle": entry}
        pool._unload_engine = AsyncMock()

        unloaded = await pool.request_unload("idle")

        assert unloaded is True
        pool._unload_engine.assert_awaited_once_with("idle")
        assert entry.engine.abort_all_requests.await_count == 0

    @pytest.mark.asyncio
    async def test_immediate_unload_fails_waiting_request(
        self, mock_model, mock_tokenizer
    ):
        pool = _make_pool(ceiling=0)
        entry = self._loaded_entry("model-a")
        entry.engine = BatchedEngine("model-a")
        pool._entries = {"model-a": entry}
        with (
            patch("omlx.engine_core.get_registry") as registry,
            patch("omlx.engine_pool.mx") as pool_mx,
            patch("omlx.engine_pool.get_phys_footprint", return_value=0),
        ):
            registry.return_value.acquire.return_value = True
            pool_mx.get_active_memory.return_value = 0
            entry.engine._engine = AsyncEngineCore(mock_model, mock_tokenizer)
            core = entry.engine._engine.engine
            await core.start()
            core.scheduler.has_requests = lambda: False
            request_id = await core.add_request(prompt="Hello")

            async def consume():
                async for _ in core.stream_outputs(request_id):
                    pass

            consumer = asyncio.create_task(consume())
            await pool._stop_and_unload_engine("model-a")

            with pytest.raises(RequestAbortedError, match="being unloaded"):
                await asyncio.wait_for(consumer, timeout=5)

    @pytest.mark.asyncio
    async def test_unload_without_abort_waits_for_lease_release(self):
        """Settings reloads let leased work finish before teardown (#3961)."""
        pool = _make_pool(ceiling=0)
        entry = self._loaded_entry("leased")
        entry.in_use = 1
        entry.engine.abort_all_requests = AsyncMock(return_value=0)
        pool._entries = {"leased": entry}
        pool._unload_engine = AsyncMock()

        unloaded = await pool.request_unload(
            "leased", reason="settings changed", abort_active=False
        )

        assert unloaded is False
        assert entry.pending_unload_reason == "settings changed"
        assert entry.abort_requested is False
        assert entry.engine.abort_all_requests.await_count == 0
        pool._unload_engine.assert_not_awaited()

        pending = pool._pending_unload_tasks["leased"]
        await pool.release_engine("leased")

        pool._unload_engine.assert_awaited_once_with("leased")
        await asyncio.wait_for(pending, timeout=1)

    @pytest.mark.asyncio
    async def test_pending_unload_skips_teardown_already_in_progress(self):
        """A direct unload that already started satisfies the pending marker."""
        pool = _make_pool(ceiling=0)
        entry = self._loaded_entry("model-a")
        entry.pending_unload_reason = "settings changed"
        pool._entries = {"model-a": entry}
        pool._unloading_models["model-a"] = MagicMock()
        pool._unload_engine = AsyncMock()

        async with pool._lock:
            assert await pool._unload_pending_if_idle_locked("model-a") is False

        pool._unload_engine.assert_not_awaited()
        assert entry.pending_unload_reason == "settings changed"

    @pytest.mark.asyncio
    async def test_acquire_leases_then_releases_on_success(self):
        """acquire() leases on enter and releases in finally on normal exit."""
        pool = _make_pool(ceiling=0)
        entry = self._loaded_entry("model-a")
        pool._entries = {"model-a": entry}

        async with pool.acquire("model-a") as engine:
            assert engine is entry.engine
            assert entry.in_use == 1  # leased while in use
        assert entry.in_use == 0  # released on exit

    @pytest.mark.asyncio
    async def test_acquire_releases_lease_on_exception(self):
        """acquire() releases the lease even if the body raises."""
        pool = _make_pool(ceiling=0)
        entry = self._loaded_entry("model-a")
        pool._entries = {"model-a": entry}

        with pytest.raises(RuntimeError, match="boom"):
            async with pool.acquire("model-a"):
                assert entry.in_use == 1
                raise RuntimeError("boom")
        assert entry.in_use == 0  # no leaked lease

    @pytest.mark.asyncio
    async def test_get_engine_rejects_loaded_llm_without_tokenizer(self):
        """A stale/half-loaded LLM engine must not reach chat tokenization."""
        from omlx.engine.batched import BatchedEngine

        pool = _make_pool(ceiling=0)
        engine = BatchedEngine.__new__(BatchedEngine)
        engine._tokenizer = None
        entry = self._loaded_entry("model-a")
        entry.engine = engine
        entry.model_type = "llm"
        entry.engine_type = "batched"
        pool._entries = {"model-a": entry}

        with pytest.raises(ModelLoadingError, match="usable tokenizer"):
            await pool.get_engine("model-a")


class TestResetActivityTracking:
    """Tests for BaseNonStreamingEngine._reset_activity_tracking (#1595)."""

    @staticmethod
    def _engine():
        from omlx.engine.base import BaseNonStreamingEngine

        class DummyEngine(BaseNonStreamingEngine):
            @property
            def model_name(self):
                return "dummy"

            async def start(self):
                pass

            async def stop(self):
                pass

            def get_stats(self):
                return {}

        return DummyEngine()

    def test_reset_clears_leaked_counter_and_activities(self):
        """Reset zeros a leaked _active_count and clears _activities.

        Mirrors the immediate-abort eviction case where stop() runs without
        the per-request completion callbacks, leaving a phantom busy count.
        """
        engine = self._engine()
        with engine._active_lock:
            engine._active_count = 2
            engine._activities = {"a": {}, "b": {}}
        assert engine.has_active_requests() is True  # phantom busy

        engine._reset_activity_tracking()

        assert engine._active_count == 0
        assert engine._activities == {}
        assert engine.has_active_requests() is False

    @pytest.mark.asyncio
    async def test_unload_engine_calls_reset_on_teardown(self):
        """EnginePool._unload_engine resets activity tracking after stop()."""
        pool = _make_pool(ceiling=0)
        engine = self._engine()
        with engine._active_lock:
            engine._active_count = 1  # leaked phantom busy
        entry = EngineEntry(
            model_id="model-a",
            model_path="/models/model-a",
            model_type="embedding",
            engine_type="embedding",
            estimated_size=1024,
            engine=engine,
            last_access=0.0,
        )
        pool._entries = {"model-a": entry}
        pool._current_model_memory = entry.estimated_size

        with (
            patch("omlx.engine_pool.mx") as mock_mx,
            patch("omlx.engine_pool.get_mlx_executor", return_value=None),
            patch("asyncio.sleep", new_callable=AsyncMock),
        ):
            mock_mx.get_active_memory = MagicMock(return_value=0)
            mock_mx.synchronize = MagicMock()
            mock_mx.clear_cache = MagicMock()

            await pool._unload_engine("model-a")

        # Teardown reset the leaked counter (getattr-guarded reset called).
        assert engine._active_count == 0
        assert engine.has_active_requests() is False


class TestFailedLoadReclaim:
    """Failed model loads schedule a deferred memory reclaim.

    Weights loaded before a load failure can remain reachable only through
    the propagating exception's traceback frames, so synchronous
    gc/clear_cache at raise time cannot free them. The pool schedules a
    background task (_schedule_failed_load_reclaim) that retries reclaim
    after the exception has been handled and dropped.
    """

    async def test_reclaim_settles_when_memory_returns(self):
        pool = _make_pool()
        gauge = {"active": 80 * 1024**3}

        def _fake_active():
            return gauge["active"]

        def _drop_on_clear():
            # Simulate the leaked buffers becoming collectable after the
            # first gc + clear_cache round.
            gauge["active"] = 1 * 1024**3

        import concurrent.futures

        executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        try:
            with (
                patch(
                    "omlx.engine_pool.mx.get_active_memory",
                    side_effect=_fake_active,
                ),
                patch("omlx.engine_pool.mx.synchronize"),
                patch(
                    "omlx.engine_pool.mx.clear_cache",
                    side_effect=_drop_on_clear,
                ),
                patch("omlx.engine_pool.get_phys_footprint", return_value=0),
                patch(
                    "omlx.engine_pool.get_mlx_executor", return_value=executor
                ),
                patch(
                    "omlx.engine_pool.asyncio.sleep",
                    new=AsyncMock(return_value=None),
                ),
            ):
                pool._schedule_failed_load_reclaim(
                    "model-x", pre_load_memory=1 * 1024**3
                )
                await asyncio.wait_for(
                    pool._failed_load_reclaim_task, timeout=10
                )
        finally:
            executor.shutdown(wait=False)

        assert gauge["active"] == 1 * 1024**3

    async def test_reclaim_gives_up_after_max_rounds(self):
        """A permanently-inflated gauge must not hang the reclaim task."""
        pool = _make_pool()

        import concurrent.futures

        executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        try:
            with (
                patch("omlx.engine_pool.gc"),
                patch(
                    "omlx.engine_pool.mx.get_active_memory",
                    return_value=80 * 1024**3,
                ),
                patch("omlx.engine_pool.mx.synchronize"),
                patch("omlx.engine_pool.mx.clear_cache"),
                patch("omlx.engine_pool.get_phys_footprint", return_value=0),
                patch(
                    "omlx.engine_pool.get_mlx_executor", return_value=executor
                ),
                patch(
                    "omlx.engine_pool.asyncio.sleep",
                    new=AsyncMock(return_value=None),
                ),
            ):
                pool._schedule_failed_load_reclaim(
                    "model-x", pre_load_memory=1 * 1024**3
                )
                await asyncio.wait_for(
                    pool._failed_load_reclaim_task, timeout=10
                )
        finally:
            executor.shutdown(wait=False)

    async def test_failed_load_schedules_reclaim(self, small_mock_model_dir):
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(small_mock_model_dir))

        failing_engine = MagicMock()
        failing_engine.start = AsyncMock(side_effect=RuntimeError("boom"))
        failing_engine.stop = AsyncMock()

        with (
            patch("omlx.engine_pool.BatchedEngine", return_value=failing_engine),
            patch.object(pool, "_schedule_failed_load_reclaim") as scheduled,
            pytest.raises(ModelUnavailableError),
        ):
            await pool._load_engine("model-a")

        scheduled.assert_called_once()
        args = scheduled.call_args[0]
        assert args[0] == "model-a"


class TestSchedulerConfigModelId:
    """engine_pool sets model_name=model_id and model_path=entry.model_path
    on the shared scheduler config so the scheduler uses the engine pool's
    canonical model_id (not a filesystem snapshot hash) for tracker lookups."""

    async def test_wires_model_name_and_model_path(self, small_mock_model_dir):
        """engine_pool sets model_name=model_id and model_path on the
        scheduler config when loading an engine."""
        pool = _make_pool(ceiling=10 * 1024**3)
        pool.discover_models(str(small_mock_model_dir))

        mock_engine = MagicMock()
        mock_engine.start = AsyncMock()

        with patch(
            "omlx.engine_pool.BatchedEngine",
            return_value=mock_engine,
        ):
            await pool.get_engine("model-a")

        assert pool._scheduler_config.model_name == "model-a"
        assert pool._scheduler_config.model_path == str(small_mock_model_dir / "model-a")


class _StubEnforcer:
    """Minimal stand-in for the ProcessMemoryEnforcer read surface the pool uses."""

    def __init__(self, *, static: int, dynamic: int, metal_cap: int, tier: str):
        self._breakdown = {
            "static": static,
            "dynamic": dynamic,
            "metal_cap": metal_cap,
            "hard_limit": min(v for v in (static, dynamic, metal_cap) if v > 0),
        }
        self.memory_guard_tier = tier

    def get_ceiling_breakdown(self) -> dict[str, int]:
        return dict(self._breakdown)

    def wake(self, *, active: bool = False) -> None:
        return None


class TestLoadRefusalNamesBindingCeiling:
    """A refused load must name the ceiling that refused it.

    Field report: a 16 GB Mac refused an 8.3 GB model at a 6.96 GB ceiling
    while static and metal_cap both had 12 GB of room. The message said
    "free system memory or lower memory_guard_tier", the admin banner said
    to raise `iogpu.wired_limit_mb`, and neither touches the dynamic
    ceiling that was actually binding. The user lowered the tier (which
    shrinks the ceiling further), raised the sysctl, and eventually
    deleted `~/.omlx`.
    """

    def _pool_with_enforcer(
        self, model_dir, *, static: int, dynamic: int, metal_cap: int, tier: str
    ) -> EnginePool:
        ceiling = min(v for v in (static, dynamic, metal_cap) if v > 0)
        pool = _make_pool(ceiling=ceiling)
        pool._process_memory_enforcer = _StubEnforcer(
            static=static, dynamic=dynamic, metal_cap=metal_cap, tier=tier
        )
        pool.discover_models(str(model_dir))
        return pool

    def test_dynamic_bound_refusal_points_at_apps_and_tier(self, small_mock_model_dir):
        pool = self._pool_with_enforcer(
            small_mock_model_dir,
            static=12_000,
            dynamic=700,
            metal_cap=12_000,
            tier="safe",
        )

        with (
            patch("omlx.engine_pool._ADMISSION_CEILING_RECHECK_S", 0),
            pytest.raises(ModelTooLargeError) as exc_info,
        ):
            asyncio.run(pool.get_engine("model-a"))

        message = str(exc_info.value)
        assert exc_info.value.binding == "dynamic"
        assert "dynamic memory ceiling" in message
        assert "close other apps" in message.lower()
        assert "raise memory_guard_tier (safe → balanced → aggressive)" in message
        assert "lower memory_guard_tier" not in message
        # The sysctl knob cannot move a dynamic-bound ceiling; suggesting it
        # here is what sent the reporter into a multi-hour loop.
        assert "iogpu.wired_limit_mb" not in message

    def test_metal_cap_bound_refusal_points_at_sysctl(self, small_mock_model_dir):
        pool = self._pool_with_enforcer(
            small_mock_model_dir,
            static=12_000,
            dynamic=12_000,
            metal_cap=700,
            tier="balanced",
        )

        with pytest.raises(ModelTooLargeError) as exc_info:
            asyncio.run(pool.get_engine("model-a"))

        message = str(exc_info.value)
        assert exc_info.value.binding == "metal_cap"
        assert "iogpu.wired_limit_mb" in message
        assert "close other apps" not in message.lower()

    def test_refusal_without_enforcer_still_points_up_the_ladder(
        self, small_mock_model_dir
    ):
        """Standalone pools have no enforcer; the generic advice must still
        send the user up the tier ladder, not down it."""
        pool = _make_pool(ceiling=700)
        pool.discover_models(str(small_mock_model_dir))

        with pytest.raises(ModelTooLargeError) as exc_info:
            asyncio.run(pool.get_engine("model-a"))

        message = str(exc_info.value)
        assert exc_info.value.binding is None
        assert "raise memory_guard_tier (safe → balanced → aggressive)" in message
        assert "lower memory_guard_tier" not in message

    @pytest.mark.asyncio
    async def test_insufficient_memory_refusal_names_binding_ceiling(
        self, small_mock_model_dir
    ):
        """The model fits alone but current usage leaves no room: same
        breakdown, different exception."""
        pool = self._pool_with_enforcer(
            small_mock_model_dir,
            static=12_000,
            dynamic=2_500,
            metal_cap=12_000,
            tier="safe",
        )

        mock_engine = MagicMock()
        mock_engine.start = AsyncMock()

        with (
            patch("omlx.engine_pool._ADMISSION_CEILING_RECHECK_S", 0),
            patch("omlx.engine_pool.BatchedEngine", return_value=mock_engine),
            patch("omlx.engine_pool.get_phys_footprint", return_value=2000),
            patch("omlx.engine_pool.mx.get_active_memory", return_value=0),
            pytest.raises(InsufficientMemoryError) as exc_info,
        ):
            await pool.get_engine("model-a")

        message = str(exc_info.value)
        assert "dynamic memory ceiling" in message
        assert "close other apps" in message.lower()
        assert "lower memory_guard_tier" not in message

    @pytest.mark.asyncio
    async def test_dynamic_ceiling_is_reread_before_refusing(
        self, small_mock_model_dir
    ):
        """Right after an unload the freed pages are not yet on the free
        list, so the first dynamic read is low; the load must not fail."""
        pool = self._pool_with_enforcer(
            small_mock_model_dir,
            static=12_000,
            dynamic=700,
            metal_cap=12_000,
            tier="aggressive",
        )
        reads = iter([700, 700])
        pool._get_final_ceiling = lambda: next(reads, 12_000)

        class _Admitted(Exception):
            pass

        with (
            patch("omlx.engine_pool._ADMISSION_CEILING_RECHECK_S", 0),
            patch("omlx.engine_pool.get_phys_footprint", return_value=0),
            patch("omlx.engine_pool.mx.get_active_memory", return_value=0),
            patch.object(pool, "_load_engine", AsyncMock(side_effect=_Admitted)),
            pytest.raises(_Admitted),
        ):
            await pool.get_engine("model-a")


@pytest.mark.parametrize(
    "ple_enabled,ceiling,expected,forced",
    [
        (False, 700, 580, False),
        (True, 700, 180, False),
        (False, 300, 180, True),
    ],
)
def test_qwen4_moe_savings_precede_ple_force_decision(
    tmp_path, ple_enabled, ceiling, expected, forced
):
    from omlx.model_settings import ModelSettings
    from omlx.patches.mlx_vlm_qwen4_exp_compat.residency import (
        Qwen4ExpResidencyEstimate,
    )

    settings = ModelSettings(
        moe_expert_offload_enabled=True,
        moe_expert_offload_resident_fraction=0.125,
        qwen4_ple_ssd_offload=ple_enabled,
    )
    entry = EngineEntry(
        model_id="qwen4",
        model_path=str(tmp_path),
        model_type="vlm",
        engine_type="vlm",
        config_model_type="qwen4_exp",
        estimated_size=1000,
    )
    estimate = Qwen4ExpResidencyEstimate(
        supported=True,
        checkpoint_bytes=950,
        ple_bytes=400,
        resident_bytes=1000,
        mmap_bytes=600,
    )
    pool = _make_pool(ceiling=ceiling)
    with (
        patch(
            "omlx.patches.mlx_vlm_qwen4_exp_compat.residency."
            "qwen4_exp_residency_estimate",
            return_value=estimate,
        ),
        patch(
            "omlx.patches.moe_expert_offload.estimate_offload_admission_bytes",
            side_effect=lambda path, size, fraction, **kw: size - 400,
        ),
    ):
        _, is_forced, _ = pool._qwen4_ple_offload_status(entry, settings)
        assert is_forced is forced
        assert pool._entry_runtime_resident_size(entry, settings) == expected


@pytest.mark.parametrize(
    ("headroom", "forced"), [(0.9, True), (0.95, False), (None, False)]
)
def test_qwen4_ple_resident_load_must_leave_room_to_serve(tmp_path, headroom, forced):
    """A resident load above ceiling * tier headroom admits no prompt, so
    mmap wins when it fits that line; the checkpoint is the footprint."""
    from types import SimpleNamespace

    from omlx.model_settings import ModelSettings
    from omlx.patches.mlx_vlm_qwen4_exp_compat.residency import (
        Qwen4ExpResidencyEstimate,
    )

    entry = EngineEntry(
        model_id="qwen4",
        model_path=str(tmp_path),
        model_type="vlm",
        engine_type="vlm",
        config_model_type="qwen4_exp",
        estimated_size=1050,
    )
    # Checkpoint 1000 fits the 1060 ceiling (resident estimate 1050).
    estimate = Qwen4ExpResidencyEstimate(
        supported=True,
        checkpoint_bytes=1000,
        ple_bytes=400,
        resident_bytes=1050,
        mmap_bytes=630,
    )
    pool = _make_pool(ceiling=1060)
    if headroom is not None:
        pool._process_memory_enforcer = SimpleNamespace(
            _prefill_headroom_safety=headroom
        )
    with patch(
        "omlx.patches.mlx_vlm_qwen4_exp_compat.residency."
        "qwen4_exp_residency_estimate",
        return_value=estimate,
    ):
        _, is_forced, _ = pool._qwen4_ple_offload_status(
            entry, ModelSettings(), ceiling=1060
        )
    # 0.9 -> line 954 < 1000; 0.95 -> line 1007 >= 1000.
    assert is_forced is forced


@pytest.mark.parametrize("mtp_enabled", [False, True])
def test_qwen4_ple_admission_keeps_native_mtp_head_resident(tmp_path, mtp_enabled):
    """Lightning MTP + expert offload: the head is priced as resident."""
    from omlx.model_settings import ModelSettings
    from omlx.patches.mlx_vlm_qwen4_exp_compat.residency import (
        Qwen4ExpResidencyEstimate,
    )

    settings = ModelSettings(
        moe_expert_offload_enabled=True,
        moe_expert_offload_resident_fraction=0.5,
        qwen4_ple_ssd_offload=True,
        mtp_enabled=mtp_enabled,
    )
    entry = EngineEntry(
        model_id="qwen4",
        model_path=str(tmp_path),
        model_type="vlm",
        engine_type="vlm",
        config_model_type="qwen4_exp",
        estimated_size=1000,
    )
    estimate = Qwen4ExpResidencyEstimate(
        supported=True,
        checkpoint_bytes=950,
        ple_bytes=400,
        resident_bytes=1000,
        mmap_bytes=600,
    )
    seen = []

    def fake_estimate(path, size, fraction, mtp_resident=False):
        seen.append(mtp_resident)
        return size - (100 if mtp_resident else 400)

    pool = _make_pool(ceiling=10_000)
    with (
        patch(
            "omlx.patches.mlx_vlm_qwen4_exp_compat.residency."
            "qwen4_exp_residency_estimate",
            return_value=estimate,
        ),
        patch(
            "omlx.patches.moe_expert_offload.estimate_offload_admission_bytes",
            side_effect=fake_estimate,
        ),
    ):
        pool._qwen4_ple_offload_status(entry, settings)
    assert seen and all(flag is mtp_enabled for flag in seen)


@pytest.mark.asyncio
async def test_prepare_cluster_reload_unloads_failed_engine_without_busy_error():
    """A failed distributed engine must reload cleanly even if busy check would otherwise trigger."""
    pool = _make_pool()
    engine = MagicMock()
    engine.runtime_failed_reason = "rank 1 process died unexpectedly"
    engine.has_active_requests.return_value = True

    entry = EngineEntry(
        model_id="test-model",
        model_path="/fake/path",
        model_type="llm",
        engine_type="distributed_batched",
        estimated_size=1000,
        engine=engine,
        in_use=1,
    )
    pool._entries["test-model"] = entry

    # Because engine has runtime_failed_reason, prepare_cluster_reload must not raise ModelBusyError
    unloaded = []
    pool._unload_engine = AsyncMock(side_effect=lambda mid: unloaded.append(mid))

    await pool.prepare_cluster_reload("test-model")
    assert unloaded == ["test-model"]


@pytest.mark.asyncio
async def test_rejected_cluster_reload_preserves_pending_unload():
    pool = _make_pool()
    entry = TestEnginePoolInUseLease._loaded_entry("leased")
    entry.engine.runtime_failed_reason = None
    entry.engine.abort_all_requests = AsyncMock(return_value=1)
    entry.in_use = 1
    entry.is_pinned = True
    pool._entries = {"leased": entry}
    pool._unload_engine = AsyncMock()

    assert await pool.request_unload("leased") is False
    task = pool._pending_unload_tasks["leased"]
    try:
        with pytest.raises(ModelBusyError):
            await pool.prepare_cluster_reload("leased")

        assert entry.pending_unload_reason == "manual unload"
        assert entry.pending_unload_allow_pinned is True
        assert entry.abort_requested is True
        assert pool._pending_unload_tasks["leased"] is task
        assert not task.cancelling()
        with pytest.raises(ModelBusyError, match="unload is pending"):
            await pool.get_engine("leased")

        await pool.release_engine("leased")
        pool._unload_engine.assert_awaited_once_with("leased")
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_prepare_cluster_reload_clears_pending_unload_task_and_reason():
    """prepare_cluster_reload must cancel pending unload background task and reset pending_unload_reason."""
    pool = _make_pool()
    engine = MagicMock()
    engine.runtime_failed_reason = "rank 0 connection closed"

    entry = EngineEntry(
        model_id="test-model",
        model_path="/fake/path",
        model_type="llm",
        engine_type="distributed_batched",
        estimated_size=1000,
        engine=engine,
        pending_unload_reason="drain timeout",
        abort_requested=True,
    )
    pool._entries["test-model"] = entry

    dummy_task = asyncio.create_task(asyncio.sleep(10))
    pool._pending_unload_tasks["test-model"] = dummy_task

    unloaded = []
    pool._unload_engine = AsyncMock(side_effect=lambda mid: unloaded.append(mid))

    await pool.prepare_cluster_reload("test-model")

    assert unloaded == ["test-model"]
    assert dummy_task.cancelling() > 0 or dummy_task.cancelled()
    assert "test-model" not in pool._pending_unload_tasks
    assert entry.pending_unload_reason is None
    assert entry.abort_requested is False


@pytest.mark.asyncio
async def test_entry_has_active_requests_and_quiescence_on_failed_engine():
    """A failed engine must report 0 active requests and be immediately quiescent."""
    pool = _make_pool()
    engine = MagicMock()
    engine.runtime_failed_reason = "distributed worker crash"
    engine.has_active_requests.return_value = True
    type(engine).rank_side_active_requests = MagicMock(return_value=5)

    entry = EngineEntry(
        model_id="test-model",
        model_path="/fake/path",
        model_type="llm",
        engine_type="distributed_batched",
        estimated_size=1000,
        engine=engine,
        in_use=2,
    )

    assert pool._entry_has_active_requests(entry) is False
    assert pool._entry_is_quiescent(entry) is True


async def test_loaded_model_acquire_and_release_bypass_unrelated_unload_lock():
    pool = _make_pool(ceiling=0)
    entry = TestEnginePoolInUseLease._loaded_entry("ready")
    pool._entries = {"ready": entry}
    pool._unloading_models["other"] = MagicMock()
    async with pool._lock:
        engine = await asyncio.wait_for(pool.get_engine("ready", _lease=True), 0.2)
        assert engine is entry.engine
        assert entry.in_use == 1
        await asyncio.wait_for(pool.release_engine("ready"), 0.2)
        assert entry.in_use == 0


@pytest.mark.asyncio
async def test_unloading_model_cannot_use_loaded_fast_path():
    pool = _make_pool(ceiling=0)
    entry = TestEnginePoolInUseLease._loaded_entry("closing")
    pool._entries = {"closing": entry}
    pool._unloading_models["closing"] = MagicMock()
    assert pool._acquire_loaded_engine("closing", False, True, None) is None
    assert entry.in_use == 0


@pytest.mark.asyncio
async def test_unload_marker_exists_before_stop_yields_and_clears_on_error():
    pool = _make_pool(ceiling=0)
    entered, release = asyncio.Event(), asyncio.Event()
    stop_calls = []

    async def stop(model_id):
        assert model_id in pool._unloading_models
        stop_calls.append(model_id)
        entered.set()
        await release.wait()
        raise RuntimeError("stop failed")

    pool._stop_and_unload_engine = stop
    task = asyncio.create_task(pool._unload_engine("closing"))
    await entered.wait()
    joiner = asyncio.create_task(pool._unload_engine("closing"))
    release.set()
    for unload in (task, joiner):
        with pytest.raises(RuntimeError, match="stop failed"):
            await unload
    assert stop_calls == ["closing"]
    assert not pool._unloading_models


@pytest.mark.asyncio
async def test_get_engine_waits_for_teardown_in_progress(small_mock_model_dir):
    pool = _make_pool(ceiling=10 * 1024**3)
    pool.discover_models(str(small_mock_model_dir))
    entry = pool._entries["model-a"]
    entry.engine = MagicMock()
    release = asyncio.Event()

    async def stop(model_id):
        await release.wait()
        entry.engine = None

    pool._stop_and_unload_engine = stop
    engine = MagicMock()
    engine.start = AsyncMock()
    with (
        patch("omlx.engine_pool.mx") as mock_mx,
        patch("omlx.engine_pool.get_phys_footprint", return_value=0),
        patch("omlx.engine_pool.BatchedEngine", return_value=engine),
    ):
        mock_mx.get_active_memory.return_value = 0
        unload = asyncio.create_task(pool._unload_engine("model-a"))
        load = asyncio.create_task(pool.get_engine("model-a"))
        release.set()
        assert await load is engine
        await unload


@pytest.mark.asyncio
async def test_cancelled_unload_retains_marker_until_stop_finishes():
    pool = _make_pool(ceiling=0)
    entered, release = asyncio.Event(), asyncio.Event()

    async def stop(model_id):
        entered.set()
        await release.wait()

    pool._stop_and_unload_engine = stop
    task = asyncio.create_task(pool._unload_engine("closing"))
    await entered.wait()
    task.cancel()
    await asyncio.sleep(0)
    assert "closing" in pool._unloading_models
    assert not task.done()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not pool._unloading_models


@pytest.mark.asyncio
@pytest.mark.parametrize("busy", [False, True])
async def test_local_cluster_removal_preserves_busy_guard_and_scope(busy):
    pool = _make_pool()
    engine = MagicMock()
    engine.runtime_failed_reason = "peer lost"
    engine.has_active_requests.return_value = busy
    pool._entries["test-model"] = EngineEntry(
        model_id="test-model",
        model_path="/fake/path",
        model_type="llm",
        engine_type="distributed_batched",
        estimated_size=1000,
        engine=engine,
        in_use=int(busy),
    )
    pool._unload_engine = AsyncMock()
    if busy:
        with pytest.raises(ModelBusyError):
            await pool.prepare_cluster_reload("test-model", local_only=True)
        pool._unload_engine.assert_not_awaited()
    else:
        await pool.prepare_cluster_reload("test-model", local_only=True)
        pool._unload_engine.assert_awaited_once_with("test-model", local_only=True)


class TestIsMetalOutOfMemory:
    """``is_metal_out_of_memory`` walks the cause chain of a failed load."""

    def test_cause_cycles_terminate(self):
        exc = ImportError("VoxtralProcessor requires the PyTorch library")
        exc.__cause__ = exc
        a, b = RuntimeError("a"), RuntimeError("b")
        a.__cause__, b.__cause__ = b, a

        assert is_metal_out_of_memory(exc) is False
        assert is_metal_out_of_memory(a) is False

    def test_out_of_memory_found_down_the_chain(self):
        oom = RuntimeError("[METAL] Command buffer execution failed: Insufficient Memory")
        outer = RuntimeError("load failed")
        outer.__cause__ = oom

        assert is_metal_out_of_memory(outer) is True

    def test_splash_memory_refusal(self):
        exc = RuntimeError("Splash exited with code 1: not enough free memory to start")

        assert is_metal_out_of_memory(exc) is True


def _profile_pool(models, tmp_path, base, **profiles):
    pool = _make_pool(ceiling=10 * 1024**3)
    pool.discover_models(str(models))
    manager = ModelSettingsManager(tmp_path / "settings")
    manager.set_settings("model-a", ModelSettings(**base))
    for name, settings in profiles.items():
        manager.save_profile(
            "model-a", name, name, None, settings, expose_as_model=True
        )
    pool._settings_manager = manager
    return pool, manager


def _fake_engines(lora_errors):
    created = []

    def make(*args, lora_adapters=None, **kwargs):
        engine = MagicMock(start=AsyncMock(), stop=AsyncMock())
        engine.lora_adapters, engine.lora_errors = lora_adapters, lora_errors
        engine.has_active_requests.return_value = False
        created.append(engine)
        return engine

    return created, make


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("base", "profile", "fields"),
    [
        ({}, {"temperature": 0.2}, ["None", "None"]),
        ({"lora_adapter": "x"}, {"temperature": 0.2}, ["'x'", "'x'"]),
        ({"lora_adapter": "x"}, {"mtp_enabled": True}, ["'x'", "'x'"]),
        ({"prefill_helper_node_id": "node-1"}, {"lora_adapter": "y"}, ["None", "'y'"]),
        ({}, {"lora_adapter": "y"}, ['[null,"y"]'] * 2),
    ],
    ids=["no-adapter", "static", "static-mtp", "helper", "shared"],
)
async def test_profiles_share_an_engine_that_differs_only_by_adapter(
    small_mock_model_dir, tmp_path, base, profile, fields
):
    pool, manager = _profile_pool(small_mock_model_dir, tmp_path, base, p=profile)
    _, settings = manager.get_exposed_profile_runtime_settings_for_request("model-a:p")
    created, make = _fake_engines({})
    seen = []
    with patch("omlx.engine_pool.BatchedEngine", side_effect=make):
        for runtime in (None, settings):
            await pool.get_engine("model-a", runtime_settings=runtime)
            seen.append(dict(pool.get_entry("model-a").runtime_settings_signature))
    assert [signature["lora_adapter"] for signature in seen] == fields
    shared = fields[0].startswith("[")
    expected = [[None, "y"]] if shared else [None] * (1 + (seen[0] != seen[1]))
    assert [engine.lora_adapters for engine in created] == expected


@pytest.mark.asyncio
async def test_broken_profile_adapter_fails_only_its_own_requests(
    small_mock_model_dir, tmp_path
):
    profiles = {name: {"lora_adapter": name} for name in ("y", "z")}
    pool, manager = _profile_pool(small_mock_model_dir, tmp_path, {}, **profiles)
    y, z = (
        manager.get_exposed_profile_runtime_settings_for_request(f"model-a:{name}")[1]
        for name in profiles
    )
    created, make = _fake_engines({"y": "missing"})
    with patch("omlx.engine_pool.BatchedEngine", side_effect=make):
        for _ in range(2):
            with pytest.raises(ModelUnavailableError, match="y could not be loaded"):
                await pool.get_engine("model-a", runtime_settings=y)
        base = await pool.get_engine("model-a")
        assert await pool.get_engine("model-a", runtime_settings=z) is base
    assert created == [base]
    assert base.lora_adapters == [None, "y", "z"]


@pytest.mark.asyncio
@pytest.mark.parametrize("base_broken", [False, True])
async def test_failed_profile_load_does_not_block_base(
    small_mock_model_dir, base_broken
):
    pool = _make_pool(ceiling=10 * 1024**3)
    pool.discover_models(str(small_mock_model_dir))
    pool._settings_manager = MagicMock()
    pool._settings_manager.get_settings.return_value = ModelSettings()
    profile = ModelSettings(mtp_enabled=True)
    starts = []

    def make(*args, model_settings=None, **kwargs):
        broken = model_settings.mtp_enabled or base_broken
        engine = MagicMock(stop=AsyncMock())
        engine.start = AsyncMock(side_effect=RuntimeError("bad") if broken else None)
        starts.append(engine)
        return engine

    with patch("omlx.engine_pool.BatchedEngine", side_effect=make):
        for _ in range(3):
            with pytest.raises(ModelUnavailableError):
                await pool.get_engine("model-a", runtime_settings=profile)
            if base_broken:
                with pytest.raises(ModelUnavailableError):
                    await pool.get_engine("model-a")
            else:
                assert await pool.get_engine("model-a") is starts[-1]
        assert len(starts) == 2
        pool.discover_models(str(small_mock_model_dir))
        with pytest.raises(ModelUnavailableError):
            await pool.get_engine("model-a", runtime_settings=profile)
    assert len(starts) == 3


@pytest.mark.asyncio
async def test_loading_a_variant_clears_its_profile_failure(small_mock_model_dir):
    pool = _make_pool(ceiling=10 * 1024**3)
    pool.discover_models(str(small_mock_model_dir))
    pool._settings_manager = MagicMock()
    pool._settings_manager.get_settings.return_value = ModelSettings()
    profile = ModelSettings(temperature=0.2)
    errors = [RuntimeError("transient"), None, None]
    engines = []

    def make(*args, **kwargs):
        engine = MagicMock(stop=AsyncMock())
        engine.start = AsyncMock(side_effect=errors[len(engines)])
        engines.append(engine)
        return engine

    with patch("omlx.engine_pool.BatchedEngine", side_effect=make):
        with pytest.raises(ModelUnavailableError):
            await pool.get_engine("model-a", runtime_settings=profile)
        await pool.get_engine("model-a")
        await pool._unload_engine("model-a")
        assert await pool.get_engine("model-a", runtime_settings=profile) is engines[2]
