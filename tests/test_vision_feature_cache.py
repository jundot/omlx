# SPDX-License-Identifier: Apache-2.0
"""Tests for VisionFeatureSSDCache (memory LRU + SSD persistence)."""

import errno
import logging
import os
import shutil
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import mlx.core as mx
import pytest

import omlx.cache.vision_feature_cache as vfc_mod
from omlx.cache.vision_feature_cache import (
    VisionFeatureSSDCache,
    _composite_hash,
    _composite_key,
    configure_vision_ssd_directory,
)


@pytest.fixture
def tmp_cache_dir(tmp_path):
    """Provide a temporary directory for SSD cache tests."""
    return tmp_path / "vision_cache"


@pytest.fixture
def memory_only_cache():
    """Create a memory-only cache (no SSD)."""
    cache = VisionFeatureSSDCache(cache_dir=None, max_memory_entries=3)
    yield cache
    cache.close()


@pytest.fixture
def ssd_cache(tmp_cache_dir):
    """Create a cache with SSD persistence."""
    cache = VisionFeatureSSDCache(
        cache_dir=tmp_cache_dir,
        max_size_bytes=10 * 1024 * 1024,  # 10MB for testing
        max_memory_entries=3,
    )
    yield cache
    cache.close()


def _wait_until(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.01)
    return True


def _write_finished(cache, image_hash, model_name):
    key = _composite_key(model_name, image_hash)
    with cache._ssd.lock:
        return key not in cache._ssd.pending


class TestCompositeKey:
    def test_composite_key_format(self):
        key = _composite_key("model-a", "hash123")
        assert key == "model-a:hash123"

    def test_composite_hash_deterministic(self):
        h1 = _composite_hash("model", "abc")
        h2 = _composite_hash("model", "abc")
        assert h1 == h2

    def test_composite_hash_differs_for_different_models(self):
        h1 = _composite_hash("model-a", "same_hash")
        h2 = _composite_hash("model-b", "same_hash")
        assert h1 != h2


class TestMemoryCache:
    def test_put_get(self, memory_only_cache):
        features = mx.ones((4, 8))
        memory_only_cache.put("img_hash", "model_a", features)
        result = memory_only_cache.get("img_hash", "model_a")
        assert result is not None
        assert mx.array_equal(result, features)

    def test_miss_returns_none(self, memory_only_cache):
        result = memory_only_cache.get("nonexistent", "model")
        assert result is None

    def test_lru_eviction(self, memory_only_cache):
        # max_memory_entries=3, insert 4 → first should be evicted
        for i in range(4):
            memory_only_cache.put(f"img_{i}", "model", mx.ones((2, 2)) * i)

        # img_0 should be evicted
        assert memory_only_cache.get("img_0", "model") is None
        # img_1, img_2, img_3 should remain
        assert memory_only_cache.get("img_1", "model") is not None
        assert memory_only_cache.get("img_2", "model") is not None
        assert memory_only_cache.get("img_3", "model") is not None

    def test_lru_access_refreshes(self, memory_only_cache):
        # Insert 3 items
        for i in range(3):
            memory_only_cache.put(f"img_{i}", "model", mx.ones((2, 2)) * i)

        # Access img_0 to refresh it
        memory_only_cache.get("img_0", "model")

        # Insert 1 more → img_1 should be evicted (oldest non-accessed)
        memory_only_cache.put("img_3", "model", mx.ones((2, 2)) * 3)

        assert memory_only_cache.get("img_0", "model") is not None  # refreshed
        assert memory_only_cache.get("img_1", "model") is None  # evicted
        assert memory_only_cache.get("img_2", "model") is not None
        assert memory_only_cache.get("img_3", "model") is not None

    def test_composite_key_isolation(self, memory_only_cache):
        features_a = mx.ones((2, 2)) * 1
        features_b = mx.ones((2, 2)) * 2
        memory_only_cache.put("same_hash", "model_a", features_a)
        memory_only_cache.put("same_hash", "model_b", features_b)

        result_a = memory_only_cache.get("same_hash", "model_a")
        result_b = memory_only_cache.get("same_hash", "model_b")
        assert mx.array_equal(result_a, features_a)
        assert mx.array_equal(result_b, features_b)

    def test_overwrite_same_key(self, memory_only_cache):
        memory_only_cache.put("img", "model", mx.ones((2, 2)))
        memory_only_cache.put("img", "model", mx.zeros((2, 2)))
        result = memory_only_cache.get("img", "model")
        assert mx.array_equal(result, mx.zeros((2, 2)))

    def test_stats_tracking(self, memory_only_cache):
        memory_only_cache.put("img", "model", mx.ones((2, 2)))
        memory_only_cache.get("img", "model")  # hit
        memory_only_cache.get("missing", "model")  # miss

        stats = memory_only_cache.stats
        assert stats["saves"] == 1
        assert stats["hits"] == 1
        assert stats["misses"] == 1

    def test_close_clears_memory_lru(self):
        cache = VisionFeatureSSDCache(cache_dir=None, max_memory_entries=3)
        cache.put("img", "model", mx.ones((2, 2)))

        with cache._memory_lock:
            assert cache._memory_cache

        cache.close()

        with cache._memory_lock:
            assert cache._memory_cache == {}


class TestSSDCache:
    def test_ssd_write_and_load(self, ssd_cache):
        features = mx.random.normal((10, 16))
        mx.eval(features)
        ssd_cache.put("img_hash", "model_a", features)

        assert _wait_until(lambda: _write_finished(ssd_cache, "img_hash", "model_a"))

        # Clear memory cache to force SSD read
        with ssd_cache._memory_lock:
            ssd_cache._memory_cache.clear()

        result = ssd_cache.get("img_hash", "model_a")
        assert result is not None
        assert mx.allclose(result, features, atol=1e-5)

    def test_ssd_file_exists(self, ssd_cache, tmp_cache_dir):
        features = mx.ones((4, 8))
        mx.eval(features)
        ssd_cache.put("img_hash", "model_a", features)

        file_path = ssd_cache._file_path_for_key(_composite_key("model_a", "img_hash"))
        assert _wait_until(file_path.exists)

        # Check safetensors file exists
        safetensors_files = list(tmp_cache_dir.rglob("*.safetensors"))
        assert len(safetensors_files) == 1

    def test_ssd_write_fsyncs_parent_dir_after_rename(self, ssd_cache, tmp_cache_dir):
        """The background writer must fsync the containing directory after
        renaming the temp file into place, same as the paged SSD cache
        writers. Data fsync already happens inside _write_safetensors_no_mx."""
        calls = []
        real = vfc_mod._fsync_parent_dir

        def spy(path):
            calls.append(str(path))
            return real(path)

        with patch.object(vfc_mod, "_fsync_parent_dir", spy):
            features = mx.ones((4, 8))
            mx.eval(features)
            ssd_cache.put("img_hash", "model_a", features)
            file_path = ssd_cache._file_path_for_key(
                _composite_key("model_a", "img_hash")
            )
            assert _wait_until(file_path.exists)

        safetensors_files = list(tmp_cache_dir.rglob("*.safetensors"))
        assert len(safetensors_files) == 1
        assert calls == [str(safetensors_files[0])]

    def test_ssd_startup_scan(self, tmp_cache_dir):
        # Phase 1: create cache and store features
        cache1 = VisionFeatureSSDCache(cache_dir=tmp_cache_dir, max_memory_entries=3)
        features = mx.ones((4, 8))
        mx.eval(features)
        cache1.put("img_hash", "model_a", features)
        file_path = cache1._file_path_for_key(_composite_key("model_a", "img_hash"))
        assert _wait_until(file_path.exists)
        cache1.close()

        # Phase 2: create new cache instance — should scan existing files
        cache2 = VisionFeatureSSDCache(cache_dir=tmp_cache_dir, max_memory_entries=3)

        # Memory cache is empty, but SSD index should have the entry
        result = cache2.get("img_hash", "model_a")
        assert result is not None
        assert mx.allclose(result, features, atol=1e-5)
        cache2.close()

    def test_numerics_revision_isolates_ssd_features(self, tmp_cache_dir):
        features = mx.ones((4, 8))
        mx.eval(features)

        def store(numerics):
            cache = VisionFeatureSSDCache(
                cache_dir=tmp_cache_dir, max_memory_entries=3, numerics=numerics
            )
            cache.put("img_hash", "model_a", features)
            assert _wait_until(lambda: not cache._ssd.pending)
            cache.close()

        def lookup(numerics):
            cache = VisionFeatureSSDCache(
                cache_dir=tmp_cache_dir, max_memory_entries=3, numerics=numerics
            )
            result = cache.get("img_hash", "model_a")
            cache.close()
            return result

        store(None)
        # Features from before a vision-tower change are not reused...
        assert lookup("rev-1") is None
        store("rev-1")
        # ...and the new revision survives a restart scan.
        assert lookup("rev-1") is not None
        assert lookup(None) is not None

    def test_ssd_eviction(self, tmp_cache_dir):
        # Very small max_size to trigger eviction
        cache = VisionFeatureSSDCache(
            cache_dir=tmp_cache_dir,
            max_size_bytes=100,  # 100 bytes — any real tensor will exceed this
            max_memory_entries=10,
        )

        # Store multiple features that exceed max_size
        for i in range(3):
            f = mx.ones((4, 8)) * i
            mx.eval(f)
            cache.put(f"img_{i}", "model", f)

        assert _wait_until(
            lambda: all(_write_finished(cache, f"img_{i}", "model") for i in range(3))
        )

        assert not list(tmp_cache_dir.rglob("*.safetensors"))
        cache.close()

    def test_zero_ssd_budget_clears_disk_without_resetting_ram(self, tmp_cache_dir):
        cache = VisionFeatureSSDCache(cache_dir=tmp_cache_dir)
        features = mx.ones((4, 8))
        try:
            cache.put("image", "model", features)
            assert _wait_until(lambda: _write_finished(cache, "image", "model"))
            assert len(list(tmp_cache_dir.rglob("*.safetensors"))) == 1

            configure_vision_ssd_directory(tmp_cache_dir, 0, 0)
            assert mx.array_equal(cache.get("image", "model"), features)
            cache.put("second", "model", features)
            assert _write_finished(cache, "second", "model")
            assert not list(tmp_cache_dir.rglob("*.safetensors"))

            configure_vision_ssd_directory(tmp_cache_dir, 10 * 1024**3, 0)
            cache.put("third", "model", features)
            assert _wait_until(lambda: _write_finished(cache, "third", "model"))
            assert len(list(tmp_cache_dir.rglob("*.safetensors"))) == 1
        finally:
            cache.close()

    def test_symlinked_vision_root_preserves_paged_ssd_cache(self, tmp_path):
        kv_root = tmp_path / "cache"
        kv_file = kv_root / "a" / ("a" * 64 + ".safetensors")
        kv_file.parent.mkdir(parents=True)
        mx.save_safetensors(
            str(kv_file), {"keys": mx.ones((4,))}, {"block_hash": "a" * 64}
        )
        data = kv_file.read_bytes()
        vision = kv_root / "vision_features"
        vision.symlink_to(kv_root, target_is_directory=True)

        cache = VisionFeatureSSDCache(cache_dir=vision)
        try:
            features = mx.ones((4, 8))
            cache.put("image", "model", features)
            assert mx.array_equal(cache.get("image", "model"), features)
            assert not cache.ssd_enabled
        finally:
            cache.close()

        with pytest.raises(OSError, match="cache directory is a symlink"):
            configure_vision_ssd_directory(vision, 0, 0)
        assert list(kv_root.glob("?/*.safetensors")) == [kv_file]
        assert kv_file.read_bytes() == data

    def test_symlinked_shard_is_not_written_and_zero_keeps_ram(self, tmp_path):
        root = tmp_path / "vision_features"
        root.mkdir()
        outside = tmp_path / "elsewhere"
        outside.mkdir()
        cache = VisionFeatureSSDCache(cache_dir=root)
        file_path = cache._file_path_for_key(_composite_key("model", "image"))
        file_path.parent.symlink_to(outside, target_is_directory=True)
        features = mx.ones((4, 8))
        try:
            cache.put("image", "model", features)
            assert _wait_until(lambda: _write_finished(cache, "image", "model"))
            assert not list(outside.iterdir())
        finally:
            cache.close()

        cache = VisionFeatureSSDCache(cache_dir=root, max_size_bytes=0)
        try:
            cache.put("image", "model", features)
            assert mx.array_equal(cache.get("image", "model"), features)
            with pytest.raises(OSError, match="cache shard is a symlink"):
                configure_vision_ssd_directory(root, 10 * 1024**3, 0)
            file_path.parent.unlink()
            configure_vision_ssd_directory(root, 10 * 1024**3, 0)
            cache.put("image", "model", features)
            assert _wait_until(lambda: _write_finished(cache, "image", "model"))
            assert file_path.is_file()
        finally:
            cache.close()

    def test_models_share_actual_ssd_budget_and_restart_prunes(self, tmp_cache_dir):
        a = VisionFeatureSSDCache(cache_dir=tmp_cache_dir, max_size_bytes=500)
        b = VisionFeatureSSDCache(cache_dir=tmp_cache_dir, max_size_bytes=500)
        try:
            features = mx.ones((32,))
            a.put("a" * 64, "model-a", features)
            assert _wait_until(lambda: _write_finished(a, "a" * 64, "model-a"))
            old = a._file_path_for_key(_composite_key("model-a", "a" * 64))
            write = vfc_mod._write_safetensors_no_mx

            def write_with_space_limit(*args):
                if old.exists():
                    raise OSError(errno.ENOSPC, "one committed cache file fits")
                return write(*args)

            with patch.object(
                vfc_mod, "_write_safetensors_no_mx", write_with_space_limit
            ):
                b.put("b" * 64, "model-b", features)
                assert _wait_until(lambda: _write_finished(b, "b" * 64, "model-b"))
            files = list(tmp_cache_dir.rglob("*.safetensors"))
            assert len(files) == 1
            assert files[0].stat().st_size <= 500
            assert not old.exists()
        finally:
            a.close()
            b.close()

        reopened = VisionFeatureSSDCache(cache_dir=tmp_cache_dir, max_size_bytes=150)
        try:
            # The tensor fits in 150 bytes, but its complete safetensors file does not.
            assert not list(tmp_cache_dir.rglob("*.safetensors"))
            reopened.put("c" * 64, "model-c", features)
            assert _wait_until(lambda: _write_finished(reopened, "c" * 64, "model-c"))
            assert not list(tmp_cache_dir.rglob("*.safetensors"))
        finally:
            reopened.close()

    def test_restart_keeps_recent_hit_and_discards_duplicate_temp(self, tmp_cache_dir):
        initial = VisionFeatureSSDCache(cache_dir=tmp_cache_dir)
        features = mx.ones((4, 8))
        initial.put("first", "model", features)
        initial.put("other", "model", features)
        initial.close()
        first = initial._file_path_for_key(_composite_key("model", "first"))
        other = initial._file_path_for_key(_composite_key("model", "other"))
        os.utime(first, (100, 100))
        os.utime(other, (110, 110))
        with patch.object(vfc_mod, "time", SimpleNamespace(time=lambda: 120)):
            cache = VisionFeatureSSDCache(cache_dir=tmp_cache_dir)
            try:
                assert cache.get("first", "model") is not None
            finally:
                cache.close()

        stale = first.with_name(f"{first.stem}_tmp_deadbeef.safetensors")
        active = first.with_name(f"{first.stem}_tmp_abcdef12.safetensors")
        shutil.copyfile(first, stale)
        shutil.copyfile(first, active)
        os.utime(stale, (100, 100))
        active_mtime = active.stat().st_mtime
        cap = first.stat().st_size
        cache = VisionFeatureSSDCache(cache_dir=tmp_cache_dir, max_size_bytes=cap)
        try:
            assert set(tmp_cache_dir.rglob("*.safetensors")) == {first, active}
            later = active_mtime + vfc_mod._STALE_TMP_CLEANUP_SECONDS + 1
            with patch.object(vfc_mod, "time", SimpleNamespace(time=lambda: later)):
                configure_vision_ssd_directory(tmp_cache_dir, cap, 0)
            assert list(tmp_cache_dir.rglob("*.safetensors")) == [first]
        finally:
            cache.close()

    def test_idle_ttl_persists_ram_hit_and_expires_after_restart(self, tmp_cache_dir):
        features = mx.ones((4, 8))
        initial = VisionFeatureSSDCache(cache_dir=tmp_cache_dir)
        initial.put("image", "model", features)
        initial.close()
        (path,) = tmp_cache_dir.rglob("*.safetensors")
        os.utime(path, (100, 100))

        with patch.object(vfc_mod, "time", SimpleNamespace(time=lambda: 105)):
            cache = VisionFeatureSSDCache(cache_dir=tmp_cache_dir, ttl_seconds=10)
            assert cache.get("image", "model") is not None

        with patch.object(vfc_mod, "time", SimpleNamespace(time=lambda: 112)):
            assert cache.get("image", "model") is not None
            assert path.stat().st_mtime == 112
            cache.close()

        with patch.object(vfc_mod, "time", SimpleNamespace(time=lambda: 121)):
            cache = VisionFeatureSSDCache(cache_dir=tmp_cache_dir, ttl_seconds=10)
            assert path.exists()
            cache.close()

        with patch.object(vfc_mod, "time", SimpleNamespace(time=lambda: 122)):
            cache = VisionFeatureSSDCache(cache_dir=tmp_cache_dir, ttl_seconds=10)
            try:
                assert cache.get("image", "model") is None
                assert not path.exists()
            finally:
                cache.close()

    def test_corrupted_file_recovery(self, ssd_cache, tmp_cache_dir):
        features = mx.ones((4, 8))
        mx.eval(features)
        ssd_cache.put("img_hash", "model_a", features)
        file_path = ssd_cache._file_path_for_key(_composite_key("model_a", "img_hash"))
        assert _wait_until(file_path.exists)

        # Clear memory cache
        with ssd_cache._memory_lock:
            ssd_cache._memory_cache.clear()

        # Corrupt the file
        safetensors_files = list(tmp_cache_dir.rglob("*.safetensors"))
        assert len(safetensors_files) == 1
        with open(safetensors_files[0], "wb") as f:
            f.write(b"corrupted data")

        # Should return None and remove from index
        result = ssd_cache.get("img_hash", "model_a")
        assert result is None

    @pytest.mark.parametrize("value", [float("nan"), float("inf")])
    def test_put_skips_non_finite_features(self, ssd_cache, value):
        ssd_cache.put("img_hash", "model_a", mx.array([[1.0, value]]))

        assert ssd_cache.get("img_hash", "model_a") is None

    def test_non_finite_file_is_dropped_on_load(self, ssd_cache):
        ssd_cache.put("img_hash", "model_a", mx.ones((4, 8)))
        file_path = ssd_cache._file_path_for_key(_composite_key("model_a", "img_hash"))
        assert _wait_until(lambda: _write_finished(ssd_cache, "img_hash", "model_a"))
        mx.save_safetensors(str(file_path), {"feature": mx.full((4, 8), float("nan"))})
        with ssd_cache._memory_lock:
            ssd_cache._memory_cache.clear()

        assert ssd_cache.get("img_hash", "model_a") is None
        assert not file_path.exists()

    @pytest.mark.parametrize("operation", ["evict", "load"])
    def test_cleanup_unlink_failure(self, ssd_cache, tmp_cache_dir, caplog, operation):
        key = _composite_key("model", "image")
        ssd_cache.put("image", "model", mx.ones((2, 2)))
        assert _wait_until(lambda: _write_finished(ssd_cache, "image", "model"))
        file_path = ssd_cache._ssd.index[key].file_path
        assert file_path.exists()

        with patch.object(Path, "unlink", side_effect=OSError("unlink denied")):
            if operation == "evict":
                with ssd_cache._ssd.lock:
                    ssd_cache._ssd.max_size_bytes = 0
                    ssd_cache._ssd.evict()
                message = "Failed to remove evicted vision cache file"
            else:
                file_path.write_bytes(b"corrupted")
                with ssd_cache._memory_lock:
                    ssd_cache._memory_cache.clear()
                assert ssd_cache.get("image", "model") is None
                message = "Failed to remove unusable vision cache file"

            if operation == "evict":
                with ssd_cache._ssd.lock:
                    ssd_cache._ssd.max_size_bytes = file_path.stat().st_size + 64
                ssd_cache.put("other", "model", mx.ones((2, 2)))
                assert _wait_until(lambda: _write_finished(ssd_cache, "other", "model"))
                assert list(tmp_cache_dir.rglob("*.safetensors")) == [file_path]

        assert key not in ssd_cache._ssd.index
        assert ssd_cache._ssd.total_size == file_path.stat().st_size
        assert file_path.exists()
        assert any(
            r.levelno == logging.WARNING
            and message in r.getMessage()
            and str(file_path) in r.getMessage()
            and "unlink denied" in r.getMessage()
            for r in caplog.records
        )

    @pytest.mark.parametrize(
        "stage", ["_extract_tensor_bytes", "_write_safetensors_no_mx"]
    )
    def test_memory_pressure_allows_same_image_to_retry(self, ssd_cache, stage):
        features = mx.ones((4, 8))
        with patch.object(vfc_mod, stage, side_effect=MemoryError("buffer allocation")):
            ssd_cache.put("image", "model", features)
            assert _wait_until(lambda: _write_finished(ssd_cache, "image", "model"))

        ssd_cache.put("image", "model", features)
        assert _wait_until(lambda: _write_finished(ssd_cache, "image", "model"))
        file_path = ssd_cache._file_path_for_key(_composite_key("model", "image"))
        assert file_path.is_file()

    def test_writer_cleanup_unlink_failure(self, ssd_cache, caplog):
        key = _composite_key("model", "image")
        file_path = ssd_cache._file_path_for_key(key)

        def fail_write(path, *args):
            Path(path).write_bytes(b"partial")
            file_path.write_bytes(b"old")
            raise OSError("write failed")

        with (
            patch.object(vfc_mod, "_write_safetensors_no_mx", side_effect=fail_write),
            patch.object(Path, "unlink", side_effect=OSError("unlink denied")),
        ):
            ssd_cache.put("image", "model", mx.ones((2, 2)))
            assert _wait_until(lambda: _write_finished(ssd_cache, "image", "model"))

        assert key not in ssd_cache._ssd.index
        # Temp names carry a per-writer suffix.
        leftover_tmps = list(
            file_path.parent.glob(f"{file_path.stem}_tmp*.safetensors")
        )
        assert leftover_tmps, "failed write should leave its temp file behind"
        assert ssd_cache._ssd.total_size == sum(
            path.stat().st_size for path in (file_path, *leftover_tmps)
        )
        for path in (file_path, *leftover_tmps):
            assert path.exists()
            assert any(
                r.levelno == logging.WARNING
                and "Failed to clean up vision cache file" in r.getMessage()
                and str(path) in r.getMessage()
                and "unlink denied" in r.getMessage()
                for r in caplog.records
            )

    def test_close_flushes_writes(self, tmp_cache_dir):
        cache = VisionFeatureSSDCache(cache_dir=tmp_cache_dir, max_memory_entries=3)
        features = mx.ones((4, 8))
        mx.eval(features)
        cache.put("img_hash", "model_a", features)

        # Close immediately — should flush pending writes
        cache.close()

        # Verify file was written
        safetensors_files = list(tmp_cache_dir.rglob("*.safetensors"))
        assert len(safetensors_files) == 1

    def test_memory_only_mode_no_ssd(self, memory_only_cache):
        features = mx.ones((4, 8))
        memory_only_cache.put("img", "model", features)
        result = memory_only_cache.get("img", "model")
        assert result is not None
        assert mx.array_equal(result, features)

        # No SSD directory should exist
        assert memory_only_cache._cache_dir is None


class TestMultiTensorFeatures:
    def test_multi_tensor_put_get_memory(self, memory_only_cache):
        features = [mx.ones((2, 4)), mx.ones((3, 4)) * 2]
        memory_only_cache.put("multi_img", "model", features)
        result = memory_only_cache.get("multi_img", "model")
        assert isinstance(result, list)
        assert len(result) == 2
        assert mx.array_equal(result[0], features[0])
        assert mx.array_equal(result[1], features[1])

    def test_multi_tensor_ssd_roundtrip(self, ssd_cache):
        features = [mx.ones((2, 4)), mx.ones((3, 4)) * 2]
        for f in features:
            mx.eval(f)
        ssd_cache.put("multi_img", "model", features)
        file_path = ssd_cache._file_path_for_key(_composite_key("model", "multi_img"))
        assert _wait_until(file_path.exists)

        # Clear memory to force SSD load
        with ssd_cache._memory_lock:
            ssd_cache._memory_cache.clear()

        result = ssd_cache.get("multi_img", "model")
        assert isinstance(result, list)
        assert len(result) == 2
        assert mx.allclose(result[0], features[0], atol=1e-5)
        assert mx.allclose(result[1], features[1], atol=1e-5)


class TestVLMEngineIntegration:
    """Integration tests for vision cache in VLMBatchedEngine using mocks."""

    def test_compute_vision_features_encode_image(self):
        """Model with encode_image should receive image_position_ids when available."""
        from omlx.engine.vlm import VLMBatchedEngine

        engine = VLMBatchedEngine.__new__(VLMBatchedEngine)
        engine._vlm_model = MagicMock()
        engine._vlm_model.config.model_type = "gemma4"

        expected = mx.ones((10, 16))
        engine._vlm_model.encode_image.return_value = expected

        pixel_values = mx.zeros((1, 3, 224, 224))
        image_position_ids = mx.zeros((1, 10, 2))
        result = engine._compute_vision_features(
            pixel_values, {"image_position_ids": image_position_ids}
        )
        assert result is expected
        engine._vlm_model.encode_image.assert_called_once_with(
            pixel_values, image_position_ids=image_position_ids
        )

    def test_compute_vision_features_encode_image_with_grid_thw(self):
        """MiniMax-style encode_image should receive image_grid_thw."""
        from omlx.engine.vlm import VLMBatchedEngine

        expected = mx.ones((10, 16))

        class GridModel:
            config = SimpleNamespace(model_type="minimax_m3_vl")

            def __init__(self):
                self.calls = []

            def encode_image(self, pixel_values, image_grid_thw=None):
                self.calls.append((pixel_values, image_grid_thw))
                if image_grid_thw is None:
                    raise ValueError("image_grid_thw required")
                return expected

        engine = VLMBatchedEngine.__new__(VLMBatchedEngine)
        engine._vlm_model = GridModel()

        pixel_values = mx.zeros((1, 3, 224, 224))
        image_grid_thw = mx.array([[1, 4, 4]])
        result = engine._compute_vision_features(
            pixel_values, {"image_grid_thw": image_grid_thw}
        )

        assert result is expected
        assert engine._vlm_model.calls == [(pixel_values, image_grid_thw)]

    def test_compute_vision_features_encode_image_without_position_support(self):
        """Models with a pixel-only encode_image signature should still work."""
        from omlx.engine.vlm import VLMBatchedEngine

        expected = mx.ones((10, 16))

        class PixelOnlyModel:
            config = SimpleNamespace(model_type="pixel_only")

            def __init__(self):
                self.calls = []

            def encode_image(self, pixel_values):
                self.calls.append(pixel_values)
                return expected

        engine = VLMBatchedEngine.__new__(VLMBatchedEngine)
        engine._vlm_model = PixelOnlyModel()

        pixel_values = mx.zeros((1, 3, 224, 224))
        result = engine._compute_vision_features(
            pixel_values, {"image_position_ids": mx.zeros((1, 10, 2))}
        )

        assert result is expected
        assert engine._vlm_model.calls == [pixel_values]

    def test_compute_vision_features_qwen_style(self):
        """Qwen-style model should call vision_tower(pv, grid_thw) directly."""
        from omlx.engine.vlm import VLMBatchedEngine

        engine = VLMBatchedEngine.__new__(VLMBatchedEngine)
        engine._vlm_model = MagicMock(
            spec=[
                "vision_tower",
                "config",
            ]
        )
        engine._vlm_model.config.model_type = "qwen3_5_moe"

        expected = mx.ones((10, 16))
        engine._vlm_model.vision_tower.return_value = (expected, None)
        engine._vlm_model.vision_tower.patch_embed.proj.weight.dtype = mx.float16

        pixel_values = mx.zeros((1, 3, 224, 224))
        grid_thw = mx.array([[1, 14, 14]])

        result = engine._compute_vision_features(
            pixel_values, {"image_grid_thw": grid_thw}
        )
        assert result is expected
        engine._vlm_model.vision_tower.assert_called_once()

    def test_compute_vision_features_unsupported(self):
        """Unsupported model should return None."""
        from omlx.engine.vlm import VLMBatchedEngine

        engine = VLMBatchedEngine.__new__(VLMBatchedEngine)
        engine._vlm_model = MagicMock(spec=["config"])
        engine._vlm_model.config.model_type = "deepseekocr_2"

        result = engine._compute_vision_features(mx.zeros((1, 3, 224, 224)), {})
        assert result is None

    def test_compute_vision_features_qwen_no_grid_thw(self):
        """Qwen model without grid_thw in extras should return None."""
        from omlx.engine.vlm import VLMBatchedEngine

        engine = VLMBatchedEngine.__new__(VLMBatchedEngine)
        engine._vlm_model = MagicMock(spec=["vision_tower", "config"])
        engine._vlm_model.config.model_type = "qwen2_vl"

        result = engine._compute_vision_features(mx.zeros((1, 3, 224, 224)), {})
        assert result is None

    def test_compute_vision_features_llava_style(self):
        """LLaVA model should use vision_tower → select → projector."""
        from omlx.engine.vlm import VLMBatchedEngine

        engine = VLMBatchedEngine.__new__(VLMBatchedEngine)
        engine._vlm_model = MagicMock(
            spec=[
                "vision_tower",
                "multi_modal_projector",
                "vision_feature_layer",
                "vision_feature_select_strategy",
                "config",
            ]
        )
        engine._vlm_model.config.model_type = "llava"
        engine._vlm_model.vision_feature_layer = -2
        engine._vlm_model.vision_feature_select_strategy = "default"

        # vision_tower returns (_, _, hidden_states)
        hidden_state = mx.ones((1, 257, 1024))  # 256 patches + 1 CLS
        engine._vlm_model.vision_tower.return_value = (
            None,
            None,
            [
                mx.zeros((1, 257, 1024)),  # layer -3
                hidden_state,  # layer -2 (selected)
                mx.zeros((1, 257, 1024)),  # layer -1
            ],
        )
        projected = mx.ones((1, 256, 4096))
        engine._vlm_model.multi_modal_projector.return_value = projected

        pixel_values = mx.zeros((1, 3, 336, 336))
        result = engine._compute_vision_features(pixel_values, {})

        assert result is projected
        engine._vlm_model.vision_tower.assert_called_once()
        engine._vlm_model.multi_modal_projector.assert_called_once()

    def test_split_vision_features_with_soft_token_counts(self):
        """Flat compacted features should split by num_soft_tokens_per_image."""
        from omlx.engine.vlm import VLMBatchedEngine

        engine = VLMBatchedEngine.__new__(VLMBatchedEngine)
        engine._vlm_model = MagicMock()
        engine._vlm_model.config.model_type = "gemma4_unified"

        features = mx.array(list(range(20))).reshape(5, 4)
        result = engine._split_vision_features(
            features,
            2,
            {"num_soft_tokens_per_image": [2, 3]},
        )

        assert result is not None
        assert len(result) == 2
        assert result[0].shape == (2, 4)
        assert result[1].shape == (3, 4)
        assert mx.array_equal(result[0], features[:2])
        assert mx.array_equal(result[1], features[2:])

    def test_split_vision_features_rejects_bad_soft_token_total(self):
        """Mismatched soft-token totals should fall back to whole-request cache."""
        from omlx.engine.vlm import VLMBatchedEngine

        engine = VLMBatchedEngine.__new__(VLMBatchedEngine)
        engine._vlm_model = MagicMock()
        engine._vlm_model.config.model_type = "gemma4_unified"

        result = engine._split_vision_features(
            mx.ones((5, 4)),
            2,
            {"num_soft_tokens_per_image": [2, 2]},
        )

        assert result is None

    def test_vision_features_match_image_tokens(self):
        """Cached features should be ignored when token counts do not match."""
        from omlx.engine.vlm import VLMBatchedEngine

        engine = VLMBatchedEngine.__new__(VLMBatchedEngine)
        engine._vlm_model = MagicMock()
        engine._vlm_model.config.image_token_id = 42

        input_ids = mx.array([[1, 42, 2, 42, 3]])
        image_token_count = engine._image_token_count(input_ids)

        assert image_token_count == 2
        assert engine._vision_features_match_image_tokens(
            mx.ones((2, 8)), image_token_count
        )
        assert engine._vision_features_match_image_tokens(
            mx.ones((1, 2, 8)), image_token_count
        )
        assert not engine._vision_features_match_image_tokens(
            mx.ones((3, 8)), image_token_count
        )

    def test_language_prompt_kwargs_preserves_token_type_ids(self):
        """Gemma4 unified needs multimodal token types during language prefill."""
        from omlx.engine.vlm import VLMBatchedEngine

        mm_token_type_ids = mx.array([[0, 1, 1, 0]])
        token_type_ids = mx.array([[0, 1, 1, 0]])

        result = VLMBatchedEngine._language_prompt_kwargs(
            {
                "mm_token_type_ids": mm_token_type_ids,
                "token_type_ids": token_type_ids,
                "image_position_ids": mx.zeros((1, 2, 2)),
                "num_soft_tokens_per_image": [2],
                "ignored_none": None,
            }
        )

        assert result == {
            "mm_token_type_ids": mm_token_type_ids,
            "token_type_ids": token_type_ids,
        }


class TestMemoryByteLRU:
    """Byte-budgeted memory LRU (sessions with 20+ screenshots must not
    evict their own hot set every turn)."""

    def test_evicts_by_bytes(self):
        # 32-byte entries (16 bf16), budget for exactly 3.
        cache = VisionFeatureSSDCache(
            cache_dir=None,
            max_memory_entries=1000,
            max_memory_bytes=3 * 32,
        )
        try:
            for i, h in enumerate(["h0", "h1", "h2", "h3"]):
                cache.put(h, "m", mx.zeros((16,), dtype=mx.bfloat16))
            assert cache.get("h0", "m") is None
            assert cache.get("h1", "m") is not None
            assert cache.get("h3", "m") is not None
            assert cache._memory_bytes == 3 * 32
        finally:
            cache.close()

    def test_overwrite_reaccounts_bytes(self):
        cache = VisionFeatureSSDCache(
            cache_dir=None,
            max_memory_entries=1000,
            max_memory_bytes=2 * 32,
        )
        try:
            cache.put("h0", "m", mx.zeros((16,), dtype=mx.bfloat16))
            # Growing the same entry past budget must not double-count.
            cache.put("h0", "m", mx.zeros((32,), dtype=mx.bfloat16))
            assert cache._memory_bytes == 64
            assert cache.get("h0", "m") is not None
            cache.put("h1", "m", mx.zeros((16,), dtype=mx.bfloat16))
            # Budget 64: h0(64)+h1(32) overflows -> oldest (h0) evicted.
            assert cache._memory_bytes == 32
            assert cache.get("h0", "m") is None
            assert cache.get("h1", "m") is not None
        finally:
            cache.close()
