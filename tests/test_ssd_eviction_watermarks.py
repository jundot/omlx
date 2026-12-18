# SPDX-License-Identifier: Apache-2.0
import pytest

from omlx.cache.paged_ssd_cache import PagedSSDBlockMetadata, PagedSSDCacheManager


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("OMLX_SSD_EVICTION_WATERMARKS", "0.90,0.70")
    manager = PagedSSDCacheManager(cache_dir=tmp_path, max_size_bytes=100)
    try:
        for i in range(9):
            path = tmp_path / f"{i}.safetensors"
            path.write_bytes(b"x" * 10)
            manager._index.add(
                PagedSSDBlockMetadata(
                    block_hash=bytes([i]),
                    file_path=path,
                    file_size=10,
                    token_count=1,
                    created_at=float(i),
                    last_access=float(i),
                    num_layers=1,
                )
            )
        yield manager
    finally:
        manager.close()


def test_bounded_eviction_resumes_below_high(cache, tmp_path):
    save = cache._enforce_size_limit_for_new_block
    save(0)  # Exactly high.
    assert cache._tracked_ssd_size() == 90
    save(10, max_unlinks=1)
    assert cache._tracked_ssd_size() == 80
    save(10)  # Would no longer trigger a fresh cycle.
    assert cache._tracked_ssd_size() == 60
    assert not (tmp_path / "2.safetensors").exists()
    assert (tmp_path / "3.safetensors").exists()
    save(20)  # A completed cycle must not keep evicting inside the band.
    assert cache._tracked_ssd_size() == 60


def test_shared_directory_finishes_capped_pass(cache, tmp_path):
    other = PagedSSDCacheManager(cache_dir=tmp_path, max_size_bytes=100)
    try:
        cache._enforce_size_limit_for_new_block(10, max_unlinks=2)
        assert other._tracked_ssd_size() == 70
        other._enforce_size_limit_for_new_block(10)
        assert cache._tracked_ssd_size() == 60
    finally:
        other.close()


def test_large_block_uses_normal_target(cache):
    cache._enforce_size_limit_for_new_block(80)
    assert cache._tracked_ssd_size() == 20


def test_changed_effective_limit(cache, monkeypatch):
    monkeypatch.setattr(cache, "_get_effective_max_size", lambda: 80)
    cache._enforce_size_limit_for_new_block(0)
    assert cache._tracked_ssd_size() == 50


@pytest.mark.parametrize(
    "value", [None, "nan,0.7", "1.1,0.8", "0.7,0.8", "0.9", "0.9,0"]
)
def test_unset_or_invalid_preserves_default(tmp_path, monkeypatch, value):
    if value is not None:
        monkeypatch.setenv("OMLX_SSD_EVICTION_WATERMARKS", value)
    else:
        monkeypatch.delenv("OMLX_SSD_EVICTION_WATERMARKS", raising=False)
    manager = PagedSSDCacheManager(cache_dir=tmp_path, max_size_bytes=100)
    try:
        assert manager._ssd_directory is not None
        assert manager._ssd_directory.watermarks is None
    finally:
        manager.close()
