# SPDX-License-Identifier: Apache-2.0
from contextlib import closing
from unittest.mock import patch

import pytest

from omlx.cache.paged_ssd_cache import PagedSSDCacheManager
from omlx.settings import CacheSettings, GlobalSettings


@pytest.mark.parametrize("reserve, expected", [(0, 75), (50, 50), (101, 0)])
def test_auto_policy_from_settings_to_runtime(tmp_path, reserve, expected):
    cache = CacheSettings.from_dict({
        "ssd_cache_auto_ratio": 0.75,
        "ssd_cache_min_free_size": str(reserve),
    })
    with patch("shutil.disk_usage") as usage:
        usage.return_value.free = 100
        assert cache.get_ssd_cache_max_size_bytes(tmp_path) == expected
        cfg = GlobalSettings(base_path=tmp_path, cache=cache).to_scheduler_config()
        assert cfg.paged_ssd_cache_max_size == expected
        with closing(PagedSSDCacheManager(
            tmp_path, 999, auto_size=True,
            ssd_cache_auto_ratio=cfg.paged_ssd_cache_auto_ratio,
            ssd_cache_min_free_bytes=cfg.paged_ssd_cache_min_free_bytes,
        )) as manager:
            assert manager.max_size == expected
            assert manager.get_stats().max_size_bytes == expected
            assert manager.get_stats().ssd_cache_min_free_bytes == reserve
            assert manager.get_stats_for_model("model").ssd_cache_auto_ratio == 0.75
            assert manager.get_stats_dict()["ssd_cache_min_free_bytes"] == reserve
            usage.return_value.free = 80
            manager._disk_usage_cache_time -= 31
            with patch.object(manager, "_tracked_ssd_size", return_value=20):
                assert manager.max_size == expected


@pytest.mark.parametrize("ratio", [0, -0.1, 1.1, float("nan"), float("inf"), True, "0.5"])
def test_invalid_ratio(ratio):
    from omlx.admin.routes import GlobalSettingsRequest

    settings = GlobalSettings(cache=CacheSettings(ssd_cache_auto_ratio=ratio))
    assert any("ssd_cache_auto_ratio" in e for e in settings.validate())
    with pytest.raises(ValueError):
        GlobalSettingsRequest(ssd_cache_auto_ratio=ratio)


@pytest.mark.parametrize("size", ["-1GB", "-0.1B", "auto", "", 42])
def test_invalid_reserve(size):
    from omlx.admin.routes import GlobalSettingsRequest

    settings = GlobalSettings(cache=CacheSettings(ssd_cache_min_free_size=size))
    assert any("ssd_cache_min_free_size" in e for e in settings.validate())
    with pytest.raises(ValueError):
        GlobalSettingsRequest(ssd_cache_min_free_size=size)


def test_overrides_and_fixed_mode(monkeypatch, tmp_path):
    from argparse import Namespace

    settings = GlobalSettings(base_path=tmp_path)
    monkeypatch.setenv("OMLX_SSD_CACHE_AUTO_RATIO", "0.8")
    monkeypatch.setenv("OMLX_SSD_CACHE_MIN_FREE_SIZE", "5GB")
    settings._apply_env_overrides()
    assert settings.cache.ssd_cache_auto_ratio == 0.8
    assert settings.cache.get_ssd_cache_min_free_bytes() == 5 * 1024**3
    settings._apply_cli_overrides(Namespace(
        paged_ssd_cache_auto_ratio=1.0, paged_ssd_cache_min_free_size="2GB",
        paged_ssd_cache_max_size="1MB",
    ))
    cache = CacheSettings.from_dict(settings.cache.to_dict())
    assert cache.ssd_cache_auto_ratio == 1.0
    assert cache.get_ssd_cache_min_free_bytes() == 2 * 1024**3
    assert cache.get_ssd_cache_max_size_bytes(tmp_path) == 1024**2
    with closing(PagedSSDCacheManager(
        tmp_path, 500, ssd_cache_auto_ratio=0.1, ssd_cache_min_free_bytes=2000,
    )) as manager, patch("shutil.disk_usage") as usage:
        usage.return_value.free = 1000
        manager._disk_usage_cache = None
        assert manager.max_size == 500


def test_factory_forwards_auto_policy(tmp_path):
    from omlx.cache.factory import CacheConfig, CacheFactory

    cfg = CacheConfig(
        paged_ssd_cache_dir=tmp_path,
        paged_ssd_cache_auto_size=True,
        paged_ssd_cache_auto_ratio=0.9,
        paged_ssd_cache_min_free_bytes=25,
    )
    with patch("shutil.disk_usage") as usage:
        usage.return_value.free = 100
        manager = CacheFactory.create_paged_ssd_cache(cfg)
        assert manager is not None
        with closing(manager):
            assert manager.max_size == 75
            assert manager.get_stats().ssd_cache_auto_ratio == 0.9


@pytest.mark.parametrize("reserve", [-1, True, 1.5])
def test_manager_rejects_invalid_byte_reserve(tmp_path, reserve):
    with pytest.raises(ValueError, match="ssd_cache_min_free_bytes"):
        PagedSSDCacheManager(tmp_path, 100, auto_size=True, ssd_cache_min_free_bytes=reserve)
