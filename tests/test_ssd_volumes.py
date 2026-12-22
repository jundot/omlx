# SPDX-License-Identifier: Apache-2.0
import errno
import os
from contextlib import closing
from pathlib import Path
from uuid import uuid4

import mlx.core as mx
import pytest

from omlx.cache.paged_ssd_cache import PagedSSDCacheManager
from omlx.settings import CacheSettings, GlobalSettings


@pytest.fixture
def spec(tmp_path):
    root = tmp_path / "external"
    root.mkdir()
    return dict(
        path=str(root), auto_ratio=0.5, min_free_size="0", volume_uuid=str(uuid4())
    )


def test_settings(spec):
    from omlx.admin.routes import GlobalSettingsRequest

    assert GlobalSettingsRequest(ssd_cache_volumes=[spec]).ssd_cache_volumes == [spec]
    assert CacheSettings().ssd_cache_volumes == []
    settings = CacheSettings.from_dict({"ssd_cache_volumes": [spec]})
    assert settings.to_dict()["ssd_cache_volumes"] == [spec]
    cfg = GlobalSettings(
        base_path=Path(spec["path"]).parent, cache=settings
    ).to_scheduler_config()
    assert cfg.paged_ssd_cache_volumes == [spec]
    for invalid in [
        dict(spec, auto_ratio=2),
        dict(spec, volume_uuid=""),
        dict(spec, min_free_size="-1"),
        dict(spec, path="relative"),
    ]:
        with pytest.raises(ValueError):
            CacheSettings.from_dict({"ssd_cache_volumes": [invalid]})
        with pytest.raises(ValueError):
            GlobalSettingsRequest(ssd_cache_volumes=[invalid])


@pytest.fixture
def cache(tmp_path, spec, monkeypatch):
    from omlx import ssd_volumes

    original = Path(spec["path"]).stat().st_ino
    monkeypatch.setattr(
        ssd_volumes, "verify_device", lambda path, *_: path.stat().st_ino == original
    )
    with closing(
        PagedSSDCacheManager(tmp_path / "primary", 8192, ssd_cache_volumes=[spec])
    ) as manager:
        yield manager


def save(manager, key):
    x = mx.ones((1, 1, 4, 8))
    assert manager.save_block(key, [(x, x)], 4)
    assert manager.wait_for_pending_writes(5)
    return manager.get_block_metadata(key).file_path


def test_loss_replacement_and_rescan(cache, spec, tmp_path):
    root = Path(spec["path"])
    key = b"a" * 32
    path = save(cache, key)
    assert path.is_relative_to(root) and path.is_file()
    assert cache.load_block(key)[0][0].sum().item() == 32
    stage = tmp_path / "stage"
    stage.write_bytes(b"checkpoint")
    side = cache.commit_gdn_checkpoint_file(
        key,
        stage,
        token_count=4,
        model_name="test",
        cache_signature="abc",
        block_size=4,
    )
    assert side.is_relative_to(root) and side.read_bytes() == b"checkpoint"
    assert cache.get_stats_dict()["volumes"][1]["total_size_bytes"] == (
        path.stat().st_size + side.stat().st_size
    )
    detached = root.rename(tmp_path / "detached")
    root.mkdir()
    assert cache.load_block(key) is None
    assert not cache.has_block(key)
    assert not cache.has_gdn_checkpoint(key, "abc")
    cache._scan_existing_files()
    assert not cache.get_stats_dict()["volumes"][1]["online"]
    assert save(cache, b"b" * 32).is_relative_to(tmp_path / "primary")
    assert not list(root.iterdir())
    root.rmdir()
    detached.rename(root)
    cache._scan_existing_files()
    assert cache.has_block(key) and cache.has_gdn_checkpoint(key, "abc")
    assert cache.get_gdn_checkpoint_file(key, "abc") == side
    assert cache.forget_gdn_checkpoint(key, "abc") and not side.exists()


def test_rescan_mixed_roots(cache, spec, tmp_path):
    keys = [b"a" * 32, b"b" * 32]
    paths = [save(cache, key) for key in keys]
    for key in keys:
        cache._index.remove(key)
    primary = tmp_path / "primary" / paths[1].parent.name / paths[1].name
    paths[1].rename(primary)
    cache._scan_existing_files()
    assert cache.get_block_metadata(keys[0]).file_path == paths[0]
    assert cache.get_block_metadata(keys[1]).file_path == primary
    assert all(cache.load_block(key) for key in keys)


@pytest.mark.parametrize("code", [errno.EIO, errno.ENODEV, errno.EROFS, errno.ENOSPC])
def test_failed_publication_is_not_advertised(cache, spec, tmp_path, monkeypatch, code):
    root = Path(spec["path"])
    key = b"x" * 32
    x = mx.ones((1, 1, 4, 8))
    with monkeypatch.context() as patch:

        def fail(*args, **kwargs):
            raise OSError(code, os.strerror(code))

        patch.setattr(os, "replace", fail)
        assert cache.save_block(key, [(x, x)], 4)
        assert cache.wait_for_pending_writes(3)
    assert cache._writer_thread.is_alive()
    assert not cache.has_block(key)
    row = cache.volume_stats()[1]
    if code == errno.EROFS:
        assert row["online"] and row["read_only"]
    else:
        assert not list(root.rglob("*.tmp"))
        assert not row["online"]
    assert save(cache, key).is_relative_to(tmp_path / "primary")
    cache._scan_existing_files()
    assert cache.volume_stats()[1]["online"]


@pytest.mark.parametrize("code", [errno.EIO, errno.ENODEV])
def test_read_failure_is_a_miss(cache, tmp_path, monkeypatch, code):
    key = b"r" * 32
    path = save(cache, key)
    with monkeypatch.context() as patch:

        def fail(*args, **kwargs):
            raise OSError(code, os.strerror(code))

        patch.setattr(mx, "load", fail)
        assert cache.load_block_with_metadata(key) == (None, None)
    assert cache.load_block(key) is None
    assert not cache.has_block(key) and path.exists()
    assert save(cache, b"s" * 32).is_relative_to(tmp_path / "primary")
    cache._scan_existing_files()
    assert cache.load_block(key)


def test_root_swap_during_publish(cache, spec, tmp_path, monkeypatch):
    from omlx.cache import paged_ssd_cache

    root = Path(spec["path"])
    key = b"f" * 32
    original = paged_ssd_cache._write_safetensors_no_mx

    def swap(*args):
        size = original(*args)
        root.rename(tmp_path / "gone")
        root.mkdir()
        return size

    monkeypatch.setattr(paged_ssd_cache, "_write_safetensors_no_mx", swap)
    x = mx.ones((1, 1, 4, 8))
    assert cache.save_block(key, [(x, x)], 4)
    assert cache.wait_for_pending_writes(3)
    assert not cache.has_block(key) and not list(root.iterdir())
    assert not list((tmp_path / "gone").rglob("*.safetensors"))


def test_start_without_disk_and_wrong_device(tmp_path, spec):
    root = Path(spec["path"])
    root.rmdir()
    with closing(
        PagedSSDCacheManager(tmp_path / "primary", 8192, ssd_cache_volumes=[spec])
    ) as manager:
        assert save(manager, b"k" * 32).is_relative_to(tmp_path / "primary")
        assert not root.exists()
        root.mkdir()
        manager._scan_existing_files()
        assert not manager.volume_stats()[1]["online"]
        assert not list(root.iterdir())


def test_volume_only_lru_and_reserve(cache, spec, tmp_path, monkeypatch):
    root = Path(spec["path"])
    path = save(cache, b"a" * 32)
    volume = cache._volumes[root]
    with monkeypatch.context() as patch:
        patch.setattr(volume, "online", lambda: False)
        primary = save(cache, b"b" * 32)
    assert primary.is_relative_to(tmp_path / "primary")
    spec["min_free_size"] = "100000TB"
    size = path.stat().st_size
    assert cache.enforce_size_limit() == size
    assert not path.exists() and primary.exists()
    assert not cache.has_block(b"a" * 32) and cache.has_block(b"b" * 32)


def test_swap_mid_read(cache, spec, tmp_path, monkeypatch):
    root = Path(spec["path"])
    key = b"z" * 32
    save(cache, key)
    original = mx.load

    def swap(*args, **kwargs):
        loaded = original(*args, **kwargs)
        root.rename(tmp_path / "gone")
        root.mkdir()
        return loaded

    monkeypatch.setattr(mx, "load", swap)
    assert cache.load_block(key) is None
    assert not cache.has_block(key)
    assert not list(root.iterdir())


def test_loss_before_dequeue(cache, spec, tmp_path, monkeypatch):
    root = Path(spec["path"])
    key = b"t" * 32
    original = cache._write_block_file

    def detach(*args, **kwargs):
        root.rename(tmp_path / "gone")
        return original(*args, **kwargs)

    monkeypatch.setattr(cache, "_write_block_file", detach)
    x = mx.ones((1, 1, 4, 8))
    assert cache.save_block(key, [(x, x)], 4)
    assert cache.wait_for_pending_writes(3)
    assert not cache.has_block(key) and not root.exists()


def test_primary_budget_never_borrows_offline_space(cache, spec, tmp_path):
    Path(spec["path"]).rename(tmp_path / "gone")
    x = mx.ones((1, 1, 4, 512))
    assert not cache.save_block(b"a" * 32, [(x, x)], 4)
    assert not list((tmp_path / "primary").rglob("*.safetensors"))


def test_sidecar_publish_failure(cache, spec, tmp_path, monkeypatch):
    key = b"m" * 32
    save(cache, key)
    stage = tmp_path / "stage"
    stage.write_bytes(b"checkpoint")

    def fail(*args, **kwargs):
        raise OSError(errno.ENODEV, "detached")

    monkeypatch.setattr(os, "replace", fail)
    assert (
        cache.commit_gdn_checkpoint_file(
            key,
            stage,
            token_count=4,
            model_name="test",
            cache_signature="abc",
            block_size=4,
        )
        is None
    )
    assert not cache.has_gdn_checkpoint(key, "abc")
    assert not cache.has_block(key) and stage.exists()
    assert not list(Path(spec["path"]).rglob("*.tmp"))


@pytest.mark.parametrize("primary_ro", [False, True])
def test_read_only_root(cache, spec, tmp_path, monkeypatch, primary_ro):

    external = Path(spec["path"])
    primary = tmp_path / "primary"
    root, writable = (primary, external) if primary_ro else (external, primary)
    key = b"r" * 32
    with monkeypatch.context() as patch:
        patch.setattr(cache._volumes[writable], "online", lambda: False)
        path = save(cache, key)
        stage = tmp_path / "stage"
        stage.write_bytes(b"checkpoint")
        side = cache.commit_gdn_checkpoint_file(
            key,
            stage,
            token_count=4,
            model_name="test",
            cache_signature="abc",
            block_size=4,
        )
    assert side.is_relative_to(root) and path.is_relative_to(root)
    stale = path.with_name("broken_tmp.safetensors")
    stale.write_bytes(b"bad")
    os.utime(stale, (1, 1))
    before = {item: item.stat().st_mtime_ns for item in (path, side, stale)}
    original = os.statvfs

    def flags(name):
        if name == root:
            values = list(original(name))
            values[8] |= os.ST_RDONLY  # statvfs_result.f_flag
            return os.statvfs_result(values)
        return original(name)

    monkeypatch.setattr(os, "statvfs", flags)
    cache._scan_existing_files()
    assert stale.exists()
    assert cache.volume_stats()[int(not primary_ro)]["read_only"]
    assert cache.load_block(key) and cache.load_block_with_metadata(key)[0]
    assert cache.get_gdn_checkpoint_file(key, "abc") == side
    assert not cache.delete_block(key)
    assert not cache.forget_gdn_checkpoint(key, "abc")
    assert save(cache, b"w" * 32).is_relative_to(writable)
    stage.write_bytes(b"new")
    assert cache.commit_gdn_checkpoint_file(
        key,
        stage,
        token_count=4,
        model_name="test",
        cache_signature="xyz",
        block_size=4,
    ).is_relative_to(writable)
    cache.enforce_size_limit()
    cache.clear()
    assert cache.has_block(key) and cache.has_gdn_checkpoint(key, "abc")
    assert before == {item: item.stat().st_mtime_ns for item in before}
    root.rename(tmp_path / "gone")
    assert cache.load_block(key) is None and not cache.has_gdn_checkpoint(key, "abc")


def test_read_only_sidecar_restore(cache, spec, tmp_path, monkeypatch):
    from omlx.cache.boundary_snapshot_store import BoundarySnapshotSSDStore

    key = b"g" * 32
    save(cache, key)
    store = BoundarySnapshotSSDStore(base_dir=tmp_path / "primary", ssd_manager=cache)
    try:
        state = (mx.ones((1, 3, 16)), mx.ones((1, 4, 8, 12)))
        data = [
            dict(
                state=state,
                meta_state=(),
                class_name="ArraysCache",
                cache_type="ArraysCache",
            )
        ]
        assert store.save("request", 4, [None], lambda _: (data, None))
        staged = store.take_staged_file("request", 4)
        assert staged and staged.is_file()
        path = cache.commit_gdn_checkpoint_file(
            key,
            staged,
            token_count=4,
            model_name="test",
            cache_signature="abc",
            block_size=4,
        )
        root = Path(spec["path"])
        assert path.is_relative_to(root)
        cache._volumes[root].failed(OSError(errno.EROFS, "read-only"))
        assert store.load_file(path)[0]["state"][0].sum().item() == 48
        assert cache.load_block(key)
        root.rename(tmp_path / "gone")
        assert store.load_file(path) is None
    finally:
        store.shutdown()


def test_read_only_startup_no_mutation(tmp_path, spec, monkeypatch):
    from omlx import ssd_volumes

    root = Path(spec["path"])
    key = b"z" * 32
    with closing(PagedSSDCacheManager(root, 8192)) as seed:
        path = save(seed, key)
    monkeypatch.setattr(ssd_volumes, "verify_device", lambda *_: True)
    original_access = os.access
    monkeypatch.setattr(
        os, "access", lambda name, *args: name != root and original_access(name, *args)
    )
    original_open = os.open

    def no_write(name, flags, *args, **kwargs):
        if flags & (os.O_CREAT | os.O_WRONLY | os.O_RDWR):
            pytest.fail(f"unexpected write {name}")
        return original_open(name, flags, *args, **kwargs)

    primary = tmp_path / "primary"
    with closing(PagedSSDCacheManager(primary, 8192)):
        pass

    def fail(*args, **kwargs):
        pytest.fail(f"unexpected mutation {args}")

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", no_write)
        for op in ("mkdir", "utime", "unlink", "replace"):
            patch.setattr(os, op, fail)
        with closing(PagedSSDCacheManager(root, 1)) as single:
            assert single.load_block(key)
            assert single.clear() == 0
    with closing(
        PagedSSDCacheManager(primary, 8192, ssd_cache_volumes=[spec])
    ) as manager:
        assert manager.get_block_metadata(key).file_path == path
        assert manager.load_block(key)
        assert save(manager, b"y" * 32).is_relative_to(primary)
        assert manager.clear() == 1 and path.exists()


def test_erofs_during_delete_preserves_reader(cache, tmp_path, monkeypatch):
    key = b"j" * 32
    path = save(cache, key)
    calls = []

    def fail(*args, **kwargs):
        calls.append(args)
        raise OSError(errno.EROFS, "remounted")

    with monkeypatch.context() as patch:
        patch.setattr(os, "unlink", fail)
        assert not cache.delete_block(key)
        assert cache.clear() == 0
        assert len(calls) == 1
    assert path.exists() and cache.load_block(key)
    assert save(cache, b"l" * 32).is_relative_to(tmp_path / "primary")
    cache._scan_existing_files()
    assert cache.delete_block(key) and not path.exists()
