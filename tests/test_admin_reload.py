# SPDX-License-Identifier: Apache-2.0
"""Tests for admin reload models functionality."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import omlx.server  # noqa: F401 — ensure server module is imported first
import omlx.admin.routes as admin_routes
from omlx.engine_pool import EngineEntry, EnginePool
from omlx.exceptions import InsufficientMemoryError
from omlx.model_settings import InitialSettingsResult, ModelSettingsManager


def _setup_mocks(
    engine_pool=None,
    settings_manager=None,
    global_settings=None,
):
    """Patch module-level getters and return originals for restoration."""
    originals = {
        "pool": admin_routes._get_engine_pool,
        "settings_manager": admin_routes._get_settings_manager,
        "global_settings": admin_routes._get_global_settings,
    }
    admin_routes._get_engine_pool = lambda: engine_pool
    admin_routes._get_settings_manager = lambda: settings_manager
    admin_routes._get_global_settings = lambda: global_settings
    return originals


def _restore_mocks(originals):
    admin_routes._get_engine_pool = originals["pool"]
    admin_routes._get_settings_manager = originals["settings_manager"]
    admin_routes._get_global_settings = originals["global_settings"]


class TestReloadModels:
    """Tests for _reload_models() helper."""

    def test_reload_success(self):
        """Successful reload: re-reads settings, re-discovers, preloads pinned."""
        pool = MagicMock()
        pool.model_count = 5
        pool.preload_pinned_models = AsyncMock()

        settings_manager = MagicMock()
        settings_manager._load = MagicMock()
        settings_manager.get_pinned_model_ids = MagicMock(return_value=[])

        global_settings = MagicMock()
        global_settings.model.model_dirs = ["/path/to/models"]
        global_settings.model.model_dir = "/path/to/models"
        global_settings.get_effective_model_dirs = MagicMock(
            return_value=["/path/to/models"]
        )

        originals = _setup_mocks(pool, settings_manager, global_settings)

        mock_server_state = MagicMock()
        mock_server_state.engine_pool = pool
        mock_server_state.settings_manager = settings_manager

        try:
            with patch.object(omlx.server, "_server_state", mock_server_state):
                with patch(
                    "omlx.admin.routes._apply_model_dirs_runtime",
                    new_callable=AsyncMock,
                    return_value=(
                        True,
                        "Re-discovered 5 models from 1 directory",
                        InitialSettingsResult([], []),
                    ),
                ) as mock_apply:
                    success, msg, _ = asyncio.run(admin_routes._reload_models())

                    assert success is True
                    assert "5 models" in msg
                    settings_manager._load.assert_called_once()
                    mock_apply.assert_called_once_with(
                        ["/path/to/models"], writable=False
                    )
                    pool.preload_pinned_models.assert_called_once()
        finally:
            _restore_mocks(originals)

    def test_reload_engine_pool_none(self):
        """Reload fails when engine pool is not initialized."""
        mock_server_state = MagicMock()
        mock_server_state.engine_pool = None

        originals = _setup_mocks(
            engine_pool=None,
            settings_manager=None,
            global_settings=MagicMock(),
        )

        try:
            with patch.object(omlx.server, "_server_state", mock_server_state):
                success, msg, _ = asyncio.run(admin_routes._reload_models())
                assert success is False
                assert "not initialized" in msg
        finally:
            _restore_mocks(originals)

    def test_reload_global_settings_none(self):
        """Reload fails when global settings is not available."""
        pool = MagicMock()

        mock_server_state = MagicMock()
        mock_server_state.engine_pool = pool

        originals = _setup_mocks(
            engine_pool=pool,
            settings_manager=None,
            global_settings=None,
        )

        try:
            with patch.object(omlx.server, "_server_state", mock_server_state):
                success, msg, _ = asyncio.run(admin_routes._reload_models())
                assert success is False
                assert "not initialized" in msg
        finally:
            _restore_mocks(originals)

    def test_reload_apply_dirs_fails(self):
        """Reload propagates error from _apply_model_dirs_runtime."""
        pool = MagicMock()
        pool.preload_pinned_models = AsyncMock()

        settings_manager = MagicMock()
        settings_manager._load = MagicMock()

        global_settings = MagicMock()
        global_settings.model.model_dirs = ["/bad/path"]
        global_settings.model.model_dir = "/bad/path"
        global_settings.get_effective_model_dirs = MagicMock(return_value=["/bad/path"])

        originals = _setup_mocks(pool, settings_manager, global_settings)

        mock_server_state = MagicMock()
        mock_server_state.engine_pool = pool

        try:
            with patch.object(omlx.server, "_server_state", mock_server_state):
                with patch(
                    "omlx.admin.routes._apply_model_dirs_runtime",
                    new_callable=AsyncMock,
                    return_value=(
                        False,
                        "Model directory does not exist: /bad/path",
                        InitialSettingsResult([], []),
                    ),
                ):
                    success, msg, _ = asyncio.run(admin_routes._reload_models())
                    assert success is False
                    assert "does not exist" in msg
                    pool.preload_pinned_models.assert_not_called()
        finally:
            _restore_mocks(originals)

    def test_reload_fallback_to_model_dir(self):
        """When model_dirs is empty, falls back to model_dir."""
        pool = MagicMock()
        pool.preload_pinned_models = AsyncMock()

        settings_manager = MagicMock()
        settings_manager._load = MagicMock()

        global_settings = MagicMock()
        global_settings.model.model_dirs = []
        global_settings.model.model_dir = "/fallback/path"
        global_settings.get_effective_model_dirs = MagicMock(
            return_value=["/fallback/path"]
        )

        originals = _setup_mocks(pool, settings_manager, global_settings)

        mock_server_state = MagicMock()
        mock_server_state.engine_pool = pool

        try:
            with patch.object(omlx.server, "_server_state", mock_server_state):
                with patch(
                    "omlx.admin.routes._apply_model_dirs_runtime",
                    new_callable=AsyncMock,
                    return_value=(
                        True,
                        "Re-discovered 3 models from 1 directory",
                        InitialSettingsResult([], []),
                    ),
                ) as mock_apply:
                    success, msg, _ = asyncio.run(admin_routes._reload_models())
                    assert success is True
                    mock_apply.assert_called_once_with(
                        ["/fallback/path"], writable=False
                    )
        finally:
            _restore_mocks(originals)


class TestApplyModelDirsRuntime:
    """Tests for runtime model directory application."""

    @pytest.mark.parametrize(
        "charges, ceiling", [((6,), 0), ((6, 3), 0), ((6,), 12)]
    )
    def test_reload_during_retirement(self, tmp_path, monkeypatch, charges, ceiling):
        pool = EnginePool()
        state = SimpleNamespace(engine_pool=pool, settings_manager=None)
        monkeypatch.setattr(omlx.server, "_server_state", state)
        for name in ("_hf_downloader", "_ms_downloader", "_oq_manager", "_hf_uploader"):
            monkeypatch.setattr(admin_routes, name, None)
        monkeypatch.setattr(pool, "discover_models", MagicMock())
        monkeypatch.setattr("omlx.engine_pool.mx.get_active_memory", lambda: 0)
        monkeypatch.setattr("omlx.engine_pool.get_phys_footprint", lambda: 0)

        monkeypatch.setattr("omlx.engine_pool._settled_phys_footprint", lambda: 0)
        (tmp_path / "config.json").write_text("{}")

        def admit(key, size):
            entry = EngineEntry(key, str(tmp_path), "llm", "batched", size)
            entry.engine = SimpleNamespace(stop=AsyncMock())
            pool._entries[key] = entry
            pool._current_model_memory += size

        async def load(key, **kwargs):
            admit(key, 10)

        async def exercise():
            detached = asyncio.Event()
            release = asyncio.Event()
            waiting = set()

            async def settle(key):
                waiting.add(key)
                if len(waiting) == len(charges):
                    detached.set()
                await release.wait()

            monkeypatch.setattr(pool, "_metal_sync_clear_cache", settle)
            for index, size in enumerate(charges):
                admit(str(index), size)
            tasks = [
                asyncio.create_task(pool._unload_engine(key))
                for key in pool.get_loaded_model_ids()
            ]
            try:
                await asyncio.wait_for(detached.wait(), timeout=5)
                assert not pool.get_loaded_model_ids()
                ok, _, _ = await admin_routes._apply_model_dirs_runtime([str(tmp_path)])
                assert ok
                before = pool.current_model_memory
                pool._entries["new"] = EngineEntry(
                    "new", str(tmp_path), "llm", "batched", 10
                )
                loader = AsyncMock(side_effect=load)
                monkeypatch.setattr(pool, "_load_engine", loader)
                if ceiling:
                    pool._get_final_ceiling = lambda: ceiling
                    with pytest.raises(InsufficientMemoryError) as refused:
                        await pool.get_engine("new")
                    assert refused.value.current == sum(charges)
                    assert refused.value.required == 10
                    loader.assert_not_awaited()
                else:
                    await pool.get_engine("new")
                during = pool.current_model_memory
            finally:
                release.set()
                await asyncio.gather(*tasks)
            if ceiling:
                assert during == before == sum(charges)
                assert pool.current_model_memory == 0
                await pool.get_engine("new")
                assert pool.current_model_memory == 10
                loader.assert_awaited_once()
                return
            assert (before, during, pool.current_model_memory) == (
                sum(charges),
                sum(charges) + 10,
                10,
            )

        asyncio.run(exercise())

    @pytest.mark.parametrize("condition", ["failed", "loading", "admitted"])
    def test_reload_preserves_owned_entries(self, tmp_path, monkeypatch, condition):
        pool = EnginePool()
        state = MagicMock(engine_pool=pool, settings_manager=None)
        monkeypatch.setattr(omlx.server, "_server_state", state)
        entry = MagicMock(engine=object(), is_loading=False)
        pool._entries["first"] = MagicMock(engine=object(), is_loading=False)
        pool._entries["old"] = entry
        pool._current_model_memory = 8

        async def unload(key):
            if key == "first":
                pool._entries[key].engine = None
                pool._current_model_memory -= 2
                return
            if condition == "failed":
                raise RuntimeError("teardown failed")
            entry.engine = None
            pool._current_model_memory -= 6
            pool._entries["new"] = MagicMock(
                engine=None if condition == "loading" else object(),
                is_loading=condition == "loading",
            )
            if condition == "admitted":
                pool._current_model_memory += 10

        monkeypatch.setattr(pool, "_unload_engine", unload)
        monkeypatch.setattr(pool, "discover_models", MagicMock())
        ok, message, _ = asyncio.run(
            admin_routes._apply_model_dirs_runtime([str(tmp_path)])
        )
        assert not ok
        assert "not rolled back" in message
        assert pool.get_entry("first").engine is None
        pool.discover_models.assert_not_called()
        if condition == "failed":
            assert "Failed to unload old. Completed unloads: 1." in message
            assert pool.get_entry("old") is entry
            assert pool.current_model_memory == 6
        else:
            assert pool.get_entry("new") is not None
            assert pool.current_model_memory == (10 if condition == "admitted" else 0)

    def test_rejects_unreadable_model_dir(self, tmp_path, monkeypatch):
        """Unreadable model dirs should return a user-facing error."""
        model_dir = tmp_path / "models"
        model_dir.mkdir()

        original_iterdir = Path.iterdir

        def fake_iterdir(path):
            if path == model_dir.resolve():
                raise PermissionError("Operation not permitted")
            return original_iterdir(path)

        monkeypatch.setattr(Path, "iterdir", fake_iterdir)

        mock_server_state = MagicMock()
        mock_server_state.engine_pool = MagicMock()
        mock_server_state.settings_manager = None

        with patch.object(omlx.server, "_server_state", mock_server_state):
            success, msg, _ = asyncio.run(
                admin_routes._apply_model_dirs_runtime([str(model_dir)])
            )

        assert success is False
        assert "not readable" in msg
        mock_server_state.engine_pool.discover_models.assert_not_called()

    def test_skips_unreadable_secondary_model_dir(self, tmp_path, monkeypatch):
        """Unreadable secondary dirs should not block applying the primary dir."""
        primary = tmp_path / "primary"
        secondary = tmp_path / "secondary"
        primary.mkdir()
        secondary.mkdir()

        original_iterdir = Path.iterdir

        def fake_iterdir(path):
            if path == secondary.resolve():
                raise PermissionError("Operation not permitted")
            return original_iterdir(path)

        monkeypatch.setattr(Path, "iterdir", fake_iterdir)
        monkeypatch.setattr(admin_routes, "_hf_downloader", None)
        monkeypatch.setattr(admin_routes, "_ms_downloader", None)
        monkeypatch.setattr(admin_routes, "_oq_manager", None)
        monkeypatch.setattr(admin_routes, "_hf_uploader", None)

        pool = MagicMock()
        pool.get_loaded_model_ids.return_value = []
        pool.model_count = 0
        mock_server_state = MagicMock()
        mock_server_state.engine_pool = pool
        mock_server_state.settings_manager = None

        with patch.object(omlx.server, "_server_state", mock_server_state):
            success, msg, _ = asyncio.run(
                admin_routes._apply_model_dirs_runtime(
                    [str(primary), str(secondary)]
                )
            )

        assert success is True
        assert "from 1 directory" in msg
        pool.discover_models.assert_called_once_with([str(primary.resolve())], [])

    @pytest.mark.parametrize("writable", [True, False])
    def test_creates_missing_primary_model_dir(self, tmp_path, monkeypatch, writable):
        """The primary download target should be created if it is missing."""
        primary = tmp_path / "new-primary"

        monkeypatch.setattr(admin_routes, "_hf_downloader", None)
        monkeypatch.setattr(admin_routes, "_ms_downloader", None)
        monkeypatch.setattr(admin_routes, "_oq_manager", None)
        monkeypatch.setattr(admin_routes, "_hf_uploader", None)

        pool = MagicMock()
        pool.get_loaded_model_ids.return_value = []
        pool.model_count = 0
        mock_server_state = MagicMock()
        mock_server_state.engine_pool = pool
        mock_server_state.settings_manager = None

        with patch.object(omlx.server, "_server_state", mock_server_state):
            success, msg, _ = asyncio.run(
                admin_routes._apply_model_dirs_runtime(
                    [str(primary)], writable=writable
                )
            )

        assert success is True
        assert "from 1 directory" in msg
        assert primary.is_dir()
        pool.discover_models.assert_called_once_with([str(primary.resolve())], [])

    def test_rescan_allows_read_only_primary(self, tmp_path, monkeypatch):
        primary = tmp_path / "primary"
        primary.mkdir()

        monkeypatch.setattr(admin_routes, "_hf_downloader", None)
        monkeypatch.setattr(admin_routes, "_ms_downloader", None)
        monkeypatch.setattr(admin_routes, "_oq_manager", None)
        monkeypatch.setattr(admin_routes, "_hf_uploader", None)

        def fail_write_check(*args, **kwargs):
            return f"Model directory is not writable: {args[0]}"

        monkeypatch.setattr(
            "omlx.admin.routes.model_directory_write_error",
            fail_write_check,
        )

        pool = MagicMock()
        pool.get_loaded_model_ids.return_value = []
        pool.model_count = 0
        mock_server_state = MagicMock()
        mock_server_state.engine_pool = pool
        mock_server_state.settings_manager = None

        with patch.object(omlx.server, "_server_state", mock_server_state):
            success, msg, _ = asyncio.run(
                admin_routes._apply_model_dirs_runtime(
                    [str(primary)], writable=False
                )
            )
        assert success is True
        pool.discover_models.assert_called_once_with([str(primary.resolve())], [])

    @pytest.mark.parametrize(
        ("primary", "error"),
        [("locked/models", "Permission denied"), ("link", "Broken symlink")],
    )
    def test_rescan_reports_unavailable_primary(self, tmp_path, primary, error):
        locked = tmp_path / "locked"
        locked.mkdir()
        target = tmp_path / "unmounted"
        (tmp_path / "link").symlink_to(target)
        mock_server_state = MagicMock()

        locked.chmod(0o000)
        try:
            with patch.object(omlx.server, "_server_state", mock_server_state):
                success, msg, _ = asyncio.run(
                    admin_routes._apply_model_dirs_runtime(
                        [str(tmp_path / primary)], writable=False
                    )
                )
        finally:
            locked.chmod(0o700)

        assert success is False
        assert error in msg
        assert not target.exists()
        mock_server_state.engine_pool.discover_models.assert_not_called()


def _reload_client(tmp_path, monkeypatch):
    models = tmp_path / "models"
    model = models / "model-a"
    model.mkdir(parents=True)
    (model / "config.json").write_text(json.dumps({"model_type": "llama"}))
    (model / "generation_config.json").write_text(
        json.dumps({"temperature": 0.6, "top_p": 0.9, "top_k": -1})
    )
    (model / "model.safetensors").write_bytes(b"0" * 1024)

    settings_dir = tmp_path / "settings"
    settings_dir.mkdir()
    manager = ModelSettingsManager(settings_dir)
    pool = EnginePool()

    global_settings = MagicMock()
    global_settings.get_effective_model_dirs.return_value = [str(models)]
    state = MagicMock()
    state.engine_pool = pool
    state.settings_manager = manager
    monkeypatch.setattr(omlx.server, "_server_state", state)
    monkeypatch.setattr(admin_routes, "_get_global_settings", lambda: global_settings)
    monkeypatch.setattr(admin_routes, "_get_engine_pool", lambda: pool)
    monkeypatch.setattr(admin_routes, "_get_settings_manager", lambda: manager)
    for name in ("_hf_downloader", "_ms_downloader", "_oq_manager", "_hf_uploader"):
        monkeypatch.setattr(admin_routes, name, None)

    async def _fake_require_admin():
        return True

    app = FastAPI()
    app.include_router(admin_routes.router)
    app.dependency_overrides[admin_routes.require_admin] = _fake_require_admin
    return TestClient(app), pool, manager


class TestReloadSettingsPersistence:
    def test_reload_reports_initial_settings_that_were_not_saved(
        self, tmp_path, monkeypatch
    ):
        client, pool, manager = _reload_client(tmp_path, monkeypatch)
        manager.settings_file.write_text("{not json")

        response = client.post("/admin/api/reload")

        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert body["settings_pending"] == ["model-a"]
        assert body["settings_error"]
        assert pool.get_model_ids() == ["model-a"]
        assert not manager.has_settings("model-a")


def test_global_settings_reports_initial_settings_pending(monkeypatch):
    gs = MagicMock()
    gs.server.host = "127.0.0.1"
    gs.server.port = 8000
    gs.auth.api_key = "secret"
    gs.auth.skip_api_key_verification = False
    gs.validate.return_value = []
    gs.save.return_value = None
    gs.get_effective_model_dirs.return_value = ["/models"]
    monkeypatch.setattr(admin_routes, "_get_global_settings", lambda: gs)

    async def fake_apply_model_dirs_runtime(effective_dirs, **kwargs):
        return (
            True,
            "Re-discovered 1 models from 1 directory",
            InitialSettingsResult([], ["model-a"], "Permission denied"),
        )

    monkeypatch.setattr(
        admin_routes, "_apply_model_dirs_runtime", fake_apply_model_dirs_runtime
    )
    result = asyncio.run(
        admin_routes.update_global_settings(
            admin_routes.GlobalSettingsRequest(model_dirs=["/models"]), is_admin=True
        )
    )

    assert result["settings_pending"] == ["model-a"]
    assert result["settings_error"] == "Permission denied"
