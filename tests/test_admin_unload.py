# SPDX-License-Identifier: Apache-2.0
"""Regression tests for safe admin-triggered model unload."""

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from omlx import server
from omlx.admin import routes as admin_routes
from omlx.engine.batched import BatchedEngine
from omlx.engine_core import _raise_request_output_error
from omlx.engine_pool import EngineEntry, EnginePool
from omlx.model_settings import ModelSettings, ModelSettingsManager
from omlx.settings import GlobalSettings
from omlx.exceptions import RequestAbortedError
from omlx.request import RequestOutput

UNLOAD_ABORT_MESSAGE = "Request aborted because model 'model-a' is being unloaded"


def _unload_abort_error() -> Exception:
    output = RequestOutput(
        request_id="req-1",
        finished=True,
        finish_reason="error",
        error=UNLOAD_ABORT_MESSAGE,
        error_code="model_unloading",
    )
    try:
        _raise_request_output_error(output)
    except Exception as e:
        return e
    raise AssertionError("error output did not raise")


@pytest.mark.asyncio
async def test_active_model_unload_returns_accepted_until_quiescent():
    entry = MagicMock()
    entry.engine = object()
    entry.is_loading = False
    pool = MagicMock()
    pool.get_entry.return_value = entry
    pool.request_unload = AsyncMock(return_value=False)

    with patch.object(admin_routes, "_get_engine_pool", return_value=pool):
        response = await admin_routes.unload_model("model-a", is_admin=True)

    assert response.status_code == 202
    assert json.loads(response.body) == {
        "status": "unloading",
        "model_id": "model-a",
        "message": "Aborting active requests before unloading model-a",
    }
    pool.request_unload.assert_awaited_once_with(
        "model-a", reason="manual admin unload"
    )


@pytest.mark.asyncio
async def test_idle_model_unload_returns_completed():
    entry = MagicMock()
    entry.engine = object()
    entry.is_loading = False
    pool = MagicMock()
    pool.get_entry.return_value = entry
    pool.request_unload = AsyncMock(return_value=True)

    with patch.object(admin_routes, "_get_engine_pool", return_value=pool):
        response = await admin_routes.unload_model("model-a", is_admin=True)

    assert response == {
        "status": "ok",
        "model_id": "model-a",
        "message": "Unloaded model-a",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["manual admin unload", "manual unload"])
async def test_lease_rejected_during_manual_unload_uses_unload_error(reason):
    pool = MagicMock()
    pool.get_abort_requested_reason.return_value = reason
    lease = server._LLMEngineLease(model_id="model-a")

    with (
        patch.object(server._server_state, "engine_pool", pool),
        pytest.raises(HTTPException) as exc_info,
    ):
        await server._raise_if_llm_lease_abort_requested(lease)

    assert exc_info.value.status_code == 409
    assert exc_info.value.detail == (
        "Request aborted because this model is being unloaded."
    )


@pytest.mark.asyncio
async def test_public_unload_of_active_model_aborts_requests_first():
    entry = MagicMock()
    entry.engine = object()
    entry.is_loading = False
    pool = MagicMock()
    pool.get_entry.return_value = entry
    pool.request_unload = AsyncMock(return_value=False)

    with patch.object(server._server_state, "engine_pool", pool):
        response = await server.unload_model("model-a", _=True)

    assert response.status_code == 202
    assert json.loads(response.body) == {
        "status": "unloading",
        "model_id": "model-a",
        "message": "Aborting active requests before unloading model-a",
    }
    pool.request_unload.assert_awaited_once_with("model-a", reason="manual unload")
    pool._unload_engine.assert_not_called()


@pytest.mark.asyncio
async def test_public_unload_rejects_a_model_that_is_still_loading():
    entry = MagicMock()
    entry.engine = object()
    entry.is_loading = True
    pool = MagicMock()
    pool.get_entry.return_value = entry
    pool.request_unload = AsyncMock()

    with (
        patch.object(server._server_state, "engine_pool", pool),
        pytest.raises(HTTPException) as exc_info,
    ):
        await server.unload_model("model-a", _=True)

    assert exc_info.value.status_code == 409
    pool.request_unload.assert_not_awaited()


def test_unload_abort_of_scheduled_request_returns_409():
    app = FastAPI()
    app.add_exception_handler(RequestAbortedError, server.request_aborted_handler)

    @app.post("/v1/chat/completions")
    async def chat():
        raise _unload_abort_error()

    with TestClient(app) as client:
        response = client.post("/v1/chat/completions")

    assert response.status_code == 409
    assert response.json()["error"]["message"] == UNLOAD_ABORT_MESSAGE


@pytest.mark.asyncio
@pytest.mark.parametrize("unload", [True, False], ids=["pending-unload", "disconnect"])
async def test_json_keepalive_drains_generation_before_release(monkeypatch, unload):
    monkeypatch.setattr(server, "_JSON_KEEPALIVE_GRACE_S", 0)
    started = asyncio.Event()
    events = []

    async def generate():
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            events.append("drained")

    async def release(model_id):
        events.append(("released", model_id))

    pool = MagicMock()
    pool.get_abort_requested_reason.return_value = None
    pool.release_engine = release
    lease = server._LLMEngineLease(model_id="base", adapter="tone", pool=pool)
    task = asyncio.create_task(generate())
    await started.wait()
    response = await server._json_response_or_keepalive(None, task, lease=lease)
    body = response.body_iterator
    try:
        if unload:
            pool.get_abort_requested_reason.return_value = "manual unload"
            with pytest.raises(HTTPException) as exc:
                await anext(body)
            assert exc.value.status_code == 409
        else:
            assert await anext(body) == " "
            await body.aclose()
        assert events == ["drained", ("released", "base")]
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_unload_abort_after_json_keepalive_started_keeps_409_body():
    result = asyncio.get_running_loop().create_future()
    stream = server._with_json_keepalive(None, result)
    assert await anext(stream) == " "
    result.set_exception(_unload_abort_error())

    chunks = [chunk async for chunk in stream]
    assert json.loads("".join(chunks)) == {
        "error": {
            "message": UNLOAD_ABORT_MESSAGE,
            "type": "invalid_request_error",
            "param": None,
            "code": None,
        }
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("found", [True, False])
async def test_admin_abort_stops_one_request_or_returns_404(found):
    entry = MagicMock()
    entry.engine.abort_request = AsyncMock(return_value=found)
    pool = MagicMock()
    pool.get_entry.return_value = entry

    with patch.object(admin_routes, "_get_engine_pool", return_value=pool):
        if found:
            response = await admin_routes.abort_model_request(
                "model-a", "req-1", is_admin=True
            )
            assert response["status"] == "ok"
        else:
            with pytest.raises(HTTPException) as exc_info:
                await admin_routes.abort_model_request(
                    "model-a", "req-1", is_admin=True
                )
            assert exc_info.value.status_code == 404

    entry.engine.abort_request.assert_awaited_once_with(
        "req-1",
        reason="Request stopped by the server admin",
        error_code="admin_abort",
    )
    pool.request_unload.assert_not_called()


@pytest.fixture
def adapter_pool(tmp_path, monkeypatch):
    manager = ModelSettingsManager(tmp_path)
    manager.set_settings(
        "base",
        ModelSettings(
            model_alias="short",
            max_context_window=32,
            lora_adapters={"tone": "a"},
        ),
    )
    pool = EnginePool()
    pool._settings_manager = manager
    pool._entries["base"] = EngineEntry(
        model_id="base",
        model_path=str(tmp_path),
        model_type="llm",
        engine_type="batched",
        estimated_size=1024,
        engine=BatchedEngine(model_name="base"),
    )
    pool.get_entry("base").engine._tokenizer = MagicMock()
    settings = GlobalSettings()
    settings.model.model_fallback = True
    state = server.ServerState(
        engine_pool=pool,
        settings_manager=manager,
        global_settings=settings,
        default_model="base",
    )
    monkeypatch.setattr(server, "_server_state", state)
    return pool


@pytest.mark.asyncio
async def test_adapter_lease_uses_physical_id_until_release(adapter_pool):
    lease = server._LLMEngineLease()
    engine = await server.get_engine_for_model("omlx/short:tone", lease=lease)
    entry = adapter_pool.get_entry("base")
    try:
        assert engine is entry.engine
        assert entry.in_use == 1
        assert lease.model_id == "base"
        assert lease.adapter == "tone"
        assert server.get_max_context_window("short:tone") == 32
        adapter_pool._settings_manager.set_settings("base", ModelSettings())
        async with adapter_pool._lock:
            adapter_pool._mark_pending_unload_locked(
                "base", "manual unload", abort_requested=True
            )
        with pytest.raises(HTTPException) as exc:
            await server._raise_if_llm_lease_abort_requested(lease)
        assert exc.value.status_code == 409
    finally:
        with patch.object(adapter_pool, "_unload_engine", new=AsyncMock()):
            await lease.release()
            await lease.release()
    assert entry.in_use == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("requested", ["short:typo", "missing:tone"])
async def test_missing_adapter_does_not_lease_fallback(adapter_pool, requested):
    lease = server._LLMEngineLease()
    with pytest.raises(HTTPException) as exc:
        await server.get_engine_for_model(requested, lease=lease)
    assert exc.value.status_code == 404
    assert adapter_pool.get_entry("base").in_use == 0


@pytest.mark.asyncio
async def test_unsupported_engine_releases_adapter_lease(adapter_pool):
    entry = adapter_pool.get_entry("base")
    entry.engine = MagicMock(spec=server.BaseEngine)
    with pytest.raises(HTTPException) as exc:
        await server.get_engine_for_model("base:tone", lease=server._LLMEngineLease())
    assert exc.value.status_code == 400
    assert entry.in_use == 0


@pytest.mark.asyncio
async def test_fallback_inherits_default_context_limit(adapter_pool):
    lease = server._LLMEngineLease()
    await server.get_engine_for_model("unknown", lease=lease)
    try:
        assert server.get_max_context_window(lease.settings_id("unknown")) == 32
    finally:
        await lease.release()
    assert adapter_pool.get_entry("base").in_use == 0


@pytest.mark.asyncio
async def test_adapter_cannot_run_on_backend_that_overrides_generation(adapter_pool):
    class RemoteEngine(BatchedEngine):
        pass

    entry = adapter_pool.get_entry("base")
    entry.engine = RemoteEngine(model_name="base")
    entry.engine._tokenizer = MagicMock()
    with pytest.raises(HTTPException) as exc:
        await server.get_engine_for_model("base:tone", lease=server._LLMEngineLease())
    assert exc.value.status_code == 400
    assert entry.in_use == 0
