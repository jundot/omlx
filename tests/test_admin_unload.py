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
from omlx.engine_core import _raise_request_output_error
from omlx.engine_pool import EngineEntry, EnginePool
from omlx.exceptions import RequestAbortedError
from omlx.model_settings import ModelSettings, ModelSettingsManager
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
        "model-a", reason="manual admin unload", keep_cache=None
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
    pool.request_unload.assert_awaited_once_with(
        "model-a", reason="manual unload", keep_cache=None
    )
    pool._unload_engine.assert_not_called()


@pytest.mark.asyncio
async def test_public_unload_passes_keep_cache_to_the_pool():
    entry = MagicMock()
    entry.engine = object()
    entry.is_loading = False
    pool = MagicMock()
    pool.get_entry.return_value = entry
    pool.request_unload = AsyncMock(return_value=True)

    with patch.object(server._server_state, "engine_pool", pool):
        response = await server.unload_model("model-a", keep_cache=True, _=True)

    assert response == {"status": "ok", "model_id": "model-a"}
    pool.request_unload.assert_awaited_once_with(
        "model-a", reason="manual unload", keep_cache=True
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["public", "admin"])
@pytest.mark.parametrize("engine", [None, object()])
async def test_unload_rejects_a_model_that_is_still_loading(route, engine):
    entry = MagicMock()
    entry.engine = engine
    entry.is_loading = True
    pool = MagicMock()
    pool.get_entry.return_value = entry
    pool.request_unload = AsyncMock()

    if route == "public":
        context = patch.object(server._server_state, "engine_pool", pool)
        unload = server.unload_model
        kwargs = {"_": True}
    else:
        context = patch.object(
            admin_routes, "_get_engine_pool", return_value=pool
        )
        unload = admin_routes.unload_model
        kwargs = {"is_admin": True}

    with context, pytest.raises(HTTPException) as exc_info:
        await unload("model-a", **kwargs)

    assert exc_info.value.status_code == 409
    assert exc_info.value.detail == "Model still loading: model-a"
    pool.request_unload.assert_not_awaited()


def test_public_load_and_unload_accept_an_alias(tmp_path):
    state = server.ServerState()
    state.settings_manager = ModelSettingsManager(tmp_path)
    state.settings_manager.set_settings("model-a", ModelSettings(model_alias="org/a"))
    state.engine_pool = EnginePool()
    state.engine_pool._entries["model-a"] = EngineEntry(
        "model-a", "/models/model-a", "llm", "batched", 1024, engine=MagicMock()
    )
    state.engine_pool.request_unload = AsyncMock(return_value=True)

    with patch.object(server, "_server_state", state):
        client = TestClient(server.app)
        loaded = client.post("/v1/models/org/a/load")
        unloaded = client.post("/v1/models/org/a/unload")
        unknown = client.post("/v1/models/other/model-a/unload")

    assert loaded.json()["model_id"] == "model-a"
    assert unloaded.json() == {"status": "ok", "model_id": "model-a"}
    assert unknown.status_code == 404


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
