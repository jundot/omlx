# SPDX-License-Identifier: Apache-2.0
"""Verify the prefill-preflight dry run answers from the guard's own math.

`POST /v1/prefill/preflight` must never raise the guard and never load a
model: it reports whether a prompt of N tokens would be admitted right
now, or that the answer is unknowable (`checked: false`). The endpoint
reuses `Scheduler.preflight_or_raise`, so only the reporting contract is
tested here — the admission math itself is covered by
test_scheduler_prefill_memory_guard.py.
"""

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import omlx.server as srv
from omlx.exceptions import PrefillMemoryExceededError


class _StubScheduler:
    """Stands in for Scheduler.preflight_or_raise."""

    def __init__(self, exc: Exception | None = None):
        self.exc = exc
        self.calls: list[dict] = []

    def preflight_or_raise(self, *, num_prompt_tokens, cached_tokens=0, request_id=None):
        self.calls.append(
            {
                "num_prompt_tokens": num_prompt_tokens,
                "cached_tokens": cached_tokens,
                "request_id": request_id,
            }
        )
        if self.exc is not None:
            raise self.exc


class _StubPool:
    def __init__(self, entries: dict):
        self.entries = entries

    def get_entry(self, model_id: str):
        return self.entries.get(model_id)


def _build_test_app(pool: _StubPool):
    """Build a minimal FastAPI app that re-uses the production handler."""
    app = FastAPI()
    app.add_api_route(
        "/v1/prefill/preflight", srv.prefill_preflight, methods=["POST"]
    )
    app.dependency_overrides[srv.verify_api_key] = lambda: True
    # Test-local state swap; restored by monkeypatch in each test.
    app.state.pool = pool
    return app


@pytest.fixture()
def client_pool(monkeypatch):
    def _make(pool: _StubPool):
        app = _build_test_app(pool)
        monkeypatch.setattr(srv._server_state, "engine_pool", pool, raising=False)
        return TestClient(app)

    return _make


def test_unknown_model_is_404(client_pool):
    client = client_pool(_StubPool({}))
    resp = client.post(
        "/v1/prefill/preflight",
        json={"model": "ghost", "num_prompt_tokens": 10},
    )
    assert resp.status_code == 404


def test_negative_token_counts_are_400(client_pool):
    entry = SimpleNamespace(engine=SimpleNamespace(scheduler=_StubScheduler()))
    client = client_pool(_StubPool({"m": entry}))
    resp = client.post(
        "/v1/prefill/preflight",
        json={"model": "m", "num_prompt_tokens": -1},
    )
    assert resp.status_code == 400


def test_not_resident_model_is_unchecked_not_loaded(client_pool):
    # Asking must never load a model: a cold model's admission math would
    # change the memory picture being asked about.
    entry = SimpleNamespace(engine=None)
    client = client_pool(_StubPool({"m": entry}))
    resp = client.post(
        "/v1/prefill/preflight",
        json={"model": "m", "num_prompt_tokens": 10},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["fits"] is True
    assert body["checked"] is False
    assert body["reason"] == "model-not-loaded"


def test_engine_without_guard_is_unchecked(client_pool):
    entry = SimpleNamespace(engine=SimpleNamespace())  # no scheduler
    client = client_pool(_StubPool({"m": entry}))
    resp = client.post(
        "/v1/prefill/preflight",
        json={"model": "m", "num_prompt_tokens": 10},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["fits"] is True
    assert body["checked"] is False
    assert body["reason"] == "guard-unavailable"


def test_admitted_request_reports_fits_and_forwards_counts(client_pool):
    scheduler = _StubScheduler()
    entry = SimpleNamespace(engine=SimpleNamespace(scheduler=scheduler))
    client = client_pool(_StubPool({"m": entry}))
    resp = client.post(
        "/v1/prefill/preflight",
        json={"model": "m", "num_prompt_tokens": 1234, "cached_tokens": 100},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["fits"] is True
    assert body["checked"] is True
    assert body["num_prompt_tokens"] == 1234
    assert body["cached_tokens"] == 100
    assert scheduler.calls == [
        {
            "num_prompt_tokens": 1234,
            "cached_tokens": 100,
            "request_id": scheduler.calls[0]["request_id"],
        }
    ]


def test_guard_rejection_is_data_with_numbers(client_pool):
    scheduler = _StubScheduler(
        PrefillMemoryExceededError(
            message=(
                "Prefill would require ~29.06 GB peak but limit is 24.52 GB. "
                "Reduce context length."
            ),
            request_id="req-1",
            estimated_bytes=31_234_000_000,
            limit_bytes=26_323_000_000,
        )
    )
    entry = SimpleNamespace(engine=SimpleNamespace(scheduler=scheduler))
    client = client_pool(_StubPool({"m": entry}))
    resp = client.post(
        "/v1/prefill/preflight",
        json={"model": "m", "num_prompt_tokens": 45_000},
    )
    # The dry run answers as data: 200 both ways, no guard exception.
    assert resp.status_code == 200
    body = resp.json()
    assert body["fits"] is False
    assert body["checked"] is True
    assert body["reason"] == "prefill_memory_exceeded"
    assert body["estimated_bytes"] == 31_234_000_000
    assert body["limit_bytes"] == 26_323_000_000


def test_wrapped_engine_scheduler_is_found(client_pool):
    # Engine wrappers keep the real engine one level down (the same lookup
    # BatchedEngine.preflight_chat uses).
    inner = SimpleNamespace(scheduler=_StubScheduler())
    wrapped = SimpleNamespace(_engine=SimpleNamespace(engine=inner))
    entry = SimpleNamespace(engine=wrapped)
    client = client_pool(_StubPool({"m": entry}))
    resp = client.post(
        "/v1/prefill/preflight",
        json={"model": "m", "num_prompt_tokens": 10},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["fits"] is True
    assert body["checked"] is True
