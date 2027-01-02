# SPDX-License-Identifier: Apache-2.0
"""Tests for omlx.server module - sampling parameter resolution and exception handlers."""

import asyncio
import base64
import io
import json
import logging
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from PIL import Image

import omlx.api.body_limit as body_limit
import omlx.server as srv
from omlx.api.anthropic_models import MessagesRequest
from omlx.api.body_limit import RequestBodySizeLimitMiddleware
from omlx.api.markitdown import MARKITDOWN_MODEL_ID
from omlx.api.thinking import extract_thinking
from omlx.api.tool_calling import extract_tool_calls_with_thinking
from omlx.engine.base import GenerationOutput
from omlx.engine.batched import BatchedEngine
from omlx.engine.decision import DecisionEngine
from omlx.engine.vlm import VLMBatchedEngine, _VLMMediaPrompt
from omlx.engine_pool import EngineEntry
from omlx.exceptions import (
    InvalidRequestError,
    ModelNotFoundError,
    ModelUnavailableError,
)
from omlx.mcp.tools import merge_tools
from omlx.mcp.types import MCPTool
from omlx.model_settings import ModelSettings, ModelSettingsManager
from omlx.patches.specprefill import DEFAULT_KEEP_RATE
from omlx.request import TokenLogprob
from omlx.server import (
    EngineType,
    SamplingDefaults,
    ServerState,
    _format_generation_speed_for_log,
    _reject_diffusion_structured_outputs,
    _remove_legacy_ced_ssd_cache_for_server,
    _reset_boundary_snapshots_for_server,
    _resolve_metric_durations,
    app,
    get_engine,
    get_max_context_window,
    get_sampling_params,
)
from omlx.settings import GlobalSettings


def _mock_pool() -> MagicMock:
    # A mock cache dir makes lifespan create MagicMock/ dirs in CWD.
    pool = MagicMock()
    pool._scheduler_config.paged_ssd_cache_dir = None
    return pool


class TestBoundarySnapshotLifecycle:
    def test_reset_helper_uses_engine_pool_cache_dir(self, tmp_path):
        from types import SimpleNamespace

        stale_dir = tmp_path / "_boundary_snapshots" / "stale-session"
        stale_dir.mkdir(parents=True)
        (stale_dir / "old.safetensors").write_text("stale")

        state = ServerState()
        state.engine_pool = SimpleNamespace(
            _scheduler_config=SimpleNamespace(paged_ssd_cache_dir=tmp_path)
        )

        with patch("omlx.server._server_state", state):
            _reset_boundary_snapshots_for_server()

        assert (tmp_path / "_boundary_snapshots").exists()
        assert not stale_dir.exists()

    def test_reset_helper_skips_no_cache(self, tmp_path):
        from types import SimpleNamespace

        stale_dir = tmp_path / "_boundary_snapshots" / "stale-session"
        stale_dir.mkdir(parents=True)
        (stale_dir / "old.safetensors").write_text("stale")

        state = ServerState()
        state.engine_pool = SimpleNamespace(
            _scheduler_config=SimpleNamespace(paged_ssd_cache_dir=None)
        )

        with patch("omlx.server._server_state", state):
            _reset_boundary_snapshots_for_server()

        assert stale_dir.exists()


def test_legacy_ced_ssd_cache_is_removed_and_root_kept(tmp_path):
    root_block = tmp_path / "a" / "root.safetensors"
    legacy_block = tmp_path / "deepseek_v41_ced_v1" / "a" / "ced.safetensors"
    for block in (root_block, legacy_block):
        block.parent.mkdir(parents=True)
        block.write_text("cache")

    state = ServerState()
    state.engine_pool = SimpleNamespace(
        _scheduler_config=SimpleNamespace(paged_ssd_cache_dir=tmp_path)
    )
    with patch("omlx.server._server_state", state):
        _remove_legacy_ced_ssd_cache_for_server()

    assert not (tmp_path / "deepseek_v41_ced_v1").exists()
    assert root_block.exists()


@pytest.mark.asyncio
async def test_text_completion_stream_forwards_transport_request_id():
    from omlx.api.openai_models import CompletionRequest
    from omlx.server import stream_completion

    class Engine:
        tokenizer = None

        def __init__(self):
            self.kwargs = None

        async def stream_generate(self, **kwargs):
            self.kwargs = kwargs
            if False:
                yield None

    engine = Engine()
    request = CompletionRequest(model="model", prompt="hello", stream=True)

    chunks = [
        chunk
        async for chunk in stream_completion(
            engine,
            "hello",
            request,
            prompt_token_ids=[],
            inference_request_id="transport-completion-1",
        )
    ]

    assert chunks == ["data: [DONE]\n\n"]
    assert engine.kwargs["_request_id"] == "transport-completion-1"


@pytest.mark.asyncio
async def test_anthropic_stream_completes_when_engine_yields_nothing():
    class Engine:
        tokenizer = None

        async def stream_chat(self, messages, **kwargs):
            if False:
                yield None

    request = MessagesRequest(
        model="model",
        messages=[{"role": "user", "content": "hello"}],
        max_tokens=8,
    )
    frames = [
        frame async for frame in srv.stream_anthropic_messages(Engine(), [], request)
    ]
    events = [json.loads(frame.split("data: ", 1)[1]) for frame in frames]

    assert [event["type"] for event in events] == [
        "message_start",
        "content_block_start",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    assert events[3]["delta"] == {"stop_reason": "end_turn", "stop_sequence": None}


class _PrefillingChatEngine:
    """Fake chat engine that advances the prefill tracker like the scheduler."""

    tokenizer = None

    def __init__(self, prefill_steps=3, step_s=0.02, queue_s=0.0, phase="prefill"):
        self.prefill_steps = prefill_steps
        self.step_s = step_s
        self.queue_s = queue_s
        self.phase = phase
        self.prefill_started_at = None
        self.kwargs = None
        self.closed = False

    async def stream_chat(self, messages, **kwargs):
        from omlx.engine.base import GenerationOutput
        from omlx.prefill_progress import get_prefill_tracker

        self.kwargs = kwargs
        tracker = get_prefill_tracker()
        request_id = kwargs.get("_request_id", "untracked")
        try:
            await asyncio.sleep(self.queue_s)
            self.prefill_started_at = time.monotonic()
            # 48000-token prompt, 30000 cached: 18000 tokens left to prefill.
            for step in range(1, self.prefill_steps + 1):
                await asyncio.sleep(self.step_s)
                tracker.update(
                    request_id,
                    step * 18000 // (self.prefill_steps + 1),
                    18000,
                    "model",
                    phase=self.phase,
                    extra={
                        "prompt_tokens": 48000,
                        "cached_tokens": 30000,
                        "prefill_started_at": self.prefill_started_at,
                    },
                )
            await asyncio.sleep(self.step_s)
            tracker.remove(request_id)
            yield GenerationOutput(
                text="hi",
                new_text="hi",
                prompt_tokens=48000,
                cached_tokens=30000,
                completion_tokens=1,
                finished=True,
                finish_reason="stop",
            )
        finally:
            self.closed = True


async def _chat_stream_payloads(engine, return_progress):
    from omlx.api.openai_models import ChatCompletionRequest, Message
    from omlx.server import stream_chat_completion

    request = ChatCompletionRequest(
        model="model",
        messages=[Message(role="user", content="hello")],
        stream=True,
        return_progress=return_progress,
    )
    payloads = []
    async for chunk in stream_chat_completion(
        engine, [{"role": "user", "content": "hello"}], request, response_id="cc-1"
    ):
        body = chunk.removeprefix("data: ").strip()
        if body != "[DONE]":
            payloads.append(json.loads(body))
    return payloads


@pytest.mark.asyncio
async def test_chat_stream_prompt_progress_follows_llama_cpp_order(monkeypatch):
    monkeypatch.setattr(srv, "_PROMPT_PROGRESS_POLL_S", 0.005)
    engine = _PrefillingChatEngine()

    payloads = await _chat_stream_payloads(engine, return_progress=True)

    progress_at = [i for i, p in enumerate(payloads) if "prompt_progress" in p]
    first_content = next(
        i for i, p in enumerate(payloads) if p["choices"][0]["delta"].get("content")
    )
    frames = [payloads[i]["prompt_progress"] for i in progress_at]
    assert engine.kwargs["_request_id"]
    assert all(payloads[i]["id"] == "cc-1" for i in progress_at)
    assert progress_at[-1] < first_content
    assert frames[0]["processed"] == frames[0]["cache"] == 30000
    assert {(f["total"], f["cache"]) for f in frames} == {(48000, 30000)}
    assert all(b["processed"] > a["processed"] for a, b in zip(frames, frames[1:]))
    assert frames[-1]["processed"] == 48000


@pytest.mark.asyncio
async def test_chat_stream_prompt_progress_time_excludes_queue_wait(monkeypatch):
    monkeypatch.setattr(srv, "_PROMPT_PROGRESS_POLL_S", 0.005)
    engine = _PrefillingChatEngine(queue_s=0.1)

    payloads = await _chat_stream_payloads(engine, return_progress=True)

    since_prefill_ms = (time.monotonic() - engine.prefill_started_at) * 1000
    frames = [p["prompt_progress"] for p in payloads if "prompt_progress" in p]
    assert frames[-1]["processed"] == 48000
    assert all(f["time_ms"] <= since_prefill_ms for f in frames)


@pytest.mark.asyncio
async def test_chat_stream_prompt_progress_skips_specprefill_phases(monkeypatch):
    monkeypatch.setattr(srv, "_PROMPT_PROGRESS_POLL_S", 0.005)
    engine = _PrefillingChatEngine(phase="specprefill_scoring")

    payloads = await _chat_stream_payloads(engine, return_progress=True)

    frames = [p["prompt_progress"] for p in payloads if "prompt_progress" in p]
    assert [f["processed"] for f in frames] == [30000, 48000]


@pytest.mark.asyncio
async def test_chat_stream_without_return_progress_is_unchanged(monkeypatch):
    monkeypatch.setattr(srv, "_PROMPT_PROGRESS_POLL_S", 0.005)
    engine = _PrefillingChatEngine()

    payloads = await _chat_stream_payloads(engine, return_progress=False)

    assert not any("prompt_progress" in p for p in payloads)
    assert "_request_id" not in engine.kwargs


@pytest.mark.asyncio
async def test_chat_stream_prompt_progress_cancel_closes_engine_stream():
    from omlx.api.openai_models import ChatCompletionRequest, Message
    from omlx.server import stream_chat_completion

    engine = _PrefillingChatEngine(prefill_steps=1, step_s=10.0)
    request = ChatCompletionRequest(
        model="model",
        messages=[Message(role="user", content="hello")],
        stream=True,
        return_progress=True,
    )
    stream = stream_chat_completion(
        engine, [{"role": "user", "content": "hello"}], request, response_id="cc-1"
    )
    assert '"role":"assistant"' in await stream.__anext__()

    pending = asyncio.ensure_future(stream.__anext__())
    await asyncio.sleep(0.05)
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending

    assert engine.closed


@pytest.mark.asyncio
async def test_completion_stream_prompt_progress_without_tracker_entry():
    from omlx.api.openai_models import CompletionRequest
    from omlx.engine.base import GenerationOutput
    from omlx.server import stream_completion

    class Engine:
        tokenizer = None

        def __init__(self):
            self.kwargs = None

        async def stream_generate(self, **kwargs):
            self.kwargs = kwargs
            yield GenerationOutput(
                text="hi",
                new_text="hi",
                prompt_tokens=900,
                cached_tokens=512,
                completion_tokens=1,
                finished=True,
                finish_reason="stop",
            )

    engine = Engine()
    request = CompletionRequest(
        model="model", prompt="hello", stream=True, return_progress=True
    )

    chunks = [
        json.loads(chunk.removeprefix("data: "))
        async for chunk in stream_completion(
            engine,
            "hello",
            request,
            prompt_token_ids=[],
            response_id="cmpl-1",
            inference_request_id="transport-completion-1",
        )
        if chunk.strip() != "data: [DONE]"
    ]

    # A prefill too short to reach the tracker still reports 0% and 100%.
    assert engine.kwargs["_request_id"] == "transport-completion-1"
    assert [c["prompt_progress"]["processed"] for c in chunks[:2]] == [512, 900]
    assert chunks[0]["object"] == "text_completion"
    assert chunks[0]["choices"][0]["text"] == ""
    assert chunks[2]["choices"][0]["text"] == "hi"


class TestDiffusionStructuredOutputGuard:
    class _DiffusionEngine:
        is_diffusion_model = True

    def test_allows_plain_text_response_format(self):
        _reject_diffusion_structured_outputs(
            self._DiffusionEngine(),
            response_format={"type": "text"},
        )

    def test_allows_json_response_format_degrades_to_prompt(self):
        # response_format degrades to prompt-injected JSON (with the
        # #1241 Warning header) instead of being rejected — the same
        # fallback used when xgrammar is not installed.
        _reject_diffusion_structured_outputs(
            self._DiffusionEngine(),
            response_format={"type": "json_object"},
        )

    def test_rejects_structured_outputs(self):
        with pytest.raises(InvalidRequestError, match="structured_outputs"):
            _reject_diffusion_structured_outputs(
                self._DiffusionEngine(),
                structured_outputs={"json_schema": {"type": "object"}},
            )

    def test_rejects_guided_grammar(self):
        with pytest.raises(InvalidRequestError, match="guided grammar"):
            _reject_diffusion_structured_outputs(
                self._DiffusionEngine(),
                guided_grammar='root ::= "ok"',
            )


class TestGenerationSpeedLog:
    def test_formats_plain_generation_speed(self):
        assert (
            _format_generation_speed_for_log(object(), 12.345, is_diffusion=False)
            == "12.3 tok/s"
        )

    def test_formats_diffusion_native_stats(self):
        from types import SimpleNamespace

        output = SimpleNamespace(
            generation_tps=25.37,
            diffusion_canvas_tps=25.37,
            prompt_tps=2293.3,
            diffusion_work_tps=1179.8,
            diffusion_denoising_steps=93,
        )

        text = _format_generation_speed_for_log(output, 18.716, is_diffusion=True)

        assert text == (
            "18.7 tok/s e2e, output=25.4 tok/s, canvas=25.4 tok/s, "
            "prompt=2293.3 tok/s, work=1179.8 tok/s, steps=93"
        )

    def test_formats_diffusion_canvas_speed_for_early_eos(self):
        from types import SimpleNamespace

        output = SimpleNamespace(
            generation_tps=19.2,
            diffusion_canvas_tps=24.6,
            prompt_tps=2293.7,
            diffusion_work_tps=1179.8,
            diffusion_denoising_steps=96,
        )

        text = _format_generation_speed_for_log(output, 14.3, is_diffusion=True)

        assert text == (
            "14.3 tok/s e2e, output=19.2 tok/s, canvas=24.6 tok/s, "
            "prompt=2293.7 tok/s, work=1179.8 tok/s, steps=96"
        )

    def test_resolves_diffusion_native_durations(self):
        from types import SimpleNamespace

        output = SimpleNamespace(
            prompt_tokens=16384,
            completion_tokens=512,
            prompt_tps=2048.0,
            generation_tps=32.0,
        )

        prefill, generation = _resolve_metric_durations(
            output,
            is_diffusion=True,
            prefill_duration=99.0,
            generation_duration=99.0,
        )

        assert prefill == 8.0
        assert generation == 16.0


class TestGetSamplingParams:
    """Tests for get_sampling_params function."""

    @pytest.fixture(autouse=True)
    def setup_server_state(self):
        """Set up a clean server state for each test."""
        state = ServerState()
        with patch("omlx.server._server_state", state):
            self._state = state
            yield

    def test_returns_10_tuple(self):
        """Test that get_sampling_params returns a 10-tuple."""
        result = get_sampling_params(None, None)
        assert isinstance(result, tuple)
        assert len(result) == 10

    def test_models_status_reports_ocr_default_and_profile_override(self, tmp_path):
        pool = srv.EnginePool()
        pool._entries["glm-ocr"] = EngineEntry(
            model_id="glm-ocr",
            model_path=str(tmp_path / "glm-ocr"),
            model_type="vlm",
            engine_type="vlm",
            estimated_size=0,
            config_model_type="glm_ocr",
        )
        manager = ModelSettingsManager(tmp_path)
        pool.apply_settings_overrides(manager)
        manager.save_profile(
            model_id="glm-ocr",
            name="short",
            display_name="Short",
            description=None,
            settings={"max_tokens": 1024},
            expose_as_model=True,
        )
        self._state.engine_pool = pool
        self._state.settings_manager = manager

        response = TestClient(app).get("/v1/models/status")

        assert response.status_code == 200
        limits = {
            model["id"]: model["max_tokens"] for model in response.json()["models"]
        }
        assert limits == {"glm-ocr": 4096, "glm-ocr:short": 1024}

    def test_defaults(self):
        """Test default values with no request or model params."""
        (
            temp,
            top_p,
            top_k,
            rep_penalty,
            min_p,
            presence_penalty,
            frequency_penalty,
            max_tokens,
            xtc_prob,
            xtc_thresh,
        ) = get_sampling_params(None, None)
        assert temp == 1.0
        assert top_p == 0.95
        assert top_k == 0
        assert rep_penalty == 1.0
        assert min_p == 0.0
        assert presence_penalty == 0.0
        assert frequency_penalty == 0.0
        assert max_tokens == 32768

    def test_request_overrides(self):
        """Test request params override global defaults."""
        (
            temp,
            top_p,
            top_k,
            rep_penalty,
            min_p,
            presence_penalty,
            frequency_penalty,
            max_tokens,
            xtc_prob,
            xtc_thresh,
        ) = get_sampling_params(
            0.5,
            0.8,
            req_top_k=40,
            req_repetition_penalty=1.15,
            req_min_p=0.1,
            req_presence_penalty=0.5,
            req_frequency_penalty=0.3,
            req_max_tokens=1024,
        )
        assert temp == 0.5
        assert top_p == 0.8
        assert top_k == 40
        assert rep_penalty == 1.15
        assert min_p == 0.1
        assert presence_penalty == 0.5
        assert frequency_penalty == 0.3
        assert max_tokens == 1024

    def test_xtc_defaults_when_none(self):
        """Test XTC params default when not specified."""
        *_, xtc_prob, xtc_thresh = get_sampling_params(None, None)
        assert xtc_prob == 0.0
        assert xtc_thresh == 0.1

    def test_xtc_request_passthrough(self):
        """Test XTC params pass through from request values."""
        *_, xtc_prob, xtc_thresh = get_sampling_params(
            None,
            None,
            req_xtc_probability=0.5,
            req_xtc_threshold=0.1,
        )
        assert xtc_prob == 0.5
        assert xtc_thresh == 0.1

    def test_xtc_partial_override(self):
        """Test setting only xtc_probability uses safe default threshold."""
        *_, xtc_prob, xtc_thresh = get_sampling_params(
            None,
            None,
            req_xtc_probability=0.3,
        )
        assert xtc_prob == 0.3
        assert xtc_thresh == 0.1

    def test_model_settings_override(self):
        """Test model settings override global defaults."""
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ModelSettingsManager(Path(tmpdir))
            settings = ModelSettings(
                temperature=0.3,
                top_k=50,
                repetition_penalty=1.2,
                min_p=0.05,
                presence_penalty=0.3,
                max_tokens=2048,
            )
            manager.set_settings("test-model", settings)
            self._state.settings_manager = manager

            (
                temp,
                top_p,
                top_k,
                rep_penalty,
                min_p,
                presence_penalty,
                frequency_penalty,
                max_tokens,
                xtc_prob,
                xtc_thresh,
            ) = get_sampling_params(None, None, "test-model")
            assert temp == 0.3
            assert top_p == 0.95  # falls back to global
            assert top_k == 50
            assert rep_penalty == 1.2
            assert min_p == 0.05
            assert presence_penalty == 0.3
            assert frequency_penalty == 0.0
            assert max_tokens == 2048

    def test_request_over_model(self):
        """Test request params take priority over model settings."""
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ModelSettingsManager(Path(tmpdir))
            settings = ModelSettings(
                temperature=0.3,
                top_k=50,
                repetition_penalty=1.2,
                min_p=0.05,
                max_tokens=2048,
            )
            manager.set_settings("test-model", settings)
            self._state.settings_manager = manager

            (
                temp,
                top_p,
                top_k,
                rep_penalty,
                min_p,
                presence_penalty,
                frequency_penalty,
                max_tokens,
                xtc_prob,
                xtc_thresh,
            ) = get_sampling_params(
                0.7,
                None,
                "test-model",
                req_top_k=10,
                req_repetition_penalty=1.05,
                req_min_p=0.1,
                req_max_tokens=4096,
            )
            assert temp == 0.7  # request wins
            assert top_k == 10  # request wins over model
            assert rep_penalty == 1.05  # request wins over model
            assert min_p == 0.1  # request wins over model
            assert max_tokens == 4096  # request wins over model

    def test_model_repetition_penalty(self):
        """Test model-level repetition_penalty overrides global."""
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ModelSettingsManager(Path(tmpdir))
            settings = ModelSettings(repetition_penalty=1.5)
            manager.set_settings("test-model", settings)
            self._state.settings_manager = manager

            _, _, _, rep_penalty, _, _, _, _, _, _ = get_sampling_params(
                None, None, "test-model"
            )
            assert rep_penalty == 1.5

    def test_global_repetition_penalty(self):
        """Test global repetition_penalty is used when no model override."""
        self._state.sampling = SamplingDefaults(repetition_penalty=1.3)

        _, _, _, rep_penalty, _, _, _, _, _, _ = get_sampling_params(None, None)
        assert rep_penalty == 1.3

    def test_force_sampling(self):
        """Test force_sampling ignores sampling params but honors max_tokens."""
        self._state.sampling = SamplingDefaults(
            temperature=0.5, top_p=0.8, max_tokens=4096, force_sampling=True
        )

        temp, top_p, _, _, _, _, _, max_tokens, _, _ = get_sampling_params(
            0.9, 0.99, req_max_tokens=8192
        )
        assert temp == 0.5  # forced, not request
        assert top_p == 0.8  # forced, not request
        assert max_tokens == 8192  # output cap, not forced sampling

    def test_force_sampling_request_max_tokens_overrides_model(self):
        """Test request max_tokens wins over model settings in force mode."""
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ModelSettingsManager(Path(tmpdir))
            settings = ModelSettings(max_tokens=8192, force_sampling=True)
            manager.set_settings("test-model", settings)
            self._state.settings_manager = manager

            _, _, _, _, _, _, _, max_tokens, _, _ = get_sampling_params(
                None, None, "test-model", req_max_tokens=1024
            )
            assert max_tokens == 1024  # request cap wins even in force mode

    def test_force_sampling_without_request_uses_model_max_tokens(self):
        """Test force_sampling falls back to model max_tokens when request omits it."""
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ModelSettingsManager(Path(tmpdir))
            settings = ModelSettings(max_tokens=8192, force_sampling=True)
            manager.set_settings("test-model", settings)
            self._state.settings_manager = manager

            _, _, _, _, _, _, _, max_tokens, _, _ = get_sampling_params(
                None, None, "test-model"
            )
            assert max_tokens == 8192  # model setting wins when request omits cap

    def test_max_tokens_no_request_uses_model_settings(self):
        """Test that model max_tokens is used when request doesn't specify it."""
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ModelSettingsManager(Path(tmpdir))
            settings = ModelSettings(max_tokens=8192)
            manager.set_settings("test-model", settings)
            self._state.settings_manager = manager
            self._state.sampling = SamplingDefaults(max_tokens=4096)

            _, _, _, _, _, _, _, max_tokens, _, _ = get_sampling_params(
                None, None, "test-model"
            )
            assert max_tokens == 8192  # model setting, not global 4096

    @pytest.mark.parametrize("adapters", [None, [None, "y"]])
    def test_profile_requests_name_their_adapter_on_a_switching_engine(
        self, tmp_path, adapters
    ):
        manager = ModelSettingsManager(tmp_path)
        manager.save_profile(
            "model-a", "p", "p", None, {"lora_adapter": "y"}, expose_as_model=True
        )
        self._state.settings_manager = manager
        engine = SimpleNamespace(lora_adapters=adapters, specprefill_draft_path=None)

        profile = srv._profile_kwargs(engine, "model-a:p", "model-a")
        assert profile == ({"adapter": "y"} if adapters else {})
        assert srv._profile_kwargs(engine, "model-a", "model-a") == {}


class TestExceptionHandlers:
    """Tests for global exception handlers that log API errors."""

    @pytest.fixture
    def client(self):
        """Create a test client for the FastAPI app."""
        from omlx.server import _server_state

        original_key = _server_state.api_key
        original_settings = _server_state.global_settings
        _server_state.api_key = None
        _server_state.global_settings = None
        try:
            yield TestClient(app, raise_server_exceptions=False)
        finally:
            _server_state.api_key = original_key
            _server_state.global_settings = original_settings

    def test_http_exception_logged(self, client, caplog):
        """Test that HTTPException responses are logged."""
        # /v1/models requires startup, so a 404 on a non-existent route works
        response = client.get("/v1/nonexistent-endpoint")
        assert response.status_code == 404

    def test_validation_error_logged(self, client, caplog):
        """Test that request validation errors (422) are logged."""
        # POST to /v1/chat/completions with invalid body triggers validation
        response = client.post(
            "/v1/chat/completions",
            json={"invalid_field": "bad"},
        )
        # Should be 422 (validation error) or 500 (server not initialized)
        assert response.status_code in (422, 500)

    def test_exception_handler_returns_json(self, client):
        """Test that exception handlers return proper JSON responses."""
        response = client.get("/v1/nonexistent-endpoint")
        assert response.status_code == 404
        assert response.json()["error"]["type"] == "not_found_error"

    def test_metal_compiler_daemon_failure_returns_503(self):
        test_app = FastAPI()
        test_app.add_exception_handler(Exception, srv.unhandled_exception_handler)

        @test_app.get("/v1/chat/completions")
        def raise_dead_compiler():
            raise RuntimeError("Unable to reach MTLCompilerService: Broken pipe")

        response = TestClient(test_app, raise_server_exceptions=False).get(
            "/v1/chat/completions"
        )
        assert response.status_code == 503
        assert "restart" in response.json()["error"]["message"]

    def test_api_validation_error_openai_format(self, client):
        """Test that /v1/* validation errors use OpenAI-compatible format."""
        response = client.post(
            "/v1/chat/completions",
            json={"invalid_field": "bad"},
        )
        # 422 validation or 500 if server not init - both should have error key
        data = response.json()
        assert "error" in data
        assert "message" in data["error"]
        assert "type" in data["error"]
        assert "param" in data["error"]

    def test_non_api_route_detail_format(self, client):
        """Test that non-/v1/ routes keep the traditional detail format."""
        response = client.get("/nonexistent-page")
        assert response.status_code == 404
        data = response.json()
        assert "detail" in data

    @pytest.mark.parametrize(
        ("path", "body", "param"),
        [
            (
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": "hi \ud83d"}]},
                "messages[0].content",
            ),
            ("/v1/completions", {"prompt": "hi \ud83d"}, "prompt"),
            (
                "/v1/messages",
                {
                    "max_tokens": 8,
                    "messages": [{"role": "user", "content": "hi \ud83d"}],
                },
                "messages[0].content",
            ),
            (
                "/v1/messages/count_tokens",
                {"messages": [{"role": "user", "content": "hi \ud83d"}]},
                "messages[0].content",
            ),
            ("/v1/responses", {"input": "hi \ud83d"}, "input"),
            ("/tokenize", {"prompt": "hi \ud83d"}, "prompt"),
        ],
    )
    def test_lone_surrogate_returns_400(self, client, path, body, param):
        response = client.post(
            path,
            content=json.dumps({"model": "m", **body}),
            headers={"content-type": "application/json"},
        )
        assert response.status_code == 400
        body = response.json()
        assert body["error"]["param"] == param
        assert ("type" in body) == path.startswith("/v1/messages")

    def test_anthropic_method_not_allowed(self, client):
        response = client.get("/v1/messages")
        assert response.status_code == 405
        assert response.headers["allow"] == "POST"
        assert response.json()["type"] == "error"

    @pytest.mark.parametrize(
        "part",
        [
            {"type": "input_file", "file_id": "file-1"},
            {"type": "file", "file": {"filename": "a.pdf", "file_data": "aGVsbG8="}},
            {"type": "input_image", "file_id": "file-1"},
            {"type": "input_image"},
        ],
    )
    def test_responses_file_part_returns_400(self, client, part):
        text = {"type": "input_text", "text": "summarise this"}
        response = client.post(
            "/v1/responses",
            json={"model": "m", "input": [{"role": "user", "content": [text, part]}]},
        )
        assert response.status_code == 400
        assert response.json()["error"]["param"] == "input[0].content[1]"

    @pytest.mark.parametrize(
        ("exc", "status", "code"),
        [
            (srv.SchedulerQueueFullError(current_depth=32, max_depth=32), 503, None),
            (srv.DistributedInferenceError("rank 1 is down"), 503, None),
            (srv.DecodeMemoryExceededError("refused"), 503, "decode_memory_exceeded"),
            (RuntimeError("boom"), 500, None),
            (srv._ToolCallGenerationError({"message": "m", "code": "bad"}), 500, "bad"),
        ],
    )
    def test_anthropic_server_errors(self, client, monkeypatch, exc, status, code):
        monkeypatch.setattr(srv, "get_engine_for_model", AsyncMock(side_effect=exc))
        response = client.post(
            "/v1/messages",
            json={
                "model": "m",
                "max_tokens": 8,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert response.status_code == status
        body = response.json()
        assert body["type"] == "error"
        assert body["error"]["type"] == "api_error"
        assert body["error"]["code"] == code

    def test_non_api_validation_error_with_value_error_ctx_returns_422(self):
        """A ValueError-raising validator on a non-/v1/ route must 422, not 500.

        Pydantic v2 stashes the raw exception in ``ctx``, which ``JSONResponse``
        cannot serialize, so the admin handler used to die building the body
        ("Object of type ValueError is not JSON serializable") and the client
        saw a 500 with no detail.
        """
        import json

        from fastapi.exceptions import RequestValidationError
        from pydantic import BaseModel, ValidationError, field_validator

        from omlx.server import validation_exception_handler

        class _ExternalApiLike(BaseModel):
            base_url: str

            @field_validator("base_url")
            @classmethod
            def _validate_base_url(cls, v: str) -> str:
                if not v.startswith(("http://", "https://")):
                    raise ValueError("base_url must start with http:// or https://")
                return v

        with pytest.raises(ValidationError) as exc_info:
            _ExternalApiLike(base_url="ftp://x")
        errors = exc_info.value.errors()
        assert isinstance(errors[0].get("ctx", {}).get("error"), ValueError)

        request = SimpleNamespace(
            method="PUT",
            url=SimpleNamespace(path="/admin/api/models/x/settings"),
        )
        response = asyncio.run(
            validation_exception_handler(request, RequestValidationError(errors))
        )
        assert response.status_code == 422
        body = json.loads(response.body.decode())
        assert body["detail"][0]["loc"][-1] == "base_url"


class TestModelFallback:
    """Tests for model fallback to default when requested model not found."""

    @pytest.fixture(autouse=True)
    def setup_server_state(self):
        """Set up a clean server state for each test."""
        state = ServerState()
        with patch("omlx.server._server_state", state):
            self._state = state
            yield

    def _setup_pool(self, found_model=None):
        """Create a mock engine pool."""
        pool = MagicMock()
        pool.resolve_model_id.side_effect = lambda mid, _sm: mid

        if found_model:
            mock_engine = MagicMock()

            async def mock_get_engine(model_id):
                if model_id == found_model:
                    return mock_engine
                raise ModelNotFoundError(model_id, [found_model])

            pool.get_engine = AsyncMock(side_effect=mock_get_engine)
        else:
            pool.get_engine = AsyncMock(side_effect=ModelNotFoundError("unknown", []))

        self._state.engine_pool = pool
        return pool

    @pytest.mark.asyncio
    async def test_fallback_disabled_returns_404(self):
        """When model_fallback is off, unknown model returns 404."""
        self._state.global_settings = GlobalSettings()
        self._state.global_settings.model.model_fallback = False
        self._state.default_model = "default-model"
        self._setup_pool(found_model="default-model")

        with pytest.raises(HTTPException) as exc_info:
            await get_engine("unknown-model", EngineType.LLM)
        assert exc_info.value.status_code == 404

    @pytest.mark.asyncio
    async def test_fallback_enabled_returns_default(self):
        """When model_fallback is on, unknown model falls back to default."""
        self._state.global_settings = GlobalSettings()
        self._state.global_settings.model.model_fallback = True
        self._state.default_model = "default-model"
        self._setup_pool(found_model="default-model")

        engine = await get_engine("unknown-model", EngineType.LLM)
        assert engine is not None

    @pytest.mark.asyncio
    async def test_fallback_enabled_no_default_returns_404(self):
        """When model_fallback is on but no default model, returns 404."""
        self._state.global_settings = GlobalSettings()
        self._state.global_settings.model.model_fallback = True
        self._state.default_model = None
        self._setup_pool()

        with pytest.raises(HTTPException) as exc_info:
            await get_engine("unknown-model", EngineType.LLM)
        assert exc_info.value.status_code == 404

    @pytest.mark.asyncio
    async def test_fallback_not_applied_to_embedding(self):
        """Fallback should not apply to embedding engine type."""
        self._state.global_settings = GlobalSettings()
        self._state.global_settings.model.model_fallback = True
        self._state.default_model = "default-model"
        self._setup_pool(found_model="default-model")

        with pytest.raises(HTTPException) as exc_info:
            await get_engine("unknown-model", EngineType.EMBEDDING)
        assert exc_info.value.status_code == 404

    @pytest.mark.asyncio
    async def test_model_unavailable_returns_409(self):
        """Cached model load failures return 409 instead of an unhandled 500."""
        self._state.global_settings = GlobalSettings()
        self._state.global_settings.model.model_fallback = False
        self._state.default_model = "default-model"

        pool = MagicMock()
        pool.resolve_model_id.side_effect = lambda mid, _sm: mid
        pool.get_engine = AsyncMock(
            side_effect=ModelUnavailableError("broken-model", "cached failure")
        )
        self._state.engine_pool = pool

        with pytest.raises(HTTPException) as exc_info:
            await get_engine("broken-model", EngineType.LLM)

        assert exc_info.value.status_code == 409


class TestGetEngineLLMTypeValidation:
    """LLM endpoints must reject non-LLM engines with a clean 400 (#507).

    Issue #507: POST /v1/chat/completions against an STT/TTS/STS/Embedding
    model was producing an unhandled 500 with `'STTEngine' object has no
    attribute 'model_type'` because `get_engine(..., EngineType.LLM)` never
    validated that the resolved engine was actually an LLM. The fix adds an
    isinstance check mirroring the one already in place for EMBEDDING and
    RERANKER.
    """

    @pytest.fixture(autouse=True)
    def setup_server_state(self):
        state = ServerState()
        with patch("omlx.server._server_state", state):
            self._state = state
            yield

    def _pool_returning(self, engine):
        pool = MagicMock()
        pool.resolve_model_id.side_effect = lambda mid, _sm: mid
        pool.get_engine = AsyncMock(return_value=engine)
        self._state.engine_pool = pool
        return pool

    @pytest.mark.asyncio
    async def test_llm_rejects_stt_engine(self):
        """Requesting an STT model on an LLM endpoint returns HTTP 400, not 500."""
        from omlx.engine.stt import STTEngine

        stt = MagicMock(spec=STTEngine)
        self._pool_returning(stt)

        with pytest.raises(HTTPException) as exc_info:
            await get_engine("whisper-large-v3-turbo", EngineType.LLM)
        assert exc_info.value.status_code == 400
        detail = str(exc_info.value.detail).lower()
        assert (
            "not an llm" in detail or "not a chat" in detail or "not a text" in detail
        )

    @pytest.mark.asyncio
    async def test_llm_rejects_tts_engine(self):
        """Requesting a TTS model on an LLM endpoint returns HTTP 400."""
        from omlx.engine.tts import TTSEngine

        tts = MagicMock(spec=TTSEngine)
        self._pool_returning(tts)

        with pytest.raises(HTTPException) as exc_info:
            await get_engine("qwen3-tts", EngineType.LLM)
        assert exc_info.value.status_code == 400

    @pytest.mark.asyncio
    async def test_llm_rejects_sts_engine(self):
        """Requesting an STS model on an LLM endpoint returns HTTP 400."""
        from omlx.engine.sts import STSEngine

        sts = MagicMock(spec=STSEngine)
        self._pool_returning(sts)

        with pytest.raises(HTTPException) as exc_info:
            await get_engine("deepfilternet", EngineType.LLM)
        assert exc_info.value.status_code == 400

    @pytest.mark.asyncio
    async def test_llm_rejects_embedding_engine(self):
        """Requesting an embedding model on an LLM endpoint returns HTTP 400."""
        from omlx.engine.embedding import EmbeddingEngine

        emb = MagicMock(spec=EmbeddingEngine)
        self._pool_returning(emb)

        with pytest.raises(HTTPException) as exc_info:
            await get_engine("bge-small", EngineType.LLM)
        assert exc_info.value.status_code == 400

    @pytest.mark.asyncio
    async def test_llm_rejects_reranker_engine(self):
        """Requesting a reranker model on an LLM endpoint returns HTTP 400."""
        from omlx.engine.reranker import RerankerEngine

        rr = MagicMock(spec=RerankerEngine)
        self._pool_returning(rr)

        with pytest.raises(HTTPException) as exc_info:
            await get_engine("jina-reranker", EngineType.LLM)
        assert exc_info.value.status_code == 400

    @pytest.mark.asyncio
    async def test_llm_rejects_decision_engine_with_endpoint_hint(self):
        self._pool_returning(MagicMock(spec=DecisionEngine))

        with pytest.raises(HTTPException) as exc_info:
            await get_engine("clef-flash-4bit", EngineType.LLM)
        assert exc_info.value.status_code == 400
        assert "/v1/systemone" in str(exc_info.value.detail)

    @pytest.mark.asyncio
    async def test_llm_accepts_llm_engine(self):
        """A genuine LLM engine passes validation and is returned as-is."""
        from omlx.engine.base import BaseEngine

        llm = MagicMock(spec=BaseEngine)
        self._pool_returning(llm)

        engine = await get_engine("llama-3", EngineType.LLM)
        assert engine is llm


class TestGetMaxContextWindow:
    """Tests for get_max_context_window precedence rule (#1308).

    Resolution order:
        1. Explicit per-model setting (admin / settings.json).
        2. Context length discovered from the model's config.json at
           startup (EngineEntry.model_context_length).
        3. Global SamplingDefaults.max_context_window (32K).
    """

    @pytest.fixture(autouse=True)
    def setup_server_state(self):
        state = ServerState()
        with patch("omlx.server._server_state", state):
            self._state = state
            yield

    @staticmethod
    def _entry(model_id: str, ctx_length: int | None) -> EngineEntry:
        return EngineEntry(
            model_id=model_id,
            model_path=f"/fake/{model_id}",
            model_type="llm",
            engine_type="batched",
            estimated_size=0,
            model_context_length=ctx_length,
        )

    def _mount_pool(self, entries: dict):
        pool = MagicMock()
        pool.resolve_model_id.side_effect = lambda mid, _sm: mid
        pool.get_entry.side_effect = lambda mid: entries.get(mid)
        self._state.engine_pool = pool

    def _mount_settings(self, overrides: dict):
        """Mount a settings_manager that returns the given per-model overrides."""
        manager = MagicMock()
        manager.get_settings.side_effect = lambda mid: overrides.get(mid)
        manager.get_settings_for_request.side_effect = (
            lambda mid, resolved_model_id=None: overrides.get(resolved_model_id or mid)
        )
        self._state.settings_manager = manager

    def test_global_default_when_nothing_discovered(self):
        """No model context, no per-model override → global default.

        Fallback default kept at 32768 so existing ``settings.json``
        files carrying the historical default keep working unchanged.
        Operators who want a real server-wide cap set
        ``max_context_window_policy`` instead — see TestPolicyCap below.
        """
        self._mount_pool({"llama-3": self._entry("llama-3", None)})
        assert get_max_context_window("llama-3") == 32768

    def test_discovered_context_returned_when_no_override(self):
        """Model config declares 262144 → /v1/models reports 262144, not 32K (#1308)."""
        self._mount_pool({"qwen3-coder": self._entry("qwen3-coder", 262144)})
        assert get_max_context_window("qwen3-coder") == 262144

    def test_per_model_override_wins_over_discovery(self):
        """Admin set 16384 → that wins over the model's declared 262144."""
        self._mount_pool({"qwen3-coder": self._entry("qwen3-coder", 262144)})
        self._mount_settings({"qwen3-coder": ModelSettings(max_context_window=16384)})
        assert get_max_context_window("qwen3-coder") == 16384

    def test_per_model_override_wins_over_global(self):
        """Override of 8192 wins even when the model didn't declare a value."""
        self._mount_pool({"llama-3": self._entry("llama-3", None)})
        self._mount_settings({"llama-3": ModelSettings(max_context_window=8192)})
        assert get_max_context_window("llama-3") == 8192

    def test_unknown_name_uses_fallback_model_window(self):
        self._mount_pool(
            {
                "default-model": self._entry("default-model", 1048576),
                "other-model": self._entry("other-model", 4096),
            }
        )
        self._state.default_model = "default-model"
        self._state.global_settings = GlobalSettings()
        self._state.global_settings.model.model_fallback = True
        assert get_max_context_window("unknown-model") == 1048576
        assert get_max_context_window("other-model") == 4096
        self._state.global_settings.model.model_fallback = False
        assert get_max_context_window("unknown-model") == 32768

    def test_no_model_id_returns_global_default(self):
        """A bare /v1/messages-style call with no model id falls to the default."""
        assert get_max_context_window(None) == 32768

    def test_unknown_model_id_returns_global_default(self):
        """An unknown model id doesn't crash — falls through to the default."""
        self._mount_pool({})
        assert get_max_context_window("ghost-model") == 32768


class TestExposedProfileModels:
    """Server behavior for profiles exposed as API-visible models."""

    class _FakePool:
        def get_status(self):
            return {
                "models": [
                    {
                        "id": "qwen-base",
                        "loaded": True,
                        "pinned": False,
                        "engine_type": "vlm",
                        "model_type": "vlm",
                        "config_model_type": "gemma4",
                    }
                ]
            }

        def resolve_model_id(self, model_id, settings_manager=None):
            if settings_manager is not None:
                source = settings_manager.get_exposed_profile_source_model_id(model_id)
                if source:
                    return source
            return model_id

        def get_entry(self, model_id):
            return None

    @staticmethod
    def _save_exposed_profile(manager, settings):
        return manager.save_profile(
            model_id="qwen-base",
            name="thinking",
            display_name="Thinking",
            description=None,
            settings=settings,
            expose_as_model=True,
        )

    @pytest.fixture
    def manager(self, tmp_path):
        """Swap a real ModelSettingsManager into the live server state."""
        import omlx.server as server_module

        original_pool = server_module._server_state.engine_pool
        original_settings_manager = server_module._server_state.settings_manager
        manager = ModelSettingsManager(tmp_path)
        server_module._server_state.settings_manager = manager
        try:
            yield manager
        finally:
            server_module._server_state.engine_pool = original_pool
            server_module._server_state.settings_manager = original_settings_manager

    @pytest.mark.asyncio
    async def test_v1_models_includes_exposed_profile_models(self, manager):
        import omlx.server as server_module

        manager.set_settings("qwen-base", ModelSettings(max_context_window=100000))
        self._save_exposed_profile(
            manager, {"max_context_window": 4096, "enable_thinking": True}
        )
        server_module._server_state.engine_pool = self._FakePool()

        response = await server_module.list_models(True)

        data = json.loads(bytes(response.body))["data"]
        model_ids = {model["id"] for model in data}
        assert "qwen-base:thinking" in model_ids
        profile_model = next(m for m in data if m["id"] == "qwen-base:thinking")
        assert profile_model["max_model_len"] == 4096

    @pytest.mark.asyncio
    async def test_v1_models_status_includes_exposed_profile_capabilities(
        self, manager
    ):
        import omlx.server as server_module

        manager.set_settings(
            "qwen-base",
            ModelSettings(max_context_window=100000, max_tokens=8192),
        )
        self._save_exposed_profile(
            manager,
            {
                "max_context_window": 4096,
                "max_tokens": 1024,
                "enable_thinking": True,
            },
        )
        server_module._server_state.engine_pool = self._FakePool()

        status = await server_module.list_models_status(True)

        profile_model = next(
            m for m in status["models"] if m["id"] == "qwen-base:thinking"
        )
        assert profile_model["source_model_id"] == "qwen-base"
        assert profile_model["model_type"] == "vlm"
        assert profile_model["engine_type"] == "vlm"
        assert profile_model["config_model_type"] == "gemma4"
        assert profile_model["max_context_window"] == 4096
        assert profile_model["max_tokens"] == 1024

    @pytest.mark.asyncio
    async def test_v1_models_status_lists_chat_ui_reasoning_levels(self, manager):
        import omlx.server as server_module

        class Pool(self._FakePool):
            def get_status(self):
                return {
                    "models": [
                        {"id": "dsv41", "config_model_type": "deepseek_v41"},
                        {"id": "oss", "config_model_type": "gpt_oss"},
                        {"id": "k2", "config_model_type": "k2_horizon"},
                        {"id": "qwen4", "config_model_type": "qwen4_moe"},
                        {"id": "mistral5", "config_model_type": "mistral_large5"},
                        {"id": "nano", "config_model_type": "nemochonk"},
                    ]
                }

        server_module._server_state.engine_pool = Pool()

        status = await server_module.list_models_status(True)

        assert {m["id"]: m["reasoning_levels"] for m in status["models"]} == {
            "dsv41": ["off", "low", "high", "max"],
            "oss": ["low", "medium", "high"],
            "k2": ["low", "medium", "high"],
            "qwen4": ["off", "low", "high", "xhigh"],
            "mistral5": ["low", "high", "max"],
            "nano": ["low", "high", "max"],
        }

    @pytest.mark.asyncio
    async def test_v1_models_advertises_alias_form_for_exposed_profiles(self, manager):
        """With a base-model alias set, the catalog lists <alias>:<profile> —
        consistent with the base model being listed under its alias."""
        import omlx.server as server_module

        manager.set_settings(
            "qwen-base", ModelSettings(model_alias="gpt-4", max_context_window=100000)
        )
        self._save_exposed_profile(manager, {"max_context_window": 4096})
        server_module._server_state.engine_pool = self._FakePool()

        response = await server_module.list_models(True)

        data = json.loads(bytes(response.body))["data"]
        model_ids = {model["id"] for model in data}
        assert "gpt-4" in model_ids
        assert "gpt-4:thinking" in model_ids
        assert "qwen-base:thinking" not in model_ids
        profile_model = next(m for m in data if m["id"] == "gpt-4:thinking")
        assert profile_model["max_model_len"] == 4096

    def test_sampling_params_use_exposed_profile_settings(self, manager):
        """Runtime settings come from the requested profile model, not its source."""
        import omlx.server as server_module
        from omlx.engine_pool import EnginePool

        pool = EnginePool()
        pool._entries["qwen-base"] = object()
        manager.set_settings("qwen-base", ModelSettings(temperature=0.1))
        self._save_exposed_profile(manager, {"temperature": 0.9})
        server_module._server_state.engine_pool = pool

        temperature, *_ = get_sampling_params(None, None, "qwen-base:thinking")

        assert temperature == 0.9

    @pytest.mark.asyncio
    async def test_get_engine_passes_exposed_profile_runtime_settings(self, manager):
        import omlx.server as server_module

        class RuntimePool:
            def __init__(self):
                self.calls = []

            async def get_engine(self, model_id, **kwargs):
                self.calls.append((model_id, kwargs))
                return MagicMock(spec=server_module.BaseEngine)

        pool = RuntimePool()
        manager.set_settings(
            "qwen-base",
            ModelSettings(temperature=0.1, mtp_enabled=False),
        )
        self._save_exposed_profile(
            manager,
            {"temperature": 0.9, "mtp_enabled": True},
        )
        server_module._server_state.engine_pool = pool

        await server_module.get_engine("qwen-base:thinking")

        assert pool.calls[0][0] == "qwen-base"
        runtime_settings = pool.calls[0][1]["runtime_settings"]
        assert runtime_settings.temperature == 0.9
        assert runtime_settings.mtp_enabled is True
        assert manager.get_settings("qwen-base").temperature == 0.1
        assert manager.get_settings("qwen-base").mtp_enabled is False

    @pytest.mark.asyncio
    async def test_get_engine_for_model_passes_exposed_profile_runtime_settings(
        self, manager
    ):
        import omlx.server as server_module

        class RuntimePool(self._FakePool):
            def __init__(self):
                self.calls = []

            async def get_engine(self, model_id, **kwargs):
                self.calls.append((model_id, kwargs))
                return MagicMock(spec=server_module.BaseEngine)

        pool = RuntimePool()
        manager.set_settings(
            "qwen-base",
            ModelSettings(temperature=0.1, mtp_enabled=False),
        )
        self._save_exposed_profile(
            manager,
            {"temperature": 0.9, "mtp_enabled": True},
        )
        server_module._server_state.engine_pool = pool

        await server_module.get_engine_for_model("qwen-base:thinking")

        assert pool.calls[0][0] == "qwen-base"
        runtime_settings = pool.calls[0][1]["runtime_settings"]
        assert (runtime_settings.temperature, runtime_settings.mtp_enabled) == (
            0.9,
            True,
        )

    def test_thinking_budget_uses_exposed_profile_settings(self, manager):
        import omlx.server as server_module
        from omlx.engine_pool import EnginePool

        pool = EnginePool()
        pool._entries["qwen-base"] = object()
        manager.set_settings(
            "qwen-base",
            ModelSettings(thinking_budget_enabled=True, thinking_budget_tokens=64),
        )
        self._save_exposed_profile(
            manager,
            {"thinking_budget_enabled": True, "thinking_budget_tokens": 512},
        )
        server_module._server_state.engine_pool = pool

        budget = server_module._resolve_thinking_budget(object(), "qwen-base:thinking")

        assert budget == 512

    def test_gpu_power_limit_takes_lower_of_request_and_settings(self, manager):
        pool = srv.EnginePool()
        pool._entries["qwen-base"] = object()
        manager.set_settings("qwen-base", ModelSettings(gpu_power_limit_w=30))
        self._save_exposed_profile(manager, {"gpu_power_limit_w": 20})
        srv._server_state.engine_pool = pool
        resolve = srv._resolve_gpu_power_limit

        assert resolve(object(), "qwen-base") == 30
        assert resolve(object(), "qwen-base:thinking") == 20
        assert resolve(SimpleNamespace(gpu_power_limit_w=10), "qwen-base") == 10
        assert resolve(SimpleNamespace(gpu_power_limit_w=25), "qwen-base") == 25
        assert resolve(SimpleNamespace(gpu_power_limit_w=40), "qwen-base") == 30
        # Responses requests pass extra fields through unvalidated.
        for raw in (True, 1, "10", 7.5):
            assert resolve(SimpleNamespace(gpu_power_limit_w=raw), "qwen-base") == 30

    @pytest.mark.asyncio
    async def test_lease_acquires_and_releases_gpu_power_once(self, monkeypatch):
        limiter = MagicMock()
        monkeypatch.setattr(srv._server_state, "gpu_power_limiter", limiter)
        lease = srv._LLMEngineLease()

        lease.limit_gpu_power(None)
        lease.limit_gpu_power(10)
        lease.limit_gpu_power(5)
        await lease.release()
        await lease.release()

        limiter.acquire.assert_called_once_with(10)
        limiter.release.assert_called_once_with(10)

    def test_max_context_window_uses_exposed_profile_settings(self, manager):
        import omlx.server as server_module
        from omlx.engine_pool import EnginePool

        pool = EnginePool()
        pool._entries["qwen-base"] = object()
        manager.set_settings("qwen-base", ModelSettings(max_context_window=100000))
        self._save_exposed_profile(manager, {"max_context_window": 4096})
        server_module._server_state.engine_pool = pool

        max_context = get_max_context_window("qwen-base:thinking")

        assert max_context == 4096


class TestClaudeDesktopTierAliases:
    """Claude Desktop tier slots in /v1/models and request model resolution."""

    class _FakePool:
        def __init__(self, model_ids):
            self._model_ids = model_ids

        def get_status(self):
            return {
                "models": [
                    {"id": mid, "loaded": False, "pinned": False, "model_type": "llm"}
                    for mid in self._model_ids
                ]
            }

        def resolve_model_id(
            self, model_id, settings_manager=None, claude_tier_aliases=None
        ):
            return (claude_tier_aliases or {}).get(model_id, model_id)

        def get_entry(self, model_id):
            return None

    @pytest.fixture
    def state(self, tmp_path):
        state = srv._server_state
        saved = (state.engine_pool, state.settings_manager, state.global_settings)
        gs = GlobalSettings(base_path=tmp_path)
        gs.claude_code.opus_model = "opus-phys"
        gs.claude_code.sonnet_model = "sonnet-phys"
        gs.claude_code.haiku_model = "missing-phys"
        state.global_settings = gs
        state.settings_manager = ModelSettingsManager(tmp_path)
        # A real model owns the sonnet slot id.
        state.engine_pool = self._FakePool(
            ["opus-phys", "sonnet-phys", "claude-sonnet"]
        )
        try:
            yield state
        finally:
            state.engine_pool, state.settings_manager, state.global_settings = saved

    @staticmethod
    async def _listed():
        response = await srv.list_models(True)
        return {m["id"]: m for m in json.loads(bytes(response.body))["data"]}

    @pytest.mark.asyncio
    async def test_slots_follow_desktop_toggle(self, state):
        models = await self._listed()
        assert "claude-opus" not in models
        assert "display_name" not in models["opus-phys"]
        assert srv.resolve_model_id("claude-opus") == "claude-opus"

        state.global_settings.claude_code.desktop_enabled = True
        models = await self._listed()

        assert models["claude-opus"]["display_name"] == "opus-phys"
        assert models["claude-opus"]["anthropic_family_tier"] == "opus"
        assert "display_name" not in models["claude-sonnet"]
        assert "claude-haiku" not in models
        assert srv.resolve_model_id("claude-opus") == "opus-phys"


class TestHealthPreloadReadiness:
    """/health must answer 503 "loading" during the startup pinned preload
    and 200 "healthy" after, so port watchdogs see liveness instead of a
    closed port while a large pinned model loads (#2184)."""

    @pytest.mark.asyncio
    async def test_health_503_while_preloading(self):
        from fastapi import Response

        from omlx import server as server_mod

        old = server_mod._server_state.pinned_preload_complete
        try:
            server_mod._server_state.pinned_preload_complete = False
            resp = Response()
            body = await server_mod.health(resp)
            assert resp.status_code == 503
            assert body["status"] == "loading"
        finally:
            server_mod._server_state.pinned_preload_complete = old

    @pytest.mark.asyncio
    async def test_health_200_after_preload(self):
        from fastapi import Response

        from omlx import server as server_mod

        old = server_mod._server_state.pinned_preload_complete
        try:
            server_mod._server_state.pinned_preload_complete = True
            resp = Response()
            body = await server_mod.health(resp)
            assert resp.status_code == 200
            assert body["status"] == "healthy"
        finally:
            server_mod._server_state.pinned_preload_complete = old


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "model_type, template_default, kwargs, forced, expected",
    [
        ("qwen3_5", True, {}, None, True),
        ("qwen3_5", True, {"preserve_thinking": False}, None, False),
        ("qwen3_5", True, {"preserve_thinking": False}, True, True),
        ("minimax_m3", None, {}, None, True),
        ("minimax_m3", None, {}, False, False),
        ("llama", None, {}, None, False),
    ],
)
def test_responses_reasoning_cache_policy(
    monkeypatch, stream, model_type, template_default, kwargs, forced, expected
):
    """Exercise cache policy through the real route before generation starts."""
    engine = MagicMock()
    engine.model_type = model_type
    engine.is_diffusion_model = False
    engine.preflight_chat = AsyncMock(
        side_effect=HTTPException(status_code=418, detail="Policy captured")
    )
    engine.start = AsyncMock()
    engine.count_chat_tokens.return_value = 128
    pool = _mock_pool()
    pool.preload_pinned_models = AsyncMock()
    pool.check_ttl_expirations = AsyncMock()
    pool.shutdown = AsyncMock()
    pool.get_entry.return_value = SimpleNamespace(
        config_model_type=model_type,
        preserve_thinking_default=template_default,
    )
    monkeypatch.setattr(srv._server_state, "engine_pool", pool)
    monkeypatch.setattr(srv, "get_engine_for_model", AsyncMock(return_value=engine))
    monkeypatch.setattr(srv, "resolve_model_id", lambda name: name)
    monkeypatch.setattr(srv, "validate_context_window", lambda *a, **k: None)
    monkeypatch.setattr(
        srv,
        "get_model_settings_for_request",
        lambda name: ModelSettings(cache_reasoning_output=forced),
    )
    monkeypatch.setitem(
        srv.app.dependency_overrides, srv.verify_inference_api_key, lambda: True
    )
    with TestClient(srv.app, raise_server_exceptions=False) as client:
        response = client.post(
            "/v1/responses",
            json={
                "model": "test-model",
                "input": "Hello",
                "stream": stream,
                "chat_template_kwargs": kwargs,
            },
        )
    assert response.status_code == 418, response.text
    assert engine.preflight_chat.call_args.kwargs["preserve_reasoning"] is expected


@pytest.mark.parametrize(
    "model_type, thinking_type, expected",
    [
        (
            "minimax_m3",
            "adaptive",
            {"enable_thinking": True, "thinking_mode": "adaptive"},
        ),
        ("minimax_m3", "enabled", {"enable_thinking": True}),
        ("qwen3_5", "adaptive", {"enable_thinking": True}),
    ],
)
def test_anthropic_adaptive_thinking_reaches_minimax_m3_template(
    monkeypatch, model_type, thinking_type, expected
):
    kwargs = _anthropic_preflight_kwargs(
        monkeypatch,
        {
            "messages": [{"role": "user", "content": "Hello"}],
            "thinking": {"type": thinking_type},
        },
        model_type=model_type,
    )
    assert kwargs["chat_template_kwargs"] == expected


def test_anthropic_auto_mode_classifier_gets_thinking_budget(monkeypatch):
    body = {
        "system": "You are a security monitor for autonomous AI coding agents.",
        "messages": [{"role": "user", "content": "<transcript>ls</transcript>"}],
    }
    kwargs = _anthropic_preflight_kwargs(monkeypatch, body)
    assert kwargs["thinking_budget"] == 256
    assert kwargs["max_tokens"] == 64 + 256
    assert "enable_thinking" not in (kwargs.get("chat_template_kwargs") or {})

    kwargs = _anthropic_preflight_kwargs(monkeypatch, {**body, "stream": True})
    assert "thinking_budget" not in kwargs


@pytest.mark.parametrize(
    "output_config, thinking, expected",
    [
        ({"effort": "xhigh"}, None, {"reasoning_effort": "xhigh"}),
        ({"effort": "high"}, {"type": "disabled"}, {"enable_thinking": False}),
    ],
)
def test_anthropic_output_config_effort_reaches_template(
    monkeypatch, output_config, thinking, expected
):
    body = {
        "messages": [{"role": "user", "content": "Hello"}],
        "output_config": output_config,
    }
    if thinking is not None:
        body["thinking"] = thinking

    kwargs = _anthropic_preflight_kwargs(monkeypatch, body)

    assert kwargs["chat_template_kwargs"] == expected


def _anthropic_preflight_kwargs(monkeypatch, body, model_type="qwen3_5"):
    """Return the kwargs /v1/messages hands to engine.preflight_chat."""
    engine = MagicMock()
    engine.model_type = model_type
    engine.is_diffusion_model = False
    engine.tokenizer = None
    engine.preflight_chat = AsyncMock(
        side_effect=HTTPException(status_code=418, detail="Kwargs captured")
    )
    engine.start = AsyncMock()
    engine.count_chat_tokens.return_value = 128
    pool = _mock_pool()
    pool.preload_pinned_models = AsyncMock()
    pool.check_ttl_expirations = AsyncMock()
    pool.shutdown = AsyncMock()
    pool.get_entry.return_value = SimpleNamespace(
        config_model_type=model_type, preserve_thinking_default=None
    )
    monkeypatch.setattr(srv._server_state, "engine_pool", pool)
    monkeypatch.setattr(srv, "get_engine_for_model", AsyncMock(return_value=engine))
    monkeypatch.setattr(srv, "resolve_model_id", lambda name: name)
    monkeypatch.setattr(srv, "validate_context_window", lambda *a, **k: None)
    monkeypatch.setattr(srv, "get_model_settings_for_request", lambda name: None)
    monkeypatch.setitem(
        srv.app.dependency_overrides, srv.verify_inference_api_key, lambda: True
    )
    with TestClient(srv.app, raise_server_exceptions=False) as client:
        response = client.post(
            "/v1/messages", json={"model": "test-model", "max_tokens": 64, **body}
        )
    assert response.status_code == 418, response.text
    return engine.preflight_chat.call_args.kwargs


class TestRequestBodySizeLimit:
    @pytest.fixture
    def client(self):
        small = FastAPI()
        small.add_middleware(RequestBodySizeLimitMiddleware, max_bytes=1024)

        @small.post("/echo")
        async def echo(payload: dict):
            return {"keys": len(payload)}

        return TestClient(small)

    def test_content_length_over_limit_is_rejected(self, client):
        response = client.post(
            "/echo", content=b"x" * 4096, headers={"content-type": "application/json"}
        )
        assert response.status_code == 413
        assert response.json()["type"] == "error"
        assert response.json()["error"]["type"] == "request_too_large"

    def test_content_length_under_limit_reaches_handler(self, client):
        response = client.post("/echo", json={"a": 1})
        assert response.status_code == 200
        assert response.json() == {"keys": 1}

    def test_chunked_body_stops_at_the_limit(self):
        chunks = [b"x" * 40 for _ in range(5)]
        seen = []

        async def receive():
            body = chunks.pop(0)
            return {"type": "http.request", "body": body, "more_body": bool(chunks)}

        async def inner_app(scope, receive, send):
            total = 0
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    break
                total += len(message["body"])
                if not message["more_body"]:
                    break
            seen.append(total)

        middleware = RequestBodySizeLimitMiddleware(inner_app, max_bytes=64)
        scope = {"type": "http", "method": "POST", "path": "/echo", "headers": []}
        asyncio.run(middleware(scope, receive, None))
        assert seen == [40]  # The chunk that crosses the limit is dropped.

    def test_limit_follows_raised_upload_limits(self, monkeypatch):
        settings = GlobalSettings()
        settings.server.max_audio_upload_size = "1GB"
        monkeypatch.setattr(body_limit, "get_settings", lambda: settings)
        assert body_limit._resolve_limit() > 1024**3


@pytest.fixture
def prepared_chat_engine():
    engine = BatchedEngine(model_name="test-model")
    engine._loaded = True
    engine._model = SimpleNamespace(config=SimpleNamespace(model_type="qwen3_5"))
    engine._tokenizer = SimpleNamespace(
        encode=MagicMock(return_value=[11, 12, 13]),
        apply_chat_template=MagicMock(side_effect=AssertionError("Prompt rerendered")),
    )
    engine._preprocess_messages = MagicMock(side_effect=lambda messages: messages)
    engine._apply_chat_template = MagicMock(return_value="canonical prompt")
    engine.start = AsyncMock()
    engine.supports_request_scoped_abort = False
    return engine


@pytest.mark.parametrize("stream", [False, True])
def test_chat_completion_returns_token_logprobs(
    monkeypatch, prepared_chat_engine, stream
):
    def entry(text):
        alt = TokenLogprob(token_id=9, text="x", token_bytes=[120], logprob=-3.0)
        return TokenLogprob(1, text, list(text.encode()), -0.5, top=[alt])

    # The last token adds no text, so its logprob rides on the finish chunk.
    chunks = [("Hel", [entry("Hel")]), ("lo", [entry("lo")]), ("", [entry("<e>")])]
    engine = prepared_chat_engine
    engine.preflight_chat = AsyncMock()
    engine.chat = AsyncMock(
        return_value=GenerationOutput(
            text="Hello", logprobs=[e for _, lps in chunks for e in lps]
        )
    )
    streamed_kwargs = []

    async def stream_chat(**kwargs):
        streamed_kwargs.append(kwargs)
        for i, (text, lps) in enumerate(chunks):
            done = i == len(chunks) - 1
            yield GenerationOutput(
                text=text, new_text=text, logprobs=lps, finished=done
            )

    engine.stream_chat = stream_chat
    pool = _mock_pool()
    pool.preload_pinned_models = AsyncMock()
    pool.check_ttl_expirations = AsyncMock()
    pool.shutdown = AsyncMock()
    pool.get_entry.return_value = None
    state = ServerState()
    state.engine_pool = pool
    monkeypatch.setattr(srv, "_server_state", state)
    monkeypatch.setattr(srv, "get_engine_for_model", AsyncMock(return_value=engine))
    monkeypatch.setattr(srv, "resolve_model_id", lambda name: name)
    monkeypatch.setattr(srv, "get_model_settings_for_request", lambda name: None)
    monkeypatch.setattr(srv, "validate_context_window", MagicMock())
    monkeypatch.setitem(
        srv.app.dependency_overrides, srv.verify_inference_api_key, lambda: True
    )
    body = {
        "model": "test-model",
        "stream": stream,
        "messages": [{"role": "user", "content": "Hi"}],
        "logprobs": True,
        "top_logprobs": 1,
    }

    with TestClient(srv.app, raise_server_exceptions=False) as client:
        response = client.post("/v1/chat/completions", json=body)

    assert response.status_code == 200, response.text
    generated = streamed_kwargs[0] if stream else engine.chat.call_args.kwargs
    assert (generated["logprobs"], generated["top_logprobs"]) == (True, 1)
    if stream:
        choices = [
            json.loads(line.removeprefix("data: "))["choices"][0]
            for line in response.text.splitlines()
            if line.startswith("data: {")
        ]
        content = [
            lp for c in choices for lp in (c.get("logprobs") or {}).get("content", [])
        ]
        assert choices[-1]["finish_reason"] == "stop"
        assert choices[-1]["logprobs"]["content"][0]["token"] == "<e>"
    else:
        content = response.json()["choices"][0]["logprobs"]["content"]
    assert [lp["token"] for lp in content] == ["Hel", "lo", "<e>"]
    assert content[0]["bytes"] == list(b"Hel")
    assert content[0]["top_logprobs"] == [
        {"token": "x", "logprob": -3.0, "bytes": [120]}
    ]


@pytest.mark.parametrize("write_fails", [False, True])
def test_chat_completion_dumps_request_body(
    monkeypatch, prepared_chat_engine, tmp_path, write_fails
):
    engine = prepared_chat_engine
    engine.preflight_chat = AsyncMock()
    engine.chat = AsyncMock(return_value=GenerationOutput(text="Hello"))
    pool = _mock_pool()
    pool.preload_pinned_models = AsyncMock()
    pool.check_ttl_expirations = AsyncMock()
    pool.shutdown = AsyncMock()
    pool.get_entry.return_value = None
    state = ServerState()
    state.engine_pool = pool
    state.global_settings = GlobalSettings(base_path=tmp_path)
    monkeypatch.setattr(srv, "_server_state", state)
    monkeypatch.setattr(srv, "get_engine_for_model", AsyncMock(return_value=engine))
    monkeypatch.setattr(srv, "resolve_model_id", lambda name: name)
    monkeypatch.setattr(
        srv,
        "get_model_settings_for_request",
        lambda name: ModelSettings(dump_requests=True),
    )
    monkeypatch.setattr(srv, "validate_context_window", MagicMock())
    monkeypatch.setitem(
        srv.app.dependency_overrides, srv.verify_inference_api_key, lambda: True
    )
    if write_fails:

        def fail(self, *args, **kwargs):
            raise OSError("disk full")

        monkeypatch.setattr(Path, "write_text", fail)

    body = {"model": "test-model", "messages": [{"role": "user", "content": "Hi"}]}

    with TestClient(srv.app, raise_server_exceptions=False) as client:
        response = client.post("/v1/chat/completions", json=body)

    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["message"]["content"] == "Hello"
    dumps = list((tmp_path / "logs" / "chat-requests").glob("*.json"))
    assert len(dumps) == (0 if write_fails else 1)
    if not write_fails:
        dumped = json.loads(dumps[0].read_text())
        assert (dumped["model"], dumped["messages"][0]["content"]) == (
            "test-model",
            "Hi",
        )


@pytest.mark.parametrize(
    ("path", "payload"),
    [
        ("/v1/chat/completions", {"messages": [{"role": "user", "content": "Hi"}]}),
        ("/v1/completions", {"prompt": "Hi"}),
    ],
)
def test_logit_bias_forwarded_and_validated(
    monkeypatch, prepared_chat_engine, path, payload
):
    engine = prepared_chat_engine
    engine._model = SimpleNamespace(config=SimpleNamespace(vocab_size=100))
    engine.preflight_chat = engine.preflight_completion = AsyncMock()
    engine.chat = engine.generate = AsyncMock(return_value=GenerationOutput(text="Hi"))
    pool = _mock_pool()
    pool.preload_pinned_models = AsyncMock()
    pool.check_ttl_expirations = AsyncMock()
    pool.shutdown = AsyncMock()
    pool.get_entry.return_value = None
    state = ServerState()
    state.engine_pool = pool
    monkeypatch.setattr(srv, "_server_state", state)
    monkeypatch.setattr(srv, "get_engine_for_model", AsyncMock(return_value=engine))
    monkeypatch.setattr(srv, "resolve_model_id", lambda name: name)
    monkeypatch.setattr(srv, "get_model_settings_for_request", lambda name: None)
    monkeypatch.setattr(srv, "validate_context_window", MagicMock())
    monkeypatch.setitem(
        srv.app.dependency_overrides, srv.verify_inference_api_key, lambda: True
    )

    with TestClient(srv.app, raise_server_exceptions=False) as client:
        ok = client.post(
            path,
            json={"model": "test-model", **payload, "logit_bias": {"5": 2.5, "9": -100}},
        )
        assert ok.status_code == 200, ok.text
        call = engine.chat if "chat" in path else engine.generate
        assert call.call_args.kwargs["logit_bias"] == {5: 2.5, 9: -100.0}

        for bad_bias in [{"-1": 1.0}, {"5": 100.5}, {"100": 1.0}]:
            bad = client.post(
                path,
                json={"model": "test-model", **payload, "logit_bias": bad_bias},
            )
            assert bad.status_code == 400, (bad_bias, bad.status_code, bad.text)
            assert bad.json()["error"]["param"] == "logit_bias"


@pytest.mark.parametrize(
    "path", ["/v1/chat/completions", "/v1/messages", "/v1/responses", "/v1/completions"]
)
def test_specprefill_values_follow_the_requested_model(
    monkeypatch, tmp_path, prepared_chat_engine, path
):
    """A base model and its exposed profile share the attached draft."""
    engine = prepared_chat_engine
    engine.specprefill_draft_path = "/draft"
    engine.preflight_chat = engine.preflight_completion = AsyncMock()
    engine.chat = engine.generate = AsyncMock(return_value=GenerationOutput(text="Hi"))
    manager = ModelSettingsManager(tmp_path)
    manager.set_settings("test-model", ModelSettings(specprefill_threshold=4096))
    manager.save_profile(
        "test-model",
        name="fast",
        display_name="Fast",
        description=None,
        settings={
            "specprefill_enabled": True,
            "specprefill_draft_model": "/draft",
            "specprefill_keep_pct": 0.4,
        },
        expose_as_model=True,
    )
    state = ServerState()
    state.engine_pool = _mock_pool()
    state.settings_manager = manager
    monkeypatch.setattr(srv, "_server_state", state)
    monkeypatch.setattr(srv, "get_engine_for_model", AsyncMock(return_value=engine))
    monkeypatch.setattr(srv, "resolve_model_id", lambda name: name)
    monkeypatch.setattr(srv, "get_model_settings_for_request", lambda name: None)
    monkeypatch.setattr(srv, "validate_context_window", MagicMock())
    monkeypatch.setitem(
        srv.app.dependency_overrides, srv.verify_inference_api_key, lambda: True
    )
    body = {
        "/v1/responses": {"input": "Hi", "store": False},
        "/v1/completions": {"prompt": "Hi"},
    }.get(path, {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 16})

    client = TestClient(srv.app, raise_server_exceptions=False)
    for model, expected in (
        ("test-model", (False, 0.2, 4096)),
        ("test-model:fast", (True, 0.4, 4096)),
    ):
        response = client.post(path, json={"model": model, **body})
        assert response.status_code == 200, response.text
        sent = engine.chat.call_args.kwargs
        assert (
            sent["specprefill"],
            sent["specprefill_keep_pct"],
            sent["specprefill_threshold"],
        ) == expected


def test_responses_request_sampling_params_reach_the_engine(
    monkeypatch, prepared_chat_engine
):
    engine = prepared_chat_engine
    engine.preflight_chat = AsyncMock()
    engine.chat = AsyncMock(return_value=GenerationOutput(text="Hi"))
    state = ServerState()
    state.engine_pool = _mock_pool()
    monkeypatch.setattr(srv, "_server_state", state)
    monkeypatch.setattr(srv, "get_engine_for_model", AsyncMock(return_value=engine))
    monkeypatch.setattr(srv, "resolve_model_id", lambda name: name)
    monkeypatch.setattr(srv, "get_model_settings_for_request", lambda name: None)
    monkeypatch.setattr(srv, "validate_context_window", MagicMock())
    monkeypatch.setitem(
        srv.app.dependency_overrides, srv.verify_inference_api_key, lambda: True
    )
    sampling = {
        "top_k": 7,
        "repetition_penalty": 1.1,
        "min_p": 0.05,
        "presence_penalty": 0.7,
        "frequency_penalty": 0.3,
        "xtc_probability": 0.5,
        "xtc_threshold": 0.2,
    }

    client = TestClient(srv.app, raise_server_exceptions=False)
    response = client.post(
        "/v1/responses",
        json={"model": "test-model", "input": "Hi", "store": False, **sampling},
    )

    assert response.status_code == 200, response.text
    sent = engine.chat.call_args.kwargs
    assert {key: sent[key] for key in sampling} == sampling


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("path", "field", "value"),
    [
        ("/v1/chat/completions", "min_p", 99),
        ("/v1/completions", "min_p", 99),
        ("/v1/completions", "repetition_penalty", -1),
        ("/v1/completions", "temperature", -0.5),
        ("/v1/responses", "min_p", 99),
        ("/v1/responses", "xtc_probability", 1.5),
        ("/v1/responses", "presence_penalty", "abc"),
    ],
)
def test_invalid_sampling_value_rejected_before_scheduling(
    monkeypatch, prepared_chat_engine, path, field, value, stream
):
    engine = prepared_chat_engine
    engine.preflight_chat = engine.preflight_completion = AsyncMock()
    engine.chat = engine.generate = AsyncMock(return_value=GenerationOutput(text="Hi"))
    state = ServerState()
    state.engine_pool = _mock_pool()
    monkeypatch.setattr(srv, "_server_state", state)
    monkeypatch.setattr(srv, "get_engine_for_model", AsyncMock(return_value=engine))
    monkeypatch.setattr(srv, "resolve_model_id", lambda name: name)
    monkeypatch.setattr(srv, "get_model_settings_for_request", lambda name: None)
    monkeypatch.setattr(srv, "validate_context_window", MagicMock())
    monkeypatch.setitem(
        srv.app.dependency_overrides, srv.verify_inference_api_key, lambda: True
    )
    body = {
        "/v1/responses": {"input": "Hi", "store": False},
        "/v1/completions": {"prompt": "Hi"},
    }.get(path, {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 16})

    client = TestClient(srv.app, raise_server_exceptions=False)
    response = client.post(
        path, json={"model": "test-model", "stream": stream, **body, field: value}
    )

    assert response.status_code == 400, response.text
    assert response.json()["error"]["param"] == field
    engine.chat.assert_not_awaited()
    engine.generate.assert_not_awaited()


def test_xtc_threshold_accepted_when_xtc_is_disabled(monkeypatch, prepared_chat_engine):
    engine = prepared_chat_engine
    engine.preflight_chat = AsyncMock()
    engine.chat = AsyncMock(return_value=GenerationOutput(text="Hi"))
    state = ServerState()
    state.engine_pool = _mock_pool()
    monkeypatch.setattr(srv, "_server_state", state)
    monkeypatch.setattr(srv, "get_engine_for_model", AsyncMock(return_value=engine))
    monkeypatch.setattr(srv, "resolve_model_id", lambda name: name)
    monkeypatch.setattr(srv, "get_model_settings_for_request", lambda name: None)
    monkeypatch.setattr(srv, "validate_context_window", MagicMock())
    monkeypatch.setitem(
        srv.app.dependency_overrides, srv.verify_inference_api_key, lambda: True
    )

    client = TestClient(srv.app, raise_server_exceptions=False)
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 16,
            "xtc_threshold": 0.6,
        },
    )

    assert response.status_code == 200, response.text
    assert engine.chat.call_args.kwargs["xtc_threshold"] == 0.6


def _lookup_tool(name, zip_type="string"):
    return {
        "type": "function",
        "name": name,
        "description": f"Look up {name}.",
        "parameters": {
            "type": "object",
            "properties": {"zip": {"type": zip_type}},
            "required": ["zip"],
        },
    }


def _additional_tools(*tools):
    return {"type": "additional_tools", "role": "developer", "tools": list(tools)}


_ADDITIONAL_TOOLS_TURN = [
    {"role": "user", "content": "Load the lookup tool"},
    {"type": "function_call", "call_id": "c1", "name": "load", "arguments": "{}"},
    {"type": "function_call_output", "call_id": "c1", "output": "loaded"},
]


class _ToolListTokenizer:
    has_tool_calling = False

    def __init__(self, rejects_mid_system):
        self.chat_template = f"tool list, rejects_mid_system={rejects_mid_system}"
        self._rejects_mid_system = rejects_mid_system

    def apply_chat_template(
        self, messages, tools=None, add_generation_prompt=True, **kwargs
    ):
        if self._rejects_mid_system and any(
            message["role"] == "system" for message in messages[1:]
        ):
            raise ValueError("System message must be at the beginning.")
        parts = [f"tools={json.dumps(tools)}\n"] if tools else []
        for message in messages:
            calls = message.get("tool_calls") or ""
            parts.append(f"<{message['role']}>{message.get('content') or calls}\n")
        if add_generation_prompt:
            parts.append("<assistant>")
        return "".join(parts)

    def encode(self, text, **kwargs):
        return [ord(char) for char in text]


@pytest.fixture
def responses_prompt(monkeypatch):
    def send(
        items,
        *,
        rejects_mid_system=False,
        stream=False,
        text="Done.",
        mcp_manager=None,
        model_type="qwen3_5",
        text_format=None,
        **body,
    ):
        engine = BatchedEngine(model_name="test-model")
        engine._loaded = True
        engine._model = SimpleNamespace(config=SimpleNamespace(model_type=model_type))
        engine._tokenizer = _ToolListTokenizer(rejects_mid_system)
        engine.start = AsyncMock()
        engine.preflight_chat = AsyncMock()
        output = GenerationOutput(text=text, new_text=text, finish_reason="stop")
        generated = []

        async def generate(**kwargs):
            generated.append(kwargs)
            return output

        async def stream_generate(**kwargs):
            generated.append(kwargs)
            yield output

        engine.generate = generate
        engine.stream_generate = stream_generate
        state = ServerState()
        state.engine_pool = _mock_pool()
        state.mcp_manager = mcp_manager
        monkeypatch.setattr(srv, "_server_state", state)
        monkeypatch.setattr(srv, "get_engine_for_model", AsyncMock(return_value=engine))
        monkeypatch.setattr(srv, "resolve_model_id", lambda name: name)
        monkeypatch.setattr(srv, "get_model_settings_for_request", lambda name: None)
        monkeypatch.setattr(srv, "validate_context_window", MagicMock())
        monkeypatch.setitem(
            srv.app.dependency_overrides, srv.verify_inference_api_key, lambda: True
        )
        response = TestClient(srv.app).post(
            "/v1/responses",
            json={
                "model": "test-model",
                "input": items,
                "stream": stream,
                "store": False,
                "text": {"format": text_format or {"type": "text"}},
                **body,
            },
        )
        assert response.status_code == 200, response.text
        prompt = "".join(map(chr, generated[0]["prompt"]))
        return prompt, generated[0]["tools"], response

    return send


def test_leading_additional_tools_render_like_top_level_tools(responses_prompt):
    user = {"role": "user", "content": "Hi"}
    first, second = _lookup_tool("first"), _lookup_tool("second")

    top_level = responses_prompt([user], tools=[first, second])
    leading = responses_prompt(
        [_additional_tools(first), _additional_tools(second), user]
    )

    assert leading[:2] == top_level[:2]


def test_gemma4_history_drops_whitespace_beside_tool_calls(responses_prompt):
    user, call, output = _ADDITIONAL_TOOLS_TURN
    newline = {"role": "assistant", "content": "\n"}

    replayed, _, _ = responses_prompt(
        [user, newline, call, output], model_type="gemma4"
    )
    clean, _, _ = responses_prompt([user, call, output], model_type="gemma4")

    assert replayed == clean


@pytest.mark.parametrize("rejects_mid_system", [False, True])
def test_later_additional_tools_keep_the_rendered_prefix(
    responses_prompt, rejects_mid_system
):
    history = [_additional_tools(_lookup_tool("load")), *_ADDITIONAL_TOOLS_TURN]
    before, _, _ = responses_prompt(history, rejects_mid_system=rejects_mid_system)
    loaded = [*history, _additional_tools(_lookup_tool("weather"))]
    after, tools, _ = responses_prompt(loaded, rejects_mid_system=rejects_mid_system)
    next_turn, _, _ = responses_prompt(
        [
            *loaded,
            {"role": "assistant", "content": "Ready"},
            {"role": "user", "content": "Go"},
        ],
        rejects_mid_system=rejects_mid_system,
    )

    assert after.startswith(before.removesuffix("<assistant>"))
    assert next_turn.startswith(after.removesuffix("<assistant>"))
    assert "Look up weather." in after
    assert [tool["function"]["name"] for tool in tools] == ["load", "weather"]


@pytest.mark.parametrize(
    ("turn", "names"),
    [
        ([], ["load"]),
        ([_additional_tools(_lookup_tool("weather"))], ["load", "weather"]),
    ],
)
def test_answer_grammar_knows_the_tools_added_later(responses_prompt, monkeypatch, turn, names):
    compile_grammar = MagicMock(return_value=None)
    monkeypatch.setattr(srv, "_compile_grammar_for_request", compile_grammar)

    responses_prompt(
        [*_ADDITIONAL_TOOLS_TURN, *turn],
        tools=[_lookup_tool("load")],
        text_format={"type": "json_object"},
    )

    tools = compile_grammar.call_args.kwargs["tools"]
    assert [tool["function"]["name"] for tool in tools] == names


def test_first_tools_arriving_late_join_the_tool_list(responses_prompt):
    prompt, _, _ = responses_prompt(
        [
            {"role": "user", "content": "Hi"},
            _additional_tools(_lookup_tool("weather")),
        ]
    )

    assert prompt.startswith("tools=")
    assert "<system>" not in prompt


def test_first_additional_tool_keeps_the_exposed_mcp_tool_list(responses_prompt):
    mcp_tool = MCPTool(server_name="files", name="read", description="Read.")
    manager = SimpleNamespace(
        get_merged_tools=lambda tools: merge_tools([mcp_tool], tools)
    )
    history = [{"role": "user", "content": "Hi"}]

    before, _, _ = responses_prompt(history, mcp_manager=manager)
    after, tools, _ = responses_prompt(
        [*history, _additional_tools(_lookup_tool("weather"))], mcp_manager=manager
    )

    assert after.startswith(before.removesuffix("<assistant>"))
    assert [tool["function"]["name"] for tool in tools] == ["files__read", "weather"]


@pytest.mark.parametrize("stream", [False, True])
def test_replaced_additional_tool_types_the_call(responses_prompt, stream):
    history = [
        _additional_tools(_lookup_tool("load"), _lookup_tool("weather", "integer")),
        *_ADDITIONAL_TOOLS_TURN,
    ]
    before, _, _ = responses_prompt(history)
    after, tools, response = responses_prompt(
        [*history, _additional_tools(_lookup_tool("weather", "string"))],
        stream=stream,
        text=(
            "<tool_call>\n<function=weather>\n<parameter=zip>\n10115\n</parameter>\n"
            "</function>\n</tool_call>"
        ),
    )
    if stream:
        completed = response.text.split("event: response.completed\ndata: ")[1]
        output = json.loads(completed.splitlines()[0])["response"]["output"]
    else:
        output = response.json()["output"]

    assert after.startswith(before.removesuffix("<assistant>"))
    assert [tool["function"]["name"] for tool in tools] == ["load", "weather"]
    calls = [item for item in output if item["type"] == "function_call"]
    assert [(call["name"], json.loads(call["arguments"])) for call in calls] == [
        ("weather", {"zip": "10115"})
    ]


def test_additional_tools_do_not_replace_top_level_tools(responses_prompt):
    items = [{"role": "user", "content": "Hi"}]
    weather = _lookup_tool("weather")

    plain = responses_prompt(items, tools=[weather])
    redefined = responses_prompt(
        [*items, _additional_tools(_lookup_tool("weather", "integer"))],
        tools=[weather],
    )

    assert redefined[:2] == plain[:2]


def test_tool_choice_none_hides_additional_tools(responses_prompt):
    history = [_additional_tools(_lookup_tool("load")), *_ADDITIONAL_TOOLS_TURN]
    prompt, tools, _ = responses_prompt(
        [*history, _additional_tools(_lookup_tool("weather"))], tool_choice="none"
    )

    assert "Look up" not in prompt
    assert tools is None


@pytest.mark.parametrize("subclass", [False, True])
def test_prepare_chat_prompt_for_request_keeps_other_engine_count_path(subclass):
    class OtherBatchedEngine(BatchedEngine):
        pass

    engine = OtherBatchedEngine.__new__(OtherBatchedEngine) if subclass else MagicMock()
    engine.count_chat_tokens = MagicMock(return_value=7)
    messages = [{"role": "user", "content": "Hello"}]

    assert srv._prepare_chat_prompt_for_request(
        engine,
        messages,
        chat_template_kwargs={"enable_thinking": False},
        is_partial=True,
    ) == (7, None)
    engine.count_chat_tokens.assert_called_once_with(
        messages, None, chat_template_kwargs={"enable_thinking": False}, is_partial=True
    )


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "path", ["/v1/chat/completions", "/v1/messages", "/v1/responses"]
)
def test_chat_routes_reuse_final_prepared_prompt(
    monkeypatch, prepared_chat_engine, path, stream
):
    engine = prepared_chat_engine
    rendered_kwargs = []

    def render(messages, tools=None, **kwargs):
        rendered_kwargs.append(dict(kwargs.get("chat_template_kwargs") or {}))
        return "canonical prompt"

    engine._apply_chat_template.side_effect = render
    engine.preflight_chat = AsyncMock()
    output = GenerationOutput(
        text="</think>Done.",
        new_text="</think>Done.",
        prompt_tokens=3,
        completion_tokens=1,
    )
    engine.chat = AsyncMock(return_value=output)
    streamed_kwargs = []

    async def stream_chat(**kwargs):
        streamed_kwargs.append(kwargs)
        yield output

    engine.stream_chat = stream_chat
    pool = _mock_pool()
    pool.preload_pinned_models = AsyncMock()
    pool.check_ttl_expirations = AsyncMock()
    pool.shutdown = AsyncMock()
    pool.get_entry.return_value = SimpleNamespace(
        config_model_type="qwen3_5", preserve_thinking_default=True
    )
    state = ServerState()
    state.engine_pool = pool
    monkeypatch.setattr(srv, "_server_state", state)
    monkeypatch.setattr(srv, "get_engine_for_model", AsyncMock(return_value=engine))
    monkeypatch.setattr(srv, "resolve_model_id", lambda name: name)
    monkeypatch.setattr(srv, "get_model_settings_for_request", lambda name: None)
    context_check = MagicMock()
    monkeypatch.setattr(srv, "validate_context_window", context_check)
    monkeypatch.setitem(
        srv.app.dependency_overrides, srv.verify_inference_api_key, lambda: True
    )
    body = {"model": "test-model", "stream": stream}
    if path == "/v1/responses":
        body.update(input="Hello", store=False)
    else:
        body.update(messages=[{"role": "user", "content": "Hello"}], max_tokens=16)

    with TestClient(srv.app, raise_server_exceptions=False) as client:
        response = client.post(path, json=body)

    assert response.status_code == 200, response.text
    assert rendered_kwargs == [{"preserve_thinking": True}]
    engine._tokenizer.encode.assert_called_once_with("canonical prompt")
    engine._tokenizer.apply_chat_template.assert_not_called()
    context_check.assert_called_once_with(3, "test-model")
    prepared = engine.preflight_chat.call_args.kwargs["_prepared_prompt"]
    assert prepared == ("canonical prompt", [11, 12, 13])
    generated = streamed_kwargs[0] if stream else engine.chat.call_args.kwargs
    assert generated["_prepared_prompt"] is prepared
    assert generated["_request_id"] == response.headers["x-omlx-request-id"]
    assert generated["chat_template_kwargs"]["preserve_thinking"] is True
    if path == "/v1/messages" and stream:
        events = [
            json.loads(line.removeprefix("data: "))
            for line in response.text.splitlines()
            if line.startswith("data: ")
        ]
        start = next(event for event in events if event["type"] == "message_start")
        assert start["message"]["usage"]["input_tokens"] == len(prepared[1])


def test_prepare_chat_prompt_for_request_prepares_vlm_prompt():
    engine = VLMBatchedEngine.__new__(VLMBatchedEngine)
    engine.prepare_chat_prompt = MagicMock(return_value=("prompt", [1, 2]))
    messages = [{"role": "user", "content": "Hello"}]

    assert srv._prepare_chat_prompt_for_request(engine, messages) == (
        2,
        ("prompt", [1, 2]),
    )


@pytest.mark.asyncio
async def test_text_engine_prepares_prompt_off_the_event_loop():
    engine = BatchedEngine(model_name="test-model")

    prepare_thread = await srv._prepare_prompt_off_loop(
        engine, lambda engine: threading.get_ident()
    )

    assert prepare_thread != threading.get_ident()


@pytest.fixture
def served_vlm_engine(monkeypatch):
    """Serve a real VLMBatchedEngine with a stub tokenizer and scheduler."""
    encode_threads = []
    loop_threads = []

    def encode(prompt, **kwargs):
        encode_threads.append(threading.get_ident())
        return [11, 12, 13]

    async def get_engine(*args, **kwargs):
        loop_threads.append(threading.get_ident())
        return engine

    scheduler = MagicMock()
    scheduler.preflight_eviction_request.return_value = None
    engine = VLMBatchedEngine(model_name="test-model")
    engine._loaded = True
    engine._vlm_model = SimpleNamespace(
        config=SimpleNamespace(model_type="qwen3_vl", vision_config=None)
    )
    # A think-start id sends thinking detection to the prompt ids as well.
    engine._tokenizer = SimpleNamespace(
        encode=encode,
        apply_chat_template=MagicMock(return_value="canonical prompt"),
        think_start="<think>",
        think_start_id=7,
    )
    engine._processor = SimpleNamespace(tokenizer=engine._tokenizer)
    engine._engine = SimpleNamespace(engine=SimpleNamespace(scheduler=scheduler))
    engine.start = AsyncMock()
    output = GenerationOutput(
        text="Done.", new_text="Done.", prompt_tokens=3, completion_tokens=1
    )
    generated = []

    async def chat(**kwargs):
        generated.append(kwargs)
        return output

    async def stream_chat(**kwargs):
        generated.append(kwargs)
        yield output

    engine.chat = chat
    engine.stream_chat = stream_chat
    pool = _mock_pool()
    pool.preload_pinned_models = AsyncMock()
    pool.check_ttl_expirations = AsyncMock()
    pool.shutdown = AsyncMock()
    pool.get_entry.return_value = SimpleNamespace(
        config_model_type="qwen3_vl", preserve_thinking_default=None
    )
    state = ServerState()
    state.engine_pool = pool
    monkeypatch.setattr(srv, "_server_state", state)
    monkeypatch.setattr(srv, "get_engine_for_model", get_engine)
    monkeypatch.setattr(srv, "resolve_model_id", lambda name: name)
    monkeypatch.setattr(srv, "get_model_settings_for_request", lambda name: None)
    monkeypatch.setattr(srv, "validate_context_window", MagicMock())
    monkeypatch.setitem(
        srv.app.dependency_overrides, srv.verify_inference_api_key, lambda: True
    )
    return SimpleNamespace(
        engine=engine,
        encode_threads=encode_threads,
        loop_threads=loop_threads,
        generated=generated,
        scheduler=scheduler,
    )


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "path", ["/v1/chat/completions", "/v1/messages", "/v1/responses"]
)
def test_vlm_chat_routes_tokenize_prompt_once_off_the_event_loop(
    served_vlm_engine, path, stream
):
    served = served_vlm_engine
    body = {"model": "test-model", "stream": stream}
    if path == "/v1/responses":
        body.update(input="Hello", store=False)
    else:
        body.update(messages=[{"role": "user", "content": "Hello"}], max_tokens=16)

    with TestClient(srv.app, raise_server_exceptions=False) as client:
        response = client.post(path, json=body)

    assert response.status_code == 200, response.text
    assert len(served.encode_threads) == 1
    assert served.encode_threads[0] not in served.loop_threads
    assert (
        served.scheduler.preflight_or_raise.call_args.kwargs["num_prompt_tokens"] == 3
    )
    assert served.generated[0]["_prepared_prompt"] == (
        "canonical prompt",
        [11, 12, 13],
    )


def test_vlm_count_tokens_route_encodes_off_the_event_loop(served_vlm_engine):
    served = served_vlm_engine

    with TestClient(srv.app, raise_server_exceptions=False) as client:
        response = client.post(
            "/v1/messages/count_tokens",
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )

    assert response.status_code == 200, response.text
    assert response.json()["input_tokens"] == 3
    assert len(served.encode_threads) == 1
    assert served.encode_threads[0] not in served.loop_threads


def test_vlm_count_tokens_route_adds_image_tokens(served_vlm_engine):
    served_vlm_engine.engine._processor.image_processor = SimpleNamespace(
        patch_size=16, merge_size=2, min_pixels=65_536, max_pixels=16_777_216
    )
    png = io.BytesIO()
    Image.new("RGB", (1920, 1080)).save(png, format="PNG")
    image = {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/png",
            "data": base64.b64encode(png.getvalue()).decode(),
        },
    }
    messages = [{"role": "user", "content": [image, {"type": "text", "text": "Hi"}]}]

    with TestClient(srv.app, raise_server_exceptions=False) as client:
        response = client.post(
            "/v1/messages/count_tokens",
            json={"model": "test-model", "messages": messages},
        )

    assert response.status_code == 200, response.text
    assert response.json()["input_tokens"] == 3 + 2040


def test_thinking_detection_reads_a_vlm_media_prompt():
    kwargs = {"_prepared_prompt": _VLMMediaPrompt("prompt", [7, 8], 2040)}
    prompt = srv._render_chat_prompt_for_thinking_detection(MagicMock(), [], kwargs)

    assert prompt == ("prompt", [7, 8])


@pytest.mark.parametrize("ignore_eos", [None, True])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/completions"])
def test_ignore_eos_reaches_the_engine(
    monkeypatch, prepared_chat_engine, path, stream, ignore_eos
):
    chat = path == "/v1/chat/completions"
    engine = prepared_chat_engine
    output = GenerationOutput(text="Hello", finished=True, finish_reason="length")
    engine.preflight_chat = AsyncMock()
    engine.chat = AsyncMock(return_value=output)
    engine.generate = AsyncMock(return_value=output)
    streamed_kwargs = []

    async def streamed(**kwargs):
        streamed_kwargs.append(kwargs)
        yield output

    engine.stream_chat = streamed
    engine.stream_generate = streamed
    pool = _mock_pool()
    pool.preload_pinned_models = AsyncMock()
    pool.check_ttl_expirations = AsyncMock()
    pool.shutdown = AsyncMock()
    pool.get_entry.return_value = None
    state = ServerState()
    state.engine_pool = pool
    monkeypatch.setattr(srv, "_server_state", state)
    monkeypatch.setattr(srv, "get_engine_for_model", AsyncMock(return_value=engine))
    monkeypatch.setattr(srv, "resolve_model_id", lambda name: name)
    monkeypatch.setattr(srv, "get_model_settings_for_request", lambda name: None)
    monkeypatch.setattr(srv, "validate_context_window", MagicMock())
    monkeypatch.setitem(
        srv.app.dependency_overrides, srv.verify_inference_api_key, lambda: True
    )
    body = {"model": "test-model", "stream": stream, "max_tokens": 16}
    if chat:
        body["messages"] = [{"role": "user", "content": "Hello"}]
    else:
        body["prompt"] = "Hello"
    if ignore_eos is not None:
        body["ignore_eos"] = ignore_eos

    with TestClient(srv.app, raise_server_exceptions=False) as client:
        response = client.post(path, json=body)

    assert response.status_code == 200, response.text
    if stream:
        generated = streamed_kwargs[0]
    else:
        generated = (engine.chat if chat else engine.generate).call_args.kwargs
    assert generated.get("ignore_eos", False) is bool(ignore_eos)


def test_nonstream_recovery_reads_reasoning_the_prompt_opened():
    tok = MagicMock(spec=[])
    tok.tool_call_start = "<tool_call>"
    tok.tool_call_end = "</tool_call>"
    tok.think_start = "<think>"
    tok.name_or_path = "Qwen/Qwen3.6-35B-A3B"
    tools = [{"type": "function", "function": {"name": "get_weather"}}]
    text = (
        'I could call <tool_call>\n{"name": "get_weather", "arguments": '
        '{"city": "Par</think>\n\nIt is sunny in Paris.'
    )
    thinking, content = extract_thinking(
        text, start_in_thinking=True, leading_only=True
    )
    extraction = extract_tool_calls_with_thinking(
        thinking, content, tokenizer=tok, tools=tools, finish_reason="stop"
    )
    output = GenerationOutput(text=text, finish_reason="stop")

    assert content == "It is sunny in Paris."
    assert srv._nonstream_recovery_text(
        extraction, content, output, tok, tools, start_in_thinking=True
    ) == (None, False)


@pytest.mark.asyncio
async def test_chat_stream_usage_reports_tool_markup_residue():
    from omlx.api.openai_models import ChatCompletionRequest, Message, StreamOptions
    from omlx.server import stream_chat_completion

    degraded = "Done.\n</parameter>\n</parameter>\n</parameter>\n</function>"

    class _ResidueEngine:
        tokenizer = None

        async def stream_chat(self, messages, **kwargs):
            yield GenerationOutput(
                text=degraded,
                new_text=degraded,
                prompt_tokens=10,
                cached_tokens=0,
                completion_tokens=9,
                finished=True,
                finish_reason="stop",
            )

    request = ChatCompletionRequest(
        model="model",
        messages=[Message(role="user", content="hello")],
        stream=True,
        stream_options=StreamOptions(include_usage=True),
    )
    payloads = []
    async for chunk in stream_chat_completion(
        _ResidueEngine(),
        [{"role": "user", "content": "hello"}],
        request,
        response_id="cc-1",
    ):
        body = chunk.removeprefix("data: ").strip()
        if body != "[DONE]":
            payloads.append(json.loads(body))

    usage = payloads[-1]["usage"]
    assert usage["tool_markup_residue_count"] == 4


@pytest.mark.asyncio
async def test_chat_completion_usage_reports_tool_markup_residue(
    monkeypatch, prepared_chat_engine, caplog
):
    degraded = "Done.\n</parameter>\n</function>"
    engine = prepared_chat_engine
    engine.preflight_chat = AsyncMock()
    engine.chat = AsyncMock(
        return_value=GenerationOutput(
            text=degraded,
            prompt_tokens=10,
            cached_tokens=0,
            completion_tokens=8,
            finished=True,
            finish_reason="stop",
        )
    )
    pool = _mock_pool()
    pool.preload_pinned_models = AsyncMock()
    pool.check_ttl_expirations = AsyncMock()
    pool.shutdown = AsyncMock()
    pool.get_entry.return_value = None
    state = ServerState()
    state.engine_pool = pool
    monkeypatch.setattr(srv, "_server_state", state)
    monkeypatch.setattr(srv, "get_engine_for_model", AsyncMock(return_value=engine))
    monkeypatch.setattr(srv, "resolve_model_id", lambda name: name)
    monkeypatch.setattr(srv, "get_model_settings_for_request", lambda name: None)
    monkeypatch.setattr(srv, "validate_context_window", MagicMock())
    monkeypatch.setitem(
        srv.app.dependency_overrides, srv.verify_inference_api_key, lambda: True
    )
    body = {
        "model": "test-model",
        "messages": [{"role": "user", "content": "Hi"}],
    }

    with (
        caplog.at_level(logging.WARNING, logger="omlx.server"),
        TestClient(srv.app, raise_server_exceptions=False) as client,
    ):
        response = client.post("/v1/chat/completions", json=body)

    assert response.status_code == 200, response.text
    assert response.json()["usage"]["tool_markup_residue_count"] == 2
    assert "Tool markup residue in content" in caplog.text


@pytest.mark.asyncio
async def test_chat_stream_usage_reports_thinking_recovery():
    from omlx.api.openai_models import ChatCompletionRequest, Message, StreamOptions
    from omlx.server import stream_chat_completion

    unclosed = "<think>step one step two"

    class _StubTokenizer:
        def encode(self, text, add_special_tokens=False):
            return [0] * len(text.split())

    class _UnclosedThinkingEngine:
        tokenizer = _StubTokenizer()

        async def stream_chat(self, messages, **kwargs):
            yield GenerationOutput(
                text=unclosed,
                new_text=unclosed,
                prompt_tokens=10,
                cached_tokens=0,
                completion_tokens=6,
                finished=True,
                finish_reason="stop",
            )

    request = ChatCompletionRequest(
        model="model",
        messages=[Message(role="user", content="hello")],
        stream=True,
        stream_options=StreamOptions(include_usage=True),
    )
    payloads = []
    content = []
    async for chunk in stream_chat_completion(
        _UnclosedThinkingEngine(),
        [{"role": "user", "content": "hello"}],
        request,
        response_id="cc-2",
    ):
        body = chunk.removeprefix("data: ").strip()
        if body == "[DONE]":
            continue
        payload = json.loads(body)
        payloads.append(payload)
        for choice in payload.get("choices", []):
            delta_content = choice.get("delta", {}).get("content")
            if delta_content:
                content.append(delta_content)

    assert "".join(content) == "step one step two"
    assert payloads[-1]["usage"]["thinking_recovery_count"] == 1


@pytest.mark.asyncio
async def test_chat_completion_usage_reports_thinking_recovery(
    monkeypatch, prepared_chat_engine, caplog
):
    unclosed = "<think>partial plan never closed"
    engine = prepared_chat_engine
    engine.preflight_chat = AsyncMock()
    engine.chat = AsyncMock(
        return_value=GenerationOutput(
            text=unclosed,
            prompt_tokens=10,
            cached_tokens=0,
            completion_tokens=5,
            finished=True,
            finish_reason="stop",
        )
    )
    pool = _mock_pool()
    pool.preload_pinned_models = AsyncMock()
    pool.check_ttl_expirations = AsyncMock()
    pool.shutdown = AsyncMock()
    pool.get_entry.return_value = None
    state = ServerState()
    state.engine_pool = pool
    monkeypatch.setattr(srv, "_server_state", state)
    monkeypatch.setattr(srv, "get_engine_for_model", AsyncMock(return_value=engine))
    monkeypatch.setattr(srv, "resolve_model_id", lambda name: name)
    monkeypatch.setattr(srv, "get_model_settings_for_request", lambda name: None)
    monkeypatch.setattr(srv, "validate_context_window", MagicMock())
    monkeypatch.setitem(
        srv.app.dependency_overrides, srv.verify_inference_api_key, lambda: True
    )
    body = {
        "model": "test-model",
        "messages": [{"role": "user", "content": "Hi"}],
    }

    with (
        caplog.at_level(logging.WARNING, logger="omlx.api.thinking"),
        TestClient(srv.app, raise_server_exceptions=False) as client,
    ):
        response = client.post("/v1/chat/completions", json=body)

    assert response.status_code == 200, response.text
    data = response.json()
    assert data["choices"][0]["message"]["content"] == "partial plan never closed"
    assert "note:" not in data["choices"][0]["message"]["content"]
    assert data["usage"]["thinking_recovery_count"] == 1
    assert "unclosed thinking block recovered as content" in caplog.text


@pytest.mark.parametrize(
    ("stream", "field_name", "compile_error"),
    [
        (False, "grammar", None),
        (True, "guided_grammar", None),
        (True, "grammar", RuntimeError("invalid rule")),
    ],
)
def test_completions_grammar_reaches_the_engine(
    monkeypatch, prepared_chat_engine, stream, field_name, compile_error
):
    gbnf = 'root ::= "yes" | "no"'
    compiled = object()
    compiler = MagicMock()
    compiler.compile_grammar.return_value = compiled
    compiler.compile_grammar.side_effect = compile_error
    engine = prepared_chat_engine
    monkeypatch.setattr(
        type(engine), "grammar_compiler", property(lambda _self: compiler)
    )
    output = GenerationOutput(text="yes", finished=True, finish_reason="stop")
    engine.generate = AsyncMock(return_value=output)
    streamed_kwargs = []

    async def streamed(**kwargs):
        streamed_kwargs.append(kwargs)
        yield output

    engine.stream_generate = streamed
    pool = _mock_pool()
    pool.preload_pinned_models = AsyncMock()
    pool.check_ttl_expirations = AsyncMock()
    pool.shutdown = AsyncMock()
    pool.get_entry.return_value = None
    state = ServerState()
    state.engine_pool = pool
    monkeypatch.setattr(srv, "_server_state", state)
    monkeypatch.setattr(srv, "get_engine_for_model", AsyncMock(return_value=engine))
    monkeypatch.setattr(srv, "resolve_model_id", lambda name: name)
    monkeypatch.setattr(srv, "get_model_settings_for_request", lambda name: None)
    monkeypatch.setattr(srv, "validate_context_window", MagicMock())
    monkeypatch.setitem(
        srv.app.dependency_overrides, srv.verify_inference_api_key, lambda: True
    )
    body = {"model": "test-model", "prompt": "Yes or no:", "stream": stream}
    body[field_name] = gbnf

    with TestClient(srv.app, raise_server_exceptions=False) as client:
        response = client.post("/v1/completions", json=body)

    compiler.compile_grammar.assert_called_once_with(gbnf)
    if compile_error is not None:
        assert response.status_code == 400
        assert "Grammar compilation error" in response.text
        assert streamed_kwargs == []
        return
    assert response.status_code == 200, response.text
    generated = streamed_kwargs[0] if stream else engine.generate.call_args.kwargs
    assert generated["compiled_grammar"] is compiled


class TestModelsStatusSettings:
    @pytest.fixture(autouse=True)
    def setup_server_state(self):
        state = ServerState()
        with patch("omlx.server._server_state", state):
            self._state = state
            yield

    @staticmethod
    def _make_pool(tmp_path, entries: list[EngineEntry]):
        pool = srv.EnginePool()
        for entry in entries:
            pool._entries[entry.model_id] = entry
        return pool

    @staticmethod
    def _entry(
        tmp_path,
        model_id: str,
        *,
        model_type: str = "llm",
        engine_type: str = "batched",
        config_model_type: str = "qwen3",
    ) -> EngineEntry:
        return EngineEntry(
            model_id=model_id,
            model_path=str(tmp_path / model_id),
            model_type=model_type,
            engine_type=engine_type,
            estimated_size=0,
            config_model_type=config_model_type,
        )

    @staticmethod
    def _status_by_id() -> dict[str, dict[str, object]]:
        response = TestClient(app).get("/v1/models/status")
        assert response.status_code == 200
        return {model["id"]: model for model in response.json()["models"]}

    def test_reports_global_and_default_settings_with_sampling_parity(self, tmp_path):
        self._state.sampling = SamplingDefaults(
            temperature=0.7,
            top_p=0.9,
            top_k=40,
            repetition_penalty=1.05,
            force_sampling=False,
        )
        self._state.engine_pool = self._make_pool(
            tmp_path, [self._entry(tmp_path, "base-llm")]
        )
        self._state.settings_manager = ModelSettingsManager(tmp_path)

        model = self._status_by_id()["base-llm"]

        assert model["settings"] == {
            "temperature": 0.7,
            "top_p": 0.9,
            "top_k": 40,
            "min_p": 0.0,
            "repetition_penalty": 1.05,
            "presence_penalty": 0.0,
            "force_sampling": False,
            "max_tool_result_tokens": None,
            "specprefill_enabled": False,
            "specprefill_keep_pct": None,
            "chat_template_kwargs": None,
            "forced_ct_kwargs": None,
            "enable_thinking": None,
            "turboquant_kv_enabled": False,
            "turboquant_kv_bits": None,
            "mtp_enabled": False,
            "dflash_enabled": False,
        }
        assert model["settings_sources"] == {
            "temperature": "global",
            "top_p": "global",
            "top_k": "global",
            "min_p": "default",
            "repetition_penalty": "global",
            "presence_penalty": "default",
            "force_sampling": "default",
            "max_tool_result_tokens": "default",
            "specprefill_enabled": "default",
            "specprefill_keep_pct": "default",
            "chat_template_kwargs": "default",
            "forced_ct_kwargs": "default",
            "enable_thinking": "default",
            "turboquant_kv_enabled": "default",
            "turboquant_kv_bits": "default",
            "mtp_enabled": "default",
            "dflash_enabled": "default",
        }

        temp, top_p, top_k, rep_pen, min_p, pres_pen, *_ = get_sampling_params(
            None, None, model_id="base-llm"
        )
        assert (temp, top_p, top_k, rep_pen, min_p, pres_pen) == (
            model["settings"]["temperature"],
            model["settings"]["top_p"],
            model["settings"]["top_k"],
            model["settings"]["repetition_penalty"],
            model["settings"]["min_p"],
            model["settings"]["presence_penalty"],
        )

    def test_reports_per_model_overrides_and_exposed_profile_overlay(self, tmp_path):
        manager = ModelSettingsManager(tmp_path)
        manager.set_settings(
            "qwen-base",
            ModelSettings(
                temperature=0.6,
                top_p=0.85,
                top_k=20,
                min_p=0.05,
                repetition_penalty=1.1,
                presence_penalty=0.2,
                force_sampling=True,
                max_tool_result_tokens=4096,
                specprefill_enabled=True,
                specprefill_draft_model="draft",
                specprefill_keep_pct=0.35,
                chat_template_kwargs={"reasoning_effort": "medium"},
                forced_ct_kwargs=["reasoning_effort"],
                enable_thinking=False,
                turboquant_kv_enabled=True,
                turboquant_kv_bits=3.5,
                mtp_enabled=True,
            ),
        )
        manager.save_profile(
            model_id="qwen-base",
            name="fast",
            display_name="Fast",
            description=None,
            settings={
                "temperature": 0.2,
                "enable_thinking": True,
                "specprefill_keep_pct": 0.25,
                "turboquant_kv_bits": 4,
                "mtp_enabled": False,
                "dflash_enabled": True,
                "dflash_draft_model": "draft",
            },
            expose_as_model=True,
        )
        pool = self._make_pool(tmp_path, [self._entry(tmp_path, "qwen-base")])
        pool.apply_settings_overrides(manager)
        self._state.engine_pool = pool
        self._state.settings_manager = manager

        models = self._status_by_id()
        base = models["qwen-base"]
        profile = models["qwen-base:fast"]

        assert base["settings"] == {
            "temperature": 0.6,
            "top_p": 0.85,
            "top_k": 20,
            "min_p": 0.05,
            "repetition_penalty": 1.1,
            "presence_penalty": 0.2,
            "force_sampling": True,
            "max_tool_result_tokens": 4096,
            "specprefill_enabled": True,
            "specprefill_keep_pct": 0.35,
            "chat_template_kwargs": {"reasoning_effort": "medium"},
            "forced_ct_kwargs": ["reasoning_effort"],
            "enable_thinking": False,
            "turboquant_kv_enabled": True,
            "turboquant_kv_bits": 3.5,
            "mtp_enabled": True,
            "dflash_enabled": False,
        }
        assert all(
            base["settings_sources"][k] == "model"
            for k in base["settings"]
            if k != "dflash_enabled"
        )
        assert base["settings_sources"]["dflash_enabled"] == "default"

        assert profile["settings"]["temperature"] == 0.2
        assert profile["settings"]["top_p"] == 0.85
        assert profile["settings"]["enable_thinking"] is True
        assert profile["settings"]["specprefill_keep_pct"] == 0.25
        assert profile["settings"]["turboquant_kv_bits"] == 4.0
        assert profile["settings"]["mtp_enabled"] is False
        assert profile["settings"]["dflash_enabled"] is True
        assert profile["settings_sources"]["mtp_enabled"] == "default"
        assert profile["settings_sources"]["dflash_enabled"] == "model"

    def test_exposed_profile_on_aliased_base_model(self, tmp_path):
        manager = ModelSettingsManager(tmp_path)
        manager.set_settings(
            "qwen-base",
            ModelSettings(
                model_alias="gpt-4",
                temperature=0.8,
                turboquant_kv_enabled=False,
            ),
        )
        manager.save_profile(
            model_id="qwen-base",
            name="fast",
            display_name="Fast",
            description=None,
            settings={
                "temperature": 0.25,
                "turboquant_kv_enabled": True,
                "turboquant_kv_bits": 3.0,
            },
            expose_as_model=True,
        )
        pool = self._make_pool(tmp_path, [self._entry(tmp_path, "qwen-base")])
        pool.apply_settings_overrides(manager)
        self._state.engine_pool = pool
        self._state.settings_manager = manager

        profile = self._status_by_id()["gpt-4:fast"]
        assert profile["source_model_id"] == "qwen-base"
        assert profile["settings"]["temperature"] == 0.25
        assert profile["settings_sources"]["temperature"] == "model"
        assert profile["settings"]["turboquant_kv_enabled"] is True
        assert profile["settings"]["turboquant_kv_bits"] == 3.0
        assert profile["settings_sources"]["turboquant_kv_bits"] == "model"

    def test_force_sampling_and_ocr_top_k_precedence(self, tmp_path):
        manager = ModelSettingsManager(tmp_path)
        manager.set_settings(
            "forced-model", ModelSettings(force_sampling=True, temperature=0.0)
        )
        manager.set_settings("normal-model", ModelSettings(force_sampling=False))
        self._state.sampling = SamplingDefaults(top_k=50, force_sampling=True)
        self._state.engine_pool = self._make_pool(
            tmp_path,
            [
                self._entry(tmp_path, "forced-model"),
                self._entry(tmp_path, "normal-model"),
            ],
        )
        self._state.settings_manager = manager

        with patch("omlx.server._get_ocr_defaults", return_value={"top_k": 15}):
            forced_models = self._status_by_id()
            assert forced_models["forced-model"]["settings"]["force_sampling"] is True
            assert (
                forced_models["forced-model"]["settings_sources"]["force_sampling"]
                == "model"
            )
            assert forced_models["forced-model"]["settings"]["temperature"] == 0.0
            assert (
                forced_models["forced-model"]["settings_sources"]["temperature"]
                == "model"
            )
            assert forced_models["normal-model"]["settings"]["force_sampling"] is True
            assert (
                forced_models["normal-model"]["settings_sources"]["force_sampling"]
                == "global"
            )
            assert forced_models["normal-model"]["settings"]["top_k"] == 50
            assert (
                forced_models["normal-model"]["settings_sources"]["top_k"] == "global"
            )

            self._state.sampling = SamplingDefaults(top_k=50, force_sampling=False)
            unforced_models = self._status_by_id()
            assert unforced_models["normal-model"]["settings"]["top_k"] == 15
            assert (
                unforced_models["normal-model"]["settings_sources"]["top_k"]
                == "ocr_default"
            )
            assert unforced_models["forced-model"]["settings"]["top_k"] == 50
            assert (
                unforced_models["forced-model"]["settings_sources"]["top_k"]
                == "global"
            )

    def test_ocr_defaults_and_override_precedence(self, tmp_path):
        manager = ModelSettingsManager(tmp_path)
        manager.set_settings("glm-ocr-custom", ModelSettings(temperature=0.3))
        self._state.sampling = SamplingDefaults(temperature=0.8, repetition_penalty=1.0)
        self._state.engine_pool = self._make_pool(
            tmp_path,
            [
                self._entry(
                    tmp_path,
                    "glm-ocr",
                    model_type="vlm",
                    engine_type="vlm",
                    config_model_type="glm_ocr",
                ),
                self._entry(
                    tmp_path,
                    "glm-ocr-custom",
                    model_type="vlm",
                    engine_type="vlm",
                    config_model_type="glm_ocr",
                ),
            ],
        )
        self._state.settings_manager = manager

        models = self._status_by_id()

        default_ocr = models["glm-ocr"]
        assert default_ocr["settings"]["temperature"] == 0.0
        assert default_ocr["settings_sources"]["temperature"] == "ocr_default"
        assert default_ocr["settings"]["repetition_penalty"] == 1.1
        assert default_ocr["settings_sources"]["repetition_penalty"] == "ocr_default"
        assert default_ocr["settings"]["top_p"] == 0.95
        assert default_ocr["settings_sources"]["top_p"] == "global"

        custom_ocr = models["glm-ocr-custom"]
        assert custom_ocr["settings"]["temperature"] == 0.3
        assert custom_ocr["settings_sources"]["temperature"] == "model"
        assert custom_ocr["settings"]["repetition_penalty"] == 1.1
        assert custom_ocr["settings_sources"]["repetition_penalty"] == "ocr_default"

        temp, top_p, top_k, rep_pen, min_p, pres_pen, *_ = get_sampling_params(
            None, None, model_id="glm-ocr"
        )
        assert (temp, top_p, top_k, rep_pen, min_p, pres_pen) == (
            default_ocr["settings"]["temperature"],
            default_ocr["settings"]["top_p"],
            default_ocr["settings"]["top_k"],
            default_ocr["settings"]["repetition_penalty"],
            default_ocr["settings"]["min_p"],
            default_ocr["settings"]["presence_penalty"],
        )

    def test_chat_template_kwargs_and_thinking_precedence(self, tmp_path):
        manager = ModelSettingsManager(tmp_path)
        manager.set_settings(
            "toggle-wins",
            ModelSettings(
                chat_template_kwargs={
                    "enable_thinking": False,
                    "preserve_thinking": False,
                    "foo": 1,
                },
                enable_thinking=True,
                preserve_thinking=True,
            ),
        )
        manager.set_settings(
            "ct-only",
            ModelSettings(
                chat_template_kwargs={"enable_thinking": False},
                forced_ct_kwargs=["enable_thinking"],
            ),
        )
        manager.set_settings(
            "budget-auto",
            ModelSettings(thinking_budget_enabled=True, thinking_budget_tokens=2048),
        )
        manager.set_settings(
            "budget-suppressed",
            ModelSettings(
                thinking_budget_enabled=True,
                thinking_budget_tokens=2048,
                enable_thinking=False,
            ),
        )
        self._state.engine_pool = self._make_pool(
            tmp_path,
            [
                self._entry(tmp_path, "toggle-wins"),
                self._entry(tmp_path, "ct-only"),
                self._entry(tmp_path, "budget-auto"),
                self._entry(tmp_path, "budget-suppressed"),
            ],
        )
        self._state.settings_manager = manager

        models = self._status_by_id()

        toggle_wins = models["toggle-wins"]
        assert toggle_wins["settings"]["enable_thinking"] is True
        assert toggle_wins["settings_sources"]["enable_thinking"] == "model"
        assert toggle_wins["settings"]["chat_template_kwargs"] == {
            "enable_thinking": True,
            "preserve_thinking": True,
            "foo": 1,
        }

        ct_only = models["ct-only"]
        assert ct_only["settings"]["enable_thinking"] is False
        assert ct_only["settings_sources"]["enable_thinking"] == "model"
        assert ct_only["settings"]["chat_template_kwargs"] == {"enable_thinking": False}
        assert ct_only["settings"]["forced_ct_kwargs"] == ["enable_thinking"]

        budget_auto = models["budget-auto"]
        assert budget_auto["settings"]["enable_thinking"] is True
        assert budget_auto["settings_sources"]["enable_thinking"] == "model"
        assert budget_auto["settings"]["chat_template_kwargs"] is None
        assert budget_auto["settings_sources"]["chat_template_kwargs"] == "default"

        budget_suppressed = models["budget-suppressed"]
        assert budget_suppressed["settings"]["enable_thinking"] is False
        assert budget_suppressed["settings_sources"]["enable_thinking"] == "model"

    def test_disabled_subfields_nonpositive_tool_limit_and_specprefill_default(
        self, tmp_path
    ):
        manager = ModelSettingsManager(tmp_path)
        manager.set_settings(
            "stale-disabled",
            ModelSettings(
                max_tool_result_tokens=0,
                specprefill_enabled=False,
                specprefill_keep_pct=0.4,
                turboquant_kv_enabled=False,
                turboquant_kv_bits=2.5,
                chat_template_kwargs={},
                forced_ct_kwargs=[],
            ),
        )
        manager.set_settings(
            "specprefill-default",
            ModelSettings(
                specprefill_enabled=True,
                specprefill_draft_model="draft",
                specprefill_keep_pct=None,
            ),
        )
        self._state.engine_pool = self._make_pool(
            tmp_path,
            [
                self._entry(tmp_path, "stale-disabled"),
                self._entry(tmp_path, "specprefill-default"),
            ],
        )
        self._state.settings_manager = manager

        models = self._status_by_id()

        disabled = models["stale-disabled"]
        assert disabled["settings"]["max_tool_result_tokens"] is None
        assert disabled["settings_sources"]["max_tool_result_tokens"] == "default"
        assert disabled["settings"]["specprefill_enabled"] is False
        assert disabled["settings"]["specprefill_keep_pct"] is None
        assert disabled["settings_sources"]["specprefill_keep_pct"] == "default"
        assert disabled["settings"]["turboquant_kv_enabled"] is False
        assert disabled["settings"]["turboquant_kv_bits"] is None
        assert disabled["settings_sources"]["turboquant_kv_bits"] == "default"
        assert disabled["settings"]["chat_template_kwargs"] is None
        assert disabled["settings"]["forced_ct_kwargs"] is None

        sp_default = models["specprefill-default"]
        assert sp_default["settings"]["specprefill_enabled"] is True
        assert sp_default["settings_sources"]["specprefill_enabled"] == "model"
        assert sp_default["settings"]["specprefill_keep_pct"] == DEFAULT_KEEP_RATE
        assert sp_default["settings_sources"]["specprefill_keep_pct"] == "default"

    def test_features_without_a_draft_are_reported_off(self, tmp_path):
        manager = ModelSettingsManager(tmp_path)
        manager.set_settings(
            "no-draft", ModelSettings(dflash_enabled=True, specprefill_enabled=True)
        )
        manager.set_settings(
            "unsupported",
            ModelSettings(dflash_enabled=True, dflash_draft_model="draft"),
        )
        self._state.engine_pool = self._make_pool(
            tmp_path,
            [
                self._entry(tmp_path, "no-draft"),
                self._entry(tmp_path, "unsupported", config_model_type="llama"),
            ],
        )
        self._state.settings_manager = manager

        models = self._status_by_id()

        assert models["no-draft"]["settings"]["dflash_enabled"] is False
        assert models["no-draft"]["settings"]["specprefill_enabled"] is False
        assert models["no-draft"]["settings"]["specprefill_keep_pct"] is None
        assert models["unsupported"]["settings"]["dflash_enabled"] is False

    def test_conflicting_profile_keeps_other_models_available(self, tmp_path):
        manager = ModelSettingsManager(tmp_path)
        manager.set_settings("base", ModelSettings(mtp_enabled=True, max_tokens=512))
        manager.save_profile(
            model_id="base",
            name="fast",
            display_name="Fast",
            description=None,
            settings={"dflash_enabled": True},
            expose_as_model=True,
        )
        self._state.engine_pool = self._make_pool(
            tmp_path, [self._entry(tmp_path, "base")]
        )
        self._state.settings_manager = manager

        models = self._status_by_id()

        assert models["base:fast"]["settings"] is None
        assert models["base:fast"]["settings_sources"] is None
        assert models["base:fast"]["max_tokens"] == 512
        assert models["base"]["settings"]["mtp_enabled"] is True

    def test_markitdown_and_missing_settings_manager(self, tmp_path):
        gs = GlobalSettings()
        gs.integrations.markitdown_enabled = True
        gs.integrations.markitdown_expose_model = True
        self._state.global_settings = gs
        self._state.settings_manager = None
        self._state.engine_pool = self._make_pool(
            tmp_path, [self._entry(tmp_path, "no-sm-model")]
        )

        models = self._status_by_id()

        mkd = models[MARKITDOWN_MODEL_ID]
        assert mkd["max_context_window"] is None
        assert mkd["max_tokens"] is None
        assert mkd["is_favorite"] is False
        assert mkd["is_hidden"] is False
        assert mkd["settings"] is None
        assert mkd["settings_sources"] is None

        no_sm = models["no-sm-model"]
        assert no_sm["settings"]["temperature"] == 1.0
        assert no_sm["settings_sources"]["temperature"] == "global"
        assert no_sm["settings"]["min_p"] == 0.0
        assert no_sm["settings_sources"]["min_p"] == "default"


@pytest.mark.asyncio
async def test_download_refresh_assigns_default_when_none(tmp_path, monkeypatch):
    models = tmp_path / "models"
    models.mkdir()
    settings_dir = tmp_path / "settings"
    settings_dir.mkdir()
    manager = ModelSettingsManager(settings_dir)
    pool = srv.EnginePool()
    pool.discover_models([str(models)], [])

    state = ServerState()
    state.engine_pool = pool
    state.settings_manager = manager
    state.default_model = None
    monkeypatch.setattr(srv, "_server_state", state)

    model = models / "model-a"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"model_type": "llama"}))
    (model / "model.safetensors").write_bytes(b"0" * 1024)

    await srv._refresh_models_after_download()

    assert pool.get_model_ids() == ["model-a"]
    assert state.default_model == "model-a"
