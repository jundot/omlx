# SPDX-License-Identifier: Apache-2.0
"""
End-to-end streaming tests for oMLX server.

Tests streaming response formats for OpenAI and Anthropic APIs
using mock AsyncIterator without loading actual models.
"""

import json
import logging
import threading
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Dict, List, Optional

import pytest

from omlx.api.responses_models import ResponsesRequest
from omlx.engine.base import BaseEngine
from omlx.server import stream_responses_api
from omlx.server_metrics import ServerMetrics


@dataclass
class MockGenerationOutput:
    """Mock generation output for streaming tests."""

    text: str = ""
    tokens: List[int] = field(default_factory=list)
    prompt_tokens: int = 10
    completion_tokens: int = 0
    finish_reason: Optional[str] = None
    new_text: str = ""
    finished: bool = False
    tool_calls: Optional[List[Dict[str, Any]]] = None
    cached_tokens: int = 0
    generated_at: Optional[float] = None
    first_token_at: Optional[float] = None


class MockTokenizer:
    """Mock tokenizer for testing."""

    def __init__(self):
        self.eos_token_id = 2
        self.tool_parser = None

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        return [100 + i for i, _ in enumerate(text.split())]

    def decode(self, tokens: List[int], skip_special_tokens: bool = True) -> str:
        return f"<decoded:{len(tokens)} tokens>"

    def apply_chat_template(
        self, messages: List[Dict], tokenize: bool = False, **kwargs
    ) -> str:
        parts = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            parts.append(f"{role}: {content}")
        return "\n".join(parts)


class MockBaseEngine(BaseEngine):
    """Mock LLM engine with streaming support for testing."""

    def __init__(self, model_name: str = "test-model"):
        self._model_name = model_name
        self._tokenizer = MockTokenizer()
        self._model_type = "llama"
        self._supports_early_tool_call_streaming = False
        self.last_stream_output_finished = False
        # Configurable streaming responses
        self._stream_outputs: List[MockGenerationOutput] = []

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def tokenizer(self):
        return self._tokenizer

    @property
    def supports_early_tool_call_streaming(self) -> bool:
        return self._supports_early_tool_call_streaming

    @property
    def model_type(self) -> Optional[str]:
        return self._model_type

    @property
    def prefix_cache_enabled(self) -> bool:
        return False

    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        pass

    def set_stream_outputs(self, outputs: List[MockGenerationOutput]):
        """Set custom streaming outputs for testing."""
        self._stream_outputs = outputs

    async def generate(self, prompt: str, **kwargs) -> MockGenerationOutput:
        return MockGenerationOutput(
            text="Generated response.",
            completion_tokens=5,
            finish_reason="stop",
            finished=True,
        )

    async def stream_generate(self, prompt: str, **kwargs) -> AsyncIterator[MockGenerationOutput]:
        if self._stream_outputs:
            for output in self._stream_outputs:
                self.last_stream_output_finished = output.finished
                yield output
        else:
            yield MockGenerationOutput(
                text="Hello",
                new_text="Hello",
                completion_tokens=1,
                finished=False,
            )
            yield MockGenerationOutput(
                text="Hello world",
                new_text=" world",
                completion_tokens=2,
                finished=True,
                finish_reason="stop",
            )

    def count_chat_tokens(
        self, messages: List[Dict], tools=None, chat_template_kwargs=None, **kwargs
    ) -> int:
        prompt = self._tokenizer.apply_chat_template(messages, tokenize=False)
        return len(self._tokenizer.encode(prompt))

    async def chat(self, messages: List[Dict], **kwargs) -> MockGenerationOutput:
        return MockGenerationOutput(
            text="Chat response.",
            completion_tokens=5,
            finish_reason="stop",
            finished=True,
        )

    async def stream_chat(self, messages: List[Dict], **kwargs) -> AsyncIterator[MockGenerationOutput]:
        if self._stream_outputs:
            for output in self._stream_outputs:
                self.last_stream_output_finished = output.finished
                yield output
        else:
            yield MockGenerationOutput(
                text="Hi",
                new_text="Hi",
                completion_tokens=1,
                finished=False,
            )
            yield MockGenerationOutput(
                text="Hi there",
                new_text=" there",
                completion_tokens=2,
                finished=True,
                finish_reason="stop",
            )

    def get_stats(self) -> Dict[str, Any]:
        return {}

    def get_cache_stats(self) -> Optional[Dict[str, Any]]:
        return None


class MockEnginePool:
    """Mock engine pool for testing."""

    def __init__(self, engine: Optional[MockBaseEngine] = None):
        self._engine = engine or MockBaseEngine()
        self._models = [
            {"id": "test-model", "loaded": True, "pinned": False, "size": 1000000}
        ]
        self._entries: Dict[str, Any] = {}

    @property
    def model_count(self) -> int:
        return len(self._models)

    @property
    def loaded_model_count(self) -> int:
        return 1

    @property
    def max_model_memory(self) -> int:
        return 32 * 1024 * 1024 * 1024

    @property
    def current_model_memory(self) -> int:
        return 1000000

    def get_entry(self, model_id: str):
        return self._entries.get(model_id)

    def resolve_model_id(self, model_id_or_alias, settings_manager=None):
        return model_id_or_alias

    def get_model_ids(self) -> List[str]:
        return [m["id"] for m in self._models]

    def get_status(self) -> Dict[str, Any]:
        return {"models": self._models}

    async def get_engine(self, model_id: str, _lease: bool = False):
        return self._engine

    async def release_engine(self, model_id: str) -> None:
        return None


def parse_sse_events(response_text: str) -> List[Dict]:
    """Parse SSE events from response text."""
    events = []
    for line in response_text.strip().split("\n"):
        if line.startswith("data: "):
            data = line[6:]  # Remove "data: " prefix
            if data == "[DONE]":
                events.append({"done": True})
            else:
                try:
                    events.append(json.loads(data))
                except json.JSONDecodeError:
                    pass
    return events


class TestOpenAIStreamingFormat:
    """Tests for OpenAI streaming response format (SSE)."""

    @pytest.fixture
    def mock_engine(self):
        """Create mock engine."""
        return MockBaseEngine()

    @pytest.fixture
    def mock_engine_pool(self, mock_engine):
        """Create mock engine pool."""
        return MockEnginePool(mock_engine)

    @pytest.fixture
    def client(self, mock_engine_pool):
        """Create test client with mocked state."""
        from fastapi.testclient import TestClient
        from omlx.server import app, _server_state

        original_pool = _server_state.engine_pool
        original_default = _server_state.default_model

        _server_state.engine_pool = mock_engine_pool
        _server_state.default_model = "test-model"

        yield TestClient(app)

        _server_state.engine_pool = original_pool
        _server_state.default_model = original_default

    @pytest.mark.slow
    @pytest.mark.integration
    def test_chat_completion_streaming_format(self, client):
        """Test that streaming chat completion returns SSE format."""
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "Hello"}],
                "stream": True,
            },
        )

        assert response.status_code == 200
        assert "text/event-stream" in response.headers["content-type"]

    @pytest.mark.slow
    @pytest.mark.integration
    def test_chat_completion_streaming_events(self, client):
        """Test streaming events structure."""
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "Hello"}],
                "stream": True,
            },
        )

        assert response.status_code == 200
        events = parse_sse_events(response.text)

        # Should have at least one content event and a [DONE] event
        assert len(events) >= 2

        # Check that last event is DONE
        assert events[-1].get("done") is True

        # Check structure of first chunk
        first_chunk = events[0]
        assert "id" in first_chunk
        assert first_chunk["object"] == "chat.completion.chunk"
        assert "choices" in first_chunk

    @pytest.mark.slow
    @pytest.mark.integration
    def test_chat_completion_streaming_role_in_first_chunk(self, client):
        """Test that first chunk contains role."""
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "Test"}],
                "stream": True,
            },
        )

        events = parse_sse_events(response.text)
        non_done_events = [e for e in events if not e.get("done")]

        if non_done_events:
            first_chunk = non_done_events[0]
            # First chunk should have role in delta
            assert "choices" in first_chunk
            delta = first_chunk["choices"][0].get("delta", {})
            assert delta.get("role") == "assistant"

    @pytest.mark.slow
    @pytest.mark.integration
    def test_completion_streaming_format(self, client):
        """Test that streaming completion returns SSE format."""
        response = client.post(
            "/v1/completions",
            json={
                "model": "test-model",
                "prompt": "Hello",
                "stream": True,
            },
        )

        assert response.status_code == 200
        assert "text/event-stream" in response.headers["content-type"]

    @pytest.mark.slow
    @pytest.mark.integration
    def test_completion_streaming_events(self, client):
        """Test completion streaming events structure."""
        response = client.post(
            "/v1/completions",
            json={
                "model": "test-model",
                "prompt": "Once upon a time",
                "stream": True,
            },
        )

        events = parse_sse_events(response.text)

        # Should have events and end with DONE
        assert len(events) >= 2
        assert events[-1].get("done") is True

        # Check first content event structure
        first_chunk = events[0]
        assert first_chunk["object"] == "text_completion"
        assert "choices" in first_chunk
        assert "text" in first_chunk["choices"][0]


class TestAnthropicStreamingFormat:
    """Tests for Anthropic streaming response format (SSE events)."""

    @pytest.fixture
    def mock_engine(self):
        """Create mock engine."""
        return MockBaseEngine()

    @pytest.fixture
    def mock_engine_pool(self, mock_engine):
        """Create mock engine pool."""
        return MockEnginePool(mock_engine)

    @pytest.fixture
    def client(self, mock_engine_pool):
        """Create test client with mocked state."""
        from fastapi.testclient import TestClient
        from omlx.server import app, _server_state

        original_pool = _server_state.engine_pool
        original_default = _server_state.default_model

        _server_state.engine_pool = mock_engine_pool
        _server_state.default_model = "test-model"

        yield TestClient(app)

        _server_state.engine_pool = original_pool
        _server_state.default_model = original_default

    @pytest.mark.slow
    @pytest.mark.integration
    def test_anthropic_streaming_format(self, client):
        """Test that Anthropic streaming returns SSE format."""
        response = client.post(
            "/v1/messages",
            json={
                "model": "test-model",
                "max_tokens": 1024,
                "messages": [{"role": "user", "content": "Hello"}],
                "stream": True,
            },
        )

        assert response.status_code == 200
        assert "text/event-stream" in response.headers["content-type"]

    @pytest.mark.slow
    @pytest.mark.integration
    def test_anthropic_streaming_event_order(self, client):
        """Test Anthropic streaming event order."""
        response = client.post(
            "/v1/messages",
            json={
                "model": "test-model",
                "max_tokens": 1024,
                "messages": [{"role": "user", "content": "Hi"}],
                "stream": True,
            },
        )

        events = parse_sse_events(response.text)
        non_done_events = [e for e in events if not e.get("done")]

        if len(non_done_events) >= 3:
            # Check event type order
            event_types = [e.get("type") for e in non_done_events]

            # Should start with message_start
            assert "message_start" in event_types

            # Should have content_block_start
            assert "content_block_start" in event_types

            # Should end with message_stop
            assert "message_stop" in event_types

    @pytest.mark.slow
    @pytest.mark.integration
    def test_anthropic_message_start_event(self, client):
        """Test Anthropic message_start event structure."""
        response = client.post(
            "/v1/messages",
            json={
                "model": "test-model",
                "max_tokens": 1024,
                "messages": [{"role": "user", "content": "Test"}],
                "stream": True,
            },
        )

        events = parse_sse_events(response.text)
        message_start = None
        for event in events:
            if event.get("type") == "message_start":
                message_start = event
                break

        assert message_start is not None
        assert "message" in message_start

    @pytest.mark.slow
    @pytest.mark.integration
    def test_anthropic_message_delta_event(self, client):
        """Test Anthropic message_delta event has stop_reason."""
        response = client.post(
            "/v1/messages",
            json={
                "model": "test-model",
                "max_tokens": 1024,
                "messages": [{"role": "user", "content": "Quick test"}],
                "stream": True,
            },
        )

        events = parse_sse_events(response.text)
        message_delta = None
        for event in events:
            if event.get("type") == "message_delta":
                message_delta = event
                break

        if message_delta:
            assert "delta" in message_delta
            assert "usage" in message_delta


class TestStreamingHelperFunctions:
    """Tests for streaming helper functions in server module."""

    @pytest.mark.asyncio
    async def test_stream_completion_yields_sse(self):
        """Test stream_completion yields SSE formatted strings."""
        from omlx.server import stream_completion
        from omlx.api.openai_models import CompletionRequest

        engine = MockBaseEngine()
        request = CompletionRequest(model="test-model", prompt="Hello", stream=True)

        events = []
        async for event in stream_completion(engine, "Hello", request):
            events.append(event)

        # Should have content events and DONE
        assert len(events) >= 2
        assert events[-1] == "data: [DONE]\n\n"

        # Check SSE format
        for event in events[:-1]:
            assert event.startswith("data: ")
            assert event.endswith("\n\n")

    @pytest.mark.asyncio
    async def test_stream_completion_json_content(self):
        """Test stream_completion events contain valid JSON."""
        from omlx.server import stream_completion
        from omlx.api.openai_models import CompletionRequest

        engine = MockBaseEngine()
        request = CompletionRequest(
            model="test-model",
            prompt="Test",
            stream=True,
            stream_options={"include_usage": True},
        )

        event_ids = set()
        async for event in stream_completion(engine, "Test", request):
            if event != "data: [DONE]\n\n":
                json_str = event[6:-2]  # Remove "data: " and "\n\n"
                data = json.loads(json_str)
                assert "id" in data
                assert "model" in data
                assert "choices" in data
                event_ids.add(data["id"])

        assert len(event_ids) == 1

    @pytest.mark.asyncio
    async def test_stream_chat_completion_yields_sse(self):
        """Test stream_chat_completion yields SSE formatted strings."""
        from omlx.server import stream_chat_completion
        from omlx.api.openai_models import ChatCompletionRequest, Message

        engine = MockBaseEngine()
        request = ChatCompletionRequest(
            model="test-model",
            messages=[Message(role="user", content="Hi")],
            stream=True,
        )

        events = []
        messages = [{"role": "user", "content": "Hi"}]
        async for event in stream_chat_completion(
            engine, messages, request, max_tokens=256, temperature=0.7, top_p=0.9, top_k=40
        ):
            events.append(event)

        assert len(events) >= 2
        assert events[-1] == "data: [DONE]\n\n"

    @pytest.mark.asyncio
    async def test_stream_chat_completion_first_chunk_has_role(self):
        """Test first streaming chunk has assistant role."""
        from omlx.server import stream_chat_completion
        from omlx.api.openai_models import ChatCompletionRequest, Message

        engine = MockBaseEngine()
        request = ChatCompletionRequest(
            model="test-model",
            messages=[Message(role="user", content="Hello")],
            stream=True,
        )

        first_event = None
        messages = [{"role": "user", "content": "Hello"}]
        async for event in stream_chat_completion(
            engine, messages, request, max_tokens=256, temperature=0.7, top_p=0.9, top_k=40
        ):
            if event != "data: [DONE]\n\n":
                first_event = event
                break

        assert first_event is not None
        json_str = first_event[6:-2]
        data = json.loads(json_str)
        assert data["choices"][0]["delta"].get("role") == "assistant"

    @pytest.mark.asyncio
    async def test_stream_completion_summary_log_names_the_model(self, caplog):
        """The per-request summary must identify the serving model.

        With several models loaded, interleaved summaries are otherwise
        unattributable.
        """
        from omlx.api.openai_models import CompletionRequest
        from omlx.server import stream_completion

        engine = MockBaseEngine()
        request = CompletionRequest(model="my-alias", prompt="Hello", stream=True)

        with caplog.at_level("INFO", logger="omlx.server"):
            async for _ in stream_completion(
                engine,
                "Hello",
                request,
                resolved_model="real-model-id",
            ):
                pass

        summaries = [r.message for r in caplog.records if "Completion: " in r.message]
        assert summaries, "no completion summary was logged"
        assert "model=real-model-id" in summaries[-1]
        assert "model=my-alias" not in summaries[-1]

    @pytest.mark.asyncio
    async def test_stream_chat_summary_log_names_resolved_model(self, caplog):
        """The summary reports the resolved model, not the requested alias."""
        from omlx.api.openai_models import ChatCompletionRequest, Message
        from omlx.server import stream_chat_completion

        engine = MockBaseEngine()
        request = ChatCompletionRequest(
            model="my-alias",
            messages=[Message(role="user", content="Hi")],
            stream=True,
        )

        messages = [{"role": "user", "content": "Hi"}]
        with caplog.at_level("INFO", logger="omlx.server"):
            async for _ in stream_chat_completion(
                engine,
                messages,
                request,
                max_tokens=256,
                temperature=0.7,
                top_p=0.9,
                top_k=40,
                resolved_model="real-model-id",
            ):
                pass

        summaries = [
            r.message for r in caplog.records if "Chat completion: " in r.message
        ]
        assert summaries, "no chat completion summary was logged"
        assert "model=real-model-id" in summaries[-1]
        assert "model=my-alias" not in summaries[-1]

    @pytest.mark.asyncio
    async def test_stream_chat_completion_prompt_opened_thinking_streams_as_reasoning(self):
        """If the rendered prompt opens <think>, initial deltas are reasoning."""
        from omlx.api.openai_models import ChatCompletionRequest, Message
        from omlx.server import stream_chat_completion

        class PromptOpenedThinkingTokenizer(MockTokenizer):
            think_start = "<think>"
            think_end = "</think>"
            think_start_id = 999
            think_end_id = 998
            unk_token_id = -1

            def convert_tokens_to_ids(self, token: str):
                if token == self.think_start:
                    return self.think_start_id
                if token == self.think_end:
                    return self.think_end_id
                return self.unk_token_id

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                ids = [101]
                if text.rstrip().endswith(self.think_start):
                    ids.append(self.think_start_id)
                return ids

            def apply_chat_template(
                self, messages: list[dict], tokenize: bool = False, **kwargs
            ) -> str:
                return "user: Hi\nassistant:<think>"

        engine = MockBaseEngine()
        engine._tokenizer = PromptOpenedThinkingTokenizer()
        engine.set_stream_outputs([
            MockGenerationOutput(
                text="Need to inspect first.",
                new_text="Need to inspect first.",
                completion_tokens=1,
                finished=False,
            ),
            MockGenerationOutput(
                text="Need to inspect first.</think>Done.",
                new_text="</think>Done.",
                completion_tokens=2,
                finished=True,
                finish_reason="stop",
            ),
        ])

        request = ChatCompletionRequest(
            model="test-model",
            messages=[Message(role="user", content="Hi")],
            stream=True,
        )

        payloads = []
        messages = [{"role": "user", "content": "Hi"}]
        async for event in stream_chat_completion(
            engine,
            messages,
            request,
            max_tokens=256,
            temperature=0.7,
            top_p=0.9,
            top_k=40,
        ):
            if event.startswith("data: {"):
                payloads.append(json.loads(event[6:-2]))

        reasoning_deltas = []
        content_deltas = []
        for payload in payloads:
            choices = payload.get("choices", [])
            if not choices:
                continue
            delta = choices[0].get("delta", {})
            if delta.get("reasoning_content"):
                reasoning_deltas.append(delta["reasoning_content"])
            if delta.get("content"):
                content_deltas.append(delta["content"])

        assert "".join(reasoning_deltas) == "Need to inspect first."
        assert content_deltas == ["Done."]

    @pytest.mark.asyncio
    async def test_stream_chat_completion_partial_prompt_opened_thinking(self):
        """Partial-mode prompt detection must mirror continue_final_message."""
        from omlx.api.openai_models import ChatCompletionRequest, Message
        from omlx.server import stream_chat_completion

        class PartialThinkingTokenizer(MockTokenizer):
            think_start = "<think>"
            think_end = "</think>"
            think_start_id = 999
            think_end_id = 998
            unk_token_id = -1

            def __init__(self):
                super().__init__()
                self.template_kwargs = None

            def convert_tokens_to_ids(self, token: str):
                if token == self.think_start:
                    return self.think_start_id
                if token == self.think_end:
                    return self.think_end_id
                return self.unk_token_id

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                ids = [101]
                if text.rstrip().endswith(self.think_start):
                    ids.append(self.think_start_id)
                return ids

            def apply_chat_template(
                self, messages: list[dict], tokenize: bool = False, **kwargs
            ) -> str:
                self.template_kwargs = dict(kwargs)
                assert all("partial" not in message for message in messages)
                if (
                    kwargs.get("add_generation_prompt") is False
                    and kwargs.get("continue_final_message") is True
                ):
                    return "user: Hi\nassistant:<think>"
                return "user: Hi\nassistant:"

        engine = MockBaseEngine()
        engine._tokenizer = PartialThinkingTokenizer()
        engine.set_stream_outputs([
            MockGenerationOutput(
                text="Hidden reasoning.",
                new_text="Hidden reasoning.",
                completion_tokens=1,
                finished=False,
            ),
            MockGenerationOutput(
                text="Hidden reasoning.</think>Visible.",
                new_text="</think>Visible.",
                completion_tokens=2,
                finished=True,
                finish_reason="stop",
            ),
        ])

        request = ChatCompletionRequest(
            model="test-model",
            messages=[
                Message(role="user", content="Hi"),
                Message(role="assistant", content="", partial=True),
            ],
            stream=True,
        )

        payloads = []
        messages = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "", "partial": True},
        ]
        async for event in stream_chat_completion(
            engine,
            messages,
            request,
            max_tokens=256,
            temperature=0.7,
            top_p=0.9,
            top_k=40,
            is_partial=True,
        ):
            if event.startswith("data: {"):
                payloads.append(json.loads(event[6:-2]))

        reasoning_deltas = []
        content_deltas = []
        for payload in payloads:
            choices = payload.get("choices", [])
            if not choices:
                continue
            delta = choices[0].get("delta", {})
            if delta.get("reasoning_content"):
                reasoning_deltas.append(delta["reasoning_content"])
            if delta.get("content"):
                content_deltas.append(delta["content"])

        assert engine.tokenizer.template_kwargs["add_generation_prompt"] is False
        assert engine.tokenizer.template_kwargs["continue_final_message"] is True
        assert messages[-1]["partial"] is True
        assert "".join(reasoning_deltas) == "Hidden reasoning."
        assert content_deltas == ["Visible."]

    @pytest.mark.asyncio
    async def test_stream_chat_completion_with_tools_streams_content_incrementally(self):
        """Tool availability must not force full buffering of normal text deltas."""
        from omlx.server import stream_chat_completion
        from omlx.api.openai_models import ChatCompletionRequest, Message

        engine = MockBaseEngine()
        engine.set_stream_outputs([
            MockGenerationOutput(
                text="Hello",
                new_text="Hello",
                completion_tokens=1,
                finished=False,
            ),
            MockGenerationOutput(
                text="Hello world",
                new_text=" world",
                completion_tokens=2,
                finished=True,
                finish_reason="stop",
            ),
        ])

        tools = [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }]

        request = ChatCompletionRequest(
            model="test-model",
            messages=[Message(role="user", content="Hi")],
            stream=True,
            tools=tools,
        )

        events = []
        messages = [{"role": "user", "content": "Hi"}]
        async for event in stream_chat_completion(
            engine,
            messages,
            request,
            max_tokens=256,
            temperature=0.7,
            top_p=0.9,
            top_k=40,
            tools=tools,
        ):
            events.append(event)

        payloads = [
            json.loads(event[6:-2])
            for event in events
            if event.startswith("data: {")
        ]
        content_deltas = [
            payload["choices"][0].get("delta", {}).get("content")
            for payload in payloads
            if payload.get("choices")
        ]
        content_deltas = [delta for delta in content_deltas if delta]

        # With two streamed model outputs, we expect two incremental content chunks,
        # not one buffered chunk emitted only at completion.
        assert content_deltas == ["Hello", " world"]

    @pytest.mark.asyncio
    async def test_stream_chat_completion_sanitizes_tool_call_markup_inside_reasoning(self):
        """Reasoning deltas should keep prose while suppressing tool-call markup."""
        from omlx.server import stream_chat_completion
        from omlx.api.openai_models import ChatCompletionRequest, Message

        engine = MockBaseEngine()
        engine.set_stream_outputs([
            MockGenerationOutput(
                text="<think>Need to inspect first.",
                new_text="<think>Need to inspect first.",
                completion_tokens=1,
                finished=False,
            ),
            MockGenerationOutput(
                text=(
                    "<think>Need to inspect first."
                    '<tool_call>{"name":"get_weather","arguments":{"city":"SF"}}</tool_call>'
                    "Then continue.</think>"
                ),
                new_text=(
                    '<tool_call>{"name":"get_weather","arguments":{"city":"SF"}}</tool_call>'
                    "Then continue.</think>"
                ),
                completion_tokens=2,
                finished=True,
                finish_reason="stop",
                tool_calls=None,
            ),
        ])

        tools = [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }]

        request = ChatCompletionRequest(
            model="test-model",
            messages=[Message(role="user", content="Hi")],
            stream=True,
            tools=tools,
        )

        events = []
        messages = [{"role": "user", "content": "Hi"}]
        async for event in stream_chat_completion(
            engine,
            messages,
            request,
            max_tokens=256,
            temperature=0.7,
            top_p=0.9,
            top_k=40,
            tools=tools,
        ):
            events.append(event)

        payloads = [
            json.loads(event[6:-2])
            for event in events
            if event.startswith("data: {")
        ]

        reasoning_deltas = []
        content_deltas = []
        tool_call_deltas = []
        finish_reasons = []
        for payload in payloads:
            choices = payload.get("choices", [])
            if not choices:
                continue
            choice = choices[0]
            delta = choice.get("delta", {})
            reasoning = delta.get("reasoning_content")
            if reasoning:
                reasoning_deltas.append(reasoning)
            content = delta.get("content")
            if content:
                content_deltas.append(content)
            if delta.get("tool_calls"):
                tool_call_deltas.extend(delta["tool_calls"])
            finish_reason = choice.get("finish_reason")
            if finish_reason:
                finish_reasons.append(finish_reason)

        streamed_reasoning = "".join(reasoning_deltas)
        assert "<tool_call>" not in streamed_reasoning
        assert "</tool_call>" not in streamed_reasoning
        assert "Need to inspect first." in streamed_reasoning
        assert "Then continue." in streamed_reasoning
        assert content_deltas == []
        assert len(tool_call_deltas) == 1
        assert tool_call_deltas[0]["function"]["name"] == "get_weather"
        assert json.loads(tool_call_deltas[0]["function"]["arguments"]) == {"city": "SF"}
        assert "tool_calls" in finish_reasons

    @pytest.mark.asyncio
    async def test_stream_chat_completion_sanitizes_fragmented_reasoning_tool_call_markup(self):
        """Fragmented tool-call tags inside reasoning should never leak to the client."""
        from omlx.server import stream_chat_completion
        from omlx.api.openai_models import ChatCompletionRequest, Message

        engine = MockBaseEngine()
        engine.set_stream_outputs([
            MockGenerationOutput(
                text="<think>Need to inspect ",
                new_text="<think>Need to inspect ",
                completion_tokens=1,
                finished=False,
            ),
            MockGenerationOutput(
                text="<tool_",
                new_text="<tool_",
                completion_tokens=2,
                finished=False,
            ),
            MockGenerationOutput(
                text='call>{"name":"get_weather","arguments":{"city":"SF"}}',
                new_text='call>{"name":"get_weather","arguments":{"city":"SF"}}',
                completion_tokens=3,
                finished=False,
            ),
            MockGenerationOutput(
                text="</tool_call></think>",
                new_text="</tool_call></think>",
                completion_tokens=4,
                finished=True,
                finish_reason="stop",
                tool_calls=None,
            ),
        ])

        tools = [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }]

        request = ChatCompletionRequest(
            model="test-model",
            messages=[Message(role="user", content="Hi")],
            stream=True,
            tools=tools,
        )

        events = []
        messages = [{"role": "user", "content": "Hi"}]
        async for event in stream_chat_completion(
            engine,
            messages,
            request,
            max_tokens=256,
            temperature=0.7,
            top_p=0.9,
            top_k=40,
            tools=tools,
        ):
            events.append(event)

        payloads = [
            json.loads(event[6:-2])
            for event in events
            if event.startswith("data: {")
        ]

        reasoning_deltas = []
        tool_call_deltas = []
        finish_reasons = []
        for payload in payloads:
            choices = payload.get("choices", [])
            if not choices:
                continue
            choice = choices[0]
            delta = choice.get("delta", {})
            reasoning = delta.get("reasoning_content")
            if reasoning:
                reasoning_deltas.append(reasoning)
            if delta.get("tool_calls"):
                tool_call_deltas.extend(delta["tool_calls"])
            finish_reason = choice.get("finish_reason")
            if finish_reason:
                finish_reasons.append(finish_reason)

        streamed_reasoning = "".join(reasoning_deltas)
        assert "<tool_" not in streamed_reasoning
        assert "<tool_call>" not in streamed_reasoning
        assert "</tool_call>" not in streamed_reasoning
        assert streamed_reasoning.strip() == "Need to inspect"
        assert len(tool_call_deltas) == 1
        assert tool_call_deltas[0]["function"]["name"] == "get_weather"
        assert json.loads(tool_call_deltas[0]["function"]["arguments"]) == {"city": "SF"}
        assert "tool_calls" in finish_reasons

    @pytest.mark.asyncio
    async def test_stream_anthropic_messages_sanitizes_tool_call_markup_inside_thinking(self):
        """Anthropic thinking blocks should hide raw tool-call markup and emit tool_use."""
        from omlx.server import stream_anthropic_messages
        from omlx.api.anthropic_models import MessagesRequest

        engine = MockBaseEngine()
        engine.set_stream_outputs([
            MockGenerationOutput(
                text="<think>Need to inspect first.",
                new_text="<think>Need to inspect first.",
                completion_tokens=1,
                finished=False,
            ),
            MockGenerationOutput(
                text=(
                    "<think>Need to inspect first."
                    '<tool_call>{"name":"get_weather","arguments":{"city":"SF"}}</tool_call>'
                    "Then continue.</think>"
                ),
                new_text=(
                    '<tool_call>{"name":"get_weather","arguments":{"city":"SF"}}</tool_call>'
                    "Then continue.</think>"
                ),
                completion_tokens=2,
                finished=True,
                finish_reason="stop",
                tool_calls=None,
            ),
        ])

        anthropic_tools = [{
            "name": "get_weather",
            "description": "Get weather",
            "input_schema": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        }]
        internal_tools = [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }]

        request = MessagesRequest(
            model="test-model",
            max_tokens=256,
            messages=[{"role": "user", "content": "Hi"}],
            stream=True,
            tools=anthropic_tools,
        )

        events = []
        messages = [{"role": "user", "content": "Hi"}]
        async for event in stream_anthropic_messages(
            engine,
            messages,
            request,
            max_tokens=256,
            temperature=0.7,
            top_p=0.9,
            top_k=40,
            tools=internal_tools,
        ):
            events.append(event)

        parsed_events = []
        for event in events:
            for line in event.split("\n"):
                if line.startswith("data: "):
                    try:
                        parsed_events.append(json.loads(line[6:]))
                    except json.JSONDecodeError:
                        pass

        thinking_deltas = []
        tool_use_blocks = []
        block_start_indices = []
        stop_reasons = []
        for event in parsed_events:
            if event.get("type") == "content_block_delta":
                delta = event.get("delta", {})
                if delta.get("type") == "thinking_delta":
                    thinking_deltas.append(delta["thinking"])
            elif event.get("type") == "content_block_start":
                block_start_indices.append(event["index"])
                content_block = event.get("content_block", {})
                if content_block.get("type") == "tool_use":
                    tool_use_blocks.append(content_block)
            elif event.get("type") == "message_delta":
                stop_reason = event.get("delta", {}).get("stop_reason")
                if stop_reason:
                    stop_reasons.append(stop_reason)

        streamed_thinking = "".join(thinking_deltas)
        assert "<tool_call>" not in streamed_thinking
        assert "</tool_call>" not in streamed_thinking
        assert "Need to inspect first." in streamed_thinking
        assert "Then continue." in streamed_thinking
        assert block_start_indices == list(range(len(block_start_indices)))
        assert len(tool_use_blocks) == 1
        assert tool_use_blocks[0]["name"] == "get_weather"
        assert "tool_use" in stop_reasons

    @pytest.mark.asyncio
    async def test_stream_anthropic_messages_starts_parser_when_prompt_opens_thinking(self):
        """Prompt-opened thinking must stream as thinking, not public text."""
        from omlx.server import stream_anthropic_messages
        from omlx.api.anthropic_models import MessagesRequest

        class PromptOpenedThinkingTokenizer(MockTokenizer):
            think_start = "<think>"
            think_end = "</think>"
            think_start_id = 9001
            think_end_id = 9002

            def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
                if text.rstrip().endswith(self.think_start):
                    return [101, self.think_start_id]
                return [101]

            def apply_chat_template(
                self, messages: List[Dict], tokenize: bool = False, **kwargs
            ) -> str:
                return "system: hidden\nuser: hi\nassistant:<think>"

        engine = MockBaseEngine()
        engine._tokenizer = PromptOpenedThinkingTokenizer()
        engine.set_stream_outputs([
            MockGenerationOutput(
                text="The user asked a simple informational question.</think>",
                new_text="The user asked a simple informational question.</think>",
                completion_tokens=1,
                finished=False,
            ),
            MockGenerationOutput(
                text=(
                    "The user asked a simple informational question.</think>"
                    "Visible answer."
                ),
                new_text="Visible answer.",
                completion_tokens=2,
                finished=True,
                finish_reason="stop",
            ),
        ])

        request = MessagesRequest(
            model="test-model",
            max_tokens=256,
            messages=[{"role": "user", "content": "Hi"}],
            stream=True,
        )

        events = []
        async for event in stream_anthropic_messages(
            engine,
            [{"role": "user", "content": "Hi"}],
            request,
            max_tokens=256,
            temperature=0.7,
            top_p=0.9,
            top_k=40,
        ):
            events.append(event)

        parsed_events = []
        for event in events:
            for line in event.split("\n"):
                if line.startswith("data: "):
                    parsed_events.append(json.loads(line[6:]))

        thinking_deltas = []
        text_deltas = []
        for event in parsed_events:
            if event.get("type") != "content_block_delta":
                continue
            delta = event.get("delta", {})
            if delta.get("type") == "thinking_delta":
                thinking_deltas.append(delta["thinking"])
            elif delta.get("type") == "text_delta":
                text_deltas.append(delta["text"])

        streamed_thinking = "".join(thinking_deltas)
        streamed_text = "".join(text_deltas)
        assert "The user asked a simple informational question." in streamed_thinking
        assert "The user asked a simple informational question." not in streamed_text
        assert streamed_text == "Visible answer."

    @pytest.mark.asyncio
    async def test_anthropic_tool_only_stream_starts_with_tool_use_block(self):
        """A tool-only response should not emit an empty text block before tool_use."""
        from omlx.server import stream_anthropic_messages
        from omlx.api.anthropic_models import MessagesRequest

        engine = MockBaseEngine()
        engine.set_stream_outputs([
            MockGenerationOutput(
                text="",
                new_text="",
                completion_tokens=1,
                finished=True,
                finish_reason="tool_calls",
                tool_calls=[{
                    "name": "get_weather",
                    "arguments": "{\"city\":\"SF\"}",
                }],
            ),
        ])

        anthropic_tools = [{
            "name": "get_weather",
            "description": "Get weather",
            "input_schema": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        }]
        internal_tools = [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": anthropic_tools[0]["input_schema"],
            },
        }]
        request = MessagesRequest(
            model="test-model",
            max_tokens=256,
            messages=[{"role": "user", "content": "Hi"}],
            stream=True,
            tools=anthropic_tools,
        )

        events = []
        async for event in stream_anthropic_messages(
            engine,
            [{"role": "user", "content": "Hi"}],
            request,
            max_tokens=256,
            temperature=0.7,
            top_p=0.9,
            top_k=40,
            tools=internal_tools,
        ):
            events.append(event)

        parsed_events = []
        for event in events:
            for line in event.split("\n"):
                if line.startswith("data: "):
                    parsed_events.append(json.loads(line[6:]))

        block_starts = [
            event
            for event in parsed_events
            if event.get("type") == "content_block_start"
        ]
        assert block_starts[0]["index"] == 0
        assert block_starts[0]["content_block"]["type"] == "tool_use"
        assert all(
            event["content_block"]["type"] != "text"
            for event in block_starts
        )

    @pytest.mark.asyncio
    async def test_stream_chat_completion_with_tools_and_tool_calls_keeps_prior_content(self):
        """A tool_call finish should end the turn, not suppress already-generated text."""
        from omlx.server import stream_chat_completion
        from omlx.api.openai_models import ChatCompletionRequest, Message

        engine = MockBaseEngine()
        engine.set_stream_outputs([
            MockGenerationOutput(
                text="Let me check that for you.",
                new_text="Let me check that for you.",
                completion_tokens=1,
                finished=False,
            ),
            MockGenerationOutput(
                text="Let me check that for you.",
                new_text="",
                completion_tokens=1,
                finished=True,
                finish_reason="tool_calls",
                tool_calls=[{
                    "name": "get_weather",
                    "arguments": "{\"city\":\"SF\"}",
                }],
            ),
        ])

        tools = [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }]

        request = ChatCompletionRequest(
            model="test-model",
            messages=[Message(role="user", content="Hi")],
            stream=True,
            tools=tools,
        )

        events = []
        messages = [{"role": "user", "content": "Hi"}]
        async for event in stream_chat_completion(
            engine,
            messages,
            request,
            max_tokens=256,
            temperature=0.7,
            top_p=0.9,
            top_k=40,
            tools=tools,
        ):
            events.append(event)

        payloads = [
            json.loads(event[6:-2])
            for event in events
            if event.startswith("data: {")
        ]
        content_deltas = []
        saw_tool_call_delta = False
        finish_reasons = []

        for payload in payloads:
            choices = payload.get("choices", [])
            if not choices:
                continue
            choice = choices[0]
            delta = choice.get("delta", {})
            content = delta.get("content")
            if content:
                content_deltas.append(content)
            if delta.get("tool_calls"):
                saw_tool_call_delta = True
            finish_reason = choice.get("finish_reason")
            if finish_reason:
                finish_reasons.append(finish_reason)

        assert content_deltas == ["Let me check that for you."]
        assert saw_tool_call_delta is True
        assert "tool_calls" in finish_reasons

    @pytest.mark.asyncio
    async def test_stream_chat_completion_with_tools_parsed_from_text_does_not_leak_markup(self):
        """Parsed-from-text tool calls must not appear in streamed content deltas."""
        from omlx.server import stream_chat_completion
        from omlx.api.openai_models import ChatCompletionRequest, Message

        engine = MockBaseEngine()
        # Non-Harmony path: no output.tool_calls; tool calls parsed from inline text.
        engine.set_stream_outputs([
            MockGenerationOutput(
                text="Let me check",
                new_text="Let me check",
                completion_tokens=1,
                finished=False,
                finish_reason=None,
                tool_calls=None,
            ),
            MockGenerationOutput(
                text=(
                    "Let me check that for you."
                    "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"SF\"}}</tool_call>"
                ),
                new_text=(
                    " that for you."
                    "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"SF\"}}</tool_call>"
                ),
                completion_tokens=2,
                finished=True,
                finish_reason="stop",
                tool_calls=None,
            ),
        ])

        tools = [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }]

        request = ChatCompletionRequest(
            model="test-model",
            messages=[Message(role="user", content="Hi")],
            stream=True,
            tools=tools,
        )

        events = []
        messages = [{"role": "user", "content": "Hi"}]
        async for event in stream_chat_completion(
            engine,
            messages,
            request,
            max_tokens=256,
            temperature=0.7,
            top_p=0.9,
            top_k=40,
            tools=tools,
        ):
            events.append(event)

        payloads = [
            json.loads(event[6:-2])
            for event in events
            if event.startswith("data: {")
        ]

        content_deltas = []
        tool_call_deltas = []
        finish_reasons = []
        content_event_indexes = []
        tool_call_event_indexes = []
        for idx, payload in enumerate(payloads):
            choices = payload.get("choices", [])
            if not choices:
                continue
            choice = choices[0]
            delta = choice.get("delta", {})
            content = delta.get("content")
            if content:
                content_deltas.append(content)
                content_event_indexes.append(idx)
            if delta.get("tool_calls"):
                tool_call_deltas.extend(delta["tool_calls"])
                tool_call_event_indexes.append(idx)
            finish_reason = choice.get("finish_reason")
            if finish_reason:
                finish_reasons.append(finish_reason)

        streamed_content = "".join(content_deltas)
        assert "<tool_call>" not in streamed_content
        assert "</tool_call>" not in streamed_content
        assert content_deltas == ["Let me check", " that for you."]
        assert streamed_content == "Let me check that for you."
        assert streamed_content.count("Let me check that for you.") == 1
        assert len(tool_call_deltas) == 1
        assert tool_call_deltas[0]["function"]["name"] == "get_weather"
        assert json.loads(tool_call_deltas[0]["function"]["arguments"]) == {"city": "SF"}
        assert content_event_indexes
        assert tool_call_event_indexes
        assert max(content_event_indexes) < min(tool_call_event_indexes)
        assert "tool_calls" in finish_reasons

    @pytest.mark.asyncio
    async def test_stream_chat_completion_with_tools_parsed_from_split_text_does_not_leak_partial_markup(self):
        """Split <tool_call> markup across chunks must not leak raw fragments in content deltas."""
        from omlx.server import stream_chat_completion
        from omlx.api.openai_models import ChatCompletionRequest, Message

        engine = MockBaseEngine()
        # Non-Harmony path with fragmented tool-call markup across chunks.
        engine.set_stream_outputs([
            MockGenerationOutput(
                text="Let me check that for you.<tool_",
                new_text="Let me check that for you.<tool_",
                completion_tokens=1,
                finished=False,
                finish_reason=None,
                tool_calls=None,
            ),
            MockGenerationOutput(
                text=(
                    "Let me check that for you."
                    "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"SF\"}}</to"
                ),
                new_text=(
                    "call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"SF\"}}</to"
                ),
                completion_tokens=2,
                finished=False,
                finish_reason=None,
                tool_calls=None,
            ),
            MockGenerationOutput(
                text=(
                    "Let me check that for you."
                    "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"SF\"}}</tool_call>"
                ),
                new_text="ol_call>",
                completion_tokens=3,
                finished=True,
                finish_reason="stop",
                tool_calls=None,
            ),
        ])

        tools = [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }]

        request = ChatCompletionRequest(
            model="test-model",
            messages=[Message(role="user", content="Hi")],
            stream=True,
            tools=tools,
        )

        events = []
        messages = [{"role": "user", "content": "Hi"}]
        async for event in stream_chat_completion(
            engine,
            messages,
            request,
            max_tokens=256,
            temperature=0.7,
            top_p=0.9,
            top_k=40,
            tools=tools,
        ):
            events.append(event)

        payloads = [
            json.loads(event[6:-2])
            for event in events
            if event.startswith("data: {")
        ]

        content_deltas = []
        tool_call_deltas = []
        finish_reasons = []
        content_event_indexes = []
        tool_call_event_indexes = []
        for idx, payload in enumerate(payloads):
            choices = payload.get("choices", [])
            if not choices:
                continue
            choice = choices[0]
            delta = choice.get("delta", {})
            content = delta.get("content")
            if content:
                content_deltas.append(content)
                content_event_indexes.append(idx)
            if delta.get("tool_calls"):
                tool_call_deltas.extend(delta["tool_calls"])
                tool_call_event_indexes.append(idx)
            finish_reason = choice.get("finish_reason")
            if finish_reason:
                finish_reasons.append(finish_reason)

        streamed_content = "".join(content_deltas)
        assert "<tool_" not in streamed_content
        assert "</to" not in streamed_content
        assert "<tool_call>" not in streamed_content
        assert "</tool_call>" not in streamed_content
        assert content_deltas == ["Let me check that for you."]
        assert streamed_content == "Let me check that for you."
        assert len(tool_call_deltas) == 1
        assert tool_call_deltas[0]["function"]["name"] == "get_weather"
        assert json.loads(tool_call_deltas[0]["function"]["arguments"]) == {"city": "SF"}
        assert content_event_indexes
        assert tool_call_event_indexes
        assert max(content_event_indexes) < min(tool_call_event_indexes)
        assert "tool_calls" in finish_reasons

    @pytest.mark.asyncio
    async def test_complete_qwen_tool_envelope_streams_once_before_engine_finish(self):
        """A validated XML call need not wait for a later terminal output."""
        from mlx_lm.tool_parsers.qwen3_coder import parse_tool_call

        from omlx.api.openai_models import ChatCompletionRequest, Message
        from omlx.server import stream_chat_completion

        engine = MockBaseEngine()
        engine._supports_early_tool_call_streaming = True
        engine.tokenizer.has_tool_calling = True
        engine.tokenizer.tool_call_start = "<tool_call>"
        engine.tokenizer.tool_call_end = "</tool_call>"
        engine.tokenizer.tool_parser = parse_tool_call
        engine.set_stream_outputs(
            [
                MockGenerationOutput(
                    text="<tool_",
                    new_text="<tool_",
                    completion_tokens=1,
                    finished=False,
                ),
                MockGenerationOutput(
                    text=(
                        "<tool_call><function=get_weather>"
                        "<parameter=city>Sea"
                    ),
                    new_text=(
                        "call><function=get_weather><parameter=city>Sea"
                    ),
                    completion_tokens=2,
                    finished=False,
                ),
                MockGenerationOutput(
                    text=(
                        "<tool_call><function=get_weather>"
                        "<parameter=city>Seattle</parameter>"
                        "</function></tool_call>"
                    ),
                    new_text="ttle</parameter></function></tool_call>",
                    completion_tokens=3,
                    finished=False,
                ),
                # A later empty engine output proves the structured call was
                # emitted at envelope close rather than terminal finalization.
                MockGenerationOutput(
                    text=(
                        "<tool_call><function=get_weather>"
                        "<parameter=city>Seattle</parameter>"
                        "</function></tool_call>"
                    ),
                    new_text="",
                    completion_tokens=3,
                    finished=True,
                    finish_reason="stop",
                ),
            ]
        )
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ]
        request = ChatCompletionRequest(
            model="test-model",
            messages=[Message(role="user", content="weather")],
            stream=True,
            stream_options={"include_usage": True},
            tools=tools,
        )

        events = []
        call_seen_before_engine_finish = False
        async for event in stream_chat_completion(
            engine,
            [{"role": "user", "content": "weather"}],
            request,
            max_tokens=256,
            temperature=0,
            top_p=1,
            top_k=0,
            tools=tools,
        ):
            events.append(event)
            if '"tool_calls"' in event and not engine.last_stream_output_finished:
                call_seen_before_engine_finish = True

        payloads = [
            json.loads(event[6:-2])
            for event in events
            if event.startswith("data: {")
        ]
        calls = []
        call_event_indexes = []
        finish_index = None
        usage = None
        for event_index, payload in enumerate(payloads):
            if payload.get("usage"):
                usage = payload["usage"]
            choices = payload.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            chunk_calls = choice.get("delta", {}).get("tool_calls") or []
            if chunk_calls:
                calls.extend(chunk_calls)
                call_event_indexes.append(event_index)
            if choice.get("finish_reason"):
                finish_index = event_index

        assert len(calls) == 1
        assert call_seen_before_engine_finish
        assert calls[0]["function"]["name"] == "get_weather"
        assert json.loads(calls[0]["function"]["arguments"]) == {
            "city": "Seattle"
        }
        assert call_event_indexes[0] < finish_index
        assert usage is not None
        assert "time_to_first_token" in usage
        assert "time_to_first_visible_token" in usage
        streamed_content = "".join(
            choice.get("delta", {}).get("content") or ""
            for payload in payloads
            for choice in payload.get("choices") or []
        )
        assert "<tool" not in streamed_content
        assert "<function" not in streamed_content

    @pytest.mark.asyncio
    async def test_coalesced_content_tool_content_preserves_raw_fifo(self):
        from mlx_lm.tool_parsers.qwen3_coder import parse_tool_call

        from omlx.api.openai_models import ChatCompletionRequest, Message
        from omlx.server import stream_chat_completion

        engine = MockBaseEngine()
        engine._supports_early_tool_call_streaming = True
        engine.tokenizer.has_tool_calling = True
        engine.tokenizer.tool_call_start = "<tool_call>"
        engine.tokenizer.tool_call_end = "</tool_call>"
        engine.tokenizer.tool_parser = parse_tool_call
        envelope = (
            "<tool_call><function=get_weather>"
            "<parameter=city>Oslo</parameter></function></tool_call>"
        )
        full = "before " + envelope + " after"
        engine.set_stream_outputs(
            [
                MockGenerationOutput(
                    text=full,
                    new_text=full,
                    completion_tokens=1,
                    finished=False,
                ),
                MockGenerationOutput(
                    text=full,
                    new_text="",
                    completion_tokens=1,
                    finished=True,
                    finish_reason="stop",
                ),
            ]
        )
        tools = [{"type": "function", "function": {"name": "get_weather"}}]
        request = ChatCompletionRequest(
            model="test-model",
            messages=[Message(role="user", content="weather")],
            stream=True,
            tools=tools,
        )

        ordered = []
        async for event in stream_chat_completion(
            engine,
            [{"role": "user", "content": "weather"}],
            request,
            tools=tools,
        ):
            if not event.startswith("data: {"):
                continue
            payload = json.loads(event[6:-2])
            choices = payload.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            if delta.get("content"):
                ordered.append(("content", delta["content"]))
            if delta.get("tool_calls"):
                ordered.append(
                    ("tool", delta["tool_calls"][0]["function"]["name"])
                )

        assert ordered == [
            ("content", "before "),
            ("tool", "get_weather"),
            ("content", " after"),
        ]

    @pytest.mark.asyncio
    async def test_seventeen_call_overflow_keeps_eighteenth_terminal_ordered(self):
        from mlx_lm.tool_parsers.qwen3_coder import parse_tool_call

        from omlx.api.openai_models import ChatCompletionRequest, Message
        from omlx.server import stream_chat_completion

        engine = MockBaseEngine()
        engine._supports_early_tool_call_streaming = True
        engine.tokenizer.has_tool_calling = True
        engine.tokenizer.tool_call_start = "<tool_call>"
        engine.tokenizer.tool_call_end = "</tool_call>"
        engine.tokenizer.tool_parser = parse_tool_call

        def envelope(index):
            return (
                "<tool_call><function=record>"
                f"<parameter=i>{index}</parameter></function></tool_call>"
            )

        first = "".join(envelope(index) for index in range(17))
        eighteenth = envelope(17)
        engine.set_stream_outputs(
            [
                MockGenerationOutput(
                    text=first,
                    new_text=first,
                    completion_tokens=17,
                    finished=False,
                ),
                MockGenerationOutput(
                    text=first + eighteenth,
                    new_text=eighteenth,
                    completion_tokens=18,
                    finished=False,
                ),
                MockGenerationOutput(
                    text=first + eighteenth,
                    new_text="",
                    completion_tokens=18,
                    finished=True,
                    finish_reason="stop",
                ),
            ]
        )
        tools = [{"type": "function", "function": {"name": "record"}}]
        request = ChatCompletionRequest(
            model="test-model",
            messages=[Message(role="user", content="record")],
            stream=True,
            tools=tools,
        )

        calls = []
        seen_before_finish = False
        async for event in stream_chat_completion(
            engine,
            [{"role": "user", "content": "record"}],
            request,
            tools=tools,
        ):
            if not event.startswith("data: {"):
                continue
            payload = json.loads(event[6:-2])
            choices = payload.get("choices") or []
            chunk_calls = (
                choices[0].get("delta", {}).get("tool_calls") if choices else None
            )
            if chunk_calls:
                calls.extend(chunk_calls)
                seen_before_finish |= not engine.last_stream_output_finished

        assert not seen_before_finish
        assert len(calls) == 18
        assert [
            int(json.loads(call["function"]["arguments"])["i"])
            for call in calls
        ] == list(range(18))

    @pytest.mark.asyncio
    async def test_same_output_structured_call_beats_enabled_raw_candidate(self):
        from mlx_lm.tool_parsers.qwen3_coder import parse_tool_call

        from omlx.api.openai_models import ChatCompletionRequest, Message
        from omlx.server import stream_chat_completion

        engine = MockBaseEngine()
        engine._supports_early_tool_call_streaming = True
        engine.tokenizer.has_tool_calling = True
        engine.tokenizer.tool_call_start = "<tool_call>"
        engine.tokenizer.tool_call_end = "</tool_call>"
        engine.tokenizer.tool_parser = parse_tool_call
        raw = (
            "<tool_call><function=get_weather>"
            "<parameter=city>Raw</parameter></function></tool_call>"
        )
        engine.set_stream_outputs(
            [
                MockGenerationOutput(
                    text=raw,
                    new_text=raw,
                    completion_tokens=1,
                    finished=True,
                    finish_reason="tool_calls",
                    tool_calls=[
                        {
                            "id": "call_authoritative",
                            "name": "lookup_weather",
                            "arguments": '{"city":"Paris"}',
                        }
                    ],
                )
            ]
        )
        tools = [
            {"type": "function", "function": {"name": "get_weather"}},
            {"type": "function", "function": {"name": "lookup_weather"}},
        ]
        request = ChatCompletionRequest(
            model="test-model",
            messages=[Message(role="user", content="weather")],
            stream=True,
            tools=tools,
        )

        calls = []
        async for event in stream_chat_completion(
            engine,
            [{"role": "user", "content": "weather"}],
            request,
            tools=tools,
        ):
            if event.startswith("data: {"):
                payload = json.loads(event[6:-2])
                choices = payload.get("choices") or []
                if choices:
                    calls.extend(
                        choices[0].get("delta", {}).get("tool_calls") or []
                    )

        assert [call["function"]["name"] for call in calls] == [
            "lookup_weather"
        ]
        assert calls[0]["id"] == "call_authoritative"

    @pytest.mark.asyncio
    async def test_scheduler_structured_tool_call_disables_raw_early_candidate(self):
        """Default-false capability keeps scheduler structure authoritative."""
        from mlx_lm.tool_parsers.qwen3_coder import parse_tool_call

        from omlx.api.openai_models import ChatCompletionRequest, Message
        from omlx.server import stream_chat_completion

        engine = MockBaseEngine()  # explicit capability remains false
        engine.tokenizer.has_tool_calling = True
        engine.tokenizer.tool_call_start = "<tool_call>"
        engine.tokenizer.tool_call_end = "</tool_call>"
        engine.tokenizer.tool_parser = parse_tool_call
        raw = (
            "<tool_call><function=get_weather>"
            "<parameter=city>Raw</parameter></function></tool_call>"
        )
        engine.set_stream_outputs(
            [
                MockGenerationOutput(
                    text=raw,
                    new_text=raw,
                    completion_tokens=1,
                    finished=False,
                ),
                MockGenerationOutput(
                    text=raw,
                    new_text="",
                    completion_tokens=1,
                    finished=True,
                    finish_reason="tool_calls",
                    tool_calls=[
                        {
                            "id": "call_scheduler",
                            "name": "lookup_weather",
                            "arguments": '{"city":"Paris"}',
                        }
                    ],
                ),
            ]
        )
        tools = [
            {"type": "function", "function": {"name": "get_weather"}},
            {"type": "function", "function": {"name": "lookup_weather"}},
        ]
        request = ChatCompletionRequest(
            model="test-model",
            messages=[Message(role="user", content="weather")],
            stream=True,
            tools=tools,
        )

        calls = []
        seen_before_finish = False
        async for event in stream_chat_completion(
            engine,
            [{"role": "user", "content": "weather"}],
            request,
            tools=tools,
        ):
            if not event.startswith("data: {"):
                continue
            payload = json.loads(event[6:-2])
            choices = payload.get("choices") or []
            chunk_calls = (
                choices[0].get("delta", {}).get("tool_calls") if choices else None
            )
            if chunk_calls:
                calls.extend(chunk_calls)
                seen_before_finish |= not engine.last_stream_output_finished

        assert not seen_before_finish
        assert [call["function"]["name"] for call in calls] == [
            "lookup_weather"
        ]
        assert calls[0]["id"] == "call_scheduler"

    @pytest.mark.asyncio
    async def test_disabled_early_capability_preserves_terminal_parser_semantics(self):
        """The Qwen early gate must not tighten unrelated terminal parsing."""
        from mlx_lm.tool_parsers.qwen3_coder import parse_tool_call

        from omlx.api.openai_models import ChatCompletionRequest, Message
        from omlx.server import stream_chat_completion

        engine = MockBaseEngine()  # explicit early-stream capability is false
        engine.tokenizer.has_tool_calling = True
        engine.tokenizer.tool_call_start = "<tool_call>"
        engine.tokenizer.tool_call_end = "</tool_call>"
        engine.tokenizer.tool_parser = parse_tool_call
        raw = (
            "<tool_call><function=legacy_terminal_name>"
            "<parameter=value>1</parameter></function></tool_call>"
        )
        engine.set_stream_outputs(
            [
                MockGenerationOutput(
                    text=raw,
                    new_text=raw,
                    completion_tokens=1,
                    finished=False,
                ),
                MockGenerationOutput(
                    text=raw,
                    new_text="",
                    completion_tokens=1,
                    finished=True,
                    finish_reason="stop",
                ),
            ]
        )
        tools = [{"type": "function", "function": {"name": "registered_name"}}]
        request = ChatCompletionRequest(
            model="test-model",
            messages=[Message(role="user", content="run")],
            stream=True,
            tools=tools,
        )

        calls = []
        seen_before_finish = False
        async for event in stream_chat_completion(
            engine,
            [{"role": "user", "content": "run"}],
            request,
            tools=tools,
        ):
            if not event.startswith("data: {"):
                continue
            payload = json.loads(event[6:-2])
            choices = payload.get("choices") or []
            chunk_calls = (
                choices[0].get("delta", {}).get("tool_calls") if choices else None
            )
            if chunk_calls:
                calls.extend(chunk_calls)
                seen_before_finish |= not engine.last_stream_output_finished

        assert not seen_before_finish
        assert [call["function"]["name"] for call in calls] == [
            "legacy_terminal_name"
        ]

    @pytest.mark.asyncio
    async def test_unknown_envelope_is_delivered_before_later_registered_call(self):
        """Clients receive unknown calls so they can return a tool error."""
        from mlx_lm.tool_parsers.qwen3_coder import parse_tool_call

        from omlx.api.openai_models import ChatCompletionRequest, Message
        from omlx.server import stream_chat_completion

        engine = MockBaseEngine()
        engine._supports_early_tool_call_streaming = True
        engine.tokenizer.has_tool_calling = True
        engine.tokenizer.tool_call_start = "<tool_call>"
        engine.tokenizer.tool_call_end = "</tool_call>"
        engine.tokenizer.tool_parser = parse_tool_call
        unknown = (
            "<tool_call><function=hallucinated>"
            "<parameter=x>1</parameter></function></tool_call>"
        )
        valid = (
            "<tool_call><function=get_weather>"
            "<parameter=city>Oslo</parameter></function></tool_call>"
        )
        engine.set_stream_outputs(
            [
                MockGenerationOutput(
                    text=unknown,
                    new_text=unknown,
                    completion_tokens=1,
                    finished=False,
                ),
                MockGenerationOutput(
                    text=unknown + valid,
                    new_text=valid,
                    completion_tokens=2,
                    finished=False,
                ),
                MockGenerationOutput(
                    text=unknown + valid,
                    new_text="",
                    completion_tokens=2,
                    finished=True,
                    finish_reason="stop",
                ),
            ]
        )
        tools = [{"type": "function", "function": {"name": "get_weather"}}]
        request = ChatCompletionRequest(
            model="test-model",
            messages=[Message(role="user", content="weather")],
            stream=True,
            tools=tools,
        )

        calls = []
        seen_before_finish = False
        async for event in stream_chat_completion(
            engine,
            [{"role": "user", "content": "weather"}],
            request,
            tools=tools,
        ):
            if not event.startswith("data: {"):
                continue
            payload = json.loads(event[6:-2])
            choices = payload.get("choices") or []
            chunk_calls = (
                choices[0].get("delta", {}).get("tool_calls") if choices else None
            )
            if chunk_calls:
                calls.extend(chunk_calls)
                seen_before_finish |= not engine.last_stream_output_finished

        assert seen_before_finish
        assert [call["function"]["name"] for call in calls] == [
            "hallucinated",
            "get_weather",
        ]

    def test_semantic_tool_dedupe_preserves_duplicate_occurrences(self):
        from omlx.api.openai_models import FunctionCall, ToolCall
        from omlx.server import _merge_streamed_tool_call_prefix

        early = ToolCall(
            id="call_early",
            function=FunctionCall(name="f", arguments='{"b":2,"a":1}'),
        )
        same_semantics = ToolCall(
            id="call_terminal_1",
            function=FunctionCall(name="f", arguments='{ "a": 1, "b": 2 }'),
        )
        repeated = ToolCall(
            id="call_terminal_2",
            function=FunctionCall(name="f", arguments='{"a":1,"b":2}'),
        )

        merged = _merge_streamed_tool_call_prefix(
            [early],
            [same_semantics, repeated],
        )
        assert [call.id for call in merged] == ["call_early", "call_terminal_2"]

    @pytest.mark.asyncio
    async def test_chat_usage_separates_model_and_visible_ttft_exactly(
        self,
        monkeypatch,
    ):
        from omlx.api.openai_models import (
            ChatCompletionChunk,
            ChatCompletionRequest,
            Message,
        )
        from omlx.server import stream_chat_completion

        visible_serialized = False
        original_dump = ChatCompletionChunk.model_dump_json

        def tracked_dump(chunk, *args, **kwargs):
            nonlocal visible_serialized
            result = original_dump(chunk, *args, **kwargs)
            if any(
                getattr(choice.delta, "content", None)
                for choice in chunk.choices
            ):
                visible_serialized = True
            return result

        monkeypatch.setattr(ChatCompletionChunk, "model_dump_json", tracked_dump)
        ticks = iter([100.0, 102.5, 110.0])

        def perf_counter():
            value = next(ticks)
            if value == 102.5:
                assert visible_serialized
            return value

        monkeypatch.setattr("omlx.server.time.perf_counter", perf_counter)
        engine = MockBaseEngine()
        engine.set_stream_outputs(
            [
                MockGenerationOutput(
                    text="hello",
                    new_text="hello",
                    completion_tokens=1,
                    first_token_at=101.25,
                    generated_at=101.75,
                    finished=True,
                    finish_reason="stop",
                )
            ]
        )
        request = ChatCompletionRequest(
            model="test-model",
            messages=[Message(role="user", content="hello")],
            stream=True,
            stream_options={"include_usage": True},
        )

        usage = None
        async for event in stream_chat_completion(
            engine,
            [{"role": "user", "content": "hello"}],
            request,
        ):
            if event.startswith("data: {"):
                payload = json.loads(event[6:-2])
                usage = payload.get("usage") or usage

        assert usage["time_to_first_token"] == 1.25
        assert usage["time_to_first_visible_token"] == 2.5
        assert "tool_envelope_buffer_duration" not in usage

    def test_local_engine_capability_requires_explicit_parser_absence(self):
        from types import SimpleNamespace

        from omlx.engine.batched import BatchedEngine
        from omlx.engine.vlm import VLMBatchedEngine

        for engine_type in (BatchedEngine, VLMBatchedEngine):
            engine = engine_type.__new__(engine_type)
            engine._engine = None
            assert not engine.supports_early_tool_call_streaming
            scheduler = SimpleNamespace(_output_parser_factory=object())
            engine._engine = SimpleNamespace(
                engine=SimpleNamespace(scheduler=scheduler)
            )
            assert not engine.supports_early_tool_call_streaming
            scheduler._output_parser_factory = None
            assert engine.supports_early_tool_call_streaming

    def test_early_tool_gate_requires_exact_qwen3_coder_parser(self):
        from mlx_lm.tool_parsers.qwen3_coder import parse_tool_call

        from omlx.server import _chat_can_stream_qwen_tool_envelopes

        engine = MockBaseEngine()
        engine._supports_early_tool_call_streaming = True
        engine.tokenizer.tool_parser = parse_tool_call
        assert _chat_can_stream_qwen_tool_envelopes(engine)

        def lookalike(*_args, **_kwargs):
            return None

        lookalike.__module__ = "third_party.qwen3_coder"
        engine.tokenizer.tool_parser = lookalike
        assert not _chat_can_stream_qwen_tool_envelopes(engine)

        lookalike.__module__ = "mlx_lm.tool_parsers.qwen3_coder"
        lookalike.__name__ = "parse_tool_call"
        assert not _chat_can_stream_qwen_tool_envelopes(engine)

    @pytest.mark.asyncio
    async def test_stream_chat_completion_with_tools_parsed_from_namespaced_text_does_not_leak_markup(self):
        """Supported namespaced tags must not leak into streamed content deltas."""
        from omlx.server import stream_chat_completion
        from omlx.api.openai_models import ChatCompletionRequest, Message

        engine = MockBaseEngine()
        engine.set_stream_outputs([
            MockGenerationOutput(
                text="Let me check ",
                new_text="Let me check ",
                completion_tokens=1,
                finished=False,
                finish_reason=None,
                tool_calls=None,
            ),
            MockGenerationOutput(
                text=(
                    "Let me check "
                    "that for you."
                    "<minimax:tool_call>"
                    "<invoke name=\"get_weather\">"
                    "<parameter name=\"city\">\"SF\"</parameter>"
                    "</invoke>"
                    "</minimax:tool_call>"
                ),
                new_text=(
                    "that for you."
                    "<minimax:tool_call>"
                    "<invoke name=\"get_weather\">"
                    "<parameter name=\"city\">\"SF\"</parameter>"
                    "</invoke>"
                    "</minimax:tool_call>"
                ),
                completion_tokens=2,
                finished=True,
                finish_reason="stop",
                tool_calls=None,
            ),
        ])

        tools = [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }]

        request = ChatCompletionRequest(
            model="test-model",
            messages=[Message(role="user", content="Hi")],
            stream=True,
            tools=tools,
        )

        events = []
        messages = [{"role": "user", "content": "Hi"}]
        async for event in stream_chat_completion(
            engine,
            messages,
            request,
            max_tokens=256,
            temperature=0.7,
            top_p=0.9,
            top_k=40,
            tools=tools,
        ):
            events.append(event)

        payloads = [
            json.loads(event[6:-2])
            for event in events
            if event.startswith("data: {")
        ]

        content_deltas = []
        tool_call_deltas = []
        finish_reasons = []
        content_event_indexes = []
        tool_call_event_indexes = []
        for idx, payload in enumerate(payloads):
            choices = payload.get("choices", [])
            if not choices:
                continue
            choice = choices[0]
            delta = choice.get("delta", {})
            content = delta.get("content")
            if content:
                content_deltas.append(content)
                content_event_indexes.append(idx)
            if delta.get("tool_calls"):
                tool_call_deltas.extend(delta["tool_calls"])
                tool_call_event_indexes.append(idx)
            finish_reason = choice.get("finish_reason")
            if finish_reason:
                finish_reasons.append(finish_reason)

        streamed_content = "".join(content_deltas)
        assert "<minimax:tool_call>" not in streamed_content
        assert "</minimax:tool_call>" not in streamed_content
        assert "<invoke" not in streamed_content
        assert "<parameter" not in streamed_content
        assert content_deltas == ["Let me check ", "that for you."]
        assert streamed_content == "Let me check that for you."
        assert len(tool_call_deltas) == 1
        assert tool_call_deltas[0]["function"]["name"] == "get_weather"
        assert json.loads(tool_call_deltas[0]["function"]["arguments"]) == {"city": "SF"}
        assert content_event_indexes
        assert tool_call_event_indexes
        assert max(content_event_indexes) < min(tool_call_event_indexes)
        assert "tool_calls" in finish_reasons

    @pytest.mark.asyncio
    async def test_stream_chat_completion_with_tools_parsed_from_tokenizer_delimiters_does_not_leak_markup(self):
        """Split tokenizer delimiters must not leak into streamed content deltas."""
        from omlx.server import stream_chat_completion
        from omlx.api.openai_models import ChatCompletionRequest, Message

        engine = MockBaseEngine()
        engine.tokenizer.has_tool_calling = True
        engine.tokenizer.tool_call_start = "<|tool|>"
        engine.tokenizer.tool_call_end = "<|/tool|>"

        def tool_parser(payload: str, _tools):
            parsed = json.loads(payload)
            return {"name": parsed["name"], "arguments": parsed["arguments"]}

        engine.tokenizer.tool_parser = tool_parser
        engine.set_stream_outputs([
            MockGenerationOutput(
                text="Let me check that for you.<|to",
                new_text="Let me check that for you.<|to",
                completion_tokens=1,
                finished=False,
                finish_reason=None,
                tool_calls=None,
            ),
            MockGenerationOutput(
                text=(
                    "Let me check that for you."
                    "<|tool|>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"SF\"}}<|/to"
                ),
                new_text=(
                    "ol|>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"SF\"}}<|/to"
                ),
                completion_tokens=2,
                finished=False,
                finish_reason=None,
                tool_calls=None,
            ),
            MockGenerationOutput(
                text=(
                    "Let me check that for you."
                    "<|tool|>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"SF\"}}<|/tool|>"
                ),
                new_text="ol|>",
                completion_tokens=3,
                finished=True,
                finish_reason="stop",
                tool_calls=None,
            ),
        ])

        tools = [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }]

        request = ChatCompletionRequest(
            model="test-model",
            messages=[Message(role="user", content="Hi")],
            stream=True,
            tools=tools,
        )

        events = []
        messages = [{"role": "user", "content": "Hi"}]
        async for event in stream_chat_completion(
            engine,
            messages,
            request,
            max_tokens=256,
            temperature=0.7,
            top_p=0.9,
            top_k=40,
            tools=tools,
        ):
            events.append(event)

        payloads = [
            json.loads(event[6:-2])
            for event in events
            if event.startswith("data: {")
        ]

        content_deltas = []
        tool_call_deltas = []
        finish_reasons = []
        content_event_indexes = []
        tool_call_event_indexes = []
        for idx, payload in enumerate(payloads):
            choices = payload.get("choices", [])
            if not choices:
                continue
            choice = choices[0]
            delta = choice.get("delta", {})
            content = delta.get("content")
            if content:
                content_deltas.append(content)
                content_event_indexes.append(idx)
            if delta.get("tool_calls"):
                tool_call_deltas.extend(delta["tool_calls"])
                tool_call_event_indexes.append(idx)
            finish_reason = choice.get("finish_reason")
            if finish_reason:
                finish_reasons.append(finish_reason)

        streamed_content = "".join(content_deltas)
        assert "<|to" not in streamed_content
        assert "<|tool|>" not in streamed_content
        assert "<|/tool|>" not in streamed_content
        assert len(content_deltas) >= 1
        assert streamed_content == "Let me check that for you."
        assert len(tool_call_deltas) == 1
        assert tool_call_deltas[0]["function"]["name"] == "get_weather"
        assert json.loads(tool_call_deltas[0]["function"]["arguments"]) == {"city": "SF"}
        assert content_event_indexes
        assert tool_call_event_indexes
        assert max(content_event_indexes) < min(tool_call_event_indexes)
        assert "tool_calls" in finish_reasons

    @pytest.mark.asyncio
    async def test_stream_chat_completion_suppresses_unmatched_tool_like_literal_suffix_under_clean_output_strict(self):
        """Clean-output strict contract suppresses unmatched tool-like suffixes."""
        from omlx.server import stream_chat_completion
        from omlx.api.openai_models import ChatCompletionRequest, Message

        engine = MockBaseEngine()
        engine.set_stream_outputs([
            MockGenerationOutput(
                text="Use literal marker <tool_",
                new_text="Use literal marker <tool_",
                completion_tokens=1,
                finished=True,
                finish_reason="stop",
                tool_calls=None,
            ),
        ])

        tools = [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }]

        request = ChatCompletionRequest(
            model="test-model",
            messages=[Message(role="user", content="Hi")],
            stream=True,
            tools=tools,
        )

        events = []
        messages = [{"role": "user", "content": "Hi"}]
        async for event in stream_chat_completion(
            engine,
            messages,
            request,
            max_tokens=256,
            temperature=0.7,
            top_p=0.9,
            top_k=40,
            tools=tools,
        ):
            events.append(event)

        payloads = [
            json.loads(event[6:-2])
            for event in events
            if event.startswith("data: {")
        ]

        content_deltas = []
        tool_call_deltas = []
        finish_reasons = []
        for payload in payloads:
            choices = payload.get("choices", [])
            if not choices:
                continue
            choice = choices[0]
            delta = choice.get("delta", {})
            content = delta.get("content")
            if content:
                content_deltas.append(content)
            if delta.get("tool_calls"):
                tool_call_deltas.extend(delta["tool_calls"])
            finish_reason = choice.get("finish_reason")
            if finish_reason:
                finish_reasons.append(finish_reason)

        streamed_content = "".join(content_deltas)
        assert "<tool_" not in streamed_content
        assert streamed_content == "Use literal marker "
        assert tool_call_deltas == []
        assert "stop" in finish_reasons

    @pytest.mark.asyncio
    async def test_stream_chat_completion_literal_bracket_marker_without_parse_is_preserved(self):
        """Literal bracket marker text should not be truncated when no tool call parses."""
        from omlx.server import stream_chat_completion
        from omlx.api.openai_models import ChatCompletionRequest, Message

        engine = MockBaseEngine()
        engine.set_stream_outputs([
            MockGenerationOutput(
                text="Heads up: [Calling tool:",
                new_text="Heads up: [Calling tool:",
                completion_tokens=1,
                finished=False,
                finish_reason=None,
                tool_calls=None,
            ),
            MockGenerationOutput(
                text="Heads up: [Calling tool: maybe later]",
                new_text=" maybe later]",
                completion_tokens=2,
                finished=True,
                finish_reason="stop",
                tool_calls=None,
            ),
        ])

        tools = [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }]

        request = ChatCompletionRequest(
            model="test-model",
            messages=[Message(role="user", content="Hi")],
            stream=True,
            tools=tools,
        )

        events = []
        messages = [{"role": "user", "content": "Hi"}]
        async for event in stream_chat_completion(
            engine,
            messages,
            request,
            max_tokens=256,
            temperature=0.7,
            top_p=0.9,
            top_k=40,
            tools=tools,
        ):
            events.append(event)

        payloads = [
            json.loads(event[6:-2])
            for event in events
            if event.startswith("data: {")
        ]

        content_deltas = []
        tool_call_deltas = []
        finish_reasons = []
        for payload in payloads:
            choices = payload.get("choices", [])
            if not choices:
                continue
            choice = choices[0]
            delta = choice.get("delta", {})
            content = delta.get("content")
            if content:
                content_deltas.append(content)
            if delta.get("tool_calls"):
                tool_call_deltas.extend(delta["tool_calls"])
            finish_reason = choice.get("finish_reason")
            if finish_reason:
                finish_reasons.append(finish_reason)

        streamed_content = "".join(content_deltas)
        assert streamed_content == "Heads up: [Calling tool: maybe later]"
        assert tool_call_deltas == []
        assert "stop" in finish_reasons

    @pytest.mark.asyncio
    async def test_stream_chat_completion_with_bracket_tool_call_parses_without_leak(self):
        """Valid bracket tool-call envelopes should not leak into streamed content."""
        from omlx.server import stream_chat_completion
        from omlx.api.openai_models import ChatCompletionRequest, Message

        engine = MockBaseEngine()
        engine.set_stream_outputs([
            MockGenerationOutput(
                text="Let me check. [Calling tool:",
                new_text="Let me check. [Calling tool:",
                completion_tokens=1,
                finished=False,
                finish_reason=None,
                tool_calls=None,
            ),
            MockGenerationOutput(
                text=(
                    "Let me check. "
                    "[Calling tool: get_weather({\"city\":\"SF\"})]"
                ),
                new_text=' get_weather({"city":"SF"})]',
                completion_tokens=2,
                finished=True,
                finish_reason="stop",
                tool_calls=None,
            ),
        ])

        tools = [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }]

        request = ChatCompletionRequest(
            model="test-model",
            messages=[Message(role="user", content="Hi")],
            stream=True,
            tools=tools,
        )

        events = []
        messages = [{"role": "user", "content": "Hi"}]
        async for event in stream_chat_completion(
            engine,
            messages,
            request,
            max_tokens=256,
            temperature=0.7,
            top_p=0.9,
            top_k=40,
            tools=tools,
        ):
            events.append(event)

        payloads = [
            json.loads(event[6:-2])
            for event in events
            if event.startswith("data: {")
        ]

        content_deltas = []
        tool_call_deltas = []
        finish_reasons = []
        for payload in payloads:
            choices = payload.get("choices", [])
            if not choices:
                continue
            choice = choices[0]
            delta = choice.get("delta", {})
            content = delta.get("content")
            if content:
                content_deltas.append(content)
            if delta.get("tool_calls"):
                tool_call_deltas.extend(delta["tool_calls"])
            finish_reason = choice.get("finish_reason")
            if finish_reason:
                finish_reasons.append(finish_reason)

        streamed_content = "".join(content_deltas)
        assert "[Calling tool:" not in streamed_content
        assert streamed_content == "Let me check. "
        assert len(tool_call_deltas) == 1
        assert tool_call_deltas[0]["function"]["name"] == "get_weather"
        assert json.loads(tool_call_deltas[0]["function"]["arguments"]) == {"city": "SF"}
        assert "tool_calls" in finish_reasons

    @pytest.mark.asyncio
    async def test_stream_chat_completion_with_bracket_tool_call_then_visible_text_preserves_tail(self):
        """Tool envelope suppression must not truncate ordinary prose that follows it."""
        from omlx.server import stream_chat_completion
        from omlx.api.openai_models import ChatCompletionRequest, Message

        engine = MockBaseEngine()
        engine.set_stream_outputs([
            MockGenerationOutput(
                text="Before [Calling tool:",
                new_text="Before [Calling tool:",
                completion_tokens=1,
                finished=False,
                finish_reason=None,
                tool_calls=None,
            ),
            MockGenerationOutput(
                text=(
                    "Before "
                    "[Calling tool: get_weather({\"city\":\"SF\"})]"
                    " After text"
                ),
                new_text=' get_weather({"city":"SF"})] After text',
                completion_tokens=2,
                finished=True,
                finish_reason="stop",
                tool_calls=None,
            ),
        ])

        tools = [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }]

        request = ChatCompletionRequest(
            model="test-model",
            messages=[Message(role="user", content="Hi")],
            stream=True,
            tools=tools,
        )

        events = []
        messages = [{"role": "user", "content": "Hi"}]
        async for event in stream_chat_completion(
            engine,
            messages,
            request,
            max_tokens=256,
            temperature=0.7,
            top_p=0.9,
            top_k=40,
            tools=tools,
        ):
            events.append(event)

        payloads = [
            json.loads(event[6:-2])
            for event in events
            if event.startswith("data: {")
        ]

        content_deltas = []
        tool_call_deltas = []
        finish_reasons = []
        for payload in payloads:
            choices = payload.get("choices", [])
            if not choices:
                continue
            choice = choices[0]
            delta = choice.get("delta", {})
            content = delta.get("content")
            if content:
                content_deltas.append(content)
            if delta.get("tool_calls"):
                tool_call_deltas.extend(delta["tool_calls"])
            finish_reason = choice.get("finish_reason")
            if finish_reason:
                finish_reasons.append(finish_reason)

        streamed_content = "".join(content_deltas)
        assert "[Calling tool:" not in streamed_content
        assert streamed_content == "Before  After text"
        assert len(tool_call_deltas) == 1
        assert tool_call_deltas[0]["function"]["name"] == "get_weather"
        assert json.loads(tool_call_deltas[0]["function"]["arguments"]) == {"city": "SF"}
        assert "tool_calls" in finish_reasons

    @pytest.mark.asyncio
    async def test_stream_chat_completion_with_bracket_hyphen_tool_name_parses_without_leak(self):
        """Bracket parser/filter should accept common hyphenated tool names."""
        from omlx.server import stream_chat_completion
        from omlx.api.openai_models import ChatCompletionRequest, Message

        engine = MockBaseEngine()
        engine.set_stream_outputs([
            MockGenerationOutput(
                text="Let me check. [Calling tool:",
                new_text="Let me check. [Calling tool:",
                completion_tokens=1,
                finished=False,
                finish_reason=None,
                tool_calls=None,
            ),
            MockGenerationOutput(
                text=(
                    "Let me check. "
                    "[Calling tool: get-weather({\"city\":\"SF\"})]"
                ),
                new_text=' get-weather({"city":"SF"})]',
                completion_tokens=2,
                finished=True,
                finish_reason="stop",
                tool_calls=None,
            ),
        ])

        tools = [{
            "type": "function",
            "function": {
                "name": "get-weather",
                "description": "Get weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }]

        request = ChatCompletionRequest(
            model="test-model",
            messages=[Message(role="user", content="Hi")],
            stream=True,
            tools=tools,
        )

        events = []
        messages = [{"role": "user", "content": "Hi"}]
        async for event in stream_chat_completion(
            engine,
            messages,
            request,
            max_tokens=256,
            temperature=0.7,
            top_p=0.9,
            top_k=40,
            tools=tools,
        ):
            events.append(event)

        payloads = [
            json.loads(event[6:-2])
            for event in events
            if event.startswith("data: {")
        ]

        content_deltas = []
        tool_call_deltas = []
        finish_reasons = []
        for payload in payloads:
            choices = payload.get("choices", [])
            if not choices:
                continue
            choice = choices[0]
            delta = choice.get("delta", {})
            content = delta.get("content")
            if content:
                content_deltas.append(content)
            if delta.get("tool_calls"):
                tool_call_deltas.extend(delta["tool_calls"])
            finish_reason = choice.get("finish_reason")
            if finish_reason:
                finish_reasons.append(finish_reason)

        streamed_content = "".join(content_deltas)
        assert "[Calling tool:" not in streamed_content
        assert streamed_content == "Let me check. "
        assert len(tool_call_deltas) == 1
        assert tool_call_deltas[0]["function"]["name"] == "get-weather"
        assert json.loads(tool_call_deltas[0]["function"]["arguments"]) == {"city": "SF"}
        assert "tool_calls" in finish_reasons

    @pytest.mark.asyncio
    async def test_stream_chat_completion_with_long_bracket_tool_call_does_not_leak_markup(self):
        """Long bracket envelopes should remain suppressed until complete."""
        from omlx.server import stream_chat_completion
        from omlx.api.openai_models import ChatCompletionRequest, Message

        engine = MockBaseEngine()
        long_note = "x" * 320
        final_text = (
            "Before "
            f'[Calling tool: get_weather({{"note":"{long_note}"}})]'
            " After"
        )
        split_at = final_text.index("] After")

        engine.set_stream_outputs([
            MockGenerationOutput(
                text=final_text[:split_at],
                new_text=final_text[:split_at],
                completion_tokens=1,
                finished=False,
                finish_reason=None,
                tool_calls=None,
            ),
            MockGenerationOutput(
                text=final_text,
                new_text=final_text[split_at:],
                completion_tokens=2,
                finished=True,
                finish_reason="stop",
                tool_calls=None,
            ),
        ])

        tools = [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {
                    "type": "object",
                    "properties": {"note": {"type": "string"}},
                    "required": ["note"],
                },
            },
        }]

        request = ChatCompletionRequest(
            model="test-model",
            messages=[Message(role="user", content="Hi")],
            stream=True,
            tools=tools,
        )

        events = []
        messages = [{"role": "user", "content": "Hi"}]
        async for event in stream_chat_completion(
            engine,
            messages,
            request,
            max_tokens=256,
            temperature=0.7,
            top_p=0.9,
            top_k=40,
            tools=tools,
        ):
            events.append(event)

        payloads = [
            json.loads(event[6:-2])
            for event in events
            if event.startswith("data: {")
        ]

        content_deltas = []
        tool_call_deltas = []
        finish_reasons = []
        for payload in payloads:
            choices = payload.get("choices", [])
            if not choices:
                continue
            choice = choices[0]
            delta = choice.get("delta", {})
            content = delta.get("content")
            if content:
                content_deltas.append(content)
            if delta.get("tool_calls"):
                tool_call_deltas.extend(delta["tool_calls"])
            finish_reason = choice.get("finish_reason")
            if finish_reason:
                finish_reasons.append(finish_reason)

        streamed_content = "".join(content_deltas)
        assert "[Calling tool:" not in streamed_content
        assert streamed_content == "Before  After"
        assert len(tool_call_deltas) == 1
        assert tool_call_deltas[0]["function"]["name"] == "get_weather"
        assert json.loads(tool_call_deltas[0]["function"]["arguments"]) == {"note": long_note}
        assert "tool_calls" in finish_reasons

    @pytest.mark.asyncio
    async def test_stream_chat_completion_drops_unresolved_bracket_control_fragment_at_finish(self):
        """Unclosed bracket control fragments should not leak at stream end."""
        from omlx.server import stream_chat_completion
        from omlx.api.openai_models import ChatCompletionRequest, Message

        engine = MockBaseEngine()
        engine.set_stream_outputs([
            MockGenerationOutput(
                text='Before [Calling tool: get_weather({"city":"SF"}',
                new_text='Before [Calling tool: get_weather({"city":"SF"}',
                completion_tokens=1,
                finished=True,
                finish_reason="stop",
                tool_calls=None,
            ),
        ])

        tools = [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }]

        request = ChatCompletionRequest(
            model="test-model",
            messages=[Message(role="user", content="Hi")],
            stream=True,
            tools=tools,
        )

        events = []
        messages = [{"role": "user", "content": "Hi"}]
        async for event in stream_chat_completion(
            engine,
            messages,
            request,
            max_tokens=256,
            temperature=0.7,
            top_p=0.9,
            top_k=40,
            tools=tools,
        ):
            events.append(event)

        payloads = [
            json.loads(event[6:-2])
            for event in events
            if event.startswith("data: {")
        ]

        content_deltas = []
        tool_call_deltas = []
        finish_reasons = []
        for payload in payloads:
            choices = payload.get("choices", [])
            if not choices:
                continue
            choice = choices[0]
            delta = choice.get("delta", {})
            content = delta.get("content")
            if content:
                content_deltas.append(content)
            if delta.get("tool_calls"):
                tool_call_deltas.extend(delta["tool_calls"])
            finish_reason = choice.get("finish_reason")
            if finish_reason:
                finish_reasons.append(finish_reason)

        streamed_content = "".join(content_deltas)
        assert "[Calling tool:" not in streamed_content
        assert streamed_content == "Before "
        assert tool_call_deltas == []
        assert "stop" in finish_reasons

    @pytest.mark.asyncio
    async def test_stream_chat_completion_preserves_literal_bracket_and_suppresses_later_parseable_envelope(self):
        """A literal early bracket marker must not block later valid bracket suppression."""
        from omlx.server import stream_chat_completion
        from omlx.api.openai_models import ChatCompletionRequest, Message

        engine = MockBaseEngine()
        mixed = (
            "literal [Calling tool: maybe later] and then "
            '[Calling tool: get_weather({"city":"SF"})] done'
        )
        engine.set_stream_outputs([
            MockGenerationOutput(
                text=mixed,
                new_text=mixed,
                completion_tokens=1,
                finished=True,
                finish_reason="stop",
                tool_calls=None,
            ),
        ])

        tools = [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }]

        request = ChatCompletionRequest(
            model="test-model",
            messages=[Message(role="user", content="Hi")],
            stream=True,
            tools=tools,
        )

        events = []
        messages = [{"role": "user", "content": "Hi"}]
        async for event in stream_chat_completion(
            engine,
            messages,
            request,
            max_tokens=256,
            temperature=0.7,
            top_p=0.9,
            top_k=40,
            tools=tools,
        ):
            events.append(event)

        payloads = [
            json.loads(event[6:-2])
            for event in events
            if event.startswith("data: {")
        ]

        content_deltas = []
        tool_call_deltas = []
        finish_reasons = []
        for payload in payloads:
            choices = payload.get("choices", [])
            if not choices:
                continue
            choice = choices[0]
            delta = choice.get("delta", {})
            content = delta.get("content")
            if content:
                content_deltas.append(content)
            if delta.get("tool_calls"):
                tool_call_deltas.extend(delta["tool_calls"])
            finish_reason = choice.get("finish_reason")
            if finish_reason:
                finish_reasons.append(finish_reason)

        streamed_content = "".join(content_deltas)
        assert "literal [Calling tool: maybe later] and then " in streamed_content
        assert '[Calling tool: get_weather({"city":"SF"})]' not in streamed_content
        assert streamed_content == "literal [Calling tool: maybe later] and then  done"
        assert len(tool_call_deltas) == 1
        assert tool_call_deltas[0]["function"]["name"] == "get_weather"
        assert json.loads(tool_call_deltas[0]["function"]["arguments"]) == {"city": "SF"}
        assert "tool_calls" in finish_reasons

    @pytest.mark.asyncio
    async def test_stream_chat_completion_sanitizes_unresolved_bracket_prefix_before_later_tool_call(self):
        """Unresolved early bracket prefixes should not leak even when a later bracket call parses."""
        from omlx.server import stream_chat_completion
        from omlx.api.openai_models import ChatCompletionRequest, Message

        engine = MockBaseEngine()
        mixed = (
            "Before [Calling tool: unfinished and then "
            '[Calling tool: get_weather({"city":"NY"})] done'
        )
        engine.set_stream_outputs([
            MockGenerationOutput(
                text=mixed,
                new_text=mixed,
                completion_tokens=1,
                finished=True,
                finish_reason="stop",
                tool_calls=None,
            ),
        ])

        tools = [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }]

        request = ChatCompletionRequest(
            model="test-model",
            messages=[Message(role="user", content="Hi")],
            stream=True,
            tools=tools,
        )

        events = []
        messages = [{"role": "user", "content": "Hi"}]
        async for event in stream_chat_completion(
            engine,
            messages,
            request,
            max_tokens=256,
            temperature=0.7,
            top_p=0.9,
            top_k=40,
            tools=tools,
        ):
            events.append(event)

        payloads = [
            json.loads(event[6:-2])
            for event in events
            if event.startswith("data: {")
        ]

        content_deltas = []
        tool_call_deltas = []
        finish_reasons = []
        for payload in payloads:
            choices = payload.get("choices", [])
            if not choices:
                continue
            choice = choices[0]
            delta = choice.get("delta", {})
            content = delta.get("content")
            if content:
                content_deltas.append(content)
            if delta.get("tool_calls"):
                tool_call_deltas.extend(delta["tool_calls"])
            finish_reason = choice.get("finish_reason")
            if finish_reason:
                finish_reasons.append(finish_reason)

        streamed_content = "".join(content_deltas)
        assert "[Calling tool:" not in streamed_content
        assert streamed_content == "Before  unfinished and then  done"
        assert len(tool_call_deltas) == 1
        assert tool_call_deltas[0]["function"]["name"] == "get_weather"
        assert json.loads(tool_call_deltas[0]["function"]["arguments"]) == {"city": "NY"}
        assert "tool_calls" in finish_reasons

    @pytest.mark.asyncio
    async def test_stream_chat_completion_with_hyphen_namespaced_tool_call_parses_without_leak(self):
        """Hyphenated namespaced tool_call tags should parse into structured tool_calls."""
        from omlx.server import stream_chat_completion
        from omlx.api.openai_models import ChatCompletionRequest, Message

        engine = MockBaseEngine()
        engine.set_stream_outputs([
            MockGenerationOutput(
                text=(
                    "Let me check."
                    "<foo-bar:tool_call>"
                    "<invoke name=\"get_weather\">"
                    "<parameter name=\"city\">\"SF\"</parameter>"
                    "</invoke>"
                    "</foo-bar:tool_call>"
                ),
                new_text=(
                    "Let me check."
                    "<foo-bar:tool_call>"
                    "<invoke name=\"get_weather\">"
                    "<parameter name=\"city\">\"SF\"</parameter>"
                    "</invoke>"
                    "</foo-bar:tool_call>"
                ),
                completion_tokens=1,
                finished=True,
                finish_reason="stop",
                tool_calls=None,
            ),
        ])

        tools = [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }]

        request = ChatCompletionRequest(
            model="test-model",
            messages=[Message(role="user", content="Hi")],
            stream=True,
            tools=tools,
        )

        events = []
        messages = [{"role": "user", "content": "Hi"}]
        async for event in stream_chat_completion(
            engine,
            messages,
            request,
            max_tokens=256,
            temperature=0.7,
            top_p=0.9,
            top_k=40,
            tools=tools,
        ):
            events.append(event)

        payloads = [
            json.loads(event[6:-2])
            for event in events
            if event.startswith("data: {")
        ]

        content_deltas = []
        tool_call_deltas = []
        finish_reasons = []
        for payload in payloads:
            choices = payload.get("choices", [])
            if not choices:
                continue
            choice = choices[0]
            delta = choice.get("delta", {})
            content = delta.get("content")
            if content:
                content_deltas.append(content)
            if delta.get("tool_calls"):
                tool_call_deltas.extend(delta["tool_calls"])
            finish_reason = choice.get("finish_reason")
            if finish_reason:
                finish_reasons.append(finish_reason)

        streamed_content = "".join(content_deltas)
        assert "<foo-bar:tool_call>" not in streamed_content
        assert "</foo-bar:tool_call>" not in streamed_content
        assert streamed_content == "Let me check."
        assert len(tool_call_deltas) == 1
        assert tool_call_deltas[0]["function"]["name"] == "get_weather"
        assert json.loads(tool_call_deltas[0]["function"]["arguments"]) == {"city": "SF"}
        assert "tool_calls" in finish_reasons

    @pytest.mark.asyncio
    async def test_stream_chat_completion_preserves_non_tool_namespaced_like_suffix_literal(self):
        """Trailing namespaced-looking literals that are not tool_call tags should be preserved."""
        from omlx.server import stream_chat_completion
        from omlx.api.openai_models import ChatCompletionRequest, Message

        engine = MockBaseEngine()
        engine.set_stream_outputs([
            MockGenerationOutput(
                text="Keep literal suffix <alpha:beta",
                new_text="Keep literal suffix <alpha:beta",
                completion_tokens=1,
                finished=True,
                finish_reason="stop",
                tool_calls=None,
            ),
        ])

        tools = [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }]

        request = ChatCompletionRequest(
            model="test-model",
            messages=[Message(role="user", content="Hi")],
            stream=True,
            tools=tools,
        )

        events = []
        messages = [{"role": "user", "content": "Hi"}]
        async for event in stream_chat_completion(
            engine,
            messages,
            request,
            max_tokens=256,
            temperature=0.7,
            top_p=0.9,
            top_k=40,
            tools=tools,
        ):
            events.append(event)

        payloads = [
            json.loads(event[6:-2])
            for event in events
            if event.startswith("data: {")
        ]

        content_deltas = []
        tool_call_deltas = []
        finish_reasons = []
        for payload in payloads:
            choices = payload.get("choices", [])
            if not choices:
                continue
            choice = choices[0]
            delta = choice.get("delta", {})
            content = delta.get("content")
            if content:
                content_deltas.append(content)
            if delta.get("tool_calls"):
                tool_call_deltas.extend(delta["tool_calls"])
            finish_reason = choice.get("finish_reason")
            if finish_reason:
                finish_reasons.append(finish_reason)

        streamed_content = "".join(content_deltas)
        assert streamed_content == "Keep literal suffix <alpha:beta"
        assert tool_call_deltas == []
        assert "stop" in finish_reasons

    @pytest.mark.asyncio
    async def test_stream_chat_completion_preserves_non_tool_angle_identifier_suffix_literal(self):
        """Trailing '<identifier' literal should not be dropped as tool-control markup."""
        from omlx.server import stream_chat_completion
        from omlx.api.openai_models import ChatCompletionRequest, Message

        engine = MockBaseEngine()
        engine.set_stream_outputs([
            MockGenerationOutput(
                text="Use <alpha",
                new_text="Use <alpha",
                completion_tokens=1,
                finished=True,
                finish_reason="stop",
                tool_calls=None,
            ),
        ])

        tools = [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }]

        request = ChatCompletionRequest(
            model="test-model",
            messages=[Message(role="user", content="Hi")],
            stream=True,
            tools=tools,
        )

        events = []
        messages = [{"role": "user", "content": "Hi"}]
        async for event in stream_chat_completion(
            engine,
            messages,
            request,
            max_tokens=256,
            temperature=0.7,
            top_p=0.9,
            top_k=40,
            tools=tools,
        ):
            events.append(event)

        payloads = [
            json.loads(event[6:-2])
            for event in events
            if event.startswith("data: {")
        ]

        content_deltas = []
        tool_call_deltas = []
        finish_reasons = []
        for payload in payloads:
            choices = payload.get("choices", [])
            if not choices:
                continue
            choice = choices[0]
            delta = choice.get("delta", {})
            content = delta.get("content")
            if content:
                content_deltas.append(content)
            if delta.get("tool_calls"):
                tool_call_deltas.extend(delta["tool_calls"])
            finish_reason = choice.get("finish_reason")
            if finish_reason:
                finish_reasons.append(finish_reason)

        streamed_content = "".join(content_deltas)
        assert streamed_content == "Use <alpha"
        assert tool_call_deltas == []
        assert "stop" in finish_reasons

    @pytest.mark.asyncio
    async def test_stream_chat_completion_recovers_unclosed_paired_envelope(
        self, caplog
    ):
        """OpenAI streaming should recover only the withheld malformed suffix."""
        from omlx.api.openai_models import ChatCompletionRequest, Message
        from omlx.server import stream_chat_completion

        engine = MockBaseEngine()
        first = "Before <tool_"
        second = "call><function=write><parameter=content>cut"
        raw = first + second
        engine.set_stream_outputs(
            [
                MockGenerationOutput(
                    text=first,
                    new_text=first,
                    completion_tokens=1,
                    finished=False,
                ),
                MockGenerationOutput(
                    text=raw,
                    new_text=second,
                    completion_tokens=2,
                    finished=True,
                    finish_reason="length",
                    tool_calls=None,
                ),
            ]
        )
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "write",
                    "parameters": {
                        "type": "object",
                        "properties": {"content": {"type": "string"}},
                    },
                },
            }
        ]
        request = ChatCompletionRequest(
            model="test-model",
            messages=[Message(role="user", content="Hi")],
            stream=True,
            tools=tools,
        )

        with caplog.at_level(logging.WARNING, logger="omlx.api.tool_calling"):
            events = [
                event
                async for event in stream_chat_completion(
                    engine,
                    [{"role": "user", "content": "Hi"}],
                    request,
                    max_tokens=2,
                    tools=tools,
                )
            ]

        payloads = [
            json.loads(event[6:-2]) for event in events if event.startswith("data: {")
        ]
        content = "".join(
            payload["choices"][0].get("delta", {}).get("content", "")
            for payload in payloads
            if payload.get("choices")
        )
        tool_calls = [
            tool_call
            for payload in payloads
            if payload.get("choices")
            for tool_call in payload["choices"][0]
            .get("delta", {})
            .get("tool_calls", [])
        ]
        finish_reasons = [
            payload["choices"][0].get("finish_reason")
            for payload in payloads
            if payload.get("choices") and payload["choices"][0].get("finish_reason")
        ]

        assert content == raw
        assert tool_calls == []
        assert finish_reasons == ["length"]
        assert caplog.text.count("Unclosed tool-call envelope at end of stream") == 1

    @pytest.mark.asyncio
    async def test_stream_chat_completion_discards_candidate_when_parser_recovers_call(
        self, caplog
    ):
        """A structured call must win over raw malformed-envelope recovery."""
        from omlx.api.openai_models import ChatCompletionRequest, Message
        from omlx.server import stream_chat_completion

        engine = MockBaseEngine()
        raw = "Before <tool_call>malformed"
        engine.set_stream_outputs(
            [
                MockGenerationOutput(
                    text=raw,
                    new_text=raw,
                    completion_tokens=2,
                    finished=True,
                    finish_reason="stop",
                    tool_calls=[{"name": "write", "arguments": "{}"}],
                )
            ]
        )
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "write",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]
        request = ChatCompletionRequest(
            model="test-model",
            messages=[Message(role="user", content="Hi")],
            stream=True,
            tools=tools,
        )

        with caplog.at_level(logging.WARNING, logger="omlx.api.tool_calling"):
            events = [
                event
                async for event in stream_chat_completion(
                    engine,
                    [{"role": "user", "content": "Hi"}],
                    request,
                    max_tokens=8,
                    tools=tools,
                )
            ]

        payloads = [
            json.loads(event[6:-2]) for event in events if event.startswith("data: {")
        ]
        content = "".join(
            payload["choices"][0].get("delta", {}).get("content", "")
            for payload in payloads
            if payload.get("choices")
        )
        tool_calls = [
            tool_call
            for payload in payloads
            if payload.get("choices")
            for tool_call in payload["choices"][0]
            .get("delta", {})
            .get("tool_calls", [])
        ]

        assert content == "Before "
        assert len(tool_calls) == 1
        assert tool_calls[0]["function"]["name"] == "write"
        assert caplog.text.count("Unclosed tool-call envelope at end of stream") == 1

    @pytest.mark.asyncio
    async def test_stream_anthropic_messages_recovers_unclosed_paired_envelope(
        self, caplog
    ):
        """Anthropic streaming should emit recovered text instead of an empty block."""
        from omlx.api.anthropic_models import MessagesRequest
        from omlx.server import stream_anthropic_messages

        engine = MockBaseEngine()
        raw = "Before <tool_call><function=write><parameter=content>cut"
        engine.set_stream_outputs(
            [
                MockGenerationOutput(
                    text=raw,
                    new_text=raw,
                    completion_tokens=2,
                    finished=True,
                    finish_reason="length",
                    tool_calls=None,
                )
            ]
        )
        internal_tools = [
            {
                "type": "function",
                "function": {
                    "name": "write",
                    "parameters": {
                        "type": "object",
                        "properties": {"content": {"type": "string"}},
                    },
                },
            }
        ]
        request = MessagesRequest(
            model="test-model",
            max_tokens=8,
            messages=[{"role": "user", "content": "Hi"}],
            stream=True,
            tools=[
                {
                    "name": "write",
                    "input_schema": {
                        "type": "object",
                        "properties": {"content": {"type": "string"}},
                    },
                }
            ],
        )

        with caplog.at_level(logging.WARNING, logger="omlx.api.tool_calling"):
            events = [
                event
                async for event in stream_anthropic_messages(
                    engine,
                    [{"role": "user", "content": "Hi"}],
                    request,
                    max_tokens=8,
                    tools=internal_tools,
                )
            ]

        parsed_events = []
        for event in events:
            for line in event.splitlines():
                if line.startswith("data: "):
                    parsed_events.append(json.loads(line[6:]))
        streamed_text = "".join(
            event.get("delta", {}).get("text", "")
            for event in parsed_events
            if event.get("type") == "content_block_delta"
        )
        block_types = [
            event["content_block"]["type"]
            for event in parsed_events
            if event.get("type") == "content_block_start"
        ]

        assert streamed_text == raw
        assert block_types == ["text"]
        assert caplog.text.count("Unclosed tool-call envelope at end of stream") == 1

    @pytest.mark.asyncio
    async def test_responses_tool_only_stream_records_timing(self, monkeypatch):
        metrics = ServerMetrics()
        monkeypatch.setattr("omlx.server.get_server_metrics", lambda: metrics)
        ticks = iter([100.0, 102.0])
        monkeypatch.setattr("omlx.server.time.perf_counter", lambda: next(ticks))
        engine = MockBaseEngine()
        engine.set_stream_outputs(
            [
                MockGenerationOutput(
                    new_text="",
                    first_token_at=100.5,
                    completion_tokens=1,
                    finished=True,
                    finish_reason="tool_calls",
                    tool_calls=[
                        {"id": "call_1", "name": "read_file", "arguments": "{}"}
                    ],
                )
            ]
        )
        request = ResponsesRequest(model="test-model", input="Hi", stream=True)

        async for _ in stream_responses_api(
            engine,
            [{"role": "user", "content": "Hi"}],
            request,
            store_response=False,
        ):
            pass

        assert metrics.total_requests == 1
        assert metrics.total_prefill_duration == 0.5
        assert metrics.total_generation_duration == 1.5

    @pytest.mark.asyncio
    async def test_stream_responses_api_recovers_unclosed_paired_envelope(self, caplog):
        """Responses deltas and terminal text should agree after recovery."""
        from omlx.api.responses_models import ResponsesRequest
        from omlx.server import stream_responses_api

        engine = MockBaseEngine()
        raw = "Before <tool_call><function=write><parameter=content>cut"
        engine.set_stream_outputs(
            [
                MockGenerationOutput(
                    text=raw,
                    new_text=raw,
                    completion_tokens=2,
                    finished=True,
                    finish_reason="length",
                    tool_calls=None,
                )
            ]
        )
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "write",
                    "parameters": {
                        "type": "object",
                        "properties": {"content": {"type": "string"}},
                    },
                },
            }
        ]
        request = ResponsesRequest(model="test-model", input="Hi", stream=True)

        with caplog.at_level(logging.WARNING, logger="omlx.api.tool_calling"):
            events = [
                event
                async for event in stream_responses_api(
                    engine,
                    [{"role": "user", "content": "Hi"}],
                    request,
                    store_response=False,
                    max_tokens=8,
                    tools=tools,
                )
            ]

        parsed_events = []
        for event in events:
            for line in event.splitlines():
                if line.startswith("data: "):
                    parsed_events.append(json.loads(line[6:]))
        streamed_text = "".join(
            event.get("delta", "")
            for event in parsed_events
            if event.get("type") == "response.output_text.delta"
        )
        done_text = next(
            event["text"]
            for event in parsed_events
            if event.get("type") == "response.output_text.done"
        )

        assert streamed_text == raw
        assert done_text == raw
        assert caplog.text.count("Unclosed tool-call envelope at end of stream") == 1

    @pytest.mark.asyncio
    async def test_stream_responses_api_prompt_opened_thinking_streams_as_reasoning(
        self,
    ):
        """If the rendered prompt opens <think>, initial deltas are reasoning."""
        from omlx.api.responses_models import ResponsesRequest
        from omlx.server import stream_responses_api

        class PromptOpenedThinkingTokenizer(MockTokenizer):
            think_start = "<think>"
            think_end = "</think>"
            think_start_id = 999
            think_end_id = 998
            unk_token_id = -1

            def convert_tokens_to_ids(self, token: str):
                if token == self.think_start:
                    return self.think_start_id
                if token == self.think_end:
                    return self.think_end_id
                return self.unk_token_id

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                ids = [101]
                if text.rstrip().endswith(self.think_start):
                    ids.append(self.think_start_id)
                return ids

            def apply_chat_template(
                self, messages: list[dict], tokenize: bool = False, **kwargs
            ) -> str:
                return "user: Hi\nassistant:<think>"

        engine = MockBaseEngine()
        engine._tokenizer = PromptOpenedThinkingTokenizer()
        engine.set_stream_outputs(
            [
                MockGenerationOutput(
                    text="Need to inspect first.",
                    new_text="Need to inspect first.",
                    completion_tokens=1,
                    finished=False,
                ),
                MockGenerationOutput(
                    text="Need to inspect first.</think>Done.",
                    new_text="</think>Done.",
                    completion_tokens=2,
                    finished=True,
                    finish_reason="stop",
                ),
            ]
        )

        request = ResponsesRequest(model="test-model", input="Hi", stream=True)

        events = [
            event
            async for event in stream_responses_api(
                engine,
                [{"role": "user", "content": "Hi"}],
                request,
                store_response=False,
                max_tokens=256,
            )
        ]

        parsed_events = []
        for event in events:
            for line in event.splitlines():
                if line.startswith("data: "):
                    parsed_events.append(json.loads(line[6:]))

        reasoning_text = "".join(
            event.get("delta", "")
            for event in parsed_events
            if event.get("type") == "response.reasoning_summary_text.delta"
        )
        content_text = "".join(
            event.get("delta", "")
            for event in parsed_events
            if event.get("type") == "response.output_text.delta"
        )
        added_items = [
            (event["output_index"], event["item"]["type"])
            for event in parsed_events
            if event.get("type") == "response.output_item.added"
        ]
        done_text = next(
            event["text"]
            for event in parsed_events
            if event.get("type") == "response.output_text.done"
        )
        completed = next(
            event["response"]
            for event in parsed_events
            if event.get("type") == "response.completed"
        )

        assert reasoning_text == "Need to inspect first."
        assert content_text == "Done."
        assert added_items[0] == (0, "reasoning")
        assert (1, "message") in added_items
        assert done_text == "Done."
        assert completed["output"][0]["type"] == "reasoning"
        assert completed["output"][1]["type"] == "message"
        assert completed["usage"]["output_tokens_details"]["reasoning_tokens"] > 0


class TestStreamingEdgeCases:
    """Tests for edge cases in streaming responses."""

    @pytest.fixture
    def mock_engine(self):
        """Create mock engine."""
        return MockBaseEngine()

    @pytest.fixture
    def mock_engine_pool(self, mock_engine):
        """Create mock engine pool."""
        return MockEnginePool(mock_engine)

    @pytest.fixture
    def client(self, mock_engine_pool):
        """Create test client with mocked state."""
        from fastapi.testclient import TestClient
        from omlx.server import app, _server_state

        original_pool = _server_state.engine_pool
        original_default = _server_state.default_model

        _server_state.engine_pool = mock_engine_pool
        _server_state.default_model = "test-model"

        yield TestClient(app)

        _server_state.engine_pool = original_pool
        _server_state.default_model = original_default

    @pytest.mark.slow
    @pytest.mark.integration
    def test_streaming_with_empty_content(self, client, mock_engine):
        """Test streaming handles empty content chunks."""
        mock_engine.set_stream_outputs([
            MockGenerationOutput(text="", new_text="", finished=False),
            MockGenerationOutput(text="Hello", new_text="Hello", finished=False),
            MockGenerationOutput(
                text="Hello there",
                new_text=" there",
                finished=True,
                finish_reason="stop",
            ),
        ])

        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "Test"}],
                "stream": True,
            },
        )

        assert response.status_code == 200
        events = parse_sse_events(response.text)
        assert any(e.get("done") for e in events)

    @pytest.mark.slow
    @pytest.mark.integration
    def test_streaming_finish_reason_propagation(self, client, mock_engine):
        """Test that finish_reason is propagated in streaming."""
        mock_engine.set_stream_outputs([
            MockGenerationOutput(text="Hi", new_text="Hi", finished=False),
            MockGenerationOutput(
                text="Hi!",
                new_text="!",
                finished=True,
                finish_reason="stop",
            ),
        ])

        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "Hi"}],
                "stream": True,
            },
        )

        events = parse_sse_events(response.text)
        non_done_events = [e for e in events if not e.get("done")]

        # Find event with finish_reason
        finish_reasons = []
        for event in non_done_events:
            if "choices" in event:
                fr = event["choices"][0].get("finish_reason")
                if fr:
                    finish_reasons.append(fr)

        assert "stop" in finish_reasons

    @pytest.mark.slow
    @pytest.mark.integration
    def test_streaming_max_tokens_finish(self, client, mock_engine):
        """Test streaming with max_tokens finish reason."""
        mock_engine.set_stream_outputs([
            MockGenerationOutput(text="Long", new_text="Long", finished=False),
            MockGenerationOutput(
                text="Long text",
                new_text=" text",
                finished=True,
                finish_reason="length",
            ),
        ])

        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "Generate long text"}],
                "stream": True,
                "max_tokens": 5,
            },
        )

        events = parse_sse_events(response.text)
        non_done_events = [e for e in events if not e.get("done")]

        finish_reasons = []
        for event in non_done_events:
            if "choices" in event:
                fr = event["choices"][0].get("finish_reason")
                if fr:
                    finish_reasons.append(fr)

        assert "length" in finish_reasons


class TestK2OptionalToolGrammar:
    """Exercise the real HTTP serialization with an unavailable grammar backend."""

    @pytest.fixture
    def k2_client(self, monkeypatch):
        from fastapi.testclient import TestClient
        from omlx.api import grammar
        from omlx.engine.batched import BatchedEngine
        from omlx.patches.k2_horizon.tool_parser import parse_tool_call
        from omlx.server import app, _server_state

        class K2Engine(MockBaseEngine):
            grammar_compiler = BatchedEngine.grammar_compiler

            async def preflight_chat(self, messages, tools=None, **kwargs):
                BatchedEngine._prepare_k2_tool_grammar(self, tools, kwargs)
                assert kwargs["compiled_grammar"] is None

            async def chat(self, messages, **kwargs):
                return self._stream_outputs[-1]

        def unavailable(*args, **kwargs):
            raise ImportError("No module named 'xgrammar'")

        monkeypatch.setattr(grammar, "create_grammar_compiler", unavailable)
        engine = K2Engine()
        engine._model_type = "k2_horizon"
        engine._model = None
        engine._grammar_compiler = None
        engine._grammar_compiler_init_attempted = False
        engine._grammar_compiler_lock = threading.Lock()
        engine.tokenizer.has_tool_calling = True
        engine.tokenizer.tool_call_start = "<ifm|tool_calls>"
        engine.tokenizer.tool_call_end = "</ifm|tool_calls>"
        engine.tokenizer.tool_parser = parse_tool_call
        monkeypatch.setattr(_server_state, "engine_pool", MockEnginePool(engine))
        monkeypatch.setattr(_server_state, "default_model", "test-model")
        yield TestClient(app), engine

    @pytest.mark.parametrize("stream", [False, True])
    @pytest.mark.parametrize("api", ["chat/completions", "messages", "responses"])
    @pytest.mark.parametrize(
        "body",
        [
            'before<ifm|tool_calls><ifm|tool_call>{"name":"read","arguments":{"path":"test.py"}}</ifm|tool_call></ifm|tool_calls>after',
            "before<ifm|tool_calls><ifm|tool_call>read<ifm|arg_key>path</ifm|arg_key><ifm|arg_value>test.py</ifm|arg_value></ifm|tool_call></ifm|tool_calls>after",
            'before<ifm|tool_calls><ifm|tool_call>{"name":"bash","arguments":{"command":"python3 verify.py</ifm|arg_value>\n</ifm|tool_call></ifm|tool_calls>',
            'before<ifm|tool_calls><ifm|tool_call>{"name":"read"}</ifm|tool_call></ifm|tool_calls>after',
        ],
    )
    def test_valid_calls_and_malformed_text(self, k2_client, stream, api, body):
        client, engine = k2_client
        valid = "test.py" in body
        raw = "<think>Reasoning.</think>" + body
        engine.set_stream_outputs(
            [
                MockGenerationOutput(
                    text=raw[: i + 5],
                    new_text=raw[i : i + 5],
                    completion_tokens=i // 5 + 1,
                    finished=i + 5 >= len(raw),
                    finish_reason="stop" if i + 5 >= len(raw) else None,
                )
                for i in range(0, len(raw), 5)
            ]
        )
        schema = {"type": "object", "properties": {"path": {"type": "string"}}}
        request = {"model": "test-model", "stream": stream}
        if api == "responses":
            request.update(
                input="Read test.py",
                store=False,
                tools=[
                    {
                        "type": "function",
                        "name": "read",
                        "parameters": schema,
                    }
                ],
            )
        else:
            request["messages"] = [{"role": "user", "content": "Read test.py"}]
            if api == "messages":
                request.update(
                    max_tokens=1024,
                    tools=[
                        {
                            "name": "read",
                            "input_schema": schema,
                        }
                    ],
                )
            else:
                request["tools"] = [
                    {
                        "type": "function",
                        "function": {
                            "name": "read",
                            "parameters": schema,
                        },
                    }
                ]
        response = client.post("/v1/" + api, json=request)
        assert response.status_code == 200, response.text
        assert engine._grammar_compiler_init_attempted
        assert engine._grammar_compiler is None
        text, calls = "", []
        if stream:
            events = parse_sse_events(response.text)
            assert not any("error" in event for event in events), events
            if api == "chat/completions":
                deltas = [
                    c.get("delta", {}) for e in events for c in e.get("choices", [])
                ]
                text = "".join(d.get("content", "") for d in deltas)
                calls = [t for d in deltas for t in d.get("tool_calls", [])]
                assert (
                    "".join(d.get("reasoning_content", "") for d in deltas)
                    == "Reasoning."
                )
            elif api == "messages":
                text = "".join(
                    e["delta"].get("text", "")
                    for e in events
                    if e.get("type") == "content_block_delta"
                )
                calls = [
                    e["content_block"]
                    for e in events
                    if e.get("type") == "content_block_start"
                    and e["content_block"]["type"] == "tool_use"
                ]
            else:
                text = "".join(
                    e["delta"]
                    for e in events
                    if e.get("type") == "response.output_text.delta"
                )
                calls = [
                    e["item"]
                    for e in events
                    if e.get("type") == "response.output_item.done"
                    and e["item"]["type"] == "function_call"
                ]
        else:
            data = response.json()
            if api == "chat/completions":
                message = data["choices"][0]["message"]
                text, calls = message.get("content", ""), message.get("tool_calls", [])
                assert message["reasoning_content"] == "Reasoning."
            elif api == "messages":
                text = "".join(
                    item["text"] for item in data["content"] if item["type"] == "text"
                )
                calls = [item for item in data["content"] if item["type"] == "tool_use"]
            else:
                text = "".join(
                    c["text"]
                    for item in data["output"]
                    if item["type"] == "message"
                    for c in item["content"]
                    if c["type"] == "output_text"
                )
                calls = [
                    item for item in data["output"] if item["type"] == "function_call"
                ]
        assert text == ("beforeafter" if valid else body)
        assert bool(calls) is valid


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("tool_history", [False, True])
def test_k2_responses_normalizes_assistant_history(monkeypatch, stream, tool_history):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from fastapi.testclient import TestClient
    from jinja2 import TemplateError

    from omlx.engine.batched import BatchedEngine
    from omlx.server import _server_state, app

    class StrictK2Tokenizer(MockTokenizer):
        def apply_chat_template(self, messages, **kwargs):
            for message in messages:
                if message["role"] == "assistant" and not isinstance(
                    message.get("reasoning_content"), str
                ):
                    raise TemplateError("Assistant message is missing a thinking field")
            return super().apply_chat_template(messages, **kwargs)

    engine = BatchedEngine("test-model")
    engine._loaded = True
    engine._model = SimpleNamespace(args=SimpleNamespace(model_type="k2_horizon"))
    engine._tokenizer = StrictK2Tokenizer()
    engine._engine = SimpleNamespace(engine=SimpleNamespace(scheduler=object()))
    monkeypatch.setattr(engine, "_preflight_or_raise_with_eviction", AsyncMock())
    output = MockGenerationOutput(
        text="Done",
        new_text="Done",
        completion_tokens=1,
        finished=True,
        finish_reason="stop",
    )
    monkeypatch.setattr(engine, "generate", AsyncMock(return_value=output))

    async def generate_stream(*args, **kwargs):
        yield output

    monkeypatch.setattr(engine, "stream_generate", generate_stream)
    monkeypatch.setattr(_server_state, "engine_pool", MockEnginePool(engine))
    monkeypatch.setattr(_server_state, "default_model", "test-model")
    history = [{"role": "user", "content": "Read the file"}]
    if tool_history:
        history.extend(
            [
                {
                    "type": "function_call",
                    "call_id": "call_read",
                    "name": "read",
                    "arguments": '{"path":"test.py"}',
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_read",
                    "output": "hello",
                },
            ]
        )
    else:
        history.append({"role": "assistant", "content": "Hello"})
    history.append({"role": "user", "content": "Continue"})
    response = TestClient(app).post(
        "/v1/responses",
        json={"model": "test-model", "input": history, "stream": stream},
    )
    assert response.status_code == 200, response.text
    if stream:
        assert "response.completed" in response.text
        assert "response.failed" not in response.text
    else:
        assert response.json()["status"] == "completed"


@pytest.mark.asyncio
@pytest.mark.parametrize("api", ["chat", "anthropic", "responses"])
@pytest.mark.parametrize("chunk_size", [1, 7])
@pytest.mark.parametrize("value", ["123", 'print("</function>")'])
async def test_naked_qwen_calls_preserve_arguments_without_streamed_xml(
    api, chunk_size, value
):
    from mlx_lm.tool_parsers.qwen3_coder import parse_tool_call

    from omlx.api.anthropic_models import MessagesRequest
    from omlx.api.openai_models import ChatCompletionRequest
    from omlx.api.responses_models import ResponsesRequest
    from omlx.server import (
        stream_anthropic_messages,
        stream_chat_completion,
        stream_responses_api,
    )

    engine = MockBaseEngine()
    engine._supports_early_tool_call_streaming = True
    engine.tokenizer.has_tool_calling = True
    engine.tokenizer.tool_call_start = "<tool_call>"
    engine.tokenizer.tool_call_end = "</tool_call>"
    engine.tokenizer.tool_parser = parse_tool_call
    block = f"<function=write><parameter=content>{value}</parameter></function>"
    raw = "Before " + block + "\n</tool_call> After"
    outputs = [
        MockGenerationOutput(
            text=raw[: i + chunk_size],
            new_text=raw[i : i + chunk_size],
            completion_tokens=10,
        )
        for i in range(0, len(raw), chunk_size)
    ]
    outputs.append(
        MockGenerationOutput(
            text=raw,
            new_text="",
            completion_tokens=10,
            finished=True,
            finish_reason="stop",
        )
    )
    engine.set_stream_outputs(outputs)
    schema = {"type": "object", "properties": {"content": {"type": "string"}}}
    tools = [{"type": "function", "function": {"name": "write", "parameters": schema}}]
    messages = [{"role": "user", "content": "Write a file"}]
    if api == "chat":
        request = ChatCompletionRequest(
            model="test-model", messages=messages, stream=True, tools=tools
        )
        iterator = stream_chat_completion(
            engine, messages, request, tools=tools, max_tokens=256
        )
    elif api == "anthropic":
        request = MessagesRequest(
            model="test-model",
            messages=messages,
            stream=True,
            max_tokens=256,
            tools=[{"name": "write", "input_schema": schema}],
        )
        iterator = stream_anthropic_messages(
            engine, messages, request, tools=tools, max_tokens=256
        )
    else:
        request = ResponsesRequest(
            model="test-model", input="Write a file", stream=True
        )
        iterator = stream_responses_api(
            engine, messages, request, tools=tools, max_tokens=256, store_response=False
        )
    events = [event async for event in iterator]
    payloads = [
        json.loads(line[6:])
        for event in events
        for line in event.splitlines()
        if line.startswith("data: {")
    ]
    if api == "chat":
        deltas = [c.get("delta", {}) for p in payloads for c in p.get("choices", [])]
        content = "".join(d.get("content", "") or "" for d in deltas)
        calls = [tc for d in deltas for tc in d.get("tool_calls", [])]
        assert len(calls) == 1
        arguments = calls[0]["function"]["arguments"]
        assert any(
            c.get("finish_reason") == "tool_calls"
            for p in payloads
            for c in p.get("choices", [])
        )
    elif api == "anthropic":
        content = "".join(p.get("delta", {}).get("text", "") for p in payloads)
        calls = [
            p for p in payloads if p.get("content_block", {}).get("type") == "tool_use"
        ]
        assert len(calls) == 1
        arguments = "".join(
            p.get("delta", {}).get("partial_json", "") for p in payloads
        )
        assert any(
            p.get("delta", {}).get("stop_reason") == "tool_use" for p in payloads
        )
    else:
        content = "".join(
            p["delta"]
            for p in payloads
            if p.get("type") == "response.output_text.delta"
        )
        calls = [
            p
            for p in payloads
            if p.get("type") == "response.function_call_arguments.done"
        ]
        assert len(calls) == 1
        arguments = calls[0]["arguments"]
    assert content == "Before  After"
    assert json.loads(arguments) == {"content": value}


# Use the real Qwen parser and SSE handlers with fixed model output.
_RECOVERY_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "write",
            "parameters": {
                "type": "object",
                "properties": {"content": {"type": "string"}},
                "required": ["content"],
            },
        },
    }
]
_RECOVERY_CALL = (
    "<tool_call><function=write><parameter=content>"
    "hello</parameter></function></tool_call>"
)


async def _recovery_stream(
    raw,
    api="chat",
    chunk_size=7,
    finish_reason="stop",
    closed=None,
    cancel=False,
    *,
    tools=None,
    qwen_parser=True,
    tool_call_start="<tool_call>",
    tool_call_end="</tool_call>",
):
    from omlx.api.anthropic_models import MessagesRequest
    from omlx.api.openai_models import ChatCompletionRequest
    from omlx.api.responses_models import ResponsesRequest
    from omlx.server import (
        stream_anthropic_messages,
        stream_chat_completion,
        stream_responses_api,
    )

    engine = MockBaseEngine()
    engine._supports_early_tool_call_streaming = True
    engine.tokenizer.has_tool_calling = True
    engine.tokenizer.tool_call_start = tool_call_start
    engine.tokenizer.tool_call_end = tool_call_end
    if qwen_parser:
        from mlx_lm.tool_parsers.qwen3_coder import parse_tool_call

        engine.tokenizer.tool_parser = parse_tool_call
    stream_tools = tools if tools is not None else _RECOVERY_TOOLS
    engine.set_stream_outputs(
        [
            MockGenerationOutput(
                text=raw[: i + chunk_size], new_text=raw[i : i + chunk_size]
            )
            for i in range(0, len(raw), chunk_size)
        ]
        + [MockGenerationOutput(text=raw, finished=True, finish_reason=finish_reason)]
    )
    if closed is not None:
        original_stream = engine.stream_chat

        async def tracked_stream(**kwargs):
            try:
                async for output in original_stream(**kwargs):
                    yield output
            finally:
                closed.append(True)

        engine.stream_chat = tracked_stream
    messages = [{"role": "user", "content": "Write hello"}]
    if api == "chat":
        request = ChatCompletionRequest(model="test", messages=messages, stream=True)
        stream = stream_chat_completion(
            engine, messages, request, tools=stream_tools
        )
    elif api == "anthropic":
        request = MessagesRequest(
            model="test", messages=messages, max_tokens=1024, stream=True
        )
        stream = stream_anthropic_messages(
            engine, messages, request, tools=stream_tools
        )
    else:
        request = ResponsesRequest(model="test", input="Write hello", stream=True)
        stream = stream_responses_api(
            engine, messages, request, tools=stream_tools, store_response=False
        )
    events = []
    async for event in stream:
        for line in event.splitlines():
            if line.startswith("data: {"):
                events.append(json.loads(line[6:]))
        if cancel and '"tool_calls"' in event:
            await stream.aclose()
            break
    return events


def _recovery_calls(events, api):
    if api == "chat":
        return [
            {"id": tc["id"], **tc["function"]}
            for e in events
            for c in e.get("choices", [])
            for tc in c.get("delta", {}).get("tool_calls", [])
        ]
    if api == "anthropic":
        calls = {}
        for event in events:
            block, delta = event.get("content_block", {}), event.get("delta", {})
            if block.get("type") == "tool_use":
                calls[event["index"]] = {
                    "id": block["id"],
                    "name": block["name"],
                    "arguments": "",
                }
            if delta.get("type") == "input_json_delta":
                calls[event["index"]]["arguments"] += delta["partial_json"]
        stopped = {e["index"] for e in events if e.get("type") == "content_block_stop"}
        assert calls.keys() <= stopped
        return list(calls.values())
    return [
        e["item"]
        for e in events
        if e.get("type") == "response.output_item.done"
        and e["item"]["type"] == "function_call"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "api,chunk_size",
    [
        ("chat", 1),
        ("chat", 7),
        ("chat", 4096),
        ("anthropic", 7),
        ("responses", 7),
    ],
)
@pytest.mark.parametrize(
    "shape", ["complete", "outer_close_missing", "unknown", "repeated"]
)
async def test_qwen_recovery_delivers_calls_once(api, chunk_size, shape):
    raw = _RECOVERY_CALL
    if shape == "outer_close_missing":
        raw = raw.removesuffix("</tool_call>")
    elif shape == "unknown":
        raw = raw.replace("function=write", "function=todo_write")
    elif shape == "repeated":
        raw += raw.removesuffix("</tool_call>")
    events = await _recovery_stream("Before " + raw, api, chunk_size)
    calls = _recovery_calls(events, api)
    assert [c["name"] for c in calls] == (
        ["todo_write"]
        if shape == "unknown"
        else ["write"] * (2 if shape == "repeated" else 1)
    )
    assert all(json.loads(c["arguments"]) == {"content": "hello"} for c in calls)
    ids = [c.get("call_id", c["id"]) for c in calls]
    assert all(ids) and len(set(ids)) == len(calls)
    assert not any("error" in e or e.get("type") == "response.failed" for e in events)
    if api == "chat":
        indexes = [
            tc["index"]
            for e in events
            for c in e.get("choices", [])
            for tc in c.get("delta", {}).get("tool_calls", [])
        ]
        assert indexes == list(range(len(calls)))
        assert [
            c["finish_reason"]
            for e in events
            for c in e.get("choices", [])
            if c.get("finish_reason")
        ] == ["tool_calls"]
        assert (
            "".join(
                c.get("delta", {}).get("content", "")
                for e in events
                for c in e.get("choices", [])
            )
            == "Before "
        )

    elif api == "anthropic":
        assert events[-1]["type"] == "message_stop"
        assert [
            e["delta"]["stop_reason"]
            for e in events
            if e.get("type") == "message_delta"
        ] == ["tool_use"]
    else:
        assert events[-1]["type"] == "response.completed"
        response = events[-1]["response"]
        assert response["status"] == "completed"
        assert [
            item for item in response["output"] if item["type"] == "function_call"
        ] == calls


@pytest.mark.asyncio
@pytest.mark.parametrize("api", ["chat", "anthropic", "responses"])
@pytest.mark.parametrize(
    "valid_prefix,bad,code",
    [
        (
            False,
            "<tool_call><function=write><parameter=content>cut",
            "incomplete_tool_call",
        ),
        (
            True,
            "<tool_call><function=write><parameter=content>cut",
            "incomplete_tool_call",
        ),
        (False, "<tool_call>not a function</tool_call>", "invalid_tool_call"),
    ],
)
async def test_qwen_unrecoverable_sibling_is_not_success(api, valid_prefix, bad, code):
    events = await _recovery_stream((_RECOVERY_CALL if valid_prefix else "") + bad, api)
    calls = _recovery_calls(events, api)
    assert len(calls) == int(valid_prefix)
    if api == "responses":
        assert events[-1]["type"] == "response.failed"
        assert events[-1]["response"]["error"]["code"] == code
    else:
        assert [e["error"]["code"] for e in events if "error" in e] == [code]
        if api == "anthropic":
            assert not any(e.get("type") == "message_delta" for e in events)
    if api == "chat":
        assert not any(
            c.get("finish_reason") for e in events for c in e.get("choices", [])
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("api", ["chat", "anthropic", "responses"])
@pytest.mark.parametrize(
    "raw,calls",
    [
        (_RECOVERY_CALL.removesuffix("</tool_call>"), 0),
        (
            "Saving. "
            + _RECOVERY_CALL
            + "<tool_call><function=write><parameter=content>cut",
            1,
        ),
    ],
    ids=["missing_close", "valid_sibling"],
)
async def test_qwen_length_cut_call_reports_length(api, raw, calls):
    events = await _recovery_stream(raw, api, finish_reason="length")

    assert len(_recovery_calls(events, api)) == calls
    assert _recovery_error_codes(events, api) == []
    assert "<tool_call>" not in _recovery_text(events, api)
    if api == "chat":
        assert _chat_finish_reasons(events) == ["length"]
    elif api == "anthropic":
        assert [
            e["delta"]["stop_reason"]
            for e in events
            if e.get("type") == "message_delta"
        ] == ["max_tokens"]
    else:
        assert events[-1]["type"] == "response.incomplete"


@pytest.mark.asyncio
async def test_qwen_closed_envelope_with_unclosed_parameter_never_emits_call():
    events = await _recovery_stream(
        "<tool_call><function=write><parameter=content>cut</function></tool_call>"
    )
    assert not _recovery_calls(events, "chat")
    assert events[-1]["error"]["code"] == "invalid_tool_call"


@pytest.mark.asyncio
@pytest.mark.parametrize("api", ["chat", "anthropic", "responses"])
@pytest.mark.parametrize("raw", ["", "All done."], ids=["no_text", "prose"])
async def test_tool_calls_finish_without_calls_is_invalid(api, raw):
    events = await _recovery_stream(raw, api, finish_reason="tool_calls")

    assert _recovery_error_codes(events, api) == ["invalid_tool_call"]
    assert _recovery_calls(events, api) == []
    if api == "chat":
        assert _chat_finish_reasons(events) == []
    elif api == "anthropic":
        assert not any(e.get("type") == "message_delta" for e in events)
    else:
        assert events[-1]["type"] == "response.failed"


def test_nonstream_tool_calls_finish_without_calls_is_invalid(monkeypatch):
    client = _nonstream_tool_call_client(
        monkeypatch, "All done.", qwen_parser=False, finish_reason="tool_calls"
    )
    response = client.post(
        "/v1/chat/completions",
        json=_NONSTREAM_RECOVERY_REQUESTS["/v1/chat/completions"],
    )
    client.close()

    assert response.status_code == 500, response.text
    assert response.json()["error"]["code"] == "invalid_tool_call"


# Prose that quotes the control marker. The filter withholds it to EOF, but
# nothing here is a tool call payload.
_RECOVERY_PROSE = (
    "The tag <tool_call> is how qwen calls a tool. This sentence must survive. END"
)
_RECOVERY_PROSE_REPEAT = (
    "The tag <tool_call> is how qwen calls a tool. It is named again in a "
    "fence:\n```\n<tool_call>\n```\nOnly the name is quoted. END"
)
_RECOVERY_MALFORMED_CLOSED = (
    "<tool_call><function=write><parameter=content>cut</tool_call>"
)
_RECOVERY_TRUNCATED_JSON = '<tool_call>{"name":"write","arguments":{"content":"cut'

# Exact issue-body sample from #3153. Option 1 (close the envelope and recover
# a structured websearch call) is intentionally skipped: the model omitted
# </function></tool_call> and used bare query= rather than <parameter=query>.
# Inventing those closers/args would hide the incomplete_tool_call failure.
_ISSUE_3153_UNCLOSED = (
    "I have comprehensive material. Let me do one final targeted check...\n"
    "\n"
    "<tool_call>\n"
    "<function=websearch>\n"
    'query="Flowable Work platform-api analytics process-instance query '
    'endpoint frequency duration chart data REST" numResults=5'
)
_ISSUE_3153_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "websearch",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "numResults": {"type": "integer"},
                },
            },
        },
    }
]
_ISSUE_3153_FRAGMENT = "<tool_call>\n<function=websearch>"


def _recovery_text(events, api):
    if api == "chat":
        return "".join(
            c.get("delta", {}).get("content") or ""
            for e in events
            for c in e.get("choices", [])
        )
    if api == "anthropic":
        return "".join(
            e.get("delta", {}).get("text") or ""
            for e in events
            if e.get("type") == "content_block_delta"
        )
    return "".join(
        e.get("delta") or ""
        for e in events
        if e.get("type") == "response.output_text.delta"
    )


def _recovery_error_codes(events, api):
    codes = [e["error"]["code"] for e in events if "error" in e]
    if api == "responses":
        codes += [
            e["response"]["error"]["code"]
            for e in events
            if e.get("type") == "response.failed"
        ]
    return codes


@pytest.mark.asyncio
@pytest.mark.parametrize("api", ["chat", "anthropic", "responses"])
@pytest.mark.parametrize("chunk_size", [1, 4096])
async def test_withheld_prose_after_literal_marker_is_delivered(api, chunk_size):
    events = await _recovery_stream(_RECOVERY_PROSE, api, chunk_size=chunk_size)

    assert _recovery_error_codes(events, api) == []
    assert _recovery_text(events, api) == _RECOVERY_PROSE


@pytest.mark.asyncio
@pytest.mark.parametrize("api", ["chat", "anthropic", "responses"])
@pytest.mark.parametrize(
    "qwen_parser", [True, False], ids=["qwen3_coder", "no_qwen_parser"]
)
async def test_unclosed_marker_in_reasoning_keeps_answer(api, qwen_parser):
    raw = "<think>I could wrap a <tool_call> to write it, but no.</think>Done."
    events = await _recovery_stream(raw, api, qwen_parser=qwen_parser)

    assert _recovery_error_codes(events, api) == []
    assert _recovery_text(events, api) == "Done."


@pytest.mark.asyncio
@pytest.mark.parametrize("api", ["chat", "anthropic", "responses"])
async def test_length_cut_payload_without_qwen_parser_keeps_length(api):
    events = await _recovery_stream(
        _RECOVERY_TRUNCATED_JSON, api, finish_reason="length", qwen_parser=False
    )

    assert _recovery_error_codes(events, api) == []
    assert _recovery_text(events, api) == _RECOVERY_TRUNCATED_JSON
    if api == "chat":
        assert _chat_finish_reasons(events) == ["length"]


@pytest.mark.parametrize(
    "raw,qwen_parser,content",
    [
        (_RECOVERY_TRUNCATED_JSON, False, _RECOVERY_TRUNCATED_JSON),
        ("Saving. <tool_call><function=write><parameter=content>cut", True, "Saving."),
    ],
    ids=["no_qwen_parser", "qwen3_coder"],
)
def test_nonstream_length_cut_payload_keeps_length(
    monkeypatch, raw, qwen_parser, content
):
    client = _nonstream_tool_call_client(
        monkeypatch, raw, qwen_parser=qwen_parser, finish_reason="length"
    )
    response = client.post(
        "/v1/chat/completions",
        json=_NONSTREAM_RECOVERY_REQUESTS["/v1/chat/completions"],
    )
    client.close()

    assert response.status_code == 200, response.text
    choice = response.json()["choices"][0]
    assert choice["message"]["content"] == content
    assert choice["finish_reason"] == "length"


@pytest.mark.asyncio
async def test_recoverable_quoted_marker_without_qwen_parser():
    """Quoted-marker prose must still recover when parse_errors is empty."""
    events = await _recovery_stream(_RECOVERY_PROSE, "chat", qwen_parser=False)

    assert _recovery_error_codes(events, "chat") == []
    assert _recovery_text(events, "chat") == _RECOVERY_PROSE
    assert _chat_finish_reasons(events) == ["stop"]


@pytest.mark.asyncio
@pytest.mark.parametrize("api", ["chat", "anthropic", "responses"])
@pytest.mark.parametrize(
    "wrapper",
    [("<tool_call>", "</tool_call>"), ("<|tool_call|>", "<|/tool_call|>")],
)
@pytest.mark.parametrize("chunk_size", [1, 4096])
async def test_quoted_function_prefix_before_wrapped_call_delivers_prose_and_call(
    api, wrapper, chunk_size
):
    open_m, close_m = wrapper
    prose = (
        "The body starts with `<function=...` "
        "(and `<function=, </function>, <parameter=`) "
        "because the encoder emits it.\n\n"
    )
    envelope = (
        f"{open_m}\n<function=write>\n<parameter=content>\n"
        'TOOL_CLOSE = "</function>"\n</parameter>\n</function>\n'
        f"{close_m}"
    )
    events = await _recovery_stream(
        prose + envelope,
        api,
        chunk_size=chunk_size,
        tool_call_start=open_m,
        tool_call_end=close_m,
    )

    assert _recovery_error_codes(events, api) == []
    assert _recovery_text(events, api) == prose
    assert len(_recovery_calls(events, api)) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("api", ["chat", "anthropic", "responses"])
@pytest.mark.parametrize(
    "raw,expected",
    [
        (
            "Intro <function=... before.\n\n"
            "<|tool_call|>\n<function=write>\n<parameter=content>hi</parameter>\n"
            "</function>\n<|/tool_call|>\nAfter <function=... tail.",
            "Intro <function=... before.\n\n\nAfter <function=... tail.",
        ),
        (
            "<|tool_call|>\n<function=write>\n<parameter=content>hi</parameter>\n"
            "</function>\n<|/tool_call|>\nAfter <function=... tail.",
            "\nAfter <function=... tail.",
        ),
    ],
)
async def test_quoted_function_prefix_after_wrapped_call_delivers_tail(
    api, raw, expected
):
    events = await _recovery_stream(
        raw,
        api,
        chunk_size=1,
        tool_call_start="<|tool_call|>",
        tool_call_end="<|/tool_call|>",
    )

    assert _recovery_error_codes(events, api) == []
    expected_text = expected.lstrip("\n") if api == "anthropic" else expected
    assert _recovery_text(events, api) == expected_text
    assert len(_recovery_calls(events, api)) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("api", ["chat", "anthropic", "responses"])
async def test_truncated_custom_wrapper_after_quoted_function_prefix_fails(api):
    raw = 'The tag <function=... is it. Now: <|tool_call|>write(content="hel'
    events = await _recovery_stream(
        raw,
        api,
        chunk_size=1,
        tool_call_start="<|tool_call|>",
        tool_call_end="<|/tool_call|>",
    )

    assert _recovery_error_codes(events, api) == ["incomplete_tool_call"]
    assert not _recovery_calls(events, api)
    assert _recovery_text(events, api) == "The tag "


@pytest.mark.asyncio
@pytest.mark.parametrize("api", ["chat", "anthropic", "responses"])
@pytest.mark.parametrize(
    "raw",
    [
        "The body starts with `<function=...` because the encoder emits it.",
        "Tags are <function=, </function>, and <parameter= in XML.",
        "The prefix is `<function=` in Qwen XML.",
        "The prefix is <function= here.",
    ],
)
async def test_quoted_function_prefix_without_call_recovers_at_eof(api, raw):
    events = await _recovery_stream(raw, api, chunk_size=1)

    assert _recovery_error_codes(events, api) == []
    assert _recovery_text(events, api) == raw
    assert not _recovery_calls(events, api)


@pytest.mark.asyncio
@pytest.mark.parametrize("api", ["chat", "anthropic", "responses"])
async def test_undeclared_naked_function_still_streams_as_tool_call(api):
    raw = "<function=search><parameter=query>omlx</parameter></function>"
    events = await _recovery_stream(raw, api, chunk_size=1)

    assert _recovery_error_codes(events, api) == []
    assert _recovery_text(events, api) == ""
    assert len(_recovery_calls(events, api)) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("api", ["chat", "anthropic", "responses"])
@pytest.mark.parametrize(
    "raw,visible",
    [
        (_RECOVERY_TRUNCATED_JSON, ""),
        ("<function=write><parameter=content>cut", ""),
        ('<function=write>{"content": "hi"}</function>', ""),
        ('<function=write>{"content": "hi"}', ""),
        ("<function=run><|im_start|>code", ""),
        ("Saving now <function=wri", "Saving now "),
        ("<function=", ""),
        ("<tool_call>", ""),
        (
            "The tag <tool_call> is it. Now calling: " + _RECOVERY_TRUNCATED_JSON,
            "The tag ",
        ),
        (
            "The tag <function=... is it. Now calling: " + _RECOVERY_TRUNCATED_JSON,
            "The tag ",
        ),
        (
            'The tag <function=... is it. Now calling: <tool_call>write(content="hel',
            "The tag ",
        ),
        (
            "The tag <function=... is it. Now calling: "
            "<tool_call>write\n<arg_key>content</arg_key><arg_value>cut",
            "The tag ",
        ),
        (
            "The tag <function=... is it. Now calling: "
            '<function name="write"><param name="content">cut',
            "The tag ",
        ),
        (
            "The tag <function=... is it. Now calling: "
            '<minimax:tool_call><invoke name="write"><parameter name="content">cut',
            "The tag ",
        ),
        (_RECOVERY_MALFORMED_CLOSED + " The tag <tool_call> is it. END", " The tag "),
        ('Saving now. <tool_call>write(content="hel', "Saving now. "),
    ],
)
async def test_withheld_tool_payload_is_not_recovered(api, raw, visible):
    events = await _recovery_stream(raw, api)

    assert _recovery_error_codes(events, api) == ["incomplete_tool_call"]
    assert not _recovery_calls(events, api)
    assert _recovery_text(events, api) == visible


def _chat_finish_reasons(events):
    return [
        c["finish_reason"]
        for e in events
        for c in e.get("choices", [])
        if c.get("finish_reason")
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("api", ["chat", "anthropic", "responses"])
@pytest.mark.parametrize(
    "qwen_parser",
    [True, False],
    ids=["qwen3_coder", "no_qwen_parser"],
)
async def test_unclosed_tool_envelope_3153_is_not_stop_content(api, qwen_parser):
    """Unclosed tool envelope at EOF must not finish as ordinary stop content.

    Companion ``no_qwen_parser`` covers parsers that leave parse_errors empty.
    """
    events = await _recovery_stream(
        _ISSUE_3153_UNCLOSED,
        api,
        tools=_ISSUE_3153_TOOLS,
        qwen_parser=qwen_parser,
    )
    content = _recovery_text(events, api)
    # Falsifier from the issue: success-looking stop plus the withheld fragment.
    if api == "chat":
        assert not (
            _chat_finish_reasons(events) == ["stop"]
            and _ISSUE_3153_FRAGMENT in content
        )
        assert not any(
            c.get("finish_reason") for e in events for c in e.get("choices", [])
        )
    assert _ISSUE_3153_FRAGMENT not in content
    assert "<function=websearch>" not in content
    assert _recovery_error_codes(events, api) == ["incomplete_tool_call"]
    assert not _recovery_calls(events, api)


@pytest.mark.asyncio
async def test_withheld_prose_after_delivered_call_is_not_recovered():
    raw = _RECOVERY_CALL + " then <tool_call> prose that must not be recovered. END"
    events = await _recovery_stream(raw, "chat")

    assert _recovery_error_codes(events, "chat") == ["incomplete_tool_call"]
    assert _recovery_text(events, "chat") == " then "
    assert len(_recovery_calls(events, "chat")) == 1


@pytest.mark.asyncio
async def test_recovered_prose_reaches_responses_final_text():
    events = await _recovery_stream(_RECOVERY_PROSE, "responses")

    done = [e["text"] for e in events if e.get("type") == "response.output_text.done"]
    completed = [
        item["content"][0]["text"]
        for e in events
        if e.get("type") == "response.completed"
        for item in e["response"].get("output", [])
        if item.get("type") == "message"
    ]
    assert done == completed == [_RECOVERY_PROSE]


def _nonstream_tool_call_client(
    monkeypatch,
    body: str,
    *,
    qwen_parser=True,
    finish_reason="stop",
    tool_call_start="<tool_call>",
    tool_call_end="</tool_call>",
):
    """Return a client whose model generates ``body`` for non-stream requests."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from fastapi.testclient import TestClient

    from omlx.engine.batched import BatchedEngine
    from omlx.server import _server_state, app

    engine = BatchedEngine("test-model")
    engine._loaded = True
    engine._model = SimpleNamespace(args=SimpleNamespace(model_type="qwen3"))
    engine._tokenizer = MockTokenizer()
    engine._tokenizer.has_tool_calling = True
    engine._tokenizer.tool_call_start = tool_call_start
    engine._tokenizer.tool_call_end = tool_call_end
    if qwen_parser:
        from mlx_lm.tool_parsers.qwen3_coder import parse_tool_call

        engine._tokenizer.tool_parser = parse_tool_call
    engine._engine = SimpleNamespace(engine=SimpleNamespace(scheduler=object()))
    monkeypatch.setattr(engine, "_preflight_or_raise_with_eviction", AsyncMock())

    output = MockGenerationOutput(
        text=body,
        new_text=body,
        completion_tokens=4,
        finished=True,
        finish_reason=finish_reason,
    )
    monkeypatch.setattr(engine, "generate", AsyncMock(return_value=output))

    async def generate_stream(*args, **kwargs):
        yield output

    monkeypatch.setattr(engine, "stream_generate", generate_stream)
    monkeypatch.setattr(_server_state, "engine_pool", MockEnginePool(engine))
    monkeypatch.setattr(_server_state, "default_model", "test-model")
    return TestClient(app)




_NONSTREAM_RECOVERY_REQUESTS = {
    "/v1/chat/completions": {
        "model": "test-model",
        "messages": [{"role": "user", "content": "Write hello"}],
        "stream": False,
        "tools": _RECOVERY_TOOLS,
    },
    "/v1/messages": {
        "model": "test-model",
        "max_tokens": 128,
        "messages": [{"role": "user", "content": "Write hello"}],
        "tools": [
            {
                "name": "write",
                "input_schema": {
                    "type": "object",
                    "properties": {"content": {"type": "string"}},
                },
            }
        ],
    },
    "/v1/responses": {
        "model": "test-model",
        "input": "Write hello",
        "store": False,
        "tools": [
            {
                "type": "function",
                "name": "write",
                "parameters": {
                    "type": "object",
                    "properties": {"content": {"type": "string"}},
                },
            }
        ],
    },
}


@pytest.mark.parametrize("path", list(_NONSTREAM_RECOVERY_REQUESTS))
@pytest.mark.parametrize(
    "raw,tools",
    [
        (_RECOVERY_PROSE, True),
        (_RECOVERY_PROSE_REPEAT, True),
        # Markup is filtered only for tool requests, like the stream path.
        (_RECOVERY_TRUNCATED_JSON, False),
    ],
)
def test_nonstream_quoted_marker_is_delivered(monkeypatch, path, raw, tools):
    request = dict(_NONSTREAM_RECOVERY_REQUESTS[path])
    if not tools:
        del request["tools"]
    client = _nonstream_tool_call_client(monkeypatch, raw)
    response = client.post(path, json=request)
    client.close()

    assert response.status_code == 200, response.text
    body = response.json()
    if path == "/v1/chat/completions":
        assert body["choices"][0]["message"]["content"] == raw
        assert body["choices"][0]["finish_reason"] == "stop"
    elif path == "/v1/messages":
        assert body["content"][0]["text"] == raw
    else:
        texts = [
            part["text"]
            for item in body["output"]
            if item["type"] == "message"
            for part in item["content"]
        ]
        assert texts == [raw]


@pytest.mark.parametrize(
    "raw",
    [
        _RECOVERY_TRUNCATED_JSON,
        "The tag <tool_call> is it. Now calling: " + _RECOVERY_TRUNCATED_JSON,
        "The tag <function=... is it. Now calling: " + _RECOVERY_TRUNCATED_JSON,
        'The tag <function=... is it. Now calling: <tool_call>write(content="hel',
        "The tag <function=... is it. Now calling: "
        "<tool_call>write\n<arg_key>content</arg_key><arg_value>cut",
        "The tag <function=... is it. Now calling: "
        '<function name="write"><param name="content">cut',
        "The tag <function=... is it. Now calling: "
        '<minimax:tool_call><invoke name="write"><parameter name="content">cut',
        _RECOVERY_MALFORMED_CLOSED + " The tag <tool_call> is it. END",
        'Saving now. <tool_call>write(content="hel',
        "<tool_call>\n<|im_start|>function: run>\n<parameter=code>cut",
        '<function=write>{"content": "hi"}</function>',
        '<function=write>{"content": "hi"}',
        "<function=run><|im_start|>code",
        "Saving now <function=wri",
        "<function=",
    ],
)
def test_nonstream_truncated_or_malformed_call_still_fails(monkeypatch, raw):
    client = _nonstream_tool_call_client(monkeypatch, raw)
    response = client.post(
        "/v1/chat/completions",
        json=_NONSTREAM_RECOVERY_REQUESTS["/v1/chat/completions"],
    )
    client.close()

    assert response.status_code == 500, response.text
    assert response.json()["error"]["code"] == "incomplete_tool_call"


@pytest.mark.parametrize("path", list(_NONSTREAM_RECOVERY_REQUESTS))
@pytest.mark.parametrize(
    "raw",
    [
        "The body starts with `<function=...` because the encoder emits it.",
        "Tags are <function=, </function>, and <parameter= in XML.",
        "The prefix is `<function=` in Qwen XML.",
        "The prefix is <function= here.",
    ],
)
def test_nonstream_quoted_function_prefix_is_delivered(monkeypatch, path, raw):
    client = _nonstream_tool_call_client(monkeypatch, raw)
    response = client.post(path, json=_NONSTREAM_RECOVERY_REQUESTS[path])
    client.close()

    assert response.status_code == 200, response.text
    body = response.json()
    if path == "/v1/chat/completions":
        assert body["choices"][0]["message"]["content"] == raw
        assert body["choices"][0]["finish_reason"] == "stop"
    elif path == "/v1/messages":
        assert body["content"][0]["text"] == raw
    else:
        texts = [
            part["text"]
            for item in body["output"]
            if item["type"] == "message"
            for part in item["content"]
        ]
        assert texts == [raw]


@pytest.mark.parametrize(
    "wrapper",
    [("<tool_call>", "</tool_call>"), ("<|tool_call|>", "<|/tool_call|>")],
)
@pytest.mark.parametrize("qwen_parser", [True, False], ids=["qwen3_coder", "fallback"])
def test_nonstream_quoted_function_prefix_with_wrapped_call(
    monkeypatch, wrapper, qwen_parser
):
    open_m, close_m = wrapper
    prose = (
        "The body starts with `<function=...` "
        "(and `<function=, </function>, <parameter=`) "
        "because the encoder emits it."
    )
    payload = 'TOOL_CLOSE = "</function>"'
    raw = (
        f"{prose}\n\n{open_m}\n<function=write>\n<parameter=content>\n"
        f"{payload}\n</parameter>\n</function>\n{close_m}"
    )
    client = _nonstream_tool_call_client(
        monkeypatch,
        raw,
        qwen_parser=qwen_parser,
        tool_call_start=open_m,
        tool_call_end=close_m,
    )
    response = client.post(
        "/v1/chat/completions",
        json=_NONSTREAM_RECOVERY_REQUESTS["/v1/chat/completions"],
    )
    client.close()

    assert response.status_code == 200, response.text
    choice = response.json()["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["content"] == prose
    assert open_m not in choice["message"]["content"]
    assert close_m not in choice["message"]["content"]
    calls = choice["message"]["tool_calls"]
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "write"
    assert json.loads(calls[0]["function"]["arguments"]) == {"content": payload}


def test_nonstream_undeclared_naked_function_parses_as_tool_call(monkeypatch):
    raw = "<function=search><parameter=query>omlx</parameter></function>"
    client = _nonstream_tool_call_client(monkeypatch, raw)
    response = client.post(
        "/v1/chat/completions",
        json=_NONSTREAM_RECOVERY_REQUESTS["/v1/chat/completions"],
    )
    client.close()

    assert response.status_code == 200, response.text
    choice = response.json()["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    calls = choice["message"]["tool_calls"]
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "search"
    assert json.loads(calls[0]["function"]["arguments"]) == {"query": "omlx"}


@pytest.mark.parametrize(
    "qwen_parser",
    [True, False],
    ids=["qwen3_coder", "no_qwen_parser"],
)
def test_unclosed_tool_envelope_3153_nonstream_is_not_stop(monkeypatch, qwen_parser):
    request = {
        "model": "test-model",
        "messages": [{"role": "user", "content": "Search"}],
        "stream": False,
        "tools": _ISSUE_3153_TOOLS,
    }
    client = _nonstream_tool_call_client(
        monkeypatch, _ISSUE_3153_UNCLOSED, qwen_parser=qwen_parser
    )
    response = client.post("/v1/chat/completions", json=request)
    client.close()

    assert response.status_code == 500, response.text
    body = response.json()
    assert body["error"]["code"] == "incomplete_tool_call"
    # Falsifier: a 200 stop completion that leaked the withheld fragment.
    assert "choices" not in body
    assert _ISSUE_3153_FRAGMENT not in response.text


@pytest.mark.asyncio
@pytest.mark.parametrize("api", ["chat", "anthropic", "responses"])
@pytest.mark.parametrize("raw", [_RECOVERY_CALL, "<tool_call><function=write>"])
async def test_qwen_terminal_processing_closes_model_generator(api, raw):
    closed = []
    await _recovery_stream(raw, api, closed=closed)
    assert closed == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize("delayed", [False, True])
async def test_tool_generation_error_code_survives_json_keepalive(delayed):
    import asyncio
    from types import SimpleNamespace

    from omlx.server import (
        _ToolCallGenerationError,
        _with_json_keepalive,
        http_exception_handler,
    )

    error = _ToolCallGenerationError(
        {"code": "incomplete_tool_call", "message": "Incomplete tool call"}
    )
    if delayed:

        async def fail():
            raise error

        task = asyncio.create_task(fail())
        body = "".join([part async for part in _with_json_keepalive(None, task)])
        response = json.loads(body)
    else:
        request = SimpleNamespace(
            url=SimpleNamespace(path="/v1/chat/completions"), method="POST"
        )
        result = await http_exception_handler(request, error)
        assert result.status_code == 500
        response = json.loads(result.body)
    assert response["error"]["code"] == "incomplete_tool_call"
    assert isinstance(response["error"]["message"], str)


@pytest.mark.asyncio
async def test_qwen_cancel_after_early_call_closes_model_generator():
    closed = []
    await _recovery_stream(_RECOVERY_CALL + "more text", closed=closed, cancel=True)
    assert closed == [True]


@pytest.mark.asyncio
async def test_qwen_malformed_first_call_does_not_consume_later_valid_call():
    raw = (
        "<tool_call><function=write><parameter=content>cut</tool_call>" + _RECOVERY_CALL
    )
    events = await _recovery_stream(raw)
    calls = _recovery_calls(events, "chat")
    assert len(calls) == 1
    assert json.loads(calls[0]["arguments"]) == {"content": "hello"}
    assert events[-1]["error"]["code"] == "invalid_tool_call"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "api,chunk_size",
    [("chat", 1), ("chat", 7), ("chat", 4096), ("anthropic", 7), ("responses", 7)],
)
@pytest.mark.parametrize(
    "value",
    [
        "Use <tool_call> for calls",
        '<tool_call>{"name":"read","arguments":{"path":"/example"}}</tool_call>',
    ],
)
@pytest.mark.parametrize("wrapped", [False, True])
async def test_attribute_cdata_preserves_write_call_in_stream(
    api, chunk_size, value, wrapped
):
    from omlx.api.openai_models import ChatCompletionRequest
    from omlx.api.anthropic_models import MessagesRequest
    from omlx.api.responses_models import ResponsesRequest
    from omlx.server import (
        stream_chat_completion,
        stream_anthropic_messages,
        stream_responses_api,
    )

    engine = MockBaseEngine()
    raw = (
        '<function name="write"><param name="content"><![CDATA['
        + value
        + "]]></param></function>"
    )
    if wrapped:
        raw = "<tool_call>" + raw + "</tool_call>"
    engine.set_stream_outputs(
        [
            MockGenerationOutput(
                text=raw[: i + chunk_size], new_text=raw[i : i + chunk_size]
            )
            for i in range(0, len(raw), chunk_size)
        ]
        + [MockGenerationOutput(text=raw, finished=True, finish_reason="stop")]
    )
    messages = [{"role": "user", "content": "Write the example"}]
    request = ChatCompletionRequest(model="test", messages=messages, stream=True)
    if api == "chat":
        stream = stream_chat_completion(
            engine, messages, request, tools=_RECOVERY_TOOLS
        )
    elif api == "anthropic":
        request = MessagesRequest(
            model="test", messages=messages, max_tokens=1024, stream=True
        )
        stream = stream_anthropic_messages(
            engine, messages, request, tools=_RECOVERY_TOOLS
        )
    else:
        request = ResponsesRequest(model="test", input="Write the example", stream=True)
        stream = stream_responses_api(
            engine, messages, request, tools=_RECOVERY_TOOLS, store_response=False
        )
    events = []
    async for event in stream:
        for line in event.splitlines():
            if line.startswith("data: {"):
                events.append(json.loads(line[6:]))
    calls = _recovery_calls(events, api)
    assert len(calls) == 1
    assert calls[0]["name"] == "write"
    assert json.loads(calls[0]["arguments"]) == {"content": value}
    if api == "chat":
        choices = [c for event in events for c in event.get("choices", [])]
        assert not any(c.get("delta", {}).get("content") for c in choices)
        assert any(c.get("finish_reason") == "tool_calls" for c in choices)
    elif api == "anthropic":
        assert not any(e.get("delta", {}).get("text") for e in events)
    else:
        assert not any(e.get("type") == "response.output_text.delta" for e in events)


def _responses_tool_call_client(monkeypatch, body: str):
    """A /v1/responses client whose model always generates ``body``."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from fastapi.testclient import TestClient

    from omlx.engine.batched import BatchedEngine
    from omlx.server import _server_state, app

    engine = BatchedEngine("test-model")
    engine._loaded = True
    engine._model = SimpleNamespace(args=SimpleNamespace(model_type="qwen3"))
    engine._tokenizer = MockTokenizer()
    engine._engine = SimpleNamespace(engine=SimpleNamespace(scheduler=object()))
    monkeypatch.setattr(engine, "_preflight_or_raise_with_eviction", AsyncMock())

    output = MockGenerationOutput(
        text=body,
        new_text=body,
        completion_tokens=4,
        finished=True,
        finish_reason="stop",
    )
    monkeypatch.setattr(engine, "generate", AsyncMock(return_value=output))

    async def generate_stream(*args, **kwargs):
        yield output

    monkeypatch.setattr(engine, "stream_generate", generate_stream)
    monkeypatch.setattr(_server_state, "engine_pool", MockEnginePool(engine))
    monkeypatch.setattr(_server_state, "default_model", "test-model")
    return TestClient(app)


def _response_output_items(response, stream: bool):
    if not stream:
        return response.json()["output"]
    return [
        event["item"]
        for line in response.text.splitlines()
        if line.startswith("data: ")
        for event in [json.loads(line[6:])]
        if event.get("type") == "response.output_item.done"
    ]


@pytest.mark.parametrize("stream", [False, True])
def test_responses_namespace_tool_round_trip(monkeypatch, stream):
    """A Codex-shaped namespace tool reaches the model and returns split (#3371)."""
    client = _responses_tool_call_client(
        monkeypatch,
        '<tool_call>{"name": "mcp__demo__get_weather", '
        '"arguments": {"city": "Paris"}}</tool_call>',
    )
    response = client.post(
        "/v1/responses",
        json={
            "model": "test-model",
            "input": "What is the weather in Paris?",
            "stream": stream,
            "tools": [
                {
                    "type": "namespace",
                    "name": "mcp__demo__",
                    "description": "Demo MCP server",
                    "tools": [
                        {
                            "type": "function",
                            "name": "get_weather",
                            "description": "Get the current weather for a city.",
                            "parameters": {
                                "type": "object",
                                "properties": {"city": {"type": "string"}},
                                "required": ["city"],
                            },
                        }
                    ],
                }
            ],
        },
    )
    assert response.status_code == 200, response.text

    items = _response_output_items(response, stream)
    calls = [item for item in items if item["type"] == "function_call"]
    assert len(calls) == 1, items
    assert calls[0]["name"] == "get_weather"
    assert calls[0]["namespace"] == "mcp__demo__"
    assert json.loads(calls[0]["arguments"]) == {"city": "Paris"}
    others = [item for item in items if item["type"] != "function_call"]
    assert others and all("namespace" not in item for item in others)


@pytest.mark.parametrize("stream", [False, True])
def test_responses_flat_tool_call_carries_no_namespace(monkeypatch, stream):
    """Flat function tools keep returning a bare name, on every item type."""
    client = _responses_tool_call_client(
        monkeypatch,
        "<think>Checking.</think>"
        '<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>',
    )
    response = client.post(
        "/v1/responses",
        json={
            "model": "test-model",
            "input": "What is the weather in Paris?",
            "stream": stream,
            "tools": [
                {
                    "type": "function",
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    },
                }
            ],
        },
    )
    assert response.status_code == 200, response.text

    items = _response_output_items(response, stream)
    calls = [item for item in items if item["type"] == "function_call"]
    assert len(calls) == 1, items
    assert calls[0]["name"] == "get_weather"
    assert {item["type"] for item in items} >= {"message", "reasoning"}
    assert all("namespace" not in item for item in items)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("stored_history", [False, True])
def test_responses_namespace_tool_continuation(
    monkeypatch, tmp_path, stream, stored_history
):
    import copy

    from omlx.api.responses_utils import ResponseStore
    from omlx.server import _server_state

    monkeypatch.setattr(
        _server_state, "responses_store", ResponseStore(state_dir=tmp_path)
    )
    captured = []
    apply_template = MockTokenizer.apply_chat_template

    def capture_template(self, messages, *args, **kwargs):
        captured.append(copy.deepcopy(messages))
        return apply_template(self, messages, *args, **kwargs)

    monkeypatch.setattr(MockTokenizer, "apply_chat_template", capture_template)
    client = _responses_tool_call_client(
        monkeypatch,
        '<tool_call>{"name":"mcp__demo__search_2","arguments":{}}</tool_call>'
        '<tool_call>{"name":"mcp__other__search","arguments":{}}</tool_call>',
    )
    groups = [
        {
            "type": "namespace",
            "name": namespace,
            "tools": [{"type": "function", "name": "search"}],
        }
        for namespace in ("mcp__demo", "mcp__other")
    ]
    payload = {
        "model": "test-model",
        "input": "Search both sources.",
        "stream": stream,
        "store": stored_history,
        "tools": [{"type": "function", "name": "mcp__demo__search"}, *groups],
    }
    first = client.post("/v1/responses", json=payload)
    assert first.status_code == 200, first.text
    if stream:
        events = [
            json.loads(line[6:])
            for line in first.text.splitlines()
            if line.startswith("data: ")
        ]
        public = next(
            event["response"]
            for event in events
            if event.get("type") == "response.completed"
        )
    else:
        public = first.json()
    calls = [item for item in public["output"] if item["type"] == "function_call"]
    assert [(call["namespace"], call["name"]) for call in calls] == [
        ("mcp__demo", "search"),
        ("mcp__other", "search"),
    ]
    results = [
        {"type": "function_call_output", "call_id": call["call_id"], "output": "Found"}
        for call in calls
    ]
    payload["tools"] = groups
    if stored_history:
        monkeypatch.setattr(
            _server_state, "responses_store", ResponseStore(state_dir=tmp_path)
        )
        payload["previous_response_id"] = public["id"]
        payload["input"] = results
    else:
        payload["input"] = [
            {"role": "user", "content": "Search both sources."},
            *public["output"],
            *results,
        ]
    output = _server_state.engine_pool._engine.generate.return_value
    output.text = output.new_text = "Both sources checked."
    captured.clear()
    second = client.post("/v1/responses", json=payload)
    assert second.status_code == 200, second.text
    history = [
        call for message in captured[-1] for call in message.get("tool_calls", [])
    ]
    # Removing the flat collision changes the current wire name.
    assert [call["function"]["name"] for call in history] == [
        "mcp__demo__search",
        "mcp__other__search",
    ]
    assert [call["id"] for call in history] == [call["call_id"] for call in calls]
    assert all("namespace" not in call["function"] for call in history)
    if stored_history:
        preserved = _server_state.responses_store.resolve_chain_messages(public["id"])
        assert [
            call["function"]["namespace"]
            for message in preserved
            for call in message.get("tool_calls", [])
        ] == ["mcp__demo", "mcp__other"]
    client.close()


async def _stream_thinking_channels(api, engine, tools=None):
    from omlx.api.anthropic_models import MessagesRequest as AnthropicMessagesRequest
    from omlx.api.openai_models import ChatCompletionRequest
    from omlx.api.responses_models import ResponsesRequest
    from omlx.server import (
        stream_anthropic_messages,
        stream_chat_completion,
        stream_responses_api,
    )

    messages = [{"role": "user", "content": "Reply OK"}]
    kwargs = {"tools": tools} if tools else {}
    if api == "chat":
        request = ChatCompletionRequest(model="test-model", messages=messages)
        stream = stream_chat_completion(engine, messages, request, **kwargs)
    elif api == "anthropic":
        request = AnthropicMessagesRequest(
            model="test-model", messages=messages, max_tokens=64
        )
        stream = stream_anthropic_messages(engine, messages, request, **kwargs)
    else:
        request = ResponsesRequest(model="test-model", input="Reply OK")
        stream = stream_responses_api(
            engine, messages, request, store_response=False, **kwargs
        )
    events = parse_sse_events("".join([frame async for frame in stream]))
    assert not any("error" in event for event in events)
    if api == "chat":
        deltas = [c["delta"] for e in events for c in e.get("choices", [])]
        content = "".join(d.get("content") or "" for d in deltas)
        reasoning = "".join(d.get("reasoning_content") or "" for d in deltas)
        calls = [
            t["function"]["name"] for d in deltas for t in d.get("tool_calls") or []
        ]
    elif api == "anthropic":
        deltas = [e.get("delta", {}) for e in events]
        content = "".join(d.get("text") or "" for d in deltas)
        reasoning = "".join(d.get("thinking") or "" for d in deltas)
        calls = [
            e["content_block"]["name"]
            for e in events
            if e.get("content_block", {}).get("type") == "tool_use"
        ]
    else:
        content = "".join(
            e["delta"] for e in events if e["type"] == "response.output_text.delta"
        )
        reasoning = "".join(
            e["delta"]
            for e in events
            if e["type"] == "response.reasoning_summary_text.delta"
        )
        calls = [
            e["item"]["name"]
            for e in events
            if e["type"] == "response.output_item.done"
            and e["item"]["type"] == "function_call"
        ]
    return events, content, reasoning, calls


_LOOKUP_TOOLS = [
    {
        "type": "function",
        "function": {"name": "lookup", "parameters": {"type": "object"}},
    }
]


@pytest.mark.asyncio
@pytest.mark.parametrize("with_tools", [False, True])
@pytest.mark.parametrize("api", ["chat", "anthropic", "responses"])
async def test_stream_thinking_length_channels(api, with_tools):
    text = "<think>unfinished</thi"
    engine = MockBaseEngine()
    engine.set_stream_outputs(
        [
            MockGenerationOutput(
                text=text,
                new_text=text,
                finish_reason="length",
                completion_tokens=64,
                finished=True,
            )
        ]
    )
    events, content, reasoning, _ = await _stream_thinking_channels(
        api, engine, _LOOKUP_TOOLS if with_tools else None
    )
    if api == "responses":
        final = next(
            e["response"] for e in events if e["type"] == "response.incomplete"
        )
        assert not any(
            b["text"]
            for item in final["output"]
            if item["type"] == "message"
            for b in item["content"]
            if b["type"] == "output_text"
        )
    assert content == ""
    assert reasoning == "unfinished</thi"


@pytest.mark.asyncio
@pytest.mark.parametrize("api", ["chat", "anthropic", "responses"])
@pytest.mark.parametrize(
    ("text", "finish_reason", "tool_calls"),
    [
        (
            "<think>Need the lookup tool.",
            "tool_calls",
            [{"name": "lookup", "arguments": "{}"}],
        ),
        (
            "<think>Need the lookup tool.<tool_call>\n<function=lookup>\n"
            "</function>\n</tool_call>",
            "stop",
            None,
        ),
    ],
)
async def test_stream_unclosed_thinking_tool_turn_keeps_reasoning(
    api, text, finish_reason, tool_calls
):
    engine = MockBaseEngine()
    engine.set_stream_outputs(
        [
            MockGenerationOutput(
                text=text,
                new_text=text,
                finish_reason=finish_reason,
                completion_tokens=8,
                finished=True,
                tool_calls=tool_calls,
            )
        ]
    )
    _, content, reasoning, calls = await _stream_thinking_channels(
        api, engine, _LOOKUP_TOOLS
    )
    assert calls == ["lookup"]
    assert content == ""
    assert reasoning == "Need the lookup tool."


async def test_responses_stream_reports_resolved_sampling():
    from omlx.api.responses_models import ResponsesRequest
    from omlx.server import stream_responses_api

    engine = MockBaseEngine()
    engine.set_stream_outputs(
        [MockGenerationOutput(text="Hi", new_text="Hi", finished=True)]
    )
    request = ResponsesRequest(model="test-model", input="Hi", temperature=0.9)
    stream = stream_responses_api(
        engine, [], request, store_response=False, temperature=0.2, top_p=0.5
    )
    events = parse_sse_events("".join([frame async for frame in stream]))
    for name in ("response.created", "response.completed"):
        response = next(e["response"] for e in events if e["type"] == name)
        assert (response["temperature"], response["top_p"]) == (0.2, 0.5)
