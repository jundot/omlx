# SPDX-License-Identifier: Apache-2.0
"""
Integration tests for two real bugs in /v1/responses' tool-merge logic in
omlx/server.py's create_response():

1. MCP tool-merge ordering: MCP-provided tools must reach the model even
   when the client sent no tools of its own. /v1/responses gated the merge
   on ``openai_tools`` (the client-supplied list) being truthy, silently
   dropping MCP tools whenever the client didn't also send tools of its
   own -- unlike the equivalent /v1/chat/completions path, which has always
   merged unconditionally.

2. ``tool_choice="none"`` template suppression: /v1/responses' ``tools_
   disabled`` computation never checked ``request.tool_choice`` at all, only
   whether the model was a diffusion model lacking tool-calling support --
   so a client that set ``tool_choice="none"`` still got its tools (and any
   MCP-merged tools) exposed to the chat template on this endpoint, unlike
   the equivalent /v1/chat/completions call.

Both are small, independently-mergeable fixes.

Uses a self-contained mock engine/pool (does not import from
test_server_endpoints.py to keep this file independent) with a
FastAPI TestClient, mirroring the mocking conventions used elsewhere in
tests/integration/.
"""

import sys
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from omlx.engine.base import BaseEngine
from omlx.mcp.tools import mcp_tools_to_openai, merge_tools
from omlx.mcp.types import MCPTool


class MockTokenizer:
    """Mock tokenizer sufficient for chat-template / token counting."""

    def __init__(self):
        self.eos_token_id = 2

    def encode(self, text: str) -> List[int]:
        return [100 + i for i, _ in enumerate(text.split())]

    def decode(self, tokens: List[int], skip_special_tokens: bool = True) -> str:
        return f"<decoded:{len(tokens)} tokens>"

    def apply_chat_template(self, messages: List[Dict], tokenize: bool = False, **kwargs) -> str:
        parts = [f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages]
        return "\n".join(parts)


class MockGenerationOutput:
    def __init__(self, text="Chat response.", **kwargs):
        self.text = text
        self.tokens = kwargs.get("tokens", [1, 2, 3])
        self.prompt_tokens = kwargs.get("prompt_tokens", 10)
        self.completion_tokens = kwargs.get("completion_tokens", 5)
        self.finish_reason = kwargs.get("finish_reason", "stop")
        self.tool_calls = kwargs.get("tool_calls", None)
        self.cached_tokens = kwargs.get("cached_tokens", 0)


class RecordingEngine(BaseEngine):
    """Mock LLM engine that records the kwargs passed to chat().

    Subclasses BaseEngine (rather than a bare object) so it satisfies the
    ``isinstance(engine, BaseEngine)`` check server.py's get_engine() added
    for #507 (rejecting non-LLM engines with a clear 400 instead of an
    unhandled 500) — mirrors MockBaseEngine in test_server_endpoints.py.
    """

    def __init__(self, grammar_compiler=None):
        self._model_name = "test-model"
        self._tokenizer = MockTokenizer()
        self._model_type = "llama"
        self._grammar_compiler = grammar_compiler
        self.recorded_chat_kwargs: List[Dict[str, Any]] = []
        self.recorded_count_calls: List[Dict[str, Any]] = []
        self.started = False

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def tokenizer(self):
        return self._tokenizer

    @property
    def model_type(self) -> Optional[str]:
        return self._model_type

    @property
    def grammar_compiler(self):
        # BaseEngine.grammar_compiler is a plain (non-abstract) property
        # defaulting to None; override it here since __init__ can no longer
        # assign the instance attribute directly (no setter).
        return self._grammar_compiler

    async def start(self) -> None:
        self.started = True

    async def stop(self) -> None:
        pass

    async def generate(self, prompt, **kwargs) -> MockGenerationOutput:
        return MockGenerationOutput(text="Generated response.")

    async def stream_generate(self, prompt, **kwargs):
        yield MockGenerationOutput(text="Hello world.")

    def count_chat_tokens(self, messages, tools=None, chat_template_kwargs=None, **kwargs) -> int:
        self.recorded_count_calls.append(
            {
                "messages": messages,
                "tools": tools,
                "chat_template_kwargs": chat_template_kwargs,
                **kwargs,
            }
        )
        prompt = self._tokenizer.apply_chat_template(messages, tokenize=False)
        return len(self._tokenizer.encode(prompt))

    async def chat(self, messages, **kwargs) -> MockGenerationOutput:
        self.recorded_chat_kwargs.append(kwargs)
        return MockGenerationOutput(text="Chat response.")

    async def stream_chat(self, messages, **kwargs):
        yield MockGenerationOutput(text="Chat response.")

    def get_stats(self) -> Dict[str, Any]:
        return {}

    def get_cache_stats(self):
        return None


class MockEnginePool:
    def __init__(self, engine):
        self._engine = engine
        self._models = [{"id": "test-model", "loaded": True, "pinned": False, "size": 1}]

    @property
    def model_count(self):
        return len(self._models)

    @property
    def loaded_model_count(self):
        return 1

    @property
    def max_model_memory(self):
        return 32 * 1024 * 1024 * 1024

    @property
    def current_model_memory(self):
        return 1

    def get_entry(self, model_id):
        return None

    def resolve_model_id(self, model_id_or_alias, settings_manager=None):
        return model_id_or_alias

    def get_model_ids(self):
        return [m["id"] for m in self._models]

    def get_status(self):
        return {
            "models": self._models,
            "loaded_count": self.loaded_model_count,
            "max_model_memory": self.max_model_memory,
        }

    async def get_engine(self, model_id, **kwargs):
        # kwargs absorb the lease protocol added by _LLMEngineLease
        # (``_lease``, optionally ``runtime_settings``) that the real
        # EnginePool.get_engine() now accepts — see get_engine() in
        # omlx/server.py, which always passes these through.
        return self._engine

    async def release_engine(self, model_id):
        # Counterpart to the lease taken above; _LLMEngineLease.release()
        # calls this unconditionally once a lease's model_id is set.
        pass


class FakeMCPManager:
    """Minimal stand-in for MCPClientManager exposing only get_merged_tools.

    Backed by the real merge_tools() implementation so the merge semantics
    under test are the genuine production logic, not a re-implementation.
    """

    def __init__(self, mcp_tools: List[MCPTool]):
        self._mcp_tools = mcp_tools

    def get_merged_tools(self, user_tools=None):
        return merge_tools(self._mcp_tools, user_tools)

    def get_all_tools_openai(self):
        # /v1/messages merges MCP tools through this instead of get_merged_tools.
        return mcp_tools_to_openai(self._mcp_tools)


MCP_WEATHER_TOOL = MCPTool(
    server_name="weather",
    name="get_weather",
    description="Get the weather",
    input_schema={
        "type": "object",
        "properties": {"location": {"type": "string"}},
        "required": ["location"],
    },
)


@pytest.fixture()
def engine():
    return RecordingEngine()


@pytest.fixture()
def client_with_mcp(engine):
    """TestClient with an MCP manager configured but the client sending no tools."""
    from omlx.server import app, _server_state

    original_pool = _server_state.engine_pool
    original_default = _server_state.default_model
    original_mcp = _server_state.mcp_manager
    original_settings = _server_state.settings_manager

    _server_state.engine_pool = MockEnginePool(engine)
    _server_state.default_model = "test-model"
    _server_state.mcp_manager = FakeMCPManager([MCP_WEATHER_TOOL])
    _server_state.settings_manager = None

    yield TestClient(app)

    _server_state.engine_pool = original_pool
    _server_state.default_model = original_default
    _server_state.mcp_manager = original_mcp
    _server_state.settings_manager = original_settings


class TestMCPMergeOrderingChatCompletions:
    """/v1/chat/completions already merged unconditionally; guard against regression."""

    def test_mcp_tools_reach_engine_even_without_client_tools(self, client_with_mcp, engine):
        resp = client_with_mcp.post(
            "/v1/chat/completions",
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "What's the weather?"}],
            },
        )
        assert resp.status_code == 200
        assert engine.recorded_chat_kwargs, "engine.chat was never called"
        tools = engine.recorded_chat_kwargs[-1].get("tools")
        assert tools is not None
        names = {t["function"]["name"] for t in tools}
        assert "weather__get_weather" in names


class TestMCPMergeOrderingResponses:
    """Regression test for the real bug found in /v1/responses.

    Before the fix, the merge was gated on ``openai_tools`` (the
    client-supplied list) being truthy, so an MCP server's tools never
    reached the model when the client sent none of its own — even though
    /v1/chat/completions has always merged unconditionally.
    """

    def test_mcp_tools_reach_engine_even_without_client_tools(self, client_with_mcp, engine):
        resp = client_with_mcp.post(
            "/v1/responses",
            json={
                "model": "test-model",
                "input": "What's the weather?",
            },
        )
        assert resp.status_code == 200
        assert engine.recorded_chat_kwargs, "engine.chat was never called"
        tools = engine.recorded_chat_kwargs[-1].get("tools")
        assert tools is not None, (
            "MCP tools were dropped: the merge must run even when the "
            "client sent no tools of its own"
        )
        names = {t["function"]["name"] for t in tools}
        assert "weather__get_weather" in names

    def test_client_tools_still_override_mcp_on_name_conflict(self, client_with_mcp, engine):
        """User tools win on name conflicts — merge_tools' documented contract."""
        resp = client_with_mcp.post(
            "/v1/responses",
            json={
                "model": "test-model",
                "input": "hi",
                "tools": [{
                    "type": "function",
                    "name": "weather__get_weather",
                    "description": "client override",
                    "parameters": {"type": "object", "properties": {}},
                }],
            },
        )
        assert resp.status_code == 200
        tools = engine.recorded_chat_kwargs[-1].get("tools")
        matching = [t for t in tools if t["function"]["name"] == "weather__get_weather"]
        assert len(matching) == 1
        assert matching[0]["function"]["description"] == "client override"


@pytest.mark.parametrize("endpoint", ["responses", "chat/completions"])
@pytest.mark.parametrize("tools", [None, "unmarked", "marked"])
@pytest.mark.parametrize("fallback", [False, True])
def test_structured_output_prompt(
    client_with_mcp, engine, monkeypatch, endpoint, tools, fallback
):
    compiled_grammar = None
    if not fallback:
        compiled_grammar = object()
        compiler = Mock(spec_set=["compile_json_schema", "compile_structural_tag"])
        compiler.compile_json_schema.return_value = compiled_grammar
        compiler.compile_structural_tag.return_value = compiled_grammar
        engine._grammar_compiler = compiler
    if tools == "marked":
        engine.tokenizer.tool_call_start = "<tool_call>"
        engine.tokenizer.tool_call_end = "</tool_call>"

    async def chat(messages, **kwargs):
        engine.recorded_chat_kwargs.append(kwargs)
        return MockGenerationOutput(text='{"answer":"done"}')

    monkeypatch.setattr(engine, "chat", chat)
    schema = {"type": "object", "properties": {"answer": {"type": "string"}}}
    messages = [{"role": "user", "content": "Check the weather."}]
    payload = {
        "model": "test-model",
        "tool_choice": "auto" if tools else "none",
    }
    format_spec = {"name": "answer", "schema": schema}
    if endpoint == "responses":
        payload["input"] = messages
        payload["text"] = {"format": {"type": "json_schema", **format_spec}}
    else:
        payload["messages"] = messages
        payload["response_format"] = {"type": "json_schema", "json_schema": format_spec}
    response = client_with_mcp.post(f"/v1/{endpoint}", json=payload)
    assert response.status_code == 200, response.text
    prepared = engine.recorded_count_calls[-1]["messages"]
    if tools == "marked" or fallback:
        instruction = prepared[0]
        assert instruction["role"] == "system"
        assert "JSON Schema:" in instruction["content"]
        prefix = "Your final answer" if tools else "You must respond"
        assert instruction["content"].startswith(prefix)
    else:
        assert prepared == messages
    kwargs = engine.recorded_chat_kwargs[-1]
    assert bool(kwargs.get("tools")) == bool(tools)
    assert kwargs.get("compiled_grammar") is compiled_grammar
    assert ("Warning" in response.headers) == fallback


def _setup_muse_glimmer_mock(engine, monkeypatch, *, with_compiler: bool = True):
    engine._model_type = "muse_glimmer"
    if with_compiler:
        monkeypatch.setitem(
            sys.modules,
            "xgrammar",
            SimpleNamespace(CompiledGrammar=type("CompiledGrammar", (), {})),
        )
        compiled_grammar = object()
        compiler = Mock(spec_set=["compile_json_schema", "compile_structural_tag"])
        compiler.compile_json_schema.return_value = compiled_grammar
        compiler.compile_structural_tag.return_value = compiled_grammar
        engine._grammar_compiler = compiler

    async def chat(messages, **kwargs):
        engine.recorded_chat_kwargs.append(kwargs)
        return MockGenerationOutput(text='{"answer":"done"}')

    monkeypatch.setattr(engine, "chat", chat)


@pytest.mark.parametrize("endpoint", ["chat/completions", "responses"])
def test_muse_glimmer_forwards_json_schema_response_format_to_template(
    client_with_mcp, engine, monkeypatch, endpoint
):
    _setup_muse_glimmer_mock(engine, monkeypatch)
    schema = {"type": "object", "properties": {"answer": {"type": "string"}}}
    messages = [{"role": "user", "content": "Check the weather."}]
    format_spec = {"name": "answer", "schema": schema}
    payload = {"model": "test-model", "tool_choice": "none"}
    if endpoint == "responses":
        payload.update(
            input=messages, text={"format": {"type": "json_schema", **format_spec}}
        )
    else:
        payload.update(
            messages=messages,
            response_format={"type": "json_schema", "json_schema": format_spec},
        )
    response = client_with_mcp.post(f"/v1/{endpoint}", json=payload)
    assert response.status_code == 200, response.text
    expected = {"type": "json_schema", "json_schema": {"schema": schema}}
    assert (
        engine.recorded_count_calls[-1]["chat_template_kwargs"]["response_format"]
        == expected
    )
    assert (
        engine.recorded_chat_kwargs[-1]["chat_template_kwargs"]["response_format"]
        == expected
    )


def test_muse_glimmer_template_response_format_guards(
    client_with_mcp, engine, monkeypatch
):
    schema = {"type": "object", "properties": {"answer": {"type": "string"}}}
    messages = [{"role": "user", "content": "Check the weather."}]
    json_schema_rf = {
        "type": "json_schema",
        "json_schema": {"name": "answer", "schema": schema},
    }
    expected = {"type": "json_schema", "json_schema": {"schema": schema}}

    def post(**extra):
        payload = {"model": "test-model", "tool_choice": "none", "messages": messages}
        payload.update(extra)
        resp = client_with_mcp.post("/v1/chat/completions", json=payload)
        assert resp.status_code == 200, resp.text
        return (engine.recorded_chat_kwargs[-1].get("chat_template_kwargs") or {}).get(
            "response_format"
        )

    _setup_muse_glimmer_mock(engine, monkeypatch, with_compiler=False)
    assert post(response_format=json_schema_rf) is None

    _setup_muse_glimmer_mock(engine, monkeypatch, with_compiler=True)
    assert post(structured_outputs={"json_schema": schema}) == expected
    assert post(tool_choice="auto", response_format=json_schema_rf) == expected
    assert post(response_format={"type": "json_object"}) is None

    caller_rf = {"type": "json_schema", "json_schema": {"schema": {"type": "boolean"}}}
    assert (
        post(
            response_format=json_schema_rf,
            chat_template_kwargs={"response_format": caller_rf},
        )
        == caller_rf
    )

    engine._model_type = "llama"
    assert post(response_format=json_schema_rf) is None


class TestToolChoiceNoneSuppressesTemplateExposure:
    """Regression test for a real bug found in /v1/responses.

    /v1/chat/completions has always gated tool exposure to the chat template
    on ``request.tool_choice == "none"`` (``tools_disabled`` in
    create_chat_completion). /v1/responses' ``tools_disabled`` computation
    never checked ``request.tool_choice`` at all — only whether the model
    was a diffusion model lacking tool-calling support — so a client that
    set ``tool_choice="none"`` still got its tools (and any MCP-merged
    tools) exposed to the template on this endpoint, unlike the equivalent
    /v1/chat/completions call.
    """

    def test_tools_not_exposed_to_template_when_tool_choice_is_none(
        self, client_with_mcp, engine
    ):
        resp = client_with_mcp.post(
            "/v1/responses",
            json={
                "model": "test-model",
                "input": "What's the weather?",
                "tool_choice": "none",
                "tools": [{
                    "type": "function",
                    "name": "get_stock_price",
                    "description": "Get the current stock price",
                    "parameters": {
                        "type": "object",
                        "properties": {"ticker": {"type": "string"}},
                    },
                }],
            },
        )
        assert resp.status_code == 200
        assert engine.recorded_chat_kwargs, "engine.chat was never called"
        tools = engine.recorded_chat_kwargs[-1].get("tools")
        assert tools is None, (
            "tool_choice='none' must suppress tool exposure to the chat "
            "template, matching /v1/chat/completions — instead the client "
            f"tool and/or MCP-merged tools reached the engine: {tools!r}"
        )

    def test_mcp_tools_also_suppressed_when_tool_choice_is_none(
        self, client_with_mcp, engine
    ):
        """MCP-merged tools must be suppressed too, not just client tools —
        the merge itself must be skipped, same as create_chat_completion."""
        resp = client_with_mcp.post(
            "/v1/responses",
            json={
                "model": "test-model",
                "input": "What's the weather?",
                "tool_choice": "none",
            },
        )
        assert resp.status_code == 200
        assert engine.recorded_chat_kwargs, "engine.chat was never called"
        tools = engine.recorded_chat_kwargs[-1].get("tools")
        assert tools is None, (
            f"MCP tools leaked to the template despite tool_choice='none': {tools!r}"
        )


ANTHROPIC_STOCK_TOOL = {
    "name": "get_stock_price",
    "description": "Get the current stock price",
    "input_schema": {
        "type": "object",
        "properties": {"ticker": {"type": "string"}},
    },
}


class TestAnthropicToolChoiceNone:
    """tool_choice {"type": "none"} hides client and MCP tools on /v1/messages."""

    @pytest.mark.parametrize(
        ("tool_choice", "expected"),
        [
            ({"type": "auto"}, {"get_stock_price", "weather__get_weather"}),
            ({"type": "none"}, set()),
        ],
    )
    def test_messages_tools_follow_tool_choice(
        self, client_with_mcp, engine, tool_choice, expected
    ):
        resp = client_with_mcp.post(
            "/v1/messages",
            json={
                "model": "test-model",
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "What's the weather?"}],
                "tools": [ANTHROPIC_STOCK_TOOL],
                "tool_choice": tool_choice,
            },
        )
        assert resp.status_code == 200
        assert engine.recorded_chat_kwargs, "engine.chat was never called"
        tools = engine.recorded_chat_kwargs[-1].get("tools") or []
        assert {t["function"]["name"] for t in tools} == expected

    @pytest.mark.parametrize(
        ("tool_choice", "expected"),
        [
            ({"type": "auto"}, {"get_stock_price", "weather__get_weather"}),
            ({"type": "none"}, set()),
        ],
    )
    def test_count_tokens_tools_follow_tool_choice(
        self, client_with_mcp, engine, tool_choice, expected
    ):
        resp = client_with_mcp.post(
            "/v1/messages/count_tokens",
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "What's the weather?"}],
                "tools": [ANTHROPIC_STOCK_TOOL],
                "tool_choice": tool_choice,
            },
        )
        assert resp.status_code == 200
        assert engine.recorded_count_calls, "engine.count_chat_tokens was never called"
        tools = engine.recorded_count_calls[-1]["tools"] or []
        assert {t["function"]["name"] for t in tools} == expected


@pytest.mark.parametrize(
    ("endpoint", "payload"),
    [
        (
            "chat/completions",
            {
                "messages": [{"role": "user", "content": "Summarize."}],
                "tools": [{"type": "function", "function": {"name": "get_stock_price"}}],
                "tool_choice": "none",
            },
        ),
        (
            "messages",
            {
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "Summarize."}],
                "tools": [ANTHROPIC_STOCK_TOOL],
                "tool_choice": {"type": "none"},
            },
        ),
        (
            "responses",
            {
                "input": "Summarize.",
                "tools": [{"type": "function", "name": "get_stock_price"}],
                "tool_choice": "none",
            },
        ),
        (
            "responses",
            {
                "input": [
                    {"role": "user", "content": "Summarize."},
                    {
                        "type": "additional_tools",
                        "tools": [{"type": "function", "name": "get_stock_price"}],
                    },
                ],
                "tool_choice": "none",
            },
        ),
    ],
)
def test_none_keeps_tools_in_the_prompt_when_the_engine_blocks_calls(
    client_with_mcp, engine, endpoint, payload
):
    engine.handles_tool_choice = True

    resp = client_with_mcp.post(
        f"/v1/{endpoint}", json={"model": "test-model", **payload}
    )

    assert resp.status_code == 200, resp.text
    kwargs = engine.recorded_chat_kwargs[-1]
    assert "tools" not in kwargs
    assert kwargs["uncallable_tools"] == engine.recorded_count_calls[-1]["tools"]
    assert {t["function"]["name"] for t in kwargs["uncallable_tools"]} == {
        "get_stock_price",
        "weather__get_weather",
    }


class TestAnthropicCountTokensMatchesMessages:
    """count_tokens counts the prompt /v1/messages renders, not a raw template."""

    @pytest.mark.parametrize(
        "thinking",
        [None, {"type": "disabled"}, {"type": "enabled", "budget_tokens": 1024}],
    )
    def test_count_sees_the_messages_prompt(self, client_with_mcp, engine, thinking):
        body = {
            "model": "test-model",
            "system": "You are terse.",
            "messages": [{"role": "user", "content": "What's the weather?"}],
            "tools": [ANTHROPIC_STOCK_TOOL],
        }
        if thinking is not None:
            body["thinking"] = thinking

        resp = client_with_mcp.post("/v1/messages", json={**body, "max_tokens": 16})
        assert resp.status_code == 200
        resp = client_with_mcp.post("/v1/messages/count_tokens", json=body)
        assert resp.status_code == 200

        # The first call is /v1/messages' context check, the second is the count.
        assert len(engine.recorded_count_calls) == 2
        messages_call, count_call = engine.recorded_count_calls
        assert count_call == messages_call
        if thinking is not None:
            assert (
                count_call["chat_template_kwargs"]["enable_thinking"]
                is (thinking["type"] == "enabled")
            )

    def test_template_error_is_400_on_both(self, client_with_mcp, engine, monkeypatch):
        # count_tokens used to fall back to "role: content" lines here and
        # return 200 with a count of a prompt the model never sees.
        from jinja2 import TemplateError

        def failing_render(messages, **kwargs):
            raise TemplateError("Conversation roles must alternate user/assistant")

        monkeypatch.setattr(engine.tokenizer, "apply_chat_template", failing_render)
        body = {
            "model": "test-model",
            "messages": [{"role": "user", "content": "What's the weather?"}],
        }

        resp = client_with_mcp.post("/v1/messages", json={**body, "max_tokens": 16})
        assert resp.status_code == 400
        assert "Chat template error" in resp.text
        resp = client_with_mcp.post("/v1/messages/count_tokens", json=body)
        assert resp.status_code == 400
        assert "Chat template error" in resp.text
