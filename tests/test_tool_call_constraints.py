# SPDX-License-Identifier: Apache-2.0
"""Native Flint tool calls with single-token control markers."""

import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from omlx._torch_stub import install
from omlx.api import tool_call_constraints as tcc
from omlx.api.openai_models import FunctionCall, ToolCall
from omlx.model_settings import ModelSettings
from tests.test_server import _anthropic_preflight_kwargs

install()
xgr = pytest.importorskip("xgrammar")

MARKERS = [
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<arg_key>",
    "</arg_key>",
    "<arg_value>",
    "</arg_value>",
    "<|observation|>",
]
WORDS = [b"Read", b"file", b"_path", b"path"]
VOCAB = [bytes([i]) for i in range(256)] + [m.encode() for m in MARKERS] + WORDS
STOP = 256 + MARKERS.index("<|observation|>")
WORD_ID = {w.decode(): 256 + len(MARKERS) + i for i, w in enumerate(WORDS)}


def _tool(name, properties, required=()):
    params = {"type": "object", "properties": properties}
    if required:
        params["required"] = list(required)
    return {"type": "function", "function": {"name": name, "parameters": params}}


TOOLS = [
    _tool(
        "Bash",
        {"command": {"type": "string"}, "timeout": {"type": "number"}},
        ["command"],
    ),
    _tool(
        "Read",
        {"file_path": {"type": "string"}, "offset": {"type": "integer"}},
        ["file_path"],
    ),
    _tool(
        "Edit",
        {
            "file_path": {"type": "string"},
            "old_string": {"type": "string"},
            "new_string": {"type": "string"},
        },
        ["file_path", "old_string", "new_string"],
    ),
]
FORCED_READ = {"type": "function", "function": {"name": "Read"}}


@pytest.fixture(scope="module")
def compiler():
    info = xgr.TokenizerInfo(VOCAB, xgr.VocabType.RAW, stop_token_ids=[STOP])
    return xgr.GrammarCompiler(info, cache_limit_bytes=16 * 1024**2)


def _encode(text):
    ids = []
    while text:
        marker = next((m for m in MARKERS if text.startswith(m)), None)
        if marker:
            ids.append(256 + MARKERS.index(marker))
            text = text[len(marker) :]
        else:
            ids.extend(text[0].encode())
            text = text[1:]
    return ids


def accepts(grammar, tokens):
    """True when the tokens, then the turn-ending stop token, are accepted."""
    if isinstance(tokens, str):
        tokens = _encode(tokens)
    matcher = xgr.GrammarMatcher(grammar)
    return all(matcher.accept_token(t) for t in tokens) and matcher.accept_token(STOP)


def call(name, **args):
    body = "".join(
        f"<arg_key>{k}</arg_key><arg_value>{v}</arg_value>" for k, v in args.items()
    )
    return f"<tool_call>{name}{body}</tool_call>"


def grammar_for(compiler, tools=TOOLS, choice="auto"):
    grammar, relaxed = tcc.compile_tool_call_grammar(compiler, "glm_4_7", tools, choice)
    assert relaxed == ()
    return grammar


@pytest.mark.parametrize(
    "text",
    [
        "<think>Read it first.</think>" + call("Read", file_path="notes.txt"),
        "Let me look." + call("Read", file_path="notes.txt", offset=10),
        call("Bash", command="grep -n '<arg' a.py && echo </x>"),
        call("Edit", file_path="/a", old_string="x\n  y", new_string="z"),
        call("Read", file_path="/a") + call("Bash", command="ls"),
        "<think>No call needed.</think>No bugs found.",
    ],
)
def test_declared_calls_and_text_are_accepted(compiler, text):
    assert accepts(grammar_for(compiler), text)


@pytest.mark.parametrize(
    "text",
    [
        call("Read", path="notes.txt"),
        call("Read", filePath="notes.txt"),
        call("bash", command="ls"),
        call("read", file_path="notes.txt"),
        call("glob", pattern="*.py"),
        call("Edit", file_path="/a", old_string="x"),
        call("Read", offset=10),
        call("Read", offset=10, file_path="notes.txt"),
        call("Read", file_path="/a", offset="ten"),
        "<tool_call>Read",
        "text <arg_key>x",
        "<think>maybe <tool_call>",
    ],
)
def test_undeclared_or_mistyped_calls_are_rejected(compiler, text):
    assert not accepts(grammar_for(compiler), text)


def _pairs(name, *pairs):
    body = "".join(
        f"<arg_key>{k}</arg_key><arg_value>{v}</arg_value>" for k, v in pairs
    )
    return f"<tool_call>{name}{body}</tool_call>"


@pytest.mark.parametrize(
    "text",
    [
        _pairs("Read", ("file_path", "/a"), ("file_path", "/b")),
        _pairs("Edit", ("file_path", "/a"), ("old_string", "x"), ("old_string", "y")),
    ],
)
def test_repeated_keys_are_rejected(compiler, text):
    assert not accepts(grammar_for(compiler), text)


def test_key_split_across_tokens(compiler):
    marker = {m: 256 + i for i, m in enumerate(MARKERS)}
    head = [marker["<tool_call>"], WORD_ID["Read"], marker["<arg_key>"]]
    tail = [marker["</arg_key>"], marker["<arg_value>"], *b"/a"]
    tail += [marker["</arg_value>"], marker["</tool_call>"]]
    grammar = grammar_for(compiler)
    assert accepts(grammar, head + [WORD_ID["file"], WORD_ID["_path"]] + tail)
    assert not accepts(grammar, head + [WORD_ID["path"]] + tail)


def test_name_that_prefixes_another_name(compiler):
    tools = [
        _tool("Read", {"file_path": {"type": "string"}}, ["file_path"]),
        _tool("ReadMany", {"paths": {"type": "string"}}, ["paths"]),
    ]
    grammar = grammar_for(compiler, tools)
    assert accepts(grammar, call("ReadMany", paths="/a /b"))
    assert not accepts(grammar, call("Read", paths="/a"))
    assert not accepts(grammar, call("ReadMan", paths="/a"))


def test_required_choice_needs_a_call(compiler):
    grammar = grammar_for(compiler, choice="required")
    assert not accepts(grammar, "No call.")
    assert accepts(grammar, "<think>plan</think>" + call("Bash", command="ls"))


def test_forced_choice_allows_only_that_tool(compiler):
    grammar = grammar_for(compiler, choice=FORCED_READ)
    assert accepts(grammar, call("Read", file_path="/a"))
    assert not accepts(grammar, call("Bash", command="ls"))


def test_uncompilable_schema_keeps_the_name_constraint(compiler):
    tools = TOOLS + [_tool("Weird", {"x": {"type": "frobnicate"}}, ["x"])]
    grammar, relaxed = tcc.compile_tool_call_grammar(compiler, "glm_4_7", tools)
    assert relaxed == ("Weird",)
    assert accepts(grammar, call("Weird", anything="1"))
    assert not accepts(grammar, call("weird", x="1"))
    assert not accepts(grammar, call("Read", path="/a"))


@pytest.mark.parametrize(
    "choice, expected",
    [
        (None, "auto"),
        ({"type": "auto"}, "auto"),
        ({"type": "any"}, "required"),
        ({"type": "tool", "name": "Read"}, FORCED_READ),
    ],
)
def test_anthropic_tool_choice(choice, expected):
    assert tcc.anthropic_tool_choice(choice) == expected


def _engine(compiler, model_type="flint"):
    return SimpleNamespace(
        model_type=model_type,
        model_name="flint-test",
        grammar_compiler=compiler,
        start=AsyncMock(),
    )


def _build(engine, settings, tools=TOOLS, **kwargs):
    return asyncio.run(
        tcc.build_tool_call_constraint(
            engine, model_settings=settings, tools=tools, **kwargs
        )
    )


def test_constraint_is_off_without_the_setting_or_tools(compiler):
    on = ModelSettings(constrained_tool_calls=True)
    assert _build(_engine(compiler), ModelSettings()) is None
    assert _build(_engine(compiler), None) is None
    assert _build(_engine(compiler), on, tools=None) is None


def test_constraint_is_applied(compiler):
    result = _build(_engine(compiler), ModelSettings(constrained_tool_calls=True))
    assert result.header_value == "applied"
    assert not accepts(result.compiled_grammar, call("Read", path="/a"))
    assert result.compiled_grammar._omlx_thinking_phase_optional is True


@pytest.mark.parametrize(
    "engine_kwargs, build_kwargs, reason",
    [
        ({"model_type": "qwen3_5"}, {}, "no known tool-call format"),
        ({"compiler": None}, {}, "the engine has no grammar compiler"),
        ({}, {"is_partial": True}, "assistant prefill (partial mode)"),
        ({}, {"existing_grammar": object()}, "already uses structured output"),
    ],
)
def test_unapplied_constraint_is_reported(
    compiler, caplog, engine_kwargs, build_kwargs, reason
):
    engine = _engine(engine_kwargs.pop("compiler", compiler), **engine_kwargs)
    with caplog.at_level(logging.WARNING):
        result = _build(
            engine, ModelSettings(constrained_tool_calls=True), **build_kwargs
        )
    assert result.status == "unavailable"
    assert result.header_value.startswith("unavailable; ")
    assert reason in result.header_value
    assert reason in caplog.text


def test_relaxed_names_are_encoded_in_the_response_header():
    result = tcc.ToolCallConstraint(status="applied", relaxed_tools=("café, menu",))
    assert result.header_value == "applied; relaxed=caf%C3%A9%2C%20menu"


def _call(name, arguments):
    return ToolCall(id="c", function=FunctionCall(name=name, arguments=arguments))


def test_mismatch_warning_omits_tool_and_argument_values(caplog):
    calls = [_call("private-tool", '{"private-key": "private-value"}')]
    tcc.check_constrained_tool_calls(
        tcc.ToolCallConstraint(status="applied"), calls, TOOLS
    )
    assert caplog.messages == [
        "A constrained tool call did not match its declared schema"
    ]


ANTHROPIC_BODY = {
    "messages": [{"role": "user", "content": "Read a.py"}],
    "tools": [
        {
            "name": "Read",
            "input_schema": {
                "type": "object",
                "properties": {"file_path": {"type": "string"}},
                "required": ["file_path"],
            },
        }
    ],
}


@pytest.mark.parametrize(
    "extra, model_type, constrained",
    [
        ({}, "flint", True),
        ({"tool_choice": {"type": "none"}}, "flint", False),
        ({}, "qwen3_5", False),
    ],
)
def test_messages_endpoint_attaches_the_grammar(
    monkeypatch, compiler, extra, model_type, constrained
):
    kwargs = _anthropic_preflight_kwargs(
        monkeypatch,
        {**ANTHROPIC_BODY, **extra},
        model_type=model_type,
        model_settings=ModelSettings(constrained_tool_calls=True),
        grammar_compiler=compiler,
    )
    assert ("compiled_grammar" in kwargs) is constrained
    if constrained:
        grammar = kwargs["compiled_grammar"]
        assert accepts(grammar, call("Read", file_path="/a"))
        assert not accepts(grammar, call("Read", path="/a"))


def test_messages_endpoint_is_unchanged_with_the_setting_off(monkeypatch, compiler):
    kwargs = _anthropic_preflight_kwargs(
        monkeypatch,
        ANTHROPIC_BODY,
        model_type="flint",
        model_settings=ModelSettings(),
        grammar_compiler=compiler,
    )
    assert "compiled_grammar" not in kwargs


def test_messages_endpoint_forces_the_requested_tool(monkeypatch, compiler):
    kwargs = _anthropic_preflight_kwargs(
        monkeypatch,
        {**ANTHROPIC_BODY, "tool_choice": {"type": "tool", "name": "Read"}},
        model_type="flint",
        model_settings=ModelSettings(constrained_tool_calls=True),
        grammar_compiler=compiler,
    )
    assert not accepts(kwargs["compiled_grammar"], "Sure.")
