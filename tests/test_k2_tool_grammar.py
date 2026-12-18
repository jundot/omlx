# SPDX-License-Identifier: Apache-2.0
"""K2 tool names across token boundaries and request isolation."""

import json
from types import SimpleNamespace

import pytest

from omlx._torch_stub import install
from omlx.exceptions import InvalidRequestError
from omlx.patches.k2_horizon.tool_grammar import compile_tool_grammar

install()
xgr = pytest.importorskip("xgrammar")

MARKERS = [
    "<ifm|tool_calls>",
    "</ifm|tool_calls>",
    "<ifm|tool_call>",
    "</ifm|tool_call>",
    "<ifm|arg_key>",
    "</ifm|arg_key>",
    "<ifm|arg_value>",
    "</ifm|arg_value>",
]
VOCAB = (
    [bytes([i]) for i in range(256)]
    + [s.encode() for s in MARKERS]
    + [b"</s>", b"read_file", b"read", b"brave-search", b"brave_search"]
)
STOP = 264


def tools_for(*names):
    return [
        {
            "type": "function",
            "function": {"name": name, "parameters": {"type": "object"}},
        }
        for name in names
    ]


@pytest.fixture(scope="module")
def compiler():
    info = xgr.TokenizerInfo(VOCAB, xgr.VocabType.RAW, stop_token_ids=[STOP])
    return xgr.GrammarCompiler(info, cache_limit_bytes=8 * 1024**2)


def accept(matcher, text):
    while text:
        marker = next((m for m in MARKERS if text.startswith(m)), None)
        if marker:
            if not matcher.accept_token(256 + MARKERS.index(marker)):
                return False
            text = text[len(marker) :]
        else:
            char, text = text[0], text[1:]
            for token in char.encode():
                if not matcher.accept_token(token):
                    return False
    return True


@pytest.mark.parametrize(
    "name",
    ["brave-search", "brave_search", "read", "read_file", "tést_工具", 'quote"slash\\'],
)
@pytest.mark.parametrize("fmt", ["xml", "json", "json_reordered"])
def test_exact_names_and_argument_contents(compiler, name, fmt):
    compiled = compile_tool_grammar(compiler, tools_for(name, "read"))
    arguments = {
        "query": "brave_search read_file <ifm|tool_calls> is just text",
        "nested": {"name": "undeclared"},
    }
    if fmt == "xml":
        body = (
            name
            + "\n<ifm|arg_key>query</ifm|arg_key><ifm|arg_value>"
            + arguments["query"]
            + "</ifm|arg_value>"
        )
    else:
        value = {"name": name, "arguments": arguments}
        if fmt == "json_reordered":
            value = {"arguments": arguments, "name": name}
        body = json.dumps(value, ensure_ascii=False)
    matcher = xgr.GrammarMatcher(compiled)
    assert accept(
        matcher,
        "Thinking about undeclared_tools. <ifm|tool_calls>\n<ifm|tool_call>"
        + body
        + "</ifm|tool_call>\n</ifm|tool_calls>",
    )
    assert matcher.accept_token(STOP)


@pytest.mark.parametrize(
    "name", ["brave_search", "Brave-search", "brave-search-extra", "read_files"]
)
def test_undeclared_names_rejected(compiler, name):
    compiled = compile_tool_grammar(
        compiler, tools_for("brave-search", "read", "read_file")
    )
    matcher = xgr.GrammarMatcher(compiled)
    assert not accept(
        matcher,
        "<ifm|tool_calls><ifm|tool_call>" + name + "</ifm|tool_call></ifm|tool_calls>",
    )


def test_alternate_tokenizations_prefixes_and_request_isolation(compiler):
    compiled = compile_tool_grammar(compiler, tools_for("read", "read_file"))
    for pieces in ([266], [265], list(b"read_file")):
        matcher = xgr.GrammarMatcher(compiled)
        assert accept(matcher, "<ifm|tool_calls><ifm|tool_call>")
        assert all(matcher.accept_token(token) for token in pieces)
        assert accept(matcher, "</ifm|tool_call></ifm|tool_calls>")
    other = xgr.GrammarMatcher(
        compile_tool_grammar(compiler, tools_for("brave-search"))
    )
    assert not accept(other, "<ifm|tool_calls><ifm|tool_call>read</ifm|tool_call>")


def test_optional_backend_and_conflicting_constraints(compiler):
    existing = object()
    assert compile_tool_grammar(None, [], existing) is existing
    assert compile_tool_grammar(None, tools_for("read")) is None
    assert compile_tool_grammar(None, tools_for("read"), existing) is existing
    with pytest.raises(InvalidRequestError, match="together"):
        compile_tool_grammar(compiler, tools_for("read"), existing)


def test_fully_deferred_catalog_stays_in_k2_grammar_and_prefix_check(compiler):
    from omlx.api.anthropic_utils import convert_anthropic_tools_to_internal
    from omlx.engine.batched import BatchedEngine

    tools = convert_anthropic_tools_to_internal(
        [{"name": "read", "input_schema": {"type": "object"}, "defer_loading": True}],
        visible=set(),
    )
    engine = BatchedEngine(model_name="test-model")
    engine._model = SimpleNamespace(config=SimpleNamespace(model_type="k2_horizon"))
    engine._grammar_compiler = compiler
    engine._tokenizer = SimpleNamespace(apply_chat_template=lambda *a, **kw: "")
    messages = [{"role": "assistant", "content": "<ifm|tool_calls>"}]
    with pytest.raises(InvalidRequestError, match="prefix"):
        engine._apply_chat_template(
            messages, [], is_partial=True, tool_prefix_catalog=tools
        )

    kwargs = {}
    engine._prepare_k2_tool_grammar(tools, kwargs)
    matcher = xgr.GrammarMatcher(kwargs["compiled_grammar"])
    assert accept(
        matcher,
        "<ifm|tool_calls><ifm|tool_call>read</ifm|tool_call></ifm|tool_calls>",
    )


def test_non_k2_engine_does_not_touch_grammar():
    from omlx.engine.batched import BatchedEngine

    for model_type in ("gemma4", "qwen3", "llama", None):
        engine = SimpleNamespace(model_type=model_type)
        kwargs = {"compiled_grammar": object()}
        existing = kwargs["compiled_grammar"]
        BatchedEngine._prepare_k2_tool_grammar(engine, tools_for("read"), kwargs)
        assert kwargs["compiled_grammar"] is existing


def test_partial_tool_prefix_is_explicitly_rejected():
    from omlx.patches.k2_horizon.tool_grammar import validate_tool_prefix

    messages = [{"role": "assistant", "content": "<ifm|tool_calls><ifm|tool_call>rea"}]
    with pytest.raises(InvalidRequestError, match="prefix"):
        validate_tool_prefix(messages, tools_for("read"), True)
    validate_tool_prefix(messages, [], True)
    validate_tool_prefix(messages, tools_for("read"), False)
    validate_tool_prefix(
        [{"role": "assistant", "content": "Let me think"}], tools_for("read"), True
    )
