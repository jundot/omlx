# SPDX-License-Identifier: Apache-2.0
"""Amazon Ergo tool calls: parser, response reader and tokenizer protocol.

The tokenizer tests need Ergo's tokenizer files (no weights); point
``OMLX_ERGO_TOKENIZER_DIR`` at a folder holding tokenizer.json,
tokenizer_config.json, tokenizer.model, config.json, generation_config.json
and chat_template.jinja, or they are skipped.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from omlx.patches.ergo import apply_ergo_patch
from omlx.patches.ergo.protocol import ErgoResponseMachine, sentinel_for
from omlx.patches.ergo.tool_parser import parse_tool_call

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]


# --------------------------------------------------------------------------
# parse_tool_call
# --------------------------------------------------------------------------


def test_parse_object_arguments():
    assert parse_tool_call(' {"name":"Bash","arguments":{"command":"ls"}} ') == {
        "name": "Bash",
        "arguments": {"command": "ls"},
    }


def test_parse_string_arguments_are_decoded():
    text = json.dumps({"name": "Bash", "arguments": json.dumps({"command": "ls"})})
    assert parse_tool_call(text)["arguments"] == {"command": "ls"}


def test_parse_missing_or_null_arguments():
    assert parse_tool_call('{"name":"now"}') == {"name": "now", "arguments": {}}
    assert parse_tool_call('{"name":"now","arguments":null}')["arguments"] == {}
    assert parse_tool_call('{"name":"now","arguments":""}')["arguments"] == {}


def test_parse_tolerates_stray_reasoning_close():
    text = '{"name":"Bash","arguments":<ctrl2>{"command":"ls"}}'
    assert parse_tool_call(text)["arguments"] == {"command": "ls"}
    text = '{"name":"Bash","arguments":' + sentinel_for(9) + '{"command":"ls"}}'
    assert parse_tool_call(text)["arguments"] == {"command": "ls"}


def test_parse_keeps_literal_marker_text_in_arguments():
    text = '{"name":"Write","arguments":{"content":"a <ctrl4> b"}}'
    assert parse_tool_call(text)["arguments"]["content"] == "a <ctrl4> b"


@pytest.mark.parametrize(
    "text",
    [
        '{"name":"Bash","arguments":{"command":"ls"}',  # truncated
        '{"name":"Bash","arguments":{"command":"ls"}} trailing',
        '{"arguments":{}}',  # no name
        '{"name":"","arguments":{}}',
        '{"name":"Bash","arguments":[1,2]}',
        '{"name":"Bash","arguments":"not json"}',
        '"just a string"',
        "",
    ],
)
def test_parse_rejects_partial_or_invalid_calls(text):
    with pytest.raises((ValueError, json.JSONDecodeError)):
        parse_tool_call(text)


# --------------------------------------------------------------------------
# ErgoResponseMachine on text markers (no tokenizer needed)
# --------------------------------------------------------------------------

TEXT_MARKERS = {
    "<ctrl0>": "drop",
    "<ctrl1>": "think_start",
    "<ctrl2>": "think_end",
    "<ctrl3>": "call_start",
    "<ctrl4>": "call_end",
    "<ctrl100>": "drop",
}


def _run(chunks, state="normal", markers=TEXT_MARKERS):
    reader = ErgoResponseMachine(markers, parse_tool_call).reader(state=state)
    content, reasoning, calls = "", "", []
    for i, chunk in enumerate(chunks):
        last = i == len(chunks) - 1
        delta = reader.finish(chunk) if last else reader.feed(chunk)
        content += delta.content
        reasoning += delta.reasoning
        calls.extend(delta.tool_calls)
    return content, reasoning, [parse_tool_call(c) for c in calls]


def _chars(text):
    return list(text) + [""]


def test_reader_reasoning_content_and_call():
    text = 'think<ctrl2>I will check.<ctrl3>{"name":"get_weather","arguments":{"city":"Paris"}}<ctrl4>'
    for chunks in ([text, ""], _chars(text)):
        content, reasoning, calls = _run(chunks, state="reasoning")
        assert reasoning == "think"
        assert content == "I will check."
        assert calls == [{"name": "get_weather", "arguments": {"city": "Paris"}}]


def test_reader_parallel_calls():
    text = (
        '<ctrl3>{"name":"a","arguments":{"x":1}}<ctrl4>'
        '<ctrl3>{"name":"b","arguments":{"y":2}}<ctrl4>'
    )
    content, _, calls = _run(_chars(text))
    assert content == ""
    assert [c["name"] for c in calls] == ["a", "b"]


def test_reader_call_inside_reasoning_ends_reasoning():
    text = 'hmm<ctrl3>{"name":"Bash","arguments":<ctrl2>{"command":"ls"}}<ctrl4>after'
    content, reasoning, calls = _run(_chars(text), state="reasoning")
    assert reasoning == "hmm"
    assert content == "after"
    assert calls == [{"name": "Bash", "arguments": {"command": "ls"}}]


def test_reader_unclosed_call_that_parses():
    content, _, calls = _run(['x<ctrl3>{"name":"a","arguments":{}}', ""])
    assert content == "x"
    assert calls == [{"name": "a", "arguments": {}}]


def test_reader_unclosed_call_that_does_not_parse_becomes_content(caplog):
    content, _, calls = _run(['x<ctrl3>{"name":"a","argu', ""])
    assert calls == []
    assert content.startswith("x\n\nUnfinished tool call, not executed (")
    assert content.endswith('):\n```json\n{"name":"a","argu\n```\n')
    assert "did not parse" in caplog.text


def test_reader_closed_invalid_json_becomes_content(caplog):
    content, _, calls = _run(["<ctrl3>{not json}<ctrl4>done"])
    assert calls == []
    assert content.startswith("\n\nMalformed tool call, not executed (Expecting")
    assert content.endswith("```json\n{not json}\n```\ndone")
    assert "did not parse" in caplog.text


def test_reader_drops_other_control_markers_and_never_leaks():
    content, reasoning, _ = _run(_chars("a<ctrl0>b<ctrl100>c<ctrl2>d"), state="normal")
    assert content == "abcd"
    assert "<ctrl" not in content + reasoning


def test_reader_releases_partial_marker_text_at_end():
    content, _, _ = _run(["a <ctr", "l"])
    assert content == "a <ctrl"


def test_reader_token_markers_keep_literal_marker_text():
    markers = {
        sentinel_for(i): role
        for i, role in [
            (8, "think_start"),
            (9, "think_end"),
            (10, "call_start"),
            (11, "call_end"),
        ]
    }
    s3, s4 = sentinel_for(10), sentinel_for(11)
    text = s3 + '{"name":"Write","arguments":{"content":"a <ctrl4> b"}}' + s4
    content, _, calls = _run(_chars(text), markers=markers)
    assert content == ""
    assert calls[0]["arguments"]["content"] == "a <ctrl4> b"


# Call echoes seen from Ergo under Hermes (session 20261208_050908, #37/#41/#46).
ECHO_37 = (
    "I’ll check the kanban plugin’s board and ticket commands, then create the board.\n"
    '[Calling tool: tool_search{"queries":["kanban boards create board"],"limit":10}]\n'
    '[Calling tool: skills_list{"category":null}]\n'
    '[Calling tool: terminal{"command":"find /opt/data -maxdepth 4 -iname \'*kanban*\' -print | head -80","timeout":30}]'
)
CALL = '<ctrl3>{"name":"skills_list","arguments":{}}<ctrl4>'


@pytest.mark.parametrize("split", ["whole", "chars"])
def test_reader_drops_call_echo_lines_next_to_real_calls(split, caplog):
    text = ECHO_37 + CALL
    chunks = [text, ""] if split == "whole" else _chars(text)
    with caplog.at_level("INFO"):
        content, _, calls = _run(chunks)
    assert (
        content
        == "I’ll check the kanban plugin’s board and ticket commands, then create the board.\n"
    )
    assert [c["name"] for c in calls] == ["skills_list"]
    assert "dropped a call echo" in caplog.text


def test_reader_drops_echo_only_content_and_paren_form():
    content, _, calls = _run(
        ['[Calling tool: skill_view{"name":"kanban-blocked-recovery"}]' + CALL, ""]
    )
    assert content == "" and len(calls) == 1
    text = (
        'Creating it.\n[Calling tool: terminal({"command":"ls","timeout":30})]' + CALL
    )
    content, _, calls = _run(_chars(text))
    assert content == "Creating it.\n" and len(calls) == 1


def test_reader_keeps_text_that_is_not_an_echo_line():
    for text in (
        "Use the format [Calling tool: name] only in docs, not here.",
        "[Calling tool: broken",
        "See [Tool call: x] above and more text",
    ):
        content, _, _ = _run(_chars(text))
        assert content == text


def test_reader_keeps_echo_text_inside_call_arguments_and_reasoning():
    payload = '{"name":"Write","arguments":{"content":"[Calling tool: x({})]"}}'
    content, _, calls = _run(["<ctrl3>" + payload + "<ctrl4>", ""])
    assert calls[0]["arguments"]["content"] == "[Calling tool: x({})]"
    _, reasoning, _ = _run(
        ['plan [Calling tool: x({"a":1})]<ctrl2>ok', ""], state="reasoning"
    )
    assert reasoning == 'plan [Calling tool: x({"a":1})]'


# --------------------------------------------------------------------------
# Real tokenizer (files only)
# --------------------------------------------------------------------------

TOKENIZER_DIR = os.environ.get("OMLX_ERGO_TOKENIZER_DIR")
needs_tokenizer = pytest.mark.skipif(
    not TOKENIZER_DIR, reason="OMLX_ERGO_TOKENIZER_DIR not set"
)


@pytest.fixture(scope="module")
def ergo_tokenizer():
    from mlx_lm.utils import load_tokenizer

    from omlx.cluster.inference_worker import _install_distributed_model_protocol

    apply_ergo_patch()
    wrapper = load_tokenizer(Path(TOKENIZER_DIR), eos_token_ids=[1, 248])
    assert _install_distributed_model_protocol(wrapper, TOKENIZER_DIR) == "ergo"
    return wrapper


def _ids(tok, *parts):
    """Token ids; str parts are encoded, int parts are raw ids."""
    out = []
    for part in parts:
        if isinstance(part, int):
            out.append(part)
        else:
            out.extend(tok.encode(part, add_special_tokens=False))
    return out


def _serve(tok, token_ids, *, initial_state, stream):
    """What mlx-lm's server does with generated tokens (handle_completion)."""
    from mlx_lm.generate import TextStateMachine
    from mlx_lm.server import ToolCallFormatter

    detok = tok.detokenizer
    reader = TextStateMachine.from_tokenizer(tok).reader(state=initial_state)
    formatter = ToolCallFormatter(tok.tool_parser, TOOLS, stream)
    content, reasoning, calls = "", "", []
    for i, token in enumerate(token_ids):
        last = i == len(token_ids) - 1
        if last and token in tok.eos_token_ids:
            detok.finalize()  # the server does not decode the stop token
        else:
            detok.add_token(token)
            if last:
                detok.finalize()
        delta = (
            reader.finish(detok.last_segment)
            if last
            else reader.feed(detok.last_segment)
        )
        content += delta.content
        reasoning += delta.reasoning
        calls.extend(formatter(delta.tool_calls))
    finish = "tool_calls" if formatter.count else "stop"
    return content, reasoning, calls, finish


@needs_tokenizer
def test_parser_registered_from_tokenizer_defaults(ergo_tokenizer):
    parser_module = sys.modules["mlx_lm.tool_parsers.ergo"]
    assert ergo_tokenizer.tool_parser is parser_module.parse_tool_call
    assert ergo_tokenizer.tool_call_start == "<ctrl3>"
    assert ergo_tokenizer.has_thinking
    assert ergo_tokenizer.tool_call_start_tokens == (10,)
    assert ergo_tokenizer.think_start == "<ctrl1>"
    assert ergo_tokenizer.think_end == "<ctrl2>"


@needs_tokenizer
def test_chat_template_thinking_default_unchanged(ergo_tokenizer):
    messages = [{"role": "user", "content": "hi"}]
    off = ergo_tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False
    )
    on = ergo_tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False, enable_thinking=True
    )
    assert off.endswith("Assistant<ctrl0><ctrl1><ctrl2>")
    assert on.endswith("Assistant<ctrl0><ctrl1>")


@needs_tokenizer
@pytest.mark.parametrize("stream", [False, True])
def test_served_single_call_after_content(ergo_tokenizer, stream):
    tok = ergo_tokenizer
    ids = _ids(
        tok,
        "I'll check.",
        10,
        '{"name":"get_weather","arguments":{"city":"Paris"}}',
        11,
        248,
    )
    content, reasoning, calls, finish = _serve(
        tok, ids, initial_state="normal", stream=stream
    )
    assert content == "I'll check."
    assert finish == "tool_calls"
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "get_weather"
    assert json.loads(calls[0]["function"]["arguments"]) == {"city": "Paris"}
    if stream:
        assert calls[0]["index"] == 0


@needs_tokenizer
def test_served_reasoning_then_parallel_calls(ergo_tokenizer):
    tok = ergo_tokenizer
    ids = _ids(
        tok,
        "Need two cities.",
        9,
        10,
        '{"name":"get_weather","arguments":{"city":"Paris"}}',
        11,
        10,
        '{"name":"get_weather","arguments":{"city":"Rome"}}',
        11,
        248,
    )
    content, reasoning, calls, finish = _serve(
        tok, ids, initial_state="reasoning", stream=True
    )
    assert reasoning == "Need two cities."
    assert content == ""
    assert [json.loads(c["function"]["arguments"])["city"] for c in calls] == [
        "Paris",
        "Rome",
    ]
    assert [c["index"] for c in calls] == [0, 1]
    assert calls[0]["id"] != calls[1]["id"]
    assert finish == "tool_calls"


@needs_tokenizer
def test_served_call_inside_reasoning(ergo_tokenizer):
    tok = ergo_tokenizer
    ids = _ids(
        tok,
        "Let me list.",
        10,
        '{"name":"Bash","arguments":',
        9,
        '{"command":"ls"}}',
        11,
        248,
    )
    content, reasoning, calls, finish = _serve(
        tok, ids, initial_state="reasoning", stream=False
    )
    assert reasoning == "Let me list."
    assert "<ctrl" not in content
    assert json.loads(calls[0]["function"]["arguments"]) == {"command": "ls"}
    assert finish == "tool_calls"


@needs_tokenizer
def test_served_literal_marker_text_inside_arguments(ergo_tokenizer):
    tok = ergo_tokenizer
    # "<ctrl4>" spelled with ordinary tokens, not control token 11.
    literal = _ids(tok, '{"name":"Write","arguments":{"content":"x <ctrl') + _ids(
        tok, '4> y"}}'
    )
    assert 11 not in literal
    assert (
        tok.decode(literal) == '{"name":"Write","arguments":{"content":"x <ctrl4> y"}}'
    )
    ids = [10] + literal + [11, 248]
    content, _, calls, finish = _serve(tok, ids, initial_state="normal", stream=False)
    assert content == ""
    assert json.loads(calls[0]["function"]["arguments"]) == {"content": "x <ctrl4> y"}
    assert finish == "tool_calls"


@needs_tokenizer
def test_served_unclosed_and_invalid_calls_become_content(ergo_tokenizer):
    tok = ergo_tokenizer
    ids = _ids(tok, "ok", 10, '{"name":"get_weather","argu', 248)
    content, _, calls, finish = _serve(tok, ids, initial_state="normal", stream=False)
    assert calls == [] and finish == "stop"
    assert content.startswith("ok\n\nUnfinished tool call, not executed (")
    assert '```json\n{"name":"get_weather","argu\n```' in content
    ids = _ids(tok, 10, "{oops}", 11, 248)
    content, _, calls, finish = _serve(tok, ids, initial_state="normal", stream=False)
    assert calls == [] and finish == "stop"
    assert "Malformed tool call, not executed" in content and "{oops}" in content


@needs_tokenizer
def test_served_plain_chat_unchanged(ergo_tokenizer):
    tok = ergo_tokenizer
    ids = _ids(tok, "Hello there! How can I help?", 248)
    content, reasoning, calls, finish = _serve(
        tok, ids, initial_state="normal", stream=False
    )
    assert (content, reasoning, calls, finish) == (
        "Hello there! How can I help?",
        "",
        [],
        "stop",
    )
    ids = _ids(tok, "Thinking.", 9, "Answer.", 248)
    content, reasoning, calls, _ = _serve(
        tok, ids, initial_state="reasoning", stream=True
    )
    assert (content, reasoning, calls) == ("Answer.", "Thinking.", [])


@needs_tokenizer
def test_served_call_echo_is_removed(ergo_tokenizer):
    tok = ergo_tokenizer
    ids = _ids(tok, ECHO_37, 10, '{"name":"skills_list","arguments":{}}', 11, 248)
    content, _, calls, finish = _serve(tok, ids, initial_state="normal", stream=True)
    assert "[Calling tool" not in content
    assert content.startswith("I’ll check the kanban")
    assert [c["function"]["name"] for c in calls] == ["skills_list"]
    assert finish == "tool_calls"


@needs_tokenizer
def test_omlx_parse_tool_calls_uses_ergo_parser(ergo_tokenizer):
    from omlx.api.tool_calling import parse_tool_calls

    text = (
        'Checking.<ctrl3>{"name":"get_weather","arguments":{"city":"Paris"}}<ctrl4>'
        '<ctrl3>{"name":"get_weather","arguments":{"city":"Rome"}}<ctrl4>'
    )
    content, calls = parse_tool_calls(text, ergo_tokenizer, TOOLS)
    assert content == "Checking."
    assert [
        json.loads(
            c.function.arguments
            if hasattr(c, "function")
            else c["function"]["arguments"]
        )["city"]
        for c in calls
    ] == ["Paris", "Rome"]


@needs_tokenizer
def test_prompt_round_trip_second_turn(ergo_tokenizer):
    """The follow-up turn renders the call and its result in Ergo's format."""
    messages = [
        {"role": "user", "content": "Weather in Paris?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"city":"Paris"}',
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "18C sunny"},
    ]
    text = ergo_tokenizer.apply_chat_template(
        messages, tools=TOOLS, add_generation_prompt=True, tokenize=False
    )
    assert (
        '<ctrl3>{"name":"get_weather","arguments":{"city":"Paris"}}<ctrl4><ctrl100>'
        in text
    )
    assert "\nCodeExecutor<ctrl0>18C sunny<ctrl100>" in text
