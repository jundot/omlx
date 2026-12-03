# SPDX-License-Identifier: MIT
import json

import pytest
from test_output_parser import CohereTokenizer

from omlx.adapter.output_parser import detect_output_parser
from omlx.api.tool_calling import ToolCallStreamFilter, extract_tool_calls_with_thinking
from omlx.patches.deepseek_v41.tool_parser import parse_tool_call


class Tokenizer(CohereTokenizer):
    has_tool_calling = True
    tool_call_start = "<｜DSML｜ calls>"
    tool_call_end = "</｜DSML｜ calls>"
    tool_parser = staticmethod(parse_tool_call)


CALL = (
    '<｜DSML｜ calls>\n<｜DSML｜ invoke name="get">\n'
    '<｜DSML｜ parameter name="city" string="true">서울</｜DSML｜ parameter>\n'
    "</｜DSML｜ invoke>\n</｜DSML｜ calls>"
)


def replay(text, split, prefilled=False, finish_reason=None):
    chunks = [text[:split], text[split:]]
    tokenizer = Tokenizer(dict(enumerate(chunks)))
    factory = detect_output_parser("v41", tokenizer, {"model_type": "deepseek_v41"})
    assert factory.kind == "deepseek_v41"
    session = factory.create_session(tokenizer)
    if prefilled:
        session.notify_prefilled_thought()
    output = []
    stopped = []
    for i in range(len(chunks)):
        result = session.process_token(i)
        output.append(result.stream_text)
        stopped.append(result.is_stop)
    session.notify_finish_reason(finish_reason)
    final = session.finalize()
    output.append(final.stream_text)
    return "".join(output), stopped, final


@pytest.mark.parametrize("prefilled", [False, True])
def test_reasoning_example_never_calls_or_stops_at_any_split(prefilled):
    text = ("" if prefilled else "<think>") + "Example: " + CALL + "</think>Answer"
    for split in range(len(text) + 1):
        visible, stops, final = replay(text, split, prefilled)
        assert visible == text, split
        assert not any(stops), split
        assert not final.tool_calls, split


def test_real_call_after_reasoning_at_any_split():
    reasoning = "<think>Example: " + CALL + "</think>"
    text = reasoning + CALL + "discard trailing text"
    for split in range(len(text) + 1):
        visible, stops, final = replay(text, split)
        assert visible == reasoning, split
        assert any(stops), split
        assert final.finish_reason == "tool_calls"
        assert len(final.tool_calls) == 1
        assert json.loads(final.tool_calls[0]["arguments"]) == {"city": "서울"}


@pytest.mark.parametrize(
    "text", [CALL[:-3], CALL.replace('string="true"', 'string="bad"')]
)
def test_incomplete_or_invalid_envelope_does_not_stop(text):
    for split in range(len(text) + 1):
        visible, stops, final = replay(text, split, finish_reason="stop")
        assert visible == text, split
        assert not any(stops), split
        assert not final.tool_calls


def test_http_extraction_does_not_promote_reasoning_calls():
    tools = [{"type": "function", "function": {"name": "get"}}]
    result = extract_tool_calls_with_thinking(CALL, "Answer", Tokenizer({}), tools)
    assert result.cleaned_thinking == CALL
    assert not result.tool_calls
    assert not result.tool_calls_from_thinking


PARTIAL = CALL.partition("</｜DSML｜ parameter>")[0]


@pytest.mark.parametrize(
    "text,errors",
    [
        ("Checking. " + PARTIAL, ("incomplete",)),
        ("Checking. " + PARTIAL + Tokenizer.tool_call_end, ("malformed",)),
        (
            "Checking. " + PARTIAL + Tokenizer.tool_call_end + PARTIAL,
            ("malformed", "incomplete"),
        ),
        (f"The tag `{Tokenizer.tool_call_start}` opens a call.", ()),
    ],
)
def test_http_extraction_reports_rejected_dsml(text, errors):
    tools = [{"type": "function", "function": {"name": "get"}}]
    result = extract_tool_calls_with_thinking(
        "", text, Tokenizer({}), tools, finish_reason="length"
    )
    assert result.parse_errors == errors
    assert result.cleaned_text == ("Checking." if errors else text)
    assert not result.tool_calls


ORPHAN = (
    '<parameter name="city">서울 < 부산</｜DSML｜ parameter>\n'
    "</｜DSML｜ invoke>\n</｜DSML｜ calls>"
)
MULTI_ARGUMENT_ORPHAN = (
    '<parameter name="get">\n\n'
    '<｜DSML｜ parameter name="query" string="true">서울 < 부산\n'
    "second line</｜DSML｜ parameter>\n"
    '<｜DSML｜ parameter name="limit" string="false">2</｜DSML｜ parameter>\n'
    "</｜DSML｜ invoke>\n</｜DSML｜ calls>"
)
LITERAL_XML = '[Tool call: not a call, <parameter name="city">서울</parameter>]'
LITERAL_CDATA = f"<log><![CDATA[{ORPHAN}\n{MULTI_ARGUMENT_ORPHAN}]]></log>"
MALFORMED_WITH_LITERAL_CDATA = (
    '<parameter name="get">'
    '<｜DSML｜ parameter name="first" string="true"></｜DSML｜ parameter>'
    '<｜DSML｜ parameter name="second" string="true">'
    f"<![CDATA[{ORPHAN}]]>"
)
NON_DSML_SEPARATOR = MULTI_ARGUMENT_ORPHAN.replace(
    "\n</｜DSML｜ invoke>", "\x1c</｜DSML｜ invoke>"
)

GET_TOOLS = [{"type": "function", "function": {"name": "get"}}]
ATTRIBUTE_CALL = '<function name="get"><param name="city">Seoul</param></function>'
JSON_CALL = '<tool_call>{"name":"get","arguments":{"city":"Busan"}}</tool_call>'
BRACKET_CALL = '[Tool call: get({"city":"Seoul","note":"[example]"})]'


@pytest.mark.parametrize(
    "argument,expected,errors",
    [
        (ORPHAN, "", ("malformed",)),
        (ORPHAN.replace("서울 < 부산", "use `x`"), "", ("malformed",)),
        (ORPHAN.replace("서울 < 부산", "<tool_call>x</tool_call>"), "", ("malformed",)),
        (MULTI_ARGUMENT_ORPHAN, "", ("malformed",)),
        (ORPHAN + "\n" + MULTI_ARGUMENT_ORPHAN, "\n", ("malformed",)),
        (LITERAL_XML, LITERAL_XML, ()),
        (LITERAL_CDATA, LITERAL_CDATA, ()),
        (
            f"\\`\n\n<![CDATA[`{ORPHAN}]]>",
            f"\\`\n\n<![CDATA[`{ORPHAN}]]>",
            (),
        ),
        (f"\\`\n\n{ORPHAN}", "\\`\n\n", ("malformed",)),
        (MALFORMED_WITH_LITERAL_CDATA, MALFORMED_WITH_LITERAL_CDATA, ()),
        (NON_DSML_SEPARATOR, NON_DSML_SEPARATOR, ()),
    ],
    ids=[
        "orphaned-tool-fragment",
        "backticks-in-orphan-value",
        "unparseable-generic-wrapper-in-orphan-value",
        "multi-argument-orphan",
        "repeated-fragments",
        "literal-xml",
        "literal-cdata",
        "escaped-backtick-before-cdata",
        "escaped-backtick-before-orphan",
        "literal-cdata-inside-rejected-candidate",
        "non-dsml-whitespace",
    ],
)
def test_orphaned_dsml_does_not_escape_as_content(argument, expected, errors):
    tools = [{"type": "function", "function": {"name": "get"}}]
    tokenizer = Tokenizer({})
    text = f"Before {argument} after."
    visible = f"Before {expected} after."
    result = extract_tool_calls_with_thinking(
        "", text, tokenizer, tools, finish_reason="stop"
    )
    assert (result.cleaned_text, result.parse_errors, result.tool_calls) == (
        visible,
        errors,
        None,
    )
    for split in range(len(text) + 1):
        stream = ToolCallStreamFilter(tokenizer, tools=tools)
        emitted = stream.feed(text[:split]) + stream.feed(text[split:])
        assert emitted == visible, split
    stream = ToolCallStreamFilter(tokenizer, tools=tools)
    assert "".join(stream.feed(char) for char in text) == visible
    assert stream.finish() == ""


def test_multi_argument_orphan_does_not_swallow_valid_call():
    tools = [{"type": "function", "function": {"name": "get"}}]
    result = extract_tool_calls_with_thinking(
        "",
        f"Checking.\n{MULTI_ARGUMENT_ORPHAN}\n{CALL}",
        Tokenizer({}),
        tools,
        finish_reason="stop",
    )
    assert result.cleaned_text == "Checking."
    assert result.parse_errors == ()
    assert [
        (call.function.name, json.loads(call.function.arguments))
        for call in result.tool_calls
    ] == [("get", {"city": "서울"})]


@pytest.mark.parametrize(
    "opening,closing", [("```xml\n", "\n```"), ("`", "`")], ids=["fenced", "inline"]
)
def test_markdown_quoted_orphan_is_visible(opening, closing):
    tokenizer = Tokenizer({})
    text = f"Example:\n{opening}{MULTI_ARGUMENT_ORPHAN}{closing}\nEnd."
    result = extract_tool_calls_with_thinking("", text, tokenizer, GET_TOOLS)
    assert (result.cleaned_text, result.parse_errors, result.tool_calls) == (
        text,
        (),
        None,
    )
    for split in range(len(text) + 1):
        stream = ToolCallStreamFilter(tokenizer, tools=GET_TOOLS)
        emitted = stream.feed(text[:split]) + stream.feed(text[split:])
        assert emitted + stream.finish() == text, split

    stream = ToolCallStreamFilter(tokenizer, tools=GET_TOOLS)
    assert "".join(stream.feed(char) for char in text) + stream.finish() == text


def test_inline_xml_opener_does_not_hold_following_prose_until_eof():
    stream = ToolCallStreamFilter(Tokenizer({}), tools=GET_TOOLS)
    prefix = 'The tag `<parameter name="note">`'
    body = " opens a parameter."
    suffix = " The rest of the example is ordinary prose."
    emitted = "".join(stream.feed(char) for char in prefix)
    emitted += stream.feed(body)
    emitted += stream.feed(suffix)
    assert emitted.startswith(prefix + body)
    assert emitted + stream.finish() == prefix + body + suffix


def test_multi_argument_orphan_does_not_interrupt_generic_call_order():
    text = f"Checking.\n{MULTI_ARGUMENT_ORPHAN}\n{ATTRIBUTE_CALL}\n{JSON_CALL}"
    result = extract_tool_calls_with_thinking(
        "", text, Tokenizer({}), GET_TOOLS, finish_reason="stop"
    )
    assert (result.cleaned_text, result.parse_errors) == ("Checking.", ())
    assert [
        (call.function.name, json.loads(call.function.arguments))
        for call in result.tool_calls
    ] == [("get", {"city": "Seoul"}), ("get", {"city": "Busan"})]


@pytest.mark.parametrize("chunking", ["whole", "split-openers", "single-chars"])
def test_unfinished_literal_parameter_does_not_leak_following_json_call(chunking):
    prose = 'Before <parameter name="note"> ordinary prose. '
    suffix = "After."
    text = prose + JSON_CALL + suffix
    if chunking == "whole":
        chunks = (text,)
    elif chunking == "split-openers":
        parameter_split = len("Before <param")
        json_split = len(prose) + len("<tool")
        chunks = (
            text[:parameter_split],
            text[parameter_split:json_split],
            text[json_split:],
        )
    else:
        chunks = text

    stream = ToolCallStreamFilter(Tokenizer({}), tools=GET_TOOLS)
    assert "".join(stream.feed(chunk) for chunk in chunks) + stream.finish() == (
        prose + suffix
    )


@pytest.mark.parametrize("call", [BRACKET_CALL, JSON_CALL], ids=["bracket", "json"])
@pytest.mark.parametrize("cdata", [False, True], ids=["bare", "cdata"])
def test_generic_envelope_suppression_is_unchanged_for_dsv41(call, cdata):
    prefix, suffix = "Before ", " after."
    if cdata:
        prefix += "<![CDATA["
        suffix = "]]>" + suffix
    text = prefix + call + suffix
    generic, dsv41 = CohereTokenizer({}), Tokenizer({})

    def visible(tokenizer, chunks):
        stream = ToolCallStreamFilter(tokenizer, tools=GET_TOOLS)
        return "".join(stream.feed(chunk) for chunk in chunks) + stream.finish()

    for split in range(len(text) + 1):
        chunks = (text[:split], text[split:])
        actual = visible(dsv41, chunks)
        assert actual == visible(generic, chunks), split
        # Some late splits in bracket payloads are already visible in the generic
        # filter. Whole calls and calls arriving after the CDATA opener are not.
        if split in (0, len(prefix), len(text)):
            assert actual == prefix + suffix, split
    assert visible(dsv41, text) == visible(generic, text)


def test_hidden_tool_call_does_not_interrupt_closing_markdown_fence():
    prose = "~~~\nExample.\n~~~"
    text = f"{prose}{JSON_CALL}\n{ORPHAN}"
    result = extract_tool_calls_with_thinking("", text, Tokenizer({}), GET_TOOLS)
    assert result.cleaned_text == prose
    assert [
        (call.function.name, json.loads(call.function.arguments))
        for call in result.tool_calls
    ] == [("get", {"city": "Busan"})]
    for split in range(len(text) + 1):
        stream = ToolCallStreamFilter(Tokenizer({}), tools=GET_TOOLS)
        visible = (
            stream.feed(text[:split]) + stream.feed(text[split:]) + stream.finish()
        )
        assert visible == prose + "\n", split


def test_length_cut_preserves_partial_marker_in_literal_cdata():
    text = "<![CDATA[example <tool"
    stream = ToolCallStreamFilter(Tokenizer({}), tools=GET_TOOLS)
    assert "".join(stream.feed(char) for char in text) + stream.finish() == text


def test_orphan_error_survives_a_later_length_cut():
    tools = [{"type": "function", "function": {"name": "get"}}]
    result = extract_tool_calls_with_thinking(
        "",
        f"Checking.\n{ORPHAN}\n{PARTIAL}",
        Tokenizer({}),
        tools,
        finish_reason="length",
    )
    assert (result.cleaned_text, result.parse_errors, result.tool_calls) == (
        "Checking.",
        ("malformed", "incomplete"),
        None,
    )


def test_server_thinking_filter_preserves_literal_dsml():
    tools = [{"type": "function", "function": {"name": "get"}}]
    stream = ToolCallStreamFilter(
        Tokenizer({}), tools=tools, consume_dsml_separator=False
    )
    assert "".join(stream.feed(char) for char in CALL) + stream.finish() == CALL


@pytest.mark.parametrize(
    "namespace", ["weather", {"name": "weather", "description": "Weather tools"}]
)
def test_namespace_survives_request_encoding_completion_and_history(namespace):
    from omlx.api.openai_models import ToolCall, ToolDefinition
    from omlx.api.tool_calling import parse_tool_calls
    from omlx.patches.deepseek_v41 import encoding

    raw = {
        "type": "function",
        "namespace": namespace,
        "function": {"name": "get", "parameters": {"type": "object"}},
    }
    tool = ToolDefinition.model_validate(raw).model_dump()
    assert tool["function"]["name"] == "weather::get"
    assert encoding.tools_from_openai_format(
        [tool]
    ) == encoding.tools_from_openai_format([raw])
    wire = CALL.replace('name="get"', 'name="weather::get"')
    _, calls = parse_tool_calls(wire, Tokenizer({}), [raw])
    assert calls[0].function.name == "weather::get"
    restored = ToolCall.model_validate(calls[0].model_dump()).model_dump()
    assert encoding.tool_calls_from_openai_format([restored]) == [
        {"namespace": "weather", "name": "get", "arguments": '{"city": "서울"}'}
    ]
    official_call = {
        "id": "call_1",
        "type": "function",
        "namespace": "weather",
        "function": {"name": "get", "arguments": "{}"},
    }
    assert ToolCall.model_validate(official_call).function.name == "weather::get"
    assert raw["function"]["name"] == "get"


def test_namespace_conflict_is_rejected_without_affecting_plain_tools():
    from omlx.api.openai_models import ToolDefinition

    plain = {"type": "function", "function": {"name": "get"}}
    assert ToolDefinition.model_validate(plain).model_dump() == plain
    with pytest.raises(ValueError, match="Conflicting"):
        ToolDefinition.model_validate(
            {
                "type": "function",
                "namespace": "weather",
                "function": {"name": "calendar::get"},
            }
        )


@pytest.mark.parametrize(
    "namespace,function",
    [
        ({"name": "weather", "description": 42}, {"name": "get"}),
        (
            {"name": "weather", "description": "Weather tools"},
            {"name": "get", "description": []},
        ),
        ("weather", {"name": "weather::"}),
    ],
)
def test_invalid_namespace_fields_raise_validation_errors(namespace, function):
    from pydantic import ValidationError

    from omlx.api.openai_models import ToolDefinition

    with pytest.raises(ValidationError):
        ToolDefinition.model_validate({"namespace": namespace, "function": function})


def test_same_bare_name_in_two_namespaces_stays_distinct():
    first = CALL.replace('name="get"', 'name="weather::get"')
    second = CALL.replace('name="get"', 'name="calendar::get"')
    wire = first.removesuffix(Tokenizer.tool_call_end) + second.removeprefix(
        Tokenizer.tool_call_start + "\n"
    )
    _, _, final = replay(wire, len(wire) // 2)
    assert [call["name"] for call in final.tool_calls] == [
        "weather::get",
        "calendar::get",
    ]


def test_invalid_json_cannot_end_tool_turn():
    wire = CALL.replace('string="true">서울', 'string="false">[broken')
    visible, stops, final = replay(wire, len(wire) // 2)
    assert visible == wire
    assert not any(stops)
    assert not final.tool_calls
