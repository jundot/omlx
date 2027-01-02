# SPDX-License-Identifier: Apache-2.0
"""Tests for protocol-specific output parser sessions."""

from __future__ import annotations

import json
import logging
import sys
import types
from types import SimpleNamespace

import pytest
from mlx_lm.tokenizer_utils import BPEStreamingDetokenizer, TokenizerWrapper
from mlx_lm.tool_parsers import json_tools, qwen3_coder

from omlx.adapter.gemma4 import (
    _THINK_CLOSE,
    _THINK_OPEN,
    Gemma4OutputParserSession,
)
from omlx.adapter.harmony import load_harmony_gpt_oss_encoding
from omlx.adapter.output_parser import detect_output_parser
from omlx.api.tool_calling import parse_tool_calls
from omlx.api.utils import _chat_template_supports_tool_role
from omlx.patches.ernie5_5.processing import Processor


class FakeDetokenizer:
    def __init__(self, decode_one):
        self._decode_one = decode_one
        self.last_segment = ""

    def reset(self):
        self.last_segment = ""

    def add_token(self, token_id: int):
        self.last_segment = self._decode_one(token_id)

    def finalize(self):
        self.last_segment = ""


class GemmaTokenizer:
    def __init__(self, token_map: dict[int, str]):
        self._token_map = token_map

    @property
    def detokenizer(self):
        return FakeDetokenizer(lambda token_id: self._token_map[token_id])

    def decode(self, token_ids, skip_special_tokens: bool = True):
        return "".join(self._token_map[token_id] for token_id in token_ids)


class HarmonyTokenizer:
    def __init__(self, encoding):
        self._encoding = encoding

    def convert_tokens_to_ids(self, token: str) -> int:
        ids = self._encoding.encode(token, allowed_special="all")
        return ids[0] if ids else -1

    def decode(self, token_ids, skip_special_tokens: bool = True):
        return self._encoding.decode(token_ids)

    @property
    def detokenizer(self):
        return FakeDetokenizer(lambda token_id: self._encoding.decode([token_id]))


class CohereTokenizer:
    def __init__(self, token_map: dict[int, str]):
        self._token_map = token_map

    @property
    def detokenizer(self):
        return FakeDetokenizer(lambda token_id: self._token_map[token_id])

    def decode(self, token_ids, skip_special_tokens: bool = True):
        return "".join(self._token_map[token_id] for token_id in token_ids)


def test_k2_reasoning_modes_and_tool_envelopes():
    from omlx.api.tool_calling import parse_tool_calls
    from omlx.patches.k2_horizon.tool_parser import parse_tool_call

    markers = [
        f"{prefix}ifm|{name}>"
        for name in ("think", "think_fast", "think_faster", "tool_calls")
        for prefix in ("<", "</")
    ]
    ids = {marker: i + 10 for i, marker in enumerate(markers)}

    class Tokenizer(CohereTokenizer):
        has_tool_calling = True
        tool_call_start, tool_call_end = markers[-2:]
        tool_parser = staticmethod(parse_tool_call)

        def convert_tokens_to_ids(self, text):
            return ids.get(text, -1)

        def encode(self, text, **kwargs):
            return [ids[text]] if text in ids else []

    tokenizer = Tokenizer(
        {
            **{value: key for key, value in ids.items()},
            1: "reason",
            2: "answer",
            3: '<ifm|tool_call>{"name":"weather","arguments":{"city":"Paris"}}</ifm|tool_call>',
        }
    )
    factory = detect_output_parser("k2", tokenizer, {"model_type": "k2_horizon"})
    tools = [{"type": "function", "function": {"name": "weather"}}]
    for mode in ("think", "think_fast", "think_faster"):
        session = factory.create_session(tokenizer)
        tokens = [
            ids[f"<ifm|{mode}>"],
            1,
            ids[f"</ifm|{mode}>"],
            2,
            ids[markers[-2]],
            3,
            ids[markers[-1]],
        ]
        text = "".join(session.process_token(token).stream_text for token in tokens)
        final = session.finalize()
        assert text + final.stream_text == (
            "<think>\nreason</think>answer<ifm|tool_calls>"
            + tokenizer.decode([3])
            + "</ifm|tool_calls>"
        )
        assert final.tool_calls == []
        clean, calls = parse_tool_calls(text + final.stream_text, tokenizer, tools)
        assert clean == "answer"
        assert calls[0].function.name == "weather"
        assert json.loads(calls[0].function.arguments) == {"city": "Paris"}


class ErnieTokenizer:
    tokens = [
        "<ernie:tool_call>",
        "</ernie:tool_call>",
        "<ernie:think>",
        "</ernie:think>",
        "Hi",
        "\u0120",
        "ok",
        '<invoke\u0120name="weather"><parameter\u0120name="days">3</parameter></invoke>',
    ]

    def __len__(self):
        return len(self.tokens)

    def convert_ids_to_tokens(self, ids):
        return [self.tokens[i] for i in ids]

    def convert_tokens_to_ids(self, token):
        return self.tokens.index(token) if token in self.tokens else -1

    @property
    def detokenizer(self):
        return BPEStreamingDetokenizer(self)


def test_ernie55_think_markers_and_tool_calls():
    tokenizer = ErnieTokenizer()
    Processor(tokenizer)
    factory = detect_output_parser("ernie", tokenizer, {"model_type": "ernie5_5_moe"})
    session = factory.create_session(tokenizer)
    session.notify_prefilled_thought()
    text = "".join(
        session.process_token(token).stream_text for token in (4, 5, 3, 6, 0, 7, 1)
    )
    text += session.finalize().stream_text
    call = '<invoke name="weather"><parameter name="days">3</parameter></invoke>'
    assert text == f"Hi </think>ok<ernie:tool_call>{call}</ernie:tool_call>"
    tools = [
        {
            "type": "function",
            "function": {
                "name": "weather",
                "parameters": {"properties": {"days": {"type": "integer"}}},
            },
        }
    ]
    clean, calls = parse_tool_calls(text.split("</think>")[1], tokenizer, tools)
    assert clean == "ok"
    assert json.loads(calls[0].function.arguments) == {"days": 3}
    broken = "ok<ernie:tool_call>not a call</ernie:tool_call>"
    assert parse_tool_calls(broken, tokenizer, tools) == (broken, None)
    assert _chat_template_supports_tool_role(tokenizer)


class DeepSeekV4Tokenizer(CohereTokenizer):
    has_tool_calling = True
    tool_call_start = "<｜DSML｜tool_calls>"
    tool_call_end = "</｜DSML｜tool_calls>"

    def tool_parser(self, text: str, tools=None):
        from omlx.patches.deepseek_v4.tool_parser_v4 import parse_tool_call

        return parse_tool_call(text, tools)


class BailingHybridTokenizer(CohereTokenizer):
    _token_ids = {
        "<role>": 157151,
        "</role>": 157152,
    }

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._token_ids.get(token, -1)

    def encode(self, text: str, add_special_tokens: bool = False):
        token_id = self._token_ids.get(text)
        return [token_id] if token_id is not None else []


class _FakeMelodyOptions:
    def cmd4(self):
        return self

    def stream_tool_actions(self):
        return self


class _FakeMelodyFilter:
    def __init__(self, options):
        self.options = options

    def write_decoded(self, decoded_text: str):
        if decoded_text.startswith("R:"):
            return SimpleNamespace(
                content=None,
                reasoning=decoded_text[2:],
                tool_calls=[],
            )
        if decoded_text.startswith("C:"):
            return SimpleNamespace(
                content=decoded_text[2:],
                reasoning=None,
                tool_calls=[],
            )
        if decoded_text.startswith("T1"):
            tool_call = SimpleNamespace(
                index=0,
                id="call_",
                name="look",
                arguments='{"q"',
            )
            return SimpleNamespace(content=None, reasoning=None, tool_calls=[tool_call])
        if decoded_text.startswith("T2"):
            tool_call = SimpleNamespace(
                index=0,
                id="1",
                name="up",
                arguments=':"x"}',
            )
            return SimpleNamespace(content=None, reasoning=None, tool_calls=[tool_call])
        return SimpleNamespace(content=None, reasoning=None, tool_calls=[])

    def flush_partials(self):
        return SimpleNamespace(content=None, reasoning=None, tool_calls=[])


def _install_fake_melody(monkeypatch):
    module = types.ModuleType("cohere_melody")
    module.PyFilter = _FakeMelodyFilter
    module.PyFilterOptions = _FakeMelodyOptions
    monkeypatch.setitem(sys.modules, "cohere_melody", module)


def _write_json(path, data):
    path.write_text(json.dumps(data))


def _spm_decoder():
    return {
        "type": "Sequence",
        "decoders": [
            {
                "type": "Replace",
                "pattern": {"String": "\u2581"},
                "content": " ",
            },
            {"type": "ByteFallback"},
            {"type": "Fuse"},
            {"type": "Strip", "content": " ", "start": 1, "stop": 0},
        ],
    }


class ByteFallbackTokenizer:
    clean_up_tokenization_spaces = False
    vocab = {
        "<pad>": 0,
        "<0xEC>": 1,
        "<0x9E>": 2,
        "<0xA0>": 3,
    }

    def __len__(self):
        return len(self.vocab)

    def convert_ids_to_tokens(self, ids):
        reverse = {value: key for key, value in self.vocab.items()}
        return [reverse[token_id] for token_id in ids]

    def decode(self, token_ids, skip_special_tokens: bool = True):
        table = {
            0: b"",
            1: bytes([0xEC]),
            2: bytes([0x9E]),
            3: bytes([0xA0]),
        }
        raw = b"".join(table[token_id] for token_id in token_ids)
        if not raw:
            return ""
        if raw == bytes([0xEC, 0x9E, 0xA0]):
            return "\uc7a0"
        return "\ufffd" * sum(1 for token_id in token_ids if token_id != 0)


class TestBailingHybridOutputParserSession:
    @pytest.mark.parametrize("model_type", ["bailing_hybrid", "bailing_moe_v3_vl"])
    def test_role_boundary_tokens_are_suppressed(self, model_type):
        tokenizer = BailingHybridTokenizer(
            {
                1: "Now I have ",
                2: "fixed it.",
                157151: "<role>",
                157152: "</role>",
            }
        )
        factory = detect_output_parser(
            "Ling-3.0-flash-mxfp4",
            tokenizer,
            {"model_type": model_type},
        )

        assert factory is not None
        assert factory.kind == "bailing_hybrid"
        session = factory.create_session(tokenizer)
        results = [
            session.process_token(token_id)
            for token_id in (1, 157152, 2, 157151)
        ]
        final = session.finalize()

        assert "".join(result.stream_text for result in results) == (
            "Now I have fixed it."
        )
        assert "".join(result.visible_text for result in results) == (
            "Now I have fixed it."
        )
        assert results[1].record_token is True
        assert results[3].record_token is True
        assert final.stream_text == ""
        assert final.visible_text == ""

    def test_fragmented_tool_protocol_is_hidden_and_parsed(self):
        tokenizer = BailingHybridTokenizer(
            {
                1: "Before ",
                2: "<to",
                3: "ol_call>weather<arg_",
                4: "key>city</arg_key><arg_value>Paris",
                5: "</arg_value></tool_call>",
                6: " after.",
            }
        )
        factory = detect_output_parser(
            "Ling-3.0-flash-mxfp4",
            tokenizer,
            {"model_type": "bailing_hybrid"},
        )

        assert factory is not None
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    },
                },
            }
        ]
        assert factory.create_session_with_tools is not None
        session = factory.create_session_with_tools(tokenizer, tools)
        results = [session.process_token(token_id) for token_id in range(1, 7)]
        final = session.finalize()
        streamed = "".join(result.stream_text for result in results)
        visible = "".join(result.visible_text for result in results)

        assert streamed + final.stream_text == "Before  after."
        assert visible + final.visible_text == "Before  after."
        assert all(
            marker not in streamed + final.stream_text
            for marker in ("<tool_call>", "<arg_key>", "<arg_value>")
        )
        assert final.finish_reason == "tool_calls"
        assert len(final.tool_calls) == 1
        assert final.tool_calls[0]["name"] == "weather"
        assert json.loads(final.tool_calls[0]["arguments"]) == {"city": "Paris"}

    def test_tool_calls_use_request_schema_and_registered_names(self):
        tokenizer = BailingHybridTokenizer(
            {
                1: (
                    "<tool_call>weather<arg_key>code</arg_key>"
                    "<arg_value>123</arg_value></tool_call>"
                    "<tool_call>unknown<arg_key>x</arg_key>"
                    "<arg_value>1</arg_value></tool_call>"
                )
            }
        )
        factory = detect_output_parser(
            "Ling-3.0-flash-mxfp4",
            tokenizer,
            {"model_type": "bailing_hybrid"},
        )
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"code": {"type": "string"}},
                    },
                },
            }
        ]

        assert factory is not None
        assert factory.create_session_with_tools is not None
        session = factory.create_session_with_tools(tokenizer, tools)
        session.process_token(1)
        final = session.finalize()

        assert len(final.tool_calls) == 1
        assert final.tool_calls[0]["name"] == "weather"
        assert json.loads(final.tool_calls[0]["arguments"]) == {"code": "123"}

    def test_tool_protocol_without_request_tools_is_not_a_tool_call(self):
        tokenizer = BailingHybridTokenizer(
            {
                1: (
                    "<tool_call>weather<arg_key>city</arg_key>"
                    "<arg_value>Paris</arg_value></tool_call>"
                )
            }
        )
        factory = detect_output_parser(
            "Ling-3.0-flash-mxfp4",
            tokenizer,
            {"model_type": "bailing_hybrid"},
        )

        assert factory is not None
        session = factory.create_session(tokenizer)
        session.process_token(1)
        final = session.finalize()

        assert final.tool_calls == []
        assert final.finish_reason is None

class TestCohere2MoeOutputParserSession:
    def test_detects_cohere2_moe_from_model_config(self, monkeypatch):
        _install_fake_melody(monkeypatch)
        tokenizer = CohereTokenizer({1: "C:hello"})

        factory = detect_output_parser(
            "North-Mini-Code",
            tokenizer,
            {"model_type": "cohere2_moe"},
        )

        assert factory is not None
        assert factory.kind == "cohere2_moe"

    def test_streams_reasoning_as_think_block_and_visible_content(self, monkeypatch):
        _install_fake_melody(monkeypatch)
        tokenizer = CohereTokenizer(
            {
                1: "R:reasoning",
                2: "C:answer",
            }
        )
        factory = detect_output_parser(
            "North-Mini-Code",
            tokenizer,
            {"model_type": "cohere2_moe"},
        )
        session = factory.create_session(tokenizer)

        parts = []
        visible = []
        for token_id in [1, 2]:
            result = session.process_token(token_id)
            parts.append(result.stream_text)
            visible.append(result.visible_text)
        final = session.finalize()
        parts.append(final.stream_text)
        visible.append(final.visible_text)

        assert "".join(parts) == "<think>\nreasoning</think>\nanswer"
        assert "".join(visible) == "<think>\nreasoning</think>\nanswer"
        assert final.tool_calls == []
        assert final.finish_reason is None

    def test_accumulates_streamed_tool_call_deltas(self, monkeypatch):
        _install_fake_melody(monkeypatch)
        tokenizer = CohereTokenizer({1: "T1", 2: "T2"})
        factory = detect_output_parser(
            "North-Mini-Code",
            tokenizer,
            {"model_type": "cohere2_moe"},
        )
        session = factory.create_session(tokenizer)

        assert session.process_token(1).stream_text == ""
        assert session.process_token(2).stream_text == ""
        final = session.finalize()

        assert final.tool_calls == [
            {
                "id": "call_1",
                "name": "lookup",
                "arguments": '{"q":"x"}',
            }
        ]
        assert final.finish_reason == "tool_calls"

    def test_literal_newline_in_arguments_is_reescaped(self, monkeypatch):
        """Melody may stream literal control chars when the model emits them inside
        JSON string values (e.g. newlines inside code arguments).  finalize() must
        re-serialize the accumulated arguments so they are valid JSON."""
        # Build a fake Melody that returns arguments containing a literal newline
        # (U+000A) inside the JSON string value, as the real model sometimes does.
        literal_newline_args = '{"path":"f.py","code":"line1\nline2"}'  # literal \n

        class _FakeMelodyFilterLiteralNewline:
            def __init__(self, options):
                pass

            def write_decoded(self, decoded_text: str):
                if decoded_text == "TC":
                    tc = SimpleNamespace(
                        index=0,
                        id="call_1",
                        name="edit",
                        arguments=literal_newline_args,
                    )
                    return SimpleNamespace(
                        content=None, reasoning=None, tool_calls=[tc]
                    )
                return SimpleNamespace(content=None, reasoning=None, tool_calls=[])

            def flush_partials(self):
                return SimpleNamespace(content=None, reasoning=None, tool_calls=[])

        import types, json as _json

        module = types.ModuleType("cohere_melody")
        module.PyFilter = _FakeMelodyFilterLiteralNewline
        module.PyFilterOptions = _FakeMelodyOptions
        monkeypatch.setitem(__import__("sys").modules, "cohere_melody", module)

        tokenizer = CohereTokenizer({"TC": "TC"})
        from omlx.adapter.output_parser import Cohere2MoeOutputParserSession

        session = Cohere2MoeOutputParserSession.__new__(Cohere2MoeOutputParserSession)
        session._tokenizer = tokenizer
        session._melody = _FakeMelodyFilterLiteralNewline(None)
        session._detokenizer = None
        session._thinking_started = False
        session._thinking_closed = False
        session._tool_calls = {}

        session.process_token("TC")
        final = session.finalize()

        assert len(final.tool_calls) == 1
        args_str = final.tool_calls[0]["arguments"]
        # Must be valid strict JSON (no literal control characters)
        parsed = _json.loads(args_str)
        assert parsed["code"] == "line1\nline2"
        # The literal newline must have been escaped
        assert "\n" not in args_str or "\\n" in args_str


class TestGemma4OutputParserSession:
    def test_normal_reasoning_block(self):
        token_map = {
            1: "<|channel>",
            2: "thought\n",
            3: "reasoning",
            4: "<channel|>",
            5: "final answer",
        }
        tokenizer = GemmaTokenizer(token_map)
        session = Gemma4OutputParserSession(tokenizer)

        stream = []
        visible = []
        for token_id in [1, 2, 3, 4, 5]:
            result = session.process_token(token_id)
            stream.append(result.stream_text)
            visible.append(result.visible_text)
        final = session.finalize()
        stream.append(final.stream_text)
        visible.append(final.visible_text)

        full_stream = "".join(stream)
        full_visible = "".join(visible)

        assert full_stream == "<think>reasoning</think>final answer"
        assert full_visible == full_stream
        assert "<|channel>" not in full_stream
        assert "<channel|>" not in full_stream

    def test_empty_thought_block(self):
        token_map = {
            1: "<|channel>thought\n",
            2: "<channel|>",
            3: "answer",
        }
        tokenizer = GemmaTokenizer(token_map)
        session = Gemma4OutputParserSession(tokenizer)

        parts = []
        for token_id in [1, 2, 3]:
            parts.append(session.process_token(token_id).stream_text)
        parts.append(session.finalize().stream_text)

        assert "".join(parts) == "<think></think>answer"

    def test_only_the_leading_thought_block_gets_think_tags(self):
        token_map = {
            1: "<|channel>thought\n",
            2: "plan",
            3: "<channel|>",
            4: "Write <think> literally.",
            5: "<|channel>thought\n",
            6: "<channel|>",
            7: "<|channel>thought\n",
            8: " Late.",
            9: "<channel|>",
            10: "<|channel>thought\n",
        }
        session = Gemma4OutputParserSession(GemmaTokenizer(token_map))

        results = [session.process_token(token_id) for token_id in token_map]
        results.append(session.finalize())

        expected = f"{_THINK_OPEN}plan{_THINK_CLOSE}Write <think> literally. Late."
        assert "".join(r.stream_text for r in results) == expected
        assert "".join(r.visible_text for r in results) == expected

    def test_partial_marker_across_tokens(self):
        token_map = {
            1: "<|chan",
            2: "nel>thought\nstep 1",
            3: " and step 2<chan",
            4: "nel|>",
            5: "done",
        }
        tokenizer = GemmaTokenizer(token_map)
        session = Gemma4OutputParserSession(tokenizer)

        parts = []
        for token_id in [1, 2, 3, 4, 5]:
            parts.append(session.process_token(token_id).stream_text)
        parts.append(session.finalize().stream_text)

        text = "".join(parts)
        assert text == "<think>step 1 and step 2</think>done"
        assert "<|channel>thought" not in text
        assert "<channel|>" not in text

    def test_suppresses_turn_end_marker(self):
        token_map = {
            1: "<|channel>thought\n",
            2: "reasoning",
            3: "<channel|>",
            4: "answer",
            5: "<turn|>",
        }
        tokenizer = GemmaTokenizer(token_map)
        session = Gemma4OutputParserSession(tokenizer)

        parts = []
        for token_id in [1, 2, 3, 4, 5]:
            result = session.process_token(token_id)
            parts.append(result.stream_text)
            assert "<turn|>" not in result.stream_text
            assert "<turn|>" not in result.visible_text
        parts.append(session.finalize().stream_text)

        text = "".join(parts)
        assert text == "<think>reasoning</think>answer"
        assert "<turn|>" not in text

    def test_stray_close_marker_outside_thought_dropped(self):
        """A bare ``<channel|>`` after the thought block already closed must
        not leak into visible content. Models occasionally emit one in long
        multi-turn contexts and the SDK rejects it as raw markup."""
        token_map = {
            1: "<|channel>thought\n",
            2: "reasoning",
            3: "<channel|>",
            4: "answer",
            5: "<channel|>",
            6: "more",
        }
        tokenizer = GemmaTokenizer(token_map)
        session = Gemma4OutputParserSession(tokenizer)

        parts = []
        for token_id in [1, 2, 3, 4, 5, 6]:
            parts.append(session.process_token(token_id).stream_text)
        parts.append(session.finalize().stream_text)

        text = "".join(parts)
        assert text == "<think>reasoning</think>answermore"
        assert "<channel|>" not in text

    def test_prefilled_thought_closes_before_visible_content(self):
        """A prompt-side opener must seed the parser before generation.

        Gemma 4 tool continuations start generation inside the thought
        channel, so the generated stream contains only the body, close marker,
        and visible answer.
        """
        token_map = {
            1: "reasoning",
            2: "<channel|>",
            3: "answer",
        }
        tokenizer = GemmaTokenizer(token_map)
        session = Gemma4OutputParserSession(tokenizer)
        session.notify_prefilled_thought()

        parts = []
        for token_id in [1, 2, 3]:
            parts.append(session.process_token(token_id).stream_text)
        parts.append(session.finalize().stream_text)

        assert "".join(parts) == "reasoning</think>answer"

    def test_stray_open_marker_inside_thought_dropped(self):
        """A nested ``<|channel>thought\\n`` while already inside a thought
        block must not re-emit ``<think>``. The block stays open until the
        first matching close marker."""
        token_map = {
            1: "<|channel>thought\n",
            2: "step 1",
            3: "<|channel>thought\n",
            4: "step 2",
            5: "<channel|>",
            6: "answer",
        }
        tokenizer = GemmaTokenizer(token_map)
        session = Gemma4OutputParserSession(tokenizer)

        parts = []
        for token_id in [1, 2, 3, 4, 5, 6]:
            parts.append(session.process_token(token_id).stream_text)
        parts.append(session.finalize().stream_text)

        text = "".join(parts)
        assert text == "<think>step 1step 2</think>answer"
        assert text.count("<think>") == 1
        assert text.count("</think>") == 1

    def test_tool_call_markers_pass_through(self):
        """Tool-call markup must reach the buffered output text untouched so
        ``parse_tool_calls`` can extract the call. ``ToolCallStreamFilter``
        downstream is responsible for removing it from stream deltas."""
        token_map = {
            1: "<|channel>thought\n",
            2: "calling",
            3: "<channel|>",
            4: "<|tool_call>",
            5: "call:bash{cmd:ls}",
            6: "<tool_call|>",
            7: "done",
        }
        tokenizer = GemmaTokenizer(token_map)
        session = Gemma4OutputParserSession(tokenizer)

        stream_parts = []
        visible_parts = []
        for token_id in [1, 2, 3, 4, 5, 6, 7]:
            result = session.process_token(token_id)
            stream_parts.append(result.stream_text)
            visible_parts.append(result.visible_text)
        final = session.finalize()
        stream_parts.append(final.stream_text)
        visible_parts.append(final.visible_text)

        stream_text = "".join(stream_parts)
        visible_text = "".join(visible_parts)
        assert stream_text == visible_text
        assert "<|tool_call>" in stream_text
        assert "<tool_call|>" in stream_text
        assert "call:bash{cmd:ls}" in stream_text

    def test_spm_fallback_buffers_split_utf8(self, tmp_path):
        _write_json(tmp_path / "tokenizer.json", {"decoder": _spm_decoder()})
        session = Gemma4OutputParserSession(
            ByteFallbackTokenizer(),
            model_path=tmp_path,
        )

        parts = []
        for token_id in [1, 2, 3]:
            parts.append(session.process_token(token_id).stream_text)
        parts.append(session.finalize().stream_text)

        text = "".join(parts)
        assert text == "\uc7a0"
        assert "\ufffd" not in text


class TestOutputParserFactory:
    def test_detects_deepseek_v4_by_config(self):
        tokenizer = DeepSeekV4Tokenizer({1: "x"})
        factory = detect_output_parser(
            "DeepSeek-V4-Flash-oQ4e",
            tokenizer,
            {"model_type": "deepseek_v4"},
        )

        assert factory is not None
        assert factory.kind == "deepseek_v4"

    def test_deepseek_v4_stops_at_first_dsml_tool_block(self):
        tokenizer = DeepSeekV4Tokenizer(
            {
                1: "Before ",
                2: "<｜DSML｜tool",
                3: '_calls>\n<｜DSML｜invoke name="Bash">\n',
                4: '<｜DSML｜parameter name="command" string="true">ls</｜DSML｜parameter>\n'
                "</｜DSML｜invoke>\n",
                5: "</｜DSML｜tool_calls>",
            }
        )
        factory = detect_output_parser(
            "DeepSeek-V4-Flash-oQ4e",
            tokenizer,
            {"model_type": "deepseek_v4"},
        )
        session = factory.create_session(tokenizer)

        stream = []
        visible = []
        stop_seen = False
        for token_id in [1, 2, 3, 4, 5]:
            result = session.process_token(token_id)
            stream.append(result.stream_text)
            visible.append(result.visible_text)
            stop_seen = stop_seen or result.is_stop
            assert result.record_token is True

        final = session.finalize()
        stream.append(final.stream_text)
        visible.append(final.visible_text)

        assert stop_seen is True
        assert "".join(stream) == "Before "
        assert "".join(visible) == "Before "
        assert final.finish_reason == "tool_calls"
        assert len(final.tool_calls) == 1
        assert final.tool_calls[0]["name"] == "Bash"
        assert json.loads(final.tool_calls[0]["arguments"]) == {"command": "ls"}

    def test_deepseek_v4_drops_text_after_tool_end_in_same_token(self):
        tokenizer = DeepSeekV4Tokenizer(
            {
                1: '<｜DSML｜tool_calls>\n<｜DSML｜invoke name="Bash">\n',
                2: '<｜DSML｜parameter name="command" string="true">ls</｜DSML｜parameter>\n'
                "</｜DSML｜invoke>\n",
                3: "</｜DSML｜tool_calls>\n"
                '<｜DSML｜parameter name="command" string="true">pwd</｜DSML｜parameter>',
            }
        )
        factory = detect_output_parser(
            "DeepSeek-V4-Flash-oQ4e",
            tokenizer,
            {"model_type": "deepseek_v4"},
        )
        session = factory.create_session(tokenizer)

        stream = []
        stop_seen = False
        for token_id in [1, 2, 3]:
            result = session.process_token(token_id)
            stream.append(result.stream_text)
            stop_seen = stop_seen or result.is_stop

        final = session.finalize()
        stream.append(final.stream_text)

        assert stop_seen is True
        assert "".join(stream) == ""
        assert final.finish_reason == "tool_calls"
        assert len(final.tool_calls) == 1
        assert json.loads(final.tool_calls[0]["arguments"]) == {"command": "ls"}

    def test_detects_minimax_m3_by_config(self):
        tokenizer = CohereTokenizer({1: "x"})
        factory = detect_output_parser(
            "MiniMax-M3-4bit",
            tokenizer,
            {"model_type": "minimax_m3_vl"},
        )

        assert factory is not None
        assert factory.kind == "minimax_m3"

    def test_minimax_m3_parser_extracts_tool_calls(self, monkeypatch):
        module = types.ModuleType("mlx_vlm.tools.parsers.minimax_m3")

        def parse_tool_call(text):
            assert "lookup" in text
            return {"name": "lookup", "arguments": {"query": "mlx"}}

        module.parse_tool_call = parse_tool_call
        monkeypatch.setitem(sys.modules, "mlx_vlm.tools.parsers.minimax_m3", module)

        start = "]<]minimax[>[<tool_call>"
        end = "]<]minimax[>[</tool_call>"
        tokenizer = CohereTokenizer(
            {
                1: "before ",
                2: start,
                3: ']<]minimax[>[<invoke name="lookup">',
                4: "]<]minimax[>[</invoke>",
                5: end,
                6: " after",
            }
        )
        factory = detect_output_parser(
            "MiniMax-M3-4bit",
            tokenizer,
            {"model_type": "minimax_m3_vl"},
        )
        session = factory.create_session(tokenizer)

        visible = []
        stream = []
        for token_id in [1, 2, 3, 4, 5, 6]:
            result = session.process_token(token_id)
            stream.append(result.stream_text)
            visible.append(result.visible_text)
        final = session.finalize()

        assert "".join(stream) == "before  after"
        assert start not in "".join(stream)
        assert "".join(visible) + final.visible_text == "before  after"
        assert final.tool_calls == [{"name": "lookup", "arguments": '{"query":"mlx"}'}]
        assert final.finish_reason == "tool_calls"

    def test_minimax_m3_parser_flags_a_call_it_cannot_parse(self, monkeypatch):
        module = types.ModuleType("mlx_vlm.tools.parsers.minimax_m3")

        def parse_tool_call(text):
            raise ValueError("MiniMax M3 tool invocation has invalid tag")

        module.parse_tool_call = parse_tool_call
        monkeypatch.setitem(sys.modules, "mlx_vlm.tools.parsers.minimax_m3", module)
        ns = "]<]minimax[>["
        tokenizer = CohereTokenizer(
            {
                1: "Let me validate the policy.",
                2: f'{ns}<tool_call>{ns}<invoke name="validate">{ns}</invoke>'
                f"{ns}</tool_call>",
            }
        )
        factory = detect_output_parser(
            "MiniMax-M3-4bit",
            tokenizer,
            {"model_type": "minimax_m3_vl"},
        )
        session = factory.create_session(tokenizer)
        for token_id in (1, 2):
            session.process_token(token_id)

        assert session.finalize().tool_call_failed

    @pytest.mark.parametrize(
        "key", ["ec2:ResourceTag/lab:managed", "/index.html", "Order Date"]
    )
    def test_minimax_m3_parser_keeps_any_argument_key(self, key):
        ns = "]<]minimax[>["
        tokenizer = CohereTokenizer(
            {
                1: f'{ns}<tool_call>{ns}<invoke name="save">{ns}<files>'
                f"{ns}<{key}>x{ns}</{key}>{ns}</files>{ns}</invoke>{ns}</tool_call>"
            }
        )
        factory = detect_output_parser(
            "MiniMax-M3-4bit",
            tokenizer,
            {"model_type": "minimax_m3_vl"},
        )
        session = factory.create_session(tokenizer)
        session.process_token(1)

        final = session.finalize()

        assert final.finish_reason == "tool_calls"
        assert json.loads(final.tool_calls[0]["arguments"]) == {"files": {key: "x"}}

    def test_minimax_m3_parser_normalizes_thinking_and_strips_eos(self):
        tokenizer = CohereTokenizer(
            {
                1: "<mm:think>",
                2: "reasoning",
                3: "</mm:think>",
                4: "Answer",
                5: "[e~[",
                6: "]!d~[",
            }
        )
        factory = detect_output_parser(
            "MiniMax-M3-4bit",
            tokenizer,
            {"model_type": "minimax_m3_vl"},
        )
        session = factory.create_session(tokenizer)

        stream = []
        visible = []
        stop_seen = False
        record_flags = []
        for token_id in [1, 2, 3, 4, 6, 5]:
            result = session.process_token(token_id)
            stream.append(result.stream_text)
            visible.append(result.visible_text)
            stop_seen = stop_seen or result.is_stop
            record_flags.append(result.record_token)
        final = session.finalize()
        stream.append(final.stream_text)
        visible.append(final.visible_text)

        assert "".join(stream) == "<think>reasoning</think>Answer"
        assert "".join(visible) == "<think>reasoning</think>Answer"
        assert stop_seen is True
        assert record_flags[-1] is False

    def test_minimax_m3_factory_exposes_native_thinking_markers(self):
        tokenizer = CohereTokenizer({})
        tokenizer.convert_tokens_to_ids = lambda text: {
            "[e~[": 200020,
            "<mm:think>": 200059,
            "</mm:think>": 200060,
        }.get(text, -1)
        tokenizer.unk_token_id = -1

        factory = detect_output_parser(
            "MiniMax-M3-4bit",
            tokenizer,
            {"model_type": "minimax_m3_vl"},
        )

        assert factory.thinking_start_text == "<mm:think>"
        assert factory.thinking_start_output_text == "<think>"
        assert factory.thinking_end_text == "</mm:think>"
        assert factory.stop_token_ids == {200020}

    def test_detects_gemma4(self):
        tokenizer = GemmaTokenizer({1: "x"})
        factory = detect_output_parser(
            "google/gemma-4b",
            tokenizer,
            {"model_type": "gemma4"},
        )

        assert factory is not None
        assert factory.kind == "gemma4"
        assert factory.thinking_start_text == "<|channel>thought"
        assert factory.thinking_start_output_text == "<think>"
        assert factory.thinking_end_text == "<channel|>"

    def test_session_receives_model_path_when_provided(self, monkeypatch):
        """Since #2178 the scheduler's model_name is a display id, so the
        filesystem path must reach parser sessions via model_path."""
        import omlx.adapter.output_parser as output_parser_module

        seen = {}

        class RecordingSession:
            def __init__(self, tokenizer, model_path=None):
                seen["model_path"] = model_path

        monkeypatch.setattr(
            output_parser_module, "MiniMaxM3OutputParserSession", RecordingSession
        )
        tokenizer = CohereTokenizer({})
        tokenizer.convert_tokens_to_ids = lambda text: -1
        tokenizer.unk_token_id = -1

        factory = detect_output_parser(
            "MiniMax-M3-4bit",
            tokenizer,
            {"model_type": "minimax_m3_vl"},
            model_path="/models/minimax-m3",
        )
        factory.create_session(tokenizer)
        assert seen["model_path"] == "/models/minimax-m3"

    def test_session_falls_back_to_model_name_without_model_path(self, monkeypatch):
        """dflash/vlm engines pass their filesystem path as model_name and no
        model_path, so the session fallback must keep using model_name."""
        import omlx.adapter.output_parser as output_parser_module

        seen = {}

        class RecordingSession:
            def __init__(self, tokenizer, model_path=None):
                seen["model_path"] = model_path

        monkeypatch.setattr(
            output_parser_module, "MiniMaxM3OutputParserSession", RecordingSession
        )
        tokenizer = CohereTokenizer({})
        tokenizer.convert_tokens_to_ids = lambda text: -1
        tokenizer.unk_token_id = -1

        factory = detect_output_parser(
            "/models/MiniMax-M3-4bit",
            tokenizer,
            {"model_type": "minimax_m3_vl"},
        )
        factory.create_session(tokenizer)
        assert seen["model_path"] == "/models/MiniMax-M3-4bit"

    def test_detects_gemma4_unified_by_config(self):
        tokenizer = GemmaTokenizer({1: "x"})
        factory = detect_output_parser(
            "some-model",
            tokenizer,
            {"model_type": "gemma4_unified"},
        )

        assert factory is not None
        assert factory.kind == "gemma4"

    def test_harmony_wrapper_regression(self):
        encoding = load_harmony_gpt_oss_encoding()
        tokenizer = HarmonyTokenizer(encoding)
        factory = detect_output_parser(
            "gpt-oss-20b",
            tokenizer,
            {"model_type": "gpt_oss"},
        )

        assert factory is not None
        assert factory.kind == "harmony"

        session = factory.create_session(tokenizer)
        tokens = encoding.encode(
            "<|channel|>analysis<|message|>thinking<|end|>"
            "<|start|>assistant<|channel|>final<|message|>Answer<|return|>",
            allowed_special="all",
        )

        stream = []
        visible = []
        saw_stop = False
        for token in tokens:
            result = session.process_token(token)
            stream.append(result.stream_text)
            visible.append(result.visible_text)
            saw_stop = saw_stop or result.is_stop
        final = session.finalize()
        stream.append(final.stream_text)
        visible.append(final.visible_text)

        assert saw_stop is True
        assert "<think>\n" in "".join(stream)
        assert "</think>\n" in "".join(stream)
        assert "".join(visible) == "Answer"

    def test_harmony_non_streaming_preserves_reasoning(self):
        """Non-streaming output_text retains analysis-channel reasoning."""
        from omlx.api.thinking import extract_thinking

        encoding = load_harmony_gpt_oss_encoding()
        tokenizer = HarmonyTokenizer(encoding)
        factory = detect_output_parser(
            "gpt-oss-20b",
            tokenizer,
            {"model_type": "gpt_oss"},
        )
        session = factory.create_session(tokenizer)

        tokens = encoding.encode(
            "<|channel|>analysis<|message|>Let me think about this<|end|>"
            "<|start|>assistant<|channel|>final<|message|>Four<|return|>",
            allowed_special="all",
        )

        visible_parts = []
        for token in tokens:
            result = session.process_token(token)
            visible_parts.append(result.visible_text)

        final = session.finalize()
        visible_parts.append(final.visible_text)

        # Mirror scheduler aggregation: prepend any parser-provided prefix
        # to the accumulated visible_text before exposing as output_text.
        prefix = getattr(final, "output_text_prefix", "")
        output_text = prefix + "".join(visible_parts)

        thinking, content = extract_thinking(output_text)
        assert thinking == "Let me think about this"
        assert content == "Four"

    @staticmethod
    def _labeled_json_tools(template, parser=json_tools.parse_tool_call):
        tokenizer = TokenizerWrapper.__new__(TokenizerWrapper)
        tokenizer._tokenizer = SimpleNamespace(
            chat_template=template,
            encode=lambda text, **kwargs: list(text.encode()),
        )
        tokenizer._chat_template = None
        tokenizer._tool_parser = parser
        tokenizer._tool_call_start = "<tool_call>"
        tokenizer._tool_call_end = "</tool_call>"
        tokenizer._tool_call_start_tokens = (1,)
        tokenizer._tool_call_end_tokens = (2,)
        return tokenizer

    @pytest.mark.parametrize(
        "template, expected",
        [
            ("<tool_call>\n<function=", "qwen3_coder"),
            # MiMo: no newline, so MLX-LM alone infers json_tools (#4933).
            ("'<tool_call><function=' ~ tool_call.name ~ '>'", "qwen3_coder"),
            ("<arg_key>", "glm47"),
            ("[TOOL_CALLS]", "mistral"),  # Empty end marker.
        ],
    )
    def test_json_tools_label_follows_template_grammar(self, template, expected):
        tokenizer = self._labeled_json_tools(template)
        detect_output_parser("model", tokenizer)

        assert tokenizer.tool_parser.__module__ == f"mlx_lm.tool_parsers.{expected}"
        start, end = tokenizer.tool_call_start, tokenizer.tool_call_end
        assert tokenizer.tool_call_start_tokens == tuple(start.encode())
        assert tokenizer.tool_call_end_tokens == tuple(end.encode())

    @pytest.mark.parametrize(
        "template, parser, renderer",
        [
            ("<tool_call>tool_call.name", json_tools.parse_tool_call, None),
            ("<arg_key>", qwen3_coder.parse_tool_call, None),
            ("<arg_key>", json_tools.parse_tool_call, lambda *args: ""),
        ],
        ids=["json-template", "specific-label", "custom-renderer"],
    )
    def test_tool_parser_kept_without_template_conflict(
        self, template, parser, renderer
    ):
        tokenizer = self._labeled_json_tools(template, parser)
        tokenizer._chat_template = renderer
        detect_output_parser("model", tokenizer)

        assert tokenizer.tool_parser is parser


class InklingTokenizer:
    def __init__(self, token_map: dict[int, str]):
        self._token_map = token_map
        self._reverse = {v: k for k, v in token_map.items()}

    def convert_tokens_to_ids(self, token: str) -> int | None:
        return self._reverse.get(token)

    def encode(self, text: str, add_special_tokens: bool = False):
        return [self._reverse[text]] if text in self._reverse else [0, 1]

    def decode(self, token_ids, skip_special_tokens: bool = True):
        return "".join(self._token_map[token_id] for token_id in token_ids)

    @property
    def detokenizer(self):
        return FakeDetokenizer(lambda token_id: self._token_map[token_id])


class TestInklingOutputParserSession:
    def _factory(self, token_map):
        tokenizer = InklingTokenizer(token_map)
        factory = detect_output_parser(
            "inkling-small",
            tokenizer,
            {"model_type": "inkling_mm_model"},
        )
        assert factory is not None
        assert factory.kind == "inkling"
        return tokenizer, factory

    def _run(self, session, token_ids):
        stream, visible, stopped = [], [], False
        for token_id in token_ids:
            result = session.process_token(token_id)
            stream.append(result.stream_text)
            visible.append(result.visible_text)
            if result.is_stop:
                stopped = True
                break
        final = session.finalize()
        stream.append(final.stream_text)
        visible.append(final.visible_text)
        return "".join(stream), "".join(visible), stopped, final

    def _parse_tool_call_payload(self, payload):
        token_map = {
            1: "<|content_invoke_tool_json|>",
            2: payload,
            3: "<|end_message|>",
            4: "<|content_model_end_sampling|>",
        }
        tokenizer, factory = self._factory(token_map)
        session = factory.create_session(tokenizer)
        _, _, stopped, final = self._run(session, [1, 2, 3, 4])
        assert stopped
        return final

    def test_thinking_then_text(self):
        token_map = {
            1: "<|content_thinking|>",
            2: "let me ",
            3: "reason",
            4: "<|end_message|>",
            5: "<|message_model|>",
            6: "<|content_text|>",
            7: "Answer",
            8: "<|content_model_end_sampling|>",
        }
        tokenizer, factory = self._factory(token_map)
        session = factory.create_session(tokenizer)
        stream, visible, stopped, final = self._run(session, [1, 2, 3, 4, 5, 6, 7, 8])

        assert stream == "<think>let me reason</think>Answer"
        assert visible == stream
        assert stopped
        assert final.tool_calls == []
        assert 8 in factory.stop_token_ids

    def test_tool_call_suppressed_and_parsed(self):
        token_map = {
            1: "<|content_thinking|>",
            2: "need weather",
            3: "<|end_message|>",
            4: "<|message_model|>",
            5: "get_weather",
            6: "<|content_invoke_tool_json|>",
            7: '{"name":"get_weather","args":{"city":"Seoul"}}',
            8: "<|end_message|>",
            9: "<|content_model_end_sampling|>",
        }
        tokenizer, factory = self._factory(token_map)
        session = factory.create_session(tokenizer)
        stream, visible, stopped, final = self._run(
            session, [1, 2, 3, 4, 5, 6, 7, 8, 9]
        )

        assert stream == "<think>need weather</think>"
        assert visible == stream
        assert stopped
        assert len(final.tool_calls) == 1
        assert final.tool_calls[0]["name"] == "get_weather"
        assert json.loads(final.tool_calls[0]["arguments"]) == {"city": "Seoul"}
        assert final.finish_reason == "tool_calls"

    def test_tool_call_accepts_json_encoded_arguments(self):
        arguments = {
            "city": "Chicago",
            "guests": {"adults": 2, "children": 1},
        }
        payload = json.dumps(
            {
                "name": "book_hotel",
                "arguments": json.dumps(arguments, separators=(",", ":")),
            },
            separators=(",", ":"),
        )

        final = self._parse_tool_call_payload(payload)

        assert final.tool_calls[0]["name"] == "book_hotel"
        assert json.loads(final.tool_calls[0]["arguments"]) == arguments
        assert final.finish_reason == "tool_calls"

    def test_tool_call_repairs_missing_outer_brace(self):
        arguments = {
            "city": "Chicago",
            "guests": {"adults": 2, "children": 1},
        }
        payload = json.dumps(
            {"name": "book_hotel", "args": arguments},
            separators=(",", ":"),
        )[:-1]

        final = self._parse_tool_call_payload(payload)

        assert final.tool_calls[0]["name"] == "book_hotel"
        assert json.loads(final.tool_calls[0]["arguments"]) == arguments
        assert final.finish_reason == "tool_calls"

    def test_truncated_tool_call_ignores_braces_inside_strings(self):
        for text in ("open { brace", "close } brace", 'quoted "} brace'):
            payload = json.dumps(
                {"name": "write", "args": {"text": text}},
                separators=(",", ":"),
            )[:-1]

            final = self._parse_tool_call_payload(payload)

            assert len(final.tool_calls) == 1, text
            assert json.loads(final.tool_calls[0]["arguments"]) == {"text": text}
            assert final.finish_reason == "tool_calls"

    def test_partial_marker_across_tokens(self):
        token_map = {
            1: "<|content_",
            2: "text|>an",
            3: "swer<|end_",
            4: "message|>",
        }
        tokenizer, factory = self._factory(token_map)
        session = factory.create_session(tokenizer)
        stream, visible, stopped, final = self._run(session, [1, 2, 3, 4])

        assert visible == "answer"
        assert "<|content_text|>" not in stream
        assert not stopped

    def test_unterminated_thinking_closed_at_finalize(self):
        token_map = {
            1: "<|content_thinking|>",
            2: "half a thought",
        }
        tokenizer, factory = self._factory(token_map)
        session = factory.create_session(tokenizer)
        stream, visible, stopped, final = self._run(session, [1, 2])

        assert stream == "<think>half a thought</think>"
        assert visible == stream

    def test_non_inkling_models_unaffected(self):
        tokenizer = InklingTokenizer({0: "a", 1: "b"})
        factory = detect_output_parser(
            "llama-3-8b",
            tokenizer,
            {"model_type": "llama"},
        )
        assert factory is None


class TestMuseGlimmerOutputParserSession:
    """Muse Glimmer channel protocol: <|start|>role to=X<|message|>body."""

    def _factory(self, token_map, model_config=None):
        tokenizer = InklingTokenizer(token_map)
        factory = detect_output_parser(
            "Muse-Glimmer-30B",
            tokenizer,
            model_config or {"model_type": "muse_glimmer"},
        )
        assert factory is not None
        assert factory.kind == "muse_glimmer"
        return tokenizer, factory

    def _run(self, session, token_ids):
        stream, visible, stopped = [], [], False
        for token_id in token_ids:
            result = session.process_token(token_id)
            stream.append(result.stream_text)
            visible.append(result.visible_text)
            if result.is_stop:
                stopped = True
                break
        final = session.finalize()
        stream.append(final.stream_text)
        visible.append(final.visible_text)
        return "".join(stream), "".join(visible), stopped, final

    def test_reasoning_then_answer(self):
        token_map = {
            1: " to=self",
            2: "<|message|>",
            3: "let me ",
            4: "reason",
            5: "<|eom|>",
            6: "<|start|>",
            7: "assistant to=user",
            8: "<|message|>",
            9: "Paris.",
            10: "<|eot|>",
            11: "<|end_of_text|>",
        }
        tokenizer, factory = self._factory(token_map)
        session = factory.create_session(tokenizer)
        stream, visible, stopped, final = self._run(
            session, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        )

        assert stream == "<think>let me reason</think>Paris."
        assert visible == stream
        assert stopped
        assert final.tool_calls == []
        assert 10 in factory.stop_token_ids
        assert 11 in factory.stop_token_ids

    def test_bare_answer_without_recipient(self):
        token_map = {
            1: "<|message|>",
            2: "Hello",
            3: "<|eot|>",
        }
        tokenizer, factory = self._factory(token_map)
        session = factory.create_session(tokenizer)
        stream, visible, stopped, final = self._run(session, [1, 2, 3])

        assert stream == "Hello"
        assert visible == "Hello"
        assert stopped
        assert final.tool_calls == []

    def test_tool_call_suppressed_and_parsed(self):
        token_map = {
            1: " to=self",
            2: "<|message|>",
            3: "need weather",
            4: "<|eom|>",
            5: "<|start|>",
            6: "assistant to=get_weather",
            7: "<|message|>",
            8: (
                '<atem:function_calls>\n<atem:invoke name="get_weather">\n'
                '<atem:parameter name="city">Seoul</atem:parameter>\n'
                '<atem:parameter name="days">3</atem:parameter>\n'
                "</atem:invoke>\n</atem:function_calls>"
            ),
            9: "<|eot|>",
        }
        tokenizer, factory = self._factory(token_map)
        session = factory.create_session(tokenizer)
        stream, visible, stopped, final = self._run(
            session, [1, 2, 3, 4, 5, 6, 7, 8, 9]
        )

        assert stream == "<think>need weather</think>"
        assert visible == stream
        assert stopped
        assert len(final.tool_calls) == 1
        assert final.tool_calls[0]["name"] == "get_weather"
        assert json.loads(final.tool_calls[0]["arguments"]) == {
            "city": "Seoul",
            "days": 3,
        }
        assert final.finish_reason == "tool_calls"

    def test_tool_call_first_turn_without_leading_space(self):
        # The streaming detokenizer strips the leading space off the first
        # segment of a generation, so a turn that opens directly with a tool
        # call (no to=self message first — typical right after a tool-error
        # result) reaches the parser as "to=bash..." with nothing between it
        # and the synthetic "<|start|>assistant" prepend at finalize.
        token_map = {
            1: "to=bash",
            2: "<|message|>",
            3: (
                '<atem:function_calls>\n<atem:invoke name="bash">\n'
                "<atem:parameter name=\"command\">ls -la /tmp/reports"
                "</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"
            ),
            4: "<|eot|>",
        }
        tokenizer, factory = self._factory(token_map)
        session = factory.create_session(tokenizer)
        stream, visible, stopped, final = self._run(session, [1, 2, 3, 4])

        assert visible == ""
        assert stopped
        assert len(final.tool_calls) == 1
        assert final.tool_calls[0]["name"] == "bash"
        assert json.loads(final.tool_calls[0]["arguments"]) == {
            "command": "ls -la /tmp/reports"
        }
        assert final.finish_reason == "tool_calls"

    def test_multiple_tool_calls_across_messages(self):
        token_map = {
            1: " to=alpha",
            2: "<|message|>",
            3: (
                '<atem:function_calls>\n<atem:invoke name="alpha">\n'
                '<atem:parameter name="x">1</atem:parameter>\n'
                "</atem:invoke>\n</atem:function_calls>"
            ),
            4: "<|eom|>",
            5: "<|start|>",
            6: "assistant to=beta",
            7: "<|message|>",
            8: (
                '<atem:function_calls>\n<atem:invoke name="beta">\n'
                '<atem:parameter name="y">2</atem:parameter>\n'
                "</atem:invoke>\n</atem:function_calls>"
            ),
            9: "<|eot|>",
        }
        tokenizer, factory = self._factory(token_map)
        session = factory.create_session(tokenizer)
        stream, visible, stopped, final = self._run(
            session, [1, 2, 3, 4, 5, 6, 7, 8, 9]
        )

        assert stream == ""
        assert visible == ""
        assert stopped
        assert [c["name"] for c in final.tool_calls] == ["alpha", "beta"]

    def test_atem_value_typing_without_schema(self):
        token_map = {
            1: " to=fn",
            2: "<|message|>",
            3: (
                '<atem:function_calls>\n<atem:invoke name="fn">\n'
                '<atem:parameter name="count">42</atem:parameter>\n'
                '<atem:parameter name="flag">true</atem:parameter>\n'
                '<atem:parameter name="nothing">null</atem:parameter>\n'
                '<atem:parameter name="obj">{"a": 1}</atem:parameter>\n'
                '<atem:parameter name="text">multi\nline "quoted"\n</atem:parameter>\n'
                "</atem:invoke>\n</atem:function_calls>"
            ),
            4: "<|eot|>",
        }
        tokenizer, factory = self._factory(token_map)
        session = factory.create_session(tokenizer)
        _, _, stopped, final = self._run(session, [1, 2, 3, 4])

        assert stopped
        args = json.loads(final.tool_calls[0]["arguments"])
        assert args["count"] == 42
        assert args["flag"] is True
        assert args["nothing"] is None
        assert args["obj"] == {"a": 1}
        assert args["text"] == 'multi\nline "quoted"\n'

    @pytest.mark.parametrize(
        "schema",
        [
            {"type": ["string", "null"]},
            {"anyOf": [{"type": "string"}, {"type": "null"}]},
            {"oneOf": [{"type": "null"}, {"type": "string"}]},
        ],
    )
    def test_atem_nullable_strings_keep_their_text(self, schema):
        token_map = {
            1: " to=lookup",
            2: "<|message|>",
            3: (
                '<atem:function_calls>\n<atem:invoke name="lookup">\n'
                '<atem:parameter name="zip">12345</atem:parameter>\n'
                '<atem:parameter name="label">true</atem:parameter>\n'
                '<atem:parameter name="version"> 1.0 </atem:parameter>\n'
                '<atem:parameter name="note">null</atem:parameter>\n'
                "</atem:invoke>\n</atem:function_calls>"
            ),
            4: "<|eot|>",
        }
        properties = {key: schema for key in ("zip", "label", "version", "note")}
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "parameters": {"type": "object", "properties": properties},
                },
            }
        ]
        tokenizer, factory = self._factory(token_map)
        session = factory.create_session_with_tools(tokenizer, tools)
        _, _, stopped, final = self._run(session, [1, 2, 3, 4])
        assert stopped
        assert final.tool_calls[0]["arguments"] == (
            '{"zip":"12345","label":"true","version":" 1.0 ","note":null}'
        )

    def test_atem_schema_keeps_numeric_strings(self):
        token_map = {
            1: " to=get_weather",
            2: "<|message|>",
            3: (
                '<atem:function_calls>\n<atem:invoke name="get_weather">\n'
                '<atem:parameter name="zip">04524</atem:parameter>\n'
                '<atem:parameter name="days">3</atem:parameter>\n'
                '<atem:parameter name="timeout_ms">120000</atem:parameter>\n'
                '<atem:parameter name="retry_ms">60000.0</atem:parameter>\n'
                '<atem:parameter name="chat_id">9007199254740993.0</atem:parameter>\n'
                '<atem:parameter name="ratio">.5</atem:parameter>\n'
                '<atem:parameter name="opt_ms">60000.0</atem:parameter>\n'
                '<atem:parameter name="any_ms">3.0</atem:parameter>\n'
                '<atem:parameter name="version">1.0</atem:parameter>\n'
                "</atem:invoke>\n</atem:function_calls>"
            ),
            4: "<|eot|>",
        }
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "zip": {"type": "string"},
                            "days": {"type": "integer"},
                            "timeout_ms": {"type": "number"},
                            "retry_ms": {"type": "number"},
                            "chat_id": {"type": "number"},
                            "ratio": {"type": "number"},
                            "opt_ms": {"type": ["number", "null"]},
                            "any_ms": {
                                "anyOf": [{"type": "integer"}, {"type": "null"}]
                            },
                            "version": {"type": ["string", "number"]},
                        },
                    },
                },
            }
        ]
        tokenizer, factory = self._factory(token_map)
        assert factory.create_session_with_tools is not None
        session = factory.create_session_with_tools(tokenizer, tools)
        _, _, stopped, final = self._run(session, [1, 2, 3, 4])

        assert stopped
        assert final.tool_calls[0]["arguments"] == (
            '{"zip":"04524","days":3,"timeout_ms":120000,"retry_ms":60000,'
            '"chat_id":9007199254740993,"ratio":0.5,"opt_ms":60000,"any_ms":3,'
            '"version":1.0}'
        )

    @pytest.mark.parametrize(
        ("emitted", "expected"),
        [
            ("bash.bash", "bash"),
            ("bash.command", "bash.command"),
            ("bash.", "bash"),
            ("functions.bash", "bash"),
            ("dup.dup", "dup.dup"),
        ],
    )
    def test_dotted_name_maps_to_registered_bare_tool(self, emitted, expected):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "parameters": {
                        "type": "object",
                        "properties": {"command": {"type": "string"}},
                    },
                },
            }
            for name in ("bash", "dup", "dup.dup")
        ]
        token_map = {
            1: f"to={emitted}",
            2: "<|message|>",
            3: (
                f'<atem:function_calls>\n<atem:invoke name="{emitted}">\n'
                '<atem:parameter name="command">007</atem:parameter>\n'
                "</atem:invoke>\n</atem:function_calls>"
            ),
            4: "<|eot|>",
        }
        tokenizer, factory = self._factory(token_map)
        session = factory.create_session_with_tools(tokenizer, tools)
        *_, final = self._run(session, [1, 2, 3, 4])

        assert [call["name"] for call in final.tool_calls] == [expected]
        if expected == "bash":
            assert json.loads(final.tool_calls[0]["arguments"]) == {"command": "007"}

    def test_marker_split_across_tokens(self):
        token_map = {
            1: " to=self",
            2: "<|message|>",
            3: "thinking",
            4: "<|eo",
            5: "m|>",
            6: "<|start|>",
            7: "assistant to=user",
            8: "<|message|>",
            9: "done",
            10: "<|eot|>",
        }
        tokenizer, factory = self._factory(token_map)
        session = factory.create_session(tokenizer)
        stream, visible, stopped, final = self._run(
            session, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        )

        assert stream == "<think>thinking</think>done"
        assert visible == stream
        assert stopped

    def test_unterminated_thinking_closed_at_finalize(self):
        token_map = {
            1: " to=self",
            2: "<|message|>",
            3: "still going",
        }
        tokenizer, factory = self._factory(token_map)
        session = factory.create_session(tokenizer)
        stream, visible, stopped, final = self._run(session, [1, 2, 3])

        assert stream == "<think>still going</think>"
        assert visible == stream
        assert not stopped

    def test_namespaced_recipient_is_tool(self):
        token_map = {
            1: " to=browser.search",
            2: "<|message|>",
            3: (
                '<atem:function_calls>\n<atem:invoke name="browser.search">\n'
                '<atem:parameter name="query">weather</atem:parameter>\n'
                "</atem:invoke>\n</atem:function_calls>"
            ),
            4: "<|eot|>",
        }
        tokenizer, factory = self._factory(token_map)
        session = factory.create_session(tokenizer)
        stream, visible, stopped, final = self._run(session, [1, 2, 3, 4])

        assert stream == ""
        assert visible == ""
        assert final.tool_calls[0]["name"] == "browser.search"

    def test_commentary_is_content_before_a_tool_call(self):
        token_map = {
            1: " to=commentary",
            2: "<|message|>",
            3: "Reading the file.",
            4: "<|eom|>",
            5: "<|start|>",
            6: "assistant to=read",
            7: '<atem:invoke name="read"></atem:invoke>',
            8: "<|eot|>",
        }
        tokenizer, factory = self._factory(token_map)
        session = factory.create_session(tokenizer)
        stream, visible, _, final = self._run(session, [1, 2, 3, 4, 5, 6, 2, 7, 8])

        assert stream == visible == "Reading the file."
        assert [call["name"] for call in final.tool_calls] == ["read"]

    def test_commentary_is_separated_from_the_answer(self):
        token_map = {
            1: " to=commentary",
            2: "<|message|>",
            3: "Checking.",
            4: "<|eom|>",
            5: "<|start|>",
            6: "assistant to=user",
            7: "Done.",
            8: "<|eot|>",
        }
        tokenizer, factory = self._factory(token_map)
        session = factory.create_session(tokenizer)
        stream, visible, *_ = self._run(session, [1, 2, 3, 4, 5, 6, 2, 7, 8])

        assert stream == visible == "Checking.\n\nDone."

    @pytest.mark.parametrize("recipient", ["self", "commentary"])
    def test_atem_example_outside_tool_channel_not_parsed(self, recipient):
        token_map = {
            1: f" to={recipient}",
            2: "<|message|>",
            3: (
                "I could call it like "
                '<atem:function_calls><atem:invoke name="fake">'
                '<atem:parameter name="a">1</atem:parameter>'
                "</atem:invoke></atem:function_calls> but I will answer."
            ),
            4: "<|eom|>",
            5: "<|start|>",
            6: "assistant to=user",
            7: "<|message|>",
            8: "No tool needed.",
            9: "<|eot|>",
        }
        tokenizer, factory = self._factory(token_map)
        session = factory.create_session(tokenizer)
        _, _, stopped, final = self._run(session, [1, 2, 3, 4, 5, 6, 7, 8, 9])

        assert stopped
        assert final.tool_calls == []

    def test_atem_markup_in_user_message_warns(self, caplog):
        from omlx.adapter import muse_glimmer

        muse_glimmer._ATEM_IN_TEXT_LEAKS = 0
        token_map = {
            1: " to=user",
            2: "<|message|>",
            3: (
                'Running it: <atem:function_calls><atem:invoke name="bash">'
                '<atem:parameter name="command">ls</atem:parameter>'
                "</atem:invoke></atem:function_calls>"
            ),
            4: "<|eot|>",
        }
        tokenizer, factory = self._factory(token_map)
        session = factory.create_session(tokenizer)
        with caplog.at_level(logging.WARNING, logger="omlx.adapter.muse_glimmer"):
            _, visible, stopped, final = self._run(session, [1, 2, 3, 4])

        assert stopped
        # Diagnostic only: the markup still reaches the user as text and no
        # tool call is fabricated from the drifted header.
        assert "<atem:invoke" in visible
        assert final.tool_calls == []
        assert muse_glimmer._ATEM_IN_TEXT_LEAKS == 1
        assert any("atem:invoke" in r.message for r in caplog.records)

    def test_atem_markup_missing_recipient_warns(self, caplog):
        from omlx.adapter import muse_glimmer

        muse_glimmer._ATEM_IN_TEXT_LEAKS = 0
        token_map = {
            1: "assistant",
            2: "<|message|>",
            3: '<atem:invoke name="bash"><atem:parameter name="command">ls</atem:parameter></atem:invoke>',
            4: "<|eot|>",
        }
        tokenizer, factory = self._factory(token_map)
        session = factory.create_session(tokenizer)
        with caplog.at_level(logging.WARNING, logger="omlx.adapter.muse_glimmer"):
            _, visible, stopped, final = self._run(session, [1, 2, 3, 4])

        assert stopped
        assert "<atem:invoke" in visible
        assert final.tool_calls == []
        assert muse_glimmer._ATEM_IN_TEXT_LEAKS == 1
        assert any("recipient-less" in r.message for r in caplog.records)

    def test_atem_in_tool_and_reasoning_channels_not_counted(self, caplog):
        from omlx.adapter import muse_glimmer

        muse_glimmer._ATEM_IN_TEXT_LEAKS = 0
        token_map = {
            1: " to=self",
            2: "<|message|>",
            3: 'I could emit <atem:invoke name="fake"></atem:invoke> but will not.',
            4: "<|eom|>",
            5: "<|start|>",
            6: "assistant to=get_weather",
            7: "<|message|>",
            8: (
                '<atem:function_calls>\n<atem:invoke name="get_weather">\n'
                '<atem:parameter name="city">Seoul</atem:parameter>\n'
                "</atem:invoke>\n</atem:function_calls>"
            ),
            9: "<|eot|>",
        }
        tokenizer, factory = self._factory(token_map)
        session = factory.create_session(tokenizer)
        with caplog.at_level(logging.WARNING, logger="omlx.adapter.muse_glimmer"):
            _, _, stopped, final = self._run(session, [1, 2, 3, 4, 5, 6, 7, 8, 9])

        assert stopped
        assert final.tool_calls[0]["name"] == "get_weather"
        assert muse_glimmer._ATEM_IN_TEXT_LEAKS == 0
        assert not [r for r in caplog.records if "atem:invoke" in r.message]

    def test_atem_drift_counts_each_text_segment_across_turns(self, caplog):
        from omlx.adapter import muse_glimmer

        muse_glimmer._ATEM_IN_TEXT_LEAKS = 0
        invoke = '<atem:invoke name="bash"></atem:invoke>'
        token_map = {
            1: " to=fn",
            2: "<|message|>",
            3: '<atem:invoke name="fn"></atem:invoke>',
            4: "<|eom|>",
            5: "<|start|>",
            6: "assistant to=user",
            7: "<|message|>",
            8: f"drifted {invoke}",
            9: "<|eom|>",
            10: "<|start|>",
            11: "assistant",
            12: "<|message|>",
            13: f"drifted again {invoke}",
            14: "<|eot|>",
        }
        tokenizer, factory = self._factory(token_map)
        session = factory.create_session(tokenizer)
        with caplog.at_level(logging.WARNING, logger="omlx.adapter.muse_glimmer"):
            _, _, stopped, final = self._run(
                session, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
            )

        assert stopped
        assert [c["name"] for c in final.tool_calls] == ["fn"]
        assert muse_glimmer._ATEM_IN_TEXT_LEAKS == 2
        assert sum("atem:invoke" in r.message for r in caplog.records) == 2

    def test_atem_parallel_invokes_in_one_segment_count_once(self, caplog):
        from omlx.adapter import muse_glimmer

        muse_glimmer._ATEM_IN_TEXT_LEAKS = 0
        token_map = {
            1: " to=user",
            2: "<|message|>",
            3: (
                '<atem:invoke name="alpha"></atem:invoke>'
                '<atem:invoke name="beta"></atem:invoke>'
            ),
            4: "<|eot|>",
        }
        tokenizer, factory = self._factory(token_map)
        session = factory.create_session(tokenizer)
        with caplog.at_level(logging.WARNING, logger="omlx.adapter.muse_glimmer"):
            _, _, stopped, final = self._run(session, [1, 2, 3, 4])

        assert stopped
        assert final.tool_calls == []
        assert muse_glimmer._ATEM_IN_TEXT_LEAKS == 1
        assert sum("atem:invoke" in r.message for r in caplog.records) == 1

    def test_off_protocol_text_flushes_after_head_limit(self):
        long_text = "word " * 30  # 150 chars, no markers at all
        token_map = {1: long_text, 2: "more text"}
        tokenizer, factory = self._factory(token_map)
        session = factory.create_session(tokenizer)
        stream, visible, stopped, final = self._run(session, [1, 2])

        combined = stream
        assert long_text.strip()[:20] in combined
        assert "more text" in combined
        assert not stopped

    @pytest.mark.parametrize(
        ("model_name", "model_config"),
        [
            ("any-name", {"model_type": "muse_spark"}),
            ("Muse-Spark-Open-816B-A42B-NVFP4", None),
        ],
    )
    def test_muse_spark_uses_channel_parser(self, model_name, model_config):
        factory = detect_output_parser(model_name, InklingTokenizer({}), model_config)
        assert factory is not None
        assert factory.kind == "muse_glimmer"

    def test_text_only_muse_glimmer_uses_channel_parser(self):
        factory = detect_output_parser(
            "100", InklingTokenizer({}), {"model_type": "muse_glimmer_text"}
        )
        assert factory is not None
        assert factory.kind == "muse_glimmer"

    def test_non_muse_model_not_claimed(self):
        tokenizer = InklingTokenizer({})
        factory = detect_output_parser(
            "llama-3-8b",
            tokenizer,
            {"model_type": "llama"},
        )
        assert factory is None
