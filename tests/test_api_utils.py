# SPDX-License-Identifier: Apache-2.0
"""
Tests for API utility functions.

Tests utility functions from api/utils.py and api/anthropic_utils.py for
text processing, content extraction, and format conversion.
"""

import logging
from types import SimpleNamespace

import pytest

from omlx.api.anthropic_models import (
    AnthropicMessage,
    AnthropicTool,
    ContentBlockDocument,
    ContentBlockText,
    ContentBlockThinking,
    ContentBlockToolResult,
    ContentBlockToolUse,
    MessagesRequest,
    SystemContent,
)
from omlx.api.anthropic_utils import (
    convert_anthropic_to_internal,
    convert_anthropic_tools_to_internal,
    convert_internal_to_anthropic_response,
    create_content_block_start_event,
    create_content_block_stop_event,
    create_error_event,
    create_input_json_delta_event,
    create_message_delta_event,
    create_message_start_event,
    create_message_stop_event,
    create_ping_event,
    create_text_delta_event,
    format_sse_event,
    map_finish_reason_to_stop_reason,
    request_has_cache_control,
)
from omlx.api.openai_models import ContentPart, FunctionCall, Message, ToolCall
from omlx.api.utils import (
    SPECIAL_TOKENS_PATTERN,
    _chat_template_supports_tool_role,
    _consolidate_system_messages,
    _drop_void_assistant_messages,
    _extract_multimodal_content_list,
    _merge_consecutive_roles,
    cache_reasoning_output,
    chat_template_preserves_mid_system,
    clean_output_text,
    clean_special_tokens,
    detect_and_strip_partial,
    extract_harmony_messages,
    extract_multimodal_content,
    extract_text_content,
    find_lone_surrogate,
    merge_reasoning_effort_chat_template_kwargs,
    prepare_system_messages_for_template,
    uses_native_reasoning_content,
)
from omlx.exceptions import InvalidRequestError
from omlx.model_settings import ModelSettings, merge_chat_template_request_kwargs


class TestReasoningEffortChatTemplateKwargs:
    def test_adds_top_level_reasoning_effort(self):
        assert merge_reasoning_effort_chat_template_kwargs(None, "xhigh") == {
            "reasoning_effort": "xhigh"
        }

    def test_explicit_template_kwarg_wins(self):
        original = {"reasoning_effort": "low", "enable_thinking": True}

        merged = merge_reasoning_effort_chat_template_kwargs(original, "xhigh")

        assert merged == original
        assert merged is not original

    def test_empty_inputs_return_none(self):
        assert merge_reasoning_effort_chat_template_kwargs(None, None) is None

    def test_numeric_effort_forwarded_unchanged(self):
        merged = merge_reasoning_effort_chat_template_kwargs(None, 0.9)

        assert merged == {"reasoning_effort": 0.9}
        assert isinstance(merged["reasoning_effort"], float)

    @pytest.mark.parametrize("effort", ["none", " Off ", "no_think"])
    def test_off_effort_disables_thinking_and_keeps_effort(self, effort):
        assert merge_chat_template_request_kwargs(
            None, merge_reasoning_effort_chat_template_kwargs(None, effort)
        ) == {
            "enable_thinking": False,
            "reasoning_effort": effort,
        }

    @pytest.mark.parametrize("top_level", [None, "high"])
    def test_off_effort_in_template_kwargs_disables_thinking(self, top_level):
        merged = merge_chat_template_request_kwargs(
            None,
            merge_reasoning_effort_chat_template_kwargs(
                {"reasoning_effort": "off"}, top_level
            ),
        )

        assert merged == {"enable_thinking": False, "reasoning_effort": "off"}

    def test_explicit_enable_thinking_wins_over_none_effort(self):
        merged = merge_chat_template_request_kwargs(
            None,
            merge_reasoning_effort_chat_template_kwargs(
                {"enable_thinking": True}, "none"
            ),
        )

        assert merged == {"enable_thinking": True, "reasoning_effort": "none"}

    def test_explicit_template_effort_wins_over_none_effort(self):
        merged = merge_reasoning_effort_chat_template_kwargs(
            {"reasoning_effort": "low"}, "none"
        )

        assert merged == {"reasoning_effort": "low"}

    def test_forced_enable_thinking_keeps_none_effort(self):
        settings = ModelSettings(
            enable_thinking=True, forced_ct_kwargs=["enable_thinking"]
        )

        merged = merge_chat_template_request_kwargs(
            settings, merge_reasoning_effort_chat_template_kwargs(None, "none")
        )

        assert merged == {"enable_thinking": True, "reasoning_effort": "none"}

    def test_forced_effort_ignores_a_request_off_effort(self):
        settings = ModelSettings(
            chat_template_kwargs={"reasoning_effort": "high"},
            forced_ct_kwargs=["reasoning_effort"],
        )

        merged = merge_chat_template_request_kwargs(
            settings,
            merge_reasoning_effort_chat_template_kwargs(
                {"reasoning_effort": "off"}, None
            ),
        )

        assert merged == {"reasoning_effort": "high"}


class TestCleanOutputText:
    """Tests for clean_output_text function."""

    def test_clean_empty_text(self):
        """Test cleaning empty text."""
        result = clean_output_text("")
        assert result == ""

    def test_clean_none_text(self):
        """Test cleaning None text."""
        result = clean_output_text(None)
        assert result is None

    def test_clean_text_no_special_tokens(self):
        """Test cleaning text without special tokens."""
        result = clean_output_text("Hello, world!")
        assert result == "Hello, world!"

    def test_clean_im_end_token(self):
        """Test removing <|im_end|> token."""
        result = clean_output_text("Hello<|im_end|>")
        assert result == "Hello"

    def test_clean_im_start_token(self):
        """Test removing <|im_start|> token."""
        result = clean_output_text("<|im_start|>Hello")
        assert result == "Hello"

    def test_clean_endoftext_token(self):
        """Test removing <|endoftext|> token."""
        result = clean_output_text("Response<|endoftext|>")
        assert result == "Response"

    def test_clean_eot_id_token(self):
        """Test removing <|eot_id|> token."""
        result = clean_output_text("Text<|eot_id|>")
        assert result == "Text"

    def test_clean_end_token(self):
        """Test removing <|end|> token."""
        result = clean_output_text("Content<|end|>")
        assert result == "Content"

    def test_clean_header_tokens(self):
        """Test removing header tokens."""
        result = clean_output_text("<|start_header_id|>assistant<|end_header_id|>Hello")
        assert result == "assistantHello"

    def test_clean_eos_bos_tokens(self):
        """Test removing </s>, <s>, <pad> tokens."""
        result = clean_output_text("<s>Hello</s>")
        assert result == "Hello"

    def test_clean_pad_token(self):
        """Test removing <pad> token."""
        result = clean_output_text("Hello<pad>World")
        assert result == "HelloWorld"

    def test_clean_bracket_tokens(self):
        """Test removing [PAD], [SEP], [CLS] tokens."""
        result = clean_output_text("[CLS]Hello[SEP]World[PAD]")
        assert result == "HelloWorld"

    def test_clean_gemma_special_tokens(self):
        """Gemma special tokens must be stripped from output too (#1087)."""
        assert clean_output_text("answer<eos>") == "answer"
        assert clean_output_text("answer<end_of_turn>") == "answer"
        assert clean_output_text("<start_of_turn>hi") == "hi"
        assert clean_output_text("<bos>hello<eos>") == "hello"

    def test_clean_multiple_tokens(self):
        """Test removing multiple special tokens."""
        result = clean_output_text("<|im_start|>Hello<|im_end|><|endoftext|>")
        assert result == "Hello"

    def test_removes_think_tags(self):
        """Test that <think>...</think> tags are removed."""
        result = clean_output_text("<think>reasoning</think>Answer")
        assert "<think>" not in result
        assert "</think>" not in result
        assert "reasoning" not in result
        assert result == "Answer"

    def test_removes_multiple_think_blocks(self):
        """Test removing multiple consecutive think blocks."""
        result = clean_output_text("<think>a</think><think>b</think>Text")
        assert "<think>" not in result
        assert result == "Text"

    def test_removes_partial_think_closing(self):
        """Test removing partial </think> without opening tag."""
        result = clean_output_text("thinking content</think>Answer")
        assert "</think>" not in result
        assert result == "Answer"

    def test_removes_empty_think_blocks(self):
        """Test removing empty think blocks."""
        result = clean_output_text("<think></think>Text")
        assert result == "Text"

    def test_preserves_text_without_think_tags(self):
        """Test that normal text is unaffected."""
        result = clean_output_text("Normal response text")
        assert result == "Normal response text"

    def test_removes_think_with_newlines(self):
        """Test removing think blocks containing newlines."""
        result = clean_output_text("<think>\nreasoning\nprocess\n</think>Answer")
        assert "<think>" not in result
        assert "reasoning" not in result
        assert result == "Answer"

    def test_clean_whitespace(self):
        """Test that result is stripped."""
        result = clean_output_text("  Hello<|im_end|>  ")
        assert result == "Hello"


class TestSpecialTokensPattern:
    """Tests for SPECIAL_TOKENS_PATTERN regex."""

    def test_pattern_matches_im_tokens(self):
        """Test pattern matches <|im_*|> tokens."""
        assert SPECIAL_TOKENS_PATTERN.search("<|im_end|>")
        assert SPECIAL_TOKENS_PATTERN.search("<|im_start|>")

    def test_pattern_matches_endoftext(self):
        """Test pattern matches <|endoftext|>."""
        assert SPECIAL_TOKENS_PATTERN.search("<|endoftext|>")

    def test_pattern_matches_llama_tokens(self):
        """Test pattern matches Llama tokens."""
        assert SPECIAL_TOKENS_PATTERN.search("<|eot_id|>")
        assert SPECIAL_TOKENS_PATTERN.search("<|end|>")
        assert SPECIAL_TOKENS_PATTERN.search("<|start_header_id|>")
        assert SPECIAL_TOKENS_PATTERN.search("<|end_header_id|>")

    def test_pattern_matches_legacy_tokens(self):
        """Test pattern matches legacy tokens."""
        assert SPECIAL_TOKENS_PATTERN.search("</s>")
        assert SPECIAL_TOKENS_PATTERN.search("<s>")
        assert SPECIAL_TOKENS_PATTERN.search("<pad>")
        assert SPECIAL_TOKENS_PATTERN.search("[PAD]")
        assert SPECIAL_TOKENS_PATTERN.search("[SEP]")
        assert SPECIAL_TOKENS_PATTERN.search("[CLS]")

    def test_tokenizer_limits_removal_to_its_own_special_tokens(self):
        qwen = SimpleNamespace(
            all_special_tokens=["<|im_end|>", "<think>", "</think>"],
            added_tokens_decoder={
                1: SimpleNamespace(content="<|im_start|>", special=True),
                2: SimpleNamespace(content="<tool_call>", special=True),
            },
        )
        text = r"<|im_start|><think>r</think><tool_call>(?P<s>\d+) [CLS]<|im_end|>"
        assert clean_special_tokens(text, qwen) == (
            r"<think>r</think><tool_call>(?P<s>\d+) [CLS]"
        )
        mistral = SimpleNamespace(
            all_special_tokens=["<s>", "</s>"], added_tokens_decoder=lambda: {}
        )
        assert clean_special_tokens("<s>hi <pad></s>", mistral) == "hi <pad>"


class TestExtractTextContent:
    """Tests for extract_text_content function."""

    def test_simple_text_message(self):
        """Test extracting simple text message."""
        messages = [Message(role="user", content="Hello")]

        result = extract_text_content(messages)

        assert len(result) == 1
        assert result[0]["role"] == "user"
        assert result[0]["content"] == "Hello"

    def test_multiple_messages(self):
        """Test extracting multiple messages."""
        messages = [
            Message(role="system", content="Be helpful"),
            Message(role="user", content="Hello"),
            Message(role="assistant", content="Hi there!"),
        ]

        result = extract_text_content(messages)

        assert len(result) == 3
        assert result[0]["role"] == "system"
        assert result[1]["role"] == "user"
        assert result[2]["role"] == "assistant"

    def test_content_array_message(self):
        """Test extracting message with content array."""
        messages = [
            Message(
                role="user",
                content=[
                    {"type": "text", "text": "Hello"},
                    {"type": "text", "text": "World"},
                ],
            )
        ]

        result = extract_text_content(messages)

        assert len(result) == 1
        assert "Hello" in result[0]["content"]
        assert "World" in result[0]["content"]

    def test_content_array_with_pydantic(self):
        """Test extracting message with ContentPart objects."""
        messages = [
            Message(
                role="user",
                content=[
                    ContentPart(type="text", text="Hello"),
                ],
            )
        ]

        result = extract_text_content(messages)

        assert "Hello" in result[0]["content"]
        # Ensure content is a string, not a list
        assert isinstance(result[0]["content"], str)

    def test_none_content(self):
        """Test that assistant with None content and no tool_calls is dropped (void message)."""
        messages = [Message(role="assistant", content=None)]

        result = extract_text_content(messages)

        assert len(result) == 0

    def test_none_content_non_assistant_preserved(self):
        """Test that non-assistant messages with None content are preserved."""
        messages = [Message(role="user", content=None)]

        result = extract_text_content(messages)

        assert len(result) == 1
        assert result[0]["content"] == ""

    def test_tool_response_message(self):
        """Test extracting tool response message."""
        messages = [
            Message(
                role="tool",
                content='{"result": "success"}',
                tool_call_id="call_123",
            )
        ]

        result = extract_text_content(messages)

        assert len(result) == 1
        assert result[0]["role"] == "user"  # Converted to user
        assert "call_123" in result[0]["content"]
        assert "success" in result[0]["content"]

    def test_tool_response_message_with_content_part_list(self):
        """Test extracting tool response with ContentPart list content."""
        messages = [
            Message(
                role="tool",
                content=[ContentPart(type="text", text='{"result": "success"}')],
                tool_call_id="call_123",
            )
        ]

        result = extract_text_content(messages)

        assert len(result) == 1
        assert result[0]["role"] == "user"  # Converted to user
        assert "call_123" in result[0]["content"]
        assert "success" in result[0]["content"]
        # Ensure content is a string, not a list
        assert isinstance(result[0]["content"], str)

    def test_tool_response_fallback_preserves_role_boundary(self):
        """Fallback tool history must not merge into adjacent user turns."""
        messages = [
            Message(role="user", content="Before"),
            Message(
                role="tool",
                content='{"result": "success"}',
                tool_call_id="call_123",
            ),
            Message(role="user", content="After"),
        ]

        result = extract_text_content(messages)

        assert len(result) == 3
        assert result[0]["content"] == "Before"
        assert "Tool Result" in result[1]["content"]
        assert result[2]["content"] == "After"

    def test_assistant_with_tool_calls(self):
        """Test extracting assistant message with tool calls."""
        messages = [
            Message(
                role="assistant",
                content="Let me check.",
                tool_calls=[
                    {
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"location": "Tokyo"}',
                        }
                    }
                ],
            )
        ]

        result = extract_text_content(messages)

        assert len(result) == 1
        assert result[0]["role"] == "assistant"
        assert "Let me check." in result[0]["content"]
        assert "get_weather" in result[0]["content"]

    def test_assistant_tool_call_fallback_preserves_role_boundary(self):
        """Fallback assistant tool turns must stay separate from later assistant text."""
        messages = [
            Message(
                role="assistant",
                content="Let me check.",
                tool_calls=[
                    {
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"location": "Tokyo"}',
                        }
                    }
                ],
            ),
            Message(role="assistant", content="Done."),
        ]

        result = extract_text_content(messages)

        assert len(result) == 2
        assert "get_weather" in result[0]["content"]
        assert result[1]["content"] == "Done."

    def test_developer_role_normalized_to_system(self):
        """Test that 'developer' role is normalized to 'system'."""
        messages = [
            Message(role="developer", content="You are a coding assistant."),
            Message(role="user", content="Hello"),
        ]

        result = extract_text_content(messages)

        assert len(result) == 2
        assert result[0]["role"] == "system"
        assert result[0]["content"] == "You are a coding assistant."
        assert result[1]["role"] == "user"

    def test_assistant_tool_calls_with_content_array(self):
        """Content array in assistant+tool_calls should be converted to string."""
        from unittest.mock import MagicMock

        mock_tokenizer = MagicMock(spec=[])
        mock_tokenizer.has_tool_calling = True

        messages = [
            Message(
                role="assistant",
                content=[
                    {"type": "text", "text": "Let me check."},
                    {"type": "tool_use", "id": "x", "name": "f", "input": {}},
                ],
                tool_calls=[{"function": {"name": "f", "arguments": "{}"}}],
            )
        ]

        result = extract_text_content(messages, tokenizer=mock_tokenizer)

        assert result[0]["content"] == "Let me check."
        assert "tool_use" not in str(result[0]["content"])

    def test_developer_role_in_harmony(self):
        """Test that 'developer' role is normalized in extract_harmony_messages."""
        messages = [
            Message(role="developer", content="You are a coding assistant."),
            Message(role="user", content="Hello"),
        ]

        result = extract_harmony_messages(messages)

        assert len(result) == 2
        assert result[0]["role"] == "system"
        assert result[0]["content"] == "You are a coding assistant."

    @pytest.mark.parametrize(
        "extract", [extract_text_content, extract_multimodal_content]
    )
    def test_native_tool_results_follow_tool_call_order(self, extract):
        """Tool results are rendered in the order of the assistant's tool_calls."""

        class NativeToolTokenizer:
            has_tool_calling = True

        calls = [
            {"id": tid, "function": {"name": "read", "arguments": "{}"}}
            for tid in ("call_a", "call_b")
        ]
        messages = [
            Message(role="assistant", content="", tool_calls=calls),
            Message(role="tool", tool_call_id="call_b", content="B"),
            Message(role="tool", tool_call_id="call_a", content="A"),
        ]

        result = extract(messages, tokenizer=NativeToolTokenizer())

        assert [(msg["tool_call_id"], msg["content"]) for msg in result[1:]] == [
            ("call_a", "A"),
            ("call_b", "B"),
        ]


class TestExtractTextContentReasoningReconstruction:
    """Tests that extract_text_content reassembles <think> from reasoning_content.

    External clients (e.g. Pi) receive reasoning in the OpenAI reasoning_content
    field but echo it back alongside normal content on subsequent turns.  For
    models whose chat template exposes preserve_thinking=True (Qwen 3.6+), we
    must inject <think>…</think> back into the assistant message so the
    template has something to preserve — otherwise thinking is silently dropped
    from conversation history.
    """

    def test_reasoning_and_content_merged_on_assistant(self):
        """reasoning_content + content string should produce a <think>…</think> prefix."""
        messages = [
            Message(role="assistant", reasoning_content="R", content="A"),
        ]
        result = extract_text_content(messages)
        assert len(result) == 1
        assert result[0]["role"] == "assistant"
        assert result[0]["content"] == "<think>\nR\n</think>\n\nA"

    def test_reasoning_with_none_content(self):
        """reasoning_content with content=None should still emit the <think> block."""
        messages = [
            Message(role="assistant", reasoning_content="R", content=None),
        ]
        result = extract_text_content(messages)
        # Non-empty content after reconstruction keeps the message alive.
        assert len(result) == 1
        assert result[0]["content"] == "<think>\nR\n</think>\n\n"

    def test_reasoning_with_content_list(self):
        """reasoning_content + list content should extract text parts and prefix <think>."""
        messages = [
            Message(
                role="assistant",
                reasoning_content="R",
                content=[{"type": "text", "text": "A"}],
            ),
        ]
        result = extract_text_content(messages)
        assert len(result) == 1
        assert result[0]["content"] == "<think>\nR\n</think>\n\nA"

    def test_reasoning_on_non_assistant_passthrough(self):
        """reasoning_content on a user message must NOT trigger reconstruction."""
        messages = [
            Message(role="user", reasoning_content="R", content="A"),
        ]
        result = extract_text_content(messages)
        assert len(result) == 1
        # User content left untouched — no <think> wrapper.
        assert result[0]["content"] == "A"

    def test_no_reasoning_content_passthrough(self):
        """Without reasoning_content the assistant message should pass through unchanged."""
        messages = [
            Message(role="assistant", content="A"),
        ]
        result = extract_text_content(messages)
        assert len(result) == 1
        assert result[0]["content"] == "A"

    def test_inline_thinking_matching_reasoning_is_not_duplicated(self):
        messages = [
            Message(
                role="assistant", reasoning_content="R", content="<think>R</think>A"
            ),
        ]
        result = extract_text_content(messages)
        assert len(result) == 1
        assert result[0]["content"] == "<think>R</think>A"

    def test_inline_thinking_without_field_stays_in_content(self):
        messages = [Message(role="assistant", content="<think>R</think>A")]
        result = extract_text_content(messages)
        assert result == [{"role": "assistant", "content": "<think>R</think>A"}]


class TestExtractTextContentNativeReasoningContent:
    """Tests that extract_text_content forwards reasoning_content as a field
    when the caller opts into native mode.

    Qwen 3.6+ chat templates read ``message.reasoning_content`` directly.
    Passing reasoning as a separate field avoids the whitespace round-trip
    that the fallback ``<think>`` reconstruction introduces, which improves
    KV prefix cache reuse.
    """

    def test_native_mode_passes_reasoning_as_field(self):
        """Content stays clean; reasoning rides as a top-level field."""
        messages = [
            Message(role="assistant", reasoning_content="R", content="A"),
        ]
        result = extract_text_content(messages, native_reasoning_content=True)
        assert len(result) == 1
        assert result[0]["role"] == "assistant"
        assert result[0]["content"] == "A"
        assert result[0]["reasoning_content"] == "R"
        # No <think> tag in content
        assert "<think>" not in result[0]["content"]

    def test_native_mode_with_none_content(self):
        """None content + reasoning_content still emits the field (and empty content)."""
        messages = [
            Message(role="assistant", reasoning_content="R", content=None),
        ]
        result = extract_text_content(messages, native_reasoning_content=True)
        assert len(result) == 1
        # Empty content but message survives because reasoning_content exists.
        # Note: _drop_void_assistant_messages may still drop this; verify it's
        # retained via the reasoning_content presence.
        assert result[0]["reasoning_content"] == "R"

    def test_native_mode_with_list_content(self):
        """List content gets flattened to text; reasoning kept separate."""
        messages = [
            Message(
                role="assistant",
                reasoning_content="R",
                content=[{"type": "text", "text": "A"}],
            ),
        ]
        result = extract_text_content(messages, native_reasoning_content=True)
        assert len(result) == 1
        assert result[0]["content"] == "A"
        assert result[0]["reasoning_content"] == "R"

    def test_native_mode_with_tool_calls(self):
        """Assistant with tool_calls + reasoning_content: field survives alongside tool_calls."""
        messages = [
            Message(
                role="assistant",
                reasoning_content="R",
                content="calling",
                tool_calls=[
                    {"id": "c1", "function": {"name": "fn", "arguments": "{}"}}
                ],
            ),
        ]

        class NativeToolTokenizer:
            has_tool_calling = True

        result = extract_text_content(
            messages,
            tokenizer=NativeToolTokenizer(),
            native_reasoning_content=True,
        )
        assert len(result) == 1
        assert result[0]["content"] == "calling"
        assert result[0]["reasoning_content"] == "R"
        assert result[0]["tool_calls"][0]["function"]["name"] == "fn"

    def test_native_mode_non_assistant_does_not_emit_field(self):
        """reasoning_content on a user message must not produce a field."""
        messages = [
            Message(role="user", reasoning_content="R", content="A"),
        ]
        result = extract_text_content(messages, native_reasoning_content=True)
        assert len(result) == 1
        assert result[0]["content"] == "A"
        assert "reasoning_content" not in result[0]

    def test_native_mode_recovers_inline_thinking_from_history(self):
        """Inline <think> history is converted back to a native reasoning field."""
        messages = [
            Message(role="assistant", content="<think>\nR\n</think>\n\nA"),
        ]
        result = extract_text_content(messages, native_reasoning_content=True)
        assert len(result) == 1
        assert result[0]["content"] == "A"
        assert result[0]["reasoning_content"] == "R"
        assert "<think>" not in result[0]["content"]

    def test_native_mode_recovers_minimax_inline_thinking_from_history(self):
        """MiniMax native tags are also normalized into reasoning_content."""
        messages = [
            Message(role="assistant", content="<mm:think>R</mm:think>A"),
        ]
        result = extract_text_content(messages, native_reasoning_content=True)
        assert len(result) == 1
        assert result[0]["content"] == "A"
        assert result[0]["reasoning_content"] == "R"

    def test_native_mode_keeps_think_block_in_user_and_tool_messages(self):
        messages = [
            Message(role="user", content="Explain <think>hidden plan</think> this tag"),
            Message(
                role="tool", content="result <think>x</think> tail", tool_call_id="c1"
            ),
        ]
        result = extract_text_content(messages, native_reasoning_content=True)
        assert result == [
            {"role": "user", "content": "Explain <think>hidden plan</think> this tag"},
            {
                "role": "user",
                "content": "[Tool Result (c1)]: result <think>x</think> tail",
                "_preserve_role_boundary": True,
            },
        ]

    def test_native_mode_does_not_duplicate_inline_thinking(self):
        messages = [
            Message(
                role="assistant", reasoning_content="R", content="<think>R</think>A"
            ),
        ]
        result = extract_text_content(messages, native_reasoning_content=True)
        assert len(result) == 1
        assert result[0]["content"] == "A"
        assert result[0]["reasoning_content"] == "R"


class TestUsesNativeReasoningContent:
    def test_detects_minimax_m3_by_config_type(self):
        assert uses_native_reasoning_content(
            "any-name",
            config_model_type="minimax_m3_vl",
        )

    def test_detects_minimax_m3_by_model_name(self):
        assert uses_native_reasoning_content("MiniMax-M3-4bit")

    def test_preserve_thinking_models_are_native(self):
        assert uses_native_reasoning_content(
            "qwen",
            preserve_thinking_default=True,
        )

    @pytest.mark.parametrize(
        "model_type", ["muse_glimmer", "muse_glimmer_text", "muse_spark"]
    )
    def test_detects_muse_family(self, model_type):
        assert uses_native_reasoning_content(
            "any-name",
            config_model_type=model_type,
        )
        assert uses_native_reasoning_content(
            "any-name",
            engine_model_type=model_type,
        )

    def test_plain_model_is_not_native(self):
        assert not uses_native_reasoning_content("llama-3")

    def test_detects_deepseek_v4_family(self):
        assert uses_native_reasoning_content(
            "any-name",
            config_model_type="deepseek_v41",
        )
        assert uses_native_reasoning_content(
            "any-name",
            engine_model_type="deepseek_v4",
        )
        assert not uses_native_reasoning_content(
            "any-name",
            config_model_type="deepseek_v3",
        )

    @pytest.mark.parametrize("key", ["config_model_type", "engine_model_type"])
    def test_detects_glm5_next(self, key):
        assert uses_native_reasoning_content("any-name", **{key: "glm5_next"})

    def test_detects_mistral5_nano_gguf(self):
        assert uses_native_reasoning_content("any-name", config_model_type="nemochonk")

    @pytest.mark.parametrize("model_type", ["mimo_v2", "mimo_v2_flash"])
    def test_detects_mimo_v2_family(self, model_type):
        assert uses_native_reasoning_content("any-name", config_model_type=model_type)


class TestConvertAnthropicToInternal:
    """Tests for convert_anthropic_to_internal function."""

    def test_simple_message(self):
        """Test converting simple Anthropic message."""
        request = MessagesRequest(
            model="claude-3",
            max_tokens=1024,
            messages=[AnthropicMessage(role="user", content="Hello")],
        )

        result = convert_anthropic_to_internal(request)

        # With no system message, should have 1 message
        assert len(result) == 1
        assert result[0]["role"] == "user"
        assert result[0]["content"] == "Hello"

    def test_with_system_string(self):
        """Test converting request with system string."""
        request = MessagesRequest(
            model="claude-3",
            max_tokens=1024,
            messages=[AnthropicMessage(role="user", content="Hello")],
            system="Be helpful",
        )

        result = convert_anthropic_to_internal(request)

        # Should have system message first, then user message
        assert len(result) == 2
        assert result[0]["role"] == "system"
        assert result[0]["content"] == "Be helpful"
        assert result[1]["role"] == "user"

    def test_inline_system_position_can_be_deferred(self):
        """Server path can defer inline system placement until template probing."""
        request = MessagesRequest(
            model="claude-3",
            max_tokens=1024,
            messages=[
                AnthropicMessage(role="user", content="Hello"),
                AnthropicMessage(role="system", content="Cacheable tail note"),
            ],
        )

        result = convert_anthropic_to_internal(
            request,
            consolidate_system_messages=False,
        )

        assert [message["role"] for message in result] == ["user", "system"]
        assert result[1]["content"] == "Cacheable tail note"

    def test_content_blocks(self):
        """Test converting message with content blocks."""
        request = MessagesRequest(
            model="claude-3",
            max_tokens=1024,
            messages=[
                AnthropicMessage(
                    role="user",
                    content=[
                        ContentBlockText(text="Hello"),
                        ContentBlockText(text="World"),
                    ],
                )
            ],
        )

        result = convert_anthropic_to_internal(request)

        # First message (no system)
        assert "Hello" in result[0]["content"]
        assert "World" in result[0]["content"]

    def test_tool_use_block(self):
        """Test converting message with tool use block."""
        request = MessagesRequest(
            model="claude-3",
            max_tokens=1024,
            messages=[
                AnthropicMessage(
                    role="assistant",
                    content=[
                        ContentBlockToolUse(
                            id="toolu_123",
                            name="get_weather",
                            input={"location": "Tokyo"},
                        )
                    ],
                )
            ],
        )

        result = convert_anthropic_to_internal(request)

        assert "get_weather" in result[0]["content"]

    def test_system_billing_header_filtered(self):
        """Test that x-anthropic-billing-header system blocks are filtered out."""
        request = MessagesRequest(
            model="claude-3",
            max_tokens=1024,
            messages=[AnthropicMessage(role="user", content="Hello")],
            system=[
                SystemContent(
                    text="x-anthropic-billing-header: cc_version=2.1.37.3a3; cc_entrypoint=cli; cch=3217b;"
                ),
                SystemContent(
                    text="You are Claude Code.",
                    cache_control={"type": "ephemeral"},
                ),
                SystemContent(
                    text="Be helpful.",
                    cache_control={"type": "ephemeral"},
                ),
            ],
        )

        result = convert_anthropic_to_internal(request)

        assert len(result) == 2  # system + user
        assert result[0]["role"] == "system"
        assert "x-anthropic-billing-header" not in result[0]["content"]
        assert "You are Claude Code." in result[0]["content"]
        assert "Be helpful." in result[0]["content"]

    def test_system_billing_header_only(self):
        """Test that system with only billing header produces no system message."""
        request = MessagesRequest(
            model="claude-3",
            max_tokens=1024,
            messages=[AnthropicMessage(role="user", content="Hello")],
            system=[
                SystemContent(
                    text="x-anthropic-billing-header: cc_version=2.1.37.3a3; cc_entrypoint=cli; cch=abc12;"
                ),
            ],
        )

        result = convert_anthropic_to_internal(request)

        # Only user message, no system (billing header was the only block)
        assert len(result) == 1
        assert result[0]["role"] == "user"

    def test_tool_result_block(self):
        """Test converting message with tool result block."""
        request = MessagesRequest(
            model="claude-3",
            max_tokens=1024,
            messages=[
                AnthropicMessage(
                    role="user",
                    content=[
                        ContentBlockToolResult(
                            tool_use_id="toolu_123",
                            content="The weather is sunny",
                        )
                    ],
                )
            ],
        )

        result = convert_anthropic_to_internal(request)

        assert "toolu_123" in result[0]["content"]
        assert "sunny" in result[0]["content"]

    def test_native_tool_calling_preserves_structured_tool_history(self):
        """Tool use/result blocks should stay structured when tokenizer supports tools."""

        class NativeToolTokenizer:
            has_tool_calling = True

        request = MessagesRequest(
            model="claude-3",
            max_tokens=1024,
            messages=[
                AnthropicMessage(
                    role="assistant",
                    content=[
                        ContentBlockText(text="Checking"),
                        ContentBlockToolUse(
                            id="toolu_123",
                            name="get_weather",
                            input={"location": "Tokyo"},
                        ),
                    ],
                ),
                AnthropicMessage(
                    role="user",
                    content=[
                        ContentBlockToolResult(
                            tool_use_id="toolu_123",
                            content="The weather is sunny",
                        )
                    ],
                ),
            ],
        )

        result = convert_anthropic_to_internal(
            request,
            tokenizer=NativeToolTokenizer(),
        )

        assert result[0]["role"] == "assistant"
        assert result[0]["tool_calls"][0]["function"]["name"] == "get_weather"
        assert result[1]["role"] == "tool"
        assert result[1]["tool_call_id"] == "toolu_123"
        assert result[1]["content"] == "The weather is sunny"

    def test_native_tool_results_follow_tool_call_order(self):
        """Each run of tool results follows its own turn's tool_calls order."""

        class NativeToolTokenizer:
            has_tool_calling = True

        def turn(call_ids, result_ids):
            return [
                AnthropicMessage(
                    role="assistant",
                    content=[
                        ContentBlockToolUse(id=tid, name="read", input={})
                        for tid in call_ids
                    ],
                ),
                AnthropicMessage(
                    role="user",
                    content=[
                        ContentBlockToolResult(tool_use_id=tid, content=tid.upper())
                        for tid in result_ids
                    ],
                ),
            ]

        request = MessagesRequest(
            model="claude-3",
            max_tokens=1024,
            messages=turn(["a", "b"], ["b", "a"]) + turn(["c", "d"], ["d", "x", "c"]),
        )

        result = convert_anthropic_to_internal(request, tokenizer=NativeToolTokenizer())

        assert [
            (msg["tool_call_id"], msg["content"])
            for msg in result
            if msg["role"] == "tool"
        ] == [("a", "A"), ("b", "B"), ("c", "C"), ("d", "D"), ("x", "X")]

    def test_tool_result_with_image_preserve_images_nonnative(self):
        """Images in tool_result content are preserved when preserve_images=True (non-native path)."""
        request = MessagesRequest(
            model="claude-3",
            max_tokens=1024,
            messages=[
                AnthropicMessage(
                    role="user",
                    content=[
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_img",
                            "content": [
                                {
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": "image/png",
                                        "data": "iVBOR",
                                    },
                                },
                                {
                                    "type": "text",
                                    "text": "screenshot.png",
                                },
                            ],
                        }
                    ],
                )
            ],
        )

        result = convert_anthropic_to_internal(request, preserve_images=True)

        assert len(result) == 1
        content = result[0]["content"]
        assert isinstance(content, list)
        image_parts = [p for p in content if p.get("type") == "image_url"]
        text_parts = [p for p in content if p.get("type") == "text"]
        assert len(image_parts) == 1
        assert "iVBOR" in image_parts[0]["image_url"]["url"]
        assert len(text_parts) == 1
        assert "toolu_img" in text_parts[0]["text"]

    def test_tool_result_with_image_no_preserve(self):
        """Images in tool_result content are NOT preserved when preserve_images=False."""
        request = MessagesRequest(
            model="claude-3",
            max_tokens=1024,
            messages=[
                AnthropicMessage(
                    role="user",
                    content=[
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_img",
                            "content": [
                                {
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": "image/png",
                                        "data": "iVBOR",
                                    },
                                },
                                {
                                    "type": "text",
                                    "text": "screenshot.png",
                                },
                            ],
                        }
                    ],
                )
            ],
        )

        result = convert_anthropic_to_internal(request, preserve_images=False)

        assert len(result) == 1
        content = result[0]["content"]
        assert isinstance(content, str)
        assert "screenshot.png" in content
        assert "iVBOR" not in content

    def test_tool_result_with_image_native_path(self):
        """Images in tool_result are preserved in native tool calling path."""

        class NativeToolTokenizer:
            has_tool_calling = True

        request = MessagesRequest(
            model="claude-3",
            max_tokens=1024,
            messages=[
                AnthropicMessage(
                    role="assistant",
                    content=[
                        ContentBlockToolUse(
                            id="toolu_img",
                            name="read_file",
                            input={"path": "/tmp/screenshot.png"},
                        ),
                    ],
                ),
                AnthropicMessage(
                    role="user",
                    content=[
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_img",
                            "content": [
                                {
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": "image/png",
                                        "data": "iVBOR",
                                    },
                                },
                                {
                                    "type": "text",
                                    "text": "screenshot.png",
                                },
                            ],
                        }
                    ],
                ),
            ],
        )

        result = convert_anthropic_to_internal(
            request,
            tokenizer=NativeToolTokenizer(),
            preserve_images=True,
        )

        # assistant message with tool_calls
        assert result[0]["role"] == "assistant"
        # tool result (text only)
        assert result[1]["role"] == "tool"
        assert result[1]["content"] == "screenshot.png"
        # user message with extracted image
        assert result[2]["role"] == "user"
        content = result[2]["content"]
        assert isinstance(content, list)
        image_parts = [p for p in content if p.get("type") == "image_url"]
        assert len(image_parts) == 1
        assert "iVBOR" in image_parts[0]["image_url"]["url"]

    @pytest.mark.parametrize("split_messages", [False, True])
    def test_parallel_tool_result_images_follow_tool_call_order(self, split_messages):
        class NativeToolTokenizer:
            has_tool_calling = True

        results = [
            {
                "type": "tool_result",
                "tool_use_id": tid,
                "content": [
                    {
                        "type": "image",
                        "source": {"type": "url", "url": f"https://x.test/{tid}.png"},
                    }
                ],
            }
            for tid in ("b", "a")
        ]
        text = {"type": "text", "text": "Compare both."}
        user_contents = (
            [results[:1], [results[1], text]] if split_messages else [[*results, text]]
        )
        request = MessagesRequest(
            model="claude-3",
            max_tokens=1024,
            messages=[
                AnthropicMessage(
                    role="assistant",
                    content=[
                        ContentBlockToolUse(id=tid, name="shot", input={})
                        for tid in ("a", "b")
                    ],
                ),
                *(AnthropicMessage(role="user", content=c) for c in user_contents),
            ],
        )

        result = convert_anthropic_to_internal(
            request, tokenizer=NativeToolTokenizer(), preserve_images=True
        )

        assert [m.get("tool_call_id") for m in result] == [None, "a", "b", None]
        assert result[3] == {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "https://x.test/a.png"}},
                {"type": "image_url", "image_url": {"url": "https://x.test/b.png"}},
                text,
            ],
        }

    @pytest.mark.parametrize(
        "source_type,text",
        [
            ("base64", "Hello from document"),
            ("text", "Hello from document\n你好"),
            ("text", "SGVsbG8="),
        ],
    )
    def test_document_block_text_plain(self, source_type, text):
        """Document text is decoded only when the source declares base64."""
        import base64

        text_data = (
            base64.b64encode(text.encode()).decode() if source_type == "base64" else text
        )
        request = MessagesRequest(
            model="claude-3",
            max_tokens=1024,
            messages=[
                AnthropicMessage(
                    role="user",
                    content=[
                        ContentBlockDocument(
                            source={
                                "type": source_type,
                                "media_type": "text/plain",
                                "data": text_data,
                            },
                            title="notes.txt",
                        ),
                    ],
                ),
            ],
        )

        result = convert_anthropic_to_internal(request)

        assert len(result) == 1
        assert result[0]["role"] == "user"
        assert result[0]["content"] == f"[Document: notes.txt]\n{text}"

    def test_document_block_pdf_placeholder(self):
        """Test converting PDF document block returns placeholder."""
        request = MessagesRequest(
            model="claude-3",
            max_tokens=1024,
            messages=[
                AnthropicMessage(
                    role="user",
                    content=[
                        ContentBlockDocument(
                            source={
                                "type": "base64",
                                "media_type": "application/pdf",
                                "data": "JVBERi0xLjQ=",
                            },
                            title="manual.pdf",
                        ),
                    ],
                ),
            ],
        )

        result = convert_anthropic_to_internal(request)

        assert len(result) == 1
        content = result[0]["content"]
        assert "manual.pdf" in content
        assert "oMLX does not provide PDF parsing" in content

    def test_thinking_block_reconstructed_as_think_tag(self):
        """Single Anthropic thinking block should be reassembled into a <think> wrapper."""
        request = MessagesRequest(
            model="claude-3",
            max_tokens=1024,
            messages=[
                AnthropicMessage(
                    role="assistant",
                    content=[
                        ContentBlockThinking(
                            type="thinking",
                            thinking="step by step",
                            signature="",
                        ),
                        ContentBlockText(text="Answer"),
                    ],
                ),
            ],
        )

        result = convert_anthropic_to_internal(request)

        assert len(result) == 1
        content = result[0]["content"]
        assert "<think>\nstep by step\n</think>" in content
        assert "Answer" in content
        # <think> must come before the answer text
        assert content.index("<think>") < content.index("Answer")

    def test_multiple_thinking_blocks_preserve_source_order(self):
        """Multiple thinking blocks must appear in Anthropic source order (regression guard).

        Earlier drafts inserted at position 0, which reversed the order of
        consecutive thinking blocks.  Appending preserves natural ordering.
        """
        request = MessagesRequest(
            model="claude-3",
            max_tokens=1024,
            messages=[
                AnthropicMessage(
                    role="assistant",
                    content=[
                        ContentBlockThinking(
                            type="thinking",
                            thinking="FIRST",
                            signature="",
                        ),
                        ContentBlockThinking(
                            type="thinking",
                            thinking="SECOND",
                            signature="",
                        ),
                        ContentBlockText(text="Answer"),
                    ],
                ),
            ],
        )

        result = convert_anthropic_to_internal(request)

        content = result[0]["content"]
        assert content.index("FIRST") < content.index("SECOND")
        assert content.index("SECOND") < content.index("Answer")

    def test_thinking_block_native_tool_calling_assistant(self):
        """Native-tool-calling assistant path must also reconstruct thinking blocks.

        Most Qwen 3.6+ models hit this branch (has_tool_calling=True).  Before
        the fix, the branch silently dropped thinking content, so
        preserve_thinking=True in the chat template had nothing to preserve.
        """

        class NativeToolTokenizer:
            has_tool_calling = True

        request = MessagesRequest(
            model="claude-3",
            max_tokens=1024,
            messages=[
                AnthropicMessage(
                    role="assistant",
                    content=[
                        ContentBlockThinking(
                            type="thinking",
                            thinking="deliberating",
                            signature="",
                        ),
                        ContentBlockText(text="Let me check."),
                        ContentBlockToolUse(
                            id="toolu_1",
                            name="get_weather",
                            input={"location": "Tokyo"},
                        ),
                    ],
                ),
            ],
        )

        result = convert_anthropic_to_internal(
            request,
            tokenizer=NativeToolTokenizer(),
        )

        assert len(result) == 1
        assert result[0]["role"] == "assistant"
        # tool_calls still structured for native rendering
        assert result[0]["tool_calls"][0]["function"]["name"] == "get_weather"
        # <think> wrapper present in the text content
        content = result[0]["content"]
        assert "<think>\ndeliberating\n</think>" in content
        assert "Let me check." in content

    def test_document_block_mixed_with_text(self):
        """Test document block alongside text blocks."""
        import base64

        text_data = base64.b64encode(b"Doc content here").decode()
        request = MessagesRequest(
            model="claude-3",
            max_tokens=1024,
            messages=[
                AnthropicMessage(
                    role="user",
                    content=[
                        ContentBlockText(text="Please read this:"),
                        ContentBlockDocument(
                            source={
                                "type": "base64",
                                "media_type": "text/plain",
                                "data": text_data,
                            },
                        ),
                    ],
                ),
            ],
        )

        result = convert_anthropic_to_internal(request)

        assert len(result) == 1
        content = result[0]["content"]
        assert "Please read this:" in content
        assert "Doc content here" in content

    @pytest.mark.parametrize(
        "content, partial",
        [
            ("1, 2, 3,", True),
            ("", False),
            ([ContentBlockToolUse(id="toolu_1", name="count", input={})], False),
        ],
    )
    def test_trailing_assistant_prefill(self, content, partial):
        request = MessagesRequest(
            model="claude-3",
            max_tokens=1024,
            messages=[
                AnthropicMessage(role="user", content="Count from 1."),
                AnthropicMessage(role="assistant", content=content),
            ],
        )

        result = convert_anthropic_to_internal(request)

        assert result[-1].get("partial", False) is partial


class TestConvertAnthropicToInternalNativeReasoning:
    """Tests that convert_anthropic_to_internal forwards Anthropic thinking
    blocks as ``reasoning_content`` when ``native_reasoning_content=True``.

    Matches Qwen 3.6+ chat template expectations (first-class field over
    fallback ``<think>`` parsing in content).
    """

    def test_native_mode_thinking_becomes_reasoning_field(self):
        """Single thinking block surfaces as reasoning_content, not in content."""
        request = MessagesRequest(
            model="claude-3",
            max_tokens=1024,
            messages=[
                AnthropicMessage(
                    role="assistant",
                    content=[
                        ContentBlockThinking(
                            type="thinking",
                            thinking="step by step",
                            signature="",
                        ),
                        ContentBlockText(text="Answer"),
                    ],
                ),
            ],
        )

        result = convert_anthropic_to_internal(request, native_reasoning_content=True)

        assert len(result) == 1
        assert result[0]["content"] == "Answer"
        assert result[0]["reasoning_content"] == "step by step"
        assert "<think>" not in result[0]["content"]

    def test_native_mode_multiple_thinking_blocks_joined(self):
        """Multiple thinking blocks concatenate with newline into one field."""
        request = MessagesRequest(
            model="claude-3",
            max_tokens=1024,
            messages=[
                AnthropicMessage(
                    role="assistant",
                    content=[
                        ContentBlockThinking(
                            type="thinking", thinking="FIRST", signature=""
                        ),
                        ContentBlockThinking(
                            type="thinking", thinking="SECOND", signature=""
                        ),
                        ContentBlockText(text="Answer"),
                    ],
                ),
            ],
        )

        result = convert_anthropic_to_internal(request, native_reasoning_content=True)

        assert result[0]["content"] == "Answer"
        assert result[0]["reasoning_content"] == "FIRST\nSECOND"

    def test_native_mode_tool_calling_assistant(self):
        """Native-tool-calling path: tool_calls structure + reasoning_content field."""

        class NativeToolTokenizer:
            has_tool_calling = True

        request = MessagesRequest(
            model="claude-3",
            max_tokens=1024,
            messages=[
                AnthropicMessage(
                    role="assistant",
                    content=[
                        ContentBlockThinking(
                            type="thinking",
                            thinking="deliberating",
                            signature="",
                        ),
                        ContentBlockText(text="Let me check."),
                        ContentBlockToolUse(
                            id="toolu_1",
                            name="get_weather",
                            input={"location": "Tokyo"},
                        ),
                    ],
                ),
            ],
        )

        result = convert_anthropic_to_internal(
            request,
            tokenizer=NativeToolTokenizer(),
            native_reasoning_content=True,
        )

        assert len(result) == 1
        assert result[0]["content"] == "Let me check."
        assert result[0]["reasoning_content"] == "deliberating"
        assert result[0]["tool_calls"][0]["function"]["name"] == "get_weather"
        assert "<think>" not in result[0]["content"]

    def test_native_mode_no_thinking_no_field(self):
        """Assistant without thinking blocks gets no reasoning_content field."""
        request = MessagesRequest(
            model="claude-3",
            max_tokens=1024,
            messages=[
                AnthropicMessage(
                    role="assistant",
                    content=[ContentBlockText(text="Just a reply")],
                ),
            ],
        )

        result = convert_anthropic_to_internal(request, native_reasoning_content=True)

        assert result[0]["content"] == "Just a reply"
        assert "reasoning_content" not in result[0]


class TestConvertAnthropicToolsToInternal:
    """Tests for convert_anthropic_tools_to_internal function."""

    def test_none_tools(self):
        """Test converting None tools."""
        result = convert_anthropic_tools_to_internal(None)
        assert result is None

    def test_empty_tools(self):
        """Test converting empty tools list."""
        result = convert_anthropic_tools_to_internal([])
        assert result is None

    def test_single_tool(self):
        """Test converting single tool."""
        tools = [
            AnthropicTool(
                name="get_weather",
                description="Get weather info",
                input_schema={
                    "type": "object",
                    "properties": {"location": {"type": "string"}},
                },
            )
        ]

        result = convert_anthropic_tools_to_internal(tools)

        assert len(result) == 1
        assert result[0]["type"] == "function"
        assert result[0]["function"]["name"] == "get_weather"
        assert result[0]["function"]["description"] == "Get weather info"
        assert "parameters" in result[0]["function"]

    def test_multiple_tools(self):
        """Test converting multiple tools."""
        tools = [
            AnthropicTool(name="tool1", input_schema={}),
            AnthropicTool(name="tool2", input_schema={}),
        ]

        result = convert_anthropic_tools_to_internal(tools)

        assert len(result) == 2

    def test_tool_as_dict(self):
        """Test converting tool as dict."""
        tools = [
            {
                "name": "search",
                "description": "Search for info",
                "input_schema": {"type": "object"},
            }
        ]

        result = convert_anthropic_tools_to_internal(tools)

        assert result[0]["function"]["name"] == "search"

    def test_drops_server_side_web_search(self):
        """Anthropic web_search server-side tool is dropped (not executable)."""
        tools = [AnthropicTool(type="web_search_20250305", name="web_search")]

        result = convert_anthropic_tools_to_internal(tools)

        assert result is None

    def test_drops_server_side_code_execution(self):
        """Anthropic code_execution server-side tool is dropped."""
        tools = [
            AnthropicTool(type="code_execution_20250825", name="code_execution"),
        ]

        result = convert_anthropic_tools_to_internal(tools)

        assert result is None

    @pytest.mark.parametrize(
        "tool_type,name",
        [
            ("bash_20250124", "bash"),
            ("text_editor_20250728", "str_replace_editor"),
            ("computer_20250124", "computer"),
        ],
    )
    def test_drops_bash_text_editor_computer(self, tool_type, name):
        """Computer-use tool family (bash/text_editor/computer) is dropped."""
        tools = [AnthropicTool(type=tool_type, name=name)]

        result = convert_anthropic_tools_to_internal(tools)

        assert result is None

    def test_keeps_user_tools_drops_server_side(self):
        """Mixed: user tool is forwarded, server-side tool is dropped."""
        tools = [
            AnthropicTool(name="get_weather", input_schema={"type": "object"}),
            AnthropicTool(type="web_search_20250305", name="web_search"),
        ]

        result = convert_anthropic_tools_to_internal(tools)

        assert len(result) == 1
        assert result[0]["function"]["name"] == "get_weather"

    def test_drop_logs_at_info(self, caplog):
        """Dropping server-side tools emits an INFO log naming each one."""
        tools = [
            AnthropicTool(type="web_search_20250305", name="web_search"),
            AnthropicTool(type="code_execution_20250825", name="code_execution"),
        ]

        with caplog.at_level(logging.INFO, logger="omlx.api.anthropic_utils"):
            convert_anthropic_tools_to_internal(tools)

        joined = "\n".join(caplog.messages)
        assert "Dropped 2" in joined
        assert "web_search_20250305:web_search" in joined
        assert "code_execution_20250825:code_execution" in joined

    def test_unknown_type_prefix_is_treated_as_user_tool(self):
        """Unknown type with input_schema is forwarded as a user tool."""
        tools = [
            AnthropicTool(
                name="custom",
                type="unknown_kind_v1",
                input_schema={"type": "object"},
            ),
        ]

        result = convert_anthropic_tools_to_internal(tools)

        assert len(result) == 1
        assert result[0]["function"]["name"] == "custom"
        assert result[0]["function"]["parameters"] == {"type": "object"}


class TestConvertInternalToAnthropicResponse:
    """Tests for convert_internal_to_anthropic_response function."""

    def test_basic_response(self):
        """Test converting basic response."""
        result = convert_internal_to_anthropic_response(
            text="Hello!",
            model="claude-3",
            prompt_tokens=10,
            completion_tokens=5,
            finish_reason="stop",
        )

        assert result.type == "message"
        assert result.role == "assistant"
        assert result.model == "claude-3"
        assert len(result.content) == 1
        assert result.content[0].text == "Hello!"
        assert result.stop_reason == "end_turn"
        assert result.usage.input_tokens == 10
        assert result.usage.output_tokens == 5

    def test_response_with_tool_calls(self):
        """Test converting response with tool calls."""
        tool_calls = [
            ToolCall(
                id="toolu_123",
                type="function",
                function=FunctionCall(
                    name="get_weather",
                    arguments='{"location": "Tokyo"}',
                ),
            )
        ]

        result = convert_internal_to_anthropic_response(
            text="",
            model="claude-3",
            prompt_tokens=10,
            completion_tokens=5,
            finish_reason="tool_calls",
            tool_calls=tool_calls,
        )

        assert result.stop_reason == "tool_use"
        tool_use_blocks = [c for c in result.content if c.type == "tool_use"]
        assert len(tool_use_blocks) == 1
        assert tool_use_blocks[0].name == "get_weather"

    def test_response_empty_text(self):
        """Test converting response with empty text."""
        result = convert_internal_to_anthropic_response(
            text="",
            model="claude-3",
            prompt_tokens=0,
            completion_tokens=0,
            finish_reason="stop",
        )

        # Should have at least one content block
        assert len(result.content) >= 1

    def test_no_cache_control_legacy_shape(self):
        """No cache_control: usage keeps the legacy shape (input=prompt, cache=0).

        Engine-internal prefix cache hits MUST NOT leak into the Anthropic
        cache fields when the client did not opt in via cache_control — that
        would violate the spec contract for input_tokens (#1487).
        """
        result = convert_internal_to_anthropic_response(
            text="hi",
            model="claude-3",
            prompt_tokens=100,
            completion_tokens=5,
            finish_reason="stop",
            cached_tokens=40,
            request_uses_cache_control=False,
        )

        assert result.usage.input_tokens == 100
        assert result.usage.cache_creation_input_tokens == 0
        assert result.usage.cache_read_input_tokens == 0

    def test_cache_control_cold_partitions_to_creation(self):
        """cache_control + cold prefix cache: input=0, cw=prompt, cr=0."""
        result = convert_internal_to_anthropic_response(
            text="hi",
            model="claude-3",
            prompt_tokens=100,
            completion_tokens=5,
            finish_reason="stop",
            cached_tokens=0,
            request_uses_cache_control=True,
        )

        assert result.usage.input_tokens == 0
        assert result.usage.cache_creation_input_tokens == 100
        assert result.usage.cache_read_input_tokens == 0

    def test_cache_control_warm_partitions_to_read(self):
        """cache_control + warm prefix hit: input=0, cw=tail, cr=hit."""
        result = convert_internal_to_anthropic_response(
            text="hi",
            model="claude-3",
            prompt_tokens=100,
            completion_tokens=5,
            finish_reason="stop",
            cached_tokens=20,
            request_uses_cache_control=True,
        )

        assert result.usage.input_tokens == 0
        assert result.usage.cache_creation_input_tokens == 80
        assert result.usage.cache_read_input_tokens == 20

    def test_usage_triple_is_disjoint_partition(self):
        """input + cw + cr must equal prompt_tokens in every accounting mode (#1487)."""
        for uses_cc in (True, False):
            for cached in (0, 25, 100, 200):
                result = convert_internal_to_anthropic_response(
                    text="hi",
                    model="claude-3",
                    prompt_tokens=100,
                    completion_tokens=5,
                    finish_reason="stop",
                    cached_tokens=cached,
                    request_uses_cache_control=uses_cc,
                )
                u = result.usage
                assert (
                    u.input_tokens
                    + u.cache_creation_input_tokens
                    + u.cache_read_input_tokens
                    == 100
                ), (
                    f"partition broken at uses_cc={uses_cc}, cached={cached}: "
                    f"{u.input_tokens} + {u.cache_creation_input_tokens} + "
                    f"{u.cache_read_input_tokens} != 100"
                )
                # cached_tokens > prompt_tokens must clamp, never under-report.
                assert u.cache_read_input_tokens <= 100


class TestRequestHasCacheControl:
    """Tests for request_has_cache_control — the gate for the Anthropic
    cache-usage partition (#1487)."""

    @staticmethod
    def _req(**overrides):
        kwargs = dict(
            model="claude-3",
            max_tokens=10,
            messages=[AnthropicMessage(role="user", content="hi")],
        )
        kwargs.update(overrides)
        return MessagesRequest(**kwargs)

    def test_no_cache_control_anywhere(self):
        assert request_has_cache_control(self._req()) is False

    def test_plain_string_system_never_signals(self):
        """system as a plain string can't carry cache_control."""
        req = self._req(system="You are helpful.")
        assert request_has_cache_control(req) is False

    def test_system_block_with_cache_control(self):
        req = self._req(
            system=[
                SystemContent(
                    type="text", text="ctx", cache_control={"type": "ephemeral"}
                )
            ]
        )
        assert request_has_cache_control(req) is True

    def test_system_block_without_cache_control(self):
        req = self._req(system=[SystemContent(type="text", text="ctx")])
        assert request_has_cache_control(req) is False

    def test_tool_with_cache_control(self):
        req = self._req(
            tools=[
                AnthropicTool(
                    name="get_weather",
                    input_schema={"type": "object"},
                    cache_control={"type": "ephemeral"},
                )
            ]
        )
        assert request_has_cache_control(req) is True

    def test_document_block_with_cache_control(self):
        doc = ContentBlockDocument(
            type="document",
            source={"type": "base64", "media_type": "text/plain", "data": ""},
            cache_control={"type": "ephemeral"},
        )
        req = self._req(messages=[AnthropicMessage(role="user", content=[doc])])
        assert request_has_cache_control(req) is True

    def test_text_block_with_cache_control(self):
        """A cache_control breakpoint set purely on a message text block must
        be detected, even when system / tools carry no breakpoint (#1487)."""
        block = ContentBlockText(text="big prefix", cache_control={"type": "ephemeral"})
        req = self._req(messages=[AnthropicMessage(role="user", content=[block])])
        assert request_has_cache_control(req) is True

    def test_tool_result_block_with_cache_control(self):
        block = ContentBlockToolResult(
            tool_use_id="tu_1",
            content="result",
            cache_control={"type": "ephemeral"},
        )
        req = self._req(messages=[AnthropicMessage(role="user", content=[block])])
        assert request_has_cache_control(req) is True

    def test_string_content_message_never_signals(self):
        """Plain-string message content can't carry cache_control."""
        req = self._req(messages=[AnthropicMessage(role="user", content="just text")])
        assert request_has_cache_control(req) is False


class TestMapFinishReasonToStopReason:
    """Tests for map_finish_reason_to_stop_reason function."""

    def test_stop_to_end_turn(self):
        """Test mapping stop -> end_turn."""
        result = map_finish_reason_to_stop_reason("stop", False)
        assert result == "end_turn"

    def test_length_to_max_tokens(self):
        """Test mapping length -> max_tokens."""
        result = map_finish_reason_to_stop_reason("length", False)
        assert result == "max_tokens"

    def test_tool_calls_to_tool_use(self):
        """Test mapping tool_calls -> tool_use."""
        result = map_finish_reason_to_stop_reason("tool_calls", False)
        assert result == "tool_use"

    def test_has_tool_calls_overrides(self):
        """Test that has_tool_calls overrides to tool_use."""
        result = map_finish_reason_to_stop_reason("stop", True)
        assert result == "tool_use"

    def test_none_reason(self):
        """Test mapping None reason."""
        result = map_finish_reason_to_stop_reason(None, False)
        assert result is None

    def test_unknown_reason(self):
        """Test mapping unknown reason defaults to end_turn."""
        result = map_finish_reason_to_stop_reason("unknown", False)
        assert result == "end_turn"


class TestSSEEventFormatters:
    """Tests for SSE event formatting functions."""

    def test_format_sse_event(self):
        """Test basic SSE event formatting."""
        result = format_sse_event("message_start", {"type": "message_start"})

        assert result.startswith("event: message_start\n")
        assert "data: " in result
        assert result.endswith("\n\n")

    def test_create_message_start_event(self):
        """Test creating message_start event."""
        result = create_message_start_event("msg_123", "claude-3", input_tokens=10)

        assert "event: message_start" in result
        assert "msg_123" in result
        assert "claude-3" in result

    def test_create_content_block_start_event_text(self):
        """Test creating content_block_start event for text."""
        result = create_content_block_start_event(0, "text")

        assert "event: content_block_start" in result
        assert '"index": 0' in result

    def test_create_content_block_start_event_tool_use(self):
        """Test creating content_block_start event for tool_use."""
        result = create_content_block_start_event(
            0, "tool_use", id="toolu_123", name="get_weather"
        )

        assert "event: content_block_start" in result
        assert "tool_use" in result

    def test_create_text_delta_event(self):
        """Test creating text delta event."""
        result = create_text_delta_event(0, "Hello")

        assert "event: content_block_delta" in result
        assert "text_delta" in result
        assert "Hello" in result

    def test_create_input_json_delta_event(self):
        """Test creating input_json_delta event."""
        result = create_input_json_delta_event(0, '{"location":')

        assert "event: content_block_delta" in result
        assert "input_json_delta" in result

    def test_create_content_block_stop_event(self):
        """Test creating content_block_stop event."""
        result = create_content_block_stop_event(0)

        assert "event: content_block_stop" in result
        assert '"index": 0' in result

    def test_create_message_delta_event(self):
        """Test creating message_delta event."""
        result = create_message_delta_event("end_turn", 10)

        assert "event: message_delta" in result
        assert "end_turn" in result
        assert '"output_tokens": 10' in result

    def test_create_message_delta_event_with_input_tokens(self):
        """Test creating message_delta event with input tokens."""
        result = create_message_delta_event("end_turn", 10, input_tokens=100)

        assert '"input_tokens": 100' in result

    def test_create_message_delta_event_cache_control_splits(self):
        """With cache_control present, usage splits into disjoint cache fields."""
        result = create_message_delta_event(
            "end_turn",
            10,
            input_tokens=100,
            cached_tokens=30,
            request_uses_cache_control=True,
        )

        assert '"input_tokens": 0' in result
        assert '"cache_creation_input_tokens": 70' in result
        assert '"cache_read_input_tokens": 30' in result

    def test_create_message_delta_event_no_cache_control_omits_cache_fields(self):
        """Without cache_control the cache fields stay absent — even if the
        engine's internal prefix cache hit (#1487)."""
        result = create_message_delta_event(
            "end_turn",
            10,
            input_tokens=100,
            cached_tokens=30,
            request_uses_cache_control=False,
        )

        assert '"input_tokens": 100' in result
        assert "cache_creation_input_tokens" not in result
        assert "cache_read_input_tokens" not in result

    def test_create_message_stop_event(self):
        """Test creating message_stop event."""
        result = create_message_stop_event()

        assert "event: message_stop" in result

    def test_create_ping_event(self):
        """Test creating ping event."""
        result = create_ping_event()

        assert "event: ping" in result

    def test_create_error_event(self):
        """Test creating error event."""
        result = create_error_event("api_error", "Something went wrong")

        assert "event: error" in result
        assert "api_error" in result
        assert "Something went wrong" in result


class TestExtractHarmonyMessages:
    """Tests for extract_harmony_messages function."""

    def test_simple_message(self):
        """Test extracting simple message."""
        messages = [Message(role="user", content="Hello")]

        result = extract_harmony_messages(messages)

        assert len(result) == 1
        assert result[0]["role"] == "user"
        assert result[0]["content"] == "Hello"

    def test_tool_message_preserved(self):
        """Test that tool messages preserve role and tool_call_id."""
        messages = [
            Message(
                role="tool",
                content='{"result": "success"}',
                tool_call_id="call_123",
            )
        ]

        result = extract_harmony_messages(messages)

        assert result[0]["role"] == "tool"
        assert result[0]["tool_call_id"] == "call_123"

    def test_assistant_tool_calls_preserved(self):
        """Test that assistant tool_calls are preserved."""
        messages = [
            Message(
                role="assistant",
                content="",
                tool_calls=[
                    {
                        "id": "call_123",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"location": "Tokyo"}',
                        },
                    }
                ],
            )
        ]

        result = extract_harmony_messages(messages)

        assert "tool_calls" in result[0]
        assert len(result[0]["tool_calls"]) == 1
        assert result[0]["tool_calls"][0]["function"]["name"] == "get_weather"

    def test_tool_message_with_content_part_list(self):
        """Test that tool messages with ContentPart list content are extracted properly."""
        messages = [
            Message(
                role="tool",
                content=[ContentPart(type="text", text='{"result": "success"}')],
                tool_call_id="call_123",
            )
        ]

        result = extract_harmony_messages(messages)

        assert result[0]["role"] == "tool"
        assert result[0]["tool_call_id"] == "call_123"
        # Harmony parses JSON content via _try_parse_json for |tojson compatibility
        assert not isinstance(result[0]["content"], list)

    def test_json_arguments_parsed(self):
        """Test that JSON arguments are parsed to dict."""
        messages = [
            Message(
                role="assistant",
                content="",
                tool_calls=[
                    {
                        "id": "call_123",
                        "function": {
                            "name": "test",
                            "arguments": '{"key": "value"}',
                        },
                    }
                ],
            )
        ]

        result = extract_harmony_messages(messages)

        # Arguments should be parsed as dict for chat_template
        args = result[0]["tool_calls"][0]["function"]["arguments"]
        assert isinstance(args, dict)
        assert args["key"] == "value"

    def test_tool_content_json_parsed(self):
        """Test that tool content JSON is parsed."""
        messages = [
            Message(
                role="tool",
                content='{"result": "success"}',
                tool_call_id="call_123",
            )
        ]

        result = extract_harmony_messages(messages)

        # Content should be parsed as dict
        content = result[0]["content"]
        assert isinstance(content, dict)
        assert content["result"] == "success"

    # -- dict input tests (issue #683) --

    def test_simple_dict_message(self):
        """Plain dict messages should work (Anthropic endpoint path)."""
        messages = [{"role": "user", "content": "Hello"}]

        result = extract_harmony_messages(messages)

        assert len(result) == 1
        assert result[0]["role"] == "user"
        assert result[0]["content"] == "Hello"

    def test_tool_dict_message(self):
        """Tool messages as dicts should preserve role and tool_call_id."""
        messages = [
            {
                "role": "tool",
                "content": '{"result": "ok"}',
                "tool_call_id": "call_abc",
            }
        ]

        result = extract_harmony_messages(messages)

        assert result[0]["role"] == "tool"
        assert result[0]["tool_call_id"] == "call_abc"
        assert isinstance(result[0]["content"], dict)

    def test_assistant_tool_calls_dict(self):
        """Assistant messages with tool_calls as dicts should work."""
        messages = [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_123",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "Tokyo"}',
                        },
                    }
                ],
            }
        ]

        result = extract_harmony_messages(messages)

        assert "tool_calls" in result[0]
        assert result[0]["tool_calls"][0]["function"]["name"] == "get_weather"
        assert isinstance(result[0]["tool_calls"][0]["function"]["arguments"], dict)

    def test_mixed_pydantic_and_dict_messages(self):
        """Mixed Pydantic Message and dict inputs should both work."""
        messages = [
            Message(role="system", content="You are helpful."),
            {"role": "user", "content": "Hi"},
        ]

        result = extract_harmony_messages(messages)

        assert len(result) == 2
        assert result[0]["role"] == "system"
        assert result[1]["role"] == "user"


class TestConsolidateSystemMessages:
    """Tests for system message consolidation."""

    def test_no_system_messages(self):
        """No system messages: return as-is."""
        msgs = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
        ]
        result = _consolidate_system_messages(msgs)
        assert result == msgs

    def test_system_already_first(self):
        """System message already at position 0: no change."""
        msgs = [
            {"role": "system", "content": "Be helpful"},
            {"role": "user", "content": "Hello"},
        ]
        result = _consolidate_system_messages(msgs)
        assert len(result) == 2
        assert result[0]["role"] == "system"
        assert result[0]["content"] == "Be helpful"

    def test_system_mid_conversation(self):
        """System message in the middle should move to front."""
        msgs = [
            {"role": "user", "content": "Hello"},
            {"role": "system", "content": "Be helpful"},
            {"role": "user", "content": "How are you?"},
        ]
        result = _consolidate_system_messages(msgs)
        assert len(result) == 3
        assert result[0]["role"] == "system"
        assert result[0]["content"] == "Be helpful"
        assert result[1]["role"] == "user"
        assert result[1]["content"] == "Hello"

    def test_multiple_system_messages_merged(self):
        """Multiple system messages should merge into one at position 0."""
        msgs = [
            {"role": "system", "content": "Instruction 1"},
            {"role": "user", "content": "Hello"},
            {"role": "system", "content": "Instruction 2"},
        ]
        result = _consolidate_system_messages(msgs)
        assert len(result) == 2
        assert result[0]["role"] == "system"
        assert result[0]["content"] == "Instruction 1\n\nInstruction 2"
        assert result[1]["role"] == "user"

    def test_empty_system_content_skipped(self):
        """System messages with empty content should be skipped."""
        msgs = [
            {"role": "user", "content": "Hello"},
            {"role": "system", "content": ""},
            {"role": "system", "content": "Real instruction"},
        ]
        result = _consolidate_system_messages(msgs)
        assert len(result) == 2
        assert result[0]["role"] == "system"
        assert result[0]["content"] == "Real instruction"

    def test_all_empty_system_returns_original(self):
        """All system messages empty: treated as no system messages."""
        msgs = [
            {"role": "system", "content": ""},
            {"role": "user", "content": "Hello"},
        ]
        result = _consolidate_system_messages(msgs)
        assert result == msgs

    def test_extract_text_content_developer_mid_conversation(self):
        """Developer role mid-conversation should consolidate to front."""
        messages = [
            Message(role="user", content="Hello"),
            Message(role="developer", content="New instructions"),
            Message(role="user", content="What now?"),
        ]
        result = extract_text_content(messages)
        assert result[0]["role"] == "system"
        assert result[0]["content"] == "New instructions"
        # user messages should be merged (consecutive after system removal)
        assert all(m["role"] != "system" for m in result[1:])

    def test_extract_text_content_preserves_tool_order(self):
        """Tool messages should keep relative order after consolidation."""
        messages = [
            Message(role="system", content="Be helpful"),
            Message(role="user", content="Call tool"),
            Message(role="assistant", content="OK"),
            Message(role="system", content="Extra instruction"),
            Message(role="user", content="Continue"),
        ]
        result = extract_text_content(messages)
        assert result[0]["role"] == "system"
        assert "Be helpful" in result[0]["content"]
        assert "Extra instruction" in result[0]["content"]
        assert result[1]["role"] == "user"

    def test_system_message_with_list_content(self):
        """System message with list content should extract text without crashing."""
        msgs = [
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": "Be helpful"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,abc"},
                    },
                ],
            },
            {"role": "user", "content": "Hello"},
        ]
        result = _consolidate_system_messages(msgs)
        assert result[0]["role"] == "system"
        assert isinstance(result[0]["content"], str)
        assert "Be helpful" in result[0]["content"]


class TestPrepareSystemMessagesForTemplate:
    """Tests for cache-preserving mid-conversation system handling."""

    class PreserveTokenizer:
        chat_template = "preserve-mid-system"

        def apply_chat_template(self, messages, **kwargs):
            return "\n".join(
                f"{msg['role']}:{msg.get('content', '')}" for msg in messages
            )

    class DropSystemTokenizer:
        chat_template = "drop-mid-system"

        def apply_chat_template(self, messages, **kwargs):
            return "\n".join(
                f"{msg['role']}:{msg.get('content', '')}"
                for msg in messages
                if msg["role"] != "system"
            )

    class MoveSystemToFrontTokenizer:
        chat_template = "move-mid-system"

        def apply_chat_template(self, messages, **kwargs):
            system = [m for m in messages if m["role"] == "system"]
            rest = [m for m in messages if m["role"] != "system"]
            ordered = system + rest
            return "\n".join(
                f"{msg['role']}:{msg.get('content', '')}" for msg in ordered
            )

    class ErrorTokenizer:
        chat_template = "error-mid-system"

        def apply_chat_template(self, messages, **kwargs):
            raise ValueError("system message must be first")

    class ToolsBranchTokenizer:
        chat_template = "tools-branch-mid-system"

        def apply_chat_template(self, messages, **kwargs):
            if kwargs.get("tools"):
                return "\n".join(
                    f"{msg['role']}:{msg.get('content', '')}" for msg in messages
                )
            return "user:__OMLX_MID_SYSTEM_PROBE_USER__"

    class ToolHistoryTokenizer(PreserveTokenizer):
        chat_template = "tool-history-mid-system"

        def apply_chat_template(self, messages, **kwargs):
            for index, message in enumerate(messages):
                if message["role"] != "tool":
                    continue
                if index == 0 or messages[index - 1]["role"] != "assistant":
                    raise ValueError("tool message must follow an assistant")
                tool_call_id = message.get("tool_call_id")
                tool_call_ids = {
                    call.get("id") for call in messages[index - 1].get("tool_calls", [])
                }
                if tool_call_id not in tool_call_ids:
                    raise ValueError("tool result must match a tool call")
            return super().apply_chat_template(messages, **kwargs)

    class LeadingSystemOnlyTokenizer(PreserveTokenizer):
        chat_template = "leading-system-only"

        def apply_chat_template(self, messages, **kwargs):
            for index, message in enumerate(messages):
                if message["role"] == "system" and index > 0:
                    raise ValueError("System message must be at the beginning.")
            return super().apply_chat_template(messages, **kwargs)

    class UserOnlyMidSystemTokenizer(PreserveTokenizer):
        chat_template = "user-only-mid-system"

        def apply_chat_template(self, messages, **kwargs):
            for index, message in enumerate(messages):
                if (
                    message["role"] == "system"
                    and index > 0
                    and messages[index - 1]["role"] != "user"
                ):
                    raise ValueError("mid-system message must follow a user")
            return super().apply_chat_template(messages, **kwargs)

    class ExplicitlyUnsupportedTokenizer(PreserveTokenizer):
        _omlx_supports_mid_system_messages = False

    class RelocatingTokenizer(ExplicitlyUnsupportedTokenizer):
        @staticmethod
        def _omlx_relocate_mid_system_messages(messages):
            return [
                {"role": "latest_reminder", "content": messages[1]["content"]},
                messages[0],
            ]

    def test_preserves_tail_system_when_template_keeps_position(self):
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "system", "content": "Plan mode"},
        ]

        result = prepare_system_messages_for_template(
            messages, self.PreserveTokenizer()
        )

        assert [m["role"] for m in result] == ["user", "system"]
        assert result[1]["content"] == "Plan mode"

    def test_declared_support_keeps_later_system_messages_in_place(self):
        tokenizer = self.ErrorTokenizer()
        tokenizer._omlx_supports_mid_system_messages = True
        messages = [
            {"role": "system", "content": "Leading"},
            {"role": "user", "content": "fix the bug"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "t1", "function": {"name": "Read", "arguments": {}}}
                ],
            },
            {"role": "tool", "tool_call_id": "t1", "content": "print('hi')"},
            {"role": "system", "content": "hook context"},
            {"role": "assistant", "content": "Done"},
            {"role": "system", "content": "reminder"},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:,"}},
                    {"type": "text", "text": "Next"},
                ],
            },
        ]

        result = prepare_system_messages_for_template(
            messages, tokenizer, unsupported_mid_system_policy="user_note_safe"
        )

        assert result == messages

    def test_explicit_capability_overrides_marker_order_false_positive(self):
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "system", "content": "Plan mode"},
        ]

        result = prepare_system_messages_for_template(
            messages,
            self.ExplicitlyUnsupportedTokenizer(),
            unsupported_mid_system_policy="user_note_safe",
        )

        assert [message["role"] for message in result] == ["user"]
        assert result[0]["content"].endswith("[System note]\nPlan mode\n[/System note]")

    def test_model_specific_relocation_precedes_capability_fallback(self):
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "system", "content": "Plan mode"},
        ]

        result = prepare_system_messages_for_template(
            messages,
            self.RelocatingTokenizer(),
            unsupported_mid_system_policy="user_note_safe",
        )

        assert result == [
            {"role": "latest_reminder", "content": "Plan mode"},
            {"role": "user", "content": "Hello"},
        ]

    def test_partial_mode_does_not_use_model_specific_relocation(self):
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "system", "content": "Plan mode"},
        ]

        result = prepare_system_messages_for_template(
            messages,
            self.RelocatingTokenizer(),
            is_partial=True,
            unsupported_mid_system_policy="user_note_safe",
        )

        assert result == [
            {"role": "system", "content": "Plan mode"},
            {"role": "user", "content": "Hello"},
        ]

    def test_preserves_between_turn_system_when_template_keeps_position(self):
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "system", "content": "Mode changed"},
            {"role": "assistant", "content": "OK"},
        ]

        result = prepare_system_messages_for_template(
            messages, self.PreserveTokenizer()
        )

        assert [m["role"] for m in result] == ["user", "system", "assistant"]

    def test_preserves_system_between_assistant_and_user_turns(self):
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
            {"role": "system", "content": "Output style changed"},
            {"role": "user", "content": "Continue"},
        ]

        assert (
            prepare_system_messages_for_template(messages, self.PreserveTokenizer())
            == messages
        )

        fallback = prepare_system_messages_for_template(
            messages, self.UserOnlyMidSystemTokenizer()
        )
        assert [m["role"] for m in fallback] == ["system", "user", "assistant", "user"]

    def test_preserves_between_system_after_tool_when_exact_probe_passes(self):
        messages = [
            {"role": "user", "content": "Use the lookup tool"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "function": {"name": "lookup", "arguments": {}},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "result"},
            {"role": "system", "content": "Runtime tip"},
            {"role": "assistant", "content": "Done"},
        ]

        result = prepare_system_messages_for_template(
            messages, self.ToolHistoryTokenizer()
        )

        assert result == messages

    def test_preserves_tail_system_after_tool_when_exact_probe_passes(self):
        messages = [
            {"role": "user", "content": "Use the lookup tool"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "function": {"name": "lookup", "arguments": {}},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "result"},
            {"role": "system", "content": "Runtime tip"},
        ]

        result = prepare_system_messages_for_template(
            messages, self.ToolHistoryTokenizer()
        )

        assert result == messages

    def test_falls_back_when_template_rejects_system_after_tool(self):
        tokenizer = self.UserOnlyMidSystemTokenizer()
        messages = [
            {"role": "user", "content": "Use the lookup tool"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "function": {"name": "lookup", "arguments": {}},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "result"},
            {"role": "system", "content": "Runtime tip"},
            {"role": "assistant", "content": "Done"},
        ]

        result = prepare_system_messages_for_template(
            messages,
            tokenizer,
            unsupported_mid_system_policy="user_note_safe",
        )

        assert [message["role"] for message in result] == [
            "user",
            "assistant",
            "tool",
            "user",
            "assistant",
        ]
        assert result[3]["content"] == "[System note]\nRuntime tip\n[/System note]"
        tokenizer.apply_chat_template(result)

    def test_merges_consecutive_tail_systems_in_place_when_preserved(self):
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "system", "content": "Plan mode"},
            {"role": "system", "content": "Date changed"},
        ]

        result = prepare_system_messages_for_template(
            messages, self.PreserveTokenizer()
        )

        assert [m["role"] for m in result] == ["user", "system"]
        assert result[1]["content"] == "Plan mode\n\nDate changed"

    def test_falls_back_when_template_drops_mid_system(self):
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "system", "content": "Plan mode"},
        ]

        result = prepare_system_messages_for_template(
            messages, self.DropSystemTokenizer()
        )

        assert [m["role"] for m in result] == ["system", "user"]
        assert result[0]["content"] == "Plan mode"

    def test_falls_back_when_template_moves_mid_system_to_front(self):
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "system", "content": "Plan mode"},
        ]

        result = prepare_system_messages_for_template(
            messages, self.MoveSystemToFrontTokenizer()
        )

        assert [m["role"] for m in result] == ["system", "user"]

    def test_falls_back_when_template_raises(self):
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "system", "content": "Plan mode"},
        ]

        result = prepare_system_messages_for_template(messages, self.ErrorTokenizer())

        assert [m["role"] for m in result] == ["system", "user"]

    def test_user_note_policy_appends_tail_system_to_user(self):
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "system", "content": "Plan mode"},
        ]

        result = prepare_system_messages_for_template(
            messages,
            self.ErrorTokenizer(),
            unsupported_mid_system_policy="user_note_safe",
        )

        assert [m["role"] for m in result] == ["user"]
        assert result[0]["content"] == (
            "Hello\n\n[System note]\nPlan mode\n[/System note]"
        )

    def test_user_note_policy_prepends_system_before_next_user(self):
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "OK"},
            {"role": "system", "content": "Plan mode"},
            {"role": "user", "content": "Continue"},
        ]

        result = prepare_system_messages_for_template(
            messages,
            self.ErrorTokenizer(),
            unsupported_mid_system_policy="user_note_safe",
        )

        assert [m["role"] for m in result] == ["user", "assistant", "user"]
        assert result[2]["content"] == (
            "[System note]\nPlan mode\n[/System note]\n\nContinue"
        )

    def test_user_note_policy_keeps_native_tool_history_when_safe(self):
        messages = [
            {"role": "user", "content": "Use the lookup tool"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "function": {"name": "lookup", "arguments": {}},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "result"},
            {"role": "user", "content": "Answer"},
            {"role": "system", "content": "Runtime tip"},
        ]

        result = prepare_system_messages_for_template(
            messages,
            self.ErrorTokenizer(),
            unsupported_mid_system_policy="user_note_safe",
        )

        assert [m["role"] for m in result] == [
            "user",
            "assistant",
            "tool",
            "user",
        ]
        assert result[3]["content"] == (
            "Answer\n\n[System note]\nRuntime tip\n[/System note]"
        )

    def test_user_note_policy_refuses_tool_call_boundary(self):
        messages = [
            {"role": "user", "content": "Use the lookup tool"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "function": {"name": "lookup", "arguments": {}},
                    }
                ],
            },
            {"role": "system", "content": "Runtime tip"},
            {"role": "tool", "tool_call_id": "call_1", "content": "result"},
        ]

        result = prepare_system_messages_for_template(
            messages,
            self.ErrorTokenizer(),
            unsupported_mid_system_policy="user_note_safe",
        )

        assert [m["role"] for m in result] == ["system", "user", "assistant", "tool"]

    @staticmethod
    def _tool_turn(call_id: str, result: str) -> list[dict]:
        return [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": "Read", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": call_id, "content": result},
        ]

    def test_user_note_policy_adds_user_note_after_tail_tool_result(self):
        messages = [
            {"role": "system", "content": "You are an agent."},
            {"role": "user", "content": "Fix the bug."},
            *self._tool_turn("c0", "print('hi')"),
            {"role": "system", "content": "PostToolUse hook: lint passed"},
        ]

        result = prepare_system_messages_for_template(
            messages,
            self.LeadingSystemOnlyTokenizer(),
            unsupported_mid_system_policy="user_note_safe",
        )

        assert [m["role"] for m in result] == [
            "system",
            "user",
            "assistant",
            "tool",
            "user",
        ]
        assert result[0]["content"] == "You are an agent."
        assert result[3]["content"] == "print('hi')"
        assert result[4]["content"] == (
            "[System note]\nPostToolUse hook: lint passed\n[/System note]"
        )

    def test_user_note_policy_adds_user_note_between_tool_result_and_assistant(
        self,
    ):
        messages = [
            {"role": "system", "content": "You are an agent."},
            {"role": "user", "content": "Fix the bug."},
            *self._tool_turn("c0", "print('hi')"),
            {"role": "system", "content": "PostToolUse hook: lint passed"},
            {"role": "assistant", "content": "Done."},
        ]

        result = prepare_system_messages_for_template(
            messages,
            self.LeadingSystemOnlyTokenizer(),
            unsupported_mid_system_policy="user_note_safe",
        )

        assert [m["role"] for m in result] == [
            "system",
            "user",
            "assistant",
            "tool",
            "user",
            "assistant",
        ]
        assert result[0]["content"] == "You are an agent."
        assert result[4]["content"] == (
            "[System note]\nPostToolUse hook: lint passed\n[/System note]"
        )

    def test_user_note_policy_refuses_system_between_tool_results(self):
        messages = [
            {"role": "user", "content": "Read both files."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c0", "function": {"name": "Read", "arguments": {}}},
                    {"id": "c1", "function": {"name": "Read", "arguments": {}}},
                ],
            },
            {"role": "tool", "tool_call_id": "c0", "content": "a"},
            {"role": "system", "content": "Runtime tip"},
            {"role": "tool", "tool_call_id": "c1", "content": "b"},
        ]

        result = prepare_system_messages_for_template(
            messages,
            self.LeadingSystemOnlyTokenizer(),
            unsupported_mid_system_policy="user_note_safe",
        )

        assert [m["role"] for m in result] == [
            "system",
            "user",
            "assistant",
            "tool",
            "tool",
        ]
        assert result[0]["content"] == "Runtime tip"

    def test_system_note_after_tool_result_keeps_prompt_append_only(self):
        tokenizer = self.LeadingSystemOnlyTokenizer()

        def conversation(turns):
            messages = [
                {"role": "system", "content": "You are an agent."},
                {"role": "user", "content": "Fix the bug."},
            ]
            for turn in range(turns):
                messages.extend(self._tool_turn(f"c{turn}", f"result {turn}"))
                messages.append(
                    {"role": "system", "content": f"PostToolUse hook note {turn}"}
                )
            return messages

        prompts = [
            tokenizer.apply_chat_template(
                prepare_system_messages_for_template(
                    conversation(turns),
                    tokenizer,
                    unsupported_mid_system_policy="user_note_safe",
                )
            )
            for turns in (1, 2, 3)
        ]

        assert prompts[0].startswith("system:You are an agent.\nuser:Fix the bug.")
        for earlier, later in zip(prompts, prompts[1:]):
            assert later.startswith(earlier)

    def test_anthropic_system_message_after_tool_result_keeps_prompt_append_only(
        self,
    ):
        tokenizer = self.LeadingSystemOnlyTokenizer()
        tokenizer.has_tool_calling = True

        def request(turns):
            messages = [{"role": "user", "content": "Fix the bug."}]
            for turn in range(turns):
                messages.append(
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "tool_use",
                                "id": f"t{turn}",
                                "name": "Read",
                                "input": {"file_path": "a.py"},
                            }
                        ],
                    }
                )
                messages.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": f"t{turn}",
                                "content": f"result {turn}",
                            }
                        ],
                    }
                )
                messages.append(
                    {"role": "system", "content": f"PostToolUse hook note {turn}"}
                )
            return MessagesRequest(
                model="claude-3",
                max_tokens=1024,
                system="You are Claude Code.",
                messages=messages,
            )

        prompts = []
        for turns in (1, 2, 3):
            messages = convert_anthropic_to_internal(
                request(turns),
                tokenizer=tokenizer,
                consolidate_system_messages=False,
            )
            prepared = prepare_system_messages_for_template(
                messages,
                tokenizer,
                unsupported_mid_system_policy="user_note_safe",
            )
            prompts.append(tokenizer.apply_chat_template(prepared))

        assert prompts[0].startswith("system:You are Claude Code.\nuser:")
        for earlier, later in zip(prompts, prompts[1:]):
            assert later.startswith(earlier)

    def test_user_note_policy_refuses_multimodal_user_target(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe this"},
                    {"type": "image_url", "image_url": {"url": "data:image/png,..."}},
                ],
            },
            {"role": "system", "content": "Runtime tip"},
        ]

        result = prepare_system_messages_for_template(
            messages,
            self.ErrorTokenizer(),
            unsupported_mid_system_policy="user_note_safe",
        )

        assert [m["role"] for m in result] == ["system", "user"]
        assert result[0]["content"] == "Runtime tip"

    def test_user_note_policy_merges_leading_system_messages(self):
        """Multiple leading system messages must be merged even when a
        mid-system message triggers the user_note_safe downgrade path.

        Regression test for: Codex App Desktop sends ``instructions`` plus a
        system/developer message in ``input``, producing two leading system
        messages.  When a later mid-system message triggers
        ``_downgrade_mid_system_to_user_notes``, the leading block was
        preserved as-is (two separate system messages), causing strict
        templates like Qwen3.6 to reject with
        "System message must be at the beginning."
        """
        messages = [
            {"role": "system", "content": "You are a helpful assistant"},
            {"role": "system", "content": "Be concise"},
            {"role": "user", "content": "Hello"},
            {"role": "system", "content": "Remember this"},
            {"role": "user", "content": "Continue"},
        ]

        result = prepare_system_messages_for_template(
            messages,
            self.ErrorTokenizer(),
            unsupported_mid_system_policy="user_note_safe",
        )

        # All leading system messages must be merged into one
        assert result[0]["role"] == "system"
        assert "You are a helpful assistant" in result[0]["content"]
        assert "Be concise" in result[0]["content"]
        # No second system message at position 1 — strict templates
        # (Qwen3.6) require a single system message at the beginning.
        assert result[1]["role"] != "system", (
            "Leading system messages were not merged — Qwen3.6-style "
            "templates would reject this with "
            "'System message must be at the beginning.'"
        )

    def test_falls_back_for_unsupported_mid_system_placement(self):
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "system", "content": "Plan mode"},
            {"role": "user", "content": "Continue"},
        ]

        result = prepare_system_messages_for_template(
            messages, self.PreserveTokenizer()
        )

        assert [m["role"] for m in result] == ["system", "user"]
        assert result[1]["content"] == "Hello\n\nContinue"

    def test_partial_mode_keeps_strict_fallback(self):
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "system", "content": "Plan mode"},
        ]

        result = prepare_system_messages_for_template(
            messages,
            self.PreserveTokenizer(),
            is_partial=True,
            unsupported_mid_system_policy="user_note_safe",
        )

        assert [m["role"] for m in result] == ["system", "user"]

    def test_probe_cache_key_distinguishes_tools_branch(self):
        tokenizer = self.ToolsBranchTokenizer()

        without_tools = chat_template_preserves_mid_system(tokenizer, tools=None)
        with_tools = chat_template_preserves_mid_system(
            tokenizer,
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "description": "Lookup.",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ],
        )

        assert without_tools is False
        assert with_tools is True

    def test_probe_cache_key_distinguishes_preceding_role(self):
        tokenizer = self.UserOnlyMidSystemTokenizer()

        after_user = chat_template_preserves_mid_system(
            tokenizer,
            preceding_role="user",
            placement="between",
        )
        after_tool = chat_template_preserves_mid_system(
            tokenizer,
            preceding_role="tool",
            placement="between",
        )

        assert after_user is True
        assert after_tool is False

    def test_budget_marker_system_after_tool_result_keeps_prompt_append_only(self):
        tokenizer = self.UserOnlyMidSystemTokenizer()

        def conversation(turns):
            messages = [
                {"role": "system", "content": "You are an agent."},
                {"role": "user", "content": "Fix the bug."},
            ]
            for turn in range(turns):
                messages.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": f"c{turn}",
                                "type": "function",
                                "function": {"name": "Read", "arguments": "{}"},
                            }
                        ],
                    }
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": f"c{turn}",
                        "content": f"result {turn}",
                    }
                )
                messages.append(
                    {
                        "role": "system",
                        "content": (
                            f"<total_tokens>{150000 - 1000 * turn} tokens left"
                            "</total_tokens>"
                        ),
                    }
                )
            return messages

        prompts = [
            tokenizer.apply_chat_template(
                prepare_system_messages_for_template(
                    conversation(turns),
                    tokenizer,
                    unsupported_mid_system_policy="user_note_safe",
                )
            )
            for turns in (1, 2, 3)
        ]

        for earlier, later in zip(prompts, prompts[1:]):
            assert later.startswith(earlier)

    def test_strips_marker_appended_to_leading_system(self):
        messages = [
            {
                "role": "system",
                "content": (
                    "You are an agent."
                    "\n\n<total_tokens>150000 tokens left</total_tokens>"
                ),
            },
            {"role": "user", "content": "Hello"},
        ]

        result = prepare_system_messages_for_template(
            messages, self.PreserveTokenizer()
        )

        assert result[0]["content"] == "You are an agent."

    def test_drops_marker_only_system_even_when_template_preserves_it(self):
        messages = [
            {"role": "system", "content": "You are an agent."},
            {"role": "user", "content": "Hello"},
            {
                "role": "system",
                "content": "<total_tokens>42 tokens left</total_tokens>",
            },
        ]

        result = prepare_system_messages_for_template(
            messages, self.PreserveTokenizer()
        )

        assert [message["role"] for message in result] == ["system", "user"]
        assert result[0]["content"] == "You are an agent."


class TestMergeConsecutiveRoles:
    """Tests for consecutive same-role message merging."""

    # --- Unit tests for _merge_consecutive_roles ---

    def test_empty_list(self):
        """Empty list should be returned as-is."""
        assert _merge_consecutive_roles([]) == []

    def test_single_message(self):
        """Single message should be returned unchanged."""
        msgs = [{"role": "user", "content": "Hello"}]
        result = _merge_consecutive_roles(msgs)
        assert len(result) == 1
        assert result[0]["content"] == "Hello"

    def test_consecutive_user_merged(self):
        """Two consecutive user messages should be merged."""
        msgs = [
            {"role": "user", "content": "First"},
            {"role": "user", "content": "Second"},
        ]
        result = _merge_consecutive_roles(msgs)
        assert len(result) == 1
        assert result[0]["role"] == "user"
        assert result[0]["content"] == "First\n\nSecond"

    def test_preserve_role_boundary_skips_merge(self):
        """Messages marked as tool-history boundaries must not merge."""
        msgs = [
            {"role": "user", "content": "First"},
            {"role": "user", "content": "Tool", "_preserve_role_boundary": True},
            {"role": "user", "content": "Third"},
        ]
        result = _merge_consecutive_roles(msgs)
        assert len(result) == 3

    def test_three_consecutive_user_merged(self):
        """Three consecutive user messages should all merge into one."""
        msgs = [
            {"role": "user", "content": "First"},
            {"role": "user", "content": "Second"},
            {"role": "user", "content": "Third"},
        ]
        result = _merge_consecutive_roles(msgs)
        assert len(result) == 1
        assert result[0]["content"] == "First\n\nSecond\n\nThird"

    def test_consecutive_assistant_merged(self):
        """Two consecutive assistant messages should be merged."""
        msgs = [
            {"role": "assistant", "content": "Part 1"},
            {"role": "assistant", "content": "Part 2"},
        ]
        result = _merge_consecutive_roles(msgs)
        assert len(result) == 1
        assert result[0]["content"] == "Part 1\n\nPart 2"

    def test_system_messages_not_merged(self):
        """Consecutive system messages should NOT be merged."""
        msgs = [
            {"role": "system", "content": "Instruction 1"},
            {"role": "system", "content": "Instruction 2"},
            {"role": "user", "content": "Hello"},
        ]
        result = _merge_consecutive_roles(msgs)
        assert len(result) == 3

    def test_tool_messages_not_merged(self):
        """Consecutive tool messages should NOT be merged."""
        msgs = [
            {"role": "tool", "content": "Result 1", "tool_call_id": "a"},
            {"role": "tool", "content": "Result 2", "tool_call_id": "b"},
        ]
        result = _merge_consecutive_roles(msgs)
        assert len(result) == 2

    def test_alternating_roles_unchanged(self):
        """Properly alternating messages should not be affected."""
        msgs = [
            {"role": "system", "content": "Be helpful"},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
            {"role": "user", "content": "How are you?"},
        ]
        result = _merge_consecutive_roles(msgs)
        assert len(result) == 4

    def test_empty_content_merge(self):
        """Merging with empty content should not add separators."""
        msgs = [
            {"role": "user", "content": "Hello"},
            {"role": "user", "content": ""},
        ]
        result = _merge_consecutive_roles(msgs)
        assert len(result) == 1
        assert result[0]["content"] == "Hello"

    def test_both_empty_content(self):
        """Merging two empty-content messages."""
        msgs = [
            {"role": "user", "content": ""},
            {"role": "user", "content": ""},
        ]
        result = _merge_consecutive_roles(msgs)
        assert len(result) == 1
        assert result[0]["content"] == ""

    def test_does_not_mutate_input(self):
        """Merging should not mutate the input list."""
        msgs = [
            {"role": "user", "content": "First"},
            {"role": "user", "content": "Second"},
        ]
        original_first = msgs[0]["content"]
        _merge_consecutive_roles(msgs)
        assert msgs[0]["content"] == original_first
        assert len(msgs) == 2

    def test_merge_list_content_with_string(self):
        """Merging list content (image) with string content should not crash."""
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Look at this"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,abc"},
                    },
                ],
            },
            {"role": "user", "content": "What do you think?"},
        ]
        result = _merge_consecutive_roles(msgs)
        assert len(result) == 1
        content = result[0]["content"]
        assert isinstance(content, list)
        types = [p["type"] for p in content]
        assert "image_url" in types
        assert "text" in types
        texts = [p["text"] for p in content if p["type"] == "text"]
        assert "Look at this" in texts
        assert "What do you think?" in texts

    def test_merge_string_with_list_content(self):
        """String content followed by list content should merge correctly."""
        msgs = [
            {"role": "user", "content": "Context text"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "See image"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,def"},
                    },
                ],
            },
        ]
        result = _merge_consecutive_roles(msgs)
        assert len(result) == 1
        content = result[0]["content"]
        assert isinstance(content, list)
        assert len(content) == 3  # text + text + image_url

    def test_merge_two_list_contents(self):
        """Two list contents should concatenate."""
        msgs = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,abc"},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,def"},
                    },
                ],
            },
        ]
        result = _merge_consecutive_roles(msgs)
        assert len(result) == 1
        content = result[0]["content"]
        assert isinstance(content, list)
        assert len(content) == 2

    def test_merge_empty_string_with_list_content(self):
        """Empty string + list content should take the list content."""
        msgs = [
            {"role": "user", "content": ""},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,abc"},
                    },
                ],
            },
        ]
        result = _merge_consecutive_roles(msgs)
        assert len(result) == 1
        content = result[0]["content"]
        assert isinstance(content, list)

    # --- Integration tests through extract_text_content ---

    def test_extract_text_content_merges_consecutive_user(self):
        """extract_text_content should merge consecutive user messages."""
        messages = [
            Message(role="user", content="Page content here"),
            Message(role="user", content="What is this about?"),
        ]
        result = extract_text_content(messages)
        assert len(result) == 1
        assert result[0]["role"] == "user"
        assert "Page content here" in result[0]["content"]
        assert "What is this about?" in result[0]["content"]

    def test_brave_leo_pattern(self):
        """Simulate Brave Leo BYOM: system + two consecutive user messages."""
        messages = [
            Message(role="system", content="You are a helpful assistant."),
            Message(role="user", content="Here is some context: blah blah"),
            Message(role="user", content="What does this mean?"),
        ]
        result = extract_text_content(messages)
        assert len(result) == 2  # system + merged user
        assert result[0]["role"] == "system"
        assert result[1]["role"] == "user"
        assert "blah blah" in result[1]["content"]
        assert "What does this mean?" in result[1]["content"]

    def test_extract_harmony_merges_consecutive_user(self):
        """extract_harmony_messages should merge consecutive user messages."""
        messages = [
            Message(role="user", content="First"),
            Message(role="user", content="Second"),
        ]
        result = extract_harmony_messages(messages)
        assert len(result) == 1
        assert result[0]["content"] == "First\n\nSecond"


class TestExtractMultimodalContent:
    """Tests for extract_multimodal_content normalization."""

    def test_tool_message_with_content_part_list(self):
        """Test that tool messages with ContentPart list content are converted to string."""
        messages = [
            Message(
                role="tool",
                content=[ContentPart(type="text", text='{"result": "success"}')],
                tool_call_id="call_123",
            )
        ]

        result = extract_multimodal_content(messages)

        assert len(result) == 1
        assert result[0]["role"] == "user"  # Converted to user (no has_tool_calling)
        assert "call_123" in result[0]["content"]
        assert "success" in result[0]["content"]
        assert isinstance(result[0]["content"], str)

    def test_tool_result_images_follow_the_tool_run_as_user_message(self):
        class NativeToolTokenizer:
            has_tool_calling = True

        ids = ("a", "b")
        calls = [
            {"id": tid, "function": {"name": "shot", "arguments": "{}"}} for tid in ids
        ]
        images = [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{tid}"}}
            for tid in ids
        ]
        messages = [
            Message(role="assistant", content="", tool_calls=calls),
            *(
                Message(
                    role="tool",
                    tool_call_id=tid,
                    content=[{"type": "text", "text": tid}, image],
                )
                for tid, image in zip(ids, images)
            ),
            Message(role="user", content="What changed?"),
        ]

        result = extract_multimodal_content(messages, tokenizer=NativeToolTokenizer())

        assert [msg["role"] for msg in result] == ["assistant", "tool", "tool", "user"]
        assert [msg["content"] for msg in result[1:3]] == ["a", "b"]
        assert result[3]["content"] == [
            *images,
            {"type": "text", "text": "What changed?"},
        ]

    def test_converts_input_text_and_input_image(self):
        """Responses-style input_text/input_image should normalize for VLM."""
        messages = [
            Message(
                role="user",
                content=[
                    {"type": "input_text", "text": "Describe this image"},
                    {"type": "input_image", "image_url": "/tmp/example.png"},
                ],
            )
        ]

        result = extract_multimodal_content(messages)

        assert len(result) == 1
        content = result[0]["content"]
        assert isinstance(content, list)
        assert content[0]["type"] == "text"
        assert content[0]["text"] == "Describe this image"
        assert content[1]["type"] == "image_url"
        assert content[1]["image_url"]["url"] == "/tmp/example.png"

    def test_converts_input_image_dict_shape(self):
        """input_image with image_url object should normalize to image_url."""
        messages = [
            Message(
                role="user",
                content=[
                    {"type": "text", "text": "Analyze"},
                    {
                        "type": "input_image",
                        "image_url": {"url": "https://example.com/a.png"},
                    },
                ],
            )
        ]

        result = extract_multimodal_content(messages)

        content = result[0]["content"]
        assert content[1]["type"] == "image_url"
        assert content[1]["image_url"]["url"] == "https://example.com/a.png"

    def test_normalizes_image_url_from_model_dump(self):
        """image_url items from model_dump should be normalized (strip extra keys)."""
        messages = [
            Message(
                role="user",
                content=[
                    {"type": "text", "text": "What is this?"},
                    {
                        "type": "image_url",
                        "text": None,
                        "image_url": {
                            "url": "data:image/png;base64,abc",
                            "detail": "auto",
                        },
                    },
                ],
            )
        ]
        result = extract_multimodal_content(messages)
        content = result[0]["content"]
        assert isinstance(content, list)
        img_part = content[1]
        assert img_part == {
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64,abc"},
        }
        assert "text" not in img_part
        assert "detail" not in img_part.get("image_url", {})

    def test_normalizes_image_url_string_form(self):
        """image_url with string value (not nested dict) should be normalized."""
        parts = _extract_multimodal_content_list(
            [
                {"type": "image_url", "image_url": "data:image/png;base64,abc"},
            ]
        )
        assert len(parts) == 1
        assert parts[0] == {
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64,abc"},
        }

    def test_converts_hf_image_part_with_data_uri(self):
        """{"type": "image", "image": "<data URI>"} keeps the image (#5471)."""
        message = Message(
            role="user",
            content=[
                {"type": "text", "text": "What color is this image?"},
                {"type": "image", "image": "data:image/png;base64,abc"},
            ],
        )

        result = extract_multimodal_content([message])

        assert result[0]["content"] == [
            {"type": "text", "text": "What color is this image?"},
            {
                "type": "image_url",
                "image_url": {"url": "data:image/png;base64,abc"},
            },
        ]

    def test_image_url_missing_url_dropped(self):
        """image_url item with no extractable URL should be dropped."""
        parts = _extract_multimodal_content_list(
            [
                {"type": "image_url", "image_url": None},
                {"type": "image_url"},
            ]
        )
        assert len(parts) == 0

    def test_input_audio_pass_through(self):
        """input_audio parts survive multimodal content extraction."""
        parts = _extract_multimodal_content_list(
            [
                {
                    "type": "input_audio",
                    "input_audio": {"data": "abc", "format": "wav"},
                },
            ]
        )
        assert len(parts) == 1
        assert parts[0] == {
            "type": "input_audio",
            "input_audio": {"data": "abc", "format": "wav"},
        }

    def test_input_audio_non_dict_dropped(self):
        """input_audio with non-dict data is dropped."""
        parts = _extract_multimodal_content_list(
            [
                {"type": "input_audio", "input_audio": None},
                {"type": "input_audio"},
            ]
        )
        assert len(parts) == 0

    def test_input_audio_preserved_with_image(self):
        """input_audio and image_url coexist in extracted parts."""
        parts = _extract_multimodal_content_list(
            [
                {"type": "text", "text": "Look and listen"},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,abc"},
                },
                {
                    "type": "input_audio",
                    "input_audio": {"data": "xyz", "format": "mp3"},
                },
            ]
        )
        assert len(parts) == 3
        types = [p["type"] for p in parts]
        assert types == ["text", "image_url", "input_audio"]

    def test_input_audio_with_model_dump(self):
        """input_audio from Pydantic model_dump works."""
        from unittest.mock import MagicMock

        audio_part = MagicMock()
        audio_part.model_dump.return_value = {
            "type": "input_audio",
            "input_audio": {"data": "audio_data", "format": "wav"},
        }
        parts = _extract_multimodal_content_list([audio_part])
        assert len(parts) == 1
        assert parts[0]["type"] == "input_audio"
        assert parts[0]["input_audio"]["format"] == "wav"

    @pytest.mark.parametrize("part_type", ["video_url", "input_video"])
    @pytest.mark.parametrize(
        "value", [{"url": "data:video/mp4;base64,AA=="}, "data:video/mp4;base64,AA=="]
    )
    def test_video_input_is_preserved(self, part_type, value):
        message = Message(role="user", content=[{"type": part_type, part_type: value}])
        parts = _extract_multimodal_content_list(message.content)

        assert parts == [
            {
                "type": "video_url",
                "video_url": {"url": "data:video/mp4;base64,AA=="},
            }
        ]


# =============================================================================
# Partial Mode & Name Preservation
# =============================================================================


class TestDetectAndStripPartial:
    """Tests for detect_and_strip_partial() helper."""

    def test_detects_partial_assistant(self):
        """Detects partial=True on final assistant message."""
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "{", "partial": True},
        ]
        assert detect_and_strip_partial(messages) is True

    def test_ignores_partial_non_assistant(self):
        """partial=True on non-assistant final message returns False."""
        messages = [
            {"role": "user", "content": "Hello", "partial": True},
        ]
        assert detect_and_strip_partial(messages) is False

    def test_strips_partial_from_all_messages(self):
        """partial field is removed from every message."""
        messages = [
            {"role": "user", "content": "Hello", "partial": False},
            {"role": "assistant", "content": "{", "partial": True},
        ]
        detect_and_strip_partial(messages)
        for msg in messages:
            assert "partial" not in msg

    def test_empty_messages(self):
        """Empty message list returns False without error."""
        assert detect_and_strip_partial([]) is False

    def test_no_partial_field(self):
        """Messages without partial field return False."""
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
        ]
        assert detect_and_strip_partial(messages) is False


class TestExtractTextContentPreservesNamePartial:
    """Tests that extract_text_content preserves name and partial fields."""

    def test_preserves_name_on_text_message(self):
        """name field survives extraction for text messages."""
        messages = [
            Message(role="assistant", content="Hello", name="Kimi"),
        ]
        result = extract_text_content(messages)
        assert result[0]["name"] == "Kimi"

    def test_preserves_partial_on_assistant(self):
        """partial field survives extraction for assistant messages."""
        messages = [
            Message(role="assistant", content="{", partial=True),
        ]
        result = extract_text_content(messages)
        assert result[0].get("partial") is True

    def test_no_name_when_absent(self):
        """name key is absent when not set on source message."""
        messages = [
            Message(role="user", content="Hello"),
        ]
        result = extract_text_content(messages)
        assert "name" not in result[0]

    def test_no_partial_when_false(self):
        """partial key is absent when False on source message."""
        messages = [
            Message(role="user", content="Hello"),
        ]
        result = extract_text_content(messages)
        assert "partial" not in result[0]

    def test_preserves_name_on_tool_call_message(self):
        """name field preserved on assistant message with tool_calls."""
        messages = [
            Message(
                role="assistant",
                content="Let me call a tool",
                name="Kimi",
                tool_calls=[
                    {"id": "1", "function": {"name": "search", "arguments": "{}"}}
                ],
            ),
        ]
        result = extract_text_content(messages)
        assert result[0].get("name") == "Kimi"

    def test_preserves_partial_on_tool_call_message(self):
        """partial field preserved on assistant message with tool_calls."""
        messages = [
            Message(
                role="assistant",
                content="Let me call a tool",
                partial=True,
                tool_calls=[
                    {"id": "1", "function": {"name": "search", "arguments": "{}"}}
                ],
            ),
        ]
        result = extract_text_content(messages)
        assert result[0].get("partial") is True

    def test_preserves_partial_on_tool_call_message_multimodal(self):
        """partial field preserved on assistant+tool_calls (multimodal path)."""
        messages = [
            Message(
                role="assistant",
                content="Let me call a tool",
                partial=True,
                tool_calls=[
                    {"id": "1", "function": {"name": "search", "arguments": "{}"}}
                ],
            ),
        ]
        result = extract_multimodal_content(messages)
        assert result[0].get("partial") is True

    def test_preserves_name_in_multimodal_extraction(self):
        """name field survives multimodal extraction."""
        messages = [
            Message(role="assistant", content="Hello", name="Kimi"),
        ]
        result = extract_multimodal_content(messages)
        assert result[0]["name"] == "Kimi"


class TestNameFieldSchemaAcceptance:
    """Tests that the `name` field is accepted by the Message schema.

    The `name` field is part of the OpenAI chat completion spec and used by
    models like Kimi K2/K2.5 for named-assistant persona rendering.  Many
    templates silently ignore it, so we cannot reliably assert on template
    output — but we CAN verify that the schema accepts it without error
    and that it survives message extraction for templates that do use it.

    On models that support it, the assistant `name` field acts as a
    probability space constraint — the same prompt produces distinctly
    different character voices depending on the name.  Models that ignore
    it simply drop the field harmlessly.

    Validated on Kimi-K2-Instruct-0905-mlx-3bit with a HHGTTG roleplay
    scenario (system: turn-based RP, user: Arthur banging on bathroom
    door, assistant: partial prefill "*" with name set).  Same prompt,
    three names, three distinct voices:

        name="Marvin the Paranoid Android":
            *door creaks open* ... "A damp towel is flung over the
            shower rail like a limp flag of surrender."

        name="Ford Prefect":
            *door slides open* ... "I seem to have mistaken this door
            for the entry to the relaxation chamber of the Starship
            Heart of Gold."

        name="Zaphod Beeblebrox":
            "Yes, yes, an hour is precisely how long it takes to
            negotiate a cease-fire between the fungal colonies behind
            the soap dish and the mildew syndicate under the sink."
    """

    def test_name_field_accepted_on_all_roles(self):
        """Message schema accepts name on user, assistant, and system roles."""
        msgs = [
            Message(
                role="system",
                content="This is a turn-based roleplaying session set in the "
                "Hitchhiker's Guide to the Galaxy universe.",
            ),
            Message(
                role="user",
                content="*bangs on the bathroom door* Oi! It's been an hour! "
                "Some of us need to use the facilities too, you know!",
                name="Arthur Dent",
            ),
            Message(
                role="assistant",
                content="*",
                name="Marvin the Paranoid Android",
                partial=True,
            ),
        ]
        # No ValidationError raised — schema accepts name on all roles
        assert msgs[1].name == "Arthur Dent"
        assert msgs[2].name == "Marvin the Paranoid Android"

    def test_name_field_survives_extraction_for_template(self):
        """name is carried through extract_text_content so templates can render it."""
        msgs = [
            Message(
                role="system",
                content="This is a turn-based roleplaying session set in the "
                "Hitchhiker's Guide to the Galaxy universe.",
            ),
            Message(
                role="user",
                content="*bangs on the bathroom door* Oi! It's been an hour! "
                "Some of us need to use the facilities too, you know!",
                name="Arthur Dent",
            ),
            Message(
                role="assistant",
                content="*",
                name="Marvin the Paranoid Android",
                partial=True,
            ),
        ]
        result = extract_text_content(msgs)

        # system message is consolidated to front; user and assistant follow
        assert result[1]["name"] == "Arthur Dent"
        assert result[2]["name"] == "Marvin the Paranoid Android"
        # partial also survives for the engine to consume
        assert result[2]["partial"] is True

    def test_name_absent_when_not_provided(self):
        """name key does not leak into message dicts when not set."""
        msgs = [Message(role="user", content="Hello")]
        result = extract_text_content(msgs)
        assert "name" not in result[0]


class TestDropVoidAssistantMessages:
    """Tests for _drop_void_assistant_messages."""

    def test_drops_empty_content_no_tool_calls(self):
        """Assistant message with empty content and no tool_calls should be dropped."""
        msgs = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": ""},
            {"role": "user", "content": "Again"},
        ]
        result = _drop_void_assistant_messages(msgs)
        assert len(result) == 2
        assert result[0]["role"] == "user"
        assert result[1]["role"] == "user"

    def test_drops_none_content_no_tool_calls(self):
        """Assistant message with None content and no tool_calls should be dropped."""
        msgs = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": None},
            {"role": "user", "content": "Again"},
        ]
        result = _drop_void_assistant_messages(msgs)
        assert len(result) == 2

    def test_keeps_assistant_with_content(self):
        """Assistant message with non-empty content should be kept."""
        msgs = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
            {"role": "user", "content": "Thanks"},
        ]
        result = _drop_void_assistant_messages(msgs)
        assert len(result) == 3

    def test_keeps_assistant_with_tool_calls(self):
        """Assistant message with tool_calls should be kept even if content is empty."""
        msgs = [
            {"role": "user", "content": "List files"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "1", "function": {"name": "ls"}}],
            },
            {"role": "user", "content": "Thanks"},
        ]
        result = _drop_void_assistant_messages(msgs)
        assert len(result) == 3

    def test_preserves_other_roles(self):
        """Non-assistant messages should never be dropped."""
        msgs = [
            {"role": "system", "content": ""},
            {"role": "user", "content": ""},
            {"role": "tool", "content": ""},
        ]
        result = _drop_void_assistant_messages(msgs)
        assert len(result) == 3

    def test_extract_text_content_drops_void_assistant(self):
        """Integration: extract_text_content should drop void assistant messages."""
        msgs = [
            Message(role="user", content="Hello"),
            Message(role="assistant", content=None),
            Message(role="user", content="Tell me about this repo"),
        ]
        result = extract_text_content(msgs)
        # The void assistant message should be dropped, and the two user
        # messages merged by _merge_consecutive_roles
        assert all(m["role"] != "assistant" or m.get("content") for m in result)

    def test_void_drop_then_merge_consecutive_users(self):
        """Dropping a void assistant between two users should merge them."""
        msgs = [
            Message(role="user", content="hello"),
            Message(role="assistant", content=None),
            Message(role="user", content="world"),
        ]
        result = extract_text_content(msgs)
        # void assistant dropped, then consecutive users merged
        assert len(result) == 1
        assert result[0]["role"] == "user"
        assert "hello" in result[0]["content"]
        assert "world" in result[0]["content"]

    def test_multimodal_void_drop_then_merge_consecutive_users(self):
        """The VLM path must also merge users left adjacent by the drop."""
        msgs = [
            Message(
                role="user",
                content=[
                    {"type": "text", "text": "look"},
                    {"type": "image_url", "image_url": {"url": "data:,a"}},
                ],
            ),
            Message(role="assistant", content=""),
            Message(role="user", content="world"),
        ]
        result = extract_multimodal_content(msgs)
        assert len(result) == 1
        assert result[0]["role"] == "user"
        assert [p["type"] for p in result[0]["content"]] == [
            "text",
            "image_url",
            "text",
        ]
        assert result[0]["content"][2]["text"] == "world"

    def test_multiple_void_assistants_merge_surrounding_users(self):
        """Multiple void assistants should be dropped and adjacent users merged."""
        msgs = [
            Message(role="user", content="a"),
            Message(role="assistant", content=None),
            Message(role="user", content="b"),
            Message(role="assistant", content="reply"),
            Message(role="user", content="c"),
            Message(role="assistant", content=None),
            Message(role="user", content="d"),
        ]
        result = extract_text_content(msgs)
        assert len(result) == 3
        assert result[0]["role"] == "user"
        assert "a" in result[0]["content"] and "b" in result[0]["content"]
        assert result[1]["role"] == "assistant"
        assert result[1]["content"] == "reply"
        assert result[2]["role"] == "user"
        assert "c" in result[2]["content"] and "d" in result[2]["content"]


class TestChatTemplateSupportsToolRole:
    """Tests for the chat-template tool-role probe (issue #1290)."""

    def test_returns_true_when_has_tool_calling_set(self):
        """Tokenizers flagged by mlx-lm/mlx-vlm pass through immediately."""

        class _Tok:
            has_tool_calling = True

        assert _chat_template_supports_tool_role(_Tok()) is True

    def test_returns_true_when_has_tool_calling_set_even_without_template(self):
        """Trust the upstream flag even if chat_template attr is missing."""

        class _Tok:
            has_tool_calling = True
            chat_template = None

        assert _chat_template_supports_tool_role(_Tok()) is True

    def test_returns_true_for_template_with_tool_role_branch(self):
        """Templates that branch on role == "tool" and emit tool_calls pass."""
        template = (
            "{%- for msg in messages %}"
            '{%- if msg.role == "tool" %}<tool>{{ msg.content }}</tool>'
            '{%- elif msg.role == "assistant" and msg.tool_calls %}'
            "{%- for tc in msg.tool_calls %}<tool_call>{{ tc }}</tool_call>{%- endfor %}"
            "{%- endif %}"
            "{%- endfor %}"
        )

        class _Tok:
            has_tool_calling = False
            chat_template = template

        assert _chat_template_supports_tool_role(_Tok()) is True

    def test_returns_false_for_template_without_tool_role(self):
        """Plain user/assistant templates must keep falling back to user."""
        template = (
            "{%- for msg in messages %}"
            '{%- if msg.role == "user" %}USER: {{ msg.content }}'
            '{%- elif msg.role == "assistant" %}AGENT: {{ msg.content }}'
            "{%- endif %}"
            "{%- endfor %}"
        )

        class _Tok:
            has_tool_calling = False
            chat_template = template

        assert _chat_template_supports_tool_role(_Tok()) is False

    def test_returns_false_when_only_tool_role_present(self):
        """Both the tool-role check and tool_calls must appear (false-positive guard)."""
        template = '{%- if msg.role == "tool" %}{{ msg.content }}{%- endif %}'

        class _Tok:
            has_tool_calling = False
            chat_template = template

        assert _chat_template_supports_tool_role(_Tok()) is False

    def test_returns_false_for_none_tokenizer(self):
        assert _chat_template_supports_tool_role(None) is False

    def test_returns_false_for_non_string_template(self):
        """chat_template may be a callable in mlx-lm — treat as unsupported."""

        class _Tok:
            has_tool_calling = False
            chat_template = lambda *a, **k: ""  # noqa: E731

        assert _chat_template_supports_tool_role(_Tok()) is False


class TestToolResultWithToolAwareTokenizer:
    """Tool results are kept as role:tool when the probe matches (#1290)."""

    @staticmethod
    def _tool_aware_tokenizer():
        class _Tok:
            has_tool_calling = False
            chat_template = (
                '{%- if msg.role == "tool" %}{{ msg.content }}'
                "{%- elif msg.tool_calls %}{{ msg.tool_calls }}{%- endif %}"
            )

        return _Tok()

    def test_extract_text_content_preserves_tool_role(self):
        messages = [
            Message(
                role="tool",
                content='{"result": "ok"}',
                tool_call_id="call_xyz",
            )
        ]
        result = extract_text_content(messages, tokenizer=self._tool_aware_tokenizer())
        assert len(result) == 1
        assert result[0]["role"] == "tool"
        assert result[0]["tool_call_id"] == "call_xyz"
        assert result[0]["content"] == '{"result": "ok"}'

    def test_extract_multimodal_content_preserves_tool_role(self):
        messages = [
            Message(
                role="tool",
                content=[ContentPart(type="text", text='{"result": "ok"}')],
                tool_call_id="call_xyz",
            )
        ]
        result = extract_multimodal_content(
            messages, tokenizer=self._tool_aware_tokenizer()
        )
        assert len(result) == 1
        assert result[0]["role"] == "tool"
        assert result[0]["tool_call_id"] == "call_xyz"

    def test_assistant_tool_calls_kept_structured(self):
        messages = [
            Message(
                role="assistant",
                content=None,
                tool_calls=[
                    {
                        "id": "call_xyz",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "Seoul"}',
                        },
                    }
                ],
            )
        ]
        result = extract_text_content(messages, tokenizer=self._tool_aware_tokenizer())
        assert len(result) == 1
        assert result[0]["role"] == "assistant"
        assert "tool_calls" in result[0]
        assert result[0]["tool_calls"][0]["function"]["name"] == "get_weather"
        # Arguments are parsed into dict for the chat template.
        assert result[0]["tool_calls"][0]["function"]["arguments"] == {"city": "Seoul"}


class TestCacheReasoningOutput:
    """Whether a reasoning request's output tokens are cacheable for the next turn."""

    @pytest.mark.parametrize(
        "forced, expected", [(None, False), (True, True), (False, False)]
    )
    def test_explicit_retention_off_with_native_reasoning(self, forced, expected):
        assert (
            cache_reasoning_output(
                ModelSettings(cache_reasoning_output=forced),
                native_reasoning=True,
                chat_template_kwargs={"preserve_thinking": False},
            )
            is expected
        )

    def test_follows_history_retention_by_default(self):
        from omlx.api.utils import cache_reasoning_output

        assert cache_reasoning_output(None, native_reasoning=False, chat_template_kwargs={}) is False
        assert cache_reasoning_output(None, native_reasoning=True, chat_template_kwargs={}) is True
        assert (
            cache_reasoning_output(
                None, native_reasoning=False, chat_template_kwargs={"preserve_thinking": True}
            )
            is True
        )

    def test_model_setting_overrides_detection(self):
        from types import SimpleNamespace

        from omlx.api.utils import cache_reasoning_output

        forced_on = SimpleNamespace(cache_reasoning_output=True)
        forced_off = SimpleNamespace(cache_reasoning_output=False)
        assert cache_reasoning_output(forced_on, native_reasoning=False, chat_template_kwargs={}) is True
        assert (
            cache_reasoning_output(
                forced_off, native_reasoning=True, chat_template_kwargs={"preserve_thinking": True}
            )
            is False
        )


class TestHistoryReasoningPolicy:
    """drop/trim of echoed reasoning on history turns (qwen4_moe 3-5k tok/turn bloat)."""

    def _messages(self):
        return [
            Message(role="user", content="task"),
            Message(role="assistant", reasoning_content="R1", content="A1"),
            Message(role="tool", content="result", tool_call_id="c1"),
            Message(role="assistant", reasoning_content="R2", content="A2"),
        ]

    def test_keep_unchanged_by_default(self):
        for history_reasoning in (None, "keep"):
            result = extract_text_content(
                self._messages(),
                native_reasoning_content=True,
                history_reasoning=history_reasoning,
            )
            assert result[1]["reasoning_content"] == "R1"
            assert result[3]["reasoning_content"] == "R2"

    def test_drop_removes_every_field(self):
        result = extract_text_content(
            self._messages(),
            native_reasoning_content=True,
            history_reasoning="drop",
        )
        assert all("reasoning_content" not in m for m in result)
        assert result[1]["content"] == "A1"
        assert result[3]["content"] == "A2"

    def test_drop_strips_inline_think_block(self):
        # Clients may inline reasoning into content instead of the field.
        messages = [Message(role="assistant", content="<think>R</think>A")]
        result = extract_text_content(
            messages, native_reasoning_content=True, history_reasoning="drop"
        )
        assert result[0]["content"] == "A"
        assert "reasoning_content" not in result[0]

    def test_trim_keeps_only_last_assistant(self):
        result = extract_multimodal_content(
            self._messages(),
            native_reasoning_content=True,
            history_reasoning="trim",
        )
        assert "reasoning_content" not in result[1]
        assert result[3]["reasoning_content"] == "R2"
        assert result[3]["content"] == "A2"

    def test_trim_without_assistant_keeps_nothing(self):
        messages = [Message(role="user", content="hi")]
        result = extract_text_content(
            messages, native_reasoning_content=True, history_reasoning="trim"
        )
        assert result == [{"role": "user", "content": "hi"}]

    def test_dict_policy_drop_and_trim(self):
        from omlx.api.utils import apply_history_reasoning_policy

        dicts = [
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "A1", "reasoning_content": "R1"},
            {"role": "assistant", "content": "<think>R2</think>A2"},
        ]
        apply_history_reasoning_policy(dicts, "drop")
        assert all("reasoning_content" not in m for m in dicts)
        assert dicts[2]["content"] == "A2"

        dicts = [
            {"role": "assistant", "content": "A1", "reasoning_content": "R1"},
            {"role": "assistant", "content": "A2", "reasoning_content": "R2"},
        ]
        apply_history_reasoning_policy(dicts, "trim")
        assert "reasoning_content" not in dicts[0]
        assert dicts[1]["reasoning_content"] == "R2"

    def test_dict_policy_keep_is_noop(self):
        from omlx.api.utils import apply_history_reasoning_policy

        dicts = [{"role": "assistant", "content": "A", "reasoning_content": "R"}]
        apply_history_reasoning_policy(dicts, None)
        apply_history_reasoning_policy(dicts, "keep")
        assert dicts[0]["reasoning_content"] == "R"

    def test_cache_reasoning_output_disabled_by_drop(self):
        # The next turn will not render this reasoning, so its output tokens
        # can never prefix-match a later prompt.
        assert (
            cache_reasoning_output(
                ModelSettings(),
                native_reasoning=True,
                chat_template_kwargs={},
                history_reasoning="drop",
            )
            is False
        )

    def test_cache_reasoning_output_kept_under_trim(self):
        # trim keeps the last assistant turn's reasoning, and next turn that
        # is this request's output.
        assert (
            cache_reasoning_output(
                ModelSettings(),
                native_reasoning=True,
                chat_template_kwargs={},
                history_reasoning="trim",
            )
            is True
        )

    def test_explicit_cache_setting_beats_policy(self):
        assert (
            cache_reasoning_output(
                ModelSettings(cache_reasoning_output=True),
                native_reasoning=True,
                chat_template_kwargs={},
                history_reasoning="drop",
            )
            is True
        )


class TestFindLoneSurrogate:
    def test_reports_lone_surrogate_path_and_accepts_paired(self):
        part = {"type": "text", "text": "hi \U0001f600"}
        body = {"messages": [{"content": [part]}]}
        assert find_lone_surrogate(body) is None

        part["text"] = "hi \ud83d"
        assert find_lone_surrogate(body) == "messages[0].content[0].text"
