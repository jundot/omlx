# SPDX-License-Identifier: Apache-2.0
"""Tests for thinking/reasoning content parser."""

from types import SimpleNamespace

import pytest

from omlx.api.thinking import ThinkingParser, extract_thinking, leading_thinking_only

class TestExtractThinking:
    """Tests for non-streaming extract_thinking()."""

    def test_basic_separation(self):
        """Standard <think>reasoning</think>answer case."""
        thinking, content = extract_thinking("<think>reasoning</think>Answer")
        assert thinking == "reasoning"
        assert content == "Answer"

    def test_minimax_m3_tag_separation(self):
        """MiniMax M3 <mm:think> tags are treated as thinking tags."""
        thinking, content = extract_thinking("<mm:think>reasoning</mm:think>Answer")
        assert thinking == "reasoning"
        assert content == "Answer"

    def test_no_thinking(self):
        """No think tags in text."""
        thinking, content = extract_thinking("Just a normal answer")
        assert thinking == ""
        assert content == "Just a normal answer"

    def test_empty_text(self):
        """Empty input."""
        thinking, content = extract_thinking("")
        assert thinking == ""
        assert content == ""

    def test_empty_think_block(self):
        """Empty <think></think> block."""
        thinking, content = extract_thinking("<think></think>Answer")
        assert thinking == ""
        assert content == "Answer"

    def test_think_only(self):
        """Only thinking content, no answer."""
        thinking, content = extract_thinking("<think>reasoning</think>")
        assert thinking == "reasoning"
        assert content == ""

    def test_multiline_thinking(self):
        """Thinking with newlines."""
        thinking, content = extract_thinking(
            "<think>\nLet me think...\nStep 1\nStep 2\n</think>Final answer"
        )
        assert "Let me think..." in thinking
        assert "Step 1" in thinking
        assert content == "Final answer"

    def test_open_tag_no_close_recovers_as_content(self):
        """Model opened ``<think>`` but never closed it — non-streaming
        path treats the body as content (matching the streaming
        recovery in ThinkingParser.finish())."""
        from omlx.api.thinking import extract_thinking
        thinking, content = extract_thinking("<think>\nthe whole answer body")
        assert thinking == ""
        assert content == "the whole answer body"

    def test_partial_no_open_tag(self):
        """Content before </think> without <think> tag (scheduler prefix case)."""
        thinking, content = extract_thinking("reasoning content</think>Answer")
        assert thinking == "reasoning content"
        assert content == "Answer"

    def test_multiple_think_blocks(self):
        """Multiple think blocks should all be extracted."""
        thinking, content = extract_thinking(
            "<think>first</think>middle<think>second</think>end"
        )
        assert "first" in thinking
        assert "second" in thinking
        assert "middle" in content
        assert "end" in content

    def test_thinking_with_special_chars(self):
        """Thinking with special characters."""
        thinking, content = extract_thinking(
            "<think>9.9 > 9.11 because...</think>9.9 is greater."
        )
        assert "9.9 > 9.11" in thinking
        assert content == "9.9 is greater."

    def test_thinking_with_newline_prefix(self):
        """Thinking with newline after tag (scheduler format)."""
        thinking, content = extract_thinking(
            "<think>\nLet me reason...\n</think>\nFinal answer."
        )
        assert "Let me reason..." in thinking
        assert "Final answer." in content

    def test_tag_free_text_always_classified_as_content(self):
        """Tag-free text is content, never thinking. Regression guard for
        issue #1348: in 0.3.9 the Responses API passed
        ``start_in_thinking=True`` here, which misclassified short tool-turn
        answers (no ``</think>``) as thinking and left ``output_text`` empty.
        Mirrors ``ThinkingParser.finish()`` recovery semantics."""
        thinking, content = extract_thinking("just the reasoning")
        assert thinking == ""
        assert content == "just the reasoning"

    def test_close_tag_only_partial_tail_branch(self):
        """Prompt pre-opened ``<think>``; model emits ``body</think>answer``
        (no opening tag in output). Partial-tail branch splits correctly."""
        thinking, content = extract_thinking(
            "thought process</think>visible answer"
        )
        assert thinking == "thought process"
        assert content == "visible answer"


class TestThinkingParser:
    """Tests for streaming ThinkingParser."""

    def test_basic_streaming(self):
        """Basic streaming with complete tags in one chunk."""
        parser = ThinkingParser()
        t, c = parser.feed("<think>reasoning</think>answer")
        assert t == "reasoning"
        assert c == "answer"

    def test_tag_split_across_chunks(self):
        """<think> tag split across two chunks."""
        parser = ThinkingParser()

        t1, c1 = parser.feed("<thi")
        assert t1 == ""
        assert c1 == ""  # Buffered

        t2, c2 = parser.feed("nk>reasoning</think>answer")
        assert t2 == "reasoning"
        assert c2 == "answer"

    def test_close_tag_split(self):
        """</think> tag split across chunks."""
        parser = ThinkingParser()

        t1, c1 = parser.feed("<think>reason")
        assert t1 == "reason"
        assert c1 == ""

        t2, c2 = parser.feed("ing</thi")
        assert t2 == "ing"
        assert c2 == ""  # </thi buffered

        t3, c3 = parser.feed("nk>answer")
        assert t3 == ""
        assert c3 == "answer"

    def test_no_thinking_content(self):
        """Regular content without think tags."""
        parser = ThinkingParser()
        t, c = parser.feed("Hello, world!")
        assert t == ""
        assert c == "Hello, world!"

    def test_empty_feed(self):
        """Empty string feed."""
        parser = ThinkingParser()
        t, c = parser.feed("")
        assert t == ""
        assert c == ""

    def test_thinking_only_stream(self):
        """Stream that contains only thinking."""
        parser = ThinkingParser()

        t1, c1 = parser.feed("<think>Let me think")
        assert t1 == "Let me think"
        assert c1 == ""

        t2, c2 = parser.feed(" more</think>")
        assert t2 == " more"
        assert c2 == ""

        t3, c3 = parser.finish()
        assert t3 == ""
        assert c3 == ""

    def test_finish_flushes_buffer(self):
        """finish() should flush partial tag buffer."""
        parser = ThinkingParser()

        t1, c1 = parser.feed("Hello <")
        assert c1 == "Hello "  # '<' buffered
        assert t1 == ""

        t2, c2 = parser.finish()
        assert c2 == "<"  # Flushed as content
        assert t2 == ""

    def test_not_a_tag(self):
        """< followed by non-tag content."""
        parser = ThinkingParser()
        t, c = parser.feed("a < b and c > d")
        assert t == ""
        assert c == "a < b and c > d"

    def test_multiple_chunks_progressive(self):
        """Progressive streaming: one or few chars at a time."""
        parser = ThinkingParser()
        full_text = "<think>reasoning</think>answer"

        all_thinking = []
        all_content = []
        for char in full_text:
            t, c = parser.feed(char)
            all_thinking.append(t)
            all_content.append(c)
        t, c = parser.finish()
        all_thinking.append(t)
        all_content.append(c)

        assert "".join(all_thinking) == "reasoning"
        assert "".join(all_content) == "answer"

    def test_transition_thinking_to_content(self):
        """Transition from thinking to content across chunks."""
        parser = ThinkingParser()

        t1, c1 = parser.feed("<think>step1")
        assert t1 == "step1"

        t2, c2 = parser.feed("</think>The answer is 42.")
        assert t2 == ""
        assert c2 == "The answer is 42."

    def test_angle_bracket_in_thinking(self):
        """Angle brackets inside thinking that are not tags."""
        parser = ThinkingParser()

        t1, c1 = parser.feed("<think>if x > 0 then y < 10")
        # The > and < characters should pass through since they don't form valid tags
        assert "x > 0" in t1 or "x > 0" in (t1 + parser._buffer)

    def test_recovery_when_no_close_tag_streams_as_content(self):
        """Model opened ``<think>`` but never emitted ``</think>``.

        For V4-Flash and similar models, the thinking close tag is
        sometimes skipped — the entire response streams as thinking
        and the visible answer body ends up empty. ``finish()`` recovers
        by re-emitting the accumulated thinking text as content so the
        client can render the body. The thinking deltas already streamed
        cannot be retracted, so the same text shows in both panels —
        documented UX trade-off.
        """
        parser = ThinkingParser()

        # Streamed chunks: open tag + free-form text, no close tag.
        chunks = [
            "<think>",
            "Hello world ",
            "this is the body of the response",
            ".",
        ]
        thinking_emitted = []
        content_emitted = []
        for chunk in chunks:
            t, c = parser.feed(chunk)
            thinking_emitted.append(t)
            content_emitted.append(c)
        t, c = parser.finish()
        thinking_emitted.append(t)
        content_emitted.append(c)

        thinking = "".join(thinking_emitted)
        content = "".join(content_emitted)

        # Live thinking deltas streamed normally during the response.
        assert "Hello world" in thinking
        assert "body of the response" in thinking
        # Recovery: same text re-emitted as content at finish().
        assert "Hello world" in content
        assert "body of the response" in content
        # No tag literals leaked into either panel.
        assert "<think>" not in thinking and "<think>" not in content
        assert "</think>" not in thinking and "</think>" not in content

    def test_no_recovery_when_close_tag_seen(self):
        """Normal path: ``</think>`` arrives, content streams live, no recovery."""
        parser = ThinkingParser()

        for chunk in ("<think>r1", "</think>", "answer"):
            parser.feed(chunk)
        t, c = parser.finish()

        # Recovery branch must not fire — content was already emitted.
        assert t == ""
        assert c == ""

    def test_no_recovery_when_content_emitted_alongside_thinking(self):
        """Mixed: model emitted some content before ever opening think.

        Recovery should only kick in when the model opens think and
        never closes AND no real content was streamed. If real content
        was already streamed (no thinking ever opened, or open then
        close then more content) the recovery branch must stay off.
        """
        parser = ThinkingParser()
        parser.feed("answer text")
        t, c = parser.finish()
        # Plain answer with no <think> tag — content streams live, finish
        # returns nothing.
        assert (t, c) == ("", "")

    def test_real_world_qwen3_output(self):
        """Simulate real Qwen3.5 output pattern."""
        parser = ThinkingParser()

        chunks = [
            "<think>\n",
            "The user wants me to ",
            "calculate 2+2.\n",
            "Let me think...\n",
            "2+2 = 4\n",
            "</think>\n",
            "The answer is ",
            "**4**.",
        ]

        all_thinking = []
        all_content = []
        for chunk in chunks:
            t, c = parser.feed(chunk)
            all_thinking.append(t)
            all_content.append(c)
        t, c = parser.finish()
        all_thinking.append(t)
        all_content.append(c)

        thinking = "".join(all_thinking)
        content = "".join(all_content)

        assert "calculate 2+2" in thinking
        assert "2+2 = 4" in thinking
        assert "The answer is" in content
        assert "**4**" in content
        assert "<think>" not in thinking
        assert "</think>" not in content

    def test_start_in_thinking_streams_as_thinking(self):
        """start_in_thinking=True: feed() treats incoming text as thinking
        until a </think> tag arrives."""
        parser = ThinkingParser(start_in_thinking=True)
        t1, c1 = parser.feed("step 1 ")
        t2, c2 = parser.feed("step 2")
        assert t1 == "step 1 "
        assert c1 == ""
        assert t2 == "step 2"
        assert c2 == ""

    def test_start_in_thinking_close_tag_switches_to_content(self):
        """start_in_thinking=True with model emitting `body</think>answer`."""
        parser = ThinkingParser(start_in_thinking=True)
        t1, c1 = parser.feed("body</think>answer")
        assert t1 == "body"
        assert c1 == "answer"

    def test_start_in_thinking_recovery_emits_thinking_as_content(self):
        """Recovery is intentional UX fallback: if start_in_thinking=True
        and no </think> ever arrives, finish() re-emits the accumulated
        thinking as content so the message body is not empty. The client
        ends up showing the same text in both panels — documented
        trade-off, not a bug. Guard against accidental regression."""
        parser = ThinkingParser(start_in_thinking=True)
        parser.feed("the whole answer ")
        parser.feed("never closed")
        t, c = parser.finish()
        assert t == ""
        assert c == "the whole answer never closed"

    def test_default_recovery_still_works(self):
        """Regression guard for the legacy recovery branch — default
        ThinkingParser (no start_in_thinking) with `<think>...` body and
        no closing tag still re-emits thinking as content."""
        parser = ThinkingParser()
        parser.feed("<think>open but never closed")
        t, c = parser.finish()
        assert t == ""
        assert c == "open but never closed"


class TestThinkingLeadingNewline:
    """The template's opening newline must not start a reasoning delta.

    Chat templates render ``<think>\\n``, so the model's first reasoning
    character is a newline that belongs to the template rather than to the
    reasoning. The non-streaming path drops it (``extract_thinking`` strips
    each ``<think>`` body), while ``ThinkingParser.feed()`` streamed it
    verbatim as the first ``reasoning_content`` delta — issue #3667.

    Streaming must drop exactly that opening run of newlines. The two plausible
    shortcuts are wrong and are pinned below: a per-delta ``lstrip()`` would
    also eat a later delta's leading newline, and ``strip()`` would also eat
    reasoning-internal indentation. Every case asserts the exact sequence of
    ``(thinking, content)`` tuples, so a wrong channel or a single dropped or
    added character fails.
    """

    _DROPPED = [
        (
            "explicit open tag",
            False,
            ["<think>\n", "\nThe user is asking"],
            [("", ""), ("The user is asking", "")],
        ),
        (
            "hy3 open tag",
            False,
            ["<think:opensource>\n", "\nreasoning"],
            [("", ""), ("reasoning", "")],
        ),
        (
            "start_in_thinking",
            True,
            ["\n\n", "\nThe user is asking"],
            [("", ""), ("The user is asking", "")],
        ),
        (
            "open tag split across chunks",
            False,
            ["<thi", "nk>\n", "\nreasoning"],
            [("", ""), ("", ""), ("reasoning", "")],
        ),
        (
            "new block after a closed block",
            False,
            ["answer<think>\n", "\nsecond block"],
            [("", "answer"), ("second block", "")],
        ),
    ]

    @pytest.mark.parametrize(
        "start_in_thinking,chunks,expected",
        [row[1:] for row in _DROPPED],
        ids=[row[0] for row in _DROPPED],
    )
    def test_opening_newlines_are_not_streamed(
        self, start_in_thinking, chunks, expected
    ):
        parser = ThinkingParser(start_in_thinking=start_in_thinking)
        assert [parser.feed(chunk) for chunk in chunks] == expected

    _PRESERVED = [
        (
            "internal newlines and indentation",
            False,
            ["<think>Let me:\n    x = 1\n    y = 2"],
            [("Let me:\n    x = 1\n    y = 2", "")],
        ),
        (
            "later delta keeps its leading newline (lstrip would break this)",
            True,
            ["\nthinking", "\n    second line"],
            [("thinking", ""), ("\n    second line", "")],
        ),
        (
            "empty and plain first deltas",
            True,
            ["", "step 1 "],
            [("", ""), ("step 1 ", "")],
        ),
        (
            "only \\n is dropped, not spaces (strip would break this)",
            True,
            ["\n   indented first line"],
            [("   indented first line", "")],
        ),
    ]

    @pytest.mark.parametrize(
        "start_in_thinking,chunks,expected",
        [row[1:] for row in _PRESERVED],
        ids=[row[0] for row in _PRESERVED],
    )
    def test_reasoning_formatting_is_preserved(
        self, start_in_thinking, chunks, expected
    ):
        parser = ThinkingParser(start_in_thinking=start_in_thinking)
        assert [parser.feed(chunk) for chunk in chunks] == expected

    def test_finish_and_non_streaming_paths_unchanged(self):
        """Regressions for the paths that were already correct.

        ``finish()``'s recovery flush must not resurrect the dropped newline,
        and the non-streaming ``extract_thinking`` must still strip.
        """
        parser = ThinkingParser(start_in_thinking=True)
        parser.feed("\nunfinished reasoning")
        assert parser.finish() == ("", "unfinished reasoning")
        assert extract_thinking("<think>\nreasoning</think>\n\nanswer") == (
            "reasoning",
            "answer",
        )
        assert extract_thinking("\nreasoning</think>\nanswer") == (
            "reasoning",
            "answer",
        )


class TestCleanSpecialTokens:
    """Tests for clean_special_tokens (preserves think tags)."""

    def test_preserves_think_tags(self):
        from omlx.api.utils import clean_special_tokens
        result = clean_special_tokens("<think>reasoning</think>Answer")
        assert "<think>reasoning</think>Answer" == result

    def test_removes_special_tokens(self):
        from omlx.api.utils import clean_special_tokens
        result = clean_special_tokens("<|im_end|>Hello<|endoftext|>")
        assert result == "Hello"

    def test_removes_minimax_m3_special_tokens(self):
        from omlx.api.utils import clean_special_tokens
        result = clean_special_tokens("]~!b[]~b]Hello[e~[]!p~[]!d~[")
        assert result == "Hello"

    def test_removes_special_preserves_think(self):
        from omlx.api.utils import clean_special_tokens
        result = clean_special_tokens(
            "<|im_start|><think>reasoning</think>Answer<|im_end|>"
        )
        assert "<think>reasoning</think>Answer" == result


class TestCleanOutputTextBackwardCompat:
    """Verify clean_output_text still strips thinking (backward compat)."""

    def test_still_removes_thinking(self):
        from omlx.api.utils import clean_output_text
        result = clean_output_text("<think>reasoning</think>Answer")
        assert result == "Answer"

    def test_still_removes_partial_think(self):
        from omlx.api.utils import clean_output_text
        result = clean_output_text("reasoning content</think>Answer")
        assert result == "Answer"

    def test_still_removes_special_tokens(self):
        from omlx.api.utils import clean_output_text
        result = clean_output_text("<|im_end|>Hello<|endoftext|>")
        assert result == "Hello"


@pytest.mark.parametrize(
    "text, expected",
    [
        ("<think>unfinished", ("unfinished", "")),
        ("<think>unfinished</thi", ("unfinished</thi", "")),
        ("<think>done</think>answer", ("done", "answer")),
        ("<think>first</think>answer<think>second", ("first\nsecond", "answer")),
        ("plain answer", ("", "plain answer")),
    ],
)
def test_extract_truncated_thinking_preserves_channels(text, expected):
    assert extract_thinking(text, truncated=True) == expected


@pytest.mark.parametrize("prompt_opened", [False, True])
def test_truncated_stream_flushes_partial_tag_only_as_thinking(prompt_opened):
    parser = ThinkingParser(start_in_thinking=prompt_opened)
    prefix = "" if prompt_opened else "<think>"
    assert parser.feed(prefix + "unfinished</thi") == ("unfinished", "")
    assert parser.finish(truncated=True) == ("</thi", "")
    assert parser.finish(truncated=True) == ("", "")


@pytest.mark.parametrize(
    "text, prompt_opened, expected",
    [
        # Thinking off: think tags inside the answer (code that handles them).
        (
            "```python\n# Strip ``<think>...</think>`` spans.\n```\nand <think> again",
            False,
            (
                "",
                "```python\n# Strip ``<think>...</think>`` spans.\n```\nand <think> again",
            ),
        ),
        # The leading block is thinking; later tags are answer text.
        (
            "<think>\nplan\n</think>\n\nUse <think>x</think> here",
            False,
            ("plan", "Use <think>x</think> here"),
        ),
        # Thinking skipped: the answer follows a bare close tag.
        (
            "</think>\n\nUse <think>x</think> here",
            False,
            ("", "Use <think>x</think> here"),
        ),
        # The prompt opened the block, with and without the scheduler prefix.
        ("reason</think>answer <think>", True, ("reason", "answer <think>")),
        ("<think>\nreason</think>answer", True, ("reason", "answer")),
    ],
)
def test_leading_only_thinking_keeps_later_tags_in_the_answer(
    text, prompt_opened, expected
):
    assert (
        extract_thinking(text, start_in_thinking=prompt_opened, leading_only=True)
        == expected
    )
    parser = ThinkingParser(start_in_thinking=prompt_opened, leading_only=True)
    thinking = content = ""
    for start in range(0, len(text), 3):
        t, c = parser.feed(text[start : start + 3])
        thinking += t
        content += c
    t, c = parser.finish()
    assert ((thinking + t).strip(), (content + c).strip()) == expected


@pytest.mark.parametrize(
    "text, truncated, expected",
    [
        # Prompt-opened block cut off by max_tokens stays reasoning.
        ("unfinished", True, ("unfinished", "")),
        ("first</think>answer<think>second", True, ("first\nsecond", "answer")),
        ("done</think>answer", False, ("done", "answer")),
        (
            "first</think>answer<think>second</think>more",
            False,
            ("first\nsecond", "answermore"),
        ),
        # An unclosed block that ended normally is still recovered as the
        # answer, as ThinkingParser.finish() does for streams.
        ("never closed", False, ("", "never closed")),
        # An opener already present is kept, not doubled.
        ("<think>echoed</think>answer", False, ("echoed", "answer")),
        ("\n<think>echoed</think>answer", False, ("echoed", "answer")),
        ("<mm:think>echoed</mm:think>answer", False, ("echoed", "answer")),
    ],
)
def test_extract_prompt_opened_thinking(text, truncated, expected):
    assert (
        extract_thinking(text, truncated=truncated, start_in_thinking=True) == expected
    )


@pytest.mark.parametrize(
    "text, truncated",
    [("unfinished", True), ("done</think>answer", False)],
)
def test_prompt_opened_complete_text_matches_stream(text, truncated):
    parser = ThinkingParser(start_in_thinking=True)
    parts = [parser.feed(text), parser.finish(truncated=truncated)]
    streamed = ("".join(p[0] for p in parts), "".join(p[1] for p in parts))
    assert (
        extract_thinking(text, truncated=truncated, start_in_thinking=True) == streamed
    )


def test_qwen3_keeps_quoted_think_tags_in_the_answer():
    qwen = SimpleNamespace(
        think_start="<think>", name_or_path="Jundot/Qwen3.8-Flash-Next-oQ4e-mtp"
    )
    other = SimpleNamespace(
        think_start="<think>", name_or_path="mlx-community/DeepSeek-V4.1-Flash"
    )
    assert leading_thinking_only(qwen)
    assert not leading_thinking_only(other)
    answer = "BEFORE\npattern = re.compile(r'<think>.*?</think>', re.S)\nAFTER"
    text = "<think>\nplan\n</think>\n\n" + answer
    assert extract_thinking(text, leading_only=leading_thinking_only(qwen)) == (
        "plan",
        answer,
    )
