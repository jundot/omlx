# SPDX-License-Identifier: Apache-2.0
"""Tests for token-id think-tag marking (#5969).

Qwen4 emits a real ``<think>``/``</think>`` boundary as its special token id
and a *quoted* tag — the model writing the same characters as data — as
ordinary text tokens. The text-level parsers cannot tell them apart;
ThinkTagMarker pairs tag occurrences with the token stream so only real
boundaries rewrite to the sentinels the parsers match.
"""

from types import SimpleNamespace

from omlx.api.thinking import (
    THINK_CLOSE_SENTINEL,
    THINK_OPEN_SENTINEL,
    ThinkingParser,
    extract_thinking,
    mark_think_tag_text,
    think_tag_marker,
)

_OPEN_ID = 151667
_CLOSE_ID = 151668


class FakeQwenTokenizer:
    """Minimal tokenizer: real think ids plus a per-token piece map."""

    name_or_path = "mlx-community/Qwen4-35B-A3B-oQ6e-mtp"
    think_start = "<think>"
    think_end = "</think>"
    think_start_id = _OPEN_ID
    think_end_id = _CLOSE_ID

    def __init__(self, pieces=None):
        self._pieces = dict(pieces or {})

    def piece(self, token_id):
        return self._pieces.get(token_id, f"tok{token_id}")

    def decode(self, ids):
        return "".join(self.piece(t) for t in ids)

    def encode(self, text, add_special_tokens=False):
        return [t for t, p in self._pieces.items() if p == text] or [0]

    def convert_tokens_to_ids(self, token):
        if token == "<think>":
            return _OPEN_ID
        if token == "</think>":
            return _CLOSE_ID
        return 0


class TextTagTokenizer(FakeQwenTokenizer):
    """A tokenizer without think tokens: it spells the tags in ordinary ones."""

    think_start_id = None
    think_end_id = None

    def __init__(self, pieces=None):
        super().__init__({1: "<", 2: "</", 3: "think", 4: ">", **(pieces or {})})

    def encode(self, text, add_special_tokens=False):
        return {"<think>": [1, 3, 4], "</think>": [2, 3, 4]}[text]

    def convert_tokens_to_ids(self, token):
        return None


def _marker(tokenizer=None, start_in_thinking=False):
    return think_tag_marker(
        tokenizer or FakeQwenTokenizer(), start_in_thinking=start_in_thinking
    )


def _parser(start_in_thinking=False, leading_only=True):
    return ThinkingParser(
        start_in_thinking=start_in_thinking,
        leading_only=leading_only,
        open_tag=THINK_OPEN_SENTINEL,
        close_tag=THINK_CLOSE_SENTINEL,
    )


def _marked_extract(text, token_ids, tokenizer=None, **kwargs):
    tokenizer = tokenizer or FakeQwenTokenizer()
    marker = think_tag_marker(
        tokenizer, start_in_thinking=kwargs.get("start_in_thinking", False)
    )
    assert marker is not None
    marked = marker.feed(text, token_ids) + marker.finish()
    return extract_thinking(
        marked,
        open_tag=THINK_OPEN_SENTINEL,
        close_tag=THINK_CLOSE_SENTINEL,
        **kwargs,
    )


class TestMarkerBasics:
    def test_marker_builds_for_qwen4(self):
        assert _marker() is not None

    def test_marker_none_without_think_ids(self):
        bare = SimpleNamespace(name_or_path="some-model", decode=lambda ids: "")
        assert think_tag_marker(bare) is None

    def test_marker_none_without_tokenizer(self):
        assert think_tag_marker(None) is None


class TestNonStreaming:
    def test_quoted_close_inside_reasoning_stays_thinking(self):
        """Repro 3: a </think> quoted inside reasoning must not close it."""
        tok = FakeQwenTokenizer(
            {
                10: "reasoning says </",
                11: "think> verbatim more",
                12: "The answer",
            }
        )
        text = "reasoning says </think> verbatim more</think>The answer"
        ids = [10, 11, _CLOSE_ID, 12]
        thinking, content = _marked_extract(
            text, ids, tok, leading_only=True, start_in_thinking=True
        )
        assert thinking == "reasoning says </think> verbatim more"
        assert content == "The answer"

    def test_quoted_tags_in_answer_stay_literal(self):
        """Repro: model quoting <think>...</think> in its answer keeps the
        characters in the content instead of splitting a new block."""
        tok = FakeQwenTokenizer(
            {
                10: "body",
                20: "see </",
                21: "think> and <",
                22: "think> tags",
                23: "done",
            }
        )
        text = "body</think>see </think> and <think> tags done"
        ids = [10, _CLOSE_ID, 20, 21, 22, 23]
        thinking, content = _marked_extract(
            text, ids, tok, leading_only=True, start_in_thinking=True
        )
        assert thinking == "body"
        assert content == "see </think> and <think> tags done"

    def test_no_token_ids_falls_back_to_text_level(self):
        """Engines without token forwarding keep legacy behavior."""
        text = "reasoning</think>Answer"
        thinking, content = _marked_extract(
            text, [], leading_only=True, start_in_thinking=True
        )
        assert thinking == "reasoning"
        assert content == "Answer"

    def test_unreported_parser_tags_split_on_the_text(self):
        """Only the quoted tag has ids, so the first tag must not take its event."""
        tok = TextTagTokenizer({10: "reasoning", 11: "end with `</", 12: ">` please"})
        text = "<think>\nreasoning\n</think>\nend with `</think>` please"
        assert _marked_extract(text, [10, 11, 3, 12], tok) == extract_thinking(text)

    def test_parser_reported_tags_replace_the_ids(self):
        text = "<think>quotes </think> here</think>and </think> there"
        marker = _marker(TextTagTokenizer())
        marked = marker.feed(text, [2, 3, 4], ["real", "text", "real", "text"])
        assert extract_thinking(
            marked, open_tag=THINK_OPEN_SENTINEL, close_tag=THINK_CLOSE_SENTINEL
        ) == ("quotes </think> here", "and </think> there")

    def test_no_think_ids_resolve_means_unmarked(self):
        bare = SimpleNamespace(name_or_path="plain")
        text = "a</think>b"
        assert mark_think_tag_text(text, [1, 2], bare) == text


class TestStreaming:
    def _run(self, chunks, tokenizer=None, **kw):
        marker = _marker(
            tokenizer=tokenizer,
            start_in_thinking=kw.get("start_in_thinking", False),
        )
        parser = _parser(
            start_in_thinking=kw.get("start_in_thinking", False),
            leading_only=kw.get("leading_only", True),
        )
        thinking = ""
        content = ""
        for text, ids in chunks:
            t, c = parser.feed(marker.feed(text, ids))
            thinking += t
            content += c
        t, c = parser.feed(marker.finish())
        thinking += t
        content += c
        t, c = parser.finish()
        thinking += t
        content += c
        return thinking, content

    def test_quoted_close_inside_reasoning_stream(self):
        tok = FakeQwenTokenizer(
            {
                10: "reasoning says </",
                11: "think> verbatim",
                12: " more",
                13: "The answer",
            }
        )
        chunks = [
            ("reasoning says </think> verbatim", [10, 11]),
            (" more</think>The answer", [12, _CLOSE_ID, 13]),
        ]
        thinking, content = self._run(chunks, tokenizer=tok, start_in_thinking=True)
        assert "</think>" not in content
        assert "The answer" in content
        assert "verbatim more" in thinking

    def test_quoted_tag_split_across_tokens(self):
        """A quoted </think> assembled from three ordinary pieces."""
        tok = FakeQwenTokenizer(
            {
                10: "the literal </",
                11: "thi",
                12: "nk> tag",
            }
        )
        chunks = [
            ("reasoning ", []),
            ("the literal </", [10]),
            ("thi", [11]),
            ("nk> tag", [12]),
            ("</think>done", [_CLOSE_ID]),
        ]
        thinking, content = self._run(chunks, tokenizer=tok, start_in_thinking=True)
        assert "literal </think> tag" in thinking
        assert content == "done"

    def test_quoted_open_tag_in_answer(self):
        chunks = [
            ("reasoning", [1]),
            ("</think>", [_CLOSE_ID]),
            ("use <think> like this", [2, 3, 4]),
        ]
        thinking, content = self._run(chunks, start_in_thinking=True)
        assert thinking == "reasoning"
        assert content == "use <think> like this"

    def test_real_open_mid_answer_not_reopened(self):
        """leading_only: after the block closes everything is content even
        when a quoted <think> appears."""
        chunks = [
            ("r", [1]),
            ("</think>", [_CLOSE_ID]),
            ("a <think> b", [2]),
            ("</think>", []),  # held text, ids dropped on flush chunk
        ]
        thinking, content = self._run(chunks, start_in_thinking=True)
        assert thinking == "r"
        assert content == "a <think> b</think>"

    def test_synthetic_prompt_prefix_opens(self):
        """The scheduler's literal <think> prepend has no token; it must
        still open the thinking channel."""
        chunks = [("<think>\nreasoning", [1]), ("</think>done", [_CLOSE_ID])]
        thinking, content = self._run(chunks, start_in_thinking=True)
        assert "reasoning" in thinking
        assert content == "done"

    def test_no_ids_stream_matches_legacy(self):
        marker = _marker()
        legacy = ThinkingParser(start_in_thinking=True, leading_only=True)
        parser = _parser(start_in_thinking=True)
        chunks = ["reasoning ", "more</think>", "answer"]
        got = ""
        want = ""
        for c in chunks:
            g = parser.feed(marker.feed(c, []))
            w = legacy.feed(c)
            got += "".join(g)
            want += "".join(w)
        got += "".join(parser.finish())
        want += "".join(legacy.finish())
        assert got == want
