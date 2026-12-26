# SPDX-License-Identifier: Apache-2.0
"""
Thinking/reasoning content parser for separating <think>...</think> blocks.

Provides both streaming (ThinkingParser) and non-streaming (extract_thinking)
interfaces for separating reasoning content from regular response content.

Used by reasoning models like DeepSeek R1, Qwen3/3.5, MiniMax that wrap
their chain-of-thought reasoning in <think>...</think> tags.
"""

import json
import re
from collections import deque
from collections.abc import Callable, Sequence
from typing import List, Optional, Tuple

from ..utils.tokenizer import is_gemma4_model, is_qwen3_model

# Tags used for thinking blocks
_OPEN_TAG = "<think>"
_CLOSE_TAG = "</think>"
_OPEN_LEN = len(_OPEN_TAG)  # 7
_CLOSE_LEN = len(_CLOSE_TAG)  # 8
_MINIMAX_OPEN_TAG = "<mm:think>"
_MINIMAX_CLOSE_TAG = "</mm:think>"
_HY3_OPEN_TAG = "<think:opensource>"
_HY3_CLOSE_TAG = "</think:opensource>"


def normalize_think_tags(text: str) -> str:
    return (
        text.replace(_MINIMAX_OPEN_TAG, _OPEN_TAG)
        .replace(_MINIMAX_CLOSE_TAG, _CLOSE_TAG)
        .replace(_HY3_OPEN_TAG, _OPEN_TAG)
        .replace(_HY3_CLOSE_TAG, _CLOSE_TAG)
    )


# Regex for non-streaming extraction (complete text)
_THINKING_PATTERN = re.compile(r"<think>(.*?)</think>", re.DOTALL)
# Handle case where <think> is missing but </think> is present
# (scheduler prepends <think>\n but the tag may be split)
_THINKING_TAIL_PATTERN = re.compile(r"^(.*?)</think>", re.DOTALL)


def _safe_tokenizer_attr(tokenizer, attr: str, default=None):
    if tokenizer is None:
        return default
    try:
        return getattr(tokenizer, attr, default)
    except (AttributeError, TypeError, ValueError):
        return default


def _single_token_id(value) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _convert_token_to_id(tokenizer, token: str) -> int | None:
    convert = _safe_tokenizer_attr(tokenizer, "convert_tokens_to_ids")
    if not callable(convert):
        return None
    try:
        token_id = convert(token)
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
    if token_id == _safe_tokenizer_attr(tokenizer, "unk_token_id"):
        return None
    return _single_token_id(token_id)


def _encode_prompt_ids(tokenizer, prompt: str) -> list[int] | None:
    encode = _safe_tokenizer_attr(tokenizer, "encode")
    if not callable(encode):
        return None
    try:
        return list(encode(prompt, add_special_tokens=False))
    except TypeError:
        try:
            return list(encode(prompt))
        except Exception:
            return None
    except Exception:
        return None


def _think_end_token_ids(tokenizer) -> list[int] | None:
    think_end_id = _single_token_id(_safe_tokenizer_attr(tokenizer, "think_end_id"))
    if think_end_id is not None:
        return [think_end_id]

    think_end_tag = _safe_tokenizer_attr(tokenizer, "think_end", _CLOSE_TAG)
    encoded = _encode_prompt_ids(tokenizer, think_end_tag or _CLOSE_TAG)
    if encoded:
        return encoded

    token_id = _convert_token_to_id(tokenizer, _CLOSE_TAG)
    if token_id is not None:
        return [token_id]
    return None


_TURN_START_TAGS = (
    "<|im_start|>",
    "<|start_header_id|>",
    "<start_of_turn>",
    "<｜Assistant｜>",
    "[/INST]",
    "[/TOOL_RESULTS]",
    "[/SYSTEM_PROMPT]",
)


def final_turn_start(tokenizer, prompt_token_ids: Sequence[int]) -> int | None:
    """Return the index of the last chat turn marker, or None."""
    markers = {
        token_id
        for token_id in (
            _convert_token_to_id(tokenizer, tag) for tag in _TURN_START_TAGS
        )
        if token_id is not None
    }
    if not markers:
        return None
    for index in range(len(prompt_token_ids) - 1, -1, -1):
        if prompt_token_ids[index] in markers:
            return index
    return None


def _think_start_token_ids(tokenizer) -> list[int] | None:
    think_start_id = _single_token_id(_safe_tokenizer_attr(tokenizer, "think_start_id"))
    if think_start_id is not None:
        return [think_start_id]

    think_start_tag = _safe_tokenizer_attr(tokenizer, "think_start", _OPEN_TAG)
    encoded = _encode_prompt_ids(tokenizer, think_start_tag or _OPEN_TAG)
    if encoded:
        return encoded

    token_id = _convert_token_to_id(tokenizer, _OPEN_TAG)
    if token_id is not None:
        return [token_id]
    return None


def _piece_decoder(tokenizer) -> Callable[[int], str | None] | None:
    """Single-token surface text used for quoted-tag detection.

    ``tokenizer.decode`` on one token is tried first because it applies the
    model's byte fixes; ``convert_ids_to_tokens`` + ``convert_tokens_to_string``
    is the fallback. Tag characters are ASCII, so pieces that produce
    multi-byte replacement characters can never compose a think tag and need
    no further handling.
    """
    decode = _safe_tokenizer_attr(tokenizer, "decode")
    convert_ids = _safe_tokenizer_attr(tokenizer, "convert_ids_to_tokens")
    convert_str = _safe_tokenizer_attr(tokenizer, "convert_tokens_to_string")
    if not callable(decode) and not callable(convert_ids):
        return None

    def piece_of(token_id: int) -> str | None:
        if callable(decode):
            try:
                text = decode([int(token_id)])
                if isinstance(text, str):
                    return text
            except Exception:
                pass
        try:
            piece = convert_ids([int(token_id)])[0]
        except Exception:
            return None
        if callable(convert_str):
            try:
                text = convert_str([piece])
                if isinstance(text, str):
                    return text
            except Exception:
                return None
        return piece if isinstance(piece, str) else None

    return piece_of


# Sentinels replace real think tags in text marked by ThinkTagMarker; a
# literal tag the model emitted as ordinary text stays text and can no
# longer open or close a thinking block. The sentinels contain NUL, which
# detokenizers do not emit, so they cannot collide with model output.
THINK_OPEN_SENTINEL = "\x00think\x00"
THINK_CLOSE_SENTINEL = "\x00/think\x00"


class ThinkTagEvents:
    """Records, in text order, whether each think tag in a text is real.

    An output parser that writes the tags itself fills this in, since no token
    id in its output stands for a tag.
    """

    def __init__(self):
        self._tail = ""
        self._events: list[str] = []

    def add_tag(self) -> None:
        self._tail = ""
        self._events.append("real")

    def add_text(self, text: str) -> None:
        tail = self._tail + text
        self._tail = ""
        i = 0
        while (lt := tail.find("<", i)) >= 0:
            for tag in (_OPEN_TAG, _CLOSE_TAG):
                if tail.startswith(tag, lt):
                    self._events.append("text")
                    i = lt + len(tag)
                    break
            else:
                if _could_be_tag_prefix(tail[lt:]):
                    self._tail = tail[lt:]
                    return
                i = lt + 1

    def take(self) -> list[str]:
        events, self._events = self._events, []
        return events


class ThinkTagMarker:
    """Rewrites streamed text so think tags only count when they are real.

    The text-level parsers cannot tell a real ``</think>`` from the same
    characters the model emitted as ordinary text tokens (a tag quoted in a
    code sample, for example). Token ids can: the real tag is the model's
    think token sequence, a quoted tag is other tokens that happen to decode
    to the same characters.

    ``feed(text, token_ids)`` pairs each tag occurrence in the text with the
    next pending event from the token stream — decode order is token order,
    so occurrences and events stay aligned even when a detokenizer holds
    text past the chunk that carried its ids. Real occurrences are replaced
    by ``THINK_*_SENTINEL``; quoted occurrences stay literal.

    When an output parser wrote the tags, its ``think_tags`` replace the events
    read from the ids.
    """

    def __init__(
        self,
        open_ids: Sequence[int] | None,
        close_ids: Sequence[int] | None,
        piece_of: Callable[[int], str | None],
    ):
        self._open_seq = list(open_ids or ())
        self._close_seq = list(close_ids or ())
        self._piece_of = piece_of
        self._events: deque[str] = deque()  # "real" | "text"
        self._id_tail: list[int] = []
        self._id_events = ThinkTagEvents()
        self._text_tail = ""
        self._leading_open = False
        self._first_text = True

    def assume_leading_open(self) -> None:
        """The prompt-side ``<think>`` prepend arrives as bare text, with no
        token behind it; count it as a real open when it leads the stream."""
        self._leading_open = True

    def feed(
        self,
        text: str,
        token_ids: Sequence[int] | None,
        think_tags: Sequence[str] | None = None,
    ) -> str:
        if think_tags is None:
            self._feed_ids(token_ids)
        else:
            self._leading_open = False
            self._events.extend(think_tags)
        return self._feed_text(text)

    def finish(self) -> str:
        tail, self._text_tail = self._text_tail, ""
        return tail

    def _feed_ids(self, token_ids) -> None:
        if not self._open_seq and not self._close_seq:
            return
        if token_ids:
            self._id_tail.extend(int(t) for t in token_ids)
        tail = self._id_tail
        i = 0
        while i < len(tail):
            matched = None
            ambiguous = False
            for seq in (self._open_seq, self._close_seq):
                n = len(seq)
                if not n:
                    continue
                window = tail[i : i + n]
                if window == seq:
                    matched = n
                    break
                if window == seq[: len(window)]:
                    ambiguous = True
            if ambiguous and matched is None:
                break
            if matched is not None:
                self._id_events.add_tag()
                i += matched
            else:
                piece = self._piece_of(tail[i])
                if piece is not None:
                    self._id_events.add_text(piece)
                i += 1
        del tail[:i]
        self._events.extend(self._id_events.take())

    def _feed_text(self, text: str) -> str:
        if self._first_text and text:
            self._first_text = False
            if self._leading_open and text.startswith(_OPEN_TAG):
                self._events.appendleft("real")
        text = self._text_tail + text
        self._text_tail = ""
        out = []
        i = 0
        while True:
            lt = text.find("<", i)
            if lt < 0:
                out.append(text[i:])
                break
            tag = None
            if text.startswith(_OPEN_TAG, lt):
                tag = _OPEN_TAG
            elif text.startswith(_CLOSE_TAG, lt):
                tag = _CLOSE_TAG
            if tag is None:
                if _could_be_tag_prefix(text[lt:]):
                    out.append(text[i:lt])
                    self._text_tail = text[lt:]
                    break
                out.append(text[i : lt + 1])
                i = lt + 1
                continue
            out.append(text[i:lt])
            # An occurrence with no pending event defaults to real: engines
            # that never forward token ids keep today's text-level behavior,
            # and a real tag whose ids were dropped with its chunk (stop
            # flushes) still separates channels.
            event = self._events.popleft() if self._events else "real"
            if event == "real":
                out.append(
                    THINK_OPEN_SENTINEL if tag == _OPEN_TAG else THINK_CLOSE_SENTINEL
                )
            else:
                out.append(tag)
            i = lt + len(tag)
        return "".join(out)


def _could_be_tag_prefix(text: str) -> bool:
    """True when ``text`` is a proper prefix of a think tag (open or close)."""
    length = len(text)
    return any(
        length < len(tag) and tag[:length] == text for tag in (_OPEN_TAG, _CLOSE_TAG)
    )


def think_tag_marker(
    tokenizer, *, start_in_thinking: bool = False
) -> ThinkTagMarker | None:
    """Build a marker for ``tokenizer``, or None when no think ids resolve."""
    if tokenizer is None:
        return None
    # The piece probe is cheap (attribute lookup); resolving ids can call
    # tokenizer.encode twice, so only spend that when a marker can exist.
    piece_of = _piece_decoder(tokenizer)
    if piece_of is None:
        return None
    open_ids = _think_start_token_ids(tokenizer)
    close_ids = _think_end_token_ids(tokenizer)
    if not open_ids and not close_ids:
        return None
    # Ids cannot tell a real tag from a quoted one when both are ordinary tokens.
    # Such a marker counts every tag as real unless the output parser reports it.
    for ids, tag in ((open_ids, _OPEN_TAG), (close_ids, _CLOSE_TAG)):
        if ids and len(ids) > 1 and ids == _encode_prompt_ids(tokenizer, tag):
            open_ids = close_ids = None
            break
    marker = ThinkTagMarker(open_ids, close_ids, piece_of)
    if start_in_thinking:
        marker.assume_leading_open()
    return marker


def mark_think_tag_text(
    text: str,
    token_ids: Sequence[int] | None,
    tokenizer,
    *,
    start_in_thinking: bool = False,
) -> str:
    """One-shot marking for complete outputs (non-streaming callers)."""
    marker = think_tag_marker(tokenizer, start_in_thinking=start_in_thinking)
    if marker is None:
        return text
    return marker.feed(text, token_ids) + marker.finish()


def leading_thinking_only(tokenizer) -> bool:
    """Whether the model only thinks in one block at the start of its output.

    MiniMax M3 wraps the reasoning of a turn in one ``<mm:think>`` block
    before the response and starts a new turn to think again, so a think tag
    later in the output is text the model wrote (code that handles such tags,
    for example), not a reasoning boundary. Qwen3, Qwen4, and Gemma 4 chat
    templates put the reasoning of a turn in one leading block the same way.
    """
    if _safe_tokenizer_attr(tokenizer, "think_start") == _MINIMAX_OPEN_TAG:
        return True
    name = _safe_tokenizer_attr(tokenizer, "name_or_path")
    return isinstance(name, str) and (
        is_qwen3_model(name) or "qwen4" in name.lower() or is_gemma4_model(name)
    )


def prompt_opens_thinking(
    tokenizer,
    prompt: str,
    prompt_token_ids: Sequence[int] | None = None,
) -> tuple[bool, str]:
    """Return whether a raw prompt would make the engine prepend ``<think>``.

    Presentation-layer stripping must mirror the engine/scheduler decision, not
    just the raw text suffix. Some prompts can contain a literal ``<think>``
    without tokenizing to the model's think-start id, and templates can leave
    the think-start token in the final token tail without the raw string ending
    in the visible tag. When the caller already has prompt ids from the same
    tokenizer path as the scheduler, those ids are authoritative.
    """
    think_tag = _safe_tokenizer_attr(tokenizer, "think_start", _OPEN_TAG) or _OPEN_TAG
    if tokenizer is None:
        return prompt.rstrip().endswith(think_tag), think_tag

    think_start_id = _single_token_id(_safe_tokenizer_attr(tokenizer, "think_start_id"))
    if think_start_id is None:
        think_start_id = _convert_token_to_id(tokenizer, think_tag)
    if think_start_id is None:
        return False, think_tag

    if prompt_token_ids is None:
        prompt_ids = _encode_prompt_ids(tokenizer, prompt)
    else:
        prompt_ids = list(prompt_token_ids)
    if not prompt_ids or not think_start_id:
        return False, think_tag

    turn_start = final_turn_start(tokenizer, prompt_ids)
    last_tokens = (
        list(prompt_ids[turn_start:])
        if turn_start is not None
        else list(prompt_ids[-3:])
    )
    if think_start_id not in last_tokens:
        return False, think_tag

    last_idx = len(last_tokens) - 1 - last_tokens[::-1].index(think_start_id)
    after_start = last_tokens[last_idx + 1 :]

    if after_start:
        think_end_ids = _think_end_token_ids(tokenizer)
        if think_end_ids and think_end_ids[0] in after_start:
            return False, think_tag

    return True, think_tag


def extract_thinking(
    text: str,
    *,
    truncated: bool = False,
    start_in_thinking: bool = False,
    leading_only: bool = False,
    open_tag: str = _OPEN_TAG,
    close_tag: str = _CLOSE_TAG,
) -> Tuple[str, str]:
    """Extract thinking and content from complete text.

    Handles:
    - Normal: ``<think>reasoning</think>answer`` → ``("reasoning", "answer")``
    - No thinking: ``just answer`` → ``("", "just answer")``
    - Partial (no open tag): ``reasoning</think>answer`` → ``("reasoning", "answer")``
    - Empty think: ``<think></think>answer`` → ``("", "answer")``
    - Think only: ``<think>reasoning</think>`` → ``("reasoning", "")``
    - Malformed (open with no close): ``<think>everything…`` →
      ``("", "everything…")`` — recovery for V4-style models that
      occasionally skip the ``</think>`` boundary token. Without this
      fallback the entire body would be classified as thinking and the
      visible answer would be empty.

    With ``truncated=True``, unfinished thinking stays in the thinking channel,
    including a block the prompt opened (``start_in_thinking``).

    With ``start_in_thinking=True`` the prompt already opened the thinking
    block, so text before the first tag is thinking, exactly as
    ``ThinkingParser(start_in_thinking=True)`` treats a stream. Decoded
    engine text normally carries no opener in that case, because the
    scheduler prepends its synthetic ``<think>`` to the first streamed chunk
    rather than to the completion text; an opener that is present is kept
    and not duplicated.

    Other tag-free text is always classified as content. Mirrors
    ``ThinkingParser.finish()`` recovery semantics (`_content_emitted`
    fallback): when the model emits no thinking markers, surface the body
    as the answer so the response is never empty.

    With ``leading_only=True`` (see ``leading_thinking_only``) only a block at
    the start of ``text`` is thinking, up to its first close tag; every later
    tag is content.

    ``open_tag``/``close_tag`` default to the literal think tags; token-marked
    callers pass the ``THINK_*_SENTINEL`` pair so only real tags separate
    channels and literal quoted tags stay ordinary text. With custom tags the
    MiniMax/HY3 alternates are not normalized — under token marking those
    strings are quoted text by definition.

    Args:
        text: Complete model output text.
        truncated: Keep unfinished thinking in its channel on length termination.
        start_in_thinking: The prompt opened a think block before ``text``.
        leading_only: Only a block at the start of ``text`` is thinking.
        open_tag: Marker that opens a thinking block.
        close_tag: Marker that closes a thinking block.

    Returns:
        Tuple of (thinking_content, regular_content).
    """
    if not text:
        return ("", "")

    default_tags = open_tag == _OPEN_TAG and close_tag == _CLOSE_TAG
    if default_tags:
        text = normalize_think_tags(text)

    if start_in_thinking and not text.lstrip().startswith(open_tag):
        text = open_tag + text

    if leading_only:
        return _restore_think_pair(
            _extract_leading_thinking(
                text, truncated, start_in_thinking, open_tag, close_tag
            ),
            open_tag,
            close_tag,
        )

    open_len = len(open_tag)
    block_pattern = re.compile(
        re.escape(open_tag) + "(.*?)" + re.escape(close_tag), re.DOTALL
    )

    thinking_parts = []
    remaining = text

    # Extract all <think>...</think> blocks
    while True:
        match = block_pattern.search(remaining)
        if not match:
            break
        thinking_parts.append(match.group(1))
        remaining = remaining[: match.start()] + remaining[match.end() :]

    if truncated and open_tag in remaining:
        before, after = remaining.split(open_tag, 1)
        thinking_parts.append(after)
        remaining = before

    if thinking_parts:
        thinking = "\n".join(thinking_parts).strip()
        return _restore_think_pair((thinking, remaining.strip()), open_tag, close_tag)

    # Handle partial: content before </think> without <think> tag
    if close_tag in text and open_tag not in text:
        match = re.match("^(.*?)" + re.escape(close_tag), text, re.DOTALL)
        if match:
            thinking = match.group(1).strip()
            remaining = text[match.end() :].strip()
            return _restore_think_pair((thinking, remaining), open_tag, close_tag)

    # Malformed: <think> opened but never closed. Drop the open tag and
    # treat the remainder as content so the answer body is not empty.
    if open_tag in text and close_tag not in text:
        idx = text.index(open_tag)
        before = text[:idx]
        after = text[idx + open_len :]
        return _restore_think_pair(("", (before + after).strip()), open_tag, close_tag)

    return _restore_think_pair(("", text), open_tag, close_tag)


def _restore_think_pair(
    pair: tuple[str, str], open_tag: str, close_tag: str
) -> tuple[str, str]:
    """Translate unmatched custom markers in extracted channels back to the
    literal tags they stood for.

    A marker that survives extraction — the content channel passes it
    through unmatched — is literal text for the client, not a control
    byte."""
    if open_tag == _OPEN_TAG and close_tag == _CLOSE_TAG:
        return pair
    thinking, content = pair
    return (
        thinking.replace(open_tag, _OPEN_TAG).replace(close_tag, _CLOSE_TAG),
        content.replace(open_tag, _OPEN_TAG).replace(close_tag, _CLOSE_TAG),
    )


def _extract_leading_thinking(
    text: str,
    truncated: bool,
    start_in_thinking: bool,
    open_tag: str = _OPEN_TAG,
    close_tag: str = _CLOSE_TAG,
) -> Tuple[str, str]:
    open_len = len(open_tag)
    close_len = len(close_tag)
    body = text.lstrip()
    if body.startswith(open_tag):
        body = body[open_len:]
    elif body.startswith(close_tag):
        # The model skipped thinking and wrote only the close tag, which
        # ThinkingParser drops before the answer too.
        return ("", body[close_len:].strip())
    elif not start_in_thinking:
        return ("", text)
    end = body.find(close_tag)
    if end < 0:
        # Unclosed: thinking when cut off by the length limit, otherwise the
        # same recovery as extract_thinking (the body is the answer).
        return (body.strip(), "") if truncated else ("", body.strip())
    return (body[:end].strip(), body[end + close_len :].strip())


class ThinkingParser:
    """Stateful streaming parser for separating <think>...</think> from content.

    Handles streaming chunks where tags may span multiple chunks.
    Returns (thinking_delta, content_delta) tuples for each feed() call.

    Example::

        parser = ThinkingParser()

        # Chunk 1: "<think>Let me"
        t, c = parser.feed("<think>Let me")
        # t = "Let me", c = ""

        # Chunk 2: " think</think>Answer"
        t, c = parser.feed(" think</think>Answer")
        # t = " think", c = "Answer"

        # Flush remaining
        t, c = parser.finish()
    """

    def __init__(
        self,
        start_in_thinking: bool = False,
        leading_only: bool = False,
        open_tag: str = _OPEN_TAG,
        close_tag: str = _CLOSE_TAG,
    ):
        self._in_thinking: bool = start_in_thinking
        self._buffer: str = ""  # Buffer for potential partial tags
        # Token-marked callers pass the THINK_*_SENTINEL pair so only real
        # tags separate channels; literal quoted tags stay ordinary text.
        self._open_tag = open_tag
        self._close_tag = close_tag
        self._open_len = len(open_tag)
        self._close_len = len(close_tag)
        default_tags = open_tag == _OPEN_TAG and close_tag == _CLOSE_TAG
        self._alt_tags = (_HY3_OPEN_TAG, _HY3_CLOSE_TAG) if default_tags else ()
        self._tags = (open_tag, close_tag) + self._alt_tags
        self._tag_first_chars = frozenset(tag[0] for tag in self._tags)
        # Leading-only (see ``leading_thinking_only``): tags count until the
        # leading block closes or the answer starts, then all text is content.
        self._leading_only = leading_only
        self._tags_done = False
        self._text_seen = False
        # Recovery state for malformed thinking: when the prompt prepends
        # ``<think>`` and the model never emits ``</think>`` before EOS,
        # everything we streamed went out as thinking. The streamed events
        # cannot be retracted, so finish() emits the accumulated thinking
        # text once more as content — the client will show both panels but
        # the answer body is no longer empty.
        self._close_seen: bool = False
        self._thinking_accumulated: List[str] = []
        self._content_emitted: bool = False

    def feed(self, text: str) -> Tuple[str, str]:
        """Feed a text chunk, return (thinking_delta, content_delta).

        Args:
            text: New text chunk from model output.

        Returns:
            Tuple of (thinking_text, content_text) extracted from this chunk.
        """
        if not text:
            return ("", "")

        # Prepend any buffered partial tag content
        text = self._buffer + text
        self._buffer = ""

        thinking_out = []
        content_out = []

        i = 0
        while i < len(text):
            if self._tags_done:
                content_out.append(text[i:])
                break
            if text[i] in self._tag_first_chars:
                # Check if this could be a tag start
                remaining = text[i:]

                # Leading-only output opens its block only before any text,
                # which also takes the scheduler's prefix of a prompt-opened block.
                can_open = not self._leading_only or not self._text_seen
                # Try to match <think>
                if can_open and remaining.startswith(self._open_tag):
                    self._in_thinking = True
                    i += self._open_len
                    continue

                if remaining.startswith(self._open_tag):
                    # A real open marker in a state that cannot reopen —
                    # emit it whole so _restore_tags renders the literal tag.
                    if self._in_thinking:
                        thinking_out.append(self._open_tag)
                    else:
                        content_out.append(self._open_tag)
                    i += self._open_len
                    continue

                if self._alt_tags and can_open and remaining.startswith(_HY3_OPEN_TAG):
                    self._in_thinking = True
                    i += len(_HY3_OPEN_TAG)
                    continue

                # Try to match </think>
                if remaining.startswith(self._close_tag):
                    self._close_thinking()
                    i += self._close_len
                    continue

                if self._alt_tags and remaining.startswith(_HY3_CLOSE_TAG):
                    self._close_thinking()
                    i += len(_HY3_CLOSE_TAG)
                    continue

                # Check if it could be a partial tag (not enough chars yet)
                if self._could_be_tag(remaining):
                    # Buffer the rest and wait for more data
                    self._buffer = remaining
                    break

                # Not a tag, emit the char as regular content
                self._text_seen = True
                if self._in_thinking:
                    thinking_out.append(text[i])
                else:
                    content_out.append(text[i])
                    if self._leading_only:
                        self._tags_done = True
                i += 1
            else:
                if not text[i].isspace():
                    self._text_seen = True
                if self._in_thinking:
                    thinking_out.append(text[i])
                else:
                    content_out.append(text[i])
                    if self._leading_only and self._text_seen:
                        self._tags_done = True
                i += 1

        thinking_delta = self._restore_tags("".join(thinking_out))
        content_delta = self._restore_tags("".join(content_out))
        if thinking_delta:
            self._thinking_accumulated.append(thinking_delta)
        if content_delta:
            self._content_emitted = True
        return (thinking_delta, content_delta)

    def _restore_tags(self, text: str) -> str:
        """Emit unmatched markers as the literal tags they stood for.

        A marker that survives to output — an unmatched sentinel the
        content channel passes through, or a partial one in the finish
        buffer — is literal text for the client, not control bytes."""
        if self._open_tag == _OPEN_TAG and self._close_tag == _CLOSE_TAG:
            return text
        return text.replace(self._open_tag, _OPEN_TAG).replace(
            self._close_tag, _CLOSE_TAG
        )

    def _close_thinking(self) -> None:
        self._in_thinking = False
        self._close_seen = True
        if self._leading_only:
            self._tags_done = True

    def finish(
        self, *, truncated: bool = False, has_tool_calls: bool = False
    ) -> Tuple[str, str]:
        """Flush any remaining buffered content.

        Should be called when the stream is complete to emit any
        buffered characters that were waiting for potential tag completion.
        Unless truncated or ended by tool calls, recover an unclosed thinking block as content when no answer was emitted.

        Returns:
            Tuple of (thinking_text, content_text) from remaining buffer
            (plus recovered content if applicable).
        """
        partial = self._buffer
        self._buffer = ""

        # Recovery: prompt opened a thinking block (or model echoed
        # ``<think>`` itself), the close tag never arrived, and nothing
        # ever streamed as content. Re-emit the accumulated thinking text
        # as content so the answer body is not empty. The thinking events
        # already streamed live cannot be retracted, so the client sees
        # the same text twice — once in the thinking panel, once as the
        # answer. UX trade-off documented in the chat template plan.
        # A tool-call turn is not empty, so its reasoning stays in thinking.
        if (
            not truncated
            and not has_tool_calls
            and self._in_thinking
            and not self._close_seen
            and not self._content_emitted
            and self._thinking_accumulated
        ):
            recovered = "".join(self._thinking_accumulated) + partial
            self._content_emitted = True
            return ("", self._restore_tags(recovered))

        if not partial:
            return ("", "")

        # Partial tag never completed — emit it as-is in the current mode.
        if self._in_thinking:
            self._thinking_accumulated.append(partial)
            return (self._restore_tags(partial), "")
        else:
            self._content_emitted = True
            return ("", self._restore_tags(partial))

    def _could_be_tag(self, text: str) -> bool:
        """Check if text could be the start of a <think> or </think> tag.

        Returns True if text is a proper prefix of either tag but not
        yet a complete match.
        """
        length = len(text)
        longest = max(len(tag) for tag in self._tags)
        if length >= longest:
            # Long enough to determine - not a partial tag
            return False

        # Check against all recognised tags
        return any(length < len(tag) and tag[:length] == text for tag in self._tags)


_BYTE_FALLBACK_PIECE = re.compile(r"(?:<0x[0-9A-Fa-f]{2}>)+")
_BYTE_FALLBACK_BYTE = re.compile(r"<0x([0-9A-Fa-f]{2})>")


def _decoder_is_byte_level(state: dict) -> bool:
    return state["type"] == "ByteLevel" or any(
        _decoder_is_byte_level(item) for item in state.get("decoders", ())
    )


def _tokenizer_byte_decoder(tokenizer) -> dict[str, int] | None:
    from mlx_lm.tokenizer_utils import _byte_decoder

    byte_decoder = _safe_tokenizer_attr(tokenizer, "byte_decoder")
    if isinstance(byte_decoder, dict) and byte_decoder:
        return byte_decoder
    backend = _safe_tokenizer_attr(tokenizer, "backend_tokenizer")
    decoder = _safe_tokenizer_attr(backend, "decoder")
    getstate = _safe_tokenizer_attr(decoder, "__getstate__")
    try:
        state = json.loads(getstate())
    except Exception:
        return None
    return _byte_decoder() if _decoder_is_byte_level(state) else None


class BudgetTokenPieces:
    """Token id -> piece lookup for the thinking budget's UTF-8 wait.

    Returns raw ``bytes`` for SentencePiece ``<0xNN>`` pieces and byte-level
    BPE pieces, and text for everything else, added tokens included.
    """

    def __init__(self, tokenizer):
        self._tokenizer = tokenizer
        self._byte_decoder = _tokenizer_byte_decoder(tokenizer)
        added = _safe_tokenizer_attr(tokenizer, "added_tokens_decoder")
        self._added_ids = frozenset(added) if isinstance(added, dict) else frozenset()

    def _piece_to_bytes(self, token: str, token_id: int) -> bytes | None:
        if _BYTE_FALLBACK_PIECE.fullmatch(token) is not None:
            return bytes(
                int(match.group(1), 16)
                for match in _BYTE_FALLBACK_BYTE.finditer(token)
            )
        if self._byte_decoder and token and token_id not in self._added_ids:
            try:
                return bytes(self._byte_decoder[char] for char in token)
            except (KeyError, TypeError, ValueError):
                pass
        return None

    def __call__(self, token_id: int) -> str | bytes | None:
        try:
            token = self._tokenizer.convert_ids_to_tokens(token_id)
            if isinstance(token, bytes):
                return token
            if isinstance(token, str):
                byte_piece = self._piece_to_bytes(token, token_id)
                return byte_piece if byte_piece is not None else token
        except (AttributeError, KeyError, TypeError, ValueError):
            pass

        try:
            return self._tokenizer.decode([token_id], skip_special_tokens=False)
        except TypeError:
            try:
                return self._tokenizer.decode([token_id])
            except Exception:
                return None
        except Exception:
            return None


class ThinkingBudgetProcessor:
    """Logits processor that enforces a thinking token budget.

    Counts tokens generated while in thinking mode.  When the budget is
    exceeded, forces the close-think token(s) one at a time, then becomes
    a no-op for the rest of generation.

    Handles both single-token and multi-token close-think sequences, and
    supports alternative think markers (e.g. ``<longcat_think>``).

    Args:
        think_end_token_ids: Token ID(s) for the close-think tag.
        budget: Maximum number of thinking tokens before forcing close.
        think_start_token_ids: Token ID(s) for the open-think tag (re-entry detection).
        start_in_thinking: False when the model, not the prompt, opens
            thinking. Counting then starts after ``think_start_token_ids``.
    """

    def __init__(
        self,
        think_end_token_ids: List[int],
        budget: int,
        think_start_token_ids: Optional[List[int]] = None,
        leading_token_ids: Optional[List[int]] = None,
        trailing_token_ids: Optional[List[int]] = None,
        token_to_piece: Optional[Callable[[int], str | bytes | None]] = None,
        start_in_thinking: bool = True,
    ):
        self._think_end_ids = think_end_token_ids
        # Full force sequence: \n + </think> + \n\n (matches training pattern)
        self._force_sequence = (
            (leading_token_ids or [])
            + list(think_end_token_ids)
            + (trailing_token_ids or [])
        )
        self._budget = budget
        self._think_start_ids = think_start_token_ids or []
        self._token_to_piece = token_to_piece

        # State
        self._thinking_tokens: int = 0
        self._in_thinking: bool = start_in_thinking
        self._forcing: bool = False
        self._waiting_utf8: bool = False
        self._force_idx: int = 0
        self._done: bool = False
        self._first_call: bool = True
        # Sliding window for multi-token end detection
        self._recent_tokens: List[int] = []
        self._recent_start_tokens: List[int] = []
        self._last_token_utf8_complete: bool = True
        self._pending_utf8: bytes = b""

    def __call__(self, tokens, logits):
        """mlx-lm logits processor: (tokens, logits) -> logits."""
        import mlx.core as mx

        # In new mlx-lm API, tokens is the full history list.
        # Accept each genuinely generated token exactly once (see grammar.py).
        n = len(tokens)
        is_new_position = n > getattr(self, "_accepted_up_to", -1)
        if not hasattr(self, "_accepted_up_to"):
            self._accepted_up_to = n  # skip prompt tokens
        elif n > self._accepted_up_to:
            for i in range(self._accepted_up_to, n):
                self._update_state(int(tokens[i]))
            self._accepted_up_to = n

        # If state changed by _update_state, handle immediately
        if self._done:
            return logits

        if self._forcing:
            return self._force_next_token(logits, mx)

        if self._waiting_utf8:
            return logits

        # Resuming a dropped decode step repeats the same sampling position.
        if self._in_thinking and is_new_position:
            self._thinking_tokens += 1
            if self._thinking_tokens >= self._budget:
                if self._last_token_utf8_complete:
                    self._forcing = True
                    self._force_idx = 0
                    self._recent_tokens = []
                    return self._force_next_token(logits, mx)
                self._waiting_utf8 = True
                self._recent_tokens = []

        return logits

    def _update_state(self, token_id: int) -> None:
        """Update thinking state based on the last generated token."""
        self._last_token_utf8_complete = self._is_utf8_complete(token_id)

        if self._done:
            if self._completes_think_start(token_id):
                self._in_thinking = True
                self._done = False
                self._thinking_tokens = 0
                self._recent_tokens = []
            return

        if self._forcing:
            self._force_idx += 1
            if self._force_idx >= len(self._force_sequence):
                self._in_thinking = False
                self._forcing = False
                self._done = True
            return

        # Detect natural close-think via sliding window
        if len(self._think_end_ids) == 1:
            if token_id == self._think_end_ids[0]:
                self._in_thinking = False
                self._done = True
                return
        else:
            self._recent_tokens.append(token_id)
            if len(self._recent_tokens) > len(self._think_end_ids):
                self._recent_tokens.pop(0)
            if self._recent_tokens == self._think_end_ids:
                self._in_thinking = False
                self._done = True
                return

        if self._waiting_utf8:
            if self._last_token_utf8_complete:
                self._waiting_utf8 = False
                self._forcing = True
                self._force_idx = 0
                self._recent_tokens = []
            return

        # Detect re-entry into thinking (rare but possible)
        if not self._in_thinking and self._completes_think_start(token_id):
            self._in_thinking = True
            self._done = False
            self._thinking_tokens = 0
            self._recent_tokens = []

    def _completes_think_start(self, token_id: int) -> bool:
        if not self._think_start_ids:
            return False
        self._recent_start_tokens.append(token_id)
        if len(self._recent_start_tokens) > len(self._think_start_ids):
            self._recent_start_tokens.pop(0)
        return self._recent_start_tokens == self._think_start_ids

    def _is_utf8_complete(self, token_id: int) -> bool:
        """Best-effort UTF-8 boundary check for accepted token bytes."""
        if self._token_to_piece is None:
            return True
        try:
            piece = self._token_to_piece(token_id)
        except Exception:
            return True
        if piece is None:
            return True
        if isinstance(piece, str):
            self._pending_utf8 = b""
            return True
        self._pending_utf8 += piece
        try:
            self._pending_utf8.decode("utf-8")
            self._pending_utf8 = b""
            return True
        except UnicodeDecodeError as exc:
            if exc.reason == "unexpected end of data" or exc.end == len(
                self._pending_utf8
            ):
                return False
            self._pending_utf8 = b""
            return True

    def _force_next_token(self, logits, mx):
        """Force the next token in the close-think + trailing sequence."""
        target_id = self._force_sequence[self._force_idx]
        forced = mx.full(logits.shape, float("-inf"))
        forced[..., target_id] = 0.0
        return forced

    # -- Speculative-decoding (vlm_mtp) support -----------------------------
    #
    # The vlm_mtp decode path applies this processor inside mlx-vlm's
    # speculative verify walk, where positions past the first draft
    # rejection are discarded and re-sampled on the next round.
    # ``snapshot_state()`` / ``restore_state()`` let the caller checkpoint
    # the processor after each position and rewind it when a draft suffix
    # is rejected, keeping the one-call-per-emitted-token contract intact.
    # See ``omlx/speculative/processing_sampler.py``.

    _SNAPSHOT_ATTRS = (
        "_thinking_tokens",
        "_in_thinking",
        "_forcing",
        "_waiting_utf8",
        "_force_idx",
        "_done",
        "_first_call",
        "_recent_tokens",
        "_recent_start_tokens",
        "_last_token_utf8_complete",
        "_pending_utf8",
        "_accepted_up_to",
    )

    def snapshot_state(self) -> dict:
        """Checkpoint mutable state for position-keyed rewind (vlm_mtp)."""
        state: dict = {}
        for name in self._SNAPSHOT_ATTRS:
            if not hasattr(self, name):
                continue
            value = getattr(self, name)
            if isinstance(value, list):
                value = list(value)
            state[name] = value
        return state

    def restore_state(self, state: dict) -> None:
        """Restore a checkpoint produced by :meth:`snapshot_state`."""
        for name in self._SNAPSHOT_ATTRS:
            if name in state:
                value = state[name]
                if isinstance(value, list):
                    value = list(value)
                setattr(self, name, value)
            elif name == "_accepted_up_to" and hasattr(self, name):
                # Lazily-created attr absent from the snapshot: drop it so
                # the next __call__ re-baselines from the history it sees.
                delattr(self, name)

    def inert_for(self, positions: int) -> bool:
        """Whether the next ``positions`` calls leave every logit unchanged."""
        if self._forcing or self._waiting_utf8:
            return False
        if self._done:
            # A re-entry into thinking restarts the count at zero.
            return positions < self._budget
        return self._thinking_tokens + positions < self._budget
