# SPDX-License-Identifier: Apache-2.0
"""Output parsing for the INTELLECT-4 channel protocol."""

from __future__ import annotations

import logging
from typing import Any

from ..utils.tokenizer import create_streaming_detokenizer
from .output_parser import (
    OutputParserFinalizeResult,
    OutputParserTokenResult,
    _decode_output_token,
)

logger = logging.getLogger(__name__)

TOOL_START = "<｜tool｜>"
TOOL_END = "</｜tool｜>"
CONTENT_OPEN = "<｜content｜>"
CONTENT_CLOSE = "</｜content｜>"
RETURN_OPEN = "<｜return｜>"
RETURN_CLOSE = "</｜return｜>"
_RETURN_MARKERS = (RETURN_OPEN, RETURN_CLOSE)

_INTELLECT4_MARKERS = (
    "<｜user｜>",
    "</｜user｜>",
    CONTENT_OPEN,
    CONTENT_CLOSE,
    TOOL_START,
    TOOL_END,
    "<｜name｜>",
    "</｜name｜>",
    "<｜arg｜>",
    "</｜arg｜>",
    "<｜return｜>",
    "</｜return｜>",
    "<｜environment｜>",
    "</｜environment｜>",
    "<｜system｜>",
    "</｜system｜>",
    "<｜metadata｜>",
    "</｜metadata｜>",
    "<｜assistant｜>",
    "</｜assistant｜>",
    "<｜developer｜>",
    "</｜developer｜>",
)


class _Intellect4Splitter:
    def __init__(self) -> None:
        self._buffer = ""
        self._in_tool = False
        self._in_visible = False
        self._think_open = False
        self._stopped = False

    @property
    def stopped(self) -> bool:
        return self._stopped

    def _partial_suffix_len(self, text: str) -> int:
        max_len = min(len(text), max(len(m) for m in _INTELLECT4_MARKERS) - 1)
        for size in range(max_len, 0, -1):
            suffix = text[-size:]
            if any(m.startswith(suffix) for m in _INTELLECT4_MARKERS):
                return size
        return 0

    def _emit_text(self, text: str) -> str:
        if not text or self._in_tool:
            return ""
        if self._in_visible:
            return text
        if not self._think_open:
            self._think_open = True
            return "<think>" + text
        return text

    def _handle_marker(self, marker: str) -> str:
        if marker in _RETURN_MARKERS:
            self._stopped = True
            if self._think_open:
                self._think_open = False
                return "</think>"
            return ""
        if marker == TOOL_START:
            self._in_tool = True
            return ""
        if marker == TOOL_END:
            self._in_tool = False
            return ""
        if self._in_tool:
            return ""
        if marker == CONTENT_OPEN:
            self._in_visible = True
            if self._think_open:
                self._think_open = False
                return "</think>"
            return ""
        if marker == CONTENT_CLOSE:
            self._in_visible = False
        return ""

    def feed(self, text: str) -> tuple[str, bool]:
        if self._stopped:
            return "", True
        if not text:
            return "", False
        self._buffer += text
        emitted = ""
        while True:
            first_idx = -1
            first_marker = None
            for marker in _INTELLECT4_MARKERS:
                idx = self._buffer.find(marker)
                if idx >= 0 and (first_idx < 0 or idx < first_idx):
                    first_idx = idx
                    first_marker = marker
            if first_marker is None:
                break
            emitted += self._emit_text(self._buffer[:first_idx])
            emitted += self._handle_marker(first_marker)
            self._buffer = self._buffer[first_idx + len(first_marker) :]
            if self._stopped:
                self._buffer = ""
                return emitted, True
        keep = self._partial_suffix_len(self._buffer)
        if keep:
            ready = self._buffer[:-keep]
            self._buffer = self._buffer[-keep:]
        else:
            ready = self._buffer
            self._buffer = ""
        return emitted + self._emit_text(ready), False

    def finish(self) -> str:
        if self._stopped:
            self._buffer = ""
            return ""
        if self._in_tool:
            self._buffer = ""
            emitted = ""
        else:
            keep = self._partial_suffix_len(self._buffer)
            ready = self._buffer[:-keep] if keep else self._buffer
            self._buffer = ""
            emitted = self._emit_text(ready)
        if self._think_open:
            emitted += "</think>"
            self._think_open = False
        return emitted


class Intellect4OutputParserSession:
    """Parser session for INTELLECT-4 output (reasoning / content / tool)."""

    def __init__(
        self,
        tokenizer: Any,
        model_path: str | None = None,
        tools: list[dict] | None = None,
    ):
        self._tokenizer = tokenizer
        self._tools = tools
        self._raw_text = ""
        self._splitter = _Intellect4Splitter()
        self._detokenizer = create_streaming_detokenizer(tokenizer, model_path)
        if self._detokenizer is not None:
            self._detokenizer.reset()

    def _decode_token(self, token_id: int) -> str:
        return _decode_output_token(self._tokenizer, self._detokenizer, token_id)

    def process_token(self, token_id: int) -> OutputParserTokenResult:
        if self._splitter.stopped:
            return OutputParserTokenResult(
                stream_text="",
                visible_text="",
                is_stop=True,
                record_token=True,
            )
        decoded_text = self._decode_token(token_id)
        self._raw_text += decoded_text
        emitted, is_stop = self._splitter.feed(decoded_text)
        return OutputParserTokenResult(
            stream_text=emitted,
            visible_text=emitted,
            is_stop=is_stop,
            record_token=True,
        )

    def finalize(self) -> OutputParserFinalizeResult:
        stream_text = ""
        visible_text = ""
        if self._detokenizer is not None:
            self._detokenizer.finalize()
            final_text = self._detokenizer.last_segment
            if final_text:
                self._raw_text += final_text
                emitted, _ = self._splitter.feed(final_text)
                stream_text += emitted
                visible_text += emitted
        emitted = self._splitter.finish()
        stream_text += emitted
        visible_text += emitted

        tool_calls: list[dict[str, str]] = []
        try:
            from ..api.tool_calling import parse_tool_calls

            _, parsed_calls = parse_tool_calls(
                self._raw_text, self._tokenizer, self._tools
            )
            for call in parsed_calls or []:
                tool_calls.append(
                    {
                        "id": "",
                        "name": call.function.name,
                        "arguments": call.function.arguments,
                    }
                )
        except Exception as e:
            logger.debug("Intellect-4 tool-call parse failed: %s", e)

        return OutputParserFinalizeResult(
            stream_text=stream_text,
            visible_text=visible_text,
            tool_calls=tool_calls,
            finish_reason="tool_calls" if tool_calls else None,
        )
