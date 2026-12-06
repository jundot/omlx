# SPDX-License-Identifier: Apache-2.0
"""Recognize orphaned DeepSeek V4.1 framing in assistant prose only."""

import re

import regex

CALL_START = "<｜DSML｜ calls>"
ORPHAN_START = '<parameter name="'
_ARG_START = '<｜DSML｜ parameter name="'
_PARAM_END = "</｜DSML｜ parameter>"
_INVOKE_END = "</｜DSML｜ invoke>"
_CALL_END = "</｜DSML｜ calls>"
_CDATA_OPEN = "<![CDATA["
_CDATA_CLOSE = "]]>"
_ARG_FLAGS = regex.compile(r' string="(?:true|false)">')
_NAME_END = re.compile(r'["<>\r\n]')
_WS = regex.compile(r"\s*+")
_ARG_VALUE_BOUNDARY = "|".join(
    regex.escape(marker)
    for marker in (_PARAM_END, "</parameter>", ORPHAN_START, _CDATA_OPEN)
)
_ARG_VALUE_END = regex.compile(_ARG_VALUE_BOUNDARY)
_RUNS = {"`": re.compile(r"`+"), "~": re.compile(r"~+")}
_PROSE_TOKEN = regex.compile(
    "|".join((regex.escape(ORPHAN_START), regex.escape(_CDATA_OPEN), r"[`~]"))
)


class DeepSeekV41OrphanFilter:
    """Withhold a candidate until the whole malformed span is recognized."""

    def __init__(self):
        self.removed = 0
        self._tail = ""
        self._parts: list[str] = []
        self._stage = "name"
        self._partial_name = False
        self._cdata = False
        self._code: tuple[str, int, bool] | None = None
        self._indent = 0
        self._run_char = ""
        self._run_size = 0
        self._run_at_indent = False
        self._closing_fence = False
        self._escaped = False

    @property
    def candidate_open(self) -> bool:
        """Whether a complete bare parameter opener is awaiting its closes."""
        return bool(self._parts)

    @property
    def in_literal(self) -> bool:
        """Whether ordinary prose is in a quoted span."""
        return self._cdata or self._code is not None

    def _emit(self, out: list[str], text: str, start: int, end: int) -> None:
        if start == end:
            return
        out.append(text[start:end])
        backslashes = end
        while backslashes > start and text[backslashes - 1] == "\\":
            backslashes -= 1
        self._escaped = (self._escaped and backslashes == start) ^ bool(
            (end - backslashes) % 2
        )
        newline = text.rfind("\n", start, end)
        if newline >= 0:
            self._indent = 0
            start = newline + 1
        if self._indent >= 0:
            width = self._indent + end - start
            self._indent = (
                width
                if width <= 3 and text.count(" ", start, end) == end - start
                else -1
            )

    def _end_run(self) -> None:
        char = self._run_char
        width = self._run_size
        self._run_char = ""
        if self._code is None:
            if self._run_at_indent and width >= 3:
                self._code = (char, width, True)
            elif char == "`":
                self._code = (char, width, False)
        else:
            _, opened, fence = self._code
            if fence and self._run_at_indent and width >= opened:
                self._closing_fence = True
            elif not fence and width == opened:
                self._code = None

    def _advance(self, text: str, pos: int) -> tuple[int, bool | None]:
        while pos < len(text):
            stage = self._stage
            if stage in ("name", "argument_name"):
                name = _NAME_END.search(text, pos)
                if name is None:
                    self._partial_name = True
                    return len(text), None
                if name[0] != '"' or (name.start() == pos and not self._partial_name):
                    return pos, False
                self._partial_name = False
                pos = name.end()
                self._stage = "body_open" if stage == "name" else "argument_flags"
                continue
            if stage == "body_open":
                if text[pos] != ">":
                    return pos, False
                pos += 1
                self._stage = "body"
                continue
            if stage == "argument_flags":
                flags = _ARG_FLAGS.match(text, pos, partial=True)
                if flags is None:
                    return pos, False
                if flags.partial:
                    return pos, None
                pos = flags.end()
                self._stage = "argument_value"
                continue
            if stage in ("value", "argument_value"):
                boundary = _ARG_VALUE_END.search(text, pos, partial=True)
                assert boundary is not None
                if boundary.partial:
                    return boundary.start(), None
                if boundary[0] != _PARAM_END:
                    return boundary.start(), False
                pos = boundary.end()
                self._stage = (
                    "after_argument" if stage == "argument_value" else "invoke_end"
                )
                continue

            ws = _WS.match(text, pos)
            assert ws is not None
            before_ws = pos
            pos = ws.end()
            if stage in ("body", "after_argument"):
                if text.startswith(_ARG_START, pos):
                    pos += len(_ARG_START)
                    self._stage = "argument_name"
                    continue
                if len(text) - pos < len(_ARG_START) and _ARG_START.startswith(
                    text[pos:]
                ):
                    return pos, None
                if stage == "body":
                    self._stage = "value"
                    pos = before_ws
                    continue
            close = _CALL_END if stage == "calls_end" else _INVOKE_END
            if len(text) - pos < len(close) and close.startswith(text[pos:]):
                return pos, None
            if not text.startswith(close, pos):
                return pos, False
            pos += len(close)
            if stage == "calls_end":
                return pos, True
            self._stage = "calls_end"
        return pos, None

    def feed(self, text: str) -> str:
        """Return prose that can be emitted now; retain only unresolved framing."""
        if self._tail:
            text = self._tail + text
            self._tail = ""
        out: list[str] = []
        pos = 0
        while pos < len(text):
            if self._parts:
                start = pos
                pos, matched = self._advance(text, pos)
                if matched is True:
                    self.removed += 1
                    self._indent = -1
                else:
                    if pos != start:
                        self._parts.append(text[start:pos])
                    if matched is None:
                        self._tail = text[pos:]
                        break
                    literal = "".join(self._parts)
                    self._emit(out, literal, 0, len(literal))
                self._parts.clear()
                self._stage = "name"
                self._partial_name = False
                continue
            if self._run_char:
                run = _RUNS[self._run_char].match(text, pos)
                if run is not None:
                    self._run_size += run.end() - pos
                    self._emit(out, text, pos, run.end())
                    pos = run.end()
                    if pos == len(text):
                        break
                self._end_run()
            if self._closing_fence:
                end = pos
                while end < len(text) and text[end] in " \t\r":
                    end += 1
                if end == len(text):
                    self._emit(out, text, pos, end)
                    break
                if text[end] == "\n":
                    self._code = None
                self._closing_fence = False
                self._emit(out, text, pos, end)
                pos = end
            if self._cdata:
                close = text.find(_CDATA_CLOSE, pos)
                if close == -1:
                    end = len(text)
                    while end > max(pos, len(text) - len(_CDATA_CLOSE)):
                        if _CDATA_CLOSE.startswith(text[end - 1 :]):
                            end -= 1
                        else:
                            break
                    self._emit(out, text, pos, end)
                    self._tail = text[end:]
                    break
                end = close + len(_CDATA_CLOSE)
                self._emit(out, text, pos, end)
                pos = end
                self._cdata = False
                continue
            if self._code is not None:
                run = _RUNS[self._code[0]].search(text, pos)
                if run is None:
                    self._emit(out, text, pos, len(text))
                    break
                self._emit(out, text, pos, run.start())
                pos = run.start()
                token = self._code[0]
            else:
                match = _PROSE_TOKEN.search(text, pos, partial=True)
                assert match is not None
                self._emit(out, text, pos, match.start())
                pos = match.start()
                if match.partial:
                    self._tail = text[pos:]
                    break
                token = match[0]
            if token == ORPHAN_START:
                self._parts.append(token)
                pos += len(token)
            elif token == _CDATA_OPEN:
                end = pos + len(token)
                self._emit(out, text, pos, end)
                pos = end
                self._cdata = True
            elif token == "`" and self._code is None and self._escaped:
                self._emit(out, text, pos, pos + 1)
                pos += 1
            else:
                self._run_char = token
                self._run_size = 0
                self._run_at_indent = self._indent >= 0
        return "".join(out)

    def finish(self) -> str:
        """Flush ambiguous prose; an envelope boundary cannot complete an orphan."""
        text = "".join(self._parts) + self._tail
        self._parts.clear()
        self._tail = ""
        self._stage = "name"
        self._partial_name = False
        if self._run_char:
            self._end_run()
        if not text:
            return ""
        out: list[str] = []
        self._emit(out, text, 0, len(text))
        return out[0]
