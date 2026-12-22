# SPDX-License-Identifier: Apache-2.0
"""Request-local draft continuations for literal edits and JSON copies."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

from .context_copy import MAX_COPY

if TYPE_CHECKING:
    from tokenizers import Tokenizer

_WIDTHS = (10, 6, 4, 3)
_MAX_CHARS = 65536
_PREFIX = (
    "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
    "<|im_start|>user\n"
)
_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think></think>"
_FILE = re.compile(r"File: ([^\n]+)\n```(?:swift|rust)\n(.*?)\n```\n", re.S)
_RENAME = re.compile(r"Rename `([a-zA-Z_]\w*)` to `([a-zA-Z_]\w*)` everywhere\b")


def _render(text: str) -> str | None:
    if len(text) > _MAX_CHARS:
        return None
    if not text.startswith(_PREFIX) or not text.endswith(_SUFFIX):
        return None
    body = text[len(_PREFIX) : -len(_SUFFIX)]
    if "<|" in body or "<think>" in body or "</think>" in body or "\ufffd" in body:
        return None
    files = {}
    pos = 0
    while match := _FILE.match(body, pos):
        path, code = match.groups()
        if path in files or len(files) == 8 or "```" in code or not code:
            return None
        files[path] = code
        pos = match.end()
    task = body[pos:]
    if not files or len(task) > 2048 or "```" in task:
        return None
    if task.startswith("Target: "):
        target, _, task = task.partition("\n")
        path = target.removeprefix("Target: ")
    elif len(files) != 1:
        return None
    else:
        path = next(iter(files))
    if path not in files or "Target:" in task or "\n" in task or task.count('"') % 2:
        return None

    original = files[path]
    rename = _RENAME.match(task)
    keys = re.findall(r'"([^"]*)"', task)
    as_json = re.search(r"\bjson\b", task, re.I) is not None
    if rename:
        before, after = rename.groups()
        count = original.count(before)
        if not count or before == after or task.count("Rename ") != 1:
            return None
        if len(original) + count * (len(after) - len(before)) > _MAX_CHARS:
            return None
        revised = original.replace(before, after)
        if not as_json:
            return revised if not keys and re.search(r"\bfile\b", task, re.I) else None
        if keys != ["path", "old_string", "new_string"]:
            return None
        fields = {"path": path, "old_string": original, "new_string": revised}
    elif as_json and keys == ["path", "code"] and "rename" not in task.lower():
        fields = {"path": path, "code": original}
    else:
        return None
    return json.dumps(fields, separators=(",", ":"), ensure_ascii=False)


class StructuredCopy:
    """Index one whole candidate, including ambiguous and terminal anchors."""

    def __init__(self, prompt: list[int], tokens: list[int]) -> None:
        self.prompt = prompt
        self._index: dict[tuple[int, ...], tuple[int, ...]] = {}
        for end in range(min(_WIDTHS), len(tokens) + 1):
            following = tuple(tokens[end : end + MAX_COPY])
            for width in _WIDTHS:
                if end < width:
                    continue
                key = tuple(tokens[end - width : end])
                previous = self._index.setdefault(key, following)
                if previous != following:
                    shared = 0
                    for a, b in zip(previous, following):
                        if a != b:
                            break
                        shared += 1
                    self._index[key] = previous[:shared]

    @classmethod
    def prepare(
        cls, tokenizer: Tokenizer, history: list[int], boundary: int
    ) -> StructuredCopy | None:
        """Restrict proposals to a complete single-turn, thinking-off prompt."""
        if not 0 < boundary <= min(len(history), _MAX_CHARS):
            return None
        prompt = history[:boundary]
        try:
            text = tokenizer.decode(prompt, skip_special_tokens=False)
        except (ValueError, TypeError, OverflowError, RuntimeError):
            return None
        candidate = _render(text)
        if not candidate or len(candidate) > _MAX_CHARS:
            return None
        try:
            tokens = tokenizer.encode(candidate, add_special_tokens=False).ids
        except (ValueError, TypeError, OverflowError, RuntimeError):
            return None
        if not 6 <= len(tokens) <= 4096:
            return None
        return cls(prompt, tokens)

    def propose(
        self,
        history: list[int],
        committed: list[int],
        generated: int,
        room: int,
        native: list[int],
    ) -> list[int]:
        """Fill a gap or extend an agreeing native draft on committed output."""
        boundary = len(history) - generated
        if boundary != len(self.prompt) or history[:boundary] != self.prompt:
            return native
        tail = history[max(boundary, len(history) - max(_WIDTHS)) :] + committed
        for width in _WIDTHS:
            if len(tail) < width:
                continue
            draft = self._index.get(tuple(tail[-width:]))
            if draft is None:
                continue
            draft = draft[: max(0, room)]
            if len(draft) < 3 or len(draft) <= len(native):
                return native
            if draft[: len(native)] != tuple(native):
                return native
            return list(draft)
        return native
