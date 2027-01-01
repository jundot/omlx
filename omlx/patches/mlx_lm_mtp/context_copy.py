# SPDX-License-Identifier: Apache-2.0
"""Context-copy drafts for Lightning MTP (prompt lookup).

When the text being written repeats something already in the context (a file
being edited, quoted code, a table), the tokens that followed the earlier
occurrence are a better draft than the MTP head can make. The proposer finds
the longest earlier match of the context tail and proposes the tokens that
came after it. The target model still verifies every draft, so greedy output
is unchanged; only the number of tokens per verify forward changes.

The matching rule follows TensorFold's ``SuffixLookupProposer`` (MIT): a
3-gram index over prompt + generated tokens, the longest backward match up to
64 tokens (the most recent occurrence on ties), and a pause after repeated
zero-accept rounds. Differences, measured on Qwen3.8-Flash-Next: copies
need a 12-token match (TensorFold uses 8; 8-11 token matches in chat and
long-context replies accepted fewer tokens than the MTP chain they replace);
only the 32 most recent occurrences are compared, which bounds the host time
a cycle spends on repetitive text; and a copy proposes 7 tokens (a block
drafter's copy as many as its block), or, on a target that verifies 16-row
windows, 15 when the tail repeats the source verbatim for the configured match
length and the previous copy was accepted whole (text being copied out, like an
edited file, rather than a repeated pattern whose details change every few
lines). A target that verifies longer windows copies 63, 255, then 511 tokens
on such a run. A copy can also follow the drafts a block drafter keeps
(DeepSeek V4.1): the match then includes those drafts, and it takes 3, 5 or 10
tokens at a match of 4, 8 or 16.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Sequence

import numpy as np

# One verify window carries the pending token plus the drafts. Qwen4-Exp's
# row-exact verify kernels (MoE routed window, router, row-exact qmv, fused
# attention, GDN verify, hyper-connections), Inkling 2's compiled verify and
# Muse cover 16 rows, so there a copy proposes at most 15 tokens. An 8-row window
# costs about 55% of a 16-row one (M5 Ultra), so the wide window is kept for
# verbatim runs, where it is accepted whole. Other targets keep 8-row windows
# (GLM-5.3's sparse caches cannot undo a longer verify block), so their copies
# stay at 7 tokens.
MAX_COPY = 15
_WIDE_COPIES = ((15, MAX_COPY), (30, 63), (64, 255), (64, 511))
_NARROW_COPY = 7
_MAX_MATCH = 64
_ENTER_MATCH = 12
_DRAFTER_ENTER_MATCH = 8
_MIN_COPY = 2
_CANDIDATES = 32
_MISSES_BEFORE_QUIET = 4
_QUIET_CYCLES = 8
_AFTER_BLOCK = ((16, 10), (8, 5), (4, 3))
_TEXT_MATCH = 8
_TEXT_BLOCK = 8192
# Token ids fit in 20 bits (Qwen vocabularies are ~250K), so a 3-gram packs
# into one int.
_KEY_BITS = 20


def _key(a: int, b: int, c: int) -> int:
    return (a << (2 * _KEY_BITS)) | (b << _KEY_BITS) | c


def _index(ids: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    t = np.asarray(ids, dtype=np.int64)
    keys = (t[:-2] << (2 * _KEY_BITS)) | (t[1:-1] << _KEY_BITS) | t[2:]
    order = np.argsort(keys, kind="stable")
    return keys[order], order + 2


_JSON_ESCAPE = re.compile(r'\\(u[0-9a-fA-F]{4}|["\\/bfnrt])')
_JSON_ESCAPED = {
    '"': '"',
    "\\": "\\",
    "/": "/",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
}
_LINE_NUMBER = re.compile(r"(?m)^ *\d+(?:[|\t]|: | \| )")


def _unescape(match: re.Match[str]) -> str:
    code = match.group(1)
    if code[0] != "u":
        return _JSON_ESCAPED[code]
    point = int(code[1:], 16)
    return match.group(0) if 0xD800 <= point <= 0xDFFF else chr(point)


class ContextCopy:
    """Suffix lookup over one request's committed tokens.

    The prompt (everything known when the index is built) is indexed once
    with numpy: 3-gram keys sorted stably, so each key's end positions are a
    contiguous ascending run. Tokens appended later go into a dict.
    """

    def __init__(
        self,
        wide_window: bool = False,
        *,
        wide_after_one_window: bool = False,
        block: int | None = None,
        tokenizer: Any = None,
    ) -> None:
        """``wide_window``: the target verifies 16-row windows (MAX_COPY + 1).

        ``block``: tokens of the drafter's block, which a narrow copy fills.
        """
        self._wide_window = wide_window
        self._narrow_copy = block or _NARROW_COPY
        self._enter_match, self._wide_match = _ENTER_MATCH, _MAX_MATCH
        if wide_after_one_window:
            self._enter_match = _DRAFTER_ENTER_MATCH
            self._wide_match = _DRAFTER_ENTER_MATCH + _NARROW_COPY
        self._ids: List[int] = []
        self._sorted_keys = np.zeros(0, dtype=np.int64)
        self._sorted_ends = np.zeros(0, dtype=np.int64)
        self._recent: Dict[int, List[int]] = {}
        self._misses = 0
        self._quiet = 0
        self._whole_copies = 0
        self._tokenizer = tokenizer
        self._text_ids: list[int] = []
        self._text_keys, self._text_ends = _index(())
        self._text_blocks: set[int] = set()
        self._text_block: int | None = None

    @property
    def wide_window(self) -> bool:
        return self._wide_window

    def _rebuild(self, history: Sequence[int]) -> None:
        self._ids = list(history)
        self._recent = {}
        self._sorted_keys, self._sorted_ends = _index(history)

    def _index_tool_text(self) -> bool:
        block, self._text_block = self._text_block, None
        if block is None:
            return False
        self._text_blocks.add(block)
        start = block * _TEXT_BLOCK
        text = self._tokenizer.decode(self._ids[start : start + _TEXT_BLOCK])
        plain = _LINE_NUMBER.sub("", _JSON_ESCAPE.sub(_unescape, text))
        if plain != text:
            self._text_ids += self._tokenizer.encode(plain)
            self._text_keys, self._text_ends = _index(self._text_ids)
        return True

    def extend(self, history: Sequence[int], committed: Sequence[int]) -> bool:
        """Index ``history + committed``; True after one-off index work.

        ``history`` is the request's token list before this cycle's emits.
        The index normally already holds exactly it (the previous cycle
        appended the same committed tokens); anything else — the first
        cycle, a standard step, a re-entry, a fallback — rebuilds from
        ``history`` (about 3 ms per 44K prompt tokens on M5 Ultra).
        """
        ids = self._ids
        known = len(ids)
        rebuilt = not 0 < known <= len(history) or ids[-1] != history[known - 1]
        if rebuilt:
            self._rebuild(history)
            ids = self._ids
        indexed = self._index_tool_text()
        recent = self._recent
        for token in [*history[len(ids) :], *committed]:
            ids.append(token)
            end = len(ids) - 1
            if end >= 2:
                key = _key(ids[end - 2], ids[end - 1], token)
                bucket = recent.get(key)
                if bucket is None:
                    recent[key] = [end]
                else:
                    bucket.append(end)
        return indexed or bool(rebuilt)

    def _longest_match(self) -> tuple[List[int], int, int]:
        ids = self._ids
        n = len(ids)
        key = _key(ids[-3], ids[-2], ids[-1])
        # Newest first; the tail's own entry is skipped below.
        candidates = list(reversed(self._recent.get(key, ())[-_CANDIDATES:]))
        if len(candidates) < _CANDIDATES:
            lo = int(np.searchsorted(self._sorted_keys, key, "left"))
            hi = int(np.searchsorted(self._sorted_keys, key, "right"))
            lo = max(lo, hi - (_CANDIDATES - len(candidates)))
            candidates.extend(reversed(self._sorted_ends[lo:hi].tolist()))
        best_end, best_len, source = -1, 0, ids
        tail = n - 1
        for end in candidates[:_CANDIDATES]:
            if end >= tail:
                continue
            length = 3
            cap = min(_MAX_MATCH, end + 1)
            while length < cap and ids[end - length] == ids[tail - length]:
                length += 1
            if length > best_len:
                best_end, best_len = end, length
                if length == _MAX_MATCH:
                    break
        if self._tokenizer is not None and _TEXT_MATCH <= best_len < _MAX_MATCH:
            block = best_end // _TEXT_BLOCK
            if block not in self._text_blocks:
                self._text_block = block
        if best_len < _MAX_MATCH and self._text_ids:
            text_ids = self._text_ids
            lo = int(np.searchsorted(self._text_keys, key, "left"))
            hi = int(np.searchsorted(self._text_keys, key, "right"))
            ends = self._text_ends[max(lo, hi - _CANDIDATES) : hi].tolist()
            for end in reversed(ends):
                if end + self._narrow_copy >= len(text_ids):
                    continue
                length = 3
                cap = min(_MAX_MATCH, end + 1, n)
                while length < cap and text_ids[end - length] == ids[tail - length]:
                    length += 1
                if length > best_len:
                    best_end, best_len, source = end, length, text_ids
        return source, best_end, best_len

    def follow(self, drafts: Sequence[int], limit: int) -> List[int]:
        """Tokens that followed an earlier occurrence of the tail plus ``drafts``."""
        known = len(self._ids)
        self._ids += drafts
        source, end, matched = self._longest_match()
        take = next((take for least, take in _AFTER_BLOCK if matched >= least), 0)
        copied = source[end + 1 : end + 1 + min(take, limit)]
        del self._ids[known:]
        return copied

    def propose(self, limit: int, wide_limit: int | None = None) -> List[int]:
        """Tokens that followed the longest earlier match of the tail.

        ``wide_limit`` (default ``limit``) caps a verbatim wide copy, so a
        block drafter's caller can let one run past its block.
        """
        if self._quiet:
            self._quiet -= 1
            return []
        if limit < _MIN_COPY or len(self._ids) <= self._enter_match:
            return []
        source, best_end, best_len = self._longest_match()
        if best_len < self._enter_match:
            return []
        verbatim = (
            self._wide_window and self._whole_copies and best_len >= self._wide_match
        )
        if verbatim:
            widest = max(
                width
                for matched, width in _WIDE_COPIES[: self._whole_copies]
                if best_len >= matched
            )
            take = min(limit if wide_limit is None else wide_limit, widest)
        else:
            take = min(limit, self._narrow_copy)
        copied = source[best_end + 1 : best_end + 1 + take]
        return copied if len(copied) >= _MIN_COPY else []

    def observe(self, accepted: int, drafted: int) -> None:
        """Allow a wide copy after one accepted whole; pause copies after
        several rounds whose first token missed."""
        self._whole_copies = self._whole_copies + 1 if accepted == drafted else 0
        if accepted:
            self._misses = 0
            return
        self._misses += 1
        if self._misses >= _MISSES_BEFORE_QUIET:
            self._misses = 0
            self._quiet = _QUIET_CYCLES
