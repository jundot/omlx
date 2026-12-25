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
on such a run.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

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
# Token ids fit in 20 bits (Qwen vocabularies are ~250K), so a 3-gram packs
# into one int.
_KEY_BITS = 20


def _key(a: int, b: int, c: int) -> int:
    return (a << (2 * _KEY_BITS)) | (b << _KEY_BITS) | c


class SuffixAutomaton:
    """Online O(1)-amortized Suffix Automaton (SAM) for exact longest suffix matching.

    Tracks the exact longest suffix of the current sequence that occurred strictly earlier
    in the prompt/generation history along with a valid earlier end position, regardless of
    how many times the trailing 3-gram repeats (eliminating misses caused by bounded
    candidate scans on long repetitive code, JSON, or log prompts).
    """

    __slots__ = ("_next", "_link", "_length", "_endpos", "_last", "_size", "_match_end", "_match_len")

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._next: List[Dict[int, int]] = [{}]
        self._link: List[int] = [-1]
        self._length: List[int] = [0]
        self._endpos: List[int] = [-1]
        self._last: int = 0
        self._size: int = 0
        self._match_end: int = -1
        self._match_len: int = 0

    def append(self, token: int) -> None:
        pos = self._size
        self._size = pos + 1
        cur = len(self._length)
        self._next.append({})
        self._link.append(0)
        self._length.append(self._length[self._last] + 1)
        self._endpos.append(pos)

        p = self._last
        nxt = self._next
        lnk = self._link
        while p != -1 and token not in nxt[p]:
            nxt[p][token] = cur
            p = lnk[p]

        if p == -1:
            lnk[cur] = 0
            self._match_end = -1
            self._match_len = 0
        else:
            q = nxt[p][token]
            # Before linking cur, q represents substrings ending strictly before pos.
            self._match_end = self._endpos[q]
            self._match_len = self._length[p] + 1
            if self._length[p] + 1 == self._length[q]:
                lnk[cur] = q
                self._endpos[q] = pos
            else:
                clone = len(self._length)
                self._next.append(nxt[q].copy())
                self._link.append(lnk[q])
                self._length.append(self._length[p] + 1)
                self._endpos.append(pos)
                while p != -1 and nxt[p].get(token) == q:
                    nxt[p][token] = clone
                    p = lnk[p]
                lnk[q] = clone
                lnk[cur] = clone
        self._last = cur

    def longest_match(self, cap: int = _MAX_MATCH) -> tuple[int, int]:
        """Return ``(end_pos, length)`` of the longest strictly earlier suffix match."""
        if self._match_len <= 0 or self._match_end < 0:
            return -1, 0
        return self._match_end, min(self._match_len, cap)


class ContextCopy:
    """Suffix lookup over one request's committed tokens.

    Combines a fast 3-gram recency index (for newest-occurrence tie-breaking)
    with an online O(1) Suffix Automaton (SAM) so long repetitive prompts never
    miss an earlier longest suffix match past the 32-candidate recency cap.
    """

    def __init__(
        self,
        wide_window: bool = False,
        *,
        wide_after_one_window: bool = False,
        block: int | None = None,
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
        self._sam = SuffixAutomaton()
        self._misses = 0
        self._quiet = 0
        self._whole_copies = 0

    @property
    def wide_window(self) -> bool:
        return self._wide_window

    def _rebuild(self, history: Sequence[int]) -> None:
        self._ids = list(history)
        self._recent = {}
        self._sam.reset()
        for tok in self._ids:
            self._sam.append(int(tok))
        if len(history) < 3:
            self._sorted_keys = np.zeros(0, dtype=np.int64)
            self._sorted_ends = np.zeros(0, dtype=np.int64)
            return
        t = np.asarray(history, dtype=np.int64)
        keys = (t[:-2] << (2 * _KEY_BITS)) | (t[1:-1] << _KEY_BITS) | t[2:]
        order = np.argsort(keys, kind="stable")
        self._sorted_keys = keys[order]
        self._sorted_ends = order + 2

    def extend(self, history: Sequence[int], committed: Sequence[int]) -> bool:
        """Index ``history + committed``; True when the index was rebuilt.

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
        recent = self._recent
        sam = self._sam
        for token in [*history[len(ids) :], *committed]:
            tok_i = int(token)
            ids.append(tok_i)
            sam.append(tok_i)
            end = len(ids) - 1
            if end >= 2:
                key = _key(ids[end - 2], ids[end - 1], tok_i)
                bucket = recent.get(key)
                if bucket is None:
                    recent[key] = [end]
                else:
                    bucket.append(end)
        return bool(rebuilt)

    def propose(self, limit: int, wide_limit: int | None = None) -> List[int]:
        """Tokens that followed the longest earlier match of the tail.

        ``wide_limit`` (default ``limit``) caps a verbatim wide copy, so a
        block drafter's caller can let one run past its block.
        """
        if self._quiet:
            self._quiet -= 1
            return []
        ids = self._ids
        n = len(ids)
        if limit < _MIN_COPY or n <= self._enter_match:
            return []
        key = _key(ids[-3], ids[-2], ids[-1])
        # Newest first; the tail's own entry is skipped below.
        candidates = list(reversed(self._recent.get(key, ())[-_CANDIDATES:]))
        if len(candidates) < _CANDIDATES:
            lo = int(np.searchsorted(self._sorted_keys, key, "left"))
            hi = int(np.searchsorted(self._sorted_keys, key, "right"))
            lo = max(lo, hi - (_CANDIDATES - len(candidates)))
            candidates.extend(reversed(self._sorted_ends[lo:hi].tolist()))
        best_end, best_len = -1, 0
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
        # Consult the exact O(1) Suffix Automaton so high-frequency 3-grams never miss
        # a strictly longer earlier match past the 32-candidate recency window.
        if best_len < _MAX_MATCH:
            sam_end, sam_len = self._sam.longest_match(_MAX_MATCH)
            if 0 <= sam_end < tail and (
                sam_len > best_len or (sam_len == best_len and sam_end > best_end)
            ):
                best_end, best_len = sam_end, sam_len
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
        copied = ids[best_end + 1 : best_end + 1 + take]
        return copied if len(copied) >= _MIN_COPY else []

    def propose_branches(
        self,
        limit: int,
        *,
        wide_limit: int | None = None,
        max_branches: int = 3,
        min_match: int | None = None,
    ) -> List[tuple[int, List[int]]]:
        """Return up to ``max_branches`` distinct earlier suffix continuations.

        Each entry is ``(match_len, tokens)`` ordered by descending ``match_len``
        (newest occurrence first on ties) and deduplicated by continuation tokens.
        Combines the 3-gram recency index with the online Suffix Automaton so
        competing earlier continuations can be verified simultaneously in a
        speculative tree.
        """
        if self._quiet or max_branches <= 0:
            return []
        ids = self._ids
        n = len(ids)
        enter = self._enter_match if min_match is None else max(3, int(min_match))
        if limit < _MIN_COPY or n <= enter:
            return []
        key = _key(ids[-3], ids[-2], ids[-1])
        candidates = list(reversed(self._recent.get(key, ())[-_CANDIDATES:]))
        if len(candidates) < _CANDIDATES:
            lo = int(np.searchsorted(self._sorted_keys, key, "left"))
            hi = int(np.searchsorted(self._sorted_keys, key, "right"))
            lo = max(lo, hi - (_CANDIDATES - len(candidates)))
            candidates.extend(reversed(self._sorted_ends[lo:hi].tolist()))
        tail = n - 1
        scored: List[tuple[int, int]] = []
        seen_ends = set()
        for end in candidates[:_CANDIDATES]:
            if end >= tail or end in seen_ends:
                continue
            seen_ends.add(end)
            length = 3
            cap = min(_MAX_MATCH, end + 1)
            while length < cap and ids[end - length] == ids[tail - length]:
                length += 1
            if length >= enter:
                scored.append((length, end))
        sam_end, sam_len = self._sam.longest_match(_MAX_MATCH)
        if 0 <= sam_end < tail and sam_len >= enter and sam_end not in seen_ends:
            scored.append((sam_len, sam_end))
        if not scored:
            return []
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        branches: List[tuple[int, List[int]]] = []
        seen_cont: set[tuple[int, ...]] = set()
        for match_len, end in scored:
            verbatim = (
                self._wide_window and self._whole_copies and match_len >= self._wide_match
            )
            if verbatim:
                widest = max(
                    width
                    for matched, width in _WIDE_COPIES[: self._whole_copies]
                    if match_len >= matched
                )
                take = min(limit if wide_limit is None else wide_limit, widest)
            else:
                take = min(limit, self._narrow_copy)
            copied = ids[end + 1 : end + 1 + take]
            if len(copied) < _MIN_COPY:
                continue
            sig = tuple(copied)
            if sig in seen_cont:
                continue
            seen_cont.add(sig)
            branches.append((match_len, copied))
            if len(branches) >= max_branches:
                break
        return branches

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
