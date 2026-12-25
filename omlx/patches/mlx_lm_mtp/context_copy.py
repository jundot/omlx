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
_HYBRID_ENTER_MATCH = 6
_HYBRID_MISSES_BEFORE_QUIET = 2
_HYBRID_QUIET_CYCLES = 16
# Suffix automaton indexes the recent prompt tail plus all generated tokens.
_SAM_PROMPT_TAIL = 4096
_SAM_LINK_REFRESH = 8
# 64-bit FNV/polynomial base for 8-gram lookup; exact backward comparison
# eliminates any hash-collision false positives.
_HASH8_LEN = 8
_HASH8_BASE = 1315423911
_U64_MASK = (1 << 64) - 1
# Token ids fit in 20 bits (Qwen vocabularies are ~250K), so a 3-gram packs
# into one int.
_KEY_BITS = 20


def _key(a: int, b: int, c: int) -> int:
    return (a << (2 * _KEY_BITS)) | (b << _KEY_BITS) | c


def _hash8(tokens: Sequence[int], end: int) -> int:
    h = 0
    for i in range(end - _HASH8_LEN + 1, end + 1):
        h = (h * _HASH8_BASE + tokens[i]) & _U64_MASK
    return h


def _hash8_array(tokens: np.ndarray) -> np.ndarray:
    u = tokens.astype(np.uint64)
    base = np.uint64(_HASH8_BASE)
    n = len(u) - _HASH8_LEN + 1
    with np.errstate(over="ignore"):
        h = u[:n].copy()
        for off in range(1, _HASH8_LEN):
            h = h * base + u[off : off + n]
    return h


class SuffixAutomaton:
    """Online suffix automaton tracking the longest repeated tail suffix.

    Appends in amortized O(1) per token and records, after each append at
    global index ``pos``, an exact earlier end position ``match_end < pos``
    and match length ``match_len`` for the longest suffix of the indexed
    stream that appeared earlier.
    """

    __slots__ = (
        "_next",
        "_link",
        "_length",
        "_last_pos",
        "_last",
        "_match_end",
        "_match_len",
    )

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._next: List[Dict[int, int]] = [{}]
        self._link: List[int] = [-1]
        self._length: List[int] = [0]
        self._last_pos: List[int] = [-1]
        self._last = 0
        self._match_end = -1
        self._match_len = 0

    def append(self, token: int, pos: int) -> None:
        cur = len(self._next)
        self._next.append({})
        self._link.append(0)
        self._length.append(self._length[self._last] + 1)
        self._last_pos.append(pos)

        p = self._last
        nxt = self._next
        link = self._link
        length = self._length
        last_pos = self._last_pos
        while p != -1 and token not in nxt[p]:
            nxt[p][token] = cur
            p = link[p]
        if p != -1:
            q = nxt[p][token]
            if length[p] + 1 == length[q]:
                link[cur] = q
            else:
                clone = len(nxt)
                nxt.append(nxt[q].copy())
                link.append(link[q])
                length.append(length[p] + 1)
                last_pos.append(last_pos[q])
                while p != -1 and nxt[p].get(token) == q:
                    nxt[p][token] = clone
                    p = link[p]
                link[q] = clone
                link[cur] = clone

        v = link[cur]
        if v > 0 and last_pos[v] < pos:
            self._match_end = last_pos[v]
            self._match_len = length[v]
        else:
            self._match_end = -1
            self._match_len = 0

        # Refresh recent end positions along a bounded prefix of suffix links
        # so subsequent queries favor the most recent earlier occurrence.
        u = v
        for _ in range(_SAM_LINK_REFRESH):
            if u <= 0:
                break
            last_pos[u] = pos
            u = link[u]
        self._last = cur

    def longest_match(self) -> tuple[int, int]:
        """Return ``(end_pos, match_len)`` of the current tail's longest earlier match."""
        return self._match_end, self._match_len


class ContextCopy:
    """Suffix lookup over one request's committed tokens.

    The prompt (everything known when the index is built) is indexed once
    with numpy using both 3-gram and 64-bit 8-gram sorted arrays so long
    matches buried behind frequent 3-grams are still found in O(log N).
    An online :class:`SuffixAutomaton` tracks the recent prompt tail and all
    generated tokens in O(1) per token without candidate-count truncation.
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
        self._sorted_keys8 = np.zeros(0, dtype=np.uint64)
        self._sorted_ends8 = np.zeros(0, dtype=np.int64)
        self._recent: Dict[int, List[int]] = {}
        self._recent8: Dict[int, List[int]] = {}
        self._sam = SuffixAutomaton()
        self._misses = 0
        self._quiet = 0
        self._whole_copies = 0
        self._ext_misses = 0
        self._ext_quiet = 0

    @property
    def wide_window(self) -> bool:
        return self._wide_window

    def _rebuild(self, history: Sequence[int]) -> None:
        self._ids = list(history)
        self._recent = {}
        self._recent8 = {}
        self._sam.reset()
        n = len(history)
        if n < 3:
            self._sorted_keys = np.zeros(0, dtype=np.int64)
            self._sorted_ends = np.zeros(0, dtype=np.int64)
            self._sorted_keys8 = np.zeros(0, dtype=np.uint64)
            self._sorted_ends8 = np.zeros(0, dtype=np.int64)
            for pos, tok in enumerate(self._ids):
                self._sam.append(tok, pos)
            return
        t = np.asarray(history, dtype=np.int64)
        keys = (t[:-2] << (2 * _KEY_BITS)) | (t[1:-1] << _KEY_BITS) | t[2:]
        order = np.argsort(keys, kind="stable")
        self._sorted_keys = keys[order]
        self._sorted_ends = order + 2
        if n >= _HASH8_LEN:
            keys8 = _hash8_array(t)
            order8 = np.argsort(keys8, kind="stable")
            self._sorted_keys8 = keys8[order8]
            self._sorted_ends8 = order8 + (_HASH8_LEN - 1)
        else:
            self._sorted_keys8 = np.zeros(0, dtype=np.uint64)
            self._sorted_ends8 = np.zeros(0, dtype=np.int64)
        sam_start = max(0, n - _SAM_PROMPT_TAIL)
        for pos in range(sam_start, n):
            self._sam.append(self._ids[pos], pos)

    def extend(self, history: Sequence[int], committed: Sequence[int]) -> bool:
        """Index ``history + committed``; True when the index was rebuilt.

        ``history`` is the request's token list before this cycle's emits.
        The index normally already holds exactly it (the previous cycle
        appended the same committed tokens); anything else — the first
        cycle, a standard step, a re-entry, a fallback — rebuilds from
        ``history``.
        """
        ids = self._ids
        known = len(ids)
        rebuilt = not 0 < known <= len(history) or ids[-1] != history[known - 1]
        if rebuilt:
            self._rebuild(history)
            ids = self._ids
        recent = self._recent
        recent8 = self._recent8
        sam = self._sam
        for token in [*history[len(ids) :], *committed]:
            ids.append(token)
            end = len(ids) - 1
            sam.append(token, end)
            if end >= 2:
                key = _key(ids[end - 2], ids[end - 1], token)
                bucket = recent.get(key)
                if bucket is None:
                    recent[key] = [end]
                else:
                    bucket.append(end)
            if end >= _HASH8_LEN - 1:
                key8 = _hash8(ids, end)
                bucket8 = recent8.get(key8)
                if bucket8 is None:
                    recent8[key8] = [end]
                else:
                    bucket8.append(end)
        return bool(rebuilt)

    def _longest_match(self) -> tuple[int, int]:
        ids = self._ids
        n = len(ids)
        if n < 4:
            return -1, 0
        tail = n - 1
        seen: set[int] = set()
        candidates: List[int] = []

        def add_candidate(end: int) -> None:
            if 0 <= end < tail and end not in seen:
                seen.add(end)
                candidates.append(end)

        sam_end, sam_len = self._sam.longest_match()
        if sam_len >= 3:
            add_candidate(sam_end)

        if n >= _HASH8_LEN:
            key8 = _hash8(ids, tail)
            recent8_hits = self._recent8.get(key8, ())[-_CANDIDATES:]
            for end in reversed(recent8_hits):
                add_candidate(end)
            if len(recent8_hits) < _CANDIDATES and self._sorted_keys8.size:
                key8_u64 = np.uint64(key8)
                lo8 = int(np.searchsorted(self._sorted_keys8, key8_u64, "left"))
                hi8 = int(np.searchsorted(self._sorted_keys8, key8_u64, "right"))
                lo8 = max(lo8, hi8 - (_CANDIDATES - len(recent8_hits)))
                for end in reversed(self._sorted_ends8[lo8:hi8].tolist()):
                    add_candidate(end)

        key = _key(ids[-3], ids[-2], ids[-1])
        recent_hits = self._recent.get(key, ())[-_CANDIDATES:]
        for end in reversed(recent_hits):
            add_candidate(end)
        if len(recent_hits) < _CANDIDATES and self._sorted_keys.size:
            lo = int(np.searchsorted(self._sorted_keys, key, "left"))
            hi = int(np.searchsorted(self._sorted_keys, key, "right"))
            lo = max(lo, hi - (_CANDIDATES - len(recent_hits)))
            for end in reversed(self._sorted_ends[lo:hi].tolist()):
                add_candidate(end)

        # Evaluate newest first so ties go to the most recent occurrence.
        candidates.sort(reverse=True)
        best_end, best_len = -1, 0
        for end in candidates:
            cap = min(_MAX_MATCH, end + 1)
            length = 0
            while length < cap and ids[end - length] == ids[tail - length]:
                length += 1
            if length > best_len:
                best_end, best_len = end, length
                if length == _MAX_MATCH:
                    break
        return best_end, best_len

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
        best_end, best_len = self._longest_match()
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

    def propose_extension(self, mtp_depth: int, limit: int) -> List[int]:
        """Suffix tokens extending an MTP chain beyond ``mtp_depth`` on a
        medium-length match (``6..11`` tokens, below full-copy replacement).

        Keeps the MTP head's first ``mtp_depth`` tokens intact and returns
        only the additional continuation tokens up to ``limit`` total drafts.
        """
        if self._ext_quiet:
            self._ext_quiet -= 1
            return []
        if mtp_depth < 1 or limit <= mtp_depth or len(self._ids) <= _HYBRID_ENTER_MATCH:
            return []
        best_end, best_len = self._longest_match()
        if best_len < _HYBRID_ENTER_MATCH:
            return []
        if best_len >= 10:
            cap = 11 if self._wide_window else _NARROW_COPY
        elif best_len >= 8:
            cap = 5
        else:
            cap = 4
        target = min(limit, cap)
        if target <= mtp_depth:
            return []
        continuation = self._ids[best_end + 1 : best_end + 1 + target]
        if len(continuation) <= mtp_depth:
            return []
        return continuation[mtp_depth:]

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

    def observe_extension(self, accepted: int, mtp_depth: int) -> None:
        """Track acceptance of suffix tokens appended after the MTP prefix."""
        if accepted > mtp_depth:
            self._ext_misses = 0
            return
        self._ext_misses += 1
        if self._ext_misses >= _HYBRID_MISSES_BEFORE_QUIET:
            self._ext_misses = 0
            self._ext_quiet = _HYBRID_QUIET_CYCLES
