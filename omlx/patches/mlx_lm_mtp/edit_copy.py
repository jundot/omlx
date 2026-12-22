# SPDX-License-Identifier: Apache-2.0
"""Draft repeated prompt edits learned from committed output tokens."""

from collections import Counter, defaultdict
from difflib import SequenceMatcher

import numpy as np

from .context_copy import MAX_COPY, ContextCopy, _key


class EditContextCopy(ContextCopy):
    """Propose prompt continuations with recent literal or periodic edits reapplied."""

    _prompt_end = 0
    _start = None
    _observed = 0
    _cursor = 0
    _last_lookup = 0
    _diverged = False

    def _rebuild(self, history):
        super()._rebuild(history)
        self._prompt_end = len(history)
        self._start = None
        self._cursor = 0
        self._observed = 0
        self._last_lookup = 0
        self._diverged = False

    def _locate_source(self, size):
        ids = self._ids
        key = _key(*ids[-3:])
        lo, hi = np.searchsorted(self._sorted_keys, [key, key + 1])
        best = 5
        for end in self._sorted_ends[max(lo, hi - 32) : hi][::-1].tolist():
            matched = 3
            while (
                matched < min(size, end + 1, 48)
                and ids[end - matched] == ids[-1 - matched]
            ):
                matched += 1
            if matched > best:
                self._start = max(0, end + 1 - size)
                best = matched

    def propose(self, limit, wide_limit=None):
        plain = super().propose(limit, wide_limit)
        room = min(self._max_copy, wide_limit if wide_limit is not None else limit)
        if room <= MAX_COPY or limit < 2:
            return plain
        size = len(self._ids) - self._prompt_end
        if self._start is None:
            if size < 12 or size > 96 or size - self._last_lookup < 6:
                return plain
            self._last_lookup = size
            self._locate_source(size)
            if self._start is None:
                return plain
        if size == self._observed or size - self._observed > self._max_copy + 1:
            return plain
        previous = self._cursor if self._observed else self._start
        following = previous + size - self._observed
        if (
            not self._diverged
            and following <= self._prompt_end
            and self._ids[previous:following]
            == self._ids[self._prompt_end + self._observed :]
        ):
            self._observed = size
            self._cursor = following
            return plain
        self._diverged = True
        left = max(self._start, self._cursor - 140)
        output_start = max(0, self._observed - 144)
        output = self._ids[self._prompt_end + output_start :]
        end = min(self._prompt_end, left + len(output) * 2 + 64)
        ops = SequenceMatcher(
            None, self._ids[left:end], output, autojunk=False
        ).get_opcodes()
        if ops and ops[-1][0] == "delete":
            ops.pop()
        if not ops:
            return plain
        tag, first, last, _, _ = ops[-1]
        if tag != "equal" or last - first < 4:
            return plain
        if sum(j - i for tag, i, j, _, _ in ops if tag == "equal") < 0.55 * len(output):
            return plain
        self._cursor = left + last
        self._observed = size

        literals = defaultdict(Counter)
        positions = defaultdict(list)
        for tag, i, j, a, b in ops:
            if tag == "replace" and j - i <= 8 and b - a <= 8:
                old = tuple(self._ids[left + i : left + j])
                new = tuple(output[a:b])
                literals[old][new] += 1
                positions[j - i, new].append(left + i)
        replacements = [
            (old, new)
            for old, counts in literals.items()
            if len(counts) == 1
            for new, count in counts.items()
            if count >= 2
        ]
        periods = []
        for (width, new), matches in positions.items():
            if len(matches) >= 3:
                a, b, c = matches[-3:]
                if b - a == c - b and c - b > width:
                    periods.append((c, c - b, width, new))
        if not replacements and not periods:
            return plain

        result = []
        i = self._cursor
        while i < self._prompt_end and len(result) < room:
            for last, stride, width, new in periods:
                if (
                    i + width <= self._prompt_end
                    and i > last
                    and (i - last) % stride == 0
                ):
                    break
            else:
                for old, new in replacements:
                    width = len(old)
                    if (
                        i + width <= self._prompt_end
                        and tuple(self._ids[i : i + width]) == old
                    ):
                        break
                else:
                    result.append(self._ids[i])
                    i += 1
                    continue
            result.extend(new)
            i += width
        return result[:room] if len(result) > MAX_COPY else plain
