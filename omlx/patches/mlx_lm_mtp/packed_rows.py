# SPDX-License-Identifier: Apache-2.0
"""One verify forward over rows of several requests, each with its own row count.

The forward sees the rows as one sequence, ``(1, rows, width)``, ordered by
request and then by depth. ``RowLayout`` says which request and depth a row
belongs to. It is computed on the GPU from the drafter's confidences, so the
forward is queued before the host knows how the rows were shared out. A model
that runs under ``window`` rotates, stores and attends each row by its layout.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager

import mlx.core as mx
from mlx.utils import tree_map

_STATE = threading.local()
_BANK_STEP = 256
_CERTAIN = 2.0
_DEPTH_TIE = 1e-6


class RowLayout:
    """The rows of one step: ``total`` rows over ``requests`` requests.

    ``request`` and ``depth`` name each row, ``counts`` holds the rows of each
    request and ``first`` its first row. No request gets more than ``cap``. The
    model sets ``positions``, each row's rotary position, once per forward.

    ``slot`` is a row's place among its request's rows, ``depth`` itself unless the rows
    are not one chain. Bit ``i`` of ``hidden`` is then set when a row does not continue
    the row ``i`` before it.
    """

    def __init__(self, request, depth, requests: int, cap: int):
        self.request = request
        self.slot = self.depth = depth
        self.requests = int(requests)
        self.cap = int(cap)
        self.total = int(request.shape[0])
        self.counts = mx.zeros((self.requests,), dtype=mx.int32).at[request].add(1)
        self.first = mx.cumsum(self.counts) - self.counts
        self.hidden = mx.zeros((self.total,), dtype=mx.int32)
        self.positions = None
        self._columns = {}
        self._places = {}
        self._spans = {}
        self._spread = None
        self._leads = None

    def columns(self, ends: tuple) -> mx.array:
        """Each row's position when request ``r`` continues at ``ends[r]``."""
        columns = self._columns.get(ends)
        if columns is None:
            starts = mx.array(ends, dtype=mx.int32)
            columns = self._columns[ends] = starts[self.request] + self.slot
        return columns

    def write(self, bank: mx.array, rows: mx.array, ends: tuple) -> None:
        """Put ``(total, heads, ...)`` rows behind each request's last token."""
        if self.requests == 1:
            block = rows.swapaxes(0, 1)[None]
            bank[:, :, ends[0] : ends[0] + self.total] = block
            return
        if ends not in self._places:
            place = self.request[:, None], self.columns(ends)[:, None]
            # mlx: scatter casts every index unless all have one type.
            self._places[ends] = [index.astype(mx.uint32) for index in place]
        request, column = self._places[ends]
        heads = mx.arange(rows.shape[1], dtype=mx.uint32)
        bank[request, heads, column] = rows

    def spans(self, starts: tuple, ends: tuple, window: int | None) -> mx.array:
        """``(first key, end, request, hidden)`` of the keys each row reads."""
        key = starts, ends, window
        if key not in self._spans:
            ends_at = self.columns(ends) + 1
            starts_at = mx.array(starts, dtype=mx.int32)[self.request]
            if window:
                newest = ends_at - self.slot + self.depth
                starts_at = mx.maximum(starts_at, newest - window)
            self._spans[key] = mx.stack(
                [starts_at, ends_at, self.request, self.hidden], axis=1
            )
        return self._spans[key]

    @staticmethod
    def seen(spans: mx.array, total: int) -> mx.array:
        """Which of ``total`` columns each row of ``spans`` reads."""
        columns = mx.arange(total)
        behind = mx.clip(spans[:, 1:2] - 1 - columns, 0, 31)
        inside = (columns >= spans[:, :1]) & (columns < spans[:, 1:2])
        return inside & ((spans[:, 3:] >> behind) & 1 == 0)

    @property
    def leads(self) -> mx.array:
        """The rows at even slots, then ``-1``: each leads a pair of one request."""
        if self._leads is None:
            pairs = min(self.total, (self.total + self.requests) // 2)
            order = mx.arange(self.total, dtype=mx.int32)
            even = mx.where(self.slot % 2 == 0, order, self.total)
            leads = mx.sort(even)[:pairs]
            self._leads = mx.where(leads < self.total, leads, -1)
        return self._leads

    def pack(self, block: mx.array) -> mx.array:
        """The layout's rows of a ``(requests, cap, ...)`` block."""
        return block[self.request, self.slot]

    def spread(self, rows: mx.array) -> mx.array:
        """``(total, ...)`` rows as ``(requests, cap, ...)``.

        A request's last row repeats past its count.
        """
        if self._spread is None:
            within = mx.minimum(mx.arange(self.cap), self.counts[:, None] - 1)
            self._spread = self.first[:, None] + within
        return rows[self._spread]


class PathRows(RowLayout):
    """A lone verification block with its keys in logical sequence order."""

    def __init__(self, width, tree):
        order = mx.arange(width, dtype=mx.int32)
        super().__init__(mx.zeros_like(order), order, 1, width)
        self.path = None
        if tree is not None:
            n = tree.total
            self.depth = mx.concatenate([tree.depth, order[n:]])
            self.hidden = mx.pad(tree.hidden, [(0, width - n)])
            ancestors = mx.sort(mx.where(tree.on_path, order[:n], n - 1), axis=1)
            self.path = mx.pad(ancestors, [(0, width - n), (0, width - n)])
        self.views = {}

    def view(self, base: int, window: int | None):
        """Keep the prefix shared and give each row its own contiguous last tiles.

        Global attention loads aligned 64-key tiles. Sliding attention starts
        at the oldest visible key, so a 32-key load can straddle the branch
        point by up to 31 keys. Only these final tiles need to be gathered.
        """
        key = base, window
        if key not in self.views:
            stop = base + self.depth + 1
            start = mx.maximum(stop - window, 0) if window else self.request
            spans = mx.stack([start, stop, self.request, self.request], axis=1)
            cut, stride, indices = base, 0, None
            if self.path is not None:
                cut = max(base - 31, 0) if window else base // 64 * 64
                stride = base + self.cap - cut
                shared = mx.broadcast_to(mx.arange(cut, base), (self.total, base - cut))
                indices = mx.concatenate([shared, base + self.path], axis=1).flatten()
            if not window and base + self.cap < 64 and indices is None:
                indices = mx.minimum(mx.arange(64 - base) + base, base + self.cap - 1)
            self.views[key] = (indices, spans, (window or base + self.cap, cut, stride))
        return self.views[key]

    @staticmethod
    def banks(array, indices, cut):
        if indices is None:
            return array
        return mx.concatenate(
            [array[:, :, :cut], mx.take(array, indices, axis=2)], axis=2
        )


def share_rows(confidence: mx.array, total: int) -> RowLayout:
    """Give ``total`` rows to the drafts most likely to be reached and accepted.

    ``confidence`` is ``(requests, drafts)``. Every request verifies its first
    draft. A row's rank depends on confidences up to that row, never on the
    token drawn there, so a sampled request's length is independent of the
    draws it would cut.
    """
    requests, drafts = confidence.shape
    chance = mx.cumprod(mx.clip(confidence.astype(mx.float32), 0.0, 1.0), axis=1)
    chance = chance - _DEPTH_TIE * mx.arange(drafts)
    certain = mx.full((requests, 2), _CERTAIN, dtype=mx.float32)
    chance = mx.concatenate([certain, chance[:, 1:]], axis=1)
    taken = mx.sort(mx.argsort(-chance.reshape(-1))[:total]).astype(mx.int32)
    cap = drafts + 1
    return RowLayout(taken // cap, taken % cap, requests, cap)


@contextmanager
def window(layout: RowLayout):
    previous = current()
    _STATE.layout = layout
    try:
        yield
    finally:
        _STATE.layout = previous


def current() -> RowLayout | None:
    """The layout of the packed forward running on this thread, if any."""
    return getattr(_STATE, "layout", None)


def sharing() -> bool:
    """True while a packed forward runs, also inside ``by_request``."""
    return current() is not None or getattr(_STATE, "block", None) is not None


class _Block:
    def __init__(self, layout: RowLayout, rows: mx.array):
        self.layout = layout
        self.rows = rows
        self.spread = layout.spread(rows[0])


def _block_of(x) -> _Block | None:
    block = getattr(_STATE, "block", None)
    return block if block is not None and x is block.spread else None


def by_request(block, rows, *args, **kwargs):
    """Run ``block`` on rows of a packed step as one block per request.

    ``rows`` is ``(1, total, width)``, and so is the result. ``project`` keeps
    the projections of ``block``'s input at the step's own rows.
    """
    layout = current()
    if layout is None:
        return block(rows, *args, **kwargs)
    _STATE.block = given = _Block(layout, rows)
    try:
        with window(None):
            out = block(given.spread, *args, **kwargs)
    finally:
        _STATE.block = None
    return layout.pack(out)[None]


def project(linears, x):
    """``linears(x)``, computed once per live row inside ``by_request``."""
    block = _block_of(x)
    if block is None:
        return linears(x)
    return tree_map(lambda out: block.layout.spread(out[0]), linears(block.rows))


class KeptPath:
    """The slots a lone request keeps of a step that is not one chain, in order."""

    def __init__(self, slots: list[int]):
        self._first = next((i for i, slot in enumerate(slots) if slot != i), len(slots))
        self._slots = slots[self._first :]
        self._columns = {}

    def close_up(self, end: int, *banks: mx.array) -> None:
        """Put the kept rows in line behind column ``end`` of ``banks``."""
        if not self._slots:
            return
        if end not in self._columns:
            columns = [end + slot for slot in self._slots]
            self._columns[end] = mx.array(columns, dtype=mx.int32)
        at = end + self._first
        for bank in banks:
            kept = mx.take(bank, self._columns[end], axis=2)
            bank[:, :, at : at + len(self._slots)] = kept


class SlidingBank:
    """Keys and values of a sliding-window layer, each request at its own end.

    Request ``r`` holds columns ``[starts[r], ends[r])``. Appends write in
    place, and a bank without room for the next block is rebuilt with the
    newest ``window`` columns of every request at the front. ``offsets`` counts the
    tokens each request has seen.
    """

    def __init__(self, keys, values, starts, ends, offsets, window: int):
        self.keys, self.values = keys, values
        self.starts, self.ends = list(starts), list(ends)
        self.offsets = list(offsets)
        self.window = int(window)
        self.fresh = 0

    def _live(self) -> list[tuple[int, int]]:
        return [
            (max(start, end - self.window), end)
            for start, end in zip(self.starts, self.ends)
        ]

    def _rebuild(self, width: int, right: bool):
        live = self._live()
        banks = []
        for old in (self.keys, self.values):
            bank = mx.zeros((*old.shape[:2], width, old.shape[3]), dtype=old.dtype)
            for row, (start, end) in enumerate(live):
                at = width - (end - start) if right else 0
                bank[row, :, at : at + end - start] = old[row, :, start:end]
            banks.append(bank)
        self.keys, self.values = banks
        sizes = [end - start for start, end in live]
        self.starts = [width - size if right else 0 for size in sizes]
        self.ends = [width if right else size for size in sizes]

    def reserve(self, rows: int) -> None:
        if max(self.ends) + rows > self.keys.shape[2]:
            longest = max(end - start for start, end in self._live()) + rows
            steps = -(-longest // _BANK_STEP) + 1
            self._rebuild(steps * _BANK_STEP, right=False)

    def append(self, keys, values, layout: RowLayout):
        ends = tuple(self.ends)
        layout.write(self.keys, keys, ends)
        layout.write(self.values, values, ends)
        self.fresh = layout.cap
        used = max(self.ends) + layout.cap
        return self.keys[:, :, :used], self.values[:, :, :used]

    def drop(self, count: int) -> None:
        """Take back the newest ``count`` committed columns of the last append."""
        self.fresh -= count
        self.commit([-count] * len(self.ends))

    def commit(self, kept: list[int], path: KeptPath | None = None) -> None:
        if path is not None:
            path.close_up(self.ends[0], self.keys, self.values)
        self.ends = [end + count for end, count in zip(self.ends, kept)]
        self.offsets = [seen + count for seen, count in zip(self.offsets, kept)]

    def row(self, index: int) -> list[mx.array]:
        start, end = self._live()[index]
        return [old[index : index + 1, :, start:end] for old in (self.keys, self.values)]

    def keep(self, rows: list[int]) -> None:
        self.keys, self.values = (old[mx.array(rows)] for old in (self.keys, self.values))
        self.starts = [self.starts[row] for row in rows]
        self.ends = [self.ends[row] for row in rows]
        self.offsets = [self.offsets[row] for row in rows]

    def join(self, other: SlidingBank) -> None:
        """Take in the requests of ``other`` behind this bank's own."""
        width = max(self.keys.shape[2], *(end - start for start, end in other._live()))
        for bank in (self, other):
            if bank.keys.shape[2] != width:
                bank._rebuild(width, right=False)
        self.keys = mx.concatenate([self.keys, other.keys])
        self.values = mx.concatenate([self.values, other.values])
        self.starts += other.starts
        self.ends += other.ends
        self.offsets += other.offsets

    def aligned(self):
        """``(keys, values, left padding)`` with every request ending last."""
        width = max(end - start for start, end in self._live())
        self._rebuild(width, right=True)
        return self.keys, self.values, self.starts
