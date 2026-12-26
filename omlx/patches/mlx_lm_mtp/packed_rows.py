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
    """

    def __init__(self, request, depth, requests: int, cap: int):
        self.request = request
        self.depth = depth
        self.requests = int(requests)
        self.cap = int(cap)
        self.total = int(request.shape[0])
        self.counts = mx.zeros((self.requests,), dtype=mx.int32).at[request].add(1)
        self.first = mx.cumsum(self.counts) - self.counts
        self.positions = None
        self._columns = {}
        self._spans = {}
        self._spread = None
        self._leads = None

    def columns(self, ends: tuple) -> mx.array:
        """Each row's position when request ``r`` continues at ``ends[r]``."""
        columns = self._columns.get(ends)
        if columns is None:
            starts = mx.array(ends, dtype=mx.int32)
            columns = self._columns[ends] = starts[self.request] + self.depth
        return columns

    def spans(self, starts: tuple, ends: tuple, window: int | None) -> mx.array:
        """``(first key, end, request)`` of the keys each row reads."""
        key = starts, ends, window
        if key not in self._spans:
            ends_at = self.columns(ends) + 1
            starts_at = mx.array(starts, dtype=mx.int32)[self.request]
            if window:
                starts_at = mx.maximum(starts_at, ends_at - window)
            self._spans[key] = mx.stack([starts_at, ends_at, self.request], axis=1)
        return self._spans[key]

    @property
    def leads(self) -> mx.array:
        """The rows at even depth, then ``-1``: each leads a pair of one request."""
        if self._leads is None:
            pairs = min(self.total, (self.total + self.requests) // 2)
            order = mx.arange(self.total, dtype=mx.int32)
            even = mx.where(self.depth % 2 == 0, order, self.total)
            leads = mx.sort(even)[:pairs]
            self._leads = mx.where(leads < self.total, leads, -1)
        return self._leads

    def pack(self, block: mx.array) -> mx.array:
        """The layout's rows of a ``(requests, cap, ...)`` block."""
        return block[self.request, self.depth]

    def spread(self, rows: mx.array) -> mx.array:
        """``(total, ...)`` rows as ``(requests, cap, ...)``.

        A request's last row repeats past its count.
        """
        if self._spread is None:
            within = mx.minimum(mx.arange(self.cap), self.counts[:, None] - 1)
            self._spread = self.first[:, None] + within
        return rows[self._spread]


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


class SlidingBank:
    """Keys and values of a sliding-window layer, each request at its own end.

    Request ``r`` holds columns ``[starts[r], ends[r])``. Appends write in
    place, and a bank without room for the next block is rebuilt with the
    newest ``window`` columns of every request at the front.
    """

    def __init__(self, keys, values, starts, ends, window: int):
        self.keys, self.values = keys, values
        self.starts, self.ends = list(starts), list(ends)
        self.window = int(window)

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
        columns = layout.columns(tuple(self.ends))
        self.keys[layout.request, :, columns] = keys
        self.values[layout.request, :, columns] = values
        used = max(self.ends) + layout.cap
        return self.keys[:, :, :used], self.values[:, :, :used]

    def commit(self, kept: list[int]) -> None:
        self.ends = [end + count for end, count in zip(self.ends, kept)]

    def aligned(self):
        """``(keys, values, left padding)`` with every request ending last."""
        width = max(end - start for start, end in self._live())
        self._rebuild(width, right=True)
        return self.keys, self.values, self.starts
