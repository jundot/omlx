# SPDX-License-Identifier: Apache-2.0
"""Bounded attention state for Inkling 2's sliding layer visits.

A sliding visit attends to its newest ``window`` keys only, so older keys are
never read again. Its keys and values are therefore state of bounded size, and
they live beside the visit's conv windows in one ``ArraysCache``:

    slot 0, 1   keys and values, [B, heads, n, dim], oldest first
    slot 2-5    the four conv windows
    slot 6      left padding of each row, [B] int32

A full-attention visit keeps a ``KVCache`` and a plain four-slot
``ArraysCache``.

The state holds the ``window - 1`` keys the next token can still reach.
Appending writes into a buffer with room to grow, so a decode step copies
nothing; the buffer is re-cut once per ``window`` tokens. Keys are only ever
dropped in whole attention tiles, so a single row's prefill tiles sit where a
cache of every key would have them and its output is bit-identical to it.
"""

from __future__ import annotations

import mlx.core as mx

from . import kernels
from mlx_lm.models.cache import ArraysCache as _ArraysCache

KEYS, VALUES, CONV, PADDING = 0, 1, 2, 6
SLOTS = 7

# Keys per tile of the flash prefill kernel (BK in kernels._FLASH_SOURCE).
_TILE = 16


class ArraysCache(_ArraysCache):
    """``ArraysCache`` of a sliding visit, joinable across rows.

    Rows hold key windows of different lengths, so joining left-pads the
    shorter ones and slot 6 says by how much. The class keeps mlx-lm's name
    because oMLX selects its cache handlers by class name; a restored state
    arrives as the plain class and ``adopt`` turns it into this one.
    """

    _omlx_mtp_batch_rollback_cache = True

    def __init__(self, size: int = SLOTS, left_padding=None, window: int = 0):
        super().__init__(size, left_padding)
        self.window = window

    @classmethod
    def adopt(cls, entry, window: int | None = None):
        """The state behind ``entry`` (oMLX wraps restored states), as this class."""
        state = entry
        while not isinstance(state, _ArraysCache):
            state = state._inner
        if type(state) is _ArraysCache:
            state.__class__ = cls
            state.window = 0
        if window is not None:
            state.window = window
        return state

    def snapshot_state(self) -> tuple:
        """The state slots as arrays that own their memory."""
        return tuple(None if c is None else mx.contiguous(c) for c in self.cache)

    def extract(self, idx):
        realign(self)
        row = ArraysCache(len(self.cache), window=self.window)
        row.cache = [None if c is None else c[idx : idx + 1] for c in self.cache]
        pad = _padding(self)[idx]
        if pad and row.cache[KEYS] is not None:
            row.cache[KEYS] = row.cache[KEYS][:, :, pad:]
            row.cache[VALUES] = row.cache[VALUES][:, :, pad:]
        if row.cache[KEYS] is not None:
            row.cache[PADDING] = mx.zeros((1,), dtype=mx.int32)
        row.cache = list(row.snapshot_state())
        return row

    def filter(self, batch_indices):
        realign(self)
        super().filter(batch_indices)
        pads = _padding(self)
        drop = min(pads, default=0)
        if drop:
            # Whole padding columns only.
            self.cache[KEYS] = self.cache[KEYS][:, :, drop:]
            self.cache[VALUES] = self.cache[VALUES][:, :, drop:]
            self.cache[PADDING] = mx.array([p - drop for p in pads], dtype=mx.int32)

    def extend(self, other):
        realign(self)
        joined = _join([self, other])
        self.cache = joined.cache
        self.left_padding = None
        self.lengths = None

    @classmethod
    def merge(cls, caches):
        return _join(caches)


def _padding(state) -> list[int]:
    keys = state.cache[KEYS]
    if keys is None:
        return []
    pad = state.cache[PADDING]
    if pad is None:
        return [0] * keys.shape[0]
    return [int(p) for p in pad.tolist()]


def _join(states) -> ArraysCache:
    """One batched state from ``states``; windows right-aligned."""
    joined = ArraysCache(len(states[0].cache), window=states[0].window)
    widths = [0 if s.cache[KEYS] is None else s.cache[KEYS].shape[2] for s in states]
    width = max(widths)
    for slot in range(len(joined.cache)):
        parts = [s.cache[slot] for s in states]
        template = next((p for p in parts if p is not None), None)
        if slot == PADDING or template is None:
            continue
        rows = []
        for state, part, own in zip(states, parts, widths):
            if part is None:
                shape = (state.batch_size, *template.shape[1:])
                part = mx.zeros(shape, dtype=template.dtype)
                if slot in (KEYS, VALUES):
                    part = part[:, :, :0]
            if slot in (KEYS, VALUES) and own < width:
                fill = (part.shape[0], part.shape[1], width - own, part.shape[3])
                part = mx.concatenate(
                    [mx.zeros(fill, dtype=template.dtype), part], axis=2
                )
            rows.append(part)
        joined.cache[slot] = mx.concatenate(rows, axis=0)
    if width:
        pads = []
        for state, own in zip(states, widths):
            if state.cache[KEYS] is None:
                pads.extend([width] * state.batch_size)
            else:
                pads.extend(p + width - own for p in _padding(state))
        joined.cache[PADDING] = mx.array(pads, dtype=mx.int32)
    return joined


class _Buffer:
    """Growth buffers of one state; rows ``[0, n)`` hold keys."""

    __slots__ = ("keys", "values", "n", "view", "pads", "shown", "tails")

    def __init__(self):
        self.keys = self.values = self.view = None
        self.n = 0
        # Left padding of each row, in buffer rows and as last published.
        self.pads: list[int] = []
        self.shown: list[int] | None = None
        self.tails: list[int] = []

    @property
    def capacity(self) -> int:
        return 0 if self.keys is None else self.keys.shape[2]


def _buffer(state) -> _Buffer:
    buffer = state.__dict__.get("_omlx_window")
    keys = state.cache[KEYS]
    if buffer is not None and buffer.view is keys:
        return buffer
    # A new, restored, joined or filtered state: start from what it holds.
    buffer = _Buffer()
    if keys is not None:
        buffer.keys, buffer.values = keys, state.cache[VALUES]
        buffer.view = keys
        buffer.n = keys.shape[2]
        buffer.pads = _padding(state)
        buffer.shown = list(buffer.pads)
    state.__dict__["_omlx_window"] = buffer
    return buffer


def _floor_tile(n: int) -> int:
    return max(0, n) // _TILE * _TILE


def _reach(state, buffer: _Buffer) -> int:
    return _floor_tile(buffer.n - max(buffer.tails, default=0) - (state.window - 1))


def _publish(state, buffer: _Buffer) -> None:
    """Set the state slots to the keys a later step can still reach."""
    start = _reach(state, buffer)
    state.cache[KEYS] = buffer.keys[:, :, start : buffer.n]
    state.cache[VALUES] = buffer.values[:, :, start : buffer.n]
    buffer.view = state.cache[KEYS]
    pads = [max(0, p - start) for p in buffer.pads]
    if pads != buffer.shown or state.cache[PADDING] is None:
        state.cache[PADDING] = mx.array(pads, dtype=mx.int32)
        buffer.shown = pads


def append(state, keys: mx.array, values: mx.array):
    """Add a chunk's keys and values to a sliding visit's state.

    Returns the keys and values the chunk attends to, the chunk's own rows
    last, and the rows' left padding (None when no row is padded).
    """
    if kernels.is_differentiable():
        # Invariant: avoid Python .tolist() padding syncs inside mx.compile
        # while keeping exact sliding-window concatenation and left_padding.
        prev_k = state.cache[KEYS]
        prev_v = state.cache[VALUES]
        if prev_k is None:
            k_all, v_all, left_padding = keys, values, None
        else:
            k_all = mx.concatenate([prev_k, keys], axis=2)
            v_all = mx.concatenate([prev_v, values], axis=2)
            left_padding = state.cache[PADDING]
        window = state.window
        if window <= 0:
            raise ValueError("A sliding state needs its layer's window size")
        keep = min(int(k_all.shape[2]), window)
        state.cache[KEYS] = k_all[:, :, -keep:]
        state.cache[VALUES] = v_all[:, :, -keep:]
        if left_padding is not None:
            drop = int(k_all.shape[2]) - keep
            state.cache[PADDING] = mx.maximum(left_padding - drop, 0)
        return k_all, v_all, left_padding
    buffer = _buffer(state)
    window = state.window
    if window <= 0:
        raise ValueError("A sliding state needs its layer's window size")
    length = keys.shape[2]
    first = _reach(state, buffer)
    if buffer.n + length > buffer.capacity:
        # Re-cut: the reachable keys move to the front of a buffer with room
        # for this chunk, or for the next ``window`` decode steps.
        kept = buffer.n - first
        b, heads, _, dim = keys.shape
        shape = (b, heads, kept + max(length, window), dim)
        new_keys = mx.zeros(shape, dtype=keys.dtype)
        new_values = mx.zeros(shape, dtype=values.dtype)
        tails = buffer.tails
        if kept and not tails:
            new_keys[:, :, :kept] = buffer.keys[:, :, first : buffer.n]
            new_values[:, :, :kept] = buffer.values[:, :, first : buffer.n]
        elif kept:
            for row, tail in enumerate(tails):
                end = buffer.n - tail
                new_keys[row, :, tail:kept] = buffer.keys[row, :, first:end]
                new_values[row, :, tail:kept] = buffer.values[row, :, first:end]
        buffer.keys, buffer.values, buffer.n = new_keys, new_values, kept
        buffer.pads = [
            max(0, p - first) + (tails[i] if tails else 0)
            for i, p in enumerate(buffer.pads)
        ]
        buffer.tails = []
        first = 0
    if not buffer.pads:
        buffer.pads = [0] * keys.shape[0]
    # The state slots are views of the buffers; dropping them first lets the
    # write below happen in place.
    state.cache[KEYS] = state.cache[VALUES] = buffer.view = None
    if buffer.tails:
        starts = mx.array([buffer.n - tail for tail in buffer.tails], dtype=mx.int32)
        slots = starts[:, None, None, None] + mx.arange(length, dtype=mx.int32)[:, None]
        slots = mx.broadcast_to(slots, keys.shape)
        buffer.keys = mx.put_along_axis(buffer.keys, slots, keys, axis=2)
        buffer.values = mx.put_along_axis(buffer.values, slots, values, axis=2)
    else:
        buffer.keys[:, :, buffer.n : buffer.n + length] = keys
        buffer.values[:, :, buffer.n : buffer.n + length] = values
    buffer.n += length
    _publish(state, buffer)
    left_padding = None
    if any(buffer.pads):
        pads = [max(0, p - first) for p in buffer.pads]
        left_padding = mx.array(pads, dtype=mx.int32)
    return (
        buffer.keys[:, :, first : buffer.n],
        buffer.values[:, :, first : buffer.n],
        left_padding,
    )


def trim(state, counts: list[int]) -> bool:
    """Drop the ``counts[b]`` newest keys of row ``b``: the rejected drafts of
    the verify block just appended, which the buffer still holds the window
    for. Rows that drop more than the fewest end early (``tails``)."""
    buffer = _buffer(state)
    if buffer.keys is None or min(counts) < 0 or max(counts) > buffer.n:
        return False
    state.cache[KEYS] = state.cache[VALUES] = buffer.view = None
    common = min(counts)
    buffer.n -= common
    extra = [count - common for count in counts]
    if any(extra):
        ends = [t + e for t, e in zip(buffer.tails or [0] * len(extra), extra)]
        least = min(ends)
        buffer.n -= least
        buffer.tails = [end - least for end in ends] if max(ends) > least else []
    _publish(state, buffer)
    return True


def tails(state) -> list[int] | None:
    """Keys each row ends before the newest (ragged rows), or None."""
    buffer = state.__dict__.get("_omlx_window")
    if buffer is None or buffer.view is not state.cache[KEYS]:
        return None
    return buffer.tails or None


def realign(state) -> None:
    """End every row at the newest key again; ragged rows move right."""
    if tails(state) is None:
        return
    buffer = _buffer(state)
    state.cache[KEYS] = state.cache[VALUES] = buffer.view = None
    rows_k, rows_v = [], []
    for row, tail in enumerate(buffer.tails):
        k, v = buffer.keys[row : row + 1], buffer.values[row : row + 1]
        if tail:
            pad = mx.zeros((1, k.shape[1], tail, k.shape[3]), dtype=k.dtype)
            end = buffer.n - tail
            k = mx.concatenate([pad, k[:, :, :end], k[:, :, buffer.n :]], axis=2)
            v = mx.concatenate([pad, v[:, :, :end], v[:, :, buffer.n :]], axis=2)
        rows_k.append(k)
        rows_v.append(v)
    buffer.keys = mx.concatenate(rows_k, axis=0)
    buffer.values = mx.concatenate(rows_v, axis=0)
    buffer.pads = [p + t for p, t in zip(buffer.pads, buffer.tails)]
    buffer.tails = []
    _publish(state, buffer)


def newest(state, count: int):
    """The ``count`` newest keys and values, e.g. the chunk just appended."""
    buffer = _buffer(state)
    return (
        buffer.keys[:, :, buffer.n - count : buffer.n],
        buffer.values[:, :, buffer.n - count : buffer.n],
    )


def visits(cache: list) -> list[tuple]:
    """``(KVCache or None, state)`` of each layer visit, read off the entries."""
    out, entry = [], 0
    while entry < len(cache):
        if isinstance(getattr(cache[entry], "cache", None), list):
            out.append((None, ArraysCache.adopt(cache[entry])))
            entry += 1
        else:
            out.append((cache[entry], cache[entry + 1]))
            entry += 2
    return out
