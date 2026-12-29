# SPDX-License-Identifier: Apache-2.0
"""Defer the KV-bank realignment of a ragged MTP rollback.

When batch rows accept different draft counts, the stock rollback rolls every
lagging row over the whole logical width so all rows end at ``_idx`` again.
Here a rollback on a marked cache records a per-row *tail* instead: row ``r``
keeps its keys in ``[left_padding[r], _idx - tail[r])`` and writes its next
block at ``_idx - tail[r]``. The padded-row attention (which marks the caches
it serves) and Inkling 2's flash decode read tails.

The bank is realigned (the stock roll, all tails at once) when a tail exceeds
``_MAX_TAIL`` or before anything else touches the cache: ``filter``,
``extend``, ``extract`` and outside reads of ``keys`` / ``values``.

A drafter target drops per row with the cache's own ``trim_rows``. Its
attention takes the cache's mask, so ``make_mask`` hides each row's tail,
the tails have no bound, and ``extract`` and ``filter`` leave the rows where
they are, as the quantized batch caches do.
"""

from __future__ import annotations

import contextlib
import logging
import threading

import mlx.core as mx
from mlx_lm.models.cache import BatchKVCache as LMBatchKVCache
from mlx_vlm.models.cache import BatchKVCache
from mlx_vlm.models.qwen3_5.speculative_verifier import Qwen3_5BatchInvariantForward
from mlx_vlm.speculative import cache_state

from ..turboquant_kv import row_end_mask
from .kv_roll import _roll_logical_prefix
from .vlm_batch_kv_capacity import _early_growth, apply_batch_kv_capacity_patch

logger = logging.getLogger(__name__)

TAIL = "_omlx_tail"  # list[int] per live row
MARK = "_omlx_tail_ok"
REALIGN_ALL = "_omlx_realign_all"
UNBOUNDED_TAIL = "_omlx_unbounded_tail"
IN_MASK = "_omlx_tail_in_mask"
_PENDING = "_omlx_pending_tail"
# Realign once a tail exceeds this, so the realignment shift stays within the
# native in-place roll (16 columns) after one more verify block.
_MAX_TAIL = 8
_state = threading.local()
_PATCHED = False


def tails(cache):
    """The cache's per-row tails when any is non-zero, else None."""
    t = getattr(cache, "__dict__", {}).get(TAIL)
    return t if t and any(t) else None


def realign(cache) -> None:
    """Roll every row right by its tail, as the stock finalize would have."""
    t = cache.__dict__.pop(TAIL, None)
    if not t or not any(t):
        return
    common = min(t)
    if common:
        cache._idx -= common
        t = [x - common for x in t]
    cache._settle_extracts()
    width = cache._logical_width()
    spare = int(cache._keys.shape[0]) - len(t)
    dtype = cache.left_padding.dtype
    shifts = mx.array(t + [0] * spare, dtype=dtype)[:, None]
    cache._keys = _roll_logical_prefix(
        cache._keys, shifts, width, axis=2, max_shift=max(t)
    )
    cache._values = _roll_logical_prefix(
        cache._values, shifts, width, axis=2, max_shift=max(t)
    )
    cache.left_padding = cache.left_padding + mx.array(t, dtype=dtype)


def _cut_shared_tail(cache, grown) -> None:
    common = min(grown)
    cache._idx -= common
    cache.__dict__[TAIL] = [tail - common for tail in grown]


def trim_rows(cache, counts) -> int:
    """Drop row ``r``'s newest ``counts[r]`` tokens and leave the bank in place."""
    prior = cache.__dict__.get(TAIL) or [0] * len(counts)
    cache.offset = cache.offset - mx.array(counts, dtype=cache.offset.dtype)
    _cut_shared_tail(cache, [tail + count for tail, count in zip(prior, counts)])
    return max(counts)


def _reserve(cache, keys, values, length: int) -> None:
    if cache.__dict__.get("_extracts"):
        cache._settle_extracts()
    if _early_growth["allowed"] and length < cache.step:
        cache._grow_early(length)
    prev = cache._idx
    width = cache._logical_width()
    if cache._keys is None or (prev + length) > width:
        n_steps = (cache.step + length - 1) // cache.step
        if cache._keys is None:
            base = 0
        elif prev % cache.step != 0:
            base = prev
        else:
            base = width
        cache._grow(keys, values, base, base + n_steps * cache.step)


def append_with_tails(cache, keys, values, t) -> tuple:
    """The capacity update with row ``r`` written at ``_idx - t[r]``."""
    prev_internal = _internal()
    _state.internal = True
    try:
        length = int(keys.shape[2])
        _reserve(cache, keys, values, length)
        prev = cache._idx
        cache.offset += length
        cache._idx += length
        for row, tail in enumerate(t):
            start = prev - tail
            cache._keys[row : row + 1, :, start : start + length, :] = keys[
                row : row + 1
            ]
            cache._values[row : row + 1, :, start : start + length, :] = values[
                row : row + 1
            ]
        rows = slice(cache._rows)
        return (
            cache._keys[rows, :, : cache._idx, :],
            cache._values[rows, :, : cache._idx, :],
        )
    finally:
        _state.internal = prev_internal


def _row_ends(cache) -> tuple:
    behind = tails(cache) or [0] * int(cache.offset.shape[0])
    return tuple(cache._idx - tail for tail in behind)


def open_rows(cache, rows: int) -> tuple:
    prev_internal = _internal()
    _state.internal = True
    try:
        _reserve(cache, cache.keys, cache.values, rows)
    finally:
        _state.internal = prev_internal
    cache.__dict__["_omlx_open_rows"] = rows
    return tuple(cache.left_padding.tolist()), _row_ends(cache)


def append_rows(cache, keys, values, layout) -> tuple:
    """Write a packed step's rows, each behind its own request's last token."""
    ends = _row_ends(cache)
    layout.write(cache._keys, keys, ends)
    layout.write(cache._values, values, ends)
    width = cache._idx + cache.__dict__["_omlx_open_rows"]
    live = slice(cache._rows)
    return cache._keys[live, :, :width], cache._values[live, :, :width]


def commit_rows(cache, kept, path=None) -> None:
    """Keep the first ``kept[r]`` rows a packed step wrote for request ``r``.

    ``path`` (``packed_rows.KeptPath``) first puts the rows a lone request keeps there.
    """
    written = _row_ends(cache)
    if path is not None:
        path.close_up(written[0], cache._keys, cache._values)
    ends = [end + count for end, count in zip(written, kept)]
    cache.offset = cache.offset + mx.array(kept, dtype=cache.offset.dtype)
    cache._idx = max(ends)
    cache.__dict__[TAIL] = [cache._idx - end for end in ends]
    cache.__dict__[IN_MASK] = True


def realign_all(cache) -> None:
    """Realign ``cache`` now and the other layers in the next ``set_pads``."""
    realign(cache)
    cache.__dict__[REALIGN_ALL] = True


def _internal() -> bool:
    return getattr(_state, "internal", False)


@contextlib.contextmanager
def verifying():
    """Mark the batch-invariant verifier forward on this thread.

    Only that verifier sends every multi-token block through the tail-aware
    attention seam; an ordinary forward runs masked SDPA over the whole bank.
    """
    prev = getattr(_state, "verify", False)
    _state.verify = True
    try:
        yield
    finally:
        _state.verify = prev


def in_verify() -> bool:
    return getattr(_state, "verify", False)


def _mark_verifier() -> None:
    original = Qwen3_5BatchInvariantForward._model

    def _model(self, *args, **kwargs):
        with verifying():
            return original(self, *args, **kwargs)

    Qwen3_5BatchInvariantForward._model = _model


def _wrap_class(cls) -> None:
    keys_prop, values_prop = cls.keys, cls.values
    orig_prepare, orig_finalize = cls.prepare, cls.finalize
    orig_update = cls.update_and_fetch
    orig_make_mask = cls.make_mask
    orig_extract, orig_filter, orig_extend = cls.extract, cls.filter, cls.extend

    def _guarded_prop(prop):
        def getter(self):
            if not _internal() and tails(self):
                realign(self)
            return prop.fget(self)

        def setter(self, value):
            if not _internal() and tails(self):
                realign(self)
            prop.fset(self, value)

        return property(getter, setter)

    cls.keys = _guarded_prop(keys_prop)
    cls.values = _guarded_prop(values_prop)

    def prepare(self, *, left_padding=None, lengths=None, right_padding=None):
        if (
            right_padding is not None
            and getattr(_state, "defer", False)
            and self.__dict__.get(MARK)
            and max(right_padding) > 0
            and left_padding is None
        ):
            self.__dict__[_PENDING] = [int(p) for p in right_padding]
        return orig_prepare(
            self,
            left_padding=left_padding,
            lengths=lengths,
            right_padding=right_padding,
        )

    def finalize(self):
        pending = self.__dict__.pop(_PENDING, None)
        if pending is None or self._right_padding is None or self._keys is None:
            return orig_finalize(self)
        # The stock finalize minus the roll: offsets (RoPE positions) still drop.
        self.offset = self.offset - self._right_padding
        self._right_padding = None
        prior = self.__dict__.get(TAIL) or [0] * len(pending)
        grown = [a + b for a, b in zip(prior, pending)]
        common = min(grown)
        if common:
            self._idx -= common
            grown = [g - common for g in grown]
        self.__dict__[TAIL] = grown
        if max(grown) > _MAX_TAIL and not self.__dict__.get(UNBOUNDED_TAIL):
            realign(self)

    def update_and_fetch(self, keys, values):
        t = tails(self)
        if t is None:
            return orig_update(self, keys, values)
        if len(t) != int(keys.shape[0]):
            realign(self)
            return orig_update(self, keys, values)
        return append_with_tails(self, keys, values, t)

    def make_mask(self, length, return_array=False, **kwargs):
        t = tails(self)
        if t is None or not self.__dict__.get(IN_MASK):
            return orig_make_mask(self, length, return_array=return_array, **kwargs)
        return row_end_mask(
            [self._idx - tail for tail in t],
            self.left_padding,
            self._idx,
            length,
            kwargs.get("window_size"),
        )

    def mask_trim_rows(self, counts):
        self.__dict__[IN_MASK] = True
        return trim_rows(self, counts)

    def extract(self, idx, start=0):
        t = tails(self)
        if t is None or not self.__dict__.get(IN_MASK):
            realign(self)
            return orig_extract(self, idx, start)
        end = self._idx
        del self.__dict__[TAIL]
        self._idx = end - t[idx]
        try:
            return orig_extract(self, idx, start)
        finally:
            self._idx = end
            self.__dict__[TAIL] = t

    def filter(self, batch_indices):
        t = tails(self)
        if t is None or not self.__dict__.get(IN_MASK):
            realign(self)
            return orig_filter(self, batch_indices)
        rows = (
            batch_indices.tolist()
            if isinstance(batch_indices, mx.array)
            else batch_indices
        )
        del self.__dict__[TAIL]
        orig_filter(self, batch_indices)
        if rows:
            _cut_shared_tail(self, [t[row] for row in rows])

    def extend(self, other):
        realign(self)
        return orig_extend(self, other)

    def live_arrays(self):
        if tails(self) is None or not self.__dict__.get(IN_MASK):
            return self.state
        return self._keys, self._values, self.offset, self.left_padding

    cls.prepare = prepare
    cls.finalize = finalize
    cls.update_and_fetch = update_and_fetch
    cls.make_mask = make_mask
    cls.trim_rows = mask_trim_rows
    cls.open_rows = open_rows
    cls.append_rows = append_rows
    cls.commit_rows = commit_rows
    cls.extract = extract
    cls.filter = filter
    cls.extend = extend
    cls.live_arrays = live_arrays


def apply_qwen35_deferred_realign_patch() -> bool:
    global _PATCHED
    if _PATCHED:
        return False
    # Install the capacity methods first; installing them later replaces the wraps.
    apply_batch_kv_capacity_patch()
    for cls in (BatchKVCache, LMBatchKVCache):
        _wrap_class(cls)

    orig_trim = cache_state._trim_append_caches

    def trim_append_caches(*args, **kwargs):
        # Only a speculative rollback defers; prefill right padding still rolls.
        # It reads ``cache.keys`` itself, which must not realign here.
        _state.defer = True
        _state.internal = True
        try:
            return orig_trim(*args, **kwargs)
        finally:
            _state.defer = False
            _state.internal = False

    cache_state._trim_append_caches = trim_append_caches
    _mark_verifier()
    _PATCHED = True
    logger.info("qwen3_5 deferred ragged-rollback realignment patch applied")
    return True
