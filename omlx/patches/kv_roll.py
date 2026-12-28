# SPDX-License-Identifier: Apache-2.0

import mlx.core as mx
from mlx_lm.models.cache import KVCache, dynamic_roll

from omlx.custom_kernels.attention import fast as _attention_fast

_NATIVE_ROLL_MAX_SHIFT = 16


def _ladder_capacity(needed: int, step: int, fraction: int = 16) -> int:
    needed = max(int(needed), 1)
    grain = max(step, (1 << (needed.bit_length() - 1)) // fraction)
    grain = ((grain + step - 1) // step) * step
    return ((needed + 2 * grain - 1) // grain) * grain


def reserve_append_room(caches) -> None:
    for c in caches:
        if type(c) is not KVCache:
            reserve_append_room(getattr(c, "caches", ()))
            continue
        length = c.offset
        capacity = _ladder_capacity(length + c.step, c.step)
        for name in ("keys", "values"):
            rows = getattr(c, name)[..., :length, :]
            shape = (*rows.shape[:2], capacity - length, rows.shape[3])
            spare = mx.broadcast_to(mx.zeros((1, 1, 1, 1), rows.dtype), shape)
            setattr(c, name, mx.concatenate([rows, spare], axis=2))


def _native_roll(x, shifts, length: int, axis: int, max_shift: int):
    if (
        not 0 < max_shift < length
        or max_shift > _NATIVE_ROLL_MAX_SHIFT
        or x.itemsize not in (1, 2, 4)
        or mx.default_device() != mx.gpu
        or not _attention_fast.has_symbol("roll_rows")
    ):
        return None
    rows = mx.broadcast_to(shifts, x.shape[:axis]).reshape(-1).astype(mx.int32)
    return _attention_fast.roll_rows(x, rows, axis % x.ndim, length, max_shift)


def _roll_logical_prefix(x, shifts, length: int, axis: int, max_shift=None):
    if max_shift == 0:
        return x
    if max_shift is not None:
        rolled = _native_roll(x, shifts, length, axis, max_shift)
        if rolled is not None:
            return rolled
    n = x.shape[axis]
    if n == length:
        return dynamic_roll(x, shifts, axis=axis)
    if length <= 0:
        return x
    expand_shifts = (...,) + (None,) * (x.ndim - axis)
    expand_indices = expand_shifts[:-1]
    positions = mx.arange(n)[expand_indices]
    rolled = (positions - shifts[expand_shifts]) % length
    idx = mx.where(positions < length, rolled, positions)
    return mx.take_along_axis(x, idx, axis=axis)
