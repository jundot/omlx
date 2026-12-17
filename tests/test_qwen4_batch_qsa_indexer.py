# SPDX-License-Identifier: Apache-2.0
"""Qwen4-Exp ``BatchQSAKVCache`` indexer capacity buffer matches the
concatenate bookkeeping (``_ExactIndexer``) bit-for-bit."""

import gc
import random

import mlx.core as mx
import numpy as np
import pytest

from omlx.patches.mlx_vlm_qwen4_exp_compat import (  # noqa: E402
    apply_mlx_vlm_qwen4_exp_compat_patch,
)

apply_mlx_vlm_qwen4_exp_compat_patch()

from mlx_vlm.models.qwen4_exp.cache import dynamic_roll  # noqa: E402
from mlx_vlm.models.qwen4_exp.language import (  # noqa: E402
    BatchQSAKVCache,
    QSAKVCache,
    QSAQuantizedKVCache,
    _append_indexer_positions,
)

H, D, DI = 1, 8, 4


def _bits(a):
    if a.dtype == mx.bfloat16:
        a = a.view(mx.uint16)
    return np.array(a)


def _assert_same(a, b):
    assert a.shape == b.shape
    assert a.dtype == b.dtype
    np.testing.assert_array_equal(_bits(a), _bits(b))


def _rnd(shape, key):
    return mx.random.normal(shape, key=mx.random.key(key)).astype(mx.bfloat16)


def _row(length, key):
    cache = QSAKVCache()
    cache.update_and_fetch(
        _rnd((1, H, length, D), key), _rnd((1, H, length, D), key + 1)
    )
    cache.update_indexer(
        _rnd((1, length, DI), key + 2), mx.arange(length, dtype=mx.int32)[None]
    )
    return cache


class _ExactIndexer:
    """The pre-patch BatchQSAKVCache indexer bookkeeping (exact widths)."""

    def __init__(self, keys, positions):
        self.index_keys = keys
        self.index_position_ids = positions
        self.index_offset = keys.shape[1]

    def update(self, keys, positions):
        self.index_keys = mx.concatenate([self.index_keys, keys], axis=1)
        self.index_position_ids = _append_indexer_positions(
            self.index_position_ids, positions
        )
        self.index_offset = self.index_keys.shape[1]

    def trim(self, n):
        self.index_offset -= n
        self.index_keys = self.index_keys[:, : self.index_offset]
        self.index_position_ids = self.index_position_ids[..., : self.index_offset]

    def roll(self, right_padding):
        self.index_keys = dynamic_roll(self.index_keys, right_padding, axis=1)
        if self.index_position_ids.ndim == 3:
            self.index_position_ids = dynamic_roll(
                self.index_position_ids, right_padding[None], axis=2
            )
        else:
            self.index_position_ids = dynamic_roll(
                self.index_position_ids, right_padding, axis=1
            )


def test_batch_extract_rounds_first_append_to_one_step():
    length = 5000  # 2 * length > one 8192 step, so doubling would show
    batch = BatchQSAKVCache.merge([_row(length, 1), _row(length - 3, 11)])
    row = batch.extract(0)
    row.update_and_fetch(_rnd((1, H, 1, D), 21), _rnd((1, H, 1, D), 22))
    assert row.keys.shape[2] <= 8192  # was max(8192, 2 * 5000)


@pytest.mark.parametrize("mrope", [False, True])
def test_indexer_capacity_matches_concatenate_bit_for_bit(mrope):
    rng = random.Random(7)
    base = 700
    rows = [_row(base, 1), _row(base - 9, 11)]
    batch = BatchQSAKVCache.merge(rows)
    ref = _ExactIndexer(batch.index_keys, batch.index_position_ids)
    widths = set()
    pos = [base, base - 9]
    for step in range(30):
        m = 4
        keys = _rnd((2, m, DI), 1000 + step)
        text = mx.array([[p + i for i in range(m)] for p in pos], dtype=mx.int32)
        positions = mx.broadcast_to(text[None], (3, 2, m)) if mrope else text
        batch.kv_cache.update_and_fetch(
            _rnd((2, H, m, D), 5000 + step), _rnd((2, H, m, D), 9000 + step)
        )
        got_k, got_p = batch.update_indexer(keys, positions)
        ref.update(keys, positions)
        _assert_same(got_k, ref.index_keys)
        _assert_same(got_p, ref.index_position_ids)

        retained = [rng.randint(1, m) for _ in range(2)]
        keep = max(retained)
        batch.trim(m - keep)
        ref.trim(m - keep)
        right = [keep - r for r in retained]
        if any(right):
            batch.prepare(right_padding=right)
            batch.finalize()
            ref.roll(mx.array(right))
        mx.eval(batch._index_keys, batch._index_position_ids)
        _assert_same(batch.index_keys, ref.index_keys)
        _assert_same(batch.index_position_ids, ref.index_position_ids)
        assert batch.index_offset == ref.index_offset == batch.kv_cache.size()
        widths.add(int(batch._index_keys.shape[1]))
        pos = [p + r for p, r in zip(pos, retained)]

    assert len(widths) <= 2
    assert all(w % BatchQSAKVCache.index_step == 0 for w in widths)
    _assert_same(batch.state[1], ref.index_keys)


def test_externally_assigned_indexer_keeps_plain_attribute_semantics():
    batch = BatchQSAKVCache([0])
    keys = _rnd((1, 4, DI), 3)
    batch.index_keys = keys
    batch.index_position_ids = mx.arange(4, dtype=mx.int32)[None]
    # index_offset intentionally left at 0, as the old attribute allowed.
    _assert_same(batch.index_keys, keys)
    batch.update_indexer(_rnd((1, 1, DI), 4), mx.array([[4]], dtype=mx.int32))
    assert batch.index_offset == 5
    assert batch.index_keys.shape == (1, 5, DI)


def test_join_lands_indexer_on_capacity_bit_for_bit():
    batch = BatchQSAKVCache.merge([_row(700, 1), _row(650, 11)])
    donor = _row(1500, 21).to_batch([0])
    pads = [1500 - batch.index_offset, 0]
    ref_keys = mx.concatenate(
        [
            mx.pad(batch.index_keys, [(0, 0), (pads[0], 0), (0, 0)]),
            donor.index_keys,
        ]
    )
    ref_positions = mx.concatenate(
        [
            mx.pad(batch.index_position_ids, [(0, 0), (pads[0], 0)]),
            donor.index_position_ids,
        ]
    )
    batch.extend(donor)
    mx.eval(batch._index_keys, batch._index_position_ids)
    _assert_same(batch.index_keys, ref_keys)
    _assert_same(batch.index_position_ids, ref_positions)
    assert batch.index_offset == batch.kv_cache.size() == 1500
    # Past the joined width the capacity buffer is zero, and the first
    # appends write in place instead of regrowing an exact-width bank.
    assert not np.any(_bits(batch._index_keys[:, 1500:]))
    width = int(batch._index_keys.shape[1])
    ref = _ExactIndexer(ref_keys, ref_positions)
    for step in range(8):
        keys = _rnd((3, 4, DI), 300 + step)
        positions = mx.broadcast_to(
            mx.arange(1500 + 4 * step, 1504 + 4 * step, dtype=mx.int32)[None], (3, 4)
        )
        batch.kv_cache.update_and_fetch(
            _rnd((3, H, 4, D), 500 + step), _rnd((3, H, 4, D), 700 + step)
        )
        got_k, got_p = batch.update_indexer(keys, positions)
        ref.update(keys, positions)
        _assert_same(got_k, ref.index_keys)
        _assert_same(got_p, ref.index_position_ids)
        assert int(batch._index_keys.shape[1]) == width


@pytest.mark.parametrize("mrope", [False, True])
def test_qsa_filter_lands_indexer_on_ladder(mrope):
    batch = BatchQSAKVCache.merge([_row(90, 1), _row(30, 11), _row(140, 21)])
    positions = batch.index_position_ids
    if mrope:
        positions = mx.broadcast_to(positions[None], (3, *positions.shape))
        batch.index_position_ids = positions
    ref = _ExactIndexer(batch.index_keys, batch.index_position_ids)

    def append(rows, key):
        keys = _rnd((rows, 2, DI), key)
        text = mx.broadcast_to(mx.array([[key, key + 1]], dtype=mx.int32), (rows, 2))
        pos = mx.broadcast_to(text[None], (3, rows, 2)) if mrope else text
        batch.kv_cache.update_and_fetch(
            _rnd((rows, 1, 2, 8), key + 1), _rnd((rows, 1, 2, 8), key + 2)
        )
        got_k, got_p = batch.update_indexer(keys, pos)
        ref.update(keys, pos)
        _assert_same(got_k, ref.index_keys)
        _assert_same(got_p, ref.index_position_ids)

    append(3, 500)
    batch.filter(mx.array([0, 1]))
    shift = 140 - 90
    ref.index_keys = ref.index_keys[:2, shift:]
    ref.index_position_ids = ref.index_position_ids[..., :2, shift:]
    ref.index_offset -= shift
    mx.eval(batch._index_keys, batch._index_position_ids)
    _assert_same(batch.index_keys, ref.index_keys)
    _assert_same(batch.index_position_ids, ref.index_position_ids)
    assert batch.index_offset == batch.kv_cache.size() == ref.index_offset
    width = int(batch._index_keys.shape[1])
    assert width > batch.index_offset
    assert not np.any(_bits(batch._index_keys[:, batch.index_offset :]))
    for step in range(6):
        append(2, 600 + 4 * step)
        assert int(batch._index_keys.shape[1]) == width


def _row_bytes(row):
    k, v = row.keys, row.values
    return int(np.prod(k.shape)) * k.dtype.size + int(
        np.prod(v.shape)
    ) * v.dtype.size


def _active_bytes():
    gc.collect()
    mx.eval(mx.zeros(8))
    return mx.get_active_memory()


def test_single_row_extract_returns_views_not_copies():
    batch = BatchQSAKVCache.merge([_row(8192, 1)])
    batch.realign_tails()
    mx.eval(
        batch.kv_cache.keys,
        batch.kv_cache.values,
        batch.index_keys,
        batch.index_position_ids,
    )
    a0 = _active_bytes()
    row = batch.extract(0)
    mx.eval(row.keys, row.values, row.index_keys, row.index_position_ids)
    # A view aliases the bank; a copy would add the row's full KV bytes.
    assert _active_bytes() - a0 < _row_bytes(row) // 4


def test_multi_row_extract_still_copies():
    batch = BatchQSAKVCache.merge([_row(8192, 1), _row(8190, 11)])
    batch.realign_tails()
    mx.eval(batch.kv_cache.keys, batch.kv_cache.values)
    a0 = _active_bytes()
    row = batch.extract(0)
    mx.eval(row.keys, row.values, row.index_keys, row.index_position_ids)
    # The extracted row must own its memory so the bank can be freed.
    assert _active_bytes() - a0 >= _row_bytes(row) // 2
    del batch
    gc.collect()
    mx.eval(row.keys, row.values)
    ref = _row(8192, 1)
    _assert_same(row.keys[..., : row.offset, :], ref.keys[..., : row.offset, :])
    _assert_same(
        row.values[..., : row.offset, :], ref.values[..., : row.offset, :]
    )


def test_single_row_qsa_extract_returns_views_not_copies():
    src = _row(8192, 1)
    mx.eval(src.keys, src.values, src.index_keys, src.index_position_ids)
    a0 = _active_bytes()
    row = src.extract(0)
    mx.eval(row.keys, row.values, row.index_keys, row.index_position_ids)
    assert _active_bytes() - a0 < _row_bytes(row) // 4


def test_extract_single_row_outlives_bank_and_matches():
    ref = _row(700, 1)
    batch = BatchQSAKVCache.merge([_row(700, 1)])
    row = batch.extract(0)
    del batch
    gc.collect()
    mx.eval(row.keys, row.values, row.index_keys, row.index_position_ids)
    assert row.offset == ref.offset
    _assert_same(row.keys, ref.keys[..., : row.offset, :])
    _assert_same(row.values, ref.values[..., : row.offset, :])
    _assert_same(row.index_keys, ref.index_keys)
    _assert_same(row.index_position_ids, ref.index_position_ids)


def test_extracted_single_row_keeps_decoding():
    batch = BatchQSAKVCache.merge([_row(700, 1)])
    row = batch.extract(0)
    del batch
    gc.collect()
    k, v = row.update_and_fetch(_rnd((1, H, 1, D), 21), _rnd((1, H, 1, D), 22))
    mx.eval(k, v)
    assert int(k.shape[2]) == 701


def test_qsa_quantized_single_row_extract_returns_views():
    src = QSAQuantizedKVCache(group_size=64, bits=8)
    src.update_and_fetch(
        _rnd((1, H, 8192, 64), 1), _rnd((1, H, 8192, 64), 2)
    )
    src.update_indexer(
        _rnd((1, 8192, 64), 3), mx.arange(8192, dtype=mx.int32)[None]
    )
    mx.eval(*src.keys, *src.values, src.index_keys)
    row_bytes = sum(
        int(np.prod(x.shape)) * x.dtype.size for x in (*src.keys, *src.values)
    )
    a0 = _active_bytes()
    row = src.extract(0)
    mx.eval(*row.keys, *row.values, row.index_keys, row.index_position_ids)
    # A copy of the quantized row plus the index bank would add ~6 MB.
    assert _active_bytes() - a0 < row_bytes // 4
