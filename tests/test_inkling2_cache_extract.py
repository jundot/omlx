# SPDX-License-Identifier: Apache-2.0
"""Inkling-2 sliding-visit ``ArraysCache.extract``: a single-row bank hands
the row views instead of a fresh copy; a multi-row bank still copies."""

import gc

import mlx.core as mx
import numpy as np

from omlx.patches.inkling2.cache import (
    KEYS,
    PADDING,
    VALUES,
    ArraysCache,
    realign,
)


def _bits(a):
    if a.dtype == mx.bfloat16:
        a = a.view(mx.uint16)
    return np.array(a)

H, D = 2, 64


def _bank(rows, width, key=0):
    c = ArraysCache(window=width)
    c.cache[KEYS] = mx.random.normal(
        (rows, H, width, D), key=mx.random.key(key)
    ).astype(mx.bfloat16)
    c.cache[VALUES] = mx.random.normal(
        (rows, H, width, D), key=mx.random.key(key + 1)
    ).astype(mx.bfloat16)
    c.cache[PADDING] = mx.zeros((rows,), dtype=mx.int32)
    return c


def _active_bytes():
    gc.collect()
    mx.eval(mx.zeros(8))
    return mx.get_active_memory()


def _kv_bytes(cache):
    return sum(int(np.prod(c.shape)) * c.dtype.size for c in cache if c is not None)


def test_single_row_extract_returns_views_not_copies():
    bank = _bank(1, 4096)
    realign(bank)
    mx.eval(bank.cache[KEYS], bank.cache[VALUES])
    a0 = _active_bytes()
    row = bank.extract(0)
    mx.eval(row.cache[KEYS], row.cache[VALUES])
    # A view aliases the bank; a copy would add the row's full KV bytes.
    assert _active_bytes() - a0 < _kv_bytes(row.cache) // 4


def test_multi_row_extract_still_copies():
    bank = _bank(2, 4096)
    realign(bank)
    mx.eval(bank.cache[KEYS], bank.cache[VALUES])
    a0 = _active_bytes()
    row = bank.extract(0)
    mx.eval(row.cache[KEYS], row.cache[VALUES])
    # The extracted row owns its storage so sibling rows can be freed.
    assert _active_bytes() - a0 >= _kv_bytes(row.cache) // 2
    del bank
    gc.collect()
    ref = _bank(2, 4096)
    np.testing.assert_array_equal(
        _bits(row.cache[KEYS]), _bits(ref.cache[KEYS][0:1])
    )


def test_extracted_row_matches_source():
    bank = _bank(1, 512)
    row = bank.extract(0)
    del bank
    gc.collect()
    ref = _bank(1, 512)
    np.testing.assert_array_equal(
        _bits(row.cache[KEYS]), _bits(ref.cache[KEYS])
    )
    np.testing.assert_array_equal(
        _bits(row.cache[VALUES]), _bits(ref.cache[VALUES])
    )
