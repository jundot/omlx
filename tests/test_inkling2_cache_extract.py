# SPDX-License-Identifier: Apache-2.0
"""Inkling-2 sliding-visit ``ArraysCache.extract``: a single-row bank hands
the row views instead of a fresh copy; a multi-row bank still copies."""

import gc

import mlx.core as mx
import numpy as np

from omlx.patches.inkling2.cache import KEYS, PADDING, VALUES, ArraysCache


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


def test_single_row_extract_returns_views_not_copies():
    bank = _bank(1, 1024)
    mx.eval(bank.cache[KEYS], bank.cache[VALUES])
    gc.collect()
    mx.reset_peak_memory()
    row = bank.extract(0)
    mx.eval(row.cache[KEYS], row.cache[VALUES])
    # A copy would add the row's full KV bytes (~512 KB).
    assert mx.get_peak_memory() < (1 << 20)


def test_multi_row_extract_still_copies():
    bank = _bank(2, 1024)
    mx.eval(bank.cache[KEYS], bank.cache[VALUES])
    gc.collect()
    mx.reset_peak_memory()
    row = bank.extract(0)
    mx.eval(row.cache[KEYS], row.cache[VALUES])
    assert mx.get_peak_memory() > (
        bank.cache[KEYS].nbytes + bank.cache[VALUES].nbytes
    ) // 4
    del bank
    gc.collect()
    ref = _bank(2, 1024)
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
