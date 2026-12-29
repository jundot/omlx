# SPDX-License-Identifier: Apache-2.0
"""Column-major packed down-projections: layout, decode kernel and prefill."""

import unittest
from unittest.mock import patch

import numpy as np

try:
    import mlx.core as mx
except ModuleNotFoundError as exc:
    if exc.name != "mlx":
        raise
    mx = None

if mx is not None:
    from omlx.custom_kernels.nax import is_nax_available
    from omlx.patches.mistral_large5 import compact, compact_decode
    from omlx.patches.mistral_large5.column_down import (
        pack_columns,
        restore_rows,
        sparse_down,
    )
    from omlx.patches.mistral_large5.compact_decode import decode
    from omlx.patches.mistral_large5.compact_down import project_down
    from omlx.patches.mistral_large5.compact_pack import pack_experts
    from omlx.patches.mistral_large5.compact_up import project_up
    from omlx.patches.mistral_large5.kernels import clamped_relu2_fast

_D = 1536
_W = 7168
_E = 4


def _bank(seed=91):
    """Four experts; in expert e the hidden columns c with c % (e + 2) == 1 are dead."""
    rng = np.random.default_rng(seed)
    w1 = rng.integers(2**32, size=(_E, _W, _D // 8), dtype=np.uint32)
    s1 = rng.integers(120, 124, size=(_E, _W, _D // 32), dtype=np.uint8)
    codes = rng.integers(16, size=(_E, _D, _W), dtype=np.uint32)
    for e in range(_E):
        codes[e, :, np.arange(_W) % (e + 2) == 1] = 0
    shifts = 4 * np.arange(8, dtype=np.uint32)
    w2 = (codes.reshape(_E, _D, _W // 8, 8) << shifts).sum(-1).astype(np.uint32)
    s2 = rng.integers(112, 125, size=(_E, _D, _W // 32), dtype=np.uint8)
    return (w1, s1, w2, s2), codes


def _bits(a):
    return np.asarray(a.view(mx.uint16))


@unittest.skipUnless(mx is not None and mx.metal.is_available(), "requires MLX Metal")
class TestColumnLayout(unittest.TestCase):
    def test_packed_columns_follow_the_packers_ranks(self):
        bank, codes = _bank()
        weights = tuple(map(mx.array, bank))
        rows = pack_experts(*weights)
        cols = pack_experts(*weights, columns=True)
        self.assertIsNotNone(rows)
        self.assertIsNotNone(cols)
        for i in (0, 1, 4, 5, 6):
            np.testing.assert_array_equal(np.asarray(rows[i]), np.asarray(cols[i]))
        self.assertEqual(rows[7], cols[7])
        offsets, ranks = np.asarray(cols[4]), np.asarray(cols[6])
        packed = np.asarray(cols[2])
        self.assertEqual(packed.shape, (int(offsets[-1]), _D // 8))
        np.testing.assert_array_equal(np.asarray(cols[3]), bank[3].transpose(0, 2, 1))
        shifts = 4 * np.arange(8, dtype=np.uint32)
        for e in range(_E):
            live = np.flatnonzero(ranks[e] >= 0)
            np.testing.assert_array_equal(ranks[e, live], np.arange(live.size))
            block = packed[offsets[e] : offsets[e + 1]]
            got = ((block[:, :, None] >> shifts) & 15).reshape(-1, _D)
            np.testing.assert_array_equal(got[: live.size], codes[e][:, live].T)
            self.assertFalse(got[live.size :].any())
        restored = restore_rows(cols[2], cols[6], cols[4])
        np.testing.assert_array_equal(np.asarray(restored), bank[2])
        dense = compact._restore_weights(*cols[:3], cols[4], cols[6], True)
        np.testing.assert_array_equal(np.asarray(dense[2]), bank[2])

    def test_packed_switch_restores_a_row_major_bank(self):
        bank, _ = _bank()
        cols = pack_experts(*map(mx.array, bank), columns=True)
        inner = compact.nn.Module()
        inner.w1, inner.w2 = compact.nn.Module(), compact.nn.Module()
        inner.w1.weight, inner.w1.scales, inner.w2.weight, inner.w2.scales = cols[:4]
        switch = compact.CompactSwitch(inner, *cols[4:], frozenset(), True)
        dense = switch._expanded()
        for got, expected in zip(
            (dense.w1.weight, dense.w1.scales, dense.w2.weight, dense.w2.scales), bank
        ):
            live = np.asarray(cols[6]) >= 0
            got, expected = np.asarray(got), expected.copy()
            if got.shape[1] == _W:
                # Dead up-projection rows come back blank.
                expected[~live] = 127 if expected.dtype == np.uint8 else 0
            np.testing.assert_array_equal(got, expected)
        # The packed bank itself is untouched.
        self.assertIs(switch.switch.w2.weight, cols[2])
        self.assertEqual(switch.switch.w2.scales.shape, (_E, _W // 32, _D))

    def test_pack_columns_zeroes_padding_rows(self):
        (_, _, w2, _), codes = _bank()
        sources = mx.array(np.array([5, -1, 2 * _W + 7, -1], dtype=np.int32))
        got = np.asarray(pack_columns(mx.array(w2), sources))
        shifts = 4 * np.arange(8, dtype=np.uint32)
        nib = ((got[:, :, None] >> shifts) & 15).reshape(4, _D)
        np.testing.assert_array_equal(nib[0], codes[0][:, 5])
        np.testing.assert_array_equal(nib[2], codes[2][:, 7])
        self.assertFalse(nib[1].any() or nib[3].any())

    def test_bank_with_an_exponent_past_the_loader_range_stays_row_major(self):
        (w1, s1, w2, s2), _ = _bank()
        s2[1, 3, 4] = 241
        packed = pack_experts(*map(mx.array, (w1, s1, w2, s2)), columns=True)
        self.assertIsNotNone(packed)
        self.assertEqual(packed[2].ndim, 1)
        self.assertEqual(packed[3].shape, s2.shape)


@unittest.skipUnless(mx is not None and mx.metal.is_available(), "requires MLX Metal")
class TestColumnDecode(unittest.TestCase):
    def test_packed_decode(self):
        bank, codes = _bank()
        weights = tuple(map(mx.array, bank))
        rows_bank = pack_experts(*weights)
        cols_bank = pack_experts(*weights, columns=True)
        rng = np.random.default_rng(7)
        for batch, tokens in ((1, 1), (1, 2), (2, 2), (1, 16), (1, 40)):
            with self.subTest(batch=batch, tokens=tokens):
                x = mx.array(
                    rng.standard_normal((batch, tokens, _D)), dtype=mx.bfloat16
                )
                ids = mx.array(
                    rng.integers(0, _E, (batch, tokens, 10), dtype=np.uint32)
                )
                reference = decode(x, ids, rows_bank[:6], rows_bank[-1])
                out = decode(x, ids, cols_bank[:6], cols_bank[-1], True)
                self.assertEqual(out.shape, reference.shape)
                np.testing.assert_array_equal(_bits(out), _bits(reference))


@unittest.skipUnless(mx is not None and mx.metal.is_available(), "requires MLX Metal")
class TestColumnPrefill(unittest.TestCase):
    def setUp(self):
        if not is_nax_available():
            self.skipTest("NAX unavailable")

    def test_packed_prefill_has_the_row_major_bits(self):
        bank, _ = _bank()
        weights = tuple(mx.tile(mx.array(a), (2, 1, 1)) for a in bank)
        old = pack_experts(*weights)
        new = pack_experts(*weights, columns=True)
        rng = np.random.default_rng(9)
        for rows in (33, 320, 640, 817):
            with self.subTest(rows=rows):
                xt = mx.array(
                    rng.standard_normal((rows // 3, 1, _D)), dtype=mx.bfloat16
                )
                row_map = mx.arange(rows, dtype=mx.uint32) % (rows // 3)
                ids = mx.array(np.sort(rng.integers(0, 8, rows, dtype=np.uint32)))
                h = project_up(xt, row_map, ids, *old[:2], old[4], old[6], old[7])
                h = clamped_relu2_fast(h, 16.0)
                expected = project_down(h, ids, *old[2:6])
                out = project_down(h, ids, *new[2:6], columns=True)
                np.testing.assert_array_equal(_bits(out), _bits(expected))

    def test_load_check(self):
        checked = compact.prepare_prefill()
        self.assertTrue(compact.prepare_columns(checked))
        self.assertTrue(compact.prepare_columns(frozenset()))

        def broken(*args):
            return sparse_down(*args) * 2

        def broken_for_one_token(h, weight, scales, ids, *rest):
            out = sparse_down(h, weight, scales, ids, *rest)
            return out * 2 if ids.size == 10 else out

        for wrong in (broken, broken_for_one_token):
            with patch.object(compact_decode, "sparse_down", wrong):
                self.assertFalse(compact.prepare_columns(checked))
        with patch.object(compact, "restore_rows", lambda *a: restore_rows(*a) + 1):
            self.assertFalse(compact.prepare_columns(checked))


if __name__ == "__main__":
    unittest.main()
