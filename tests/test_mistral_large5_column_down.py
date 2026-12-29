# SPDX-License-Identifier: Apache-2.0
"""Column-major routed down-projections: layout, decode kernels and prefill."""

import unittest
from unittest.mock import patch

import numpy as np

try:
    import mlx.core as mx
    import mlx.nn as nn
except ModuleNotFoundError as exc:
    if exc.name != "mlx":
        raise
    mx = None

if mx is not None:
    from omlx.custom_kernels.nax import is_nax_available
    from omlx.patches.mistral_large5 import column_down, compact, compact_decode
    from omlx.patches.mistral_large5.column_down import (
        ColumnDown,
        column_scales,
        identity_bank,
        pack_columns,
        restore_rows,
        row_scales,
        sparse_down,
        to_columns,
        to_rows,
    )
    from omlx.patches.mistral_large5.compact_decode import decode
    from omlx.patches.mistral_large5.compact_down import project_down
    from omlx.patches.mistral_large5.compact_pack import pack_experts
    from omlx.patches.mistral_large5.compact_up import project_up
    from omlx.patches.mistral_large5.kernels import clamped_relu2_fast
    from omlx.patches.mistral_large5.moe import SwitchClampedReLU2MLP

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


def _row_major(h, w2, s2, ids):
    """Stock per-route down-projections of ``h`` [slots, 7168] in routing order."""
    out = mx.gather_qmm(
        h.reshape(*ids.shape, 1, _W),
        w2,
        s2,
        None,
        rhs_indices=ids,
        transpose=True,
        group_size=32,
        bits=4,
        mode="mxfp4",
    )
    return out.squeeze(-2)


def _activations(rng, slots, zero=0.85):
    """Non-negative BF16 activations over a wide range, most of them zero."""
    h = np.abs(rng.standard_normal((slots, _W))) * np.exp(
        3 * rng.standard_normal((slots, _W))
    )
    h[rng.random(h.shape) < zero] = 0
    return mx.array(h.astype(np.float32)).astype(mx.bfloat16)


def _bits(a):
    return np.asarray(a.view(mx.uint16))


@unittest.skipUnless(mx is not None and mx.metal.is_available(), "requires MLX Metal")
class TestColumnLayout(unittest.TestCase):
    def test_columns_hold_each_hidden_column_by_output_word(self):
        (_, _, w2, s2), codes = _bank()
        weight = to_columns(mx.array(w2))
        self.assertEqual(weight.shape, (_E, _W, _D // 8))
        self.assertEqual(weight.dtype, mx.uint32)
        got = np.asarray(weight)
        shifts = 4 * np.arange(8, dtype=np.uint32)
        expected = (
            (codes.transpose(0, 2, 1).reshape(_E, _W, _D // 8, 8) << shifts)
            .sum(-1)
            .astype(np.uint32)
        )
        np.testing.assert_array_equal(got, expected)
        np.testing.assert_array_equal(np.asarray(to_rows(weight)), w2)
        scales = column_scales(mx.array(s2))
        self.assertEqual(scales.shape, (_E, _W // 32, _D))
        np.testing.assert_array_equal(np.asarray(scales), s2.transpose(0, 2, 1))
        np.testing.assert_array_equal(np.asarray(row_scales(scales)), s2)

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
        full = (512, _D, _W // 8)
        with patch.object(column_down, "_EXPERTS", _E):
            self.assertTrue(column_down.supported(mx.array(w2), mx.array(s2)))
            s2[1, 3, 4] = 241
            self.assertFalse(column_down.supported(mx.array(w2), mx.array(s2)))
        self.assertNotEqual(w2.shape, full)
        packed = pack_experts(*map(mx.array, (w1, s1, w2, s2)), columns=True)
        self.assertIsNotNone(packed)
        self.assertEqual(packed[2].ndim, 1)
        self.assertEqual(packed[3].shape, s2.shape)

    def test_a_bank_that_keeps_every_channel_is_converted_whole(self):
        (w1, s1, w2, s2), _ = _bank()
        weights = {
            f"a.{name}": mx.array(value)
            for name, value in zip(
                ("w1.weight", "w1.scales", "w2.weight", "w2.scales"), (w1, s1, w2, s2)
            )
        }
        full = (512, _W, _D // 8)

        class Shaped:
            """The first tensor's shape check, without a 512-expert bank."""

            def __init__(self, array):
                self.array, self.shape = array, full

        def run(columns):
            bank = dict(weights)
            bank["a.w1.weight"] = Shaped(bank["a.w1.weight"])
            with (
                patch.object(compact, "pack_experts", lambda *a, **k: None),
                patch.object(compact, "supported", lambda w, s: True),
            ):
                return compact.pack_available(bank, {"a.": 3}, columns=columns), bank

        packed, bank = run(False)
        self.assertEqual(packed, {})
        self.assertIs(bank["a.w2.weight"], weights["a.w2.weight"])
        packed, bank = run(True)
        self.assertEqual(list(packed), [3])
        self.assertEqual(len(packed[3]), 2)
        self.assertEqual(bank["a.w2.weight"].shape, (_E, _W, _D // 8))
        self.assertEqual(bank["a.w2.scales"].shape, (_E, _W // 32, _D))
        np.testing.assert_array_equal(np.asarray(to_rows(bank["a.w2.weight"])), w2)


@unittest.skipUnless(mx is not None and mx.metal.is_available(), "requires MLX Metal")
class TestColumnDecode(unittest.TestCase):
    def test_unpacked_decode_has_the_row_major_bits(self):
        (_, _, w2, s2), codes = _bank()
        w2m, s2m = mx.array(w2), mx.array(s2)
        weight, scales = to_columns(w2m), column_scales(s2m)
        rng = np.random.default_rng(5)
        for rows, zero in (
            (1, 0.85),
            (1, 0.0),
            (2, 0.85),
            (3, 0.5),
            (4, 0.0),
            (16, 0.9),
        ):
            with self.subTest(rows=rows, zero=zero):
                ids = mx.array(rng.integers(0, _E, (1, rows, 10), dtype=np.uint32))
                h = _activations(rng, rows * 10, zero)
                # One all-zero slot and one that is zero in whole 16-column segments.
                h[0] = 0
                if rows > 1:
                    h[1, 32:4096] = 0
                reference = _row_major(h, w2m, s2m, ids)
                out = sparse_down(h, weight, scales, ids)
                self.assertEqual(out.shape, (1, rows, 10, _D))
                self.assertEqual(out.dtype, mx.bfloat16)
                np.testing.assert_array_equal(_bits(out), _bits(reference))
                self.assertFalse(np.asarray(out[0, 0, 0].astype(mx.float32)).any())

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

    def test_module_matches_switch_linear(self):
        (_, _, w2, s2), codes = _bank()
        w2m, s2m = mx.array(w2), mx.array(s2)
        down = ColumnDown(to_columns(w2m), column_scales(s2m), lambda rows: "rows")
        rng = np.random.default_rng(8)
        ids = mx.array(rng.integers(0, _E, (1, 20, 10), dtype=np.uint32))
        h = _activations(rng, 200).reshape(1, 20, 10, 1, _W)
        out = down(h, ids)
        self.assertEqual(out.shape, (1, 20, 10, 1, _D))
        reference = mx.gather_qmm(
            h,
            w2m,
            s2m,
            None,
            rhs_indices=ids,
            transpose=True,
            group_size=32,
            bits=4,
            mode="mxfp4",
        )
        np.testing.assert_array_equal(_bits(out), _bits(reference))
        self.assertEqual(down.sparse(h.reshape(200, _W), ids).shape, (1, 20, 10, _D))
        names = {name for name, _ in down.parameters().items()}
        self.assertEqual(names, {"weight", "scales"})

    def test_switch_keeps_its_bits_with_the_column_bank(self):
        # With 24 experts stock runs every shape below per row, sorted or not.
        experts = 24
        switch = SwitchClampedReLU2MLP(_D, _W, 2, clamp_scale=16.0)
        switch.set_dtype(mx.bfloat16)
        nn.quantize(switch, group_size=32, bits=4, mode="mxfp4")
        switch.eval()
        rng = np.random.default_rng(12)
        for linear, (n, k), low in (
            (switch.w1, (_W, _D), 120),
            (switch.w2, (_D, _W), 112),
        ):
            linear.weight = mx.array(
                rng.integers(2**32, size=(experts, n, k // 8), dtype=np.uint32)
            )
            linear.scales = mx.array(
                rng.integers(low, 125, size=(experts, n, k // 32), dtype=np.uint8)
            )
        x = mx.array(rng.standard_normal((7, _D), dtype=np.float32) * 3)
        x = x.astype(mx.bfloat16)
        routes = mx.array(rng.integers(0, experts, (7, 10), dtype=np.uint32))
        scores = mx.softmax(mx.array(rng.standard_normal((7, 10), np.float32)), axis=-1)
        # Seven rows are 70 routes, which the switch sorts by expert.
        shapes = ((1, 1), (1, 4), (2, 3), (1, 7))

        def run(batch, tokens):
            n = batch * tokens
            rows = x[:n].reshape(batch, tokens, _D)
            ids = routes[:n].reshape(batch, tokens, 10)
            weights = scores[:n].reshape(batch, tokens, 10)
            outs = (
                switch(rows, ids),
                switch(rows, ids, scores=weights, weighted_sum=True),
            )
            return [np.asarray(out.astype(mx.float32)).view(np.uint32) for out in outs]

        expected = [run(*shape) for shape in shapes]
        bank = switch.w2

        def path(rows):
            self.assertTrue(compact._use_qmv(rows, experts))
            return "rows"

        switch.w2 = ColumnDown(
            to_columns(bank.weight), column_scales(bank.scales), path
        )
        for shape, (slots, summed) in zip(shapes, expected, strict=True):
            with self.subTest(shape=shape):
                actual_slots, actual_summed = run(*shape)
                self.assertTrue(slots.any())
                np.testing.assert_array_equal(actual_slots, slots)
                np.testing.assert_array_equal(actual_summed, summed)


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

    def test_unpacked_prefill_has_the_stock_bits(self):
        (_, _, w2, s2), _ = _bank()
        w2m = mx.tile(mx.array(w2), (2, 1, 1))
        s2m = mx.tile(mx.array(s2), (2, 1, 1))
        weight, scales = to_columns(w2m), column_scales(s2m)
        offsets, segments = identity_bank()
        self.assertEqual(offsets.shape, (513,))
        self.assertEqual(segments.shape, (512, 448))
        self.assertEqual(int(segments[3, 5].item()), 0xFFFF0000 | 80)
        rng = np.random.default_rng(10)
        for rows in (130, 640, 817):
            with self.subTest(rows=rows):
                ids = mx.array(np.sort(rng.integers(0, 8, rows, dtype=np.uint32)))
                h = _activations(rng, rows).reshape(rows, 1, _W)
                expected = mx.gather_qmm(
                    h,
                    w2m,
                    s2m,
                    None,
                    rhs_indices=ids,
                    transpose=True,
                    group_size=32,
                    bits=4,
                    mode="mxfp4",
                    sorted_indices=True,
                )
                for dense in (True, False):
                    out = project_down(
                        h, ids, weight, scales, offsets, segments, True, dense
                    )
                    np.testing.assert_array_equal(_bits(out), _bits(expected))

    def test_module_follows_the_stock_dispatch(self):
        (_, _, w2, s2), _ = _bank()
        w2m, s2m = mx.array(w2), mx.array(s2)
        weight, scales = to_columns(w2m), column_scales(s2m)
        rows = 4 * 512
        rng = np.random.default_rng(11)
        ids = mx.array(np.sort(rng.integers(0, _E, rows, dtype=np.uint32)))
        h = _activations(rng, rows).reshape(rows, 1, _W)

        def stock(x, sorted_indices):
            return mx.gather_qmm(
                x,
                w2m,
                s2m,
                None,
                rhs_indices=ids,
                transpose=True,
                group_size=32,
                bits=4,
                mode="mxfp4",
                sorted_indices=sorted_indices,
            )

        calls = []
        real = column_down.project_down

        def spy(*args, **kwargs):
            calls.append(kwargs)
            return real(*args, **kwargs)

        def run(path, dtype=mx.bfloat16, sorted_indices=True):
            down = ColumnDown(weight, scales, lambda count: path)
            return down(h.astype(dtype), ids, sorted_indices)

        with patch.object(column_down, "project_down", spy):
            tiled = run("tiles")
            self.assertEqual(len(calls), 1)
            self.assertTrue(calls[0]["columns"] and calls[0]["dense"])
            dense = run("dense")
            unsorted = run("tiles", sorted_indices=False)
            slots = run("rows")
            wide = run("rows", mx.float32)
            self.assertEqual(len(calls), 1)
        self.assertEqual(tiled.shape, (rows, 1, _D))
        np.testing.assert_array_equal(_bits(dense), _bits(stock(h, True)))
        np.testing.assert_array_equal(_bits(unsorted), _bits(stock(h, False)))
        np.testing.assert_array_equal(
            _bits(slots).reshape(rows, _D),
            _bits(stock(h, False)).reshape(rows, _D),
        )
        self.assertEqual(wide.dtype, mx.float32)
        np.testing.assert_array_equal(
            np.asarray(wide), np.asarray(stock(h.astype(mx.float32), True))
        )

    def test_down_path(self):
        plan = compact._prefill_plan(4 * 512, 512)
        self.assertIsNotNone(plan)
        checked = frozenset({plan})
        self.assertEqual(compact.down_path(10, checked), "rows")
        self.assertEqual(compact.down_path(2047, checked), "rows")
        self.assertEqual(compact.down_path(4 * 512, checked), "tiles")
        self.assertEqual(compact.down_path(4 * 512, frozenset()), "dense")

    def test_load_check(self):
        checked = compact.prepare_prefill()
        self.assertTrue(compact.prepare_columns(checked))
        self.assertTrue(compact.prepare_columns(frozenset()))
        wrong = column_down.sparse_down

        def broken(*args, **kwargs):
            return wrong(*args, **kwargs) * 2

        def broken_for_one_token(h, weight, scales, ids, *rest):
            out = wrong(h, weight, scales, ids, *rest)
            return out * 2 if ids.size == 10 else out

        for module in (compact, compact_decode):
            for fault in (broken, broken_for_one_token):
                with patch.object(module, "sparse_down", fault):
                    self.assertFalse(compact.prepare_columns(checked))
        with patch.object(compact, "to_rows", lambda w: to_rows(w) + 1):
            self.assertFalse(compact.prepare_columns(checked))


if __name__ == "__main__":
    unittest.main()
