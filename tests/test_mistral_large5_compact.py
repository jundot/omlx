# SPDX-License-Identifier: Apache-2.0
"""Exact MXFP4 expert packing and ordered decode/prefill regression tests."""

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
    from omlx.patches import m5_gather_qmm_nax as nax
    from omlx.patches.mistral_large5 import compact
    from omlx.patches.mistral_large5.compact import _use_qmv
    from omlx.patches.mistral_large5.compact_decode import decode
    from omlx.patches.mistral_large5.compact_down import project_down
    from omlx.patches.mistral_large5.compact_pack import pack_experts
    from omlx.patches.mistral_large5.compact_up import project_up
    from omlx.patches.mistral_large5.kernels import clamped_relu2_fast


_D = 1536
_W = 7168


def _bank():
    rng = np.random.default_rng(617)
    w1 = rng.integers(2**32, size=(2, _W, _D // 8), dtype=np.uint32)
    s1 = rng.integers(120, 124, size=(2, _W, _D // 32), dtype=np.uint8)
    w2 = np.full((2, _D, _W // 8), 0x80808080, np.uint32)
    s2 = rng.integers(117, 124, size=(2, _D, _W // 32), dtype=np.uint8)
    s2[:, 0, :2] = [117, 123]
    # The second segment starts at rank seven and spans three packed words.
    columns = (
        np.array([0, 7, 8, 15, 16, 31, 32, 63, _W - 1]),
        np.r_[0:7, 16:33, 63:66, 511:514, 1024 : _W - 1 : 5, _W - 1],
    )
    for e, live in enumerate(columns):
        for col in live:
            shift = 4 * int(col % 8)
            word = w2[e, :, col // 8]
            word &= np.uint32(0xFFFFFFFF ^ (15 << shift))
            codes = rng.integers(16, size=_D, dtype=np.uint32)
            codes[0] = 1
            if col == _W - 1:
                codes[:] = 8
                codes[-1] = 9
            word |= codes << shift
    return (w1, s1, w2, s2), columns


def _oracle(bank, columns):
    w1, s1, w2, s2 = bank
    widths = [(len(live) + 7) // 8 * 8 for live in columns]
    offsets = np.cumsum([0, *widths], dtype=np.int32)
    rows = int(offsets[-1])
    up = np.zeros((rows, _D // 8), np.uint32)
    scales = np.zeros((rows, _D // 32), np.uint8)
    down = np.zeros(rows * (_D // 8), np.uint32)
    segments = np.empty((len(columns), _W // 16), np.uint32)
    ranks = np.full((len(columns), _W), -1, np.int32)
    for e, live in enumerate(columns):
        start, end = offsets[e : e + 2]
        up[start : start + len(live)] = w1[e, live]
        scales[start : start + len(live)] = s1[e, live]
        words = down[start * (_D // 8) : end * (_D // 8)].reshape(_D, -1)
        segments[e] = live.searchsorted(np.arange(0, _W, 16))
        for rank, col in enumerate(live.tolist()):
            ranks[e, col] = rank
            segments[e, col // 16] |= np.uint32(1 << (16 + col % 16))
            code = (w2[e, :, col // 8] >> (4 * (col % 8))) & 15
            words[:, rank // 8] |= code << (4 * (rank % 8))
    return up, scales, down, s2, offsets, segments, ranks, max(widths)


class TestCompactOracle(unittest.TestCase):
    def test_signed_zero_and_original_group_round_trip(self):
        bank, columns = _bank()
        _, _, w2, s2 = bank
        _, _, down, _, offsets, segments, ranks, cap = _oracle(bank, columns)
        self.assertEqual(offsets.tolist(), [0, 16, 16 + cap])
        self.assertEqual(segments[0, :3].tolist(), [0x81810000, 0x80010004, 0x10006])
        self.assertEqual(segments[1, 1], 0xFFFF0007)
        self.assertEqual(int(down[0]), 0x11111111)
        self.assertEqual(int(down[1]), 8)
        self.assertEqual(int(down[2 * _D - 1]), 9)
        for e, live in enumerate(columns):
            # Inspect all output rows, including the lone nonzero in the last row.
            reduced = np.bitwise_or.reduce(w2[e], axis=0)
            shifts = np.arange(0, 32, 4, dtype=np.uint32)
            present = ((reduced[:, None] >> shifts) & 7).ravel() != 0
            np.testing.assert_array_equal(np.flatnonzero(present), live)
            np.testing.assert_array_equal(ranks[e] >= 0, present)
            start, end = offsets[e : e + 2] * (_D // 8)
            words = down[start:end].reshape(_D, -1)
            for row in (0, 17, _D - 1):
                src = ((w2[e, row, :, None] >> shifts) & 15).ravel()
                dst = ((words[row, :, None] >> shifts) & 15).ravel()
                np.testing.assert_array_equal(src[live], dst[: len(live)])
                self.assertFalse(dst[len(live) :].any())
                magnitudes = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6])
                fp4 = np.r_[magnitudes, -magnitudes]
                scales = np.exp2(s2[e, row].astype(int) - 127)
                restored = np.zeros(_W)
                for segment, entry in enumerate(segments[e].tolist()):
                    rank = entry & 0xFFFF
                    for bit in range(16):
                        if entry & (1 << (bit + 16)):
                            restored[16 * segment + bit] = (
                                fp4[dst[rank]] * scales[segment // 2]
                            )
                            rank += 1
                np.testing.assert_array_equal(restored, fp4[src] * scales.repeat(32))


@unittest.skipUnless(mx is not None and mx.metal.is_available(), "requires MLX Metal")
class TestCompactExperts(unittest.TestCase):
    def test_exact_layout(self):
        bank, columns = _bank()
        bank[1][0, 0, :2] = [0, 254]
        bank[3][1, -1, -2:] = [254, 0]
        expected = _oracle(bank, columns)
        packed = pack_experts(*map(mx.array, bank))
        self.assertIsNotNone(packed)
        self.assertEqual(len(packed), 8)
        self.assertIs(type(packed[-1]), int)
        self.assertEqual(packed[-1], expected[-1])
        for i, reference in enumerate(expected[:-1]):
            with self.subTest(tensor=i):
                actual = np.asarray(packed[i])
                self.assertEqual(actual.shape, reference.shape)
                self.assertEqual(actual.dtype, reference.dtype)
                if i == 1:
                    # Padding scales are immaterial for a zero weight row.
                    mask = expected[0].any(axis=1)
                    actual, reference = actual[mask], reference[mask]
                np.testing.assert_array_equal(actual, reference)

    def test_rejects_invalid_layout_scales_and_empty_expert(self):
        bank, _ = _bank()
        w1, s1, w2, s2 = map(mx.array, bank)
        empty = bank[2].copy()
        empty[1] = 0x88888888
        for reason, args in (
            ("weight dtype", (w1.astype(mx.int32), s1, w2, s2)),
            ("scale shape", (w1, s1, w2, s2[:, :, :-1])),
            ("expert count", (w1, s1, w2[:1], s2)),
            ("empty expert", (w1, s1, mx.array(empty), s2)),
        ):
            with self.subTest(reason=reason):
                self.assertTrue(pack_experts(*args) is None)
        for i in (1, 3):
            with self.subTest(scale=i):
                args = [w1, s1, w2, s2]
                invalid = bank[i].copy()
                invalid[-1, -1, -1] = 255
                args[i] = mx.array(invalid)
                self.assertTrue(pack_experts(*args) is None)

    def test_rejects_insufficient_net_saving(self):
        w1 = mx.array(np.ones((1, _W, _D // 8), np.uint32))
        s1 = mx.array(np.full((1, _W, _D // 32), 120, np.uint8))
        w2 = np.full((1, _D, _W // 8), 0x11111111, np.uint32)
        s2 = mx.array(np.full((1, _D, _W // 32), 120, np.uint8))
        self.assertTrue(pack_experts(w1, s1, mx.array(w2), s2) is None)
        # Dropping 360 columns exceeds 5% gross, not 5% after retained metadata.
        w2[:, :, :45] = 0x88888888
        self.assertTrue(pack_experts(w1, s1, mx.array(w2), s2) is None)
        self.assertIsNotNone(pack_experts(w1, s1, mx.array(w2), s2, min_saving=0.04))

    def test_ordered_decode(self):
        bank, _ = _bank()
        weights = tuple(map(mx.array, bank))
        del bank
        packed = pack_experts(*weights)
        self.assertIsNotNone(packed)
        rng = np.random.default_rng(401)
        inputs = rng.standard_normal((2, _D), dtype=np.float32)
        routes = np.array(
            [[1, 0, 1, 1, 0, 0, 1, 0, 0, 1], [0, 1, 0, 1, 0] * 2], np.uint32
        )
        x = mx.array(inputs, dtype=mx.bfloat16)
        reference = []
        for token in range(2):
            # One route per expert keeps tiny banks on the vector QMM path.
            opts = dict(
                rhs_indices=mx.arange(2, dtype=mx.uint32).reshape(1, 1, 2),
                transpose=True,
                bits=4,
                group_size=32,
                mode="mxfp4",
                sorted_indices=False,
            )
            row = x[token].reshape(1, 1, 1, 1, _D)
            h = mx.gather_qmm(row, *weights[:2], None, **opts)
            h = clamped_relu2_fast(h, 16.0)
            y = mx.gather_qmm(h, *weights[2:], None, **opts)
            values = np.asarray(y.astype(mx.float32)).reshape(2, _D)
            self.assertTrue(np.isfinite(values).all())
            self.assertTrue(values.any(axis=1).all())
            reference.append(values[routes[token]])
        for batch, tokens in ((1, 1), (1, 2), (2, 1)):
            with self.subTest(batch=batch, tokens=tokens):
                n = batch * tokens
                ids = mx.array(routes[:n]).reshape(batch, tokens, 10)
                out = decode(
                    x[:n].reshape(batch, tokens, _D), ids, packed[:6], packed[-1]
                )
                self.assertEqual(out.shape, (batch, tokens, 10, _D))
                self.assertEqual(out.dtype, mx.bfloat16)
                actual = np.asarray(out.astype(mx.float32))
                expected = np.stack(reference[:n]).reshape(out.shape)
                np.testing.assert_array_equal(
                    actual.view(np.uint32), expected.view(np.uint32)
                )

    def test_ready_before_first_prefill(self):
        if not is_nax_available():
            self.skipTest("NAX unavailable")
        self.assertTrue(hasattr(compact, "prepare_prefill"), "no startup check")
        with (
            patch.object(compact, "_can_prefill", return_value=False),
            patch.object(
                compact,
                "project_up",
                side_effect=AssertionError("unsupported hardware"),
            ),
        ):
            self.assertEqual(compact.prepare_prefill(), frozenset())
        with patch.object(compact, "_can_prefill", return_value=True):
            with patch.object(compact, "project_up", wraps=compact.project_up) as up:
                checked = compact.prepare_prefill()
                self.assertEqual(len(checked), 4)
            for args, _ in up.call_args_list:
                # Short offsets would compile a different Metal address space.
                self.assertGreaterEqual(args[5].size, 8)
            plans = {
                compact.nax._plan(args[2].size, args[5].size - 1, 1536, 7168)
                for args, _ in up.call_args_list
            }
            self.assertEqual(checked, plans)
            self.assertEqual(
                plans,
                {
                    compact.nax._plan(i * 10, 512, 1536, 7168)
                    for i in (205, 2048, 4096, 8192)
                },
            )
            with (
                patch.object(compact, "project_down", return_value=mx.zeros((1,))),
                self.assertRaisesRegex(RuntimeError, "prefill canary"),
            ):
                compact.prepare_prefill()

    def test_duplicate_plan_does_not_authorize_packing(self):
        if not is_nax_available():
            self.skipTest("NAX unavailable")
        plan = nax._plan(2050, 512, _D, _W)
        with (
            patch.object(compact, "_can_prefill", return_value=True),
            patch.object(nax, "_plan", return_value=plan),
        ):
            self.assertFalse(compact.prepare_compaction())

    def test_only_checked_matching_plans_can_prefill(self):
        # Simulate a change in either or both projections after model load.
        # Only exercise dispatch; the real kernels are checked separately.
        plan = nax._plan(2050, 512, _D, _W)
        other = plan._replace(pad=plan.pad + 1)
        empty = mx.zeros((1,))
        ranks = mx.zeros((512, 1), dtype=mx.int32)
        switch = compact.CompactSwitch(
            compact.nn.Module(), empty, empty, ranks, 8, frozenset({plan})
        )
        switch.eval()
        x = mx.zeros((1, 205, _D), dtype=mx.bfloat16)
        idx = mx.zeros((1, 205, 10), dtype=mx.uint32)
        with (
            patch.object(compact, "_can_prefill", return_value=True),
            patch.object(compact.CompactSwitch, "_prefill", return_value=mx.array(1)),
            patch.object(
                compact.CompactSwitch,
                "_expanded",
                return_value=lambda *args: mx.array(2),
            ),
        ):
            self.assertEqual(switch(x, idx).item(), 1)
            for pair in ((plan, other), (other, plan), (other, other)):
                with (
                    self.subTest(plans=pair),
                    patch.object(nax, "_plan", side_effect=pair),
                ):
                    self.assertEqual(switch(x, idx).item(), 2)

    def test_pack_and_decode_canary(self):
        if not is_nax_available():
            self.skipTest("NAX unavailable")
        with patch.object(compact, "_can_prefill", return_value=True):
            self.assertEqual(len(compact.prepare_compaction()), 4)
            with (
                patch.object(
                    compact, "decode", return_value=mx.zeros((1, 1, 10, 1536))
                ),
                self.assertRaisesRegex(RuntimeError, "decode canary"),
            ):
                compact.prepare_compaction()

    def test_reconstruction_canary(self):
        if not is_nax_available():
            self.skipTest("NAX unavailable")
        up, down = compact._expand_kernels()

        def corrupt(**kw):
            return [mx.zeros(kw["output_shapes"][0], dtype=kw["output_dtypes"][0])]

        def bad_scales(**kw):
            if kw["output_dtypes"][0] == mx.uint8:
                return [mx.full(kw["output_shapes"][0], 127, dtype=mx.uint8)]
            return up(**kw)

        with patch.object(compact, "_can_prefill", return_value=True):
            for part, kernels in (
                ("up", (corrupt, down)),
                ("scales", (bad_scales, down)),
                ("down", (up, corrupt)),
            ):
                with (
                    self.subTest(part=part),
                    patch.object(compact, "_expand_kernels", return_value=kernels),
                    self.assertRaisesRegex(RuntimeError, "reconstruction canary"),
                ):
                    compact.prepare_compaction()

    def test_sorted_prefill(self):
        self.assertTrue(_use_qmv(2040, 512))
        self.assertFalse(_use_qmv(2050, 512))
        if not is_nax_available():
            self.skipTest("NAX unavailable")
        bank, columns = _bank()
        live = np.zeros((8, _W), dtype=bool)
        for expert in range(8):
            live[expert, columns[expert % 2]] = True
        weights = tuple(mx.tile(mx.array(a), (4, 1, 1)) for a in bank)
        del bank
        packed = pack_experts(*weights)
        self.assertIsNotNone(packed)
        a, b, c, d, offsets, segments, ranks, cap = packed
        opts = dict(group_size=32, bits=4, mode="mxfp4")
        rng = np.random.default_rng(8183)
        for rows in (33, 320, 640, 817):
            with self.subTest(rows=rows):
                xt = mx.array(
                    rng.standard_normal((rows // 3, 1, _D)), dtype=mx.bfloat16
                )
                row_map = mx.arange(rows, dtype=mx.uint32) % (rows // 3)
                ids = mx.array(np.sort(rng.integers(0, 8, rows, dtype=np.uint32)))
                ref = nax.sorted_gather_qmm(
                    xt, *weights[:2], None, ids, row_map=row_map, **opts
                )
                self.assertIsNotNone(ref)
                h = project_up(xt, row_map, ids, a, b, offsets, ranks, cap)
                masked = mx.where(
                    mx.array(live)[ids][:, None, :], ref, mx.zeros_like(ref)
                )
                np.testing.assert_array_equal(
                    np.asarray(h.view(mx.uint16)), np.asarray(masked.view(mx.uint16))
                )
                expected = nax.sorted_gather_qmm(
                    clamped_relu2_fast(ref, 16.0), *weights[2:], None, ids, **opts
                )
                self.assertIsNotNone(expected)
                out = project_down(
                    clamped_relu2_fast(h, 16.0), ids, c, d, offsets, segments
                )
                np.testing.assert_array_equal(
                    np.asarray(out.view(mx.uint16)),
                    np.asarray(expected.view(mx.uint16)),
                )
