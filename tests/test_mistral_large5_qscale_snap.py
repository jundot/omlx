# SPDX-License-Identifier: Apache-2.0
"""Pure-numpy tests for the Mistral Large 5 qscale snap.

Run from the repository root with the system interpreter, no MLX required:

    python3 tests/test_mistral_large5_qscale_snap.py
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from omlx.patches.mistral_large5.qscale_snap import snap_qscaled_bf16  # noqa: E402

_E4M3_MAX_CODE = 126  # 0x7e = 448.0; 0x7f is NaN in E4M3FN.


def _f32_from_bits(bits):
    return np.array([bits], dtype=np.uint32).view(np.float32)[0]


def _bf16_bits(values):
    """Round float32 values to BF16 bits (round-to-nearest-even)."""
    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    rounded = bits + 0x7FFF + ((bits >> 16) & 1)
    return (rounded >> 16).astype(np.uint16)


def _from_bf16_bits(bits):
    return (np.asarray(bits, dtype=np.uint32) << 16).view(np.float32)


def _e4m3_grid():
    """All finite E4M3FN values, indexed by code (sign included)."""
    grid = np.zeros(256, dtype=np.float32)
    for code in range(256):
        mag = code & 127
        if mag == 127:
            grid[code] = np.nan
            continue
        value = mag / 512.0 if mag < 8 else float(_f32_from_bits((mag + 960) << 20))
        grid[code] = -value if code & 128 else value
    return grid


_GRID = _e4m3_grid()


class QscaleSnapTest(unittest.TestCase):
    def test_off_grid_bf16_snaps_to_e4m3_grid_and_is_idempotent(self):
        rng = np.random.default_rng(1190)
        bits = rng.integers(0, 0x10000, size=32 * 16, dtype=np.uint32).astype(
            np.uint16
        )
        # Keep the sample finite; non-finite handling has its own test.
        bits = np.where((bits & 0x7F80) == 0x7F80, bits & 0x7F00, bits).astype(
            np.uint16
        )
        weight = _from_bf16_bits(bits)
        exponents = rng.integers(120, 132, size=16, dtype=np.uint8)
        scale = (exponents.astype(np.uint32) << 23).view(np.float32)

        snapped = snap_qscaled_bf16(weight, scale)
        self.assertEqual(snapped.dtype, np.float32)
        self.assertTrue(
            np.any(snapped.view(np.uint32) != weight.view(np.uint32)),
            "synthetic sample should contain off-grid BF16 values",
        )

        ratios = snapped.reshape(-1, 32) / scale.reshape(-1, 1)
        for ratio in ratios.ravel():
            self.assertTrue(
                np.any(_GRID == ratio),
                f"snapped ratio {ratio!r} is not on the E4M3 grid",
            )

        again = snap_qscaled_bf16(snapped, scale)
        np.testing.assert_array_equal(again.view(np.uint32), snapped.view(np.uint32))

    def test_u8_and_f32_scales_agree(self):
        rng = np.random.default_rng(7)
        bits = rng.integers(0, 0x10000, size=32 * 4, dtype=np.uint32).astype(
            np.uint16
        )
        bits = np.where((bits & 0x7F80) == 0x7F80, bits & 0x7F00, bits).astype(
            np.uint16
        )
        weight = _from_bf16_bits(bits)
        exponents = np.array([126, 127, 128, 129], dtype=np.uint8)
        f32_scale = (exponents.astype(np.uint32) << 23).view(np.float32)

        from_u8 = snap_qscaled_bf16(weight, exponents)
        from_f32 = snap_qscaled_bf16(weight, f32_scale)
        np.testing.assert_array_equal(
            from_u8.view(np.uint32), from_f32.view(np.uint32)
        )

    def test_non_finite_scale_raises(self):
        weight = np.zeros(32, dtype=np.float32)
        for scale in (
            np.array([0], dtype=np.uint8),
            np.array([255], dtype=np.uint8),
            np.array([0.0], dtype=np.float32),
            np.array([np.inf], dtype=np.float32),
            np.array([np.nan], dtype=np.float32),
            np.array([1.5], dtype=np.float32),
        ):
            with self.subTest(scale=scale), self.assertRaises(ValueError):
                snap_qscaled_bf16(weight, scale)

    def test_non_finite_weight_raises(self):
        scale = np.array([127], dtype=np.uint8)
        for bits in (0x7F80, 0xFF80, 0x7FC0):
            weight = _from_bf16_bits(np.full(32, bits, dtype=np.uint16))
            with self.subTest(bits=hex(bits)), self.assertRaises(ValueError):
                snap_qscaled_bf16(weight, scale)

    def test_subnormals_signed_zero_and_saturation(self):
        # Vectors from sushi's mistral5_mxfp8 test.
        tiny = np.zeros(32, dtype=np.uint16)
        tiny[1] = 0x8000  # -0.0
        tiny[2] = 0x0001  # 2^-133 -> code 4 at scale 2^-126
        tiny[3] = 0x0002  # 2^-132 -> code 8
        tiny[4] = 0x0040  # 2^-127 -> code 48
        out = snap_qscaled_bf16(_from_bf16_bits(tiny), np.array([1], dtype=np.uint8))
        scale = _f32_from_bits(1 << 23)
        expected = np.array(
            [0.0, -0.0, 4 / 512.0, 8 / 512.0, float(_f32_from_bits((48 + 960) << 20))],
            dtype=np.float32,
        ) * scale
        np.testing.assert_array_equal(out[:5].view(np.uint32), expected.view(np.uint32))

        # Magnitudes above 448 saturate to the largest finite E4M3 code.
        weight = _from_bf16_bits(np.array([0x7F7F, 0xFF7F], dtype=np.uint16))
        out = snap_qscaled_bf16(weight, np.array(127, dtype=np.uint8))
        np.testing.assert_array_equal(
            out, np.array([_GRID[_E4M3_MAX_CODE], _GRID[0x80 | _E4M3_MAX_CODE]])
        )

    def test_official_block_layout(self):
        # One scale per 32 columns, as in the released checkpoints.
        weight = _from_bf16_bits(
            np.array(
                [[0x3F80, 0x4000, 0x4040, 0x4080], [0x3F00, 0x3E80, 0x3E00, 0x3D80]],
                dtype=np.uint16,
            )
        )
        scale = np.array([[127], [128]], dtype=np.uint8)
        out = snap_qscaled_bf16(weight, scale)
        self.assertEqual(out.shape, weight.shape)
        np.testing.assert_array_equal(
            out.view(np.uint32), weight.view(np.uint32)
        )


if __name__ == "__main__":
    unittest.main()
