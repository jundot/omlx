# SPDX-License-Identifier: Apache-2.0
"""Snap Mistral Large 5 qscaled BF16 weights to their FP8 E4M3 grid.

The release stores the dense trunk as BF16 plus a block-32 ``.qscale_weight``
(UE8M0 uint8 or F32 power-of-two).  The official serving stack does not serve
the stored BF16 bits: it serves ``decode_e4m3(quantize(w / scale)) * scale``.
This module ports that rounding so oQ quantizes the same values the official
stack serves.

The math follows beamivalice/sushi#1190 (DarkJoney), which moved the raw
loader's MXFP8 rounding into a shared helper.  The E4M3 conversion is
round-to-nearest-even with saturation at +/-448; UE8M0 scales are 2**(code-127).
"""

import numpy as np

_E4M3_MAX_CODE = 126  # 0x7e = 448.0; 0x7f is NaN in E4M3FN.
_CLZ8 = np.array([8 - i.bit_length() for i in range(128)], dtype=np.uint32)


def _block_shapes(scale_shape, weight_shape):
    """Return (weight reshape, scale reshape) for a block scale."""
    if tuple(scale_shape) == tuple(weight_shape):
        return weight_shape, weight_shape
    if len(scale_shape) == 0:
        return (1, int(np.prod(weight_shape))), (1, 1)
    if len(scale_shape) == 1:
        if scale_shape[0] * 32 != int(np.prod(weight_shape)):
            raise ValueError("1-D qscale must have one entry per 32 weights")
        return (scale_shape[0], 32), (scale_shape[0], 1)
    if len(weight_shape) != 2 or len(scale_shape) != 2:
        raise ValueError(
            f"unsupported qscale shape {scale_shape} for weight {weight_shape}"
        )
    m, n = scale_shape
    rows, cols = weight_shape
    if rows % m or cols % n:
        raise ValueError(
            f"qscale shape {scale_shape} does not tile weight {weight_shape}"
        )
    return (m, rows // m, n, cols // n), (m, 1, n, 1)


def snap_qscaled_bf16(weight, scale, *, xp=np):
    """Snap a BF16 ``weight`` to the E4M3 grid defined by its block ``scale``.

    ``scale`` is a block-32 UE8M0 (``uint8``) or F32 power-of-two tensor,
    shaped like the release checkpoint (one scale per 32 columns for a 2-D
    weight).  Returns float32 values
    ``decode_e4m3(quantize(weight / scale)) * scale``.

    Raises ValueError for non-finite weights or scales, and for F32 scales
    that are not positive normal powers of two.
    """
    w = weight.astype(xp.float32)
    shape = w.shape

    if scale.dtype == xp.uint8:
        s_code = scale.astype(xp.uint32)
        s_val = (s_code << 23).view(xp.float32)
    else:
        s_val = scale.astype(xp.float32)
        s_bits = s_val.view(xp.uint32)
        s_code = (s_bits >> 23) & 0xFF
        bad = ((s_bits & 0x807FFFFF) != 0) | (s_code == 0) | (s_code == 255)
        if bool(xp.any(bad)):
            raise ValueError("qscale must be a positive normal power of two")
    if bool(xp.any((s_code == 0) | (s_code == 255))):
        raise ValueError("non-finite qscale")

    w_shape, s_shape = _block_shapes(tuple(scale.shape), tuple(shape))
    w = w.reshape(w_shape)
    bf = (w.view(xp.uint32) >> 16).astype(xp.uint32)
    sign = (bf >> 8) & 0x80
    mag = bf & 0x7FFF
    exponent = (mag >> 7) & 0xFF
    if bool(xp.any(exponent == 255)):
        raise ValueError("non-finite source weight")

    s = s_code.reshape(s_shape).astype(xp.int32)
    s_val = s_val.reshape(s_shape)

    # BF16 and E8M0 share the exponent bias.  Normalize BF16 subnormals and
    # shift the significand directly so there is a single nearest-even
    # rounding, including across the E4M3 normal/subnormal boundary.
    power = exponent.astype(xp.int32) - s
    mantissa = (mag & 127) | 128
    subnormal = exponent == 0
    m7 = mag & 127
    leading_zeros = xp.array(_CLZ8)[m7.astype(xp.int32)].astype(xp.int32)
    power = xp.where(subnormal, 1 - leading_zeros - s, power)
    mantissa = xp.where(subnormal, m7 << leading_zeros.astype(xp.uint32), mantissa)

    shift = xp.clip(-power - 2, 4, 9).astype(xp.uint32)
    half = xp.array(1, dtype=xp.uint32) << (shift - 1)
    rounded = (mantissa + half - 1 + ((mantissa >> shift) & 1)) >> shift
    base = (xp.maximum(power + 6, 0) * 8).astype(xp.uint32)
    code = sign | xp.minimum(base + rounded, _E4M3_MAX_CODE)
    code = xp.where(mag == 0, sign, code)

    mag_code = code & 127
    normal = ((mag_code + 960) << 20).view(xp.float32)
    value = xp.where(mag_code < 8, mag_code.astype(xp.float32) / 512.0, normal)
    value = xp.where((code & 128) != 0, -value, value)
    return (value * s_val).reshape(shape).astype(xp.float32)
