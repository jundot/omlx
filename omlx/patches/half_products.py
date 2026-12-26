# SPDX-License-Identifier: Apache-2.0
"""Run the quantized products of a bf16 prompt on fp16 operands.

Apple GPUs before the M3 emulate bf16, which slows MLX's quantized matmuls by
about a third against fp16 activations. Inside ``scope`` a bf16 product takes
its activations divided by 16 as fp16, along with the scales and biases, and
the result goes back to bf16.
"""

from __future__ import annotations

import functools
from contextlib import contextmanager
from contextvars import ContextVar

import mlx.core as mx

from omlx.patches import prompt_tiles
from omlx.utils.hardware import get_apple_gpu_generation

_MIN_ROWS = 64
_MIN_OUTPUTS = 512
_RANGE = 16
_NATIVE_BF16_GENERATION = 15
_ACTIVE: ContextVar[bool] = ContextVar("omlx_half_products", default=False)


@mx.compile
def _to_half(x):
    return (x * (1 / _RANGE)).astype(mx.float16)


@mx.compile
def _from_half(x):
    return x.astype(mx.bfloat16) * _RANGE


def _narrow(x, w, scales, biases, transpose=True, mode="affine", **layout):
    if not transpose or mode != "affine" or layout.keys() != {"bits", "group_size"}:
        return None
    return prompt_tiles.narrow_product(x, w, scales, biases, **layout)


def _on_half_operands(product):
    @functools.wraps(product)
    def call(x, w, scales=None, biases=None, *args, **kwargs):
        if not (
            _ACTIVE.get()
            and isinstance(biases, mx.array)
            and x.dtype == scales.dtype == biases.dtype == mx.bfloat16
        ):
            return product(x, w, scales, biases, *args, **kwargs)
        if w.ndim == 2 and not args:
            out = _narrow(x, w, scales, biases, **kwargs)
            if out is not None:
                return out
        if w.shape[-2] < _MIN_OUTPUTS:
            return product(x, w, scales, biases, *args, **kwargs)
        out = product(
            _to_half(x),
            w,
            scales.astype(mx.float16),
            biases.astype(mx.float16),
            *args,
            **kwargs,
        )
        return _from_half(out)

    call._omlx_half_operands = True
    return call


def _install() -> None:
    for name in ("quantized_matmul", "gather_qmm"):
        product = getattr(mx, name)
        if not hasattr(product, "_omlx_half_operands"):
            setattr(mx, name, _on_half_operands(product))


@contextmanager
def scope(rows: int):
    """Products built inside run on fp16 operands where bf16 is emulated and
    the forward is ``rows`` >= 64 tokens long."""
    if rows < _MIN_ROWS or not 0 < get_apple_gpu_generation() < _NATIVE_BF16_GENERATION:
        yield
        return
    _install()
    token = _ACTIVE.set(True)
    try:
        yield
    finally:
        _ACTIVE.reset(token)
