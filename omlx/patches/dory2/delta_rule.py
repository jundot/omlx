# SPDX-License-Identifier: Apache-2.0
"""Dory2.0's gated delta rule over a whole sequence, for a backward pass.

The recurrence decays its state, writes ``beta * k * e`` and reads it with q,
where ``e`` is v minus what k already reads. Without the state that is
``(I + n) e = v`` and ``y = r e``, with matrices over pairs of steps. Going
through them step by step on the GPU takes minutes per calibration batch.
"""

import mlx.core as mx
import mlx.nn as nn

_BLOCK = 64


@mx.compile
def _pair_weights(dots, row_age, age, beta, seen):
    """Dot products times the decay from a write to a read, 0 if not yet written."""
    decay = mx.exp(mx.minimum(row_age[..., None] - age[..., None, :], 0))
    return mx.where(seen, dots * decay * beta[..., None, :], 0)


def _inverse(n: mx.array) -> mx.array:
    """``(I + n)^-1`` for strictly lower triangular n of size ``_BLOCK``."""
    size = 1
    inverse = mx.ones((*n.shape[:-2], _BLOCK, 1, 1))
    while size < _BLOCK:
        pairs = _BLOCK // (2 * size)
        blocks = mx.unflatten(mx.unflatten(n, -1, (pairs, -1)), -3, (pairs, -1))
        blocks = mx.moveaxis(mx.diagonal(blocks, 0, -4, -2), -1, -3)
        first, second = inverse[..., ::2, :, :], inverse[..., 1::2, :, :]
        lower = -second @ (blocks[..., size:, :size] @ first)
        inverse = mx.concatenate(
            [
                mx.concatenate([first, mx.zeros_like(first)], axis=-1),
                mx.concatenate([lower, second], axis=-1),
            ],
            axis=-2,
        )
        size *= 2
    return inverse[..., 0, :, :]


def _solve(n: mx.array, inverses: mx.array, rhs: mx.array) -> mx.array:
    """``x`` with ``(I + n) x = rhs``, one diagonal block after the other."""
    solved = []
    for block, part in enumerate(mx.split(rhs, rhs.shape[-2] // _BLOCK, axis=-2)):
        start = block * _BLOCK
        if solved:
            row = n[..., start : start + _BLOCK, :start]
            part = part - row @ mx.concatenate(solved, axis=-2)
        solved.append(inverses[..., block, :, :] @ part)
    return mx.concatenate(solved, axis=-2)


def delta_rule(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    a: mx.array,
    b: mx.array,
    log_rates: mx.array,
    dt_bias: mx.array,
) -> mx.array:
    """What each query reads after its token's last write, from an empty state.

    Shapes are q (batch, tokens, key heads, dims), k (batch, steps, key heads,
    dims), v (batch, steps, value heads, dims) and a, b (batch, steps, value
    heads). Returns (batch, tokens, value heads, dims).
    """
    writes = k.shape[1] // q.shape[1]
    padding = -k.shape[1] % _BLOCK

    def by_head(x):
        """(batch, heads, steps, ...), padded with steps that write nothing."""
        x = mx.pad(
            x.astype(mx.float32), [(0, 0), (0, padding)] + [(0, 0)] * (x.ndim - 2)
        )
        return x.swapaxes(1, 2)

    k = by_head(k)
    key_heads, steps = k.shape[1:3]
    v, a, b = (mx.unflatten(by_head(x), 1, (key_heads, -1)) for x in (v, a, b))
    q = q.astype(mx.float32).swapaxes(1, 2)
    rates = mx.unflatten(mx.exp(log_rates.astype(mx.float32)), 0, (key_heads, -1))
    bias = mx.unflatten(dt_bias, 0, (key_heads, -1))
    age = mx.cumsum(-rates[..., None] * nn.softplus(a + bias[..., None]), axis=-1)
    beta = mx.sigmoid(b)

    order = mx.arange(steps)
    n = _pair_weights(
        (k @ k.swapaxes(-1, -2))[:, :, None], age, age, beta, order < order[:, None]
    )
    # The solve gets no gradient. One correction step puts it back, exactly.
    fixed = mx.stop_gradient(n)
    blocks = [
        fixed[..., i : i + _BLOCK, i : i + _BLOCK] for i in range(0, steps, _BLOCK)
    ]
    inverses = _inverse(mx.stack(blocks, axis=-3))
    e = mx.stop_gradient(_solve(fixed, inverses, v))
    e = e + _solve(fixed, inverses, v - e - n @ e)

    last = mx.arange(q.shape[2]) * writes + writes - 1
    r = _pair_weights(
        (q @ k.swapaxes(-1, -2))[:, :, None],
        age[..., last],
        age,
        beta,
        order <= last[:, None],
    )
    return mx.flatten(r @ e, 1, 2).swapaxes(1, 2)
