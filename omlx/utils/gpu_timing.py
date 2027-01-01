# SPDX-License-Identifier: Apache-2.0
"""One-time timing of two ways to compute the same array on the running GPU."""

from __future__ import annotations

import logging
import time

import mlx.core as mx

logger = logging.getLogger(__name__)

_FASTER: dict = {}
_FASTER_MARGIN = 0.9
_FASTER_ROUNDS = 3


def faster_on_this_gpu(
    key, candidate, stock, margin: float = _FASTER_MARGIN, rounds: int = _FASTER_ROUNDS
) -> bool:
    """Whether ``candidate()`` takes under ``margin`` of ``stock()`` on the running GPU.

    Both are lazy arrays of the same shape. Timed once per ``key``, on the
    caller's own inputs, as the fastest of ``rounds`` runs each, taken in
    turns so both see the same GPU state; later calls return the verdict.
    A side that builds ``None`` cannot run here and loses without a timing.
    """
    verdict = _FASTER.get(key)
    if verdict is None:
        builds = (candidate, stock)
        fastest = [float("inf"), float("inf")]
        first = candidate(), stock()
        if first[0] is None or first[1] is None:
            verdict = _FASTER[key] = first[0] is not None
            return verdict
        mx.eval(*first)
        for _ in range(rounds):
            for index, build in enumerate(builds):
                array = build()
                mx.synchronize()
                started = time.perf_counter()
                mx.eval(array)
                mx.synchronize()
                fastest[index] = min(fastest[index], time.perf_counter() - started)
        verdict = _FASTER[key] = fastest[0] < margin * fastest[1]
        logger.debug(
            "GPU kernel timing %s: candidate=%.3f ms stock=%.3f ms",
            key,
            fastest[0] * 1000,
            fastest[1] * 1000,
        )
    return verdict
