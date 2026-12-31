# SPDX-License-Identifier: Apache-2.0
"""Checks that this GPU accepts the threadgroup of a kernel."""

from __future__ import annotations

import logging

import mlx.core as mx

logger = logging.getLogger(__name__)
_LAUNCHES: dict = {}


def launches(key, build) -> bool:
    """Evaluate ``build()`` once per ``key``; False where its threadgroup is too large.

    The thread limit of a pipeline falls with the registers it uses, so it differs
    between GPU generations and between variants of one kernel.
    """
    accepted = _LAUNCHES.get(key)
    if accepted is None:
        try:
            mx.eval(build())
            accepted = True
        except ValueError as exc:
            if "threads per threadgroup" not in str(exc):
                raise
            logger.info("Kernel %s exceeds this GPU's threadgroup limit", key)
            accepted = False
        _LAUNCHES[key] = accepted
    return accepted
