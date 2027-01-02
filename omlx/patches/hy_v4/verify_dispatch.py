# SPDX-License-Identifier: Apache-2.0
"""Short, batched Hy4 draft verification on Metal."""

from threading import local

import mlx.core as mx

from . import exact

_state = local()


def set_armed(flag: bool) -> None:
    _state.armed = flag


def armed() -> bool:
    """Whether a regular Lightning MTP target verify forward is active."""
    return getattr(_state, "armed", False) and not exact.armed()


def eligible(rows: int) -> bool:
    return 2 <= rows <= 8 and armed() and mx.default_device() == mx.gpu
