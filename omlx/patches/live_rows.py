# SPDX-License-Identifier: Apache-2.0
"""Verify windows whose live row count is chosen on the GPU.

A verify forward is built for a fixed number of rows before the host knows how
many of them are worth computing. Inside ``window`` the kernels made by
``kernel`` take the lazy count as one more input and leave the rows at or past
it unwritten, so the count never has to reach the host before the forward is
queued. A live row's values do not depend on the count.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager

import mlx.core as mx

_COUNT_INPUT = "live_row_count"

_STATE = threading.local()


def _current() -> tuple | None:
    return getattr(_STATE, "window", None)


@contextmanager
def window(count: mx.array, rows: int):
    """Run the block with ``count`` (lazy, shape (1,)) live rows of ``rows``."""
    previous = _current()
    _STATE.window = (count.astype(mx.uint32), int(rows))
    try:
        yield
    finally:
        _STATE.window = previous


def active(rows: int) -> bool:
    """Whether a launch of ``rows`` rows runs inside a live window of that size."""
    current = _current()
    return current is not None and current[1] == rows


def settle(rows: int | None) -> None:
    """Record the live row count of the window the host just read, or clear it."""
    _STATE.settled = None if rows is None else int(rows)


def settled() -> int | None:
    """Live row count of the last window the host read."""
    return getattr(_STATE, "settled", None)


@contextmanager
def paused():
    """Run the block outside any live window, for a kernel's own self-check."""
    previous = _current()
    _STATE.window = None
    try:
        yield
    finally:
        _STATE.window = previous


def grid_rows(axis: int):
    """``rows`` for a kernel whose grid axis ``axis`` counts rows."""
    return lambda launch: launch["grid"][axis]


def template_rows(key: str):
    """``rows`` for a kernel whose template value ``key`` is the row count."""

    def rows(launch):
        for name, value in launch["template"]:
            if name == key:
                return value
        return None

    return rows


class _LiveKernel:
    __slots__ = ("_plain", "_live", "_rows", "_make")

    def __init__(self, plain, make, rows):
        self._plain = plain
        self._make = make
        self._live = None
        self._rows = rows

    def __call__(self, *args, **launch):
        current = _current()
        if current is None or args or self._rows(launch) != current[1]:
            return self._plain(*args, **launch)
        if self._live is None:
            self._live = self._make()
        launch["inputs"] = [*launch["inputs"], current[0]]
        return self._live(**launch)


def kernel(
    *,
    name: str,
    input_names: list[str],
    output_names: list[str],
    source: str,
    rows,
    row: str | None = None,
    live_source: str | None = None,
    **options,
):
    """``mx.fast.metal_kernel`` that stops at the live rows inside ``window``.

    ``rows(launch)`` gives the row count of a launch from its keyword
    arguments. ``row`` is a Metal expression for the first row a threadgroup
    computes: threadgroups whose first row is not live return at once.
    ``live_source`` replaces that with a whole source that reads
    ``live_row_count[0]`` itself.
    """
    plain = mx.fast.metal_kernel(
        name=name,
        input_names=input_names,
        output_names=output_names,
        source=source,
        **options,
    )
    if live_source is None:
        live_source = (
            f"\n    if (({row}) >= int({_COUNT_INPUT}[0])) {{ return; }}\n" + source
        )

    def make():
        return mx.fast.metal_kernel(
            name=name + "_live",
            input_names=[*input_names, _COUNT_INPUT],
            output_names=output_names,
            source=live_source,
            **options,
        )

    return _LiveKernel(plain, make, rows)
