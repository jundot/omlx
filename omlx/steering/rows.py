# SPDX-License-Identifier: Apache-2.0
"""Which steering pack each row of a forward runs with.

A model with writer hooks keeps ``_omlx_steering_packs``, the pack of every steered
generator uid; the scheduler fills it when it inserts a request (``bind``).
Every function that runs a forward opens a scope that lists the packs of its
rows: a prefill chunk its request (``scope``), decode and MTP steps their uids
(``uid_scope``, ``batch_scope``). The model opens a ``forward`` over that scope,
and its writer hooks read it (``project``). Without a steered row every hook
returns its input.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

import mlx.core as mx

from .kernel import project as _project

# Packs of the rows the caller runs; None outside of any scope.
_scope: ContextVar[tuple | None] = ContextVar("omlx_steering_scope", default=None)
# Packs of the rows the open forward works on; None while no row is steered.
_active: ContextVar[tuple | None] = ContextVar("omlx_steering_active", default=None)


class SteeringScopeError(RuntimeError):
    """The packs of a forward's rows are unknown, so it could run a request unsteered."""


def _bound(model) -> dict | None:
    """uid -> pack of the text model behind ``model``, or None for a model without hooks."""
    text = getattr(model, "_language_model", None) or model
    return getattr(text, "_omlx_steering_packs", None)


def bind(model, uid, pack) -> None:
    """Record the pack that generator row ``uid`` of ``model`` runs with."""
    bound = _bound(model)
    if pack is not None:
        bound[uid] = pack
    elif bound:
        bound.pop(uid, None)


def release(model, uid) -> None:
    bind(model, uid, None)


def release_model(model) -> None:
    bound = _bound(model)
    if bound:
        bound.clear()


@contextmanager
def scope(packs):
    """Rows of the forwards run inside: one pack (or None) per row, in order."""
    token = _scope.set(tuple(packs))
    try:
        yield
    finally:
        _scope.reset(token)


def uid_scope(model, uids):
    """``scope`` of the generator rows ``uids``."""
    bound = _bound(model)
    return scope([bound.get(uid) for uid in uids] if bound else ())


def batch_scope(batch):
    """``scope`` of every row of a generation batch."""
    return uid_scope(batch.model, batch.uids) if _bound(batch.model) else scope(())


def scoped_packs(n: int):
    """Packs of the ``n`` rows of a forward in the open scope, or None if none is steered.

    One pack for every row of the scope applies to any number of rows.
    """
    packs = _scope.get()
    if not packs or not any(packs):
        return None
    if len(packs) == n:
        return packs
    if all(pack is packs[0] for pack in packs):
        return (packs[0],) * n
    raise SteeringScopeError(f"a forward of {n} rows in a scope of {len(packs)}")


@contextmanager
def forward(model, n: int):
    """Steer the forward of ``n`` rows run inside; a nested one keeps the outer rows."""
    if _scope.get() is None and model._omlx_steering_packs:
        raise SteeringScopeError(
            "a forward outside of any scope while requests are steered"
        )
    packs = scoped_packs(n) if _active.get() is None else None
    if packs is None:
        yield
        return
    token = _active.set(packs)
    try:
        yield
    finally:
        _active.reset(token)


def active():
    """Packs of the rows the open forward works on, or None."""
    return _active.get()


def narrow(packs, start: int, end: int) -> None:
    """Work on rows ``start`` to ``end`` of ``packs`` (from ``active``) from here on."""
    if packs is not None:
        _active.set(packs[start:end])


def project(y, layer: int, writer: str):
    """The output ``y`` (``[rows, ..., D]``) of a writer of ``layer`` as the active rows write it."""
    packs = _active.get()
    if packs is None:
        return y
    return _project(y, [pack and pack.step(layer, writer) for pack in packs])


def project_draft(y, packs, stage: int, writer: str):
    """The output ``y`` of a writer of draft stage ``stage`` for ``packs`` (from ``scoped_packs``)."""
    if packs is None:
        return y
    return _project(y, [pack and pack.draft_step(stage, writer) for pack in packs])


class Steer:
    """``steer(x, writer)`` for the fused kernels of one layer or draft stage."""

    def __init__(self, packs, project):
        self._packs, self._project = packs, project
        self.mixed = not all(packs)

    def __call__(self, x, writer):
        return self._project(x, writer)

    def keep_stock(self, steered, stock):
        """The ``steered`` arrays with the rows of stock requests taken from ``stock``."""
        per_request = steered[0].shape[0] // len(self._packs)
        rows = mx.array([pack is None for pack in self._packs for _ in range(per_request)])
        return [mx.where(rows[:, None], b, a) for a, b in zip(steered, stock)]
