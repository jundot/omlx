# SPDX-License-Identifier: Apache-2.0
"""Which steering pack each row of a forward runs with.

The scheduler records a pack per generator uid when it inserts a request
(``bind``). Code that runs a forward over known rows opens a scope that lists
them: a prefill chunk its request, decode and MTP steps their uids. A model
with writer hooks resolves the scope once per forward (``resolve``) and opens
a ``forward`` that its hooks read (``project``). Without a steered row no
forward is opened and every hook returns its input.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar

from .kernel import project as _project

_REGISTRY_MAX = 4096
# id(model) -> uid -> pack, oldest first; a model without steered rows has no entry.
_registry: dict[int, OrderedDict[int, object]] = {}
_registry_lock = threading.Lock()
_rows: ContextVar = ContextVar("omlx_steering_rows", default=None)
_forward: ContextVar = ContextVar("omlx_steering_forward", default=None)


class AmbiguousRowsError(RuntimeError):
    """A forward mixes packs but its rows cannot be matched to requests."""


def bind(model, uid, pack) -> None:
    if pack is None:
        release(model, uid)
        return
    with _registry_lock:
        rows = _registry.setdefault(id(model), OrderedDict())
        rows[int(uid)] = pack
        while len(rows) > _REGISTRY_MAX:
            rows.popitem(last=False)


def release(model, uid) -> None:
    with _registry_lock:
        rows = _registry.get(id(model))
        if rows is not None:
            rows.pop(int(uid), None)
            if not rows:
                del _registry[id(model)]


def release_model(model) -> None:
    with _registry_lock:
        _registry.pop(id(model), None)


def steered(model) -> bool:
    """Whether any request on ``model`` runs with a pack."""
    return id(model) in _registry


def packs_for(model, uids) -> tuple:
    with _registry_lock:
        rows = _registry.get(id(model)) or {}
        return tuple(rows.get(int(uid)) for uid in uids)


@contextmanager
def scope(packs):
    """Rows of the forwards run inside: one pack (or None) per row, in order."""
    token = _rows.set(tuple(packs))
    try:
        yield
    finally:
        _rows.reset(token)


@contextmanager
def uid_scope(model, uids):
    """Scope of the generator rows ``uids``; opens nothing while no row of ``model`` is steered."""
    if not steered(model):
        yield
        return
    with scope(packs_for(model, uids)):
        yield


def resolve(n: int, *, draft: bool = False):
    """Packs of the ``n`` rows of a forward, or None when no row is steered.

    One pack for every listed row applies to any row count. A mixed scope must
    list exactly ``n`` rows: the main model raises, a draft runs unsteered
    (drafts only change which tokens are proposed, never what is accepted).
    """
    rows = _rows.get()
    if not rows or all(p is None for p in rows):
        return None
    first = rows[0]
    if all(p is first for p in rows):
        return (first,) * n
    if len(rows) == n:
        return rows
    if draft:
        return None
    raise AmbiguousRowsError(
        f"a forward of {n} rows runs in a scope of {len(rows)} mixed rows"
    )


class _Forward:
    __slots__ = ("active",)

    def __init__(self, packs):
        self.active = packs


@contextmanager
def forward(packs):
    """Open the steered forward of ``packs`` (from ``resolve``); None opens nothing."""
    if packs is None:
        yield None
        return
    state = _Forward(tuple(packs))
    token = _forward.set(state)
    try:
        yield state
    finally:
        _forward.reset(token)


def set_active(packs) -> None:
    """Narrow the open forward to the rows a nested call runs."""
    _forward.get().active = tuple(packs)


def active():
    state = _forward.get()
    return None if state is None else state.active


def project(y, layer: int, writer: str):
    """A writer output ``y`` (``[rows, ..., D]``) of ``layer`` as the active rows write it."""
    state = _forward.get()
    if state is None:
        return y
    packs = state.active
    dirs = [None if p is None else p.direction(layer, writer) for p in packs]
    if all(d is None for d in dirs):
        return y
    alphas = [0.0 if d is None else p.alpha_for(layer) for p, d in zip(packs, dirs)]
    return _project(y, dirs, alphas)


def project_draft(y, packs, stage: int, writer: str):
    """A draft stage writer output for ``packs`` (from ``resolve(..., draft=True)``)."""
    if packs is None:
        return y
    dirs = [None if p is None else p.draft_direction(stage, writer) for p in packs]
    if all(d is None for d in dirs):
        return y
    alphas = [
        0.0 if d is None else p.alpha_for(p.num_layers + stage)
        for p, d in zip(packs, dirs)
    ]
    return _project(y, dirs, alphas)
