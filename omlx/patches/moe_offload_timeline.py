# SPDX-License-Identifier: Apache-2.0
"""Where an offloaded MoE layer's time goes, in order.

The per-request offload line reports totals (hits, misses, bytes), and a
stack sampler cannot resolve a decode layer that lasts a few milliseconds.
Neither shows whether the GPU sat idle while a read was outstanding, or
whether a read could have started earlier: both depend on the order of
events inside one layer.

``OMLX_MOE_OFFLOAD_TIMELINE=<path>`` records one span per step of the common
offload adapter and appends JSON lines to ``<path>`` when a request finishes:
``span``, ``layer``, ``count``, ``start_ns`` and ``end_ns``, on the
``time.perf_counter_ns`` timebase. ``layer`` is the position of the wrapped
layer in load order. ``count`` is the step's size: routes for ``layer`` and
``routing``, missing experts for ``ensure``, bytes for ``read``, tensors for
``install``, pending reads for ``keepalive``, routes for ``eval``, guesses still in flight
``prefetch`` (submitting the next layer's guesses) and ``guess_wait``
(waiting for the guesses a call routes to; ``guess_read`` is a guess's read).

MLX arrays are lazy, so ``layer`` covers building the layer's graph and
every wait inside it, not the GPU work that graph triggers later.

The same file also takes ``note`` lines: one JSON object per line with a
``note`` kind, ``layer``, ``t_ns`` and the kind's own fields. ``mem`` notes
sample MLX active memory, the MLX buffer pool and the process
``phys_footprint`` at a point inside a layer call; ``route`` notes record a
decode layer call's routes, misses, evictions and router look-ahead (see
``OffloadSwitchGLU._forward_overlap``).

Off unless the variable is set; each site then costs one module-level bool.
The counters belong to the process, so requests that run at the same time
share one file.
"""

from __future__ import annotations

import json
import os
import threading
import time

SPANS = (
    "layer", "routing", "ensure", "read", "install", "keepalive", "eval",
    "prefetch", "guess_read", "guess_wait", "predict", "dispatch", "guess_list",
)

PATH = os.environ.get("OMLX_MOE_OFFLOAD_TIMELINE") or None
ON = PATH is not None

# A 256-token decode at 48 layers with about three misses per layer stays
# under 150 thousand spans; the cap bounds a prefill that reads every expert.
_CAPACITY = 1 << 21
_lock = threading.Lock()
_events: list[tuple[str, int, int, int, int]] = []
_notes: list[dict] = []
_dropped = 0

now = time.perf_counter_ns


def record(span: str, layer: int, count: int, start_ns: int) -> None:
    """Close a span that began at ``start_ns``. IO workers call this concurrently."""
    global _dropped
    end_ns = now()
    with _lock:
        if len(_events) < _CAPACITY:
            _events.append((span, layer, count, start_ns, end_ns))
        else:
            _dropped += 1


def note(kind: str, layer: int, **fields) -> None:
    """Record a point-in-time ``kind`` note for ``layer``."""
    global _dropped
    fields.update(note=kind, layer=layer, t_ns=now())
    with _lock:
        if len(_notes) < _CAPACITY:
            _notes.append(fields)
        else:
            _dropped += 1


def sample_memory(where: str, layer: int) -> None:
    """Note MLX active and pooled bytes and the process footprint.

    The footprint is one ``proc_pid_rusage`` call (a few microseconds); the MLX
    counters are plain reads, so a sample does not wait for the GPU.
    """
    import mlx.core as mx

    from ..utils.proc_memory import get_phys_footprint

    note(
        "mem",
        layer,
        where=where,
        active=int(mx.get_active_memory()),
        pool=int(mx.get_cache_memory()),
        footprint=int(get_phys_footprint()),
    )


def json_line(span: str, layer: int, count: int, start_ns: int, end_ns: int) -> str:
    return (
        json.dumps(
            {
                "span": span,
                "layer": layer,
                "count": count,
                "start_ns": start_ns,
                "end_ns": end_ns,
            },
            separators=(",", ":"),
        )
        + "\n"
    )


def flush() -> str | None:
    """Append the recorded spans and notes to the file; return a one-line report."""
    global _events, _notes, _dropped
    if not ON:
        return None
    with _lock:
        events, _events = _events, []
        notes, _notes = _notes, []
        dropped, _dropped = _dropped, 0
    if not events and not notes:
        return None
    try:
        with open(PATH, "a", encoding="utf-8") as f:
            f.writelines(json_line(*event) for event in events)
            f.writelines(json.dumps(n, separators=(",", ":")) + "\n" for n in notes)
    except OSError as error:
        return f"could not write {PATH}: {error}"
    return f"{len(events)} spans, {len(notes)} notes, {dropped} dropped -> {PATH}"
