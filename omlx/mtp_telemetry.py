# SPDX-License-Identifier: Apache-2.0
"""Detached live MTP counters. No MLX imports, coercion or eligibility queries."""
import math
import time
import weakref
from itertools import count

_COUNTS = ("cycles", "accepts", "rejects", "init_emits", "draft_emits",
    "bonus_emits", "verify_emits", "zero_cycles", "copy_cycles", "copy_drafted", "copy_accepted")
_TIMES = ("backbone_ms", "mtp_head_ms", "sample_ms", "cache_ops_ms")
_VECTORS = ("depth_drafted", "depth_accepted")
_POLICY = ("cur", "max_depth", "depth_limit", "remaining", "decisions", "standard_warmup",
    "losing", "clear_losing", "cooldown", "elapsed_ms", "last_probe_ms", "fixed")
_OBSERVERS = weakref.WeakKeyDictionary()
_PROCESS_EPOCH = time.monotonic_ns()
_OBSERVER_EPOCHS = count(1)


def observer_for(core):
    """Called on the event loop; observer contents are owned by this core's executor."""
    try:
        observer = _OBSERVERS.get(core)
        if observer is None:
            observer = MTPObserver()
            _OBSERVERS[core] = observer
        return observer
    except TypeError:
        # An unknown non-weak-referenceable core cannot promise epoch continuity.
        return MTPObserver(continuity=False)


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _counters(stats):
    # Never vars(state)/asdict(state): those recursively include caches and arrays.
    values = vars(stats) if hasattr(stats, "__dict__") else {}
    result = {k: values[k] for k in _COUNTS if type(values.get(k)) is int and values[k] >= 0}
    result.update({k: values[k] for k in _TIMES if _finite(values.get(k))})
    for key in _VECTORS:
        value = values.get(key)
        if type(value) in (list, tuple) and all(type(v) is int and v >= 0 for v in value):
            result[key] = list(value)
    return result


def _decreased(current, previous):
    for key, old in previous.items():
        new = current.get(key)
        if new is None:
            return True
        if type(old) is list:
            if len(new) < len(old) or any(a < b for a, b in zip(new, old)):
                return True
        elif new < old:
            return True
    return False


class MTPObserver:
    """Epochs describe observed active counter segments, never lifetime totals.

    Snapshots may miss segments that begin/end between polls. Identity is private,
    weakly held and never emitted. Counter replacement or decrease starts a new
    segment; no deltas are accumulated across those boundaries.
    """
    def __init__(self, continuity=True):
        self._observer_epoch = next(_OBSERVER_EPOCHS)
        self._previous = []
        self._next_epoch = 0
        self._aggregate_epoch = 0
        self._signature = ()
        self._continuity = continuity

    def snapshot_scheduler(self, scheduler):
        generator = getattr(scheduler, "batch_generator", None)
        generation = getattr(generator, "_generation_batch", None)
        return self.snapshot_generation(generation)

    def snapshot_generation(self, generation):
        if generation is None:
            self._previous = []
            return None
        batch = getattr(generation, "_omlx_mtp_batch_state", None)
        states = getattr(batch, "states", None)
        states = list(states.values()) if type(states) is dict else []
        if not states:
            single = getattr(generation, "_omlx_mtp_state", None)
            states = [single] if single is not None else []
        policy = getattr(generation, "_omlx_mtp_batch_policy", None)
        if not states and policy is None:
            self._previous = []
            return None
        segments, retained, seen = [], [], []
        continuity = self._continuity
        for state in states:
            stats = getattr(state, "stats", None)
            if stats is None or any(stats is other for other in seen):
                continue
            seen.append(stats)
            counters = _counters(stats)
            epoch = None
            for ref, old, old_epoch in self._previous:
                if ref() is stats and not _decreased(counters, old):
                    epoch = old_epoch
                    break
            if epoch is None:
                self._next_epoch += 1
                epoch = self._next_epoch
            try:
                retained.append((weakref.ref(stats), counters, epoch))
            except TypeError:
                continuity = False
            # Separate copies prevent API consumers from mutating observer history.
            detached = {k: list(v) if type(v) is list else v for k, v in counters.items()}
            segments.append({"epoch": epoch, "counters": detached})
        self._previous = retained
        signature = tuple(sorted(s["epoch"] for s in segments))
        if signature != self._signature:
            self._aggregate_epoch += 1
            self._signature = signature
        common = set.intersection(*(set(s["counters"]) for s in segments)) if segments else set()
        aggregate = {}
        for key in common:
            values = [s["counters"][key] for s in segments]
            if key in _VECTORS:
                aggregate[key] = [sum(v[i] if i < len(v) else 0 for v in values) for i in range(max(map(len, values)))]
            else:
                aggregate[key] = sum(values)
        values = vars(policy) if policy is not None and hasattr(policy, "__dict__") else {}
        gauges = {k: values[k] for k in _POLICY if _finite(values.get(k)) or type(values.get(k)) is bool}
        return {"sample_monotonic_seconds": time.monotonic(), "process_epoch": _PROCESS_EPOCH,
            "observer_epoch": self._observer_epoch, "aggregate_epoch": self._aggregate_epoch,
            "epoch_continuity_available": continuity, "active_segment_count": len(segments),
            "segments": segments, "active_segment_sum": aggregate, "policy": gauges or None,
            "scope": "observed_active_segments_only_not_request_or_engine_lifetime_totals",
            "timing_scope": "existing_recorded_phase_accounting_not_profiler_gpu_durations"}
