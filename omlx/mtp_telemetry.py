# SPDX-License-Identifier: Apache-2.0
"""Detached live MTP counters. No MLX imports, coercion or eligibility queries."""
import math
import sys
import time
import weakref
from collections import deque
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
_PROCESSOR_FIELDS = ("_budget", "_thinking_tokens", "_in_thinking", "_forcing", "_done", "_waiting_utf8")


def _attributes(value):
    # Read stored fields only: Request.max_tokens and other properties are not called.
    try:
        values = object.__getattribute__(value, "__dict__")
    except (AttributeError, TypeError):
        return {}
    return values if type(values) is dict else {}


def _request_processors(request, generation):
    values, rows = _attributes(request), _attributes(generation)
    uid, uids, processors = values.get("batch_uid"), rows.get("uids"), rows.get("logits_processors")
    if (type(uid) is int and type(uids) in (list, tuple)
            and all(type(value) is int for value in uids)):
        matches = [i for i, value in enumerate(uids) if value == uid]
        if matches:
            if (len(matches) != 1 or type(processors) not in (list, tuple)
                    or len(processors) != len(uids)):
                return "unavailable", None
            row = processors[matches[0]]
            return ("attached", row) if type(row) in (list, tuple) else ("unavailable", None)
    saved = values.get("requeue_row_state")
    if type(saved) is tuple and len(saved) == 3 and type(saved[1]) in (list, tuple):
        return "saved_requeue", saved[1]
    if uid is None and saved is None:
        return "not_attached", None
    return "unavailable", None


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
        self._controls_previous = []
        self._controls_epoch = 0

    def snapshot_scheduler(self, scheduler):
        generator = getattr(scheduler, "batch_generator", None)
        generation = getattr(generator, "_generation_batch", None)
        snapshot = self.snapshot_generation(generation)
        controls = self._snapshot_request_controls(scheduler, generation)
        if controls is None:
            return snapshot
        if snapshot is None:
            snapshot = {"sample_monotonic_seconds": time.monotonic(),
                "process_epoch": _PROCESS_EPOCH, "observer_epoch": self._observer_epoch,
                "scope": "resolved_request_controls_without_live_mtp_segments"}
        snapshot["request_controls"] = controls
        return snapshot

    def _snapshot_request_controls(self, scheduler, generation):
        values = _attributes(scheduler)
        if not any(key in values for key in ("running", "prefilling", "waiting")):
            return None
        running, prefilling, waiting = (values.get(key) for key in ("running", "prefilling", "waiting"))
        containers = (deque, list, tuple)
        active = (list(running.values()) + list(prefilling)
            if type(running) is dict and type(prefilling) in containers else None)
        waiting = list(waiting) if type(waiting) in containers else None
        module = sys.modules.get("omlx.api.thinking")
        budget_type = _attributes(module).get("ThinkingBudgetProcessor")
        budget_type = budget_type if isinstance(budget_type, type) else None
        observed, retained = [], []
        continuity = self._continuity and active is not None and waiting is not None
        changed = False

        def group(requests, is_waiting):
            nonlocal continuity, changed
            if requests is None:
                return {"available": False}
            unique = []
            for request in requests:
                if not any(request is other for other in unique):
                    unique.append(request)
            sampling, states = {}, {}
            attachments = dict.fromkeys(("attached", "saved_requeue", "no_budget_processor",
                "not_attached_waiting", "unavailable"), 0)
            unavailable_sampling = unavailable_states = 0
            for request in unique:
                params = _attributes(_attributes(request).get("sampling_params"))
                budget, limit = params.get("thinking_budget"), params.get("max_tokens")
                if ("thinking_budget" in params and (budget is None or type(budget) is int and budget >= 0)
                        and type(limit) is int and limit >= 0):
                    key = (budget, limit)
                    sampling[key] = sampling.get(key, 0) + 1
                else:
                    unavailable_sampling += 1
                location, processors = _request_processors(request, generation)
                if processors is None:
                    category = "not_attached_waiting" if is_waiting and location == "not_attached" else "unavailable"
                    attachments[category] += 1
                    if category == "unavailable":
                        continuity = False
                    continue
                if not processors:
                    attachments["no_budget_processor"] += 1
                    continue
                if budget_type is None:
                    attachments["unavailable"] += 1
                    continuity = False
                    continue
                actual = [processor for processor in processors if type(processor) is budget_type]
                attachments[location if actual else "no_budget_processor"] += 1
                for processor in actual:
                    if any(processor is other for other in observed):
                        continue
                    observed.append(processor)
                    fields = _attributes(processor)
                    state = tuple(fields.get(key) for key in _PROCESSOR_FIELDS)
                    if not (all(type(v) is int and v >= 0 for v in state[:2])
                            and all(type(v) is bool for v in state[2:])):
                        unavailable_states += 1
                        continuity = False
                        continue
                    states[state] = states.get(state, 0) + 1
                    old = next((old for ref, old in self._controls_previous if ref() is processor), None)
                    if (old is None or state[0] != old[0] or state[1] < old[1]
                            or state[2] and (not old[2] or old[4] and not state[4])):
                        changed = True
                    try:
                        retained.append((weakref.ref(processor), state))
                    except TypeError:
                        continuity = False
            return {"available": True, "request_count": len(unique),
                "resolved_sampling": [{"thinking_budget": b, "max_tokens": m, "count": count}
                    for (b, m), count in sorted(sampling.items(), key=lambda item:
                        (item[0][0] is not None, item[0][0] or 0, item[0][1]))],
                "unavailable_sampling_count": unavailable_sampling,
                "processor_requests": attachments,
                "processor_states": [dict(zip(("budget", "thinking_tokens", "in_thinking",
                    "forcing", "done", "waiting_utf8"), state), count=count)
                    for state, count in sorted(states.items())],
                "unavailable_processor_states": unavailable_states}

        active_snapshot, waiting_snapshot = group(active, False), group(waiting, True)
        if changed or len(retained) != len(self._controls_previous):
            self._controls_epoch += 1
        self._controls_previous = retained
        return {"active": active_snapshot, "waiting": waiting_snapshot,
            "processor_set_epoch": self._controls_epoch,
            "processor_epoch_continuity_available": continuity,
            "thinking_activation": "unavailable_not_retained",
            "scope": "current_resolved_sampling_and_observed_processors_not_defaults_or_lifetime_totals"}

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
