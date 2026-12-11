# SPDX-License-Identifier: Apache-2.0
"""Tests for the MoE offload timeline (omlx/patches/moe_offload_timeline.py)."""

import json
import time

import numpy as np
import pytest

from omlx.patches import moe_offload_timeline as timeline

try:
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.models.switch_layers import SwitchGLU

    HAS_MLX = True
except ImportError:
    HAS_MLX = False

needs_mlx = pytest.mark.skipif(not HAS_MLX, reason="MLX not available")

E, D, INTER, K, GROUP = 32, 64, 32, 2, 32
FIELDS = {"span", "layer", "count", "start_ns", "end_ns"}


@pytest.fixture
def recording(tmp_path, monkeypatch):
    """Turn the timeline on for one test, writing to a temporary file."""
    path = tmp_path / "timeline.jsonl"
    monkeypatch.setattr(timeline, "ON", True)
    monkeypatch.setattr(timeline, "PATH", str(path))
    monkeypatch.setattr(timeline, "_events", [])
    monkeypatch.setattr(timeline, "_notes", [])
    monkeypatch.setattr(timeline, "_dropped", 0)
    return path


def _lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def _spans(path):
    return [line for line in _lines(path) if "span" in line]


def _notes(path, kind):
    return [line for line in _lines(path) if line.get("note") == kind]


class TestFormat:
    def test_every_span_writes_the_fields_the_analysis_reads(self):
        """The field names are a file format: analysis tools read them."""
        for span in timeline.SPANS:
            line = timeline.json_line(span, 47, 3, 10, 25)
            assert line.endswith("}\n")
            assert json.loads(line) == {
                "span": span,
                "layer": 47,
                "count": 3,
                "start_ns": 10,
                "end_ns": 25,
            }

    def test_off_records_nothing_and_writes_no_file(self, tmp_path, monkeypatch):
        path = tmp_path / "timeline.jsonl"
        monkeypatch.setattr(timeline, "ON", False)
        monkeypatch.setattr(timeline, "PATH", str(path))
        assert timeline.flush() is None
        assert not path.exists()

    def test_flush_appends_and_reports_each_batch_once(self, recording):
        timeline.record("read", 3, 4096, timeline.now())
        assert timeline.flush() == f"1 spans, 0 notes, 0 dropped -> {recording}"
        assert timeline.flush() is None  # nothing new: no second report
        timeline.record("ensure", 3, 1, timeline.now())
        timeline.flush()
        assert [s["span"] for s in _spans(recording)] == ["read", "ensure"]

    def test_spans_past_the_capacity_are_counted_not_stored(
        self, recording, monkeypatch
    ):
        monkeypatch.setattr(timeline, "_CAPACITY", 2)
        for _ in range(5):
            timeline.record("read", 0, 1, timeline.now())
        assert timeline.flush() == f"2 spans, 0 notes, 3 dropped -> {recording}"

    def test_notes_carry_their_kind_layer_and_time(self, recording):
        before = timeline.now()
        timeline.note("route", 5, routes=[1, 2])
        assert timeline.flush() == f"0 spans, 1 notes, 0 dropped -> {recording}"
        (note,) = _lines(recording)
        assert note.pop("t_ns") >= before
        assert note == {"note": "route", "layer": 5, "routes": [1, 2]}

    def test_unwritable_path_is_reported_not_raised(self, recording, monkeypatch):
        monkeypatch.setattr(timeline, "PATH", str(recording.parent / "missing" / "t"))
        timeline.record("read", 0, 1, timeline.now())
        assert timeline.flush().startswith("could not write ")


def _wrapped(tmp_path, n_layers=2, routers=False):
    """Wrapped layers of a tiny MoE; ``routers`` gives each block a ``gate``
    and ``top_k`` beside its experts, the Qwen MoE block layout."""
    from omlx.patches.moe_expert_offload import apply_moe_expert_offload

    class _Experts(nn.Module):
        def __init__(self, glu):
            super().__init__()
            self.switch_glu = glu
            if routers:
                self.gate = nn.Linear(D, E, bias=False)
                self.top_k = K

    class _Layer(nn.Module):
        def __init__(self, glu):
            super().__init__()
            self.experts = _Experts(glu)

    class _MiniMoE(nn.Module):
        def __init__(self, glus):
            super().__init__()
            self.layers = [_Layer(g) for g in glus]

    glus, tensors = [], {}
    for i in range(n_layers):
        mx.random.seed(i)
        glu = SwitchGLU(D, INTER, E)
        nn.quantize(glu, group_size=GROUP, bits=4)
        glus.append(glu)
        for proj in ("gate_proj", "up_proj", "down_proj"):
            lin = getattr(glu, proj)
            for field in ("weight", "scales", "biases"):
                if lin.get(field) is not None:
                    name = f"layers.{i}.experts.switch_glu.{proj}.{field}"
                    tensors[name] = lin[field]
    mx.save_safetensors(str(tmp_path / "model.safetensors"), tensors)
    model = _MiniMoE(glus)
    assert apply_moe_expert_offload(model, tmp_path, 0.25) == n_layers
    if routers:
        return model
    return [layer.experts.switch_glu for layer in model.layers]


@needs_mlx
class TestOffloadSpans:
    def test_decode_step_records_its_steps_in_order(self, tmp_path, recording):
        """A decode step with misses: the routing readback and the ensure lie
        inside the layer, and the reads inside the ensure. The reads land in
        their slots, so the step records no install."""
        first, second = _wrapped(tmp_path)
        x = mx.random.normal((1, 1, D))
        idx = mx.array([[[3, 9]]], dtype=mx.int32)
        mx.eval(first(x, idx), second(x, idx))
        timeline.flush()
        spans = _spans(recording)
        assert all(set(s) == FIELDS and s["start_ns"] <= s["end_ns"] for s in spans)
        assert {s["layer"] for s in spans} == {0, 1}  # the wrapped layers, in order

        mine = [s for s in spans if s["layer"] == 0]
        by = {name: [s for s in mine if s["span"] == name] for name in timeline.SPANS}
        (layer,), (routing,), (ensure,) = by["layer"], by["routing"], by["ensure"]
        assert (layer["count"], routing["count"], ensure["count"]) == (K, K, 2)
        assert sum(s["count"] for s in by["read"]) == first.cache.fetched_bytes
        assert by["install"] == []
        for inner in [routing, ensure]:
            assert layer["start_ns"] <= inner["start_ns"]
            assert inner["end_ns"] <= layer["end_ns"]
        for read in by["read"]:  # issued by the ensure, on the IO pool
            assert ensure["start_ns"] <= read["start_ns"]
            assert read["end_ns"] <= ensure["end_ns"]

    def test_a_hit_records_an_ensure_without_reads(self, tmp_path, recording):
        (glu,) = _wrapped(tmp_path, n_layers=1)
        x = mx.random.normal((1, 1, D))
        idx = mx.array([[[3, 9]]], dtype=mx.int32)
        mx.eval(glu(x, idx))
        timeline.flush()
        mx.eval(glu(x, idx))
        timeline.flush()
        again = _spans(recording)[-3:]
        assert [(s["span"], s["count"]) for s in again] == [
            ("routing", K),
            ("ensure", 0),
            ("layer", K),
        ]

    def test_over_capacity_prefill_records_one_eval_per_chunk(
        self, tmp_path, recording
    ):
        (glu,) = _wrapped(tmp_path, n_layers=1)
        tokens = E  # routes to every expert: four chunks at 8 slots
        idx = mx.arange(tokens * K).reshape(1, tokens, K) % E
        mx.eval(glu(mx.random.normal((1, tokens, D)), idx.astype(mx.int32)))
        timeline.flush()
        spans = _spans(recording)
        evals = [s for s in spans if s["span"] == "eval"]
        assert len(evals) == E // glu.cache.capacity
        assert sum(s["count"] for s in evals) == tokens * K
        assert sum(s["count"] for s in spans if s["span"] == "ensure") == E

    def test_slow_reads_record_the_keepalive_wait(
        self, tmp_path, recording, monkeypatch
    ):
        import omlx.patches.moe_expert_offload as meo

        (glu,) = _wrapped(tmp_path, n_layers=1)
        x = mx.random.normal((1, 1, D))
        mx.eval(glu(x, mx.array([[[0, 1]]], dtype=mx.int32)))
        timeline.flush()
        read_into = meo._pread_exact_into

        def slow_read_into(fd, offset, dest):
            time.sleep(0.02)
            return read_into(fd, offset, dest)

        monkeypatch.setattr(meo, "_pread_exact_into", slow_read_into)
        mx.eval(glu(x, mx.array([[[0, 9]]], dtype=mx.int32)))  # 0 hits, 9 misses
        timeline.flush()
        waits = [s for s in _spans(recording) if s["span"] == "keepalive"]
        assert len(waits) == 1
        assert waits[0]["end_ns"] - waits[0]["start_ns"] >= 10_000_000

    def test_off_leaves_the_reader_untimed(self, tmp_path, monkeypatch):
        import omlx.patches.moe_expert_offload as meo

        monkeypatch.setattr(timeline, "ON", False)
        (glu,) = _wrapped(tmp_path, n_layers=1)
        assert glu.cache._reader() is meo.CheckpointExpertStore.read


@needs_mlx
class TestDecodeNotes:
    def test_route_note_records_misses_evictions_and_lookahead(
        self, tmp_path, recording
    ):
        """Each decode layer call notes its routes, which of them missed, the
        experts its reservations evicted, and the next layers' routers applied
        to its input."""
        model = _wrapped(tmp_path, n_layers=3, routers=True)
        blocks = [layer.experts for layer in model.layers]
        glu = blocks[0].switch_glu
        assert [len(b.switch_glu.lookahead) for b in blocks] == [2, 1, 0]
        x = mx.random.normal((1, 1, D))
        capacity = glu.cache.capacity
        for e in range(0, capacity + 2, K):  # fill every slot, then evict
            mx.eval(glu(x, mx.array([[[e, e + 1]]], dtype=mx.int32)))
        timeline.flush()
        notes = _notes(recording, "route")
        assert [n["routes"] for n in notes] == [
            [e, e + 1] for e in range(0, capacity + 2, K)
        ]
        assert all(n["misses"] == n["routes"] for n in notes)
        assert [n["evicted"] for n in notes[:-1]] == [[]] * (len(notes) - 1)
        assert len(notes[-1]["evicted"]) == K
        assert notes[-1]["free"] == 0

        expected = [
            mx.argpartition(b.gate(x), kth=-K, axis=-1)[..., -K:].reshape(-1).tolist()
            for b in blocks[1:]
        ]
        assert notes[0]["predicted"] == expected

    def test_memory_samples_bracket_each_decode_call(self, tmp_path, recording):
        (glu,) = _wrapped(tmp_path, n_layers=1)
        x = mx.random.normal((1, 1, D))
        mx.eval(glu(x, mx.array([[[3, 9]]], dtype=mx.int32)))
        timeline.flush()
        samples = _notes(recording, "mem")
        assert [s["where"] for s in samples] == ["routed", "ensured", "layer_end"]
        assert all(s["active"] > 0 and s["pool"] >= 0 for s in samples)

    def test_notes_leave_the_output_unchanged(self, tmp_path, monkeypatch):
        x = mx.random.normal((1, 1, D))
        idx = mx.array([[[3, 9]]], dtype=mx.int32)
        outputs = []
        for on in (False, True):
            monkeypatch.setattr(timeline, "ON", on)
            monkeypatch.setattr(timeline, "PATH", str(tmp_path / "t.jsonl"))
            model = _wrapped(tmp_path, n_layers=2, routers=True)
            glu = model.layers[0].experts.switch_glu
            outputs.append(glu(x, idx))
        assert mx.array_equal(*outputs).item()


@needs_mlx
class TestRouteCapture:
    def test_each_call_appends_aligned_rows(self, tmp_path, monkeypatch):
        """Every call writes its input bits, router logits, routes, residency
        and (time, forward, tokens), so adjacent layers pair up by forward."""
        from omlx.patches import moe_route_capture as capture

        out = tmp_path / "capture"
        out.mkdir()
        monkeypatch.setattr(capture, "ON", True)
        monkeypatch.setattr(capture, "DIR", out)
        monkeypatch.setattr(capture, "_forward", -1)
        monkeypatch.setattr(capture, "_x_dtype", None)
        model = _wrapped(tmp_path, n_layers=2, routers=True)
        assert json.loads((out / "layers.json").read_text())["paths"] == [
            f"layers.{i}.experts.switch_glu" for i in range(2)
        ]
        blocks = [layer.experts for layer in model.layers]
        calls = [
            (
                mx.random.normal((1, 3, D)).astype(mx.bfloat16),
                [[[1, 2], [3, 4], [5, 6]]],
            ),
            (mx.random.normal((1, 1, D)).astype(mx.bfloat16), [[[1, 8]]]),
        ]
        for x, routes in calls:
            for block in blocks:
                mx.eval(block.switch_glu(x, mx.array(routes, dtype=mx.int32)))

        assert (out / "x_dtype.txt").read_text().strip() == "mlx.core.bfloat16"
        got_x = np.fromfile(out / "x_01.bin", dtype=np.uint16).reshape(-1, D)
        want_x = np.concatenate(
            [np.array(x.reshape(-1, D).view(mx.uint16)) for x, _ in calls]
        )
        assert np.array_equal(got_x, want_x)
        got_logits = np.fromfile(out / "logits_01.f32", dtype=np.float32).reshape(-1, E)
        want_logits = np.concatenate(
            [
                np.array(blocks[1].gate(x).reshape(-1, E).astype(mx.float32))
                for x, _ in calls
            ]
        )
        assert np.array_equal(got_logits, want_logits)
        routes = np.fromfile(out / "routes_01.i16", dtype=np.int16).reshape(-1, K)
        assert routes.tolist() == [[1, 2], [3, 4], [5, 6], [1, 8]]
        calls_1 = np.fromfile(out / "calls_01.i64", dtype=np.int64).reshape(-1, 3)
        assert calls_1[:, 1:].tolist() == [[0, 3], [1, 1]]
        resident = np.unpackbits(
            np.fromfile(out / "resident_01.u8", dtype=np.uint8).reshape(-1, E // 8),
            axis=1,
        )
        assert resident[0].sum() == 0
        assert set(np.flatnonzero(resident[1])) == {1, 2, 3, 4, 5, 6}

    def test_capture_leaves_the_output_unchanged(self, tmp_path, monkeypatch):
        from omlx.patches import moe_route_capture as capture

        x = mx.random.normal((1, 2, D))
        routes = mx.array([[[1, 9], [4, 20]]], dtype=mx.int32)
        (tmp_path / "plain").mkdir()
        plain = (
            _wrapped(tmp_path / "plain", routers=True)
            .layers[0]
            .experts.switch_glu(x, routes)
        )
        out = tmp_path / "capture"
        out.mkdir()
        monkeypatch.setattr(capture, "ON", True)
        monkeypatch.setattr(capture, "DIR", out)
        monkeypatch.setattr(capture, "_forward", -1)
        monkeypatch.setattr(capture, "_x_dtype", None)
        (tmp_path / "on").mkdir()
        captured = (
            _wrapped(tmp_path / "on", routers=True)
            .layers[0]
            .experts.switch_glu(x, routes)
        )
        assert mx.array_equal(plain, captured).item()


@pytest.fixture
def gate_predictor(monkeypatch):
    from omlx.patches import moe_route_predictor as predictor

    monkeypatch.setattr(predictor, "ON", True)
    monkeypatch.setattr(predictor, "SOURCE", "gate")
    monkeypatch.setattr(predictor, "Q", 3)
    monkeypatch.setattr(predictor, "K", 3)
    return predictor


def _guess(block, x, q):
    return set(mx.argsort(-block.gate(x), axis=-1)[..., :q].reshape(-1).tolist())


@needs_mlx
class TestRoutePrefetch:
    def test_decode_call_prefetches_the_next_layers_guess(
        self, tmp_path, gate_predictor
    ):
        model = _wrapped(tmp_path, n_layers=2, routers=True)
        first, second = (layer.experts for layer in model.layers)
        x = mx.random.normal((1, 1, D))
        mx.eval(first.switch_glu(x, mx.array([[[0, 1]]], dtype=mx.int32)))
        cache = second.switch_glu.cache
        guess = _guess(second, x, 3)
        cache._settle(wait_all=True)
        assert set(cache.slot_of) == guess, f"{set(cache.slot_of)} vs {guess}"
        assert cache.prefetch_issued == len(guess)
        assert first.switch_glu.cache.prefetch_issued == 0  # nothing predicts layer 0

    def test_a_routed_prefetch_counts_as_used_and_output_is_unchanged(
        self, tmp_path, gate_predictor, monkeypatch
    ):
        (tmp_path / "a").mkdir()
        (tmp_path / "b").mkdir()
        model = _wrapped(tmp_path / "a", n_layers=2, routers=True)
        x = mx.random.normal((1, 1, D))
        first, second = (layer.experts for layer in model.layers)
        guess = sorted(_guess(second, x, 3))
        routes = mx.array([[guess[:K]]], dtype=mx.int32)
        mx.eval(first.switch_glu(x, mx.array([[[0, 1]]], dtype=mx.int32)))
        got = second.switch_glu(x, routes)
        cache = second.switch_glu.cache
        assert cache.prefetch_used == K
        assert cache.misses == 0, "prefetched routes must not be read again"

        monkeypatch.setattr(gate_predictor, "ON", False)
        plain = _wrapped(tmp_path / "b", n_layers=2, routers=True)
        want = plain.layers[1].experts.switch_glu(x, routes)
        assert mx.array_equal(got, want).item()

    def test_inflight_slots_are_never_evicted_and_writes_wait_for_them(
        self, tmp_path, gate_predictor
    ):
        model = _wrapped(tmp_path, n_layers=2, routers=True)
        first, second = (layer.experts for layer in model.layers)
        cache = second.switch_glu.cache
        x = mx.random.normal((1, 1, D))
        mx.eval(first.switch_glu(x, mx.array([[[0, 1]]], dtype=mx.int32)))
        guess = set(cache.inflight) | set(cache.slot_of)
        others = [e for e in range(E) if e not in guess]
        # Fill every other slot through the copying install path, then evict.
        for i in range(0, cache.capacity + 2, K):
            cache._install(others[i], protected=frozenset())
            assert not cache.inflight, (
                "a slot write must settle in-flight prefetches first"
            )
        assert cache.prefetch_evicted_unused + len(guess & set(cache.slot_of)) == len(
            guess
        )

    def test_random_calls_keep_slot_tables_consistent(self, tmp_path, gate_predictor):
        model = _wrapped(tmp_path, n_layers=3, routers=True)
        blocks = [layer.experts for layer in model.layers]
        rng = np.random.default_rng(0)
        for step in range(300):
            tokens = int(rng.choice([1, 1, 1, 3, 40]))
            x = mx.random.normal((1, tokens, D))
            for b in blocks:
                routes = np.stack(
                    [rng.choice(E, K, replace=False) for _ in range(tokens)]
                )
                mx.eval(b.switch_glu(x, mx.array(routes[None], dtype=mx.int32)))
                for c in (bb.switch_glu.cache for bb in blocks):
                    owned = {
                        int(e): s
                        for s, e in enumerate(c.slot_expert)
                        if e >= 0 and int(e) not in c.inflight and s not in c.discarded
                    }
                    assert owned == c.slot_of, (
                        f"step {step} layer {c.layer}: {owned} vs {c.slot_of}"
                    )

    def test_a_routed_guess_still_loading_is_waited_on_after_the_misses_are_issued(
        self, tmp_path, gate_predictor, monkeypatch
    ):
        import omlx.patches.moe_expert_offload as meo

        (tmp_path / "a").mkdir()
        (tmp_path / "b").mkdir()
        model = _wrapped(tmp_path / "a", n_layers=2, routers=True)
        first, second = (layer.experts for layer in model.layers)
        cache = second.switch_glu.cache
        x = mx.random.normal((1, 1, D))
        guess = sorted(_guess(second, x, 3))
        fresh = next(e for e in range(E) if e not in guess)
        read_into = meo._pread_exact_into
        events: list[tuple[str, int]] = []

        def slow_read_into(fd, offset, dest):
            time.sleep(0.05)
            n = read_into(fd, offset, dest)
            events.append(("read done", time.perf_counter_ns()))
            return n

        submit_into = meo.ExpertCache._submit_into

        def logged_submit_into(self, pool, e, slot, span="read"):
            events.append((f"submit {e}", time.perf_counter_ns()))
            return submit_into(self, pool, e, slot, span)

        monkeypatch.setattr(meo, "_pread_exact_into", slow_read_into)
        monkeypatch.setattr(meo.ExpertCache, "_submit_into", logged_submit_into)
        mx.eval(first.switch_glu(x, mx.array([[[0, 1]]], dtype=mx.int32)))
        assert guess[0] in cache.inflight, "the guess must still be loading"
        events.clear()
        routes = mx.array([[[guess[0], fresh]]], dtype=mx.int32)
        got = second.switch_glu(x, routes)
        mx.eval(got)

        names = [name for name, _ in events]
        assert names.index(f"submit {fresh}") < names.index("read done"), (
            f"the miss must be issued before any guess read is waited on: {names}"
        )
        assert cache.misses == 1 and cache.prefetch_used == 1
        monkeypatch.setattr(gate_predictor, "ON", False)
        monkeypatch.setattr(meo, "_pread_exact_into", read_into)
        plain = _wrapped(tmp_path / "b", n_layers=2, routers=True)
        assert mx.array_equal(got, plain.layers[1].experts.switch_glu(x, routes)).item()

    def test_wrong_guesses_are_cancelled_when_the_routes_arrive(
        self, tmp_path, gate_predictor
    ):
        model = _wrapped(tmp_path, n_layers=2, routers=True)
        first, second = (layer.experts for layer in model.layers)
        cache = second.switch_glu.cache
        x = mx.random.normal((1, 1, D))
        mx.eval(first.switch_glu(x, mx.array([[[0, 1]]], dtype=mx.int32)))
        guess = set(cache.inflight) | set(cache.slot_of)
        others = [e for e in range(E) if e not in guess][:K]
        mx.eval(second.switch_glu(x, mx.array([[others]], dtype=mx.int32)))
        cache._settle(wait_all=True)
        kept = guess & set(cache.slot_of)
        assert cache.prefetch_cancelled + len(kept) == len(guess), (
            f"cancelled {cache.prefetch_cancelled} + kept {kept} vs guessed {guess}"
        )
        assert not cache.inflight and not cache.discarded

    def test_guesses_never_evict_residents_ranked_within_k(
        self, tmp_path, gate_predictor, monkeypatch
    ):
        monkeypatch.setattr(gate_predictor, "K", 8)
        model = _wrapped(tmp_path, n_layers=2, routers=True)
        first, second = (layer.experts for layer in model.layers)
        cache = second.switch_glu.cache
        x = mx.random.normal((1, 1, D))
        ranked = mx.argsort(-second.gate(x), axis=-1)[..., :8].reshape(-1).tolist()
        shielded = ranked[3:8]
        filler = [e for e in range(E) if e not in ranked]
        for e in shielded + filler[: cache.capacity - len(shielded)]:
            cache._install(e, protected=frozenset())
        mx.eval(first.switch_glu(x, mx.array([[[0, 1]]], dtype=mx.int32)))
        cache._settle(wait_all=True)
        assert set(shielded) <= set(cache.slot_of), (
            f"evicted {set(shielded) - set(cache.slot_of)} ranked within K"
        )
        assert set(ranked[:3]) <= set(cache.slot_of), "the top-q guesses must be read"
