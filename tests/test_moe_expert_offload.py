# SPDX-License-Identifier: Apache-2.0
"""Tests for MoE expert offloading (omlx/patches/moe_expert_offload.py).

Assertion policy (measured against the pinned mlx-lm, see module docstring):
decode and unsorted/chunked prefill are BIT-EXACT at any residency; the
sorted prefill kernel is presentation-invariant at real model dimensions, so
full-residency prefill is bit-exact there too. Where partial residency
legitimately chunks below the sort threshold, the sorted and unsorted
gather_qmm kernels differ by ~4e-3 absolute (measured at gemma-26B geometry,
output magnitude ~5), so those cases assert a rounding-scale tolerance —
head-room for kernel choice, not for wrong experts, which show as O(1).
"""

import errno
import gc
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

try:
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_lm.models import nemotron_h
    from mlx_lm.models.switch_layers import SwitchGLU

    HAS_MLX = True
except ImportError:
    HAS_MLX = False

pytestmark = pytest.mark.skipif(not HAS_MLX, reason="MLX not available")

if HAS_MLX:
    from omlx.custom_kernels.moe_staging import Staging
    from omlx.patches import moe_expert_offload as offload_module
    from omlx.patches import moe_verify_gather
    from omlx.patches.moe_expert_offload import (
        CheckpointExpertStore,
        OffloadSwitchGLU,
        _expert_route_chunks,
        _io_pool,
        _shutdown_io_pool,
        apply_moe_expert_offload,
        estimate_offload_admission_bytes,
        moe_offload_caches,
        moe_offload_stats,
        releasable_moe_offload_bytes,
        release_moe_offload_slots,
        restore_moe_offload_slots,
    )
    from omlx.patches.moe_offload_compat import moe_offload_compatibility

# toy geometry: E large enough that a 25% fraction clears the capacity floor
E, D, INTER, K, GROUP = 32, 64, 32, 2, 32


def _make_glu(seed=0, e=E, d=D, inter=INTER, group=GROUP):
    mx.random.seed(seed)
    glu = SwitchGLU(d, inter, e)
    nn.quantize(glu, group_size=group, bits=4)
    return glu


def _glu_tensors(glu, prefix):
    out = {}
    for proj in ("gate_proj", "up_proj", "down_proj"):
        lin = getattr(glu, proj)
        for field in ("weight", "scales", "biases"):
            if lin.get(field) is not None:
                out[f"{prefix}.{proj}.{field}"] = lin[field]
    return out


def _save_checkpoint(tmp_path, tensors):
    mx.save_safetensors(str(tmp_path / "model.safetensors"), tensors)
    return tmp_path


class _Experts(nn.Module):
    def __init__(self, glu):
        super().__init__()
        self.switch_glu = glu


class _Layer(nn.Module):
    def __init__(self, glu):
        super().__init__()
        self.experts = _Experts(glu)


class _MiniMoE(nn.Module):
    def __init__(self, glus):
        super().__init__()
        self.layers = [_Layer(g) for g in glus]

    def __call__(self, x, indices):
        for layer in self.layers:
            x = x + layer.experts.switch_glu(x, indices).sum(axis=-2)
        return x


def _ri(*shape, e=E):
    return mx.random.randint(0, e, shape)


class TestCheckpointExpertStore:
    def test_fetch_matches_source_rows(self, tmp_path):
        glu = _make_glu()
        _save_checkpoint(tmp_path, _glu_tensors(glu, "layers.0.experts.switch_glu"))
        store = CheckpointExpertStore(tmp_path)
        for proj in ("gate_proj", "up_proj", "down_proj"):
            lin = getattr(glu, proj)
            for field in ("weight", "scales"):
                name = f"layers.0.experts.switch_glu.{proj}.{field}"
                assert store.has(name)
                assert store.spec(name)[0] == tuple(lin[field].shape)
                for e in (0, 1, E - 1):
                    got, want = store.fetch_expert(name, e), lin[field][e]
                    mx.eval(got, want)
                    assert got.dtype == want.dtype
                    assert bool(mx.array_equal(got, want))

    def test_bf16_roundtrip(self, tmp_path):
        glu = _make_glu()
        scales = glu.gate_proj["scales"].astype(mx.bfloat16)
        _save_checkpoint(tmp_path, {"t.scales": scales})
        store = CheckpointExpertStore(tmp_path)
        got = store.fetch_expert("t.scales", 3)
        mx.eval(got)
        assert got.dtype == mx.bfloat16
        assert bool(mx.array_equal(got.view(mx.uint16), scales[3].view(mx.uint16)))

    def test_multi_shard(self, tmp_path):
        glu = _make_glu()
        t = _glu_tensors(glu, "layers.0.experts.switch_glu")
        names = sorted(t)
        mx.save_safetensors(
            str(tmp_path / "model-00001-of-00002.safetensors"),
            {k: t[k] for k in names[:3]},
        )
        mx.save_safetensors(
            str(tmp_path / "model-00002-of-00002.safetensors"),
            {k: t[k] for k in names[3:]},
        )
        store = CheckpointExpertStore(tmp_path)
        for k in names:
            assert store.has(k)
            assert bool(mx.array_equal(store.fetch_expert(k, 2), t[k][2]))

    def test_indexed_shards_with_relative_paths(self, tmp_path):
        for name in ("x", "y", "mtp"):
            mx.save_safetensors(
                str(tmp_path / f"{name}.safetensors"), {name: mx.ones((2, 4))}
            )
        weight_map = {"x": "./x.safetensors", "y": "./y.safetensors"}
        (tmp_path / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": weight_map})
        )
        store = CheckpointExpertStore(tmp_path)
        assert store.has("x") and store.has("y")
        assert not store.has("mtp")

    def test_empty_dir_is_falsy(self, tmp_path):
        assert not CheckpointExpertStore(tmp_path)


class TestApplyAndForward:
    def _wrapped_model(self, tmp_path, n_layers=2, fraction=0.25):
        glus = [_make_glu(seed=i) for i in range(n_layers)]
        tensors = {}
        for i, g in enumerate(glus):
            tensors.update(_glu_tensors(g, f"layers.{i}.experts.switch_glu"))
        _save_checkpoint(tmp_path, tensors)
        model = _MiniMoE(glus)
        return model, glus

    def test_apply_wraps_all_covered_layers(self, tmp_path):
        model, _ = self._wrapped_model(tmp_path)
        n = apply_moe_expert_offload(model, tmp_path, resident_fraction=0.25)
        assert n == 2
        for layer in model.layers:
            assert isinstance(layer.experts.switch_glu, OffloadSwitchGLU)
            assert layer.experts.switch_glu.cache.capacity == 8  # 25% of 32

    def test_materialize_bounds_each_eval_to_one_layer(self, tmp_path, monkeypatch):
        model, _ = self._wrapped_model(tmp_path)
        apply_moe_expert_offload(model, tmp_path, resident_fraction=0.25)
        cache = model.layers[0].experts.switch_glu.cache
        layer_bytes = cache.capacity * cache.expert_bytes + cache.map.nbytes
        submitted = []
        evaluate = mx.eval

        def measure(*args):
            submitted.append(
                sum(a.nbytes for _, a in tree_flatten(args) if isinstance(a, mx.array))
            )
            evaluate(*args)

        monkeypatch.setattr(mx, "eval", measure)
        offload_module.materialize_offload_state(model)
        assert sum(submitted) == 2 * layer_bytes
        assert max(submitted) <= layer_bytes

    def test_materialize_reaches_every_cache_the_module_walk_cannot(self):
        """The caches' slot maps and resident slots live on plain attributes,
        invisible to materialize_lazy_state's module walk; left lazy they stay
        bound to the loader thread's stream and the first request from an
        inference thread dies with "There is no Stream(gpu, N) in current
        thread" (reproduced live on the VLM path). The helper must find every
        wrapped layer and leave its arrays evaluated."""
        import threading

        from omlx.patches.moe_expert_offload import materialize_offload_state

        holder = {}

        def _build(tmp):
            model, _ = self._wrapped_model(tmp)
            apply_moe_expert_offload(model, tmp, resident_fraction=0.25)
            assert materialize_offload_state(model) == 2
            holder["model"] = model

        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            from pathlib import Path

            loader = threading.Thread(target=_build, args=(Path(tmp),))
            loader.start()
            loader.join()
            # a DIFFERENT thread reads the materialized state — exactly the
            # loader-thread/inference-thread split that crashed the VLM path
            glu = holder["model"].layers[0].experts.switch_glu
            x = mx.random.normal((1, 1, D))
            idx = _ri(1, 1, K, e=E)
            out = glu(x, idx)
            mx.eval(out)

    def test_decode_bit_exact_at_partial_residency(self, tmp_path):
        model, _ = self._wrapped_model(tmp_path)
        cases = [
            (mx.random.normal((1, 1, D)), _ri(1, 1, K)),
            (mx.random.normal((4, 1, D)), _ri(4, 1, K)),
        ]
        refs = [model(x, i) for x, i in cases]
        mx.eval(*refs)
        assert apply_moe_expert_offload(model, tmp_path, 0.25) == 2
        for (x, i), ref in zip(cases, refs):
            got = model(x, i)
            mx.eval(got)
            assert bool(mx.array_equal(ref, got))
        stats = moe_offload_stats(model)
        assert stats["layers"] == 2 and stats["misses"] > 0

    @pytest.fixture
    def native_switch(self, tmp_path):
        if offload_module.load_routes is None:
            pytest.skip("native route reads not built")
        mx.random.seed(19)
        glu = SwitchGLU(512, 320, E)
        glu.set_dtype(mx.bfloat16)
        glu.gate_proj = glu.gate_proj.to_quantized(group_size=64, bits=3)
        glu.up_proj = glu.up_proj.to_quantized(group_size=64, bits=4)
        glu.down_proj = glu.down_proj.to_quantized(group_size=32, bits=8)
        _save_checkpoint(tmp_path, _glu_tensors(glu, "layers.0.experts.switch_glu"))
        model = _MiniMoE([glu])
        apply_moe_expert_offload(model, tmp_path, 0.25)
        switch = model.layers[0].experts.switch_glu
        cache = switch.cache
        cache.ensure(mx.arange(8))
        mx.eval(cache.resident, cache.map)
        mx.synchronize()
        return switch, glu

    @pytest.mark.parametrize(
        "routes",
        [
            [[[7, 9], [9, 6], [12, 7]]],
            [[[7, 9], [12, 6]], [[9, 7], [6, 12]]],
            [[[7, 9], [12, 6], [9, 7]], [[6, 12], [7, 12], [6, 9]]],
        ],
    )
    def test_verify_finishes_mixed_expert_reads_on_forward_error(
        self, native_switch, routes
    ):
        switch, glu = native_switch
        cache = switch.cache
        ids = mx.array(routes, dtype=mx.uint32)
        x = mx.random.normal((*ids.shape[:2], 512)).astype(mx.bfloat16)
        with (
            pytest.raises(RuntimeError, match="later layer"),
            moe_verify_gather.read_scope(True),
        ):
            result = switch(x, ids)
            assert (cache.hits, cache.misses) == (0, 8)
            raise RuntimeError("later layer")
        assert (cache.hits, cache.misses) == (2, 10)
        expected = glu(x, ids)
        assert mx.array_equal(result.view(mx.uint16), expected.view(mx.uint16)).item()
        assert mx.array_equal(switch(x, ids), expected).item()
        assert (cache.hits, cache.misses) == (6, 10)

    @pytest.mark.parametrize("tokens", [1, 5])
    def test_next_layer_waits_for_pending_reads(self, tmp_path, monkeypatch, tokens):
        load = offload_module.load_routes
        if load is None:
            pytest.skip("native route reads not built")
        glus = []
        for _ in range(2):
            glu = SwitchGLU(512, 320, E)
            glu.set_dtype(mx.bfloat16)
            nn.quantize(glu, group_size=64, bits=4)
            glus.append(glu)
        tensors = {}
        for i, glu in enumerate(glus):
            tensors |= _glu_tensors(glu, f"layers.{i}.experts.switch_glu")
        _save_checkpoint(tmp_path, tensors)
        model = _MiniMoE(glus)
        apply_moe_expert_offload(model, tmp_path, 0.25)
        offload_module.materialize_offload_state(model)
        mx.synchronize()
        ids = mx.array([[[7, 9]] * tokens], dtype=mx.uint32)
        x = mx.random.normal((1, tokens, 512)).astype(mx.bfloat16)
        with moe_verify_gather.read_scope(True):
            mx.eval(model(x, ids))
        mx.synchronize()
        settle = moe_verify_gather.ExpertReads.settle
        results, waits = [], []

        def slow_load(indices, *args):
            assert len(waits) == len(results)
            busy = mx.ones((2048, 2048))
            for _ in range(40):
                busy = busy @ busy * 0
            slots, result = load(indices + busy[0, 0].astype(mx.uint32), *args)
            results.append(result)
            return slots, result

        def spy(reads):
            if reads.slots is not None:
                with pytest.raises(RuntimeError, match="still pending"):
                    results[-1]()
                waits.append(reads.slots)
            settle(reads)

        monkeypatch.setattr(offload_module, "load_routes", slow_load)
        monkeypatch.setattr(moe_verify_gather.ExpertReads, "settle", spy)
        with moe_verify_gather.read_scope(True):
            for layer in model.layers:
                x = x + layer.experts.switch_glu(x, ids).sum(axis=-2)
                ids = ids + (x * 0).sum().astype(mx.uint32)
        mx.eval(x)
        assert (len(results), len(waits)) == (2, 1)

    def test_read_scope_serves_experts_outside_the_affine_kernel(self, tmp_path):
        glu = SwitchGLU(512, 320, E)
        glu.set_dtype(mx.bfloat16)
        nn.quantize(glu, group_size=32, bits=4, mode="mxfp4")
        _save_checkpoint(tmp_path, _glu_tensors(glu, "layers.0.experts.switch_glu"))
        model = _MiniMoE([glu])
        assert apply_moe_expert_offload(model, tmp_path, 0.25) == 1
        x = mx.random.normal((1, 1, 512)).astype(mx.bfloat16)
        ids = mx.array([[[7, 9]]], dtype=mx.uint32)
        with moe_verify_gather.read_scope(True):
            got = model.layers[0].experts.switch_glu(x, ids)
        assert mx.array_equal(got, glu(x, ids)).item()

    def test_routes_beyond_the_slots_leave_the_cache_untouched(self, native_switch):
        switch, glu = native_switch
        cache = switch.cache
        before = (cache.map.tolist(), cache.score.tolist(), cache.misses)
        reads = moe_verify_gather.ExpertReads()
        with pytest.raises(ValueError, match="too many distinct experts"), reads:
            switch._schedule_reads(mx.arange(4, 13, dtype=mx.uint32), reads)
        assert (cache.map.tolist(), cache.score.tolist(), cache.misses) == before
        ids = mx.array([[[0, 7]]], dtype=mx.uint32)
        x = mx.random.normal((1, 1, 512)).astype(mx.bfloat16)
        assert mx.array_equal(switch(x, ids), glu(x, ids)).item()
        assert cache.misses == before[2]

    def test_short_read_drops_overwritten_slots(self, native_switch, tmp_path):
        switch, glu = native_switch
        shard = tmp_path / "model.safetensors"
        saved = shard.read_bytes()
        last = max((p for _, _, p in switch.cache._plans(9)), key=lambda p: p.offset)
        shard.write_bytes(saved[: last.offset + last.nbytes // 2])
        ids = mx.array([[[7, 9]]], dtype=mx.uint32)
        x = mx.random.normal((1, 1, 512)).astype(mx.bfloat16)
        with pytest.raises(OSError) as exc, moe_verify_gather.read_scope(True):
            switch(x, ids)
        assert exc.value.errno == errno.EIO
        assert switch.cache.map.tolist() == [7, 6, 5, 4, 3, 2, -1, 0] + [-1] * 24
        shard.write_bytes(saved)
        ids = mx.array([[[6, 9]]], dtype=mx.uint32)
        with moe_verify_gather.read_scope(True):
            result = switch(x, ids)
        assert mx.array_equal(result, glu(x, ids)).item()

    def test_chunked_prefill_bit_exact_below_sort_threshold(self, tmp_path):
        # 27 tokens x k=2 = 54 indices: below the sort threshold, above the
        # 8-slot working set -> the chunking path runs and stays bit-exact.
        model, _ = self._wrapped_model(tmp_path)
        x, i = mx.random.normal((3, 9, D)), _ri(3, 9, K)
        ref = model(x, i)
        mx.eval(ref)
        apply_moe_expert_offload(model, tmp_path, 0.25)
        got = model(x, i)
        mx.eval(got)
        assert bool(mx.array_equal(ref, got))

    def test_over_capacity_prefill_installs_each_expert_once(self, tmp_path):
        """Above the sort threshold and over capacity, the prefill is chunked
        on expert boundaries: every distinct expert is fetched exactly once
        per call, however many tokens route to it. The token-chunked path
        fetched an expert again in every chunk that touched it."""
        model, _ = self._wrapped_model(tmp_path, n_layers=1)
        apply_moe_expert_offload(model, tmp_path, 0.25)
        glu = model.layers[0].experts.switch_glu
        fetched = []
        inner = glu.cache.disk.plan

        def spy(proj, field, e):
            if proj == "gate_proj" and field == "weight":
                fetched.append(e)
            return inner(proj, field, e)

        glu.cache.disk.plan = spy
        # 2 x 60 tokens x k=2 = 240 routes: sorted kernel, ~all 32 experts
        x, i = mx.random.normal((2, 60, D)), _ri(2, 60, K)
        distinct = set(i.reshape(-1).tolist())
        assert len(distinct) > glu.cache.capacity  # the path under test
        out = glu(x, i)
        mx.eval(out)
        assert sorted(fetched) == sorted(distinct)  # once each, none twice
        assert glu.cache.misses == len(distinct)
        assert len(glu.cache.slot_of) <= glu.cache.capacity

    def test_over_capacity_prefill_matches_resident(self, tmp_path):
        """Route order is restored and every route meets its own expert:
        rounding-scale agreement with the resident model above the sort
        threshold (kernel batching differs), and bit-exact below it, where
        both sides run the unsorted kernel."""
        model, glus = self._wrapped_model(tmp_path, n_layers=1)
        above = (mx.random.normal((2, 60, D)), _ri(2, 60, K))
        below = (mx.random.normal((3, 9, D)), _ri(3, 9, K))
        ref_above, ref_below = model(*above), model(*below)
        mx.eval(ref_above, ref_below)
        apply_moe_expert_offload(model, tmp_path, 0.25)
        cache = model.layers[0].experts.switch_glu.cache
        got_above = model(*above)
        mx.eval(got_above)
        assert cache.misses > cache.capacity  # went over capacity
        assert mx.allclose(got_above, ref_above, rtol=1e-4, atol=1e-5).item()
        got_below = model(*below)
        mx.eval(got_below)
        assert bool(mx.array_equal(ref_below, got_below))

    def test_released_slots_serve_calls_until_restored(self, tmp_path):
        """Prefill and decode both run on the released top-k floor; only an
        explicit restore returns the full capacity."""
        model, _ = self._wrapped_model(tmp_path, n_layers=1)
        prefill = (mx.random.normal((2, 60, D)), _ri(2, 60, K))
        decode = (mx.random.normal((1, 1, D)), _ri(1, 1, K))
        ref_prefill, ref_decode = model(*prefill), model(*decode)
        mx.eval(ref_prefill, ref_decode)
        apply_moe_expert_offload(model, tmp_path, 0.5)
        cache = model.layers[0].experts.switch_glu.cache
        caches = moe_offload_caches(model)
        full = cache.capacity
        assert cache.floor < full
        freed = release_moe_offload_slots(caches)
        assert freed == (full - cache.floor) * cache.expert_bytes
        got = model(*prefill)
        mx.eval(got)
        assert mx.allclose(got, ref_prefill, rtol=1e-4, atol=1e-5).item()
        for restored in (False, True):
            if restored:
                restore_moe_offload_slots(caches)
            got = model(*decode)
            mx.eval(got)
            assert cache.capacity == (full if restored else cache.floor)
            assert bool(mx.array_equal(got, ref_decode))

    def test_prefill_padding_preserves_small_chunk_kernel(self, tmp_path):
        glu = _make_glu(seed=42, d=128, inter=128)
        _save_checkpoint(tmp_path, _glu_tensors(glu, "layers.0.experts.switch_glu"))
        model = _MiniMoE([glu])
        x = mx.random.normal((2, 31, 128)).astype(mx.bfloat16)
        # Each eight-expert chunk has 31 routes; padding to 32 would select QMM.
        indices = mx.array(
            [group * 8 + route % 8 for group in range(4) for route in range(31)]
        ).reshape(2, 31, 2)
        expected = glu(x, indices)
        mx.eval(expected)
        apply_moe_expert_offload(model, tmp_path, 0.25)
        actual = model.layers[0].experts.switch_glu(x, indices)
        mx.eval(actual)
        assert mx.array_equal(actual, expected).item()

    def test_padded_prefill_on_concurrent_streams(self, tmp_path, monkeypatch):
        from concurrent.futures import ThreadPoolExecutor

        from omlx.patches import moe_expert_offload as offload

        glu = _make_glu(seed=42)
        _save_checkpoint(tmp_path, _glu_tensors(glu, "layers.0.experts.switch_glu"))
        models = [_MiniMoE([glu]), _MiniMoE([glu])]
        x = mx.random.normal((2, 257, D))
        indices = _ri(2, 257, K)
        expected = x + glu(x, indices).sum(axis=-2)
        mx.eval(x, indices, expected)
        for model in models:
            apply_moe_expert_offload(model, tmp_path, 0.25)
            offload.materialize_offload_state(model)

        def unexpected_clear(*args, **kwargs):
            pytest.fail("Offloaded forward must not clear the global Metal pool")

        monkeypatch.setattr(offload, "_sync_and_clear_cache", unexpected_clear)
        monkeypatch.setattr(mx, "clear_cache", unexpected_clear)
        barrier = threading.Barrier(2)

        def run(model):
            stream = mx.new_stream(mx.gpu)
            try:
                with mx.stream(stream):
                    for _ in range(4):
                        barrier.wait(timeout=20)
                        actual = model(x, indices)
                        mx.eval(actual)
                        assert mx.allclose(
                            actual, expected, rtol=1e-4, atol=1e-5
                        ).item()
                return str(stream)
            finally:
                mx.synchronize(stream)
                mx.clear_streams()

        with ThreadPoolExecutor(max_workers=2) as pool:
            streams = list(pool.map(run, models))
        assert len(set(streams)) == 2

    def test_batch_invariance(self, tmp_path):
        model, _ = self._wrapped_model(tmp_path, n_layers=1)
        apply_moe_expert_offload(model, tmp_path, 0.25)
        glu = model.layers[0].experts.switch_glu
        rows = [(mx.random.normal((1, 1, D)), _ri(1, 1, K)) for _ in range(3)]
        singles = [glu(x, i) for x, i in rows]
        batched = glu(
            mx.concatenate([r[0] for r in rows]), mx.concatenate([r[1] for r in rows])
        )
        mx.eval(*singles, batched)
        for j in range(3):
            assert bool(mx.array_equal(batched[j], singles[j][0]))

    def test_skips_uncovered_layer(self, tmp_path):
        glus = [_make_glu(seed=0), _make_glu(seed=1)]
        # checkpoint covers only layer 0
        _save_checkpoint(tmp_path, _glu_tensors(glus[0], "layers.0.experts.switch_glu"))
        model = _MiniMoE(glus)
        assert apply_moe_expert_offload(model, tmp_path, 0.25) == 1
        assert isinstance(model.layers[0].experts.switch_glu, OffloadSwitchGLU)
        assert type(model.layers[1].experts.switch_glu) is SwitchGLU

    def test_skips_non_quantized(self, tmp_path):
        mx.random.seed(9)
        glu = SwitchGLU(D, INTER, E)  # float — unsupported in v1
        _save_checkpoint(
            tmp_path,
            {
                f"layers.0.experts.switch_glu.{p}.weight": getattr(glu, p)["weight"]
                for p in ("gate_proj", "up_proj", "down_proj")
            },
        )
        assert apply_moe_expert_offload(_MiniMoE([glu]), tmp_path, 0.25) == 0

    def test_keeps_extra_children(self, tmp_path):
        glu = _make_glu(seed=11)
        glu.post_expert_norm = nn.RMSNorm(D)
        _save_checkpoint(tmp_path, _glu_tensors(glu, "layers.0.experts.switch_glu"))
        model = _MiniMoE([glu])
        assert apply_moe_expert_offload(model, tmp_path, 0.25) == 1
        wrapped = model.layers[0].experts.switch_glu
        assert isinstance(wrapped, OffloadSwitchGLU)
        assert wrapped.post_expert_norm is glu.post_expert_norm

    def test_skips_nvfp4_global_scale(self, tmp_path):
        from omlx.patches.moe_expert_offload import (
            estimate_offload_admission_bytes,
        )

        mx.random.seed(10)
        glu = SwitchGLU(D, INTER, E)
        spec = {"group_size": 16, "bits": 4, "mode": "nvfp4", "global_scale": True}
        nn.quantize(
            glu, class_predicate=lambda _, m: hasattr(m, "to_quantized") and spec
        )
        prefix = "layers.0.experts.switch_glu"
        tensors = _glu_tensors(glu, prefix)
        for proj in ("gate_proj", "up_proj", "down_proj"):
            tensors[f"{prefix}.{proj}.global_scale"] = getattr(glu, proj).global_scale
        _save_checkpoint(tmp_path, tensors)

        assert apply_moe_expert_offload(_MiniMoE([glu]), tmp_path, 0.25) == 0
        assert estimate_offload_admission_bytes(tmp_path, 10**9, 0.25) == 10**9

    def test_mixed_bit_projections(self, tmp_path):
        """oQ-style mixed quantization: 4-bit gate/up over an 8-bit down
        projection. Each projection must use its own group_size/bits/mode —
        inheriting gate_proj's parameters breaks gather_qmm on the others."""
        mx.random.seed(13)
        glu = SwitchGLU(D, INTER, E)
        glu.gate_proj = glu.gate_proj.to_quantized(group_size=32, bits=4)
        glu.up_proj = glu.up_proj.to_quantized(group_size=32, bits=4)
        glu.down_proj = glu.down_proj.to_quantized(group_size=32, bits=8)
        _save_checkpoint(tmp_path, _glu_tensors(glu, "layers.0.experts.switch_glu"))
        model = _MiniMoE([glu])
        x, i = mx.random.normal((4, 1, D)), _ri(4, 1, K)
        xp, ip = mx.random.normal((3, 9, D)), _ri(3, 9, K)
        ref_d, ref_p = model(x, i), model(xp, ip)
        mx.eval(ref_d, ref_p)
        assert apply_moe_expert_offload(model, tmp_path, 0.25) == 1
        cache = model.layers[0].experts.switch_glu.cache
        assert cache.qparams["gate_proj"] == (32, 4, "affine")
        assert cache.qparams["down_proj"] == (32, 8, "affine")
        got_d, got_p = model(x, i), model(xp, ip)
        mx.eval(got_d, got_p)
        assert bool(mx.array_equal(ref_d, got_d))
        assert bool(mx.array_equal(ref_p, got_p))

    def test_per_expert_checkpoint_layout(self, tmp_path):
        """OLMoE/Qwen2-MoE-style checkpoints store one tensor per expert
        under the GLU's parent; sanitize() stacks them at load so the
        stacked names never exist in the file. The store view must detect
        the layout and stay bit-exact through it."""
        glu = _make_glu(seed=5)
        tensors = {}
        for proj in ("gate_proj", "up_proj", "down_proj"):
            lin = getattr(glu, proj)
            for field in ("weight", "scales", "biases"):
                if lin.get(field) is None:
                    continue
                for e in range(E):
                    tensors[f"layers.0.mlp.experts.{e}.{proj}.{field}"] = lin[field][e]
        _save_checkpoint(tmp_path, tensors)

        class _MLP(nn.Module):
            def __init__(self, g):
                super().__init__()
                self.switch_mlp = g

        class _OlmoeLayer(nn.Module):
            def __init__(self, g):
                super().__init__()
                self.mlp = _MLP(g)

        class _OlmoeModel(nn.Module):
            def __init__(self, g):
                super().__init__()
                self.layers = [_OlmoeLayer(g)]

        model = _OlmoeModel(glu)
        x, i = mx.random.normal((4, 1, D)), _ri(4, 1, K)
        ref = glu(x, i)
        mx.eval(ref)
        assert apply_moe_expert_offload(model, tmp_path, 0.25) == 1
        wrapped = model.layers[0].mlp.switch_mlp
        assert isinstance(wrapped, OffloadSwitchGLU)
        got = wrapped(x, i)
        mx.eval(got)
        assert bool(mx.array_equal(ref, got))

    def test_per_expert_layout_with_missing_expert_skips(self, tmp_path):
        """A per-expert checkpoint missing any single expert tensor must
        skip the layer — every expert is verified, not just expert 0."""
        glu = _make_glu(seed=6)
        tensors = {}
        for proj in ("gate_proj", "up_proj", "down_proj"):
            lin = getattr(glu, proj)
            for field in ("weight", "scales", "biases"):
                if lin.get(field) is None:
                    continue
                for e in range(E):
                    tensors[f"layers.0.mlp.experts.{e}.{proj}.{field}"] = lin[field][e]
        del tensors[f"layers.0.mlp.experts.{E - 2}.up_proj.scales"]
        _save_checkpoint(tmp_path, tensors)

        class _MLP(nn.Module):
            def __init__(self, g):
                super().__init__()
                self.switch_mlp = g

        class _OlmoeLayer(nn.Module):
            def __init__(self, g):
                super().__init__()
                self.mlp = _MLP(g)

        class _OlmoeModel(nn.Module):
            def __init__(self, g):
                super().__init__()
                self.layers = [_OlmoeLayer(g)]

        assert apply_moe_expert_offload(_OlmoeModel(glu), tmp_path, 0.25) == 0

    def test_skips_unknown_dtype(self, tmp_path):
        """A checkpoint field in an unrecognized storage format must skip the
        layer at coverage time, not KeyError at the first cache miss."""
        import json as _json
        import struct as _struct

        glus = [_make_glu(seed=0)]
        _save_checkpoint(tmp_path, _glu_tensors(glus[0], "layers.0.experts.switch_glu"))
        # Rewrite one field's header dtype tag to something unsupported.
        # data_offsets are relative to the data section, so a resized header
        # keeps them valid.
        p = tmp_path / "model.safetensors"
        raw = p.read_bytes()
        n = _struct.unpack("<Q", raw[:8])[0]
        header = _json.loads(raw[8 : 8 + n])
        header["layers.0.experts.switch_glu.up_proj.scales"]["dtype"] = "F64"
        new_header = _json.dumps(header).encode()
        p.write_bytes(_struct.pack("<Q", len(new_header)) + new_header + raw[8 + n :])
        assert apply_moe_expert_offload(_MiniMoE(glus), tmp_path, 0.25) == 0

    def test_vlm_class_name_matching(self, tmp_path):
        """mlx-vlm ships its own SwitchGLU class: discovery must match by
        name/contract, not identity, or the default VLM-served path (Gemma 4)
        silently never offloads. Simulated with a distinct class object that
        carries the same name."""
        base = _make_glu(seed=7)
        real = type(base)
        ns = {
            k: v for k, v in vars(real).items() if k not in ("__dict__", "__weakref__")
        }
        VlmSwitchGLU = type("SwitchGLU", (nn.Module,), ns)
        glu = VlmSwitchGLU.__new__(VlmSwitchGLU)
        glu.__dict__.update(base.__dict__)
        dict.update(glu, base)
        assert not isinstance(glu, real) and type(glu).__name__ == "SwitchGLU"
        _save_checkpoint(tmp_path, _glu_tensors(glu, "layers.0.experts.switch_glu"))
        model = _MiniMoE([glu])
        x, i = mx.random.normal((4, 1, D)), _ri(4, 1, K)
        ref = model(x, i)
        mx.eval(ref)
        assert apply_moe_expert_offload(model, tmp_path, 0.25) == 1
        got = model(x, i)
        mx.eval(got)
        assert bool(mx.array_equal(ref, got))

    def test_admission_estimate(self, tmp_path):
        """Offload-aware admission: expert bytes scale by the resident
        fraction; non-expert bytes are untouched; failures fall back to the
        plain size."""
        from omlx.patches.moe_expert_offload import (
            estimate_offload_admission_bytes,
        )

        glu = _make_glu(seed=8)
        # switch_mlp, not switch_glu: matching is by stacked 3-D proj shape,
        # not by any particular container name.
        tensors = _glu_tensors(glu, "layers.0.mlp.switch_mlp")
        tensors["lm_head.weight"] = mx.zeros((256, D), dtype=mx.float32)
        _save_checkpoint(tmp_path, tensors)
        expert_bytes = sum(
            v.size * v.dtype.size for k, v in tensors.items() if ".switch_mlp." in k
        )
        full = 10**9
        est = estimate_offload_admission_bytes(tmp_path, full, 0.25)
        assert est == full - int(expert_bytes * 0.75)
        # minimum-eight capacity floor: at fraction 0.05 the runtime still
        # keeps 8 of 32 experts resident, so savings cap at 75%, not 95%
        est_tiny = estimate_offload_admission_bytes(tmp_path, full, 0.05)
        assert est_tiny == full - int(expert_bytes * (1 - 8 / E))
        # unknown path -> conservative fallback
        assert estimate_offload_admission_bytes("/nonexistent", full, 0.25) == full

    def test_admission_estimate_unsupported_layouts(self, tmp_path):
        """Layouts the wrapper rejects must discount nothing: the estimate
        may never promise savings that wrap zero layers (reported on the
        carry PR: a w1/w2/w3 checkpoint estimated at 44% of full size)."""
        from omlx.patches.moe_expert_offload import (
            estimate_offload_admission_bytes,
        )

        # Mixtral-style renamed projections, per-expert layout
        tensors = {}
        for e in range(4):
            for proj in ("w1", "w2", "w3"):
                tensors[f"layers.0.mlp.experts.{e}.{proj}.weight"] = mx.zeros(
                    (INTER, D), dtype=mx.float16
                )
        tensors["lm_head.weight"] = mx.zeros((256, D), dtype=mx.float32)
        _save_checkpoint(tmp_path, tensors)
        full = 10**6
        assert estimate_offload_admission_bytes(tmp_path, full, 0.25) == full

    def test_admission_estimate_per_expert_requires_every_expert(self, tmp_path):
        """One complete expert must not vouch for the rest: the wrapper
        verifies every expert's tensors, so a container with any incomplete
        expert wraps zero layers and must discount nothing (reported: 1
        complete + 31 gate-only experts estimated at 97% of full size)."""
        from omlx.patches.moe_expert_offload import (
            estimate_offload_admission_bytes,
        )

        tensors = {}
        prefix = "layers.0.mlp"
        for proj in ("gate_proj", "up_proj", "down_proj"):
            tensors[f"{prefix}.experts.0.{proj}.weight"] = mx.zeros(
                (INTER, D // 8), dtype=mx.uint32
            )
            tensors[f"{prefix}.experts.0.{proj}.scales"] = mx.zeros(
                (INTER, D // GROUP), dtype=mx.float16
            )
        for e in range(1, 32):
            tensors[f"{prefix}.experts.{e}.gate_proj.weight"] = mx.zeros(
                (INTER, D // 8), dtype=mx.uint32
            )
        _save_checkpoint(tmp_path, tensors)
        full = 10**6
        assert estimate_offload_admission_bytes(tmp_path, full, 0.25) == full

    def test_admission_estimate_per_expert_complete_discounts(self, tmp_path):
        """Control: a fully-complete per-expert container discounts with the
        capacity floor (16 experts at 0.25 -> capacity 8 -> 50% resident)."""
        from omlx.patches.moe_expert_offload import (
            estimate_offload_admission_bytes,
        )

        tensors = {}
        prefix = "layers.0.mlp"
        for e in range(16):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                tensors[f"{prefix}.experts.{e}.{proj}.weight"] = mx.zeros(
                    (INTER, D // 8), dtype=mx.uint32
                )
                tensors[f"{prefix}.experts.{e}.{proj}.scales"] = mx.zeros(
                    (INTER, D // GROUP), dtype=mx.float16
                )
        _save_checkpoint(tmp_path, tensors)
        expert_bytes = sum(v.size * v.dtype.size for v in tensors.values())
        full = 10**6
        est = estimate_offload_admission_bytes(tmp_path, full, 0.25)
        assert est == full - int(expert_bytes * (1 - 8 / 16))

    def test_admission_estimate_unquantized_discounts_nothing(self, tmp_path):
        """No scales -> the wrapper skips the layer -> no discount."""
        from omlx.patches.moe_expert_offload import (
            estimate_offload_admission_bytes,
        )

        tensors = {
            f"layers.0.mlp.switch_mlp.{proj}.weight": mx.zeros(
                (E, INTER, D), dtype=mx.float16
            )
            for proj in ("gate_proj", "up_proj", "down_proj")
        }
        _save_checkpoint(tmp_path, tensors)
        full = 10**6
        assert estimate_offload_admission_bytes(tmp_path, full, 0.25) == full

    def test_idempotent_second_apply_is_noop(self, tmp_path):
        model, _ = self._wrapped_model(tmp_path)
        assert apply_moe_expert_offload(model, tmp_path, 0.25) == 2
        # OffloadSwitchGLU is not `type(...) is SwitchGLU`; nothing to rewrap
        assert apply_moe_expert_offload(model, tmp_path, 0.25) == 0


def _assert_slot_state(cache, glu):
    """slot_of, slot_expert, map and free agree, and each slot holds its expert."""
    used = {s: e for e, s in cache.slot_of.items()}
    assert len(used) == len(cache.slot_of)  # no slot shared by two experts
    assert sorted(cache.free) == [s for s in range(cache.capacity) if s not in used]
    assert cache.slot_expert.tolist() == [
        used.get(s, -1) for s in range(cache.capacity)
    ]
    assert cache.map.tolist() == [cache.slot_of.get(e, -1) for e in range(E)]
    assert cache.hot_cap + cache.win_cap == cache.capacity
    assert cache._hot_count == int(cache.slot_hot.sum()) <= cache.hot_cap
    assert not cache.slot_hot[cache.slot_expert < 0].any()
    for proj in ("gate_proj", "up_proj", "down_proj"):
        lin = getattr(glu, proj)
        for slots, field in zip(cache.resident[proj], ("weight", "scales", "biases")):
            if slots is None:
                continue
            assert slots.shape[0] == cache.capacity
            held = np.array(slots)[list(cache.slot_of.values())]
            assert np.array_equal(held, np.array(lin[field])[list(cache.slot_of)])


class TestSlotRelease:
    """A sized release keeps the hottest experts, and restore keeps them all."""

    def _switch(self, tmp_path, seed, n_layers=1, fraction=0.75):
        glus = [_make_glu(seed=seed + i) for i in range(n_layers)]
        tensors = {}
        for i, g in enumerate(glus):
            tensors.update(_glu_tensors(g, f"layers.{i}.experts.switch_glu"))
        _save_checkpoint(tmp_path, tensors)
        model = _MiniMoE(glus)
        assert apply_moe_expert_offload(model, tmp_path, fraction) == n_layers
        return model, glus

    @staticmethod
    def _count_reads(cache):
        reads = []
        inner = cache.disk.plan

        def spy(proj, field, e):
            if proj == "gate_proj" and field == "weight":
                reads.append(e)
            return inner(proj, field, e)

        cache.disk.plan = spy
        return reads

    def test_release_keeps_the_hottest_experts_without_reads(self, tmp_path):
        model, (glu,) = self._switch(tmp_path, seed=40)
        cache = model.layers[0].experts.switch_glu.cache
        assert (cache.capacity, cache.floor) == (24, 8)
        cache.ensure(mx.arange(24))
        hot = [1, 4, 6, 9, 13, 17, 20, 22, 23, 2, 11, 15]
        for _ in range(2):
            cache.ensure(mx.array(hot))
        reads = self._count_reads(cache)
        assert cache.release_slots(12) == 12 * cache.expert_bytes
        assert cache.capacity == 12
        assert sorted(cache.slot_of) == sorted(hot)
        assert reads == []
        _assert_slot_state(cache, glu)
        hits = cache.hits
        cache.ensure(mx.array(hot))
        assert (cache.hits - hits, reads) == (12, [])

    def test_in_place_release_frees_active_memory(self, tmp_path):
        model, _ = self._switch(tmp_path, seed=45)
        cache = model.layers[0].experts.switch_glu.cache
        cache.ensure(mx.arange(24))
        hot = cache.slot_expert[:12].tolist()
        cache.ensure(mx.array(hot))
        mx.eval(cache.map, cache.resident)
        mx.synchronize()
        mx.clear_cache()
        before = mx.get_active_memory()
        freed = cache.release_slots(12)
        mx.synchronize()
        mx.clear_cache()
        assert before - mx.get_active_memory() >= freed
        assert cache.slot_expert.tolist() == hot

    def test_restore_keeps_every_resident_expert(self, tmp_path):
        model, (glu,) = self._switch(tmp_path, seed=41)
        cache = model.layers[0].experts.switch_glu.cache
        cache.ensure(mx.arange(24))
        cache.release_slots(12)
        kept = dict(cache.slot_of)
        reads = self._count_reads(cache)
        assert cache.restore_slots() == 12 * cache.expert_bytes
        assert cache.capacity == 24
        assert cache.slot_of == kept  # same experts in the same slots
        assert sorted(cache.free) == list(range(12, 24))
        _assert_slot_state(cache, glu)
        # The new misses fill the free slots; no kept expert is evicted.
        new = [e for e in range(E) if e not in kept][:12]
        cache.ensure(mx.array(new))
        assert sorted(reads) == new
        assert set(kept) <= set(cache.slot_of) and not cache.free
        _assert_slot_state(cache, glu)
        assert cache.restore_slots() == 0

    def test_failed_resize_keeps_the_old_slots(self, tmp_path, monkeypatch):
        model, (glu,) = self._switch(tmp_path, seed=42)
        cache = model.layers[0].experts.switch_glu.cache
        cache.ensure(mx.arange(24))

        def fail(*arrays):
            raise RuntimeError("[metal::malloc] Unable to allocate")

        with monkeypatch.context() as m:
            m.setattr(mx, "eval", fail)
            with pytest.raises(RuntimeError):
                cache.release_slots(12)
        assert cache.capacity == 24
        _assert_slot_state(cache, glu)

    def test_sized_release_steps_cover_the_shortfall(self, tmp_path):
        """Each sized release takes the smallest quarter step of the slots above
        the floor that covers the shortfall, counting what was already given up."""
        model, _ = self._switch(tmp_path, seed=43, n_layers=2)
        caches = moe_offload_caches(model)
        for c in caches:
            c.ensure(mx.arange(24))
        b = caches[0].expert_bytes
        reclaims = []

        def release(need):
            freed = release_moe_offload_slots(caches, need, lambda: reclaims.append(1))
            return freed, [c.capacity for c in caches]

        assert release(0) == (0, [24, 24])
        assert releasable_moe_offload_bytes(caches) == 2 * 16 * b
        assert release(1) == (2 * 4 * b, [20, 20])  # 1/4 of the 16 above the floor
        assert len(reclaims) == 2  # once per cache that shrank
        assert release(2 * 4 * b + 1) == (2 * 8 * b, [12, 12])  # 3/4: 1/2 is short
        assert release(1) == (2 * 4 * b, [8, 8])  # 1/2 frees nothing more
        assert releasable_moe_offload_bytes(caches) == 0
        assert release(10**12) == (0, [8, 8])
        restore_moe_offload_slots(caches, lambda: reclaims.append(1))
        assert [c.capacity for c in caches] == [24, 24]
        assert len(reclaims) == 2 + 2 + 2 + 2
        assert release(10**12) == (2 * 16 * b, [8, 8])  # past every step: floor
        restore_moe_offload_slots(caches)
        assert release_moe_offload_slots(caches) == 2 * 16 * b  # unsized: floor

    def test_random_release_restore_matches_resident(self, tmp_path):
        """Releases and restores interleaved with decode and prefill calls keep
        the slot state consistent and every output equal to the resident model."""
        seed = 1  # Reaches every _resize path, partly empty caches included.
        model, (glu,) = self._switch(tmp_path, seed=44 + seed)
        ref_glu = _make_glu(seed=44 + seed)
        switch = model.layers[0].experts.switch_glu
        cache = switch.cache
        rng = np.random.default_rng(seed)
        mx.random.seed(seed)
        for _ in range(40):
            op = rng.integers(4)
            if op == 0:
                cache.release_slots(int(rng.integers(cache.floor, cache.capacity + 1)))
            elif op == 1:
                cache.restore_slots()
            else:
                n_tok = 1 if op == 2 else int(rng.integers(2, 40))
                x = mx.random.normal((1, n_tok, D))
                idx = mx.array(rng.integers(0, E, (1, n_tok, K)), dtype=mx.int32)
                got, ref = switch(x, idx), ref_glu(x, idx)
                mx.eval(got, ref)
                if n_tok * K < 64:  # unsorted kernel on both sides: bit-exact
                    assert bool(mx.array_equal(got, ref))
                else:
                    assert mx.allclose(got, ref, rtol=1e-4, atol=1e-5).item()
            _assert_slot_state(cache, glu)


class TestParallelFetch:
    """Misses are read off the calling thread; the cache state is not.

    The pool only produces bytes: slots, LRU order, eviction victims and the
    counters are still mutated serially on the calling thread, so a parallel
    run must be indistinguishable from a serial one.
    """

    @pytest.fixture(autouse=True)
    def _fresh_pool(self):
        _shutdown_io_pool()
        yield
        _shutdown_io_pool()

    def _wrap(self, tmp_path, glu, workers, monkeypatch, fraction=0.25):
        if workers is not None:
            monkeypatch.setattr(offload_module, "_IO_WORKERS", int(workers))
        _shutdown_io_pool()
        model = _MiniMoE([glu])
        assert apply_moe_expert_offload(model, tmp_path, fraction) == 1
        return model, model.layers[0].experts.switch_glu.cache

    def test_parallel_fetch_matches_serial_slots(self, tmp_path, monkeypatch):
        glu = _make_glu(seed=3)
        _save_checkpoint(tmp_path, _glu_tensors(glu, "layers.0.experts.switch_glu"))
        mx.random.seed(21)
        calls = [(mx.random.normal((2, 3, D)), _ri(2, 3, K)) for _ in range(5)]

        def run(workers):
            model, cache = self._wrap(tmp_path, glu, workers, monkeypatch)
            outs = [model(x, i) for x, i in calls]
            mx.eval(*outs)
            return cache, outs

        serial, out_serial = run("1")
        parallel, out_parallel = run("16")

        assert parallel.misses > parallel.capacity  # the pool actually ran
        assert bool(mx.array_equal(serial.map, parallel.map))
        for proj in ("gate_proj", "up_proj", "down_proj"):
            for a, b in zip(serial.resident[proj], parallel.resident[proj]):
                assert (a is None) == (b is None)
                if a is not None:
                    assert bool(mx.array_equal(a, b))
        for a, b in zip(out_serial, out_parallel):
            assert bool(mx.array_equal(a, b))

    def test_ensure_preserves_lru_order_and_counters(self, tmp_path, monkeypatch):
        glu = _make_glu(seed=4)
        _save_checkpoint(tmp_path, _glu_tensors(glu, "layers.0.experts.switch_glu"))
        mx.random.seed(11)
        # Up to 8 distinct experts per call over 8 slots: calls evict repeatedly
        seq = [_ri(4, K) for _ in range(12)]

        def run(workers):
            _, cache = self._wrap(tmp_path, glu, workers, monkeypatch)
            assert cache.capacity == 8
            for i in seq:
                cache.ensure(i)
            return cache

        serial, parallel = run("1"), run("12")
        assert list(serial.slot_of.items()) == list(parallel.slot_of.items())
        assert serial.free == parallel.free
        assert (serial.hits, serial.misses) == (parallel.hits, parallel.misses)
        assert serial.misses > serial.capacity

    @pytest.mark.parametrize("workers", ["1", "4"])
    def test_miss_never_evicts_a_hit_of_the_same_call(
        self, tmp_path, monkeypatch, workers
    ):
        """A hit with the lowest count stays resident through the same call's miss."""
        glu = _make_glu(seed=16)
        _save_checkpoint(tmp_path, _glu_tensors(glu, "layers.0.experts.switch_glu"))
        _, cache = self._wrap(tmp_path, glu, workers, monkeypatch)
        assert cache.capacity == 8
        cache.ensure(mx.arange(8, 16))
        for _ in range(2):  # Expert 8 keeps the lowest count after the next call
            cache.ensure(mx.arange(9, 16))
        read = CheckpointExpertStore.read
        reads = []

        def record(plan):
            reads.append(plan)
            return read(plan)

        monkeypatch.setattr(CheckpointExpertStore, "read", staticmethod(record))
        hits, misses = cache.hits, cache.misses
        cache.ensure(mx.array([0, 8]))
        assert (cache.hits - hits, cache.misses - misses) == (1, 1)
        assert 8 in cache.slot_of and 0 in cache.slot_of
        assert len(reads) == 9  # Expert 0 only: three projections x three fields
        assert cache.fetched_bytes == 9 * cache.expert_bytes

    def test_frequent_expert_outlives_one_off_misses(self, tmp_path, monkeypatch):
        """An expert routed every third step outlives one-off experts that would
        push it out of an LRU cache."""
        glu = _make_glu(seed=19)
        _save_checkpoint(tmp_path, _glu_tensors(glu, "layers.0.experts.switch_glu"))
        _, cache = self._wrap(tmp_path, glu, "4", monkeypatch)
        assert cache.capacity == 8
        others = iter(list(range(1, E)) * 4)
        for step in range(30):
            ids = [0] if step % 3 == 0 else []
            ids += [next(others) for _ in range(3)]
            cache.ensure(mx.array(ids))
        assert 0 in cache.slot_of  # Last routed 9 one-off experts ago

    @pytest.mark.parametrize("workers", ["1", "4"])
    @pytest.mark.parametrize("full", [False, True])
    def test_read_failure_preserves_cache_for_retry(
        self, tmp_path, monkeypatch, workers, full
    ):
        glu = _make_glu(seed=8)
        _save_checkpoint(tmp_path, _glu_tensors(glu, "layers.0.experts.switch_glu"))
        _, cache = self._wrap(tmp_path, glu, workers, monkeypatch)
        if full:
            cache.ensure(mx.arange(cache.capacity))
        before = list(cache.slot_of.items()), list(cache.free), cache.map.tolist()
        expert = cache.capacity
        plan = cache.disk.plan("gate_proj", "weight", expert)
        read = CheckpointExpertStore.read

        def fail_read(current):
            if current == plan:
                raise OSError("injected read failure")
            return read(current)

        with monkeypatch.context() as patch:
            patch.setattr(CheckpointExpertStore, "read", staticmethod(fail_read))
            with pytest.raises(OSError, match="injected read failure"):
                cache.ensure(mx.array([expert]))
        assert (list(cache.slot_of.items()), cache.free, cache.map.tolist()) == before
        cache.ensure(mx.array([expert]))
        slot = cache.slot_of[expert]
        for name in cache.projs:
            for field, actual in zip(
                ("weight", "scales", "biases"), cache.resident[name]
            ):
                assert bool(
                    mx.array_equal(actual[slot], getattr(glu, name)[field][expert])
                )

    def test_partial_write_failure_releases_slot(self, tmp_path, monkeypatch):
        glu = _make_glu(seed=9)
        _save_checkpoint(tmp_path, _glu_tensors(glu, "layers.0.experts.switch_glu"))
        _, cache = self._wrap(tmp_path, glu, "4", monkeypatch)
        cache.ensure(mx.arange(cache.capacity))
        resident = set(cache.slot_of)
        expert = cache.capacity
        plan = cache.disk.plan("gate_proj", "scales", expert)
        convert = CheckpointExpertStore.to_mx

        def fail_convert(current, raw):
            if current == plan:
                raise ValueError("injected conversion failure")
            return convert(current, raw)

        with monkeypatch.context() as patch:
            patch.setattr(CheckpointExpertStore, "to_mx", staticmethod(fail_convert))
            with pytest.raises(ValueError, match="injected conversion failure"):
                cache.ensure(mx.array([expert]))
        (victim,) = resident - set(cache.slot_of)
        assert expert not in cache.slot_of
        assert cache.map[expert].item() == cache.map[victim].item() == -1
        assert len(cache.free) == 1
        cache.ensure(mx.array([expert, victim]))
        for e in (expert, victim):
            slot = cache.slot_of[e]
            assert bool(
                mx.array_equal(
                    cache.resident["gate_proj"][0][slot], glu.gate_proj.weight[e]
                )
            )

    def test_single_expert_window_keeps_reads_on_pool(self, tmp_path, monkeypatch):
        glu = _make_glu(seed=10)
        _save_checkpoint(tmp_path, _glu_tensors(glu, "layers.0.experts.switch_glu"))
        _, cache = self._wrap(tmp_path, glu, "4", monkeypatch)
        monkeypatch.setattr(offload_module, "_io_batch", lambda: 1)
        read = CheckpointExpertStore.read
        threads = []

        def record(current):
            threads.append(threading.current_thread())
            return read(current)

        monkeypatch.setattr(CheckpointExpertStore, "read", staticmethod(record))
        cache.ensure(mx.arange(4))
        assert len(threads) == 4 * 9
        assert all(t is not threading.current_thread() for t in threads)

    def test_store_reads_are_thread_safe(self, tmp_path):
        glu = _make_glu(seed=6)
        _save_checkpoint(tmp_path, _glu_tensors(glu, "layers.0.experts.switch_glu"))
        store = CheckpointExpertStore(tmp_path)
        name = "layers.0.experts.switch_glu.gate_proj.weight"
        raws = {}

        def read(e):
            raws[e] = CheckpointExpertStore.read(store.plan_expert(name, e))

        threads = [threading.Thread(target=read, args=(e,)) for e in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(raws) == 8
        for e, raw in raws.items():  # mx stays on this thread
            got = CheckpointExpertStore.to_mx(store.plan_expert(name, e), raw)
            assert bool(mx.array_equal(got, glu.gate_proj["weight"][e]))

    def test_prefetch_batching_bounds_inflight(self, tmp_path, monkeypatch):
        """The pipeline may not hold more than a batch of experts' payloads:
        that bound is the only thing standing between reading ahead and
        buffering a whole layer's expert table in host memory."""
        glu = _make_glu(seed=7)
        _save_checkpoint(tmp_path, _glu_tensors(glu, "layers.0.experts.switch_glu"))
        monkeypatch.setattr(offload_module, "_io_batch", lambda: 4)
        real_read, real_to_mx = CheckpointExpertStore.read, CheckpointExpertStore.to_mx
        lock = threading.Lock()
        live = {"now": 0, "peak": 0}

        def counting_read(plan):  # a payload exists from here ...
            raw = real_read(plan)
            with lock:
                live["now"] += 1
                live["peak"] = max(live["peak"], live["now"])
            return raw

        def counting_to_mx(plan, raw):  # ... until it becomes an array
            with lock:
                live["now"] -= 1
            return real_to_mx(plan, raw)

        monkeypatch.setattr(CheckpointExpertStore, "read", staticmethod(counting_read))
        monkeypatch.setattr(
            CheckpointExpertStore, "to_mx", staticmethod(counting_to_mx)
        )
        _, cache = self._wrap(tmp_path, glu, "8", monkeypatch)
        assert _io_pool() is not None
        mx.random.seed(5)
        for _ in range(6):
            cache.ensure(_ri(4, K))
        assert cache.misses > cache.capacity
        assert live["peak"] <= 4 * 9  # batch x tensors per expert
        assert live["now"] == 0  # nothing left holding bytes

    def _record_calls(self, patch, meo, cache, order):
        """Log async_eval / eval / slot-write calls, with their arguments."""
        async_eval, sync_eval, install = mx.async_eval, mx.eval, cache._install

        def dispatch(*arrays):
            order.append(("dispatch", arrays))
            return async_eval(*arrays)

        def evaluate(*arrays):
            order.append(("eval", arrays))
            return sync_eval(*arrays)

        def write(e, *args, **kwargs):
            order.append(("write", e))
            return install(e, *args, **kwargs)

        patch.setattr(meo.mx, "async_eval", dispatch)
        patch.setattr(meo.mx, "eval", evaluate)
        patch.setattr(cache, "_install", write)

    def test_expert_major_prefill_reads_next_chunk_before_eval(
        self, tmp_path, monkeypatch
    ):
        """The next chunk's reads start before this chunk's eval; each expert is
        read once."""
        import omlx.patches.moe_expert_offload as meo

        glu = _make_glu(seed=18)
        _save_checkpoint(tmp_path, _glu_tensors(glu, "layers.0.experts.switch_glu"))
        model, cache = self._wrap(tmp_path, glu, "4", monkeypatch)
        w = model.layers[0].experts.switch_glu
        x, i = mx.random.normal((2, 60, D)), _ri(2, 60, K)
        ref = glu(x, i)
        mx.eval(ref)
        distinct = set(i.reshape(-1).tolist())
        assert len(distinct) > cache.capacity  # The expert-major path
        order, reads = [], []
        read_ahead, read = cache._read_ahead, CheckpointExpertStore.read

        def record_ahead(ids, limit):
            order.append(("ahead", list(ids)))
            return read_ahead(ids, limit)

        def record_read(plan):
            reads.append(plan)
            return read(plan)

        with monkeypatch.context() as patch:
            self._record_calls(patch, meo, cache, order)
            patch.setattr(cache, "_read_ahead", record_ahead)
            patch.setattr(CheckpointExpertStore, "read", staticmethod(record_read))
            out = w(x, i)
            mx.eval(out)
        assert mx.allclose(out, ref, rtol=1e-4, atol=1e-5).item()
        assert len(reads) == 9 * len(distinct)
        kinds = [kind for kind, _ in order]
        first = kinds.index("ahead")
        assert kinds.index("write") < first  # Chunk 0 is installed first
        assert kinds[first + 1] == "eval"  # Then its eval, after the read-ahead
        assert order.index(("write", order[first][1][0])) > first + 1

    def test_overlap_dispatches_gather_before_the_first_write(
        self, tmp_path, monkeypatch
    ):
        """Fetch/compute overlap on slow reads: the resident routes' gather is
        dispatched before any slot write and evaluated before the first one,
        the layer's output is dispatched last, and the output is bit-identical
        to the resident model either way. Keepalive pulses interleave while
        the reads are pending; they do not change the order of the three."""
        import time

        import omlx.patches.moe_expert_offload as meo

        glu = _make_glu(seed=12)
        _save_checkpoint(tmp_path, _glu_tensors(glu, "layers.0.experts.switch_glu"))
        x = mx.random.normal((1, 1, D))
        warm = mx.array([[[0, 1]]], dtype=mx.int32)  # experts 0, 1 resident
        idx = mx.array([[[0, 9]]], dtype=mx.int32)  # 0 hits, 9 misses
        ref = glu(x, idx)
        mx.eval(ref)
        read = meo.CheckpointExpertStore.read

        def slow_read(plan):
            time.sleep(0.01)
            return read(plan)

        def run(overlap):
            model, cache = self._wrap(tmp_path, glu, "4", monkeypatch)
            w = model.layers[0].experts.switch_glu
            w._overlap = overlap
            w(x, warm)
            order = []
            with monkeypatch.context() as patch:
                patch.setattr(
                    meo.CheckpointExpertStore, "read", staticmethod(slow_read)
                )
                self._record_calls(patch, meo, cache, order)
                out = w(x, idx)
            mx.eval(out)
            return out, order, (cache.hits, cache.misses)

        on, on_order, on_counts = run(True)
        off, off_order, off_counts = run(False)
        assert bool(mx.array_equal(ref, on)) and bool(mx.array_equal(ref, off))
        kinds = [kind for kind, _ in on_order]
        assert kinds[0] == "dispatch"  # the resident gather, first
        (y_hit,) = on_order[0][1]
        before_write = on_order[: kinds.index("write")]
        assert any(
            a is y_hit for kind, args in before_write if kind == "eval" for a in args
        )  # ... and evaluated before the first slot write
        assert on_order[-1][0] == "dispatch" and on_order[-1][1][0] is on  # output
        assert off_order == [("write", 9)]
        assert on_counts == off_counts == (1, 3)

    def test_overlap_keeps_the_serial_step_when_reads_are_fast(
        self, tmp_path, monkeypatch
    ):
        """Reads that land within the grace (page cache, fast storage) leave
        the step as it is with the overlap off: no gather before the write,
        no keepalive, no early dispatch, and the same bytes."""
        import omlx.patches.moe_expert_offload as meo

        monkeypatch.setattr(meo, "_OVERLAP_GRACE_S", 5.0)  # every read is fast
        glu = _make_glu(seed=15)
        _save_checkpoint(tmp_path, _glu_tensors(glu, "layers.0.experts.switch_glu"))
        x = mx.random.normal((1, 1, D))
        warm = mx.array([[[0, 1]]], dtype=mx.int32)
        idx = mx.array([[[0, 9]]], dtype=mx.int32)  # 0 hits, 9 misses
        ref = glu(x, idx)
        mx.eval(ref)

        def run(overlap):
            model, cache = self._wrap(tmp_path, glu, "4", monkeypatch)
            w = model.layers[0].experts.switch_glu
            w._overlap = overlap
            w(x, warm)
            order = []
            with monkeypatch.context() as patch:
                self._record_calls(patch, meo, cache, order)
                out = w(x, idx)
            mx.eval(out)
            return out, order

        on, on_order = run(True)
        off, off_order = run(False)
        assert bool(mx.array_equal(ref, on)) and bool(mx.array_equal(ref, off))
        assert on_order == off_order == [("write", 9)]

    def test_overlap_keeps_gpu_busy_while_reads_are_pending(
        self, tmp_path, monkeypatch
    ):
        """While the overlap path waits on slow reads it keeps submitting GPU
        work (the keepalive); the output stays bit-identical to the resident
        model, and with the overlap off nothing is submitted."""
        import time

        import omlx.patches.moe_expert_offload as meo

        glu = _make_glu(seed=14)
        _save_checkpoint(tmp_path, _glu_tensors(glu, "layers.0.experts.switch_glu"))
        x = mx.random.normal((1, 1, D))
        warm = mx.array([[[0, 1]]], dtype=mx.int32)
        idx = mx.array([[[0, 9]]], dtype=mx.int32)  # 0 hits, 9 misses
        ref = glu(x, idx)
        mx.eval(ref)
        read = meo.CheckpointExpertStore.read

        def slow_read(plan):
            time.sleep(0.02)
            return read(plan)

        def run(overlap):
            model, _ = self._wrap(tmp_path, glu, "4", monkeypatch)
            w = model.layers[0].experts.switch_glu
            w._overlap = overlap
            w(x, warm)
            submitted = []
            async_eval = mx.async_eval
            with monkeypatch.context() as patch:
                patch.setattr(
                    meo.CheckpointExpertStore, "read", staticmethod(slow_read)
                )
                patch.setattr(
                    meo.mx,
                    "async_eval",
                    lambda *a: (submitted.append(1), async_eval(*a))[1],
                )
                out = w(x, idx)
                mx.eval(out)
            return out, len(submitted)

        on, n_on = run(True)
        off, n_off = run(False)
        assert bool(mx.array_equal(ref, on)) and bool(mx.array_equal(ref, off))
        assert n_on > 2 + 5  # the gather and the output, plus pulses during the reads
        assert n_off == 0

    def test_overlap_matches_serial_cache_state(self, tmp_path, monkeypatch):
        """Overlap on and off are indistinguishable in everything but timing:
        outputs, slot contents, LRU order and counters, over decode steps that
        hit, miss and evict, whether the reads are slow (every step with a
        miss overlaps) or fast (every step stays serial). With the serial
        reader the overlap stays off."""
        import time

        import omlx.patches.moe_expert_offload as meo

        glu = _make_glu(seed=13)
        _save_checkpoint(tmp_path, _glu_tensors(glu, "layers.0.experts.switch_glu"))
        mx.random.seed(17)
        steps = [(mx.random.normal((2, 1, D)), _ri(2, 1, K)) for _ in range(6)]
        refs = [glu(x, i) for x, i in steps]
        mx.eval(*refs)
        read = meo.CheckpointExpertStore.read

        def slow_read(plan):
            time.sleep(0.003)
            return read(plan)

        def run(overlap, workers, slow=False):
            model, cache = self._wrap(tmp_path, glu, workers, monkeypatch)
            w = model.layers[0].experts.switch_glu
            w._overlap = overlap
            dispatched = []
            async_eval = mx.async_eval
            outs = []
            with monkeypatch.context() as patch:
                if slow:
                    patch.setattr(
                        meo.CheckpointExpertStore, "read", staticmethod(slow_read)
                    )
                else:
                    patch.setattr(meo, "_OVERLAP_GRACE_S", 5.0)
                patch.setattr(
                    meo.mx,
                    "async_eval",
                    lambda *a: (dispatched.append(1), async_eval(*a))[1],
                )
                for x, i in steps:  # one step evaluated before the next
                    out = w(x, i)
                    mx.eval(out)
                    outs.append(out)
            return cache, outs, len(dispatched)

        serial, out_serial, n_serial = run(False, "8", slow=True)
        overlap, out_overlap, n_overlap = run(True, "8", slow=True)
        fast, out_fast, n_fast = run(True, "8")
        _, out_one, n_one = run(True, "1", slow=True)
        assert n_serial == n_fast == n_one == 0 and n_overlap > 0
        assert overlap.misses > overlap.capacity  # evictions happened
        for ref, *gots in zip(refs, out_serial, out_overlap, out_fast, out_one):
            for got in gots:
                assert bool(mx.array_equal(ref, got))
        for other in (overlap, fast):
            assert list(serial.slot_of.items()) == list(other.slot_of.items())
            assert serial.free == other.free
            assert (serial.hits, serial.misses) == (other.hits, other.misses)
            assert bool(mx.array_equal(serial.map, other.map))
            for proj in serial.projs:
                for a, b in zip(serial.resident[proj], other.resident[proj]):
                    if a is not None:
                        assert bool(mx.array_equal(a, b))


@pytest.mark.slow
class TestRealGeometry:
    """gemma-26B expert geometry: where the sorted kernel is presentation-
    invariant, so even the sorted prefill path is bit-exact."""

    E, D, INTER, K, GROUP = 128, 2816, 704, 8, 64

    @pytest.fixture(scope="class")
    def setup(self, tmp_path_factory):
        tmp = tmp_path_factory.mktemp("real_geom")
        glu = _make_glu(seed=42, e=self.E, d=self.D, inter=self.INTER, group=self.GROUP)
        _save_checkpoint(tmp, _glu_tensors(glu, "layers.0.experts.switch_glu"))
        return tmp, glu

    def _fresh(self, setup, fraction):
        tmp, glu = setup
        model = _MiniMoE([glu])
        n = apply_moe_expert_offload(model, tmp, fraction)
        assert n == 1
        return model, model.layers[0].experts.switch_glu, glu

    def test_sorted_prefill_bit_exact_at_full_residency(self, setup):
        _, wrapped, glu = self._fresh(setup, 1.0)
        x = mx.random.normal((2, 40, self.D))
        i = _ri(2, 40, self.K, e=self.E)
        ref, got = glu(x, i), wrapped(x, i)
        mx.eval(ref, got)
        assert bool(mx.array_equal(ref, got))

    def test_quarter_residency_rounding_bounded(self, setup):
        _, wrapped, glu = self._fresh(setup, 0.25)
        x = mx.random.normal((2, 64, self.D))
        i = _ri(2, 64, self.K, e=self.E)
        ref, got = glu(x, i), wrapped(x, i)
        mx.eval(ref, got)
        assert float(mx.abs(ref - got).max()) < 2e-2

    def test_decode_bit_exact_at_quarter_residency(self, setup):
        _, wrapped, glu = self._fresh(setup, 0.25)
        x = mx.random.normal((8, 1, self.D))
        i = _ri(8, 1, self.K, e=self.E)
        ref, got = glu(x, i), wrapped(x, i)
        mx.eval(ref, got)
        assert bool(mx.array_equal(ref, got))

    def test_overlapped_decode_bit_exact(self, setup, monkeypatch):
        """Slow reads split mixed decode steps into a resident and a missing
        gather; at real dimensions every row still matches the resident
        model's single gather."""
        import time

        import omlx.patches.moe_expert_offload as meo

        read = meo.CheckpointExpertStore.read

        def slow_read(plan):
            time.sleep(0.002)
            return read(plan)

        monkeypatch.setattr(meo.CheckpointExpertStore, "read", staticmethod(slow_read))
        _, wrapped, glu = self._fresh(setup, 0.25)
        split = []
        glu_routes = wrapped._glu_routes
        monkeypatch.setattr(
            wrapped, "_glu_routes", lambda *a: (split.append(1), glu_routes(*a))[1]
        )
        mx.random.seed(5)
        for _ in range(6):  # 16 routes a step over 32 resident slots: hits and misses
            x = mx.random.normal((2, 1, self.D))
            i = _ri(2, 1, self.K, e=self.E)
            ref, got = glu(x, i), wrapped(x, i)
            mx.eval(ref, got)
            assert bool(mx.array_equal(ref, got))
        assert split  # the split path ran


def test_capacity_uses_checkpoint_routing_top_k(tmp_path):
    import json

    glu = _make_glu()
    _save_checkpoint(tmp_path, _glu_tensors(glu, "layers.0.experts.switch_glu"))
    (tmp_path / "config.json").write_text(json.dumps({"num_experts_per_tok": 10}))
    model = _MiniMoE([glu])
    apply_moe_expert_offload(model, tmp_path, .125)
    wrapped = model.layers[0].experts.switch_glu
    assert wrapped.cache.capacity == 10
    x = mx.random.normal((1, 1, D))
    indices = mx.arange(10).reshape(1, 1, 10)
    np_result = wrapped(x, indices)
    reference = glu(x, indices)
    mx.eval(np_result, reference)
    assert bool(mx.array_equal(np_result, reference))


@pytest.mark.parametrize("length,batch", [(1, 1), (32, 1), (8, 2)])
def test_qwen38_flash_next_routing_and_eviction(tmp_path, length, batch):
    """Exercise Qwen4-Exp's actual MoE block, including its shared expert."""
    import copy
    import json
    from types import SimpleNamespace

    from omlx.patches.mlx_vlm_qwen4_exp_compat import (
        apply_mlx_vlm_qwen4_exp_compat_patch,
    )

    apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp.language import Qwen3_5MoeSparseMoeBlock

    mx.random.seed(42)
    config = SimpleNamespace(
        hidden_size=64,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        num_experts=512,
        num_experts_per_tok=10,
        norm_topk_prob=True,
    )
    model = nn.Module()
    model.language_model = nn.Module()
    model.language_model.model = nn.Module()
    layer = nn.Module()
    layer.mlp = Qwen3_5MoeSparseMoeBlock(config)
    model.language_model.model.layers = [layer]
    nn.quantize(layer.mlp.switch_mlp, group_size=32, bits=4)
    reference = copy.deepcopy(layer.mlp)
    _save_checkpoint(
        tmp_path,
        _glu_tensors(
            layer.mlp.switch_mlp, "language_model.model.layers.0.mlp.switch_mlp"
        ),
    )
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen4_exp",
                "text_config": vars(config),
            }
        )
    )
    assert apply_moe_expert_offload(model, tmp_path, 0.125) == 1
    cache = layer.mlp.switch_mlp.cache
    assert cache.capacity == 64
    for _ in range(5):
        x = mx.random.normal((batch, length, 64))
        expected, actual = reference(x), layer.mlp(x)
        mx.eval(expected, actual)
        assert mx.allclose(actual, expected, rtol=1e-4, atol=1e-5).item()
        assert len(cache.slot_of) <= 64
    if length > 1:
        assert cache.misses > cache.capacity


@pytest.mark.parametrize("mtp_resident", [False, True])
def test_mtp_resident_keeps_native_head_unwrapped(tmp_path, mtp_resident):
    """Qwen4-Exp Lightning MTP: the ``mtp.*`` head stays resident and priced."""
    backbone, head = _make_glu(0), _make_glu(1)
    model = _MiniMoE([backbone])
    model.mtp = _MiniMoE([head])
    _save_checkpoint(
        tmp_path,
        {
            **_glu_tensors(backbone, "layers.0.experts.switch_glu"),
            **_glu_tensors(head, "mtp.layers.0.experts.switch_glu"),
        },
    )
    full = (tmp_path / "model.safetensors").stat().st_size
    streamed = estimate_offload_admission_bytes(tmp_path, full, 0.25)
    priced = estimate_offload_admission_bytes(
        tmp_path, full, 0.25, mtp_resident=mtp_resident
    )

    wrapped = apply_moe_expert_offload(model, tmp_path, 0.25, mtp_resident=mtp_resident)

    assert wrapped == (1 if mtp_resident else 2)
    assert isinstance(model.layers[0].experts.switch_glu, OffloadSwitchGLU)
    assert (model.mtp.layers[0].experts.switch_glu is head) is mtp_resident
    assert (priced > streamed) is mtp_resident


@pytest.mark.parametrize("latent", [None, 32])
def test_nemotron_h_streams_two_projection_experts(tmp_path, latent):
    config = {
        "model_type": "nemotron_h",
        "vocab_size": 64,
        "hidden_size": 64,
        "intermediate_size": 64,
        "max_position_embeddings": 128,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "attention_bias": False,
        "mamba_num_heads": 4,
        "mamba_head_dim": 32,
        "mamba_proj_bias": False,
        "ssm_state_size": 32,
        "conv_kernel": 4,
        "n_groups": 1,
        "mlp_bias": False,
        "layer_norm_epsilon": 1e-5,
        "use_bias": False,
        "use_conv_bias": True,
        "hybrid_override_pattern": "ME*E",
        "moe_intermediate_size": 64,
        "moe_shared_expert_intermediate_size": 64,
        "moe_latent_size": latent,
        "n_group": 1,
        "topk_group": 1,
        "n_routed_experts": E,
        "n_shared_experts": 1,
        "num_experts_per_tok": K,
        "norm_topk_prob": True,
        "routed_scaling_factor": 2.5,
        "quantization": {"group_size": GROUP, "bits": 4},
    }
    mx.random.seed(7)
    model = nemotron_h.Model(nemotron_h.ModelArgs.from_dict(config))
    moe = [model.backbone.layers[i].mixer for i in (1, 3)]
    for block in moe:
        block.gate.weight = mx.random.normal(block.gate.weight.shape)
        nn.quantize(block.switch_mlp, group_size=GROUP, bits=4)
    _save_checkpoint(tmp_path, dict(tree_flatten(model.parameters())))
    (tmp_path / "config.json").write_text(json.dumps(config))
    expert_bytes = sum(
        a.nbytes for m in moe for _, a in tree_flatten(m.switch_mlp.parameters())
    )
    prompt, token = mx.arange(48)[None], mx.array([[5]])

    def run():
        cache = model.make_cache()
        logits = [model(prompt, cache=cache), model(token, cache=cache)]
        mx.eval(logits)
        return logits

    expected = run()
    assert moe_offload_compatibility(tmp_path) == (True, "")
    assert (
        estimate_offload_admission_bytes(tmp_path, 10**9, 0.25)
        == 10**9 - expert_bytes * 3 // 4
    )
    assert apply_moe_expert_offload(model, tmp_path, 0.25) == 2
    prefill, decode = run()
    assert moe[0].switch_mlp.cache.misses > moe[0].switch_mlp.cache.capacity
    assert mx.allclose(prefill, expected[0], rtol=1e-4, atol=1e-5).item()
    assert mx.allclose(decode, expected[1], rtol=1e-4, atol=1e-5).item()

    config["hybrid_override_pattern"] = "M-*-"
    (tmp_path / "config.json").write_text(json.dumps(config))
    assert not moe_offload_compatibility(tmp_path)[0]


def _offloaded_switch(tmp_path, glu, fraction):
    _save_checkpoint(tmp_path, _glu_tensors(glu, "layers.0.experts.switch_glu"))
    model = _MiniMoE([glu])
    apply_moe_expert_offload(model, tmp_path, fraction)
    return model.layers[0].experts.switch_glu


def test_over_capacity_prefill_runs_resident_experts_first(tmp_path):
    glu = _make_glu(seed=34, d=256, inter=256, group=64)
    switch = _offloaded_switch(tmp_path, glu, 0.5)
    cache = switch.cache
    indices = mx.tile(mx.arange(E), 4).reshape(1, -1, K)
    x = mx.random.normal((1, indices.shape[1], 256)).astype(mx.bfloat16)
    first = switch(x, indices)
    mx.eval(first)
    # High ids stay resident; ascending order would evict them first.
    misses = cache.misses
    second = switch(x, indices)
    mx.eval(second)
    assert cache.misses - misses == E - cache.capacity
    assert bool(mx.array_equal(first, second))


def test_packed_route_chunks_cover_routes_within_capacity():
    rng = np.random.default_rng(81)
    for capacity in (8, 16, 128):
        for i in range(300):
            counts = rng.integers(1, 2 + i % 400, size=capacity * 2)
            starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
            chunks = _expert_route_chunks(starts, int(counts.sum()), capacity)
            assert chunks[0][0] == 0 and chunks[-1][1] == counts.sum()
            assert all(a[1] == b[0] for a, b in zip(chunks, chunks[1:]))
            for begin, end in chunks:
                first, last = np.searchsorted(starts, [begin, end - 1], side="right")
                assert last - first < capacity


def test_packed_prefill_chunks_match_whole_expert_chunks(tmp_path, monkeypatch):
    glu = _make_glu(seed=71, d=256, inter=256, group=64)
    # 32 experts x 10 routes at capacity 16: the chunks split experts 12 and 25.
    indices = mx.tile(mx.arange(E), 10).reshape(1, -1, K)
    x = mx.random.normal((1, indices.shape[1], 256)).astype(mx.bfloat16)
    packed = []

    def spy(starts, n_routes, capacity):
        packed.append(_expert_route_chunks(starts, n_routes, capacity))
        return packed[-1]

    def whole(starts, n_routes, capacity):
        cuts = starts[::capacity].tolist() + [n_routes]
        return list(zip(cuts[:-1], cuts[1:]))

    outputs = []
    for partition in (spy, whole):
        monkeypatch.setattr(offload_module, "_expert_route_chunks", partition)
        switch = _offloaded_switch(tmp_path, glu, 0.5)
        out = switch(x, indices)
        mx.eval(out)
        outputs.append(out)
    assert packed == [[(0, 128), (128, 256), (256, 320)]]
    assert bool(mx.array_equal(*outputs))


staging_native = pytest.mark.skipif(
    not HAS_MLX or not offload_module.STAGING_AVAILABLE,
    reason="native MoE staging not built",
)


@staging_native
@pytest.mark.parametrize("buffers", [9, 90])
def test_staging_matches_bytes_transport(tmp_path, monkeypatch, buffers):
    """Staged and bytes reads give the same output and cache state, mixed or not."""
    glu = _make_glu(seed=34)
    _save_checkpoint(tmp_path, _glu_tensors(glu, "layers.0.experts.switch_glu"))
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen4_exp"}))
    mx.random.seed(37)
    calls = [
        (mx.random.normal((1, 1, D)), mx.array([[[i % E, (i + 9) % E, (i + 17) % E]]]))
        for i in range(12)
    ]

    def run(staged):
        monkeypatch.setattr(offload_module, "STAGING_AVAILABLE", staged)
        _shutdown_io_pool()
        model = _MiniMoE([glu])
        assert apply_moe_expert_offload(model, tmp_path, 0.25) == 1
        switch = model.layers[0].experts.switch_glu
        cache = switch.cache
        staging = cache.disk._store._staging
        assert (staging is not None) == staged
        if staging is not None:
            sizes = [p.nbytes for e in range(10) for _, _, p in cache._plans(e)]
            staging.sizes = sizes[:buffers]
        outs = []
        for x, indices in calls:
            out = switch(x, indices)
            mx.eval(out)
            outs.append(np.array(out).tobytes())
        state = (
            dict(cache.slot_of),
            list(cache.free),
            cache.hits,
            cache.misses,
            np.array(cache.map).tolist(),
            [
                np.array(a.view(mx.uint8)).tobytes()
                for triple in cache.resident.values()
                for a in triple
                if a is not None
            ],
        )
        if staging is None:
            return outs, state, None
        del model, switch, cache
        mx.synchronize()
        gc.collect()
        return outs, state, staging.pool.stats()

    reference = run(False)
    outs, state, stats = run(True)
    assert (outs, state) == reference[:2]
    assert stats["reads"] > 0 and stats["busy"] == 0
    assert (stats["fallbacks"] > 0) == (buffers == 9)


@staging_native
def test_staging_lease_outlives_lazy_graph(tmp_path):
    raw = bytes(range(64))
    path = tmp_path / "raw"
    path.write_bytes(raw)
    with path.open("rb") as f:
        plan = offload_module._ReadPlan(f.fileno(), 0, 64, np.uint8, None, (64,))
        staging = Staging(
            [64], CheckpointExpertStore.read, CheckpointExpertStore.to_mx
        ).for_owner()
        with pytest.raises(OSError, match="short read"):
            staging.read(plan._replace(offset=32))
        assert staging.pool.stats()["busy"] == 0

        with ThreadPoolExecutor(max_workers=1) as pool:
            payload = pool.submit(staging.read, plan).result()
        lazy = mx.concatenate([staging.to_mx(plan, payload)] * 2)
        del payload
        gc.collect()
        assert staging.pool.stats()["busy"] == 1
        assert isinstance(staging.read(plan), bytes)  # an occupied pool never waits
        assert np.array(lazy).tobytes() == raw * 2
        del lazy
        mx.synchronize()
        gc.collect()
        assert staging.pool.stats()["busy"] == 0


class TestZipfianTwoTierCache:
    """Two-tier hot/cold slot partitioning and frequency-weighted prefill."""

    def test_prefill_weights_route_frequency_and_keeps_hot_experts(self, tmp_path):
        glu = _make_glu(seed=51)
        switch = _offloaded_switch(tmp_path, glu, 0.5)
        cache = switch.cache
        assert (cache.capacity, cache.hot_cap, cache.win_cap) == (16, 8, 8)
        # Low-id experts 0..15 are hot (20 routes each); high-id 16..31 are
        # cold (1 route each).
        hot_routes = [e for e in range(16) for _ in range(20)]
        cold_routes = list(range(16, 32))
        flat = hot_routes + cold_routes
        indices = mx.array(flat, dtype=mx.int32).reshape(1, len(flat) // K, K)
        x = mx.random.normal((1, indices.shape[1], D))
        ref_pf = glu(x, indices)
        got_pf = switch(x, indices)
        mx.eval(ref_pf, got_pf)
        assert mx.allclose(got_pf, ref_pf, rtol=1e-4, atol=1e-5).item()
        assert cache.score_slow[0] > cache.score_slow[16] * 5.0
        assert set(cache.slot_of) == set(range(16))
        _assert_slot_state(cache, glu)

        # Decode on hot experts hits with zero misses and stays bit-exact.
        misses_before = cache.misses
        xd = mx.random.normal((1, 1, D))
        for e in range(0, 16, K):
            idx_d = mx.array([[[e, e + 1]]], dtype=mx.int32)
            ref_d, got_d = glu(xd, idx_d), switch(xd, idx_d)
            mx.eval(ref_d, got_d)
            assert bool(mx.array_equal(ref_d, got_d))
        assert cache.misses == misses_before

    def test_warm_prefill_streams_cold_experts_without_evicting_hot_tier(
        self, tmp_path
    ):
        glu = _make_glu(seed=52)
        switch = _offloaded_switch(tmp_path, glu, 0.5)
        cache = switch.cache
        # Build a warm cache: 0..7 strongly hot, 8..15 moderately hot,
        # 16..31 cold.
        flat = (
            [e for e in range(8) for _ in range(30)]
            + [e for e in range(8, 16) for _ in range(10)]
            + list(range(16, 32))
        )
        indices = mx.array(flat, dtype=mx.int32).reshape(1, len(flat) // K, K)
        x = mx.random.normal((1, indices.shape[1], D))
        first = switch(x, indices)
        mx.eval(first)
        assert set(range(8)) <= set(cache.slot_of)

        # Second over-capacity prefill touches all 32 experts: cold experts stream
        # through win_cap with zero extra reads and without evicting 0..7.
        misses_before = cache.misses
        ref = glu(x, indices)
        second = switch(x, indices)
        mx.eval(ref, second)
        assert mx.allclose(second, ref, rtol=1e-4, atol=1e-5).item()
        assert cache.misses - misses_before == E - cache.capacity
        assert set(range(8)) <= set(cache.slot_of)
        _assert_slot_state(cache, glu)

        misses_decode = cache.misses
        xd = mx.random.normal((1, 1, D))
        for e in range(0, 8, K):
            idx_d = mx.array([[[e, e + 1]]], dtype=mx.int32)
            ref_d, got_d = glu(xd, idx_d), switch(xd, idx_d)
            mx.eval(ref_d, got_d)
            assert bool(mx.array_equal(ref_d, got_d))
        assert cache.misses == misses_decode

    def test_decode_scan_resistance_and_topic_shift_promotion(self, tmp_path):
        glu = _make_glu(seed=53)
        switch = _offloaded_switch(tmp_path, glu, 0.5)
        cache = switch.cache
        # Pin 0..7 in the hot tier and fill 8..15 in the cold window.
        for _ in range(12):
            cache.ensure(mx.arange(8, dtype=mx.int32))
        cache.ensure(mx.arange(8, 16, dtype=mx.int32))
        hot_pinned = {
            int(cache.slot_expert[s]) for s in np.flatnonzero(cache.slot_hot)
        }
        assert hot_pinned == set(range(8))

        # Stream 16 distinct cold one-hit wonders; none may evict 0..7.
        for e in range(16, 32):
            cache.ensure(mx.array([e], dtype=mx.int32))
        assert set(range(8)) <= set(cache.slot_of)
        _assert_slot_state(cache, glu)

        # Topic shift: repeatedly route expert 28 until it promotes to the hot tier.
        for _ in range(20):
            cache.ensure(mx.array([28], dtype=mx.int32))
        assert 28 in cache.slot_of
        assert bool(cache.slot_hot[cache.slot_of[28]])
        _assert_slot_state(cache, glu)

    @pytest.mark.parametrize(
        "n_experts,fraction,want_cap,want_hot",
        [
            (32, 1.0, 32, 0),
            (32, 0.25, 8, 0),
            (10, 0.5, 8, 0),
            (10, 0.9, 9, 1),
            (128, 0.5, 64, 48),
        ],
    )
    def test_two_tier_edge_capacities_bit_exact(
        self, tmp_path, n_experts, fraction, want_cap, want_hot
    ):
        glu = _make_glu(seed=54, e=n_experts)
        switch = _offloaded_switch(tmp_path, glu, fraction)
        cache = switch.cache
        assert cache.capacity == want_cap
        assert cache.hot_cap == want_hot
        assert cache.win_cap == want_cap - want_hot

        mx.random.seed(55)
        for _ in range(8):
            x = mx.random.normal((1, 1, D))
            idx = _ri(1, 1, K, e=n_experts)
            ref, got = glu(x, idx), switch(x, idx)
            mx.eval(ref, got)
            assert bool(mx.array_equal(ref, got))
        assert cache._hot_count == int(cache.slot_hot.sum()) <= cache.hot_cap
        assert not cache.slot_hot[cache.slot_expert < 0].any()
        if fraction == 1.0:
            cache.ensure(mx.arange(n_experts, dtype=mx.int32))
            assert cache.warm
            cache.release_slots(16)
            assert (cache.capacity, cache.hot_cap, cache.win_cap) == (16, 8, 8)
            assert cache._hot_count == int(cache.slot_hot.sum()) == 8

    def test_slow_decay_and_bounded_prefill_allow_topic_shift(self, tmp_path):
        glu = _make_glu(seed=55)
        switch = _offloaded_switch(tmp_path, glu, 0.5)
        cache = switch.cache
        cache.ensure(mx.array([0], dtype=mx.int32))
        for _ in range(64):
            cache.ensure(mx.array([1], dtype=mx.int32))
        assert cache.score_slow[0] == pytest.approx(0.85, rel=1e-5)

        # Repeated prefill chunks stay bounded and do not freeze the hot tier.
        cache.ensure(mx.arange(16, dtype=mx.int32))
        hist_a = np.zeros(E, dtype=np.int64)
        hist_a[:8] = 100
        for _ in range(100):
            cache._score_prefill(hist_a)
        assert float(cache.score_slow[0]) <= 1.0 / (1.0 - 0.85) + 1e-4

        hist_b = np.zeros(E, dtype=np.int64)
        hist_b[16:24] = 100
        for _ in range(15):
            cache._score_prefill(hist_b)
        cache.ensure(mx.arange(16, 24, dtype=mx.int32))
        promoted = {
            int(cache.slot_expert[s]) for s in np.flatnonzero(cache.slot_hot)
        }
        assert promoted == set(range(16, 24))
        _assert_slot_state(cache, glu)

    def test_zero_histogram_and_empty_forward_stay_finite(self, tmp_path):
        glu = _make_glu(seed=56)
        switch = _offloaded_switch(tmp_path, glu, 0.5)
        cache = switch.cache
        cache._score_prefill(np.zeros(E, dtype=np.int64))
        assert np.isfinite(cache.score).all() and np.isfinite(cache.score_slow).all()
        assert float(cache.score.max()) == 0.0
        assert float(cache.score_slow.max()) == 0.0

        out = switch(mx.zeros((1, 0, D)), mx.zeros((1, 0, K), dtype=mx.int32))
        mx.eval(out)
        assert out.shape == (1, 0, K, D)
        assert np.isfinite(cache.score).all() and np.isfinite(cache.score_slow).all()
        _assert_slot_state(cache, glu)

    def test_protected_exceeding_win_cap_falls_back_to_hot_tier(self, tmp_path):
        glu = _make_glu(seed=57)
        switch = _offloaded_switch(tmp_path, glu, 0.5)
        cache = switch.cache
        for _ in range(12):
            cache.ensure(mx.arange(8, dtype=mx.int32))
        cache.ensure(mx.arange(8, 16, dtype=mx.int32))
        assert {
            int(cache.slot_expert[s]) for s in np.flatnonzero(cache.slot_hot)
        } == set(range(8))

        # Protect all 8 cold experts + hot 0..3 while fetching 2 misses (16, 17).
        req = list(range(8, 16)) + [0, 1, 2, 3, 16, 17]
        cache.ensure(mx.array(req, dtype=mx.int32))
        assert set(req) <= set(cache.slot_of)
        evicted = set(range(4, 8)) - set(cache.slot_of)
        assert len(evicted) == 2
        _assert_slot_state(cache, glu)

    def test_warm_disjoint_prefill_preserves_hot_tier(self, tmp_path):
        n_experts = 40
        glu = _make_glu(seed=58, e=n_experts)
        switch = _offloaded_switch(tmp_path, glu, 0.4)
        cache = switch.cache
        assert (cache.capacity, cache.hot_cap, cache.win_cap) == (16, 8, 8)
        for _ in range(15):
            cache.ensure(mx.arange(8, dtype=mx.int32))
        cache.ensure(mx.arange(8, 16, dtype=mx.int32))

        # Over-capacity prefill touching only non-resident experts (res_end == 0).
        flat = [e for e in range(16, n_experts) for _ in range(4)]
        indices = mx.array(flat, dtype=mx.int32).reshape(1, len(flat) // K, K)
        x = mx.random.normal((1, indices.shape[1], D))
        ref, got = glu(x, indices), switch(x, indices)
        mx.eval(ref, got)
        assert mx.allclose(got, ref, rtol=1e-4, atol=1e-5).item()
        assert set(range(8)) <= set(cache.slot_of)
        assert cache._hot_count == int(cache.slot_hot.sum()) == cache.hot_cap
        assert not cache.slot_hot[cache.slot_expert < 0].any()

    def test_partial_write_failure_after_evicting_hot_slot(
        self, tmp_path, monkeypatch
    ):
        glu = _make_glu(seed=59)
        switch = _offloaded_switch(tmp_path, glu, 0.5)
        cache = switch.cache
        for _ in range(12):
            cache.ensure(mx.arange(8, dtype=mx.int32))
        cache.ensure(mx.arange(8, 16, dtype=mx.int32))
        # Give expert 7 the lowest score among hot experts so it is the victim.
        cache.ensure(mx.arange(7, dtype=mx.int32))
        expert = 16
        plan = cache.disk.plan("gate_proj", "scales", expert)
        convert = CheckpointExpertStore.to_mx

        def fail_convert(current, raw):
            if current == plan:
                raise ValueError("injected hot-evict write failure")
            return convert(current, raw)

        # Protect all 8 cold experts + hot 0..6 so _reserve must evict hot 7.
        req = list(range(8, 16)) + list(range(7)) + [expert]
        with monkeypatch.context() as patch:
            patch.setattr(CheckpointExpertStore, "to_mx", staticmethod(fail_convert))
            with pytest.raises(ValueError, match="injected hot-evict write failure"):
                cache.ensure(mx.array(req, dtype=mx.int32))
        assert 7 not in cache.slot_of and expert not in cache.slot_of
        assert len(cache.free) == 1
        assert cache._hot_count == 7
        assert not cache.slot_hot[cache.free[0]]
        _assert_slot_state(cache, glu)

        cache.ensure(mx.array([expert], dtype=mx.int32))
        assert expert in cache.slot_of
        _assert_slot_state(cache, glu)

    def test_finish_reads_reconciles_hot_tier_and_slow_score(self, tmp_path):
        glu = _make_glu(seed=60)
        switch = _offloaded_switch(tmp_path, glu, 0.5)
        cache = switch.cache
        for _ in range(12):
            cache.ensure(mx.arange(8, dtype=mx.int32))
        cache.ensure(mx.arange(8, 16, dtype=mx.int32))
        assert cache._hot_count == 8

        # Simulate native load_routes evicting hot expert 0 into slot s0 with
        # cold miss 16 while also routing resident cold expert 8.
        s0 = cache.slot_of[0]
        s8 = cache.slot_of[8]
        new_experts = cache.slot_expert.tolist()
        new_experts[s0] = 16
        new_slot_of = {e: s for s, e in enumerate(new_experts)}
        new_map = mx.array([new_slot_of.get(e, -1) for e in range(E)], dtype=mx.int32)
        scores = cache.score.copy()
        scores[8] += 20.0
        scores[16] += 1.0
        slow_8_before = float(cache.score_slow[8])
        slow_16_before = float(cache.score_slow[16])
        update = ([], new_experts, new_slot_of, new_map)
        switch._finish_reads(
            mx.array([[s8, s0]], dtype=mx.int32),
            lambda: (scores.tobytes(), 1, 1, update, 0),
        )
        assert not cache.slot_hot[s0]
        assert bool(cache.slot_hot[s8])
        assert cache._hot_count == int(cache.slot_hot.sum()) == 8
        assert float(cache.score_slow[8]) == pytest.approx(slow_8_before + 1.0)
        assert float(cache.score_slow[16]) == pytest.approx(slow_16_before + 1.0)

        # Simulate native load_routes I/O error dropping a hot slot to -1 with
        # zeroed slots buffer: empty slot must not stay hot, and zeroed slots
        # must not credit score_slow.
        s1 = cache.slot_of[1]
        assert bool(cache.slot_hot[s1])
        err_experts = cache.slot_expert.tolist()
        err_experts[s1] = -1
        err_slot_of = {e: s for s, e in enumerate(err_experts) if e >= 0}
        err_map = mx.array([err_slot_of.get(e, -1) for e in range(E)], dtype=mx.int32)
        slot0_expert = int(cache.slot_expert[0])
        slow_slot0_before = float(cache.score_slow[slot0_expert])
        err_update = ([s1], err_experts, err_slot_of, err_map)
        with pytest.raises(OSError) as exc:
            switch._finish_reads(
                mx.zeros((1, 2), dtype=mx.int32),
                lambda: (scores.tobytes(), 0, 0, err_update, errno.EIO),
            )
        assert exc.value.errno == errno.EIO
        assert not cache.slot_hot[s1]
        assert not cache.slot_hot[cache.slot_expert < 0].any()
        assert cache._hot_count == int(cache.slot_hot.sum()) == 7
        assert float(cache.score_slow[slot0_expert]) == pytest.approx(slow_slot0_before)

        # M1 + Nit 2: with a vacant hot slot (_hot_count == 7 < 8), a 1-hit cold
        # miss routed first must NOT jump ahead of a warmer resident cold expert
        # (even one not routed in this step), and out-of-range slot sentinels are
        # ignored safely.
        warm_cold = next(
            int(cache.slot_expert[s])
            for s in np.flatnonzero((cache.slot_expert >= 0) & (~cache.slot_hot))
        )
        cache.score[warm_cold] = 50.0
        cache.score_slow[warm_cold] = 50.0
        miss_slot = cache.free[0]
        refill_experts = cache.slot_expert.tolist()
        refill_experts[miss_slot] = 17
        refill_slot_of = {e: s for s, e in enumerate(refill_experts) if e >= 0}
        refill_map = mx.array(
            [refill_slot_of.get(e, -1) for e in range(E)], dtype=mx.int32
        )
        refill_scores = cache.score.copy()
        refill_scores[17] = 1.0
        switch._finish_reads(
            mx.array([[miss_slot, -1, cache.capacity]], dtype=mx.int32),
            lambda: (
                refill_scores.tobytes(),
                0,
                1,
                ([], refill_experts, refill_slot_of, refill_map),
                0,
            ),
        )
        assert bool(cache.slot_hot[cache.slot_of[warm_cold]])
        assert not cache.slot_hot[miss_slot]
        assert cache._hot_count == int(cache.slot_hot.sum()) == 8

    def test_stream_cold_chunking_respects_pad_capacity(self):
        """M2: with cap=128 and win_cap=32, 96 cold experts (3..12 routes each)
        must stay in 3 whole chunks instead of splitting into 5 inflated ones."""
        counts = np.sort(np.random.default_rng(4).integers(3, 13, size=96))
        starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
        n_routes = int(counts.sum())
        without_pad = _expert_route_chunks(starts, n_routes, 32)
        with_pad = _expert_route_chunks(starts, n_routes, 32, pad_capacity=128)
        assert len(without_pad) == 5
        assert len(with_pad) == 3
        assert with_pad[0][0] == 0 and with_pad[-1][1] == n_routes

    def test_cold_over_capacity_prefill_avoids_hot_tier_inversion(self, tmp_path):
        """M3: cold over-capacity prefill must leave the hottest experts in
        hot_tier, mid-tier in cold_window, and coldest evicted even when score
        ratios are below promotion hysteresis."""
        n_experts = 24
        glu = _make_glu(seed=61, e=n_experts)
        switch = _offloaded_switch(tmp_path, glu, 16 / n_experts)
        cache = switch.cache
        assert (cache.capacity, cache.hot_cap, cache.win_cap) == (16, 8, 8)
        flat = (
            [e for e in range(8) for _ in range(100)]
            + [e for e in range(8, 16) for _ in range(102)]
            + [e for e in range(16, 24) for _ in range(104)]
        )
        indices = mx.array(flat, dtype=mx.int32).reshape(1, len(flat) // K, K)
        x = mx.random.normal((1, indices.shape[1], D))
        ref, got = glu(x, indices), switch(x, indices)
        mx.eval(ref, got)
        assert mx.allclose(got, ref, rtol=1e-4, atol=1e-5).item()
        hot_tier = {int(cache.slot_expert[s]) for s in np.flatnonzero(cache.slot_hot)}
        cold_window = {
            int(cache.slot_expert[s])
            for s in np.flatnonzero((cache.slot_expert >= 0) & (~cache.slot_hot))
        }
        assert hot_tier == set(range(16, 24))
        assert cold_window == set(range(8, 16))
        assert set(range(8)).isdisjoint(cache.slot_of)
        assert cache._hot_count == int(cache.slot_hot.sum()) == 8

    def test_native_load_routes_two_tier_eviction_fallback_and_decay(self, tmp_path):
        """M4 + B1 + M1: real compiled C++ load_routes enforces hot protection,
        slow_bias fallback ranking, descending-hotness refill, and slow decay."""
        if offload_module.load_routes is None:
            pytest.skip("native route reads not built")
        mx.random.seed(62)
        glu = SwitchGLU(512, 320, E)
        glu.set_dtype(mx.bfloat16)
        nn.quantize(glu, group_size=64, bits=4)
        _save_checkpoint(tmp_path, _glu_tensors(glu, "layers.0.experts.switch_glu"))
        model = _MiniMoE([glu])
        apply_moe_expert_offload(model, tmp_path, 0.5)
        switch = model.layers[0].experts.switch_glu
        cache = switch.cache
        assert (cache.capacity, cache.hot_cap, cache.win_cap) == (16, 8, 8)

        # Warm 0..15 resident; pin 0..7 in hot tier with low fast score and high
        # slow score, while cold window 8..15 has higher fast score and low slow
        # score. Without native hot protection, 0..7 would be evicted first.
        cache.ensure(mx.arange(16, dtype=mx.int32))
        mx.eval(cache.resident, cache.map)
        mx.synchronize()
        cache.slot_hot[:] = False
        for e in range(8):
            cache.slot_hot[cache.slot_of[e]] = True
        cache._hot_count = 8
        cache.score[:] = 0.0
        cache.score_slow[:] = 0.0
        cache.score[:8] = 0.5
        cache.score_slow[:8] = np.array(
            [40.0 + 2.0 * i for i in range(8)], dtype=np.float32
        )
        cache.score[8:16] = 5.0
        cache.score_slow[8:16] = 1.0
        cache._calls = 0

        # Invalid buffer sizes for hot/slow_bias must be rejected cleanly.
        with pytest.raises(ValueError, match="Invalid expert read layout"):
            offload_module.load_routes(
                mx.array([[[0, 1]]], dtype=mx.uint32),
                [cache.resident[n][f] for n, f in cache.fields],
                cache.slabs,
                cache.slot_expert.tolist(),
                cache.free,
                cache.score.tobytes(),
                1.0,
                hot=b"\x00",
            )
        with pytest.raises(ValueError, match="Invalid expert read layout"):
            offload_module.load_routes(
                mx.array([[[0, 1]]], dtype=mx.uint32),
                [cache.resident[n][f] for n, f in cache.fields],
                cache.slabs,
                cache.slot_expert.tolist(),
                cache.free,
                cache.score.tobytes(),
                1.0,
                slow_bias=b"\x00",
            )

        # 1) Cold misses 16..23 over real read_scope(True) decode steps must
        # evict only cold slots while keeping hot 0..7 resident and bit-exact.
        for pair in ([16, 17], [18, 19], [20, 21], [22, 23]):
            ids = mx.array([[pair]], dtype=mx.uint32)
            x = mx.random.normal((1, 1, 512)).astype(mx.bfloat16)
            with moe_verify_gather.read_scope(True):
                got = switch(x, ids)
            mx.eval(got)
            mx.synchronize()
            expected = glu(x, ids)
            mx.eval(expected)
            assert mx.array_equal(
                got.view(mx.uint16), expected.view(mx.uint16)
            ).item()
            assert set(range(8)) <= set(cache.slot_of)
            assert {
                int(cache.slot_expert[s]) for s in np.flatnonzero(cache.slot_hot)
            } == set(range(8))

        # 2) Native hot-tier fallback with slow_bias + M1 descending-hotness
        # refill: protect all 8 current cold slots so C++ load_routes must evict
        # from hot 0..7. Give hot expert 0 higher fast score (1.0) but low slow
        # score (2.0), and hot expert 1 lower fast score (0.1) but high slow
        # score (40.0): slow_bias must evict expert 0, NOT expert 1. Make one
        # protected cold expert much warmer so M1 refills the vacant hot slot
        # with it rather than with 1-hit miss 24 (placed first in routes).
        cold_now = [
            int(cache.slot_expert[s])
            for s in np.flatnonzero((cache.slot_expert >= 0) & (~cache.slot_hot))
        ]
        assert len(cold_now) == 8
        warm_cold = cold_now[-1]
        cache.score[0], cache.score_slow[0] = 1.0, 2.0
        cache.score[1], cache.score_slow[1] = 0.1, 40.0
        for e in range(2, 8):
            cache.score[e], cache.score_slow[e] = 5.0, 60.0
        for e in cold_now:
            cache.score[e], cache.score_slow[e] = 1.0, 1.0
        cache.score[warm_cold], cache.score_slow[warm_cold] = 6.0, 25.0
        cache.score[24], cache.score_slow[24] = 0.0, 0.0

        # 5 tokens x k=2 = 10 routes covering miss 24 first + all 8 cold slots.
        verify_routes = [
            [24, cold_now[0]],
            [cold_now[1], cold_now[2]],
            [cold_now[3], cold_now[4]],
            [cold_now[5], cold_now[6]],
            [cold_now[7], 2],
        ]
        ids_v = mx.array([verify_routes], dtype=mx.uint32)
        x_v = mx.random.normal((1, len(verify_routes), 512)).astype(mx.bfloat16)
        with moe_verify_gather.read_scope(True):
            got_v = switch(x_v, ids_v)
        mx.eval(got_v)
        mx.synchronize()
        exp_v = glu(x_v, ids_v)
        mx.eval(exp_v)
        assert mx.array_equal(got_v.view(mx.uint16), exp_v.view(mx.uint16)).item()
        assert 0 not in cache.slot_of
        assert 1 in cache.slot_of and bool(cache.slot_hot[cache.slot_of[1]])
        assert 24 in cache.slot_of and not cache.slot_hot[cache.slot_of[24]]
        assert bool(cache.slot_hot[cache.slot_of[warm_cold]])
        assert cache._hot_count == int(cache.slot_hot.sum()) == 8

        # 3) _SLOW_SCORE_DECAY_EVERY firing across _finish_reads.
        cache._calls = offload_module._SLOW_SCORE_DECAY_EVERY - 1
        slow_before = cache.score_slow.copy()
        ids_d = mx.array([[[1, 2]]], dtype=mx.uint32)
        x_d = mx.random.normal((1, 1, 512)).astype(mx.bfloat16)
        with moe_verify_gather.read_scope(True):
            got_d = switch(x_d, ids_d)
        mx.eval(got_d)
        mx.synchronize()
        assert cache._calls == offload_module._SLOW_SCORE_DECAY_EVERY
        assert float(cache.score_slow[3]) == pytest.approx(
            float(slow_before[3]) * offload_module._SLOW_SCORE_DECAY, rel=1e-5
        )
        assert float(cache.score_slow[1]) == pytest.approx(
            (float(slow_before[1]) + 1.0) * offload_module._SLOW_SCORE_DECAY, rel=1e-5
        )

    def test_native_load_routes_relu2_two_tier_protection(self, tmp_path):
        """M4 + B1: OffloadSwitchReLU2 uses the shared native load_routes path
        with hot-tier protection and stays bit-exact against SwitchClampedReLU2MLP."""
        if offload_module.load_routes is None:
            pytest.skip("native route reads not built")
        from omlx.patches.mistral_large5.moe import SwitchClampedReLU2MLP
        from omlx.patches.moe_expert_offload import OffloadSwitchReLU2, _GLUStoreView

        mx.random.seed(63)
        mlp = SwitchClampedReLU2MLP(D, INTER, E, clamp_scale=7.0)
        nn.quantize(mlp, group_size=GROUP, bits=4)
        tensors = {}
        for proj in ("w1", "w2"):
            lin = getattr(mlp, proj)
            for field in ("weight", "scales", "biases"):
                if lin.get(field) is not None:
                    tensors[f"mlp.{proj}.{field}"] = lin[field]
        _save_checkpoint(tmp_path, tensors)
        store = CheckpointExpertStore(tmp_path)
        switch = OffloadSwitchReLU2(mlp, 16, _GLUStoreView(store, "mlp"), floor=8)
        cache = switch.cache
        assert (cache.capacity, cache.hot_cap, cache.win_cap) == (16, 8, 8)

        cache.ensure(mx.arange(16, dtype=mx.int32))
        mx.eval(cache.resident, cache.map)
        mx.synchronize()
        cache.slot_hot[:] = False
        for e in range(8):
            cache.slot_hot[cache.slot_of[e]] = True
        cache._hot_count = 8
        cache.score[:] = 0.0
        cache.score_slow[:] = 0.0
        cache.score[:8] = 0.5
        cache.score_slow[:8] = 40.0
        cache.score[8:16] = 5.0
        cache.score_slow[8:16] = 1.0

        for pair in ([16, 17], [18, 19]):
            ids = mx.array([[pair]], dtype=mx.uint32)
            x = mx.random.normal((1, 1, D))
            got = switch(x, ids)
            mx.eval(got)
            mx.synchronize()
            expected = mlp(x, ids)
            mx.eval(expected)
            assert mx.array_equal(got, expected).item()
            assert set(range(8)) <= set(cache.slot_of)
            assert {
                int(cache.slot_expert[s]) for s in np.flatnonzero(cache.slot_hot)
            } == set(range(8))
