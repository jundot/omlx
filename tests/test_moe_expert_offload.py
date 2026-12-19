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

import gc
import json
import os
import struct
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

try:
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.models.switch_layers import SwitchGLU

    HAS_MLX = True
except ImportError:
    HAS_MLX = False

pytestmark = pytest.mark.skipif(not HAS_MLX, reason="MLX not available")

if HAS_MLX:
    from omlx.custom_kernels.moe_staging import Staging
    from omlx.patches import moe_expert_offload as offload_module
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
            sizes = [
                p.nbytes
                for e in range(10)
                for _, _, plans in cache._plans(e)
                for p in plans
            ]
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


def _make_packed_glu(seed=0, e=E, d=D, inter=INTER, bits=4, mode="mxfp4"):
    mx.random.seed(seed)
    glu = SwitchGLU(d, inter, e)
    spec = {"group_size": 32, "bits": bits, "mode": mode}
    nn.quantize(glu, class_predicate=lambda *_: spec)
    return glu


def _native_expert_tensors(
    glu, parent, scale_suffix="weight_scale", proj_names=None, scales=None
):
    """<parent>.experts.<e>.<dproj>.weight as packed bytes + scale tensors."""
    out = {}
    for proj in ("gate_proj", "up_proj", "down_proj"):
        dproj = (proj_names or {}).get(proj, proj)
        lin = getattr(glu, proj)
        w, s = lin["weight"], lin["scales"]
        for e in range(w.shape[0]):
            out[f"{parent}.experts.{e}.{dproj}.weight"] = w[e].view(mx.uint8)
            disk_s = s[e] if scales is None else scales[proj][e]
            out[f"{parent}.experts.{e}.{dproj}.{scale_suffix}"] = disk_s
    return out


class _PackedMLP(nn.Module):
    def __init__(self, glu):
        super().__init__()
        self.switch_mlp = glu


class _PackedLayer(nn.Module):
    """layers.{i}.<attr>.switch_mlp — mimo_v2 uses ``mlp``, ernie5_5 ``ffn``."""

    def __init__(self, glu, attr="mlp"):
        super().__init__()
        setattr(self, attr, _PackedMLP(glu))


class _PackedModel(nn.Module):
    def __init__(self, glus, attr="mlp"):
        super().__init__()
        self._attr = attr
        self.layers = [_PackedLayer(g, attr) for g in glus]

    def __call__(self, x, indices):
        for layer in self.layers:
            x = x + getattr(layer, self._attr).switch_mlp(x, indices).sum(axis=-2)
        return x


def _repack_scales(weight, scale):
    from omlx.patches.ernie5_5.loading import repack

    _, scales, ok = repack(weight, scale)
    assert bool(ok)
    return scales


def _pow2_grid(*shape, seed=1):
    rng = np.random.default_rng(seed)
    return mx.array(2.0 ** rng.integers(-6, 6, shape), dtype=mx.float32)


class TestPackedNativeExperts:
    """Native FP8/MXFP4/MXFP8 safetensors -> _PackedGLUStoreView -> slots."""

    def test_native_mxfp4_per_expert_bit_exact(self, tmp_path):
        glu = _make_packed_glu()
        _save_checkpoint(
            tmp_path, _native_expert_tensors(glu, "layers.0.mlp")
        )
        model = _PackedModel([glu])
        cases = [
            (mx.random.normal((1, 1, D)), _ri(1, 1, K)),
            (mx.random.normal((4, 1, D)), _ri(4, 1, K)),
        ]
        refs = [model(x, i) for x, i in cases]
        mx.eval(*refs)
        assert apply_moe_expert_offload(model, tmp_path, 0.25) == 1
        switch = model.layers[0].mlp.switch_mlp
        assert isinstance(
            switch.cache.disk, offload_module._PackedGLUStoreView
        )
        for (x, i), ref in zip(cases, refs):
            got = model(x, i)
            mx.eval(got)
            assert bool(mx.array_equal(ref, got))

    def test_native_stacked_block_grid_bit_exact(self, tmp_path):
        # fp8_block layout: stacked [E, ...] byte weights + a coarse E8M0
        # grid expanded per-32-column group at install time.
        glu = _make_packed_glu(e=32, d=256, inter=128, bits=8, mode="mxfp8")
        rng = np.random.default_rng(7)
        tensors = {}
        for proj, (sm, sn) in {
            "gate_proj": (2, 2),
            "up_proj": (2, 2),
            "down_proj": (4, 1),
        }.items():
            lin = getattr(glu, proj)
            w, s = lin["weight"], lin["scales"]
            coarse = mx.array(
                rng.integers(0, 256, (32, sm, sn)), dtype=mx.uint8
            )
            row_rep, col_rep = s.shape[1] // sm, s.shape[2] // sn
            lin["scales"] = mx.repeat(
                mx.repeat(coarse, col_rep, -1), row_rep, 1
            )
            tensors[f"layers.0.mlp.switch_mlp.{proj}.weight"] = w.view(
                mx.uint8
            )
            tensors[f"layers.0.mlp.switch_mlp.{proj}.scale"] = coarse
        _save_checkpoint(tmp_path, tensors)
        model = _PackedModel([glu])
        x = mx.random.normal((4, 1, 256))
        i = _ri(4, 1, K, e=32)
        ref = model(x, i)
        mx.eval(ref)
        assert apply_moe_expert_offload(model, tmp_path, 0.25) == 1
        assert isinstance(
            model.layers[0].mlp.switch_mlp.cache.disk,
            offload_module._PackedGLUStoreView,
        )
        got = model(x, i)
        mx.eval(got)
        assert bool(mx.array_equal(ref, got))

    def test_ernie_layout_ue8m0_repack_bit_exact(self, tmp_path):
        # ernie5_5: Mixtral-style names under block_sparse_moe and F32
        # power-of-two scale grids repacked to E8M0 at install.
        e, d, inter = 32, 256, 128
        glu = _make_packed_glu(e=e, d=d, inter=inter, bits=8, mode="mxfp8")
        projs = {"gate_proj": "w1", "up_proj": "w3", "down_proj": "w2"}
        base = "layers.0.block_sparse_moe"
        tensors = {}
        for proj, dproj in projs.items():
            lin = getattr(glu, proj)
            w, s = lin["weight"], lin["scales"]
            sm, sn = (s.shape[1] + 127) // 128, (s.shape[2] + 3) // 4
            grid = _pow2_grid(
                e, sm, sn, seed={"gate_proj": 1, "up_proj": 2, "down_proj": 3}[proj]
            )
            lin["scales"] = mx.stack(
                [
                    _repack_scales(w[e_i].view(mx.uint8), grid[e_i])
                    for e_i in range(e)
                ]
            )
            for e_i in range(e):
                tensors[f"{base}.experts.{e_i}.{dproj}.weight"] = w[
                    e_i
                ].view(mx.uint8)
                tensors[f"{base}.experts.{e_i}.{dproj}.weight_scale_inv"] = (
                    grid[e_i]
                )
        _save_checkpoint(tmp_path, tensors)
        (tmp_path / "config.json").write_text(
            json.dumps({"model_type": "ernie5_5_moe"})
        )
        model = _PackedModel([glu], attr="ffn")
        x = mx.random.normal((4, 1, d))
        i = _ri(4, 1, K, e=32)
        ref = model(x, i)
        mx.eval(ref)
        assert apply_moe_expert_offload(model, tmp_path, 0.25) == 1
        switch = model.layers[0].ffn.switch_mlp
        assert isinstance(
            switch.cache.disk, offload_module._PackedGLUStoreView
        )
        got = model(x, i)
        mx.eval(got)
        assert bool(mx.array_equal(ref, got))

    def test_ernie_layout_requires_config_model_type(self, tmp_path):
        # Without the family hint the disk names (block_sparse_moe / w1)
        # are invisible: the layer must not be wrapped.
        glu = _make_packed_glu(e=8, d=256, inter=128, bits=8, mode="mxfp8")
        base = "layers.0.block_sparse_moe"
        tensors = _native_expert_tensors(
            glu,
            base,
            scale_suffix="weight_scale_inv",
            proj_names={
                "gate_proj": "w1",
                "up_proj": "w3",
                "down_proj": "w2",
            },
        )
        _save_checkpoint(tmp_path, tensors)
        model = _PackedModel([glu], attr="ffn")
        assert apply_moe_expert_offload(model, tmp_path, 0.25) == 0

    def test_packed_view_declines_on_missing_scale(self, tmp_path):
        glu = _make_packed_glu()
        tensors = _native_expert_tensors(glu, "layers.0.mlp")
        del tensors["layers.0.mlp.experts.7.up_proj.weight_scale"]
        _save_checkpoint(tmp_path, tensors)
        model = _PackedModel([glu])
        assert apply_moe_expert_offload(model, tmp_path, 0.25) == 0

    def test_f8_weight_dtype_tag_accepted(self, tmp_path):
        # Hand-written header: mx has no public f8 save path, but shards
        # in the wild carry the F8_E4M3 tag for these byte tensors.
        data = np.arange(64, dtype=np.uint8).tobytes()
        header = json.dumps(
            {
                "t.weight": {
                    "dtype": "F8_E4M3",
                    "shape": [8, 8],
                    "data_offsets": [0, len(data)],
                }
            }
        ).encode()
        with open(tmp_path / "model.safetensors", "wb") as f:
            f.write(struct.pack("<Q", len(header)))
            f.write(header)
            f.write(data)
        store = CheckpointExpertStore(tmp_path)
        assert store.spec("t.weight") == ((8, 8), "F8_E4M3")
        got = store.fetch_tensor("t.weight")
        mx.eval(got)
        assert got.dtype == mx.uint8
        assert np.array_equal(np.array(got), np.arange(64).reshape(8, 8))

    def test_anchor_slot_is_pinned_in_eviction(self, tmp_path):
        glu = _make_glu()
        _save_checkpoint(
            tmp_path, _glu_tensors(glu, "layers.0.experts.switch_glu")
        )
        model = _MiniMoE([glu])
        assert apply_moe_expert_offload(model, tmp_path, 0.25) == 1
        cache = model.layers[0].experts.switch_glu.cache
        cache.ensure(mx.array([0, 1, 2, 3, 4, 5, 6, 7]))  # fills all 8 slots
        anchor = int(cache.slot_expert[0])
        occupant1 = int(cache.slot_expert[1])
        # Flat scores put slot 0 first on the eviction order; pinning the
        # anchor there must move the pick to slot 1.
        cache.score[:] = 1.0
        cache.anchor = anchor
        assert cache._reserve() == 1
        # Restore the displaced occupant so every slot is claimed again.
        cache.slot_expert[1] = occupant1
        cache.slot_of[occupant1] = 1
        cache.map[occupant1] = 1
        # The anchor still goes when it is the only evictable slot left.
        protected = frozenset(
            int(e) for e in cache.slot_expert if e >= 0 and int(e) != anchor
        )
        assert cache._reserve(protected=protected) == 0

    def test_anchor_tracks_hottest_expert(self, tmp_path):
        glu = _make_glu()
        _save_checkpoint(
            tmp_path, _glu_tensors(glu, "layers.0.experts.switch_glu")
        )
        model = _MiniMoE([glu])
        apply_moe_expert_offload(model, tmp_path, 0.25)
        cache = model.layers[0].experts.switch_glu.cache
        for _ in range(3):
            cache.ensure(mx.array([5, 9]))
        cache.ensure(mx.array([9, 12]))
        assert cache.anchor == 9


class TestHostCache:
    def test_aligned_pages_shared_and_evicted(self, tmp_path):
        data = np.arange(16384, dtype=np.uint8).tobytes()
        path = tmp_path / "shard.bin"
        path.write_bytes(data)
        fd = os.open(path, os.O_RDONLY)
        try:
            cache = offload_module._HostCache(8192)
            plan = offload_module._ReadPlan(fd, 100, 50, np.uint8, None, (50,))
            assert cache.read(plan) == data[100:150]
            assert cache.read(plan) == data[100:150]
            assert cache.hits == 1 and cache.reads == 1
            # A different range in the same aligned page hits too.
            plan2 = offload_module._ReadPlan(
                fd, 200, 16, np.uint8, None, (16,)
            )
            assert cache.read(plan2) == data[200:216]
            assert cache.hits == 2 and cache.reads == 1
            # Two more pages fill the budget; a fourth evicts the oldest.
            for off in (4096, 8192):
                cache.read(
                    offload_module._ReadPlan(
                        fd, off, 4096, np.uint8, None, (4096,)
                    )
                )
            assert len(cache._map) == 2
            cache.read(
                offload_module._ReadPlan(
                    fd, 12288, 100, np.uint8, None, (100,)
                )
            )
            assert len(cache._map) == 2
            assert (fd, 0, 4096) not in cache._map
            assert (fd, 4096, 4096) not in cache._map
            assert (fd, 8192, 4096) in cache._map
        finally:
            os.close(fd)

    def test_store_host_cache_env(self, tmp_path, monkeypatch):
        glu = _make_glu()
        _save_checkpoint(
            tmp_path, _glu_tensors(glu, "layers.0.experts.switch_glu")
        )
        monkeypatch.setenv("OMLX_MOE_HOST_CACHE_MIB", "8")
        store = CheckpointExpertStore(tmp_path)
        name = "layers.0.experts.switch_glu.gate_proj.weight"
        a = store.fetch_expert(name, 0)
        b = store.fetch_expert(name, 0)
        mx.eval(a, b)
        assert store._host is not None and store._host.hits == 1
        assert bool(mx.array_equal(a, b))


class TestPackedCompatGate:
    def _checkpoint(self, tmp_path, kind, extra=None):
        glu = _make_packed_glu()
        if kind == "ernie5_5_moe":
            projs = {"gate_proj": "w1", "up_proj": "w3", "down_proj": "w2"}
            tensors = _native_expert_tensors(
                glu,
                "model.layers.0.block_sparse_moe",
                scale_suffix="weight_scale_inv",
                proj_names=projs,
            )
            # weight_scale_inv is an F32 128x128-block grid on disk, not
            # the module's E8M0 bytes.
            for proj, dproj in projs.items():
                s = getattr(glu, proj)["scales"]
                for e in range(E):
                    key = (
                        f"model.layers.0.block_sparse_moe.experts.{e}"
                        f".{dproj}.weight_scale_inv"
                    )
                    tensors[key] = _pow2_grid(
                        (s.shape[1] + 127) // 128,
                        (s.shape[2] + 3) // 4,
                        seed=e,
                    )
        else:
            tensors = _native_expert_tensors(
                glu, "model.layers.0.mlp"
            )
        _save_checkpoint(tmp_path, tensors)
        config = {
            "model_type": kind,
            "n_routed_experts": E,
            "num_hidden_layers": 1,
            "hidden_size": D,
            "moe_intermediate_size": INTER,
            "num_experts_per_tok": K,
            "first_k_dense_replace": 0,
        }
        config.update(extra or {})
        (tmp_path / "config.json").write_text(json.dumps(config))
        return glu

    def test_mimo_v2_compat(self, tmp_path):
        self._checkpoint(
            tmp_path, "mimo_v2", {"moe_layer_freq": [1]}
        )
        from omlx.patches.moe_offload_compat import moe_offload_compatibility

        ok, reason = moe_offload_compatibility(tmp_path)
        assert ok, reason

    def test_ernie5_5_compat(self, tmp_path):
        self._checkpoint(tmp_path, "ernie5_5_moe")
        from omlx.patches.moe_offload_compat import moe_offload_compatibility

        ok, reason = moe_offload_compatibility(tmp_path)
        assert ok, reason

    def test_unsupported_type_still_declined(self, tmp_path):
        self._checkpoint(tmp_path, "some_other_type")
        from omlx.patches.moe_offload_compat import moe_offload_compatibility

        ok, _ = moe_offload_compatibility(tmp_path)
        assert not ok
