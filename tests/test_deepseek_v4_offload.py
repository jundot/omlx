# SPDX-License-Identifier: Apache-2.0
"""Expert offload for the DeepSeek V4 / glm5_next MoE block.

(omlx/patches/deepseek_v4/moe_offload.py)

The adapter swaps the module's projection tensors for resident slots and
runs the module's own forward on slot indices, so every path the resident
model takes (unsorted decode, sorted prefill through the native block/pair
kernels, the native weighted sum) is compared against the untouched module
on the same routes. Bit-exact where the kernel path and the per-row inputs
are identical; rounding-scale only where an over-capacity prefill
reassembles routes the model's fallback way.
"""

import json

import mlx.core as mx
import mlx.nn as nn
import pytest

from omlx.patches.deepseek_v4 import moe_offload as dsv4
from omlx.patches.deepseek_v4.switch_layers import SwitchGLU
from omlx.patches.moe_expert_offload import (
    apply_moe_expert_offload,
    estimate_offload_admission_bytes,
    materialize_offload_state,
    moe_offload_stats,
)

# top-6 like DeepSeek V4 Flash: the native weighted-sum kernel accepts
# top-k 6 or 8 on half-precision activations, which is what the real model
# feeds it.
E, D, INTER, K, GROUP = 32, 64, 32, 6, 32
PREFIX = "model.layers.0.ffn.switch_mlp"


def _make_glu(seed=0, e=E, d=D, inter=INTER, group=GROUP):
    mx.random.seed(seed)
    glu = SwitchGLU(d, inter, e)
    # bf16 weights, as shipped: quantizing them yields bf16 scales and
    # biases, so bf16 activations stay bf16 through gather_qmm.
    for lin in glu.values():
        if isinstance(lin, nn.Module) and "weight" in lin:
            lin.weight = lin.weight.astype(mx.bfloat16)
    nn.quantize(glu, group_size=group, bits=4)
    mx.eval(glu.parameters())
    return glu


def _tensors(glu, prefix=PREFIX):
    out = {}
    for proj in ("gate_proj", "up_proj", "down_proj"):
        for field in ("weight", "scales", "biases"):
            out[f"{prefix}.{proj}.{field}"] = getattr(glu, proj)[field]
    return out


def _write(tmp_path, tensors, top_k=K, model_type="deepseek_v4"):
    mx.save_safetensors(str(tmp_path / "model.safetensors"), tensors)
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": model_type, "num_experts_per_tok": top_k})
    )
    return tmp_path


class _FFN(nn.Module):
    def __init__(self, glu):
        super().__init__()
        self.switch_mlp = glu


class _Layer(nn.Module):
    def __init__(self, glu):
        super().__init__()
        self.ffn = _FFN(glu)


class _Inner(nn.Module):
    def __init__(self, glus):
        super().__init__()
        self.layers = [_Layer(g) for g in glus]


class _Model(nn.Module):
    def __init__(self, glus):
        super().__init__()
        self.model = _Inner(glus)


def _copy(glu):
    """A second module instance sharing no arrays with ``glu``."""
    twin = _make_glu(seed=99)
    for proj in ("gate_proj", "up_proj", "down_proj"):
        for field in ("weight", "scales", "biases"):
            setattr(twin[proj], field, mx.array(glu[proj][field]))
    mx.eval(twin.parameters())
    return twin


def _wrapped(tmp_path, reference, fraction):
    model = _Model([_copy(reference)])
    n = dsv4.apply_deepseek_v4_moe_expert_offload(model, tmp_path, fraction)
    assert n == 1
    return model.model.layers[0].ffn.switch_mlp


def _routes(shape, e=E, seed=1):
    mx.random.seed(seed)
    return mx.random.randint(0, e, shape)


def _x(*shape):
    return mx.random.normal(shape).astype(mx.bfloat16)


def _scores(indices):
    s = mx.random.uniform(shape=indices.shape)
    return s / s.sum(axis=-1, keepdims=True)


@pytest.fixture(params=["native", "fallback"])
def kernels(request, monkeypatch):
    """With the native GLM/DSv4 kernels, or without them as on a CI runner:
    the module then returns sorted routes unsummed and the caller applies the
    scores, and the adapter must follow the same rule."""
    from omlx.custom_kernels.quant_matmul import fast as k

    if request.param == "fallback":
        monkeypatch.setattr(k, "_ext", None)
        monkeypatch.setattr(k, "has_symbol", lambda name: False)
    elif not k.has_symbol("moe_weighted_sum"):
        pytest.skip("native GLM kernels are not built here")
    return request.param


@pytest.fixture()
def reference(tmp_path):
    glu = _make_glu()
    _write(tmp_path, _tensors(glu))
    return glu


def test_wrap_replaces_module_and_keeps_only_slots(tmp_path, reference):
    wrapped = _wrapped(tmp_path, reference, 0.25)
    assert isinstance(wrapped, dsv4.OffloadedSwitchGLU)
    cache = wrapped.cache
    assert cache.capacity == 8 and cache.n_experts == E
    for proj in ("gate_proj", "up_proj", "down_proj"):
        lin = cache.glu[proj]
        for field in ("weight", "scales", "biases"):
            assert lin[field].shape[0] == 8
            assert lin[field].shape[1:] == reference[proj][field].shape[1:]
    # num_experts is a property of the weight shape: it follows the slots
    assert cache.glu.gate_proj.num_experts == 8
    # the wrapper registers no parameters of its own: the slots live off-tree
    assert not wrapped.parameters()
    assert materialize_offload_state(_Model([wrapped])) == 1


def test_decode_bit_exact_at_quarter_residency(tmp_path, reference):
    wrapped = _wrapped(tmp_path, reference, 0.25)
    x = _x(4, 1, D)
    i = _routes((4, 1, K))
    ref, got = reference(x, i), wrapped(x, i)
    mx.eval(ref, got)
    assert bool(mx.array_equal(ref, got))
    assert moe_offload_stats(_Model([wrapped]))["misses"] == len(
        set(i.reshape(-1).tolist())
    )


def test_nvfp4_global_scale_follows_slots(tmp_path):
    def make():
        mx.random.seed(0)
        glu = SwitchGLU(D, INTER, E)
        for proj in ("gate_proj", "up_proj", "down_proj"):
            glu[proj].global_scale = mx.random.uniform(1, 8, (E,))
            glu[proj] = glu[proj].to_quantized(group_size=16, bits=4, mode="nvfp4")
        mx.eval(glu.parameters())
        return glu

    reference = make()
    tensors = {
        f"{PREFIX}.{proj}.{field}": reference[proj][field]
        for proj in ("gate_proj", "up_proj", "down_proj")
        for field in ("weight", "scales")
    }
    _write(tmp_path, tensors)
    model = _Model([make()])
    assert dsv4.apply_deepseek_v4_moe_expert_offload(model, tmp_path, 0.25) == 1
    wrapped = model.model.layers[0].ffn.switch_mlp
    x, i = _x(4, 1, D), _routes((4, 1, K))
    ref, got = reference(x, i), wrapped(x, i)
    mx.eval(ref, got)
    assert bool(mx.array_equal(ref, got))


def test_sorted_prefill_bit_exact_at_full_residency(tmp_path, reference, kernels):
    wrapped = _wrapped(tmp_path, reference, 1.0)
    x = _x(2, 40, D)
    i = _routes((2, 40, K))  # 160 routes: the sorted path
    for weighted in (False, True):
        s = _scores(i)
        ref = reference(x, i, scores=s, weighted_sum=weighted)
        got = wrapped(x, i, scores=s, weighted_sum=weighted)
        mx.eval(ref, got)
        assert ref.shape == got.shape
        assert ref.ndim == (3 if weighted and kernels == "native" else 4)
        assert bool(mx.array_equal(ref, got)), f"weighted_sum={weighted}"


def test_sorted_prefill_within_capacity_bit_exact(tmp_path, reference):
    """Routes that fit the cache take the module's own sorted path, keyed by
    slot instead of expert: every row still meets its own expert."""
    wrapped = _wrapped(tmp_path, reference, 0.5)  # 16 slots
    x = _x(1, 48, D)
    i = _routes((1, 48, K), e=12)  # 96 routes over 12 distinct experts
    s = _scores(i)
    ref = reference(x, i, scores=s, weighted_sum=True)
    got = wrapped(x, i, scores=s, weighted_sum=True)
    mx.eval(ref, got)
    assert bool(mx.array_equal(ref, got))


@pytest.mark.parametrize("weighted", [False, True])
def test_over_capacity_prefill_rounding_bounded(tmp_path, reference, kernels, weighted):
    wrapped = _wrapped(tmp_path, reference, 0.25)  # 8 slots
    x = _x(2, 64, D)
    i = _routes((2, 64, K))  # far more distinct experts than slots
    s = _scores(i)
    ref = reference(x, i, scores=s, weighted_sum=weighted)
    got = wrapped(x, i, scores=s, weighted_sum=weighted)
    mx.eval(ref, got)
    assert ref.shape == got.shape
    assert ref.ndim == (3 if weighted and kernels == "native" else 4)
    assert float(mx.abs(ref - got).max()) < 2e-2
    # every distinct expert was installed exactly once for this call, and
    # each install read exactly one expert's worth of bytes
    assert wrapped.cache.misses == len(set(i.reshape(-1).tolist()))
    assert (
        wrapped.cache.fetched_bytes == wrapped.cache.misses * wrapped.cache.expert_bytes
    )


def test_lru_eviction_and_counters(tmp_path, reference):
    wrapped = _wrapped(tmp_path, reference, 0.25)  # 8 slots
    x = _x(1, 1, D)
    first = mx.arange(8).reshape(1, 1, 8)
    wrapped(x, first)
    assert (wrapped.cache.hits, wrapped.cache.misses) == (0, 8)
    wrapped(x, first)
    assert (wrapped.cache.hits, wrapped.cache.misses) == (8, 8)
    wrapped(x, mx.array([[[8, 9]]]))  # evicts the two least recently used
    assert wrapped.cache.misses == 10 and len(wrapped.cache.slot_of) == 8
    assert 0 not in wrapped.cache.slot_of and 1 not in wrapped.cache.slot_of
    got = wrapped(x, mx.array([[[0, 9]]]))
    ref = reference(x, mx.array([[[0, 9]]]))
    mx.eval(got, ref)
    assert bool(mx.array_equal(ref, got))


def test_uncovered_checkpoint_is_skipped(tmp_path):
    glu = _make_glu()
    tensors = _tensors(glu)
    tensors.pop(f"{PREFIX}.up_proj.scales")
    _write(tmp_path, tensors)
    model = _Model([_copy(glu)])
    assert dsv4.apply_deepseek_v4_moe_expert_offload(model, tmp_path, 0.25) == 0
    assert isinstance(model.model.layers[0].ffn.switch_mlp, SwitchGLU)


def test_common_entry_point_dispatches_dsv4(tmp_path, reference):
    """The engine calls apply_moe_expert_offload; DeepSeek V4 blocks are
    wrapped by their adapter, counted once, and seen by the shared walkers."""
    model = _Model([_copy(reference)])
    assert apply_moe_expert_offload(model, tmp_path, 0.25) == 1
    wrapped = model.model.layers[0].ffn.switch_mlp
    assert isinstance(wrapped, dsv4.OffloadedSwitchGLU)
    assert materialize_offload_state(model) == 1
    x = _x(1, 1, D)
    wrapped(x, mx.array([[[3, 5]]]))
    assert moe_offload_stats(model) == {
        "layers": 1,
        "hits": 0,
        "misses": 2,
        "hit_rate": 0.0,
        "fetched_bytes": 2 * wrapped.cache.expert_bytes,
    }


def test_compile_ffn_layers_stay_eager_when_offloaded(tmp_path, reference):
    """glm5_next decoder layers compile their FFN block at decode shapes
    (mlx_vlm language.py ``compile_ffn``). The offloaded block manages
    slots on the host and cannot be traced — ``tolist()`` inside
    ``mx.compile`` dies with "eval during function transformations". The
    wrap must turn that compilation off, and the layer must then run the
    offloaded block eagerly."""

    class _MoEHost(nn.Module):
        def __init__(self, glu):
            super().__init__()
            self.switch_mlp = glu

    class _CompilingLayer(nn.Module):
        def __init__(self, glu):
            super().__init__()
            self.mlp = _MoEHost(glu)
            self.compile_ffn = True
            self._ffn_c = None

        def __call__(self, x):
            if self.compile_ffn:
                if self._ffn_c is None:
                    self._ffn_c = mx.compile(self._ffn_block)
                return self._ffn_c(x)
            return self._ffn_block(x)

        def _ffn_block(self, x):
            return self.mlp.switch_mlp(x, mx.zeros((1, 1, K), dtype=mx.int32))

    glu = _copy(reference)
    layer = _CompilingLayer(glu)
    model = nn.Module()
    model.layers = [layer]
    prefix = "layers.0.mlp.switch_mlp"
    _write(tmp_path, _tensors(glu, prefix=prefix))

    assert dsv4.apply_deepseek_v4_moe_expert_offload(model, tmp_path, 0.25) == 1
    assert layer.compile_ffn is False
    x = _x(1, 1, D)
    got = layer(x)  # would raise the eval-during-trace error if compiled
    ref = reference(x, mx.zeros((1, 1, K), dtype=mx.int32))
    mx.eval(got, ref)
    assert bool(mx.array_equal(ref, got))


def test_admission_estimate_counts_dsv4_experts(tmp_path):
    glu = _make_glu()
    tensors = _tensors(glu)
    tensors["model.embed_tokens.weight"] = mx.zeros((16, D), dtype=mx.float16)
    _write(tmp_path, tensors)
    expert_bytes = sum(
        v.size * v.dtype.size for k, v in tensors.items() if ".switch_mlp." in k
    )
    full = 10**9
    assert estimate_offload_admission_bytes(tmp_path, full, 0.25) == full - int(
        expert_bytes * 0.75
    )


class _MTPHead(nn.Module):
    """glm5_next's ``mtp.<i>.block.mlp.switch_mlp`` subtree shape: the
    draft head is a plain decoder layer, so its routed experts live under
    an ``mtp.`` path the offload wrap must be able to skip."""

    def __init__(self, glu):
        super().__init__()
        self.block = _FFN(glu)


def test_mtp_resident_keeps_draft_head_unwrapped(tmp_path, reference):
    # MTP armed: the head's experts stay fully resident (unwrapped) so
    # every draft step runs from RAM while the backbone streams. MTP off:
    # today's behavior — the head wraps like any other layer.
    backbone = _copy(reference)
    head = _make_glu(seed=7)
    tensors = _tensors(backbone)
    tensors.update(_tensors(head, prefix="mtp.0.block.switch_mlp"))
    _write(tmp_path, tensors)

    model = _Model([backbone])
    model.mtp = [_MTPHead(head)]
    n = dsv4.apply_deepseek_v4_moe_expert_offload(
        model, tmp_path, 0.5, mtp_resident=True
    )
    assert n == 1
    assert isinstance(model.model.layers[0].ffn.switch_mlp, dsv4.OffloadedSwitchGLU)
    assert isinstance(model.mtp[0].block.switch_mlp, SwitchGLU)
    assert not isinstance(
        model.mtp[0].block.switch_mlp, dsv4.OffloadedSwitchGLU
    )

    off = _Model([_copy(reference)])
    off.mtp = [_MTPHead(_copy(head))]
    n = dsv4.apply_deepseek_v4_moe_expert_offload(off, tmp_path, 0.5)
    assert n == 2
    assert isinstance(
        off.mtp[0].block.switch_mlp, dsv4.OffloadedSwitchGLU
    )


def test_admission_estimate_excludes_resident_draft_head(tmp_path):
    # The estimate must not promise savings on the draft head's slab while
    # the adapter keeps it resident, or admission overcommits and the load
    # OOMs. Checkpoint form: the real glm5_next layout stores the head as
    # ``language_model.mtp.<i>.*`` in its own shard.
    glu = _make_glu()
    tensors = _tensors(glu)
    head_prefix = "language_model.mtp.0.block.mlp.switch_mlp"
    tensors.update(_tensors(_make_glu(seed=7), prefix=head_prefix))
    _write(tmp_path, tensors)
    backbone_bytes = sum(
        v.size * v.dtype.size
        for k, v in tensors.items()
        if ".switch_mlp." in k and ".mtp." not in k
    )
    head_bytes = sum(
        v.size * v.dtype.size
        for k, v in tensors.items()
        if ".switch_mlp." in k and ".mtp." in k
    )
    assert head_bytes > 0
    full = 10**9
    assert estimate_offload_admission_bytes(
        tmp_path, full, 0.25, mtp_resident=True
    ) == full - int(backbone_bytes * 0.75)
    # Default (MTP off): the head's experts stream like any other layer.
    assert estimate_offload_admission_bytes(tmp_path, full, 0.25) == full - int(
        (backbone_bytes + head_bytes) * 0.75
    )


@pytest.mark.parametrize("workers", [1, 4])
def test_wrap_and_release_return_descriptors_to_baseline(
    tmp_path, reference, monkeypatch, workers
):
    import gc
    import os

    from omlx.patches.moe_expert_offload import _shutdown_io_pool

    monkeypatch.setattr("omlx.patches.moe_expert_offload._IO_WORKERS", workers)
    _shutdown_io_pool()

    def cycle():
        wrapped = _wrapped(tmp_path, reference, 0.25)
        mx.eval(wrapped(_x(1, 1, D), mx.arange(K).reshape(1, 1, K)))

    try:
        cycle()
        gc.collect()
        baseline = len(os.listdir("/dev/fd"))
        for _ in range(3):
            cycle()
        # One collection releases every cycle's store; a leaked descriptor stays.
        gc.collect()
        assert len(os.listdir("/dev/fd")) == baseline
    finally:
        _shutdown_io_pool()


def test_frequent_expert_outlives_one_off_misses(tmp_path, reference):
    """OffloadedSwitchGLU inherits SlotCache's decayed-frequency LFU policy."""
    wrapped = _wrapped(tmp_path, reference, 0.25)  # 8 slots
    cache = wrapped.cache
    others = iter(list(range(1, E)) * 4)
    for step in range(30):
        ids = [0] if step % 3 == 0 else []
        ids += [next(others) for _ in range(3)]
        cache.ensure_ids(ids)
    assert 0 in cache.slot_of


def test_overlap_dispatches_gather_before_first_write_and_bit_exact(
    tmp_path, reference, monkeypatch
):
    """Slow reads overlap resident route gathers with SSD reads, evaluate
    ``y_hit`` before the first slot write, pulse keepalive, and stay 0.0-ULP
    bit-identical to the resident module."""
    import time

    from omlx.patches import moe_expert_offload as meo
    from omlx.patches import moe_slot_cache as msc

    monkeypatch.setattr(dsv4, "STAGING_AVAILABLE", False)
    monkeypatch.setattr(meo, "_IO_WORKERS", 4)
    meo._shutdown_io_pool()
    x = _x(1, 1, D)
    warm = mx.array([[[0, 1]]], dtype=mx.int32)
    idx = mx.array([[[0, 9]]], dtype=mx.int32)  # 0 hits, 9 misses
    ref = reference(x, idx)
    mx.eval(ref)
    real_read = meo.CheckpointExpertStore.read

    def slow_read(plan):
        time.sleep(0.01)
        return real_read(plan)

    def run(overlap: bool):
        wrapped = _wrapped(tmp_path, reference, 0.25)
        wrapped._overlap = overlap
        mx.eval(wrapped(x, warm))
        order = []
        async_eval, sync_eval = mx.async_eval, mx.eval
        install = wrapped.cache._install
        with monkeypatch.context() as patch:
            patch.setattr(meo.CheckpointExpertStore, "read", staticmethod(slow_read))
            patch.setattr(
                msc.mx,
                "async_eval",
                lambda *a: (order.append(("dispatch", a)), async_eval(*a))[1],
            )
            patch.setattr(
                msc.mx,
                "eval",
                lambda *a: (order.append(("eval", a)), sync_eval(*a))[1],
            )
            patch.setattr(
                wrapped.cache,
                "_install",
                lambda e, *a, **kw: (order.append(("write", e)), install(e, *a, **kw))[1],
            )
            out = wrapped(x, idx)
        mx.eval(out)
        return out, order, (wrapped.cache.hits, wrapped.cache.misses)

    try:
        on, on_order, on_counts = run(True)
        off, off_order, off_counts = run(False)
        assert bool(mx.array_equal(ref, on)) and bool(mx.array_equal(ref, off))
        kinds = [kind for kind, _ in on_order]
        assert kinds[0] == "dispatch"
        (y_hit,) = on_order[0][1]
        before_write = on_order[: kinds.index("write")]
        assert any(
            a is y_hit for kind, args in before_write if kind == "eval" for a in args
        )
        assert on_order[-1][0] == "dispatch" and on_order[-1][1][0] is on
        assert sum(1 for k, _ in before_write if k == "dispatch") > 3  # keepalive pulses
        assert off_order == [("write", 9)]
        assert on_counts == off_counts == (1, 3)
    finally:
        meo._shutdown_io_pool()


def test_overlap_keeps_serial_step_when_reads_are_fast(
    tmp_path, reference, monkeypatch
):
    from omlx.patches import moe_expert_offload as meo
    from omlx.patches import moe_slot_cache as msc

    monkeypatch.setattr(dsv4, "STAGING_AVAILABLE", False)
    monkeypatch.setattr(msc, "_OVERLAP_GRACE_S", 5.0)
    monkeypatch.setattr(meo, "_IO_WORKERS", 4)
    meo._shutdown_io_pool()
    x = _x(1, 1, D)
    warm = mx.array([[[0, 1]]], dtype=mx.int32)
    idx = mx.array([[[0, 9]]], dtype=mx.int32)
    ref = reference(x, idx)
    mx.eval(ref)

    try:
        wrapped = _wrapped(tmp_path, reference, 0.25)
        mx.eval(wrapped(x, warm))
        dispatched = []
        async_eval = mx.async_eval
        with monkeypatch.context() as patch:
            patch.setattr(
                msc.mx,
                "async_eval",
                lambda *a: (dispatched.append(a), async_eval(*a))[1],
            )
            out = wrapped(x, idx)
        mx.eval(out)
        assert bool(mx.array_equal(ref, out))
        assert not dispatched
    finally:
        meo._shutdown_io_pool()


def test_overlap_matches_serial_cache_state(tmp_path, reference, monkeypatch):
    import time

    from omlx.patches import moe_expert_offload as meo
    from omlx.patches import moe_slot_cache as msc

    monkeypatch.setattr(dsv4, "STAGING_AVAILABLE", False)
    mx.random.seed(17)
    # 1 token x K=6 routes fits within capacity=8 (single-token decode overlap).
    steps = [(_x(1, 1, D), _routes((1, 1, K), seed=20 + s)) for s in range(6)]
    refs = [reference(x, i) for x, i in steps]
    mx.eval(*refs)
    real_read = meo.CheckpointExpertStore.read

    def slow_read(plan):
        time.sleep(0.003)
        return real_read(plan)

    def run(overlap: bool, workers: int, slow: bool = False):
        monkeypatch.setattr(meo, "_IO_WORKERS", workers)
        meo._shutdown_io_pool()
        wrapped = _wrapped(tmp_path, reference, 0.25)
        wrapped._overlap = overlap
        dispatched = []
        async_eval = mx.async_eval
        outs = []
        with monkeypatch.context() as patch:
            if slow:
                patch.setattr(meo.CheckpointExpertStore, "read", staticmethod(slow_read))
            else:
                patch.setattr(msc, "_OVERLAP_GRACE_S", 5.0)
            patch.setattr(
                msc.mx,
                "async_eval",
                lambda *a: (dispatched.append(1), async_eval(*a))[1],
            )
            for x, i in steps:
                out = wrapped(x, i)
                mx.eval(out)
                outs.append(out)
        return wrapped.cache, outs, len(dispatched)

    try:
        serial, out_serial, n_serial = run(False, 8, slow=True)
        overlap, out_overlap, n_overlap = run(True, 8, slow=True)
        fast, out_fast, n_fast = run(True, 8, slow=False)
        _, out_one, n_one = run(True, 1, slow=True)
        assert n_serial == n_fast == n_one == 0 and n_overlap > 0
        assert overlap.misses > overlap.capacity
        for ref, *gots in zip(refs, out_serial, out_overlap, out_fast, out_one):
            for got in gots:
                assert bool(mx.array_equal(ref, got))
        for other in (overlap, fast):
            assert list(serial.slot_of.items()) == list(other.slot_of.items())
            assert serial.free == other.free
            assert (serial.hits, serial.misses) == (other.hits, other.misses)
            assert bool(mx.array_equal(serial.map, other.map))
    finally:
        meo._shutdown_io_pool()


def test_compile_around_experts_hook_preserves_compile_ffn(tmp_path, reference):
    """Layers exposing ``compile_around_experts`` keep ``compile_ffn = True``
    while running only the offloaded routed experts eagerly."""

    class _MoEHost(nn.Module):
        def __init__(self, glu):
            super().__init__()
            self.switch_mlp = glu

    class _AroundLayer(nn.Module):
        def __init__(self, glu):
            super().__init__()
            self.mlp = _MoEHost(glu)
            self.compile_ffn = True
            self.around_called = False
            self._pre = None
            self._post = None

        def compile_around_experts(self):
            self.around_called = True
            self._pre = mx.compile(lambda x: x * 1.0)
            self._post = mx.compile(lambda y: y + 0.0)

        def __call__(self, x):
            y = self._pre(x)
            y = self.mlp.switch_mlp(y, mx.zeros((1, 1, K), dtype=mx.int32))
            return self._post(y)

    glu = _copy(reference)
    layer = _AroundLayer(glu)
    model = nn.Module()
    model.layers = [layer]
    _write(tmp_path, _tensors(glu, prefix="layers.0.mlp.switch_mlp"))

    assert dsv4.apply_deepseek_v4_moe_expert_offload(model, tmp_path, 0.25) == 1
    assert layer.around_called is True
    assert layer.compile_ffn is True
    x = _x(1, 1, D)
    got = layer(x)
    ref = reference(x, mx.zeros((1, 1, K), dtype=mx.int32))
    mx.eval(got, ref)
    assert bool(mx.array_equal(ref, got))


def _make_glm5_moe_pair(tmp_path, *, hidden=1024, inter=512, experts=16, top_k=8):
    from types import SimpleNamespace

    from omlx.patches.mlx_vlm_glm5_next_compat import (
        apply_mlx_vlm_glm5_next_compat_patch,
    )

    apply_mlx_vlm_glm5_next_compat_patch()
    from mlx_vlm.models.glm5_next import language

    def build():
        mx.random.seed(31)
        cfg = SimpleNamespace(
            hidden_size=hidden,
            moe_intermediate_size=inter,
            n_routed_experts=experts,
            swiglu_limit=10.0,
            num_experts_per_tok=top_k,
            norm_topk_prob=True,
            n_group=1,
            topk_group=1,
            routed_scaling_factor=2.5,
            n_shared_experts=1,
            intermediate_size=4 * hidden,
        )
        moe = language.Glm5NextMoE(cfg)
        for lin in moe.switch_mlp.values():
            if isinstance(lin, nn.Module) and "weight" in lin:
                lin.weight = lin.weight.astype(mx.bfloat16)
        nn.quantize(moe.switch_mlp, group_size=64, bits=4)
        for name in ("gate_proj", "up_proj", "down_proj"):
            lin = getattr(moe.shared_experts, name)
            lin.weight = lin.weight.astype(mx.bfloat16)
        nn.quantize(moe.shared_experts, group_size=64, bits=8)
        moe.gate.weight = mx.random.normal((experts, hidden)) * 0.02
        moe.gate.e_score_correction_bias = mx.random.normal((experts,)) * 0.01
        moe.eval()
        mx.eval(moe.parameters())
        return moe

    ref_moe = build()
    off_moe = build()
    tensors = _tensors(ref_moe.switch_mlp, prefix="mlp.switch_mlp")
    _write(tmp_path, tensors, top_k=top_k, model_type="glm5_next")
    host = nn.Module()
    host.mlp = off_moe
    assert dsv4.apply_deepseek_v4_moe_expert_offload(host, tmp_path, 0.5) == 1
    return language, ref_moe, off_moe


@pytest.mark.parametrize("length", [1, 3])
@pytest.mark.parametrize("slow_reads", [False, True])
def test_glm5_next_decode_experts_on_offloaded_slots_bit_exact(
    tmp_path, monkeypatch, length, slow_reads
):
    """Fused ``_decode_experts`` runs on ``OffloadedSwitchGLU`` resident slots
    (with slow-read hit/miss overlap and keepalive) and matches the full
    resident ``Glm5NextMoE`` bit for bit (0.0 ULP)."""
    import time

    from omlx.patches import moe_expert_offload as meo
    from omlx.patches.mlx_vlm_glm5_next_compat import decode_kernels as dk

    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        pytest.skip("fused GLM-5.3 decode kernels require Metal GPU")
    if length > 1 and not dk.fused_decode_supported():
        pytest.skip("multi-row qmv_wide shared expert requires M3+ (gen-15+) GPU")

    monkeypatch.setattr(dsv4, "STAGING_AVAILABLE", False)
    monkeypatch.setattr(meo, "_IO_WORKERS", 4)
    meo._shutdown_io_pool()
    language, ref_moe, off_moe = _make_glm5_moe_pair(tmp_path)
    monkeypatch.setattr(language, "_DECODE_FUSION", True)

    real_read = meo.CheckpointExpertStore.read

    def slow_read(plan):
        time.sleep(0.004)
        return real_read(plan)

    try:
        with monkeypatch.context() as patch:
            if slow_reads:
                patch.setattr(
                    meo.CheckpointExpertStore, "read", staticmethod(slow_read)
                )
            gate_up_before = dk.STATS["moe_gate_up"]
            down_before = dk.STATS["moe_down"]
            for step in range(4):
                mx.random.seed(100 + step)
                x = (mx.random.normal((1, length, 1024)) * 0.5).astype(mx.bfloat16)
                ref = ref_moe(x)
                got = off_moe(x)
                mx.eval(ref, got)
                assert bool(mx.array_equal(ref, got)), f"step={step}, length={length}"
            assert dk.STATS["moe_gate_up"] > gate_up_before
            assert dk.STATS["moe_down"] > down_before
        # Slot-backed projections must never cache stale [:1] expert views.
        for proj in ("gate_proj", "up_proj", "down_proj"):
            lin = off_moe.switch_mlp.cache.glu[proj]
            assert getattr(lin, "_omlx_expert_views", None) is None
    finally:
        meo._shutdown_io_pool()


def test_glm5_next_decoder_layer_compile_around_experts(tmp_path, monkeypatch):
    """``Glm5NextDecoderLayer.compile_around_experts`` compiles pre-MoE and
    post-MoE around eager offloaded experts for both regular and deferred FFN."""
    from omlx.patches.mlx_vlm_glm5_next_compat import (
        apply_mlx_vlm_glm5_next_compat_patch,
        decode_kernels as dk,
    )

    apply_mlx_vlm_glm5_next_compat_patch()
    from mlx_vlm.models.glm5_next import language
    from mlx_vlm.models.glm5_next.config import TextConfig

    cfg = TextConfig(
        model_type="glm5_next",
        vocab_size=256,
        hidden_size=512,
        intermediate_size=1024,
        moe_intermediate_size=512,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        n_shared_experts=1,
        n_routed_experts=16,
        routed_scaling_factor=2.5,
        kv_lora_rank=64,
        q_lora_rank=64,
        qk_rope_head_dim=32,
        v_head_dim=64,
        qk_nope_head_dim=64,
        num_experts_per_tok=4,
        first_k_dense_replace=0,
        max_position_embeddings=1024,
        rms_norm_eps=1e-6,
        index_topk=32,
        index_head_dim=64,
        index_n_heads=4,
        layer_types=["linear_attention"],
        mlp_layer_types=["sparse"],
        linear_attn_config={"num_heads": 4, "head_dim": 128},
    )

    def build_layer():
        mx.random.seed(41)
        layer = language.Glm5NextDecoderLayer(cfg, 0)
        for lin in layer.mlp.switch_mlp.values():
            if isinstance(lin, nn.Module) and "weight" in lin:
                lin.weight = lin.weight.astype(mx.bfloat16)
        nn.quantize(layer.mlp.switch_mlp, group_size=64, bits=4)
        for name in ("gate_proj", "up_proj", "down_proj"):
            lin = getattr(layer.mlp.shared_experts, name)
            lin.weight = lin.weight.astype(mx.bfloat16)
        nn.quantize(layer.mlp.shared_experts, group_size=64, bits=8)
        layer.input_layernorm.weight = layer.input_layernorm.weight.astype(mx.bfloat16)
        layer.post_attention_layernorm.weight = (
            layer.post_attention_layernorm.weight.astype(mx.bfloat16)
        )
        layer.eval()
        mx.eval(layer.parameters())
        return layer

    ref_layer = build_layer()
    ref_layer.compile_ffn = False
    off_layer = build_layer()
    _write(
        tmp_path,
        _tensors(ref_layer.mlp.switch_mlp, prefix="layers.0.mlp.switch_mlp"),
        top_k=4,
        model_type="glm5_next",
    )
    model = nn.Module()
    model.layers = [off_layer]
    assert dsv4.apply_deepseek_v4_moe_expert_offload(model, tmp_path, 0.5) == 1
    assert off_layer.compile_ffn is True
    assert off_layer._ffn_around_experts is True

    compiled_calls = []
    real_compile = mx.compile
    monkeypatch.setattr(
        mx,
        "compile",
        lambda fn, *a, **kw: (compiled_calls.append(fn), real_compile(fn, *a, **kw))[1],
    )
    if dk.fused_decode_supported():
        monkeypatch.setattr(language, "_DECODE_FUSION", True)

    for step in range(3):
        mx.random.seed(50 + step)
        x = (mx.random.normal((1, 1, cfg.hc_mult, cfg.hidden_size)) * 0.25).astype(
            mx.bfloat16
        )
        ref_out = ref_layer._ffn_half(x)
        off_out = off_layer._ffn_half(x)
        mx.eval(ref_out, off_out)
        assert bool(mx.array_equal(ref_out, off_out)), f"step={step}"
    # Both pre-MoE and post-MoE closures compiled once around eager experts.
    assert len(compiled_calls) == 2
