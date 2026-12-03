# SPDX-License-Identifier: Apache-2.0
"""Match split affine Hy4 MoE verification with the stock projection path."""

import pytest

mx = pytest.importorskip("mlx.core")

from omlx.custom_kernels.oqh import fast as oqh_fast  # noqa: E402
from omlx.oqh.modules import OqhAffineSwitchLinear  # noqa: E402
from omlx.oqh.runtime import _install_mlp  # noqa: E402
from omlx.patches.deepseek_v4.switch_layers import SwitchGLU  # noqa: E402
from omlx.patches.hy_v4 import (  # noqa: E402
    exact,
    language,
    verify_dispatch,
    verify_moe,
)
from omlx.patches.hy_v4.layers import ClampedSwiGLU  # noqa: E402


def test_dispatch_arms_only_short_non_row_exact_gpu_verify(monkeypatch):
    monkeypatch.setattr(verify_dispatch, "_supported_gpu", lambda: True)
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    assert not verify_dispatch.eligible(4)
    try:
        language.set_dspark_verify_armed(True)
        assert verify_dispatch.eligible(2)
        assert verify_dispatch.eligible(6)
        assert not verify_dispatch.eligible(1)
        assert not verify_dispatch.eligible(7)
        exact.set_armed(True)
        assert not verify_dispatch.eligible(4)
    finally:
        language.set_dspark_verify_armed(False)
    assert not verify_dispatch.eligible(4)


@pytest.fixture
def fast_gpu():
    if not mx.metal.is_available() or not verify_dispatch._supported_gpu():
        pytest.skip("short Hy4 verify kernels require the validated MLX/Metal backend")
    with mx.stream(mx.gpu):
        yield


@pytest.mark.parametrize("bits", [3, 4])
@pytest.mark.parametrize("experts", [16, 24])
def test_fused_routed_experts_match_stock_slot_order(fast_gpu, bits, experts):
    mx.random.seed(315)
    switch = SwitchGLU(1536, 1536, experts, activation=ClampedSwiGLU(7.0))
    for name, precision in (("gate_proj", bits), ("up_proj", bits), ("down_proj", 4)):
        projection = switch[name]
        projection.weight = projection.weight.astype(mx.bfloat16)
        switch[name] = projection.to_quantized(group_size=64, bits=precision)
    switch.eval()
    mx.eval(switch.parameters())
    routed = (mx.random.normal((4, 1536)) * 0.2).astype(mx.bfloat16)
    indices = mx.argsort(mx.random.uniform(shape=(4, experts)), axis=-1)[..., :16]
    scores = mx.softmax(mx.random.normal((4, 16)), axis=-1)

    expected = switch(routed, indices, scores=scores, weighted_sum=True)
    actual = verify_moe.routed_experts(
        switch, routed, indices, scores, switch.activation.limit
    )
    if experts == 16:
        # The stock sorted path uses a matrix kernel at this route density.
        assert actual is None
        return
    assert actual is not None
    assert mx.array_equal(expected.view(mx.uint16), actual.view(mx.uint16)).item()


@pytest.mark.parametrize("group_size", [64, 128])
@pytest.mark.parametrize("block", [128, 256])
@pytest.mark.parametrize("down_bits", [4, 5])
def test_fused_oqh_affine_routed_experts_match_stock_slot_order(
    fast_gpu, group_size, block, down_bits
):
    if not oqh_fast.is_native_available():
        pytest.skip("oQh native extension unavailable")
    mx.random.seed(317)
    experts = 24
    switch = SwitchGLU(1536, 1536, experts, activation=ClampedSwiGLU(10.0))
    signs_gu = (
        mx.where(mx.random.uniform(shape=(1536 // block, block)) > 0.5, 1.0, -1.0)
        .astype(mx.bfloat16)
    )
    signs_d = (
        mx.where(mx.random.uniform(shape=(1536 // block, block)) > 0.5, 1.0, -1.0)
        .astype(mx.bfloat16)
    )
    for name, signs, bits in (
        ("gate_proj", signs_gu, 4),
        ("up_proj", signs_gu, 4),
        ("down_proj", signs_d, down_bits),
    ):
        proj = switch[name]
        w = proj.weight.astype(mx.bfloat16)
        qw, qs, qb = mx.quantize(w, group_size=group_size, bits=bits, mode="affine")
        oqh_mod = OqhAffineSwitchLinear(1536, 1536, experts, bits, group_size, block)
        oqh_mod.weight = qw
        oqh_mod.oqh_scales = qs
        oqh_mod.oqh_biases = qb
        oqh_mod.oqh_signs = signs
        switch[name] = oqh_mod
    _install_mlp(switch)
    switch.eval()
    mx.eval(switch.parameters())

    routed = (mx.random.normal((6, 1536)) * 0.2).astype(mx.bfloat16)
    indices = mx.argsort(mx.random.uniform(shape=(6, experts)), axis=-1)[..., :16]
    scores = mx.softmax(mx.random.normal((6, 16)), axis=-1)

    expected = switch(routed, indices, scores=scores, weighted_sum=True)
    actual = verify_moe.routed_experts(
        switch, routed, indices, scores, switch.activation.limit
    )
    assert actual is not None
    assert mx.array_equal(expected.view(mx.uint16), actual.view(mx.uint16)).item()

    compiled = mx.compile(
        lambda r, i, s: verify_moe.routed_experts(
            switch, r, i, s, switch.activation.limit
        ),
        inputs=switch.state,
    )
    actual_compiled = compiled(routed, indices, scores)
    mx.eval(actual_compiled)
    assert mx.array_equal(
        expected.view(mx.uint16), actual_compiled.view(mx.uint16)
    ).item()


def test_projection_explicit_mode_uses_dot_face_cache(monkeypatch):
    from omlx.formats.oqh import OqhAffineFormat
    from omlx.patches import moe_verify_gather

    experts, n, k, bits, group_size, block = 4, 64, 256, 4, 64, 128
    w = mx.random.normal((experts, n, k)).astype(mx.bfloat16)
    qw, qs, qb = mx.quantize(w, group_size=group_size, bits=bits, mode="affine")
    down = OqhAffineSwitchLinear(k, n, experts, bits, group_size, block)
    down.weight = qw
    down.oqh_scales = qs
    down.oqh_biases = qb
    down.oqh_signs = mx.ones((k // block, block), dtype=mx.bfloat16)
    mx.eval(down.parameters())

    calls = 0
    orig_dot = OqhAffineFormat.dot

    def spy_dot(self, layer, k_arg, n_arg):
        nonlocal calls
        calls += 1
        return orig_dot(self, layer, k_arg, n_arg)

    monkeypatch.setattr(OqhAffineFormat, "dot", spy_dot)
    p1 = moe_verify_gather.projection(down, k, mode="oqh_affine")
    p2 = moe_verify_gather.projection(down, k, mode="oqh_affine")
    assert p1 is not None and p2 is not None
    assert calls == 1


def test_dot_explicit_mode_prefers_layer_accepted_fmt(monkeypatch):
    import copy

    from omlx import formats
    from omlx.formats.oqh import OqhAffineFormat

    experts, n, k, bits, group_size, block = 4, 64, 256, 4, 64, 128
    w = mx.random.normal((experts, n, k)).astype(mx.bfloat16)
    qw, qs, qb = mx.quantize(w, group_size=group_size, bits=bits, mode="affine")
    down = OqhAffineSwitchLinear(k, n, experts, bits, group_size, block)
    down.weight = qw
    down.oqh_scales = qs
    down.oqh_biases = qb
    down.oqh_signs = mx.ones((k // block, block), dtype=mx.bfloat16)
    mx.eval(down.parameters())

    accepted = copy.copy(formats.get("oqh_affine"))
    local_calls = []
    global_calls = []

    def local_dot(layer, k_arg, n_arg):
        local_calls.append((k_arg, n_arg))
        return None

    accepted.dot = local_dot
    down.fmt = accepted
    monkeypatch.setattr(
        OqhAffineFormat,
        "dot",
        lambda self, layer, k_arg, n_arg: global_calls.append((k_arg, n_arg)),
    )
    assert formats.dot(down, k, n, mode="oqh_affine") is None
    assert local_calls == [(k, n)]
    assert global_calls == []

    # When layer.fmt has a different mode than requested, fall back to registry.
    accepted.mode = "other_mode"
    assert formats.dot(down, k, n, mode="oqh_affine") is None
    assert local_calls == [(k, n)]
    assert global_calls == [(k, n)]


def test_projection_explicit_mode_uses_layer_fmt_when_unregistered(monkeypatch):
    import copy

    from omlx import formats
    from omlx.patches import moe_verify_gather

    experts, n, k, bits, group_size, block = 4, 64, 256, 4, 64, 128
    w = mx.random.normal((experts, n, k)).astype(mx.bfloat16)
    qw, qs, qb = mx.quantize(w, group_size=group_size, bits=bits, mode="affine")
    down = OqhAffineSwitchLinear(k, n, experts, bits, group_size, block)
    down.weight = qw
    down.oqh_scales = qs
    down.oqh_biases = qb
    down.oqh_signs = mx.ones((k // block, block), dtype=mx.bfloat16)
    mx.eval(down.parameters())

    down.fmt = copy.copy(formats.get("oqh_affine"))
    monkeypatch.setattr(formats, "get", lambda mode: None)
    assert moe_verify_gather.projection(down, k, mode="oqh_affine") is not None
