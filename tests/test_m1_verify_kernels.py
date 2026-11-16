# SPDX-License-Identifier: Apache-2.0
"""M1-class verify kernels (multi-row qmv, 5-16 row 4- and 5-bit MMA): numerics, gating, routing."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import pytest

from omlx.patches import m1_verify_mma, m1_verify_qmv, qwen35_verify_qmm

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")


@pytest.fixture
def qmv_only(monkeypatch):
    monkeypatch.setattr(qwen35_verify_qmm, "is_nax_available", lambda: False)
    monkeypatch.setattr(m1_verify_qmv, "enabled", lambda: True)
    # Pin the 5-16 row MMA route off so the sg8/qmv boundaries stay visible
    # (the MMA tests below cover it).
    monkeypatch.setattr(m1_verify_mma, "enabled", lambda: False)
    yield
    qwen35_verify_qmm.set_verify_qmm_armed(False)


@pytest.fixture
def qmv_off(monkeypatch):
    monkeypatch.setattr(qwen35_verify_qmm, "is_nax_available", lambda: False)
    monkeypatch.setattr(m1_verify_qmv, "enabled", lambda: False)


def _quantized(k, n, bits, group_size, dtype, seed=0):
    mx.random.seed(seed)
    weight = (mx.random.normal((n, k)) * 0.05).astype(dtype)
    return mx.quantize(weight, group_size=group_size, bits=bits)


@pytest.mark.parametrize(
    "bits,rows",
    [(4, 3), (4, 4), (5, 3), (6, 3), (6, 4), (8, 3), (8, 4)],
)
@pytest.mark.parametrize("group_size", [64, 128])
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_qmv_matches_fp32_reference(qmv_only, bits, rows, group_size, dtype):
    K, N = 2048, 1024
    w, scales, biases = _quantized(K, N, bits, group_size, dtype)
    x = mx.random.normal((rows, K)).astype(dtype)
    assert m1_verify_qmv.eligible(rows, K, N, bits, group_size, dtype)

    out = m1_verify_qmv.m1_qmm(x, w, scales, biases, bits=bits, group_size=group_size)
    ref = mx.quantized_matmul(
        x.astype(mx.float32),
        w,
        scales.astype(mx.float32),
        biases.astype(mx.float32),
        transpose=True,
        group_size=group_size,
        bits=bits,
    )
    assert out.shape == (rows, N) and out.dtype == dtype
    err = mx.max(mx.abs(out.astype(mx.float32) - ref)).item()
    assert err <= 5e-3 * mx.max(mx.abs(ref)).item()


def test_row_and_shape_gating(qmv_only):
    f16 = mx.float16
    assert not m1_verify_qmv.eligible(1, 2048, 1024, 4, 64, f16)
    assert m1_verify_qmv.eligible(4, 2048, 1024, 4, 64, f16)
    assert not m1_verify_qmv.eligible(5, 2048, 1024, 4, 64, f16)
    assert m1_verify_qmv.eligible(3, 2048, 1024, 5, 64, f16)
    assert not m1_verify_qmv.eligible(4, 2048, 1024, 5, 64, f16)
    assert m1_verify_qmv.eligible(3, 2048, 1024, 6, 64, f16)
    assert m1_verify_qmv.eligible(3, 2048, 1024, 8, 64, f16)
    assert m1_verify_qmv.eligible(4, 2048, 1024, 6, 64, f16)
    assert m1_verify_qmv.eligible(4, 2048, 1024, 8, 64, f16)
    assert not m1_verify_qmv.eligible(2, 2048, 1024, 6, 64, f16)
    assert not m1_verify_qmv.eligible(2, 2048, 1024, 8, 64, f16)
    assert not m1_verify_qmv.eligible(5, 2048, 1024, 6, 64, f16)
    assert not m1_verify_qmv.eligible(5, 2048, 1024, 8, 64, f16)
    # unsupported bit width, small N, K off the lane block, fp32 rows
    assert not m1_verify_qmv.eligible(2, 2048, 1024, 3, 64, f16)
    assert not m1_verify_qmv.eligible(2, 2048, 512, 4, 64, f16)
    assert not m1_verify_qmv.eligible(2, 2048 + 64, 1024, 4, 64, f16)
    assert not m1_verify_qmv.eligible(2, 2048, 1024, 4, 64, mx.float32)


def test_qmv_disabled_when_the_gate_is_off(qmv_off):
    assert not m1_verify_qmv.eligible(2, 2048, 1024, 4, 64, mx.float16)
    assert qwen35_verify_qmm._verify_route(4, 5120, 17408, 4, 64, mx.float16) == "sg8"

def test_qmv_gate_follows_the_gpu_generation(monkeypatch):
    # The fixtures stub enabled() itself, so the == 13 check that keeps the
    # kernel off every other GPU is never run. Drive it through the real
    # gate: M1 engages, M2 and M5 stay off.
    import omlx.utils.hardware as hardware

    for generation, engaged in ((13, True), (14, False), (17, False)):
        monkeypatch.setattr(hardware, "get_apple_gpu_generation", lambda gen=generation: gen)
        m1_verify_qmv.enabled.cache_clear()
        try:
            assert m1_verify_qmv.eligible(2, 2048, 1024, 4, 64, mx.float16) == engaged
        finally:
            m1_verify_qmv.enabled.cache_clear()


def test_qmv_gate_follows_the_gpu_generation(monkeypatch):
    # The fixtures stub enabled() itself, so the == 13 check that keeps the
    # kernel off every other GPU is never run. Drive it through the real
    # gate: M1 engages, M2 and M5 stay off.
    import omlx.utils.hardware as hardware

    for generation, engaged in ((13, True), (14, False), (17, False)):
        monkeypatch.setattr(
            hardware, "get_apple_gpu_generation", lambda gen=generation: gen
        )
        m1_verify_qmv.enabled.cache_clear()
        try:
            assert m1_verify_qmv.eligible(2, 2048, 1024, 4, 64, mx.float16) == engaged
        finally:
            m1_verify_qmv.enabled.cache_clear()


def test_tensor_unit_single_projection_takes_sg8_from_six_rows(qmv_off, monkeypatch):
    monkeypatch.setattr(m1_verify_mma, "enabled", lambda: False)
    monkeypatch.setattr(qwen35_verify_qmm, "is_nax_available", lambda: True)
    route = qwen35_verify_qmm._verify_route
    assert [route(r, 6144, 5120, 5, 64, mx.bfloat16) for r in (4, 5, 6)] == [
        None,
        None,
        "sg8",
    ]


def test_takes_priority_over_sg8_and_split_k(qmv_only):
    f16 = mx.float16
    assert qwen35_verify_qmm._verify_route(4, 5120, 17408, 4, 64, f16) == "m1"
    assert qwen35_verify_qmm._verify_route(3, 5120, 17408, 4, 64, f16) == "m1"
    # sg8 must decline so the fused swiglu path falls back per linear
    assert not qwen35_verify_qmm.sg8_eligible(4, 5120, 17408, 4, 64, f16)
    # past the per-bit row cap the previous routes are untouched
    assert qwen35_verify_qmm._verify_route(4, 5120, 17408, 5, 64, f16) == "sg8"
    assert qwen35_verify_qmm._verify_route(6, 5120, 17408, 4, 64, f16) == "sg8"


def test_armed_quantized_linear_uses_m1_route(qmv_only):
    assert qwen35_verify_qmm.apply_verify_qmm_patch()
    linear = nn.QuantizedLinear(2048, 1024, bias=False, group_size=64, bits=4)
    linear.weight, linear.scales, linear.biases = _quantized(
        2048, 1024, 4, 64, mx.float16
    )
    x = mx.random.normal((1, 3, 2048)).astype(mx.float16)
    stock = linear(x)

    calls = []
    real = m1_verify_qmv.m1_qmm

    def spy(*args, **kwargs):
        calls.append(args[0].shape)
        return real(*args, **kwargs)

    m1_verify_qmv.m1_qmm = spy
    try:
        qwen35_verify_qmm.set_verify_qmm_armed(True)
        routed = linear(x)
    finally:
        qwen35_verify_qmm.set_verify_qmm_armed(False)
        m1_verify_qmv.m1_qmm = real
    assert calls == [(3, 2048)]
    assert routed.shape == stock.shape
    assert mx.allclose(routed, stock, atol=2e-2, rtol=2e-2).item()


# --- 5-16 row MMA kernel --------------------------------------------------


@pytest.fixture
def mma_on(monkeypatch):
    monkeypatch.setattr(m1_verify_mma, "enabled", lambda: True)
    monkeypatch.setattr(m1_verify_qmv, "enabled", lambda: True)


@pytest.mark.parametrize(
    "bits,rows,n,dtype",
    [
        (4, 5, 1024, mx.float16),
        (4, 8, 4096, mx.bfloat16),
        (4, 13, 1024, mx.bfloat16),
        (5, 7, 1024, mx.bfloat16),
        (5, 8, 4096, mx.bfloat16),
        (5, 9, 4096, mx.float16),
        (6, 5, 4096, mx.float16),
        (6, 8, 1024, mx.bfloat16),
        (6, 16, 4096, mx.bfloat16),
        (8, 7, 1024, mx.bfloat16),
        (8, 9, 4096, mx.float16),
    ],
)
def test_mma_matches_fp32_reference(mma_on, bits, rows, n, dtype):
    k = 5120  # Qwen3.8-27B hidden size; the thread limit varies with K
    mx.random.seed(rows + n)
    w, scales, biases = mx.quantize(
        (mx.random.normal((n, k)) * 0.05).astype(dtype), group_size=64, bits=bits
    )
    x = mx.random.normal((rows, k)).astype(dtype)
    assert m1_verify_mma.eligible(rows, k, n, bits, 64, dtype)
    out = m1_verify_mma.m1_mma_qmm(x, w, scales, biases, bits=bits)
    ref = mx.quantized_matmul(
        x.astype(mx.float32),
        w,
        scales.astype(mx.float32),
        biases.astype(mx.float32),
        transpose=True,
        group_size=64,
        bits=bits,
    )
    assert out.shape == (rows, n) and out.dtype == dtype
    err = mx.max(mx.abs(out.astype(mx.float32) - ref)).item()
    assert err <= 5e-3 * mx.max(mx.abs(ref)).item()


def test_window_and_route_order(mma_on):
    f16 = mx.float16
    assert not m1_verify_mma.eligible(4, 2048, 4096, 4, 64, f16)
    assert not m1_verify_mma.eligible(17, 2048, 4096, 4, 64, f16)
    assert not m1_verify_mma.eligible(8, 2048, 512, 4, 64, f16)
    route = qwen35_verify_qmm._verify_route
    assert route(3, 5120, 17408, 4, 64, f16) == "m1"
    assert route(8, 5120, 17408, 4, 64, f16) == "m1_mma"
    assert route(12, 5120, 17408, 4, 64, f16) == "m1_mma"
    # 5-bit beyond the qmv window takes the MMA kernel too, and so do 6- and 8-bit
    assert route(8, 5120, 17408, 5, 64, f16) == "m1_mma"
    assert route(5, 2048, 8192, 6, 64, f16) == "m1_mma"
    assert route(8, 2048, 248320, 8, 64, f16) == "m1_mma"
    assert route(8, 2048, 8192, 8, 128, f16) != "m1_mma"


def test_disabled_when_the_gate_is_off(monkeypatch):
    monkeypatch.setattr(m1_verify_mma, "enabled", lambda: False)
    assert not m1_verify_mma.eligible(8, 2048, 4096, 4, 64, mx.float16)
    assert qwen35_verify_qmm._verify_route(8, 5120, 17408, 5, 64, mx.float16) == "sg8"


def test_armed_linear_takes_mma(mma_on):
    bits = 5
    assert qwen35_verify_qmm.apply_verify_qmm_patch()
    linear = nn.QuantizedLinear(2048, 1024, bias=False, group_size=64, bits=bits)
    linear.weight, linear.scales, linear.biases = _quantized(
        2048, 1024, bits, 64, mx.float16
    )
    x = mx.random.normal((1, 8, 2048)).astype(mx.float16)
    stock = linear(x)

    calls = []
    real = m1_verify_mma.m1_mma_qmm

    def spy(*args, **kwargs):
        calls.append((args[0].shape, kwargs["bits"]))
        return real(*args, **kwargs)

    m1_verify_mma.m1_mma_qmm = spy
    try:
        qwen35_verify_qmm.set_verify_qmm_armed(True)
        routed = linear(x)
    finally:
        qwen35_verify_qmm.set_verify_qmm_armed(False)
        m1_verify_mma.m1_mma_qmm = real
    assert calls == [((8, 2048), bits)]
    assert mx.allclose(routed, stock, atol=2e-2, rtol=2e-2).item()
