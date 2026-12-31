# SPDX-License-Identifier: Apache-2.0
"""M1-class verify kernels (multi-row qmv, 5-16 row 4- and 5-bit MMA): numerics, gating, routing."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import pytest

from omlx.custom_kernels import launch, matrix_rows_qmm, row_table_qmm
from omlx.patches import m1_verify_mma, m1_verify_qmv, qwen35_verify_qmm
from omlx.utils import hardware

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
    "bits,rows,group_size,dtype",
    [
        (4, 2, 64, mx.float16),
        (4, 3, 128, mx.bfloat16),
        (4, 4, 64, mx.bfloat16),
        (5, 2, 128, mx.float16),
        (5, 3, 64, mx.bfloat16),
        (6, 3, 64, mx.float16),
        (8, 4, 128, mx.bfloat16),
    ],
)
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
    assert m1_verify_qmv.eligible(4, 2048, 1024, 8, 64, f16)
    assert not m1_verify_qmv.eligible(2, 2048, 1024, 6, 64, f16)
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
    for generation, engaged in ((13, True), (14, False), (17, False)):
        monkeypatch.setattr(
            hardware, "get_apple_gpu_generation", lambda gen=generation: gen
        )
        m1_verify_qmv.enabled.cache_clear()
        try:
            assert m1_verify_qmv.eligible(2, 2048, 1024, 4, 64, mx.float16) == engaged
        finally:
            m1_verify_qmv.enabled.cache_clear()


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
    monkeypatch.setattr(qwen35_verify_qmm, "is_nax_available", lambda: False)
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


def test_disabled_when_the_gate_is_off(qmv_off, monkeypatch):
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


def _linear(k, n, dtype, seed, bits=4, group_size=64):
    linear = nn.QuantizedLinear(64, 64, bias=False, group_size=group_size, bits=bits)
    linear.weight, linear.scales, linear.biases = _quantized(
        k, n, bits, group_size, dtype, seed
    )
    return linear


@pytest.mark.parametrize("rows", [9, 16, 27])
@pytest.mark.parametrize(
    "dtype,generation", [(mx.bfloat16, 15), (mx.bfloat16, 14), (mx.float16, 14)]
)
def test_row_table_matches_fp32_reference(monkeypatch, rows, dtype, generation):
    monkeypatch.setattr(row_table_qmm, "get_apple_gpu_generation", lambda: generation)
    row_table_qmm._operand.cache_clear()
    linears = [_linear(1024, n, dtype, seed) for seed, n in enumerate((512, 32, 256))]
    x = mx.random.normal((rows, 1024))
    if dtype == mx.bfloat16:
        x[:, 3] = 90000.0
    x = x.astype(dtype)
    assert row_table_qmm.eligible(linears, rows, dtype)
    try:
        outs = row_table_qmm.multiply(x, linears)
    finally:
        row_table_qmm._operand.cache_clear()
    for linear, out in zip(linears, outs):
        ref = mx.quantized_matmul(
            x.astype(mx.float32),
            linear.weight,
            linear.scales.astype(mx.float32),
            linear.biases.astype(mx.float32),
            group_size=64,
            bits=4,
        )
        assert out.shape == ref.shape and out.dtype == dtype
        assert mx.abs(out - ref).max() <= 5e-3 * mx.abs(ref).max()


def _module(**layers):
    module = nn.Module()
    for name, layer in layers.items():
        setattr(module, name, layer)
    return module


@pytest.fixture
def load_choice(monkeypatch):
    timed = []

    def timing(key, *args, **kwargs):
        timed.append(key[0] if key[0] == "row_table" else key[1])
        return timed[-1] in ("row_table", "mma")

    monkeypatch.setattr(m1_verify_qmv, "enabled", lambda: False)
    monkeypatch.setattr(m1_verify_mma, "enabled", lambda: False)
    monkeypatch.setattr(qwen35_verify_qmm, "is_nax_available", lambda: False)
    monkeypatch.setattr(matrix_rows_qmm, "runs_here", lambda: False)
    monkeypatch.setattr(qwen35_verify_qmm, "_TIMED_ROUTES", {})
    monkeypatch.setattr(qwen35_verify_qmm, "_TABLE_ROUTES", {})
    monkeypatch.setattr(qwen35_verify_qmm, "faster_on_this_gpu", timing)
    monkeypatch.setattr(launch, "_LAUNCHES", {})
    return timed


def _armed_project(x, *linears):
    qwen35_verify_qmm.set_verify_qmm_armed(True)
    try:
        return qwen35_verify_qmm.project(x, *linears)
    finally:
        qwen35_verify_qmm.set_verify_qmm_armed(False)


def test_projections_share_a_launch_where_it_was_timed_faster(monkeypatch, load_choice):
    timed = load_choice
    bf16 = mx.bfloat16
    pair = [_linear(1024, 256, bf16, seed) for seed in (1, 2)]
    x = mx.random.normal((1, 32, 1024)).astype(bf16)
    qwen35_verify_qmm.choose_routes(
        nn.Module(), _module(gate_proj=pair[0], up_proj=pair[1])
    )
    assert timed == ["row_table"]
    launched = []
    multiply = row_table_qmm.multiply
    monkeypatch.setattr(
        row_table_qmm,
        "multiply",
        lambda x, linears: launched.append(x.shape[0]) or multiply(x, linears),
    )
    qwen35_verify_qmm.project(x[:, :16], *pair)
    assert launched == []
    wide = _armed_project(x[:, :16], *pair)
    for rows in (1, 8, 13, 25, 32):
        _armed_project(x[:, :rows], *pair)
    _armed_project(x, pair[0], _linear(1024, 256, bf16, 3, bits=8))
    _armed_project(x, pair[0], nn.Linear(1024, 256, bias=False))
    assert timed == ["row_table"] and launched == [16, 13, 25, 32]
    for linear, out in zip(pair, wide):
        assert out.shape == (1, 16, 256)
        assert mx.allclose(out, linear(x[:, :16]), rtol=2e-2, atol=2e-2).item()


def test_requests_read_the_kernels_chosen_at_load(load_choice):
    timed = load_choice
    linear = _linear(4096, 4096, mx.bfloat16, 4)

    def routes():
        return [
            qwen35_verify_qmm._layer_route(linear, rows, 4096, 4096, mx.bfloat16)
            for rows in (8, 5, 16, 13, 24)
        ]

    x = mx.zeros((1, 16, 4096), dtype=mx.bfloat16)
    _armed_project(x, linear)
    assert routes() == ["sg8", "sg8", "mma", "mma", "mma"] and timed == []
    qwen35_verify_qmm.choose_routes(nn.Module(), _module(down_proj=linear))
    assert timed == ["sg8", "mma", "row_table"]
    assert routes() == [None, None, "mma", "mma", "mma"]
    qwen35_verify_qmm.choose_routes(nn.Module(), _module(down_proj=linear))
    assert timed == ["sg8", "mma", "row_table"]


def test_target_only_load_times_language_projections(load_choice):
    linear = _linear(4096, 4096, mx.bfloat16, 4)
    target = _module(language_model=_module(down_proj=linear))
    qwen35_verify_qmm.choose_routes(target)
    assert load_choice == ["sg8", "mma"]
    assert qwen35_verify_qmm._layer_route(linear, 8, 4096, 4096, mx.bfloat16) is None


def test_verify_reuses_group_sums_only_for_sg8(monkeypatch, load_choice):
    linear = _linear(4096, 4096, mx.bfloat16, 4)
    linear_g32 = _linear(4096, 4096, mx.bfloat16, 5, group_size=32)
    monkeypatch.setattr(qwen35_verify_qmm, "_beats_stock", lambda *args: False)
    qwen35_verify_qmm.apply_verify_qmm_patch()
    qwen35_verify_qmm.choose_routes(
        _module(down_proj=linear, other_proj=linear_g32), nn.Module()
    )
    for rows in (8, 16):
        x = mx.random.normal((1, rows, 4096)).astype(mx.bfloat16)
        sums = qwen35_verify_qmm.group_sums(x)
        qwen35_verify_qmm.register_group_sums(x, sums)
        try:
            out = _armed_project(x, linear)[0]
            out_g32 = _armed_project(x, linear_g32)[0]
        finally:
            qwen35_verify_qmm.clear_group_sums()
        if rows == 8:
            expected = qwen35_verify_qmm.run_route(linear, x[0], "sg8", sums=sums)[None]
        else:
            expected = linear(x)
        assert mx.array_equal(out, expected).item()
        assert mx.array_equal(out_g32, linear_g32(x)).item()


def test_a_failed_choice_keeps_the_kernels_and_the_load(monkeypatch, load_choice):
    def broken(*args, **kwargs):
        raise RuntimeError("timing failed")

    monkeypatch.setattr(qwen35_verify_qmm, "faster_on_this_gpu", broken)
    linear = _linear(4096, 4096, mx.bfloat16, 4)
    qwen35_verify_qmm.choose_routes(nn.Module(), _module(down_proj=linear))
    assert not qwen35_verify_qmm._is_armed()
    assert qwen35_verify_qmm._layer_route(linear, 8, 4096, 4096, mx.bfloat16) == "sg8"


def test_a_row_table_past_the_thread_limit_never_runs(monkeypatch, load_choice):
    timed = load_choice
    oversized = mx.fast.metal_kernel(
        name="omlx_test_oversized",
        input_names=["x"],
        output_names=["y"],
        source="y[thread_position_in_grid.x] = x[0];",
    )
    monkeypatch.setattr(
        row_table_qmm,
        "multiply",
        lambda x, linears: oversized(
            inputs=[x],
            grid=(4096, 1, 1),
            threadgroup=(4096, 1, 1),
            output_shapes=[(4096,)],
            output_dtypes=[x.dtype],
        ),
    )
    linear = _linear(1024, 256, mx.bfloat16, 5)
    qwen35_verify_qmm.choose_routes(nn.Module(), _module(down_proj=linear))
    x = mx.random.normal((1, 16, 1024)).astype(mx.bfloat16)
    assert "row_table" not in timed
    assert mx.array_equal(_armed_project(x, linear)[0], linear(x)).item()


@pytest.mark.parametrize(
    "bits,group_size,width,outputs",
    [
        (4, 32, 512, 4096),
        (5, 64, 2048, 272),
        (6, 64, 2048, 4096),
        (8, 128, 256, 8192),
        (8, 64, 8192, 256),
    ],
)
def test_matrix_rows_match_fp32_and_ignore_the_row_count(
    bits, group_size, width, outputs
):
    w, scales, biases = _quantized(width, outputs, bits, group_size, mx.bfloat16)
    x = mx.random.normal((32, width)).astype(mx.bfloat16)
    ref = (
        x.astype(mx.float32)
        @ mx.dequantize(
            w, scales.astype(mx.float32), biases.astype(mx.float32), group_size, bits
        ).T
    )
    whole = matrix_rows_qmm.multiply(
        x, w, scales, biases, bits=bits, group_size=group_size
    )
    assert mx.linalg.norm(whole - ref) < 2e-3 * mx.linalg.norm(ref)
    for rows in (6, 17):
        part = matrix_rows_qmm.multiply(
            x[:rows], w, scales, biases, bits=bits, group_size=group_size
        )
        assert mx.array_equal(part.view(mx.uint16), whole[:rows].view(mx.uint16))


@pytest.mark.parametrize(
    "generation,rows,dtype,route",
    [
        (14, 32, mx.bfloat16, "matrix_rows"),
        (14, 24, mx.float16, "matrix_rows"),
        (14, 8, mx.bfloat16, "mma"),
        (14, 25, mx.float16, None),
        (15, 16, mx.bfloat16, "mma"),
    ],
)
def test_matrix_rows_run_where_they_are_faster(
    qmv_off, monkeypatch, generation, rows, dtype, route
):
    monkeypatch.setattr(m1_verify_mma, "enabled", lambda: False)
    monkeypatch.setattr(matrix_rows_qmm, "get_apple_gpu_generation", lambda: generation)
    assert qwen35_verify_qmm._verify_route(rows, 2048, 12352, 8, 64, dtype) == route
