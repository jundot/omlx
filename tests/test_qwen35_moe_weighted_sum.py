# SPDX-License-Identifier: Apache-2.0
"""Tests for the Qwen3.5/3.6 MoE weighted-sum prefill patch."""

from __future__ import annotations

import concurrent.futures
import types

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx_vlm.models.qwen3_5_moe.language import Qwen3_5MoeSparseMoeBlock

from omlx import oq_sensitivity
from omlx.custom_kernels import fragments
from omlx.custom_kernels.nax import is_nax_available
from omlx.patches import half_products, m5_gather_qmm, prompt_tiles
from omlx.patches import qwen35_moe_weighted_sum as weighted_sum
from omlx.patches.moe_routes import sort_routes
from omlx.patches.qwen35_moe_gate_up import apply_qwen35_moe_gate_up_fusion
from omlx.request import Request, SamplingParams
from omlx.scheduler import Scheduler, SchedulerConfig


class _Switch:
    up_proj = object()
    gate_proj = object()
    down_proj = object()


class _Block:
    top_k = 8
    sharding_group = None
    switch_mlp = _Switch()


@pytest.fixture(autouse=True)
def _fresh_moe_patch(monkeypatch):
    import omlx.patches.qwen35_moe_weighted_sum as patch

    monkeypatch.setattr(patch, "_PATCHED", False, raising=False)

    originals = []
    try:
        import mlx_lm.models.qwen3_moe as qwen3_moe

        originals.append(
            (
                qwen3_moe.Qwen3MoeSparseMoeBlock,
                qwen3_moe.Qwen3MoeSparseMoeBlock.__call__,
            )
        )
    except Exception:
        pass
    yield
    monkeypatch.setattr(patch, "_PATCHED", False, raising=False)
    for cls, original in originals:
        cls.__call__ = original
        for name in (
            "_omlx_qwen_moe_weighted_sum_patched",
            "_omlx_qwen_moe_weighted_sum_original_call",
        ):
            if hasattr(cls, name):
                delattr(cls, name)


def test_moe_weighted_sum_route_gate(monkeypatch):
    import omlx.patches.qwen35_moe_weighted_sum as patch

    monkeypatch.setattr(patch.mx.metal, "is_available", lambda: True)
    x = mx.zeros((1, 1024, 128), dtype=mx.bfloat16)
    assert patch._should_route(_Block(), x, False, min_tokens=1024)
    assert not patch._should_route(_Block(), x[:, :1], False, min_tokens=1024)
    assert not patch._should_route(_Block(), x, True, min_tokens=1024)

    bad_topk = _Block()
    bad_topk.top_k = 2
    assert not patch._should_route(bad_topk, x, False, min_tokens=1024)

    sharded = _Block()
    sharded.sharding_group = object()
    assert not patch._should_route(sharded, x, False, min_tokens=1024)


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal is required")
def test_external_prefill_evaluates_native_weighted_sum_on_engine_stream():
    """The issue #2170 native op must stay on the per-engine worker stream."""
    from omlx.custom_kernels.quant_matmul import fast

    if not fast.has_symbol("moe_weighted_sum"):
        pytest.skip("moe_weighted_sum native kernel unavailable")

    observed_streams = []

    class NativeWeightedSumModel:
        model_type = "test"
        config = types.SimpleNamespace(model_type="test")

        def parameters(self):
            return {}

        def __call__(self, inputs, cache, **kwargs):
            observed_streams.append(mx.default_stream(mx.gpu))
            tokens = inputs.shape[1]
            topk = 6
            rows = tokens * topk
            x_sorted = mx.ones((rows, 1, 128), dtype=mx.float16)
            inv_order = mx.arange(rows, dtype=mx.uint32)
            scores = mx.ones((tokens, topk), dtype=mx.float32) / topk
            cache[0].state = fast.moe_weighted_sum(
                x_sorted,
                inv_order,
                scores,
            )

    class Tokenizer:
        eos_token_id = 2
        pad_token_id = 0
        bos_token_id = 1

        def encode(self, text, add_special_tokens=True):
            return [1]

        def decode(self, token_ids, skip_special_tokens=True):
            return ""

    stream = mx.new_thread_local_stream(mx.default_device())
    scheduler = Scheduler(
        model=NativeWeightedSumModel(),
        tokenizer=Tokenizer(),
        config=SchedulerConfig(prefill_step_size=2048),
        stream=stream,
    )
    tokens = [1] * 1025
    request = Request(
        request_id="qwen-moe-native-stream",
        prompt=tokens,
        sampling_params=SamplingParams(),
    )
    request.prompt_token_ids = tokens
    request.num_prompt_tokens = len(tokens)
    cache = [types.SimpleNamespace(state=mx.array([0]))]

    def run_prefill():
        with mx.stream(stream):
            expected_engine_stream = mx.default_stream(mx.gpu)
        scheduler._do_external_prefill(request, tokens, cache)
        return expected_engine_stream, cache[0].state[0, 0].item()

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        expected_engine_stream, result = executor.submit(run_prefill).result()

    assert observed_streams == [expected_engine_stream]
    assert result == pytest.approx(1.0)


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal is required")
@pytest.mark.parametrize("top_k", [8, 10])
def test_qwen3_moe_patch_matches_stock_and_skips_decode(monkeypatch, top_k):
    from mlx_lm.models import qwen3_moe

    from omlx.custom_kernels.quant_matmul import fast
    from omlx.patches.qwen35_moe_weighted_sum import (
        apply_qwen35_moe_weighted_sum_patch,
    )

    if not fast.has_symbol("moe_weighted_sum"):
        pytest.skip("moe_weighted_sum native kernel unavailable")

    monkeypatch.setattr("omlx.patches.qwen35_moe_weighted_sum._MIN_TOKENS", 16)

    args = types.SimpleNamespace(
        hidden_size=128,
        moe_intermediate_size=64,
        num_experts=16,
        num_experts_per_tok=top_k,
        norm_topk_prob=True,
    )
    block = qwen3_moe.Qwen3MoeSparseMoeBlock(args)
    # The native kernel accepts only half-precision expert outputs.
    block.set_dtype(mx.bfloat16)
    x = mx.random.normal((1, 32, 128)).astype(mx.bfloat16)
    orig_call = qwen3_moe.Qwen3MoeSparseMoeBlock.__call__
    y_ref = orig_call(block, x)
    mx.eval(y_ref)

    calls = {"count": 0}
    orig_weighted_sum = fast.moe_weighted_sum

    def spy(*args, **kwargs):
        # Count only native results; a rejected shape falls back to stock.
        out = orig_weighted_sum(*args, **kwargs)
        calls["count"] += 1
        return out

    monkeypatch.setattr(fast, "moe_weighted_sum", spy)
    assert apply_qwen35_moe_weighted_sum_patch() is True
    y = block(x)
    mx.eval(y)
    assert calls["count"] == 1

    diff = mx.abs(y.astype(mx.float32) - y_ref.astype(mx.float32))
    mx.eval(diff)
    assert mx.max(diff).item() <= 2e-2

    calls["count"] = 0
    y_decode = block(x[:, :1])
    mx.eval(y_decode)
    assert calls["count"] == 0


def _fused_block(bits, experts):
    block = Qwen3_5MoeSparseMoeBlock(
        types.SimpleNamespace(
            hidden_size=256,
            moe_intermediate_size=128,
            shared_expert_intermediate_size=128,
            num_experts=experts,
            num_experts_per_tok=8,
            norm_topk_prob=True,
        )
    )
    block.set_dtype(mx.bfloat16)
    for name in ("gate_proj", "up_proj", "down_proj"):
        layer = getattr(block.switch_mlp, name).to_quantized(64, bits)
        setattr(block.switch_mlp, name, layer)
    block.eval()
    return block


def _fuse(block):
    model_type = type("Model", (), {"__module__": "mlx_vlm.models.qwen4_exp"})
    model = model_type()
    model.named_modules = lambda: [("mlp.switch_mlp", block.switch_mlp)]
    assert apply_qwen35_moe_gate_up_fusion(model) == 1


@pytest.mark.parametrize("bits, generation", [(4, 13), (4, 14), (8, 14)])
def test_expert_tiles_match_the_float32_experts(monkeypatch, bits, generation):
    for module in (prompt_tiles, prompt_tiles.matrix_rows_qmm):
        monkeypatch.setattr(module, "get_apple_gpu_generation", lambda: generation)
    mx.random.seed(7)
    block = _fused_block(bits, experts=12)
    _fuse(block)
    switch = block.switch_mlp
    x = (mx.random.normal((1, 93, 256)) * 0.2).astype(mx.bfloat16)
    routes = mx.argsort(mx.random.uniform(shape=(1, 93, 12)), axis=-1)[..., :8]
    rows, row_map, order, _ = sort_routes(mx.expand_dims(x, (-2, -3)), routes)
    got = prompt_tiles.sorted_switch(switch, rows, row_map, order)
    assert got.shape == (93 * 8, 1, 256)

    def expert_rows(linear, inputs):
        parts = (linear["weight"], linear["scales"], linear["biases"])
        weights = mx.dequantize(*parts, linear.group_size, bits, dtype=mx.float32)
        return inputs @ weights[order].swapaxes(-1, -2)

    both = expert_rows(switch.gate_up_proj, rows[row_map].astype(mx.float32))
    gate, up = mx.split(both, 2, axis=-1)
    want = expert_rows(switch.down_proj, gate * mx.sigmoid(gate) * up)
    assert mx.abs(got - want).max().item() < 0.02 * mx.abs(want).max().item()


@pytest.mark.parametrize("inputs, outputs", [(256, 1024), (1024, 256)])
def test_narrow_tiles_match_the_float32_product(monkeypatch, inputs, outputs):
    monkeypatch.setattr(prompt_tiles.matrix_rows_qmm, "runs_here", lambda: True)
    monkeypatch.setattr(fragments, "get_apple_gpu_generation", lambda: 14)
    mx.random.seed(3)
    weights = mx.random.normal((outputs, inputs)) * 0.1
    codes, scales, biases = mx.quantize(weights, group_size=64, bits=8)
    x = (mx.random.normal((1, 77, inputs)) * 4e4).astype(mx.bfloat16)
    halves = [part.astype(mx.bfloat16) for part in (scales, biases)]
    got = prompt_tiles.narrow_product(x, codes, *halves, bits=8, group_size=64)
    dense = mx.dequantize(codes, *halves, 64, 8, dtype=mx.float32)
    want = x.astype(mx.float32) @ dense.T
    assert mx.abs(got - want).max().item() < 0.02 * mx.abs(want).max().item()


def test_the_sensitivity_pass_goes_through_narrow_products(monkeypatch):
    for module in (fragments, half_products, prompt_tiles.matrix_rows_qmm):
        monkeypatch.setattr(module, "get_apple_gpu_generation", lambda: 14)
    linear = nn.QuantizedLinear(1024, 256, bias=False, group_size=64, bits=4)
    linear.set_dtype(mx.bfloat16)

    def loss(x):
        with half_products.scope(256):
            return linear(x).astype(mx.float32).sum()

    x = mx.random.normal((1, 256, 1024)).astype(mx.bfloat16)
    with oq_sensitivity._differentiable(linear):
        assert mx.grad(loss)(x).shape == x.shape


@pytest.mark.skipif(not is_nax_available(), reason="requires tensor units")
@pytest.mark.parametrize("bits", [4, 6, 8])
def test_sorted_verify_block_matches_the_composed_block(bits):
    m5_gather_qmm.apply_m5_gather_qmm_workaround()
    mx.random.seed(41)
    block = _fused_block(bits, experts=128)
    x = (mx.random.normal((6, 4, 256)) * 0.2).astype(mx.bfloat16)
    ref = Qwen3_5MoeSparseMoeBlock.__call__(block, x)
    mx.eval(ref)

    _fuse(block)

    assert weighted_sum.routed_nax_moe(block, x[:3]) is None
    got = weighted_sum.routed_nax_moe(block, x)
    assert got.shape == ref.shape and got.dtype == ref.dtype
    assert mx.allclose(got.astype(mx.float32), ref.astype(mx.float32), atol=2e-2)


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
def test_affine_q6_expert_tiles_match_sorted_gather_on_every_tail():
    mx.random.seed(688)
    block = _fused_block(6, experts=36)
    _fuse(block)
    switch = block.switch_mlp
    counts = [0, *range(1, 34), 0, 67]
    routes = mx.array([i for i, n in enumerate(counts) for _ in range(n)], mx.uint32)
    rows = routes.size
    x = mx.random.normal((89, 1, 256)).astype(mx.bfloat16)
    mapping = (mx.arange(rows, dtype=mx.uint32) * 13) % x.shape[0]
    # A tile never mixes two experts, including the one with three tiles.
    tiles = []
    base = 0
    for expert, size in enumerate(counts):
        for pos in range(0, size, 32):
            tiles.extend((base + pos, expert, min(32, size - pos), 0))
        base += size
    count = mx.array([len(tiles) // 4], dtype=mx.uint32)
    tiles = mx.array(tiles, dtype=mx.uint32)
    gu = prompt_tiles._expert_operands(switch.gate_up_proj, x.dtype)
    down = prompt_tiles._expert_operands(switch.down_proj, x.dtype)
    gate, up = mx.split(
        switch.gate_up_proj(x[mapping], routes, sorted_indices=True), 2, axis=-1
    )
    expected = switch.activation(up, gate)
    actual = prompt_tiles._product(x, mapping, tiles, count, gu, True, rows)
    assert mx.array_equal(actual.view(mx.uint16), expected.view(mx.uint16))
    result = prompt_tiles._product(actual, mapping, tiles, count, down, False, rows)
    reference = switch.down_proj(expected, routes, sorted_indices=True)
    assert mx.array_equal(result.view(mx.uint16), reference.view(mx.uint16))


def test_affine_q6_expert_operands_require_whole_groups():
    weight = mx.zeros((2, 128, 48), dtype=mx.uint32)
    scales = mx.ones((2, 128, 4), dtype=mx.bfloat16)
    layer = _fused_block(6, experts=2).switch_mlp.gate_proj
    layer.weight, layer.scales, layer.biases = weight, scales, scales
    assert prompt_tiles._expert_operands(layer, mx.bfloat16)[1:] == (6, 64, 256)
    layer.biases = scales[:, :, :3]
    assert prompt_tiles._expert_operands(layer, mx.bfloat16) is None
    layer.biases = scales
    layer.weight = weight.astype(mx.float32)
    assert prompt_tiles._expert_operands(layer, mx.bfloat16) is None
    layer.weight = None
    assert prompt_tiles._expert_operands(layer, mx.bfloat16) is None


def test_q6_prefill_dispatch_requires_matching_projection_and_routes(monkeypatch):
    block = _fused_block(6, experts=2)
    _fuse(block)
    switch = block.switch_mlp
    for layer, n, k in (
        (switch.gate_up_proj, 1280, 2560),
        (switch.down_proj, 2560, 640),
    ):
        # Metadata only. Avoid allocating all 512 experts for the eligibility test.
        layer.weight = mx.broadcast_to(mx.array(0, mx.uint32), (512, n, k * 3 // 16))
        layer.scales = mx.broadcast_to(mx.array(1, mx.bfloat16), (512, n, k // 64))
        layer.biases = layer.scales
    monkeypatch.setattr(prompt_tiles, "get_apple_gpu_generation", lambda: 15)
    x = mx.zeros((1024, 1, 2560), dtype=mx.bfloat16)
    routes = mx.zeros((10240,), dtype=mx.uint32)
    mapping = mx.arange(routes.size, dtype=mx.uint32) // 10
    sentinel = object()

    def product(inputs, index, tiles, count, spec, gated, rows):
        assert rows == routes.size
        if gated:
            assert inputs is x and spec[1:] == (6, 64, 2560)
            return sentinel
        assert inputs is sentinel and spec[1:] == (6, 64, 640)
        return rows, spec[0][0].shape[1]

    monkeypatch.setattr(prompt_tiles, "_product", product)
    assert prompt_tiles.sorted_switch(switch, x, mapping, routes) == (10240, 2560)
    for layer in (switch.gate_up_proj, switch.down_proj):
        layer.bias = mx.zeros(layer.weight.shape[:2], dtype=x.dtype)
        assert prompt_tiles.sorted_switch(switch, x, mapping, routes) is None
        del layer["bias"]
    assert prompt_tiles.sorted_switch(switch, x, mapping[:-1], routes) is None
    assert (
        prompt_tiles.sorted_switch(switch, x, mapping, routes.astype(mx.int32)) is None
    )
    assert prompt_tiles.sorted_switch(switch, x[:, :, :-1], mapping, routes) is None
    monkeypatch.setattr(prompt_tiles, "get_apple_gpu_generation", lambda: 16)
    assert prompt_tiles.sorted_switch(switch, x, mapping, routes) is None
