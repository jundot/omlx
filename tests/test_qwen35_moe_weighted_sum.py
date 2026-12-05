# SPDX-License-Identifier: Apache-2.0
"""Tests for the Qwen3.5/3.6 MoE weighted-sum prefill patch."""

from __future__ import annotations

import concurrent.futures
import types

import mlx.core as mx
import pytest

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
    assert patch._should_route(_Block(), mx.zeros((4, 256, 128), dtype=mx.bfloat16), False, min_tokens=1024)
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


def test_nax_batched_switch_eligible_gates(monkeypatch):
    from mlx_vlm.models.switch_layers import SwitchGLU as VLMSwitchGLU

    from omlx.patches import m5_gather_qmm as m5
    from omlx.patches.qwen35_moe_gate_up import apply_qwen35_moe_gate_up_fusion

    class _FakeQwen4Model:
        pass

    _FakeQwen4Model.__module__ = "mlx_vlm.models.qwen4_exp.qwen4_exp"

    def _make_switch(bits: int, experts: int = 32):
        glu = VLMSwitchGLU(256, 128, experts)
        glu.set_dtype(mx.bfloat16)
        for name in ("gate_proj", "up_proj", "down_proj"):
            setattr(glu, name, getattr(glu, name).to_quantized(64, bits))
        glu.eval()
        model = _FakeQwen4Model()
        model.named_modules = lambda: [("experts", glu)]
        assert apply_qwen35_moe_gate_up_fusion(model) == 1
        return glu

    glu4 = _make_switch(4)
    glu6 = _make_switch(6)
    monkeypatch.setattr(m5, "_on_nax_host", lambda: True)
    monkeypatch.setattr(mx.gather_qmm, "_omlx_m5_reroute", True, raising=False)

    assert m5.nax_batched_switch_eligible(glu4, mx.bfloat16, 32, min_rows_per_expert=1)
    assert not m5.nax_batched_switch_eligible(glu4, mx.bfloat16, 31, min_rows_per_expert=1)
    assert not m5.nax_batched_switch_eligible(glu4, mx.float32, 32, min_rows_per_expert=1)
    assert not m5.nax_batched_switch_eligible(glu6, mx.bfloat16, 64, min_rows_per_expert=1)

    monkeypatch.setattr(m5, "_on_nax_host", lambda: False)
    assert not m5.nax_batched_switch_eligible(glu4, mx.bfloat16, 64, min_rows_per_expert=1)


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal is required")
def test_routed_nax_moe_matches_stock_and_respects_crossover(monkeypatch):
    from mlx_vlm.models.qwen3_5_moe.language import Qwen3_5MoeSparseMoeBlock

    from omlx.custom_kernels.nax import is_nax_available
    from omlx.custom_kernels.quant_matmul import fast
    from omlx.patches import m5_gather_qmm
    from omlx.patches import qwen35_moe_weighted_sum as ws
    from omlx.patches.qwen35_moe_gate_up import apply_qwen35_moe_gate_up_fusion

    if not is_nax_available() or not fast.has_symbol("moe_weighted_sum"):
        pytest.skip("requires M5 NAX and native moe_weighted_sum")

    m5_gather_qmm.apply_m5_gather_qmm_workaround()
    monkeypatch.setattr(ws, "_NAX_BATCHED_DISABLED", False)

    class _FakeQwen4Model:
        pass

    _FakeQwen4Model.__module__ = "mlx_vlm.models.qwen4_exp.qwen4_exp"

    mx.random.seed(41)
    args = types.SimpleNamespace(
        hidden_size=256,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        num_experts=128,
        num_experts_per_tok=8,
        norm_topk_prob=True,
    )
    block = Qwen3_5MoeSparseMoeBlock(args)
    block.set_dtype(mx.bfloat16)
    sm = block.switch_mlp
    for name in ("gate_proj", "up_proj", "down_proj"):
        setattr(sm, name, getattr(sm, name).to_quantized(64, 4))
    block.eval()
    model = _FakeQwen4Model()
    model.named_modules = lambda: [("mlp.switch_mlp", sm)]
    assert apply_qwen35_moe_gate_up_fusion(model) == 1
    mx.eval(block.parameters())

    # Below 1.0 pair/expert (12 * 8 = 96 < 128): returns None so window handles it.
    x_small = (mx.random.normal((3, 4, 256)) * 0.2).astype(mx.bfloat16)
    assert ws.routed_nax_moe(block, x_small, target_verify=True) is None

    # At and above 1.0 pair/expert (16 * 8 = 128, 24 * 8 = 192): runs NAX and matches stock.
    for shape in ((4, 4, 256), (6, 4, 256)):
        x = (mx.random.normal(shape) * 0.2).astype(mx.bfloat16)
        orig_call = getattr(
            Qwen3_5MoeSparseMoeBlock,
            "_omlx_qwen_moe_weighted_sum_original_call",
            Qwen3_5MoeSparseMoeBlock.__call__,
        )
        ref = orig_call(block, x)
        got = ws.routed_nax_moe(block, x, target_verify=True)
        assert got is not None
        mx.eval(ref, got)
        assert got.shape == ref.shape and got.dtype == ref.dtype
        diff = mx.abs(got.astype(mx.float32) - ref.astype(mx.float32)).max().item()
        assert diff <= 2e-2
