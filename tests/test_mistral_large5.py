# SPDX-License-Identifier: Apache-2.0

import base64
import json
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from jinja2 import Template
from mlx.utils import tree_flatten
from mlx_lm.generate import BatchGenerator

from omlx import oq
from omlx.adapter.output_parser import detect_output_parser
from omlx.api.utils import chat_template_preserves_mid_system
from omlx.custom_kernels.nax import is_nax_available
from omlx.engine.vlm import VLMBatchedEngine, _apply_template_thinking_mode
from omlx.model_discovery import estimate_model_size
from omlx.models.vlm import VLMModelAdapter
from omlx.patches import m5_gather_qmm_nax as nax
from omlx.patches.mistral_large5 import compact as mistral5_compact
from omlx.patches.mistral_large5 import language as mistral5_language
from omlx.patches.mistral_large5 import loading as mistral5_loading
from omlx.patches.mistral_large5 import moe as mistral5_moe
from omlx.patches.mistral_large5 import sparse_mqa as mistral5_sparse_mqa
from omlx.patches.mistral_large5 import sparse_mqa_metal3 as mistral5_sparse_mqa_m3
from omlx.patches.mistral_large5.compact_decode import decode as compact_decode
from omlx.patches.mistral_large5.compact_down import project_down
from omlx.patches.mistral_large5.compact_pack import pack_experts
from omlx.patches.mistral_large5.compact_up import project_up
from omlx.patches.mistral_large5.config import (
    ModelConfig,
    TextConfig,
    VisionConfig,
    blocks_of_sublayers,
    parse_hybrid_layer_pattern,
)
from omlx.patches.mistral_large5.gdp import gdp_recurrence
from omlx.patches.mistral_large5.kernels import (
    affine_q4_decode_head,
    clamped_relu2_fast,
    indexer_scores_d128,
    mxfp4_w2_weighted_sum,
    rms_norm_gated_64,
    wide_read2_rms_norm,
    wide_read_rms_norm,
    wide_write,
)
from omlx.patches.mistral_large5.model import Model
from omlx.patches.mistral_large5.moe import SwitchClampedReLU2MLP, clamped_relu2
from omlx.patches.mistral_large5.processing import CHAT_TEMPLATE
from omlx.patches.mistral_large5.vision import MistralLarge5PatchMerger
from omlx.patches.moe_expert_offload import (
    apply_moe_expert_offload,
    estimate_offload_admission_bytes,
    moe_offload_caches,
)
from omlx.patches.moe_offload_compat import moe_offload_compatibility
from omlx.patches.qwen35_verify_qmm import _is_armed, set_verify_qmm_armed
from omlx.request import Request, SamplingParams
from omlx.scheduler import Scheduler, SchedulerConfig

NEMOCHONK_PATTERN = (
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
)

needs_metal = pytest.mark.skipif(
    not mx.metal.is_available() or mx.default_device() != mx.gpu,
    reason="requires Metal",
)

needs_nax = pytest.mark.skipif(
    not is_nax_available() or mx.default_device() != mx.gpu,
    reason="requires a NAX GPU",
)


def _tiny_config(
    *, with_vision: bool = False, index_topk: int = 8, pattern: str = "M-M*E"
) -> ModelConfig:
    text = TextConfig(
        vocab_size=128,
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=32,
        intermediate_size=128,
        rms_norm_eps=1e-5,
        hybrid_layer_pattern=pattern,
        num_residual_streams=3,
        wide_residual_max_forget=0.1,
        activation_tanh_clamp_scale=16.0,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        linear_num_householder=3,
        n_routed_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        moe_latent_size=32,
        n_shared_experts=1,
        routed_scaling_factor=3.16,
        use_load_balancing_bias=True,
        router_bias_space="score",
        index_topk=index_topk,
        index_n_heads=2,
        index_head_dim=16,
        unemb_logits_in_fp32=True,
        mtp_config={
            "n_layers": 1,
            "depth": 3,
            "norm_strategy": "megatron",
            "is_moe": True,
            "shortcut_moe": True,
            "dsa": {"topk": index_topk, "n_heads": 2, "head_dim": 16, "norm_eps": 1e-6},
        },
    )
    vis = (
        VisionConfig(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            head_dim=8,
            image_size=56,
            patch_size=14,
        )
        if with_vision
        else None
    )
    return ModelConfig(text_config=text, vision_config=vis, spatial_merge_size=2)


class _TemplateTok:
    chat_template = CHAT_TEMPLATE
    bos_token = "<s>"
    eos_token = "</s>"

    def apply_chat_template(
        self, messages, *, tokenize=False, add_generation_prompt=False, **kwargs
    ):
        del tokenize, add_generation_prompt
        return Template(CHAT_TEMPLATE).render(
            messages=messages,
            bos_token=self.bos_token,
            eos_token=self.eos_token,
            **kwargs,
        )


def _greedy_logprobs(model: Model, prompts: list[list[int]], steps: int = 8):
    gen = BatchGenerator(
        VLMModelAdapter(model),
        max_tokens=steps,
        prefill_step_size=64,
        prefill_batch_size=len(prompts),
        completion_batch_size=len(prompts),
        sampler=lambda logprobs: mx.argmax(logprobs, -1),
    )
    try:
        uids = gen.insert(prompts)
        rows: dict[int, list[mx.array]] = {uid: [] for uid in uids}
        while any(len(row) < steps for row in rows.values()):
            for response in gen.next()[1]:
                rows[response.uid].append(response.logprobs)
    finally:
        gen.close()
    return [mx.stack(rows[uid]) for uid in uids]


def test_nemochonk_hybrid_layer_pattern() -> None:
    mixers, ffns = parse_hybrid_layer_pattern(NEMOCHONK_PATTERN)
    assert len(NEMOCHONK_PATTERN) == 72
    assert len(mixers) == 40
    assert mixers.count("linear_attention") == 32
    assert mixers.count("full_attention") == 8
    assert ffns.count("moe") == 28
    assert ffns.count("dense") == 4
    assert ffns.count("none") == 8
    sub_blocks = blocks_of_sublayers(NEMOCHONK_PATTERN)
    assert len(sub_blocks) == 72
    assert sub_blocks[0] == 0 and sub_blocks[1] == 0
    assert sub_blocks[4] == 2 and sub_blocks[5] == 3 and sub_blocks[6] == 3
    assert sub_blocks[-1] == 39


def test_clamped_relu2_bounds() -> None:
    x = mx.array([-100.0, -1.0, 0.0, 2.0, 100.0], dtype=mx.float32)
    y = clamped_relu2(x, clamp_scale=16.0)
    mx.eval(y)
    vals = y.tolist()
    assert vals[0] == 0.0 and vals[1] == 0.0 and vals[2] == 0.0
    assert 3.9 < vals[3] < 4.0
    assert abs(vals[4] - 256.0) < 1e-2


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
@pytest.mark.parametrize("rows", [1, 4])
def test_indexer_scores_read_the_key_cache_in_place(rows: int) -> None:
    mx.random.seed(11)
    length = 100_000
    buffer = mx.random.normal((1, 1, length + 256, 128)).astype(mx.bfloat16)
    alone = buffer[..., :length, :] + 0
    q = mx.random.normal((1, rows, 4, 128)).astype(mx.bfloat16)
    w = mx.random.normal((1, rows, 4))
    mx.eval(buffer, alone, q, w)

    def scores(keys):
        return indexer_scores_d128(
            q, keys, w, length - rows, out_dtype=mx.bfloat16, sentinel=-1e30
        )

    expected = scores(alone)
    mx.eval(expected)
    mx.clear_cache()
    mx.reset_peak_memory()
    before = mx.get_active_memory()
    got = scores(buffer[..., :length, :])
    mx.eval(got)
    grown = mx.get_peak_memory() - before
    assert mx.array_equal(got.view(mx.uint16), expected.view(mx.uint16)).item()
    assert grown < alone.nbytes // 2


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
def test_fused_kernels_match_pure_mlx_path() -> None:
    mx.random.seed(99)
    streams = mx.random.normal((2, 3, 3, 128)).astype(mx.bfloat16)
    logits = [mx.random.normal((3,)) for _ in range(4)]
    w1, w2 = (mx.random.normal((128,)).astype(mx.bfloat16) for _ in range(2))
    x, gate = (mx.random.normal((2, 4, 256)).astype(mx.bfloat16) for _ in range(2))
    q = mx.random.normal((1, 24, 4, 128)).astype(mx.bfloat16)
    k = mx.random.normal((1, 24, 4, 3, 128)).astype(mx.bfloat16)
    v = mx.random.normal((1, 24, 4, 3, 64)).astype(mx.bfloat16)
    g = mx.exp(-mx.abs(mx.random.normal((1, 24, 4))) * 0.1)
    beta = mx.sigmoid(mx.random.normal((1, 24, 4, 3)))
    state = mx.random.normal((1, 4, 64, 128)) * 0.1
    mask = mx.arange(24)[None] % 3 != 0
    cases = [
        (wide_read_rms_norm, (streams, logits[0], w1, 1e-5)),
        (wide_read2_rms_norm, (streams, logits[0], w1, logits[1], w2, 1e-5)),
        (wide_write, (streams, streams[:, :, 0], logits[2], logits[3], 0.1)),
        (rms_norm_gated_64, (x, gate, mx.concatenate([w1, w2]), 1e-5)),
        (clamped_relu2_fast, (x * 4.0, 16.0)),
        (gdp_recurrence, (q, k, v, g, beta, state, mask)),
        (gdp_recurrence, (q, k, v, g, beta, state, mask, True)),
    ]
    for fn, args in cases:
        got = fn(*args)
        with mx.stream(mx.cpu):
            ref = fn(*args)
        if not isinstance(got, tuple):
            got, ref = (got,), (ref,)
        for a, b in zip(got, ref):
            assert mx.allclose(
                a.astype(mx.float32), b.astype(mx.float32), rtol=2e-2, atol=2e-2
            ).item(), fn.__name__

    k_idx = mx.random.normal((1, 1, 600, 128)).astype(mx.bfloat16)
    for rows, heads in ((64, 4), (4, 4), (4, 8)):
        indexer = mistral5_sparse_mqa.MistralLarge5Indexer(
            hidden_size=128, n_heads=heads, head_dim=128, topk=512
        )
        q_idx = mx.random.normal((1, rows, heads, 128)).astype(mx.bfloat16)
        w_idx = mx.random.normal((1, rows, heads))
        got = indexer._score_chunk(q_idx, k_idx, w_idx, 600 - rows, None)
        with mx.stream(mx.cpu):
            ref = indexer._score_chunk(q_idx, k_idx, w_idx, 600 - rows, None)
        visible = ref > -1e29
        assert mx.array_equal(got.astype(mx.float32) > -1e29, visible).item()
        scale = mx.max(mx.abs(mx.where(visible, ref, 0))).item()
        err = mx.where(visible, got.astype(mx.float32) - ref, 0)
        assert mx.max(mx.abs(err)).item() <= 2e-2 * scale

    scores = mx.stack([mx.random.permutation(1000) for _ in range(2)])[None]
    picked = mistral5_sparse_mqa._select_topk(scores.astype(mx.float16), 512)
    with mx.stream(mx.cpu):
        expected = mistral5_sparse_mqa._select_topk(scores.astype(mx.float16), 512)
    for row in range(2):
        assert sorted(picked[0, row].tolist()) == sorted(expected[0, row].tolist())


def test_tiny_model_prefill_decode_equivalence_and_sparse_topk() -> None:
    mx.random.seed(123)
    lm = Model(_tiny_config(index_topk=4)).language_model
    mx.eval(lm.parameters())
    tokens = mx.array([[1, 5, 12, 33, 7, 19, 42]], dtype=mx.int32)
    full = lm(tokens, cache=lm.make_cache()).logits[:, 4:, :]
    cache = lm.make_cache()
    lm(tokens[:, :4], cache=cache)
    steps = [lm(tokens[:, pos : pos + 1], cache=cache).logits for pos in range(4, 7)]
    assert mx.max(mx.abs(mx.concatenate(steps, axis=1) - full)).item() < 1e-3


def test_logits_are_projected_in_float32() -> None:
    mx.random.seed(5)
    lm = Model(_tiny_config()).language_model
    vocab, hidden = lm.lm_head.weight.shape
    head = nn.Linear(hidden, vocab, bias=False)
    head.weight = head.weight.astype(mx.bfloat16)
    lm.lm_head = nn.QuantizedLinear.from_linear(head, group_size=32, bits=8)
    h = (mx.random.normal((1, 1, hidden)) * 4).astype(mx.bfloat16)
    q = lm.lm_head
    w = mx.dequantize(
        q.weight, q.scales.astype(mx.float32), q.biases.astype(mx.float32), 32, 8
    )
    expected = h.astype(mx.float32) @ w.T
    assert mx.max(mx.abs(lm._project_logits(h) - expected)).item() < 1e-4


@needs_metal
@pytest.mark.parametrize("hidden", [3072, 5632])
def test_decode_logits_match_fp32_quantized_head(
    monkeypatch: pytest.MonkeyPatch, hidden: int
) -> None:
    lm = Model(_tiny_config()).language_model
    head = nn.Linear(hidden, 4096, bias=False)
    head.set_dtype(mx.bfloat16)
    lm.lm_head = nn.QuantizedLinear.from_linear(head, group_size=64, bits=8)
    lm.eval()
    h = mx.random.normal((1, 16, hidden), key=mx.random.key(17)).astype(mx.bfloat16)
    widths = (1, 4, 8, 10, 11, 16)
    expected = [lm.lm_head(h[:, :n].astype(mx.float32)) for n in widths]
    mx.eval(expected)

    fallback_rows = []
    quantized_call = nn.QuantizedLinear.__call__

    def record_head_fallback(layer, x):
        if layer is lm.lm_head:
            fallback_rows.append(x.shape[1])
        return quantized_call(layer, x)

    monkeypatch.setattr(nn.QuantizedLinear, "__call__", record_head_fallback)
    for n, reference in zip(widths, expected):
        actual = lm._project_logits(h[:, :n])
        assert actual.shape == reference.shape
        assert actual.dtype == mx.float32
        assert mx.allclose(actual, reference, rtol=1e-5, atol=2e-5).item()
        assert mx.array_equal(
            mx.argmax(actual, axis=-1), mx.argmax(reference, axis=-1)
        ).item()
    assert fallback_rows == [11, 16]

    # Row-exact mode must bypass the custom kernel and match lm_head bit-identically.
    before_exact = len(fallback_rows)
    set_verify_qmm_armed(True, row_exact=True)
    try:
        exact = lm._project_logits(h[:, :4])
        assert fallback_rows[before_exact] == 4
        expected_exact = quantized_call(lm.lm_head, h[:, :4].astype(mx.float32))
        assert mx.array_equal(
            exact.view(mx.uint8), expected_exact.view(mx.uint8)
        ).item()
    finally:
        set_verify_qmm_armed(False)


@needs_metal
def test_batched_decode_logits_match_fp32_quantized_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lm = Model(_tiny_config()).language_model
    head = nn.Linear(3072, 4096, bias=False)
    head.set_dtype(mx.bfloat16)
    lm.lm_head = nn.QuantizedLinear.from_linear(head, group_size=64, bits=8)
    lm.eval()
    h = mx.random.normal((16, 1, 3072), key=mx.random.key(19)).astype(mx.bfloat16)
    batch_sizes = (2, 4, 8, 10, 11, 16)
    expected = [lm.lm_head(h[:b].astype(mx.float32)) for b in batch_sizes]
    mx.eval(expected)

    fallback_batches = []
    quantized_call = nn.QuantizedLinear.__call__

    def record_head_fallback(layer, x):
        if layer is lm.lm_head:
            fallback_batches.append(x.shape[0])
        return quantized_call(layer, x)

    monkeypatch.setattr(nn.QuantizedLinear, "__call__", record_head_fallback)
    for b, reference in zip(batch_sizes, expected):
        actual = lm._project_logits(h[:b])
        assert actual.shape == reference.shape == (b, 1, 4096)
        assert actual.dtype == mx.float32
        assert mx.allclose(actual, reference, rtol=1e-5, atol=2e-5).item()
        assert mx.array_equal(
            mx.argmax(actual, axis=-1), mx.argmax(reference, axis=-1)
        ).item()
    assert fallback_batches == [11, 16]

    before_exact = len(fallback_batches)
    set_verify_qmm_armed(True, row_exact=True)
    try:
        exact = lm._project_logits(h[:4])
        assert fallback_batches[before_exact] == 4
        expected_exact = quantized_call(lm.lm_head, h[:4].astype(mx.float32))
        assert mx.array_equal(
            exact.view(mx.uint8), expected_exact.view(mx.uint8)
        ).item()
    finally:
        set_verify_qmm_armed(False)


@needs_metal
def test_decode_switch_mlp_matches_stock_expert_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    experts = 12
    switch = SwitchClampedReLU2MLP(768, 4096, experts, clamp_scale=16.0)
    switch.set_dtype(mx.bfloat16)
    nn.quantize(switch, group_size=32, bits=4, mode="mxfp4")
    x = mx.random.normal((1, 16, 768), key=mx.random.key(23)).astype(mx.bfloat16)
    indices = ((mx.arange(160).reshape(1, 16, 10) * 7 + 9) % experts).astype(mx.uint32)
    widths = (1, 6, 10, 16)
    expected = []
    for n in widths:
        h = switch.w1(mx.expand_dims(x[:, :n], (-2, -3)), indices[:, :n])
        h = switch.w2(clamped_relu2(h, switch.clamp_scale), indices[:, :n])
        expected.append(h.squeeze(-2))
    mx.eval(expected)

    fallback_slots = []
    w1_type = type(switch.w1)
    switch_call = w1_type.__call__

    def record_w1_fallback(layer, x, ids, sorted_indices=False):
        if layer is switch.w1:
            fallback_slots.append(ids.size)
        return switch_call(layer, x, ids, sorted_indices=sorted_indices)

    switch.eval()
    monkeypatch.setattr(w1_type, "__call__", record_w1_fallback)
    for n, reference in zip(widths, expected):
        actual = switch(x[:, :n], indices[:, :n])
        assert actual.shape == reference.shape
        assert actual.dtype == reference.dtype
        assert mx.allclose(
            actual.astype(mx.float32),
            reference.astype(mx.float32),
            rtol=2e-2,
            atol=2e-2,
        ).item()
    assert fallback_slots == []

    # Row-exact mode must bypass fused w1 and match stock bit-identically (T=1, unsorted).
    set_verify_qmm_armed(True, row_exact=True)
    try:
        exact = switch(x[:, :1], indices[:, :1])
        assert mx.array_equal(exact.view(mx.uint8), expected[0].view(mx.uint8)).item()
    finally:
        set_verify_qmm_armed(False)
    assert fallback_slots == [10]


@needs_metal
def test_batched_decode_switch_mlp_matches_stock_expert_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    experts = 12
    switch = SwitchClampedReLU2MLP(768, 4096, experts, clamp_scale=16.0)
    switch.set_dtype(mx.bfloat16)
    nn.quantize(switch, group_size=32, bits=4, mode="mxfp4")
    x = mx.random.normal((17, 1, 768), key=mx.random.key(29)).astype(mx.bfloat16)
    indices = ((mx.arange(170).reshape(17, 1, 10) * 7 + 9) % experts).astype(mx.uint32)
    scores = (
        mx.softmax(mx.random.normal((17, 1, 10), key=mx.random.key(31)), axis=-1) * 3.16
    ).astype(mx.float32)
    batch_sizes = (2, 4, 8, 12, 16)
    expected = []
    expected_weighted = []
    for b in batch_sizes:
        h = switch.w1(mx.expand_dims(x[:b], (-2, -3)), indices[:b])
        h = switch.w2(clamped_relu2(h, switch.clamp_scale), indices[:b])
        y = h.squeeze(-2)
        expected.append(y)
        expected_weighted.append(mistral5_moe._combine_experts(y, scores[:b]))
    mx.eval(expected, expected_weighted)

    fused_w1_batches = []
    orig_w1 = mistral5_moe.mxfp4_relu2

    def record_w1(x_in, weight, scales, ids, limit):
        fused_w1_batches.append(ids.shape[0])
        return orig_w1(x_in, weight, scales, ids, limit)

    fused_w2_batches = []
    orig_w2 = mistral5_moe.mxfp4_w2_weighted_sum

    def record_w2(h_in, weight, scales, ids, sc):
        fused_w2_batches.append(ids.shape[0])
        return orig_w2(h_in, weight, scales, ids, sc)

    fallback_slots = []
    w1_type = type(switch.w1)
    switch_call = w1_type.__call__

    def record_w1_fallback(layer, x_in, ids, sorted_indices=False):
        if layer is switch.w1:
            fallback_slots.append(ids.size)
        return switch_call(layer, x_in, ids, sorted_indices=sorted_indices)

    switch.eval()
    monkeypatch.setattr(mistral5_moe, "mxfp4_relu2", record_w1)
    monkeypatch.setattr(mistral5_moe, "mxfp4_w2_weighted_sum", record_w2)
    monkeypatch.setattr(w1_type, "__call__", record_w1_fallback)
    for b, reference, ref_weighted in zip(batch_sizes, expected, expected_weighted):
        actual = switch(x[:b], indices[:b])
        assert actual.shape == reference.shape == (b, 1, 10, 768)
        assert actual.dtype == reference.dtype
        assert mx.allclose(
            actual.astype(mx.float32),
            reference.astype(mx.float32),
            rtol=2e-2,
            atol=2e-2,
        ).item()

        actual_weighted = switch(
            x[:b], indices[:b], scores=scores[:b], weighted_sum=True
        )
        assert actual_weighted.shape == ref_weighted.shape == (b, 1, 768)
        assert actual_weighted.dtype == ref_weighted.dtype
        assert mx.allclose(
            actual_weighted.astype(mx.float32),
            ref_weighted.astype(mx.float32),
            rtol=2e-2,
            atol=5e-2,
        ).item()
    assert fused_w1_batches == [2, 2, 4, 4, 8, 8, 12, 12, 16, 16]
    assert fused_w2_batches == [2, 4, 8, 12, 16]
    assert fallback_slots == []

    # B=17 falls outside the fused batch window (2..16) and takes the sorted path.
    out_17 = switch(x, indices)
    mx.eval(out_17)
    assert out_17.shape == (17, 1, 10, 768)
    assert fused_w1_batches == [2, 2, 4, 4, 8, 8, 12, 12, 16, 16]
    assert fused_w2_batches == [2, 4, 8, 12, 16]


@needs_metal
def test_mxfp4_w2_weighted_sum_matches_stock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    experts = 12
    switch = SwitchClampedReLU2MLP(768, 4096, experts, clamp_scale=16.0)
    switch.set_dtype(mx.bfloat16)
    nn.quantize(switch, group_size=32, bits=4, mode="mxfp4")
    switch.eval()

    w2_calls = []
    orig_w2 = mistral5_moe.mxfp4_w2_weighted_sum

    def record_w2(h_in, weight, scales, ids, sc):
        w2_calls.append(tuple(ids.shape[:2]))
        return orig_w2(h_in, weight, scales, ids, sc)

    monkeypatch.setattr(mistral5_moe, "mxfp4_w2_weighted_sum", record_w2)

    shapes = [
        (1, 1),
        (1, 2),
        (1, 4),
        (1, 8),
        (1, 16),
        (2, 1),
        (4, 1),
        (8, 1),
        (12, 1),
        (16, 1),
    ]
    for idx_case, (b, t) in enumerate(shapes):
        x = mx.random.normal((b, t, 768), key=mx.random.key(40 + idx_case)).astype(
            mx.bfloat16
        )
        indices = (
            (mx.arange(b * t * 10).reshape(b, t, 10) * 5 + idx_case + 3) % experts
        ).astype(mx.uint32)
        scores = (
            mx.softmax(
                mx.random.normal((b, t, 10), key=mx.random.key(80 + idx_case)), axis=-1
            )
            * 3.16
        ).astype(mx.float32)

        h_ref = switch.w1(mx.expand_dims(x, (-2, -3)), indices)
        h_ref = clamped_relu2(h_ref, switch.clamp_scale)
        y_ref = mistral5_moe._combine_experts(switch.w2(h_ref, indices).squeeze(-2), scores)
        mx.eval(h_ref, y_ref)

        # Direct fused w2 kernel parity (including bf16 scores cast).
        direct_f32 = mxfp4_w2_weighted_sum(
            h_ref, switch.w2.weight, switch.w2.scales, indices, scores
        )
        direct_bf16 = mxfp4_w2_weighted_sum(
            h_ref,
            switch.w2.weight,
            switch.w2.scales,
            indices,
            scores.astype(mx.bfloat16),
        )
        assert direct_f32.shape == (b, t, 768) and direct_f32.dtype == mx.bfloat16
        assert mx.allclose(
            direct_f32.astype(mx.float32),
            y_ref.astype(mx.float32),
            rtol=2e-2,
            atol=5e-2,
        ).item()
        assert mx.allclose(
            direct_bf16.astype(mx.float32),
            y_ref.astype(mx.float32),
            rtol=2e-2,
            atol=5e-2,
        ).item()

        # End-to-end SwitchClampedReLU2MLP fused w1 + fused w2 parity.
        actual = switch(x, indices, scores=scores, weighted_sum=True)
        assert actual.shape == (b, t, 768) and actual.dtype == mx.bfloat16
        assert mx.allclose(
            actual.astype(mx.float32),
            y_ref.astype(mx.float32),
            rtol=2e-2,
            atol=5e-2,
        ).item()

    assert w2_calls == shapes

    # Row-exact mode must bypass fused w1/w2 and match stock bit-identically.
    x1 = mx.random.normal((1, 1, 768), key=mx.random.key(99)).astype(mx.bfloat16)
    idx1 = (mx.arange(10).reshape(1, 1, 10) % experts).astype(mx.uint32)
    sc1 = (mx.softmax(mx.random.normal((1, 1, 10), key=mx.random.key(100)), axis=-1) * 3.16).astype(mx.float32)
    h1 = clamped_relu2(switch.w1(mx.expand_dims(x1, (-2, -3)), idx1), switch.clamp_scale)
    ref1 = mistral5_moe._combine_experts(switch.w2(h1, idx1).squeeze(-2), sc1)
    mx.eval(ref1)
    set_verify_qmm_armed(True, row_exact=True)
    try:
        exact = switch(x1, idx1, scores=sc1, weighted_sum=True)
        assert mx.array_equal(exact.view(mx.uint8), ref1.view(mx.uint8)).item()
    finally:
        set_verify_qmm_armed(False)
    assert len(w2_calls) == len(shapes)


@needs_metal
def test_mtp_draft_q4_head_parity_and_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Direct kernel parity vs stock 4-bit QuantizedLinear (FP32 I/O).
    lin_small = nn.Linear(3072, 4096, bias=False)
    lin_small.set_dtype(mx.bfloat16)
    q4_small = nn.QuantizedLinear.from_linear(lin_small, group_size=64, bits=4)
    x_f32 = mx.random.normal((1, 1, 3072), key=mx.random.key(51)).astype(mx.float32)
    ref_q4 = q4_small(x_f32)
    got_q4 = affine_q4_decode_head(x_f32, q4_small.weight, q4_small.scales, q4_small.biases)
    mx.eval(ref_q4, got_q4)
    assert got_q4.shape == ref_q4.shape == (1, 1, 4096)
    assert got_q4.dtype == mx.float32
    assert mx.allclose(got_q4, ref_q4, rtol=1e-5, atol=2e-5).item()
    assert mx.array_equal(mx.argmax(got_q4, axis=-1), mx.argmax(ref_q4, axis=-1)).item()

    # 2. Shadow Q4 head engages in _project_mtp_draft_logits for 65536+ Q8 lm_head,
    # while _project_logits stays strictly on exact Q8 and parameters() stays untouched.
    lm = Model(_tiny_config()).language_model
    w_bf16 = (mx.random.normal((65536, 3072), key=mx.random.key(52)) * 0.02).astype(
        mx.bfloat16
    )
    wq8, s8, b8 = mx.quantize(w_bf16, group_size=64, bits=8, mode="affine")
    head8 = nn.QuantizedLinear(64, 64, bias=False, group_size=64, bits=8, mode="affine")
    head8.weight = mx.contiguous(wq8)
    head8.scales = mx.contiguous(s8.astype(mx.bfloat16))
    head8.biases = mx.contiguous(b8.astype(mx.bfloat16))
    mx.eval(head8.weight, head8.scales, head8.biases)
    del w_bf16
    lm.lm_head = head8
    lm.eval()

    q4_calls = []
    orig_q4 = mistral5_language.affine_q4_decode_head

    def record_q4(x_in, weight, scales, biases):
        q4_calls.append(tuple(weight.shape))
        return orig_q4(x_in, weight, scales, biases)

    monkeypatch.setattr(mistral5_language, "affine_q4_decode_head", record_q4)

    h_bf16 = mx.random.normal((1, 1, 3072), key=mx.random.key(53)).astype(mx.bfloat16)
    ref_q8 = lm.lm_head(h_bf16.astype(mx.float32))
    draft_logits = lm._project_mtp_draft_logits(h_bf16)
    verify_logits = lm._project_logits(h_bf16)
    mx.eval(ref_q8, draft_logits, verify_logits)

    assert q4_calls == [(65536, 384)]
    assert draft_logits.shape == (1, 1, 65536) and draft_logits.dtype == mx.float32
    assert mx.all(mx.isfinite(draft_logits)).item()
    # Backbone/verify path stays strictly on Q8.
    assert mx.allclose(verify_logits, ref_q8, rtol=1e-5, atol=2e-5).item()
    assert mx.array_equal(
        mx.argmax(verify_logits, axis=-1), mx.argmax(ref_q8, axis=-1)
    ).item()
    # Shadow Q4 weights must NOT be registered as nn.Module parameters.
    param_keys = set(dict(tree_flatten(lm.parameters())).keys())
    assert not any("_mtp_draft_lm_head" in k for k in param_keys)

    # Row-exact mode bypasses Q4 shadow head and matches exact Q8 bit-identically.
    set_verify_qmm_armed(True, row_exact=True)
    try:
        exact_draft = lm._project_mtp_draft_logits(h_bf16)
        assert mx.array_equal(exact_draft.view(mx.uint8), ref_q8.view(mx.uint8)).item()
    finally:
        set_verify_qmm_armed(False)
    assert len(q4_calls) == 1


@needs_nax
def test_offloaded_decode_matches_stock_mxfp4_projections(tmp_path, monkeypatch):
    cfg = _tiny_config()
    cfg.text_config.n_routed_experts = 20
    cfg.text_config.num_experts_per_tok = 10
    cfg.text_config.moe_latent_size = 768
    cfg.text_config.moe_intermediate_size = 4096
    model = Model(cfg)
    mlp = model.language_model.model.layers[2].mlp
    _save_offload_checkpoint(model, tmp_path)
    model.eval()
    stock = mlp.switch_mlp
    assert apply_moe_expert_offload(model, tmp_path, 0.5) == 1

    def unexpected_fallback(name, *args):
        pytest.fail(f"{name} fell back to gather_qmm")

    monkeypatch.setattr(mlp.switch_mlp.cache, "qmm", unexpected_fallback)
    x = mx.random.normal((1, 6, 768), key=mx.random.key(42)).astype(mx.bfloat16)
    for n in range(1, 7):
        ids = ((mx.arange(n * 10).reshape(1, n, 10) * 7) % 10 + 10 * (n % 2)).astype(
            mx.uint32
        )
        h = stock.w1(mx.expand_dims(x[:, :n], (-2, -3)), ids)
        expected = stock.w2(clamped_relu2(h, stock.clamp_scale), ids).squeeze(-2)
        actual = mlp.switch_mlp(x[:, :n], ids)
        assert mx.array_equal(actual.view(mx.uint8), expected.view(mx.uint8)).item()


@needs_nax
def test_compact_switch_preserves_score_precision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    empty = mx.zeros((1,))
    inner = SwitchClampedReLU2MLP(32, 32, 10, clamp_scale=16.0)
    nn.quantize(inner, group_size=32, bits=4, mode="mxfp4")
    ranks = mx.zeros((512, 1), dtype=mx.int32)
    switch = mistral5_compact.CompactSwitch(inner, empty, empty, ranks, 8, frozenset())
    switch.eval()

    def one_contribution(x, indices, bank, cap):
        row = mx.array([0.30078125] + [0.0] * 9, dtype=mx.bfloat16)
        return mx.broadcast_to(row[:, None], (*indices.shape, 1536))

    monkeypatch.setattr(mistral5_compact, "decode", one_contribution)
    native = 10 in mistral5_compact.quant_fast.moe_weighted_sum_top_ks()
    for batch, length in ((3, 2), (2, 3)):
        x = mx.zeros((batch, length, 1536), dtype=mx.bfloat16)
        ids = mx.broadcast_to(mx.arange(10, dtype=mx.uint32), (batch, length, 10))
        scores = mx.full(ids.shape, 0.1, dtype=mx.float32)
        out = switch(x, ids, scores, weighted_sum=True)
        expected = 0.030029296875 if native and length == 3 else 0.0301513671875
        assert out.shape == x.shape and out.dtype == x.dtype
        assert mx.all(out == expected).item()


@pytest.mark.parametrize("pattern", ["*-*-", "M-M-"])
def test_short_row_batched_with_long_row_matches_alone(pattern: str) -> None:
    mx.random.seed(7)
    model = Model(_tiny_config(pattern=pattern))
    mx.eval(model.parameters())
    long_prompt = mx.random.randint(3, 128, (40,), key=mx.random.key(1)).tolist()
    short_prompt = mx.random.randint(3, 128, (5,), key=mx.random.key(2)).tolist()
    (alone,) = _greedy_logprobs(model, [short_prompt])
    _, batched = _greedy_logprobs(model, [long_prompt, short_prompt])
    assert mx.max(mx.abs(batched - alone)).item() < 1e-4


def _save_offload_checkpoint(model, tmp_path):
    quant = {"group_size": 32, "bits": 4, "mode": "mxfp4"}
    nn.quantize(model.language_model.model.layers[2].mlp.switch_mlp, **quant)
    tensors = dict(tree_flatten(model.parameters()))
    mx.save_safetensors(str(tmp_path / "model.safetensors"), tensors)
    (tmp_path / "config.json").write_text(
        json.dumps({**model.config.to_dict(), "quantization": quant})
    )
    return tensors


def test_offload_admission_drops_unrequested_mtp_head(tmp_path):
    cfg = _tiny_config()
    cfg.text_config.n_routed_experts = 16
    model = Model(cfg)
    model.language_model.attach_mtp()
    tensors = _save_offload_checkpoint(model, tmp_path)
    full = estimate_model_size(tmp_path)
    mtp = sum(
        t.nbytes for k, t in tensors.items() if k.startswith("language_model.mtp.")
    )
    trunk = sum(
        t.nbytes for k, t in tensors.items() if ".layers.2.mlp.switch_mlp." in k
    )
    assert mtp > 0 and trunk > 0
    assert estimate_offload_admission_bytes(tmp_path, full, 0.5) == (
        full - mtp - trunk // 2
    )


def test_offload_requires_both_mistral_projections(tmp_path):
    cfg = _tiny_config()
    cfg.text_config.n_routed_experts = 16
    tensors = _save_offload_checkpoint(Model(cfg), tmp_path)
    name = "language_model.model.layers.2.mlp.switch_mlp.w2.scales"
    del tensors[name]
    mx.save_safetensors(str(tmp_path / "model.safetensors"), tensors)
    assert moe_offload_compatibility(tmp_path) == (
        False,
        f"Could not read the expert layout: Checkpoint is missing expert tensor: {name}",
    )
    full = estimate_model_size(tmp_path)
    assert estimate_offload_admission_bytes(tmp_path, full, 0.5) == full


def test_offloaded_mxfp4_experts_match_resident_after_eviction(tmp_path):
    cfg = _tiny_config()
    cfg.text_config.n_routed_experts = 16
    model = Model(cfg)
    mlp = model.language_model.model.layers[2].mlp
    _save_offload_checkpoint(model, tmp_path)
    model.eval()
    assert moe_offload_compatibility(tmp_path) == (True, "")
    resident = mlp.switch_mlp
    tokens = mx.array([[1, 5, 12, 33, 7, 19, 42]], dtype=mx.int32)
    lm = model.language_model
    cache = lm.make_cache()
    lm(tokens[:, :-1], cache=cache)
    logits = lm(tokens[:, -1:], cache=cache).logits
    mx.eval(logits)
    assert apply_moe_expert_offload(model, tmp_path, 0.5) == 1
    (cache,) = moe_offload_caches(model)
    assert cache.capacity == 8
    for n in (1, 40, 1):
        x = mx.random.normal((1, n, 32))
        ids = (mx.arange(n * 2).reshape(1, n, 2) % 16).astype(mx.uint32)
        scores = mx.random.uniform(shape=ids.shape)
        expected = resident(x, ids, scores, weighted_sum=True)
        actual = mlp.switch_mlp(x, ids, scores, weighted_sum=True)
        assert mx.array_equal(actual, expected).item()
    assert cache.misses == 18
    decode_cache = lm.make_cache()
    lm(tokens[:, :-1], cache=decode_cache)
    actual = lm(tokens[:, -1:], cache=decode_cache).logits
    assert mx.array_equal(actual, logits).item()


def test_offloaded_top10_prefill_matches_resident_logits(tmp_path):
    mx.random.seed(23)
    cfg = _tiny_config(index_topk=32)
    cfg.text_config.n_routed_experts = 32
    cfg.text_config.num_experts_per_tok = 10
    model = Model(cfg)
    model.set_dtype(mx.bfloat16)
    model.eval()
    _save_offload_checkpoint(model, tmp_path)
    lm = model.language_model
    tokens = mx.array([[118, 60, 79, 89, 52, 24, 50, 38, 100]])
    expected = lm(tokens, cache=lm.make_cache()).logits
    mx.eval(expected)
    assert apply_moe_expert_offload(model, tmp_path, 0.5) == 1
    actual = lm(tokens, cache=lm.make_cache()).logits
    assert mx.array_equal(actual, expected).item()


@needs_nax
def test_offloaded_gdp_keeps_route_reads_outside_compiled_verify(tmp_path):
    mx.random.seed(123)
    cfg = _tiny_config(pattern="M-MME")
    cfg.text_config.n_routed_experts = 16
    model = Model(cfg)
    model.set_dtype(mx.bfloat16)
    model.eval()
    _save_offload_checkpoint(model, tmp_path)
    apply_moe_expert_offload(model, tmp_path, 0.5)
    lm = model.language_model
    cache, serial = lm.make_cache(), lm.make_cache()
    prefix = mx.array([[10, 11, 12, 13]])
    mx.eval(lm(prefix, cache=cache).logits, lm(prefix, cache=serial).logits)
    for i in range(2):
        block = mx.array([[21, 22, 23]]) + i
        actual = lm(block, cache=cache, return_hidden=True)
        expected = [
            lm(block[:, j : j + 1], cache=serial, return_hidden=True).hidden_states
            for j in range(3)
        ]
        assert mx.array_equal(
            actual.hidden_states, mx.concatenate(expected, axis=1)
        ).item()


def test_load_reads_per_path_quantization(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _tiny_config()
    model = Model(cfg)
    mxfp4 = {"group_size": 32, "bits": 4, "mode": "mxfp4"}
    quantization = {
        "group_size": 32,
        "bits": 4,
        "mode": "affine",
        "language_model.lm_head": {"group_size": 64, "bits": 8, "mode": "affine"},
        "language_model.model.layers.2.mlp.switch_mlp.w1": mxfp4,
        "language_model.model.layers.2.mlp.switch_mlp.w2": mxfp4,
    }
    nn.quantize(
        model,
        group_size=32,
        bits=4,
        class_predicate=lambda path, module: hasattr(module, "to_quantized")
        and quantization.get(path, True),
    )
    mx.save_safetensors(
        str(tmp_path / "model.safetensors"), dict(tree_flatten(model.parameters()))
    )
    (tmp_path / "config.json").write_text(
        json.dumps({**cfg.to_dict(), "quantization": quantization})
    )
    monkeypatch.setattr(mistral5_loading, "load_processor", lambda *a, **k: None)

    loaded, _ = mistral5_loading.load(tmp_path)

    ids = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
    assert mx.array_equal(loaded(ids).logits, model(ids).logits).item()


def test_compaction_requires_two_mxfp4_projections() -> None:
    cfg = _tiny_config()
    text = cfg.text_config
    text.moe_latent_size = 1536
    text.moe_intermediate_size = 7168
    text.n_routed_experts = 512
    text.num_experts_per_tok = 10
    prefix = "language_model.model.layers.2.mlp.switch_mlp."
    spec = {"group_size": 32, "bits": 4, "mode": "mxfp4"}
    cfg.quantization = {"group_size": 64, "bits": 2, "mode": "affine"}
    for name in ("w1", "w2"):
        cfg.quantization[prefix + name] = spec
        assert mistral5_loading._compact_candidates(cfg) == {}
        del cfg.quantization[prefix + name]
    cfg.quantization.update({prefix + "w1": spec, prefix + "w2": spec})
    assert mistral5_loading._compact_candidates(cfg) == {prefix: 2}


@needs_nax
@pytest.mark.parametrize("mode", ["partial", "failed", "ok"])
def test_compact_load_policy(tmp_path, monkeypatch, mode):
    cfg = _tiny_config()
    source = Model(cfg)
    items = list(tree_flatten(source.parameters()))
    for i in range(2):
        mx.save_safetensors(str(tmp_path / f"{i}.safetensors"), dict(items[i::2]))
    (tmp_path / "config.json").write_text(json.dumps(cfg.to_dict()))
    events = []
    read = mistral5_loading._load_shard

    def read_shard(*args):
        events.append("read")
        return read(*args)

    def check(rows, plan):
        events.append("check")
        if mode == "failed":
            raise RuntimeError("forced canary failure")
        return mode != "partial" or events.count("check") != 3

    def pack(weights, pending):
        events.append("pack")
        return {}

    monkeypatch.setattr(mistral5_loading, "_load_shard", read_shard)
    monkeypatch.setattr(mistral5_loading, "load_processor", lambda *a, **k: None)
    monkeypatch.setattr(
        mistral5_loading, "_compact_candidates", lambda cfg: {"bank.": 2}
    )
    monkeypatch.setattr(mistral5_compact, "_can_prefill", check)
    monkeypatch.setattr(mistral5_loading, "pack_available", pack)
    loaded, _ = mistral5_loading.load(tmp_path)
    expected = ["check"] * (1 if mode == "failed" else 4)
    expected += ["read", "pack"] * 2 if mode == "ok" else ["read"] * 2
    assert events == expected
    ids = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
    assert mx.array_equal(loaded(ids).logits, source(ids).logits).item()


_D = 1536
_W = 7168
needs_metal = pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")


def _bank():
    rng = np.random.default_rng(617)
    w1 = rng.integers(2**32, size=(2, _W, _D // 8), dtype=np.uint32)
    s1 = rng.integers(120, 124, size=(2, _W, _D // 32), dtype=np.uint8)
    w2 = np.full((2, _D, _W // 8), 0x80808080, np.uint32)
    s2 = rng.integers(117, 124, size=(2, _D, _W // 32), dtype=np.uint8)
    s2[:, 0, :2] = [117, 123]
    columns = (
        np.array([0, 7, 8, 15, 16, 31, 32, 63, _W - 1]),
        np.r_[0:7, 16:33, 63:66, 511:514, 1024 : _W - 1 : 5, _W - 1],
    )
    for e, live in enumerate(columns):
        for col in live:
            shift = 4 * int(col % 8)
            word = w2[e, :, col // 8]
            word &= np.uint32(0xFFFFFFFF ^ (15 << shift))
            codes = rng.integers(16, size=_D, dtype=np.uint32)
            codes[0] = 1
            if col == _W - 1:
                codes[:] = 8
                codes[-1] = 9
            word |= codes << shift
    return (w1, s1, w2, s2), columns


def _oracle(bank, columns):
    w1, s1, w2, s2 = bank
    widths = [(len(live) + 7) // 8 * 8 for live in columns]
    offsets = np.cumsum([0, *widths], dtype=np.int32)
    rows = int(offsets[-1])
    up = np.zeros((rows, _D // 8), np.uint32)
    scales = np.zeros((rows, _D // 32), np.uint8)
    down = np.zeros(rows * (_D // 8), np.uint32)
    segments = np.empty((len(columns), _W // 16), np.uint32)
    ranks = np.full((len(columns), _W), -1, np.int32)
    for e, live in enumerate(columns):
        start, end = offsets[e : e + 2]
        up[start : start + len(live)] = w1[e, live]
        scales[start : start + len(live)] = s1[e, live]
        words = down[start * (_D // 8) : end * (_D // 8)].reshape(_D, -1)
        segments[e] = live.searchsorted(np.arange(0, _W, 16))
        for rank, col in enumerate(live.tolist()):
            ranks[e, col] = rank
            segments[e, col // 16] |= np.uint32(1 << (16 + col % 16))
            code = (w2[e, :, col // 8] >> (4 * (col % 8))) & 15
            words[:, rank // 8] |= code << (4 * (rank % 8))
    return up, scales, down, s2, offsets, segments, ranks, max(widths)


def test_compact_oracle_keeps_signed_zeros_and_original_scale_groups() -> None:
    bank, columns = _bank()
    _, _, w2, s2 = bank
    _, _, down, _, offsets, segments, ranks, cap = _oracle(bank, columns)
    assert offsets.tolist() == [0, 16, 16 + cap]
    assert segments[0, :3].tolist() == [0x81810000, 0x80010004, 0x10006]
    assert segments[1, 1] == 0xFFFF0007
    assert int(down[0]) == 0x11111111
    assert int(down[1]) == 8
    assert int(down[2 * _D - 1]) == 9
    shifts = np.arange(0, 32, 4, dtype=np.uint32)
    magnitudes = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    fp4 = np.r_[magnitudes, -magnitudes]
    for e, live in enumerate(columns):
        reduced = np.bitwise_or.reduce(w2[e], axis=0)
        present = ((reduced[:, None] >> shifts) & 7).ravel() != 0
        np.testing.assert_array_equal(np.flatnonzero(present), live)
        np.testing.assert_array_equal(ranks[e] >= 0, present)
        start, end = offsets[e : e + 2] * (_D // 8)
        words = down[start:end].reshape(_D, -1)
        for row in (0, 17, _D - 1):
            src = ((w2[e, row, :, None] >> shifts) & 15).ravel()
            dst = ((words[row, :, None] >> shifts) & 15).ravel()
            np.testing.assert_array_equal(src[live], dst[: len(live)])
            assert not dst[len(live) :].any()
            scales = np.exp2(s2[e, row].astype(int) - 127)
            restored = np.zeros(_W)
            for segment, entry in enumerate(segments[e].tolist()):
                rank = entry & 0xFFFF
                for bit in range(16):
                    if entry & (1 << (bit + 16)):
                        restored[16 * segment + bit] = (
                            fp4[dst[rank]] * scales[segment // 2]
                        )
                        rank += 1
            np.testing.assert_array_equal(restored, fp4[src] * scales.repeat(32))


@needs_metal
def test_pack_experts_matches_the_oracle_layout() -> None:
    bank, columns = _bank()
    bank[1][0, 0, :2] = [0, 254]
    bank[3][1, -1, -2:] = [254, 0]
    expected = _oracle(bank, columns)
    packed = pack_experts(*map(mx.array, bank))
    assert packed is not None
    assert len(packed) == 8
    assert type(packed[-1]) is int
    assert packed[-1] == expected[-1]
    for i, reference in enumerate(expected[:-1]):
        actual = np.asarray(packed[i])
        assert actual.shape == reference.shape
        assert actual.dtype == reference.dtype
        if i == 1:
            mask = expected[0].any(axis=1)
            actual, reference = actual[mask], reference[mask]
        np.testing.assert_array_equal(actual, reference)


@needs_metal
def test_pack_experts_rejects_empty_experts_and_nan_scales() -> None:
    bank, _ = _bank()
    w1, s1, w2, s2 = map(mx.array, bank)
    empty = bank[2].copy()
    empty[1] = 0x88888888
    assert pack_experts(w1, s1, mx.array(empty), s2) is None
    for i in (1, 3):
        args = [w1, s1, w2, s2]
        invalid = bank[i].copy()
        invalid[-1, -1, -1] = 255
        args[i] = mx.array(invalid)
        assert pack_experts(*args) is None


@needs_metal
def test_pack_experts_counts_metadata_in_the_saving() -> None:
    w1 = mx.array(np.ones((1, _W, _D // 8), np.uint32))
    s1 = mx.array(np.full((1, _W, _D // 32), 120, np.uint8))
    w2 = np.full((1, _D, _W // 8), 0x11111111, np.uint32)
    s2 = mx.array(np.full((1, _D, _W // 32), 120, np.uint8))
    assert pack_experts(w1, s1, mx.array(w2), s2) is None
    w2[:, :, :45] = 0x88888888
    assert pack_experts(w1, s1, mx.array(w2), s2) is None
    assert pack_experts(w1, s1, mx.array(w2), s2, min_saving=0.04) is not None


@needs_metal
def test_compact_decode_matches_stock_gather_qmm() -> None:
    bank, _ = _bank()
    weights = tuple(map(mx.array, bank))
    del bank
    packed = pack_experts(*weights)
    assert packed is not None
    rng = np.random.default_rng(401)
    inputs = rng.standard_normal((2, _D), dtype=np.float32)
    routes = np.array([[1, 0, 1, 1, 0, 0, 1, 0, 0, 1], [0, 1, 0, 1, 0] * 2], np.uint32)
    x = mx.array(inputs, dtype=mx.bfloat16)
    opts = dict(
        rhs_indices=mx.arange(2, dtype=mx.uint32).reshape(1, 1, 2),
        transpose=True,
        bits=4,
        group_size=32,
        mode="mxfp4",
        sorted_indices=False,
    )
    reference = []
    for token in range(2):
        row = x[token].reshape(1, 1, 1, 1, _D)
        h = mx.gather_qmm(row, *weights[:2], None, **opts)
        h = clamped_relu2_fast(h, 16.0)
        y = mx.gather_qmm(h, *weights[2:], None, **opts)
        values = np.asarray(y.astype(mx.float32)).reshape(2, _D)
        assert np.isfinite(values).all()
        assert values.any(axis=1).all()
        reference.append(values[routes[token]])
    for batch, tokens in ((1, 1), (1, 2), (2, 1)):
        n = batch * tokens
        ids = mx.array(routes[:n]).reshape(batch, tokens, 10)
        out = compact_decode(
            x[:n].reshape(batch, tokens, _D), ids, packed[:6], packed[-1]
        )
        assert out.shape == (batch, tokens, 10, _D)
        assert out.dtype == mx.bfloat16
        actual = np.asarray(out.astype(mx.float32))
        expected = np.stack(reference[:n]).reshape(out.shape)
        np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


@needs_nax
def test_compact_prefill_checks_every_plan_real_chunks_use() -> None:
    with (
        patch.object(mistral5_compact, "_can_prefill", return_value=False),
        patch.object(
            mistral5_compact,
            "project_up",
            side_effect=AssertionError("unsupported hardware"),
        ),
    ):
        assert mistral5_compact.prepare_prefill() == frozenset()
    with patch.object(mistral5_compact, "_can_prefill", return_value=True):
        with patch.object(
            mistral5_compact, "project_up", wraps=mistral5_compact.project_up
        ) as up:
            checked = mistral5_compact.prepare_prefill()
            assert len(checked) == 4
        for args, _ in up.call_args_list:
            assert args[5].size >= 8
        plans = {
            nax._plan(args[2].size, args[5].size - 1, 1536, 7168)
            for args, _ in up.call_args_list
        }
        assert checked == plans
        assert plans == {
            nax._plan(i * 10, 512, 1536, 7168) for i in (205, 2048, 4096, 8192)
        }
        with (
            patch.object(mistral5_compact, "project_down", return_value=mx.zeros((1,))),
            pytest.raises(RuntimeError, match="prefill canary"),
        ):
            mistral5_compact.prepare_prefill()


@needs_nax
def test_duplicate_plan_does_not_authorize_packing() -> None:
    plan = nax._plan(2050, 512, _D, _W)
    with (
        patch.object(mistral5_compact, "_can_prefill", return_value=True),
        patch.object(nax, "_plan", return_value=plan),
    ):
        assert not mistral5_compact.prepare_compaction()


@needs_metal
def test_only_checked_matching_plans_can_prefill() -> None:
    plan = nax._plan(2050, 512, _D, _W)
    other = plan._replace(pad=plan.pad + 1)
    empty = mx.zeros((1,))
    ranks = mx.zeros((512, 1), dtype=mx.int32)
    switch = mistral5_compact.CompactSwitch(
        nn.Module(), empty, empty, ranks, 8, frozenset({plan})
    )
    switch.eval()
    x = mx.zeros((1, 205, _D), dtype=mx.bfloat16)
    idx = mx.zeros((1, 205, 10), dtype=mx.uint32)
    with (
        patch.object(mistral5_compact, "_can_prefill", return_value=True),
        patch.object(
            mistral5_compact.CompactSwitch, "_prefill", return_value=mx.array(1)
        ),
        patch.object(
            mistral5_compact.CompactSwitch,
            "_expanded",
            return_value=lambda *args: mx.array(2),
        ),
    ):
        assert switch(x, idx).item() == 1
        for pair in ((plan, other), (other, plan), (other, other)):
            with patch.object(nax, "_plan", side_effect=pair):
                assert switch(x, idx).item() == 2


@needs_nax
def test_compaction_canary_rejects_a_wrong_decode() -> None:
    with patch.object(mistral5_compact, "_can_prefill", return_value=True):
        assert len(mistral5_compact.prepare_compaction()) == 4
        with (
            patch.object(
                mistral5_compact, "decode", return_value=mx.zeros((1, 1, 10, 1536))
            ),
            pytest.raises(RuntimeError, match="decode canary"),
        ):
            mistral5_compact.prepare_compaction()


@needs_nax
def test_compaction_canary_rejects_a_wrong_reconstruction() -> None:
    up, down = mistral5_compact._expand_kernels()

    def corrupt(**kw):
        return [mx.zeros(kw["output_shapes"][0], dtype=kw["output_dtypes"][0])]

    def bad_scales(**kw):
        if kw["output_dtypes"][0] == mx.uint8:
            return [mx.full(kw["output_shapes"][0], 127, dtype=mx.uint8)]
        return up(**kw)

    with patch.object(mistral5_compact, "_can_prefill", return_value=True):
        for kernels in ((corrupt, down), (bad_scales, down), (up, corrupt)):
            with (
                patch.object(mistral5_compact, "_expand_kernels", return_value=kernels),
                pytest.raises(RuntimeError, match="reconstruction canary"),
            ):
                mistral5_compact.prepare_compaction()


@needs_nax
def test_compact_sorted_prefill_matches_nax_gather_qmm() -> None:
    bank, columns = _bank()
    live = np.zeros((8, _W), dtype=bool)
    for expert in range(8):
        live[expert, columns[expert % 2]] = True
    weights = tuple(mx.tile(mx.array(a), (4, 1, 1)) for a in bank)
    del bank
    packed = pack_experts(*weights)
    assert packed is not None
    a, b, c, d, offsets, segments, ranks, cap = packed
    opts = dict(group_size=32, bits=4, mode="mxfp4")
    rng = np.random.default_rng(8183)
    for rows in (33, 320, 640, 817):
        xt = mx.array(rng.standard_normal((rows // 3, 1, _D)), dtype=mx.bfloat16)
        row_map = mx.arange(rows, dtype=mx.uint32) % (rows // 3)
        ids = mx.array(np.sort(rng.integers(0, 8, rows, dtype=np.uint32)))
        ref = nax.sorted_gather_qmm(
            xt, *weights[:2], None, ids, row_map=row_map, **opts
        )
        assert ref is not None
        h = project_up(xt, row_map, ids, a, b, offsets, ranks, cap)
        masked = mx.where(mx.array(live)[ids][:, None, :], ref, mx.zeros_like(ref))
        np.testing.assert_array_equal(
            np.asarray(h.view(mx.uint16)), np.asarray(masked.view(mx.uint16))
        )
        expected = nax.sorted_gather_qmm(
            clamped_relu2_fast(ref, 16.0), *weights[2:], None, ids, **opts
        )
        assert expected is not None
        out = project_down(clamped_relu2_fast(h, 16.0), ids, c, d, offsets, segments)
        np.testing.assert_array_equal(
            np.asarray(out.view(mx.uint16)), np.asarray(expected.view(mx.uint16))
        )


def test_load_skips_the_vision_encoder_and_unrequested_mtp(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _tiny_config(with_vision=True)
    model = Model(cfg)
    model.language_model.attach_mtp()
    mx.save_safetensors(
        str(tmp_path / "model.safetensors"), dict(tree_flatten(model.parameters()))
    )
    (tmp_path / "config.json").write_text(json.dumps(cfg.to_dict()))
    monkeypatch.setattr(mistral5_loading, "load_processor", lambda *a, **k: None)
    read: list[str] = []
    original_load = mx.load

    def tracked_load(*args, **kwargs):
        values = original_load(*args, **kwargs)
        read.extend(values)
        return values

    monkeypatch.setattr(mx, "load", tracked_load)

    loaded, _ = mistral5_loading.load(tmp_path, load_vision=False)

    assert loaded.vision_tower is None
    assert any(key.startswith("language_model.") for key in read)
    skipped = ("vision_tower.", "multi_modal_projector.", "language_model.mtp.")
    assert not any(key.startswith(skipped) for key in read)
    ids = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
    assert mx.array_equal(loaded(ids).logits, model(ids).logits).item()


_RELEASE_VOCAB = 128
_RELEASE_SPECIALS = [
    "<unk>",
    "<s>",
    "</s>",
    "[INST]",
    "[/INST]",
    "[AVAILABLE_TOOLS]",
    "[/AVAILABLE_TOOLS]",
    "[TOOL_RESULTS]",
    "[/TOOL_RESULTS]",
    "[TOOL_CALLS]",
    "[IMG]",
    "<pad>",
    "[IMG_BREAK]",
    "[IMG_END]",
]


def _release_params() -> dict:
    dsa = {"topk": 8, "n_heads": 2, "head_dim": 32, "norm_eps": 1e-6}
    return {
        "dim": 64,
        "n_layers": 4,
        "head_dim": 32,
        "hidden_dim": 128,
        "n_heads": 2,
        "n_kv_heads": 1,
        "vocab_size": _RELEASE_VOCAB,
        "hybrid_layer_pattern": "M-*E",
        "dsa": {**dsa, "sharing": "off,off,full,off"},
        "moe": {
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "expert_hidden_dim": 64,
            "expert_latent_dim": 64,
            "routed_scale": 3.16,
        },
        "mtp": {
            "n_layers": 1,
            "depth": 3,
            "is_moe": True,
            "shortcut_moe": True,
            "dsa": dsa,
        },
        "gdp": {
            "n_qk_heads": 2,
            "n_v_heads": 2,
            "qk_head_dim": 32,
            "v_head_dim": 32,
            "conv_kernel_size": 4,
            "num_householder": 3,
        },
        "residual": {
            "wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}
        },
        "vision_encoder": {
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "image_size": 56,
        },
    }


def _release_shapes() -> dict[str, tuple[int, ...]]:
    shapes = {
        "tok_embeddings.weight": (_RELEASE_VOCAB, 64),
        "output.weight": (_RELEASE_VOCAB, 64),
        "norm.weight": (64,),
        "wide_residual_readout.read_logit": (3,),
        "mtp_linear.weight": (64, 128),
        "mtp_norm.weight": (64,),
        "mtp_norm_e.weight": (64,),
        "mtp_norm_h.weight": (64,),
        "layers.0.attention.decay.A_log": (2,),
        "layers.0.attention.decay.dt_bias": (2,),
        "layers.0.attention.o_norm.weight": (64,),
        "layers.1.ffn.ffn.w1.weight": (128, 64),
        "layers.1.ffn.ffn.w2.weight": (64, 128),
        "layers.3.shortcut_moe_reader.read_logit": (3,),
        "vision_encoder.patch_conv.weight": (64, 3, 14, 14),
        "vision_encoder.ln_pre.weight": (64,),
        "patch_merger.merging_layer.weight": (64, 256),
        "pre_mm_projector_norm.weight": (64,),
        "vision_language_adapter.w_in.weight": (64, 64),
        "vision_language_adapter.w_out.weight": (64, 64),
    }
    gdp = {"wq": 64, "wk": 192, "wv": 192, "wo_gate": 64, "w_decay": 2, "w_beta": 6}
    for name, rows in gdp.items():
        shapes[f"layers.0.attention.{name}.weight"] = (rows, 64)
    for name in ("q", "k", "v"):
        shapes[f"layers.0.attention.{name}_conv1d.weight"] = (gdp[f"w{name}"], 4)
    shapes["layers.0.attention.wo.weight"] = (64, 64)
    mqa = {"wq": (64, 64), "wk": (32, 64), "wv": (32, 64), "wo": (64, 64)}
    indexer = {"wq_b": (64, 64), "wk": (32, 64), "weights_proj": (2, 64)}
    moe = {
        "gate.weight": (4, 64),
        "routed_expert_down_proj.weight": (64, 64),
        "routed_expert_norm.weight": (64,),
        "routed_expert_up_proj.weight": (64, 64),
        "shared_experts.w1.weight": (64, 64),
        "shared_experts.w2.weight": (64, 64),
        "shortcut_moe_pre_norm.weight": (64,),
        "ffn_norm.weight": (64,),
    }
    for attention, ffn in (("layers.2", "layers.3"), ("mtp_layers.0", "mtp_layers.0")):
        for name, shape in mqa.items():
            shapes[f"{attention}.attention.{name}.weight"] = shape
        for name, shape in indexer.items():
            shapes[f"{attention}.attention.indexer.{name}.weight"] = shape
        for norm, width in (("k_norm", 32), ("q_input_norm", 64)):
            for part in ("weight", "bias"):
                shapes[f"{attention}.attention.indexer.{norm}.{part}"] = (width,)
        shapes[f"{attention}.attention_norm.weight"] = (64,)
        for name, shape in moe.items():
            shapes[f"{ffn}.{name}"] = shape
    for layer, kind in (
        ("0", "attention"),
        ("1", "ffn"),
        ("2", "attention"),
        ("3", "ffn"),
    ):
        shapes[f"layers.{layer}.{kind}_norm.weight"] = (64,)
        for part in ("reader.read", "writer.write", "writer.discount.retention"):
            shapes[f"layers.{layer}.{kind}_connection.{part}_logit"] = (3,)
    vision = "vision_encoder.transformer.layers.0"
    for name in ("wq", "wk", "wv", "wo"):
        shapes[f"{vision}.attention.{name}.weight"] = (64, 64)
    for name, shape in (("w1", (128, 64)), ("w2", (64, 128)), ("w3", (128, 64))):
        shapes[f"{vision}.feed_forward.{name}.weight"] = shape
    shapes[f"{vision}.attention_norm.weight"] = (64,)
    shapes[f"{vision}.ffn_norm.weight"] = (64,)
    return shapes


def _write_release(path):
    path.mkdir()
    keys = iter(mx.random.split(mx.random.key(0), 256))
    tensors = {
        name: (0.1 * mx.random.normal(shape, key=next(keys))).astype(mx.bfloat16)
        for name, shape in _release_shapes().items()
    }
    for name in [n for n, t in tensors.items() if t.ndim == 2 and t.shape[1] % 32 == 0]:
        rows, cols = tensors[name].shape
        tensors[name.removesuffix("weight") + "qscale_weight"] = mx.ones(
            (rows, cols // 32)
        )
    for layer in ("layers.3", "mtp_layers.0"):
        tensors[f"{layer}.router_biases"] = mx.zeros((4,))
        for expert in range(4):
            for proj in ("w1", "w2"):
                weight = mx.random.normal((64, 64), key=next(keys))
                packed, scales = mx.quantize(
                    weight, group_size=32, bits=4, mode="mxfp4"
                )
                stem = f"{layer}.experts.{expert}.{proj}"
                tensors[f"{stem}.weight"] = packed.view(mx.uint8)
                tensors[f"{stem}.weight_scale"] = scales
    mx.save_safetensors(str(path / "consolidated-00001-of-00001.safetensors"), tensors)
    (path / "params.json").write_text(json.dumps(_release_params()))
    tekken = {
        "config": {
            "pattern": r"\s+|\S+",
            "default_vocab_size": 256 + len(_RELEASE_SPECIALS),
            "default_num_special_tokens": len(_RELEASE_SPECIALS),
        },
        "vocab": [
            {"rank": rank, "token_bytes": base64.b64encode(bytes([rank])).decode()}
            for rank in range(256)
        ],
        "special_tokens": [
            {"rank": rank, "token_str": token, "is_control": True}
            for rank, token in enumerate(_RELEASE_SPECIALS)
        ],
    }
    (path / "tekken.json").write_text(json.dumps(tekken))
    return tensors


def test_oq_builds_load_from_the_release_directory(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "release"
    released = _write_release(source)
    tokens = mx.random.randint(14, _RELEASE_VOCAB, (4, 32), key=mx.random.key(1))
    monkeypatch.setattr(oq, "_load_calibration_data", lambda *a, **k: tokens)
    with pytest.raises(ValueError, match="oQ4 keeps those experts"):
        oq.quantize_oq_streaming(str(source), str(tmp_path / "oq5"), 5)
    image_ids = mx.array([[1, 3, 10, 4, 20]], dtype=mx.int32)
    pixels = mx.random.normal((1, 3, 28, 28), key=mx.random.key(2))
    for level, enhanced in ((4, False), (3, True)):
        output = tmp_path / f"oq{level}"
        oq.quantize_oq_streaming(
            str(source),
            str(output),
            level,
            enhanced=enhanced,
            preserve_mtp=True,
            imatrix_num_samples=len(tokens),
            imatrix_seq_length=tokens.shape[1],
        )
        model, processor = mistral5_loading.load(output, load_mtp=True)
        language = model.language_model
        assert language.get_mtp_module() is not None
        assert processor.tokenizer.convert_tokens_to_ids("[IMG]") == 10
        logits = model(image_ids, pixel_values=pixels, image_sizes=[[28, 28]]).logits
        assert mx.all(mx.isfinite(logits)).item()
        experts = language.model.layers[1].mlp.switch_mlp.w1
        if level == 4:
            packed = mx.stack(
                [released[f"layers.3.experts.{e}.w1.weight"] for e in range(4)]
            )
            assert mx.array_equal(experts.weight.view(mx.uint8), packed).item()
        else:
            assert (experts.bits, experts.mode) == (3, "affine")
            report = json.loads((output / "oq_imatrix_report.json").read_text())
            assert report["refine"]["status"] == "done"


def test_oq3_5_keeps_the_oq3_plan_and_the_release_routed_up(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "release"
    _write_release(source)
    tokens = mx.random.randint(14, _RELEASE_VOCAB, (4, 32), key=mx.random.key(1))
    monkeypatch.setattr(oq, "_load_calibration_data", lambda *a, **k: tokens)
    with pytest.raises(ValueError, match="choose oQ3 or a higher level"):
        oq.quantize_oq_streaming(str(source), str(tmp_path / "oq2.5"), 2.5)
    with pytest.raises(ValueError, match="below oQ3.5"):
        oq.quantize_oq_streaming(
            str(source), str(tmp_path / "oq3.5h"), 3.5, hadamard=True
        )
    plans = {}
    for level in (3, 3.5):
        output = tmp_path / f"oq{level}"
        oq.quantize_oq_streaming(str(source), str(output), level)
        plans[level] = json.loads((output / "config.json").read_text())["quantization"]
    up = plans[3.5].pop("language_model.model.layers.1.mlp.switch_mlp.w1")
    assert up == {"bits": 4, "group_size": 32, "mode": "mxfp4"}
    assert plans[3.5] == plans[3]


def test_patch_merger_matches_unfold_order() -> None:
    merger = MistralLarge5PatchMerger(_tiny_config(with_vision=True))
    x = mx.arange(16 * 32, dtype=mx.float32).reshape(16, 32)
    merger.merging_layer.weight = mx.eye(32, 32 * 4, dtype=mx.float32)
    out = merger(x, mx.array([[56, 56]]))
    mx.eval(out)
    assert out.shape == (4, 32)
    assert out[0, 0].item() == x[0, 0].item()
    assert out[0, 1].item() == x[1, 0].item()
    assert out[0, 2].item() == x[4, 0].item()
    assert out[0, 3].item() == x[5, 0].item()


def test_output_parser_normalizes_mistral5_think_tokens() -> None:
    class _FakeTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return {"[THINK]": [34], "[/THINK]": [35]}.get(text, [100])

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "".join(
                {34: "[THINK]", 35: "[/THINK]", 100: "hi"}.get(i, "") for i in ids
            )

    tok = _FakeTok()
    factory = detect_output_parser("nemochonk", tok, {"model_type": "mistral_large5"})
    assert factory is not None
    assert factory.kind == "mistral_large5"
    session = factory.create_session(tok)
    assert session.process_token(34).stream_text == "<think>\n"
    assert session.process_token(100).stream_text == "hi"
    assert session.process_token(35).stream_text == "</think>"


@pytest.mark.parametrize("accepted", [0, 1, 3])
def test_mtp_verify_and_gdp_rollback_matches_clean_decode(accepted: int) -> None:
    mx.random.seed(123)
    lm = Model(_tiny_config()).language_model
    prefix = mx.array([[3, 7, 11]], dtype=mx.int32)
    draft_block = mx.array([[15, 21, 29, 37]], dtype=mx.int32)
    next_tok = mx.array([[42]], dtype=mx.int32)

    spec_cache = lm.make_cache()
    lm(prefix, cache=spec_cache)
    verify_out = lm(draft_block, cache=spec_cache, return_hidden=True)
    lm.rollback_speculative_cache(spec_cache, verify_out.gdn_states, accepted, 4)
    spec_next = lm(next_tok, cache=spec_cache).logits

    ref_cache = lm.make_cache()
    lm(prefix, cache=ref_cache)
    lm(draft_block[:, : accepted + 1], cache=ref_cache)
    ref_next = lm(next_tok, cache=ref_cache).logits

    assert mx.max(mx.abs(spec_next - ref_next)).item() < 1e-4


@pytest.mark.parametrize("offload", [False, True])
def test_gdp_prefill_conv_state_does_not_hold_the_chunk(tmp_path, offload) -> None:
    model = Model(_tiny_config())
    if offload:
        _save_offload_checkpoint(model, tmp_path)
        apply_moe_expert_offload(model, tmp_path, 0.5)
    lm = model.language_model
    attn = lm.model.layers[0].self_attn
    cache = lm.make_cache()[0]
    x = mx.random.normal((1, 4096, attn.hidden_size), key=mx.random.key(3))
    mx.eval(lm.parameters(), x)
    out = attn(x, cache=cache)
    if offload:
        mx.eval(out)
    else:
        mx.eval(out, cache[0], cache[1])
    del out
    del x
    mx.synchronize()
    state_bytes = cache[0].nbytes
    before = mx.get_active_memory()
    cache[0] = None
    mx.synchronize()
    assert before - mx.get_active_memory() < 2 * state_bytes


@needs_metal
def test_gdp_decode_compile_preserves_verify_mode_and_rollback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lm = Model(_tiny_config(pattern="M-")).language_model
    lm.set_dtype(mx.bfloat16)
    projection = lm.layers[0].self_attn.wqkv_gate
    linear_call = nn.Linear.__call__
    timed = set()

    def project(layer, x):
        y = linear_call(layer, x)
        if layer is projection and _is_armed():
            if x.shape not in timed:
                timed.add(x.shape)
                mx.eval(layer.weight)
            return y + mx.array(0.25, dtype=y.dtype)
        return y

    monkeypatch.setattr(nn.Linear, "__call__", project)
    prefix = mx.array([[3, 7, 11, 13, 17]], dtype=mx.int32)
    draft = mx.array([[15, 21, 29, 37]], dtype=mx.int32)
    next_token = mx.array([[42]], dtype=mx.int32)

    def replay(armed):
        cache = lm.make_cache()
        mx.eval(lm(prefix, cache=cache).logits)
        set_verify_qmm_armed(armed)
        try:
            verify = lm(draft, cache=cache, return_hidden=True, n_confirmed=1)
        finally:
            set_verify_qmm_armed(False)
        result = [verify.logits, verify.hidden_states]
        result.extend(
            value
            for _, value in tree_flatten(verify.gdn_states)
            if isinstance(value, mx.array)
        )
        mx.eval(result)
        lm.rollback_speculative_cache(cache, verify.gdn_states, 1, draft.shape[1])
        result.extend(cache[0].cache)
        result.append(lm(next_token, cache=cache).logits)
        mx.eval(result)
        return result

    lm.train()
    expected = {armed: replay(armed) for armed in (True, False)}
    assert not mx.array_equal(expected[True][0], expected[False][0]).item()

    compile_modes = set()
    compile_graph = mx.compile

    def record_compile(fun, *args, **kwargs):
        compile_modes.add(_is_armed())
        return compile_graph(fun, *args, **kwargs)

    lm.eval()
    timed.clear()
    monkeypatch.setattr(mx, "compile", record_compile)
    for armed in (True, False, True):
        actual, reference = replay(armed), expected[armed]
        assert len(actual) == len(reference)
        for a, b in zip(actual, reference):
            assert a.shape == b.shape and a.dtype == b.dtype
            assert mx.array_equal(a.view(mx.uint8), b.view(mx.uint8)).item()
    assert compile_modes == {True, False}

    projection.update({"weight": mx.zeros_like(projection.weight)})
    lm.train()
    updated = replay(True)
    assert not mx.array_equal(updated[0], expected[True][0]).item()
    lm.eval()
    for a, b in zip(replay(True), updated):
        assert mx.array_equal(a.view(mx.uint8), b.view(mx.uint8)).item()


@pytest.mark.skipif(
    not mx.metal.is_available() or mx.default_device() != mx.gpu,
    reason="requires Metal GPU",
)
def test_gdp_single_token_decode_compile_matches_eager(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lm = Model(_tiny_config(pattern="M-ME")).language_model
    lm.set_dtype(mx.bfloat16)
    prefix = mx.array([[3, 7, 11, 13, 17]], dtype=mx.int32)
    tokens = [mx.array([[tok]], dtype=mx.int32) for tok in (21, 29, 37)]

    def run(return_hidden: bool):
        cache = lm.make_cache()
        mx.eval(lm(prefix, cache=cache).logits)
        out = []
        for tok in tokens:
            res = lm(tok, cache=cache, return_hidden=return_hidden)
            out.append(res.logits)
            if return_hidden:
                out.append(res.hidden_states)
                out.extend(
                    value
                    for _, value in tree_flatten(res.gdn_states)
                    if isinstance(value, mx.array)
                )
        for layer_cache in cache:
            out.extend(layer_cache.cache)
        mx.eval(out)
        return out

    lm.train()
    expected = {rh: run(rh) for rh in (False, True)}

    compiled = 0
    compile_graph = mx.compile

    def record_compile(fun, *args, **kwargs):
        nonlocal compiled
        compiled += 1
        return compile_graph(fun, *args, **kwargs)

    monkeypatch.setattr(mx, "compile", record_compile)
    lm.eval()
    for rh in (False, True):
        actual, reference = run(rh), expected[rh]
        assert len(actual) == len(reference)
        for a, b in zip(actual, reference):
            assert a.shape == b.shape and a.dtype == b.dtype
            assert mx.array_equal(a.view(mx.uint8), b.view(mx.uint8)).item()
    assert compiled == 4


@pytest.mark.parametrize(
    ("head_dim", "q_len", "kv_len", "topk"), [(64, 20, 40, 16), (256, 64, 96, 64)]
)
def test_sparse_mqa_gathered_matches_dense_masked_sdpa(
    head_dim: int, q_len: int, kv_len: int, topk: int
) -> None:
    mx.random.seed(37)
    cfg = TextConfig(
        hidden_size=128,
        num_attention_heads=16,
        num_key_value_heads=1,
        head_dim=head_dim,
        intermediate_size=256,
        hybrid_layer_pattern="*",
        index_topk=topk,
    )
    attn = mistral5_sparse_mqa.MistralSparseMQAAttention(cfg, has_indexer=False)

    for batch in (1, 2):
        q = mx.random.normal((batch, 16, q_len, head_dim)).astype(mx.bfloat16)
        k = mx.random.normal((batch, 1, kv_len, head_dim)).astype(mx.bfloat16)
        v = mx.random.normal((batch, 1, kv_len, head_dim)).astype(mx.bfloat16)
        q_pos = mx.arange(kv_len - q_len, kv_len, dtype=mx.int32)[None, :, None]
        rand_scores = mx.random.normal((batch, q_len, kv_len))
        rand_scores = mx.where(
            mx.arange(kv_len)[None, None, :] <= q_pos, rand_scores, -1e9
        )
        idx = mx.argpartition(-rand_scores, kth=topk - 1, axis=-1)[..., :topk].astype(
            mx.int32
        )
        valid = idx <= q_pos

        got = attn._sparse_mqa(q, k, v, idx, None)
        sel_mask = mx.zeros((batch, q_len, kv_len), dtype=mx.bool_)
        b_i = mx.arange(batch, dtype=mx.int32)[:, None, None]
        l_i = mx.arange(q_len, dtype=mx.int32)[None, :, None]
        sel_mask = sel_mask.at[b_i, l_i, idx].add(valid)
        ref = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=attn.scale, mask=sel_mask[:, None, :, :]
        )
        diff = mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item()
        assert diff < 2e-2


@pytest.mark.parametrize(
    ("kwargs", "effort"),
    [
        ({"enable_thinking": False}, "low"),
        ({"reasoning_effort": "none"}, "low"),
        ({"reasoning_effort": "minimal"}, "low"),
        ({"enable_thinking": False, "reasoning_effort": "off"}, "low"),
        ({"reasoning_effort": "medium"}, "high"),
        ({"reasoning_effort": "xhigh"}, "max"),
    ],
)
def test_reasoning_effort_renders_a_trained_level(kwargs, effort) -> None:
    _apply_template_thinking_mode("mistral_large5", kwargs)
    prompt = _TemplateTok().apply_chat_template(
        [{"role": "user", "content": "hi"}], **kwargs
    )
    assert (
        prompt
        == f'<s>[MODEL_SETTINGS]{{"reasoning_effort": "{effort}"}}[/MODEL_SETTINGS][INST]hi[/INST]'
    )


def test_chat_template_keeps_mid_system_and_history_prefix() -> None:
    tok = _TemplateTok()
    assert chat_template_preserves_mid_system(
        tok, preceding_role="user", placement="tail"
    )
    assert chat_template_preserves_mid_system(
        tok, preceding_role="tool", placement="tail"
    )

    t1 = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hello"},
    ]
    t2 = t1 + [
        {
            "role": "assistant",
            "reasoning_content": "plan",
            "content": "",
            "tool_calls": [
                {"function": {"name": "Read", "arguments": {"path": "a.py"}}}
            ],
        },
        {"role": "tool", "content": "ok"},
        {"role": "system", "content": "reminder"},
        {"role": "user", "content": "next"},
    ]
    assert tok.apply_chat_template(t2).startswith(tok.apply_chat_template(t1))


def test_scheduler_hot_cache_only_prefix_hit_mistral_large5() -> None:
    cfg = _tiny_config(with_vision=False, index_topk=8)
    model = Model(cfg)
    adapter = VLMModelAdapter(model)

    class _FakeTok:
        eos_token_id = 2
        eos_token_ids = {2}

        def encode(self, text: str, **kw):
            del kw
            return [int(x) for x in text.split()]

        def decode(self, ids, **kw):
            del kw
            return " ".join(str(i) for i in ids)

    with tempfile.TemporaryDirectory() as td:
        sc = SchedulerConfig(
            paged_cache_block_size=256,
            max_num_seqs=2,
            paged_ssd_cache_dir=td,
            hot_cache_only=True,
            hot_cache_max_size=256 * 1024 * 1024,
            completion_batch_size=2,
            prefill_step_size=512,
        )
        sched = Scheduler(adapter, _FakeTok(), sc)

        p1 = [10 + (i % 100) for i in range(2100)]
        r1 = Request(
            request_id="ml5-t1",
            prompt=" ".join(str(x) for x in p1),
            prompt_token_ids=p1,
            sampling_params=SamplingParams(max_tokens=2, temperature=0.0),
        )
        sched.add_request(r1)
        while not r1.is_finished():
            sched.step()
        assert r1.cached_tokens == 0

        p2 = p1 + [50, 51, 52, 53]
        r2 = Request(
            request_id="ml5-t2",
            prompt=" ".join(str(x) for x in p2),
            prompt_token_ids=p2,
            sampling_params=SamplingParams(max_tokens=2, temperature=0.0),
        )
        sched.add_request(r2)
        while not r2.is_finished():
            sched.step()
        assert r2.cached_tokens == 2099


def test_vlm_prompt_formatting_preserves_text_prefix_for_image_turns() -> None:
    tok = _TemplateTok()
    eng = VLMBatchedEngine.__new__(VLMBatchedEngine)
    eng._tokenizer = tok
    eng._processor = SimpleNamespace(tokenizer=tok)
    eng._vlm_model = SimpleNamespace(config=_tiny_config(with_vision=True))
    eng._model_type = "mistral_large5"
    eng._enable_thinking = None

    tools = [{"type": "function", "function": {"name": "Read", "parameters": {}}}]
    t1 = [
        {"role": "system", "content": "You are Claude Code."},
        {"role": "user", "content": "Read diagram.png"},
        {
            "role": "assistant",
            "reasoning_content": "reading file",
            "content": "",
            "tool_calls": [
                {"function": {"name": "Read", "arguments": {"path": "a.png"}}}
            ],
        },
        {"role": "tool", "content": "Image loaded"},
    ]
    t2 = t1 + [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,xxx"},
                },
                {"type": "text", "text": "What is in this diagram?"},
            ],
        }
    ]

    p_text = eng._apply_chat_template(t1, tools=tools, add_generation_prompt=True)
    p_vlm, img_ranges, fmt_msgs, tpl_target = eng._render_vlm_prompt(
        t2,
        model_type="mistral_large5",
        num_images=1,
        num_audios=0,
        num_videos=0,
        chat_template_kwargs=None,
        tools=tools,
        is_partial=False,
    )
    assert tpl_target is tok
    assert img_ranges == [(4, 1)]
    assert p_vlm.startswith(p_text)
    assert "[IMG]What is in this diagram?" in p_vlm
    p_prefix = tpl_target.apply_chat_template(
        fmt_msgs[: img_ranges[0][0]],
        tools=tools,
        tokenize=False,
        add_generation_prompt=False,
    )
    assert p_prefix == p_text



def test_snapshot_rollback_all_accept_lengths_matches_serial() -> None:
    """Force rejection at every accept length (0, 1, 2) for depth=3 (block_size=4)
    and verify conv_state, GDP state, cache offsets, and subsequent decode logits
    match serial decoding."""
    from omlx.patches.mistral_large5.language import LanguageModel

    mx.random.seed(7)
    cfg = _tiny_config(with_vision=False).text_config
    lm = LanguageModel(cfg)
    mx.eval(lm.parameters())

    prompt = mx.array([[1, 4, 7, 11, 15]], dtype=mx.int32)
    block = [21, 22, 23, 24]  # block_size = 4 (depth = 3)
    follow = [31, 32]

    for accepted in (0, 1, 2):
        # 1. Speculative verify + snapshot rollback + 2 follow-up decode steps
        spec_cache = lm.make_cache()
        _ = lm(prompt, cache=spec_cache)
        mx.eval(spec_cache)

        v_out = lm(mx.array([block], dtype=mx.int32), cache=spec_cache, return_hidden=True)
        mx.eval(v_out.logits, spec_cache)
        assert v_out.gdn_states is not None and len(v_out.gdn_states) > 0
        assert all(entry[0] == "snapshot" for entry in v_out.gdn_states)

        lm.rollback_speculative_cache(
            spec_cache, v_out.gdn_states, accepted, block_size=len(block)
        )
        mx.eval(spec_cache)

        spec_logits = []
        for tok in follow:
            o = lm(mx.array([[tok]], dtype=mx.int32), cache=spec_cache)
            mx.eval(o.logits)
            spec_logits.append(o.logits)

        # 2. Pure serial decoding over the exact confirmed prefix + follow-up tokens
        ser_cache = lm.make_cache()
        _ = lm(prompt, cache=ser_cache)
        for tok in block[: accepted + 1]:
            _ = lm(mx.array([[tok]], dtype=mx.int32), cache=ser_cache)
        ser_logits = []
        for tok in follow:
            o = lm(mx.array([[tok]], dtype=mx.int32), cache=ser_cache)
            mx.eval(o.logits)
            ser_logits.append(o.logits)

        mx.eval(spec_cache, ser_cache)

        # Verify cache states (conv_state, GDP recurrent state, and offsets) match
        from mlx_lm.models.cache import ArraysCache, CacheList, KVCache

        gdp_checked = 0
        kv_checked = 0
        for sc, rc in zip(spec_cache, ser_cache):
            if isinstance(sc, ArraysCache):
                gdp_checked += 1
                conv_diff = mx.max(mx.abs(sc[0].astype(mx.float32) - rc[0].astype(mx.float32))).item()
                gdp_diff = mx.max(mx.abs(sc[1].astype(mx.float32) - rc[1].astype(mx.float32))).item()
                assert conv_diff < 1e-4, f"accepted={accepted} conv_diff={conv_diff}"
                assert gdp_diff < 1e-4, f"accepted={accepted} gdp_diff={gdp_diff}"
            elif isinstance(sc, KVCache):
                kv_checked += 1
                assert sc.offset == rc.offset
            elif isinstance(sc, CacheList):
                for s_sub, r_sub in zip(sc.caches, rc.caches):
                    kv_checked += 1
                    assert s_sub.offset == r_sub.offset
        assert gdp_checked > 0 and kv_checked > 0

        # Verify follow-up decode logits match serial decode
        for step_idx, (sl, rl) in enumerate(zip(spec_logits, ser_logits)):
            diff = mx.max(mx.abs(sl.astype(mx.float32) - rl.astype(mx.float32))).item()
            assert diff < 1e-3, f"accepted={accepted} step={step_idx} logit_diff={diff}"


def test_batched_rollback_ragged_accepted_matches_serial() -> None:
    """Ragged per-row accepted lengths [0, 2, 1] on merged ArraysCache + BatchKVCache
    + CacheList must match independent per-row serial decoding."""
    from omlx.patches.mlx_lm_mtp import batch_generator as mtp_bg

    mx.random.seed(11)
    model = Model(_tiny_config(pattern="M-M*E*"))
    lm = model.language_model
    mx.eval(lm.parameters())

    prompts = [
        [1, 4, 7, 11, 15, 19],
        [2, 5, 8, 12, 16, 20, 24, 28, 32, 36],
        [3, 6, 9, 13],
    ]
    blocks = [
        [41, 42, 43, 44],
        [51, 52, 53, 54],
        [61, 62, 63, 64],
    ]
    accepted = [0, 2, 1]
    follow = [
        [71, 72],
        [81, 82],
        [91, 92],
    ]

    # 1. Prefill each row independently, then merge into one batched prompt cache.
    row_caches = []
    for p in prompts:
        c = lm.make_cache()
        mx.eval(lm(mx.array([p], dtype=mx.int32), cache=c).logits)
        row_caches.append(c)
    batched_cache = mtp_bg._merge_row_caches(row_caches)

    # 2. Batched verify + ragged rollback + 2 follow-up batched decode steps.
    v_out = lm(mx.array(blocks, dtype=mx.int32), cache=batched_cache, return_hidden=True)
    mx.eval(v_out.logits, batched_cache)
    assert v_out.gdn_states is not None and len(v_out.gdn_states) > 0
    assert all(entry[0] == "snapshot" for entry in v_out.gdn_states)

    ret = lm.rollback_speculative_cache(batched_cache, v_out.gdn_states, accepted, 4)
    assert ret == max(accepted)
    mx.eval(batched_cache)

    batched_logits = []
    for step in range(2):
        toks = mx.array([[follow[r][step]] for r in range(3)], dtype=mx.int32)
        out = lm(toks, cache=batched_cache).logits
        mx.eval(out)
        batched_logits.append(out)

    # 3. Independent serial decode per row with exact accepted prefix.
    for r in range(3):
        sc = lm.make_cache()
        lm(mx.array([prompts[r]], dtype=mx.int32), cache=sc)
        for tok in blocks[r][: accepted[r] + 1]:
            lm(mx.array([[tok]], dtype=mx.int32), cache=sc)
        for step in range(2):
            ref = lm(mx.array([[follow[r][step]]], dtype=mx.int32), cache=sc).logits
            mx.eval(ref)
            diff = mx.max(
                mx.abs(
                    batched_logits[step][r : r + 1].astype(mx.float32)
                    - ref.astype(mx.float32)
                )
            ).item()
            assert diff < 1e-3, f"row={r} step={step} diff={diff}"


def test_batched_multi_request_mtp_matches_standard_decode() -> None:
    """Multi-request BatchGenerator with Lightning MTP enabled must match standard
    greedy decoding across concurrent prompts of different lengths."""
    from omlx.patches.mlx_lm_mtp import apply_mlx_lm_mtp_patch, cache_rollback

    assert apply_mlx_lm_mtp_patch()
    cache_rollback.apply()

    mx.random.seed(13)
    model = Model(_tiny_config(pattern="M-M*E"))
    lm = model.language_model
    lm.attach_mtp()
    mx.eval(model.parameters())

    prompts = [
        mx.random.randint(3, 128, (24,), key=mx.random.key(101)).tolist(),
        mx.random.randint(3, 128, (9,), key=mx.random.key(102)).tolist(),
    ]

    def run(use_mtp: bool) -> list[list[int]]:
        lm.configure_mtp(use_mtp, depth=3)
        assert lm._omlx_mtp_multi_request is use_mtp
        assert lm._omlx_mtp_batch_rollback is use_mtp
        assert lm._omlx_mtp_max_batch == 2
        assert model._omlx_mtp_multi_request is use_mtp
        assert model._omlx_mtp_batch_rollback is use_mtp
        assert model._omlx_mtp_max_batch == 2
        gen = BatchGenerator(
            VLMModelAdapter(model),
            max_tokens=10,
            prefill_step_size=64,
            prefill_batch_size=len(prompts),
            completion_batch_size=len(prompts),
            sampler=lambda logprobs: mx.argmax(logprobs, -1),
        )
        try:
            uids = gen.insert(prompts)
            tokens: dict[int, list[int]] = {uid: [] for uid in uids}
            while any(len(row) < 10 for row in tokens.values()):
                for resp in gen.next()[1]:
                    tokens[resp.uid].append(int(resp.token))
        finally:
            gen.close()
        return [tokens[uid][:10] for uid in uids]

    assert run(True) == run(False)


def test_mtp_max_batch_cap_eligibility() -> None:
    """_is_mtp_batch_eligible respects optional _omlx_mtp_max_batch (2 on mistral_large5)
    while leaving uncapped models unaffected."""
    from omlx.patches.mlx_lm_mtp import batch_generator as mtp_bg

    model = Model(_tiny_config(pattern="M-M*E"))
    lm = model.language_model
    lm.attach_mtp()
    lm.configure_mtp(True, depth=3)
    adapter = VLMModelAdapter(model)

    def fake_batch(host, uids):
        return SimpleNamespace(
            model=host,
            uids=uids,
            samplers=[None] * len(uids),
            logits_processors=[None] * len(uids),
        )

    assert mtp_bg._is_mtp_batch_eligible(fake_batch(adapter, [1, 2])) is True
    assert mtp_bg._ineligibility_reason(fake_batch(adapter, [1, 2])) == ""
    assert mtp_bg._is_mtp_batch_eligible(fake_batch(adapter, [1, 2, 3])) is False
    assert mtp_bg._is_mtp_batch_eligible(fake_batch(adapter, [1, 2, 3, 4])) is False
    assert "_omlx_mtp_max_batch=2" in mtp_bg._ineligibility_reason(
        fake_batch(adapter, [1, 2, 3, 4])
    )

    # Models without _omlx_mtp_max_batch remain eligible for larger batches.
    uncapped = SimpleNamespace(
        mtp=object(),
        mtp_forward=lambda *a, **k: None,
        _omlx_mtp_decode_enabled=True,
        _omlx_mtp_multi_request=True,
    )
    assert mtp_bg._is_mtp_batch_eligible(fake_batch(uncapped, [1, 2, 3, 4])) is True
    assert mtp_bg._ineligibility_reason(fake_batch(uncapped, [1, 2, 3, 4])) == ""


@needs_metal
def test_metal3_sparse_mqa_and_indexer_match_reference() -> None:
    """Metal 3 simdgroup_matrix sparse MQA (sg4_bk32) and tiled indexer (32x32)
    must match the pure-MLX reference including causal masking and strided KV views."""
    scale = 256**-0.5

    # 1. Sparse MQA (sg4_bk32) with strided KV cache views and causal-masked indices.
    for seed, q_len, kv_len, topk in ((61, 64, 160, 64), (62, 96, 256, 128)):
        rng = mx.random.split(mx.random.key(seed), 4)
        # Strided Q (transposed from [1, L, H, D]) and strided KV (sliced from larger cache).
        q = (
            mx.random.normal((1, q_len, 16, 256), key=rng[0]).astype(mx.bfloat16) * 0.5
        ).transpose(0, 2, 1, 3)
        k_buf = (
            mx.random.normal((1, 1, kv_len + 64, 256), key=rng[1]).astype(mx.bfloat16)
            * 0.5
        )
        v_buf = (
            mx.random.normal((1, 1, kv_len + 64, 256), key=rng[2]).astype(mx.bfloat16)
            * 0.5
        )
        k = k_buf[:, :, :kv_len, :]
        v = v_buf[:, :, :kv_len, :]

        # Include some indices > q_pos to exercise causal masking while keeping col 0 valid.
        idx = mx.random.randint(0, kv_len, (1, q_len, topk), key=rng[3], dtype=mx.int32)
        idx = mx.concatenate([mx.zeros((1, q_len, 1), dtype=mx.int32), idx[:, :, 1:]], axis=-1)
        mx.eval(q, k, v, idx)

        assert mistral5_sparse_mqa_m3.supports_sparse_mqa(q, k, v, idx)
        got = mistral5_sparse_mqa_m3.sparse_mqa_attention(q, k, v, idx, scale)

        # Pure-MLX reference.
        offset = kv_len - q_len
        q_pos = mx.arange(offset, kv_len, dtype=mx.int32)[None, :, None]
        valid = idx <= q_pos
        q_c = q.transpose(0, 2, 1, 3)
        k_sel = k.squeeze(1)[0][idx]
        v_sel = v.squeeze(1)[0][idx]
        scores = mx.matmul(q_c, k_sel.swapaxes(-1, -2)).astype(mx.float32) * scale
        scores = mx.where(valid[:, :, None, :], scores, -mx.inf)
        probs = mx.softmax(scores, axis=-1).astype(v_sel.dtype)
        ref = mx.matmul(probs, v_sel).transpose(0, 2, 1, 3)
        mx.eval(got, ref)

        assert got.shape == ref.shape == (1, 16, q_len, 256)
        assert got.dtype == mx.bfloat16
        assert mx.all(mx.isfinite(got)).item()
        max_err = mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item()
        assert max_err < 2e-2, f"q_len={q_len} kv_len={kv_len} max_err={max_err}"

    # 2. Tiled Metal 3 indexer (32x32) across bf16 & fp32 outputs and non-32-aligned dims.
    for seed, lc, kv_len, q_offset, out_dtype, sentinel in (
        (71, 45, 100, 55, mx.bfloat16, -1e30),
        (72, 64, 192, 128, mx.float32, -float("inf")),
    ):
        rng = mx.random.split(mx.random.key(seed), 3)
        q_idx = (mx.random.normal((1, lc, 4, 128), key=rng[0]) * 0.5).astype(mx.bfloat16)
        k_idx = (mx.random.normal((1, 1, kv_len, 128), key=rng[1]) * 0.5).astype(mx.bfloat16)
        w_idx = (mx.random.normal((1, lc, 4), key=rng[2]) * 0.1).astype(mx.float32)
        mx.eval(q_idx, k_idx, w_idx)

        assert mistral5_sparse_mqa_m3.supports_indexer(q_idx, k_idx, w_idx)
        got = mistral5_sparse_mqa_m3.indexer_scores_tiled(
            q_idx, k_idx, w_idx, q_offset, out_dtype=out_dtype, sentinel=sentinel
        )

        # Pure-MLX reference.
        dots = mx.matmul(q_idx.transpose(0, 2, 1, 3), k_idx.swapaxes(-1, -2)).astype(
            mx.float32
        )
        ref_f = mx.sum(
            mx.maximum(dots, 0.0) * w_idx.transpose(0, 2, 1)[..., None], axis=1
        )
        q_pos = mx.arange(q_offset, q_offset + lc, dtype=mx.int32)[None, :, None]
        k_pos = mx.arange(kv_len, dtype=mx.int32)[None, None, :]
        visible = k_pos <= q_pos
        ref_f = mx.where(visible, ref_f, mx.array(sentinel, dtype=mx.float32))
        mx.eval(got, ref_f)

        assert got.shape == (1, lc, kv_len)
        assert got.dtype == out_dtype
        got_f = got.astype(mx.float32)
        assert mx.array_equal(got_f > -1e29, visible).item()
        scale_val = max(mx.max(mx.abs(mx.where(visible, ref_f, 0.0))).item(), 1e-4)
        err = mx.where(visible, got_f - ref_f, 0.0)
        assert mx.max(mx.abs(err)).item() <= 2e-2 * scale_val


@needs_metal
def test_gdp_verify_and_snapshot_rollback_wide_block_16(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wide speculative verify blocks (M=16) engage compiled _verify_gdp and O(1)
    GDP snapshot capture and match serial decoding after rollback."""
    mx.random.seed(123)
    lm = Model(_tiny_config(pattern="M-M*E")).language_model
    lm.set_dtype(mx.bfloat16)
    lm.eval()
    mx.eval(lm.parameters())

    prefix = mx.array([[3, 7, 11, 13, 17]], dtype=mx.int32)
    draft_16 = mx.array([list(range(20, 36))], dtype=mx.int32)
    next_tok = mx.array([[42]], dtype=mx.int32)
    accepted = 7

    compiled_widths = []
    orig_verify_gdp = mistral5_language.MistralLarge5DecoderLayer._verify_gdp

    def record_verify_gdp(self, streams, cache, sink):
        compiled_widths.append(streams.shape[1])
        return orig_verify_gdp(self, streams, cache, sink)

    monkeypatch.setattr(
        mistral5_language.MistralLarge5DecoderLayer, "_verify_gdp", record_verify_gdp
    )

    # Run twice so the second pass exercises the compiled block for M=16.
    for _ in range(2):
        spec_cache = lm.make_cache()
        mx.eval(lm(prefix, cache=spec_cache).logits)
        verify_out = lm(draft_16, cache=spec_cache, return_hidden=True)
        mx.eval(verify_out.logits, spec_cache)
        assert verify_out.gdn_states is not None and len(verify_out.gdn_states) > 0
        assert all(entry[0] == "snapshot" for entry in verify_out.gdn_states)
        lm.rollback_speculative_cache(spec_cache, verify_out.gdn_states, accepted, 16)
        spec_next = lm(next_tok, cache=spec_cache).logits
        mx.eval(spec_next)

    assert 16 in compiled_widths and set(compiled_widths) <= {1, 16}

    ref_cache = lm.make_cache()
    lm(prefix, cache=ref_cache)
    lm(draft_16[:, : accepted + 1], cache=ref_cache)
    ref_next = lm(next_tok, cache=ref_cache).logits
    mx.eval(ref_next)

    assert mx.max(mx.abs(spec_next.astype(mx.float32) - ref_next.astype(mx.float32))).item() < 2e-2


@needs_metal
def test_2d_batched_mtp_fast_paths_moe_and_logits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """2D batched MTP verify/draft shapes (B>1, T>1 and B>1, T=1) dispatch on B*T
    across SwitchClampedReLU2MLP, _project_logits, and _project_mtp_draft_logits."""
    # 1. SwitchClampedReLU2MLP: (2, 4) and (4, 3) use fused w1+w2; (5, 4) falls back.
    experts = 12
    switch = SwitchClampedReLU2MLP(768, 4096, experts, clamp_scale=16.0)
    switch.set_dtype(mx.bfloat16)
    nn.quantize(switch, group_size=32, bits=4, mode="mxfp4")
    switch.eval()

    w1_shapes: list[tuple[int, int]] = []
    w2_shapes: list[tuple[int, int]] = []
    orig_w1 = mistral5_moe.mxfp4_relu2
    orig_w2 = mistral5_moe.mxfp4_w2_weighted_sum

    def rec_w1(x_in, weight, scales, ids, limit):
        w1_shapes.append(tuple(ids.shape[:2]))
        return orig_w1(x_in, weight, scales, ids, limit)

    def rec_w2(h_in, weight, scales, ids, sc):
        w2_shapes.append(tuple(ids.shape[:2]))
        return orig_w2(h_in, weight, scales, ids, sc)

    monkeypatch.setattr(mistral5_moe, "mxfp4_relu2", rec_w1)
    monkeypatch.setattr(mistral5_moe, "mxfp4_w2_weighted_sum", rec_w2)

    for idx_case, (b, t) in enumerate(((2, 4), (4, 3))):
        x = mx.random.normal((b, t, 768), key=mx.random.key(210 + idx_case)).astype(
            mx.bfloat16
        )
        ids = ((mx.arange(b * t * 10).reshape(b, t, 10) * 5 + 3) % experts).astype(
            mx.uint32
        )
        sc = (
            mx.softmax(
                mx.random.normal((b, t, 10), key=mx.random.key(220 + idx_case)), axis=-1
            )
            * 3.16
        ).astype(mx.float32)
        h_ref = clamped_relu2(
            switch.w1(mx.expand_dims(x, (-2, -3)), ids), switch.clamp_scale
        )
        y_ref = mistral5_moe._combine_experts(switch.w2(h_ref, ids).squeeze(-2), sc)
        actual = switch(x, ids, scores=sc, weighted_sum=True)
        mx.eval(y_ref, actual)
        assert actual.shape == (b, t, 768) and actual.dtype == mx.bfloat16
        assert mx.allclose(
            actual.astype(mx.float32),
            y_ref.astype(mx.float32),
            rtol=2e-2,
            atol=5e-2,
        ).item()
    assert w1_shapes == [(2, 4), (4, 3)]
    assert w2_shapes == [(2, 4), (4, 3)]

    # (5, 4) -> 20 rows (> 16) must fall outside the fused window.
    x_big = mx.random.normal((5, 4, 768), key=mx.random.key(225)).astype(mx.bfloat16)
    ids_big = ((mx.arange(200).reshape(5, 4, 10) * 3 + 1) % experts).astype(mx.uint32)
    sc_big = mx.softmax(mx.random.normal((5, 4, 10), key=mx.random.key(226)), axis=-1)
    out_big = switch(x_big, ids_big, scores=sc_big, weighted_sum=True)
    mx.eval(out_big)
    assert out_big.shape == (5, 4, 768)
    assert w1_shapes == [(2, 4), (4, 3)]
    assert w2_shapes == [(2, 4), (4, 3)]

    # 2. _project_logits: (2, 4) -> 8 rows hits affine_decode_head; (4, 3) -> 12 falls back.
    lm = Model(_tiny_config()).language_model
    head = nn.Linear(3072, 4096, bias=False)
    head.set_dtype(mx.bfloat16)
    lm.lm_head = nn.QuantizedLinear.from_linear(head, group_size=64, bits=8)
    lm.eval()

    h_24 = mx.random.normal((2, 4, 3072), key=mx.random.key(230)).astype(mx.bfloat16)
    h_43 = mx.random.normal((4, 3, 3072), key=mx.random.key(231)).astype(mx.bfloat16)
    ref_24 = lm.lm_head(h_24.astype(mx.float32))
    ref_43 = lm.lm_head(h_43.astype(mx.float32))
    mx.eval(ref_24, ref_43)

    fallback_shapes: list[tuple[int, int]] = []
    qcall = nn.QuantizedLinear.__call__

    def rec_head_fb(layer, x_in):
        if layer is lm.lm_head:
            fallback_shapes.append(tuple(x_in.shape[:2]))
        return qcall(layer, x_in)

    monkeypatch.setattr(nn.QuantizedLinear, "__call__", rec_head_fb)
    got_24 = lm._project_logits(h_24)
    got_43 = lm._project_logits(h_43)
    mx.eval(got_24, got_43)
    assert got_24.shape == ref_24.shape == (2, 4, 4096) and got_24.dtype == mx.float32
    assert mx.allclose(got_24, ref_24, rtol=1e-5, atol=2e-5).item()
    assert mx.array_equal(mx.argmax(got_24, axis=-1), mx.argmax(ref_24, axis=-1)).item()
    assert got_43.shape == ref_43.shape == (4, 3, 4096)
    assert fallback_shapes == [(4, 3)]

    # 3. Multi-row affine_q4_decode_head parity (M=2, 4, 8) + _project_mtp_draft_logits
    #    on batched draft shapes (2, 1, 3072) and (4, 1, 3072).
    lin_q4 = nn.Linear(3072, 4096, bias=False)
    lin_q4.set_dtype(mx.bfloat16)
    q4_mod = nn.QuantizedLinear.from_linear(lin_q4, group_size=64, bits=4)
    for m in (2, 4, 8):
        x_m = mx.random.normal((1, m, 3072), key=mx.random.key(240 + m)).astype(
            mx.float32
        )
        ref_m = q4_mod(x_m)
        got_m = affine_q4_decode_head(x_m, q4_mod.weight, q4_mod.scales, q4_mod.biases)
        mx.eval(ref_m, got_m)
        assert got_m.shape == ref_m.shape == (1, m, 4096) and got_m.dtype == mx.float32
        assert mx.allclose(got_m, ref_m, rtol=1e-5, atol=2e-5).item()
        assert mx.array_equal(
            mx.argmax(got_m, axis=-1), mx.argmax(ref_m, axis=-1)
        ).item()

    w_bf16 = (mx.random.normal((65536, 3072), key=mx.random.key(250)) * 0.02).astype(
        mx.bfloat16
    )
    wq8, s8, b8 = mx.quantize(w_bf16, group_size=64, bits=8, mode="affine")
    head8 = nn.QuantizedLinear(64, 64, bias=False, group_size=64, bits=8, mode="affine")
    head8.weight = mx.contiguous(wq8)
    head8.scales = mx.contiguous(s8.astype(mx.bfloat16))
    head8.biases = mx.contiguous(b8.astype(mx.bfloat16))
    mx.eval(head8.weight, head8.scales, head8.biases)
    del w_bf16
    lm.lm_head = head8

    q4_rows: list[int] = []
    orig_q4 = mistral5_language.affine_q4_decode_head

    def rec_q4(x_in, weight, scales, biases):
        q4_rows.append(int(x_in.shape[1]))
        return orig_q4(x_in, weight, scales, biases)

    monkeypatch.setattr(mistral5_language, "affine_q4_decode_head", rec_q4)
    for b in (2, 4):
        hb = mx.random.normal((b, 1, 3072), key=mx.random.key(255 + b)).astype(
            mx.bfloat16
        )
        out_b = lm._project_mtp_draft_logits(hb)
        mx.eval(out_b)
        assert out_b.shape == (b, 1, 65536) and out_b.dtype == mx.float32
        assert mx.all(mx.isfinite(out_b)).item()
    assert q4_rows == [2, 4]


@needs_metal
def test_2d_batched_verify_gdp_compile_and_rollback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """2D batched verify shapes (B=2, T=4) and (B=4, T=3) engage per-(B,T) compiled
    _verify_gdp, O(1) snapshot rollback, and match per-row serial decode."""
    from omlx.patches.mlx_lm_mtp import batch_generator as mtp_bg

    mx.random.seed(29)
    lm = Model(_tiny_config(pattern="M-M*E")).language_model
    lm.set_dtype(mx.bfloat16)
    lm.eval()
    mx.eval(lm.parameters())

    seen_shapes: list[tuple[int, int]] = []
    orig_verify = mistral5_language.MistralLarge5DecoderLayer._verify_gdp

    def rec_verify(self, streams, cache, sink):
        seen_shapes.append((int(streams.shape[0]), int(streams.shape[1])))
        return orig_verify(self, streams, cache, sink)

    monkeypatch.setattr(
        mistral5_language.MistralLarge5DecoderLayer, "_verify_gdp", rec_verify
    )

    cases = [
        (
            [[1, 4, 7, 11, 15], [2, 5, 8, 12, 16, 20, 24]],
            [[31, 32, 33, 34], [41, 42, 43, 44]],
            [0, 2],
            [51, 52],
        ),
        (
            [[3, 6, 9, 13], [4, 7, 10, 14, 18], [5, 8, 11, 15, 19, 23], [6, 9, 12]],
            [[61, 62, 63], [71, 72, 73], [81, 82, 83], [91, 92, 93]],
            [0, 1, 2, 1],
            [101, 102, 103, 104],
        ),
    ]

    for prompts, blocks, accepted, follow in cases:
        b, t = len(prompts), len(blocks[0])
        # Run twice per shape so the second pass executes the compiled trace.
        for _ in range(2):
            row_caches = []
            for p in prompts:
                c = lm.make_cache()
                mx.eval(lm(mx.array([p], dtype=mx.int32), cache=c).logits)
                row_caches.append(c)
            batched_cache = mtp_bg._merge_row_caches(row_caches)

            v_out = lm(
                mx.array(blocks, dtype=mx.int32),
                cache=batched_cache,
                return_hidden=True,
            )
            mx.eval(v_out.logits, batched_cache)
            assert v_out.gdn_states is not None and len(v_out.gdn_states) > 0
            assert all(entry[0] == "snapshot" for entry in v_out.gdn_states)

            lm.rollback_speculative_cache(batched_cache, v_out.gdn_states, accepted, t)
            next_logits = lm(
                mx.array([[tok] for tok in follow], dtype=mx.int32), cache=batched_cache
            ).logits
            mx.eval(next_logits)

        for r in range(b):
            sc = lm.make_cache()
            lm(mx.array([prompts[r]], dtype=mx.int32), cache=sc)
            for tok in blocks[r][: accepted[r] + 1]:
                lm(mx.array([[tok]], dtype=mx.int32), cache=sc)
            ref = lm(mx.array([[follow[r]]], dtype=mx.int32), cache=sc).logits
            mx.eval(ref)
            diff = mx.max(
                mx.abs(
                    next_logits[r : r + 1].astype(mx.float32) - ref.astype(mx.float32)
                )
            ).item()
            assert diff < 2e-2, f"shape={(b, t)} row={r} diff={diff}"

    assert (2, 4) in seen_shapes and (4, 3) in seen_shapes
    gdp_layer = next(layer for layer in lm.layers if layer.is_linear_attention)
    assert hasattr(gdp_layer, "_gdp_block_0_1_2_4")
    assert hasattr(gdp_layer, "_gdp_block_0_1_4_3")
