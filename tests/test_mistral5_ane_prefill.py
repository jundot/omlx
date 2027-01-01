# SPDX-License-Identifier: Apache-2.0
"""Tests for Mistral Large 5 Option 2 ANE prefill, gating, NAX exclusion, and tuner."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import mlx.core as mx
import mlx.nn as nn
import pytest

from omlx.admin.ane_tuning import (
    ANETuningRequest,
    _Candidate,
    _Mistral5CalibrationChoice,
    _settings_for_candidate,
    create_run,
    run_tuning,
)
from omlx.admin.routes import _ane_prefill_budget_error, _model_options
from omlx.model_settings import (
    ModelSettings,
    ane_prefill_backend,
    ane_prefill_fraction,
    ane_prefill_gdn_fraction,
    ane_prefill_shared_fraction,
    validate_ane_prefill,
)
from omlx.patches.mistral_large5.ane_prefill import (
    disable_mistral5_ane_prefill,
    enable_layers_for_calibration,
    enable_mistral5_ane_prefill,
    find_representative_layers,
    mistral5_ane_prefill_status,
    mistral5_ane_prefill_transient_bytes,
    partition_output_rows,
)
from omlx.patches.mistral_large5.config import TextConfig
from omlx.patches.mistral_large5.language import LanguageModel
from omlx.patches.mistral_large5.moe import (
    ClampedReLU2FeedForward,
    MistralLatentMoE,
    clamped_relu2,
)
from omlx.patches.qwen35_verify_qmm import set_verify_qmm_armed


def _tiny_mistral5_model(
    *, quantize: bool = True, continuous: bool = False
) -> LanguageModel:
    """Build a tiny quantized MistralLarge5 with Dense, GDP+MoE, and SparseMQA+MoE."""
    text_cfg = TextConfig(
        vocab_size=256,
        hidden_size=256,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=64,
        intermediate_size=256,
        rms_norm_eps=1e-5,
        hybrid_layer_pattern="M-ME*EMEM-",
        num_residual_streams=2,
        wide_residual_max_forget=0.1,
        activation_tanh_clamp_scale=16.0,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        linear_conv_kernel_dim=4,
        linear_num_householder=1,
        n_routed_experts=2 if continuous else 4,
        num_experts_per_tok=2,
        moe_intermediate_size=256,
        moe_latent_size=64,
        n_shared_experts=1,
        routed_scaling_factor=1.0,
        use_load_balancing_bias=True,
        router_bias_space="score",
        index_topk=2048 if continuous else 8,
        index_n_heads=2,
        index_head_dim=32,
        unemb_logits_in_fp32=True,
    )
    model = LanguageModel(text_cfg)
    model.set_dtype(mx.bfloat16)
    if quantize:
        nn.quantize(model, group_size=64, bits=8, mode="affine")
    model.eval()
    mx.eval(model.parameters())
    return model


class _FakeAneModel:
    """Exact FP32-weight stand-in for a compiled ANE linear procedure."""

    def __init__(self, weight: mx.array, seq_len: int, ane_instance: int):
        self.weight = weight  # [N, K] float32
        self.output_dim = int(weight.shape[0])
        self.input_dim = int(weight.shape[1])
        self.sequence_length = seq_len
        self.ane_instance = ane_instance
        self.weight_bytes = self.output_dim * self.input_dim
        self.shared_with = None

    def eval_fake(self, x: mx.array) -> mx.array:
        return (x.astype(mx.float32) @ self.weight.T).astype(x.dtype)


class _FakeFusedClampedReLU2Model:
    """Exact FP16-weight stand-in for ``AneClampedReLU2BankBuilder`` output."""

    def __init__(
        self,
        w1: mx.array,
        w2: mx.array,
        clamp_scale: float,
        seq_len: int,
        ane_instance: int,
    ):
        self.w1 = w1.astype(mx.float16).astype(mx.float32)  # [H_half, D]
        self.w2 = w2.astype(mx.float16).astype(mx.float32)  # [D, H_half]
        self.clamp_scale = float(clamp_scale)
        self.output_dim = int(w2.shape[0])
        self.input_dim = int(w1.shape[1])
        self.sequence_length = seq_len
        self.ane_instance = ane_instance
        self.weight_bytes = (int(w1.size) + int(w2.size)) * 2
        self.shared_with = None

    def eval_fake(self, x: mx.array) -> mx.array:
        h = x.astype(mx.float32) @ self.w1.T
        a = clamped_relu2(h, self.clamp_scale)
        return (a @ self.w2.T).astype(x.dtype)


class _FakeBankBuilder:
    def __init__(self, seq_len: int, fail_instances: set[int] | None = None):
        self.seq_len = seq_len
        self.weights: list[mx.array] = []
        self.fail_instances = fail_instances or set()
        self.compiled_instances: list[int] = []

    def add(self, w: mx.array) -> None:
        self.weights.append(w)

    def compile(self, ane_instance: int, start: int, end: int) -> list[_FakeAneModel]:
        self.compiled_instances.append(ane_instance)
        if ane_instance in self.fail_instances:
            raise RuntimeError(f"Simulated dual-ANE failure on instance {ane_instance}")
        return [
            _FakeAneModel(w, self.seq_len, ane_instance)
            for w in self.weights[start:end]
        ]


class _FakeClampedReLU2BankBuilder:
    def __init__(self, seq_len: int, fail_instances: set[int] | None = None):
        self.seq_len = seq_len
        self.items: list[tuple[mx.array, mx.array, float]] = []
        self.fail_instances = fail_instances or set()
        self.compiled_instances: list[int] = []

    def add(self, w1: mx.array, w2: mx.array, clamp_scale: float = 16.0) -> None:
        self.items.append((w1, w2, float(clamp_scale)))

    def compile(
        self, ane_instance: int, start: int, end: int
    ) -> list[_FakeFusedClampedReLU2Model]:
        self.compiled_instances.append(ane_instance)
        if ane_instance in self.fail_instances:
            raise RuntimeError(f"Simulated dual-ANE failure on instance {ane_instance}")
        return [
            _FakeFusedClampedReLU2Model(w1, w2, cs, self.seq_len, ane_instance)
            for w1, w2, cs in self.items[start:end]
        ]


def _install_fake_ane(
    monkeypatch,
    *,
    fw_events: bool = True,
    fail_instances: set[int] | None = None,
) -> dict[str, list]:
    """Patch ane_fast with an exact-math fake ANE runtime recording all calls."""
    from omlx.patches.mistral_large5 import ane_prefill as mod

    log: dict[str, list] = {
        "builders": [],
        "fused_builders": [],
        "launch_slots": [],
        "consume_slots": [],
        "dual_qmm_calls": 0,
        "dual_only_calls": 0,
        "single_qmm_calls": 0,
    }
    in_flight: dict[tuple[int, int], tuple[mx.array, mx.array]] = {}

    def _builder(seq_len: int):
        b = _FakeBankBuilder(seq_len, fail_instances=fail_instances)
        log["builders"].append(b)
        return b

    def _fused_builder(seq_len: int):
        b = _FakeClampedReLU2BankBuilder(seq_len, fail_instances=fail_instances)
        log["fused_builders"].append(b)
        return b

    def _pair(m0, m1):
        m1.shared_with = m0

    def _dual_launch(x, m0, m1, *, slot=0, profile_category=0):
        assert int(x.shape[1]) == m0.sequence_length == m1.sequence_length
        log["launch_slots"].append((slot, m0.ane_instance, m1.ane_instance))
        y0 = m0.eval_fake(x)
        y1 = m1.eval_fake(x)
        in_flight[(id(m0), slot)] = (y0, y1)
        return mx.array([slot], dtype=mx.int32)

    def _dual_consume(
        tok,
        m0,
        m1,
        *,
        slot=0,
        fuse_swiglu=False,
        profile_category=0,
        gpu_suffix=None,
        output_dtype=mx.bfloat16,
    ):
        log["consume_slots"].append(slot)
        y0, y1 = in_flight.pop((id(m0), slot))
        parts = [y0.astype(output_dtype), y1.astype(output_dtype)]
        if gpu_suffix is not None:
            assert int(gpu_suffix.shape[1]) == m0.sequence_length
            parts.append(gpu_suffix.astype(output_dtype))
        return mx.concatenate(parts, axis=-1)

    def _dual_qmm(
        x, gw, gs, gb, m0, m1, *, bits=8, variant=8, group_size=64, profile_category=0
    ):
        assert int(x.shape[1]) == m0.sequence_length == m1.sequence_length
        log["dual_qmm_calls"] += 1
        y0 = m0.eval_fake(x)
        y1 = m1.eval_fake(x)
        yg = mx.quantized_matmul(
            x,
            gw,
            gs,
            gb,
            transpose=True,
            group_size=group_size,
            bits=bits,
            mode="affine",
        )
        return mx.concatenate([y0, y1, yg], axis=-1)

    def _dual_only(x, m0, m1, *, fuse_swiglu=False, profile_category=0):
        assert int(x.shape[1]) == m0.sequence_length == m1.sequence_length
        log["dual_only_calls"] += 1
        y0 = m0.eval_fake(x)
        y1 = m1.eval_fake(x)
        return mx.concatenate([y0, y1], axis=-1)

    def _single_qmm(
        x, gw, gs, gb, m0, *, bits=8, variant=8, group_size=64, profile_category=0
    ):
        assert int(x.shape[1]) == m0.sequence_length
        log["single_qmm_calls"] += 1
        y0 = m0.eval_fake(x)
        yg = mx.quantized_matmul(
            x,
            gw,
            gs,
            gb,
            transpose=True,
            group_size=group_size,
            bits=bits,
            mode="affine",
        )
        return mx.concatenate([y0, yg], axis=-1)

    monkeypatch.setattr(mod, "is_nax_available", lambda: False)
    monkeypatch.setattr(mod, "_ane_bank_memory_headroom_ok", lambda: True)
    monkeypatch.setattr(mod.ane_fast, "ane_available", lambda: True)
    monkeypatch.setattr(mod.ane_fast, "ane_bank_compiler_available", lambda: True)
    monkeypatch.setattr(mod.ane_fast, "ane_fw_events_available", lambda: fw_events)
    monkeypatch.setattr(mod.ane_fast, "has_symbol", lambda name: True)
    monkeypatch.setattr(mod.ane_fast, "ane_linear_bank_builder", _builder)
    monkeypatch.setattr(
        mod.ane_fast, "ane_clamped_relu2_bank_builder", _fused_builder
    )
    monkeypatch.setattr(mod.ane_fast, "ane_pair_shared_inputs", _pair)
    monkeypatch.setattr(mod.ane_fast, "ane_dual_launch", _dual_launch)
    monkeypatch.setattr(mod.ane_fast, "ane_dual_consume", _dual_consume)
    monkeypatch.setattr(mod.ane_fast, "ane_dual_affine_qmm_t", _dual_qmm)
    monkeypatch.setattr(mod.ane_fast, "ane_dual_only_t", _dual_only)
    monkeypatch.setattr(mod.ane_fast, "ane_affine_qmm_t", _single_qmm)
    return log


# ---------------------------------------------------------------------------
# 1. Settings, Defaults, Validation, and NAX Gating
# ---------------------------------------------------------------------------


def test_mistral5_settings_defaults_and_validation():
    assert ane_prefill_backend("mistral_large5") == "mistral5"
    assert ane_prefill_backend("mistral-large5") == "mistral5"
    assert ane_prefill_fraction(None, "mistral_large5") == pytest.approx(0.55)
    assert ane_prefill_gdn_fraction(None, "mistral_large5") == pytest.approx(1.0)
    assert ane_prefill_shared_fraction(None, "mistral_large5") == pytest.approx(0.0)
    # Qwen and K2 defaults stay untouched
    assert ane_prefill_fraction(None, "qwen3_5") == pytest.approx(0.53)
    assert ane_prefill_gdn_fraction(None, "qwen3_5") == pytest.approx(0.50)
    assert ane_prefill_shared_fraction(None, "k2_horizon") == pytest.approx(1.0)

    # Default OFF
    default_settings = ModelSettings()
    assert default_settings.qwen35_ane_prefill_enabled is False

    # Valid Mistral5 config (including fraction=0.0, gdn_fraction=1.0, and MTP enabled)
    s = ModelSettings(
        qwen35_ane_prefill_enabled=True,
        qwen35_ane_prefill_fraction=0.0,
        qwen35_ane_prefill_shared_fraction=0.0,
        qwen35_ane_prefill_gdn_fraction=1.0,
        qwen35_ane_prefill_sequence_length=2048,
        mtp_enabled=True,
    )
    validate_ane_prefill(s.to_dict(), "mistral_large5")

    # Invalid bounds rejected
    with pytest.raises(ValueError, match="MLP ANE fraction"):
        validate_ane_prefill(
            replace(s, qwen35_ane_prefill_fraction=1.5).to_dict(), "mistral_large5"
        )
    with pytest.raises(ValueError, match="GDN/GDP"):
        validate_ane_prefill(
            replace(s, qwen35_ane_prefill_gdn_fraction=1.2).to_dict(), "mistral_large5"
        )
    with pytest.raises(ValueError, match="ANE prompt block"):
        validate_ane_prefill(
            replace(s, qwen35_ane_prefill_sequence_length=512).to_dict(),
            "mistral_large5",
        )

    # Budget validation for Mistral5 causal pipeline
    assert (
        _ane_prefill_budget_error(
            {
                "qwen35_ane_prefill_causal_pipeline": True,
                "qwen35_ane_prefill_dual_ane": False,
                "qwen35_ane_prefill_gdn": True,
            },
            "mistral_large5",
        )
        is not None
    )
    assert (
        _ane_prefill_budget_error(
            {
                "qwen35_ane_prefill_causal_pipeline": True,
                "qwen35_ane_prefill_dual_ane": True,
                "qwen35_ane_prefill_gdn": False,
            },
            "mistral_large5",
        )
        is not None
    )
    assert (
        _ane_prefill_budget_error(
            {
                "qwen35_ane_prefill_causal_pipeline": True,
                "qwen35_ane_prefill_dual_ane": True,
                "qwen35_ane_prefill_gdn": True,
            },
            "mistral_large5",
        )
        is None
    )


def test_mistral5_nax_excluded_in_loader_and_capabilities(monkeypatch):
    from omlx.patches.mistral_large5 import ane_prefill as mod

    model = _tiny_mistral5_model()
    monkeypatch.setattr(mod, "is_nax_available", lambda: True)
    count = enable_mistral5_ane_prefill(model, sequence_length=1024)
    assert count == 0
    st = mistral5_ane_prefill_status(model)
    assert st["attempted"] is True
    assert st["configured"] is False
    assert st["nax_excluded"] is True

    # Routes capability hides ANE backend for mistral_large5 on NAX
    monkeypatch.setattr("omlx.custom_kernels.nax.is_nax_available", lambda: True)
    opts_nax = _model_options({"config_model_type": "mistral_large5"}, ModelSettings())
    assert opts_nax["ane_prefill_backend"] is None

    monkeypatch.setattr("omlx.custom_kernels.nax.is_nax_available", lambda: False)
    opts_non_nax = _model_options(
        {"config_model_type": "mistral_large5"}, ModelSettings()
    )
    assert opts_non_nax["ane_prefill_backend"] == "mistral5"
    assert opts_non_nax["ane_prefill_default_fraction"] == pytest.approx(0.55)
    assert opts_non_nax["ane_prefill_default_gdn_fraction"] == pytest.approx(1.0)
    assert opts_non_nax["ane_prefill_default_shared_fraction"] == pytest.approx(0.0)


def test_partition_output_rows_alignment():
    assert partition_output_rows(1024, 0.0, dual_split=True) == 0
    assert partition_output_rows(1024, 1.0, dual_split=True) == 1024
    assert partition_output_rows(1024, 0.55, dual_split=True) == 512
    assert partition_output_rows(1024, 0.55, dual_split=False) == 512
    assert partition_output_rows(1024, 0.96, dual_split=True) == 896
    assert partition_output_rows(1024, 0.98, dual_split=False) == 960
    assert partition_output_rows(1056, 0.97, dual_split=False) == 1056


# ---------------------------------------------------------------------------
# 2. Core Option 2 Execution, Dual & Single ANE, Isolation & Bypass Guards
# ---------------------------------------------------------------------------


def test_dual_ane_option2_exact_parity_and_guards(monkeypatch):
    log = _install_fake_ane(monkeypatch, fw_events=True)
    model = _tiny_mistral5_model()
    orig_param_keys = set(k for k, _ in nn.utils.tree_flatten(model.parameters()))

    tokens = mx.random.randint(0, 256, (1, 1024))
    ref_h = model.model(tokens, cache=model.make_cache())
    mx.eval(ref_h)
    set_verify_qmm_armed(True, row_exact=True)
    try:
        ref_exact_h = model.model(tokens, cache=model.make_cache())
        mx.eval(ref_exact_h)
    finally:
        set_verify_qmm_armed(False)

    count = enable_mistral5_ane_prefill(
        model,
        sequence_length=1024,
        fraction=0.55,
        shared_fraction=0.55,
        gdn=True,
        gdn_fraction=1.0,
        dual_ane=True,
    )
    # 5 attn layers (3 shortcut: L1 GDP+MoE, L2 SparseMQA+MoE, L3 GDP+MoE;
    # 2 dense_wqkv: L0, L4) + 1 dense FFN (L0; L4 last skipped!)
    # + 3 shared experts (L1, L2, L3) = 9
    assert count == 9
    st = mistral5_ane_prefill_status(model)
    assert st["configured"] is True
    assert st["shortcut_overlap_layers"] == 3
    assert st["shared_expert_layers"] == 3
    assert st["dense_ffn_layers"] == 1
    assert st["gdn_layers"] == 5
    assert st["resident_programs"] == 4  # separate async (b0,b1) + sync (b0,b1)
    assert st["causal_pipeline"] is False
    assert mistral5_ane_prefill_transient_bytes(model) > 0

    # Parameter tree untouched (ANE state stored outside MLX parameter dict)
    assert (
        set(k for k, _ in nn.utils.tree_flatten(model.parameters())) == orig_param_keys
    )

    # Last dense FFN layer (L4) was excluded to prevent FP16 overflow
    assert "_omlx_ane_ffn_state" not in model.layers[-1].mlp.__dict__
    # SparseMQA+MoE layer (L2) got BOTH shortcut qkv_proj overlap and shared_experts ANE
    assert "_omlx_ane_shortcut_state" in model.layers[2].__dict__
    assert (
        model.layers[2].__dict__["_omlx_ane_shortcut_state"].is_linear_attention
        is False
    )
    assert "_omlx_ane_ffn_state" in model.layers[2].mlp.shared_experts.__dict__

    # Full forward matches GPU reference closely (cosine > 0.999; discrete
    # top-k MoE routing on random weights can flip 1-2 tokens on 1-ULP BF16 diffs).
    ane_h = model.model(tokens, cache=model.make_cache())
    mx.eval(ane_h)
    r = ref_h.astype(mx.float32).reshape(-1)
    g = ane_h.astype(mx.float32).reshape(-1)
    cos = float(
        (
            mx.sum(r * g) / (mx.sqrt(mx.sum(r * r)) * mx.sqrt(mx.sum(g * g)) + 1e-12)
        ).item()
    )
    mean_diff = float(mx.mean(mx.abs(r - g)).item())
    assert cos > 0.999, f"ANE vs GPU cosine too low: {cos}"
    assert mean_diff < 0.01, f"ANE vs GPU mean_diff too high: {mean_diff}"

    # Verify async Option 2 ran on rotating slots (0, 1, 2) on dies (1, 2)
    assert log["launch_slots"] == [(0, 1, 2), (1, 1, 2), (2, 1, 2)]
    assert log["consume_slots"] == [0, 1, 2]
    assert log["dual_qmm_calls"] > 0

    # Decode (T=1) and row_exact_mode bypass ANE completely
    launches_before = len(log["launch_slots"])
    qmm_before = log["dual_qmm_calls"]
    dec_tok = mx.array([[1]], dtype=mx.int32)
    _ = model.model(dec_tok, cache=model.make_cache())
    mx.eval(_)
    assert len(log["launch_slots"]) == launches_before
    assert log["dual_qmm_calls"] == qmm_before

    set_verify_qmm_armed(True, row_exact=True)
    try:
        exact_h = model.model(tokens, cache=model.make_cache())
        mx.eval(exact_h)
    finally:
        set_verify_qmm_armed(False)
    assert len(log["launch_slots"]) == launches_before
    assert log["dual_qmm_calls"] == qmm_before
    assert float(mx.max(mx.abs(ref_exact_h - exact_h)).item()) == 0.0

    # Clean teardown removes every attached state
    disable_mistral5_ane_prefill(model)
    st_off = mistral5_ane_prefill_status(model)
    assert st_off["configured"] is False
    assert mistral5_ane_prefill_transient_bytes(model) == 0


def test_single_ane_and_dual_fallback(monkeypatch):
    # Force instance=2 pinning to fail -> must fall back cleanly to single ANE (0, 0)
    log = _install_fake_ane(monkeypatch, fw_events=True, fail_instances={2})
    model = _tiny_mistral5_model()
    tokens = mx.random.randint(0, 256, (1, 1024))
    ref_h = model.model(tokens, cache=model.make_cache())
    mx.eval(ref_h)
    set_verify_qmm_armed(True, row_exact=True)
    try:
        ref_exact_h = model.model(tokens, cache=model.make_cache())
        mx.eval(ref_exact_h)
    finally:
        set_verify_qmm_armed(False)

    count = enable_mistral5_ane_prefill(
        model,
        sequence_length=1024,
        fraction=0.0,
        shared_fraction=0.0,
        gdn=True,
        gdn_fraction=1.0,
        dual_ane=True,
        causal_pipeline=True,  # Must gracefully disable on single-ANE fallback
    )
    assert count == 5
    st = mistral5_ane_prefill_status(model)
    assert st["dual_ane_layers"] == 0  # Fell back cleanly to single ANE
    assert st["shortcut_overlap_layers"] == 3
    assert st["causal_pipeline"] is False

    ane_h = model.model(tokens, cache=model.make_cache())
    mx.eval(ane_h)
    assert float(mx.max(mx.abs(ref_h - ane_h)).item()) < 0.05
    assert log["launch_slots"] == [(0, 0, 0), (1, 0, 0), (2, 0, 0)]

    # Explicit single-ANE mode with partial dense FFN uses ane_affine_qmm_t
    disable_mistral5_ane_prefill(model)
    log2 = _install_fake_ane(monkeypatch, fw_events=True)
    count2 = enable_mistral5_ane_prefill(
        model,
        sequence_length=1024,
        fraction=0.50,
        shared_fraction=0.0,
        gdn=True,
        gdn_fraction=1.0,
        dual_ane=False,
    )
    assert count2 == 6
    ane_h2 = model.model(tokens, cache=model.make_cache())
    mx.eval(ane_h2)
    r2 = ref_h.astype(mx.float32).reshape(-1)
    g2 = ane_h2.astype(mx.float32).reshape(-1)
    cos2 = float(
        (
            mx.sum(r2 * g2)
            / (mx.sqrt(mx.sum(r2 * r2)) * mx.sqrt(mx.sum(g2 * g2)) + 1e-12)
        ).item()
    )
    assert cos2 > 0.999, f"Single-ANE vs GPU cosine too low: {cos2}"
    assert log2["single_qmm_calls"] > 0
    assert log2["launch_slots"] == [(0, 0, 0), (1, 0, 0), (2, 0, 0)]


def test_causal_2chunk_pipeline_exact_causality_and_guards(monkeypatch):
    log = _install_fake_ane(monkeypatch, fw_events=True)
    # Use continuous routing (no random-weight top-k flips) to assert strict
    # 4-nines mathematical parity across both chunks and subsequent decode.
    model = _tiny_mistral5_model(continuous=True)

    # Reference GPU forward over 2048 tokens followed by 1 decode token
    tokens_2k = mx.random.randint(0, 256, (1, 2048))
    dec_tok = mx.array([[42]], dtype=mx.int32)
    ref_cache = model.make_cache()
    ref_h = model.model(tokens_2k, cache=ref_cache)
    ref_dec = model.model(dec_tok, cache=ref_cache)
    mx.eval(ref_h, ref_dec)
    set_verify_qmm_armed(True, row_exact=True)
    try:
        ref_exact_h = model.model(tokens_2k, cache=model.make_cache())
        mx.eval(ref_exact_h)
    finally:
        set_verify_qmm_armed(False)

    count = enable_mistral5_ane_prefill(
        model,
        sequence_length=1024,
        fraction=0.55,
        shared_fraction=0.0,
        gdn=True,
        gdn_fraction=1.0,
        dual_ane=True,
        causal_pipeline=True,
    )
    # 5 attn (3 shortcut + 2 dense_wqkv) + 1 dense FFN (L0) + 3 FP16 fused shared = 9
    assert count == 9
    st = mistral5_ane_prefill_status(model)
    assert st["configured"] is True
    assert st["causal_pipeline"] is True
    assert st["causal_pairs"] == 0
    assert st["shared_expert_layers"] == 3
    assert st["resident_programs"] == 6  # async(2) + sync(2) + fused_shared(2)
    assert len(log["fused_builders"]) == 2
    assert mistral5_ane_prefill_transient_bytes(model) > 0

    # Causal 2-chunk forward (L == 2 * 1024) triggers run_mistral5_causal_pair
    ane_cache = model.make_cache()
    ane_h = model.model(tokens_2k, cache=ane_cache)
    ane_dec = model.model(dec_tok, cache=ane_cache)
    mx.eval(ane_h, ane_dec)

    st_after = mistral5_ane_prefill_status(model)
    assert st_after["causal_pairs"] == 1
    # 3 MoE layers * (2 attn chunks + 2 fused shared chunks) = 12 async launches
    assert len(log["launch_slots"]) == 12
    assert len(log["consume_slots"]) == 12

    for name, ref_arr, ane_arr in (
        ("prefill_c0", ref_h[:, :1024], ane_h[:, :1024]),
        ("prefill_c1", ref_h[:, 1024:], ane_h[:, 1024:]),
        ("decode", ref_dec, ane_dec),
    ):
        r = ref_arr.astype(mx.float32).reshape(-1)
        g = ane_arr.astype(mx.float32).reshape(-1)
        cos = float(
            (
                mx.sum(r * g)
                / (mx.sqrt(mx.sum(r * r)) * mx.sqrt(mx.sum(g * g)) + 1e-12)
            ).item()
        )
        max_diff = float(mx.max(mx.abs(r - g)).item())
        assert cos > 0.9998, f"Causal pipeline {name} cosine too low: {cos}"
        assert max_diff < 0.15, f"Causal pipeline {name} max_diff too high: {max_diff}"

    # Single-chunk (1024 tokens) falls back to Option 2 without bumping causal_pairs
    _ = model.model(tokens_2k[:, :1024], cache=model.make_cache())
    mx.eval(_)
    assert mistral5_ane_prefill_status(model)["causal_pairs"] == 1

    # row_exact_mode bypasses causal pipeline with bit-exact GPU parity
    launches_before = len(log["launch_slots"])
    set_verify_qmm_armed(True, row_exact=True)
    try:
        exact_h = model.model(tokens_2k, cache=model.make_cache())
        mx.eval(exact_h)
    finally:
        set_verify_qmm_armed(False)
    assert len(log["launch_slots"]) == launches_before
    assert mistral5_ane_prefill_status(model)["causal_pairs"] == 1
    assert float(mx.max(mx.abs(ref_exact_h - exact_h)).item()) == 0.0

    # Clean teardown clears causal pipeline config & transient bytes
    disable_mistral5_ane_prefill(model)
    st_off = mistral5_ane_prefill_status(model)
    assert st_off["causal_pipeline"] is False
    assert st_off["configured"] is False
    assert mistral5_ane_prefill_transient_bytes(model) == 0


def test_representative_layers_and_calibration_helper(monkeypatch):
    _install_fake_ane(monkeypatch, fw_events=True)
    model = _tiny_mistral5_model()
    moe_l, dense_l = find_representative_layers(model)
    assert moe_l is not None and isinstance(moe_l.mlp, MistralLatentMoE)
    assert dense_l is not None and isinstance(dense_l.mlp, ClampedReLU2FeedForward)

    eff_dual, attached = enable_layers_for_calibration(
        [moe_l],
        sequence_length=1024,
        gdn=True,
        gdn_fraction=1.0,
        shared_fraction=0.0,
        mlp_fraction=0.0,
        dual_ane=True,
    )
    assert eff_dual is True
    assert attached == 1
    disable_mistral5_ane_prefill(model)


# ---------------------------------------------------------------------------
# 3. ANE Tuner Extension for Mistral5
# ---------------------------------------------------------------------------


def test_mistral5_tuner_settings_and_nax_verdict(monkeypatch):
    req = ANETuningRequest(
        model_id="nemochonk", backend="mistral5", sequence_length=2048
    )
    cand = _Candidate(
        "Predicted optimum",
        enabled=True,
        mlp_fraction=0.55,
        gdn_enabled=True,
        gdn_fraction=1.0,
        shared_fraction=0.0,
        backend="mistral5",
    )
    tuned = _settings_for_candidate(ModelSettings(), req, cand)
    assert tuned.qwen35_ane_prefill_enabled is True
    assert tuned.qwen35_ane_prefill_fraction == pytest.approx(0.55)
    assert tuned.qwen35_ane_prefill_gdn is True
    assert tuned.qwen35_ane_prefill_gdn_fraction == pytest.approx(1.0)
    assert tuned.qwen35_ane_prefill_shared_fraction == pytest.approx(0.0)
    assert tuned.qwen35_ane_prefill_cpu_enabled is False

    # On NAX GPUs, tuner completes gracefully with GPU-only recommendation
    monkeypatch.setattr("omlx.custom_kernels.nax.is_nax_available", lambda: True)
    run = create_run(req)
    pool = MagicMock()
    asyncio.run(run_tuning(run, pool))
    assert run.status == "completed"
    assert run.recommendation is not None
    assert run.recommendation["backend"] == "mistral5"
    assert run.recommendation["enabled"] is False
    pool.get_engine.assert_not_called()


def test_mistral5_tuner_full_flow_picks_fastest_verified(monkeypatch):
    from omlx.admin import ane_tuning as tuner

    monkeypatch.setattr("omlx.custom_kernels.nax.is_nax_available", lambda: False)
    monkeypatch.setattr(
        "omlx.custom_kernels.quant_matmul.ane.ane_available", lambda: True
    )
    monkeypatch.setattr(
        "omlx.custom_kernels.quant_matmul.ane.ane_bank_compiler_available", lambda: True
    )
    monkeypatch.setattr(
        "omlx.custom_kernels.quant_matmul.ane.ane_fw_events_available", lambda: True
    )
    monkeypatch.setattr(
        "omlx.custom_kernels.quant_matmul.ane.has_symbol", lambda name: True
    )
    monkeypatch.setattr(tuner.hardware, "get_chip_name", lambda: "Apple M3 Ultra")

    def fake_calibrate(run, engine, base_settings):
        return _Mistral5CalibrationChoice(
            dual_ane=True,
            gdn_enabled=True,
            gdn_fraction=1.0,
            mlp_fraction=0.55,
            shared_fraction=0.0,
            runner_up_mlp_fraction=0.0,
            runner_up_reason="dense-ffn-off",
        )

    async def fake_measure_slot(run, slot, engine_pool, base_settings, candidate):
        tps_map = {
            "GPU only": 1270.0,
            "Predicted optimum": 1665.0,
            "Causal 2-chunk pipeline": 1820.0,
        }
        tps = tps_map[candidate.label]
        run.results[slot] = {
            "label": candidate.label,
            "backend": "mistral5",
            "enabled": candidate.enabled,
            "causal_pipeline": candidate.causal_pipeline,
            "mlp_fraction": candidate.mlp_fraction,
            "shared_fraction": candidate.shared_fraction,
            "gdn_enabled": candidate.gdn_enabled,
            "gdn_fraction": candidate.gdn_fraction,
            "processing_tps": tps,
            "speedup_percent": round((tps / 1270.0 - 1.0) * 100.0, 2),
            "state": "completed",
        }
        run.current += 1

    monkeypatch.setattr(tuner, "_calibrate_mistral5_sync", fake_calibrate)
    monkeypatch.setattr(tuner, "_measure_result_slot", fake_measure_slot)

    pool = MagicMock()
    pool._settings_manager = MagicMock()
    pool._settings_manager.get_settings.return_value = ModelSettings()
    pool.get_loaded_model_ids.return_value = []
    pool.get_engine = AsyncMock(
        return_value=SimpleNamespace(_model=_tiny_mistral5_model())
    )
    pool._unload_engine = AsyncMock()

    req = ANETuningRequest(
        model_id="nemochonk", backend="mistral5", sequence_length=2048
    )
    run = create_run(req)
    asyncio.run(run_tuning(run, pool))

    assert run.status == "completed"
    rec = run.recommendation
    assert rec is not None
    assert rec["backend"] == "mistral5"
    assert rec["enabled"] is True
    assert rec["dual_ane"] is True
    assert rec["causal_pipeline"] is True
    assert rec["gdn_enabled"] is True
    assert rec["gdn_fraction"] == pytest.approx(1.0)
    assert rec["mlp_fraction"] == pytest.approx(0.55)
    assert rec["shared_fraction"] == pytest.approx(0.0)
    assert rec["processing_tps"] == pytest.approx(1820.0)
    assert rec["speedup_percent"] > 40.0
    # _tail_padding_min_tokens(2048, 1270.0, 1820.0) = int(2048 * 1270 / 1820) + 1 = 1430
    assert rec["tail_padding_min_tokens"] == 1430


def test_scheduler_prefill_floor_tracks_mistral5_single_and_causal_width(monkeypatch):
    from omlx.scheduler import Scheduler

    _install_fake_ane(monkeypatch, fw_events=True)
    model = _tiny_mistral5_model()

    stub = Scheduler.__new__(Scheduler)
    stub.model = model
    stub._qwen35_ane_pipeline = None
    # Disabled -> 0
    assert stub._detect_qwen35_prefill_floor() == 0

    # Single-chunk T=4096 -> floor 4096
    enable_mistral5_ane_prefill(
        model,
        sequence_length=4096,
        fraction=0.55,
        gdn=True,
        gdn_fraction=1.0,
        dual_ane=True,
        causal_pipeline=False,
    )
    assert stub._detect_qwen35_prefill_floor() == 4096

    # Causal 2-chunk pipeline T=4096 -> floor 8192
    enable_mistral5_ane_prefill(
        model,
        sequence_length=4096,
        fraction=0.55,
        gdn=True,
        gdn_fraction=1.0,
        dual_ane=True,
        causal_pipeline=True,
    )
    assert stub._detect_qwen35_prefill_floor() == 8192

    disable_mistral5_ane_prefill(model)
    assert stub._detect_qwen35_prefill_floor() == 0


# ---------------------------------------------------------------------------
# 4. Internal Tiling & Tokenwise Tail Padding (N-1 Serving Chunks, Multi-Tile)
# ---------------------------------------------------------------------------


def test_causal_pipeline_n_minus_1_chunk_pads_ane_and_matches_gpu(monkeypatch):
    """pp4096/pp8192 reserve the last token (2*T - 1); causal pair must run lossless."""
    log = _install_fake_ane(monkeypatch, fw_events=True)
    seq_len = 1024
    prompt_len = 2 * seq_len - 1  # 2047, mirroring pp4096 (4095) / pp8192 (8191)

    mx.random.seed(0)
    model = _tiny_mistral5_model(continuous=True)
    tokens = mx.random.randint(0, 256, (1, prompt_len))
    dec_tok = mx.random.randint(0, 256, (1, 1))
    mx.eval(tokens, dec_tok)

    ref_cache = model.make_cache()
    ref_logits = model(tokens, cache=ref_cache).logits
    ref_dec = model(dec_tok, cache=ref_cache).logits
    mx.eval(ref_logits, ref_dec, *[c.state for c in ref_cache])

    # Default tail_padding_min_tokens=None auto-pads near-full tails (T - 64).
    enable_mistral5_ane_prefill(
        model,
        sequence_length=seq_len,
        fraction=0.5,
        shared_fraction=0.0,
        gdn=True,
        gdn_fraction=1.0,
        dual_ane=True,
        causal_pipeline=True,
    )
    status = mistral5_ane_prefill_status(model)
    assert status["causal_pipeline"] is True
    assert status["tail_padding_min_tokens"] == seq_len - 64

    ane_cache = model.make_cache()
    ane_logits = model(tokens, cache=ane_cache).logits
    ane_dec = model(dec_tok, cache=ane_cache).logits
    mx.eval(ane_logits, ane_dec, *[c.state for c in ane_cache])

    assert ane_logits.shape == ref_logits.shape == (1, prompt_len, 256)
    assert mistral5_ane_prefill_status(model)["causal_pairs"] == 1
    assert len(log["launch_slots"]) > 0
    assert len(log["launch_slots"]) == len(log["consume_slots"])

    # Verify KV cache offsets and GDP recurrent state stayed exact (no padding leakage).
    for c_ref, c_ane in zip(ref_cache, ane_cache, strict=True):
        if hasattr(c_ane, "offset"):
            assert c_ane.offset == c_ref.offset == prompt_len + 1
        elif hasattr(c_ane, "caches"):
            assert c_ane.caches[0].offset == c_ref.caches[0].offset == prompt_len + 1
        elif hasattr(c_ane, "state"):
            for s_ref, s_ane in zip(c_ref.state, c_ane.state, strict=True):
                if isinstance(s_ref, mx.array) and isinstance(s_ane, mx.array):
                    assert s_ane.shape == s_ref.shape
                    s_diff = mx.abs(s_ref.astype(mx.float32) - s_ane.astype(mx.float32))
                    assert float(mx.mean(s_diff).item()) < 1e-2

    for ref_arr, ane_arr in ((ref_logits, ane_logits), (ref_dec, ane_dec)):
        r = ref_arr.astype(mx.float32).reshape(-1)
        g = ane_arr.astype(mx.float32).reshape(-1)
        cos = float(
            (
                mx.sum(r * g)
                / (mx.sqrt(mx.sum(r * r)) * mx.sqrt(mx.sum(g * g)) + 1e-12)
            ).item()
        )
        assert cos > 0.9998
        assert float(mx.mean(mx.abs(r - g)).item()) < 2e-2
    assert int(mx.argmax(ref_logits[0, -1]).item()) == int(
        mx.argmax(ane_logits[0, -1]).item()
    )
    assert int(mx.argmax(ref_dec[0, -1]).item()) == int(
        mx.argmax(ane_dec[0, -1]).item()
    )
    disable_mistral5_ane_prefill(model)


def test_causal_pipeline_tiles_multi_pair_and_n_minus_1_tail(monkeypatch):
    """A wide chunk of 4*T - 1 runs two full causal pairs cleanly."""
    _install_fake_ane(monkeypatch, fw_events=True)
    seq_len = 1024
    prompt_len = 4 * seq_len - 1  # 4095 = 2048 + (1024 + 1023 padded)

    model = _tiny_mistral5_model(continuous=True)
    tokens = mx.random.randint(0, 256, (1, prompt_len))
    mx.eval(tokens)

    enable_mistral5_ane_prefill(
        model,
        sequence_length=seq_len,
        fraction=0.5,
        shared_fraction=0.0,
        gdn=True,
        gdn_fraction=1.0,
        dual_ane=True,
        causal_pipeline=True,
    )
    cache = model.make_cache()
    logits = model(tokens, cache=cache).logits
    mx.eval(logits, *[c.state for c in cache])

    assert logits.shape == (1, prompt_len, 256)
    assert mistral5_ane_prefill_status(model)["causal_pairs"] == 2
    for c in cache:
        if hasattr(c, "offset"):
            assert c.offset == prompt_len
        elif hasattr(c, "caches"):
            assert c.caches[0].offset == prompt_len
    disable_mistral5_ane_prefill(model)


def test_single_chunk_tiling_and_t_minus_1_tail_padding_matches_gpu(monkeypatch):
    """T - 1 (e.g. pp4096 with T=4096) runs padded single-chunk ANE including fused shared."""
    log = _install_fake_ane(monkeypatch, fw_events=True)
    seq_len = 1024
    prompt_len = seq_len - 1  # 1023, mirroring pp4096 (4095) with T=4096

    model = _tiny_mistral5_model(continuous=True)
    tokens = mx.random.randint(0, 256, (1, prompt_len))
    mx.eval(tokens)

    ref_cache = model.make_cache()
    ref_logits = model(tokens, cache=ref_cache).logits
    mx.eval(ref_logits, *[c.state for c in ref_cache])

    enable_mistral5_ane_prefill(
        model,
        sequence_length=seq_len,
        fraction=0.5,
        shared_fraction=0.0,
        gdn=True,
        gdn_fraction=1.0,
        dual_ane=True,
        causal_pipeline=True,
    )
    # Fused shared_experts states are attached for single-chunk fallback too.
    moe_layers = [
        layer for layer in model.layers if isinstance(layer.mlp, MistralLatentMoE)
    ]
    assert all(
        "_omlx_ane_ffn_state" in layer.mlp.shared_experts.__dict__
        for layer in moe_layers
    )

    ane_cache = model.make_cache()
    ane_logits = model(tokens, cache=ane_cache).logits
    mx.eval(ane_logits, *[c.state for c in ane_cache])

    assert ane_logits.shape == ref_logits.shape == (1, prompt_len, 256)
    assert mistral5_ane_prefill_status(model)["causal_pairs"] == 0
    assert len(log["launch_slots"]) == len(moe_layers)
    assert log["dual_only_calls"] >= len(moe_layers)
    for c_ref, c_ane in zip(ref_cache, ane_cache, strict=True):
        if hasattr(c_ane, "offset"):
            assert c_ane.offset == c_ref.offset == prompt_len
        elif hasattr(c_ane, "caches"):
            assert c_ane.caches[0].offset == c_ref.caches[0].offset == prompt_len
        elif hasattr(c_ane, "state"):
            for s_ref, s_ane in zip(c_ref.state, c_ane.state, strict=True):
                if isinstance(s_ref, mx.array) and isinstance(s_ane, mx.array):
                    assert s_ane.shape == s_ref.shape
                    s_diff = mx.abs(s_ref.astype(mx.float32) - s_ane.astype(mx.float32))
                    assert float(mx.mean(s_diff).item()) < 5e-3

    diff = mx.abs(ref_logits.astype(mx.float32) - ane_logits.astype(mx.float32))
    assert float(mx.mean(diff).item()) < 5e-3
    disable_mistral5_ane_prefill(model)


def test_explicit_zero_tail_padding_tiles_full_block_and_leaves_tail_on_gpu(
    monkeypatch,
):
    """Explicit tail_padding_min_tokens=0 disables padding while still tiling full T blocks."""
    log = _install_fake_ane(monkeypatch, fw_events=True)
    seq_len = 1024
    prompt_len = 2 * seq_len - 1  # 2047 = 1024 (ANE) + 1023 (GPU)

    model = _tiny_mistral5_model(continuous=True)
    tokens = mx.random.randint(0, 256, (1, prompt_len))
    mx.eval(tokens)

    enable_mistral5_ane_prefill(
        model,
        sequence_length=seq_len,
        tail_padding_min_tokens=0,
        fraction=0.5,
        shared_fraction=0.0,
        gdn=True,
        gdn_fraction=1.0,
        dual_ane=True,
        causal_pipeline=True,
    )
    assert mistral5_ane_prefill_status(model)["tail_padding_min_tokens"] == 0

    moe_layers = [
        layer for layer in model.layers if isinstance(layer.mlp, MistralLatentMoE)
    ]
    cache = model.make_cache()
    logits = model(tokens, cache=cache).logits
    mx.eval(logits, *[c.state for c in cache])

    assert logits.shape == (1, prompt_len, 256)
    assert mistral5_ane_prefill_status(model)["causal_pairs"] == 0
    # Exactly one full 1024-token tile ran on ANE; the 1023-token tail stayed on GPU.
    assert len(log["launch_slots"]) == len(moe_layers)
    for c in cache:
        if hasattr(c, "offset"):
            assert c.offset == prompt_len
        elif hasattr(c, "caches"):
            assert c.caches[0].offset == prompt_len
    disable_mistral5_ane_prefill(model)


def test_configure_scheduler_realigns_block_size_and_monitor_transient_bytes(monkeypatch):
    from omlx.memory_monitor import _ane_prefill_transient_bytes
    from omlx.patches.qwen35_ane_prefill import (
        configure_qwen35_ane_prefill_scheduler,
    )
    from omlx.scheduler import Scheduler, SchedulerConfig

    _install_fake_ane(monkeypatch, fw_events=True)
    model = _tiny_mistral5_model()
    enable_mistral5_ane_prefill(
        model,
        sequence_length=4096,
        fraction=0.55,
        gdn=True,
        gdn_fraction=1.0,
        dual_ane=True,
        causal_pipeline=True,
    )

    assert _ane_prefill_transient_bytes(model) == mistral5_ane_prefill_transient_bytes(
        model
    )
    assert _ane_prefill_transient_bytes(model) > 0

    stub = Scheduler.__new__(Scheduler)
    stub.model = model
    stub.config = SchedulerConfig(
        prefill_step_size=2048,
        paged_cache_block_size=2048,
        paged_ssd_cache_dir="/tmp/fake-ssd",
    )
    stub.block_aware_cache = object()
    stub._qwen35_prefill_floor = 0
    stub._qwen4_wide_prefill_step = 0
    stub._mistral_offload_step = 0
    stub._qwen35_ane_pipeline = None

    configure_qwen35_ane_prefill_scheduler(stub, 4096, causal_pipeline=True)
    assert stub._qwen35_prefill_floor == 8192
    assert stub.config.paged_cache_block_size == 8192
    disable_mistral5_ane_prefill(model)


# ---------------------------------------------------------------------------
# M4 Max: staggered tiles on one Neural Engine
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("chip", "enabled"),
    [
        ("Apple M4 Max", True),
        ("Apple M4", False),
        ("Apple M4 Pro", False),
        ("Apple M2 Max", False),
        ("Apple M5 Max", False),
        ("Apple M3 Ultra", False),
    ],
)
def test_ane_pair_pipeline_builds_only_on_m4_max(monkeypatch, chip, enabled):
    from omlx.patches.mistral_large5 import ane_pair, prefill_m3
    from omlx.scheduler import Scheduler

    _install_fake_ane(monkeypatch)
    monkeypatch.setattr(prefill_m3, "_CHIP", chip)
    monkeypatch.setattr(ane_pair, "_eligible", lambda layers: True)
    model = _tiny_mistral5_model()
    assert enable_mistral5_ane_prefill(model, causal_pipeline=True) > 0
    config = model.model._omlx_ane_causal_pipeline_config
    assert isinstance(config, ane_pair.AnePairPipeline) is enabled
    stub = Scheduler.__new__(Scheduler)
    stub.model = model
    width = stub._detect_qwen35_ane_causal_prefill_floor()
    assert width == (3 if enabled else 2) * config.sequence_length
    assert mistral5_ane_prefill_transient_bytes(model) > 0
    disable_mistral5_ane_prefill(model)


def test_ane_pair_pipeline_declines_other_model_sizes(monkeypatch):
    from omlx.patches.mistral_large5 import ane_pair, prefill_m3

    _install_fake_ane(monkeypatch)
    monkeypatch.setattr(prefill_m3, "_CHIP", "Apple M4 Max")
    assert ane_pair.build(_tiny_mistral5_model().model.layers) is None


@pytest.mark.parametrize("tiles", [1, 2, 3])
def test_ane_pair_order_keeps_dependencies_and_slots(tiles):
    from omlx.patches.mistral_large5 import ane_pair

    kinds = [(True, "dense")] * 2 + [(True, None), (False, "moe"), (True, "moe")] * 8
    ops = ane_pair._operations(kinds, tiles)
    order = ane_pair.plan_order(kinds, tiles)
    position = {name: i for i, name in enumerate(order)}
    assert len(position) == len(order) == len(ops)
    launches = [name for name in order if ops[name][0] == "ane"]
    consumed = {}
    for name, (_, _, needs) in ops.items():
        for need in needs:
            assert position[need] < position[name]
            consumed[need] = position[name]
    # A slot's surfaces must be read before the same slot is written again.
    for i, name in enumerate(launches[: -ane_pair._SLOTS]):
        assert consumed[name] < position[launches[i + ane_pair._SLOTS]]


@pytest.mark.parametrize("rows", [64, 95, 128, 127, 112, 192, 200, 300])
def test_ane_pair_pipeline_matches_gpu_and_leaves_exact_cache_shapes(monkeypatch, rows):
    from omlx.patches.mistral_large5 import ane_pair, prefill_m3

    log = _install_fake_ane(monkeypatch)
    monkeypatch.setattr(prefill_m3, "_CHIP", "Apple M4 Max")
    monkeypatch.setattr(ane_pair, "_eligible", lambda layers: True)
    monkeypatch.setattr(ane_pair, "TILE", 64)
    monkeypatch.setattr(ane_pair, "_MIN_SINGLE", 56)
    monkeypatch.setattr(ane_pair, "_MIN_LAST", 32)
    mx.random.seed(0)
    model = _tiny_mistral5_model(continuous=True)
    tokens = mx.random.randint(0, 256, (1, rows))
    token = mx.array([[42]], dtype=mx.int32)
    expected_cache, actual_cache = model.make_cache(), model.make_cache()
    expected = [model(t, cache=expected_cache).logits for t in (tokens, token)]
    mx.eval(expected)

    enable_mistral5_ane_prefill(model, causal_pipeline=True)
    actual = [model(t, cache=actual_cache).logits for t in (tokens, token)]
    mx.eval(actual)
    assert log["launch_slots"]
    assert len(log["launch_slots"]) == len(log["consume_slots"])
    for a, b in zip(actual, expected, strict=True):
        assert a.shape == b.shape
        assert mx.abs(a.astype(mx.float32) - b.astype(mx.float32)).mean().item() < 2e-2
    for a, b in zip(actual_cache, expected_cache, strict=True):
        assert [s.shape for s in _arrays(a.state)] == [
            s.shape for s in _arrays(b.state)
        ]

    # Short tiles and row-exact verification stay on the GPU.
    launches = len(log["launch_slots"])
    mx.eval(model(tokens[:, :55], cache=model.make_cache()).logits)
    set_verify_qmm_armed(True, row_exact=True)
    try:
        mx.eval(model(tokens, cache=model.make_cache()).logits)
    finally:
        set_verify_qmm_armed(False)
    assert len(log["launch_slots"]) == launches
    disable_mistral5_ane_prefill(model)


def _arrays(state):
    from mlx.utils import tree_flatten

    return [a for _, a in tree_flatten(state) if isinstance(a, mx.array)]
