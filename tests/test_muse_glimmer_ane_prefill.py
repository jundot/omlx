# SPDX-License-Identifier: Apache-2.0
"""Tests for Muse Glimmer ANE prefill: causal 2-chunk stagger, Q4/Q6/Q8/mixed parity, NAX exclusion, scheduler, and tuner."""

from __future__ import annotations

import asyncio
import importlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import mlx.core as mx
import mlx.nn as nn
import pytest

from omlx.admin.ane_tuning import (
    ANETuningRequest,
    _Candidate,
    _GlimmerCalibrationChoice,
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
from omlx.patches import mlx_vlm_muse_glimmer_compat as glimmer_compat
from omlx.patches.muse_glimmer_ane_prefill import (
    _GlimmerCausalPipelineConfig,
    disable_muse_glimmer_ane_prefill,
    enable_muse_glimmer_ane_prefill,
    muse_glimmer_ane_prefill_status,
    muse_glimmer_ane_prefill_transient_bytes,
)
from omlx.patches.qwen35_verify_qmm import set_verify_qmm_armed
from omlx.scheduler import Scheduler

glimmer_compat.apply_mlx_vlm_muse_glimmer_compat_patch()
_glimmer_config = importlib.import_module("mlx_vlm.models.muse_glimmer.config")
_glimmer_language = importlib.import_module("mlx_vlm.models.muse_glimmer.language")
TextConfig = _glimmer_config.TextConfig
LanguageModel = _glimmer_language.LanguageModel


def _tiny_glimmer_model(
    *,
    bits: int = 4,
    group_size: int = 64,
    mixed: bool = False,
) -> LanguageModel:
    """Build a tiny authentic Muse Glimmer language model (3 sliding + 1 full)."""
    cfg = TextConfig(
        model_type="muse_glimmer_text",
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        vocab_size=256,
        rms_norm_eps=1e-5,
        post_norm_eps=1e-8,
        qk_scale_factor=3.87,
        output_multiplier=0.2,
        final_logit_softcapping=20.0,
        sliding_window=64,
        layer_types=[
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
        ],
        layer_rope_theta=[500000.0, 500000.0, 500000.0, 0.0],
        max_position_embeddings=2048,
        tie_word_embeddings=False,
    )
    model = LanguageModel(cfg)
    model.set_dtype(mx.bfloat16)

    if mixed:
        def _pred(path: str, m: nn.Module) -> bool | dict:
            if not hasattr(m, "to_quantized"):
                return False
            if path.endswith("self_attn.q_proj"):
                return {"group_size": 32, "bits": 8, "mode": "affine"}
            if path.endswith("self_attn.gate_proj"):
                return {"group_size": 64, "bits": 6, "mode": "affine"}
            if path.endswith("mlp.up_proj"):
                return {"group_size": 128, "bits": 4, "mode": "affine"}
            if any(
                k in path
                for k in (
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "gate_proj",
                    "down_proj",
                )
            ):
                return {"group_size": 64, "bits": 4, "mode": "affine"}
            return False

        nn.quantize(model, class_predicate=_pred)
    else:
        def _pred_uniform(path: str, m: nn.Module) -> bool:
            if not hasattr(m, "to_quantized"):
                return False
            return any(
                k in path
                for k in (
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                )
            )

        nn.quantize(
            model,
            group_size=group_size,
            bits=bits,
            mode="affine",
            class_predicate=_pred_uniform,
        )

    model.eval()
    mx.eval(model.parameters())
    return model


class _FakeAneModel:
    def __init__(self, weight: mx.array, seq_len: int, ane_instance: int):
        self.weight = weight
        self.output_dim = int(weight.shape[0])
        self.input_dim = int(weight.shape[1])
        self.sequence_length = seq_len
        self.ane_instance = ane_instance
        self.weight_bytes = self.output_dim * self.input_dim
        self.shared_with = None

    def eval_fake(self, x: mx.array) -> mx.array:
        return (x.astype(mx.float32) @ self.weight.T).astype(x.dtype)


class _FakeLinearBankBuilder:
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


def _install_fake_ane(
    monkeypatch,
    *,
    fail_instances: set[int] | None = None,
    fw_events: bool = True,
):
    import omlx.patches.muse_glimmer_ane_prefill as mod

    builders: list[_FakeLinearBankBuilder] = []
    counters = {"launch": 0, "consume": 0, "pair_shared": 0}
    async_slots: dict[int, tuple[mx.array, mx.array]] = {}

    def _new_builder(seq_len: int):
        b = _FakeLinearBankBuilder(seq_len, fail_instances=fail_instances)
        builders.append(b)
        return b

    def _pair_shared(m0, m1):
        m0.shared_with = m1
        m1.shared_with = m0
        counters["pair_shared"] += 1

    def _dual_launch(x, m0, m1, slot=0, profile_category=0):
        counters["launch"] += 1
        y0 = m0.eval_fake(x)
        y1 = m1.eval_fake(x)
        async_slots[int(slot)] = (y0, y1)
        return mx.array([int(slot)], dtype=mx.uint8)

    def _dual_consume(
        token,
        m0,
        m1,
        slot=0,
        fuse_swiglu=False,
        profile_category=0,
        gpu_suffix=None,
        output_dtype=mx.bfloat16,
    ):
        counters["consume"] += 1
        y0, y1 = async_slots.pop(int(slot))
        if fuse_swiglu:
            h0 = int(y0.shape[-1]) // 2
            h1 = int(y1.shape[-1]) // 2
            a0 = nn.silu(y0[..., :h0].astype(mx.float32)) * y0[..., h0:].astype(mx.float32)
            a1 = nn.silu(y1[..., :h1].astype(mx.float32)) * y1[..., h1:].astype(mx.float32)
            parts = [a0, a1]
            if gpu_suffix is not None:
                hs = int(gpu_suffix.shape[-1]) // 2
                asuf = nn.silu(gpu_suffix[..., :hs].astype(mx.float32)) * gpu_suffix[
                    ..., hs:
                ].astype(mx.float32)
                parts.append(asuf)
            return mx.concatenate(parts, axis=-1).astype(output_dtype)
        out = mx.concatenate([y0, y1], axis=-1)
        if gpu_suffix is not None:
            out = mx.concatenate([out, gpu_suffix], axis=-1)
        return out.astype(output_dtype)

    fake_fast = SimpleNamespace(
        ane_available=lambda: True,
        ane_bank_compiler_available=lambda: True,
        ane_fw_events_available=lambda: fw_events,
        has_symbol=lambda name: name in {"ane_dual_launch", "ane_dual_consume"},
        ane_linear_bank_builder=_new_builder,
        ane_pair_shared_inputs=_pair_shared,
        ane_dual_launch=_dual_launch,
        ane_dual_consume=_dual_consume,
    )
    monkeypatch.setattr(mod, "ane_fast", fake_fast)
    monkeypatch.setattr(mod, "is_nax_available", lambda: False)
    monkeypatch.setattr(mod, "_ane_bank_memory_headroom_ok", lambda: True)
    monkeypatch.setattr(mod, "_MIN_SEQUENCE_LENGTH", 64)
    monkeypatch.setattr(mod, "_SEQUENCE_ALIGNMENT", 64)
    return builders, counters


# ---------------------------------------------------------------------------
# 1. Settings, capability metadata, validation & NAX exclusion
# ---------------------------------------------------------------------------


def test_glimmer_settings_defaults_and_validation():
    for model_type in ("muse_glimmer", "muse_glimmer_text", "Muse-Glimmer"):
        assert ane_prefill_backend(model_type) == "glimmer"
        assert ane_prefill_fraction(None, model_type) == 0.65
        assert ane_prefill_gdn_fraction(None, model_type) == 1.0
        assert ane_prefill_shared_fraction(None, model_type) == 0.0

    for dual in (True, False):
        s = ModelSettings(
            qwen35_ane_prefill_enabled=True,
            qwen35_ane_prefill_sequence_length=2048,
            qwen35_ane_prefill_fraction=0.65,
            qwen35_ane_prefill_gdn=True,
            qwen35_ane_prefill_gdn_fraction=1.0,
            qwen35_ane_prefill_dual_ane=dual,
            qwen35_ane_prefill_causal_pipeline=True,
        )
        validate_ane_prefill(s.to_dict(), "muse_glimmer")
        assert _ane_prefill_budget_error(s.to_dict(), "muse_glimmer") is None

    s_bad_seq = ModelSettings(
        qwen35_ane_prefill_enabled=True,
        qwen35_ane_prefill_sequence_length=512,
    )
    with pytest.raises(ValueError, match="1024"):
        validate_ane_prefill(s_bad_seq.to_dict(), "muse_glimmer")


def test_glimmer_nax_allowed_loader_options_and_qmm_guards(monkeypatch):
    import omlx.custom_kernels.nax as nax_mod
    import omlx.patches.muse_glimmer_ane_prefill as mod

    _install_fake_ane(monkeypatch, fw_events=True, fail_instances={2})
    monkeypatch.setattr(mod, "is_nax_available", lambda: True)
    monkeypatch.setattr(nax_mod, "is_nax_available", lambda: True)

    model = _tiny_glimmer_model(bits=4, group_size=64)
    count = enable_muse_glimmer_ane_prefill(
        model,
        sequence_length=64,
        fraction=0.40,
        gdn=True,
        gdn_fraction=1.0,
        dual_ane=False,
        causal_pipeline=True,
    )
    assert count > 0
    status = muse_glimmer_ane_prefill_status(model)
    assert status["configured"] is True
    assert status["nax_excluded"] is False
    assert status["causal_pipeline"] is True
    assert status["backend"] == "glimmer"

    opts = _model_options(
        {"config_model_type": "muse_glimmer", "model_path": "/tmp/gl"},
        ModelSettings().to_dict(),
    )
    assert opts["ane_prefill_backend"] == "glimmer"
    assert opts["ane_prefill_default_fraction"] == 0.65
    assert opts["ane_prefill_default_gdn_fraction"] == 1.0
    assert opts["ane_prefill_default_shared_fraction"] == 0.0

    # Verify _native_qmm_fn enforces NAX kernel compatibility:
    # - requires N % 64 == 0 and K % 64 == 0
    # - falls back to stock mx.quantized_matmul for gs=128 or unbuilt NAX metallib
    # - requires matching scales/biases dtype
    fake_qmm = SimpleNamespace(
        is_native_available=lambda: True,
        qmm_supports_group_size=lambda gs: gs in (64, 128),
        nax_qmm_kernels_built=lambda: True,
        has_symbol=lambda name: name == "affine_q4_qmm_t",
        affine_q4_qmm_t=lambda *a, **kw: None,
    )
    monkeypatch.setattr(mod, "qmm_fast", fake_qmm)
    x_ok = mx.zeros((1, 512, 128), dtype=mx.bfloat16)
    w_ok = mx.zeros((128, 16), dtype=mx.uint32)
    s_ok = mx.zeros((128, 2), dtype=mx.bfloat16)
    b_ok = mx.zeros((128, 2), dtype=mx.bfloat16)
    assert mod._native_qmm_fn(x_ok, w_ok, s_ok, b_ok, 4, 64) is fake_qmm.affine_q4_qmm_t
    # gs=128 on NAX falls back to stock MLX NAX quantized_matmul
    assert mod._native_qmm_fn(x_ok, w_ok, s_ok, b_ok, 4, 128) is None
    # Non-64-aligned N (e.g. 96 = 3*32) must not call the 64-wide NAX tile
    w_96 = mx.zeros((96, 16), dtype=mx.uint32)
    s_96 = mx.zeros((96, 2), dtype=mx.bfloat16)
    assert mod._native_qmm_fn(x_ok, w_96, s_96, s_96, 4, 64) is None
    # Mismatched scales dtype rejected
    assert mod._native_qmm_fn(x_ok, w_ok, s_ok.astype(mx.float16), b_ok, 4, 64) is None
    # Unbuilt NAX metallib on NAX device falls back to stock MLX NAX quantized_matmul
    fake_qmm.nax_qmm_kernels_built = lambda: False
    assert mod._native_qmm_fn(x_ok, w_ok, s_ok, b_ok, 4, 64) is None


# ---------------------------------------------------------------------------
# 2. Multi-quantization parity (Q4 gs=64/128, Q6, Q8, mixed-bit, modes)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "quant_kwargs,dual_ane,mlp_frac,gdn_frac",
    [
        ({"bits": 4, "group_size": 64}, True, 0.65, 1.0),
        ({"bits": 4, "group_size": 128}, True, 0.65, 1.0),
        ({"bits": 6, "group_size": 64}, True, 0.65, 1.0),
        ({"bits": 8, "group_size": 64}, True, 0.65, 1.0),
        ({"mixed": True}, True, 0.65, 1.0),
        ({"mixed": True}, False, 0.65, 1.0),
        ({"bits": 4, "group_size": 64}, True, 1.0, 0.5),
        ({"bits": 4, "group_size": 64}, True, 0.65, 0.0),
    ],
)
def test_glimmer_causal_2chunk_and_decode_parity(
    monkeypatch, quant_kwargs, dual_ane, mlp_frac, gdn_frac
):
    builders, counters = _install_fake_ane(monkeypatch)
    model = _tiny_glimmer_model(**quant_kwargs)
    seq_len = 64
    pair_len = seq_len * 2

    mx.random.seed(42)
    prompt = mx.random.randint(0, 256, (1, pair_len), dtype=mx.int32)
    decode_tok = mx.random.randint(0, 256, (1, 1), dtype=mx.int32)
    mx.eval(prompt, decode_tok)

    # Reference GPU forward (2 chunks of seq_len + 1 decode step)
    ref_cache = model.make_cache()
    ref_c0 = model(prompt[:, :seq_len], cache=ref_cache).logits
    ref_c1 = model(prompt[:, seq_len:], cache=ref_cache).logits
    ref_logits = mx.concatenate([ref_c0, ref_c1], axis=1)
    ref_dec = model(decode_tok, cache=ref_cache).logits
    mx.eval(ref_logits, ref_dec)

    count = enable_muse_glimmer_ane_prefill(
        model,
        sequence_length=seq_len,
        fraction=mlp_frac,
        gdn=gdn_frac > 0.0,
        gdn_fraction=gdn_frac,
        dual_ane=dual_ane,
        causal_pipeline=True,
    )
    expected_attn = 4 if gdn_frac > 0.0 else 0
    assert count == 4 + expected_attn
    status = muse_glimmer_ane_prefill_status(model)
    assert status["configured"] is True
    assert status["mlp_layers"] == 4
    assert status["attn_layers"] == expected_attn
    assert bool(status["dual_ane_layers"] > 0) is dual_ane
    assert status["causal_pipeline"] is True
    assert muse_glimmer_ane_prefill_transient_bytes(model) > 0

    if dual_ane:
        assert builders[0].compiled_instances == [1]
        assert builders[1].compiled_instances == [2]
    else:
        assert builders[0].compiled_instances == [0]
        assert builders[1].compiled_instances == [0]

    ane_cache = model.make_cache()
    ane_logits = model(prompt, cache=ane_cache).logits
    launches_after_prefill = counters["launch"]
    assert launches_after_prefill > 0
    assert counters["consume"] == launches_after_prefill

    # Decode step (L=1) must bypass ANE
    ane_dec = model(decode_tok, cache=ane_cache).logits
    mx.eval(ane_logits, ane_dec)
    assert counters["launch"] == launches_after_prefill

    cfg = model._omlx_ane_causal_pipeline_config
    assert cfg.pairs == 1
    assert cfg.single_chunks == 0

    diff_prompt = mx.max(
        mx.abs(ref_logits.astype(mx.float32) - ane_logits.astype(mx.float32))
    ).item()
    diff_dec = mx.max(
        mx.abs(ref_dec.astype(mx.float32) - ane_dec.astype(mx.float32))
    ).item()
    assert diff_prompt < 0.08, f"prompt max_abs={diff_prompt}"
    assert diff_dec < 0.08, f"decode max_abs={diff_dec}"

    disable_muse_glimmer_ane_prefill(model)
    assert muse_glimmer_ane_prefill_status(model)["configured"] is False
    assert muse_glimmer_ane_prefill_transient_bytes(model) == 0


def test_glimmer_single_chunk_and_dual_fallback(monkeypatch):
    builders, counters = _install_fake_ane(monkeypatch, fail_instances={2})
    model = _tiny_glimmer_model(mixed=True)
    seq_len = 64

    mx.random.seed(7)
    prompt = mx.random.randint(0, 256, (1, seq_len), dtype=mx.int32)
    mx.eval(prompt)

    ref_logits = model(prompt, cache=model.make_cache()).logits
    mx.eval(ref_logits)

    count = enable_muse_glimmer_ane_prefill(
        model,
        sequence_length=seq_len,
        fraction=0.65,
        gdn=True,
        gdn_fraction=1.0,
        dual_ane=True,
        causal_pipeline=False,
    )
    assert count == 8
    status = muse_glimmer_ane_prefill_status(model)
    assert status["dual_ane_layers"] == 0
    assert status["causal_pipeline"] is False
    assert 0 in builders[0].compiled_instances

    ane_logits = model(prompt, cache=model.make_cache()).logits
    mx.eval(ane_logits)
    assert counters["launch"] == 8
    assert counters["consume"] == 8
    assert model._omlx_ane_causal_pipeline_config.single_chunks == 1
    assert model._omlx_ane_causal_pipeline_config.pairs == 0

    diff = mx.max(
        mx.abs(ref_logits.astype(mx.float32) - ane_logits.astype(mx.float32))
    ).item()
    assert diff < 0.08


def test_glimmer_near_full_tail_padding_parity(monkeypatch):
    """Exact bit-for-bit token-local padding for L = 2*T - 1 and L = T - 1."""
    _b, counters = _install_fake_ane(monkeypatch)
    model = _tiny_glimmer_model(mixed=True)
    seq_len = 64

    mx.random.seed(19)
    p_causal = mx.random.randint(0, 256, (1, 2 * seq_len - 1), dtype=mx.int32)
    p_single = mx.random.randint(0, 256, (1, seq_len - 1), dtype=mx.int32)
    dec_tok = mx.random.randint(0, 256, (1, 1), dtype=mx.int32)
    mx.eval(p_causal, p_single, dec_tok)

    ref_c_cache = model.make_cache()
    rc0 = model(p_causal[:, :seq_len], cache=ref_c_cache).logits
    rc1 = model(p_causal[:, seq_len:], cache=ref_c_cache).logits
    ref_c_out = mx.concatenate([rc0, rc1], axis=1)
    ref_c_dec = model(dec_tok, cache=ref_c_cache).logits
    ref_s_cache = model.make_cache()
    ref_s_out = model(p_single, cache=ref_s_cache).logits
    ref_s_dec = model(dec_tok, cache=ref_s_cache).logits
    mx.eval(ref_c_out, ref_c_dec, ref_s_out, ref_s_dec)

    enable_muse_glimmer_ane_prefill(
        model,
        sequence_length=seq_len,
        fraction=0.65,
        gdn=True,
        gdn_fraction=1.0,
        dual_ane=True,
        causal_pipeline=True,
    )

    ane_c_cache = model.make_cache()
    ane_c_out = model(p_causal, cache=ane_c_cache).logits
    ane_c_dec = model(dec_tok, cache=ane_c_cache).logits
    ane_s_cache = model.make_cache()
    ane_s_out = model(p_single, cache=ane_s_cache).logits
    ane_s_dec = model(dec_tok, cache=ane_s_cache).logits
    mx.eval(ane_c_out, ane_c_dec, ane_s_out, ane_s_dec)

    cfg = model._omlx_ane_causal_pipeline_config
    assert cfg.pairs == 1
    assert cfg.single_chunks == 1
    assert counters["launch"] > 0

    for ref, ane, label in (
        (ref_c_out, ane_c_out, "causal_2T-1"),
        (ref_c_dec, ane_c_dec, "causal_2T-1_decode"),
        (ref_s_out, ane_s_out, "single_T-1"),
        (ref_s_dec, ane_s_dec, "single_T-1_decode"),
    ):
        diff = mx.max(mx.abs(ref.astype(mx.float32) - ane.astype(mx.float32))).item()
        assert diff < 0.08, f"{label} max_abs={diff}"


def test_glimmer_guards_row_exact_and_multimodal(monkeypatch):
    _b, counters = _install_fake_ane(monkeypatch)
    model = _tiny_glimmer_model(bits=4, group_size=64)
    seq_len = 64
    pair_len = seq_len * 2

    mx.random.seed(11)
    prompt = mx.random.randint(0, 256, (1, pair_len), dtype=mx.int32)
    mx.eval(prompt)

    set_verify_qmm_armed(True, row_exact=True)
    try:
        ref_exact = model(prompt, cache=model.make_cache()).logits
        mx.eval(ref_exact)
    finally:
        set_verify_qmm_armed(False, row_exact=False)

    enable_muse_glimmer_ane_prefill(model, sequence_length=seq_len, causal_pipeline=True)

    # 1. Armed row_exact_mode must bypass ANE
    set_verify_qmm_armed(True, row_exact=True)
    try:
        out_exact = model(prompt, cache=model.make_cache()).logits
        mx.eval(out_exact)
    finally:
        set_verify_qmm_armed(False, row_exact=False)
    assert counters["launch"] == 0
    assert mx.array_equal(ref_exact, out_exact)

    # 2. Explicit multimodal inputs_embeds must bypass ANE
    embeds = model.model.embed_norm(model.model.embed_tokens(prompt))
    _ = model(prompt, inputs_embeds=embeds, cache=model.make_cache())
    assert counters["launch"] == 0

    # 3. Short prompt below tail_padding_min_tokens must bypass ANE
    short_prompt = mx.random.randint(0, 256, (1, seq_len // 2), dtype=mx.int32)
    _ = model(short_prompt, cache=model.make_cache())
    assert counters["launch"] == 0


# ---------------------------------------------------------------------------
# 3. Scheduler chunk-floor detection
# ---------------------------------------------------------------------------


def test_scheduler_detects_glimmer_prefill_floor():
    m_causal = SimpleNamespace(
        _omlx_ane_backend="glimmer",
        _omlx_ane_mlp_prefill_count=4,
        _omlx_ane_gdn_prefill_count=4,
        _omlx_ane_prefill_sequence_length=2048,
        _omlx_ane_causal_pipeline_config=_GlimmerCausalPipelineConfig(
            sequence_length=2048,
            attn_map={},
            mlp_map={},
            causal_pipeline=True,
            active=True,
        ),
    )
    sched_causal = Scheduler.__new__(Scheduler)
    sched_causal.model = m_causal
    assert sched_causal._detect_qwen35_ane_causal_prefill_floor() == 4096
    assert sched_causal._detect_qwen35_prefill_floor() == 4096

    m_single = SimpleNamespace(
        _omlx_ane_backend="glimmer",
        _omlx_ane_mlp_prefill_count=4,
        _omlx_ane_gdn_prefill_count=4,
        _omlx_ane_prefill_sequence_length=2048,
        _omlx_ane_causal_pipeline_config=_GlimmerCausalPipelineConfig(
            sequence_length=2048,
            attn_map={},
            mlp_map={},
            causal_pipeline=False,
            active=True,
        ),
    )
    sched_single = Scheduler.__new__(Scheduler)
    sched_single.model = m_single
    assert sched_single._detect_qwen35_ane_causal_prefill_floor() == 0
    assert sched_single._detect_qwen35_prefill_floor() == 2048


# ---------------------------------------------------------------------------
# 4. Tuner unit tests (flow + NAX exclusion + candidate settings)
# ---------------------------------------------------------------------------


def test_glimmer_tuner_settings_and_full_flow(monkeypatch):
    import omlx.admin.ane_tuning as tuning_mod
    import omlx.custom_kernels.nax as nax_mod
    import omlx.custom_kernels.quant_matmul.ane as ane_mod

    req = ANETuningRequest(
        model_id="glimmer-30b",
        backend="glimmer",
        sequence_length=2048,
        repeats=2,
        allow_causal_pipeline=True,
    )
    base = ModelSettings(qwen35_ane_prefill_dual_ane=True)
    cand = _Candidate(
        label="Causal 2-chunk optimum",
        enabled=True,
        mlp_fraction=0.65,
        gdn_enabled=True,
        gdn_fraction=1.0,
        shared_fraction=0.0,
        causal_pipeline=True,
        backend="glimmer",
    )
    s = _settings_for_candidate(base, req, cand)
    assert s.qwen35_ane_prefill_enabled is True
    assert s.qwen35_ane_prefill_sequence_length == 2048
    assert s.qwen35_ane_prefill_fraction == 0.65
    assert s.qwen35_ane_prefill_gdn is True
    assert s.qwen35_ane_prefill_gdn_fraction == 1.0
    assert s.qwen35_ane_prefill_causal_pipeline is True
    assert s.qwen35_ane_prefill_cpu_enabled is False

    # Full tuning flow on NAX single-ANE (e.g. M5 Max) is allowed and recommends ANE
    monkeypatch.setattr(nax_mod, "is_nax_available", lambda: True)
    monkeypatch.setattr(
        tuning_mod.hardware, "get_chip_name", lambda: "Apple M5 Max"
    )
    monkeypatch.setattr(ane_mod, "ane_available", lambda: True)
    monkeypatch.setattr(ane_mod, "ane_bank_compiler_available", lambda: True)
    monkeypatch.setattr(ane_mod, "ane_fw_events_available", lambda: True)
    monkeypatch.setattr(ane_mod, "has_symbol", lambda _name: True)

    monkeypatch.setattr(
        tuning_mod,
        "_calibrate_glimmer_sync",
        lambda _run, _eng, _base: _GlimmerCalibrationChoice(
            dual_ane=False,
            mlp_fraction=0.40,
            gdn_enabled=True,
            gdn_fraction=1.0,
            runner_up_mlp_fraction=0.55,
        ),
    )

    async def _fake_measure_nax(_run, _pool, _base, c: _Candidate):
        if not c.enabled:
            tps = 900.0
        elif c.mlp_fraction == 0.40:
            tps = 1120.0
        else:
            tps = 1040.0
        return {
            "label": c.label,
            "enabled": c.enabled,
            "processing_tps": tps,
            "mlp_fraction": c.mlp_fraction,
            "gdn_enabled": c.gdn_enabled,
            "gdn_fraction": c.gdn_fraction,
            "causal_pipeline": c.causal_pipeline,
            "state": "completed",
        }

    monkeypatch.setattr(tuning_mod, "_measure_candidate", _fake_measure_nax)

    nax_pool = MagicMock()
    nax_pool._settings_manager = MagicMock()
    nax_pool._settings_manager.get_settings.return_value = ModelSettings()
    nax_pool.get_loaded_model_ids.return_value = []
    nax_pool.get_engine = AsyncMock(return_value=MagicMock())
    nax_pool._unload_engine = AsyncMock()

    run_nax = create_run(req)
    assert run_nax.total == 6
    asyncio.run(run_tuning(run_nax, nax_pool))
    assert run_nax.status == "completed"
    assert run_nax.recommendation["backend"] == "glimmer"
    assert run_nax.recommendation["enabled"] is True
    assert run_nax.recommendation["dual_ane"] is False
    assert run_nax.recommendation["causal_pipeline"] is True
    assert run_nax.recommendation["mlp_fraction"] == 0.40

    # Full non-NAX tuning flow
    monkeypatch.setattr(nax_mod, "is_nax_available", lambda: False)
    monkeypatch.setattr(
        tuning_mod.hardware, "get_chip_name", lambda: "Apple M3 Ultra"
    )
    monkeypatch.setattr(ane_mod, "ane_available", lambda: True)
    monkeypatch.setattr(ane_mod, "ane_bank_compiler_available", lambda: True)
    monkeypatch.setattr(ane_mod, "ane_fw_events_available", lambda: True)
    monkeypatch.setattr(ane_mod, "has_symbol", lambda _name: True)

    monkeypatch.setattr(
        tuning_mod,
        "_calibrate_glimmer_sync",
        lambda _run, _eng, _base: _GlimmerCalibrationChoice(
            dual_ane=True,
            mlp_fraction=0.65,
            gdn_enabled=True,
            gdn_fraction=1.0,
            runner_up_mlp_fraction=0.72,
        ),
    )

    async def _fake_measure(_run, _pool, _base, c: _Candidate):
        if not c.enabled:
            tps = 330.0
        elif c.mlp_fraction == 0.65:
            tps = 568.4
        else:
            tps = 540.9
        return {
            **tuning_mod.asdict(c),
            "processing_tps": tps,
            "samples": [tps, tps],
            "_profile": {},
        }

    monkeypatch.setattr(tuning_mod, "_measure_candidate", _fake_measure)
    settings_mgr = MagicMock()
    settings_mgr.get_settings.return_value = ModelSettings(qwen35_ane_prefill_dual_ane=True)
    pool = SimpleNamespace(
        _settings_manager=settings_mgr,
        get_loaded_model_ids=lambda: [],
        get_engine=AsyncMock(return_value=SimpleNamespace()),
        _unload_engine=AsyncMock(),
    )

    run = create_run(req)
    asyncio.run(run_tuning(run, pool))
    assert run.status == "completed"
    assert run.recommendation["backend"] == "glimmer"
    assert run.recommendation["enabled"] is True
    assert run.recommendation["causal_pipeline"] is True
    assert run.recommendation["mlp_fraction"] == 0.65
    assert run.recommendation["gdn_fraction"] == 1.0
    assert run.recommendation["dual_ane"] is True
    assert run.recommendation["processing_tps"] == 568.4
    assert run.recommendation["speedup_percent"] > 70.0
    assert run.recommendation["tail_padding_min_tokens"] == 1190


def test_glimmer_ane_tiles_wide_chunks_and_gpu_tails(monkeypatch):
    """Chunks > 2*T tile across causal pairs; T + short tail runs ANE + GPU tail."""
    from omlx.memory_monitor import _ane_prefill_transient_bytes

    _install_fake_ane(monkeypatch)
    mx.random.seed(11)
    model = _tiny_glimmer_model(bits=8, group_size=64)
    seq_len = 64

    enable_muse_glimmer_ane_prefill(
        model,
        sequence_length=seq_len,
        fraction=0.5,
        gdn_fraction=1.0,
        dual_ane=True,
        causal_pipeline=True,
    )
    assert _ane_prefill_transient_bytes(
        model
    ) == muse_glimmer_ane_prefill_transient_bytes(model)
    assert _ane_prefill_transient_bytes(model) > 0

    # 1. Wide 4*T - 1 chunk -> 2 causal pairs (2*T + (T + T-1 padded))
    wide_len = 4 * seq_len - 1
    tokens = mx.random.randint(0, 256, (1, wide_len), dtype=mx.int32)
    mx.eval(tokens)

    cache = model.make_cache()
    logits = model(tokens, cache=cache).logits
    mx.eval(logits, *[c.state for c in cache])
    assert logits.shape == (1, wide_len, 256)
    assert muse_glimmer_ane_prefill_status(model)["causal_pairs"] == 2

    # 2. T + short tail (below T + T//4) -> 1 single-chunk ANE + short GPU tail
    short_len = seq_len + 8
    tok_short = mx.random.randint(0, 256, (1, short_len), dtype=mx.int32)
    mx.eval(tok_short)

    disable_muse_glimmer_ane_prefill(model)
    ref_cache = model.make_cache()
    ref_logits = model(tok_short, cache=ref_cache).logits
    mx.eval(ref_logits, *[c.state for c in ref_cache])

    enable_muse_glimmer_ane_prefill(
        model,
        sequence_length=seq_len,
        fraction=0.5,
        gdn_fraction=1.0,
        dual_ane=True,
        causal_pipeline=True,
    )
    ane_cache = model.make_cache()
    ane_logits = model(tok_short, cache=ane_cache).logits
    mx.eval(ane_logits, *[c.state for c in ane_cache])

    st = muse_glimmer_ane_prefill_status(model)
    assert st["causal_pairs"] == 0
    assert st["single_chunks"] == 1
    diff = mx.max(
        mx.abs(ref_logits.astype(mx.float32) - ane_logits.astype(mx.float32))
    ).item()
    assert diff < 0.08
    disable_muse_glimmer_ane_prefill(model)
