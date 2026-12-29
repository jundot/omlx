# SPDX-License-Identifier: Apache-2.0
"""Tests for Qwen4 causal 2-chunk ANE prefill on main's layers and ANE tuner."""

from __future__ import annotations

import asyncio
import importlib
from types import SimpleNamespace
from unittest.mock import AsyncMock

import mlx.core as mx
import mlx.nn as nn
import pytest

from omlx.admin.ane_tuning import (
    ANETuningRequest,
    _calibrate_components_sync,
    create_run,
    run_tuning,
)
from omlx.memory_monitor import _ane_prefill_transient_bytes
from omlx.model_settings import ModelSettings
from omlx.patches import mlx_vlm_qwen4_exp_compat as qwen4_compat
from omlx.patches import qwen35_ane_prefill as q35_ane
from omlx.patches.qwen35_verify_qmm import set_verify_qmm_armed

qwen4_compat.apply_mlx_vlm_qwen4_exp_compat_patch()
_qwen4_config = importlib.import_module("mlx_vlm.models.qwen4_exp.config")
_qwen4_language = importlib.import_module("mlx_vlm.models.qwen4_exp.language")
TextConfig = _qwen4_config.TextConfig
ModelConfig = _qwen4_config.ModelConfig
LanguageModel = _qwen4_language.LanguageModel
QSAQuantizedKVCache = _qwen4_language.QSAQuantizedKVCache


def _tiny_qwen4_model(
    *,
    bits: int = 8,
    group_size: int = 64,
    mixed: bool = False,
    indexer_budget: int = 512,
) -> LanguageModel:
    """Build a tiny authentic Qwen4-Exp language model (3 GDN + 1 QSA + PLE + MoE)."""
    cfg = TextConfig(
        model_type="qwen4_moe_text",
        hidden_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        linear_conv_kernel_dim=4,
        num_experts=4,
        num_experts_per_tok=2,
        shared_expert_intermediate_size=128,
        moe_intermediate_size=128,
        rms_norm_eps=1e-6,
        vocab_size=256,
        max_position_embeddings=4096,
        hc_count=4,
        hc_lowrank=64,
        full_attention_interval=4,
        ple_layer_ids=[2],
        ple_embed_dim=128,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=256,
        make_ngram_vocab_size_divisible_by=64,
        split_ngram_parts=2,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=64,
        indexer_budget=indexer_budget,
        indexer_compress_ratio=4,
        eos_token_id=0,
        mtp_num_hidden_layers=0,
        rope_parameters={
            "type": "default",
            "mrope_section": [6, 6, 4],
            "rope_theta": 10_000_000,
            "partial_rotary_factor": 0.25,
        },
    )
    model = LanguageModel(
        cfg,
        config=ModelConfig(
            model_type="qwen4_moe", text_config=cfg, vision_config=None
        ),
    )
    model.set_dtype(mx.bfloat16)

    if mixed:
        def _pred(path: str, m: nn.Module) -> bool | dict:
            if not hasattr(m, "to_quantized"):
                return False
            if "shared_expert." in path:
                return {"group_size": 128, "bits": 8, "mode": "affine"}
            if "switch_mlp" in path:
                return {"group_size": 64, "bits": 6, "mode": "affine"}
            if path.endswith("self_attn.v_proj"):
                return {"group_size": 32, "bits": 4, "mode": "affine"}
            if any(
                k in path
                for k in (
                    "in_proj_qkv",
                    "in_proj_z",
                    "out_proj",
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "index_qk_proj",
                )
            ):
                return {"group_size": 64, "bits": 8, "mode": "affine"}
            return False

        nn.quantize(model, class_predicate=_pred)
    else:
        def _pred_uniform(path: str, m: nn.Module) -> bool | dict:
            if not hasattr(m, "to_quantized"):
                return False
            if any(
                k in path
                for k in (
                    "in_proj_qkv",
                    "in_proj_z",
                    "out_proj",
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "index_qk_proj",
                )
            ):
                return {"group_size": group_size, "bits": bits, "mode": "affine"}
            return False

        nn.quantize(model, class_predicate=_pred_uniform)

    mx.eval(model.parameters())
    model.eval()
    return model


class _FakeAneModel:
    def __init__(self, weight: mx.array, sequence_length: int) -> None:
        self.weight = weight
        self.sequence_length = sequence_length
        self.input_dim = int(weight.shape[1])
        self.output_dim = int(weight.shape[0])
        self.weight_bytes = int(weight.size)
        self.latched = False

    def has_latched_failure(self) -> bool:
        return self.latched


class _FakeBankBuilder:
    def __init__(self, sequence_length: int) -> None:
        self.sequence_length = sequence_length
        self.weights: list[mx.array] = []

    def add(self, weight: mx.array) -> None:
        self.weights.append(weight)

    def compile(
        self, ane_instance: int, start: int, stop: int
    ) -> list[_FakeAneModel]:
        del ane_instance
        return [
            _FakeAneModel(w, self.sequence_length)
            for w in self.weights[start:stop]
        ]


def _install_fake_ane(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    from omlx.custom_kernels.quant_matmul import ane as ane_fast

    counters = {"launches": 0, "consumes": 0}
    pending: dict[int, tuple[mx.array, _FakeAneModel, _FakeAneModel]] = {}

    def _launch(x, m0, m1, slot=0, profile_category=0):
        del profile_category
        counters["launches"] += 1
        assert int(x.shape[1]) == m0.sequence_length
        pending[slot] = (x, m0, m1)
        return mx.array([slot], dtype=mx.int32)

    def _consume(
        tok, m0, m1, slot=0, fuse_swiglu=False, profile_category=0, output_dtype=None
    ):
        del tok, fuse_swiglu, profile_category
        counters["consumes"] += 1
        x, pm0, pm1 = pending.pop(slot)
        assert pm0 is m0 and pm1 is m1
        x_f32 = x.astype(mx.float32)
        y0 = x_f32 @ m0.weight.T
        y1 = x_f32 @ m1.weight.T
        out = mx.concatenate([y0, y1], axis=-1)
        return out.astype(output_dtype or x.dtype)

    monkeypatch.setattr(ane_fast, "ane_available", lambda: True)
    monkeypatch.setattr(ane_fast, "ane_bank_compiler_available", lambda: True)
    monkeypatch.setattr(ane_fast, "ane_fw_events_available", lambda: True)
    monkeypatch.setattr(
        ane_fast, "ane_linear_bank_builder", lambda seq_len: _FakeBankBuilder(seq_len)
    )
    monkeypatch.setattr(ane_fast, "ane_dual_launch", _launch)
    monkeypatch.setattr(ane_fast, "ane_dual_consume", _consume)
    monkeypatch.setattr(
        ane_fast,
        "has_symbol",
        lambda name: name in ("ane_dual_launch", "ane_dual_consume", "ane_dual_only_t"),
    )
    monkeypatch.setattr(q35_ane, "_ane_bank_memory_headroom_ok", lambda: True)
    monkeypatch.setattr(q35_ane, "_pair_dual_models", lambda m0, m1: None)
    monkeypatch.setattr(q35_ane, "_warm_ane_models", lambda models: None)
    return counters


def test_qwen4_causal_pipeline_compile_parity_and_memory_shedding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    counters = _install_fake_ane(monkeypatch)
    model = _tiny_qwen4_model(mixed=True)
    seq_len = 1024

    # Reference GPU-only logits on an exact 2 * seq_len prompt.
    mx.random.seed(7)
    inputs = mx.random.randint(1, 250, (1, 2 * seq_len))
    gpu_cache = model.make_cache()
    ref_logits = model(inputs, cache=gpu_cache).logits
    mx.eval(ref_logits)

    compiled = q35_ane.enable_qwen35_ane_prefill(
        model,
        sequence_length=seq_len,
        dual_ane=True,
        causal_pipeline=True,
        gdn=True,
        gdn_fraction=0.5,
    )
    assert compiled == 4
    status = q35_ane.qwen35_ane_prefill_status(model)
    assert status["configured"] is True
    assert status["causal_pipeline"] is True
    assert status["mlp_layers"] == 0
    assert status["gdn_layers"] == 3
    assert status["qgate_layers"] == 1
    assert _ane_prefill_transient_bytes(model) > 0

    ane_cache = model.make_cache()
    ane_logits = model(inputs, cache=ane_cache).logits
    mx.eval(ane_logits)
    assert counters["launches"] == 8
    assert counters["consumes"] == 8
    assert model._omlx_ane_causal_pipeline_config.pairs == 1

    max_diff = float(
        mx.max(mx.abs(ref_logits.astype(mx.float32) - ane_logits.astype(mx.float32))).item()
    )
    assert max_diff < 5e-2

    # Release (memory shedding) frees all Qwen4 ANE programs and falls back to GPU.
    released, _ = q35_ane.release_qwen35_ane_prefill(model)
    assert released == 4
    assert _ane_prefill_transient_bytes(model) == 0
    shed_status = q35_ane.qwen35_ane_prefill_status(model)
    assert shed_status["shed"] is True
    assert shed_status["configured"] is False
    assert shed_status["causal_pipeline"] is False

    launches_before = counters["launches"]
    post_shed = model(inputs, cache=model.make_cache()).logits
    mx.eval(post_shed)
    assert counters["launches"] == launches_before
    assert mx.array_equal(post_shed, ref_logits).item()


def test_qwen4_causal_pipeline_skips_no_cache_and_row_exact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    counters = _install_fake_ane(monkeypatch)
    model = _tiny_qwen4_model(bits=4, group_size=64)
    seq_len = 1024
    mx.random.seed(11)
    inputs = mx.random.randint(1, 250, (1, 2 * seq_len))

    ref_nocache = model(inputs, cache=None).logits
    mx.eval(ref_nocache)

    assert (
        q35_ane.enable_qwen35_ane_prefill(
            model,
            sequence_length=seq_len,
            dual_ane=True,
            causal_pipeline=True,
        )
        == 4
    )

    # Forward without a cache must skip causal splitting and match GPU bit-for-bit.
    got_nocache = model(inputs, cache=None).logits
    mx.eval(got_nocache)
    assert counters["launches"] == 0
    assert model._omlx_ane_causal_pipeline_config.pairs == 0
    assert mx.array_equal(got_nocache, ref_nocache).item()

    # Armed row-exact verify must also skip ANE.
    set_verify_qmm_armed(True)
    try:
        _ = model(inputs, cache=model.make_cache()).logits
    finally:
        set_verify_qmm_armed(False)
    assert counters["launches"] == 0


def test_qwen4_causal_pipeline_tail_remainder_and_tail_padding_and_captures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    counters = _install_fake_ane(monkeypatch)
    # Dense QSA path (budget >= prompt) + gathered sparse path tested across sizes.
    model = _tiny_qwen4_model(bits=8, group_size=64, indexer_budget=256)
    seq_len = 1024
    mx.random.seed(19)
    inputs_rem = mx.random.randint(1, 250, (1, 2 * seq_len + 17))
    inputs_n_minus_1 = mx.random.randint(1, 250, (1, 2 * seq_len - 1))

    ref_rem_sink: list[mx.array] = []
    ref_rem = model.model(
        inputs_rem,
        cache=model.make_cache(),
        capture_layer_ids=[0, 2],
        hidden_sink=ref_rem_sink,
    )
    ref_mtp_sink: list[mx.array] = []
    ref_n1 = model.model(
        inputs_n_minus_1,
        cache=model.make_cache(),
        capture_layer_ids=[],
        hidden_sink=ref_mtp_sink,
    )
    mx.eval(ref_rem, *ref_rem_sink, ref_n1, *ref_mtp_sink)

    assert (
        q35_ane.enable_qwen35_ane_prefill(
            model,
            sequence_length=seq_len,
            tail_padding_min_tokens=512,
            dual_ane=True,
            causal_pipeline=True,
        )
        == 4
    )

    ane_rem_sink: list[mx.array] = []
    ane_rem = model.model(
        inputs_rem,
        cache=model.make_cache(),
        capture_layer_ids=[0, 2],
        hidden_sink=ane_rem_sink,
    )
    ane_mtp_sink: list[mx.array] = []
    ane_n1 = model.model(
        inputs_n_minus_1,
        cache=model.make_cache(),
        capture_layer_ids=[],
        hidden_sink=ane_mtp_sink,
    )
    mx.eval(ane_rem, *ane_rem_sink, ane_n1, *ane_mtp_sink)

    assert model._omlx_ane_causal_pipeline_config.pairs == 2
    assert counters["launches"] == 16
    assert len(ane_rem_sink) == 2
    assert ane_rem_sink[0].shape == ref_rem_sink[0].shape
    assert ane_rem_sink[1].shape == ref_rem_sink[1].shape
    assert len(ane_mtp_sink) == 1
    assert ane_mtp_sink[0].shape == ref_mtp_sink[0].shape
    assert (
        float(mx.max(mx.abs(ref_rem.astype(mx.float32) - ane_rem.astype(mx.float32))).item())
        < 5e-2
    )
    assert (
        float(mx.max(mx.abs(ref_n1.astype(mx.float32) - ane_n1.astype(mx.float32))).item())
        < 5e-2
    )


def test_qwen4_causal_pipeline_quantized_kv_cache_and_nax_allowed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from omlx.custom_kernels import nax as nax_mod

    _install_fake_ane(monkeypatch)
    monkeypatch.setattr(nax_mod, "is_nax_available", lambda: True)
    model = _tiny_qwen4_model(bits=4, group_size=64, indexer_budget=256)
    seq_len = 1024
    mx.random.seed(23)
    inputs = mx.random.randint(1, 250, (1, 2 * seq_len))

    def _make_qkv_cache():
        c = model.make_cache()
        c[3] = QSAQuantizedKVCache(group_size=64, bits=8)
        return c

    ref = model(inputs, cache=_make_qkv_cache()).logits
    mx.eval(ref)

    compiled = q35_ane.enable_qwen35_ane_prefill(
        model,
        sequence_length=seq_len,
        dual_ane=True,
        causal_pipeline=True,
    )
    assert compiled == 4
    got = model(inputs, cache=_make_qkv_cache()).logits
    mx.eval(got)
    assert model._omlx_ane_causal_pipeline_config.pairs == 1
    assert (
        float(mx.max(mx.abs(ref.astype(mx.float32) - got.astype(mx.float32))).item())
        < 5e-2
    )


def test_qwen4_tuner_selects_causal_pipeline_and_recommends_when_faster(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_ane(monkeypatch)
    model = _tiny_qwen4_model(bits=8, group_size=64)

    # 1. Calibration directly selects causal_pipeline=True for Qwen4.
    req = ANETuningRequest(
        model_id="qwen4-test",
        sequence_length=2048,
        repeats=1,
        backend="qwen",
        allow_causal_pipeline=True,
    )
    run = create_run(req)
    fake_engine = SimpleNamespace(_vlm_model=model, scheduler=None)
    choice = _calibrate_components_sync(run, fake_engine, ModelSettings())
    assert choice.causal_pipeline is True
    assert choice.gdn_enabled is True
    assert choice.gdn_fraction == 0.5

    # 2. Full run_tuning benchmarks causal pipeline with mlp_layers=0, gdn ops > 0.
    import omlx.admin.ane_tuning as tuning

    pipeline_cfg = q35_ane._AneCausalPipelineConfig(sequence_length=2048, variant=8)

    async def _fake_get_engine(model_id, force_lm=True, runtime_settings=None):
        del model_id, force_lm
        enabled = bool(getattr(runtime_settings, "qwen35_ane_prefill_enabled", False))
        causal = bool(
            getattr(runtime_settings, "qwen35_ane_prefill_causal_pipeline", False)
        )
        m = SimpleNamespace(
            _omlx_ane_mlp_prefill_count=0,
            _omlx_ane_gdn_prefill_count=30 if enabled else 0,
            _omlx_ane_causal_pipeline_config=pipeline_cfg if (enabled and causal) else None,
            modules=model.modules,
        )

        async def _stream_generate(**kwargs):
            del kwargs
            yield SimpleNamespace(text="ok")

        return SimpleNamespace(
            _vlm_model=m,
            _model=None,
            tokenizer=SimpleNamespace(),
            scheduler=None,
            stream_generate=_stream_generate,
        )

    async def _fake_run_single_test(**kwargs):
        trace_cfg = kwargs.get("ane_trace_config")
        if trace_cfg is None:
            return {"processing_tps": 1000.0}
        pipeline_cfg.pairs += 2
        return {
            "processing_tps": 1280.0,
            "ane_trace": {
                "profiling_available": True,
                "categories": {"mlp": {"operations": 0}, "gdn": {"operations": 160}},
            },
        }

    pool = SimpleNamespace(
        get_engine=AsyncMock(side_effect=_fake_get_engine),
        get_loaded_model_ids=lambda: ["qwen4-test"],
        _unload_engine=AsyncMock(),
        _settings_manager=SimpleNamespace(
            get_settings=lambda _mid: ModelSettings()
        ),
    )

    monkeypatch.setattr(tuning, "_generate_prompt", lambda *_a, **_k: "prompt")
    monkeypatch.setattr(tuning, "_run_single_test", _fake_run_single_test)
    monkeypatch.setattr(tuning, "_pin_speed_priority", lambda _p: None)
    monkeypatch.setattr(tuning, "_restore_speed_priority", lambda _p, _prev: None)
    # Verify non-Ultra Macs (M2 Max / M5 Air / M5 Max) still tune causal pipeline.
    monkeypatch.setattr(tuning.hardware, "get_chip_name", lambda: "Apple M5 Max")

    run2 = create_run(req)
    asyncio.run(run_tuning(run2, pool))
    assert run2.status == "completed", run2.error_message
    assert run2.recommendation is not None
    assert run2.recommendation["enabled"] is True
    assert run2.recommendation["dual_ane"] is True
    assert run2.recommendation["causal_pipeline"] is True
    assert run2.recommendation["processing_tps"] == 1280.0
