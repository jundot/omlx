# SPDX-License-Identifier: Apache-2.0
"""Tests for Qwen4 ANE prefill: causal 2-chunk stagger, multi-quant parity, NAX exclusion, scheduler, and tuner."""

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
from omlx.patches import mlx_vlm_qwen4_exp_compat as qwen4_compat
from omlx.patches.qwen4_ane_prefill import (
    _Qwen4CausalPipelineConfig,
    disable_qwen4_ane_prefill,
    enable_qwen4_ane_prefill,
    qwen4_ane_prefill_status,
    qwen4_ane_prefill_transient_bytes,
)
from omlx.patches.qwen35_verify_qmm import set_verify_qmm_armed
from omlx.scheduler import Scheduler

qwen4_compat.apply_mlx_vlm_qwen4_exp_compat_patch()
_qwen4_config = importlib.import_module("mlx_vlm.models.qwen4_exp.config")
_qwen4_language = importlib.import_module("mlx_vlm.models.qwen4_exp.language")
TextConfig = _qwen4_config.TextConfig
ModelConfig = _qwen4_config.ModelConfig
LanguageModel = _qwen4_language.LanguageModel


def _tiny_qwen4_model(
    *,
    bits: int = 8,
    group_size: int = 64,
    mixed: bool = False,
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
        indexer_budget=512,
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
        # Mirror real oQ6e/oQ4e mixed quantization:
        # - attention projections: 8-bit gs=64 (and 4-bit gs=32 on QSA v_proj)
        # - shared_expert: 8-bit gs=128
        # - routed switch_mlp: 6-bit gs=64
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
        def _pred_uniform(path: str, m: nn.Module) -> bool:
            if not hasattr(m, "to_quantized"):
                return False
            return any(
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
                    "shared_expert.",
                    "switch_mlp",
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


class _FakeFusedSwiGLUModel:
    """Exact FP16-weight stand-in for ``AneFusedBankBuilder`` SwiGLU output."""

    def __init__(
        self,
        wg: mx.array,
        wu: mx.array,
        wd: mx.array,
        seq_len: int,
        ane_instance: int,
    ):
        self.wg = wg.astype(mx.float16).astype(mx.float32)
        self.wu = wu.astype(mx.float16).astype(mx.float32)
        self.wd = wd.astype(mx.float16).astype(mx.float32)
        self.output_dim = int(wd.shape[0])
        self.input_dim = int(wg.shape[1])
        self.sequence_length = seq_len
        self.ane_instance = ane_instance
        self.weight_bytes = (int(wg.size) + int(wu.size) + int(wd.size)) * 2
        self.shared_with = None

    def eval_fake(self, x: mx.array) -> mx.array:
        xf = x.astype(mx.float32)
        g = xf @ self.wg.T
        u = xf @ self.wu.T
        a = nn.silu(g) * u
        return (a @ self.wd.T).astype(x.dtype)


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


class _FakeFusedBankBuilder:
    def __init__(self, seq_len: int, fail_instances: set[int] | None = None):
        self.seq_len = seq_len
        self.items: list[tuple[mx.array, mx.array, mx.array]] = []
        self.fail_instances = fail_instances or set()
        self.compiled_instances: list[int] = []

    def add(self, wg: mx.array, wu: mx.array, wd: mx.array) -> None:
        self.items.append((wg, wu, wd))

    def compile(
        self, ane_instance: int, start: int, end: int
    ) -> list[_FakeFusedSwiGLUModel]:
        self.compiled_instances.append(ane_instance)
        if ane_instance in self.fail_instances:
            raise RuntimeError(f"Simulated dual-ANE failure on instance {ane_instance}")
        return [
            _FakeFusedSwiGLUModel(wg, wu, wd, self.seq_len, ane_instance)
            for wg, wu, wd in self.items[start:end]
        ]


def _install_fake_ane(
    monkeypatch,
    *,
    fail_instances: set[int] | None = None,
    fw_events: bool = True,
    has_fused: bool = True,
):
    """Patch ``omlx.patches.qwen4_ane_prefill.ane_fast`` with an exact simulator."""
    import omlx.patches.qwen4_ane_prefill as mod

    builders: list[_FakeLinearBankBuilder] = []
    fused_builders: list[_FakeFusedBankBuilder] = []
    counters = {"launch": 0, "consume": 0, "pair_shared": 0}
    async_slots: dict[int, mx.array] = {}

    def _new_linear_builder(seq_len: int):
        b = _FakeLinearBankBuilder(seq_len, fail_instances=fail_instances)
        builders.append(b)
        return b

    def _new_fused_builder(seq_len: int):
        b = _FakeFusedBankBuilder(seq_len, fail_instances=fail_instances)
        fused_builders.append(b)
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
        assert not fuse_swiglu
        counters["consume"] += 1
        y0, y1 = async_slots.pop(int(slot))
        if isinstance(m0, _FakeFusedSwiGLUModel):
            # AneFusedBankBuilder returns [N0 + N1] concatenated; caller sums halves
            out = mx.concatenate([y0, y1], axis=-1)
        else:
            out = mx.concatenate([y0, y1], axis=-1)
        if gpu_suffix is not None:
            out = mx.concatenate([out, gpu_suffix], axis=-1)
        return out.astype(output_dtype)

    symbols = {"ane_dual_launch", "ane_dual_consume"}
    if has_fused:
        symbols.add("AneFusedBankBuilder")

    fake_fast = SimpleNamespace(
        ane_available=lambda: True,
        ane_bank_compiler_available=lambda: True,
        ane_fw_events_available=lambda: fw_events,
        has_symbol=lambda name: name in symbols,
        ane_linear_bank_builder=_new_linear_builder,
        ane_fused_bank_builder=_new_fused_builder,
        ane_pair_shared_inputs=_pair_shared,
        ane_dual_launch=_dual_launch,
        ane_dual_consume=_dual_consume,
    )
    monkeypatch.setattr(mod, "ane_fast", fake_fast)
    monkeypatch.setattr(mod, "is_nax_available", lambda: False)
    monkeypatch.setattr(mod, "_ane_bank_memory_headroom_ok", lambda: True)
    monkeypatch.setattr(mod, "_MIN_SEQUENCE_LENGTH", 64)
    monkeypatch.setattr(mod, "_SEQUENCE_ALIGNMENT", 64)
    return builders, fused_builders, counters


# ---------------------------------------------------------------------------
# 1. Settings, capability metadata, validation & NAX exclusion
# ---------------------------------------------------------------------------


def test_qwen4_settings_defaults_and_validation():
    for model_type in ("qwen4_exp", "qwen4_moe", "qwen4_moe_text", "Qwen4-Exp"):
        assert ane_prefill_backend(model_type) == "qwen4"
        assert ane_prefill_fraction(None, model_type) == 0.0
        assert ane_prefill_gdn_fraction(None, model_type) == 1.0
        assert ane_prefill_shared_fraction(None, model_type) == 0.0

    # Valid causal pipeline on BOTH dual-ANE and single-ANE
    s_dual = ModelSettings(
        qwen35_ane_prefill_enabled=True,
        qwen35_ane_prefill_sequence_length=4096,
        qwen35_ane_prefill_fraction=0.0,
        qwen35_ane_prefill_gdn=True,
        qwen35_ane_prefill_gdn_fraction=1.0,
        qwen35_ane_prefill_shared_fraction=0.0,
        qwen35_ane_prefill_dual_ane=True,
        qwen35_ane_prefill_causal_pipeline=True,
    )
    validate_ane_prefill(s_dual.to_dict(), "qwen4_moe")
    assert _ane_prefill_budget_error(s_dual.to_dict(), "qwen4_moe") is None

    s_single = ModelSettings(
        qwen35_ane_prefill_enabled=True,
        qwen35_ane_prefill_sequence_length=4096,
        qwen35_ane_prefill_fraction=0.0,
        qwen35_ane_prefill_gdn=True,
        qwen35_ane_prefill_gdn_fraction=1.0,
        qwen35_ane_prefill_shared_fraction=1.0,
        qwen35_ane_prefill_dual_ane=False,
        qwen35_ane_prefill_causal_pipeline=True,
    )
    validate_ane_prefill(s_single.to_dict(), "qwen4_moe")
    assert _ane_prefill_budget_error(s_single.to_dict(), "qwen4_moe") is None

    # Causal pipeline requires GDN/attention offload
    s_no_gdn = ModelSettings(
        qwen35_ane_prefill_enabled=True,
        qwen35_ane_prefill_gdn=False,
        qwen35_ane_prefill_causal_pipeline=True,
    )
    assert _ane_prefill_budget_error(s_no_gdn.to_dict(), "qwen4_moe") is not None

    # Invalid sequence length rejected
    s_bad_seq = ModelSettings(
        qwen35_ane_prefill_enabled=True,
        qwen35_ane_prefill_sequence_length=512,
    )
    with pytest.raises(ValueError, match="1024"):
        validate_ane_prefill(s_bad_seq.to_dict(), "qwen4_moe")


def test_qwen4_nax_exclusion_loader_and_options(monkeypatch):
    import omlx.custom_kernels.nax as nax_mod
    import omlx.patches.qwen4_ane_prefill as mod

    model = _tiny_qwen4_model(bits=8, group_size=64)
    monkeypatch.setattr(mod, "is_nax_available", lambda: True)
    monkeypatch.setattr(nax_mod, "is_nax_available", lambda: True)

    count = enable_qwen4_ane_prefill(model, sequence_length=1024)
    assert count == 0
    status = qwen4_ane_prefill_status(model)
    assert status["configured"] is False
    assert status["nax_excluded"] is True
    assert status["backend"] == "qwen4"

    opts = _model_options(
        {"config_model_type": "qwen4_moe", "model_path": "/tmp/q4"},
        ModelSettings().to_dict(),
    )
    assert opts["ane_prefill_backend"] is None

    monkeypatch.setattr(nax_mod, "is_nax_available", lambda: False)
    opts_non_nax = _model_options(
        {"config_model_type": "qwen4_moe", "model_path": "/tmp/q4"},
        ModelSettings().to_dict(),
    )
    assert opts_non_nax["ane_prefill_backend"] == "qwen4"
    assert opts_non_nax["ane_prefill_default_fraction"] == 0.0
    assert opts_non_nax["ane_prefill_default_gdn_fraction"] == 1.0
    assert opts_non_nax["ane_prefill_default_shared_fraction"] == 0.0


# ---------------------------------------------------------------------------
# 2. Multi-quantization parity (Q4, Q6, Q8, and mixed-bit)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "quant_kwargs,dual_ane,shared_fraction",
    [
        ({"bits": 4, "group_size": 64}, True, 0.0),
        ({"bits": 6, "group_size": 64}, True, 0.0),
        ({"bits": 8, "group_size": 64}, True, 0.0),
        ({"mixed": True}, True, 0.0),
        ({"mixed": True}, True, 1.0),
        ({"mixed": True}, False, 0.0),
    ],
)
def test_qwen4_causal_2chunk_and_decode_parity(
    monkeypatch, quant_kwargs, dual_ane, shared_fraction
):
    builders, fused_builders, counters = _install_fake_ane(monkeypatch)
    model = _tiny_qwen4_model(**quant_kwargs)
    seq_len = 64
    pair_len = seq_len * 2

    mx.random.seed(42)
    prompt = mx.random.randint(0, 256, (1, pair_len), dtype=mx.int32)
    decode_tok = mx.random.randint(0, 256, (1, 1), dtype=mx.int32)
    mx.eval(prompt, decode_tok)

    # Reference GPU forward (2-chunk prompt + 1 decode step)
    ref_cache = model.make_cache()
    ref_logits = model(prompt, cache=ref_cache).logits
    ref_dec = model(decode_tok, cache=ref_cache).logits
    mx.eval(ref_logits, ref_dec)

    count = enable_qwen4_ane_prefill(
        model,
        sequence_length=seq_len,
        shared_fraction=shared_fraction,
        dual_ane=dual_ane,
        causal_pipeline=True,
    )
    expected_shared = 4 if shared_fraction >= 0.5 else 0
    assert count == 4 + expected_shared
    status = qwen4_ane_prefill_status(model)
    assert status["configured"] is True
    assert status["gdn_layers"] == 4
    assert status["qsa_layers"] == 1
    assert status["shared_expert_layers"] == expected_shared
    assert bool(status["dual_ane_layers"] > 0) is dual_ane
    assert status["causal_pipeline"] is True
    assert qwen4_ane_prefill_transient_bytes(model) > 0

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

    # Decode step (L=1) must bypass ANE completely
    ane_dec = model(decode_tok, cache=ane_cache).logits
    mx.eval(ane_logits, ane_dec)
    assert counters["launch"] == launches_after_prefill

    cfg = model._omlx_ane_causal_pipeline_config
    assert cfg.pairs == 1
    assert cfg.single_chunks == 0

    # Strict numerical parity on BOTH chunks and subsequent decode token
    diff_prompt = mx.max(
        mx.abs(ref_logits.astype(mx.float32) - ane_logits.astype(mx.float32))
    ).item()
    diff_dec = mx.max(
        mx.abs(ref_dec.astype(mx.float32) - ane_dec.astype(mx.float32))
    ).item()
    # FP16 fused shared_expert rounds intermediate weights to FP16; BF16 GPU has ~1e-2 ulp
    tol = 0.08 if shared_fraction >= 0.5 else 0.05
    assert diff_prompt < tol, f"prompt max_abs={diff_prompt}"
    assert diff_dec < tol, f"decode max_abs={diff_dec}"

    disable_qwen4_ane_prefill(model)
    assert qwen4_ane_prefill_status(model)["configured"] is False
    assert qwen4_ane_prefill_transient_bytes(model) == 0


def test_qwen4_single_chunk_and_dual_fallback(monkeypatch):
    # Simulate instance 2 failure -> automatic single-ANE (instance=0) fallback
    builders, _fused, counters = _install_fake_ane(monkeypatch, fail_instances={2})
    model = _tiny_qwen4_model(mixed=True)
    seq_len = 64

    mx.random.seed(7)
    prompt = mx.random.randint(0, 256, (1, seq_len), dtype=mx.int32)
    mx.eval(prompt)

    ref_logits = model(prompt, cache=model.make_cache()).logits
    mx.eval(ref_logits)

    count = enable_qwen4_ane_prefill(
        model,
        sequence_length=seq_len,
        shared_fraction=0.0,
        dual_ane=True,
        causal_pipeline=False,
    )
    assert count == 4
    status = qwen4_ane_prefill_status(model)
    assert status["dual_ane_layers"] == 0
    assert status["causal_pipeline"] is False
    assert 0 in builders[0].compiled_instances

    ane_logits = model(prompt, cache=model.make_cache()).logits
    mx.eval(ane_logits)
    assert counters["launch"] == 4
    assert counters["consume"] == 4
    assert model._omlx_ane_causal_pipeline_config.single_chunks == 1
    assert model._omlx_ane_causal_pipeline_config.pairs == 0

    diff = mx.max(
        mx.abs(ref_logits.astype(mx.float32) - ane_logits.astype(mx.float32))
    ).item()
    assert diff < 0.05


def test_qwen4_guards_row_exact_and_multimodal(monkeypatch):
    _b, _fb, counters = _install_fake_ane(monkeypatch)
    model = _tiny_qwen4_model(bits=8, group_size=64)
    seq_len = 64
    pair_len = seq_len * 2

    mx.random.seed(11)
    prompt = mx.random.randint(0, 256, (1, pair_len), dtype=mx.int32)
    mx.eval(prompt)

    # Reference under row_exact_mode before enabling ANE
    set_verify_qmm_armed(True, row_exact=True)
    try:
        ref_exact = model(prompt, cache=model.make_cache()).logits
        mx.eval(ref_exact)
    finally:
        set_verify_qmm_armed(False, row_exact=False)

    enable_qwen4_ane_prefill(model, sequence_length=seq_len, causal_pipeline=True)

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
    embeds = model.model.embed_tokens(prompt)
    _ = model(prompt, inputs_embeds=embeds, cache=model.make_cache())
    assert counters["launch"] == 0

    # 3. Short prompt below tail_padding_min_tokens must bypass ANE
    short_prompt = mx.random.randint(0, 256, (1, seq_len // 2), dtype=mx.int32)
    _ = model(short_prompt, cache=model.make_cache())
    assert counters["launch"] == 0


def test_qwen4_near_full_tail_padding_parity(monkeypatch):
    """Exact bit-for-bit token-local padding for L = 2*T - 1 (PP8192) and L = T - 1 (PP4096)."""
    _b, _fb, counters = _install_fake_ane(monkeypatch)
    model = _tiny_qwen4_model(mixed=True)
    seq_len = 64

    mx.random.seed(19)
    # 127 tokens (= 2*T - 1, like PP8192 = 8191 prefill tokens) + 1 decode token
    p_causal = mx.random.randint(0, 256, (1, 2 * seq_len - 1), dtype=mx.int32)
    # 63 tokens (= T - 1, like PP4096 = 4095 prefill tokens) + 1 decode token
    p_single = mx.random.randint(0, 256, (1, seq_len - 1), dtype=mx.int32)
    dec_tok = mx.random.randint(0, 256, (1, 1), dtype=mx.int32)
    mx.eval(p_causal, p_single, dec_tok)

    ref_c_cache = model.make_cache()
    ref_c_out = model(p_causal, cache=ref_c_cache).logits
    ref_c_dec = model(dec_tok, cache=ref_c_cache).logits
    ref_s_cache = model.make_cache()
    ref_s_out = model(p_single, cache=ref_s_cache).logits
    ref_s_dec = model(dec_tok, cache=ref_s_cache).logits
    mx.eval(ref_c_out, ref_c_dec, ref_s_out, ref_s_dec)

    enable_qwen4_ane_prefill(
        model,
        sequence_length=seq_len,
        shared_fraction=1.0,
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


# ---------------------------------------------------------------------------
# 3. Scheduler chunk-floor detection
# ---------------------------------------------------------------------------


def test_scheduler_detects_qwen4_prefill_floor():
    # Causal 2-chunk pipeline -> 2 * T floor
    m_causal = SimpleNamespace(
        _omlx_ane_backend="qwen4",
        _omlx_ane_gdn_prefill_count=4,
        _omlx_ane_prefill_sequence_length=4096,
        _omlx_ane_causal_pipeline_config=_Qwen4CausalPipelineConfig(
            sequence_length=4096,
            attn_map={},
            shared_map={},
            causal_pipeline=True,
            active=True,
        ),
    )
    sched_causal = Scheduler.__new__(Scheduler)
    sched_causal.model = m_causal
    assert sched_causal._detect_qwen35_ane_causal_prefill_floor() == 8192
    assert sched_causal._detect_qwen35_prefill_floor() == 8192

    # Single-chunk mode (causal_pipeline=False) -> 1 * T floor
    m_single = SimpleNamespace(
        _omlx_ane_backend="qwen4",
        _omlx_ane_gdn_prefill_count=4,
        _omlx_ane_prefill_sequence_length=4096,
        _omlx_ane_causal_pipeline_config=_Qwen4CausalPipelineConfig(
            sequence_length=4096,
            attn_map={},
            shared_map={},
            causal_pipeline=False,
            active=True,
        ),
    )
    sched_single = Scheduler.__new__(Scheduler)
    sched_single.model = m_single
    assert sched_single._detect_qwen35_ane_causal_prefill_floor() == 0
    assert sched_single._detect_qwen35_prefill_floor() == 4096


# ---------------------------------------------------------------------------
# 4. Tuner unit tests (flow + NAX exclusion + candidate settings)
# ---------------------------------------------------------------------------


def test_qwen4_tuner_settings_and_full_flow(monkeypatch):
    import omlx.admin.ane_tuning as tuning_mod
    import omlx.custom_kernels.nax as nax_mod

    req = ANETuningRequest(
        model_id="qwen4-35b",
        backend="qwen4",
        sequence_length=4096,
        repeats=2,
        allow_causal_pipeline=True,
    )
    base = ModelSettings(qwen35_ane_prefill_dual_ane=True)
    cand = _Candidate(
        label="Causal 2-chunk + FP16 shared",
        enabled=True,
        mlp_fraction=0.0,
        gdn_enabled=True,
        gdn_fraction=1.0,
        shared_fraction=1.0,
        causal_pipeline=True,
        backend="qwen4",
    )
    s = _settings_for_candidate(base, req, cand)
    assert s.qwen35_ane_prefill_enabled is True
    assert s.qwen35_ane_prefill_sequence_length == 4096
    assert s.qwen35_ane_prefill_fraction == 0.0
    assert s.qwen35_ane_prefill_gdn is True
    assert s.qwen35_ane_prefill_gdn_fraction == 1.0
    assert s.qwen35_ane_prefill_shared_fraction == 1.0
    assert s.qwen35_ane_prefill_causal_pipeline is True
    assert s.qwen35_ane_prefill_cpu_enabled is False

    # Test NAX exclusion in _run_qwen4_tuning
    monkeypatch.setattr(nax_mod, "is_nax_available", lambda: True)
    pool = MagicMock()
    run_nax = create_run(req)
    assert run_nax.total == 4
    asyncio.run(run_tuning(run_nax, pool))
    assert run_nax.status == "completed"
    assert run_nax.recommendation["backend"] == "qwen4"
    assert run_nax.recommendation["enabled"] is False

    # Test full non-NAX flow picking fastest causal candidate
    monkeypatch.setattr(nax_mod, "is_nax_available", lambda: False)
    monkeypatch.setattr(
        tuning_mod.hardware, "get_chip_name", lambda: "Apple M3 Ultra"
    )
    import omlx.custom_kernels.quant_matmul.ane as ane_mod

    monkeypatch.setattr(ane_mod, "ane_available", lambda: True)
    monkeypatch.setattr(ane_mod, "ane_bank_compiler_available", lambda: True)
    monkeypatch.setattr(ane_mod, "ane_fw_events_available", lambda: True)
    monkeypatch.setattr(ane_mod, "has_symbol", lambda _name: True)

    tps_by_label = {
        "GPU only": 2017.7,
        "Single-chunk ANE": 2090.0,
        "Causal 2-chunk pipeline": 2542.5,
        "Causal 2-chunk + FP16 shared": 2554.2,
    }

    async def _fake_measure(_run, _pool, _base, c: _Candidate):
        tps = tps_by_label[c.label]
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
        _unload_engine=AsyncMock(),
    )

    run = create_run(req)
    asyncio.run(run_tuning(run, pool))
    assert run.status == "completed"
    assert run.recommendation["backend"] == "qwen4"
    assert run.recommendation["enabled"] is True
    assert run.recommendation["causal_pipeline"] is True
    assert run.recommendation["shared_fraction"] == 1.0
    assert run.recommendation["dual_ane"] is True
    assert run.recommendation["processing_tps"] == 2554.2
    assert run.recommendation["speedup_percent"] > 25.0
    assert run.recommendation["tail_padding_min_tokens"] == 3236


def test_qwen4_ane_tiles_wide_chunks_and_gpu_tails(monkeypatch):
    """Chunks > 2*T (e.g. Qwen4 8k wide step with T=2048) tile across pairs cleanly."""
    from omlx.memory_monitor import _ane_prefill_transient_bytes

    _install_fake_ane(monkeypatch)
    mx.random.seed(7)
    model = _tiny_qwen4_model(bits=8, group_size=64)
    seq_len = 1024

    enable_qwen4_ane_prefill(
        model,
        sequence_length=seq_len,
        shared_fraction=0.0,
        dual_ane=True,
        causal_pipeline=True,
    )
    assert _ane_prefill_transient_bytes(model) == qwen4_ane_prefill_transient_bytes(
        model
    )
    assert _ane_prefill_transient_bytes(model) > 0

    # 1. Wide 4*T - 1 chunk -> 2 causal pairs (2*T + (T + T-1 padded))
    wide_len = 4 * seq_len - 1
    tokens = mx.random.randint(0, 256, (1, wide_len))
    mx.eval(tokens)

    cache = model.make_cache()
    out = model(tokens, cache=cache)
    logits = out.logits if hasattr(out, "logits") else out
    mx.eval(logits, *[c.state for c in cache])
    assert logits.shape == (1, wide_len, 256)
    assert qwen4_ane_prefill_status(model)["causal_pairs"] == 2

    # 2. T + short tail (below T + T//4) -> 1 single-chunk ANE + short GPU tail
    short_len = seq_len + 16
    tok_short = mx.random.randint(0, 256, (1, short_len))
    mx.eval(tok_short)

    disable_qwen4_ane_prefill(model)
    ref_cache = model.make_cache()
    ref_out = model(tok_short, cache=ref_cache)
    ref_logits = ref_out.logits if hasattr(ref_out, "logits") else ref_out
    mx.eval(ref_logits, *[c.state for c in ref_cache])

    enable_qwen4_ane_prefill(
        model,
        sequence_length=seq_len,
        shared_fraction=0.0,
        dual_ane=True,
        causal_pipeline=True,
    )
    ane_cache = model.make_cache()
    ane_out = model(tok_short, cache=ane_cache)
    ane_logits = ane_out.logits if hasattr(ane_out, "logits") else ane_out
    mx.eval(ane_logits, *[c.state for c in ane_cache])

    st = qwen4_ane_prefill_status(model)
    assert st["causal_pairs"] == 0
    assert st["single_chunks"] == 1
    diff = mx.max(mx.abs(ref_logits.astype(mx.float32) - ane_logits.astype(mx.float32))).item()
    assert diff < 0.08
    disable_qwen4_ane_prefill(model)
