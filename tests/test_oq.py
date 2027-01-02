# SPDX-License-Identifier: Apache-2.0
"""Tests for oQ (oMLX Universal Dynamic Quantization)."""

import gc
import importlib.util
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from safetensors.numpy import save_file as np_save
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

try:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx_lm.utils as mlx_lm_utils
    import mlx_vlm.utils as mlx_vlm_utils
    from mlx.utils import tree_flatten
    from mlx_lm import kernels as mlx_lm_kernels
    from mlx_lm.models.kimi_k3 import ResidualBlocks
    from mlx_vlm.models import kolibri1
    from mlx_vlm.models.embedding_gemma2 import Model as EmbeddingGemma2
    from mlx_vlm.models.embedding_gemma2 import ModelConfig as EmbeddingGemma2Config

    from omlx import oq_sensitivity
    from omlx.patches import m5_gather_qmm, m5_gather_qmm_nax
    from omlx.patches.deepseek_v4 import apply_deepseek_v4_patch
    from omlx.patches.flint_decode import apply_flint_decode_patch
    from omlx.oqh import loading as oqh_loading
    from omlx.oqh.trellis import TrellisExperts
    from omlx.patches import mlx_vlm_qwen4_exp_compat
    from omlx.patches.bailing_moe_v3_vl import model as ling_vl
    from omlx.patches.inkling2 import kernels as inkling2_kernels
    from omlx.patches.inkling2.model import ExpertProj
    from omlx.patches.inkling2.vision import VisionArgs, VisionTower
    from omlx.patches.mlx_lm_mtp import apply_mlx_lm_mtp_patch, set_mtp_active
    from omlx.patches.moe_expert_offload import apply_moe_expert_offload
    from omlx.patches.moe_offload_compat import moe_offload_compatibility
    from omlx.utils import fast_attention, nax_attention
    from omlx.utils.model_loading import maybe_apply_pre_load_patches
    from tests.test_bailing_hybrid_patch import (
        _checkpoint_weights as _ling_checkpoint_weights,
    )
    from tests.test_bailing_moe_v3_vl import _config as _ling32_config
    from tests.test_bailing_moe_v3_vl import (
        _write_fp8_checkpoint as _ling32_write_fp8_checkpoint,
    )
    from omlx.patches.mlx_vlm_minimax_m3_compat import (
        apply_mlx_vlm_minimax_m3_compat_patch,
    )
    from tests.test_mlx_vlm_minimax_m3_compat import _tiny_text_config
    from tests.test_mlx_vlm_muse_glimmer_compat import _spark_oq_source

    HAS_MLX = True
except ImportError:
    HAS_MLX = False

import omlx.oq as oq
from omlx.custom_kernels.oqh import fast
from omlx.model_discovery import discover_models
from omlx.oq import (
    _LEVEL_BITS,
    _LEVEL_EXPERT_DOWN_BOOST,
    _MAX_MODEL_RAM_FRACTION,
    _OQ_BPW_TARGETS,
    _PROXY_QUANT_BITS,
    _PROXY_QUANT_GROUP_SIZE,
    _ROUTED_LAYER_BOOST_LEVELS,
    OQ_LEVELS,
    OQImatrixCollector,
    OQImatrixEntry,
    _affine_minmax_params,
    _affine_perturb_group_size,
    _bpw_targets_for_level,
    _build_model_sanitizer,
    _build_proxy_for_sensitivity,
    _build_quant_plan,
    _build_streaming_proxy_for_sensitivity,
    _calibration_memory_budget,
    _checkpoint_storage_bytes,
    _collect_imatrix_from_model,
    _commit_layer_forward_aux,
    _configure_minimax_shared_expert_layout,
    _config_expects_moe_expert_counts,
    _discover_sanitize_plan,
    _DiscoveredPlan,
    _extract_layer_index,
    _find_model_layers,
    _format_size,
    _forward_layer,
    _forward_layer_result,
    _get_predicate_bits,
    _imatrix_expert_coverage_stats,
    _imatrix_expert_coverage_sufficient,
    _imatrix_requires_expert_counts,
    _ImatrixCaptureWrapper,
    _is_audio_tensor,
    _is_moe_router,
    _LazyTensorIndex,
    _mandatory_head_bits,
    _load_builtin_calibration,
    _measure_sensitivity,
    _measure_sensitivity_from_model,
    _measure_sensitivity_from_quantized_model,
    _normalize_quant_path,
    _normalize_sensitivity_map_override,
    _oqe_calibration_batch_plan,
    _prepare_layer_inputs,
    _progress_total_bytes,
    _quantize_chunked,
    _sensitivity_lm_config_override,
    _should_quantize_tensor,
    _source_imatrix_signature,
    _source_has_nextn_tensors,
    _source_weight_files,
    _TrackedTensor,
    _validate_oq_dtype_for_model,
    _uses_minimax_mxfp8_scale_inv_source,
    _OQGramCollector,
    _OQRefineWriter,
    _refine_affine_codes,
    _shrunk_gram,
    _unpack_affine_codes,
    _weighted_lsq_refit,
    _weighted_lsq_refit_metal,
    estimate_bpw_and_size,
    estimate_memory,
    make_predicate,
    quantize_oq_streaming,
    resolve_output_name,
    universal_quant_predicate,
    validate_quantizable,
)
from omlx.oqh import targets
from omlx.utils import model_loading

# =============================================================================
# Test universal_quant_predicate
# =============================================================================


class TestUniversalQuantPredicate:
    """Test the universal quantization predicate with various tensor paths."""

    @pytest.fixture
    def dense_config(self):
        return {"num_hidden_layers": 32, "hidden_size": 4096}

    @pytest.fixture
    def moe_config(self):
        return {
            "num_hidden_layers": 48,
            "num_local_experts": 256,
            "hidden_size": 3072,
        }

    @pytest.fixture
    def large_moe_config(self):
        return {
            "num_hidden_layers": 48,
            "num_local_experts": 512,
            "hidden_size": 4096,
        }

    @pytest.fixture
    def module(self):
        return MagicMock(spec=[])

    # Stage 0: Non-quantization (should return False)

    def test_moe_router_fp16(self, moe_config, module):
        result = universal_quant_predicate(
            "model.layers.0.mlp.gate", module, moe_config
        )
        assert (
            result is False
        )  # MoE router gates kept fp16 (some models lack to_quantized)

    def test_shared_expert_gate_8bit(self, moe_config, module):
        result = universal_quant_predicate(
            "model.layers.0.shared_expert_gate", module, moe_config
        )
        assert isinstance(result, dict) and result["bits"] == 8

    def test_shared_expert_weights_are_8bit(self, moe_config, module):
        result = universal_quant_predicate(
            "model.layers.0.block_sparse_moe.shared_experts.down_proj",
            module,
            {**moe_config, "num_local_experts": 128},
        )
        assert result == {"bits": 8, "group_size": 64, "mode": "affine"}

    def test_shared_expert_floor_survives_budget_plan(self, moe_config, module):
        result = universal_quant_predicate(
            "model.layers.0.block_sparse_moe.shared_experts.down_proj",
            module,
            {
                **moe_config,
                "num_local_experts": 128,
                "_oq_use_budget_plan": True,
            },
        )
        assert result == {"bits": 8, "group_size": 64, "mode": "affine"}

    def test_non_quantizable_module_skipped(self, dense_config, module):
        cfg = {
            **dense_config,
            "_oq_non_quantizable": {
                "language_model.model.per_layer_model_projection",
            },
        }
        assert (
            universal_quant_predicate(
                "language_model.model.per_layer_model_projection.weight", module, cfg
            )
            is False
        )

    def test_non_quantizable_set_does_not_affect_other_paths(
        self, dense_config, module
    ):
        cfg = {
            **dense_config,
            "_oq_non_quantizable": {
                "language_model.model.per_layer_model_projection",
            },
        }
        result = universal_quant_predicate(
            "language_model.model.layers.0.per_layer_input_gate.weight", module, cfg
        )
        assert result is not False

    def test_empty_non_quantizable_set_is_noop(self, dense_config, module):
        cfg = {**dense_config, "_oq_non_quantizable": set()}
        result = universal_quant_predicate(
            "model.layers.0.self_attn.q_proj.weight", module, cfg
        )
        assert result is not False

    def test_vision_encoder_not_quantized(self, dense_config, module):
        assert (
            universal_quant_predicate(
                "visual.encoder.layers.0.self_attn.q_proj", module, dense_config
            )
            is False
        )

    def test_patch_embed_not_quantized(self, dense_config, module):
        assert (
            universal_quant_predicate("model.patch_embed.proj", module, dense_config)
            is False
        )

    def test_minimax_patch_merger_not_quantized(self, dense_config, module):
        # MiniMax M3 projects merged image patches into the text space with
        # patch_merge_mlp, after multi_modal_projector: part of the vision path.
        for path in ("patch_merge_mlp.linear_1", "patch_merge_mlp.linear_2"):
            assert universal_quant_predicate(path, module, dense_config) is False

    def test_ssm_alpha_not_quantized(self, dense_config, module):
        assert (
            universal_quant_predicate("model.layers.0.ssm_alpha", module, dense_config)
            is False
        )

    def test_ssm_beta_not_quantized(self, dense_config, module):
        assert (
            universal_quant_predicate("model.layers.0.ssm_beta", module, dense_config)
            is False
        )

    def test_a_log_not_quantized(self, dense_config, module):
        assert (
            universal_quant_predicate("model.layers.0.a_log", module, dense_config)
            is False
        )

    def test_mamba_d_not_quantized(self, dense_config, module):
        assert (
            universal_quant_predicate("model.layers.0.mixer.D", module, dense_config)
            is False
        )

    def test_time_decay_not_quantized(self, dense_config, module):
        assert (
            universal_quant_predicate("model.layers.0.time_decay", module, dense_config)
            is False
        )

    # Qwen3_5 hybrid (GatedDeltaNet) — issue #913 regression guards.
    # Real weight names use capital `A_log`, so the skip check must be case-insensitive.

    def test_qwen35_A_log_not_quantized(self, dense_config, module):
        path = "model.language_model.layers.0.linear_attn.A_log"
        assert universal_quant_predicate(path, module, dense_config) is False

    def test_qwen35_dt_bias_not_quantized(self, dense_config, module):
        path = "model.language_model.layers.0.linear_attn.dt_bias"
        assert universal_quant_predicate(path, module, dense_config) is False

    def test_qwen35_linear_attn_conv1d_8bit(self, dense_config, module):
        path = "model.language_model.layers.0.linear_attn.conv1d.weight"
        result = universal_quant_predicate(path, module, dense_config)
        assert isinstance(result, dict)
        assert result["bits"] == 8

    def test_qwen35_linear_attn_out_proj_5bit(self, dense_config, module):
        path = "model.language_model.layers.0.linear_attn.out_proj.weight"
        result = universal_quant_predicate(path, module, dense_config)
        assert isinstance(result, dict)
        assert result["bits"] == 5

    def test_qwen35_linear_attn_out_proj_keeps_planned_boost(
        self, dense_config, module
    ):
        # The budget plan pays for the boost, so the writer must not drop it to 5.
        path = "model.language_model.layers.0.linear_attn.out_proj"
        boost = {"bits": 8, "group_size": 64, "mode": "affine"}
        config = {
            **dense_config,
            "_oq_use_budget_plan": True,
            "_oq_boost_map": {path: boost},
        }
        assert universal_quant_predicate(f"{path}.weight", module, config) == boost

    _QWEN4_HC = "language_model.model.layers.3.attn_hyper_connection"

    @staticmethod
    def _qwen4_config(**extra):
        return {
            "model_type": "qwen4_moe",
            "text_config": {"model_type": "qwen4_moe_text", "num_experts": 256},
            **extra,
        }

    @pytest.mark.parametrize("oq_level", [3.5, 8])
    @pytest.mark.parametrize("bank", ["input_mix_weight_down", "block_inject_weight"])
    def test_qwen4_hyper_connection_pinned_over_planned_boost(
        self, module, oq_level, bank
    ):
        path = f"{self._QWEN4_HC}.{bank}"
        config = self._qwen4_config(
            _oq_use_budget_plan=True,
            _oq_boost_map={path: {"bits": 5, "group_size": 128, "mode": "affine"}},
        )
        assert universal_quant_predicate(path, module, config, oq_level) == {
            "bits": 8,
            "group_size": 64,
            "mode": "affine",
        }

    def test_qwen4_hyper_connection_spec_fits_fused_projection(self):
        mlx_vlm_qwen4_exp_compat.apply_mlx_vlm_qwen4_exp_compat_patch()
        hc_projection = importlib.import_module(
            "mlx_vlm.models.qwen4_exp.hc_projection"
        )
        config = self._qwen4_config()
        banks = {"input_mix_weight_down": 320, "block_inject_weight": 4}
        quantized = {}
        for bank, rows in banks.items():
            layer = nn.Linear(512, rows, bias=False)
            layer.set_dtype(mx.bfloat16)
            spec = universal_quant_predicate(
                f"{self._QWEN4_HC}.{bank}", layer, config, 3.5
            )
            quantized[bank] = nn.QuantizedLinear.from_linear(
                layer, spec["group_size"], spec["bits"], mode=spec["mode"]
            )
        assert hc_projection.compatible_projections(
            quantized["input_mix_weight_down"], quantized["block_inject_weight"]
        )

    def test_qwen35_linear_attn_in_proj_qkv_quantized(self, dense_config, module):
        # Regression guard: existing behavior should still return a quant dict/True, not skip.
        path = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"
        result = universal_quant_predicate(path, module, dense_config)
        assert result is not False

    # Stage 1: High-precision protection

    def test_ssm_output_8bit(self, dense_config, module):
        result = universal_quant_predicate(
            "model.layers.0.ssm_output", module, dense_config
        )
        assert isinstance(result, dict)
        assert result["bits"] == 8

    def test_lm_head_6bit(self, dense_config, module):
        result = universal_quant_predicate("lm_head", module, dense_config)
        assert isinstance(result, dict)
        assert result["bits"] == 6

    def test_mla_kv_b_proj_6bit(self, dense_config, module):
        result = universal_quant_predicate(
            "model.layers.0.self_attn.kv_b_proj", module, dense_config
        )
        assert isinstance(result, dict)
        assert result["bits"] == 6

    @pytest.mark.parametrize(
        "path",
        [
            "model.layers.0.self_attn.indexer.wq_b",
            "model.layers.0.self_attn.indexer.wk.weight",
            "model.layers.0.self_attn.indexer.weights_proj",
            "mtp.0.block.self_attn.indexer.wq_b.weight",
            "mtp.0.block.self_attn.indexer.wk",
            "mtp.0.block.self_attn.indexer.weights_proj.weight",
        ],
    )
    def test_glm_dsa_indexer_is_mandatory_q8(self, path, module):
        config = {
            "model_type": "glm_moe_dsa",
            "_oq_use_budget_plan": True,
            "_oq_boost_map": {path.removesuffix(".weight"): {"bits": 5}},
        }
        result = universal_quant_predicate(path, module, config, 3.5)
        assert result == {"bits": 8, "group_size": 64, "mode": "affine"}

    @pytest.mark.parametrize(
        "path",
        [
            "language_model.model.layers.0.self_attn.index_q_proj",
            "language_model.model.layers.59.self_attn.index_k_proj.weight",
        ],
    )
    def test_minimax_sparse_indexer_is_mandatory_q8(self, path, module):
        config = {
            "model_type": "minimax_m3_vl",
            "_oq_use_budget_plan": True,
            "_oq_boost_map": {path.removesuffix(".weight"): {"bits": 5}},
        }
        result = universal_quant_predicate(path, module, config, 3)
        assert result == {"bits": 8, "group_size": 64, "mode": "affine"}
        other = universal_quant_predicate(
            "language_model.model.layers.0.self_attn.q_proj", module, config, 3
        )
        assert other != result

    @pytest.mark.parametrize("model_type", ["deepseek_v32", "deepseek_v4"])
    def test_glm_dsa_indexer_q8_rule_does_not_touch_deepseek(self, model_type, module):
        result = universal_quant_predicate(
            "model.layers.0.self_attn.indexer.wq_b",
            module,
            {"model_type": model_type},
            3.5,
        )
        assert result is True

    def test_dense_o_proj_5bit(self, dense_config, module):
        result = universal_quant_predicate(
            "model.layers.5.self_attn.o_proj", module, dense_config
        )
        assert isinstance(result, dict)
        assert result["bits"] == 5

    # Stage 2: MoE-specific

    def test_shared_expert_body_high_bits(self, moe_config, module):
        result = universal_quant_predicate(
            "model.layers.0.mlp.shared_expert.gate_proj", module, moe_config
        )
        assert isinstance(result, dict)
        assert result["bits"] == 8

    def test_512_expert_gate_proj_floor(self, large_moe_config, module):
        result = universal_quant_predicate(
            "model.layers.0.mlp.switch_mlp.gate_proj", module, large_moe_config
        )
        assert isinstance(result, dict)
        assert result["bits"] >= 4

    def test_512_expert_down_proj_floor(self, large_moe_config, module):
        result = universal_quant_predicate(
            "model.layers.0.mlp.switch_mlp.down_proj", module, large_moe_config
        )
        assert isinstance(result, dict)
        assert result["bits"] >= 3

    # Stage 3: Layer position strategy

    def test_v_proj_sensitive_layer_6bit(self, dense_config, module):
        # Layer 0 is in first 12.5% (0 < 32//8 = 4)
        result = universal_quant_predicate(
            "model.layers.0.self_attn.v_proj", module, dense_config
        )
        assert isinstance(result, dict)
        assert result["bits"] == 6

    def test_v_proj_non_sensitive_layer_base(self, dense_config, module):
        # Layer 10 is not sensitive → returns True (base bits)
        result = universal_quant_predicate(
            "model.layers.10.self_attn.v_proj", module, dense_config
        )
        assert result is True

    def test_down_proj_always_protected(self, dense_config, module):
        # Non-sensitive layer should still get 5-bit (Super Weights)
        result = universal_quant_predicate(
            "model.layers.10.mlp.down_proj", module, dense_config
        )
        assert isinstance(result, dict)
        assert result["bits"] >= 5

    def test_q_proj_sensitive_5bit(self, dense_config, module):
        result = universal_quant_predicate(
            "model.layers.0.self_attn.q_proj", module, dense_config
        )
        assert isinstance(result, dict)
        assert result["bits"] == 5

    # Stage 4: SSM/GatedDeltaNet

    def test_gated_deltanet_in_proj_z_5bit(self, dense_config, module):
        result = universal_quant_predicate(
            "model.layers.0.attn.in_proj_z", module, dense_config
        )
        assert isinstance(result, dict)
        assert result["bits"] == 5

    def test_mamba_mixer_in_proj_5bit(self, dense_config, module):
        result = universal_quant_predicate(
            "model.layers.0.mixer.in_proj", module, dense_config
        )
        assert isinstance(result, dict)
        assert result["bits"] == 5

    # Stage 6: FFN/MLP (default bits)

    def test_gate_proj_default(self, dense_config, module):
        result = universal_quant_predicate(
            "model.layers.10.mlp.gate_proj", module, dense_config
        )
        assert result is True

    def test_up_proj_default(self, dense_config, module):
        result = universal_quant_predicate(
            "model.layers.10.mlp.up_proj", module, dense_config
        )
        assert result is True

    def test_150_expert_group_size_128(self, module):
        config = {
            "num_hidden_layers": 32,
            "num_local_experts": 200,
            "hidden_size": 2048,
        }
        result = universal_quant_predicate(
            "model.layers.10.mlp.gate_proj", module, config
        )
        # gate_proj returns True (default), but when a dict is returned,
        # group_size should be 128 for 150+ experts
        # gate_proj is in stage 6, returns True, so no dict to check
        assert result is True

    # VLM nested config support

    def test_vlm_nested_config_moe_detection(self, module):
        """VLM models have text model config nested under text_config."""
        vlm_config = {
            "model_type": "qwen3_5_moe",
            "text_config": {
                "num_hidden_layers": 40,
                "num_experts": 256,
                "hidden_size": 2048,
            },
            "vision_config": {"hidden_size": 1152},
        }
        # Expert down_proj should be base bits (routed expert in MoE)
        result = universal_quant_predicate(
            "model.layers.10.mlp.experts.0.down_proj", module, vlm_config
        )
        assert result is True  # base bits, NOT 5-bit

    def test_vlm_nested_config_sensitive_layers(self, module):
        """Sensitive layer calculation uses correct num_hidden_layers from text_config."""
        vlm_config = {
            "text_config": {
                "num_hidden_layers": 40,
                "num_experts": 256,
                "hidden_size": 2048,
            },
        }
        # Layer 10 should NOT be sensitive (40 layers: first 5 and last 5)
        result = universal_quant_predicate(
            "model.layers.10.self_attn.v_proj", module, vlm_config
        )
        assert result is True  # base bits (not sensitive)

    def test_vlm_nested_config_num_local_experts(self, module):
        """Also handles num_local_experts in text_config."""
        vlm_config = {
            "text_config": {
                "num_hidden_layers": 32,
                "num_local_experts": 64,
                "hidden_size": 4096,
            },
        }
        result = universal_quant_predicate(
            "model.layers.10.mlp.experts.0.down_proj", module, vlm_config
        )
        assert result is True  # routed expert → base bits

    def test_null_num_experts_dense_model(self, module):
        """Gemma 4 dense models have explicit num_experts: null in config."""
        config = {
            "num_hidden_layers": 60,
            "hidden_size": 6144,
            "text_config": {"num_experts": None},
        }
        result = universal_quant_predicate(
            "model.layers.10.self_attn.q_proj", module, config
        )
        assert result is True  # should not crash on None > 0


class TestMuseGlimmerQuantPredicate:
    """Muse Glimmer (dense VLM, gated attention) predicate behavior."""

    @pytest.fixture
    def muse_config(self):
        return {
            "model_type": "muse_glimmer",
            "num_hidden_layers": 52,
            "hidden_size": 6656,
        }

    @pytest.fixture
    def module(self):
        return MagicMock(spec=[])

    def test_vision_stack_not_quantized(self, muse_config, module):
        # Sanitized runtime paths: vision_tower.* / vision_adapter.* /
        # vision_projection.* — all must stay fp16 via _is_vision_tensor.
        for path in (
            "vision_tower.layers.0.attn.q_proj",
            "vision_adapter.fc1",
            "vision_projection",
            "vision_tower.patch_embedder.patch_embedding",
        ):
            assert universal_quant_predicate(path, module, muse_config) is False

    def test_embed_tokens_quantized(self, muse_config, module):
        # NormedEmbedding must go through to_quantized (the vendored
        # QuantizedNormedEmbedding keeps embed_norm; a False here would
        # leave a 2.7 GB fp16 embedding in every oQ artifact).
        result = universal_quant_predicate(
            "language_model.model.embed_tokens", module, muse_config
        )
        assert result is not False

    def test_attention_gate_proj_quantized(self, muse_config, module):
        # Muse's attention output gate is self_attn.gate_proj — it must not
        # be caught by the MoE-router fp16 rule (which matches mlp gates).
        result = universal_quant_predicate(
            "language_model.model.layers.10.self_attn.gate_proj",
            module,
            muse_config,
        )
        assert result is not False

    def test_lm_head_protected(self, muse_config, module):
        result = universal_quant_predicate(
            "language_model.lm_head", module, muse_config
        )
        assert result is not False
        assert isinstance(result, dict) and result["bits"] >= 6


# =============================================================================
# Test helper functions
# =============================================================================


class TestHelpers:
    def test_is_moe_router_mlp_gate(self):
        assert _is_moe_router("model.layers.0.mlp.gate") is True

    def test_is_moe_router_router(self):
        assert _is_moe_router("model.layers.0.block_sparse_moe.router") is True

    def test_is_moe_router_gemma4_router_proj(self):
        assert _is_moe_router("language_model.model.layers.0.router.proj") is True

    def test_unlimited_ocr_2_dash_router_stays_dense(self):
        path = "language_model.model.layers.3.self_attn.dash_router.q_proj"
        config = {"model_type": "unlimited-ocr", "num_hidden_layers": 12}
        assert universal_quant_predicate(path, None, config, 4) is False

    def test_is_moe_router_gate_proj_not_router(self):
        assert _is_moe_router("model.layers.0.mlp.gate_proj") is False

    def test_is_moe_router_shared_expert_gate_proj_not_router(self):
        assert _is_moe_router("model.layers.0.mlp.shared_expert.gate_proj") is False

    def test_extract_layer_index(self):
        assert _extract_layer_index("model.layers.5.self_attn.q_proj") == 5

    def test_extract_layer_index_no_match(self):
        assert _extract_layer_index("lm_head") == -1

    def test_extract_layer_index_large(self):
        assert _extract_layer_index("model.layers.47.mlp.gate_proj") == 47

    def test_normalize_quant_path_weight(self):
        assert _normalize_quant_path("model.layers.0.self_attn.q_proj.weight") == (
            "model.layers.0.self_attn.q_proj"
        )

    def test_normalize_quant_path_scales(self):
        assert _normalize_quant_path("lm_head.scales") == "lm_head"

    def test_is_audio_tensor_audio_tower(self):
        assert (
            _is_audio_tensor(
                "audio_tower.layers.0.feed_forward1.ffw_layer_1.linear.weight"
            )
            is True
        )

    def test_is_audio_tensor_embed_audio_not_excluded(self):
        # embed_audio.embedding_projection is the projection from audio output
        # to text hidden — should be quantizable like embed_vision counterpart.
        assert _is_audio_tensor("embed_audio.embedding_projection.weight") is False

    def test_is_audio_tensor_language_model(self):
        assert (
            _is_audio_tensor("language_model.model.layers.0.self_attn.q_proj.weight")
            is False
        )

    def test_is_audio_tensor_vision_tower(self):
        assert (
            _is_audio_tensor("vision_tower.layers.0.self_attn.k_proj.weight") is False
        )

    def test_universal_quant_predicate_skips_audio_tower(self):
        # audio_tower tensors must be kept in fp16 (return False from predicate)
        # — same treatment as vision_tower.
        result = universal_quant_predicate(
            "audio_tower.layers.0.self_attn.k_proj", None, {}, oq_level=4
        )
        assert result is False

    def test_universal_quant_predicate_quantizes_embed_audio(self):
        # embed_audio.embedding_projection should NOT be skipped — it's a
        # quantizable Linear, mirroring how embed_vision is treated.
        result = universal_quant_predicate(
            "embed_audio.embedding_projection", None, {}, oq_level=4
        )
        assert result is not False


# =============================================================================
# Test resolve_output_name
# =============================================================================


class TestResolveOutputName:
    def test_basic(self):
        assert resolve_output_name("Qwen3.5-122B-A10B", 4) == "Qwen3.5-122B-A10B-oQ4"

    def test_deepseek_v4_oq8_mtp(self):
        assert (
            resolve_output_name("DeepSeek-V4-Flash", 8, "bfloat16", preserve_mtp=True)
            == "DeepSeek-V4-Flash-oQ8-mtp"
        )

    def test_strip_existing_bit_suffix(self):
        assert (
            resolve_output_name("Qwen3.5-122B-A10B-8bit", 4) == "Qwen3.5-122B-A10B-oQ4"
        )

    def test_strip_existing_oq_suffix(self):
        assert (
            resolve_output_name("Qwen3.5-122B-A10B-oQ6", 2) == "Qwen3.5-122B-A10B-oQ2"
        )

    def test_strip_existing_enhanced_suffix(self):
        assert (
            resolve_output_name("Qwen3.5-122B-A10B-oQ4e", 2) == "Qwen3.5-122B-A10B-oQ2"
        )

    def test_enhanced_appends_e_suffix(self):
        assert (
            resolve_output_name("Qwen3.5-122B-A10B", 4, enhanced=True)
            == "Qwen3.5-122B-A10B-oQ4e"
        )

    def test_ngram_suffix_precedes_mtp_and_is_stripped(self):
        name = resolve_output_name(
            "DeepSeek-V4.1-Flash-1017",
            4,
            enhanced=True,
            preserve_mtp=True,
            preserve_ngram_table=True,
        )
        assert name == "DeepSeek-V4.1-Flash-1017-oQ4e-ngram-mtp"
        assert (
            resolve_output_name(name, 2, enhanced=True, preserve_mtp=True)
            == "DeepSeek-V4.1-Flash-1017-oQ2e-mtp"
        )

    def test_all_levels(self):
        for level in OQ_LEVELS:
            result = resolve_output_name("Model-7B", level)
            assert result == f"Model-7B-oQ{level}"

    def test_bfloat16_default_no_suffix(self):
        assert resolve_output_name("Llama-3-8B", 4, "bfloat16") == "Llama-3-8B-oQ4"

    def test_float16_appends_fp16_suffix(self):
        assert resolve_output_name("Llama-3-8B", 4, "float16") == "Llama-3-8B-oQ4-fp16"

    def test_float16_strips_existing_dtype_suffix(self):
        assert resolve_output_name("Model-oQ6-fp16", 4, "float16") == "Model-oQ4-fp16"

    def test_bfloat16_strips_chained_suffixes(self):
        assert resolve_output_name("Model-oQ6-fp16", 4, "bfloat16") == "Model-oQ4"

    def test_strips_bf16_suffix(self):
        assert resolve_output_name("Model-bf16", 4, "bfloat16") == "Model-oQ4"

    def test_float16_with_bitwidth_suffix(self):
        assert resolve_output_name("Model-8bit", 3, "float16") == "Model-oQ3-fp16"

    def test_preserve_mtp_appends_mtp_suffix(self):
        assert (
            resolve_output_name("Qwen3.5-27B", 4, "bfloat16", preserve_mtp=True)
            == "Qwen3.5-27B-oQ4-mtp"
        )

    def test_preserve_mtp_with_fp16(self):
        assert (
            resolve_output_name("Llama-3-8B", 4, "float16", preserve_mtp=True)
            == "Llama-3-8B-oQ4-fp16-mtp"
        )

    def test_preserve_mtp_strips_existing_mtp_suffix(self):
        # Re-quantizing an already-mtp output keeps the suffix only when the
        # caller asks for it; without preserve_mtp the suffix is dropped.
        assert (
            resolve_output_name("Model-oQ6-mtp", 4, "bfloat16", preserve_mtp=False)
            == "Model-oQ4"
        )
        assert (
            resolve_output_name("Model-oQ6-mtp", 4, "bfloat16", preserve_mtp=True)
            == "Model-oQ4-mtp"
        )


class TestOqDtypeModelSupport:
    def test_rejects_deepseek_v4_float16(self):
        with pytest.raises(ValueError, match="dtype=float16.*deepseek_v4"):
            _validate_oq_dtype_for_model({"model_type": "deepseek_v4"}, "float16")

    def test_rejects_deepseek_v4_architecture_float16(self):
        with pytest.raises(ValueError, match="dtype=float16.*deepseek_v4"):
            _validate_oq_dtype_for_model(
                {"architectures": ["DeepseekV4ForCausalLM"]}, "float16"
            )

    def test_allows_deepseek_v4_bfloat16(self):
        _validate_oq_dtype_for_model({"model_type": "deepseek_v4"}, "bfloat16")

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    def test_streaming_rejects_before_output_dir_is_created(self, tmp_path):
        src = tmp_path / "DeepSeek-V4-Flash"
        src.mkdir()
        (src / "config.json").write_text(
            json.dumps({"model_type": "deepseek_v4"}),
            encoding="utf-8",
        )

        out = tmp_path / "DeepSeek-V4-Flash-oQ4-fp16"
        with pytest.raises(ValueError, match="dtype=float16.*deepseek_v4"):
            quantize_oq_streaming(str(src), str(out), oq_level=4, dtype="float16")

        assert not out.exists()


class TestShouldSkipTensor:
    def test_default_skips_mtp(self):
        from omlx.oq import _should_skip_tensor

        assert _should_skip_tensor("mtp.fc.weight") is True
        assert _should_skip_tensor("language_model.mtp.layers.0.foo") is True

    def test_preserve_mtp_keeps_mtp(self):
        from omlx.oq import _should_skip_tensor

        assert _should_skip_tensor("mtp.fc.weight", preserve_mtp=True) is False
        assert (
            _should_skip_tensor("language_model.mtp.layers.0.foo", preserve_mtp=True)
            is False
        )

    def test_non_mtp_tensors_never_skipped(self):
        from omlx.oq import _should_skip_tensor

        assert _should_skip_tensor("model.layers.0.attn.q_proj.weight") is False
        assert (
            _should_skip_tensor("model.layers.0.attn.q_proj.weight", preserve_mtp=True)
            is False
        )


class TestMtpFcFullPrecision:
    """Critical MTP projections (Qwen3.5 mtp.fc + DeepSeek-V4 e_proj/h_proj
    + hc_head.*) must stay in full precision. Mirrors PR 990's quant_predicate
    extended to PR 15's DeepSeek-V4 MTPBlock layout."""

    def test_qwen_mtp_fc_top_level_returns_none(self):
        from omlx.oq import _get_predicate_bits

        bits, gs, mode = _get_predicate_bits("mtp.fc.weight", {}, 4, 64)
        assert bits is None and gs is None and mode is None

    def test_qwen_mtp_fc_nested_returns_none(self):
        from omlx.oq import _get_predicate_bits

        bits, gs, mode = _get_predicate_bits("language_model.mtp.fc.weight", {}, 4, 64)
        assert bits is None and gs is None and mode is None

    def test_deepseek_e_proj_protected(self):
        from omlx.oq import _get_predicate_bits

        bits, _, _ = _get_predicate_bits("mtp.0.e_proj.weight", {}, 4, 64)
        assert bits is None

    def test_deepseek_h_proj_protected(self):
        from omlx.oq import _get_predicate_bits

        bits, _, _ = _get_predicate_bits("mtp.0.h_proj.weight", {}, 4, 64)
        assert bits is None

    def test_deepseek_hc_head_sanitized_protected(self):
        from omlx.oq import _get_predicate_bits

        for k in ("mtp.0.hc_head.fn", "mtp.0.hc_head.base", "mtp.0.hc_head.scale"):
            bits, _, _ = _get_predicate_bits(k, {}, 4, 64)
            assert bits is None, f"{k} should be full precision"

    def test_deepseek_hc_head_raw_hf_protected(self):
        from omlx.oq import _get_predicate_bits

        # Raw HF form (before sanitize) — covered too.
        for k in ("mtp.0.hc_head_fn", "mtp.0.hc_head_base", "mtp.0.hc_head_scale"):
            bits, _, _ = _get_predicate_bits(k, {}, 4, 64)
            assert bits is None, f"{k} should be full precision"

    def test_other_mtp_tensors_still_quantized(self):
        from omlx.oq import _get_predicate_bits

        bits, _, _ = _get_predicate_bits(
            "mtp.layers.0.self_attn.q_proj.weight", {}, 4, 64
        )
        assert bits is not None and bits >= 4

    def test_deepseek_block_attn_still_quantized(self):
        from omlx.oq import _get_predicate_bits

        # MTPBlock 의 내부 attention/ffn 은 backbone 과 같은 양자화 정책
        bits, _, _ = _get_predicate_bits("mtp.0.block.attn.wq_a.weight", {}, 4, 64)
        assert bits is not None

    def test_normal_weights_unaffected(self):
        from omlx.oq import _get_predicate_bits

        bits, _, _ = _get_predicate_bits("model.layers.0.attn.q_proj.weight", {}, 4, 64)
        assert bits is not None

    def test_non_mtp_e_proj_not_protected(self):
        from omlx.oq import _get_predicate_bits

        # e_proj 가 mtp 밖 (가상 케이스) 이면 보호 안 함
        bits, _, _ = _get_predicate_bits("model.layers.0.e_proj.weight", {}, 4, 64)
        assert bits is not None


class TestNormalizeMtpInConfig:
    def test_zeros_top_level_mtp_fields(self):
        from omlx.oq import _normalize_mtp_in_config

        cfg = {"mtp_num_hidden_layers": 1, "num_nextn_predict_layers": 2}
        _normalize_mtp_in_config(cfg)
        assert cfg["mtp_num_hidden_layers"] == 0
        assert cfg["num_nextn_predict_layers"] == 0

    def test_zeros_nested_text_config_fields(self):
        from omlx.oq import _normalize_mtp_in_config

        cfg = {
            "model_type": "qwen3_5",
            "text_config": {"mtp_num_hidden_layers": 1, "num_hidden_layers": 64},
        }
        _normalize_mtp_in_config(cfg)
        assert cfg["text_config"]["mtp_num_hidden_layers"] == 0
        # Non-mtp fields untouched.
        assert cfg["text_config"]["num_hidden_layers"] == 64

    def test_ling_vl_without_a_nextn_count_declares_no_mtp(self):
        from omlx.oq import _normalize_mtp_in_config
        from omlx.utils.model_loading import _has_mtp_heads

        cfg = {"model_type": "bailing_moe_v3_vl", "text_config": {}}
        _normalize_mtp_in_config(cfg)
        assert cfg["text_config"] == {"num_nextn_predict_layers": 0}
        assert not _has_mtp_heads(cfg)

    def test_removes_dspark_discriminator_fields(self):
        from omlx.oq import _normalize_mtp_in_config

        cfg = {
            "num_nextn_predict_layers": 1,
            "dspark_block_size": 5,
            "dspark_noise_token_id": 128799,
            "dspark_target_layer_ids": [40, 41, 42],
            "dspark_markov_rank": 256,
        }
        _normalize_mtp_in_config(cfg)
        assert cfg["num_nextn_predict_layers"] == 0
        assert not any(key.startswith("dspark_") for key in cfg)

    def test_no_mtp_fields_is_noop(self):
        from omlx.oq import _normalize_mtp_in_config

        cfg = {"model_type": "llama"}
        _normalize_mtp_in_config(cfg)
        assert cfg == {"model_type": "llama"}


class TestSourceHasNextnTensors:
    @pytest.mark.parametrize(
        "prefix",
        (
            "model.layers.45",
            "language_model.model.layers.45",
            "model.language_model.layers.45",
        ),
    )
    def test_accepts_runtime_and_vlm_prefixes(self, prefix):
        config = {
            "model_type": "step3p7",
            "text_config": {
                "model_type": "step3p5",
                "num_hidden_layers": 45,
                "num_nextn_predict_layers": 3,
            },
        }

        assert _source_has_nextn_tensors(
            [f"{prefix}.eh_proj.weight"], config
        ) is True

    def test_rejects_backbone_only_weights(self):
        config = {
            "num_hidden_layers": 45,
            "num_nextn_predict_layers": 3,
        }

        assert (
            _source_has_nextn_tensors(
                ["language_model.model.layers.44.self_attn.q_proj.weight"],
                config,
            )
            is False
        )


# =============================================================================
# Test validate_quantizable
# =============================================================================


class TestValidateQuantizable:
    def test_non_quantized(self):
        assert validate_quantizable({"model_type": "llama"}) is True

    def test_already_quantized(self):
        assert validate_quantizable({"quantization": {"bits": 4}}) is False

    def test_quantization_config_with_known_method(self):
        # Real HF quantization configs always carry quant_method
        assert (
            validate_quantizable(
                {"quantization_config": {"quant_method": "gptq", "bits": 4}}
            )
            is False
        )

    def test_fp8_native_is_quantizable(self):
        # Native FP8 models (MiniMax, DeepSeek) should be quantizable
        assert (
            validate_quantizable({"quantization_config": {"quant_method": "fp8"}})
            is True
        )

    def test_mxfp8_native_is_quantizable(self):
        # MiniMax M3 publishes reconstructable FP8 weights under this method.
        assert (
            validate_quantizable({"quantization_config": {"quant_method": "mxfp8"}})
            is True
        )

    def test_quantized_sensitivity_routing_preserves_glm_fp8_dequant(self):
        from omlx.oq import _uses_quantized_source_sensitivity

        assert (
            _uses_quantized_source_sensitivity(
                {"quantization_config": {"quant_method": "mxfp8"}}
            )
            is True
        )
        assert (
            _uses_quantized_source_sensitivity(
                {
                    "model_type": "deepseek_v4",
                    "quantization_config": {"quant_method": "fp8"},
                }
            )
            is True
        )
        assert (
            _uses_quantized_source_sensitivity(
                {
                    "model_type": "glm_moe_dsa",
                    "quantization_config": {"quant_method": "fp8"},
                }
            )
            is False
        )

    def test_compressed_tensors_float_quantized_is_quantizable(self):
        # Laguna-style FP8: fp8 weights + block scales the lazy index dequants
        assert (
            validate_quantizable(
                {
                    "quantization_config": {
                        "quant_method": "compressed-tensors",
                        "format": "float-quantized",
                    }
                }
            )
            is True
        )

    def test_compressed_tensors_packed_not_quantizable(self):
        # pack-quantized / nvfp4-pack-quantized carry true low-bit weights
        for fmt in ("pack-quantized", "nvfp4-pack-quantized"):
            assert (
                validate_quantizable(
                    {
                        "quantization_config": {
                            "quant_method": "compressed-tensors",
                            "format": fmt,
                        }
                    }
                )
                is False
            )

    def test_non_fp8_quantization_config(self):
        # Other quant methods (gptq, awq) are already quantized
        assert (
            validate_quantizable({"quantization_config": {"quant_method": "gptq"}})
            is False
        )

    def test_qat_no_quant_method_is_quantizable(self):
        # QAT models have quantization_config with no quant_method — full-precision weights
        assert (
            validate_quantizable({"quantization_config": {"quant_type": "q4_0"}})
            is True
        )

    def test_empty_quantization_config_not_quantizable(self):
        # Empty config has no quant_type — not a QAT config, not quantizable
        assert validate_quantizable({"quantization_config": {}}) is False

    def test_legacy_bits_config_not_quantizable(self):
        # Legacy configs with only {"bits": N} lack quant_type and are not QAT
        assert validate_quantizable({"quantization_config": {"bits": 4}}) is False

    def test_awq_not_quantizable(self):
        assert (
            validate_quantizable({"quantization_config": {"quant_method": "awq"}})
            is False
        )


# =============================================================================
# Test _sensitivity_lm_config_override
# =============================================================================


class TestSensitivityLmConfigOverride:
    def test_no_quantization_config(self):
        assert _sensitivity_lm_config_override({"model_type": "llama"}) is None

    def test_qat_config_top_level(self):
        # QAT config with no quant_method → should override
        result = _sensitivity_lm_config_override(
            {"quantization_config": {"quant_type": "q4_0"}}
        )
        assert result == {"quantization_config": None}

    def test_qat_config_in_text_config(self):
        # QAT config nested in text_config (VLM layout) → should override
        result = _sensitivity_lm_config_override(
            {"text_config": {"quantization_config": {"quant_type": "q4_0"}}}
        )
        assert result == {"quantization_config": None}

    def test_fp8_config_no_override(self):
        # FP8 has quant_method set — not a QAT config, no override needed
        assert (
            _sensitivity_lm_config_override(
                {"quantization_config": {"quant_method": "fp8"}}
            )
            is None
        )

    def test_known_method_no_override(self):
        assert (
            _sensitivity_lm_config_override(
                {"quantization_config": {"quant_method": "gptq"}}
            )
            is None
        )

    def test_non_qat_config_without_quant_method_no_override(self):
        # Legacy bits-only config has no quant_type — not a QAT config, no override
        assert (
            _sensitivity_lm_config_override({"quantization_config": {"bits": 4}})
            is None
        )

    def test_empty_quantization_config(self):
        # Empty dict: no quant_method but also nothing to process — no override
        assert _sensitivity_lm_config_override({"quantization_config": {}}) is None


# =============================================================================
# Test make_predicate
# =============================================================================


class TestMakePredicate:
    def test_returns_callable(self):
        config = {"num_hidden_layers": 32}
        pred = make_predicate(config)
        assert callable(pred)

    def test_predicate_works(self):
        config = {"num_hidden_layers": 32}
        pred = make_predicate(config)
        module = MagicMock(spec=[])
        result = pred("lm_head", module)
        assert isinstance(result, dict)
        assert result["bits"] == 6

    @pytest.mark.parametrize("oq_level", [3, 4, 5])
    def test_budget_plan_disables_static_lm_head_boost_without_override(self, oq_level):
        config = {"num_hidden_layers": 32, "_oq_use_budget_plan": True}
        pred = make_predicate(config, oq_level=oq_level)
        module = MagicMock(spec=[])
        assert pred("lm_head", module) is True

    def test_budget_plan_uses_boost_override(self):
        config = {
            "num_hidden_layers": 32,
            "_oq_use_budget_plan": True,
            "_oq_boost_map": {
                "lm_head": {"bits": 6, "group_size": 64, "mode": "affine"}
            },
        }
        pred = make_predicate(config, oq_level=4)
        module = MagicMock(spec=[])
        result = pred("lm_head.weight", module)
        assert isinstance(result, dict)
        assert result["bits"] == 6


# =============================================================================
# Test estimate_memory
# =============================================================================


class TestEstimateMemory:
    def test_streaming_includes_buffer(self):
        size = 100 * 1024**3  # 100GB model
        result = estimate_memory(size)
        # Streaming: source + 6GB buffer
        assert result["peak_bytes"] > size
        assert result["peak_bytes"] < size * 1.2

    def test_has_formatted(self):
        result = estimate_memory(10 * 1024**3)
        assert "peak_formatted" in result
        assert "GB" in result["peak_formatted"]


# =============================================================================
# Test streaming quantization helpers
# =============================================================================


class TestStreamingHelpers:
    def test_should_quantize_2d_weight(self):
        assert (
            _should_quantize_tensor(
                "model.layers.0.self_attn.q_proj.weight", (4096, 4096)
            )
            is True
        )

    def test_should_not_quantize_1d(self):
        assert (
            _should_quantize_tensor("model.layers.0.input_layernorm.weight", (4096,))
            is False
        )

    def test_should_not_quantize_bias(self):
        assert (
            _should_quantize_tensor("model.layers.0.self_attn.q_proj.bias", (4096,))
            is False
        )

    def test_should_not_quantize_norm(self):
        assert (
            _should_quantize_tensor("model.layers.0.rmsnorm.weight", (4096, 4096))
            is False
        )

    def test_get_predicate_bits_lm_head(self):
        config = {"num_hidden_layers": 32}
        bits, gs, mode = _get_predicate_bits("lm_head", config, 4, 64)
        assert bits == 6
        # 6-bit → affine (no mxfp mode for 6-bit)
        assert mode == "affine"

    def test_get_predicate_bits_router_fp16(self):
        config = {"num_hidden_layers": 32, "num_local_experts": 8}
        bits, gs, mode = _get_predicate_bits("model.layers.0.mlp.gate", config, 4, 64)
        assert bits is None  # Router → fp16 (not quantized)

    def test_get_predicate_bits_gemma4_router_fp16(self):
        config = {"num_hidden_layers": 30, "text_config": {"num_experts": 128}}
        bits, gs, mode = _get_predicate_bits(
            "language_model.model.layers.0.router.proj.weight", config, 4, 64
        )
        assert bits is None

    def test_get_predicate_bits_default_affine4(self):
        config = {"num_hidden_layers": 32}
        bits, gs, mode = _get_predicate_bits(
            "model.layers.10.mlp.gate_proj.weight", config, 4, 64
        )
        assert bits == 4
        assert gs == 64
        assert mode == "affine"

    def test_get_predicate_bits_3bit_affine(self):
        config = {"num_hidden_layers": 32}
        bits, gs, mode = _get_predicate_bits(
            "model.layers.10.mlp.gate_proj.weight", config, 3, 64
        )
        # oQ3 → base 3-bit → affine
        assert bits == 3
        assert mode == "affine"

    def test_get_predicate_bits_8bit(self):
        config = {"num_hidden_layers": 32}
        bits, gs, mode = _get_predicate_bits(
            "model.layers.10.mlp.gate_proj.weight", config, 8, 64
        )
        # oQ8 → base 8-bit, always affine mode to minimize kernel combos
        assert bits == 8
        assert gs == 64
        assert mode == "affine"

    @pytest.mark.parametrize("oq_level, expected_bits", [(4, 4), (6, 6), (8, 8)])
    @pytest.mark.parametrize(
        "path",
        [
            "model.language_model.layers.1.ple.ple_embedding."
            "ngram_embedding.shard_0.weight",
            "model.language_model.layers.1.ple.ple_embedding."
            "ngram_embedding.shards.0.weight",
        ],
    )
    def test_qwen4_ngram_uses_base_bits_and_group32(
        self, oq_level, expected_bits, path
    ):
        config = {
            "model_type": "qwen4_exp",
            "text_config": {"model_type": "qwen4_exp_text"},
            "_oq_boost_map": {
                path.removesuffix(".weight"): {
                    "bits": 8,
                    "group_size": 64,
                    "mode": "affine",
                }
            },
        }

        bits, gs, mode = _get_predicate_bits(path, config, oq_level, 64)

        assert (bits, gs, mode) == (expected_bits, 32, "affine")

    def test_non_qwen4_ngram_keeps_default_group_size(self):
        path = (
            "model.layers.1.ple.ple_embedding.ngram_embedding."
            "shards.0.weight"
        )

        bits, gs, mode = _get_predicate_bits(
            path, {"model_type": "other"}, 4, 64
        )

        assert (bits, gs, mode) == (4, 64, "affine")

    def test_qwen4_ngram_is_exempt_from_strict_imatrix_lookup(self):
        from omlx.oq import OQImatrixData, _lookup_imatrix_importance

        path = (
            "model.language_model.layers.1.ple.ple_embedding."
            "ngram_embedding.shards.0.weight"
        )
        imatrix = OQImatrixData(entries={}, metadata={}, path="unused.npz")
        report = {"missing": [], "mismatched": [], "applied": []}

        importance = _lookup_imatrix_importance(
            imatrix,
            path,
            (156_250, 160),
            config={"model_type": "qwen4_exp"},
            strict=True,
            report=report,
        )

        assert importance is None
        assert report["missing"] == []

    def test_qwen4_cache_without_final_mixer_and_head_is_recollected(self, tmp_path):
        from omlx.oq import OQImatrixData, _oqe_cache_matches

        signature = _source_imatrix_signature(
            tmp_path,
            {"model_type": "qwen4_moe"},
            num_samples=128,
            seq_length=512,
            calib_dataset="test",
        )
        cache = OQImatrixData(
            entries={},
            metadata={**signature, "layer_walk": "qwen4_mtp_batch_positions_v1"},
            path="unused.npz",
        )

        assert not _oqe_cache_matches(cache, signature)

    def test_ling_cache_from_the_unnormed_head_walk_is_recollected(self, tmp_path):
        from omlx.oq import OQImatrixData, _oqe_cache_matches

        signature = _source_imatrix_signature(
            tmp_path,
            {"model_type": "bailing_hybrid"},
            num_samples=128,
            seq_length=512,
            calib_dataset="test",
        )
        cache = OQImatrixData(
            entries={},
            metadata={**signature, "layer_walk": "native_inputs_v1"},
            path="unused.npz",
        )

        assert not _oqe_cache_matches(cache, signature)

    def test_muse_cache_without_the_head_is_recollected(self, tmp_path):
        signature = _source_imatrix_signature(
            tmp_path,
            {
                "model_type": "muse_glimmer",
                "text_config": {"model_type": "muse_glimmer_text"},
            },
            num_samples=128,
            seq_length=512,
            calib_dataset="test",
        )
        cache = oq.OQImatrixData(
            entries={},
            metadata={**signature, "layer_walk": "native_inputs_v1"},
            path="unused.npz",
        )

        assert not oq._oqe_cache_matches(cache, signature)

    def test_token_embedding_is_exempt_from_strict_imatrix_lookup(self):
        from omlx.oq import OQImatrixData, _lookup_imatrix_importance

        imatrix = OQImatrixData(entries={}, metadata={}, path="unused.npz")
        report = {"missing": [], "mismatched": [], "applied": []}

        importance = _lookup_imatrix_importance(
            imatrix,
            "language_model.model.embed_tokens.weight",
            (154_880, 256),
            config={"model_type": "glm5_next"},
            strict=True,
            report=report,
        )

        assert importance is None
        assert report["missing"] == []

    def test_glm5_next_indexer_weights_proj_reuses_wk_imatrix(self):
        from omlx.oq import OQImatrixData, _lookup_imatrix_importance

        wk_base = "language_model.model.layers.11.self_attn.indexer.wk"
        values = np.arange(64, dtype=np.float32) + 1
        imatrix = OQImatrixData(
            entries={
                wk_base: OQImatrixEntry(
                    in_sum2=values * 4,
                    counts=np.array([4], dtype=np.int64),
                )
            },
            metadata={},
            path="unused.npz",
        )
        report = {"missing": [], "mismatched": [], "applied": []}
        weights_proj = wk_base[: -len("wk")] + "weights_proj.weight"

        importance = _lookup_imatrix_importance(
            imatrix,
            weights_proj,
            (32, 64),
            config={
                "model_type": "glm5_next",
                "text_config": {"model_type": "glm5_next_text"},
            },
            strict=True,
            report=report,
        )

        np.testing.assert_array_equal(np.asarray(importance), values)
        assert report["applied"] == [weights_proj.removesuffix(".weight")]
        assert report["missing"] == []

    def test_non_glm_weights_proj_still_requires_its_own_imatrix(self):
        from omlx.oq import OQImatrixData, _lookup_imatrix_importance

        base = "model.layers.0.self_attn.indexer"
        imatrix = OQImatrixData(
            entries={
                f"{base}.wk": OQImatrixEntry(
                    in_sum2=np.ones(64, dtype=np.float32),
                    counts=np.ones(1, dtype=np.int64),
                )
            },
            metadata={},
            path="unused.npz",
        )
        report = {"missing": [], "mismatched": [], "applied": []}

        with pytest.raises(RuntimeError, match="missing entry"):
            _lookup_imatrix_importance(
                imatrix,
                f"{base}.weights_proj.weight",
                (32, 64),
                config={"model_type": "deepseek_v4"},
                strict=True,
                report=report,
            )

        assert report["missing"] == [f"{base}.weights_proj"]

    def test_vision_tensors_stay_outside_budget_plan(self):
        from omlx.oq import _budgeted_shapes

        # A vision width that group 64 does not divide is priced at 16 bits.
        vision = "vision_tower.blocks.0.mlp.linear_fc2"
        named_shapes = {
            vision: (1152, 4300),
            "language_model.model.embed_tokens": (4096, 1024),
            "language_model.lm_head": (4096, 1024),
        }
        for i in range(8):
            named_shapes[f"language_model.model.layers.{i}.mlp.down_proj"] = (
                4096,
                2048,
            )
        config = {"num_hidden_layers": 8, "_oq_use_budget_plan": True}

        budgeted = _budgeted_shapes(named_shapes, config)
        plan = _build_quant_plan(budgeted, config, 3, target_bpw=3.6, hard_cap_bpw=3.8)

        assert vision not in budgeted
        assert plan.boost_map["language_model.lm_head"]["bits"] == 6

    def test_hybrid_dense_global_attention_gets_one_bit(self):
        named_shapes = {}
        for i in range(8):
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                named_shapes[f"model.layers.{i}.self_attn.{proj}"] = (1024, 1024)
            for proj in ("gate_proj", "up_proj"):
                named_shapes[f"model.layers.{i}.mlp.{proj}"] = (4096, 1024)
            named_shapes[f"model.layers.{i}.mlp.down_proj"] = (1024, 4096)
        config = {
            "num_hidden_layers": 8,
            "layer_types": (["sliding_attention"] * 3 + ["full_attention"]) * 2,
            "_oq_use_budget_plan": True,
        }

        plan = _build_quant_plan(
            named_shapes, config, 3, target_bpw=3.5, hard_cap_bpw=3.565
        )

        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            assert plan.boost_map[f"model.layers.3.self_attn.{proj}"]["bits"] == 4
            assert plan.boost_map[f"model.layers.7.self_attn.{proj}"]["bits"] == 4
        assert "model.layers.2.self_attn.q_proj" not in plan.boost_map

    @pytest.mark.parametrize("level,target,cap", [(3, 3.6, 3.8), (4, 4.7, 4.8)])
    def test_mtp_head_does_not_move_the_backbone_plan(self, level, target, cap):
        backbone = {"lm_head": (2048, 1024)}
        for i in range(8):
            for proj in ("q_proj", "o_proj"):
                backbone[f"model.layers.{i}.self_attn.{proj}"] = (1024, 1024)
            backbone[f"model.layers.{i}.mlp.down_proj"] = (1024, 4096)
        head = {
            "mtp.fc": (1024, 2048),
            "mtp.layers.0.self_attn.q_proj": (1024, 1024),
            "mtp.layers.0.mlp.down_proj": (1024, 4096),
        }
        config = {
            "num_hidden_layers": 8,
            "_oq_use_budget_plan": True,
            "_oq_sensitivity_map": {str(i): 1.0 - i / 8 for i in range(8)},
        }
        def bits(plan, path):
            return plan.boost_map.get(path, {"bits": level})["bits"]

        plain = _build_quant_plan(
            backbone, config, level, target_bpw=target, hard_cap_bpw=cap
        )
        with_head = _build_quant_plan(
            {**backbone, **head}, config, level, target_bpw=target, hard_cap_bpw=cap
        )

        assert {p: bits(with_head, p) for p in backbone} == {
            p: bits(plain, p) for p in backbone
        }
        assert min(bits(with_head, p) for p in head) == max(4, level)
        # The head floor may sit above an oQ3 cap; lifts never cross it.
        if max(4, level) <= cap:
            assert with_head.effective_bpw <= cap

    def test_qwen4_ngram_table_stays_outside_budget_plan(self):
        from omlx.oq import _budgeted_shapes, _get_predicate_bits

        ple = (
            "language_model.model.layers.1.ple.ple_embedding."
            "ngram_embedding.shards.0"
        )
        named_shapes = {
            ple: (2_800, 160),
            "language_model.model.layers.0.mlp.switch_mlp.gate_proj": (
                100,
                64,
                256,
            ),
            "language_model.lm_head": (16, 256),
        }
        config = {
            "model_type": "qwen4_exp",
            "text_config": {"model_type": "qwen4_exp_text"},
            "_oq_use_budget_plan": True,
            "_oq_sensitivity_map": {"0": 1.0, "1": 0.5},
        }

        plan = _build_quant_plan(
            _budgeted_shapes(named_shapes, config),
            config,
            2.5,
            target_bpw=3.1,
            hard_cap_bpw=3.3,
        )

        assert ple not in plan.boost_map
        assert plan.effective_bpw <= 3.3
        assert plan.boost_map["language_model.lm_head"]["bits"] == 8
        # The table keeps its own group-32 policy and never drops below 4 bits.
        weight = f"{ple}.weight"
        assert _get_predicate_bits(weight, config, 2.5, 64) == (4, 32, "affine")
        assert _get_predicate_bits(weight, config, 6, 64) == (6, 32, "affine")

    def test_build_quant_plan_respects_hard_cap(self):
        named_shapes = {
            "lm_head": (4096, 4096),
            "model.layers.0.self_attn.v_proj": (4096, 4096),
            "model.layers.0.self_attn.o_proj": (4096, 4096),
            "model.layers.1.mlp.down_proj": (4096, 14336),
            "model.layers.1.mlp.gate_proj": (14336, 4096),
            "model.layers.1.mlp.up_proj": (14336, 4096),
        }
        config = {"num_hidden_layers": 32, "_oq_use_budget_plan": True}
        plan = _build_quant_plan(
            named_shapes, config, 4, target_bpw=4.6, hard_cap_bpw=4.7
        )
        assert plan.effective_bpw <= 4.7
        assert plan.boost_map

    def test_format_size(self):
        assert "GB" in _format_size(5 * 1024**3)
        assert "MB" in _format_size(500 * 1024**2)
        assert "KB" in _format_size(500 * 1024)


# =============================================================================
# Test level-specific budget plan
# =============================================================================


class TestLevelBudgetPlan:
    """Tests for per-level target_bpw and budget plan activation."""

    def test_bpw_targets_for_level_returns_correct_values(self):
        assert _bpw_targets_for_level(2.5) == (3.1, 3.3)
        assert _bpw_targets_for_level(2.7) == (3.25, 3.35)
        assert _bpw_targets_for_level(3) == (3.6, 3.8)
        assert _bpw_targets_for_level(3.5) == (3.8, 4.0)
        assert _bpw_targets_for_level(4) == (4.7, 4.8)
        assert _bpw_targets_for_level(5) == (5.5, 5.7)
        assert _bpw_targets_for_level(6) == (6.5, 6.7)
        assert _bpw_targets_for_level(2.8) is None

    def test_oq2_fractional_base_bits_are_2(self):
        assert _LEVEL_BITS[2.5] == 2
        assert _LEVEL_BITS[2.7] == 2

    def test_oq35_mandatory_expert_down_proj_boost(self):
        """oQ3.5 protects routed expert down_proj above base bits
        even with negligible sensitivity scores."""
        oq_level = 3.5
        named_shapes = {
            "model.layers.0.mlp.switch_mlp.down_proj": (8, 256, 256),
            "model.layers.0.mlp.switch_mlp.gate_proj": (8, 256, 256),
            "model.layers.0.self_attn.q_proj": (64, 64),
        }
        config = {
            "num_hidden_layers": 1,
            "num_experts": 8,
            "_oq_use_budget_plan": True,
            "_oq_sensitivity_map": {"0": 0.01},
        }
        target, cap = _OQ_BPW_TARGETS[oq_level]
        plan = _build_quant_plan(
            named_shapes, config, oq_level, target_bpw=target, hard_cap_bpw=cap
        )
        boost = plan.boost_map.get("model.layers.0.mlp.switch_mlp.down_proj")
        assert boost is not None
        assert boost["bits"] == 4

    def test_glm_dsa_indexer_q8_is_seeded_outside_budget_cap(self):
        paths = [
            "model.layers.0.self_attn.indexer.wq_b",
            "model.layers.0.self_attn.indexer.wk",
            "model.layers.0.self_attn.indexer.weights_proj",
            "mtp.0.block.self_attn.indexer.wq_b",
            "mtp.0.block.self_attn.indexer.wk",
            "mtp.0.block.self_attn.indexer.weights_proj",
        ]
        named_shapes = {path: (64, 64) for path in paths}
        named_shapes["model.layers.0.mlp.switch_mlp.gate_proj"] = (8, 64, 64)
        config = {
            "model_type": "glm_moe_dsa",
            "num_hidden_layers": 1,
            "num_experts": 8,
            "_oq_use_budget_plan": True,
            "_oq_sensitivity_map": {"0": 0.0},
        }
        plan = _build_quant_plan(
            named_shapes,
            config,
            3.5,
            target_bpw=3.01,
            hard_cap_bpw=3.02,
        )
        for path in paths:
            assert plan.boost_map[path] == {
                "bits": 8,
                "group_size": 64,
                "mode": "affine",
            }

    def test_oq35_predicate_floor_for_expert_down_proj(self):
        """The non-budget predicate floor mirrors the oQ3.5 mandatory boost."""
        config = {
            "num_hidden_layers": 32,
            "num_experts": 8,
            "hidden_size": 1024,
        }
        result = universal_quant_predicate(
            "model.layers.5.mlp.switch_mlp.down_proj", None, config, 3.5
        )
        assert isinstance(result, dict)
        assert result["bits"] == 4

    @pytest.mark.parametrize("oq_level", [2.5, 2.7])
    def test_oq2x_predicate_keeps_routed_down_proj_at_base_without_plan(self, oq_level):
        """oQ2.5/oQ2.7 use budget-planned routed boosts."""
        config = {
            "num_hidden_layers": 32,
            "num_experts": 8,
            "hidden_size": 1024,
        }
        result = universal_quant_predicate(
            "model.layers.5.mlp.switch_mlp.down_proj", None, config, oq_level
        )
        assert result is True

    def test_bpw_targets_for_level_returns_none_for_minimal(self):
        assert _bpw_targets_for_level(8) is None

    def test_level_bits_covers_all_oq_levels(self):
        for level in OQ_LEVELS:
            assert level in _LEVEL_BITS

    def test_budget_plan_oq2_enabled(self):
        assert 2 in _OQ_BPW_TARGETS
        assert _bpw_targets_for_level(2) == (2.8, 3.0)

    def test_oq2_fractional_levels_use_routed_layer_boosts(self):
        for level in (2.5, 2.7):
            assert level in OQ_LEVELS
            assert level in _ROUTED_LAYER_BOOST_LEVELS
            assert level not in _LEVEL_EXPERT_DOWN_BOOST
        assert 2.8 not in OQ_LEVELS
        assert 2.8 not in _ROUTED_LAYER_BOOST_LEVELS

    def test_budget_plan_oq8_not_enabled(self):
        assert 8 not in _OQ_BPW_TARGETS

    def test_budget_plan_oq3_respects_cap(self):
        named_shapes = {
            "lm_head": (4096, 4096),
            "model.layers.0.self_attn.v_proj": (4096, 4096),
            "model.layers.0.self_attn.o_proj": (4096, 4096),
            "model.layers.1.mlp.down_proj": (4096, 14336),
            "model.layers.1.mlp.gate_proj": (14336, 4096),
            "model.layers.1.mlp.up_proj": (14336, 4096),
        }
        config = {"num_hidden_layers": 32, "_oq_use_budget_plan": True}
        plan = _build_quant_plan(
            named_shapes, config, 3, target_bpw=3.5, hard_cap_bpw=3.7
        )
        assert plan.effective_bpw <= 3.7

    @pytest.mark.parametrize(
        "oq_level,target,cap",
        [(3, 3.5, 3.7), (4, 4.6, 4.7), (5, 5.5, 5.7)],
    )
    def test_budget_plan_respects_level_cap(self, oq_level, target, cap):
        named_shapes = {
            "lm_head": (4096, 4096),
            "model.layers.0.self_attn.v_proj": (4096, 4096),
            "model.layers.0.self_attn.o_proj": (4096, 4096),
            "model.layers.1.mlp.down_proj": (4096, 14336),
            "model.layers.1.mlp.gate_proj": (14336, 4096),
            "model.layers.1.mlp.up_proj": (14336, 4096),
        }
        config = {"num_hidden_layers": 32, "_oq_use_budget_plan": True}
        plan = _build_quant_plan(
            named_shapes,
            config,
            oq_level,
            target_bpw=target,
            hard_cap_bpw=cap,
        )
        assert plan.effective_bpw <= cap

    def test_build_quant_plan_mandatory_lm_head(self):
        # lm_head is boosted before anything else, three bits over a 4-bit base
        named_shapes = {"lm_head": (4096, 32000)}
        for i in range(32):
            named_shapes[f"model.layers.{i}.self_attn.v_proj"] = (4096, 4096)
            named_shapes[f"model.layers.{i}.self_attn.q_proj"] = (4096, 4096)
            named_shapes[f"model.layers.{i}.mlp.gate_proj"] = (14336, 4096)
            named_shapes[f"model.layers.{i}.mlp.up_proj"] = (14336, 4096)
            named_shapes[f"model.layers.{i}.mlp.down_proj"] = (4096, 14336)
        config = {"num_hidden_layers": 32, "_oq_use_budget_plan": True}
        plan = _build_quant_plan(
            named_shapes, config, 4, target_bpw=4.6, hard_cap_bpw=4.7
        )
        assert "lm_head" in plan.boost_map
        assert plan.boost_map["lm_head"]["bits"] == 6

    def test_mandatory_head_bits_track_the_base_width(self):
        head = [
            _mandatory_head_bits("lm_head", 1, 100, b, False, False)
            for b in (2, 3, 4, 5, 6)
        ]
        assert head == [5, 6, 6, 8, 8]  # 7-bit is not a valid width
        # A tied embedding is also the head, but too large for three bits.
        assert _mandatory_head_bits("embed_tokens", 30, 100, 4, True, False) == 5
        assert _mandatory_head_bits("embed_tokens", 1, 100, 6, True, True) == 6
        # Large untied embeddings of dense models get one bit over the base.
        assert _mandatory_head_bits("embed_tokens", 30, 100, 2, False, False) == 3
        assert _mandatory_head_bits("embed_tokens", 30, 100, 6, False, False) == 6
        # Small embeddings, and MoE embeddings, stay at 8-bit.
        assert _mandatory_head_bits("embed_tokens", 1, 100, 4, False, False) == 8
        assert _mandatory_head_bits("embed_tokens", 30, 100, 4, False, True) == 8

    @staticmethod
    def _dense_shapes():
        shapes = {"lm_head": (2048, 4096)}
        for i in range(8):
            shapes[f"model.layers.{i}.self_attn.q_proj"] = (4096, 4096)
            shapes[f"model.layers.{i}.mlp.gate_proj"] = (14336, 4096)
            shapes[f"model.layers.{i}.mlp.up_proj"] = (14336, 4096)
            shapes[f"model.layers.{i}.mlp.down_proj"] = (4096, 14336)
        return shapes

    def test_dense_floor_lifts_two_bit_tensors_first(self):
        shapes = self._dense_shapes()
        config = {"num_hidden_layers": 8, "_oq_use_budget_plan": True}
        plan = _build_quant_plan(
            shapes, config, 2.5, target_bpw=3.1, hard_cap_bpw=3.3
        )
        assert plan.effective_bpw <= 3.3
        layers = [p for p in shapes if p != "lm_head"]
        assert min(plan.boost_map.get(p, {"bits": 2})["bits"] for p in layers) >= 3

    def test_dense_floor_uses_default_group_when_128_does_not_divide(self):
        # Group 128 cannot split a 960-wide input, so it would export unquantized.
        shapes = {"lm_head": (2048, 960)}
        for i in range(8):
            shapes[f"model.layers.{i}.self_attn.q_proj"] = (960, 960)
            shapes[f"model.layers.{i}.mlp.down_proj"] = (960, 2560)
        config = {"num_hidden_layers": 8, "_oq_use_budget_plan": True}
        plan = _build_quant_plan(
            shapes, config, 2.5, target_bpw=3.1, hard_cap_bpw=3.3
        )
        q = plan.boost_map["model.layers.0.self_attn.q_proj"]
        down = plan.boost_map["model.layers.0.mlp.down_proj"]
        assert (q["bits"], q["group_size"]) == (3, 64)
        assert (down["bits"], down["group_size"]) == (3, 128)

    def test_dense_floor_skips_models_with_passthrough_experts(self):
        # Experts kept in source precision never reach the budget, but the
        # config still marks the model as MoE.
        config = {"num_hidden_layers": 8, "_oq_use_budget_plan": True}
        config["num_local_experts"] = 8
        plan = _build_quant_plan(
            self._dense_shapes(), config, 2.5, target_bpw=3.1, hard_cap_bpw=3.3
        )
        assert all(b.get("group_size") != 128 for b in plan.boost_map.values())

    @pytest.mark.parametrize(
        "projection,target,cap,expected",
        [
            ("self_attn.q_proj", 4.5, 4.53, {7: 5}),
            ("mlp.down_proj", 4.6, 4.7, {7: 6, 6: 6}),
        ],
    )
    def test_capped_dense_boosts_go_to_the_most_sensitive_layers(
        self, projection, target, cap, expected
    ):
        config = {
            "num_hidden_layers": 8,
            "layer_types": (["sliding_attention"] * 3 + ["full_attention"]) * 2,
            "_oq_use_budget_plan": True,
            "_oq_sensitivity_map": {str(i): float(i + 1) for i in range(8)},
        }
        plan = _build_quant_plan(
            self._dense_shapes(), config, 4, target_bpw=target, hard_cap_bpw=cap
        )
        assert {
            path: boost["bits"]
            for path, boost in plan.boost_map.items()
            if path.endswith(projection)
        } == {f"model.layers.{i}.{projection}": bits for i, bits in expected.items()}

    def test_moe_always_on_tensors_climb_together(self):
        shapes = {"lm_head": (2000, 2048)}
        for i in range(8):
            shapes[f"model.layers.{i}.self_attn.q_proj"] = (2048, 2048)
            shapes[f"model.layers.{i}.self_attn.o_proj"] = (2048, 2048)
            shapes[f"model.layers.{i}.mlp.switch_mlp.down_proj"] = (64, 2048, 1024)
        config = {
            "num_hidden_layers": 8,
            "_oq_use_budget_plan": True,
            "_oq_sensitivity_map": {str(i): float(8 - i) for i in range(8)},
        }
        plan = _build_quant_plan(
            shapes, config, 3, target_bpw=3.5, hard_cap_bpw=3.7
        )
        assert plan.effective_bpw <= 3.7
        attention = [p for p in shapes if "self_attn" in p]
        # Spread over every attention tensor, not 8-bit next to base 3-bit.
        assert min(plan.boost_map.get(p, {"bits": 3})["bits"] for p in attention) > 3
        experts = [p for p in shapes if "switch_mlp" in p]
        assert all(p not in plan.boost_map for p in experts)

    def test_build_quant_plan_sensitivity_driven(self):
        # Sensitive layers get more bits, insensitive get fewer
        named_shapes = {"lm_head": (4096, 32000)}
        for i in range(32):
            named_shapes[f"model.layers.{i}.self_attn.v_proj"] = (4096, 4096)
            named_shapes[f"model.layers.{i}.self_attn.q_proj"] = (4096, 4096)
            named_shapes[f"model.layers.{i}.mlp.gate_proj"] = (14336, 4096)
            named_shapes[f"model.layers.{i}.mlp.up_proj"] = (14336, 4096)
            named_shapes[f"model.layers.{i}.mlp.down_proj"] = (4096, 14336)
        sensitivity = {"0": 0.05, "1": 0.003, "31": 0.002}
        config = {
            "num_hidden_layers": 32,
            "_oq_use_budget_plan": True,
            "_oq_sensitivity_map": sensitivity,
        }
        plan = _build_quant_plan(
            named_shapes, config, 4, target_bpw=4.6, hard_cap_bpw=4.7
        )
        # L0 (highest sensitivity) should get boosted
        l0_boosts = [k for k in plan.boost_map if "layers.0." in k]
        assert len(l0_boosts) > 0
        # L0 should get more bits than L1 (if L1 boosted at all)
        l0_bits = max(plan.boost_map[k]["bits"] for k in l0_boosts)
        l1_boosts = [k for k in plan.boost_map if "layers.1." in k]
        if l1_boosts:
            l1_bits = max(plan.boost_map[k]["bits"] for k in l1_boosts)
            assert l0_bits >= l1_bits

    def test_build_quant_plan_skips_routed_experts(self):
        # Routed experts should never be boosted
        named_shapes = {
            "lm_head": (4096, 32000),
            "model.layers.0.self_attn.v_proj": (4096, 4096),
            "model.layers.0.mlp.switch_mlp.gate_proj": (256, 512, 4096),
            "model.layers.0.mlp.switch_mlp.up_proj": (256, 512, 4096),
        }
        config = {
            "num_hidden_layers": 32,
            "_oq_use_budget_plan": True,
            "_oq_sensitivity_map": {"0": 0.05},
        }
        plan = _build_quant_plan(
            named_shapes, config, 4, target_bpw=4.6, hard_cap_bpw=4.7
        )
        for k in plan.boost_map:
            assert "switch_mlp" not in k

    @pytest.mark.parametrize("oq_level", [2.5, 2.7])
    def test_oq2x_boosts_routed_down_proj_by_layer_sensitivity(self, oq_level):
        """oQ2.5/oQ2.7 boost routed projections by whole layer modules."""
        named_shapes = {}
        for i in range(2):
            named_shapes[f"model.layers.{i}.ffn.switch_mlp.gate_proj"] = (8, 64, 64)
            named_shapes[f"model.layers.{i}.ffn.switch_mlp.up_proj"] = (8, 64, 64)
            named_shapes[f"model.layers.{i}.ffn.switch_mlp.down_proj"] = (8, 64, 64)
        config = {
            "num_hidden_layers": 2,
            "_oq_use_budget_plan": True,
            "_oq_sensitivity_map": {"0": 1.0, "1": 0.1},
        }
        plan = _build_quant_plan(
            named_shapes, config, oq_level, target_bpw=2.65, hard_cap_bpw=2.7
        )
        assert plan.boost_map["model.layers.0.ffn.switch_mlp.down_proj"]["bits"] == 3
        assert "model.layers.1.ffn.switch_mlp.down_proj" not in plan.boost_map

    @pytest.mark.parametrize("oq_level", [2.5, 2.7])
    def test_oq2x_boosts_gate_up_pair_after_routed_down_proj(self, oq_level):
        """After routed w2/down_proj, oQ2.5/oQ2.7 boost gate+up as a pair."""
        named_shapes = {
            "model.layers.0.ffn.switch_mlp.gate_proj": (8, 64, 64),
            "model.layers.0.ffn.switch_mlp.up_proj": (8, 64, 64),
            "model.layers.0.ffn.switch_mlp.down_proj": (8, 64, 64),
        }
        config = {
            "num_hidden_layers": 1,
            "_oq_use_budget_plan": True,
            "_oq_sensitivity_map": {"0": 1.0},
        }
        plan = _build_quant_plan(
            named_shapes, config, oq_level, target_bpw=3.4, hard_cap_bpw=3.6
        )
        assert plan.boost_map["model.layers.0.ffn.switch_mlp.down_proj"]["bits"] == 3
        assert plan.boost_map["model.layers.0.ffn.switch_mlp.gate_proj"]["bits"] == 3
        assert plan.boost_map["model.layers.0.ffn.switch_mlp.up_proj"]["bits"] == 3

    @pytest.mark.parametrize("oq_level", [2.5, 2.7])
    def test_oq2x_prioritizes_dense_greedy_before_routed_fallback(self, oq_level):
        """oQ2.5/oQ2.7 spend target budget on dense sensitivity first."""
        named_shapes = {
            "model.layers.0.ffn.switch_mlp.down_proj": (8, 64, 64),
            "model.layers.0.mlp.gate_proj": (8, 64, 64),
        }
        config = {
            "num_hidden_layers": 2,
            "_oq_use_budget_plan": True,
            "_oq_sensitivity_map": {"0": 1.0, "1": 0.1},
        }
        plan = _build_quant_plan(
            named_shapes, config, oq_level, target_bpw=3.0, hard_cap_bpw=3.01
        )
        assert plan.boost_map["model.layers.0.mlp.gate_proj"]["bits"] == 3
        assert "model.layers.0.ffn.switch_mlp.down_proj" not in plan.boost_map

    def test_oq2_budget_plan_respects_cap(self):
        """oQ2 with budget plan should stay within hard cap."""
        named_shapes = {"lm_head": (4096, 32000)}
        for i in range(32):
            named_shapes[f"model.layers.{i}.self_attn.v_proj"] = (4096, 4096)
            named_shapes[f"model.layers.{i}.self_attn.q_proj"] = (4096, 4096)
            named_shapes[f"model.layers.{i}.mlp.gate_proj"] = (14336, 4096)
            named_shapes[f"model.layers.{i}.mlp.up_proj"] = (14336, 4096)
            named_shapes[f"model.layers.{i}.mlp.down_proj"] = (4096, 14336)
        sensitivity = {str(i): 0.1 / (i + 1) for i in range(32)}
        config = {
            "num_hidden_layers": 32,
            "_oq_use_budget_plan": True,
            "_oq_sensitivity_map": sensitivity,
        }
        plan = _build_quant_plan(
            named_shapes, config, 2, target_bpw=2.8, hard_cap_bpw=3.0
        )
        assert plan.effective_bpw <= 3.0
        assert plan.boost_map

    def test_oq2_moe_protection_floor(self):
        """oQ2 MoE: protection floor boosts attention, experts stay 2bit."""
        named_shapes = {"lm_head": (4096, 32000)}
        n_layers = 52
        n_experts = 64
        for i in range(n_layers):
            named_shapes[f"model.layers.{i}.self_attn.v_proj"] = (1024, 4096)
            named_shapes[f"model.layers.{i}.self_attn.q_proj"] = (4096, 4096)
            named_shapes[f"model.layers.{i}.self_attn.k_proj"] = (1024, 4096)
            named_shapes[f"model.layers.{i}.self_attn.o_proj"] = (4096, 1024)
        for i in range(n_layers):
            for e in range(n_experts):
                named_shapes[f"model.layers.{i}.mlp.experts.{e}.down_proj"] = (
                    4096,
                    1024,
                )
                named_shapes[f"model.layers.{i}.mlp.experts.{e}.up_proj"] = (1024, 4096)
                named_shapes[f"model.layers.{i}.mlp.experts.{e}.gate_proj"] = (
                    1024,
                    4096,
                )
        sensitivity = {str(i): 0.1 / (i + 1) for i in range(n_layers)}
        config = {
            "num_hidden_layers": n_layers,
            "_oq_use_budget_plan": True,
            "_oq_sensitivity_map": sensitivity,
        }
        plan = _build_quant_plan(
            named_shapes, config, 2, target_bpw=2.8, hard_cap_bpw=3.0
        )
        assert plan.effective_bpw <= 3.0
        # Attention tensors should be boosted via protection floor
        attn_boosts = [k for k in plan.boost_map if "self_attn" in k]
        assert len(attn_boosts) > 0, "Expected attention protection floor boosts"
        # Routed experts should NOT be boosted
        expert_boosts = [k for k in plan.boost_map if "experts" in k]
        assert len(expert_boosts) == 0, "Routed experts should stay at base bits"

    def test_oq2_moe_protection_floor_switch_mlp(self):
        """oQ2 MoE with switch_mlp naming: experts stay 2bit, attention boosted."""
        named_shapes = {"lm_head": (4096, 32000)}
        n_layers = 52
        for i in range(n_layers):
            named_shapes[f"backbone.layers.{i}.mixer.q_proj"] = (4096, 2688)
            named_shapes[f"backbone.layers.{i}.mixer.k_proj"] = (1024, 2688)
            named_shapes[f"backbone.layers.{i}.mixer.v_proj"] = (1024, 2688)
            named_shapes[f"backbone.layers.{i}.mixer.in_proj"] = (10304, 2688)
            named_shapes[f"backbone.layers.{i}.mixer.out_proj"] = (2688, 4096)
            named_shapes[f"backbone.layers.{i}.mixer.shared_experts.up_proj"] = (
                3712,
                2688,
            )
            named_shapes[f"backbone.layers.{i}.mixer.shared_experts.down_proj"] = (
                2688,
                3712,
            )
        for i in range(n_layers):
            named_shapes[f"backbone.layers.{i}.mixer.switch_mlp.fc1"] = (
                128,
                1856,
                2688,
            )
            named_shapes[f"backbone.layers.{i}.mixer.switch_mlp.fc2"] = (
                128,
                2688,
                1856,
            )
        sensitivity = {str(i): 0.1 / (i + 1) for i in range(n_layers)}
        config = {
            "num_hidden_layers": n_layers,
            "_oq_use_budget_plan": True,
            "_oq_sensitivity_map": sensitivity,
        }
        plan = _build_quant_plan(
            named_shapes, config, 2, target_bpw=2.8, hard_cap_bpw=3.0
        )
        assert (
            plan.effective_bpw >= 2.7
        ), f"Expected bpw >= 2.7, got {plan.effective_bpw:.2f}"
        assert plan.effective_bpw <= 3.0
        # Attention should be boosted via protection floor
        attn_boosts = [k for k in plan.boost_map if "q_proj" in k or "v_proj" in k]
        assert len(attn_boosts) > 0, "Expected attention protection floor boosts"
        # switch_mlp experts should NOT be boosted
        expert_boosts = [k for k in plan.boost_map if "switch_mlp" in k]
        assert len(expert_boosts) == 0, "Routed experts should stay at base bits"


# =============================================================================
# Test _forward_layer tuple unwrapping
# =============================================================================


class TestForwardLayer:
    """Test _forward_layer tuple unwrapping for Gemma4/Hunyuan-style models."""

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    def test_returns_tensor_when_block_returns_tensor(self):
        tensor = mx.ones((2, 4, 8))
        block = lambda x, mask=None, cache=None: x * 2
        result = _forward_layer(block, tensor, None, None)
        assert isinstance(result, mx.array)
        assert result.shape == (2, 4, 8)

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    def test_unwraps_3tuple_gemma4_style(self):
        tensor = mx.ones((2, 4, 8))
        block = lambda x, mask=None, cache=None: (x * 2, None, 0)
        result = _forward_layer(block, tensor, None, None)
        assert isinstance(result, mx.array)
        assert result.shape == (2, 4, 8)

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    def test_unwraps_2tuple_hunyuan_style(self):
        tensor = mx.ones((2, 4, 8))
        block = lambda x, mask=None, cache=None: (x * 2, None)
        result = _forward_layer(block, tensor, None, None)
        assert isinstance(result, mx.array)
        assert result.shape == (2, 4, 8)

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    def test_returns_none_when_the_block_fails(self):
        def bad_block(*args, **kwargs):
            raise TypeError("unsupported")

        result = _forward_layer(bad_block, mx.ones((2, 4)), None, None)
        assert result is None

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    def test_binds_arguments_by_name(self):
        """Position ids must not land in an unrelated 4th parameter."""
        seen = []

        def block(x, mask=None, cache=None, offset=0):
            seen.append((mask, cache, offset))
            return x

        _forward_layer(block, mx.ones((2, 4, 8)), "mask", mx.zeros((2, 4)))
        assert seen == [("mask", None, 0)]

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    def test_failing_block_runs_once(self):
        """A retry after a failed call would feed the capture wrappers twice."""
        calls = []

        def block(x, mask=None, cache=None):
            calls.append(mask)
            raise ValueError("failed after the first projection")

        assert _forward_layer(block, mx.ones((2, 4, 8)), "mask", None) is None
        assert calls == ["mask"]

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    def test_fallback_signature_with_tuple(self):
        tensor = mx.ones((2, 4, 8))

        def block_only_one_arg(x):
            return (x * 3, {"cache": True})

        result = _forward_layer(block_only_one_arg, tensor, None, None)
        assert isinstance(result, mx.array)

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    def test_glm_state_signature_returns_aux(self):
        tensor = mx.ones((2, 4, 8))
        seen = []

        def glm_block(x, mask, cache, prev_topk):
            seen.append((mask, cache, prev_topk))
            return x + 1, "next_topk"

        state = {"kind": "glm_moe_dsa", "prev_topk_indices": "prev_topk"}
        result, aux = _forward_layer_result(glm_block, tensor, "mask", state)

        assert isinstance(result, mx.array)
        assert aux == "next_topk"
        assert seen == [("mask", None, "prev_topk")]


    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    def test_failed_signature_probe_does_not_retain_block(self):
        # Streaming calibration frees each layer by reference count. A failed
        # probe kept with its traceback forms a cycle that holds the block.
        import gc
        import weakref

        class Block(nn.Module):
            def __call__(self, x, mask=None, cache=None):
                return x * 2

        gc.disable()
        try:
            block = Block()
            ref = weakref.ref(block)
            result, _ = _forward_layer_result(block, mx.ones((2, 4)), None, None)
            assert isinstance(result, mx.array)
            del block
            assert ref() is None
        finally:
            gc.enable()


@pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
class TestGemma4StatefulLayerForward:
    @staticmethod
    def _tiny_model(backend: str, dense: bool = False):
        common = {
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "global_head_dim": 8,
            "vocab_size": 32,
            "vocab_size_per_layer_input": 32,
            "hidden_size_per_layer_input": 4,
            "num_kv_shared_layers": 1,
            "sliding_window": 8,
            "sliding_window_pattern": 2,
            "layer_types": ["sliding_attention", "sliding_attention"],
            "use_double_wide_mlp": False,
        }
        if dense:
            # 31B-like: no shared KV or per-layer inputs, a window shorter
            # than the prompt.
            common.update(
                hidden_size_per_layer_input=0,
                num_kv_shared_layers=0,
                sliding_window=2,
                layer_types=["sliding_attention", "full_attention"],
            )
        if backend == "mlx_vlm":
            config_module = pytest.importorskip("mlx_vlm.models.gemma4.config")
            language_module = pytest.importorskip("mlx_vlm.models.gemma4.language")
            config = config_module.TextConfig(**common)
            return language_module.Gemma4TextModel(config)

        gemma4_text = pytest.importorskip("mlx_lm.models.gemma4_text")
        config = gemma4_text.ModelArgs(**common)
        return gemma4_text.Gemma4TextModel(config)

    @pytest.mark.parametrize("dense", [False, True], ids=["shared-kv", "dense"])
    @pytest.mark.parametrize("backend", ["mlx_vlm", "mlx_lm"])
    def test_manual_layer_walk_matches_native_forward(self, backend, dense):
        model = self._tiny_model(backend, dense)
        tokens = mx.array([[1, 2, 3]])

        expected = model(tokens)
        raw_inputs = model.embed_tokens(tokens)
        hidden, masks, state = _prepare_layer_inputs(
            model, model.layers, tokens, raw_inputs
        )

        assert state["kind"] == "gemma4_shared_kv"
        assert state["previous_kvs"] == ([0, 1] if dense else [0, 0])
        for layer_idx, layer in enumerate(model.layers):
            hidden, aux = _forward_layer_result(
                layer,
                hidden,
                masks[layer_idx],
                state,
                layer_idx=layer_idx,
            )
            _commit_layer_forward_aux(state, layer_idx, aux)
        actual = model.norm(hidden)
        mx.eval(expected, actual)

        np.testing.assert_allclose(
            np.asarray(actual.astype(mx.float32)),
            np.asarray(expected.astype(mx.float32)),
            rtol=1e-5,
            atol=1e-5,
        )

    def test_imatrix_and_sensitivity_cover_shared_kv_tail(self, monkeypatch):
        from omlx import oq as oq_module

        model = self._tiny_model("mlx_vlm")
        tokens = mx.array([[1, 2, 3], [3, 2, 1]])
        monkeypatch.setattr(
            oq_module,
            "_load_calibration_data",
            lambda *_args, **_kwargs: tokens,
        )

        config = {
            "model_type": "gemma4",
            "text_config": {
                "model_type": "gemma4_text",
                "hidden_size": 16,
                "num_hidden_layers": 2,
                "num_key_value_heads": 1,
                "num_kv_shared_layers": 1,
                "hidden_size_per_layer_input": 4,
                "head_dim": 8,
                "global_head_dim": 8,
                "layer_types": ["sliding_attention", "sliding_attention"],
            },
        }
        entries, metadata = _collect_imatrix_from_model(
            model,
            tokenizer=None,
            config=config,
            calib_dataset="test",
            num_samples=2,
            seq_length=3,
        )

        assert metadata["processed_samples"] == 2
        assert "layers.0.self_attn.k_proj" in entries
        assert "layers.1.self_attn.q_proj" in entries
        assert "layers.1.self_attn.o_proj" in entries
        assert "layers.1.mlp.down_proj" in entries
        assert "layers.1.per_layer_projection" in entries
        assert "layers.1.self_attn.k_proj" not in entries

        sensitivity = _measure_sensitivity_from_model(
            model,
            tokenizer=None,
            config=config,
            oq_level=4,
            calib_dataset="test",
            num_samples=2,
            seq_length=3,
        )
        assert set(sensitivity) == {0, 1}

    def test_imatrix_stops_when_a_round_reaches_no_new_expert(self, monkeypatch):
        model = self._tiny_model("mlx_vlm")
        tokens = mx.array([[1, 2, 3]] * 8)
        monkeypatch.setattr(
            oq, "_load_calibration_data", lambda *_args, **_kwargs: tokens
        )
        unseen = {0: 8, 1: 5, 2: 3}

        def coverage(entries):
            entry = entries.get("layers.0.self_attn.q_proj")
            rows = 0 if entry is None else int(np.sum(entry.counts)) // 3
            return {
                "has_expert_counts": True,
                "zero_count_experts": unseen.get(rows, 2),
                "p05_count": 100.0,
            }

        monkeypatch.setattr(oq, "_imatrix_expert_coverage_stats", coverage)
        config = {
            "model_type": "gemma4",
            "text_config": {
                "model_type": "gemma4_text",
                "hidden_size": 16,
                "num_hidden_layers": 2,
                "num_key_value_heads": 1,
                "num_kv_shared_layers": 1,
                "hidden_size_per_layer_input": 4,
                "head_dim": 8,
                "global_head_dim": 8,
                "layer_types": ["sliding_attention", "sliding_attention"],
            },
        }
        _, metadata = _collect_imatrix_from_model(
            model,
            tokenizer=None,
            config=config,
            calib_dataset="test",
            num_samples=1,
            seq_length=3,
        )

        assert metadata["adaptive_max_samples"] == 8
        assert metadata["processed_samples"] == 4

    def test_vlm_wrapper_uses_nested_text_model_as_layer_owner(self):
        text_model = self._tiny_model("mlx_vlm")

        class LanguageModel:
            model = text_model

            @property
            def layers(self):
                return self.model.layers

        class VlmConfig:
            model_type = "gemma4"

        class VlmWrapper:
            config = VlmConfig()
            language_model = LanguageModel()

            @property
            def layers(self):
                return self.language_model.layers

        model = VlmWrapper()
        tokens = mx.array([[1, 2, 3]])
        inputs = text_model.embed_tokens(tokens)
        _, _, state = _prepare_layer_inputs(model, model.layers, tokens, inputs)

        assert state["kind"] == "gemma4_shared_kv"
        assert state["previous_kvs"] == [0, 0]

    def test_noncausal_layer_inputs_drop_every_mask(self):
        """Decision 3.0 calibrates with the non-causal attention it serves with."""
        tokens = mx.array([[1, 2, 3, 4]])
        inputs = mx.zeros((1, 4, 8))
        layers = [object(), object(), object()]
        out, masks, positions = _prepare_layer_inputs(
            object(), layers, tokens, inputs, noncausal=True
        )
        assert out is inputs
        assert masks == [None, None, None]
        assert positions.tolist() == [[0, 1, 2, 3]]

    def test_cache_signature_tracks_gemma4_layer_walks(self, tmp_path):
        common = {
            "model_type": "gemma4",
            "text_config": {
                "model_type": "gemma4_text",
                "num_hidden_layers": 35,
            },
        }
        e2b = {
            **common,
            "text_config": {
                **common["text_config"],
                "num_kv_shared_layers": 20,
                "hidden_size_per_layer_input": 256,
            },
        }
        dense = {
            **common,
            "text_config": {
                **common["text_config"],
                "num_kv_shared_layers": 0,
                "hidden_size_per_layer_input": 0,
            },
        }

        kwargs = {
            "num_samples": 128,
            "seq_length": 512,
            "calib_dataset": "test",
        }
        e2b_signature = _source_imatrix_signature(tmp_path, e2b, **kwargs)
        dense_signature = _source_imatrix_signature(tmp_path, dense, **kwargs)

        assert e2b_signature["layer_walk"] == "gemma4_shared_kv_v1"
        assert dense_signature["layer_walk"] == "native_inputs_v1"


def _tiny_vlm_model(path, config):
    """Build a weightless mlx-vlm model the way oQ's VLM calibration route does."""
    from mlx_vlm.utils import get_model_and_args, update_module_configs

    from omlx.utils.model_loading import maybe_apply_pre_load_patches

    path.mkdir(exist_ok=True)
    (path / "config.json").write_text(json.dumps(config))
    maybe_apply_pre_load_patches(str(path), for_vlm=True)
    cfg = json.loads(json.dumps(config))
    model_class, _ = get_model_and_args(config=cfg, model_path=path)
    for key in ("text_config", "vision_config", "audio_config"):
        cfg.setdefault(key, {})
    model_config = update_module_configs(
        model_class.ModelConfig.from_dict(cfg),
        model_class,
        cfg,
        ["text", "vision", "perceiver", "projector", "audio"],
    )
    model = model_class.Model(model_config)
    model.eval()
    return model


@pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
class TestCalibrationWalkMatchesNativeForward:
    """The oQe walk calls every decoder block itself. Each projection must see
    what the model's own cached forward feeds it."""

    @staticmethod
    def _qwen3_5(path):
        text = {
            "model_type": "qwen3_5_text",
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "linear_num_value_heads": 4,
            "linear_num_key_heads": 2,
            # The gated-delta Metal kernel needs a key head dim of 32.
            "linear_key_head_dim": 32,
            "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4,
            "full_attention_interval": 4,
            "rms_norm_eps": 1e-6,
            "vocab_size": 128,
            "max_position_embeddings": 256,
            "tie_word_embeddings": False,
            "layer_types": ["linear_attention"] * 3 + ["full_attention"],
            "rope_parameters": {
                "rope_type": "default",
                "mrope_section": [2, 1, 1],
                "rope_theta": 10000,
                "partial_rotary_factor": 1.0,
            },
        }
        vision = {
            "model_type": "qwen3_5",
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "out_hidden_size": 32,
            "num_heads": 4,
            "patch_size": 14,
            "in_channels": 3,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "num_position_embeddings": 16,
            "deepstack_visual_indexes": [],
        }
        config = {
            "model_type": "qwen3_5",
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "text_config": text,
            "vision_config": vision,
        }
        mx.random.seed(11)
        model = _tiny_vlm_model(path, config)
        language_model = model.language_model

        def forward(tokens):
            return language_model(tokens, cache=language_model.make_cache()).logits

        return model, config, forward, 32

    @staticmethod
    def _muse_glimmer(path):
        text = {
            "model_type": "muse_glimmer_text",
            "vocab_size": 128,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "max_position_embeddings": 256,
            "sliding_window": 8,
            "layer_types": ["sliding_attention", "full_attention"],
            "layer_rope_theta": [10000.0, 0],
        }
        vision = {
            "hidden_size": 8,
            "intermediate_size": 16,
            "num_attention_heads": 2,
            "num_hidden_layers": 2,
            "patch_size": 2,
            "patch_temporal": 2,
            "merge_size": 2,
            "pos_emb_height": 4,
            "pos_emb_width": 4,
            "max_position_embeddings": 16,
            "layer_types": ["window_attention", "full_attention"],
        }
        config = {
            "model_type": "muse_glimmer",
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "text_config": text,
            "vision_config": vision,
            "image_token_id": 7,
            "video_token_id": 6,
            "out_hidden_size": 32,
            "projector_hidden_size": 16,
        }
        mx.random.seed(17)
        model = _tiny_vlm_model(path, config)
        model.set_dtype(mx.bfloat16)
        language_model = model.language_model

        def forward(tokens):
            return language_model(tokens, cache=language_model.make_cache()).logits

        return model, config, forward, 32

    @staticmethod
    def _deepseek_v4(path):
        from omlx.patches.deepseek_v4 import apply_deepseek_v4_patch
        from tests.test_deepseek_v4_dspark import _tiny_config

        apply_deepseek_v4_patch()
        import mlx_lm.models.deepseek_v4 as dsv4

        args = _tiny_config(dsv4)
        args.num_nextn_predict_layers = 0
        # Compressed layers, with a window shorter than the prompt.
        args.compress_ratios = [4, 4, 4, 0, 0, 0]
        args.num_hash_layers = 1
        args.sliding_window = 16
        mx.random.seed(4)
        model = dsv4.Model(args)
        model.eval()

        def forward(tokens):
            return model(tokens, cache=model.make_cache())

        return model, {**vars(args), "model_type": "deepseek_v4"}, forward, 64

    @staticmethod
    def _tiny_lm(model_type, config):
        import importlib

        from mlx_lm.models.cache import make_prompt_cache

        module = importlib.import_module(f"mlx_lm.models.{model_type}")
        config = {**config, "model_type": model_type}
        mx.random.seed(7)
        model = module.Model(module.ModelArgs.from_dict(config))
        model.eval()

        def forward(tokens):
            return model(tokens, cache=make_prompt_cache(model))

        return model, config, forward, 32

    # MLA layers in the DeepSeek V3 style, which read the mask with mx.where.
    _MLA = {
        "vocab_size": 128,
        "hidden_size": 64,
        "intermediate_size": 128,
        "moe_intermediate_size": 32,
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "n_shared_experts": 1,
        "n_routed_experts": 4,
        "routed_scaling_factor": 1.0,
        "kv_lora_rank": 16,
        "q_lora_rank": 32,
        "qk_rope_head_dim": 8,
        "v_head_dim": 16,
        "qk_nope_head_dim": 16,
        "topk_method": "noaux_tc",
        "scoring_func": "sigmoid",
        "norm_topk_prob": True,
        "n_group": 1,
        "topk_group": 1,
        "num_experts_per_tok": 2,
        "moe_layer_freq": 1,
        "first_k_dense_replace": 1,
        "max_position_embeddings": 256,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "rope_scaling": None,
        "attention_bias": False,
    }

    def _deepseek_v3(self, path):
        return self._tiny_lm("deepseek_v3", self._MLA)

    def _kimi_k3(self, path):
        # Attention-residual blocks thread state from layer to layer.
        config = {
            **self._MLA,
            "num_hidden_layers": 4,
            "num_experts": 4,
            "num_experts_per_token": 2,
            "num_shared_experts": 1,
            "num_expert_group": 1,
            "routed_expert_hidden_size": 32,
            "attn_res_block_size": 2,
            "linear_attn_config": {
                "kda_layers": [1, 2, 3],
                "full_attn_layers": [4],
                "num_heads": 4,
                "head_dim": 16,
                "short_conv_kernel_size": 4,
            },
        }
        return self._tiny_lm("kimi_k3", config)

    def _ministral3(self, path):
        # Llama 4 attention scaling, and a window shorter than the prompt.
        config = {
            "vocab_size": 128,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 256,
            "tie_word_embeddings": False,
            "sliding_window": 8,
            "layer_types": ["sliding_attention", "full_attention"] * 2,
            "rope_parameters": {
                "rope_theta": 10000.0,
                "rope_type": "default",
                "llama_4_scaling_beta": 0.1,
                "original_max_position_embeddings": 8,
            },
        }
        return self._tiny_lm("ministral3", config)

    # Plain attention stack: 4 layers alternating sliding and full attention.
    _DENSE = {
        "vocab_size": 128,
        "hidden_size": 64,
        "intermediate_size": 64,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 256,
        "rope_theta": 10000.0,
        "tie_word_embeddings": False,
        "sliding_window": 8,
    }

    def _gpt_oss(self, path):
        # The model lists the layer types; no layer carries a sliding flag.
        config = {
            **self._DENSE,
            "num_hidden_layers": 2,
            "num_local_experts": 4,
            "num_experts_per_tok": 2,
            "rope_scaling": None,
            "layer_types": ["sliding_attention", "full_attention"],
        }
        return self._tiny_lm("gpt_oss", config)

    def _gemma3_text(self, path):
        # Embeddings scaled by sqrt(hidden_size) before the first layer.
        config = {**self._DENSE, "num_hidden_layers": 2, "sliding_window_pattern": 2}
        return self._tiny_lm("gemma3_text", config)

    @pytest.mark.parametrize(
        "family",
        [
            "qwen3_5",
            "muse_glimmer",
            "deepseek_v4",
            "deepseek_v3",
            "kimi_k3",
            "ministral3",
            "gpt_oss",
            "gemma3_text",
        ],
    )
    def test_imatrix_matches_native_forward(self, family, tmp_path, monkeypatch):
        from omlx import oq as oq_module

        model, config, forward, length = getattr(self, f"_{family}")(tmp_path)
        # Two rows: the fused MRoPE kernel reads one position row per batch row.
        tokens = (mx.arange(2 * length).reshape(2, length) * 7 % 32).astype(mx.int32)

        native = OQImatrixCollector()
        native.install(model)
        try:
            mx.eval(forward(tokens))
        finally:
            native.restore(model)
        monkeypatch.setattr(
            oq_module, "_load_calibration_data", lambda *_args, **_kwargs: tokens
        )
        walk, _ = _collect_imatrix_from_model(
            model,
            object(),
            config,
            calib_dataset=oq_module._OQE_CALIB_DATASET,
            num_samples=2,
            seq_length=length,
        )

        names = {name for name in native.entries if "lm_head" not in name}
        assert names and names <= set(walk)
        for name in sorted(names):
            expected = native.entries[name].in_sum2
            error = np.abs(walk[name].in_sum2 - expected).max()
            assert error <= 1e-3 * np.abs(expected).max(), name
            assert np.array_equal(walk[name].counts, native.entries[name].counts)

    @pytest.mark.parametrize(
        "family",
        ["deepseek_v3", "kimi_k3", "gpt_oss", "gemma3_text", "qwen3_5", "muse_glimmer"],
    )
    def test_sensitivity_scores_every_layer(self, family, tmp_path, monkeypatch):
        model, config, _, length = getattr(self, f"_{family}")(tmp_path)
        tokens = (mx.arange(2 * length).reshape(2, length) * 7 % 32).astype(mx.int32)
        monkeypatch.setattr(oq, "_load_calibration_data", lambda *a, **k: tokens)
        moe = oq._config_expects_moe_expert_counts(config)
        layers = range(len(_find_model_layers(model)[1]))

        scores = _measure_sensitivity_from_model(
            model, object(), config, 6, hadamard=moe
        )

        assert sorted(scores) == list(layers)
        assert all(np.isfinite(v) and v > 0 for v in scores.values())
        routed = config.get("_oq_routed_sensitivity_map")
        assert (routed is not None) == moe
        if moe:
            assert any(v > 0 for v in routed.values())

    def test_deepseek_v4_bf16_sensitivity_at_release_head_widths(self, monkeypatch):
        apply_deepseek_v4_patch()
        dsv4 = sys.modules["mlx_lm.models.deepseek_v4"]
        args = dsv4.ModelArgs(
            vocab_size=64,
            hidden_size=64,
            intermediate_size=64,
            moe_intermediate_size=16,
            num_hidden_layers=2,
            num_attention_heads=64,
            num_key_value_heads=1,
            n_shared_experts=1,
            n_routed_experts=4,
            num_experts_per_tok=2,
            num_hash_layers=0,
            q_lora_rank=32,
            qk_rope_head_dim=64,
            head_dim=512,
            o_groups=8,
            o_lora_rank=32,
            index_n_heads=4,
            index_head_dim=64,
            index_topk=4,
            sliding_window=8,
            compress_ratios=[4, 4],
        )
        mx.random.seed(0)
        model = dsv4.Model(args)
        model.set_dtype(mx.bfloat16)
        tokens = (mx.arange(64).reshape(2, 32) % 60 + 1).astype(mx.int32)
        monkeypatch.setattr(oq, "_load_calibration_data", lambda *a, **k: tokens)
        config = {"model_type": "deepseek_v4", "n_routed_experts": 4}

        scores = _measure_sensitivity_from_model(model, object(), config, 3)

        assert sorted(scores) == [0, 1]
        assert all(np.isfinite(v) and v > 0 for v in scores.values())


# =============================================================================
# Test _LazyTensorIndex
# =============================================================================


def _write_safetensors(path, tensors):
    """Write a minimal safetensors file from {name: np.ndarray} dict.

    Values can be np.ndarray (auto-dtype) or (raw_bytes, shape, sf_dtype) tuples
    for dtypes numpy doesn't support (F8_E4M3, F8_E8M0, I8)."""
    import json
    import struct

    header = {}
    data_parts = []
    offset = 0
    dtype_map = {np.float16: "F16", np.float32: "F32", np.dtype("<f2"): "F16"}
    for name, val in tensors.items():
        if isinstance(val, tuple):
            raw, shape, sf_dtype = val
        else:
            raw = val.tobytes()
            shape = list(val.shape)
            sf_dtype = dtype_map.get(val.dtype, "F16")
        header[name] = {
            "dtype": sf_dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        data_parts.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for part in data_parts:
            f.write(part)


@pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
class TestSparkXLayerDiscovery:
    def test_spark2_5_embedding_is_found(self):
        """Spark-X keeps its token embedding at ``model.model.embedding`` (#4838)."""
        pytest.importorskip("mlx_lm.models.spark2_5")
        from mlx_lm.models import spark2_5

        model = spark2_5.Model(
            spark2_5.ModelArgs(
                model_type="spark2_5",
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=8,
                vocab_size=32,
                sliding_window=4,
                rope_parameters={"sliding_attention": {"rope_theta": 10000.0}},
            )
        )
        embed_fn, layers = _find_model_layers(model)
        assert embed_fn is model.model.embedding
        assert layers is model.model.layers


@pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
class TestEmbeddingGemma2Calibration:
    _TEXT = {
        "vocab_size": 32,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "hidden_size_per_layer_input": 4,
        "embedding_dim": 8,
        "sliding_window": 2,
        "layer_types": ["sliding_attention", "full_attention"],
    }

    def test_sensitivity_scores_the_encoder_layers(self, monkeypatch):
        mx.random.seed(0)
        config = {
            "model_type": "embedding_gemma2",
            "architectures": ["EmbeddingGemma2Model"],
            "text_config": self._TEXT,
            "vision_config": None,
            "audio_config": None,
        }
        model = EmbeddingGemma2(EmbeddingGemma2Config.from_dict(config))
        tokens = mx.array([[3, 7, 1, 9, 4, 2, 8, 5], [5, 8, 2, 4, 9, 1, 7, 3]])
        monkeypatch.setattr(
            "omlx.oq._load_calibration_data", lambda *a, **k: tokens
        )

        scores = _measure_sensitivity_from_model(model, None, config, 4)

        assert sorted(scores) == [0, 1]
        assert all(v > 0 for v in scores.values())

    def test_layer_walk_matches_the_encoder_forward(self):
        """Calibration replays the bidirectional encoder with its PLE inputs."""
        pytest.importorskip("mlx_vlm.models.embedding_gemma2")
        from mlx_vlm.models.embedding_gemma2 import Model, ModelConfig

        mx.random.seed(0)
        model = Model(
            ModelConfig.from_dict(
                {
                    "model_type": "embedding_gemma2",
                    "text_config": self._TEXT,
                    "vision_config": None,
                    "audio_config": None,
                }
            )
        )
        ids = mx.array([[3, 7, 1, 9, 4, 2, 8, 5]])
        embed_fn, layers = _find_model_layers(model)
        assert embed_fn is model.language_model.embed_tokens

        hidden, masks, state = _prepare_layer_inputs(model, layers, ids, embed_fn(ids))
        for layer_idx, layer in enumerate(layers):
            hidden, _ = _forward_layer_result(
                layer, hidden, masks[layer_idx], state, layer_idx=layer_idx
            )
        text = model.language_model
        walked = text.embedding_projection(text.norm(hidden))
        scaled = embed_fn(ids) * mx.array(16**0.5, dtype=mx.float32)
        expected = text(scaled, mx.ones_like(ids))
        assert mx.allclose(walked, expected, atol=1e-5)

    def test_vlm_sanitizer_keeps_vision_weights(self):
        """The sanitize proxy answers EmbeddingGemma 2's vision_tower check."""
        pytest.importorskip("mlx_vlm.models.embedding_gemma2")
        config = {
            "model_type": "embedding_gemma2",
            "architectures": ["EmbeddingGemma2Model"],
            "text_config": self._TEXT,
            "vision_config": {"hidden_size": 8},
        }
        sanitize = _build_model_sanitizer(config, text_only=False)
        weights = {
            "vision_tower.encoder.layers.0.mlp.up_proj.weight": mx.zeros((2, 2)),
            "language_model.norm.weight": mx.zeros((16,)),
        }
        assert set(sanitize(weights)) == set(weights)


@pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
class TestDiffusionGemmaSanitizer:
    _TEXT = {
        "vocab_size": 32,
        "hidden_size": 8,
        "intermediate_size": 16,
        "moe_intermediate_size": 4,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "global_head_dim": 4,
        "num_experts": 2,
        "top_k_experts": 1,
    }

    def test_streaming_plan_reads_the_encoder_vision_tower(self, tmp_path):
        """DiffusionGemma's sanitize checks self.model.encoder.vision_tower."""
        pytest.importorskip("mlx_vlm.models.diffusion_gemma")
        config = {
            "model_type": "diffusion_gemma",
            "architectures": ["DiffusionGemmaForBlockDiffusion"],
            "text_config": self._TEXT,
            "vision_config": {"hidden_size": 8},
        }
        path = tmp_path / "model.safetensors"
        _write_safetensors(
            str(path),
            {
                "model.decoder.embed_tokens.weight": np.zeros((32, 8), np.float16),
                "model.decoder.layers.0.experts.gate_up_proj": np.zeros(
                    (2, 8, 8), np.float16
                ),
                "model.decoder.layers.0.experts.down_proj": np.zeros(
                    (2, 8, 4), np.float16
                ),
                "model.encoder.language_model.layers.0.layer_scalar": np.ones(
                    (1,), np.float16
                ),
                "model.encoder.vision_tower.encoder.layers.0.mlp.up_proj.linear.weight": np.zeros(
                    (8, 8), np.float16
                ),
                "model.encoder.embed_vision.embedding_projection.weight": np.zeros(
                    (8, 8), np.float16
                ),
            },
        )

        sanitize = _build_model_sanitizer(config, text_only=False)
        plan = _discover_sanitize_plan(sanitize, _LazyTensorIndex([str(path)]))

        assert plan is not None
        assert set(plan) == {
            "model.decoder.embed_tokens.weight",
            "model.decoder.layers.0.experts.gate_up_proj.weight",
            "model.decoder.layers.0.experts.down_proj.weight",
            "model.encoder.language_model.layers.0.layer_scalar",
            "model.encoder.vision_tower.encoder.layers.0.mlp.up_proj.linear.weight",
            "model.encoder.embed_vision.embedding_projection.weight",
        }


class TestLazyTensorIndex:
    @pytest.fixture
    def sf_file(self, tmp_path):
        path = tmp_path / "weights.safetensors"
        tensors = {
            "layer.0.weight": np.random.randn(4, 8).astype(np.float16),
            "layer.1.weight": np.random.randn(2, 8).astype(np.float16),
            "embed.weight": np.random.randn(16, 8).astype(np.float16),
        }
        _write_safetensors(str(path), tensors)
        return str(path), tensors

    def test_keys_and_len(self, sf_file):
        path, tensors = sf_file
        idx = _LazyTensorIndex([path])
        assert set(idx.keys()) == set(tensors.keys())
        assert len(idx) == len(tensors)

    def test_contains(self, sf_file):
        path, _ = sf_file
        idx = _LazyTensorIndex([path])
        assert "layer.0.weight" in idx
        assert "nonexistent" not in idx

    def test_getitem_roundtrip(self, sf_file):
        path, tensors = sf_file
        idx = _LazyTensorIndex([path])
        for name, expected in tensors.items():
            result = idx[name]
            assert isinstance(result, mx.array)
            np.testing.assert_allclose(
                np.array(result.astype(mx.float32)),
                expected.astype(np.float32),
                atol=1e-3,
            )

    def test_pop_returns_mx_array(self, sf_file):
        path, tensors = sf_file
        idx = _LazyTensorIndex([path])
        result = idx.pop("layer.0.weight")
        assert isinstance(result, mx.array)
        assert "layer.0.weight" not in idx

    def test_pop_missing_raises(self, sf_file):
        path, _ = sf_file
        idx = _LazyTensorIndex([path])
        with pytest.raises(KeyError):
            idx.pop("nonexistent")

    def test_pop_missing_default(self, sf_file):
        path, _ = sf_file
        idx = _LazyTensorIndex([path])
        assert idx.pop("nonexistent", None) is None

    def test_setitem_override(self, sf_file):
        path, _ = sf_file
        idx = _LazyTensorIndex([path])
        override = mx.ones((3, 3))
        idx["custom_key"] = override
        assert "custom_key" in idx
        assert "custom_key" in list(idx.keys())

    def test_iter_includes_overrides(self, sf_file):
        path, tensors = sf_file
        idx = _LazyTensorIndex([path])
        idx["override_key"] = mx.zeros((2,))
        all_keys = list(idx)
        assert "override_key" in all_keys
        for k in tensors:
            assert k in all_keys

    def test_delitem(self, sf_file):
        path, _ = sf_file
        idx = _LazyTensorIndex([path])
        del idx["layer.0.weight"]
        assert "layer.0.weight" not in idx

    @pytest.fixture
    def scalar_sf_file(self, tmp_path):
        # Gemma 4 audio-tower clamp bounds are 0-dim BF16 (0x414D == 12.8125).
        import struct

        path = tmp_path / "scalars.safetensors"
        tensors = {
            "audio_tower.input_max": (struct.pack("<H", 0x414D), [], "BF16"),
            "layer.0.weight": np.random.randn(4, 8).astype(np.float16),
        }
        _write_safetensors(str(path), tensors)
        return str(path)

    def test_scalar_items_getitem_and_pop(self, scalar_sf_file):
        idx = _LazyTensorIndex([scalar_sf_file])
        key = "audio_tower.input_max"
        loaded = [dict(idx.items())[key], idx[key], idx.pop(key)]
        for arr in loaded:
            assert arr.shape == ()
            assert arr.dtype == mx.bfloat16
            assert arr.item() == 12.8125

    def test_scalar_through_discovered_plan(self, scalar_sf_file):
        idx = _LazyTensorIndex([scalar_sf_file])
        plan = _discover_sanitize_plan(
            lambda weights: {"m." + k: v for k, v in weights.items()}, idx
        )
        assert plan is not None
        arr = _DiscoveredPlan(plan, idx).pop("m.audio_tower.input_max")
        assert arr.shape == ()
        assert arr.item() == 12.8125


# =============================================================================
# Test _quantize_chunked
# =============================================================================


@pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
class TestQuantizeChunked:
    def test_matches_mx_quantize(self):
        w = mx.random.normal((32, 64))
        mx.eval(w)
        qw_ref, scales_ref, *rest_ref = mx.quantize(w, group_size=64, bits=4)
        biases_ref = rest_ref[0] if rest_ref else None

        qw, scales, biases = _quantize_chunked(w, group_size=64, bits=4, mode="affine")

        np.testing.assert_array_equal(np.array(qw), np.array(qw_ref))
        np.testing.assert_array_equal(np.array(scales), np.array(scales_ref))
        if biases is not None and biases_ref is not None:
            np.testing.assert_array_equal(np.array(biases), np.array(biases_ref))

    def test_output_shapes(self):
        w = mx.random.normal((16, 128))
        mx.eval(w)
        qw, scales, biases = _quantize_chunked(w, group_size=64, bits=4, mode="affine")
        assert qw.shape[0] == 16
        assert scales.shape[0] == 16

    def test_large_weighted_tensors_are_rounded_in_slices(self, monkeypatch):
        w = mx.random.normal((64, 256, 64)).astype(mx.float16)
        importance = mx.random.uniform(0.1, 1.0, (64, 64))
        mx.eval(w, importance)

        def quantize():
            mx.reset_peak_memory()
            start = mx.get_active_memory()
            arrays = _quantize_chunked(w, 64, 4, "affine", importance)
            mx.eval(arrays)
            return arrays, mx.get_peak_memory() - start

        whole, whole_peak = quantize()
        monkeypatch.setattr("omlx.oq._WEIGHTED_QUANTIZE_CHUNK_ELEMS", w.size // 16)
        sliced, sliced_peak = quantize()

        for expected, actual in zip(whole, sliced, strict=True):
            assert mx.array_equal(actual, expected).item()
        assert sliced_peak < whole_peak / 4

    def test_uniform_importance_matches_mx_quantize(self):
        w = mx.random.normal((8, 64)).astype(mx.float16)
        mx.eval(w)
        qw_ref, scales_ref, *rest_ref = mx.quantize(
            w, group_size=64, bits=4, mode="affine"
        )
        biases_ref = rest_ref[0] if rest_ref else None

        qw, scales, biases = _quantize_chunked(
            w,
            group_size=64,
            bits=4,
            mode="affine",
            importance=mx.ones((64,), dtype=mx.float32),
        )

        np.testing.assert_array_equal(np.array(qw), np.array(qw_ref))
        np.testing.assert_array_equal(np.array(scales), np.array(scales_ref))
        np.testing.assert_array_equal(np.array(biases), np.array(biases_ref))

    def test_weighted_importance_reduces_weighted_error(self):
        vals = np.array(
            [
                8.0,
                -0.9835515,
                -1.0129286,
                -0.9208264,
                -0.933982,
                -0.96833235,
                -1.1101755,
                -0.99739856,
                -0.96581566,
                -0.9498019,
                -0.62327445,
                0.04132598,
            ]
            + [0.0] * 52,
            dtype=np.float32,
        )
        w = mx.array(vals.reshape(1, 64), dtype=mx.float16)
        importance = np.full((64,), 0.1, dtype=np.float32)
        importance[1:10] = 100.0
        imp = mx.array(importance)

        qw_ref, scales_ref, biases_ref = mx.quantize(
            w, group_size=64, bits=2, mode="affine"
        )
        y_ref = mx.dequantize(
            qw_ref,
            scales_ref,
            biases_ref,
            group_size=64,
            bits=2,
            mode="affine",
        )

        qw, scales, biases = _quantize_chunked(
            w,
            group_size=64,
            bits=2,
            mode="affine",
            importance=imp,
        )
        y_weighted = mx.dequantize(
            qw,
            scales,
            biases,
            group_size=64,
            bits=2,
            mode="affine",
        )
        ref_err = mx.sum(((w - y_ref) ** 2) * imp)
        weighted_err = mx.sum(((w - y_weighted) ** 2) * imp)
        mx.eval(ref_err, weighted_err)
        assert weighted_err.item() < ref_err.item()

    @staticmethod
    def _stored_weighted_error(grouped, imp, scales, biases, bits, dtype):
        s = scales.astype(dtype).astype(mx.float32)
        b = biases.astype(dtype).astype(mx.float32)
        codes = mx.clip(mx.round((grouped - b) / s), 0, (1 << bits) - 1)
        return mx.sum(imp * (grouped - (codes * s + b)) ** 2, axis=-1)

    @pytest.mark.parametrize("bits", [2, 3, 4, 8])
    def test_lsq_refit_never_raises_stored_weighted_error(self, bits):
        mx.random.seed(0)
        grouped = mx.random.normal((32, 4, 64)) * mx.exp(mx.random.normal((32, 4, 1)))
        imp = mx.broadcast_to(mx.exp(mx.random.normal((64,))), grouped.shape)

        scales, biases = _affine_minmax_params(grouped, bits)
        refit = _weighted_lsq_refit(grouped, imp, scales, biases, bits, mx.bfloat16)
        args = (grouped, imp)
        before = self._stored_weighted_error(*args, scales, biases, bits, mx.bfloat16)
        after = self._stored_weighted_error(*args, *refit, bits, mx.bfloat16)

        assert mx.all(after <= before).item()
        assert mx.sum(after).item() < mx.sum(before).item()

    @pytest.mark.skipif(
        not HAS_MLX or not mx.metal.is_available(), reason="Metal not available"
    )
    @pytest.mark.parametrize(
        "group_size,dtype", [(32, "bfloat16"), (64, "float16"), (128, "bfloat16")]
    )
    def test_metal_lsq_refit_matches_reference(self, group_size, dtype):
        dtype = getattr(mx, dtype)
        mx.random.seed(1)
        shape = (64, 512 // group_size, group_size)
        scale = mx.exp(mx.random.normal((*shape[:2], 1)))
        grouped = (mx.random.normal(shape) * scale).astype(dtype).astype(mx.float32)
        imp = mx.broadcast_to(mx.exp(mx.random.normal((group_size,))), shape)
        scales, biases = _affine_minmax_params(grouped, 3)

        ref = _weighted_lsq_refit(grouped, imp, scales, biases, 3, dtype)
        out = _weighted_lsq_refit_metal(grouped, imp, scales, biases, 3, dtype)
        args = (grouped, imp)
        start = self._stored_weighted_error(*args, scales, biases, 3, dtype)
        ref_err = self._stored_weighted_error(*args, *ref, 3, dtype)
        out_err = self._stored_weighted_error(*args, *out, 3, dtype)

        for value in out:
            assert mx.array_equal(value.astype(dtype).astype(mx.float32), value)
        assert mx.all(out_err <= start * (1 + 1e-6)).item()
        same = (out[0] == ref[0]) & (out[1] == ref[1])
        assert mx.mean(same.astype(mx.float32)).item() > 0.98
        assert abs(mx.sum(out_err).item() / mx.sum(ref_err).item() - 1) < 1e-4

    @pytest.mark.skipif(
        not HAS_MLX or not mx.metal.is_available(), reason="Metal not available"
    )
    @pytest.mark.parametrize("shape", [(48, 256), (3, 16, 128)])
    def test_code_refinement_lowers_hessian_error(self, shape):
        mx.random.seed(2)
        w = mx.random.normal(shape).astype(mx.bfloat16)
        mixing = mx.random.normal((shape[-1], shape[-1]))
        x = mx.random.normal((512, shape[-1])) @ mixing
        gram = mx.broadcast_to(x.T @ x, (*shape[:-2], shape[-1], shape[-1]))
        hessian = _shrunk_gram(gram)
        packed, scales, biases = mx.quantize(w, group_size=64, bits=3)

        out = _refine_affine_codes(w, packed, scales, biases, hessian, 3, 64)

        def hessian_error(p):
            err = mx.dequantize(p, scales, biases, group_size=64, bits=3) - w
            err = err.astype(mx.float32).reshape(-1, *shape[-2:])
            return mx.sum((err @ hessian) * err).item()

        assert out is not None
        new_packed, before, after = out
        assert after < before
        assert hessian_error(new_packed) < hessian_error(packed)

    @pytest.mark.skipif(
        not HAS_MLX or not mx.metal.is_available(), reason="Metal not available"
    )
    def test_code_refinement_panels_match_group_by_group_updates(self, monkeypatch):
        mx.random.seed(3)
        w = mx.random.normal((2, 32, 640)).astype(mx.bfloat16)
        x = mx.random.normal((2, 512, 160)) @ mx.random.normal((2, 160, 640))
        hessian = _shrunk_gram(x.swapaxes(-1, -2) @ x)
        packed, scales, biases = mx.quantize(w, group_size=64, bits=4)

        def refine(columns):
            monkeypatch.setattr(oq, "_OQE_REFINE_PANEL_COLS", columns)
            refined, _, after = _refine_affine_codes(
                w, packed, scales, biases, hessian, 4, 64
            )
            return _unpack_affine_codes(refined, 4, 64, 640), after

        codes, after = refine(256)
        reference, reference_after = refine(64)
        assert mx.mean((codes == reference).astype(mx.float32)).item() > 0.999
        assert after == pytest.approx(reference_after, rel=1e-4)

    @pytest.mark.skipif(
        not HAS_MLX or not mx.metal.is_available(), reason="Metal not available"
    )
    def test_code_refinement_memory_follows_the_row_chunks(self, monkeypatch):
        mx.random.seed(4)
        w = mx.random.normal((2, 1024, 512)).astype(mx.bfloat16)
        x = mx.random.normal((2, 1024, 512))
        hessian = _shrunk_gram(x.swapaxes(-1, -2) @ x)
        packed, scales, biases = mx.quantize(w, group_size=64, bits=6)
        mx.eval(w, packed, scales, biases)

        def refine(elems):
            monkeypatch.setattr(oq, "_OQE_REFINE_CHUNK_ELEMS", elems)
            baseline = mx.get_active_memory()
            mx.reset_peak_memory()
            refined, _, _ = _refine_affine_codes(
                w, packed, scales, biases, hessian, 6, 64
            )
            peak = mx.get_peak_memory() - baseline
            return _unpack_affine_codes(refined, 6, 64, 512), peak

        whole, whole_peak = refine(w.size)
        chunked, chunked_peak = refine(w.size // 16)
        assert mx.mean((chunked == whole).astype(mx.float32)).item() > 0.999
        assert chunked_peak < whole_peak / 4

    @pytest.mark.skipif(
        not HAS_MLX or not mx.metal.is_available(), reason="Metal not available"
    )
    def test_gram_collector_keeps_large_correlated_channels_positive(self):
        rng = np.random.default_rng(0)
        x = rng.standard_normal((8192, 256)).astype(np.float32)
        large = np.abs(rng.standard_normal(8192)).astype(np.float32) * 700 + 700
        x[:, 0] = large
        x[:, 1] = -0.97 * large + rng.standard_normal(8192).astype(np.float32)
        module = nn.Module()
        module.weight = mx.zeros((8, 256))
        collector = _OQGramCollector()
        collector.collect_dense("proj", module, mx.array(x).astype(mx.bfloat16))

        rows = np.array(mx.array(x).astype(mx.bfloat16).astype(mx.float32))
        rows = rows.astype(np.float64)
        exact = np.linalg.eigvalsh(rows.T @ rows)[0]
        got = np.linalg.eigvalsh(np.array(collector.grams["proj"]).astype(np.float64))
        assert got[0] == pytest.approx(exact, rel=1e-3)

    @pytest.mark.skipif(
        not HAS_MLX or not mx.metal.is_available(), reason="Metal not available"
    )
    def test_gram_collector_builds_per_expert_grams_in_chunks(self, monkeypatch):
        monkeypatch.setattr("omlx.oq._OQE_REFINE_EXPERT_BYTES", 3 * 20 * 16 * 4)
        module = nn.Module()
        module.weight = mx.zeros((6, 8, 16))
        routes = mx.random.randint(0, 6, (2, 10, 2))
        shared = mx.random.normal((2, 10, 1, 1, 16))
        per_route = mx.random.normal((2, 10, 2, 1, 16))
        collector = _OQGramCollector()
        collector.collect_switch("experts", module, shared, routes)
        collector.collect_switch("experts", module, per_route, routes + 0)

        ranges = list(collector.expert_ranges("experts", 6, 16, 0))
        grams = [collector.switch_gram("experts", a, b) for a, b in ranges]

        def bf16_rows(x):
            return np.array(x.astype(mx.bfloat16).astype(mx.float32)).reshape(-1, 16)

        rows = np.concatenate(
            [np.repeat(bf16_rows(shared), 2, axis=0), bf16_rows(per_route)]
        )
        experts = np.tile(np.array(routes).reshape(-1), 2)
        ref = np.stack([rows[experts == e].T @ rows[experts == e] for e in range(6)])
        assert len(ranges) > 1
        assert ranges[0][0] == 0 and ranges[-1][1] == 6
        np.testing.assert_allclose(
            np.array(mx.concatenate(grams)), ref, rtol=1e-4, atol=1e-4
        )
        # Weight copies of wide outputs count too: down projections split finer.
        assert len(list(collector.expert_ranges("experts", 6, 16, 8))) > len(ranges)

    @pytest.mark.skipif(
        not HAS_MLX or not mx.metal.is_available(), reason="Metal not available"
    )
    def test_gram_collector_merged_rows_releases_cached_parts(self):
        module = nn.Module()
        module.weight = mx.zeros((4, 8, 1024))
        routes = mx.zeros((2, 512, 1), mx.int32)
        collector = _OQGramCollector()
        for _ in range(4):
            x = mx.random.normal((2, 512, 1, 1, 1024))
            collector.begin_forward()
            collector.collect_switch("experts", module, x, routes)
        del x
        mx.synchronize()
        mx.clear_cache()

        collector._merged_rows("experts")
        mx.synchronize()

        assert mx.get_cache_memory() == 0

    def test_refine_writer_rewrites_a_shard_after_its_last_layer(self, tmp_path):
        w = mx.random.normal((8, 64))
        packed, scales, biases = mx.quantize(w, group_size=64, bits=4)
        tensors = {"model.norm.weight": mx.ones((64,))}
        parts = {"weight": packed, "scales": scales, "biases": biases}
        for layer in (0, 1):
            for part, value in parts.items():
                tensors[f"model.layers.{layer}.mlp.down_proj.{part}"] = value
        path = tmp_path / "model.safetensors"
        mx.save_safetensors(str(path), tensors)
        quantization = {"bits": 4, "group_size": 64, "mode": "affine"}
        writer = _OQRefineWriter(
            tmp_path, {k: path.name for k in tensors}, quantization
        )
        refined = mx.zeros_like(packed)

        writer.write("model.layers.0.mlp.down_proj", refined)
        writer.layer_done(0)
        early = mx.load(str(path))["model.layers.0.mlp.down_proj.weight"]
        writer.layer_done(1)
        out = mx.load(str(path))

        assert mx.array_equal(early, packed)
        assert mx.array_equal(out["model.layers.0.mlp.down_proj.weight"], refined)
        assert mx.array_equal(out["model.layers.0.mlp.down_proj.scales"], scales)
        assert mx.array_equal(out["model.layers.1.mlp.down_proj.weight"], packed)
        assert mx.array_equal(out["model.norm.weight"], tensors["model.norm.weight"])

    @pytest.mark.skipif(
        not HAS_MLX or not mx.metal.is_available(), reason="Metal not available"
    )
    def test_refine_writer_frees_read_tensors_the_caller_dropped(self, tmp_path):
        tensors = {}
        for part in ("weight", "scales", "biases"):
            tensors[f"model.layers.0.mlp.down_proj.{part}"] = mx.ones((256, 1024))
        path = tmp_path / "model.safetensors"
        mx.save_safetensors(str(path), tensors)
        quantization = {"bits": 4, "group_size": 64, "mode": "affine"}
        writer = _OQRefineWriter(
            tmp_path, {k: path.name for k in tensors}, quantization
        )
        del tensors
        mx.synchronize()
        before = mx.get_active_memory()

        parts = writer.read("model.layers.0.mlp.down_proj")
        mx.eval(parts)
        del parts
        mx.synchronize()

        assert mx.get_active_memory() <= before

    def test_refine_writer_ignores_non_layer_tensors_when_scheduling_shard_flush(
        self, tmp_path
    ):
        w = mx.random.normal((8, 64))
        packed, scales, biases = mx.quantize(w, group_size=64, bits=4)
        parts = {"weight": packed, "scales": scales, "biases": biases}
        tensors = {}
        for base in (
            "model.embed_tokens",
            "model.layers.0.mlp.down_proj",
            "lm_head",
            "mtp.fc_embedding",
            "mtp.hyper_connection_mixer.input_mix_weight_down",
        ):
            for part, value in parts.items():
                tensors[f"{base}.{part}"] = value
        path = tmp_path / "model.safetensors"
        mx.save_safetensors(str(path), tensors)
        quantization = {"bits": 4, "group_size": 64, "mode": "affine"}
        writer = _OQRefineWriter(
            tmp_path, {k: path.name for k in tensors}, quantization
        )
        refined = mx.zeros_like(packed)

        assert writer.last_layer[path.name] == 0
        writer.write("model.layers.0.mlp.down_proj", refined)
        writer.layer_done(0)
        out = mx.load(str(path))

        assert writer.pending == {}
        assert mx.array_equal(out["model.layers.0.mlp.down_proj.weight"], refined)
        assert mx.array_equal(out["mtp.fc_embedding.weight"], packed)

        writer.write("lm_head", refined)
        writer.finish()
        out = mx.load(str(path))

        assert mx.array_equal(out["lm_head.weight"], refined)
        assert mx.array_equal(out["model.layers.0.mlp.down_proj.weight"], refined)

    def test_streamed_refine_releases_embedded_and_previous_block_between_layers(
        self, monkeypatch
    ):
        class _View:
            def __init__(self, parent):
                self.parent = parent

        class _FakeEmbedded:
            shape = (2, 4, 8)

            def __getitem__(self, _item):
                return _View(self)

        class _DummyBlock:
            pass

        embedded_ref = None
        block_refs = []
        alive_before_layer_1 = []

        def fake_embed(_weight, _calib, _config):
            nonlocal embedded_ref
            obj = _FakeEmbedded()
            embedded_ref = weakref.ref(obj)
            return obj

        def fake_iter_blocks(_source, _config, *, trust_remote_code=False):
            for idx in range(2):
                if idx == 1:
                    gc.collect()
                    alive_before_layer_1.append(
                        (block_refs[0]() is not None, embedded_ref() is not None)
                    )
                block = _DummyBlock()
                block_refs.append(weakref.ref(block))
                yield idx, block, False
                del block

        monkeypatch.setattr(oq, "load_mlx_lm_tokenizer", lambda *a, **kw: object())
        monkeypatch.setattr(
            oq, "_load_calibration_data", lambda *a, **kw: mx.zeros((2, 4), mx.int32)
        )
        monkeypatch.setattr(oq, "_streamed_embed_weight", lambda *a, **kw: object())
        monkeypatch.setattr(oq, "_streamed_embed", fake_embed)
        monkeypatch.setattr(
            oq,
            "_prepare_layer_inputs",
            lambda _m, _l, _ids, inputs, **_kw: (inputs, [None], None),
        )
        monkeypatch.setattr(
            oq, "_oqe_calibration_batch_plan", lambda *a, **kw: {"micro_batch_size": 1}
        )
        monkeypatch.setattr(oq, "_iter_streamed_layer_blocks", fake_iter_blocks)
        monkeypatch.setattr(
            oq, "_forward_layer_result", lambda *a, **kw: (mx.ones((1, 4, 8)), None)
        )
        monkeypatch.setattr(
            oq,
            "_refine_slots",
            lambda _b, _p, _i, run_slots, _w, _s: run_slots(MagicMock()),
        )
        monkeypatch.setattr(mx, "eval", lambda *a, **kw: None)
        writer = MagicMock()
        writer.spec.return_value = None

        oq._refine_oqe_streamed(
            "/fake/source",
            {"model_type": "llama", "num_hidden_layers": 2},
            writer,
            {"skipped_layers": 0},
            trust_remote_code=False,
            progress=lambda *a: None,
        )

        assert alive_before_layer_1 == [(False, False)]

    def test_weighted_3d_expert_importance_chunked(self, monkeypatch):
        monkeypatch.setattr("omlx.oq._QUANTIZE_CHUNK_BYTES", 128)
        w = mx.random.normal((4, 2, 64)).astype(mx.float16)
        importance = mx.arange(4 * 64, dtype=mx.float32).reshape(4, 64) + 1.0
        mx.eval(w, importance)

        qw, scales, biases = _quantize_chunked(
            w,
            group_size=64,
            bits=4,
            mode="affine",
            importance=importance,
        )

        assert qw.shape == (4, 2, 8)
        assert scales.shape == (4, 2, 1)
        assert biases.shape == (4, 2, 1)


@pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
class TestOQImatrixCollector:
    def test_capture_wrapper_delegates_without_init_recursion(self):
        module = nn.Linear(4, 3, bias=False)
        collector = OQImatrixCollector()

        wrapper = _ImatrixCaptureWrapper(module, "linear", collector)
        y = wrapper(mx.ones((2, 4)))
        mx.eval(y)

        assert wrapper.weight is module.weight
        assert "linear" in collector.entries
        assert collector.entries["linear"].counts[0] == 2

    def test_switch_topk_capture_accumulates_per_expert(self):
        class SwitchModule:
            weight = mx.zeros((3, 2, 4))

        collector = OQImatrixCollector()
        x = mx.array(
            [
                [1.0, 2.0, 3.0, 4.0],
                [5.0, 6.0, 7.0, 8.0],
            ],
            dtype=mx.float32,
        )
        indices = mx.array([[0, 1], [1, 2]], dtype=mx.int32)

        collector.collect_switch("switch", SwitchModule(), x, indices)

        entry = collector.entries["switch"]
        expected_sq = np.asarray(
            [
                [1.0, 4.0, 9.0, 16.0],
                [26.0, 40.0, 58.0, 80.0],
                [25.0, 36.0, 49.0, 64.0],
            ],
            dtype=np.float32,
        )
        np.testing.assert_array_equal(entry.counts, np.array([1, 2, 1]))
        np.testing.assert_allclose(entry.in_sum2, expected_sq)

    def test_expert_coverage_stats_gate_adaptive_collection(self):
        insufficient = {
            "experts": OQImatrixEntry(
                in_sum2=np.zeros((4, 8), dtype=np.float32),
                counts=np.array([0, 16, 32, 48], dtype=np.int64),
            )
        }
        stats = _imatrix_expert_coverage_stats(insufficient)

        assert stats["has_expert_counts"] is True
        assert stats["zero_count_experts"] == 1
        assert _imatrix_expert_coverage_sufficient(stats) is False

        sufficient = {
            "experts": OQImatrixEntry(
                in_sum2=np.zeros((4, 8), dtype=np.float32),
                counts=np.array([16, 16, 32, 48], dtype=np.int64),
            )
        }
        stats = _imatrix_expert_coverage_stats(sufficient)

        assert stats["zero_count_experts"] == 0
        assert stats["p05_count"] >= 16
        assert _imatrix_expert_coverage_sufficient(stats) is True

    def test_expert_coverage_requires_counts_for_moe_config(self):
        dense_only = {
            "dense": OQImatrixEntry(
                in_sum2=np.zeros((8,), dtype=np.float32),
                counts=np.array([1024], dtype=np.int64),
            )
        }
        stats = _imatrix_expert_coverage_stats(dense_only)

        assert stats["has_expert_counts"] is False
        assert _imatrix_expert_coverage_sufficient(stats) is True
        assert (
            _imatrix_expert_coverage_sufficient(stats, require_expert_counts=True)
            is False
        )
        assert _config_expects_moe_expert_counts({"n_routed_experts": 256}) is True
        assert _imatrix_requires_expert_counts({"n_routed_experts": 256}, 0) is False
        assert _imatrix_requires_expert_counts({"n_routed_experts": 256}, 3) is True

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not installed")
    def test_quantized_switch_linear_capture_uses_logical_input_dims(self):
        class QuantizedSwitchLinear:
            weight = mx.zeros((3, 2, 1), dtype=mx.uint32)

            @property
            def input_dims(self):
                return 4

            @property
            def num_experts(self):
                return 3

        module = QuantizedSwitchLinear()
        collector = OQImatrixCollector()
        x = mx.array([[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]])
        indices = mx.array([[[0, 2], [2, 1]]], dtype=mx.int32)

        assert collector._is_capture_module(module) is True
        collector.collect_switch("experts", module, x, indices)

        entry = collector.entries["experts"]
        np.testing.assert_array_equal(entry.counts, np.array([1, 1, 2]))
        np.testing.assert_allclose(entry.in_sum2[0], np.array([1.0, 4.0, 9.0, 16.0]))
        np.testing.assert_allclose(entry.in_sum2[1], np.array([25.0, 36.0, 49.0, 64.0]))
        np.testing.assert_allclose(entry.in_sum2[2], np.array([26.0, 40.0, 58.0, 80.0]))


class TestOQECalibrationData:
    @staticmethod
    def _rough_est_tokens(text: str) -> int:
        total = 0.0
        for ch in text:
            o = ord(ch)
            if 0x3040 <= o <= 0x30FF or 0x3400 <= o <= 0x9FFF or 0xAC00 <= o <= 0xD7AF:
                total += 1 / 1.3
            elif ch.isspace():
                continue
            elif o < 128:
                total += 1 / 4
            else:
                total += 1 / 2
        return int(total)

    def test_oqe_calibration_json_is_balanced_and_multilingual(self):
        p = Path(__file__).parent.parent / "omlx" / "oqe_calibration_data.json"
        with open(p, encoding="utf-8") as f:
            data = json.load(f)

        required = {
            "tool_calling",
            "chat",
            "mixed",
            "reasoning",
            "code",
            "en",
            "ko",
            "zh",
            "ja",
            "bartowski",
        }
        assert required.issubset(data.keys())

        tokens = {
            key: sum(self._rough_est_tokens(text) for text in data[key])
            for key in required
        }
        total = sum(tokens.values())
        shares = {key: value / total for key, value in tokens.items()}

        multilingual_share = sum(shares[key] for key in ("en", "ko", "zh", "ja"))
        assert multilingual_share >= 0.25
        assert shares["tool_calling"] <= 0.18
        assert max(shares.values()) <= 0.18


@pytest.mark.parametrize("num_samples, code_count", [(1, 0), (2, 0), (3, 1), (4, 1)])
def test_sensitivity_calibration_tiny_allocation(num_samples, code_count):
    pytest.importorskip("mlx.core")

    class ByteTokenizer:
        def encode(self, text):
            return list(text.encode("utf-8")[:64])

    rows = _load_builtin_calibration(ByteTokenizer(), "code_multilingual", num_samples, 64)
    data = json.loads((Path(oq.__file__).parent / "oqe_calibration_data.json").read_text())
    code = {tuple(text.encode("utf-8")[:64]) for text in data["code"]}
    assert rows.shape == (num_samples, 64)
    assert sum(tuple(row) in code for row in rows.tolist()) == code_count


@pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
class TestCalibrationSampleDeterminism:
    """Calibration subsampling must not depend on the global RNG (#2293)."""

    class _ByteTokenizer:
        def encode(self, text):
            return list(text.encode("utf-8")[:64])

    def test_sensitivity_calibration_is_a_quarter_mixed_language_code(self):
        rows = _load_builtin_calibration(
            self._ByteTokenizer(), "code_multilingual", num_samples=8, seq_length=64
        )
        data = json.loads(
            (Path(oq.__file__).parent / "oqe_calibration_data.json").read_text()
        )
        code = {tuple(text.encode("utf-8")[:64]) for text in data["code"]}

        assert [tuple(row) in code for row in rows.tolist()] == [True] * 2 + [False] * 6

    def test_builtin_calibration_subset_is_deterministic(self):
        tokenizer = self._ByteTokenizer()
        mx.random.seed(111)
        first = _load_builtin_calibration(
            tokenizer, "code_multilingual", num_samples=4, seq_length=64
        )
        mx.random.seed(222)
        second = _load_builtin_calibration(
            tokenizer, "code_multilingual", num_samples=4, seq_length=64
        )
        assert first.shape == (4, 64)
        assert mx.array_equal(first, second).item()


# =============================================================================
# Test _TrackedTensor
# =============================================================================


class TestTrackedTensor:
    def test_shape_preserved(self):
        t = _TrackedTensor((4, 8), "F16", sources=["a"])
        assert t.shape == (4, 8)
        assert t.ndim == 2

    def test_reshape(self):
        t = _TrackedTensor((4, 8), "F16", sources=["a"])
        r = t.reshape(2, 16)
        assert r.shape == (2, 16)
        assert r.transform == "reshape"

    def test_reshape_infer_dim(self):
        t = _TrackedTensor((4, 8), "F16", sources=["a"])
        r = t.reshape(-1, 4)
        assert r.shape == (8, 4)

    def test_getitem_int(self):
        t = _TrackedTensor((4, 8), "F16", sources=["a"])
        r = t[0]
        assert r.shape == (8,)

    def test_getitem_slice(self):
        t = _TrackedTensor((4, 8), "F16", sources=["a"])
        r = t[1:3]
        assert r.shape == (2, 8)
        assert r.transform == "slice"

    def test_getitem_half_split(self):
        t = _TrackedTensor((256, 2048, 384), "F16", sources=["gate_up"])
        first = t[:, :1024, :]
        assert first.shape == (256, 1024, 384)
        assert first.transform == "split_0_2"
        assert first.axis == 1
        second = t[:, 1024:, :]
        assert second.transform == "split_1_2"
        # bare-slice path (axis 0)
        t2 = _TrackedTensor((8, 4), "F16", sources=["a"])
        assert t2[:4].transform == "split_0_2"

    def test_getitem_non_half_stays_slice(self):
        t = _TrackedTensor((256, 2048, 384), "F16", sources=["a"])
        assert t[:, :512, :].transform == "slice"

    def test_getitem_none_broadcast(self):
        t = _TrackedTensor((4, 8), "F16", sources=["a"])
        r = t[:, None, :]
        assert r.shape == (4, 1, 8)

    def test_astype(self):
        t = _TrackedTensor((4, 8), "F16", sources=["a"])
        r = t.astype("BF16")
        assert r.dtype == "BF16"
        assert r.shape == (4, 8)

    def test_arithmetic_preserves_sources(self):
        t = _TrackedTensor((4, 8), "F16", sources=["a"])
        r = t + 1.0
        assert r.sources == ["a"]
        assert r.transform == "add"

    def test_transpose_property(self):
        t = _TrackedTensor((4, 8), "F16", sources=["a"])
        r = t.T
        assert r.shape == (8, 4)

    def test_moveaxis_method(self):
        t = _TrackedTensor((2, 3, 4), "F16", sources=["a"])
        assert t.moveaxis(0, 2).shape == (3, 4, 2)
        assert t.moveaxis(0, 2).transform == "moveaxis_0_2"
        # negative axes normalized
        assert t.moveaxis(-1, 0).transform == "moveaxis_2_0"

    def test_transpose_method(self):
        t = _TrackedTensor((2, 3, 4), "F16", sources=["a"])
        assert t.transpose(2, 0, 1).shape == (4, 2, 3)
        assert t.transpose(2, 0, 1).transform == "transpose_2_0_1"
        # no-args reverses all axes
        assert t.transpose().transform == "transpose_2_1_0"

    def test_swapaxes_method(self):
        t = _TrackedTensor((2, 3, 4), "F16", sources=["a"])
        r = t.swapaxes(-1, -2)
        assert r.shape == (2, 4, 3)
        assert r.transform == "transpose_0_2_1"
        assert r.sources == ["a"]
        assert r.recipe == [("transpose", (0, 2, 1))]

    def test_expand_dims_method(self):
        t = _TrackedTensor((2, 3), "F16", sources=["a"])
        r = t.expand_dims(axis=0)
        assert r.shape == (1, 2, 3)
        assert r.transform == "expand_dims"
        assert r.recipe == [("expand_dims", (0,))]

    def test_expand_dims_multiple_axes(self):
        t = _TrackedTensor((2, 3), "F16", sources=["a"])
        r = t.expand_dims(axis=(0, -2))
        assert r.shape == (1, 2, 1, 3)
        assert r.recipe == [("expand_dims", (0, 2))]

    def test_getitem_ellipsis_half_split(self):
        # Sanitize patterns like gate_up[..., :mid, :] must round-trip through
        # the tracked-tensor dry run so streaming discovery covers low-RAM
        # quantization paths (see #1204).
        t = _TrackedTensor((256, 2048, 384), "F16", sources=["gate_up"])
        first = t[..., :1024, :]
        assert first.shape == (256, 1024, 384)
        assert first.transform == "split_0_2"
        assert first.axis == 1
        second = t[..., 1024:, :]
        assert second.transform == "split_1_2"

    def test_getitem_ellipsis_trailing(self):
        t = _TrackedTensor((4, 8, 16), "F16", sources=["a"])
        r = t[..., :4]
        assert r.shape == (4, 8, 4)
        assert r.transform == "slice"

    def test_getitem_ellipsis_zero_pad(self):
        # Ellipsis with no axes to fill (rank already covered)
        t = _TrackedTensor((4, 8), "F16", sources=["a"])
        r = t[..., 0:4, :]
        assert r.shape == (4, 8)

    def test_getitem_ellipsis_middle(self):
        t = _TrackedTensor((2, 3, 4, 5), "F16", sources=["a"])
        r = t[0, ..., 2:4]
        assert r.shape == (3, 4, 2)

    def test_getitem_multiple_ellipsis_raises(self):
        t = _TrackedTensor((2, 3, 4), "F16", sources=["a"])
        with pytest.raises(ValueError):
            t[..., :2, ...]

    def test_size_property(self):
        t = _TrackedTensor((4, 8), "F16", sources=["a"])
        assert t.size == 32


# =============================================================================
# Test _discover_sanitize_plan
# =============================================================================


@pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
class TestDiscoverSanitizePlan:
    @pytest.fixture
    def sf_file(self, tmp_path):
        path = tmp_path / "weights.safetensors"
        tensors = {
            "model.layers.0.self_attn.q_proj.weight": np.random.randn(8, 8).astype(
                np.float16
            ),
            "model.layers.0.self_attn.k_proj.weight": np.random.randn(4, 8).astype(
                np.float16
            ),
            "model.layers.0.mlp.gate_proj.weight": np.random.randn(16, 8).astype(
                np.float16
            ),
            "model.embed_tokens.weight": np.random.randn(32, 8).astype(np.float16),
        }
        _write_safetensors(str(path), tensors)
        return str(path), tensors

    def test_passthrough_sanitize(self, sf_file):
        path, tensors = sf_file
        idx = _LazyTensorIndex([path])

        def identity_sanitize(weights):
            return weights

        plan = _discover_sanitize_plan(identity_sanitize, idx)
        assert plan is not None
        assert set(plan.keys()) == set(tensors.keys())
        for k, info in plan.items():
            assert info["transform"] == "passthrough"
            assert info["sources"] == [k]

    def test_overlapping_discoveries_restore_mlx_functions(self, sf_file):
        idx = _LazyTensorIndex([sf_file[0]])
        real_eval, real_stack = mx.eval, mx.stack
        entered, first_done = threading.Event(), threading.Event()

        def second(weights):
            entered.set()
            first_done.wait(5)
            return weights

        other = threading.Thread(target=_discover_sanitize_plan, args=(second, idx))

        def first(weights):
            other.start()
            # Unserialized, the second run saves this run's stand-ins here.
            entered.wait(0.2)
            return weights

        _discover_sanitize_plan(first, idx)
        first_done.set()
        other.join(5)
        assert mx.eval is real_eval and mx.stack is real_stack

    def test_transpose_replays_only_a_whole_lineage(self, sf_file):
        idx = _LazyTensorIndex([sf_file[0]])
        key = "model.embed_tokens.weight"

        def plain(weights):
            return {"t": weights[key].T}

        def split_then_transpose(weights):
            parts = mx.split(weights[key], 4)
            return {f"p{i}": p.T for i, p in enumerate(parts)}

        assert _discover_sanitize_plan(plain, idx)["t"]["transform"] == "transpose_1_0"
        with pytest.raises(ValueError, match="non-replayable"):
            _discover_sanitize_plan(split_then_transpose, idx)

    def test_rename_sanitize(self, sf_file):
        path, tensors = sf_file
        idx = _LazyTensorIndex([path])

        def rename_sanitize(weights):
            return {k.replace("model.", "renamed."): v for k, v in weights.items()}

        plan = _discover_sanitize_plan(rename_sanitize, idx)
        assert plan is not None
        for k in plan:
            assert k.startswith("renamed.")

    def test_drop_key_sanitize(self, sf_file):
        path, tensors = sf_file
        idx = _LazyTensorIndex([path])

        def drop_sanitize(weights):
            return {k: v for k, v in weights.items() if "embed" not in k}

        plan = _discover_sanitize_plan(drop_sanitize, idx)
        assert plan is not None
        assert "model.embed_tokens.weight" not in plan
        assert len(plan) == len(tensors) - 1

    def test_safetensors_dtype_supports_issubdtype_sanitize(self, sf_file):
        path, tensors = sf_file
        idx = _LazyTensorIndex([path])

        def cast_floating_sanitize(weights):
            return {
                key: (
                    value.astype(mx.float32)
                    if mx.issubdtype(value.dtype, mx.floating)
                    else value
                )
                for key, value in weights.items()
            }

        plan = _discover_sanitize_plan(cast_floating_sanitize, idx)

        assert set(plan) == set(tensors)
        assert all(info["transform"] == "astype" for info in plan.values())

    def test_swapaxes_sanitize(self, sf_file):
        path, _tensors = sf_file
        idx = _LazyTensorIndex([path])

        def swapaxes_sanitize(weights):
            key = "model.layers.0.self_attn.q_proj.weight"
            return {"q_swapped.weight": weights[key].swapaxes(-1, -2)}

        plan = _discover_sanitize_plan(swapaxes_sanitize, idx)
        assert plan["q_swapped.weight"]["shape"] == (8, 8)
        assert plan["q_swapped.weight"]["transform"] == "transpose_1_0"

    def test_slice_sanitize_replays(self, sf_file):
        path, tensors = sf_file
        idx = _LazyTensorIndex([path])

        def slice_sanitize(weights):
            return {k: v[:, :3] for k, v in weights.items()}

        plan = _discover_sanitize_plan(slice_sanitize, idx)
        discovered = _DiscoveredPlan(plan, idx)
        key = "model.layers.0.self_attn.q_proj.weight"
        arr = discovered.pop(key)
        np.testing.assert_allclose(
            np.array(arr),
            tensors[key][:, :3],
            rtol=1e-3,
            atol=1e-3,
        )

    def test_reshape_slice_swapaxes_sanitize_replays(self, tmp_path):
        path = tmp_path / "weights.safetensors"
        tensor = np.arange(2 * 6 * 4, dtype=np.float16).reshape(12, 4)
        _write_safetensors(str(path), {"kv_b_proj.weight": tensor})
        idx = _LazyTensorIndex([str(path)])

        def glm_like_sanitize(weights):
            v = weights["kv_b_proj.weight"].reshape(2, 6, -1)
            return {
                "embed_q.weight": v[:, :2, :].swapaxes(-1, -2),
                "unembed_out.weight": v[:, 2:, :],
            }

        plan = _discover_sanitize_plan(glm_like_sanitize, idx)
        discovered = _DiscoveredPlan(plan, idx)

        expected = tensor.reshape(2, 6, 4)
        embed_q = discovered.pop("embed_q.weight")
        unembed_out = discovered.pop("unembed_out.weight")

        np.testing.assert_allclose(
            np.array(embed_q),
            expected[:, :2, :].swapaxes(-1, -2),
            rtol=1e-3,
            atol=1e-3,
        )
        np.testing.assert_allclose(
            np.array(unembed_out),
            expected[:, 2:, :],
            rtol=1e-3,
            atol=1e-3,
        )

    def test_concatenate_moveaxis_sanitize_replays(self, tmp_path):
        path = tmp_path / "weights.safetensors"
        tensors = {
            f"conv.{index}.weight": np.full((2, 3, 1), index, dtype=np.float16)
            for index in range(3)
        }
        _write_safetensors(str(path), tensors)
        idx = _LazyTensorIndex([str(path)])

        def sanitize(weights):
            fused = mx.concatenate(list(weights.values()), axis=1)
            return {"conv.weight": fused.moveaxis(2, 1)}

        plan = _discover_sanitize_plan(sanitize, idx)
        assert plan["conv.weight"]["transform"] == "expr"
        result = _DiscoveredPlan(plan, idx).pop("conv.weight")
        expected = np.concatenate(list(tensors.values()), axis=1).transpose(0, 2, 1)

        np.testing.assert_array_equal(np.array(result), expected)

    def test_expand_dims_sanitize_replays(self, tmp_path):
        path = tmp_path / "weights.safetensors"
        tensor = np.arange(6, dtype=np.float16).reshape(2, 3)
        _write_safetensors(str(path), {"shared_down.weight": tensor})
        idx = _LazyTensorIndex([str(path)])

        def sanitize(weights):
            return {
                "shared_down.weight": mx.expand_dims(
                    weights["shared_down.weight"], axis=0
                )
            }

        plan = _discover_sanitize_plan(sanitize, idx)
        assert plan["shared_down.weight"]["shape"] == (1, 2, 3)
        assert plan["shared_down.weight"]["recipe"] == [("expand_dims", (0,))]

        result = _DiscoveredPlan(plan, idx).pop("shared_down.weight")
        np.testing.assert_array_equal(np.array(result), tensor[None, :, :])

    def test_squeeze_sanitize_replays(self, tmp_path):
        # ERNIE-4.5 MoE stores its correction bias as [1, E] and squeezes it.
        path = tmp_path / "weights.safetensors"
        tensor = np.arange(4, dtype=np.float16).reshape(1, 4)
        _write_safetensors(str(path), {"moe_statics.bias": tensor})
        idx = _LazyTensorIndex([str(path)])

        def sanitize(weights):
            bias = weights["moe_statics.bias"]
            return {"bias": bias.squeeze(0) if bias.ndim == 2 else bias}

        plan = _discover_sanitize_plan(sanitize, idx)
        assert plan["bias"]["shape"] == (4,)

        result = _DiscoveredPlan(plan, idx).pop("bias")
        np.testing.assert_array_equal(np.array(result), tensor[0])

    def test_minimax_shared_expert_sanitize_replays(self, tmp_path):
        path = tmp_path / "weights.safetensors"
        tensors = {}
        for name, start in (
            ("experts.0.w1.weight", 0),
            ("experts.1.w1.weight", 10),
            ("experts.0.w3.weight", 20),
            ("experts.1.w3.weight", 30),
            ("shared.gate.weight", 40),
            ("shared.up.weight", 50),
            ("experts.0.w2.weight", 60),
            ("experts.1.w2.weight", 70),
            ("shared.down.weight", 80),
        ):
            tensors[name] = (np.arange(6, dtype=np.float16) + start).reshape(2, 3)
        _write_safetensors(str(path), tensors)
        idx = _LazyTensorIndex([str(path)])

        def sanitize(weights):
            weights = dict(weights)
            gate = mx.stack(
                [weights.pop("experts.0.w1.weight"), weights.pop("experts.1.w1.weight")]
            )
            up = mx.stack(
                [weights.pop("experts.0.w3.weight"), weights.pop("experts.1.w3.weight")]
            )
            routed_gate_up = mx.concatenate([gate, up], axis=1)
            shared_gate_up = mx.expand_dims(
                mx.concatenate(
                    [
                        weights.pop("shared.gate.weight"),
                        weights.pop("shared.up.weight"),
                    ],
                    axis=0,
                ),
                axis=0,
            )
            down = mx.stack(
                [weights.pop("experts.0.w2.weight"), weights.pop("experts.1.w2.weight")]
            )
            shared_down = mx.expand_dims(weights.pop("shared.down.weight"), axis=0)
            return {
                "switch.gate_up.weight": mx.concatenate(
                    [routed_gate_up, shared_gate_up], axis=0
                ),
                "switch.down.weight": mx.concatenate([down, shared_down], axis=0),
            }

        plan = _discover_sanitize_plan(sanitize, idx)
        assert plan["switch.gate_up.weight"]["transform"] == "expr"
        assert plan["switch.gate_up.weight"]["shape"] == (3, 4, 3)
        assert plan["switch.down.weight"]["transform"] == "expr"
        assert plan["switch.down.weight"]["shape"] == (3, 2, 3)

        discovered = _DiscoveredPlan(plan, idx)
        gate = np.stack(
            [tensors["experts.0.w1.weight"], tensors["experts.1.w1.weight"]]
        )
        up = np.stack([tensors["experts.0.w3.weight"], tensors["experts.1.w3.weight"]])
        expected_gate_up = np.concatenate(
            [
                np.concatenate([gate, up], axis=1),
                np.concatenate(
                    [tensors["shared.gate.weight"], tensors["shared.up.weight"]],
                    axis=0,
                )[None, :, :],
            ],
            axis=0,
        )
        expected_down = np.concatenate(
            [
                np.stack(
                    [
                        tensors["experts.0.w2.weight"],
                        tensors["experts.1.w2.weight"],
                    ]
                ),
                tensors["shared.down.weight"][None, :, :],
            ],
            axis=0,
        )

        np.testing.assert_array_equal(
            np.array(discovered.pop("switch.gate_up.weight")), expected_gate_up
        )
        np.testing.assert_array_equal(
            np.array(discovered.pop("switch.down.weight")), expected_down
        )


# =============================================================================
# Test _model_exceeds_ram guard
# =============================================================================


class TestModelExceedsRamGuard:
    """Tests for the full-model calibration memory admission guard."""

    @pytest.fixture
    def sf_file(self, tmp_path):
        if not HAS_MLX:
            pytest.skip("mlx not available")
        from safetensors.numpy import save_file as np_save

        tensors = {
            "weight_a": np.zeros((128, 256), dtype=np.float32),
            "weight_b": np.zeros((64, 128), dtype=np.float32),
        }
        path = tmp_path / "test.safetensors"
        np_save(tensors, str(path))
        expected_bytes = (128 * 256 + 64 * 128) * 4
        return path, expected_bytes

    def test_lazy_index_nbytes_matches_tensor_sizes(self, sf_file):
        path, expected_bytes = sf_file
        idx = _LazyTensorIndex([path])
        assert idx.nbytes() == expected_bytes

    def test_checkpoint_storage_includes_safetensors_header(self, sf_file):
        path, expected_bytes = sf_file

        assert _checkpoint_storage_bytes([path]) == path.stat().st_size
        assert path.stat().st_size > expected_bytes

    def test_checkpoint_storage_counts_hidden_fp8_scales(self, tmp_path):
        weight = np.zeros((64, 64), dtype=np.uint8)
        scales = np.full((64, 2), 127, dtype=np.uint8)
        path = tmp_path / "mxfp8.safetensors"
        _write_safetensors(
            str(path),
            {
                "layer.weight": (
                    weight.tobytes(),
                    list(weight.shape),
                    "F8_E4M3",
                ),
                "layer.weight_scale_inv": (
                    scales.tobytes(),
                    list(scales.shape),
                    "U8",
                ),
            },
        )

        index = _LazyTensorIndex([path])

        assert index.nbytes() == weight.nbytes
        assert _checkpoint_storage_bytes([path]) >= weight.nbytes + scales.nbytes

    def test_qwen4_calibration_charges_only_touched_resident_storage(self, tmp_path):
        from safetensors.numpy import save_file as np_save

        from omlx.oq import _calibration_resident_checkpoint_bytes

        resident = np.zeros((32, 64), dtype=np.float16)
        ple_weight = np.zeros((256, 20), dtype=np.uint32)
        ple_scales = np.zeros((256, 5), dtype=np.float16)
        ple_biases = np.zeros((256, 5), dtype=np.float16)
        vision = np.zeros((16, 64), dtype=np.float16)
        lm_head = np.zeros((32, 64), dtype=np.float16)
        ple = (
            "language_model.model.layers.1.ple.ple_embedding."
            "ngram_embedding.shards.0"
        )
        tensors = {
            "language_model.model.layers.0.self_attn.q_proj.weight": resident,
            f"{ple}.weight": ple_weight,
            f"{ple}.scales": ple_scales,
            f"{ple}.biases": ple_biases,
            "vision_tower.blocks.0.attn.q_proj.weight": vision,
            "language_model.lm_head.weight": lm_head,
        }
        path = tmp_path / "model.safetensors"
        np_save(tensors, str(path))
        config = {
            "model_type": "qwen4_exp",
            "text_config": {"model_type": "qwen4_exp_text"},
        }

        deferred = sum(
            tensor.nbytes
            for name, tensor in tensors.items()
            if name.startswith(ple)
            or name.startswith("vision_tower.")
            or name.endswith("lm_head.weight")
        )
        assert _calibration_resident_checkpoint_bytes(tmp_path, config) == (
            path.stat().st_size - deferred
        )

    def test_non_qwen4_resident_accounting_remains_complete_storage(self, tmp_path):
        from safetensors.numpy import save_file as np_save

        from omlx.oq import _calibration_resident_checkpoint_bytes

        path = tmp_path / "model.safetensors"
        np_save(
            {
                "model.layers.0.weight": np.zeros((32, 64), dtype=np.float16),
                # A similarly named tensor has no mmap contract on other models.
                "model.ngram_embedding.shards.0.weight": np.zeros(
                    (128, 64), dtype=np.float16
                ),
            },
            str(path),
        )

        assert _calibration_resident_checkpoint_bytes(
            tmp_path, {"model_type": "llama"}
        ) == path.stat().st_size

    @pytest.mark.parametrize("capacity_gib", [16, 32, 64])
    def test_budget_reserves_25_percent_on_smaller_systems(
        self, monkeypatch, capacity_gib
    ):
        from omlx import oq as oq_module

        gib = 1024**3
        capacity = capacity_gib * gib
        monkeypatch.setattr(
            oq_module, "_system_available_memory_bytes", lambda: capacity
        )
        monkeypatch.setattr(
            oq_module, "_metal_available_memory_bytes", lambda: capacity
        )

        budget = _calibration_memory_budget()

        assert budget["capacity_bytes"] == capacity
        assert budget["model_limit_bytes"] == int(capacity * 0.75)
        assert budget["reserve_bytes"] == capacity - int(capacity * 0.75)

    def test_budget_uses_smaller_metal_working_set(self, monkeypatch):
        from omlx import oq as oq_module

        gib = 1024**3
        monkeypatch.setattr(
            oq_module, "_system_available_memory_bytes", lambda: 512 * gib
        )
        monkeypatch.setattr(
            oq_module, "_metal_available_memory_bytes", lambda: 464 * gib
        )

        budget = _calibration_memory_budget(413 * gib)

        assert budget["capacity_bytes"] == 464 * gib
        assert budget["model_limit_bytes"] == 348 * gib
        assert budget["requires_proxy"] is True

    def test_guard_boundary_is_strict(self, monkeypatch):
        from omlx import oq as oq_module

        capacity = 4000
        monkeypatch.setattr(
            oq_module, "_system_available_memory_bytes", lambda: capacity
        )
        monkeypatch.setattr(
            oq_module, "_metal_available_memory_bytes", lambda: capacity
        )

        at_limit = int(capacity * _MAX_MODEL_RAM_FRACTION)
        assert _calibration_memory_budget(at_limit)["requires_proxy"] is False
        assert _calibration_memory_budget(at_limit + 1)["requires_proxy"] is True

    def test_budget_uses_live_memory_pressure(self, monkeypatch):
        from omlx import oq as oq_module

        gib = 1024**3
        monkeypatch.setattr(
            oq_module, "_system_available_memory_bytes", lambda: int(72.9 * gib)
        )
        monkeypatch.setattr(
            oq_module, "_metal_available_memory_bytes", lambda: int(107.5 * gib)
        )

        budget = _calibration_memory_budget(int(67.0 * gib))

        capacity = int(72.9 * gib)
        assert budget["capacity_bytes"] == capacity
        assert budget["model_limit_bytes"] == int(capacity * 0.75)
        assert budget["requires_proxy"] is True


class TestOqeCalibrationBatchPlan:
    def test_qwen4_calibration_forces_ssd_ple_and_keeps_mtp(self):
        from omlx.oq import _calibration_model_settings

        settings = _calibration_model_settings(
            {"model_type": "qwen4_exp"},
            has_mtp_heads=True,
            has_mtp_weights=True,
        )

        assert settings.qwen4_ple_ssd_offload is True
        assert settings.mtp_enabled is True

    def test_ordinary_non_mtp_calibration_has_no_serving_override(self):
        from omlx.oq import _calibration_model_settings

        assert (
            _calibration_model_settings(
                {"model_type": "llama"},
                has_mtp_heads=False,
                has_mtp_weights=False,
            )
            is None
        )

    def test_subtracts_lazy_model_footprint(self, monkeypatch):
        from omlx import oq as oq_module

        gib = 1024**3
        monkeypatch.setattr(
            oq_module, "_system_available_memory_bytes", lambda: 64 * gib
        )
        monkeypatch.setattr(
            oq_module, "_metal_available_memory_bytes", lambda: 48 * gib
        )

        plan = _oqe_calibration_batch_plan(
            {"hidden_size": 4096},
            requested_samples=128,
            seq_length=512,
            model_bytes=40 * gib,
        )

        assert plan["live_available_bytes"] == 48 * gib
        assert plan["remaining_available_bytes"] == 8 * gib
        assert plan["fits_one_sample"] is True

    def test_near_limit_falls_back_to_one_sample(self, monkeypatch):
        from omlx import oq as oq_module

        mib = 1024**2
        live = 1024 * mib
        monkeypatch.setattr(oq_module, "_system_available_memory_bytes", lambda: live)
        monkeypatch.setattr(oq_module, "_metal_available_memory_bytes", lambda: live)

        plan = _oqe_calibration_batch_plan(
            {"hidden_size": 4096},
            requested_samples=128,
            seq_length=512,
            model_bytes=1000 * mib,
        )

        assert plan["micro_batch_size"] == 1
        assert plan["fits_one_sample"] is True

    def test_reports_when_one_sample_cannot_fit(self, monkeypatch):
        from omlx import oq as oq_module

        mib = 1024**2
        live = 1024 * mib
        monkeypatch.setattr(oq_module, "_system_available_memory_bytes", lambda: live)
        monkeypatch.setattr(oq_module, "_metal_available_memory_bytes", lambda: live)

        plan = _oqe_calibration_batch_plan(
            {"hidden_size": 4096},
            requested_samples=128,
            seq_length=512,
            model_bytes=1020 * mib,
        )

        assert plan["micro_batch_size"] == 1
        assert plan["fits_one_sample"] is False

    def test_gemma4_shared_kv_state_reduces_micro_batch(self, monkeypatch):
        from omlx import oq as oq_module

        gib = 1024**3
        monkeypatch.setattr(
            oq_module, "_system_available_memory_bytes", lambda: 512 * gib
        )
        monkeypatch.setattr(
            oq_module, "_metal_available_memory_bytes", lambda: 464 * gib
        )
        dense = _oqe_calibration_batch_plan(
            {
                "model_type": "gemma4",
                "text_config": {
                    "model_type": "gemma4_text",
                    "hidden_size": 2560,
                    "num_hidden_layers": 42,
                    "num_key_value_heads": 2,
                    "num_kv_shared_layers": 0,
                    "hidden_size_per_layer_input": 0,
                    "head_dim": 256,
                    "global_head_dim": 512,
                },
            },
            requested_samples=128,
            seq_length=512,
            model_bytes=15 * gib,
        )
        e4b = _oqe_calibration_batch_plan(
            {
                "model_type": "gemma4",
                "text_config": {
                    "model_type": "gemma4_text",
                    "hidden_size": 2560,
                    "num_hidden_layers": 42,
                    "num_key_value_heads": 2,
                    "num_kv_shared_layers": 18,
                    "hidden_size_per_layer_input": 256,
                    "head_dim": 256,
                    "global_head_dim": 512,
                    "layer_types": ["sliding_attention"] * 20
                    + ["full_attention"] * 4
                    + ["sliding_attention"] * 18,
                },
            },
            requested_samples=128,
            seq_length=512,
            model_bytes=15 * gib,
        )

        assert dense["gemma4_state_bytes"] == 0
        assert e4b["gemma4_state_bytes"] > 0
        assert e4b["estimated_sample_bytes"] > dense["estimated_sample_bytes"]
        assert e4b["micro_batch_size"] < dense["micro_batch_size"]


class TestQuantProgressTotalBytes:
    def test_uses_logical_plan_when_larger_than_source(self, tmp_path):
        source = tmp_path / "model"
        source.mkdir()
        (source / "model.safetensors").write_bytes(b"x" * 100)

        class FakeWeights:
            _plan = {"large.weight": {"shape": (50, 4)}}

            def nbytes(self):
                return 100

        assert _progress_total_bytes(FakeWeights(), source) == 400


class TestBuildProxyForSensitivity:
    """Tests for the auto-built sensitivity proxy.

    The proxy is created when the source model exceeds available RAM and the
    user has not supplied a pre-quantized model via sensitivity_model_path.
    Without it, quantize_oq_streaming aborts with a RuntimeError.
    """

    def test_invokes_streaming_proxy_builder(self, tmp_path, monkeypatch):
        """Proxy build uses oQ's streaming writer, not mlx_lm.convert."""
        from omlx import oq as _oq

        calls = []

        def _fake_build(
            model_path,
            output_path,
            *,
            dtype,
            trust_remote_code=False,
            preserve_mtp=False,
        ):
            calls.append(
                (model_path, output_path, dtype, trust_remote_code, preserve_mtp)
            )
            output_path.mkdir()

        monkeypatch.setattr(_oq, "_build_streaming_proxy_for_sensitivity", _fake_build)
        proxy_dir = _build_proxy_for_sensitivity(
            str(tmp_path / "src_model"),
            dtype="bfloat16",
            trust_remote_code=True,
        )

        assert calls == [
            (str(tmp_path / "src_model"), proxy_dir, "bfloat16", True, False)
        ]
        assert proxy_dir.exists()

    def test_returns_path_under_system_temp(self, tmp_path):
        """Proxy lives under the system temp dir, not next to the source."""
        import tempfile

        from omlx import oq as _oq

        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setattr(
            _oq,
            "_build_streaming_proxy_for_sensitivity",
            lambda _model, output, **_kwargs: output.mkdir(),
        )
        try:
            proxy_dir = _build_proxy_for_sensitivity(
                str(tmp_path / "src_model"), dtype="bfloat16"
            )
        finally:
            monkeypatch.undo()
        # tempfile.gettempdir() is the system temp root (e.g. /tmp).
        assert str(proxy_dir).startswith(tempfile.gettempdir())
        assert proxy_dir.name.startswith("omlx_oq_proxy_")

    def test_caller_is_responsible_for_cleanup(self, tmp_path):
        """The helper does not auto-delete the proxy; caller cleans up."""
        from omlx import oq as _oq

        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setattr(
            _oq,
            "_build_streaming_proxy_for_sensitivity",
            lambda _model, output, **_kwargs: output.mkdir(),
        )
        try:
            proxy_dir = _build_proxy_for_sensitivity(
                str(tmp_path / "src_model"), dtype="bfloat16"
            )
        finally:
            monkeypatch.undo()
        # The directory should still exist after the helper returns.
        assert proxy_dir.exists()

    def test_propagates_dtype_argument(self, tmp_path):
        """dtype is forwarded so the proxy matches the target output dtype."""
        from omlx import oq as _oq

        captured = {}

        def _fake_build(_model, output, **kwargs):
            captured.update(kwargs)
            output.mkdir()

        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setattr(_oq, "_build_streaming_proxy_for_sensitivity", _fake_build)
        try:
            _build_proxy_for_sensitivity(str(tmp_path / "src_model"), dtype="float16")
        finally:
            monkeypatch.undo()
        assert captured["dtype"] == "float16"

    def test_working_dir_pins_proxy_to_output_volume(self, tmp_path):
        """working_dir sets where mkdtemp anchors the proxy.

        Critical on Linux where /tmp can be tmpfs (RAM-backed): the caller
        passes the output volume so the proxy lands on actual disk and the
        OOM-driven proxy build does not defeat itself.
        """
        anchor = tmp_path / "out_volume"
        anchor.mkdir()
        from omlx import oq as _oq

        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setattr(
            _oq,
            "_build_streaming_proxy_for_sensitivity",
            lambda _model, output, **_kwargs: output.mkdir(),
        )
        try:
            proxy_dir = _build_proxy_for_sensitivity(
                str(tmp_path / "src_model"),
                dtype="bfloat16",
                working_dir=str(anchor),
            )
        finally:
            monkeypatch.undo()
        assert proxy_dir.parent == anchor

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    def test_streaming_proxy_writes_loadable_quantized_config(self, tmp_path):
        """The streaming proxy can quantize from safetensors without convert()."""
        from safetensors.numpy import save_file as np_save

        src = tmp_path / "src"
        out = tmp_path / "proxy"
        src.mkdir()
        (src / "config.json").write_text(
            json.dumps({"model_type": "llama", "num_hidden_layers": 1}),
            encoding="utf-8",
        )
        np_save(
            {
                "model.layers.0.self_attn.q_proj.weight": np.ones(
                    (8, 64), dtype=np.float16
                ),
                "model.layers.0.input_layernorm.weight": np.ones(
                    (64,), dtype=np.float16
                ),
            },
            str(src / "model.safetensors"),
        )

        with (
            patch("omlx.oq._build_model_sanitizer", return_value=None),
            patch("omlx.oq._build_non_quantizable_set", return_value=set()),
        ):
            _build_streaming_proxy_for_sensitivity(str(src), out, dtype="bfloat16")

        config = json.loads((out / "config.json").read_text(encoding="utf-8"))
        assert config["quantization"]["bits"] == _PROXY_QUANT_BITS
        assert config["quantization"]["group_size"] == _PROXY_QUANT_GROUP_SIZE
        assert (out / "model.safetensors").exists()

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    def test_qwen4_streaming_proxy_records_group32_for_ngram_table(self, tmp_path):
        """The BF16-source calibration proxy must match Qwen4 PLE layout."""
        from safetensors.numpy import save_file as np_save

        src = tmp_path / "src"
        out = tmp_path / "proxy"
        src.mkdir()
        (src / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "qwen4_exp",
                    "text_config": {"model_type": "qwen4_exp_text"},
                }
            ),
            encoding="utf-8",
        )
        prefix = "model.language_model.layers.1.ple"
        table = f"{prefix}.ple_embedding.ngram_embedding.shard_0"
        np_save(
            {
                f"{table}.weight": np.ones((2, 160), dtype=np.float16),
                f"{prefix}.key_proj.weight": np.ones(
                    (32, 256), dtype=np.float16
                ),
                f"{prefix}.value_proj.weight": np.ones(
                    (32, 256), dtype=np.float16
                ),
            },
            str(src / "model.safetensors"),
        )

        with (
            patch("omlx.oq._build_model_sanitizer", return_value=None),
            patch("omlx.oq._build_non_quantizable_set", return_value=set()),
        ):
            _build_streaming_proxy_for_sensitivity(str(src), out, dtype="bfloat16")

        config = json.loads((out / "config.json").read_text(encoding="utf-8"))
        quantization = config["quantization"]
        assert quantization["group_size"] == _PROXY_QUANT_GROUP_SIZE
        assert quantization[table] == {
            "bits": _PROXY_QUANT_BITS,
            "group_size": 32,
            "mode": "affine",
        }
        assert f"{prefix}.key_proj" not in quantization
        assert f"{prefix}.value_proj" not in quantization

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    def test_qwen4_proxy_quantizes_packed_experts_and_preserves_mtp_vision(
        self, tmp_path, monkeypatch
    ):
        """Exercise the source layout that produced the 263.1 GiB proxy."""
        from safetensors import safe_open
        from safetensors.numpy import save_file as np_save

        src = tmp_path / "src"
        out = tmp_path / "proxy"
        src.mkdir()
        config = {
            "model_type": "qwen4_exp",
            "architectures": ["Qwen4ExpForConditionalGeneration"],
            "text_config": {"model_type": "qwen4_exp_text"},
            "vision_config": {"hidden_size": 16},
        }
        (src / "config.json").write_text(json.dumps(config), encoding="utf-8")
        raw = "model.language_model.layers.0.mlp.experts"
        ngram = (
            "model.language_model.layers.0.ple.ple_embedding."
            "ngram_embedding.shard_0"
        )
        vision = "model.visual.blocks.0.attn.q_proj.weight"
        np_save(
            {
                f"{raw}.gate_up_proj": np.ones((2, 128, 64), dtype=np.float16),
                f"{raw}.down_proj": np.ones((2, 64, 64), dtype=np.float16),
                f"{ngram}.weight": np.ones((4, 160), dtype=np.float16),
                "mtp.fc_hidden.weight": np.ones((64, 64), dtype=np.float16),
                vision: np.ones((16, 64), dtype=np.float16),
            },
            str(src / "model.safetensors"),
        )

        def qwen4_sanitize(weights):
            gate_up = weights.pop(f"{raw}.gate_up_proj")
            gate, up = mx.split(gate_up, 2, axis=-2)
            prefix = "language_model.model.layers.0.mlp.switch_mlp"
            weights[f"{prefix}.gate_proj.weight"] = gate
            weights[f"{prefix}.up_proj.weight"] = up
            weights[f"{prefix}.down_proj.weight"] = weights.pop(
                f"{raw}.down_proj"
            )
            return weights

        monkeypatch.setattr(
            "omlx.oq._build_model_sanitizer",
            lambda *_args, **_kwargs: qwen4_sanitize,
        )
        monkeypatch.setattr("omlx.oq._build_non_quantizable_set", lambda _c: set())
        _build_streaming_proxy_for_sensitivity(
            str(src),
            out,
            dtype="bfloat16",
            preserve_mtp=True,
        )

        keys = set()
        for path in out.glob("*.safetensors"):
            with safe_open(str(path), framework="numpy") as file:
                keys.update(file.keys())
        prefix = "language_model.model.layers.0.mlp.switch_mlp"
        for projection in ("gate_proj", "up_proj", "down_proj"):
            assert f"{prefix}.{projection}.scales" in keys
        assert not any("mlp.experts.gate_up_proj" in key for key in keys)
        assert f"{ngram}.scales" in keys
        assert "mtp.fc_hidden.scales" in keys
        assert vision in keys
        assert vision.removesuffix(".weight") + ".scales" not in keys

        quantization = json.loads((out / "config.json").read_text())["quantization"]
        assert quantization[ngram]["group_size"] == 32


class TestSensitivityRequiredEnforcement:
    """Regression tests: quantize_oq_streaming must abort when sensitivity
    measurement cannot run, rather than silently producing an output that
    skipped the data-driven step.
    """

    def test_opt_out_with_model_exceeding_ram_raises(self, tmp_path, monkeypatch):
        """auto_proxy_sensitivity=False + model > RAM -> RuntimeError."""
        if not HAS_MLX:
            pytest.skip("mlx not available")
        from safetensors.numpy import save_file as np_save

        src = tmp_path / "src"
        src.mkdir()
        np_save(
            {"w": np.zeros((128, 256), dtype=np.float32)}, str(src / "w.safetensors")
        )
        (src / "config.json").write_text('{"model_type": "llama"}')

        # Force proxy admission by pretending no calibration memory is live.
        from omlx import oq as _oq
        from omlx import settings as _settings

        monkeypatch.setattr(_settings, "get_system_memory", lambda: 0)
        monkeypatch.setattr(_oq, "_system_available_memory_bytes", lambda: 0)
        monkeypatch.setattr(_oq, "_metal_available_memory_bytes", lambda: 0)

        with pytest.raises(RuntimeError, match="auto_proxy_sensitivity is disabled"):
            quantize_oq_streaming(
                str(src),
                str(tmp_path / "out"),
                4,
                auto_proxy_sensitivity=False,
            )

    def test_streaming_discovery_failure_with_model_exceeding_ram_raises(
        self, tmp_path, monkeypatch
    ):
        """#1204: discovery failure + model > RAM must hard-fail. The old
        behaviour was a silent ``logger.error`` followed by the source weight
        names landing in the output, which loaded with "Received N parameters
        not in model".

        Sensitivity measurement runs before sanitize-plan discovery, so
        reaching the discovery block with the model over RAM means the
        auto-proxy sensitivity path has to succeed first; the proxy build and
        measurement are stubbed so the run gets as far as discovery."""
        if not HAS_MLX:
            pytest.skip("mlx not available")
        from safetensors.numpy import save_file as np_save

        src = tmp_path / "src"
        src.mkdir()
        np_save(
            {"w": np.zeros((128, 256), dtype=np.float32)},
            str(src / "w.safetensors"),
        )
        (src / "config.json").write_text('{"model_type": "llama"}')

        from omlx import settings as _settings

        monkeypatch.setattr(_settings, "get_system_memory", lambda: 0)

        from omlx import oq as _oq

        monkeypatch.setattr(_oq, "_system_available_memory_bytes", lambda: 0)
        monkeypatch.setattr(_oq, "_metal_available_memory_bytes", lambda: 0)

        # Stub the auto-proxy sensitivity path so the run reaches discovery.
        monkeypatch.setattr(
            _oq, "_build_proxy_for_sensitivity", lambda *a, **k: tmp_path / "proxy"
        )
        monkeypatch.setattr(
            _oq, "_measure_sensitivity_from_quantized_model", lambda *a, **k: {0: 0.1}
        )

        # Force a sanitize_fn that fails during the tracked-tensor dry run,
        # mimicking an indexing pattern _TrackedTensor cannot trace.
        def _broken_sanitize(weights):
            raise NotImplementedError("simulated unsupported indexing pattern")

        monkeypatch.setattr(
            _oq, "_build_model_sanitizer", lambda *a, **k: _broken_sanitize
        )

        with pytest.raises(
            RuntimeError, match="streaming sanitize-plan discovery failed"
        ):
            quantize_oq_streaming(
                str(src),
                str(tmp_path / "out"),
                4,
                auto_proxy_sensitivity=True,
            )

    def test_proxy_build_failure_raises(self, tmp_path, monkeypatch):
        """auto_proxy_sensitivity=True + proxy build fails -> RuntimeError."""
        if not HAS_MLX:
            pytest.skip("mlx not available")
        from safetensors.numpy import save_file as np_save

        src = tmp_path / "src"
        src.mkdir()
        np_save(
            {"w": np.zeros((128, 256), dtype=np.float32)}, str(src / "w.safetensors")
        )
        (src / "config.json").write_text('{"model_type": "llama"}')

        from omlx import settings as _settings

        monkeypatch.setattr(_settings, "get_system_memory", lambda: 0)
        from omlx import oq as _oq

        monkeypatch.setattr(_oq, "_system_available_memory_bytes", lambda: 0)
        monkeypatch.setattr(_oq, "_metal_available_memory_bytes", lambda: 0)

        monkeypatch.setattr(
            _oq,
            "_build_streaming_proxy_for_sensitivity",
            MagicMock(side_effect=RuntimeError("simulated build fail")),
        )

        with pytest.raises(RuntimeError, match="auto-proxy sensitivity failed"):
            quantize_oq_streaming(
                str(src),
                str(tmp_path / "out"),
                4,
                auto_proxy_sensitivity=True,
            )

    def test_oversized_proxy_is_rejected_and_cleaned(self, tmp_path, monkeypatch):
        if not HAS_MLX:
            pytest.skip("mlx not available")
        from safetensors.numpy import save_file as np_save

        src = tmp_path / "src"
        src.mkdir()
        np_save(
            {"w": np.zeros((128, 256), dtype=np.float32)},
            str(src / "w.safetensors"),
        )
        (src / "config.json").write_text('{"model_type": "llama"}')

        from omlx import oq as oq_module

        monkeypatch.setattr(oq_module, "_system_available_memory_bytes", lambda: 1000)
        monkeypatch.setattr(oq_module, "_metal_available_memory_bytes", lambda: 1000)
        proxy = tmp_path / "proxy"

        def _fake_build(*_args, **_kwargs):
            proxy.mkdir()
            (proxy / "model.safetensors").write_bytes(b"x" * 800)
            return proxy

        monkeypatch.setattr(oq_module, "_build_proxy_for_sensitivity", _fake_build)

        with pytest.raises(RuntimeError, match="calibration proxy is still too large"):
            quantize_oq_streaming(
                str(src),
                str(tmp_path / "out"),
                4,
                auto_proxy_sensitivity=True,
            )

        assert not proxy.exists()

    def test_proxy_reuses_prebuild_live_budget(
        self, tmp_path, monkeypatch
    ):
        if not HAS_MLX:
            pytest.skip("mlx not available")
        from safetensors.numpy import save_file as np_save

        src = tmp_path / "src"
        src.mkdir()
        np_save(
            {"w": np.zeros((128, 256), dtype=np.float32)},
            str(src / "w.safetensors"),
        )
        (src / "config.json").write_text('{"model_type": "llama"}')

        from omlx import oq as oq_module

        system_available = MagicMock(side_effect=[1000, 1])
        monkeypatch.setattr(
            oq_module, "_system_available_memory_bytes", system_available
        )
        monkeypatch.setattr(oq_module, "_metal_available_memory_bytes", lambda: 1000)
        proxy = tmp_path / "proxy"
        build_proxy = MagicMock()

        def _fake_build(*_args, **_kwargs):
            build_proxy()
            proxy.mkdir()
            (proxy / "model.safetensors").write_bytes(b"x" * 100)
            return proxy

        def _fake_imatrix(*_args, load_path_factory=None, **_kwargs):
            assert load_path_factory is not None
            assert load_path_factory() == str(proxy)
            raise RuntimeError("stop after proxy selection")

        monkeypatch.setattr(oq_module, "_build_proxy_for_sensitivity", _fake_build)
        monkeypatch.setattr(oq_module, "_load_or_collect_imatrix", _fake_imatrix)

        with pytest.raises(RuntimeError, match="stop after proxy selection"):
            quantize_oq_streaming(
                str(src),
                str(tmp_path / "out"),
                4,
                enhanced=True,
            )

        build_proxy.assert_called_once()
        system_available.assert_called_once()
        assert not proxy.exists()


# =============================================================================
# Test on-the-fly FP8 dequant in _LazyTensorIndex
# =============================================================================


@pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
class TestOnTheFlyFp8Dequant:
    def test_qwen4_ple_bf16_shard_stays_on_standard_float_path(self, tmp_path):
        dense = mx.array(
            [
                [1.0, -0.5, 0.25, 2.0] * 8,
                [-1.0, 0.5, -0.25, -2.0] * 8,
            ],
            dtype=mx.bfloat16,
        )
        key = (
            "model.language_model.layers.1.ple.ple_embedding."
            "ngram_embedding.shard_0.weight"
        )
        path = str(tmp_path / "qwen4_ple_bf16.safetensors")
        _write_safetensors(
            path,
            {
                key: (
                    np.asarray(dense.view(mx.uint16)).tobytes(),
                    list(dense.shape),
                    "BF16",
                ),
            },
        )
        config = {
            "model_type": "qwen4_exp",
            "text_config": {
                "model_type": "qwen4_exp_text",
                "ple_layer_ids": [2],
                "split_ngram_parts": 1,
            },
        }

        idx = _LazyTensorIndex([path], config=config)

        assert idx.source_dtype(key) == "BF16"
        assert idx.logical_metadata()[key] == (tuple(dense.shape), "BF16")
        assert key not in idx._virtual
        loaded = idx.pop(key)
        mx.eval(loaded, dense)
        assert loaded.dtype == mx.bfloat16
        assert mx.array_equal(loaded, dense).item()

        from omlx.oq import _quantize_chunked

        weight, scales, biases = _quantize_chunked(
            loaded, group_size=32, bits=4, mode="affine"
        )
        mx.eval(weight, scales, biases)
        assert weight.dtype == mx.uint32
        assert weight.shape == (2, 4)
        assert scales.shape == biases.shape == (2, 1)

    def test_qwen4_ple_fp8_shard_is_decoded_before_affine_quantization(self, tmp_path):
        dense = mx.array(
            [
                [1.0, -0.5, 0.25, 2.0] * 8,
                [-1.0, 0.5, -0.25, -2.0] * 8,
            ],
            dtype=mx.bfloat16,
        )
        fp8 = mx.to_fp8(dense)
        key = (
            "model.language_model.layers.1.ple.ple_embedding."
            "ngram_embedding.shard_0.weight"
        )
        scale_key = (
            "model.language_model.layers.1.ple.ple_embedding."
            "ngram_embedding.weight_scale"
        )
        path = str(tmp_path / "qwen4_ple.safetensors")
        _write_safetensors(
            path,
            {
                key: (
                    np.asarray(fp8).tobytes(),
                    list(fp8.shape),
                    "F8_E4M3",
                ),
                scale_key: np.array([0.125], dtype=np.float16),
            },
        )
        config = {
            "model_type": "qwen4_exp",
            "text_config": {
                "model_type": "qwen4_exp_text",
                "ple_layer_ids": [2],
                "split_ngram_parts": 1,
            },
        }

        idx = _LazyTensorIndex([path], config=config)

        assert idx.source_dtype(key) == "F8_E4M3"
        assert idx.logical_metadata()[key] == (tuple(fp8.shape), "BF16")
        assert scale_key in idx
        decoded = idx.pop(key)
        expected = mx.from_fp8(fp8, dtype=mx.bfloat16)
        mx.eval(decoded, expected)
        assert decoded.dtype == mx.bfloat16
        assert mx.array_equal(decoded, expected).item()

        from omlx.oq import _quantize_chunked

        weight, scales, biases = _quantize_chunked(
            decoded, group_size=32, bits=4, mode="affine"
        )
        mx.eval(weight, scales, biases)
        assert weight.dtype == mx.uint32
        assert weight.shape == (2, 4)
        assert scales.shape == biases.shape == (2, 1)

    def test_qwen4_ple_virtual_decode_does_not_claim_other_models(self, tmp_path):
        raw = np.arange(64, dtype=np.uint8).reshape(2, 32)
        key = (
            "model.language_model.layers.1.ple.ple_embedding."
            "ngram_embedding.shard_0.weight"
        )
        path = str(tmp_path / "other_ple.safetensors")
        _write_safetensors(
            path,
            {key: (raw.tobytes(), list(raw.shape), "F8_E4M3")},
        )

        idx = _LazyTensorIndex([path], config={"model_type": "other"})

        assert idx.logical_metadata()[key] == (tuple(raw.shape), "F8_E4M3")
        assert idx[key].dtype == mx.uint8

    def test_vllm_scale_inv_convention(self, tmp_path):
        """vLLM convention: weight (F8_E4M3) + weight_scale_inv (F32)."""
        w = np.random.randint(0, 255, (128, 128), dtype=np.uint8)
        s = np.ones((1, 1), dtype=np.float32)
        path = str(tmp_path / "vllm.safetensors")
        _write_safetensors(
            path,
            {
                "layer.weight": (w.tobytes(), [128, 128], "F8_E4M3"),
                "layer.weight_scale_inv": s,
            },
        )
        idx = _LazyTensorIndex([path])
        assert len(idx._fp8_pairs) == 1
        assert "layer.weight" in idx
        assert "layer.weight_scale_inv" not in idx
        result = idx["layer.weight"]
        assert result.dtype == mx.bfloat16

    def test_minimax_mxfp8_u8_scale_inv_can_pass_through_bit_exact(self, tmp_path):
        weight = np.arange(64 * 64, dtype=np.uint8).reshape(64, 64)
        scales = np.arange(64 * 2, dtype=np.uint8).reshape(64, 2)
        path = str(tmp_path / "minimax_mxfp8.safetensors")
        _write_safetensors(
            path,
            {
                "layer.weight": (
                    weight.tobytes(),
                    list(weight.shape),
                    "F8_E4M3",
                ),
                "layer.weight_scale_inv": (
                    scales.tobytes(),
                    list(scales.shape),
                    "U8",
                ),
            },
        )

        conservative = _LazyTensorIndex([path])
        assert conservative.source_quant_info("layer.weight") is None

        native = _LazyTensorIndex([path], allow_mxfp8_scale_inv_passthrough=True)
        assert native.source_quant_info("layer.weight") == {
            "kind": "minimax_mxfp8",
            "bits": 8,
            "group_size": 32,
            "mode": "mxfp8",
        }
        packed_weight, packed_scales = native._load_packed("layer.weight")
        mx.eval(packed_weight, packed_scales)

        unpacked_bytes = np.asarray(packed_weight).view(np.uint8).reshape(weight.shape)
        np.testing.assert_array_equal(unpacked_bytes, weight)
        np.testing.assert_array_equal(np.asarray(packed_scales), scales)

    def test_mxfp_dot_scale_convention(self, tmp_path):
        """MXFP convention: key.weight (F8_E4M3) + key.scale (F8_E8M0)."""
        w = np.random.randint(0, 255, (128, 128), dtype=np.uint8)
        s = np.full((1, 1), 127, dtype=np.uint8)  # E8M0 127 = 2^0 = 1.0
        path = str(tmp_path / "mxfp.safetensors")
        _write_safetensors(
            path,
            {
                "layer.weight": (w.tobytes(), [128, 128], "F8_E4M3"),
                "layer.scale": (s.tobytes(), [1, 1], "F8_E8M0"),
            },
        )
        idx = _LazyTensorIndex([path])
        assert "layer.weight" in idx
        assert "layer.scale" not in idx
        result = idx.pop("layer.weight")
        assert result.dtype == mx.bfloat16
        assert "layer.weight" not in idx._index

    def test_mxfp_partial_block_scale_convention(self, tmp_path):
        """FP8 block scales may use ceil(rows / 128) partial tail blocks."""
        w = np.random.randint(0, 255, (129, 256), dtype=np.uint8)
        s = np.full((2, 2), 127, dtype=np.uint8)
        path = str(tmp_path / "mxfp_partial.safetensors")
        _write_safetensors(
            path,
            {
                "layer.weight": (w.tobytes(), [129, 256], "F8_E4M3"),
                "layer.scale": (s.tobytes(), [2, 2], "F8_E8M0"),
            },
        )
        idx = _LazyTensorIndex([path])
        result = idx.pop("layer.weight")
        assert result.shape == (129, 256)
        assert result.dtype == mx.bfloat16

    def test_i8_with_e8m0_scale_is_fp4_packed(self, tmp_path):
        """I8 bytes with a (rows, byte_cols/16) E8M0 scale are FP4-packed
        (DeepSeek V4 expert layout): each byte holds two fp4 values, so the
        dequant must unpack via mxfp4 instead of reading the bytes as int8
        values."""
        w = mx.random.normal((32, 64)).astype(mx.bfloat16)
        qw, scales = mx.quantize(w, group_size=32, bits=4, mode="mxfp4")
        path = str(tmp_path / "i8.safetensors")
        _write_safetensors(
            path,
            {
                "expert.weight": (
                    np.array(qw).view(np.int8).tobytes(),
                    [32, 32],
                    "I8",
                ),
                "expert.scale": (np.array(scales).tobytes(), [32, 2], "F8_E8M0"),
            },
        )
        idx = _LazyTensorIndex([path])
        result = idx["expert.weight"]
        expected = mx.dequantize(qw, scales, None, group_size=32, bits=4, mode="mxfp4")
        assert result.shape == (32, 64)
        assert result.dtype == mx.bfloat16
        assert mx.allclose(
            result.astype(mx.float32), expected.astype(mx.float32)
        ).item()

    def test_i8_with_block_e8m0_scale_plain_dequant(self, tmp_path):
        """I8 with a non-fp4 scale layout (16x16 blocks) stays plain int8
        block dequant."""
        w = np.random.randint(-128, 127, (32, 32), dtype=np.int8)
        s = np.full((2, 2), 127, dtype=np.uint8)  # 16x16 blocking, scale=1.0
        path = str(tmp_path / "i8_block.safetensors")
        _write_safetensors(
            path,
            {
                "expert.weight": (w.tobytes(), [32, 32], "I8"),
                "expert.scale": (s.tobytes(), [2, 2], "F8_E8M0"),
            },
        )
        idx = _LazyTensorIndex([path])
        assert idx.source_quant_info("expert.weight") is None
        result = idx["expert.weight"]
        expected = mx.array(w.astype(np.float32)).astype(mx.bfloat16)
        assert mx.allclose(result, expected, atol=0.1).item()

    def test_no_scale_keys_no_pairs(self, tmp_path):
        path = str(tmp_path / "plain.safetensors")
        _write_safetensors(
            path,
            {
                "layer.weight": np.random.randn(4, 8).astype(np.float16),
            },
        )
        idx = _LazyTensorIndex([path])
        assert len(idx._fp8_pairs) == 0
        assert len(idx) == 1


# =============================================================================
# Pre-quantized source passthrough (DeepSeek V4 fp4/fp8 checkpoints)
# =============================================================================


def _write_fp4_pair(tensors, name, rows, cols):
    """Quantize a random tensor to mxfp4 and add it to a fixture dict in the
    DeepSeek V4 raw layout (I8 packed bytes + E8M0 scale). Returns the
    reference (qw, scales) pair."""
    w = mx.random.normal((rows, cols)).astype(mx.bfloat16)
    qw, scales = mx.quantize(w, group_size=32, bits=4, mode="mxfp4")
    tensors[f"{name}.weight"] = (
        np.array(qw).view(np.int8).tobytes(),
        [rows, cols // 2],
        "I8",
    )
    tensors[f"{name}.scale"] = (
        np.array(scales).tobytes(),
        [rows, cols // 32],
        "F8_E8M0",
    )
    return qw, scales


@pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
class TestPreQuantizedSource:
    def test_fp4_detection_and_logical_shape(self, tmp_path):
        path = str(tmp_path / "fp4.safetensors")
        tensors = {}
        _write_fp4_pair(tensors, "experts.0.w1", 8, 64)
        _write_safetensors(path, tensors)
        idx = _LazyTensorIndex([path])
        info = idx.source_quant_info("experts.0.w1.weight")
        assert info == {
            "kind": "mxfp4",
            "bits": 4,
            "group_size": 32,
            "mode": "mxfp4",
        }
        logical = idx.logical_metadata()
        assert logical["experts.0.w1.weight"] == ((8, 64), "BF16")
        assert "experts.0.w1.scale" not in logical

    def test_fp8_block_classification_and_load_packed(self, tmp_path):
        rows, cols = 256, 128
        w = np.random.randint(0, 255, (rows, cols), dtype=np.uint8)
        s = np.full((2, 1), 127, dtype=np.uint8)
        path = str(tmp_path / "fp8.safetensors")
        _write_safetensors(
            path,
            {
                "attn.wq_a.weight": (w.tobytes(), [rows, cols], "F8_E4M3"),
                "attn.wq_a.scale": (s.tobytes(), [2, 1], "F8_E8M0"),
            },
        )
        idx = _LazyTensorIndex([path])
        info = idx.source_quant_info("attn.wq_a.weight")
        assert info == {
            "kind": "fp8_block",
            "bits": 8,
            "group_size": 32,
            "mode": "mxfp8",
        }
        packed, scales = idx._load_packed("attn.wq_a.weight")
        assert packed.dtype == mx.uint32
        assert packed.shape == (rows, cols // 4)
        assert scales.dtype == mx.uint8
        assert scales.shape == (rows, cols // 32)
        ref = mx.repeat(mx.repeat(mx.array(s), 4, -1), 128, 0)
        assert mx.array_equal(scales, ref).item()

    def test_fp4_load_packed_roundtrip(self, tmp_path):
        path = str(tmp_path / "fp4.safetensors")
        tensors = {}
        qw, scales = _write_fp4_pair(tensors, "experts.0.w1", 8, 64)
        _write_safetensors(path, tensors)
        idx = _LazyTensorIndex([path])
        packed, sc = idx._load_packed("experts.0.w1.weight")
        assert mx.array_equal(packed, qw).item()
        assert mx.array_equal(sc, scales).item()

    def test_reshape_astype_replay(self, tmp_path):
        path = str(tmp_path / "w.safetensors")
        _write_safetensors(
            path,
            {
                "wo_a.weight": np.arange(32, dtype=np.float16).reshape(4, 8),
                "tid2eid": np.arange(8, dtype=np.float16).reshape(2, 4),
            },
        )
        idx = _LazyTensorIndex([path])

        def sanitize(weights):
            out = dict(weights)
            out["wo_a.weight"] = out["wo_a.weight"].reshape(2, 2, -1)
            out["tid2eid"] = out["tid2eid"].astype(mx.int32)
            return out

        plan = _discover_sanitize_plan(sanitize, idx)
        dp = _DiscoveredPlan(plan, idx)
        wo_a = dp.pop("wo_a.weight")
        assert wo_a.shape == (2, 2, 8)
        assert mx.array_equal(
            wo_a, mx.arange(32, dtype=mx.float16).reshape(2, 2, 8)
        ).item()
        tid = dp.pop("tid2eid")
        assert tid.dtype == mx.int32
        assert mx.array_equal(tid, mx.arange(8, dtype=mx.int32).reshape(2, 4)).item()

    def test_muse_spark_nvfp4_experts_pass_through(self, tmp_path):
        from omlx.patches.muse_spark.oq_layout import sanitize_experts

        prefix = "model.language_model.layers.0.mlp.experts."
        rng = np.random.default_rng(0)
        packed = rng.integers(0, 256, (2, 32, 16), dtype=np.uint8)
        block = rng.integers(0x68, 0x7F, (2, 32, 2), dtype=np.uint8)
        scale2 = np.array([[1e-5, 2e-5], [3e-5, 4e-5]], dtype=np.float32)

        def f32(a):
            return (np.ascontiguousarray(a).tobytes(), list(a.shape), "F32")

        path = str(tmp_path / "experts.safetensors")
        _write_safetensors(
            path,
            {
                prefix + "gate_up_proj": (packed.tobytes(), [2, 32, 16], "U8"),
                prefix + "gate_up_proj_weight_scale": (
                    block.tobytes(),
                    [2, 32, 2],
                    "F8_E4M3",
                ),
                prefix + "gate_up_proj_weight_scale_2": f32(scale2),
                prefix + "gate_up_proj_input_scale": f32(scale2),
                prefix + "down_proj": (packed[:, :16].tobytes(), [2, 16, 16], "U8"),
                prefix + "down_proj_weight_scale": (
                    block[:, :16].tobytes(),
                    [2, 16, 2],
                    "F8_E4M3",
                ),
                prefix + "down_proj_weight_scale_2": f32(scale2[:, 0]),
                prefix + "down_proj_input_scale": f32(scale2[:, 0]),
            },
        )
        config = {
            "model_type": "muse_spark",
            "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"},
        }
        idx = _LazyTensorIndex([path], config=config)
        nvfp4 = {"kind": "nvfp4", "bits": 4, "group_size": 16, "mode": "nvfp4"}
        assert idx.source_quant_info(prefix + "gate_up_proj") == nvfp4
        logical = idx.logical_metadata()
        assert logical[prefix + "gate_up_proj"] == ((2, 32, 32), "BF16")
        assert prefix + "gate_up_proj_weight_scale" not in logical

        dp = _DiscoveredPlan(_discover_sanitize_plan(sanitize_experts, idx), idx)
        switch = "model.language_model.layers.0.mlp.switch_mlp."
        # oQ3 requantizes gate/up and folds their tensor scales into the
        # weights; projections passed through as NVFP4 (all of them at oQ4)
        # keep their scales.
        from omlx.oq import _fold_nvfp4_tensor_scale, _muse_spark_folded_scales

        folded = _muse_spark_folded_scales(dp, config, 3, 64)
        assert f"{switch}gate_proj.global_scale" in folded
        assert f"{switch}up_proj.global_scale" in folded
        assert not _muse_spark_folded_scales(dp, config, 4, 64)
        # The fused gate_up source splits into two packed halves, gate first.
        for proj, rows in (("gate_proj", slice(0, 16)), ("up_proj", slice(16, 32))):
            out = f"{switch}{proj}.weight"
            assert dp.source_quant_info(out) == nvfp4
            weight, scales = dp.pop_packed(out)
            expected = mx.array(packed[:, rows]).view(mx.uint32)
            assert mx.array_equal(weight, expected).item()
            assert mx.array_equal(scales, mx.array(block[:, rows])).item()
        assert dp.source_quant_info(f"{switch}down_proj.weight") == nvfp4
        # Tensor scales become the amax mlx-lm stores: scale * 6 * 448.
        amax = scale2 * np.float32(6 * 448)
        for proj, value in (
            ("gate_proj", amax[:, 0]),
            ("up_proj", amax[:, 1]),
            ("down_proj", amax[:, 0]),
        ):
            assert mx.array_equal(
                dp.pop(f"{switch}{proj}.global_scale"), mx.array(value)
            ).item()

        # Sourced dequantized (streamed calibration), the tensor scale is left
        # to the model, which applies global_scale at run time.
        expected = mx.dequantize(
            mx.array(packed).view(mx.uint32),
            mx.array(block),
            group_size=16,
            bits=4,
            mode="nvfp4",
        )
        assert mx.array_equal(
            idx._dequant_one(prefix + "gate_up_proj"),
            expected.astype(mx.bfloat16),
        ).item()
        # Folding restores the real weights: NVFP4 units times weight_scale_2.
        units = expected[:, :16]
        folded = _fold_nvfp4_tensor_scale(units, mx.array(amax[:, 0]))
        real = units.astype(mx.float32) * mx.array(scale2[:, 0])[:, None, None]
        assert folded.dtype == units.dtype
        assert mx.allclose(folded.astype(mx.float32), real, rtol=1e-2, atol=0).item()

    def test_muse_spark_imatrix_cache_serves_passthrough_levels(self):
        from omlx.oq import OQImatrixData, _oqe_cache_covers_capture_skip

        experts = ["language_model.model.layers.1.mlp.switch_mlp.gate_proj"]

        def cache(metadata):
            return OQImatrixData(entries={}, metadata=metadata, path="unused.npz")

        full = cache({"capture_skip": []})
        partial = cache({"capture_skip": experts})
        legacy = cache({"capture_skip_hash": "0" * 64})
        passthrough = {"_oq_imatrix_capture_skip": frozenset(experts)}
        requantize = {}
        # A full collection (oQ3e) also serves a level that passes the NVFP4
        # experts through (oQ4e), but not the other way around.
        assert _oqe_cache_covers_capture_skip(full, passthrough)
        assert _oqe_cache_covers_capture_skip(partial, passthrough)
        assert not _oqe_cache_covers_capture_skip(partial, requantize)
        # Hash-only caches do not record which modules they skipped.
        assert not _oqe_cache_covers_capture_skip(legacy, passthrough)

    def test_stack_pop_packed(self, tmp_path):
        path = str(tmp_path / "experts.safetensors")
        tensors = {}
        refs = [_write_fp4_pair(tensors, f"experts.{e}.w1", 8, 64) for e in range(4)]
        _write_safetensors(path, tensors)
        idx = _LazyTensorIndex([path])

        def sanitize(weights):
            stacked = [weights.pop(f"experts.{e}.w1.weight") for e in range(4)]
            weights["switch.w1.weight"] = mx.stack(stacked)
            return weights

        plan = _discover_sanitize_plan(sanitize, idx)
        dp = _DiscoveredPlan(plan, idx)
        assert dp.source_quant_info("switch.w1.weight") == {
            "kind": "mxfp4",
            "bits": 4,
            "group_size": 32,
            "mode": "mxfp4",
        }
        assert dp.plan_shape("switch.w1.weight") == (4, 8, 64)
        w, s = dp.pop_packed("switch.w1.weight")
        assert w.dtype == mx.uint32 and w.shape == (4, 8, 8)
        assert s.dtype == mx.uint8 and s.shape == (4, 8, 2)
        for e, (qw, scales) in enumerate(refs):
            assert mx.array_equal(w[e], qw).item()
            assert mx.array_equal(s[e], scales).item()
        assert "switch.w1.weight" not in dp

    def test_mixed_kind_stack_no_passthrough(self, tmp_path):
        path = str(tmp_path / "mixed.safetensors")
        tensors = {}
        _write_fp4_pair(tensors, "a", 8, 64)
        w = np.random.randint(0, 255, (8, 64), dtype=np.uint8)
        s = np.full((1, 2), 127, dtype=np.uint8)
        tensors["b.weight"] = (w.tobytes(), [8, 64], "F8_E4M3")
        tensors["b.scale"] = (s.tobytes(), [1, 2], "F8_E8M0")
        _write_safetensors(path, tensors)
        idx = _LazyTensorIndex([path])

        def sanitize(weights):
            weights["mixed.weight"] = mx.stack(
                [weights.pop("a.weight"), weights.pop("b.weight")]
            )
            return weights

        plan = _discover_sanitize_plan(sanitize, idx)
        dp = _DiscoveredPlan(plan, idx)
        assert dp.source_quant_info("mixed.weight") is None

    def test_float_source_no_passthrough(self, tmp_path):
        path = str(tmp_path / "plain.safetensors")
        _write_safetensors(
            path,
            {"layer.weight": np.random.randn(4, 8).astype(np.float16)},
        )
        idx = _LazyTensorIndex([path])
        assert idx.source_quant_info("layer.weight") is None

        plan = _discover_sanitize_plan(lambda w: dict(w), idx)
        dp = _DiscoveredPlan(plan, idx)
        assert dp.source_quant_info("layer.weight") is None


class TestAffinePerturbGroupSize:
    """The perturbation re-quant is always affine, which ships only 32/64/128."""

    @pytest.mark.parametrize("gs", [32, 64, 128])
    def test_supported_group_sizes_are_kept(self, gs):
        # A module quantized at gs always has in_dim % gs == 0, so the
        # perturbation of every affine/mxfp4/mxfp8 source is byte-identical
        # to what it was before the nvfp4 clamp existed.
        assert _affine_perturb_group_size(gs, 4096) == gs

    def test_nvfp4_group_16_clamps_to_nearest_supported(self):
        # nvfp4 is the only MLX mode with group_size=16; 32 is both the
        # nearest supported size and the finest, so it adds the least
        # grouping error on top of the bit-width reduction being measured.
        assert _affine_perturb_group_size(16, 4096) == 32

    def test_unsupported_sizes_pick_the_nearest_divisor(self):
        assert _affine_perturb_group_size(8, 1024) == 32
        assert _affine_perturb_group_size(256, 1024) == 128
        # 96 is equidistant from 64 and 128; the smaller (finer) size wins.
        assert _affine_perturb_group_size(96, 1024) == 64

    def test_own_size_wins_over_a_closer_but_indivisible_one(self):
        # 192 is not a multiple of 128, so a gs=64 module keeps 64 rather
        # than being pushed to a size that cannot quantize its rows.
        assert _affine_perturb_group_size(64, 192) == 64

    def test_none_when_no_supported_size_divides_the_row(self):
        # in_dim % 16 == 0 but in_dim % 32 != 0: reachable for an nvfp4
        # module, and re-quantizing it at any affine size would raise.
        assert _affine_perturb_group_size(16, 48) is None
        assert _affine_perturb_group_size(16, 112) is None


class TestShouldQuantizeTensorWeightGuard:
    def test_non_weight_2d_params_not_quantized(self):
        assert not _should_quantize_tensor("model.layers.0.attn_hc.fn", (24, 16384))
        assert not _should_quantize_tensor("model.layers.0.hc_head.fn", (4, 16384))
        assert not _should_quantize_tensor(
            "model.layers.0.attn.compressor.ape", (4, 1024)
        )
        assert not _should_quantize_tensor("mtp.0.hc_head.base", (4, 16384))

    def test_weight_tensors_still_quantized(self):
        assert _should_quantize_tensor("model.layers.0.attn.wq_a.weight", (1024, 4096))
        assert _should_quantize_tensor("lm_head.weight", (1024, 4096))


@pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
class TestBuildQuantPlanFixedOverrides:
    def _shapes(self):
        # The routed expert dominates the params so non-expert boosts fit
        # comfortably under the hard bpw cap.
        return {
            "model.layers.0.self_attn.q_proj": (64, 64),
            "model.layers.0.ffn.switch_mlp.gate_proj": (256, 64, 64),
        }

    def _config(self):
        return {
            "num_hidden_layers": 1,
            "_oq_use_budget_plan": True,
            "_oq_sensitivity_map": {"0": 1.0},
        }

    def test_fixed_paths_excluded_from_boosts(self):
        fixed = {
            "model.layers.0.self_attn.q_proj": {
                "bits": 8,
                "group_size": 32,
                "mode": "mxfp8",
            }
        }
        baseline = _build_quant_plan(
            self._shapes(), self._config(), 4, target_bpw=4.6, hard_cap_bpw=4.7
        )
        assert "model.layers.0.self_attn.q_proj" in baseline.boost_map
        plan = _build_quant_plan(
            self._shapes(),
            self._config(),
            4,
            target_bpw=4.6,
            hard_cap_bpw=4.7,
            fixed_overrides=fixed,
        )
        assert "model.layers.0.self_attn.q_proj" not in plan.boost_map


@pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
class TestEstimateBpwHeaderOnly:
    def _make_model_dir(self, tmp_path, with_mtp=False):
        d = tmp_path / "model"
        d.mkdir()
        tensors = {}
        _write_fp4_pair(tensors, "layers.0.ffn.experts.0.w1", 8, 64)
        w = np.random.randint(0, 255, (64, 64), dtype=np.uint8)
        s = np.full((1, 2), 127, dtype=np.uint8)
        tensors["layers.0.attn.wq_a.weight"] = (w.tobytes(), [64, 64], "F8_E4M3")
        tensors["layers.0.attn.wq_a.scale"] = (s.tobytes(), [1, 2], "F8_E8M0")
        if with_mtp:
            tensors["mtp.0.e_proj.weight"] = (w.tobytes(), [64, 64], "F8_E4M3")
            tensors["mtp.0.e_proj.scale"] = (s.tobytes(), [1, 2], "F8_E8M0")
        _write_safetensors(str(d / "model.safetensors"), tensors)
        config = {
            "model_type": "deepseek_v4",
            "num_hidden_layers": 1,
            "quantization_config": {"quant_method": "fp8"},
        }
        (d / "config.json").write_text(json.dumps(config))
        index = {
            "metadata": {},
            "weight_map": {k: "model.safetensors" for k in tensors},
        }
        (d / "model.safetensors.index.json").write_text(json.dumps(index))
        return d

    def test_fp8_source_estimates_without_mx_load(self, tmp_path):
        """F8_E8M0 scales crash mx.load; the header-only scan must not."""
        d = self._make_model_dir(tmp_path)
        result = estimate_bpw_and_size(str(d), 8)
        # fp4 expert passthrough: 8x64 logical at 4 bits + 1B e8m0 per group.
        expert_bytes = (8 * 64 * 4) // 8 + 8 * (64 // 32)
        # fp8 attn passthrough: 64x64 at 8 bits + 1B e8m0 per group.
        attn_bytes = 64 * 64 + 64 * (64 // 32)
        assert result["output_size_bytes"] == expert_bytes + attn_bytes
        assert result["effective_bpw"] > 0

    def test_preserve_mtp_counts_protected_fp8_as_bf16(self, tmp_path):
        d = self._make_model_dir(tmp_path, with_mtp=True)
        without = estimate_bpw_and_size(str(d), 8, preserve_mtp=False)
        with_mtp = estimate_bpw_and_size(str(d), 8, preserve_mtp=True)
        # e_proj is MTP-protected -> full precision bf16 in the output.
        assert (
            with_mtp["output_size_bytes"] - without["output_size_bytes"] == 64 * 64 * 2
        )

    def test_preserve_ngram_table_prices_ple_shard_at_source_bytes(
        self, tmp_path, monkeypatch
    ):
        config = {"model_type": "qwen4_moe", "num_hidden_layers": 2}
        (tmp_path / "config.json").write_text(json.dumps(config))
        shard_bytes = 128 * 32 * 2
        tensors = {
            "model.language_model.layers.1.ple.ple_embedding."
            "ngram_embedding.shard_0.weight": (bytes(shard_bytes), [128, 32], "BF16"),
        }
        _write_safetensors(str(tmp_path / "model.safetensors"), tensors)
        monkeypatch.setattr("omlx.oq._build_model_sanitizer", lambda *a, **kw: None)
        kept = estimate_bpw_and_size(str(tmp_path), 4, preserve_ngram_table=True)
        quantized = estimate_bpw_and_size(str(tmp_path), 4)
        assert kept["output_size_bytes"] == shard_bytes
        assert quantized["output_size_bytes"] < shard_bytes

    @pytest.mark.parametrize(
        "draft",
        [
            "model.dfly_layers.0.proj.bias",
            "language_model.dfly.layers.0.proj.bias",
            "model.layers.2.nextn_proj.bias",
        ],
    )
    def test_estimate_only_counts_draft_when_included(
        self, tmp_path, monkeypatch, draft
    ):
        config = {
            "model_type": "hy_v4_flash",
            "num_hidden_layers": 2,
            "num_nextn_predict_layers": 1,
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        tensors = {
            "model.layers.0.proj.bias": (bytes(8), [4], "BF16"),
            draft: (bytes(16), [8], "BF16"),
        }
        _write_safetensors(str(tmp_path / "model.safetensors"), tensors)
        monkeypatch.setattr("omlx.oq._build_model_sanitizer", lambda *a, **kw: None)
        off = estimate_bpw_and_size(str(tmp_path), 4)
        on = estimate_bpw_and_size(str(tmp_path), 4, preserve_mtp=True)
        assert off["output_size_bytes"] == 8
        assert on["output_size_bytes"] == 24

    def test_estimate_applies_text_only_and_media_dtype(self, tmp_path, monkeypatch):
        (tmp_path / "config.json").write_text('{"model_type":"qwen3_5"}')
        tensors = {
            "model.layers.0.proj.weight": (bytes(36), [2, 9], "BF16"),
            "model.layers.0.loop_a.bias": (bytes(4), [2], "BF16"),
            "model.layers.0.loop_b.bias": (bytes(4), [2], "BF16"),
            "vision_tower.proj.bias": (bytes(16), [8], "BF16"),
            "audio_tower.proj.bias": (bytes(8), [4], "BF16"),
        }
        _write_safetensors(str(tmp_path / "model.safetensors"), tensors)

        def sanitize(weights):
            loop = [weights.pop(f"model.layers.0.loop_{s}.bias") for s in "ab"]
            return {**weights, "model.layers.0.loop.bias": mx.concatenate(loop)}

        sanitize._omlx_cast_predicate = lambda name: "loop" not in name
        monkeypatch.setattr("omlx.oq._build_model_sanitizer", lambda *a, **kw: sanitize)
        bf16 = estimate_bpw_and_size(str(tmp_path), 4)
        fp16 = estimate_bpw_and_size(str(tmp_path), 4, dtype="float16")
        text = estimate_bpw_and_size(str(tmp_path), 4, dtype="float16", text_only=True)
        assert bf16["output_size_bytes"] == 36 + 8 + 24
        assert fp16["output_size_bytes"] == 36 + 8 + 48
        assert text["output_size_bytes"] == 36 + 8

    @pytest.mark.parametrize("family", ["gemma4", "qwen3_5"])
    def test_estimate_adds_only_donated_head(self, tmp_path, monkeypatch, family):
        source = tmp_path / "source"
        donor = tmp_path / "donor"
        source.mkdir()
        donor.mkdir()
        config = {"model_type": family, "num_hidden_layers": 2}
        (source / "config.json").write_text(json.dumps(config))
        _write_safetensors(
            str(source / "model.safetensors"),
            {"model.layers.0.proj.bias": (bytes(8), [4], "BF16")},
        )
        if family == "gemma4":
            donor_config = {
                "model_type": "gemma4_assistant",
                "text_config": {"num_hidden_layers": 1},
            }
            weights = {"model.projector.bias": (bytes(16), [8], "BF16")}
        else:
            donor_config = {**config, "mtp_num_hidden_layers": 1}
            weights = {
                "mtp.fc.weight": (bytes(16), [2, 4], "BF16"),
                "model.layers.0.proj.bias": (bytes(64), [32], "BF16"),
            }
            for model in (source, donor):
                (model / "tokenizer.json").write_text("{}")
        (donor / "config.json").write_text(json.dumps(donor_config))
        _write_safetensors(str(donor / "model.safetensors"), weights)
        monkeypatch.setattr("omlx.oq._build_model_sanitizer", lambda *a, **kw: None)
        off = estimate_bpw_and_size(str(source), 4)
        on = estimate_bpw_and_size(str(source), 4, mtp_assistant_model_path=str(donor))
        assert on["output_size_bytes"] - off["output_size_bytes"] == 16


@pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
class TestQuantizeOqStreamingPassthroughDtypes:
    def test_clef_joint_head_is_copied_beside_an_indexed_backbone(self, tmp_path):
        """The Clef decision head is not a backbone weight. It must stay out of
        the quantized shards, and a single-shard output still needs an index
        so mlx-vlm does not load every *.safetensors file."""
        from safetensors.numpy import save_file as np_save

        src = tmp_path / "src"
        src.mkdir()
        hidden = 64
        np_save(
            {
                "model.layers.0.input_layernorm.weight": np.ones(
                    hidden, dtype=np.float32
                ),
                "model.layers.0.self_attn.q_proj.weight": np.ones(
                    (hidden, hidden), dtype=np.float32
                ),
            },
            str(src / "model.safetensors"),
        )
        np_save(
            {
                "layers.0.linear1.weight": np.ones((hidden, hidden), dtype=np.float32),
                "hidden_norm.weight": np.ones(hidden, dtype=np.float32),
            },
            str(src / "joint_head.safetensors"),
        )
        (src / "joint_head_config.json").write_text('{"hidden_size": 64}')
        (src / "config.json").write_text(
            json.dumps(
                {
                    "architectures": ["TestModelForCausalLM"],
                    "model_type": "test_passthrough",
                    "num_hidden_layers": 1,
                    "hidden_size": hidden,
                    "vocab_size": 256,
                }
            ),
            encoding="utf-8",
        )
        (src / "oq_sensitivity_map.json").write_text(
            json.dumps({"0": 0.1}), encoding="utf-8"
        )
        assert [f.name for f in _source_weight_files(src)] == ["model.safetensors"]

        out = tmp_path / "out"
        quantize_oq_streaming(str(src), str(out), oq_level=4)

        index = json.loads((out / "model.safetensors.index.json").read_text())
        assert set(index["weight_map"]) == {
            "model.layers.0.input_layernorm.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.q_proj.scales",
            "model.layers.0.self_attn.q_proj.biases",
        }
        assert set(index["weight_map"].values()) == {"model.safetensors"}
        for name in ("joint_head.safetensors", "joint_head_config.json"):
            assert (out / name).read_bytes() == (src / name).read_bytes()

    def test_hy4_engram_table_keeps_bf16_scales_in_a_float16_build(
        self, tmp_path, monkeypatch
    ):
        src = tmp_path / "src"
        src.mkdir()
        table = "model.layers.0.engram_layer.multi_head_embedding.embedding"
        np_save(
            {f"{table}.weight": np.ones((2, 96), dtype=np.float32)},
            str(src / "model.safetensors"),
        )
        (src / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "hy_v4_flash",
                    "num_hidden_layers": 2,
                    "text_config": {"engram_layer_ids": [1]},
                }
            )
        )
        (src / "oq_sensitivity_map.json").write_text('{"0": 0.1}')
        monkeypatch.setattr(oq, "_build_model_sanitizer", lambda *a, **kw: None)
        monkeypatch.setattr(oq, "_build_non_quantizable_set", lambda config: set())

        out = tmp_path / "out"
        quantize_oq_streaming(str(src), str(out), oq_level=4, dtype="float16")

        weights = mx.load(str(out / "model.safetensors"))
        assert weights[f"{table}.scales"].dtype == mx.bfloat16
        assert weights[f"{table}.biases"].dtype == mx.bfloat16

    def _d3_source(self, tmp_path):
        from safetensors.numpy import save_file as np_save

        src = tmp_path / "src"
        src.mkdir()
        hidden = 64
        np_save(
            {
                "model.layers.0.input_layernorm.weight": np.ones(
                    hidden, dtype=np.float32
                ),
                "model.layers.0.self_attn.q_proj.weight": np.ones(
                    (hidden, hidden), dtype=np.float32
                ),
            },
            str(src / "model.safetensors"),
        )
        np_save(
            {"weight": np.ones((255, hidden), dtype=np.float32)},
            str(src / "readout.safetensors"),
        )
        (src / "decision_config.json").write_text(
            json.dumps(
                {
                    "format_id": "d3-code-readout-v1",
                    "attention_mode": "noncausal_full_attention",
                }
            )
        )
        (src / "MODEL_MANIFEST.json").write_text("{}")
        (src / "config.json").write_text(
            json.dumps(
                {
                    "architectures": ["TestModelForCausalLM"],
                    "model_type": "test_passthrough",
                    "num_hidden_layers": 1,
                    "hidden_size": hidden,
                    "vocab_size": 256,
                }
            ),
            encoding="utf-8",
        )
        (src / "oq_sensitivity_map.json").write_text(
            json.dumps({"0": 0.1}), encoding="utf-8"
        )
        return src

    def test_d3_readout_is_copied_beside_an_indexed_backbone(self, tmp_path):
        """The d3 readout stays FP32 outside the shards with its decision
        config; the package manifest no longer matches and is not copied."""
        src = self._d3_source(tmp_path)
        assert [f.name for f in _source_weight_files(src)] == ["model.safetensors"]

        out = tmp_path / "out"
        quantize_oq_streaming(str(src), str(out), oq_level=4)

        index = json.loads((out / "model.safetensors.index.json").read_text())
        assert set(index["weight_map"].values()) == {"model.safetensors"}
        assert not any("weight" == key for key in index["weight_map"])
        for name in ("readout.safetensors", "decision_config.json"):
            assert (out / name).read_bytes() == (src / name).read_bytes()
        assert not (out / "MODEL_MANIFEST.json").exists()
        config = json.loads((out / "config.json").read_text())
        assert "_oq_noncausal_attention" not in config

    def test_d3_rejects_text_only_output(self, tmp_path):
        src = self._d3_source(tmp_path)
        with pytest.raises(ValueError, match="vision tower"):
            quantize_oq_streaming(
                str(src), str(tmp_path / "out"), oq_level=4, text_only=True
            )

    def test_pplx_sets_noncausal_attention_and_copies_sidecars(
        self, tmp_path, monkeypatch
    ):
        src = self._d3_source(tmp_path)
        (src / "decision_config.json").write_text(json.dumps({"format_version": 2}))
        (src / "joint_config.json").write_text(
            json.dumps({"version": 4, "readout_offset": 0})
        )
        config = json.loads((src / "config.json").read_text())
        out = tmp_path / "out"
        with pytest.raises(ValueError, match="dense Qwen3.5 backbone"):
            quantize_oq_streaming(str(src), str(out), oq_level=4)

        (src / "config.json").write_text(
            json.dumps({**config, "model_type": "qwen3_5"})
        )
        with pytest.raises(ValueError, match="Perplexity Decider reads images"):
            oq.estimate_bpw_and_size(str(src), oq_level=4, text_only=True)

        monkeypatch.setattr(oq, "_build_model_sanitizer", lambda *a, **kw: None)
        monkeypatch.setattr(oq, "_build_non_quantizable_set", lambda config: set())
        seen = []
        orig = oq._normalize_sensitivity_map_override

        def _capture(config, override):
            seen.append(config.get("_oq_noncausal_attention"))
            return orig(config, override)

        monkeypatch.setattr(oq, "_normalize_sensitivity_map_override", _capture)
        quantize_oq_streaming(str(src), str(out), oq_level=4)

        assert seen == [True]
        for name in (
            "readout.safetensors",
            "decision_config.json",
            "joint_config.json",
        ):
            assert (out / name).read_bytes() == (src / name).read_bytes()

    def test_nemotron_sets_noncausal_attention_and_copies_sidecars(
        self, tmp_path, monkeypatch
    ):
        src = tmp_path / "nemotron_src"
        src.mkdir()
        hidden = 64
        np_save(
            {
                "model.layers.0.input_layernorm.weight": np.ones(
                    hidden, dtype=np.float32
                ),
                "model.layers.0.self_attn.q_proj.weight": np.ones(
                    (hidden, hidden), dtype=np.float32
                ),
            },
            str(src / "model.safetensors"),
        )
        (src / "decision.json").write_text(
            json.dumps({"readout_token_id": 100, "noul_options": ["false", "true"]})
        )
        (src / "decision_template.jinja").write_text("{{ decision_content }}")
        (src / "config.json").write_text(
            json.dumps(
                {
                    "architectures": ["NemotronForDecision"],
                    "model_type": "ministral3",
                    "num_hidden_layers": 1,
                    "hidden_size": hidden,
                    "vocab_size": 256,
                    "is_causal": False,
                }
            ),
            encoding="utf-8",
        )
        (src / "oq_sensitivity_map.json").write_text(
            json.dumps({"0": 0.1}), encoding="utf-8"
        )
        seen = []
        orig = oq._normalize_sensitivity_map_override

        def _capture(config, override):
            seen.append(config.get("_oq_noncausal_attention"))
            return orig(config, override)

        monkeypatch.setattr(oq, "_normalize_sensitivity_map_override", _capture)
        out = tmp_path / "nemotron_out"
        quantize_oq_streaming(str(src), str(out), oq_level=4)

        assert seen == [True]
        for name in ("decision.json", "decision_template.jinja"):
            assert (out / name).read_bytes() == (src / name).read_bytes()
        config = json.loads((out / "config.json").read_text())
        assert "_oq_noncausal_attention" not in config

    @pytest.mark.parametrize(
        "index_name",
        ["model.safetensors.index.json", "consolidated.safetensors.index.json"],
    )
    def test_unindexed_safetensors_file_is_not_read_as_a_shard(
        self, tmp_path, index_name
    ):
        src = tmp_path / "src"
        src.mkdir()
        hidden = 64
        backbone = {
            "model.layers.0.input_layernorm.weight": np.ones(hidden, dtype=np.float32),
            "model.layers.0.self_attn.q_proj.weight": np.ones(
                (hidden, hidden), dtype=np.float32
            ),
        }
        shard = "model-00001-of-00001.safetensors"
        np_save(backbone, str(src / shard))
        (src / index_name).write_text(
            json.dumps({"weight_map": {k: shard for k in backbone}})
        )
        np_save(
            {
                "model.layers.0.self_attn.q_proj.weight.B": np.ones(
                    (hidden, 2), dtype=np.float32
                ),
                "model.layers.0.self_attn.q_proj.weight.s": np.ones(
                    1, dtype=np.float32
                ),
            },
            str(src / "edit.safetensors"),
        )
        (src / "config.json").write_text(
            json.dumps(
                {
                    "architectures": ["TestModelForCausalLM"],
                    "model_type": "test_passthrough",
                    "num_hidden_layers": 1,
                    "hidden_size": hidden,
                    "vocab_size": 256,
                }
            ),
            encoding="utf-8",
        )
        (src / "oq_sensitivity_map.json").write_text(
            json.dumps({"0": 0.1}), encoding="utf-8"
        )

        out = tmp_path / "out"
        quantize_oq_streaming(str(src), str(out), oq_level=4)

        assert set(mx.load(str(out / "model.safetensors"))) == {
            "model.layers.0.input_layernorm.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.q_proj.scales",
            "model.layers.0.self_attn.q_proj.biases",
        }

    def test_float16_keeps_vision_audio_passthrough_tensors_float32(self, tmp_path):
        """Protected VLM/audio tensors must not be saved as FP16."""
        from safetensors.numpy import save_file as np_save

        src = tmp_path / "src"
        src.mkdir()
        hidden = 64
        np_save(
            {
                "vision_tower.layers.0.self_attn.k_proj.weight": np.ones(
                    (hidden, hidden), dtype=np.float32
                ),
                "multi_modal_projector.linear.weight": np.ones(
                    (hidden, hidden), dtype=np.float32
                ),
                "audio_tower.layers.0.self_attn.k_proj.weight": np.ones(
                    (hidden, hidden), dtype=np.float32
                ),
                "vision_tower.layers.0.input_layernorm.weight": np.ones(
                    hidden, dtype=np.float32
                ),
                "model.layers.0.input_layernorm.weight": np.ones(
                    hidden, dtype=np.float32
                ),
                "model.layers.0.self_attn.q_proj.weight": np.ones(
                    (hidden, hidden), dtype=np.float32
                ),
            },
            str(src / "model.safetensors"),
        )
        (src / "config.json").write_text(
            json.dumps(
                {
                    "architectures": ["TestModelForCausalLM"],
                    "model_type": "test_passthrough",
                    "num_hidden_layers": 1,
                    "hidden_size": hidden,
                    "vocab_size": 256,
                }
            ),
            encoding="utf-8",
        )
        (src / "oq_sensitivity_map.json").write_text(
            json.dumps({"0": 0.1}), encoding="utf-8"
        )

        out = tmp_path / "out"
        quantize_oq_streaming(str(src), str(out), oq_level=4, dtype="float16")

        tensors = {}
        for sf in out.glob("*.safetensors"):
            tensors.update(mx.load(str(sf)))

        assert (
            tensors["vision_tower.layers.0.self_attn.k_proj.weight"].dtype == mx.float32
        )
        assert tensors["multi_modal_projector.linear.weight"].dtype == mx.float32
        assert (
            tensors["audio_tower.layers.0.self_attn.k_proj.weight"].dtype == mx.float32
        )
        assert (
            tensors["vision_tower.layers.0.input_layernorm.weight"].dtype == mx.float32
        )
        assert tensors["model.layers.0.input_layernorm.weight"].dtype == mx.float16
        assert tensors["model.layers.0.self_attn.q_proj.weight"].dtype == mx.uint32

    @pytest.mark.parametrize(
        ("source_dtype", "target_dtype"),
        [("bfloat16", "float16"), ("float16", "bfloat16")],
    )
    def test_output_config_reports_the_dtype_it_wrote(
        self, tmp_path, source_dtype, target_dtype
    ):
        """A build must report its own dtype, not the one it read."""
        from safetensors.numpy import save_file as np_save

        src = tmp_path / "src"
        src.mkdir()
        hidden = 64
        np_save(
            {
                "model.layers.0.input_layernorm.weight": np.ones(
                    hidden, dtype=np.float32
                ),
                "model.layers.0.self_attn.q_proj.weight": np.ones(
                    (hidden, hidden), dtype=np.float32
                ),
            },
            str(src / "model.safetensors"),
        )
        (src / "config.json").write_text(
            json.dumps(
                {
                    "architectures": ["TestModelForCausalLM"],
                    "model_type": "test_passthrough",
                    "num_hidden_layers": 1,
                    "hidden_size": hidden,
                    "vocab_size": 256,
                    "dtype": source_dtype,
                    "torch_dtype": source_dtype,
                    "text_config": {"dtype": source_dtype},
                }
            ),
            encoding="utf-8",
        )
        (src / "oq_sensitivity_map.json").write_text(
            json.dumps({"0": 0.1}), encoding="utf-8"
        )

        out = tmp_path / "out"
        quantize_oq_streaming(str(src), str(out), oq_level=4, dtype=target_dtype)

        config = json.loads((out / "config.json").read_text(encoding="utf-8"))
        assert config["dtype"] == target_dtype
        assert config["torch_dtype"] == target_dtype
        assert config["text_config"]["dtype"] == target_dtype

        tensors = {}
        for sf in out.glob("*.safetensors"):
            tensors.update(mx.load(str(sf)))
        stored = mx.float16 if target_dtype == "float16" else mx.bfloat16
        assert tensors["model.layers.0.input_layernorm.weight"].dtype == stored


# =============================================================================
# End-to-end: quantize_oq_streaming with FP8 sources
# =============================================================================


def _make_fp8_model(
    model_dir, n_layers=2, hidden=128, n_experts=0, fp8_convention="mxfp"
):
    """Create a synthetic FP8 model directory for integration testing.

    Returns the path and total raw bytes of FP8 weight data.
    """
    import json

    config = {
        "architectures": ["TestModelForCausalLM"],
        "model_type": "test_fp8",
        "num_hidden_layers": n_layers,
        "hidden_size": hidden,
        "vocab_size": 256,
    }
    if n_experts:
        config["num_local_experts"] = n_experts

    tensors = {}

    # Embedding (plain F16 — not FP8)
    tensors["model.embed_tokens.weight"] = np.random.randn(256, hidden).astype(
        np.float16
    )

    for i in range(n_layers):
        pfx = f"model.layers.{i}"

        # Attention weights (FP8 + scale)
        for proj in ["q_proj", "k_proj", "v_proj", "o_proj"]:
            w = np.random.randint(0, 255, (hidden, hidden), dtype=np.uint8)
            if fp8_convention == "mxfp":
                s = np.full((1, 1), 127, dtype=np.uint8)  # E8M0 scale=1.0
                tensors[f"{pfx}.self_attn.{proj}.weight"] = (
                    w.tobytes(),
                    [hidden, hidden],
                    "F8_E4M3",
                )
                tensors[f"{pfx}.self_attn.{proj}.scale"] = (
                    s.tobytes(),
                    [1, 1],
                    "F8_E8M0",
                )
            else:  # vllm
                s = np.ones((1, 1), dtype=np.float32)
                tensors[f"{pfx}.self_attn.{proj}.weight"] = (
                    w.tobytes(),
                    [hidden, hidden],
                    "F8_E4M3",
                )
                tensors[f"{pfx}.self_attn.{proj}.weight_scale_inv"] = s

        # MLP weights (FP8 + scale)
        for proj in ["gate_proj", "up_proj"]:
            w = np.random.randint(0, 255, (hidden * 4, hidden), dtype=np.uint8)
            if fp8_convention == "mxfp":
                s = np.full((1, 1), 127, dtype=np.uint8)
                tensors[f"{pfx}.mlp.{proj}.weight"] = (
                    w.tobytes(),
                    [hidden * 4, hidden],
                    "F8_E4M3",
                )
                tensors[f"{pfx}.mlp.{proj}.scale"] = (s.tobytes(), [1, 1], "F8_E8M0")
            else:
                s = np.ones((1, 1), dtype=np.float32)
                tensors[f"{pfx}.mlp.{proj}.weight"] = (
                    w.tobytes(),
                    [hidden * 4, hidden],
                    "F8_E4M3",
                )
                tensors[f"{pfx}.mlp.{proj}.weight_scale_inv"] = s

        # down_proj (FP8)
        w = np.random.randint(0, 255, (hidden, hidden * 4), dtype=np.uint8)
        if fp8_convention == "mxfp":
            s = np.full((1, 1), 127, dtype=np.uint8)
            tensors[f"{pfx}.mlp.down_proj.weight"] = (
                w.tobytes(),
                [hidden, hidden * 4],
                "F8_E4M3",
            )
            tensors[f"{pfx}.mlp.down_proj.scale"] = (s.tobytes(), [1, 1], "F8_E8M0")
        else:
            s = np.ones((1, 1), dtype=np.float32)
            tensors[f"{pfx}.mlp.down_proj.weight"] = (
                w.tobytes(),
                [hidden, hidden * 4],
                "F8_E4M3",
            )
            tensors[f"{pfx}.mlp.down_proj.weight_scale_inv"] = s

        # Layer norms (plain F16)
        tensors[f"{pfx}.input_layernorm.weight"] = np.ones(hidden, dtype=np.float16)
        tensors[f"{pfx}.post_attention_layernorm.weight"] = np.ones(
            hidden, dtype=np.float16
        )

    # LM head (plain F16)
    tensors["lm_head.weight"] = np.random.randn(256, hidden).astype(np.float16)

    sf_path = str(model_dir / "model.safetensors")
    _write_safetensors(sf_path, tensors)

    with open(model_dir / "config.json", "w") as f:
        json.dump(config, f)

    return model_dir


@pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
class TestQuantizeOqStreamingFp8:
    """End-to-end tests for quantize_oq_streaming with FP8 source models.

    These tests exercise the FP8 dequant + streaming write path on synthetic
    safetensors data, so the source models cannot be loaded by mlx_lm.load.
    Real sensitivity measurement would fail; we mock it out per class to keep
    the focus on the FP8 dequant path. The sensitivity-required contract is
    covered separately by TestSensitivityRequiredEnforcement.
    """

    @pytest.fixture(autouse=True)
    def _mock_sensitivity(self, monkeypatch):
        """Bypass real sensitivity measurement for synthetic FP8 fixtures."""
        from omlx import oq as _oq

        def _fake_measure(model_path, config, oq_level, **_kw):
            n = (
                config.get("num_hidden_layers")
                or config.get("text_config", {}).get("num_hidden_layers")
                or 4
            )
            return {i: 0.1 for i in range(n)}

        monkeypatch.setattr(_oq, "_measure_sensitivity", _fake_measure)
        monkeypatch.setattr(
            _oq, "_measure_sensitivity_from_quantized_model", _fake_measure
        )
        # Auto-proxy path: skip the actual mlx_lm.convert build since
        # synthetic FP8 fixtures cannot be loaded; treat the proxy as a no-op
        # and let the mocked measurement above produce the scores.
        monkeypatch.setattr(
            _oq,
            "_build_proxy_for_sensitivity",
            lambda *a, **k: Path("/dev/null"),
        )

    def test_mxfp_source_produces_output(self, tmp_path):
        """MXFP (.scale suffix) FP8 model quantizes without error."""
        src = tmp_path / "src"
        src.mkdir()
        _make_fp8_model(src, fp8_convention="mxfp")
        out = tmp_path / "out"

        quantize_oq_streaming(str(src), str(out), oq_level=4)

        assert (out / "config.json").exists()
        out_shards = list(out.glob("*.safetensors"))
        assert len(out_shards) > 0

    def test_vllm_source_produces_output(self, tmp_path):
        """vLLM (_scale_inv suffix) FP8 model quantizes without error."""
        src = tmp_path / "src"
        src.mkdir()
        _make_fp8_model(src, fp8_convention="vllm")
        out = tmp_path / "out"

        quantize_oq_streaming(str(src), str(out), oq_level=4)

        assert (out / "config.json").exists()
        out_shards = list(out.glob("*.safetensors"))
        assert len(out_shards) > 0

    def test_minimax_mxfp8_scale_inv_source_produces_output(self, tmp_path):
        """MiniMax's F8_E4M3 + U8 weight_scale_inv layout quantizes."""
        src = tmp_path / "src"
        src.mkdir()
        hidden = 64
        raw_weight = np.random.randint(0, 255, (hidden, hidden), dtype=np.uint8)
        exponent_scales = np.full((hidden, hidden // 32), 127, dtype=np.uint8)
        _write_safetensors(
            str(src / "model.safetensors"),
            {
                "model.embed_tokens.weight": np.ones((256, hidden), dtype=np.float16),
                "model.layers.0.input_layernorm.weight": np.ones(
                    hidden, dtype=np.float16
                ),
                "model.layers.0.self_attn.q_proj.weight": (
                    raw_weight.tobytes(),
                    [hidden, hidden],
                    "F8_E4M3",
                ),
                "model.layers.0.self_attn.q_proj.weight_scale_inv": (
                    exponent_scales.tobytes(),
                    [hidden, hidden // 32],
                    "U8",
                ),
                "lm_head.weight": np.ones((256, hidden), dtype=np.float16),
            },
        )
        (src / "config.json").write_text(
            json.dumps(
                {
                    "architectures": ["TestModelForCausalLM"],
                    "model_type": "test_fp8",
                    "num_hidden_layers": 1,
                    "hidden_size": hidden,
                    "vocab_size": 256,
                    "quantization_config": {
                        "quant_method": "mxfp8",
                        "weight_block_size": [1, 32],
                    },
                }
            ),
            encoding="utf-8",
        )
        out = tmp_path / "out"

        quantize_oq_streaming(str(src), str(out), oq_level=4)

        from safetensors import safe_open

        out_keys = set()
        for shard in out.glob("*.safetensors"):
            with safe_open(str(shard), framework="numpy") as handle:
                out_keys.update(handle.keys())
        assert "model.layers.0.self_attn.q_proj.scales" in out_keys
        assert not any(key.endswith("weight_scale_inv") for key in out_keys)

    def test_mxfp8_source_uses_quantized_sensitivity_path(self, tmp_path, monkeypatch):
        from omlx import oq as oq_module

        src = tmp_path / "src"
        src.mkdir()
        _make_fp8_model(src, n_layers=1, hidden=64, fp8_convention="mxfp")
        config = json.loads((src / "config.json").read_text(encoding="utf-8"))
        config["quantization_config"] = {"quant_method": "mxfp8"}
        (src / "config.json").write_text(json.dumps(config), encoding="utf-8")

        standard_measure = MagicMock(
            side_effect=AssertionError("raw QDQ sensitivity path used")
        )
        quantized_measure = MagicMock(return_value={0: 0.1})
        monkeypatch.setattr(oq_module, "_measure_sensitivity", standard_measure)
        monkeypatch.setattr(
            oq_module,
            "_measure_sensitivity_from_quantized_model",
            quantized_measure,
        )

        quantize_oq_streaming(str(src), str(tmp_path / "out"), oq_level=4)

        standard_measure.assert_not_called()
        quantized_measure.assert_called_once()

    def test_no_scale_keys_in_output(self, tmp_path):
        """Scale keys are consumed by dequant, never written to output."""
        src = tmp_path / "src"
        src.mkdir()
        _make_fp8_model(src, fp8_convention="mxfp")
        out = tmp_path / "out"

        quantize_oq_streaming(str(src), str(out), oq_level=4)

        from safetensors import safe_open

        for sf in out.glob("*.safetensors"):
            with safe_open(str(sf), framework="numpy") as f:
                for k in f.keys():
                    assert not k.endswith(".scale"), f"scale key leaked: {k}"
                    assert not k.endswith("_scale_inv"), f"scale_inv key leaked: {k}"

    def test_output_tensors_are_bf16_or_quantized(self, tmp_path):
        """All output tensors are either quantized (uint32) or bf16."""
        src = tmp_path / "src"
        src.mkdir()
        _make_fp8_model(src, fp8_convention="mxfp")
        out = tmp_path / "out"

        quantize_oq_streaming(str(src), str(out), oq_level=4)

        allowed = {mx.bfloat16, mx.float16, mx.float32, mx.uint32, mx.uint8}
        for sf in out.glob("*.safetensors"):
            tensors = mx.load(str(sf))
            for k, t in tensors.items():
                assert t.dtype in allowed, f"{k}: unexpected dtype {t.dtype}"

    def test_exceeds_ram_skips_eager_sanitize(self, tmp_path):
        """When model exceeds simulated RAM, eager sanitize is skipped."""
        from unittest.mock import patch

        src = tmp_path / "src"
        src.mkdir()
        _make_fp8_model(src, n_layers=2, hidden=128, fp8_convention="mxfp")
        out = tmp_path / "out"

        # Patch live calibration capacity to 1 byte — any model exceeds it.
        with (
            patch("omlx.oq._system_available_memory_bytes", return_value=1),
            patch("omlx.oq._metal_available_memory_bytes", return_value=1),
        ):
            quantize_oq_streaming(str(src), str(out), oq_level=4)

        assert (out / "config.json").exists()
        out_shards = list(out.glob("*.safetensors"))
        assert len(out_shards) > 0

    def test_exceeds_ram_no_scratch_files(self, tmp_path):
        """On-the-fly dequant produces zero scratch/temp shard files."""
        import os
        import tempfile
        from unittest.mock import patch

        src = tmp_path / "src"
        src.mkdir()
        _make_fp8_model(src, fp8_convention="mxfp")
        out = tmp_path / "out"

        # List temp files before
        tmpdir = tempfile.gettempdir()
        before = set(os.listdir(tmpdir))

        with (
            patch("omlx.oq._system_available_memory_bytes", return_value=1),
            patch("omlx.oq._metal_available_memory_bytes", return_value=1),
        ):
            quantize_oq_streaming(str(src), str(out), oq_level=4)

        # No new safetensors scratch files in tmp
        after = set(os.listdir(tmpdir))
        new_files = after - before
        scratch = [f for f in new_files if "safetensors" in f or "dequant" in f]
        assert scratch == [], f"scratch files created: {scratch}"

    def test_fp8_dequant_with_sanitize_plan(self, tmp_path):
        """When sanitize discovery succeeds, FP8 dequant works through
        _DiscoveredPlan._materialize_source."""
        src = tmp_path / "src"
        src.mkdir()
        _make_fp8_model(src, n_layers=1, hidden=128, fp8_convention="mxfp")

        idx = _LazyTensorIndex([str(src / "model.safetensors")])
        assert len(idx._fp8_pairs) > 0

        def rename_sanitize(weights):
            return {k.replace("model.", "m."): v for k, v in weights.items()}

        plan = _discover_sanitize_plan(rename_sanitize, idx)
        assert plan is not None

        dp = _DiscoveredPlan(plan, idx)
        # pop a renamed FP8 tensor — should dequant via _materialize_source
        renamed_key = None
        for k in dp.keys():
            if "q_proj" in k:
                renamed_key = k
                break
        assert renamed_key is not None
        arr = dp.pop(renamed_key)
        assert arr.dtype == mx.bfloat16
        assert arr.shape == (128, 128)

    def test_logical_metadata_hides_scales_reports_bf16(self, tmp_path):
        """logical_metadata() hides scale keys and reports FP8 weights as BF16."""
        src = tmp_path / "src"
        src.mkdir()
        _make_fp8_model(src, n_layers=1, hidden=64, fp8_convention="mxfp")
        idx = _LazyTensorIndex([str(src / "model.safetensors")])

        meta = idx.logical_metadata()
        for k in meta:
            assert not k.endswith(".scale"), f"scale key visible: {k}"
        for k, (_shape, dtype) in meta.items():
            if "self_attn" in k or "mlp" in k:
                if k.endswith(".weight"):
                    assert dtype == "BF16", f"{k}: dtype={dtype}, expected BF16"

    def test_mixed_fp8_and_plain_tensors(self, tmp_path):
        """Model with both FP8 and plain (F16) tensors handles both correctly."""
        src = tmp_path / "src"
        src.mkdir()
        _make_fp8_model(src, n_layers=1, hidden=128, fp8_convention="mxfp")
        out = tmp_path / "out"

        quantize_oq_streaming(str(src), str(out), oq_level=4)

        from safetensors import safe_open

        out_keys = set()
        for sf in out.glob("*.safetensors"):
            with safe_open(str(sf), framework="numpy") as f:
                out_keys.update(f.keys())

        # Embedding and norms should be present (not quantized, just passed through)
        assert any("embed" in k for k in out_keys)
        assert any("layernorm" in k for k in out_keys)
        # Attention weights should be quantized (have .scales)
        assert any("self_attn" in k and k.endswith(".scales") for k in out_keys)

    def test_streaming_sensitivity_proxy_handles_fp8_source(
        self, tmp_path, monkeypatch
    ):
        """The sensitivity proxy writer handles FP8 sources without convert()."""
        src = tmp_path / "src"
        src.mkdir()
        _make_fp8_model(src, n_layers=1, hidden=64, fp8_convention="mxfp")
        out = tmp_path / "proxy"

        monkeypatch.setattr("omlx.oq._build_model_sanitizer", lambda *_a, **_k: None)
        monkeypatch.setattr("omlx.oq._build_non_quantizable_set", lambda _config: set())

        _build_streaming_proxy_for_sensitivity(str(src), out, dtype="bfloat16")

        proxy_config = json.loads((out / "config.json").read_text(encoding="utf-8"))
        assert proxy_config["quantization"]["bits"] == _PROXY_QUANT_BITS
        assert proxy_config["quantization"]["group_size"] == _PROXY_QUANT_GROUP_SIZE

        from safetensors import safe_open

        out_keys = set()
        for sf in out.glob("*.safetensors"):
            with safe_open(str(sf), framework="numpy") as f:
                out_keys.update(f.keys())

        assert out_keys
        assert not any(k.endswith(".scale") for k in out_keys)
        assert any(k.endswith(".scales") for k in out_keys)

    def test_i8_expert_weights_with_mxfp_scale(self, tmp_path):
        """I8 expert weights with E8M0 microscaling (1x16 block) dequant
        correctly through the full quantize pipeline."""
        import json

        src = tmp_path / "src"
        src.mkdir()

        hidden = 64
        tensors = {
            "model.embed_tokens.weight": np.random.randn(256, hidden).astype(
                np.float16
            ),
            "lm_head.weight": np.random.randn(256, hidden).astype(np.float16),
            "model.layers.0.input_layernorm.weight": np.ones(hidden, dtype=np.float16),
        }
        # I8 weight with 1x16 blocking
        w_i8 = np.random.randint(-128, 127, (hidden, hidden), dtype=np.int8)
        bs_col = 16
        sn = hidden // bs_col
        s_e8m0 = np.full((hidden, sn), 127, dtype=np.uint8)
        tensors["model.layers.0.self_attn.q_proj.weight"] = (
            w_i8.tobytes(),
            [hidden, hidden],
            "I8",
        )
        tensors["model.layers.0.self_attn.q_proj.scale"] = (
            s_e8m0.tobytes(),
            [hidden, sn],
            "F8_E8M0",
        )

        _write_safetensors(str(src / "model.safetensors"), tensors)
        config = {
            "architectures": ["TestModelForCausalLM"],
            "model_type": "test_i8",
            "num_hidden_layers": 1,
            "hidden_size": hidden,
            "vocab_size": 256,
        }
        with open(src / "config.json", "w") as f:
            json.dump(config, f)

        out = tmp_path / "out"
        quantize_oq_streaming(str(src), str(out), oq_level=4)

        assert (out / "config.json").exists()
        from safetensors import safe_open

        out_keys = set()
        for sf in out.glob("*.safetensors"):
            with safe_open(str(sf), framework="numpy") as f:
                out_keys.update(f.keys())
        assert not any(k.endswith(".scale") for k in out_keys)

    def test_bf16_weight_with_scale_key_not_paired(self, tmp_path):
        """BF16 weight + .scale key must NOT be treated as FP8 pair."""
        src = tmp_path / "src"
        src.mkdir()
        hidden = 64
        tensors = {
            "model.embed_tokens.weight": np.random.randn(256, hidden).astype(
                np.float16
            ),
            "lm_head.weight": np.random.randn(256, hidden).astype(np.float16),
            "model.layers.0.input_layernorm.weight": np.ones(hidden, dtype=np.float16),
            "model.layers.0.self_attn.q_proj.weight": np.random.randn(
                hidden, hidden
            ).astype(np.float16),
            "model.layers.0.self_attn.q_proj.scale": np.ones(
                (1, hidden), dtype=np.float32
            ),
        }
        _write_safetensors(str(src / "model.safetensors"), tensors)
        import json

        config = {
            "architectures": ["TestModelForCausalLM"],
            "model_type": "test_bf16_scale",
            "num_hidden_layers": 1,
            "hidden_size": hidden,
            "vocab_size": 256,
        }
        with open(src / "config.json", "w") as f:
            json.dump(config, f)

        idx = _LazyTensorIndex([str(src / "model.safetensors")])
        assert len(idx._fp8_pairs) == 0, "BF16 weight should not pair with .scale"
        assert (
            "model.layers.0.self_attn.q_proj.scale" in idx
        ), "scale key must remain visible"


# =============================================================================
# Test _build_model_sanitizer text_only VLM bypass
# =============================================================================


class TestBuildModelSanitizerTextOnly:
    """When text_only=True, _build_model_sanitizer must use the mlx-lm (LLM)
    sanitize path — never the mlx-vlm (VLM) path — even when the model config
    lists a ForConditionalGeneration architecture.

    Without this, VLM sanitize uses a _Proxy that lacks self.mtp, silently
    stripping all mtp.* tensors from the oQ output despite preserve_mtp=True.
    """

    VLM_CONFIG = {
        "architectures": ["Qwen2_5_VLForConditionalGeneration"],
        "model_type": "qwen3_5",
        "num_hidden_layers": 28,
        "hidden_size": 3584,
    }

    LLM_CONFIG = {
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen3_5",
        "num_hidden_layers": 28,
        "hidden_size": 3584,
    }

    def test_vlm_config_without_text_only_attempts_vlm_path(self):
        """Baseline: VLM config without text_only should try the VLM path."""
        from unittest.mock import patch

        from omlx.oq import _build_model_sanitizer

        with patch("omlx.oq.logger") as mock_logger:
            _build_model_sanitizer(self.VLM_CONFIG, text_only=False)

        debug_messages = [str(c) for c in mock_logger.debug.call_args_list]
        info_messages = [str(c) for c in mock_logger.info.call_args_list]
        all_messages = " ".join(debug_messages + info_messages)
        assert "mlx-vlm" in all_messages or "mlx-lm" in all_messages

    def test_vlm_config_with_text_only_skips_vlm_path(self):
        """With text_only=True, the VLM path must be skipped entirely."""
        from unittest.mock import patch

        from omlx.oq import _build_model_sanitizer

        with patch("omlx.oq.logger") as mock_logger:
            _build_model_sanitizer(self.VLM_CONFIG, text_only=True)

        debug_messages = [str(c) for c in mock_logger.debug.call_args_list]
        info_messages = [str(c) for c in mock_logger.info.call_args_list]
        all_messages = " ".join(debug_messages + info_messages)
        assert "mlx-vlm full sanitize" not in all_messages

    def test_llm_config_unaffected_by_text_only(self):
        """LLM configs (no ForConditionalGeneration) should always use the
        mlx-lm path regardless of text_only."""
        from unittest.mock import patch

        from omlx.oq import _build_model_sanitizer

        for text_only in (True, False):
            with patch("omlx.oq.logger") as mock_logger:
                _build_model_sanitizer(self.LLM_CONFIG, text_only=text_only)

            debug_messages = [str(c) for c in mock_logger.debug.call_args_list]
            info_messages = [str(c) for c in mock_logger.info.call_args_list]
            all_messages = " ".join(debug_messages + info_messages)
            assert "mlx-vlm full sanitize" not in all_messages


class TestBuildModelSanitizerMiniMaxCompat:
    def test_minimax_vlm_applies_compat_before_model_lookup(self, monkeypatch):
        pytest.importorskip("mlx_vlm.utils")
        from types import SimpleNamespace

        import mlx_vlm.utils as vlm_utils

        from omlx.oq import _build_model_sanitizer

        class _Cfg:
            def __init__(self, **fields):
                self.__dict__.update(fields)

            @classmethod
            def from_dict(cls, fields):
                return cls(**fields)

        class _FakeModel:
            @staticmethod
            def sanitize(proxy, weights):
                assert proxy.config.text_config.num_hidden_layers == 1
                return weights

        fake_module = SimpleNamespace(
            Model=_FakeModel,
            ModelConfig=_Cfg,
            VisionConfig=_Cfg,
            TextConfig=_Cfg,
            VisionModel=object,
            LanguageModel=object,
        )

        def unsupported_get_model_and_args(_config):
            raise ValueError("Model type minimax_m3_vl not supported")

        def apply_compat_patch():
            vlm_utils.get_model_and_args = lambda _config: (
                fake_module,
                "minimax_m3_vl",
            )
            return True

        monkeypatch.setattr(
            vlm_utils,
            "get_model_and_args",
            unsupported_get_model_and_args,
        )
        monkeypatch.setattr(
            "omlx.patches.mlx_vlm_minimax_m3_compat."
            "apply_mlx_vlm_minimax_m3_compat_patch",
            apply_compat_patch,
        )
        monkeypatch.setattr(
            "mlx_vlm.utils.sanitize_weights",
            lambda _model, weights, _config: weights,
        )

        config = {
            "architectures": ["MiniMaxM3SparseForConditionalGeneration"],
            "model_type": "minimax_m3_vl",
            "text_config": {"num_hidden_layers": 1, "hidden_size": 16},
            "vision_config": {"hidden_size": 8},
        }
        sanitize = _build_model_sanitizer(config, text_only=False)

        assert sanitize is not None
        assert sanitize({"weight": 1}) == {"weight": 1}


class TestBuildModelSanitizerQwen4Compat:
    def test_qwen4_applies_compat_before_model_lookup(self, monkeypatch):
        pytest.importorskip("mlx_vlm.utils")
        from types import SimpleNamespace

        import mlx_vlm.utils as vlm_utils

        from omlx.oq import _build_model_sanitizer

        class _Cfg:
            def __init__(self, **fields):
                self.__dict__.update(fields)

            @classmethod
            def from_dict(cls, fields):
                return cls(**fields)

        class _FakeModel:
            @staticmethod
            def sanitize(_proxy, weights):
                return weights

        fake_module = SimpleNamespace(
            Model=_FakeModel,
            ModelConfig=_Cfg,
            VisionConfig=_Cfg,
            TextConfig=_Cfg,
            VisionModel=object,
            LanguageModel=object,
        )
        applied = []

        def unsupported_get_model_and_args(_config):
            raise ValueError("Model type qwen4_exp not supported")

        def apply_compat_patch():
            applied.append(True)
            vlm_utils.get_model_and_args = lambda _config: (fake_module, "qwen4_exp")
            return True

        monkeypatch.setattr(
            vlm_utils,
            "get_model_and_args",
            unsupported_get_model_and_args,
        )
        monkeypatch.setattr(
            "omlx.patches.mlx_vlm_qwen4_exp_compat."
            "apply_mlx_vlm_qwen4_exp_compat_patch",
            apply_compat_patch,
        )
        monkeypatch.setattr(
            "mlx_vlm.utils.sanitize_weights",
            lambda _model, weights, _config: weights,
        )
        config = {
            "architectures": ["Qwen4ExpForConditionalGeneration"],
            "model_type": "qwen4_exp",
            "text_config": {
                "model_type": "qwen4_exp_text",
                "num_hidden_layers": 1,
                "hidden_size": 16,
            },
            "vision_config": {"hidden_size": 8},
        }

        sanitize = _build_model_sanitizer(config, text_only=False)

        assert applied == [True]
        assert sanitize is not None

    def test_qwen4_model_path_binds_mmap_and_preserve_mtp(
        self, tmp_path, monkeypatch
    ):
        from omlx import oq

        configured = MagicMock(return_value=True)
        monkeypatch.setattr(
            oq,
            "_configure_qwen4_exp_quantization_runtime",
            configured,
        )
        # The registration behavior itself is covered above; this assertion
        # isolates the path/MTP state passed by quantization call sites.
        monkeypatch.setattr(
            "omlx.patches.mlx_vlm_qwen4_exp_compat."
            "apply_mlx_vlm_qwen4_exp_compat_patch",
            lambda: True,
        )
        monkeypatch.setattr(
            "mlx_vlm.utils.get_model_and_args",
            MagicMock(side_effect=ValueError("Model type qwen4_exp not supported")),
        )
        oq._build_model_sanitizer(
            {
                "model_type": "qwen4_exp",
                "architectures": [],
                "text_config": {"model_type": "qwen4_exp_text"},
            },
            model_path=tmp_path,
            preserve_mtp=True,
        )

        configured.assert_called_once()
        assert configured.call_args.args[0] == tmp_path
        assert configured.call_args.args[1]["model_type"] == "qwen4_exp"
        assert configured.call_args.kwargs == {"preserve_mtp": True}


# =============================================================================
# Test _vlm_sanitize proxy exposes the gemma-4 audio-guard attributes
# =============================================================================


class TestVlmSanitizeProxyAudioAttrs:
    """oq's _vlm_sanitize _Proxy must expose BOTH audio-guard attributes the
    gemma-4 family reads: gemma4 guards audio weights on ``self.audio_tower``,
    gemma4_unified on ``self.embed_audio``. A proxy missing the attribute a
    model's ``sanitize()`` reads raises AttributeError, aborting sanitize so oQ
    ships raw ``model.``-prefixed VLM keys that mlx-vlm cannot load.
    """

    @pytest.mark.parametrize("audio_attr", ["audio_tower", "embed_audio"])
    def test_proxy_exposes_audio_guard_attr(self, monkeypatch, audio_attr):
        pytest.importorskip("mlx_vlm.utils")
        from types import SimpleNamespace

        from omlx.oq import _build_model_sanitizer

        class _Cfg:
            def __init__(self, **fields):
                self.__dict__.update(fields)

            @classmethod
            def from_dict(cls, fields):
                return cls(**fields)

        class _FakeModel:
            @staticmethod
            def sanitize(proxy, weights):
                # The real Gemma4(Unified).sanitize reads this guard attr off
                # self; the proxy must expose it or getattr raises AttributeError
                # and oq's whole sanitize pass is silently dropped.
                getattr(proxy, audio_attr)
                return weights

        fake_module = SimpleNamespace(
            Model=_FakeModel,
            ModelConfig=_Cfg,
            VisionConfig=_Cfg,
            TextConfig=_Cfg,
            VisionModel=object,
            LanguageModel=object,
        )
        monkeypatch.setattr(
            "mlx_vlm.utils.get_model_and_args",
            lambda config: (fake_module, None),
        )
        monkeypatch.setattr(
            "mlx_vlm.utils.sanitize_weights",
            lambda _model, weights, _config: weights,
        )

        config = {
            "architectures": ["Gemma4UnifiedForConditionalGeneration"],
            "model_type": "gemma4_unified",
            "text_config": {"num_hidden_layers": 4, "hidden_size": 64},
            "vision_config": {"hidden_size": 32},
            "audio_config": {"hidden_size": 16},
        }

        sanitize = _build_model_sanitizer(config, text_only=False)
        assert sanitize is not None

        # Before the fix the proxy lacked ``embed_audio`` → this call raised
        # AttributeError for the gemma4_unified guard, dropping the sanitize pass.
        weights = {"model.embed_audio.proj.weight": 1}
        assert sanitize(weights) == weights


# =============================================================================
# Test _build_proxy_for_sensitivity MTP patch integration
# =============================================================================


class TestBuildProxyForSensitivityMtpPatch:
    """Regression tests for MTP responsibility in proxy building.

    _build_proxy_for_sensitivity is now a thin wrapper around the streaming
    proxy writer. It must not toggle global MTP state itself; MTP attach/restore
    belongs to the sanitizer and sensitivity-load paths.
    """

    def test_wrapper_does_not_toggle_mtp_state(self, tmp_path, monkeypatch):
        mtp_mod = MagicMock(
            apply_mlx_lm_mtp_patch=MagicMock(return_value=True),
            is_mtp_active=MagicMock(return_value=False),
            set_mtp_active=MagicMock(),
        )
        monkeypatch.setitem(sys.modules, "omlx.patches.mlx_lm_mtp", mtp_mod)

        build_mock = MagicMock(side_effect=lambda _m, out, **_kw: out.mkdir())
        monkeypatch.setattr(
            "omlx.oq._build_streaming_proxy_for_sensitivity",
            build_mock,
        )

        result = _build_proxy_for_sensitivity(
            "/my/model",
            dtype="bfloat16",
            working_dir=str(tmp_path),
            trust_remote_code=True,
        )

        assert isinstance(result, Path)
        assert result.name.startswith("omlx_oq_proxy_")
        assert result.parent == tmp_path

        mtp_mod.apply_mlx_lm_mtp_patch.assert_not_called()
        mtp_mod.is_mtp_active.assert_not_called()
        mtp_mod.set_mtp_active.assert_not_called()
        build_mock.assert_called_once()
        assert build_mock.call_args.kwargs["dtype"] == "bfloat16"
        assert build_mock.call_args.kwargs["trust_remote_code"] is True

    def test_streaming_helper_error_propagates(self, tmp_path, monkeypatch):
        build_mock = MagicMock(side_effect=RuntimeError("boom"))
        monkeypatch.setattr(
            "omlx.oq._build_streaming_proxy_for_sensitivity",
            build_mock,
        )
        with pytest.raises(RuntimeError, match="boom"):
            _build_proxy_for_sensitivity(
                "/fake/model",
                dtype="float16",
                working_dir=str(tmp_path),
            )

        build_mock.assert_called_once()


# =============================================================================
# Test _measure_sensitivity MTP patch integration (VLM path)
# =============================================================================


class TestMeasureSensitivityVlmMtp:
    """_measure_sensitivity must attach the MTP head for VLM checkpoints that
    declare MTP heads.

    mlx-vlm skips Model.sanitize for MLX-format checkpoints, so the
    language_model.mtp.* weights stay in the weight dict. Without an attached
    MTP head load_weights(strict=True) rejects them and the measurement
    silently returns {}. The function must apply the mlx-vlm runtime MTP
    patch and toggle mtp_active True for the load, then restore the previous
    state. The text path needs no toggle (the patched qwen35_model.sanitize
    self-consistently strips mtp.* when no head is attached).
    """

    def _patch_common(
        self, monkeypatch, has_mtp, has_mtp_weights=None, prev_active=False
    ):
        from omlx import oq as oq_mod

        if has_mtp_weights is None:
            has_mtp_weights = has_mtp
        mock_apply_patch = MagicMock()
        mock_apply_runtime = MagicMock()
        mock_set_active = MagicMock()
        mock_is_active = MagicMock(return_value=prev_active)

        monkeypatch.setitem(
            sys.modules,
            "omlx.utils.model_loading",
            MagicMock(
                maybe_apply_pre_load_patches=MagicMock(),
                _has_mtp_heads=MagicMock(return_value=has_mtp),
                _checkpoint_has_mtp_weights=MagicMock(return_value=has_mtp_weights),
            ),
        )
        monkeypatch.setitem(
            sys.modules,
            "omlx.patches.mlx_lm_mtp",
            MagicMock(is_mtp_active=mock_is_active, set_mtp_active=mock_set_active),
        )
        monkeypatch.setitem(
            sys.modules,
            "omlx.patches.mlx_vlm_mtp",
            MagicMock(
                apply_mlx_vlm_mtp_patch=mock_apply_patch,
                apply_mlx_vlm_mtp_runtime_patch=mock_apply_runtime,
            ),
        )
        monkeypatch.setitem(sys.modules, "mlx_vlm", MagicMock())
        monkeypatch.setitem(
            sys.modules,
            "mlx_vlm.utils",
            MagicMock(load_model=MagicMock(return_value=MagicMock())),
        )
        monkeypatch.setitem(sys.modules, "mlx_lm", MagicMock())
        monkeypatch.setitem(
            sys.modules,
            "mlx_lm.tokenizer_utils",
            MagicMock(load=MagicMock(return_value=MagicMock())),
        )
        monkeypatch.setattr(
            oq_mod,
            "_measure_sensitivity_from_model",
            MagicMock(return_value={0: 0.1}),
        )
        return mock_apply_patch, mock_apply_runtime, mock_set_active

    def test_vlm_with_mtp_heads_attaches_head(self, monkeypatch):
        """VLM + MTP heads → runtime patch applied, mtp_active toggled True for load."""
        mock_apply_patch, mock_apply_runtime, mock_set_active = self._patch_common(
            monkeypatch,
            has_mtp=True,
        )

        result = _measure_sensitivity(
            "/fake/vlm-mtp",
            {"vision_config": {"hidden_size": 1}},
            6,
        )

        assert result == {0: 0.1}
        mock_apply_patch.assert_called_once()
        mock_apply_runtime.assert_called_once()
        assert mock_set_active.call_args_list[0] == ((True,),)
        assert mock_set_active.call_args_list[-1] == ((False,),)

    def test_vlm_load_forwards_trust_remote_code(self, monkeypatch):
        self._patch_common(monkeypatch, has_mtp=True)

        _measure_sensitivity(
            "/fake/vlm-mtp",
            {"vision_config": {"hidden_size": 1}},
            6,
            trust_remote_code=True,
        )

        load_model = sys.modules["mlx_vlm.utils"].load_model
        assert load_model.call_args.kwargs["trust_remote_code"] is True

    @pytest.mark.parametrize("prev_active", [False, True])
    def test_mtp_active_restored_after_load(self, monkeypatch, prev_active):
        """The previous mtp_active state is restored once the load returns."""
        _, _, mock_set_active = self._patch_common(
            monkeypatch,
            has_mtp=True,
            prev_active=prev_active,
        )

        _measure_sensitivity(
            "/fake/vlm-mtp", {"vision_config": {"hidden_size": 1}}, 6
        )

        assert mock_set_active.call_args_list[-1] == ((prev_active,),)

    def test_vlm_without_mtp_heads_no_toggle(self, monkeypatch):
        """VLM without MTP heads → no runtime patch, no mtp_active toggle."""
        mock_apply_patch, mock_apply_runtime, mock_set_active = self._patch_common(
            monkeypatch,
            has_mtp=False,
        )

        _measure_sensitivity(
            "/fake/vlm", {"vision_config": {"hidden_size": 1}}, 6
        )

        mock_apply_patch.assert_not_called()
        mock_apply_runtime.assert_not_called()
        mock_set_active.assert_not_called()

    def test_vlm_declares_mtp_without_weights_no_toggle(self, monkeypatch):
        """Config-only MTP declarations must not attach a missing MTP head."""
        mock_apply_patch, mock_apply_runtime, mock_set_active = self._patch_common(
            monkeypatch,
            has_mtp=True,
            has_mtp_weights=False,
        )

        _measure_sensitivity(
            "/fake/vlm-mtp-config-only",
            {"vision_config": {"hidden_size": 1}},
            6,
        )

        mock_apply_patch.assert_not_called()
        mock_apply_runtime.assert_not_called()
        mock_set_active.assert_not_called()

    def test_text_model_no_vlm_toggle(self, monkeypatch):
        """Text checkpoint → VLM MTP toggling is skipped entirely."""
        mock_apply_patch, mock_apply_runtime, mock_set_active = self._patch_common(
            monkeypatch,
            has_mtp=True,
        )
        monkeypatch.setitem(
            sys.modules,
            "mlx_lm",
            MagicMock(load=MagicMock(return_value=(MagicMock(), MagicMock()))),
        )

        _measure_sensitivity("/fake/text", {}, 6)

        mock_apply_patch.assert_not_called()
        mock_apply_runtime.assert_not_called()
        mock_set_active.assert_not_called()

    def test_text_load_forwards_trust_remote_code(self, monkeypatch):
        """Text sensitivity load forwards the mlx-lm custom-code opt-in."""
        import omlx.utils.model_loading as real_ml

        self._patch_common(monkeypatch, has_mtp=True)
        mock_load = MagicMock(return_value=(MagicMock(), MagicMock()))
        monkeypatch.setitem(sys.modules, "mlx_lm", MagicMock(load=mock_load))
        # _patch_common swapped model_loading for a MagicMock; oq imports
        # lm_load_compat from it, so expose the real shim.
        sys.modules["omlx.utils.model_loading"].lm_load_compat = real_ml.lm_load_compat

        _measure_sensitivity(
            "/fake/text",
            {},
            6,
            trust_remote_code=True,
        )

        assert mock_load.call_args.kwargs["trust_remote_code"] is True


@pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
class TestNemotronImatrix:
    @pytest.fixture
    def bolt(self, monkeypatch):
        config = {
            "model_type": "nemotron_h_omni",
            "llm_config": {
                "model_type": "nemotron_h_puzzle",
                "vocab_size": 128,
                "hidden_size": 128,
                "intermediate_size": 128,
                "max_position_embeddings": 256,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "attention_bias": False,
                "mamba_num_heads": 4,
                "mamba_head_dim": 32,
                "mamba_proj_bias": False,
                "ssm_state_size": 32,
                "conv_kernel": 4,
                "n_groups": 2,
                "mlp_bias": False,
                "layer_norm_epsilon": 1e-5,
                "use_bias": False,
                "use_conv_bias": True,
                "moe_latent_size": 64,
                "moe_shared_expert_intermediate_size": 64,
                "n_shared_experts": 1,
                "n_group": 1,
                "topk_group": 1,
                "norm_topk_prob": True,
                "routed_scaling_factor": 1.0,
                "block_configs": [
                    {"block_type": "mamba"},
                    {
                        "block_type": "moe",
                        "n_routed_experts": 2,
                        "moe_intermediate_size": 64,
                        "num_experts_per_tok": 2,
                    },
                    {"block_type": "attention"},
                    {
                        "block_type": "moe",
                        "n_routed_experts": 3,
                        "moe_intermediate_size": 128,
                        "num_experts_per_tok": 3,
                    },
                    {"block_type": "mlp"},
                ],
            },
            "vision_config": {
                "hidden_size": 16,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "intermediate_size": 32,
                "image_size": 8,
                "patch_size": 4,
                "max_resolution": 8,
            },
            "vit_hidden_size": 16,
            "projector_hidden_size": 32,
        }
        module, _ = mlx_vlm_utils.get_model_and_args(config)
        mx.random.seed(7)
        model = module.Model(module.ModelConfig.from_dict(config))
        model.eval()
        tokens = mx.arange(16, dtype=mx.int32).reshape(2, 8)
        monkeypatch.setattr(oq, "_load_calibration_data", lambda *a, **kw: tokens)
        return model, config, tokens

    @pytest.mark.parametrize("wrapped", [False, True])
    @pytest.mark.parametrize("quantized", [False, True])
    def test_layer_walk_matches_native_captures(self, bolt, wrapped, quantized):
        outer, config, tokens = bolt
        model = outer if wrapped else outer.language_model
        if quantized:
            nn.quantize(outer.language_model, group_size=64, bits=4)

        native = OQImatrixCollector()
        native.install(model)
        try:
            mx.eval(outer.language_model(tokens).logits)
        finally:
            native.restore(model)

        entries, metadata = oq._collect_imatrix_from_model(
            model,
            object(),
            config,
            calib_dataset=oq._OQE_CALIB_DATASET,
            num_samples=2,
            seq_length=8,
        )
        prefix = "language_model." if wrapped else ""
        assert metadata["skipped_layer_forwards"] == 0
        assert f"{prefix}lm_head" in entries
        assert entries.keys() == native.entries.keys()
        for key, entry in entries.items():
            np.testing.assert_array_equal(entry.counts, native.entries[key].counts)
            np.testing.assert_allclose(
                entry.in_sum2, native.entries[key].in_sum2, rtol=1e-5, atol=1e-5
            )

    def test_strict_oq4e_conversion(self, bolt, tmp_path, monkeypatch):
        model, config, _ = bolt
        source = tmp_path / "source"
        source.mkdir()
        (source / "config.json").write_text(json.dumps(config))
        weights = {}
        for key, value in tree_flatten(model.parameters()):
            value = value.astype(mx.bfloat16)
            if ".switch_mlp." in key:
                stem, projection = key.split(".switch_mlp.")
                projection = {"fc1.weight": "up_proj", "fc2.weight": "down_proj"}[
                    projection
                ]
                for expert in range(value.shape[0]):
                    weights[f"{stem}.experts.{expert}.{projection}.weight"] = value[
                        expert
                    ]
            else:
                if key.endswith("conv1d.weight"):
                    value = value.moveaxis(1, 2)
                weights[key] = value
        mx.save_safetensors(str(source / "model.safetensors"), weights)
        monkeypatch.setattr("mlx_lm.tokenizer_utils.load", lambda *a, **kw: object())

        cache_path = tmp_path / "imatrix.npz"
        output = tmp_path / "oq4e"
        oq.quantize_oq_streaming(
            str(source),
            str(output),
            4,
            enhanced=True,
            imatrix_cache_path=str(cache_path),
            imatrix_strict=True,
            imatrix_num_samples=2,
            imatrix_seq_length=8,
        )
        metadata = json.loads(oq._imatrix_metadata_path(cache_path).read_text())
        assert metadata["layer_walk"] == "nemotron_h_ssm_mask_lm_head_v1"
        report = json.loads((output / "oq_imatrix_report.json").read_text())
        assert "language_model.lm_head" in report["applied"]
        reloaded = mlx_vlm_utils.load_model(output, strict=True)
        mx.eval(reloaded.language_model(mx.arange(8)[None]).logits)


class TestCollectImatrixTextLoad:
    def test_streamed_refine_forwards_trust_remote_code_to_the_tokenizer(
        self, monkeypatch
    ):
        loads = []
        monkeypatch.setattr(
            oq,
            "load_mlx_lm_tokenizer",
            lambda path, config=None: loads.append(config) or object(),
        )
        monkeypatch.setattr(oq, "_load_calibration_data", lambda *a, **kw: None)

        oq._refine_oqe_streamed(
            "/fake/source", {}, None, None, trust_remote_code=True, progress=None
        )

        assert loads == [{"trust_remote_code": True}]

    def test_uses_compat_loader_with_trust_remote_code(self, monkeypatch):
        """oQe calibration forwards the custom-code opt-in to mlx-lm."""
        from omlx import oq as oq_mod
        import omlx.utils.model_loading as real_ml

        mock_load = MagicMock(return_value=(MagicMock(), MagicMock()))
        monkeypatch.setitem(sys.modules, "mlx_lm", MagicMock(load=mock_load))
        monkeypatch.setattr(real_ml, "_has_mtp_heads", MagicMock(return_value=False))
        monkeypatch.setattr(
            real_ml, "_checkpoint_has_mtp_weights", MagicMock(return_value=False)
        )
        monkeypatch.setattr(real_ml, "maybe_apply_pre_load_patches", MagicMock())
        monkeypatch.setattr(
            oq_mod, "_collect_imatrix_from_model", MagicMock(return_value=({}, {}))
        )

        oq_mod._collect_imatrix("/fake/text", {}, trust_remote_code=True)

        assert mock_load.call_args.kwargs["trust_remote_code"] is True

    def test_vlm_proxy_passes_lenient_load_directly(self, monkeypatch):
        """SSD-mapped proxy tensors are not normal model parameters.

        The supported mlx-vlm ``strict`` option must reach load_model itself;
        patching Module.load_weights globally did not reliably affect the real
        Qwen4 proxy load and rejected every retained PLE shard.
        """
        import omlx.utils.model_loading as model_loading

        from omlx import oq as oq_mod

        vlm_load = MagicMock(return_value=MagicMock())
        tokenizer_load = MagicMock(return_value=MagicMock())
        monkeypatch.setitem(
            sys.modules, "mlx_vlm.utils", MagicMock(load_model=vlm_load)
        )
        monkeypatch.setitem(
            sys.modules,
            "mlx_lm.tokenizer_utils",
            MagicMock(load=tokenizer_load),
        )
        monkeypatch.setattr(
            model_loading, "_checkpoint_has_mtp_weights", lambda _path: False
        )
        monkeypatch.setattr(model_loading, "_has_mtp_heads", lambda _config: False)
        monkeypatch.setattr(model_loading, "maybe_apply_pre_load_patches", MagicMock())
        monkeypatch.setattr(
            oq_mod, "_collect_imatrix_from_model", MagicMock(return_value=({}, {}))
        )

        oq_mod._collect_imatrix(
            "/fake/qwen4-proxy",
            {
                "model_type": "qwen4_exp",
                "vision_config": {"hidden_size": 8},
                "text_config": {"model_type": "qwen4_exp_text"},
            },
            trust_remote_code=True,
        )

        assert vlm_load.call_args.kwargs["strict"] is False
        assert vlm_load.call_args.kwargs["trust_remote_code"] is True

    def test_empty_collection_reports_the_failed_stage(self, monkeypatch, tmp_path):
        from omlx import oq as oq_mod

        monkeypatch.setattr(
            oq_mod,
            "_collect_imatrix",
            MagicMock(
                return_value=(
                    {},
                    {
                        "failure_stage": "collector_install",
                        "failure_reason": "no supported capture modules found",
                    },
                )
            ),
        )

        with pytest.raises(RuntimeError, match="stage=collector_install"):
            oq_mod._load_or_collect_imatrix(
                str(tmp_path),
                {},
                cache_path=str(tmp_path / "imatrix.npz"),
                reuse_cache=False,
                num_samples=1,
                seq_length=8,
                strict=False,
                trust_remote_code=False,
            )


@pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
def test_kolibri1_strict_oqe_conversion_reloads(tmp_path, monkeypatch):
    config = {
        "model_type": "kolibri1",
        "hidden_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "vocab_size": 256,
        "max_position_embeddings": 512,
        "rms_norm_eps": 1e-6,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 128,
        "shared_expert_intermediate_size": 128,
        "sliding_window": 16,
        "layer_types": ["sliding_attention", "full_attention"],
    }
    mx.random.seed(17)
    model = kolibri1.Model(kolibri1.ModelConfig.from_dict(config))
    model.set_dtype(mx.bfloat16)
    weights = {}
    for key, value in tree_flatten(model.language_model.parameters()):
        if ".switch_mlp." in key:
            stem, projection = key.split(".switch_mlp.")
            for expert in range(value.shape[0]):
                weights[f"{stem}.experts.{expert}.{projection}"] = value[expert]
        else:
            weights[key] = value
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text(json.dumps(config))
    mx.save_safetensors(str(source / "model.safetensors"), weights)
    tokens = mx.arange(64).reshape(2, 32)
    monkeypatch.setattr(oq, "_load_calibration_data", lambda *a, **kw: tokens)
    monkeypatch.setattr("mlx_lm.tokenizer_utils.load", lambda *a, **kw: object())

    output = tmp_path / "oq4e"
    oq.quantize_oq_streaming(
        str(source),
        str(output),
        4,
        enhanced=True,
        imatrix_strict=True,
        imatrix_num_samples=2,
        imatrix_seq_length=32,
    )

    report = json.loads((output / "oq_imatrix_report.json").read_text())
    assert "language_model.model.layers.0.mlp.switch_mlp.up_proj" in report["applied"]
    reloaded = mlx_vlm_utils.load_model(output, strict=True)
    assert mx.isfinite(reloaded(tokens).logits).all().item()


class TestMeasureSensitivityQuantizedVlm:
    def test_quantized_vlm_proxy_uses_vlm_loader(self, monkeypatch):
        from omlx import oq as oq_mod

        maybe_apply = MagicMock()
        monkeypatch.setitem(
            sys.modules,
            "omlx.utils.model_loading",
            MagicMock(
                maybe_apply_pre_load_patches=maybe_apply,
                _has_mtp_heads=MagicMock(return_value=False),
                _checkpoint_has_mtp_weights=MagicMock(return_value=False),
            ),
        )

        vlm_load = MagicMock(return_value=MagicMock())
        tokenizer_load = MagicMock(return_value=MagicMock())
        lm_load = MagicMock(side_effect=AssertionError("mlx-lm loader used for VLM"))

        monkeypatch.setitem(sys.modules, "mlx_vlm", MagicMock())
        monkeypatch.setitem(
            sys.modules,
            "mlx_vlm.utils",
            MagicMock(load_model=vlm_load),
        )
        monkeypatch.setitem(sys.modules, "mlx_lm", MagicMock(load=lm_load))
        monkeypatch.setitem(
            sys.modules,
            "mlx_lm.tokenizer_utils",
            MagicMock(load=tokenizer_load),
        )
        monkeypatch.setattr(
            oq_mod,
            "_load_calibration_data",
            MagicMock(return_value=None),
        )

        result = _measure_sensitivity_from_quantized_model(
            "/fake/minimax-proxy",
            {
                "vision_config": {"hidden_size": 1},
                "model_type": "minimax_m3_vl",
            },
            3.5,
            trust_remote_code=True,
        )

        assert result == {}
        maybe_apply.assert_called_once_with("/fake/minimax-proxy", for_vlm=True)
        vlm_load.assert_called_once()
        assert vlm_load.call_args.args[0] == Path("/fake/minimax-proxy")
        assert vlm_load.call_args.kwargs["lazy"] is True
        assert vlm_load.call_args.kwargs["trust_remote_code"] is True
        assert vlm_load.call_args.kwargs["strict"] is False
        tokenizer_load.assert_called_once_with(
            Path("/fake/minimax-proxy"), {"trust_remote_code": True}
        )
        lm_load.assert_not_called()


def _toy_quantized_model(hidden, group_size, bits, mode, seed=11):
    """One-block model whose single Linear is quantized in ``mode``.

    Returns (model, proj) so the test can inspect the module the perturbation
    loop mutates. Defined inside the function so the file still imports
    without MLX.
    """

    class _Block(nn.Module):
        def __init__(self, proj):
            super().__init__()
            self.proj = proj

        def __call__(self, x, mask=None, cache=None, position_ids=None):
            return x + self.proj(x)

    class _Inner(nn.Module):
        def __init__(self, layers):
            super().__init__()
            self.embed_tokens = nn.Embedding(64, hidden)
            self.layers = layers

    class _Toy(nn.Module):
        def __init__(self, layers):
            super().__init__()
            self.model = _Inner(layers)

        def __call__(self, inputs):
            h = self.model.embed_tokens(inputs)
            for layer in self.model.layers:
                h = layer(h)
            return self.model.embed_tokens.as_linear(h)

    # Explicit key rather than mx.random.seed: no global RNG state to leak
    # into whichever test runs next.
    weight = mx.random.normal((hidden, hidden), key=mx.random.key(seed)).astype(
        mx.bfloat16
    )
    proj = nn.QuantizedLinear(
        hidden, hidden, bias=False, group_size=group_size, bits=bits, mode=mode
    )
    packed = mx.quantize(weight, group_size=group_size, bits=bits, mode=mode)
    proj.weight, proj.scales = packed[0], packed[1]
    proj.biases = packed[2] if len(packed) > 2 else None
    mx.eval(proj.weight, proj.scales)
    return _Toy([_Block(proj)]), proj


@pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
class TestMeasureSensitivityQuantizedGroupSize:
    """The perturbation loop re-quantizes with mode="affine", whose kernels
    only implement group sizes 32/64/128. nvfp4 source modules carry
    group_size=16, so reusing the module's own size raised ValueError out of
    mx.quantize and killed the whole quantization job (issue 2354).
    """

    def _measure(self, monkeypatch, model):
        from omlx import oq as oq_mod

        monkeypatch.setitem(
            sys.modules,
            "omlx.utils.model_loading",
            MagicMock(
                maybe_apply_pre_load_patches=MagicMock(),
                _has_mtp_heads=MagicMock(return_value=False),
                _checkpoint_has_mtp_weights=MagicMock(return_value=False),
                lm_load_compat=MagicMock(return_value=(model, MagicMock())),
            ),
        )
        monkeypatch.setitem(
            sys.modules,
            "omlx.patches.mlx_lm_mtp",
            MagicMock(apply_mlx_lm_mtp_patch=MagicMock(return_value=False)),
        )
        monkeypatch.setattr(
            oq_mod,
            "_load_calibration_data",
            MagicMock(return_value=mx.array([[1, 2, 3, 4, 5, 6, 7, 8]])),
        )
        return oq_mod._measure_sensitivity_from_quantized_model("/fake/proxy", {}, 4)

    def test_nvfp4_source_is_measured_and_restored(self, monkeypatch):
        model, proj = _toy_quantized_model(64, 16, 4, "nvfp4")
        weight_before, scales_before = proj.weight, proj.scales

        result = self._measure(monkeypatch, model)

        assert set(result) == {0}
        assert result[0] > 0
        # Every quantization attribute is back on the source module, or the
        # next layer's baseline forward would run on a perturbed one.
        assert (proj.group_size, proj.bits, proj.mode) == (16, 4, "nvfp4")
        assert mx.array_equal(proj.weight, weight_before)
        assert mx.array_equal(proj.scales, scales_before)
        # nvfp4 has no zero point; the affine perturbation's biases must not
        # survive the restore.
        assert proj.get("biases") is None

    @pytest.mark.parametrize("group_size", [32, 64])
    def test_affine_source_behaviour_is_unchanged(self, monkeypatch, group_size):
        model, proj = _toy_quantized_model(128, group_size, 8, "affine")
        weight_before, scales_before, biases_before = (
            proj.weight,
            proj.scales,
            proj.biases,
        )

        result = self._measure(monkeypatch, model)

        assert set(result) == {0}
        assert result[0] > 0
        assert (proj.group_size, proj.bits, proj.mode) == (group_size, 8, "affine")
        assert mx.array_equal(proj.weight, weight_before)
        assert mx.array_equal(proj.scales, scales_before)
        assert mx.array_equal(proj.biases, biases_before)

    def test_planned_widths_stay_at_or_below_the_module_width(self):
        model, proj = _toy_quantized_model(128, 64, 4, "affine")
        targets = oq._sensitivity_targets(model, {}, 4, routed=False)
        assert [w[1:3] for w in targets[0][1]["other"]] == [(3, 4)]
        model, proj = _toy_quantized_model(128, 64, 8, "affine")
        targets = oq._sensitivity_targets(model, {}, 4, routed=False)
        assert [w[1:3] for w in targets[0][1]["other"]] == [(4, 8)]

    def test_row_no_affine_group_size_divides_is_skipped(self, monkeypatch):
        # 48 is a legal nvfp4 row (48 % 16 == 0) but no affine group size
        # divides it, so clamping alone would trade one mx.quantize ValueError
        # for another ("last dimension ... divisible by 32"). The module is
        # left alone instead, which shows up as a zero score for the layer.
        model, proj = _toy_quantized_model(48, 16, 4, "nvfp4")
        weight_before = proj.weight

        result = self._measure(monkeypatch, model)

        assert set(result) == {0}
        assert result[0] == 0.0
        assert (proj.group_size, proj.bits, proj.mode) == (16, 4, "nvfp4")
        assert mx.array_equal(proj.weight, weight_before)


@pytest.fixture
def ling33_draft_source(tmp_path):
    source = tmp_path / "source"
    draft = source / "dspark"
    draft.mkdir(parents=True)
    text_config = {
        "model_type": "bailing_hybrid",
        "num_hidden_layers": 72,
        "index_compress_ratio": 4,
        "num_nextn_predict_layers": 0,
        "hidden_size": 8,
        "intermediate_size": 16,
        "vocab_size": 16,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "num_experts": 2,
        "num_experts_per_tok": 2,
        "num_shared_experts": 1,
        "n_group": 1,
        "topk_group": 1,
        "group_norm_size": 1,
        "moe_intermediate_size": 4,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "max_position_embeddings": 4096,
        "routed_scaling_factor": 2.5,
        "head_dim": 4,
        "kv_lora_rank": 4,
        "q_lora_rank": 4,
        "qk_nope_head_dim": 2,
        "qk_rope_head_dim": 2,
        "v_head_dim": 2,
    }
    target_config = {
        "model_type": "bailing_moe_v3_vl",
        "text_config": text_config,
    }
    (source / "config.json").write_text(json.dumps(target_config))
    weights = draft / "draft_model.safetensors"
    draft_config = {
        "dspark_bundle_format": "namespaced_safetensors",
        "dspark_bundle_version": 1,
        "quantization_config": {"quant_method": "fp8"},  # The target, not the draft.
        "text_config": {
            **text_config,
            "gated_attention_proj_granularity_type": "head_wise",
        },
        "dspark_config": {
            "architectures": ["LingV3ForCausalLMDSparkMLA"],
            "attention_type": "mla",
            "num_hidden_layers": 3,
            "num_target_layers": 72,
            "target_layer_ids": [55, 63, 71],
            "block_size": 5,
            "swa_window_size": 2048,
            "markov_head_type": "vanilla",
            "confidence_head_with_markov": True,
            "layer_group_size": 1,
            "first_k_dense_replace": 0,
            "num_nextn_predict_layers": 0,
            "quantization_config": None,
            "mask_token_id": 15,
            "markov_rank": 4,
        },
    }
    (draft / "config.json").write_text(json.dumps(draft_config))
    draft_args = SimpleNamespace(
        **{**draft_config["text_config"], **draft_config["dspark_config"]}
    )
    index = _write_ling33_draft_weights(weights, draft_args)
    (draft / "draft_model.safetensors.index.json").write_text(json.dumps(index))
    return source


def _write_ling33_draft_weights(path, args):
    from omlx.patches.bailing_moe_v3_vl import ling_dspark_shapes

    header = {}
    size = 0
    for name, shape in ling_dspark_shapes(args, args.markov_rank).items():
        is_bias = name.endswith(".expert_bias")
        dtype = "F32" if is_bias else "BF16"
        end = size + (4 if is_bias else 2) * int(np.prod(shape))
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [size, end]}
        size = end
    encoded = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + bytes(size))
    return {"metadata": {"total_size": size}, "weight_map": dict.fromkeys(header, path.name)}


def test_ling33_keeps_bundled_draft(ling33_draft_source):
    from omlx.oq import keeps_bundled_draft

    assert keeps_bundled_draft(ling33_draft_source)
    assert not keeps_bundled_draft(ling33_draft_source, text_only=True)


@pytest.mark.parametrize(
    "case",
    ["wrong_window", "wrong_total_size", "short_index", "wrong_shape", "wrong_dtype"],
)
def test_ling33_discovery_requires_bundle_agreement(
    ling33_draft_source, tmp_path, monkeypatch, case
):
    from omlx.oq import _copy_bundled_drafts
    from omlx.patches.bailing_hybrid.dspark import load_drafter
    from omlx.patches.bailing_moe_v3_vl import ling_dspark_weights

    source = ling33_draft_source
    target = json.loads((source / "config.json").read_text())
    draft = source / "dspark"
    if case == "wrong_window":
        path = draft / "config.json"
        bundle = json.loads(path.read_text())
        bundle["dspark_config"]["swa_window_size"] = 1024
        path.write_text(json.dumps(bundle))
    elif case in {"wrong_total_size", "short_index"}:
        path = draft / "draft_model.safetensors.index.json"
        bundle = json.loads(path.read_text())
        if case == "wrong_total_size":
            bundle["metadata"]["total_size"] += 2
        else:
            del bundle["weight_map"]["dspark.target_norm.weight"]
        path.write_text(json.dumps(bundle))
    else:
        path = draft / "draft_model.safetensors"
        data = path.read_bytes()
        (size,) = struct.unpack_from("<Q", data)
        header = json.loads(data[8 : 8 + size])
        tensor = header["dspark.target_proj.weight"]
        if case == "wrong_shape":
            tensor["shape"].reverse()  # Valid shard, same byte count.
        else:
            tensor["dtype"] = "F16"  # Same width is not actual BF16.
        encoded = json.dumps(header).encode()
        path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + data[8 + size:])

    assert ling_dspark_weights(source, target) is None
    output = tmp_path / "output"
    output.mkdir()
    _copy_bundled_drafts(source, output)
    assert not list(output.iterdir())

    def not_loaded(*args, **kwargs):
        pytest.fail("rejected draft must not materialize tensors")

    monkeypatch.setattr(mx, "load", not_loaded)
    model = SimpleNamespace(args=SimpleNamespace(**target["text_config"]))
    with pytest.raises(ValueError):
        load_drafter(draft, model)


@pytest.mark.parametrize("quantized", [False, True], ids=["missing", "quantized"])
def test_ling33_rejects_non_bf16_metadata(ling33_draft_source, quantized):
    from omlx.oq import _nested_bundled_draft
    from omlx.patches.bailing_hybrid.dspark import load_drafter
    from omlx.patches.bailing_moe_v3_vl import ling_dspark_weights

    source = ling33_draft_source
    target = json.loads((source / "config.json").read_text())
    config_path = source / "dspark" / "config.json"
    config = json.loads(config_path.read_text())
    if quantized:
        config["dspark_config"]["quantization_config"] = {"bits": 4}
    else:
        del config["dspark_config"]["quantization_config"]
    config_path.write_text(json.dumps(config))

    assert ling_dspark_weights(source, target) is None
    model = SimpleNamespace(args=SimpleNamespace(num_hidden_layers=72))
    with pytest.raises(ValueError, match="Unsupported Ling DSpark bundle"):
        load_drafter(source / "dspark", model)
    assert _nested_bundled_draft(source) is None


def test_ling33_copies_only_bundled_draft_files(ling33_draft_source, tmp_path):
    from omlx.oq import _copy_bundled_drafts
    from omlx.patches.bailing_hybrid import apply_bailing_hybrid_patch
    from omlx.patches.bailing_hybrid.dspark import load_drafter
    from omlx.patches.bailing_moe_v3_vl import ling_dspark_weights

    source = ling33_draft_source
    draft = source / "dspark"
    expected = {file.name: file.read_bytes() for file in draft.iterdir()}
    (draft / "model.py").write_text("# not part of the draft bundle\n")
    (draft / "extra.safetensors").symlink_to(source / "config.json")
    output = tmp_path / "output"
    output.mkdir()

    _copy_bundled_drafts(source, output)

    assert (output / "dspark").is_dir()
    assert {p.name: p.read_bytes() for p in (output / "dspark").iterdir()} == expected
    target_config = json.loads((source / "config.json").read_text())
    assert ling_dspark_weights(output, target_config) == (
        output / "dspark" / "draft_model.safetensors"
    )
    apply_bailing_hybrid_patch()
    bailing = sys.modules["mlx_lm.models.bailing_hybrid"]
    args = bailing.ModelArgs.from_dict(
        {
            **target_config["text_config"],
            "index_compress_ratio": 1,
            "first_k_dense_replace": 0,
            "layer_group_size": 1,
        }
    )
    target = bailing.Model(args)
    loaded = load_drafter(output / "dspark", target)
    assert len(loaded.layers) == 3
    for layer in loaded.layers:
        gate = layer.attention.g_proj.weight
        assert gate.dtype == mx.bfloat16
        assert mx.array_equal(gate, mx.zeros((2, 8), dtype=mx.bfloat16))


@pytest.mark.parametrize(
    "case", ["missing", "root_only", "draft_only", "element_wise", "override"]
)
def test_ling33_rejects_invalid_gate_config(ling33_draft_source, tmp_path, case):
    from omlx.oq import _copy_bundled_drafts, keeps_bundled_draft
    from omlx.patches.bailing_hybrid.dspark import load_drafter
    from omlx.patches.bailing_moe_v3_vl import ling_dspark_weights

    source = ling33_draft_source
    target = json.loads((source / "config.json").read_text())
    config_path = source / "dspark" / "config.json"
    bundle = json.loads(config_path.read_text())
    key = "gated_attention_proj_granularity_type"
    if case == "element_wise":
        bundle["text_config"][key] = "element_wise"
    elif case == "override":
        bundle["dspark_config"][key] = None
    else:
        gate = bundle["text_config"].pop(key)
        if case == "root_only":
            bundle[key] = gate
        elif case == "draft_only":
            bundle["dspark_config"][key] = gate
    config_path.write_text(json.dumps(bundle))

    output = tmp_path / "output"
    output.mkdir()
    assert ling_dspark_weights(source, target) is None
    assert not keeps_bundled_draft(source)
    _copy_bundled_drafts(source, output)
    assert not list(output.iterdir())
    model = SimpleNamespace(args=SimpleNamespace(num_hidden_layers=72))
    with pytest.raises(ValueError, match="head_wise"):
        load_drafter(source / "dspark", model)


@pytest.mark.parametrize(
    "case",
    [
        "no_draft", "missing", "nonregular", "empty_weights", "symlink_weights", "symlink_config",
        "symlink_index", "symlink_directory", "malformed", "external_shard",
        "wrong_taps", "wrong_window", "wrong_vocab", "missing_args", "truncated_weights",
        "short_index",
        "ling32", "other_target", "minimax_draft_on_ling",
    ],
)
def test_ling33_skips_unsafe_or_incompatible_draft(ling33_draft_source, tmp_path, case):
    from omlx.oq import _copy_bundled_drafts, keeps_bundled_draft
    from omlx.patches.bailing_moe_v3_vl import ling_dspark_weights

    source = ling33_draft_source
    draft = source / "dspark"
    config = draft / "config.json"
    weights = draft / "draft_model.safetensors"
    index = draft / "draft_model.safetensors.index.json"
    if case == "no_draft":
        draft.rename(tmp_path / "outside")
    elif case == "missing":
        index.unlink()
    elif case == "nonregular":
        config.unlink()
        config.mkdir()
    elif case == "empty_weights":
        weights.write_bytes(b"")
    elif case.startswith("symlink_"):
        path = {
            "symlink_weights": weights,
            "symlink_config": config,
            "symlink_index": index,
            "symlink_directory": draft,
        }[case]
        outside = path.rename(tmp_path / "outside")
        path.symlink_to(outside, target_is_directory=outside.is_dir())
    elif case == "malformed":
        config.write_text("{")
    elif case in {"external_shard", "short_index"}:
        data = json.loads(index.read_text())
        if case == "external_shard":
            data["weight_map"]["dspark.target_norm.weight"] = "../target.safetensors"
        else:
            del data["weight_map"]["dspark.target_norm.weight"]
        index.write_text(json.dumps(data))
    elif case in {"wrong_taps", "wrong_window", "wrong_vocab", "missing_args"}:
        data = json.loads(config.read_text())
        if case == "wrong_taps":
            data["dspark_config"]["target_layer_ids"] = [54, 63, 71]
        elif case == "wrong_window":
            data["dspark_config"]["swa_window_size"] = 1024
        elif case == "wrong_vocab":
            data["text_config"]["vocab_size"] = 17
        else:
            del data["text_config"]["num_experts_per_tok"]
        config.write_text(json.dumps(data))
    elif case == "truncated_weights":
        weights.write_bytes(weights.read_bytes()[:-2])
    elif case in {"ling32", "other_target"}:
        target = source / "config.json"
        data = json.loads(target.read_text())
        if case == "ling32":
            data["text_config"]["num_nextn_predict_layers"] = 1
        else:
            data["model_type"] = "qwen3_moe"
        target.write_text(json.dumps(data))
    else:
        assert case == "minimax_draft_on_ling"
        config.write_text(json.dumps({"architectures": ["DSparkMiniMaxDraftModel"]}))
    output = tmp_path / "output"
    output.mkdir()

    target_config = json.loads((source / "config.json").read_text())
    # Runtime may resolve locally cached HF snapshot links; exports never copy them.
    found = ling_dspark_weights(source, target_config)
    assert found == (weights if case.startswith("symlink_") else None)
    assert not keeps_bundled_draft(source)
    _copy_bundled_drafts(source, output)
    assert list(output.iterdir()) == []


@pytest.mark.parametrize("link_directory", [True, False])
def test_ling33_does_not_follow_destination_symlink(
    ling33_draft_source, tmp_path, link_directory
):
    from omlx.oq import _copy_bundled_drafts

    output = tmp_path / "output"
    output.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    protected = outside / "draft_model.safetensors"
    protected.write_bytes(b"not part of the conversion")
    dest = output / "dspark"
    if link_directory:
        dest.symlink_to(outside, target_is_directory=True)
    else:
        dest.mkdir()
        (dest / protected.name).symlink_to(protected)

    with pytest.raises(FileExistsError):
        _copy_bundled_drafts(ling33_draft_source, output)

    assert {p.name: p.read_bytes() for p in outside.iterdir()} == {
        protected.name: b"not part of the conversion",
    }


@pytest.mark.parametrize("text_only", [True, False])
def test_oq_bundled_draft_retains_inkling_behavior(tmp_path, text_only):
    from omlx.oq import keeps_bundled_draft

    config = {
        "model_type": "inkling2",
        "mtp_config": {"markov_head_type": "rnn_hidden"},
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "mtp.safetensors").write_bytes(b"inkling draft")
    assert keeps_bundled_draft(tmp_path, text_only=text_only)


# =============================================================================
# Test pre-computed sensitivity map loading (oq_sensitivity_map.json)
# =============================================================================


class TestMiniMaxSharedExpertLayout:
    @pytest.fixture
    def config(self):
        return {
            "model_type": "minimax_m3_vl",
            "architectures": ["MiniMaxM3ForConditionalGeneration"],
            "text_config": {
                "model_type": "minimax_m3",
                "num_hidden_layers": 60,
                "n_shared_experts": 1,
            },
        }

    def test_mixed_bit_oq_forces_unpacked_shared_expert(self, config):
        assert _configure_minimax_shared_expert_layout(config, 4)
        assert config["text_config"]["pack_shared_expert"] is False

    def test_oq8_preserves_default_packed_layout(self, config):
        assert not _configure_minimax_shared_expert_layout(config, 8)
        assert "pack_shared_expert" not in config["text_config"]

    def test_sanitizer_keeps_router_at_source_precision(self, config):
        from omlx.oq import _build_model_sanitizer

        predicate = _build_model_sanitizer(config)._omlx_cast_predicate
        layer = "language_model.model.layers.3.block_sparse_moe"
        assert predicate(f"{layer}.gate.weight") is False
        assert predicate(f"{layer}.e_score_correction_bias") is False
        assert predicate(f"{layer}.switch_mlp.gate_proj.weight") is True

    def test_non_minimax_model_is_unchanged(self):
        config = {
            "model_type": "qwen3_moe",
            "text_config": {"num_hidden_layers": 60, "n_shared_experts": 1},
        }
        assert not _configure_minimax_shared_expert_layout(config, 4)
        assert "pack_shared_expert" not in config["text_config"]

    def test_bundled_dspark_draft_is_copied_to_the_output(self, tmp_path):
        from omlx.oq import _copy_bundled_drafts

        source, output = tmp_path / "src", tmp_path / "out"
        draft = source / "dspark"
        draft.mkdir(parents=True)
        output.mkdir()
        (draft / "config.json").write_text(
            json.dumps({"architectures": ["DSparkMiniMaxDraftModel"]})
        )
        (draft / "model-dspark-00001.safetensors").write_bytes(b"weights")

        _copy_bundled_drafts(source, output)

        assert (output / "dspark" / "config.json").is_file()
        assert (output / "dspark" / "model-dspark-00001.safetensors").read_bytes() == (
            b"weights"
        )

    def test_mxfp8_scale_inv_passthrough_requires_minimax_source(self, config):
        config["quantization_config"] = {"quant_method": "mxfp8"}
        assert _uses_minimax_mxfp8_scale_inv_source(config)

        config["model_type"] = "qwen3_moe"
        config["architectures"] = ["Qwen3MoeForCausalLM"]
        config["text_config"]["model_type"] = "qwen3_moe"
        assert not _uses_minimax_mxfp8_scale_inv_source(config)


class TestSensitivityMapOverride:
    def test_normalizes_selected_front_and_back_layers(self):
        config = {"text_config": {"num_hidden_layers": 60}}
        selected = {idx: 1.0 for idx in (*range(7), *range(53, 60))}

        assert _normalize_sensitivity_map_override(config, selected) == selected

    @pytest.mark.parametrize(
        ("override", "match"),
        [
            ({}, "non-empty dict"),
            ({60: 1.0}, "outside"),
            ({0: 0.0}, "finite and > 0"),
            ({0: float("nan")}, "finite and > 0"),
        ],
    )
    def test_rejects_invalid_override(self, override, match):
        config = {"num_hidden_layers": 60}
        with pytest.raises(ValueError, match=match):
            _normalize_sensitivity_map_override(config, override)


class TestPrecomputedSensitivityMap:
    """Tests for the oq_sensitivity_map.json disk cache feature.

    When a pre-computed sensitivity map file exists at
    ``{model_path}/oq_sensitivity_map.json``, quantize_oq_streaming loads it
    directly and skips the entire sensitivity measurement pipeline
    (proxy building, model loading, calibration, etc.).
    """

    def test_loads_existing_sensitivity_map_and_skips_measurement(
        self, tmp_path, monkeypatch
    ):
        """When oq_sensitivity_map.json exists, it is loaded and measurement
        functions are never called."""
        if not HAS_MLX:
            pytest.skip("mlx not available")
        from safetensors.numpy import save_file as np_save

        src = tmp_path / "src"
        src.mkdir()
        np_save(
            {"w": np.zeros((128, 256), dtype=np.float32)},
            str(src / "w.safetensors"),
        )
        (src / "config.json").write_text('{"model_type": "llama"}')

        sensitivity_map = {"0": 0.05, "1": 0.03, "2": 0.01}
        (src / "oq_sensitivity_map.json").write_text(
            json.dumps(sensitivity_map), encoding="utf-8"
        )

        from omlx import oq as _oq

        # Stub all measurement functions — they should NOT be called
        monkeypatch.setattr(
            _oq,
            "_measure_sensitivity",
            MagicMock(side_effect=RuntimeError("should not call")),
        )
        monkeypatch.setattr(
            _oq,
            "_measure_sensitivity_from_quantized_model",
            MagicMock(side_effect=RuntimeError("should not call")),
        )
        monkeypatch.setattr(
            _oq,
            "_build_proxy_for_sensitivity",
            MagicMock(side_effect=RuntimeError("should not call")),
        )

        out = tmp_path / "out"
        quantize_oq_streaming(str(src), str(out), oq_level=4)

        _oq._measure_sensitivity.assert_not_called()
        _oq._measure_sensitivity_from_quantized_model.assert_not_called()
        _oq._build_proxy_for_sensitivity.assert_not_called()

    def test_explicit_override_skips_cache_measurement_and_proxy(
        self, tmp_path, monkeypatch
    ):
        if not HAS_MLX:
            pytest.skip("mlx not available")
        from safetensors.numpy import save_file as np_save

        src = tmp_path / "src"
        src.mkdir()
        np_save(
            {"w": np.zeros((128, 256), dtype=np.float32)},
            str(src / "w.safetensors"),
        )
        (src / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "llama",
                    "num_hidden_layers": 4,
                    "hidden_size": 128,
                    "intermediate_size": 256,
                    "num_attention_heads": 8,
                    "rms_norm_eps": 1e-5,
                    "vocab_size": 256,
                }
            )
        )
        (src / "oq_sensitivity_map.json").write_text(
            json.dumps({"1": 99.0}), encoding="utf-8"
        )

        from omlx import oq as _oq

        for name in (
            "_measure_sensitivity",
            "_measure_sensitivity_from_quantized_model",
            "_build_proxy_for_sensitivity",
        ):
            monkeypatch.setattr(
                _oq, name, MagicMock(side_effect=RuntimeError("should not call"))
            )
        captured_configs = []
        original_build_plan = _oq._build_quant_plan

        def _capture_build_plan(named_shapes, config, oq_level, **kwargs):
            captured_configs.append(dict(config))
            return original_build_plan(named_shapes, config, oq_level, **kwargs)

        monkeypatch.setattr(_oq, "_build_quant_plan", _capture_build_plan)

        out = tmp_path / "out"
        quantize_oq_streaming(
            str(src),
            str(out),
            oq_level=4,
            sensitivity_map_override={0: 1.0, 3: 1.0},
            auto_proxy_sensitivity=False,
        )

        for name in (
            "_measure_sensitivity",
            "_measure_sensitivity_from_quantized_model",
            "_build_proxy_for_sensitivity",
        ):
            getattr(_oq, name).assert_not_called()
        assert len(captured_configs) == 1
        assert captured_configs[0]["_oq_sensitivity_map"] == {
            "0": 1.0,
            "3": 1.0,
        }

    def test_sensitivity_map_used_in_quant_plan(self, tmp_path, monkeypatch):
        """The loaded sensitivity map is stored in config['_oq_sensitivity_map']
        and flows into _build_quant_plan."""
        if not HAS_MLX:
            pytest.skip("mlx not available")
        from safetensors.numpy import save_file as np_save

        src = tmp_path / "src"
        src.mkdir()
        np_save(
            {"w": np.zeros((128, 256), dtype=np.float32)},
            str(src / "w.safetensors"),
        )
        (src / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "llama",
                    "num_hidden_layers": 32,
                    "hidden_size": 128,
                    "intermediate_size": 256,
                    "num_attention_heads": 8,
                    "rms_norm_eps": 1e-5,
                    "vocab_size": 256,
                }
            )
        )

        sensitivity_map = {str(i): 0.1 / (i + 1) for i in range(32)}
        (src / "oq_sensitivity_map.json").write_text(
            json.dumps(sensitivity_map), encoding="utf-8"
        )

        from omlx import oq as _oq

        # Capture the config that flows into _build_quant_plan
        captured_configs = []
        original_build_plan = _oq._build_quant_plan

        def _capture_build_plan(named_shapes, config, oq_level, **kwargs):
            captured_configs.append(dict(config))
            return original_build_plan(named_shapes, config, oq_level, **kwargs)

        monkeypatch.setattr(_oq, "_build_quant_plan", _capture_build_plan)

        out = tmp_path / "out"
        quantize_oq_streaming(str(src), str(out), oq_level=4)

        assert len(captured_configs) == 1
        config = captured_configs[0]
        assert "_oq_sensitivity_map" in config
        loaded_sens = config["_oq_sensitivity_map"]
        assert loaded_sens == sensitivity_map

    def test_no_sensitivity_map_falls_back_to_measurement(self, tmp_path, monkeypatch):
        """When oq_sensitivity_map.json does NOT exist, measurement runs."""
        if not HAS_MLX:
            pytest.skip("mlx not available")
        from safetensors.numpy import save_file as np_save

        src = tmp_path / "src"
        src.mkdir()
        np_save(
            {"w": np.zeros((128, 256), dtype=np.float32)},
            str(src / "w.safetensors"),
        )
        (src / "config.json").write_text('{"model_type": "llama"}')

        from omlx import oq as _oq

        monkeypatch.setattr(
            _oq,
            "_measure_sensitivity",
            MagicMock(return_value={"0": 0.05, "1": 0.03}),
        )

        out = tmp_path / "out"
        quantize_oq_streaming(
            str(src),
            str(out),
            oq_level=4,
            trust_remote_code=True,
        )

        _oq._measure_sensitivity.assert_called_once()
        assert _oq._measure_sensitivity.call_args.kwargs["trust_remote_code"] is True

    @pytest.mark.parametrize(
        ("content,expected_exc,expected_match"),
        [
            ("{}", RuntimeError, "sensitivity measurement produced no scores"),
            ("not valid json", ValueError, None),
        ],
    )
    def test_sensitivity_map_file_errors(
        self,
        tmp_path,
        monkeypatch,
        content,
        expected_exc,
        expected_match,
    ):
        """Sensitivity map file issues (empty JSON or malformed JSON) should raise."""
        if not HAS_MLX:
            pytest.skip("mlx not available")
        from safetensors.numpy import save_file as np_save

        src = tmp_path / "src"
        src.mkdir()
        np_save(
            {"w": np.zeros((128, 256), dtype=np.float32)},
            str(src / "w.safetensors"),
        )
        (src / "config.json").write_text('{"model_type": "llama"}')
        (src / "oq_sensitivity_map.json").write_text(content, encoding="utf-8")

        with pytest.raises(expected_exc, match=expected_match or ".*"):
            quantize_oq_streaming(str(src), str(tmp_path / "out"), oq_level=4)


@pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
class TestReplayChainGuards:
    """Chained transforms should replay in order instead of silently
    materializing only the final transform."""

    def _idx(self, tmp_path):
        path = str(tmp_path / "w.safetensors")
        _write_safetensors(
            path,
            {"w.weight": np.arange(32, dtype=np.float16).reshape(4, 8)},
        )
        return _LazyTensorIndex([path])

    def test_reshape_then_astype_replays(self, tmp_path):
        idx = self._idx(tmp_path)

        def sanitize(weights):
            out = dict(weights)
            out["w.weight"] = out["w.weight"].reshape(2, 2, -1).astype(mx.int32)
            return out

        plan = _discover_sanitize_plan(sanitize, idx)
        info = plan["w.weight"]
        assert info["recipe"][0][0] == "reshape"
        assert info["recipe"][1][0] == "astype"

        result = _DiscoveredPlan(plan, idx).pop("w.weight")
        assert result.shape == (2, 2, 8)
        assert result.dtype == mx.int32
        np.testing.assert_array_equal(
            np.array(result),
            np.arange(32, dtype=np.int32).reshape(2, 2, 8),
        )

    def test_astype_then_reshape_replays(self, tmp_path):
        idx = self._idx(tmp_path)

        def sanitize(weights):
            out = dict(weights)
            out["w.weight"] = out["w.weight"].astype(mx.int32).reshape(2, 2, -1)
            return out

        plan = _discover_sanitize_plan(sanitize, idx)
        info = plan["w.weight"]
        assert info["recipe"][0][0] == "astype"
        assert info["recipe"][1][0] == "reshape"

        result = _DiscoveredPlan(plan, idx).pop("w.weight")
        assert result.shape == (2, 2, 8)
        assert result.dtype == mx.int32
        np.testing.assert_array_equal(
            np.array(result),
            np.arange(32, dtype=np.int32).reshape(2, 2, 8),
        )


# =============================================================================
# End-to-end: oQ2.5 routed-layer boost
# =============================================================================


@pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
class TestQuantizeOqStreamingOq25:
    def test_oq25_end_to_end_synthetic_moe(self, tmp_path):
        """oQ2.5 output: 2-bit affine base with routed expert down_proj
        selected at 3-bit through the routed-layer budget plan."""
        from safetensors.numpy import save_file as np_save

        src = tmp_path / "src"
        src.mkdir()
        h = 128
        np_save(
            {
                "model.layers.0.mlp.switch_mlp.down_proj.weight": np.random.randn(
                    8, h, h
                ).astype(np.float32),
                "model.layers.0.mlp.switch_mlp.gate_proj.weight": np.random.randn(
                    8, h, h
                ).astype(np.float32),
                "model.layers.0.mlp.switch_mlp.up_proj.weight": np.random.randn(
                    8, h, h
                ).astype(np.float32),
                "model.layers.0.self_attn.q_proj.weight": np.random.randn(h, h).astype(
                    np.float32
                ),
                "model.layers.0.input_layernorm.weight": np.ones(h, dtype=np.float32),
            },
            str(src / "model.safetensors"),
        )
        (src / "config.json").write_text(
            json.dumps(
                {
                    "architectures": ["TestModelForCausalLM"],
                    "model_type": "test_oq25",
                    "num_hidden_layers": 1,
                    "hidden_size": h,
                    "num_experts": 8,
                    "vocab_size": 256,
                }
            ),
            encoding="utf-8",
        )
        (src / "oq_sensitivity_map.json").write_text(
            json.dumps({"0": 0.1}), encoding="utf-8"
        )

        out = tmp_path / "out"
        quantize_oq_streaming(str(src), str(out), oq_level=2.5)

        config = json.loads((out / "config.json").read_text())
        q = config["quantization"]
        assert q["bits"] == 2
        assert q["group_size"] == 64
        assert q["mode"] == "affine"
        down = q.get("model.layers.0.mlp.switch_mlp.down_proj")
        assert down is not None
        assert down["bits"] == 3

        tensors = {}
        for sf in out.glob("*.safetensors"):
            tensors.update(mx.load(str(sf)))
        assert "model.layers.0.mlp.switch_mlp.down_proj.scales" in tensors
        assert "model.layers.0.mlp.switch_mlp.gate_proj.scales" in tensors
        assert "model.layers.0.mlp.switch_mlp.up_proj.scales" in tensors


class TestTextOnlyMultimodalMetadata:
    """A text-only output must not advertise the modalities it dropped.

    Text-only conversions strip the vision / audio / speech tensors, so the
    output config and the copied sidecars must not keep claiming those
    inputs. MiMo V2.5 spells two of them differently from the families oQ
    saw first, carrying a top-level ``vision_model_type`` and
    ``processor_config`` rather than only a nested ``vision_config``.
    """

    MIMO_LIKE_CONFIG = {
        "model_type": "mimo_v2",
        "hidden_size": 4096,
        "num_hidden_layers": 48,
        "vision_config": {"depth": 28},
        "vision_model_type": "mimovl",
        "processor_config": {"patch_size": 14},
        "image_token_id": 151655,
        "video_token_id": 151656,
        "vision_start_token_id": 151652,
        "vision_end_token_id": 151653,
        "audio_config": {"num_layers": 24},
    }

    @pytest.mark.parametrize(
        "key",
        [
            "vision_config",
            "vision_model_type",
            "image_token_id",
            "video_token_id",
            "vision_start_token_id",
            "vision_end_token_id",
            "audio_config",
            "processor_config",
        ],
    )
    def test_multimodal_key_is_dropped(self, key):
        from omlx.oq import _normalize_text_only_in_config

        config = dict(self.MIMO_LIKE_CONFIG)
        assert key in config, "fixture must actually carry the key under test"

        _normalize_text_only_in_config(config)

        assert key not in config

    def test_text_keys_survive(self):
        from omlx.oq import _normalize_text_only_in_config

        config = dict(self.MIMO_LIKE_CONFIG)

        _normalize_text_only_in_config(config)

        assert config["model_type"] == "mimo_v2"
        assert config["hidden_size"] == 4096
        assert config["num_hidden_layers"] == 48

    def test_absent_keys_are_not_an_error(self):
        from omlx.oq import _normalize_text_only_in_config

        config = {"model_type": "qwen3", "hidden_size": 1024}

        _normalize_text_only_in_config(config)

        assert config == {"model_type": "qwen3", "hidden_size": 1024}

    @staticmethod
    def _make_source(tmp_path, **contents):
        """Build a source dir; ``contents`` overrides a file's body."""
        src = tmp_path / "src"
        src.mkdir()
        files = {
            "tokenizer.json": "{}",
            "tokenizer_config.json": "{}",
            "preprocessor_config.json": "{}",
            "processor_config.json": "{}",
        }
        files.update(contents)
        for name, body in files.items():
            (src / name).write_text(body)
        return src

    def test_text_only_skips_processor_sidecars(self, tmp_path):
        from omlx.oq import _copy_model_sidecars

        src = self._make_source(tmp_path)
        out = tmp_path / "out"
        out.mkdir()

        _copy_model_sidecars(src, out, text_only=True)

        assert (out / "tokenizer.json").exists()
        assert (out / "tokenizer_config.json").exists()
        assert not (out / "preprocessor_config.json").exists()
        assert not (out / "processor_config.json").exists()

    def test_lfm3_omni_copies_codec(self, tmp_path):
        from omlx.oq import _copy_model_sidecars

        src = self._make_source(tmp_path)
        (src / "audio_tokenizer").mkdir()
        (src / "audio_tokenizer" / "config.json").write_text("{}")
        out = tmp_path / "out"
        out.mkdir()

        _copy_model_sidecars(src, out, model_type="lfm3_omni")

        assert (out / "audio_tokenizer" / "config.json").is_file()

    def test_keeps_tokenizer_compat_folder(self, tmp_path):
        from omlx.oq import _copy_model_sidecars

        src = self._make_source(tmp_path)
        (src / "tokenizer-compat").mkdir()
        (src / "tokenizer-compat" / "tokenizer.json").write_text("compat")
        out = tmp_path / "out"
        out.mkdir()

        _copy_model_sidecars(src, out, text_only=True)

        assert (out / "tokenizer-compat" / "tokenizer.json").read_text() == "compat"

    def test_multimodal_keeps_processor_sidecars(self, tmp_path):
        from omlx.oq import _copy_model_sidecars

        src = self._make_source(
            tmp_path,
            **{
                "tiktoken.model": "",
                "video_preprocessor_config.json": "{}",
                "config_sentence_transformers.json": "{}",
            },
        )
        out = tmp_path / "out"
        out.mkdir()

        _copy_model_sidecars(src, out)

        assert (out / "preprocessor_config.json").exists()
        assert (out / "processor_config.json").exists()
        assert (out / "video_preprocessor_config.json").exists()
        assert (out / "tiktoken.model").exists()
        assert (out / "config_sentence_transformers.json").exists()

    @pytest.mark.skipif(
        not hasattr(os, "chflags"), reason="file flags are a BSD/macOS feature"
    )
    def test_copies_sidecars_whose_flags_cannot_be_set(self, tmp_path, monkeypatch):
        """SMB sources carry SF_ARCHIVED, which only root may set."""
        import errno

        from omlx.oq import _copy_model_sidecars

        def refuse_flags(*args, **kwargs):
            raise PermissionError(errno.EPERM, "Operation not permitted")

        src = self._make_source(tmp_path)
        (src / "audio_tokenizer").mkdir()
        (src / "audio_tokenizer" / "config.json").write_text("{}")
        out = tmp_path / "out"
        out.mkdir()
        monkeypatch.setattr(os, "chflags", refuse_flags)

        _copy_model_sidecars(src, out, model_type="lfm3_omni")

        assert (out / "tokenizer.json").read_text() == "{}"
        assert (out / "audio_tokenizer" / "config.json").is_file()

    def test_text_only_keeps_processor_config_holding_a_chat_template(
        self, tmp_path
    ):
        """An inline chat template is not modality metadata.

        Older processor repos store the template under a ``chat_template``
        key inside ``processor_config.json`` and Transformers still honours
        it on load, so dropping the file would silently take the model's
        chat template with it.
        """
        from omlx.oq import _copy_model_sidecars

        src = self._make_source(
            tmp_path,
            **{"processor_config.json": json.dumps({"chat_template": "{{ x }}"})},
        )
        out = tmp_path / "out"
        out.mkdir()

        _copy_model_sidecars(src, out, text_only=True)

        assert (out / "processor_config.json").exists()
        # The one carrying only modality settings is still dropped.
        assert not (out / "preprocessor_config.json").exists()

    def test_text_only_keeps_unparseable_processor_config(self, tmp_path):
        """Preserving a file we cannot parse is the cheaper mistake."""
        from omlx.oq import _copy_model_sidecars

        src = self._make_source(
            tmp_path, **{"preprocessor_config.json": "not json at all"}
        )
        out = tmp_path / "out"
        out.mkdir()

        _copy_model_sidecars(src, out, text_only=True)

        assert (out / "preprocessor_config.json").exists()

    @pytest.mark.parametrize("body", ["[]", "null", '"processor"'])
    def test_text_only_keeps_non_mapping_processor_config(self, tmp_path, body):
        """Valid JSON with a non-object root must be preserved, not crash."""
        from omlx.oq import _copy_model_sidecars

        src = self._make_source(tmp_path, **{"processor_config.json": body})
        out = tmp_path / "out"
        out.mkdir()

        _copy_model_sidecars(src, out, text_only=True)

        assert (out / "processor_config.json").exists()

    def test_processor_configs_stay_out_of_the_base_pattern_list(self):
        """The chat-template guard only runs for the multimodal patterns.

        Moving either name back into the base list would bypass the guard and
        the text-only skip together, with no test failing on the copy paths.
        """
        from omlx.oq import _MULTIMODAL_SIDECAR_PATTERNS, _SIDECAR_PATTERNS

        assert not set(_SIDECAR_PATTERNS) & set(_MULTIMODAL_SIDECAR_PATTERNS)
        assert "preprocessor_config.json" in _MULTIMODAL_SIDECAR_PATTERNS
        assert "processor_config.json" in _MULTIMODAL_SIDECAR_PATTERNS


class TestRecorderRefusesUnreplayableOps:
    """Discovery must refuse what replay cannot reproduce.

    ``_DiscoveredPlan`` replays a list of single-source unary ops. An op
    against a second live tensor cannot be expressed, and recording only one
    side would silently drop the other: a block-scale multiply would vanish
    and the plan would ship unscaled weights. The recorder therefore poisons
    the result so discovery raises and the caller falls back to eager
    sanitize.
    """

    class _Index:
        def __init__(self, logical):
            self._logical = logical
            self._index = {}

        def logical_metadata(self):
            return self._logical

    def _discover(self, sanitize_fn, logical):
        from omlx.oq import _discover_sanitize_plan

        return _discover_sanitize_plan(sanitize_fn, self._Index(logical))

    def test_scale_multiply_is_not_laundered_by_later_unary_ops(self):
        """The regression that motivated the guard.

        Block-aligned shapes keep every reshape consistent, so nothing fails
        on shape grounds and the trailing ``astype`` used to make the plan
        look replayable while the multiply had silently disappeared.
        """
        logical = {"w": ((256, 128), "BF16"), "s": ((2, 1), "F32")}

        def sanitize(weights):
            w = weights["w"].reshape(2, 128, 128)
            w = w * weights["s"][:, None, None]
            return {"out": w.reshape(256, 128).astype(mx.bfloat16)}

        with pytest.raises(
            ValueError, match="non-replayable transform|single-source transform"
        ):
            self._discover(sanitize, logical)

    def test_scale_multiply_is_not_laundered_by_split(self):
        """A split must not turn a poisoned multi-source result replayable."""
        logical = {"w": ((256, 128), "BF16"), "s": ((256, 1), "F32")}

        def sanitize(weights):
            scaled = weights["w"] * weights["s"]
            return {"out": mx.split(scaled, 2, axis=0)[0]}

        with pytest.raises(
            ValueError, match="non-replayable transform|single-source transform"
        ):
            self._discover(sanitize, logical)

    def test_decoded_tensor_is_not_laundered_by_split_at_its_middle(self):
        logical = {"w": ((256, 128), "BF16")}

        def sanitize(weights):
            decoded = mx.from_fp8(weights["w"], dtype=mx.bfloat16)
            return {"out": mx.split(decoded, [128])[1]}

        with pytest.raises(ValueError, match="non-replayable transform"):
            self._discover(sanitize, logical)

    def test_scalar_multiply_still_records(self):
        """Only a second tracked tensor poisons; scalars are unaffected."""
        from omlx.oq import _TrackedTensor

        tracked = _TrackedTensor((8, 4), "BF16", sources=["w"])
        assert (tracked * 2.0).transform != "nested_unreplayable"
        assert (tracked * tracked).transform == "nested_unreplayable"

    def test_binary_op_records_both_operands_as_sources(self):
        from omlx.oq import _TrackedTensor

        left = _TrackedTensor((8, 4), "BF16", sources=["w"])
        right = _TrackedTensor((8, 1), "F32", sources=["s"])

        assert set((left * right).sources) == {"w", "s"}

    @pytest.mark.parametrize("op", ["from_fp8", "pad"])
    def test_ops_that_reset_the_recipe_poison_instead(self, op):
        """These built a fresh tensor with an empty recipe, discarding any
        lineage recorded before them."""
        from omlx.oq import _TrackedTensor

        tracked = _TrackedTensor((256, 128), "BF16", sources=["w"])
        reshaped = tracked.reshape(2, 128, 128)
        assert reshaped.recipe, "precondition: something was recorded"

        if op == "from_fp8":
            result = reshaped._unreplayable(dtype="BF16")
        else:
            result = reshaped._unreplayable(shape=(2, 130, 128))

        assert result.transform == "nested_unreplayable"
        assert not result.recipe

    def test_poison_survives_a_following_replayable_op(self):
        from omlx.oq import _TrackedTensor

        tracked = _TrackedTensor((8, 4), "BF16", sources=["w"])
        poisoned = tracked * _TrackedTensor((8, 1), "F32", sources=["s"])

        assert poisoned.reshape(4, 8).transform == "nested_unreplayable"
        assert poisoned.astype(mx.bfloat16).transform == "nested_unreplayable"


class TestCalibrationFootprint:
    """Calibration materializes the dequantized view, so the proxy budget
    must size on that rather than on the checkpoint's file bytes."""

    class _FakeIndex:
        def __init__(self, logical):
            self._logical = logical

        def logical_metadata(self):
            return self._logical

    def test_fp8_weights_are_counted_as_bf16(self):
        from omlx.oq import _logical_footprint_bytes

        # An fp8 weight occupies one byte on disk; the logical view reports
        # it as BF16, which is what the calibration forward allocates.
        index = self._FakeIndex({"w": ((1000, 1000), "BF16")})
        assert _logical_footprint_bytes(index) == 1000 * 1000 * 2

    def test_packed_fp4_expands_fourfold_not_twofold(self):
        """The case a flat 2x multiplier gets wrong.

        DeepSeek-V4 style experts store two fp4 values per byte and declare
        ``quant_method: "fp8"``. The logical view already reports the
        unpacked column count, so one stored byte becomes two bf16 values,
        i.e. 4 bytes -- double what a per-format constant would predict.
        """
        from omlx.oq import _logical_footprint_bytes

        on_disk_bytes = 512 * 256
        index = self._FakeIndex({"w": ((512, 256 * 2), "BF16")})
        assert _logical_footprint_bytes(index) == on_disk_bytes * 4

    def test_unquantized_source_is_unchanged(self):
        from omlx.oq import _logical_footprint_bytes

        index = self._FakeIndex({"w": ((10, 10), "BF16"), "b": ((10,), "F32")})
        assert _logical_footprint_bytes(index) == 10 * 10 * 2 + 10 * 4

    def test_index_without_logical_view_contributes_nothing(self):
        from omlx.oq import _logical_footprint_bytes

        assert _logical_footprint_bytes(object()) == 0

    def test_dequantized_footprint_flips_requires_proxy(self, monkeypatch):
        import omlx.oq as oq

        # Fixed capacity 400 -> model_limit = int(0.75 * 400) = 300.
        monkeypatch.setattr(oq, "_system_available_memory_bytes", lambda: 400)
        monkeypatch.setattr(oq, "_metal_available_memory_bytes", lambda: 400)

        on_disk = 200  # < 300 -> sizing on file bytes would skip the proxy
        assert oq._calibration_memory_budget(on_disk)["requires_proxy"] is False

        # Same tensors, reported at their dequantized size.
        index = self._FakeIndex({"w": ((200, 1), "BF16")})
        footprint = max(on_disk, oq._logical_footprint_bytes(index))
        assert footprint == 400  # over the 300 limit
        assert oq._calibration_memory_budget(footprint)["requires_proxy"] is True

    @pytest.mark.parametrize(
        "config",
        [
            {"quantization_config": {"quant_method": "mxfp8"}},
            {
                "model_type": "deepseek_v4",
                "quantization_config": {"quant_method": "fp8"},
            },
        ],
        ids=["minimax_mxfp8", "deepseek_v4_fp4"],
    )
    def test_quantized_source_calibration_keeps_packed_footprint(self, config):
        from omlx.oq import _calibration_footprint_bytes

        index = self._FakeIndex({"w": ((200, 1), "BF16")})

        assert _calibration_footprint_bytes(index, 100, config) == 100

    def test_native_fp8_calibration_uses_dequantized_footprint(self):
        from omlx.oq import _calibration_footprint_bytes

        index = self._FakeIndex({"w": ((200, 1), "BF16")})
        config = {
            "model_type": "mimo_v2",
            "quantization_config": {"quant_method": "fp8"},
        }

        assert _calibration_footprint_bytes(index, 100, config) == 400


# =============================================================================
# Inkling (Thinking Machines) support
# =============================================================================


@pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
class TestInklingQuantPredicate:
    """Predicate behavior on inkling's sanitized tensor names."""

    @pytest.fixture
    def inkling_config(self):
        return {
            "model_type": "inkling_mm_model",
            "vision_config": {"patch_size": 40},
            "audio_config": {"n_mel_bins": 80},
            "text_config": {
                "hidden_size": 4096,
                "num_hidden_layers": 42,
                "n_routed_experts": 256,
            },
        }

    @pytest.fixture
    def module(self):
        return MagicMock(spec=[])

    def test_sconv_conv_weights_skipped(self, inkling_config, module):
        # nn.Conv1d has no to_quantized(); a quantized emission would break
        # the mlx-vlm load-time class_predicate.
        for name in (
            "language_model.model.layers.3.self_attn.k_sconv.conv.weight",
            "language_model.model.layers.3.self_attn.v_sconv.conv.weight",
            "language_model.model.layers.3.attn_sconv.conv.weight",
            "language_model.model.layers.3.mlp_sconv.conv.weight",
        ):
            assert (
                universal_quant_predicate(name, module, inkling_config) is False
            ), name

    def test_routed_experts_quantized(self, inkling_config, module):
        result = universal_quant_predicate(
            "language_model.model.layers.3.mlp.switch_mlp.gate_proj.weight",
            module,
            inkling_config,
        )
        assert result is not False

    def test_shared_experts_q8(self, inkling_config, module):
        result = universal_quant_predicate(
            "language_model.model.layers.3.mlp.shared_experts.gate_proj.weight",
            module,
            inkling_config,
        )
        assert isinstance(result, dict) and result["bits"] == 8

    def test_fused_qkvr_keeps_inkling_attention_at_q8(
        self, inkling_config, module
    ):
        result = universal_quant_predicate(
            "language_model.model.layers.3.self_attn.qkvr_proj.weight",
            module,
            inkling_config,
        )
        assert isinstance(result, dict) and result["bits"] == 8

    def test_towers_skipped(self, inkling_config, module):
        assert (
            universal_quant_predicate(
                "vision_tower.encoder_layers.0.projection.weight",
                module,
                inkling_config,
            )
            is False
        )
        assert (
            universal_quant_predicate(
                "audio_tower.embed_audio_tokens.weight", module, inkling_config
            )
            is False
        )

    def test_router_and_scales_not_tensor_candidates(self):
        # gate_weight / rel_proj / gate_scale lack the ".weight" suffix and
        # never reach the predicate.
        assert not _should_quantize_tensor(
            "language_model.model.layers.3.mlp.gate_weight", (258, 4096)
        )
        assert not _should_quantize_tensor(
            "language_model.model.layers.3.self_attn.rel_proj", (16, 1024)
        )
        assert not _should_quantize_tensor(
            "language_model.model.layers.3.mlp.switch_mlp.gate_scale", (256,)
        )


@pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
class TestInklingSanitizeDiscovery:
    """The vendored inkling sanitize must be replayable by the streaming
    sanitize-plan discovery (expert buffering + interleaved w13 split +
    synthesized identity scales + sconv transpose)."""

    def _plan(self, tmp_path):
        import importlib

        from omlx.patches.mlx_vlm_inkling_compat import (
            apply_mlx_vlm_inkling_compat_patch,
        )

        apply_mlx_vlm_inkling_compat_patch()
        inkling_mod = importlib.import_module("mlx_vlm.models.inkling.inkling")
        model = inkling_mod.Model.__new__(inkling_mod.Model)

        hidden, inter, n_experts = 8, 4, 2
        tensors = {
            "model.llm.layers.1.mlp.experts.w13_weight": np.zeros(
                (n_experts, 2 * inter, hidden), dtype=np.float16
            ),
            "model.llm.layers.1.mlp.experts.w2_weight": np.zeros(
                (n_experts, hidden, inter), dtype=np.float16
            ),
            "model.llm.layers.1.mlp.shared_experts.shared_w13_weight": np.zeros(
                (2, 2 * inter, hidden), dtype=np.float16
            ),
            "model.llm.layers.1.mlp.shared_experts.shared_w2_weight": np.zeros(
                (2, hidden, inter), dtype=np.float16
            ),
            "model.llm.layers.1.mlp.gate.weight": np.zeros(
                (n_experts + 1, hidden), dtype=np.float16
            ),
            "model.llm.layers.1.attn.wq_du.weight": np.zeros(
                (hidden, hidden), dtype=np.float16
            ),
            "model.llm.layers.1.attn.wk_dv.weight": np.zeros(
                (hidden, hidden), dtype=np.float16
            ),
            "model.llm.layers.1.attn.wv_dv.weight": np.zeros(
                (hidden, hidden), dtype=np.float16
            ),
            "model.llm.layers.1.attn.wr_du.weight": np.zeros(
                (hidden, hidden), dtype=np.float16
            ),
            "model.llm.layers.1.attn.k_sconv.weight": np.zeros(
                (hidden, 1, 4), dtype=np.float16
            ),
            "model.llm.embed.weight": np.zeros((16, hidden), dtype=np.float16),
            "model.mtp.layers.0.input_proj.weight": np.zeros(
                (4, 4), dtype=np.float16
            ),
        }
        path = tmp_path / "weights.safetensors"
        _write_safetensors(str(path), tensors)
        idx = _LazyTensorIndex([str(path)])

        def sanitize_fn(weights):
            return inkling_mod.Model.sanitize(model, weights)

        return _discover_sanitize_plan(sanitize_fn, idx)

    def test_plan_is_replayable(self, tmp_path):
        plan = self._plan(tmp_path)
        assert plan is not None

        prefix = "language_model.model.layers.1."
        gate = plan[prefix + "mlp.switch_mlp.gate_proj.weight"]
        assert gate["sources"] == ["model.llm.layers.1.mlp.experts.w13_weight"]
        assert tuple(gate["shape"]) == (2, 4, 8)

        down = plan[prefix + "mlp.switch_mlp.down_proj.weight"]
        assert down["transform"] == "passthrough"

        shared_gate = plan[prefix + "mlp.shared_experts.gate_proj.weight"]
        shared_down = plan[prefix + "mlp.shared_experts.down_proj.weight"]
        assert tuple(shared_gate["shape"]) == (8, 8)
        assert tuple(shared_down["shape"]) == (8, 8)

        # Synthesized identity scales become literal plan entries.
        assert plan[prefix + "mlp.switch_mlp.gate_scale"]["transform"] == "literal"
        assert plan[prefix + "mlp.switch_mlp.out_scale"]["transform"] == "literal"

        sconv = plan[prefix + "self_attn.k_sconv.conv.weight"]
        assert tuple(sconv["shape"]) == (8, 4, 1)

        qkvr = plan[prefix + "self_attn.qkvr_proj.weight"]
        assert qkvr["sources"] == [
            "model.llm.layers.1.attn.wq_du.weight",
            "model.llm.layers.1.attn.wk_dv.weight",
            "model.llm.layers.1.attn.wv_dv.weight",
            "model.llm.layers.1.attn.wr_du.weight",
        ]
        assert tuple(qkvr["shape"]) == (32, 8)

        assert plan["language_model.model.embed_tokens.weight"]["transform"] == (
            "passthrough"
        )
        # MTP keys are either dropped (no Lightning MTP hook installed) or
        # mapped to language_model.mtp.* (hook active, process-wide once any
        # MTP-aware sanitize ran); raw model.mtp.* names must never leak.
        assert not any(k.startswith("model.mtp") for k in plan)

    def test_plan_materializes_interleaved_split(self, tmp_path):
        """Replaying the discovered plan must reproduce the de-interleave
        exactly (gate = even rows, up = odd rows of w13)."""
        import importlib

        from omlx.patches.mlx_vlm_inkling_compat import (
            apply_mlx_vlm_inkling_compat_patch,
        )

        apply_mlx_vlm_inkling_compat_patch()
        inkling_mod = importlib.import_module("mlx_vlm.models.inkling.inkling")
        model = inkling_mod.Model.__new__(inkling_mod.Model)

        hidden, inter, n_experts = 8, 4, 2
        w13 = (
            np.arange(n_experts * 2 * inter * hidden)
            .reshape(n_experts, 2 * inter, hidden)
            .astype(np.float16)
        )
        tensors = {
            "model.llm.layers.1.mlp.experts.w13_weight": w13,
            "model.llm.layers.1.mlp.experts.w2_weight": np.ones(
                (n_experts, hidden, inter), dtype=np.float16
            ),
        }
        path = tmp_path / "weights.safetensors"
        _write_safetensors(str(path), tensors)
        idx = _LazyTensorIndex([str(path)])

        def sanitize_fn(weights):
            return inkling_mod.Model.sanitize(model, weights)

        plan = _discover_sanitize_plan(sanitize_fn, idx)
        materialized = _DiscoveredPlan(plan, idx)

        prefix = "language_model.model.layers.1.mlp.switch_mlp."
        gate = np.asarray(materialized.pop(prefix + "gate_proj.weight"))
        up = np.asarray(materialized.pop(prefix + "up_proj.weight"))
        ref = w13.reshape(n_experts, inter, 2, hidden)
        np.testing.assert_array_equal(gate, ref[:, :, 0, :])
        np.testing.assert_array_equal(up, ref[:, :, 1, :])
        scale = np.asarray(materialized.pop(prefix + "gate_scale"))
        np.testing.assert_array_equal(scale, np.ones(n_experts, dtype=np.float32))


@pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
class TestQwen4ExpLayerWalk:
    def test_trunk_and_mtp_imatrix_hooks_execute(self, tmp_path):
        from tests.test_mlx_vlm_qwen4_exp_compat import _tiny_config

        config = _tiny_config()
        from mlx_vlm.models.qwen4_exp.language import configure_mtp_runtime
        from mlx_vlm.models.qwen4_exp.qwen4_exp import Model
        from omlx.oq import _collect_mtp_head_imatrix

        (tmp_path / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"mtp.fc_hidden.weight": "model.safetensors"}}),
            encoding="utf-8",
        )
        configure_mtp_runtime(tmp_path, enabled=True)
        try:
            model = Model(config)
            tokens = mx.array([[1, 2, 3, 4, 5, 6]], dtype=mx.int32)
            layers = model.language_model.model.layers
            inputs = model.language_model.model.embed_tokens(tokens)
            inputs, masks, state = _prepare_layer_inputs(
                model, layers, tokens, inputs
            )

            assert inputs.shape == (1, 6, 64)
            assert state["kind"] == "qwen4_exp"
            assert masks[0] is None
            assert masks[1] is not None

            collector = OQImatrixCollector()
            assert collector.install(model) > 0
            try:
                for layer_idx, layer in enumerate(layers):
                    inputs, _ = _forward_layer_result(
                        layer,
                        inputs,
                        masks[layer_idx],
                        state,
                        layer_idx=layer_idx,
                    )
                    mx.eval(inputs)
                assert _collect_mtp_head_imatrix(model, tokens, inputs)
                assert any(
                    name.startswith("language_model.model.layers.")
                    for name in collector.entries
                )
                assert "mtp.fc_embedding" in collector.entries
                assert any(
                    name.startswith("mtp.layers.0.mlp.switch_mlp.")
                    for name in collector.entries
                )
            finally:
                collector.restore(model)
        finally:
            configure_mtp_runtime(tmp_path, enabled=False)


@pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
class TestGlm5NextLayerWalk:
    def test_cache_without_checkpoint_mtp_weights_is_reusable(self, tmp_path):
        from omlx.oq import OQImatrixData, _oqe_cache_missing_mtp_entries

        cache = OQImatrixData(entries={}, metadata={}, path="unused.npz")
        config = {
            "model_type": "glm5_next",
            "text_config": {"num_nextn_predict_layers": 1},
        }

        assert not _oqe_cache_missing_mtp_entries(cache, config, str(tmp_path))

    def test_cache_signature_tracks_glm5_next_layer_walk(self, tmp_path):
        signature = _source_imatrix_signature(
            tmp_path,
            {
                "model_type": "glm5_next",
                "text_config": {"model_type": "glm5_next_text"},
            },
            num_samples=128,
            seq_length=512,
            calib_dataset="test",
        )

        assert signature["layer_walk"] == "glm5_next_hc_moe_lm_head_v4"

    def test_hyper_connections_and_moe_imatrix_hooks_execute(self):
        from omlx.patches import mlx_vlm_glm5_next_compat
        from omlx.oq import _collect_language_model_lm_head_imatrix
        from tests.test_mlx_vlm_glm5_next_compat import _tiny_config

        mlx_vlm_glm5_next_compat.apply_mlx_vlm_glm5_next_compat_patch()
        from mlx_vlm.models.glm5_next import Model

        config = _tiny_config()
        config.text_config.n_routed_experts = 4
        config.text_config.n_shared_experts = 1
        config.text_config.first_k_dense_replace = 1
        config.text_config.mlp_layer_types = ["dense", "sparse"]
        config.text_config.index_topk = 2048
        model = Model(config)
        tokens = mx.array([[1, 2, 3, 4, 5, 6]], dtype=mx.int32)
        layers = model.language_model.model.layers
        inputs = model.language_model.model.embed_tokens(tokens)
        inputs, masks, state = _prepare_layer_inputs(model, layers, tokens, inputs)

        assert inputs.shape == (1, 6, 2, 32)
        assert state["kind"] == "glm5_next"
        assert masks[0] is None
        assert masks[1] is not None

        collector = OQImatrixCollector()
        linear_attention = layers[0].self_attn
        assert linear_attention.fuse_in
        assert collector.install(model) > 0
        assert not linear_attention.fuse_in
        try:
            for layer_idx, layer in enumerate(layers):
                inputs, _ = _forward_layer_result(
                    layer,
                    inputs,
                    masks[layer_idx],
                    state,
                    layer_idx=layer_idx,
                )
                mx.eval(inputs)

            assert _collect_language_model_lm_head_imatrix(model, inputs, collector)
            switch_entries = {
                name: entry
                for name, entry in collector.entries.items()
                if ".switch_mlp." in name
            }
            assert switch_entries
            assert "language_model.lm_head" in collector.entries
            assert "language_model.model.layers.0.self_attn.b_proj" in collector.entries
            embed_q = "language_model.model.layers.1.self_attn.embed_q"
            assert embed_q in collector.entries
            assert collector.entries[embed_q].counts.shape == (2,)
            assert all(entry.counts.shape == (4,) for entry in switch_entries.values())
            assert all(int(entry.counts.sum()) > 0 for entry in switch_entries.values())
        finally:
            collector.restore(model)
        assert linear_attention.fuse_in

    def test_mtp_head_imatrix_hooks_execute(self, monkeypatch):
        from omlx.oq import _collect_mtp_head_imatrix, _run_glm5_next_mtp_blocks
        from omlx.patches import mlx_vlm_glm5_next_compat
        from omlx.patches.mlx_vlm_mtp import glm5_next_vlm_runtime
        from tests.test_mlx_vlm_glm5_next_compat import _tiny_config

        mlx_vlm_glm5_next_compat.apply_mlx_vlm_glm5_next_compat_patch()
        assert glm5_next_vlm_runtime.apply()
        from mlx_vlm.models.glm5_next import Model

        config = _tiny_config()
        config.text_config.index_topk = 2048
        config.text_config.num_nextn_predict_layers = 1
        monkeypatch.setattr("omlx.patches.mlx_lm_mtp._MTP_ACTIVE", True)
        model = Model(config)
        language_model = model.language_model
        # Past 8 rows, attention reads embed_q only through q_b_proj's hook.
        tokens = mx.arange(1, 13, dtype=mx.int32)[None]
        layers = language_model.model.layers
        inputs = language_model.model.embed_tokens(tokens)
        inputs, masks, state = _prepare_layer_inputs(model, layers, tokens, inputs)

        collector = OQImatrixCollector()
        collector.install(model)
        try:
            for layer_idx, layer in enumerate(layers):
                inputs, _ = _forward_layer_result(
                    layer, inputs, masks[layer_idx], state, layer_idx=layer_idx
                )
            assert _collect_mtp_head_imatrix(model, tokens, inputs)
        finally:
            collector.restore(model)
        assert "language_model.mtp.0.eh_proj" in collector.entries

        # The streamed collector installs the head alone under its entry prefix.
        head = language_model.mtp[0]
        collector = OQImatrixCollector()
        collector.install(head, name_prefix="language_model.mtp.0.")
        try:
            embed = language_model.model.embed_tokens
            _run_glm5_next_mtp_blocks([head], inputs, embed, tokens[:, 1:])
        finally:
            collector.restore(head)
        assert "language_model.mtp.0.block.self_attn.embed_q" in collector.entries


@pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
class TestQwen35TextCheckpoint:
    @pytest.fixture(
        params=[
            pytest.param(("qwen3_5_text", False), id="dense-text"),
            pytest.param(("qwen3_5_moe_text", False), id="moe-text"),
            pytest.param(("qwen3_5", False), id="existing-name"),
            pytest.param(("qwen3_5_text", True), id="dense-text-mtp"),
        ]
    )
    def checkpoint(self, tmp_path, request):
        from mlx.utils import tree_flatten
        from mlx_lm.models import qwen3_5, qwen3_5_moe
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from transformers import PreTrainedTokenizerFast

        from omlx.patches.mlx_lm_mtp import (
            apply_mlx_lm_mtp_patch,
            is_mtp_active,
            set_mtp_active,
        )

        model_type, with_mtp = request.param
        config = {
            "model_type": model_type,
            "hidden_size": 64,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "linear_num_value_heads": 4,
            "linear_num_key_heads": 2,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "vocab_size": 64,
            "full_attention_interval": 2,
            "max_position_embeddings": 512,
            "mtp_num_hidden_layers": int(with_mtp),
            "tie_word_embeddings": False,
        }
        if "moe" in model_type:
            config.update(
                num_experts=4,
                num_experts_per_tok=2,
                shared_expert_intermediate_size=64,
                moe_intermediate_size=64,
            )
            module = qwen3_5_moe
        else:
            module = qwen3_5
        mx.random.seed(7)
        apply_mlx_lm_mtp_patch()
        was_active = is_mtp_active()
        try:
            set_mtp_active(with_mtp)
            model = module.Model(module.ModelArgs.from_dict(config))
        finally:
            set_mtp_active(was_active)
        model.set_dtype(mx.bfloat16)
        source = tmp_path / "source"
        source.mkdir()
        weights = {
            name.removeprefix("language_model."): value
            for name, value in tree_flatten(model.parameters())
        }
        mx.save_safetensors(str(source / "model.safetensors"), weights)
        (source / "config.json").write_text(json.dumps(config))
        vocab = {f"t{i}": i for i in range(config["vocab_size"])}
        tokenizer = Tokenizer(WordLevel(vocab, unk_token="t0"))
        PreTrainedTokenizerFast(
            tokenizer_object=tokenizer, unk_token="t0"
        ).save_pretrained(source)
        return source, model, config

    def test_source_load_matches_the_supported_model(self, checkpoint):
        from omlx.utils.model_loading import (
            lm_load_compat,
            maybe_apply_pre_load_patches,
        )

        source, expected, config = checkpoint
        maybe_apply_pre_load_patches(str(source))
        loaded, _ = lm_load_compat(str(source))
        tokens = mx.array([[1, 2, 3]])

        assert mx.array_equal(loaded(tokens), expected(tokens)).item()
        assert json.loads((source / "config.json").read_text()) == config

    def test_oqe_collects_imatrix_and_output_reloads(
        self, checkpoint, tmp_path, monkeypatch
    ):
        from mlx_lm.utils import load_model

        from omlx import oq

        source, _, config = checkpoint
        tokens = (mx.arange(128).reshape(8, 16) % 63 + 1).astype(mx.int32)
        monkeypatch.setattr(
            oq, "_load_calibration_data", lambda *args, **kwargs: tokens
        )
        output = tmp_path / "oqe"
        quantize_oq_streaming(
            str(source),
            str(output),
            4,
            enhanced=True,
            imatrix_num_samples=4,
            imatrix_seq_length=16,
            sensitivity_map_override={0: 0.1, 1: 0.2},
        )

        report = json.loads((output / "oq_imatrix_report.json").read_text())
        assert report["applied"]
        assert report["missing"] == ["language_model.lm_head"]
        assert not report["mismatched"]
        output_config = json.loads((output / "config.json").read_text())
        assert output_config["model_type"] == config["model_type"].removesuffix("_text")
        loaded, _ = load_model(output, strict=True)
        assert mx.isfinite(loaded(tokens[:1])).all().item()

    def test_proxy_output_reloads(self, checkpoint, tmp_path):
        from mlx_lm.utils import load_model

        source, _, _ = checkpoint
        output = tmp_path / "proxy"
        _build_streaming_proxy_for_sensitivity(str(source), output, dtype="bfloat16")

        loaded, _ = load_model(output, strict=True)
        assert mx.isfinite(loaded(mx.array([[1, 2, 3]]))).all().item()

    def test_sensitivity_survives_mtp_patch_reapplied_in_flight(self, checkpoint):
        _, model, config = checkpoint
        tokens = (mx.arange(32).reshape(2, 16) % 63 + 1).astype(mx.int32)

        def forward(ids):
            out = model(ids)
            apply_mlx_lm_mtp_patch()
            return out

        targets = oq._sensitivity_targets(model, config, 4, routed=False)
        scores = oq_sensitivity.layer_fisher(model, forward, tokens, targets)

        assert min(scores["other"].values()) > 0


def _flint_config(window=513):
    from mlx_vlm.models.flint.config import ModelConfig

    return ModelConfig(
        hidden_size=64,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=128,
        layer_types=["full_attention", "sliding_attention", "full_attention"],
        no_rope_layer_indices=[0, 2],
        mlp_only_layers=[0],
        num_experts=2,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        sliding_window=window,
        eos_token_id=[2],
    )


def _flint_checkpoint(path, window=513, *, args=None):
    """Save a BF16 Flint checkpoint in the original one-tensor-per-expert layout."""
    from dataclasses import asdict

    from mlx.utils import tree_flatten
    from mlx_vlm.models.flint.flint import Model
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    mx.random.seed(17)
    if args is None:
        args = _flint_config(window)
    model = Model(args)
    model.set_dtype(mx.bfloat16)
    weights = {}
    for key, value in tree_flatten(model.parameters()):
        key = key.removeprefix("language_model.")
        if ".switch_mlp." in key:
            prefix, projection = key.split(".switch_mlp.")
            for expert in range(args.num_experts):
                weights[f"{prefix}.experts.{expert}.{projection}"] = value[expert]
        elif not key.endswith(".expert_bias"):
            weights[key] = value
    path.mkdir()
    mx.save_safetensors(str(path / "model.safetensors"), weights)
    config = {**asdict(args), "architectures": ["FlintForCausalLM"]}
    (path / "config.json").write_text(json.dumps(config))
    vocab = {f"t{index}": index for index in range(args.vocab_size)}
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="t0"))
    tokenizer.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="t0").save_pretrained(
        path
    )
    return model, config


@pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
class TestFlintCalibration:
    @pytest.mark.parametrize("window,length", [(3, 6), (513, 514)])
    def test_layer_walk_matches_native_forward(self, window, length):
        from mlx_vlm.models.flint.flint import Model

        from omlx.oq import (
            _collect_language_model_lm_head_imatrix,
            _prepare_layer_inputs,
        )

        mx.random.seed(5)
        model = Model(_flint_config(window))
        model.set_dtype(mx.bfloat16)
        tokens = (mx.arange(length)[None, :] % 100).astype(mx.int32)
        core = model.language_model.model
        inputs = core.embed_tokens(tokens)
        inputs, masks, state = _prepare_layer_inputs(
            model, model.layers, tokens, inputs
        )
        for index, layer in enumerate(model.layers):
            inputs, _ = _forward_layer_result(
                layer, inputs, masks[index], state, layer_idx=index
            )
        assert mx.array_equal(core.norm(inputs), core(tokens)).item()

        collector = OQImatrixCollector()
        collector.install(model)
        try:
            assert _collect_language_model_lm_head_imatrix(model, inputs, collector)
        finally:
            collector.restore(model)

    def test_streamed_calibration_matches_resident(self, tmp_path, monkeypatch):
        import omlx.oq as oq

        source = tmp_path / "source"
        model, config = _flint_checkpoint(source, window=3)
        length = 6
        tokens = (mx.arange(8 * length).reshape(8, length) % 100).astype(mx.int32)
        monkeypatch.setattr(oq, "_load_calibration_data", lambda *a, **kw: tokens)
        resident, _ = oq._collect_imatrix_from_model(
            model,
            object(),
            config,
            calib_dataset=oq._OQE_CALIB_DATASET,
            num_samples=2,
            seq_length=length,
        )
        streamed = oq._load_or_collect_imatrix(
            str(source),
            config,
            cache_path=str(tmp_path / "imatrix.npz"),
            reuse_cache=False,
            num_samples=2,
            seq_length=length,
            strict=True,
            trust_remote_code=False,
            stream_calibration=True,
            require_mtp_entries=False,
        )

        assert "language_model.lm_head" in streamed.entries
        assert streamed.entries.keys() == resident.keys()
        for name, entry in resident.items():
            np.testing.assert_array_equal(streamed.entries[name].counts, entry.counts)
            np.testing.assert_allclose(
                streamed.entries[name].in_sum2, entry.in_sum2, rtol=1e-5
            )

    @pytest.mark.parametrize("stream_calibration", [False, True])
    def test_oqe_output_strictly_reloads(
        self, tmp_path, monkeypatch, stream_calibration
    ):
        from mlx_vlm.utils import load_model

        import omlx.oq as oq

        assert apply_flint_decode_patch()
        source = tmp_path / "source"
        _flint_checkpoint(source)
        tokens = (mx.arange(128).reshape(8, 16) % 100).astype(mx.int32)
        monkeypatch.setattr(oq, "_load_calibration_data", lambda *a, **kw: tokens)
        output = tmp_path / "output"
        oq.quantize_oq_streaming(
            str(source),
            str(output),
            4,
            enhanced=True,
            stream_calibration=stream_calibration,
            auto_proxy_sensitivity=False,
            imatrix_strict=True,
            imatrix_num_samples=2,
            imatrix_seq_length=16,
        )

        loaded = load_model(output, lazy=False, strict=True, trust_remote_code=False)
        assert mx.isfinite(loaded(tokens[:1]).logits).all().item()
        report = json.loads((output / "oq_imatrix_report.json").read_text())
        assert report["applied"] and not report["missing"] and not report["mismatched"]


@pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
class TestInklingLayerWalk:
    """Calibration layer-walk wiring for inkling."""

    def _model(self):
        import importlib

        from omlx.patches.mlx_vlm_inkling_compat import (
            apply_mlx_vlm_inkling_compat_patch,
        )

        apply_mlx_vlm_inkling_compat_patch()
        compat = importlib.import_module("tests.test_mlx_vlm_inkling_compat")
        return compat._tiny_language_model()

    def test_prepare_layer_inputs_uses_inkling_branch(self):
        from types import SimpleNamespace

        from omlx.oq import _prepare_layer_inputs

        lm = self._model()
        wrapper = SimpleNamespace(model_type="inkling_mm_model")
        inputs = mx.random.normal((1, 6, 32))
        calib = mx.zeros((1, 6), dtype=mx.int32)
        out_inputs, masks, state = _prepare_layer_inputs(
            wrapper, lm.model.layers, calib, inputs
        )
        assert out_inputs is inputs
        assert masks == [None, None]
        assert isinstance(state, dict) and state.get("kind") == "inkling"

    def test_forward_layer_result_runs_block(self):
        from omlx.oq import _forward_layer_result

        lm = self._model()
        inputs = mx.random.normal((1, 6, 32))
        out, aux = _forward_layer_result(
            lm.model.layers[0], inputs, None, {"kind": "inkling"}
        )
        assert out is not None
        assert out.shape == (1, 6, 32)

    def test_find_model_layers_routes_through_embed_norm(self):
        from types import SimpleNamespace

        from omlx.oq import _find_model_layers

        lm = self._model()
        vlm = SimpleNamespace(language_model=lm)
        embed_fn, layers = _find_model_layers(vlm)
        assert layers is lm.model.layers
        # use_embed_norm=True checkpoints must calibrate through
        # InklingModel.embed(), not raw embed_tokens.
        assert embed_fn == lm.model.embed
        tokens = mx.array([[1, 2, 3]])
        normed = embed_fn(tokens)
        raw = lm.model.embed_tokens(tokens)
        assert float(mx.max(mx.abs(normed - raw))) > 0.0

    def test_oqe_capture_matches_vendored_switch_children(self):
        from omlx.oq import _OQE_SWITCH_LINEAR_CLASSES

        lm = self._model()
        sparse = lm.model.layers[1].mlp
        assert type(sparse.switch_mlp.gate_proj).__name__ in (
            _OQE_SWITCH_LINEAR_CLASSES
        )
        assert type(sparse.shared_experts.down_proj).__name__ == "Linear"


@pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
class TestInklingModelSanitizer:
    def test_vlm_sanitize_chain_handles_helper_methods(self):
        """The oQ VLM sanitize chain runs Model.sanitize on a _Proxy, and
        inkling's sanitize calls sibling instance methods — the proxy must
        resolve them from the model class (regression: proxy AttributeError
        aborted proxy builds for sensitivity/imatrix)."""
        from omlx.oq import _build_model_sanitizer

        config = {
            "model_type": "inkling_mm_model",
            "architectures": ["InklingForConditionalGeneration"],
            "vision_config": {"patch_size": 40},
            "audio_config": {"n_mel_bins": 80},
            "text_config": {"hidden_size": 8, "num_hidden_layers": 2},
        }
        sanitize_fn = _build_model_sanitizer(config)
        assert sanitize_fn is not None

        hidden, inter, n_experts = 8, 4, 2
        weights = {
            "model.llm.layers.1.mlp.experts.w13_weight": mx.zeros(
                (n_experts, 2 * inter, hidden)
            ),
            "model.llm.layers.1.mlp.experts.w2_weight": mx.zeros(
                (n_experts, hidden, inter)
            ),
            "model.llm.layers.1.attn.wq_du.weight": mx.zeros((hidden, hidden)),
            "model.llm.layers.1.attn.wk_dv.weight": mx.zeros((hidden, hidden)),
            "model.llm.layers.1.attn.wv_dv.weight": mx.zeros((hidden, hidden)),
            "model.llm.layers.1.attn.wr_du.weight": mx.zeros((hidden, hidden)),
            "model.llm.embed.weight": mx.zeros((16, hidden)),
        }
        out = sanitize_fn(weights)
        prefix = "language_model.model.layers.1."
        assert prefix + "mlp.switch_mlp.gate_proj.weight" in out
        assert prefix + "self_attn.qkvr_proj.weight" in out
        assert "language_model.model.embed_tokens.weight" in out


@pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
class TestEstimateBpwPostSanitizeNames:
    def test_inkling_style_fused_source_names_are_priced(self, tmp_path):
        """Source names without a .weight suffix (experts.w13_weight) must
        be priced through the sanitize plan — the raw scan treated ~97% of
        an inkling checkpoint as fp16 passthrough (15.8 bpw)."""
        from omlx.patches.mlx_vlm_inkling_compat import (
            apply_mlx_vlm_inkling_compat_patch,
        )

        apply_mlx_vlm_inkling_compat_patch()

        src = tmp_path / "Inkling-Tiny"
        src.mkdir()
        hidden, inter, n_experts = 64, 64, 4
        tensors = {
            "model.llm.layers.1.mlp.experts.w13_weight": np.zeros(
                (n_experts, 2 * inter, hidden), dtype=np.float16
            ),
            "model.llm.layers.1.mlp.experts.w2_weight": np.zeros(
                (n_experts, hidden, inter), dtype=np.float16
            ),
            "model.llm.embed.weight": np.zeros((256, hidden), dtype=np.float16),
        }
        _write_safetensors(str(src / "weights.safetensors"), tensors)
        (src / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "inkling_mm_model",
                    "architectures": ["InklingForConditionalGeneration"],
                    "vision_config": {"patch_size": 40},
                    "audio_config": {"n_mel_bins": 80},
                    "text_config": {
                        "hidden_size": hidden,
                        "num_hidden_layers": 2,
                        "n_routed_experts": n_experts,
                    },
                }
            )
        )

        est = estimate_bpw_and_size(str(src), 4)
        # Experts dominate the parameter count; a raw-name scan reports
        # ~15-16 bpw because none of them end in ".weight".
        assert est["effective_bpw"] < 8.0, est


_QWEN3_5_STREAM_TEXT = {
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 8,
    "linear_num_value_heads": 4,
    "linear_num_key_heads": 2,
    # The gated-delta Metal kernel needs a key head dim of 32.
    "linear_key_head_dim": 32,
    "linear_value_head_dim": 16,
    "linear_conv_kernel_dim": 4,
    # Layers 0 and 2 are gated delta nets, 1 and 3 full attention.
    "full_attention_interval": 2,
    "rms_norm_eps": 1e-6,
    "vocab_size": 128,
    "max_position_embeddings": 256,
    "tie_word_embeddings": False,
    "rope_parameters": {
        "rope_type": "default",
        "mrope_section": [2, 1, 1],
        "rope_theta": 10000,
        "partial_rotary_factor": 1.0,
    },
}
_QWEN3_5_STREAM_EXPERTS = {
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 32,
    "shared_expert_intermediate_size": 32,
}


def _qwen3_5_stream_source(path, model_type, *, vlm, mtp):
    """Save a tiny BF16 Qwen3.5 checkpoint in the Hugging Face layout.

    The vision tower is left out because calibration never runs it.
    """
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    from omlx.patches.mlx_lm_mtp import (
        apply_mlx_lm_mtp_patch,
        is_mtp_active,
        set_mtp_active,
    )
    from omlx.utils.model_loading import maybe_apply_pre_load_patches

    moe = model_type == "qwen3_5_moe"
    text = {
        **_QWEN3_5_STREAM_TEXT,
        **(_QWEN3_5_STREAM_EXPERTS if moe else {}),
        "model_type": f"{model_type}_text",
        "mtp_num_hidden_layers": int(mtp),
    }
    prefix = "Qwen3_5Moe" if moe else "Qwen3_5"
    if vlm:
        vision = {
            "model_type": model_type,
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "out_hidden_size": 32,
            "num_heads": 4,
            "patch_size": 14,
            "in_channels": 3,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "num_position_embeddings": 16,
            "deepstack_visual_indexes": [],
        }
        config = {
            "model_type": model_type,
            "architectures": [f"{prefix}ForConditionalGeneration"],
            "text_config": text,
            "vision_config": vision,
        }
    else:
        config = {**text, "architectures": [f"{prefix}ForCausalLM"]}
    path.mkdir()
    (path / "config.json").write_text(json.dumps(config))
    mx.random.seed(5)
    was_active = is_mtp_active()
    try:
        if vlm:
            from mlx_vlm.utils import get_model_and_args, update_module_configs

            from omlx.patches.mlx_vlm_mtp import (
                apply_mlx_vlm_mtp_runtime_patch,
                set_mtp_attach_enabled,
            )

            maybe_apply_pre_load_patches(str(path), for_vlm=True)
            apply_mlx_vlm_mtp_runtime_patch(model_type)
            set_mtp_attach_enabled(True)
            set_mtp_active(mtp)
            cfg = json.loads(json.dumps(config))
            model_class, _ = get_model_and_args(config=cfg, model_path=path)
            model_config = update_module_configs(
                model_class.ModelConfig.from_dict(cfg),
                model_class,
                cfg,
                ["text", "vision", "perceiver", "projector", "audio"],
            )
            model = model_class.Model(model_config)
            root = "model.language_model."
        else:
            from mlx_lm.models import qwen3_5, qwen3_5_moe

            apply_mlx_lm_mtp_patch()
            set_mtp_active(mtp)
            module = qwen3_5_moe if moe else qwen3_5
            model = module.Model(module.ModelArgs.from_dict(config))
            root = "model."
    finally:
        set_mtp_active(was_active)
    model.set_dtype(mx.bfloat16)
    params = dict(tree_flatten(model.parameters()))
    assert any(".mtp." in key for key in params) == mtp
    weights = {}
    for key, value in params.items():
        if key.startswith("vision_tower.") or ".switch_mlp.up_proj." in key:
            continue
        if key.endswith(".conv1d.weight"):
            value = mx.moveaxis(value, 2, 1)
        if ".switch_mlp." in key:
            layer, projection = key.split(".switch_mlp.")
            if projection.startswith("gate_proj"):
                up = params[f"{layer}.switch_mlp.up_proj.weight"]
                key = f"{layer}.experts.gate_up_proj"
                value = mx.concatenate([value, up], axis=-2)
            else:
                key = f"{layer}.experts.down_proj"
        for old, new in (
            ("language_model.model.", root),
            ("language_model.mtp.", "mtp."),
            ("language_model.lm_head.", "lm_head."),
        ):
            if key.startswith(old):
                key = new + key[len(old) :]
        weights[key] = value
    mx.save_safetensors(str(path / "model.safetensors"), weights)
    vocab = {f"t{i}": i for i in range(text["vocab_size"])}
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="t0"))
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="t0").save_pretrained(
        path
    )
    return config


_QWEN3_5_STREAM_CASES = [
    pytest.param("qwen3_5_moe", True, True, id="moe-vlm-mtp"),
    pytest.param("qwen3_5_moe", False, True, id="moe-text-mtp"),
    pytest.param("qwen3_5", False, False, id="dense-text"),
]


def _muse_glimmer_stream_source(
    path: Path,
    *,
    hidden_size: int = 32,
    intermediate_size: int = 64,
    dtype=mx.bfloat16,
) -> dict:
    text = {
        "model_type": "muse_glimmer_text",
        "vocab_size": 128,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": hidden_size // 4,
        "max_position_embeddings": 256,
        "sliding_window": 8,
        "layer_types": ["sliding_attention", "full_attention"],
        "layer_rope_theta": [10000.0, 0],
    }
    vision = {
        "hidden_size": 8,
        "intermediate_size": 16,
        "num_attention_heads": 2,
        "num_hidden_layers": 2,
        "patch_size": 2,
        "patch_temporal": 2,
        "merge_size": 2,
        "pos_emb_height": 4,
        "pos_emb_width": 4,
        "max_position_embeddings": 16,
        "layer_types": ["window_attention", "full_attention"],
    }
    config = {
        "model_type": "muse_glimmer",
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "text_config": text,
        "vision_config": vision,
        "image_token_id": 7,
        "video_token_id": 6,
        "out_hidden_size": 32,
        "projector_hidden_size": 16,
    }
    mx.random.seed(17)
    model = _tiny_vlm_model(path, config)
    model.set_dtype(dtype)
    weights = {}
    for key, value in tree_flatten(model.parameters()):
        if key.startswith("language_model.model."):
            key = "model.language_model." + key[len("language_model.model.") :]
        elif key.startswith("language_model.lm_head."):
            key = "lm_head." + key[len("language_model.lm_head.") :]
        elif not key.startswith("model."):
            key = "model." + key
        weights[key] = value
    mx.save_safetensors(str(path / "model.safetensors"), weights)
    vocab = {f"t{i}": i for i in range(text["vocab_size"])}
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="t0"))
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="t0").save_pretrained(
        path
    )
    return config


def _assert_streamed_sensitivity_matches(
    monkeypatch, source, config, tokens, load, rtol=1e-4
):
    monkeypatch.setattr(oq, "_load_calibration_data", lambda *a, **kw: tokens)
    monkeypatch.setattr(oq, "load_mlx_lm_tokenizer", lambda *a, **kw: object())
    resident, streamed = json.loads(json.dumps(config)), json.loads(json.dumps(config))
    maps = [
        (
            oq._measure_sensitivity_from_model(load(), object(), resident, 2.5),
            oq._measure_sensitivity_streaming(source, streamed, 2.5),
        )
    ]
    if (
        "_oq_routed_sensitivity_map" in resident
        or "_oq_routed_sensitivity_map" in streamed
    ):
        maps.append(
            (
                resident["_oq_routed_sensitivity_map"],
                streamed["_oq_routed_sensitivity_map"],
            )
        )
    for want, got in maps:
        assert sorted(got) == sorted(want)
        np.testing.assert_allclose(
            [got[k] for k in want], list(want.values()), rtol=rtol
        )


@pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
class TestStreamedCalibration:
    @pytest.fixture
    def checkpoint(self, tmp_path, monkeypatch):
        from dataclasses import asdict
        from mlx.utils import tree_flatten
        from tests.test_mlx_vlm_qwen4_exp_compat import _tiny_config
        import omlx.oq as oq

        cfg = _tiny_config()
        cfg.text_config.linear_key_head_dim = 32
        cfg.text_config.linear_value_head_dim = 32
        from mlx_vlm.models.qwen4_exp.language import (
            configure_mtp_runtime,
            configure_ple_runtime,
        )
        from mlx_vlm.models.qwen4_exp.qwen4_exp import Model

        source = tmp_path / "source"
        source.mkdir()
        index = source / "model.safetensors.index.json"
        index.write_text(
            json.dumps({"weight_map": {"mtp.fc_hidden.weight": "model.safetensors"}})
        )
        configure_ple_runtime(source, mode="resident")
        configure_mtp_runtime(source, enabled=True)
        mx.random.seed(7)
        model = Model(cfg)
        model.eval()
        weights = {
            key: value.astype(mx.bfloat16) if value.dtype == mx.float32 else value
            for key, value in tree_flatten(model.parameters())
        }
        scale_key = next(
            key for key in weights if key.endswith("ngram_embedding.weight_scale")
        )
        weights[scale_key] = mx.array([0.25], dtype=mx.bfloat16)
        model.load_weights(list(weights.items()))
        mx.eval(model.parameters())
        config = asdict(cfg)
        config["architectures"] = ["Qwen4ExpForConditionalGeneration"]
        config["text_config"]["mtp_num_hidden_layers"] = 1
        (source / "config.json").write_text(json.dumps(config))
        mx.save_safetensors(str(source / "model.safetensors"), weights)
        index.write_text(
            json.dumps({"weight_map": {key: "model.safetensors" for key in weights}})
        )
        tokens = mx.array(
            [
                [1, 2, 3, 4, 5, 6],
                [2, 3, 4, 5, 6, 7],
                [3, 4, 5, 6, 7, 8],
                [4, 5, 6, 7, 8, 9],
            ],
            dtype=mx.int32,
        )
        monkeypatch.setattr(oq, "_load_calibration_data", lambda *a, **kw: tokens)
        monkeypatch.setattr("mlx_lm.tokenizer_utils.load", lambda *a, **kw: object())
        yield source, config, model, tokens, scale_key
        configure_mtp_runtime(source, enabled=False)
        configure_ple_runtime(source, mode="resident")
        mx.synchronize()
        mx.clear_cache()

    @pytest.mark.parametrize("keep_mtp", [False, True])
    def test_imatrix_parity_and_cache_reuse(
        self, checkpoint, tmp_path, monkeypatch, keep_mtp
    ):
        import omlx.oq as oq

        source, config, model, tokens, _ = checkpoint
        resident, _ = oq._collect_imatrix_from_model(
            model,
            object(),
            config,
            calib_dataset=oq._OQE_CALIB_DATASET,
            num_samples=2,
            seq_length=6,
        )
        monkeypatch.setattr(
            "mlx_vlm.utils.load_model",
            MagicMock(
                side_effect=AssertionError("streaming must not load the whole model")
            ),
        )
        kwargs = dict(
            cache_path=str(tmp_path / "imatrix.npz"),
            reuse_cache=True,
            num_samples=2,
            seq_length=6,
            strict=False,
            trust_remote_code=False,
            stream_calibration=True,
            require_mtp_entries=keep_mtp,
        )
        first = oq._load_or_collect_imatrix(str(source), config, **kwargs)
        assert first.metadata["collection"]["processed_samples"] == 4
        expected = {
            key: value
            for key, value in resident.items()
            if keep_mtp or not key.startswith("mtp.")
        }
        assert first.entries.keys() == expected.keys()
        for key, entry in expected.items():
            np.testing.assert_array_equal(first.entries[key].counts, entry.counts)
            np.testing.assert_array_equal(
                first.entries[key].in_sum2, entry.in_sum2, err_msg=key
            )
        second = oq._load_or_collect_imatrix(str(source), config, **kwargs)
        assert not first.reused and second.reused

    @pytest.mark.parametrize("text_only", [False, True])
    @pytest.mark.parametrize("keep_mtp", [False, True])
    def test_output_preserves_ple_scale_and_reloads(
        self, checkpoint, tmp_path, monkeypatch, keep_mtp, text_only
    ):
        from mlx.utils import tree_flatten
        from mlx_vlm.utils import load_model
        from omlx.patches.mlx_vlm_qwen4_exp_compat import configure_qwen4_exp_runtime
        import omlx.oq as oq

        source, config, model, tokens, scale_key = checkpoint

        def unexpected_measurement(*args, **kwargs):
            raise AssertionError("explicit sensitivity override must skip measurement")

        monkeypatch.setattr(
            oq, "_measure_sensitivity_from_model", unexpected_measurement
        )
        output = tmp_path / "output"
        oq.quantize_oq_streaming(
            str(source),
            str(output),
            4,
            group_size=32,
            enhanced=True,
            stream_calibration=True,
            imatrix_num_samples=2,
            imatrix_seq_length=6,
            sensitivity_map_override={0: 1, 1: 1},
            preserve_mtp=keep_mtp,
            text_only=text_only,
        )
        configure_qwen4_exp_runtime(output, mode="resident", mtp_enabled=keep_mtp)
        entry = discover_models(tmp_path)["output"]
        assert (entry.model_type, entry.engine_type) == (
            "llm" if text_only else "vlm",
            "vlm",
        )
        loaded = load_model(output, lazy=True, strict=True)
        parameters = dict(tree_flatten(loaded.parameters()))
        assert any(key.startswith("vision_tower.") for key in parameters) == (
            not text_only
        )
        assert parameters[scale_key].item() == 0.25
        assert any(key.startswith("mtp.") for key in parameters) == keep_mtp
        assert mx.isfinite(loaded(tokens).logits).all().item()

    @pytest.mark.parametrize(
        "explicit,kind,over_budget,block_fp8,expected",
        [
            (None, "llama", True, False, False),
            (None, "minimax_m3_vl", True, False, True),
            (None, "glm5_next", True, False, True),
            (None, "qwen4_exp", False, False, False),
            (None, "qwen4_exp", False, True, True),
            (None, "llama", False, True, False),
            (False, "qwen4_exp", True, True, False),
            (True, "qwen4_exp", False, False, True),
            (None, "qwen3_5_moe", True, False, True),
            (None, "qwen3_5_text", True, False, True),
            (None, "muse_glimmer", True, False, True),
        ],
    )
    def test_selection(self, explicit, kind, over_budget, block_fp8, expected):
        import omlx.oq as oq

        fp8 = {"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128]}
        config = {"quantization_config": fp8 if block_fp8 else {}}
        assert (
            oq._resolve_stream_calibration(
                explicit,
                model_exceeds_ram=over_budget,
                model_type=kind,
                block_fp8=oq._block_fp8_source(config),
            )
            is expected
        )

    def test_explicit_unsupported_layout_fails_before_loading(self):
        import omlx.oq as oq

        with pytest.raises(ValueError, match="streaming imatrix sourcer"):
            oq._resolve_stream_calibration(
                True, model_exceeds_ram=True, model_type="llama"
            )

    def test_mmap_ple_is_filtered_before_materialization(self):
        import omlx.oq as oq

        prefix = "language_model.model.layers.1."
        skipped = prefix + "ple.ple_embedding.ngram_embedding.shards.0.weight"
        kept = prefix + "self_attn.q_proj.weight"

        class Plan(dict):
            def pop(self, key):
                assert key != skipped, "mmap PLE must not be materialized"
                return super().pop(key)

        plan = Plan({skipped: object(), kept: mx.ones((2, 2))})
        items = oq._streamed_layer_items(plan, 1, skip_key=oq._qwen4_exp_mmap_skip_key)
        assert [key for key, _ in items] == ["self_attn.q_proj.weight"]

    @pytest.mark.parametrize("nvfp4", [False, True])
    def test_muse_spark_collection_matches_resident(self, tmp_path, monkeypatch, nvfp4):
        from tests.test_mlx_vlm_muse_glimmer_compat import _spark_oq_source
        import omlx.oq as oq

        source = tmp_path / "source"
        _spark_oq_source(source, nvfp4=nvfp4)
        config = json.loads((source / "config.json").read_text())
        tokens = mx.array([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]])
        monkeypatch.setattr(oq, "_load_calibration_data", lambda *a, **kw: tokens)
        monkeypatch.setattr(oq, "load_mlx_lm_tokenizer", lambda *a, **kw: object())
        model, tokenizer = oq._load_muse_spark_calibration_model(source)
        resident, _ = oq._collect_imatrix_from_model(
            model,
            tokenizer,
            config,
            calib_dataset=oq._OQE_CALIB_DATASET,
            num_samples=2,
            seq_length=6,
        )
        streamed, _ = oq._collect_imatrix_streaming(
            source,
            tokenizer,
            config,
            num_samples=2,
            seq_length=6,
            calib_data=tokens,
        )
        attn = "language_model.model.layers.1.self_attn."
        assert {attn + p for p in ("q_proj", "k_proj", "v_proj", "gate_proj")} <= set(
            resident
        )
        assert "language_model.model.layers.1.mlp.switch_mlp.down_proj" in resident
        assert resident.keys() == streamed.keys()
        tolerance = 0.02 if nvfp4 else 1e-5
        for key, entry in resident.items():
            np.testing.assert_array_equal(streamed[key].counts, entry.counts)
            error = np.linalg.norm(streamed[key].in_sum2 - entry.in_sum2)
            assert error <= tolerance * np.linalg.norm(entry.in_sum2), key

    def test_streaming_embeds_one_round_at_a_time(self, tmp_path, monkeypatch):
        from tests.test_mlx_vlm_muse_glimmer_compat import _spark_oq_source
        import omlx.oq as oq

        _spark_oq_source(tmp_path, nvfp4=False)
        config = json.loads((tmp_path / "config.json").read_text())
        tokens = mx.array([[1 + i + 6 * r for i in range(6)] for r in range(8)])
        monkeypatch.setattr(oq, "load_mlx_lm_tokenizer", lambda *a, **kw: object())
        rows = []
        embed = oq._streamed_embed
        monkeypatch.setattr(
            oq,
            "_streamed_embed",
            lambda w, data, cfg: rows.append(data.shape[0]) or embed(w, data, cfg),
        )
        oq._collect_imatrix_streaming(
            tmp_path, object(), config, num_samples=2, seq_length=6, calib_data=tokens
        )
        assert rows and max(rows) <= 2, rows

    def test_qwen3_5_sensitivity_matches_resident(self, tmp_path, monkeypatch):
        monkeypatch.setitem(_QWEN3_5_STREAM_TEXT, "num_hidden_layers", 2)
        source = tmp_path / "source"
        config = _qwen3_5_stream_source(source, "qwen3_5_moe", vlm=True, mtp=True)
        tokens = (mx.arange(16).reshape(4, 4) * 7 % 120 + 1).astype(mx.int32)
        _assert_streamed_sensitivity_matches(
            monkeypatch,
            source,
            config,
            tokens,
            lambda: oq._load_calibration_model(str(source), dict(config))[0],
        )

    def test_plain_oq_streams_sensitivity_instead_of_building_a_proxy(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setitem(_QWEN3_5_STREAM_TEXT, "num_hidden_layers", 2)
        source = tmp_path / "source"
        _qwen3_5_stream_source(source, "qwen3_5", vlm=False, mtp=False)
        tokens = (mx.arange(16).reshape(4, 4) * 7 % 120 + 1).astype(mx.int32)
        monkeypatch.setattr(oq, "_load_calibration_data", lambda *a, **kw: tokens)
        budget = oq._calibration_memory_budget
        monkeypatch.setattr(
            oq,
            "_calibration_memory_budget",
            lambda *a, **kw: {**budget(*a, **kw), "requires_proxy": True},
        )
        monkeypatch.setattr(
            oq,
            "_build_proxy_for_sensitivity",
            MagicMock(side_effect=AssertionError("proxy built")),
        )

        oq.quantize_oq_streaming(str(source), str(tmp_path / "out"), 4)

        assert json.loads((tmp_path / "out" / "config.json").read_text())[
            "quantization"
        ]

    def test_minimax_sensitivity_matches_resident(self, tmp_path, monkeypatch):
        apply_mlx_vlm_minimax_m3_compat_patch()
        language = importlib.import_module("mlx_vlm.models.minimax_m3_vl.language")
        args = _tiny_text_config(pack_shared_expert=False)
        args.vocab_size = 64
        args.num_hidden_layers = 2
        args.moe_layer_freq = [0, 1]
        args.layer_types = ["full_attention", "full_attention"]
        model = nn.Module()
        model.language_model = language.LanguageModel(args)
        model.eval()
        config = {
            "model_type": "minimax_m3_vl",
            "text_config": vars(args),
            "architectures": ["MiniMaxM3ForConditionalGeneration"],
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        mx.save_safetensors(
            str(tmp_path / "model.safetensors"), dict(tree_flatten(model.parameters()))
        )
        tokens = (mx.arange(16).reshape(2, 8) % 63 + 1).astype(mx.int32)
        _assert_streamed_sensitivity_matches(
            monkeypatch, tmp_path, config, tokens, lambda: model
        )

    @pytest.mark.parametrize("nvfp4", [False, True])
    def test_muse_spark_sensitivity_matches_resident(
        self, tmp_path, monkeypatch, nvfp4
    ):
        _spark_oq_source(tmp_path, nvfp4=nvfp4)
        for path in [] if nvfp4 else tmp_path.glob("*.safetensors"):
            weights = mx.load(str(path))
            mx.save_safetensors(
                str(path),
                {
                    k: v.astype(mx.float32) if v.dtype == mx.bfloat16 else v
                    for k, v in weights.items()
                },
            )
        _assert_streamed_sensitivity_matches(
            monkeypatch,
            tmp_path,
            json.loads((tmp_path / "config.json").read_text()),
            mx.array([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]]),
            lambda: oq._load_muse_spark_calibration_model(tmp_path)[0],
            rtol=0.05,
        )

    def test_minimax_collection_matches_resident(self, tmp_path, monkeypatch):
        from dataclasses import asdict
        from mlx.utils import tree_flatten
        from omlx.patches.mlx_vlm_minimax_m3_compat import (
            apply_mlx_vlm_minimax_m3_compat_patch,
        )
        import omlx.oq as oq

        apply_mlx_vlm_minimax_m3_compat_patch()
        from tests.test_mlx_vlm_minimax_m3_compat import _tiny_text_config
        from mlx_vlm.models.minimax_m3_vl.language import MiniMaxM3Model

        args = _tiny_text_config(pack_shared_expert=False)
        args.vocab_size = 64
        args.num_hidden_layers = 2
        args.moe_layer_freq = [0, 1]
        args.layer_types = ["full_attention", "full_attention"]
        model = nn.Module()
        model.language_model = nn.Module()
        model.language_model.model = MiniMaxM3Model(args)
        model.eval()
        config = {
            "model_type": "minimax_m3_vl",
            "text_config": asdict(args),
            "architectures": ["MiniMaxM3ForConditionalGeneration"],
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        mx.save_safetensors(
            str(tmp_path / "model.safetensors"), dict(tree_flatten(model.parameters()))
        )
        tokens = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
        monkeypatch.setattr(oq, "_load_calibration_data", lambda *a, **kw: tokens)
        resident, _ = oq._collect_imatrix_from_model(
            model,
            object(),
            config,
            calib_dataset=oq._OQE_CALIB_DATASET,
            num_samples=1,
            seq_length=4,
        )
        streamed, _ = oq._collect_imatrix_streaming(
            tmp_path,
            object(),
            config,
            num_samples=1,
            seq_length=4,
            calib_data=tokens,
        )
        assert resident.keys() == streamed.keys()
        for key, entry in resident.items():
            np.testing.assert_array_equal(streamed[key].counts, entry.counts)
            np.testing.assert_array_equal(streamed[key].in_sum2, entry.in_sum2)

    @pytest.mark.parametrize("model_type,vlm,mtp", _QWEN3_5_STREAM_CASES)
    def test_qwen3_5_collection_matches_resident(
        self, tmp_path, monkeypatch, model_type, vlm, mtp
    ):
        import omlx.oq as oq

        monkeypatch.setitem(_QWEN3_5_STREAM_TEXT, "num_hidden_layers", 2)
        source = tmp_path / "source"
        config = _qwen3_5_stream_source(source, model_type, vlm=vlm, mtp=mtp)
        # As many rows as tokens: a gated delta net would apply a causal mask as
        # a padding mask.
        tokens = (mx.arange(16).reshape(4, 4) * 7 % 120 + 1).astype(mx.int32)
        monkeypatch.setattr(oq, "_load_calibration_data", lambda *a, **kw: tokens)
        streamed, _ = oq._collect_imatrix_streaming(
            source,
            object(),
            json.loads(json.dumps(config)),
            num_samples=4,
            seq_length=4,
            calib_data=tokens,
        )
        resident, _ = oq._collect_imatrix(
            str(source), json.loads(json.dumps(config)), num_samples=4, seq_length=4
        )
        assert "language_model.model.layers.0.linear_attn.in_proj_qkv" in resident
        assert ("language_model.mtp.fc" in resident) == mtp
        assert streamed.keys() == resident.keys()
        for key, entry in resident.items():
            np.testing.assert_array_equal(streamed[key].counts, entry.counts, key)
            np.testing.assert_array_equal(streamed[key].in_sum2, entry.in_sum2, key)

    @pytest.mark.parametrize("model_type", ["qwen3_5_moe", "qwen3_5"])
    def test_qwen3_5_refined_output_matches_resident(
        self, tmp_path, monkeypatch, model_type
    ):
        """Streamed oQe refinement writes the same codes as the resident one."""
        import omlx.oq as oq

        # Layers wide enough to be quantized and refined.
        monkeypatch.setitem(_QWEN3_5_STREAM_TEXT, "num_hidden_layers", 2)
        monkeypatch.setitem(_QWEN3_5_STREAM_TEXT, "hidden_size", 128)
        monkeypatch.setitem(_QWEN3_5_STREAM_TEXT, "intermediate_size", 128)
        for key in ("moe_intermediate_size", "shared_expert_intermediate_size"):
            monkeypatch.setitem(_QWEN3_5_STREAM_EXPERTS, key, 128)
        source = tmp_path / "source"
        _qwen3_5_stream_source(source, model_type, vlm=False, mtp=False)
        tokens = (mx.arange(16).reshape(4, 4) * 7 % 120 + 1).astype(mx.int32)
        monkeypatch.setattr(oq, "_load_calibration_data", lambda *a, **kw: tokens)

        def build(name, stream):
            out = tmp_path / name
            oq.quantize_oq_streaming(
                str(source),
                str(out),
                4,
                enhanced=True,
                stream_calibration=stream,
                imatrix_num_samples=4,
                imatrix_seq_length=4,
                imatrix_cache_path=str(tmp_path / f"{name}.npz"),
                sensitivity_map_override={0: 1, 1: 1},
            )
            weights = {}
            for f in sorted(out.glob("*.safetensors")):
                weights.update(mx.load(str(f)))
            return weights

        resident = build("resident", False)
        streamed = build("streamed", True)
        assert resident.keys() == streamed.keys()
        for key, want in resident.items():
            assert mx.array_equal(streamed[key], want), key

    def test_muse_glimmer_collection_matches_resident(self, tmp_path, monkeypatch):
        source = tmp_path / "source"
        config = _muse_glimmer_stream_source(source)
        tokens = (mx.arange(32).reshape(2, 16) * 7 % 120 + 1).astype(mx.int32)
        monkeypatch.setattr(oq, "_load_calibration_data", lambda *a, **kw: tokens)
        streamed, _ = oq._collect_imatrix_streaming(
            source,
            object(),
            json.loads(json.dumps(config)),
            num_samples=2,
            seq_length=16,
            calib_data=tokens,
        )
        resident, _ = oq._collect_imatrix(
            str(source), json.loads(json.dumps(config)), num_samples=2, seq_length=16
        )
        assert "language_model.model.layers.0.self_attn.gate_proj" in resident
        assert "language_model.model.layers.1.mlp.gate_proj" in resident
        assert "language_model.lm_head" in resident
        assert streamed.keys() == resident.keys()
        for key, entry in resident.items():
            np.testing.assert_array_equal(streamed[key].counts, entry.counts, key)
            np.testing.assert_array_equal(streamed[key].in_sum2, entry.in_sum2, key)

    def test_muse_glimmer_sensitivity_matches_resident(self, tmp_path, monkeypatch):
        source = tmp_path / "source"
        config = _muse_glimmer_stream_source(source, dtype=mx.float32)
        tokens = (mx.arange(32).reshape(2, 16) * 7 % 120 + 1).astype(mx.int32)
        _assert_streamed_sensitivity_matches(
            monkeypatch,
            source,
            config,
            tokens,
            lambda: oq._load_calibration_model(str(source), dict(config))[0],
        )

    def test_muse_glimmer_decoder_refinement_matches_resident(
        self, tmp_path, monkeypatch
    ):
        source = tmp_path / "source"
        _muse_glimmer_stream_source(source, hidden_size=128, intermediate_size=128)
        tokens = (mx.arange(32).reshape(2, 16) * 7 % 120 + 1).astype(mx.int32)
        monkeypatch.setattr(oq, "_load_calibration_data", lambda *a, **kw: tokens)
        budget = oq._calibration_memory_budget
        monkeypatch.setattr(
            oq,
            "_build_proxy_for_sensitivity",
            MagicMock(side_effect=AssertionError("proxy built")),
        )

        def build(name, *, auto_over_budget: bool):
            out = tmp_path / name
            monkeypatch.setattr(
                oq,
                "_calibration_memory_budget",
                lambda *a, **kw: {
                    **budget(*a, **kw),
                    "requires_proxy": auto_over_budget,
                },
            )
            oq.quantize_oq_streaming(
                str(source),
                str(out),
                4,
                enhanced=True,
                stream_calibration=None if auto_over_budget else False,
                imatrix_num_samples=2,
                imatrix_seq_length=16,
                imatrix_cache_path=str(tmp_path / f"{name}.npz"),
            )
            weights = {}
            for f in sorted(out.glob("*.safetensors")):
                weights.update(mx.load(str(f)))
            report = json.loads((out / "oq_imatrix_report.json").read_text())
            return weights, report

        resident, resident_report = build("resident", auto_over_budget=False)
        streamed, streamed_report = build("streamed", auto_over_budget=True)
        assert streamed_report["collection"]["load_kind"] == "streaming"
        assert streamed_report["sensitivity_source"] == "streaming"
        assert streamed_report["refine"]["status"] == "done"
        assert streamed_report["refine"]["skipped_layers"] == 0
        assert resident_report["refine"]["status"] == "done"
        assert resident_report["refine"]["skipped_layers"] == 0
        assert resident.keys() == streamed.keys()
        for key, want in resident.items():
            assert mx.array_equal(streamed[key], want), key

    def test_resident_refine_walk_releases_finished_layers(self, tmp_path, monkeypatch):
        monkeypatch.setitem(_QWEN3_5_STREAM_TEXT, "num_hidden_layers", 16)
        monkeypatch.setitem(_QWEN3_5_STREAM_TEXT, "hidden_size", 512)
        monkeypatch.setitem(_QWEN3_5_STREAM_TEXT, "intermediate_size", 512)
        source = tmp_path / "source"
        config = _qwen3_5_stream_source(source, "qwen3_5", vlm=False, mtp=False)
        tokens = (mx.arange(16).reshape(4, 4) * 7 % 120 + 1).astype(mx.int32)
        monkeypatch.setattr(oq, "_load_calibration_data", lambda *a, **kw: tokens)
        model, tokenizer = oq._load_calibration_model(str(source), config)
        layers = model.model.layers
        for first, second in zip(layers[::2], layers[1::2]):
            second.mlp = first.mlp
        layer_bytes = {
            id(w): w.nbytes
            for layer in layers
            for _, w in tree_flatten(layer.parameters())
        }
        monkeypatch.setattr(
            oq, "_load_calibration_model", lambda *a, **kw: (model, tokenizer)
        )
        stats = {"skipped_layers": 0}
        mx.synchronize()
        mx.clear_cache()
        base = mx.get_active_memory()
        mx.reset_peak_memory()
        oq._refine_oqe_resident(
            str(source),
            config,
            _OQRefineWriter(tmp_path, {}, {}),
            stats,
            trust_remote_code=False,
            progress=lambda *a: None,
        )
        assert stats["skipped_layers"] == 0
        assert mx.get_peak_memory() - base < sum(layer_bytes.values()) / 2

    @pytest.mark.parametrize("model_type", ["qwen3_5_moe", "qwen3_5"])
    def test_qwen3_5_vlm_mtp_rows_keep_their_positions(self, tmp_path, model_type):
        """Two identical rows give the MTP head twice one row's statistics."""
        import omlx.oq as oq

        source = tmp_path / "source"
        config = _qwen3_5_stream_source(source, model_type, vlm=True, mtp=True)
        mx.random.seed(3)
        hidden = mx.random.normal((1, 6, 32)).astype(mx.bfloat16)
        tokens = mx.array([[5, 9, 2, 7, 11, 4]], dtype=mx.int32)
        entries = []
        for rows in (1, 2):
            collector = OQImatrixCollector()
            oq._collect_streamed_qwen3_5_mtp(
                source,
                json.loads(json.dumps(config)),
                collector,
                mx.repeat(tokens, rows, axis=0),
                [mx.repeat(hidden, rows, axis=0)],
                [(0, rows)],
            )
            entries.append(collector.entries)
        one, two = entries
        assert "language_model.mtp.layers.0.self_attn.o_proj" in one
        assert one.keys() == two.keys()
        for key, entry in one.items():
            np.testing.assert_array_equal(two[key].counts, 2 * entry.counts, key)
            # Expert kernels may regroup the fp32 sums.
            np.testing.assert_allclose(
                two[key].in_sum2, 2 * entry.in_sum2, rtol=1e-6, err_msg=key
            )


_LING_FP8_TENSOR = re.compile(
    r"\.(attention\.(dense|[fgkvo]_proj|q_proj|q_[ab]_proj|kv_a_proj_with_mqa"
    r"|kv_b_proj)|mlp\.(experts\.\d+\.|shared_experts\.)?(gate|up|down)_proj)\.weight$"
)


def _ling_source(**overrides):
    config = _ling32_config()
    config["text_config"].update(num_experts=4, num_experts_per_tok=2, **overrides)
    return config, ling_vl.Model(ling_vl.ModelArgs.from_dict(config))


def _ling_released_weights(config, model):
    weights = {}
    for key, value in _ling_checkpoint_weights(model, config["text_config"]).items():
        if key.endswith("patch_embed.proj.weight"):
            value = value.transpose(0, 4, 1, 2, 3)
        weights[key.replace("linear_proj.layers.", "linear_proj.")] = value
    return weights


def _ling_write(path, config, weights, fp8=()):
    path.mkdir()
    file = path / "model.safetensors"
    mx.save_safetensors(str(file), weights)
    if fp8:
        raw = file.read_bytes()
        size = struct.unpack("<Q", raw[:8])[0]
        header = json.loads(raw[8 : 8 + size])
        for key in fp8:
            header[key]["dtype"] = "F8_E4M3"
        encoded = json.dumps(header).encode()
        encoded += b" " * (-len(encoded) % 8)
        file.write_bytes(struct.pack("<Q", len(encoded)) + encoded + raw[8 + size :])
    (path / "config.json").write_text(json.dumps(config))


def _ling_tokens(rows, length):
    rng = np.random.default_rng(7)
    return mx.array(rng.integers(0, 100, size=(rows, length)).astype(np.int32))


class _LingLayerRecorder:
    def __init__(self, layer, seen):
        self._layer, self._seen = layer, seen

    def __getattr__(self, name):
        return getattr(self._layer, name)

    def __call__(self, x, *args, **kwargs):
        out = self._layer(x, *args, **kwargs)
        self._seen.append((x, out))
        return out


@pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
class TestLingStreamedCalibration:
    def test_streamed_calibration_matches_resident(self, tmp_path, monkeypatch):
        set_mtp_active(True)
        try:
            config, model = _ling_source()
            rng = np.random.default_rng(5)
            norm = model.model.norm
            norm.weight = mx.array(rng.uniform(0.5, 2.0, norm.weight.shape), mx.float32)
            source = tmp_path / "ling32"
            _ling_write(source, config, _ling_released_weights(config, model))
            maybe_apply_pre_load_patches(str(source))
            set_mtp_active(True)
            resident_model, _ = mlx_lm_utils.load_model(source, strict=True)
        finally:
            set_mtp_active(False)
        tokens = _ling_tokens(4, 12)
        monkeypatch.setattr(oq, "_load_calibration_data", lambda *a, **kw: tokens)
        monkeypatch.setattr("mlx_lm.tokenizer_utils.load", lambda *a, **kw: object())
        resident, _ = oq._collect_imatrix_from_model(
            resident_model,
            object(),
            config,
            calib_dataset=oq._OQE_CALIB_DATASET,
            num_samples=2,
            seq_length=12,
        )
        streamed = oq._load_or_collect_imatrix(
            str(source),
            config,
            cache_path=str(tmp_path / "imatrix.npz"),
            reuse_cache=False,
            num_samples=2,
            seq_length=12,
            strict=True,
            trust_remote_code=False,
            stream_calibration=True,
        )

        assert streamed.metadata["collection"]["load_kind"] == "streaming"
        trunk = [name for name in resident if name.startswith("model.layers.")]
        assert {int(name.split(".")[2]) for name in trunk} == {0, 1, 2, 3}
        assert sorted(set(resident) - set(trunk)) == [
            "lm_head",
            "mtp.0.attention.dense",
            "mtp.0.attention.kv_a_proj_with_mqa",
            "mtp.0.attention.q_proj",
            "mtp.0.attention.unembed_out",
            "mtp.0.eh_proj",
            "mtp.0.mlp.gate.gate_proj",
            "mtp.0.mlp.switch_mlp.down_proj",
            "mtp.0.mlp.switch_mlp.gate_proj",
            "mtp.0.mlp.switch_mlp.up_proj",
        ]
        for part in (
            "attention.kv_a_proj_with_mqa",
            "attention.o_proj",
            "switch_mlp.up_proj",
        ):
            assert any(part in name for name in resident), part
        assert streamed.entries.keys() == resident.keys()
        for name, entry in resident.items():
            np.testing.assert_array_equal(streamed.entries[name].counts, entry.counts)
            np.testing.assert_allclose(
                streamed.entries[name].in_sum2, entry.in_sum2, rtol=1e-5
            )

    def test_streamed_blocks_match_served_prefill(self, tmp_path):
        config, model = _ling_source()
        source = tmp_path / "ling32"
        _ling_write(source, config, _ling_released_weights(config, model))
        maybe_apply_pre_load_patches(str(source))
        served, _ = mlx_lm_utils.load_model(source, strict=True)
        seen = []
        layers = served.model.layers
        for i, layer in enumerate(layers):
            layers[i] = _LingLayerRecorder(layer, seen)
        tokens = _ling_tokens(2, 9)
        served(tokens, cache=served.make_cache())
        assert len(seen) == 4

        kinds = set()
        for layer_idx, block, _ in oq._iter_streamed_layer_blocks(source, config):
            x, expected = seen[layer_idx]
            recurrent = oq._is_recurrent_layer(block)
            kinds.add(recurrent)
            mask = None if recurrent else mx.tril(mx.ones((9, 9), dtype=mx.bool_))
            out, _ = _forward_layer_result(block, x, mask, None, layer_idx=layer_idx)
            np.testing.assert_allclose(
                np.array(out), np.array(expected), rtol=1e-5, atol=1e-5
            )
        assert kinds == {True, False}

    def test_streamed_fp8_weights_equal_served_dequantization(
        self, tmp_path, monkeypatch
    ):
        config, model = _ling_source(
            hidden_size=256, intermediate_size=384, moe_intermediate_size=256
        )
        weights = _ling_released_weights(config, model)
        rng = np.random.default_rng(3)
        fp8 = []
        for key in list(weights):
            value = weights[key]
            if value.ndim != 2 or not _LING_FP8_TENSOR.search(key):
                continue
            if "kv_b_proj" not in key and value.shape[-1] % 64:
                continue
            rows, cols = (-(-d // 128) for d in value.shape)
            scale = rng.uniform(0.25, 4.0, size=(rows, cols)).astype(np.float32)
            weights[key] = mx.to_fp8(value.astype(mx.float32))
            weights[f"{key}_scale_inv"] = mx.array(scale)
            fp8.append(key)
        assert any("kv_b_proj" in k for k in fp8) and any(
            "experts.1." in k for k in fp8
        )
        config["quantization_config"] = {
            "quant_method": "fp8",
            "fmt": "e4m3",
            "weight_block_size": [128, 128],
        }
        source = tmp_path / "ling32"
        _ling_write(source, config, weights, fp8)

        dequantized = {}
        convert = ling_vl.bailing_hybrid.Model._dequantize_fp8_block

        def record(self, key, weight, scale):
            out = convert(self, key, weight, scale)
            dequantized[key] = out
            return out

        monkeypatch.setattr(
            ling_vl.bailing_hybrid.Model, "_dequantize_fp8_block", record
        )
        maybe_apply_pre_load_patches(str(source))
        served, _ = mlx_lm_utils.load_model(source, strict=True)
        served_params = dict(tree_flatten(served.parameters()))
        monkeypatch.setattr(
            ling_vl.bailing_hybrid.Model, "_dequantize_fp8_block", convert
        )

        compared = 0
        for layer_idx, block, _ in oq._iter_streamed_layer_blocks(source, config):
            prefix = f"model.layers.{layer_idx}."
            for name, value in tree_flatten(block.parameters()):
                key = prefix + name
                if key in dequantized:
                    expected = dequantized[key]
                elif ".attention.embed_q." in key or ".attention.unembed_out." in key:
                    expected = served_params[key]
                else:
                    continue
                assert value.dtype == expected.dtype == mx.bfloat16, key
                assert mx.array_equal(value, expected).item(), key
                compared += 1
        split = sum(".kv_b_proj." in k for k in dequantized)
        assert split and any(".switch_mlp." in k for k in dequantized)
        assert compared == len(dequantized) + split

    def test_fp8_ling_vl_calibrates_streamed_unless_routed_experts_are_mxfp4(self):
        model_type = "bailing_moe_v3_vl"
        fp8 = {
            "model_type": model_type,
            "quantization_config": {
                "quant_method": "fp8",
                "fmt": "e4m3",
                "weight_block_size": [128, 128],
            },
        }
        mixed = {
            **fp8,
            "quantization_config": {
                **fp8["quantization_config"],
                "routed_experts_quant_method": "mxfp4",
            },
        }

        def resolve(config, requested=None):
            return oq._resolve_stream_calibration(
                requested,
                model_exceeds_ram=True,
                model_type=model_type,
                block_fp8=oq._block_fp8_source(config),
                mxfp4_routed=oq._ling_mxfp4_routed_source(config),
            )

        assert resolve(fp8)
        assert not resolve(mixed)
        with pytest.raises(ValueError, match="MXFP4 routed experts"):
            resolve(mixed, requested=True)

    def test_streamed_oq2e_build_keeps_vision_and_mtp(self, tmp_path, monkeypatch):
        config = _ling32_config()
        source = tmp_path / "ling32"
        tokens = _ling_tokens(4, 16)
        monkeypatch.setattr(oq, "_load_calibration_data", lambda *a, **kw: tokens)
        monkeypatch.setattr("mlx_lm.tokenizer_utils.load", lambda *a, **kw: object())
        monkeypatch.setattr(oq, "load_mlx_lm_tokenizer", lambda *a, **kw: object())
        streamed = []
        walk = oq._iter_streamed_layer_blocks
        monkeypatch.setattr(
            oq,
            "_iter_streamed_layer_blocks",
            lambda *a, **kw: (streamed.append(1), walk(*a, **kw))[1],
        )
        output = tmp_path / "oQ2e"

        set_mtp_active(True)
        try:
            _ling32_write_fp8_checkpoint(
                source, ling_vl.Model(ling_vl.ModelArgs.from_dict(config)), config
            )
            quantize_oq_streaming(
                str(source),
                str(output),
                2,
                enhanced=True,
                preserve_mtp=True,
                imatrix_num_samples=2,
                imatrix_seq_length=16,
                sensitivity_map_override={0: 1.0, 1: 1.0},
            )
            maybe_apply_pre_load_patches(str(output))
            set_mtp_active(True)
            model, _ = mlx_lm_utils.load_model(output, strict=True)
        finally:
            set_mtp_active(False)

        assert len(streamed) >= 2
        assert type(model.linear_proj.layers[0]).__name__ == "Linear"
        assert type(model.mtp[0].eh_proj).__name__ == "Linear"
        assert (
            type(model.model.layers[1].attention.q_proj).__name__ == "QuantizedLinear"
        )


# Tiny Inkling 2 source in the original layout. Layers 0-3 hold NVFP4 experts and
# layers 4-5 MXFP8 ones; layer 5 is the only full-attention layer.
_INK2_LAYERS = 6
_INK2_NVFP4_LAYERS = 4
_INK2_DIMS = {"hidden": 64, "experts": 8, "inter": 64, "vocab": 128}
# Layers 2 and 3 run three times. The core must sit on block boundaries, so
# the looped source closes an attention-residual block every two layers.
_INK2_LOOP = {"core_start": 2, "core_end": 4, "num_passes": 3, "gate_rank": 4}
_INK2_ATTN = {"heads": 4, "kv": 2, "head_dim": 16, "d_rel": 4, "window": 8, "k": 4}
_INK2_VISION = {
    "hidden_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "native_patch_size": 4,
    "adapter_merge_size": 2,
    "posemb_grid_size": 4,
    "projection_hidden_dim": 64,
    "mlp_ratio": 2.0,
}


def _inkling2_source(path, *, seed=0, looped=False, dims=_INK2_DIMS):
    path.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    h, e, inter, vocab = (dims[k] for k in ("hidden", "experts", "inter", "vocab"))
    heads, kv, hd, d_rel, window, k = (
        _INK2_ATTN[n] for n in ("heads", "kv", "head_dim", "d_rel", "window", "k")
    )
    dq, dkv, dr = heads * hd, kv * hd, heads * d_rel
    full = _INK2_LAYERS - 1

    def bf16(*shape, scale=0.05):
        a = (rng.standard_normal(shape) * scale).astype(np.float32)
        return (a.view(np.uint32) >> 16).astype(np.uint16).tobytes(), shape, "BF16"

    def f32(*shape):
        a = (rng.standard_normal(shape) * 0.05).astype(np.float32)
        return a.tobytes(), shape, "F32"

    def raw(a, dtype):
        return np.ascontiguousarray(a).tobytes(), a.shape, dtype

    t = {}
    root = "model.llm."
    t[root + "embed.weight"] = bf16(vocab, h)
    t[root + "embed_norm.weight"] = bf16(h, scale=1.0)
    t[root + "norm.weight"] = bf16(h, scale=1.0)
    t[root + "unembed.weight"] = bf16(vocab, h)
    for i in range(_INK2_LAYERS - 1):
        t[root + f"attn_res.attn_queries.{i}"] = f32(
            *((3, h) if i + 1 == full else (h,))
        )
    for i in range(_INK2_LAYERS):
        t[root + f"attn_res.mlp_queries.{i}"] = f32(h)
    t[root + "attn_res.output_query"] = f32(h)
    for i in range(_INK2_LAYERS):
        q = root + f"layers.{i}."
        t[q + "attn.wq_du.weight"] = bf16(dq, h)
        t[q + "attn.wk_dv.weight"] = bf16(dkv, h)
        t[q + "attn.wv_dv.weight"] = bf16(dkv, h)
        t[q + "attn.wr_du.weight"] = bf16(dr, h)
        t[q + "attn.gate_attn.weight"] = bf16(dq, h)
        t[q + "attn.attn_sink_proj.weight"] = bf16(heads, h)
        if i == full:
            for n in "kv":
                t[q + f"attn.{n}_sconv.weight_proj"] = bf16(kv * k, h)
                t[q + f"attn.{n}_sconv.static_w"] = bf16(k, dkv)
            for n in "qkv":
                t[q + f"{n}_input_norm.weight"] = bf16(h, scale=1.0)
        else:
            t[q + "attn.k_sconv.weight"] = bf16(dkv, 1, k)
            t[q + "attn.v_sconv.weight"] = bf16(dkv, 1, k)
            t[q + "attn_norm.weight"] = bf16(h, scale=1.0)
        t[q + "attn.wo_ud.weight"] = bf16(h, dq)
        t[q + "attn.q_l2_clip.scale"] = bf16(heads, hd, scale=1.0)
        t[q + "attn.rel_l2_clip.scale"] = bf16(heads, d_rel, scale=1.0)
        t[q + "attn.rel_logits_proj.proj"] = bf16(d_rel, window)
        t[q + "attn_sconv.weight"] = bf16(h, 1, k)
        t[q + "mlp_sconv.weight"] = bf16(h, 1, k)
        t[q + "mlp_norm.weight"] = bf16(h, scale=1.0)
        t[q + "mlp.gate.weight"] = bf16(e, h)
        t[q + "mlp.gate.bias"] = f32(e)
        if looped and _INK2_LOOP["core_start"] <= i < _INK2_LOOP["core_end"]:
            rank = _INK2_LOOP["gate_rank"]
            for m in ("attn", "k", "v", "mlp"):
                t[q + f"controllers.{m}.down_weight"] = bf16(rank, 2 * h)
                t[q + f"controllers.{m}.gain_weight"] = bf16(h, rank)
                t[q + f"controllers.{m}.forget_weight"] = bf16(h, rank)
        for proj, (rows, cols) in (("w13", (2 * inter, h)), ("w2", (h, inter))):
            ex = q + f"mlp.experts.{proj}_weight"
            if i < _INK2_NVFP4_LAYERS:
                packed = rng.integers(0, 256, (e, rows, cols // 2), dtype=np.uint8)
                scale = rng.integers(0x30, 0x41, (e, rows, cols // 16), dtype=np.uint8)
                t[ex] = raw(packed, "U8")
                t[ex + "_scale"] = raw(scale, "F8_E4M3")
                t[ex + "_amax"] = raw(rng.uniform(20, 40, e).astype(np.float32), "F32")
                denom = np.array([2688.0], np.float32)
                t[ex + "_outer_scale_denominator"] = raw(denom, "F32")
            else:
                body = rng.integers(0, 0x7F, (e, rows, cols), dtype=np.uint8)
                body |= rng.integers(0, 2, (e, rows, cols), dtype=np.uint8) << 7
                scale = rng.integers(118, 121, (e, rows, cols // 32), dtype=np.uint8)
                t[ex] = raw(body, "F8_E4M3")
                t[ex + "_scale"] = raw(scale, "U8")
    if looped:
        core = _INK2_LOOP["core_end"] - _INK2_LOOP["core_start"]
        t[root + "middle_cycle_cross_pass_queries"] = f32(2 * core, h)
        t[root + "middle_cycle_cross_pass_kv_queries"] = f32(2 * core, h)
    tower = VisionTower(VisionArgs.from_dict(_INK2_VISION), h)
    for name, value in tree_flatten(tower.parameters()):
        t["model.visual." + name] = bf16(*value.shape)
    _write_safetensors(str(path / "model.safetensors"), t)
    config = {
        "model_type": "inkling2",
        "eos_token_id": 3,
        "text_config": {
            "hidden_size": h,
            "num_hidden_layers": _INK2_LAYERS,
            "vocab_size": vocab,
            "unpadded_vocab_size": vocab - 8,
            "num_attention_heads": heads,
            "num_key_value_heads": kv,
            "head_dim": hd,
            "swa_num_attention_heads": heads,
            "swa_num_key_value_heads": kv,
            "swa_head_dim": hd,
            "d_rel": d_rel,
            "rel_extent": window,
            "sliding_window_size": window,
            "local_layer_ids": list(range(_INK2_LAYERS - 1)),
            "sconv_kernel_size": k,
            "n_routed_experts": e,
            "num_experts_per_tok": 2,
            "intermediate_size": inter,
        },
        "vision_config": _INK2_VISION,
        "mtp_config": {"num_hidden_layers": 1},
    }
    if looped:
        config["model_type"] = "inkling2_loop"
        config["text_config"]["n_layers_per_attn_res_block"] = 2
        config["text_config"]["loop_config"] = dict(_INK2_LOOP)
    (path / "config.json").write_text(json.dumps(config))
    (path / "mtp.safetensors").write_bytes(b"draft")
    (path / "tiktoken").mkdir()
    (path / "tiktoken" / "tokenizer.model").write_bytes(b"table")
    for name in ("tokenizer.json", "chat_template.jinja", "processor_config.json"):
        (path / name).write_text("{}")
    (path / "hf_quant_config.json").write_text('{"quant_method": "inkling2"}')


@pytest.fixture(scope="module")
def inkling2_source(tmp_path_factory):
    source = tmp_path_factory.mktemp("inkling2") / "source"
    _inkling2_source(source)
    return source


@pytest.fixture(scope="module")
def inkling2_loop_source(tmp_path_factory):
    source = tmp_path_factory.mktemp("inkling2_loop") / "source"
    _inkling2_source(source, looped=True)
    return source


@pytest.fixture(scope="module")
def inkling2_loop_trellis_source(tmp_path_factory):
    source = tmp_path_factory.mktemp("inkling2_loop_trellis") / "source"
    dims = {**_INK2_DIMS, "hidden": 128, "inter": 128, "experts": 16}
    _inkling2_source(source, looped=True, dims=dims)
    return source


def _inkling2_model(path):
    from mlx_lm.utils import load_model
    from omlx.patches.inkling2 import apply_inkling2_patch

    apply_inkling2_patch()
    return load_model(Path(path), lazy=True)[0]


def _calibrate_inkling2_with(monkeypatch):
    tokens = mx.array(np.random.default_rng(1).integers(1, 120, (3, 24)), mx.int32)
    monkeypatch.setattr(oq, "_load_calibration_data", lambda *a, **kw: tokens)
    monkeypatch.setattr(
        model_loading,
        "lm_load_compat",
        lambda path, **kw: (_inkling2_model(path), object()),
    )
    monkeypatch.setattr(
        model_loading, "maybe_apply_pre_load_patches", lambda *a, **kw: None
    )
    return tokens


def _quantize_inkling2(source, output, level, **kwargs):
    import omlx.oq as oq

    kwargs.setdefault("sensitivity_map_override", {i: 1.0 for i in range(_INK2_LAYERS)})
    oq.quantize_oq_streaming(str(source), str(output), level, **kwargs)
    return json.loads((output / "config.json").read_text()), mx.load(
        str(output / "model.safetensors")
    )


@pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
class TestInkling2OQ:
    NVFP4 = {"bits": 4, "group_size": 16, "mode": "nvfp4"}
    MXFP8 = {"bits": 8, "group_size": 32, "mode": "mxfp8"}

    @pytest.mark.parametrize(
        "looped,text_only", [(False, True), (False, False), (True, False)]
    )
    def test_sanitizer_matches_runtime_loader(self, request, looped, text_only):
        from omlx.patches.inkling2.loader import sanitize_weights
        from omlx.patches.inkling2.model import ModelArgs

        name = "inkling2_loop_source" if looped else "inkling2_source"
        inkling2_source = request.getfixturevalue(name)
        config = json.loads((inkling2_source / "config.json").read_text())
        files = _source_weight_files(inkling2_source)
        idx = _LazyTensorIndex(files, config=config)
        sanitize = _build_model_sanitizer(config, text_only=text_only)
        plan = _DiscoveredPlan(_discover_sanitize_plan(sanitize, idx), idx)
        assert any(key.startswith("vision_tower.") for key in plan.keys()) == (
            not text_only
        )
        # The runtime's loader maps the raw tensors; oQ replays the same mapping.
        source = _LazyTensorIndex(files)
        raw = {key: source[key] for key in source.keys()}
        model = MagicMock()
        model.args = ModelArgs.from_dict(config)
        model.vision_tower = None if text_only else object()
        loaded, _ = sanitize_weights(model, raw)
        expected = {
            key: value for key, value in loaded.items() if ".mlp.experts." not in key
        }
        assert {k for k in plan.keys() if ".mlp.experts." not in k} == expected.keys()
        for key, value in expected.items():
            got = plan.pop(key)
            assert got.shape == value.shape and got.dtype == value.dtype, key
            assert mx.array_equal(got, value).item(), key
        # Experts keep their carriers and the tensor scales the loader derives.
        for key in (k for k in loaded if k.endswith(".global_scale")):
            assert mx.array_equal(plan.pop(key), loaded[key]).item(), key
        for layer in range(_INK2_LAYERS):
            for proj in ("w13", "w2"):
                key = f"model.layers.{layer}.mlp.experts.{proj}.weight"
                weight, scales = plan.pop_packed(key)
                base = key[: -len("weight")]
                assert mx.array_equal(weight, loaded[base + "weight"]).item()
                assert mx.array_equal(scales, loaded[base + "scales"]).item()

    def test_release_modelopt_config_loads_as_before(
        self, inkling2_source, tmp_path, monkeypatch
    ):
        # The releases declare their native experts as ModelOpt NVFP4.
        release = tmp_path / "release"
        _inkling2_source(release)
        config = json.loads((release / "config.json").read_text())
        config["quantization_config"] = {
            "quant_method": "modelopt",
            "quant_algo": "NVFP4",
        }
        (release / "config.json").write_text(json.dumps(config))
        assert validate_quantizable(config)

        monkeypatch.setattr(model_loading, "_MLX_LM_LOAD_CONFIG_PATCHED", False)
        monkeypatch.setattr(mlx_lm_utils, "load_config", mlx_lm_utils.load_config)
        model_loading._patch_mlx_lm_load_config()
        expected = tree_flatten(_inkling2_model(inkling2_source).parameters())
        loaded = dict(tree_flatten(_inkling2_model(release).parameters()))
        assert loaded.keys() == dict(expected).keys()
        for key, value in expected:
            assert mx.array_equal(loaded[key], value, equal_nan=True).item(), key

    def test_oq4_passes_native_experts_through(self, inkling2_source, tmp_path):
        output = tmp_path / "oq4"
        config, tensors = _quantize_inkling2(inkling2_source, output, 4)
        quant = config["quantization"]
        for layer in range(_INK2_NVFP4_LAYERS):
            for proj in ("w13", "w2"):
                assert quant[f"model.layers.{layer}.mlp.experts.{proj}"] == self.NVFP4
        # MXFP8 layers requantize at the level's bits, the default entry.
        assert not any(
            f"layers.{i}.mlp.experts" in key for i in (4, 5) for key in quant
        )
        assert (quant["bits"], quant["mode"]) == (4, "affine")
        assert quant["model.embed"]["bits"] == 8
        assert "vision_config" in config and "mtp_config" in config
        assert sorted(p.name for p in output.iterdir()) == [
            "chat_template.jinja",
            "config.json",
            "model.safetensors",
            "mtp.safetensors",
            "processor_config.json",
            "tokenizer.json",
        ]
        assert (output / "mtp.safetensors").read_bytes() == b"draft"

        idx = _LazyTensorIndex(_source_weight_files(inkling2_source))
        root = "model.llm.layers.0.mlp.experts.w13_weight"
        pre = "model.layers.0.mlp.experts.w13."
        assert mx.array_equal(
            tensors[pre + "weight"], idx.load_source(root).view(mx.uint32)
        ).item()
        assert mx.array_equal(
            tensors[pre + "scales"], idx.load_source(root + "_scale")
        ).item()
        assert mx.array_equal(
            tensors[pre + "global_scale"], idx.load_source(root + "_amax")
        ).item()
        assert not any(k.startswith(("model.llm.", "model.visual")) for k in tensors)
        assert "model.layers.4.mlp.experts.w13.global_scale" not in tensors
        assert tensors["model.layers.4.mlp.experts.w13.biases"].dtype == mx.bfloat16
        # FP32 stays FP32; conv weights, norms and scales keep the source dtype.
        for key in (
            "model.layers.1.mlp.router_weight",
            "model.layers.1.mlp.router_bias",
            "model.layers.5.attn_input.query",
            "model.layers.2.mlp_input.query",
            "model.final_input.query",
        ):
            assert tensors[key].dtype == mx.float32, key
        assert tensors["model.layers.5.attn_input.query"].shape == (3, 64)
        for key in ("model.layers.0.attn.k_conv", "model.layers.5.attn.k_static"):
            assert tensors[key].dtype == mx.bfloat16, key
        assert tensors["model.layers.0.attn.in_proj.weight"].dtype == mx.uint32
        assert "model.layers.5.attn.k_proj.scales" in tensors

    def test_oq8_passes_both_formats_through(self, inkling2_source, tmp_path):
        config, tensors = _quantize_inkling2(inkling2_source, tmp_path / "oq8", 8)
        quant = config["quantization"]
        assert quant["model.layers.0.mlp.experts.w2"] == self.NVFP4
        assert quant["model.layers.5.mlp.experts.w13"] == self.MXFP8
        idx = _LazyTensorIndex(_source_weight_files(inkling2_source))
        source = "model.llm.layers.5.mlp.experts.w13_weight"
        assert mx.array_equal(
            tensors["model.layers.5.mlp.experts.w13.weight"],
            idx.load_source(source).view(mx.uint32),
        ).item()
        assert "model.layers.5.mlp.experts.w13.biases" not in tensors

    def test_oq35_mixes_carriers_and_folds_the_tensor_scale(
        self, inkling2_source, tmp_path
    ):
        config, tensors = _quantize_inkling2(inkling2_source, tmp_path / "oq35", 3.5)
        quant = config["quantization"]
        # Down projections pass through at 4 bits, gate/up requantize to 3.
        assert quant["model.layers.1.mlp.experts.w2"] == self.NVFP4
        assert "model.layers.1.mlp.experts.w13" not in quant
        assert "model.layers.1.mlp.experts.w2.global_scale" in tensors
        assert "model.layers.1.mlp.experts.w13.global_scale" not in tensors
        assert quant["model.layers.4.mlp.experts.w2"]["mode"] == "affine"

        idx = _LazyTensorIndex(_source_weight_files(inkling2_source))
        base = "model.llm.layers.1.mlp.experts.w13_weight"
        real = (
            mx.dequantize(
                idx.load_source(base).view(mx.uint32),
                idx.load_source(base + "_scale"),
                None,
                group_size=16,
                bits=4,
                mode="nvfp4",
                dtype=mx.float32,
            )
            * (idx.load_source(base + "_amax") / 2688.0)[:, None, None]
        )
        pre = "model.layers.1.mlp.experts.w13."
        got = mx.dequantize(
            tensors[pre + "weight"],
            tensors[pre + "scales"],
            tensors[pre + "biases"],
            group_size=64,
            bits=3,
            mode="affine",
            dtype=mx.float32,
        )
        # Without the tensor scale the weights would be off by about 2688 / amax.
        assert (mx.linalg.norm(got - real) / mx.linalg.norm(real)).item() < 0.5

    @pytest.mark.parametrize("looped", [False, True], ids=["plain", "looped"])
    def test_layer_walk_reproduces_the_forward(self, request, looped):
        from omlx.patches.inkling2 import oq_layout

        name = "inkling2_loop_source" if looped else "inkling2_source"
        model = _inkling2_model(request.getfixturevalue(name))
        tokens = mx.arange(1, 25)[None]
        embed_fn, layers = _find_model_layers(model)
        inputs = embed_fn(tokens)
        inputs, masks, state = _prepare_layer_inputs(model, layers, tokens, inputs)
        for i, block in enumerate(layers):
            inputs, aux = _forward_layer_result(block, inputs, masks[i], state, i)
            _commit_layer_forward_aux(state, i, aux)
        if looped:
            # Layers 2 and 3 run once per pass, and every pass after the first
            # restarts from the blocks of layers 0 and 1.
            assert len(layers) == _INK2_LAYERS + 2 * 2
            assert len(state["blocks"]) == 3
        else:
            # Layer 0 completes the first block; the last closes at the end.
            assert len(state["blocks"]) == 1
        logits = model.logits_from_hidden(
            oq_layout.head_input(model, inputs, state["blocks"])
        )
        expected = model(tokens)
        assert mx.allclose(
            logits[..., :120], expected[..., :120], rtol=1e-4, atol=1e-4
        ).item()

    def test_looped_sensitivity_is_per_layer(self, inkling2_loop_source, monkeypatch):
        tokens = mx.array(np.random.default_rng(1).integers(1, 120, (2, 24)), mx.int32)
        monkeypatch.setattr("omlx.oq._load_calibration_data", lambda *a, **kw: tokens)
        model = _inkling2_model(inkling2_loop_source)
        config = json.loads((inkling2_loop_source / "config.json").read_text())
        globals_before = (mx.take, mx.gather_qmm, mx.array.__getitem__)
        sensitivity = _measure_sensitivity_from_model(model, None, config, 4)
        assert sorted(sensitivity) == list(range(_INK2_LAYERS))
        assert (mx.take, mx.gather_qmm, mx.array.__getitem__) == globals_before
        assert not model.training

    def test_looped_oqe_output_keeps_the_loop(
        self, inkling2_loop_source, tmp_path, monkeypatch
    ):
        tokens = mx.array(np.random.default_rng(1).integers(1, 120, (3, 24)), mx.int32)
        monkeypatch.setattr("omlx.oq._load_calibration_data", lambda *a, **kw: tokens)
        monkeypatch.setattr(
            "omlx.utils.model_loading.lm_load_compat",
            lambda path, **kw: (_inkling2_model(path), object()),
        )
        monkeypatch.setattr(
            "omlx.utils.model_loading.maybe_apply_pre_load_patches",
            lambda *a, **kw: None,
        )
        output = tmp_path / "oqe4"
        config, tensors = _quantize_inkling2(
            inkling2_loop_source,
            output,
            4,
            enhanced=True,
            imatrix_cache_path=str(tmp_path / "imatrix.npz"),
            imatrix_num_samples=3,
            imatrix_seq_length=24,
        )
        report = json.loads((output / "oq_imatrix_report.json").read_text())
        assert not report["missing"] and not report["mismatched"]
        assert config["model_type"] == "inkling2_loop"
        assert config["text_config"]["loop_config"] == _INK2_LOOP
        assert (output / "mtp.safetensors").read_bytes() == b"draft"
        # The loop controllers and queries keep the runtime loader's FP32 values.
        source = dict(tree_flatten(_inkling2_model(inkling2_loop_source).parameters()))
        for i in range(_INK2_LOOP["core_start"], _INK2_LOOP["core_end"]):
            for name in ("loop_down", "loop_gain_forget", "loop_message.query"):
                key = f"model.layers.{i}.{name}"
                assert tensors[key].dtype == mx.float32, key
                assert mx.array_equal(tensors[key], source[key]).item(), key
        logits = _inkling2_model(output)(mx.arange(1, 21)[None])[..., :120]
        assert mx.isfinite(logits).all().item()

    def test_looped_oqh_grams_cover_every_pass(self, inkling2_loop_source, monkeypatch):
        tokens = _calibrate_inkling2_with(monkeypatch)
        experts = _INK2_DIMS["experts"]
        grams, done = {}, []

        class Writer:
            def process(self, collector, modules, stats):
                for name in modules:
                    if name.endswith(".mlp.experts.w13"):
                        grams[name] = collector.switch_gram(name, 0, experts)

            def layer_done(self, layer_idx):
                done.append(layer_idx)

        config = json.loads((inkling2_loop_source / "config.json").read_text())
        passthrough = "model.layers.2.mlp.experts.w13"
        config["_oq_imatrix_capture_skip"] = frozenset({passthrough})
        oq._refine_oqe_resident(
            str(inkling2_loop_source),
            config,
            Writer(),
            {"skipped_layers": 0},
            trust_remote_code=False,
            progress=lambda *a: None,
        )
        assert done == list(range(_INK2_LAYERS))
        assert passthrough not in grams and len(grams) == _INK2_LAYERS - 1
        model = _inkling2_model(inkling2_loop_source)
        forward = _OQGramCollector()
        forward.install(model)
        forward.begin_forward()
        mx.eval(model(tokens))
        for name, gram in grams.items():
            expected = forward.switch_gram(name, 0, experts)
            assert mx.allclose(gram, expected, rtol=1e-3, atol=1e-3).item(), name

    @pytest.mark.skipif(not fast.has_native(), reason="oQh kernels not built")
    @pytest.mark.parametrize("level", [3, 4])
    def test_looped_oqh_output_runs_on_trellis_experts(
        self, inkling2_loop_trellis_source, tmp_path, monkeypatch, level
    ):
        _calibrate_inkling2_with(monkeypatch)
        output = tmp_path / f"oq{level}h"
        oq.quantize_oq_streaming(
            str(inkling2_loop_trellis_source),
            str(output),
            level,
            enhanced=True,
            hadamard=True,
            imatrix_cache_path=str(tmp_path / "imatrix.npz"),
            imatrix_num_samples=3,
            imatrix_seq_length=24,
            sensitivity_map_override={i: 1.0 for i in range(_INK2_LAYERS)},
        )
        config = json.loads((output / "config.json").read_text())
        first = _INK2_NVFP4_LAYERS if level == 4 else 0
        assert set(config["omlx_oqh"]["tensors"]) == {
            f"model.layers.{i}.mlp.experts.{proj}"
            for i in range(first, _INK2_LAYERS)
            for proj in ("gate_up_proj", "down_proj")
        }
        oqh_loading.install_load_hook()
        source = _inkling2_model(inkling2_loop_trellis_source)
        built = _inkling2_model(output)
        assert moe_offload_compatibility(output) == (True, "")
        streamed = _inkling2_model(output)
        assert apply_moe_expert_offload(streamed, output, 0.5) == _INK2_LAYERS
        ids = ((mx.arange(33) * 3 + 5) % 33)[None, :]
        assert mx.array_equal(streamed(ids), built(ids)).item()
        x = mx.random.normal((40, 128), key=mx.random.key(0)).astype(mx.bfloat16)
        for want, got in zip(source.model.layers[first:], built.model.layers[first:]):
            assert isinstance(got.mlp.experts, TrellisExperts)
            ref = want.mlp(x)
            err = mx.linalg.norm(got.mlp(x) - ref) / mx.linalg.norm(ref)
            assert err.item() < 0.5

    def test_oqe_weights_requantized_experts_and_skips_passthrough(
        self, inkling2_source, tmp_path, monkeypatch
    ):
        import omlx.oq as oq
        import omlx.utils.model_loading as model_loading

        tokens = mx.array(np.random.default_rng(1).integers(1, 120, (3, 24)), mx.int32)
        monkeypatch.setattr(oq, "_load_calibration_data", lambda *a, **kw: tokens)
        monkeypatch.setattr(
            model_loading,
            "lm_load_compat",
            lambda path, **kw: (_inkling2_model(path), object()),
        )
        monkeypatch.setattr(
            model_loading, "maybe_apply_pre_load_patches", lambda *a, **kw: None
        )
        output = tmp_path / "oqe4"
        cache = tmp_path / "imatrix.npz"
        _quantize_inkling2(
            inkling2_source,
            output,
            4,
            enhanced=True,
            imatrix_cache_path=str(cache),
            imatrix_num_samples=3,
            imatrix_seq_length=24,
        )
        report = json.loads((output / "oq_imatrix_report.json").read_text())
        assert not report["missing"] and not report["mismatched"]
        applied = set(report["applied"])
        assert {"lm_head", "model.layers.4.mlp.experts.w13"} <= applied
        assert "model.layers.5.mlp.experts.w2" in applied
        # NVFP4 experts pass through, so nothing was captured for them.
        assert not any(
            f"layers.{i}.mlp.experts" in name for i in range(4) for name in applied
        )
        skipped = json.loads(Path(str(cache) + ".json").read_text())["capture_skip"]
        assert "model.layers.3.mlp.experts.w2" in skipped
        assert "model.layers.4.mlp.experts.w2" not in skipped

    def test_converted_checkpoint_loads_and_runs(self, inkling2_source, tmp_path):
        from omlx.patches.inkling2.model import ExpertProj

        if not hasattr(ExpertProj, "to_quantized"):
            # mlx-lm hands every per-module quantization entry to nn.quantize,
            # which rejects a module without to_quantized.
            pytest.xfail(
                "ExpertProj needs a to_quantized hook for converted checkpoints"
            )
        tokens = mx.arange(1, 21)[None]
        # Two images of 2 x 2 and 1 x 3 image tokens, 8 px blocks each.
        pixels = mx.random.uniform(-1, 1, (7, 8, 8, 3), key=mx.random.key(0))
        grid = [[1, 2, 2], [1, 1, 3]]
        source = _inkling2_model(inkling2_source)
        reference = source(tokens)[..., :120]
        features = source.encode_image(pixels, grid)
        for level in (4, 8):
            output = tmp_path / f"load{level}"
            _, weights = _quantize_inkling2(inkling2_source, output, level)
            # oQ keeps the vision tower unquantized.
            assert not any(
                k.startswith("vision_tower.") and k.endswith(".scales") for k in weights
            )
            model = _inkling2_model(output)
            logits = model(tokens)[..., :120]
            assert logits.shape == reference.shape
            assert mx.isfinite(logits).all().item()
            assert mx.array_equal(model.encode_image(pixels, grid), features).item()


@pytest.fixture
def patched_load_config(monkeypatch):
    monkeypatch.setattr(model_loading, "_MLX_LM_LOAD_CONFIG_PATCHED", False)
    monkeypatch.setattr(mlx_lm_utils, "load_config", mlx_lm_utils.load_config)
    model_loading._patch_mlx_lm_load_config()


def _store_affine(tensors, quant, path, weight, group_size, bits):
    q, scales, biases = mx.quantize(weight, group_size=group_size, bits=bits)
    tensors.update(
        {f"{path}.weight": q, f"{path}.scales": scales, f"{path}.biases": biases}
    )
    quant[path] = {"group_size": group_size, "bits": bits, "mode": "affine"}


# mlx-vlm: inkling2 imports models.inkling, which the Inkling compat patch shadows.
_MLX_VLM_INKLING2_SANITIZE = """
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
from mlx_vlm.models.inkling2.inkling2 import Model

source = Path(sys.argv[1])
text = json.loads((source / "config.json").read_text())["text_config"]
owner = SimpleNamespace(config=SimpleNamespace(text_config=SimpleNamespace(**text)))
weights = Model.sanitize(owner, mx.load(str(source / "model.safetensors")))
mx.save_safetensors(sys.argv[2], weights)
"""


def _mlx_vlm_inkling2(source, dest, *, attention_bits=None, expert_bits=()):
    if importlib.util.find_spec("mlx_vlm.models.inkling2") is None:
        pytest.skip("mlx-vlm has no inkling2 model")
    sanitized = source.parent / "mlx_vlm.safetensors"
    if not sanitized.exists():
        script = [sys.executable, "-c", _MLX_VLM_INKLING2_SANITIZE]
        subprocess.run([*script, str(source), str(sanitized)], check=True)
    shutil.copytree(source, dest, ignore=shutil.ignore_patterns("model.safetensors"))
    config = json.loads((source / "config.json").read_text())
    text = config["text_config"]
    tensors = mx.load(str(sanitized))
    quant = dict(TestInkling2OQ.NVFP4)
    for key in [k for k in tensors if ".switch_mlp." in k and k.endswith(".weight")]:
        path = key.removesuffix(".weight")
        nvfp4 = f"{path}.weight_scale_2" in tensors
        quant[path] = TestInkling2OQ.NVFP4 if nvfp4 else TestInkling2OQ.MXFP8
    for layer in range(_INK2_LAYERS):
        base = f"language_model.model.layers.{layer}."
        for name in ("q", "k", "v", "r", "gate", "o") if attention_bits else ():
            path = f"{base}self_attn.{name}_proj"
            weight = tensors.pop(f"{path}.weight")
            _store_affine(tensors, quant, path, weight, 64, attention_bits)
        for name, bits in expert_bits:
            path = f"{base}mlp.switch_mlp.{name}_proj"
            for suffix in ("scales", "weight_scale_2"):
                tensors.pop(f"{path}.{suffix}", None)
            in_dims = text["intermediate_size" if name == "down" else "hidden_size"]
            shape = tensors.pop(f"{path}.weight").shape[:-1] + (in_dims,)
            weight = mx.random.normal(shape, key=mx.random.key(layer)) * 0.05
            _store_affine(tensors, quant, path, weight.astype(mx.bfloat16), 32, bits)
    config["quantization"] = config["quantization_config"] = quant
    (dest / "config.json").write_text(json.dumps(config))
    mx.save_safetensors(str(dest / "model.safetensors"), tensors, {"format": "mlx"})
    return dest


@pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
@pytest.mark.parametrize("looped", [False, True], ids=["plain", "looped"])
def test_inkling2_mlx_vlm_layout_loads_like_published_layout(
    request, tmp_path, looped, patched_load_config
):
    source = request.getfixturevalue(
        "inkling2_loop_source" if looped else "inkling2_source"
    )
    vlm = _mlx_vlm_inkling2(source, tmp_path / "mlx_vlm")

    expected = dict(tree_flatten(_inkling2_model(source).parameters()))
    loaded = dict(tree_flatten(_inkling2_model(vlm).parameters()))

    assert loaded.keys() == expected.keys()
    for key, value in expected.items():
        assert loaded[key].dtype == value.dtype, key
        if key.endswith(".global_scale"):
            assert mx.allclose(loaded[key], value, rtol=1e-6).item(), key
        else:
            assert mx.array_equal(loaded[key], value, equal_nan=True).item(), key


@pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
def test_inkling2_mlx_vlm_quantized_build_keeps_its_codes(
    inkling2_loop_source, tmp_path, patched_load_config
):
    gate, up, down = 2, 3, 4
    vlm = _mlx_vlm_inkling2(
        inkling2_loop_source,
        tmp_path / "mlx_vlm",
        attention_bits=8,
        expert_bits=(("gate", gate), ("up", up), ("down", down)),
    )
    tensors = mx.load(str(vlm / "model.safetensors"))
    reference = _inkling2_model(inkling2_loop_source)
    loaded = _inkling2_model(vlm)

    def dequantize(path, bits):
        return mx.dequantize(
            tensors[f"{path}.weight"],
            tensors[f"{path}.scales"],
            tensors[f"{path}.biases"],
            group_size=32,
            bits=bits,
        )

    for layer, (ref, got) in enumerate(
        zip(reference.model.layers, loaded.model.layers)
    ):
        fused = ["in_proj"] if ref.attn.sliding else ["q_proj", "k_proj", "v_proj"]
        for name in ["o_proj", *fused]:
            module = getattr(got.attn, name)
            want = mx.quantize(getattr(ref.attn, name).weight, group_size=64, bits=8)
            have = (module.weight, module.scales, module.biases)
            for w, h in zip(want, have):
                assert mx.array_equal(w, h).item(), f"layer {layer} {name}"
        base = f"language_model.model.layers.{layer}.mlp.switch_mlp."
        g, u = dequantize(base + "gate_proj", gate), dequantize(base + "up_proj", up)
        w13 = mx.stack([g, u], axis=-2).reshape(*g.shape[:-2], -1, g.shape[-1])
        w2 = dequantize(base + "down_proj", down)
        experts = got.mlp.experts
        assert experts.w13.bits == max(gate, up)
        for proj, want in ((experts.w13, w13), (experts.w2, w2)):
            have = mx.dequantize(
                proj.weight, proj.scales, proj.biases, group_size=32, bits=proj.bits
            )
            assert mx.array_equal(have, want).item(), f"layer {layer}"


@pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
def test_inkling2_mlx_vlm_quantization_is_rewritten_once(
    inkling2_loop_source, tmp_path
):
    vlm = _mlx_vlm_inkling2(
        inkling2_loop_source, tmp_path / "mlx_vlm", attention_bits=8
    )
    cfg = json.loads((vlm / "config.json").read_text())
    model_loading.normalize_inkling2_mlx_vlm_quant(cfg)
    model_loading.expand_per_layer_quant_keys(cfg)
    once = json.loads(json.dumps(cfg["quantization"]))
    assert "model.layers.0.attn.in_proj" in once
    model_loading.normalize_inkling2_mlx_vlm_quant(cfg)

    assert cfg["quantization"] == once


_MLX_LM_INK2_LAYER = {
    "attn.wq_du.weight": "self_attn.q_proj.weight",
    "attn.wk_dv.weight": "self_attn.k_proj.weight",
    "attn.wv_dv.weight": "self_attn.v_proj.weight",
    "attn.wr_du.weight": "self_attn.r_proj.weight",
    "attn.wo_ud.weight": "self_attn.o_proj.weight",
    "attn.gate_attn.weight": "self_attn.gate_proj.weight",
    "attn.attn_sink_proj.weight": "self_attn.sink_proj.weight",
    "attn.q_l2_clip.scale": "self_attn.q_l2_clip.scale",
    "attn.rel_l2_clip.scale": "self_attn.rel_l2_clip.scale",
    "attn.rel_logits_proj.proj": "self_attn.rel_logits_proj.proj",
    "attn_sconv.weight": "post_attention_convolution.conv1d.weight",
    "mlp_sconv.weight": "post_mlp_convolution.conv1d.weight",
    "attn_norm.weight": "input_layernorm.weight",
    "mlp_norm.weight": "post_attention_layernorm.weight",
    "mlp.gate.weight": "mlp.gate.weight",
    "mlp.gate.bias": "mlp.gate.e_score_correction_bias",
    **{f"{n}_input_norm.weight": f"{n}_input_layernorm.weight" for n in "qkv"},
    **{f"attn.{n}_sconv.weight": f"self_attn.{n}_sconv.conv1d.weight" for n in "kv"},
    **{f"attn.{n}_sconv.static_w": f"self_attn.{n}_sconv.static_weight" for n in "kv"},
    **{
        f"attn.{n}_sconv.weight_proj": f"self_attn.{n}_sconv.weight_proj.weight"
        for n in "kv"
    },
    **{
        f"controllers.{m}.{part}_weight": f"{gate}_message_gate.{name}.weight"
        for m, gate in (("attn", "q"), ("k", "k"), ("v", "v"), ("mlp", "mlp"))
        for part, name in (
            ("down", "down_proj"),
            ("gain", "message_gate_proj"),
            ("forget", "forget_gate_proj"),
        )
    },
}
_MLX_LM_INK2_VISION = (
    ("model.visual.proj_in.", "model.vision_tower.merger.linear_1."),
    ("model.visual.proj_out.", "model.vision_tower.merger.linear_2."),
    ("model.visual.backbone.", "model.vision_tower."),
    ("embeddings.position_embedding", "embeddings.position_embedding.weight"),
    ("ln_pre.", "pre_layernorm."),
    ("ln_1.", "layernorm_before."),
    ("ln_2.", "layernorm_after."),
    ("ls_1.gamma", "lambda_1"),
    ("ls_2.gamma", "lambda_2"),
    ("mlp.c_fc.", "mlp.fc1."),
    ("mlp.c_proj.", "mlp.fc2."),
)


def _mlx_lm_inkling2(source, dest):
    shutil.copytree(source, dest, ignore=shutil.ignore_patterns("model.safetensors"))
    config = json.loads((source / "config.json").read_text())
    src = mx.load(str(source / "model.safetensors"))
    lm = "model.language_model."
    out = {
        "lm_head.weight": src.pop("model.llm.unembed.weight"),
        lm + "embed_tokens.weight": src.pop("model.llm.embed.weight"),
        lm + "embed_norm.weight": src.pop("model.llm.embed_norm.weight"),
        lm + "norm.weight": src.pop("model.llm.norm.weight"),
        lm + "final_input.query": src.pop("model.llm.attn_res.output_query"),
    }
    for i in range(config["text_config"]["num_hidden_layers"]):
        pre, dst = f"model.llm.layers.{i}.", f"{lm}layers.{i}."
        out[dst + "mlp_input.query"] = src.pop(f"model.llm.attn_res.mlp_queries.{i}")
        if i:
            query = src.pop(f"model.llm.attn_res.attn_queries.{i - 1}")
            out[dst + "attention_input.query"] = query
        for which, name in (("w13", "gate_up_proj"), ("w2", "down_proj")):
            ex, experts = f"{pre}mlp.experts.{which}_weight", f"{dst}mlp.experts.{name}"
            out[experts + ".weight"] = src.pop(ex).view(mx.uint32)
            out[experts + ".scales"] = src.pop(ex + "_scale")
            if ex + "_amax" in src:
                denom = src.pop(ex + "_outer_scale_denominator").astype(mx.float32)
                amax = src.pop(ex + "_amax").astype(mx.float32)
                out[experts + ".global_scale"] = amax * (6.0 * 448.0 / denom)
        for old, new in _MLX_LM_INK2_LAYER.items():
            if pre + old in src:
                value = src.pop(pre + old)
                conv = new.endswith("conv1d.weight")
                out[dst + new] = value.swapaxes(1, 2) if conv else value
    if "model.llm.middle_cycle_cross_pass_queries" in src:
        h = config["text_config"]["hidden_size"]
        q = src.pop("model.llm.middle_cycle_cross_pass_queries").reshape(-1, 2, h)
        kv = src.pop("model.llm.middle_cycle_cross_pass_kv_queries").reshape(-1, 2, h)
        out[lm + "message_input.query"] = mx.concatenate(
            [q[:, :1], kv, q[:, 1:]], axis=1
        )
    for key, value in src.items():
        for old, new in _MLX_LM_INK2_VISION:
            key = key.replace(old, new)
        out[key] = value
    for key in list(out):
        attention = ".self_attn." in key and key.startswith(lm + "layers.")
        embedding = key in ("lm_head.weight", lm + "embed_tokens.weight")
        if embedding or (attention and key.endswith("_proj.weight")):
            base = key.removesuffix(".weight")
            q = mx.quantize(out.pop(key), group_size=64, bits=4)
            out.update(zip((key, f"{base}.scales", f"{base}.biases"), q))
    config["quantization"] = {"group_size": 64, "bits": 4, "mode": "affine"}
    config["quantization_config"] = config["quantization"]
    (dest / "config.json").write_text(json.dumps(config))
    mx.save_safetensors(str(dest / "model.safetensors"), out, {"format": "mlx"})
    return dest


@pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
@pytest.mark.parametrize("looped", [False, True], ids=["plain", "looped"])
def test_inkling2_mlx_lm_layout_loads_like_published_layout(
    request, tmp_path, looped, patched_load_config
):
    source = request.getfixturevalue(
        "inkling2_loop_source" if looped else "inkling2_source"
    )
    converted = _mlx_lm_inkling2(source, tmp_path / "mlx_lm")

    expected = dict(tree_flatten(_inkling2_model(source).parameters()))
    loaded = dict(tree_flatten(_inkling2_model(converted).parameters()))

    for key, value in expected.items():
        base = key.removesuffix(".weight")
        if f"{base}.biases" in loaded:
            want = mx.quantize(value, group_size=64, bits=4)
            have = [loaded[f"{base}.{s}"] for s in ("weight", "scales", "biases")]
            assert all(mx.array_equal(w, h).item() for w, h in zip(want, have)), key
        else:
            assert loaded[key].dtype == value.dtype, key
            assert mx.array_equal(loaded[key], value, equal_nan=True).item(), key


class TestGemma4AudioConfigSanitize:
    """Gemma 4 E2B/E4B sanitize reads audio_config.subsampling_conv_channels.

    oQ converted vision_config/text_config to dataclasses but left
    audio_config as a dict, so sanitize raised AttributeError and oQ fell back
    to raw checkpoint names (no imatrix entry matched; see #4114).
    """

    CONFIG = {
        "model_type": "gemma4",
        "architectures": ["Gemma4ForConditionalGeneration"],
        "text_config": {"model_type": "gemma4_text"},
        "vision_config": {"model_type": "gemma4_vision"},
        "audio_config": {
            "model_type": "gemma4_audio",
            "subsampling_conv_channels": [128, 32],
        },
    }

    def test_audio_sanitize_renames_and_transposes(self):
        pytest.importorskip("mlx_vlm.models.gemma4")
        import mlx.core as mx

        from omlx.oq import _build_model_sanitizer

        sanitize = _build_model_sanitizer(self.CONFIG, text_only=False)
        key = "audio_tower.subsample_conv_projection.layer1.conv.weight"
        out = sanitize({"model." + key: mx.zeros((32, 128, 3, 3))})
        assert list(out) == [key]
        assert out[key].shape == (32, 3, 3, 128)


# =============================================================================
# Test VLM sanitizers that call super() (LFM3-Omni, #5129)
# =============================================================================


@pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
class TestLfm3OmniSanitize:
    """LFM3-Omni's ``Model.sanitize`` calls ``super().sanitize()``."""

    CONFIG = {
        "model_type": "lfm3_omni",
        "architectures": ["Lfm3OmniForConditionalGeneration"],
        "text_config": {
            "model_type": "lfm3",
            "num_hidden_layers": 2,
            "layer_types": ["conv", "full_attention"],
            "tie_word_embeddings": True,
        },
        "vision_config": {
            "model_type": "lfm3_vl_vision",
            "num_hidden_layers": 1,
            "layer_types": ["conv"],
        },
        "audio_encoder_config": {
            "text_config": {
                "model_type": "lfm2",
                "hidden_size": 768,
                "num_hidden_layers": 1,
                "layer_types": ["conv"],
                "vocab_size": 2,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "max_position_embeddings": 128000,
                "norm_eps": 1e-05,
                "conv_bias": False,
                "conv_L_cache": 3,
                "block_ff_dim": 2560,
                "block_multiple_of": 256,
                "block_ffn_dim_multiplier": 1.0,
                "block_auto_adjust_ff_dim": True,
            }
        },
        "depth_config": {
            "model_type": "lfm3",
            "num_hidden_layers": 1,
            "layer_types": ["full_attention"],
        },
    }

    # Checkpoint name -> (loader name, checkpoint shape, loader shape)
    WEIGHTS = {
        "model.audio_encoder.lfm.layers.2.self_attn.q_proj.weight": (
            "audio_tower.lfm.layers.2.self_attn.q_proj.weight",
            (16, 16),
            (16, 16),
        ),
        "model.audio_encoder.lfm.layers.0.conv.conv.weight": (
            "audio_tower.lfm.layers.0.conv.conv.weight",
            (16, 1, 3),
            (16, 3, 1),
        ),
        "model.language_model.layers.1.self_attn.q_proj.weight": (
            "language_model.model.layers.1.self_attn.q_proj.weight",
            (8, 8),
            (8, 8),
        ),
        "model.audio_projector.linear_1.weight": (
            "audio_projector.linear_1.weight",
            (4, 4),
            (4, 4),
        ),
    }

    def test_sanitize_uses_loader_names(self, tmp_path):
        pytest.importorskip("mlx_vlm.models.lfm3_omni")
        expected = {target: loaded for target, _, loaded in self.WEIGHTS.values()}
        sanitize = _build_model_sanitizer(self.CONFIG, text_only=False)

        out = sanitize(
            {name: mx.zeros(shape) for name, (_, shape, _) in self.WEIGHTS.items()}
        )
        assert {name: value.shape for name, value in out.items()} == expected

        path = tmp_path / "model.safetensors"
        _write_safetensors(
            str(path),
            {
                name: np.zeros(shape, dtype=np.float16)
                for name, (_, shape, _) in self.WEIGHTS.items()
            },
        )
        plan = _discover_sanitize_plan(sanitize, _LazyTensorIndex([str(path)]))
        assert plan is not None
        assert {name: tuple(info["shape"]) for name, info in plan.items()} == expected

    def test_speech_modules_stay_float(self):
        from omlx.oq import _budgeted_shapes

        speech = "depth_decoder.model.layers.2.self_attn.q_proj"
        backbone = "language_model.model.layers.0.self_attn.q_proj"
        config = {
            "model_type": "lfm3_omni",
            "_oq_use_budget_plan": True,
            "_oq_boost_map": {speech: {"bits": 8, "group_size": 64}},
        }
        assert universal_quant_predicate(speech, None, config, 4) is False
        assert universal_quant_predicate(backbone, None, config, 4) is not False
        shapes = {speech: (64, 64), backbone: (64, 64)}
        assert _budgeted_shapes(shapes, config) == {backbone: (64, 64)}

    def test_lfm3_calibration_matches_native_layer_walk(self):
        from mlx_vlm.models.lfm3.config import ModelConfig
        from mlx_vlm.models.lfm3.language import Lfm3Model

        from omlx.oq import _layer_masks_for_model

        config = ModelConfig.from_dict(
            {
                "model_type": "lfm3",
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 3,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "vocab_size": 64,
                "layer_types": ["conv", "full_attention", "sliding_attention"],
                "sliding_window": 4,
            }
        )
        model = Lfm3Model(config)
        tokens = mx.array([[1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1]])
        hidden = model.embed_tokens(tokens)
        masks = _layer_masks_for_model(model, model.layers, hidden)
        assert masks[0] is None
        for layer, mask in zip(model.layers, masks):
            hidden = _forward_layer(layer, hidden, mask, None)
            assert hidden.shape == (2, 6, 32)
        actual = model.embedding_norm(hidden)
        expected = model(tokens)
        assert mx.allclose(actual, expected, atol=1e-5, rtol=1e-5).item()


def test_lfm3_sanitize_matches_calibration_paths():
    config = {"model_type": "lfm3", "num_hidden_layers": 1, "layer_types": ["conv"]}
    sanitize = _build_model_sanitizer(config)
    weights = sanitize(
        {
            "model.layers.0.conv.conv.weight": mx.zeros((32, 1, 7)),
            "model.layers.0.feed_forward.w1.weight": mx.zeros((64, 32)),
        }
    )
    assert {name: value.shape for name, value in weights.items()} == {
        "language_model.model.layers.0.conv.conv.weight": (32, 7, 1),
        "language_model.model.layers.0.feed_forward.w1.weight": (64, 32),
    }


def test_lfm3_feed_forward_pair_shares_rotation_and_code():
    scheme = targets.scheme_for({"model_type": "lfm3"})
    ffn = "language_model.model.layers.2.feed_forward"
    shapes = {
        f"{ffn}.w1": (7680, 2048),
        f"{ffn}.w2": (2048, 7680),
        f"{ffn}.w3": (7680, 2048),
    }
    assert scheme.rotation(f"{ffn}.w1", 2048) == scheme.rotation(f"{ffn}.w3", 2048)
    bits = {f"{ffn}.w1": 3, f"{ffn}.w2": 4, f"{ffn}.w3": 4}
    plan = targets.trellis_plan(bits, shapes, {}, scheme.group_size(4))
    assert plan["groups"]["mlp"]["units"] == 2
    assert plan["tensors"][f"{ffn}.w1"] == plan["tensors"][f"{ffn}.w3"]


@pytest.mark.skipif(not mx.metal.is_available(), reason="compares Metal kernels")
class TestLayerFisherReferences:
    def test_muse_spark_references_match_the_fused_kernels(self):
        sens, kernels = oq_sensitivity, mlx_lm_kernels
        mx.random.seed(0)
        branch = 3 * mx.random.normal((2, 3, 1000))
        stream = 2 * mx.random.normal((2, 3, 1000))
        alpha = mx.random.uniform(0.5, 1.5, (1000,))
        beta = mx.random.uniform(shape=(1000,))
        norm = nn.RMSNorm(1000, eps=1e-5)
        args = dict(alpha=alpha, beta=beta, post_weight=alpha, post_eps=1e-6)
        for got, want in zip(
            sens._norm_add_norm(branch, stream, **args, next_norm=norm),
            kernels.norm_add_norm(branch, stream, **args, next_norm=norm),
        ):
            assert mx.allclose(got, want, atol=1e-4, rtol=1e-4)
        qk = dict(n_heads=4, n_kv_heads=2, head_dim=80, eps=1e-5, query_scale=4.9)
        qkvg = 2 * mx.random.normal((2, 5, 2 * 6 * 80))
        for got, want in zip(
            sens._qk_norm_rope(qkvg, **qk, rope_base=1e4, offset=7),
            kernels.qk_norm_rope(qkvg, **qk, rope_base=1e4, offset=7),
        ):
            assert mx.allclose(got, want, atol=1e-4, rtol=1e-4)
        logits = 2 * mx.random.normal((2, 3, 40))
        bias = 0.1 * mx.random.normal((40,))
        route = dict(top_k=4, multiplier=0.7, score_eps=1e-2, route_scale=2.5)
        got_inds, got_weights = sens._expert_routing(logits, bias, **route)
        want_inds, want_weights = kernels.expert_routing(logits, bias, **route)
        assert mx.array_equal(got_inds, want_inds)
        assert mx.allclose(got_weights, want_weights, atol=1e-5)
        experts = 3 * mx.random.normal((2, 3, 4, 1000))
        weights = mx.random.uniform(0.1, 1.0, (2, 3, 4))
        combine = dict(norm_weight=alpha, eps=1e-6)
        assert mx.allclose(
            sens._post_expert_norm_combine(experts, weights, **combine),
            kernels.post_expert_norm_combine(experts, weights, **combine),
            atol=1e-4,
        )
        x = mx.random.normal((2, 5, 3, 80)).transpose(0, 2, 1, 3)
        gate = mx.random.normal((2, 5, 3 * 80))
        assert mx.allclose(
            sens._rms_norm_sigmoid_gate(x, gate, eps=1e-5),
            kernels.rms_norm_sigmoid_gate(x, gate, eps=1e-5),
            atol=1e-5,
        )

    def test_sink_attention_matches_the_fused_forward_and_has_a_gradient(self):
        mx.random.seed(1)
        q = mx.random.normal((1, 4, 8, 64))
        k, v = mx.random.normal((1, 2, 8, 64)), mx.random.normal((1, 2, 8, 64))
        sinks = mx.random.normal((4,))
        fused = mx.fast.scaled_dot_product_attention
        ops = oq_sensitivity._sdpa_with_sink_grad(fused)
        for mask in ("causal", None):
            assert mx.allclose(
                ops(q, k, v, scale=0.125, mask=mask, sinks=sinks),
                fused(q, k, v, scale=0.125, mask=mask, sinks=sinks),
                atol=1e-5,
            )
        grad = mx.grad(lambda q: ops(q, k, v, scale=0.125, sinks=sinks).sum())(q)
        assert mx.abs(grad).max().item() > 0

    def test_reference_paths_stay_on_the_measuring_thread(self):
        mx.random.seed(2)
        q = mx.random.normal((1, 4, 8, 64))
        k, v = mx.random.normal((1, 2, 8, 64)), mx.random.normal((1, 2, 8, 64))
        sinks = mx.random.normal((4,))

        def grad():
            def loss(q):
                attention = mx.fast.scaled_dot_product_attention
                return attention(q, k, v, scale=0.125, sinks=sinks).sum()

            return mx.grad(loss)(q)

        errors = []

        def other_thread():
            try:
                mx.eval(grad())
            except RuntimeError as e:
                errors.append(e)

        with oq_sensitivity._differentiable(nn.Linear(4, 4)):
            assert mx.abs(grad()).max().item() > 0
            worker = threading.Thread(target=other_thread)
            worker.start()
            worker.join()
        assert len(errors) == 1

    def test_patches_installed_during_measurement_outlive_it(self):
        m5_gather_qmm.apply_m5_gather_qmm_workaround()
        installed = mx.gather_qmm
        with oq_sensitivity._differentiable(nn.Linear(4, 4)):
            assert not m5_gather_qmm.apply_m5_gather_qmm_workaround()
        assert mx.gather_qmm is installed
        w, scales, biases = mx.quantize(mx.random.normal((2, 64, 64)), bits=4)
        out = mx.gather_qmm(
            mx.ones((1, 64)), w, scales, biases, rhs_indices=mx.array([1])
        )
        assert out.shape == (1, 1, 64)

    def test_inkling2_experts_have_a_gradient_on_m5(self, monkeypatch):
        m5_gather_qmm.apply_m5_gather_qmm_workaround()
        monkeypatch.setattr(m5_gather_qmm, "_nax_host", True)
        monkeypatch.setattr(m5_gather_qmm_nax, "_checked", lambda *args: True)
        spec = {"mode": "mxfp8", "group_size": 32, "bits": 8}
        experts = ExpertProj(4, 64, 128, spec)
        weight = mx.random.normal((4, 64, 128))
        experts.weight, experts.scales = mx.quantize(weight, **spec)
        x = mx.random.normal((64, 1, 128)).astype(mx.bfloat16)
        rows = mx.arange(64, dtype=mx.uint32)
        with oq_sensitivity._differentiable(nn.Linear(4, 4)):
            grad = mx.grad(lambda x: experts(x, rows // 16, True, (x, rows)).sum())(x)
        assert mx.abs(grad).max().item() > 0

    @pytest.mark.parametrize("family", ["inkling2", "mimo_v2"])
    def test_m5_attention_has_a_gradient(self, monkeypatch, family):
        for name in ("_nax_available", "_self_check_passed", "banded_check_passed"):
            monkeypatch.setattr(nax_attention, name, lambda *args: True)
        monkeypatch.setattr(
            fast_attention, "_native_mixed_dims_supported", lambda *dims: False
        )
        q = mx.random.normal((1, 2, 16, 192)).astype(mx.bfloat16)
        rel, sink = mx.zeros((1, 16, 2, 4), q.dtype), mx.zeros((1, 16, 2), q.dtype)

        def attend(q):
            v = q[..., :128]
            if family == "inkling2":
                return inkling2_kernels.banded_sink_attention(
                    v, v, v, rel, sink, scale=0.1
                )
            return fast_attention._block_sdpa(
                q, q, v, scale=0.1, mask="causal", sinks=None
            )

        with oq_sensitivity._differentiable(nn.Linear(4, 4)):
            grad = mx.grad(lambda q: attend(q).sum())(q)
        assert mx.abs(grad).max().item() > 0

    def test_recorded_layer_inputs_do_not_see_later_appends(self):
        blocks = ResidualBlocks(1e-6)
        args, _ = oq_sensitivity._copied((blocks,), {})
        blocks.append(mx.ones((1, 2, 4)))
        assert args[0].raw is None
