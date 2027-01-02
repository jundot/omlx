# SPDX-License-Identifier: Apache-2.0
"""Tests for model discovery functionality."""

import json
import logging
import struct
from pathlib import Path

import pytest

from omlx import gguf
from omlx.model_discovery import (
    DiscoveredModel,
    _is_adapter_dir,
    _is_causal_lm_reranker,
    _is_helper_checkpoint,
    _is_hf_cache_mlx_compatible,
    _is_unsupported_model,
    _read_model_context_length,
    _register_model,
    _resolve_hf_cache_entry,
    _unsupported_model_config_reason,
    _vision_weight_bytes,
    decision_kind,
    detect_model_type,
    discover_models,
    discover_models_from_dirs,
    estimate_model_size,
    estimate_text_only_model_size,
    format_size,
    is_helper_config_model_type,
    is_helper_model_config,
    is_realtime_voice_model,
    model_directory_access_error,
    model_display_name,
)


def _write_safetensors(path, tensors):
    """Write a minimal valid safetensors file: name -> (dtype, shape)."""
    dtype_bytes = {"F16": 2, "BF16": 2, "F32": 4, "U32": 4}
    header = {}
    offset = 0
    for name, (dtype, shape) in tensors.items():
        numel = 1
        for dim in shape:
            numel *= dim
        nbytes = numel * dtype_bytes[dtype]
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    blob = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(blob)))
        f.write(blob)
        f.write(b"\x00" * offset)


class TestIsHelperConfigModelType:
    """Tests for helper (dFlash / Assistant / Draft) model_type detection."""

    @pytest.mark.parametrize(
        "config_model_type",
        [
            "gemma4_assistant",
            "muse_glimmer_assistant",
            "qwen3_5_mtp",
            "foo_mtp",
            "bar_assistant",
            "QWEN3_5_MTP",
        ],
    )
    def test_helper_types(self, config_model_type):
        assert is_helper_config_model_type(config_model_type) is True

    @pytest.mark.parametrize(
        "config_model_type",
        ["qwen3", "gemma4_text", "gemma4", "llama", "qwen2_5_vl", "", None, 123],
    )
    def test_non_helper_types(self, config_model_type):
        assert is_helper_config_model_type(config_model_type) is False


class TestIsHelperModelConfig:
    """Tests for full-config drafter detection (model_type / architecture / config-block)."""

    def test_dflash_draft_via_architecture(self):
        # DFlash drafts declare a plain qwen3 model_type but a DFlashDraftModel arch.
        config = {"model_type": "qwen3", "architectures": ["DFlashDraftModel"]}
        assert is_helper_model_config(config) is True

    def test_dflash_draft_via_config_block(self):
        config = {"model_type": "qwen3", "dflash_config": {"block_size": 16}}
        assert is_helper_model_config(config) is True

    def test_assistant_via_model_type(self):
        config = {
            "model_type": "gemma4_assistant",
            "architectures": ["Gemma4Assistant"],
        }
        assert is_helper_model_config(config) is True

    def test_mtp_via_model_type(self):
        config = {"model_type": "qwen3_5_mtp"}
        assert is_helper_model_config(config) is True

    @pytest.mark.parametrize(
        "config",
        [
            {"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"]},
            {
                "model_type": "gemma4",
                "architectures": ["Gemma4ForConditionalGeneration"],
            },
            {"model_type": "llama"},
            {},
            {"architectures": None},
            {"model_type": 123, "architectures": 123},
        ],
    )
    def test_non_helper_configs(self, config):
        assert is_helper_model_config(config) is False


class TestDetectModelType:
    """Tests for detect_model_type function."""

    def test_detect_llm_model(self, tmp_path):
        """Test detection of LLM model."""
        config = {
            "model_type": "llama",
            "architectures": ["LlamaForCausalLM"],
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "llm"

    def test_detect_qwen_model(self, tmp_path):
        """Test detection of Qwen model as LLM."""
        config = {
            "model_type": "qwen2",
            "architectures": ["Qwen2ForCausalLM"],
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "llm"

    @pytest.mark.parametrize("model_type", ["mimo_v2", "mimo_v2_flash"])
    def test_detect_mimo_omnimodal_sidecar_as_vlm(self, tmp_path, model_type):
        (tmp_path / "config.json").write_text(
            json.dumps({"model_type": model_type, "vision_model_type": "mimovl"})
        )
        sidecar_dir = tmp_path / "omnimodal"
        sidecar_dir.mkdir()
        (sidecar_dir / "config.json").write_text("{}")
        (sidecar_dir / "vision_encoder.safetensors").write_bytes(b"sidecar")

        assert detect_model_type(tmp_path) == "vlm"

    @pytest.mark.parametrize("model_type", ["mimo_v2", "mimo_v2_flash"])
    def test_detect_mimo_without_complete_sidecar_as_llm(self, tmp_path, model_type):
        (tmp_path / "config.json").write_text(
            json.dumps({"model_type": model_type, "vision_config": {"depth": 28}})
        )

        assert detect_model_type(tmp_path) == "llm"

    def test_detect_kimi_k31_with_a_vision_tower_as_llm(self, tmp_path):
        (tmp_path / "config.json").write_text(
            json.dumps({"model_type": "kimi_k31", "vision_config": {"depth": 28}})
        )

        assert detect_model_type(tmp_path) == "llm"

    def test_detect_nemotron_parse_vlm_without_vision_config(self, tmp_path):
        (tmp_path / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "nemotron_parse_v3_5",
                    "architectures": ["RadioMBartPrefixForCausalLM"],
                    "encoder": {"hidden_size": 1152},
                    "decoder": {"hidden_size": 1024},
                }
            )
        )

        assert detect_model_type(tmp_path) == "vlm"

    def test_detect_embedding_model_by_type(self, tmp_path):
        """Test detection of embedding model by model_type."""
        config = {
            "model_type": "bert",
            "architectures": ["BertModel"],
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "embedding"

    def test_detect_embedding_model_by_architecture(self, tmp_path):
        """Test detection of embedding model by architecture."""
        config = {
            "model_type": "unknown",
            "architectures": ["XLMRobertaModel"],
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "embedding"

    def test_detect_modernbert_embedding(self, tmp_path):
        """Test detection of ModernBERT as embedding model."""
        config = {
            "model_type": "modernbert",
            "architectures": ["ModernBertModel"],
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "embedding"

    def test_detect_reranker_model(self, tmp_path):
        """Test detection of reranker model by architecture."""
        config = {
            "model_type": "modernbert",
            "architectures": ["ModernBertForSequenceClassification"],
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "reranker"

    def test_detect_xlm_roberta_reranker(self, tmp_path):
        """Test detection of XLM-RoBERTa reranker."""
        config = {
            "model_type": "xlm-roberta",
            "architectures": ["XLMRobertaForSequenceClassification"],
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "reranker"

    def test_detect_jina_reranker_without_name_heuristic(self, tmp_path):
        """JinaForRanking should detect as reranker without requiring 'rerank' in directory name."""
        model_dir = tmp_path / "jina-v3-mlx"
        model_dir.mkdir()
        config = {
            "model_type": "qwen3",
            "architectures": ["JinaForRanking"],
        }
        (model_dir / "config.json").write_text(json.dumps(config))
        assert detect_model_type(model_dir) == "reranker"

    def test_detect_causal_lm_reranker(self, tmp_path):
        """Test detection of CausalLM-based reranker (e.g., Qwen3-Reranker)."""
        reranker_dir = tmp_path / "Qwen3-Reranker-0.6B-mxfp8"
        reranker_dir.mkdir()
        config = {
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
        }
        (reranker_dir / "config.json").write_text(json.dumps(config))
        assert detect_model_type(reranker_dir) == "reranker"

    def test_detect_causal_lm_embedding(self, tmp_path):
        """Test detection of CausalLM-based embedding (e.g., Qwen3-Embedding)."""
        embed_dir = tmp_path / "Qwen3-Embedding-8B-mxfp8"
        embed_dir.mkdir()
        config = {
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
        }
        (embed_dir / "config.json").write_text(json.dumps(config))
        assert detect_model_type(embed_dir) == "embedding"

    def test_causal_lm_without_reranker_or_embedding_name_is_llm(self, tmp_path):
        """Test that Qwen3ForCausalLM without 'reranker' or 'embedding' in name is LLM."""
        llm_dir = tmp_path / "Qwen3-0.6B"
        llm_dir.mkdir()
        config = {
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
        }
        (llm_dir / "config.json").write_text(json.dumps(config))
        assert detect_model_type(llm_dir) == "llm"

    def test_detect_qwen2_causal_lm_embedding(self, tmp_path):
        """Qwen2ForCausalLM with an embedding-named dir is an embedding (#686).

        jina-code-embeddings ships a Qwen2ForCausalLM architecture without
        lm_head weights, so it must classify as an embedding model rather than
        a chat LLM.
        """
        embed_dir = tmp_path / "jina-code-embeddings-1.5b"
        embed_dir.mkdir()
        config = {
            "model_type": "qwen2",
            "architectures": ["Qwen2ForCausalLM"],
        }
        (embed_dir / "config.json").write_text(json.dumps(config))
        assert detect_model_type(embed_dir) == "embedding"

    def test_qwen2_causal_lm_without_embedding_name_is_llm(self, tmp_path):
        """Qwen2ForCausalLM without an embedding-named dir stays an LLM (#686).

        Regression guard: adding Qwen2ForCausalLM to the embedding-arch set must
        not reclassify ordinary Qwen2/Qwen2.5 chat models, which is gated by the
        _is_causal_lm_embedding directory-name heuristic.
        """
        llm_dir = tmp_path / "Qwen2.5-7B-Instruct"
        llm_dir.mkdir()
        config = {
            "model_type": "qwen2",
            "architectures": ["Qwen2ForCausalLM"],
        }
        (llm_dir / "config.json").write_text(json.dumps(config))
        assert detect_model_type(llm_dir) == "llm"

    def test_detect_lfm2_text_model_is_llm(self, tmp_path):
        """LFM2 text checkpoints share model_type with non-text variants."""
        llm_dir = tmp_path / "LFM2-1.2B"
        llm_dir.mkdir()
        config = {
            "model_type": "lfm2",
            "architectures": ["Lfm2ForCausalLM"],
        }
        (llm_dir / "config.json").write_text(json.dumps(config))
        assert detect_model_type(llm_dir) == "llm"

    def test_detect_lfm2_5_moe_text_model_is_llm(self, tmp_path):
        """LiquidAI/LFM2.5-8B-A1B is a text-generation MoE LLM."""
        llm_dir = tmp_path / "LFM2.5-8B-A1B"
        llm_dir.mkdir()
        config = {
            "model_type": "lfm2_moe",
            "architectures": ["Lfm2MoeForCausalLM"],
        }
        (llm_dir / "config.json").write_text(json.dumps(config))
        assert detect_model_type(llm_dir) == "llm"

    def test_detect_qwen3_vl_reranker(self, tmp_path):
        """Qwen3VLForConditionalGeneration + 'reranker' in dir name → reranker."""
        reranker_dir = tmp_path / "Qwen3-VL-Reranker-2B-4bit"
        reranker_dir.mkdir()
        config = {
            "model_type": "qwen3_vl",
            "architectures": ["Qwen3VLForConditionalGeneration"],
            "vision_config": {"hidden_size": 1024},
        }
        (reranker_dir / "config.json").write_text(json.dumps(config))
        assert detect_model_type(reranker_dir) == "reranker"

    def test_detect_qwen3_vl_embedding(self, tmp_path):
        """Qwen3VLForConditionalGeneration + 'embedding' in dir name → embedding."""
        embed_dir = tmp_path / "Qwen3-VL-Embedding-2B"
        embed_dir.mkdir()
        config = {
            "model_type": "qwen3_vl",
            "architectures": ["Qwen3VLForConditionalGeneration"],
            "vision_config": {"hidden_size": 1024},
        }
        (embed_dir / "config.json").write_text(json.dumps(config))
        assert detect_model_type(embed_dir) == "embedding"

    def test_detect_qwen3_vl_without_rerank_or_embed_name_is_vlm(self, tmp_path):
        """Plain Qwen3-VL without rerank/embed hints still classifies as VLM."""
        vlm_dir = tmp_path / "Qwen3-VL-2B-Instruct"
        vlm_dir.mkdir()
        config = {
            "model_type": "qwen3_vl",
            "architectures": ["Qwen3VLForConditionalGeneration"],
            "vision_config": {"hidden_size": 1024},
        }
        (vlm_dir / "config.json").write_text(json.dumps(config))
        assert detect_model_type(vlm_dir) == "vlm"

    def test_missing_config_defaults_to_llm(self, tmp_path):
        """Test that missing config.json defaults to LLM."""
        assert detect_model_type(tmp_path) == "llm"

    def test_invalid_json_defaults_to_llm(self, tmp_path):
        """Test that invalid JSON defaults to LLM."""
        (tmp_path / "config.json").write_text("not valid json")
        assert detect_model_type(tmp_path) == "llm"

    def test_empty_config_defaults_to_llm(self, tmp_path):
        """Test that empty config defaults to LLM."""
        (tmp_path / "config.json").write_text("{}")
        assert detect_model_type(tmp_path) == "llm"

    def test_detect_vlm_by_model_type(self, tmp_path):
        """Test detection of VLM model by model_type."""
        config = {
            "model_type": "qwen2_5_vl",
            "architectures": ["Qwen2_5_VLForConditionalGeneration"],
            "vision_config": {"hidden_size": 1152},
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "vlm"

    def test_detect_diffusion_gemma_as_vlm(self, tmp_path):
        """DiffusionGemma is served by mlx-vlm even without vision_config."""
        config = {
            "model_type": "diffusion_gemma",
            "canvas_length": 256,
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "vlm"

    @pytest.mark.parametrize(
        "model_type,architecture",
        [
            ("cohere2_moe", "Cohere2MoeForCausalLM"),
            ("kolibri1", "Kolibri1ForCausalLM"),
            ("minicpm5_moe", "MiniCPM5MoEForCausalLM"),
            ("flint", "FlintForCausalLM"),
            ("ernie5_5_moe", "Ernie5_5_MoeForCausalLM"),
        ],
    )
    def test_detect_native_text_model_as_vlm(self, tmp_path, model_type, architecture):
        """Text-only families implemented by mlx-vlm route to the VLM engine."""
        config = {"model_type": model_type, "architectures": [architecture]}
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "vlm"

    def test_detect_text_only_deepseek_v41_as_vlm(self, tmp_path):
        """oQ text-only V4.1 exports drop vision_config but stay on mlx-vlm."""
        config = {
            "model_type": "deepseek_v41",
            "architectures": ["DeepseekV41ForConditionalGeneration"],
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "vlm"

    def test_detect_unlimited_ocr_as_vlm(self, tmp_path):
        """baidu/Unlimited-OCR is served by mlx-vlm (dashed model_type)."""
        config = {
            "model_type": "unlimited-ocr",
            "architectures": ["UnlimitedOCRForCausalLM"],
            "vision_config": {"model_type": "vision"},
            "language_config": {"model_type": "deepseek_v2"},
            "projector_config": {"model_type": "mlp_projector"},
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "vlm"

    def test_detect_inkling_as_vlm(self, tmp_path):
        """Inkling Small (thinkingmachines) is served by mlx-vlm."""
        config = {
            "model_type": "inkling_mm_model",
            "architectures": ["InklingForConditionalGeneration"],
            "vision_config": {"patch_size": 40},
            "audio_config": {"n_mel_bins": 80},
            "text_config": {"hidden_size": 4096},
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "vlm"

    @pytest.mark.parametrize("architecture", ["HfMoondream", "Moondream"])
    def test_detect_moondream_as_vlm(self, tmp_path, architecture):
        """Moondream configs carry no vision sub-config; the architecture decides."""
        config = {
            "model_type": "moondream1",
            "architectures": [architecture],
            "config": {},
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "vlm"

    @pytest.mark.parametrize("family", ["MuseGlimmer", "MuseSpark"])
    def test_detect_muse_family_as_vlm(self, tmp_path, family):
        """Meta Muse Glimmer and Muse Spark are served by mlx-vlm."""
        model_type = "muse_glimmer" if family == "MuseGlimmer" else "muse_spark"
        config = {
            "model_type": model_type,
            "architectures": [f"{family}ForConditionalGeneration"],
            "vision_config": {"model_type": f"{model_type}_vision"},
            "text_config": {"model_type": f"{model_type}_text"},
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "vlm"

    def test_detect_minimax_m3_vl_as_vlm(self, tmp_path):
        """MiniMax M3 VL is served by mlx-vlm."""
        config = {
            "model_type": "minimax_m3_vl",
            "architectures": ["MiniMaxM3VLForConditionalGeneration"],
            "vision_config": {"hidden_size": 1280},
            "text_config": {"hidden_size": 6144},
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "vlm"

    def test_detect_minimax_m3_text_as_vlm_native_text(self, tmp_path):
        """MiniMax M3 text-only checkpoints are implemented by mlx-vlm."""
        config = {
            "model_type": "minimax_m3",
            "architectures": ["MiniMaxM3ForCausalLM"],
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "vlm"

    def test_detect_vlm_by_architecture(self, tmp_path):
        """Test detection of VLM model by architecture name."""
        config = {
            "model_type": "unknown_vlm",
            "architectures": ["LlavaForConditionalGeneration"],
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "vlm"

    def test_detect_vlm_by_vision_config(self, tmp_path):
        """Test detection of VLM model by vision_config + text_config."""
        config = {
            "model_type": "some_new_vlm",
            "vision_config": {"hidden_size": 1024},
            "text_config": {"hidden_size": 2048},
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "vlm"

    def test_detect_vlm_gemma3(self, tmp_path):
        """Test detection of Gemma3 as VLM."""
        config = {
            "model_type": "gemma3",
            "architectures": ["Gemma3ForConditionalGeneration"],
            "vision_config": {"hidden_size": 1152},
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "vlm"

    def test_detect_vlm_gemma4(self, tmp_path):
        """Test detection of Gemma4 as VLM."""
        config = {
            "model_type": "gemma4",
            "architectures": ["Gemma4ForConditionalGeneration"],
            "vision_config": {"hidden_size": 1152},
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "vlm"

    def test_detect_vlm_gemma4_unified(self, tmp_path):
        """Test detection of Gemma4 unified as VLM."""
        config = {
            "model_type": "gemma4_unified",
            "architectures": ["Gemma4UnifiedForConditionalGeneration"],
            "vision_config": {"hidden_size": 1152},
            "audio_config": {"feature_size": 128},
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "vlm"

    def test_detect_text_only_gemma3_as_llm(self, tmp_path):
        """Text-only quant of Gemma3 (no vision_config) should be LLM."""
        config = {
            "model_type": "gemma3",
            "architectures": ["Gemma3ForConditionalGeneration"],
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "llm"

    def test_detect_text_only_gemma4_as_llm(self, tmp_path):
        """Text-only quant of Gemma4 (no vision_config) should be LLM."""
        config = {
            "model_type": "gemma4",
            "architectures": ["Gemma4ForConditionalGeneration"],
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "llm"

    def test_detect_gemma4_unified_without_vision_config_as_vlm(self, tmp_path):
        """Gemma4 unified is always VLM even without vision_config."""
        config = {
            "model_type": "gemma4_unified",
            "architectures": ["Gemma4UnifiedForConditionalGeneration"],
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "vlm"

    def test_detect_vlm_qwen3_5_moe(self, tmp_path):
        """Test detection of Qwen3.5 MoE as VLM."""
        config = {
            "model_type": "qwen3_5_moe",
            "vision_config": {"depth": 32, "hidden_size": 1280},
            "text_config": {"hidden_size": 4096},
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "vlm"

    def test_detect_text_only_qwen3_5_moe_as_llm(self, tmp_path):
        """Text-only quant of qwen3_5_moe (no vision_config) should be LLM."""
        config = {
            "model_type": "qwen3_5_moe",
            "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "llm"

    def test_detect_qwen3_5_moe_with_empty_vision_stub_as_llm(self, tmp_path):
        """Vision-stripped quant keeping an empty ``vision_config: {}`` stub is LLM (#2385)."""
        config = {
            "model_type": "qwen3_5_moe",
            "architectures": ["Qwen3_5MoeForConditionalGeneration"],
            "text_config": {"hidden_size": 4096},
            "vision_config": {},
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "llm"

    def test_detect_dense_qwen3_5_with_empty_vision_stub_as_llm(self, tmp_path):
        """Dense qwen3_5 is not in VLM_MODEL_TYPES — an empty stub must not trip the catch-all."""
        config = {
            "model_type": "qwen3_5",
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "text_config": {"hidden_size": 1024},
            "vision_config": {},
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "llm"

    def test_detect_dense_qwen3_5_stripped_as_llm(self, tmp_path):
        """Vision-stripped dense qwen3_5 (no vision keys at all) stays LLM."""
        config = {
            "model_type": "qwen3_5",
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "text_config": {"hidden_size": 1024},
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "llm"

    def test_detect_dense_qwen3_5_with_real_vision_as_vlm(self, tmp_path):
        """Unified dense qwen3_5 with a populated vision_config classifies as VLM."""
        config = {
            "model_type": "qwen3_5",
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "text_config": {"hidden_size": 1024},
            "vision_config": {"depth": 24, "hidden_size": 1152},
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "vlm"

    def test_detect_clef_needs_both_joint_head_files(self, tmp_path):
        """Clef is a Qwen3.5 VLM checkpoint plus its decision head files."""
        config = {
            "model_type": "qwen3_5",
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "vision_config": {"depth": 27, "hidden_size": 1152},
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        (tmp_path / "joint_head.safetensors").write_bytes(b"")
        assert detect_model_type(tmp_path) == "vlm"

        (tmp_path / "joint_head_config.json").write_text("{}")
        assert detect_model_type(tmp_path) == "decision"
        assert decision_kind(tmp_path) == "clef"

    def test_detect_d3_by_readout_and_decision_config(self, tmp_path):
        """Decision 3.0 is a Qwen3.5 base checkpoint plus its code readout."""
        config = {
            "model_type": "qwen3_5",
            "architectures": ["Qwen3_5Model"],
            "vision_config": {"depth": 12, "hidden_size": 768},
        }
        # A directory name with "openjev" must not win over the d3 files.
        model_dir = tmp_path / "openjev-d3"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(json.dumps(config))
        (model_dir / "readout.safetensors").write_bytes(b"")
        (model_dir / "decision_config.json").write_text(
            json.dumps({"format_id": "something-else"})
        )
        assert decision_kind(model_dir) == "openjev"

        (model_dir / "decision_config.json").write_text(
            json.dumps({"format_id": "d3-code-readout-v1"})
        )
        assert detect_model_type(model_dir) == "decision"
        assert decision_kind(model_dir) == "d3"

    def test_detect_pplx_by_joint_config(self, tmp_path):
        config = {
            "model_type": "qwen3_5",
            "architectures": ["Qwen3_5Model"],
            "vision_config": {"depth": 12, "hidden_size": 768},
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        (tmp_path / "decision_config.json").write_text(
            json.dumps({"format_version": 2})
        )
        (tmp_path / "joint_config.json").write_text(json.dumps({"version": 4}))
        assert detect_model_type(tmp_path) == "vlm"
        assert not _is_unsupported_model(tmp_path)

        header = b'{"__metadata__":{"format":"pt"}}'
        (tmp_path / "model.safetensors").write_bytes(
            len(header).to_bytes(8, "little") + header
        )
        joint = {"version": 4, "readout_offset": 0}
        (tmp_path / "joint_config.json").write_text(json.dumps(joint))
        assert detect_model_type(tmp_path) == "decision"
        assert decision_kind(tmp_path) == "pplx"
        assert not _is_unsupported_model(tmp_path)
        assert _is_hf_cache_mlx_compatible(tmp_path, "perplexity-ai/decider")

        moe = {**config, "model_type": "qwen3_5_moe"}
        for joint_version, model_config in ((3, config), (4, moe)):
            (tmp_path / "config.json").write_text(json.dumps(model_config))
            (tmp_path / "joint_config.json").write_text(
                json.dumps({**joint, "version": joint_version})
            )
            assert decision_kind(tmp_path) is None
            assert _is_unsupported_model(tmp_path)

    def test_detect_d1_by_d1model_on_lfm3_config(self, tmp_path):
        """LiquidAI d1 shares lfm3_vl / lfm3_omni configs with the LFM3 chat models."""
        vision = {"hidden_size": 1024, "num_hidden_layers": 14}
        chat = tmp_path / "LFM3-VL-2B"
        d1_vl = tmp_path / "d1-2B"
        d1_omni = tmp_path / "d1-Omni-2B"
        configs = {
            chat: {
                "model_type": "lfm3_vl",
                "architectures": ["Lfm3VlForConditionalGeneration"],
                "vision_config": vision,
            },
            d1_vl: {
                "model_type": "lfm3_vl",
                "architectures": ["D1Model"],
                "vision_config": vision,
            },
            d1_omni: {
                "model_type": "lfm3_omni",
                "auto_map": {"AutoModel": "modeling_d1_lfm3_omni.D1Model"},
                "vision_config": vision,
            },
        }
        for path, config in configs.items():
            path.mkdir()
            (path / "config.json").write_text(json.dumps(config))

        assert detect_model_type(chat) == "vlm"
        assert decision_kind(chat) is None
        for path in (d1_vl, d1_omni):
            assert detect_model_type(path) == "decision"
            assert decision_kind(path) == "d1"

    def test_detect_hindsight_by_decision_json(self, tmp_path):
        config = {"model_type": "qwen3_5_text", "architectures": ["Qwen3_5ForCausalLM"]}
        (tmp_path / "config.json").write_text(json.dumps(config))
        typed = {"codes": "pairs", "plain_text": True}
        settings = {"prompt_version": 2, "typed": typed}
        (tmp_path / "decision.json").write_text("[]")
        assert detect_model_type(tmp_path) == "llm"
        for other in ({"prompt_version": 3}, {"typed": {"codes": "letters"}}):
            (tmp_path / "decision.json").write_text(json.dumps({**settings, **other}))
            assert decision_kind(tmp_path) is None

        (tmp_path / "decision.json").write_text(json.dumps(settings))
        assert detect_model_type(tmp_path) == "decision"
        assert decision_kind(tmp_path) == "hindsight"

    def test_detect_nemotron_decision_by_config_and_sidecars(self, tmp_path):
        model_dir = tmp_path / "nemotron-decision"
        model_dir.mkdir()
        config = {
            "model_type": "ministral3",
            "architectures": ["NemotronForDecision"],
        }
        (model_dir / "config.json").write_text(json.dumps(config))
        assert decision_kind(model_dir) is None
        assert detect_model_type(model_dir) != "decision"

        (model_dir / "decision.json").write_text(
            json.dumps({"readout_token_id": 100, "noul_options": ["false", "true"]})
        )
        assert decision_kind(model_dir) is None

        (model_dir / "decision_template.jinja").write_text("{{ decision_content }}")
        assert detect_model_type(model_dir) == "decision"
        assert decision_kind(model_dir) == "nemotron"

        plain_dir = tmp_path / "ministral3-chat"
        plain_dir.mkdir()
        (plain_dir / "config.json").write_text(
            json.dumps(
                {"model_type": "ministral3", "architectures": ["Ministral3ForCausalLM"]}
            )
        )
        (plain_dir / "decision.json").write_text("{}")
        (plain_dir / "decision_template.jinja").write_text("{{ decision_content }}")
        assert decision_kind(plain_dir) is None

    def test_detect_openjev_by_helper_or_directory_name(self, tmp_path):
        config = {
            "model_type": "qwen3_5",
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "vision_config": {"depth": 27, "hidden_size": 1152},
        }
        renamed = tmp_path / "jev-27b"
        mlx_copy = tmp_path / "openjev-MLX-4bit"
        other_family = tmp_path / "openjev-llama"
        for path in (renamed, mlx_copy, other_family):
            path.mkdir()
            (path / "config.json").write_text(json.dumps(config))
        (other_family / "config.json").write_text(json.dumps({"model_type": "llama"}))

        assert detect_model_type(renamed) == "vlm"
        (renamed / "helper").mkdir()
        (renamed / "helper" / "shim.py").write_text("")
        assert detect_model_type(renamed) == "decision"
        assert decision_kind(renamed) == "openjev"
        assert detect_model_type(mlx_copy) == "decision"
        assert detect_model_type(other_family) == "llm"

    def test_detect_qwen3_causal_lm_is_llm(self, tmp_path):
        """Qwen3 with CausalLM architecture should be LLM, not embedding."""
        config = {
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "llm"

    def test_detect_qwen3_embedding_by_architecture(self, tmp_path):
        """Qwen3 with TextEmbedding architecture should be embedding."""
        config = {
            "model_type": "qwen3",
            "architectures": ["Qwen3ForTextEmbedding"],
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "embedding"

    def test_detect_qwen3_no_architecture_defaults_to_llm(self, tmp_path):
        """Qwen3 without architectures field should default to LLM."""
        config = {
            "model_type": "qwen3",
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "llm"

    def test_detect_gemma3_text_without_embedding_arch_is_llm(self, tmp_path):
        """gemma3_text with non-embedding architecture should be LLM."""
        config = {
            "model_type": "gemma3_text",
            "architectures": ["Gemma3TextForCausalLM"],
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "llm"

    def test_detect_gemma3_text_model_without_sentence_transformers_modules_is_llm(self, tmp_path):
        """gemma3_text base transformer without sentence-transformers modules stays LLM."""
        config = {
            "model_type": "gemma3_text",
            "architectures": ["Gemma3TextModel"],
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "llm"

    def test_detect_sentence_transformers_gemma3_text_as_embedding(self, tmp_path):
        """gemma3_text sentence-transformers exports should be detected as embeddings."""
        config = {
            "model_type": "gemma3_text",
            "architectures": ["Gemma3TextModel"],
        }
        modules = [
            {
                "idx": 0,
                "name": "0",
                "path": "",
                "type": "sentence_transformers.models.Transformer",
            },
            {
                "idx": 1,
                "name": "1",
                "path": "1_Pooling",
                "type": "sentence_transformers.models.Pooling",
            },
            {
                "idx": 2,
                "name": "2",
                "path": "2_Normalize",
                "type": "sentence_transformers.models.Normalize",
            },
        ]
        (tmp_path / "config.json").write_text(json.dumps(config))
        (tmp_path / "modules.json").write_text(json.dumps(modules))
        assert detect_model_type(tmp_path) == "embedding"

    def test_transformer_only_modules_json_is_not_embedding(self, tmp_path):
        """modules.json with only Transformer (no Pooling/Normalize) should not be embedding."""
        config = {
            "model_type": "gemma3_text",
            "architectures": ["Gemma3TextModel"],
        }
        modules = [
            {
                "idx": 0,
                "name": "0",
                "path": "",
                "type": "sentence_transformers.models.Transformer",
            },
        ]
        (tmp_path / "config.json").write_text(json.dumps(config))
        (tmp_path / "modules.json").write_text(json.dumps(modules))
        assert detect_model_type(tmp_path) == "llm"

    def test_detect_embedding_gemma2_with_vision_config_as_embedding(self, tmp_path):
        """EmbeddingGemma 2 ships a vision_config and sentence-transformers v6 modules."""
        config = {
            "model_type": "embedding_gemma2",
            "architectures": ["EmbeddingGemma2Model"],
            "vision_config": {"model_type": "gemma4_vision", "hidden_size": 768},
        }
        modules = [
            {
                "idx": 0,
                "name": "0",
                "path": "",
                "type": "sentence_transformers.base.modules.transformer.Transformer",
            },
            {
                "idx": 1,
                "name": "1",
                "path": "1_Pooling",
                "type": "sentence_transformers.sentence_transformer.modules.pooling.Pooling",
            },
        ]
        (tmp_path / "config.json").write_text(json.dumps(config))
        (tmp_path / "modules.json").write_text(json.dumps(modules))
        assert detect_model_type(tmp_path) == "embedding"

    def test_detect_vlm_model_type_requires_vision_config(self, tmp_path):
        """VLM_MODEL_TYPES match without vision_config should fall back to LLM."""
        config = {
            "model_type": "gemma3",
            # No VLM architecture, no vision_config — text-only derivative
            "architectures": ["SomeTextOnlyArch"],
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "llm"

    def test_detect_vlm_molmo2_via_vit_config(self, tmp_path):
        """Molmo2 bf16 ships ``vit_config`` (not ``vision_config``) — must classify as VLM."""
        config = {
            "model_type": "molmo2",
            "architectures": ["Molmo2ForConditionalGeneration"],
            "vit_config": {"hidden_size": 1024, "num_layers": 24},
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "vlm"

    def test_detect_vlm_fastvlm_via_mm_vision_tower(self, tmp_path):
        """FastVLM bf16 ships ``mm_vision_tower`` (older LLaVA style) — must classify as VLM."""
        config = {
            "model_type": "llava_qwen2",
            "architectures": ["LlavaQwen2ForCausalLM"],
            "mm_vision_tower": "openai/clip-vit-large-patch14-336",
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "vlm"

    def test_detect_text_only_quant_with_empty_mm_vision_tower_as_llm(self, tmp_path):
        """``mm_vision_tower`` evidence check is non-empty-only — empty string falls back to LLM."""
        config = {
            "model_type": "llava_qwen2",
            "architectures": ["LlavaQwen2ForCausalLM"],
            "mm_vision_tower": "",
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "llm"

    def test_detect_text_only_quant_no_vision_evidence_as_llm(self, tmp_path):
        """A VLM_ARCHITECTURE match without any vision sub-config evidence is a text-only quant."""
        config = {
            # qwen3_5_moe is in VLM_MODEL_TYPES, and the unsloth Qwen3.5-122B
            # text-only quant ships only the chat backbone arch.
            "model_type": "qwen3_5_moe",
            "architectures": ["Qwen3_5_MoEForCausalLM"],
            # No vision_config / vit_config / mm_vision_tower.
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "llm"

    def test_detect_lfm_text_moe_family_as_llm_not_audio_sts(self, tmp_path):
        """LFM text MoE (lfm*_moe + *ForCausalLM) must not use mlx-audio STS."""
        config = {
            "model_type": "lfm2_moe",
            "architectures": ["Lfm2MoeForCausalLM"],
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "llm"

    def test_detect_lfm_future_moe_variant_as_llm_not_audio_sts(self, tmp_path):
        """Any lfm*_moe text type with *ForCausalLM uses LLM, not mlx-audio STS."""
        config = {
            "model_type": "lfm2_5_moe",
            "architectures": ["Lfm2MoeForCausalLM"],
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "llm"

    def test_detect_lfm3_text_model_as_vlm_native_text(self, tmp_path):
        """LFM3 text checkpoints load through mlx-vlm; mlx-lm has no lfm3."""
        config = {
            "model_type": "lfm3",
            "architectures": ["Lfm3ForCausalLM"],
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "vlm"

    def test_detect_lfm3_audio_as_vlm_not_audio_sts(self, tmp_path):
        """LFM3-Audio has no vision config and is served by mlx-vlm, not mlx-audio STS."""
        config = {
            "model_type": "lfm3_audio",
            "architectures": ["Lfm3AudioForConditionalGeneration"],
            "audio_config": {"model_type": "lfm3_audio_encoder"},
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "vlm"

    def test_detect_qwen3_omni_as_vlm(self, tmp_path):
        """Qwen3-Omni ships an empty top-level vision_config and loads in mlx-vlm."""
        config = {
            "model_type": "qwen3_omni_moe",
            "architectures": ["Qwen3OmniMoeForConditionalGeneration"],
            "vision_config": {},
            "enable_audio_output": True,
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "vlm"

    def test_thinker_only_qwen3_omni_is_not_a_voice_model(self):
        assert is_realtime_voice_model("qwen3_omni_moe", {"enable_audio_output": True})
        assert not is_realtime_voice_model(
            "qwen3_omni_moe", {"enable_audio_output": False}
        )
        assert is_realtime_voice_model("lfm3_audio", {})
        assert not is_realtime_voice_model("qwen3_vl_moe", {})

    def test_detect_lfm_audio_architecture_as_sts(self, tmp_path):
        """mlx-audio LFM STS remains classified via LFM2AudioModel architecture."""
        config = {
            "model_type": "lfm_audio",
            "architectures": ["LFM2AudioModel"],
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "audio_sts"

    def test_detect_lfm_audio_model_type_as_sts(self, tmp_path):
        """lfm_audio model_type is STS even without a recognized architecture."""
        config = {
            "model_type": "lfm_audio",
            "architectures": [],
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "audio_sts"

    def test_detect_unknown_lfm_prefix_without_causal_lm_as_sts(self, tmp_path):
        """Unknown mlx-audio lfm* types without CausalLM still use prefix fallback."""
        config = {
            "model_type": "lfm_custom_audio",
            "architectures": ["SomeLegacyLFMAudioWrapper"],
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert detect_model_type(tmp_path) == "audio_sts"


class TestEstimateModelSize:
    """Tests for estimate_model_size function."""

    def test_estimate_from_safetensors(self, tmp_path):
        """Test size estimation from safetensors files."""
        # Create dummy safetensors files
        (tmp_path / "model-00001-of-00002.safetensors").write_bytes(b"0" * 1000)
        (tmp_path / "model-00002-of-00002.safetensors").write_bytes(b"0" * 2000)

        size = estimate_model_size(tmp_path)
        # 3000 bytes + 5% overhead
        assert size == int(3000 * 1.05)

    @pytest.mark.parametrize(
        "files,expected_bytes",
        [
            (
                {
                    "consolidated.safetensors": 10_000,
                    "model-00001-of-00002.safetensors": 1_000,
                    "model-00002-of-00002.safetensors": 2_000,
                },
                3_000,
            ),
            ({"consolidated.safetensors": 5_000}, 5_000),
        ],
    )
    def test_estimate_ignores_only_duplicate_consolidated_safetensors(
        self, tmp_path, files, expected_bytes
    ):
        for name, size in files.items():
            (tmp_path / name).write_bytes(b"0" * size)

        assert estimate_model_size(tmp_path) == int(expected_bytes * 1.05)

    def test_estimate_from_single_safetensors(self, tmp_path):
        """Test size estimation from single safetensors file."""
        (tmp_path / "model.safetensors").write_bytes(b"0" * 5000)

        size = estimate_model_size(tmp_path)
        assert size == int(5000 * 1.05)

    def test_estimate_from_bin_files(self, tmp_path):
        """Test size estimation from .bin files when no safetensors."""
        # Create dummy bin files
        (tmp_path / "pytorch_model.bin").write_bytes(b"0" * 5000)

        size = estimate_model_size(tmp_path)
        # 5000 bytes + 5% overhead
        assert size == int(5000 * 1.05)

    def test_skip_optimizer_files(self, tmp_path):
        """Test that optimizer files are skipped."""
        (tmp_path / "model.bin").write_bytes(b"0" * 1000)
        (tmp_path / "optimizer.bin").write_bytes(b"0" * 2000)

        size = estimate_model_size(tmp_path)
        # Only model.bin (1000 bytes) + 5% overhead
        assert size == int(1000 * 1.05)

    def test_skip_training_files(self, tmp_path):
        """Test that training files are skipped."""
        (tmp_path / "model.bin").write_bytes(b"0" * 1000)
        (tmp_path / "training_args.bin").write_bytes(b"0" * 500)

        size = estimate_model_size(tmp_path)
        assert size == int(1000 * 1.05)

    def test_no_weights_raises_error(self, tmp_path):
        """Test that missing weights raises ValueError."""
        with pytest.raises(ValueError, match="No model weights found"):
            estimate_model_size(tmp_path)

    def test_nested_safetensors(self, tmp_path):
        """Test size estimation from nested safetensors."""
        # Create subdirectory with safetensors
        subdir = tmp_path / "weights"
        subdir.mkdir()
        (subdir / "model.safetensors").write_bytes(b"0" * 3000)

        size = estimate_model_size(tmp_path)
        assert size == int(3000 * 1.05)

    def test_prefers_safetensors_over_bin(self, tmp_path):
        """Test that safetensors are preferred over bin files."""
        (tmp_path / "model.safetensors").write_bytes(b"0" * 1000)
        (tmp_path / "model.bin").write_bytes(b"0" * 5000)

        size = estimate_model_size(tmp_path)
        # Should use safetensors size only
        assert size == int(1000 * 1.05)


class TestDiscoverModels:
    """Tests for discover_models function."""

    def test_discover_single_model(self, tmp_path):
        """Test discovery of a single model."""
        model_dir = tmp_path / "llama-3b"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(json.dumps({"model_type": "llama"}))
        (model_dir / "model.safetensors").write_bytes(b"0" * 1000)

        models = discover_models(tmp_path)
        assert len(models) == 1
        assert "llama-3b" in models
        assert models["llama-3b"].model_type == "llm"
        assert models["llama-3b"].engine_type == "batched"

    def test_discover_skips_local_diffusion_model(self, tmp_path):
        """A local org-folder diffusion checkpoint is not advertised as llm (#4381)."""
        model_dir = tmp_path / "mlx-community" / "ltx-2.5-mlx-q8"
        model_dir.mkdir(parents=True)
        config = {
            "model_type": "AudioVideo",
            "architectures": ["LTXVideoTransformer3DModel"],
        }
        (model_dir / "config.json").write_text(json.dumps(config))
        (model_dir / "model.safetensors").write_bytes(b"0" * 1000)

        assert discover_models(tmp_path) == {}

    def test_discover_skips_hf_cache_diffusion_with_mlx_name(self, tmp_path):
        """The MLX repo-name heuristic must not admit a diffusion checkpoint (#4381).

        ``Anes1032/...-mlx-q8`` matches ``_MLX_NAME_RE``, so this exercises the
        HF-cache acceptance path rather than a plain local folder.
        """
        cache = tmp_path / "models--Anes1032--Wan2.2-TI2V-5B-mlx-q8"
        (cache / "refs").mkdir(parents=True)
        (cache / "refs" / "main").write_text("deadbeef")
        snapshot = cache / "snapshots" / "deadbeef"
        snapshot.mkdir(parents=True)
        (snapshot / "config.json").write_text(json.dumps({"model_type": "ti2v"}))
        (snapshot / "model.safetensors").write_bytes(b"0" * 1000)

        assert discover_models(tmp_path) == {}

    def test_discover_clef_as_decision_model(self, tmp_path):
        model_dir = tmp_path / "clef-flash-4bit"
        model_dir.mkdir()
        config = {"model_type": "qwen3_5", "vision_config": {"depth": 27}}
        (model_dir / "config.json").write_text(json.dumps(config))
        (model_dir / "model.safetensors").write_bytes(b"0" * 1000)
        (model_dir / "joint_head.safetensors").write_bytes(b"0" * 100)
        (model_dir / "joint_head_config.json").write_text("{}")

        model = discover_models(tmp_path)["clef-flash-4bit"]
        assert model.model_type == "decision"
        assert model.engine_type == "decision"
        # The head is resident too, so it counts toward the memory estimate.
        assert model.estimated_size == int(1100 * 1.05)

    def test_register_model_skips_duplicate_id(self, tmp_path, caplog):
        """Collision guard: a second model with an already-registered model_id is
        skipped (first registration kept), not silently overwritten, and the
        collision is logged naming both the kept and the skipped path."""
        # A real, registerable model dir — without the guard this WOULD overwrite.
        second = tmp_path / "dup"
        second.mkdir()
        (second / "config.json").write_text(json.dumps({"model_type": "llama"}))
        (second / "model.safetensors").write_bytes(b"0" * 1000)

        original = DiscoveredModel(
            model_id="dup",
            model_path="/first/dup",
            model_type="llm",
            engine_type="batched",
            estimated_size=123,
        )
        models = {"dup": original}
        with caplog.at_level(logging.WARNING):
            _register_model(models, second, "dup")

        # Guard kept the first registration rather than overwriting it.
        assert models["dup"] is original
        assert models["dup"].model_path == "/first/dup"
        # ...and surfaced the collision, naming both the kept and the skipped path.
        assert "Duplicate model_id 'dup'" in caplog.text
        assert "/first/dup" in caplog.text
        assert str(second) in caplog.text

    def test_discover_skips_incomplete_download_with_index(self, tmp_path, caplog):
        """A partially downloaded sharded model (index present, shard missing)
        is excluded from discovery, with a warning naming the missing shard."""
        model_dir = tmp_path / "big-model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(json.dumps({"model_type": "llama"}))
        index = {
            "weight_map": {
                "layer.a": "model-00001-of-00002.safetensors",
                "layer.b": "model-00002-of-00002.safetensors",
            }
        }
        (model_dir / "model.safetensors.index.json").write_text(json.dumps(index))
        (model_dir / "model-00001-of-00002.safetensors").write_bytes(b"0" * 1000)

        with caplog.at_level(logging.WARNING):
            models = discover_models(tmp_path)

        assert models == {}
        assert "incomplete model 'big-model'" in caplog.text
        assert "model-00002-of-00002.safetensors" in caplog.text

    def test_discover_skips_incomplete_download_without_index(self, tmp_path, caplog):
        """Interrupted before the index file itself landed (upstream issue 459's
        actual on-disk shape): only the shard filename numbering promises 14
        shards; one is on disk."""
        model_dir = tmp_path / "big-model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(json.dumps({"model_type": "llama"}))
        (model_dir / "model-00004-of-00014.safetensors").write_bytes(b"0" * 1000)

        with caplog.at_level(logging.WARNING):
            models = discover_models(tmp_path)

        assert models == {}
        assert "incomplete model 'big-model'" in caplog.text
        assert "13 weight shard(s)" in caplog.text

    def test_discover_complete_sharded_model_with_index(self, tmp_path, caplog):
        """All shards referenced by the index are on disk — registers normally,
        and an extra safetensors file the index does not reference (e.g. an oQ
        model-mtp.safetensors) does not confuse the check."""
        model_dir = tmp_path / "sharded"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(json.dumps({"model_type": "llama"}))
        index = {
            "weight_map": {
                "layer.a": "model-00001-of-00002.safetensors",
                "layer.b": "model-00002-of-00002.safetensors",
            }
        }
        (model_dir / "model.safetensors.index.json").write_text(json.dumps(index))
        (model_dir / "model-00001-of-00002.safetensors").write_bytes(b"0" * 1000)
        (model_dir / "model-00002-of-00002.safetensors").write_bytes(b"0" * 1000)
        (model_dir / "model-mtp.safetensors").write_bytes(b"0" * 1000)

        with caplog.at_level(logging.WARNING):
            models = discover_models(tmp_path)
        assert "sharded" in models
        assert "incomplete model" not in caplog.text

    def test_discover_missing_indexed_auxiliary_sidecar_registers(
        self, tmp_path, caplog
    ):
        """A complete core shard set remains discoverable when an indexed
        non-shard sidecar was intentionally omitted by mlx-lm's HF filter
        (#2742, mlx-community/Qwen3.6-35B-A3B-OptiQ-4bit)."""
        model_dir = tmp_path / "optiq-model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(json.dumps({"model_type": "llama"}))
        index = {
            "weight_map": {
                "layer.a": "model-00001-of-00002.safetensors",
                "layer.b": "model-00002-of-00002.safetensors",
                "vision.a": "optiq/optiq_vision.safetensors",
            }
        }
        (model_dir / "model.safetensors.index.json").write_text(json.dumps(index))
        (model_dir / "model-00001-of-00002.safetensors").write_bytes(b"0" * 1000)
        (model_dir / "model-00002-of-00002.safetensors").write_bytes(b"0" * 1000)

        with caplog.at_level(logging.WARNING):
            models = discover_models(tmp_path)

        assert "optiq-model" in models
        assert "incomplete model" not in caplog.text

    def test_auxiliary_only_index_still_checks_numbered_files(
        self, tmp_path, caplog
    ):
        """An index without numbered references still falls back to the
        filenames on disk, so an actual numbered shard gap remains hidden."""
        model_dir = tmp_path / "gapped-model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(json.dumps({"model_type": "llama"}))
        index = {
            "weight_map": {
                "vision.a": "optiq/optiq_vision.safetensors",
            }
        }
        (model_dir / "model.safetensors.index.json").write_text(json.dumps(index))
        (model_dir / "model-00001-of-00002.safetensors").write_bytes(b"0" * 1000)

        with caplog.at_level(logging.WARNING):
            models = discover_models(tmp_path)

        assert models == {}
        assert "incomplete model 'gapped-model'" in caplog.text
        assert "model-00002-of-00002.safetensors" in caplog.text

    def test_discover_stale_index_complete_other_shards_registers(
        self, tmp_path, caplog
    ):
        """A repo shipping an index left over from a DIFFERENT sharding (none
        of its referenced files exist) over a complete on-disk shard set is
        stale-index, not incomplete-download: register, warn (real case:
        mlx-community/Qwen3-Embedding-8B-mxfp8, 4-shard index over 2 shards)."""
        model_dir = tmp_path / "stale-index"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(json.dumps({"model_type": "llama"}))
        index = {
            "weight_map": {
                f"layer.{i}": f"model-0000{i}-of-00004.safetensors"
                for i in range(1, 5)
            }
        }
        (model_dir / "model.safetensors.index.json").write_text(json.dumps(index))
        (model_dir / "model-00001-of-00002.safetensors").write_bytes(b"0" * 1000)
        (model_dir / "model-00002-of-00002.safetensors").write_bytes(b"0" * 1000)

        with caplog.at_level(logging.WARNING):
            models = discover_models(tmp_path)

        assert "stale-index" in models
        assert "stale" in caplog.text
        assert "incomplete model" not in caplog.text

    def test_discover_stale_index_no_weights_skips(self, tmp_path, caplog):
        """config.json + index landed first, zero shards on disk (interrupted
        before the first shard finished): still skipped as incomplete."""
        model_dir = tmp_path / "no-weights"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(json.dumps({"model_type": "llama"}))
        index = {
            "weight_map": {
                "layer.a": "model-00001-of-00002.safetensors",
                "layer.b": "model-00002-of-00002.safetensors",
            }
        }
        (model_dir / "model.safetensors.index.json").write_text(json.dumps(index))

        with caplog.at_level(logging.WARNING):
            models = discover_models(tmp_path)

        assert models == {}
        assert "incomplete model 'no-weights'" in caplog.text

    def test_discover_stale_index_partial_other_shards_skips(
        self, tmp_path, caplog
    ):
        """Stale index AND the differently-numbered on-disk set has its own
        gap: skip, reporting against the shards actually present."""
        model_dir = tmp_path / "stale-partial"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(json.dumps({"model_type": "llama"}))
        index = {
            "weight_map": {
                f"layer.{i}": f"model-0000{i}-of-00004.safetensors"
                for i in range(1, 5)
            }
        }
        (model_dir / "model.safetensors.index.json").write_text(json.dumps(index))
        (model_dir / "model-00001-of-00002.safetensors").write_bytes(b"0" * 1000)

        with caplog.at_level(logging.WARNING):
            models = discover_models(tmp_path)

        assert models == {}
        assert "incomplete model 'stale-partial'" in caplog.text
        assert "model-00002-of-00002.safetensors" in caplog.text

    def test_discover_complete_sharded_model_without_index(self, tmp_path, caplog):
        """A full 1..N shard set with no index file registers normally."""
        model_dir = tmp_path / "sharded"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(json.dumps({"model_type": "llama"}))
        for i in (1, 2, 3):
            (model_dir / f"model-0000{i}-of-00003.safetensors").write_bytes(b"0" * 1000)

        with caplog.at_level(logging.WARNING):
            models = discover_models(tmp_path)
        assert "sharded" in models
        assert "incomplete model" not in caplog.text

    def test_discover_index_with_subpath_weight_map_values(self, tmp_path):
        """weight_map values are resolved against the model directory (the HF
        index convention), so ./-prefixed or subfolder entries are not
        misreported as missing."""
        model_dir = tmp_path / "subpath"
        model_dir.mkdir()
        (model_dir / "weights").mkdir()
        (model_dir / "config.json").write_text(json.dumps({"model_type": "llama"}))
        index = {
            "weight_map": {
                "layer.a": "./model-00001-of-00002.safetensors",
                "layer.b": "weights/model-00002-of-00002.safetensors",
            }
        }
        (model_dir / "model.safetensors.index.json").write_text(json.dumps(index))
        (model_dir / "model-00001-of-00002.safetensors").write_bytes(b"0" * 1000)
        (model_dir / "weights" / "model-00002-of-00002.safetensors").write_bytes(
            b"0" * 1000
        )

        models = discover_models(tmp_path)
        assert "subpath" in models

    def test_discover_corrupt_index_falls_back_to_shard_numbering(
        self, tmp_path, caplog
    ):
        """An unreadable index (here non-UTF-8 bytes, the UnicodeDecodeError
        trap) must not crash discovery into the generic 'Failed to discover'
        path: the filename-numbering fallback still separates a complete set
        from a gapped one."""
        ok = tmp_path / "ok-model"
        ok.mkdir()
        (ok / "config.json").write_text(json.dumps({"model_type": "llama"}))
        (ok / "model.safetensors.index.json").write_bytes(b"\x80\x81 not json")
        (ok / "model-00001-of-00002.safetensors").write_bytes(b"0" * 1000)
        (ok / "model-00002-of-00002.safetensors").write_bytes(b"0" * 1000)

        gapped = tmp_path / "gapped-model"
        gapped.mkdir()
        (gapped / "config.json").write_text(json.dumps({"model_type": "llama"}))
        (gapped / "model.safetensors.index.json").write_bytes(b"\x80\x81 not json")
        (gapped / "model-00001-of-00002.safetensors").write_bytes(b"0" * 1000)

        with caplog.at_level(logging.WARNING):
            models = discover_models(tmp_path)

        assert "ok-model" in models
        assert "gapped-model" not in models
        assert "incomplete model 'gapped-model'" in caplog.text
        assert "Failed to discover" not in caplog.text

    def test_discover_zero_based_shard_numbering_registers(self, tmp_path, caplog):
        """A complete 0-based shard set (non-HF numbering variant) is not a
        false positive."""
        model_dir = tmp_path / "zero-based"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(json.dumps({"model_type": "llama"}))
        for i in (0, 1, 2):
            (model_dir / f"model-0000{i}-of-00003.safetensors").write_bytes(b"0" * 1000)

        with caplog.at_level(logging.WARNING):
            models = discover_models(tmp_path)
        assert "zero-based" in models
        assert "incomplete model" not in caplog.text

    def test_discover_duplicate_padding_cannot_mask_a_gap(self, tmp_path, caplog):
        """Two spellings of the same shard index don't add up to a complete
        set: distinct indices are counted, not filenames."""
        model_dir = tmp_path / "padded"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(json.dumps({"model_type": "llama"}))
        (model_dir / "model-00001-of-00002.safetensors").write_bytes(b"0" * 1000)
        (model_dir / "model-0001-of-00002.safetensors").write_bytes(b"0" * 1000)

        with caplog.at_level(logging.WARNING):
            models = discover_models(tmp_path)
        assert models == {}
        assert "incomplete model 'padded'" in caplog.text

    def test_discover_subdirectory_weights_not_flagged(self, tmp_path):
        """Weights living only in a subdirectory (estimate_model_size's
        **/*.safetensors fallback layout) make no top-level shard promises and
        register normally."""
        model_dir = tmp_path / "nested"
        model_dir.mkdir()
        (model_dir / "weights").mkdir()
        (model_dir / "config.json").write_text(json.dumps({"model_type": "llama"}))
        (model_dir / "weights" / "part.safetensors").write_bytes(b"0" * 1000)

        models = discover_models(tmp_path)
        assert "nested" in models

    def test_discover_model_dir_is_itself_a_model(self, tmp_path):
        """Test that pointing directly at a model directory works."""
        model_dir = tmp_path / "Qwen3-5-9B-MLX-4bit"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(json.dumps({"model_type": "qwen2"}))
        (model_dir / "model.safetensors").write_bytes(b"0" * 1000)

        models = discover_models(model_dir)
        assert len(models) == 1
        assert "Qwen3-5-9B-MLX-4bit" in models
        assert models["Qwen3-5-9B-MLX-4bit"].model_type == "llm"
        assert models["Qwen3-5-9B-MLX-4bit"].engine_type == "batched"

    def test_discover_no_fallback_when_subdirs_have_models(self, tmp_path):
        """Fallback should not trigger when subdirectory models exist,
        even if model_dir itself has config.json."""
        # model_dir itself looks like a model
        (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama"}))
        (tmp_path / "model.safetensors").write_bytes(b"0" * 1000)

        # but it also has a valid model subdirectory
        sub = tmp_path / "qwen-7b"
        sub.mkdir()
        (sub / "config.json").write_text(json.dumps({"model_type": "qwen2"}))
        (sub / "model.safetensors").write_bytes(b"0" * 2000)

        models = discover_models(tmp_path)
        assert len(models) == 1
        assert "qwen-7b" in models
        assert tmp_path.name not in models

    def test_discover_multiple_models(self, tmp_path):
        """Test discovery of multiple models."""
        # Create first LLM model
        llm_dir = tmp_path / "llama-3b"
        llm_dir.mkdir()
        (llm_dir / "config.json").write_text(json.dumps({"model_type": "llama"}))
        (llm_dir / "model.safetensors").write_bytes(b"0" * 1000)

        # Create second LLM model
        llm2_dir = tmp_path / "qwen-7b"
        llm2_dir.mkdir()
        (llm2_dir / "config.json").write_text(json.dumps({"model_type": "qwen2"}))
        (llm2_dir / "model.safetensors").write_bytes(b"0" * 2000)

        models = discover_models(tmp_path)
        assert len(models) == 2
        assert models["llama-3b"].engine_type == "batched"
        assert models["qwen-7b"].engine_type == "batched"

    def test_discover_embedding_model(self, tmp_path):
        """Test discovery of embedding model with correct engine type."""
        emb_dir = tmp_path / "bge-small"
        emb_dir.mkdir()
        (emb_dir / "config.json").write_text(
            json.dumps({"model_type": "bert", "architectures": ["BertModel"]})
        )
        (emb_dir / "model.safetensors").write_bytes(b"0" * 500)

        models = discover_models(tmp_path)
        assert len(models) == 1
        assert models["bge-small"].model_type == "embedding"
        assert models["bge-small"].engine_type == "embedding"

    def test_discover_reranker_model(self, tmp_path):
        """Test discovery of reranker model with correct engine type."""
        reranker_dir = tmp_path / "bge-reranker"
        reranker_dir.mkdir()
        (reranker_dir / "config.json").write_text(
            json.dumps({
                "model_type": "modernbert",
                "architectures": ["ModernBertForSequenceClassification"]
            })
        )
        (reranker_dir / "model.safetensors").write_bytes(b"0" * 500)

        models = discover_models(tmp_path)
        assert len(models) == 1
        assert models["bge-reranker"].model_type == "reranker"
        assert models["bge-reranker"].engine_type == "reranker"

    def test_skip_invalid_directories(self, tmp_path):
        """Test that directories without config.json are skipped."""
        # Valid model
        valid_dir = tmp_path / "valid-model"
        valid_dir.mkdir()
        (valid_dir / "config.json").write_text(json.dumps({"model_type": "llama"}))
        (valid_dir / "model.safetensors").write_bytes(b"0" * 1000)

        # Invalid model (no config.json)
        invalid_dir = tmp_path / "invalid-model"
        invalid_dir.mkdir()
        (invalid_dir / "model.safetensors").write_bytes(b"0" * 1000)

        models = discover_models(tmp_path)
        assert len(models) == 1
        assert "valid-model" in models
        assert "invalid-model" not in models

    def test_skip_hidden_directories(self, tmp_path):
        """Test that hidden directories are skipped."""
        # Hidden directory
        hidden_dir = tmp_path / ".hidden"
        hidden_dir.mkdir()
        (hidden_dir / "config.json").write_text(json.dumps({"model_type": "llama"}))
        (hidden_dir / "model.safetensors").write_bytes(b"0" * 1000)

        models = discover_models(tmp_path)
        assert len(models) == 0

    def test_skip_files(self, tmp_path):
        """Test that files are skipped (only directories processed)."""
        # Create a file at top level
        (tmp_path / "README.md").write_text("readme")

        # Create valid model
        model_dir = tmp_path / "llama-3b"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(json.dumps({"model_type": "llama"}))
        (model_dir / "model.safetensors").write_bytes(b"0" * 1000)

        models = discover_models(tmp_path)
        assert len(models) == 1

    def test_nonexistent_directory_raises_error(self, tmp_path):
        """Test that nonexistent directory raises ValueError."""
        with pytest.raises(ValueError, match="does not exist"):
            discover_models(tmp_path / "nonexistent")

    def test_file_instead_of_directory_raises_error(self, tmp_path):
        """Test that file path raises ValueError."""
        file_path = tmp_path / "file.txt"
        file_path.write_text("content")
        with pytest.raises(ValueError, match="not a directory"):
            discover_models(file_path)

    def test_unreadable_directory_is_skipped(self, tmp_path, monkeypatch):
        """Test that unreadable model roots do not crash discovery."""
        original_iterdir = Path.iterdir

        def fake_iterdir(path):
            if path == tmp_path:
                raise PermissionError("Operation not permitted")
            return original_iterdir(path)

        monkeypatch.setattr(Path, "iterdir", fake_iterdir)

        assert discover_models(tmp_path) == {}
        assert "not readable" in model_directory_access_error(tmp_path)

    def test_unreadable_directory_skipped_in_multi_dir_discovery(
        self, tmp_path, monkeypatch
    ):
        """Test that a readable directory still wins when another root is unreadable."""
        unreadable = tmp_path / "unreadable"
        unreadable.mkdir()
        readable = tmp_path / "readable"
        readable.mkdir()
        model_dir = readable / "valid-model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(json.dumps({"model_type": "llama"}))
        (model_dir / "model.safetensors").write_bytes(b"0" * 1000)

        original_iterdir = Path.iterdir

        def fake_iterdir(path):
            if path == unreadable:
                raise PermissionError("Operation not permitted")
            return original_iterdir(path)

        monkeypatch.setattr(Path, "iterdir", fake_iterdir)

        models = discover_models_from_dirs([unreadable, readable])
        assert list(models) == ["valid-model"]

    def test_model_with_weight_error_skipped(self, tmp_path):
        """Test that models with no weights are skipped."""
        # Model with config but no weights
        model_dir = tmp_path / "no-weights"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(json.dumps({"model_type": "llama"}))

        models = discover_models(tmp_path)
        assert len(models) == 0

    def test_discovered_model_fields(self, tmp_path):
        """Test that DiscoveredModel has all expected fields."""
        model_dir = tmp_path / "test-model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(json.dumps({"model_type": "llama"}))
        (model_dir / "model.safetensors").write_bytes(b"0" * 1000)

        models = discover_models(tmp_path)
        model = models["test-model"]

        assert model.model_id == "test-model"
        assert model.model_path == str(model_dir)
        assert model.model_type == "llm"
        assert model.engine_type == "batched"
        assert model.estimated_size == int(1000 * 1.05)


class TestFormatSize:
    """Tests for format_size function."""

    def test_format_bytes(self):
        """Test formatting bytes."""
        assert format_size(500) == "500.00B"

    def test_format_kilobytes(self):
        """Test formatting kilobytes."""
        assert format_size(1024) == "1.00KB"
        assert format_size(2048) == "2.00KB"

    def test_format_megabytes(self):
        """Test formatting megabytes."""
        assert format_size(1024 * 1024) == "1.00MB"
        assert format_size(5 * 1024 * 1024) == "5.00MB"

    def test_format_gigabytes(self):
        """Test formatting gigabytes."""
        assert format_size(1024 * 1024 * 1024) == "1.00GB"
        assert format_size(32 * 1024 * 1024 * 1024) == "32.00GB"

    def test_format_terabytes(self):
        """Test formatting terabytes."""
        assert format_size(1024 * 1024 * 1024 * 1024) == "1.00TB"

    def test_format_petabytes(self):
        """Test formatting petabytes."""
        assert format_size(1024 * 1024 * 1024 * 1024 * 1024) == "1.00PB"


class TestAdapterDetection:
    """Tests for LoRA/PEFT adapter detection."""

    def test_adapter_dir_detected(self, tmp_path):
        """Directory with adapter_config.json is detected as adapter."""
        (tmp_path / "adapter_config.json").write_text("{}")
        assert _is_adapter_dir(tmp_path) is True

    def test_normal_model_not_adapter(self, tmp_path):
        """Normal model directory is not detected as adapter."""
        (tmp_path / "config.json").write_text('{"model_type": "llama"}')
        (tmp_path / "model.safetensors").write_bytes(b"0" * 1000)
        assert _is_adapter_dir(tmp_path) is False

    def test_discover_skips_lora_adapter(self, tmp_path):
        """discover_models collects LoRA adapters apart from the models."""
        # Normal model
        model_dir = tmp_path / "llama-3b"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(json.dumps({"model_type": "llama"}))
        (model_dir / "model.safetensors").write_bytes(b"0" * 1000)

        # LoRA adapter (has both config.json and adapter_config.json)
        adapter_dir = tmp_path / "my-lora"
        adapter_dir.mkdir()
        (adapter_dir / "config.json").write_text(json.dumps({"model_type": "qwen2"}))
        (adapter_dir / "adapter_config.json").write_text("{}")
        (adapter_dir / "adapters.safetensors").write_bytes(b"0" * 100)

        adapters = {}
        models = discover_models(tmp_path, adapters=adapters)
        assert "llama-3b" in models
        assert "my-lora" not in models
        assert adapters == {"my-lora": str(adapter_dir)}

    def test_discover_skips_nested_lora_adapter(self, tmp_path):
        """discover_models collects LoRA adapters in org folders too."""
        org_dir = tmp_path / "my-org"
        org_dir.mkdir()

        # Normal model under org
        model_dir = org_dir / "llama-3b"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(json.dumps({"model_type": "llama"}))
        (model_dir / "model.safetensors").write_bytes(b"0" * 1000)

        # LoRA adapter under org
        adapter_dir = org_dir / "my-lora"
        adapter_dir.mkdir()
        (adapter_dir / "config.json").write_text(json.dumps({"model_type": "qwen2"}))
        (adapter_dir / "adapter_config.json").write_text("{}")

        adapters = {}
        models = discover_models(tmp_path, adapters=adapters)
        assert "llama-3b" in models
        assert "my-lora" not in models
        assert adapters == {"my-lora": str(adapter_dir)}


class TestDiscoveredModel:
    """Tests for DiscoveredModel dataclass."""

    def test_create_discovered_model(self):
        """Test creating a DiscoveredModel."""
        model = DiscoveredModel(
            model_id="test-model",
            model_path="/path/to/model",
            model_type="llm",
            engine_type="batched",
            estimated_size=1024 * 1024 * 1024,  # 1GB
        )

        assert model.model_id == "test-model"
        assert model.model_path == "/path/to/model"
        assert model.model_type == "llm"
        assert model.engine_type == "batched"
        assert model.estimated_size == 1024 * 1024 * 1024

    def test_discovered_model_embedding(self):
        """Test DiscoveredModel for embedding type."""
        model = DiscoveredModel(
            model_id="emb-model",
            model_path="/path/to/emb",
            model_type="embedding",
            engine_type="embedding",
            estimated_size=500 * 1024 * 1024,
        )

        assert model.model_type == "embedding"
        assert model.engine_type == "embedding"


class TestReadModelContextLength:
    """Tests for _read_model_context_length — the discovery-time
    config.json reader that backs #1308's API exposure fix."""

    def _write(self, tmp_path, config=None, tokenizer_config=None):
        if config is not None:
            (tmp_path / "config.json").write_text(json.dumps(config))
        if tokenizer_config is not None:
            (tmp_path / "tokenizer_config.json").write_text(json.dumps(tokenizer_config))

    def test_max_position_embeddings_wins(self, tmp_path):
        self._write(tmp_path, config={"max_position_embeddings": 262144})
        assert _read_model_context_length(tmp_path) == 262144

    def test_alternate_keys(self, tmp_path):
        for key in ("max_seq_len", "max_seq_length", "seq_length", "n_positions"):
            sub = tmp_path / key
            sub.mkdir()
            self._write(sub, config={key: 8192})
            assert _read_model_context_length(sub) == 8192, key

    def test_top_level_takes_precedence_over_nested(self, tmp_path):
        self._write(tmp_path, config={
            "max_position_embeddings": 200000,
            "text_config": {"max_position_embeddings": 32768},
        })
        assert _read_model_context_length(tmp_path) == 200000

    def test_text_config_fallback(self, tmp_path):
        """VLM wrappers stash the language head's ctx in text_config."""
        self._write(tmp_path, config={"text_config": {"max_position_embeddings": 131072}})
        assert _read_model_context_length(tmp_path) == 131072

    def test_language_config_fallback(self, tmp_path):
        """Some Qwen-style configs use language_config instead."""
        self._write(tmp_path, config={"language_config": {"max_position_embeddings": 65536}})
        assert _read_model_context_length(tmp_path) == 65536

    def test_tokenizer_max_length_fallback(self, tmp_path):
        """When config.json doesn't expose a length, tokenizer_config wins."""
        self._write(tmp_path, config={"model_type": "llama"}, tokenizer_config={"model_max_length": 4096})
        assert _read_model_context_length(tmp_path) == 4096

    def test_tokenizer_sentinel_rejected(self, tmp_path):
        """Transformers' int(1e30) "no cap" sentinel must NOT leak through."""
        self._write(
            tmp_path,
            config={"model_type": "llama"},
            tokenizer_config={"model_max_length": int(1e30)},
        )
        assert _read_model_context_length(tmp_path) is None

    def test_no_config_returns_none(self, tmp_path):
        assert _read_model_context_length(tmp_path) is None

    def test_invalid_types_rejected(self, tmp_path):
        """A string or zero in the config must not be returned as a length."""
        self._write(tmp_path, config={"max_position_embeddings": "long"})
        assert _read_model_context_length(tmp_path) is None
        sub = tmp_path / "zero"
        sub.mkdir()
        self._write(sub, config={"max_position_embeddings": 0})
        assert _read_model_context_length(sub) is None

    def test_malformed_config_is_silent(self, tmp_path):
        """A broken config.json must not raise — discovery should keep going."""
        (tmp_path / "config.json").write_text("{not valid json")
        assert _read_model_context_length(tmp_path) is None

    def test_nemotron_context_length_capped_by_decision_json(self, tmp_path):
        self._write(
            tmp_path,
            config={
                "model_type": "ministral3",
                "architectures": ["NemotronForDecision"],
                "max_position_embeddings": 262144,
            },
        )
        (tmp_path / "decision.json").write_text(
            json.dumps({"max_input_tokens": 131072})
        )
        (tmp_path / "decision_template.jinja").write_text("{{ decision_content }}")
        assert _read_model_context_length(tmp_path) == 131072


class TestTwoLevelDiscovery:
    """Tests for two-level model discovery."""

    def _make_model(self, path: Path, model_type: str = "llama"):
        """Helper to create a valid model directory."""
        path.mkdir(parents=True, exist_ok=True)
        (path / "config.json").write_text(json.dumps({"model_type": model_type}))
        (path / "model.safetensors").write_bytes(b"0" * 1000)

    def test_two_level_org_folder(self, tmp_path):
        """Test discovery through organization folders."""
        self._make_model(tmp_path / "mlx-community" / "llama-3b")
        self._make_model(tmp_path / "mlx-community" / "qwen-7b")

        models = discover_models(tmp_path)
        assert len(models) == 2
        assert "llama-3b" in models
        assert "qwen-7b" in models

    def test_mixed_flat_and_org(self, tmp_path):
        """Test mix of flat models and organization folders."""
        # Flat model at level 1
        self._make_model(tmp_path / "mistral-7b")
        # Org folder with models at level 2
        self._make_model(tmp_path / "Qwen" / "Qwen3-8B")

        models = discover_models(tmp_path)
        assert len(models) == 2
        assert "mistral-7b" in models
        assert "Qwen3-8B" in models

    def test_multiple_org_folders(self, tmp_path):
        """Test multiple organization folders."""
        self._make_model(tmp_path / "mlx-community" / "llama-3b")
        self._make_model(tmp_path / "Qwen" / "Qwen3-8B")
        self._make_model(tmp_path / "GLM" / "glm-4")

        models = discover_models(tmp_path)
        assert len(models) == 3

    def test_empty_org_folder_skipped(self, tmp_path):
        """Test that empty org folders are silently skipped."""
        self._make_model(tmp_path / "valid-model")
        (tmp_path / "empty-org").mkdir()

        models = discover_models(tmp_path)
        assert len(models) == 1
        assert "valid-model" in models

    def test_org_folder_hidden_children_skipped(self, tmp_path):
        """Test that hidden subdirs inside org folders are skipped."""
        org = tmp_path / "mlx-community"
        self._make_model(org / "llama-3b")
        self._make_model(org / ".hidden-model")

        models = discover_models(tmp_path)
        assert len(models) == 1
        assert "llama-3b" in models

    def test_org_folder_invalid_children_skipped(self, tmp_path):
        """Test that children without config.json in org folders are skipped."""
        org = tmp_path / "mlx-community"
        self._make_model(org / "llama-3b")
        # Child without config.json
        no_config = org / "broken-model"
        no_config.mkdir(parents=True)
        (no_config / "model.safetensors").write_bytes(b"0" * 1000)

        models = discover_models(tmp_path)
        assert len(models) == 1

    def test_two_level_model_path_is_correct(self, tmp_path):
        """Test that model_path points to the actual model dir, not the org."""
        self._make_model(tmp_path / "mlx-community" / "llama-3b")

        models = discover_models(tmp_path)
        assert models["llama-3b"].model_path == str(
            tmp_path / "mlx-community" / "llama-3b"
        )
        assert models["llama-3b"].source_repo_id == "mlx-community/llama-3b"


class TestDiscoverModelsFromDirs:
    """Tests for discover_models_from_dirs function."""

    def _make_model(self, path, model_type="llama"):
        """Helper to create a mock model directory."""
        path.mkdir(parents=True, exist_ok=True)
        config = {
            "model_type": model_type,
            "architectures": ["LlamaForCausalLM"],
        }
        (path / "config.json").write_text(json.dumps(config))
        # Create a small safetensors file
        (path / "model.safetensors").write_bytes(b"\x00" * 100)

    def test_multiple_dirs(self, tmp_path):
        """Test discovering models from multiple directories."""
        dir_a = tmp_path / "dir_a"
        dir_b = tmp_path / "dir_b"
        self._make_model(dir_a / "model-1")
        self._make_model(dir_b / "model-2")

        models = discover_models_from_dirs([dir_a, dir_b])
        assert "model-1" in models
        assert "model-2" in models
        assert len(models) == 2

    def test_first_directory_wins_on_conflict(self, tmp_path):
        """Test that first directory takes priority on model_id conflicts."""
        dir_a = tmp_path / "dir_a"
        dir_b = tmp_path / "dir_b"
        self._make_model(dir_a / "same-model")
        self._make_model(dir_b / "same-model")

        models = discover_models_from_dirs([dir_a, dir_b])
        assert len(models) == 1
        assert models["same-model"].model_path == str(dir_a / "same-model")

    def test_empty_list(self, tmp_path):
        """Test with empty directory list."""
        models = discover_models_from_dirs([])
        assert models == {}

    def test_nonexistent_directory_skipped(self, tmp_path):
        """Test that non-existent directories are skipped with warning."""
        dir_a = tmp_path / "dir_a"
        self._make_model(dir_a / "model-1")
        nonexistent = tmp_path / "does_not_exist"

        models = discover_models_from_dirs([dir_a, nonexistent])
        assert "model-1" in models
        assert len(models) == 1

    def test_mixed_valid_invalid_dirs(self, tmp_path):
        """Test with a mix of valid, empty, and non-existent directories."""
        dir_valid = tmp_path / "valid"
        dir_empty = tmp_path / "empty"
        dir_empty.mkdir(parents=True)
        self._make_model(dir_valid / "model-1")

        models = discover_models_from_dirs(
            [dir_valid, dir_empty, tmp_path / "nonexistent"]
        )
        assert "model-1" in models
        assert len(models) == 1


class TestUnsupportedModels:
    """Tests for _is_unsupported_model() — audio models are now supported."""

    def test_whisper_not_unsupported(self, tmp_path):
        """Whisper is now an audio_stt model, not unsupported."""
        config = {
            "model_type": "whisper",
            "architectures": ["WhisperForConditionalGeneration"],
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert _is_unsupported_model(tmp_path) is False

    def test_whisper_model_type_not_unsupported(self, tmp_path):
        """Whisper by model_type alone is not unsupported."""
        config = {
            "model_type": "whisper",
            "architectures": ["SomeCustomWhisperArch"],
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert _is_unsupported_model(tmp_path) is False

    def test_tts_not_unsupported(self, tmp_path):
        """qwen3_tts is now an audio_tts model, not unsupported."""
        config = {
            "model_type": "qwen3_tts",
            "architectures": ["Qwen3TTSForConditionalGeneration"],
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert _is_unsupported_model(tmp_path) is False

    def test_multimodal_with_audio_not_unsupported(self, tmp_path):
        """Multimodal model with nested audio_config is NOT unsupported."""
        config = {
            "model_type": "minicpmo",
            "architectures": ["MiniCPMO"],
            "vision_config": {"model_type": "siglip_vision_model"},
            "audio_config": {"model_type": "whisper"},
            "tts_config": {"model_type": "minicpmtts"},
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert _is_unsupported_model(tmp_path) is False

    def test_llm_not_unsupported(self, tmp_path):
        """Regular LLM is not unsupported."""
        config = {
            "model_type": "llama",
            "architectures": ["LlamaForCausalLM"],
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert _is_unsupported_model(tmp_path) is False

    def test_florence2_is_unsupported(self, tmp_path):
        config = {"model_type": "florence2", "vision_config": {"model_type": "davit"}}
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert _is_unsupported_model(tmp_path) is True

    def test_diffusion_ti2v_is_unsupported(self, tmp_path):
        """Wan2.2 text->image->video diffusion is not a chat LLM (#4381)."""
        (tmp_path / "config.json").write_text(json.dumps({"model_type": "ti2v"}))
        assert _is_unsupported_model(tmp_path) is True

    def test_audiovideo_is_unsupported(self, tmp_path):
        """LTX-2.5 audio+video diffusion is not a chat LLM (#4381)."""
        config = {
            "model_type": "AudioVideo",
            "architectures": ["LTXVideoTransformer3DModel"],
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert _is_unsupported_model(tmp_path) is True

    def test_diffusion_architecture_is_unsupported(self, tmp_path):
        """Known diffusion transformer architectures are skipped by class name."""
        config = {"model_type": "custom", "architectures": ["FluxTransformer2DModel"]}
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert _is_unsupported_model(tmp_path) is True

    def test_diffusion_gemma_still_supported(self, tmp_path):
        """diffusion_gemma is a native mlx-vlm lane and must not be skipped."""
        config = {
            "model_type": "diffusion_gemma",
            "architectures": ["DiffusionGemmaForConditionalGeneration"],
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert _is_unsupported_model(tmp_path) is False

    @pytest.mark.parametrize(
        "config",
        [
            {
                "model_type": "zamba2",
                "architectures": ["Zamba2ForCausalLM"],
            },
            {
                "model_type": "youtu",
                "architectures": ["YoutuForCausalLM"],
            },
            {
                "model_type": "youtu",
                "architectures": ["YoutuForCausalLM"],
                "auto_map": {"AutoModelForCausalLM": "modeling_youtu.YoutuForCausalLM"},
            },
            {"model_type": "funasr"},
        ],
    )
    def test_transformers_and_override_families_not_rejected(self, tmp_path, config):
        """Absence of an mlx-lm/vlm module does not mean unsupportable (#6149)."""
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert _is_unsupported_model(tmp_path) is False
        assert _unsupported_model_config_reason(config) is None

    @pytest.mark.parametrize(
        "model_type",
        ["flux2", "flux3", "qwen_image", "ideogram4", "llada_image", "moss_image"],
    )
    def test_image_generation_pipeline_types_are_unsupported(
        self, tmp_path, model_type
    ):
        """These ship as generation pipelines in mlx-vlm, not chat models."""
        config = {"model_type": model_type}
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert _is_unsupported_model(tmp_path) is True
        assert _unsupported_model_config_reason(config) is not None

    @pytest.mark.parametrize(
        "model_type",
        [
            "step3p7",
            "raon1_mini",
            "k2_horizon",
            "hy_v3",
            "qwen4_exp",
            "qwen4_exp_text",
            "future_model_family",
        ],
    )
    def test_unlisted_model_types_are_allowed(self, tmp_path, model_type):
        """The deny-list must not turn unknown loaders into false rejections."""
        config = {"model_type": model_type, "architectures": None}
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert _is_unsupported_model(tmp_path) is False

    def test_known_generation_type_still_rejected_without_architectures(
        self, tmp_path
    ):
        (tmp_path / "config.json").write_text(
            json.dumps({"model_type": "ti2v", "architectures": None})
        )
        assert _is_unsupported_model(tmp_path) is True

    @pytest.mark.parametrize(
        "config",
        [
            {"model_type": "custom", "model_file": "model.py"},
            {"model_type": "qwen3_5", "dflash_config": {}},
            {"model_type": "qwen3_5_mtp"},
            {"model_type": "gemma4_assistant"},
            {"model_type": "qwen3", "architectures": ["DFlash2DraftModel"]},
            {"model_type": "whisper"},
            {"model_type": "modernbert"},
            {"model_type": "qwen3", "architectures": ["Qwen3ForSequenceClassification"]},
        ],
    )
    def test_specialized_and_custom_configs_not_rejected(self, tmp_path, config):
        (tmp_path / "config.json").write_text(json.dumps(config))
        assert _is_unsupported_model(tmp_path) is False

    def test_audio_models_included_in_discovery(self, tmp_path):
        """Audio models are now discovered (not skipped) with correct types."""
        # Create a normal LLM model
        llm_dir = tmp_path / "llama-3b"
        llm_dir.mkdir()
        (llm_dir / "config.json").write_text(
            json.dumps({"model_type": "llama", "architectures": ["LlamaForCausalLM"]})
        )
        (llm_dir / "model.safetensors").write_bytes(b"0" * 1000)

        # Create a whisper ASR model
        asr_dir = tmp_path / "whisper-large-v3"
        asr_dir.mkdir()
        (asr_dir / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "whisper",
                    "architectures": ["WhisperForConditionalGeneration"],
                }
            )
        )
        (asr_dir / "model.safetensors").write_bytes(b"0" * 2000)

        # Create a TTS model
        tts_dir = tmp_path / "Qwen3-TTS"
        tts_dir.mkdir()
        (tts_dir / "config.json").write_text(
            json.dumps({"model_type": "qwen3_tts"})
        )
        (tts_dir / "model.safetensors").write_bytes(b"0" * 1500)

        models = discover_models(tmp_path)
        assert len(models) == 3
        assert "llama-3b" in models
        assert "whisper-large-v3" in models
        assert models["whisper-large-v3"].model_type == "audio_stt"
        assert "Qwen3-TTS" in models
        assert models["Qwen3-TTS"].model_type == "audio_tts"


class TestHfCacheDiscovery:
    """Tests for HF Hub cache entry resolution and discovery."""

    FAKE_COMMIT = "abc123def456"

    def _make_model(self, path: Path, model_type: str = "llama"):
        """Helper to create a valid model directory."""
        path.mkdir(parents=True, exist_ok=True)
        (path / "config.json").write_text(json.dumps({"model_type": model_type}))
        (path / "model.safetensors").write_bytes(b"0" * 1000)

    def _make_hf_cache_entry(self, parent: Path, org: str, name: str):
        """Helper to create a bare HF Hub cache directory layout (no model files)."""
        entry = parent / f"models--{org}--{name}"
        refs = entry / "refs"
        refs.mkdir(parents=True)
        (refs / "main").write_text(self.FAKE_COMMIT)
        snapshot = entry / "snapshots" / self.FAKE_COMMIT
        snapshot.mkdir(parents=True)
        return entry, snapshot

    def _make_hf_cache_model(self, parent: Path, org: str, name: str, model_type: str = "llama"):
        """Helper to create an HF cache entry with a valid model in the snapshot."""
        _, snapshot = self._make_hf_cache_entry(parent, org, name)
        (snapshot / "config.json").write_text(json.dumps({"model_type": model_type}))
        (snapshot / "model.safetensors").write_bytes(b"0" * 1000)

    def test_resolve_valid_entry(self, tmp_path):
        """Valid HF cache entry resolves to snapshot path and repo metadata."""
        entry, snapshot = self._make_hf_cache_entry(tmp_path, "mlx-community", "Qwen3-8B-4bit")

        result = _resolve_hf_cache_entry(entry)
        assert result is not None
        assert result.snapshot_path == snapshot
        assert result.model_id == "mlx-community--Qwen3-8B-4bit"
        assert result.source_repo_id == "mlx-community/Qwen3-8B-4bit"

    def test_resolve_regular_dir_returns_none(self, tmp_path):
        """Regular directory without models-- prefix returns None."""
        regular = tmp_path / "mlx-community"
        regular.mkdir()
        assert _resolve_hf_cache_entry(regular) is None

    def test_resolve_unnamespaced_repo(self, tmp_path):
        """models--Name (no org separator) is supported."""
        entry, _ = self._make_hf_cache_entry(tmp_path, "", "gpt2")
        entry.rename(tmp_path / "models--gpt2")
        entry = tmp_path / "models--gpt2"
        snapshot = entry / "snapshots" / self.FAKE_COMMIT

        result = _resolve_hf_cache_entry(entry)
        assert result is not None
        assert result.snapshot_path == snapshot
        assert result.model_id == "gpt2"
        assert result.source_repo_id == "gpt2"

    def test_resolve_missing_refs_main_returns_none(self, tmp_path):
        """Missing refs and snapshots returns None."""
        entry = tmp_path / "models--mlx-community--Qwen3-8B"
        entry.mkdir(parents=True)
        assert _resolve_hf_cache_entry(entry) is None

    def test_resolve_missing_snapshot_returns_none(self, tmp_path):
        """Valid refs/main but missing snapshot directory returns None."""
        entry = tmp_path / "models--mlx-community--Qwen3-8B"
        refs = entry / "refs"
        refs.mkdir(parents=True)
        (refs / "main").write_text("deadbeef")
        assert _resolve_hf_cache_entry(entry) is None

    def test_resolve_strips_whitespace_from_refs(self, tmp_path):
        """Trailing newline in refs/main is stripped (matches real HF cache)."""
        entry, snapshot = self._make_hf_cache_entry(tmp_path, "mlx-community", "Qwen3-8B")
        # Overwrite with trailing newline (like real HF cache)
        (entry / "refs" / "main").write_text(self.FAKE_COMMIT + "\n")

        result = _resolve_hf_cache_entry(entry)
        assert result is not None
        assert result.snapshot_path == snapshot

    def test_resolve_corrupt_refs_main_falls_back_with_warning(self, tmp_path, caplog):
        """Non-UTF-8 byte in refs/main falls back to snapshot with a warning.

        Minefield 131: read_text() on a refs file holding a stray byte raised
        UnicodeDecodeError out of discovery; resolution must instead fall back
        and warn, naming the ref file.
        """
        entry, snapshot = self._make_hf_cache_entry(tmp_path, "mlx-community", "Qwen3-8B")
        (entry / "refs" / "main").write_bytes(b"\xff")

        with caplog.at_level(logging.WARNING):
            result = _resolve_hf_cache_entry(entry)

        assert result is not None
        assert result.snapshot_path == snapshot
        assert "refs/main" in caplog.text

    def test_discover_hf_cache_model(self, tmp_path):
        """HF cache entries are discovered as models."""
        self._make_hf_cache_model(tmp_path, "mlx-community", "Qwen3-8B-4bit")

        models = discover_models(tmp_path)
        assert len(models) == 1
        assert "mlx-community--Qwen3-8B-4bit" in models
        assert models["mlx-community--Qwen3-8B-4bit"].model_type == "llm"
        assert models["mlx-community--Qwen3-8B-4bit"].source_type == "hf_cache"
        assert (
            models["mlx-community--Qwen3-8B-4bit"].source_repo_id
            == "mlx-community/Qwen3-8B-4bit"
        )

    def test_discover_multiple_hf_cache_models(self, tmp_path):
        """Multiple HF cache entries are all discovered."""
        self._make_hf_cache_model(tmp_path, "mlx-community", "Qwen3-8B-4bit")
        self._make_hf_cache_model(tmp_path, "mlx-community", "Mistral-7B-v0.3")

        models = discover_models(tmp_path)
        assert len(models) == 2
        assert "mlx-community--Qwen3-8B-4bit" in models
        assert "mlx-community--Mistral-7B-v0.3" in models

    def test_hf_cache_model_path_points_to_snapshot(self, tmp_path):
        """model_path points to the snapshot dir, not the cache entry."""
        self._make_hf_cache_model(tmp_path, "mlx-community", "Qwen3-8B-4bit")

        models = discover_models(tmp_path)
        assert models["mlx-community--Qwen3-8B-4bit"].model_path == str(
            tmp_path / "models--mlx-community--Qwen3-8B-4bit" / "snapshots" / self.FAKE_COMMIT
        )

    def test_hf_cache_without_config_json_skipped(self, tmp_path):
        """HF cache entries without config.json in snapshot are skipped."""
        self._make_hf_cache_entry(tmp_path, "mlx-community", "NoConfig")

        models = discover_models(tmp_path)
        assert len(models) == 0

    def test_hf_cache_non_mlx_repo_skipped(self, tmp_path):
        """HF cache entries without MLX metadata or repo-name hints are skipped."""
        self._make_hf_cache_model(tmp_path, "acme", "PlainModel")

        models = discover_models(tmp_path)
        assert len(models) == 0

    @pytest.mark.parametrize(
        "name, model_type, architecture, expected",
        [
            ("Qwen3-Embedding-0.6B-4bit-DWQ", "qwen3", "Qwen3ForCausalLM", "embedding"),
            ("Qwen3-Reranker-0.6B-4bit", "qwen3", "Qwen3ForCausalLM", "reranker"),
            (
                "Qwen3-VL-Embedding-2B-4bit",
                "qwen3_vl",
                "Qwen3VLForConditionalGeneration",
                "embedding",
            ),
            (
                "Qwen3-VL-Reranker-2B-4bit",
                "qwen3_vl",
                "Qwen3VLForConditionalGeneration",
                "reranker",
            ),
        ],
    )
    def test_hf_cache_name_heuristics_use_repo_name(
        self, tmp_path, name, model_type, architecture, expected
    ):
        """Name-based type hints read the repo name, not the snapshot hash."""
        _, snapshot = self._make_hf_cache_entry(tmp_path, "mlx-community", name)
        (snapshot / "config.json").write_text(
            json.dumps({"model_type": model_type, "architectures": [architecture]})
        )
        (snapshot / "model.safetensors").write_bytes(b"0" * 1000)

        assert detect_model_type(snapshot) == expected
        models = discover_models(tmp_path)
        assert models[f"mlx-community--{name}"].model_type == expected

    def test_hf_cache_org_name_does_not_trigger_name_heuristics(self, tmp_path):
        """Only the repo part counts; an org name with 'embed' stays an LLM."""
        _, snapshot = self._make_hf_cache_entry(tmp_path, "embed-lab", "Qwen3-8B-mlx-4bit")
        (snapshot / "config.json").write_text(
            json.dumps({"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"]})
        )

        assert detect_model_type(snapshot) == "llm"

    def test_hf_cache_reranker_load_check_uses_repo_name(self, tmp_path):
        """The reranker loader's name check accepts an HF cache snapshot path."""
        _, snapshot = self._make_hf_cache_entry(
            tmp_path, "mlx-community", "Qwen3-Reranker-0.6B-4bit"
        )

        assert _is_causal_lm_reranker(snapshot)

    @pytest.mark.parametrize("raw", [b"{", b"\xff", b"null", b"[]"])
    def test_k2_detection_preserves_legacy_hf_cache_heuristics(self, tmp_path, raw):
        _, snapshot = self._make_hf_cache_entry(tmp_path, "mlx-community", "Model")
        (snapshot / "config.json").write_bytes(raw)
        (snapshot / "model.safetensors").write_bytes(b"fixture")
        assert _is_hf_cache_mlx_compatible(snapshot, "mlx-community/Model")
        if raw == b"{":
            assert "mlx-community--Model" in discover_models(tmp_path)

    def test_incomplete_k2_checkpoint_cannot_use_mlx_name_heuristic(self, tmp_path):
        _, snapshot = self._make_hf_cache_entry(tmp_path, "mlx-community", "K2")
        (snapshot / "config.json").write_text('{"model_type": "k2_horizon"}')
        (snapshot / "model.safetensors").write_bytes(b"fixture")
        (snapshot / "model.safetensors.index.json").write_text(
            '{"weight_map": {"weight": "missing.safetensors"}}'
        )
        assert not _is_hf_cache_mlx_compatible(snapshot, "mlx-community/K2")

    def test_hf_cache_bad_helper_schema_is_skipped(self, tmp_path):
        """A malformed helper-looking schema must not abort HF cache discovery."""
        _, snapshot = self._make_hf_cache_entry(tmp_path, "acme", "BadSchema")
        (snapshot / "config.json").write_text(
            json.dumps({"model_type": "qwen3", "architectures": 123})
        )
        (snapshot / "model.safetensors").write_bytes(b"0" * 1000)

        models = discover_models(tmp_path)
        assert models == {}

    @pytest.mark.parametrize(
        "config, discovered",
        [
            (
                {
                    "model_type": "deepseek_v41",
                    "omlx_deepseek_v41": {"version": 1, "preserve_mtp": True},
                },
                True,
            ),
            (
                {
                    "model_type": "deepseek_v41",
                    "quantization_config": {
                        "quant_method": "fp8",
                        "expert_dtype": "fp4",
                    },
                },
                True,
            ),
            # The bf16 source layout (the repo's own test fixture) loads too.
            ({"model_type": "deepseek_v41"}, True),
            # An unknown conversion version stays hidden.
            (
                {"model_type": "deepseek_v41", "omlx_deepseek_v41": {"version": 2}},
                False,
            ),
            # Community mlx_lm affine conversions declare their format in a
            # top-level quantization dict instead of the oMLX spec.
            (
                {
                    "model_type": "deepseek_v41",
                    "quantization": {"bits": 2, "group_size": 64, "mode": "affine"},
                },
                True,
            ),
            (
                {
                    "model_type": "deepseek_v41",
                    "quantization_config": {"quant_method": "fp8"},
                    "quantization": {"bits": 4, "group_size": 64, "mode": "affine"},
                },
                True,
            ),
            # A quantization declaration the V4.1 loader cannot read is refused
            # by this gate. (The generic MLX heuristics below can still admit a
            # real mlx_lm shard by metadata or repo name, so the gate is not the
            # only place loadability is decided.)
            (
                {
                    "model_type": "deepseek_v41",
                    "quantization": {"quant_method": "fp8"},
                },
                False,
            ),
            # The loader needs a group size as well as a width.
            (
                {
                    "model_type": "deepseek_v41",
                    "quantization": {"bits": 2, "mode": "affine"},
                },
                False,
            ),
            # A per-module override the loader would reject counts too.
            (
                {
                    "model_type": "deepseek_v41",
                    "quantization": {
                        "bits": 2,
                        "group_size": 64,
                        "mode": "affine",
                        "language_model.layers.0.attn.wq_a": {"mode": "mxfp4"},
                    },
                },
                False,
            ),
            # The loader reads the affine mode only, so a declared mxfp4/mxfp8
            # source — and a width that is not an integer — is refused here
            # rather than being admitted and then raising "Unsupported source
            # quantization mode" at load time.
            (
                {
                    "model_type": "deepseek_v41",
                    "quantization": {"bits": 4, "group_size": 64, "mode": "mxfp4"},
                },
                False,
            ),
            (
                {
                    "model_type": "deepseek_v41",
                    "quantization": {"bits": 8, "group_size": 32, "mode": "mxfp8"},
                },
                False,
            ),
            (
                {
                    "model_type": "deepseek_v41",
                    "quantization": {"bits": True, "group_size": 64, "mode": "affine"},
                },
                False,
            ),
            ({"model_type": "deepseek_v41", "quantization": "mlx"}, False),
            (
                {"model_type": "deepseek_v4", "omlx_deepseek_v41": {"version": 1}},
                False,
            ),
        ],
    )
    def test_hf_cache_deepseek_v41_loadable_layouts(self, tmp_path, config, discovered):
        """oMLX-converted and original V4.1 checkpoints need no MLX metadata."""
        repo = "Jundot/DeepSeek-V4.1-oQ3e-mtp"
        _, snapshot = self._make_hf_cache_entry(
            tmp_path, "Jundot", "DeepSeek-V4.1-oQ3e-mtp"
        )
        (snapshot / "config.json").write_text(json.dumps(config))
        (snapshot / "model-00001-of-00002.safetensors").write_bytes(b"0" * 64)
        (snapshot / "model-00002-of-00002.safetensors").write_bytes(b"0" * 64)
        assert _is_hf_cache_mlx_compatible(snapshot, repo) is discovered
        assert ("Jundot--DeepSeek-V4.1-oQ3e-mtp" in discover_models(tmp_path)) is (
            discovered
        )

    @pytest.mark.parametrize(
        "org, name, config, discovered",
        [
            (
                "thinkingmachines",
                "Inkling-2-Mini",
                {
                    "model_type": "inkling2_loop",
                    "quantization_config": {"quant_method": "modelopt"},
                },
                True,
            ),
            (
                "baidu",
                "ERNIE-5.5-Flash-Preview",
                {
                    "model_type": "ernie5_5_moe",
                    "quantization_config": {
                        "quant_method": "fp8",
                        "weight_block_size": [128, 128],
                    },
                },
                True,
            ),
            (
                "acme",
                "ERNIE-5.5-Channel-FP8",
                {
                    "model_type": "ernie5_5_moe",
                    "quantization_config": {
                        "quant_method": "fp8",
                        "weight_block_size": [1, 128],
                    },
                },
                False,
            ),
            (
                "tencent",
                "Hy4.1-flash-INT4",
                {
                    "model_type": "hy_v4_flash",
                    "quantization_config": {
                        "quant_method": "compressed-tensors",
                        "format": "mixed-precision",
                    },
                },
                True,
            ),
            (
                "tencent",
                "Hy4-FP8",
                {
                    "model_type": "hy_v4_vl",
                    "quantization_config": {
                        "quant_method": "compressed-tensors",
                        "format": "float-quantized",
                    },
                },
                True,
            ),
            ("tencent", "Hy4.1-flash", {"model_type": "hy_v4_flash"}, True),
            (
                "acme",
                "Hy4.1-flash-W4A16",
                {
                    "model_type": "hy_v4_flash",
                    "quantization_config": {
                        "quant_method": "compressed-tensors",
                        "format": "pack-quantized",
                    },
                },
                False,
            ),
            (
                "deepseek-ai",
                "DeepSeek-V4-Flash-DSpark",
                {
                    "model_type": "deepseek_v4",
                    "quantization_config": {
                        "quant_method": "fp8",
                        "weight_block_size": [128, 128],
                    },
                },
                False,
            ),
        ],
    )
    def test_hf_cache_repackable_release_needs_no_mlx_metadata(
        self, tmp_path, org, name, config, discovered
    ):
        _, snapshot = self._make_hf_cache_entry(tmp_path, org, name)
        (snapshot / "config.json").write_text(json.dumps(config))
        (snapshot / "model.safetensors").write_bytes(b"0" * 64)

        assert (f"{org}--{name}" in discover_models(tmp_path)) is discovered

    def test_hf_cache_mlx_metadata_is_discovered(self, tmp_path):
        """HF cache entries with safetensors format=mlx metadata are discovered."""
        np = pytest.importorskip("numpy")
        safetensors_numpy = pytest.importorskip("safetensors.numpy")

        entry, snapshot = self._make_hf_cache_entry(tmp_path, "acme", "PlainModel")
        (snapshot / "config.json").write_text(json.dumps({"model_type": "llama"}))
        safetensors_numpy.save_file(
            {"weight": np.zeros((1,), dtype=np.float32)},
            snapshot / "model.safetensors",
            metadata={"format": "mlx"},
        )

        models = discover_models(tmp_path)
        assert len(models) == 1
        assert "acme--PlainModel" in models
        assert models["acme--PlainModel"].source_repo_id == "acme/PlainModel"

    def test_hf_cache_dflash_draft_is_discovered(self, tmp_path):
        """HF cache DFlash draft checkpoints are discovered despite pt-format
        safetensors and a repo name with no 'mlx' token (#1643)."""
        np = pytest.importorskip("numpy")
        safetensors_numpy = pytest.importorskip("safetensors.numpy")

        entry, snapshot = self._make_hf_cache_entry(
            tmp_path, "z-lab", "Qwen3.6-27B-DFlash"
        )
        (snapshot / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "qwen3",
                    "architectures": ["DFlashDraftModel"],
                    "dflash_config": {},
                }
            )
        )
        # pt-format safetensors (NOT mlx) so only the DFlash architecture — not
        # safetensors metadata or the repo name — can qualify this entry.
        safetensors_numpy.save_file(
            {"weight": np.zeros((1,), dtype=np.float32)},
            snapshot / "model.safetensors",
            metadata={"format": "pt"},
        )

        models = discover_models(tmp_path)
        assert "z-lab--Qwen3.6-27B-DFlash" in models
        # The shared DiscoveredModel construction path must flag the draft as
        # a helper so it lands in the draft picker, not the chat-model list.
        assert models["z-lab--Qwen3.6-27B-DFlash"].is_helper is True

    def test_is_helper_checkpoint_on_disk_edge_cases(self, tmp_path):
        """The on-disk wrapper qualifies a drafter config and never raises on
        unreadable entries (it runs outside discover_models' per-model guard).

        Marker-family coverage lives in TestIsHelperModelConfig; this pins
        only the wrapper's own file-handling behavior.
        """
        draft = tmp_path / "draft"
        draft.mkdir()
        (draft / "config.json").write_text(
            json.dumps({"model_type": "qwen3", "architectures": ["DFlashDraftModel"]})
        )
        assert _is_helper_checkpoint(draft) is True

        # plain (non-draft) model config stays excluded
        plain = tmp_path / "plain"
        plain.mkdir()
        (plain / "config.json").write_text(
            json.dumps({"model_type": "llama", "architectures": ["LlamaForCausalLM"]})
        )
        assert _is_helper_checkpoint(plain) is False

        # no config.json at all
        empty = tmp_path / "empty"
        empty.mkdir()
        assert _is_helper_checkpoint(empty) is False

        # malformed JSON must not raise
        bad_json = tmp_path / "bad-json"
        bad_json.mkdir()
        (bad_json / "config.json").write_text("{not json")
        assert _is_helper_checkpoint(bad_json) is False

        # non-UTF-8 bytes must not raise: UnicodeDecodeError is a ValueError,
        # not a JSONDecodeError, and an escape here aborts the whole scan
        bad_bytes = tmp_path / "bad-bytes"
        bad_bytes.mkdir()
        (bad_bytes / "config.json").write_bytes(b'\xff\xfe{"a": 1}')
        assert _is_helper_checkpoint(bad_bytes) is False

        # valid JSON with an unexpected schema must not raise either
        bad_schema = tmp_path / "bad-schema"
        bad_schema.mkdir()
        (bad_schema / "config.json").write_text(
            json.dumps({"model_type": "qwen3", "architectures": 123})
        )
        assert _is_helper_checkpoint(bad_schema) is False

    def test_mixed_flat_and_hf_cache(self, tmp_path):
        """Mix of flat models and HF cache entries."""
        self._make_model(tmp_path / "mistral-7b")
        self._make_hf_cache_model(tmp_path, "mlx-community", "Qwen3-8B-4bit")

        models = discover_models(tmp_path)
        assert len(models) == 2
        assert "mistral-7b" in models
        assert "mlx-community--Qwen3-8B-4bit" in models

    def test_mixed_org_and_hf_cache(self, tmp_path):
        """Mix of org folders and HF cache entries."""
        self._make_model(tmp_path / "Qwen" / "Qwen3-8B", model_type="qwen2")
        self._make_hf_cache_model(tmp_path, "mlx-community", "Mistral-7B")

        models = discover_models(tmp_path)
        assert len(models) == 2
        assert "Qwen3-8B" in models
        assert "mlx-community--Mistral-7B" in models

    def test_hf_cache_does_not_fall_through_to_org_scan(self, tmp_path):
        """HF cache entries don't get scanned as org folders."""
        self._make_hf_cache_model(tmp_path, "mlx-community", "Qwen3-8B-4bit")

        models = discover_models(tmp_path)
        assert len(models) == 1
        assert "mlx-community--Qwen3-8B-4bit" in models


class TestTextOnlySizeEstimation:
    """Language-only size estimate for VLM-shaped checkpoints (#2385).

    Serving such a checkpoint via the text engine (force_lm or a
    model_type_override) drops the vision tower, so admission by the full
    file size over-charges by the vision weights."""

    _TENSORS = {
        "language_model.layers.0.w": ("F16", [1000, 256]),  # 512000 bytes
        "model.visual.blocks.0.w": ("F16", [100, 256]),  # 51200 bytes
        "vision_tower.patch.w": ("F16", [10, 256]),  # 5120 bytes
    }

    def test_vision_weight_bytes_from_headers(self, tmp_path):
        _write_safetensors(tmp_path / "model.safetensors", self._TENSORS)
        assert _vision_weight_bytes(tmp_path) == 51200 + 5120

    @pytest.mark.parametrize(
        "family,expected",
        [("muse_glimmer", 120), ("muse_spark", 28), ("mistral_large5", 28)],
    )
    def test_glimmer_vision_prefixes_are_scoped(self, tmp_path, family, expected):
        model = tmp_path / family
        model.mkdir()
        (model / "config.json").write_text(
            json.dumps({"model_type": family, "vision_config": {"hidden_size": 64}})
        )
        _write_safetensors(
            model / "model.safetensors",
            {
                "vision_tower.patch.w": ("F16", [10]),
                "model.vision_adapter.fc1.weight": ("F16", [20]),
                "vision_projection.weight": ("F16", [30]),
                "multi_modal_projector.weight": ("F16", [4]),
                "language_model.model.embed_tokens.weight": ("F16", [100]),
            },
        )
        entry = discover_models(tmp_path)[family]
        assert entry.estimated_size - entry.text_only_size == int(expected * 1.05)
        assert _vision_weight_bytes(model) == 28

    @pytest.mark.parametrize("text_only", [True, False])
    def test_glimmer_text_only_export_uses_vlm_engine(self, tmp_path, text_only):
        """A text-only export is an LLM entry served by the VLM engine."""
        model = tmp_path / "muse_glimmer"
        model.mkdir()
        config = {
            "model_type": "muse_glimmer",
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "text_config": {"hidden_size": 64},
        }
        if not text_only:
            config["vision_config"] = {"hidden_size": 64}
        (model / "config.json").write_text(json.dumps(config))
        _write_safetensors(
            model / "model.safetensors",
            {"model.embed_tokens.weight": ("F16", [100])},
        )
        entry = discover_models(tmp_path)["muse_glimmer"]
        assert entry.engine_type == "vlm"
        assert entry.model_type == ("llm" if text_only else "vlm")

    def test_text_only_estimate_subtracts_vision(self, tmp_path):
        _write_safetensors(tmp_path / "model.safetensors", self._TENSORS)
        full = estimate_model_size(tmp_path)
        text_only = estimate_text_only_model_size(tmp_path)
        assert text_only == full - int((51200 + 5120) * 1.05)
        assert 0 < text_only < full

    def test_text_only_estimate_ignores_consolidated_duplicate(self, tmp_path):
        _write_safetensors(tmp_path / "model.safetensors", self._TENSORS)
        _write_safetensors(tmp_path / "consolidated.safetensors", self._TENSORS)

        full = estimate_model_size(tmp_path)
        text_only = estimate_text_only_model_size(tmp_path)

        assert text_only == full - int((51200 + 5120) * 1.05)
        assert 0 < text_only < full

    def test_no_vision_weights_returns_zero(self, tmp_path):
        _write_safetensors(
            tmp_path / "model.safetensors",
            {"language_model.layers.0.w": ("F16", [1000, 256])},
        )
        assert estimate_text_only_model_size(tmp_path) == 0

    def test_corrupt_shard_returns_zero(self, tmp_path):
        (tmp_path / "model.safetensors").write_bytes(b"0" * 1024)
        assert estimate_text_only_model_size(tmp_path) == 0

    def test_discovery_populates_text_only_size_for_vlm(self, tmp_path):
        model = tmp_path / "qwen-vlm"
        model.mkdir()
        (model / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "qwen3_5_moe",
                    "architectures": ["Qwen3_5MoeForConditionalGeneration"],
                    "vision_config": {"depth": 2, "hidden_size": 64},
                    "text_config": {"hidden_size": 64},
                }
            )
        )
        _write_safetensors(model / "model.safetensors", self._TENSORS)

        models = discover_models(tmp_path)
        entry = models["qwen-vlm"]
        assert entry.model_type == "vlm"
        assert 0 < entry.text_only_size < entry.estimated_size

    def test_discovery_skips_text_only_size_for_llm(self, tmp_path):
        model = tmp_path / "plain-llm"
        model.mkdir()
        (model / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
        _write_safetensors(
            model / "model.safetensors",
            {"model.layers.0.w": ("F16", [1000, 256])},
        )

        models = discover_models(tmp_path)
        assert models["plain-llm"].text_only_size == 0


@pytest.mark.parametrize(
    "vision_layers, expected", [(32, "vlm"), (0, "llm"), (None, "llm")]
)
def test_deepseek_v4_flat_vision_config(tmp_path, vision_layers, expected):
    config = {
        "model_type": "deepseek_v4",
        "architectures": ["DeepseekV4ForCausalLM"],
    }
    if vision_layers is not None:
        config["vision_n_layers"] = vision_layers
    (tmp_path / "config.json").write_text(json.dumps(config))
    assert detect_model_type(tmp_path) == expected


QWEN_GGUF = {
    "general.architecture": "qwen35",
    "general.sampling.temp": 0.6,
    "general.sampling.top_k": 20,
    "qwen35.block_count": 65,
    "qwen35.nextn_predict_layers": 1,
    "qwen35.context_length": 262144,
    "qwen35.embedding_length": 5120,
    "qwen35.attention.head_count": 24,
    "qwen35.attention.head_count_kv": 4,
    "qwen35.attention.key_length": 256,
    "qwen35.full_attention_interval": 4,
    "tokenizer.ggml.tokens": ["a", "b", "c"],
    "tokenizer.chat_template": "{{ messages }}",
}
PROJECTOR_GGUF = {
    "general.architecture": "clip",
    "general.type": "mmproj",
    "clip.projector_type": "qwen3vl_merger",
}


class TestGgufDiscovery:

    def test_split_variant_with_separately_named_table(self, tmp_path, write_gguf):
        repo = tmp_path / "models" / "Vardaan97" / "Flash-Next-Splash-GGUF"
        prefix = "Qwen3.8-Flash-Next-UD-Q4_K_XL"
        names = [f"{prefix}-{index:05d}-of-00005.gguf" for index in range(1, 5)]
        names.append("Qwen3.8-Flash-Next-ple8-table-00005-of-00005.gguf")
        for name in reversed(names):
            write_gguf(repo / "Q4-PLE8" / name, {"general.architecture": "qwen4exp"})
        write_gguf(repo / "mmproj-BF16.gguf", PROJECTOR_GGUF)

        models = discover_models(tmp_path / "models", tmp_path / "gguf")

        assert set(models) == {f"{prefix}-Q4-PLE8"}
        model = models[f"{prefix}-Q4-PLE8"]
        info = gguf.source_info(model.model_path)
        assert info["source_parts"] == [f"Q4-PLE8/{name}" for name in names]
        assert info["projectors"] == ["mmproj-BF16.gguf"]
        for name in names:
            assert (
                Path(model.model_path) / "split" / name
            ).resolve() == repo / "Q4-PLE8" / name

    @pytest.mark.parametrize(
        "names",
        [
            ["Flash-Next-body-00001-of-00002.gguf"],
            [
                "Flash-Next-body-00001-of-00002.gguf",
                "Other-body-00001-of-00002.gguf",
                "Flash-Next-ple8-table-00002-of-00002.gguf",
            ],
        ],
        ids=["missing", "duplicate"],
    )
    def test_mixed_prefix_split_needs_one_complete_set(
        self, tmp_path, write_gguf, names
    ):
        repo = tmp_path / "models" / "repo"
        for name in names:
            write_gguf(repo / "Q4-PLE8" / name, {"general.architecture": "qwen4exp"})
        assert gguf.find_models(repo) == []
        assert discover_models(tmp_path / "models", tmp_path / "gguf") == {}

    def test_repository_name_ending_in_ple_is_not_a_variant(self, tmp_path, write_gguf):
        repo = tmp_path / "models" / "owner" / "Qwen3.8-Flash-Next-PLE8"
        for part in (1, 2):
            write_gguf(repo / f"Flash-Next-Q4-{part:05d}-of-00002.gguf", QWEN_GGUF)
        write_gguf(repo / "mmproj-BF16.gguf", PROJECTOR_GGUF)
        models = discover_models(tmp_path / "models", tmp_path / "gguf")
        assert set(models) == {"Flash-Next-Q4"}
        info = gguf.source_info(models["Flash-Next-Q4"].model_path)
        assert info["directory"] == str(repo)
        assert info["projectors"] == ["mmproj-BF16.gguf"]

    @pytest.mark.parametrize(
        "parts, complete",
        [
            ([(1, 2), (2, 2)], True),
            ([(1, 2)], False),
            ([(1, 2), (3, 2)], False),
            ([(1, 2), (2, 3)], False),
        ],
    )
    def test_split_variant_requires_every_part(
        self, tmp_path, write_gguf, parts, complete
    ):
        repo = tmp_path / "models" / "ISTA-DASLab" / "Flash-Next-GGUF"
        for index, count in parts:
            part = write_gguf(
                repo / "Q2_0" / f"Flash-Next-Q2_0-{index:05d}-of-{count:05d}.gguf",
                {"general.architecture": "qwen4exp"},
            )
            # AppleDouble sidecar an exFAT or SMB volume keeps beside each file.
            (part.parent / f"._{part.name}").write_bytes(b"\0" * 8)
        write_gguf(repo / "MTP" / "draft.gguf", {})
        write_gguf(repo / "other" / "Flash-Next-Q2_0-00001-of-00001.gguf", {})
        write_gguf(repo / "mmproj-BF16.gguf", PROJECTOR_GGUF)

        models = discover_models(tmp_path / "models", tmp_path / "gguf")

        assert set(models) == ({"Flash-Next-Q2_0"} if complete else set())
        assert [model.model_id for model in gguf.find_models(repo)] == (
            ["Flash-Next-Q2_0"] if complete else []
        )
        if complete:
            model = models["Flash-Next-Q2_0"]
            info = gguf.source_info(model.model_path)
            assert info["directory"] == str(repo)
            assert info["source_parts"] == [
                f"Q2_0/Flash-Next-Q2_0-{part:05d}-of-00002.gguf" for part in (1, 2)
            ]
            assert info["projectors"] == ["mmproj-BF16.gguf"]

    def test_split_variant_beside_a_checkpoint_stays_in_its_org_folder(
        self, tmp_path, write_gguf
    ):
        org = tmp_path / "models" / "unsloth"
        for part in (1, 2):
            write_gguf(
                org / "UD-Q4_K_XL" / f"Q-UD-Q4_K_XL-{part:05d}-of-00002.gguf",
                QWEN_GGUF,
            )
        (org / "Tiny-4bit").mkdir()
        (org / "Tiny-4bit" / "config.json").write_text('{"model_type": "llama"}')
        (org / "Tiny-4bit" / "model.safetensors").write_bytes(b"0" * 1000)

        models = discover_models(tmp_path / "models", tmp_path / "gguf")

        assert sorted(models) == ["Q-UD-Q4_K_XL", "Tiny-4bit"]

    def test_split_variant_projector_inside_the_variant_folder(
        self, tmp_path, write_gguf
    ):
        org = tmp_path / "models" / "unsloth"
        for variant in ("Q8_0", "UD-Q4_K_XL"):
            for part in (1, 2):
                write_gguf(
                    org / variant / f"Q-{variant}-{part:05d}-of-00002.gguf",
                    QWEN_GGUF,
                )
            write_gguf(org / variant / "mmproj-BF16.gguf", PROJECTOR_GGUF)
        write_gguf(org / "Text-Q4_K_M.gguf", QWEN_GGUF)

        models = discover_models(tmp_path / "models", tmp_path / "gguf")

        assert {
            model_id: [path.resolve() for path in Path(info.model_path).glob("mmproj*")]
            for model_id, info in models.items()
        } == {
            "Q-Q8_0": [(org / "Q8_0" / "mmproj-BF16.gguf").resolve()],
            "Q-UD-Q4_K_XL": [(org / "UD-Q4_K_XL" / "mmproj-BF16.gguf").resolve()],
            "Text-Q4_K_M": [],
        }

    def test_gguf_folder_lists_one_model_per_gguf(self, tmp_path, write_gguf):
        models_dir = tmp_path / "models"
        repo = models_dir / "unsloth" / "Q-GGUF"
        write_gguf(repo / "Q-UD-Q4_K_M.gguf", QWEN_GGUF, size=4000)
        write_gguf(repo / "Q-Q8_0.gguf", QWEN_GGUF, size=8000)
        write_gguf(repo / "Q-BF16-00001-of-00002.gguf", QWEN_GGUF, size=9000)
        write_gguf(repo / "Q-BF16-00002-of-00002.gguf", {}, size=9000)
        write_gguf(repo / "X-00001-of-00003.gguf", QWEN_GGUF)
        write_gguf(repo / "mmproj-F16.gguf", PROJECTOR_GGUF, size=500)
        write_gguf(repo / "mmproj-BF16.gguf", PROJECTOR_GGUF, size=500)
        write_gguf(repo / "imatrix_unsloth.gguf", {"general.type": "imatrix"})
        write_gguf(repo / "MTP" / "mtp-Q.gguf", QWEN_GGUF)
        # GGUF repos ship a config.json without the safetensors it describes.
        (repo / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}))
        gguf_root = tmp_path / "base" / "gguf"

        models = discover_models(models_dir, gguf_root)

        assert sorted(models) == ["Q-BF16", "Q-Q8_0", "Q-UD-Q4_K_M"]
        model = models["Q-UD-Q4_K_M"]
        assert (model.model_format, model.engine_type, model.config_model_type) == (
            "gguf",
            "vlm",
            "qwen3_5",
        )
        assert model.source_path == str(repo / "Q-UD-Q4_K_M.gguf")
        assert model.source_repo_id == "unsloth/Q-GGUF"
        name = model_display_name(
            model.model_id,
            model.model_path,
            [models_dir],
            source_path=model.source_path,
        )
        assert name == "unsloth/Q-UD-Q4_K_M"
        assert model.estimated_size == 4000 + 500
        assert models["Q-BF16"].estimated_size == 18000 + 500
        folder = Path(model.model_path)
        assert folder.parent == gguf_root
        config = json.loads((folder / "config.json").read_text())
        assert config["text_config"]["num_hidden_layers"] == 64
        assert config["text_config"]["vocab_size"] == 3
        assert config["vision_config"]["projector_type"] == "qwen3vl_merger"
        links = sorted(path.name for path in folder.iterdir() if path.is_symlink())
        assert links == ["Q-UD-Q4_K_M.gguf", "mmproj-BF16.gguf", "mmproj-F16.gguf"]
        generation = json.loads((folder / "generation_config.json").read_text())
        assert generation == {"temperature": 0.6, "top_k": 20}

        # Without a folder root GGUF repos are skipped, never taken for checkpoints.
        assert discover_models(models_dir) == {}

    def test_hf_cache_gguf_of_any_architecture(self, tmp_path, write_gguf):
        hub = tmp_path / "hub"
        repo = hub / "models--bartowski--Llama-GGUF"
        (repo / "refs").mkdir(parents=True)
        (repo / "refs" / "main").write_text("c" * 40)
        snapshot = repo / "snapshots" / ("c" * 40)
        snapshot.mkdir(parents=True)
        blob = write_gguf(repo / "blobs" / "abc", {"general.architecture": "llama"})
        (snapshot / "Llama-Q4_K_M.gguf").symlink_to(blob)

        models = discover_models(hub, tmp_path / "gguf")

        model = models["Llama-Q4_K_M"]
        assert (model.source_type, model.source_repo_id) == (
            "hf_cache",
            "bartowski/Llama-GGUF",
        )
        # Named <owner>/<file>: the repo holds other GGUFs too.
        name = model_display_name(
            model.model_id,
            model.model_path,
            [hub],
            source_repo_id=model.source_repo_id,
            source_path=model.source_path,
        )
        assert name == "bartowski/Llama-Q4_K_M"
        assert (model.model_type, model.config_model_type) == ("llm", "llama")
        link = Path(model.model_path) / "Llama-Q4_K_M.gguf"
        assert link.resolve() == blob.resolve()


def test_splash_package_is_skipped_with_its_replacement(tmp_path, caplog):
    package = tmp_path / "incoai" / "Qwen3.8-27B-Splash"
    (package / "tokenizer").mkdir(parents=True)
    (package / "tokenizer" / "config.json").write_text("{}")
    manifest = {"format": {"name": "splash-packed-q4"}, "model": "Qwen3.8-27B"}
    (package / "manifest.json").write_text(json.dumps(manifest))

    assert discover_models(tmp_path, tmp_path / "gguf") == {}
    assert "mlx-community/Qwen3.8-27B-4bit holds the same weights" in caplog.text
