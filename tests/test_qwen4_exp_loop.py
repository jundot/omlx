# SPDX-License-Identifier: Apache-2.0
"""Tests for Looped-Qwen4 recurrent-depth sidecar support in oMLX.

Verifies:
1. loop_config validation in TextConfig (boundaries, block alignment, num_passes).
2. Sidecar manifest detection (configure_loop_runtime).
3. LoopBridge schedule generation (prelude/core/coda).
4. Visit-aware cache construction (make_cache length matches schedule).
5. T=1 parity: looped schedule with num_passes=1 produces the same layer
   visit order as stock (bitwise parity gate for the first PR).
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("mlx.core")

from omlx.patches import mlx_vlm_qwen4_exp_compat as compat


@pytest.fixture(autouse=True)
def _vendored_qwen4():
    compat.apply_mlx_vlm_qwen4_exp_compat_patch()


def _tiny_text_config(**overrides):
    """Minimal Qwen4-Exp text config for testing (4 layers, 2 macro-blocks)."""
    from mlx_vlm.models import qwen4_exp

    defaults = dict(
        model_type="qwen4_exp_text",
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=3,
        num_experts=4,
        num_experts_per_tok=2,
        shared_expert_intermediate_size=16,
        moe_intermediate_size=16,
        rms_norm_eps=1e-6,
        vocab_size=64,
        num_key_value_heads=2,
        max_position_embeddings=128,
        hc_count=2,
        hc_lowrank=8,
        head_dim=8,
        layer_types=["linear_attention", "linear_attention", "qwen_sparse_attention", "linear_attention"],
        full_attention_interval=2,
        ple_layer_ids=[],
        ple_embed_dim=32,
        ple_conv_kernel_size=3,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=17,
        make_ngram_vocab_size_divisible_by=4,
        split_ngram_parts=4,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=8,
        indexer_budget=8,
        indexer_compress_ratio=2,
        eos_token_id=1,
        rope_parameters={
            "rope_type": "default",
            "mrope_section": [2, 1, 1],
            "rope_theta": 10_000,
            "partial_rotary_factor": 1.0,
        },
    )
    defaults.update(overrides)
    return qwen4_exp.TextConfig(**defaults)


class TestLoopConfigValidation:
    def test_stock_config_has_no_loop(self):
        cfg = _tiny_text_config()
        assert cfg.loop_config is None

    def test_valid_loop_config(self):
        cfg = _tiny_text_config(
            loop_config={"core_start": 0, "core_end": 2, "num_passes": 3}
        )
        assert cfg.loop_config["core_start"] == 0
        assert cfg.loop_config["core_end"] == 2
        assert cfg.loop_config["num_passes"] == 3

    def test_core_out_of_range_rejected(self):
        with pytest.raises(ValueError, match="outside"):
            _tiny_text_config(
                loop_config={"core_start": 0, "core_end": 99, "num_passes": 2}
            )

    def test_core_not_aligned_to_block_rejected(self):
        # full_attention_interval=2, so core must start/end on even boundaries.
        with pytest.raises(ValueError, match="block boundaries"):
            _tiny_text_config(
                loop_config={"core_start": 1, "core_end": 3, "num_passes": 2}
            )

    def test_num_passes_zero_rejected(self):
        with pytest.raises(ValueError, match="num_passes must be >= 1"):
            _tiny_text_config(
                loop_config={"core_start": 0, "core_end": 2, "num_passes": 0}
            )

    def test_core_start_ge_end_rejected(self):
        with pytest.raises(ValueError, match="outside"):
            _tiny_text_config(
                loop_config={"core_start": 2, "core_end": 0, "num_passes": 2}
            )


class TestSidecarDetection:
    def test_no_sidecar_returns_none(self, tmp_path):
        from mlx_vlm.models.qwen4_exp.language import configure_loop_runtime

        result = configure_loop_runtime(tmp_path)
        assert result is None

    def test_sidecar_detected(self, tmp_path):
        from mlx_vlm.models.qwen4_exp.language import configure_loop_runtime

        loop_dir = tmp_path / "loop"
        loop_dir.mkdir()
        manifest = {
            "format": "mlx_serve_looped_qwen4_exp_v1",
            "core_start": 0,
            "core_end": 2,
            "num_passes": 3,
            "max_trained_passes": 3,
            "mixer_layers": [1],
            "s_hat_mode": "rms_match",
            "delta_rms_match": True,
            "strip_zero_loras": True,
        }
        (loop_dir / "loop_adapter_mlx.json").write_text(json.dumps(manifest))
        # Create a dummy safetensors file (content doesn't matter for detection)
        (loop_dir / "loop_adapter_mlx.safetensors").write_bytes(b"\x00" * 64)

        result = configure_loop_runtime(tmp_path)
        assert result is not None
        assert result["core_start"] == 0
        assert result["core_end"] == 2
        assert result["num_passes"] == 3

    def test_unknown_format_skipped(self, tmp_path):
        from mlx_vlm.models.qwen4_exp.language import configure_loop_runtime

        loop_dir = tmp_path / "loop"
        loop_dir.mkdir()
        manifest = {"format": "unknown_format_v99", "core_start": 0, "core_end": 2}
        (loop_dir / "loop_adapter_mlx.json").write_text(json.dumps(manifest))
        (loop_dir / "loop_adapter_mlx.safetensors").write_bytes(b"\x00" * 64)

        result = configure_loop_runtime(tmp_path)
        assert result is None

    def test_missing_safetensors_skipped(self, tmp_path):
        from mlx_vlm.models.qwen4_exp.language import configure_loop_runtime

        loop_dir = tmp_path / "loop"
        loop_dir.mkdir()
        manifest = {
            "format": "mlx_serve_looped_qwen4_exp_v1",
            "core_start": 0,
            "core_end": 2,
            "num_passes": 2,
        }
        (loop_dir / "loop_adapter_mlx.json").write_text(json.dumps(manifest))
        # No .safetensors file

        result = configure_loop_runtime(tmp_path)
        assert result is None


class TestLoopBridgeSchedule:
    def test_schedule_prelude_core_coda(self):
        from omlx.patches.mlx_vlm_qwen4_exp_compat.loop_bridge import LoopBridge

        config = SimpleNamespace(hc_count=2, hidden_size=32, num_hidden_layers=4)
        manifest = {
            "core_start": 0,
            "core_end": 2,
            "num_passes": 3,
            "mixer_layers": [1],
            "s_hat_mode": "rms_match",
            "delta_rms_match": True,
        }
        bridge = LoopBridge(config, manifest)
        bridge.set_num_layers(4)
        schedule = bridge.layer_schedule()

        # Prelude: layers 0..0 (core_start=0, so no prelude)
        # Core: layers 0..1 repeated 3 times
        # Coda: layers 2..3 (single pass)
        expected = [
            (0, 0), (1, 0),  # pass 0
            (0, 1), (1, 1),  # pass 1
            (0, 2), (1, 2),  # pass 2
            (2, 0), (3, 0),  # coda
        ]
        assert schedule == expected

    def test_schedule_with_prelude(self):
        from omlx.patches.mlx_vlm_qwen4_exp_compat.loop_bridge import LoopBridge

        config = SimpleNamespace(hc_count=2, hidden_size=32, num_hidden_layers=6)
        manifest = {
            "core_start": 2,
            "core_end": 4,
            "num_passes": 2,
            "mixer_layers": [3],
        }
        bridge = LoopBridge(config, manifest)
        bridge.set_num_layers(6)
        schedule = bridge.layer_schedule()

        expected = [
            (0, 0), (1, 0),       # prelude
            (2, 0), (3, 0),       # core pass 0
            (2, 1), (3, 1),       # core pass 1
            (4, 0), (5, 0),       # coda
        ]
        assert schedule == expected

    def test_t1_schedule_matches_stock(self):
        """T=1 with loop_config produces the same visit order as stock layers."""
        from omlx.patches.mlx_vlm_qwen4_exp_compat.loop_bridge import LoopBridge

        config = SimpleNamespace(hc_count=2, hidden_size=32, num_hidden_layers=4)
        manifest = {
            "core_start": 0,
            "core_end": 2,
            "num_passes": 1,
            "mixer_layers": [1],
        }
        bridge = LoopBridge(config, manifest)
        bridge.set_num_layers(4)
        schedule = bridge.layer_schedule()

        # With T=1, every layer is visited exactly once in order.
        stock_order = [(i, 0) for i in range(4)]
        assert schedule == stock_order


class TestVisitAwareCache:
    def test_make_cache_length_matches_schedule(self):
        """make_cache() returns one entry per visit when looped."""
        compat.apply_mlx_vlm_qwen4_exp_compat_patch()
        from mlx_vlm.models.qwen4_exp.language import LanguageModel

        config = _tiny_text_config(
            loop_config={"core_start": 0, "core_end": 2, "num_passes": 2}
        )
        # Build a minimal config object for LanguageModel
        model_config = SimpleNamespace(
            text_config=config,
            vision_config=None,
        )
        model = LanguageModel(config, model_config)
        caches = model.make_cache()

        # Schedule: (0,0),(1,0),(0,1),(1,1),(2,0),(3,0) = 6 visits
        assert len(caches) == 6

    def test_make_cache_stock_length(self):
        """make_cache() returns one entry per layer when stock."""
        compat.apply_mlx_vlm_qwen4_exp_compat_patch()
        from mlx_vlm.models.qwen4_exp.language import LanguageModel

        config = _tiny_text_config()  # no loop_config
        model_config = SimpleNamespace(
            text_config=config,
            vision_config=None,
        )
        model = LanguageModel(config, model_config)
        caches = model.make_cache()

        # 4 layers = 4 cache entries
        assert len(caches) == 4
