# SPDX-License-Identifier: Apache-2.0
"""Tests for the OQManager admin component."""

import json
import shutil
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest

import omlx.admin.routes as admin_routes
from omlx.admin import oq_manager
from omlx.admin.oq_manager import OQManager, QuantStatus, QuantTask
from omlx.model_settings import ModelSettings, ModelSettingsManager


@pytest.fixture
def fp_model_dir(tmp_path):
    """One directory with a full-precision (quantizable) source model."""
    d = tmp_path / "models1"
    d.mkdir()
    model = d / "Llama-3B"
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps(
            {
                "model_type": "llama",
                "num_hidden_layers": 32,
            }
        )
    )
    (model / "model.safetensors").write_bytes(b"\x00" * 4096)
    return d


@pytest.fixture
def second_fp_model_dir(tmp_path):
    """A second directory holding a different full-precision model."""
    d = tmp_path / "models2"
    d.mkdir()
    model = d / "Qwen-7B"
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen2",
                "num_hidden_layers": 28,
            }
        )
    )
    (model / "model.safetensors").write_bytes(b"\x00" * 4096)
    return d


class TestOQManagerUpdateModelDirs:
    @pytest.mark.asyncio
    async def test_picks_up_added_dir(self, fp_model_dir, second_fp_model_dir):
        # Mirrors the real Settings UI flow: server starts with one model
        # directory, the user adds a second one at runtime via Settings, and
        # _apply_model_dirs_runtime calls update_model_dirs(). Without that
        # call, models in the newly added directory never show up in the oQ
        # Quantization "Source Model" dropdown.
        manager = OQManager(model_dirs=[str(fp_model_dir)])
        source_before, _ = await manager.list_quantizable_models()
        names_before = {m["name"] for m in source_before}
        assert "Llama-3B" in names_before
        assert "Qwen-7B" not in names_before

        manager.update_model_dirs([str(fp_model_dir), str(second_fp_model_dir)])

        source_after, _ = await manager.list_quantizable_models()
        names_after = {m["name"] for m in source_after}
        assert "Llama-3B" in names_after
        assert "Qwen-7B" in names_after

    def test_output_dir_tracks_primary_dir(self, fp_model_dir, second_fp_model_dir):
        # Output is always written to the primary (first) directory.
        manager = OQManager(model_dirs=[str(fp_model_dir)])
        assert manager._output_dir == fp_model_dir

        manager.update_model_dirs([str(second_fp_model_dir), str(fp_model_dir)])
        assert manager._output_dir == second_fp_model_dir


class TestOQManagerMxfp8Discovery:
    @pytest.mark.asyncio
    async def test_mxfp8_source_is_available_for_quantization(self, tmp_path):
        root = tmp_path / "models"
        root.mkdir()
        model = root / "MiniMax-M3-MXFP8"
        model.mkdir()
        (model / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "minimax_m3_vl",
                    "text_config": {
                        "num_hidden_layers": 60,
                        "num_local_experts": 128,
                        "num_mtp_modules": 1,
                    },
                    "vision_config": {"num_hidden_layers": 32},
                    "quantization_config": {
                        "quant_method": "mxfp8",
                        "activation_scheme": "dynamic",
                        "weight_block_size": [1, 32],
                    },
                }
            ),
            encoding="utf-8",
        )
        (model / "model.safetensors").write_bytes(b"\x00" * 4096)

        manager = OQManager(model_dirs=[str(root)])
        source_models, all_models = await manager.list_quantizable_models()

        assert [entry["name"] for entry in source_models] == ["MiniMax-M3-MXFP8"]
        assert source_models[0]["is_quantized"] is False
        assert source_models[0]["is_vlm"] is True
        # The published checkpoint advertises this training metadata but has
        # no MTP/nextn tensors, so it must not offer fake MTP preservation.
        assert source_models[0]["has_mtp_heads"] is False
        assert source_models[0]["num_layers"] == 60
        assert [entry["name"] for entry in all_models] == ["MiniMax-M3-MXFP8"]


class TestOQManagerMtpDetection:
    def _write_model(self, root, name, *, index_weight_map=None):
        model = root / name
        model.mkdir()
        (model / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "qwen3_5",
                    "text_config": {
                        "model_type": "qwen3_5_text",
                        "num_hidden_layers": 32,
                        "mtp_num_hidden_layers": 1,
                    },
                }
            )
        )
        (model / "model.safetensors").write_bytes(b"\x00" * 4096)
        if index_weight_map is not None:
            (model / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "metadata": {},
                        "weight_map": index_weight_map,
                    }
                )
            )
        return model

    @pytest.mark.asyncio
    async def test_config_only_mtp_is_not_reported_as_preservable(self, tmp_path):
        root = tmp_path / "models"
        root.mkdir()
        self._write_model(root, "QwenPawLike")

        manager = OQManager(model_dirs=[str(root)])
        source_models, _ = await manager.list_quantizable_models()

        [model] = source_models
        assert model["has_mtp_heads"] is False

    @pytest.mark.asyncio
    async def test_mtp_weight_index_is_reported_as_preservable(self, tmp_path):
        root = tmp_path / "models"
        root.mkdir()
        self._write_model(
            root,
            "QwenMtp",
            index_weight_map={
                "language_model.mtp.fc.weight": "model.safetensors",
            },
        )

        manager = OQManager(model_dirs=[str(root)])
        source_models, _ = await manager.list_quantizable_models()

        [model] = source_models
        assert model["has_mtp_heads"] is True

    @pytest.mark.asyncio
    async def test_inkling_mtp_config_is_reported_as_preservable(self, tmp_path):
        root = tmp_path / "models"
        root.mkdir()
        model = root / "Inkling-Small"
        model.mkdir()
        (model / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "inkling_mm_model",
                    "text_config": {
                        "hidden_size": 4096,
                        "num_hidden_layers": 42,
                    },
                    "vision_config": {},
                    "mtp_config": {"num_nextn_predict_layers": 8},
                }
            )
        )
        (model / "model.safetensors").write_bytes(b"\x00" * 4096)
        (model / "mtp.safetensors").write_bytes(b"\x00" * 4096)
        (model / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "metadata": {},
                    "weight_map": {
                        "model.mtp.layers.0.input_proj.weight": "mtp.safetensors",
                    },
                }
            )
        )

        manager = OQManager(model_dirs=[str(root)])
        source_models, _ = await manager.list_quantizable_models()

        [model_info] = source_models
        assert model_info["has_mtp_heads"] is True

    @pytest.mark.asyncio
    @pytest.mark.parametrize("with_sidecar", [True, False])
    async def test_inkling2_bundled_dspark_is_distinct_from_mtp(
        self, tmp_path, with_sidecar
    ):
        model = self._write_model(
            tmp_path,
            "Inkling-2-Mini",
            index_weight_map={"model.embed_tokens.weight": "model.safetensors"},
        )
        (model / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "inkling2_loop",
                    "text_config": {
                        "num_hidden_layers": 24,
                        "loop_config": {
                            "core_start": 6,
                            "core_end": 18,
                            "num_passes": 3,
                        },
                    },
                    "mtp_config": {
                        "num_hidden_layers": 3,
                        "markov_head_type": "rnn_hidden",
                        "target_layer_ids": [5, 23, 41, 48],
                    },
                    "quantization_config": {"quant_method": "modelopt"},
                }
            )
        )
        if with_sidecar:
            (model / "mtp.safetensors").write_bytes(b"\x00" * 4096)

        source_models, _ = await OQManager(
            model_dirs=[str(tmp_path)]
        ).list_quantizable_models()

        [source] = source_models
        assert source["has_bundled_dspark"] is with_sidecar
        assert source["has_mtp_heads"] is False

    @pytest.mark.asyncio
    async def test_start_quantization_disables_preserve_mtp_without_weights(
        self, tmp_path, monkeypatch
    ):
        root = tmp_path / "models"
        root.mkdir()
        self._write_model(root, "QwenPawLike")

        manager = OQManager(model_dirs=[str(root)])

        async def _noop_run(task_id):
            return None

        monkeypatch.setattr(manager, "_run_quantization", _noop_run)

        task = await manager.start_quantization(
            str(root / "QwenPawLike"),
            4,
            preserve_mtp=True,
        )
        await manager._active_tasks[task.task_id]

        assert task.preserve_mtp is False
        assert task.output_name == "QwenPawLike-oQ4"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("head_type", "text_only", "expected"),
        [
            ("rnn_hidden", False, "Inkling-2-Mini-oQ4-mtp"),
            ("rnn_hidden", True, "Inkling-2-Mini-oQ4-mtp"),
            ("other", False, "Inkling-2-Mini-oQ4"),
        ],
    )
    async def test_start_quantization_names_bundled_dspark_build_mtp(
        self, tmp_path, monkeypatch, head_type, text_only, expected
    ):
        root = tmp_path / "models"
        root.mkdir()
        model = self._write_model(root, "Inkling-2-Mini")
        (model / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "inkling2_loop",
                    "text_config": {"num_hidden_layers": 24},
                    "mtp_config": {
                        "num_hidden_layers": 3,
                        "markov_head_type": head_type,
                    },
                }
            )
        )
        (model / "mtp.safetensors").write_bytes(b"\x00" * 4096)

        manager = OQManager(model_dirs=[str(root)])

        async def _noop_run(task_id):
            return None

        monkeypatch.setattr(manager, "_run_quantization", _noop_run)

        task = await manager.start_quantization(str(model), 4, text_only=text_only)
        await manager._active_tasks[task.task_id]

        assert task.output_name == expected
        assert task.preserve_mtp is False

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("text_only", "expected"),
        [
            (False, "MiniMax-M3.1-Flash-oQ4-mtp"),
            (True, "MiniMax-M3.1-Flash-oQ4"),
        ],
    )
    async def test_start_quantization_names_minimax_dspark_build_mtp(
        self, tmp_path, monkeypatch, text_only, expected
    ):
        root = tmp_path / "models"
        root.mkdir()
        model = self._write_model(root, "MiniMax-M3.1-Flash")
        (model / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "minimax_m3_vl",
                    "text_config": {"num_hidden_layers": 4},
                }
            )
        )
        draft = model / "dspark"
        draft.mkdir()
        (draft / "config.json").write_text(
            json.dumps({"architectures": ["DSparkMiniMaxDraftModel"]})
        )
        (draft / "model.safetensors").write_bytes(b"\x00" * 4096)

        manager = OQManager(model_dirs=[str(root)])

        async def _noop_run(task_id):
            return None

        monkeypatch.setattr(manager, "_run_quantization", _noop_run)

        task = await manager.start_quantization(str(model), 4, text_only=text_only)
        await manager._active_tasks[task.task_id]

        assert task.output_name == expected
        assert task.preserve_mtp is False


class TestOQManagerAssistantCombine:
    """Gemma 4 assistant MTP combine wiring through start/run."""

    def _write_gemma4_base(self, root):
        model = root / "gemma-4-test"
        model.mkdir()
        (model / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "gemma4",
                    "vision_config": {},
                    "text_config": {"model_type": "gemma4_text", "hidden_size": 24},
                }
            )
        )
        (model / "model.safetensors").write_bytes(b"\x00" * 4096)
        return model

    def _write_assistant(self, root, backbone_hidden=24):
        model = root / "gemma-4-test-assistant"
        model.mkdir()
        (model / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "gemma4_assistant",
                    "backbone_hidden_size": backbone_hidden,
                    "text_config": {
                        "model_type": "gemma4_text",
                        "num_hidden_layers": 4,
                    },
                }
            )
        )
        (model / "model.safetensors").write_bytes(b"\x00" * 512)
        return model

    @pytest.mark.asyncio
    async def test_start_names_output_with_mtp_suffix(self, tmp_path, monkeypatch):
        root = tmp_path / "models"
        root.mkdir()
        base = self._write_gemma4_base(root)
        assistant = self._write_assistant(root)

        manager = OQManager(model_dirs=[str(root)])

        async def _noop_run(task_id):
            return None

        monkeypatch.setattr(manager, "_run_quantization", _noop_run)

        task = await manager.start_quantization(
            str(base),
            4,
            mtp_assistant_model_path=str(assistant),
        )
        await manager._active_tasks[task.task_id]

        assert task.output_name == "gemma-4-test-oQ4-mtp"
        assert task.mtp_assistant_model_path == str(assistant)

    @pytest.mark.asyncio
    async def test_start_rejects_mismatched_assistant(self, tmp_path):
        root = tmp_path / "models"
        root.mkdir()
        base = self._write_gemma4_base(root)
        assistant = self._write_assistant(root, backbone_hidden=32)

        manager = OQManager(model_dirs=[str(root)])

        with pytest.raises(ValueError, match="backbone_hidden_size"):
            await manager.start_quantization(
                str(base),
                4,
                mtp_assistant_model_path=str(assistant),
            )
        assert manager._tasks == {}

    @pytest.mark.asyncio
    async def test_run_invokes_combine_after_quantization(self, tmp_path, monkeypatch):
        root = tmp_path / "models"
        root.mkdir()
        base = self._write_gemma4_base(root)
        assistant = self._write_assistant(root)

        manager = OQManager(model_dirs=[str(root)])

        def _fake_quantize(model_path, output_path, *args, **kwargs):
            from pathlib import Path

            Path(output_path).mkdir(parents=True)

        combine_calls = []
        monkeypatch.setattr("omlx.oq.quantize_oq_streaming", _fake_quantize)
        monkeypatch.setattr(
            "omlx.oq.combine_mtp_into_output",
            lambda out, asst: combine_calls.append((out, asst)),
        )

        task = await manager.start_quantization(
            str(base),
            4,
            mtp_assistant_model_path=str(assistant),
        )
        await manager._active_tasks[task.task_id]

        assert task.status is QuantStatus.COMPLETED
        assert combine_calls == [(task.output_path, str(assistant))]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("fails", [False, True])
    async def test_finished_task_releases_mlx_buffers(
        self, fp_model_dir, monkeypatch, fails
    ):
        weights = []
        held_at_clear = []

        def _fake_quantize(model_path, output_path, *args, **kwargs):
            model = set()
            weights.append(weakref.ref(model))
            Path(output_path).mkdir(parents=True)
            if fails:
                raise RuntimeError("calibration failed")

        monkeypatch.setattr("omlx.oq.quantize_oq_streaming", _fake_quantize)
        monkeypatch.setattr(oq_manager.logger, "exception", lambda *args: None)
        monkeypatch.setattr(oq_manager.mx, "synchronize", lambda: None)
        monkeypatch.setattr(
            oq_manager.mx,
            "clear_cache",
            lambda: held_at_clear.extend(ref() is not None for ref in weights),
        )

        manager = OQManager(model_dirs=[str(fp_model_dir)])
        task = await manager.start_quantization(str(fp_model_dir / "Llama-3B"), 4)
        await manager._active_tasks[task.task_id]

        assert task.status is (QuantStatus.FAILED if fails else QuantStatus.COMPLETED)
        assert held_at_clear == [False]

    @pytest.mark.asyncio
    async def test_run_dispatches_gemma4_assistant_to_legacy_combine(
        self, tmp_path, monkeypatch
    ):
        # The real dispatcher must route a gemma4_assistant donor to the
        # legacy assistant merge.
        root = tmp_path / "models"
        root.mkdir()
        base = self._write_gemma4_base(root)
        assistant = self._write_assistant(root)

        manager = OQManager(model_dirs=[str(root)])

        def _fake_quantize(model_path, output_path, *args, **kwargs):
            from pathlib import Path

            Path(output_path).mkdir(parents=True)

        legacy_calls = []
        monkeypatch.setattr("omlx.oq.quantize_oq_streaming", _fake_quantize)
        monkeypatch.setattr(
            "omlx.oq.combine_gemma4_assistant_mtp",
            lambda out, asst: legacy_calls.append((out, asst)),
        )

        task = await manager.start_quantization(
            str(base),
            4,
            mtp_assistant_model_path=str(assistant),
        )
        await manager._active_tasks[task.task_id]

        assert task.status is QuantStatus.COMPLETED
        assert legacy_calls == [(task.output_path, str(assistant))]


class TestOQManagerMtpDonorCombine:
    """Native Qwen3.5/3.6 donor head graft wiring through start/run."""

    _GEOMETRY = {
        "vocab_size": 16,
        "hidden_size": 8,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "intermediate_size": 16,
        "rms_norm_eps": 1e-06,
        "rope_theta": 10000,
    }

    def _write_source(self, root, *, with_mtp=False):
        model = root / "Qwen-Test"
        model.mkdir()
        config = {"model_type": "qwen3_5", "num_hidden_layers": 2, **self._GEOMETRY}
        if with_mtp:
            config["mtp_num_hidden_layers"] = 1
        (model / "config.json").write_text(json.dumps(config))
        (model / "model.safetensors").write_bytes(b"\x00" * 4096)
        if with_mtp:
            (model / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "metadata": {},
                        "weight_map": {"mtp.fc.weight": "model.safetensors"},
                    }
                )
            )
        (model / "tokenizer.json").write_bytes(b'{"v": "tok"}')
        return model

    def _write_donor(self, root, *, model_type="qwen3_5"):
        model = root / "Qwen-Test-Donor"
        model.mkdir()
        config = {
            "model_type": model_type,
            "num_hidden_layers": 2,
            "mtp_num_hidden_layers": 1,
            **self._GEOMETRY,
        }
        (model / "config.json").write_text(json.dumps(config))
        (model / "model.safetensors").write_bytes(b"\x00" * 512)
        (model / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "metadata": {},
                    "weight_map": {
                        "mtp.fc.weight": "model.safetensors",
                        "mtp.norm.weight": "model.safetensors",
                    },
                }
            )
        )
        (model / "tokenizer.json").write_bytes(b'{"v": "tok"}')
        return model

    @pytest.mark.asyncio
    async def test_start_names_output_with_mtp_suffix(self, tmp_path, monkeypatch):
        root = tmp_path / "models"
        root.mkdir()
        source = self._write_source(root)
        donor = self._write_donor(root)

        manager = OQManager(model_dirs=[str(root)])

        async def _noop_run(task_id):
            return None

        monkeypatch.setattr(manager, "_run_quantization", _noop_run)

        task = await manager.start_quantization(
            str(source),
            4,
            mtp_assistant_model_path=str(donor),
        )
        await manager._active_tasks[task.task_id]

        assert task.output_name == "Qwen-Test-oQ4-mtp"
        assert task.mtp_assistant_model_path == str(donor)

    @pytest.mark.asyncio
    async def test_start_rejects_preserve_mtp_with_donor(self, tmp_path):
        root = tmp_path / "models"
        root.mkdir()
        # Source ships its own mtp weights so the preserve flag survives the
        # auto-disable and hits the mutual-exclusion check.
        source = self._write_source(root, with_mtp=True)
        donor = self._write_donor(root)

        manager = OQManager(model_dirs=[str(root)])

        with pytest.raises(ValueError, match="not both"):
            await manager.start_quantization(
                str(source),
                4,
                preserve_mtp=True,
                mtp_assistant_model_path=str(donor),
            )
        assert manager._tasks == {}

    @pytest.mark.asyncio
    async def test_start_rejects_family_mismatch_donor(self, tmp_path):
        root = tmp_path / "models"
        root.mkdir()
        source = self._write_source(root)
        donor = self._write_donor(root, model_type="qwen3_6")

        manager = OQManager(model_dirs=[str(root)])

        with pytest.raises(ValueError, match="does not match the recipient"):
            await manager.start_quantization(
                str(source),
                4,
                mtp_assistant_model_path=str(donor),
            )
        assert manager._tasks == {}

    @pytest.mark.asyncio
    async def test_run_invokes_donor_combine_after_quantization(
        self, tmp_path, monkeypatch
    ):
        root = tmp_path / "models"
        root.mkdir()
        source = self._write_source(root)
        donor = self._write_donor(root)

        manager = OQManager(model_dirs=[str(root)])

        def _fake_quantize(model_path, output_path, *args, **kwargs):
            from pathlib import Path

            Path(output_path).mkdir(parents=True)

        combine_calls = []
        monkeypatch.setattr("omlx.oq.quantize_oq_streaming", _fake_quantize)
        monkeypatch.setattr(
            "omlx.oq.combine_mtp_into_output",
            lambda out, donor_path: combine_calls.append((out, donor_path)),
        )

        task = await manager.start_quantization(
            str(source),
            4,
            mtp_assistant_model_path=str(donor),
        )
        await manager._active_tasks[task.task_id]

        assert task.status is QuantStatus.COMPLETED
        assert combine_calls == [(task.output_path, str(donor))]

    @pytest.mark.asyncio
    async def test_list_models_includes_hidden_size(self, tmp_path):
        root = tmp_path / "models"
        root.mkdir()
        self._write_source(root)

        manager = OQManager(model_dirs=[str(root)])
        source_models, all_models = await manager.list_quantizable_models()

        [model] = source_models
        assert model["hidden_size"] == 8
        assert all_models[0]["hidden_size"] == 8


class TestOQManagerDtypeSupport:
    @pytest.mark.asyncio
    async def test_start_quantization_rejects_deepseek_v4_float16(self, tmp_path):
        root = tmp_path / "models"
        root.mkdir()
        model = root / "DeepSeek-V4-Flash"
        model.mkdir()
        (model / "config.json").write_text(
            json.dumps({"model_type": "deepseek_v4"}),
            encoding="utf-8",
        )

        manager = OQManager(model_dirs=[str(root)])

        with pytest.raises(ValueError, match="dtype=float16.*deepseek_v4"):
            await manager.start_quantization(str(model), 4, dtype="float16")

        assert manager._tasks == {}
        assert not (root / "DeepSeek-V4-Flash-oQ4-fp16").exists()


class TestOQManagerProgress:
    def test_byte_level_quant_progress_disables_time_estimator(self):
        task = QuantTask(
            task_id="task",
            model_name="Model",
            model_path="/tmp/Model",
            oq_level=2.5,
            output_name="Model-oQ2.5e",
            output_path="/tmp/Model-oQ2.5e",
            status=QuantStatus.QUANTIZING,
            progress=39.0,
            progress_meta={"processed_bytes": 31, "total_bytes": 100},
        )

        assert OQManager._has_explicit_quant_progress(task) is True

    def test_non_byte_quant_progress_can_use_time_estimator(self):
        task = QuantTask(
            task_id="task",
            model_name="Model",
            model_path="/tmp/Model",
            oq_level=2.5,
            output_name="Model-oQ2.5e",
            output_path="/tmp/Model-oQ2.5e",
            status=QuantStatus.QUANTIZING,
            progress=30.0,
            progress_meta={},
        )

        assert OQManager._has_explicit_quant_progress(task) is False


class TestOQManagerEnhanced:
    @pytest.mark.asyncio
    async def test_start_quantization_uses_enhanced_name_and_cache_path(
        self, fp_model_dir, monkeypatch
    ):
        manager = OQManager(model_dirs=[str(fp_model_dir)])

        async def _noop_run(task_id):
            return None

        monkeypatch.setattr(manager, "_run_quantization", _noop_run)

        task = await manager.start_quantization(
            str(fp_model_dir / "Llama-3B"),
            4,
            enhanced=True,
            imatrix_num_samples=8,
            imatrix_seq_length=128,
        )
        await manager._active_tasks[task.task_id]

        assert task.enhanced is True
        assert task.output_name == "Llama-3B-oQ4e"
        assert ".oqe_imatrix" in task.imatrix_cache_path
        assert task.imatrix_cache_path.endswith("-s8-l128.npz")


@pytest.mark.asyncio
async def test_start_rejects_output_dir_of_active_task(fp_model_dir, monkeypatch):
    manager = OQManager(model_dirs=[str(fp_model_dir)])

    async def _noop_run(task_id):
        return None

    monkeypatch.setattr(manager, "_run_quantization", _noop_run)
    # Both names resolve to Llama-3B-oQ4.
    twin = fp_model_dir / "Llama-3B-bf16"
    shutil.copytree(fp_model_dir / "Llama-3B", twin)

    await manager.start_quantization(str(fp_model_dir / "Llama-3B"), 4)
    with pytest.raises(ValueError, match="Another quantization is writing"):
        await manager.start_quantization(str(twin), 4)


@pytest.mark.asyncio
async def test_start_continues_an_unfinished_oqh_output(fp_model_dir, monkeypatch):
    manager = OQManager(model_dirs=[str(fp_model_dir)])

    async def _noop_run(task_id):
        return None

    monkeypatch.setattr(manager, "_run_quantization", _noop_run)
    source = str(fp_model_dir / "Llama-3B")
    out = fp_model_dir / "Llama-3B-oQ4h"
    out.mkdir()
    (out / "model-00001-of-PLACEHOLDER.safetensors").write_bytes(b"")

    task = await manager.start_quantization(source, 4, hadamard=True)
    await manager._active_tasks[task.task_id]
    assert task.output_path == str(out)
    (out / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="already exists"):
        await manager.start_quantization(source, 4, hadamard=True)


@pytest.mark.asyncio
async def test_start_route_passes_trust_remote_code_and_search_helpers(
    fp_model_dir, tmp_path, monkeypatch
):
    source = fp_model_dir / "Llama-3B"
    calls = []

    def _fake_quantize(model_path, output_path, *args, **kwargs):
        calls.append(kwargs)
        Path(output_path).mkdir(parents=True)

    monkeypatch.setattr("omlx.oq.quantize_oq_streaming", _fake_quantize)
    manager = OQManager(model_dirs=[str(fp_model_dir)])
    settings_manager = ModelSettingsManager(tmp_path)
    settings_manager.set_settings("Llama-3B", ModelSettings(trust_remote_code=True))
    pool = SimpleNamespace(
        _entries={"Llama-3B": SimpleNamespace(model_path=str(source))}
    )
    monkeypatch.setattr(admin_routes, "_oq_manager", manager)
    monkeypatch.setattr(admin_routes, "_get_engine_pool", lambda: pool)
    monkeypatch.setattr(admin_routes, "_get_settings_manager", lambda: settings_manager)

    result = await admin_routes.start_oq_quantization(
        admin_routes.OQStartRequest(
            model_path=str(source), oq_level=4, search_helpers=["gpu-1"]
        )
    )
    await manager._active_tasks[result["task"]["task_id"]]

    assert [(c["trust_remote_code"], c["search_helpers"]) for c in calls] == [
        (True, ("gpu-1",))
    ]


@pytest.mark.asyncio
async def test_oqh_task_gets_live_search_controller(fp_model_dir, monkeypatch):
    manager = OQManager(model_dirs=[str(fp_model_dir)])

    async def _noop_run(task_id):
        return None

    monkeypatch.setattr(manager, "_run_quantization", _noop_run)
    task = await manager.start_quantization(
        str(fp_model_dir / "Llama-3B"),
        4,
        hadamard=True,
        search_helpers=("gpu-1",),
    )
    await manager._active_tasks[task.task_id]
    assert task.search_controller is not None
    assert manager.get_search_controller(task.task_id) is task.search_controller
    assert task.to_dict()["search_helper_status"] == [
        {
            "node_id": "gpu-1",
            "name": "gpu-1",
            "state": "pending",
            "last_error": "",
            "gpus": 0,
        }
    ]
    task.search_controller.close()


@pytest.mark.asyncio
async def test_oq_helper_routes_control_running_task(monkeypatch):
    from fastapi import HTTPException

    class FakeController:
        def __init__(self):
            self.calls = []

        def helper_status(self):
            return [
                {
                    "node_id": "gpu",
                    "name": "gpu",
                    "state": "active",
                    "last_error": "",
                    "gpus": 1,
                }
            ]

        def open_helper(self, node_id):
            self.calls.append(("open_helper", node_id))
            return self.helper_status()[0]

        def pause_helper(self, node_id):
            self.calls.append(("pause_helper", node_id))
            return {**self.helper_status()[0], "state": "paused"}

        def remove_helper(self, node_id):
            self.calls.append(("remove_helper", node_id))
            return {**self.helper_status()[0], "state": "removed"}

    controller = FakeController()
    manager = OQManager(model_dirs=[])
    task = SimpleNamespace(
        task_id="task-1", hadamard=True, search_controller=controller
    )
    manager._tasks["task-1"] = task
    monkeypatch.setattr(admin_routes, "_oq_manager", manager)

    result = await admin_routes.add_oq_search_helper(
        "task-1", admin_routes.OQHelperRequest(node_id="gpu")
    )
    assert result["success"] is True and result["helper"]["node_id"] == "gpu"
    assert controller.calls == [("open_helper", "gpu")]
    for handler, method in (
        (admin_routes.pause_oq_search_helper, "pause_helper"),
        (admin_routes.resume_oq_search_helper, "open_helper"),
        (admin_routes.reconnect_oq_search_helper, "open_helper"),
    ):
        response = await handler("task-1", "gpu")
        assert response["success"] is True
        assert response["helper"]["node_id"] == "gpu"
        assert controller.calls[-1] == (method, "gpu")
    response = await admin_routes.remove_oq_search_helper("task-1", "gpu")
    assert response["success"] is True and response["helper"]["state"] == "removed"
    assert controller.calls[-1] == ("remove_helper", "gpu")

    with pytest.raises(HTTPException) as error:
        await admin_routes.pause_oq_search_helper("missing", "gpu")
    assert error.value.status_code == 404

    task.hadamard = False
    with pytest.raises(HTTPException) as error:
        await admin_routes.pause_oq_search_helper("task-1", "gpu")
    assert error.value.status_code == 400


class TestOQManagerHfCacheDiscovery:
    """HF cache models (non-MLX) should appear as quantization sources."""

    @pytest.mark.asyncio
    async def test_hf_cache_model_is_available_for_quantization(self, tmp_path):
        """Models stored in HF Hub cache layout should be discoverable
        for oQ quantization, even when they are non-MLX PyTorch checkpoints."""
        hf_cache = tmp_path / "hf_cache"
        # Create HF cache layout: models--Org--Repo/snapshots/<hash>/
        hf_entry = hf_cache / "models--Org--MyModel"
        snapshots = hf_entry / "snapshots"
        commit_hash = "abc123def456"
        model_dir = snapshots / commit_hash
        model_dir.mkdir(parents=True)
        (model_dir / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "llama",
                    "num_hidden_layers": 32,
                    "hidden_size": 4096,
                }
            )
        )
        (model_dir / "model.safetensors").write_bytes(b"\x00" * 4096)
        # Create refs/main to point to the commit hash
        refs = hf_entry / "refs"
        refs.mkdir()
        (refs / "main").write_text(commit_hash)

        manager = OQManager(model_dirs=[str(hf_cache)])
        source_models, all_models = await manager.list_quantizable_models()

        assert len(source_models) == 1
        assert source_models[0]["name"] == "Org--MyModel"
        assert source_models[0]["source_repo_id"] == "Org/MyModel"
        assert commit_hash in source_models[0]["path"]
        assert source_models[0]["num_layers"] == 32

    @pytest.mark.asyncio
    async def test_hf_cache_quantization_uses_repo_identity(
        self, tmp_path, monkeypatch
    ):
        output_dir = tmp_path / "models"
        output_dir.mkdir()
        hf_cache = tmp_path / "hf_cache"
        hf_entry = hf_cache / "models--Org--MyModel"
        commit_hash = "abc123def456"
        model_dir = hf_entry / "snapshots" / commit_hash
        model_dir.mkdir(parents=True)
        (model_dir / "config.json").write_text(
            json.dumps({"model_type": "llama", "num_hidden_layers": 32})
        )
        (model_dir / "model.safetensors").write_bytes(b"\x00" * 4096)

        manager = OQManager(model_dirs=[str(output_dir), str(hf_cache)])

        async def _noop_run(task_id):
            return None

        monkeypatch.setattr(manager, "_run_quantization", _noop_run)
        source_models, _ = await manager.list_quantizable_models()
        assert [model["name"] for model in source_models] == ["Org--MyModel"]

        task = await manager.start_quantization(
            source_models[0]["path"],
            4,
            enhanced=True,
            imatrix_num_samples=8,
            imatrix_seq_length=128,
        )
        await manager._active_tasks[task.task_id]

        assert task.model_name == "Org/MyModel"
        # Output name must use the bare repo name (no double-dash org prefix):
        # huggingface_hub rejects repo_ids containing "--" on upload.
        assert task.output_name == "MyModel-oQ4e"
        assert Path(task.output_path) == output_dir / "MyModel-oQ4e"
        imatrix_path = Path(task.imatrix_cache_path)
        assert imatrix_path.parent == output_dir / ".oqe_imatrix"
        assert imatrix_path.name.startswith("MyModel-")

    @pytest.mark.asyncio
    async def test_hf_cache_excludes_bin_only_checkpoint(self, tmp_path):
        hf_cache = tmp_path / "hf_cache"
        hf_entry = hf_cache / "models--Org--BinOnly"
        commit_hash = "abc123"
        model_dir = hf_entry / "snapshots" / commit_hash
        model_dir.mkdir(parents=True)
        (model_dir / "config.json").write_text(
            json.dumps({"model_type": "llama", "num_hidden_layers": 32})
        )
        (model_dir / "pytorch_model.bin").write_bytes(b"\x00" * 4096)
        refs = hf_entry / "refs"
        refs.mkdir()
        (refs / "main").write_text(commit_hash)

        manager = OQManager(model_dirs=[str(hf_cache)])
        source_models, all_models = await manager.list_quantizable_models()

        assert source_models == []
        assert all_models == []
        with pytest.raises(ValueError, match=r"No \.safetensors files found"):
            await manager.start_quantization(str(model_dir), 4)
        assert manager._tasks == {}

    @pytest.mark.asyncio
    async def test_hf_cache_fallback_without_refs(self, tmp_path):
        """HF cache entry without refs/main should still be discovered
        via the latest-by-mtime fallback."""
        hf_cache = tmp_path / "hf_cache"
        hf_entry = hf_cache / "models--Meta--Llama"
        snapshots = hf_entry / "snapshots"
        commit_hash = "deadbeef"
        model_dir = snapshots / commit_hash
        model_dir.mkdir(parents=True)
        (model_dir / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "llama",
                    "num_hidden_layers": 16,
                }
            )
        )
        (model_dir / "model.safetensors").write_bytes(b"\x00" * 4096)
        # No refs/main file — fallback to latest snapshot by mtime

        manager = OQManager(model_dirs=[str(hf_cache)])
        source_models, _ = await manager.list_quantizable_models()

        assert len(source_models) == 1
        assert source_models[0]["name"] == "Meta--Llama"
        assert source_models[0]["source_repo_id"] == "Meta/Llama"

    @pytest.mark.asyncio
    async def test_hf_cache_excludes_models_without_model_type(self, tmp_path):
        """HF cache models without model_type in config should be excluded
        because MLX cannot resolve the model class for quantization."""
        hf_cache = tmp_path / "hf_cache"
        hf_entry = hf_cache / "models--Org--NoType"
        snapshots = hf_entry / "snapshots"
        commit_hash = "abc123"
        model_dir = snapshots / commit_hash
        model_dir.mkdir(parents=True)
        # Config with no model_type
        (model_dir / "config.json").write_text(
            json.dumps({"architectures": ["LlamaForCausalLM"]})
        )
        (model_dir / "model.safetensors").write_bytes(b"\x00" * 4096)
        refs = hf_entry / "refs"
        refs.mkdir()
        (refs / "main").write_text(commit_hash)

        manager = OQManager(model_dirs=[str(hf_cache)])
        source_models, all_models = await manager.list_quantizable_models()

        assert len(source_models) == 0
        assert len(all_models) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("layer_key", ["n_layers", "num_hidden_layers"])
async def test_v41_source_metadata_and_converted_filter(tmp_path, layer_key):
    root = tmp_path / "models"
    root.mkdir()
    base = {
        "model_type": "deepseek_v41",
        "text_config": {layer_key: 40, "dim": 5120, "n_routed_experts": 384},
    }
    for name, config in (
        (
            "original",
            {
                **base,
                "quantization_config": {"quant_method": "fp8", "expert_dtype": "fp4"},
            },
        ),
        ("converted", {**base, "omlx_deepseek_v41": {"version": 1}}),
    ):
        folder = root / name
        folder.mkdir()
        (folder / "config.json").write_text(json.dumps(config))
        (folder / "model.safetensors").write_bytes(bytes(64))
    sources, all_models = await OQManager(
        model_dirs=[str(root)]
    ).list_quantizable_models()
    assert [row["name"] for row in sources] == ["original"]
    assert sources[0]["num_layers"] == 40
    assert sources[0]["num_experts"] == 384
    assert sources[0]["hidden_size"] == 5120
    assert {row["name"]: row["is_quantized"] for row in all_models} == {
        "original": False,
        "converted": True,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "settings, message",
    [
        ({"oq_level": 8, "enhanced": True}, "Choose oQ2, oQ2.5, oQ2.7, oQ3 or oQ4"),
        ({"oq_level": 4, "dtype": "float16"}, "requires dtype='bfloat16'"),
        ({"oq_level": 3, "group_size": 32}, "group_size=64"),
    ],
)
async def test_v41_rejects_unsupported_settings_before_queueing(
    tmp_path, settings, message
):
    source = tmp_path / "DeepSeek-V4.1"
    source.mkdir()
    (source / "config.json").write_text(json.dumps({"model_type": "deepseek_v41"}))
    manager = OQManager(model_dirs=[str(tmp_path)])
    with pytest.raises(ValueError, match=message):
        await manager.start_quantization(str(source), **settings)
    assert not manager._active_tasks
    assert list(tmp_path.iterdir()) == [source]


@pytest.mark.asyncio
async def test_v41_preserve_ngram_table_names_output_and_reaches_export(
    tmp_path, monkeypatch
):
    source = tmp_path / "DeepSeek-V4.1"
    source.mkdir()
    (source / "config.json").write_text(json.dumps({"model_type": "deepseek_v41"}))
    (source / "model.safetensors").write_bytes(bytes(64))
    calls = []

    def _fake_quantize(model_path, output_path, *args, **kwargs):
        calls.append(kwargs)
        Path(output_path).mkdir(parents=True)

    monkeypatch.setattr("omlx.oq.quantize_oq_streaming", _fake_quantize)
    manager = OQManager(model_dirs=[str(tmp_path)])
    task = await manager.start_quantization(
        str(source), 4, enhanced=True, preserve_ngram_table=True
    )
    await manager._active_tasks[task.task_id]

    assert task.status is QuantStatus.COMPLETED
    assert task.output_name == "DeepSeek-V4.1-oQ4e-ngram"
    assert [call["preserve_ngram_table"] for call in calls] == [True]


@pytest.mark.asyncio
async def test_qwen4_preserve_ngram_table_reaches_export(tmp_path, monkeypatch):
    source = tmp_path / "Qwen4-35B-A3B"
    source.mkdir()
    (source / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}))
    (source / "model.safetensors").write_bytes(bytes(64))
    calls = []

    def _fake_quantize(model_path, output_path, *args, **kwargs):
        calls.append(kwargs)
        Path(output_path).mkdir(parents=True)

    monkeypatch.setattr("omlx.oq.quantize_oq_streaming", _fake_quantize)
    manager = OQManager(model_dirs=[str(tmp_path)])
    task = await manager.start_quantization(
        str(source), 4, preserve_ngram_table=True
    )
    await manager._active_tasks[task.task_id]

    assert task.status is QuantStatus.COMPLETED
    assert task.output_name == "Qwen4-35B-A3B-oQ4-ngram"
    assert [call["preserve_ngram_table"] for call in calls] == [True]


@pytest.mark.asyncio
async def test_preserve_ngram_table_is_rejected_outside_supported_families(tmp_path):
    source = tmp_path / "Llama"
    source.mkdir()
    (source / "config.json").write_text(json.dumps({"model_type": "llama"}))
    (source / "model.safetensors").write_bytes(bytes(64))
    manager = OQManager(model_dirs=[str(tmp_path)])
    with pytest.raises(ValueError, match="only available for DeepSeek V4.1 and Qwen4"):
        await manager.start_quantization(str(source), 4, preserve_ngram_table=True)
    assert not manager._active_tasks


class TestOQManagerUnreadableEntries:
    """Unreadable entries in a model dir must not empty the source list."""

    @staticmethod
    def _deny_iterdir(monkeypatch, *denied: Path):
        original_iterdir = Path.iterdir

        def fake_iterdir(path):
            if path in denied:
                raise PermissionError("Operation not permitted")
            return original_iterdir(path)

        monkeypatch.setattr(Path, "iterdir", fake_iterdir)

    @pytest.mark.asyncio
    async def test_unreadable_hidden_system_dir_is_skipped(
        self, fp_model_dir, monkeypatch
    ):
        """A volume's .Spotlight-V100 / .Trashes is EPERM without Full Disk
        Access; the scan should still list the real models."""
        spotlight = fp_model_dir / ".Spotlight-V100"
        spotlight.mkdir()
        trashes = fp_model_dir / ".Trashes"
        trashes.mkdir()
        self._deny_iterdir(monkeypatch, spotlight, trashes)

        manager = OQManager(model_dirs=[str(fp_model_dir)])
        source_models, all_models = await manager.list_quantizable_models()

        assert [m["name"] for m in source_models] == ["Llama-3B"]
        assert [m["name"] for m in all_models] == ["Llama-3B"]

    @pytest.mark.asyncio
    async def test_unreadable_model_group_and_root_are_skipped(
        self, fp_model_dir, second_fp_model_dir, tmp_path, monkeypatch
    ):
        """An unreadable organization folder or model root is skipped while
        models in readable directories are still listed."""
        locked_group = fp_model_dir / "LockedOrg"
        locked_group.mkdir()
        locked_root = tmp_path / "locked_root"
        locked_root.mkdir()
        self._deny_iterdir(monkeypatch, locked_group, locked_root)

        manager = OQManager(
            model_dirs=[str(locked_root), str(fp_model_dir), str(second_fp_model_dir)]
        )
        source_models, _ = await manager.list_quantizable_models()

        assert sorted(m["name"] for m in source_models) == ["Llama-3B", "Qwen-7B"]
