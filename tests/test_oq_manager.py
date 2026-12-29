# SPDX-License-Identifier: Apache-2.0
"""Tests for the OQManager admin component."""

import asyncio
import json
import os
import shutil
import weakref
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import mlx.core as mx
import pytest

import omlx.admin.routes as admin_routes
from omlx.admin import oq_manager
from omlx.admin.oq_manager import OQManager, QuantStatus, QuantTask
from omlx.model_settings import ModelSettings, ModelSettingsManager
from tests.test_oqh_targets import ling33_config


def _write_quantized_config(source, destination):
    dest = Path(destination)
    dest.mkdir(parents=True)
    (dest / "config.json").write_bytes((Path(source) / "config.json").read_bytes())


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
    @pytest.mark.parametrize("fails", [False, True])
    async def test_run_invokes_combine_after_quantization(self, tmp_path, monkeypatch, fails):
        root = tmp_path / "models"
        root.mkdir()
        base = self._write_gemma4_base(root)
        assistant = self._write_assistant(root)

        manager = OQManager(model_dirs=[str(root)])

        def _fake_quantize(model_path, output_path, *args, **kwargs):
            _write_quantized_config(model_path, output_path)

        combine_calls = []

        def combine(out, donor):
            combine_calls.append((out, donor))
            if fails:
                raise RuntimeError("MTP merge failed")

        monkeypatch.setattr("omlx.oq.quantize_oq_streaming", _fake_quantize)
        monkeypatch.setattr("omlx.oq.combine_mtp_into_output", combine)

        task = await manager.start_quantization(
            str(base),
            4,
            mtp_assistant_model_path=str(assistant),
        )
        await manager._active_tasks[task.task_id]

        if fails:
            assert task.status is QuantStatus.FAILED
            assert task.error == "MTP merge failed"
            assert not Path(task.output_path).exists()
            assert len(combine_calls) == 1
            return
        assert task.status is QuantStatus.COMPLETED
        [(staged, donor)] = combine_calls
        assert donor == str(assistant)
        assert Path(staged).name == task.output_name
        assert not Path(staged).exists()
        assert (Path(task.output_path) / "config.json").is_file()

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
            _write_quantized_config(model_path, output_path)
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
            _write_quantized_config(model_path, output_path)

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
        [(staged, donor)] = legacy_calls
        assert donor == str(assistant)
        assert Path(staged).name == task.output_name
        assert not Path(staged).exists()
        assert (Path(task.output_path) / "config.json").is_file()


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
            _write_quantized_config(model_path, output_path)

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
        [(staged, donor_arg)] = combine_calls
        assert donor_arg == str(donor)
        assert Path(staged).name == task.output_name
        assert not Path(staged).exists()
        assert (Path(task.output_path) / "config.json").is_file()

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
async def test_non_ling_oqh_refuses_unverified_existing_shards(fp_model_dir):
    manager = OQManager(model_dirs=[str(fp_model_dir)])
    source = str(fp_model_dir / "Llama-3B")
    out = fp_model_dir / "Llama-3B-oQ4h"
    out.mkdir()
    shard = out / "model-00001-of-PLACEHOLDER.safetensors"
    shard.write_bytes(b"potentially stale data")
    with pytest.raises(ValueError, match="already exists"):
        await manager.start_quantization(source, 4, hadamard=True)
    assert manager.get_tasks() == []
    assert shard.read_bytes() == b"potentially stale data"


@pytest.fixture
def ling_oq_source(fp_model_dir):
    source = fp_model_dir / "Ling-3.3-Flash"
    source.mkdir()
    (source / "config.json").write_text(json.dumps(ling33_config()))
    (source / "model.safetensors").write_bytes(b"test-only fixture")
    return source


@pytest.mark.asyncio
@pytest.mark.parametrize("model_type, changes, available", [
    ("bailing_moe_v3_vl", {}, True),
    ("bailing_moe_v3_vl", {"quantization_config": {
        "quant_method": "fp8", "weight_block_size": [128, 128],
    }}, True),
    ("bailing_moe_v3_vl", {"quantization_config": {"quant_method": "mxfp8"}}, False),
    ("bailing_moe_v3_vl", {"omlx_oqh": {"version": 2}}, False),
    ("bailing_moe_v3_vl", {"text_config": {"num_hidden_layers": 64}}, False),
    ("qwen3_5", {}, True),
])
async def test_oqh_discovery_is_scoped_to_supported_configs(
    ling_oq_source, model_type, changes, available
):
    cfg_path = ling_oq_source / "config.json"
    config = json.loads(cfg_path.read_text())
    cfg_path.write_text(json.dumps({**config, "model_type": model_type, **changes}))
    manager = OQManager([str(ling_oq_source.parent)])
    sources, models = await manager.list_quantizable_models()
    model = next(m for m in models if m["path"] == str(ling_oq_source))
    assert model["oqh_supported"] is available
    if "omlx_oqh" in changes:
        assert model["is_quantized"]
        assert all(m["path"] != str(ling_oq_source) for m in sources)
    if model_type == "bailing_moe_v3_vl" and not available:
        with pytest.raises(ValueError, match="original Ling 3.3 Flash"):
            await manager.start_quantization(str(ling_oq_source), 3, hadamard=True)
        assert manager.get_tasks() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("level, options, error", [
    (2.7, {}, "unsupported Ling oQh rate"),
    (8, {}, "unsupported Ling oQh rate"),
    (3, {"dtype": "float16"}, "BF16"),
    (3, {"group_size": 32}, "Q8/g64"),
    (3, {"text_only": True}, "native original-weight"),
    (3, {"search_helpers": ("gpu-1",)}, "native original-weight"),
    (3, {"trust_remote_code": True}, "native original-weight"),
    (3, {"mtp_assistant_model_path": "/unused"}, "does not support an MTP donor"),
    (3, {"preserve_mtp": True}, "no valid bundled Ling DSpark"),
    (3, {"imatrix_cache_path": "/unused"}, "does not use an imatrix cache"),
    (3, {"imatrix_strict": True}, "does not use an imatrix cache"),
    (3, {"imatrix_seq_length": 1}, "imatrix_seq_length"),
])
async def test_ling_oqh_refuses_unsupported_requests_before_queue(
    ling_oq_source, level, options, error
):
    manager = OQManager([str(ling_oq_source.parent)])
    with pytest.raises(ValueError, match=error):
        await manager.start_quantization(str(ling_oq_source), level, hadamard=True, **options)
    assert manager.get_tasks() == []


@pytest.mark.asyncio
async def test_ling_oqh_start_route_rejects_2_7_without_starting_a_job(
    ling_oq_source, tmp_path, monkeypatch
):
    from fastapi import HTTPException

    manager = OQManager([str(ling_oq_source.parent)])
    monkeypatch.setattr(admin_routes, "_oq_manager", manager)
    monkeypatch.setattr(admin_routes, "_get_engine_pool", lambda: SimpleNamespace(_entries={}))
    monkeypatch.setattr(admin_routes, "_get_settings_manager", lambda: ModelSettingsManager(tmp_path))
    before = set(ling_oq_source.parent.iterdir())
    with pytest.raises(HTTPException, match="unsupported Ling oQh rate 2.7") as error:
        await admin_routes.start_oq_quantization(admin_routes.OQStartRequest(
            model_path=str(ling_oq_source), oq_level=2.7, hadamard=True
        ))
    assert error.value.status_code == 400
    assert manager.get_tasks() == []
    assert set(ling_oq_source.parent.iterdir()) == before


@pytest.mark.asyncio
async def test_queued_ling_oqh_job_rechecks_source_before_using_final_path(
    ling_oq_source, monkeypatch
):
    writer_calls = []
    monkeypatch.setattr(
        "omlx.oq.quantize_oq_streaming", lambda *args, **kwargs: writer_calls.append(args)
    )
    manager = OQManager([str(ling_oq_source.parent)])
    task = await manager.start_quantization(str(ling_oq_source), 3, hadamard=True)
    (ling_oq_source / "config.json").write_text('{"model_type": "llama"}')
    await manager._active_tasks[task.task_id]
    assert task.status is QuantStatus.FAILED
    assert "source configuration changed" in task.error
    assert not writer_calls
    assert not Path(task.output_path).exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_identity", [False, True])
async def test_ling_oqh_resumes_through_writer_without_losing_sealed_shards(
    ling_oq_source, monkeypatch, bad_identity
):
    import mlx.core as mx
    from omlx.patches.bailing_moe_v3_vl import oq as writer

    out = ling_oq_source.with_name("Ling-3.3-Flash-oQ3h")
    identity = {"fixture": "original"}
    layout = [{"a": ("BF16", (1,))}, {"b": ("BF16", (1,))}]
    with writer._Build(out, identity, layout) as build:
        build.write({"a": mx.ones((1,), dtype=mx.bfloat16)})
    shard = out / "model-00001-of-00002.safetensors"
    initial = shard.read_bytes()
    journal = out / ".ling-oqh.json"
    initial_journal = journal.read_bytes()

    def convert(source, output, config, *, preserve_mtp, samples, length, progress,
                rate, bank_rates, publish):
        assert (source, output, preserve_mtp, rate, samples, length, bank_rates) == (
            ling_oq_source, out, False, 3, 2, 64, None
        )
        expected = {"fixture": "different"} if bad_identity else identity
        with writer._Build(output, expected, layout) as build:
            assert build.next == 1
            build.write({"b": mx.ones((1,), dtype=mx.bfloat16)})
            build.finish({**config, "omlx_oqh": {"version": 2}}, {}, publish=publish)

    monkeypatch.setattr(writer, "quantize", convert)
    manager = OQManager([str(out.parent)])
    task = await manager.start_quantization(
        str(ling_oq_source), 3, hadamard=True, imatrix_num_samples=2, imatrix_seq_length=64
    )
    await manager._active_tasks[task.task_id]
    assert task.imatrix_cache_path == ""
    assert shard.read_bytes() == initial
    if bad_identity:
        assert task.status is QuantStatus.FAILED
        assert "resume identity changed" in task.error
        assert journal.read_bytes() == initial_journal
    else:
        assert task.status is QuantStatus.COMPLETED
        assert (out / "config.json").is_file()
        with pytest.raises(ValueError, match="already exists"):
            await manager.start_quantization(str(ling_oq_source), 3, hadamard=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("marker", ["placeholder", "symlink-journal", "dangling-config"])
async def test_ling_oqh_refuses_nonjournal_or_sealed_outputs(ling_oq_source, marker):
    out = ling_oq_source.with_name("Ling-3.3-Flash-oQ3h")
    out.mkdir(mode=0o700)
    journal = out / ".ling-oqh.json"
    if marker == "placeholder":
        (out / "model-00001-of-PLACEHOLDER.safetensors").touch()
    elif marker == "symlink-journal":
        journal.symlink_to(ling_oq_source / "config.json")
    else:
        journal.write_text("{}")
        (out / "config.json").symlink_to(out / "absent")
    manager = OQManager([str(out.parent)])
    with pytest.raises(ValueError, match="already exists"):
        await manager.start_quantization(str(ling_oq_source), 3, hadamard=True)
    assert manager.get_tasks() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("hadamard", [False, True])
async def test_non_ling_failure_is_not_discoverable_and_can_retry(
    fp_model_dir, monkeypatch, hadamard
):
    source = fp_model_dir / "Llama-3B"
    name = "Llama-3B-oQ4h" if hadamard else "Llama-3B-oQ4"
    output = fp_model_dir / name
    paths = []

    def quantize(_source, destination, *args, **kwargs):
        dest = Path(destination)
        paths.append((dest, kwargs.get("ling_oqh_publish")))
        dest.mkdir(parents=True)
        (dest / "config.json").write_bytes((source / "config.json").read_bytes())
        if len(paths) == 1:
            (dest / "model-00001-of-PLACEHOLDER.safetensors").write_bytes(b"first attempt")
            raise RuntimeError("conversion failed")
        (dest / "model.safetensors").write_bytes(b"second attempt")

    monkeypatch.setattr("omlx.oq.quantize_oq_streaming", quantize)
    manager = OQManager([str(fp_model_dir)])
    task = await manager.start_quantization(str(source), 4, hadamard=hadamard)
    await manager._active_tasks[task.task_id]
    assert task.status is QuantStatus.FAILED
    assert task.error == "conversion failed"
    assert not output.exists()
    _, models = await manager.list_quantizable_models()
    assert {m["name"] for m in models} == {source.name}

    task = await manager.start_quantization(str(source), 4, hadamard=hadamard)
    await manager._active_tasks[task.task_id]
    assert task.status is QuantStatus.COMPLETED
    assert (output / "model.safetensors").read_bytes() == b"second attempt"
    assert not (output / "model-00001-of-PLACEHOLDER.safetensors").exists()
    assert len({dest for dest, _ in paths}) == 2
    assert all(not dest.exists() and callback is None for dest, callback in paths)


@pytest.mark.asyncio
async def test_non_ling_legacy_retry_leaves_unidentified_shards_untouched(
    fp_model_dir, monkeypatch
):
    source = fp_model_dir / "Llama-3B"
    historical = fp_model_dir / "Llama-3B-oQ4h"
    historical.mkdir()
    shard = historical / "model-00001-of-PLACEHOLDER.safetensors"
    mx.save_safetensors(str(shard), {"unverified.weight": mx.zeros((4,))})
    original = shard.read_bytes()

    def quantize(src, destination, *args, **kwargs):
        assert not Path(destination).exists()
        _write_quantized_config(src, destination)
        (Path(destination) / "model.safetensors").write_bytes(b"fresh output")

    monkeypatch.setattr("omlx.oq.quantize_oq_streaming", quantize)
    manager = OQManager([str(fp_model_dir)])
    task = await manager.start_quantization(str(source), 4, hadamard=True)
    await manager._active_tasks[task.task_id]
    assert task.status is QuantStatus.COMPLETED
    assert Path(task.output_path) != historical
    assert (Path(task.output_path) / "model.safetensors").read_bytes() == b"fresh output"
    assert list(historical.iterdir()) == [shard]
    assert shard.read_bytes() == original
    with pytest.raises(ValueError, match="already exists"):
        await manager.start_quantization(str(source), 4, hadamard=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("change", [None, "source", "settings", "shard"])
async def test_non_ling_oqh_retry_reuses_only_proven_trellis_shards(
    fp_model_dir, monkeypatch, change
):
    from omlx import oq

    source = fp_model_dir / "Llama-3B"
    config = {"model_type": "qwen3_5"}
    (source / "config.json").write_text(json.dumps(config))
    target = "model.layers.0.self_attn.q_proj"
    shapes = {
        "tq_words": ((256, 24), mx.uint32),
        "tq_isign": ((1, 8), mx.uint32),
        "tq_osign": ((2, 4), mx.uint32),
        "tq_rscale": ((256,), mx.float32),
    }
    seen = []

    def walk(_source, _config, writer, *_args, **_kwargs):
        seen.append(set(writer.done))
        if target not in writer.done:
            writer.done.add(target)
            writer._out.update({
                f"{target}.{part}": mx.ones(shape, dtype=dtype)
                for part, (shape, dtype) in shapes.items()
            })
            writer._flush_oqh()
        if len(seen) == 1:
            raise InterruptedError("interrupted after sealing a trellis shard")

    def quantize(src, destination, *args, **kwargs):
        dest = Path(destination)
        dest.mkdir()
        checkpoint = {"checkpoint": kwargs["oqh_checkpoint"]} if "oqh_checkpoint" in kwargs else {}
        oq._write_oqh_output(
            Path(src), dest, config, {}, {}, {"tensors": {target: {"code": "t3"}}},
            {target: (256, 256)}, 1, streamed=False, trust_remote_code=False,
            progress_callback=None, search=None, resume=False, **checkpoint,
        )
        (dest / "config.json").write_text(json.dumps(config))

    monkeypatch.setattr(oq, "_refine_oqe_resident", walk)
    monkeypatch.setattr(oq, "quantize_oq_streaming", quantize)
    manager = OQManager([str(fp_model_dir)])
    task = await manager.start_quantization(str(source), 4, hadamard=True)
    await manager._active_tasks[task.task_id]
    assert task.status is QuantStatus.FAILED
    assert task.error == "interrupted after sealing a trellis shard"
    assert not Path(task.output_path).exists()
    assert [p["name"] for p in (await manager.list_quantizable_models())[1]] == [source.name]

    [checkpoint] = fp_model_dir.glob(".oq-checkpoints-*/*.safetensors")
    options = {}
    if change == "source":
        weights = source / "model.safetensors"
        info = weights.stat()
        weights.write_bytes(b"\x01" * info.st_size)
        os.utime(weights, ns=(info.st_atime_ns, info.st_mtime_ns))
    elif change == "settings":
        options["imatrix_seq_length"] = 256
    elif change == "shard":
        checkpoint.write_bytes(b"corrupt checkpoint")

    manager = OQManager([str(fp_model_dir)])
    retry = await manager.start_quantization(str(source), 4, hadamard=True, **options)
    await manager._active_tasks[retry.task_id]
    assert retry.status is QuantStatus.COMPLETED, retry.error
    assert seen == [set(), {target} if change is None else set()]
    assert checkpoint.exists() is (change is not None)
    published = Path(retry.output_path) / "model-00002-of-PLACEHOLDER.safetensors"
    assert mx.load(str(published))[f"{target}.tq_words"].sum().item() == 256 * 24


@pytest.mark.asyncio
async def test_non_ling_oqh_cannot_claim_a_ling_journal(fp_model_dir):
    manager = OQManager([str(fp_model_dir)])
    out = fp_model_dir / "Llama-3B-oQ4h"
    out.mkdir()
    (out / ".ling-oqh.json").write_text("{}")
    (out / "model-00001-of-PLACEHOLDER.safetensors").touch()
    with pytest.raises(ValueError, match="already exists"):
        await manager.start_quantization(str(fp_model_dir / "Llama-3B"), 4, hadamard=True)
    assert manager.get_tasks() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("timed_out", [False, True])
async def test_cancelling_ling_oqh_keeps_output_reserved_until_worker_exits(
    ling_oq_source, monkeypatch, timed_out
):
    source = str(ling_oq_source)
    root = ling_oq_source.parent
    output = root / "Ling-3.3-Flash-oQ3h"
    journal = output / ".ling-oqh.json"
    started = Event()
    finish = Event()

    def quantize(_source, _output, _level, _group, progress, *_args, **_kwargs):
        output.mkdir(mode=0o700)
        journal.write_bytes(b"partial receipt")
        started.set()
        assert finish.wait(5)
        progress("quantizing", 10.0)

    monkeypatch.setattr("omlx.oq.quantize_oq_streaming", quantize)
    manager = OQManager([str(root)])
    task = await manager.start_quantization(source, 3, hadamard=True)
    worker = manager._active_tasks[task.task_id]
    assert await asyncio.to_thread(started.wait, 5)
    if timed_out:
        wait_for = asyncio.wait_for

        async def expire_immediately(awaitable, timeout):
            assert timeout == 30.0
            return await wait_for(awaitable, timeout=0)

        monkeypatch.setattr(asyncio, "wait_for", expire_immediately)
    cancel = asyncio.create_task(manager.cancel_quantization(task.task_id))
    before_finish = asyncio.get_running_loop().create_future()
    asyncio.get_running_loop().call_soon(before_finish.set_result, None)
    await before_finish
    try:
        if timed_out:
            assert await cancel
            assert not worker.done()
        assert task.status is not QuantStatus.CANCELLED
        assert task.phase == "Cancelling..."
        assert not manager.remove_task(task.task_id)
        assert manager.is_quantizing
        with pytest.raises(ValueError, match="in progress|Another quantization"):
            await manager.start_quantization(source, 3, hadamard=True)
        assert journal.read_bytes() == b"partial receipt"
    finally:
        finish.set()
        await worker
        assert await cancel
    assert task.status is QuantStatus.CANCELLED
    assert journal.read_bytes() == b"partial receipt"
    assert manager.remove_task(task.task_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("wrapper_cancel", [False, True])
async def test_cancel_non_ling_writer_drains_without_publishing_and_retries(
    fp_model_dir, monkeypatch, wrapper_cancel
):
    source = fp_model_dir / "Llama-3B"
    output = fp_model_dir / "Llama-3B-oQ4h"
    started, finish = Event(), Event()
    paths = []

    def quantize(_source, destination, *args, **kwargs):
        dest = Path(destination)
        paths.append(dest)
        dest.mkdir(parents=True)
        (dest / "config.json").write_bytes((source / "config.json").read_bytes())
        if len(paths) == 1:
            started.set()
            assert finish.wait(5)
            # A writer may finish with no further progress/cancellation callback.
            (dest / "model-00001-of-PLACEHOLDER.safetensors").write_bytes(b"stale")
        else:
            (dest / "model.safetensors").write_bytes(b"retry")

    monkeypatch.setattr("omlx.oq.quantize_oq_streaming", quantize)
    manager = OQManager([str(fp_model_dir)])
    task = await manager.start_quantization(str(source), 4, hadamard=True)
    worker = manager._active_tasks[task.task_id]
    cancel = None
    try:
        assert await asyncio.to_thread(started.wait, 5)
        if wrapper_cancel:
            worker.cancel()
        else:
            cancel = asyncio.create_task(manager.cancel_quantization(task.task_id))
        await asyncio.sleep(0)
        if wrapper_cancel:
            worker.cancel()  # A second interruption must not cancel the executor future.
            await asyncio.sleep(0)
        assert task.status is not QuantStatus.CANCELLED
        assert worker is manager._active_tasks[task.task_id] and not worker.done()
        assert manager.is_quantizing and not manager.remove_task(task.task_id)
        with pytest.raises(ValueError, match="in progress|Another quantization"):
            await manager.start_quantization(str(source), 4, hadamard=True)
        assert not output.exists()
        _, models = await manager.list_quantizable_models()
        assert {m["name"] for m in models} == {source.name}
    finally:
        finish.set()
        await worker
        if cancel is not None:
            assert await cancel
    assert task.status is QuantStatus.CANCELLED and task.completed_at > 0
    assert not manager.is_quantizing
    assert not output.exists()
    task = await manager.start_quantization(str(source), 4, hadamard=True)
    await manager._active_tasks[task.task_id]
    assert task.status is QuantStatus.COMPLETED
    assert (output / "model.safetensors").read_bytes() == b"retry"
    assert all(not path.exists() for path in paths)


@pytest.mark.asyncio
@pytest.mark.parametrize("existing", ["empty", "dangling-symlink"])
async def test_non_ling_publish_refuses_output_created_during_conversion(
    fp_model_dir, monkeypatch, existing
):
    source = fp_model_dir / "Llama-3B"
    output = fp_model_dir / "Llama-3B-oQ4"
    missing = fp_model_dir / "absent"

    def quantize(model_path, destination, *args, **kwargs):
        if existing == "empty":
            output.mkdir()
        else:
            output.symlink_to(missing)
        dest = Path(destination)
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "config.json").write_bytes((Path(model_path) / "config.json").read_bytes())

    monkeypatch.setattr("omlx.oq.quantize_oq_streaming", quantize)
    manager = OQManager([str(fp_model_dir)])
    task = await manager.start_quantization(str(source), 4)
    await manager._active_tasks[task.task_id]
    assert task.status is QuantStatus.FAILED
    if existing == "empty":
        assert output.is_dir() and not list(output.iterdir())
    else:
        assert output.readlink() == missing
        assert not missing.exists()
    assert {p.name for p in fp_model_dir.iterdir()} == {source.name, output.name}


@pytest.mark.asyncio
@pytest.mark.parametrize("waiting", [False, True])
async def test_queued_cancellation_retires_without_waiting_for_writer(
    fp_model_dir, monkeypatch, waiting
):
    source = str(fp_model_dir / "Llama-3B")
    entered, release = Event(), Event()
    levels = []

    def quantize(src, destination, level, *args, **kwargs):
        levels.append(level)
        if level == 3:
            entered.set()
            assert release.wait(5)
        _write_quantized_config(src, destination)

    monkeypatch.setattr("omlx.oq.quantize_oq_streaming", quantize)
    manager = OQManager([str(fp_model_dir)])
    active = await manager.start_quantization(source, 3)
    writer = manager._active_tasks[active.task_id]
    assert await asyncio.to_thread(entered.wait, 5)
    queued = await manager.start_quantization(source, 4)
    runner = manager._active_tasks[queued.task_id]
    retry_runner = None
    try:
        if waiting:
            await asyncio.sleep(0)
        async with asyncio.timeout(0.5):
            assert await manager.cancel_quantization(queued.task_id)
        assert queued.status is QuantStatus.CANCELLED
        assert queued.started_at == 0 and queued.completed_at > 0
        assert manager.remove_task(queued.task_id)
        assert not writer.done() and not manager.remove_task(active.task_id)
        retry = await manager.start_quantization(source, 4)
        retry_runner = manager._active_tasks[retry.task_id]
        assert levels == [3]
    finally:
        release.set()
        await asyncio.gather(writer, runner, return_exceptions=True)
        if retry_runner is not None:
            await retry_runner
    assert retry.status is QuantStatus.COMPLETED
    assert levels == [3, 4]


@pytest.mark.asyncio
async def test_queued_cancel_does_not_wait_for_another_tasks_publication(
    fp_model_dir, monkeypatch
):
    entered, release, expired = Event(), Event(), Event()
    source = str(fp_model_dir / "Llama-3B")
    commit = oq_manager._publish_new_output

    def publish(staged, output):
        entered.set()
        if not release.wait(1):
            expired.set()
        commit(staged, output)

    monkeypatch.setattr(oq_manager, "_publish_new_output", publish)
    monkeypatch.setattr(
        "omlx.oq.quantize_oq_streaming",
        lambda src, dst, *args, **kwargs: _write_quantized_config(src, dst),
    )
    manager = OQManager([str(fp_model_dir)])
    task = await manager.start_quantization(source, 3)
    writer = manager._active_tasks[task.task_id]
    queued = await manager.start_quantization(source, 4)
    runner = manager._active_tasks[queued.task_id]
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        assert await manager.cancel_quantization(queued.task_id)
        await asyncio.sleep(0)
        assert not expired.is_set()
        assert queued.status is QuantStatus.CANCELLED
        assert not writer.done()
    finally:
        release.set()
        await asyncio.gather(writer, runner, return_exceptions=True)


@pytest.mark.asyncio
async def test_prestart_cancellation_releases_admission(fp_model_dir, monkeypatch):
    manager = OQManager([str(fp_model_dir)])
    source = fp_model_dir / "Llama-3B"
    writes = []

    def quantize(model_path, output_path, *args, **kwargs):
        writes.append(output_path)
        _write_quantized_config(model_path, output_path)

    monkeypatch.setattr("omlx.oq.quantize_oq_streaming", quantize)
    task = await manager.start_quantization(str(source), 4)
    runner = manager._active_tasks[task.task_id]
    runner.cancel()  # start_quantization hasn't yielded to the scheduled task.
    with pytest.raises(asyncio.CancelledError):
        await runner
    assert task.status is QuantStatus.CANCELLED
    assert not writes
    assert manager.remove_task(task.task_id)
    assert not manager.is_quantizing

    retry = await manager.start_quantization(str(source), 4)
    await manager._active_tasks[retry.task_id]
    assert retry.status is QuantStatus.COMPLETED
    assert len(writes) == 1


@pytest.mark.asyncio
async def test_start_route_passes_trust_remote_code_and_search_helpers(
    fp_model_dir, tmp_path, monkeypatch
):
    source = fp_model_dir / "Llama-3B"
    calls = []

    def _fake_quantize(model_path, output_path, *args, **kwargs):
        calls.append(kwargs)
        _write_quantized_config(model_path, output_path)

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
        _write_quantized_config(model_path, output_path)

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
        _write_quantized_config(model_path, output_path)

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
