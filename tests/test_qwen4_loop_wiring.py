# SPDX-License-Identifier: Apache-2.0
"""Given model settings and a loaded model, When the load path decides whether
to activate the loop adapter, Then only enabled + qwen4_exp + a real path
activates, every other combination stays inert (the stock forward runs), and
the family detection reads the attributes an mlx-vlm load actually carries.
Pure Python; no model, no checkpoint, no GPU.
"""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from omlx.admin import routes as admin_routes
from omlx.engine_pool import EngineEntry, EnginePool
from omlx.model_settings import ModelSettings
from omlx.patches.qwen4_loop.host import (
    apply_qwen4_loop_adapter,
    model_is_qwen4_exp,
    resolve_loop_adapter_request,
)
from omlx.patches.qwen4_loop.loader import LoopConfig
from omlx.patches.qwen4_loop.materialize import CoreLoRA


def _wiring_pool() -> tuple[EnginePool, EngineEntry]:
    pool = EnginePool()
    entry = EngineEntry(
        model_id="qwen4",
        model_path="/tmp/qwen4",
        model_type="llm",
        engine_type="batched",
        estimated_size=1,
    )
    pool._entries[entry.model_id] = entry
    return pool, entry


async def _update_settings(
    pool: EnginePool,
    settings: ModelSettings,
    request: admin_routes.ModelSettingsRequest,
) -> dict:
    manager = MagicMock()
    manager.get_settings.return_value = copy.deepcopy(settings)
    manager.set_settings.side_effect = lambda _, updated: settings.__dict__.update(
        updated.__dict__
    )
    with (
        patch("omlx.admin.routes._get_engine_pool", return_value=pool),
        patch("omlx.admin.routes._get_settings_manager", return_value=manager),
        patch("omlx.admin.routes._get_server_state", return_value=MagicMock()),
    ):
        return await admin_routes.update_model_settings("qwen4", request, is_admin=True)


# -- the resolver (flag + family + path, mirroring the loopcd guard) -----------


def test_nothing_activates_when_the_flag_is_off():
    assert resolve_loop_adapter_request(enabled=False, path="/x", model_type="qwen4_exp") is None


def test_nothing_activates_for_a_foreign_family_even_when_enabled():
    assert resolve_loop_adapter_request(enabled=True, path="/x", model_type="qwen3_5_moe") is None


def test_nothing_activates_when_enabled_but_the_path_is_empty_or_blank():
    assert resolve_loop_adapter_request(enabled=True, path=None, model_type="qwen4_exp") is None
    assert resolve_loop_adapter_request(enabled=True, path="  ", model_type="qwen4_exp") is None


def test_a_valid_enabled_request_carries_the_path():
    request = resolve_loop_adapter_request(enabled=True, path="/ckpt", model_type="qwen4_exp")
    assert request is not None and request.path == "/ckpt" and request.enabled


def test_family_name_is_matched_case_insensitively():
    assert resolve_loop_adapter_request(enabled=True, path="/ckpt", model_type="Qwen4_Exp") is not None


# -- family detection on the shapes an mlx-vlm load carries --------------------


def test_family_detection_reads_language_model_args():
    model = SimpleNamespace(language_model=SimpleNamespace(args=SimpleNamespace(model_type="qwen4_exp")))
    assert model_is_qwen4_exp(model)


def test_family_detection_reads_a_plain_lm_with_model_type_directly():
    assert model_is_qwen4_exp(SimpleNamespace(model_type="qwen4_exp"))


def test_family_detection_is_false_for_foreign_and_bare_models():
    assert not model_is_qwen4_exp(SimpleNamespace(language_model=SimpleNamespace(args=SimpleNamespace(model_type="qwen3_5"))))
    assert not model_is_qwen4_exp(SimpleNamespace())


@pytest.mark.asyncio
async def test_the_flag_stays_off_for_a_foreign_family_and_reloads_a_qwen4_load():
    pool, entry = _wiring_pool()
    settings = ModelSettings()
    request = admin_routes.ModelSettingsRequest(
        loop_adapter_enabled=True, loop_adapter_path="/ckpt/final"
    )
    await _update_settings(pool, settings, request)
    assert settings.loop_adapter_enabled is False and settings.loop_adapter_path is None

    entry.config_model_type = "qwen4_exp"
    await _update_settings(pool, settings, request)
    assert settings.loop_adapter_enabled is True and settings.loop_adapter_path == "/ckpt/final"

    signature = pool._engine_runtime_signature(entry.model_id, settings)
    settings.loop_adapter_path = "/ckpt/other"
    assert pool._engine_runtime_signature(entry.model_id, settings) != signature


def test_a_staged_slot_wider_than_its_layer_projection_is_refused_before_the_forward():
    slot_widths = "omlx.patches.qwen4_loop.lora_patch.projection_widths"
    config = LoopConfig(core_start=16, core_end=32, num_passes=2, coda_lora_layers=2)
    too_wide = CoreLoRA(
        lora_a=np.zeros((4, 64), dtype=np.float32),
        lora_b=np.ones((68, 4), dtype=np.float32),
        pass_delta=np.zeros((1, 4), dtype=np.float32),
        rem_delta=np.zeros((1, 4), dtype=np.float32),
        gdn_reorder=False,
    )
    weights = SimpleNamespace(core_loras={0: {"out_proj": too_wide}}, coda_loras={})
    model = SimpleNamespace(
        language_model=SimpleNamespace(args=SimpleNamespace(model_type="qwen4_exp")),
        layers=[SimpleNamespace() for _ in range(48)],
    )
    with (
        patch("omlx.patches.qwen4_loop.loader.load_loop_config", return_value=config),
        patch("omlx.patches.qwen4_loop.materialize.build_adapter_weights", return_value=weights),
        patch(slot_widths, return_value={"out_proj": 64}),
    ):
        with pytest.raises(ValueError, match="68 wide but its projection is 64"):
            apply_qwen4_loop_adapter(model, SimpleNamespace(loop_adapter_enabled=True, loop_adapter_path="/ckpt"))
    assert getattr(model, "_omlx_loop_slot", None) is None


async def test_the_vlm_load_path_runs_the_adapter_after_the_weights_are_resident(
    tmp_path, monkeypatch
):
    """Given a qwen4_exp load that stays lazy until materialization, When the VLM
    engine finishes loading, Then the adapter runs, and only after the weights
    have been made resident."""
    import mlx_vlm.utils as vlm_utils

    from omlx.engine import vlm as vlm_module
    from omlx.engine.vlm import VLMBatchedEngine
    from omlx.utils import model_loading

    calls = []
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "qwen4_exp"}), encoding="utf-8"
    )
    model = SimpleNamespace(
        args=SimpleNamespace(model_type="qwen4_exp"),
        named_modules=lambda: [],
        modules=lambda: [],
    )
    monkeypatch.setattr(vlm_utils, "load", lambda *args, **kwargs: (model, None))
    monkeypatch.setattr(vlm_module, "_patch_video_processor_bug", lambda: None)
    monkeypatch.setattr(vlm_module, "apply_pixtral_torch_free_patch", lambda: None)

    def materialize(model):
        calls.append("materialize")

    def apply_adapter(model, settings):
        calls.append("adapter")
        raise RuntimeError("stop after the adapter")

    monkeypatch.setattr(model_loading, "materialize_lazy_state", materialize)
    monkeypatch.setattr(model_loading, "apply_activation_fp16", lambda *args: None)
    monkeypatch.setattr(model_loading, "maybe_apply_pre_load_patches", lambda *a, **k: None)
    monkeypatch.setattr(
        model_loading, "maybe_load_custom_quantization", lambda *a, **k: None
    )
    monkeypatch.setattr(vlm_module, "apply_qwen4_loop_adapter", apply_adapter)

    settings = SimpleNamespace(loop_adapter_enabled=True, loop_adapter_path="/ckpt")
    with pytest.raises(RuntimeError, match="stop after the adapter"):
        await VLMBatchedEngine(
            model_name=str(tmp_path), model_settings=settings
        ).start()

    assert calls == ["materialize", "adapter"]


async def test_a_stock_load_still_reaches_the_adapter_hook(tmp_path, monkeypatch):
    """Given a qwen4_exp load with the adapter left off, When the VLM engine
    finishes loading, Then the hook still runs and the model keeps its stock
    forward."""
    import mlx_vlm.utils as vlm_utils

    from omlx.engine import vlm as vlm_module
    from omlx.engine.vlm import VLMBatchedEngine
    from omlx.utils import model_loading

    calls = []
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "qwen4_exp"}), encoding="utf-8"
    )
    model = SimpleNamespace(
        args=SimpleNamespace(model_type="qwen4_exp"),
        named_modules=lambda: [],
        modules=lambda: [],
    )
    monkeypatch.setattr(vlm_utils, "load", lambda *args, **kwargs: (model, None))
    monkeypatch.setattr(vlm_module, "_patch_video_processor_bug", lambda: None)
    monkeypatch.setattr(vlm_module, "apply_pixtral_torch_free_patch", lambda: None)
    monkeypatch.setattr(model_loading, "materialize_lazy_state", lambda model: None)
    monkeypatch.setattr(model_loading, "apply_activation_fp16", lambda *args: None)
    monkeypatch.setattr(model_loading, "maybe_apply_pre_load_patches", lambda *a, **k: None)
    monkeypatch.setattr(
        model_loading, "maybe_load_custom_quantization", lambda *a, **k: None
    )

    def apply_adapter(model, settings):
        calls.append("adapter")
        raise RuntimeError("stop after the adapter")

    monkeypatch.setattr(vlm_module, "apply_qwen4_loop_adapter", apply_adapter)

    settings = SimpleNamespace(loop_adapter_enabled=False, loop_adapter_path=None)
    with pytest.raises(RuntimeError, match="stop after the adapter"):
        await VLMBatchedEngine(
            model_name=str(tmp_path), model_settings=settings
        ).start()

    assert calls == ["adapter"]


def test_a_checkpoint_directory_and_its_weights_file_are_the_same_adapter(tmp_path):
    """Given a checkpoint on disk, When the setting points at its directory or at
    ckpt_final.safetensors inside it, Then both load the same checkpoint and both
    reach the weights file, so either form of the setting works."""
    sources = []

    def collect(source, config):
        sources.append(str(source))
        return SimpleNamespace(core_loras={}, coda_loras={})

    weights = tmp_path / "ckpt_final.safetensors"
    weights.write_bytes(b"")
    model = SimpleNamespace(
        language_model=SimpleNamespace(args=SimpleNamespace(model_type="qwen4_exp")),
        layers=[],
    )
    config = LoopConfig(core_start=16, core_end=32, num_passes=2, coda_lora_layers=0)
    with (
        patch("omlx.patches.qwen4_loop.loader.load_loop_config", return_value=config) as load_config,
        patch("omlx.patches.qwen4_loop.materialize.build_adapter_weights", side_effect=collect),
        patch("omlx.patches.qwen4_loop.forward_patch.attach_loop_adapter"),
        patch("omlx.patches.qwen4_loop.forward_patch.apply_qwen4_loop_patch"),
        patch("omlx.patches.qwen4_loop.lora_patch.apply_qwen4_lora_patch"),
    ):
        for setting in (str(tmp_path), str(weights)):
            apply_qwen4_loop_adapter(
                model,
                SimpleNamespace(loop_adapter_enabled=True, loop_adapter_path=setting),
            )

    assert sources == [str(weights), str(weights)]
    assert {call.args[0] for call in load_config.call_args_list} == {
        tmp_path / "ckpt_final.json"
    }
