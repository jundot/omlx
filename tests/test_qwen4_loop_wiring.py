# SPDX-License-Identifier: Apache-2.0
"""Given model settings and a loaded model, When the load path decides whether
to activate the loop adapter, Then only enabled + qwen4_exp + a real path
activates, every other combination stays inert (the stock forward runs), and
the family detection reads the attributes an mlx-vlm load actually carries.
Pure Python; no model, no checkpoint, no GPU.
"""

from __future__ import annotations

import copy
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
