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
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from safetensors.numpy import save_file

from omlx.admin import routes as admin_routes
from omlx.engine_pool import EngineEntry, EnginePool
from omlx.model_settings import ModelSettings
from omlx.patches.qwen4_loop import forward_patch
from omlx.patches.qwen4_loop.host import (
    apply_qwen4_loop_adapter,
    model_is_qwen4_exp,
    resolve_loop_adapter_request,
)
from omlx.patches.qwen4_loop.loader import LoopConfig
from omlx.patches.qwen4_loop.mapping import (
    ATTENTION_PROJECTIONS,
    GDN_PROJECTIONS,
    MOE_PROJECTIONS,
)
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


def test_family_detection_reads_the_text_config_type_a_qwen4_exp_load_carries():
    """Given the trunk of a loaded checkpoint, When the family is read, Then the
    text_config's own qwen4_exp_text type identifies it."""
    assert model_is_qwen4_exp(
        SimpleNamespace(args=SimpleNamespace(model_type="qwen4_exp_text"))
    )


def test_family_detection_is_false_for_foreign_and_bare_models():
    assert not model_is_qwen4_exp(SimpleNamespace(language_model=SimpleNamespace(args=SimpleNamespace(model_type="qwen3_5"))))
    assert not model_is_qwen4_exp(SimpleNamespace(language_model=SimpleNamespace(args=SimpleNamespace(model_type="qwen4_arena"))))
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
    trunk = SimpleNamespace(layers=[])
    model = SimpleNamespace(
        language_model=SimpleNamespace(
            args=SimpleNamespace(model_type="qwen4_exp"), model=trunk
        ),
    )
    config = LoopConfig(core_start=16, core_end=32, num_passes=2, coda_lora_layers=0)
    with (
        patch("omlx.patches.qwen4_loop.loader.load_loop_config", return_value=config) as load_config,
        patch("omlx.patches.qwen4_loop.materialize.build_adapter_weights", side_effect=collect),
        patch("omlx.patches.qwen4_loop.forward_patch.apply_qwen4_loop_patch"),
        patch("omlx.patches.qwen4_loop.lora_patch.apply_qwen4_lora_patch"),
    ):
        for setting in (str(tmp_path), str(weights)):
            apply_qwen4_loop_adapter(
                model,
                SimpleNamespace(loop_adapter_enabled=True, loop_adapter_path=setting),
            )

    assert trunk._omlx_loop_extra_cache_layers == tuple(range(16, 32))
    assert sources == [str(weights), str(weights)]
    assert {call.args[0] for call in load_config.call_args_list} == {
        tmp_path / "ckpt_final.json"
    }


# A qwen4_exp adapter small enough to stage in a test, on the published 4-layer
# period: core steps 0 and 2 carry the GDN family, 1 and 3 self-attention.
_SMALL_RANK = 16
_SMALL_STREAM = 64
_SMALL_GATE_ROWS = 1
_SMALL_CONFIG = {
    "arch": "qwen4_exp",
    "loop_config": {
        "core_start": 4,
        "core_end": 8,
        "num_passes": 2,
        "mode": "gated_workspace",
        "mixer_rank": 8,
        "entry_rank": 8,
        "lora_rank": _SMALL_RANK,
        "lora_alpha": 32.0,
        "lora_moe_router": True,
        "coda_lora_rank": _SMALL_RANK,
        "coda_lora_layers": 2,
        "max_passes": 8,
        "loop_cd_omega": 0.0,
    },
}
# (emits, reads) per projection. Every projection reads the stream except
# out_proj and o_proj, which read the packed mixer region.
_SMALL_WIDTHS = {
    "in_proj_qkv": (256, _SMALL_STREAM),
    "in_proj_z": (128, _SMALL_STREAM),
    "in_proj_a": (8, _SMALL_STREAM),
    "in_proj_b": (8, _SMALL_STREAM),
    "out_proj": (_SMALL_STREAM, 128),
    "q_proj": (256, _SMALL_STREAM),
    "k_proj": (32, _SMALL_STREAM),
    "v_proj": (32, _SMALL_STREAM),
    "o_proj": (_SMALL_STREAM, 128),
    "gate": (32, _SMALL_STREAM),
    "gate_proj": (16, _SMALL_STREAM),
    "up_proj": (16, _SMALL_STREAM),
    "down_proj": (_SMALL_STREAM, 16),
}


def _small_layer_pairs(src: dict, prefix: str, *, gated: bool, gdn: bool) -> None:
    """One layer's whole mixer family plus its MoE family, as a checkpoint stores them."""
    family = GDN_PROJECTIONS if gdn else ATTENTION_PROJECTIONS
    for suffix in family + MOE_PROJECTIONS:
        emits, reads = _SMALL_WIDTHS[suffix.rsplit(".", 1)[-1]]
        base = f"{prefix}{suffix}"
        src[f"{base}.lora_a"] = np.zeros((_SMALL_RANK, reads), dtype=np.float32)
        src[f"{base}.lora_b"] = np.zeros((emits, _SMALL_RANK), dtype=np.float32)
        if gated:
            src[f"{base}.pass_delta"] = np.zeros((_SMALL_GATE_ROWS, _SMALL_RANK), dtype=np.float32)
            src[f"{base}.rem_delta"] = np.zeros((_SMALL_GATE_ROWS, _SMALL_RANK), dtype=np.float32)


def _write_small_checkpoint(tmp_path) -> Path:
    """Write a real ckpt_final.{json,safetensors} pair for a small qwen4_exp adapter."""
    stream = _SMALL_STREAM
    src: dict[str, np.ndarray] = {
        "workspace_entry.norm_s.weight": np.ones(stream, dtype=np.float32),
        "workspace_entry.norm_a.weight": np.ones(stream, dtype=np.float32),
        "workspace_entry.entry_a": np.zeros((8, 2 * stream), dtype=np.float32),
        "workspace_entry.entry_b": np.zeros((stream, 8), dtype=np.float32),
    }
    for stem in ("g_state", "g_mix"):
        src[f"workspace_entry.{stem}_base"] = np.ones(stream, dtype=np.float32)
        src[f"workspace_entry.{stem}_pass"] = np.ones((_SMALL_GATE_ROWS, stream), dtype=np.float32)
        src[f"workspace_entry.{stem}_rem"] = np.ones((_SMALL_GATE_ROWS, stream), dtype=np.float32)

    loop = _SMALL_CONFIG["loop_config"]
    for step in range(loop["core_end"] - loop["core_start"]):
        prefix = f"core_steps.{step}."
        src[f"{prefix}mixer.norm.weight"] = np.ones(stream, dtype=np.float32)
        src[f"{prefix}mixer.mix_a"] = np.zeros((8, stream), dtype=np.float32)
        src[f"{prefix}mixer.mix_b"] = np.zeros((stream, 8), dtype=np.float32)
        for stem in ("delta_kappa", "gamma"):
            src[f"{prefix}mixer.{stem}"] = np.zeros(stream, dtype=np.float32)
        for stem in ("dkappa", "gamma"):
            src[f"{prefix}mixer.{stem}_pass"] = np.zeros((_SMALL_GATE_ROWS, stream), dtype=np.float32)
            src[f"{prefix}mixer.{stem}_rem"] = np.zeros((_SMALL_GATE_ROWS, stream), dtype=np.float32)
        _small_layer_pairs(src, f"{prefix}layer.", gated=True, gdn=step % 4 < 2)
    for coda in range(loop["coda_lora_layers"]):
        _small_layer_pairs(src, f"coda.{coda}.", gated=False, gdn=coda % 4 < 2)

    (tmp_path / "ckpt_final.json").write_text(json.dumps(_SMALL_CONFIG))
    save_file(src, str(tmp_path / "ckpt_final.safetensors"))
    return tmp_path


def _small_projection(name: str):
    from mlx import nn

    emits, reads = _SMALL_WIDTHS[name]
    return nn.Linear(reads, emits, bias=False)


def _small_layers():
    """A 10-layer qwen4_exp model carrying the width each adapter group lands in."""
    from mlx import nn

    class _Mix(nn.Module):
        def __init__(self, names):
            super().__init__()
            for name in names:
                setattr(self, name, _small_projection(name))

    class _Expert(nn.Module):
        def __init__(self):
            super().__init__()
            for name in ("gate_proj", "up_proj", "down_proj"):
                setattr(self, name, _small_projection(name))

    class _Moe(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate = _small_projection("gate")
            self.shared_expert = _Expert()

    class _Layer(nn.Module):
        def __init__(self, *, gdn: bool):
            super().__init__()
            self.is_linear = gdn
            self.linear_attn = _Mix(["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"]) if gdn else None
            self.self_attn = None if gdn else _Mix(["q_proj", "k_proj", "v_proj", "o_proj"])
            self.mlp = _Moe()

    def adapted(group):
        return _Layer(gdn=group % 4 < 2)

    # Layer index -> adapter group, exactly as the host maps it: core by step,
    # coda by index, and the prelude untouched.
    loop = _SMALL_CONFIG["loop_config"]
    layers = [_Layer(gdn=True) for _ in range(loop["core_start"])]
    layers += [adapted(step) for step in range(loop["core_end"] - loop["core_start"])]
    layers += [adapted(coda) for coda in range(loop["coda_lora_layers"])]
    return layers


def test_enabling_a_checkpoint_on_a_qwen4_exp_model_loads_and_measures_it(tmp_path):
    """Given a checkpoint directory and a qwen4_exp model at the checkpoint's
    widths, When the load path is enabled, Then the adapter is staged from the
    real file and every LoRA is measured against the projection it writes, so a
    staged slice that does not fit is refused here rather than at the first
    forward."""
    checkpoint = _write_small_checkpoint(tmp_path)
    model = SimpleNamespace(
        args=SimpleNamespace(model_type="qwen4_exp"),
        layers=_small_layers(),
    )
    with (
        patch("omlx.patches.qwen4_loop.forward_patch.apply_qwen4_loop_patch"),
        patch("omlx.patches.qwen4_loop.lora_patch.apply_qwen4_lora_patch"),
    ):
        apply_qwen4_loop_adapter(
            model,
            SimpleNamespace(loop_adapter_enabled=True, loop_adapter_path=str(checkpoint)),
        )

    _config, schedule, weights = forward_patch._adapter_of(model)
    assert set(weights.mixers) == {0, 1, 2, 3}
    assert set(weights.core_loras) == {0, 1, 2, 3}
    assert set(weights.coda_loras) == {0, 1}
    assert len(weights.core_loras[0]) == 9
    assert len(weights.coda_loras[0]) == 9
    assert schedule.core_start == 4 and schedule.core_end == 8


def test_the_same_checkpoint_stays_inert_while_the_flag_is_off(tmp_path):
    """Given the same checkpoint and model, When the flag is off, Then nothing is
    staged and neither patch is installed, so the stock forward still runs."""
    checkpoint = _write_small_checkpoint(tmp_path)
    model = SimpleNamespace(
        args=SimpleNamespace(model_type="qwen4_exp"),
        layers=_small_layers(),
    )
    apply_qwen4_loop_adapter(
        model,
        SimpleNamespace(loop_adapter_enabled=False, loop_adapter_path=str(checkpoint)),
    )
    assert forward_patch._adapter_of(model) is None
    assert forward_patch.is_forward_patch_applied() is False
