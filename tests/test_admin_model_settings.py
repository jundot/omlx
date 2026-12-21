# SPDX-License-Identifier: Apache-2.0
"""Tests for load-failure invalidation in admin model settings."""

import asyncio
import copy
import json
import shutil
import struct
from unittest.mock import AsyncMock, MagicMock, patch

import pydantic
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

import omlx.server  # noqa: F401 - ensure server module is imported first
from omlx.admin import routes as admin_routes
from omlx.engine_pool import EngineEntry, EnginePool
from omlx.exceptions import ModelUnavailableError
from omlx.model_settings import ModelSettings, ModelSettingsManager


def _failed_pool() -> tuple[EnginePool, EngineEntry]:
    pool = EnginePool()
    entry = EngineEntry(
        model_id="ling",
        model_path="/tmp/ling",
        model_type="llm",
        engine_type="batched",
        estimated_size=1,
        load_failed=True,
        load_failure_message="trust_remote_code=True required",
        load_failure_at=123.0,
    )
    pool._entries[entry.model_id] = entry
    return pool, entry


def _write_qwen4_mtp_checkpoint(tmp_path, *, embedded_mtp: bool) -> None:
    config = {
        "model_type": "qwen4_exp",
        "text_config": {
            "num_hidden_layers": 48,
            "mtp_num_hidden_layers": 1,
            "num_nextn_predict_layers": 1,
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    weight_key = (
        "mtp.fc_hidden.weight"
        if embedded_mtp
        else "model.layers.48.self_attn.q_proj.weight"
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {weight_key: "model.safetensors"}})
    )


def _write_minimax_m3_checkpoint(tmp_path, *, dspark: bool) -> None:
    config = {"model_type": "minimax_m3_vl", "text_config": {"num_hidden_layers": 60}}
    (tmp_path / "config.json").write_text(json.dumps(config))
    if dspark:
        draft = tmp_path / "dspark"
        draft.mkdir()
        (draft / "config.json").write_text(
            json.dumps({"architectures": ["DSparkMiniMaxDraftModel"]})
        )
        (draft / "model-dspark-00001.safetensors").write_bytes(b"")


async def _update_settings(
    pool: EnginePool,
    settings: ModelSettings,
    request: admin_routes.ModelSettingsRequest,
) -> dict:
    manager = MagicMock()
    manager.get_settings.return_value = copy.deepcopy(settings)

    def save(_, updated, *, replace_lora):
        settings.__dict__.update(updated.__dict__)

    manager.set_settings.side_effect = save
    state = MagicMock()

    with (
        patch("omlx.admin.routes._get_engine_pool", return_value=pool),
        patch("omlx.admin.routes._get_settings_manager", return_value=manager),
        patch("omlx.admin.routes._get_server_state", return_value=state),
    ):
        result = await admin_routes.update_model_settings(
            "ling", request, is_admin=True
        )

    manager.set_settings.assert_called_once_with(
        "ling",
        settings,
        replace_lora=bool(request.model_fields_set & {"lora_adapter", "lora_adapters"}),
    )
    return result


def _write_lora_adapter(path):
    """An mlx-format adapter; only its config and safetensors header are read."""
    path.mkdir()
    (path / "adapter_config.json").write_text(
        json.dumps({"lora_parameters": {"rank": 1, "scale": 1.0}})
    )
    header = {
        f"model.layers.0.self_attn.q_proj.lora_{name}": {
            "dtype": "F32",
            "shape": shape,
            "data_offsets": offsets,
        }
        for name, shape, offsets in (("a", [2, 1], [0, 8]), ("b", [1, 2], [8, 16]))
    }
    raw = json.dumps(header).encode()
    (path / "adapters.safetensors").write_bytes(
        struct.pack("<Q", len(raw)) + raw + bytes(16)
    )
    return path


@pytest.mark.asyncio
async def test_lora_adapter_is_checked_when_it_changes(tmp_path):
    pool, entry = _failed_pool()
    entry.model_path = str(tmp_path)
    config = {"num_hidden_layers": 1, "hidden_size": 4}
    (tmp_path / "config.json").write_text(json.dumps(config))
    settings = ModelSettings()

    with pytest.raises(HTTPException) as missing:
        await _update_settings(
            pool,
            settings,
            admin_routes.ModelSettingsRequest(lora_adapter=str(tmp_path / "none")),
        )
    assert missing.value.status_code == 422

    adapter = _write_lora_adapter(tmp_path / "adapter")
    request = admin_routes.ModelSettingsRequest(lora_adapter=str(adapter))
    with pytest.raises(HTTPException, match="model width 4") as misfit:
        await _update_settings(pool, settings, request)
    assert misfit.value.status_code == 422

    (tmp_path / "config.json").write_text(json.dumps({**config, "hidden_size": 2}))
    await _update_settings(pool, settings, request)
    assert settings.lora_adapter == str(adapter)
    # A new adapter is a new load-time variant.
    assert entry.load_failed is False

    # Whole-payload saves resend the path; a removed folder must not block them.
    shutil.rmtree(adapter)
    request = admin_routes.ModelSettingsRequest(lora_adapter=str(adapter), top_k=20)
    await _update_settings(pool, settings, request)
    assert settings.top_k == 20

    with pytest.raises(HTTPException) as conflict:
        admin_routes._validate_model_settings(
            entry, {"lora_adapter": str(adapter), "dflash_enabled": True}
        )
    assert conflict.value.status_code == 400

    # The picker still lists the saved adapter, with why it cannot load.
    manager = MagicMock()
    manager.get_settings.return_value = settings
    with (
        patch("omlx.admin.routes._get_engine_pool", return_value=pool),
        patch("omlx.admin.routes._get_settings_manager", return_value=manager),
    ):
        listed = await admin_routes.list_lora_adapters("ling", is_admin=True)
    assert [(a["path"], a["problem"]) for a in listed["adapters"]] == [
        (str(adapter), "the adapter folder was not found")
    ]


@pytest.mark.asyncio
async def test_rejected_type_override_leaves_the_pool_entry_type():
    pool, entry = _failed_pool()
    settings = ModelSettings(lora_adapter="/tmp/ling-adapter")

    with pytest.raises(HTTPException, match="LoRA adapter") as rejected:
        await _update_settings(
            pool,
            settings,
            admin_routes.ModelSettingsRequest(model_type_override="embedding"),
        )

    assert rejected.value.status_code == 400
    assert (entry.model_type, entry.engine_type) == ("llm", "batched")


@pytest.mark.asyncio
async def test_loopcd_needs_a_looped_checkpoint_and_reloads_it():
    pool, entry = _failed_pool()
    settings = ModelSettings()
    request = admin_routes.ModelSettingsRequest(loopcd_enabled=True)
    await _update_settings(pool, settings, request)
    assert settings.loopcd_enabled is False
    entry.config_model_type = "inkling2_loop"
    await _update_settings(pool, settings, request)
    assert settings.loopcd_enabled is True
    loaded = pool._engine_runtime_signature(entry.model_id, settings)
    settings.loopcd_skip_thinking = True
    assert pool._engine_runtime_signature(entry.model_id, settings) != loaded


@pytest.mark.asyncio
async def test_load_time_setting_change_clears_cached_failure():
    pool, entry = _failed_pool()
    settings = ModelSettings(trust_remote_code=False)

    result = await _update_settings(
        pool,
        settings,
        admin_routes.ModelSettingsRequest(trust_remote_code=True),
    )

    assert settings.trust_remote_code is True
    assert entry.load_failed is False
    assert entry.load_failure_message is None
    assert entry.load_failure_at is None
    assert result["requires_reload"] is False


@pytest.mark.asyncio
async def test_pinned_reload_holds_the_pool_lock_against_requests(tmp_path):
    (tmp_path / "ling").mkdir()
    (tmp_path / "ling" / "config.json").write_text('{"model_type": "llama"}')
    (tmp_path / "ling" / "model.safetensors").write_bytes(b"0" * 1024)
    pool = EnginePool()
    pool._get_final_ceiling = lambda: 0
    pool.discover_models(str(tmp_path))
    entry = pool._entries["ling"]
    entry.engine = MagicMock()
    entry.is_pinned = True

    async def unload(model_id, **kwargs):
        entry.engine = None
        return True

    pool.request_unload = unload
    started, release = asyncio.Event(), asyncio.Event()

    async def start():
        started.set()
        await release.wait()

    engine = MagicMock()
    engine.start = start
    with (
        patch("omlx.engine_pool.mx") as mock_mx,
        patch("omlx.engine_pool.get_phys_footprint", return_value=0),
        patch("omlx.engine_pool.BatchedEngine", return_value=engine),
    ):
        mock_mx.get_active_memory.return_value = 0
        save = asyncio.create_task(
            _update_settings(
                pool,
                ModelSettings(trust_remote_code=False),
                admin_routes.ModelSettingsRequest(trust_remote_code=True),
            )
        )
        await started.wait()
        request = asyncio.create_task(pool.get_engine("ling"))
        release.set()
        assert await request is engine
        assert (await save)["auto_reloaded"] is True


@pytest.mark.asyncio
async def test_embedding_audio_setting_is_load_time():
    pool, entry = _failed_pool()
    settings = ModelSettings()

    await _update_settings(
        pool,
        settings,
        admin_routes.ModelSettingsRequest(embedding_audio_enabled=True),
    )

    assert settings.embedding_audio_enabled is True
    assert entry.load_failed is False


@pytest.mark.asyncio
@pytest.mark.parametrize("audio_enabled", [True, False])
async def test_embedding_audio_length_is_load_time_only_with_audio(audio_enabled):
    pool, entry = _failed_pool()
    settings = ModelSettings(embedding_audio_enabled=audio_enabled)

    await _update_settings(
        pool,
        settings,
        admin_routes.ModelSettingsRequest(embedding_audio_max_seconds=120),
    )

    assert settings.embedding_audio_max_seconds == 120
    assert entry.load_failed is not audio_enabled


@pytest.mark.asyncio
async def test_resent_embedding_audio_settings_keep_loaded_engine():
    pool, entry = _failed_pool()
    entry.engine = _idle_engine()
    entry.load_failed = False
    pool._unload_engine = AsyncMock()

    result = await _update_settings(
        pool,
        ModelSettings(embedding_audio_enabled=True, embedding_audio_max_seconds=120.0),
        admin_routes.ModelSettingsRequest(
            embedding_audio_enabled=True, embedding_audio_max_seconds=120.0
        ),
    )

    assert result["requires_reload"] is False
    pool._unload_engine.assert_not_awaited()


def test_embedding_audio_length_must_be_positive():
    with pytest.raises(ValueError):
        admin_routes.ModelSettingsRequest(embedding_audio_max_seconds=0)


@pytest.mark.asyncio
async def test_unchanged_load_time_setting_keeps_cached_failure():
    pool, entry = _failed_pool()
    settings = ModelSettings(trust_remote_code=False)

    await _update_settings(
        pool,
        settings,
        admin_routes.ModelSettingsRequest(trust_remote_code=False),
    )

    assert entry.load_failed is True
    assert entry.load_failure_message == "trust_remote_code=True required"
    assert entry.load_failure_at == 123.0


@pytest.mark.asyncio
async def test_sampling_setting_change_keeps_cached_failure():
    pool, entry = _failed_pool()
    settings = ModelSettings(trust_remote_code=False)

    await _update_settings(
        pool,
        settings,
        admin_routes.ModelSettingsRequest(temperature=0.25),
    )

    assert settings.temperature == 0.25
    assert entry.load_failed is True
    assert entry.load_failure_message == "trust_remote_code=True required"
    assert entry.load_failure_at == 123.0


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True])
async def test_kv_format_change_reloads_only_when_compression_is_enabled(enabled):
    pool, entry = _failed_pool()
    entry.engine = _idle_engine()
    entry.load_failed = False
    pool._unload_engine = AsyncMock()

    result = await _update_settings(
        pool,
        ModelSettings(turboquant_kv_enabled=enabled),
        admin_routes.ModelSettingsRequest(turboquant_kv_scheme="affine4"),
    )

    assert result["settings"]["turboquant_kv_scheme"] == "affine4"
    assert result["requires_reload"] is enabled
    assert result["auto_unloaded"] is enabled
    assert result["reload_deferred"] is False
    assert pool._unload_engine.await_count == int(enabled)


@pytest.mark.asyncio
async def test_legacy_turboquant_bits_only_block_kv_changes():
    pool, _ = _failed_pool()
    legacy = ModelSettings(turboquant_kv_bits=5)

    result = await _update_settings(
        pool, legacy, admin_routes.ModelSettingsRequest(temperature=0.5)
    )
    assert result["settings"]["temperature"] == 0.5

    manager = MagicMock()
    manager.get_settings.return_value = ModelSettings(turboquant_kv_bits=5)
    with (
        patch("omlx.admin.routes._get_engine_pool", return_value=pool),
        patch("omlx.admin.routes._get_settings_manager", return_value=manager),
        patch("omlx.admin.routes._get_server_state", return_value=MagicMock()),
        pytest.raises(HTTPException) as exc,
    ):
        await admin_routes.update_model_settings(
            "ling",
            admin_routes.ModelSettingsRequest(turboquant_kv_scheme="affine8"),
            is_admin=True,
        )
    assert exc.value.status_code == 400
    manager.set_settings.assert_not_called()


@pytest.mark.asyncio
async def test_qwen_ane_prefill_settings_are_persisted():
    pool, entry = _failed_pool()
    entry.config_model_type = "qwen3_5"
    settings = ModelSettings()

    result = await _update_settings(
        pool,
        settings,
        admin_routes.ModelSettingsRequest(
            qwen35_ane_prefill_enabled=True,
            qwen35_ane_prefill_sequence_length=2048,
            qwen35_ane_prefill_tail_padding_min_tokens=1357,
            qwen35_ane_prefill_fraction=0.53,
            qwen35_ane_prefill_max_layers=64,
            qwen35_ane_prefill_dual_ane=True,
            qwen35_ane_prefill_gdn=True,
            qwen35_ane_prefill_gdn_fraction=0.50,
            qwen35_ane_prefill_gdn_max_layers=48,
        ),
    )

    assert settings.qwen35_ane_prefill_enabled is True
    assert settings.qwen35_ane_prefill_sequence_length == 2048
    assert settings.qwen35_ane_prefill_tail_padding_min_tokens == 1357
    assert settings.qwen35_ane_prefill_fraction == 0.53
    assert settings.qwen35_ane_prefill_max_layers == 64
    assert settings.qwen35_ane_prefill_dual_ane is True
    assert settings.qwen35_ane_prefill_gdn is True
    assert settings.qwen35_ane_prefill_gdn_fraction == 0.50
    assert settings.qwen35_ane_prefill_gdn_max_layers == 48
    assert result["requires_reload"] is False


def _idle_engine() -> MagicMock:
    engine = MagicMock()
    engine.has_active_requests.return_value = False
    engine.scheduler = None
    engine._engine = None
    return engine


@pytest.mark.asyncio
async def test_gpu_power_limit_saves_without_reload():
    pool, entry = _failed_pool()
    entry.engine = _idle_engine()
    entry.load_failed = False
    pool._unload_engine = AsyncMock()
    settings = ModelSettings()

    def request(watts):
        return admin_routes.ModelSettingsRequest(gpu_power_limit_w=watts)

    result = await _update_settings(pool, settings, request(10))
    assert settings.gpu_power_limit_w == 10
    assert result["requires_reload"] is False
    pool._unload_engine.assert_not_awaited()

    await _update_settings(pool, settings, request(0))
    assert settings.gpu_power_limit_w is None

    # Profiles and templates go through the same request model.
    with pytest.raises(pydantic.ValidationError):
        request(1)
    assert admin_routes._normalize_profile_settings({"gpu_power_limit_w": 0}) == {}


@pytest.mark.asyncio
async def test_qwen_ane_prefill_change_unloads_a_loaded_engine():
    pool, entry = _failed_pool()
    entry.config_model_type = "qwen3_5"
    entry.engine = _idle_engine()
    entry.load_failed = False
    pool._unload_engine = AsyncMock()

    result = await _update_settings(
        pool,
        ModelSettings(),
        admin_routes.ModelSettingsRequest(qwen35_ane_prefill_enabled=True),
    )

    assert result["requires_reload"] is True
    assert result["auto_unloaded"] is True
    assert result["reload_deferred"] is False
    pool._unload_engine.assert_awaited_once_with("ling")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "before, change, reloads",
    [
        (False, {"specprefill_enabled": True}, False),
        (True, {"specprefill_keep_pct": 0.4, "specprefill_threshold": 1024}, False),
        (True, {"specprefill_enabled": False}, True),
    ],
)
async def test_specprefill_change_unloads_only_to_release_the_draft(
    tmp_path, before, change, reloads
):
    (tmp_path / "config.json").write_text('{"model_type": "llama"}')
    pool, entry = _failed_pool()
    entry.engine = _idle_engine()
    entry.engine.specprefill_draft_path = str(tmp_path)
    entry.load_failed = False
    pool._unload_engine = AsyncMock()

    result = await _update_settings(
        pool,
        ModelSettings(
            specprefill_enabled=before, specprefill_draft_model=str(tmp_path)
        ),
        admin_routes.ModelSettingsRequest(**change),
    )

    assert result["requires_reload"] is reloads
    assert pool._unload_engine.await_count == int(reloads)


@pytest.mark.asyncio
async def test_reload_setting_on_busy_engine_defers_unload():
    """A save during a benchmark run must not abort it (#3961)."""
    pool, entry = _failed_pool()
    entry.config_model_type = "qwen3_5"
    entry.engine = _idle_engine()
    entry.engine.abort_all_requests = AsyncMock()
    entry.load_failed = False
    entry.in_use = 1
    pool._unload_engine = AsyncMock()

    result = await _update_settings(
        pool,
        ModelSettings(),
        admin_routes.ModelSettingsRequest(qwen35_ane_prefill_enabled=True),
    )

    assert result["requires_reload"] is True
    assert result["auto_unloaded"] is False
    assert result["reload_deferred"] is True
    assert entry.pending_unload_reason == "settings changed"
    assert entry.abort_requested is False
    entry.engine.abort_all_requests.assert_not_awaited()
    pool._unload_engine.assert_not_awaited()

    pending = pool._pending_unload_tasks["ling"]
    await pool.release_engine("ling")
    pool._unload_engine.assert_awaited_once_with("ling")
    await asyncio.wait_for(pending, timeout=1)


@pytest.mark.asyncio
@pytest.mark.parametrize("config_type", ["qwen3_8", "qwen4_exp", "qwen4_moe"])
async def test_qwen_ane_prefill_accepts_supported_config_types(config_type):
    pool, entry = _failed_pool()
    entry.config_model_type = config_type
    settings = ModelSettings()

    await _update_settings(
        pool,
        settings,
        admin_routes.ModelSettingsRequest(qwen35_ane_prefill_enabled=True),
    )

    assert settings.qwen35_ane_prefill_enabled is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "initial, update",
    [
        ({"qwen35_ane_prefill_enabled": True}, {"a8_prefill_enabled": True}),
        ({"a8_prefill_enabled": True}, {"qwen35_ane_prefill_enabled": True}),
        ({}, {"a8_prefill_enabled": True, "qwen35_ane_prefill_enabled": True}),
    ],
)
async def test_oq_a8_is_refused_while_ane_prefill_is_on(tmp_path, initial, update):
    from omlx.model_settings import ModelSettingsManager

    pool, entry = _failed_pool()
    entry.config_model_type = "qwen3_5"
    manager = ModelSettingsManager(tmp_path)
    manager.set_settings("ling", ModelSettings(**initial))
    before = manager.get_settings("ling").to_dict()
    with (
        patch.object(admin_routes, "_get_engine_pool", return_value=pool),
        patch.object(admin_routes, "_get_settings_manager", return_value=manager),
        patch.object(admin_routes, "_get_server_state", return_value=MagicMock()),
        patch.object(admin_routes, "_oq_a8_kernels_available", return_value=True),
        pytest.raises(admin_routes.HTTPException) as excinfo,
    ):
        await admin_routes.update_model_settings(
            "ling", admin_routes.ModelSettingsRequest(**update), is_admin=True
        )
    assert excinfo.value.status_code == 400
    assert "cannot both be enabled" in excinfo.value.detail
    assert manager.get_settings("ling").to_dict() == before
    assert ModelSettingsManager(tmp_path).get_settings("ling").to_dict() == before


@pytest.mark.asyncio
async def test_oq_a8_alone_is_persisted():
    pool, entry = _failed_pool()
    entry.config_model_type = "qwen3_5"
    settings = ModelSettings()

    with patch.object(admin_routes, "_oq_a8_kernels_available", return_value=True):
        await _update_settings(
            pool,
            settings,
            admin_routes.ModelSettingsRequest(
                a8_prefill_enabled=True, a8_prefill_min_tokens=256
            ),
        )

    assert settings.a8_prefill_enabled is True
    assert settings.a8_prefill_min_tokens == 256


@pytest.mark.asyncio
async def test_oq_a8_is_accepted_for_qwen4_exp_and_keeps_min_tokens():
    """Qwen3.8-Flash-Next shares the existing A8 setting (routed experts)."""
    pool, entry = _failed_pool()
    entry.config_model_type = "qwen4_exp"
    settings = ModelSettings()

    with patch.object(admin_routes, "_oq_a8_kernels_available", return_value=True):
        await _update_settings(
            pool,
            settings,
            admin_routes.ModelSettingsRequest(
                a8_prefill_enabled=True, a8_prefill_min_tokens=512
            ),
        )

    assert settings.a8_prefill_enabled is True
    assert settings.a8_prefill_min_tokens == 512


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "config_type", ["qwen4", "qwen4_exp_x", "qwen3", "qwen2", "llama", "gemma4", ""]
)
async def test_oq_a8_is_refused_outside_validated_families(config_type):
    """Only the exact ``qwen4_exp`` family is added, not every ``qwen4*``."""
    pool, entry = _failed_pool()
    entry.config_model_type = config_type
    settings = ModelSettings()

    with patch.object(admin_routes, "_oq_a8_kernels_available", return_value=True):
        with pytest.raises(admin_routes.HTTPException) as excinfo:
            await _update_settings(
                pool,
                settings,
                admin_routes.ModelSettingsRequest(a8_prefill_enabled=True),
            )

    assert excinfo.value.status_code == 400
    assert "Flash-Next" in excinfo.value.detail
    assert settings.a8_prefill_enabled is None


@pytest.mark.asyncio
async def test_oq_a8_for_qwen4_exp_still_conflicts_with_ane_prefill(tmp_path):
    from omlx.model_settings import ModelSettingsManager

    pool, entry = _failed_pool()
    entry.config_model_type = "qwen4_exp"
    manager = ModelSettingsManager(tmp_path)
    manager.set_settings("ling", ModelSettings())
    before = manager.get_settings("ling").to_dict()
    with (
        patch.object(admin_routes, "_get_engine_pool", return_value=pool),
        patch.object(admin_routes, "_get_settings_manager", return_value=manager),
        patch.object(admin_routes, "_get_server_state", return_value=MagicMock()),
        patch.object(admin_routes, "_oq_a8_kernels_available", return_value=True),
        pytest.raises(admin_routes.HTTPException) as excinfo,
    ):
        await admin_routes.update_model_settings(
            "ling",
            admin_routes.ModelSettingsRequest(
                a8_prefill_enabled=True, qwen35_ane_prefill_enabled=True
            ),
            is_admin=True,
        )
    assert excinfo.value.status_code == 400
    assert manager.get_settings("ling").to_dict() == before


@pytest.mark.parametrize(
    "config_type, expected",
    [
        ("qwen3_5", True),
        ("qwen3_5_moe", True),
        ("Qwen3-6", True),
        ("qwen3_8", True),
        ("qwen4_exp", True),
        ("Qwen4-Exp", True),
        ("qwen4_moe", True),
        ("qwen4", False),
        ("qwen4_exp_x", False),
        ("deepseek_v41", True),
        ("deepseek_v4", False),
        ("minimax_m3_vl", True),
        ("MiniMax-M3", True),
        ("minimax_m2", False),
        ("muse_glimmer", True),
        ("muse_spark", False),
        ("llama", False),
        (None, False),
    ],
)
def test_oq_a8_model_supported(config_type, expected):
    assert admin_routes._oq_a8_model_supported(config_type) is expected


@pytest.mark.parametrize(
    "config_type,kernels,expected",
    [("qwen3_5", True, True), ("qwen3_5", False, False), ("llama", True, False)],
)
def test_model_options_report_oq_a8_support(config_type, kernels, expected):
    with patch.object(admin_routes, "_oq_a8_kernels_available", return_value=kernels):
        options = admin_routes._model_options({"config_model_type": config_type}, None)
    assert options["a8_prefill_supported"] is expected


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["a8_prefill_enabled", "qwen35_ane_prefill_enabled"])
async def test_oqh_checkpoint_refuses_a8_and_ane_prefill(tmp_path, field):
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5", "omlx_oqh": {"version": 1}})
    )
    pool, entry = _failed_pool()
    entry.config_model_type = "qwen3_5"
    entry.model_path = str(tmp_path)
    settings = ModelSettings()

    with patch.object(admin_routes, "_oq_a8_kernels_available", return_value=True):
        options = admin_routes._model_options(
            {"config_model_type": "qwen3_5", "model_path": str(tmp_path)}, None
        )
        with pytest.raises(admin_routes.HTTPException) as excinfo:
            await _update_settings(
                pool, settings, admin_routes.ModelSettingsRequest(**{field: True})
            )

    assert options["a8_prefill_supported"] is False
    assert options["ane_prefill_backend"] is None
    assert excinfo.value.status_code == 400
    assert "oQh" in excinfo.value.detail
    assert getattr(settings, field) in (None, False)


@pytest.mark.asyncio
async def test_oq_a8_choice_is_kept_without_native_int8_kernels():
    """Without the kernels, A8 reaches only a Prefill Accelerator Mac's
    layers. The saved choice is kept, and changing the helper does not write
    one."""
    pool, entry = _failed_pool()
    entry.config_model_type = "qwen4_exp"
    settings = ModelSettings()

    with patch.object(admin_routes, "_oq_a8_kernels_available", return_value=False):
        await _update_settings(
            pool, settings, admin_routes.ModelSettingsRequest(a8_prefill_enabled=False)
        )
        assert settings.a8_prefill_enabled is False
        await _update_settings(
            pool, settings, admin_routes.ModelSettingsRequest(prefill_helper_node_id="m5")
        )
        await _update_settings(
            pool, settings, admin_routes.ModelSettingsRequest(prefill_helper_node_id=None)
        )
    assert settings.a8_prefill_enabled is False


@pytest.mark.asyncio
async def test_prefill_helper_choice_needs_a_model_that_gets_a_helper():
    """A text-only qwen3_5 conversion runs on an engine without a helper."""
    pool, entry = _failed_pool()
    entry.config_model_type = "qwen3_5"
    settings = ModelSettings()
    request = admin_routes.ModelSettingsRequest(prefill_helper_node_id="m5")
    with patch.object(admin_routes, "prepare_prefill_helper"):
        await _update_settings(pool, settings, request)
        assert settings.prefill_helper_node_id is None
        entry.engine_type = "vlm"
        await _update_settings(pool, settings, request)
    assert settings.prefill_helper_node_id == "m5"


@pytest.mark.asyncio
async def test_qwen4_ple_ssd_offload_is_persisted_for_qwen4_only():
    pool, entry = _failed_pool()
    entry.config_model_type = "qwen4_exp"
    settings = ModelSettings()

    await _update_settings(
        pool,
        settings,
        admin_routes.ModelSettingsRequest(qwen4_ple_ssd_offload=True),
    )

    assert settings.qwen4_ple_ssd_offload is True


@pytest.mark.asyncio
async def test_qwen4_ple_ssd_offload_is_ignored_for_other_models():
    pool, _ = _failed_pool()
    settings = ModelSettings()

    await _update_settings(
        pool,
        settings,
        admin_routes.ModelSettingsRequest(qwen4_ple_ssd_offload=True),
    )

    assert settings.qwen4_ple_ssd_offload is False


@pytest.mark.asyncio
async def test_deepseek_v41_engram_ssd_offload_is_persisted_for_v41_only():
    pool, entry = _failed_pool()
    entry.config_model_type = "deepseek_v41"
    settings = ModelSettings()

    await _update_settings(
        pool,
        settings,
        admin_routes.ModelSettingsRequest(deepseek_v41_engram_ssd_offload=True),
    )

    assert settings.deepseek_v41_engram_ssd_offload is True


@pytest.mark.asyncio
async def test_deepseek_v41_engram_ssd_offload_is_ignored_for_other_models():
    pool, _ = _failed_pool()
    settings = ModelSettings()

    await _update_settings(
        pool,
        settings,
        admin_routes.ModelSettingsRequest(deepseek_v41_engram_ssd_offload=True),
    )

    assert settings.deepseek_v41_engram_ssd_offload is False


@pytest.mark.asyncio
async def test_auto_type_keeps_text_only_qwen4_on_the_vlm_engine(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}))
    pool, entry = _failed_pool()
    entry.model_path = str(tmp_path)
    entry.config_model_type = "qwen4_moe"
    entry.engine_type = "vlm"

    await _update_settings(
        pool,
        ModelSettings(),
        admin_routes.ModelSettingsRequest(model_type_override=None),
    )

    assert (entry.model_type, entry.engine_type) == ("llm", "vlm")


@pytest.mark.asyncio
async def test_qwen4_mtp_setting_accepts_embedded_head(tmp_path):
    _write_qwen4_mtp_checkpoint(tmp_path, embedded_mtp=True)
    pool, entry = _failed_pool()
    entry.model_path = str(tmp_path)
    entry.config_model_type = "qwen4_exp"
    settings = ModelSettings()

    await _update_settings(
        pool,
        settings,
        admin_routes.ModelSettingsRequest(mtp_enabled=True),
    )

    assert settings.mtp_enabled is True


@pytest.mark.asyncio
async def test_qwen4_mtp_setting_rejects_nextn_only_layout(tmp_path):
    _write_qwen4_mtp_checkpoint(tmp_path, embedded_mtp=False)
    pool, entry = _failed_pool()
    entry.model_path = str(tmp_path)
    entry.config_model_type = "qwen4_exp"
    settings = ModelSettings()

    with pytest.raises(admin_routes.HTTPException) as exc_info:
        await _update_settings(
            pool,
            settings,
            admin_routes.ModelSettingsRequest(mtp_enabled=True),
        )

    assert exc_info.value.status_code == 400
    assert "native nextn layers are not supported" in exc_info.value.detail
    assert settings.mtp_enabled is False


@pytest.mark.asyncio
async def test_minimax_m3_mtp_setting_accepts_bundled_dspark(tmp_path):
    _write_minimax_m3_checkpoint(tmp_path, dspark=True)
    pool, entry = _failed_pool()
    entry.model_path = str(tmp_path)
    entry.config_model_type = "minimax_m3_vl"
    settings = ModelSettings()

    await _update_settings(
        pool,
        settings,
        admin_routes.ModelSettingsRequest(mtp_enabled=True),
    )

    assert settings.mtp_enabled is True


@pytest.mark.asyncio
async def test_minimax_m3_mtp_setting_rejects_missing_dspark(tmp_path):
    _write_minimax_m3_checkpoint(tmp_path, dspark=False)
    pool, entry = _failed_pool()
    entry.model_path = str(tmp_path)
    entry.config_model_type = "minimax_m3_vl"
    settings = ModelSettings()

    with pytest.raises(admin_routes.HTTPException) as exc_info:
        await _update_settings(
            pool,
            settings,
            admin_routes.ModelSettingsRequest(mtp_enabled=True),
        )

    assert exc_info.value.status_code == 400
    assert "no bundled dspark/ draft" in exc_info.value.detail
    assert settings.mtp_enabled is False


@pytest.mark.asyncio
async def test_qwen_ane_prefill_rejects_invalid_block_size():
    pool, entry = _failed_pool()
    entry.config_model_type = "qwen3_5"

    with pytest.raises(admin_routes.HTTPException, match="multiple of 64"):
        await _update_settings(
            pool,
            ModelSettings(),
            admin_routes.ModelSettingsRequest(qwen35_ane_prefill_sequence_length=2000),
        )


@pytest.mark.asyncio
async def test_qwen_ane_prefill_rejects_tail_threshold_at_block_size():
    pool, entry = _failed_pool()
    entry.config_model_type = "qwen3_5"

    with pytest.raises(admin_routes.HTTPException, match="less than"):
        await _update_settings(
            pool,
            ModelSettings(),
            admin_routes.ModelSettingsRequest(
                qwen35_ane_prefill_tail_padding_min_tokens=2048
            ),
        )


@pytest.mark.asyncio
async def test_qwen_ane_prefill_rejects_fused_down_above_half_fraction():
    """Fused reuses the MLP fraction for down; above 0.50 the loader raises
    and ANE prefill silently disables, so the save must be rejected."""
    pool, entry = _failed_pool()
    entry.config_model_type = "qwen3_5"
    settings = ModelSettings()
    settings.qwen35_ane_prefill_fraction = 0.53

    with pytest.raises(admin_routes.HTTPException, match="0.50 or"):
        await _update_settings(
            pool,
            settings,
            admin_routes.ModelSettingsRequest(qwen35_ane_prefill_fused_down=True),
        )


@pytest.mark.asyncio
async def test_qwen_ane_prefill_allows_fused_down_at_half_fraction():
    pool, entry = _failed_pool()
    entry.config_model_type = "qwen3_5"
    settings = ModelSettings()

    await _update_settings(
        pool,
        settings,
        admin_routes.ModelSettingsRequest(
            qwen35_ane_prefill_fused_down=True,
            qwen35_ane_prefill_fraction=0.5,
        ),
    )

    assert settings.qwen35_ane_prefill_fused_down is True
    assert settings.qwen35_ane_prefill_fraction == 0.5


@pytest.mark.asyncio
async def test_qwen_ane_prefill_rejects_other_model_families():
    pool, entry = _failed_pool()
    entry.config_model_type = "gemma4"

    with pytest.raises(admin_routes.HTTPException, match="ANE prefill is unavailable"):
        await _update_settings(
            pool,
            ModelSettings(),
            admin_routes.ModelSettingsRequest(qwen35_ane_prefill_enabled=True),
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("depth", [3, 4, 5, 6, 8])
async def test_mtp_draft_tokens_is_persisted_not_dropped(depth):
    """#2823: mtp_adaptive_max_depth used to be silently discarded by PUT."""
    pool, _ = _failed_pool()
    settings = ModelSettings(mtp_adaptive_max_depth=None, mtp_fixed_depth=2)

    result = await _update_settings(
        pool,
        settings,
        admin_routes.ModelSettingsRequest(
            mtp_adaptive_max_depth=depth, mtp_fixed_depth=None
        ),
    )

    assert settings.mtp_adaptive_max_depth == depth
    assert result["settings"]["mtp_adaptive_max_depth"] == depth

    assert settings.mtp_fixed_depth is None


@pytest.mark.asyncio
async def test_preserve_thinking_and_turboquant_skip_last_are_persisted():
    """Same silent-drop class as #2823 for the other two engine settings."""
    pool, _ = _failed_pool()
    settings = ModelSettings(
        preserve_thinking=False,
        turboquant_skip_last=True,
    )

    result = await _update_settings(
        pool,
        settings,
        admin_routes.ModelSettingsRequest(
            preserve_thinking=True,
            turboquant_skip_last=False,
        ),
    )

    assert settings.preserve_thinking is True
    assert settings.turboquant_skip_last is False
    assert result["settings"]["preserve_thinking"] is True
    assert result["settings"]["turboquant_skip_last"] is False


@pytest.mark.asyncio
async def test_mtp_fixed_depth_is_persisted_and_cleared():
    pool, _ = _failed_pool()
    settings = ModelSettings()

    result = await _update_settings(
        pool, settings, admin_routes.ModelSettingsRequest(mtp_fixed_depth=4)
    )
    assert settings.mtp_fixed_depth == 4
    assert result["settings"]["mtp_fixed_depth"] == 4

    await _update_settings(
        pool, settings, admin_routes.ModelSettingsRequest(mtp_fixed_depth=None)
    )
    assert settings.mtp_fixed_depth is None


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["mtp_adaptive_max_depth", "mtp_fixed_depth"])
@pytest.mark.parametrize("value", [0, 9])
async def test_mtp_depth_rejects_out_of_range_values(field, value):
    pool, _ = _failed_pool()

    with pytest.raises(admin_routes.HTTPException, match="must be between 1 and 8"):
        await _update_settings(
            pool,
            ModelSettings(),
            admin_routes.ModelSettingsRequest(**{field: value}),
        )


@pytest.mark.parametrize("value", [0, -5])
def test_output_token_caps_below_one_are_rejected(value):
    # The global route applies the runtime copy before validate().
    with pytest.raises(pydantic.ValidationError, match="max_tokens"):
        admin_routes.ModelSettingsRequest(max_tokens=value)
    with pytest.raises(pydantic.ValidationError, match="sampling_max_tokens"):
        admin_routes.GlobalSettingsRequest(sampling_max_tokens=value)


def test_unknown_settings_fields_are_rejected_loudly():
    """Unknown keys must 422 instead of silently returning success:true."""
    import pydantic

    with pytest.raises(pydantic.ValidationError, match="bogus_field"):
        # Simulate a client sending a field that has no admin-PUT support.
        admin_routes.ModelSettingsRequest(mtp_adaptive_max_depth=8, bogus_field=1)


@pytest.mark.asyncio
async def test_turboquant_skip_last_null_preserves_default_true():
    """null = clear to the model default; it must not flip the default to
    False via bool(None) (review feedback on the silent-drop fix)."""
    pool, _ = _failed_pool()
    settings = ModelSettings()  # default turboquant_skip_last=True

    result = await _update_settings(
        pool,
        settings,
        admin_routes.ModelSettingsRequest(turboquant_skip_last=None),
    )

    assert settings.turboquant_skip_last is True
    assert result["settings"]["turboquant_skip_last"] is True


def test_runtime_signature_gates_mtp_depth_on_lightning_mtp():
    """mtp_adaptive_max_depth must be part of the engine runtime signature only
    while Lightning MTP (mtp_enabled) is active (review feedback), so a depth
    change reloads a loaded engine, but a stale value never forces one."""
    from omlx.engine_pool import EnginePool

    pool = EnginePool()

    depth_3_on = ModelSettings(mtp_enabled=True, mtp_adaptive_max_depth=3)
    depth_8_on = ModelSettings(mtp_enabled=True, mtp_adaptive_max_depth=8)
    depth_3_off = ModelSettings(mtp_enabled=False, mtp_adaptive_max_depth=3)
    depth_8_off = ModelSettings(mtp_enabled=False, mtp_adaptive_max_depth=8)

    on_keys = {k for k, _ in pool._engine_runtime_signature("m", depth_3_on)}
    assert "mtp_adaptive_max_depth" in on_keys
    off_keys = {k for k, _ in pool._engine_runtime_signature("m", depth_3_off)}
    assert "mtp_adaptive_max_depth" not in off_keys

    # Active MTP: different depths produce different signatures (reload).
    assert pool._engine_runtime_signature(
        "m", depth_3_on
    ) != pool._engine_runtime_signature("m", depth_8_on)
    # Inactive MTP: the value is invisible to the signature (no reload).
    assert pool._engine_runtime_signature(
        "m", depth_3_off
    ) == pool._engine_runtime_signature("m", depth_8_off)


def test_runtime_signature_treats_an_unset_draft_quant_as_4_bit():
    pool = EnginePool()

    def signature(**fields):
        settings = ModelSettings(
            dflash_enabled=True, dflash_draft_model="/draft", **fields
        )
        return dict(pool._engine_runtime_signature("m", settings))

    unset = signature()
    assert unset == signature(
        dflash_draft_quant_enabled=True,
        dflash_draft_quant_weight_bits=4,
        dflash_draft_quant_group_size=64,
    )
    off = signature(dflash_draft_quant_enabled=False)
    assert unset != off
    assert "dflash_draft_quant_weight_bits" not in off


def test_runtime_signature_reloads_qwen35_family_for_a_yarn_window():
    pool = EnginePool()
    pool._entries["q"] = EngineEntry(
        model_id="q",
        model_path="/tmp/q",
        model_type="vlm",
        engine_type="vlm",
        estimated_size=1,
        config_model_type="qwen4_exp",
        model_context_length=262144,
    )

    def signature(window):
        return dict(
            pool._engine_runtime_signature(
                "q", ModelSettings(max_context_window=window)
            )
        )

    assert "yarn_factor" not in signature(None)
    assert "yarn_factor" not in signature(262144)
    assert signature(524288)["yarn_factor"] != signature(1048576)["yarn_factor"]

    pool._entries["q"].config_model_type = "llama"
    assert "yarn_factor" not in signature(1048576)


@pytest.mark.asyncio
async def test_parked_dflash_draft_path_does_not_block_saves(tmp_path):
    pool, _ = _failed_pool()
    deleted = str(tmp_path / "deleted-draft")
    settings = ModelSettings(dflash_enabled=True, dflash_draft_model=deleted)

    await _update_settings(
        pool, settings, admin_routes.ModelSettingsRequest(temperature=0.3)
    )
    await _update_settings(
        pool,
        settings,
        admin_routes.ModelSettingsRequest(
            dflash_enabled=False, dflash_draft_model=deleted
        ),
    )

    assert settings.dflash_enabled is False
    assert settings.dflash_draft_model == deleted


@pytest.mark.asyncio
async def test_enabling_dflash_over_a_deleted_draft_path_is_rejected(tmp_path):
    pool, _ = _failed_pool()
    deleted = str(tmp_path / "deleted-draft")
    manager = MagicMock()
    manager.get_settings.side_effect = lambda _: ModelSettings(
        dflash_draft_model=deleted
    )

    with (
        patch("omlx.admin.routes._get_engine_pool", return_value=pool),
        patch("omlx.admin.routes._get_settings_manager", return_value=manager),
        patch("omlx.admin.routes._get_server_state", return_value=MagicMock()),
        patch.object(admin_routes, "dflash_compatibility", return_value=(True, "")),
    ):
        for payload in (
            {"dflash_enabled": True},
            {"dflash_enabled": True, "dflash_draft_model": deleted},
        ):
            request = admin_routes.ModelSettingsRequest(**payload)
            with pytest.raises(HTTPException) as exc:
                await admin_routes.update_model_settings("ling", request, is_admin=True)
            assert exc.value.status_code == 422

    manager.set_settings.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("model_type,accepted", [("qwen3_5", True), ("gemma4", False)])
async def test_paroquant_dflash_allows_only_qwen_targets(
    tmp_path, model_type, accepted
):
    pool, entry = _failed_pool()
    entry.model_path = str(tmp_path)
    entry.config_model_type = model_type
    entry.engine_type = "vlm"
    (tmp_path / "config.json").write_text(
        json.dumps({"quantization_config": {"quant_method": "paroquant"}})
    )
    settings = ModelSettings()
    request = admin_routes.ModelSettingsRequest(dflash_enabled=True)

    if accepted:
        await _update_settings(pool, settings, request)
        assert settings.dflash_enabled is True
    else:
        with pytest.raises(HTTPException) as exc:
            await _update_settings(pool, settings, request)
        assert exc.value.status_code == 400
        assert exc.value.detail == admin_routes._PAROQUANT_REASON


@pytest.mark.asyncio
async def test_turning_a_helper_off_tells_that_mac_to_forget_this_one():
    pool, entry = _failed_pool()
    entry.config_model_type = "qwen4_exp"
    settings = ModelSettings(prefill_helper_node_id="m5")
    released = []
    with (
        patch.object(admin_routes, "prepare_prefill_helper"),
        patch.object(admin_routes, "release_prefill_helper", released.append),
        patch("omlx.admin.routes._get_settings_manager") as manager_getter,
        patch("omlx.admin.routes._get_engine_pool", return_value=pool),
        patch("omlx.admin.routes._get_server_state", return_value=MagicMock()),
    ):
        manager = manager_getter.return_value
        manager.get_settings.return_value = copy.deepcopy(settings)

        def save(_, updated, *, replace_lora):
            settings.__dict__.update(updated.__dict__)

        manager.set_settings.side_effect = save
        manager.get_all_settings.return_value = {"ling": settings}
        await admin_routes.update_model_settings(
            "ling",
            admin_routes.ModelSettingsRequest(prefill_helper_node_id=None),
            is_admin=True,
        )
        await asyncio.get_running_loop().shutdown_default_executor()
    assert settings.prefill_helper_node_id is None
    assert released == ["m5"]


@pytest.mark.asyncio
async def test_deleting_a_model_releases_its_helper():
    manager = MagicMock()
    manager.get_settings.return_value = ModelSettings(prefill_helper_node_id="m5")
    manager.get_all_settings.return_value = {"other": ModelSettings()}
    released = []
    with (
        patch("omlx.admin.routes._get_settings_manager", return_value=manager),
        patch.object(admin_routes, "release_prefill_helper", released.append),
    ):
        admin_routes._refresh_pool_after_delete("ling", MagicMock(), MagicMock())
        await asyncio.get_running_loop().shutdown_default_executor()
    manager.delete_settings.assert_called_once_with("ling")
    assert released == ["m5"]


@pytest.mark.asyncio
async def test_lora_adapter_set_saves_and_validates(tmp_path):
    pool, entry = _failed_pool()
    entry.model_path = str(tmp_path)
    config = {"num_hidden_layers": 1, "hidden_size": 2}
    (tmp_path / "config.json").write_text(json.dumps(config))
    good = _write_lora_adapter(tmp_path / "tone")
    pi = _write_lora_adapter(tmp_path / "pi")

    settings = ModelSettings()
    await _update_settings(
        pool,
        settings,
        admin_routes.ModelSettingsRequest(
            lora_adapters={"tone": str(good), "pi": str(pi)}
        ),
    )
    assert settings.lora_adapters == {"tone": str(good), "pi": str(pi)}

    # One broken member rejects the whole save.
    with pytest.raises(HTTPException) as broken:
        await _update_settings(
            pool,
            ModelSettings(),
            admin_routes.ModelSettingsRequest(
                lora_adapters={"tone": str(good), "ghost": str(tmp_path / "ghost")}
            ),
        )
    assert broken.value.status_code == 422
    assert "ghost" in str(broken.value.detail)


@pytest.fixture
def adapter_admin(tmp_path, monkeypatch):
    pool, entry = _failed_pool()
    entry.model_path = str(tmp_path)
    config = {"num_hidden_layers": 1, "hidden_size": 2}
    (tmp_path / "config.json").write_text(json.dumps(config))
    manager = ModelSettingsManager(tmp_path)
    pool._settings_manager = manager
    monkeypatch.setattr(admin_routes, "_get_engine_pool", lambda: pool)
    monkeypatch.setattr(admin_routes, "_get_settings_manager", lambda: manager)
    monkeypatch.setattr(admin_routes, "_get_server_state", lambda: None)
    return pool, entry, manager, str(_write_lora_adapter(tmp_path / "tone"))


async def _save_adapter_settings(**fields):
    request = admin_routes.ModelSettingsRequest(**fields)
    return await admin_routes.update_model_settings("ling", request, is_admin=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("width", [2, 4])
async def test_picker_preserves_saved_paths_for_one_adapter(
    adapter_admin, tmp_path, monkeypatch, width
):
    pool, _, manager, path = adapter_admin
    monkeypatch.setenv("HOME", str(tmp_path))
    pool._lora_adapters = {"discovered": path}
    selected = {"tone": path, "default": "~/tone"}
    manager.set_settings("ling", ModelSettings(lora_adapters=selected))
    config = {"num_hidden_layers": 1, "hidden_size": width}
    (tmp_path / "config.json").write_text(json.dumps(config))

    listed = await admin_routes.list_lora_adapters("ling", is_admin=True)

    assert listed["selections"] == selected
    (row,) = listed["adapters"]
    assert row["id"] == "discovered"
    assert row["path"] == "~/tone"
    assert row["aliases"] == [path]
    if width == 2:
        assert row["problem"] is None
    else:
        assert "model width 4" in row["problem"]


@pytest.mark.asyncio
async def test_picker_reports_invalid_settings_until_explicit_clear(adapter_admin):
    _, _, manager, _ = adapter_admin
    manager.settings_file.write_text(
        json.dumps({"models": {"ling": {"lora_adapters": {"tone": None}}}})
    )
    manager._load()

    listed = await admin_routes.list_lora_adapters("ling", is_admin=True)
    assert listed["selections"] == {}
    assert listed["adapters"] == []
    assert "Invalid LoRA settings" in listed["settings_error"]

    await _save_adapter_settings(lora_adapters=None)
    cleared = await admin_routes.list_lora_adapters("ling", is_admin=True)
    assert cleared["settings_error"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize("clear", [True, False])
async def test_repair_invalid_saved_lora_without_losing_settings(adapter_admin, clear):
    pool, entry, manager, adapter = adapter_admin
    manager.settings_file.write_text(
        json.dumps({"models": {"ling": {"lora_adapters": {"tone": None}}}})
    )
    manager._load()
    await _save_adapter_settings(top_k=17)
    with pytest.raises(ModelUnavailableError, match="Invalid LoRA settings"):
        await pool.get_engine("ling", _lease=True)
    assert entry.in_use == 0

    routes = {} if clear else {"tone": adapter}
    await _save_adapter_settings(lora_adapters=routes)
    assert manager.lora_settings_error("ling") is None
    restored = ModelSettingsManager(manager.base_path)
    assert restored.lora_settings_error("ling") is None
    assert restored.get_settings("ling").lora_adapters == (routes or None)
    assert restored.get_settings("ling").top_k == 17


@pytest.mark.asyncio
async def test_default_edit_cannot_discard_invalid_named_registry(adapter_admin):
    _, _, manager, adapter = adapter_admin
    invalid = {"tone": None, "keep": adapter}
    manager.settings_file.write_text(
        json.dumps({"models": {"ling": {"lora_adapters": invalid}}})
    )
    manager._load()
    with pytest.raises(HTTPException, match="LoRA") as exc:
        await _save_adapter_settings(lora_adapter=adapter)
    assert exc.value.status_code == 409
    assert manager.lora_settings_error("ling")
    stored = json.loads(manager.settings_file.read_text())["models"]["ling"]
    assert stored["lora_adapters"] == invalid


@pytest.mark.asyncio
async def test_invalid_saved_profile_requires_repair_before_rename(adapter_admin):
    _, _, manager, adapter = adapter_admin
    manager.save_profile(
        "ling", "alt", "Alt", None, {"lora_adapter": adapter}, expose_as_model=True
    )
    saved = json.loads(manager.profiles_file.read_text())
    saved["profiles"]["ling"]["alt"]["settings"] = {
        "lora_adapter": False,
        "lora_adapters": {},
    }
    manager.profiles_file.write_text(json.dumps(saved))
    manager._load_profiles()

    with pytest.raises(HTTPException, match="LoRA") as exc:
        await admin_routes.update_model_profile(
            "ling",
            "alt",
            admin_routes.UpdateProfileRequest(display_name="Rename"),
            True,
        )
    assert exc.value.status_code == 400
    await admin_routes.update_model_profile(
        "ling",
        "alt",
        admin_routes.UpdateProfileRequest(settings={"lora_adapter": adapter}),
        True,
    )
    restored = ModelSettingsManager(manager.base_path)
    assert restored.apply_profile("ling", "alt").lora_adapter == adapter


@pytest.mark.asyncio
async def test_legacy_edits_only_change_the_default_adapter(adapter_admin, tmp_path):
    _, _, manager, first = adapter_admin
    second = str(_write_lora_adapter(tmp_path / "other"))
    await _save_adapter_settings(lora_adapters={"tone": first, "default": first})
    await _save_adapter_settings(lora_adapter=second)
    saved = ModelSettingsManager(tmp_path).get_settings("ling")
    assert saved.lora_adapters == {"tone": first, "default": second}
    assert saved.lora_adapter == second

    await _save_adapter_settings(lora_adapter=None)
    assert manager.get_settings("ling").lora_adapters == {"tone": first}
    await _save_adapter_settings(lora_adapter=second)
    await _save_adapter_settings(lora_adapters={})
    saved = ModelSettingsManager(tmp_path).get_settings("ling")
    assert saved.lora_adapter is None
    assert saved.lora_adapters is None


@pytest.mark.parametrize(
    "name",
    [
        "",
        "  ",
        "a b",
        "a:b",
        "a/b",
        "a?b",
        "a#b",
        "Default",
        "__proto__",
        "constructor",
    ],
)
def test_reject_unaddressable_adapter_names(name):
    with pytest.raises(pydantic.ValidationError, match="adapter name"):
        admin_routes.ModelSettingsRequest(lora_adapters={name: "adapter"})


@pytest.mark.asyncio
@pytest.mark.parametrize("collision", ["profile", "model", "alias"])
async def test_adapter_name_must_not_shadow_existing_routes(adapter_admin, collision):
    pool, _, manager, path = adapter_admin
    manager.set_settings("ling", ModelSettings(model_alias="short"))
    if collision == "profile":
        manager.save_profile(
            "ling", "tone", "Tone", None, {"top_k": 8}, expose_as_model=True
        )
    elif collision == "model":
        pool._entries["LING:TONE"] = copy.copy(pool.get_entry("ling"))
    else:
        manager.set_settings("other", ModelSettings(model_alias="short:tone"))

    with pytest.raises(HTTPException, match="conflict") as exc:
        await _save_adapter_settings(lora_adapters={"tone": path})
    assert exc.value.status_code == 400
    assert manager.get_settings("ling").lora_adapters is None


@pytest.mark.asyncio
@pytest.mark.parametrize("conflict", ["alias", "directory", "profile"])
async def test_prefixed_adapter_checks_provider_fallback(adapter_admin, conflict):
    pool, entry, manager, path = adapter_admin
    if conflict == "directory":
        pool._entries["MINI:TONE"] = copy.copy(entry)
    elif conflict == "alias":
        manager.set_settings("other", ModelSettings(model_alias="mini:tone"))
    else:
        manager.save_profile(
            "mini", "tone", "Tone", None, {"top_k": 8}, expose_as_model=True
        )

    with pytest.raises(HTTPException, match="conflict") as exc:
        await _save_adapter_settings(
            model_alias="org/mini", lora_adapters={"tone": path}
        )
    assert exc.value.status_code == 400
    assert manager.get_settings("ling").lora_adapters is None


@pytest.mark.asyncio
async def test_provider_fallback_cannot_take_existing_adapter_id(adapter_admin):
    _, _, manager, path = adapter_admin
    manager.set_settings(
        "other", ModelSettings(model_alias="org/ling", lora_adapters={"tone": path})
    )
    with pytest.raises(HTTPException, match="conflict"):
        await _save_adapter_settings(model_alias="ling:tone")
    with pytest.raises(ValueError, match="conflict"):
        manager.save_profile(
            "ling", "tone", "Tone", None, {"top_k": 8}, expose_as_model=True
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("profile_first", [True, False])
async def test_prefixed_alias_cannot_resolve_to_a_profile(adapter_admin, profile_first):
    _, _, manager, path = adapter_admin
    if profile_first:
        manager.save_profile(
            "mini", "small", "Small", None, {"top_k": 8}, expose_as_model=True
        )
        with pytest.raises(HTTPException, match="conflict") as exc:
            await _save_adapter_settings(
                model_alias="org/mini:small", lora_adapters={"go": path}
            )
        assert exc.value.status_code == 400
    else:
        await _save_adapter_settings(
            model_alias="org/mini:small", lora_adapters={"go": path}
        )
        with pytest.raises(ValueError, match="conflict"):
            manager.save_profile(
                "mini", "small", "Small", None, {"top_k": 8}, expose_as_model=True
            )


@pytest.mark.asyncio
async def test_alias_cannot_take_an_existing_adapter_id(adapter_admin):
    _, _, manager, path = adapter_admin
    manager.set_settings("other", ModelSettings(lora_adapters={"tone": path}))
    with pytest.raises(HTTPException, match="conflict"):
        await _save_adapter_settings(model_alias="other:tone")
    assert manager.get_settings("ling").model_alias is None


@pytest.mark.asyncio
@pytest.mark.parametrize("override", ["embedding", "vlm"])
async def test_invalid_named_adapter_save_leaves_engine_type_unchanged(
    adapter_admin, override
):
    _, entry, manager, path = adapter_admin
    with pytest.raises(HTTPException, match="LoRA"):
        await _save_adapter_settings(
            model_type_override=override, lora_adapters={"tone": path}
        )
    assert (entry.model_type, entry.engine_type) == ("llm", "batched")
    assert manager.get_settings("ling").lora_adapters is None


@pytest.mark.asyncio
async def test_failed_adapter_save_keeps_the_live_engine_type(adapter_admin):
    _, entry, manager, path = adapter_admin
    with (
        patch.object(manager, "set_settings", side_effect=OSError("disk full")),
        pytest.raises(OSError, match="disk full"),
    ):
        await _save_adapter_settings(
            model_type_override="vlm", lora_adapters={"default": path}
        )
    assert (entry.model_type, entry.engine_type) == ("llm", "batched")


@pytest.mark.asyncio
async def test_exposed_profile_checks_its_new_default_path(adapter_admin, tmp_path):
    _, _, manager, path = adapter_admin
    manager.set_settings("ling", ModelSettings(lora_adapters={"tone": path}))
    request = admin_routes.CreateProfileRequest(
        name="missing",
        display_name="Missing",
        settings={"lora_adapter": str(tmp_path / "absent")},
        expose_as_model=True,
    )
    with pytest.raises(HTTPException) as exc:
        await admin_routes.create_model_profile("ling", request, is_admin=True)
    assert exc.value.status_code == 422
    assert manager.get_profile("ling", "missing") is None


def test_adapter_names_must_be_distinct_in_model_discovery():
    with pytest.raises(pydantic.ValidationError, match="Duplicate"):
        admin_routes.ModelSettingsRequest(lora_adapters={"tone": "a", "Tone": "b"})


@pytest.mark.asyncio
async def test_distributed_model_rejects_local_adapter(adapter_admin, monkeypatch):
    pool, _, manager, path = adapter_admin
    deployment = MagicMock(tensor_parallel_size=2)
    monkeypatch.setattr(
        pool, "_distributed_deployment_for_entry", lambda entry: deployment
    )
    with pytest.raises(HTTPException, match="local MLX"):
        await _save_adapter_settings(lora_adapters={"tone": path})
    assert manager.get_settings("ling").lora_adapters is None


@pytest.mark.asyncio
async def test_vision_model_can_use_a_default_adapter(adapter_admin):
    _, entry, manager, path = adapter_admin
    entry.engine_type = "vlm"
    entry.model_type = "vlm"
    await _save_adapter_settings(lora_adapters={"default": path})
    assert manager.get_settings("ling").lora_adapter == path


@pytest.mark.asyncio
async def test_resending_unchanged_adapter_set_keeps_loaded_engine(adapter_admin):
    pool, entry, _, path = adapter_admin
    await _save_adapter_settings(lora_adapters={"tone": path})
    entry.engine = object()
    shutil.rmtree(path)
    with patch.object(pool, "request_unload", new=AsyncMock()) as unload:
        result = await _save_adapter_settings(lora_adapters={"tone": path}, top_k=12)
    assert result["requires_reload"] is False
    unload.assert_not_awaited()


@pytest.mark.asyncio
async def test_exposing_saved_lora_profile_rechecks_engine_type(adapter_admin):
    _, entry, manager, path = adapter_admin
    manager.save_profile("ling", "alt", "Alt", None, {"lora_adapter": path})
    entry.engine_type = "embedding"
    with pytest.raises(HTTPException, match="LoRA"):
        await admin_routes.update_model_profile(
            "ling",
            "alt",
            admin_routes.UpdateProfileRequest(expose_as_model=True),
            is_admin=True,
        )
    assert not manager.get_profile("ling", "alt")["expose_as_model"]


@pytest.mark.asyncio
async def test_adapter_alias_cannot_shadow_physical_model_case_insensitively(
    adapter_admin,
):
    pool, _, manager, path = adapter_admin
    pool._entries["other"] = copy.copy(pool.get_entry("ling"))
    with pytest.raises(HTTPException, match="conflicts with model directory"):
        await _save_adapter_settings(model_alias="OTHER", lora_adapters={"tone": path})
    assert manager.get_settings("ling").model_alias is None


@pytest.mark.parametrize("path", ["bad\x00path", "~missing-omlx-test-user/adapter"])
def test_unresolvable_adapter_path_is_a_validation_error(adapter_admin, path):
    app = FastAPI()
    app.put("/models/{model_id}/settings")(admin_routes.update_model_settings)
    app.dependency_overrides[admin_routes.require_admin] = lambda: True
    with TestClient(app) as client:
        response = client.put(
            "/models/ling/settings", json={"lora_adapters": {"tone": path}}
        )
    assert response.status_code == 422
    assert "tone" in response.text
    assert adapter_admin[2].get_settings("ling").lora_adapters is None


def test_ane_prefill_budget_error_rejects_invalid_causal_combinations():
    base = {
        "qwen35_ane_prefill_enabled": True,
        "qwen35_ane_prefill_fraction": 0.96,
        "qwen35_ane_prefill_dual_ane": True,
        "qwen35_ane_prefill_gdn": True,
        "qwen35_ane_prefill_causal_pipeline": True,
    }
    assert admin_routes._ane_prefill_budget_error(base, "qwen3_5") is None
    assert (
        admin_routes._ane_prefill_budget_error(
            {**base, "qwen35_ane_prefill_fused_down": True}, "qwen3_5"
        )
        is not None
    )
    assert (
        admin_routes._ane_prefill_budget_error(
            {**base, "qwen35_ane_prefill_cpu_enabled": True}, "qwen3_5"
        )
        is not None
    )
    assert (
        admin_routes._ane_prefill_budget_error(
            {**base, "qwen35_ane_prefill_dual_ane": False}, "qwen3_5"
        )
        is not None
    )
    assert (
        admin_routes._ane_prefill_budget_error(
            {**base, "qwen35_ane_prefill_gdn": False}, "qwen3_5"
        )
        is not None
    )
