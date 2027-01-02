# SPDX-License-Identifier: Apache-2.0
"""Tests for omlx.model_settings module."""

import json
import tempfile
from pathlib import Path

import pytest

from omlx.exceptions import InvalidRequestError
from omlx.model_profiles import filter_profile_fields, rename_legacy_fields
from omlx.model_settings import (
    PROFILES_VERSION,
    SETTINGS_VERSION,
    ModelSettings,
    ModelSettingsManager,
    a8_prefill_on,
    ced_prefill_on,
    dflash_draft_quant_on,
    glimmer_int8_attention_on,
    lora_adapter_conflict,
    merge_chat_template_request_kwargs,
    resolve_lora_conflicts,
    resolve_qwen35_prefill_conflicts,
    resolve_vlm_mtp_conflicts,
)


def test_glimmer_attention_follows_a8_on_the_local_bf16_path():
    assert not glimmer_int8_attention_on(ModelSettings())
    saved = ModelSettings(a8_prefill_enabled=True).to_dict()
    assert glimmer_int8_attention_on(saved)
    assert not glimmer_int8_attention_on(dict(saved, activation_fp16_enabled=True))
    assert not glimmer_int8_attention_on(dict(saved, turboquant_kv_enabled=True))
    assert not glimmer_int8_attention_on(dict(saved, prefill_helper_node_id="helper"))


class TestModelSettings:
    """Tests for ModelSettings dataclass."""

    def test_defaults(self):
        """Test default values."""
        settings = ModelSettings()
        assert settings.max_context_window is None
        assert settings.max_tokens is None
        assert settings.temperature is None
        assert settings.top_p is None
        assert settings.top_k is None
        assert settings.repetition_penalty is None
        assert settings.force_sampling is False
        assert settings.is_pinned is False
        assert settings.is_default is False
        assert settings.is_favorite is False
        # Issue #926: opt-in per model. Default off.
        assert settings.trust_remote_code is False

    def test_trust_remote_code_roundtrip(self):
        """Test trust_remote_code field survives to_dict -> from_dict roundtrip."""
        original = ModelSettings(trust_remote_code=True)
        d = original.to_dict()
        assert d["trust_remote_code"] is True
        restored = ModelSettings.from_dict(d)
        assert restored.trust_remote_code is True

    def test_is_favorite_roundtrip(self):
        """Test is_favorite field survives to_dict -> from_dict roundtrip."""
        original = ModelSettings(is_favorite=True)
        d = original.to_dict()
        assert d["is_favorite"] is True
        restored = ModelSettings.from_dict(d)
        assert restored.is_favorite is True

    def test_moe_expert_offload_defaults(self):
        """Expert offload is opt-in, at 25% residency."""
        settings = ModelSettings()
        assert settings.moe_expert_offload_enabled is False
        assert settings.moe_expert_offload_resident_fraction == 0.25

    def test_moe_expert_offload_roundtrip(self):
        """Both offload fields survive to_dict -> from_dict."""
        original = ModelSettings(
            moe_expert_offload_enabled=True,
            moe_expert_offload_resident_fraction=0.5,
        )
        d = original.to_dict()
        assert d["moe_expert_offload_enabled"] is True
        restored = ModelSettings.from_dict(d)
        assert restored.moe_expert_offload_enabled is True
        assert restored.moe_expert_offload_resident_fraction == 0.5

    def test_moe_expert_offload_fraction_out_of_range_rejected(self):
        """Residency outside (0, 1] fails at construction, not at load."""
        with pytest.raises(ValueError, match="resident_fraction"):
            ModelSettings(moe_expert_offload_resident_fraction=0.0)
        with pytest.raises(ValueError, match="resident_fraction"):
            ModelSettings(moe_expert_offload_resident_fraction=1.5)

    def test_moe_expert_offload_rejects_fp16_recast(self):
        """The recast cannot reach the offload slots, so the combo is rejected."""
        with pytest.raises(ValueError, match="float16 activation recast"):
            ModelSettings(moe_expert_offload_enabled=True, activation_fp16_enabled=True)

    def test_guided_grammar_defaults(self):
        """Test guided grammar defaults to disabled."""
        settings = ModelSettings()
        assert settings.guided_grammar_enabled is False
        assert settings.guided_grammar is None

    def test_guided_grammar_roundtrip(self):
        """Test guided grammar survives to_dict -> from_dict roundtrip."""
        original = ModelSettings(
            guided_grammar_enabled=True,
            guided_grammar='root ::= "YES"',
        )
        d = original.to_dict()
        assert d["guided_grammar_enabled"] is True
        assert d["guided_grammar"] == 'root ::= "YES"'
        restored = ModelSettings.from_dict(d)
        assert restored.guided_grammar_enabled is True
        assert restored.guided_grammar == 'root ::= "YES"'

    def test_trust_remote_code_excluded_from_profiles(self):
        """Security flag must never propagate via profiles or templates."""
        from omlx.model_profiles import EXCLUDED_FROM_PROFILES
        assert "trust_remote_code" in EXCLUDED_FROM_PROFILES

    def test_max_context_window(self):
        """Test max_context_window field."""
        settings = ModelSettings(max_context_window=4096)
        assert settings.max_context_window == 4096
        d = settings.to_dict()
        assert d["max_context_window"] == 4096

    def test_to_dict_excludes_none(self):
        """Test to_dict excludes None values."""
        settings = ModelSettings(temperature=0.7, is_pinned=True)
        d = settings.to_dict()
        assert "temperature" in d
        assert "is_pinned" in d
        assert "max_tokens" not in d  # None should be excluded
        assert "max_context_window" not in d  # None should be excluded
        assert "repetition_penalty" not in d  # None should be excluded

    def test_to_dict_preserves_zero_values(self):
        """Test to_dict preserves zero values (not treated as None)."""
        settings = ModelSettings(temperature=0.0, top_p=0.0, top_k=0)
        d = settings.to_dict()
        assert "temperature" in d
        assert d["temperature"] == 0.0
        assert "top_p" in d
        assert d["top_p"] == 0.0
        assert "top_k" in d
        assert d["top_k"] == 0

    def test_zero_values_roundtrip(self):
        """Test zero values survive to_dict -> from_dict roundtrip."""
        original = ModelSettings(temperature=0.0, top_p=0.0, top_k=0)
        restored = ModelSettings.from_dict(original.to_dict())
        assert restored.temperature == 0.0
        assert restored.top_p == 0.0
        assert restored.top_k == 0

    def test_from_dict(self):
        """Test creating from dictionary."""
        data = {
            "temperature": 0.8,
            "repetition_penalty": 1.3,
            "is_pinned": True,
            "invalid_key": "should be ignored"
        }
        settings = ModelSettings.from_dict(data)
        assert settings.temperature == 0.8
        assert settings.repetition_penalty == 1.3
        assert settings.is_pinned is True
        assert not hasattr(settings, "invalid_key")

    def test_repetition_penalty_roundtrip(self):
        """Test repetition_penalty survives to_dict -> from_dict roundtrip."""
        original = ModelSettings(repetition_penalty=1.5)
        d = original.to_dict()
        assert d["repetition_penalty"] == 1.5
        restored = ModelSettings.from_dict(d)
        assert restored.repetition_penalty == 1.5

    def test_chat_template_kwargs_default(self):
        """Test chat_template_kwargs defaults to None."""
        settings = ModelSettings()
        assert settings.chat_template_kwargs is None

    def test_chat_template_kwargs_to_dict(self):
        """Test chat_template_kwargs included in to_dict when set."""
        settings = ModelSettings(
            chat_template_kwargs={"enable_thinking": False, "reasoning_effort": "low"}
        )
        d = settings.to_dict()
        assert "chat_template_kwargs" in d
        assert d["chat_template_kwargs"]["enable_thinking"] is False
        assert d["chat_template_kwargs"]["reasoning_effort"] == "low"

    def test_chat_template_kwargs_excluded_when_none(self):
        """Test chat_template_kwargs excluded from to_dict when None."""
        settings = ModelSettings()
        d = settings.to_dict()
        assert "chat_template_kwargs" not in d

    def test_chat_template_kwargs_roundtrip(self):
        """Test chat_template_kwargs survives to_dict -> from_dict roundtrip."""
        original = ModelSettings(
            chat_template_kwargs={"enable_thinking": True, "custom_key": 42}
        )
        d = original.to_dict()
        restored = ModelSettings.from_dict(d)
        assert restored.chat_template_kwargs == {"enable_thinking": True, "custom_key": 42}

    def test_chat_template_kwargs_from_dict(self):
        """Test chat_template_kwargs created from dict."""
        data = {
            "temperature": 0.8,
            "chat_template_kwargs": {"reasoning_effort": "high"},
        }
        settings = ModelSettings.from_dict(data)
        assert settings.temperature == 0.8
        assert settings.chat_template_kwargs == {"reasoning_effort": "high"}

    def test_ttl_seconds_default(self):
        """Test ttl_seconds defaults to None."""
        settings = ModelSettings()
        assert settings.ttl_seconds is None

    def test_ttl_seconds_roundtrip(self):
        """Test ttl_seconds survives to_dict -> from_dict roundtrip."""
        original = ModelSettings(ttl_seconds=300)
        d = original.to_dict()
        assert d["ttl_seconds"] == 300
        restored = ModelSettings.from_dict(d)
        assert restored.ttl_seconds == 300

    def test_ttl_seconds_excluded_when_none(self):
        """Test ttl_seconds excluded from to_dict when None."""
        settings = ModelSettings()
        d = settings.to_dict()
        assert "ttl_seconds" not in d

    def test_model_alias_default(self):
        """Test model_alias defaults to None."""
        settings = ModelSettings()
        assert settings.model_alias is None

    def test_model_alias_roundtrip(self):
        """Test model_alias survives to_dict -> from_dict roundtrip."""
        original = ModelSettings(model_alias="gpt-4")
        d = original.to_dict()
        assert d["model_alias"] == "gpt-4"
        restored = ModelSettings.from_dict(d)
        assert restored.model_alias == "gpt-4"

    def test_model_alias_excluded_when_none(self):
        """Test model_alias excluded from to_dict when None."""
        settings = ModelSettings()
        d = settings.to_dict()
        assert "model_alias" not in d

    def test_model_type_override_default(self):
        """Test model_type_override defaults to None."""
        settings = ModelSettings()
        assert settings.model_type_override is None

    def test_model_type_override_roundtrip(self):
        """Test model_type_override survives to_dict -> from_dict roundtrip."""
        original = ModelSettings(model_type_override="vlm")
        d = original.to_dict()
        assert d["model_type_override"] == "vlm"
        restored = ModelSettings.from_dict(d)
        assert restored.model_type_override == "vlm"

    def test_model_type_override_excluded_when_none(self):
        """Test model_type_override excluded from to_dict when None."""
        settings = ModelSettings()
        d = settings.to_dict()
        assert "model_type_override" not in d

    def test_turboquant_kv_bits_default(self):
        """Default bit depth = 4."""
        settings = ModelSettings()
        assert settings.turboquant_kv_bits == 4

    @pytest.mark.parametrize(
        "scheme,bits",
        [("unknown", 4), ("affine4", 8), ("affine8", 4)],
    )
    def test_invalid_kv_compression_rejected(self, scheme, bits):
        with pytest.raises(ValueError, match="turboquant_kv_"):
            ModelSettings(
                turboquant_kv_enabled=True,
                turboquant_kv_scheme=scheme,
                turboquant_kv_bits=bits,
            )

    @pytest.mark.parametrize(
        "scheme,bits", [("turboquant", 4), ("affine4", 4), ("affine8", 8)]
    )
    def test_kv_compression_save_load(self, tmp_path, scheme, bits):
        manager = ModelSettingsManager(tmp_path)
        settings = ModelSettings(
            turboquant_kv_enabled=True,
            turboquant_kv_scheme=scheme,
            turboquant_kv_bits=bits,
        )
        manager.set_settings("model", settings)
        restored = ModelSettingsManager(tmp_path).get_settings("model")
        assert restored == settings
        assert restored.to_dict()["turboquant_kv_scheme"] == scheme

    def test_legacy_kv_compression_file_load(self, tmp_path):
        manager = ModelSettingsManager(tmp_path)
        manager.settings_file.write_text(json.dumps({
            "version": 1,
            "models": {"model": {"turboquant_kv_enabled": True, "turboquant_kv_bits": 2.5}},
        }))
        restored = ModelSettingsManager(tmp_path).get_settings("model")
        assert restored.turboquant_kv_scheme == "turboquant"
        assert restored.turboquant_kv_bits == 2.5
        assert restored.turboquant_kv_enabled is True

    def test_invalid_legacy_turboquant_bits_keep_other_settings(self, tmp_path):
        manager = ModelSettingsManager(tmp_path)
        manager.settings_file.write_text(json.dumps({
            "version": 1,
            "models": {
                "model": {
                    "model_alias": "fast",
                    "is_pinned": True,
                    "turboquant_kv_enabled": True,
                    "turboquant_kv_bits": 5,
                }
            },
        }))
        restored = ModelSettingsManager(tmp_path).get_settings("model")
        assert restored.model_alias == "fast"
        assert restored.is_pinned is True
        assert restored.turboquant_kv_bits == 5

    def test_turboquant_kv_bits_roundtrip(self):
        original = ModelSettings(turboquant_kv_bits=2.5)
        d = original.to_dict()
        assert d["turboquant_kv_bits"] == 2.5
        restored = ModelSettings.from_dict(d)
        assert restored.turboquant_kv_bits == 2.5

    def test_turboquant_kv_bits_always_in_to_dict(self):
        """Non-Optional field with a default must always serialize."""
        settings = ModelSettings()
        assert "turboquant_kv_bits" in settings.to_dict()

    def test_turboquant_skip_last_default(self):
        """Default = True — protects sensitive models from last-layer corruption."""
        settings = ModelSettings()
        assert settings.turboquant_skip_last is True

    def test_turboquant_skip_last_roundtrip(self):
        original = ModelSettings(turboquant_skip_last=False)
        d = original.to_dict()
        assert d["turboquant_skip_last"] is False
        restored = ModelSettings.from_dict(d)
        assert restored.turboquant_skip_last is False

    def test_native_mtp_allows_turboquant(self):
        settings = ModelSettings(mtp_enabled=True, turboquant_kv_enabled=True)
        assert settings.mtp_enabled is True
        assert settings.turboquant_kv_enabled is True

    def test_vlm_mtp_rejects_turboquant(self):
        with pytest.raises(ValueError, match="vlm_mtp_enabled.*turboquant"):
            ModelSettings(vlm_mtp_enabled=True, turboquant_kv_enabled=True)

    def test_vlm_mtp_draft_model_default(self):
        settings = ModelSettings()
        assert settings.vlm_mtp_draft_model is None

    def test_vlm_mtp_draft_model_roundtrip(self):
        original = ModelSettings(vlm_mtp_draft_model="gemma-4-26B-A4B-it-assistant")
        d = original.to_dict()
        assert d["vlm_mtp_draft_model"] == "gemma-4-26B-A4B-it-assistant"
        restored = ModelSettings.from_dict(d)
        assert restored.vlm_mtp_draft_model == "gemma-4-26B-A4B-it-assistant"

    def test_vlm_mtp_draft_model_excluded_when_none(self):
        settings = ModelSettings()
        assert "vlm_mtp_draft_model" not in settings.to_dict()

    def test_vlm_mtp_draft_block_size_default(self):
        """None means 'use mlx-vlm default'."""
        settings = ModelSettings()
        assert settings.vlm_mtp_draft_block_size is None

    def test_vlm_mtp_draft_block_size_roundtrip(self):
        original = ModelSettings(vlm_mtp_draft_block_size=8)
        d = original.to_dict()
        assert d["vlm_mtp_draft_block_size"] == 8
        restored = ModelSettings.from_dict(d)
        assert restored.vlm_mtp_draft_block_size == 8

    def test_vlm_mtp_draft_block_size_excluded_when_none(self):
        settings = ModelSettings()
        assert "vlm_mtp_draft_block_size" not in settings.to_dict()


class TestModelSettingsManager:
    """Tests for ModelSettingsManager class."""

    def test_empty_settings(self):
        """Test with no settings file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ModelSettingsManager(Path(tmpdir))
            settings = manager.get_settings("nonexistent")
            assert settings.is_pinned is False
            assert settings.is_default is False

    def test_load_existing_file(self):
        """Test loading from existing settings file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create settings file
            settings_file = Path(tmpdir) / "model_settings.json"
            settings_file.write_text(json.dumps({
                "version": 1,
                "models": {
                    "llama-3b": {
                        "temperature": 0.7,
                        "is_pinned": True,
                        "is_default": True
                    }
                }
            }))

            manager = ModelSettingsManager(Path(tmpdir))
            settings = manager.get_settings("llama-3b")
            assert settings.temperature == 0.7
            assert settings.is_pinned is True
            assert settings.is_default is True

    def test_initial_settings_keep_unreadable_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            settings_file = Path(tmpdir) / "model_settings.json"
            settings_file.write_text("{not json")
            manager = ModelSettingsManager(Path(tmpdir))

            result = manager.add_initial_settings({"new": {"top_k": 20}})

            assert result.added == []
            assert result.pending == ["new"]
            assert result.error
            assert settings_file.read_text() == "{not json"

    def test_initial_settings_keep_records_on_disk(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            settings_file = Path(tmpdir) / "model_settings.json"
            old = {"temperature": 0.2, "future_field": True}
            broken = {"mtp_enabled": True, "dflash_enabled": True}
            settings_file.write_text(
                json.dumps({"version": 1, "models": {"old": old, "broken": broken}})
            )
            manager = ModelSettingsManager(Path(tmpdir))

            result = manager.add_initial_settings(
                {"old": {"top_k": 1}, "broken": {"top_k": 1}, "new": {"top_k": 20}}
            )

            assert result.added == ["new"]
            assert result.pending == []
            assert result.error is None
            models = json.loads(settings_file.read_text())["models"]
            assert models["old"] == old
            assert models["broken"] == broken
            assert models["new"]["top_k"] == 20

    @pytest.mark.parametrize("mode", [0o000, 0o555])
    def test_initial_settings_blocked_directory_reports_pending(self, tmp_path, mode):
        manager = ModelSettingsManager(tmp_path)
        tmp_path.chmod(mode)
        try:
            result = manager.add_initial_settings({"new": {"top_k": 20}})
        finally:
            tmp_path.chmod(0o755)

        assert result.added == []
        assert result.pending == ["new"]
        assert "Permission denied" in result.error
        assert not manager.has_settings("new")

    def test_set_settings(self):
        """Test setting and saving settings."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ModelSettingsManager(Path(tmpdir))

            settings = ModelSettings(temperature=0.9, is_pinned=True)
            manager.set_settings("test-model", settings)

            # Verify saved
            loaded = manager.get_settings("test-model")
            assert loaded.temperature == 0.9
            assert loaded.is_pinned is True

            # Verify file was created
            settings_file = Path(tmpdir) / "model_settings.json"
            assert settings_file.exists()

    def test_delete_settings_releases_alias(self):
        """Deleting a model's settings frees its alias for reuse (issue #1321)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ModelSettingsManager(Path(tmpdir))

            manager.set_settings("model-a", ModelSettings(model_alias="shared"))

            # Alias is held by model-a
            aliases = {
                mid: s.model_alias for mid, s in manager.get_all_settings().items()
            }
            assert aliases["model-a"] == "shared"

            # Delete model-a, alias should be released
            assert manager.delete_settings("model-a") is True
            assert "model-a" not in manager.get_all_settings()

            # Reusing the alias on another model now works
            manager.set_settings("model-b", ModelSettings(model_alias="shared"))
            assert manager.get_settings("model-b").model_alias == "shared"

            # Survives reload
            manager2 = ModelSettingsManager(Path(tmpdir))
            assert "model-a" not in manager2.get_all_settings()
            assert manager2.get_settings("model-b").model_alias == "shared"

    def test_delete_settings_removes_profiles(self):
        """Deleting settings also drops the model's profiles."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ModelSettingsManager(Path(tmpdir))

            manager.set_settings("model-a", ModelSettings(temperature=0.5))
            manager.save_profile("model-a", "fast", "Fast", None, {"temperature": 0.1})
            assert manager.list_profiles("model-a")

            assert manager.delete_settings("model-a") is True
            assert manager.list_profiles("model-a") == []

    def test_delete_settings_missing_model(self):
        """Deleting a model with no stored state returns False."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ModelSettingsManager(Path(tmpdir))
            assert manager.delete_settings("nope") is False

    def test_zero_values_persist(self):
        """Test zero sampling values survive save/load cycle."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ModelSettingsManager(Path(tmpdir))

            settings = ModelSettings(temperature=0.0, top_p=0.0, top_k=0)
            manager.set_settings("test-model", settings)

            # Reload from file
            manager2 = ModelSettingsManager(Path(tmpdir))
            loaded = manager2.get_settings("test-model")
            assert loaded.temperature == 0.0
            assert loaded.top_p == 0.0
            assert loaded.top_k == 0

    def test_repetition_penalty_persist(self):
        """Test repetition_penalty survives save/load cycle."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ModelSettingsManager(Path(tmpdir))

            settings = ModelSettings(repetition_penalty=1.3)
            manager.set_settings("test-model", settings)

            # Reload from file
            manager2 = ModelSettingsManager(Path(tmpdir))
            loaded = manager2.get_settings("test-model")
            assert loaded.repetition_penalty == 1.3

    def test_exclusive_default(self):
        """Test only one model can be default."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ModelSettingsManager(Path(tmpdir))

            # Set first model as default
            settings1 = ModelSettings(is_default=True)
            manager.set_settings("model-1", settings1)
            assert manager.get_default_model_id() == "model-1"

            # Set second model as default
            settings2 = ModelSettings(is_default=True)
            manager.set_settings("model-2", settings2)

            # model-2 should be default, model-1 should not
            assert manager.get_default_model_id() == "model-2"
            assert manager.get_settings("model-1").is_default is False
            assert manager.get_settings("model-2").is_default is True

    def test_failed_save_preserves_settings_and_default(self, tmp_path, monkeypatch):
        manager = ModelSettingsManager(tmp_path)
        manager.set_settings("first", ModelSettings(is_default=True))
        manager.set_settings("second", ModelSettings(temperature=0.3))
        before = manager.get_all_settings()

        def fail_write(data):
            raise OSError("disk full")

        with monkeypatch.context() as patch:
            patch.setattr(manager, "_write_settings_file", fail_write)
            with pytest.raises(OSError, match="disk full"):
                manager.set_settings("second", ModelSettings(is_default=True))

        assert manager.get_all_settings() == before
        manager.set_settings("third", ModelSettings())
        restored = ModelSettingsManager(tmp_path)
        assert restored.get_default_model_id() == "first"
        assert restored.get_settings("second") == before["second"]

    def test_multiple_pinned(self):
        """Test multiple models can be pinned."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ModelSettingsManager(Path(tmpdir))

            manager.set_settings("model-1", ModelSettings(is_pinned=True))
            manager.set_settings("model-2", ModelSettings(is_pinned=True))
            manager.set_settings("model-3", ModelSettings(is_pinned=False))

            pinned = manager.get_pinned_model_ids()
            assert "model-1" in pinned
            assert "model-2" in pinned
            assert "model-3" not in pinned

    def test_get_all_settings(self):
        """Test getting all settings."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ModelSettingsManager(Path(tmpdir))

            manager.set_settings("model-1", ModelSettings(temperature=0.5))
            manager.set_settings("model-2", ModelSettings(temperature=0.9))

            all_settings = manager.get_all_settings()
            assert len(all_settings) == 2
            assert "model-1" in all_settings
            assert "model-2" in all_settings

    def test_chat_template_kwargs_persist(self):
        """Test chat_template_kwargs survives save/load cycle."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ModelSettingsManager(Path(tmpdir))

            settings = ModelSettings(
                chat_template_kwargs={"enable_thinking": False, "reasoning_effort": "medium"}
            )
            manager.set_settings("test-model", settings)

            # Reload from file
            manager2 = ModelSettingsManager(Path(tmpdir))
            loaded = manager2.get_settings("test-model")
            assert loaded.chat_template_kwargs == {
                "enable_thinking": False,
                "reasoning_effort": "medium",
            }

    def test_chat_template_kwargs_clear(self):
        """Test clearing chat_template_kwargs by setting to None."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ModelSettingsManager(Path(tmpdir))

            # Set kwargs
            settings = ModelSettings(
                chat_template_kwargs={"enable_thinking": True}
            )
            manager.set_settings("test-model", settings)
            assert manager.get_settings("test-model").chat_template_kwargs is not None

            # Clear kwargs
            settings = ModelSettings(chat_template_kwargs=None)
            manager.set_settings("test-model", settings)
            loaded = manager.get_settings("test-model")
            assert loaded.chat_template_kwargs is None

    def test_forced_ct_kwargs_persist(self):
        """Test forced_ct_kwargs survives save/load cycle."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ModelSettingsManager(Path(tmpdir))

            settings = ModelSettings(
                chat_template_kwargs={"enable_thinking": False},
                forced_ct_kwargs=["enable_thinking"],
            )
            manager.set_settings("test-model", settings)

            # Reload from file
            manager2 = ModelSettingsManager(Path(tmpdir))
            loaded = manager2.get_settings("test-model")
            assert loaded.forced_ct_kwargs == ["enable_thinking"]
            assert loaded.chat_template_kwargs == {"enable_thinking": False}

    def test_get_settings_does_not_share_mutable_fields(self, tmp_path):
        manager = ModelSettingsManager(tmp_path)
        manager.set_settings(
            "test-model",
            ModelSettings(
                chat_template_kwargs={"nested": {"flag": True}},
                forced_ct_kwargs=["enable_thinking"],
            ),
        )

        returned = manager.get_settings("test-model")
        returned.chat_template_kwargs["nested"]["flag"] = False
        returned.forced_ct_kwargs.append("other")

        stored = manager.get_settings("test-model")
        assert stored.chat_template_kwargs == {"nested": {"flag": True}}
        assert stored.forced_ct_kwargs == ["enable_thinking"]

    def test_model_alias_persist(self):
        """Test model_alias survives save/load cycle."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ModelSettingsManager(Path(tmpdir))

            settings = ModelSettings(model_alias="my-model")
            manager.set_settings("test-model", settings)

            manager2 = ModelSettingsManager(Path(tmpdir))
            loaded = manager2.get_settings("test-model")
            assert loaded.model_alias == "my-model"

    def test_model_alias_clear(self):
        """Test clearing model_alias by setting to None."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ModelSettingsManager(Path(tmpdir))

            settings = ModelSettings(model_alias="my-model")
            manager.set_settings("test-model", settings)
            assert manager.get_settings("test-model").model_alias == "my-model"

            settings = ModelSettings(model_alias=None)
            manager.set_settings("test-model", settings)
            loaded = manager.get_settings("test-model")
            assert loaded.model_alias is None

    def test_additional_aliases_persist_and_resolve(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ModelSettingsManager(Path(tmpdir))
            manager.set_settings(
                "test-model",
                ModelSettings(model_alias="main", additional_aliases=["a", "b"]),
            )

            manager2 = ModelSettingsManager(Path(tmpdir))
            loaded = manager2.get_settings("test-model")
            assert loaded.additional_aliases == ["a", "b"]
            assert manager2.get_model_id_for_alias("main") == "test-model"
            assert manager2.get_model_id_for_alias("b") == "test-model"
            assert manager2.get_model_id_for_alias("c") is None

    def test_model_type_override_persist(self):
        """Test model_type_override survives save/load cycle."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ModelSettingsManager(Path(tmpdir))

            settings = ModelSettings(model_type_override="embedding")
            manager.set_settings("test-model", settings)

            # Reload from file
            manager2 = ModelSettingsManager(Path(tmpdir))
            loaded = manager2.get_settings("test-model")
            assert loaded.model_type_override == "embedding"

    def test_model_type_override_clear(self):
        """Test clearing model_type_override by setting to None."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ModelSettingsManager(Path(tmpdir))

            settings = ModelSettings(model_type_override="vlm")
            manager.set_settings("test-model", settings)
            assert manager.get_settings("test-model").model_type_override == "vlm"

            # Clear override
            settings = ModelSettings(model_type_override=None)
            manager.set_settings("test-model", settings)
            loaded = manager.get_settings("test-model")
            assert loaded.model_type_override is None

    def test_forced_ct_kwargs_default_none(self):
        """Test forced_ct_kwargs defaults to None."""
        settings = ModelSettings()
        assert settings.forced_ct_kwargs is None
        d = settings.to_dict()
        assert "forced_ct_kwargs" not in d

    def test_forced_ct_kwargs_roundtrip(self):
        """Test forced_ct_kwargs survives to_dict -> from_dict roundtrip."""
        original = ModelSettings(
            chat_template_kwargs={"enable_thinking": True, "reasoning_effort": "low"},
            forced_ct_kwargs=["enable_thinking", "reasoning_effort"],
        )
        d = original.to_dict()
        restored = ModelSettings.from_dict(d)
        assert restored.forced_ct_kwargs == ["enable_thinking", "reasoning_effort"]

    def test_merge_chat_template_request_kwargs_request_overrides_model(self):
        """Request kwargs override model chat-template defaults."""
        from omlx.model_settings import merge_chat_template_request_kwargs

        settings = ModelSettings(
            chat_template_kwargs={
                "enable_thinking": True,
                "custom_flag": "model",
            }
        )

        merged = merge_chat_template_request_kwargs(
            settings,
            {"enable_thinking": False},
        )

        assert merged == {"enable_thinking": False, "custom_flag": "model"}

    def test_merge_chat_template_request_kwargs_dedicated_overrides_raw(self):
        """Dedicated model fields override model raw chat-template kwargs."""
        from omlx.model_settings import merge_chat_template_request_kwargs

        settings = ModelSettings(
            chat_template_kwargs={"enable_thinking": False},
            enable_thinking=True,
        )

        assert merge_chat_template_request_kwargs(settings) == {
            "enable_thinking": True
        }

    def test_merge_chat_template_request_kwargs_rejects_chat_template(self):
        with pytest.raises(InvalidRequestError):
            merge_chat_template_request_kwargs(
                ModelSettings(), {"chat_template": "{{ messages }}"}
            )

    def test_merge_chat_template_request_kwargs_respects_forced_keys(self):
        """Forced keys block request-level chat-template overrides."""
        from omlx.model_settings import merge_chat_template_request_kwargs

        settings = ModelSettings(
            chat_template_kwargs={
                "enable_thinking": True,
                "custom_flag": "model",
            },
            forced_ct_kwargs=["enable_thinking"],
        )

        merged = merge_chat_template_request_kwargs(
            settings,
            {"enable_thinking": False, "custom_flag": "request"},
        )

        assert merged == {"enable_thinking": True, "custom_flag": "request"}

    def test_merge_request_enable_thinking_false_clears_inherited_reasoning_effort(self):
        from omlx.model_settings import ModelSettings, merge_chat_template_request_kwargs

        settings = ModelSettings(
            chat_template_kwargs={"reasoning_effort": "low"},
            enable_thinking=True,
        )

        merged = merge_chat_template_request_kwargs(settings, {"enable_thinking": False})

        assert merged == {"enable_thinking": False}

    def test_merge_request_enable_thinking_true_preserves_compatible_and_clears_off_effort(self):
        from omlx.model_settings import ModelSettings, merge_chat_template_request_kwargs

        low_settings = ModelSettings(
            chat_template_kwargs={"reasoning_effort": "low"},
            enable_thinking=False,
        )
        assert merge_chat_template_request_kwargs(low_settings, {"enable_thinking": True}) == {
            "reasoning_effort": "low",
            "enable_thinking": True,
        }

        off_settings = ModelSettings(
            chat_template_kwargs={"reasoning_effort": "off"},
            enable_thinking=False,
        )
        assert merge_chat_template_request_kwargs(off_settings, {"enable_thinking": True}) == {
            "enable_thinking": True,
        }

    def test_merge_request_enable_thinking_respects_forced_reasoning_effort(self):
        from omlx.model_settings import ModelSettings, merge_chat_template_request_kwargs

        settings = ModelSettings(
            chat_template_kwargs={"reasoning_effort": "low"},
            forced_ct_kwargs=["reasoning_effort"],
        )

        merged = merge_chat_template_request_kwargs(settings, {"enable_thinking": False})

        assert merged == {"reasoning_effort": "low", "enable_thinking": False}

    def test_merge_request_explicit_reasoning_effort_not_cleared(self):
        from omlx.model_settings import ModelSettings, merge_chat_template_request_kwargs

        settings = ModelSettings(
            chat_template_kwargs={"reasoning_effort": "low"},
        )

        merged = merge_chat_template_request_kwargs(
            settings,
            {"enable_thinking": False, "reasoning_effort": "low"},
        )

        assert merged == {"reasoning_effort": "low", "enable_thinking": False}

    @pytest.mark.parametrize("budget", [None, 0, 1])
    @pytest.mark.parametrize("enabled", [None, True, False])
    def test_budget_respects_explicit_thinking_mode(self, budget, enabled):
        from omlx.model_settings import merge_chat_template_kwargs

        kwargs = {} if enabled is None else {"enable_thinking": enabled}
        expected = {"enable_thinking": True} if not kwargs and budget == 1 else kwargs
        assert merge_chat_template_kwargs(None, kwargs, thinking_budget=budget) == expected

    def test_zero_thinking_budget_does_not_enable_thinking(self):
        """Zero means no thinking budget activation at template-render time."""
        from omlx.model_settings import merge_chat_template_kwargs

        assert merge_chat_template_kwargs(None, thinking_budget=0) == {}

    def test_thread_safety(self):
        """Test thread-safe access."""
        import threading

        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ModelSettingsManager(Path(tmpdir))
            errors = []

            def worker(model_id):
                try:
                    for i in range(10):
                        manager.set_settings(model_id, ModelSettings(temperature=i/10))
                        _ = manager.get_settings(model_id)
                except Exception as e:
                    errors.append(e)

            threads = [threading.Thread(target=worker, args=(f"model-{i}",)) for i in range(5)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            assert len(errors) == 0


class TestVlmMtpProcessorExclusivity:
    """#2399: vlm_mtp_enabled is mutually exclusive with settings that
    materialize as per-request logits processors."""

    def test_neutral_values_do_not_conflict(self):
        settings = ModelSettings(
            vlm_mtp_enabled=True,
            repetition_penalty=1.0,
            presence_penalty=0.0,
        )
        assert settings.vlm_mtp_enabled is True

    @pytest.mark.parametrize(
        "field,value",
        [
            ("repetition_penalty", 1.2),
            ("presence_penalty", 0.5),
            ("guided_grammar_enabled", True),
        ],
    )
    def test_conflicting_setting_raises(self, field, value):
        with pytest.raises(ValueError, match="vlm_mtp_enabled cannot be combined"):
            ModelSettings(vlm_mtp_enabled=True, **{field: value})

    def test_thinking_budget_no_longer_conflicts(self):
        """Thinking budget is applied on the vlm_mtp path at verify time
        (MTPProcessingSampler), so the combo is allowed."""
        settings = ModelSettings(
            vlm_mtp_enabled=True,
            thinking_budget_enabled=True,
        )
        assert settings.vlm_mtp_enabled is True
        assert settings.thinking_budget_enabled is True

    def test_conflicts_ignored_when_vlm_mtp_off(self):
        settings = ModelSettings(
            repetition_penalty=1.2,
            thinking_budget_enabled=True,
            guided_grammar_enabled=True,
        )
        assert settings.vlm_mtp_enabled is False

    def test_resolve_helper_clears_vlm_mtp(self):
        data, conflicts = resolve_vlm_mtp_conflicts(
            {"vlm_mtp_enabled": True, "guided_grammar_enabled": True}
        )
        assert data["vlm_mtp_enabled"] is False
        assert conflicts == ["guided_grammar_enabled"]

    def test_resolve_helper_no_conflict_passthrough(self):
        original = {"vlm_mtp_enabled": True, "repetition_penalty": 1.0}
        data, conflicts = resolve_vlm_mtp_conflicts(original)
        assert data is original
        assert conflicts == []

    def test_load_migrates_legacy_conflict_preserving_settings(self):
        """A pre-rule settings file combining vlm_mtp with a penalty must load
        with vlm_mtp disabled and every other field intact, instead of the
        whole blob being dropped by the load-time except."""
        with tempfile.TemporaryDirectory() as tmpdir:
            settings_file = Path(tmpdir) / "model_settings.json"
            settings_file.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "models": {
                            "legacy-model": {
                                "vlm_mtp_enabled": True,
                                "vlm_mtp_draft_model": "gemma-assistant",
                                "repetition_penalty": 1.3,
                                "max_context_window": 8192,
                                "is_pinned": True,
                            }
                        },
                    }
                )
            )

            manager = ModelSettingsManager(Path(tmpdir))
            loaded = manager.get_settings("legacy-model")

            assert loaded.vlm_mtp_enabled is False
            assert loaded.repetition_penalty == 1.3
            assert loaded.max_context_window == 8192
            assert loaded.is_pinned is True
            assert loaded.vlm_mtp_draft_model == "gemma-assistant"


# --------------------------------------------------------------------------
# oQ A8 prefill kernels
# --------------------------------------------------------------------------


def test_ced_is_on_until_saved_off_and_a8_off_until_saved_on():
    """CED stays on unless saved off. A8 changes numerics, so it runs only
    when saved on."""
    settings = ModelSettings()
    assert settings.a8_prefill_enabled is None and not a8_prefill_on(settings)
    assert settings.deepseek_v41_ced_prefill_enabled is None
    assert ced_prefill_on(settings) and ced_prefill_on(None)
    assert settings.a8_prefill_min_tokens == 128
    assert a8_prefill_on({"a8_prefill_enabled": True})
    assert not a8_prefill_on({"a8_prefill_enabled": False})
    assert not ced_prefill_on({"deepseek_v41_ced_prefill_enabled": False})
    # Unset values are not written, so they stay distinguishable.
    assert "a8_prefill_enabled" not in settings.to_dict()


def test_oq_a8_and_ane_prefill_cannot_both_be_enabled():
    """Both wrap Qwen3_5MLP.__call__, so the pair is a silent no-op for
    whichever patches first rather than two accelerators stacking. Constructing
    the combination has to raise so the clash reaches the caller."""
    with pytest.raises(ValueError, match="cannot"):
        ModelSettings(a8_prefill_enabled=True, qwen35_ane_prefill_enabled=True)

    # Either one alone is fine.
    assert ModelSettings(a8_prefill_enabled=True).a8_prefill_enabled is True
    assert (
        ModelSettings(qwen35_ane_prefill_enabled=True).qwen35_ane_prefill_enabled
        is True
    )


def test_prefill_conflict_resolution_keeps_ane_and_reports_it():
    """A dict is downgraded rather than rejected: it may be a whole saved
    profile, and dropping every other field in it to punish one clash is worse
    than turning the losing accelerator off and saying so."""
    resolved, conflicts = resolve_qwen35_prefill_conflicts(
        {
            "a8_prefill_enabled": True,
            "qwen35_ane_prefill_enabled": True,
            "max_tokens": 4096,
        }
    )
    assert "a8_prefill_enabled" not in resolved
    assert resolved["qwen35_ane_prefill_enabled"] is True
    assert resolved["max_tokens"] == 4096
    assert conflicts == ["qwen35_ane_prefill_enabled"]
    # The resolved dict has to be constructible -- that is the whole point.
    assert not a8_prefill_on(ModelSettings.from_dict(resolved))


def test_prefill_conflict_resolution_leaves_clean_dicts_alone():
    for data in (
        {},
        {"a8_prefill_enabled": True},
        {"qwen35_ane_prefill_enabled": True},
        {"a8_prefill_enabled": False, "qwen35_ane_prefill_enabled": True},
    ):
        resolved, conflicts = resolve_qwen35_prefill_conflicts(data)
        assert conflicts == []
        # Unchanged dicts are returned as-is, not copied.
        assert resolved is data


def test_lora_adapter_conflicts_raise_and_profile_merges_drop_them(tmp_path):
    """Paths that skip the wrapped projections cannot run with an adapter; a
    profile merged over such a base keeps the adapter and drops the others."""
    with pytest.raises(ValueError, match="VLM MTP"):
        ModelSettings(lora_adapter="/a", vlm_mtp_enabled=True)
    resolved, names = resolve_lora_conflicts(
        {
            "lora_adapter": "/a",
            "vlm_mtp_enabled": True,
            "prefill_helper_node_id": "m5",
            "max_tokens": 4,
        }
    )
    assert names == ["vlm_mtp_enabled", "prefill_helper_node_id"]
    settings = ModelSettings.from_dict(resolved)
    assert (settings.vlm_mtp_enabled, settings.prefill_helper_node_id) == (False, None)
    assert (settings.lora_adapter, settings.max_tokens) == ("/a", 4)

    # A hand-edited file keeps the model's other settings.
    (tmp_path / "model_settings.json").write_text(
        json.dumps(
            {
                "version": SETTINGS_VERSION,
                "models": {"m": {"lora_adapter": "/a", "vlm_mtp_enabled": True}},
            }
        )
    )
    loaded = ModelSettingsManager(tmp_path).get_settings("m")
    assert (loaded.lora_adapter, loaded.vlm_mtp_enabled) == ("/a", False)


def test_lora_adapter_runs_with_dflash():
    """DFlash verifies with the target's own wrapped projections."""
    data = {"lora_adapter": "/a", "dflash_enabled": True}
    assert lora_adapter_conflict(data) is None
    assert resolve_lora_conflicts(data) == (data, [])
    settings = ModelSettings(lora_adapter="/a", dflash_enabled=True)
    assert (settings.lora_adapter, settings.dflash_enabled) == ("/a", True)


def test_lora_adapter_runs_on_splash_but_not_on_other_external_engines():
    splash = {"lora_adapter": "/a", "external_engine": "splash"}
    assert lora_adapter_conflict(splash) is None
    assert resolve_lora_conflicts(splash) == (splash, [])

    other = {"lora_adapter": "/a", "external_engine": "transformers"}
    assert lora_adapter_conflict(other) == "an external engine"
    resolved, names = resolve_lora_conflicts(other)
    assert (resolved["external_engine"], names) == (None, ["external_engine"])


def test_a_saved_profile_with_both_accelerators_still_loads(tmp_path):
    """The load path has to survive a settings file written by an older build
    or hand-edited: the model keeps its settings, minus the losing toggle."""
    path = tmp_path / "model_settings.json"
    path.write_text(
        json.dumps(
            {
                "version": SETTINGS_VERSION,
                "models": {
                    "clash/model": {
                        "a8_prefill_enabled": True,
                        "qwen35_ane_prefill_enabled": True,
                        "a8_prefill_min_tokens": 512,
                    }
                },
            }
        )
    )
    manager = ModelSettingsManager(tmp_path)
    settings = manager.get_settings("clash/model")
    assert settings.qwen35_ane_prefill_enabled is True
    assert not a8_prefill_on(settings)
    # The rest of the blob survives the downgrade.
    assert settings.a8_prefill_min_tokens == 512


def test_old_a8_setting_names_still_load(tmp_path):
    """Earlier releases stored the setting as qwen35_oq_a8_*; the rename must
    not turn a saved opt-in off in settings, profiles or uploaded recipes."""
    legacy = {"qwen35_oq_a8_enabled": True, "qwen35_oq_a8_min_tokens": 512}
    current = {"a8_prefill_enabled": True, "a8_prefill_min_tokens": 512}
    (tmp_path / "model_settings.json").write_text(
        json.dumps({"version": SETTINGS_VERSION, "models": {"m": legacy}})
    )
    profile = {
        "name": "fast",
        "display_name": "Fast",
        "created_at": "2026-06-01T00:00:00+00:00",
        "updated_at": "2026-06-01T00:00:00+00:00",
        "settings": dict(legacy),
    }
    profiles_file = tmp_path / "model_profiles.json"
    profiles_file.write_text(
        json.dumps({"version": 1, "profiles": {"m": {"fast": profile}}})
    )

    settings = ModelSettingsManager(tmp_path).get_settings("m")
    assert (settings.a8_prefill_enabled, settings.a8_prefill_min_tokens) == (True, 512)
    persisted = json.loads(profiles_file.read_text())["profiles"]["m"]["fast"]
    assert persisted["settings"] == current
    assert filter_profile_fields(legacy) == current
    # A record holding both names keeps the current one.
    both = {"qwen35_oq_a8_enabled": True, "a8_prefill_enabled": False}
    assert rename_legacy_fields(both) == {"a8_prefill_enabled": False}


@pytest.mark.parametrize(("version", "expected"), [(2, None), (SETTINGS_VERSION, 3)])
def test_ui_default_mtp_depth_loads_as_the_model_default(tmp_path, version, expected):
    """UIs before settings v3 saved depth 3 for "Default"; it loads unset so the
    model's own ceiling applies, while a 3 saved since then is a real choice."""
    depth = {"mtp_enabled": True, "mtp_adaptive_max_depth": 3}
    models = {"m": depth, "deep": {**depth, "mtp_adaptive_max_depth": 5}}
    (tmp_path / "model_settings.json").write_text(
        json.dumps({"version": version, "models": models})
    )
    record = {
        "name": "p",
        "display_name": "P",
        "created_at": "2026-06-01T00:00:00+00:00",
        "updated_at": "2026-06-01T00:00:00+00:00",
        "settings": dict(depth),
    }
    store_version = 1 if version < SETTINGS_VERSION else 2
    (tmp_path / "model_profiles.json").write_text(
        json.dumps({"version": store_version, "profiles": {"m": {"p": record}}})
    )
    (tmp_path / "global_templates.json").write_text(
        json.dumps({"version": store_version, "templates": {"t": record}})
    )

    manager = ModelSettingsManager(tmp_path)
    assert manager.get_settings("m").mtp_adaptive_max_depth == expected
    assert manager.get_settings("deep").mtp_adaptive_max_depth == 5
    profile = manager.get_profile("m", "p")["settings"]
    assert profile.get("mtp_adaptive_max_depth") == expected
    template = manager.get_template("t")["settings"]
    assert template.get("mtp_adaptive_max_depth") == expected


@pytest.mark.parametrize(
    ("version", "expected"), [(3, None), (SETTINGS_VERSION, False)]
)
def test_older_files_lose_the_dflash_values_the_ui_wrote(tmp_path, version, expected):
    retired = {
        "dflash_draft_quant_weight_bits": 8,
        "dflash_draft_quant_group_size": 32,
        "dflash_draft_window_size": 1024,
        "dflash_block_size": 8,
        "dflash_verify_mode": "dflash",
    }
    off = {"dflash_draft_quant_enabled": False, **retired}
    models = {"m": off, "on": {"dflash_draft_quant_enabled": True}}
    (tmp_path / "model_settings.json").write_text(
        json.dumps({"version": version, "models": models})
    )
    record = {
        "name": "p",
        "display_name": "P",
        "created_at": "2026-06-01T00:00:00+00:00",
        "updated_at": "2026-06-01T00:00:00+00:00",
        "settings": dict(off),
    }
    store_version = 2 if version < SETTINGS_VERSION else PROFILES_VERSION
    (tmp_path / "model_profiles.json").write_text(
        json.dumps({"version": store_version, "profiles": {"m": {"p": record}}})
    )
    (tmp_path / "global_templates.json").write_text(
        json.dumps({"version": store_version, "templates": {"t": record}})
    )

    manager = ModelSettingsManager(tmp_path)
    assert manager.get_settings("m").dflash_draft_quant_enabled is expected
    assert dflash_draft_quant_on(manager.get_settings("m")) is (expected is None)
    assert manager.get_settings("on").dflash_draft_quant_enabled is True
    profile = manager.get_profile("m", "p")["settings"]
    assert profile.get("dflash_draft_quant_enabled") is expected
    template = manager.get_template("t")["settings"]
    assert template.get("dflash_draft_quant_enabled") is expected
    kept = retired if version == SETTINGS_VERSION else dict.fromkeys(retired)
    stored = vars(manager.get_settings("m"))
    for values in (stored, profile, template):
        assert {field: values.get(field) for field in retired} == kept


def test_oq_a8_exposes_no_kernel_choice():
    """There is one kernel, so there is nothing for a user to pick.

    The tile is chosen per bit width by the dispatcher from a measured
    default. Keeping it out of ModelSettings means a saved profile cannot pin
    a variant that a later build no longer instantiates.
    """
    assert not hasattr(ModelSettings(), "qwen35_oq_a8_variant")


def test_a_stale_saved_variant_is_ignored_rather_than_fatal():
    """A settings blob carrying an unknown key must still load.

    from_dict filters to known fields, so the stray key is dropped instead of
    raising and taking the model's whole settings blob with it.
    """
    restored = ModelSettings.from_dict(
        {
            "a8_prefill_enabled": True,
            "qwen35_oq_a8_variant": 706,
            "a8_prefill_min_tokens": 512,
        }
    )
    assert restored.a8_prefill_enabled is True
    assert restored.a8_prefill_min_tokens == 512
    assert not hasattr(restored, "qwen35_oq_a8_variant")


@pytest.mark.parametrize("value", [0, -1])
def test_oq_a8_rejects_non_positive_min_tokens(value):
    with pytest.raises(ValueError, match="a8_prefill_min_tokens"):
        ModelSettings(a8_prefill_enabled=True, a8_prefill_min_tokens=value)


def test_oq_a8_round_trips_through_dict():
    settings = ModelSettings(
        a8_prefill_enabled=True,
        a8_prefill_min_tokens=1024,
    )
    restored = ModelSettings.from_dict(settings.to_dict())
    assert restored.a8_prefill_enabled is True
    assert restored.a8_prefill_min_tokens == 1024


def test_oq_a8_is_a_model_specific_profile_field():
    """Never a template field: it is tied to one checkpoint's quantization."""
    from omlx.model_profiles import MODEL_SPECIFIC_PROFILE_FIELDS, UNIVERSAL_FIELDS_SET

    for name in ("a8_prefill_enabled", "a8_prefill_min_tokens"):
        assert name in MODEL_SPECIFIC_PROFILE_FIELDS
        assert name not in UNIVERSAL_FIELDS_SET


UNLOADABLE = {"max_concurrent_requests": 0, "temperature": 0.7}


def _write_models(base_path, models, version=SETTINGS_VERSION):
    (base_path / "model_settings.json").write_text(
        json.dumps({"version": version, "models": models})
    )
    return ModelSettingsManager(base_path)


def _saved_models(base_path):
    return json.loads((base_path / "model_settings.json").read_text())["models"]


@pytest.mark.parametrize(
    ("version", "ui_values"),
    [
        (SETTINGS_VERSION, {}),
        (2, {"mtp_adaptive_max_depth": 3, "dflash_block_size": 8}),
    ],
)
def test_save_preserves_records_that_failed_to_load(tmp_path, version, ui_values):
    manager = _write_models(tmp_path, {"b": {**UNLOADABLE, **ui_values}}, version)
    manager.set_settings("a", ModelSettings(temperature=0.9))
    saved = _saved_models(tmp_path)
    assert saved["a"]["temperature"] == 0.9
    assert saved["b"] == UNLOADABLE


def test_delete_settings_removes_a_record_that_failed_to_load(tmp_path):
    manager = _write_models(tmp_path, {"b": UNLOADABLE})
    assert manager.delete_settings("b")
    manager.set_settings("a", ModelSettings())
    assert set(_saved_models(tmp_path)) == {"a"}


def test_failed_save_keeps_the_record_that_failed_to_load(tmp_path, monkeypatch):
    record = {**UNLOADABLE, "is_default": True}
    manager = _write_models(tmp_path, {"b": record})

    def fail_write(data):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(manager, "_write_settings_file", fail_write)
        for model_id in ("a", "b"):
            with pytest.raises(OSError, match="disk full"):
                manager.set_settings(model_id, ModelSettings(is_default=True))
    manager.set_settings("a", ModelSettings())
    assert _saved_models(tmp_path)["b"] == record


def test_reassigned_default_and_alias_survive_the_record_loading_again(tmp_path):
    record = {**UNLOADABLE, "is_default": True, "model_alias": "x"}
    manager = _write_models(tmp_path, {"b": record})
    manager.set_settings("a", ModelSettings(is_default=True, model_alias="x"))
    repaired = _saved_models(tmp_path)
    repaired["b"]["max_concurrent_requests"] = 1
    manager = _write_models(tmp_path, repaired)
    assert not manager.get_settings("b").is_default
    assert manager.get_default_model_id() == "a"
    assert manager.get_model_id_for_alias("x") == "a"
