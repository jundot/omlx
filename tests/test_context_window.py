# SPDX-License-Identifier: Apache-2.0
"""Tests for context window validation feature."""

from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException

from omlx.model_settings import ModelSettings


class TestGetMaxContextWindow:
    """Tests for get_max_context_window() priority logic."""

    def _make_server_state(
        self, global_max_ctx=32768, policy_cap=None
    ):
        """Create a mock server state with given global
        ``max_context_window`` fallback and optional
        ``max_context_window_policy`` cap."""
        from omlx.server import SamplingDefaults

        state = MagicMock()
        state.sampling = SamplingDefaults(
            max_context_window=global_max_ctx,
            max_context_window_policy=policy_cap,
        )
        state.settings_manager = None
        # Discovery-tier (#1308) lookups are exercised in TestGetMaxContextWindow
        # in test_server.py; nulling the pool here keeps these focused on the
        # per-model-setting → global fallback path.
        state.engine_pool = None
        return state

    def test_returns_global_default(self):
        """Test returns global default when no model settings."""
        from omlx.server import get_max_context_window

        state = self._make_server_state(global_max_ctx=32768)
        with patch("omlx.server._server_state", state):
            result = get_max_context_window()
            assert result == 32768

    def test_model_setting_overrides_global(self):
        """Test model-specific setting takes priority over global."""
        from omlx.server import get_max_context_window

        state = self._make_server_state(global_max_ctx=32768)
        mock_manager = MagicMock()
        mock_manager.get_settings_for_request.return_value = ModelSettings(
            max_context_window=4096
        )
        state.settings_manager = mock_manager

        with patch("omlx.server._server_state", state):
            result = get_max_context_window("test-model")
            assert result == 4096

    def test_falls_back_to_global_when_model_not_set(self):
        """Test falls back to global when model has no max_context_window."""
        from omlx.server import get_max_context_window

        state = self._make_server_state(global_max_ctx=65536)
        mock_manager = MagicMock()
        mock_manager.get_settings_for_request.return_value = ModelSettings(
            max_context_window=None
        )
        state.settings_manager = mock_manager

        with patch("omlx.server._server_state", state):
            result = get_max_context_window("test-model")
            assert result == 65536

    def test_no_model_id_returns_global(self):
        """Test returns global when model_id is None."""
        from omlx.server import get_max_context_window

        state = self._make_server_state(global_max_ctx=16384)
        with patch("omlx.server._server_state", state):
            result = get_max_context_window(None)
            assert result == 16384

    def _mount_native_and_policy(
        self, native_ctx: int | None, policy_cap: int | None
    ):
        """Mount a server state with a model that has the given native
        context length, the policy field set to ``policy_cap``, and no
        per-model override."""
        state = self._make_server_state(
            global_max_ctx=32768, policy_cap=policy_cap
        )
        mock_manager = MagicMock()
        mock_manager.get_settings_for_request.return_value = ModelSettings(
            max_context_window=None
        )
        state.settings_manager = mock_manager

        mock_pool = MagicMock()
        mock_entry = MagicMock()
        mock_entry.model_context_length = native_ctx
        mock_pool.get_entry.return_value = mock_entry
        state.engine_pool = mock_pool
        return state

    def test_policy_unset_native_wins_unchanged(self):
        """With ``max_context_window_policy`` unset, the model's
        native context length is returned verbatim — existing
        installs see no behavior change after this PR."""
        from omlx.server import get_max_context_window

        state = self._mount_native_and_policy(
            native_ctx=262_144, policy_cap=None
        )
        with patch("omlx.server._server_state", state):
            assert get_max_context_window("big-model") == 262_144

    def test_policy_set_clamps_native(self):
        """With ``max_context_window_policy=128_000`` and a model that
        natively declares 256 K, the effective cap is the policy."""
        from omlx.server import get_max_context_window

        state = self._mount_native_and_policy(
            native_ctx=262_144, policy_cap=128_000
        )
        with patch("omlx.server._server_state", state):
            assert get_max_context_window("big-model") == 128_000, (
                "Policy of 128k must clamp a model that natively declares 256k"
            )

    def test_policy_set_native_below_policy_wins(self):
        """When the model's native length is already below the policy,
        the native value wins — policy is a ceiling, not a floor."""
        from omlx.server import get_max_context_window

        state = self._mount_native_and_policy(
            native_ctx=32_768, policy_cap=128_000
        )
        with patch("omlx.server._server_state", state):
            assert get_max_context_window("small-model") == 32_768

    def test_per_model_override_escapes_policy(self):
        """A per-model override is the operator's explicit per-model
        choice; the global policy cap does NOT clamp it. This is the
        operator's escape hatch for individual models that should
        exceed the policy."""
        from omlx.server import get_max_context_window

        state = self._mount_native_and_policy(
            native_ctx=100_000, policy_cap=64_000
        )
        # Add a per-model override above both native and policy
        state.settings_manager = MagicMock()
        state.settings_manager.get_settings_for_request.return_value = ModelSettings(
            max_context_window=200_000
        )
        with patch("omlx.server._server_state", state):
            assert get_max_context_window("override-model") == 200_000, (
                "Per-model override must escape the policy clamp"
            )

    def test_policy_does_not_apply_to_fallback_path(self):
        """When the model has no discoverable native context AND no
        per-model override, the fallback default applies — the policy
        is documented as clamping the *native* path only. Existing
        ``settings.json`` files with the historical 32768 fallback
        therefore keep working unchanged even when a policy is later
        added to the install."""
        from omlx.server import get_max_context_window

        # native_ctx=None: model config doesn't expose a context length
        state = self._mount_native_and_policy(
            native_ctx=None, policy_cap=16_000
        )
        with patch("omlx.server._server_state", state):
            # Fallback (32768) returned, not the policy (16_000).
            assert get_max_context_window("no-native-model") == 32_768

    def test_loaded_engine_plan_lowers_the_limit(self):
        """An engine that fits its context to memory (Splash) caps the limit,
        so a longer prompt gets the standard overflow error from oMLX."""
        from omlx.server import get_max_context_window

        state = self._mount_native_and_policy(native_ctx=262_144, policy_cap=None)
        engine = state.engine_pool.get_entry.return_value.engine
        engine.max_context_tokens = 77_817
        with patch("omlx.server._server_state", state):
            assert get_max_context_window("splash-model") == 77_817
        engine.max_context_tokens = 300_000
        with patch("omlx.server._server_state", state):
            assert get_max_context_window("splash-model") == 262_144


class TestUnknownModelFallbackWindow:
    """An unknown model name served through model_fallback takes the context
    window of the default model that actually handles it, not the server-level
    sampling default."""

    def _make_state(self, *, fallback=True, default_model="default-model"):
        from omlx.server import SamplingDefaults
        from omlx.settings import GlobalSettings

        state = MagicMock()
        state.sampling = SamplingDefaults(max_context_window=32_768)
        state.global_settings = GlobalSettings()
        state.global_settings.model.model_fallback = fallback
        state.default_model = default_model
        state.settings_manager = MagicMock()
        state.settings_manager.get_settings_for_request.return_value = ModelSettings(
            max_context_window=None
        )

        mock_pool = MagicMock()
        default_entry = MagicMock()
        default_entry.model_context_length = 1_048_576
        default_entry.engine.max_context_tokens = None
        other_entry = MagicMock()
        other_entry.model_context_length = 4096
        other_entry.engine.max_context_tokens = None
        entries = {"default-model": default_entry, "other-model": other_entry}
        mock_pool.get_entry.side_effect = entries.get
        mock_pool.resolve_model_id.side_effect = (
            lambda mid, _sm, claude_tier_aliases=None: mid
        )
        state.engine_pool = mock_pool
        return state, default_entry

    def test_unknown_name_takes_default_model_window(self):
        from omlx.server import get_max_context_window

        state, _ = self._make_state()
        with patch("omlx.server._server_state", state):
            assert get_max_context_window("unknown-model") == 1_048_576
            assert get_max_context_window("unknown-model") == get_max_context_window(
                "default-model"
            )

    def test_fallback_disabled_keeps_server_default(self):
        from omlx.server import get_max_context_window

        state, _ = self._make_state(fallback=False)
        with patch("omlx.server._server_state", state):
            assert get_max_context_window("unknown-model") == 32_768

    def test_no_default_model_keeps_server_default(self):
        from omlx.server import get_max_context_window

        state, _ = self._make_state(default_model=None)
        with patch("omlx.server._server_state", state):
            assert get_max_context_window("unknown-model") == 32_768

    def test_known_model_keeps_its_own_window(self):
        from omlx.server import get_max_context_window

        state, _ = self._make_state()
        with patch("omlx.server._server_state", state):
            assert get_max_context_window("other-model") == 4096

    def test_default_per_model_override_wins_over_server_default(self):
        from omlx.server import get_max_context_window

        state, _ = self._make_state()
        state.settings_manager.get_settings_for_request.side_effect = (
            lambda model_id, **kwargs: ModelSettings(
                max_context_window=2_000_000 if model_id == "default-model" else None
            )
        )
        with patch("omlx.server._server_state", state):
            assert get_max_context_window("unknown-model") == 2_000_000

    def test_loaded_engine_plan_lowers_default_window(self):
        from omlx.server import get_max_context_window

        state, default_entry = self._make_state()
        default_entry.engine.max_context_tokens = 77_817
        with patch("omlx.server._server_state", state):
            assert get_max_context_window("unknown-model") == 77_817

    def test_validate_context_window_uses_default_model_window(self):
        from omlx.server import validate_context_window

        state, _ = self._make_state()
        with patch("omlx.server._server_state", state):
            validate_context_window(300_000, "unknown-model")
            with pytest.raises(HTTPException) as exc_info:
                validate_context_window(1_048_577, "unknown-model")
            assert "1048576 maximum context length" in exc_info.value.detail


class TestValidateContextWindow:
    """Tests for validate_context_window()."""

    def _make_server_state(self, global_max_ctx=32768):
        from omlx.server import SamplingDefaults

        state = MagicMock()
        state.sampling = SamplingDefaults(max_context_window=global_max_ctx)
        state.settings_manager = None
        return state

    def test_passes_when_under_limit(self):
        """Test no exception when token count is under limit."""
        from omlx.server import validate_context_window

        state = self._make_server_state(global_max_ctx=1000)
        with patch("omlx.server._server_state", state):
            # Should not raise
            validate_context_window(500)

    def test_passes_at_exact_limit(self):
        """Test no exception when token count equals limit."""
        from omlx.server import validate_context_window

        state = self._make_server_state(global_max_ctx=1000)
        with patch("omlx.server._server_state", state):
            # Should not raise (equal is OK)
            validate_context_window(1000)

    def test_raises_when_over_limit(self):
        """Test HTTPException raised when token count exceeds limit."""
        from omlx.server import validate_context_window

        state = self._make_server_state(global_max_ctx=1000)
        with patch("omlx.server._server_state", state):
            with pytest.raises(HTTPException) as exc_info:
                validate_context_window(1001)
            # Overflow markers that clients match before compacting.
            detail = exc_info.value.detail.lower()
            assert exc_info.value.status_code == 400
            assert exc_info.value.code == "context_length_exceeded"
            assert "prompt is too long: 1001 tokens > 1000" in detail
            assert "maximum context length" in detail

    def test_raises_with_model_specific_limit(self):
        """Test uses model-specific limit when available."""
        from omlx.server import validate_context_window

        state = self._make_server_state(global_max_ctx=32768)
        mock_manager = MagicMock()
        mock_manager.get_settings_for_request.return_value = ModelSettings(
            max_context_window=100
        )
        state.settings_manager = mock_manager

        with patch("omlx.server._server_state", state):
            with pytest.raises(HTTPException) as exc_info:
                validate_context_window(200, "test-model")
            assert exc_info.value.status_code == 400
            assert "200 tokens > 100" in exc_info.value.detail


class TestCountChatTokens:
    """Tests for BatchedEngine.count_chat_tokens()."""

    def test_count_chat_tokens(self):
        """Test token counting with mocked tokenizer."""
        from omlx.engine.batched import BatchedEngine

        engine = BatchedEngine.__new__(BatchedEngine)
        engine._loaded = True

        # Mock tokenizer
        mock_tokenizer = MagicMock()
        mock_tokenizer.apply_chat_template.return_value = "formatted prompt"
        mock_tokenizer.encode.return_value = [1, 2, 3, 4, 5]
        engine._tokenizer = mock_tokenizer

        # Mock model (not gpt_oss)
        engine._model = MagicMock(spec=[])
        engine._enable_thinking = None

        messages = [{"role": "user", "content": "Hello"}]
        count = engine.count_chat_tokens(messages)

        assert count == 5
        mock_tokenizer.apply_chat_template.assert_called_once()
        mock_tokenizer.encode.assert_called_once_with("formatted prompt")

    def test_count_chat_tokens_with_tools(self):
        """Test token counting includes tools in template."""
        from omlx.engine.batched import BatchedEngine

        engine = BatchedEngine.__new__(BatchedEngine)
        engine._loaded = True

        mock_tokenizer = MagicMock()
        mock_tokenizer.apply_chat_template.return_value = "prompt with tools"
        mock_tokenizer.encode.return_value = [1, 2, 3, 4, 5, 6, 7]
        engine._tokenizer = mock_tokenizer
        engine._model = MagicMock(spec=[])
        engine._enable_thinking = None

        messages = [{"role": "user", "content": "Call a tool"}]
        tools = [{"type": "function", "function": {"name": "test"}}]
        count = engine.count_chat_tokens(messages, tools)

        assert count == 7


class TestGetRerankMaxLength:
    """get_rerank_max_length() mirrors get_embedding_max_length but must not
    consult the LLM-oriented global sampling default: only an explicit request
    or the model's own per-model max_context_window override applies."""

    def test_request_value_wins(self):
        from omlx.server import get_rerank_max_length

        with patch("omlx.server.get_model_settings_for_request") as gm:
            assert get_rerank_max_length("m", 1024) == 1024
            gm.assert_not_called()

    def test_per_model_override_applies(self):
        from omlx.server import get_rerank_max_length

        settings = ModelSettings(max_context_window=4096)
        with patch(
            "omlx.server.get_model_settings_for_request", return_value=settings
        ):
            assert get_rerank_max_length("m") == 4096

    def test_no_override_defers_to_model_default(self):
        """None lets the reranker resolve its own declared model_max_length."""
        from omlx.server import get_rerank_max_length

        with patch(
            "omlx.server.get_model_settings_for_request",
            return_value=ModelSettings(max_context_window=None),
        ):
            assert get_rerank_max_length("m") is None

    def test_missing_settings_defers_to_model_default(self):
        from omlx.server import get_rerank_max_length

        with patch("omlx.server.get_model_settings_for_request", return_value=None):
            assert get_rerank_max_length("m") is None
