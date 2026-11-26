# SPDX-License-Identifier: Apache-2.0
"""Tests for omlx.utils.model_loading.maybe_load_custom_quantization."""

import copy
import gc
import json
import logging
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import mlx.core as mx
import mlx.nn as nn
import mlx_lm.utils as mlx_lm_utils
import mlx_vlm.utils as mlx_vlm_utils
import numpy as np
import pytest
from mlx.utils import tree_flatten
from safetensors.numpy import save_file

from omlx.cache.paged_ssd_cache import numerics_revision_for_model
from omlx.oqh import modules as oqh_modules
from omlx.patches import prism_hadamard_verify, q2_verify_qmv, qwen35_verify_qmm
from omlx.utils import model_loading
from omlx.utils.model_loading import (
    dflash_draft_for,
    ensure_model_code_trusted,
    maybe_apply_pre_load_patches,
    maybe_load_custom_quantization,
    preflight_text_remote_code,
)

try:
    from mlx_vlm.models.prism_hadamard_qwen35 import Model as PrismModel
    from mlx_vlm.models.prism_hadamard_qwen35 import ModelConfig as PrismModelConfig
    from mlx_vlm.models.prism_hadamard_qwen35.prism_hadamard_qwen35 import (
        hadamard_transform as ref_hadamard_transform,
    )
    from mlx_vlm.models.qwen3_5.config import TextConfig as Qwen35TextConfig
    from mlx_vlm.models.qwen3_5.config import VisionConfig as Qwen35VisionConfig

    HAS_PRISM_HADAMARD = True
except ImportError:
    HAS_PRISM_HADAMARD = False


def _write_config(tmp_path, body: str) -> str:
    (tmp_path / "config.json").write_text(body)
    return str(tmp_path)


def _write_mtp_index(tmp_path, has_mtp: bool) -> None:
    """Drop a stub ``model.safetensors.index.json`` next to config.json so
    ``_checkpoint_has_mtp_weights`` resolves deterministically in tests."""
    keys = {"language_model.model.embed_tokens.weight": "model.safetensors"}
    if has_mtp:
        keys["language_model.mtp.fc.weight"] = "model.safetensors"
    (tmp_path / "model.safetensors.index.json").write_text(
        '{"metadata": {}, "weight_map": ' + str(keys).replace("'", '"') + "}"
    )


class TestRemoteCodePreflight:
    @pytest.mark.parametrize("trusted", [False, True])
    def test_final_tokenizer_load_uses_the_configured_trust_setting(
        self, monkeypatch, trusted
    ):
        monkeypatch.setattr(model_loading, "preflight_text_remote_code", MagicMock())
        loader = MagicMock(return_value=("MODEL", "TOKENIZER"))
        monkeypatch.setitem(sys.modules, "mlx_lm", types.SimpleNamespace(load=loader))
        options = {"trust_remote_code": not trusted, "tool_parser_type": "k2_horizon"}
        model_loading.lm_load_compat(
            "K2", trust_remote_code=trusted, tokenizer_config=options
        )
        actual = loader.call_args.kwargs
        assert actual["tokenizer_config"] == {
            "trust_remote_code": trusted, "tool_parser_type": "k2_horizon"
        }
        assert actual["trust_remote_code"] is trusted
        assert options["trust_remote_code"] is not trusted

    def test_custom_model_file_is_rejected_before_weight_loading(self, tmp_path):
        with pytest.raises(ValueError, match="Enable Trust Remote Code"):
            ensure_model_code_trusted(
                {"model_file": "modeling_custom.py"},
                model_path=tmp_path,
                trust_remote_code=False,
            )

    @pytest.mark.parametrize(
        "trusted, error", [(False, ValueError), (True, AttributeError)]
    )
    def test_vlm_load_runs_the_model_file_only_when_trusted(
        self, tmp_path, trusted, error
    ):
        (tmp_path / "config.json").write_text(
            '{"model_type": "custom_vlm", "model_file": "arch.py", "vision_config": {}}'
        )
        (tmp_path / "arch.py").write_text(
            "import pathlib\npathlib.Path(__file__).with_name('ran').touch()\n"
        )
        mx.save_safetensors(str(tmp_path / "model.safetensors"), {"w": mx.zeros(1)})
        with pytest.raises(error):
            mlx_vlm_utils.load_model(tmp_path, trust_remote_code=trusted)
        assert (tmp_path / "ran").exists() is trusted

    def test_tokenizer_trust_failure_happens_before_mlx_lm_load(
        self, tmp_path, monkeypatch
    ):
        (tmp_path / "config.json").write_text(
            '{"model_type": "llama", "auto_map": {"AutoConfig": "x.Y"}}'
        )
        (tmp_path / "tokenizer_config.json").write_text(
            '{"auto_map": {"AutoTokenizer": ["tokenization_x.X", null]}}'
        )

        tokenizer_load = MagicMock(
            side_effect=ValueError("trust_remote_code=True is required")
        )
        fake_utils = types.SimpleNamespace(
            _download=MagicMock(return_value=tmp_path),
            load_config=MagicMock(
                return_value={
                    "model_type": "llama",
                    "auto_map": {"AutoConfig": "x.Y"},
                }
            ),
            load_tokenizer=tokenizer_load,
        )
        model_load = MagicMock()
        fake_mlx_lm = types.ModuleType("mlx_lm")
        fake_mlx_lm.utils = fake_utils
        fake_mlx_lm.load = model_load
        monkeypatch.setitem(sys.modules, "mlx_lm", fake_mlx_lm)

        with pytest.raises(ValueError, match="trust_remote_code=True"):
            model_loading.lm_load_compat(str(tmp_path), trust_remote_code=False)

        model_load.assert_not_called()
        tokenizer_load.assert_called_once()
        assert tokenizer_load.call_args.args[1]["trust_remote_code"] is False

    def test_safe_metadata_does_not_load_the_tokenizer_twice(
        self, tmp_path, monkeypatch
    ):
        (tmp_path / "config.json").write_text('{"model_type": "llama"}')
        fake_utils = types.SimpleNamespace(
            _download=MagicMock(return_value=tmp_path),
            load_config=MagicMock(return_value={"model_type": "llama"}),
            load_tokenizer=MagicMock(),
        )
        fake_mlx_lm = types.ModuleType("mlx_lm")
        fake_mlx_lm.utils = fake_utils
        monkeypatch.setitem(sys.modules, "mlx_lm", fake_mlx_lm)

        preflight_text_remote_code(str(tmp_path), trust_remote_code=False)

        fake_utils.load_tokenizer.assert_not_called()


class TestNoDispatch:
    """Cases where the dispatcher should return None and let the caller
    fall back to the standard mlx-lm/mlx-vlm load path."""

    def test_missing_config_returns_none(self, tmp_path):
        # tmp_path has no config.json
        assert maybe_load_custom_quantization(str(tmp_path), is_vlm=False) is None

    def test_malformed_config_returns_none(self, tmp_path):
        path = _write_config(tmp_path, "{not valid json")
        assert maybe_load_custom_quantization(path, is_vlm=False) is None

    def test_no_quantization_config_returns_none(self, tmp_path):
        path = _write_config(tmp_path, '{"model_type": "llama"}')
        assert maybe_load_custom_quantization(path, is_vlm=False) is None

    def test_empty_quant_method_returns_none(self, tmp_path):
        path = _write_config(tmp_path, '{"quantization_config": {}}')
        assert maybe_load_custom_quantization(path, is_vlm=False) is None

    def test_unknown_quant_method_returns_none(self, tmp_path):
        # Methods we don't dispatch on (mlx-lm may or may not handle them
        # natively; either way the dispatcher stays out of the way).
        path = _write_config(
            tmp_path,
            '{"quantization_config": {"quant_method": "awq"}}',
        )
        assert maybe_load_custom_quantization(path, is_vlm=False) is None


def _install_paroquant_stub(monkeypatch, load_impl):
    """Register a minimal paroquant.inference.backends.mlx.load stub."""
    names = [
        "paroquant",
        "paroquant.inference",
        "paroquant.inference.backends",
        "paroquant.inference.backends.mlx",
    ]
    for name in names:
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    load_mod = types.ModuleType("paroquant.inference.backends.mlx.load")
    load_mod.load = load_impl
    monkeypatch.setitem(sys.modules, "paroquant.inference.backends.mlx.load", load_mod)


class TestParoquantDispatch:
    """Cases where quant_method == 'paroquant'."""

    def test_paroquant_missing_raises_install_hint(self, tmp_path, monkeypatch):
        # Force the import to fail: shadow the package with a sentinel that
        # blocks submodule resolution. setitem(..., None) makes `import X`
        # raise ImportError in the standard machinery.
        for name in [
            "paroquant",
            "paroquant.inference",
            "paroquant.inference.backends",
            "paroquant.inference.backends.mlx",
            "paroquant.inference.backends.mlx.load",
        ]:
            monkeypatch.setitem(sys.modules, name, None)

        path = _write_config(
            tmp_path,
            '{"quantization_config": {"quant_method": "paroquant"}}',
        )
        with pytest.raises(ImportError, match="paroquant"):
            maybe_load_custom_quantization(path, is_vlm=False)

    def test_paroquant_text_load_returns_tuple(self, tmp_path, monkeypatch):
        def fake_load(model_path, force_text):
            assert force_text is True
            return "MODEL", "PROC", False

        _install_paroquant_stub(monkeypatch, fake_load)

        path = _write_config(
            tmp_path,
            '{"quantization_config": {"quant_method": "paroquant"}}',
        )
        result = maybe_load_custom_quantization(path, is_vlm=False)
        assert result == ("MODEL", "PROC")

    def test_paroquant_vlm_load_returns_tuple(self, tmp_path, monkeypatch):
        def fake_load(model_path, force_text):
            assert force_text is False
            return "VLM_MODEL", "VLM_PROC", True

        _install_paroquant_stub(monkeypatch, fake_load)

        path = _write_config(
            tmp_path,
            '{"quantization_config": {"quant_method": "paroquant"}}',
        )
        result = maybe_load_custom_quantization(path, is_vlm=True)
        assert result == ("VLM_MODEL", "VLM_PROC")

    def test_paroquant_text_only_for_vlm_load_raises(self, tmp_path, monkeypatch):
        # is_vlm=True but the loader returned (..., loaded_is_vlm=False).
        def fake_load(model_path, force_text):
            return "MODEL", "PROC", False

        _install_paroquant_stub(monkeypatch, fake_load)

        path = _write_config(
            tmp_path,
            '{"quantization_config": {"quant_method": "paroquant"}}',
        )
        with pytest.raises(ValueError, match="text-only"):
            maybe_load_custom_quantization(path, is_vlm=True)

    def test_quant_method_case_insensitive(self, tmp_path, monkeypatch):
        # The dispatcher lowercases quant_method, so mixed-case configs
        # (e.g. produced by other tooling) still hit the paroquant path.
        captured = {}

        def fake_load(model_path, force_text):
            captured["called"] = True
            return "M", "P", False

        _install_paroquant_stub(monkeypatch, fake_load)
        path = _write_config(
            tmp_path,
            '{"quantization_config": {"quant_method": "ParoQuant"}}',
        )
        assert maybe_load_custom_quantization(path, is_vlm=False) == ("M", "P")
        assert captured["called"] is True


class TestLlama4PreLoadDispatch:
    @pytest.mark.parametrize(
        "body",
        [
            '{"model_type": "llama4", "text_config": {}}',
            '{"model_type": "mllama", "text_config": {"model_type": "llama4"}}',
        ],
    )
    def test_llama4_attention_patch_applies(self, tmp_path, monkeypatch, body):
        monkeypatch.setattr(model_loading, "_patch_mlx_lm_load_config", lambda: None)
        monkeypatch.setitem(
            sys.modules,
            "omlx.patches.mlx_lm_mtp",
            MagicMock(set_mtp_active=MagicMock()),
        )
        apply_mock = MagicMock(return_value=True)
        monkeypatch.setitem(
            sys.modules,
            "omlx.patches.llama4_attention",
            MagicMock(apply_llama4_attention_patch=apply_mock),
        )

        path = _write_config(tmp_path, body)
        maybe_apply_pre_load_patches(path)

        apply_mock.assert_called_once_with()


class TestLoadTextModel:
    def test_forwards_trust_remote_code(self, tmp_path, monkeypatch):
        path = _write_config(tmp_path, '{"model_type": "llama"}')
        maybe_apply = MagicMock()
        monkeypatch.setattr(model_loading, "maybe_apply_pre_load_patches", maybe_apply)

        load_mock = MagicMock(return_value=("MODEL", "TOKENIZER"))
        monkeypatch.setitem(sys.modules, "mlx_lm", MagicMock(load=load_mock))

        settings = types.SimpleNamespace(trust_remote_code=True)
        result = model_loading.load_text_model(
            path,
            tokenizer_config={"trust_remote_code": True},
            model_settings=settings,
        )

        assert result == ("MODEL", "TOKENIZER")
        maybe_apply.assert_called_once_with(path, model_settings=settings)
        load_mock.assert_called_once_with(
            path,
            tokenizer_config={"trust_remote_code": True},
            trust_remote_code=True,
        )


class TestVlmMtpPreLoadDispatch:
    """maybe_apply_pre_load_patches must wire the mlx-vlm MTP sanitize
    patch alongside the runtime patch for MTP-capable VLM checkpoints.

    The dense Qwen3.5/3.6 VLM runtime patch does not touch Model.sanitize;
    it relies on apply_mlx_vlm_mtp_patch having installed the mtp.*
    preservation first. If only the runtime patch runs, stock mlx-vlm
    sanitize strips every mtp.* key and the MTP head loads at random
    init (PR #1320).

    MoE VLMs without declared MTP heads still need the sanitize replacement
    so pre-converted switch_mlp weights load (issue #1261); runtime patch
    must not run on that path."""

    def _stub_patches(self, monkeypatch):
        """Replace the patch modules with mocks that record call order.

        Returns the recorded-order list plus the sanitize/runtime/attach
        mocks."""
        calls: list[str] = []
        sanitize_mock = MagicMock(side_effect=lambda: calls.append("sanitize") or True)
        runtime_mock = MagicMock(
            side_effect=lambda *_a: calls.append("runtime") or True
        )
        attach_mock = MagicMock(
            side_effect=lambda enabled: calls.append(f"attach={enabled}")
        )
        # Side-step the real mlx-lm load_config monkey-patch.
        monkeypatch.setattr(model_loading, "_patch_mlx_lm_load_config", lambda: None)
        monkeypatch.setitem(
            sys.modules,
            "omlx.patches.mlx_lm_mtp",
            MagicMock(
                set_mtp_active=MagicMock(),
                apply_mlx_lm_mtp_patch=MagicMock(return_value=True),
            ),
        )
        monkeypatch.setitem(
            sys.modules,
            "omlx.patches.mlx_vlm_mtp",
            MagicMock(
                apply_mlx_vlm_mtp_patch=sanitize_mock,
                apply_mlx_vlm_mtp_runtime_patch=runtime_mock,
                set_mtp_attach_enabled=attach_mock,
            ),
        )
        return calls, sanitize_mock, runtime_mock, attach_mock

    @pytest.mark.parametrize("model_type", ["qwen3_5", "qwen3_5_moe", "qwen4_exp"])
    @pytest.mark.parametrize("for_vlm", [False, True])
    def test_qwen_ssm_mask_patch_runs_without_speculation(
        self, tmp_path, monkeypatch, model_type, for_vlm
    ):
        from omlx.patches import qwen35_ssm_mask

        self._stub_patches(monkeypatch)
        monkeypatch.setitem(
            sys.modules, "omlx.patches.mlx_vlm_qwen4_exp_compat", MagicMock()
        )
        apply_mask = MagicMock()
        monkeypatch.setattr(qwen35_ssm_mask, "apply_qwen35_ssm_mask_patch", apply_mask)
        path = _write_config(tmp_path, json.dumps({"model_type": model_type}))

        maybe_apply_pre_load_patches(path, for_vlm=for_vlm)

        assert apply_mask.call_count == int(for_vlm)

    def test_sanitize_patch_runs_before_runtime_for_vlm_mtp(
        self, tmp_path, monkeypatch
    ):
        calls, sanitize_mock, runtime_mock, attach_mock = self._stub_patches(
            monkeypatch
        )
        # qwen3_5 (dense VLM) declaring an MTP head under text_config.
        path = _write_config(
            tmp_path,
            '{"model_type": "qwen3_5", "vision_config": {}, '
            '"text_config": {"mtp_num_hidden_layers": 1}}',
        )
        _write_mtp_index(tmp_path, has_mtp=True)
        settings = types.SimpleNamespace(mtp_enabled=True)

        maybe_apply_pre_load_patches(path, model_settings=settings, for_vlm=True)

        sanitize_mock.assert_called_once()
        runtime_mock.assert_called_once()
        attach_mock.assert_called_once_with(True)
        # Ordering matters: the dense runtime patch assumes sanitize was
        # already installed by apply_mlx_vlm_mtp_patch.
        assert calls == ["attach=True", "sanitize", "runtime"]

    def test_runtime_patch_is_scoped_to_the_loaded_model_type(
        self, tmp_path, monkeypatch
    ):
        # The runtime patches rebind methods on shared parent classes, so a
        # sweep over every architecture rewrites models this load has nothing
        # to do with. The dispatcher passes the model_type it resolved.
        _, _, runtime_mock, _ = self._stub_patches(monkeypatch)
        path = _write_config(
            tmp_path,
            '{"model_type": "glm5_next", "vision_config": {}, '
            '"text_config": {"num_nextn_predict_layers": 1}}',
        )
        _write_mtp_index(tmp_path, has_mtp=True)
        settings = types.SimpleNamespace(mtp_enabled=True)

        maybe_apply_pre_load_patches(path, model_settings=settings, for_vlm=True)

        runtime_mock.assert_called_once_with("glm5_next")

    def test_vlm_patches_applied_when_mtp_disabled_for_vlm(self, tmp_path, monkeypatch):
        # Issue #1404: persisted ``mtp.*`` weights must still get a binding
        # site on the LanguageModel tree when entering through VLMBatchedEngine
        # even with mtp_enabled=False. Otherwise mlx-vlm's strict load_weights
        # fails with "parameters not in model" and the engine falls back to
        # LLM, silently dropping vision.
        calls, sanitize_mock, runtime_mock, attach_mock = self._stub_patches(
            monkeypatch
        )
        path = _write_config(
            tmp_path,
            '{"model_type": "qwen3_5", "vision_config": {}, '
            '"text_config": {"mtp_num_hidden_layers": 1}}',
        )
        _write_mtp_index(tmp_path, has_mtp=True)
        settings = types.SimpleNamespace(mtp_enabled=False)

        maybe_apply_pre_load_patches(path, model_settings=settings, for_vlm=True)

        sanitize_mock.assert_called_once()
        runtime_mock.assert_called_once()
        attach_mock.assert_called_once_with(True)
        assert calls == ["attach=True", "sanitize", "runtime"]

    def test_vlm_attach_disabled_when_config_declares_mtp_but_weights_missing(
        self, tmp_path, monkeypatch
    ):
        # Issue #1426: unsloth Qwen3.6 UD MLX builds declare
        # mtp_num_hidden_layers=1 in config.json but ship no mtp.* weights.
        # Attaching MTPModule there causes mlx-vlm strict load_weights to
        # fail with "Missing N parameters: language_model.mtp.*", the
        # engine falls back to LLM, and vision is silently dropped. The
        # dispatcher must flip set_mtp_attach_enabled(False) so the runtime
        # patch's __init__ wrap skips attachment for this load.
        calls, sanitize_mock, runtime_mock, attach_mock = self._stub_patches(
            monkeypatch
        )
        path = _write_config(
            tmp_path,
            '{"model_type": "qwen3_5_moe", "vision_config": {}, '
            '"text_config": {"mtp_num_hidden_layers": 1}}',
        )
        _write_mtp_index(tmp_path, has_mtp=False)
        settings = types.SimpleNamespace(mtp_enabled=False)

        maybe_apply_pre_load_patches(path, model_settings=settings, for_vlm=True)

        sanitize_mock.assert_called_once()
        # Runtime patch itself still applies (process-wide class wrap is
        # idempotent and harmless when there are no mtp.* weights to bind);
        # the gate is what prevents MTPModule attachment.
        runtime_mock.assert_called_once()
        attach_mock.assert_called_once_with(False)
        assert calls == ["attach=False", "sanitize", "runtime"]

    def test_vlm_attach_follows_weights_outside_mtp_branch(self, tmp_path, monkeypatch):
        # MiniCPM-V 4.7 builds its language model from the patched Qwen3.5
        # MoE classes but is not an MTP-compatible model_type. Without a
        # reset it reuses the attach flag of the previous VLM load.
        _, _, runtime_mock, attach_mock = self._stub_patches(monkeypatch)
        path = _write_config(
            tmp_path,
            '{"model_type": "minicpmv4_7", "vision_config": {}, '
            '"text_config": {"model_type": "qwen3_5_moe_text", '
            '"mtp_num_hidden_layers": 1}}',
        )
        _write_mtp_index(tmp_path, has_mtp=False)

        maybe_apply_pre_load_patches(path, for_vlm=True)

        attach_mock.assert_called_once_with(False)
        runtime_mock.assert_not_called()

    def test_vlm_patches_skipped_when_not_for_vlm(self, tmp_path, monkeypatch):
        # BatchedEngine / LLM loader paths must NOT touch
        # mlx-vlm classes even when the model declares MTP heads. for_vlm
        # defaults to False so they pass through without invoking mlx-vlm
        # patches.
        calls, sanitize_mock, runtime_mock, attach_mock = self._stub_patches(
            monkeypatch
        )
        path = _write_config(
            tmp_path,
            '{"model_type": "qwen3_5", "vision_config": {}, '
            '"text_config": {"mtp_num_hidden_layers": 1}}',
        )
        settings = types.SimpleNamespace(mtp_enabled=True)

        maybe_apply_pre_load_patches(path, model_settings=settings)

        sanitize_mock.assert_not_called()
        runtime_mock.assert_not_called()
        assert calls == []

    def test_gemma4_merged_assistant_dispatch(self, tmp_path, monkeypatch):
        # Gemma 4 merged-assistant checkpoints (assistant weights under
        # language_model.mtp.* + text_config.mtp_assistant_config) route
        # through the same VLM MTP pre-load dispatch as Qwen3.5/3.6.
        calls, sanitize_mock, runtime_mock, attach_mock = self._stub_patches(
            monkeypatch
        )
        path = _write_config(
            tmp_path,
            '{"model_type": "gemma4", "vision_config": {}, '
            '"text_config": {"mtp_num_hidden_layers": 4}}',
        )
        _write_mtp_index(tmp_path, has_mtp=True)
        settings = types.SimpleNamespace(mtp_enabled=True)

        maybe_apply_pre_load_patches(path, model_settings=settings, for_vlm=True)

        sanitize_mock.assert_called_once()
        runtime_mock.assert_called_once()
        attach_mock.assert_called_once_with(True)
        assert calls == ["attach=True", "sanitize", "runtime"]

    def test_gemma4_default_depth_is_eight(self, tmp_path, monkeypatch):
        # The fused multi-row verify kernel keeps gemma4 verify forwards
        # near-flat in L, so the default depth ceiling is 8 there; the
        # adaptive controller still settles shallow when accept is low.
        self._stub_patches(monkeypatch)
        path = _write_config(
            tmp_path,
            '{"model_type": "gemma4", "vision_config": {}, '
            '"text_config": {"mtp_num_hidden_layers": 4}}',
        )
        _write_mtp_index(tmp_path, has_mtp=True)
        settings = types.SimpleNamespace(mtp_enabled=True)

        maybe_apply_pre_load_patches(path, model_settings=settings, for_vlm=True)

        stub = sys.modules["omlx.patches.mlx_lm_mtp"]
        stub.set_mtp_depth.assert_called_once_with(8)

    def test_gemma4_unified_merged_assistant_dispatch(self, tmp_path, monkeypatch):
        # Unified Gemma 4 exports share the Gemma 4 language runtime but use
        # their own top-level config and TextConfig subclass.
        calls, sanitize_mock, runtime_mock, attach_mock = self._stub_patches(
            monkeypatch
        )
        path = _write_config(
            tmp_path,
            '{"model_type": "gemma4_unified", "vision_config": {}, '
            '"text_config": {"mtp_num_hidden_layers": 4}}',
        )
        _write_mtp_index(tmp_path, has_mtp=True)
        settings = types.SimpleNamespace(mtp_enabled=True)

        maybe_apply_pre_load_patches(path, model_settings=settings, for_vlm=True)

        sanitize_mock.assert_called_once()
        runtime_mock.assert_called_once()
        attach_mock.assert_called_once_with(True)
        assert calls == ["attach=True", "sanitize", "runtime"]

    def test_gemma4_explicit_depth_overrides_default(self, tmp_path, monkeypatch):
        self._stub_patches(monkeypatch)
        path = _write_config(
            tmp_path,
            '{"model_type": "gemma4", "vision_config": {}, '
            '"text_config": {"mtp_num_hidden_layers": 4}}',
        )
        _write_mtp_index(tmp_path, has_mtp=True)
        settings = types.SimpleNamespace(mtp_enabled=True, mtp_adaptive_max_depth=2)

        maybe_apply_pre_load_patches(path, model_settings=settings, for_vlm=True)

        stub = sys.modules["omlx.patches.mlx_lm_mtp"]
        stub.set_mtp_depth.assert_called_once_with(2)

    def test_fixed_depth_takes_precedence_over_adaptive_max(
        self, tmp_path, monkeypatch
    ):
        self._stub_patches(monkeypatch)
        path = _write_config(
            tmp_path,
            '{"model_type": "gemma4", "vision_config": {}, '
            '"text_config": {"mtp_num_hidden_layers": 4}}',
        )
        _write_mtp_index(tmp_path, has_mtp=True)
        settings = types.SimpleNamespace(
            mtp_enabled=True, mtp_adaptive_max_depth=6, mtp_fixed_depth=2
        )

        maybe_apply_pre_load_patches(path, model_settings=settings, for_vlm=True)

        stub = sys.modules["omlx.patches.mlx_lm_mtp"]
        stub.set_mtp_depth.assert_called_once_with(2, fixed=True)

    @pytest.mark.parametrize(
        ("nax", "depth", "expected"),
        [(True, None, 4), (False, None, 3), (True, 3, 3), (True, 5, 5), (True, 6, 6)],
    )
    def test_dense_qwen_default_depth_follows_nax(
        self, tmp_path, monkeypatch, nax, depth, expected
    ):
        self._stub_patches(monkeypatch)
        monkeypatch.setattr(model_loading, "_nax_available", lambda: nax)
        path = _write_config(
            tmp_path,
            '{"model_type": "qwen3_5", "vision_config": {}, '
            '"text_config": {"mtp_num_hidden_layers": 1}}',
        )
        _write_mtp_index(tmp_path, has_mtp=True)
        settings = types.SimpleNamespace(mtp_enabled=True, mtp_adaptive_max_depth=depth)

        maybe_apply_pre_load_patches(path, model_settings=settings, for_vlm=True)

        stub = sys.modules["omlx.patches.mlx_lm_mtp"]
        stub.set_mtp_depth.assert_called_once_with(expected)

    @pytest.mark.parametrize(
        ("model_type", "depth", "expected"),
        [("deepseek_v41", None, 5), ("deepseek_v41", 3, 3), ("ernie5_5_moe", None, 5)],
    )
    def test_dspark_default_depth_is_the_dspark_block(
        self, tmp_path, monkeypatch, model_type, depth, expected
    ):
        self._stub_patches(monkeypatch)
        monkeypatch.setitem(
            sys.modules, "omlx.patches.deepseek_v41", MagicMock(apply_patch=MagicMock())
        )
        text = {"num_nextn_predict_layers": 3, "dspark_block_size": 5}
        path = _write_config(
            tmp_path,
            json.dumps({"model_type": model_type, "vision_config": {}, "text_config": text}),
        )
        _write_mtp_index(tmp_path, has_mtp=True)
        settings = types.SimpleNamespace(mtp_enabled=True, mtp_adaptive_max_depth=depth)

        maybe_apply_pre_load_patches(path, model_settings=settings, for_vlm=True)

        stub = sys.modules["omlx.patches.mlx_lm_mtp"]
        stub.set_mtp_depth.assert_called_once_with(expected)

    @pytest.mark.parametrize("nax", [True, False])
    @pytest.mark.parametrize("for_vlm", [True, False])
    @pytest.mark.parametrize("depth", [None, 3, 4, 5, 6])
    def test_qwen_27b_adaptive_ceiling_has_floor_four(
        self, tmp_path, monkeypatch, nax, for_vlm, depth
    ):
        self._stub_patches(monkeypatch)
        monkeypatch.setattr(model_loading, "_nax_available", lambda: nax)
        text = {
            "mtp_num_hidden_layers": 1,
            "hidden_size": 5120,
            "num_hidden_layers": 64,
        }
        config = {"model_type": "qwen3_5"}
        if for_vlm:
            config.update(vision_config={}, text_config=text)
        else:
            config.update(text)
        path = _write_config(tmp_path, json.dumps(config))
        _write_mtp_index(tmp_path, has_mtp=True)
        settings = types.SimpleNamespace(mtp_enabled=True, mtp_adaptive_max_depth=depth)

        maybe_apply_pre_load_patches(path, model_settings=settings, for_vlm=for_vlm)

        stub = sys.modules["omlx.patches.mlx_lm_mtp"]
        stub.set_mtp_depth.assert_called_once_with(max(4, depth or 4))

    def test_gemma4_without_mtp_heads_skips_mtp_patches(self, tmp_path, monkeypatch):
        # Plain gemma4 VLMs (no merged assistant) must stay untouched by
        # the MTP dispatch — no declared heads, no runtime patch. The attach
        # flag is still reset so a previous load cannot leak into this one.
        calls, sanitize_mock, runtime_mock, attach_mock = self._stub_patches(
            monkeypatch
        )
        path = _write_config(
            tmp_path,
            '{"model_type": "gemma4", "vision_config": {}, "text_config": {}}',
        )
        settings = types.SimpleNamespace(mtp_enabled=False)

        maybe_apply_pre_load_patches(path, model_settings=settings, for_vlm=True)

        runtime_mock.assert_not_called()
        attach_mock.assert_called_once_with(False)
        assert "runtime" not in calls

    def test_qwen36_moe_vlm_sanitize_when_no_mtp_heads(self, tmp_path, monkeypatch):
        # mlx-lm Qwen3.6 MoE VLMs without MTP heads still need the mlx-vlm
        # sanitize replacement so pre-converted switch_mlp weights load.
        # Runtime MTP patch must NOT run — there is no mtp.* tree to bind.
        calls, sanitize_mock, runtime_mock, attach_mock = self._stub_patches(
            monkeypatch
        )
        path = _write_config(
            tmp_path,
            '{"model_type": "qwen3_5_moe", "vision_config": {}, '
            '"text_config": {"mtp_num_hidden_layers": 0}}',
        )
        settings = types.SimpleNamespace(mtp_enabled=False)

        maybe_apply_pre_load_patches(path, model_settings=settings, for_vlm=True)

        sanitize_mock.assert_called_once()
        runtime_mock.assert_not_called()
        assert calls == ["attach=False", "sanitize"]

    def test_qwen36_moe_vlm_sanitize_skipped_without_for_vlm(
        self, tmp_path, monkeypatch
    ):
        calls, sanitize_mock, runtime_mock, attach_mock = self._stub_patches(
            monkeypatch
        )
        path = _write_config(
            tmp_path,
            '{"model_type": "qwen3_5_moe", "vision_config": {}, '
            '"text_config": {"mtp_num_hidden_layers": 0}}',
        )
        settings = types.SimpleNamespace(mtp_enabled=False)

        maybe_apply_pre_load_patches(path, model_settings=settings)

        sanitize_mock.assert_not_called()
        runtime_mock.assert_not_called()
        assert calls == []


class TestSpeculativeBackendLog:
    @staticmethod
    def _load(tmp_path, monkeypatch, *, has_mtp: bool) -> None:
        monkeypatch.setattr(model_loading, "_patch_mlx_lm_load_config", lambda: None)
        stub = MagicMock(apply_mlx_lm_mtp_patch=MagicMock(return_value=True))
        monkeypatch.setitem(sys.modules, "omlx.patches.mlx_lm_mtp", stub)
        path = _write_config(
            tmp_path, '{"model_type": "qwen3_5", "num_nextn_predict_layers": 1}'
        )
        _write_mtp_index(tmp_path, has_mtp=has_mtp)
        maybe_apply_pre_load_patches(
            path, model_settings=types.SimpleNamespace(mtp_enabled=True)
        )

    def test_missing_mtp_weights_logs_inactive(self, tmp_path, monkeypatch, caplog):
        with caplog.at_level(logging.INFO):
            self._load(tmp_path, monkeypatch, has_mtp=False)

        assert "Lightning MTP is inactive" in caplog.text
        assert "Speculative backend selected" not in caplog.text

    def test_mtp_weights_present_logs_active(self, tmp_path, monkeypatch, caplog):
        with caplog.at_level(logging.INFO):
            self._load(tmp_path, monkeypatch, has_mtp=True)

        assert "Speculative backend selected" in caplog.text
        assert "inactive" not in caplog.text


class TestCheckpointHasMtpWeights:
    """``_checkpoint_has_mtp_weights`` decides whether the mlx-vlm runtime
    patch attaches ``MTPModule`` at load time. The scan must:

    - return True when ``model.safetensors.index.json`` declares any key
      under the ``(language_model.|model.)?mtp.`` prefix family;
    - return False when no MTP-prefixed key is found;
    - return False on missing / unreadable inputs (callers treat that as
      "no MTP weights" — the conservative choice).
    """

    def _write_index(self, tmp_path, weight_map: dict) -> None:
        import json as _json

        (tmp_path / "model.safetensors.index.json").write_text(
            _json.dumps({"metadata": {}, "weight_map": weight_map})
        )

    def test_returns_true_when_index_has_language_model_mtp(self, tmp_path):
        self._write_index(
            tmp_path,
            {
                "language_model.model.embed_tokens.weight": "model.safetensors",
                "language_model.mtp.fc.weight": "model.safetensors",
            },
        )
        assert model_loading._checkpoint_has_mtp_weights(str(tmp_path)) is True
        assert (
            model_loading._checkpoint_qwen4_mtp_weight_prefix(str(tmp_path))
            == "language_model.mtp."
        )

    def test_returns_true_when_index_has_bare_mtp(self, tmp_path):
        self._write_index(
            tmp_path,
            {"mtp.layers.0.self_attn.q_proj.weight": "model.safetensors"},
        )
        assert model_loading._checkpoint_has_mtp_weights(str(tmp_path)) is True
        assert (
            model_loading._checkpoint_qwen4_mtp_weight_prefix(str(tmp_path)) == "mtp."
        )

    def test_returns_true_when_index_has_model_language_model_mtp(self, tmp_path):
        # mlx-vlm HF-source layout before sanitize-time remap (oQ writes this).
        self._write_index(
            tmp_path,
            {"model.language_model.mtp.norm.weight": "model.safetensors"},
        )
        assert model_loading._checkpoint_has_mtp_weights(str(tmp_path)) is True
        assert (
            model_loading._checkpoint_qwen4_mtp_weight_prefix(str(tmp_path))
            == "model.language_model.mtp."
        )

    def test_returns_false_when_index_lacks_mtp(self, tmp_path):
        # Unsloth Qwen3.6 UD MLX layout: vision_tower + language_model.model.*
        # but no language_model.mtp.* keys despite mtp_num_hidden_layers > 0
        # in config.json (issue #1426).
        self._write_index(
            tmp_path,
            {
                "language_model.model.embed_tokens.weight": "model.safetensors",
                "vision_tower.blocks.0.attn.proj.weight": "model.safetensors",
            },
        )
        assert model_loading._checkpoint_has_mtp_weights(str(tmp_path)) is False
        assert model_loading._checkpoint_qwen4_mtp_weight_prefix(str(tmp_path)) is None

    @pytest.mark.parametrize(
        "prefix",
        (
            "model.layers.78",
            "language_model.model.layers.78",
            "model.language_model.layers.78",
        ),
    )
    def test_returns_true_for_nextn_layout(self, tmp_path, prefix):
        # DeepSeek-V3-style checkpoints (GLM-5.2) keep the MTP head as an
        # extra decoder layer past num_hidden_layers, not under mtp.*.
        import json as _json

        (tmp_path / "config.json").write_text(
            _json.dumps({"num_hidden_layers": 78, "num_nextn_predict_layers": 1})
        )
        self._write_index(
            tmp_path,
            {
                "model.layers.0.self_attn.q_a_proj.weight": "model.safetensors",
                f"{prefix}.eh_proj.weight": "model.safetensors",
            },
        )
        assert model_loading._checkpoint_has_mtp_weights(str(tmp_path)) is True
        assert model_loading._checkpoint_qwen4_mtp_weight_prefix(str(tmp_path)) is None

    def test_returns_false_for_qwen4_nextn_layout(self, tmp_path):
        import json as _json

        (tmp_path / "config.json").write_text(
            _json.dumps(
                {
                    "model_type": "qwen4_exp",
                    "text_config": {
                        "num_hidden_layers": 78,
                        "num_nextn_predict_layers": 1,
                    },
                }
            )
        )
        self._write_index(
            tmp_path,
            {"model.layers.78.eh_proj.weight": "model.safetensors"},
        )
        assert model_loading._checkpoint_has_mtp_weights(str(tmp_path)) is False

    def test_returns_false_for_nextn_config_without_weights(self, tmp_path):
        # Config declares nextn layers but the checkpoint stripped them.
        import json as _json

        (tmp_path / "config.json").write_text(
            _json.dumps({"num_hidden_layers": 78, "num_nextn_predict_layers": 1})
        )
        self._write_index(
            tmp_path,
            {"model.layers.0.self_attn.q_a_proj.weight": "model.safetensors"},
        )
        assert model_loading._checkpoint_has_mtp_weights(str(tmp_path)) is False

    def test_returns_false_for_empty_dir(self, tmp_path):
        # No index, no shards — caller treats as "no MTP weights".
        assert model_loading._checkpoint_has_mtp_weights(str(tmp_path)) is False

    def test_returns_false_for_nonexistent_path(self, tmp_path):
        assert (
            model_loading._checkpoint_has_mtp_weights(str(tmp_path / "does-not-exist"))
            is False
        )

    def test_returns_false_on_malformed_index(self, tmp_path):
        (tmp_path / "model.safetensors.index.json").write_text("{not valid")
        # Falls through to safetensors-header scan; no shards exist, so
        # the helper conservatively returns False.
        assert model_loading._checkpoint_has_mtp_weights(str(tmp_path)) is False

    def test_returns_true_when_later_shard_has_mtp(self, tmp_path):
        from safetensors.numpy import save_file
        import numpy as np

        save_file(
            {
                "language_model.model.embed_tokens.weight": np.zeros(
                    (1,), dtype=np.float16
                )
            },
            str(tmp_path / "model-00001-of-00002.safetensors"),
        )
        save_file(
            {"language_model.mtp.fc.weight": np.zeros((1,), dtype=np.float16)},
            str(tmp_path / "model-00002-of-00002.safetensors"),
        )

        assert model_loading._checkpoint_has_mtp_weights(str(tmp_path)) is True
        assert (
            model_loading._checkpoint_qwen4_mtp_weight_prefix(str(tmp_path))
            == "language_model.mtp."
        )


class TestExpandPerLayerQuantKeys:
    """expand_per_layer_quant_keys adds runtime module-tree key variants."""

    def test_adds_language_model_prefix_for_bare_key(self):
        cfg = {
            "quantization": {
                "bits": 6,
                "group_size": 64,
                "lm_head": {"bits": 8, "group_size": 64},
            }
        }

        model_loading.expand_per_layer_quant_keys(cfg)

        assert cfg["quantization"]["language_model.lm_head"] == {
            "bits": 8,
            "group_size": 64,
        }

    def test_adds_swapped_prefix_variant_for_model_language_model_key(self):
        key = "model.language_model.layers.0.linear_attn.in_proj_qkv"
        cfg = {
            "quantization": {
                "bits": 6,
                "group_size": 64,
                key: {"bits": 8, "group_size": 64},
            }
        }

        model_loading.expand_per_layer_quant_keys(cfg)

        swapped = "language_model.model.layers.0.linear_attn.in_proj_qkv"
        assert swapped in cfg["quantization"]
        assert cfg["quantization"][swapped]["bits"] == 8

    def test_adds_gate_proj_variant_for_laguna_router_overrides(self):
        """Laguna checkpoints key router quant overrides as ``mlp.gate``.

        The model's runtime module path is ``mlp.gate.proj`` (the router
        ``nn.Linear`` is ``LagunaTopKRouter.proj``).  Without the ``.proj``
        variant, ``nn.quantize`` falls back to the global bits and builds
        the router at the wrong width, causing a shape mismatch on load.
        """
        cfg = {
            "quantization": {
                "bits": 4,
                "group_size": 64,
                "model.layers.1.mlp.gate": {"bits": 8, "group_size": 64},
                "model.layers.2.mlp.gate": {"bits": 8, "group_size": 64},
            }
        }

        model_loading.expand_per_layer_quant_keys(cfg)

        assert (
            cfg["quantization"]["model.layers.1.mlp.gate.proj"]
            == {"bits": 8, "group_size": 64}
        )
        assert (
            cfg["quantization"]["model.layers.2.mlp.gate.proj"]
            == {"bits": 8, "group_size": 64}
        )
        # The original key is preserved (other code paths may still use it)
        assert "model.layers.1.mlp.gate" in cfg["quantization"]

    def test_minimax_overrides_follow_the_mlx_lm_adapter_root(self):
        gate = "language_model.model.layers.50.block_sparse_moe.gate"
        spec = {"bits": 8, "group_size": 64, "mode": "affine"}
        cfg = {
            "model_type": "minimax_m3_vl",
            "quantization": {
                "bits": 4,
                "group_size": 64,
                "mode": "affine",
                gate: spec,
            },
        }

        model_loading.expand_per_layer_quant_keys(cfg)

        assert cfg["quantization"][f"inner.{gate}"] == spec

    @pytest.mark.parametrize("config_key", ["quantization", "quantization_config"])
    @pytest.mark.parametrize(
        "prefix",
        ["model.language_model.", "language_model.model.", "model."],
    )
    def test_kv_b_proj_spec_covers_split_mla_halves(self, config_key, prefix):
        spec = {"bits": 8, "group_size": 64, "mode": "affine"}
        cfg = {config_key: {"bits": 4, prefix + "layers.3.self_attn.kv_b_proj": spec}}

        model_loading.expand_per_layer_quant_keys(cfg)

        runtime = "language_model.model.layers.3.self_attn."
        for half in ("embed_q", "unembed_out"):
            assert cfg[config_key][runtime + half] == spec

    @pytest.mark.parametrize("reverse", [False, True])
    def test_explicit_split_spec_wins_over_kv_b_proj(self, reverse):
        # Preserve config precedence; this does not requantize an incompatible
        # raw kv_b_proj tensor to an independently requested split recipe.
        base = "language_model.model.layers.3.self_attn."
        entries = [
            (base + "kv_b_proj", {"bits": 8, "group_size": 64}),
            (base + "embed_q", {"bits": 5, "group_size": 64}),
        ]
        cfg = {"quantization": dict(reversed(entries) if reverse else entries)}

        model_loading.expand_per_layer_quant_keys(cfg)

        assert cfg["quantization"][base + "embed_q"]["bits"] == 5
        assert cfg["quantization"][base + "unembed_out"]["bits"] == 8

    @pytest.mark.parametrize("config_key", ["quantization", "quantization_config"])
    @pytest.mark.parametrize(
        "prefix",
        ["model.language_model.", "language_model.model.", "model."],
    )
    def test_glm5_next_nextn_layer_spec_maps_to_mtp_paths(self, config_key, prefix):
        eh = {"bits": 5, "group_size": 64, "mode": "affine"}
        kvb = {"bits": 8, "group_size": 64, "mode": "affine"}
        cfg = {
            "model_type": "glm5_next",
            "text_config": {
                "model_type": "glm5_next_text",
                "num_hidden_layers": 45,
                "num_nextn_predict_layers": 2,
            },
            config_key: {"bits": 4, "group_size": 64},
        }
        for i in range(2):
            pre = f"{prefix}layers.{45 + i}."
            cfg[config_key].update(
                {
                    pre + "eh_proj": eh,
                    pre + "self_attn.kv_b_proj": kvb,
                    pre + "self_attn.f_a_proj": eh,
                    pre + "hc_attn_fn": eh,
                    pre + "shared_head.norm": eh,
                    pre + "shared_head.head": kvb,
                    pre + "embed_tokens": kvb,
                }
            )

        model_loading.expand_per_layer_quant_keys(cfg)

        q = cfg[config_key]
        for i in range(2):
            pre = f"language_model.mtp.{i}."
            assert q[pre + "eh_proj"] == eh
            assert q[pre + "norm"] == eh
            assert q[pre + "block.self_attn.forget_gate.f_a_proj"] == eh
            assert q[pre + "block.attn_hc.fn"] == eh
            for tail in ("kv_b_proj", "embed_q", "unembed_out"):
                assert q[pre + "block.self_attn." + tail] == kvb
            assert not any(k.startswith(pre + "block.shared_head") for k in q)
            assert not any(k.startswith(pre + "block.embed_tokens") for k in q)

    @pytest.mark.parametrize("reverse", [False, True])
    def test_nextn_explicit_split_spec_wins_and_recipes_are_stable(self, reverse):
        import copy

        pre = "model.language_model.layers.45."
        entries = [
            (pre + "self_attn.kv_b_proj", {"bits": 8, "group_size": 64}),
            (pre + "self_attn.embed_q", {"bits": 5, "group_size": 64}),
            ("language_model.mtp.0.eh_proj", {"bits": 6, "group_size": 64}),
            (pre + "eh_proj", {"bits": 5, "group_size": 64}),
        ]
        cfg = {
            "model_type": "glm5_next",
            "num_hidden_layers": 45,
            "num_nextn_predict_layers": 1,
            "quantization": dict(reversed(entries) if reverse else entries),
        }
        model_loading.expand_per_layer_quant_keys(cfg)
        q = cfg["quantization"]
        assert q["language_model.mtp.0.block.self_attn.embed_q"]["bits"] == 5
        assert q["language_model.mtp.0.block.self_attn.unembed_out"]["bits"] == 8
        assert q["language_model.mtp.0.eh_proj"]["bits"] == 6
        before = copy.deepcopy(cfg)
        model_loading.expand_per_layer_quant_keys(cfg)
        assert all(
            cfg["quantization"][key] == val
            for key, val in before["quantization"].items()
        )

    @pytest.mark.parametrize("model_type", ["deepseek_v3", "other_glm5_next_model"])
    def test_nextn_mapping_skips_other_model_types(self, model_type):
        cfg = {
            "model_type": model_type,
            "num_hidden_layers": 45,
            "num_nextn_predict_layers": 1,
            "quantization": {
                "model.language_model.layers.45.eh_proj": {"bits": 5, "group_size": 64}
            },
        }
        model_loading.expand_per_layer_quant_keys(cfg)
        assert not any(".mtp." in k for k in cfg["quantization"])

    @pytest.mark.parametrize("config_key", ["quantization", "quantization_config"])
    @pytest.mark.parametrize("reverse", [False, True])
    def test_nextn_explicit_false_alias_disables_quantization(
        self, config_key, reverse
    ):
        import mlx.nn as nn
        from mlx_vlm.utils import _quantization_for_module_path

        entries = [
            ("model.language_model.layers.45.eh_proj", {"bits": 8, "group_size": 64}),
            ("mtp.0.eh_proj", False),
        ]
        cfg = {
            "model_type": "glm5_next",
            "num_hidden_layers": 45,
            "num_nextn_predict_layers": 1,
            config_key: dict(reversed(entries) if reverse else entries),
        }
        model_loading.expand_per_layer_quant_keys(cfg)
        q = cfg[config_key]
        assert _quantization_for_module_path(q, "language_model.mtp.0.eh_proj") == {}
        model = nn.Module()
        model.language_model = nn.Module()
        model.language_model.mtp = [nn.Module()]
        model.language_model.mtp[0].eh_proj = nn.Linear(128, 128, bias=False)
        nn.quantize(
            model,
            group_size=64,
            bits=4,
            class_predicate=lambda path, module: (
                _quantization_for_module_path(q, path)
                if hasattr(module, "to_quantized")
                else False
            ),
        )
        assert isinstance(model.language_model.mtp[0].eh_proj, nn.Linear)
        assert not isinstance(model.language_model.mtp[0].eh_proj, nn.QuantizedLinear)

    @pytest.mark.parametrize("config_key", ["quantization", "quantization_config"])
    def test_nextn_false_source_recipe_follows_runtime_paths(self, config_key):
        cfg = {
            "model_type": "glm5_next",
            "num_hidden_layers": 45,
            "num_nextn_predict_layers": 1,
            config_key: {"model.language_model.layers.45.self_attn.kv_b_proj": False},
        }
        model_loading.expand_per_layer_quant_keys(cfg)
        for half in ("kv_b_proj", "embed_q", "unembed_out"):
            assert (
                cfg[config_key]["language_model.mtp.0.block.self_attn." + half] is False
            )


def test_mlx_lm_load_config_drops_minimax_expert_global_scale_flags(monkeypatch):
    # Cluster ranks load MiniMax M3.1 NVFP4 experts through mlx-lm.
    switch = "language_model.model.layers.3.block_sparse_moe.switch_mlp.gate_proj"
    monkeypatch.setattr(
        mlx_lm_utils,
        "load_config",
        lambda _model_path: {
            "model_type": "minimax_m3_vl",
            "text_config": {"n_shared_experts": 1},
            "quantization": {
                "bits": 4,
                "group_size": 64,
                "mode": "affine",
                switch: {
                    "bits": 4,
                    "group_size": 16,
                    "mode": "nvfp4",
                    "global_scale": True,
                },
            },
        },
    )
    monkeypatch.setattr(model_loading, "_MLX_LM_LOAD_CONFIG_PATCHED", False)

    model_loading._patch_mlx_lm_load_config()
    config = mlx_lm_utils.load_config("unused")

    spec = {"bits": 4, "group_size": 16, "mode": "nvfp4"}
    assert config["quantization"][switch] == spec
    assert config["quantization"][f"inner.{switch}"] == spec
    assert config["text_config"]["routed_expert_scales"] is True
    assert config["text_config"]["pack_shared_expert"] is False


class TestMaterializeLazyState:
    def test_evaluates_arrays_in_bounded_chunks(self, monkeypatch):
        import mlx.core as mx
        import mlx.nn as nn

        class _Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.tensor_list = [mx.array(i) * 2 for i in range(17)]

        chunk_sizes = []
        monkeypatch.setattr(
            model_loading.mx,
            "eval",
            lambda arrays: chunk_sizes.append(len(arrays)),
        )

        model_loading.materialize_lazy_state(_Model())

        assert chunk_sizes == [8, 8, 1]

    def test_covers_arrays_in_plain_helper_objects(self):
        """Lazy arrays hidden in non-Module helpers must be materialized.

        Mirrors mlx-vlm's PixtralRotaryEmbedding: a plain class attribute on
        a module holding a lazy array built on the loader thread. Without
        the plain-object scan, evaluating that array from another thread
        raises "There is no Stream(gpu, N) in current thread" (issue #2263
        follow-up; same class as #1304).
        """
        import threading

        import mlx.core as mx
        import mlx.nn as nn

        from omlx.utils.model_loading import materialize_lazy_state

        class _PlainRotary:
            def __init__(self):
                freqs = 1.0 / (10000.0 ** (mx.arange(0, 8, 2) / 8.0))
                self.inv_freq = mx.concatenate([freqs, freqs], axis=-1)

        class _Vision(nn.Module):
            def __init__(self):
                super().__init__()
                self.rotary = _PlainRotary()
                self.rotary_list = [_PlainRotary()]
                self._hidden = mx.arange(4) * 2.0

        errors = []

        def _build_and_materialize(box):
            model = _Vision()
            materialize_lazy_state(model)
            box.append(model)

        def _eval_elsewhere(model):
            try:
                mx.eval(model.rotary.inv_freq)
                mx.eval(model.rotary_list[0].inv_freq)
                mx.eval(model._hidden)
            except RuntimeError as exc:
                errors.append(exc)

        box: list = []
        t0 = threading.Thread(target=_build_and_materialize, args=(box,))
        t0.start()
        t0.join()

        t1 = threading.Thread(target=_eval_elsewhere, args=(box[0],))
        t1.start()
        t1.join()

        assert not errors, f"cross-thread eval failed: {errors}"


class TestMoondreamCompatibility:
    @pytest.fixture
    def moondream(self, tmp_path, monkeypatch):
        from mlx_vlm.models.moondream2 import Model, ModelConfig
        from mlx_vlm.models.moondream2.processing_moondream2 import Moondream2Processor

        monkeypatch.setattr(Model, "sanitize", Model.sanitize)
        monkeypatch.setattr(
            Moondream2Processor,
            "from_pretrained",
            Moondream2Processor.__dict__["from_pretrained"],
        )
        _write_config(tmp_path, '{"model_type": "moondream2"}')
        return Model, ModelConfig, Moondream2Processor

    @pytest.mark.parametrize("layout", ["legacy", "current", "converted"])
    def test_checkpoint_layout_loads_strictly(self, tmp_path, moondream, layout):
        from mlx.utils import tree_flatten

        model_cls, config_cls, _ = moondream
        maybe_apply_pre_load_patches(str(tmp_path), for_vlm=True)
        model = model_cls(
            config_cls.from_dict(
                {
                    "text_config": {
                        "num_hidden_layers": 1,
                        "hidden_size": 32,
                        "intermediate_size": 64,
                        "num_attention_heads": 2,
                        "num_key_value_heads": 2,
                        "vocab_size": 64,
                    },
                    "vision_config": {
                        "num_hidden_layers": 1,
                        "hidden_size": 32,
                        "intermediate_size": 64,
                        "num_attention_heads": 2,
                        "proj_inner_dim": 64,
                        "proj_out_dim": 32,
                    },
                }
            )
        )
        weights = dict(tree_flatten(model.parameters()))
        legacy = {
            "text.model.embed_tokens.weight": "text_model.transformer.embd.wte.weight",
            "text.model.layers.0.attn.qkv.weight": "text_model.transformer.h.0.mixer.Wqkv.weight",
            "text.model.layers.0.attn.proj.weight": "text_model.transformer.h.0.mixer.out_proj.weight",
            "text.model.post_ln.weight": "text_model.lm_head.ln.weight",
            "text.lm_head.weight": "text_model.lm_head.linear.weight",
            "vision.encoder.patch_emb.weight": "vision_encoder.encoder.model.visual.patch_embed.linear.weight",
            "vision.encoder.pos_emb": "vision_encoder.encoder.model.visual.pos_embed",
            "vision.encoder.blocks.0.ln1.weight": "vision_encoder.encoder.model.visual.blocks.0.norm1.weight",
            "vision.encoder.blocks.0.ln2.weight": "vision_encoder.encoder.model.visual.blocks.0.norm2.weight",
            "vision.encoder.post_ln.weight": "vision_encoder.encoder.model.visual.norm.weight",
            "vision.proj_mlp.fc1.weight": "vision_encoder.projection.mlp.fc1.weight",
        }
        current = {
            "text.model.embed_tokens.weight": "model.text.wte",
            "text.model.layers.0.attn.qkv.weight": "model.text.blocks.0.attn.qkv.weight",
            "text.model.post_ln.weight": "model.text.post_ln.weight",
            "text.lm_head.weight": "model.text.lm_head.weight",
            "vision.encoder.patch_emb.weight": "model.vision.patch_emb.weight",
            "vision.proj_mlp.fc1.weight": "model.vision.proj_mlp.fc1.weight",
        }
        mapping = {"legacy": legacy, "current": current, "converted": {}}[layout]
        for target, source in mapping.items():
            weights[source] = weights.pop(target)
        if layout != "converted":
            prefix = "region_model" if layout == "legacy" else "model.region"
            weights[f"{prefix}.unused.weight"] = next(iter(weights.values()))
        model.load_weights(list(model.sanitize(weights).items()), strict=True)

    @staticmethod
    def _tokenizer(starmie=True):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from transformers import PreTrainedTokenizerFast

        vocab = (
            {
                "<|endoftext|>": 0,
                "<unk>": 1,
                "hello": 2,
                "<|md_reserved_2|>": 3,
                "<|md_reserved_3|>": 4,
            }
            if starmie
            else {"<unk>": 0, "hello": 1, "<|endoftext|>": 2}
        )
        return PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="<unk>")),
            eos_token="<|endoftext|>",
        )

    @pytest.mark.parametrize("model_type", ["moondream1", "moondream2"])
    def test_local_starmie_loads_offline(
        self, tmp_path, monkeypatch, moondream, model_type
    ):
        from mlx_vlm.utils import load_processor
        from transformers import AutoTokenizer

        self._tokenizer().save_pretrained(tmp_path)
        _write_config(tmp_path, '{"model_type": "' + model_type + '"}')
        original = AutoTokenizer.from_pretrained

        def local_only(path, **kwargs):
            assert str(path) == str(tmp_path)
            assert kwargs["local_files_only"] is True
            assert kwargs["trust_remote_code"] is False
            return original(path, **kwargs)

        monkeypatch.setattr(AutoTokenizer, "from_pretrained", local_only)
        maybe_apply_pre_load_patches(str(tmp_path), for_vlm=True)
        processor = load_processor(
            tmp_path,
            add_detokenizer=False,
            local_files_only=True,
            trust_remote_code=False,
        )
        assert processor.tokenizer.encode("hello", add_special_tokens=False) == [2]

    def test_legacy_phi_checkpoint_uses_bundled_tokenizer_and_prompt(
        self, tmp_path, monkeypatch, moondream
    ):
        from mlx_vlm.utils import load_processor
        from PIL import Image
        from transformers import AutoTokenizer

        self._tokenizer(starmie=False).save_pretrained(tmp_path)
        _write_config(
            tmp_path,
            '{"model_type": "moondream1", "architectures": ["Moondream"],'
            ' "text_config": {"model_type": "phi"}}',
        )
        original = AutoTokenizer.from_pretrained
        sources = []

        def record(path, **kwargs):
            sources.append(str(path))
            return original(path, **kwargs)

        monkeypatch.setattr(AutoTokenizer, "from_pretrained", record)
        maybe_apply_pre_load_patches(str(tmp_path), for_vlm=True)
        processor = load_processor(tmp_path, add_detokenizer=False)
        assert sources == [str(tmp_path)]
        bos = processor.tokenizer.bos_token_id
        question = processor.tokenizer.encode(
            "\n\nQuestion: hello\n\nAnswer:", add_special_tokens=False
        )
        with_image = processor(text="hello", images=[Image.new("RGB", (64, 64))])
        assert with_image["input_ids"][0].tolist() == [bos] + [0] * 729 + question
        assert with_image["pixel_values"].shape[0] == with_image["num_crops"][0]
        assert processor(text="hello")["input_ids"].tolist() == [[bos, 1]]

    @pytest.mark.parametrize("stale_local", [False, True])
    def test_external_starmie_preserves_load_options(
        self, tmp_path, monkeypatch, moondream, stale_local
    ):
        from transformers import AutoTokenizer

        if stale_local:
            self._tokenizer(starmie=False).save_pretrained(tmp_path)
        loader = MagicMock(return_value=self._tokenizer())
        monkeypatch.setattr(AutoTokenizer, "from_pretrained", loader)
        maybe_apply_pre_load_patches(str(tmp_path), for_vlm=True)
        processor = moondream[2].from_pretrained(
            tmp_path,
            local_files_only=True,
            trust_remote_code=False,
            cache_dir="/tmp/tokenizer-cache",
            token="test-token",
            revision="model-revision",
            eos_token_ids=[0],
        )
        loader.assert_called_once_with(
            "moondream/starmie-v1",
            local_files_only=True,
            trust_remote_code=False,
            cache_dir="/tmp/tokenizer-cache",
            token="test-token",
        )
        assert processor.tokenizer.convert_tokens_to_ids("<|md_reserved_2|>") == 3


def test_dflash_draft_for_expands_a_home_relative_path(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    settings = types.SimpleNamespace(dflash_enabled=True, dflash_draft_model="~/d")
    assert dflash_draft_for(settings, None) == str(tmp_path / "d")
    settings.dflash_draft_model = "z-lab/d"
    assert dflash_draft_for(settings, None) == "z-lab/d"


def _build_prism_hadamard_checkpoint(
    root: Path,
    *,
    block: int = 512,
    ternary: bool = False,
) -> None:
    rng = np.random.default_rng(7)
    scale = block // 512
    text_cfg = {
        "model_type": "qwen3_5_text",
        "vocab_size": 512 * scale,
        "hidden_size": 512 * scale,
        "intermediate_size": 1024 * scale,
        "num_hidden_layers": 2,
        "num_attention_heads": 4 * scale,
        "num_key_value_heads": 2 * scale,
        "head_dim": 128,
        "full_attention_interval": 2,
        "layer_types": ["linear_attention", "full_attention"],
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 64,
        "linear_num_key_heads": 4 * scale,
        "linear_num_value_heads": 8 * scale,
        "linear_value_head_dim": 64,
        "rms_norm_eps": 1e-6,
        "attn_output_gate": True,
        "output_gate_type": "swish",
        "partial_rotary_factor": 0.25,
        "rope_parameters": {
            "mrope_interleaved": True,
            "mrope_section": [6, 5, 5],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000,
            "rope_type": "default",
        },
        "tie_word_embeddings": False,
        "max_position_embeddings": 8192,
        "mtp_num_hidden_layers": 0,
        "dtype": "bfloat16",
    }
    vision_cfg = {
        "model_type": "qwen3_5_vision",
        "depth": 1,
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_heads": 4,
        "in_channels": 3,
        "patch_size": 14,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
        "out_hidden_size": 512 * scale,
    }
    base_cfg = {
        "schema_version": 2,
        "model_type": prism_hadamard_verify.PRISM_HADAMARD_MODEL_TYPE,
        "base_model_type": "qwen3_5",
        "tensor_namespace": "mlx-vlm-qwen3_5",
        "gdn_activation_layout": "grouped",
        "quantization": {"bits": 2, "group_size": 128, "mode": "affine"},
        "text_config": text_cfg,
        "vision_config": vision_cfg,
        "modules": [
            {"path": "lm_head", "block": block, "embedding": False, "dtype": "float16"},
            {
                "path": "model.embed_tokens",
                "block": block,
                "embedding": True,
                "dtype": "float16",
            },
        ],
    }

    def _make_cfg(cfg_dict):
        copied = copy.deepcopy(cfg_dict)
        copied["text_config"] = Qwen35TextConfig.from_dict(copied["text_config"])
        copied["vision_config"] = Qwen35VisionConfig.from_dict(copied["vision_config"])
        return PrismModelConfig.from_dict(copied)

    probe = PrismModel(_make_cfg(base_cfg))
    modules = []
    for name, mod in probe.language_model.named_modules():
        if name.endswith(("in_proj_a", "in_proj_b")):
            continue
        if name in ("lm_head", "model.embed_tokens"):
            modules.append(
                {
                    "path": name,
                    "block": block,
                    "embedding": name == "model.embed_tokens",
                    "dtype": "float16",
                }
            )
        elif isinstance(mod, nn.Linear) and mod.weight.shape[1] % block == 0:
            modules.append(
                {"path": name, "block": block, "embedding": False, "dtype": "float16"}
            )
    base_cfg["modules"] = modules
    (root / "config.json").write_text(json.dumps(base_cfg))

    fresh = PrismModel(_make_cfg(base_cfg))
    mx.eval(fresh.parameters())
    signs_by_width: dict[int, np.ndarray] = {}
    tensors = {}
    for key, arr in tree_flatten(fresh.parameters()):
        np_arr = np.array(arr)
        if np_arr.dtype == np.uint32:
            tensors[key] = rng.integers(0, 2**32, size=np_arr.shape, dtype=np.uint32)
        elif key.endswith(".signs"):
            width = int(np_arr.shape[0])
            if width not in signs_by_width:
                signs_by_width[width] = rng.choice(
                    np.array([-1.0, 1.0], dtype=np.float32), size=(width,)
                )
            tensors[key] = signs_by_width[width]
        elif key.endswith((".scales", ".biases")):
            tensors[key] = (rng.standard_normal(np_arr.shape) * 0.05).astype(np.float16)
        elif key.startswith("language_model.") and (
            np_arr.ndim == 1 or key.endswith(("conv1d.weight", "in_proj_a.weight", "in_proj_b.weight"))
        ):
            val = 1.15 if np_arr.ndim == 1 else rng.standard_normal(np_arr.shape) * 0.02
            tensors[key] = np.broadcast_to(np.asarray(val, dtype=np.float32), np_arr.shape).copy()
        else:
            tensors[key] = (rng.standard_normal(np_arr.shape) * 0.02).astype(np.float16)
    if ternary:
        for key in list(tensors):
            if key.endswith(".scales"):
                tensors[f"{key[:-7]}.biases"] = -tensors[key]
    save_file(tensors, str(root / "model.safetensors"), metadata={"format": "mlx"})


@pytest.mark.skipif(not HAS_PRISM_HADAMARD, reason="requires prism_hadamard_qwen35")
@pytest.mark.parametrize("block", [512, 1024, 2048, 4096])
@pytest.mark.parametrize("inverse", [False, True])
def test_signed_fwht_matches_reference_transform(block, inverse):
    rng = np.random.default_rng(block + int(inverse))
    width = block * 2 if block < 4096 else 4096
    x = mx.array(rng.standard_normal((2, 3, width)).astype(np.float16) * 0.5)
    signs = mx.array(
        rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(width,))
    )
    got = prism_hadamard_verify.signed_fwht(x, signs, block, inverse=inverse)
    expected = ref_hadamard_transform(x, block, signs, inverse=inverse)
    mx.eval(got, expected)
    assert got.dtype == mx.float16
    assert float(mx.max(mx.abs(got - expected)).item()) <= 1e-3

    with pytest.raises(ValueError, match="signed_fwht expects signs"):
        prism_hadamard_verify.signed_fwht(x, signs[: block // 2], block)


@pytest.mark.skipif(not HAS_PRISM_HADAMARD, reason="requires prism_hadamard_qwen35")
def test_prism_hadamard_verify_recasts_trunk_memoizes_siblings_and_routes_verify(
    tmp_path, monkeypatch
):
    _build_prism_hadamard_checkpoint(tmp_path)
    if "load_weights" in PrismModel.__dict__:
        monkeypatch.delattr(PrismModel, "load_weights")
    monkeypatch.setattr(
        PrismModel, "_omlx_prism_load_weights_patched", False, raising=False
    )

    stock = mlx_vlm_utils.load_model(tmp_path, lazy=False)
    tokens = mx.array([[1, 2, 3]], dtype=mx.int32)
    stock_cache = stock.language_model.make_cache()
    stock_logits = stock.language_model(
        tokens, cache=stock_cache, speculative_verify=True
    ).logits
    mx.eval(stock_logits, stock_cache[1].keys)
    assert stock_logits.dtype == mx.float32

    maybe_apply_pre_load_patches(str(tmp_path), for_vlm=True)
    patched = mlx_vlm_utils.load_model(tmp_path, lazy=False)
    gdn = patched.language_model.model.layers[0].linear_attn
    attn = patched.language_model.model.layers[1].self_attn
    assert patched.language_model.model.layers[0].input_layernorm.weight.dtype == mx.float16
    assert gdn.conv1d.weight.dtype == mx.float16
    assert gdn.in_proj_a.weight.dtype == mx.float16
    assert gdn.dt_bias.dtype == mx.float16
    assert gdn.A_log.dtype == mx.float32
    assert attn.rotary_emb._inv_freq.dtype == mx.float32
    assert gdn.in_proj_qkv.signs.dtype == mx.float32
    assert gdn.in_proj_qkv._hadamard_key == gdn.in_proj_z._hadamard_key
    assert attn.q_proj._hadamard_key == attn.k_proj._hadamard_key == attn.v_proj._hadamard_key
    rev = numerics_revision_for_model(patched)
    assert rev is not None and "fp16-recast" in rev

    packed_linears = [
        mod
        for _, mod in patched.language_model.named_modules()
        if isinstance(mod, prism_hadamard_verify._FastHadamardLinear)
        and not isinstance(mod, prism_hadamard_verify._FastHadamardEmbedding)
    ]
    assert len(packed_linears) == 14

    fwd_rotations = 0
    orig_fwht = prism_hadamard_verify.signed_fwht

    def count_fwht(x, signs, block, *, inverse=False):
        nonlocal fwd_rotations
        if not inverse:
            fwd_rotations += 1
        return orig_fwht(x, signs, block, inverse=inverse)

    monkeypatch.setattr(prism_hadamard_verify, "signed_fwht", count_fwht)
    oqh_modules._MEMO.entries.clear()

    plain_cache = patched.language_model.make_cache()
    plain_out = patched.language_model(tokens, cache=plain_cache).logits
    mx.eval(plain_out)
    assert plain_out.dtype == mx.float16
    assert fwd_rotations == 9
    del plain_out, plain_cache
    gc.collect()
    assert oqh_modules._MEMO.entries == []

    assert patched._omlx_prism_hadamard_installed is True
    assert patched.language_model._omlx_prism_hadamard_installed is True
    assert not hasattr(patched.language_model.lm_head, "quantized_rows")

    armed_during_verify: list[bool] = []
    orig_linears = prism_hadamard_verify._verifier_mod.Qwen3_5BatchInvariantForward._linears

    def spy_linears(self, linears, x):
        armed_during_verify.append(qwen35_verify_qmm._is_armed())
        return orig_linears(self, linears, x)

    monkeypatch.setattr(
        prism_hadamard_verify._verifier_mod.Qwen3_5BatchInvariantForward,
        "_linears",
        spy_linears,
    )
    fwd_rotations = 0
    patched_cache = patched.language_model.make_cache()
    out = patched.language_model(
        tokens, cache=patched_cache, speculative_verify=True
    ).logits
    mx.eval(out, patched_cache[1].keys)

    assert armed_during_verify and all(armed_during_verify)
    assert not qwen35_verify_qmm._is_armed()
    assert out.dtype == mx.float16
    assert patched_cache[1].keys.dtype == mx.float16
    assert fwd_rotations == 9
    assert bool(
        mx.array_equal(
            mx.argmax(out, axis=-1), mx.argmax(stock_logits, axis=-1)
        ).item()
    )
    del out, patched_cache
    gc.collect()
    assert oqh_modules._MEMO.entries == []

    seen_base_calls: list[int] = []
    base_load_weights = nn.Module.load_weights

    def wrapped_base_load_weights(self, file_or_weights, strict: bool = True):
        seen_base_calls.append(len(file_or_weights))
        return base_load_weights(self, file_or_weights, strict=strict)

    monkeypatch.setattr(nn.Module, "load_weights", wrapped_base_load_weights)
    flipped = -gdn.in_proj_z.signs
    patched.load_weights(
        [("language_model.model.layers.0.linear_attn.in_proj_z.signs", flipped)],
        strict=False,
    )
    assert seen_base_calls == [1]
    assert gdn.in_proj_qkv._hadamard_key is None
    assert gdn.in_proj_z._hadamard_key is None

    old_affine = gdn.in_proj_qkv._affine()
    shifted_biases = gdn.in_proj_qkv.biases + mx.array(0.25, dtype=mx.float16)
    patched.load_weights(
        [("language_model.model.layers.0.linear_attn.in_proj_qkv.biases", shifted_biases)],
        strict=False,
    )
    new_affine = gdn.in_proj_qkv._affine()
    assert new_affine is not old_affine
    assert new_affine["biases"] is shifted_biases


@pytest.mark.skipif(not HAS_PRISM_HADAMARD, reason="requires prism_hadamard_qwen35")
def test_prism_hadamard_1024_ternary_marks_affines_and_binds_seams(
    tmp_path, monkeypatch
):
    _build_prism_hadamard_checkpoint(tmp_path, block=1024, ternary=True)
    maybe_apply_pre_load_patches(str(tmp_path), for_vlm=True)
    patched = mlx_vlm_utils.load_model(tmp_path, lazy=False)
    layers = patched.language_model.model.layers

    assert q2_verify_qmv.is_ternary_linear(patched.language_model.lm_head._affine())
    assert q2_verify_qmv.is_ternary_linear(layers[0].linear_attn.in_proj_qkv._affine())
    assert layers[0].input_layernorm._omlx_seam_norm.write_normed is True
    assert layers[0].post_attention_layernorm._omlx_seam_norm.write_normed is False
    assert layers[1].input_layernorm._omlx_seam_norm.write_normed is False
    assert layers[1].post_attention_layernorm._omlx_seam_norm.write_normed is False
    assert getattr(patched.language_model.model.norm, "_omlx_seam_norm", None) is None

    fwd_rotations = 0
    orig_fwht = prism_hadamard_verify.signed_fwht

    def count_fwht(x, signs, block, *, inverse=False):
        nonlocal fwd_rotations
        if not inverse:
            fwd_rotations += 1
        return orig_fwht(x, signs, block, inverse=inverse)

    monkeypatch.setattr(prism_hadamard_verify, "signed_fwht", count_fwht)
    oqh_modules._MEMO.entries.clear()
    tokens = mx.array([[1, 2, 3]], dtype=mx.int32)
    cache = patched.language_model.make_cache()
    verify_out = patched.language_model(
        tokens, cache=cache, speculative_verify=True, return_hidden=True
    )
    mx.eval(verify_out.logits, verify_out.hidden_states[-1])
    expected_rotations = (
        5 if (mx.metal.is_available() and mx.default_device() == mx.gpu) else 9
    )
    assert fwd_rotations == expected_rotations
    assert float(mx.max(mx.abs(verify_out.hidden_states[-1])).item()) > 0.0
    del verify_out, cache
    gc.collect()
    assert oqh_modules._MEMO.entries == []

    elided = mx.broadcast_to(
        prism_hadamard_verify._zero_scalar(mx.float16), (1, 2, 1024)
    )
    prism_hadamard_verify._mark_elided(elided)
    with pytest.raises(RuntimeError, match="elided Hadamard seam norm"):
        layers[0].mlp.gate_proj.rotated_input(elided)
    del elided
    gc.collect()
    assert prism_hadamard_verify._ELIDED_TOKENS == {}

    orig_down = layers[0].mlp.down_proj
    layers[0].mlp.down_proj = None
    try:
        dummy_in = mx.ones((1, 2, 1024), dtype=mx.float16)
        assert (
            layers[0].post_attention_layernorm._omlx_seam_norm(dummy_in, dummy_in)
            is None
        )
    finally:
        layers[0].mlp.down_proj = orig_down

    direct_flipped = -layers[1].self_attn.k_proj.signs
    patched.language_model.load_weights(
        [("model.layers.1.self_attn.k_proj.signs", direct_flipped)],
        strict=False,
    )
    assert layers[1].self_attn.k_proj._hadamard_key is None
    assert (
        layers[1].input_layernorm._omlx_seam_norm(
            mx.ones((1, 2, 1024), dtype=mx.float16), None
        )
        is None
    )

    shifted = layers[0].linear_attn.in_proj_qkv.biases + mx.array(0.5, dtype=mx.float16)
    patched.load_weights(
        [("language_model.model.layers.0.linear_attn.in_proj_qkv.biases", shifted)],
        strict=False,
    )
    assert not q2_verify_qmv.is_ternary_linear(
        layers[0].linear_attn.in_proj_qkv._affine()
    )
    assert layers[1].input_layernorm._omlx_seam_norm is None

    w1024 = mx.ones((1024,), dtype=mx.float16)
    eps_f32 = mx.array([1e-6], dtype=mx.float32)
    with pytest.raises(ValueError, match="norm_rotate"):
        prism_hadamard_verify.norm_rotate(
            mx.array(1.0, dtype=mx.float16), None, w1024, None, eps_f32, write_normed=False
        )
    with pytest.raises(ValueError, match="norm_rotate"):
        prism_hadamard_verify.norm_rotate(
            mx.zeros((0, 1024), dtype=mx.float16), None, w1024, None, eps_f32, write_normed=False
        )
    with pytest.raises(ValueError, match="norm_rotate"):
        prism_hadamard_verify.norm_rotate(
            mx.ones((1, 1024), dtype=mx.float16),
            None,
            w1024,
            None,
            mx.array([1e-6], dtype=mx.float16),
            write_normed=False,
        )


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("has_add", [False, True])
@pytest.mark.parametrize("write_normed", [False, True])
def test_norm_rotate_matches_reference(dtype, has_add, write_normed):
    mx.random.seed(101 + int(has_add) * 2 + int(write_normed))
    width = 2048
    a = (mx.random.normal((1, 3, width)) * 0.6).astype(dtype)
    b = (mx.random.normal((1, 3, width)) * 0.6).astype(dtype) if has_add else None
    w = (mx.ones((width,)) * 1.15).astype(dtype)
    signs = mx.where(mx.random.uniform(shape=(width,)) > 0.5, 1.0, -1.0).astype(
        mx.float32
    )
    eps = 1e-6
    w_eff = w if write_normed else (w.astype(mx.float32) * signs).astype(dtype)
    signs_t = signs.astype(dtype) if write_normed else None
    s_out, n_out, rot_out = prism_hadamard_verify.norm_rotate(
        a,
        b,
        w_eff,
        signs_t,
        mx.array([eps], dtype=mx.float32),
        write_normed=write_normed,
    )
    ref_sum = (a + b) if b is not None else a
    ref_norm = mx.fast.rms_norm(ref_sum, w, eps)
    ref_rot = prism_hadamard_verify.signed_fwht(ref_norm, signs, 1024)
    mx.eval(s_out, rot_out, ref_sum, ref_norm, ref_rot)
    assert bool(mx.array_equal(s_out, ref_sum).item())
    if write_normed:
        assert n_out is not None
        mx.eval(n_out)
        n_tol = 2e-3 if dtype == mx.float16 else 3.2e-2
        assert float(mx.max(mx.abs(n_out.astype(mx.float32) - ref_norm.astype(mx.float32))).item()) <= n_tol
    else:
        assert n_out is None
    tol = 2e-3 if dtype == mx.float16 else 1.6e-2
    assert float(mx.max(mx.abs(rot_out.astype(mx.float32) - ref_rot.astype(mx.float32))).item()) <= tol

