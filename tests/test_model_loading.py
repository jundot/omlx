# SPDX-License-Identifier: Apache-2.0
"""Tests for omlx.utils.model_loading.maybe_load_custom_quantization."""

import contextlib
import hashlib
import json
import logging
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import mlx.core as mx
import mlx.nn as nn
import mlx_audio.stt.utils as mlx_stt_utils
import mlx_lm.utils as mlx_lm_utils
import mlx_vlm.utils as mlx_vlm_utils
import pytest
from jinja2.exceptions import SecurityError
from mlx.utils import tree_flatten
from mlx_audio.sts.models.lfm_audio import LFM2AudioModel, LFM2AudioProcessor
from mlx_audio.stt.models.qwen3_asr.qwen3_asr import Qwen3ASRModel
from mlx_vlm.models.base import install_auto_processor_patch
from mlx_vlm.models.llava.processing_llava import LlavaProcessor
from mlx_vlm.models.phi3_v.processing_phi3_v import Phi3VProcessor
from mlx_vlm.models.qwen3_5 import qwen3_5
from mlx_vlm.prompt_utils import get_message_json
from PIL import Image
from tokenizers import Tokenizer, models
from tokenizers.pre_tokenizers import Whitespace
from transformers import AutoProcessor, AutoTokenizer, PreTrainedTokenizerFast
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from transformers.models.llava.image_processing_pil_llava import LlavaImageProcessorPil

from omlx.engine.decision import DecisionEngine
from omlx.engine.embedding import EmbeddingEngine
from omlx.engine.vlm import VLMBatchedEngine
from omlx.engine_pool import EnginePool
from omlx.exceptions import ModelUnavailableError
from omlx.model_settings import ModelSettings, ModelSettingsManager
from omlx.models.clef import ClefModel
from omlx.models.embedding import MLXEmbeddingModel
from omlx.models.vlm import VLMModelAdapter
from omlx.patches.trusted_remote_code import TRUSTED_REMOTE_CODE, remote_code_trust
from omlx.utils import model_loading
from omlx.utils.model_loading import (
    dflash_draft_for,
    ensure_model_code_trusted,
    maybe_apply_pre_load_patches,
    maybe_load_custom_quantization,
    preflight_text_remote_code,
)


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


def _write_custom_tokenizer(tmp_path, model_type: str = "") -> Path:
    marker = tmp_path / "executed"
    _write_config(tmp_path, json.dumps({"model_type": model_type}))
    (tmp_path / "tokenizer_config.json").write_text(
        '{"auto_map": {"AutoTokenizer": [null, "tokenization_test.T"]}}'
    )
    (tmp_path / "tokenization_test.py").write_text(
        "from pathlib import Path\n"
        "from transformers import PreTrainedTokenizerFast\n"
        f"Path({str(marker)!r}).write_text('executed')\n"
        "class T(PreTrainedTokenizerFast):\n"
        "    pass\n"
    )
    Tokenizer(models.WordLevel({"<unk>": 0}, unk_token="<unk>")).save(
        str(tmp_path / "tokenizer.json")
    )
    return marker


class TestRemoteCodePreflight:
    def test_untrusted_load_refuses_every_dynamic_class(self, tmp_path):
        marker = _write_custom_tokenizer(tmp_path)
        with remote_code_trust(False), pytest.raises(ValueError, match="not pinned"):
            get_class_from_dynamic_module("tokenization_test.T", tmp_path)
        assert not marker.exists()
        with remote_code_trust(True):
            get_class_from_dynamic_module("tokenization_test.T", tmp_path)
        assert marker.exists()

    @pytest.mark.parametrize("trusted", [False, True])
    @pytest.mark.parametrize(
        ("engine_class", "loader"),
        [
            (VLMBatchedEngine, mlx_vlm_utils),
            (EmbeddingEngine, MLXEmbeddingModel),
            (DecisionEngine, ClefModel),
        ],
    )
    async def test_engine_start_overrides_a_dependency_that_trusts_the_model(
        self, tmp_path, monkeypatch, engine_class, loader, trusted
    ):
        class TokenizerLoadedError(Exception):
            pass

        def load(*args, **kwargs):
            AutoTokenizer.from_pretrained(tmp_path, trust_remote_code=True)
            raise TokenizerLoadedError

        marker = _write_custom_tokenizer(tmp_path)
        (tmp_path / "joint_head.safetensors").touch()
        (tmp_path / "joint_head_config.json").touch()
        monkeypatch.setattr(loader, "load", load)
        engine = engine_class(str(tmp_path), trust_remote_code=trusted)
        with pytest.raises(TokenizerLoadedError if trusted else ValueError):
            await engine.start()
        assert marker.exists() is trusted

    @pytest.mark.parametrize("trusted", [False, True])
    @pytest.mark.parametrize("model_type", ["qwen3_asr", "lfm2_audio"])
    async def test_audio_tokenizer_loads_with_the_model_setting(
        self, tmp_path, monkeypatch, model_type, trusted
    ):
        processor = object.__new__(LFM2AudioProcessor)
        processor._tokenizer, processor.model_path = None, tmp_path
        monkeypatch.setattr(LFM2AudioModel, "from_pretrained", MagicMock())
        monkeypatch.setattr(
            LFM2AudioProcessor, "from_pretrained", lambda path: processor
        )
        monkeypatch.setattr(
            mlx_stt_utils,
            "load_model",
            lambda path: Qwen3ASRModel.post_load_hook(MagicMock(), Path(path)),
        )
        marker = _write_custom_tokenizer(tmp_path, model_type)
        (tmp_path / "model.safetensors").write_bytes(b"0")
        pool = EnginePool()
        pool._settings_manager = ModelSettingsManager(tmp_path / "settings")
        pool._settings_manager.set_settings(
            tmp_path.name, ModelSettings(trust_remote_code=trusted)
        )
        pool.discover_models(str(tmp_path))
        with contextlib.suppress(ModelUnavailableError):
            await pool.get_engine(tmp_path.name)
        await pool.shutdown()
        assert marker.exists() is trusted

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

    @pytest.mark.parametrize("model_type", ["phi3_v", "Phi3_V", "phi3-v", "phi3v"])
    def test_vlm_chat_template_cannot_run_code(self, tmp_path, monkeypatch, model_type):
        monkeypatch.setattr(
            Phi3VProcessor, "apply_chat_template", Phi3VProcessor.apply_chat_template
        )
        maybe_apply_pre_load_patches(
            _write_config(tmp_path, json.dumps({"model_type": model_type})),
            for_vlm=True,
        )
        processor = object.__new__(Phi3VProcessor)
        messages = [{"role": "user", "content": "hi"}]
        escape = "{{ cycler.__init__.__globals__.os.popen('touch %s') }}"
        with pytest.raises(SecurityError):
            processor.apply_chat_template(
                messages, chat_template=escape % (tmp_path / "ran")
            )
        assert not (tmp_path / "ran").exists()
        content = "{{ messages[0].content }}"
        assert processor.apply_chat_template(messages, chat_template=content) == "hi"

    @pytest.mark.asyncio
    async def test_failed_pre_load_patch_keeps_vlm_chat_template_sandbox(
        self, tmp_path, monkeypatch
    ):
        class LoadReachedError(Exception):
            pass

        monkeypatch.setattr(
            Phi3VProcessor, "apply_chat_template", Phi3VProcessor.apply_chat_template
        )
        load = MagicMock(side_effect=LoadReachedError)
        monkeypatch.setattr(mlx_vlm_utils, "load", load)
        config = {"model_type": "phi3_v", "num_nextn_predict_layers": [1]}
        engine = VLMBatchedEngine(_write_config(tmp_path, json.dumps(config)))
        with pytest.raises(LoadReachedError):
            await engine.start()
        processor = object.__new__(Phi3VProcessor)
        with pytest.raises(SecurityError):
            processor.apply_chat_template(
                [], chat_template="{{ cycler.__init__.__globals__ }}"
            )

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

    def test_pinned_tokenizer_code_loads_without_trust(self, tmp_path, monkeypatch):
        code = (
            b"from transformers import PreTrainedTokenizerFast\n"
            b"class T(PreTrainedTokenizerFast):\n"
            b"    def grammar(self):\n"
            b"        import omlx_absent_module\n"
        )
        (tmp_path / "tokenization_x.py").write_bytes(code)
        (tmp_path / "helper.py").write_bytes(code.replace(b"omlx_absent_module", b"os"))
        Tokenizer(models.WordLevel({"a": 0}, unk_token="a")).save(
            str(tmp_path / "tokenizer.json")
        )
        config = tmp_path / "tokenizer_config.json"
        tokenizer_config = (
            '{"tokenizer_class": "T", "auto_map": {"AutoTokenizer": [null, "%s"]}}'
        )
        config.write_text(tokenizer_config % "tokenization_x.T")
        monkeypatch.setitem(TRUSTED_REMOTE_CODE, hashlib.sha256(code).hexdigest(), "")
        tokenizer = AutoTokenizer.from_pretrained(tmp_path, trust_remote_code=False)
        assert type(tokenizer).__name__ == "T"
        with remote_code_trust(False):
            tokenizer = AutoTokenizer.from_pretrained(tmp_path, trust_remote_code=True)
        assert type(tokenizer).__name__ == "T"
        from_pretrained = vars(AutoProcessor)["from_pretrained"]
        install_auto_processor_patch("unused", object)
        try:
            processor = AutoProcessor.from_pretrained(tmp_path, trust_remote_code=False)
        finally:
            AutoProcessor.from_pretrained = from_pretrained
        assert type(processor).__name__ == "T"

        for ref in ("org/repo--tokenization_x.T", "helper.T"):
            config.write_text(tokenizer_config % ref)
            with pytest.raises(ValueError, match="oMLX has not pinned"):
                AutoTokenizer.from_pretrained(tmp_path, trust_remote_code=False)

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


class TestNormalizeBailingKdaLowerBound:
    """normalize_bailing_kda_lower_bound coerces int kda_lower_bound to float.

    Ling 3.0 community quantizations ship ``"kda_lower_bound": -5`` (int).
    mlx-lm's bailing_moe_v3 ModelArgs declares the field as float, and
    huggingface-hub's strict dataclass validation rejects ints on assignment,
    making the model fail to load with HTTP 409.
    """

    def test_int_is_coerced_to_float(self):
        cfg = {"model_type": "bailing_hybrid", "kda_lower_bound": -5}

        model_loading.normalize_bailing_kda_lower_bound(cfg)

        assert cfg["kda_lower_bound"] == -5.0
        assert isinstance(cfg["kda_lower_bound"], float)

    def test_bailing_moe_v3_is_also_normalized(self):
        cfg = {"model_type": "bailing_moe_v3", "kda_lower_bound": -5}

        model_loading.normalize_bailing_kda_lower_bound(cfg)

        assert isinstance(cfg["kda_lower_bound"], float)

    def test_text_config_is_normalized(self):
        cfg = {
            "model_type": "bailing_hybrid",
            "text_config": {"kda_lower_bound": -5},
        }

        model_loading.normalize_bailing_kda_lower_bound(cfg)

        assert isinstance(cfg["text_config"]["kda_lower_bound"], float)

    def test_float_passes_through_untouched(self):
        cfg = {"model_type": "bailing_hybrid", "kda_lower_bound": -5.0}

        model_loading.normalize_bailing_kda_lower_bound(cfg)

        assert cfg["kda_lower_bound"] == -5.0

    def test_bool_is_not_coerced(self):
        cfg = {"model_type": "bailing_hybrid", "kda_lower_bound": True}

        model_loading.normalize_bailing_kda_lower_bound(cfg)

        assert cfg["kda_lower_bound"] is True

    def test_none_and_missing_pass_through(self):
        cfg = {"model_type": "bailing_hybrid", "kda_lower_bound": None}
        model_loading.normalize_bailing_kda_lower_bound(cfg)
        assert cfg["kda_lower_bound"] is None

        cfg = {"model_type": "bailing_hybrid"}
        model_loading.normalize_bailing_kda_lower_bound(cfg)
        assert "kda_lower_bound" not in cfg

    def test_other_model_types_untouched(self):
        cfg = {"model_type": "qwen3_5", "kda_lower_bound": -5}

        model_loading.normalize_bailing_kda_lower_bound(cfg)

        assert cfg["kda_lower_bound"] == -5
        assert isinstance(cfg["kda_lower_bound"], int)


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


def test_minicpm5_moe_quantized_checkpoint_and_cached_decode(tmp_path):
    config = {
        "model_type": "minicpm5_moe",
        "hidden_size": 128,
        "intermediate_size": 256,
        "moe_intermediate_size": 128,
        "vocab_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "n_routed_experts": 4,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "first_k_dense_replace": 1,
        "routed_scaling_factor": 3.66,
        "use_gated_attention": True,
        "quantization": {"bits": 4, "group_size": 128, "mode": "affine"},
    }
    _write_config(tmp_path, json.dumps(config))
    maybe_apply_pre_load_patches(str(tmp_path), for_vlm=True)
    module, model_type = mlx_vlm_utils.get_model_and_args(config)
    assert model_type == "minicpm5_moe"
    model = module.Model(module.ModelConfig.from_dict(config))
    nn.quantize(model, **config["quantization"])
    weights = {}
    for name, value in tree_flatten(model.parameters()):
        name = name.removeprefix("language_model.")
        if ".switch_mlp." in name:
            prefix, projection = name.split(".switch_mlp.")
            for expert, tensor in enumerate(value):
                weights[f"{prefix}.experts.{expert}.{projection}"] = tensor
        else:
            weights[name] = value
    mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)
    loaded = mlx_vlm_utils.load_model(tmp_path, lazy=False, strict=True)
    tokens = mx.array([[1, 2, 3, 4]])
    expected = model(tokens).logits
    adapter = VLMModelAdapter(loaded)
    assert mx.array_equal(adapter(tokens), expected).item()
    cache = adapter.make_cache()
    adapter(tokens[:, :3], cache=cache)
    actual = adapter(tokens[:, 3:], cache=cache)
    assert mx.allclose(actual, expected[:, 3:], atol=1e-5).item()
    assert [entry.offset for entry in cache] == [4, 4]
    assert get_message_json("minicpm5_moe", "Say hello.") == {
        "role": "user",
        "content": "Say hello.",
    }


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


def test_llava_processor_accepts_padding_kwarg_from_prepare_inputs(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(LlavaProcessor, "__call__", LlavaProcessor.__call__)
    maybe_apply_pre_load_patches(
        _write_config(tmp_path, '{"model_type": "llava"}'), for_vlm=True
    )

    backbone = Tokenizer(
        models.WordLevel(
            {
                "<unk>": 0,
                "<s>": 1,
                "</s>": 2,
                "describe": 3,
                "this": 4,
                "image": 5,
                "<image>": 6,
            },
            unk_token="<unk>",
        )
    )
    backbone.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backbone,
        unk_token="<unk>",
        bos_token="<s>",
        eos_token="</s>",
        pad_token="</s>",
    )
    tokenizer.add_special_tokens({"additional_special_tokens": ["<image>"]})
    processor = LlavaProcessor(
        image_processor=LlavaImageProcessorPil(),
        tokenizer=tokenizer,
        patch_size=14,
        vision_feature_select_strategy="default",
    )
    image = Image.new("RGB", (32, 32), "red")

    inputs = mlx_vlm_utils.prepare_inputs(
        processor, images=[image], prompts=["<image> describe this image"]
    )

    assert inputs["input_ids"].tolist() == [[6] * 255 + [3, 4, 5]]
    assert inputs["attention_mask"].tolist() == [[1] * 258]
    assert inputs["pixel_values"].shape == (1, 3, 224, 224)


def test_dflash_draft_for_expands_a_home_relative_path(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    settings = types.SimpleNamespace(dflash_enabled=True, dflash_draft_model="~/d")
    assert dflash_draft_for(settings, None) == str(tmp_path / "d")
    settings.dflash_draft_model = "z-lab/d"
    assert dflash_draft_for(settings, None) == "z-lab/d"


def test_vlm_load_scatters_image_rows_past_int32_elements(tmp_path):
    config = '{"model_type": "qwen3_vl", "vision_config": {}}'
    maybe_apply_pre_load_patches(_write_config(tmp_path, config), for_vlm=True)
    length, hidden = 838_861, 2_560
    embeds = mx.zeros((1, length, hidden), dtype=mx.bfloat16)
    last_token = (mx.arange(length) == length - 1)[None, :, None]
    merged = qwen3_5.masked_scatter(
        embeds,
        mx.broadcast_to(last_token, embeds.shape),
        mx.ones((1, hidden), dtype=mx.bfloat16),
    )
    assert merged.shape == embeds.shape
