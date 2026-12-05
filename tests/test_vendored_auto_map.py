# SPDX-License-Identifier: Apache-2.0
"""Tests for the vendored auto_map tokenizer/processor registry."""

import json
import shutil
from pathlib import Path

import pytest

from omlx.patches.vendored_auto_map import (
    _load_registries,
    _resolve,
    apply_vendored_auto_map_patch,
)

_FIXTURES = Path(__file__).parent / "files" / "vendored_auto_map"


def test_registry_records_qwen4_sources():
    registry = json.loads(
        (
            Path(__file__).resolve().parent.parent
            / "omlx"
            / "patches"
            / "vendored_auto_map"
            / "registry"
            / "qwen4_moe.json"
        ).read_text()
    )
    assert registry["model_type"] == "qwen4_moe"
    modules = registry["modules"]
    assert set(modules) == {
        "tokenization_qwen4.py",
        "encoding_qwen4.py",
        "processing_qwen4.py",
    }
    for entry in modules.values():
        assert len(entry["sha256"]) == 64
        assert entry["module"].startswith("omlx.patches.vendored_auto_map.vendor.qwen4.")
    assert registry["source_repo"] == "mlx-community/Qwen4-35B-A3B-oQ8e-mtp"
    assert len(registry["source_revision"]) == 40


def test_resolve_hits_vendored_qwen4_classes():
    registries = _load_registries()
    tokenizer = _resolve("tokenization_qwen4.Qwen4Tokenizer", registries)
    processor = _resolve("processing_qwen4.Qwen4VLProcessor", registries)
    assert tokenizer is not None and tokenizer.__name__ == "Qwen4Tokenizer"
    assert processor is not None and processor.__name__ == "Qwen4VLProcessor"


def test_resolve_rejects_unknown_references():
    registries = _load_registries()
    assert _resolve("tokenization_other.OtherTokenizer", registries) is None
    assert _resolve("NoClassSeparator", registries) is None


def test_resolve_rejects_tampered_module(monkeypatch):
    # A vendored file whose bytes no longer match the recorded hash must not
    # resolve, so drifted repository code is never served as vendored code.
    registries = _load_registries()
    entry = registries["qwen4_moe"]["modules"]["tokenization_qwen4.py"]
    tampered = {
        "qwen4_moe": {
            **registries["qwen4_moe"],
            "modules": {
                "tokenization_qwen4.py": {**entry, "sha256": "0" * 64}
            },
        }
    }
    assert _resolve("tokenization_qwen4.Qwen4Tokenizer", tampered) is None


def test_load_registries_skips_unreadable_files(tmp_path, monkeypatch):
    from omlx.patches import vendored_auto_map as patch

    good = json.loads(
        (patch._REGISTRY_DIR / "qwen4_moe.json").read_text()
    )
    (tmp_path / "broken.json").write_text("{not json")
    (tmp_path / "qwen4_moe.json").write_text(json.dumps(good))
    monkeypatch.setattr(patch, "_REGISTRY_DIR", tmp_path)
    registries = patch._load_registries()
    assert set(registries) == {"qwen4_moe"}


def test_load_registries_skips_files_without_model_type(tmp_path, monkeypatch):
    from omlx.patches import vendored_auto_map as patch

    (tmp_path / "no_type.json").write_text(json.dumps({"modules": {}}))
    monkeypatch.setattr(patch, "_REGISTRY_DIR", tmp_path)
    assert patch._load_registries() == {}


def test_apply_registers_vendored_classes():
    from transformers.models.auto.tokenization_auto import (
        REGISTERED_TOKENIZER_CLASSES,
    )

    assert apply_vendored_auto_map_patch() is True
    assert apply_vendored_auto_map_patch() is False
    assert "Qwen4Tokenizer" in REGISTERED_TOKENIZER_CLASSES


def test_vendored_model_type_loads_without_remote_code(tmp_path):
    from transformers import AutoTokenizer

    repo = tmp_path / "qwen4-repo"
    repo.mkdir()
    for name in ("config.json", "tokenizer_config.json", "tiktoken.model"):
        shutil.copy(str(_FIXTURES / name), str(repo / name))

    apply_vendored_auto_map_patch()
    tokenizer = AutoTokenizer.from_pretrained(str(repo), trust_remote_code=False)
    assert type(tokenizer).__module__ == (
        "omlx.patches.vendored_auto_map.vendor.qwen4.tokenization_qwen4"
    )
    assert tokenizer.encode("Hello world") == [9419, 1814]


def test_vendored_processor_resolves_without_remote_code(tmp_path):
    # The processor path is what AutoConfig + PROCESSOR_MAPPING serve: a
    # qwen4_moe config must resolve to the vendored Qwen4VLProcessor, and the
    # repository's own processing_qwen4.py must never execute.
    from transformers import AutoConfig
    from transformers.models.auto.processing_auto import PROCESSOR_MAPPING

    repo = tmp_path / "qwen4-repo"
    repo.mkdir()
    for name in ("config.json", "tokenizer_config.json", "tiktoken.model"):
        shutil.copy(str(_FIXTURES / name), str(repo / name))
    (repo / "processing_qwen4.py").write_text(
        "open(r'%s', 'w').write('executed')\n"
        "class Qwen4VLProcessor:\n    pass\n" % (tmp_path / "PWNED")
    )

    apply_vendored_auto_map_patch()
    config = AutoConfig.from_pretrained(str(repo), trust_remote_code=False)
    assert type(config).__module__ == "omlx.patches.vendored_auto_map"
    assert config.model_type == "qwen4_moe"
    assert type(config) in PROCESSOR_MAPPING
    processor = PROCESSOR_MAPPING[type(config)]
    assert processor.__module__ == (
        "omlx.patches.vendored_auto_map.vendor.qwen4.processing_qwen4"
    )
    assert processor.__name__ == "Qwen4VLProcessor"
    assert not (tmp_path / "PWNED").exists()


def test_unvendored_model_type_still_rejected(tmp_path):
    from transformers import AutoTokenizer

    repo = tmp_path / "fake-repo"
    repo.mkdir()
    (repo / "config.json").write_text(json.dumps({"model_type": "fake"}))
    (repo / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "FakeTokenizer",
                "auto_map": {"AutoTokenizer": "tokenization_fake.FakeTokenizer"},
            }
        )
    )
    (repo / "tokenization_fake.py").write_text("raise RuntimeError('executed')")

    with pytest.raises(ValueError, match="custom code"):
        AutoTokenizer.from_pretrained(str(repo), trust_remote_code=False)
