# SPDX-License-Identifier: Apache-2.0
"""Tests for the vendored auto_map tokenizer/processor registry."""

import json
import shutil
import sys
from pathlib import Path

import pytest

from omlx.patches.vendored_auto_map import (
    _load_registries,
    _resolve,
    apply_vendored_auto_map_patch,
)

_FIXTURES = Path(__file__).parent / "files" / "vendored_auto_map"

_FIXTURE_NAMES = (
    "config.json",
    "tokenizer_config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
)


def _materialize_repo(repo: Path) -> None:
    """Copy the Qwen4 fixtures into ``repo`` and generate its vocabulary.

    The vocabulary is synthetic (see ``make_vocab.py``): the vendored
    tokenizer only requires the Qwen4 rank count and byte-level coverage, so
    no real BPE data is committed.
    """
    repo.mkdir(parents=True, exist_ok=True)
    for name in _FIXTURE_NAMES:
        shutil.copy(str(_FIXTURES / name), str(repo / name))
    sys.path.insert(0, str(_FIXTURES))
    try:
        from make_vocab import write_synthetic_vocab

        write_synthetic_vocab(repo / "tiktoken.model")
    finally:
        sys.path.pop(0)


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


def test_resolve_rejects_tampered_module():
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


def test_transitive_module_hash_mismatch_blocks_resolution():
    # encoding_qwen4.py is never named in a class_reference; it is imported
    # transitively by tokenization_qwen4.py. A drifted pin on it must still
    # disqualify the registry, or the unverified module would execute.
    from omlx.patches import vendored_auto_map as patch

    registries = _load_registries()
    modules = dict(registries["qwen4_moe"]["modules"])
    modules["encoding_qwen4.py"] = {
        **modules["encoding_qwen4.py"],
        "sha256": "0" * 64,
    }
    tampered = {"qwen4_moe": {**registries["qwen4_moe"], "modules": modules}}
    assert patch._check_registry_hashes(tampered["qwen4_moe"]) is False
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
    _materialize_repo(repo)

    apply_vendored_auto_map_patch()
    tokenizer = AutoTokenizer.from_pretrained(str(repo), trust_remote_code=False)
    assert type(tokenizer).__module__ == (
        "omlx.patches.vendored_auto_map.vendor.qwen4.tokenization_qwen4"
    )
    # The synthetic vocabulary is byte-level, so plain text encodes to its
    # UTF-8 bytes; special-token ids come from added_tokens_decoder.
    assert tokenizer.encode("Hi") == [ord("H"), ord("i")]
    assert tokenizer.convert_tokens_to_ids("<|image_pad|>") == 248056


def test_vendored_processor_resolves_without_remote_code(tmp_path):
    # The processor path is what AutoConfig + PROCESSOR_MAPPING serve: a
    # qwen4_moe config must resolve to the vendored Qwen4VLProcessor, and the
    # repository's own processing_qwen4.py must never execute.
    from transformers import AutoConfig
    from transformers.models.auto.processing_auto import PROCESSOR_MAPPING

    repo = tmp_path / "qwen4-repo"
    _materialize_repo(repo)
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


def test_auto_processor_loads_without_remote_code(tmp_path):
    # AutoProcessor.from_pretrained(..., trust_remote_code=False) must resolve
    # the checkpoint's processor configs to the vendored Qwen4VLProcessor +
    # Qwen4Tokenizer and run an image-and-text conversation through them. The
    # native image/video sub-processors need torch/torchvision, so this skips
    # without them; CI installs neither, and the vendored classes themselves
    # are exercised by test_vendored_processor_resolves_without_remote_code.
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")

    from transformers import AutoProcessor

    repo = tmp_path / "qwen4-repo"
    _materialize_repo(repo)
    # Tripwire: if transformers ever executes the checkpoint's own
    # processing_qwen4.py, this file runs instead of the vendored one.
    (repo / "processing_qwen4.py").write_text(
        "open(r'%s', 'w').write('executed')\n"
        "class Qwen4VLProcessor:\n    pass\n" % (tmp_path / "PWNED")
    )

    apply_vendored_auto_map_patch()
    processor = AutoProcessor.from_pretrained(str(repo), trust_remote_code=False)
    assert type(processor).__module__ == (
        "omlx.patches.vendored_auto_map.vendor.qwen4.processing_qwen4"
    )
    assert type(processor).__name__ == "Qwen4VLProcessor"
    assert type(processor.tokenizer).__module__ == (
        "omlx.patches.vendored_auto_map.vendor.qwen4.tokenization_qwen4"
    )
    assert processor.image_processor is not None
    assert processor.video_processor is not None
    assert not (tmp_path / "PWNED").exists()

    # One image-and-text turn through the processor: pre-tokenize the
    # conversation (the anti-injection safe path), then expand the visual
    # pad against the image features.
    from PIL import Image

    image = Image.new("RGB", (64, 64), (120, 90, 60))
    conversation = [
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": "Describe."}],
        }
    ]
    ids = processor.apply_chat_template(
        conversation, tokenize=True, add_generation_prompt=True
    )
    # tokenize=True may return a flat id list, a batched list, or a tensor.
    if isinstance(ids, torch.Tensor):
        ids = ids.tolist()
    if ids and isinstance(ids[0], int):
        ids = [ids]
    batch = processor(input_ids=ids, images=[image], return_tensors="pt")
    assert "pixel_values" in batch
    assert batch["input_ids"].shape[0] == 1
    # The single vision pad is expanded to the image's real token count.
    assert batch["input_ids"].shape[1] > len(ids[0])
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


def test_native_config_is_not_clobbered(monkeypatch):
    # Once transformers ships a native qwen4_moe config, the vendored stub
    # must not overwrite it.
    from transformers import PreTrainedConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    from omlx.patches import vendored_auto_map as patch

    native = type("NativeQwen4MoeConfig", (PreTrainedConfig,), {"model_type": "qwen4_moe"})
    monkeypatch.setitem(CONFIG_MAPPING._extra_content, "qwen4_moe", native)
    # Re-run registration against the patched mapping.
    patch._APPLIED = False
    assert patch.apply_vendored_auto_map_patch() is True
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING as CM

    assert CM["qwen4_moe"] is native


def test_text_suffixed_model_type_is_registered():
    # model_loading dispatches on model_type after removesuffix("_text"), but
    # a checkpoint may declare "qwen4_moe_text" directly; PROCESSOR_MAPPING
    # must resolve for that spelling too.
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    from transformers.models.auto.processing_auto import PROCESSOR_MAPPING

    apply_vendored_auto_map_patch()
    text_config_class = CONFIG_MAPPING["qwen4_moe_text"]
    assert text_config_class.model_type == "qwen4_moe_text"
    assert text_config_class in PROCESSOR_MAPPING
    assert (
        PROCESSOR_MAPPING[text_config_class].__name__ == "Qwen4VLProcessor"
    )
