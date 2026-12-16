# SPDX-License-Identifier: Apache-2.0
"""Inkling-2 transformers config validator patch tests (#6101).

transformers 5.25's ``Inkling2LoopConfig.validate_architecture`` reads
``vision_config.text_hidden_size`` unconditionally. Real checkpoints whose
vision tower resolves to a class without that attribute (``CLIPConfig``)
crash ``AutoConfig``/``AutoTokenizer`` with ``AttributeError`` before the
model loads. ``apply_inkling2_transformers_patch`` makes the check skip
when the field cannot exist while preserving it when it can.
"""

from __future__ import annotations

import pytest

from omlx.patches.inkling2 import apply_inkling2_transformers_patch

loop_cfg = pytest.importorskip(
    "transformers.models.inkling2_loop.configuration_inkling2_loop",
    reason="transformers without inkling2_loop",
)


@pytest.fixture(autouse=True)
def applied():
    assert apply_inkling2_transformers_patch()


def test_patch_is_idempotent():
    assert apply_inkling2_transformers_patch()
    assert apply_inkling2_transformers_patch()


def test_validator_list_entry_is_replaced():
    """@strict snapshots validators at class definition; the list entry,
    not just the class attribute, must be the wrapped function."""
    validators = loop_cfg.Inkling2LoopConfig.__class_validators__
    entry = next(
        v for v in validators if getattr(v, "__name__", "") == "_validate_architecture"
    )
    assert entry is loop_cfg.Inkling2LoopConfig.validate_architecture


def test_clip_vision_config_no_longer_crashes():
    """Reproduces #6101: a checkpoint vision tower resolving to CLIPConfig."""
    config = loop_cfg.Inkling2LoopConfig(
        vision_config={"model_type": "clip"},
        text_config={"hidden_size": 2304},
    )
    assert config.vision_config.model_type == "clip"


def test_real_mismatch_still_raises():
    with pytest.raises(Exception, match="text_hidden_size"):
        loop_cfg.Inkling2LoopConfig(
            vision_config={"model_type": "clip", "text_hidden_size": 999},
            text_config={"hidden_size": 2304},
        )


def test_matching_hidden_sizes_validate():
    loop_cfg.Inkling2LoopConfig(
        vision_config={"model_type": "clip", "text_hidden_size": 2304},
        text_config={"hidden_size": 2304},
    )


def test_splash_load_tokenizer_applies_patch(tmp_path, monkeypatch):
    """The splash tokenizer path bypasses maybe_apply_pre_load_patches, so
    _load_tokenizer installs the patch itself for inkling2 configs."""
    try:
        from omlx.engine import splash
    except Exception as exc:  # mlx wheel gap on some runners, not the patch
        pytest.skip(f"splash engine unavailable: {exc}")
    import omlx.patches.inkling2 as patch_mod

    monkeypatch.setattr(patch_mod, "_transformers_config_patched", False)
    (tmp_path / "config.json").write_text('{"model_type": "inkling2_loop"}')
    monkeypatch.setattr(splash, "_tokenizer_dir", lambda path, family: tmp_path)
    calls = []
    monkeypatch.setattr(
        splash.AutoTokenizer,
        "from_pretrained",
        staticmethod(lambda path: calls.append(path) or object()),
    )

    engine = splash.SplashEngine.__new__(splash.SplashEngine)
    engine._path = tmp_path
    engine._load_tokenizer()

    assert calls == [str(tmp_path)]
    assert patch_mod._transformers_config_patched
