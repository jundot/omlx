# SPDX-License-Identifier: Apache-2.0
"""qwen4_moe reasoning-mode kwargs: enable_thinking is resolved against
reasoning_effort instead of being dropped (#6038)."""

import types

import mlx.core as mx
import pytest

# engine_core updates mx.config at import; older mlx builds lack the API.
if not hasattr(mx, "config"):
    mx.config = types.SimpleNamespace(update=lambda *a, **k: None)

from omlx.engine.vlm import _apply_template_thinking_mode
from omlx.exceptions import InvalidRequestError


def _kwargs(**kw):
    merged = {"reasoning_effort": "medium"}
    merged.update(kw)
    return merged


def test_enable_thinking_false_wins_over_effort():
    # The no-think variant of an alias profile: model settings carry
    # reasoning_effort, the request adds enable_thinking=false.
    kwargs = _kwargs(enable_thinking=False)
    _apply_template_thinking_mode("qwen4_moe", kwargs)
    assert kwargs == {"reasoning_effort": "off"}


def test_enable_thinking_false_only_also_goes_off():
    kwargs = {"reasoning_effort": "low", "enable_thinking": False}
    _apply_template_thinking_mode("qwen4_moe", kwargs)
    assert kwargs == {"reasoning_effort": "off"}


def test_enable_thinking_true_with_off_effort_is_a_conflict():
    kwargs = {"reasoning_effort": "off", "enable_thinking": True}
    with pytest.raises(InvalidRequestError, match="enable_thinking"):
        _apply_template_thinking_mode("qwen4_moe", kwargs)


def test_enable_thinking_true_with_thinking_effort_is_fine():
    kwargs = {"reasoning_effort": "low", "enable_thinking": True}
    _apply_template_thinking_mode("qwen4_moe", kwargs)
    assert kwargs == {"reasoning_effort": "low"}


def test_medium_alias_rounds_up_and_logs(caplog):
    import logging

    kwargs = {"reasoning_effort": "medium"}
    with caplog.at_level(logging.INFO, logger="omlx.engine.vlm"):
        _apply_template_thinking_mode("qwen4_moe", kwargs)
    assert kwargs == {"reasoning_effort": "high"}
    assert "not a supported tier" in caplog.text


def test_off_alias_still_applies_without_enable_thinking():
    kwargs = {"reasoning_effort": "none"}
    _apply_template_thinking_mode("qwen4_moe", kwargs)
    assert kwargs == {"reasoning_effort": "off"}


def test_other_model_types_leave_kwargs_alone():
    kwargs = _kwargs(enable_thinking=False)
    _apply_template_thinking_mode("qwen4_exp", kwargs)
    assert kwargs == {"reasoning_effort": "medium", "enable_thinking": False}
