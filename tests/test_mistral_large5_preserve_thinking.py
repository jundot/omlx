# SPDX-License-Identifier: Apache-2.0
"""Mistral Large 5 chat template ``preserve_thinking`` behaviour (#6990)."""

import hashlib
import json
import os

import pytest
from jinja2 import Template
from tokenizers import Tokenizer, models

from omlx.model_discovery import detect_preserve_thinking
from omlx.patches.mistral_large5.processing import (
    _LEGACY_SHIPPED_TEMPLATE,
    CHAT_TEMPLATE,
    load_tokenizer,
)


def _render(messages, **kwargs):
    return Template(CHAT_TEMPLATE).render(
        messages=messages,
        bos_token="<s>",
        eos_token="</s>",
        **kwargs,
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"preserve_thinking": True},
        {"preserve_thinking": None},
        {"preserve_thinking": ""},
    ],
)
def test_chat_template_keeps_historical_thinking_by_default(kwargs) -> None:
    history = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "reasoning_content": "OLD REASONING",
            "content": [
                {"type": "thinking", "thinking": "CHUNK REASONING"},
                {"type": "text", "text": "answer"},
            ],
        },
        {"role": "user", "content": "again"},
    ]
    prompt = _render(history, **kwargs)
    assert "[THINK]OLD REASONING[/THINK]" in prompt
    assert "[THINK]CHUNK REASONING[/THINK]" in prompt


def test_legacy_shipped_template_pin() -> None:
    # SHA-256 of the template shipped on origin/main; pins the exact legacy
    # text so a broken _LEGACY_SHIPPED_TEMPLATE derivation cannot go unnoticed.
    assert (
        hashlib.sha256(_LEGACY_SHIPPED_TEMPLATE.encode()).hexdigest()
        == "e7f66419f8075f348f368375c02e04c63b2e740fd8e58540e9c9a17459e207d5"
    )


@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"preserve_thinking": True},
        {"preserve_thinking": None},
        {"preserve_thinking": ""},
        {"continue_final_message": False},
        {"continue_final_message": True},
        {"reasoning_effort": "high"},
        {"enable_thinking": False},
    ],
)
def test_default_rendering_matches_legacy_shipped_template(extra) -> None:
    history = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "reasoning_content": "plan",
            "content": [{"type": "thinking", "thinking": "more"}],
            "tool_calls": [
                {"function": {"name": "Read", "arguments": {"path": "a.py"}}}
            ],
        },
        {"role": "tool", "content": "ok"},
    ]
    kwargs = dict(bos_token="<s>", eos_token="</s>", messages=history, **extra)
    assert Template(CHAT_TEMPLATE).render(**kwargs) == Template(
        _LEGACY_SHIPPED_TEMPLATE
    ).render(**kwargs)


def test_existing_reasoning_effort_and_mid_system_contracts() -> None:
    effort_prompt = _render([{"role": "user", "content": "hi"}], reasoning_effort="high")
    assert (
        effort_prompt
        == '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]hi[/INST]'
    )
    t1 = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hello"},
    ]
    t2 = t1 + [
        {
            "role": "assistant",
            "reasoning_content": "plan",
            "content": "",
            "tool_calls": [
                {"function": {"name": "Read", "arguments": {"path": "a.py"}}}
            ],
        },
        {"role": "tool", "content": "ok"},
        {"role": "system", "content": "reminder"},
        {"role": "user", "content": "next"},
    ]
    assert _render(t2).startswith(_render(t1))


def test_chat_template_preserve_thinking_false_is_append_only() -> None:
    kwargs = {"preserve_thinking": False}
    t1 = [{"role": "user", "content": "hi"}]
    t2 = t1 + [
        {
            "role": "assistant",
            "reasoning_content": "OLD REASONING",
            "content": [
                {"type": "thinking", "thinking": "CHUNK REASONING"},
                {"type": "text", "text": "answer"},
            ],
            "tool_calls": [
                {"function": {"name": "Read", "arguments": {"path": "a.py"}}}
            ],
        },
        {"role": "tool", "content": "ok"},
    ]
    # A mid-loop user-role notice must not move any "last user" boundary and
    # invalidate earlier cached tokens.
    t3 = t2 + [
        {"role": "user", "content": "automated notice"},
        {
            "role": "assistant",
            "reasoning_content": "MORE REASONING",
            "content": "more answer",
        },
        {"role": "user", "content": "next"},
    ]

    p1, p2, p3 = (_render(t, **kwargs) for t in (t1, t2, t3))
    assert "[THINK]" not in p3
    for marker in ("OLD REASONING", "CHUNK REASONING", "MORE REASONING"):
        assert marker not in p3
    assert "[TOOL_CALLS]Read[ARGS]" in p3
    assert "[TOOL_RESULTS]ok[/TOOL_RESULTS]" in p3
    assert "[MODEL_SETTINGS]" in p3
    assert p2.startswith(p1)
    assert p3.startswith(p2)


def test_continue_final_message_keeps_current_turn_reasoning() -> None:
    kwargs = {"preserve_thinking": False, "continue_final_message": True}
    history = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "reasoning_content": "OLD", "content": "answer"},
        {"role": "user", "content": "next"},
        {
            "role": "assistant",
            "reasoning_content": "CURRENT THINK",
            "content": [{"type": "thinking", "thinking": "CURRENT CHUNK"}],
        },
    ]
    prompt = _render(history, **kwargs)
    assert "OLD" not in prompt
    assert "[THINK]CURRENT THINK[/THINK]" in prompt
    assert "[THINK]CURRENT CHUNK[/THINK]" in prompt
    assert prompt.endswith("[THINK]CURRENT THINK[/THINK][THINK]CURRENT CHUNK[/THINK]")
    # Without the exemption the same history emits no think block at all.
    assert "[THINK]" not in _render(history, preserve_thinking=False)


def _write_tokenizer(tmp_path) -> None:
    backend = Tokenizer(models.WordLevel({"<unk>": 0, "a": 1}, unk_token="<unk>"))
    backend.save(str(tmp_path / "tokenizer.json"))


@pytest.mark.parametrize("filename", ["chat_template.jinja", "chat_template.json"])
def test_load_tokenizer_refreshes_legacy_shipped_template(tmp_path, filename) -> None:
    _write_tokenizer(tmp_path)
    path = tmp_path / filename
    if filename.endswith(".json"):
        path.write_text(
            json.dumps({"chat_template": _LEGACY_SHIPPED_TEMPLATE}),
            encoding="utf-8",
        )
    else:
        path.write_text(_LEGACY_SHIPPED_TEMPLATE, encoding="utf-8")

    tokenizer = load_tokenizer(tmp_path)
    if filename.endswith(".json"):
        assert json.loads(path.read_text(encoding="utf-8"))["chat_template"] == CHAT_TEMPLATE
    else:
        assert path.read_text(encoding="utf-8") == CHAT_TEMPLATE
    assert tokenizer.chat_template == CHAT_TEMPLATE

    history = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "reasoning_content": "OLD", "content": "answer"},
        {"role": "user", "content": "again"},
    ]
    rendered = tokenizer.apply_chat_template(
        history,
        tokenize=False,
        add_generation_prompt=False,
        preserve_thinking=False,
    )
    assert "[THINK]" not in rendered


def test_load_tokenizer_refreshes_both_shipped_template_files(tmp_path) -> None:
    _write_tokenizer(tmp_path)
    (tmp_path / "chat_template.jinja").write_text(
        _LEGACY_SHIPPED_TEMPLATE, encoding="utf-8"
    )
    (tmp_path / "chat_template.json").write_text(
        json.dumps({"chat_template": _LEGACY_SHIPPED_TEMPLATE}), encoding="utf-8"
    )

    tokenizer = load_tokenizer(tmp_path)
    assert (tmp_path / "chat_template.jinja").read_text(encoding="utf-8") == CHAT_TEMPLATE
    assert (
        json.loads((tmp_path / "chat_template.json").read_text(encoding="utf-8"))[
            "chat_template"
        ]
        == CHAT_TEMPLATE
    )
    assert tokenizer.chat_template == CHAT_TEMPLATE
    assert detect_preserve_thinking(tmp_path) is True


def test_load_tokenizer_keeps_custom_json_over_legacy_jinja(tmp_path) -> None:
    _write_tokenizer(tmp_path)
    custom = '<s>{% for m in messages %}{{ m["content"] }}{% endfor %}'
    (tmp_path / "chat_template.json").write_text(
        json.dumps({"chat_template": custom}), encoding="utf-8"
    )
    (tmp_path / "chat_template.jinja").write_text(
        _LEGACY_SHIPPED_TEMPLATE, encoding="utf-8"
    )

    tokenizer = load_tokenizer(tmp_path)
    assert (tmp_path / "chat_template.jinja").read_text(
        encoding="utf-8"
    ) == _LEGACY_SHIPPED_TEMPLATE
    assert tokenizer.chat_template == custom


def test_load_tokenizer_keeps_custom_templates(tmp_path) -> None:
    _write_tokenizer(tmp_path)
    custom = '<s>{% for m in messages %}{{ m["content"] }}{% endfor %}'
    (tmp_path / "chat_template.jinja").write_text(custom, encoding="utf-8")

    tokenizer = load_tokenizer(tmp_path)
    assert (tmp_path / "chat_template.jinja").read_text(encoding="utf-8") == custom
    assert tokenizer.chat_template == custom


def test_load_tokenizer_refreshes_tokenizer_config_fallback(tmp_path) -> None:
    _write_tokenizer(tmp_path)
    config_path = tmp_path / "tokenizer_config.json"
    config_path.write_text(
        json.dumps(
            {"bos_token": "<s>", "chat_template": _LEGACY_SHIPPED_TEMPLATE}
        ),
        encoding="utf-8",
    )

    tokenizer = load_tokenizer(tmp_path)
    assert json.loads(config_path.read_text(encoding="utf-8"))["chat_template"] == CHAT_TEMPLATE
    assert tokenizer.chat_template == CHAT_TEMPLATE
    rendered = tokenizer.apply_chat_template(
        [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "reasoning_content": "OLD", "content": "answer"},
            {"role": "user", "content": "again"},
        ],
        tokenize=False,
        add_generation_prompt=False,
        preserve_thinking=False,
    )
    assert "[THINK]" not in rendered


def test_load_tokenizer_refresh_survives_failed_atomic_replace(tmp_path, monkeypatch) -> None:
    _write_tokenizer(tmp_path)
    (tmp_path / "chat_template.jinja").write_text(
        _LEGACY_SHIPPED_TEMPLATE, encoding="utf-8"
    )

    def _fail_replace(src, dst):
        raise OSError("read-only checkpoint")

    monkeypatch.setattr("omlx.patches.mistral_large5.processing.os.replace", _fail_replace)
    tokenizer = load_tokenizer(tmp_path)
    assert tokenizer.chat_template == CHAT_TEMPLATE
    assert not list(tmp_path.glob(".chat_template.jinja.*"))


def test_preserve_thinking_settings_and_request_plumbing() -> None:
    from omlx.api.utils import cache_reasoning_output
    from omlx.model_settings import ModelSettings, merge_chat_template_kwargs

    settings = ModelSettings(preserve_thinking=False)
    merged = merge_chat_template_kwargs(
        settings,
        {"reasoning_effort": "high"},
        preserve_thinking_default=True,
    )
    assert merged["preserve_thinking"] is False
    assert merged["reasoning_effort"] == "high"
    assert not cache_reasoning_output(
        settings, native_reasoning=True, chat_template_kwargs=merged
    )

    overridden = merge_chat_template_kwargs(
        settings,
        {"preserve_thinking": True},
        preserve_thinking_default=True,
    )
    assert overridden["preserve_thinking"] is True


def test_continue_final_message_with_tools() -> None:
    history = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "reasoning_content": "OLD", "content": "answer"},
        {"role": "user", "content": "next"},
        {
            "role": "assistant",
            "reasoning_content": "CURRENT",
            "content": "",
            "tool_calls": [
                {"function": {"name": "Read", "arguments": {"path": "a.py"}}}
            ],
        },
    ]
    prompt = _render(
        history,
        preserve_thinking=False,
        continue_final_message=True,
        tools=[{"type": "function", "function": {"name": "Read"}}],
    )
    assert "[AVAILABLE_TOOLS]" in prompt
    assert "OLD" not in prompt
    assert "[THINK]CURRENT[/THINK]" in prompt
    assert "[TOOL_CALLS]Read[ARGS]" in prompt


def test_load_tokenizer_refresh_preserves_symlink_and_mode(tmp_path) -> None:
    _write_tokenizer(tmp_path)
    shared = tmp_path / "shared.jinja"
    shared.write_text(_LEGACY_SHIPPED_TEMPLATE, encoding="utf-8")
    shared.chmod(0o640)
    link = tmp_path / "chat_template.jinja"
    link.symlink_to(shared)

    tokenizer = load_tokenizer(tmp_path)
    assert link.is_symlink()
    assert shared.read_text(encoding="utf-8") == CHAT_TEMPLATE
    assert shared.stat().st_mode & 0o777 == 0o640
    assert tokenizer.chat_template == CHAT_TEMPLATE


def test_load_tokenizer_refresh_cleans_temp_on_write_failure(
    tmp_path, monkeypatch
) -> None:
    _write_tokenizer(tmp_path)
    (tmp_path / "chat_template.jinja").write_text(
        _LEGACY_SHIPPED_TEMPLATE, encoding="utf-8"
    )

    def _fail_chmod(src, mode):
        raise OSError("disk full")

    monkeypatch.setattr(
        "omlx.patches.mistral_large5.processing.os.chmod", _fail_chmod
    )
    tokenizer = load_tokenizer(tmp_path)
    assert tokenizer.chat_template == CHAT_TEMPLATE
    assert not list(tmp_path.glob(".chat_template.jinja.*"))
    assert (tmp_path / "chat_template.jinja").read_text(
        encoding="utf-8"
    ) == _LEGACY_SHIPPED_TEMPLATE


def test_refresh_ignores_non_utf8_inactive_jinja(tmp_path) -> None:
    from omlx.patches.mistral_large5.processing import _refresh_shipped_chat_template

    custom = '<s>{% for m in messages %}{{ m["content"] }}{% endfor %}'
    (tmp_path / "chat_template.json").write_text(
        json.dumps({"chat_template": custom}), encoding="utf-8"
    )
    (tmp_path / "chat_template.jinja").write_bytes(b"\xff\xfe\x00invalid")

    assert _refresh_shipped_chat_template(tmp_path) == custom
    assert (tmp_path / "chat_template.jinja").read_bytes() == b"\xff\xfe\x00invalid"


def test_load_tokenizer_does_not_refresh_inactive_tokenizer_config(tmp_path) -> None:
    _write_tokenizer(tmp_path)
    custom = '<s>{% for m in messages %}{{ m["content"] }}{% endfor %}'
    (tmp_path / "chat_template.json").write_text(
        json.dumps({"chat_template": custom}), encoding="utf-8"
    )
    legacy_config = json.dumps({"chat_template": _LEGACY_SHIPPED_TEMPLATE})
    (tmp_path / "tokenizer_config.json").write_text(legacy_config, encoding="utf-8")

    tokenizer = load_tokenizer(tmp_path)
    assert tokenizer.chat_template == custom
    assert (tmp_path / "tokenizer_config.json").read_text(encoding="utf-8") == legacy_config
    assert detect_preserve_thinking(tmp_path) is None


@pytest.mark.parametrize("bad_json", ["{truncated", "[]", '{"other": 1}'])
@pytest.mark.parametrize("fallback", ["legacy", "custom"])
def test_load_tokenizer_falls_back_past_corrupt_json(tmp_path, bad_json, fallback) -> None:
    _write_tokenizer(tmp_path)
    (tmp_path / "chat_template.json").write_text(bad_json, encoding="utf-8")
    template = _LEGACY_SHIPPED_TEMPLATE if fallback == "legacy" else "<s>custom"
    (tmp_path / "chat_template.jinja").write_text(template, encoding="utf-8")

    tokenizer = load_tokenizer(tmp_path)
    expected = CHAT_TEMPLATE if fallback == "legacy" else "<s>custom"
    assert tokenizer.chat_template == expected
    assert (
        (tmp_path / "chat_template.jinja").read_text(encoding="utf-8") == expected
    )
    assert (tmp_path / "chat_template.json").read_text(encoding="utf-8") == bad_json


def test_detect_preserve_thinking_after_json_only_refresh(tmp_path) -> None:
    _write_tokenizer(tmp_path)
    (tmp_path / "chat_template.json").write_text(
        json.dumps({"chat_template": _LEGACY_SHIPPED_TEMPLATE}), encoding="utf-8"
    )

    tokenizer = load_tokenizer(tmp_path)
    assert tokenizer.chat_template == CHAT_TEMPLATE
    assert detect_preserve_thinking(tmp_path) is None  # no .jinja / tokenizer_config


def test_load_tokenizer_refresh_preserves_hardlinks_and_mode_bits(tmp_path) -> None:
    _write_tokenizer(tmp_path)
    target = tmp_path / "chat_template.jinja"
    target.write_text(_LEGACY_SHIPPED_TEMPLATE, encoding="utf-8")
    target.chmod(0o1755)
    hardlink = tmp_path / "linked.jinja"
    os.link(target, hardlink)

    tokenizer = load_tokenizer(tmp_path)
    assert tokenizer.chat_template == CHAT_TEMPLATE
    assert target.read_text(encoding="utf-8") == CHAT_TEMPLATE
    assert hardlink.read_text(encoding="utf-8") == CHAT_TEMPLATE
    assert target.stat().st_mode & 0o7777 == 0o1755


@pytest.mark.parametrize(
    "partial_content",
    ["partial", [{"type": "text", "text": "partial"}]],
)
def test_apply_chat_template_continue_final_message_keeps_current_thinking(
    tmp_path, partial_content
) -> None:
    _write_tokenizer(tmp_path)
    (tmp_path / "chat_template.jinja").write_text(CHAT_TEMPLATE, encoding="utf-8")
    tokenizer = load_tokenizer(tmp_path)
    history = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "reasoning_content": "OLD", "content": "answer"},
        {"role": "user", "content": "next"},
        {
            "role": "assistant",
            "reasoning_content": "CURRENT",
            "content": partial_content,
        },
    ]
    prompt = tokenizer.apply_chat_template(
        history,
        tokenize=False,
        continue_final_message=True,
        preserve_thinking=False,
    )
    assert "OLD" not in prompt
    assert "[THINK]CURRENT[/THINK]" in prompt
    assert "CONTINUE_FINAL_MESSAGE_TAG" not in prompt
