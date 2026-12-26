# SPDX-License-Identifier: Apache-2.0
"""The stylesheets that replaced fixed colours keep referencing tokens."""

import re
from pathlib import Path

WEB = Path(__file__).parent.parent / "omlx_web"
CSS = WEB / "static" / "css"
TEMPLATES = WEB / "templates"

HEX = re.compile(r"#[0-9a-fA-F]{3,8}\b")
INLINE_SCRIM = re.compile(
    r"<[^>]*\binset-0\b[^>]*style=\"[^\"]*background(?:-color)?:\s*rgb\(var\(--palette-black\)"
)


def test_overlay_token_exists_per_mode():
    theme = (CSS / "theme.css").read_text()
    light, dark = theme.split('[data-theme="dark"]', 1)
    assert re.search(r"--overlay:\s*rgb", light)
    assert re.search(r"--overlay:\s*rgb", dark)


def test_scrim_utility_reads_overlay():
    status = (CSS / "status.css").read_text()
    block = re.search(r"\.modal-scrim\s*\{([^}]*)\}", status)
    assert block and "var(--overlay)" in block.group(1)


def test_no_template_hardcodes_a_scrim():
    offenders = [
        p.relative_to(TEMPLATES)
        for p in TEMPLATES.glob("**/*.html")
        if re.search(r"bg-black/(?:40|50)", p.read_text())
        or INLINE_SCRIM.search(p.read_text())
    ]
    assert offenders == []


def test_syntax_theme_is_token_only():
    hljs = (CSS / "hljs-theme.css").read_text()
    assert HEX.findall(hljs) == []
    assert "var(--code-bg)" in hljs
    assert "var(--text-primary)" in hljs
    assert "var(--success-text)" in hljs
    assert "var(--danger-text)" in hljs


def test_chat_loads_the_token_syntax_theme():
    chat = (TEMPLATES / "chat.html").read_text()
    assert "/admin/static/css/hljs-theme.css" in chat
    assert "hljs-github" not in chat
