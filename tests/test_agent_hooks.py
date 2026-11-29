# SPDX-License-Identifier: Apache-2.0

import importlib.util
import json
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest


@pytest.fixture
def stop_check():
    path = Path(__file__).parents[1] / ".github" / "hooks" / "stop_check.py"
    spec = importlib.util.spec_from_file_location("stop_check", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("ruff_code", "format_code", "diff_code", "cached_diff_code"),
    [
        (0, 0, 0, 0),
        (1, 0, 0, 0),
        (0, 1, 0, 0),
        (0, 0, 1, 0),
        (0, 0, 0, 1),
        (1, 1, 1, 1),
    ],
)
def test_stop_check_verdict(
    stop_check, monkeypatch, capsys, ruff_code, format_code, diff_code, cached_diff_code
):
    run = Mock(
        side_effect=[
            (ruff_code == 0, 'F401 "unused"\n' if ruff_code else ""),
            (format_code == 0, "Would reformat: file.py\n" if format_code else ""),
            (
                diff_code == 0,
                "worktree.py:1: trailing whitespace\n" if diff_code else "",
            ),
            (
                cached_diff_code == 0,
                "index.py:1: trailing whitespace\n" if cached_diff_code else "",
            ),
        ]
    )
    monkeypatch.setattr(stop_check, "_run", run)
    monkeypatch.setattr(stop_check, "_check_i18n_json", lambda: (True, ""))

    stop_check.main()

    verdict = json.loads(capsys.readouterr().out)
    assert [call.args[0] for call in run.call_args_list] == [
        ["uv", "run", "--no-sync", "--python", "3.12", "ruff", "check", "."],
        [
            "uv",
            "run",
            "--no-sync",
            "--python",
            "3.12",
            "ruff",
            "format",
            "--check",
            ".",
        ],
        ["git", "diff", "--check"],
        ["git", "diff", "--cached", "--check"],
    ]
    if not ruff_code and not format_code and not diff_code and not cached_diff_code:
        assert verdict == {"decision": "allow"}
        return
    assert verdict["decision"] == "block"
    assert ('F401 "unused"' in verdict["reason"]) == bool(ruff_code)
    assert ("Would reformat: file.py" in verdict["reason"]) == bool(format_code)
    assert ("worktree.py:1: trailing whitespace" in verdict["reason"]) == bool(
        diff_code
    )
    assert ("index.py:1: trailing whitespace" in verdict["reason"]) == bool(
        cached_diff_code
    )


@pytest.mark.parametrize(
    "error",
    [FileNotFoundError("uv is unavailable"), subprocess.TimeoutExpired("ruff", 60)],
)
def test_stop_check_blocks_execution_errors(stop_check, monkeypatch, capsys, error):
    monkeypatch.setattr(stop_check.subprocess, "run", Mock(side_effect=error))
    monkeypatch.setattr(stop_check, "_check_i18n_json", lambda: (True, ""))

    stop_check.main()

    verdict = json.loads(capsys.readouterr().out)
    assert verdict["decision"] == "block"
    assert str(error) in verdict["reason"]


def test_stop_check_blocks_bad_i18n_json(stop_check, monkeypatch, capsys):
    monkeypatch.setattr(stop_check, "_run", lambda command: (True, ""))
    monkeypatch.setattr(
        stop_check, "_check_i18n_json", lambda: (False, "en.json: invalid JSON")
    )

    stop_check.main()

    verdict = json.loads(capsys.readouterr().out)
    assert verdict["decision"] == "block"
    assert "en.json: invalid JSON" in verdict["reason"]


def test_check_i18n_json_reports_bad_locale(stop_check, tmp_path, monkeypatch):
    locales = tmp_path / "apps" / "omlx-web" / "omlx_web" / "i18n"
    locales.mkdir(parents=True)
    (locales / "en.json").write_text("{}", encoding="utf-8")
    (locales / "fr.json").write_text("{", encoding="utf-8")
    monkeypatch.setattr(stop_check, "ROOT", tmp_path)

    passed, output = stop_check._check_i18n_json()

    assert not passed
    assert "apps/omlx-web/omlx_web/i18n/fr.json" in output
