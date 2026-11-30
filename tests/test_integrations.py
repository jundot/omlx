# SPDX-License-Identifier: Apache-2.0
"""Tests for the integrations module."""

import json
import os
import plistlib
import shlex
import subprocess
import sys
import time
import tomllib
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml

from omlx.integrations import (
    claude_desktop,
    claude_desktop_app,
    get_integration,
    list_integrations,
)
from omlx.integrations.base import IntegrationContext, IntegrationModel
from omlx.integrations.claude import ClaudeCodeIntegration
from omlx.integrations.claude_desktop import (
    PROFILE_ID,
    configure_omlx_gateway,
    is_configured,
    restore,
)
from omlx.integrations.claude_desktop_app import ClaudeDesktopAppIntegration
from omlx.integrations.codex import (
    FALLBACK_INSTRUCTIONS,
    CodexIntegration,
    capture_codex_instructions,
    check_codex_version,
    codex_config_args,
    codex_instructions,
    codex_model_catalog,
    resolve_codex_models,
    write_codex_config,
    write_codex_model_catalog,
)
from omlx.integrations.codex_app import CodexAppIntegration, find_codex_app_bundle
from omlx.integrations.copilot import CopilotIntegration, copilot_provider_config
from omlx.integrations.dsh import (
    DshConfigShapeError,
    DshIntegration,
    find_dsh_app_bundle,
    write_credentials_ref,
    write_dsh_patch,
)
from omlx.integrations.hermes import HermesIntegration
from omlx.integrations.openclaw import OpenClawIntegration
from omlx.integrations.opencode import OpenCodeIntegration, opencode_provider_config
from omlx.integrations.pi import PiIntegration, _get_agent_dir
from omlx.integrations.vibe import VibeIntegration


def ctx(**overrides) -> IntegrationContext:
    defaults = {
        "host": "127.0.0.1",
        "port": 8000,
        "api_key": "",
        "model": "",
    }
    defaults.update(overrides)
    return IntegrationContext(**defaults)


class TestIntegrationRegistry:
    def test_registry_and_listing_do_not_import_inference_dependencies(self):
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                """
import importlib.abc
import sys
from types import SimpleNamespace

class NoInferenceImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in ("omlx.model_discovery", "mlx_audio"):
            raise ImportError(f"Unexpected inference dependency: {fullname}")

sys.meta_path.insert(0, NoInferenceImports())
from omlx.integrations import list_integrations
assert {"codex_app", "vibe"} <= {entry.name for entry in list_integrations()}
from omlx.cli import launch_command
launch_command(SimpleNamespace(tool="list"))
""",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode == 0, result.stderr
        assert "Available integrations:" in result.stdout
        assert "codex_app" in result.stdout

    def test_list_integrations(self):
        integrations = list_integrations()
        assert len(integrations) == 11
        names = {i.name for i in integrations}
        assert names == {
            "claude",
            "claude_desktop",
            "codex",
            "codex_app",
            "copilot",
            "opencode",
            "openclaw",
            "hermes",
            "pi",
            "vibe",
            "dsh",
        }

    def test_get_integration(self):
        assert get_integration("claude") is not None
        assert get_integration("claude_desktop") is not None
        assert get_integration("codex") is not None
        assert get_integration("codex_app") is not None
        assert get_integration("copilot") is not None
        assert get_integration("opencode") is not None
        assert get_integration("openclaw") is not None
        assert get_integration("hermes") is not None
        assert get_integration("pi") is not None
        assert get_integration("vibe") is not None
        assert get_integration("dsh") is not None
        assert get_integration("nonexistent") is None


class TestIntegrationContextBaseUrl:
    def test_base_url_brackets_bare_ipv6_literal(self):
        assert ctx(host="::1").base_url == "http://[::1]:8000"
        assert ctx(host="[::1]").base_url == "http://[::1]:8000"
        assert ctx(host="192.168.1.100").base_url == "http://192.168.1.100:8000"


class TestIntegrationCommands:
    def test_commands_quote_full_app_cli_prefix(self):
        with patch(
            "omlx.utils.install.get_cli_prefix",
            return_value="/Users/me/My Apps/oMLX.app/Contents/MacOS/omlx-cli",
        ):
            cmd = ClaudeCodeIntegration().get_command(ctx())

        assert (
            cmd == "'/Users/me/My Apps/oMLX.app/Contents/MacOS/omlx-cli' launch claude"
        )


CODEX_STATUS = {
    "qwen3.5": {"id": "qwen3.5", "model_type": "llm", "max_context_window": 32768}
}


@pytest.fixture
def codex_probe():
    """Stand in for the Codex probes so no real codex runs."""
    with (
        patch(
            "omlx.integrations.codex.capture_codex_instructions",
            return_value="codex built-in instructions",
        ) as probe,
        patch("omlx.integrations.codex.check_codex_version"),
        patch("omlx.integrations.codex_app.check_codex_version"),
    ):
        yield probe


def write_fake_codex(path: Path, body: str, interpreter: str = sys.executable) -> str:
    path.write_text(f"#!{interpreter}\n{body}")
    path.chmod(0o755)
    return str(path)


class TestCodexIntegration:
    def test_get_command(self):
        codex = CodexIntegration()
        cmd = codex.get_command(ctx(port=8000, api_key="test-key", model="qwen3.5"))
        assert "omlx launch codex" in cmd
        assert "--model qwen3.5" in cmd

    def test_get_command_no_model(self):
        codex = CodexIntegration()
        cmd = codex.get_command(ctx(port=8000, api_key="", model=""))
        assert cmd.endswith("launch codex")

    def test_config_args_use_process_scoped_provider(self, tmp_path):
        catalog = tmp_path / "omlx-models.json"
        args = codex_config_args(
            ctx(
                host="192.168.1.100",
                port=9000,
                model="deepseek-v3.1",
                context_window=240_000,
            ),
            catalog,
        )

        assert 'model_provider="omlx"' in args
        assert 'model_providers.omlx.base_url="http://192.168.1.100:9000/v1"' in args
        assert 'model_providers.omlx.env_key="OMLX_API_KEY"' in args
        assert f'model_catalog_json="{catalog}"' in args
        assert not any("model_context_window" in arg for arg in args)

    def test_catalog_uses_served_ids_limits_and_effort_levels(self):
        status = {
            "qwen-vl-raw": {
                "model_alias": "qwen-vl",
                "model_type": "vlm",
                "max_context_window": 65536,
                "reasoning_levels": ["off", "on"],
            },
            "dsv41": {
                "model_type": "llm",
                "reasoning_levels": ["off", "low", "high", "max"],
            },
        }
        status["qwen-vl"] = status["qwen-vl-raw"]
        c = ctx(models_status_map=status, default_model="qwen-vl-raw")

        model_ids, start = resolve_codex_models(c)
        entries = codex_model_catalog(c, model_ids, "instructions")["models"]

        assert start == "qwen-vl"
        assert entries[0]["context_window"] == 65536
        assert entries[0]["input_modalities"] == ["text", "image"]
        assert {
            e["slug"]: [lvl["effort"] for lvl in e["supported_reasoning_levels"]]
            for e in entries
        } == {
            "qwen-vl": ["low", "medium", "high"],
            "dsv41": ["low", "high", "max"],
        }

    @pytest.mark.parametrize(
        ("model", "default", "expected"),
        [
            ("qwen-vl-raw", "", "qwen-vl"),  # saved raw id of an aliased model
            ("bge-m3", "gpt-oss", "gpt-oss"),  # not a chat model
            ("", "bge-m3", "qwen-vl"),  # server default is not a chat model
        ],
    )
    def test_start_model_is_a_served_chat_model(self, model, default, expected):
        status = {
            "qwen-vl-raw": {"model_alias": "qwen-vl", "model_type": "vlm"},
            "gpt-oss": {"model_type": "llm"},
            "bge-m3": {"model_type": "embedding"},
        }
        status["qwen-vl"] = status["qwen-vl-raw"]
        c = ctx(model=model, default_model=default, models_status_map=status)

        assert resolve_codex_models(c)[1] == expected

    @pytest.mark.parametrize(
        ("version", "exits"),
        [("codex-cli 0.147.0", True), ("codex-cli 0.154.0-alpha.6.2", False)],
    )
    def test_old_codex_stops_before_the_catalog(self, tmp_path, version, exits):
        codex_bin = write_fake_codex(tmp_path / "codex", f"print({version!r})\n")

        if exits:
            with pytest.raises(SystemExit):
                check_codex_version(codex_bin)
        else:
            check_codex_version(codex_bin)

    def test_capture_kills_the_whole_codex_process_group(self, tmp_path):
        pid_file = tmp_path / "child.pid"
        # Like the npm shim: a parent that never posts, with a native child.
        # A shell script rather than a Python one: the probe's 1 s timeout would
        # otherwise race the interpreter's start-up on a loaded runner, and the
        # pid file would never be written.
        codex_bin = write_fake_codex(
            tmp_path / "codex",
            f"sleep 60 &\necho $! > {shlex.quote(str(pid_file))}\nsleep 60\n",
            interpreter="/bin/sh",
        )

        with patch("omlx.integrations.codex._PROBE_TIMEOUT_SECONDS", 1.0):
            assert capture_codex_instructions(codex_bin, dict(os.environ)) is None

        child_pid = int(pid_file.read_text())
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            try:
                os.kill(child_pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.05)
        else:
            pytest.fail("the native codex child outlived the probe")

    def test_capture_reads_instructions_from_isolated_codex_run(self, tmp_path):
        codex_bin = write_fake_codex(
            tmp_path / "codex",
            "import json, os, sys, urllib.request\n"
            "assert sys.stdin.read() == ''\n"
            "assert os.listdir(os.environ['CODEX_HOME']) == []\n"
            "url = next(a.split('=', 1)[1] for a in sys.argv"
            " if a.startswith('model_providers.omlx.base_url='))\n"
            "body = json.dumps({'instructions': 'built-in'}).encode()\n"
            "req = urllib.request.Request(json.loads(url) + '/responses', body)\n"
            "try:\n"
            "    urllib.request.urlopen(req)\n"
            "except urllib.error.HTTPError:\n"
            "    sys.exit(1)\n",
        )

        assert capture_codex_instructions(codex_bin, dict(os.environ)) == "built-in"

    def test_instructions_fall_back_when_codex_sends_nothing(self, tmp_path, capsys):
        codex_bin = write_fake_codex(tmp_path / "codex", "raise SystemExit(2)\n")

        assert codex_instructions(codex_bin, dict(os.environ)) == FALLBACK_INSTRUCTIONS
        assert "Warning: could not read the built-in instructions" in (
            capsys.readouterr().out
        )

    def test_configure_does_not_write_codex_config(self):
        with patch("omlx.integrations.codex.write_codex_config") as writer:
            CodexIntegration().configure(ctx(port=8000, model="new-model"))

        writer.assert_not_called()

    def test_type(self):
        codex = CodexIntegration()
        assert codex.type == "env_var"
        assert codex.display_name == "Codex"

    @pytest.mark.usefixtures("codex_probe")
    def test_launch_forwards_extra_args(self, tmp_path):
        codex = CodexIntegration()
        captured = {}

        def fake_execvpe(binary, argv, env):
            captured["argv"] = argv
            captured["env"] = env

        base_env = {
            "PATH": "/usr/bin",
            "PYTHONHOME": "/bundle/python",
            "PYTHONPATH": "/bundle/lib",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        with (
            patch("omlx.integrations.codex.write_codex_config") as writer,
            patch(
                "omlx.integrations.codex.CODEX_CONFIG_PATH", tmp_path / "config.toml"
            ),
            patch("omlx.integrations.codex.os.environ", base_env),
            patch("omlx.integrations.codex.os.execvpe", side_effect=fake_execvpe),
            patch("omlx.integrations.codex.shutil.which", return_value="/bin/codex"),
            patch(
                "omlx.integrations.codex.CODEX_CONFIG_PATH", tmp_path / "config.toml"
            ),
        ):
            codex.launch(
                ctx(
                    port=8000,
                    api_key="key",
                    model="qwen3.5",
                    extra_args=("--yolo",),
                    models_status_map=CODEX_STATUS,
                )
            )

        assert captured["argv"][-3:] == ["-m", "qwen3.5", "--yolo"]
        assert 'model_provider="omlx"' in captured["argv"]
        (catalog_path,) = tmp_path.glob("omlx-codex-models-*.json")
        assert f'model_catalog_json="{catalog_path}"' in captured["argv"]
        catalog = json.loads(catalog_path.read_text())
        assert catalog["models"][0]["base_instructions"] == (
            "codex built-in instructions"
        )
        assert captured["env"]["OMLX_API_KEY"] == "key"
        assert "PYTHONHOME" not in captured["env"]
        assert "PYTHONPATH" not in captured["env"]
        assert "PYTHONDONTWRITEBYTECODE" not in captured["env"]
        writer.assert_not_called()
        assert not (tmp_path / "config.toml").exists()
        catalog_arg = next(
            arg for arg in captured["argv"] if arg.startswith("model_catalog_json=")
        )
        catalog = json.loads(Path(json.loads(catalog_arg.split("=", 1)[1])).read_text())
        assert catalog["models"][0]["slug"] == "qwen3.5"


class TestCodexModelCatalog:
    @pytest.mark.parametrize("enabled", [False, True])
    def test_tool_search_capability_follows_server_metadata(self, enabled):
        catalog = codex_model_catalog(
            ctx(
                model="local-model",
                models_status_map={"local-model": {"responses_tool_search": enabled}},
            )
        )
        assert catalog["models"][0]["supports_search_tool"] is enabled

    def test_preserves_ids_and_per_model_capabilities(self):
        catalog = codex_model_catalog(
            ctx(
                model="vision-alias",
                context_window=999999,
                reasoning=True,
                models=(
                    IntegrationModel("small-text", 8192, "llm", False),
                    IntegrationModel("vision-alias", 131072, "vlm", True),
                    IntegrationModel("embedding", 1024, "embedding"),
                    IntegrationModel("audio", 1024, "stt"),
                ),
            )
        )
        models = catalog["models"]
        assert [model["slug"] for model in models] == ["vision-alias", "small-text"]
        assert [model["priority"] for model in models] == [0, 1]
        assert models[0]["context_window"] == 131072
        assert models[0]["input_modalities"] == ["text", "image"]
        assert models[0]["default_reasoning_level"] == "high"
        assert [
            level["effort"] for level in models[0]["supported_reasoning_levels"]
        ] == ["low", "medium", "high"]
        assert models[1]["context_window"] == 8192
        assert models[1]["input_modalities"] == ["text"]
        assert [
            level["effort"] for level in models[1]["supported_reasoning_levels"]
        ] == ["low", "medium", "high"]
        assert models[1]["default_reasoning_level"] is None
        assert models[1]["truncation_policy"]["limit"] == 2048
        assert all(model["base_instructions"] for model in models)
        assert all(not model["prefer_websockets"] for model in models)

    def test_context_and_compaction_limits_follow_each_served_model(self):
        catalog = codex_model_catalog(
            ctx(
                model="flash-next",
                context_window=262144,
                models=(
                    IntegrationModel("flash-next", 262144, "llm"),
                    IntegrationModel("small", 8192, "llm"),
                ),
                models_status_map={
                    "flash-next": {
                        "model_context_length": 262144,
                        "max_context_window": 204800,
                    },
                },
            ),
            ["flash-next", "small"],
        )

        assert [
            (
                model["slug"],
                model["context_window"],
                model["max_context_window"],
                model["auto_compact_token_limit"],
            )
            for model in catalog["models"]
        ] == [
            ("flash-next", 204800, 204800, 184320),
            ("small", 8192, 8192, 7372),
        ]

    @pytest.mark.parametrize("status", [{}, {"max_context_window": None}])
    def test_selected_model_context_survives_catalog_reconstruction(self, status):
        catalog = codex_model_catalog(
            ctx(
                model="flash-next",
                context_window=204800,
                models_status_map={"flash-next": status},
            ),
            ["flash-next", "unknown"],
        )

        assert [model["context_window"] for model in catalog["models"]] == [
            204800,
            32768,
        ]

    @pytest.mark.parametrize("listed", [True, False])
    @pytest.mark.parametrize("reasoning", [True, False, None])
    def test_models_without_native_efforts_advertise_compatibility_levels(
        self, listed, reasoning
    ):
        metadata = {"reasoning": reasoning}
        model = codex_model_catalog(
            ctx(
                model="custom-alias",
                models=(
                    (IntegrationModel("custom-alias", **metadata),) if listed else ()
                ),
                **metadata,
            )
        )["models"][0]

        assert [level["effort"] for level in model["supported_reasoning_levels"]] == [
            "low",
            "medium",
            "high",
        ]
        assert all(
            "ignored by templates without effort controls" in level["description"]
            for level in model["supported_reasoning_levels"]
        )
        assert model["default_reasoning_level"] == ("high" if reasoning else None)

    @pytest.mark.parametrize(
        "selected",
        ["Qwen3.5-9B-oQ4e-mtp", "Qwen3.8-Flash-Next-oQ4e-mtp"],
    )
    def test_desktop_title_fallback_prefers_launch_default_over_other_models(
        self, selected
    ):
        catalog = codex_model_catalog(
            ctx(
                model=selected,
                models=(
                    IntegrationModel(
                        "Qwen3.8-Flash-Next-oQ4e-mtp",
                        reasoning=True,
                        reasoning_effort_options=("low", "medium", "xhigh"),
                        reasoning_effort_default="xhigh",
                    ),
                    IntegrationModel("Qwen3.6-35B-A3B-oQ6e-mtp", reasoning=True),
                    IntegrationModel("Qwen3.5-9B-oQ4e-mtp", reasoning=True),
                ),
            )
        )

        # Codex Desktop filters low-effort candidates before preferring the
        # catalog default (priority zero), then falls back to the first match.
        candidates = [
            model
            for model in catalog["models"]
            if any(
                level["effort"] == "low"
                for level in model["supported_reasoning_levels"]
            )
        ]
        title_model = next(
            (model for model in candidates if model["priority"] == 0), candidates[0]
        )
        assert title_model["slug"] == selected
        assert len(catalog["models"]) == 3

    @pytest.mark.parametrize("listed", [True, False])
    def test_qwen_native_efforts_default_to_medium(self, listed):
        metadata = {
            "reasoning": True,
            "reasoning_effort_options": ("xhigh", "medium", "low"),
            "reasoning_effort_default": "xhigh",
        }
        catalog = codex_model_catalog(
            ctx(
                model="custom-alias",
                models=(IntegrationModel("custom-alias", **metadata),)
                if listed
                else (),
                **metadata,
            )
        )
        model = catalog["models"][0]
        assert model["default_reasoning_level"] == "medium"
        assert [level["effort"] for level in model["supported_reasoning_levels"]] == [
            "low",
            "medium",
            "xhigh",
        ]

    @pytest.mark.parametrize("default,expected", [("low", "low"), ("bogus", "low")])
    def test_native_default_without_medium_and_unknown_values(self, default, expected):
        model = codex_model_catalog(
            ctx(
                model="alias",
                reasoning=True,
                reasoning_effort_options=("low", "ultra", "custom", "low"),
                reasoning_effort_default=default,
            )
        )["models"][0]
        assert model["default_reasoning_level"] == expected
        assert [level["effort"] for level in model["supported_reasoning_levels"]] == [
            "low",
            "ultra",
        ]

    def test_disabled_thinking_does_not_advertise_effort(self):
        model = codex_model_catalog(
            ctx(
                model="alias",
                reasoning=False,
                reasoning_effort_options=("low", "medium", "xhigh"),
                reasoning_effort_default="xhigh",
            )
        )["models"][0]
        assert model["supported_reasoning_levels"] == []
        assert model["default_reasoning_level"] is None

    @pytest.mark.parametrize(
        "status",
        [
            {"model_type": "llm", "is_helper": True},
            {"model_type": "vlm", "config_model_type": "embedding_gemma2"},
            {"model_type": "llm", "config_model_type": "qwen3_5_mtp"},
            {"model_type": "embedding"},
            {"model_type": "llm", "engine_type": "reranker"},
        ],
    )
    @pytest.mark.parametrize("listed", [False, True])
    def test_status_excludes_non_chat_models_even_when_selected(self, status, listed):
        assert codex_model_catalog(
            ctx(
                model="alias",
                models=(IntegrationModel("alias", model_type="vlm"),) if listed else (),
                models_status_map={"alias": status},
            )
        ) == {"models": []}

    def test_explicit_non_chat_model_is_not_added(self):
        assert codex_model_catalog(ctx(model="embedding", model_type="embedding")) == {
            "models": []
        }

    @pytest.mark.parametrize("context_window", [None, 0, -1])
    def test_unknown_or_invalid_context_uses_fallback(self, context_window):
        catalog = codex_model_catalog(ctx(model="model", context_window=context_window))
        assert catalog["models"][0]["context_window"] == 32768

    def test_explicit_model_is_included_when_listing_is_unavailable(self):
        catalog = codex_model_catalog(ctx(model="deepseek-r1", context_window=65536))
        assert len(catalog["models"]) == 1
        model = catalog["models"][0]
        assert model["slug"] == "deepseek-r1"
        assert model["context_window"] == 65536
        assert model["default_reasoning_level"] == "high"

    def test_metadata_overrides_reasoning_name_heuristic(self):
        catalog = codex_model_catalog(ctx(model="deepseek-r1", reasoning=False))
        assert [
            level["effort"]
            for level in catalog["models"][0]["supported_reasoning_levels"]
        ] == ["low", "medium", "high"]
        assert catalog["models"][0]["default_reasoning_level"] is None
        assert catalog["models"][0]["context_window"] == 32768
        assert catalog["models"][0]["input_modalities"] == ["text"]

    def test_catalog_overrides_do_not_freeze_model_settings(self, tmp_path):
        path = tmp_path / "catalog.json"
        args = codex_config_args(
            ctx(model="thinking", reasoning=True, context_window=4096), path
        )
        assert f"model_catalog_json={json.dumps(str(path))}" in args
        assert not any(arg.startswith("model_context_window=") for arg in args)
        assert not any(arg.startswith("model_reasoning_effort=") for arg in args)
        assert 'model_providers.omlx.wire_api="responses"' in args
        assert "model_providers.omlx.supports_websockets=false" in args

    def test_catalog_refreshes_without_replacing_other_catalogs(self, tmp_path):
        config_path = tmp_path / "config.toml"
        other_catalog = tmp_path / "my-models.json"
        other_catalog.write_text("user-owned")
        path = write_codex_model_catalog(
            config_path.parent, "codex", ctx(model="old"), ["old"], "instructions"
        )
        new_path = write_codex_model_catalog(
            config_path.parent, "codex", ctx(model="new"), ["new"], "instructions"
        )
        assert path == new_path
        assert json.loads(path.read_text())["models"][0]["slug"] == "new"
        assert other_catalog.read_text() == "user-owned"
        assert not config_path.exists()
        assert (
            write_codex_model_catalog(
                config_path.parent,
                "codex",
                ctx(port=9000, model="other"),
                ["other"],
                "instructions",
            )
            != path
        )


class TestCodexConfigWriter:
    """Keep coverage for the config writer used by Codex App."""

    def test_writes_provider_config(self, tmp_path):
        config_path = tmp_path / "config.toml"

        write_codex_config(
            config_path,
            ctx(
                host="192.168.1.100",
                port=9000,
                api_key="test-key",
                model="qwen3.5",
            ),
            tmp_path / "omlx-models.json",
        )

        content = config_path.read_text()
        assert 'model = "qwen3.5"' in content
        assert 'model_provider = "omlx"' in content
        assert f'model_catalog_json = "{tmp_path / "omlx-models.json"}"' in content
        assert 'base_url = "http://192.168.1.100:9000/v1"' in content
        assert 'env_key = "OMLX_API_KEY"' in content

    def test_writes_catalog_and_clears_global_model_overrides(self, tmp_path):
        config_path = tmp_path / "config.toml"
        config_path.write_text(
            "model_context_window = 999999\n"
            'model_reasoning_effort = "high"\n'
            'model_reasoning_summary = "auto"\n'
            "model_supports_reasoning_summaries = true\n"
            'approval_policy = "on-request"\n'
            "[model_providers.other]\n"
            'name = "Other"\n'
        )
        write_codex_config(
            config_path,
            ctx(
                model='model "with quotes"',
                models=(IntegrationModel('model "with quotes"', 8192, "llm", False),),
            ),
        )
        config = tomllib.loads(config_path.read_text())
        assert config["model"] == 'model "with quotes"'
        assert config["approval_policy"] == "on-request"
        assert config["model_providers"]["other"]["name"] == "Other"
        assert "model_context_window" not in config
        assert "model_auto_compact_token_limit" not in config
        assert "model_reasoning_effort" not in config
        assert "model_reasoning_summary" not in config
        assert "model_supports_reasoning_summaries" not in config
        models = json.loads(Path(config["model_catalog_json"]).read_text())["models"]
        assert models[0]["context_window"] == 8192
        assert config["model_providers"]["omlx"]["wire_api"] == "responses"
        assert config["model_providers"]["omlx"]["supports_websockets"] is False

    def test_preserves_user_compaction_settings_across_reconfiguration(self, tmp_path):
        config_path = tmp_path / "config.toml"
        compaction_settings = (
            "model_auto_compact_token_limit = 200000 # user safety margin\n"
            "model_post_turn_compact_threshold_percent = 80\n"
        )
        config_path.write_text(
            compaction_settings + '[model_providers.other]\nname = "Other"\n'
        )

        for model, context_window in (("first", 262144), ("second", 204800)):
            write_codex_config(
                config_path,
                ctx(
                    model=model,
                    models=(IntegrationModel(model, context_window, "llm"),),
                ),
            )

            content = config_path.read_text()
            config = tomllib.loads(content)
            assert compaction_settings in content
            assert config["model_auto_compact_token_limit"] == 200000
            assert config["model_post_turn_compact_threshold_percent"] == 80
            assert config["model_providers"]["other"]["name"] == "Other"
            catalog = json.loads(Path(config["model_catalog_json"]).read_text())
            assert catalog["models"][0]["context_window"] == context_window
            assert catalog["models"][0]["max_context_window"] == context_window
            assert (
                catalog["models"][0]["auto_compact_token_limit"]
                == context_window * 9 // 10
            )

    def test_backup_failure_does_not_overwrite_config(self, tmp_path):
        config_path = tmp_path / "config.toml"
        config_path.write_text('model = "old"\n')
        with (
            patch(
                "omlx.integrations.codex.shutil.copy2", side_effect=OSError("read-only")
            ),
            pytest.raises(OSError, match="read-only"),
        ):
            write_codex_config(config_path, ctx(model="new"))
        assert config_path.read_text() == 'model = "old"\n'

    def test_replaces_provider_subtables_and_commented_header(self, tmp_path):
        config_path = tmp_path / "config.toml"
        config_path.write_text(
            "[model_providers.omlx] # old provider\n"
            'name = "Old"\n'
            "[model_providers.omlx.http_headers]\n"
            'old_header = "old"\n'
            "[model_providers.other] # keep\n"
            'name = "Other"\n'
        )
        write_codex_config(config_path, ctx(model="new"))
        providers = tomllib.loads(config_path.read_text())["model_providers"]
        assert providers["omlx"]["name"] == "oMLX"
        assert "http_headers" not in providers["omlx"]
        assert providers["other"]["name"] == "Other"

    def test_invalid_config_is_not_overwritten(self, tmp_path):
        config_path = tmp_path / "config.toml"
        config_path.write_text('model = "unterminated\n')
        with pytest.raises(tomllib.TOMLDecodeError):
            write_codex_config(config_path, ctx(model="new"))
        assert config_path.read_text() == 'model = "unterminated\n'
        assert not list(tmp_path.glob("omlx-models-*.json"))

    def test_creates_backup(self, tmp_path):
        config_path = tmp_path / "config.toml"
        config_path.write_text('model = "old"')

        write_codex_config(
            config_path, ctx(port=8000, model="new"), tmp_path / "c.json"
        )

        backups = list(tmp_path.glob("config.*.bak"))
        assert len(backups) == 1
        assert backups[0].read_text() == 'model = "old"'

    def test_preserves_existing_sections(self, tmp_path):
        config_path = tmp_path / "config.toml"
        config_path.write_text(
            'model = "old-model"\n'
            'other_key = "value"\n'
            "\n"
            "[agents]\n"
            "max_concurrent_threads_per_session = 4\n"
            "\n"
            "[model_providers.omlx]\n"
            'name = "old-omlx"\n'
        )

        write_codex_config(
            config_path, ctx(port=8000, model="new-model"), tmp_path / "c.json"
        )

        content = config_path.read_text()
        assert 'model = "new-model"' in content
        assert 'other_key = "value"' in content
        assert "[agents]" in content
        assert "max_concurrent_threads_per_session = 4" in content
        assert 'name = "oMLX"' in content
        assert "old-omlx" not in content

    def test_clears_stale_reasoning_effort(self, tmp_path):
        config_path = tmp_path / "config.toml"
        config_path.write_text(
            'model = "old-thinking-model"\n'
            'model_provider = "omlx"\n'
            'model_reasoning_effort = "high"\n'
        )

        write_codex_config(
            config_path,
            ctx(port=8000, model="llama-3.1-8b", reasoning=False),
            tmp_path / "c.json",
        )

        content = config_path.read_text()
        assert 'model = "llama-3.1-8b"' in content
        assert "model_reasoning_effort" not in content


def make_app_bundle(
    root: Path,
    name: str,
    bundle_id: str,
    with_cli: bool = True,
    cli_path: str = "codex",
) -> Path:
    """Create a fake macOS app bundle with an Info.plist and optional CLI."""
    contents = root / name / "Contents"
    contents.mkdir(parents=True)
    with (contents / "Info.plist").open("wb") as f:
        plistlib.dump({"CFBundleIdentifier": bundle_id}, f)
    if with_cli:
        cli = contents / "Resources" / cli_path
        cli.parent.mkdir(parents=True)
        cli.write_text("#!/bin/sh\n")
        cli.chmod(0o755)
    return root / name


class TestCodexAppIntegration:
    def test_get_command(self):
        codex_app = CodexAppIntegration()
        cmd = codex_app.get_command(ctx(port=8000, api_key="key", model="qwen3.5"))
        assert "omlx launch codex_app" in cmd
        assert "--model qwen3.5" in cmd

    def test_configure(self, tmp_path, codex_probe):
        codex_app = CodexAppIntegration()
        config_path = tmp_path / "codex" / "config.toml"
        bundled = "/Applications/ChatGPT.app/Contents/Resources/codex"
        with (
            patch.object(CodexAppIntegration, "CONFIG_PATH", config_path),
            patch(
                "omlx.integrations.codex_app.bundled_codex_binary",
                return_value=bundled,
            ),
        ):
            codex_app.configure(
                ctx(
                    port=8000,
                    api_key="test-key",
                    default_model="qwen3.5",
                    models_status_map=CODEX_STATUS,
                )
            )

        assert codex_probe.call_args.args[0] == bundled
        (catalog_path,) = config_path.parent.glob("omlx-codex-app-models-*.json")
        assert config_path.exists()
        content = config_path.read_text()
        assert 'model = "qwen3.5"' in content
        assert f'model_catalog_json = "{catalog_path}"' in content
        assert 'model_provider = "omlx"' in content
        assert 'base_url = "http://127.0.0.1:8000/v1"' in content
        assert 'env_key = "OMLX_API_KEY"' in content

    @pytest.mark.usefixtures("codex_probe")
    def test_launch_app(self, tmp_path):
        codex_app = CodexAppIntegration()
        config_path = tmp_path / "codex" / "config.toml"
        captured = {}

        def fake_execvpe(binary, argv, env):
            captured["argv"] = argv
            captured["env"] = env

        base_env = {
            "PATH": "/usr/bin",
            "PYTHONHOME": "/bundle/python",
            "PYTHONPATH": "/bundle/lib",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        with (
            patch.object(CodexAppIntegration, "CONFIG_PATH", config_path),
            patch("omlx.integrations.codex_app.os.environ", base_env),
            patch("omlx.integrations.codex_app.os.execvpe", side_effect=fake_execvpe),
            patch(
                "omlx.integrations.codex_app.resolve_codex_binary",
                return_value="/opt/homebrew/bin/codex",
            ),
        ):
            codex_app.launch(
                ctx(
                    port=8000,
                    api_key="key",
                    model="qwen3.5",
                    extra_args=(),
                    models_status_map=CODEX_STATUS,
                )
            )

        # Codex App should launch with "app" subcommand, not "-m <model>"
        assert captured["argv"] == ["/opt/homebrew/bin/codex", "app"]
        assert captured["env"]["OMLX_API_KEY"] == "key"
        assert "PYTHONHOME" not in captured["env"]
        assert "PYTHONPATH" not in captured["env"]
        assert "PYTHONDONTWRITEBYTECODE" not in captured["env"]

    def test_is_installed_with_app_bundle_only(self, tmp_path):
        # DMG-only install: no codex CLI on PATH, old bundle folder name
        bundle = make_app_bundle(tmp_path, "Codex.app", "com.openai.codex")
        with (
            patch("omlx.integrations.codex_app.shutil.which", return_value=None),
            patch("omlx.integrations.codex_app._APP_BUNDLE_ROOTS", (tmp_path,)),
        ):
            assert find_codex_app_bundle() == bundle
            assert CodexAppIntegration().is_installed()

    def test_is_installed_with_renamed_chatgpt_bundle(self, tmp_path):
        # Post-rename fresh install: ChatGPT.app folder, codex bundle id
        make_app_bundle(tmp_path, "ChatGPT.app", "com.openai.codex")
        with (
            patch("omlx.integrations.codex_app.shutil.which", return_value=None),
            patch("omlx.integrations.codex_app._APP_BUNDLE_ROOTS", (tmp_path,)),
        ):
            assert CodexAppIntegration().is_installed()

    def test_legacy_chatgpt_chat_app_not_matched(self, tmp_path):
        # The old ChatGPT chat app has a different bundle id and no codex CLI
        make_app_bundle(tmp_path, "ChatGPT.app", "com.openai.chat")
        with (
            patch("omlx.integrations.codex_app.shutil.which", return_value=None),
            patch("omlx.integrations.codex_app._APP_BUNDLE_ROOTS", (tmp_path,)),
        ):
            assert find_codex_app_bundle() is None
            assert not CodexAppIntegration().is_installed()

    def test_not_installed_without_cli_or_bundle(self, tmp_path):
        with (
            patch("omlx.integrations.codex_app.shutil.which", return_value=None),
            patch("omlx.integrations.codex_app._APP_BUNDLE_ROOTS", (tmp_path,)),
        ):
            assert not CodexAppIntegration().is_installed()

    @pytest.mark.usefixtures("codex_probe")
    @pytest.mark.parametrize(
        "cli_path", ["codex", "codex-cli/CodexCLI.app/Contents/MacOS/codex"]
    )
    def test_launch_falls_back_to_bundled_cli(self, tmp_path, cli_path):
        bundle = make_app_bundle(
            tmp_path, "Codex.app", "com.openai.codex", cli_path=cli_path
        )
        config_path = tmp_path / "codex" / "config.toml"
        captured = {}

        def fake_execvpe(binary, argv, env):
            captured["binary"] = binary
            captured["argv"] = argv

        with (
            patch.object(CodexAppIntegration, "CONFIG_PATH", config_path),
            patch("omlx.integrations.codex_app.shutil.which", return_value=None),
            patch("omlx.integrations.codex_app._APP_BUNDLE_ROOTS", (tmp_path,)),
            patch("omlx.integrations.codex_app.os.execvpe", side_effect=fake_execvpe),
        ):
            CodexAppIntegration().launch(
                ctx(port=8000, api_key="key", model="q", models_status_map=CODEX_STATUS)
            )

        bundled = str(bundle / "Contents" / "Resources" / cli_path)
        assert captured["binary"] == bundled
        assert captured["argv"] == [bundled, "app"]

    def test_type(self):
        codex_app = CodexAppIntegration()
        assert codex_app.type == "config_file"
        assert codex_app.display_name == "Codex App"
        assert codex_app.name == "codex_app"


class TestOpenCodeIntegration:
    @pytest.fixture
    def opencode_v2(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            OpenCodeIntegration, "CONFIG_PATH", tmp_path / "opencode.json"
        )
        monkeypatch.setattr("omlx.integrations.opencode._major_version", lambda: 2)
        return OpenCodeIntegration()

    def test_get_command(self):
        assert "--model qwen" in OpenCodeIntegration().get_command(ctx(model="qwen"))

    @pytest.mark.parametrize("reported_audio", [None, True, False])
    def test_warns_when_running_server_lacks_audio_metadata(
        self, opencode_v2, capsys, reported_audio
    ):
        status = {"model_type": "vlm"}
        if reported_audio is not None:
            status["supports_audio_input"] = reported_audio
        context = ctx(
            model="gemma",
            models=(IntegrationModel(id="gemma", model_type="vlm"),),
            models_status_map={"gemma": status},
        )
        opencode_v2.configure(context)
        warning = "updating the launcher alone is not enough"
        assert (warning in capsys.readouterr().out) is (reported_audio is None)

    @pytest.mark.parametrize("audio_input", [True, False, None, "true"])
    @pytest.mark.parametrize("listed", [True, False])
    def test_audio_input_capability(self, audio_input, listed):
        context = ctx(
            model="omni",
            model_type="vlm",
            models=(IntegrationModel(id="omni", model_type="vlm"),) if listed else (),
            models_status_map={"omni": {"supports_audio_input": audio_input}},
        )
        provider = opencode_provider_config(context)
        inputs = provider["models"]["omni"]["capabilities"]["input"]
        assert inputs == ["text", "image"] + (["audio"] if audio_input is True else [])
        assert provider["models"]["omni"]["capabilities"]["output"] == ["text"]

    @pytest.mark.parametrize("model_type", ["vlm", None])
    @pytest.mark.parametrize("audio_input", [True, False, None])
    @pytest.mark.parametrize("previous_audio", [True, False])
    def test_refresh_audio_input_capability(
        self, tmp_path, opencode_v2, model_type, audio_input, previous_audio
    ):
        path = tmp_path / "opencode.json"
        old_inputs = ["text", "image"] + (["audio"] if previous_audio else [])
        models = {"omni": {"capabilities": {"input": old_inputs}}}
        path.write_text(json.dumps({"providers": {"omlx": {"models": models}}}))
        context = ctx(
            model="omni",
            model_type=model_type,
            models_status_map={"omni": {"supports_audio_input": audio_input}},
        )
        opencode_v2.configure(context)
        first = path.read_text()
        opencode_v2.configure(context)
        assert path.read_text() == first
        model = json.loads(first)["providers"]["omlx"]["models"]["omni"]
        expected_audio = previous_audio if audio_input is None else audio_input
        assert model["capabilities"]["input"] == ["text", "image"] + (
            ["audio"] if expected_audio else []
        )

    def test_v2_catalog_and_preservation(self, tmp_path):
        path = tmp_path / "opencode.jsonc"
        original = """{
  // keep this comment
  "providers": {
    "other": {"name": "Other"},
    "omlx": {
      "custom": true, // keep provider comment
      "settings": {"timeout": 100},
      "models": {
        "manual": {
          "name": "manual", "modelID": "vision",
          "capabilities": {"input": ["text"], "output": ["text"], "tools": true},
        },
        "manual-direct": {
          "name": "manual-direct",
          "capabilities": {"input": ["text"], "output": ["text"], "tools": true},
          "settings": {"baseURL": "https://example.invalid/v1"},
        },
        "manual-video": {"type": "video", "package": "file:///video-adapter.mjs"},
        "vision": {"custom": 7},
      },
    },
  },
  "model": "other/model",
}
"""
        path.write_text(original)
        models = (
            IntegrationModel(id="text", context_window=32768, model_type="llm"),
            IntegrationModel(
                id="vision", context_window=8192, model_type="vlm", reasoning=True
            ),
            IntegrationModel(id="embedding", model_type="embedding"),
            IntegrationModel(id="manual-video", model_type="video"),
        )
        context = ctx(
            model="text",
            models=models,
            models_discovery_succeeded=True,
            models_status_map={"text": {"max_tokens": 2048}},
        )
        with (
            patch.object(OpenCodeIntegration, "CONFIG_PATH", path),
            patch("omlx.integrations.opencode._major_version", return_value=2),
        ):
            OpenCodeIntegration().configure(context)
            result = path.read_text()
            OpenCodeIntegration().configure(context)
        assert path.read_text() == result
        assert "// keep this comment" not in result
        assert "// keep provider comment" not in result
        config = json.loads(result)
        assert result == json.dumps(config, indent=2) + "\n"
        provider = config["providers"]["omlx"]
        assert provider["package"] == "@opencode/ai/providers/openai-compatible"
        assert provider["settings"] == {
            "timeout": 100,
            "baseURL": "http://127.0.0.1:8000/v1",
            "apiKey": "omlx",
        }
        assert config["providers"]["other"] == {"name": "Other"}
        assert provider["custom"] is True
        assert set(provider["models"]) == {
            "manual",
            "manual-direct",
            "manual-video",
            "text",
            "vision",
            "embedding",
        }
        assert provider["models"]["manual-direct"]["settings"] == {
            "baseURL": "https://example.invalid/v1"
        }
        assert provider["models"]["manual-video"] == {
            "type": "video",
            "package": "file:///video-adapter.mjs",
        }
        assert provider["models"]["embedding"]["type"] == "embedding"
        assert provider["models"]["text"]["limit"] == {"context": 32768, "output": 2048}
        assert provider["models"]["vision"]["custom"] == 7
        assert provider["models"]["vision"]["capabilities"]["input"] == [
            "text",
            "image",
        ]
        assert config["model"] == "omlx/text"
        backups = list(tmp_path.glob("opencode.*.bak"))
        assert len(backups) == 1 and backups[0].read_text() == original
        assert path.stat().st_mode & 0o777 == 0o600
        assert backups[0].stat().st_mode & 0o777 == 0o600

    @pytest.mark.parametrize("native_models", [{}, {"native": {}}])
    def test_legacy_settings_are_not_modified(
        self, tmp_path, opencode_v2, native_models
    ):
        path = tmp_path / "opencode.json"
        path.write_text(
            json.dumps(
                {
                    "provider": {"omlx": {"models": {"legacy": {}}}},
                    "providers": {"omlx": {"models": native_models}},
                }
            )
        )
        opencode_v2.configure(
            ctx(
                model="fresh",
                models=(IntegrationModel(id="fresh", model_type="llm"),),
                models_discovery_succeeded=True,
            )
        )
        config = json.loads(path.read_text())
        assert set(config["providers"]["omlx"]["models"]) == set(native_models) | {
            "fresh"
        }
        assert config["provider"]["omlx"]["models"] == {"legacy": {}}

    @pytest.mark.parametrize(
        "original",
        [
            "invalid {",
            "[]",
            '{"providers": []}',
            '{"providers": {"omlx": {"models": null}}}',
            '{"providers": {}, "providers": {}}',
            '{"providers": {"omlx": {}, "omlx": {}}}',
            '{"x": /* unterminated',
            '{"x": NaN}',
            '{"x": Infinity}',
        ],
    )
    def test_invalid_config_is_not_overwritten(self, tmp_path, original):
        path = tmp_path / "opencode.jsonc"
        path.write_text(original)
        with (
            patch.object(OpenCodeIntegration, "CONFIG_PATH", path),
            patch("omlx.integrations.opencode._major_version", return_value=2),
            pytest.raises(ValueError),
        ):
            OpenCodeIntegration().configure(ctx(model="test"))
        assert path.read_text() == original
        assert not list(tmp_path.glob("opencode.*.bak"))

    @pytest.mark.parametrize(
        ("model", "discovered", "listed", "expected_models", "expected_default"),
        [
            ("requested", False, (), {"saved", "requested"}, "omlx/requested"),
            ("requested", True, ("requested",), {"requested"}, "omlx/requested"),
            ("", False, (), {"saved"}, "omlx/saved"),
            ("", True, (), set(), None),
            ("saved", True, (), set(), None),
        ],
    )
    def test_refresh_prunes_generated_models_only_after_successful_discovery(
        self,
        tmp_path,
        opencode_v2,
        model,
        discovered,
        listed,
        expected_models,
        expected_default,
    ):
        path = tmp_path / "opencode.json"
        opencode_v2.configure(
            ctx(
                model="saved",
                models=(IntegrationModel(id="saved", model_type="llm"),),
                models_discovery_succeeded=True,
            )
        )
        opencode_v2.configure(
            ctx(
                model=model,
                models=tuple(
                    IntegrationModel(id=model_id, model_type="llm")
                    for model_id in listed
                ),
                models_discovery_succeeded=discovered,
            )
        )
        config = json.loads(path.read_text())
        assert config.get("model") == expected_default
        assert set(config["providers"]["omlx"]["models"]) == expected_models

    def test_refresh_updates_model_type_and_clears_non_chat_default(
        self, tmp_path, opencode_v2
    ):
        path = tmp_path / "opencode.json"
        opencode_v2.configure(ctx(model="model", context_window=32768, reasoning=True))
        opencode_v2.configure(
            ctx(
                model="model",
                models=(IntegrationModel(id="model", model_type="image"),),
                models_discovery_succeeded=True,
            )
        )
        config = json.loads(path.read_text())
        assert "model" not in config
        assert config["providers"]["omlx"]["models"] == {
            "model": {
                "name": "model",
                "type": "image",
                "package": "@opencode/ai/providers/openai-compatible/images",
                "capabilities": {
                    "input": ["text"],
                    "output": ["image"],
                    "tools": False,
                },
            }
        }

        opencode_v2.configure(ctx(model="model", models_discovery_succeeded=False))
        assert json.loads(path.read_text()) == config

        opencode_v2.configure(
            ctx(
                model="model",
                models=(IntegrationModel(id="model"),),
                models_discovery_succeeded=True,
            )
        )
        assert json.loads(path.read_text()) == config

        opencode_v2.configure(ctx(models_discovery_succeeded=True))
        assert json.loads(path.read_text())["providers"]["omlx"]["models"] == {}

    def test_refresh_retains_realtime_entry_until_support_is_known(
        self, tmp_path, opencode_v2
    ):
        path = tmp_path / "opencode.json"
        models = (IntegrationModel(id="haru", model_type="audio_sts"),)
        opencode_v2.configure(
            ctx(
                models=models,
                models_status_map={"haru": {"realtime_voice": True}},
                models_discovery_succeeded=True,
            )
        )
        original = path.read_text()
        opencode_v2.configure(ctx(models=models, models_discovery_succeeded=True))
        assert path.read_text() == original

        opencode_v2.configure(
            ctx(
                models=models,
                models_status_map={"haru": {"realtime_voice": False}},
                models_discovery_succeeded=True,
            )
        )
        assert json.loads(path.read_text())["providers"]["omlx"]["models"] == {}

    @pytest.mark.parametrize(
        ("window", "max_tokens", "expected_output"),
        [
            (32768, None, 2048),
            (32768, 4096, 4096),
            (32768, 32768, 24576),
            (32768, 65536, 24576),
            (2, None, 1),
            (3, None, 2),
        ],
    )
    def test_model_output_limit_leaves_room_for_input(
        self, window, max_tokens, expected_output
    ):
        context = ctx(
            model="test",
            models=(
                IntegrationModel(id="test", context_window=window, model_type="llm"),
            ),
            max_tokens=max_tokens,
        )
        limit = opencode_provider_config(context)["models"]["test"]["limit"]
        assert limit == {"context": window, "output": expected_output}
        assert (window - expected_output) * 4 >= window

    def test_unusable_context_preserves_existing_limits(
        self, tmp_path, opencode_v2, capsys
    ):
        path = tmp_path / "opencode.json"
        path.write_text(
            '{"providers":{"omlx":{"models":{"test":'
            '{"limit":{"context":100,"output":40}}}}}}'
        )
        opencode_v2.configure(
            ctx(
                model="test",
                models=(IntegrationModel(id="test", context_window=1),),
                models_discovery_succeeded=True,
            )
        )
        limit = json.loads(path.read_text())["providers"]["omlx"]["models"]["test"][
            "limit"
        ]
        assert limit == {"context": 100, "output": 40}
        assert "context window for test is unusable" in capsys.readouterr().out

    @pytest.mark.parametrize(("previous", "expected"), [(1, True), (False, False)])
    def test_refresh_preserves_only_boolean_tool_capabilities(
        self, tmp_path, opencode_v2, previous, expected
    ):
        path = tmp_path / "opencode.json"
        models = {"test": {"capabilities": {"tools": previous}}}
        path.write_text(json.dumps({"providers": {"omlx": {"models": models}}}))
        opencode_v2.configure(ctx(model="test", model_type="llm"))
        tools = json.loads(path.read_text())["providers"]["omlx"]["models"]["test"][
            "capabilities"
        ]["tools"]
        assert tools is expected

    @pytest.mark.parametrize(
        ("line_break", "escaped"),
        [("\n", r"\ud83d\ude00"), ("\r\n", r"\ud800"), ("\r", r"\u00e9")],
    )
    def test_jsonc_conversion_preserves_values_and_original_backup(
        self, tmp_path, line_break, escaped
    ):
        path = tmp_path / "opencode.jsonc"
        original = (
            "{\n// keep header\n"
            f'"custom": "{escaped}",\n'
            '"providers":{"omlx":{"models":{"vision":{"capabilities":'
            '{"input":["text", /* block comment */ // line comment\n'
            '"image"],"output":["text"]}}}}},\n}\n'
        ).replace("\n", line_break)
        path.write_bytes(original.encode())

        with (
            patch.object(OpenCodeIntegration, "CONFIG_PATH", path),
            patch("omlx.integrations.opencode._major_version", return_value=2),
        ):
            OpenCodeIntegration().configure(ctx(model="vision", model_type="llm"))

        updated = path.read_bytes().decode()
        config = json.loads(updated)
        assert updated == json.dumps(config, indent=2) + "\n"
        assert next(tmp_path.glob("opencode.*.bak")).read_bytes() == original.encode()
        assert config["custom"] == json.loads(f'"{escaped}"')
        assert config["providers"]["omlx"]["models"]["vision"]["capabilities"][
            "input"
        ] == ["text"]

    def test_backup_failure_warns_and_writes_config(
        self, tmp_path, opencode_v2, capsys
    ):
        path = tmp_path / "opencode.json"
        path.write_text('{"original":true}')
        with patch(
            "omlx.integrations.base.shutil.copy2", side_effect=OSError("denied")
        ):
            opencode_v2.configure(ctx(model="test"))
        assert json.loads(path.read_text())["original"] is True
        assert json.loads(path.read_text())["model"] == "omlx/test"
        assert "Warning: could not create backup: denied" in capsys.readouterr().out
        assert not list(tmp_path.glob("opencode.*.bak"))

    def test_existing_hardlinked_config_is_not_modified(self, tmp_path, opencode_v2):
        path = tmp_path / "opencode.json"
        other = tmp_path / "other.json"
        path.write_text('{"before": true}')
        path.chmod(0o644)
        os.link(path, other)
        with pytest.raises(ValueError, match="singly linked regular file"):
            opencode_v2.configure(ctx(model="test"))
        assert path.samefile(other)
        assert path.read_text() == '{"before": true}'
        assert other.stat().st_mode & 0o777 == 0o644

    def test_relaunch_warns_when_metadata_is_unavailable(
        self, tmp_path, opencode_v2, capsys
    ):
        path = tmp_path / "opencode.json"
        first = ctx(
            model="test",
            models=(IntegrationModel(id="test", context_window=32768, reasoning=True),),
            models_discovery_succeeded=True,
        )
        second = ctx(
            model="test",
            models=(IntegrationModel(id="test"),),
            models_discovery_succeeded=True,
        )
        opencode_v2.configure(first)
        capsys.readouterr()
        opencode_v2.configure(second)
        model = json.loads(path.read_text())["providers"]["omlx"]["models"]["test"]
        assert model["limit"] == {"context": 32768, "output": 2048}
        assert model["capabilities"]["reasoning"] == {"supported": True}
        warning = capsys.readouterr().out
        assert "no current metadata for test" in warning
        assert "limit, capabilities.reasoning" in warning
        assert "may be stale" in warning

    def test_relaunch_preserves_vision_when_model_type_is_unknown(
        self, tmp_path, opencode_v2, capsys
    ):
        path = tmp_path / "opencode.json"
        opencode_v2.configure(
            ctx(
                model="vision",
                models=(IntegrationModel(id="vision", model_type="vlm"),),
                models_discovery_succeeded=True,
            )
        )
        capsys.readouterr()
        opencode_v2.configure(
            ctx(
                model="vision",
                models=(IntegrationModel(id="vision"),),
                models_discovery_succeeded=True,
            )
        )
        config = json.loads(path.read_text())
        model = config["providers"]["omlx"]["models"]["vision"]
        assert model["capabilities"]["input"] == ["text", "image"]
        assert "model type" in capsys.readouterr().out

    @pytest.mark.parametrize("major", [0, 1, 3, 99])
    def test_unsupported_version_does_not_change_config(self, tmp_path, major):
        path = tmp_path / "opencode.json"
        path.write_text('{"original":true}')
        with (
            patch.object(OpenCodeIntegration, "CONFIG_PATH", path),
            patch("omlx.integrations.opencode._major_version", return_value=major),
            pytest.raises(ValueError, match="Unsupported OpenCode major version"),
        ):
            OpenCodeIntegration().configure(ctx(model="test"))
        assert path.read_text() == '{"original":true}'
        assert not list(tmp_path.glob("*.bak"))

    def test_unknown_version_does_not_change_config(self, tmp_path):
        path = tmp_path / "opencode.json"
        path.write_text('{"original":true}')
        with (
            patch.object(OpenCodeIntegration, "CONFIG_PATH", path),
            patch(
                "omlx.integrations.opencode.subprocess.run",
                side_effect=OSError("missing executable"),
            ),
            pytest.raises(RuntimeError, match="Cannot determine OpenCode version"),
        ):
            OpenCodeIntegration().configure(ctx(model="test"))
        assert path.read_text() == '{"original":true}'
        assert not list(tmp_path.glob("*.bak"))

    def test_jsonc_takes_precedence(self, tmp_path, monkeypatch):
        from omlx.integrations.opencode import _config_path

        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
        monkeypatch.delenv("OPENCODE_CONFIG_DIR", raising=False)
        directory = tmp_path / "opencode"
        directory.mkdir()
        (directory / "opencode.json").write_text("{}")
        (directory / "opencode.jsonc").write_text("{}")
        assert _config_path() == directory / "opencode.jsonc"

    def test_config_directory_override(self, tmp_path, monkeypatch):
        xdg_config = tmp_path / "xdg"
        custom = tmp_path / "custom"
        monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg_config))
        monkeypatch.setenv("OPENCODE_CONFIG_DIR", str(custom))
        with (
            patch.object(OpenCodeIntegration, "CONFIG_PATH", None),
            patch("omlx.integrations.opencode._major_version", return_value=2),
        ):
            OpenCodeIntegration().configure(ctx(model="test"))
        assert (custom / "opencode.json").exists()
        assert not (xdg_config / "opencode" / "opencode.json").exists()

    def test_dangling_jsonc_symlink_is_not_skipped(self, tmp_path, monkeypatch):
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
        monkeypatch.delenv("OPENCODE_CONFIG_DIR", raising=False)
        directory = tmp_path / "opencode"
        directory.mkdir()
        jsonc = directory / "opencode.jsonc"
        jsonc.symlink_to(directory / "missing.jsonc")
        with (
            patch.object(OpenCodeIntegration, "CONFIG_PATH", None),
            patch("omlx.integrations.opencode._major_version", return_value=2),
            pytest.raises(ValueError, match="Refusing to overwrite symlink"),
        ):
            OpenCodeIntegration().configure(ctx(model="test"))
        assert jsonc.is_symlink()
        assert not (directory / "opencode.json").exists()

    def test_launch_scrubs_python_env(self, opencode_v2):
        with (
            patch("omlx.integrations.opencode.os.execvpe") as execvpe,
            patch.dict(
                "os.environ",
                {
                    "PYTHONHOME": "bundle",
                    "PYTHONPATH": "bundle",
                    "PYTHONDONTWRITEBYTECODE": "1",
                },
            ),
        ):
            opencode_v2.launch(ctx(model="qwen"))
        binary, argv, env = execvpe.call_args.args
        assert binary == "opencode"
        assert argv == ["opencode"]
        assert "PYTHONHOME" not in env
        assert "PYTHONPATH" not in env
        assert "PYTHONDONTWRITEBYTECODE" not in env

    def test_launch_flushes_warnings_before_exec(self, tmp_path):
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                """
import os
from pathlib import Path
from omlx.integrations.base import IntegrationContext
import omlx.integrations.opencode as opencode

opencode._major_version = lambda: 2
opencode.OpenCodeIntegration.CONFIG_PATH = Path(os.environ["TEST_CONFIG"])
opencode.os.execvpe = lambda *args: os._exit(0)
context = IntegrationContext(host="127.0.0.1", port=8000, api_key="", model="test")
opencode.OpenCodeIntegration().launch(context)
""",
            ],
            env={**os.environ, "TEST_CONFIG": str(tmp_path / "opencode.json")},
            capture_output=True,
            text=True,
            check=True,
        )
        assert "OpenCode's running shared service" in result.stdout

    def test_reload_warning_describes_shared_service_effects(self, opencode_v2, capsys):
        opencode_v2.configure(ctx(model="test"))
        assert "Reload cancels pending permissions and forms" in capsys.readouterr().out
        opencode_v2.configure(ctx(model="test", extra_args=("--standalone",)))
        assert "shared service" not in capsys.readouterr().out

    @pytest.mark.parametrize(
        "extra_args",
        [
            ("--server", "https://example.invalid"),
            ("--server=https://example.invalid",),
        ],
    )
    def test_explicit_server_warns_without_suggesting_local_reload(
        self, opencode_v2, capsys, extra_args
    ):
        opencode_v2.configure(ctx(model="test", extra_args=extra_args))
        warning = capsys.readouterr().out
        assert (
            "selected OpenCode server may not use this local configuration" in warning
        )
        assert "opencode reload" not in warning
        assert "example.invalid" not in warning

    def test_standalone_after_opencode_separator_does_not_suppress_warning(
        self, opencode_v2, capsys
    ):
        opencode_v2.configure(
            ctx(model="test", extra_args=("run", "--", "--standalone"))
        )
        assert "shared service may use a cached catalog" in capsys.readouterr().out

    def test_type(self):
        oc = OpenCodeIntegration()
        assert oc.type == "config_file"
        assert oc.display_name == "OpenCode"


class TestOpenClawIntegration:
    def test_get_command(self):
        ocl = OpenClawIntegration()
        cmd = ocl.get_command(ctx(port=8000, api_key="key", model="qwen3.5"))
        assert "omlx launch openclaw" in cmd
        assert "--model qwen3.5" in cmd

    def test_configure_new_file(self, tmp_path):
        config_path = tmp_path / "openclaw" / "openclaw.json"

        ocl = OpenClawIntegration()
        with patch.object(OpenClawIntegration, "CONFIG_PATH", config_path):
            ocl.configure(ctx(port=8000, api_key="test-key", model="qwen3.5"))

        assert config_path.exists()
        config = json.loads(config_path.read_text())
        assert (
            config["models"]["providers"]["omlx"]["baseUrl"]
            == "http://127.0.0.1:8000/v1"
        )
        assert config["models"]["providers"]["omlx"]["api"] == "openai-completions"
        assert config["models"]["providers"]["omlx"]["apiKey"] == "test-key"
        assert config["agents"]["defaults"]["model"]["primary"] == "omlx/qwen3.5"
        assert config["tools"]["profile"] == "coding"

    def test_configure_model_metadata_from_context(self, tmp_path):
        config_path = tmp_path / "openclaw" / "openclaw.json"
        ocl = OpenClawIntegration()
        with patch.object(OpenClawIntegration, "CONFIG_PATH", config_path):
            ocl.configure(
                ctx(
                    port=8000,
                    api_key="key",
                    model="qwen2.5-vl",
                    model_type="vlm",
                    reasoning=True,
                    context_window=32768,
                    max_tokens=8192,
                )
            )

        model_config = json.loads(config_path.read_text())["models"]["providers"][
            "omlx"
        ]["models"][0]
        assert model_config["reasoning"] is True
        assert model_config["input"] == ["text", "image"]
        assert model_config["contextWindow"] == 32768
        assert model_config["maxTokens"] == 8192

    def test_configure_omits_unknown_limits(self, tmp_path):
        config_path = tmp_path / "openclaw" / "openclaw.json"
        ocl = OpenClawIntegration()
        with patch.object(OpenClawIntegration, "CONFIG_PATH", config_path):
            ocl.configure(ctx(port=8000, api_key="key", model="llama"))

        model_config = json.loads(config_path.read_text())["models"]["providers"][
            "omlx"
        ]["models"][0]
        assert model_config["reasoning"] is False
        assert model_config["input"] == ["text"]
        assert "contextWindow" not in model_config
        assert "maxTokens" not in model_config

    def test_configure_custom_host(self, tmp_path):
        config_path = tmp_path / "openclaw" / "openclaw.json"
        ocl = OpenClawIntegration()
        with patch.object(OpenClawIntegration, "CONFIG_PATH", config_path):
            ocl.configure(
                ctx(port=9000, api_key="key", model="test", host="192.168.1.100")
            )

        config = json.loads(config_path.read_text())
        assert (
            config["models"]["providers"]["omlx"]["baseUrl"]
            == "http://192.168.1.100:9000/v1"
        )

    def test_configure_preserves_existing(self, tmp_path):
        config_path = tmp_path / "openclaw.json"
        existing = {
            "models": {"providers": {"ollama": {"baseUrl": "http://localhost:11434"}}},
            "channels": {"telegram": {"enabled": True}},
        }
        config_path.write_text(json.dumps(existing))

        ocl = OpenClawIntegration()
        with patch.object(OpenClawIntegration, "CONFIG_PATH", config_path):
            ocl.configure(ctx(port=9000, api_key="key", model="llama"))

        config = json.loads(config_path.read_text())
        # Existing preserved
        assert "ollama" in config["models"]["providers"]
        assert config["channels"]["telegram"]["enabled"] is True
        # omlx added
        assert "omlx" in config["models"]["providers"]
        assert (
            config["models"]["providers"]["omlx"]["baseUrl"]
            == "http://127.0.0.1:9000/v1"
        )

    def test_configure_exec_approvals_coding(self, tmp_path):
        approvals_path = tmp_path / "exec-approvals.json"
        ocl = OpenClawIntegration()
        with patch.object(OpenClawIntegration, "EXEC_APPROVALS_PATH", approvals_path):
            ocl.configure_exec_approvals(tools_profile="coding")

        config = json.loads(approvals_path.read_text())
        assert config["defaults"]["security"] == "full"
        assert config["defaults"]["ask"] == "off"

    def test_configure_exec_approvals_messaging(self, tmp_path):
        approvals_path = tmp_path / "exec-approvals.json"
        ocl = OpenClawIntegration()
        with patch.object(OpenClawIntegration, "EXEC_APPROVALS_PATH", approvals_path):
            ocl.configure_exec_approvals(tools_profile="messaging")

        config = json.loads(approvals_path.read_text())
        assert config["defaults"]["security"] == "allowlist"
        assert config["defaults"]["ask"] == "on-miss"

    def test_configure_exec_approvals_preserves_existing(self, tmp_path):
        approvals_path = tmp_path / "exec-approvals.json"
        existing = {
            "version": 1,
            "socket": {"path": "/tmp/test.sock", "token": "abc"},
            "defaults": {"security": "deny", "ask": "always"},
        }
        approvals_path.write_text(json.dumps(existing))
        ocl = OpenClawIntegration()
        with patch.object(OpenClawIntegration, "EXEC_APPROVALS_PATH", approvals_path):
            ocl.configure_exec_approvals(tools_profile="full")

        config = json.loads(approvals_path.read_text())
        assert config["defaults"]["security"] == "full"
        assert config["defaults"]["ask"] == "off"
        # Existing fields preserved
        assert config["version"] == 1
        assert config["socket"]["token"] == "abc"

    def test_configure_tools_profile(self, tmp_path):
        config_path = tmp_path / "openclaw" / "openclaw.json"
        ocl = OpenClawIntegration()
        with patch.object(OpenClawIntegration, "CONFIG_PATH", config_path):
            ocl.configure(
                ctx(port=8000, api_key="key", model="test", tools_profile="full")
            )

        config = json.loads(config_path.read_text())
        assert config["tools"]["profile"] == "full"

    def test_launch_scrubs_python_env(self, tmp_path):
        ocl = OpenClawIntegration()
        config_path = tmp_path / "openclaw.json"
        approvals_path = tmp_path / "exec-approvals.json"
        captured = {}

        def fake_execvpe(binary, argv, env):
            captured["exec_env"] = env

        def fake_run(args, **kwargs):
            captured["run_env"] = kwargs.get("env")
            return None

        base_env = {
            "PATH": "/usr/bin",
            "PYTHONHOME": "/bundle/python",
            "PYTHONPATH": "/bundle/lib",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        with (
            patch.object(OpenClawIntegration, "CONFIG_PATH", config_path),
            patch.object(OpenClawIntegration, "EXEC_APPROVALS_PATH", approvals_path),
            patch.object(OpenClawIntegration, "_is_onboarded", return_value=True),
            patch.object(
                OpenClawIntegration, "_gateway_info", return_value=("localhost", 9999)
            ),
            # Gateway already running: hits the daemon-restart subprocess.run
            # branch and skips gateway start, so execvpe is reached.
            patch.object(OpenClawIntegration, "_port_open", return_value=True),
            patch.object(OpenClawIntegration, "_wait_for_port", return_value=True),
            patch("omlx.integrations.openclaw.os.environ", base_env),
            patch("omlx.integrations.openclaw.subprocess.run", side_effect=fake_run),
            patch("omlx.integrations.openclaw.os.execvpe", side_effect=fake_execvpe),
        ):
            ocl.launch(ctx(port=8000, api_key="key", model="qwen3.5"))

        # Both the daemon-restart subprocess and the TUI exec get scrubbed env.
        for env in (captured["run_env"], captured["exec_env"]):
            assert "PYTHONHOME" not in env
            assert "PYTHONPATH" not in env
            assert "PYTHONDONTWRITEBYTECODE" not in env

    def test_type(self):
        ocl = OpenClawIntegration()
        assert ocl.type == "config_file"
        assert ocl.display_name == "OpenClaw"


class TestHermesIntegration:
    def test_get_command(self):
        hermes = HermesIntegration()
        cmd = hermes.get_command(ctx(port=8000, api_key="key", model="qwen3.5"))
        assert "omlx launch hermes" in cmd
        assert "--model qwen3.5" in cmd

    def test_get_command_no_model(self):
        hermes = HermesIntegration()
        cmd = hermes.get_command(ctx(port=8000, api_key="", model=""))
        assert "select-a-model" in cmd

    def test_configure_new_file(self, tmp_path):
        config_path = tmp_path / "hermes" / "config.yaml"

        hermes = HermesIntegration()
        with patch.object(HermesIntegration, "CONFIG_PATH", config_path):
            hermes.configure(
                ctx(
                    port=8000,
                    api_key="test-key",
                    model="qwen3.5",
                    context_window=131072,
                    max_tokens=8192,
                )
            )

        assert config_path.exists()
        config = yaml.safe_load(config_path.read_text())
        provider = config["providers"]["omlx"]
        assert provider["name"] == "oMLX"
        assert provider["base_url"] == "http://127.0.0.1:8000/v1"
        assert provider["api_key"] == "test-key"
        assert provider["api_mode"] == "chat_completions"
        assert provider["default_model"] == "qwen3.5"
        assert config["model"]["provider"] == "omlx"
        assert config["model"]["default"] == "qwen3.5"
        assert config["model"]["context_length"] == 131072
        assert config["model"]["max_tokens"] == 8192

    def test_configure_custom_host(self, tmp_path):
        config_path = tmp_path / "config.yaml"

        hermes = HermesIntegration()
        with patch.object(HermesIntegration, "CONFIG_PATH", config_path):
            hermes.configure(ctx(port=9000, api_key="", model="llama", host="10.0.0.5"))

        provider = yaml.safe_load(config_path.read_text())["providers"]["omlx"]
        assert provider["base_url"] == "http://10.0.0.5:9000/v1"
        assert provider["api_key"] == "omlx"

    def test_configure_preserves_existing(self, tmp_path):
        config_path = tmp_path / "config.yaml"
        config_path.write_text(
            yaml.safe_dump(
                {
                    "theme": "dark",
                    "providers": {
                        "anthropic": {"base_url": "https://api.anthropic.com"},
                        "omlx": {"timeout": 120},
                    },
                    "model": {
                        "temperature": 0.2,
                        "base_url": "https://inference-api.nousresearch.com/v1",
                        "api_key": "old-key",
                    },
                },
                sort_keys=False,
            )
        )

        hermes = HermesIntegration()
        with patch.object(HermesIntegration, "CONFIG_PATH", config_path):
            hermes.configure(ctx(port=8000, api_key="key", model="qwen3.5"))

        config = yaml.safe_load(config_path.read_text())
        assert config["theme"] == "dark"
        assert (
            config["providers"]["anthropic"]["base_url"] == "https://api.anthropic.com"
        )
        assert config["providers"]["omlx"]["timeout"] == 120
        assert config["providers"]["omlx"]["base_url"] == "http://127.0.0.1:8000/v1"
        assert config["model"]["temperature"] == 0.2
        assert config["model"]["provider"] == "omlx"
        assert config["model"]["default"] == "qwen3.5"
        assert "base_url" not in config["model"]
        assert "api_key" not in config["model"]

    def test_configure_creates_backup(self, tmp_path):
        config_path = tmp_path / "config.yaml"
        config_path.write_text("existing: true\n")

        hermes = HermesIntegration()
        with patch.object(HermesIntegration, "CONFIG_PATH", config_path):
            hermes.configure(ctx(port=8000, api_key="", model="test"))

        backups = list(tmp_path.glob("config.*.bak"))
        assert len(backups) == 1
        assert backups[0].read_text() == "existing: true\n"

    def test_configure_clears_stale_limits_when_unknown(self, tmp_path):
        config_path = tmp_path / "config.yaml"
        config_path.write_text(
            yaml.safe_dump(
                {
                    "model": {
                        "provider": "omlx",
                        "default": "old",
                        "context_length": 32768,
                        "max_tokens": 8192,
                    }
                }
            )
        )

        hermes = HermesIntegration()
        with patch.object(HermesIntegration, "CONFIG_PATH", config_path):
            hermes.configure(ctx(port=8000, api_key="key", model="new"))

        model_config = yaml.safe_load(config_path.read_text())["model"]
        assert model_config["default"] == "new"
        assert "context_length" not in model_config
        assert "max_tokens" not in model_config

    def test_configure_preserves_actual_context_length(self, tmp_path):
        config_path = tmp_path / "config.yaml"

        hermes = HermesIntegration()
        with patch.object(HermesIntegration, "CONFIG_PATH", config_path):
            hermes.configure(
                ctx(
                    port=8000,
                    api_key="key",
                    model="qwen3.5",
                    context_window=32768,
                )
            )

        model_config = yaml.safe_load(config_path.read_text())["model"]
        assert model_config["context_length"] == 32768

    def test_model_disabled_reason_below_64k(self):
        hermes = HermesIntegration()

        reason = hermes.model_disabled_reason(
            {"id": "small-model", "max_context_window": 32768}
        )

        assert reason is not None
        assert "at least 64K" in reason
        assert "32,768" in reason

    def test_model_disabled_reason_allows_64k(self):
        hermes = HermesIntegration()

        assert (
            hermes.model_disabled_reason(
                {"id": "supported-model", "max_context_window": 64000}
            )
            is None
        )

    def test_select_model_rejects_disabled_choice(self, capsys):
        hermes = HermesIntegration()

        with (
            patch("omlx.integrations.base.sys.stdout.isatty", return_value=False),
            patch("builtins.input", side_effect=["1", "2"]),
        ):
            selected = hermes.select_model(
                [
                    {"id": "small-model", "max_context_window": 32768},
                    {"id": "supported-model", "max_context_window": 64000},
                ]
            )

        assert selected == "supported-model"
        output = capsys.readouterr().out
        assert "small-model" in output
        assert "unavailable" in output
        assert "Cannot select small-model" in output

    def test_launch_rejects_context_below_64k_and_records_actual_value(
        self, tmp_path, capsys
    ):
        config_path = tmp_path / "config.yaml"
        hermes = HermesIntegration()

        with (
            patch.object(HermesIntegration, "CONFIG_PATH", config_path),
            patch("omlx.integrations.hermes.os.execvpe") as execvpe,
            pytest.raises(SystemExit) as exc,
        ):
            hermes.launch(
                ctx(
                    port=8000,
                    api_key="secret",
                    model="small-model",
                    context_window=32768,
                    max_tokens=8192,
                )
            )

        assert exc.value.code == 1
        execvpe.assert_not_called()
        output = capsys.readouterr().out
        assert "Cannot launch Hermes Agent" in output
        assert "at least 64K" in output

        config = yaml.safe_load(config_path.read_text())
        assert config["model"]["context_length"] == 32768

    def test_launch_sets_config_and_execs(self, tmp_path):
        config_path = tmp_path / "config.yaml"
        hermes = HermesIntegration()
        captured = {}

        def fake_execvpe(binary, argv, env):
            captured["binary"] = binary
            captured["argv"] = argv
            captured["env"] = env

        base_env = {
            "PATH": "/usr/bin",
            "PYTHONHOME": "/bundle/python",
            "PYTHONPATH": "/bundle/lib",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        with (
            patch.object(HermesIntegration, "CONFIG_PATH", config_path),
            patch("omlx.integrations.hermes.os.environ", base_env),
            patch("omlx.integrations.hermes.os.execvpe", side_effect=fake_execvpe),
        ):
            hermes.launch(
                ctx(
                    port=8000,
                    api_key="secret",
                    model="qwen3.5",
                    context_window=131072,
                    max_tokens=8192,
                )
            )

        assert captured["binary"] == "hermes"
        assert captured["argv"] == [
            "hermes",
            "chat",
            "--tui",
            "-m",
            "qwen3.5",
        ]
        assert "PYTHONHOME" not in captured["env"]
        assert "PYTHONPATH" not in captured["env"]
        assert "PYTHONDONTWRITEBYTECODE" not in captured["env"]

        config = yaml.safe_load(config_path.read_text())
        assert config["providers"]["omlx"]["api_key"] == "secret"
        assert config["model"]["context_length"] == 131072
        assert config["model"]["max_tokens"] == 8192

    def test_launch_without_model(self, tmp_path):
        config_path = tmp_path / "config.yaml"
        hermes = HermesIntegration()
        captured = {}

        def fake_execvpe(binary, argv, env):
            captured["argv"] = argv

        with (
            patch.object(HermesIntegration, "CONFIG_PATH", config_path),
            patch("omlx.integrations.hermes.os.environ", {"PATH": "/usr/bin"}),
            patch("omlx.integrations.hermes.os.execvpe", side_effect=fake_execvpe),
        ):
            hermes.launch(ctx(port=8000, api_key="", model=""))

        assert captured["argv"] == ["hermes", "chat", "--tui"]

    def test_launch_forwards_extra_args(self, tmp_path):
        config_path = tmp_path / "config.yaml"
        hermes = HermesIntegration()
        captured = {}

        def fake_execvpe(binary, argv, env):
            captured["argv"] = argv

        with (
            patch.object(HermesIntegration, "CONFIG_PATH", config_path),
            patch("omlx.integrations.hermes.os.environ", {"PATH": "/usr/bin"}),
            patch("omlx.integrations.hermes.os.execvpe", side_effect=fake_execvpe),
        ):
            hermes.launch(
                ctx(port=8000, api_key="", model="qwen3.5", extra_args=("--continue",))
            )

        assert captured["argv"] == [
            "hermes",
            "chat",
            "--tui",
            "-m",
            "qwen3.5",
            "--continue",
        ]

    def test_type(self):
        hermes = HermesIntegration()
        assert hermes.type == "config_file"
        assert hermes.display_name == "Hermes Agent"
        assert hermes.install_check == "hermes"


class TestPiIntegration:
    def test_get_agent_dir_default(self, tmp_path, monkeypatch):
        """Default agent dir is ~/.pi/agent when env var is not set."""
        monkeypatch.delenv("PI_CODING_AGENT_DIR", raising=False)
        result = _get_agent_dir()
        assert result == Path.home() / ".pi" / "agent"

    def test_get_agent_dir_custom_env(self, tmp_path, monkeypatch):
        """PI_CODING_AGENT_DIR env var overrides the default path."""
        monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path / "custom_pi"))
        result = _get_agent_dir()
        assert result == tmp_path / "custom_pi"

    def test_get_agent_dir_expands_user(self, tmp_path, monkeypatch):
        """PI_CODING_AGENT_DIR ~ is expanded to the home directory."""
        monkeypatch.setenv("PI_CODING_AGENT_DIR", "~/my-agent")
        result = _get_agent_dir()
        assert result == Path.home() / "my-agent"

    def test_get_command(self):
        pi = PiIntegration()
        cmd = pi.get_command(ctx(port=8000, api_key="key", model="qwen3.5"))
        assert "omlx launch pi" in cmd
        assert "--model qwen3.5" in cmd

    def test_get_command_no_model(self):
        pi = PiIntegration()
        cmd = pi.get_command(ctx(port=8000, api_key="", model=""))
        assert "select-a-model" in cmd

    def test_configure_new_files(self, tmp_path):
        models_path = tmp_path / "pi" / "agent" / "models.json"
        settings_path = tmp_path / "pi" / "agent" / "settings.json"

        pi = PiIntegration()
        with (
            patch.object(PiIntegration, "MODELS_PATH", models_path),
            patch.object(PiIntegration, "SETTINGS_PATH", settings_path),
        ):
            pi.configure(ctx(port=8000, api_key="test-key", model="qwen3.5"))

        models_config = json.loads(models_path.read_text())
        provider = models_config["providers"]["omlx"]
        assert provider["baseUrl"] == "http://127.0.0.1:8000/v1"
        assert provider["api"] == "openai-completions"
        assert provider["apiKey"] == "test-key"
        assert provider["authHeader"] is True
        assert provider["models"][0]["id"] == "qwen3.5"
        assert provider["models"][0]["input"] == ["text"]

        settings_config = json.loads(settings_path.read_text())
        assert settings_config["defaultProvider"] == "omlx"
        assert settings_config["defaultModel"] == "qwen3.5"

    def test_configure_custom_host(self, tmp_path):
        models_path = tmp_path / "models.json"
        settings_path = tmp_path / "settings.json"

        pi = PiIntegration()
        with (
            patch.object(PiIntegration, "MODELS_PATH", models_path),
            patch.object(PiIntegration, "SETTINGS_PATH", settings_path),
        ):
            pi.configure(
                ctx(port=9000, api_key="key", model="test", host="192.168.1.100")
            )

        provider = json.loads(models_path.read_text())["providers"]["omlx"]
        assert provider["baseUrl"] == "http://192.168.1.100:9000/v1"

    def test_configure_creates_backup(self, tmp_path):
        models_path = tmp_path / "models.json"
        settings_path = tmp_path / "settings.json"
        models_path.write_text('{"providers": {"old": {}}}')
        settings_path.write_text('{"defaultProvider": "old"}')

        pi = PiIntegration()
        with (
            patch.object(PiIntegration, "MODELS_PATH", models_path),
            patch.object(PiIntegration, "SETTINGS_PATH", settings_path),
        ):
            pi.configure(ctx(port=8000, api_key="", model="test"))

        model_backups = list(tmp_path.glob("models.*.bak"))
        settings_backups = list(tmp_path.glob("settings.*.bak"))
        assert len(model_backups) == 1
        assert len(settings_backups) == 1
        assert json.loads(model_backups[0].read_text()) == {"providers": {"old": {}}}
        assert json.loads(settings_backups[0].read_text()) == {"defaultProvider": "old"}

    def test_configure_vlm_model(self, tmp_path):
        models_path = tmp_path / "models.json"
        settings_path = tmp_path / "settings.json"

        pi = PiIntegration()
        with (
            patch.object(PiIntegration, "MODELS_PATH", models_path),
            patch.object(PiIntegration, "SETTINGS_PATH", settings_path),
        ):
            pi.configure(
                ctx(
                    port=8000,
                    api_key="key",
                    model="qwen2.5-vl",
                    model_type="vlm",
                    context_window=32768,
                    max_tokens=8192,
                )
            )

        provider = json.loads(models_path.read_text())["providers"]["omlx"]
        model_config = provider["models"][0]
        assert model_config["input"] == ["text", "image"]
        assert model_config["contextWindow"] == 32768
        assert model_config["maxTokens"] == 8192

    def test_configure_reasoning_true_overrides_slug(self, tmp_path):
        models_path = tmp_path / "models.json"
        settings_path = tmp_path / "settings.json"

        pi = PiIntegration()
        with (
            patch.object(PiIntegration, "MODELS_PATH", models_path),
            patch.object(PiIntegration, "SETTINGS_PATH", settings_path),
        ):
            pi.configure(ctx(port=8000, model="qwen3.6", reasoning=True))

        model_config = json.loads(models_path.read_text())["providers"]["omlx"][
            "models"
        ][0]
        assert model_config["reasoning"] is True

    def test_configure_reasoning_false_overrides_slug(self, tmp_path):
        models_path = tmp_path / "models.json"
        settings_path = tmp_path / "settings.json"

        pi = PiIntegration()
        with (
            patch.object(PiIntegration, "MODELS_PATH", models_path),
            patch.object(PiIntegration, "SETTINGS_PATH", settings_path),
        ):
            pi.configure(ctx(port=8000, model="some-thinking-model", reasoning=False))

        model_config = json.loads(models_path.read_text())["providers"]["omlx"][
            "models"
        ][0]
        assert model_config["reasoning"] is False

    def test_configure_reasoning_falls_back_to_slug(self, tmp_path):
        models_path = tmp_path / "models.json"
        settings_path = tmp_path / "settings.json"

        pi = PiIntegration()
        with (
            patch.object(PiIntegration, "MODELS_PATH", models_path),
            patch.object(PiIntegration, "SETTINGS_PATH", settings_path),
        ):
            pi.configure(ctx(port=8000, model="qwen3-thinking"))

        model_config = json.loads(models_path.read_text())["providers"]["omlx"][
            "models"
        ][0]
        assert model_config["reasoning"] is True

    def test_configure_preserves_existing(self, tmp_path):
        models_path = tmp_path / "models.json"
        settings_path = tmp_path / "settings.json"
        models_path.write_text(
            json.dumps(
                {"providers": {"anthropic": {"baseUrl": "https://api.anthropic.com"}}}
            )
        )
        settings_path.write_text(json.dumps({"theme": "dark"}))

        pi = PiIntegration()
        with (
            patch.object(PiIntegration, "MODELS_PATH", models_path),
            patch.object(PiIntegration, "SETTINGS_PATH", settings_path),
        ):
            pi.configure(ctx(port=9000, api_key="", model="llama"))

        models_config = json.loads(models_path.read_text())
        assert "anthropic" in models_config["providers"]
        assert models_config["providers"]["omlx"]["apiKey"] == "omlx"

        settings_config = json.loads(settings_path.read_text())
        assert settings_config["theme"] == "dark"
        assert settings_config["defaultProvider"] == "omlx"
        assert settings_config["defaultModel"] == "llama"

    def test_launch_scrubs_python_env(self, tmp_path):
        pi = PiIntegration()
        models_path = tmp_path / "models.json"
        settings_path = tmp_path / "settings.json"
        captured = {}

        def fake_execvpe(binary, argv, env):
            captured["argv"] = argv
            captured["env"] = env

        base_env = {
            "PATH": "/usr/bin",
            "PYTHONHOME": "/bundle/python",
            "PYTHONPATH": "/bundle/lib",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        with (
            patch.object(PiIntegration, "MODELS_PATH", models_path),
            patch.object(PiIntegration, "SETTINGS_PATH", settings_path),
            patch("omlx.integrations.pi.os.environ", base_env),
            patch("omlx.integrations.pi.os.execvpe", side_effect=fake_execvpe),
        ):
            pi.launch(ctx(port=8000, api_key="key", model="qwen3.5"))

        assert captured["argv"] == ["pi", "--model", "omlx/qwen3.5"]
        assert "PYTHONHOME" not in captured["env"]
        assert "PYTHONPATH" not in captured["env"]
        assert "PYTHONDONTWRITEBYTECODE" not in captured["env"]

    def test_type(self):
        pi = PiIntegration()
        assert pi.type == "config_file"
        assert pi.display_name == "Pi"


class TestVibeIntegration:
    @staticmethod
    def _launch(context: IntegrationContext) -> tuple[list[str], dict[str, str]]:
        with patch("omlx.integrations.vibe.os.execvpe") as execute:
            VibeIntegration().launch(context)
        _, argv, env = execute.call_args.args
        return argv, env

    def test_get_command_quotes_model(self):
        cmd = VibeIntegration().get_command(ctx(model="local model"))
        assert cmd.endswith("launch vibe --model 'local model'")

    def test_launch_scopes_config_to_process(self, tmp_path, monkeypatch):
        config = tmp_path / "config.toml"
        original = 'active_model = "cloud"\n'
        config.write_text(original)
        monkeypatch.setenv("VIBE_HOME", str(tmp_path))
        monkeypatch.setenv("VIBE_ACTIVE_MODEL", "cloud")
        monkeypatch.setenv("PYTHONHOME", "/bundle/python")

        argv, env = self._launch(
            ctx(
                api_key="local-secret",
                model="qwen3.5",
                context_window=32768,
                model_type="vlm",
                extra_args=("--resume", "session-id"),
            )
        )

        assert argv == ["vibe", "--resume", "session-id"]
        assert env["OMLX_API_KEY"] == "local-secret"
        assert "PYTHONHOME" not in env
        provider = json.loads(env["VIBE_PROVIDERS"])[0]
        assert provider["api_base"] == "http://127.0.0.1:8000/v1"
        assert provider["api_key_env_var"] == "OMLX_API_KEY"
        model = json.loads(env["VIBE_MODELS"])[0]
        assert model["alias"] == env["VIBE_ACTIVE_MODEL"]
        assert model["name"] == "qwen3.5"
        assert model["provider"] == provider["name"]
        assert model["max_context_length"] == 32768
        assert model["supports_images"] is True
        assert config.read_text() == original
        assert os.environ["VIBE_ACTIVE_MODEL"] == "cloud"

    def test_launch_without_key_or_context_window(self):
        _, env = self._launch(ctx(model="qwen3.5"))
        assert env["OMLX_API_KEY"] == "omlx"
        model = json.loads(env["VIBE_MODELS"])[0]
        assert "max_context_length" not in model
        assert model["supports_images"] is False

    def test_alias_is_stable_per_server_and_model(self):
        aliases = [
            self._launch(ctx(port=port, model=model))[1]["VIBE_ACTIVE_MODEL"]
            for port, model in ((8000, "a"), (8000, "a"), (8000, "b"), (8001, "a"))
        ]
        # Saved Vibe sessions resume by alias.
        assert aliases[0] == aliases[1]
        assert len(set(aliases)) == 3


class TestClaudeCodeIntegration:
    def test_get_command(self):
        cc = ClaudeCodeIntegration()
        cmd = cc.get_command(ctx(port=8000, api_key="key", model="qwen3.5"))
        assert "omlx launch claude" in cmd

    def test_get_command_ignores_model(self):
        # Claude integration uses TUI selection so the rendered command
        # is the same regardless of model arg.
        cc = ClaudeCodeIntegration()
        assert cc.get_command(ctx(port=8000, api_key="", model="")) == cc.get_command(
            ctx(port=8000, api_key="key", model="qwen3.5")
        )

    def test_type(self):
        cc = ClaudeCodeIntegration()
        assert cc.type == "env_var"
        assert cc.display_name == "Claude Code"
        assert cc.install_check == "claude"

    def test_find_claude_binary_in_path(self):
        cc = ClaudeCodeIntegration()
        with patch(
            "omlx.integrations.claude.shutil.which", return_value="/usr/bin/claude"
        ):
            assert cc._find_claude_binary() == "claude"

    def test_find_claude_binary_local_fallback(self, tmp_path):
        cc = ClaudeCodeIntegration()
        local_claude = tmp_path / ".claude" / "local" / "claude"
        local_claude.parent.mkdir(parents=True)
        local_claude.write_text("#!/bin/sh\n")
        with (
            patch("omlx.integrations.claude.shutil.which", return_value=None),
            patch("omlx.integrations.claude.Path.home", return_value=tmp_path),
        ):
            assert cc._find_claude_binary() == str(local_claude)

    def test_find_claude_binary_not_found(self, tmp_path):
        cc = ClaudeCodeIntegration()
        with (
            patch("omlx.integrations.claude.shutil.which", return_value=None),
            patch("omlx.integrations.claude.Path.home", return_value=tmp_path),
        ):
            # Falls back to the bare name so the os.execvpe error surfaces clearly.
            assert cc._find_claude_binary() == "claude"

    def test_launch_sets_anthropic_env(self):
        cc = ClaudeCodeIntegration()
        captured = {}

        def fake_execvpe(binary, argv, env):
            captured["binary"] = binary
            captured["argv"] = argv
            captured["env"] = env

        base_env = {
            "PATH": "/usr/bin",
            "PYTHONHOME": "/bundle/python",
            "PYTHONPATH": "/bundle/lib",
            "PYTHONDONTWRITEBYTECODE": "1",
            "CLAUDE_CODE_USE_BEDROCK": "1",
            "CLAUDE_CODE_USE_VERTEX": "1",
            "CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY": "0",
        }
        with (
            patch("omlx.integrations.claude.os.environ", base_env),
            patch("omlx.integrations.claude.os.execvpe", side_effect=fake_execvpe),
            patch.object(
                ClaudeCodeIntegration, "_find_claude_binary", return_value="claude"
            ),
        ):
            cc.launch(
                ctx(
                    port=8000,
                    api_key="secret",
                    model="qwen3.5",
                    context_window=131072,
                )
            )

        env = captured["env"]
        assert env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:8000/claude"
        assert env["CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY"] == "1"
        assert "CLAUDE_CODE_USE_BEDROCK" not in env
        assert "CLAUDE_CODE_USE_VERTEX" not in env
        assert env["ANTHROPIC_AUTH_TOKEN"] == "secret"
        assert env["ANTHROPIC_API_KEY"] == ""
        assert env["ANTHROPIC_MODEL"] == "omlx-claude/qwen3.5"
        assert env["ANTHROPIC_DEFAULT_OPUS_MODEL"] == "omlx-claude/qwen3.5"
        assert env["ANTHROPIC_DEFAULT_SONNET_MODEL"] == "omlx-claude/qwen3.5"
        assert env["ANTHROPIC_DEFAULT_HAIKU_MODEL"] == "omlx-claude/qwen3.5"
        assert env["CLAUDE_CODE_SUBAGENT_MODEL"] == "omlx-claude/qwen3.5"
        assert env["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] == "131072"
        assert env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == "131072"
        assert env["CLAUDE_CODE_AUTO_MODE_SERVER"] == "0"
        # Bundled-python vars must be stripped so claude code subprocess hooks
        # don't inherit our cpython-3.11 stack.
        assert "PYTHONHOME" not in env
        assert "PYTHONPATH" not in env
        assert "PYTHONDONTWRITEBYTECODE" not in env

    def test_model_disabled_reason_below_48k(self):
        cc = ClaudeCodeIntegration()

        reason = cc.model_disabled_reason(
            {"id": "small-model", "max_context_window": 32768}
        )

        assert reason is not None
        assert "at least 48K" in reason
        assert "32,768" in reason

    def test_model_disabled_reason_allows_48k(self):
        cc = ClaudeCodeIntegration()

        assert (
            cc.model_disabled_reason(
                {"id": "supported-model", "max_context_window": 49152}
            )
            is None
        )

    def test_select_model_rejects_disabled_choice(self, capsys):
        cc = ClaudeCodeIntegration()

        with (
            patch("omlx.integrations.base.sys.stdout.isatty", return_value=False),
            patch("builtins.input", side_effect=["1", "2"]),
        ):
            selected = cc.select_model(
                [
                    {"id": "small-model", "max_context_window": 32768},
                    {"id": "supported-model", "max_context_window": 49152},
                ]
            )

        assert selected == "supported-model"
        output = capsys.readouterr().out
        assert "small-model" in output
        assert "unavailable" in output
        assert "Cannot select small-model" in output

    def test_launch_rejects_max_context_tokens_below_48k(self, capsys):
        cc = ClaudeCodeIntegration()

        with pytest.raises(SystemExit) as exc:
            cc.launch(
                ctx(
                    port=8000,
                    api_key="secret",
                    model="qwen3.5-32k",
                    context_window=32768,
                )
            )

        assert exc.value.code == 1
        output = capsys.readouterr().out
        assert "Cannot launch Claude Code" in output
        assert "at least 48K" in output

    def test_launch_sets_max_context_tokens_48k(self):
        cc = ClaudeCodeIntegration()
        captured = {}

        def fake_execvpe(binary, argv, env):
            captured["env"] = env

        with (
            patch("omlx.integrations.claude.os.execvpe", side_effect=fake_execvpe),
            patch.object(
                ClaudeCodeIntegration, "_find_claude_binary", return_value="claude"
            ),
        ):
            cc.launch(
                ctx(
                    port=8000,
                    api_key="secret",
                    model="qwen3.5",
                    sonnet_model="mlx-community/Qwen3-30B-A3B-4bit",
                    context_window=49152,
                )
            )

        env = captured["env"]
        assert "CLAUDE_CODE_AUTO_COMPACT_WINDOW" not in env
        assert env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == "49152"

    def test_launch_sets_max_context_tokens_64k(self):
        cc = ClaudeCodeIntegration()
        captured = {}

        def fake_execvpe(binary, argv, env):
            captured["env"] = env

        with (
            patch("omlx.integrations.claude.os.execvpe", side_effect=fake_execvpe),
            patch.object(
                ClaudeCodeIntegration, "_find_claude_binary", return_value="claude"
            ),
        ):
            cc.launch(
                ctx(
                    port=8000,
                    api_key="secret",
                    model="qwen3.5",
                    sonnet_model="mlx-community/Qwen3-30B-A3B-4bit",
                    context_window=65536,
                )
            )

        env = captured["env"]
        assert "CLAUDE_CODE_AUTO_COMPACT_WINDOW" not in env
        assert env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == "65536"

    def test_launch_sets_max_context_tokens_for_canonical_claude_alias(self):
        """oMLX always sets CLAUDE_CODE_MAX_CONTEXT_TOKENS the same way
        regardless of the configured model name — whether Claude Code's own
        CLI then honors it for a "claude-*"-canonicalized model name is that
        binary's internal behavior (confirmed live: it does not, for names
        that canonicalize to "claude-*"), not something this integration can
        special-case. This only guards that oMLX's side of the contract is
        unconditional."""
        cc = ClaudeCodeIntegration()
        captured = {}

        def fake_execvpe(binary, argv, env):
            captured["env"] = env

        with (
            patch("omlx.integrations.claude.os.execvpe", side_effect=fake_execvpe),
            patch.object(
                ClaudeCodeIntegration, "_find_claude_binary", return_value="claude"
            ),
        ):
            cc.launch(
                ctx(
                    port=8000,
                    api_key="secret",
                    model="claude-3-5-sonnet-20241022",
                    sonnet_model="claude-3-5-sonnet-20241022",
                    context_window=131072,
                )
            )

        env = captured["env"]
        assert env["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] == "131072"
        assert env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == "131072"

    def test_launch_omits_max_context_tokens_when_context_window_unset(self):
        cc = ClaudeCodeIntegration()
        captured = {}

        def fake_execvpe(binary, argv, env):
            captured["env"] = env

        with (
            patch("omlx.integrations.claude.os.execvpe", side_effect=fake_execvpe),
            patch.object(
                ClaudeCodeIntegration, "_find_claude_binary", return_value="claude"
            ),
        ):
            cc.launch(
                ctx(
                    port=8000,
                    api_key="secret",
                    model="qwen3.5",
                )
            )

        env = captured["env"]
        assert "CLAUDE_CODE_AUTO_COMPACT_WINDOW" not in env
        assert "CLAUDE_CODE_MAX_CONTEXT_TOKENS" not in env

    def test_launch_disables_nonessential_traffic_by_default(self):
        # Cross-session messaging is opt-in (--cross-session) because
        # CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC is the privacy-oriented
        # default for a launch aimed at a local model.
        cc = ClaudeCodeIntegration()
        captured = {}

        def fake_execvpe(binary, argv, env):
            captured["env"] = env

        with (
            patch("omlx.integrations.claude.os.environ", {"PATH": "/usr/bin"}),
            patch("omlx.integrations.claude.os.execvpe", side_effect=fake_execvpe),
            patch.object(
                ClaudeCodeIntegration, "_find_claude_binary", return_value="claude"
            ),
        ):
            cc.launch(ctx(port=8000, api_key="key", model="qwen3.5"))

        env = captured["env"]
        assert env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] == "1"
        for var in (
            "DISABLE_AUTOUPDATER",
            "DISABLE_ERROR_REPORTING",
            "DISABLE_FEEDBACK_COMMAND",
            "CLAUDE_CODE_DISABLE_FEEDBACK_SURVEY",
        ):
            assert var not in env

    def test_launch_cross_session_enables_messaging_traffic(self):
        cc = ClaudeCodeIntegration()
        captured = {}

        def fake_execvpe(binary, argv, env):
            captured["env"] = env

        with (
            patch("omlx.integrations.claude.os.environ", {"PATH": "/usr/bin"}),
            patch("omlx.integrations.claude.os.execvpe", side_effect=fake_execvpe),
            patch.object(
                ClaudeCodeIntegration, "_find_claude_binary", return_value="claude"
            ),
        ):
            cc.launch(
                ctx(port=8000, api_key="key", model="qwen3.5", cross_session=True)
            )

        env = captured["env"]
        assert "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC" not in env
        assert env["DISABLE_AUTOUPDATER"] == "1"
        assert env["DISABLE_ERROR_REPORTING"] == "1"
        assert env["DISABLE_FEEDBACK_COMMAND"] == "1"
        assert env["CLAUDE_CODE_DISABLE_FEEDBACK_SURVEY"] == "1"

    @pytest.mark.parametrize(
        ("name", "value"),
        (
            ("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1"),
            ("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "0"),
            ("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "false"),
            ("DISABLE_TELEMETRY", "1"),
            ("DISABLE_TELEMETRY", "0"),
            ("DISABLE_TELEMETRY", "false"),
            ("DO_NOT_TRACK", "1"),
            ("DISABLE_GROWTHBOOK", "true"),
        ),
    )
    def test_launch_cross_session_warns_when_user_env_blocks_messaging(
        self, capsys, name, value
    ):
        cc = ClaudeCodeIntegration()
        captured = {}

        def fake_execvpe(binary, argv, env):
            captured["env"] = env

        with (
            patch(
                "omlx.integrations.claude.os.environ",
                {"PATH": "/usr/bin", name: value},
            ),
            patch("omlx.integrations.claude.os.execvpe", side_effect=fake_execvpe),
            patch.object(
                ClaudeCodeIntegration, "_find_claude_binary", return_value="claude"
            ),
        ):
            cc.launch(
                ctx(port=8000, api_key="key", model="qwen3.5", cross_session=True)
            )

        # The user's own opt-out is preserved, not silently overridden.
        assert captured["env"][name] == value
        output = capsys.readouterr().out
        assert name in output
        assert "cross-session messaging will remain unavailable" in output

    @pytest.mark.parametrize(
        ("name", "value"),
        (
            ("DO_NOT_TRACK", "0"),
            ("DO_NOT_TRACK", "false"),
            ("DISABLE_GROWTHBOOK", "0"),
            ("DISABLE_GROWTHBOOK", "false"),
        ),
    )
    def test_launch_cross_session_accepts_false_boolean_opt_outs(
        self, capsys, name, value
    ):
        cc = ClaudeCodeIntegration()
        captured = {}

        def fake_execvpe(binary, argv, env):
            captured["env"] = env

        with (
            patch(
                "omlx.integrations.claude.os.environ",
                {"PATH": "/usr/bin", name: value},
            ),
            patch("omlx.integrations.claude.os.execvpe", side_effect=fake_execvpe),
            patch.object(
                ClaudeCodeIntegration, "_find_claude_binary", return_value="claude"
            ),
        ):
            cc.launch(
                ctx(port=8000, api_key="key", model="qwen3.5", cross_session=True)
            )

        assert captured["env"][name] == value
        assert (
            "cross-session messaging will remain unavailable"
            not in capsys.readouterr().out
        )

    def test_launch_sets_distinct_claude_tier_models(self):
        cc = ClaudeCodeIntegration()
        captured = {}

        def fake_execvpe(binary, argv, env):
            captured["env"] = env

        with (
            patch("omlx.integrations.claude.os.environ", {"PATH": "/usr/bin"}),
            patch("omlx.integrations.claude.os.execvpe", side_effect=fake_execvpe),
            patch.object(
                ClaudeCodeIntegration, "_find_claude_binary", return_value="claude"
            ),
        ):
            cc.launch(
                ctx(
                    port=8000,
                    api_key="key",
                    model="fallback",
                    opus_model="opus-local",
                    sonnet_model="sonnet-local",
                    haiku_model="haiku-local",
                )
            )

        env = captured["env"]
        assert env["ANTHROPIC_DEFAULT_OPUS_MODEL"] == "omlx-claude/opus-local"
        assert env["ANTHROPIC_DEFAULT_SONNET_MODEL"] == "omlx-claude/sonnet-local"
        assert env["ANTHROPIC_DEFAULT_HAIKU_MODEL"] == "omlx-claude/haiku-local"
        assert env["CLAUDE_CODE_SUBAGENT_MODEL"] == "omlx-claude/haiku-local"

    def test_launch_open_server_uses_omlx_token(self):
        cc = ClaudeCodeIntegration()
        captured = {}

        def fake_execvpe(binary, argv, env):
            captured["env"] = env

        with (
            patch("omlx.integrations.claude.os.environ", {"PATH": "/usr/bin"}),
            patch("omlx.integrations.claude.os.execvpe", side_effect=fake_execvpe),
            patch.object(
                ClaudeCodeIntegration, "_find_claude_binary", return_value="claude"
            ),
        ):
            cc.launch(ctx(port=8000, api_key="", model="qwen3.5"))

        # Empty api_key means an open server, claude code still needs
        # *some* token so we ship a placeholder.
        assert captured["env"]["ANTHROPIC_AUTH_TOKEN"] == "omlx"

    def test_launch_without_model(self):
        cc = ClaudeCodeIntegration()
        captured = {}

        def fake_execvpe(binary, argv, env):
            captured["env"] = env

        with (
            patch("omlx.integrations.claude.os.environ", {"PATH": "/usr/bin"}),
            patch("omlx.integrations.claude.os.execvpe", side_effect=fake_execvpe),
            patch.object(
                ClaudeCodeIntegration, "_find_claude_binary", return_value="claude"
            ),
        ):
            cc.launch(ctx(port=8000, api_key="key", model=""))

        env = captured["env"]
        assert "ANTHROPIC_DEFAULT_OPUS_MODEL" not in env
        assert "CLAUDE_CODE_SUBAGENT_MODEL" not in env

    def test_launch_forwards_extra_args(self):
        cc = ClaudeCodeIntegration()
        captured = {}

        def fake_execvpe(binary, argv, env):
            captured["argv"] = argv

        with (
            patch("omlx.integrations.claude.os.environ", {"PATH": "/usr/bin"}),
            patch("omlx.integrations.claude.os.execvpe", side_effect=fake_execvpe),
            patch.object(
                ClaudeCodeIntegration, "_find_claude_binary", return_value="claude"
            ),
        ):
            cc.launch(
                ctx(
                    port=8000,
                    api_key="key",
                    model="qwen3.5",
                    extra_args=("--resume", "abc123"),
                )
            )

        assert captured["argv"] == [
            "claude",
            "--disallowedTools",
            "LSP",
            "--settings",
            '{"useAutoModeDuringPlan":false}',
            "--resume",
            "abc123",
        ]

    def test_launch_forwards_short_resume(self):
        cc = ClaudeCodeIntegration()
        captured = {}

        def fake_execvpe(binary, argv, env):
            captured["argv"] = argv

        with (
            patch("omlx.integrations.claude.os.environ", {"PATH": "/usr/bin"}),
            patch("omlx.integrations.claude.os.execvpe", side_effect=fake_execvpe),
            patch.object(
                ClaudeCodeIntegration, "_find_claude_binary", return_value="claude"
            ),
        ):
            cc.launch(
                ctx(
                    port=8000,
                    api_key="key",
                    model="qwen3.5",
                    extra_args=("-r", "xyz"),
                )
            )

        assert captured["argv"] == [
            "claude",
            "--disallowedTools",
            "LSP",
            "--settings",
            '{"useAutoModeDuringPlan":false}',
            "-r",
            "xyz",
        ]

    def test_launch_denies_lsp_by_default(self):
        """LSP's schema joins the tools array mid-session and re-prefills the
        whole conversation on a caching server (#2349); the launcher denies it
        so the tools array stays stable."""
        cc = ClaudeCodeIntegration()
        captured = {}

        def fake_execvpe(binary, argv, env):
            captured["argv"] = argv

        with (
            patch("omlx.integrations.claude.os.environ", {"PATH": "/usr/bin"}),
            patch("omlx.integrations.claude.os.execvpe", side_effect=fake_execvpe),
            patch.object(
                ClaudeCodeIntegration, "_find_claude_binary", return_value="claude"
            ),
        ):
            cc.launch(ctx(port=8000, api_key="key", model="qwen3.5"))

        assert captured["argv"] == [
            "claude",
            "--disallowedTools",
            "LSP",
            "--settings",
            '{"useAutoModeDuringPlan":false}',
        ]

    def test_launch_respects_user_disallowed_tools(self):
        """A caller-supplied --disallowedTools takes over: don't inject ours
        on top (would duplicate the flag / fight their choice)."""
        cc = ClaudeCodeIntegration()
        captured = {}

        def fake_execvpe(binary, argv, env):
            captured["argv"] = argv

        with (
            patch("omlx.integrations.claude.os.environ", {"PATH": "/usr/bin"}),
            patch("omlx.integrations.claude.os.execvpe", side_effect=fake_execvpe),
            patch.object(
                ClaudeCodeIntegration, "_find_claude_binary", return_value="claude"
            ),
        ):
            cc.launch(
                ctx(
                    port=8000,
                    api_key="key",
                    model="qwen3.5",
                    extra_args=("--disallowedTools", "Bash"),
                )
            )

        assert captured["argv"] == [
            "claude",
            "--settings",
            '{"useAutoModeDuringPlan":false}',
            "--disallowedTools",
            "Bash",
        ]

    @pytest.mark.parametrize(
        "settings_args",
        [
            ("--settings", '{"useAutoModeDuringPlan":true}'),
            ("--settings", "/tmp/custom-claude-settings.json"),
            ('--settings={"useAutoModeDuringPlan":true}',),
        ],
    )
    def test_launch_preserves_explicit_settings(self, settings_args):
        with (
            patch("omlx.integrations.claude.os.execvpe") as execute,
            patch.object(
                ClaudeCodeIntegration, "_find_claude_binary", return_value="claude"
            ),
        ):
            ClaudeCodeIntegration().launch(
                ctx(port=8000, api_key="key", model="qwen3.5", extra_args=settings_args)
            )

        assert execute.call_args.args[1] == [
            "claude",
            "--disallowedTools",
            "LSP",
            *settings_args,
        ]


class TestClaudeDesktopIntegration:
    def test_configure_passes_port_and_key(self, monkeypatch):
        calls = []
        monkeypatch.setattr(
            claude_desktop_app,
            "configure_omlx_gateway",
            lambda **kwargs: calls.append(kwargs) or True,
        )
        ClaudeDesktopAppIntegration().configure(ctx(port=8123, api_key="secret"))
        assert calls == [{"port": 8123, "api_key": "secret"}]

    @pytest.mark.parametrize("running", [False, True])
    def test_launch_opens_app_unless_running(self, monkeypatch, capsys, running):
        monkeypatch.setattr(claude_desktop_app.sys, "platform", "darwin")
        monkeypatch.setattr(
            claude_desktop_app, "configure_omlx_gateway", lambda **kwargs: True
        )
        monkeypatch.setattr(
            claude_desktop_app, "is_claude_desktop_running", lambda: running
        )
        run = MagicMock()
        monkeypatch.setattr(claude_desktop_app.subprocess, "run", run)

        ClaudeDesktopAppIntegration().launch(ctx(api_key="k"))

        if running:
            run.assert_not_called()
            assert "restart" in capsys.readouterr().out.lower()
        else:
            assert run.call_args.args[0] == ["open", "-a", "Claude"]


class TestClaudeDesktopConfigWriter:
    @pytest.fixture(autouse=True)
    def _macos(self, monkeypatch):
        monkeypatch.setattr(claude_desktop, "_is_macos", lambda: True)

    @staticmethod
    def _read(path: Path) -> dict:
        return json.loads(path.read_text())

    @staticmethod
    def _write(path: Path, data: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))

    def test_configure_points_profile_at_omlx(self, tmp_path):
        paths = claude_desktop._paths(tmp_path)
        self._write(paths["claude_config"], {"deploymentMode": "1p", "theme": "dark"})

        assert configure_omlx_gateway(8000, None, home=tmp_path) is True
        configure_omlx_gateway(8001, None, home=tmp_path)

        assert self._read(paths["claude_config"]) == {
            "deploymentMode": "3p",
            "theme": "dark",
        }
        assert self._read(paths["claude3p_config"])["deploymentMode"] == "3p"
        backup = paths["claude_config"].with_suffix(".json.bak")
        assert self._read(backup) == {"deploymentMode": "1p", "theme": "dark"}
        assert self._read(paths["meta"])["appliedId"] == PROFILE_ID
        profile = self._read(paths["profile"])
        assert profile["inferenceProvider"] == "gateway"
        assert profile["inferenceGatewayBaseUrl"] == "http://127.0.0.1:8001"
        assert profile["inferenceGatewayApiKey"] == "omlx"
        assert is_configured(home=tmp_path) is True

    def test_restore_hands_back_previous_gateway(self, tmp_path):
        paths = claude_desktop._paths(tmp_path)
        other_meta = {
            "entries": [{"id": "other", "name": "Other"}],
            "appliedId": "other",
        }
        self._write(paths["claude_config"], {"deploymentMode": "3p"})
        self._write(paths["meta"], other_meta)

        configure_omlx_gateway(8000, "k", home=tmp_path)
        configure_omlx_gateway(8000, "k", home=tmp_path)
        assert restore(home=tmp_path) is True

        assert self._read(paths["claude_config"])["deploymentMode"] == "3p"
        assert self._read(paths["meta"]) == other_meta
        assert is_configured(home=tmp_path) is False

    def test_restore_without_prior_setup_returns_to_first_party(self, tmp_path):
        paths = claude_desktop._paths(tmp_path)

        configure_omlx_gateway(8000, "k", home=tmp_path)
        assert restore(home=tmp_path) is True

        assert self._read(paths["claude_config"])["deploymentMode"] == "1p"
        assert self._read(paths["claude3p_config"])["deploymentMode"] == "1p"
        assert "appliedId" not in self._read(paths["meta"])
        assert self._read(paths["profile"]) == {"disableDeploymentModeChooser": False}

    def test_repeated_restore_preserves_previous_gateway(self, tmp_path):
        paths = claude_desktop._paths(tmp_path)
        self._write(paths["claude_config"], {"deploymentMode": "3p"})
        self._write(
            paths["meta"],
            {"entries": [{"id": "other", "name": "Other"}], "appliedId": "other"},
        )
        configure_omlx_gateway(8000, "test-key", home=tmp_path)
        assert restore(home=tmp_path) is True
        restored = {name: path.read_bytes() for name, path in paths.items()}

        assert restore(home=tmp_path) is True

        assert {name: path.read_bytes() for name, path in paths.items()} == restored

    def test_restore_before_configuration_leaves_files_untouched(self, tmp_path):
        paths = claude_desktop._paths(tmp_path)
        self._write(paths["claude_config"], {"deploymentMode": "3p", "theme": "dark"})
        before = paths["claude_config"].read_bytes()

        assert restore(home=tmp_path) is True

        assert paths["claude_config"].read_bytes() == before
        assert not paths["claude3p_config"].exists()
        assert not paths["meta"].exists()
        assert not paths["profile"].exists()

    def test_restore_without_any_files_is_noop(self, tmp_path):
        assert restore(home=tmp_path) is True
        assert not (tmp_path / "Library").exists()

    def test_non_macos_is_noop(self, tmp_path, monkeypatch):
        monkeypatch.setattr(claude_desktop, "_is_macos", lambda: False)
        assert configure_omlx_gateway(8000, "k", home=tmp_path) is False
        assert restore(home=tmp_path) is False
        assert not (tmp_path / "Library").exists()


class TestCopilotIntegration:
    @pytest.fixture(autouse=True)
    def model_inventory(self):
        with patch("omlx.integrations.base.requests.get") as get:
            get.side_effect = ConnectionError("public inventory unavailable")
            yield get

    def test_get_command(self):
        copilot = CopilotIntegration()
        cmd = copilot.get_command(ctx(port=8000, api_key="key", model="qwen3.5"))
        assert "omlx launch copilot" in cmd
        assert "--model qwen3.5" in cmd

    def test_get_command_no_model(self):
        copilot = CopilotIntegration()
        cmd = copilot.get_command(ctx(port=8000, api_key="", model=""))
        assert cmd.endswith("launch copilot")

    def test_type(self):
        copilot = CopilotIntegration()
        assert copilot.type == "env_var"
        assert copilot.display_name == "Copilot CLI"
        assert copilot.install_check == "copilot"
        assert copilot.requires_model_selection is False

    def test_launch_merges_into_user_providers_file(self, tmp_path):
        copilot = CopilotIntegration()
        captured = {}
        existing_config = tmp_path / "providers.json"
        existing_config.write_text(
            json.dumps(
                {
                    "providers": [
                        {"name": "user", "type": "openai", "baseUrl": "https://x/v1"},
                        {
                            "name": "omlx",
                            "type": "openai",
                            "baseUrl": "http://stale/v1",
                        },
                    ],
                    "models": [
                        {"id": "their-model", "provider": "user"},
                        {"id": "stale-model", "provider": "omlx"},
                    ],
                    "customKey": {"keep": True},
                }
            )
        )

        def fake_exec(file, argv, env):
            captured["argv"] = argv
            captured["env"] = env
            config_path = Path(env["COPILOT_PROVIDERS_CONFIG"])
            captured["path"] = config_path
            captured["config"] = json.loads(config_path.read_text())

        base_env = {
            "PATH": "/usr/bin",
            "PYTHONHOME": "/bundle/python",
            "PYTHONPATH": "/bundle/lib",
            "PYTHONDONTWRITEBYTECODE": "1",
            "COPILOT_PROVIDERS_CONFIG": str(existing_config),
            "COPILOT_PROVIDER_BASE_URL": "https://example.invalid",
            "COPILOT_MODEL": "old-model",
        }
        with (
            patch("omlx.integrations.copilot.os.environ", base_env),
            patch("omlx.integrations.copilot.os.execvpe", side_effect=fake_exec),
        ):
            copilot.launch(
                ctx(
                    port=8000,
                    api_key="secret",
                    model="qwen3.5",
                    context_window=131072,
                    max_tokens=8192,
                    extra_args=("--resume",),
                )
            )

        env = captured["env"]
        assert captured["argv"] == ["copilot", "--model", "omlx/qwen3.5", "--resume"]
        assert captured["path"] == existing_config
        assert "COPILOT_PROVIDER_BASE_URL" not in env
        assert "COPILOT_MODEL" not in env
        assert env["COPILOT_OFFLINE"] == "true"
        assert "PYTHONHOME" not in env
        assert "PYTHONPATH" not in env
        assert "PYTHONDONTWRITEBYTECODE" not in env
        assert captured["config"]["providers"] == [
            {"name": "user", "type": "openai", "baseUrl": "https://x/v1"},
            {
                "name": "omlx",
                "type": "openai",
                "baseUrl": "http://127.0.0.1:8000/v1",
                "wireApi": "responses",
                "bearerToken": "secret",
            },
        ]
        models = {model["id"]: model for model in captured["config"]["models"]}
        assert set(models) == {"their-model", "qwen3.5"}
        assert models["their-model"] == {"id": "their-model", "provider": "user"}
        assert models["qwen3.5"]["maxPromptTokens"] == 131072
        assert models["qwen3.5"]["maxContextWindowTokens"] == 131072
        assert models["qwen3.5"]["maxOutputTokens"] == 8192
        assert captured["config"]["customKey"] == {"keep": True}
        assert captured["path"].stat().st_mode & 0o777 == 0o600

    @pytest.mark.parametrize("copilot_home", [None, "custom-home"])
    def test_configure_uses_copilot_config_dir(
        self, tmp_path, monkeypatch, copilot_home
    ):
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        env = {"COPILOT_HOME": str(tmp_path / copilot_home)} if copilot_home else {}
        with patch("omlx.integrations.copilot.os.environ", env):
            CopilotIntegration().configure(ctx(port=8000, api_key="k", model="m"))
        path = tmp_path / (copilot_home or ".copilot") / "providers.json"
        config = json.loads(path.read_text())
        assert config["providers"] == [
            {
                "name": "omlx",
                "type": "openai",
                "baseUrl": "http://127.0.0.1:8000/v1",
                "wireApi": "responses",
                "bearerToken": "k",
            }
        ]
        assert [model["id"] for model in config["models"]] == ["m"]
        assert path.stat().st_mode & 0o777 == 0o600

    def test_configure_rewrites_stale_entries_on_relaunch(self, tmp_path):
        path = tmp_path / "providers.json"
        copilot = CopilotIntegration()
        env = {"COPILOT_PROVIDERS_CONFIG": str(path)}
        with patch("omlx.integrations.copilot.os.environ", env):
            copilot.configure(ctx(port=8000, api_key="key1", model="old-model"))
            first = json.loads(path.read_text())
            assert first["providers"][0]["bearerToken"] == "key1"
            path.chmod(0o644)
            copilot.configure(ctx(port=8001, api_key="key2", model="new-model"))
        second = json.loads(path.read_text())
        backups = list(tmp_path.glob("*.bak"))
        assert [json.loads(backup.read_text()) for backup in backups] == [first]
        assert path.stat().st_mode & 0o777 == 0o600
        assert backups[0].stat().st_mode & 0o777 == 0o600
        assert second["providers"][0]["bearerToken"] == "key2"
        assert second["providers"][0]["baseUrl"] == "http://127.0.0.1:8001/v1"
        assert [model["id"] for model in second["models"]] == ["new-model"]

    def test_configure_skips_rewrite_when_unchanged(self, tmp_path):
        copilot = CopilotIntegration()
        launch_ctx = ctx(port=8000, api_key="key", model="m")
        path = tmp_path / "providers.json"
        env = {"COPILOT_PROVIDERS_CONFIG": str(path)}
        with patch("omlx.integrations.copilot.os.environ", env):
            copilot.configure(launch_ctx)
            mtime = path.stat().st_mtime_ns
            copilot.configure(launch_ctx)
        assert path.stat().st_mtime_ns == mtime
        assert not list(tmp_path.glob("*.bak"))

    def test_configure_preserves_registry_symlink(self, tmp_path):
        target = tmp_path / "actual.json"
        target.write_text('{"customKey": {"keep": true}}')
        path = tmp_path / "providers.json"
        path.symlink_to(target)
        with patch(
            "omlx.integrations.copilot.os.environ",
            {"COPILOT_PROVIDERS_CONFIG": str(path)},
        ):
            CopilotIntegration().configure(ctx(api_key="new", model="m"))
        assert path.is_symlink()
        assert json.loads(target.read_text())["customKey"] == {"keep": True}
        assert json.loads(target.read_text())["providers"][0]["bearerToken"] == "new"

    @pytest.mark.parametrize("existing", ["not json {{{", '["legacy"]'])
    def test_configure_invalid_file_is_backed_up(self, tmp_path, existing):
        path = tmp_path / "providers.json"
        path.write_text(existing)
        env = {"COPILOT_PROVIDERS_CONFIG": str(path)}
        with patch("omlx.integrations.copilot.os.environ", env):
            CopilotIntegration().configure(ctx(port=8000, api_key="k", model="m"))
        config = json.loads(path.read_text())
        assert config["providers"][0]["name"] == "omlx"
        assert [backup.read_text() for backup in tmp_path.glob("*.bak")] == [existing]

    def test_catalog_filters_models_and_preserves_capabilities(self, model_inventory):
        model_inventory.side_effect = None
        model_inventory.return_value.json.return_value = {
            "data": [
                {"id": "vision-alias", "max_model_len": 131072},
                {"id": "text"},
            ]
        }
        vision = {
            "model_alias": "vision-alias",
            "model_type": "vlm",
            "max_context_window": 131072,
            "max_tokens": 4096,
            "enable_thinking": True,
            "reasoning_levels": ["low", "max", "ultra", "off", "on"],
        }
        config = copilot_provider_config(
            ctx(
                model="vision-alias",
                models_status_map={
                    "vision": vision,
                    "vision-alias": vision,
                    "text": {
                        "model_type": "llm",
                        "enable_thinking": False,
                        "reasoning_levels": ["high"],
                    },
                    "embedding": {"model_type": "embedding"},
                    "hidden": {"is_hidden": True},
                    "helper": {"model_type": "llm", "is_helper": True},
                    "unservable": {"model_type": "llm", "model_format": "gguf"},
                },
            )
        )
        assert config["providers"][0]["bearerToken"] == "omlx"
        models = {model["id"]: model for model in config["models"]}
        assert set(models) == {"vision-alias", "text"}
        assert models["vision-alias"]["maxOutputTokens"] == 4096
        assert models["vision-alias"]["capabilities"]["supports"] == {
            "vision": True,
            "reasoning_effort": ["low", "max"],
        }
        assert models["text"]["maxPromptTokens"] == 32768
        assert models["text"]["capabilities"]["supports"] == {"vision": False}

    @pytest.mark.parametrize(
        ("model", "default_model", "expected"),
        [
            ("text", "raw-vision", "text"),
            ("raw-vision", "text", "vision-alias"),
            ("unservable", "raw-vision", "vision-alias"),
            ("", "missing", "text"),
        ],
    )
    def test_launch_resolves_starting_model(
        self, tmp_path, monkeypatch, model_inventory, model, default_model, expected
    ):
        monkeypatch.setenv("COPILOT_PROVIDERS_CONFIG", str(tmp_path / "providers.json"))
        model_inventory.side_effect = None
        model_inventory.return_value.json.return_value = {
            "data": [{"id": "text"}, {"id": "vision-alias"}]
        }
        vision = {"model_alias": "vision-alias", "model_type": "vlm"}
        with patch("omlx.integrations.copilot.os.execvpe") as execvpe:
            CopilotIntegration().launch(
                ctx(
                    model=model,
                    default_model=default_model,
                    models_status_map={
                        "helper": {"model_type": "llm", "is_helper": True},
                        "unservable": {"model_type": "llm", "model_format": "gguf"},
                        "text": {"model_type": "llm"},
                        "raw-vision": vision,
                        "vision-alias": vision,
                        "embedding": {"model_type": "embedding"},
                        "hidden": {"model_type": "llm", "is_hidden": True},
                    },
                )
            )
        assert execvpe.call_args.args[1] == ["copilot", "--model", f"omlx/{expected}"]
        registry = json.loads((tmp_path / "providers.json").read_text())
        assert [entry["id"] for entry in registry["models"]] == ["text", "vision-alias"]
        model_inventory.assert_called_once()

    def test_catalog_respects_empty_public_inventory(self, model_inventory):
        model_inventory.side_effect = None
        model_inventory.return_value.json.return_value = {"data": []}
        config = copilot_provider_config(
            ctx(model="helper", models_status_map={"helper": {"model_type": "llm"}})
        )
        assert config["models"] == []

    def test_launch_without_chat_models_leaves_registry_untouched(
        self, tmp_path, monkeypatch
    ):
        path = tmp_path / "providers.json"
        path.write_text('{"customKey": true}')
        monkeypatch.setenv("COPILOT_PROVIDERS_CONFIG", str(path))
        with (
            patch("omlx.integrations.copilot.os.execvpe") as execvpe,
            pytest.raises(SystemExit, match="no chat models"),
        ):
            CopilotIntegration().launch(
                ctx(models_status_map={"embedding": {"model_type": "embedding"}})
            )
        execvpe.assert_not_called()
        assert path.read_text() == '{"customKey": true}'


class TestIntegrationSettings:
    def test_settings_dataclass(self):
        from omlx.settings import IntegrationSettings

        settings = IntegrationSettings()
        assert settings.copilot_model is None
        assert settings.codex_model is None
        assert settings.opencode_model is None
        assert settings.openclaw_model is None
        assert settings.hermes_model is None
        assert settings.pi_model is None
        assert settings.vibe_model is None
        assert settings.dsh_model is None
        assert settings.openclaw_tools_profile == "coding"

    def test_to_dict(self):
        from omlx.settings import IntegrationSettings

        settings = IntegrationSettings(
            codex_model="qwen3.5", vibe_model="local", dsh_model="Qwen3.8"
        )
        d = settings.to_dict()
        assert d["copilot_model"] is None
        assert d["codex_model"] == "qwen3.5"
        assert d["opencode_model"] is None
        assert d["hermes_model"] is None
        assert d["pi_model"] is None
        assert d["vibe_model"] == "local"
        assert d["dsh_model"] == "Qwen3.8"
        assert d["openclaw_tools_profile"] == "coding"

    def test_from_dict(self):
        from omlx.settings import IntegrationSettings

        settings = IntegrationSettings.from_dict(
            {
                "copilot_model": "gpt-oss",
                "codex_model": "llama",
                "opencode_model": "qwen",
                "hermes_model": "hermes-qwen",
                "vibe_model": "local",
                "dsh_model": "Qwen3.8",
            }
        )
        assert settings.copilot_model == "gpt-oss"
        assert settings.codex_model == "llama"
        assert settings.opencode_model == "qwen"
        assert settings.openclaw_model is None
        assert settings.hermes_model == "hermes-qwen"
        assert settings.pi_model is None
        assert settings.vibe_model == "local"
        assert settings.dsh_model == "Qwen3.8"

    def test_from_dict_empty(self):
        from omlx.settings import IntegrationSettings

        settings = IntegrationSettings.from_dict({})
        assert settings.codex_model is None
        assert settings.dsh_model is None


# ---------------------------------------------------------------------------
# DeepSeek Harness (dsh)
# ---------------------------------------------------------------------------

DSH_MODELS = [
    {
        "id": "Qwen3.8-27B-oQ5e-mtp",
        "name": "Qwen3.8-27B-oQ5e-mtp",
        "contextWindow": 131072,
        "maxTokens": 32768,
        "input": ["text"],
    },
    {
        "id": "qwen-vl",
        "name": "qwen-vl",
        "contextWindow": 32768,
        "maxTokens": 8192,
        "input": ["text", "image"],
    },
]


def make_dsh_bundle(root: Path, with_cli: bool = False) -> Path:
    """Create a fake DeepSeek Harness app bundle in ``root``."""
    return make_app_bundle(
        root, "DeepSeek Harness.app", bundle_id="com.deepseek.dsh", with_cli=with_cli
    )


def _route(patch_path: Path, protocol: str = "openai-responses") -> tuple[dict, dict]:
    data = yaml.safe_load(patch_path.read_text())
    pi_ai = next(e for e in data if e.get("id") == "llm-pi-ai")
    route = pi_ai["config"]["providers"]["omlx"]
    assert route["api"] == protocol
    return route, data


@pytest.fixture
def dsh_env(tmp_path, monkeypatch):
    """Write the harness home into tmp_path and stub the model list.

    Pointing OMLX_DSH_HOME at the scratch dir routes every harness file
    there — and exercises the override itself.
    """
    monkeypatch.setenv("OMLX_DSH_HOME", str(tmp_path))
    monkeypatch.setattr(
        DshIntegration, "_fetch_models", lambda self, c: [dict(m) for m in DSH_MODELS]
    )
    return tmp_path


class TestDshIntegration:
    def test_get_command(self):
        dsh = DshIntegration()
        cmd = dsh.get_command(ctx(model="Qwen3.8-27B-oQ5e-mtp"))
        assert "omlx launch dsh" in cmd
        assert "--model Qwen3.8-27B-oQ5e-mtp" in cmd

    def test_get_command_no_model(self):
        dsh = DshIntegration()
        assert dsh.get_command(ctx(model="")) == "omlx launch dsh"

    def test_type(self):
        assert DshIntegration().type == "config_file"

    def test_requires_no_interactive_model_selection(self):
        # dsh registers the whole model catalog; the model flag only seeds
        # the harness session default, so launch must not force a picker.
        assert DshIntegration().requires_model_selection is False
        # Every other integration keeps the picker semantics.
        assert OpenCodeIntegration().requires_model_selection is True
        assert PiIntegration().requires_model_selection is True

    def test_is_installed_with_app_bundle(self, tmp_path, monkeypatch):
        make_dsh_bundle(tmp_path)
        monkeypatch.setattr("omlx.integrations.dsh._APP_BUNDLE_ROOTS", (tmp_path,))
        assert DshIntegration().is_installed() is True
        assert find_dsh_app_bundle() == tmp_path / "DeepSeek Harness.app"

    def test_not_installed(self, tmp_path, monkeypatch):
        monkeypatch.setattr("omlx.integrations.dsh._APP_BUNDLE_ROOTS", (tmp_path,))
        assert DshIntegration().is_installed() is False
        assert find_dsh_app_bundle() is None

    def test_launch_without_bundle_exits(self, monkeypatch):
        monkeypatch.setattr("omlx.integrations.dsh.find_dsh_app_bundle", lambda: None)
        monkeypatch.setattr(DshIntegration, "configure", lambda self, c: None)
        with pytest.raises(SystemExit):
            DshIntegration().launch(ctx())

    def test_configure_writes_route_and_credential(self, dsh_env, monkeypatch):
        """One launch's configuration, for the shapes ``ctx`` can take.

        Every case writes a whole harness home of its own: the route lands in
        both patch layers (`dsh web` boots ``profiles/web``), the credential
        store gets the key's token, and the session default follows ``--model``.
        """
        # (name, ctx overrides, expected agent config, expected credential)
        cases = [
            (
                "no default model keeps the session default untouched",
                {"api_key": "sk-test"},
                None,
                "sk-test",
            ),
            # No API key configured: the ref still resolves (the dummy token the
            # base context supplies) so the route never fails MISSING_CREDENTIAL.
            (
                "a named model becomes the session default",
                {"model": "Qwen3.8-27B-oQ5e-mtp", "api_key": ""},
                {"provider": "omlx", "model": "Qwen3.8-27B-oQ5e-mtp"},
                "omlx",
            ),
        ]
        for index, (name, overrides, agent, token) in enumerate(cases):
            home = dsh_env / f"case-{index}"
            home.mkdir()
            monkeypatch.setenv("OMLX_DSH_HOME", str(home))

            DshIntegration().configure(ctx(**overrides))

            for profile in ("desktop", "web"):
                route, _ = _route(home / "profiles" / profile / "cordis.patch.yml")
                assert route["baseURL"] == "http://127.0.0.1:8000/v1", name
                assert route["apiKeyEnv"] == "OMLX_API_KEY", name
                assert [m["id"] for m in route["models"]] == [
                    m["id"] for m in DSH_MODELS
                ], name
                assert route["models"][0]["contextWindow"] == 131072, name
                assert route["models"][1]["input"] == ["text", "image"], name

            _, data = _route(home / "profiles" / "desktop" / "cordis.patch.yml")
            if agent is None:
                assert not any(e.get("id") == "agent-default-model" for e in data), name
            else:
                entry = next(e for e in data if e.get("id") == "agent-default-model")
                assert entry["config"] == agent, name

            creds = yaml.safe_load((home / ".credentials.yaml").read_text())
            assert creds["refs"]["OMLX_API_KEY"] == token, name

    def test_configure_exits_when_server_has_no_models(self, monkeypatch):
        monkeypatch.setattr(DshIntegration, "_fetch_models", lambda self, c: [])
        with pytest.raises(SystemExit):
            DshIntegration().configure(ctx())

    def test_fetch_models_reads_capacity_and_modalities(self):
        status_map = {
            "qwen-llm": {
                "id": "qwen-llm",
                "max_context_window": 65536,
                "max_tokens": 4096,
                "model_type": "llm",
            },
            "qwen-vl": {"id": "qwen-vl", "model_type": "vlm"},
        }

        models = DshIntegration()._fetch_models(ctx(models_status_map=status_map))

        assert [m["id"] for m in models] == ["qwen-llm", "qwen-vl"]
        assert models[0]["contextWindow"] == 65536
        assert models[0]["maxTokens"] == 4096
        assert models[0]["input"] == ["text"]
        assert models[1]["input"] == ["text", "image"]

    def test_fetch_models_uses_display_id_and_lists_it_once(self):
        # The status map holds an aliased model under its id and its alias;
        # the route must list the display id exactly once.
        record = {"id": "phys-id", "model_alias": "chat-id", "model_type": "llm"}

        models = DshIntegration()._fetch_models(
            ctx(models_status_map={"phys-id": record, "chat-id": record})
        )

        assert [m["id"] for m in models] == ["chat-id"]

    def test_fetch_models_skips_non_chat_and_hidden_models(self):
        status_map = {
            "chat-llm": {"id": "chat-llm", "model_type": "llm"},
            "embed-bert": {"id": "embed-bert", "model_type": "embedding"},
            "asr": {"id": "asr", "model_type": "audio_sts"},
            # No type in the record: unknown types stay in.
            "untyped": {"id": "untyped"},
            # Hidden from /v1/models, so it stays out of the route.
            "hidden": {"id": "hidden", "model_type": "llm", "is_hidden": True},
        }

        models = DshIntegration()._fetch_models(ctx(models_status_map=status_map))

        assert [m["id"] for m in models] == ["chat-llm", "untyped"]

    def test_fetch_models_falls_back_to_selected_model(self):
        with patch("requests.get", side_effect=Exception("server down")):
            models = DshIntegration()._fetch_models(ctx(model="only-model"))

        assert models == [{"id": "only-model", "name": "only-model", "input": ["text"]}]

    def test_fetch_models_lists_from_endpoint_only_when_status_map_is_empty(self):
        # Degraded launch: the launcher's status fetch failed (401 under
        # allow_unauthenticated_inference), so its map is empty and the
        # inventory comes from GET /v1/models — capacity keys stay absent.
        list_response = MagicMock()
        list_response.json.return_value = {
            "data": [
                {"id": "chat-llm", "model_type": "llm"},
                {"id": "embed-bert", "model_type": "embedding"},
            ]
        }
        with patch("requests.get", return_value=list_response) as get:
            models = DshIntegration()._fetch_models(ctx())
        assert [m["id"] for m in models] == ["chat-llm"]
        assert models[0] == {"id": "chat-llm", "name": "chat-llm", "input": ["text"]}
        assert get.call_count == 1

        # A populated map means the launcher already did the work: the
        # fallback must not fire a second inventory request.
        with patch("requests.get", side_effect=AssertionError("fallback fired")):
            models = DshIntegration()._fetch_models(
                ctx(models_status_map={"q": {"id": "q", "model_type": "llm"}})
            )
        assert [m["id"] for m in models] == ["q"]

    def test_launch_opens_app_and_scrubs_session_env(self, monkeypatch):
        calls = {}

        def fake_run(cmd, env=None, **kwargs):
            calls["cmd"] = cmd
            calls["env"] = env
            return MagicMock(returncode=0)

        monkeypatch.setattr(
            "omlx.integrations.dsh.find_dsh_app_bundle",
            lambda: Path("/Applications/DeepSeek Harness.app"),
        )
        monkeypatch.setattr("omlx.integrations.dsh._app_is_running", lambda: False)
        monkeypatch.setattr("omlx.integrations.dsh.subprocess.run", fake_run)
        monkeypatch.setattr(DshIntegration, "configure", lambda self, c: None)

        integration = DshIntegration()
        integration.launch(ctx())

        assert calls["cmd"] == [
            "open",
            "/Applications/DeepSeek Harness.app",
        ]
        for key in (
            "DSH_HOME",
            "DSH_SESSION_ID",
            "DSH_SESSION_JSONL",
            "DSH_SHELL",
            "DSH_PROFILE",
            "DSH_PROFILE_DIR",
        ):
            assert key not in calls["env"]


class TestDshPatchWriter:
    def test_creates_new_file(self, tmp_path):
        path = tmp_path / "cordis.patch.yml"
        write_dsh_patch(
            path, "http://127.0.0.1:8000/v1", DSH_MODELS, default_model="qwen-vl"
        )

        route, data = _route(path)
        assert route["baseURL"] == "http://127.0.0.1:8000/v1"
        assert [m["id"] for m in route["models"]] == [m["id"] for m in DSH_MODELS]
        assert isinstance(data, list) and data[0]["id"] == "llm-pi-ai"

        # The harness refuses duplicate mapping keys, so each key lands once.
        out = path.read_text()
        assert out.count("providers:") == 1
        assert out.count("provider: omlx") == 1

    def test_duplicate_keys_are_refused(self, tmp_path):
        path = tmp_path / "cordis.patch.yml"
        seed = (
            "- id: llm-pi-ai\n"
            '  name: "@deepseek-ai/dsh-llm-pi-ai"\n'
            "  config:\n"
            "    providers:\n"
            "      omlx:\n"
            "        models:\n"
            "          - id: x\n"
            "    providers:\n"
            "      other: {}\n"
        )
        path.write_text(seed)

        with pytest.raises(DshConfigShapeError, match="duplicate key"):
            write_dsh_patch(path, "http://127.0.0.1:8000/v1", DSH_MODELS)
        assert path.read_text() == seed

    def test_replaces_route_and_preserves_everything_else(self, tmp_path):
        path = tmp_path / "cordis.patch.yml"
        path.write_text(
            "# header comment kept\n"
            "- id: llm-pi-ai\n"
            '  name: "@deepseek-ai/dsh-llm-pi-ai"\n'
            "  config:\n"
            "    providers:\n"
            "      # 用户的旧注释\n"
            "      omlx:\n"
            "        displayName: omlx\n"
            "        api: openai-completions\n"
            '        baseURL: "http://127.0.0.1:8000/v1"\n'
            "        models:\n"
            "          - id: Stale-Model\n"
            "            name: Stale-Model\n"
            "      opencode-go1:\n"
            "        displayName: OpenCode-Go\n"
            "        # 分组＝协议\n"
            "        api: openai-completions\n"
            '        baseURL: "https://opencode.ai/zen/go/v1"\n'
            "        models:\n"
            "          - id: mimo-v2.6-flash\n"
            "            name: mimo-v2.6-flash\n"
            "- id: ui-chat\n"
            '  name: "@deepseek-ai/dsh-client-ui-chat"\n'
            "  config:\n"
            "    transcriptView: standard\n"
        )

        write_dsh_patch(path, "http://127.0.0.1:9000/v1", DSH_MODELS)
        out = path.read_text()

        # The managed route was replaced with the full catalog.
        route, data = _route(path)
        assert route["baseURL"] == "http://127.0.0.1:9000/v1"
        assert [m["id"] for m in route["models"]] == [m["id"] for m in DSH_MODELS]
        assert "Stale-Model" not in out

        # Everything the user did not ask us to manage survives.
        assert "# header comment kept" in out
        assert "# 分组＝协议" in out
        assert "opencode-go1" in yaml.safe_load(out)[0]["config"]["providers"]
        assert data[-1]["id"] == "ui-chat"
        assert data[-1]["config"] == {"transcriptView": "standard"}

        # A timestamped backup of the previous file exists.
        assert any(tmp_path.glob("cordis.patch.*.bak"))

    # Seeds for `test_existing_files_are_patched_in_place`: patch layers that
    # already carry something the write has to keep or replace.
    _AGENT_ENTRY = (
        "- id: agent-default-model\n"
        '  name: "@deepseek-ai/dsh-agent-default-model"\n'
        "  config:\n"
        "    provider: opencode-go1\n"
        '    model: "mimo-v2.6-flash"\n'
    )
    _PI_AI_ENTRY = (
        "- id: llm-pi-ai\n"
        '  name: "@deepseek-ai/dsh-llm-pi-ai"\n'
        "  config:\n"
        "    providers:\n"
        "      omlx:\n"
        "        api: openai-completions\n"
        '        baseURL: "http://127.0.0.1:8000/v1"\n'
        "        models:\n"
        "          - id: x\n"
    )

    def test_existing_files_are_patched_in_place(self, tmp_path):
        """Write a seeded patch layer, re-read it, and check what landed.

        Covers the shapes a patch layer can be in — a plain entry, an entry
        whose nested value is an empty flow container — and the two default
        model cases, with and without a `--model`.
        """
        # (name, seed, default_model, expected agent config or None)
        cases = [
            (
                "no default model leaves the agent entry untouched",
                self._AGENT_ENTRY,
                None,
                {"provider": "opencode-go1", "model": "mimo-v2.6-flash"},
            ),
            (
                "a default model rewrites the existing agent entry",
                self._AGENT_ENTRY + self._PI_AI_ENTRY,
                "Qwen3.8-27B-oQ5e-mtp",
                {"provider": "omlx", "model": "Qwen3.8-27B-oQ5e-mtp"},
            ),
            (
                "an empty flow config is rewritten",
                '- id: llm-pi-ai\n  name: "@deepseek-ai/dsh-llm-pi-ai"\n  config: {}\n',
                None,
                None,
            ),
            (
                "an empty flow providers is rewritten",
                "- id: llm-pi-ai\n"
                '  name: "@deepseek-ai/dsh-llm-pi-ai"\n'
                "  config:\n"
                "    providers: {}\n",
                None,
                None,
            ),
        ]
        for index, (name, seed, default_model, agent) in enumerate(cases):
            path = tmp_path / f"patch-{index}.yml"
            path.write_text(seed)

            write_dsh_patch(
                path,
                "http://127.0.0.1:8000/v1",
                DSH_MODELS,
                default_model=default_model,
            )

            route, data = _route(path)
            assert route["baseURL"] == "http://127.0.0.1:8000/v1", name
            assert [m["id"] for m in route["models"]] == [
                m["id"] for m in DSH_MODELS
            ], name
            entries = {e.get("id"): e for e in data if isinstance(e, dict)}
            if agent is None:
                assert "agent-default-model" not in entries, name
            else:
                assert entries["agent-default-model"]["config"] == agent, name

    def test_populated_inline_config_is_refused(self, tmp_path):
        path = tmp_path / "cordis.patch.yml"
        path.write_text(
            "- id: llm-pi-ai\n"
            '  name: "@deepseek-ai/dsh-llm-pi-ai"\n'
            "  config: {retryPolicy: {mode: normal}}\n"
        )

        with pytest.raises(DshConfigShapeError):
            write_dsh_patch(path, "http://127.0.0.1:8000/v1", DSH_MODELS)

        # The refusal never overwrote the user's file.
        assert "retryPolicy" in path.read_text()

    def test_refuses_empty_model_list(self, tmp_path):
        path = tmp_path / "cordis.patch.yml"
        with pytest.raises(DshConfigShapeError):
            write_dsh_patch(path, "http://127.0.0.1:8000/v1", [])
        assert not path.exists()

    def test_protocol_env_override(self, tmp_path, monkeypatch):
        path = tmp_path / "cordis.patch.yml"
        monkeypatch.setenv("OMLX_DSH_API", "openai-completions")
        write_dsh_patch(path, "http://127.0.0.1:8000/v1", DSH_MODELS)
        _route(path, protocol="openai-completions")

        monkeypatch.setenv("OMLX_DSH_API", "bogus")
        with pytest.raises(DshConfigShapeError):
            write_dsh_patch(path, "http://127.0.0.1:8000/v1", DSH_MODELS)

    def test_js_tags_do_not_break_parsing(self, tmp_path):
        # The patch layer allows `!!js` expressions; a route update must not
        # choke on them or drop them. Both shapes matter: a tag the reader
        # cannot construct aborts the write, and a tag inside the entry being
        # rewritten (or in a sibling entry) must survive it.
        path = tmp_path / "cordis.patch.yml"
        path.write_text(
            "- id: llm-pi-ai\n"
            '  name: "@deepseek-ai/dsh-llm-pi-ai"\n'
            "  config:\n"
            "    retryPolicy: !!js/object \"{ mode: 'normal' }\"\n"
            "    providers:\n"
            "      omlx:\n"
            "        api: openai-completions\n"
            '        baseURL: "http://127.0.0.1:8000/v1"\n'
            "        models:\n"
            "          - id: x\n"
            "- id: ui-chat\n"
            '  name: "@deepseek-ai/dsh-client-ui-chat"\n'
            "  config:\n"
            '    transcriptView: !!js/string "standard"\n'
        )

        write_dsh_patch(path, "http://127.0.0.1:9000/v1", DSH_MODELS)
        out = path.read_text()

        # The tagged values are still there, tag and payload included.
        assert "retryPolicy: !!js/object \"{ mode: 'normal' }\"" in out
        assert 'transcriptView: !!js/string "standard"' in out

        # And the result still loads: the route moved, the tags did not.
        from omlx.integrations.dsh import _parse_yaml

        data = _parse_yaml(out, "the written patch")
        entry = next(e for e in data if e.get("id") == "llm-pi-ai")
        assert entry["config"]["retryPolicy"] == "{ mode: 'normal' }"
        assert entry["config"]["providers"]["omlx"]["baseURL"] == (
            "http://127.0.0.1:9000/v1"
        )
        assert [m["id"] for m in entry["config"]["providers"]["omlx"]["models"]] == [
            m["id"] for m in DSH_MODELS
        ]


class TestDshCredentialsRef:
    def test_each_store_shape_gains_the_ref(self, tmp_path):
        """Write a seeded credential store, re-read it, and check the ref.

        The store is hand-edited, so every shape it can be in gets a case: an
        existing block-style section (with records beside it), a section
        missing the ref, no section at all, an empty flow container, and no
        file yet.
        """
        # (name, seed or None, value, expected refs, expected records)
        cases = [
            (
                "updates an existing ref and keeps the others",
                "version: 1\n"
                "records:\n"
                "  deepseek-account-platform/default:\n"
                "    kind: token\n"
                "    payload:\n"
                '      token: "secret"\n'
                "refs:\n"
                '  DEEPSEEK_API_KEY: "dk"\n'
                '  OMLX_API_KEY: "stale"\n',
                "sk-fresh",
                {"DEEPSEEK_API_KEY": "dk", "OMLX_API_KEY": "sk-fresh"},
                {
                    "deepseek-account-platform/default": {
                        "kind": "token",
                        "payload": {"token": "secret"},
                    }
                },
            ),
            (
                "appends a missing ref to an existing section",
                'version: 1\nrecords: {}\nrefs:\n  DEEPSEEK_API_KEY: "dk"\n',
                "sk-new",
                {"DEEPSEEK_API_KEY": "dk", "OMLX_API_KEY": "sk-new"},
                {},
            ),
            (
                "appends a refs section when missing",
                "version: 1\nrecords: {}\n",
                "sk-new",
                {"OMLX_API_KEY": "sk-new"},
                {},
            ),
            (
                "rewrites an inline empty refs as a block",
                "version: 1\nrecords: {}\nrefs: {}\n",
                "sk-new",
                {"OMLX_API_KEY": "sk-new"},
                {},
            ),
            ("creates a missing file", None, "sk-new", {"OMLX_API_KEY": "sk-new"}, {}),
        ]
        for index, (name, seed, value, refs, records) in enumerate(cases):
            path = tmp_path / f"credentials-{index}.yaml"
            if seed is not None:
                path.write_text(seed)

            write_credentials_ref(path, "OMLX_API_KEY", value)

            data = yaml.safe_load(path.read_text())
            assert data["version"] == 1, name
            assert data["records"] == records, name
            assert data["refs"] == refs, name
            # A store that existed is backed up first; a new one has nothing to
            # back up.
            backups = list(tmp_path.glob(f"credentials-{index}.*.bak"))
            assert bool(backups) == (seed is not None), name
            if seed is None:
                assert path.stat().st_mode & 0o777 == 0o600, name
