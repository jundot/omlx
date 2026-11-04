# SPDX-License-Identifier: Apache-2.0
"""
CLI tests for oMLX.

Tests CLI argument parsing, command setup, and help text.
Note: Configuration validation tests are in test_config.py.
"""

import argparse
import json
import os
import socket
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import requests

from omlx._version import __version__
from omlx.cli import _migrate_saved_network_auth, serve_command
from omlx.settings import GlobalSettings


@pytest.fixture
def empty_gateway_response():
    response = MagicMock()
    response.json.return_value = {"data": []}
    return response


class TestCLIModule:
    """Tests for CLI module existence and basic functionality."""

    def test_cli_module_importable(self):
        """Test that CLI module can be imported."""
        from omlx import cli

        assert hasattr(cli, "main")

    def test_cli_has_serve_command(self):
        """Test that CLI has serve command setup."""
        from omlx import cli

        # The module should have the main entry point
        assert callable(cli.main)

    @pytest.mark.parametrize(
        ("name", "value"),
        [
            ("AGX_RELAX_CDM_CTXSTORE_TIMEOUT", "1"),
            ("MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS", "1000"),
        ],
    )
    def test_package_import_sets_metal_env_defaults(self, name, value):
        code = f"import os, omlx; print(os.environ.get({name!r}))"
        env = {k: v for k, v in os.environ.items() if k != name}
        default = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        explicit = subprocess.run(
            [sys.executable, "-c", code],
            env={**env, name: "0"},
            capture_output=True,
            text=True,
            timeout=30,
        )
        expected = value if sys.platform == "darwin" else "None"
        assert default.stdout.strip() == expected
        assert explicit.stdout.strip() == "0"


class TestCLIHelp:
    """Tests for CLI help functionality."""

    def test_main_help(self):
        """Test main CLI help output."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        # Should succeed with help
        assert result.returncode == 0
        # Should show available commands
        assert "serve" in result.stdout.lower()

    def test_main_version(self):
        """Test main CLI version output."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "--version"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode == 0
        assert result.stdout.strip() == __version__
        assert result.stderr == ""

    def test_serve_help(self):
        """Test serve command help output."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "serve", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        # Should succeed with help
        assert result.returncode == 0
        # Should show serve options
        stdout_lower = result.stdout.lower()
        assert "host" in stdout_lower
        assert "port" in stdout_lower
        assert "model-dir" in stdout_lower

    def test_lifecycle_commands_in_main_help(self):
        """Test start/stop/restart lifecycle commands are exposed."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode == 0
        stdout_lower = result.stdout.lower()
        assert "start" in stdout_lower
        assert "stop" in stdout_lower
        assert "restart" in stdout_lower


class TestLifecycleCommand:
    """Tests for managed background server lifecycle commands."""

    @staticmethod
    def _args(command, **overrides):
        values = {"command": command, "timeout": 1.0, "no_wait": False}
        values.update(overrides)
        return SimpleNamespace(**values)

    def test_app_bundle_stop_without_running_app_is_success(self, monkeypatch, capsys):
        """`omlx stop` must not launch the macOS app just to stop it."""
        from omlx import cli
        import omlx.utils.install as install

        monkeypatch.setattr(install, "is_app_bundle", lambda: True)
        monkeypatch.setattr(install, "is_homebrew", lambda: False)
        monkeypatch.setattr(cli, "_send_app_control", MagicMock(side_effect=OSError))
        monkeypatch.setattr(cli, "_open_macos_app", MagicMock())

        assert cli.lifecycle_command(self._args("stop")) == 0
        assert capsys.readouterr().out.strip() == "oMLX stopped"
        cli._open_macos_app.assert_not_called()

    def test_app_bundle_start_sends_command_and_waits(self, monkeypatch):
        """`omlx start` asks the app to start and waits for a running state."""
        from omlx import cli
        import omlx.utils.install as install

        monkeypatch.setattr(install, "is_app_bundle", lambda: True)
        monkeypatch.setattr(install, "is_homebrew", lambda: False)
        send = MagicMock(return_value={"ok": True, "state": "starting", "port": 8000})
        wait = MagicMock(return_value={"ok": True, "state": "running", "port": 8000})
        monkeypatch.setattr(cli, "_send_app_control_with_launch", send)
        monkeypatch.setattr(cli, "_wait_app_control_state", wait)

        assert cli.lifecycle_command(self._args("start")) == 0
        send.assert_called_once_with("start", timeout=1.0)
        wait.assert_called_once_with({"running", "unresponsive"}, 1.0)

    def test_homebrew_start_delegates_to_brew_services(self, monkeypatch):
        """Homebrew installs use the Homebrew service supervisor."""
        from omlx import cli
        import omlx.utils.install as install

        monkeypatch.setattr(install, "is_app_bundle", lambda: False)
        monkeypatch.setattr(install, "is_homebrew", lambda: True)
        run_brew = MagicMock(return_value=0)
        monkeypatch.setattr(cli, "_run_brew_services", run_brew)

        assert cli.lifecycle_command(self._args("start")) == 0
        run_brew.assert_called_once_with("start")


class TestCLIEntryPoint:
    """Tests for CLI entry point functionality."""

    def test_module_runnable(self):
        """Test that CLI module is runnable."""
        # Should not crash when running with --help
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode == 0

    def test_invalid_command_error(self):
        """Test error handling for invalid command."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "invalid_command"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        # Should fail with non-zero exit code
        assert result.returncode != 0

    def test_no_command_shows_help(self):
        """Test that no command shows help."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        # Should exit with non-zero (no command provided)
        assert result.returncode != 0


class TestServeCommandOptions:
    """Tests for serve command options via help output."""

    def test_serve_has_model_dir_option(self):
        """Test that serve command has --model-dir option."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "serve", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert "--model-dir" in result.stdout

    def test_serve_has_no_max_memory_options(self):
        """The --max-model-memory and --max-process-memory CLI flags are removed."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "serve", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert "--max-model-memory" not in result.stdout
        assert "--max-process-memory" not in result.stdout

    def test_serve_has_memory_guard_options(self):
        """Test that serve command exposes memory guard controls."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "serve", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert "--memory-guard" in result.stdout
        assert "--memory-guard-gb" in result.stdout
        assert "safe" in result.stdout
        assert "balanced" in result.stdout
        assert "aggressive" in result.stdout

    def test_serve_no_model_specific_options(self):
        """Test that serve command does not have model-specific options (managed via admin page)."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "serve", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        # These options are now managed via admin page, not CLI
        assert "--pin" not in result.stdout
        assert "--default-model" not in result.stdout
        assert "--max-tokens" not in result.stdout
        assert "--temperature" not in result.stdout
        assert "--top-p" not in result.stdout
        assert "--top-k" not in result.stdout
        assert "--force-sampling" not in result.stdout

    def test_serve_has_host_port_options(self):
        """Test that serve command has --host and --port options."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "serve", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert "--host" in result.stdout
        assert "--port" in result.stdout

    def test_serve_has_scheduler_options(self):
        """Test that serve command has scheduler options."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "serve", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert "--max-concurrent-requests" in result.stdout
        assert "--embedding-batch-size" in result.stdout
        assert "--max-audio-upload-size" in result.stdout
        assert "settings.json" in result.stdout
        assert "Default: 100MB" not in result.stdout

    def test_serve_has_cache_options(self):
        """Test that serve command has cache options."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "serve", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert "--paged-ssd-cache-dir" in result.stdout
        assert "--paged-ssd-cache-max-size" in result.stdout
        assert "--no-cache" in result.stdout

    def test_serve_has_mcp_option(self):
        """Test that serve command has --mcp-config option."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "serve", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert "--mcp-config" in result.stdout

    def test_serve_has_base_path_option(self):
        """Test that serve command has --base-path option."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "serve", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert "--base-path" in result.stdout

    def test_serve_has_api_key_option(self):
        """Test that serve command has --api-key option."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "serve", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert "--api-key" in result.stdout


class TestLaunchCommandOptions:
    """Tests for launch command options via help output."""

    def test_launch_has_host_port_options(self):
        """Test that launch command has --host and --port options."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "launch", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode == 0
        assert "--host" in result.stdout
        assert "--port" in result.stdout

    def test_launch_has_model_option(self):
        """Test that launch command has --model option."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "launch", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert "--model" in result.stdout

    def test_launch_has_claude_tier_options(self):
        """Claude tier options should remain accepted for copied app commands."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "launch", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert "--opus" in result.stdout
        assert "--sonnet" in result.stdout
        assert "--haiku" in result.stdout

    def test_launch_has_cross_session_option(self):
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "launch", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert "--cross-session" in result.stdout

    def test_launch_lists_hermes(self):
        """Test that launch help lists Hermes as an available integration."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "launch", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode == 0
        assert "hermes" in result.stdout
        assert "Hermes Agent" in result.stdout

    def test_launch_lists_codex_app(self):
        """Test that launch help lists the Codex Desktop App target."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "launch", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode == 0
        assert "codex_app" in result.stdout
        assert "Codex App" in " ".join(result.stdout.split())

    def test_launch_lists_dsh(self):
        """Test that launch help lists the DeepSeek Harness target."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "launch", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode == 0
        assert "dsh" in result.stdout
        assert "DeepSeek Harness" in " ".join(result.stdout.split())


class TestLaunchCommandFunction:
    """Tests for launch command runtime behavior."""

    @pytest.fixture(autouse=True)
    def mock_model_load(self):
        with patch("requests.post") as post:
            yield post

    @pytest.mark.parametrize("tool", ["codex", "codex_app", "copilot", "opencode"])
    @pytest.mark.parametrize(
        ("requested_model", "saved_model", "default_model", "expected_model"),
        [
            (None, None, None, "vision-alias"),
            (None, None, "text-model", "text-model"),
            (None, None, "raw-vision-id", "vision-alias"),
            (None, None, "vision-alias", "vision-alias"),
            (None, "vision-alias", "text-model", "vision-alias"),
            (None, "removed-model", "text-model", "text-model"),
            (None, None, "removed-model", "vision-alias"),
            (None, None, "hidden-model", "vision-alias"),
            (None, None, "embedding-model", "vision-alias"),
            ("text-model", "vision-alias", "vision-alias", "text-model"),
            ("embedding-model", None, "text-model", None),
            ("image-model", None, "text-model", None),
            ("helper-model", None, "text-model", None),
            ("embeddinggemma", None, "text-model", None),
        ],
    )
    def test_codex_uses_native_picker_with_all_chat_models(
        self,
        tool,
        requested_model,
        saved_model,
        default_model,
        expected_model,
        mock_model_load,
    ):
        from omlx.cli import launch_command

        integration = MagicMock()
        integration.display_name = "Codex"
        integration.is_installed.return_value = True
        health_response = MagicMock()
        health_response.json.return_value = {"default_model": default_model}
        status_response = MagicMock()
        status_response.ok = True
        status_response.json.return_value = {
            "models": [
                {
                    "id": "raw-vision-id",
                    "model_alias": "vision-alias",
                    "model_type": "vlm",
                    "max_context_window": 131072,
                    "enable_thinking": True,
                    "reasoning_effort_options": ["xhigh", "medium", "low"],
                    "reasoning_effort_default": "xhigh",
                    "loaded": False,
                },
                {
                    "id": "text-model",
                    "model_type": "llm",
                    "max_context_window": 8192,
                    "enable_thinking": False,
                    "loaded": True,
                },
                {"id": "embedding-model", "model_type": "embedding"},
                {"id": "helper-model", "model_type": "llm", "is_helper": True},
                {
                    "id": "embeddinggemma",
                    "model_type": "vlm",
                    "config_model_type": "embedding_gemma2",
                },
                {"id": "hidden-model", "model_type": "llm", "is_hidden": True},
                {"id": "audio-model", "model_type": "stt"},
                {"id": "image-model", "model_type": "llm", "engine_type": "image"},
            ]
        }
        models_response = MagicMock()
        models_response.json.return_value = {
            "data": [
                {"id": "vision-alias"},
                {"id": "text-model"},
                {"id": "embedding-model"},
                {"id": "helper-model"},
                {"id": "embeddinggemma"},
                {"id": "audio-model"},
                {"id": "image-model"},
            ]
        }
        if default_model in ("raw-vision-id", "vision-alias"):
            models_response.json.return_value["data"][:2] = [
                {"id": "text-model"},
                {"id": "vision-alias"},
            ]
        settings = SimpleNamespace(
            server=SimpleNamespace(host="127.0.0.1", port=8000),
            auth=SimpleNamespace(api_key="saved-key"),
            integrations=SimpleNamespace(
                codex_model=saved_model,
                copilot_model=saved_model,
                opencode_model=saved_model,
            ),
            claude_code=None,
        )
        args = argparse.Namespace(
            tool=tool,
            host=None,
            port=None,
            api_key=None,
            model=requested_model,
        )
        with (
            patch(
                "requests.get",
                side_effect=[health_response, status_response, models_response],
            ) as get,
            patch("omlx.integrations.get_integration", return_value=integration),
            patch("omlx.settings.GlobalSettings.load", return_value=settings),
        ):
            if expected_model is None:
                with pytest.raises(SystemExit) as exc:
                    launch_command(args)
                assert exc.value.code == 1
            else:
                launch_command(args, extra_args=["--example-flag"])

        integration.select_model.assert_not_called()
        if expected_model is None:
            integration.launch.assert_not_called()
            mock_model_load.assert_not_called()
            return
        context = integration.launch.call_args.args[0]
        assert context.model == expected_model
        assert context.extra_args == ("--example-flag",)
        catalog = {model.id: model for model in context.models}
        assert set(catalog) == {"vision-alias", "text-model"}
        assert catalog["vision-alias"].model_type == "vlm"
        assert catalog["vision-alias"].context_window == 131072
        assert catalog["vision-alias"].reasoning is True
        assert catalog["vision-alias"].reasoning_effort_options == (
            "xhigh",
            "medium",
            "low",
        )
        assert catalog["vision-alias"].reasoning_effort_default == "xhigh"
        if expected_model == "vision-alias":
            assert context.reasoning_effort_options == ("xhigh", "medium", "low")
            assert context.reasoning_effort_default == "xhigh"
        assert catalog["text-model"].context_window == 8192
        assert catalog["text-model"].reasoning is False
        assert get.call_args.kwargs["headers"] == {"Authorization": "Bearer saved-key"}
        # Auto-selected defaults are not warmed; text-model is already loaded.
        mock_model_load.assert_not_called()

    @pytest.mark.parametrize(
        ("requested", "saved_model", "default_model", "expected"),
        [
            ("requested", None, None, "requested"),
            (None, "raw-model", None, "served-alias"),
            (None, None, "raw-model", "served-alias"),
            (None, None, None, ""),
        ],
    )
    def test_opencode_failed_discovery_preserves_selection_without_inventing_catalog(
        self, capsys, requested, saved_model, default_model, expected
    ):
        import requests

        from omlx.cli import launch_command

        integration = MagicMock()
        integration.display_name = "OpenCode"
        integration.is_installed.return_value = True
        integration.requires_model_selection = True
        health = MagicMock()
        health.json.return_value = {"default_model": default_model}
        status = MagicMock()
        status.ok = bool(expected)
        status.json.return_value = {
            "models": [
                {"id": "requested", "loaded": True},
                {
                    "id": "raw-model",
                    "model_alias": "served-alias",
                    "model_type": "llm",
                    "loaded": True,
                }
            ]
        }
        settings = SimpleNamespace(
            server=SimpleNamespace(host="127.0.0.1", port=8000),
            auth=SimpleNamespace(api_key=""),
            integrations=SimpleNamespace(opencode_model=saved_model),
            claude_code=None,
        )
        args = argparse.Namespace(
            tool="opencode", host=None, port=None, api_key=None, model=requested
        )
        with (
            patch("requests.get", side_effect=[health, status, requests.Timeout()]),
            patch("omlx.integrations.get_integration", return_value=integration),
            patch("omlx.settings.GlobalSettings.load", return_value=settings),
        ):
            launch_command(args)
        context = integration.launch.call_args.args[0]
        assert context.model == expected
        assert context.models == ()
        assert context.models_discovery_succeeded is False
        assert "could not list oMLX models" in capsys.readouterr().out

    def test_opencode_rejects_non_chat_model_from_inventory_without_status(self):
        from omlx.cli import launch_command

        integration = MagicMock()
        integration.display_name = "OpenCode"
        integration.is_installed.return_value = True
        health = MagicMock()
        health.json.return_value = {}
        status = MagicMock()
        status.ok = False
        listing = MagicMock()
        listing.json.return_value = {
            "data": [{"id": "embedding-model", "model_type": "embedding"}]
        }
        settings = SimpleNamespace(
            server=SimpleNamespace(host="127.0.0.1", port=8000),
            auth=SimpleNamespace(api_key=""),
            claude_code=None,
        )
        args = argparse.Namespace(
            tool="opencode", host=None, port=None, api_key=None, model="embedding-model"
        )
        with (
            patch("requests.get", side_effect=[health, status, listing]),
            patch("omlx.integrations.get_integration", return_value=integration),
            patch("omlx.settings.GlobalSettings.load", return_value=settings),
            pytest.raises(SystemExit) as exc,
        ):
            launch_command(args)
        assert exc.value.code == 1
        integration.launch.assert_not_called()

    @pytest.mark.parametrize("requested", [True, False])
    def test_opencode_uses_served_alias_for_raw_model_id(self, requested):
        from omlx.cli import launch_command

        integration = MagicMock()
        integration.display_name = "OpenCode"
        integration.is_installed.return_value = True
        health = MagicMock()
        health.json.return_value = {"default_model": "different"}
        status = MagicMock()
        status.json.return_value = {
            "models": [
                {
                    "id": "raw-model",
                    "model_alias": "served-alias",
                    "model_type": "llm",
                    "loaded": True,
                }
            ]
        }
        listing = MagicMock()
        listing.json.return_value = {
            "data": [{"id": "different"}, {"id": "served-alias"}]
        }
        settings = SimpleNamespace(
            server=SimpleNamespace(host="127.0.0.1", port=8000),
            auth=SimpleNamespace(api_key=""),
            integrations=SimpleNamespace(opencode_model="raw-model"),
            claude_code=None,
        )
        args = argparse.Namespace(
            tool="opencode",
            host=None,
            port=None,
            api_key=None,
            model="raw-model" if requested else None,
        )
        with (
            patch("requests.get", side_effect=[health, status, listing]),
            patch("omlx.integrations.get_integration", return_value=integration),
            patch("omlx.settings.GlobalSettings.load", return_value=settings),
        ):
            launch_command(args)
        assert integration.launch.call_args.args[0].model == "served-alias"

    @pytest.mark.parametrize("tool", ["codex", "codex_app", "copilot"])
    @pytest.mark.parametrize("load_failure", [None, "http", "timeout"])
    def test_codex_warms_selected_profile_before_launch(
        self, tool, load_failure, mock_model_load, capsys
    ):
        import requests

        from omlx.cli import launch_command

        integration = MagicMock()
        integration.display_name = "Codex"
        integration.is_installed.return_value = True
        health_response = MagicMock()
        health_response.json.return_value = {"default_model": "first"}
        status_response = MagicMock()
        status_response.json.return_value = {
            "models": [
                {
                    "id": "coding-profile",
                    "source_model_id": "raw-model",
                    "model_type": "llm",
                    "loaded": False,
                }
            ]
        }
        models_response = MagicMock()
        models_response.json.return_value = {"data": [{"id": "coding-profile"}]}
        settings = SimpleNamespace(
            server=SimpleNamespace(host="127.0.0.1", port=8000),
            auth=SimpleNamespace(api_key="key"),
            claude_code=None,
        )
        if load_failure == "http":
            mock_model_load.return_value.raise_for_status.side_effect = (
                requests.HTTPError("warm-up rejected")
            )
        elif load_failure == "timeout":
            mock_model_load.side_effect = requests.Timeout("warm-up timed out")
        integration.launch.side_effect = (
            lambda context: mock_model_load.assert_called_once()
        )
        args = argparse.Namespace(
            tool=tool, host=None, port=None, api_key=None, model="coding-profile"
        )
        with (
            patch(
                "requests.get",
                side_effect=[health_response, status_response, models_response],
            ),
            patch("omlx.integrations.get_integration", return_value=integration),
            patch("omlx.settings.GlobalSettings.load", return_value=settings),
        ):
            launch_command(args)

        mock_model_load.assert_called_once_with(
            "http://127.0.0.1:8000/v1/models/raw-model/load",
            headers={"Authorization": "Bearer key"},
            params={"wait": "false"},
            timeout=3,
        )
        assert integration.launch.call_args.args[0].model == "coding-profile"
        assert ("Warning: could not warm up" in capsys.readouterr().out) == (
            load_failure is not None
        )

    @pytest.mark.parametrize("tool", ["codex", "codex_app", "copilot"])
    def test_codex_model_listing_failure_keeps_explicit_model(self, tool, capsys):
        import requests

        from omlx.cli import launch_command

        integration = MagicMock()
        integration.display_name = "Codex"
        integration.is_installed.return_value = True
        health_response = MagicMock()
        status_response = MagicMock()
        status_response.ok = False
        settings = SimpleNamespace(
            server=SimpleNamespace(host="127.0.0.1", port=8000),
            auth=SimpleNamespace(api_key=""),
            claude_code=None,
        )
        args = argparse.Namespace(
            tool=tool, host=None, port=None, api_key=None, model="explicit"
        )
        with (
            patch(
                "requests.get",
                side_effect=[
                    health_response,
                    status_response,
                    requests.ConnectionError("offline"),
                ],
            ),
            patch("omlx.integrations.get_integration", return_value=integration),
            patch("omlx.settings.GlobalSettings.load", return_value=settings),
        ):
            launch_command(args)
        context = integration.launch.call_args.args[0]
        assert context.model == "explicit"
        assert context.models == ()
        integration.select_model.assert_not_called()
        assert "Only the requested model" in capsys.readouterr().out

    def test_codex_uses_public_context_limit_when_status_unavailable(self):
        from omlx.cli import launch_command

        integration = MagicMock()
        integration.is_installed.return_value = True
        health_response = MagicMock()
        status_response = MagicMock()
        status_response.ok = False
        models_response = MagicMock()
        models_response.json.return_value = {
            "data": [{"id": "model", "max_model_len": 16384}]
        }
        settings = SimpleNamespace(
            server=SimpleNamespace(host="127.0.0.1", port=8000),
            auth=SimpleNamespace(api_key=""),
            integrations=SimpleNamespace(codex_model=None),
            claude_code=None,
        )
        args = argparse.Namespace(
            tool="codex", host=None, port=None, api_key=None, model=None
        )
        with (
            patch(
                "requests.get",
                side_effect=[health_response, status_response, models_response],
            ),
            patch("omlx.integrations.get_integration", return_value=integration),
            patch("omlx.settings.GlobalSettings.load", return_value=settings),
        ):
            launch_command(args)
        assert integration.launch.call_args.args[0].models[0].context_window == 16384
        integration.select_model.assert_not_called()

    @pytest.mark.parametrize("tool", ["codex", "codex_app"])
    def test_codex_without_chat_models_exits(self, tool):
        from omlx.cli import launch_command

        integration = MagicMock()
        health_response = MagicMock()
        status_response = MagicMock()
        status_response.ok = False
        models_response = MagicMock()
        models_response.json.return_value = {"data": []}
        settings = SimpleNamespace(
            server=SimpleNamespace(host="127.0.0.1", port=8000),
            auth=SimpleNamespace(api_key=""),
            claude_code=None,
        )
        args = argparse.Namespace(
            tool=tool, host=None, port=None, api_key=None, model=None
        )
        with (
            patch(
                "requests.get",
                side_effect=[health_response, status_response, models_response],
            ),
            patch("omlx.integrations.get_integration", return_value=integration),
            patch("omlx.settings.GlobalSettings.load", return_value=settings),
            pytest.raises(SystemExit) as exc,
        ):
            launch_command(args)
        assert exc.value.code == 1
        integration.launch.assert_not_called()
        integration.select_model.assert_not_called()

    def test_launch_command_passes_model_type_to_integration(self):
        """VLM model metadata should be forwarded to integrations."""
        from omlx.cli import launch_command

        integration = MagicMock()
        integration.display_name = "OpenCode"
        integration.is_installed.return_value = True

        health_response = MagicMock()
        health_response.raise_for_status.return_value = None

        status_response = MagicMock()
        status_response.ok = True
        status_response.json.return_value = {
            "models": [
                {
                    "id": "qwen2.5-vl",
                    "model_type": "vlm",
                    "max_context_window": 32768,
                    "max_tokens": 8192,
                }
            ]
        }

        settings = MagicMock()
        settings.server.host = "127.0.0.1"
        settings.server.port = 8000

        args = argparse.Namespace(
            tool="opencode",
            host=None,
            port=None,
            api_key="test-key",
            model="qwen2.5-vl",
            tools_profile="coding",
        )

        models_response = MagicMock()
        models_response.json.return_value = {"data": [{"id": "qwen2.5-vl"}]}

        with (
            patch(
                "requests.get",
                side_effect=[health_response, status_response, models_response],
            ),
            patch("omlx.integrations.get_integration", return_value=integration),
            patch("omlx.settings.GlobalSettings.load", return_value=settings),
        ):
            launch_command(args)

        integration.launch.assert_called_once()
        ctx = integration.launch.call_args.args[0]
        assert ctx.host == "127.0.0.1"
        assert ctx.port == 8000
        assert ctx.api_key == "test-key"
        assert ctx.model == "qwen2.5-vl"
        assert ctx.tools_profile == "coding"
        assert ctx.context_window == 32768
        assert ctx.max_tokens == 8192
        assert ctx.cross_session is False
        assert ctx.model_type == "vlm"
        assert ctx.extra_args == ()

    def test_launch_command_brackets_ipv6_host_in_urls(self):
        from omlx.cli import launch_command

        integration = MagicMock()
        integration.display_name = "OpenCode"
        integration.is_installed.return_value = True

        health_response = MagicMock()
        health_response.raise_for_status.return_value = None

        status_response = MagicMock()
        status_response.ok = True
        status_response.json.return_value = {
            "models": [
                {
                    "id": "qwen3.5",
                    "model_type": "llm",
                    "max_context_window": 32768,
                }
            ]
        }

        settings = MagicMock()
        settings.server.host = "::1"
        settings.server.port = 8000

        args = argparse.Namespace(
            tool="opencode",
            host=None,
            port=None,
            api_key="test-key",
            model="qwen3.5",
            tools_profile="coding",
        )

        models_response = MagicMock()
        models_response.json.return_value = {"data": [{"id": "qwen3.5"}]}

        with (
            patch(
                "requests.get",
                side_effect=[health_response, status_response, models_response],
            ) as mock_get,
            patch("omlx.integrations.get_integration", return_value=integration),
            patch("omlx.settings.GlobalSettings.load", return_value=settings),
        ):
            launch_command(args)

        called_urls = [call.args[0] for call in mock_get.call_args_list]
        assert called_urls == [
            "http://[::1]:8000/health",
            "http://[::1]:8000/v1/models/status",
            "http://[::1]:8000/v1/models",
        ]
        ctx = integration.launch.call_args.args[0]
        assert ctx.host == "::1"  # raw host preserved; brackets are URL-only
        assert ctx.base_url == "http://[::1]:8000"

    def test_launch_command_passes_cross_session_flag_to_integration(
        self, empty_gateway_response
    ):
        from omlx.cli import launch_command

        integration = MagicMock()
        integration.display_name = "Claude Code"
        integration.is_installed.return_value = True

        health_response = MagicMock()
        health_response.raise_for_status.return_value = None

        status_response = MagicMock()
        status_response.ok = True
        status_response.json.return_value = {"models": []}

        settings = MagicMock()
        settings.server.host = "127.0.0.1"
        settings.server.port = 8000
        settings.claude_code = None

        args = argparse.Namespace(
            tool="claude",
            host=None,
            port=None,
            api_key="test-key",
            model="qwen3.5",
            tools_profile="coding",
            opus_model=None,
            sonnet_model=None,
            haiku_model=None,
            cross_session=True,
        )

        with (
            patch(
                "requests.get",
                side_effect=[health_response, status_response, empty_gateway_response],
            ),
            patch("omlx.integrations.get_integration", return_value=integration),
            patch("omlx.settings.GlobalSettings.load", return_value=settings),
        ):
            launch_command(args)

        ctx = integration.launch.call_args.args[0]
        assert ctx.cross_session is True

    @pytest.mark.parametrize(
        ("tool", "setting"),
        [
            ("dsh", "dsh_model"),
            ("codex_app", "codex_model"),
            ("copilot", "copilot_model"),
        ],
    )
    def test_launch_command_skips_picker_when_integration_registers_catalog(
        self, tool, setting
    ):
        """Tools with requires_model_selection=False never prompt.

        The model comes from the saved per-tool default (or --model) and
        seeds only the tool's own default-model setting.
        """
        from omlx.cli import launch_command

        integration = MagicMock()
        integration.display_name = "DeepSeek Harness"
        integration.is_installed.return_value = True
        integration.requires_model_selection = False

        health_response = MagicMock()
        health_response.raise_for_status.return_value = None
        health_response.json.return_value = {"default_model": "server-default"}

        status_response = MagicMock()
        status_response.ok = True
        status_response.json.return_value = {"models": []}

        settings = MagicMock()
        settings.server.host = "127.0.0.1"
        settings.server.port = 8000
        settings.claude_code = None
        setattr(settings.integrations, setting, "Qwen3.8-27B-oQ5e-mtp")

        args = argparse.Namespace(
            tool=tool,
            host=None,
            port=None,
            api_key="test-key",
            model=None,
            tools_profile="coding",
        )

        responses = [health_response, status_response]
        if tool in ("codex_app", "copilot"):
            models_response = MagicMock()
            models_response.json.return_value = {
                "data": [{"id": "Qwen3.8-27B-oQ5e-mtp", "model_type": "vlm"}]
            }
            responses.append(models_response)

        with (
            patch("requests.get", side_effect=responses),
            patch("omlx.integrations.get_integration", return_value=integration),
            patch("omlx.settings.GlobalSettings.load", return_value=settings),
        ):
            launch_command(args)

        integration.launch.assert_called_once()
        ctx = integration.launch.call_args.args[0]
        assert ctx.model == "Qwen3.8-27B-oQ5e-mtp"
        assert ctx.default_model == "server-default"

    def test_launch_command_resolves_alias_status_metadata(self):
        """Alias model IDs should keep status metadata from the real model."""
        from omlx.cli import launch_command
        from omlx.integrations.opencode import opencode_provider_config

        integration = MagicMock()
        integration.display_name = "OpenCode"
        integration.is_installed.return_value = True

        health_response = MagicMock()
        health_response.raise_for_status.return_value = None

        status_response = MagicMock()
        status_response.ok = True
        status_response.json.return_value = {
            "models": [
                {
                    "id": "qwen2.5-vl-raw",
                    "model_alias": "gpt-4o",
                    "model_type": "vlm",
                    "max_context_window": 32768,
                    "max_tokens": 8192,
                    "enable_thinking": False,
                    "supports_audio_input": True,
                }
            ]
        }

        settings = MagicMock()
        settings.server.host = "127.0.0.1"
        settings.server.port = 8000

        args = argparse.Namespace(
            tool="opencode",
            host=None,
            port=None,
            api_key="test-key",
            model="gpt-4o",
            tools_profile="coding",
        )

        models_response = MagicMock()
        models_response.json.return_value = {"data": [{"id": "gpt-4o"}]}

        with (
            patch(
                "requests.get",
                side_effect=[health_response, status_response, models_response],
            ),
            patch("omlx.integrations.get_integration", return_value=integration),
            patch("omlx.settings.GlobalSettings.load", return_value=settings),
        ):
            launch_command(args)

        ctx = integration.launch.call_args.args[0]
        assert ctx.model == "gpt-4o"
        assert ctx.context_window == 32768
        assert ctx.max_tokens == 8192
        assert ctx.model_type == "vlm"
        assert ctx.reasoning is False
        assert ctx.models_discovery_succeeded is True
        assert ctx.models[0].id == "gpt-4o"
        assert ctx.models[0].model_type == "vlm"
        assert ctx.models_status_map["gpt-4o"]["supports_audio_input"] is True
        assert opencode_provider_config(ctx)["models"]["gpt-4o"]["capabilities"][
            "input"
        ] == ["text", "image", "audio"]

    @pytest.mark.parametrize("tool", ["opencode", "codex", "copilot"])
    @pytest.mark.parametrize("model", ["flint-raw", "flint-alias"])
    @pytest.mark.parametrize("reported_type", ["vlm", "llm"])
    def test_launch_flint_is_text_only(
        self, tmp_path, tool, model, reported_type
    ):
        from omlx.cli import launch_command
        from omlx.integrations.opencode import OpenCodeIntegration

        integration = MagicMock()
        integration.is_installed.return_value = True
        health_response = MagicMock()
        health_response.json.return_value = {"default_model": "flint-raw"}
        status_response = MagicMock()
        status_response.ok = True
        status_record = {
            "id": "flint-raw",
            "model_alias": "flint-alias",
            "model_type": reported_type,
            "config_model_type": "flint",
            "engine_type": "vlm",
            "max_context_window": 131072,
            "max_tokens": 8192,
            "loaded": True,
        }
        status_response.json.return_value = {"models": [status_record]}
        models_response = MagicMock()
        models_response.json.return_value = {
            "data": [{"id": "flint-alias", "model_type": reported_type}]
        }
        settings = SimpleNamespace(
            server=SimpleNamespace(host="127.0.0.1", port=8000),
            auth=SimpleNamespace(api_key=""),
            integrations=SimpleNamespace(),
            claude_code=None,
        )
        args = argparse.Namespace(
            tool=tool, host=None, port=None, api_key=None, model=model
        )

        with (
            patch(
                "requests.get",
                side_effect=[health_response, status_response, models_response],
            ),
            patch("omlx.integrations.get_integration", return_value=integration),
            patch("omlx.settings.GlobalSettings.load", return_value=settings),
        ):
            launch_command(args)

        context = integration.launch.call_args.args[0]
        assert context.model_type == "llm"
        assert context.supports_images is False
        for model_id in ("flint-raw", "flint-alias"):
            assert context.models_status_map[model_id]["model_type"] == "llm"
            assert context.models_status_map[model_id]["engine_type"] == "vlm"
        assert status_record["model_type"] == reported_type
        if tool in ("codex", "copilot"):
            assert len(context.models) == 1
            assert context.models[0].id == "flint-alias"
            assert context.models[0].model_type == "llm"
        else:
            config_path = tmp_path / "opencode.json"
            with (
                patch.object(OpenCodeIntegration, "CONFIG_PATH", config_path),
                patch("omlx.integrations.opencode._major_version", return_value=2),
            ):
                OpenCodeIntegration().configure(context)
            entry = json.loads(config_path.read_text())["providers"]["omlx"]["models"][
                context.model
            ]
            assert entry["capabilities"]["input"] == ["text"]
            assert entry["capabilities"]["output"] == ["text"]

    def test_launch_command_forwards_extra_args(self, empty_gateway_response):
        """Unknown CLI tokens (e.g. --resume <id>) should reach integration.launch."""
        from omlx.cli import launch_command

        integration = MagicMock()
        integration.display_name = "Claude Code"
        integration.is_installed.return_value = True

        health_response = MagicMock()
        health_response.raise_for_status.return_value = None

        status_response = MagicMock()
        status_response.ok = True
        status_response.json.return_value = {
            "models": [
                {
                    "id": "qwen2.5-vl",
                    "model_type": "llm",
                    "max_context_window": 65536,
                    "max_tokens": 8192,
                }
            ]
        }

        settings = MagicMock()
        settings.server.host = "127.0.0.1"
        settings.server.port = 8000

        args = argparse.Namespace(
            tool="claude",
            host=None,
            port=None,
            api_key="test-key",
            model="qwen2.5-vl",
            tools_profile="coding",
        )

        with (
            patch(
                "requests.get",
                side_effect=[health_response, status_response, empty_gateway_response],
            ),
            patch("omlx.integrations.get_integration", return_value=integration),
            patch("omlx.settings.GlobalSettings.load", return_value=settings),
        ):
            launch_command(args, extra_args=["--resume", "abc123"])

        ctx = integration.launch.call_args.args[0]
        assert ctx.extra_args == ("--resume", "abc123")

    def test_launch_command_rejects_small_explicit_claude_model(self, capsys):
        """--model must not bypass Claude Code's minimum context check."""
        from omlx.cli import launch_command

        integration = MagicMock()
        integration.display_name = "Claude Code"
        integration.is_installed.return_value = True

        health_response = MagicMock()
        health_response.raise_for_status.return_value = None

        status_response = MagicMock()
        status_response.ok = True
        status_response.json.return_value = {
            "models": [
                {
                    "id": "qwen-32k",
                    "model_type": "llm",
                    "max_context_window": 32768,
                    "max_tokens": 8192,
                }
            ]
        }

        settings = MagicMock()
        settings.server.host = "127.0.0.1"
        settings.server.port = 8000

        args = argparse.Namespace(
            tool="claude",
            host=None,
            port=None,
            api_key="test-key",
            model="qwen-32k",
            tools_profile="coding",
            opus_model=None,
            sonnet_model=None,
            haiku_model=None,
        )

        with (
            patch("requests.get", side_effect=[health_response, status_response]),
            patch("omlx.integrations.get_integration", return_value=integration),
            patch("omlx.settings.GlobalSettings.load", return_value=settings),
            pytest.raises(SystemExit) as exc,
        ):
            launch_command(args)

        assert exc.value.code == 1
        integration.launch.assert_not_called()
        output = capsys.readouterr().out
        assert "Cannot launch Claude Code with model 'qwen-32k'" in output
        assert "at least 48K" in output

    def test_launch_command_rejects_small_claude_tier_model(self, capsys):
        """Explicit tier flags must all satisfy the same context requirement."""
        from omlx.cli import launch_command

        integration = MagicMock()
        integration.display_name = "Claude Code"
        integration.is_installed.return_value = True

        health_response = MagicMock()
        health_response.raise_for_status.return_value = None

        status_response = MagicMock()
        status_response.ok = True
        status_response.json.return_value = {
            "models": [
                {"id": "opus-32k", "max_context_window": 32768},
                {"id": "sonnet-64k", "max_context_window": 65536},
                {"id": "haiku-64k", "max_context_window": 65536},
            ]
        }

        settings = SimpleNamespace(
            server=SimpleNamespace(host="127.0.0.1", port=8000),
            auth=SimpleNamespace(api_key="saved-key"),
            claude_code=SimpleNamespace(
                opus_model=None,
                sonnet_model=None,
                haiku_model=None,
            ),
        )

        args = argparse.Namespace(
            tool="claude",
            host=None,
            port=None,
            api_key=None,
            model=None,
            tools_profile="coding",
            opus_model="opus-32k",
            sonnet_model="sonnet-64k",
            haiku_model="haiku-64k",
        )

        with (
            patch("requests.get", side_effect=[health_response, status_response]),
            patch("omlx.integrations.get_integration", return_value=integration),
            patch("omlx.settings.GlobalSettings.load", return_value=settings),
            pytest.raises(SystemExit) as exc,
        ):
            launch_command(args)

        assert exc.value.code == 1
        integration.launch.assert_not_called()
        output = capsys.readouterr().out
        assert "Opus tier model 'opus-32k'" in output
        assert "at least 48K" in output

    def test_launch_command_rejects_small_auto_selected_claude_model(self, capsys):
        """A single available model must not bypass the minimum context check."""
        from omlx.cli import launch_command

        integration = MagicMock()
        integration.display_name = "Claude Code"
        integration.is_installed.return_value = True

        health_response = MagicMock()
        health_response.raise_for_status.return_value = None

        status_response = MagicMock()
        status_response.ok = True
        status_response.json.return_value = {
            "models": [{"id": "only-32k", "max_context_window": 32768}]
        }

        models_response = MagicMock()
        models_response.raise_for_status.return_value = None
        models_response.json.return_value = {
            "data": [{"id": "only-32k", "model_type": "llm"}]
        }

        settings = SimpleNamespace(
            server=SimpleNamespace(host="127.0.0.1", port=8000),
            auth=SimpleNamespace(api_key="saved-key"),
            claude_code=SimpleNamespace(
                opus_model=None,
                sonnet_model=None,
                haiku_model=None,
            ),
        )

        args = argparse.Namespace(
            tool="claude",
            host=None,
            port=None,
            api_key=None,
            model=None,
            tools_profile="coding",
            opus_model=None,
            sonnet_model=None,
            haiku_model=None,
        )

        with (
            patch(
                "requests.get",
                side_effect=[health_response, status_response, models_response],
            ),
            patch("omlx.integrations.get_integration", return_value=integration),
            patch("omlx.settings.GlobalSettings.load", return_value=settings),
            pytest.raises(SystemExit) as exc,
        ):
            launch_command(args)

        assert exc.value.code == 1
        integration.launch.assert_not_called()
        output = capsys.readouterr().out
        assert "Using model: only-32k" in output
        assert "Cannot launch Claude Code with model 'only-32k'" in output

    def test_launch_command_shows_picker_and_keeps_saved_tiers(
        self, empty_gateway_response
    ):
        """Bare `omlx launch claude` shows the picker for the default model and keeps the saved tier models (#3543)."""
        from omlx.cli import launch_command

        integration = MagicMock()
        integration.display_name = "Claude Code"
        integration.is_installed.return_value = True
        integration.select_model.return_value = "sonnet-local"

        health_response = MagicMock()
        health_response.raise_for_status.return_value = None

        status_map_response = MagicMock()
        status_map_response.ok = True
        status_map_response.json.return_value = {"models": []}

        models_response = MagicMock()
        models_response.raise_for_status.return_value = None
        models_response.json.return_value = {
            "data": [
                {"id": "sonnet-local", "model_type": "llm"},
                {"id": "opus-local", "model_type": "llm"},
            ]
        }

        settings = SimpleNamespace(
            server=SimpleNamespace(host="127.0.0.1", port=8000),
            auth=SimpleNamespace(api_key="saved-key"),
            claude_code=SimpleNamespace(
                opus_model="opus-local",
                sonnet_model="sonnet-local",
                haiku_model="haiku-local",
            ),
        )

        args = argparse.Namespace(
            tool="claude",
            host=None,
            port=None,
            api_key=None,
            model=None,
            tools_profile="coding",
            opus_model=None,
            sonnet_model=None,
            haiku_model=None,
        )

        with (
            patch(
                "requests.get",
                side_effect=[
                    health_response,
                    status_map_response,
                    models_response,
                    empty_gateway_response,
                ],
            ),
            patch("omlx.integrations.get_integration", return_value=integration),
            patch("omlx.settings.GlobalSettings.load", return_value=settings),
        ):
            launch_command(args)

        integration.select_model.assert_called_once()
        ctx = integration.launch.call_args.args[0]
        assert ctx.model == "sonnet-local"
        assert ctx.opus_model == "opus-local"
        assert ctx.sonnet_model == "sonnet-local"
        assert ctx.haiku_model == "haiku-local"
        assert ctx.api_key == "saved-key"

    def test_launch_command_claude_cli_tiers_override_saved_settings(
        self, empty_gateway_response
    ):
        """Explicit --opus/--sonnet/--haiku should win over saved settings."""
        from omlx.cli import launch_command

        integration = MagicMock()
        integration.display_name = "Claude Code"
        integration.is_installed.return_value = True

        health_response = MagicMock()
        health_response.raise_for_status.return_value = None

        status_response = MagicMock()
        status_response.ok = True
        status_response.json.return_value = {"models": []}

        settings = SimpleNamespace(
            server=SimpleNamespace(host="127.0.0.1", port=8000),
            auth=SimpleNamespace(api_key="saved-key"),
            claude_code=SimpleNamespace(
                opus_model="saved-opus",
                sonnet_model="saved-sonnet",
                haiku_model="saved-haiku",
            ),
        )

        args = argparse.Namespace(
            tool="claude",
            host=None,
            port=None,
            api_key=None,
            model=None,
            tools_profile="coding",
            opus_model="cli-opus",
            sonnet_model="cli-sonnet",
            haiku_model="cli-haiku",
        )

        with (
            patch(
                "requests.get",
                side_effect=[health_response, status_response, empty_gateway_response],
            ),
            patch("omlx.integrations.get_integration", return_value=integration),
            patch("omlx.settings.GlobalSettings.load", return_value=settings),
        ):
            launch_command(args)

        ctx = integration.launch.call_args.args[0]
        assert ctx.model == "cli-sonnet"
        assert ctx.opus_model == "cli-opus"
        assert ctx.sonnet_model == "cli-sonnet"
        assert ctx.haiku_model == "cli-haiku"

    def test_launch_command_requires_claude_desktop_toggle(self, capsys):
        from omlx.cli import launch_command

        integration = MagicMock()
        integration.is_installed.return_value = True
        settings = MagicMock()
        settings.server.host = "127.0.0.1"
        settings.server.port = 8000
        settings.claude_code.desktop_enabled = False
        args = argparse.Namespace(
            tool="claude_desktop",
            host=None,
            port=None,
            api_key=None,
            model=None,
            tools_profile="coding",
        )
        requests_get = MagicMock()

        with (
            patch("requests.get", requests_get),
            patch("omlx.integrations.get_integration", return_value=integration),
            patch("omlx.settings.GlobalSettings.load", return_value=settings),
            pytest.raises(SystemExit) as exc,
        ):
            launch_command(args)

        assert exc.value.code == 1
        requests_get.assert_not_called()
        integration.launch.assert_not_called()
        assert "not enabled" in capsys.readouterr().out


class TestLaunchArgvParsing:
    """Tests for top-level argv parsing of `omlx launch ...`."""

    def test_launch_removes_forwarding_separator_after_known_option(self, monkeypatch):
        """The oMLX separator must not reach the launched tool."""
        from omlx import cli

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "omlx",
                "launch",
                "claude",
                "--cross-session",
                "--",
                "--allow-dangerously-skip-permissions",
            ],
        )
        with patch.object(cli, "launch_command") as launch:
            cli.main()

        args = launch.call_args.args[0]
        assert args.cross_session is True
        assert launch.call_args.kwargs["extra_args"] == [
            "--allow-dangerously-skip-permissions"
        ]

    def test_launch_preserves_separator_intended_for_tool(self, monkeypatch):
        """A second separator belongs to the launched tool's argv."""
        from omlx import cli

        monkeypatch.setattr(
            sys,
            "argv",
            ["omlx", "launch", "claude", "--", "--", "--literal-prompt"],
        )
        with patch.object(cli, "launch_command") as launch:
            cli.main()

        assert launch.call_args.kwargs["extra_args"] == ["--", "--literal-prompt"]

    def test_serve_still_rejects_unknown_args(self):
        """Non-launch commands must keep strict argparse rejection."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "serve", "--bogus-flag"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode != 0
        assert (
            "unrecognized arguments" in result.stderr or "--bogus-flag" in result.stderr
        )


class TestServeCommandFunctions:
    """Tests for serve command function."""

    @staticmethod
    def _make_serve_args(tmp_path, host="127.0.0.1", port=8000, **overrides):
        defaults = {
            "model_dir": None,
            "host": host,
            "port": port,
            "log_level": None,
            "sse_keepalive_mode": None,
            "max_audio_upload_size": None,
            "max_concurrent_requests": None,
            "embedding_batch_size": None,
            "memory_guard": None,
            "memory_guard_gb": None,
            "paged_ssd_cache_dir": None,
            "paged_ssd_cache_max_size": None,
            "hot_cache_max_size": None,
            "no_cache": True,
            "initial_cache_blocks": None,
            "mcp_config": None,
            "hf_endpoint": None,
            "hf_cache_enabled": None,
            "ms_endpoint": None,
            "http_proxy": None,
            "https_proxy": None,
            "no_proxy": None,
            "ca_bundle": None,
            "base_path": str(tmp_path),
            "api_key": None,
        }
        defaults.update(overrides)
        return argparse.Namespace(**defaults)

    @staticmethod
    def _make_settings(tmp_path, host="127.0.0.1", port=8000):
        log_dir = tmp_path / "logs"
        settings = SimpleNamespace()
        settings.base_path = tmp_path
        settings.server = SimpleNamespace(
            host=host, port=port, log_level="info", burst_decode_mode="balanced"
        )
        settings.huggingface = SimpleNamespace(endpoint=None, hf_cache_enabled=True)
        settings.modelscope = SimpleNamespace(endpoint=None)
        settings.network = SimpleNamespace(
            http_proxy=None,
            https_proxy=None,
            no_proxy=None,
            ca_bundle=None,
        )
        settings.logging = SimpleNamespace(
            retention_days=7,
            get_log_dir=lambda base_path: log_dir,
        )
        settings.model = SimpleNamespace(
            get_model_dirs=lambda base_path: [tmp_path / "models"],
        )
        settings.get_effective_model_dirs = lambda: [tmp_path / "models"]
        settings.memory = SimpleNamespace(
            memory_guard_tier="balanced", prefill_memory_guard=True
        )
        settings.mcp = SimpleNamespace(config_path=None)
        settings.cache = SimpleNamespace(
            enabled=False,
            ane_compile_cache=False,
            get_ssd_cache_dir=lambda base_path: tmp_path / "cache",
            is_ssd_cache_dir_unavailable=lambda: False,
            get_ssd_cache_max_size_bytes=lambda base_path: 0,
            get_hot_cache_max_size_bytes=lambda: 0,
        )
        settings.auth = SimpleNamespace(api_key=None)
        settings.ensure_directories = lambda: log_dir.mkdir(parents=True, exist_ok=True)
        settings.validate = lambda: []
        settings.save = MagicMock()
        settings.save_cli_overrides = MagicMock()
        settings.to_scheduler_config = lambda: SimpleNamespace(
            paged_ssd_cache_dir=None,
            paged_ssd_cache_max_size=0,
            hot_cache_max_size=0,
        )
        return settings

    @staticmethod
    def _reserve_port(host="127.0.0.1"):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, 0))
        sock.listen(1)
        return sock

    def test_serve_command_exists(self):
        """Test that serve_command function exists."""
        from omlx.cli import serve_command

        assert callable(serve_command)

    def test_serve_model_dir_optional_with_default(self):
        """Test that serve --model-dir is optional with default ~/.omlx/models."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "serve", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        # Should show that model-dir has a default
        assert "default" in result.stdout.lower()
        # Help text should mention ~/.omlx/models or similar
        assert ".omlx" in result.stdout or "model" in result.stdout.lower()

    def test_invalid_embedding_batch_size_is_not_persisted(self, tmp_path):
        """Invalid CLI scheduler values should fail before saving settings.json."""
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "omlx.cli",
                "serve",
                "--base-path",
                str(tmp_path),
                "--embedding-batch-size",
                "0",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )

        assert result.returncode != 0
        assert "embedding_batch_size" in result.stdout
        assert not (tmp_path / "settings.json").exists()

    def test_network_bind_without_api_key_exits_before_persisting(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.delenv("OMLX_API_KEY", raising=False)
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "omlx.cli",
                "serve",
                "--base-path",
                str(tmp_path),
                "--host",
                "0.0.0.0",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )

        assert result.returncode != 0
        assert "API key is required" in result.stdout
        assert not (tmp_path / "settings.json").exists()

    def test_invalid_memory_guard_gb_is_not_persisted(self, tmp_path):
        """Invalid custom memory guard values should fail before saving settings.json."""
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "omlx.cli",
                "serve",
                "--base-path",
                str(tmp_path),
                "--memory-guard-gb",
                "0",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )

        assert result.returncode != 0
        assert "--memory-guard-gb" in result.stderr
        assert not (tmp_path / "settings.json").exists()

    def test_non_finite_memory_guard_gb_is_rejected(self, tmp_path):
        """NaN and infinity must not be accepted as custom memory ceilings."""
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "omlx.cli",
                "serve",
                "--base-path",
                str(tmp_path),
                "--memory-guard-gb",
                "nan",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )

        assert result.returncode != 0
        assert "finite number" in result.stderr
        assert not (tmp_path / "settings.json").exists()

    def test_serve_exits_on_port_conflict_before_importing_server(
        self, tmp_path, monkeypatch
    ):
        """Port conflicts should fail before server import can preload pinned models."""
        import uvicorn

        from omlx.cli import serve_command

        listener = self._reserve_port()
        host, port = listener.getsockname()
        settings = self._make_settings(tmp_path, host=host, port=port)
        args = self._make_serve_args(tmp_path, host=host, port=port)
        previous_server = sys.modules.pop("omlx.server", None)
        events = []

        original_bind_socket = uvicorn.Config.bind_socket

        def tracking_bind_socket(config):
            events.append("bind")
            return original_bind_socket(config)

        monkeypatch.setattr("omlx.settings.init_settings", lambda **kwargs: settings)
        monkeypatch.setattr(
            "omlx.logging_config.configure_file_logging",
            lambda **kwargs: None,
        )
        monkeypatch.setattr("faulthandler.enable", lambda *args, **kwargs: None)
        monkeypatch.setattr("uvicorn.Config.bind_socket", tracking_bind_socket)
        try:
            with pytest.raises(SystemExit) as exc:
                serve_command(args)

            assert exc.value.code != 0
            assert events == ["bind"]
            settings.save_cli_overrides.assert_called_once_with(args)
            settings.save.assert_not_called()
            assert "omlx.server" not in sys.modules
        finally:
            listener.close()
            if previous_server is not None:
                sys.modules["omlx.server"] = previous_server

    def test_serve_logs_cli_flags_saved_to_settings(
        self, tmp_path, monkeypatch, caplog
    ):
        listener = self._reserve_port()
        host, port = listener.getsockname()
        settings = self._make_settings(tmp_path, host=host, port=port)
        change = "cache.enabled: True -> False"
        settings.save_cli_overrides = MagicMock(return_value=[change])
        args = self._make_serve_args(tmp_path, host=host, port=port)
        previous_server = sys.modules.pop("omlx.server", None)

        def reported():
            return [
                record
                for record in caplog.records
                if record.name == "omlx.cli" and change in record.getMessage()
            ]

        reported_before_file_logging = []
        monkeypatch.setattr("omlx.settings.init_settings", lambda **kwargs: settings)
        monkeypatch.setattr(
            "omlx.logging_config.configure_file_logging",
            lambda **kwargs: reported_before_file_logging.extend(reported()),
        )
        monkeypatch.setattr("faulthandler.enable", lambda *args, **kwargs: None)
        try:
            with (
                caplog.at_level("INFO", logger="omlx.cli"),
                pytest.raises(SystemExit),
            ):
                serve_command(args)

            assert reported_before_file_logging == []
            assert len(reported()) == 1
        finally:
            listener.close()
            if previous_server is not None:
                sys.modules["omlx.server"] = previous_server

    def test_offline_secondary_bind_address_is_detected(self):
        from omlx.cli import _is_local_address

        assert _is_local_address("127.0.0.1")
        assert not _is_local_address("192.0.2.1")

    @pytest.mark.parametrize("headless", [False, True])
    def test_serve_hands_prebound_socket_to_uvicorn(
        self, tmp_path, monkeypatch, headless
    ):
        """Successful serve startup should pass the pre-bound socket into uvicorn."""
        import os

        import omlx
        import uvicorn

        from omlx.cli import serve_command

        host, port = "127.0.0.1", 0
        settings = self._make_settings(tmp_path, host=host, port=port)
        args = self._make_serve_args(tmp_path, host=host, port=port, headless=headless)
        events = []
        monkeypatch.delenv("OMLX_HEADLESS", raising=False)

        fake_server = ModuleType("omlx.server")

        async def app(scope, receive, send):
            return None

        def fake_init_server(**kwargs):
            events.append("init")
            # omlx.server reads this when it is first imported.
            events.append(os.environ.get("OMLX_HEADLESS"))

        fake_server.app = app
        fake_server.init_server = MagicMock(side_effect=fake_init_server)
        monkeypatch.setitem(sys.modules, "omlx.server", fake_server)
        monkeypatch.setattr(omlx, "server", fake_server, raising=False)

        fake_mlx = ModuleType("mlx")
        fake_mlx_core = ModuleType("mlx.core")
        fake_mlx_core.device_info = lambda: {"memory_size": 0}
        fake_mlx_core.set_cache_limit = MagicMock()
        fake_mlx.core = fake_mlx_core
        monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
        monkeypatch.setitem(sys.modules, "mlx.core", fake_mlx_core)

        monkeypatch.setattr("omlx.settings.init_settings", lambda **kwargs: settings)
        monkeypatch.setattr(
            "omlx.logging_config.configure_file_logging",
            lambda **kwargs: None,
        )
        monkeypatch.setattr("faulthandler.enable", lambda *args, **kwargs: None)
        captured = {}
        original_bind_socket = uvicorn.Config.bind_socket

        def tracking_bind_socket(config):
            sock = original_bind_socket(config)
            events.append("bind")
            return sock

        def fake_run(self, sockets=None):
            self.config.load()
            events.append("run")
            captured["socket_name"] = sockets[0].getsockname()
            captured["socket_count"] = len(sockets)
            captured["shutdown"] = self.config.timeout_graceful_shutdown

        monkeypatch.setattr("uvicorn.Config.bind_socket", tracking_bind_socket)
        monkeypatch.setattr("uvicorn.Server.run", fake_run)

        serve_command(args)

        fake_server.init_server.assert_called_once()
        assert events == ["bind", "init", "1" if headless else None, "run"]
        assert captured["shutdown"] == 5
        assert captured["socket_count"] == 1
        assert captured["socket_name"][0] == host
        assert captured["socket_name"][1] > 0


class TestHasCliOverrides:
    """Tests for _has_cli_overrides() — detects explicitly passed CLI args."""

    @staticmethod
    def _make_args(**kwargs):
        """Namespace with all serve defaults (None), then apply overrides."""
        defaults = {
            "model_dir": None,
            "port": None,
            "host": None,
            "log_level": None,
            "sse_keepalive_mode": None,
            "max_audio_upload_size": None,
            "max_concurrent_requests": None,
            "embedding_batch_size": None,
            "memory_guard": None,
            "memory_guard_gb": None,
            "paged_ssd_cache_dir": None,
            "paged_ssd_cache_max_size": None,
            "hot_cache_max_size": None,
            "no_cache": False,
            "initial_cache_blocks": None,
            "mcp_config": None,
            "hf_endpoint": None,
            "hf_cache_enabled": None,
            "ms_endpoint": None,
            "http_proxy": None,
            "https_proxy": None,
            "no_proxy": None,
            "ca_bundle": None,
            "api_key": None,
        }
        defaults.update(kwargs)
        return argparse.Namespace(**defaults)

    def test_no_overrides_returns_false(self):
        from omlx.cli import _has_cli_overrides

        assert _has_cli_overrides(self._make_args()) is False

    def test_host_explicit(self):
        from omlx.cli import _has_cli_overrides

        assert _has_cli_overrides(self._make_args(host="0.0.0.0")) is True
        # Even the default value, when explicitly passed, counts as override
        assert _has_cli_overrides(self._make_args(host="127.0.0.1")) is True

    def test_port_explicit(self):
        from omlx.cli import _has_cli_overrides

        assert _has_cli_overrides(self._make_args(port=9000)) is True
        assert _has_cli_overrides(self._make_args(port=8000)) is True

    def test_model_dir_explicit(self):
        from omlx.cli import _has_cli_overrides

        assert _has_cli_overrides(self._make_args(model_dir="/tmp/models")) is True

    def test_log_level_explicit(self):
        from omlx.cli import _has_cli_overrides

        assert _has_cli_overrides(self._make_args(log_level="info")) is True
        assert _has_cli_overrides(self._make_args(log_level="debug")) is True

    def test_embedding_batch_size_explicit(self):
        from omlx.cli import _has_cli_overrides

        assert _has_cli_overrides(self._make_args(embedding_batch_size=4)) is True

    def test_memory_guard_explicit(self):
        from omlx.cli import _has_cli_overrides

        assert _has_cli_overrides(self._make_args(memory_guard="safe")) is True

    def test_memory_guard_gb_explicit(self):
        from omlx.cli import _has_cli_overrides

        assert _has_cli_overrides(self._make_args(memory_guard_gb=48.0)) is True

    def test_hf_cache_explicit(self):
        from omlx.cli import _has_cli_overrides

        assert _has_cli_overrides(self._make_args(hf_cache_enabled=False)) is True
        assert _has_cli_overrides(self._make_args(hf_cache_enabled=True)) is True

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("sse_keepalive_mode", "off"),
            ("max_audio_upload_size", "250MB"),
            ("max_concurrent_requests", 2),
            ("paged_ssd_cache_dir", "/tmp/cache"),
            ("paged_ssd_cache_max_size", "2GB"),
            ("hot_cache_max_size", "1GB"),
            ("no_cache", True),
            ("initial_cache_blocks", 64),
        ],
    )
    def test_all_persisted_serve_flags_count_as_overrides(self, field, value):
        from omlx.cli import _has_cli_overrides

        assert _has_cli_overrides(self._make_args(**{field: value})) is True

    def test_api_key_alone_is_not_persisted(self):
        """A command-line secret must not be written to settings.json."""
        from omlx.cli import _has_cli_overrides

        assert _has_cli_overrides(self._make_args(api_key="test-key")) is False

    def test_multiple_overrides(self):
        from omlx.cli import _has_cli_overrides

        assert _has_cli_overrides(self._make_args(host="0.0.0.0", port=9000)) is True

    def test_empty_namespace(self):
        from omlx.cli import _has_cli_overrides

        assert _has_cli_overrides(argparse.Namespace()) is False


class TestCLIDocstrings:
    """Tests for CLI module docstrings and descriptions."""

    def test_main_has_description(self):
        """Test that main help has description."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        # Should have some description
        assert "omlx" in result.stdout.lower() or "llm" in result.stdout.lower()

    def test_serve_has_description(self):
        """Test that serve command has description."""
        result = subprocess.run(
            [sys.executable, "-m", "omlx.cli", "serve", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        # Should describe multi-model serving
        assert (
            "multi-model" in result.stdout.lower() or "server" in result.stdout.lower()
        )


class TestLaunchClaudeTierPrecedence:
    def _run(
        self,
        *,
        args_model,
        settings_tiers,
        cli_tiers=None,
        picked="picked-model",
        gateway_error=None,
    ):
        from omlx.cli import launch_command

        integration = MagicMock()
        integration.display_name = "Claude Code"
        integration.is_installed.return_value = True
        integration.select_model.return_value = picked

        health_response = MagicMock()
        health_response.raise_for_status.return_value = None
        status_response = MagicMock()
        status_response.ok = True
        status_response.json.return_value = {
            "models": [
                {"id": m, "max_context_window": 131072}
                for m in (
                    "picked-model",
                    "other-model",
                    "opus-cfg",
                    "sonnet-cfg",
                    "haiku-cfg",
                    "opus-flag",
                )
            ]
        }

        # Third request: the interactive path lists /v1/models before the picker.
        models_response = MagicMock()
        models_response.raise_for_status.return_value = None
        models_response.json.return_value = {
            "data": [
                {"id": m["id"], "model_type": "llm"}
                for m in status_response.json.return_value["models"]
            ]
        }
        gateway_response = MagicMock()
        gateway_response.json.return_value = {"data": []}
        gateway_response.json.side_effect = gateway_error
        gateway_result = (
            gateway_error
            if isinstance(gateway_error, requests.RequestException)
            else gateway_response
        )

        settings = SimpleNamespace(
            server=SimpleNamespace(host="127.0.0.1", port=8000),
            auth=SimpleNamespace(api_key="saved-key"),
            claude_code=SimpleNamespace(**settings_tiers),
        )
        cli_tiers = cli_tiers or {}
        args = argparse.Namespace(
            tool="claude",
            host=None,
            port=None,
            api_key=None,
            model=args_model,
            tools_profile="coding",
            opus_model=cli_tiers.get("opus_model"),
            sonnet_model=cli_tiers.get("sonnet_model"),
            haiku_model=cli_tiers.get("haiku_model"),
        )
        with (
            patch(
                "requests.get",
                side_effect=(
                    [
                        health_response,
                        status_response,
                        models_response,
                        gateway_result,
                    ]
                    if args_model is None and not cli_tiers
                    else [health_response, status_response, gateway_result]
                ),
            ),
            patch("omlx.integrations.get_integration", return_value=integration),
            patch("omlx.settings.GlobalSettings.load", return_value=settings),
        ):
            launch_command(args)
        integration.launch.assert_called_once()
        return integration.launch.call_args.args[0]

    def test_interactive_pick_keeps_saved_tier_models(self):
        """The picker chooses the default model; the persisted tiers keep their roles (#3543)."""
        ctx = self._run(
            args_model=None,
            settings_tiers={
                "opus_model": "opus-cfg",
                "sonnet_model": "sonnet-cfg",
                "haiku_model": "haiku-cfg",
            },
        )
        assert ctx.model == "picked-model"
        assert (ctx.opus_model, ctx.sonnet_model, ctx.haiku_model) == (
            "opus-cfg",
            "sonnet-cfg",
            "haiku-cfg",
        )

    def test_explicit_tier_flag_overrides_saved_setting(self):
        ctx = self._run(
            args_model="picked-model",
            settings_tiers={
                "opus_model": "opus-cfg",
                "sonnet_model": "sonnet-cfg",
                "haiku_model": "haiku-cfg",
            },
            cli_tiers={"opus_model": "opus-flag"},
        )
        assert ctx.opus_model == "opus-flag"
        assert (ctx.sonnet_model, ctx.haiku_model) == ("sonnet-cfg", "haiku-cfg")

    def test_without_saved_tiers_the_picked_model_is_used(self):
        ctx = self._run(
            args_model=None,
            settings_tiers={
                "opus_model": None,
                "sonnet_model": None,
                "haiku_model": None,
            },
        )
        assert ctx.model == "picked-model"
        assert (ctx.opus_model, ctx.sonnet_model, ctx.haiku_model) == (None, None, None)

    @pytest.mark.parametrize(
        "gateway_error",
        [
            ValueError("Invalid discovery JSON"),
            requests.Timeout("Discovery timed out"),
            requests.HTTPError("Discovery unavailable"),
        ],
    )
    def test_failed_discovery_clamps_context_limits(self, capsys, gateway_error):
        from omlx.integrations.claude import ClaudeCodeIntegration

        context = self._run(
            args_model="picked-model",
            settings_tiers={"opus_model": "opus-cfg"},
            gateway_error=gateway_error,
        )

        assert context.context_window == 49152
        output = capsys.readouterr().out
        assert "could not read Claude discovery context limits" in output
        assert (
            "Using the 48K discovery minimum as a conservative context limit." in output
        )

        with (
            patch.object(
                ClaudeCodeIntegration, "_find_claude_binary", return_value="claude"
            ),
            patch("omlx.integrations.claude.os.execvpe") as execute,
        ):
            ClaudeCodeIntegration().launch(context)

        env = execute.call_args.args[2]
        assert env["CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY"] == "1"
        assert env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == "49152"
        assert "CLAUDE_CODE_AUTO_COMPACT_WINDOW" not in env

    @pytest.mark.parametrize(
        "windows, expected_window",
        [
            ((131072, 49152, 65536, 65536), "49152"),
            ((131072, 65536, 49152, 65536), "49152"),
            ((131072, 65536, 65536, 49152), "49152"),
            ((49152, 131072, 131072, 131072), "49152"),
            ((131072, 131072, 131072, 131072), "131072"),
            ((131072, None, None, None), "131072"),
            ((None, 49152, 65536, 65536), "49152"),
            ((None, None, None, None), None),
        ],
    )
    @pytest.mark.parametrize("discovered_window", [None, 49152, 65536])
    def test_launch_passes_initial_model_and_shared_context_limit(
        self, windows, expected_window, discovered_window
    ):
        from omlx.cli import launch_command
        from omlx.integrations.claude import ClaudeCodeIntegration

        integration = ClaudeCodeIntegration()
        model_ids = ("picked-model", "opus-cfg", "sonnet-cfg", "haiku-cfg")
        models = [
            {"id": model_id, "max_context_window": window, "model_type": "llm"}
            for model_id, window in zip(model_ids, windows)
        ]
        models.extend(
            [
                {
                    "id": "discovered-model",
                    "max_context_window": discovered_window,
                    "model_type": "llm",
                },
                {"id": "too-small", "max_context_window": 32768, "model_type": "llm"},
                {"id": "embed", "max_context_window": 1024, "model_type": "embedding"},
                {
                    "id": "hidden",
                    "max_context_window": 49152,
                    "model_type": "llm",
                    "is_hidden": True,
                },
                {
                    "id": "hidden-draft",
                    "max_context_window": 49152,
                    "model_type": "llm",
                },
            ]
        )
        if discovered_window is not None:
            expected_window = str(
                min(int(expected_window), discovered_window)
                if expected_window is not None
                else discovered_window
            )
        responses = [MagicMock(), MagicMock(), MagicMock(), MagicMock()]
        responses[1].json.return_value = {"models": models}
        responses[2].json.return_value = {"data": models}
        responses[3].json.return_value = {
            "data": [
                {
                    "id": "omlx-claude/discovered-model",
                    "max_model_len": discovered_window,
                }
            ]
        }
        settings = SimpleNamespace(
            server=SimpleNamespace(host="127.0.0.1", port=8000),
            auth=SimpleNamespace(api_key="saved-key"),
            claude_code=SimpleNamespace(
                opus_model="opus-cfg",
                sonnet_model="sonnet-cfg",
                haiku_model="haiku-cfg",
            ),
        )
        args = argparse.Namespace(
            tool="claude", host=None, port=None, api_key=None, model=None
        )
        with (
            patch("requests.get", side_effect=responses) as get,
            patch("omlx.settings.GlobalSettings.load", return_value=settings),
            patch("omlx.integrations.get_integration", return_value=integration),
            patch.object(integration, "is_installed", return_value=True),
            patch.object(integration, "select_model", return_value="picked-model"),
            patch.object(integration, "_find_claude_binary", return_value="claude"),
            patch.dict("os.environ", {"ANTHROPIC_MODEL": "old-model"}, clear=True),
            patch("omlx.integrations.claude.os.execvpe") as execute,
        ):
            launch_command(args, extra_args=["--resume", "session-id"])

        execute.assert_called_once()
        assert get.call_args.args == ("http://127.0.0.1:8000/claude/v1/models",)
        assert get.call_args.kwargs == {
            "headers": {"Authorization": "Bearer saved-key"},
            "timeout": 5,
        }
        binary, argv, env = execute.call_args.args
        assert binary == "claude"
        assert argv == [
            "claude",
            "--disallowedTools",
            "LSP",
            "--settings",
            '{"useAutoModeDuringPlan":false}',
            "--resume",
            "session-id",
        ]
        assert env["ANTHROPIC_MODEL"] == "omlx-claude/picked-model"
        assert env["ANTHROPIC_DEFAULT_OPUS_MODEL"] == "omlx-claude/opus-cfg"
        assert env["ANTHROPIC_DEFAULT_SONNET_MODEL"] == "omlx-claude/sonnet-cfg"
        assert env["ANTHROPIC_DEFAULT_HAIKU_MODEL"] == "omlx-claude/haiku-cfg"
        assert env["CLAUDE_CODE_SUBAGENT_MODEL"] == "omlx-claude/haiku-cfg"
        assert env.get("CLAUDE_CODE_MAX_CONTEXT_TOKENS") == expected_window


class TestSavedNetworkAuthMigration:
    @pytest.fixture(autouse=True)
    def setup_migration(self, tmp_path, monkeypatch):
        for name in ("OMLX_HOST", "OMLX_API_KEY", "OMLX_STARTUP_NOTICE_PATH"):
            monkeypatch.delenv(name, raising=False)
        self.path = tmp_path / "settings.json"
        self.data = {
            "server": {"host": "0.0.0.0"},
            "auth": {"api_key": "existing-key", "skip_api_key_verification": True},
            "custom": {"preserve": True},
        }
        self.args = argparse.Namespace(host=None)
        with patch("builtins.input", return_value="") as self.prompt:
            yield

    def load(self):
        return GlobalSettings.load(base_path=str(self.path.parent))

    def write_settings(self):
        self.path.write_text(json.dumps(self.data))
        return self.path.read_bytes()

    @pytest.mark.parametrize("api_key,skip", [("existing-key", True), (None, False)])
    def test_saved_unsafe_host_is_migrated_once(self, capsys, api_key, skip):
        self.data["auth"].update(api_key=api_key, skip_api_key_verification=skip)
        self.write_settings()
        settings = self.load()
        _migrate_saved_network_auth(settings, self.args)
        _migrate_saved_network_auth(self.load(), self.args)
        self.prompt.assert_called_once()
        assert "Enter" in self.prompt.call_args.args[0]
        self.data["server"]["host"] = "127.0.0.1"
        assert json.loads(self.path.read_text()) == self.data
        assert settings.server.host == "127.0.0.1"
        assert "enable authentication" in capsys.readouterr().out

    @pytest.mark.parametrize(
        "case", ["cli", "env", "authenticated", "loopback", "invalid"]
    )
    def test_non_migration_cases_preserve_settings(self, monkeypatch, case):
        if case == "cli":
            self.args.host = "0.0.0.0"
        elif case == "env":
            monkeypatch.setenv("OMLX_HOST", "0.0.0.0")
        elif case == "authenticated":
            self.data["auth"]["skip_api_key_verification"] = False
        elif case == "loopback":
            self.data["server"]["host"] = "127.0.0.1,::1"
        else:
            self.data["server"]["port"] = -1
        before = self.write_settings()
        settings = self.load()
        _migrate_saved_network_auth(settings, self.args)
        self.prompt.assert_not_called()
        assert self.path.read_bytes() == before
        assert settings.server.host == self.data["server"]["host"]

    def test_app_receives_notice_without_cli_prompt(self, tmp_path, monkeypatch):
        notice = tmp_path / "notice.txt"
        monkeypatch.setenv("OMLX_STARTUP_NOTICE_PATH", str(notice))
        self.write_settings()
        _migrate_saved_network_auth(self.load(), self.args)
        self.prompt.assert_not_called()
        assert "127.0.0.1" in notice.read_text()

    @pytest.mark.parametrize("interruption", [EOFError, KeyboardInterrupt])
    def test_canceled_migration_preserves_settings(self, interruption):
        before = self.write_settings()
        self.prompt.side_effect = interruption
        with pytest.raises(SystemExit):
            _migrate_saved_network_auth(self.load(), self.args)
        assert self.path.read_bytes() == before

    def test_inference_opt_in_keeps_authenticated_network_bind(self):
        self.data["auth"].update(
            skip_api_key_verification=False, allow_unauthenticated_inference=True
        )
        before = self.write_settings()
        settings = self.load()
        _migrate_saved_network_auth(settings, self.args)
        self.prompt.assert_not_called()
        assert self.path.read_bytes() == before
        assert settings.server.host == "0.0.0.0"
        assert settings.validate() == []
