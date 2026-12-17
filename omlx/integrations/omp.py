"""Oh My Pi (omp) integration."""

from __future__ import annotations

import os
import re
import shlex
from pathlib import Path

import yaml

from omlx.integrations.base import Integration, IntegrationContext, backup_then_write
from omlx.utils.install import get_cli_command_prefix


def _get_agent_dir() -> Path:
    """Get the omp agent config directory, respecting PI_CODING_AGENT_DIR."""
    env_dir = os.environ.get("PI_CODING_AGENT_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    return Path.home() / ".omp" / "agent"


class OhMyPiIntegration(Integration):
    """Oh My Pi (omp) integration that configures ~/.omp/agent/models.yml."""

    AGENT_DIR = _get_agent_dir()
    MODELS_PATH = AGENT_DIR / "models.yml"

    def __init__(self):
        super().__init__(
            name="omp",
            display_name="Oh My Pi",
            type="config_file",
            install_check="omp",
            install_hint=(
                "bun install -g @oh-my-pi/pi-coding-agent "
                "(or: curl -fsSL https://omp.sh/install | sh)"
            ),
        )

    def get_command(self, ctx: IntegrationContext) -> str:
        model = shlex.quote(ctx.model or "select-a-model")
        return f"{get_cli_command_prefix()} launch omp --model {model}"

    @staticmethod
    def _is_reasoning_model(model: str | None) -> bool:
        return bool(re.search(r"\b(thinking|o1|o3|r1)\b", (model or "").lower()))

    def _read_config(self, config_path: Path) -> dict:
        if not config_path.exists():
            return {}

        try:
            loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as e:
            print(f"Warning: could not parse {config_path}: {e}")
            print("Creating new config file.")
            return {}

        if loaded is None:
            return {}
        if not isinstance(loaded, dict):
            print(f"Warning: {config_path} does not contain a YAML object.")
            print("Creating new config file.")
            return {}
        return loaded

    def configure(self, ctx: IntegrationContext) -> None:
        config_path = self.MODELS_PATH
        config = self._read_config(config_path)

        providers = config.get("providers")
        if not isinstance(providers, dict):
            providers = {}
            config["providers"] = providers

        provider_config: dict = {
            "baseUrl": ctx.openai_base_url,
            "api": "openai-completions",
            "apiKey": ctx.auth_token,
            "authHeader": True,
        }
        if ctx.model:
            reasoning = (
                bool(ctx.reasoning)
                if ctx.reasoning is not None
                else self._is_reasoning_model(ctx.model)
            )
            model_entry: dict = {
                "id": ctx.model,
                "name": ctx.model,
                "reasoning": reasoning,
                "input": ["text", "image"] if ctx.supports_images else ["text"],
                "cost": {
                    "input": 0,
                    "output": 0,
                    "cacheRead": 0,
                    "cacheWrite": 0,
                },
            }
            if ctx.context_window:
                model_entry["contextWindow"] = ctx.context_window
            if ctx.max_tokens:
                model_entry["maxTokens"] = ctx.max_tokens
            provider_config["models"] = [model_entry]
        providers["omlx"] = provider_config

        yaml_content = yaml.safe_dump(config, sort_keys=False, allow_unicode=True)
        backup_then_write(config_path, yaml_content.rstrip() + "\n")

    def launch(self, ctx: IntegrationContext) -> None:
        self.configure(ctx)

        env = self._scrubbed_env()
        args = ["omp"]
        if ctx.model:
            args.extend(["--model", f"omlx/{ctx.model}"])
        args.extend(ctx.extra_args)

        os.execvpe("omp", args, env)
