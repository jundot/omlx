"""Integration registry for external coding tools."""

from omlx.integrations.base import Integration, IntegrationContext
from omlx.integrations.claude import ClaudeCodeIntegration
from omlx.integrations.claude_desktop_app import ClaudeDesktopAppIntegration
from omlx.integrations.codex import CodexIntegration
from omlx.integrations.codex_app import CodexAppIntegration
from omlx.integrations.copilot import CopilotIntegration
from omlx.integrations.dsh import DshIntegration
from omlx.integrations.hermes import HermesIntegration
from omlx.integrations.omp import OhMyPiIntegration
from omlx.integrations.openclaw import OpenClawIntegration
from omlx.integrations.opencode import OpenCodeIntegration
from omlx.integrations.pi import PiIntegration
from omlx.integrations.vibe import VibeIntegration

INTEGRATIONS: dict[str, Integration] = {
    "claude": ClaudeCodeIntegration(),
    "claude_desktop": ClaudeDesktopAppIntegration(),
    "codex": CodexIntegration(),
    "codex_app": CodexAppIntegration(),
    "opencode": OpenCodeIntegration(),
    "openclaw": OpenClawIntegration(),
    "hermes": HermesIntegration(),
    "pi": PiIntegration(),
    "omp": OhMyPiIntegration(),
    "vibe": VibeIntegration(),
    "copilot": CopilotIntegration(),
    "dsh": DshIntegration(),
}


def get_integration(name: str) -> Integration | None:
    """Get an integration by name."""
    return INTEGRATIONS.get(name)


def list_integrations() -> list[Integration]:
    """List all available integrations."""
    return list(INTEGRATIONS.values())


__all__ = [
    "Integration",
    "IntegrationContext",
    "ClaudeCodeIntegration",
    "ClaudeDesktopAppIntegration",
    "CodexAppIntegration",
    "CopilotIntegration",
    "DshIntegration",
    "HermesIntegration",
    "OhMyPiIntegration",
    "INTEGRATIONS",
    "get_integration",
    "list_integrations",
]
