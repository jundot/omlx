# SPDX-License-Identifier: Apache-2.0
"""Parse Amazon Ergo tool-call envelopes for mlx-lm.

Ergo writes each call as its own envelope of control tokens around compact
JSON, and parallel calls as consecutive envelopes::

    <ctrl3>{"name":"get_weather","arguments":{"city":"Paris"}}<ctrl4>

This module has the interface of ``mlx_lm.tool_parsers.*`` and is registered
as ``mlx_lm.tool_parsers.ergo`` by :func:`omlx.patches.ergo.apply_ergo_patch`.
"""

from __future__ import annotations

import json
import re
from typing import Any

tool_call_start = "<ctrl3>"
tool_call_end = "<ctrl4>"

# The private-use characters the rank-zero detokenizer writes for control
# tokens (see protocol.py). One code point per token id, so they are matched
# here without importing the protocol module.
CONTROL_SENTINEL_BASE = 0xF0000
_CONTROL_SENTINELS = re.compile("[\U000f0000-\U000f0fff]")

# Ergo sometimes emits the reasoning close inside the payload, e.g.
# ``<ctrl3>{"name":"Bash","arguments":<ctrl2>{"command":"ls"}}<ctrl4>``.
_STRAY_REASONING_CLOSE = "<ctrl2>"


def _clean(text: str) -> str:
    text = _CONTROL_SENTINELS.sub("", text)
    return text.replace(_STRAY_REASONING_CLOSE, "").strip()


def _parse_one(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("Ergo tool call must be a JSON object")
    name = payload.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Ergo tool call is missing a function name")
    arguments = payload.get("arguments")
    if arguments is None:
        arguments = {}
    elif isinstance(arguments, str):
        decoded = json.loads(arguments) if arguments.strip() else {}
        arguments = decoded
    if not isinstance(arguments, dict):
        raise ValueError(f"Ergo tool call {name!r} arguments must be a JSON object")
    return {"name": name.strip(), "arguments": arguments}


def parse_tool_call(text: str, tools: Any = None) -> dict[str, Any] | list:
    """Parse one envelope payload. Raises on anything that is not a full call."""
    payload = json.loads(_clean(text))
    if isinstance(payload, list):
        if not payload:
            raise ValueError("Ergo tool call list is empty")
        return [_parse_one(item) for item in payload]
    return _parse_one(payload)
