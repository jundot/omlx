# SPDX-License-Identifier: Apache-2.0
"""Parser for the INTELLECT-4 native tool-call protocol.

Each tool call is a block of tag-delimited fields::

    <｜tool｜><｜name｜>NAME</｜name｜><｜content｜>
    <｜arg｜><｜name｜>KEY</｜name｜><｜content｜>VALUE</｜content｜></｜arg｜>
    </｜content｜></｜tool｜>

Outer ``<｜tool｜>`` markers may be stripped before parsing, so bare block
bodies are accepted as well.
"""

from __future__ import annotations

import ast
import json
from typing import Any

tool_call_start = "<｜tool｜>"
tool_call_end = "</｜tool｜>"

_NAME_OPEN = "<｜name｜>"
_NAME_CLOSE = "</｜name｜>"
_CONTENT_OPEN = "<｜content｜>"
_CONTENT_CLOSE = "</｜content｜>"
_ARG_OPEN = "<｜arg｜>"
_ARG_CLOSE = "</｜arg｜>"
_WHITESPACE = " \t\r\n"


def is_intellect4_template(template: str | None) -> bool:
    """Return whether a chat template uses the INTELLECT-4 tool protocol."""
    if not isinstance(template, str):
        return False
    return (
        "<｜environment｜>" in template
        and tool_call_start in template
        and "<｜DSML｜" not in template
    )


def _skip_whitespace(text: str, pos: int) -> int:
    while pos < len(text) and text[pos] in _WHITESPACE:
        pos += 1
    return pos


def _parse_name(text: str, pos: int, context: str) -> tuple[str, int]:
    if not text.startswith(_NAME_OPEN, pos):
        raise ValueError(f"Expected {_NAME_OPEN} in {context}")
    start = pos + len(_NAME_OPEN)
    end = text.find(_NAME_CLOSE, start)
    if end == -1:
        raise ValueError(f"Unterminated {_NAME_OPEN} in {context}")
    name = text[start:end].strip()
    if not name:
        raise ValueError(f"Empty name in {context}")
    if "<｜" in name or "</｜" in name:
        raise ValueError(f"Unexpected marker in {context} name")
    return name, end + len(_NAME_CLOSE)


def _parse_argument(text: str, pos: int) -> tuple[str, str, int]:
    pos = _skip_whitespace(text, pos + len(_ARG_OPEN))
    key, pos = _parse_name(text, pos, "argument")
    pos = _skip_whitespace(text, pos)
    if not text.startswith(_CONTENT_OPEN, pos):
        raise ValueError(f"Expected {_CONTENT_OPEN} for argument {key!r}")
    start = pos + len(_CONTENT_OPEN)
    arg_close = text.find(_ARG_CLOSE, start)
    if arg_close == -1:
        raise ValueError(f"Unterminated argument {key!r}")
    body = text[start:arg_close].rstrip(_WHITESPACE)
    if not body.endswith(_CONTENT_CLOSE):
        raise ValueError(
            f"Expected {_CONTENT_CLOSE} before {_ARG_CLOSE} for argument {key!r}"
        )
    raw = body[: -len(_CONTENT_CLOSE)]
    if _ARG_OPEN in raw:
        raise ValueError(f"Nested or unterminated argument near {key!r}")
    return key, raw, arg_close + len(_ARG_CLOSE)


def _parse_block(
    text: str, pos: int, wrapped: bool
) -> tuple[str, list[tuple[str, str]], int]:
    if wrapped:
        pos = _skip_whitespace(text, pos + len(tool_call_start))
    name, pos = _parse_name(text, pos, "tool call")
    pos = _skip_whitespace(text, pos)
    if not text.startswith(_CONTENT_OPEN, pos):
        raise ValueError(f"Expected {_CONTENT_OPEN} after tool name")
    pos += len(_CONTENT_OPEN)
    args: list[tuple[str, str]] = []
    while True:
        pos = _skip_whitespace(text, pos)
        if text.startswith(_CONTENT_CLOSE, pos):
            pos += len(_CONTENT_CLOSE)
            break
        if not text.startswith(_ARG_OPEN, pos):
            raise ValueError("Expected argument block or end of tool content")
        key, raw, pos = _parse_argument(text, pos)
        args.append((key, raw))
    if wrapped:
        pos = _skip_whitespace(text, pos)
        if not text.startswith(tool_call_end, pos):
            raise ValueError(f"Expected {tool_call_end} to close tool call")
        pos += len(tool_call_end)
    return name, args, pos


def _string_argument_keys(tools: Any | None, name: str) -> set[str]:
    keys: set[str] = set()
    if not isinstance(tools, (list, tuple)):
        return keys
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        function = tool.get("function")
        if not isinstance(function, dict) or function.get("name") != name:
            continue
        parameters = function.get("parameters")
        if not isinstance(parameters, dict):
            continue
        properties = parameters.get("properties")
        if not isinstance(properties, dict):
            continue
        for key, schema in properties.items():
            if not isinstance(schema, dict):
                continue
            schema_type = schema.get("type")
            if schema_type == "string" or (
                isinstance(schema_type, list) and "string" in schema_type
            ):
                keys.add(key)
    return keys


def _decode_value(raw: str, is_string: bool) -> Any:
    if is_string:
        return raw
    candidate = raw.strip(_WHITESPACE)
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass
    try:
        return ast.literal_eval(candidate)
    except (ValueError, SyntaxError):
        return raw


def parse_tool_call(
    text: str, tools: Any | None = None
) -> dict[str, Any] | list[dict[str, Any]]:
    """Parse INTELLECT-4 tool-call blocks into name and arguments dicts.

    Accepts wrapped ``<｜tool｜>`` blocks or bare block bodies. Returns one
    dict for a single block, or a list of dicts for several blocks.
    """
    if not isinstance(text, str):
        raise ValueError("Tool-call text must be a string")
    pos = _skip_whitespace(text, 0)
    wrapped = text.startswith(tool_call_start, pos)
    if wrapped:
        marker = tool_call_start
    elif text.startswith(_NAME_OPEN, pos):
        marker = _NAME_OPEN
    else:
        raise ValueError("No INTELLECT-4 tool-call block found")
    blocks: list[tuple[str, list[tuple[str, str]]]] = []
    while pos < len(text):
        pos = _skip_whitespace(text, pos)
        if pos >= len(text):
            break
        if not text.startswith(marker, pos):
            raise ValueError("Unexpected text outside tool-call block")
        name, args, pos = _parse_block(text, pos, wrapped)
        blocks.append((name, args))
    if not blocks:
        raise ValueError("No INTELLECT-4 tool-call block found")
    parsed: list[dict[str, Any]] = []
    for name, args in blocks:
        string_keys = _string_argument_keys(tools, name)
        arguments: dict[str, Any] = {}
        for key, raw in args:
            arguments[key] = _decode_value(raw, key in string_keys)
        parsed.append({"name": name, "arguments": arguments})
    if len(parsed) == 1:
        return parsed[0]
    return parsed
