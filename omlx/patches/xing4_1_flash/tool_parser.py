# SPDX-License-Identifier: Apache-2.0
"""Tool-call parser for the Xing4.1-Flash XML completion format.

The chat template instructs the model to emit::

    <function-name><param_key>K</param_key><param_value>V</param_value>...</function-name>

Values are raw text: strings unquoted, non-strings JSON-encoded by the
template. Types are therefore recovered from the tool schema when available.
"""

import json
import re

CALL_RE = re.compile(
    r"<(?P<name>[A-Za-z_][\w.-]*)>"
    r"(?P<body>(?:<param_key>.*?</param_key><param_value>.*?</param_value>\s*)*)"
    r"</function-name>",
    re.DOTALL,
)
PARAM_RE = re.compile(
    r"<param_key>(?P<key>.*?)</param_key><param_value>(?P<value>.*?)</param_value>",
    re.DOTALL,
)
_STRING_TYPES = frozenset(("string", "str", "text", "varchar", "char", "enum"))
_BOOL_TYPES = frozenset(("boolean", "bool", "binary"))
_NUMBER_TYPES = frozenset(
    ("integer", "int", "number", "float", "double", "decimal")
)


def _schema_types(tools) -> dict:
    types = {}
    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        function = tool.get("function") or tool
        name = function.get("name")
        if not name:
            continue
        properties = (function.get("parameters") or {}).get("properties") or {}
        types[name] = {
            key: (value.get("type") if isinstance(value, dict) else None)
            for key, value in properties.items()
        }
    return types


def _convert(value: str, type_name) -> object:
    if type_name is None:
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    name = str(type_name).strip().lower()
    if name in _STRING_TYPES:
        return value
    if name in _BOOL_TYPES:
        return value.strip().lower() in ("true", "1", "yes")
    if name in _NUMBER_TYPES:
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def parse_tool_call(text: str, tools=None):
    types = _schema_types(tools)
    calls = []
    for match in CALL_RE.finditer(text):
        name = match.group("name")
        arguments = {}
        for param in PARAM_RE.finditer(match.group("body")):
            key = param.group("key")
            arguments[key] = _convert(
                param.group("value"), types.get(name, {}).get(key)
            )
        calls.append(
            {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)}
        )
    return calls
