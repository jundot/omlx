# SPDX-License-Identifier: Apache-2.0
"""Tool-call parser for the Xing4.1-Flash XML completion format.

The chat template instructs the model to emit::

    <function-name><param_key>K</param_key><param_value>V</param_value>...</function-name>

Values are raw text: strings unquoted, non-strings JSON-encoded by the
template. Types are therefore recovered from the tool schema when available.
"""

import json
import re

OPEN_RE = re.compile(
    r"<(?P<name>[A-Za-z_][\w.-]*)(?P<gt>>?)|(?P<name2>[A-Za-z_][\w.-]*)"
)
PARAM_RE = re.compile(
    r"<param_key>(?P<key>.*?)</param_key><param_value>(?P<value>.*?)</param_value>",
    re.DOTALL,
)
_STRING_TYPES = frozenset(("string", "str", "text", "varchar", "char", "enum"))
_BOOL_TYPES = frozenset(("boolean", "bool", "binary"))
_NUMBER_TYPES = frozenset(("integer", "int", "number", "float", "double", "decimal"))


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


def _scan(text: str, tools=None):
    types = _schema_types(tools)
    calls = []
    for opener in OPEN_RE.finditer(text):
        name = opener.group("name") or opener.group("name2")
        gt = opener.group("gt")
        glued = opener.group("name2") is not None
        if name in ("param_key", "param_value"):
            continue
        pos = opener.end()
        closed = False
        if (
            gt is None
            and not glued
            and text[pos : pos + len("</function-name>")] == "</function-name>"
        ):
            calls.append(
                (
                    opener.start(),
                    pos + len("</function-name>"),
                    {"name": name, "arguments": json.dumps({}, ensure_ascii=False)},
                )
            )
            continue
        arguments = {}
        while True:
            param = PARAM_RE.match(text, pos)
            if param is None:
                break
            arguments[param.group("key")] = _convert(
                param.group("value"), types.get(name, {}).get(param.group("key"))
            )
            pos = param.end()
            while pos < len(text) and text[pos] in " \t\r\n":
                pos += 1
        if text[pos : pos + len("</function-name>")] == "</function-name>":
            pos += len("</function-name>")
            closed = True
        if arguments or closed:
            calls.append(
                (
                    opener.start(),
                    pos,
                    {
                        "name": name,
                        "arguments": json.dumps(arguments, ensure_ascii=False),
                    },
                )
            )
    return calls


def parse_tool_call(text: str, tools=None):
    return [call for _, _, call in _scan(text, tools)]


def split_tool_calls(text: str, tools=None):
    scanned = _scan(text, tools)
    if not scanned:
        return text, []
    parts = []
    calls = []
    pos = 0
    for start, end, call in scanned:
        parts.append(text[pos:start])
        calls.append(call)
        pos = end
    parts.append(text[pos:])
    return "".join(parts).strip(), calls
