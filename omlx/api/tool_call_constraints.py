# SPDX-License-Identifier: Apache-2.0
"""Constrain native Flint tool calls with xgrammar structural tags."""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from importlib.util import find_spec
from urllib.parse import quote

from .._torch_stub import install as _install_torch_stub
from .grammar import mark_grammar_thinking_phase

if find_spec("xgrammar") is not None:
    _install_torch_stub()
try:
    import xgrammar as xgr
except ImportError:
    xgr = None

logger = logging.getLogger(__name__)

TOOL_CALL_FORMATS = {
    "flint": "glm_4_7",
}

TOOL_CALL_CONSTRAINT_HEADER = "X-oMLX-Tool-Call-Constraint"

_MAX_WHITESPACE_CNT = 32
_RELAXED_PARAMETERS = {"type": "object"}


@dataclass
class ToolCallConstraint:
    """Whether a request's tool-call constraint was applied, and the grammar."""

    status: str
    compiled_grammar: object = None
    reason: str = ""
    relaxed_tools: tuple[str, ...] = ()

    @property
    def applied(self) -> bool:
        return self.status == "applied"

    @property
    def header_value(self) -> str:
        if self.applied:
            if self.relaxed_tools:
                return "applied; relaxed=" + ",".join(
                    quote(name, safe="") for name in self.relaxed_tools
                )
            return "applied"
        return f"unavailable; {self.reason}"


def anthropic_tool_choice(tool_choice) -> str | dict:
    """Map an Anthropic ``tool_choice`` to the xgrammar ``tool_choice``."""
    if tool_choice is None:
        return "auto"
    if not isinstance(tool_choice, dict):
        tool_choice = tool_choice.model_dump()
    if tool_choice.get("type") == "any":
        return "required"
    if tool_choice.get("type") == "tool" and tool_choice.get("name"):
        return {"type": "function", "function": {"name": tool_choice["name"]}}
    return "auto"


def _structural_tag(fmt: str, tools: list, tool_choice):
    return xgr.get_model_structural_tag(
        fmt,
        tools=tools,
        tool_choice=tool_choice,
        reasoning="auto",
        any_order=True,
        token_markers=True,
        max_whitespace_cnt=_MAX_WHITESPACE_CNT,
    )


def compile_tool_call_grammar(compiler, fmt: str, tools: list, tool_choice="auto"):
    """Compile the tool-call grammar; return (compiled grammar, relaxed tools).

    A tool whose argument schema xgrammar cannot compile keeps its name
    constraint with unconstrained arguments, and is listed as relaxed.
    """
    try:
        compiled = compiler.compile_structural_tag(
            _structural_tag(fmt, tools, tool_choice)
        )
        relaxed: tuple[str, ...] = ()
    except (RuntimeError, ValueError):
        kept, names = [], []
        for tool in tools:
            try:
                compiler.compile_structural_tag(_structural_tag(fmt, [tool], "auto"))
                kept.append(tool)
            except (RuntimeError, ValueError):
                kept.append(
                    {
                        **tool,
                        "function": {
                            **tool["function"],
                            "parameters": _RELAXED_PARAMETERS,
                        },
                    }
                )
                names.append(tool["function"]["name"])
        if not names:
            raise
        compiled = compiler.compile_structural_tag(
            _structural_tag(fmt, kept, tool_choice)
        )
        relaxed = tuple(names)
    return mark_grammar_thinking_phase(compiled, enabled=True, optional=True), relaxed


async def build_tool_call_constraint(
    engine,
    *,
    model_settings,
    tools: list | None,
    tool_choice="auto",
    is_partial: bool = False,
    existing_grammar=None,
) -> ToolCallConstraint | None:
    """Build the tool-call constraint for one request.

    Returns None when the model's ``constrained_tool_calls`` setting is off or
    the request declares no tools. When the setting is on but the constraint
    cannot be applied, the result says why and a warning is logged, so an
    unconstrained run is never mistaken for a constrained one.
    """
    if not tools or model_settings is None or not model_settings.constrained_tool_calls:
        return None

    def unavailable(reason: str) -> ToolCallConstraint:
        logger.warning("Constrained tool calls unavailable: %s", reason)
        return ToolCallConstraint(status="unavailable", reason=reason)

    if existing_grammar is not None:
        return unavailable("the request already uses structured output")
    if is_partial:
        return unavailable("assistant prefill (partial mode) is not supported")

    await engine.start()
    fmt = TOOL_CALL_FORMATS.get(engine.model_type)
    if fmt is None:
        return unavailable("no known tool-call format for this model")
    compiler = engine.grammar_compiler
    if compiler is None or xgr is None:
        return unavailable("the engine has no grammar compiler")
    try:
        compiled, relaxed = await asyncio.to_thread(
            compile_tool_call_grammar, compiler, fmt, tools, tool_choice
        )
    except (RuntimeError, ValueError):
        return unavailable("grammar compilation failed")
    if relaxed:
        logger.warning(
            "constrained_tool_calls: could not compile the argument schemas of "
            "%d tool(s); only their names are constrained",
            len(relaxed),
        )
    return ToolCallConstraint(
        status="applied", compiled_grammar=compiled, relaxed_tools=relaxed
    )


def check_constrained_tool_calls(constraint, tool_calls, tools) -> None:
    """Report a grammar mismatch without logging request or generation content."""
    if constraint is None or not constraint.applied or not tool_calls:
        return
    schemas = {
        tool["function"]["name"]: tool["function"].get("parameters") or {}
        for tool in tools
    }
    for call in tool_calls:
        name = call.function.name
        if name not in schemas:
            break
        if name in constraint.relaxed_tools:
            continue
        schema = schemas[name]
        try:
            arguments = json.loads(call.function.arguments)
        except ValueError:
            break
        if (
            not isinstance(arguments, dict)
            or not set(schema.get("required", ())) <= arguments.keys()
        ):
            break
        properties = schema.get("properties")
        if (
            properties is not None
            and schema.get("additionalProperties") is False
            and arguments.keys() - properties.keys()
        ):
            break
    else:
        return
    logger.warning("A constrained tool call did not match its declared schema")
