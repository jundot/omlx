# SPDX-License-Identifier: Apache-2.0
"""Grammar framing for Inkling 2, which writes its own block headers."""

from ...api.grammar import mark_grammar_thinking_phase

_MESSAGE_MODEL = "<|message_model|>"
_TEXT_HEADER = "<|message_model|><|content_text|>"
_THINKING_HEADER = "<|message_model|><|content_thinking|>"
_TOOL_HEADER = "<|content_invoke_tool_json|>"
_END_MESSAGE = "<|end_message|>"
_BLOCK_MARKERS = [
    "<|message_model|>",
    "<|content_thinking|>",
    "<|content_text|>",
    "<|content_xml|>",
    "<|content_invoke_tool_json|>",
]
_TOOL_EXCLUDES = [*_BLOCK_MARKERS, _END_MESSAGE]
_EFFORT_OFF = ("none", "off", "no_think")


def _thinking_enabled(chat_template_kwargs: dict) -> bool:
    effort = chat_template_kwargs.get("reasoning_effort")
    if effort is None:
        return chat_template_kwargs.get("enable_thinking") is not False
    if isinstance(effort, str):
        effort = effort.strip().lower()
        if effort in _EFFORT_OFF:
            return False
        try:
            effort = float(effort)
        except ValueError:
            return True
    return effort != 0


def _block(begin: str, content: dict) -> dict:
    return {"type": "tag", "begin": begin, "content": content, "end": _END_MESSAGE}


def _tool_block() -> dict:
    """Match one Inkling 2 tool-invocation block.

    Format: ``<|message_model|><tool_name><|content_invoke_tool_json|><payload><|end_message|>``.
    Tool payload validation stays with the output parser, matching
    ``with_tool_call_alternative``.
    """
    return _block(
        _MESSAGE_MODEL,
        {
            "type": "sequence",
            "elements": [
                {"type": "regex", "pattern": r"[^\s<>]+"},
                {"type": "const_string", "value": _TOOL_HEADER},
                {"type": "any_text", "excludes": _TOOL_EXCLUDES},
            ],
        },
    )


def structural_tag(
    fmt: dict, *, thinking: bool, allow_tool_calls: bool = False
) -> dict:
    """Return the structural tag that frames ``fmt`` as the turn's answer."""
    answer = _block(_TEXT_HEADER, fmt)
    header_in_prompt = _block("", fmt)
    reply = answer
    if allow_tool_calls:
        tool_calls = {"type": "plus", "content": _tool_block()}
        reply = {"type": "or", "elements": [answer, tool_calls]}
    turns = [reply, header_in_prompt]
    if thinking:
        thought = _block(
            _THINKING_HEADER, {"type": "any_text", "excludes": _BLOCK_MARKERS}
        )
        turns.append({"type": "sequence", "elements": [thought, reply]})
    return {"type": "structural_tag", "format": {"type": "or", "elements": turns}}


def compile_answer_grammar(
    compiler,
    fmt: dict,
    chat_template_kwargs: dict,
    *,
    max_whitespace_cnt: int,
    allow_tool_calls: bool = False,
):
    """Compile ``fmt`` inside the block structure of an Inkling 2 turn."""
    if fmt["type"] == "json_schema":
        fmt = {**fmt, "max_whitespace_cnt": max_whitespace_cnt}
    thinking = _thinking_enabled(chat_template_kwargs)
    compiled = compiler.compile_structural_tag(
        structural_tag(fmt, thinking=thinking, allow_tool_calls=allow_tool_calls)
    )
    return mark_grammar_thinking_phase(compiled, enabled=thinking, optional=thinking)
