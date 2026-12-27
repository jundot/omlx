# SPDX-License-Identifier: Apache-2.0
"""``to=commentary`` notes from Muse Glimmer are visible content, not a tool call."""

import pytest

from omlx.adapter.muse_glimmer import _extract_tool_calls, _MuseChannelSplitter

THINK = " to=self<|message|>plan<|eom|>"
NOTE = "<|start|>assistant to=commentary<|message|>Reading the file.<|eom|>"
CALL = (
    '<|start|>assistant to=read<|message|><atem:function_calls>\n<atem:invoke name="read">\n'
    '<atem:parameter name="path">a.cs</atem:parameter>\n</atem:invoke>\n'
    "</atem:function_calls><|eot|>"
)


def _run(raw: str, size: int) -> tuple[str, str]:
    splitter = _MuseChannelSplitter()
    stream = visible = ""
    for i in range(0, len(raw), size):
        s, v = splitter.feed(raw[i : i + size])
        stream, visible = stream + s, visible + v
    s, v = splitter.finish()
    return stream + s, visible + v


@pytest.mark.parametrize("size", [1, 7, 10_000])
def test_note_before_a_tool_call_is_content(size):
    stream, visible = _run(THINK + NOTE + CALL, size)
    assert stream == visible == "<think>plan</think>Reading the file."


def test_note_does_not_hide_or_invent_tool_calls():
    calls = _extract_tool_calls(THINK + NOTE + CALL, None)
    assert calls == [{"name": "read", "arguments": '{"path":"a.cs"}'}]


def test_note_is_kept_apart_from_the_final_answer():
    answer = "<|start|>assistant to=user<|message|>Done.<|eot|>"
    assert _run(THINK + NOTE + answer, 5)[1] == "<think>plan</think>Reading the file.\n\nDone."


def test_turns_without_a_note_are_unchanged():
    answer = "<|start|>assistant to=user<|message|>Done.<|eot|>"
    assert _run(THINK + answer, 5)[1] == "<think>plan</think>Done."
    assert _run(THINK + CALL, 5)[1] == "<think>plan</think>"
