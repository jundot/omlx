# SPDX-License-Identifier: Apache-2.0
"""Regression contract for browser-to-inference stream cancellation."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

CHAT_TEMPLATE = (
    Path(__file__).parents[1] / "omlx_web" / "templates" / "chat.html"
)


def test_stop_cancels_the_open_response_reader_before_aborting_fetch():
    source = CHAT_TEMPLATE.read_text(encoding="utf-8")
    helper_start = source.index("cancelStreamTransport(stream)")
    helper_end = source.index("stopChatStreaming(chatId)", helper_start)
    helper = source[helper_start:helper_end]

    assert "reader.cancel('Stopped by user')" in helper
    assert helper.index("reader.cancel('Stopped by user')") < helper.index(
        "stream.abortController?.abort()"
    )


def test_stream_exposes_its_response_reader_to_every_stop_path():
    source = CHAT_TEMPLATE.read_text(encoding="utf-8")

    assert "stream.responseReader = reader;" in source
    assert "this.cancelStreamTransport(stream);" in source
    assert (
        "this.cancelStreamTransport(this.getStreamSession(chatId, false));" in source
    )


def _stream_error_branch():
    """The ``catch`` of ``streamResponse`` for errors that are not the Stop button.

    A backgrounded WebKit tab kills the fetch mid-stream (``TypeError: Load failed``),
    so this path must keep the tokens that already reached the screen.
    """
    source = CHAT_TEMPLATE.read_text(encoding="utf-8")
    catch_start = source.index("[streamResponse] catch error:")
    catch_end = source.index("} finally {", catch_start)
    catch = source[catch_start:catch_end]
    abort_at = catch.index("if (error.name === 'AbortError')")
    return catch[catch.index("} else {", abort_at) :]


def test_stream_error_keeps_the_text_already_streamed():
    branch = _stream_error_branch()

    assert "stream.streamingContent" in branch
    assert "stream._toolRoundContent" in branch


def test_stream_error_keeps_the_reasoning_already_streamed():
    branch = _stream_error_branch()

    assert "hasVisibleThinking(stream.streamingThinking)" in branch
    assert "this.attachThinkingToAssistantMessage(" in branch


def test_stream_error_still_reports_when_nothing_was_streamed():
    branch = _stream_error_branch()

    assert "Error: ${error.message}" in branch


def test_server_error_event_mid_stream_reaches_the_reply():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is required to exercise Chat JavaScript")
    source = CHAT_TEMPLATE.read_text(encoding="utf-8")
    start = source.index("async streamResponse(streamContext = null, depth = 0)")
    method = source[start : source.index("stopStreaming()", start)]
    script = "const methods = {" + method + "};\n" + """
const session = {messages: [{role: 'user', content: 'hi'}], model: 'm'};
const stream = {thinkingState: {}, statusLog: [], targetMessageId: null};
const state = {
    ...methods,
    currentChatId: 'chat',
    currentModel: 'm',
    availableModels: [],
    recentStats: {},
    getChatSession: () => session,
    getStreamSession: () => stream,
    resolveGatewayModelId: id => id,
    newMessageId: () => 'reply',
    buildStreamRecentStats: () => ({}),
};
const app = new Proxy(state, {
    get: (target, key) => key in target ? target[key] : () => undefined,
});
globalThis.window = {t: key => key};
console.log = console.error = () => {};
const events = [
    {choices: [{delta: {content: 'partial'}}]},
    {error: {message: 'memory limit', type: 'server_error'}},
];
globalThis.fetch = async () => new Response(
    events.map(e => `data: ${JSON.stringify(e)}\\n\\n`).join('') + 'data: [DONE]\\n\\n');
app.streamResponse().then(() => process.stdout.write(
    JSON.stringify(session.messages.slice(1).map(m => m.content))));
"""
    result = json.loads(subprocess.check_output([node, "-e", script], text=True))

    assert result == ["partial\n\nError: memory limit"]
