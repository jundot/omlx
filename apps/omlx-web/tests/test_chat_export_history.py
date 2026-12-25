# SPDX-License-Identifier: Apache-2.0
"""Exercise the chat page's "Download chats" export (#4060)."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

CHAT_TEMPLATE = Path(__file__).parents[1] / "omlx_web" / "templates" / "chat.html"

METHODS = [
    "isTemporaryChat",
    "toggleTemporaryChat",
    "discardTemporaryChat",
    "resetStreamSession",
    "createThinkingState",
    "messageForStorage",
    "saveCurrentChat",
    "saveChatHistory",
    "sortChatHistory",
    "cloneData",
    "downloadChats",
    "loadChatHistory",
]


def _sources():
    source = CHAT_TEMPLATE.read_text()
    consts = [
        re.search(r"^ *const " + name + r" = [^\n]*;$", source, re.M).group()
        for name in ("MAX_CHAT_HISTORY_SIZE", "CHAT_HISTORY_STORAGE_KEY")
    ]
    methods = [
        re.search(
            r"^( +)(?:async )?" + name + r"\(.*?\) \{.*?^\1\},",
            source,
            re.M | re.S,
        ).group()
        for name in METHODS
    ]
    return "\n".join(consts), "\n".join(methods)


def _run(body: str):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is required to exercise Chat JavaScript")
    consts, methods = _sources()
    script = (
        consts
        + """
const store = new Map();
const localStorage = {
    quota: Infinity,
    getItem: key => (store.has(key) ? store.get(key) : null),
    setItem(key, value) {
        if (String(value).length > this.quota) {
            const err = new Error('The quota has been exceeded.');
            err.name = 'QuotaExceededError';
            throw err;
        }
        store.set(key, String(value));
    },
};
let exported = null;
const URL = {createObjectURL: blob => { exported = blob; return 'blob:chats'; },
             revokeObjectURL() {}};
const document = {
    createElement: () => ({click() {}}),
    body: {appendChild() {}, removeChild() {}},
};
console.error = () => {};
console.warn = () => {};
"""
        + "const app = {"
        + methods
        + "};\n"
        + """
app.chatHistory = [];
app.chatSessions = {};
app.streamSessions = {};
app.getStreamSession = id => app.streamSessions[id] || null;
app.cancelStreamTransport = () => {};
app.currentChatId = 'chat_1';
app.currentModel = 'model';
app.systemPrompt = '';
app.activePromptProfile = null;
app.getChatSession = id => app.chatSessions[id] || null;
app.resolveAutoChatTitle = (messages, existing) => existing?.title || 'Untitled';
app.syncSessionModelSettingsFromUi = () => {};
app.captureSessionModelSettings = () => ({});
app.saveModelSettingsForModel = () => {};
app.resolveGatewayModelId = model => model;
const exportedChats = async () => {
    exported = null;
    await app.downloadChats();
    return exported ? JSON.parse(await exported.text()) : null;
};
(async () => {
"""
        + body
        + "\n})();\n"
    )
    return json.loads(subprocess.check_output([node, "-e", script], text=True))


def test_export_keeps_messages_that_exceed_the_storage_quota():
    result = _run("""
const systemPrompt = 'context '.repeat(1000);
const session = {messages: [], model: 'model', systemPrompt, modelSettingsByModel: {}};
app.chatSessions.chat_1 = session;
app.systemPrompt = systemPrompt;
app.saveCurrentChat('chat_1');
localStorage.quota = localStorage.getItem(CHAT_HISTORY_STORAGE_KEY).length + 100;
session.messages.push({id: 'u1', role: 'user', content: 'question'});
session.messages.push({id: 'a1', role: 'assistant', content: 'answer',
                       meta: {systemPrompt}});
app.saveCurrentChat('chat_1', session.messages, session.model, systemPrompt);
const stored = JSON.parse(localStorage.getItem(CHAT_HISTORY_STORAGE_KEY));
const chats = await exportedChats();
console.log(JSON.stringify({
    storedMessages: stored[0].messages.length,
    exported: chats.map(c => ({id: c.id, systemPrompt: c.systemPrompt === systemPrompt,
                               messages: c.messages.map(m => [m.role, m.content])})),
}));
""")
    # Storage still holds the snapshot from before the quota hit.
    assert result["storedMessages"] == 0
    assert result["exported"] == [
        {
            "id": "chat_1",
            "systemPrompt": True,
            "messages": [["user", "question"], ["assistant", "answer"]],
        }
    ]


def test_temporary_chat_stays_out_of_history_and_export():
    """Switching to temporary, saving, and a stream finishing after leaving."""
    result = _run("""
app.chatSessions.chat_old = {messages: [], model: 'model', systemPrompt: '',
                             modelSettingsByModel: {}};
app.saveCurrentChat('chat_old', [{id: 'o1', role: 'user', content: 'kept'}]);
const session = {messages: [], model: 'model', systemPrompt: '',
                 modelSettingsByModel: {}};
app.chatSessions.chat_1 = session;
app.messages = session.messages;
app.saveCurrentChat('chat_1');
await app.toggleTemporaryChat();
session.messages.push({id: 'u1', role: 'user', content: 'secret'});
app.saveCurrentChat('chat_1');
const stream = {chatId: 'chat_1', isStreaming: true};
app.streamSessions.chat_1 = stream;
app.discardTemporaryChat('chat_1');
app.currentChatId = 'chat_2';
app.saveCurrentChat('chat_1', session.messages, 'model', '');
app.resetStreamSession(stream);
const stored = JSON.parse(localStorage.getItem(CHAT_HISTORY_STORAGE_KEY));
const chats = await exportedChats();
console.log(JSON.stringify({stored: stored.map(c => c.id),
                            exported: chats.map(c => c.id),
                            sessions: Object.keys(app.chatSessions)}));
""")
    assert result == {"stored": ["chat_old"], "exported": ["chat_old"],
                      "sessions": ["chat_old"]}


def test_export_keeps_the_current_chat_when_another_chat_is_pinned():
    """Pinned chats sort first, so the quota trim drops the chat in use."""
    result = _run("""
const systemPrompt = 'context '.repeat(1000);
const newSession = () => ({messages: [], model: 'model', systemPrompt, modelSettingsByModel: {}});
const say = (id, text) => {
    const s = app.chatSessions[id];
    s.messages.push({id: id + '_u' + s.messages.length, role: 'user', content: text});
    s.messages.push({id: id + '_a' + s.messages.length, role: 'assistant', content: 're: ' + text,
                     meta: {systemPrompt}});
    app.saveCurrentChat(id, s.messages, s.model, systemPrompt);
};
app.systemPrompt = systemPrompt;
app.chatSessions.chat_old = newSession();
say('chat_old', 'earlier question');
app.chatHistory.find(c => c.id === 'chat_old').pinned = true;
app.sortChatHistory();
app.saveChatHistory();
app.chatSessions.chat_1 = newSession();
app.currentChatId = 'chat_1';
say('chat_1', 'first');
localStorage.quota = localStorage.getItem(CHAT_HISTORY_STORAGE_KEY).length + 100;
say('chat_1', 'second');
const chats = await exportedChats();
console.log(JSON.stringify({chats}));
""")
    assert sorted(
        (c["id"], [m["content"] for m in c["messages"]]) for c in result["chats"]
    ) == [
        ("chat_1", ["first", "re: first", "second", "re: second"]),
        ("chat_old", ["earlier question", "re: earlier question"]),
    ]


def test_chat_started_before_history_loads_keeps_saved_chats():
    """New Chat can save before init() has loaded the history."""
    result = _run("""
localStorage.setItem(CHAT_HISTORY_STORAGE_KEY, JSON.stringify([
    {id: 'chat_a', title: 'A', messages: [], updatedAt: '2026-01-02T00:00:00Z'},
    {id: 'chat_b', title: 'B', messages: [], updatedAt: '2026-01-01T00:00:00Z'},
]));
app.chatHistoryPending = true;
app.chatSessions.chat_1 = {messages: [], model: 'model', systemPrompt: '',
                           modelSettingsByModel: {}};
app.saveCurrentChat('chat_1');
const ids = () => JSON.parse(localStorage.getItem(CHAT_HISTORY_STORAGE_KEY))
    .map(c => c.id);
const beforeLoad = ids();
app.loadChatHistory();
console.log(JSON.stringify({beforeLoad, after: ids()}));
""")
    assert result == {
        "beforeLoad": ["chat_a", "chat_b"],
        "after": ["chat_1", "chat_a", "chat_b"],
    }


def test_storage_quota_sets_visible_notice_and_clears_when_space_returns():
    result = _run("""
const big = 'payload '.repeat(200);
const makeChat = (id, pinned = false) => ({
    id,
    title: id,
    pinned,
    messages: [{id: id + '_m', role: 'user', content: big}],
    updatedAt: '2026-01-01T00:00:00Z',
});
app.chatStorageNotice = null;
app.currentChatId = 'chat_2';
app.chatHistory = [makeChat('chat_1')];
app.saveChatHistory();
const afterCleanSave = app.chatStorageNotice;

const oneChatSize = localStorage.getItem(CHAT_HISTORY_STORAGE_KEY).length;
localStorage.quota = oneChatSize + 50;
app.chatHistory = [makeChat('chat_2'), makeChat('chat_1')];
app.saveChatHistory();
const afterUnpinnedTrim = app.chatStorageNotice;

app.chatStorageNotice = null;
app.currentChatId = 'chat_unsaved';
app.saveChatHistory();
const afterUnsavedCurrentTrim = app.chatStorageNotice;

app.currentChatId = 'chat_2';
app.chatHistory = [makeChat('chat_1', true), makeChat('chat_2')];
app.saveChatHistory();
const afterPinnedTrim = app.chatStorageNotice;

app.chatStorageNotice = null;
localStorage.quota = 20;
app.saveChatHistory();
const afterFailure = app.chatStorageNotice;

localStorage.quota = Infinity;
app.chatHistory = [makeChat('chat_2')];
app.saveChatHistory();
const afterRecovery = app.chatStorageNotice;

console.log(JSON.stringify({
    afterCleanSave,
    afterUnpinnedTrim,
    afterUnsavedCurrentTrim,
    afterPinnedTrim,
    afterFailure,
    afterRecovery,
}));
""")
    assert result == {
        "afterCleanSave": None,
        "afterUnpinnedTrim": "trimmed",
        "afterUnsavedCurrentTrim": "trimmed",
        "afterPinnedTrim": "failed",
        "afterFailure": "failed",
        "afterRecovery": None,
    }
    html = CHAT_TEMPLATE.read_text()
    banner = re.search(
        r'<div x-show="chatStorageNotice".*?<div class="input-container"',
        html,
        re.S,
    )
    assert banner is not None
    assert "chat.storage_trimmed_notice" in banner.group()
    assert "chat.storage_full_notice" in banner.group()
    assert '@click="downloadChats()"' in banner.group()
