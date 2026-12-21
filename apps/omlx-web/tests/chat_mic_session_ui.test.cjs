// SPDX-License-Identifier: Apache-2.0
const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const WEB = path.join(__dirname, '..', 'omlx_web');

class FakeSocket {
    constructor(url) {
        this.url = url;
        this.readyState = FakeSocket.CONNECTING;
        this.sent = [];
    }
    get [Symbol.toStringTag]() { return 'WebSocket'; }
    send(data) { this.sent.push(data); }
    close() { this.readyState = FakeSocket.CLOSED; }
    open() {
        this.readyState = FakeSocket.OPEN;
        this.onopen();
    }
    receive(data) { return this.onmessage({data: JSON.stringify(data)}); }
}
FakeSocket.CONNECTING = 0;
FakeSocket.OPEN = 1;
FakeSocket.CLOSING = 2;
FakeSocket.CLOSED = 3;

function loadChatApp() {
    const html = fs.readFileSync(path.join(WEB, 'templates/chat.html'), 'utf8');
    const scripts = html.indexOf('{% block scripts %}');
    const start = html.indexOf('<script>', scripts) + '<script>'.length;
    const end = html.indexOf('</script>', start);
    const source = html.slice(start, end).replace('{{ api_key | tojson }}', '""');

    const sockets = [];
    const worklets = [];
    class Socket extends FakeSocket {
        constructor(url) {
            super(url);
            sockets.push(this);
        }
    }
    class FakeAudioContext {
        constructor() {
            this.sampleRate = 16000;
            this.state = 'running';
            this.destination = {};
            this.audioWorklet = {addModule: async () => {}};
        }
        createMediaStreamSource() { return {connect() {}}; }
        async close() { this.closed = true; }
    }
    class FakeAudioWorkletNode {
        constructor(context, name) {
            this.context = context;
            this.name = name;
            this.port = {};
            worklets.push(this);
        }
        connect() {}
        disconnect() {}
    }
    const mediaStream = {getTracks: () => [{stop() {}}]};
    const storage = new Map();
    const win = {
        t: key => key,
        innerWidth: 1280,
        Element: class {},
        AudioContext: FakeAudioContext,
        matchMedia: () => ({matches: false, addEventListener() {}, removeEventListener() {}}),
        addEventListener() {},
        removeEventListener() {},
    };
    const context = vm.createContext({
        window: win,
        document: {createElement: () => ({}), documentElement: {setAttribute() {}}},
        MutationObserver: class {},
        queueMicrotask: () => {},
        localStorage: {
            getItem: key => storage.has(key) ? storage.get(key) : null,
            setItem: (key, value) => storage.set(key, String(value)),
            removeItem: key => storage.delete(key),
        },
        navigator: {mediaDevices: {getUserMedia: async () => mediaStream}},
        location: {protocol: 'http:', host: '127.0.0.1:1234'},
        WebSocket: Socket,
        AudioWorkletNode: FakeAudioWorkletNode,
        URL: {createObjectURL: () => 'blob:test', revokeObjectURL() {}},
        Blob,
        AbortController,
        alert: message => { throw Error(message); },
        console,
        marked: {use() {}},
        OmlxMarkdownMath: {},
        fetch: async () => { throw Error('unexpected fetch'); },
        setInterval: () => 1,
        clearInterval: () => {},
    });
    vm.runInContext(fs.readFileSync(path.join(WEB, 'static/js/alpine.min.js'), 'utf8'), context);
    context.queueMicrotask = queueMicrotask;
    vm.runInContext(source, context);
    return {app: context.window.Alpine.reactive(context.chatApp()), sockets, worklets};
}

test('realtime mic streams PCM and transcript through Alpine reactive state', async () => {
    const {app, sockets, worklets} = loadChatApp();
    app.currentChatId = 'chat-1';
    app.currentModel = 'whisper-small-polish';
    app.chatSessions = {};
    app.messages = [];
    app.forceScrollToBottom = () => {};
    app.scrollToBottom = () => {};
    app.saveCurrentChat = () => {};
    app.scheduleEnhanceMessages = () => {};

    await app.startMicTranscription();
    assert.equal(sockets.length, 1);
    const ws = sockets[0];
    assert.equal(ws.url, 'ws://127.0.0.1:1234/v1/audio/transcriptions/realtime');
    assert.equal(app.micSession.ws, ws);
    ws.open();
    assert.deepEqual(JSON.parse(ws.sent[0]), {
        type: 'start',
        model: 'whisper-small-polish',
        api_key: '',
    });

    await ws.receive({type: 'ready'});
    assert.equal(worklets.length, 1, 'ready must start microphone capture');
    assert.equal(app.messages.at(-1).content, '[audio] microphone recording');

    const chunk = new Float32Array(2048).fill(0.5);
    worklets[0].port.onmessage({data: chunk});
    worklets[0].port.onmessage({data: chunk});
    assert.equal(ws.sent.length, 2, 'captured audio must be sent over the socket');
    const samples = new Int16Array(ws.sent[1]);
    assert.equal(samples.length, 4094);
    assert.equal(samples[0], 16383);

    await ws.receive({type: 'transcript.delta', delta: 'Hello'});
    const stream = app.getStreamSession('chat-1', false);
    assert.equal(stream.streamingContent, 'Hello');
    await ws.receive({type: 'transcript.partial', text: ' world'});
    assert.equal(stream.streamingContent, 'Hello world');

    app.micSeconds = 5;
    await ws.receive({type: 'transcript.done', text: 'Hello world'});
    const reply = app.messages.at(-1);
    assert.equal(reply.role, 'assistant');
    assert.equal(reply.content, 'Hello world');
    assert.equal(reply._transcription, true);
    assert.equal(app.micSession, null);
    assert.equal(app.micSeconds, 0);
    assert.equal(ws.readyState, FakeSocket.CLOSED);
});
