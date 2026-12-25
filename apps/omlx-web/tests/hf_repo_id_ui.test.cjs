// SPDX-License-Identifier: Apache-2.0
const {test} = require('node:test');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const assert = require('node:assert/strict');

const root = path.join(__dirname, '..');
const source = fs.readFileSync(path.join(root, 'omlx_web/static/js/dashboard.js'), 'utf8');
const context = {
    localStorage: {getItem: () => null}, window: {t: key => key}, console, URL,
    alert: message => {throw Error(message)},
};
const app = vm.runInNewContext(source + '\n dashboard;', context)();

// A link copied from a model page reduces to the owner/repo id the downloader needs.
[
    ['https://huggingface.co/mlx-community/Llama-3-8B-4bit', 'mlx-community/Llama-3-8B-4bit'],
    ['https://huggingface.co/mlx-community/Llama-3-8B-4bit/tree/main?tab=files', 'mlx-community/Llama-3-8B-4bit'],
    ['http://www.huggingface.co/mlx-community/Llama-3-8B-4bit', 'mlx-community/Llama-3-8B-4bit'],
    ['//huggingface.co/mlx-community/Llama-3-8B-4bit', 'mlx-community/Llama-3-8B-4bit'],
    ['hf.co/mlx-community/Llama-3-8B-4bit', 'mlx-community/Llama-3-8B-4bit'],
    // Anything else is passed through as typed, including a plain id.
    ['  mlx-community/Llama-3-8B-4bit  ', 'mlx-community/Llama-3-8B-4bit'],
    ['john.smith/my-model', 'john.smith/my-model'],
    ['https://github.com/mlx-project/mlx-models', 'https://github.com/mlx-project/mlx-models'],
    ['', ''],
].forEach(([input, expected]) => assert.equal(
    app.hfRepoIdFromInput(input), expected, `hfRepoIdFromInput(${JSON.stringify(input)})`));

// Enter and Download use the normalized id for the model lookup and field value.
let opened;
app.openModelDetail = (repoId, tab) => { opened = [repoId, tab]; };
app.hfRepoId = 'https://huggingface.co/mlx-community/Llama-3-8B-4bit/tree/main';
app.startHFDownload();
assert.deepEqual(opened, ['mlx-community/Llama-3-8B-4bit', 'files']);
assert.equal(app.hfRepoId, 'mlx-community/Llama-3-8B-4bit');

// A configured mirror URL, including an endpoint path prefix, is reduced the same way.
app.globalSettings.huggingface.endpoint = 'https://mirror.example:8443/hf';
[
    ['https://mirror.example:8443/hf/owner/repo/tree/main', 'owner/repo'],
    ['mirror.example:8443/hf/owner/repo', 'owner/repo'],
    ['https://mirror.example:8443/owner/repo', 'owner/repo'],
].forEach(([input, expected]) => assert.equal(
    app.hfRepoIdFromInput(input), expected, `hfRepoIdFromInput(${JSON.stringify(input)})`));

const file = (name, kind, extra = {}) => ({name, kind, size: 10, required: true, preselected: true, ...extra});
const config = file('config.json', 'other');
const shard = file('model.safetensors', 'weights');
const duplicate = file('consolidated.safetensors', 'weights');
app.hfModelDetail = {repo_id: 'o/r', files: [config, shard, duplicate], update_files: []};
app.resetHfSelection();
assert.equal(app.hfSkipsRequired(), false);
app.toggleHfFile(config);
app.toggleHfFile(duplicate);
assert.equal(app.hfSelectedNames().join(), 'config.json,model.safetensors');
assert.equal(app.hfSelectionSize(), 20);
assert.equal(app.hfSkipsRequired(), true);
assert.equal(app.hfLacksWeights(), true);

app.hfModelDetail = {
    repo_id: 'o/r',
    files: [{...config, outdated: true}, {...shard, local: true}, duplicate],
    update_files: ['config.json', 'consolidated.safetensors'],
};
app.resetHfSelection();
assert.equal(app.hfUpdateSize(), 20);
app.toggleHfFile(duplicate);
assert.equal(app.hfUpdateNames().join(), 'config.json');
assert.equal(app.hfUpdateSize(), 10);

app.hfModelDetail = {repo_id: 'o/r', files: [{...config, local: true}, {...shard, outdated: true}], update_files: []};
assert.equal(app.hfLacksWeights(), false);

function createDetailApp(fetchImpl) {
    const timers = new Map();
    let nextTimerId = 1;
    const ctx = vm.createContext({
        fetch: fetchImpl,
        AbortController,
        URLSearchParams,
        URL,
        setTimeout: (fn, ms) => {
            const id = nextTimerId++;
            timers.set(id, {fn, ms});
            return id;
        },
        clearTimeout: id => timers.delete(id),
        console: {error() {}},
        localStorage: {getItem: () => null, setItem: () => {}},
        window: {t: key => key, location: {href: ''}},
    });
    vm.runInContext(source, ctx);
    return {detailApp: ctx.dashboard(), timers};
}

function abortableFetch(requests) {
    return (url, options) => new Promise((resolve, reject) => {
        options.signal.addEventListener('abort', () => {
            const err = new Error('Aborted');
            err.name = 'AbortError';
            reject(err);
        });
        requests.push({url, signal: options.signal, resolve, reject});
    });
}

test('closing the model detail modal aborts in-flight requests without reopening or showing timeout errors', async () => {
    const requests = [];
    const {detailApp} = createDetailApp(abortableFetch(requests));

    const filesPending = detailApp.openModelDetail('org/slow-files', 'files');
    assert.equal(requests.length, 1);
    assert.equal(detailApp.hfModelDetailLoading, true);

    detailApp.closeModelDetail();
    assert.equal(requests[0].signal.aborted, true);
    await filesPending;
    assert.equal(detailApp.hfModelDetail, null);
    assert.equal(detailApp.hfModelDetailLoading, false);
    assert.equal(detailApp.hfError, '');

    const cardPending = detailApp.openModelDetail('org/slow-card', 'card');
    detailApp.closeModelDetail();
    assert.equal(requests[1].signal.aborted, true);
    await cardPending;
    assert.equal(detailApp.hfModelDetail, null);
    assert.equal(detailApp.hfError, '');

    let resolveJson;
    let enteredJson;
    const jsonStarted = new Promise(resolve => { enteredJson = resolve; });
    const {detailApp: lateJsonApp} = createDetailApp(async () => ({
        ok: true,
        json: () => new Promise(resolve => {
            resolveJson = resolve;
            enteredJson();
        }),
    }));
    const jsonPending = lateJsonApp.openModelDetail('org/late-json', 'files');
    await jsonStarted;
    lateJsonApp.closeModelDetail();
    resolveJson({repo_id: 'org/late-json', files: [shard]});
    await jsonPending;
    assert.equal(lateJsonApp.hfModelDetail, null);
    assert.deepEqual({...lateJsonApp.hfSelectedFiles}, {});
});

test('switching models across HF and ModelScope aborts superseded requests and clears opposite source state', async () => {
    const requests = [];
    const {detailApp} = createDetailApp(abortableFetch(requests));

    const firstHf = detailApp.openModelDetail('org/model-a', 'files');
    const secondHf = detailApp.openModelDetail('org/model-b', 'files');
    assert.equal(requests[0].signal.aborted, true);
    assert.equal(requests[1].signal.aborted, false);

    await firstHf;
    assert.equal(detailApp.hfModelDetailLoading, true);
    assert.equal(detailApp.hfModelDetail, null);
    assert.equal(detailApp.hfError, '');

    requests[1].resolve({
        ok: true,
        json: async () => ({repo_id: 'org/model-b', files: [shard]}),
    });
    await secondHf;
    assert.equal(detailApp.hfModelDetail?.repo_id, 'org/model-b');
    assert.deepEqual({...detailApp.hfSelectedFiles}, {'model.safetensors': true});

    const firstMs = detailApp.openMsModelDetail('ms/model-a');
    assert.equal(detailApp.hfModelDetail, null);
    assert.equal(detailApp.hfModelDetailLoading, false);
    assert.deepEqual({...detailApp.hfSelectedFiles}, {});
    assert.equal(detailApp.msModelDetailLoading, true);

    const secondMs = detailApp.openMsModelDetail('ms/model-b');
    assert.equal(requests[2].signal.aborted, true);
    await firstMs;
    assert.equal(detailApp.msError, '');

    requests[3].resolve({
        ok: true,
        json: async () => ({repo_id: 'ms/model-b', tags: []}),
    });
    await secondMs;
    assert.equal(detailApp.msModelDetail?.repo_id, 'ms/model-b');
    assert.equal(detailApp.msModelDetailLoading, false);

    const thirdMs = detailApp.openMsModelDetail('ms/model-c');
    detailApp.closeModelDetail();
    assert.equal(requests[4].signal.aborted, true);
    await thirdMs;
    assert.equal(detailApp.msModelDetail, null);
    assert.equal(detailApp.msModelDetailLoading, false);
    assert.equal(detailApp.msError, '');
});

test('request timeouts still surface HF and ModelScope timeout messages', async () => {
    const requests = [];
    const {detailApp, timers} = createDetailApp(abortableFetch(requests));

    const hfPending = detailApp.openModelDetail('org/stalled', 'card');
    const hfTimeout = [...timers.values()].find(t => t.ms === 15000);
    hfTimeout.fn();
    await hfPending;
    assert.equal(detailApp.hfError, 'js.error.hf_timeout');
    assert.equal(detailApp.hfModelDetailLoading, false);

    const msPending = detailApp.openMsModelDetail('ms/stalled');
    const msTimeout = [...timers.values()].find(t => t.ms === 20000);
    msTimeout.fn();
    await msPending;
    assert.equal(detailApp.msError, 'js.error.ms_timeout');
    assert.equal(detailApp.msModelDetailLoading, false);
});
