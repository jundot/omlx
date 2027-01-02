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

function createDetailApp() {
    const requests = [];
    const ctx = vm.createContext({
        fetch: (url, {signal} = {}) => new Promise((resolve, reject) => {
            signal?.addEventListener('abort', () => reject(signal.reason));
            requests.push({url, signal, resolve});
        }),
        AbortController, URLSearchParams, URL,
        setTimeout: () => 0, clearTimeout() {}, setInterval: () => 0, clearInterval() {},
        console: {error() {}},
        localStorage: {getItem: () => null},
        window: {t: key => key, location: {}},
    });
    vm.runInContext(source, ctx);
    return {detailApp: ctx.dashboard(), requests};
}

const respond = body => ({ok: true, json: async () => body});

test('closing the detail modal drops the request it was waiting for', async () => {
    const {detailApp, requests} = createDetailApp();
    for (const open of [
        () => detailApp.openModelDetail('org/a', 'files'),
        () => detailApp.openModelDetail('org/a', 'card'),
        () => detailApp.openMsModelDetail('org/a'),
    ]) {
        const pending = open();
        detailApp.closeModelDetail();
        assert.equal(requests.at(-1).signal.aborted, true);
        await pending;
        assert.equal(detailApp.hfModelDetail, null);
        assert.equal(detailApp.hfError, '');
        assert.equal(detailApp.msError, '');
    }

    const pending = detailApp.openModelDetail('org/a', 'files');
    let finishBody;
    const bodyStarted = new Promise(started => {
        requests.at(-1).resolve({ok: true, json: () => new Promise(resolve => {
            finishBody = resolve;
            started();
        })});
    });
    await bodyStarted;
    detailApp.closeModelDetail();
    finishBody({repo_id: 'org/a', files: []});
    await pending;
    assert.equal(detailApp.hfModelDetail, null);
});

test('opening another model replaces the pending one across HF and ModelScope', async () => {
    const {detailApp, requests} = createDetailApp();
    const first = detailApp.openMsModelDetail('org/a');
    const second = detailApp.openModelDetail('org/b', 'files');
    assert.equal(requests[0].signal.aborted, true);
    await first;
    assert.equal(detailApp.msModelDetailLoading, false);
    assert.equal(detailApp.msError, '');
    assert.equal(detailApp.hfModelDetailLoading, true);
    requests[1].resolve(respond({repo_id: 'org/b', files: [shard]}));
    await second;
    assert.equal(detailApp.hfSelectedNames().join(), 'model.safetensors');

    const third = detailApp.openMsModelDetail('org/c');
    assert.equal(detailApp.hfModelDetail, null);
    requests[2].resolve(respond({repo_id: 'org/c'}));
    await third;
    assert.equal(detailApp.msModelDetail.repo_id, 'org/c');
});

test('a finished download request leaves another model\'s modal open', async () => {
    const {detailApp, requests} = createDetailApp();
    detailApp.hfModelDetail = {repo_id: 'org/a', files: []};
    detailApp.loadHFTasks = async () => {};
    const download = detailApp.submitHFDownload(null);
    detailApp.closeModelDetail();
    const second = detailApp.openModelDetail('org/b', 'files');
    requests[0].resolve(respond({}));
    await download;
    requests[1].resolve(respond({repo_id: 'org/b', files: []}));
    await second;
    assert.equal(detailApp.hfModelDetail?.repo_id, 'org/b');
});

test('HF size sorting keeps unknown-size models last in both directions', () => {
    const searchApp = vm.runInNewContext(source + '\n dashboard;', {
        localStorage: {getItem: () => null}, window: {t: key => key}, console, URL,
    })();
    searchApp.hfSearchResults = [
        {repo_id: 'org/unknown-a', name: 'unknown-a', size: 0},
        {repo_id: 'org/large', name: 'large', size: 20},
        {repo_id: 'org/small', name: 'small', size: 2},
        {repo_id: 'org/unknown-b', name: 'unknown-b', size: 0},
    ];
    searchApp.hfPageSize = 100;

    for (const [sort, expected] of [
        ['smallest', ['org/small', 'org/large', 'org/unknown-a', 'org/unknown-b']],
        ['largest', ['org/large', 'org/small', 'org/unknown-a', 'org/unknown-b']],
    ]) {
        searchApp.hfSearchSort = sort;
        searchApp.syncTableSortToDropdown();
        const actual = Array.from(
            searchApp.getPagedModels('search'), model => model.repo_id);
        assert.deepEqual(actual, expected, sort);
    }
});
