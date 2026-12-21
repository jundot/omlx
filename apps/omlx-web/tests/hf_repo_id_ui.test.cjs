// SPDX-License-Identifier: Apache-2.0
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const assert = require('node:assert/strict');

const root = path.join(__dirname, '..');
const source = fs.readFileSync(path.join(root, 'omlx_web/static/js/dashboard.js'), 'utf8');
const template = fs.readFileSync(path.join(root, 'omlx_web/templates/dashboard/_models.html'), 'utf8');
const calls = {
    fetch: async () => { throw Error('unexpected fetch'); },
};
const context = {
    localStorage: {getItem: () => null}, window: {t: key => key}, console, URL, URLSearchParams,
    alert: message => {throw Error(message)},
    AbortController,
    setTimeout: () => 0,
    clearTimeout: () => {},
    fetch: (url, options) => calls.fetch(url, options),
};
const app = vm.runInNewContext(source + '\n dashboard;', context)();
const openModelDetail = app.openModelDetail.bind(app);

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

// Download sends the comma-separated exclusion globs as trimmed patterns.
(async () => {
    assert.match(template, /x-model="hfIgnorePatterns"/);
    app.hfModelDetail = {repo_id: 'mlx-community/Llama-3-8B-4bit'};
    app.hfIgnorePatterns = ' *.gguf , original/**,, ';
    let request;
    calls.fetch = async (url, options) => {
        assert.equal(url, '/admin/api/hf/download');
        request = JSON.parse(options.body);
        return {ok: true};
    };
    app.closeModelDetail = () => {};
    app.loadHFTasks = async () => {};
    app.startHFRefresh = () => {};
    await app.submitHFDownload(null);
    assert.deepEqual(request, {
        repo_id: 'mlx-community/Llama-3-8B-4bit',
        files: null,
        ignore_patterns: ['*.gguf', 'original/**'],
    });

    // Exclude patterns are per download: opening a model detail clears the previous field.
    app.hfIgnorePatterns = '*.gguf';
    calls.fetch = async (url) => {
        assert.match(url, /^\/admin\/api\/hf\/model-info\?/);
        return {ok: true, json: async () => ({repo_id: 'next/model', files: []})};
    };
    await openModelDetail('next/model', 'files');
    assert.equal(app.hfIgnorePatterns, '');

    // A failed submit keeps the modal and the patterns the user typed for that model.
    app.hfModelDetail = {repo_id: 'next/model', files: []};
    app.hfIgnorePatterns = ' *.gguf ';
    calls.fetch = async () => ({ok: false, status: 500, json: async () => ({detail: 'failed'})});
    await app.submitHFDownload(null);
    assert.equal(app.hfIgnorePatterns, ' *.gguf ');
})().catch(error => { console.error(error); process.exitCode = 1; });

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
