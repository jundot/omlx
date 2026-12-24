// SPDX-License-Identifier: Apache-2.0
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

// A bundle selects whole variants, initially only the installed variant's updates.
const small = file('small/model.safetensors', 'weights', {outdated: true});
const largeConfig = file('large/config.json', 'other');
const large = file('large/model.safetensors', 'weights');
app.hfModelDetail = {
    repo_id: 'o/bundle', files: [small, largeConfig, large],
    checkpoints: [
        {name: 'small', files: [small.name]},
        {name: 'large', files: [largeConfig.name, large.name]},
    ],
    update_files: [small.name],
};
app.resetHfSelection();
assert.equal(app.hfSelectedNames().join(), small.name);
assert.equal(app.hfUpdateNames().join(), small.name);
assert.equal(app.hfSkipsRequired(), false);
app.toggleHfCheckpoint(app.hfModelDetail.checkpoints[1], true);
assert.equal(app.hfSelectedNames().join(), [small.name, largeConfig.name, large.name].join());
app.toggleHfCheckpoint(app.hfModelDetail.checkpoints[0], false);
assert.equal(app.hfUpdateNames().length, 0);
assert.equal(app.hfSelectedNames().join(), [largeConfig.name, large.name].join());
