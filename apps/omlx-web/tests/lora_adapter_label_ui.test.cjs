// SPDX-License-Identifier: Apache-2.0
const {test} = require('node:test');
const fs = require('fs');
const vm = require('vm');
const assert = require('assert/strict');
const path = require('path');
const context = {localStorage: {getItem: () => null}, window: {t: k => k}, console};
vm.createContext(context);
vm.runInContext(fs.readFileSync(path.join(__dirname, '../omlx_web/static/js/dashboard.js'), 'utf8'), context);
(async () => {
    const app = context.dashboard();
    assert.equal(app.loraAdapterLabel({id: 'my-lora', path: '/m/my-lora', problem: 'targets MoE experts', rank: 0, size_formatted: '0 B'}),
        'my-lora · modal.model_settings.lora_adapter_unsupported');
    app.modelSettings = app.buildModelSettingsState({}, {lora_adapter: '/m/gone'});
    assert.equal(app.loraAdapterLabel({id: 'gone', path: '/m/gone', problem: 'the adapter folder was not found', rank: 0}),
        'gone');
})().catch(error => { console.error(error); process.exitCode = 1; });

function panel(settings, type = 'llm') {
    const app = context.dashboard();
    app.loadModels = async () => {};
    app.selectedModel = {id: 'base', model_type: type, settings};
    app.modelSettings = app.buildModelSettingsState(app.selectedModel, settings);
    app._modelSettingsBaseline = JSON.stringify(app.modelSettings);
    app.loraAdapters = [{path: '/first'}, {path: '/second'}];
    return app;
}

async function save(app) {
    let payload;
    context.fetch = async (_, options) => {
        payload = JSON.parse(options.body);
        return {ok: true, json: async () => ({})};
    };
    await app.saveModelSettings();
    assert.equal('lora_adapter' in payload, false);
    return payload.lora_adapters;
}

test('named edits survive the settings PUT without modifying the model list', async () => {
    const original = {lora_adapters: {tone: '/first'}};
    const app = panel(original);
    app.setLoraAdapterPath('tone', '/second');
    app.renameLoraAdapter('tone', 'voice');
    app.addLoraAdapter();
    assert.deepEqual(await save(app), {voice: '/second', adapter: '/first'});
    assert.deepEqual(original.lora_adapters, {tone: '/first'});
});

test('clearing a legacy default is explicit and adding a new name does not revive it', async () => {
    const app = panel({lora_adapter: '/first'});
    assert.equal(app.modelSettings.lora_adapters.default, '/first');
    app.deleteLoraAdapter('default');
    assert.deepEqual(await save(app), {});
    app.addLoraAdapter();
    assert.deepEqual(await save(app), {adapter: '/first'});
});

test('unchanged adapters survive an unrelated edit after discovery fails', async () => {
    const app = panel({lora_adapters: {tone: '/first'}});
    context.fetch = async () => ({ok: false, status: 503});
    await app.loadLoraAdapters('base');
    app.addLoraAdapter();
    app.loraAdapters = [{path: ''}, {path: ' '}];
    app.addLoraAdapter();
    app.modelSettings.temperature = 0.2;
    assert.equal(await save(app), undefined);
    assert.equal(app.loraAdapterOptions()[0].path, '/first');
    app.setLoraAdapterPath('tone', '');
    assert.deepEqual(await save(app), {});
});

test('the same adapter can have different saved paths without duplicate options', async () => {
    const absolute = '/models/tone';
    const app = panel({lora_adapters: {default: '~/tone', tone: absolute}});
    app.loraAdapters = [
        {id: 'tone', path: '~/tone', aliases: [absolute], problem: 'wrong model width'},
        {id: 'other', path: '/other'},
    ];

    for (const saved of ['~/tone', absolute]) {
        const options = app.loraAdapterOptions(saved);
        assert.equal(options.length, 2);
        assert.equal(options[0].path, saved);
        assert.equal(options[0].problem, 'wrong model width');
        assert.equal(app.loraAdapterProblemFor(saved), 'wrong model width');
    }

    app.modelSettings.temperature = 0.3;
    assert.equal(await save(app), undefined);
    app.setLoraAdapterPath('default', '/other');
    assert.deepEqual(await save(app), {default: '/other', tone: absolute});
});

test('invalid adapter settings are only cleared on explicit request', async () => {
    const app = panel({});
    context.fetch = async () => ({ok: true, json: async () => ({
        adapters: [], settings_error: 'Invalid LoRA settings',
    })});
    await app.loadLoraAdapters('base');
    assert.equal(app.loraSettingsError, 'Invalid LoRA settings');
    app.modelSettings.top_k = 17;
    assert.equal(await save(app), undefined);

    app.modelSettings.lora_adapters = null;
    assert.equal(await save(app), null);
    app.modelSettings.lora_adapters = {};
    assert.equal(await save(app), undefined);
    context.fetch = async () => ({ok: false, status: 503});
    await app.loadLoraAdapters('next');
    assert.equal(app.loraSettingsError, '');
});

test('late discovery for a previous model cannot replace the current choices', async () => {
    const app = panel({});
    let complete;
    context.fetch = () => new Promise(resolve => { complete = resolve; });
    const first = app.loadLoraAdapters('first');
    app._applySeq++;
    context.fetch = async () => ({ok: true, json: async () => ({adapters: [{path: '/second'}]})});
    await app.loadLoraAdapters('second');
    complete({ok: true, json: async () => ({adapters: [{path: '/first'}], settings_error: 'stale'})});
    await first;
    assert.equal(app.loraSettingsError, '');

    app.addLoraAdapter();
    assert.deepEqual(await save(app), {adapter: '/second'});
});

test('invalid and duplicate renames leave the input and saved bindings intact', async () => {
    const app = panel({lora_adapters: {tone: '/first', other: '/second'}});
    for (const name of ['', ' ', 'a b', 'a:b', 'a/b', 'a\\b', 'a#b', 'a?b',
        'other', 'Other', 'Default', 'DEFAULT', 'a\u0000b', 'a\u200bb',
        '__proto__', 'prototype', 'constructor']) {
        assert.equal(app.renameLoraAdapter('tone', name), 'tone');
    }
    assert.equal(await save(app), undefined);
    assert.equal(app.renameLoraAdapter('tone', 'Tone'), 'Tone');
    assert.deepEqual(await save(app), {Tone: '/first', other: '/second'});
    app.renameLoraAdapter('Tone', 'default');
    assert.deepEqual(await save(app), {default: '/first', other: '/second'});
});

test('new rows avoid existing names regardless of case', async () => {
    const app = panel({lora_adapters: {Adapter: '/second'}});
    app.addLoraAdapter();
    assert.deepEqual(await save(app), {Adapter: '/second', 'adapter-2': '/first'});
});

test('profile snapshots follow the edited default and exclude named routes', async () => {
    const app = panel({lora_adapter: '/first', lora_adapters: {default: '/first', tone: '/first'}});
    app.activeProfileName = 'profile';
    app.profiles = [{name: 'profile', settings: {lora_adapter: '/first'}}];
    app.profileFields.model_specific = ['lora_adapter'];
    app.setLoraAdapterPath('default', '/second');
    app.computeDrift();
    assert.equal(app.profilesDrift, true);
    assert.equal(app.formValuesForProfile().lora_adapter, '/second');
    assert.deepEqual(await save(app), {default: '/second', tone: '/first'});
    app.renameLoraAdapter('default', 'voice');
    assert.equal(app.formValuesForProfile().lora_adapter, undefined);
    assert.deepEqual(await save(app), {voice: '/second', tone: '/first'});
});

test('VLM accepts only the static default', async () => {
    const app = panel({}, 'vlm');
    app.addLoraAdapter();
    app.addLoraAdapter();
    app.renameLoraAdapter('default', 'tone');
    assert.deepEqual(await save(app), {default: '/first'});
});

test('Splash can save a default adapter but cannot add a named route', async () => {
    const app = panel({external_engine: 'splash'});
    app.addLoraAdapter();
    app.addLoraAdapter();
    app.renameLoraAdapter('default', 'tone');
    assert.deepEqual(await save(app), {default: '/first'});
});

test('unsupported engines cannot add adapters but stale rows can be removed', async () => {
    for (const options of [{distributed: true}, {engine_type: 'embedding'},
        {model_format: 'gguf'}, {external_engine: 'transformers'}]) {
        const app = panel({lora_adapters: {tone: '/first'}});
        Object.assign(app.selectedModel, options);
        Object.assign(app.modelSettings, options);
        app.addLoraAdapter();
        assert.equal(await save(app), undefined);
        app.deleteLoraAdapter('tone');
        assert.deepEqual(await save(app), {});
    }
});
