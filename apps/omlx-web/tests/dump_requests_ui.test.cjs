// SPDX-License-Identifier: Apache-2.0
const fs = require('fs');
const vm = require('vm');
const assert = require('assert/strict');
const path = require('path');
const root = path.resolve(__dirname, '..');
const context = {localStorage: {getItem: () => null}, window: {t: k => k}, console, URLSearchParams,
    alert: message => {throw Error(message)}};
vm.createContext(context);
vm.runInContext(fs.readFileSync(path.join(root, 'omlx_web/static/js/dashboard.js'), 'utf8'), context);
(async () => {
    const app = context.dashboard();
    app.loadModels = async () => {};
    app.selectedModel = {id: 'm1', config_model_type: 'llm'};
    let payload;
    context.fetch = async (_, init) => {
        payload = JSON.parse(init.body);
        return {ok: true, json: async () => ({})};
    };
    app.modelSettings = app.buildModelSettingsState(app.selectedModel, {dump_requests: true});
    assert.equal(app.modelSettings.dump_requests, true);
    await app.saveModelSettings();
    assert.equal(payload.dump_requests, true);
    app.modelSettings = app.buildModelSettingsState(app.selectedModel, payload);
    assert.equal(app.modelSettings.dump_requests, true);

    app.modelSettings = app.buildModelSettingsState(app.selectedModel, {dump_requests: false});
    await app.saveModelSettings();
    assert.equal(payload.dump_requests, false);

    // Load Defaults resets the switch together with its Advanced-section
    // neighbours, so a saved-on switch does not survive a defaults round-trip.
    context.fetch = async () => ({ok: true, json: async () => ({})});
    app.modelSettings = app.buildModelSettingsState(app.selectedModel, {dump_requests: true});
    await app.loadGenerationDefaults();
    assert.equal(app.modelSettings.dump_requests, false);

    // history_reasoning: a server null shows as "keep", the select's value is
    // what gets saved, and Load Defaults puts the select back to "keep".
    const reasoning = 'history_reasoning';
    app.modelSettings = app.buildModelSettingsState(app.selectedModel, {[reasoning]: null});
    assert.equal(app.modelSettings[reasoning], 'keep');
    const modal = fs.readFileSync(path.join(root, 'omlx_web/templates/dashboard/_modal_model_settings.html'), 'utf8');
    const options = modal.split('<!-- History Reasoning:')[1].split('<!-- GPU Power Limit -->')[0]
        .match(/<option value="(\w+)">/g);
    assert.equal(options.join(' '), '<option value="keep"> <option value="drop"> <option value="trim">');
    context.fetch = async (_, init) => {
        payload = JSON.parse(init.body);
        return {ok: true, json: async () => ({})};
    };
    for (const value of ['drop', 'trim', 'keep']) {
        app.modelSettings[reasoning] = value;
        await app.saveModelSettings();
        assert.equal(payload[reasoning], value);
    }
    context.fetch = async () => ({ok: true, json: async () => ({})});
    await app.loadGenerationDefaults();
    assert.equal(app.modelSettings[reasoning], 'keep');
})().catch(error => {console.error(error); process.exit(1);});
