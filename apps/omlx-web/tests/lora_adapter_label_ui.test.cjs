// SPDX-License-Identifier: Apache-2.0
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
    app.modelSettings.lora_adapter = '/m/gone';
    assert.equal(app.loraAdapterLabel({id: 'gone', path: '/m/gone', problem: 'the adapter folder was not found', rank: 0}),
        'gone');
    app.profileFields = {universal: [], model_specific: ['lora_adapter']};
    app.selectedModel = {id: 'm', config_model_type: 'qwen3_5'};
    app.modelSettings = app.buildModelSettingsState(app.selectedModel, {});
    assert.equal(app.formValuesForProfile().lora_adapter, null);
    app.modelSettings.lora_adapter = '/m/live';
    assert.equal(app.formValuesForProfile().lora_adapter, '/m/live');
})().catch(error => { console.error(error); process.exitCode = 1; });
