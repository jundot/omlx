// SPDX-License-Identifier: Apache-2.0
const fs = require('fs');
const vm = require('vm');
const assert = require('assert/strict');
const path = require('path');
const packs = [
    {id: 'fits', name: 'No refusals', description: 'd', error: null},
    {id: 'other', name: 'Other model', description: '', error: 'made for the checkpoint 0'},
];
const context = {
    localStorage: {getItem: () => null},
    window: {t: k => k},
    console,
    fetch: async url => ({ok: url === '/admin/api/models/a%2Fb/steering-packs', json: async () => ({supported: true, folder: '/s', packs})}),
};
vm.createContext(context);
vm.runInContext(fs.readFileSync(path.join(__dirname, '../omlx_web/static/js/dashboard.js'), 'utf8'), context);
(async () => {
    const app = context.dashboard();
    await app.loadSteeringPacks('a/b');
    assert.equal(app.steeringPacks.supported, true);
    assert.deepEqual(app.steeringPackOptions().map(p => app.steeringPackLabel(p)),
        ['No refusals', 'Other model · modal.model_settings.steering_pack_unusable']);
    assert.deepEqual(packs.map(p => app.steeringPackDisabled(p)), [false, true]);
    assert.equal(app.selectedSteeringPack(), null);

    app.modelSettings.steering_pack = 'gone';
    assert.equal(app.steeringPackOptions().length, 3);
    assert.equal(app.selectedSteeringPack().error, 'modal.model_settings.steering_pack_missing');
    assert.equal(app.steeringPackDisabled(app.selectedSteeringPack()), false);

    app.profileFields = {universal: [], model_specific: ['steering_pack']};
    app.selectedModel = {id: 'a/b', config_model_type: 'deepseek_v41'};
    app.modelSettings = app.buildModelSettingsState(app.selectedModel, {});
    assert.equal(app.formValuesForProfile().steering_pack, null);
    app.modelSettings.steering_pack = '1214';
    assert.equal(app.formValuesForProfile().steering_pack, '1214');

    await app.loadSteeringPacks('unknown');
    assert.equal(app.steeringPacks.supported, false);
})().catch(error => { console.error(error); process.exitCode = 1; });
