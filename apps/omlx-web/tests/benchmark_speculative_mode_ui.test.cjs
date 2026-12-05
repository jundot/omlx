// SPDX-License-Identifier: Apache-2.0
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const source = fs.readFileSync(path.join(__dirname, '../omlx_web/static/js/dashboard.js'), 'utf8');

test('the throughput request uses the selected local drafter mode', async () => {
    const requests = [];
    const state = vm.runInNewContext(source + '\ndashboard;', {
        window: {t: key => key},
        localStorage: {getItem: () => null},
        fetch: async (url, init) => {
            assert.equal(url, '/admin/api/bench/start');
            requests.push(JSON.parse(init.body));
            return {ok: true, json: async () => ({bench_id: 'test'})};
        },
        console,
    })();
    state.models = [{
        id: 'inkling',
        config_model_type: 'inkling2_loop',
        mtp_compatible: true,
        dflash_compatible: true,
        settings: {dflash_draft_model: 'draft'},
    }];
    state.benchDeviceInfo = {};
    state.benchModelId = 'inkling';
    state.benchForceLmEngine = true;
    state.connectBenchSSE = () => {};
    assert.deepEqual(Array.from(state.benchSpeculativeModes()), ['current', 'none', 'dspark', 'dflash2']);
    for (const mode of ['current', 'none', 'dspark', 'dflash2']) {
        state.benchRunning = false;
        state.benchSpeculativeMode = mode;
        await state.startBenchmark();
    }
    assert.deepEqual(
        requests.map(({speculative_mode, force_lm_engine}) => [speculative_mode, force_lm_engine]),
        [['current', true], ['none', true], ['dspark', false], ['dflash2', false]],
    );
    state._restoreBenchRunSource({model_id: 'inkling', speculative_mode: 'dspark'});
    assert.equal(state.benchSpeculativeMode, 'dspark');
    state.models[0].settings.dflash_draft_model = null;
    assert.deepEqual(Array.from(state.benchSpeculativeModes()), ['current', 'none', 'dspark']);
});
