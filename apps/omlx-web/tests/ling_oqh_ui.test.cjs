// SPDX-License-Identifier: Apache-2.0
const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const root = path.resolve(__dirname, '..');
const html = fs.readFileSync(path.join(root, 'omlx_web/templates/dashboard/_models.html'), 'utf8');
const effect = html.match(/x-effect="([^"\n]*oqApplyModelPolicy[^"\n]*)"/)[1];
const precisionEffect = html.match(/x-model="oqPrecision" x-effect="([^"\n]+)"/)[1];
function setup() {
    const context = vm.createContext({localStorage: {getItem: () => null}, window: {t: k => k}, console});
    vm.runInContext(fs.readFileSync(path.join(root, 'omlx_web/static/js/dashboard.js'), 'utf8'), context);
    const app = context.dashboard();
    app.oqRefreshEstimate = () => {};
    app.oqModels = [
        {path:'ling', model_type:'bailing_moe_v3_vl', oqh_supported:true, oqh_max_level:8},
        {path:'unsupported', model_type:'bailing_moe_v3_vl', oqh_supported:false},
        {path:'qwen', model_type:'qwen3', oqh_supported:true},
        {path:'limited', model_type:'qwen3', oqh_supported:true, oqh_max_level:4},
    ];
    const apply = () => {
        vm.runInNewContext(`with (app) { ${effect} }`, {app});
        vm.runInNewContext(`with (app) { ${precisionEffect} }`, {app});
    };
    return {app, apply, context};
}
const levels = app => Array.from(app.oqAvailableLevels());
test('Ling oQh offers exactly the supported levels and fixes stale rates', () => {
    const {app, apply} = setup();
    app.oqSelectedModelPath = 'ling';
    for (const rate of [2.7, 8]) {
        app.oqPrecision = 'oqe'; app.oqLevel = rate; apply();
        assert.equal(app.oqSelectedModelSupportsOqh(), true);
        app.oqPrecision = 'oqh'; apply();
        assert.equal(app.oqPrecision, 'oqh');
        assert.deepEqual(levels(app), [2, 2.5, 3, 3.5, 4, 5, 6]);
        assert.equal(app.oqLevel, 4);
    }
    for (const rate of [2, 2.5, 3, 3.5, 4, 5, 6]) {
        app.oqPrecision = 'oqh'; app.oqLevel = rate; apply();
        assert.equal(app.oqLevel, rate);
        assert.equal(app.oqPrecision, 'oqh');
    }
});
test('other modes and families retain levels and model eligibility', () => {
    const {app, apply} = setup();
    const full = [2, 2.5, 2.7, 3, 3.5, 4, 5, 6, 8];
    app.oqSelectedModelPath = 'ling';
    for (const precision of ['oq', 'oqe']) {
        app.oqPrecision = precision; app.oqLevel = 2.7; apply();
        assert.deepEqual(levels(app), full); assert.equal(app.oqLevel, 2.7);
    }
    app.oqSelectedModelPath = 'qwen'; app.oqPrecision = 'oqh'; app.oqLevel = 8; apply();
    assert.deepEqual(levels(app), full); assert.equal(app.oqLevel, 8);
    app.oqSelectedModelPath = 'unsupported'; apply();
    assert.equal(app.oqPrecision, 'oqe');
    app.oqSelectedModelPath = 'limited'; app.oqLevel = 4;
    assert.equal(app.oqSelectedModelSupportsOqh(), false);
});

test('Alpine effects normalize a Ling rate before estimate and start requests', async () => {
    let timer;
    const requests = [];
    const context = vm.createContext({
        window: {t: k => k, Element: class {}}, document: {createElement: () => ({})},
        MutationObserver: class {}, queueMicrotask: () => {},
        localStorage: {getItem: () => null}, URLSearchParams, console,
        setTimeout: fn => { timer = fn; return 1; }, clearTimeout: () => { timer = null; },
        fetch: async (url, init) => {
            requests.push({url, init});
            return {ok: false, json: async () => ({detail:'stop'})};
        },
    });
    const js = path.join(root, 'omlx_web/static/js');
    vm.runInContext(fs.readFileSync(path.join(js, 'alpine.min.js'), 'utf8'), context);
    context.queueMicrotask = queueMicrotask;
    vm.runInContext(fs.readFileSync(path.join(js, 'dashboard.js'), 'utf8'), context);
    const app = context.window.Alpine.reactive(context.dashboard());
    app.oqModels = [{path:'ling', model_type:'bailing_moe_v3_vl', oqh_supported:true, oqh_max_level:8}];
    app.oqSelectedModelPath = 'ling'; app.oqPrecision = 'oqe'; app.oqLevel = 8;
    for (const expression of [effect, precisionEffect]) {
        const run = vm.runInNewContext(`(app) => { with (app) { ${expression} } }`);
        context.window.Alpine.effect(() => run(app));
    }
    await new Promise(setImmediate);
    assert.equal(app.oqSelectedModelSupportsOqh(), true);
    app.oqPrecision = 'oqh';
    await new Promise(setImmediate);
    assert.equal(app.oqPrecision, 'oqh');
    assert.equal(app.oqLevel, 4);
    assert.equal(typeof timer, 'function');
    await timer();
    const query = new URLSearchParams(requests.at(-1).url.split('?')[1]);
    assert.equal(query.get('oq_level'), '4');
    await app.startOQQuantization();
    const req = requests.at(-1);
    assert.equal(req.url, '/admin/api/oq/start');
    const payload = JSON.parse(req.init.body);
    assert.equal(payload.oq_level, 4);
    assert.equal(payload.hadamard, true);
});
