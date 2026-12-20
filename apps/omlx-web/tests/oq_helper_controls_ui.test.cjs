// SPDX-License-Identifier: Apache-2.0
const fs = require('fs');
const vm = require('vm');
const assert = require('assert/strict');
const path = require('path');
const root = path.resolve(__dirname, '..');
const context = {
    localStorage: {getItem: () => null},
    window: {t: k => k},
    console,
};
vm.createContext(context);
vm.runInContext(fs.readFileSync(path.join(root, 'omlx_web/static/js/dashboard.js'), 'utf8'), context);

(async () => {
    const app = context.dashboard();
    app.loadOQTasks = async () => {};
    app.oqLoadSearchHelpers = async () => {};
    const task = {
        task_id: 'task 1',
        hadamard: true,
        status: 'quantizing',
        search_helper_status: [
            {node_id: 'gpu-a', name: 'gpu-a', state: 'active', last_error: '', gpus: 1},
            {node_id: 'gpu-b', name: 'gpu-b', state: 'disconnected', last_error: 'offline', gpus: 1},
        ],
    };
    app.oqSearchHelpers = [
        {node_id: 'gpu-a', name: 'gpu-a', available: false},
        {node_id: 'gpu-b', name: 'gpu-b', available: false},
        {node_id: 'gpu-c', name: 'gpu-c', available: true},
        {node_id: 'gpu-d', name: 'gpu-d', available: false},
    ];
    assert.deepEqual(Array.from(app.oqAddableSearchHelpers(task)).map(h => h.node_id), ['gpu-c']);

    const requests = [];
    context.fetch = async (url, init) => {
        requests.push({url, method: init?.method, body: init?.body});
        return {ok: true, json: async () => ({success: true})};
    };
    await app.oqSearchHelperAction(task.task_id, 'gpu-a', 'pause');
    await app.oqSearchHelperAction(task.task_id, 'gpu-b', 'reconnect');
    await app.addOQSearchHelper(task.task_id, 'gpu-c');
    assert.deepEqual(requests.map(r => [r.method, r.url]), [
        ['POST', '/admin/api/oq/tasks/task%201/helpers/gpu-a/pause'],
        ['POST', '/admin/api/oq/tasks/task%201/helpers/gpu-b/reconnect'],
        ['POST', '/admin/api/oq/tasks/task%201/helpers'],
    ]);
    assert.deepEqual(JSON.parse(requests[2].body), {node_id: 'gpu-c'});

    context.fetch = async () => ({ok: false, json: async () => ({detail: 'helper offline'})});
    await app.oqSearchHelperAction(task.task_id, 'gpu-a', 'pause');
    assert.equal(app.oqTaskHelperError, 'helper offline');

    const html = fs.readFileSync(path.join(root, 'omlx_web/templates/dashboard/_models.html'), 'utf8');
    for (const needle of [
        'task.search_helper_status',
        'oqSearchHelperAction(task.task_id',
        'addOQSearchHelper(task.task_id',
        "helper.state === 'active'",
        "helper.state === 'paused'",
        'helper_reconnect',
    ]) {
        assert.ok(html.includes(needle), `template missing ${needle}`);
    }
    const keys = [
        'models.oq.task_helpers',
        'models.oq.helper_pause',
        'models.oq.helper_resume',
        'models.oq.helper_reconnect',
        'models.oq.helper_action_failed',
        'models.oq.helper_state_active',
        'models.oq.helper_state_paused',
        'models.oq.helper_state_connecting',
        'models.oq.helper_state_disconnected',
        'models.oq.helper_state_pending',
    ];
    for (const locale of fs.readdirSync(path.join(root, 'omlx_web/i18n'))) {
        if (!locale.endsWith('.json')) continue;
        const catalog = JSON.parse(fs.readFileSync(path.join(root, 'omlx_web/i18n', locale), 'utf8'));
        for (const key of keys) assert.ok(catalog[key], `${locale} missing ${key}`);
    }
    console.log('PASS: oQh task helper controls send add/pause/resume/reconnect requests and render state');
})().catch(error => {console.error(error); process.exitCode = 1});
