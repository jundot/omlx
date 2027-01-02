// SPDX-License-Identifier: Apache-2.0
const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const SOURCE = fs.readFileSync(
    path.join(__dirname, '..', 'omlx_web', 'static/js/dashboard.js'), 'utf8');

const flush = () => new Promise(resolve => setImmediate(resolve));

test('stats refresh waits for the previous request before sending another', async () => {
    let tick;
    const pending = [];
    const app = vm.runInNewContext(SOURCE + '\n dashboard;', {
        localStorage: {getItem: () => null},
        window: {t: key => key},
        console, URL, URLSearchParams,
        setInterval: callback => { tick = callback; return 1; },
        clearInterval: () => {},
        fetch: () => new Promise(resolve => pending.push(resolve)),
    })();
    app.startStatsRefresh();
    pending.shift()({ok: false, status: 503});
    await flush();
    pending.shift()?.({ok: false, status: 503});
    await flush();

    tick();
    tick();
    tick();
    assert.equal(pending.length, 1);

    pending.shift()({ok: false, status: 503});
    await flush();
    tick();
    assert.equal(pending.length, 1);
});
