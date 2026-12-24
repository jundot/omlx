// SPDX-License-Identifier: Apache-2.0
const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const WEB = path.join(__dirname, '..', 'omlx_web');
const TEMPLATE = fs.readFileSync(path.join(WEB, 'templates/dashboard/_models.html'), 'utf8');

function loadApp(fetchImpl, search = '') {
    const context = {
        localStorage: {getItem: () => null},
        window: {
            t: k => k,
            location: {href: 'http://localhost/admin' + search, search, hash: ''},
            history: {replaceState: () => {}},
        },
        console,
        URL,
        URLSearchParams,
        AbortController,
        setTimeout,
        clearTimeout,
        fetch: fetchImpl,
    };
    vm.createContext(context);
    vm.runInContext(fs.readFileSync(path.join(WEB, 'static/js/dashboard.js'), 'utf8'), context);
    return context.dashboard();
}

const flush = () => new Promise(resolve => setImmediate(resolve));

test('a transient MS status probe failure does not pin the SDK-missing banner', async () => {
    for (const transient of [
        async () => ({ok: false, status: 504}),
        async () => { throw new Error('server restarting'); },
        async () => ({ok: true, json: async () => ({available: 'false'})}),
    ]) {
        const responses = [transient, async () => ({ok: true, json: async () => ({available: true})})];
        const app = loadApp(async url => url.includes('/api/ms/download')
            ? {ok: false, status: 503, json: async () => ({detail: 'ModelScope downloader not initialized'})}
            : responses.shift()());
        app.taskLoads = 0;
        app.loadMSTasks = async () => { app.taskLoads++; };

        await app.setDownloaderSource('ms');
        await flush();
        assert.notEqual(app.msAvailable, false, 'a transient probe failure must not claim the SDK is missing');
        assert.equal(app.taskLoads, 1, 'running MS tasks must still be loaded while the status is unconfirmed');

        // Meanwhile the download form stays usable and the 503 from /api/ms/download
        // remains the authoritative missing-SDK signal.
        app.msRepoId = 'org/model';
        await app.startMSDownload();
        assert.equal(app.msError, 'ModelScope downloader not initialized');

        await app.setDownloaderSource('ms');
        await flush();
        assert.equal(app.msAvailable, true);
        assert.equal(app.taskLoads, 2);
    }
    assert.ok(TEMPLATE.includes('x-show="msAvailable === false"'),
        'the SDK-missing banner must require an explicit unavailable status');
    assert.ok(TEMPLATE.includes('x-if="msAvailable !== false"'),
        'the download form must stay available while the status probe is unconfirmed');

    // A deep link to the ModelScope source also runs the probe.
    let probed = 0;
    const linked = loadApp(async () => {
        probed++;
        return {ok: true, json: async () => ({available: true})};
    }, '?tab=models&modelsTab=downloader&source=ms');
    linked.loadMSTasks = async () => {};
    linked.applyTabStateFromUrl();
    await flush();
    assert.equal(linked.downloaderSource, 'ms');
    assert.equal(probed, 1);
});

test('an explicit unavailable status is remembered without re-probing', async () => {
    let probes = 0;
    const app = loadApp(async () => {
        probes++;
        return {ok: true, json: async () => ({available: false})};
    });

    app.taskLoads = 0;
    app.loadMSTasks = async () => { app.taskLoads++; };
    await app.initMsDownloader();
    assert.equal(app.msAvailable, false);
    assert.equal(app.taskLoads, 0);
    await app.setDownloaderSource('ms');
    await flush();
    assert.equal(probes, 1);
});
