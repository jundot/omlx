// SPDX-License-Identifier: Apache-2.0
const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const WEB = path.join(__dirname, '..', 'omlx_web');
const SOURCE = fs.readFileSync(path.join(WEB, 'static/js/dashboard.js'), 'utf8');
const TEMPLATE = fs.readFileSync(path.join(WEB, 'templates/dashboard/_models.html'), 'utf8');
const [, BANNER, FORM] = TEMPLATE.match(
    /<!-- MS Unavailable Banner -->\s*<div x-show="([^"]+)"[\s\S]*?<template x-if="([^"]+)"/);

function loadApp(fetchImpl) {
    const app = vm.runInNewContext(SOURCE + '\n dashboard;', {
        localStorage: {getItem: () => null},
        window: {
            t: key => key,
            location: {href: 'http://localhost/admin', search: '', hash: ''},
            history: {replaceState: () => {}},
        },
        console, URL,
        fetch: fetchImpl,
    })();
    app.taskLoads = 0;
    app.loadMSTasks = async () => { app.taskLoads++; };
    return app;
}

const flush = () => new Promise(resolve => setImmediate(resolve));
const available = async () => ({ok: true, json: async () => ({available: true})});

test('a transient MS status failure keeps the form usable and is probed again', async () => {
    for (const transient of [
        async () => ({ok: false, status: 504}),
        async () => { throw new Error('server restarting'); },
    ]) {
        const responses = [transient, available];
        const app = loadApp(() => responses.shift()());

        app.setDownloaderSource('ms');
        await flush();
        assert.equal(vm.runInNewContext(BANNER, {msAvailable: app.msAvailable}), false);
        assert.equal(vm.runInNewContext(FORM, {msAvailable: app.msAvailable}), true);
        assert.equal(app.taskLoads, 1);

        app.setDownloaderSource('ms');
        await flush();
        assert.equal(app.msAvailable, true);
    }
});

test('opening Models after a page load follows running ModelScope downloads', async () => {
    const app = loadApp(available);
    let polling = false;
    Object.assign(app, {
        loadModels: async () => {},
        loadHFModels: async () => {},
        loadHFTasks: async () => {},
        loadOQTasks: async () => {},
        startManagerStatusRefresh: () => {},
        loadMSTasks: async () => { app.msTasks = [{status: 'downloading'}]; },
        startMSRefresh: () => { polling = true; },
    });
    await app.handleMainTabChange('models');
    assert.equal(polling, true);
});
