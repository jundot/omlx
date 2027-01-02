// SPDX-License-Identifier: Apache-2.0
// Run with: node --test apps/omlx-web/tests/hf_search_ui.test.cjs
const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const source = fs.readFileSync(
    path.join(__dirname, '..', 'omlx_web/static/js/dashboard.js'),
    'utf8'
);

function createApp(fetchImpl) {
    const store = new Map();
    const context = vm.createContext({
        fetch: fetchImpl,
        AbortController,
        URLSearchParams,
        setTimeout,
        clearTimeout,
        console,
        localStorage: {
            getItem: (k) => (store.has(k) ? store.get(k) : null),
            setItem: (k, v) => store.set(k, String(v)),
        },
        window: { t: (key) => key, location: { href: '' } },
    });
    vm.runInContext(source, context);
    return context.dashboard();
}

test('slower previous HF search is aborted and cannot overwrite newer results', async () => {
    const requests = [];
    const app = createApp((url, options) => new Promise((resolve, reject) => {
        requests.push({ url, signal: options.signal, resolve, reject });
    }));

    app.hfSearchQuery = 'nemo';
    const first = app.searchHFModels();
    assert.equal(requests.length, 1);
    assert.equal(requests[0].signal.aborted, false);

    app.hfSearchQuery = 'tron';
    const second = app.searchHFModels();
    assert.equal(requests.length, 2);
    assert.equal(requests[0].signal.aborted, true);
    assert.equal(app.hfSearchLoading, true);

    // Even if the older request resolves after the newer one finishes, it must be ignored.
    requests[1].resolve({
        ok: true,
        json: async () => ({
            models: [{ repo_id: 'Caliane/Nero-Tron-30B', name: 'Caliane/Nero-Tron-30B', downloads: 10 }],
            hf_token_invalid: false,
        }),
    });
    await second;
    assert.deepEqual(
        Array.from(app.hfSearchResults, (m) => m.repo_id),
        ['Caliane/Nero-Tron-30B']
    );
    assert.equal(app.hfSearchLoading, false);

    requests[0].resolve({
        ok: true,
        json: async () => ({
            models: [{ repo_id: 'mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp', name: 'mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp', downloads: 5000 }],
            hf_token_invalid: false,
        }),
    });
    await first;

    assert.deepEqual(
        Array.from(app.hfSearchResults, (m) => m.repo_id),
        ['Caliane/Nero-Tron-30B']
    );
    assert.equal(app.hfError, '');
    assert.equal(app.hfSearchHistory[0], 'tron');
    assert.equal(app.hfSearchLoading, false);
});

test('aborted older HF search does not clear loading state or show timeout error', async () => {
    const requests = [];
    const app = createApp((url, options) => new Promise((resolve, reject) => {
        const entry = { url, signal: options.signal, resolve, reject };
        options.signal.addEventListener('abort', () => {
            const err = new Error('Aborted');
            err.name = 'AbortError';
            reject(err);
        });
        requests.push(entry);
    }));

    app.hfSearchQuery = 'nemo';
    const first = app.searchHFModels();

    app.hfSearchQuery = 'tron';
    const second = app.searchHFModels();
    assert.equal(requests[0].signal.aborted, true);

    await first;
    assert.equal(app.hfSearchLoading, true);
    assert.equal(app.hfError, '');

    requests[1].resolve({
        ok: true,
        json: async () => ({
            models: [{ repo_id: 'Caliane/Nero-Tron-30B', name: 'Caliane/Nero-Tron-30B', downloads: 10 }],
            hf_token_invalid: false,
        }),
    });
    await second;
    assert.equal(app.hfSearchLoading, false);
    assert.equal(app.hfError, '');
    assert.deepEqual(
        Array.from(app.hfSearchResults, (m) => m.repo_id),
        ['Caliane/Nero-Tron-30B']
    );
});

test('backend ordering for trending, created, and updated search sorts is preserved', async () => {
    const backendModels = [
        { repo_id: 'org/newest-low-dl', name: 'org/newest-low-dl', downloads: 50 },
        { repo_id: 'org/older-high-dl', name: 'org/older-high-dl', downloads: 90000 },
    ];

    for (const sort of ['trending', 'created', 'updated']) {
        const app = createApp(async () => ({
            ok: true,
            json: async () => ({ models: backendModels, hf_token_invalid: false }),
        }));
        app.hfSearchQuery = 'qwen';
        app.hfSearchSort = sort;
        await app.searchHFModels();

        assert.deepEqual(
            Array.from(app.getPagedModels('search'), (m) => m.repo_id),
            ['org/newest-low-dl', 'org/older-high-dl'],
            `sort=${sort} should keep backend rank order`
        );
    }
});
