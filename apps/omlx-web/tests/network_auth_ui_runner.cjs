const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const {test} = require('node:test');
const source = fs.readFileSync(
    path.join(__dirname, '../omlx_web/static/js/dashboard.js'), 'utf8'
);
function fixture(defaults, defaultsOK = true) {
    const requests = [];
    const win = {t: key => key, location: {reload() {}}, confirm: () => true};
    const create = vm.runInNewContext(source + '\n dashboard;', {
        URL, console,
        localStorage: {getItem: () => null},
        THEME_STORAGE_KEY: 'theme', ENHANCED_READABILITY_KEY: 'readability',
        window: win, navigator: {language: 'en'}, document: {},
        setTimeout: () => {},
        fetch: async (url, options) => {
            if (url.endsWith('/defaults')) {
                return {ok: defaultsOK, json: async () => defaults};
            }
            requests.push(JSON.parse(options.body));
            return {ok: true, json: async () => ({success: true})};
        },
    });
    const state = create();
    state.globalSettings.model.model_dirs = ['/tmp/models'];
    state.loadStats = async () => {};
    state.loadModels = async () => {};
    return {state, requests, win};
}

test('loopback classification matches the backend fixtures', () => {
    const {state} = fixture();
    const cases = JSON.parse(fs.readFileSync(0, 'utf8'));
    for (const [host, expected] of cases) {
        assert.equal(state.isLoopbackBindHost(host), expected, host);
    }
});

test('stored key survives an empty input on a network bind', async () => {
    const {state, requests} = fixture();
    Object.assign(state.globalSettings.auth, {api_key_set: true, api_key: ''});
    state.globalSettings.server.host = '0.0.0.0';
    await state.saveGlobalSettings();
    assert.equal(state.saveSuccess, true);
    assert.equal(requests.length, 1);
    assert.equal(Object.hasOwn(requests[0], 'api_key'), false);
    assert.equal(requests[0].skip_api_key_verification, false);
});

test('network bind without any key is blocked before sending', async () => {
    const {state, requests} = fixture();
    state.globalSettings.server.host = '0.0.0.0';
    await state.saveGlobalSettings();
    assert.equal(state.saveError, 'js.error.api_key_required_network');
    assert.equal(requests.length, 0);
});

test('new key and network host can be saved together', async () => {
    const {state, requests} = fixture();
    state.globalSettings.server.host = '0.0.0.0';
    state.globalSettings.auth.api_key = 'test-key';
    state.globalSettings.auth.skip_api_key_verification = true;
    await state.saveGlobalSettings();
    assert.equal(state.saveSuccess, true);
    assert.equal(requests[0].api_key, 'test-key');
    assert.equal(requests[0].skip_api_key_verification, false);
});

test('expanded and mapped IPv6 loopback preserve local no-auth mode', async () => {
    for (const host of ['0:0:0:0:0:0:0:1', '::ffff:127.0.0.1']) {
        const {state, requests} = fixture();
        state.globalSettings.server.host = host;
        state.globalSettings.auth.skip_api_key_verification = true;
        await state.saveGlobalSettings();
        assert.equal(state.saveSuccess, true, host);
        assert.equal(requests[0].skip_api_key_verification, true);
    }
});

test('keyless inference turns on only after the warning is accepted', async () => {
    const {state, requests, win} = fixture();
    const prompts = [];
    for (const accepted of [false, true]) {
        win.confirm = message => { prompts.push(message); return accepted; };
        state.toggleUnauthenticatedInference();
        assert.equal(state.globalSettings.auth.allow_unauthenticated_inference, accepted);
    }
    assert.deepEqual(prompts, Array(2).fill('settings.auth.keyless_inference_confirm'));
    state.globalSettings.server.host = '0.0.0.0';
    state.globalSettings.auth.api_key = 'test-key';
    await state.saveGlobalSettings();
    assert.equal(requests[0].allow_unauthenticated_inference, true);
    assert.equal(requests[0].skip_api_key_verification, false);
    state.toggleUnauthenticatedInference();
    assert.equal(prompts.length, 2);
    assert.equal(state.globalSettings.auth.allow_unauthenticated_inference, false);
});

test('reset stages defaults and preserves paths and credentials until Save', async () => {
    const defaults = JSON.parse(JSON.stringify(fixture().state.globalSettings));
    defaults.ui = {language: 'en'};
    defaults.memory.prefill_memory_guard = true;
    defaults.cache.ssd_cache_max_size = 'auto';
    const {state, requests} = fixture(defaults);
    const s = state.globalSettings;
    s.server.port = 9000;
    s.memory.prefill_memory_guard = false;
    s.sampling.temperature = 0.2;
    s.cache.ssd_cache_dir = '/custom/cache';
    s.cache.hot_cache_max_size = '8GB';
    s.network.ca_bundle = '/custom/ca.pem';
    s.network.http_proxy = 'http://localhost:9999';
    s.mcp.config_path = '/custom/mcp.json';
    s.auth.api_key = 'keep-this-key';
    s.auth.sub_keys = [{key: 'keep-sub-key'}];
    s.server.distributed_inference_active = true;
    s.ui.language = 'ko';
    await state.resetGlobalSettingsDefaults();
    assert.equal(requests.length, 0);
    assert.equal(state.showGlobalResetNotice, true);
    assert.equal(state.globalDefaultsPending, true);
    assert.equal(s.server.port, defaults.server.port);
    assert.equal(s.memory.prefill_memory_guard, true);
    assert.equal(s.sampling.temperature, defaults.sampling.temperature);
    assert.equal(s.cache.ssd_cache_max_size, 'auto');
    assert.equal(s.cache.hot_cache_max_size, '0');
    assert.equal(s.cache.ssd_cache_dir, '/custom/cache');
    assert.deepEqual(Array.from(s.model.model_dirs), ['/tmp/models']);
    assert.equal(s.network.ca_bundle, '/custom/ca.pem');
    assert.equal(s.network.http_proxy, '');
    assert.equal(s.mcp.config_path, '/custom/mcp.json');
    assert.equal(s.auth.api_key, 'keep-this-key');
    assert.equal(s.auth.sub_keys[0].key, 'keep-sub-key');
    assert.equal(s.server.distributed_inference_active, true);
    assert.equal(s.ui.language, 'en');
    state.confirmGlobalSettingsReset();
    assert.equal(state.globalResetSnapshot, null);
    await state.saveGlobalSettings();
    assert.equal(requests.length, 1);
    assert.equal(requests[0].port, defaults.server.port);
    assert.equal(requests[0].ssd_cache_max_size, 'auto');
    assert.equal(requests[0].api_key, 'keep-this-key');
    assert.equal(requests[0].ui_language, 'en');
    assert.equal(state.globalDefaultsPending, false);
});

test('failed defaults request leaves drafts untouched without a success modal', async () => {
    const {state, requests} = fixture(null, false);
    state.globalSettings.server.port = 9123;
    const before = JSON.stringify(state.globalSettings);
    await state.resetGlobalSettingsDefaults();
    assert.equal(JSON.stringify(state.globalSettings), before);
    assert.equal(state.showGlobalResetNotice, false);
    assert.equal(state.resettingGlobalSettings, false);
    assert.equal(state.saveError, 'settings.global.reset_failed');
    assert.equal(requests.length, 0);
});


test('Cancel restores unsaved edits, controls, and the previous pending state', async () => {
    const defaults = JSON.parse(JSON.stringify(fixture().state.globalSettings));
    const {state, requests} = fixture(defaults);
    for (const pending of [false, true]) {
        state.globalSettings.server.port = 9456;
        state.globalSettings.sampling.temperature = 0.23;
        state.globalSettings.ui.language = 'ko';
        state.globalSettings.idle_timeout.idle_timeout_seconds = 900;
        state.idleTimeoutValue = '900';
        state.cachePercent = 27;
        state.hotCachePercent = 12;
        state.globalDefaultsPending = pending;
        const before = JSON.stringify(state.globalSettings);
        await state.resetGlobalSettingsDefaults();
        assert.equal(state.globalSettings.sampling.temperature, 1);
        state.cancelGlobalSettingsReset();
        assert.equal(JSON.stringify(state.globalSettings), before);
        assert.equal(state.globalDefaultsPending, pending);
        assert.equal(state.idleTimeoutValue, '900');
        assert.equal(state.cachePercent, 27);
        assert.equal(state.hotCachePercent, 12);
        assert.equal(state.showGlobalResetNotice, false);
        assert.equal(state.globalResetSnapshot, null);
    }
    assert.equal(requests.length, 0);
});

test('the memory bar labels binary sizes with GiB and MiB', () => {
    const {state, win} = fixture();
    win.t = () => '{current} / {soft} / {hard}';
    state.stats.active_models = {memory_pressure: {
        enabled: true,
        current_bytes: 512 * 1024 ** 2,
        soft_bytes: 1.5 * 1024 ** 3,
        hard_bytes: 2 * 1024 ** 3,
    }};
    assert.equal(state.activeModelsPressureLabel(), '512 MiB / 1.5 GiB / 2.0 GiB');
});

test('the download queue formats bytes per second across units', () => {
    const {state} = fixture();
    // A stopped transfer reads an explicit 0 B/s (hiding the readout made an
    // interrupted row look like a UI bug); a live one scales.
    assert.equal(state.formatSpeed({speed_bps: 0}), '0 B/s');
    assert.equal(state.formatSpeed({speed_bps: 512}), '512 B/s');
    assert.equal(state.formatSpeed({speed_bps: 1024}), '1.0 KiB/s');
    assert.equal(state.formatSpeed({speed_bps: 45298483.2}), '43.2 MiB/s');
    assert.equal(state.formatSpeed({speed_bps: 3.5 * 1024 ** 3}), '3.5 GiB/s');
});

test('the rate reaches the progress line and both queue templates', () => {
    const {state} = fixture();
    const line = String(state.formatProgress({
        progress: 45.5,
        downloaded_size: 536870912,
        total_size: 1073741824,
        speed_bps: 45298483.2,
    }));
    assert.equal(line, '46% · 0.5 GiB / 1.0 GiB · 43.2 MiB/s');
    // Each queue (HuggingFace and ModelScope) hands the task to the shared
    // formatters: one progress line and one queued-row rate per queue.
    const template = fs.readFileSync(
        path.join(__dirname, '../omlx_web/templates/dashboard/_models.html'),
        'utf8'
    );
    assert.ok(template.split('x-text="formatProgress(task)"').length - 1 >= 2);
    assert.ok(template.split('formatSpeed(task)').length - 1 >= 2);
});

test('the ETA joins the progress line only while it is known', () => {
    const {state, win} = fixture();
    win.t = key => (key === 'models.queue.eta' ? '{time} left' : key);
    assert.equal(state.formatEta(9000), '2h 30m left');
    assert.equal(state.formatEta(125), '2m 5s left');
    assert.equal(state.formatEta(42), '42s left');
    const task = {
        progress: 9,
        downloaded_size: 536870912,
        total_size: 1073741824,
        speed_bps: 45298483.2,
    };
    assert.ok(state.formatProgress({...task, eta_seconds: 42}).endsWith('MiB/s \u00b7 42s left'));
    assert.ok(state.formatProgress({...task, eta_seconds: null}).endsWith('MiB/s'));
});
