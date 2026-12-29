import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from omlx.settings import CONCURRENT_PRIORITIES

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = (
    ROOT / "omlx_web/templates/dashboard/_settings.html"
).read_text()


def _concurrent_priority_select():
    binding = 'x-model="globalSettings.scheduler.concurrent_priority"'
    binding_start = SETTINGS.index(binding)
    select_start = SETTINGS.rindex("<select", 0, binding_start)
    return SETTINGS[select_start : SETTINGS.index("</select>", binding_start)]


def test_concurrent_priority_options_send_server_values():
    values = re.findall(r'<option value="([a-z_]+)"', _concurrent_priority_select())

    assert tuple(values) == CONCURRENT_PRIORITIES


def test_loading_cache_settings_preserves_size_until_slider_edit():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for dashboard behavior tests")
    script = r"""
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const source = fs.readFileSync('omlx_web/static/js/dashboard.js', 'utf8');
(async () => {
    for (const size of ['auto', '1536MB']) {
        const context = {
            localStorage: {getItem: () => null},
            THEME_STORAGE_KEY: 'theme', ENHANCED_READABILITY_KEY: 'readability',
            window: {t: key => key}, navigator: {language: 'en'}, document: {},
            console,
            fetch: async () => ({ok: true, json: async () => ({
                cache: {ssd_cache_max_size: size, ssd_cache_auto_size_bytes: 150 * 1024 ** 3},
                system: {ssd_total_bytes: 1000 * 1024 ** 3},
            })}),
        };
        const state = vm.runInNewContext(source + '\n dashboard;', context)();
        await state.loadGlobalSettings();
        assert.equal(state.globalSettings.cache.ssd_cache_max_size, size);
        assert.equal(state.loadingGlobalSettings, false);
        state.cachePercent = 20;
        state.updateCacheFromSlider();
        assert.equal(state.globalSettings.cache.ssd_cache_max_size, '200GB');
        state.globalSettings.cache.ssd_cache_max_size = 'auto';
        assert.equal(state.cacheSizeGB, 150);
    }
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
    result = subprocess.run(
        [node, "-e", script], cwd=ROOT, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_settings_section_anchor_does_not_outlive_its_tab():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for dashboard behavior tests")
    script = r"""
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const source = fs.readFileSync('omlx_web/static/js/dashboard.js', 'utf8');
const location = {};
const setUrl = (href) => {
    const url = new URL(href, 'http://h/admin/dashboard');
    Object.assign(location, {href: url.href, search: url.search, hash: url.hash,
                             origin: url.origin, pathname: url.pathname});
};
const context = {
    localStorage: {getItem: () => null},
    THEME_STORAGE_KEY: 'theme', ENHANCED_READABILITY_KEY: 'readability',
    window: {t: key => key, location, history: {replaceState: (_s, _t, url) => setUrl(String(url))}},
    navigator: {language: 'en'}, document: {}, console, URL, URLSearchParams,
};
const state = vm.runInNewContext(source + '\n dashboard;', context)();
state.globalSettings.server.distributed_inference_active = false;

setUrl('/admin/dashboard#settings-cache');
state.applyTabStateFromUrl();
assert.equal(state.mainTab, 'settings');
assert.equal(state.activeTab, 'global');
assert.equal(state.settingsActiveSection, 'settings-cache');

state.setMainTab('status');
assert.equal(location.hash, '');

setUrl('/admin/dashboard?tab=status#settings-cache');
state.applyTabStateFromUrl();
assert.equal(state.mainTab, 'status');
"""
    result = subprocess.run(
        [node, "-e", script], cwd=ROOT, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


HOT_CACHE_I18N_KEYS = {
    "modal.model_settings.hot_cache_max_gb",
    "modal.model_settings.hot_cache_max_gb_hint",
    "modal.model_settings.keep_hot_cache_on_unload",
    "modal.model_settings.keep_hot_cache_on_unload_hint",
    "settings.models.table.kept_hot_cache",
    "settings.resource.hot_cache_default_limit",
    "settings.resource.hot_cache_mode",
    "settings.resource.hot_cache_mode_hint",
    "settings.resource.hot_cache_mode_per_model",
    "settings.resource.hot_cache_mode_shared",
    "status.runtime_cache.clear_model",
    "status.runtime_cache.entries_evictions",
    "status.runtime_cache.kept_badge",
}


def test_hot_cache_i18n_keys_exist_in_every_locale():
    for locale_path in sorted((ROOT / "omlx_web/i18n").glob("*.json")):
        missing_keys = HOT_CACHE_I18N_KEYS - json.loads(locale_path.read_text()).keys()
        assert not missing_keys, f"{locale_path.name} is missing {sorted(missing_keys)}"


def test_per_model_hot_cache_settings_rows_and_clear():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for dashboard behavior tests")
    script = r"""
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const source = fs.readFileSync('omlx_web/static/js/dashboard.js', 'utf8');
(async () => {
    const requests = [];
    const context = {
        localStorage: {getItem: () => null},
        THEME_STORAGE_KEY: 'theme', ENHANCED_READABILITY_KEY: 'readability',
        window: {t: key => key}, navigator: {language: 'en'}, document: {},
        console,
        fetch: async (url, init) => { requests.push([url, init]); return {ok: true, json: async () => ({})}; },
    };
    const state = vm.runInNewContext(source + '\n dashboard;', context)();
    state.loadStats = async () => {};
    state.loadModels = async () => {};

    state.modelSettings = state.buildModelSettingsState(
        {id: 'm'}, {hot_cache_max_size: '1536MB', keep_hot_cache_on_unload: true});
    const payload = () => state.buildModelSettingsPayload(state.modelSettings);
    assert.equal(payload().hot_cache_max_size, '1536MB');
    assert.equal(payload().keep_hot_cache_on_unload, true);
    assert.equal(state.hotCacheSizeToGB('1536MB'), 1.5);
    assert.equal(state.hotCacheSizeToGB(null), null);
    state.updateModelHotCacheFromInput('0.5');
    assert.equal(payload().hot_cache_max_size, '0.5GB');
    state.updateModelHotCacheFromInput('');
    assert.equal(payload().hot_cache_max_size, null);

    const models = [
        {id: 'a', state: 'loaded', hot_cache_max_bytes: 100, hot_cache_size_bytes: 25},
        {id: 'off', state: 'loaded', hot_cache_max_bytes: 0, hot_cache_size_bytes: 0},
        {id: 'b', state: 'kept', hot_cache_max_bytes: 0, hot_cache_size_bytes: 10},
    ];
    state.stats = {runtime_cache: {mode: 'shared', models}};
    assert.equal(state.modelHotCacheRows.length, 0);
    state.stats.runtime_cache.mode = 'per_model';
    assert.equal(state.modelHotCacheRows.map(m => m.id).join(), 'a,b');
    assert.equal(state.hotCachePercentOf(models[0]), 25);
    assert.equal(state.hotCachePercentOf(models[2]), 0);

    requests.length = 0;
    await state.clearHotCache('org/a b');
    await state.clearHotCache();
    assert.equal(requests.map(r => r[0]).join(),
        '/admin/api/hot-cache/clear?model_id=org%2Fa%20b,/admin/api/hot-cache/clear');

    state.globalSettings.model.model_dirs = ['/models'];
    state.globalSettings.cache.hot_cache_mode = 'per_model';
    requests.length = 0;
    await state.saveGlobalSettings();
    assert.equal(JSON.parse(requests[0][1].body).hot_cache_mode, 'per_model');
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
    result = subprocess.run(
        [node, "-e", script], cwd=ROOT, capture_output=True, text=True, timeout=15
    )
    assert result.returncode == 0, result.stdout + result.stderr
