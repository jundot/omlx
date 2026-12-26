// SPDX-License-Identifier: Apache-2.0
// Run with: node --test apps/omlx-web/tests/custom_theme_ui.test.cjs
const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const WEB = path.join(__dirname, '..', 'omlx_web');
const theme = require(path.join(WEB, 'static/js/custom_theme.js'));
const themeCss = fs.readFileSync(path.join(WEB, 'static/css/theme.css'), 'utf8');

function declared(selector) {
    const start = themeCss.indexOf(`${selector} {`);
    const block = themeCss.slice(start, themeCss.indexOf('}', start));
    return new Set([...block.matchAll(/--([a-z-]+):/g)].map(m => m[1]));
}

test('every editable token is a theme.css token in both themes', () => {
    const light = declared(':root');
    const dark = declared('[data-theme="dark"]');
    for (const token of theme.TOKENS) assert.ok(light.has(token) && dark.has(token), token);
});

test('only known tokens with opaque colors reach the stylesheet', () => {
    const clean = theme.sanitize({
        light: {'bg-primary': 'FFF', 'not-a-token': '#000000', 'text-primary': 'oops'},
        dark: {'link-color': '#ef44441a'},
    });
    assert.deepEqual(JSON.parse(JSON.stringify(clean)), {light: {'bg-primary': '#ffffff'}, dark: {}});
    const css = theme.css(clean);
    assert.match(css, /:root\[data-theme="light"\] \{\n {4}--bg-primary: #ffffff;/);
    assert.doesNotMatch(css, /dark/);
});

test('neutral hover and disabled steps follow the theme', () => {
    const css = theme.css({
        light: {'bg-tertiary': '#112233', 'text-tertiary': '#445566'},
        dark: {},
    });
    assert.match(css, /--surface-scale-200: 17 34 51;/);
    assert.match(css, /--text-scale-300: 68 85 102;/);
});

test('muted leaves text-neutral-400 on the tertiary channel', () => {
    assert.doesNotMatch(theme.css({light: {'text-muted': '#94a3b9'}, dark: {}}), /--text-scale-400/);
    assert.match(theme.css({light: {'text-tertiary': '#555555'}, dark: {}}), /--text-scale-400: 85 85 85;/);
});

// The stock tokens as opaque hex, flattened onto the page like the editor does.
function stockColors(mode) {
    const palette = Object.fromEntries([...themeCss.matchAll(/--(palette-[\w-]+):\s*([\d ]+);/g)]
        .map(m => [m[1], m[2].trim().split(/\s+/).map(Number)]));
    const block = selector => {
        const start = themeCss.indexOf(`${selector} {`);
        return Object.fromEntries([...themeCss.slice(start, themeCss.indexOf('\n}', start)).matchAll(/--([\w-]+):\s*([^;]+);/g)]
            .map(m => [m[1], m[2].trim()]));
    };
    const values = { ...block(':root'), ...(mode === 'dark' ? block('[data-theme="dark"]') : {}) };
    const css = token => {
        const m = /^rgb\(var\(--(palette-[\w-]+)\)(?:\s*\/\s*([\d.]+))?\)$/.exec(values[token]);
        return `rgba(${palette[m[1]].join(', ')}, ${m[2] ?? 1})`;
    };
    const colors = Object.fromEntries(theme.TOKENS.map(token => [token, theme.flatten(css(token), '#000000')]));
    for (const token of theme.DERIVED) colors[token] = theme.flatten(css(token), colors['bg-primary']);
    return colors;
}

test('the stock theme meets every contrast floor', () => {
    for (const mode of theme.MODES) {
        assert.deepEqual(theme.contrastChecks(stockColors(mode)).filter(check => !check.ok), [], mode);
    }
});

test('contrast checks flag every pair below its floor', () => {
    const colors = {...stockColors('light'), 'link-color': '#777777', 'focus-ring-color': '#bbbbbb'};
    const failed = theme.contrastChecks(colors).filter(check => !check.ok);
    assert.deepEqual(failed.map(check => [check.foreground, check.floor]),
        [...Array(3).fill(['link-color', 4.5]), ...Array(3).fill(['focus-ring-color', 3])]);
});

// Checks a generated dark palette the way the editor does: an unchanged status
// keeps its stock badge, a changed one gets the tints it paints.
function passes(colors) {
    const stock = stockColors('dark');
    const all = {...colors};
    for (const status of theme.STATUS) {
        const badge = colors[status] === stock[status]
            ? {soft: theme.flatten(stock[`${status}-soft`], colors['bg-primary']), text: stock[`${status}-text`]}
            : theme.badgeColors('dark', colors[status], colors['bg-primary']);
        all[`${status}-soft`] = badge.soft;
        all[`${status}-text`] = badge.text;
    }
    return theme.contrastChecks(all).every(check => check.ok);
}

test('the stock light palette generates an Apply-able dark close to stock dark', () => {
    const light = stockColors('light');
    const dark = stockColors('dark');
    const generated = theme.darkFromLight(light);
    assert.deepEqual(Object.keys(generated), theme.TOKENS);
    for (const token of theme.TOKENS) {
        assert.equal(theme.normalizeHex(generated[token]), generated[token], token);
        const [a, b] = [generated[token], dark[token]].map(hex => {
            const [L, C, h] = theme.oklch(hex);
            return [L, C * Math.cos(h), C * Math.sin(h)];
        });
        assert.ok(Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) < 0.07, `${token}: ${generated[token]} vs ${dark[token]}`);
    }
    assert.ok(passes(generated));
});

test('a low-contrast generated foreground is nudged until it passes', () => {
    const light = {
        ...stockColors('light'),
        'bg-primary': '#bbbbbb', 'bg-secondary': '#b5b5b5', 'bg-tertiary': '#afafaf',
        'text-secondary': '#666666', 'link-color': '#3366aa',
    };
    assert.ok(passes(theme.darkFromLight(light)));
});

test('loading partial JSON keeps the other draft colors', () => {
    const source = fs.readFileSync(path.join(WEB, 'static/js/dashboard.js'), 'utf8');
    const state = vm.runInNewContext(source + '\n dashboard;', {
        localStorage: {getItem: () => null},
        THEME_STORAGE_KEY: 'theme', ENHANCED_READABILITY_KEY: 'readability',
        window: {t: key => key, OmlxCustomTheme: theme}, navigator: {language: 'en'}, document: {},
    })();
    const stock = color => Object.fromEntries(theme.TOKENS.map(token => [token, color]));
    state.customThemeDefaults = {light: stock('#eeeeee'), dark: stock('#111111')};
    state.fillCustomThemeDraft();
    state.customThemeDraft.light['bg-primary'] = '#fafafa';
    state.customThemeDraft.dark['link-color'] = '#88aaff';
    state.customThemeJson = JSON.stringify({light: {'text-primary': '#222222'}});
    state.importCustomThemeJson();
    assert.equal(state.customThemeDraft.light['text-primary'], '#222222');
    assert.equal(state.customThemeDraft.light['bg-primary'], '#fafafa');
    assert.equal(state.customThemeDraft.dark['link-color'], '#88aaff');
    assert.equal(state.customThemeDraft.dark['text-primary'], '#111111');
});

// The page state with the theme pack picker's server calls stubbed.
function loadDashboard({fetch: fetchImpl, strings = {}} = {}) {
    const source = fs.readFileSync(path.join(WEB, 'static/js/dashboard.js'), 'utf8');
    let reloads = 0;
    const state = vm.runInNewContext(source + '\n dashboard;', {
        localStorage: {getItem: () => null},
        THEME_STORAGE_KEY: 'theme', ENHANCED_READABILITY_KEY: 'readability',
        window: {
            t: key => (key in strings ? strings[key] : key),
            OmlxCustomTheme: theme,
            location: {reload: () => { reloads += 1; }},
        },
        navigator: {language: 'en'}, document: {},
        console: {error: () => {}, debug: () => {}, log: () => {}},
        fetch: fetchImpl,
    })();
    // Alpine's magic; the vm state has no reactive DOM to schedule against.
    state.$nextTick = callback => { callback(); return Promise.resolve(); };
    return {state, reloads: () => reloads};
}

test('the pack draft starts at the saved pack and turns dirty on a choice', () => {
    const {state} = loadDashboard();
    state.globalSettings.ui = {installed_theme_packs: ['midnight', 'sand'], theme_pack: 'midnight'};
    state.themePackDraft = 'midnight';
    assert.deepEqual(JSON.parse(JSON.stringify(state.installedThemePacks)), ['midnight', 'sand']);
    assert.equal(state.themePackSaved, 'midnight');
    assert.equal(state.themePackDirty, false);
    state.themePackDraft = 'sand';
    assert.equal(state.themePackDirty, true);
});

test('loading settings fills an untouched pack draft but keeps a choice', async () => {
    let ui = {language: 'en', theme_pack: 'midnight', installed_theme_packs: ['midnight', 'sand']};
    const {state} = loadDashboard({fetch: async () => ({ok: true, json: async () => ({ui})})});
    await state.loadGlobalSettings();
    assert.equal(state.themePackDraft, 'midnight');
    assert.equal(state.themePackDirty, false);

    state.themePackDraft = 'sand';
    await state.loadGlobalSettings();
    assert.equal(state.themePackDraft, 'sand');
    assert.equal(state.themePackDirty, true);

    // The server changed and the draft is no longer tied to the old value.
    ui = {language: 'en', theme_pack: 'dusk', installed_theme_packs: ['dusk', 'midnight', 'sand']};
    await state.loadGlobalSettings();
    assert.equal(state.themePackDraft, 'sand');
});

test('applying a pack posts ui_theme_pack and reloads the page', async () => {
    const posts = [];
    const {state, reloads} = loadDashboard({fetch: async (url, options) => {
        posts.push({url, options});
        return {ok: true, text: async () => ''};
    }});
    state.globalSettings.ui = {installed_theme_packs: ['midnight', 'sand'], theme_pack: 'midnight'};
    state.themePackDraft = 'sand';
    await state.applyThemePack();
    assert.equal(posts.length, 1);
    assert.equal(posts[0].url, '/admin/api/global-settings');
    assert.equal(posts[0].options.method, 'POST');
    assert.deepEqual(JSON.parse(posts[0].options.body), {ui_theme_pack: 'sand'});
    assert.equal(state.globalSettings.ui.theme_pack, 'sand');
    assert.equal(state.themePackError, '');
    assert.equal(reloads(), 1);
});

test('choosing stock clears ui_theme_pack with null', async () => {
    const posts = [];
    const {state, reloads} = loadDashboard({fetch: async (url, options) => {
        posts.push({url, options});
        return {ok: true, text: async () => ''};
    }});
    state.globalSettings.ui = {installed_theme_packs: ['midnight'], theme_pack: 'midnight'};
    state.themePackDraft = '';
    await state.applyThemePack();
    assert.deepEqual(JSON.parse(posts[0].options.body), {ui_theme_pack: null});
    assert.equal(state.globalSettings.ui.theme_pack, null);
    assert.equal(reloads(), 1);
});

test('a failed pack save shows an error and restores the saved selection', async () => {
    const {state, reloads} = loadDashboard({fetch: async () => ({
        ok: false, status: 400, statusText: 'Bad Request', text: async () => '{"detail":"nope"}',
    })});
    state.globalSettings.ui = {installed_theme_packs: ['midnight', 'sand'], theme_pack: 'midnight'};
    state.themePackDraft = 'sand';
    await state.applyThemePack();
    assert.equal(state.themePackDraft, 'midnight');
    assert.equal(state.themePackError, 'settings.theme.pack.save_failed');
    assert.equal(state.themePackSaving, false);
    assert.equal(state.globalSettings.ui.theme_pack, 'midnight');
    assert.equal(reloads(), 0);
});

test('the empty pack hint names the folder to create', () => {
    const {state} = loadDashboard({strings: {
        'settings.theme.pack.empty': 'Add one at {path} and reload.',
    }});
    state.globalSettings.base_path = '/srv/omlx';
    assert.equal(state.themePackEmptyHint(), 'Add one at /srv/omlx/themes/<name>/theme.css and reload.');
    state.globalSettings.base_path = '';
    assert.equal(state.themePackEmptyHint(), 'Add one at ~/.omlx/themes/<name>/theme.css and reload.');
});
