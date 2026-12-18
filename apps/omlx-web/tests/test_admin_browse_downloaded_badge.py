# SPDX-License-Identifier: Apache-2.0
"""Regression tests for the Downloaded badge in the model browser."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from omlx.admin import routes
from omlx.settings import GlobalSettings

ROOT = Path(__file__).resolve().parents[1]
DOWNLOAD_BUTTON = re.compile(
    r'<button @click="(?:downloadRecommended|downloadMsModel)\((\w+\.repo_id)\)'
)
# The HF detail modal's footer shows the badge in place of its download buttons.
MODAL_FOOTER_BADGES = 1


def _models_template() -> str:
    return (ROOT / "omlx_web/templates/dashboard/_models.html").read_text()


def test_every_browse_download_button_yields_to_the_badge():
    html = _models_template()
    buttons = list(DOWNLOAD_BUTTON.finditer(html))
    assert buttons

    for button in buttons:
        repo = button.group(1)
        tag = html[button.start() : html.index(">", button.start())]
        assert f'x-show="!isModelDownloaded({repo})"' in tag
    assert html.count("t('models.browse.downloaded')") == (
        len(buttons) + MODAL_FOOTER_BADGES
    )


def test_every_locale_names_the_badge():
    for locale in sorted((ROOT / "omlx_web/i18n").glob("*.json")):
        data = json.loads(locale.read_text(encoding="utf-8"))
        assert data.get("models.browse.downloaded"), locale.name


def _run_dashboard(assertions, data=None):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for dashboard behavior tests")
    script = r"""
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');

const source = fs.readFileSync('omlx_web/static/js/dashboard.js', 'utf8');
const state = vm.runInNewContext(source + '\n dashboard;', {
    localStorage: {getItem: () => null},
    THEME_STORAGE_KEY: 'theme', ENHANCED_READABILITY_KEY: 'readability',
    window: {t: key => key}, navigator: {language: 'en'}, document: {},
})();
"""
    result = subprocess.run(
        [node, "-e", script + assertions],
        cwd=ROOT,
        input=json.dumps(data),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_is_model_downloaded_needs_a_finished_local_repo():
    _run_dashboard(r"""
state.hfModels = [
    {name: 'Qwen3-8B-4bit', repo_id: 'mlx-community/Qwen3-8B-4bit'},
    {name: 'local-only', repo_id: null},
];

assert.equal(state.isModelDownloaded('mlx-community/Qwen3-8B-4bit'), true);
assert.equal(state.isModelDownloaded('MLX-Community/qwen3-8b-4bit'), true);
assert.equal(state.isModelDownloaded('someone-else/Qwen3-8B-4bit'), false);
assert.equal(state.isModelDownloaded('someone/local-only'), false);
assert.equal(state.isModelDownloaded(undefined), false);

state.hfTasks = [{repo_id: 'mlx-community/Qwen3-8B-4bit', status: 'failed'}];
assert.equal(state.isModelDownloaded('mlx-community/Qwen3-8B-4bit'), false);
state.hfTasks.push({repo_id: 'mlx-community/Qwen3-8B-4bit', status: 'completed'});
assert.equal(state.isModelDownloaded('mlx-community/Qwen3-8B-4bit'), true);
state.msTasks = [{repo_id: 'mlx-community/Qwen3-8B-4bit', status: 'downloading'}];
assert.equal(state.isModelDownloaded('mlx-community/Qwen3-8B-4bit'), false);
""")


@pytest.mark.asyncio
@pytest.mark.parametrize("cached", [True, False])
async def test_download_badge_waits_for_last_shard(tmp_path, monkeypatch, cached):
    settings = GlobalSettings(base_path=tmp_path)
    monkeypatch.setattr(settings, "get_effective_model_dirs", lambda: [tmp_path])
    monkeypatch.setattr(routes, "_get_global_settings", lambda: settings)
    monkeypatch.setattr(routes, "_get_engine_pool", lambda: None)
    folder = tmp_path / (
        "models--mlx-community--Original/snapshots/abc"
        if cached
        else "mlx-community/Original"
    )
    folder.mkdir(parents=True)
    (folder / "config.json").write_text('{"model_type": "llama"}')
    (folder / "model-00001-of-00002.safetensors").touch()
    partial = await routes.list_hf_models(is_admin=True)
    (folder / "model-00002-of-00002.safetensors").touch()
    complete = await routes.list_hf_models(is_admin=True)

    _run_dashboard(
        r"""
const [partial, complete] = JSON.parse(fs.readFileSync(0, 'utf8'));
const repo = 'mlx-community/Original';
state.hfModels = partial.models;
assert.deepEqual(state.hfModels.map(m => m.repo_id), [repo]);
assert.equal(state.isModelDownloaded(repo), false);
assert.equal(state.recState(repo), 'idle');
assert.equal(state.hfUpdateRepoIds.length, 0);
state.hfModels = complete.models;
assert.equal(state.isModelDownloaded(repo), true);
assert.equal(state.recState(repo), 'downloaded');
assert.equal(state.hfUpdateRepoIds.includes(repo), complete.models[0].source_type === 'local');
state.hfModels = [...partial.models, ...complete.models];
assert.equal(state.isModelDownloaded(repo), true);
""",
        [partial, complete],
    )


def test_recommended_rows_and_first_run_banner_follow_downloads():
    _run_dashboard(r"""
const repo = 'Jundot/Qwen3.8-27B-oQ4e-mtp';

// The MarkItDown entry is virtual and does not count as a chat model.
state.models = [{id: 'markitdown', virtual: true}];
state.onboardingStartedEmpty = !state.hasUserModels;
assert.equal(state.onboardingState, 'first');
assert.equal(state.recState(repo), 'idle');

state.hfTasks = [{repo_id: repo, status: 'downloading', progress: 40}];
assert.equal(state.onboardingState, 'downloading');
assert.equal(state.recState(repo), 'downloading');

state.hfTasks = [{repo_id: repo, status: 'completed'}];
state.hfModels = [{name: 'Qwen3.8-27B-oQ4e-mtp', repo_id: repo}];
state.models.push({id: 'Qwen3.8-27B-oQ4e-mtp', display_name: 'Qwen3.8-27B-oQ4e-mtp'});
assert.equal(state.recState(repo), 'downloaded');
assert.equal(state.onboardingState, 'ready');
assert.equal(state.onboardingReadyName, 'Qwen3.8-27B-oQ4e-mtp');
state.onboardingReadyDismissed = true;
assert.equal(state.onboardingState, null);

// A dashboard that opened with models never shows the banner.
state.onboardingStartedEmpty = false;
state.onboardingReadyDismissed = false;
assert.equal(state.onboardingState, null);
""")
