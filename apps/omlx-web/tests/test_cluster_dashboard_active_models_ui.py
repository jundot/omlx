# SPDX-License-Identifier: Apache-2.0
"""Status template rendering of cluster badges and rank cache rows."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_status_template_renders_cluster_badge_and_rank_cache_row():
    blocks = ROOT / "omlx_web/templates/dashboard/blocks"
    status = (blocks / "_active_models.html").read_text() + (
        blocks / "_cache_observability.html"
    ).read_text()
    javascript = (ROOT / "omlx_web/static/js/dashboard.js").read_text()
    en = json.loads((ROOT / "omlx_web/i18n/en.json").read_text())

    assert status.count("clusterBadgeLabel(m.cluster)") == 2  # mobile + desktop
    assert "clusterBadgeLabel(cluster)" in javascript
    assert "m.cluster?.live?.stale" in status
    assert "m.cache_tier === 'rank-prompt-snapshot'" in status
    assert "m.rank_prompt_cache" in status
    for key in (
        "cluster.badge.label",
        "cluster.badge.tensor",
        "cluster.badge.pipeline",
        "cluster.badge.stale",
        "cluster.badge.rank_cache",
        "cluster.badge.rank_cache_entries",
    ):
        assert en.get(key), f"en.json missing {key}"


def test_active_model_durations_never_show_sixty_seconds():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for dashboard behavior tests")
    template = (
        ROOT / "omlx_web/templates/dashboard/blocks/_active_models.html"
    ).read_text()
    (expression,) = re.findall(r'x-text="([^"]*pp\.eta[^"]*)"', template)
    script = r"""
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const expression = process.argv[1];
const context = {localStorage: {getItem: () => null}, window: {t: key => key}, console};
vm.createContext(context);
vm.runInContext(fs.readFileSync('omlx_web/static/js/dashboard.js', 'utf8'), context);
const app = context.dashboard();
const seconds = [59.6, 119.6, 3599.6];
const eta = value => vm.runInNewContext(expression, {pp: {eta: value, speed: 1}});
assert.deepEqual(seconds.map(app.formatDurationShort), ['1m 0s', '2m 0s', '1h 0m']);
assert.deepEqual(seconds.map(eta), [
    '(1 tok/s, 1m 0s left)', '(1 tok/s, 2m 0s left)', '(1 tok/s, 60m 0s left)',
]);
"""
    result = subprocess.run(
        [node, "-e", script, expression],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
