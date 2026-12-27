# SPDX-License-Identifier: Apache-2.0
"""Status template rendering of cluster badges and rank cache rows."""

import json
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


class _EtaExpressions(HTMLParser):
    def __init__(self):
        super().__init__()
        self.expressions = []

    def handle_starttag(self, tag, attrs):
        for name, value in attrs:
            if name == "x-text" and value and "pp.eta" in value:
                self.expressions.append(value)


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
    parser = _EtaExpressions()
    parser.feed(
        (ROOT / "omlx_web/templates/dashboard/blocks/_active_models.html").read_text()
    )
    assert len(parser.expressions) == 1
    script = r"""
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const expression = JSON.parse(process.argv[1]);
const context = {localStorage: {getItem: () => null}, window: {t: key => key}, console};
vm.createContext(context);
vm.runInContext(fs.readFileSync('omlx_web/static/js/dashboard.js', 'utf8'), context);
const app = context.dashboard();
const seconds = [119.6, 3599.6, 59.6, 42, 125, 3661];
const expected = ['2m 0s', '1h 0m', '1m 0s', '42s', '2m 5s', '1h 1m'];
assert.deepEqual(seconds.map(value => app.formatDurationShort(value)), expected);
const etaCases = [
    [119.6, '(1 tok/s, 2m 0s left)'],
    [59.6, '(1 tok/s, 1m 0s left)'],
    [3599.6, '(1 tok/s, 60m 0s left)'],
    [3661, '(1 tok/s, 61m 1s left)'],
    [0.4, '(1 tok/s, 0s left)'],
    [125, '(1 tok/s, 2m 5s left)'],
];
for (const [eta, expected] of etaCases) {
    const scope = {
        pp: {eta, speed: 1},
        formatDurationShort: app.formatDurationShort.bind(app),
    };
    assert.equal(vm.runInNewContext(expression, scope), expected, String(eta));
}
"""
    result = subprocess.run(
        [node, "-e", script, json.dumps(parser.expressions[0])],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
