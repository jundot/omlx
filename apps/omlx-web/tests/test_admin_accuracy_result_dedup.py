# SPDX-License-Identifier: Apache-2.0
"""Regression tests for accuracy result dedup across repeated runs (#6072).

Consecutive runs of the same (model, benchmark) produce distinct results.
The SSE dedup exists to drop replayed events after a reconnect — it must key
on run identity (bench_id), not on (model_id, benchmark), or every rerun of
the same suite is silently dropped from the results list.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_repeated_same_benchmark_runs_produce_distinct_cards():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for dashboard behavior tests")
    script = r"""
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const catalog = JSON.parse(fs.readFileSync('omlx_web/i18n/en.json', 'utf8'));
const sources = [];
class FakeEventSource {
    constructor(url) { this.url = url; sources.push(this); }
    close() {}
}
const context = {
    window: {t: key => catalog[key] ?? key},
    localStorage: {getItem: () => null},
    document: {createElement: () => ({click() {}})},
    EventSource: FakeEventSource,
    fetch: () => Promise.resolve({ok: false}),
    setInterval: () => 0,
    clearInterval() {},
    console,
};
const source = fs.readFileSync('omlx_web/static/js/dashboard.js', 'utf8');
const state = vm.runInNewContext(source + '\n dashboard;', context)();
const emit = (es, msg) => es.onmessage({data: JSON.stringify(msg)});
const result = (bench, acc) => ({type: 'result', data: {
    model_id: 'demo', benchmark: 'livecodebench', bench_id: bench,
    accuracy: acc, correct: 1, total: 2, time_s: 1, external: false,
    question_results: [],
}});

(async () => {
    state.connectAccSSE('b1');
    emit(sources[0], result('b1', 0.5));
    assert.equal(state.accAllResults.length, 1);

    // Reconnect replay of the same run's event still dedupes.
    emit(sources[0], result('b1', 0.5));
    assert.equal(state.accAllResults.length, 1);

    // A second run of the same model+benchmark is a distinct result.
    state.connectAccSSE('b2');
    emit(sources[1], result('b2', 0.75));
    assert.equal(state.accAllResults.length, 2);
    assert.equal(state.accAllResults[1].accuracy, 0.75);

    // An upload outcome merges onto the card for its own run, not the
    // first (model_id, benchmark) match.
    emit(sources[1], {type: 'upload', data: {
        model_id: 'demo', benchmark: 'livecodebench', bench_id: 'b2',
        success: true, url: 'https://example.test/run2',
    }});
    assert.equal(state.accAllResults[1].upload.url, 'https://example.test/run2');
    assert.equal(state.accAllResults[0].upload, undefined);

    // Legacy payloads without bench_id keep the (model_id, benchmark) key.
    const legacy = () => ({type: 'result', data: {
        model_id: 'demo', benchmark: 'gsm8k', accuracy: 0.9,
        correct: 9, total: 10, time_s: 1, question_results: [],
    }});
    emit(sources[1], legacy());
    emit(sources[1], legacy());
    assert.equal(state.accAllResults.length, 3);
})().catch(error => {console.error(error); process.exitCode = 1;});
"""
    result = subprocess.run(
        [node, "-e", script], cwd=ROOT, capture_output=True, text=True, timeout=30
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_result_payload_carries_bench_id():
    """The backend must stamp each result with its run's bench_id so the
    dashboard can tell a replayed event apart from a repeated run."""
    source = (
        ROOT.parent.parent / "omlx" / "admin" / "accuracy_benchmark.py"
    ).read_text()
    assert '"bench_id": run.bench_id' in source
