# SPDX-License-Identifier: Apache-2.0
"""Dashboard integration contracts for the cluster UI."""

import html
import json
import re
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import pytest

from omlx_web import routes as webui

ROOT = Path(__file__).resolve().parents[1]
DASHBOARD = ROOT / "omlx_web/templates/dashboard.html"
TEMPLATE = ROOT / "omlx_web/templates/dashboard/_cluster.html"
JAVASCRIPT = ROOT / "omlx_web/static/js/cluster.js"


def test_dashboard_renders_only_the_cluster_flow():
    rendered = webui.templates.get_template("dashboard.html").render(version="test")
    source = DASHBOARD.read_text(encoding="utf-8")

    assert "data-cluster-wizard" in rendered
    assert source.count('{% include "dashboard/_cluster.html" %}') == 1


def test_nano_controls_stage_changes_for_the_current_deployment_only():
    rendered = webui.templates.get_template("dashboard/_cluster.html").render()
    assert 'data-testid="cluster-nano-split-value"' in rendered
    assert 'data-testid="cluster-nano-memory"' in rendered
    assert "21/19" in rendered
    for control in (
        "streaming", "prediction", "priority", "draft_4bit", "prefix-edit",
        "input_residency", "cache_only", "reuse_first",
        "prefix-source", "prefix-text", "prefix-status", "prefix-save",
        "prefix-clear", "cache_mib", "cache_ttl_s", "reserve_mib",
    ):
        for suffix in ("", "-active"):
            assert f'data-testid="cluster-nano-{control}{suffix}"' in rendered
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is required to test cluster.js")
    script = """
    global.window = { t: key => key };
    const assert = require("node:assert/strict");
    eval(require("fs").readFileSync(process.argv[1], "utf8"));
    const wizard = clusterWizard();
    const saved = { deployment_id: "a", model: "NemoChonk", execution: {} };
    wizard.configuredDeployment = () => saved;
    wizard.deploymentExecution = () => saved.execution;
    assert.ok(wizard.showNanoOptions(true));
    const show = new Function("deploymentRuntimeState", "showNanoOptions", "return " + process.argv[2]);
    for (const state of ["ready", "configured", "failed"]) {
        assert.equal(show(() => state, () => wizard.showNanoOptions(true)), true);
    }
    assert.equal(show(() => "configured", () => false), false);
    assert.equal(show(() => "loading", () => true), false);
    for (const key of ["nano_priority", "nano_streaming", "nano_prediction"]) {
        assert.equal(wizard.nanoEnabled(key, true), false);
        wizard.setNanoOption(key, true, true);
        assert.equal(wizard.executionReplanBody("balanced")[key], true);
    }
    wizard.setNanoOption("nano_priority", false, true);
    assert.equal(wizard.executionReplanBody("balanced").nano_priority, undefined);
    wizard.setNanoOption("nano_draft_4bit", true, true);
    assert.equal(wizard.executionReplanBody("balanced").nano_draft_4bit, true);
    saved.deployment_id = "b";
    assert.deepEqual(wizard.nanoChanges(), {});
    wizard.setNanoOption("nano_draft_4bit", true, true);
    assert.deepEqual(wizard.nanoChanges(), {});
    saved.execution.nano_prediction = true;
    saved.execution.nano_draft_4bit = true;
    wizard.setNanoOption("nano_prediction", false, true);
    assert.equal(wizard.executionReplanBody("balanced").nano_prediction, false);
    assert.equal(wizard.executionReplanBody("balanced").nano_draft_4bit, false);
    """
    panel = re.search(r'x-show="([^"]+)"\s+data-cluster-serving-panel', rendered)
    assert panel
    subprocess.run(
        [node, "-e", script, str(JAVASCRIPT), html.unescape(panel.group(1))], check=True
    )


def test_nano_prediction_controls_are_explicit_and_signed_together():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is required to test cluster.js")
    script = """
    global.window = { t: key => key };
    const assert = require("node:assert/strict");
    eval(require("fs").readFileSync(process.argv[1], "utf8"));
    const keys = ["nano_draft_4bit", "nano_input_residency", "nano_cache_only", "nano_reuse_first"];
    const signature = "f".repeat(64);
    const saved = { deployment_id: "a", model: "NemoChonk", execution: {} };
    const w = clusterWizard();
    w.selectedModelPath = saved.model;
    w.configuredDeployment = () => saved;
    w.deploymentExecution = () => saved.execution;
    w.deploymentHosts = w.planNodes = w.measurePlanNodes = () => [];
    w.refreshDeployments = w.refreshRuntime = w.notify = () => {};
    const sent = [];
    w.apiFetch = async (url, options) => {
        sent.push({url, body: JSON.parse(options.body)});
        return { plan: {placement_signature: signature},
                 activation: {approved_placement: signature} };
    };
    (async () => {
        for (const active of [false, true]) {
            for (const key of keys) {
                assert.equal(w.nanoEnabled(key, active), false);
                assert.equal(w.nanoOptionDisabled(key, active), true);
                await w.setNanoOption(key, true, active);
                assert.equal(w.nanoEnabled(key, active), false);
            }
        }
        assert.equal(sent.length, 0);
        await w.setNanoOption("nano_prediction", true, false);
        for (const key of keys) {
            assert.equal(w.nanoOptionDisabled(key, false), false);
            await w.setNanoOption(key, true, false);
            assert.equal(sent.at(-1).body[key], true);
        }
        await w.setNanoOption("nano_prediction", false, false);
        for (const key of keys) assert.equal(sent.at(-1).body[key], false);

        saved.execution.nano_prediction = true;
        for (const key of keys) {
            w.setNanoOption(key, "true", true);
            assert.deepEqual(w.nanoChanges(), {});
            w.setNanoOption(key, true, true);
            assert.deepEqual(w.nanoChanges(), {[key]: true});
            assert.equal(w.executionReplanBody("balanced").nano_prediction, true);
            w.setNanoOption(key, false, true);
        }
        for (const key of keys) w.setNanoOption(key, true, true);
        await w.previewExecutionProfile("balanced");
        assert.ok(w.executionReplan);
        w.setNanoOption("nano_cache_only", false, true);
        assert.equal(w.executionReplan, null);
        w.setNanoOption("nano_cache_only", true, true);
        await w.previewExecutionProfile("balanced");
        const preview = sent.at(-1);
        assert.equal(preview.url, "/admin/api/cluster/replan");
        for (const key of keys) assert.equal(preview.body[key], true);
        await w.applyExecutionProfileReplan();
        assert.deepEqual(sent.at(-1).body, {...preview.body, approved_placement: signature});
        assert.deepEqual(w.nanoChanges(), {});
        for (const key of keys) saved.execution[key] = true;
        w.setNanoOption("nano_prediction", false, true);
        const disabled = w.executionReplanBody("balanced");
        for (const key of keys) assert.equal(disabled[key], false);
    })().catch(error => { console.error(error); process.exitCode = 1; });
    """
    subprocess.run([node, "-e", script, str(JAVASCRIPT)], check=True)


def test_nano_public_prefix_approval_and_stale_preview():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is required to test cluster.js")
    script = """
    global.window = { t: key => key };
    global.FormData = class { constructor(form) { this.get = k => form[k]; } };
    const assert = require("node:assert/strict");
    eval(require("fs").readFileSync(process.argv[1], "utf8"));
    const wizard = clusterWizard();
    const saved = { deployment_id: "a", model: "NemoChonk", execution: {},
                    path_map: { coordinator: "/models/NemoChonk" },
                    target_context_tokens: 65536 };
    wizard.configuredDeployment = () => saved;
    wizard.deploymentExecution = () => saved.execution;
    const digest = "f".repeat(64);
    const form = { text: "Public first message", role: "user", effort: "low",
                   max_tokens: "512", cache_mib: "256", cache_ttl_s: "60",
                   reserve_mib: "3072" };
    const cache = { nano_prefix_tokens: 384, nano_prefix_sha256: digest,
                    nano_cache_mib: 256, nano_cache_ttl_s: 60, nano_reserve_mib: 3072 };
    const body = () => wizard.executionReplanBody("balanced");
    (async () => {
        assert.equal(wizard.nanoPrefixLimit(true), 65408);
        wizard.editNanoPrefix(true);
        let posted;
        wizard.apiFetch = async (url, options) => {
            posted = [url, options.method, JSON.parse(options.body)];
            return { ...cache, text: form.text, nano_prediction: true };
        };
        await wizard.saveNanoPrefix(form, true);
        assert.deepEqual(posted, ["/admin/api/cluster/nano/prefix", "POST", {
            text: form.text, max_tokens: 512, role: "user",
            reasoning_effort: "low", model_path: "/models/NemoChonk",
        }]);
        assert.deepEqual(wizard.nanoChanges(), cache);
        assert.ok(!JSON.stringify(body()).includes(form.text));
        assert.equal(wizard.nanoEditor, null);
        saved.execution = cache;
        wizard.nanoPending = null;
        wizard.apiFetch = async () => { throw Error(form.text); };
        wizard.editNanoPrefix(true);
        assert.equal(wizard.nanoEditor.source, "saved");
        await wizard.saveNanoPrefix({ ...form, cache_mib: "384" }, true);
        assert.equal(body().nano_cache_mib, 384);
        assert.equal(body().nano_prefix_sha256, digest);
        wizard.clearNanoPrefix(true);
        assert.equal(body().nano_prefix_tokens, 0);
        assert.equal(body().nano_prefix_sha256, "");
        assert.equal(body().nano_reserve_mib, 2048);
        wizard.editNanoPrefix(true);
        await wizard.saveNanoPrefix(form, true);
        assert.equal(wizard.nanoEditor.error, true);
        assert.ok(!JSON.stringify(wizard.nanoEditor).includes(form.text));
        for (const bad of [{ nano_prefix_tokens: 129 }, { nano_prefix_tokens: 640 },
                           { nano_prefix_sha256: digest.toUpperCase() }]) {
            wizard.apiFetch = async () => ({ ...cache, ...bad });
            await wizard.saveNanoPrefix(form, true);
            assert.equal(wizard.nanoEditor.error, true);
            assert.equal(body().nano_prefix_tokens, 0);
        }
        wizard.apiFetch = async () => cache;
        const pending = wizard.saveNanoPrefix(form, true);
        saved.model = "Other";
        await pending;
        assert.deepEqual(wizard.nanoChanges(), {});
        assert.equal(wizard.nanoEditing(true), false);
        wizard.runPlan = () => {};
        wizard.selectedModelPath = "NemoChonk";
        wizard.editNanoPrefix(false);
        wizard.nanoEditor.source = "digest";
        await wizard.saveNanoPrefix({ ...form, tokens: "384", sha256: digest, reserve_mib: "0" }, false);
        assert.deepEqual(wizard.nanoOptions, {});
        await wizard.saveNanoPrefix({ ...form, tokens: "384", sha256: digest }, false);
        assert.deepEqual(wizard.nanoOptions, cache);
        wizard.notify = () => {};
        wizard.setTargetContextTokens(384);
        assert.equal(wizard.nanoOptions.nano_prefix_tokens, 0);
        assert.equal(wizard.nanoOptions.nano_prefix_sha256, "");
        wizard.nanoOptions = cache;
        await wizard.selectModel({ model_path: "Other" });
        assert.deepEqual(wizard.nanoOptions, {});
    })().catch(error => { console.error(error); process.exitCode = 1; });
    """
    subprocess.run([node, "-e", script, str(JAVASCRIPT)], check=True)


def test_cluster_navigation_exists_for_desktop_and_mobile():
    navbar = (
        ROOT / "omlx_web/templates/dashboard/_navbar.html"
    ).read_text(encoding="utf-8")

    assert navbar.count("setMainTab('cluster')") == 2
    assert navbar.count("mainTab === 'cluster'") == 4
    assert navbar.count("navbar.tab.cluster") == 2


def test_distributed_inference_remains_an_advanced_restart_scoped_opt_in():
    settings = (
        ROOT / "omlx_web/templates/dashboard/_settings.html"
    ).read_text(encoding="utf-8")

    assert "settings.advanced.distributed_inference" in settings
    assert "settings.advanced.distributed_inference_enabled" in settings
    assert "settings.advanced.distributed_inference_hint" in settings


def test_wizard_uses_authenticated_cluster_admin_apis():
    source = JAVASCRIPT.read_text(encoding="utf-8")

    for endpoint in (
        "/admin/api/cluster/models",
        "/admin/api/cluster/catalogue",
        "/admin/api/cluster/peer-probe",
        "/admin/api/cluster/autoconfigure",
        "/admin/api/cluster/runtime",
        "/admin/api/cluster/deployments",
        "/admin/api/cluster/replan",
    ):
        assert endpoint in source


def test_dashboard_does_not_reference_an_unbundled_alpine_plugin():
    rendered = webui.templates.get_template("dashboard.html").render(version="test")
    assert "@alpinejs/" not in rendered
    assert "alpine-collapse" not in rendered


def test_cluster_template_tags_balance():
    void = {
        "area", "base", "br", "col", "embed", "hr", "img", "input",
        "link", "meta", "param", "source", "track", "wbr",
    }

    class Balance(HTMLParser):
        def __init__(self):
            super().__init__(convert_charrefs=False)
            self.stack = []
            self.errors = []

        def handle_starttag(self, tag, attrs):
            if tag not in void:
                self.stack.append((tag, self.getpos()))

        def handle_endtag(self, tag):
            if tag in void:
                return
            if not self.stack:
                self.errors.append(f"</{tag}> closes nothing")
                return
            opened, position = self.stack.pop()
            if opened != tag:
                self.errors.append(
                    f"</{tag}> closes <{opened}> opened at {position}"
                )

    parser = Balance()
    parser.feed(TEMPLATE.read_text(encoding="utf-8"))
    parser.close()
    assert not parser.errors
    assert parser.stack == []


def test_every_cluster_alpine_expression_parses_as_javascript():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is required to parse Alpine expressions")
    source = TEMPLATE.read_text(encoding="utf-8")
    attribute = re.compile(
        r'(?P<name>(?:x-[a-z:.\-]+|@[A-Za-z0-9:.\-]+|:[A-Za-z0-9:.\-]+))'
        r'\s*=\s*"(?P<value>[^"]*)"',
        re.S,
    )
    statements = {"x-init", "x-data", "x-effect"}
    checks = []
    for match in attribute.finditer(source):
        name = match.group("name")
        if name == "x-cloak" or name.startswith("x-transition"):
            continue
        value = html.unescape(match.group("value")).strip()
        if value:
            base = name.split(".")[0].split(":")[0]
            checks.append(
                {
                    "name": name,
                    "line": source[: match.start()].count("\n") + 1,
                    "value": value,
                    "statement": base in statements or base.startswith("@"),
                }
            )
    assert len(checks) > 100
    script = """
const checks = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const failures = [];
for (const check of checks) {
  const body = check.statement ? check.value : `(${check.value})`;
  try {
    new Function('$event', '$el', '$refs', '$store', '$dispatch', '$nextTick', body);
  } catch (error) {
    failures.push(`${check.name} line ${check.line}: ${error.message}`);
  }
}
console.log(JSON.stringify(failures));
"""
    result = subprocess.run(
        [node, "-e", script],
        input=json.dumps(checks),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == []


def test_cluster_javascript_parses():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is required to parse cluster.js")
    result = subprocess.run(
        [node, "--check", str(JAVASCRIPT)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


def test_every_dashboard_locale_names_cluster_tab():
    locale_dir = ROOT / "omlx_web/i18n"
    for path in locale_dir.glob("*.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload.get("navbar.tab.cluster"), path.name
