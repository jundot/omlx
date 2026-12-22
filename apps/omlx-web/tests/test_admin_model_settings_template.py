"""Regression tests for admin model-settings UI gates."""

import json
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import pytest


def _model_settings_template() -> str:
    root = Path(__file__).resolve().parents[1]
    return (
        root / "omlx_web/templates/dashboard/_modal_model_settings.html"
    ).read_text()


def _dashboard_script() -> str:
    root = Path(__file__).resolve().parents[1]
    return (root / "omlx_web/static/js/dashboard.js").read_text()


def _section(html: str, start_marker: str, end_marker: str) -> str:
    after = html.split(start_marker, 1)[1]
    assert end_marker in after, f"{end_marker!r} must follow {start_marker!r}"
    return after.split(end_marker, 1)[0]


def test_lightning_mtp_and_turboquant_are_not_ui_mutexed():
    html = _model_settings_template()

    turboquant = _section(
        html,
        "<!-- KV Cache Compression -->",
        "<!-- Advanced Settings -->",
    )
    lightning_mtp = _section(
        html,
        "<!-- Lightning MTP (built-in MTP head speculative decoding) -->",
        "<!-- DFlash -->",
    )

    assert "modelSettings.mtp_enabled" not in turboquant
    assert "modelSettings.turboquant_kv_enabled" not in lightning_mtp


def test_vlm_mtp_still_conflicts_with_turboquant():
    html = _model_settings_template()
    vlm_mtp = _section(
        html,
        "<!-- VLM MTP",
        "<!-- DeepSeek V4.1 CED Prefill -->",
    )

    assert "modelSettings.turboquant_kv_enabled" in vlm_mtp


def test_kv_compression_dashboard_state_and_profile_serialization():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to exercise dashboard state")
    root = Path(__file__).resolve().parents[1]
    script = """
const assert = require('node:assert/strict');
globalThis.localStorage = {getItem: () => null};
globalThis.window = {t: key => key};
""" + _dashboard_script() + """
const app = dashboard();
const legacy = app.buildModelSettingsState({}, {turboquant_kv_enabled: true, turboquant_kv_bits: 2.5});
assert.equal(legacy.turboquant_kv_scheme, 'turboquant');
assert.equal(legacy.turboquant_kv_bits, 2.5);
const settings = {turboquant_kv_enabled: true, turboquant_kv_scheme: 'affine4', turboquant_kv_bits: 4};
app.modelSettings = app.buildModelSettingsState({}, settings);
app.profileFields = {universal: [], model_specific: ['turboquant_kv_enabled', 'turboquant_kv_scheme', 'turboquant_kv_bits']};
assert.deepEqual(app.formValuesForProfile(), settings);
for (const model of [{is_paroquant: true}, {config_model_type: 'diffusion_gemma'}]) {
    const state = app.buildModelSettingsState(model, settings);
    assert.equal(state.turboquant_kv_enabled, false);
    assert.equal(state.turboquant_kv_scheme, 'turboquant');
    assert.equal(state.turboquant_kv_bits, 4);
}
// Turning compression off must keep the affine bit width the server validates.
for (const [scheme, bits] of [['affine8', 8], ['affine4', 4], ['turboquant', 4]]) {
    const off = app.buildModelSettingsState({}, {turboquant_kv_enabled: false, turboquant_kv_scheme: scheme, turboquant_kv_bits: 8});
    const payload = app.buildModelSettingsPayload(off);
    assert.equal(payload.turboquant_kv_scheme, scheme);
    assert.equal(payload.turboquant_kv_bits, bits);
}
"""
    result = subprocess.run([node], input=script, cwd=root, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_skip_vision_encoder_is_sent_only_where_the_toggle_shows():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to exercise dashboard state")
    script = """
const assert = require('node:assert/strict');
globalThis.localStorage = {getItem: () => null};
globalThis.window = {t: key => key};
""" + _dashboard_script() + """
const app = dashboard();
for (const supported of [true, false]) {
    app.selectedModel = {skip_vision_encoder_supported: supported};
    app.modelSettings = app.buildModelSettingsState(app.selectedModel, {skip_vision_encoder: true});
    const payload = app.buildModelSettingsPayload(app.modelSettings);
    assert.equal(payload.skip_vision_encoder, supported ? true : undefined);
}
"""
    result = subprocess.run([node], input=script, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_reasoning_effort_has_presets_and_custom_input():
    """Common strings stay convenient while model-specific values remain usable."""
    html = _model_settings_template()

    marker = "<template x-if=\"entry.type === 'reasoning_effort'\">"
    section = html.split(marker, 2)[2].split(
        "<template x-if=\"entry.type === 'enable_thinking'\">", 1
    )[0]

    assert 'x-show="!entry.custom"' in section
    assert 'x-show="entry.custom"' in section
    assert 'x-model="entry.customValue"' in section
    assert 'x-model="entry.custom"' in section
    assert 'x-model="entry.force"' in section
    assert 'class="flex items-center gap-3"' in section
    assert 'placeholder="0.9"' in section
    assert "<datalist" not in section

    assert 'x-for="value in selectedModel?.reasoning_effort_options || []"' in section
    assert ':value="value" x-text="value"' in section
    # x-model runs before x-for adds the options, so each option binds its own selection.
    assert ':selected="value === entry.value"' in section
    assert (
        ':selected="!selectedModel?.reasoning_effort_options?.includes(entry.value)"'
        in section
    )
    assert "!selectedModel?.reasoning_effort_custom && !entry.custom" in section


def test_reasoning_effort_add_guard_covers_custom_entries():
    """A generic custom row cannot duplicate the dedicated effort key."""
    html = _model_settings_template()

    guard = (
        "e.type === 'reasoning_effort' || "
        "(e.type === 'custom' && e.key && e.key.trim() === 'reasoning_effort')"
    )
    assert guard in html


def test_reasoning_effort_reload_restores_preset_or_custom_editor():
    """Stored values must never fall through to a generic custom kwarg row."""
    script = _dashboard_script()

    branch = script.split("} else if (key === 'reasoning_effort') {", 1)[1].split(
        "} else {", 1
    )[0]
    assert "REASONING_EFFORT_PRESETS.has(value)" in branch
    assert "type: 'reasoning_effort'" in branch
    assert "value: isPreset ? value : 'low'" in branch
    assert "custom: !isPreset" in branch
    assert "customValue: isPreset ? '' : String(value)" in branch


def test_model_settings_feature_labels_use_i18n_keys():
    modal_html = _model_settings_template()

    assert "{{ t('modal.model_settings.reasoning_parser') }}" in modal_html
    assert "{{ t('modal.model_settings.specprefill') }}" in modal_html
    assert "{{ t('modal.model_settings.dflash') }}" in modal_html

    assert ">Reasoning Parser</label>" not in modal_html
    assert ">SpecPrefill</span>" not in modal_html
    assert ">DFlash</span>" not in modal_html


def test_dflash_ui_omits_settings_removed_from_the_admin_api():
    """The settings API forbids unknown fields, so a stale key fails every save."""
    html = _model_settings_template()
    script = _dashboard_script()
    removed = (
        "dflash_draft_quant_activation_bits",
        "dflash_max_ctx",
        "dflash_in_memory_cache",
        "dflash_ssd_cache",
        "dflash_draft_sink_size",
    )

    for field in removed:
        assert field not in html
        assert field not in script
    assert 'value="ddtree"' not in html


def test_model_settings_feature_i18n_keys_exist_in_every_locale():
    root = Path(__file__).resolve().parents[1]
    i18n_dir = root / "omlx_web/i18n"
    keys = {
        "modal.model_settings.reasoning_parser",
        "modal.model_settings.specprefill",
        "modal.model_settings.dflash",
        "modal.model_settings.kv_compression",
        "modal.model_settings.kv_compression_hint",
        "modal.model_settings.kv_compression_format",
        "modal.model_settings.kv_compression_turboquant",
        "modal.model_settings.kv_compression_affine4",
        "modal.model_settings.kv_compression_affine4_hint",
        "modal.model_settings.kv_compression_affine8",
        "modal.model_settings.kv_compression_affine8_hint",
        "modal.model_settings.vlm_mtp_compression_conflict",
        "modal.model_settings.qwen_ane",
        "modal.model_settings.qwen_ane_hint",
        "modal.model_settings.qwen_ane_prompt_block",
        "modal.model_settings.qwen_ane_mlp_fraction",
        "modal.model_settings.qwen_ane_mlp_layers",
        "modal.model_settings.qwen_ane_dual",
        "modal.model_settings.qwen_ane_dual_hint",
        "modal.model_settings.qwen_ane_gdn",
        "modal.model_settings.qwen_ane_gdn_hint",
        "modal.model_settings.qwen_ane_gdn_fraction",
        "modal.model_settings.qwen_ane_gdn_layers",
        "modal.model_settings.qwen_ane_tune",
        "modal.model_settings.qwen_ane_tune_hint",
        "modal.model_settings.qwen_ane_tune_start",
        "modal.model_settings.qwen_ane_tune_again",
        "modal.model_settings.qwen_ane_tune_overrides",
        "modal.model_settings.qwen_ane_tune_allow_cpu",
        "modal.model_settings.qwen_ane_tune_allow_cpu_gate",
        "modal.model_settings.qwen_ane_tune_allow_cpu_down",
        "modal.model_settings.qwen_ane_tune_allow_ane_gdn",
        "modal.model_settings.qwen_ane_tune_allow_cpu_gdn",
        "modal.model_settings.qwen_ane_tune_allow_cpu_scheduler",
        "modal.model_settings.qwen_ane_tune_cancel",
        "modal.model_settings.qwen_ane_tune_apply",
        "modal.model_settings.qwen_ane_tune_applying",
        "modal.model_settings.qwen_ane_tune_applied",
        "modal.model_settings.qwen_ane_tune_preparing",
        "modal.model_settings.qwen_ane_tune_test",
        "modal.model_settings.qwen_ane_tune_throughput",
        "modal.model_settings.qwen_ane_tail_padding",
        "modal.model_settings.skip_vision_encoder",
        "modal.model_settings.skip_vision_encoder_hint",
    }

    for locale_path in sorted(i18n_dir.glob("*.json")):
        translations = json.loads(locale_path.read_text())
        missing_keys = keys - translations.keys()
        assert not missing_keys, f"{locale_path.name} is missing {sorted(missing_keys)}"


def test_qwen_ane_model_specific_controls_are_fully_wired():
    html = _model_settings_template()
    script = _dashboard_script()
    fields = {
        "qwen35_ane_prefill_enabled",
        "qwen35_ane_prefill_sequence_length",
        "qwen35_ane_prefill_tail_padding_min_tokens",
        "qwen35_ane_prefill_fraction",
        "qwen35_ane_prefill_max_layers",
        "qwen35_ane_prefill_dual_ane",
        "qwen35_ane_prefill_gdn",
        "qwen35_ane_prefill_gdn_fraction",
        "qwen35_ane_prefill_gdn_max_layers",
    }

    assert "x-if=\"selectedModel?.ane_prefill_backend === 'qwen'\"" in html
    for field in fields:
        assert f"modelSettings.{field}" in html
        assert f"{field}:" in script

    assert 'x-model.number="modelSettings.qwen35_ane_prefill_fraction"' in html
    assert 'x-model.number="modelSettings.qwen35_ane_prefill_gdn_fraction"' in html
    assert 'min="0.05" max="0.90" step="0.005"' in html
    assert 'placeholder="0.53"' in html
    assert 'placeholder="0.5"' in html
    assert "measured optimum" not in html


def test_qwen_ane_numeric_controls_accept_arbitrary_valid_values():
    html = _model_settings_template()
    section = _section(
        html,
        "<!-- Qwen 3.5/3.6/3.8 private ANE/GPU prompt processing -->",
        "<!-- IndexCache (DSA models only) -->",
    )

    for field in (
        "qwen35_ane_prefill_sequence_length",
        "qwen35_ane_prefill_tail_padding_min_tokens",
        "qwen35_ane_prefill_fraction",
        "qwen35_ane_prefill_cpu_fraction",
        "qwen35_ane_prefill_cpu_down_fraction",
        "qwen35_ane_prefill_cpu_gdn_fraction",
        "qwen35_ane_prefill_cpu_threads",
        "qwen35_ane_prefill_gdn_fraction",
    ):
        binding = f'x-model.number="modelSettings.{field}"'
        before, after = section.split(binding, 1)
        assert before.rsplit("<", 1)[-1].startswith("input ")
        assert "</select>" not in after.split(">", 1)[0]

    assert 'min="1024" step="64"' in section
    assert 'min="0" max="64" step="1"' in section


def test_ane_tuner_applies_only_completed_measurements_to_the_original_model():
    html = _model_settings_template()
    script = _dashboard_script()

    assert "startANETuning()" in html
    assert "cancelANETuning()" in html
    assert "applyANETuningRecommendation()" not in html
    assert "qwen35_ane_prefill_enabled && advanced" in html
    assert "aneTuningRecommendationText()" in html
    assert "aneTuning.status?.message" in html
    assert "aneTuningProgressPercent()" in html
    assert "aneTuning.status?.termination_reason" in html
    assert 'x-model="aneTuningOverrides.allowCpu"' in html
    assert 'x-model="aneTuningOverrides.allowAneGdn"' in html
    assert 'x-model="aneTuningOverrides.allowCpuGdn"' in html
    assert "'/admin/api/bench/ane-tune/start'" in script
    assert "/admin/api/bench/ane-tune/${encodeURIComponent(tuningId)}/results" in script
    assert "/admin/api/bench/ane-tune/${encodeURIComponent(tuningId)}/cancel" in script
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to exercise dashboard state")
    check = """
const assert = require('node:assert/strict');
globalThis.localStorage = {getItem: () => null};
globalThis.window = {t: key => key};
const app = dashboard();
const saved = [];
const result = {model_id: 'qwen', recommendation: {enabled: false, processing_tps: 400}};
globalThis.fetch = async (url, options) => {
    if (options?.method === 'PUT') saved.push([url, JSON.parse(options.body)]);
    return {ok: true, json: async () => result};
};
async function finish(status) {
    app.aneTuning = {running: true, tuningId: 'run', modelId: 'qwen'};
    result.status = status;
    await app.pollANETuning();
}
(async () => {
    app.selectedModel = {id: 'qwen'};
    app.modelSettings.qwen35_ane_prefill_enabled = true;
    await finish('cancelled');
    await finish('error');
    result.recommendation.processing_tps = null;
    await finish('completed');
    assert.deepEqual(saved, []);
    assert.equal(app.modelSettings.qwen35_ane_prefill_enabled, true);
    result.recommendation.processing_tps = 400;
    await finish('completed');
    assert.deepEqual(saved, [['/admin/api/models/qwen/settings', {qwen35_ane_prefill_enabled: false}]]);
    assert.equal(app.modelSettings.qwen35_ane_prefill_enabled, false);
    app.selectedModel = {id: 'other'};
    Object.assign(result.recommendation, {enabled: true, causal_pipeline: true,
        dual_ane: true, mlp_fraction: 0.88, gdn_enabled: true, gdn_fraction: 0.375,
        attn_mlp_fraction: 0.88, attn_q_gate: true, sequence_length: 2048});
    await finish('completed');
    assert.equal(saved[1][0], '/admin/api/models/qwen/settings');
    assert.equal(saved[1][1].qwen35_ane_prefill_causal_pipeline, true);
    assert.equal(saved[1][1].qwen35_ane_prefill_attn_q_gate, true);
    assert.equal(saved[1][1].qwen35_ane_prefill_gdn_fraction, 0.375);
    assert.equal(app.modelSettings.qwen35_ane_prefill_enabled, false);
})();
"""
    subprocess.run([node], input=script + check, text=True, check=True)


def test_qwen_ane_arbitrary_inputs_are_validated_before_save():
    script = _dashboard_script()

    assert "validateQwenAneSettings()" in script
    # The messages are localised now, so assert the keys the validator returns
    # rather than the English copy.
    assert "window.t('js.error.ane_prompt_block_multiple')" in script
    assert "window.t('js.error.mlp_ane_cpu_total')" in script
    assert "window.t('js.error.gdn_ane_cpu_total')" in script
    assert "window.t('js.error.cpu_workers_range')" in script
    assert "const qwenAneValidationError = this.validateQwenAneSettings()" in script
    assert "qwen35_ane_prefill_fraction: Number(" in script


def test_qwen_ane_web_defaults_match_configured_profile():
    script = _dashboard_script()
    state = script.split("buildModelSettingsState(model, settings) {", 1)[1].split(
        "_resetPresetApplicableFields()", 1
    )[0]

    assert (
        "qwen35_ane_prefill_sequence_length: s.qwen35_ane_prefill_sequence_length || 2048"
        in state
    )
    assert (
        "qwen35_ane_prefill_fraction: s.qwen35_ane_prefill_fraction ?? model?.ane_prefill_default_fraction ?? 0.53"
        in state
    )
    assert (
        "qwen35_ane_prefill_max_layers: s.qwen35_ane_prefill_max_layers || 64" in state
    )
    assert (
        "qwen35_ane_prefill_dual_ane: s.qwen35_ane_prefill_dual_ane !== false" in state
    )
    assert "qwen35_ane_prefill_gdn: s.qwen35_ane_prefill_gdn !== false" in state
    assert (
        "qwen35_ane_prefill_gdn_fraction: s.qwen35_ane_prefill_gdn_fraction ?? 0.5"
        in state
    )
    assert (
        "qwen35_ane_prefill_gdn_max_layers: s.qwen35_ane_prefill_gdn_max_layers ?? 48"
        in state
    )
    assert (
        "qwen35_ane_prefill_cpu_enabled: s.qwen35_ane_prefill_cpu_enabled || false"
        in state
    )
    assert (
        "qwen35_ane_prefill_cpu_fraction: s.qwen35_ane_prefill_cpu_fraction ?? 0.135"
        in state
    )
    assert (
        "qwen35_ane_prefill_cpu_down_fraction: s.qwen35_ane_prefill_cpu_down_fraction ?? 0"
        in state
    )
    assert (
        "qwen35_ane_prefill_cpu_gdn_fraction: s.qwen35_ane_prefill_cpu_gdn_fraction ?? 0"
        in state
    )
    assert (
        "qwen35_ane_prefill_cpu_threads: s.qwen35_ane_prefill_cpu_threads ?? 8" in state
    )
    assert (
        "qwen35_ane_prefill_cpu_shared_resource: s.qwen35_ane_prefill_cpu_shared_resource !== false"
        in state
    )


def test_js_embedded_translations_escape_apostrophes():
    # A t() value dropped into a single-quoted Alpine JS string breaks the
    # whole expression as soon as a translation contains an apostrophe (or a
    # trailing backslash). Every quoted embed must run the JS-escape replace
    # chain instead of interpolating the raw translation.
    import re

    unsafe = re.findall(r"'\{\{ t\('[a-z_.0-9]+'\) \}\}'", _model_settings_template())
    assert unsafe == []


class _GateFinder(HTMLParser):
    """Collect the x-show gates of the elements around a marker comment."""

    _VOID = {"input", "br", "img", "hr", "meta", "link", "source"}

    def __init__(self, marker: str):
        super().__init__()
        self._marker = marker
        self._stack: list[str] = []
        self.gates: list[str] | None = None

    def handle_starttag(self, tag, attrs):
        if tag not in self._VOID:
            self._stack.append(dict(attrs).get("x-show") or "")

    def handle_endtag(self, tag):
        if tag not in self._VOID:
            self._stack.pop()

    def handle_comment(self, data):
        if self._marker in data:
            self.gates = [gate for gate in self._stack if gate]


def test_embedding_audio_toggle_is_outside_the_llm_only_list():
    """Embedding models hide the LLM list, so the audio toggle has its own gate."""
    html = _model_settings_template()
    finder = _GateFinder("Embedding audio input")
    finder.feed(html)
    assert finder.gates == [
        "{{ ms_llm }} || selectedModel?.embedding_audio_supported"
        " || modelSettings.external_engines.length"
    ]

    section = _section(
        html,
        "<!-- Embedding audio input (EmbeddingGemma 2) -->",
        "<!-- Experimental Features -->",
    )
    assert 'x-show="selectedModel?.embedding_audio_supported"' in section
    assert 'x-show="modelSettings.embedding_audio_enabled"' in section


def test_embedding_context_window_is_in_basic_settings():
    """Embedding requests use max_context_window as their default max_length."""
    basic = _section(
        _model_settings_template(),
        '<section id="ms-basic"',
        "<!-- Generation defaults (LLM/VLM only) -->",
    )
    row = _section(basic, "<!-- Embedding context window -->", "</label>")
    assert "x-show=\"selectedModel?.model_type === 'embedding'\"" in row
    assert 'x-model.number="modelSettings.max_context_window"' in row


def test_a8_prefill_toggle_is_gated_to_supported_models():
    """The kernels only exist for the validated families, so the UI hides them."""
    html = _model_settings_template()
    section = _section(
        html,
        "<!-- INT8-activation (A8) prefill kernels -->",
        "<!-- Memory Saving -->",
    )
    assert 'x-if="showsA8Prefill(selectedModel)"' in section
    assert "modelSettings.a8_prefill_enabled" in section
    assert "modal.model_settings.qwen_oq_a8_quality_badge" in section
    # The detail controls only appear once the feature is on.
    assert 'x-show="modelSettings.a8_prefill_enabled"' in section
    assert "modelSettings.a8_prefill_min_tokens" in section


def test_oq_a8_offers_no_kernel_choice():
    """The tile is not a user-facing choice: the dispatcher picks it per bit
    width from a measured default, so the modal exposes only the toggle and
    the token floor."""
    html = _model_settings_template()
    section = _section(
        html,
        "<!-- INT8-activation (A8) prefill kernels -->",
        "<!-- Memory Saving -->",
    )
    assert "modelSettings.qwen35_oq_a8_variant" not in section


def test_oq_a8_settings_are_registered_in_the_dashboard_script():
    js = _dashboard_script()
    for field in ("a8_prefill_enabled", "a8_prefill_min_tokens"):
        # Profile-field registry, modal defaults, server load, and save payload.
        assert js.count(field) >= 4, field
    assert "validateA8PrefillSettings()" in js
    # The modal has to explain the ANE clash itself rather than let the save
    # come back as a bare 400 with the toggle already flipped.
    validator = js.split("validateA8PrefillSettings()", 1)[1].split("},", 1)[0]
    assert "qwen35_ane_prefill_enabled" in validator
    # The tile must not leak into any of those four places, not even as a
    # hidden default the modal never renders.
    assert "qwen35_oq_a8_variant" not in js


def test_oq_a8_labels_use_i18n_keys():
    html = _model_settings_template()
    assert "{{ t('modal.model_settings.qwen_oq_a8') }}" in html
    assert ">Qwen INT8 Activation Prefill<" not in html


def test_oq_a8_i18n_keys_exist_in_every_locale():
    root = Path(__file__).resolve().parents[1]
    i18n_dir = root / "omlx_web/i18n"
    keys = {
        "modal.model_settings.qwen_oq_a8",
        "modal.model_settings.qwen_oq_a8_hint",
        "modal.model_settings.qwen_oq_a8_min_tokens",
    }
    for path in sorted(i18n_dir.glob("*.json")):
        catalog = json.loads(path.read_text())
        missing = keys - set(catalog)
        assert not missing, f"{path.name} is missing {sorted(missing)}"


def test_profile_api_toggle_state_uses_i18n_keys():
    """Both expose-as-API toggles localise their ON/OFF state.

    The state was hardcoded before the migration; `API` itself stays a Latin
    literal because it is the product's own acronym for an API-addressable
    model, and this PR leaves acronyms untranslated.
    """
    html = _model_settings_template()

    # New-profile form and the inline edit form share the one key pair.
    assert html.count("t('modal.model_settings.profiles.expose_as_model_on')") == 2
    assert html.count("t('modal.model_settings.profiles.expose_as_model_off')") == 2
    assert "'ON'" not in html
    assert "'OFF'" not in html

    assert [line.strip() for line in html.splitlines()].count("API") == 2


def test_profile_api_toggle_i18n_keys_exist_in_every_locale():
    root = Path(__file__).resolve().parents[1]
    i18n_dir = root / "omlx_web/i18n"
    english = {
        "modal.model_settings.profiles.expose_as_model_on": "ON",
        "modal.model_settings.profiles.expose_as_model_off": "OFF",
    }
    for path in sorted(i18n_dir.glob("*.json")):
        catalog = json.loads(path.read_text())
        missing = set(english) - set(catalog)
        assert not missing, f"{path.name} is missing {sorted(missing)}"
        if path.name == "zh.json":
            # Simplified Chinese carries its own labels; untranslated locales
            # keep the English fallback until their own translation lands.
            assert catalog["modal.model_settings.profiles.expose_as_model_on"] == "开"
            assert catalog["modal.model_settings.profiles.expose_as_model_off"] == "关"
            continue
        if path.name == "cs.json":
            # Czech carries its own labels (ZAP/VYP), same exemption as zh.
            assert catalog["modal.model_settings.profiles.expose_as_model_on"] == "ZAP"
            assert catalog["modal.model_settings.profiles.expose_as_model_off"] == "VYP"
            continue
        if path.name == "de.json":
            assert catalog["modal.model_settings.profiles.expose_as_model_on"] == "EIN"
            assert catalog["modal.model_settings.profiles.expose_as_model_off"] == "AUS"
            continue
        for key, value in english.items():
            assert (
                catalog[key] == value
            ), f"{path.name} {key} is not the English fallback"


def test_moe_expert_offload_toggle_blocks_speculative_decoding():
    """Offload is incompatible with speculative verification paths."""
    html = _model_settings_template()
    section = _section(
        html, "<!-- MoE Expert Offload -->", "<!-- KV Cache Compression -->"
    )
    assert "modelSettings.moe_expert_offload_enabled" in section
    assert "modelSettings.moe_expert_offload_resident_percent" in section
    assert ":disabled" in section
    for key in ("mtp_enabled", "vlm_mtp_enabled", "dflash_enabled"):
        assert f"modelSettings.{key}" in section


def test_profile_editor_behavior():
    """Execute the dashboard methods, including async response and edit races."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for dashboard behavior tests")
    script = r"""
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const test = require('node:test');

const source = fs.readFileSync('omlx_web/static/js/dashboard.js', 'utf8');
// The dashboard resolves its copy through window.t, so feed the component the
// shipped English catalog exactly as base.html does; the assertions below then
// read the strings the app really renders.
const catalog = JSON.parse(fs.readFileSync('omlx_web/i18n/en.json', 'utf8'));
function setup(fetch) {
    const context = {
        localStorage: {getItem: () => null},
        THEME_STORAGE_KEY: 'theme', ENHANCED_READABILITY_KEY: 'readability',
        window: {t: key => (catalog[key] !== undefined ? catalog[key] : key)},
        navigator: {language: 'en'}, document: {}, fetch,
    };
    const state = vm.runInNewContext(source + '\n dashboard;', context)();
    state.selectedModel = {id: 'model-a'};
    state.models = [state.selectedModel];
    state.loadProfilesForModel = async () => {};
    return state;
}

test('Template apply uses server identity and effective settings', async () => {
    const requests = [];
    const state = setup(async (url, options) => {
        requests.push([url, options.method]);
        return {ok: true, json: async () => ({settings: {active_profile_name: 'copy-2', temperature: 0.9}})};
    });
    state.profiles = [{name:'coding', settings:{temperature:0.1}}];
    await state.applyTemplateToForm({name:'coding', settings:{temperature:0.2}});
    assert.deepEqual(requests, [['/admin/api/models/model-a/profile-templates/coding/apply', 'POST']]);
    assert.equal(state.activeProfileName, 'copy-2');
    assert.equal(state.modelSettings.temperature, 0.9);
});

test('Failed template application keeps the form and surfaces the error', async () => {
    const state = setup(async () => ({ok:false, status:400, json:async()=>({detail:'Rejected'})}));
    state.modelSettings.temperature = 0.1;
    await state.applyTemplateToForm({name:'coding'});
    assert.equal(state.profileError, 'Rejected');
    assert.equal(state.modelSettings.temperature, 0.1);
});

test('Save as new invokes the corresponding apply action', async () => {
    for (const global of [false, true]) {
        const state = setup(async (url, options) => ({
            ok: true, json: async () => ({[global ? 'template' : 'profile']: JSON.parse(options.body)}),
        }));
        let applied;
        state.loadTemplates = async () => {};
        const apply = global ? 'applyTemplateToForm' : 'applyProfileToForm';
        state[apply] = async profile => { applied = profile; };
        if (global) {
            state.newTemplate = {display_name:'Coding', description:''};
            await state.createTemplate();
        } else {
            state.newProfile = {display_name:'Coding', api_name:'coding', description:''};
            await state.createProfile();
        }
        assert.equal(applied.display_name, 'Coding');
    }
});

test('Focus refresh updates clean forms and preserves edits made while fetching', async () => {
    const state = setup();
    state.showModelSettingsModal = true;
    state._modelSettingsBaseline = JSON.stringify(state.modelSettings);
    let opened = 0;
    state.openModelSettings = async()=>{opened++;};
    state.loadModels = async()=>{};
    await state.refreshOpenModelSettings();
    assert.equal(opened, 1);
    state.loadModels = async()=>{state.modelSettings.temperature = 0.3;};
    await state.refreshOpenModelSettings();
    assert.equal(opened, 1);
    await state.refreshOpenModelSettings();
    assert.equal(state.modelSettings.temperature, 0.3);
    assert.equal(opened, 1);
});

test('Save sends only fields edited since the modal opened', async () => {
    let body;
    const state = setup(async (url, options) => {
        body = JSON.parse(options.body);
        return {ok: true, json: async () => ({})};
    });
    state.loadModels = async () => {};
    state.modelSettings = state.buildModelSettingsState(state.selectedModel, {
        temperature: 0.5, mtp_enabled: true, mtp_adaptive_max_depth: 5,
        chat_template_kwargs: {enable_thinking: false}, forced_ct_kwargs: ['enable_thinking'],
    });
    state._modelSettingsBaseline = JSON.stringify(state.modelSettings);
    state.modelSettings.temperature = 0.9;
    state.modelSettings.ctKwargEntries = [];
    await state.saveModelSettings();
    assert.deepEqual(body, {
        temperature: 0.9, chat_template_kwargs: null, forced_ct_kwargs: null, mtp_fixed_depth: null,
    });
});

test('Apply response cannot replace another model editor', async () => {
    let resolve;
    const state = setup(() => new Promise(r => {resolve=r;}));
    const pending = state.applyTemplateToForm({name:'coding'});
    state.selectedModel = {id:'model-b'};
    state.modelSettings.temperature = 0.4;
    resolve({ok:true, json:async()=>({settings:{temperature:0.9}})});
    await pending;
    assert.equal(state.modelSettings.temperature, 0.4);
});

test('Only a current linked copy marks a global template active', () => {
    const state = setup();
    state.templates = [{name:'coding',settings:{temperature:0.9}}];
    const independent = {name:'coding',settings:{temperature:0.1}};
    const copy = {name:'copy',source_template:'coding',settings:{temperature:0.9}};
    state.profiles = [independent, copy];
    state.activeProfileName = 'coding';
    assert.equal(state.activeTemplateName, null);
    assert.equal(state.visibleModelProfiles.length, 1);
    state.activeProfileName = 'copy';
    assert.equal(state.activeTemplateName, 'coding');
    copy.settings.temperature = 0.2;
    assert.equal(state.activeTemplateName, null);
    assert.equal(state.visibleModelProfiles.length, 2);
    copy.settings.temperature = 0.9;
    copy.expose_as_model = true;
    assert.equal(state.visibleModelProfiles.length, 2);
    state.templates = [];
    assert.equal(state.visibleModelProfiles.length, 2);
});


test('Template matching ignores nested dictionary ordering', () => {
    const state = setup();
    state.templates = [{name:'coding', settings:{chat_template_kwargs:{enable_thinking:true,custom:1}}}];
    const copy = {name:'copy', source_template:'coding', settings:{chat_template_kwargs:{custom:1,enable_thinking:true}}};
    assert.equal(state.matchingProfileTemplate(copy).name, 'coding');
    copy.settings.chat_template_kwargs.custom = 2;
    assert.equal(state.matchingProfileTemplate(copy), null);
});

const settingsHtml = fs.readFileSync('omlx_web/templates/dashboard/_modal_model_settings.html', 'utf8');
function pillClick(scope) {
    const section = settingsHtml.split(scope, 2)[1];
    return section.match(/@click="([^"]+)"/)[1];
}
function clickPill(state, handler, bindings) {
    const names = Object.keys(bindings);
    for (const name of ['loadProfileToForm', 'applyProfileToForm', 'loadTemplateToForm', 'applyTemplateToForm']) {
        if (typeof state[name] === 'function') bindings[name] = state[name].bind(state);
    }
    names.push(...Object.keys(bindings).filter(name => !names.includes(name)));
    const call = new Function(...names, 'return (' + handler + ')');
    return call(...names.map(name => bindings[name]));
}
function draftState(fetch) {
    const state = setup(fetch);
    state.profileFields = {
        universal: ['max_context_window', 'max_tokens', 'temperature', 'top_p'],
        model_specific: ['dflash_enabled'],
    };
    state.selectedModel = {
        id: 'model-a',
        settings: {temperature: 0.3, max_tokens: 1000, dflash_enabled: true, model_alias: 'keep' },
    };
    state.models = [state.selectedModel];
    state.modelSettings = state.buildModelSettingsState(state.selectedModel, state.selectedModel.settings);
    state._modelSettingsBaseline = JSON.stringify(state.modelSettings);
    state.showModelSettingsModal = true;
    state.loadModels = async () => {};
    state.loadTemplates = async () => {};
    return state;
}

test('Profile and template pills load drafts and only Save persists', async () => {
    for (const kind of ['profile', 'template']) {
        const requests = [];
        const state = draftState(async (url, options = {}) => {
            requests.push([url, options.method || 'GET', options.body]);
            if (url.endsWith('/profiles/hot/apply')) {
                return {ok: true, json: async () => ({settings: {temperature: 0.9, active_profile_name: 'hot'}})};
            }
            if (url.endsWith('/profile-templates/coding/apply')) {
                return {ok: true, json: async () => ({settings: {temperature: 0.9, active_profile_name: 'copy-1'}})};
            }
            return {ok: true, json: async () => ({})};
        });
        const profile = {name: 'hot', display_name: 'Hot', settings: {temperature: 0.9}, expose_as_model: true};
        const template = {name: 'coding', display_name: 'Coding', settings: {temperature: 0.9}};
        state.profiles = kind === 'profile' ? [profile] : [];
        state.templates = kind === 'template' ? [template] : [];
        const handler = pillClick(kind === 'profile' ? 'x-for="p in visibleModelProfiles"' : 'x-for="tmpl in templates"');
        const bindings = kind === 'profile' ? {p: profile} : {tmpl: template};
        await clickPill(state, handler, bindings);
        await clickPill(state, handler, bindings);
        assert.deepEqual(requests, []);
        assert.equal(state.modelSettings.temperature, 0.9);
        assert.equal(state.modelSettings.max_tokens, null);
        assert.equal(state.selectedModel.settings.temperature, 0.3);
        assert.equal(state.selectedModel.settings.max_tokens, 1000);
        await state.saveModelSettings();
        assert.equal(requests.length, 1);
        assert.equal(requests[0][1], 'POST');
        assert.ok(requests[0][0].endsWith(kind === 'profile' ? '/profiles/hot/apply' : '/profile-templates/coding/apply'));
        assert.equal(state.selectedModel.settings.temperature, 0.9);
        assert.equal(state.showModelSettingsModal, false);
    }
});

test('Saving an edited profile draft writes the edited settings', async () => {
    const requests = [];
    const state = draftState(async (url, options = {}) => {
        requests.push([url, options.method || 'GET', options.body]);
        return {ok: true, json: async () => ({})};
    });
    const profile = {name: 'hot', display_name: 'Hot', settings: {temperature: 0.9}};
    state.profiles = [profile];
    await clickPill(state, pillClick('x-for="p in visibleModelProfiles"'), {p: profile});
    state.modelSettings.temperature = 0.5;
    await state.saveModelSettings();
    assert.equal(requests.length, 1);
    assert.deepEqual(requests[0].slice(0, 2), ['/admin/api/models/model-a/settings', 'PUT']);
    assert.deepEqual(JSON.parse(requests[0][2]), {max_tokens: null, mtp_fixed_depth: null, temperature: 0.5});
    assert.equal(state.showModelSettingsModal, false);
});
"""
    result = subprocess.run(
        [node, "-e", script],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


DASHBOARD_BLOCK_IDS = (
    "serving_stats",
    "usage_history",
    "active_models",
    "cache_observability",
    "api_endpoints",
    "applications",
    "engine_versions",
)


def test_dashboard_layout_template_contract():
    """Every block renders as a parked GridStack item with a tray pill."""
    from jinja2 import Environment, FileSystemLoader

    root = Path(__file__).resolve().parents[1]
    admin = root / "omlx_web"
    env = Environment(loader=FileSystemLoader(str(admin / "templates")))
    env.globals.update(t=lambda key: key, static=lambda path: path)
    status = env.get_template("dashboard/_status.html").render()
    dashboard = (admin / "templates/dashboard.html").read_text()
    dashboard_js = _dashboard_script()

    for block_id in DASHBOARD_BLOCK_IDS:
        item = (
            f'class="grid-stack-item dash-block dash-block-parked" gs-id="{block_id}"'
        )
        assert status.count(item) == 1, block_id
        assert f"dashRemoveBlock('{block_id}')" in status
        # Alpine directives stay on the wrapper: GridStack clones the pill into
        # <body> while dragging, outside any x-data scope.
        pill = (
            f"""<div class="contents" x-show="!dashPlaced('{block_id}')">\n"""
            '                            <div class="dash-tray-pill grid-stack-item"'
            f' gs-w="12" gs-h="1" gs-min-w="6" data-block="{block_id}">'
        )
        assert pill in status, block_id
        assert f"status.layout.block.{block_id}" in status

    # Only Serving Stats has a tile picker beside its remove button.
    assert status.count('@click="dashTilePickerOpen = !dashTilePickerOpen"') == 1
    serving = status.split('gs-id="serving_stats"', 1)[1].split("dash-block-body")[0]
    assert "dashTilePickerOpen = !dashTilePickerOpen" in serving

    assert "css/gridstack.min.css" in dashboard
    assert "js/gridstack-all.js" in dashboard
    assert "js/dashboard_layout.js" in dashboard
    assert "dashboardWidthClass : 'max-w-7xl'" in dashboard
    assert 'class="max-w-7xl mx-auto px-4' not in dashboard

    assert "ui_dashboard_layout" in dashboard_js
    assert "columnMax: lib.COLUMNS" in dashboard_js

    locales = sorted((admin / "i18n").glob("*.json"))
    assert locales
    keys = [
        "status.layout.customize",
        "status.layout.width_full",
        "status.layout.save",
        "status.layout.tiles",
        "status.stat.generated_tokens",
        *[f"status.layout.block.{block_id}" for block_id in DASHBOARD_BLOCK_IDS],
    ]
    for locale in locales:
        data = json.loads(locale.read_text(encoding="utf-8"))
        for key in keys:
            assert key in data, f"{locale.name} missing {key}"


def test_dashboard_layout_normalizer():
    """dashboard_layout.js clamps hand-edited layouts to the grid contract."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for dashboard layout tests")
    script = r"""
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');

const source = fs.readFileSync('omlx_web/static/js/dashboard_layout.js', 'utf8');
const context = { window: {} };
vm.runInNewContext(source, context);
const lib = context.window.DashboardLayout;
// Objects built inside the vm realm have a different Object.prototype, so
// strict deepEqual rejects them; compare plain JSON copies instead.
const plain = value => JSON.parse(JSON.stringify(value));

assert.equal(lib.COLUMNS, 24);
assert.equal(lib.MIN_W, 6);
const def = lib.defaultLayout();
assert.equal(def.blocks.length, 7);
assert.ok(def.blocks.every((b, i) => b.x === 0 && b.y === i && b.w === 24));
assert.deepEqual(plain(lib.normalizeLayout(null)), plain(def));
assert.deepEqual(plain(lib.normalizeLayout({ blocks: 'nope' })), plain(def));

const messy = lib.normalizeLayout({
    width: 'huge',
    blocks: [
        { id: 'serving_stats', x: 20, y: '3', w: 12 },   // x clamped to 12
        { id: 'unknown', x: 0, y: 0, w: 24 },            // dropped
        { id: 'serving_stats', x: 0, y: 0, w: 24 },      // duplicate dropped
        { id: 'engine_versions', x: 0, y: -4, w: 2 },    // w -> 6, y -> 0
        { id: 'applications', x: 0, y: 1, w: 99 },       // w -> 24
    ],
});
assert.equal(messy.width, 'default');
assert.deepEqual(plain(messy.blocks), [
    { id: 'serving_stats', x: 12, y: 3, w: 12 },
    { id: 'engine_versions', x: 0, y: 0, w: 6 },
    { id: 'applications', x: 0, y: 1, w: 24 },
]);
assert.deepEqual(plain(lib.normalizeLayout({ width: 'full', blocks: [] }).blocks), []);

const defaultTiles = ['requests', 'prefill_tokens', 'cached_tokens', 'cache_efficiency'];
assert.deepEqual(plain(def.serving_stats_tiles), defaultTiles);
assert.deepEqual(plain(messy.serving_stats_tiles), defaultTiles);
const tiles = raw => plain(lib.normalizeLayout({ blocks: [], serving_stats_tiles: raw }).serving_stats_tiles);
assert.deepEqual(tiles(['generated_tokens', 'bogus', 'requests', 'generated_tokens']),
                 ['generated_tokens', 'requests']);
assert.deepEqual(tiles([...lib.SERVING_TILE_IDS].reverse()),
                 ['generated_tokens', 'cache_efficiency', 'cached_tokens', 'prefill_tokens']);
assert.deepEqual(tiles([]), defaultTiles);
assert.deepEqual(tiles('requests'), defaultTiles);

assert.equal(lib.widthClass('wide'), 'max-w-[90rem]');
assert.equal(lib.widthClass('bogus'), 'max-w-7xl');
"""
    result = subprocess.run(
        [node, "-e", script],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_dashboard_serving_tile_picker():
    """The tile picker keeps 1-4 tiles and its drag order drives the stat tiles."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for dashboard layout tests")
    script = r"""
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');

const context = {
    localStorage: { getItem: () => null },
    window: { t: key => key },
    document: { documentElement: { lang: 'en' } },
};
vm.createContext(context);
vm.runInContext(fs.readFileSync('omlx_web/static/js/dashboard_layout.js', 'utf8'), context);
context.DashboardLayout = context.window.DashboardLayout;
vm.runInContext(fs.readFileSync('omlx_web/static/js/count_format.js', 'utf8'), context);
vm.runInContext(fs.readFileSync('omlx_web/static/js/dashboard.js', 'utf8'), context);
const app = context.dashboard();
const plain = value => JSON.parse(JSON.stringify(value));
const ids = () => plain(app.servingStatTiles.map(tile => tile.id));

app.dashLayout = context.DashboardLayout.defaultLayout();
assert.deepEqual(ids(), ['requests', 'prefill_tokens', 'cached_tokens', 'cache_efficiency']);
assert.equal(app.servingStatGridClass, 'grid-cols-2 lg:grid-cols-4');

app.dashEditing = true;
app.dashDraft = { width: 'default', ...app._dashServingTileDraft(app.dashLayout.serving_stats_tiles) };
assert.deepEqual(plain(app.dashDraft.servingTileOrder),
                 ['requests', 'prefill_tokens', 'cached_tokens', 'cache_efficiency', 'generated_tokens']);

// Four selected: the fifth is locked until one is cleared.
assert.equal(app.dashTileLocked('generated_tokens'), true);
app.toggleDashTile('generated_tokens');
assert.equal(app.dashTileChecked('generated_tokens'), false);
app.toggleDashTile('cached_tokens');
assert.equal(app.servingStatGridClass, 'grid-cols-2 lg:grid-cols-3');
app.toggleDashTile('generated_tokens');
assert.deepEqual(ids(), ['requests', 'prefill_tokens', 'cache_efficiency', 'generated_tokens']);

// Drag generated_tokens to the top, then requests down past cache_efficiency.
app.dashTileDragStart('generated_tokens', {});
app.dashTileDragOver('requests');
app.dashTileDragEnd();
app.dashTileDragStart('requests', {});
app.dashTileDragOver('prefill_tokens');
app.dashTileDragOver('cached_tokens');
app.dashTileDragOver('cache_efficiency');
app.dashTileDragEnd();
assert.deepEqual(plain(app.dashDraft.servingTileOrder),
                 ['generated_tokens', 'prefill_tokens', 'cached_tokens', 'cache_efficiency', 'requests']);
assert.deepEqual(ids(), ['generated_tokens', 'prefill_tokens', 'cache_efficiency', 'requests']);
assert.equal(app.dashTileDragId, null);

// The last selected tile cannot be cleared.
['generated_tokens', 'prefill_tokens', 'cache_efficiency'].forEach(id => app.toggleDashTile(id));
assert.deepEqual(ids(), ['requests']);
assert.equal(app.dashTileLocked('requests'), true);
app.toggleDashTile('requests');
assert.deepEqual(ids(), ['requests']);
assert.equal(app.servingStatGridClass, 'grid-cols-1');

// Values follow the stats scope.
app.toggleDashTile('generated_tokens');
app.toggleDashTile('cache_efficiency');
app.stats = { ...app.stats, total_completion_tokens: 1234, cache_efficiency: 50 };
app.alltimeStats = { ...app.alltimeStats, total_completion_tokens: 104166321 };
const tile = id => app.servingStatTiles.find(t => t.id === id);
assert.equal(tile('generated_tokens').value, app.formatNumber(1234));
assert.equal(tile('generated_tokens').label, 'status.stat.generated_tokens');
assert.equal(tile('cache_efficiency').value, '50.0');
assert.equal(tile('cache_efficiency').unit, '%');
app.statsScope = 'alltime';
assert.equal(tile('generated_tokens').value, app.formatNumber(104166321));

// Exact digits skip every compact unit.
app.statsNumberScale = 'exact';
assert.equal(tile('generated_tokens').value, '104,166,321');
app.statsScope = 'session';
assert.equal(tile('generated_tokens').value, '1,234');
assert.equal(tile('cache_efficiency').value, '50.0');

// The picker persists the choice and reflects it in the segmented control.
app.statsNumberScale = 'compact';
app.setStatsNumberScale('exact');
assert.equal(context.window.omlxCount.scale(), 'exact');
assert.equal(app.statsNumberScale, 'exact');
"""
    result = subprocess.run(
        [node, "-e", script],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_model_settings_header_wraps_only_below_sm():
    header = _section(_model_settings_template(), "<!-- Title bar;", "</h4>")
    actions = _section(
        _model_settings_template(), "</h4>", '<i data-lucide="x"'
    )
    assert "max-sm:flex-wrap" in header
    assert "flex-shrink-0 max-sm:flex-shrink" in actions
    assert "max-sm:justify-end max-sm:ml-auto" in actions
    assert "max-sm:absolute max-sm:right-2" in actions


def test_gpu_power_limit_row_follows_thinking_budget():
    html = _model_settings_template()
    after_budget = _section(
        html, "<!-- Thinking Budget -->", "<!-- Limit Tool Result Tokens -->"
    )
    row = after_budget.split("<!-- GPU Power Limit -->", 1)[1]
    assert 'x-model.number="modelSettings.gpu_power_limit_w"' in row
    assert 'min="2"' in row
    # Unsupported GPUs can still turn an existing limit off.
    assert (
        ':disabled="!modelSettings.gpu_power_limit_supported'
        ' && !modelSettings.enableGpuPowerLimit"'
    ) in row

    js = _dashboard_script()
    # Profile serialization, preset apply, server load, and save payload.
    assert js.count("gpu_power_limit_w") >= 4
    # Off sends 0, which the server stores as no limit.
    payload = js.split("gpu_power_limit_w: ms.enableGpuPowerLimit", 1)[1]
    assert payload.split("\n", 3)[2].strip() == ": 0,"
    # Out-of-range values get the range message instead of a raw 422 list.
    save = js.split("async saveModelSettings()", 1)[1].split("async ", 1)[0]
    assert "this.validateGpuPowerLimit()" in save


def test_speed_benches_say_the_gpu_power_limit_does_not_apply():
    root = Path(__file__).resolve().parents[1] / "omlx_web/templates/dashboard"
    for name in ("_bench.html", "_bench_context.html"):
        html = (root / name).read_text()
        assert "bench.config.gpu_power_limit_note" in html, name


def test_reranker_context_window_is_in_basic_settings():
    """Reranker requests use max_context_window as their default max_length,
    the same knob embeddings already expose."""
    basic = _section(
        _model_settings_template(),
        '<section id="ms-basic"',
        "<!-- Generation defaults (LLM/VLM only) -->",
    )
    row = _section(basic, "<!-- Reranker context window -->", "</label>")
    assert "x-show=\"selectedModel?.model_type === 'reranker'\"" in row
    assert 'x-model.number="modelSettings.max_context_window"' in row
    assert "t('modal.model_settings.reranker_context_window_hint')" in row


def test_reranker_context_window_i18n_key_exists_in_every_locale():
    root = Path(__file__).resolve().parents[1]
    i18n_dir = root / "omlx_web/i18n"
    key = "modal.model_settings.reranker_context_window_hint"
    for path in sorted(i18n_dir.glob("*.json")):
        catalog = json.loads(path.read_text())
        assert key in catalog, f"{path.name} is missing {key}"
