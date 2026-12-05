// SPDX-License-Identifier: Apache-2.0
const fs = require('fs');
const vm = require('vm');
const assert = require('assert/strict');
const path = require('path');
const context = {localStorage: {getItem: () => null}, window: {t: k => k}, console};
vm.createContext(context);
vm.runInContext(fs.readFileSync(path.join(__dirname, '../omlx_web/static/js/dashboard.js'), 'utf8'), context);
(async () => {
    // A refused adapter used to render as "id · 0 B" and read as a failed download; it must name the refusal.
    const app = context.dashboard();
    assert.equal(app.loraAdapterLabel({id: 'my-lora', problem: 'targets MoE experts', rank: 0, size_formatted: '0 B'}),
        'my-lora · modal.model_settings.lora_adapter_unsupported');
    assert.equal(app.loraAdapterLabel({id: 'my-lora', rank: 8, size_formatted: '1.2 MB'}),
        'my-lora · r8 · 1.2 MB');
})().catch(error => { console.error(error); process.exitCode = 1; });
