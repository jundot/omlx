# SPDX-License-Identifier: Apache-2.0
"""Tensor names of a Mistral Large 5 release and where the runtime keeps them."""

import re

SUBLAYER = re.compile(r"layers\.(\d+)\.(.+)")
FUSED_PART = re.compile(
    r"attention\.(wq|wk|wv|wo_gate|w_decay|w_beta|[qkv]_conv1d)\.weight"
)
_CONNECTION = re.compile(
    r"(attention|ffn|shortcut_moe)"
    r"(?:_connection\.(?:reader|writer|writer\.discount)|_reader)\."
    r"(read|write|retention)_logit"
)
_WIDE_RESIDUALS = {
    "attention": "attention_wide_residual",
    "ffn": "ffn_wide_residual",
    "shortcut_moe": "mlp.shortcut_wide_residual",
}
_RENAMES = (
    ("attention_norm.", "input_layernorm."),
    ("ffn_norm.", "post_attention_layernorm."),
    ("shortcut_moe_pre_norm.", "mlp.shortcut_norm."),
    ("attention.decay.", "self_attn."),
    ("attention.wo.", "self_attn.o_proj."),
    ("attention.", "self_attn."),
    ("ffn.ffn.", "mlp."),
    ("gate.", "mlp.gate."),
    ("routed_expert_", "mlp.routed_expert_"),
    ("shared_experts.", "mlp.shared_experts."),
    ("router_biases", "mlp.router_biases"),
)
GDP_FUSIONS = (
    ("wqkv_gate", ("wq", "wk", "wv", "wo_gate")),
    ("w_decay_beta", ("w_decay", "w_beta")),
    ("conv1d", ("q_conv1d", "k_conv1d", "v_conv1d")),
)
MQA_FUSIONS = (("qkv_proj", ("wq", "wk", "wv")),)


def rename(rest):
    match = _CONNECTION.fullmatch(rest)
    if match:
        return f"{_WIDE_RESIDUALS[match[1]]}.{match[2]}_logit"
    for old, new in _RENAMES:
        if rest.startswith(old):
            return new + rest[len(old) :]
    raise ValueError(f"Unmapped Mistral Large 5 tensor: {rest}")
