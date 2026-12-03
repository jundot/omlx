# SPDX-License-Identifier: Apache-2.0
"""Opt-in real-checkpoint coverage for the Looped Qwen4-Exp adapter.

The test never downloads weights. Point it at the local ``alesha-pro``
checkpoint directory holding ``ckpt_final.json`` and ``ckpt_final.safetensors``
to classify the published header, stage every pair, and measure every staged
slice against the projection it lands in::

    OMLX_QWEN4_LOOP_ADAPTER_PATH=/absolute/path/to/Looped-Qwen3.8-Flash-Next \\
        pytest tests/integration/test_qwen4_loop_real_adapter.py -m slow -q

The layer stand-in below carries the published projection widths, so a pair
whose slice is wider than the projection it writes is refused here rather than
at the first GPU forward. It builds no model and needs no GPU.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

pytest.importorskip("mlx.core")

from mlx import nn

from omlx.patches.qwen4_loop.loader import load_loop_config, read_safetensors_header
from omlx.patches.qwen4_loop.mapping import classify_header

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        os.environ.get("OMLX_QWEN4_LOOP_ADAPTER_PATH") is None,
        reason="Set OMLX_QWEN4_LOOP_ADAPTER_PATH to run this real-checkpoint test.",
    ),
]

_ENV_VAR = "OMLX_QWEN4_LOOP_ADAPTER_PATH"

GDN_PROJECTION_NAMES = ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj")
ATTENTION_PROJECTION_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj")
EXPERT_PROJECTION_NAMES = ("gate_proj", "up_proj", "down_proj")

# The published projection widths, as (reads, emits), which is nn.Linear's
# weight.shape reversed. Both mixer-output LoRAs read the packed mixer region
# but emit the stream: addLoraSlice passes geometry_.hiddenSize as outWidth for
# gdnOut and for attnO, so out_proj and o_proj both emit 2560.
PROJECTION_WIDTHS = {
    "in_proj_qkv": (2560, 10240),
    "in_proj_z": (2560, 6144),
    "in_proj_a": (2560, 48),
    "in_proj_b": (2560, 48),
    "out_proj": (6144, 2560),
    "q_proj": (2560, 12288),
    "k_proj": (2560, 512),
    "v_proj": (2560, 512),
    "o_proj": (6144, 2560),
    "gate": (2560, 512),
    "gate_proj": (2560, 640),
    "up_proj": (2560, 640),
    "down_proj": (640, 2560),
}


@pytest.fixture(scope="module")
def adapter_checkpoint() -> Path:
    checkpoint = Path(os.environ[_ENV_VAR]).expanduser()
    for name in ("ckpt_final.json", "ckpt_final.safetensors"):
        if not (checkpoint / name).is_file():
            pytest.skip(f"{name} not found at {checkpoint}")
    return checkpoint


def test_the_published_header_classifies_every_layer(adapter_checkpoint: Path):
    config = load_loop_config(adapter_checkpoint / "ckpt_final.json")
    header = read_safetensors_header(adapter_checkpoint / "ckpt_final.safetensors")
    spec = classify_header(header, config)
    spec.has_all(header)
    assert len(spec.core_loras) == config.core_end - config.core_start
    assert len(spec.coda_loras) == config.coda_lora_layers


def test_every_published_pair_fits_the_projection_it_lands_in(adapter_checkpoint: Path):
    from omlx.patches.qwen4_loop.lora_patch import check_slot_widths, slice_width
    from omlx.patches.qwen4_loop.materialize import build_adapter_weights

    config = load_loop_config(adapter_checkpoint / "ckpt_final.json")
    header = read_safetensors_header(adapter_checkpoint / "ckpt_final.safetensors")
    spec = classify_header(header, config)
    weights = build_adapter_weights(
        adapter_checkpoint / "ckpt_final.safetensors", config
    )
    groups = [
        *zip(spec.core_layer_prefixes, weights.core_loras.values()),
        *zip(spec.coda_layer_prefixes, weights.coda_loras.values()),
    ]
    assert sum(len(group) for _, group in groups) == 210
    for layer_prefix, group in groups:
        # Which mixer family a layer carries is a fact about the checkpoint, so
        # the header picks the layer instead of a layer-index rule.
        layer = _layer_for(header, layer_prefix)
        for key, pair in group.items():
            reads, emits = PROJECTION_WIDTHS[key.rsplit(".", 1)[-1]]
            assert pair.lora_a.shape[1] == reads
            assert slice_width(pair) == emits
        # The slice has to fit, which is what the load path enforces too.
        check_slot_widths(layer, group)


def _layer_for(header: dict, layer_prefix: str) -> nn.Module:
    """The layer a LoRA group lands in, decided by what that layer stores."""
    is_gdn = f"{layer_prefix}linear_attn.in_proj_qkv.lora_a" in header
    return _GDN_LAYER if is_gdn else _ATTENTION_LAYER


def _projection(name: str) -> nn.Linear:
    reads, emits = PROJECTION_WIDTHS[name]
    return nn.Linear(reads, emits, bias=False)


class _Mix(nn.Module):
    """The five GDN projections, at the published widths."""

    def __init__(self) -> None:
        super().__init__()
        for name in GDN_PROJECTION_NAMES:
            setattr(self, name, _projection(name))


class _Attention(nn.Module):
    """The four full-attention projections, at the published widths."""

    def __init__(self) -> None:
        super().__init__()
        for name in ATTENTION_PROJECTION_NAMES:
            setattr(self, name, _projection(name))


class _SharedExpert(nn.Module):
    """The shared expert's three projections, at the published widths."""

    def __init__(self) -> None:
        super().__init__()
        for name in EXPERT_PROJECTION_NAMES:
            setattr(self, name, _projection(name))


class _MoE(nn.Module):
    """The routed router and the shared expert, at the published widths."""

    def __init__(self) -> None:
        super().__init__()
        self.gate = _projection("gate")
        self.shared_expert = _SharedExpert()


class _Layer(nn.Module):
    """A qwen4_exp layer at the published widths, minus the trunk's own math."""

    def __init__(self, *, is_linear: bool) -> None:
        super().__init__()
        self.is_linear = is_linear
        self.linear_attn = _Mix()
        self.self_attn = _Attention()
        self.mlp = _MoE()


_GDN_LAYER = _Layer(is_linear=True)
_ATTENTION_LAYER = _Layer(is_linear=False)
