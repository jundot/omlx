# SPDX-License-Identifier: Apache-2.0
"""Looped-Qwen4 recurrent-depth sidecar loader and bridge modules.

Loads the 22.8 MB sidecar (Looped-Qwen4-35B-A3B, HF sliderforthewin) and
applies cross-pass bridges (HCWorkspaceEntry + HCCrossPassMixer) to a stock
Qwen4ExpModel. The sidecar contains only low-rank bridges (rank=128 on the
8192-dim residual stream) and per-stream F32 gates — no new attention/MLP
tensors, no Metal kernels needed.

Sidecar format: ``mlx_serve_looped_qwen4_exp_v1`` (JSON manifest + safetensors).
Tensor layout (verified against omlx-1 staging, 2026-12-06):
  - workspace_entry.entry_a_t [16384, 128] BF16  (low-rank blender, concat input)
  - workspace_entry.entry_b_t [128, 8192] BF16
  - workspace_entry.norm_a/norm_s.weight [4, 2048] F32  (per-stream RMS)
  - pass.N.workspace_entry.{gm, gm_tanh, gs_tanh} [4, 2048] F32
  - mixer.L.{mix_a_t [8192, 128], mix_b_t [128, 8192], norm.weight [4, 2048]}
  - pass.N.mixer.L.{gamma, gamma_tanh, one_plus_dkappa, one_plus_dkappa_tanh} [4, 2048] F32
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn

logger = logging.getLogger(__name__)

SIDECAR_FORMAT = "mlx_serve_looped_qwen4_exp_v1"


class HCWorkspaceEntry(nn.Module):
    """Blender that merges the previous-pass hidden state into the current pass.

    Math (from SUSHI_QWEN4_35B.md §3, delta_rms_match=True):
      acc = entry_a @ x_concat  (low-rank projection, x_concat = [anchor, prev_state])
      acc_hat = rms_match(acc, target_stream)
      out = mixed + tanh(gm) * acc_hat
    """

    def __init__(self, hc_count: int, hidden_size: int, rank: int = 128):
        super().__init__()
        self.hc_count = hc_count
        self.hidden_size = hidden_size
        self.rank = rank
        residual_width = hc_count * hidden_size  # 8192
        # Low-rank projection: input is concat of two residual_width vectors = 16384
        self.entry_a = nn.Linear(2 * residual_width, rank, bias=False, dtype=mx.bfloat16)
        self.entry_b = nn.Linear(rank, residual_width, bias=False, dtype=mx.bfloat16)
        # Per-stream RMS norms (F32)
        self.norm_a = nn.RMSNorm(hidden_size, eps=1e-6)
        self.norm_s = nn.RMSNorm(hidden_size, eps=1e-6)
        # Per-pass gates (F32, shape [hc_count, hidden_size] = [4, 2048])
        self.gm = mx.zeros((hc_count, hidden_size), dtype=mx.float32)
        self.gs_tanh = mx.zeros((hc_count, hidden_size), dtype=mx.float32)

    def load_weights(self, weights: dict[str, mx.array]):
        for key, value in weights.items():
            if key == "entry_a_t":
                self.entry_a.weight = value.T  # [rank, 2*width]
            elif key == "entry_b_t":
                self.entry_b.weight = value.T  # [width, rank]
            elif key == "norm_a.weight":
                self.norm_a.weight = value
            elif key == "norm_s.weight":
                self.norm_s.weight = value
            elif key.startswith("pass."):
                pass  # handled externally per-pass
            else:
                logger.warning("Unknown workspace_entry key: %s", key)

    def __call__(
        self,
        anchor: mx.array,
        prev_state: mx.array,
        gate_gm: mx.array | None = None,
        gate_gs: mx.array | None = None,
    ) -> mx.array:
        """Blend prev_state into anchor. Returns merged hidden state."""
        # anchor, prev_state: [batch, rows, hc_count, hidden_size]
        batch, rows = anchor.shape[:2]
        # Flatten to [batch*rows, hc_count*hidden_size]
        a_flat = anchor.reshape(batch * rows, -1)
        s_flat = prev_state.reshape(batch * rows, -1)
        x_concat = mx.concatenate([a_flat, s_flat], axis=-1)  # [B, 16384]
        # Low-rank projection
        acc = self.entry_b(self.entry_a(x_concat))  # [B, 8192]
        # RMS-match per stream
        acc_streams = acc.reshape(batch * rows, self.hc_count, self.hidden_size)
        a_streams = anchor.reshape(batch * rows, self.hc_count, self.hidden_size)
        # rms_match: scale acc to match target stream RMS
        acc_rms = mx.sqrt(mx.mean(acc_streams ** 2, axis=-1, keepdims=True) + 1e-6)
        target_rms = mx.sqrt(mx.mean(a_streams ** 2, axis=-1, keepdims=True) + 1e-6)
        acc_matched = acc_streams * (target_rms / acc_rms)
        # Apply tanh gate
        gm = gate_gm if gate_gm is not None else self.gm
        gated = mx.tanh(gm) * acc_matched
        # Merge back
        merged = a_streams + gated.reshape(batch * rows, -1)
        return merged.reshape(batch, rows, self.hc_count, self.hidden_size)


class HCCrossPassMixer(nn.Module):
    """Cross-pass mixer at a specific layer (L15/19/23/27).

    Math (from SUSHI_QWEN4_35B.md §3, delta_rms_match=True):
      acc = mix_a @ x  (low-rank projection)
      acc_hat = rms_match(acc, x)
      out = (1 + tanh(dkappa)) * x + tanh(gamma) * acc_hat
    """

    def __init__(self, hc_count: int, hidden_size: int, rank: int = 128):
        super().__init__()
        self.hc_count = hc_count
        self.hidden_size = hidden_size
        self.rank = rank
        residual_width = hc_count * hidden_size
        self.mix_a = nn.Linear(residual_width, rank, bias=False, dtype=mx.bfloat16)
        self.mix_b = nn.Linear(rank, residual_width, bias=False, dtype=mx.bfloat16)
        self.norm = nn.RMSNorm(hidden_size, eps=1e-6)
        # Per-pass gates
        self.gamma = mx.zeros((hc_count, hidden_size), dtype=mx.float32)
        self.one_plus_dkappa = mx.ones((hc_count, hidden_size), dtype=mx.float32)

    def load_weights(self, weights: dict[str, mx.array]):
        for key, value in weights.items():
            if key == "mix_a_t":
                self.mix_a.weight = value.T
            elif key == "mix_b_t":
                self.mix_b.weight = value.T
            elif key == "norm.weight":
                self.norm.weight = value
            elif key.startswith("pass."):
                pass  # handled externally per-pass
            else:
                logger.warning("Unknown mixer key: %s", key)

    def __call__(
        self,
        x: mx.array,
        gate_gamma: mx.array | None = None,
        gate_dkappa: mx.array | None = None,
    ) -> mx.array:
        """Mix previous-pass info into current hidden state."""
        batch, rows = x.shape[:2]
        x_flat = x.reshape(batch * rows, -1)  # [B, 8192]
        # Low-rank projection
        acc = self.mix_b(self.mix_a(x_flat))  # [B, 8192]
        # RMS-match
        acc_streams = acc.reshape(batch * rows, self.hc_count, self.hidden_size)
        x_streams = x.reshape(batch * rows, self.hc_count, self.hidden_size)
        acc_rms = mx.sqrt(mx.mean(acc_streams ** 2, axis=-1, keepdims=True) + 1e-6)
        x_rms = mx.sqrt(mx.mean(x_streams ** 2, axis=-1, keepdims=True) + 1e-6)
        acc_matched = acc_streams * (x_rms / acc_rms)
        # Apply gates
        gamma = gate_gamma if gate_gamma is not None else self.gamma
        dkappa = gate_dkappa if gate_dkappa is not None else self.one_plus_dkappa
        out = (1 + mx.tanh(dkappa - 1)) * x_streams + mx.tanh(gamma) * acc_matched
        return out.reshape(batch, rows, self.hc_count, self.hidden_size)


class LoopBridge(nn.Module):
    """Container for all loop bridges: workspace entry + per-layer mixers."""

    def __init__(self, config: Any, manifest: dict):
        super().__init__()
        self.core_start = manifest["core_start"]
        self.core_end = manifest["core_end"]
        self.num_passes = manifest.get("num_passes", manifest.get("max_trained_passes", 3))
        self.mixer_layers = manifest.get("mixer_layers", [15, 19, 23, 27])
        self.s_hat_mode = manifest.get("s_hat_mode", "rms_match")
        self.delta_rms_match = manifest.get("delta_rms_match", True)

        hc_count = config.hc_count
        hidden_size = config.hidden_size

        self.workspace_entry = HCWorkspaceEntry(hc_count, hidden_size)
        self.mixers = {
            layer_idx: HCCrossPassMixer(hc_count, hidden_size)
            for layer_idx in self.mixer_layers
        }
        # Per-pass gates (loaded from sidecar)
        self._pass_gates: dict[int, dict] = {}

    def load_sidecar(self, safetensors_path: str | Path):
        """Load sidecar weights into bridges."""
        import mlx.core as mx

        weights = mx.load(str(safetensors_path))
        # Workspace entry weights
        we_weights = {
            k: v for k, v in weights.items()
            if k.startswith("workspace_entry.") and not k.startswith("pass.")
        }
        we_clean = {k.replace("workspace_entry.", ""): v for k, v in we_weights.items()}
        self.workspace_entry.load_weights(we_clean)

        # Mixer weights (per-layer, non-pass)
        for layer_idx, mixer in self.mixers.items():
            mixer_weights = {
                k: v for k, v in weights.items()
                if k.startswith(f"mixer.{layer_idx}.") and not k.startswith("pass.")
            }
            mixer_clean = {k.replace(f"mixer.{layer_idx}.", ""): v for k, v in mixer_weights.items()}
            mixer.load_weights(mixer_clean)

        # Per-pass gates
        for pass_idx in range(1, self.num_passes):
            prefix = f"pass.{pass_idx}."
            pass_gates = {}
            for k, v in weights.items():
                if k.startswith(prefix):
                    # e.g. pass.1.workspace_entry.gm -> workspace_entry.gm
                    # e.g. pass.1.mixer.15.gamma -> mixer.15.gamma
                    clean_key = k[len(prefix):]
                    pass_gates[clean_key] = v
            self._pass_gates[pass_idx] = pass_gates

        logger.info(
            "Loaded loop sidecar: %d tensors, T=%d, core [%d, %d)",
            len(weights), self.num_passes, self.core_start, self.core_end,
        )

    def apply_workspace_entry(
        self, anchor: mx.array, prev_state: mx.array, pass_idx: int
    ) -> mx.array:
        """Apply workspace entry blending for a given pass."""
        gates = self._pass_gates.get(pass_idx, {})
        gm = gates.get("workspace_entry.gm")
        gs = gates.get("workspace_entry.gs_tanh")
        return self.workspace_entry(anchor, prev_state, gate_gm=gm, gate_gs=gs)

    def apply_mixer(
        self, x: mx.array, layer_idx: int, pass_idx: int
    ) -> mx.array:
        """Apply cross-pass mixer at a given layer for a given pass."""
        mixer = self.mixers.get(layer_idx)
        if mixer is None:
            return x
        gates = self._pass_gates.get(pass_idx, {})
        gamma = gates.get(f"mixer.{layer_idx}.gamma")
        dkappa = gates.get(f"mixer.{layer_idx}.one_plus_dkappa")
        return mixer(x, gate_gamma=gamma, gate_dkappa=dkappa)

    def layer_schedule(self) -> list[tuple[int, int]]:
        """Return (layer_idx, pass_idx) for every layer visit in execution order.

        Prelude [0, core_start): single pass.
        Core [core_start, core_end): num_passes visits each.
        Coda [core_end, num_layers): single pass.
        """
        schedule = []
        # Prelude
        for i in range(self.core_start):
            schedule.append((i, 0))
        # Core (looped)
        for pass_idx in range(self.num_passes):
            for i in range(self.core_start, self.core_end):
                schedule.append((i, pass_idx))
        # Coda
        for i in range(self.core_end, self._num_layers):
            schedule.append((i, 0))
        return schedule

    def set_num_layers(self, n: int):
        self._num_layers = n


def load_loop_bridge(model_path: str | Path, config: Any) -> LoopBridge | None:
    """Detect and load a loop sidecar for the given model path.

    Returns None if no sidecar is found (stock single-pass behaviour).
    """
    from .language import configure_loop_runtime

    runtime = configure_loop_runtime(model_path)
    if runtime is None:
        return None

    manifest = runtime["manifest"]
    bridge = LoopBridge(config, manifest)
    bridge.set_num_layers(config.num_hidden_layers)
    bridge.load_sidecar(runtime["safetensors_path"])
    return bridge
