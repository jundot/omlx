# SPDX-License-Identifier: Apache-2.0
"""Given a Looped-Qwen3.8 checkpoint, When the loader parses its config and
reads its safetensors header, Then the loop parameters and tensor shapes come
out as the files state — with no GPU and no safetensors package. The
ckpt_final.json below is the real HF content for Flash-Next and 27B.
"""

from __future__ import annotations

import json
import struct

import pytest

from omlx.patches.qwen4_loop import loader
from omlx.patches.qwen4_loop.loader import LoopConfig, LoaderError

FLASH_JSON = json.loads(
    """
{
  "version": 3,
  "arch": "qwen4_exp",
  "loop_config": {
    "core_start": 16, "core_end": 32, "num_passes": 4,
    "mode": "gated_workspace", "mixer_rank": 128, "entry_rank": 128,
    "lora_rank": 16, "lora_alpha": 32.0, "lora_targets": "routing_and_out",
    "lora_moe_router": true, "coda_lora_rank": 16, "coda_lora_layers": 8,
    "per_pass_conditioning": true, "enable_dflash_bridges": true,
    "max_passes": 8, "loop_cd_omega": 0.0, "loop_cd_ref": "prev",
    "loop_cd_rms_match": true
  },
  "step": 200
}
"""
)
QWEN27B_JSON = json.loads(
    """
{"version": 2, "loop_config": {"core_start": 24, "core_end": 40, "num_passes": 4,
  "mixer_rank": 128, "entry_rank": 128, "lora_rank": 16, "lora_alpha": 32.0,
  "coda_lora_rank": 16, "coda_lora_layers": 12, "max_passes": 8}}
"""
)


def _write_json(tmp_path, payload):
    path = tmp_path / "ckpt_final.json"
    path.write_text(json.dumps(payload))
    return path


def _write_safetensors(tmp_path, tensors, *, metadata=None):
    """Build a minimal safetensors file: 8-byte LE length + JSON header + zeros.

    ``tensors`` maps name -> (dtype, [shape]); data bytes are zero-padded.
    """
    header: dict[str, object] = {}
    cursor = 0
    buf = bytearray()
    for name, (dtype, shape) in tensors.items():
        n = 1
        for dim in shape:
            n *= max(0, dim)
        nbytes = n * 2  # bf16/f16; F32 would be 4 — sizes only checked by shape here
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [cursor, cursor + nbytes]}
        buf.extend(b"\x00" * nbytes)
        cursor += nbytes
    if metadata is not None:
        header["__metadata__"] = metadata
    blob = json.dumps(header).encode("utf-8")
    path = tmp_path / "adapter.safetensors"
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + bytes(buf))
    return path


def test_load_loop_config_reports_trained_params_when_reading_flash_json(tmp_path):
    # Given the real Flash-Next ckpt_final.json.
    path = _write_json(tmp_path, FLASH_JSON)
    # When parsing it.
    config = loader.load_loop_config(path)
    # Then the loop runs the core span and passes the file states (not PR-doc T=2).
    assert config.arch == "qwen4_exp"
    assert config.core == range(16, 32)
    assert config.num_passes == 4
    assert config.lora_rank == 16 and config.lora_alpha == 32.0
    assert config.loop_cd_omega == 0.0
    assert config.per_pass_conditioning is True
    # Then b_eff is alpha/rank = 2.0 as the ABI fold.
    assert config.b_eff_scale() == pytest.approx(2.0)


def test_load_loop_config_defaults_omega_and_span_when_fields_absent(tmp_path):
    # Given the 27B file: no loop_cd_omega, no arch.
    path = _write_json(tmp_path, QWEN27B_JSON)
    config = loader.load_loop_config(path)
    # Then omega defaults to 0.0 and core span is read from the file.
    assert config.core == range(24, 40)
    assert config.loop_cd_omega == 0.0
    assert config.arch == "qwen4_exp"  # default when the field is missing


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda d: d["loop_config"].pop("num_passes"), "num_passes"),
        (lambda d: d.pop("loop_config"), "no loop_config"),
        (lambda d: d["loop_config"].update(core_start=20, core_end=20), "empty"),
        (lambda d: d["loop_config"].update(num_passes=9), "outside 1..8"),
    ],
)
def test_load_loop_config_refuses_when_field_missing_or_out_of_range(tmp_path, mutate, message):
    # Given a mutated file for each refusal (Given).
    payload = json.loads(json.dumps(FLASH_JSON))
    mutate(payload)
    path = _write_json(tmp_path, payload)
    # When parsing, then the loader names the refusal (When/Then).
    with pytest.raises(LoaderError) as exc:
        loader.load_loop_config(path)
    assert message in str(exc.value)


def test_read_safetensors_header_returns_names_and_shapes_when_file_written(tmp_path):
    # Given a synthetic safetensors file with one known tensor.
    tensors = {
        "loop.adapter.0.norm_s": ("F32", [2560]),
        "loop.adapter.0.entry_a": ("BF16", [128, 5120]),
    }
    path = _write_safetensors(tmp_path, tensors, metadata={"format": "pt"})
    # When reading only its header (no weight load).
    header = loader.read_safetensors_header(path)
    # Then the names, shapes and dtypes are exactly what was written.
    assert set(header) >= set(tensors)
    assert header["loop.adapter.0.norm_s"].shape == (2560,)
    assert header["loop.adapter.0.norm_s"].dtype == "F32"
    assert header["loop.adapter.0.entry_a"].shape == (128, 5120)
    assert header["loop.adapter.0.entry_a"].begin < header["loop.adapter.0.entry_a"].end


def test_lora_scale_scales_by_alpha_over_rank_until_rank_zero():
    from omlx.patches.qwen4_loop.loader import lora_scale

    assert lora_scale(32.0, 16) == pytest.approx(2.0)
    assert lora_scale(16.0, 16) == pytest.approx(1.0)
    assert lora_scale(32.0, 0) == pytest.approx(1.0)  # no-op guard
