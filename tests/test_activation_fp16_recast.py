# SPDX-License-Identifier: Apache-2.0
"""Cover the load-time bfloat16 -> float16 activation recast."""

import json
import logging
import struct
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten

from omlx import formats
from omlx.cache.paged_ssd_cache import numerics_revision_for_model
from omlx.custom_kernels.oqh import fast as oqh_fast
from omlx.formats import testing
from omlx.formats.affine import AffineFormat
from omlx.formats.linear import FormatLinear, FormatSwitchLinear
from omlx.utils import model_loading
from omlx.utils.model_loading import (
    apply_activation_fp16,
    cast_bf16_params_to_fp16,
    checkpoint_has_bf16_leaves,
)


def _toy_quantized_model() -> nn.Module:
    model = nn.Sequential(
        nn.Linear(64, 128),
        nn.RMSNorm(128),
        nn.Linear(128, 32),
    )
    model.set_dtype(mx.bfloat16)
    nn.quantize(model, group_size=64, bits=4)
    mx.eval(model.parameters())
    return model


def test_recast_moves_bf16_leaves_to_fp16_and_keeps_u32_payloads():
    model = _toy_quantized_model()
    x = mx.random.normal((4, 64)).astype(mx.bfloat16)
    before = model(x)
    mx.eval(before)

    quant_before = {
        key: value
        for key, value in tree_flatten(model.parameters())
        if value.dtype == mx.uint32
    }
    assert quant_before, "toy model should carry quantized weights"

    recast = cast_bf16_params_to_fp16(model)
    assert recast > 0

    dtypes = {value.dtype for _, value in tree_flatten(model.parameters())}
    assert mx.bfloat16 not in dtypes
    assert mx.float16 in dtypes

    for key, value in tree_flatten(model.parameters()):
        if key in quant_before:
            assert value.dtype == mx.uint32
            assert mx.array_equal(value, quant_before[key])

    after = model(x.astype(mx.float16))
    mx.eval(after)
    assert after.dtype == mx.float16
    # Same math, different rounding: bf16 has 8 mantissa bits, fp16 has 11.
    assert mx.allclose(after.astype(mx.float32), before.astype(mx.float32), atol=5e-2)


def test_recast_is_a_noop_when_nothing_is_bf16():
    model = nn.Linear(8, 8)
    model.set_dtype(mx.float16)
    mx.eval(model.parameters())
    assert cast_bf16_params_to_fp16(model) == 0
    assert numerics_revision_for_model(model) is None


def test_recast_tags_cache_numerics():
    model = _toy_quantized_model()
    assert numerics_revision_for_model(model) is None
    cast_bf16_params_to_fp16(model)
    assert numerics_revision_for_model(model) == "fp16-recast"


def test_recast_peak_stays_within_one_chunk():
    model = nn.Sequential(*[nn.Linear(512, 512, bias=False) for _ in range(32)])
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    mx.synchronize()
    mx.clear_cache()
    mx.reset_peak_memory()
    before = mx.get_active_memory()

    cast_bf16_params_to_fp16(model)
    mx.synchronize()

    # A second copy of every leaf would add 32 x 512 KiB; one chunk adds 8.
    tensor_bytes = 512 * 512 * 2
    assert mx.get_peak_memory() - before <= 9 * tensor_bytes


def test_cast_keeps_bf16_when_a_value_exceeds_the_float16_range():
    model = _toy_quantized_model()
    norm = model.layers[1]
    norm.weight = mx.full(norm.weight.shape, 70000.0).astype(mx.bfloat16)
    mx.eval(norm.weight)
    before = {key: value.dtype for key, value in tree_flatten(model.parameters())}

    with pytest.raises(ValueError, match="float16 range"):
        cast_bf16_params_to_fp16(model)

    after = {key: value.dtype for key, value in tree_flatten(model.parameters())}
    assert after == before
    assert numerics_revision_for_model(model) is None


def test_checkpoint_has_bf16_leaves_reads_safetensors_headers(tmp_path):
    def _write(path, dtype):
        header = json.dumps(
            {"w": {"dtype": dtype, "shape": [2], "data_offsets": [0, 4]}}
        ).encode()
        path.write_bytes(struct.pack("<Q", len(header)) + header + b"\x00" * 4)

    bf16_dir = tmp_path / "bf16"
    bf16_dir.mkdir()
    _write(bf16_dir / "model-00001.safetensors", "F16")
    _write(bf16_dir / "model-00002.safetensors", "BF16")
    assert checkpoint_has_bf16_leaves(str(bf16_dir)) is True

    fp16_dir = tmp_path / "fp16"
    fp16_dir.mkdir()
    _write(fp16_dir / "model-00001.safetensors", "F16")
    assert checkpoint_has_bf16_leaves(str(fp16_dir)) is False

    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    (bad_dir / "model-00001.safetensors").write_bytes(b"version https://git-lfs")
    (bad_dir / "model-00002.safetensors").write_bytes(struct.pack("<Q", 2) + b"[]")
    assert checkpoint_has_bf16_leaves(str(bad_dir)) is False
    _write(bad_dir / "model-00003.safetensors", "BF16")
    assert checkpoint_has_bf16_leaves(str(bad_dir)) is True

    assert checkpoint_has_bf16_leaves("") is False
    assert checkpoint_has_bf16_leaves(str(tmp_path / "missing")) is False


def _format_model(layer_kind: str) -> nn.Module:
    class TestFormat(AffineFormat):
        mode = "recast-test"

    dense = nn.Linear(64, 128, bias=False)
    dense.set_dtype(mx.bfloat16)
    quantized = dense.to_quantized(group_size=64, bits=4)
    tensors = {name: quantized[name] for name in ("weight", "scales", "biases")}
    if layer_kind == "switch":
        tensors = {name: mx.stack([arr, arr]) for name, arr in tensors.items()}
    with testing.verified("llama"):
        cls = FormatLinear if layer_kind == "linear" else FormatSwitchLinear
        fmt = TestFormat()
        first = cls(fmt, 4, 64, 64, tensors)
        second = cls(fmt, 4, 64, 64, tensors)
    norm = nn.RMSNorm(128)
    norm.set_dtype(mx.bfloat16)
    model = nn.Sequential(first, norm, second)
    mx.eval(model.parameters())
    return model


@pytest.mark.parametrize("layer_kind", ["linear", "switch"])
def test_apply_activation_fp16_skips_models_with_format_layers(
    layer_kind, monkeypatch, caplog
):
    model = _format_model(layer_kind)
    before = {key: value.dtype for key, value in tree_flatten(model.parameters())}
    assert mx.bfloat16 in before.values()

    called = False

    def track_cast(target):
        nonlocal called
        called = True
        return cast_bf16_params_to_fp16(target)

    monkeypatch.setattr(model_loading, "cast_bf16_params_to_fp16", track_cast)

    with caplog.at_level(logging.WARNING, logger="omlx.utils.model_loading"):
        apply_activation_fp16(model, SimpleNamespace(activation_fp16_enabled=True))

    assert called is False
    after = {key: value.dtype for key, value in tree_flatten(model.parameters())}
    assert after == before
    assert numerics_revision_for_model(model) is None
    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.name == model_loading.__name__ and record.levelno == logging.WARNING
    ]
    assert len(warnings) == 1
    assert "format" in warnings[0].lower()


def test_apply_activation_fp16_keeps_stock_recast_and_disabled_noop(caplog):
    stock = _toy_quantized_model()
    apply_activation_fp16(stock, SimpleNamespace(activation_fp16_enabled=True))
    dtypes = {value.dtype for _, value in tree_flatten(stock.parameters())}
    assert mx.bfloat16 not in dtypes
    assert mx.float16 in dtypes
    assert numerics_revision_for_model(stock) == "fp16-recast"

    fmt_model = _format_model("linear")
    with caplog.at_level(logging.WARNING, logger="omlx.utils.model_loading"):
        apply_activation_fp16(fmt_model, SimpleNamespace(activation_fp16_enabled=False))
    assert not any(
        record.name == model_loading.__name__ and record.levelno == logging.WARNING
        for record in caplog.records
    )
    assert numerics_revision_for_model(fmt_model) is None


@pytest.mark.skipif(not oqh_fast.has_native(), reason="oQh kernels not built")
def test_fp16_recast_reinstalls_oqh_producers(monkeypatch):
    from omlx.formats import oqh, transforms
    from tests.test_formats_oqh import _group_case

    formats.load()
    tensors, _ = _group_case(256, 64, 4, 128, seed=1, block=256)
    reader = oqh.OqhAffineFormat()
    reader.block = 256
    with testing.verified("example"):
        q_proj = FormatLinear(reader, 4, 128, 256, tensors)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn_layer = nn.Module()
            self.attn_layer.input_layernorm = nn.RMSNorm(256)
            self.attn_layer.input_layernorm.weight = mx.ones((256,), mx.bfloat16)
            self.attn_layer.self_attn = nn.Module()
            self.attn_layer.self_attn.q_proj = q_proj

    model = Model()
    mx.eval(model.parameters())
    assert transforms.install_producers(model) == 1
    norm = model.attn_layer.input_layernorm
    assert isinstance(norm, transforms._DualNorm)

    assert cast_bf16_params_to_fp16(model) > 0
    assert isinstance(norm, transforms._DualNorm)
    tx, bound_tensors = transforms.bind(q_proj)
    assert all(t.dtype == mx.float16 for t in bound_tensors)
    assert all(t.dtype == mx.float16 for t in norm._omlx_tx_raw_tensors)

    calls = []
    apply = tx.apply

    def record(*args, **kwargs):
        calls.append(1)
        return apply(*args, **kwargs)

    object.__setattr__(tx, "apply", record)
    x = (mx.random.normal((1, 1, 256)) * 0.1).astype(mx.float16)
    y = q_proj(norm(x))
    mx.eval(y)
    assert not calls
