# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import mlx.core as mx
import mlx.nn as nn
import pytest

from omlx.patches import mlx_vlm_qwen4_exp_compat as compat


def _production_module(
    bits: int, group_size: int = 64, dtype=mx.bfloat16, hidden=2560, lowrank=320
):
    from mlx_vlm.models.qwen4_exp.language import (
        Qwen4ExpGatedResidual,
        Qwen4ExpRMSNorm,
    )

    module = Qwen4ExpGatedResidual.__new__(Qwen4ExpGatedResidual)
    nn.Module.__init__(module)
    width = 4 * hidden
    module.hc_count = 4
    module.hidden_size = hidden
    module.hc_lowrank = lowrank
    module.hc_norm = Qwen4ExpRMSNorm(
        width,
        group_size=hidden,
        eps=1e-6,
    )
    module.hc_norm.weight = (mx.random.normal((width,)) * 0.02).astype(dtype)
    module.input_mix_weight_down = nn.QuantizedLinear(
        width,
        lowrank,
        bias=False,
        group_size=group_size,
        bits=bits,
        mode="affine",
    )
    module.block_inject_weight = nn.QuantizedLinear(
        width,
        4,
        bias=False,
        group_size=group_size,
        bits=bits,
        mode="affine",
    )
    module.input_mix_weight_up = nn.QuantizedLinear(
        lowrank,
        width,
        bias=False,
        group_size=group_size,
        bits=bits,
        mode="affine",
    )
    for projection in (
        module.input_mix_weight_down,
        module.block_inject_weight,
        module.input_mix_weight_up,
    ):
        projection.scales = projection.scales.astype(dtype)
        projection.biases = projection.biases.astype(dtype)
    return module


@pytest.mark.parametrize(
    "bits,group_size,dtype",
    [
        (4, 32, mx.bfloat16),
        (5, 64, mx.float16),
        (6, 64, mx.bfloat16),
        (8, 32, mx.bfloat16),
    ],
)
@pytest.mark.parametrize("hidden, lowrank", [(2560, 320), (2048, 256)])
@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
def test_qwen4_exact_hybrid_raw_and_full_outputs_are_bit_exact(
    bits, group_size, dtype, hidden, lowrank, monkeypatch
):
    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp import hc_fused
    from mlx_vlm.models.qwen4_exp.hc_projection import hybrid_projection
    from mlx_vlm.models.qwen4_exp.language import (
        compile_hyper_connections,
        fuse_hyper_connection_projections,
    )

    # Keep this bit-exact test on the hybrid path, below fused dispatch.
    monkeypatch.setattr(hc_fused, "_DISABLED", True)
    mx.random.seed(20260900 + bits + group_size)
    module = _production_module(bits, group_size, dtype, hidden, lowrank)
    down = module.input_mix_weight_down
    injection = module.block_inject_weight
    down_id = id(down)
    injection_id = id(injection)

    for seed in range(4):
        mx.random.seed(20261000 + 100 * bits + 10 * group_size + seed)
        stream = mx.random.normal((1, 1, 4 * hidden)).astype(dtype)
        normed = module.hc_norm(stream)
        expected_down = down(normed)
        expected_injection = injection(normed)
        combined = hybrid_projection(normed, down, injection)
        assert combined is not None
        mx.eval(expected_down, expected_injection, combined)
        assert mx.array_equal(expected_down, combined[..., :lowrank]).item()
        assert mx.array_equal(
            expected_injection,
            combined[..., lowrank : lowrank + 4],
        ).item()

    stream = mx.random.normal((1, 1, 4 * hidden)).astype(dtype)
    canonical = module._forward(stream)
    mx.eval(*canonical)
    assert fuse_hyper_connection_projections(module) == 1
    assert fuse_hyper_connection_projections(module) == 0
    assert id(module.input_mix_weight_down) == down_id
    assert id(module.block_inject_weight) == injection_id
    assert not hasattr(module, "input_inject_weight")
    assert compile_hyper_connections(module) == 1
    actual = module(stream)
    mx.eval(*actual)
    for expected, value in zip(canonical, actual):
        assert mx.array_equal(expected, value).item()


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
def test_qwen4_exact_hybrid_fallbacks_never_enter_native(monkeypatch):
    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp import hc_fused, hc_projection, language

    monkeypatch.setattr(hc_fused, "_DISABLED", True)
    mx.random.seed(20261100)
    module = _production_module(5)
    assert language.fuse_hyper_connection_projections(module) == 1
    assert language.compile_hyper_connections(module) == 1
    bomb = MagicMock(side_effect=AssertionError("native HC projection entered"))
    monkeypatch.setattr(hc_projection, "hybrid_projection", bomb)

    cases = [
        (mx.random.normal((2, 1, 10240)).astype(mx.bfloat16), False),
        (mx.random.normal((1, 2, 10240)).astype(mx.bfloat16), False),
        (mx.random.normal((1, 1, 10240)).astype(mx.float16), False),
        (mx.random.normal((1, 1, 10240)).astype(mx.bfloat16), True),
    ]
    for stream, target_verify in cases:
        output = module(stream, target_verify=target_verify)
        mx.eval(*output)

    monkeypatch.setattr(
        language,
        "_MTP_RUNTIME",
        language.Qwen4ExpMTPRuntime(enabled=True),
    )
    mtp_output = module(mx.zeros((1, 1, 10240), dtype=mx.bfloat16))
    mx.eval(*mtp_output)
    bomb.assert_not_called()


def test_qwen4_exact_hybrid_preparation_fails_closed_for_other_geometry():
    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp.hc_projection import compatible_projections
    from mlx_vlm.models.qwen4_exp.language import (
        Qwen4ExpGatedResidual,
        fuse_hyper_connection_projections,
    )

    small = Qwen4ExpGatedResidual(
        SimpleNamespace(
            hc_count=2,
            hidden_size=32,
            hc_lowrank=32,
            rms_norm_eps=1e-6,
        )
    )
    assert fuse_hyper_connection_projections(small) == 0
    assert hasattr(small, "input_mix_weight_down")
    assert hasattr(small, "block_inject_weight")

    mx.random.seed(20261200)
    unsupported = _production_module(3)
    assert not compatible_projections(
        unsupported.input_mix_weight_down,
        unsupported.block_inject_weight,
    )
    assert fuse_hyper_connection_projections(unsupported) == 0
    assert not hasattr(unsupported, "_omlx_exact_hybrid_projection")

    missing = _production_module(5)
    del missing.input_mix_weight_down.scales
    assert not compatible_projections(
        missing.input_mix_weight_down,
        missing.block_inject_weight,
    )
    assert fuse_hyper_connection_projections(missing) == 0

    other_group = _production_module(4)
    for name, rows in (("input_mix_weight_down", 320), ("block_inject_weight", 4)):
        projection = nn.QuantizedLinear(
            10240, rows, bias=False, group_size=128, bits=4, mode="affine"
        )
        projection.scales = projection.scales.astype(mx.bfloat16)
        projection.biases = projection.biases.astype(mx.bfloat16)
        setattr(other_group, name, projection)
    assert not compatible_projections(
        other_group.input_mix_weight_down,
        other_group.block_inject_weight,
    )
    assert fuse_hyper_connection_projections(other_group) == 0

    none_metadata = _production_module(5)
    none_metadata.block_inject_weight.biases = None
    assert not compatible_projections(
        none_metadata.input_mix_weight_down,
        none_metadata.block_inject_weight,
    )
    assert fuse_hyper_connection_projections(none_metadata) == 0
