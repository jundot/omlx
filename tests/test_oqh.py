import gc
import hashlib
import importlib
import json
import shutil
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from mlx.utils import tree_flatten  # noqa: E402
from mlx_lm.models import qwen3_5, qwen3_5_moe, switch_layers  # noqa: E402
from mlx_lm.models.cache import make_prompt_cache  # noqa: E402
from mlx_lm.utils import load_model  # noqa: E402
from mlx_vlm.utils import load_model as load_vlm_model  # noqa: E402

from omlx import oq  # noqa: E402
from omlx.custom_kernels.nax import is_nax_available  # noqa: E402
from omlx.custom_kernels.oqh import fast  # noqa: E402
from omlx.custom_kernels.trellis import (  # noqa: E402
    codes,
    encode,
    gemm,
    gemv,
    moe as moe_kernels,
)
from omlx.lora_adapters import LoRALinear, apply_adapter  # noqa: E402
from omlx.oqh import format as fmt  # noqa: E402
from omlx.oqh import quantize, runtime, targets, writer  # noqa: E402
from omlx.oqh.loading import install_load_hook, require_native  # noqa: E402
from omlx.oqh.modules import OqhSwitchLinear, exact_rows  # noqa: E402
from omlx.oqh.trellis import (  # noqa: E402
    Qwen3_5BatchInvariantForward,
    TrellisExperts,
    TrellisLinear,
    TrellisMoE,
    fold_shared,
    install,
)
from omlx.patches import live_rows, mlx_lm_mtp, qwen35_oq_a8  # noqa: E402
from omlx.patches.bailing_moe_v3_vl.model import bailing_hybrid  # noqa: E402
from omlx.patches.deepseek_v41.loading import load as load_v41  # noqa: E402
from omlx.patches.deepseek_v41.oq import quantize as quantize_v41  # noqa: E402
from omlx.patches.deepseek_v41.sharding import ShardWriter  # noqa: E402
from omlx.patches.flint_decode import apply_flint_decode_patch  # noqa: E402
from omlx.patches.hy_v4 import verify_dispatch  # noqa: E402
from omlx.patches.mistral_large5.model import Model as MistralLarge5Model  # noqa: E402
from omlx.patches.mistral_large5.moe import SwitchClampedReLU2MLP  # noqa: E402
from omlx.patches.mlx_lm_mtp import cache_rollback  # noqa: E402
from omlx.patches.mlx_vlm_qwen4_exp_compat import (  # noqa: E402
    apply_mlx_vlm_qwen4_exp_compat_patch,
    configure_qwen4_exp_runtime,
)
from omlx.patches.mlx_vlm_glm5_next_compat import (  # noqa: E402
    decode_kernels as glm_kernels,
)
from omlx.patches.moe_expert_offload import (  # noqa: E402
    CheckpointExpertStore,
    apply_moe_expert_offload,
    estimate_offload_admission_bytes,
    moe_offload_stats,
)
from omlx.patches.moe_offload_compat import moe_offload_compatibility  # noqa: E402
from omlx.patches.qwen35_moe_router import (  # noqa: E402
    router_gemv,
    softmax_topk_row,
)
from omlx.patches.mlx_vlm_mtp import glm5_next_vlm_runtime  # noqa: E402
from omlx.patches.qwen35_verify_qmm import (  # noqa: E402
    apply_verify_qmm_patch,
    set_verify_qmm_armed,
)
from omlx.prefill_helper.adapters import adapter_for  # noqa: E402
from tests.test_bailing_moe_v3_vl import _ling33_config  # noqa: E402
from tests.test_deepseek_v41 import write_checkpoint  # noqa: E402
from tests.test_mlx_vlm_glm5_next_compat import (  # noqa: E402
    _arrays_cache,
    _kda_layer,
    _tiny_config,
)
from tests.test_mistral_large5 import _tiny_config as _ml5_tiny_config  # noqa: E402
from tests.test_oq import (  # noqa: E402
    _assert_streamed_sensitivity_matches,
    _flint_checkpoint,
    _flint_config,
    _ling_released_weights,
    _ling_write,
    _muse_glimmer_stream_source,
    ling_vl,
)

pytestmark = pytest.mark.skipif(not fast.has_native(), reason="oQh kernels not built")


def _rel(a, b):
    a, b = a.astype(mx.float32), b.astype(mx.float32)
    return (mx.abs(a - b).max() / mx.abs(b).max()).item()


def _signs(key, n):
    return mx.array(fmt.make_signs(key, n)).astype(mx.float32)


def _rotate(x, signs, block):
    shape = x.shape
    y = x.astype(mx.float32) * signs
    y = y.reshape(*shape[:-1], shape[-1] // block, block)
    return mx.hadamard_transform(y).reshape(shape)


def _row_affine(rscale, n_in, bits):
    scales = mx.repeat(rscale.astype(mx.float32)[..., None], n_in // 32, axis=-1)
    return scales, -((1 << bits) - 1) / 2 * scales


def _quantize(w, bits, signs, block, group_size=None):
    wr = _rotate(w, signs, block)
    if group_size:
        packed, scales, biases = mx.quantize(wr, group_size=group_size, bits=bits)
        return {
            "weight": packed,
            "oqh_scales": scales.astype(mx.bfloat16),
            "oqh_biases": biases.astype(mx.bfloat16),
        }
    n_in = wr.shape[-1]
    center = ((1 << bits) - 1) / 2
    rscale = mx.abs(wr).max(-1) / center
    for _ in range(3):
        q = mx.clip(mx.round(wr / rscale[..., None] + center), 0, 2 * center) - center
        rscale = (q * wr).sum(-1) / (q * q).sum(-1)
    rscale = rscale.astype(mx.bfloat16)
    scales, biases = _row_affine(rscale, n_in, bits)
    groups = (-1, n_in // 32, 1)
    packed = oq._pack_affine_codes(
        wr, scales.reshape(groups), biases.reshape(groups), 32, bits
    )
    return {"weight": packed, "rscale": rscale}


def _dequantize(parts, bits, signs, block):
    packed = parts["weight"]
    n_in = packed.shape[-1] * 32 // bits
    if "rscale" in parts:
        scales, biases = _row_affine(parts["rscale"], n_in, bits)
    else:
        scales, biases = parts["oqh_scales"], parts["oqh_biases"]
    group_size = n_in // scales.shape[-1]
    wr = mx.dequantize(packed, scales, biases, group_size=group_size, bits=bits)
    shape = wr.shape
    w = wr.astype(mx.float32).reshape(*shape[:-1], n_in // block, block)
    return mx.hadamard_transform(w).reshape(shape) * signs


_MLP_ROLES = {"gate_proj": "post", "up_proj": "post", "down_proj": "own"}
_ROUTED_ROLES = {f"mlp.switch_mlp.{k}": v for k, v in _MLP_ROLES.items()}
_QWEN_ROLES = {
    **dict.fromkeys(
        [f"linear_attn.in_proj_{p}" for p in ("qkv", "z", "a", "b")]
        + [f"self_attn.{p}_proj" for p in "qkv"],
        "in",
    ),
    "linear_attn.out_proj": "own",
    "self_attn.o_proj": "own",
    **{
        f"mlp.{owner}{k}": v
        for owner in ("", "shared_expert.", "switch_mlp.")
        for k, v in _MLP_ROLES.items()
    },
}


def _oqh_tensors(weights, roles, group_size=None, row_parallel=False):
    entries, plain = {}, {}
    for key in list(weights):
        base = key.removesuffix(".weight")
        layer, _, path = base.partition("layers.")[2].partition(".")
        if path not in roles:
            continue
        cols = weights[key].shape[-1]
        role = roles[path]
        block = fmt.block_for(cols, row_parallel and role == "own")
        sg = _signs(f"layers.{layer}.{path if role == 'own' else role}", cols)
        parts = _quantize(weights.pop(key), 4, sg, block, group_size)
        weights.update({f"{base}.{k}": v for k, v in parts.items()})
        weights[f"{base}.oqh_signs"] = sg.reshape(-1, block).astype(mx.bfloat16)
        plain[key] = _dequantize(parts, 4, sg, block).astype(mx.bfloat16)
        entries[base] = fmt.config_entry(4, block, group_size)
    return entries, plain


def _oqh_checkpoint(tmp_path, source, roles, group_size=None, row_parallel=False):
    config = json.loads((source / "config.json").read_text())
    weights = mx.load(str(source / "model.safetensors"))
    twin = dict(weights)
    entries, plain = _oqh_tensors(weights, roles, group_size, row_parallel)
    twin.update(plain)
    block = {"version": fmt.FORMAT_VERSION, "tensors": entries}
    paths = []
    for name, tensors, extra in (
        ("oqh", weights, {fmt.CONFIG_KEY: block}),
        ("twin", twin, {}),
    ):
        path = tmp_path / name
        path.mkdir()
        mx.save_safetensors(str(path / "model.safetensors"), tensors)
        (path / "config.json").write_text(json.dumps({**config, **extra}))
        paths.append(path)
    return paths


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
def test_matmuls_match_the_dequantized_weight(bits):
    rows, cols, experts = 64, 512, 3
    mx.random.seed(bits)
    sg = _signs("w", cols)
    w = mx.random.normal((rows, cols)) * 0.05
    parts = _quantize(w, bits, sg, 512)
    packed, rscale = parts["weight"], parts["rscale"]
    ref_w = _dequantize(parts, bits, sg, 512)
    x = mx.random.normal((5, cols)).astype(mx.bfloat16)
    xr = _rotate(x, sg, 512).astype(mx.bfloat16)
    ref = x.astype(mx.float32) @ ref_w.T
    assert _rel(fast.qmv(xr, packed, rscale, bits), ref) < 0.02
    assert (
        _rel(fast.qmm(mx.concatenate([xr] * 4, 0), packed, rscale, bits)[:5], ref)
        < 0.02
    )

    we = mx.random.normal((experts, rows, cols)) * 0.05
    expert_parts = _quantize(we, bits, sg, 512)
    pe, re = expert_parts["weight"], expert_parts["rscale"]
    idx = mx.array([2, 0])
    got = fast.gather_qmv(xr[:1], pe, re, idx, bits)
    for i, e in enumerate((2, 0)):
        one = {"weight": pe[e], "rscale": re[e]}
        ref_e = x[:1].astype(mx.float32) @ _dequantize(one, bits, sg, 512).T
        assert _rel(got[i : i + 1], ref_e) < 0.02

    # Tensor-parallel slices hand over strided row scales.
    strided = mx.stack([rscale, rscale], -1).astype(mx.bfloat16)[:, 0]
    assert mx.array_equal(
        fast.qmv(xr, packed, strided, bits),
        fast.qmv(xr, packed, rscale.astype(mx.bfloat16), bits),
    )

    # Batched rows share each weight block and keep the one-row result, also in a
    # partly filled last row group and for gate | up pairs.
    xs = _rotate(mx.random.normal((11, cols)), sg, 512).astype(mx.bfloat16)
    for n in (3, 11):
        got = fast.qmv(xs[:n], packed, rscale, bits)
        pair = fast.qmv(xs[:n], packed, rscale, bits, packed, rscale)
        for i in range(n):
            one = fast.qmv(xs[i : i + 1], packed, rscale, bits)
            assert mx.array_equal(got[i : i + 1], one)
            assert mx.array_equal(pair[i : i + 1], mx.concatenate([one, one], -1))

    # A gate | up pair in one call gives both products bit for bit.
    up, up_scale = packed[::-1], rscale[::-1]
    single = [fast.qmv(xr, packed, rscale, bits), fast.qmv(xr, up, up_scale, bits)]
    paired = fast.qmv(xr, packed, rscale, bits, up, up_scale)
    assert mx.array_equal(paired, mx.concatenate(single, -1))
    single = [fast.gather_qmv(xr[:1], pe, re, idx, bits)] * 2
    paired = fast.gather_qmv(xr[:1], pe, re, idx, bits, pe, re)
    assert mx.array_equal(paired, mx.concatenate(single, -1))


@pytest.mark.parametrize("bits", [4, 6, 8])
def test_gather_qmm_matches_one_expert_matmul(bits):
    """The routed many-rows path returns [P, N] — not a broadcast cube — and
    matches per-expert dequantized references on both scale strategies
    (group-scale folding at <=5 bits, the output multiply above it)."""
    rows, cols, experts = 64, 512, 3
    mx.random.seed(bits)
    sg = _signs("w", cols)
    we = mx.random.normal((experts, rows, cols)) * 0.05
    expert_parts = _quantize(we, bits, sg, 512)
    pe, re = expert_parts["weight"], expert_parts["rscale"]
    x = mx.random.normal((4, cols)).astype(mx.bfloat16)
    xr = _rotate(x, sg, 512).astype(mx.bfloat16)
    idx = mx.array([2, 0, 1, 2])

    got = fast.gather_qmm(xr, pe, re, idx, bits)
    assert got.shape == (4, rows)
    for i, e in enumerate((2, 0, 1, 2)):
        ref_e = (
            x[i : i + 1].astype(mx.float32)
            @ _dequantize({"weight": pe[e], "rscale": re[e]}, bits, sg, 512).T
        )
        assert _rel(got[i : i + 1], ref_e) < 0.02


def test_gather_qmm_batched_conventions():
    """3-D x keeps the stock kernel's batch pairing: one row per expert slot
    for sorted decode ([P, 1, K] -> [P, 1, N]) and multi-row slabs for sorted
    prefill ([S, R, K] -> [S, R, N], R != S so a wrong row-scale broadcast
    cannot pass by accident)."""
    rows, cols, experts = 64, 512, 3
    bits = 6
    mx.random.seed(9)
    sg = _signs("w", cols)
    we = mx.random.normal((experts, rows, cols)) * 0.05
    expert_parts = _quantize(we, bits, sg, 512)
    pe, re = expert_parts["weight"], expert_parts["rscale"]
    x = mx.random.normal((4, cols)).astype(mx.bfloat16)
    xr = _rotate(x, sg, 512).astype(mx.bfloat16)
    idx = mx.array([2, 0, 1, 2])

    per_row = fast.gather_qmm(xr[:, None, :], pe, re, idx, bits)
    assert per_row.shape == (4, 1, rows)
    for i, e in enumerate((2, 0, 1, 2)):
        ref_e = (
            x[i : i + 1].astype(mx.float32)
            @ _dequantize({"weight": pe[e], "rscale": re[e]}, bits, sg, 512).T
        )
        assert _rel(per_row[i], ref_e) < 0.02

    # Sorted prefill: slot s runs R=3 rows against expert idx[s].
    slab_idx = mx.array([1, 2])
    xs = mx.random.normal((2, 3, cols)).astype(mx.bfloat16)
    xs_rot = _rotate(xs.reshape(-1, cols), sg, 512).astype(mx.bfloat16)
    xs_rot = xs_rot.reshape(2, 3, cols)
    slabs = fast.gather_qmm(xs_rot, pe, re, slab_idx, bits)
    assert slabs.shape == (2, 3, rows)
    for s, e in enumerate((1, 2)):
        for r in range(3):
            ref = (
                xs[s, r : r + 1].astype(mx.float32)
                @ _dequantize({"weight": pe[e], "rscale": re[e]}, bits, sg, 512).T
            )
            assert _rel(slabs[s, r : r + 1], ref) < 0.02


def test_decode_batches_take_the_batched_affine_kernels():
    from omlx.oqh.modules import OqhLinear
    from omlx.patches import batched_decode_qmm

    batched_decode_qmm.apply_batched_decode_qmm_patch()
    n = k = 1024
    mx.random.seed(5)
    m = OqhLinear(k, n, 2, 256)
    m.weight = mx.random.randint(0, 2**32 - 1, (n, k * 2 // 32)).astype(mx.uint32)
    m.rscale = (mx.random.uniform(shape=(n,)) * 0.02).astype(mx.bfloat16)
    m.oqh_signs = _signs("b", k).reshape(-1, 256).astype(mx.bfloat16)
    x = mx.random.normal((8, 1, k)).astype(mx.bfloat16)
    got = m.matmul_rotated(x)
    # Each row agrees with the one-row GEMV up to rounding.
    for i in range(8):
        assert _rel(got[i], m.matmul_rotated(x[i : i + 1])[0]) < 0.01
    assert any(key[1:4] == (8, k, n) for key in batched_decode_qmm._CHECKED)


def _switch(experts, rows, cols, key, seed, group_size=None):
    """oQh switch linear holding quantized random experts, row or group scales."""
    from omlx.oqh.modules import OqhAffineSwitchLinear, OqhSwitchLinear

    mx.random.seed(seed)
    block = min(cols, fmt.MAX_BLOCK)
    sg = _signs(key, cols)
    w = mx.random.normal((experts, rows, cols)) * 0.05
    if group_size:
        m = OqhAffineSwitchLinear(cols, rows, experts, 4, group_size, block)
    else:
        m = OqhSwitchLinear(cols, rows, experts, 4, block)
    m.update(_quantize(w, 4, sg, block, group_size))
    m.oqh_signs = sg.reshape(-1, block).astype(mx.bfloat16)
    return m


def test_gather_gemv_rows_match_one_row_decode():
    m = _switch(8, 64, 512, "s", 0)
    x = mx.random.normal((3, 1, 1, 1, 512)).astype(mx.bfloat16)
    idx = mx.array([[[1, 5]], [[5, 2]], [[7, 0]]])
    batched = m.matmul_rotated(x, idx)
    for b in range(3):
        assert mx.array_equal(
            batched[b : b + 1], m.matmul_rotated(x[b : b + 1], idx[b : b + 1])
        )
    # One stream verifying three positions.
    verify = m.matmul_rotated(x.reshape(1, 3, 1, 1, 512), idx.reshape(1, 3, 2))
    assert mx.array_equal(verify.reshape(batched.shape), batched)


def test_sorted_small_route_sets_use_the_gather_gemv():
    m = _switch(128, 512, 1024, "s", 1)
    idx = mx.sort(mx.random.randint(0, 128, (40,))).astype(mx.uint32)
    x = mx.random.normal((40, 1, 1024)).astype(mx.bfloat16)
    mx.eval(m.parameters(), idx, x)
    mx.synchronize()
    mx.clear_cache()
    base = mx.get_active_memory()
    mx.reset_peak_memory()
    out = m.matmul_rotated(x, idx, sorted_indices=True)
    mx.eval(out)
    assert mx.get_peak_memory() - base < 4 * out.nbytes


def test_fused_switch_glu_serves_mlx_vlm_and_weighted_sum_callers():
    from mlx_vlm.models.switch_layers import SwitchGLU

    from omlx.oqh import runtime
    from omlx.patches import qwen35_moe_weighted_sum as weighted

    glu = SwitchGLU(512, 256, 8)
    glu.gate_proj = _switch(8, 256, 512, "in", 1)
    glu.up_proj = _switch(8, 256, 512, "in", 2)
    glu.down_proj = _switch(8, 512, 256, "down", 3)
    x = mx.random.normal((1, 40, 512)).astype(mx.bfloat16)
    # Four routes: the native weighted sum supports top-k 4, 6, 8 and 10.
    inds = mx.random.randint(0, 8, (1, 40, 4))
    scores = mx.softmax(mx.random.normal((1, 40, 4)), axis=-1)
    shared = mx.random.normal((1, 40, 512)).astype(mx.bfloat16)
    want = glu(x, inds, scores, shared).astype(mx.float32)
    assert runtime._install_mlp(glu) == [glu.gate_proj, glu.up_proj]
    # mlx-vlm passes the router weights and shared experts to SwitchGLU.
    assert _rel(glu(x, inds, scores, shared), want) < 0.03
    kernel = weighted._native_weighted_sum()
    if kernel is not None:
        got = weighted._native_switch_weighted_sum(glu, x, inds, scores, kernel)
        assert _rel(got + shared, want) < 0.03


@pytest.mark.parametrize("group_size", [None, 128], ids=["row", "group"])
def test_tensor_parallel_split_keeps_blocks_and_row_scales(group_size):
    from types import SimpleNamespace

    from mlx.nn.layers.distributed import shard_inplace
    from mlx_lm.models.switch_layers import SwitchGLU

    from omlx.cluster.tensor_strategies import _glm5_columns, _glm5_rows
    from omlx.oqh import runtime

    def glu():
        m = SwitchGLU(512, 256, 8)
        m.gate_proj = _switch(8, 256, 512, "in", 1, group_size)
        m.up_proj = _switch(8, 256, 512, "in", 2, group_size)
        # 256 inputs split over two ranks: 128-wide blocks.
        m.down_proj = _switch(8, 512, 256, "down", 3, group_size)
        m.down_proj.oqh_signs = m.down_proj["oqh_signs"].reshape(2, 128)
        runtime._install_mlp(m)
        return m

    x = mx.random.normal((1, 5, 512)).astype(mx.bfloat16)
    inds = mx.random.randint(0, 8, (1, 5, 2))
    want = glu()(x, inds).astype(mx.float32)
    parts = []
    for rank in range(2):
        m = glu()
        group = SimpleNamespace(rank=lambda r=rank: r, size=lambda: 2)
        shard_inplace(m.gate_proj, _glm5_rows, group=group)
        shard_inplace(m.up_proj, _glm5_rows, group=group)
        shard_inplace(m.down_proj, _glm5_columns, group=group)
        assert m.gate_proj.output_dims == m.up_proj.output_dims == 128
        if group_size:
            # Group scales split with the rows of gate / up and the inputs of down.
            assert m.gate_proj["oqh_scales"].shape == (8, 128, 4)
            assert m.down_proj["oqh_biases"].shape == (8, 512, 1)
        else:
            assert m.down_proj["rscale"].shape == (8, 512)
        assert m.down_proj["oqh_signs"].shape == (1, 128)
        parts.append(m(x, inds).astype(mx.float32))
    assert _rel(parts[0] + parts[1], want) < 0.02


def test_planner_limits_oqh_tensor_parallel():
    from omlx.cluster import planner

    oqh = {"version": 1, "tensors": {}}
    glm = {"model_type": "glm5_next", fmt.CONFIG_KEY: oqh}
    assert planner._supports_tensor_parallel(glm)
    assert fmt.TP_BLOCK_RANKS in planner._tensor_parallel_divisors(glm)
    # Qwen3.5 tensor parallelism swaps linears for MLX's sharded layer types.
    assert not planner._supports_tensor_parallel(
        {"model_type": "qwen3_5", fmt.CONFIG_KEY: oqh}
    )
    trellis = {"version": fmt.TRELLIS_VERSION, "tensors": {}}
    assert not planner._supports_tensor_parallel(
        {"model_type": "glm5_next", fmt.CONFIG_KEY: trellis}
    )


@pytest.mark.parametrize("block", [128, 256])
def test_producers_match_the_reference(block):
    dim = 1024
    mx.random.seed(block)
    x = mx.random.normal((3, dim)).astype(mx.bfloat16)
    r = mx.random.normal((3, dim)).astype(mx.bfloat16)
    w = (1 + 0.2 * mx.random.normal((dim,))).astype(mx.bfloat16)
    sg = _signs("n", dim).astype(mx.bfloat16)
    # The norm's plain output is what MLX's rms_norm returns; it rotates in 256 blocks.
    base = mx.fast.rms_norm(x, w, 1e-6)
    rot, plain = fast.rmsnorm_had(x, w, sg, 1e-6)
    assert mx.array_equal(plain, base)
    assert _rel(rot, _rotate(base, sg, 256)) < 0.01
    assert _rel(fast.rotate(x, sg, block), _rotate(x, sg, block)) < 0.01

    a, b = x.astype(mx.float32), r.astype(mx.float32)
    got = fast.act_split_had(mx.concatenate([x, r], -1), sg, block)
    assert _rel(got, _rotate(nn.silu(a) * b, sg, block)) < 0.01
    # Prefill passes gate and up as two inputs: the same values.
    assert mx.array_equal(fast.act_pair_had(x, r, sg, block), got)
    # GLM-5.3's clamped SwiGLU: gate capped at the limit, up clipped to it.
    big = mx.concatenate([x, r], -1) * 8
    clamped = nn.silu(mx.minimum(8 * a, 10.0)) * mx.clip(8 * b, -10.0, 10.0)
    got = fast.act_split_had(big, sg, block, limit=10.0)
    assert _rel(got, _rotate(clamped, sg, block)) < 0.01
    assert mx.array_equal(fast.act_pair_had(8 * x, 8 * r, sg, block, 10.0), got)
    heads = x.reshape(3, dim // 128, 128)
    z = r.reshape(3, dim // 128, 128)
    wg = w[:128]
    ref = nn.silu(z.astype(mx.float32)) * mx.fast.rms_norm(heads, wg, 1e-6).astype(
        mx.float32
    )
    got, _ = fast.gnorm_had(heads, z, wg, sg, 1e-6, block)
    assert _rel(got.reshape(3, dim), _rotate(ref.reshape(3, dim), sg, block)) < 0.01


def test_memo_lives_as_long_as_the_plain_array():
    from omlx.oqh import modules

    plain, rotated = mx.ones((2, 256)), mx.zeros((2, 256))
    modules.remember(plain, rotated, 7)
    assert modules._recall(plain, 7) is rotated
    del plain
    gc.collect()
    assert not any(k == 7 for _, _, k in modules._MEMO.entries)


def test_targets_and_row_parallel_blocks():
    assert targets.QWEN.is_target(
        "language_model.model.layers.3.mlp.switch_mlp.down_proj"
    )
    assert not targets.QWEN.is_target("language_model.model.layers.3.mlp.gate")
    assert not targets.QWEN.is_target("mtp.layers.0.mlp.down_proj")
    assert not targets.QWEN.is_target("model.layers.0.linear_attn.in_proj_b", (4, 2048))
    # 768 = 3 x 256 inputs: a TP2 rank holds 384 of the down projection's, so its
    # blocks narrow to 128; gate reads the whole input in 256-wide blocks.
    assert targets.QWEN.rotation("model.layers.0.mlp.down_proj", 768) == (
        "layers.0.mlp.down_proj",
        128,
    )
    assert targets.QWEN.rotation("model.layers.0.mlp.gate_proj", 768) == (
        "layers.0.post",
        256,
    )
    assert targets.QWEN.rotation("model.layers.0.self_attn.q_proj", 5120)[0] == (
        targets.QWEN.rotation("model.layers.0.self_attn.v_proj", 5120)[0]
    )


def test_oqh_refuses_unsupported_models_and_levels(tmp_path):
    from omlx import oq

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama"}))
    with pytest.raises(ValueError, match="oQh does not support"):
        oq.quantize_oq_streaming(str(tmp_path), str(tmp_path / "out"), 3, hadamard=True)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "deepseek_v41"}))
    with pytest.raises(ValueError, match="below oQ4"):
        oq.quantize_oq_streaming(str(tmp_path), str(tmp_path / "out"), 4, hadamard=True)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}))
    with pytest.raises(ValueError, match="below oQ8"):
        oq.quantize_oq_streaming(str(tmp_path), str(tmp_path / "out"), 8, hadamard=True)
    v2 = {"model_type": "llama", fmt.CONFIG_KEY: {"version": fmt.TRELLIS_VERSION}}
    with pytest.raises(ValueError, match="'llama'"):
        require_native(v2)


def test_reinvest_keeps_the_affine_size_and_widths():
    shapes = {
        f"model.layers.{i}.{name}": shape
        for i in range(2)
        for name, shape in (
            ("mlp.gate_proj", (1024, 512)),
            ("mlp.up_proj", (1024, 512)),
            ("mlp.down_proj", (512, 1024)),
            ("self_attn.q_proj", (512, 512)),
        )
    }
    base = {"bits": 3, "group_size": 64, "mode": "affine"}
    planned = {
        p: dict(base) for p, sh in shapes.items() if targets.QWEN.is_target(p, sh)
    }
    planned["model.layers.1.self_attn.q_proj"]["bits"] = 5
    plan = targets.reinvest(shapes, planned, {"0": 1.0, "1": 2.0})
    assert all(plan[p] >= planned[p]["bits"] for p in plan)
    affine = sum(targets._affine_bytes(shapes[p], planned[p]) for p in plan)
    assert sum(targets.price(shapes[p], plan[p]) for p in plan) <= affine
    # The narrowest targets get the freed bytes first, down projections first; the
    # q_proj of layer 0 then takes a second bit before any 3-bit gate / up fits.
    assert [plan[f"model.layers.{i}.mlp.down_proj"] for i in (0, 1)] == [4, 4]
    assert plan["model.layers.0.self_attn.q_proj"] == 5
    assert plan["model.layers.0.mlp.gate_proj"] == 3
    # From oQ4, Qwen and GLM keep group scales: their bytes leave less to reinvest.
    assert targets.QWEN.group_size(4) == fmt.AFFINE_GROUP_SIZE
    assert targets.QWEN.group_size(3.5) is None
    assert targets.GLM5_NEXT.group_size(4) == fmt.AFFINE_GROUP_SIZE
    gs = targets.QWEN.group_size(4)
    grouped = targets.reinvest(shapes, planned, {"0": 1.0, "1": 2.0}, gs)
    assert sum(targets.price(shapes[p], grouped[p], gs) for p in plan) <= affine
    assert sum(grouped.values()) < sum(plan.values())


def test_reinvest_raises_gate_and_up_together():
    shapes = {
        "model.layers.0.mlp.gate_proj": (1024, 512),
        "model.layers.0.mlp.up_proj": (1024, 512),
        "model.layers.0.mlp.down_proj": (512, 1024),
    }
    planned = {p: {"bits": 3, "group_size": 64, "mode": "affine"} for p in shapes}
    planned["model.layers.0.mlp.down_proj"]["bits"] = 5
    # The slack buys one more bit for gate or up alone, not for both.
    plan = targets.reinvest(shapes, planned, {})
    assert (
        plan["model.layers.0.mlp.gate_proj"] == plan["model.layers.0.mlp.up_proj"] == 3
    )
    assert plan["model.layers.0.mlp.down_proj"] == 6


def _tiny_qwen(tmp_path, moe: bool, group_size=None):
    """A tiny Qwen3.5 checkpoint whose decoder linears are oQh, and its float twin."""
    from mlx.utils import tree_flatten
    from mlx_lm.models import qwen3_5, qwen3_5_moe

    config = {
        "model_type": "qwen3_5_moe" if moe else "qwen3_5",
        "hidden_size": 256,
        "intermediate_size": 512,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 128,
        "linear_num_value_heads": 8,
        "linear_num_key_heads": 1,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "vocab_size": 64,
        "full_attention_interval": 2,
        "max_position_embeddings": 512,
        "tie_word_embeddings": False,
    }
    if moe:
        config.update(
            num_experts=4,
            num_experts_per_tok=2,
            shared_expert_intermediate_size=256,
            moe_intermediate_size=256,
        )
    module = qwen3_5_moe if moe else qwen3_5
    mx.random.seed(3)
    model = module.Model(module.ModelArgs.from_dict(config))
    model.set_dtype(mx.bfloat16)
    weights = dict(tree_flatten(model.parameters()))
    twin = dict(weights)
    entries, plain = _oqh_tensors(weights, _QWEN_ROLES, group_size, row_parallel=True)
    twin.update(plain)
    path = tmp_path / ("moe" if moe else "dense")
    path.mkdir()
    mx.save_safetensors(str(path / "model.safetensors"), weights)
    config[fmt.CONFIG_KEY] = {"version": fmt.FORMAT_VERSION, "tensors": entries}
    (path / "config.json").write_text(json.dumps(config))
    ref = module.Model(module.ModelArgs.from_dict(config))
    ref.load_weights(list(twin.items()))
    return path, ref, len(entries)


@pytest.mark.parametrize("group_size", [None, 128], ids=["row", "group"])
@pytest.mark.parametrize("moe", [False, True], ids=["dense", "moe"])
def test_load_hook_serves_the_checkpoint_with_fusion(tmp_path, moe, group_size):
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.utils import load_model

    from omlx.oqh.loading import install_load_hook
    from omlx.oqh.modules import OQH_MODULES

    path, ref, count = _tiny_qwen(tmp_path, moe, group_size)
    install_load_hook()
    model, _ = load_model(path)
    loaded = [m for _, m in model.named_modules() if isinstance(m, OQH_MODULES)]
    assert len(loaded) >= count - (2 if moe else 0)
    fused = {type(m).__name__ for _, m in model.named_modules()}
    assert "OqhRMSNorm" in fused
    # The GDN gated norm hands the rotated input to out_proj.
    assert any(n.startswith("Oqh") and n.endswith("RMSNormGated") for n in fused)

    ids = mx.array([[1, 5, 9, 2, 7, 3, 11, 4]])
    want = ref(ids).astype(mx.float32)
    got = model(ids).astype(mx.float32)
    # Stock affine matmuls drift from a float twin by 0.025-0.04 on this model
    # even without rotation; each group-scale linear alone matches within 0.6%.
    tol = 0.03 if group_size is None else 0.06
    assert _rel(got, want) < tol

    cache = make_prompt_cache(model)
    model(ids[:, :6], cache=cache)
    step = mx.concatenate(
        [model(ids[:, i : i + 1], cache=cache) for i in (6, 7)], axis=1
    )
    assert _rel(step.astype(mx.float32), want[:, 6:]) < tol

    # A caller that bypasses the decoder layer still gets plain-basis results.
    layer = model.model.layers[0]
    h = mx.random.normal((1, 3, 256)).astype(mx.bfloat16)
    ref_layer = ref.model.layers[0]
    assert _rel(layer.mlp(h), ref_layer.mlp(h)) < 0.03

    # Row-exact MTP verify feeds every row through the one-token arithmetic.
    from mlx_vlm.models.qwen3_5.speculative_verifier import (
        Qwen3_5BatchInvariantForward,
    )

    from omlx.oqh.modules import exact_rows

    assert getattr(Qwen3_5BatchInvariantForward.__call__, "_omlx_oqh", False)
    mlp = layer.mlp.shared_expert if moe else layer.mlp
    with exact_rows():
        rows = Qwen3_5BatchInvariantForward._feed_forward(None, mlp, h)
    for i in range(3):
        assert mx.array_equal(rows[:, i : i + 1], mlp(h[:, i : i + 1]))
    # Outside it, three rows take the stock matmul: equal up to rounding.
    assert _rel(mlp(h), rows) < 0.03


def test_lora_adapter_runs_on_fused_oqh_layers(tmp_path):
    """Wrapped oQh projections leave the fused MLP and match the float twin."""
    path, ref, _ = _tiny_qwen(tmp_path, False)
    install_load_hook()
    model, _ = load_model(path)
    assert type(model.model.layers[0].mlp).__name__.startswith("Oqh")

    mx.random.seed(5)
    tensors = {}
    twin = dict(ref.model.layers[0].named_modules())
    for name in ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
        out_dims, in_dims = twin[name].weight.shape
        key = f"base_model.model.model.layers.0.{name}"
        tensors[f"{key}.lora_A.weight"] = mx.random.normal((8, in_dims)) * 0.05
        tensors[f"{key}.lora_B.weight"] = mx.random.normal((out_dims, 8)) * 0.05
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": 8, "lora_alpha": 32})
    )
    mx.save_safetensors(str(adapter / "adapter_model.safetensors"), tensors)

    ids = mx.array([[1, 5, 9, 2, 7, 3, 11, 4]])
    base = ref(ids).astype(mx.float32)
    assert apply_adapter(model, adapter) == apply_adapter(ref, adapter) == 3
    mlp = model.model.layers[0].mlp
    assert not type(mlp).__name__.startswith("Oqh")
    assert isinstance(mlp.gate_proj, LoRALinear)
    want = ref(ids).astype(mx.float32)
    assert _rel(want, base) > 0.05
    assert _rel(model(ids).astype(mx.float32), want) < 0.03


def _sign_bits(rng, n):
    return rng.integers(0, 2**32, n // 32, dtype=np.uint64).astype(np.uint32)


def _trellis_codes(words, code):
    s, m, u = codes.SPEC[code], np.uint64(0xFFFFFFFF), np.uint64
    w = words.reshape(-1, s["W"]).astype(np.uint64)
    ring = w if s["kind"] == "syav" else w[:, : 2 * s["KS"]]
    out = np.zeros((len(w), 64), np.uint32)
    for q in range(64):
        b = ((q + 1) * s["KS"] - 32) % (32 * ring.shape[1])
        hi, lo = ring[:, b >> 5], ring[:, ((b >> 5) + 1) % ring.shape[1]]
        x = ((hi << u(b & 31)) | (lo >> u(32 - (b & 31)))) & m
        if s["kind"] == "syav":
            r = (x * u(codes.SYAV_K[q & 3])) & m
            out[:, q] = ((r & u(0x87878787)) * u(0x11) + r) & m
            continue
        x &= u((1 << s["L"]) - 1)
        a, nib = (x * u(codes.STEP_K0[q & 3])) & m, u(0x0F0F0F0F)
        c = (a & nib) + ((a >> u(4)) & nib)
        if s["NN"] == 3:
            c += ((x * u(codes.STEP_K1[q & 3])) & m) & nib
        f = _fine(w[:, 2 * s["KS"] :], s["F"], q)
        out[:, q] = (c * u(s["SC"]) + f * u(s["DELTA"])) & m
    return out.view(np.uint8).reshape(-1, 16, 16)


def _fine(fw, bits, q):
    u = np.uint64
    if bits == 2:
        return (fw[:, q >> 2] >> u(2 * (q & 3))) & u(0x03030303)
    if bits == 4:
        return (fw[:, q >> 1] >> u(4 * (q & 1))) & u(0x0F0F0F0F)
    b0, b1, b2 = (fw[:, 3 * (q >> 3) + i] for i in range(3))
    m3, m7 = u(0x03030303), u(0x07070707)
    lanes = [
        b0 & m7,
        (b0 >> u(3)) & m7,
        b1 & m7,
        (b1 >> u(3)) & m7,
        b2 & m7,
        (b2 >> u(3)) & m7,
        ((b0 >> u(6)) & m3) | ((b1 >> u(4)) & u(0x04040404)),
        ((b1 >> u(7)) & u(0x01010101)) | ((b2 >> u(5)) & u(0x06060606)),
    ]
    return lanes[q & 7]


def _hadamard(b):
    h = np.ones((1, 1))
    while len(h) < b:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(b)


def _signs_of(bits, n):
    return 1.0 - 2.0 * np.unpackbits(bits.view(np.uint8), bitorder="little")[:n]


def _trellis_matrix(rng, code, n, k, isign=None):
    words = rng.integers(
        0, 2**32, (n // 16) * (k // 16) * codes.SPEC[code]["W"], dtype=np.uint64
    ).astype(np.uint32)
    q = _trellis_codes(words, code).reshape(n // 16, k // 16, 16, 16)
    q = q.transpose(0, 2, 1, 3).reshape(n, k) - codes.CENTRE[code]
    rscale = (rng.uniform(0.5, 1.5, n) * 0.03 / q.std()).astype(np.float16)
    isign = _sign_bits(rng, k) if isign is None else isign
    osign = _sign_bits(rng, n)
    rot = min(k & -k, 4096)
    w = q * rscale.astype(np.float64)[:, None]
    w = (w.reshape(-1, rot) @ _hadamard(rot)).reshape(n, k) * _signs_of(isign, k)
    w = (_hadamard(128) @ w.reshape(n // 128, 128, k)).reshape(n, k)
    tensors = {
        "tq_words": codes.repack(words, code, n, k).reshape(n, -1),
        "tq_rscale": rscale.astype(np.float32),
        "tq_isign": isign.reshape(k // rot, rot // 32),
        "tq_osign": osign.reshape(n // 128, 4),
    }
    return tensors, w * _signs_of(osign, n)[:, None]


_TQ = ("tq_words", "tq_rscale", "tq_isign", "tq_osign")


def _word_order(code):
    s = codes.SPEC[code]
    if s["kind"] == "step":
        nf, nc, wc = 2 * s["F"], s["KS"] // 2, 2 * s["KS"]
        groups = [
            [wc + nf * g + i for i in range(nf)] + [nc * g + i for i in range(nc)]
            for g in range(4)
        ]
    else:
        groups = [[s["W"] // 4 * g + i for i in range(s["W"] // 4)] for g in range(4)]
    return [x for g in groups for x in g[:4]] + [x for g in groups for x in g[4:]]


def _trellis_dense(words, rscale, isign, osign):
    n, k = words.shape[0], isign.size * 32
    code = next(
        c for c, sp in codes.SPEC.items() if sp["W"] * k == words.shape[1] * 256
    )
    nw, full = codes.SPEC[code]["W"], k // 512 * 32
    rows = words.reshape(n // 16, -1)
    parts = [
        rows[:, : full * nw].reshape(n // 16, k // 512, nw // 4, 32, 4),
        rows[:, full * nw :].reshape(n // 16, 1, nw // 4, k // 16 - full, 4),
    ]
    tiles = np.concatenate(
        [p.transpose(0, 1, 3, 2, 4).reshape(n // 16, -1, nw) for p in parts], 1
    )
    fitq = np.empty_like(tiles)
    fitq[..., _word_order(code)] = tiles
    q = _trellis_codes(fitq, code).reshape(n // 16, k // 16, 16, 16)
    q = q.transpose(0, 2, 1, 3).reshape(n, k) - codes.CENTRE[code]
    w = q * rscale.astype(np.float64)[:, None]
    rot = isign.shape[-1] * 32
    w = (w.reshape(-1, rot) @ _hadamard(rot)).reshape(n, k) * _signs_of(isign, k)
    w = (_hadamard(128) @ w.reshape(n // 128, 128, k)).reshape(n, k)
    return w * _signs_of(osign, n)[:, None]


def _decoded_twin(out, path):
    weights = {}
    for f in out.glob("*.safetensors"):
        weights.update(mx.load(str(f)))
    suffix = ".gate_up_proj.tq_words"
    for base in {k[: -len(suffix)] for k in weights if k.endswith(suffix)}:
        for proj in ("gate_up_proj", "down_proj"):
            t = [np.array(weights.pop(f"{base}.{proj}.{n}")) for n in _TQ]
            if t[0].ndim == 2:
                w = _trellis_dense(*t)
            else:
                isign = [t[2] if t[2].ndim == 2 else t[2][e] for e in range(len(t[0]))]
                w = np.stack(
                    [
                        _trellis_dense(t[0][e], t[1][e], isign[e], t[3][e])
                        for e in range(len(t[0]))
                    ]
                )
            w = mx.array(w.astype(np.float32)).astype(mx.bfloat16)
            if proj == "down_proj":
                weights[f"{base}.down_proj.weight"] = w
            else:
                half = w.shape[-2] // 2
                weights[f"{base}.gate_proj.weight"] = w[..., :half, :]
                weights[f"{base}.up_proj.weight"] = w[..., half:, :]
    for name in {k[: -len(".tq_words")] for k in weights if k.endswith(".tq_words")}:
        w = _trellis_dense(*[np.array(weights.pop(f"{name}.{n}")) for n in _TQ])
        weights[f"{name}.weight"] = mx.array(w.astype(np.float32)).astype(mx.bfloat16)
    shutil.copytree(
        out, path, ignore=shutil.ignore_patterns("*.safetensors", "*.index.json")
    )
    mx.save_safetensors(str(path / "model.safetensors"), weights)
    config = json.loads((out / "config.json").read_text())
    del config[fmt.CONFIG_KEY]
    (path / "config.json").write_text(json.dumps(config))
    return path


def _trellis_experts(rng, code, n, k, isign=None):
    mats = [_trellis_matrix(rng, code, n, k, isign) for _ in range(8)]
    tensors = {name: np.stack([m[0][name] for m in mats]) for name in mats[0][0]}
    if isign is not None:
        tensors["tq_isign"] = mats[0][0]["tq_isign"]
    return tensors, np.stack([m[1] for m in mats])


def _tiny_trellis_qwen(tmp_path, shared_code):
    moe = shared_code is not None
    config = {
        "model_type": "qwen3_5_moe" if moe else "qwen3_5",
        "hidden_size": 512,
        "intermediate_size": 1024,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "head_dim": 128,
        "linear_num_value_heads": 8,
        "linear_num_key_heads": 1,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "vocab_size": 64,
        "full_attention_interval": 2,
        "max_position_embeddings": 512,
        "tie_word_embeddings": False,
    }
    if moe:
        config.update(
            num_experts=8,
            num_experts_per_tok=2,
            shared_expert_intermediate_size=512,
            moe_intermediate_size=512,
        )
    module = qwen3_5_moe if moe else qwen3_5
    mx.random.seed(3)
    model = module.Model(module.ModelArgs.from_dict(config))
    model.set_dtype(mx.bfloat16)
    weights = dict(tree_flatten(model.parameters()))
    twin = dict(weights)
    rng = np.random.default_rng(0)
    code = "t3" if moe else "t3p5"

    def store(path, tensors, dense):
        weights.update({f"{path}.{n}": mx.array(v) for n, v in tensors.items()})
        for name, w in dense.items():
            weights.pop(f"{name}.weight")
            twin[f"{name}.weight"] = mx.array(w.astype(np.float32)).astype(mx.bfloat16)

    for key, w in list(weights.items()):
        path = key.removesuffix(".weight")
        if ".layers." not in key or w.ndim != 2 or w.shape[0] % 128:
            continue
        if not (moe and ".mlp." in key):
            tensors, dense = _trellis_matrix(rng, code, *w.shape)
            store(path, tensors, {path: dense})
    tied_router = mx.zeros((8, 512), dtype=mx.bfloat16)
    for layer in range(2) if moe else ():
        mlp = f"language_model.model.layers.{layer}.mlp"
        weights[f"{mlp}.gate.weight"] = twin[f"{mlp}.gate.weight"] = tied_router
        isign = _sign_bits(rng, 512)
        experts = {
            "switch_mlp.gate_up_proj": _trellis_experts(rng, code, 1024, 512, isign),
            "switch_mlp.down_proj": _trellis_experts(rng, code, 512, 512),
            "shared_expert.gate_up_proj": _trellis_matrix(
                rng, shared_code, 1024, 512, isign
            ),
            "shared_expert.down_proj": _trellis_matrix(rng, shared_code, 512, 512),
        }
        for name, (tensors, dense) in experts.items():
            group, proj = name.split(".")
            split = {"gate_proj": dense[..., :512, :], "up_proj": dense[..., 512:, :]}
            if proj == "down_proj":
                split = {"down_proj": dense}
            store(
                f"{mlp}.{name}",
                tensors,
                {f"{mlp}.{group}.{p}": w for p, w in split.items()},
            )
    path = tmp_path / ("moe" if moe else "dense")
    path.mkdir()
    mx.save_safetensors(str(path / "model.safetensors"), weights)
    config[fmt.CONFIG_KEY] = {"version": fmt.TRELLIS_VERSION}
    (path / "config.json").write_text(json.dumps(config))
    ref = module.Model(module.ModelArgs.from_dict(config))
    ref.load_weights(list(twin.items()))
    return path, config, ref


@pytest.mark.parametrize(
    "shared_code", [None, "t3", "t4"], ids=["dense", "moe", "moe-shared-t4"]
)
def test_trellis_checkpoint_matches_its_decoded_weights(
    tmp_path, monkeypatch, shared_code
):
    call = Qwen3_5BatchInvariantForward.__call__
    if getattr(call, "_omlx_oqh", False):
        monkeypatch.setattr(Qwen3_5BatchInvariantForward, "__call__", call.__wrapped__)
    path, config, ref = _tiny_trellis_qwen(tmp_path, shared_code)
    require_native(config)
    install_load_hook()
    model, _ = load_model(path)
    assert getattr(Qwen3_5BatchInvariantForward.__call__, "_omlx_oqh", False)

    ids = mx.array([[(7 * i + 3) % 64 for i in range(24)]])
    want = ref(ids).astype(mx.float32)
    assert _rel(model(ids).astype(mx.float32), want) < 0.06
    cache = make_prompt_cache(model)
    model(ids[:, :22], cache=cache)
    step = mx.concatenate(
        [model(ids[:, i : i + 1], cache=cache) for i in (22, 23)], axis=1
    )
    assert _rel(step.astype(mx.float32), want[:, 22:]) < 0.06
    if shared_code:
        layer, twin = model.language_model.model.layers[0], ref.language_model.model
        assert type(layer).__name__.startswith("Oqh")
        router = mx.random.normal((8, 512)).astype(mx.bfloat16)
        layer.mlp.gate.weight = twin.layers[0].mlp.gate.weight = router
        for rows in (3, 24, 300):
            h = mx.random.normal((1, rows, 512)).astype(mx.bfloat16)
            assert _rel(layer.mlp(h), twin.layers[0].mlp(h)) < 0.03


@pytest.mark.parametrize("k", [4096, 640, 2304])
@pytest.mark.parametrize("code", ["t2", "t2p5", "t3p5", "t4"])
def test_trellis_linear_matches_its_decoded_weights(code, k):
    tensors, dense = _trellis_matrix(np.random.default_rng(1), code, 256, k)
    linear = TrellisLinear("p", {f"p.{n}": mx.array(v) for n, v in tensors.items()})
    weight = mx.array(dense.astype(np.float32))
    assert _rel(linear.kernels()[1].weight(), weight) < 0.01
    for rows in (1, 3, 8, 40, gemm.EXPAND_ROWS):
        x = mx.random.normal((rows, k)).astype(mx.bfloat16)
        assert _rel(linear(x), x.astype(mx.float32) @ weight.T) < 0.02
    prefill = linear.kernels()[1]
    assert prefill.expands(gemm.EXPAND_ROWS_SIMD) == (not prefill.nax)
    assert not prefill.expands(gemm.EXPAND_ROWS_SIMD - 1)
    assert prefill.expands(gemm.EXPAND_ROWS)
    x = mx.random.normal((12, k)).astype(mx.bfloat16)
    rows = mx.concatenate([linear(r[None]) for r in x])
    with exact_rows():
        assert mx.array_equal(linear(x), rows)
    set_verify_qmm_armed(True, row_exact=True)
    try:
        assert mx.array_equal(linear(x), rows)
    finally:
        set_verify_qmm_armed(False)


def test_trellis_linear_nax_routes_verify_rows(monkeypatch):
    rng = np.random.default_rng(11)
    tensors, _ = _trellis_matrix(rng, "t4", 256, 1024)
    linear = TrellisLinear("p", {f"p.{n}": mx.array(v) for n, v in tensors.items()})
    decode, prefill = linear.kernels()
    monkeypatch.setattr(prefill, "nax", True)
    object.__setattr__(
        linear,
        "_nax",
        lambda flat, rotated: mx.full((flat.shape[0], 256), 7.0, mx.bfloat16),
    )
    x3, x4, x16 = (
        mx.random.normal((1, rows, 1024)).astype(mx.bfloat16) for rows in (3, 4, 16)
    )
    assert mx.array_equal(linear(x4), mx.full((1, 4, 256), 7.0, mx.bfloat16))
    assert mx.array_equal(linear(x16), mx.full((1, 16, 256), 7.0, mx.bfloat16))
    assert mx.array_equal(linear(x3), linear._decoded(x3, decode).astype(x3.dtype))
    with exact_rows():
        assert mx.array_equal(linear(x4), linear._decoded(x4, decode).astype(x4.dtype))


@pytest.mark.skipif(not is_nax_available(), reason="needs tensor units")
def test_a8_prefill_pads_to_int8_row_tiles():
    prefill = _trellis_linear(np.random.default_rng(17), 128, 512).kernels()[1]
    x = mx.random.normal((320, 512)).astype(mx.bfloat16)
    packed = prefill.quantize(x[:265])
    assert [a.shape for a in packed] == [(288, 512), (288, 1), (288, 1)]
    assert prefill.rotate(x[:265])[0].shape == (320, 512)
    full = prefill.a8(320, prefill.quantize(x))
    assert mx.array_equal(prefill.a8(265, packed), full[:265])


@pytest.mark.skipif(not is_nax_available(), reason="needs tensor units")
@pytest.mark.parametrize(
    "code,width",
    [("t4", 1536), ("t4", 1024), ("t4", 2048), ("t6", 1024)],
)
def test_trellis_swiglu_matches_separate_bf16_activation_and_down(code, width):
    rng = np.random.default_rng(42)
    mlp = nn.Module()
    mlp.gate_proj = _trellis_linear(rng, width, 512)
    mlp.up_proj = _trellis_linear(rng, width, 512)
    mlp.down_proj = _trellis_linear(rng, 512, width, code=code)
    qwen35_oq_a8._tag_modules(mlp, qwen35_oq_a8.OqA8Config())
    x = mx.array(rng.standard_normal((1, 265, 512)), dtype=mx.bfloat16)
    swiglu = qwen35_oq_a8._swiglu()
    expected = mlp.down_proj(swiglu(mlp.gate_proj(x), mlp.up_proj(x)))
    got = qwen35_oq_a8.oq_a8_mlp(mlp, x, swiglu)
    assert mx.array_equal(got.view(mx.uint16), expected.view(mx.uint16))


@pytest.mark.skipif(not is_nax_available(), reason="needs tensor units")
def test_trellis_gdn_norm_gate_matches_separate_bf16_projection():
    rng = np.random.default_rng(42)
    proj = _trellis_linear(rng, 256, 2048)
    qwen35_oq_a8._tag_modules(proj, qwen35_oq_a8.OqA8Config())
    language = importlib.import_module("mlx_vlm.models.qwen3_5.language")
    norm = language.Qwen3_5RMSNormGated(128)
    norm.weight = mx.array(rng.uniform(0.7, 1.3, 128), dtype=mx.bfloat16)
    x, z = (
        mx.array(rng.standard_normal((1, 265, 16, 128)) * scale, dtype=mx.bfloat16)
        for scale in (0.02, 3.0)
    )
    expected = proj(norm(x, z).reshape(1, 265, -1))
    got = proj.trellis_norm_gate(x, z, norm)
    assert mx.array_equal(got.view(mx.uint16), expected.view(mx.uint16))


@pytest.mark.skipif(not is_nax_available(), reason="needs tensor units")
@pytest.mark.parametrize("code", sorted(codes.SPEC.keys() - {"t6"}))
def test_a8_direct_matches_expanded_weights(code):
    tensors, _ = _trellis_matrix(np.random.default_rng(42), code, 256, 1536)
    linear = TrellisLinear("p", {f"p.{k}": mx.array(v) for k, v in tensors.items()})
    prefill = linear.kernels()[1]
    x = mx.random.normal((2048, 1536)).astype(mx.bfloat16)
    full = prefill.a8(2048, prefill.quantize(x))
    short = prefill.a8(511, prefill.quantize(x[:511]))
    assert mx.array_equal(short.view(mx.uint16), full[:511].view(mx.uint16))


@pytest.mark.skipif(not is_nax_available(), reason="needs tensor units")
@pytest.mark.parametrize("code", ["t2", "t4", "t5"])
def test_a8_prefill_multiplies_int8_rows_in_the_rotated_basis(code):
    rng = np.random.default_rng(17)
    isign = _sign_bits(rng, 1536)
    siblings, dense = nn.Module(), {}
    for name, n, c in (("fine", 128, "t6"), ("gate", 256, code), ("up", 384, code)):
        tensors, w = _trellis_matrix(rng, c, n, 1536, isign)
        dense[name] = mx.array(w.astype(np.float32))
        setattr(
            siblings,
            name,
            TrellisLinear(
                name, {f"{name}.{k}": mx.array(v) for k, v in tensors.items()}
            ),
        )
    install(siblings)
    x = mx.random.normal((1, 300, 1536)).astype(mx.bfloat16)
    plain = {name: getattr(siblings, name)(x) for name in dense}
    mx.eval(plain)
    qwen35_oq_a8._tag_modules(siblings, qwen35_oq_a8.OqA8Config(min_tokens=300))
    for name, w in dense.items():
        y = getattr(siblings, name)(x)
        assert mx.array_equal(y, plain[name]) == (name == "fine")
        assert _rel(y, x.astype(mx.float32) @ w.T) < 0.02
        assert mx.array_equal(getattr(siblings, name)(x[:, :299]), plain[name][:, :299])


def _live(count):
    return mx.array([count], dtype=mx.uint32)


@pytest.mark.parametrize("total", [5, 8, 9])
def test_trellis_linear_window_skips_the_passes_past_the_live_rows(total):
    tensors, _ = _trellis_matrix(np.random.default_rng(7), "t4", 256, 2048)
    linear = TrellisLinear("p", {f"p.{n}": mx.array(v) for n, v in tensors.items()})
    x = mx.random.normal((1, total, 2048)).astype(mx.bfloat16)
    each = -(-total // gemv.passes(total))
    set_verify_qmm_armed(True, row_exact=True)
    try:
        want = linear(x)
        rows = [linear(r) for r in mx.split(x, total, axis=1)]
        assert mx.array_equal(want, mx.concatenate(rows, axis=1))
        for live in range(1, total + 1):
            with live_rows.window(_live(live), total):
                got = linear(x)
            assert mx.array_equal(got[:, :live], want[:, :live])
            first_dead = -(-live // each) * each
            assert not mx.any(got[:, first_dead:] != 0)
        with live_rows.window(_live(1), total + 1):
            assert mx.array_equal(linear(x), want)
        with live_rows.window(_live(1), total), live_rows.paused():
            assert mx.array_equal(linear(x), want)
    finally:
        set_verify_qmm_armed(False)


def test_trellis_launches_keep_no_state_between_calls():
    tensors, _ = _trellis_matrix(np.random.default_rng(5), "t4", 256, 2048)
    linear = TrellisLinear("p", {f"p.{n}": mx.array(v) for n, v in tensors.items()})
    xs = [mx.random.normal((1, rows, 2048)).astype(mx.bfloat16) for rows in (3, 40)]
    alone = [linear(x) for x in xs]
    mx.eval(alone)
    compiled = mx.compile(linear)
    for x, want in zip(xs, alone):
        assert mx.array_equal(compiled(x), want)
    for x, want in zip(xs, alone):
        assert mx.array_equal(linear(x), want)
    assert mx.array_equal(linear(xs[0][:, :2]), alone[0][:, :2])
    batch = [mx.random.normal((1, 3, 2048)).astype(mx.bfloat16) for _ in range(8)]
    alone = [linear(x) for x in batch]
    mx.eval(alone)
    together = [linear(x) for x in batch]
    mx.eval(together)
    assert all(mx.array_equal(a, b) for a, b in zip(together, alone))


def test_stacked_siblings_decode_like_each_matrix():
    rng = np.random.default_rng(3)
    isign = _sign_bits(rng, 2048)
    tensors = [
        _trellis_matrix(rng, "t4", n, 2048, isign)[0] for n in (256, 128, 128, 128)
    ]
    siblings = nn.Module()
    for name, t in zip("qkvi", tensors):
        setattr(
            siblings,
            name,
            TrellisLinear(name, {f"{name}.{k}": mx.array(v) for k, v in t.items()}),
        )
    xs = [mx.random.normal((1, rows, 2048)).astype(mx.bfloat16) for rows in (1, 3)]
    want = [[getattr(siblings, name)(x) for name in "qkvi"] for x in xs]
    wide = mx.random.normal((1, 9, 2048)).astype(mx.bfloat16)
    with exact_rows():
        want_wide = [getattr(siblings, name)(wide) for name in "qkvi"]
    mx.eval(want_wide)
    install(siblings)
    assert len({id(getattr(siblings, name)._group[0]) for name in "qkvi"}) == 1
    for x, expected in zip(xs, want):
        for name, y in zip("qkvi", expected):
            assert mx.array_equal(getattr(siblings, name)(x), y)
    with exact_rows():
        for name, y in zip("qkvi", want_wide):
            assert mx.array_equal(getattr(siblings, name)(wide), y)
        for live in (2, 4, 6):
            with live_rows.window(_live(live), 9):
                got = [getattr(siblings, name)(wide) for name in "qkvi"]
            for y, expected in zip(got, want_wide):
                assert mx.array_equal(y[:, :live], expected[:, :live])


def test_dense_rows_gives_every_row_the_one_row_result():
    weight = (mx.random.normal((32, 2048)) * 0.02).astype(mx.bfloat16)
    x = mx.random.normal((1, 3, 2048)).astype(mx.bfloat16)
    dense = gemv.DenseRows(weight)
    rows = dense(x)
    assert mx.array_equal(
        rows, mx.concatenate([dense(x[:, i : i + 1]) for i in range(3)], axis=1)
    )
    assert _rel(rows, x @ weight.T) < 0.01
    for live in (1, 2, 3):
        with live_rows.window(_live(live), 3):
            assert mx.array_equal(dense(x)[:, :live], rows[:, :live])


def _isolate_qwen4_runtime(monkeypatch):
    apply_mlx_vlm_qwen4_exp_compat_patch()
    language = importlib.import_module("mlx_vlm.models.qwen4_exp.language")
    monkeypatch.setattr(language, "_PLE_RUNTIME_MODEL_PATH", None)
    monkeypatch.setattr(language, "_PLE_RUNTIME_MODE", "resident")
    monkeypatch.setattr(language, "_MTP_RUNTIME", language.Qwen4ExpMTPRuntime())


def _tiny_qwen4_exp(tmp_path, **text):
    """A tiny Qwen4-Exp source whose experts the oQh kernels can serve."""
    from dataclasses import asdict

    from mlx.utils import tree_flatten

    from tests.test_mlx_vlm_qwen4_exp_compat import _tiny_config

    # _tiny_config installs the vendored Qwen4-Exp model first.
    cfg = _tiny_config()
    from mlx_vlm.models.qwen4_exp.language import configure_ple_runtime
    from mlx_vlm.models.qwen4_exp.qwen4_exp import Model

    cfg.text_config.hidden_size = 256
    # 384 = 3 x 128: the down projection rotates 128-wide blocks, as in
    # Qwen3.8-Flash-Next (640 = 5 x 128).
    cfg.text_config.moe_intermediate_size = 384
    cfg.text_config.shared_expert_intermediate_size = 384
    cfg.text_config.linear_key_head_dim = 32
    cfg.text_config.linear_value_head_dim = 32
    for key, value in text.items():
        setattr(cfg.text_config, key, value)
    source = tmp_path / "source"
    source.mkdir()
    configure_ple_runtime(source, mode="resident")
    mx.random.seed(7)
    model = Model(cfg)
    model.eval()
    weights = {
        k: v.astype(mx.bfloat16) if v.dtype == mx.float32 else v
        for k, v in tree_flatten(model.parameters())
    }
    config = asdict(cfg)
    config["architectures"] = ["Qwen4ExpForConditionalGeneration"]
    (source / "config.json").write_text(json.dumps(config))
    mx.save_safetensors(str(source / "model.safetensors"), weights)
    (source / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "model.safetensors" for k in weights}})
    )
    tokens = mx.array([[1, 2, 3, 4, 5, 6], [2, 3, 4, 5, 6, 7]], dtype=mx.int32)
    return source, tokens


def test_qwen4_exp_streamed_sensitivity_matches_resident(tmp_path, monkeypatch):
    _isolate_qwen4_runtime(monkeypatch)
    source, tokens = _tiny_qwen4_exp(tmp_path)
    config = json.loads((source / "config.json").read_text())
    _assert_streamed_sensitivity_matches(
        monkeypatch,
        source,
        config,
        tokens,
        lambda: oq._load_calibration_model(str(source), dict(config))[0],
    )


def test_glm5_next_4bit_sensitivity_at_prefill_length(tmp_path, monkeypatch):
    source, _ = _tiny_glm5_next(tmp_path, num_key_value_heads=2)
    monkeypatch.setattr("mlx_lm.tokenizer_utils.load", lambda *a, **kw: object())
    config = json.loads((source / "config.json").read_text())
    model, _ = oq._load_calibration_model(str(source), dict(config))
    nn.quantize(
        model,
        group_size=64,
        bits=4,
        class_predicate=lambda _, m: isinstance(m, nn.Linear)
        and m.weight.shape[-1] % 64 == 0,
    )
    tokens = (mx.arange(256).reshape(2, 128) % 120 + 1).astype(mx.int32)
    monkeypatch.setattr(oq, "_load_calibration_data", lambda *a, **kw: tokens)

    scores = oq._measure_sensitivity_from_model(model, object(), config, 3)

    assert sorted(scores) == [0, 1]
    assert all(np.isfinite(v) and v > 0 for v in scores.values())


def test_glm5_next_streamed_sensitivity_matches_resident(tmp_path, monkeypatch):
    source, tokens = _tiny_glm5_next(tmp_path, num_key_value_heads=2)
    weights = mx.load(str(source / "model.safetensors"))
    mx.save_safetensors(
        str(source / "model.safetensors"),
        {k: v.astype(mx.float32) for k, v in weights.items()},
    )
    monkeypatch.setattr("mlx_lm.tokenizer_utils.load", lambda *a, **kw: object())
    config = json.loads((source / "config.json").read_text())
    _assert_streamed_sensitivity_matches(
        monkeypatch,
        source,
        config,
        tokens,
        lambda: oq._load_calibration_model(str(source), dict(config))[0],
    )


@pytest.mark.parametrize("streamed", [True, False])
def test_qwen4_exp_final_mixer_and_head_imatrix(tmp_path, monkeypatch, streamed):
    from omlx import oq

    _isolate_qwen4_runtime(monkeypatch)
    source, tokens = _tiny_qwen4_exp(tmp_path)
    monkeypatch.setattr(oq, "_load_calibration_data", lambda *a, **kw: tokens)
    monkeypatch.setattr("mlx_lm.tokenizer_utils.load", lambda *a, **kw: object())
    out = tmp_path / f"oq-{streamed}"
    oq.quantize_oq_streaming(
        str(source),
        str(out),
        4,
        enhanced=True,
        stream_calibration=streamed,
        imatrix_num_samples=2,
        imatrix_seq_length=6,
        sensitivity_map_override={0: 1, 1: 1},
    )
    report = json.loads((out / "oq_imatrix_report.json").read_text())
    assert report["missing"] == []
    assert report["refine"]["status"] == "done"
    assert report["refine"]["tensors"] >= 31


def test_imatrix_report_records_sensitivity_map(tmp_path, monkeypatch):
    _isolate_qwen4_runtime(monkeypatch)
    source, tokens = _tiny_qwen4_exp(tmp_path)
    monkeypatch.setattr(oq, "_load_calibration_data", lambda *a, **kw: tokens)
    monkeypatch.setattr("mlx_lm.tokenizer_utils.load", lambda *a, **kw: object())

    def build(name, **kwargs):
        out = tmp_path / name
        oq.quantize_oq_streaming(
            str(source),
            str(out),
            4,
            enhanced=True,
            stream_calibration=True,
            imatrix_num_samples=2,
            imatrix_seq_length=6,
            **kwargs,
        )
        report = json.loads((out / "oq_imatrix_report.json").read_text())
        plan = json.loads((out / "config.json").read_text())["quantization"]
        return report, plan

    measured, measured_plan = build("measured")
    assert measured["sensitivity_source"] == "streaming"

    override, _ = build("override", sensitivity_map_override={0: 2.0, 1: 0.5})
    assert override["sensitivity_source"] == "override"
    assert override["sensitivity"] == {"0": 2.0, "1": 0.5}

    (source / "oq_sensitivity_map.json").write_text(json.dumps(measured["sensitivity"]))
    replayed, replayed_plan = build("replayed")
    assert replayed["sensitivity_source"] == "source_file"
    assert replayed["sensitivity"] == measured["sensitivity"]
    assert replayed_plan == measured_plan


def _tiny_qwen4_final_mixer():
    from tests.test_mlx_vlm_qwen4_exp_compat import _tiny_config

    # _tiny_config installs the vendored Qwen4-Exp model first.
    cfg = _tiny_config()
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpGatedResidual

    return Qwen4ExpGatedResidual(cfg.text_config, use_combine=False)


def test_qwen4_exp_imatrix_keeps_mixer_when_head_capture_is_skipped():
    from omlx import oq

    mixer = _tiny_qwen4_final_mixer()
    root = nn.Module()
    root.language_model = nn.Module()
    root.language_model.model = nn.Module()
    root.language_model.model.hyper_connection_mixer = mixer
    root.language_model.lm_head = nn.Linear(32, 64, bias=False)
    collector = oq.OQImatrixCollector(skip=frozenset({"language_model.lm_head"}))
    collector.install(root)
    down = "language_model.model.hyper_connection_mixer.input_mix_weight_down"
    try:
        assert (
            oq._collect_qwen4_exp_lm_head_imatrix(
                root, mx.random.normal((1, 3, 64)), collector
            )
            is False
        )
        assert down in collector.entries
    finally:
        collector.restore(root)


def test_qwen4_exp_refine_without_head_spec_still_processes_mixer():
    from omlx import oq

    mixer = _tiny_qwen4_final_mixer()
    root = nn.Module()
    root.language_model = nn.Module()
    root.language_model.model = nn.Module()
    core = root.language_model.model
    core.hyper_connection_mixer = mixer
    core.layers = []
    root.language_model.lm_head = nn.Linear(32, 64, bias=False)
    down = "language_model.model.hyper_connection_mixer.input_mix_weight_down"
    weight = mixer.input_mix_weight_down.weight
    packed, scales, biases = mx.quantize(weight, group_size=64, bits=4)
    reads, writes = [], []

    class Writer:
        def spec(self, name):
            return (4, 64) if name == down else None

        def read(self, name):
            reads.append(name)
            return packed, scales, biases

        def write(self, name, value):
            writes.append(name)

    stats = {
        "tensors": 0,
        "kept": 0,
        "before": 0.0,
        "after": 0.0,
        "quantized": 0,
    }
    oq._refine_head(
        root,
        core.layers,
        [mx.random.normal((1, 3, 64))],
        Writer(),
        stats,
    )
    assert reads == [down]
    assert stats["tensors"] + stats["kept"] == 1
    assert writes == ([down] if stats["tensors"] else [])


@pytest.mark.parametrize("group_size", [None, 128], ids=["row", "group"])
def test_qwen4_exp_experts_load(tmp_path, monkeypatch, group_size):
    from mlx.utils import tree_flatten
    from mlx_vlm.models.qwen3_5.speculative_verifier import (
        Qwen3_5BatchInvariantForward,
    )
    from mlx_vlm.utils import load_model

    from omlx.patches.mlx_vlm_qwen4_exp_compat import configure_qwen4_exp_runtime

    _isolate_qwen4_runtime(monkeypatch)
    source, tokens = _tiny_qwen4_exp(tmp_path)
    out, twin = _oqh_checkpoint(tmp_path, source, _ROUTED_ROLES, group_size)
    install_load_hook()
    models = {}
    for name, path in (("oqh", out), ("twin", twin)):
        configure_qwen4_exp_runtime(path, mode="resident", mtp_enabled=False)
        models[name] = load_model(path, lazy=False, strict=True)
    switches = [
        m for _, m in models["oqh"].named_modules() if hasattr(m, "oqh_experts")
    ]
    assert len(switches) == 2
    assert not any("rscale" in k for k, _ in tree_flatten(models["twin"].parameters()))
    want = models["twin"](tokens).logits.astype(mx.float32)
    assert _rel(models["oqh"](tokens).logits, want) < 0.03

    # Row-exact MTP verify runs the experts with the one-token decode arithmetic.
    switch = switches[0]
    x = mx.random.normal((1, 3, 256)).astype(mx.bfloat16)
    inds = mx.array([[[0, 3], [1, 2], [3, 1]]])
    verify = Qwen3_5BatchInvariantForward._switch_glu(None, switch, x, inds)
    for i in range(3):
        one = switch(x[:, i : i + 1], inds[:, i : i + 1])
        assert mx.array_equal(verify[:, i : i + 1], one)


def _tiny_glm5_next(tmp_path, **overrides):
    """A tiny GLM-5.3 source with one sparse layer the oQh kernels can serve."""
    from mlx.utils import tree_flatten

    from omlx.patches import mlx_vlm_glm5_next_compat
    from tests.test_mlx_vlm_glm5_next_compat import _tiny_config

    mlx_vlm_glm5_next_compat.apply_mlx_vlm_glm5_next_compat_patch()
    from mlx_vlm.models.glm5_next import Model

    cfg = _tiny_config()
    text = cfg.text_config
    text.hidden_size = 256
    text.moe_intermediate_size = 256
    text.n_routed_experts = 4
    text.n_shared_experts = 1
    text.first_k_dense_replace = 1
    text.mlp_layer_types = ["dense", "sparse"]
    text.index_topk = 2048
    for key, value in overrides.items():
        setattr(text, key, value)
    source = tmp_path / "source"
    source.mkdir()
    mx.random.seed(11)
    model = Model(cfg)
    weights = {
        k: v.astype(mx.bfloat16) if v.dtype == mx.float32 else v
        for k, v in tree_flatten(model.parameters())
    }
    config = dict(vars(text))
    config["linear_attn_config"] = {
        "num_heads": text.linear_num_heads,
        "head_dim": text.linear_head_dim,
        "short_conv_kernel_size": text.linear_conv_kernel_dim,
        "gate_lower_bound": text.linear_lower_bound,
    }
    payload = {
        "model_type": "glm5_next",
        "architectures": ["Glm5NextForCausalLM"],
        "text_config": config,
    }
    (source / "config.json").write_text(json.dumps(payload))
    mx.save_safetensors(str(source / "model.safetensors"), weights)
    tokens = mx.array([[1, 2, 3, 4, 5, 6], [2, 3, 4, 5, 6, 7]], dtype=mx.int32)
    return source, tokens


@pytest.mark.parametrize("group_size", [None, 128], ids=["row", "group"])
def test_glm5_next_experts_load(tmp_path, group_size):
    from mlx.utils import tree_flatten
    from mlx_vlm.utils import load_model

    source, tokens = _tiny_glm5_next(tmp_path)
    out, twin = _oqh_checkpoint(tmp_path, source, _ROUTED_ROLES, group_size, True)
    install_load_hook()
    oqh_model = load_model(out, lazy=False, strict=True)
    twin_model = load_model(twin, lazy=False, strict=True)
    switches = [m for _, m in oqh_model.named_modules() if hasattr(m, "oqh_experts")]
    assert len(switches) == 1
    assert not any("rscale" in k for k, _ in tree_flatten(twin_model.parameters()))
    want = twin_model(tokens).logits.astype(mx.float32)
    assert _rel(oqh_model(tokens).logits, want) < 0.03

    # GLM passes its routing scores; the decode rows match one-token calls.
    switch = switches[0]
    x = mx.random.normal((1, 3, 256)).astype(mx.bfloat16)
    inds = mx.array([[[0, 3], [1, 2], [3, 1]]])
    scores = mx.full((1, 3, 2), 0.5, dtype=mx.float32)
    rows = switch(x, inds, scores=scores, weighted_sum=True)
    for i in range(3):
        one = switch(x[:, i : i + 1], inds[:, i : i + 1], scores=scores[:, i : i + 1])
        assert mx.array_equal(rows[:, i : i + 1], one)


@pytest.mark.parametrize("group_size", [None, 128], ids=["row", "group"])
def test_glm5_next_fused_decode_kernels_read_oqh_experts(glm5_fused_decode, group_size):
    from omlx.oqh import runtime
    from tests.test_mlx_vlm_glm5_next_compat import _tiny_config

    language = glm5_fused_decode
    # The fused kernels need 512-aligned inputs at 4 bits; the router kernel
    # needs 16 or more experts and fewer than 16 inputs per expert.
    text = _tiny_config().text_config
    text.hidden_size = 512
    text.moe_intermediate_size = 512
    text.n_routed_experts = 64
    text.n_shared_experts = 1
    text.num_experts_per_tok = 2
    text.swiglu_limit = 10.0
    moe = language.Glm5NextMoE(text)
    moe.switch_mlp.gate_proj = _switch(64, 512, 512, "in", 1, group_size)
    moe.switch_mlp.up_proj = _switch(64, 512, 512, "in", 2, group_size)
    moe.switch_mlp.down_proj = _switch(64, 512, 512, "down", 3, group_size)
    moe.shared_experts.set_dtype(mx.bfloat16)
    nn.quantize(moe.shared_experts, group_size=64, bits=4)
    moe.gate.weight = mx.random.normal(moe.gate.weight.shape)
    runtime._install_mlp(moe.switch_mlp)
    mx.eval(moe.parameters())

    def reference(x):
        indices, scores = moe.gate(x)
        y = moe.switch_mlp(x, indices)
        y = (y * scores[..., None].astype(y.dtype)).sum(axis=-2)
        return (y + moe.shared_experts(x)).astype(mx.float32)

    x = (mx.random.normal((1, 1, 512)) * 4).astype(mx.bfloat16)
    fused = moe._decode_select(x)
    assert fused is not None
    assert _rel(fused, reference(x)) < 0.03
    rows = (mx.random.normal((1, 3, 512)) * 4).astype(mx.bfloat16)
    indices, scores = moe.gate(rows)
    verify = moe._decode_experts(rows, indices, scores)
    assert verify is not None
    assert _rel(verify, reference(rows)) < 0.03


def _trellis_linear(rng, n, k, isign=None, code="t4"):
    tensors = _trellis_matrix(rng, code, n, k, isign)[0]
    return TrellisLinear("p", {f"p.{name}": mx.array(v) for name, v in tensors.items()})


@pytest.mark.parametrize("verify", [False, True])
def test_glm5_next_kda_decode_step_runs_on_trellis_projections(
    glm5_fused_decode, monkeypatch, verify
):
    language = glm5_fused_decode
    rng = np.random.default_rng(40)
    layer = _kda_layer(seed=40)
    isign = _sign_bits(rng, 1024)
    for name, n in (
        ("q_proj", 1024),
        ("k_proj", 1024),
        ("v_proj", 1024),
        ("g_a_proj", 128),
    ):
        setattr(layer, name, _trellis_linear(rng, n, 1024, isign))
    fg = layer.forget_gate
    fg.f_a_proj = _trellis_linear(rng, 128, 1024, isign)
    fg.f_b_proj = _trellis_linear(rng, 1024, 128)
    layer.g_b_proj = _trellis_linear(rng, 1024, 128)
    install(layer)
    if verify:
        assert glm5_next_vlm_runtime.apply() and apply_verify_qmm_patch()
    fused_cache, reference_cache = _arrays_cache(), _arrays_cache()
    prompt = (mx.random.normal((1, 12, 1024)) * 0.8).astype(mx.bfloat16)
    monkeypatch.setattr(language, "_DECODE_FUSION", False)
    for cache in (fused_cache, reference_cache):
        mx.eval(layer(prompt, cache=cache))
    sink = {"gdn_sink": []} if verify else {}
    for width in (1, 1, 4, 1, 8):
        x = mx.random.normal((1, width, 1024)).astype(mx.bfloat16)
        set_verify_qmm_armed(verify)
        try:
            monkeypatch.setattr(language, "_DECODE_FUSION", False)
            reference = layer(x, cache=reference_cache, **sink)
            monkeypatch.setattr(language, "_DECODE_FUSION", True)
            before = glm_kernels.STATS["kda"]
            fused = layer(x, cache=fused_cache, **sink)
        finally:
            set_verify_qmm_armed(False)
        assert glm_kernels.STATS["kda"] == before + 1
        for a, b in ((fused, reference), (fused_cache[1], reference_cache[1])):
            assert mx.array_equal(a, b).item(), width


def test_glm5_next_trellis_moe_folds_the_shared_expert(glm5_fused_decode):
    language = glm5_fused_decode
    text = _tiny_config().text_config
    text.hidden_size, text.moe_intermediate_size = 512, 256
    text.n_routed_experts, text.n_shared_experts = 8, 1
    text.num_experts_per_tok, text.swiglu_limit = 2, 10.0
    moe = language.Glm5NextMoE(text)
    rng = np.random.default_rng(9)
    post = _sign_bits(rng, 512)
    weights = {}
    for proj, n, k, isign in (
        ("gate_up_proj", 512, 512, post),
        ("down_proj", 512, 256, None),
    ):
        tensors = _trellis_experts(rng, "t4", n, k, isign)[0]
        weights.update({f"e.{proj}.{name}": mx.array(v) for name, v in tensors.items()})
    moe.switch_mlp = TrellisExperts(moe.switch_mlp, "e", weights)
    shared = moe.shared_experts
    shared.gate_proj = _trellis_linear(rng, 256, 512, post)
    shared.up_proj = _trellis_linear(rng, 256, 512, post)
    shared.down_proj = _trellis_linear(rng, 512, 256)
    install(moe)
    x = (mx.random.normal((1, 3, 512)) * 2).astype(mx.bfloat16)
    indices = mx.array([[[0, 3], [1, 2], [3, 1]]], dtype=mx.uint32)
    scores = mx.array([[[0.7, 0.3], [0.5, 0.5], [0.2, 0.8]]], dtype=mx.float32)
    want = moe.switch_mlp(x, indices, scores=scores, weighted_sum=True) + shared(x)
    rows = moe._trellis_experts(x, indices, scores)
    assert _rel(rows, want) < 0.01
    for i in range(3):
        one = moe._trellis_experts(
            x[:, i : i + 1], indices[:, i : i + 1], scores[:, i : i + 1]
        )
        assert mx.array_equal(rows[:, i : i + 1], one).item()


def test_trellis_moe_adds_a_float16_residual_without_bf16_rounding():
    rng = np.random.default_rng(11)
    weights = {}
    for proj, n, k, isign in (
        ("gate_up_proj", 512, 512, _sign_bits(rng, 512)),
        ("down_proj", 512, 256, None),
    ):
        tensors = _trellis_experts(rng, "t4", n, k, isign)[0]
        weights.update({f"e.{proj}.{name}": mx.array(v) for name, v in tensors.items()})
    block = TrellisExperts(nn.Module(), "e", weights).kernels(2)
    for rows in (3, 80, 300):
        x = (mx.random.normal((rows, 512)) * 0.1).astype(mx.float16)
        inds = mx.argsort(mx.random.uniform(shape=(rows, 8)), axis=-1)[:, :2]
        scores = mx.full((rows, 2), 0.5, dtype=mx.float16)
        steps = mx.arange(rows * 512).reshape(rows, 512) % 64
        residual = (1 + steps * 2.0**-10).astype(mx.float16)
        want = residual.astype(mx.float32) + block(x, inds, scores).astype(mx.float32)
        got = block(x, inds, scores, residual)
        assert got.dtype == mx.float16
        assert mx.max(mx.abs(got.astype(mx.float32) - want)).item() <= 2.0**-10


def _routed_trellis_moe(rng):
    experts, hidden, inter, w = 128, 512, 128, codes.SPEC["t3"]["W"]

    def stack(lead, n, k, isign=None):
        count, rot = int(np.prod(lead)), min(k & -k, 4096)
        words = rng.integers(0, 2**32, (*lead, n, k * w // 256), dtype=np.uint64)
        return {
            "tq_words": words.astype(np.uint32),
            "tq_rscale": rng.uniform(0.5, 1.5, (*lead, n)).astype(np.float32) * 1e-3,
            "tq_osign": _sign_bits(rng, count * n).reshape(*lead, n // 128, 4),
            "tq_isign": (
                _sign_bits(rng, count * k).reshape(*lead, k // rot, rot // 32)
                if isign is None
                else isign
            ),
        }

    isign = _sign_bits(rng, hidden).reshape(1, hidden // 32)
    weights = {}
    for name, tensors in (
        ("switch_mlp.gate_up_proj", stack((experts,), 2 * inter, hidden, isign)),
        ("switch_mlp.down_proj", stack((experts,), hidden, inter)),
        ("shared_expert.gate_up_proj", stack((), 2 * inter, hidden, isign)),
        ("shared_expert.down_proj", stack((), hidden, inter)),
    ):
        weights.update({f"m.{name}.{k}": mx.array(v) for k, v in tensors.items()})
    block = nn.Module()
    block.gate = nn.Linear(hidden, experts, bias=False)
    block.shared_expert_gate = nn.Linear(hidden, 1, bias=False)
    for linear in (block.gate, block.shared_expert_gate):
        linear.weight = mx.array(rng.normal(0, 0.05, linear.weight.shape), mx.bfloat16)
    block.top_k, block.norm_topk_prob = 8, True
    return TrellisMoE(block, "m", weights), block, hidden


@pytest.mark.parametrize("mixed", [False, True])
def test_trellis_expert_offload(tmp_path, mixed):
    ref, _, hidden = _routed_trellis_moe(np.random.default_rng(17))
    model = nn.Module()
    model.model = nn.Module()
    model.model.layers = [nn.Module()]
    model.model.layers[0].mlp = moe = _routed_trellis_moe(np.random.default_rng(17))[0]
    base = "model.layers.0.mlp.switch_mlp"
    weights = {f"{base}.{k}": v for k, v in tree_flatten(moe.switch_mlp.parameters())}
    if mixed:
        layer = nn.Module()
        layer.mlp = nn.Module()
        layer.mlp.switch_mlp = affine = switch_layers.SwitchGLU(hidden, 128, 128)
        nn.quantize(affine, group_size=64, bits=8)
        model.model.layers.append(layer)
        prefix = "model.layers.1.mlp.switch_mlp"
        weights.update(
            {f"{prefix}.{k}": v for k, v in tree_flatten(affine.parameters())}
        )
    mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)
    config = {
        "model_type": "qwen4_moe",
        "num_experts": 128,
        "num_experts_per_tok": 8,
        "num_hidden_layers": len(model.model.layers),
        "quantization": {"bits": 8, "group_size": 64, "mode": "affine"},
        "hidden_size": hidden,
        "moe_intermediate_size": 128,
        fmt.CONFIG_KEY: {
            "version": 2,
            "tensors": {f"{base}.{p}": {"code": "t3"} for p in moe.switch_mlp},
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    assert moe_offload_compatibility(tmp_path) == (True, "")
    full = sum(v.nbytes for v in weights.values())
    shared = weights[base + ".gate_up_proj.tq_isign"].nbytes
    assert estimate_offload_admission_bytes(tmp_path, full, 0.125) == (
        shared + (full - shared) // 8
    )
    install(model)
    assert apply_moe_expert_offload(model, tmp_path, 0.125) == len(model.model.layers)
    actual = sum(v.nbytes for _, v in tree_flatten(moe.switch_mlp.parameters()))
    if mixed:
        x = mx.random.normal((1, 64, hidden)).astype(mx.bfloat16)
        ids = (mx.arange(512) % 127).reshape(1, 64, 8).astype(mx.uint32)
        switched = layer.mlp.switch_mlp
        assert mx.array_equal(switched(x, ids), affine(x, ids)).item()
        actual += switched.cache.expert_bytes * switched.cache.capacity
    assert actual == shared + (full - shared) // 8
    mx.random.seed(23)
    x = mx.random.normal((65, hidden)).astype(mx.bfloat16)
    ids = mx.arange(65 * 8, dtype=mx.uint32).reshape(65, 8) % 16
    ids[-1, -1] = 16
    scores = mx.full(ids.shape, 0.125, mx.bfloat16)
    assert mx.array_equal(
        moe.kernels()(x, ids, scores), ref.kernels()(x, ids, scores)
    ).item()
    for rows in (1, 12, 97, 1):
        x = mx.random.normal((1, rows, hidden)).astype(mx.bfloat16)
        before = moe_offload_stats(model)["misses"]
        got, want = moe(x, residual=x), ref(x, residual=x)
        assert mx.array_equal(got, want).item()
        if rows > 64:
            assert moe_offload_stats(model)["misses"] - before <= 128
    assert moe_offload_stats(model)["misses"] > 16
    del weights[prefix + ".up_proj.scales" if mixed else base + ".down_proj.tq_isign"]
    mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)
    assert not moe_offload_compatibility(tmp_path)[0]
    assert estimate_offload_admission_bytes(tmp_path, full, 0.125) == full


def _non_gated_trellis_stack(rng, code, count, hidden, inter):
    """Trellis tensors for ``count`` non-gated experts, and the matrices in them."""
    rot = min(hidden & -hidden, 4096)
    shared = _sign_bits(rng, hidden).reshape(hidden // rot, rot // 32)
    parts = {"gate_up_proj": [], "down_proj": []}
    dense = {"gate_up_proj": [], "down_proj": []}
    for _ in range(-(-count // 8)):
        for proj, shape in (
            ("gate_up_proj", (inter, hidden)),
            ("down_proj", (hidden, inter)),
        ):
            tensors, matrix = _trellis_experts(
                rng, code, *shape, shared if proj == "gate_up_proj" else None
            )
            parts[proj].append(tensors)
            dense[proj].append(matrix)
    tensors = {}
    for proj, group in parts.items():
        for field in ("tq_words", "tq_rscale", "tq_osign", "tq_isign"):
            if (proj, field) == ("gate_up_proj", "tq_isign"):
                tensors[f"{proj}.{field}"] = shared  # one input sign per stack
            else:
                tensors[f"{proj}.{field}"] = np.concatenate(
                    [part[field] for part in group]
                )
    return tensors, (
        np.concatenate(dense["gate_up_proj"]),
        np.concatenate(dense["down_proj"]),
    )


def test_trellis_mistral_expert_offload(tmp_path):
    rng = np.random.default_rng(29)
    count, hidden, inter, top_k, code = 16, 512, 256, 2, "t4"
    tensors, matrices = _non_gated_trellis_stack(rng, code, count, hidden, inter)
    base = "language_model.model.layers.0.mlp.switch_mlp"
    weights = {f"{base}.{name}": mx.array(v) for name, v in tensors.items()}
    mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "mistral_large5",
                "text_config": {
                    "num_hidden_layers": 1,
                    "ffn_layer_types": ["moe"],
                    "hidden_size": 1024,
                    "n_routed_experts": count,
                    "num_experts_per_tok": top_k,
                    "moe_latent_size": hidden,
                    "moe_intermediate_size": inter,
                },
                fmt.CONFIG_KEY: {
                    "version": 2,
                    "tensors": {
                        f"{base}.{proj}": {"code": code}
                        for proj in ("gate_up_proj", "down_proj")
                    },
                },
            }
        )
    )
    assert moe_offload_compatibility(tmp_path) == (True, "")

    def loaded():
        return TrellisExperts(
            SwitchClampedReLU2MLP(hidden, inter, count, 16.0), base, weights
        )

    layer = nn.Module()
    layer.self_attn = nn.Module()
    layer.mlp = nn.Module()
    layer.mlp.switch_mlp = loaded()
    model = nn.Module()
    model.language_model = nn.Module()
    model.language_model.model = nn.Module()
    model.language_model.model.layers = [layer]
    model.language_model._omlx_mtp_depth = 3
    ref = loaded()

    full = sum(v.nbytes for v in weights.values())
    shared = weights[base + ".gate_up_proj.tq_isign"].nbytes
    assert estimate_offload_admission_bytes(tmp_path, full, 0.5) == (
        shared + (full - shared) // 2
    )
    assert apply_moe_expert_offload(model, tmp_path, 0.5, mtp_resident=True) == 1
    off = layer.mlp.switch_mlp
    assert off.offloaded
    assert off.cache.capacity == count // 2
    assert model.language_model._omlx_mtp_max_verify_rows == 8
    assert model.language_model._omlx_mtp_row_exact_verify is True
    assert off.can_overlap((1, 8, 1, hidden), top_k) is False
    assert not hasattr(off, "prefill")
    assert sum(v.nbytes for _, v in tree_flatten(off.parameters())) == (
        shared + (full - shared) // 2
    )

    mx.random.seed(43)
    for rows in (1, 65):
        x = mx.random.normal((rows, hidden)).astype(mx.bfloat16)
        ids = mx.arange(rows * top_k, dtype=mx.uint32).reshape(rows, top_k) % count
        ids[-1, -1] = count - 1
        assert mx.array_equal(off(x, ids), ref(x, ids)).item(), rows
    w1, w2 = (mx.array(m.astype(np.float32)) for m in matrices)
    want = _non_gated_outputs(x, w1, w2)[mx.arange(rows)[:, None], ids]
    assert _rel(off(x, ids), want) < 0.02
    assert moe_offload_stats(model)["misses"] > 0

    affine = SwitchClampedReLU2MLP(hidden, inter, count, 16.0)
    nn.quantize(affine, group_size=64, bits=4)
    other = base.replace("layers.0", "layers.1")
    weights.update({f"{other}.{k}": v for k, v in tree_flatten(affine.parameters())})
    mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)
    config = json.loads((tmp_path / "config.json").read_text())
    config["text_config"].update(num_hidden_layers=2, ffn_layer_types=["moe", "moe"])
    config["quantization"] = {"bits": 4, "group_size": 64, "mode": "affine"}
    (tmp_path / "config.json").write_text(json.dumps(config))
    ok, reason = moe_offload_compatibility(tmp_path)
    assert not ok and "Missing trellis experts" in reason


def test_trellis_paged_prefill_reads_the_next_group_ahead(tmp_path, monkeypatch):
    model = nn.Module()
    model.model = nn.Module()
    model.model.layers = [nn.Module()]
    moe, _, hidden = _routed_trellis_moe(np.random.default_rng(31))
    model.model.layers[0].mlp = moe
    base = "model.layers.0.mlp.switch_mlp"
    weights = {f"{base}.{k}": v for k, v in tree_flatten(moe.switch_mlp.parameters())}
    mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)
    config = {
        "model_type": "qwen4_moe",
        "num_experts": 128,
        "num_experts_per_tok": 8,
        "num_hidden_layers": 1,
        "quantization": {"bits": 8, "group_size": 64, "mode": "affine"},
        "hidden_size": hidden,
        "moe_intermediate_size": 128,
        fmt.CONFIG_KEY: {
            "version": 2,
            "tensors": {f"{base}.{p}": {"code": "t3"} for p in moe.switch_mlp},
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    install(model)
    assert apply_moe_expert_offload(model, tmp_path, 0.125) == 1
    cache = moe.switch_mlp.cache
    events, reads = [], []
    route, ahead, read = cache.route, cache.read_ahead, CheckpointExpertStore.read
    contrib = moe_kernels.MoEBlock._prefill_contributions

    def record_route(idx):
        events.append("route")
        return route(idx)

    def record_ahead(ids):
        events.append("ahead" if ahead(ids) else "idle")

    def record_contrib(*args):
        events.append("contrib")
        return contrib(*args)

    def record_read(plan):
        reads.append(plan)
        return read(plan)

    monkeypatch.setattr(cache, "route", record_route)
    monkeypatch.setattr(cache, "read_ahead", record_ahead)
    monkeypatch.setattr(moe_kernels.MoEBlock, "_prefill_contributions", record_contrib)
    monkeypatch.setattr(CheckpointExpertStore, "read", staticmethod(record_read))
    x = mx.random.normal((65, hidden)).astype(mx.bfloat16)
    ids = (mx.arange(65 * 8, dtype=mx.uint32).reshape(65, 8) * 7) % 128
    mx.eval(moe.kernels()(x, ids, mx.full(ids.shape, 0.125, mx.bfloat16)))
    assert events == ["route", "ahead", "contrib"] * 7 + ["route", "contrib", "contrib"]
    assert len(reads) == cache.misses * len(cache._writes)


def test_trellis_moe_verify_rows_route_like_decode_rows():
    rng = np.random.default_rng(17)
    moe, block, hidden = _routed_trellis_moe(rng)
    x = mx.array(rng.normal(0, 1, (1, 12, hidden)), mx.bfloat16)
    router = router_gemv(block.gate.weight)
    rows = [
        moe.kernels()(r, *softmax_topk_row(router(r), 8))
        for r in mx.split(x, 12, axis=1)
    ]
    assert mx.array_equal(moe(x), mx.concatenate(rows, axis=1)).item()


@pytest.mark.parametrize("routed", [True, False])
def test_trellis_moe_window_computes_only_the_live_rows(routed):
    rng = np.random.default_rng(23)
    moe, block, hidden = _routed_trellis_moe(rng)
    x = mx.array(rng.normal(0, 1, (1, 8, hidden)), mx.bfloat16)
    residual = mx.array(rng.normal(0, 1, (1, 8, hidden)), mx.bfloat16)
    if routed:
        run = moe
    else:
        route = moe._route(moe._logits(x))
        mx.eval(route)

        def run(x, residual):
            return moe.kernels()(x, *route, residual)

    want = run(x, residual)
    for live in range(1, 9):
        with live_rows.window(_live(live), 8):
            got = run(x, residual)
        assert mx.array_equal(got[:, :live], want[:, :live])
        assert not mx.any(got[:, live:] != 0)
    with live_rows.window(_live(1), 4):
        assert mx.array_equal(run(x, residual), want)


def test_trellis_moe_down_launch_can_reread_one_gate_up_output():
    rng = np.random.default_rng(19)
    weights = {}
    for proj, n, k, isign in (
        ("gate_up_proj", 512, 512, _sign_bits(rng, 512)),
        ("down_proj", 512, 256, None),
    ):
        tensors = _trellis_experts(rng, "t4", n, k, isign)[0]
        weights.update({f"e.{proj}.{name}": mx.array(v) for name, v in tensors.items()})
    block = TrellisExperts(nn.Module(), "e", weights).kernels(2)
    x = (mx.random.normal((3, 512)) * 0.1).astype(mx.bfloat16)
    inds = mx.argsort(mx.random.uniform(shape=(3, 8)), axis=-1)[:, :2]
    scores = mx.full((3, 2), 0.5, dtype=mx.bfloat16)
    (parts,) = block._gate_up(x, inds)
    first = block._summed(x, parts, inds, scores, None, mx.bfloat16)
    mx.eval(first)
    second = block._summed(x, parts, inds, scores, None, mx.bfloat16)
    assert mx.array_equal(first, second).item()


def test_trellis_moe_simd_bm32_matches_bm16(monkeypatch):
    rng = np.random.default_rng(29)
    moe, _, hidden = _routed_trellis_moe(rng)
    block = moe.kernels()
    monkeypatch.setattr(block, "nax", False)
    assert block._bm(767) == 16
    assert block._bm(768) == 32
    x = mx.array(rng.normal(0, 0.2, (780, hidden)), mx.bfloat16)
    res = mx.array(rng.normal(0, 0.2, (780, hidden)), mx.bfloat16)
    inds, scores = moe._route(moe._logits(x))
    mx.eval(x, res, inds, scores)
    got32 = block.prefill(x, inds, scores, res)
    monkeypatch.setattr(block, "_bm", lambda _m: 16)
    want16 = block.prefill(x, inds, scores, res)
    assert mx.array_equal(got32, want16).item()


@pytest.mark.parametrize("inter", [256, 1024, 2304, 4224])
def test_trellis_moe_rows_that_share_experts_match_their_one_row_calls(
    monkeypatch, inter
):
    monkeypatch.setattr(moe_kernels, "PAIR_MIN_BYTES", 0)
    rng = np.random.default_rng(31)
    mx.random.seed(31)
    hidden, experts = 1024, 12

    def words(code, *shape):
        n = int(np.prod(shape)) // 256 * codes.SPEC[code]["W"]
        return mx.array(rng.integers(0, 2**32, n, dtype=np.uint32))

    def stack(n, k, isign):
        return moe_kernels.Experts(
            words("t3", experts, n, k).reshape(experts, -1),
            mx.random.uniform(0.5, 1.5, (experts, n)) * 1e-3,
            mx.array(_sign_bits(rng, experts * n).reshape(experts, -1)),
            mx.array(isign),
        )

    shared = moe_kernels.Shared(
        words("t6", 2 * inter, hidden),
        mx.random.uniform(0.5, 1.5, (2 * inter,)) * 1e-3,
        mx.array(_sign_bits(rng, 2 * inter)),
        words("t6", hidden, inter),
        mx.random.uniform(0.5, 1.5, (hidden,)) * 1e-3,
        mx.array(_sign_bits(rng, hidden)),
        mx.array(_sign_bits(rng, inter)),
        mx.random.normal((1, hidden)).astype(mx.bfloat16) * 0.05,
    )
    block = moe_kernels.MoEBlock(
        "t3",
        "t6",
        hidden,
        inter,
        3,
        stack(2 * inter, hidden, _sign_bits(rng, hidden)),
        stack(hidden, inter, _sign_bits(rng, experts * inter).reshape(experts, -1)),
        shared,
        ("silu", 10.0),
    )
    x = mx.random.normal((32, hidden)).astype(mx.bfloat16)
    inds = mx.argsort(mx.random.uniform(shape=(32, experts)), axis=-1)[:, :3]
    scores = mx.random.uniform(shape=(32, 3)).astype(mx.bfloat16)
    residual = mx.random.normal((32, hidden)).astype(mx.bfloat16)
    mx.eval(x, inds, scores, residual)
    want = mx.concatenate(
        [block(*(a[r : r + 1] for a in (x, inds, scores, residual))) for r in range(32)]
    )
    for rows in (2, 3, 7, 16, 32):
        got = block(*(a[:rows] for a in (x, inds, scores, residual)))
        assert mx.array_equal(got, want[:rows]).item(), rows
    alone = [
        block._contributions(*(a[r : r + 1] for a in (x, inds, scores)))
        for r in range(32)
    ]
    for rows in (1, 2, 3, 7, 16, 32):
        got = block.contributions(*(a[:rows] for a in (x, inds, scores)), x)
        assert mx.array_equal(got, mx.concatenate(alone[:rows])).item(), rows

    monkeypatch.setattr(moe_kernels, "_PAIRS_MATCH", {})
    monkeypatch.setattr(moe_kernels.MoEBlock, "_paired", lambda _, x, *args: x * 0)
    assert mx.array_equal(block(x, inds, scores, residual), want).item()


def test_trellis_modules_take_empty_inputs():
    rng = np.random.default_rng(13)
    weights = {}
    for proj, n, k, isign in (
        ("gate_up_proj", 512, 512, _sign_bits(rng, 512)),
        ("down_proj", 512, 256, None),
    ):
        tensors = _trellis_experts(rng, "t4", n, k, isign)[0]
        weights.update({f"e.{proj}.{name}": mx.array(v) for name, v in tensors.items()})
    experts = TrellisExperts(nn.Module(), "e", weights)
    x = mx.zeros((1, 0, 512), dtype=mx.bfloat16)
    inds = mx.zeros((1, 0, 2), dtype=mx.uint32)
    scores = mx.zeros((1, 0, 2), dtype=mx.bfloat16)
    assert _trellis_linear(rng, 256, 512)(x).shape == (1, 0, 256)
    assert experts(x, inds).shape == (1, 0, 2, 512)
    assert experts(x, inds, scores=scores, weighted_sum=True).shape == (1, 0, 512)


def test_trellis_fold_refuses_a_shared_expert_on_another_code():
    rng = np.random.default_rng(10)
    post = _sign_bits(rng, 512)
    weights = {}
    for proj, n, k, isign in (
        ("gate_up_proj", 512, 512, post),
        ("down_proj", 512, 256, None),
    ):
        tensors = _trellis_experts(rng, "t4", n, k, isign)[0]
        weights.update({f"e.{proj}.{name}": mx.array(v) for name, v in tensors.items()})
    experts = TrellisExperts(nn.Module(), "e", weights)
    down = _trellis_matrix(rng, "t3", 512, 256)[0]
    shared = (
        _trellis_linear(rng, 256, 512, post),
        _trellis_linear(rng, 256, 512, post),
        TrellisLinear("d", {f"d.{name}": mx.array(v) for name, v in down.items()}),
    )
    with pytest.raises(ValueError, match="codes t4/t4/t3"):
        fold_shared(experts, shared, 2)


def _non_gated_outputs(x, w1, w2):
    pre = mx.einsum("rh,eih->rei", x.astype(mx.float32), w1)
    c = mx.maximum(16.0 * mx.tanh(pre / 16.0), 0.0)
    return mx.einsum("rei,ehi->reh", c * c, w2)


def _stacked(tensors):
    e, isign = len(tensors["tq_words"]), tensors["tq_isign"]
    return moe_kernels.Experts(
        mx.array(tensors["tq_words"].reshape(e, -1)),
        mx.array(tensors["tq_rscale"]),
        mx.array(tensors["tq_osign"].reshape(e, -1)),
        mx.array(isign.reshape(e, -1) if isign.ndim == 3 else isign.reshape(-1)),
    )


@pytest.mark.parametrize("shared", [False, True], ids=["routed", "shared"])
@pytest.mark.parametrize("hidden,inter", [(768, 1536), (1536, 512)])
def test_non_gated_trellis_moe_matches_its_decoded_experts(hidden, inter, shared):
    rng = np.random.default_rng(29)
    isign = _sign_bits(rng, hidden)
    w1, d1 = _trellis_experts(rng, "t4", inter, hidden, isign)
    w2, d2 = _trellis_experts(rng, "t4", hidden, inter)
    dense = [mx.array(d.astype(np.float32)) for d in (d1, d2)]
    sh = None
    if shared:
        s1, ds1 = _trellis_matrix(rng, "t6", inter, hidden, isign)
        s2, ds2 = _trellis_matrix(rng, "t6", hidden, inter)
        gate = mx.array(rng.normal(0, 0.05, (1, hidden)), mx.bfloat16)
        names = ("tq_words", "tq_rscale", "tq_osign")
        sh = moe_kernels.Shared(
            *(mx.array(s1[n].reshape(-1)) for n in names),
            *(mx.array(s2[n].reshape(-1)) for n in (*names, "tq_isign")),
            gate,
        )
        shared_dense = [mx.array(d.astype(np.float32))[None] for d in (ds1, ds2)]
    block = moe_kernels.MoEBlock(
        "t4", "t6", hidden, inter, 2, _stacked(w1), _stacked(w2), sh, ("relu2", 16.0)
    )
    for rows in (1, 3, 80, 300):
        x = (mx.random.normal((rows, hidden)) * 10).astype(mx.bfloat16)
        inds = mx.argsort(mx.random.uniform(shape=(rows, 8)), axis=-1)[:, :2]
        scores = mx.random.uniform(shape=(rows, 2)).astype(mx.bfloat16)
        slots = _non_gated_outputs(x, *dense)[mx.arange(rows)[:, None], inds]
        want = (slots * scores[..., None].astype(mx.float32)).sum(axis=1)
        if shared:
            g = mx.sigmoid(x.astype(mx.float32) @ gate.T.astype(mx.float32))
            want += g * _non_gated_outputs(x, *shared_dense)[:, 0]
        assert _rel(block(x, inds, scores), want) < 0.02, rows
        if block.nax and rows >= 80:
            assert _rel(block(x, inds, scores, a8=True), want) < 0.02, rows


@pytest.mark.parametrize("inter", [256, 512])
def test_non_gated_trellis_moe_fuses_activation_for_single_split_decode(inter):
    mx.random.seed(41)
    rng = np.random.default_rng(41)
    hidden = 768
    w1, _ = _trellis_experts(rng, "t4", inter, hidden, _sign_bits(rng, hidden))
    w2, _ = _trellis_experts(rng, "t4", hidden, inter)
    w1, w2 = (
        {k: v if v.ndim == 1 else np.concatenate([v] * 16) for k, v in w.items()}
        for w in (w1, w2)
    )
    fused, unfused = (
        moe_kernels.MoEBlock(
            "t4", "t4", hidden, inter, 2, _stacked(w1), _stacked(w2), None, ("relu2", 16.0)
        )
        for _ in range(2)
    )
    assert fused._gu_fused_act
    unfused._gu_fused_act = False

    x = (mx.random.normal((3, hidden)) * 8).astype(mx.bfloat16)
    inds = mx.argsort(mx.random.uniform(shape=(3, 128)), axis=-1)[:, :2]
    scores = mx.random.uniform(shape=(3, 2)).astype(mx.bfloat16)
    logits = mx.random.normal((3, 128)).astype(mx.bfloat16)
    for call, args in (
        ("decode", (x, inds, scores, x)),
        ("slots", (x, inds)),
        ("routed", (x, logits, x)),
    ):
        got, want = (getattr(block, call)(*args) for block in (fused, unfused))
        assert _rel(got, want) < 0.01, call


def test_load_hook_swaps_non_gated_experts_for_trellis_experts():
    rng = np.random.default_rng(37)
    isign = _sign_bits(rng, 512)
    w1, d1 = _trellis_experts(rng, "t4", 256, 512, isign)
    w2, d2 = _trellis_experts(rng, "t4", 512, 256)
    path = "layers.0.mlp.switch_mlp"
    weights = {
        f"{path}.{proj}.{name}": mx.array(v)
        for proj, t in (("gate_up_proj", w1), ("down_proj", w2))
        for name, v in t.items()
    }
    model = nn.Module()
    model.layers = [nn.Module()]
    model.layers[0].mlp = nn.Module()
    model.layers[0].mlp.switch_mlp = SwitchClampedReLU2MLP(512, 256, 8, 16.0)
    install_load_hook()
    model.load_weights(list(weights.items()))
    experts = model.layers[0].mlp.switch_mlp
    assert isinstance(experts, TrellisExperts)
    dense = [mx.array(d.astype(np.float32)) for d in (d1, d2)]
    for rows in (3, 80):
        x = (mx.random.normal((1, rows, 512)) * 10).astype(mx.bfloat16)
        inds = mx.argsort(mx.random.uniform(shape=(1, rows, 8)), axis=-1)[..., :2]
        want = _non_gated_outputs(x[0], *dense)[mx.arange(rows)[:, None], inds[0]]
        assert _rel(experts(x, inds), want[None]) < 0.02, rows
    with pytest.raises(ValueError, match="gate_up rows"):
        TrellisExperts(nn.Module(), path, weights).kernels(2)


@pytest.mark.skipif(
    not is_nax_available() or mx.default_device() != mx.gpu,
    reason="requires a NAX GPU",
)
def test_mistral_large5_compiled_verify_runs_with_trellis_experts():
    mx.random.seed(41)
    cfg = _ml5_tiny_config(pattern="M-MME")
    cfg.text_config.moe_latent_size = 256
    cfg.text_config.moe_intermediate_size = 256
    model = MistralLarge5Model(cfg)
    model.set_dtype(mx.bfloat16)
    model.eval()
    lm = model.language_model
    rng = np.random.default_rng(41)
    swapped = 0
    for i, layer in enumerate(lm.model.layers):
        if not layer.spec.is_moe:
            continue
        path = f"layers.{i}.mlp.switch_mlp"
        w1, _ = _trellis_experts(rng, "t4", 256, 256, _sign_bits(rng, 256))
        w2, _ = _trellis_experts(rng, "t4", 256, 256)
        weights = {
            f"{path}.{proj}.{name}": mx.array(v)
            for proj, t in (("gate_up_proj", w1), ("down_proj", w2))
            for name, v in t.items()
        }
        layer.mlp.switch_mlp = TrellisExperts(layer.mlp.switch_mlp, path, weights)
        swapped += 1
    assert swapped == 1
    cache, serial = lm.make_cache(), lm.make_cache()
    prefix = mx.array([[10, 11, 12, 13]])
    mx.eval(lm(prefix, cache=cache).logits, lm(prefix, cache=serial).logits)
    block = mx.array([[21, 22, 23]])
    actual = lm(block, cache=cache, return_hidden=True).hidden_states
    expected = mx.concatenate(
        [
            lm(block[:, j : j + 1], cache=serial, return_hidden=True).hidden_states
            for j in range(3)
        ],
        axis=1,
    )
    assert _rel(actual, expected) < 0.02
    experts = next(x.mlp.switch_mlp for x in lm.model.layers if x.spec.is_moe)
    assert not experts.offloaded
    object.__setattr__(experts, "cache", SimpleNamespace())
    assert experts.offloaded


def test_non_gated_expert_units_stay_whole_at_their_rows():
    path = "model.layers.0.mlp.switch_mlp"
    units = {f"{path}.w1": (8, 256, 512), f"{path}.w2": (8, 512, 256)}
    assert targets.whole_units(units, gated=False) == set(units)
    assert targets.whole_units(units) == set()
    gate_up = (f"{path}.gate_up_proj", (8, 256, 512), True)
    assert targets.trellis_outputs(units)[0] == gate_up


def _tiny_hy_v4(tmp_path, kind):
    """A tiny Hy4 or Hy4-flash source whose routed experts oQh can serve.

    All experts are routed per token so tiny rounding differences cannot flip
    a selection, and the index top-k exceeds the prompt.
    """
    from mlx.utils import tree_flatten

    from omlx.patches.hy_v4 import apply_patch
    from tests import test_hy_v4

    apply_patch()
    cfg = test_hy_v4._hy4_config() if kind == "hy4" else test_hy_v4._flash_config()
    text = cfg["text_config"]
    text.update(
        hidden_size=256,
        intermediate_size=512,
        moe_intermediate_size=256,
        n_routed_experts=4,
        num_experts_per_tok=4,
        index_topk=64,
    )
    if kind == "flash":
        # Latent experts narrower than the norm in front of them.
        text.update(hidden_size=512, routed_expert_hidden_size=256)
    cfg = test_hy_v4._with_dfly(cfg)
    model = test_hy_v4._model(cfg)
    weights = {
        k: v.astype(mx.bfloat16) if v.dtype == mx.float32 else v
        for k, v in tree_flatten(model.parameters())
    }
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text(json.dumps(cfg))
    mx.save_safetensors(str(source / "model.safetensors"), weights)
    tokens = mx.array([[10 + (7 * i) % 250 for i in range(32)]], dtype=mx.int32)
    return source, tokens


@pytest.mark.parametrize("kind", ["hy4", "flash"])
def test_hy_v4_experts_load(tmp_path, kind):
    from mlx.utils import tree_flatten
    from mlx_vlm.utils import load_model

    from omlx.oqh import runtime

    source, tokens = _tiny_hy_v4(tmp_path, kind)
    out, twin = _oqh_checkpoint(tmp_path, source, _ROUTED_ROLES, 128)
    install_load_hook()
    oqh_model = load_model(out, lazy=False, strict=True)
    twin_model = load_model(twin, lazy=False, strict=True)
    switches = [m for _, m in oqh_model.named_modules() if hasattr(m, "oqh_experts")]
    assert len(switches) == 5
    assert not any("rscale" in k for k, _ in tree_flatten(twin_model.parameters()))
    # The flash experts read a latent projection, so no norm may rotate for them.
    norms = [layer.post_attention_layernorm for layer in oqh_model.layers]
    fused = any(isinstance(n, runtime._DualNorm) for n in norms)
    assert fused == (kind == "hy4")
    want = twin_model(tokens).logits.astype(mx.float32)
    assert _rel(oqh_model(tokens).logits, want) < 0.03


def test_hy_v4_dual_norm_compiles_in_verify_graphs(tmp_path):
    source, tokens = _tiny_hy_v4(tmp_path, "hy4")
    out, _ = _oqh_checkpoint(tmp_path, source, _ROUTED_ROLES, 128)
    install_load_hook()
    model = load_vlm_model(out, lazy=False, strict=True)
    lm = model.language_model

    def run(verify, undo):
        cache = model.make_cache()
        lm(tokens[:, :20], cache=cache)
        verify_dispatch.set_armed(verify)
        cache_rollback.set_undo_armed(undo)
        try:
            return lm(tokens[:, 20:24], cache=cache).logits
        finally:
            verify_dispatch.set_armed(False)
            cache_rollback.set_undo_armed(False)

    eager = run(verify=False, undo=False)
    for undo in (True, False):
        assert mx.array_equal(run(verify=True, undo=undo), eager)
    assert lm.model._verify_stack.graphs
    assert any(layer._verify_tail_graph is not None for layer in lm.model.layers)


def test_deepseek_v41_tensor_split_keeps_oqh_blocks():
    from omlx.patches.deepseek_v41.config import TensorSplit
    from omlx.patches.deepseek_v41.loading import tensor_slice

    up = "language_model.layers.0.ffn.experts.w1"
    down = "language_model.layers.0.ffn.experts.w2"
    rscale = mx.arange(4 * 8).reshape(4, 8)
    signs = mx.arange(8 * 128).reshape(8, 128)
    # w1 / w3 split their rows: row scales follow, input signs stay whole.
    assert tensor_slice(f"{up}.rscale", rscale, 1, 2).tolist() == rscale[:, 4:].tolist()
    assert tensor_slice(f"{up}.oqh_signs", signs, 1, 2) is signs
    # w2 splits its inputs: whole blocks of signs, every row scale.
    assert tensor_slice(f"{down}.rscale", rscale, 1, 2) is rscale
    assert tensor_slice(f"{down}.oqh_signs", signs, 1, 2).tolist() == signs[4:].tolist()
    # An uneven split moves whole blocks; one finer than a block is refused.
    split = TensorSplit((1, 1), (3, 1))
    assert (
        tensor_slice(f"{up}.rscale", rscale, 1, 2, split).tolist()
        == rscale[:, 6:].tolist()
    )
    assert (
        tensor_slice(f"{down}.oqh_signs", signs, 0, 2, split).tolist()
        == signs[:6].tolist()
    )
    with pytest.raises(ValueError):
        tensor_slice(f"{down}.oqh_signs", signs, 0, 2, TensorSplit((1, 1), (15, 1)))


def test_affine_blocks_buy_whole_blocks_mixers_first():
    attn = {
        f"model.layers.{i}.self_attn.{p}_proj": (256, 256)
        for i in (0, 1)
        for p in ("q", "k", "v", "o")
    }
    mlp = {
        f"model.layers.{i}.mlp.{p}_proj": shape
        for i in (0, 1)
        for p, shape in (("gate", (512, 256)), ("up", (512, 256)), ("down", (256, 512)))
    }
    shapes = {**attn, **mlp}
    tensors = {p: {"kind": "trellis", "code": "t6"} for p in shapes}
    tensors["model.layers.1.self_attn.k_proj"]["code"] = "t5"
    affine = dict.fromkeys(shapes, {"bits": 8, "group_size": 64, "mode": "affine"})

    def cost(paths):
        return sum(
            targets._affine_bytes(shapes[p], affine[p])
            - targets.trellis_bytes(shapes[p], "t6", True)
            for p in paths
        )

    layer0_attn = [p for p in attn if ".layers.0." in p]
    layer1_mlp = [p for p in mlp if ".layers.1." in p]
    left = cost(layer0_attn) + cost(layer1_mlp) * 3 // 2
    plan = {"tensors": tensors, "groups": {"attn": {"budget": left, "bytes": 0}}}
    moved = targets.affine_blocks(plan, shapes, {"0": 0.1, "1": 0.2}, affine)
    assert sorted(moved) == sorted(layer0_attn + layer1_mlp)


def test_affine_blocks_rank_routed_experts_by_their_map():
    shapes = {
        f"model.layers.{i}.mlp.switch_mlp.{p}_proj": (4, 256, 256)
        for i in (0, 1)
        for p in ("gate", "up", "down")
    }
    tensors = {p: {"kind": "trellis", "code": "t6"} for p in shapes}
    affine = dict.fromkeys(shapes, {"bits": 8, "group_size": 64, "mode": "affine"})
    block = [p for p in shapes if ".layers.0." in p]
    left = sum(
        targets._affine_bytes(shapes[p], affine[p])
        - targets.trellis_bytes(shapes[p], "t6", True)
        for p in block
    )
    plan = {"tensors": tensors, "groups": {"routed": {"budget": left, "bytes": 0}}}
    shared, routed = {"0": 0.1, "1": 0.2}, {"0": 0.9, "1": 0.1}
    moved = targets.affine_blocks(plan, shapes, shared, affine, routed)
    assert sorted(moved) == sorted(block)


def test_trellis_plan_keeps_each_group_within_its_planned_bytes():
    layer = "model.layers.0"
    shapes = {
        f"{layer}.self_attn.q_proj": (1024, 512),
        f"{layer}.mlp.gate_proj": (1024, 512),
        f"{layer}.mlp.up_proj": (1024, 512),
        f"{layer}.mlp.down_proj": (512, 1024),
        f"{layer}.mlp.switch_mlp.gate_proj": (8, 512, 512),
        f"{layer}.mlp.switch_mlp.up_proj": (8, 512, 512),
        f"{layer}.mlp.switch_mlp.down_proj": (8, 512, 512),
    }
    bits = dict.fromkeys(shapes, 3)
    bits[f"{layer}.self_attn.q_proj"] = 8
    bits[f"{layer}.mlp.down_proj"] = 5
    plan = targets.trellis_plan(bits, shapes, {})
    codes_of = {p: s["code"] for p, s in plan["tensors"].items()}
    assert codes_of[f"{layer}.self_attn.q_proj"] == "t6"
    assert codes_of[f"{layer}.mlp.gate_proj"] == codes_of[f"{layer}.mlp.up_proj"]
    assert (
        len(
            {
                codes_of[f"{layer}.mlp.switch_mlp.{p}_proj"]
                for p in ("gate", "up", "down")
            }
        )
        == 1
    )
    groups = plan["groups"]
    assert sum(g["bytes"] for g in groups.values()) <= sum(
        g["budget"] for g in groups.values()
    )
    assert groups["mlp"]["bytes"] <= groups["mlp"]["budget"]
    partial = {f"{layer}.mlp.switch_mlp.{p}_proj" for p in ("gate", "up")}
    assert targets.whole_units(partial | {f"{layer}.mlp.down_proj"}) == {
        f"{layer}.mlp.down_proj"
    }
    shared = {f"{layer}.mlp.shared_expert.{p}_proj" for p in ("gate", "up", "down")}
    assert targets.whole_units(shared | partial) == set()
    assert targets.trellis_plan({}, {}, {}) == {"tensors": {}, "groups": {}}
    for names in (("gate_proj", "up_proj", "down_proj"), ("w1", "w3", "w2")):
        paths = [f"{layer}.mlp.shared_experts.{n}" for n in names]
        plan = targets.trellis_plan(
            dict(zip(paths, (3, 3, 4))),
            dict(zip(paths, ((512, 1024), (512, 1024), (1024, 512)))),
            {},
        )
        assert len({plan["tensors"][p]["code"] for p in paths}) == 1


_SEARCH_DIGESTS = {
    "t2": "8a8b2077de80bea0",
    "t2p5": "441880dbbc92c817",
    "t3": "a697bf9d5f24042d",
    "t3p5": "43481f118b1caafa",
    "t4": "5a6c683f117d63da",
    "t5": "814aa67b9dae2c67",
    "t6": "9181c979c029222f",
}


@pytest.mark.parametrize("code", sorted(_SEARCH_DIGESTS))
def test_trellis_search_keeps_its_states(code):
    rng = np.random.default_rng(0)
    tiles = mx.array(rng.standard_normal((64, 64, 4)).astype(np.float32))
    states, fine, status = encode.search(tiles, code)
    assert not np.array(status).any()
    found = np.array(states).tobytes() + np.array(fine).tobytes()
    assert hashlib.sha256(found).hexdigest()[:16] == _SEARCH_DIGESTS[code]


@pytest.mark.parametrize("code", ["t2", "t3p5", "t6"])
def test_trellis_rounding_serves_the_weight_and_keeps_zero_rows(code):
    rng = np.random.default_rng(1)
    n, k = 256, 1024
    w = rng.standard_normal((n, k)).astype(np.float32) * 0.02
    w[:128] = 0.0
    x = rng.standard_normal((2048, k)).astype(np.float32)
    ineg = quantize.negative_signs("in", k)
    out = {}
    engine = quantize.Engine()
    factors = quantize.factor(mx.array(x.T @ x)[None], ineg)
    oneg = quantize.negative_signs("out", n)[None]
    engine.jobs.append(
        quantize.Job(code, mx.array(w)[None], ineg, oneg, factors, out.update)
    )
    while engine.jobs:
        engine.step()
    tensors = {
        f"p.{k}": mx.array(v if k == "tq_isign" else v[0]) for k, v in out.items()
    }
    rows = mx.array(x[:8]).astype(mx.bfloat16)
    y = TrellisLinear("p", tensors)(rows).astype(mx.float32)
    want = rows.astype(mx.float32) @ mx.array(w).T
    assert mx.all(y[:, :128] == 0).item()
    assert _rel(y[:, 128:], want[:, 128:]) < 0.5


@pytest.mark.parametrize("code", ["t2", "t3p5", "t6"])
def test_trellis_rounding_gives_dead_inputs_near_zero_weights(code):
    rng = np.random.default_rng(2)
    n, k = 256, 640
    w = rng.standard_normal((n, k)).astype(np.float32) * 0.02
    x = rng.standard_normal((2048, k)).astype(np.float32)
    x[:, :128] = 0.0
    ineg = quantize.negative_signs("in", k)
    out = {}
    engine = quantize.Engine()
    factors = quantize.factor(mx.array(x.T @ x)[None], ineg)
    oneg = quantize.negative_signs("out", n)[None]
    engine.jobs.append(
        quantize.Job(code, mx.array(w)[None], ineg, oneg, factors, out.update)
    )
    while engine.jobs:
        engine.step()
    tensors = {
        f"p.{k}": mx.array(v if k == "tq_isign" else v[0]) for k, v in out.items()
    }
    weight = TrellisLinear("p", tensors)(mx.eye(k, dtype=mx.bfloat16))
    dead, live = (
        mx.sqrt(mx.mean(part.astype(mx.float32) ** 2)).item()
        for part in (weight[:128], weight[128:])
    )
    assert dead < 0.25 * live


@pytest.mark.parametrize("moe", [False, True], ids=["dense", "moe"])
def test_oqh_build_writes_trellis_tensors_that_load(tmp_path, monkeypatch, moe):
    config = {
        "model_type": "qwen3_5_moe" if moe else "qwen3_5",
        "hidden_size": 512,
        "intermediate_size": 1024,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "head_dim": 128,
        "linear_num_value_heads": 8,
        "linear_num_key_heads": 1,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "vocab_size": 64,
        "full_attention_interval": 2,
        "max_position_embeddings": 512,
        "tie_word_embeddings": False,
    }
    if moe:
        config.update(
            num_experts=8,
            num_experts_per_tok=2,
            shared_expert_intermediate_size=512,
            moe_intermediate_size=512,
        )
    module = qwen3_5_moe if moe else qwen3_5
    mx.random.seed(3)
    source = module.Model(module.ModelArgs.from_dict(config))
    source.set_dtype(mx.bfloat16)
    src, out = tmp_path / "src", tmp_path / "oq3h"
    src.mkdir()
    mx.save_safetensors(
        str(src / "model.safetensors"), dict(tree_flatten(source.parameters()))
    )
    (src / "config.json").write_text(json.dumps(config))
    tokens = mx.array([[(7 * i + 3 + 5 * r) % 64 for i in range(48)] for r in range(4)])
    monkeypatch.setattr(oq, "_load_calibration_data", lambda *a, **kw: tokens)
    monkeypatch.setattr("mlx_lm.tokenizer_utils.load", lambda *a, **kw: object())
    batches = []
    ranges = []
    factor = quantize.factor
    switch_gram = oq._OQGramCollector.switch_gram
    emit = writer.OqhWriter._emit

    def record_factor(grams, signs):
        batches.append(grams.shape[0])
        return factor(grams, signs)

    def record_gram(self, name, first, stop):
        base, role = targets.expert_projection(name)
        projection = "down_proj" if role == "down" else "gate_up_proj"
        ranges.append(("capture", f"{base}.{projection}", first))
        return switch_gram(self, name, first, stop)

    def record_emit(self, path, code, experts, shared_isign, total, first, tensors):
        if experts:
            ranges.append(("finish", path, first))
        return emit(self, path, code, experts, shared_isign, total, first, tensors)

    monkeypatch.setattr(oq, "_OQE_REFINE_EXPERT_BYTES", 1)
    monkeypatch.setattr(writer, "_MAX_PENDING_BYTES", 1)
    monkeypatch.setattr(quantize, "factor", record_factor)
    monkeypatch.setattr(oq._OQGramCollector, "switch_gram", record_gram)
    monkeypatch.setattr(writer.OqhWriter, "_emit", record_emit)
    oq.quantize_oq_streaming(
        str(src),
        str(out),
        3,
        hadamard=True,
        imatrix_num_samples=4,
        imatrix_seq_length=48,
        sensitivity_map_override={0: 1.0, 1: 2.0},
    )
    assert set(batches) == {1}
    assert bool(ranges) == moe
    for begin, end in zip(ranges[::2], ranges[1::2], strict=True):
        assert begin == ("capture", *end[1:])
        assert end[0] == "finish"
    built = json.loads((out / "config.json").read_text())
    assert built[fmt.CONFIG_KEY]["version"] == fmt.TRELLIS_VERSION
    install_load_hook()
    model, _ = load_model(out)
    kinds = {type(m).__name__ for _, m in model.named_modules()}
    assert ({"TrellisLinear", "TrellisMoE"} if moe else {"TrellisLinear"}) <= kinds
    want = source(tokens[:1, :24]).astype(mx.float32)
    got = model(tokens[:1, :24]).astype(mx.float32)
    lp = want - mx.logsumexp(want, -1, keepdims=True)
    lq = got - mx.logsumexp(got, -1, keepdims=True)
    assert mx.mean(mx.sum(mx.exp(lp) * (lp - lq), -1)).item() < 0.05


@pytest.mark.parametrize("level", [2, 6])
def test_flint_routed_experts_round_trip(tmp_path, monkeypatch, level):
    source = tmp_path / "source"
    args = replace(
        _flint_config(),
        hidden_size=256,
        moe_intermediate_size=128,
        num_experts=16,
        mlp_only_layers=[0, 1],
    )
    _flint_checkpoint(source, args=args)
    tokens = mx.arange(64).reshape(2, 32)
    monkeypatch.setattr(oq, "_load_calibration_data", lambda *a, **kw: tokens)
    out = tmp_path / "out"
    oq.quantize_oq_streaming(
        str(source),
        str(out),
        level,
        hadamard=True,
        stream_calibration=True,
        imatrix_num_samples=2,
        imatrix_seq_length=32,
        sensitivity_map_override={0: 1, 1: 1, 2: 1},
    )
    config = json.loads((out / "config.json").read_text())
    assert config[fmt.CONFIG_KEY]["version"] == fmt.TRELLIS_VERSION
    entries = config[fmt.CONFIG_KEY]["tensors"]
    assert set(entries) == {
        f"language_model.model.layers.2.mlp.switch_mlp.{proj}"
        for proj in ("gate_up_proj", "down_proj")
    }
    if level == 6:
        assert {spec["code"] for spec in entries.values()} == {"t6"}
    require_native(config)
    install_load_hook()
    apply_flint_decode_patch()
    model = load_vlm_model(out, strict=True)
    twin = load_vlm_model(_decoded_twin(out, tmp_path / "twin"), strict=True)
    assert _rel(model(tokens).logits, twin(tokens).logits) < 0.05
    cache = model.make_cache()
    full = model(tokens).logits
    step = mx.concatenate(
        [
            model(tokens[:, :31], cache=cache).logits,
            model(tokens[:, 31:], cache=cache).logits,
        ],
        axis=1,
    )
    assert _rel(step, full) < 0.01
    _check_flint_offload(out, model, tokens, 0.01)


@pytest.mark.parametrize("enhanced", [False, True])
def test_flint_affine_routed_experts_offload(tmp_path, monkeypatch, enhanced):
    source = tmp_path / "source"
    args = replace(
        _flint_config(),
        hidden_size=256,
        moe_intermediate_size=128,
        num_experts=16,
        mlp_only_layers=[0, 1],
    )
    _flint_checkpoint(source, args=args)
    tokens = mx.arange(64).reshape(2, 32)
    monkeypatch.setattr(oq, "_load_calibration_data", lambda *a, **kw: tokens)
    out = tmp_path / "out"
    oq.quantize_oq_streaming(
        str(source),
        str(out),
        4,
        enhanced=enhanced,
        stream_calibration=True,
        imatrix_num_samples=2,
        imatrix_seq_length=32,
        sensitivity_map_override={0: 1, 1: 1, 2: 1},
    )
    config = json.loads((out / "config.json").read_text())
    assert fmt.CONFIG_KEY not in config
    apply_flint_decode_patch()
    _check_flint_offload(out, load_vlm_model(out, strict=True), tokens, 1e-6)


def _check_flint_offload(out, model, tokens, tolerance):
    assert moe_offload_compatibility(out) == (True, "")
    streamed = load_vlm_model(out, strict=True, lazy=True)
    assert apply_moe_expert_offload(streamed, out, 0.5) == 1
    size = sum(f.stat().st_size for f in out.glob("*.safetensors"))
    switch = model.layers[2].mlp.switch_mlp
    paged = sum(
        v.nbytes
        for name, v in tree_flatten(switch.parameters())
        if name != "gate_up_proj.tq_isign"
    )
    assert estimate_offload_admission_bytes(out, size, 0.5) == size - paged // 2
    prefill = mx.concatenate((tokens, tokens), axis=1)
    resident_cache, streamed_cache = model.make_cache(), streamed.make_cache()
    for ids in (prefill, tokens[:, :1], tokens[:, 1:2]):
        actual = streamed(ids, cache=streamed_cache).logits
        expected = model(ids, cache=resident_cache).logits
        assert _rel(actual, expected) < tolerance
    assert moe_offload_stats(streamed)["misses"] > 8


_FAMILIES = {
    "qwen4_exp": dict(
        build=lambda p: _tiny_qwen4_exp(
            p,
            head_dim=128,
            hc_lowrank=128,
            indexer_head_dim=128,
            ple_embed_dim=256,
            num_experts_per_tok=4,
        ),
        layers=2,
        module="TrellisMoE",
    ),
    "glm5_next": dict(
        build=lambda p: _tiny_glm5_next(
            p,
            intermediate_size=256,
            linear_head_dim=128,
            q_lora_rank=128,
            kv_lora_rank=128,
            qk_nope_head_dim=64,
            v_head_dim=64,
            index_head_dim=128,
        ),
        layers=2,
        module="TrellisExperts",
    ),
    "hy4": dict(build=lambda p: _tiny_hy_v4(p, "hy4"), layers=6, streamed=False),
    "flash": dict(build=lambda p: _tiny_hy_v4(p, "flash"), layers=6, streamed=False),
}


@pytest.mark.parametrize("family", sorted(_FAMILIES))
def test_oqh_build_serves_each_family(
    tmp_path, monkeypatch, family
):
    spec = _FAMILIES[family]
    monkeypatch.setattr(mlx_lm_mtp, "_MTP_ACTIVE", mlx_lm_mtp.is_mtp_active())
    if family == "qwen4_exp":
        _isolate_qwen4_runtime(monkeypatch)
    source, tokens = spec["build"](tmp_path)
    monkeypatch.setattr(oq, "_load_calibration_data", lambda *a, **kw: tokens)
    monkeypatch.setattr("mlx_lm.tokenizer_utils.load", lambda *a, **kw: object())
    monkeypatch.setattr(oq, "load_mlx_lm_tokenizer", lambda *a, **kw: object())
    out = tmp_path / "oq3h"
    oq.quantize_oq_streaming(
        str(source),
        str(out),
        3,
        hadamard=True,
        stream_calibration=spec.get("streamed", True),
        imatrix_num_samples=int(tokens.shape[0]),
        imatrix_seq_length=int(tokens.shape[1]),
        sensitivity_map_override=dict.fromkeys(range(spec["layers"]), 1),
    )
    built = json.loads((out / "config.json").read_text())
    assert built[fmt.CONFIG_KEY]["version"] == fmt.TRELLIS_VERSION
    if family == "qwen4_exp":
        hc = [k for k in built["quantization"] if "hyper_connection.input_mix" in k]
        assert len(hc) == 8
    install_load_hook()
    models = {}
    for name, path in (("v2", out), ("twin", _decoded_twin(out, tmp_path / "twin"))):
        if family == "qwen4_exp":
            configure_qwen4_exp_runtime(path, mode="resident", mtp_enabled=False)
        models[name] = load_vlm_model(path, lazy=False, strict=True)
    module = spec.get("module", "TrellisExperts")
    assert {module, "TrellisLinear"} <= {
        type(m).__name__ for _, m in models["v2"].named_modules()
    }
    for ids in (tokens, tokens[:1, :1], tokens[:, :1]):
        want = models["twin"](ids).logits
        assert _rel(models["v2"](ids).logits, want) < 0.05
    assert moe_offload_compatibility(out) == (True, "")
    streamed = load_vlm_model(out, lazy=True, strict=True)
    assert apply_moe_expert_offload(streamed, out, 0.5) > 0
    assert _rel(streamed(tokens).logits, models["v2"](tokens).logits) < 0.01
    assert moe_offload_stats(streamed)["misses"] > 0
    exact = [
        m
        for _, m in models["v2"].named_modules()
        if hasattr(m, "_exact_experts") and type(m.switch_mlp).__name__ == module
    ]
    assert bool(exact) == (family in ("hy4", "flash"))
    for moe in exact:
        gate_up = moe.switch_mlp["gate_up_proj"]
        routed = mx.random.normal((3, gate_up["tq_isign"].size * 32))
        order = mx.argsort(mx.random.uniform(shape=(3, gate_up["tq_words"].shape[0])))
        inds = order[:, : moe.gate._top_k]
        weights = mx.softmax(mx.random.normal(inds.shape), -1)
        want = moe.switch_mlp(routed, inds, scores=weights, weighted_sum=True)
        assert _rel(moe._exact_experts(routed, inds, weights), want) < 1e-3
    if not exact:
        return
    monkeypatch.setattr(verify_dispatch, "eligible", lambda rows: 2 <= rows <= 6)
    layer = next(
        m
        for _, m in models["v2"].named_modules()
        if hasattr(m, "_verify_moe_graph") and m.mlp is exact[0]
    )
    x = mx.random.normal((1, 3, layer.mlp.gate.weight.shape[1])).astype(mx.bfloat16)
    want = layer.mlp(x)
    assert _rel(layer._mlp_forward(x), want) < 1e-3
    assert layer._verify_moe_graph is not None
    assert mx.array_equal(layer.mlp(x), want)
    caches = {name: model.make_cache() for name, model in models.items()}
    steps = ((tokens[:, :-6], False), (tokens[:, -6:-3], False), (tokens[:, -3:], True))
    for ids, undo in steps:
        cache_rollback.set_undo_armed(undo)
        try:
            got, want = (
                models[name].language_model(ids, cache=caches[name]).logits
                for name in ("v2", "twin")
            )
        finally:
            cache_rollback.set_undo_armed(False)
        assert _rel(got, want) < 0.05
    assert layer._verify_tail_graph is not None
    text = models["v2"].language_model.model
    assert text._verify_stack.graphs


class _Interrupted(Exception):
    pass


def _shard_tensors(out):
    index = json.loads((out / "model.safetensors.index.json").read_text())
    loaded = {f: mx.load(str(out / f)) for f in set(index["weight_map"].values())}
    return {k: loaded[f][k] for k, f in index["weight_map"].items()}


def test_oqh_build_resumes_from_its_finished_shards(tmp_path, monkeypatch):
    monkeypatch.setattr(mlx_lm_mtp, "_MTP_ACTIVE", mlx_lm_mtp.is_mtp_active())
    _isolate_qwen4_runtime(monkeypatch)
    source, tokens = _FAMILIES["qwen4_exp"]["build"](tmp_path)
    monkeypatch.setattr(oq, "_load_calibration_data", lambda *a, **kw: tokens)
    monkeypatch.setattr("mlx_lm.tokenizer_utils.load", lambda *a, **kw: object())
    monkeypatch.setattr(oq, "load_mlx_lm_tokenizer", lambda *a, **kw: object())
    monkeypatch.setattr(oq, "_MAX_SHARD_BYTES", 1)
    monkeypatch.setattr(writer, "_MIN_TILES", 1)

    def build(out):
        oq.quantize_oq_streaming(
            str(source),
            str(out),
            3,
            hadamard=True,
            stream_calibration=False,
            imatrix_num_samples=int(tokens.shape[0]),
            imatrix_seq_length=int(tokens.shape[1]),
            sensitivity_map_override={0: 1, 1: 1},
        )

    build(tmp_path / "full")
    flush = writer.OqhWriter._flush_oqh

    def flush_once(self):
        flush(self)
        raise _Interrupted

    out = tmp_path / "resumed"
    monkeypatch.setattr(writer.OqhWriter, "_flush_oqh", flush_once)
    with pytest.raises(_Interrupted):
        build(out)
    kept = {
        k.rsplit(".", 1)[0]
        for f in out.glob("model-*-of-PLACEHOLDER.safetensors")
        for k in mx.load(str(f))
        if k.endswith(".tq_words")
    }
    assert kept
    monkeypatch.setattr(writer.OqhWriter, "_flush_oqh", flush)
    start = writer.OqhWriter._start
    encoded = []

    def record(self, path, *args, **kw):
        encoded.append(path)
        return start(self, path, *args, **kw)

    monkeypatch.setattr(writer.OqhWriter, "_start", record)
    build(out)
    assert encoded and not kept & set(encoded)
    full, resumed = _shard_tensors(tmp_path / "full"), _shard_tensors(out)
    assert full.keys() == resumed.keys()
    assert all(mx.array_equal(full[k], resumed[k]).item() for k in full)
    configs = [
        json.loads((d / "config.json").read_text()) for d in (tmp_path / "full", out)
    ]
    assert configs[0][fmt.CONFIG_KEY] == configs[1][fmt.CONFIG_KEY]
    with pytest.raises(ValueError, match="already exists"):
        build(out)


def test_oqh_resume_stops_on_a_unit_the_plan_dropped(tmp_path):
    unit = "model.layers.0.self_attn.q_proj"
    mx.save_safetensors(
        str(tmp_path / "model-00002-of-PLACEHOLDER.safetensors"),
        {f"{unit}.{part}": mx.zeros((8,)) for part in writer._PARTS},
    )
    refine = SimpleNamespace(output=tmp_path, weight_map={})
    with pytest.raises(RuntimeError, match=f"holds {unit}, which the plan no longer"):
        writer.OqhWriter(refine, {"tensors": {}}, {}, None, 1, None, resume=True)


def test_deepseek_v41_oqh_build_serves_trellis_experts(tmp_path, monkeypatch):
    source, _ = write_checkpoint(
        tmp_path,
        vision=False,
        dim=256,
        moe_inter_dim=256,
        q_lora_rank=128,
        head_dim=128,
        o_lora_rank=64,
        swiglu_limit=7.0,
    )
    tokens = mx.array([[3, 4, 5, 6, 7, 8, 9, 10], [9, 8, 7, 6, 5, 4, 3, 11]])
    monkeypatch.setattr(oq, "_load_calibration_data", lambda *a, **kw: tokens)
    monkeypatch.setattr(oq, "_MAX_SHARD_BYTES", 1)
    monkeypatch.setattr(writer, "_MIN_TILES", 100)
    adds, add = [], ShardWriter.add
    monkeypatch.setattr(
        ShardWriter, "add", lambda self, v: add(self, v) or adds.append(set(v))
    )
    out = tmp_path / "oq3h"
    quantize_v41(
        source,
        out,
        oq_level=3,
        enhanced=True,
        hadamard=True,
        target_bpw=32,
        hard_cap_bpw=32,
        imatrix_num_samples=2,
        imatrix_seq_length=8,
        sensitivity_map_override={i: 1.0 for i in range(5)},
    )
    config = json.loads((out / "config.json").read_text())
    entries = config[fmt.CONFIG_KEY]["tensors"]
    assert config[fmt.CONFIG_KEY]["version"] == fmt.TRELLIS_VERSION
    assert {"gate_up_proj", "down_proj", "wq_a", "w2"} <= {
        n.rsplit(".", 1)[-1] for n in entries
    }
    assert not any(".compressor." in n for n in entries)
    for keys in adds:
        split = [k.rsplit(".", 2) for k in keys if ".tq_" in k]
        gate_up = {e for e, proj, _ in split if proj == "gate_up_proj"}
        assert gate_up == {e for e, proj, _ in split if proj == "down_proj"}
    install_load_hook()
    built, _ = load_v41(out)
    reference, _ = load_v41(source)
    try:
        experts = built.language_model.layers[0].ffn.experts
        assert type(experts).__name__ == "TrellisExperts"
        assert experts._activation == ("silu", 7.0)
        assert all(
            layer.ffn.trellis_block() is not None
            for layer in built.language_model.layers
        )
        for row in tokens:
            want, got = (
                m.language_model(row[None], cache=m.language_model.make_cache())[0]
                for m in (reference, built)
            )
            want, got = want.astype(mx.float32), got.astype(mx.float32)
            lp = want - mx.logsumexp(want, -1, keepdims=True)
            lq = got - mx.logsumexp(got, -1, keepdims=True)
            assert mx.mean(mx.sum(mx.exp(lp) * (lp - lq), -1)).item() < 0.05
        assert moe_offload_compatibility(out) == (True, "")
        streamed, _ = load_v41(
            out, moe_expert_offload_resident_fraction=0.75, a8_prefill=True
        )
        try:
            slots = streamed._moe_offload_slots[0]
            layer = streamed.language_model.layers[0]
            x = mx.random.normal((1, 12, 256)).astype(mx.bfloat16)
            want = built.language_model.layers[0].ffn(x, None)
            assert mx.array_equal(layer.ffn(x, None), want).item()
            assert slots.misses > 0
            rows = mx.random.normal((1, 200, 256)).astype(mx.bfloat16)
            plain = built.language_model.layers[0].ffn(rows, None)
            int8 = layer.ffn(rows, None)
            assert mx.array_equal(int8, plain).item() != is_nax_available()
            assert _rel(int8, plain) < 0.02
            first = layer.ffn.experts(x[:, :1], mx.array([[[0, 1]]]))
            second = layer.ffn.experts(x[:, :1], mx.array([[[2, 3]]]))
            for i, actual in enumerate((first, second)):
                ids = mx.array([[[2 * i, 2 * i + 1]]])
                assert mx.array_equal(actual, experts(x[:, :1], ids)).item()
            slots.release_slots(slots.floor)
            assert mx.array_equal(layer.ffn(x, None), want).item()
            slots.restore_slots()
            assert mx.array_equal(layer.ffn(x, None), want).item()
        finally:
            streamed.close()
        staged = adapter_for("deepseek_v41").load_first(str(out), 3)
        assert mx.array_equal(
            staged.layers[2].ffn.experts["gate_up_proj"]["tq_words"],
            built.language_model.layers[2].ffn.experts["gate_up_proj"]["tq_words"],
        )
    finally:
        built.close()
        reference.close()


@pytest.mark.parametrize("text_only", [False, True], ids=["vlm", "text"])
def test_muse_glimmer_oqh_build_serves_trellis_linears(
    tmp_path, monkeypatch, text_only
):
    source, out = tmp_path / "src", tmp_path / "oq3h"
    _muse_glimmer_stream_source(source, hidden_size=512, intermediate_size=512)
    tokens = mx.arange(2, 34).reshape(2, 16)
    monkeypatch.setattr(oq, "_load_calibration_data", lambda *a, **kw: tokens)
    oq.quantize_oq_streaming(
        str(source),
        str(out),
        3,
        hadamard=True,
        text_only=text_only,
        stream_calibration=True,
        imatrix_num_samples=2,
        imatrix_seq_length=16,
        sensitivity_map_override={0: 1.0, 1: 1.0},
    )
    built = json.loads((out / "config.json").read_text())
    assert len(built[fmt.CONFIG_KEY]["tensors"]) == 16
    install_load_hook()
    twin = _decoded_twin(out, tmp_path / "twin")
    if text_only:
        (v2, _), (want, _) = load_model(out), load_model(twin)
    else:
        v2, want = (load_vlm_model(p, lazy=False, strict=True) for p in (out, twin))
    for layer in v2.layers:
        assert layer.mlp.gate_proj._group[0] is layer.mlp.up_proj._group[0]
    for ids in (tokens, tokens[:1, :1], tokens[:1, :8]):
        got, ref = (getattr(y, "logits", y) for y in (v2(ids), want(ids)))
        assert _rel(got, ref) < 0.05


@pytest.mark.parametrize("limit", [None, 2.0])
def test_ling33_reads_rotated_experts_of_the_first_oqh_format(limit):
    glu = bailing_hybrid.SwitchGLU(256, 256, 16)
    if limit:
        glu.activation = bailing_hybrid.ClampedSwiGLU(limit)
    rng = np.random.default_rng(5)
    for name in ("gate_proj", "up_proj", "down_proj"):
        proj = OqhSwitchLinear(256, 256, 16, 3, 256)
        proj.weight = mx.array(rng.integers(0, 2**32, proj.weight.shape, np.uint32))
        proj.rscale = mx.array(rng.uniform(0.01, 0.05, proj.rscale.shape), mx.bfloat16)
        proj.oqh_signs = mx.ones((1, 256), mx.bfloat16)
        setattr(glu, name, proj)
    gate, up, down = glu.gate_proj, glu.up_proj, glu.down_proj
    runtime._install_mlp(glu)
    for rows in (1, 64):
        x = mx.array(rng.standard_normal((1, rows, 256)) * 4, mx.bfloat16)
        routes = mx.array(rng.integers(0, 16, (1, rows, 2)), mx.uint32)
        wide = mx.expand_dims(x, (-2, -3))
        silu, value = nn.silu(gate(wide, routes)), up(wide, routes)
        if limit:
            silu, value = mx.minimum(silu, limit), mx.clip(value, -limit, limit)
        want = down(silu * value, routes).squeeze(-2)
        assert _rel(glu(x, routes), want) < 0.02


def test_ling33_oqh_build_serves_attention_and_clamped_experts(tmp_path, monkeypatch):
    config = _ling33_config()
    limits = [0, 0, 0.5, 0.5]
    config["text_config"].update(
        hidden_size=256,
        intermediate_size=384,
        moe_intermediate_size=256,
        head_dim=128,
        q_lora_rank=128,
        qk_nope_head_dim=56,
        v_head_dim=64,
        index_n_heads=1,
        index_head_dim=128,
        num_experts=8,
        num_experts_per_tok=2,
        num_shared_experts=1,
        expert_swiglu_limit_list=limits,
        share_expert_swiglu_limit_list=limits,
    )
    mx.random.seed(33)
    model = ling_vl.Model(ling_vl.ModelArgs.from_dict(config))
    model.set_dtype(mx.bfloat16)
    attention = model.layers[3].attention
    attention.w_kc = mx.random.normal(attention.w_kc.shape).astype(mx.bfloat16)
    attention.w_vc = mx.random.normal(attention.w_vc.shape).astype(mx.bfloat16)
    source, out = tmp_path / "source", tmp_path / "oq3h"
    _ling_write(source, config, _ling_released_weights(config, model))
    tokens = mx.random.randint(0, 100, (4, 72))
    monkeypatch.setattr(oq, "_load_calibration_data", lambda *a, **kw: tokens)
    monkeypatch.setattr("mlx_lm.tokenizer_utils.load", lambda *a, **kw: object())
    monkeypatch.setattr(oq, "load_mlx_lm_tokenizer", lambda *a, **kw: object())
    oq.quantize_oq_streaming(
        str(source),
        str(out),
        3,
        hadamard=True,
        stream_calibration=True,
        imatrix_num_samples=4,
        imatrix_seq_length=72,
    )
    built = json.loads((out / "config.json").read_text())
    entries = {
        f"{i}.{name}"
        for i, name in (
            p.removeprefix("model.layers.").split(".", 1)
            for p in built[fmt.CONFIG_KEY]["tensors"]
        )
    }
    moe = [f"mlp.switch_mlp.{p}_proj" for p in ("gate_up", "down")]
    moe += [f"mlp.shared_experts.{p}_proj" for p in ("gate", "up", "down")]
    kda = [f"attention.{p}_proj" for p in "qkvfgo"]
    csa = ["q_a_proj", "q_b_proj", "dense", "indexer.wq_b", "indexer.wk"]
    csa = [f"attention.{p}" for p in (*csa, "indexer.wk_gate")]
    assert entries == {
        *(f"0.{n}" for n in (*kda, *(f"mlp.{p}_proj" for p in ("gate", "up", "down")))),
        *(f"{i}.{n}" for i in (1, 2) for n in (*kda, *moe)),
        *(f"3.{n}" for n in (*csa, *moe)),
    }
    install_load_hook()
    v2, twin = (
        load_model(p, get_model_classes=lambda config: (ling_vl.Model, ling_vl.ModelArgs))[0]
        for p in (out, _decoded_twin(out, tmp_path / "twin"))
    )
    x = (mx.random.normal((1, 48, 256)) * 4).astype(mx.bfloat16)
    for i, (layer, want) in enumerate(zip(v2.layers, twin.layers)):
        small = [layer.attention.b_proj if i < 3 else layer.attention.g_proj]
        small += [layer.mlp.gate.gate_proj] if i else []
        assert {type(m) for m in small} == {nn.Linear}
        for rows in (x, x[:, :1]):
            mask = mx.tril(mx.ones((rows.shape[1],) * 2, mx.bool_)) if i == 3 else None
            got = (layer.attention(rows, mask), layer.mlp(rows))
            ref = (want.attention(rows, mask), want.mlp(rows))
            assert all(_rel(a, b) < 0.05 for a, b in zip(got, ref)), i
        if i:
            assert layer.mlp._trellis_block
            layer.mlp.shared_experts = want.mlp.shared_experts
            object.__setattr__(layer.mlp, "_trellis_block", None)
            assert _rel(layer.mlp(x), want.mlp(x)) < 0.05


def test_job_rejects_zeroed_scales_for_nonzero_weights(monkeypatch):
    w = mx.ones((2, 128, 128), dtype=mx.float32) * 0.02
    ineg = quantize.negative_signs("test.in", 128)
    oneg = np.stack([quantize.negative_signs(f"test.out.{e}", 128) for e in range(2)])
    grams = mx.broadcast_to(mx.eye(128, dtype=mx.float32)[None], (2, 128, 128))
    factors = quantize.factor(grams, ineg)
    unread = (*factors[:2], np.ones((2, 128), dtype=bool))
    job = quantize.Job("t4", w, ineg, oneg, unread, lambda _: None)
    assert not mx.any(job.scale).item()
    monkeypatch.setattr(
        quantize, "stored_basis", lambda w, *a, **kw: mx.zeros_like(w)
    )
    with pytest.raises(RuntimeError, match="collapsed to all-zero scales"):
        quantize.Job("t4", w, ineg, oneg, factors, lambda _: None)


def test_mixed_code_siblings_stack_by_code_and_share_nax_rotation():
    rng = np.random.default_rng(17)
    k = 6656
    isign = _sign_bits(rng, k)
    specs = [("q", "t4", 256), ("k", "t4", 128), ("v", "t4", 128), ("g", "t3", 256)]
    mod = nn.Module()
    for name, code, n in specs:
        t, _ = _trellis_matrix(rng, code, n, k, isign)
        setattr(
            mod,
            name,
            TrellisLinear(name, {f"{name}.{p}": mx.array(v) for p, v in t.items()}),
        )
    xs = [mx.random.normal((1, rows, k)).astype(mx.bfloat16) for rows in (1, 8)]
    want = [[getattr(mod, name)(x) for name, _, _ in specs] for x in xs]
    mx.eval(want)
    install(mod)
    assert len({id(getattr(mod, name)._group[0]) for name in ("q", "k", "v")}) == 1
    assert mod.g._group is None
    assert len({getattr(mod, name)._input_key for name, _, _ in specs}) == 1
    for x, expected in zip(xs, want):
        for (name, _, _), y in zip(specs, expected):
            assert _rel(getattr(mod, name)(x), y) < 1e-2
    with exact_rows():
        rows = [
            mx.concatenate(
                [getattr(mod, name)(xs[1][:, i : i + 1]) for i in range(8)], axis=1
            )
            for name, _, _ in specs
        ]
        for (name, _, _), y in zip(specs, rows):
            assert mx.array_equal(getattr(mod, name)(xs[1]), y)
