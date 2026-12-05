# SPDX-License-Identifier: MIT
"""Exactness, validation, cache, MTP, CED, and real-adapter tests for DeepSeek-V4.1 looping."""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten
from test_deepseek_v41 import load_reference_weights

from omlx.cache.paged_ssd_cache import (
    PagedSSDCacheManager,
    numerics_revision_for_model,
)
from omlx.model_profiles import MODEL_SPECIFIC_PROFILE_FIELDS, UNIVERSAL_FIELDS_SET
from omlx.model_settings import (
    ModelSettings,
    loop_adapter_conflict,
    resolve_loop_conflicts,
)
from omlx.models.vlm import VLMModelAdapter
from omlx.patches.deepseek_v41 import decode_fused
from omlx.patches.deepseek_v41.config import ModelConfig
from omlx.patches.deepseek_v41.language import LanguageModel
from omlx.patches.deepseek_v41.loop import (
    ENTRY_EPS,
    EntryWeights,
    LoopPlan,
    LoopSpec,
    LoraPair,
    SideAdapter,
    Visit,
    apply_lora,
    entry_apply,
    load_export,
    loop_adapter_resident_bytes,
    loop_cd,
    loopcd_bypasses_prefix_cache,
    validate,
)
from omlx.patches.deepseek_v41.model import Model
from omlx.patches.deepseek_v41.quantization import QuantizedProjection
from omlx.request import Request, SamplingParams


# Optional path to real extracted adapters for local verification (skipped if unset).
def _find_real_adapters_dir() -> Path | None:
    raw = os.environ.get("DSV41_LOOP_ADAPTERS_DIR")
    if not raw:
        return None
    p = Path(raw)
    if (p / "r5a-000300" / "loop.json").is_file():
        return p
    return None


def _full_v41_config() -> ModelConfig:
    """Official DeepSeek-V4.1-Flash 40-layer geometry."""
    return ModelConfig(
        vocab_size=129280,
        dim=5120,
        moe_inter_dim=2304,
        n_layers=40,
        n_mtp_layers=3,
        n_heads=64,
        n_routed_experts=384,
        n_shared_experts=1,
        n_activated_experts=6,
        q_lora_rank=1280,
        head_dim=512,
        rope_head_dim=64,
        o_groups=8,
        o_lora_rank=1024,
        window_size=128,
        compress_ratios=(0, 0) + (2,) * 18 + (1,) * 20 + (0, 0, 0),
        kv_source_layers=(2, 8, 14, 20),
        index_source_layers=(2, 8, 14, 20, 24, 28, 32, 36),
        index_n_heads=32,
        index_head_dim=128,
        index_topk=2048,
        candidate_source_layer=14,
        candidate_block_size=64,
        candidate_topk_blocks=16,
        hc_mult=4,
        engram_layer_ids=(1, 14),
        engram_num_embeddings=(1024, 1024),
        engram_max_ngram_size=3,
        engram_vocab_size=64,
        engram_n_heads=8,
        engram_head_dim=160,
        engram_compressed_vocab_size=64,
        dspark_block_size=5,
        dspark_target_layer_ids=(37, 38, 39),
    )


def _loop_config(
    *, mtp: bool = False, ced: bool = False, quantized_shapes: bool = False, **overrides
) -> ModelConfig:
    """10-layer V4.1 config supporting core=[6, 8), coda=[8, 10), CED mid=5, Engram=1, DSpark=(8, 9)."""
    if quantized_shapes:
        base = dict(
            vocab_size=64,
            dim=1024,
            moe_inter_dim=256,
            n_layers=10,
            n_heads=8,
            q_lora_rank=256,
            head_dim=512,
            rope_head_dim=64,
            o_groups=2,
            o_lora_rank=256,
            index_n_heads=8,
            index_head_dim=128,
            index_topk=3,
            n_routed_experts=8,
            n_activated_experts=2,
            window_size=4,
            dtype="bf16",
            expert_dtype=None,
            n_mtp_layers=0,
            max_seq_len=64,
            max_batch_size=2,
            hc_mult=4,
            hc_sinkhorn_iters=3,
            compress_ratios=(0, 2, 2, 2, 2, 1, 1, 1, 1, 1),
            kv_source_layers=(1, 5),
            index_source_layers=(1, 5, 6, 8),
            candidate_source_layer=5,
            candidate_block_size=2,
            candidate_topk_blocks=2,
            ced_prefill=ced,
        )
    else:
        base = dict(
            vocab_size=64,
            dim=32,
            moe_inter_dim=32,
            n_layers=10,
            n_heads=4,
            q_lora_rank=32,
            head_dim=32,
            rope_head_dim=8,
            o_groups=2,
            o_lora_rank=16,
            index_n_heads=8,
            index_head_dim=32,
            index_topk=3,
            n_routed_experts=4,
            n_activated_experts=2,
            window_size=4,
            dtype="bf16",
            expert_dtype=None,
            n_mtp_layers=0,
            max_seq_len=64,
            max_batch_size=2,
            hc_mult=4,
            hc_sinkhorn_iters=3,
            compress_ratios=(0, 2, 2, 2, 2, 1, 1, 1, 1, 1),
            kv_source_layers=(1, 5),
            index_source_layers=(1, 5, 6, 8),
            candidate_source_layer=5,
            candidate_block_size=2,
            candidate_topk_blocks=2,
            ced_prefill=ced,
        )
    if mtp:
        base.update(
            preserve_mtp=True,
            n_mtp_layers=3,
            dspark_block_size=3,
            dspark_noise_token_id=2,
            dspark_target_layer_ids=(8, 9),
            dspark_n_routed_experts=2,
            dspark_n_activated_experts=1,
            dspark_markov_rank=32,
            compress_ratios=(0, 2, 2, 2, 2, 1, 1, 1, 1, 1, 0, 0, 0),
        )
    base.update(overrides)
    return ModelConfig(**base)


def _write_safetensors(path: Path, arrays: dict[str, np.ndarray]) -> str:
    """Write a contiguous little-endian safetensors file and return its sha256 hex digest."""
    dtype_map = {
        np.dtype(np.float32): "F32",
        np.dtype(np.float16): "F16",
        np.dtype(np.int32): "I32",
        np.dtype(np.uint16): "BF16",
    }
    header: dict[str, dict] = {}
    chunks: list[bytes] = []
    offset = 0
    for key in sorted(arrays):
        arr = np.ascontiguousarray(arrays[key])
        raw = arr.tobytes()
        header[key] = {
            "dtype": dtype_map[arr.dtype],
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    blob = struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(chunks)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(blob)
    return hashlib.sha256(blob).hexdigest()


def _site_shapes(
    cfg: ModelConfig, rank: int
) -> dict[str, tuple[tuple[int, int], tuple[int, int]]]:
    q_out = cfg.n_heads * cfg.head_dim
    gin = q_out // cfg.o_groups
    o_in = cfg.o_groups * cfg.o_lora_rank
    return {
        "wq_a": ((cfg.dim, rank), (rank, cfg.q_lora_rank)),
        "wkv": ((cfg.dim, rank), (rank, cfg.head_dim)),
        "wq_b": ((cfg.q_lora_rank, rank), (rank, q_out)),
        "wo_a": ((gin, rank), (rank, cfg.o_lora_rank)),
        "wo_b": ((o_in, rank), (rank, cfg.dim)),
        "shexp_w1": ((cfg.dim, rank), (rank, cfg.moe_inter_dim)),
        "shexp_w3": ((cfg.dim, rank), (rank, cfg.moe_inter_dim)),
        "shexp_w2": ((cfg.moe_inter_dim, rank), (rank, cfg.dim)),
    }


def _make_synthetic_weights(
    cfg: ModelConfig,
    *,
    core: tuple[int, int] = (6, 8),
    coda_layers: tuple[int, ...] = (8, 9),
    passes: int = 3,
    entry_rank: int = 8,
    lora_rank: int = 4,
    zero_gates: bool = False,
    zero_lora_b: bool = False,
    targets: tuple[str, ...] = (
        "shexp_w1",
        "shexp_w2",
        "shexp_w3",
        "wkv",
        "wo_a",
        "wo_b",
        "wq_a",
        "wq_b",
    ),
    seed: int = 2026,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    entry_tensors: dict[str, np.ndarray] = {}
    for q in range(1, passes):
        if zero_gates:
            gs = np.zeros((cfg.hc_mult, cfg.dim), dtype=np.float32)
            gm = np.zeros((cfg.hc_mult, cfg.dim), dtype=np.float32)
        else:
            gs = (0.15 * rng.standard_normal((cfg.hc_mult, cfg.dim))).astype(np.float32)
            gm = (0.15 * rng.standard_normal((cfg.hc_mult, cfg.dim))).astype(np.float32)
        entry_tensors[f"entry.p{q}.gs"] = gs
        entry_tensors[f"entry.p{q}.gm"] = gm
        entry_tensors[f"entry.p{q}.a"] = (
            0.05 * rng.standard_normal((2 * cfg.dim, entry_rank))
        ).astype(np.float32)
        entry_tensors[f"entry.p{q}.b"] = (
            0.05 * rng.standard_normal((entry_rank, cfg.dim))
        ).astype(np.float32)

    shapes = _site_shapes(cfg, lora_rank)

    def build_adapter_tensors(layers: list[int]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for lid in layers:
            for tgt in targets:
                sa, sb = shapes[tgt]
                if tgt == "wo_a":
                    for g in range(cfg.o_groups):
                        pfx = f"blocks.{lid}.attn.linears.wo_a.g{g}"
                        out[f"{pfx}.lora_a"] = (0.08 * rng.standard_normal(sa)).astype(
                            np.float32
                        )
                        out[f"{pfx}.lora_b"] = (
                            np.zeros(sb, dtype=np.float32)
                            if zero_lora_b
                            else (0.08 * rng.standard_normal(sb)).astype(np.float32)
                        )
                elif tgt.startswith("shexp_"):
                    sub = tgt[len("shexp_") :]
                    pfx = f"blocks.{lid}.ffn.shared_experts.{sub}"
                    out[f"{pfx}.lora_a"] = (0.08 * rng.standard_normal(sa)).astype(
                        np.float32
                    )
                    out[f"{pfx}.lora_b"] = (
                        np.zeros(sb, dtype=np.float32)
                        if zero_lora_b
                        else (0.08 * rng.standard_normal(sb)).astype(np.float32)
                    )
                else:
                    pfx = f"blocks.{lid}.attn.linears.{tgt}"
                    out[f"{pfx}.lora_a"] = (0.08 * rng.standard_normal(sa)).astype(
                        np.float32
                    )
                    out[f"{pfx}.lora_b"] = (
                        np.zeros(sb, dtype=np.float32)
                        if zero_lora_b
                        else (0.08 * rng.standard_normal(sb)).astype(np.float32)
                    )
        return out

    core_tensors = build_adapter_tensors(list(range(core[0], core[1])))
    coda_tensors = build_adapter_tensors(list(coda_layers))
    return entry_tensors, core_tensors, coda_tensors


def _write_sushi_export(
    root: Path,
    cfg: ModelConfig,
    *,
    core: tuple[int, int] = (6, 8),
    coda_layers: tuple[int, ...] = (8, 9),
    passes: int = 3,
    entry_rank: int = 8,
    lora_rank: int = 4,
    lora_scale: float = 2.0,
    lora_round: str = "trainer",
    control: bool = False,
    zero_gates: bool = False,
    zero_lora_b: bool = False,
    targets: tuple[str, ...] = (
        "shexp_w1",
        "shexp_w2",
        "shexp_w3",
        "wkv",
        "wo_a",
        "wo_b",
        "wq_a",
        "wq_b",
    ),
    include_core: bool = True,
    include_coda: bool = True,
    seed: int = 2026,
    entry_tensors: dict[str, np.ndarray] | None = None,
    core_tensors: dict[str, np.ndarray] | None = None,
    coda_tensors: dict[str, np.ndarray] | None = None,
) -> Path:
    if entry_tensors is None or core_tensors is None or coda_tensors is None:
        et, ct, dt = _make_synthetic_weights(
            cfg,
            core=core,
            coda_layers=coda_layers,
            passes=passes,
            entry_rank=entry_rank,
            lora_rank=lora_rank,
            zero_gates=zero_gates,
            zero_lora_b=zero_lora_b,
            targets=targets,
            seed=seed,
        )
        entry_tensors = et if entry_tensors is None else entry_tensors
        core_tensors = ct if core_tensors is None else core_tensors
        coda_tensors = dt if coda_tensors is None else coda_tensors

    root.mkdir(parents=True, exist_ok=True)
    entry_sha = _write_safetensors(root / "entry.safetensors", entry_tensors)
    adapters_meta: dict[str, dict] = {}
    sorted_targets = sorted(targets)
    alpha = lora_scale * lora_rank

    if include_core:
        core_sha = _write_safetensors(
            root / "core" / "adapter.safetensors", core_tensors
        )
        core_cfg = {
            "format": "exl3-mlx-deepseek-short-text-v1-wide1",
            "adapter_sha256": core_sha,
            "rank": lora_rank,
            "alpha": alpha,
            "adapter_layers": list(range(core[0], core[1])),
            "expert_adapter_layers": [],
            "activation_mode": "checkpoint",
            "engine_semantics": "deepseek-v41-sparse-prefill-v4-grouped-vjp-nested-attention",
            "targets": sorted_targets,
        }
        if "wo_a" in sorted_targets:
            core_cfg["wo_a_groups"] = cfg.o_groups
        (root / "core" / "adapter_config.json").write_text(
            json.dumps(core_cfg, indent=2)
        )
        adapters_meta["core"] = {
            "layers": list(range(core[0], core[1])),
            "adapter_sha256": core_sha,
            "targets": sorted_targets,
        }

    if include_coda:
        coda_sha = _write_safetensors(
            root / "coda" / "adapter.safetensors", coda_tensors
        )
        coda_cfg = {
            "format": "exl3-mlx-deepseek-short-text-v1-wide1",
            "adapter_sha256": coda_sha,
            "rank": lora_rank,
            "alpha": alpha,
            "adapter_layers": list(coda_layers),
            "expert_adapter_layers": [],
            "activation_mode": "checkpoint",
            "engine_semantics": "deepseek-v41-sparse-prefill-v4-grouped-vjp-nested-attention",
            "targets": sorted_targets,
        }
        if "wo_a" in sorted_targets:
            coda_cfg["wo_a_groups"] = cfg.o_groups
        (root / "coda" / "adapter_config.json").write_text(
            json.dumps(coda_cfg, indent=2)
        )
        adapters_meta["coda"] = {
            "layers": list(coda_layers),
            "adapter_sha256": coda_sha,
            "targets": sorted_targets,
        }

    loop_meta = {
        "format": "sushi-dsv41-loop-v1",
        "core": [core[0], core[1]],
        "coda": list(coda_layers),
        "passes": passes,
        "entry_rank": entry_rank,
        "hidden": cfg.dim,
        "hc_mult": cfg.hc_mult,
        "lora_rank": lora_rank,
        "lora_scale": lora_scale,
        "lora_round": lora_round,
        "control": control,
        "entry_sha256": entry_sha,
        "adapters": adapters_meta,
    }
    (root / "loop.json").write_text(json.dumps(loop_meta, indent=2))
    return root


def _write_trainer_export(
    root: Path,
    cfg: ModelConfig,
    *,
    core: tuple[int, int] = (6, 8),
    passes: int = 3,
    lora_rank: int = 4,
    lora_scale: float = 2.0,
    lora_round: str = "trainer",
    control: bool = False,
    entry_tensors: dict[str, np.ndarray],
    core_tensors: dict[str, np.ndarray],
    coda_tensors: dict[str, np.ndarray],
) -> Path:
    loop_dir = root / "loop"
    loop_dir.mkdir(parents=True, exist_ok=True)
    combined: dict[str, np.ndarray] = {}
    for k, v in entry_tensors.items():
        combined[f"loop.{k}"] = v
    for k, v in core_tensors.items():
        combined[f"loop.core.{k}"] = v
    for k, v in coda_tensors.items():
        combined[f"loop.coda.{k}"] = v
    _write_safetensors(loop_dir / "loop.safetensors", combined)
    loop_cfg = {
        "spec": {
            "lora_mode": "stem",
            "core_start": core[0],
            "core_end": core[1],
            "passes": passes,
            "lora_rank": lora_rank,
        },
        "training": {
            "cfg": {
                "scale": lora_scale,
                "lora_round": lora_round,
                "control": control,
            }
        },
    }
    (loop_dir / "loop_config.json").write_text(json.dumps(loop_cfg, indent=2))
    return root


def _np_rms(x: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + np.float64(ENTRY_EPS))


def _np_entry_ref(
    anchor: np.ndarray,
    prev: np.ndarray,
    gs: np.ndarray,
    gm: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
) -> np.ndarray:
    af = anchor.astype(np.float64)
    sf = prev.astype(np.float64)
    rms_af = _np_rms(af)
    rms_sf = _np_rms(sf)
    ns = sf / rms_sf
    na = af / rms_af
    s_hat = ns * (rms_af / _np_rms(ns))
    pair = np.concatenate([ns, na], axis=-1)
    delta = (pair @ a.astype(np.float64)) @ b.astype(np.float64)
    out = (
        af
        + np.tanh(gs.astype(np.float64)) * (s_hat - af)
        + gm.astype(np.float64) * delta
    )
    return out.astype(np.float32)


def _np_loop_cd_ref(final: np.ndarray, ref: np.ndarray, omega: float) -> np.ndarray:
    mf = final.astype(np.float64)
    rf = ref.astype(np.float64)
    pushed = mf + float(omega) * (mf - rf)
    out = pushed * (_np_rms(mf) / _np_rms(pushed))
    return out.astype(np.float32)


def _build_quantized_loop_model(cfg: ModelConfig, seed: int = 4121) -> LanguageModel:
    """Build a quantized LanguageModel whose blocks pass decode_fused.supported()."""
    model = LanguageModel(cfg)
    load_reference_weights(model, seed=seed, scale=0.03)
    fp32_keys = ("hc_", "attn_sink", "gate.bias", "compressor.")
    retyped = []
    for name, value in tree_flatten(model.parameters()):
        dt = mx.float32 if any(k in name for k in fp32_keys) else mx.bfloat16
        retyped.append((name, value.astype(dt)))
    model.load_weights(retyped, strict=True)
    for layer in model.layers:
        att, ffn = layer.attn, layer.ffn
        for name in ("wq_a", "wkv", "wq_b", "wo_b"):
            w = getattr(att, name).weight.astype(mx.bfloat16)
            packed, scales = mx.quantize(w, group_size=32, bits=8, mode="mxfp8")[:2]
            setattr(att, name, QuantizedProjection(packed, scales, 8, "mxfp8"))
        packed, scales = mx.quantize(
            att.wo_a.weight.astype(mx.bfloat16), group_size=32, bits=8, mode="mxfp8"
        )[:2]
        att.wo_a.weight = mx.dequantize(
            packed, scales, None, group_size=32, bits=8, mode="mxfp8", dtype=mx.bfloat16
        )
        for name in ("w1", "w2", "w3"):
            w_exp = getattr(ffn.experts, name).weight.astype(mx.bfloat16)
            p_e, s_e = mx.quantize(w_exp, group_size=32, bits=4, mode="mxfp4")[:2]
            setattr(ffn.experts, name, QuantizedProjection(p_e, s_e, 4, "mxfp4"))
            w_sh = getattr(ffn.shared_experts, name).weight.astype(mx.bfloat16)
            p_s, s_s = mx.quantize(w_sh, group_size=32, bits=8, mode="mxfp8")[:2]
            setattr(ffn.shared_experts, name, QuantizedProjection(p_s, s_s, 8, "mxfp8"))
    mx.eval(model.parameters())
    return model


# ── 1. Math parity & exactness ───────────────────────────────────────────────


@pytest.mark.parametrize("rows", [1, 5, 40])
@pytest.mark.parametrize("ndim", [3, 4])
def test_entry_apply_math_parity_and_exact_rows(rows, ndim):
    rng = np.random.default_rng(100 + rows + ndim)
    hc, dim, rank = 4, 128, 16
    shape = (1, rows, hc, dim) if ndim == 4 else (rows, hc, dim)
    anchor_f32 = rng.standard_normal(shape).astype(np.float32)
    prev_f32 = rng.standard_normal(shape).astype(np.float32)
    gs_np = (0.1 * rng.standard_normal((hc, dim))).astype(np.float32)
    gm_np = (0.1 * rng.standard_normal((hc, dim))).astype(np.float32)
    a_np = (0.04 * rng.standard_normal((2 * dim, rank))).astype(np.float32)
    b_np = (0.04 * rng.standard_normal((rank, dim))).astype(np.float32)

    weights = EntryWeights(
        gs=mx.array(gs_np),
        gm=mx.array(gm_np),
        a=mx.array(a_np),
        b=mx.array(b_np),
        is_zero=False,
    )

    # FP32 parity against independent FP64 reference
    out_f32 = entry_apply(mx.array(anchor_f32), mx.array(prev_f32), weights)
    ref_f32 = _np_entry_ref(anchor_f32, prev_f32, gs_np, gm_np, a_np, b_np)
    assert out_f32.dtype == mx.float32
    np.testing.assert_allclose(np.asarray(out_f32), ref_f32, atol=2e-5, rtol=1e-4)

    # BF16 parity (single round)
    anchor_bf16 = mx.array(anchor_f32).astype(mx.bfloat16)
    prev_bf16 = mx.array(prev_f32).astype(mx.bfloat16)
    out_bf16 = entry_apply(anchor_bf16, prev_bf16, weights)
    ref_bf16 = mx.array(
        _np_entry_ref(
            np.asarray(anchor_bf16.astype(mx.float32)),
            np.asarray(prev_bf16.astype(mx.float32)),
            gs_np,
            gm_np,
            a_np,
            b_np,
        )
    ).astype(mx.bfloat16)
    assert out_bf16.dtype == mx.bfloat16
    diff = np.abs(
        np.asarray(out_bf16.astype(mx.float32))
        - np.asarray(ref_bf16.astype(mx.float32))
    )
    assert diff.max() <= 2e-2
    assert diff.mean() < 2e-4

    # Row-exact mode must match 1-row steps bit-for-bit
    exact = entry_apply(anchor_bf16, prev_bf16, weights, exact_rows=True)
    seq_axis = -3
    parts = [
        entry_apply(
            anchor_bf16[r : r + 1] if ndim == 3 else anchor_bf16[:, r : r + 1],
            prev_bf16[r : r + 1] if ndim == 3 else prev_bf16[:, r : r + 1],
            weights,
            exact_rows=False,
        )
        for r in range(rows)
    ]
    solo = mx.concatenate(parts, axis=seq_axis)
    np.testing.assert_array_equal(
        np.asarray(exact.view(mx.uint16)), np.asarray(solo.view(mx.uint16))
    )


def test_entry_apply_zero_gates_bitwise_identity():
    rng = np.random.default_rng(7)
    anchor = mx.array(rng.standard_normal((1, 5, 4, 64)).astype(np.float32)).astype(
        mx.bfloat16
    )
    prev = mx.array(rng.standard_normal((1, 5, 4, 64)).astype(np.float32)).astype(
        mx.bfloat16
    )
    zeros = mx.zeros((4, 64), mx.float32)
    a = mx.array(rng.standard_normal((128, 8)).astype(np.float32))
    b = mx.array(rng.standard_normal((8, 64)).astype(np.float32))

    # Fast short-circuit (is_zero=True) AND full math path (is_zero=False) both return anchor bits
    for is_zero in (True, False):
        w = EntryWeights(gs=zeros, gm=zeros, a=a, b=b, is_zero=is_zero)
        out = entry_apply(anchor, prev, w)
        np.testing.assert_array_equal(
            np.asarray(out.view(mx.uint16)), np.asarray(anchor.view(mx.uint16))
        )


@pytest.mark.parametrize("rows", [1, 5, 40])
@pytest.mark.parametrize("omega", [0.0, 0.25, 0.3, 0.5, 4.0])
def test_loop_cd_math_parity_and_exact_rows(rows, omega):
    rng = np.random.default_rng(200 + rows)
    final_np = rng.standard_normal((1, rows, 4, 128)).astype(np.float32)
    ref_np = rng.standard_normal((1, rows, 4, 128)).astype(np.float32)

    out_f32 = loop_cd(mx.array(final_np), mx.array(ref_np), omega)
    expected_f32 = (
        final_np if omega == 0.0 else _np_loop_cd_ref(final_np, ref_np, omega)
    )
    np.testing.assert_allclose(np.asarray(out_f32), expected_f32, atol=2e-6, rtol=1e-5)

    final_bf16 = mx.array(final_np).astype(mx.bfloat16)
    ref_bf16 = mx.array(ref_np).astype(mx.bfloat16)
    out_bf16 = loop_cd(final_bf16, ref_bf16, omega)
    if omega == 0.0:
        np.testing.assert_array_equal(
            np.asarray(out_bf16.view(mx.uint16)), np.asarray(final_bf16.view(mx.uint16))
        )
    exact = loop_cd(final_bf16, ref_bf16, omega, exact_rows=True)
    solo = mx.concatenate(
        [
            loop_cd(final_bf16[:, r : r + 1], ref_bf16[:, r : r + 1], omega)
            for r in range(rows)
        ],
        axis=1,
    )
    np.testing.assert_array_equal(
        np.asarray(exact.view(mx.uint16)), np.asarray(solo.view(mx.uint16))
    )


@pytest.mark.parametrize("rows", [1, 5, 40])
@pytest.mark.parametrize("rounding", ["trainer", "sushi"])
@pytest.mark.parametrize("scale", [2.0, 1.5])
def test_apply_lora_2d_and_grouped_wo_a_parity_and_exact_rows(rows, rounding, scale):
    rng = np.random.default_rng(300 + rows)
    # 2D standard site
    in_dim, out_dim, rank = 64, 48, 8
    x_bf16 = mx.array(rng.standard_normal((1, rows, in_dim)).astype(np.float32)).astype(
        mx.bfloat16
    )
    y_bf16 = mx.array(
        rng.standard_normal((1, rows, out_dim)).astype(np.float32)
    ).astype(mx.bfloat16)
    a_np = (0.05 * rng.standard_normal((in_dim, rank))).astype(np.float32)
    b_np = (0.05 * rng.standard_normal((rank, out_dim))).astype(np.float32)
    pair = LoraPair.create(mx.array(a_np), mx.array(b_np), scale, rounding)

    got = apply_lora(x_bf16, y_bf16, pair)
    # Unfolded exact MLX reference
    delta_ref = mx.array(scale, mx.float32) * (
        (x_bf16.astype(mx.float32) @ mx.array(a_np)) @ mx.array(b_np)
    )
    if rounding == "trainer":
        want = (y_bf16.astype(mx.float32) + delta_ref).astype(mx.bfloat16)
    else:
        want = y_bf16 + delta_ref.astype(mx.bfloat16)
    # Bit-exact even with power-of-2 folded scale!
    np.testing.assert_array_equal(
        np.asarray(got.view(mx.uint16)), np.asarray(want.view(mx.uint16))
    )

    # Row-exact matches 1-row loop bit-for-bit
    exact = apply_lora(x_bf16, y_bf16, pair, exact_rows=True)
    solo = mx.concatenate(
        [
            apply_lora(x_bf16[:, r : r + 1], y_bf16[:, r : r + 1], pair)
            for r in range(rows)
        ],
        axis=1,
    )
    np.testing.assert_array_equal(
        np.asarray(exact.view(mx.uint16)), np.asarray(solo.view(mx.uint16))
    )

    # Grouped 8-group wo_a site (vectorized 3D matmul must match per-group loop bit-for-bit!)
    groups, g_in, g_out = 8, 64, 32
    xg_bf16 = mx.array(
        rng.standard_normal((1, rows, groups, g_in)).astype(np.float32)
    ).astype(mx.bfloat16)
    yg_bf16 = mx.array(
        rng.standard_normal((1, rows, groups, g_out)).astype(np.float32)
    ).astype(mx.bfloat16)
    ag_np = (0.05 * rng.standard_normal((groups, g_in, rank))).astype(np.float32)
    bg_np = (0.05 * rng.standard_normal((groups, rank, g_out))).astype(np.float32)
    g_pair = LoraPair.create(mx.array(ag_np), mx.array(bg_np), scale, rounding)

    got_g = apply_lora(xg_bf16, yg_bf16, g_pair)
    per_group = []
    for g in range(groups):
        p_g = LoraPair.create(mx.array(ag_np[g]), mx.array(bg_np[g]), scale, rounding)
        per_group.append(apply_lora(xg_bf16[:, :, g, :], yg_bf16[:, :, g, :], p_g))
    looped_g = mx.stack(per_group, axis=2)
    np.testing.assert_array_equal(
        np.asarray(got_g.view(mx.uint16)), np.asarray(looped_g.view(mx.uint16))
    )

    exact_g = apply_lora(xg_bf16, yg_bf16, g_pair, exact_rows=True)
    solo_g = mx.concatenate(
        [
            apply_lora(xg_bf16[:, r : r + 1], yg_bf16[:, r : r + 1], g_pair)
            for r in range(rows)
        ],
        axis=1,
    )
    np.testing.assert_array_equal(
        np.asarray(exact_g.view(mx.uint16)), np.asarray(solo_g.view(mx.uint16))
    )


# ── 2. Schedule, export loading (sushi + trainer) & fail-closed refusals ─────


def test_load_export_sushi_matches_trainer_bitwise_and_schedule(tmp_path):
    cfg = _loop_config()
    et, ct, dt = _make_synthetic_weights(cfg)
    sushi_dir = _write_sushi_export(
        tmp_path / "sushi", cfg, entry_tensors=et, core_tensors=ct, coda_tensors=dt
    )
    trainer_dir = _write_trainer_export(
        tmp_path / "trainer", cfg, entry_tensors=et, core_tensors=ct, coda_tensors=dt
    )

    plan_s = load_export(sushi_dir, cfg, depth=3, cd_omega=0.3, cd_ref="prev")
    plan_t = load_export(trainer_dir, cfg, depth=3, cd_omega=0.3, cd_ref="prev")
    plan_t_sub = load_export(
        trainer_dir / "loop", cfg, depth=3, cd_omega=0.3, cd_ref="prev"
    )

    assert isinstance(plan_s, LoopPlan)
    assert isinstance(plan_s.spec, LoopSpec)
    assert plan_s.spec.core == range(6, 8)
    assert plan_s.spec.passes == 3
    assert plan_s.extra_caches() == 4
    assert plan_s.cd_ref_pass() == 1
    assert plan_s.entry_for_pass(4) is plan_s.entries[-1]  # clamped to passes - 1

    # Sushi vs trainer weights are bitwise equal
    for q in range(1, 3):
        es, et_w, ets = (
            plan_s.entry_for_pass(q),
            plan_t.entry_for_pass(q),
            plan_t_sub.entry_for_pass(q),
        )
        for field in ("gs", "gm", "a", "b"):
            np.testing.assert_array_equal(
                np.asarray(getattr(es, field)), np.asarray(getattr(et_w, field))
            )
            np.testing.assert_array_equal(
                np.asarray(getattr(es, field)), np.asarray(getattr(ets, field))
            )

    for lid in (6, 7):
        sa, sb = plan_s.core[lid], plan_t.core[lid]
        assert isinstance(sa, SideAdapter)
        for site in ("q", "kv", "qb", "oa", "o", "sh1", "sh3", "sh2"):
            pa, pb = getattr(sa, site), getattr(sb, site)
            assert pa is not None and pb is not None
            np.testing.assert_array_equal(np.asarray(pa.a), np.asarray(pb.a))
            np.testing.assert_array_equal(np.asarray(pa.b), np.asarray(pb.b))

    # Visit schedule checks
    visits = plan_s.visits(cfg.n_layers)
    assert len(visits) == 10 + 4  # prelude(6) + core(2)*3 + coda(2)
    assert all(isinstance(v, Visit) for v in visits)
    # Prelude: 0..5 unadapted
    assert [(v.layer, v.q, v.cache_slot, v.adapter is None) for v in visits[:6]] == [
        (i, 0, i, True) for i in range(6)
    ]
    # Core pass 0: unadapted, stock slots 6, 7
    assert [(v.layer, v.q, v.cache_slot, v.adapter is None) for v in visits[6:8]] == [
        (6, 0, 6, True),
        (7, 0, 7, True),
    ]
    # Core pass 1: adapted, extra slots 10, 11
    assert [
        (v.layer, v.q, v.cache_slot, v.adapter is not None) for v in visits[8:10]
    ] == [
        (6, 1, 10, True),
        (7, 1, 11, True),
    ]
    # Core pass 2: adapted, extra slots 12, 13
    assert [
        (v.layer, v.q, v.cache_slot, v.adapter is not None) for v in visits[10:12]
    ] == [
        (6, 2, 12, True),
        (7, 2, 13, True),
    ]
    # Coda: adapted, stock slots 8, 9
    assert [
        (v.layer, v.q, v.cache_slot, v.adapter is not None) for v in visits[12:14]
    ] == [
        (8, 0, 8, True),
        (9, 0, 9, True),
    ]

    # Resident bytes estimate matches loaded tensor footprint
    est_sushi = loop_adapter_resident_bytes(sushi_dir)
    est_trainer = loop_adapter_resident_bytes(trainer_dir)
    assert est_sushi == plan_s.spec.resident_bytes
    assert est_trainer == plan_t.spec.resident_bytes
    assert est_sushi == est_trainer > 0


def test_load_export_drops_all_zero_b_pairs(tmp_path):
    cfg = _loop_config()
    exp = _write_sushi_export(
        tmp_path / "zero_b", cfg, zero_gates=True, zero_lora_b=True
    )
    plan = load_export(exp, cfg, depth=2)
    assert all(e.is_zero for e in plan.entries)
    assert len(plan.core) == 0
    assert len(plan.coda) == 0
    # Every visit has adapter=None so stock fused path runs!
    assert all(v.adapter is None for v in plan.visits(cfg.n_layers))


def test_load_export_refusals(tmp_path):
    cfg = _loop_config()

    # 1. Missing directory / files
    with pytest.raises(ValueError):
        load_export(tmp_path / "missing", cfg)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError):
        load_export(empty, cfg)

    # 2. Wrong loop.json format
    d = _write_sushi_export(tmp_path / "bad_fmt", cfg)
    meta = json.loads((d / "loop.json").read_text())
    meta["format"] = "wrong-format"
    (d / "loop.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="format"):
        load_export(d, cfg)

    # 3. Bad entry sha256
    d = _write_sushi_export(tmp_path / "bad_entry_sha", cfg)
    meta = json.loads((d / "loop.json").read_text())
    meta["entry_sha256"] = "0" * 64
    (d / "loop.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="sha256|checksum"):
        load_export(d, cfg)

    # 4. Bad adapter sha256
    d = _write_sushi_export(tmp_path / "bad_ad_sha", cfg)
    ac = json.loads((d / "core" / "adapter_config.json").read_text())
    ac["adapter_sha256"] = "f" * 64
    (d / "core" / "adapter_config.json").write_text(json.dumps(ac))
    with pytest.raises(ValueError, match="sha256|checksum"):
        load_export(d, cfg)

    # 5. Missing key in entry.safetensors
    et, ct, dt = _make_synthetic_weights(cfg)
    et_missing = {k: v for k, v in et.items() if k != "entry.p1.gs"}
    d = _write_sushi_export(
        tmp_path / "missing_entry_key",
        cfg,
        entry_tensors=et_missing,
        core_tensors=ct,
        coda_tensors=dt,
    )
    with pytest.raises(ValueError, match="key"):
        load_export(d, cfg)

    # 6. Extra key in entry.safetensors
    et_extra = dict(et)
    et_extra["entry.p1.extra"] = np.zeros((4, cfg.dim), dtype=np.float32)
    d = _write_sushi_export(
        tmp_path / "extra_entry_key",
        cfg,
        entry_tensors=et_extra,
        core_tensors=ct,
        coda_tensors=dt,
    )
    with pytest.raises(ValueError, match="key"):
        load_export(d, cfg)

    # 7. Non-F32 dtype in entry.safetensors
    et_f16 = dict(et)
    et_f16["entry.p1.gs"] = et["entry.p1.gs"].astype(np.float16)
    d = _write_sushi_export(
        tmp_path / "f16_entry",
        cfg,
        entry_tensors=et_f16,
        core_tensors=ct,
        coda_tensors=dt,
    )
    with pytest.raises(ValueError, match="F32|dtype"):
        load_export(d, cfg)

    # 8. Wrong shape in entry.safetensors
    et_shape = dict(et)
    et_shape["entry.p1.gs"] = np.zeros((cfg.hc_mult, cfg.dim + 1), dtype=np.float32)
    d = _write_sushi_export(
        tmp_path / "shape_entry",
        cfg,
        entry_tensors=et_shape,
        core_tensors=ct,
        coda_tensors=dt,
    )
    with pytest.raises(ValueError, match="shape"):
        load_export(d, cfg)

    # 9. Non-finite value in entry.safetensors
    et_nan = dict(et)
    bad = et["entry.p1.gm"].copy()
    bad[0, 0] = np.nan
    et_nan["entry.p1.gm"] = bad
    d = _write_sushi_export(
        tmp_path / "nan_entry",
        cfg,
        entry_tensors=et_nan,
        core_tensors=ct,
        coda_tensors=dt,
    )
    with pytest.raises(ValueError, match="finite|NaN"):
        load_export(d, cfg)

    # 10. Non-finite in LoRA-A even when LoRA-B is all zero!
    et0, ct0, dt0 = _make_synthetic_weights(cfg, zero_lora_b=True)
    bad_a = ct0["blocks.6.attn.linears.wq_a.lora_a"].copy()
    bad_a[0, 0] = np.inf
    ct0["blocks.6.attn.linears.wq_a.lora_a"] = bad_a
    d = _write_sushi_export(
        tmp_path / "nan_lora_a",
        cfg,
        entry_tensors=et0,
        core_tensors=ct0,
        coda_tensors=dt0,
    )
    with pytest.raises(ValueError, match="finite|NaN|Inf"):
        load_export(d, cfg)

    # 11. alpha / rank != lora_scale
    d = _write_sushi_export(tmp_path / "bad_scale", cfg, lora_scale=2.0)
    ac = json.loads((d / "core" / "adapter_config.json").read_text())
    ac["alpha"] = 12.0  # 12 / 4 = 3.0 != 2.0
    (d / "core" / "adapter_config.json").write_text(json.dumps(ac))
    with pytest.raises(ValueError, match="scale|alpha"):
        load_export(d, cfg)

    # 12. Core adapter names layer outside core
    d = _write_sushi_export(tmp_path / "bad_core_layer", cfg)
    ac = json.loads((d / "core" / "adapter_config.json").read_text())
    ac["adapter_layers"] = [5, 6]  # 5 < core_start=6
    (d / "core" / "adapter_config.json").write_text(json.dumps(ac))
    with pytest.raises(ValueError, match="layer"):
        load_export(d, cfg)

    # 13. Coda adapter names layer inside core
    d = _write_sushi_export(tmp_path / "bad_coda_layer", cfg)
    ac = json.loads((d / "coda" / "adapter_config.json").read_text())
    ac["adapter_layers"] = [7, 8]  # 7 < core_end=8
    (d / "coda" / "adapter_config.json").write_text(json.dumps(ac))
    with pytest.raises(ValueError, match="layer"):
        load_export(d, cfg)

    # 14. Refusal of rexp_* routed-expert targets
    d = _write_sushi_export(tmp_path / "rexp_target", cfg)
    ac = json.loads((d / "core" / "adapter_config.json").read_text())
    ac["targets"] = sorted(ac["targets"] + ["rexp_w1"])
    (d / "core" / "adapter_config.json").write_text(json.dumps(ac))
    with pytest.raises(ValueError, match="rexp|routed"):
        load_export(d, cfg)

    # 15. Refusal of non-empty expert_adapter_layers
    d = _write_sushi_export(tmp_path / "rexp_layers", cfg)
    ac = json.loads((d / "core" / "adapter_config.json").read_text())
    ac["expert_adapter_layers"] = [6]
    (d / "core" / "adapter_config.json").write_text(json.dumps(ac))
    with pytest.raises(ValueError, match="routed|expert_adapter_layers"):
        load_export(d, cfg)

    # 16. Invalid lora_round
    d = _write_sushi_export(tmp_path / "bad_round", cfg)
    meta = json.loads((d / "loop.json").read_text())
    meta["lora_round"] = "nearest"
    (d / "loop.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="round"):
        load_export(d, cfg)

    # 17. Trainer layout refuses non-stem lora_mode and experts_shared keys
    td = _write_trainer_export(
        tmp_path / "trainer_bad_mode",
        cfg,
        entry_tensors=et,
        core_tensors=ct,
        coda_tensors=dt,
    )
    lc = json.loads((td / "loop" / "loop_config.json").read_text())
    lc["spec"]["lora_mode"] = "full"
    (td / "loop" / "loop_config.json").write_text(json.dumps(lc))
    with pytest.raises(ValueError, match="stem"):
        load_export(td, cfg)

    ct_rexp = dict(ct)
    ct_rexp["blocks.6.ffn.experts_shared.w1.lora_a"] = np.zeros(
        (cfg.dim, 4), dtype=np.float32
    )
    ct_rexp["blocks.6.ffn.experts_shared.w1.lora_b"] = np.zeros(
        (4, cfg.moe_inter_dim), dtype=np.float32
    )
    td2 = _write_trainer_export(
        tmp_path / "trainer_rexp",
        cfg,
        entry_tensors=et,
        core_tensors=ct_rexp,
        coda_tensors=dt,
    )
    with pytest.raises(ValueError, match="rexp|routed|experts_shared"):
        load_export(td2, cfg)


def test_validator_refuses_all_unsupported_layouts(tmp_path):
    cfg = _loop_config(
        mtp=True,
        engram_layer_ids=(1,),
        engram_num_embeddings=(32,),
        engram_vocab_size=5,
        engram_max_ngram_size=3,
        engram_n_heads=2,
        engram_head_dim=32,
        engram_compressed_vocab_size=64,
    )
    exp = _write_sushi_export(tmp_path / "ok", cfg)
    plan = load_export(exp, cfg, depth=2)
    stage_full = [(i, SimpleNamespace(_tensor_group=None)) for i in range(cfg.n_layers)]
    # Valid configuration passes cleanly
    validate(cfg, plan.spec, stage_full, depth=2, cd_omega=0.3, cd_ref="prev")

    # 1. Non-ratio-1 core layer
    bad_ratio = replace(
        cfg,
        compress_ratios=(0, 2, 2, 2, 2, 2, 2, 2, 1, 1, 0, 0, 0),
        kv_source_layers=(1, 8),
        index_source_layers=(1, 8),
    )
    with pytest.raises(ValueError, match="ratio"):
        validate(bad_ratio, plan.spec, stage_full, depth=2)

    # 2. KV-source layer inside core
    bad_kv = replace(cfg, kv_source_layers=(1, 5, 6), index_source_layers=(1, 5, 6, 8))
    with pytest.raises(ValueError, match="KV|source"):
        validate(bad_kv, plan.spec, stage_full, depth=2)

    # 3. core_start <= n_layers // 2 (CED midpoint)
    spec_mid = replace(plan.spec, core=range(5, 8))
    with pytest.raises(ValueError, match="midpoint|CED|core_start"):
        validate(cfg, spec_mid, stage_full, depth=2)

    # 4. candidate_source_layer >= core_start
    bad_cand = replace(cfg, candidate_source_layer=6)
    with pytest.raises(ValueError, match="candidate"):
        validate(bad_cand, plan.spec, stage_full, depth=2)

    # 5. Engram inside core
    bad_engram = replace(cfg, engram_layer_ids=(6,))
    with pytest.raises(ValueError, match="Engram|engram"):
        validate(bad_engram, plan.spec, stage_full, depth=2)

    # 6. DSpark tap inside core
    bad_dspark = replace(cfg, dspark_target_layer_ids=(7, 9))
    with pytest.raises(ValueError, match="DSpark|dspark|tap"):
        validate(bad_dspark, plan.spec, stage_full, depth=2)

    # 7. Core split across pipeline stages
    stage_split = [(i, SimpleNamespace(_tensor_group=None)) for i in range(0, 7)]
    with pytest.raises(ValueError, match="pipeline|stage"):
        validate(cfg, plan.spec, stage_split, depth=2)

    # 8. Tensor-parallel ranks (both via Block._tensor_group and explicit flag)
    stage_tp = [
        (i, SimpleNamespace(_tensor_group=object())) for i in range(cfg.n_layers)
    ]
    with pytest.raises(ValueError, match="tensor"):
        validate(cfg, plan.spec, stage_tp, depth=2)
    with pytest.raises(ValueError, match="tensor"):
        validate(cfg, plan.spec, stage_full, depth=2, tensor_parallel=True)

    # 9. Control export with T > 1
    spec_ctrl = replace(plan.spec, control=True)
    with pytest.raises(ValueError, match="control"):
        validate(cfg, spec_ctrl, stage_full, depth=2)
    validate(cfg, spec_ctrl, stage_full, depth=1)  # T=1 allowed!

    # 10. LoopCD with T < 2
    with pytest.raises(ValueError, match="LoopCD|depth"):
        validate(cfg, plan.spec, stage_full, depth=1, cd_omega=0.3)

    # 11. Out-of-range depth / cd_omega / cd_ref
    with pytest.raises(ValueError):
        validate(cfg, plan.spec, stage_full, depth=0)
    with pytest.raises(ValueError):
        validate(cfg, plan.spec, stage_full, depth=9)
    with pytest.raises(ValueError):
        validate(cfg, plan.spec, stage_full, depth=2, cd_omega=-0.1)
    with pytest.raises(ValueError):
        validate(cfg, plan.spec, stage_full, depth=2, cd_omega=4.5)
    with pytest.raises(ValueError):
        validate(cfg, plan.spec, stage_full, depth=2, cd_omega=0.3, cd_ref="last")


# ── 3. Gate 0: Zero Identity (bit-for-bit across prefill, CED, decode, MTP) ──


@pytest.mark.parametrize("depth", [2, 3])
def test_gate0_zero_identity_bitwise_prefill_ced_decode_mtp(tmp_path, depth):
    cfg = _loop_config(mtp=True, ced=True)
    zero_exp = _write_sushi_export(
        tmp_path / f"zero_t{depth}", cfg, zero_gates=True, zero_lora_b=True
    )

    m_stock = LanguageModel(cfg)
    load_reference_weights(m_stock, seed=777)
    m_stock.configure_mtp(True, 3)

    m_loop = LanguageModel(cfg)
    load_reference_weights(m_loop, seed=777)
    m_loop.configure_mtp(True, 3)
    plan = load_export(zero_exp, cfg, depth=depth)
    m_loop.attach_loop(plan)

    # Extra caches appended
    c_stock = m_stock.make_cache()
    c_loop = m_loop.make_cache()
    assert len(c_loop) == len(c_stock) + (depth - 1) * 2

    # 1. Full prefill
    prompt = mx.array([[5, 9, 3, 12, 20, 7, 15, 2]])
    out_s = m_stock(prompt, cache=c_stock)
    out_l = m_loop(prompt, cache=c_loop)
    np.testing.assert_array_equal(np.asarray(out_l), np.asarray(out_s))

    # 2. Decode steps
    for tok in (18, 22, 11):
        step = mx.array([[tok]])
        np.testing.assert_array_equal(
            np.asarray(m_loop(step, cache=c_loop)),
            np.asarray(m_stock(step, cache=c_stock)),
        )

    # 3. MTP verify + partial rollback + next decode
    verify_block = mx.array([[25, 26, 27, 28]])
    ls, hs = m_stock(verify_block, cache=c_stock, return_hidden=True, n_confirmed=1)
    ll, hl = m_loop(verify_block, cache=c_loop, return_hidden=True, n_confirmed=1)
    np.testing.assert_array_equal(np.asarray(ll), np.asarray(ls))
    np.testing.assert_array_equal(np.asarray(hl), np.asarray(hs))
    assert m_stock.mtp_partial_rollback(c_stock, 1, 3)
    assert m_loop.mtp_partial_rollback(c_loop, 1, 3)
    after = mx.array([[31]])
    np.testing.assert_array_equal(
        np.asarray(m_loop(after, cache=c_loop)),
        np.asarray(m_stock(after, cache=c_stock)),
    )

    # 4. CED prefill (skipped decoder tail -> short replay -> decode)
    cs_ced, cl_ced = m_stock.make_cache(), m_loop.make_cache()
    c1 = mx.array([[4, 6, 8, 10, 12, 14, 16]])
    c2 = mx.array([[18, 20]])
    m_stock._omlx_prefill(c1, cache=cs_ced, next_prefill_tokens=7)
    m_loop._omlx_prefill(c1, cache=cl_ced, next_prefill_tokens=7)
    assert cs_ced[5].has_pending() and cl_ced[5].has_pending()
    np.testing.assert_array_equal(
        np.asarray(m_loop._omlx_prefill(c2, cache=cl_ced)),
        np.asarray(m_stock._omlx_prefill(c2, cache=cs_ced)),
    )
    assert not cs_ced[5].has_pending() and not cl_ced[5].has_pending()
    np.testing.assert_array_equal(
        np.asarray(m_loop(mx.array([[33]]), cache=cl_ced)),
        np.asarray(m_stock(mx.array([[33]]), cache=cs_ced)),
    )


@pytest.mark.skipif(
    mx.default_device() != mx.gpu, reason="fused decode kernels are Metal-only"
)
def test_gate0_zero_identity_bitwise_with_quantized_fused_decode(tmp_path):
    """Gate 0 stays on stock decode_fused.decode_block and matches T=1 bit-for-bit."""
    cfg = _loop_config(quantized_shapes=True)
    zero_exp = _write_sushi_export(
        tmp_path / "zero_q", cfg, zero_gates=True, zero_lora_b=True
    )
    m_stock = _build_quantized_loop_model(cfg)
    assert all(decode_fused.supported(layer, cfg) for layer in m_stock.layers)

    m_loop = _build_quantized_loop_model(cfg)
    m_loop.attach_loop(load_export(zero_exp, cfg, depth=2))

    cs, cl = m_stock.make_cache(), m_loop.make_cache()
    prompt = mx.array([[3, 7, 11, 15, 19, 23]])
    np.testing.assert_array_equal(
        np.asarray(m_loop(prompt, cache=cl).view(mx.uint16)),
        np.asarray(m_stock(prompt, cache=cs).view(mx.uint16)),
    )
    for tok in (27, 31, 35):
        ids = mx.array([[tok]])
        np.testing.assert_array_equal(
            np.asarray(m_loop(ids, cache=cl).view(mx.uint16)),
            np.asarray(m_stock(ids, cache=cs).view(mx.uint16)),
        )


def test_t1_non_control_matches_stock_and_control_activates_adapters(tmp_path):
    cfg = _loop_config()
    exp_normal = _write_sushi_export(tmp_path / "normal", cfg, control=False)
    exp_ctrl = _write_sushi_export(tmp_path / "ctrl", cfg, control=True)

    m_stock = LanguageModel(cfg)
    load_reference_weights(m_stock, seed=555)
    m_t1 = LanguageModel(cfg)
    load_reference_weights(m_t1, seed=555)
    m_t1.attach_loop(load_export(exp_normal, cfg, depth=1))
    m_ctrl = LanguageModel(cfg)
    load_reference_weights(m_ctrl, seed=555)
    m_ctrl.attach_loop(load_export(exp_ctrl, cfg, depth=1))

    ids = mx.array([[4, 9, 14, 19]])
    out_stock = np.asarray(m_stock(ids, cache=m_stock.make_cache()))
    out_t1 = np.asarray(m_t1(ids, cache=m_t1.make_cache()))
    out_ctrl = np.asarray(m_ctrl(ids, cache=m_ctrl.make_cache()))
    np.testing.assert_array_equal(out_t1, out_stock)
    assert np.max(np.abs(out_ctrl - out_stock)) > 1e-3


# ── 4. Ring isolation, shared-ring mutant proof, and per-site LoRA checks ────


@pytest.mark.parametrize(
    "depth,cd_omega,cd_ref",
    [
        (2, 0.0, "prev"),
        (3, 0.0, "prev"),
        (2, 0.3, "prev"),
        (3, 0.3, "prev"),
        (3, 0.3, "first"),
    ],
)
def test_ring_isolation_wide_prefill_matches_chunked_and_shared_ring_mutant_fails(
    tmp_path, depth, cd_omega, cd_ref
):
    cfg = _loop_config()
    exp = _write_sushi_export(tmp_path / f"open_t{depth}_{cd_omega}_{cd_ref}", cfg)
    model = LanguageModel(cfg)
    load_reference_weights(model, seed=888)
    plan = load_export(exp, cfg, depth=depth, cd_omega=cd_omega, cd_ref=cd_ref)
    model.attach_loop(plan)

    seq = mx.array([[3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47]])
    # Arm A: single wide 12-token prefill
    c_wide = model.make_cache()
    wide_logits = np.asarray(model(seq, cache=c_wide))

    # Arm B: 6-token prefill + 5-row step + 1-row step
    c_step = model.make_cache()
    p1 = np.asarray(model(seq[:, :6], cache=c_step))
    p2 = np.asarray(model(seq[:, 6:11], cache=c_step))
    p3 = np.asarray(model(seq[:, 11:12], cache=c_step))
    step_logits = np.concatenate([p1, p2, p3], axis=1)

    np.testing.assert_allclose(wide_logits, step_logits, atol=5e-4, rtol=1e-3)
    # Next token from both caches matches closely
    nxt = mx.array([[51]])
    np.testing.assert_allclose(
        np.asarray(model(nxt, cache=c_wide)),
        np.asarray(model(nxt, cache=c_step)),
        atol=5e-4,
        rtol=1e-3,
    )

    # Shared-ring mutant proof: if pass q >= 1 shares pass 0's cache_slot, wide vs stepped MUST diverge!
    if cd_omega == 0.0 and depth == 2:
        bad_visits = tuple(
            Visit(v.layer, v.q, v.layer, v.adapter) for v in plan.visits(cfg.n_layers)
        )
        m_mut = LanguageModel(cfg)
        load_reference_weights(m_mut, seed=888)
        m_mut.attach_loop(plan)
        m_mut._loop_visits = bad_visits
        cm_wide = m_mut.make_cache()
        mw = np.asarray(m_mut(seq, cache=cm_wide))
        cm_step = m_mut.make_cache()
        ms = np.concatenate(
            [
                np.asarray(m_mut(seq[:, :6], cache=cm_step)),
                np.asarray(m_mut(seq[:, 6:11], cache=cm_step)),
                np.asarray(m_mut(seq[:, 11:12], cache=cm_step)),
            ],
            axis=1,
        )
        # Sharing pass 0 and pass 1 rings corrupts stepped decode relative to wide prefill!
        max_err = float(np.max(np.abs(mw - ms)))
        assert max_err > 1e-2, f"shared-ring mutant unexpectedly close: {max_err}"


@pytest.mark.parametrize(
    "single_target",
    ["wq_a", "wkv", "wq_b", "wo_a", "wo_b", "shexp_w1", "shexp_w3", "shexp_w2"],
)
def test_every_individual_lora_site_changes_output_on_quantized_model(
    tmp_path, single_target
):
    """Verify all 8 LoRA sites fire cleanly on quantized projections (without LoRALinear wrappers)."""
    cfg = _loop_config(quantized_shapes=False)
    et, ct_zero, dt_zero = _make_synthetic_weights(
        cfg, zero_gates=True, zero_lora_b=True
    )
    _, ct_open, _ = _make_synthetic_weights(
        cfg, zero_gates=True, zero_lora_b=False, seed=99
    )
    # Turn on ONLY `single_target` on layer 6
    ct_one = dict(ct_zero)
    for k, v in ct_open.items():
        if not k.startswith("blocks.6."):
            continue
        if (
            (single_target == "wo_a" and ".wo_a.g" in k)
            or (
                single_target.startswith("shexp_")
                and f".shared_experts.{single_target[6:]}." in k
            )
            or f".linears.{single_target}." in k
        ):
            ct_one[k] = v
    exp_zero = _write_sushi_export(
        tmp_path / "z",
        cfg,
        entry_tensors=et,
        core_tensors=ct_zero,
        coda_tensors=dt_zero,
    )
    exp_one = _write_sushi_export(
        tmp_path / f"one_{single_target}",
        cfg,
        entry_tensors=et,
        core_tensors=ct_one,
        coda_tensors=dt_zero,
    )

    m0 = LanguageModel(cfg)
    load_reference_weights(m0, seed=42)
    m0.attach_loop(load_export(exp_zero, cfg, depth=2))

    m1 = LanguageModel(cfg)
    load_reference_weights(m1, seed=42)
    m1.attach_loop(load_export(exp_one, cfg, depth=2))

    ids = mx.array([[5, 10, 15, 20]])
    y0 = np.asarray(m0(ids, cache=m0.make_cache()))
    y1 = np.asarray(m1(ids, cache=m1.make_cache()))
    assert float(np.max(np.abs(y1 - y0))) > 1e-4, f"site {single_target} had no effect"


# ── 5. MTP / DSpark verify & randomized partial rollback ─────────────────────


@pytest.mark.parametrize("depth", [2, 3])
def test_mtp_verify_and_randomized_partial_rollback_with_loop(
    tmp_path, depth, monkeypatch
):
    # Arm A: active CSA2 sparse indexing + candidate pruning; verify rollback matches
    # same-prefix replay BIT-FOR-BIT across every slot (including all extra pass rings)
    # without invoking target backbone `_forward`.
    cfg_sparse = _loop_config(mtp=True)
    exp = _write_sushi_export(tmp_path / f"mtp_t{depth}", cfg_sparse)
    m_sparse = LanguageModel(cfg_sparse)
    load_reference_weights(m_sparse, seed=606)
    m_sparse.configure_mtp(True, 3)
    m_sparse.attach_loop(
        load_export(exp, cfg_sparse, depth=depth, cd_omega=0.3, cd_ref="prev")
    )

    c_verify = m_sparse.make_cache()
    c_replay = m_sparse.make_cache()
    prompt = mx.array([[4, 8, 12, 16, 20]])
    m_sparse(prompt, cache=c_verify)
    m_sparse(prompt, cache=c_replay)

    def _fail_forward(*args, **kwargs):
        raise AssertionError("mtp_partial_rollback must not execute _forward")

    rng = np.random.default_rng(1234)
    token_cursor = 21
    for _ in range(5):
        accepted = int(rng.integers(0, 4))  # 0, 1, 2, or 3 drafts accepted
        block = mx.array([[token_cursor + i for i in range(4)]])
        m_sparse(block, cache=c_verify, return_hidden=True, n_confirmed=1)
        with monkeypatch.context() as patch:
            patch.setattr(m_sparse, "_forward", _fail_forward)
            assert m_sparse.mtp_partial_rollback(c_verify, accepted, 3)
        assert c_verify[0]._mtp_draft_stash is None
        m_sparse(
            block[:, : accepted + 1],
            cache=c_replay,
            return_hidden=True,
            _loop_exact_rows=True,
        )
        token_cursor += accepted + 1

        assert len(c_verify) == len(c_replay) == cfg_sparse.n_layers + (depth - 1) * 2
        for slot_idx, (actual, wanted) in enumerate(zip(c_verify, c_replay)):
            assert actual.size() == wanted.size()
            for sub, (a, b) in enumerate(zip(actual.cache, wanted.cache)):
                if a is None or b is None:
                    assert a is None and b is None
                else:
                    np.testing.assert_array_equal(
                        np.asarray(a),
                        np.asarray(b),
                        err_msg=f"rollback mismatch vs prefix replay at slot {slot_idx}[{sub}]",
                    )

    nxt = mx.array([[55]])
    np.testing.assert_array_equal(
        np.asarray(m_sparse(nxt, cache=c_verify)),
        np.asarray(m_sparse(nxt, cache=c_replay)),
    )

    # Arm B: full 1-row-step decode equivalence across 5 randomized accept/reject rounds
    # (with index_topk wide enough to avoid stock CSA2 sparse chunk-boundary ties).
    cfg_1row = _loop_config(mtp=True, index_topk=32, candidate_topk_blocks=16)
    m_1row = LanguageModel(cfg_1row)
    load_reference_weights(m_1row, seed=606)
    m_1row.configure_mtp(True, 3)
    m_1row.attach_loop(
        load_export(exp, cfg_1row, depth=depth, cd_omega=0.3, cd_ref="prev")
    )

    cv = m_1row.make_cache()
    cr = m_1row.make_cache()
    m_1row(prompt, cache=cv)
    m_1row(prompt, cache=cr)

    rng = np.random.default_rng(5678)
    token_cursor = 21
    for _ in range(5):
        accepted = int(rng.integers(0, 4))
        block = mx.array([[token_cursor + i for i in range(4)]])
        m_1row(block, cache=cv, return_hidden=True, n_confirmed=1)
        assert m_1row.mtp_partial_rollback(cv, accepted, 3)
        for step in range(accepted + 1):
            m_1row(block[:, step : step + 1], cache=cr)
        token_cursor += accepted + 1

        assert len(cv) == len(cr) == cfg_1row.n_layers + (depth - 1) * 2
        for slot_idx, (actual, wanted) in enumerate(zip(cv, cr)):
            assert actual.size() == wanted.size()
            if actual[1] is not None and wanted[1] is not None:
                np.testing.assert_array_equal(
                    np.asarray(actual[1]),
                    np.asarray(wanted[1]),
                    err_msg=f"1-row step mismatch at cache slot {slot_idx}",
                )

    np.testing.assert_array_equal(
        np.asarray(m_1row(nxt, cache=cv)),
        np.asarray(m_1row(nxt, cache=cr)),
    )


def test_a8_prefill_hooks_apply_lora_on_unquantized_inputs(tmp_path, monkeypatch):
    """Verify dense_a8 / dense_a8_pair early returns still receive LoRA deltas on unquantized inputs."""
    import omlx.patches.deepseek_v41.language as lang_mod

    cfg = _loop_config(a8_prefill=True, a8_prefill_min_tokens=4)
    exp = _write_sushi_export(tmp_path / "a8_lora", cfg, seed=17)

    m_base = LanguageModel(cfg)
    load_reference_weights(m_base, seed=71)
    m_base.attach_loop(load_export(exp, cfg, depth=2))

    # Spy on dense_a8_pair and shared_expert_a8: when dense_a8_pair returns linear
    # outputs directly, Attention and Expert MUST still apply LoRA on unquantized x!
    pair_calls = []
    shared_a8_calls = []

    def fake_dense_a8_pair(first, second, x):
        pair_calls.append(x.shape)
        return first(x), second(x)

    def fake_shared_expert_a8(expert, x):
        shared_a8_calls.append(x.shape)
        return None

    m_a8 = LanguageModel(cfg)
    load_reference_weights(m_a8, seed=71)
    m_a8.attach_loop(load_export(exp, cfg, depth=2))

    ids = mx.array([[2 + (i % 40) for i in range(32)]])
    ref = np.asarray(m_base(ids, cache=m_base.make_cache()))
    with monkeypatch.context() as patch:
        patch.setattr(lang_mod, "dense_a8_pair", fake_dense_a8_pair)
        patch.setattr(lang_mod, "shared_expert_a8", fake_shared_expert_a8)
        got = np.asarray(m_a8(ids, cache=m_a8.make_cache()))

    # Both Attention._input_projections and Expert.__call__ (shared_experts with adapter)
    # invoked dense_a8_pair, and outputs match the non-A8 path bit-for-bit!
    assert len(pair_calls) > 0
    np.testing.assert_array_equal(got, ref)
    # Also prove that removing LoRA changes the output (so LoRA actually fired after dense_a8_pair)
    m_nolora = LanguageModel(cfg)
    load_reference_weights(m_nolora, seed=71)
    et, ct0, dt0 = _make_synthetic_weights(
        cfg, zero_gates=False, zero_lora_b=True, seed=17
    )
    exp_nolora = _write_sushi_export(
        tmp_path / "a8_nolora",
        cfg,
        entry_tensors=et,
        core_tensors=ct0,
        coda_tensors=dt0,
    )
    m_nolora.attach_loop(load_export(exp_nolora, cfg, depth=2))
    with monkeypatch.context() as patch:
        patch.setattr(lang_mod, "dense_a8_pair", fake_dense_a8_pair)
        out_nolora = np.asarray(m_nolora(ids, cache=m_nolora.make_cache()))
    assert float(np.max(np.abs(got - out_nolora))) > 1e-3


# ── 6. LoopCD thinking vs non-thinking, prefix cache namespace & bypass ──────


def test_loopcd_thinking_vs_non_thinking_and_mixed_batch(tmp_path):
    cfg = _loop_config()
    exp = _write_sushi_export(tmp_path / "cd", cfg)
    m_plain = LanguageModel(cfg)
    load_reference_weights(m_plain, seed=321)
    m_plain.attach_loop(load_export(exp, cfg, depth=2, cd_omega=0.0))

    m_cd = LanguageModel(cfg)
    load_reference_weights(m_cd, seed=321)
    m_cd.attach_loop(load_export(exp, cfg, depth=2, cd_omega=0.3, cd_ref="prev"))

    ids = mx.array([[4, 9, 14, 19]])
    plain_out = np.asarray(m_plain(ids, cache=m_plain.make_cache()))
    think_out = np.asarray(m_cd(ids, cache=m_cd.make_cache(), loop_thinking=True))
    direct_out = np.asarray(m_cd(ids, cache=m_cd.make_cache(), loop_thinking=False))

    # Non-thinking row matches plain loop bit-for-bit; thinking row diverges!
    np.testing.assert_array_equal(direct_out, plain_out)
    assert float(np.max(np.abs(think_out - plain_out))) > 1e-3

    # Mixed batch (B=2) via per-row cache._loop_thinking matches each solo row bit-for-bit!
    c_think = m_cd.make_cache()
    c_direct = m_cd.make_cache()
    c_direct[0]._loop_thinking = False
    from omlx.patches.deepseek_v41.cache import DeepseekV41Cache

    merged = [DeepseekV41Cache.merge([a, b]) for a, b in zip(c_think, c_direct)]
    batch_ids = mx.concatenate([ids, ids], axis=0)
    batch_out = np.asarray(m_cd(batch_ids, cache=merged))
    np.testing.assert_array_equal(batch_out[0:1], think_out)
    np.testing.assert_array_equal(batch_out[1:2], direct_out)


def test_prefix_cache_revision_namespace_and_non_thinking_bypass(tmp_path):
    cfg = _loop_config(ced=False)
    exp1 = _write_sushi_export(tmp_path / "e1", cfg, seed=1)
    exp2 = _write_sushi_export(tmp_path / "e2", cfg, seed=2)

    def rev(exp_dir, **kw):
        m = Model(cfg)
        m.language_model.attach_loop(load_export(exp_dir, cfg, **kw))
        return numerics_revision_for_model(VLMModelAdapter(m))

    r_stock = numerics_revision_for_model(VLMModelAdapter(Model(cfg)))
    r_t2 = rev(exp1, depth=2, cd_omega=0.0)
    r_t3 = rev(exp1, depth=3, cd_omega=0.0)
    r_cd_prev = rev(exp1, depth=3, cd_omega=0.3, cd_ref="prev")
    r_cd_first = rev(exp1, depth=3, cd_omega=0.3, cd_ref="first")
    r_cd_05 = rev(exp1, depth=3, cd_omega=0.5, cd_ref="prev")
    r_other_exp = rev(exp2, depth=2, cd_omega=0.0)

    assert r_stock is None
    all_revs = {r_t2, r_t3, r_cd_prev, r_cd_first, r_cd_05, r_other_exp}
    assert len(all_revs) == 6
    assert r_t2.startswith("loop-") and "-T2" in r_t2 and "-cd" not in r_t2
    assert "-T3-cd" in r_cd_prev and r_cd_prev.endswith("prev")
    assert "-T3-cd" in r_cd_first and r_cd_first.endswith("first")

    # SSD cache isolates blocks by numerics revision
    data = [(mx.zeros((1, 2, 32, 8)), mx.zeros((1, 2, 32, 8)))]
    mgr1 = PagedSSDCacheManager(
        cache_dir=tmp_path / "ssd",
        max_size_bytes=1 << 30,
        expected_model_name="v41",
        expected_num_layers=1,
        expected_block_size=32,
    )
    mgr1.set_expected_layer_signature(["KVCache"], numerics=r_t2)
    mgr1.invalidate_stale_layer_signature()
    assert mgr1.save_block(
        b"\x11" * 32, data, 32, model_name="v41", layer_cache_types=["KVCache"]
    )
    mgr1.close()

    mgr2 = PagedSSDCacheManager(
        cache_dir=tmp_path / "ssd",
        max_size_bytes=1 << 30,
        expected_model_name="v41",
        expected_num_layers=1,
        expected_block_size=32,
    )
    mgr2.set_expected_layer_signature(["KVCache"], numerics=r_cd_prev)
    mgr2.invalidate_stale_layer_signature()
    assert not mgr2.has_block(b"\x11" * 32)
    mgr2.close()

    # Non-thinking LoopCD cache bypass helper
    m_cd = Model(cfg)
    m_cd.language_model.attach_loop(load_export(exp1, cfg, depth=2, cd_omega=0.3))
    adapter_cd = VLMModelAdapter(m_cd)
    assert not loopcd_bypasses_prefix_cache(adapter_cd, thinking=True)
    assert loopcd_bypasses_prefix_cache(adapter_cd, thinking=False)

    m_nocd = Model(cfg)
    m_nocd.language_model.attach_loop(load_export(exp1, cfg, depth=2, cd_omega=0.0))
    assert not loopcd_bypasses_prefix_cache(VLMModelAdapter(m_nocd), thinking=False)

    # Request field preserves loop_thinking
    req = Request(
        request_id="r1",
        prompt="hi",
        sampling_params=SamplingParams(),
        loop_thinking=False,
    )
    assert req.loop_thinking is False


# ── 7. ModelSettings conflicts, validation & profile classification ──────────


def test_model_settings_loop_validation_conflicts_and_profiles():
    for field_name in ("loop_adapter", "loop_depth", "loopcd_omega", "loopcd_ref"):
        assert field_name in MODEL_SPECIFIC_PROFILE_FIELDS
        assert field_name not in UNIVERSAL_FIELDS_SET

    # Valid settings
    s = ModelSettings(
        loop_adapter="/adapters/r5a",
        loop_depth=2,
        loopcd_omega=0.3,
        loopcd_ref="prev",
    )
    restored = ModelSettings.from_dict(s.to_dict())
    assert (
        restored.loop_adapter,
        restored.loop_depth,
        restored.loopcd_omega,
        restored.loopcd_ref,
    ) == ("/adapters/r5a", 2, 0.3, "prev")

    # Parameter range refusals
    with pytest.raises(ValueError):
        ModelSettings(loop_adapter="/a", loop_depth=0)
    with pytest.raises(ValueError):
        ModelSettings(loop_adapter="/a", loop_depth=9)
    with pytest.raises(ValueError):
        ModelSettings(loop_adapter="/a", loop_depth=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ModelSettings(loop_adapter="/a", loop_depth=2, loopcd_omega=-0.1)
    with pytest.raises(ValueError):
        ModelSettings(loop_adapter="/a", loop_depth=2, loopcd_omega=4.1)
    with pytest.raises(ValueError):
        ModelSettings(loop_adapter="/a", loop_depth=2, loopcd_ref="middle")
    with pytest.raises(ValueError):
        ModelSettings(loop_adapter="/a", loop_depth=1, loopcd_omega=0.3)
    with pytest.raises(ValueError):
        ModelSettings(loop_depth=2)
    with pytest.raises(ValueError):
        ModelSettings(loopcd_omega=0.3)

    # Conflict refusals
    for conflict_kw in (
        {"lora_adapter": "/lora"},
        {"moe_expert_offload_enabled": True},
        {"prefill_helper_node_id": "m5"},
        {"external_engine": "splash"},
        {"dflash_enabled": True},
        {"vlm_mtp_enabled": True},
        {"qwen35_ane_prefill_enabled": True},
    ):
        with pytest.raises(ValueError):
            ModelSettings(loop_adapter="/loop", **conflict_kw)
        assert (
            loop_adapter_conflict({"loop_adapter": "/loop", **conflict_kw}) is not None
        )

    resolved, dropped = resolve_loop_conflicts(
        {
            "loop_adapter": "/loop",
            "moe_expert_offload_enabled": True,
            "prefill_helper_node_id": "m5",
            "max_tokens": 16,
        }
    )
    assert dropped == ["moe_expert_offload_enabled", "prefill_helper_node_id"]
    ms = ModelSettings.from_dict(resolved)
    assert ms.loop_adapter == "/loop"
    assert ms.moe_expert_offload_enabled is False
    assert ms.prefill_helper_node_id is None


# ── 8. Real extracted adapter verification (r5a-000300 & r4bp-000200) ────────


@pytest.mark.parametrize("adapter_name", ["r5a-000300", "r4bp-000200"])
def test_real_extracted_adapters_load_validate_and_entry_parity(adapter_name):
    adapters_root = _find_real_adapters_dir()
    if (
        adapters_root is None
        or not (adapters_root / adapter_name / "loop.json").is_file()
    ):
        pytest.skip(f"real adapter {adapter_name} not present on this host")

    cfg = _full_v41_config()
    plan = load_export(
        adapters_root / adapter_name, cfg, depth=2, cd_omega=0.3, cd_ref="prev"
    )
    stage = [(i, SimpleNamespace(_tensor_group=None)) for i in range(cfg.n_layers)]
    validate(
        cfg,
        plan.spec,
        stage,
        depth=plan.depth,
        cd_omega=plan.cd_omega,
        cd_ref=plan.cd_ref,
    )

    assert plan.spec.core == range(24, 36)
    assert plan.spec.passes == 3
    assert plan.spec.entry_rank == 128
    assert plan.spec.hidden == 5120
    assert plan.spec.hc_mult == 4
    assert plan.spec.lora_rank == 16
    assert plan.spec.lora_scale == 2.0
    assert plan.spec.lora_round == "trainer"
    assert plan.spec.control is False
    assert sorted(plan.core.keys()) == list(range(24, 36))
    assert sorted(plan.coda.keys()) == [36, 37, 38, 39]
    assert plan.extra_caches() == 12
    assert plan.core[24].oa is not None
    assert plan.core[24].oa.a.shape == (8, 4096, 16)
    assert plan.core[24].oa.b.shape == (8, 16, 1024)
    assert plan.core[24].qb is not None and plan.core[24].qb.b.shape == (16, 32768)
    assert plan.core[24].sh1 is not None and plan.core[24].sh1.b.shape == (16, 2304)

    # Verify real pass-1 entry_apply matches independent FP64 NumPy reference!
    rng = np.random.default_rng(2026)
    anchor_np = rng.standard_normal((1, 3, 4, 5120)).astype(np.float32)
    prev_np = rng.standard_normal((1, 3, 4, 5120)).astype(np.float32)
    ew = plan.entry_for_pass(1)
    assert not ew.is_zero
    got = entry_apply(mx.array(anchor_np), mx.array(prev_np), ew)
    ref = _np_entry_ref(
        anchor_np,
        prev_np,
        np.asarray(ew.gs),
        np.asarray(ew.gm),
        np.asarray(ew.a),
        np.asarray(ew.b),
    )
    np.testing.assert_allclose(np.asarray(got), ref, atol=2e-5, rtol=1e-4)


def test_compiled_entry_and_loop_cd_bitwise_identical_to_uncompiled():
    """Verify @mx.compile on entry_apply and loop_cd introduces zero rounding drift."""
    rng = np.random.default_rng(404)
    anchor = mx.array(rng.standard_normal((1, 7, 4, 256)).astype(np.float32)).astype(
        mx.bfloat16
    )
    prev = mx.array(rng.standard_normal((1, 7, 4, 256)).astype(np.float32)).astype(
        mx.bfloat16
    )
    gs = mx.array((0.12 * rng.standard_normal((4, 256))).astype(np.float32))
    gm = mx.array((0.12 * rng.standard_normal((4, 256))).astype(np.float32))
    a = mx.array((0.03 * rng.standard_normal((512, 32))).astype(np.float32))
    b = mx.array((0.03 * rng.standard_normal((32, 256))).astype(np.float32))
    ew = EntryWeights.create(gs, gm, a, b)

    # Uncompiled FP32 MLX reference
    af, sf = anchor.astype(mx.float32), prev.astype(mx.float32)
    rms_af = mx.sqrt(mx.mean(af * af, axis=-1, keepdims=True) + ENTRY_EPS)
    rms_sf = mx.sqrt(mx.mean(sf * sf, axis=-1, keepdims=True) + ENTRY_EPS)
    ns, na = sf / rms_sf, af / rms_af
    rms_ns = mx.sqrt(mx.mean(ns * ns, axis=-1, keepdims=True) + ENTRY_EPS)
    s_hat = ns * (rms_af / rms_ns)
    delta = (mx.concatenate([ns, na], axis=-1) @ a) @ b
    ref_entry = (af + mx.tanh(gs) * (s_hat - af) + gm * delta).astype(mx.bfloat16)
    got_entry = entry_apply(anchor, prev, ew)
    np.testing.assert_array_equal(
        np.asarray(got_entry.view(mx.uint16)), np.asarray(ref_entry.view(mx.uint16))
    )

    omega = 0.3
    pushed = af + mx.array(omega, mx.float32) * (af - sf)
    rms_p = mx.sqrt(mx.mean(pushed * pushed, axis=-1, keepdims=True) + ENTRY_EPS)
    ref_cd = (pushed * (rms_af / rms_p)).astype(mx.bfloat16)
    got_cd = loop_cd(anchor, prev, omega)
    np.testing.assert_array_equal(
        np.asarray(got_cd.view(mx.uint16)), np.asarray(ref_cd.view(mx.uint16))
    )


def test_scheduler_loopcd_bypasses_prefix_cache_for_non_thinking_only(tmp_path):
    """Non-thinking requests under armed LoopCD skip both restore and store; thinking uses cache."""
    from unittest.mock import MagicMock

    from omlx.scheduler import Scheduler

    cfg = _loop_config()
    exp = _write_sushi_export(tmp_path / "sched_cd", cfg)
    model = Model(cfg)
    model.language_model.attach_loop(load_export(exp, cfg, depth=2, cd_omega=0.3))
    adapter = VLMModelAdapter(model)

    sched = Scheduler.__new__(Scheduler)
    sched.model = adapter
    sched.config = SimpleNamespace(paged_cache_block_size=32)
    sched._prefix_cache_prepared = set()
    sched.block_aware_cache = MagicMock()
    sched.block_aware_cache.fetch_cache.return_value = (None, [])
    sched.paged_cache_manager = None
    sched._model_has_unreconstructible_cache = lambda: False
    sched._log_prefix_divergence = lambda _req: None
    sched._specprefill_draft_model = None

    req_direct = Request(
        request_id="direct",
        prompt="hi",
        sampling_params=SamplingParams(),
        loop_thinking=False,
    )
    req_direct.prompt_token_ids = [1, 2, 3, 4]
    sched._prepare_prefix_cache_for_request(req_direct)
    assert req_direct.skip_cache_store is True
    assert req_direct.remaining_tokens == [1, 2, 3, 4]
    sched.block_aware_cache.fetch_cache.assert_not_called()

    req_think = Request(
        request_id="think",
        prompt="hi",
        sampling_params=SamplingParams(),
        loop_thinking=True,
    )
    req_think.prompt_token_ids = [1, 2, 3, 4]
    sched._prepare_prefix_cache_for_request(req_think)
    assert req_think.skip_cache_store is False
    sched.block_aware_cache.fetch_cache.assert_called_once()

    # Tagging cache marks non-thinking row
    cache = adapter.make_cache()
    sched._tag_loop_thinking_cache(cache, req_direct)
    assert cache[0]._loop_thinking is False


def test_loop_ops_thread_safe_concurrent_execution(tmp_path):
    """Concurrent threads sharing one immutable LoopPlan produce bitwise-identical outputs."""
    from concurrent.futures import ThreadPoolExecutor

    cfg = _loop_config()
    exp = _write_sushi_export(tmp_path / "thr", cfg)
    plan = load_export(exp, cfg, depth=3, cd_omega=0.3)
    ew = plan.entry_for_pass(1)
    pair = plan.core[6].q
    assert pair is not None

    rng = np.random.default_rng(707)
    anchor_np = rng.standard_normal((1, 4, 4, cfg.dim)).astype(np.float32)
    prev_np = rng.standard_normal((1, 4, 4, cfg.dim)).astype(np.float32)
    x_np = rng.standard_normal((1, 4, cfg.dim)).astype(np.float32)
    y_np = rng.standard_normal((1, 4, cfg.q_lora_rank)).astype(np.float32)

    def worker(_idx: int):
        a_m = mx.array(anchor_np).astype(mx.bfloat16)
        p_m = mx.array(prev_np).astype(mx.bfloat16)
        x_m = mx.array(x_np).astype(mx.bfloat16)
        y_m = mx.array(y_np).astype(mx.bfloat16)
        e = entry_apply(a_m, p_m, ew)
        c = loop_cd(e, p_m, 0.3)
        l_out = apply_lora(x_m, y_m, pair)
        mx.eval(e, c, l_out)
        return (
            np.asarray(e.view(mx.uint16)),
            np.asarray(c.view(mx.uint16)),
            np.asarray(l_out.view(mx.uint16)),
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(worker, range(8)))
    for res in results[1:]:
        for a_arr, b_arr in zip(res, results[0]):
            np.testing.assert_array_equal(a_arr, b_arr)


def test_quantized_sites_including_shared_experts_and_loading_refusals(tmp_path):
    """Verify quantized projections (with quantize_input=True) apply LoRA on unquantized inputs."""
    from omlx.patches.deepseek_v41 import loading

    cfg = _loop_config(quantized_shapes=True)
    exp = _write_sushi_export(tmp_path / "q_open", cfg)
    exp_zero = _write_sushi_export(
        tmp_path / "q_zero", cfg, zero_gates=True, zero_lora_b=True
    )

    m0 = _build_quantized_loop_model(cfg)
    m0.attach_loop(load_export(exp_zero, cfg, depth=2))
    m1 = _build_quantized_loop_model(cfg)
    m1.attach_loop(load_export(exp, cfg, depth=2, cd_omega=0.3))

    ids = mx.array([[4, 8, 12, 16]])
    y0 = np.asarray(m0(ids, cache=m0.make_cache()))
    y1 = np.asarray(m1(ids, cache=m1.make_cache()))
    assert np.all(np.isfinite(y1))
    assert float(np.max(np.abs(y1 - y0))) > 1e-3

    # Also test decode token on quantized adapted model (uses fused for prelude/p0, composed for p1/coda)
    c1 = m1.make_cache()
    m1(ids, cache=c1)
    dec = np.asarray(m1(mx.array([[20]]), cache=c1))
    assert np.all(np.isfinite(dec))

    # Minimal converted checkpoint dir to verify loading.load() fail-closed refusals
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    raw_cfg = {
        "model_type": "deepseek_v41",
        "hidden_size": cfg.dim,
        "moe_intermediate_size": cfg.moe_inter_dim,
        "num_hidden_layers": cfg.n_layers,
        "num_attention_heads": cfg.n_heads,
        "q_lora_rank": cfg.q_lora_rank,
        "head_dim": cfg.head_dim,
        "qk_rope_head_dim": cfg.rope_head_dim,
        "o_groups": cfg.o_groups,
        "o_lora_rank": cfg.o_lora_rank,
        "index_n_heads": cfg.index_n_heads,
        "index_head_dim": cfg.index_head_dim,
        "index_topk": cfg.index_topk,
        "n_routed_experts": cfg.n_routed_experts,
        "num_experts_per_tok": cfg.n_activated_experts,
        "sliding_window": cfg.window_size,
        "compress_ratios": list(cfg.compress_ratios),
        "kv_source_layer_ids": list(cfg.kv_source_layers),
        "index_source_layer_ids": list(cfg.index_source_layers),
        "candidate_source_layer_id": cfg.candidate_source_layer,
        "candidate_block_size": cfg.candidate_block_size,
        "candidate_topk_blocks": cfg.candidate_topk_blocks,
        "vocab_size": cfg.vocab_size,
        "omlx_deepseek_v41": {
            "version": 1,
            "quantized_modules": {},
            "engram_tables": {},
        },
    }
    (ckpt / "config.json").write_text(json.dumps(raw_cfg))
    (ckpt / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {}}))

    with pytest.raises(ValueError, match="MoE expert offload"):
        loading.load(
            ckpt,
            moe_expert_offload_resident_fraction=0.25,
            loop_adapter=str(exp),
        )
    with pytest.raises(ValueError, match="require loop_adapter"):
        loading.load(ckpt, loop_depth=2)


# ── 9. Review follow-up & mutation-killing tests ─────────────────────────────


@pytest.mark.skipif(
    mx.default_device() != mx.gpu, reason="fused decode kernels are Metal-only"
)
def test_mtp_verify_quantized_fused_with_loop(tmp_path):
    """Finding 1: quantized decode_fused model + MTP verify + active loop must not KeyError."""
    cfg = _loop_config(mtp=True, quantized_shapes=True)
    exp = _write_sushi_export(tmp_path / "q_mtp_loop", cfg)
    model = _build_quantized_loop_model(cfg, seed=777)
    assert all(decode_fused.supported(layer, cfg) for layer in model.layers)
    model.configure_mtp(True, 3)
    model.attach_loop(load_export(exp, cfg, depth=2, cd_omega=0.3, cd_ref="prev"))

    c_verify = model.make_cache()
    c_replay = model.make_cache()
    prompt = mx.array([[3, 7, 11, 15, 19]])
    model(prompt, cache=c_verify)
    model(prompt, cache=c_replay)

    block = mx.array([[21, 22, 23, 24]])
    logits, hidden = model(block, cache=c_verify, return_hidden=True, n_confirmed=1)
    mx.eval(logits, hidden)
    assert bool(mx.all(mx.isfinite(logits)).item())
    assert bool(mx.all(mx.isfinite(hidden)).item())
    assert model.mtp_partial_rollback(c_verify, 1, 3)
    model(block[:, :2], cache=c_replay, return_hidden=True)

    # Every cache slot (including all extra pass window rings!) must have exact size,
    # exact FP8 scale bytes, and close unpacked values (matching stock L=4 vs L=2 QMM).
    from omlx.patches.deepseek_v41.quantization import unpack_activation

    assert len(c_verify) == len(c_replay) == cfg.n_layers + 2
    for slot_idx, (actual, wanted) in enumerate(zip(c_verify, c_replay)):
        assert actual.size() == wanted.size() == 7
        if actual[1] is not None and wanted[1] is not None:
            aa, bb = np.asarray(actual[1]), np.asarray(wanted[1])
            nbytes = aa.shape[-1] // 33 * 32
            np.testing.assert_array_equal(
                aa[..., nbytes:],
                bb[..., nbytes:],
                err_msg=f"FP8 scale mismatch at slot {slot_idx}",
            )
            ua = np.asarray(unpack_activation(actual[1]).astype(mx.float32))
            ub = np.asarray(unpack_activation(wanted[1]).astype(mx.float32))
            assert float(np.max(np.abs(ua - ub))) <= 0.35

    nxt = mx.array([[29]])
    out_v = np.asarray(model(nxt, cache=c_verify).astype(mx.float32))
    out_r = np.asarray(model(nxt, cache=c_replay).astype(mx.float32))
    assert np.all(np.isfinite(out_v))
    assert int(np.argmax(out_v)) == int(np.argmax(out_r))
    # One FP8 code step across 12 visits + LoopCD moves BF16 logits by up to ~1e-1
    # (matching test_deepseek_v41_mtp.py's packed-KV tolerance).
    np.testing.assert_allclose(out_v, out_r, atol=1e-1, rtol=5e-2)


def test_scheduler_loopcd_requeue_skips_store_and_specprefill_bypass(
    tmp_path, mock_tokenizer
):
    """Finding 2: memory requeue & SpecPrefill must not pollute/read prefix cache under non-thinking LoopCD."""
    from unittest.mock import MagicMock, patch

    from omlx.scheduler import Scheduler, SchedulerConfig

    cfg = _loop_config()
    exp = _write_sushi_export(tmp_path / "sched_requeue", cfg)
    model = Model(cfg)
    model.language_model.attach_loop(load_export(exp, cfg, depth=2, cd_omega=0.3))
    adapter = VLMModelAdapter(model)

    sched = Scheduler.__new__(Scheduler)
    sched.model = adapter
    sched.config = SimpleNamespace(paged_cache_block_size=4)
    sched.block_aware_cache = MagicMock()
    sched._prefill_states = {}
    sched.request_id_to_uid = {"r": 1}
    sched.batch_generator = MagicMock()
    sched.batch_generator.extract_cache.return_value = {
        1: (adapter.make_cache(), [1, 2, 3, 4])
    }
    sched._prepare_live_cache_store = MagicMock(
        return_value=([1, 2, 3], adapter.make_cache(), None, None)
    )

    req = Request(
        request_id="r",
        prompt="hi",
        sampling_params=SamplingParams(),
        loop_thinking=False,
        skip_cache_store=True,
    )
    req.prompt_token_ids = [1, 2, 3, 4]
    assert sched._store_for_memory_requeue(req) == 0
    sched._prepare_live_cache_store.assert_not_called()
    sched.block_aware_cache.store_cache.assert_not_called()

    # Also test SpecPrefill exact_prefix_cache is None and prepare_prompt_cache tags _loop_thinking=False
    full_sched = Scheduler(
        model=adapter,
        tokenizer=mock_tokenizer,
        config=SchedulerConfig(paged_cache_block_size=4),
    )
    try:
        full_sched.block_aware_cache = MagicMock()
        full_sched.block_aware_cache.fetch_cache.return_value = (None, [])
        full_sched.batch_generator = MagicMock()
        full_sched.batch_generator.insert.return_value = [101]
        full_sched._ensure_batch_generator = MagicMock()
        full_sched._build_sampler_and_processors = MagicMock(return_value=(None, []))
        full_sched._build_state_machine = MagicMock(return_value=None)
        full_sched._preflight_memory_check = MagicMock(return_value=None)

        captured_sp: dict = {}

        def fake_target_prefill(*args, **kwargs):
            captured_sp["exact_prefix_cache"] = kwargs["exact_prefix_cache"]
            c = adapter.make_cache()
            if kwargs.get("prepare_prompt_cache") is not None:
                kwargs["prepare_prompt_cache"](c)
            captured_sp["prepared_cache"] = c
            return SimpleNamespace(prompt_cache=c, tokens_to_process=[9])

        sp_req = Request(
            request_id="sp-direct",
            prompt=[1, 2, 3, 4, 5, 6, 7, 8, 9],
            sampling_params=SamplingParams(max_tokens=1),
            loop_thinking=False,
        )
        sp_req.prompt_token_ids = [1, 2, 3, 4, 5, 6, 7, 8, 9]
        sp_req.specprefill_indices = mx.array([0, 1, 2, 3, 4, 5, 6, 7])
        sp_req._specprefill_system_tokens = 4
        sp_req.specprefill_system_end = 4
        full_sched.add_request(sp_req)

        with patch(
            "omlx.specprefill.target.run_specprefill_target_prefill",
            side_effect=fake_target_prefill,
        ):
            scheduled, rejected = full_sched._schedule_waiting()

        assert scheduled == [sp_req] and rejected == []
        assert captured_sp["exact_prefix_cache"] is None
        assert captured_sp["prepared_cache"][0]._loop_thinking is False
    finally:
        full_sched.shutdown()


def test_scheduler_tags_one_token_non_thinking(tmp_path, mock_tokenizer):
    """Finding 3: 1-token prompt with loop_thinking=False under armed LoopCD tags cache before insert."""
    from unittest.mock import MagicMock

    from omlx.scheduler import Scheduler, SchedulerConfig

    cfg = _loop_config()
    exp = _write_sushi_export(tmp_path / "sched_1tok", cfg)
    model = Model(cfg)
    model.language_model.attach_loop(load_export(exp, cfg, depth=2, cd_omega=0.3))
    adapter = VLMModelAdapter(model)

    sched = Scheduler(
        model=adapter,
        tokenizer=mock_tokenizer,
        config=SchedulerConfig(paged_cache_block_size=4),
    )
    try:
        sched.block_aware_cache = MagicMock()
        sched.block_aware_cache.fetch_cache.return_value = (None, [])
        sched.batch_generator = MagicMock()
        sched.batch_generator.insert.return_value = [7]
        sched._ensure_batch_generator = MagicMock()
        sched._build_sampler_and_processors = MagicMock(return_value=(None, []))
        sched._build_state_machine = MagicMock(return_value=None)
        sched._preflight_memory_check = MagicMock(return_value=None)

        req = Request(
            request_id="one-tok",
            prompt=[42],
            sampling_params=SamplingParams(max_tokens=1),
            loop_thinking=False,
        )
        req.prompt_token_ids = [42]
        sched.add_request(req)
        scheduled, rejected = sched._schedule_waiting()
        assert scheduled == [req] and rejected == []
        sched.batch_generator.insert.assert_called_once()
        caches_arg = sched.batch_generator.insert.call_args.kwargs["caches"]
        assert caches_arg is not None and len(caches_arg) == 1
        assert caches_arg[0][0]._loop_thinking is False
    finally:
        sched.shutdown()


def test_empty_loop_adapter_treated_as_unset(tmp_path):
    """Finding 4: empty string loop_adapter must normalize to None and never load CWD."""
    from omlx.patches.deepseek_v41 import loading

    assert ModelSettings(loop_adapter="").loop_adapter is None
    with pytest.raises(ValueError, match="require loop_adapter"):
        ModelSettings(loop_adapter="", loop_depth=2)

    cfg = _loop_config()
    ckpt = tmp_path / "ckpt_empty_adapter"
    ckpt.mkdir()
    raw_cfg = {
        "model_type": "deepseek_v41",
        "dim": cfg.dim,
        "moe_inter_dim": cfg.moe_inter_dim,
        "n_layers": cfg.n_layers,
        "n_heads": cfg.n_heads,
        "q_lora_rank": cfg.q_lora_rank,
        "head_dim": cfg.head_dim,
        "rope_head_dim": cfg.rope_head_dim,
        "o_groups": cfg.o_groups,
        "o_lora_rank": cfg.o_lora_rank,
        "index_n_heads": cfg.index_n_heads,
        "index_head_dim": cfg.index_head_dim,
        "index_topk": cfg.index_topk,
        "n_routed_experts": cfg.n_routed_experts,
        "num_experts_per_tok": cfg.n_activated_experts,
        "sliding_window": cfg.window_size,
        "compress_ratios": list(cfg.compress_ratios),
        "kv_source_layer_ids": list(cfg.kv_source_layers),
        "index_source_layer_ids": list(cfg.index_source_layers),
        "candidate_source_layer_id": cfg.candidate_source_layer,
        "candidate_block_size": cfg.candidate_block_size,
        "candidate_topk_blocks": cfg.candidate_topk_blocks,
        "vocab_size": cfg.vocab_size,
        "omlx_deepseek_v41": {
            "version": 1,
            "quantized_modules": {},
            "engram_tables": {},
        },
    }
    (ckpt / "config.json").write_text(json.dumps(raw_cfg))
    (ckpt / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {}}))

    with pytest.raises(ValueError, match="require loop_adapter"):
        loading.load(ckpt, loop_adapter="", loop_depth=2)


def test_depth_extrapolation_above_passes(tmp_path):
    """Finding 5 (Option B): depth > spec.passes clamps WorkspaceEntry to passes - 1."""
    cfg = _loop_config()
    exp = _write_sushi_export(tmp_path / "extrap_p2", cfg, passes=2)
    plan = load_export(exp, cfg, depth=4, cd_omega=0.25, cd_ref="prev")
    assert plan.spec.passes == 2
    assert plan.depth == 4
    assert plan.entry_for_pass(1) is plan.entries[0]
    assert plan.entry_for_pass(2) is plan.entries[0]
    assert plan.entry_for_pass(3) is plan.entries[0]
    assert plan.extra_caches() == 3 * len(plan.spec.core)

    model = LanguageModel(cfg)
    load_reference_weights(model, seed=191)
    model.attach_loop(plan)
    out = model(mx.array([[2, 5, 8, 11]]), cache=model.make_cache())
    mx.eval(out)
    assert bool(mx.all(mx.isfinite(out)).item())


def test_malformed_json_types_fail_closed(tmp_path):
    """Finding 6: malformed JSON field types raise LoopError (never TypeError/AttributeError)."""
    from omlx.patches.deepseek_v41.loop import LoopError, loop_adapter_resident_bytes

    cfg = _loop_config()
    # 1. adapters.core = None
    d1 = _write_sushi_export(tmp_path / "null_core_meta", cfg)
    meta = json.loads((d1 / "loop.json").read_text())
    meta["adapters"]["core"] = None
    (d1 / "loop.json").write_text(json.dumps(meta))
    with pytest.raises(LoopError):
        load_export(d1, cfg)

    # 2. adapters.core.layers = None
    d2 = _write_sushi_export(tmp_path / "null_layers", cfg)
    meta2 = json.loads((d2 / "loop.json").read_text())
    meta2["adapters"]["core"]["layers"] = None
    (d2 / "loop.json").write_text(json.dumps(meta2))
    with pytest.raises(LoopError):
        load_export(d2, cfg)

    # 3. adapters.core.targets = "wq_a" (non-list)
    d3 = _write_sushi_export(tmp_path / "str_targets", cfg)
    meta3 = json.loads((d3 / "loop.json").read_text())
    meta3["adapters"]["core"]["targets"] = "wq_a"
    (d3 / "loop.json").write_text(json.dumps(meta3))
    with pytest.raises(LoopError):
        load_export(d3, cfg)

    # 4. trainer layout training.cfg = "bad"
    et, ct, dt = _make_synthetic_weights(cfg)
    td = _write_trainer_export(
        tmp_path / "bad_trainer_cfg",
        cfg,
        entry_tensors=et,
        core_tensors=ct,
        coda_tensors=dt,
    )
    lc = json.loads((td / "loop" / "loop_config.json").read_text())
    lc["training"]["cfg"] = "bad"
    (td / "loop" / "loop_config.json").write_text(json.dumps(lc))
    with pytest.raises(LoopError):
        load_export(td, cfg)

    # 5. Safetensors data_offsets = [None, None] must return 0 from resident bytes helper
    d5 = tmp_path / "bad_offsets"
    d5.mkdir()
    (d5 / "loop.json").write_text(json.dumps({"format": "sushi-dsv41-loop-v1"}))
    bad_hdr = json.dumps(
        {"x": {"dtype": "F32", "shape": [1], "data_offsets": [None, None]}}
    ).encode("utf-8")
    (d5 / "entry.safetensors").write_bytes(
        struct.pack("<Q", len(bad_hdr)) + bad_hdr + b"\x00" * 4
    )
    assert loop_adapter_resident_bytes(d5) == 0


def test_lora_pair_preallocates_scale_arr_and_plan_omega_arr(tmp_path):
    """Finding 7: LoraPair preallocates scale_arr when not power-of-2; LoopPlan preallocates cd_omega_arr."""
    rng = np.random.default_rng(707)
    a = mx.array(rng.standard_normal((32, 4)).astype(np.float32) * 0.05)
    b = mx.array(rng.standard_normal((4, 16)).astype(np.float32) * 0.05)

    p_unfolded = LoraPair.create(a, b, 1.5, "trainer")
    assert p_unfolded.b_scaled is None
    assert p_unfolded.scale_arr is not None
    assert p_unfolded.scale_arr.dtype == mx.float32
    assert float(p_unfolded.scale_arr.item()) == pytest.approx(1.5)

    p_folded = LoraPair.create(a, b, 2.0, "trainer")
    assert p_folded.b_scaled is not None
    assert p_folded.scale_arr is None

    x = mx.array(rng.standard_normal((1, 5, 32)).astype(np.float32)).astype(mx.bfloat16)
    y = mx.array(rng.standard_normal((1, 5, 16)).astype(np.float32)).astype(mx.bfloat16)
    got = apply_lora(x, y, p_unfolded)
    ref = (
        y.astype(mx.float32)
        + ((x.astype(mx.float32) @ a) @ b) * mx.array(1.5, mx.float32)
    ).astype(mx.bfloat16)
    np.testing.assert_array_equal(
        np.asarray(got.view(mx.uint16)), np.asarray(ref.view(mx.uint16))
    )

    cfg = _loop_config()
    exp = _write_sushi_export(tmp_path / "omega_arr", cfg)
    plan_cd = load_export(exp, cfg, depth=2, cd_omega=0.3)
    assert plan_cd.cd_omega_arr is not None
    assert plan_cd.cd_omega_arr.dtype == mx.float32
    assert float(plan_cd.cd_omega_arr.item()) == pytest.approx(0.3)
    plan_off = load_export(exp, cfg, depth=2, cd_omega=0.0)
    assert plan_off.cd_omega_arr is None


def test_ced_replay_applies_nonzero_entry_and_loopcd(tmp_path):
    """Kill surviving mutants in _replay_decoder (entry_apply & loop_cd on non-zero export)."""
    cfg = _loop_config(ced=True)
    exp = _write_sushi_export(tmp_path / "ced_open", cfg, seed=33)
    m_cd = LanguageModel(cfg)
    load_reference_weights(m_cd, seed=515)
    m_cd.attach_loop(load_export(exp, cfg, depth=2, cd_omega=0.3, cd_ref="prev"))

    m_plain = LanguageModel(cfg)
    load_reference_weights(m_plain, seed=515)
    m_plain.attach_loop(load_export(exp, cfg, depth=2, cd_omega=0.0))

    # Build a second model with zero gates (same LoRA) to verify entry_apply ran during CED replay!
    et_z, ct_o, dt_o = _make_synthetic_weights(
        cfg, zero_gates=True, zero_lora_b=False, seed=33
    )
    exp_zg = _write_sushi_export(
        tmp_path / "ced_zg",
        cfg,
        entry_tensors=et_z,
        core_tensors=ct_o,
        coda_tensors=dt_o,
    )
    m_zg = LanguageModel(cfg)
    load_reference_weights(m_zg, seed=515)
    m_zg.attach_loop(load_export(exp_zg, cfg, depth=2, cd_omega=0.0))

    c1 = mx.array([[4, 6, 8, 10, 12, 14, 16]])
    c2 = mx.array([[18, 20]])
    nxt = mx.array([[22]])

    def run_ced(model, *, thinking=True):
        cache = model.make_cache()
        cache[0]._loop_thinking = thinking
        model._omlx_prefill(c1, cache=cache, next_prefill_tokens=7)
        assert cache[5].has_pending()
        out_c2 = np.asarray(model._omlx_prefill(c2, cache=cache))
        assert not cache[5].has_pending()
        out_nxt = np.asarray(model(nxt, cache=cache))
        return out_c2, out_nxt, cache

    cd_c2_t, cd_nxt_t, cache_cd_t = run_ced(m_cd, thinking=True)
    cd_c2_f, cd_nxt_f, _ = run_ced(m_cd, thinking=False)
    pl_c2, pl_nxt, cache_pl = run_ced(m_plain, thinking=True)
    zg_c2, zg_nxt, _ = run_ced(m_zg, thinking=True)

    # Non-thinking CED replay matches plain loop bit-for-bit; thinking diverges (LoopCD fired in replay!)
    np.testing.assert_array_equal(cd_c2_f, pl_c2)
    np.testing.assert_array_equal(cd_nxt_f, pl_nxt)
    assert float(np.max(np.abs(cd_c2_t - pl_c2))) > 1e-3
    # Non-zero entry gates changed CED replay output relative to zero-gate replay (entry_apply fired!)
    assert float(np.max(np.abs(pl_c2 - zg_c2))) > 1e-3
    # Extra pass ring in CED replay was populated with non-empty window
    assert cache_cd_t[10].size() == 10 and cache_cd_t[10][1] is not None
    assert cache_pl[10].size() == 10


def test_core_start_non_index_source_restores_anchor_idx(tmp_path, monkeypatch):
    """Kill surviving mutant: deleting shared['idx'] = anchor_idx when core_start is NOT an index source."""
    # Layer 6 (core_start) is NOT in index_source_layers; layer 7 IS, so pass 0 mutates shared["idx"]!
    cfg = _loop_config(index_source_layers=(1, 5, 7, 8))
    exp = _write_sushi_export(tmp_path / "idx_restore", cfg, seed=19)
    model = LanguageModel(cfg)
    load_reference_weights(model, seed=191)
    model.attach_loop(load_export(exp, cfg, depth=2))

    seen_idx_l6: list[np.ndarray] = []
    attn_cls = type(model.layers[6].attn)
    orig_attn_call = attn_cls.__call__

    def spy_attn(self, x, cache, shared, start, *args, **kwargs):
        if self._layer == 6:
            seen_idx_l6.append(np.asarray(shared["idx"]).copy())
        return orig_attn_call(self, x, cache, shared, start, *args, **kwargs)

    # Run long enough that layer 7 produces a distinct topk idx from layer 5
    seq = mx.array([[3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47]])
    with monkeypatch.context() as patch:
        patch.setattr(attn_cls, "__call__", spy_attn)
        model(seq, cache=model.make_cache())
    assert len(seen_idx_l6) == 2
    # Pass 1 at layer 6 MUST see the exact anchor idx from layer 5 (same as pass 0 at layer 6)!
    np.testing.assert_array_equal(seen_idx_l6[1], seen_idx_l6[0])


@pytest.mark.skipif(
    mx.default_device() != mx.gpu, reason="quantized kernels require Metal GPU"
)
def test_unquantized_lora_inputs_on_quantized_woa_and_shared_experts(
    tmp_path, monkeypatch
):
    """Kill surviving mutants: verify apply_lora receives unquantized inputs on quantized wo_a & shared_experts."""
    import omlx.patches.deepseek_v41.language as lang_mod
    from omlx.patches.deepseek_v41.quantization import quantize_activation

    cfg = _loop_config(quantized_shapes=True)
    exp = _write_sushi_export(tmp_path / "unquant_check", cfg, seed=88)
    model = _build_quantized_loop_model(cfg, seed=888)
    model.attach_loop(load_export(exp, cfg, depth=2))

    seen_inputs: list[tuple[tuple[int, ...], float]] = []
    real_apply_lora = lang_mod.apply_lora

    def spy_apply_lora(x, y, pair, *, exact_rows=False):
        q = quantize_activation(x)
        mx.eval(x, q)
        diff = float(mx.max(mx.abs(x.astype(mx.float32) - q.astype(mx.float32))).item())
        seen_inputs.append((tuple(x.shape), diff))
        return real_apply_lora(x, y, pair, exact_rows=exact_rows)

    with monkeypatch.context() as patch:
        patch.setattr(lang_mod, "apply_lora", spy_apply_lora)
        model(mx.array([[5, 11, 17, 23]]), cache=model.make_cache())

    # wo_a inputs have 4D shape (1, L, o_groups, group_in) and shared_experts have 3D (1, L, dim/inter)
    # Every unquantized activation differs from its FP8-quantized counterpart (diff > 0)!
    woa_calls = [d for sh, d in seen_inputs if len(sh) == 4]
    dense_calls = [d for sh, d in seen_inputs if len(sh) == 3]
    assert len(woa_calls) > 0 and all(d > 0.0 for d in woa_calls)
    assert len(dense_calls) > 0 and all(d > 0.0 for d in dense_calls)


@pytest.mark.skipif(
    mx.default_device() != mx.gpu, reason="fused decode kernels require Metal GPU"
)
def test_active_loop_disables_batched_decode_and_shared_mtp_verify(tmp_path):
    """Kill surviving mutants on plan.is_active() guards in mtp.py and language.py."""
    cfg = _loop_config(mtp=True, quantized_shapes=True)
    exp = _write_sushi_export(tmp_path / "batch_gate", cfg)
    model = _build_quantized_loop_model(cfg, seed=909)
    model.configure_mtp(True, 3)

    # Stock (no loop): batched decode and shared MTP verify are enabled
    assert model.mtp_shared_verify_rows() > 0
    assert model._omlx_mtp_max_verify_rows is not None
    assert model.mtp_cluster_batch_ok() is True
    c_stock = [
        type(a).merge([a, b]) for a, b in zip(model.make_cache(), model.make_cache())
    ]
    model(mx.array([[3, 4], [5, 6]]), cache=c_stock)
    assert model._batched_decode_ok(
        mx.array([[7], [8]]), c_stock, None, None, False, {}
    )
    assert model._batched_verify_ok(
        mx.array([[7, 8], [9, 10]]), c_stock, None, None, {}
    )

    # Active loop: all batched decode & shared MTP verify guards return False / 0 / None
    model.attach_loop(load_export(exp, cfg, depth=2))
    assert model.mtp_shared_verify_rows() == 0
    assert model._omlx_mtp_max_verify_rows is None
    assert model.mtp_cluster_batch_ok() is False
    c_loop = [
        type(a).merge([a, b]) for a, b in zip(model.make_cache(), model.make_cache())
    ]
    model(mx.array([[3, 4], [5, 6]]), cache=c_loop)
    assert not model._batched_decode_ok(
        mx.array([[7], [8]]), c_loop, None, None, False, {}
    )
    assert not model._batched_verify_ok(
        mx.array([[7, 8], [9, 10]]), c_loop, None, None, {}
    )


def test_loop_security_and_fold_bounds(tmp_path):
    """Kill surviving mutants in duplicate-key JSON, overlapping safetensors offsets, and fold bounds."""
    from omlx.patches.deepseek_v41.loop import (
        LoopError,
        _can_fold_power_of_two_scale,
        _loads_no_duplicates,
        _validate_safetensors_layout,
    )

    with pytest.raises(LoopError, match="duplicate"):
        _loads_no_duplicates('{"a": 1, "a": 2}', "test")

    overlap_header = {
        "t1": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]},
        "t2": {"dtype": "F32", "shape": [4], "data_offsets": [8, 24]},
    }
    with pytest.raises(LoopError, match="overlap"):
        _validate_safetensors_layout(
            overlap_header, 24, {"t1": (4,), "t2": (4,)}, "test"
        )

    assert _can_fold_power_of_two_scale(2.0, mx.array([1.0, -0.5], mx.float32)) is True
    assert _can_fold_power_of_two_scale(2.0, mx.array([1e30], mx.float32)) is False
    assert _can_fold_power_of_two_scale(2.0, mx.array([1e-30], mx.float32)) is False
    assert _can_fold_power_of_two_scale(1.5, mx.array([1.0], mx.float32)) is False


def test_vlm_resolve_loop_thinking():
    """Kill surviving mutant in VLMBatchedEngine._resolve_loop_thinking."""
    from omlx.engine.vlm import VLMBatchedEngine

    eng_on = VLMBatchedEngine.__new__(VLMBatchedEngine)
    eng_on._enable_thinking = True
    assert eng_on._resolve_loop_thinking(None) is True
    assert eng_on._resolve_loop_thinking({"thinking_mode": "chat"}) is False
    assert eng_on._resolve_loop_thinking({"thinking_mode": "thinking"}) is True
    assert eng_on._resolve_loop_thinking({"enable_thinking": False}) is False
    assert eng_on._resolve_loop_thinking({"enable_thinking": True}) is True

    eng_off = VLMBatchedEngine.__new__(VLMBatchedEngine)
    eng_off._enable_thinking = False
    assert eng_off._resolve_loop_thinking(None) is False
    assert eng_off._resolve_loop_thinking({"thinking_mode": "thinking"}) is True
    assert eng_off._resolve_loop_thinking({"enable_thinking": True}) is True


# ── 10. Second-pass review follow-up & mutation-killing tests ────────────────


def test_non_thinking_flag_survives_merge_filter_and_mtp_rollback(tmp_path):
    """Finding 1 (4cbd96e): row-backed merge/filter + MTP rollback must preserve _loop_thinking=False."""
    from omlx.patches.deepseek_v41.cache import DeepseekV41Cache

    cfg = _loop_config(mtp=True)
    exp = _write_sushi_export(tmp_path / "mtp_flag", cfg, seed=51)

    m_cd = LanguageModel(cfg)
    load_reference_weights(m_cd, seed=414)
    m_cd.configure_mtp(True, 3)
    m_cd.attach_loop(load_export(exp, cfg, depth=2, cd_omega=0.3, cd_ref="prev"))

    m_plain = LanguageModel(cfg)
    load_reference_weights(m_plain, seed=414)
    m_plain.configure_mtp(True, 3)
    m_plain.attach_loop(load_export(exp, cfg, depth=2, cd_omega=0.0))

    c_think = m_cd.make_cache()
    c_direct = m_cd.make_cache()
    c_direct[0]._loop_thinking = False
    merged = [DeepseekV41Cache.merge([a, b]) for a, b in zip(c_think, c_direct)]

    c_plain = m_plain.make_cache()
    prompt = mx.array([[4, 8, 12, 16, 20]])
    m_cd(mx.concatenate([prompt, prompt], axis=0), cache=merged)
    m_plain(prompt, cache=c_plain)

    # Row 0 finishes; filter keeps row 1 (non-thinking) as a 1-row row-backed cache!
    for item in merged:
        item.filter([1])
    assert merged[0]._loop_thinking is False

    # MTP verify + partial rollback hits DeepseekV41Cache.__setitem__ (collapsing _rows -> _dense)
    block = mx.array([[21, 22, 23, 24]])
    m_cd(block, cache=merged, return_hidden=True, n_confirmed=1)
    assert m_cd.mtp_partial_rollback(merged, 1, 3)
    assert merged[0]._loop_thinking is False

    m_plain(block, cache=c_plain, return_hidden=True, n_confirmed=1)
    assert m_plain.mtp_partial_rollback(c_plain, 1, 3)

    # Next decode step MUST still skip LoopCD and match m_plain bit-for-bit!
    nxt = mx.array([[31]])
    np.testing.assert_array_equal(
        np.asarray(m_cd(nxt, cache=merged)),
        np.asarray(m_plain(nxt, cache=c_plain)),
    )

    # Also verify 1-row merge([c_direct]) + set_pending (cache.setter) preserves _loop_thinking=False
    solo = DeepseekV41Cache.merge([c_direct[0]])
    assert solo._loop_thinking is False
    solo.set_pending(None)
    assert solo._loop_thinking is False


def test_decode_boundary_snapshot_skipped_for_non_thinking_loopcd(tmp_path):
    """Finding 2 (4cbd96e): decode-time boundary snapshots must skip non-thinking LoopCD requests."""
    from unittest.mock import MagicMock

    from omlx.scheduler import Scheduler

    cfg = _loop_config()
    exp = _write_sushi_export(tmp_path / "dec_snap", cfg)
    model = Model(cfg)
    model.language_model.attach_loop(load_export(exp, cfg, depth=2, cd_omega=0.3))
    adapter = VLMModelAdapter(model)

    sched = Scheduler.__new__(Scheduler)
    sched.model = adapter
    sched.config = SimpleNamespace(paged_cache_block_size=4)
    sched.block_aware_cache = MagicMock()
    sched._model_has_unreconstructible_cache = lambda: False
    sched._detect_boundary_snapshot_need = lambda: True
    sched._boundary_snapshot_diagnostics = MagicMock()
    sched._extract_boundary_snapshot = MagicMock()

    req_direct = Request(
        request_id="dec-direct",
        prompt=[1, 2, 3],
        sampling_params=SamplingParams(),
        loop_thinking=False,
    )
    req_direct.prompt_token_ids = [1, 2, 3]
    req_direct.num_prompt_tokens = 3
    req_direct.output_token_ids = [4]  # num_tokens == 4 (hits block boundary)
    assert req_direct.num_tokens == 4
    sched._maybe_capture_boundary_snapshot(req_direct, 1)
    sched._extract_boundary_snapshot.assert_not_called()
    sched._boundary_snapshot_diagnostics.record.assert_not_called()


def test_load_export_refuses_f32_out_of_range_lora_scale(tmp_path):
    """Finding 3 (4cbd96e): FP64-finite lora_scale overflowing or underflowing FP32 must raise LoopError."""
    from omlx.patches.deepseek_v41.loop import LoopError

    cfg = _loop_config()
    # Sushi layout: 1e39 (FP32 overflow) and 1e-50 (FP32 underflow to 0.0)
    for tag, bad_scale in (("overflow", 1e39), ("underflow", 1e-50)):
        d = _write_sushi_export(tmp_path / f"sushi_{tag}", cfg, lora_scale=bad_scale)
        with pytest.raises(LoopError):
            load_export(d, cfg)

    # Trainer layout: 1e39 and 1e-50
    et, ct, dt = _make_synthetic_weights(cfg)
    for tag, bad_scale in (("overflow", 1e39), ("underflow", 1e-50)):
        td = _write_trainer_export(
            tmp_path / f"trainer_{tag}",
            cfg,
            lora_scale=bad_scale,
            entry_tensors=et,
            core_tensors=ct,
            coda_tensors=dt,
        )
        with pytest.raises(LoopError):
            load_export(td, cfg)


def test_empty_path_and_oob_offsets_fail_closed(tmp_path, monkeypatch):
    """Finding 4 (4cbd96e): empty path never loads CWD, and OOB safetensors offsets fail closed."""
    from omlx.patches.deepseek_v41.loop import LoopError, loop_adapter_resident_bytes

    cfg = _loop_config()
    valid_dir = _write_sushi_export(tmp_path / "cwd_export", cfg)
    with monkeypatch.context() as patch:
        patch.chdir(valid_dir)
        with pytest.raises(LoopError):
            load_export("", cfg)
        with pytest.raises(LoopError):
            load_export("   ", cfg)
        assert loop_adapter_resident_bytes("") == 0
        assert loop_adapter_resident_bytes("   ") == 0

    # 4-byte payload declaring data_offsets=[0, 10**12] must return 0 (never 10**12!)
    oob = tmp_path / "oob_offsets"
    oob.mkdir()
    (oob / "loop.json").write_text(json.dumps({"format": "sushi-dsv41-loop-v1"}))
    bad_hdr = json.dumps(
        {"x": {"dtype": "F32", "shape": [1], "data_offsets": [0, 10**12]}}
    ).encode("utf-8")
    (oob / "entry.safetensors").write_bytes(
        struct.pack("<Q", len(bad_hdr)) + bad_hdr + b"\x00" * 4
    )
    assert loop_adapter_resident_bytes(oob) == 0


def test_load_export_supports_base_format_wq_a_wo_b(tmp_path):
    """Kill surviving mutant 1: ADAPTER_FORMAT_BASE defaults targets to ['wq_a', 'wo_b']."""
    cfg = _loop_config()
    et, ct_all, _ = _make_synthetic_weights(cfg, seed=77)
    ct_base = {
        k: v
        for k, v in ct_all.items()
        if ".linears.wq_a." in k or ".linears.wo_b." in k
    }
    root = tmp_path / "base_fmt"
    root.mkdir()
    entry_sha = _write_safetensors(root / "entry.safetensors", et)
    core_sha = _write_safetensors(root / "core" / "adapter.safetensors", ct_base)
    core_cfg = {
        "format": "exl3-mlx-deepseek-short-text-v1",
        "activation_mode": "checkpoint",
        "rank": 4,
        "alpha": 8.0,
        "adapter_layers": [6, 7],
        "adapter_sha256": core_sha,
    }
    (root / "core" / "adapter_config.json").write_text(json.dumps(core_cfg))
    loop_meta = {
        "format": "sushi-dsv41-loop-v1",
        "core": [6, 8],
        "passes": 3,
        "entry_rank": 8,
        "hidden": cfg.dim,
        "hc_mult": cfg.hc_mult,
        "lora_rank": 4,
        "lora_scale": 2.0,
        "lora_round": "trainer",
        "control": False,
        "entry_sha256": entry_sha,
        "adapters": {
            "core": {
                "adapter_sha256": core_sha,
                "layers": [6, 7],
                "targets": ["wq_a", "wo_b"],
            }
        },
    }
    (root / "loop.json").write_text(json.dumps(loop_meta))
    plan = load_export(root, cfg, depth=2)
    assert sorted(plan.core.keys()) == [6, 7]
    assert plan.core[6].q is not None and plan.core[6].o is not None
    assert (
        plan.core[6].kv is None and plan.core[6].qb is None and plan.core[6].oa is None
    )


@pytest.mark.asyncio
async def test_engine_pool_loop_signature_resident_bytes_and_refusals(tmp_path):
    """Kill surviving mutant 2: EnginePool resident bytes, runtime signature, and load gates."""
    from omlx.engine_pool import EngineEntry, EnginePool
    from omlx.patches.deepseek_v41.loop import loop_adapter_resident_bytes

    cfg = _loop_config()
    exp = _write_sushi_export(tmp_path / "pool_exp", cfg)
    exp_bytes = loop_adapter_resident_bytes(exp)
    assert exp_bytes > 0

    pool = EnginePool.__new__(EnginePool)
    pool._settings_manager = None
    pool._distributed_deployments = {}
    pool._offload_warn_state = {}
    pool._distributed_deployment_for_entry = lambda _e: None
    pool._entry_resident_size = lambda e: e.estimated_size
    pool.external_engine_id = lambda *_a, **_kw: None
    pool._qwen4_ple_offload_status = lambda *_a, **_kw: (False, None, None)
    pool._deepseek_v41_engram_offload_status = lambda *_a, **_kw: (False, None, None)
    pool._effective_qwen4_model_settings = lambda _e, s: s
    pool._effective_deepseek_v41_model_settings = lambda _e, s: s
    pool._wake_process_memory_enforcer = lambda **_kw: None
    pool._schedule_failed_load_reclaim = lambda *_a, **_kw: None

    async def _noop_splash(*_a, **_kw):
        return None

    pool._check_splash_launcher = _noop_splash
    pool._dflash_drafter_estimated_bytes = lambda *_a, **_kw: 0
    pool.is_distributed_model = lambda _id: False

    entry = EngineEntry(
        model_id="dsv41",
        model_path=str(tmp_path),
        model_type="vlm",
        estimated_size=1024,
        engine_type="vlm",
        config_model_type="deepseek_v41",
    )
    bad_entry = EngineEntry(
        model_id="qwen",
        model_path=str(tmp_path),
        model_type="llm",
        estimated_size=1024,
        engine_type="batched",
        config_model_type="qwen3_5",
    )
    pool._entries = {"dsv41": entry, "qwen": bad_entry}
    s_base = ModelSettings()
    s_loop = ModelSettings(
        loop_adapter=str(exp), loop_depth=2, loopcd_omega=0.3, loopcd_ref="prev"
    )
    s_loop_t3 = ModelSettings(
        loop_adapter=str(exp), loop_depth=3, loopcd_omega=0.3, loopcd_ref="prev"
    )

    # 1. Resident memory accounts for loop_adapter_resident_bytes
    base_sz = pool._entry_runtime_resident_size(entry, s_base, base_size=1024)
    loop_sz = pool._entry_runtime_resident_size(entry, s_loop, base_size=1024)
    assert loop_sz - base_sz == exp_bytes

    # 2. Runtime signature distinguishes loop adapter/depth/omega/ref
    sig_base = pool._engine_runtime_signature("dsv41", s_base)
    sig_t2 = pool._engine_runtime_signature("dsv41", s_loop)
    sig_t3 = pool._engine_runtime_signature("dsv41", s_loop_t3)
    assert len({sig_base, sig_t2, sig_t3}) == 3

    # 3. _load_engine refuses loop_adapter on non-deepseek_v41 model
    from omlx.exceptions import ModelUnavailableError

    with pytest.raises(ModelUnavailableError, match="single-host deepseek_v41"):
        await pool._load_engine("qwen", runtime_settings=s_loop)


def test_resolve_lora_conflicts_preserves_loop_adapter_for_explicit_error():
    """Kill surviving mutant 3: resolve_lora_conflicts must not silently strip loop_adapter."""
    from omlx.model_settings import resolve_lora_conflicts

    resolved, dropped = resolve_lora_conflicts(
        {
            "lora_adapter": "/lora",
            "loop_adapter": "/loop",
            "moe_expert_offload_enabled": True,
        }
    )
    assert dropped == ["moe_expert_offload_enabled"]
    assert resolved["loop_adapter"] == "/loop"
    with pytest.raises(ValueError):
        ModelSettings.from_dict(resolved)


def test_prefill_boundary_snapshots_disabled_for_non_thinking_loopcd(
    tmp_path, mock_tokenizer
):
    """Kill surviving mutant 4: prefill boundary_enabled is False for non-thinking LoopCD."""
    from unittest.mock import MagicMock

    from omlx.scheduler import Scheduler, SchedulerConfig

    cfg = _loop_config()
    exp = _write_sushi_export(tmp_path / "pf_bound", cfg)
    model = Model(cfg)
    model.language_model.attach_loop(load_export(exp, cfg, depth=2, cd_omega=0.3))
    adapter = VLMModelAdapter(model)

    sched = Scheduler(
        model=adapter,
        tokenizer=mock_tokenizer,
        config=SchedulerConfig(paged_cache_block_size=4, prefill_step_size=16),
    )
    try:
        sched.block_aware_cache = MagicMock()
        sched._model_has_unreconstructible_cache = lambda: False

        req_direct = Request(
            request_id="pf-direct",
            prompt=[1, 2, 3, 4, 5],
            sampling_params=SamplingParams(max_tokens=1),
            loop_thinking=False,
            benchmark_trace=True,
        )
        req_direct.prompt_token_ids = [1, 2, 3, 4, 5]
        sched._do_external_prefill(req_direct, [1, 2, 3, 4, 5], None)
        assert req_direct.benchmark_boundary_enabled is False

        req_think = Request(
            request_id="pf-think",
            prompt=[1, 2, 3, 4, 5],
            sampling_params=SamplingParams(max_tokens=1),
            loop_thinking=True,
            benchmark_trace=True,
        )
        req_think.prompt_token_ids = [1, 2, 3, 4, 5]
        sched._do_external_prefill(req_think, [1, 2, 3, 4, 5], None)
        assert req_think.benchmark_boundary_enabled is True
    finally:
        sched.shutdown()


@pytest.mark.asyncio
async def test_vlm_chat_and_stream_chat_forward_loop_thinking():
    """Kill surviving mutant 5: VLMBatchedEngine.chat and stream_chat forward loop_thinking."""
    from omlx.engine.vlm import VLMBatchedEngine

    eng = VLMBatchedEngine.__new__(VLMBatchedEngine)
    eng._loaded = True
    eng._diffusion_family = None
    eng._vlm_model = SimpleNamespace(config=SimpleNamespace(model_type="deepseek_v41"))
    eng._enable_thinking = True
    eng._engine = SimpleNamespace(_mlx_executor=None)
    eng._process_chat_messages = lambda messages, tools, kw: (
        "formatted prompt",
        None,
        None,
        None,
        0,
        None,
    )
    eng._inject_specprefill_system_end = lambda *a, **kw: None
    eng._generation_prompt_text = lambda *a, **kw: (None, False)
    eng._system_prefix_ids = lambda *a, **kw: None

    captured_gen: dict = {}

    async def fake_generate(**kwargs):
        captured_gen.update(kwargs)
        return SimpleNamespace(text="ok")

    captured_stream: dict = {}

    async def fake_stream_generate(**kwargs):
        captured_stream.update(kwargs)
        yield SimpleNamespace(text="ok")

    eng.generate = fake_generate
    eng.stream_generate = fake_stream_generate

    msgs = [{"role": "user", "content": "hi"}]
    await eng.chat(msgs, chat_template_kwargs={"thinking_mode": "chat"})
    assert captured_gen["loop_thinking"] is False

    chunks = []
    async for chunk in eng.stream_chat(
        msgs, chat_template_kwargs={"thinking_mode": "chat"}
    ):
        chunks.append(chunk)
    assert len(chunks) == 1
    assert captured_stream["loop_thinking"] is False


# ── 11. Third-pass review follow-up & mutation-killing tests ─────────────────


def test_scheduler_loopcd_skips_freshness_and_ssd_prefetch_deferral(tmp_path):
    """Finding 1 (5e24cfe): non-thinking LoopCD requests never defer for cache freshness or SSD prefetch."""
    import concurrent.futures
    from unittest.mock import MagicMock

    from omlx.scheduler import Scheduler

    cfg = _loop_config()
    exp = _write_sushi_export(tmp_path / "defer_cd", cfg)
    model = Model(cfg)
    model.language_model.attach_loop(load_export(exp, cfg, depth=2, cd_omega=0.3))
    adapter = VLMModelAdapter(model)

    sched = Scheduler.__new__(Scheduler)
    sched.model = adapter
    sched.block_aware_cache = MagicMock()
    sched.block_aware_cache.ssd_prefetch_candidates.return_value = [
        (tmp_path / "blk.safetensors", 1024**3)
    ]
    sched.paged_ssd_cache_manager = object()
    sched._prefix_cache_prepared = set()
    sched._ssd_prefetches = {}
    sched._ssd_prefetch_executor = None
    sched._ssd_prefetch_stop = MagicMock()
    sched._model_has_unreconstructible_cache = lambda: False
    sched._cache_freshness_waits = {}
    sched.running = {}
    sched.prefilling = {}
    sched.waiting = []
    live_fut: concurrent.futures.Future = concurrent.futures.Future()
    sched._find_relevant_inflight_store = lambda _req: ("other", live_fut, 64)

    req_direct = Request(
        request_id="direct-defer",
        prompt=[1, 2, 3, 4],
        sampling_params=SamplingParams(),
        loop_thinking=False,
    )
    req_direct.prompt_token_ids = [1, 2, 3, 4]
    assert sched._should_defer_for_ssd_prefetch(req_direct) is False
    assert sched._should_defer_for_cache_freshness(req_direct) is False
    sched.block_aware_cache.ssd_prefetch_candidates.assert_not_called()

    # Thinking request still checks cache freshness normally
    req_think = Request(
        request_id="think-defer",
        prompt=[1, 2, 3, 4],
        sampling_params=SamplingParams(),
        loop_thinking=True,
    )
    req_think.prompt_token_ids = [1, 2, 3, 4]
    assert sched._should_defer_for_cache_freshness(req_think) is True


def test_huge_json_int_fails_closed_with_loop_error(tmp_path):
    """Finding 2 (5e24cfe): huge ints (10**400) raise LoopError/ValueError, never OverflowError."""
    from omlx.patches.deepseek_v41.loop import LoopError

    cfg = _loop_config()
    huge = 10**400

    # 1. Sushi loop.json lora_scale = 10**400
    d1 = _write_sushi_export(tmp_path / "huge_scale", cfg)
    meta = json.loads((d1 / "loop.json").read_text())
    meta["lora_scale"] = huge
    (d1 / "loop.json").write_text(json.dumps(meta))
    with pytest.raises(LoopError):
        load_export(d1, cfg)

    # 2. Sushi core/adapter_config.json alpha = 10**400
    d2 = _write_sushi_export(tmp_path / "huge_alpha", cfg)
    ac = json.loads((d2 / "core" / "adapter_config.json").read_text())
    ac["alpha"] = huge
    (d2 / "core" / "adapter_config.json").write_text(json.dumps(ac))
    with pytest.raises(LoopError):
        load_export(d2, cfg)

    # 3. validate(..., cd_omega=10**400) and loop_cd(..., omega=10**400)
    d3 = _write_sushi_export(tmp_path / "huge_omega", cfg)
    plan = load_export(d3, cfg, depth=2)
    with pytest.raises(LoopError):
        validate(cfg, plan.spec, depth=2, cd_omega=huge)
    dummy = mx.zeros((1, 2, 4, cfg.dim), mx.bfloat16)
    with pytest.raises(ValueError):
        loop_cd(dummy, dummy, huge)

    # 4. ModelSettings(loopcd_omega=10**400)
    with pytest.raises(ValueError):
        ModelSettings(loop_adapter="/a", loop_depth=2, loopcd_omega=huge)


def test_cd_omega_f32_underflow_and_small_scale_alpha_mismatch(tmp_path):
    """Finding 3 (5e24cfe): FP32-underflowing cd_omega fails closed; alpha/rank uses abs_tol=0.0."""
    from omlx.patches.deepseek_v41.loop import LoopError

    cfg = _loop_config()
    d = _write_sushi_export(tmp_path / "underflow_cd", cfg)
    plan = load_export(d, cfg, depth=2)
    with pytest.raises(LoopError):
        validate(cfg, plan.spec, depth=2, cd_omega=1e-50)
    with pytest.raises(ValueError):
        ModelSettings(loop_adapter="/a", loop_depth=2, loopcd_omega=1e-50)

    # Small valid FP32 lora_scale=1e-7 with 1000x mismatched alpha=4e-10 (rank=4 -> 1e-10)
    d_small = _write_sushi_export(tmp_path / "small_scale", cfg, lora_scale=1e-7)
    ac = json.loads((d_small / "core" / "adapter_config.json").read_text())
    ac["alpha"] = 4e-10
    (d_small / "core" / "adapter_config.json").write_text(json.dumps(ac))
    with pytest.raises(LoopError, match="alpha/rank"):
        load_export(d_small, cfg)


def test_whitespace_loop_adapter_normalized_to_none(tmp_path):
    """Finding 4 (5e24cfe): whitespace-only loop_adapter normalizes to None everywhere."""
    from omlx.engine_pool import EnginePool
    from omlx.patches.deepseek_v41 import loading

    assert ModelSettings(loop_adapter="   ").loop_adapter is None
    assert ModelSettings(lora_adapter="/l", loop_adapter="   ").loop_adapter is None
    with pytest.raises(ValueError, match="require loop_adapter"):
        ModelSettings(loop_adapter="   ", loop_depth=2)

    _, dropped = resolve_loop_conflicts(
        {"loop_adapter": "   ", "moe_expert_offload_enabled": True}
    )
    assert dropped == []

    pool = EnginePool.__new__(EnginePool)
    pool._settings_manager = None
    pool._entries = {}
    assert pool._engine_runtime_signature(
        "m", ModelSettings()
    ) == pool._engine_runtime_signature(
        "m", SimpleNamespace(to_dict=lambda: {"loop_adapter": "   "})
    )

    cfg = _loop_config()
    ckpt = tmp_path / "ckpt_ws"
    ckpt.mkdir()
    raw_cfg = {
        "model_type": "deepseek_v41",
        "dim": cfg.dim,
        "moe_inter_dim": cfg.moe_inter_dim,
        "n_layers": cfg.n_layers,
        "n_heads": cfg.n_heads,
        "q_lora_rank": cfg.q_lora_rank,
        "head_dim": cfg.head_dim,
        "rope_head_dim": cfg.rope_head_dim,
        "o_groups": cfg.o_groups,
        "o_lora_rank": cfg.o_lora_rank,
        "index_n_heads": cfg.index_n_heads,
        "index_head_dim": cfg.index_head_dim,
        "index_topk": cfg.index_topk,
        "n_routed_experts": cfg.n_routed_experts,
        "num_experts_per_tok": cfg.n_activated_experts,
        "sliding_window": cfg.window_size,
        "compress_ratios": list(cfg.compress_ratios),
        "kv_source_layer_ids": list(cfg.kv_source_layers),
        "index_source_layer_ids": list(cfg.index_source_layers),
        "candidate_source_layer_id": cfg.candidate_source_layer,
        "candidate_block_size": cfg.candidate_block_size,
        "candidate_topk_blocks": cfg.candidate_topk_blocks,
        "vocab_size": cfg.vocab_size,
        "omlx_deepseek_v41": {
            "version": 1,
            "quantized_modules": {},
            "engram_tables": {},
        },
    }
    (ckpt / "config.json").write_text(json.dumps(raw_cfg))
    (ckpt / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {}}))
    with pytest.raises(ValueError, match="require loop_adapter"):
        loading.load(ckpt, loop_adapter="   ", loop_depth=2)


def test_model_wrapper_forwards_loop_thinking_and_exact_rows(tmp_path):
    """Kill surviving mutant: Model.__call__ forwards loop_thinking to LanguageModel."""
    cfg = _loop_config()
    exp = _write_sushi_export(tmp_path / "model_wrap", cfg, seed=61)
    m_cd = Model(cfg)
    load_reference_weights(m_cd.language_model, seed=611)
    m_cd.language_model.attach_loop(load_export(exp, cfg, depth=2, cd_omega=0.3))

    m_plain = Model(cfg)
    load_reference_weights(m_plain.language_model, seed=611)
    m_plain.language_model.attach_loop(load_export(exp, cfg, depth=2, cd_omega=0.0))

    ids = mx.array([[4, 9, 14, 19]])
    direct = np.asarray(
        m_cd(ids, cache=m_cd.language_model.make_cache(), loop_thinking=False)
    )
    think = np.asarray(
        m_cd(ids, cache=m_cd.language_model.make_cache(), loop_thinking=True)
    )
    plain = np.asarray(m_plain(ids, cache=m_plain.language_model.make_cache()))
    np.testing.assert_array_equal(direct, plain)
    assert float(np.max(np.abs(think - plain))) > 1e-3


def test_ced_replay_restores_anchor_idx_when_core_start_not_index_source(
    tmp_path, monkeypatch
):
    """Kill surviving mutant: _replay_decoder restores shared['idx'] = anchor_idx."""
    cfg = _loop_config(ced=True, index_source_layers=(1, 5, 7, 8))
    exp = _write_sushi_export(tmp_path / "ced_idx", cfg, seed=29)
    model = LanguageModel(cfg)
    load_reference_weights(model, seed=292)
    model.attach_loop(load_export(exp, cfg, depth=2))

    cache = model.make_cache()
    c1 = mx.array([[4, 6, 8, 10, 12, 14, 16, 18, 20, 22]])
    c2 = mx.array([[24, 26]])
    model._omlx_prefill(c1, cache=cache, next_prefill_tokens=8)
    assert cache[5].has_pending()

    seen_replay_l6: list[np.ndarray] = []
    attn_cls = type(model.layers[6].attn)
    orig_call = attn_cls.__call__

    def spy_attn(self, x, cache_item, shared, start, *args, **kwargs):
        if self._layer == 6 and x.shape[1] == cfg.window_size:
            seen_replay_l6.append(np.asarray(shared["idx"]).copy())
        return orig_call(self, x, cache_item, shared, start, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(attn_cls, "__call__", spy_attn)
        model._omlx_prefill(c2, cache=cache)

    assert len(seen_replay_l6) == 2
    np.testing.assert_array_equal(seen_replay_l6[1], seen_replay_l6[0])


def test_loop_forward_with_engram_updates_history_and_matches_gate0(tmp_path):
    """Kill surviving mutant: loop _forward preserves Engram token history in cache[0][6]."""
    cfg = _loop_config(
        engram_layer_ids=(1,),
        engram_num_embeddings=(72,),
        engram_vocab_size=5,
        engram_max_ngram_size=4,
        engram_n_heads=2,
        engram_head_dim=32,
        engram_compressed_vocab_size=64,
    )
    zero_exp = _write_sushi_export(
        tmp_path / "engram_z", cfg, zero_gates=True, zero_lora_b=True
    )
    m_stock = LanguageModel(cfg)
    load_reference_weights(m_stock, seed=818)
    m_stock.set_token_map(np.arange(64))

    m_loop = LanguageModel(cfg)
    load_reference_weights(m_loop, seed=818)
    m_loop.set_token_map(np.arange(64))
    m_loop.attach_loop(load_export(zero_exp, cfg, depth=2))

    cs, cl = m_stock.make_cache(), m_loop.make_cache()
    prompt = mx.array([[3, 7, 11, 15, 19]])
    np.testing.assert_array_equal(
        np.asarray(m_loop(prompt, cache=cl)),
        np.asarray(m_stock(prompt, cache=cs)),
    )
    np.testing.assert_array_equal(np.asarray(cl[0][6]), np.asarray(cs[0][6]))
    step = mx.array([[23]])
    np.testing.assert_array_equal(
        np.asarray(m_loop(step, cache=cl)),
        np.asarray(m_stock(step, cache=cs)),
    )
    np.testing.assert_array_equal(np.asarray(cl[0][6]), np.asarray(cs[0][6]))


def test_scheduler_begin_prefill_tags_cache_and_disables_boundary_for_non_thinking_loopcd(
    tmp_path, mock_tokenizer
):
    """Kill surviving mutant: _begin_prefill tags _loop_thinking=False and disables boundary snapshots."""
    from unittest.mock import MagicMock

    from omlx.scheduler import Scheduler, SchedulerConfig

    cfg = _loop_config()
    exp = _write_sushi_export(tmp_path / "begin_pf", cfg)
    model = Model(cfg)
    model.language_model.attach_loop(load_export(exp, cfg, depth=2, cd_omega=0.3))
    adapter = VLMModelAdapter(model)

    sched = Scheduler(
        model=adapter,
        tokenizer=mock_tokenizer,
        config=SchedulerConfig(paged_cache_block_size=4, prefill_step_size=4),
    )
    try:
        sched.block_aware_cache = MagicMock()
        sched._model_has_unreconstructible_cache = lambda: False

        req = Request(
            request_id="chunk-direct",
            prompt=[1, 2, 3, 4, 5, 6, 7, 8, 9],
            sampling_params=SamplingParams(max_tokens=1),
            loop_thinking=False,
            benchmark_trace=True,
        )
        req.prompt_token_ids = [1, 2, 3, 4, 5, 6, 7, 8, 9]
        state = sched._begin_prefill(req, req.prompt_token_ids, None)
        assert state.cache[0]._loop_thinking is False
        assert req.benchmark_boundary_enabled is False
    finally:
        sched.shutdown()


@pytest.mark.asyncio
async def test_trainer_control_export_and_engine_pool_omega_and_distributed_refusal(
    tmp_path,
):
    """Kill surviving mutants: trainer control/core_end and EnginePool omega signature + distributed refusal."""
    from omlx.engine_pool import EngineEntry, EnginePool
    from omlx.exceptions import ModelUnavailableError

    cfg = _loop_config()
    et, ct, dt = _make_synthetic_weights(cfg, seed=91)
    td = _write_trainer_export(
        tmp_path / "trainer_ctrl",
        cfg,
        control=True,
        entry_tensors=et,
        core_tensors=ct,
        coda_tensors=dt,
    )
    plan = load_export(td, cfg)
    assert plan.spec.control is True
    assert plan.spec.core == range(6, 8)
    assert plan.depth == 1
    assert plan.is_active() is True

    exp = _write_sushi_export(tmp_path / "pool_omega", cfg)
    pool = EnginePool.__new__(EnginePool)
    pool._settings_manager = None
    pool._offload_warn_state = {}
    pool._entry_resident_size = lambda e: e.estimated_size
    pool._effective_qwen4_model_settings = lambda _e, s: s
    pool._effective_deepseek_v41_model_settings = lambda _e, s: s
    pool._wake_process_memory_enforcer = lambda **_kw: None
    pool._schedule_failed_load_reclaim = lambda *_a, **_kw: None

    async def _noop_splash(*_a, **_kw):
        return None

    pool._check_splash_launcher = _noop_splash
    pool._distributed_deployment_for_entry = lambda _e: SimpleNamespace(
        tensor_parallel_size=1
    )

    dist_entry = EngineEntry(
        model_id="dsv41-dist",
        model_path=str(tmp_path),
        model_type="vlm",
        estimated_size=1024,
        engine_type="vlm",
        config_model_type="deepseek_v41",
    )
    pool._entries = {"dsv41-dist": dist_entry}

    s_om0 = ModelSettings(loop_adapter=str(exp), loop_depth=2, loopcd_omega=0.0)
    s_om3 = ModelSettings(loop_adapter=str(exp), loop_depth=2, loopcd_omega=0.3)
    assert pool._engine_runtime_signature(
        "dsv41-dist", s_om0
    ) != pool._engine_runtime_signature("dsv41-dist", s_om3)

    with pytest.raises(ModelUnavailableError, match="single-host deepseek_v41"):
        await pool._load_engine("dsv41-dist", runtime_settings=s_om0)


# ── 12. Fourth-pass review follow-up & remaining mutant tests ────────────────


@pytest.mark.asyncio
async def test_vlm_resolve_loop_thinking_falsy_and_none_kwarg():
    """Finding 1 (ca351e8): _resolve_loop_thinking mirrors processing.py and chat/stream_chat handle loop_thinking=None."""
    from omlx.engine.vlm import VLMBatchedEngine

    eng_on = VLMBatchedEngine.__new__(VLMBatchedEngine)
    eng_on._loaded = True
    eng_on._diffusion_family = None
    eng_on._vlm_model = SimpleNamespace(
        config=SimpleNamespace(model_type="deepseek_v41")
    )
    eng_on._enable_thinking = True
    eng_on._engine = SimpleNamespace(_mlx_executor=None)
    eng_on._process_chat_messages = lambda messages, tools, kw: (
        "formatted prompt",
        None,
        None,
        None,
        0,
        None,
    )
    eng_on._inject_specprefill_system_end = lambda *a, **kw: None
    eng_on._generation_prompt_text = lambda *a, **kw: (None, False)
    eng_on._system_prefix_ids = lambda *a, **kw: None

    # processing.py: mode = thinking_mode or ("thinking" if enable_thinking else "chat")
    assert eng_on._resolve_loop_thinking({"enable_thinking": None}) is False
    assert eng_on._resolve_loop_thinking({"enable_thinking": 0}) is False
    assert eng_on._resolve_loop_thinking({"enable_thinking": ""}) is False
    assert (
        eng_on._resolve_loop_thinking(
            {"thinking_mode": "thinking", "enable_thinking": False}
        )
        is True
    )
    assert eng_on._resolve_loop_thinking({"thinking_mode": "chat"}) is False

    eng_default = VLMBatchedEngine.__new__(VLMBatchedEngine)
    eng_default._enable_thinking = None
    assert eng_default._resolve_loop_thinking(None) is True
    assert eng_default._resolve_loop_thinking({"enable_thinking": None}) is False

    captured_gen: dict = {}

    async def fake_generate(**kwargs):
        captured_gen.update(kwargs)
        return SimpleNamespace(text="ok")

    captured_stream: dict = {}

    async def fake_stream_generate(**kwargs):
        captured_stream.update(kwargs)
        yield SimpleNamespace(text="ok")

    eng_on.generate = fake_generate
    eng_on.stream_generate = fake_stream_generate

    msgs = [{"role": "user", "content": "hi"}]
    await eng_on.chat(
        msgs, chat_template_kwargs={"thinking_mode": "chat"}, loop_thinking=None
    )
    assert captured_gen["loop_thinking"] is False

    chunks = []
    async for chunk in eng_on.stream_chat(
        msgs, chat_template_kwargs={"thinking_mode": "chat"}, loop_thinking=None
    ):
        chunks.append(chunk)
    assert len(chunks) == 1
    assert captured_stream["loop_thinking"] is False


def test_loading_load_rejects_bad_loopcd_omega_without_adapter(tmp_path):
    """Finding 2 (ca351e8) + mutant 8: loading.load rejects bad omega, loopcd_ref, and TP cleanly."""
    from omlx.patches.deepseek_v41 import loading

    cfg = _loop_config()
    exp = _write_sushi_export(tmp_path / "load_refuse_exp", cfg)
    ckpt = tmp_path / "ckpt_bad_omega"
    ckpt.mkdir()
    raw_cfg = {
        "model_type": "deepseek_v41",
        "dim": cfg.dim,
        "moe_inter_dim": cfg.moe_inter_dim,
        "n_layers": cfg.n_layers,
        "n_heads": cfg.n_heads,
        "q_lora_rank": cfg.q_lora_rank,
        "head_dim": cfg.head_dim,
        "rope_head_dim": cfg.rope_head_dim,
        "o_groups": cfg.o_groups,
        "o_lora_rank": cfg.o_lora_rank,
        "index_n_heads": cfg.index_n_heads,
        "index_head_dim": cfg.index_head_dim,
        "index_topk": cfg.index_topk,
        "n_routed_experts": cfg.n_routed_experts,
        "num_experts_per_tok": cfg.n_activated_experts,
        "sliding_window": cfg.window_size,
        "compress_ratios": list(cfg.compress_ratios),
        "kv_source_layer_ids": list(cfg.kv_source_layers),
        "index_source_layer_ids": list(cfg.index_source_layers),
        "candidate_source_layer_id": cfg.candidate_source_layer,
        "candidate_block_size": cfg.candidate_block_size,
        "candidate_topk_blocks": cfg.candidate_topk_blocks,
        "vocab_size": cfg.vocab_size,
        "omlx_deepseek_v41": {
            "version": 1,
            "quantized_modules": {},
            "engram_tables": {},
        },
    }
    (ckpt / "config.json").write_text(json.dumps(raw_cfg))
    (ckpt / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {}}))

    for bad_omega in (10**400, None, False):
        with pytest.raises(ValueError, match="require loop_adapter"):
            loading.load(ckpt, loop_adapter=None, loopcd_omega=bad_omega)
    with pytest.raises(ValueError, match="require loop_adapter"):
        loading.load(ckpt, loop_adapter=None, loopcd_ref="first")
    with pytest.raises(ValueError, match="tensor-parallel"):
        loading.load(
            ckpt,
            loop_adapter=str(exp),
            tensor=SimpleNamespace(size=lambda: 2, rank=lambda: 0),
        )


def test_load_export_rejects_invalid_utf8_and_loose_types(tmp_path):
    """Finding 3 (ca351e8): invalid UTF-8 raises LoopError; loose bool/float fields rejected."""
    from omlx.patches.deepseek_v41.loop import LoopError

    cfg = _loop_config()

    # 1. Invalid UTF-8 in loop.json
    d_utf8_json = tmp_path / "bad_utf8_json"
    d_utf8_json.mkdir()
    (d_utf8_json / "loop.json").write_bytes(b"\xff\xfe")
    with pytest.raises(LoopError, match="UTF-8"):
        load_export(d_utf8_json, cfg)

    # 2. Invalid UTF-8 in safetensors header
    d_utf8_st = _write_sushi_export(tmp_path / "bad_utf8_st", cfg)
    bad_hdr = b"\xff\xfe"
    (d_utf8_st / "entry.safetensors").write_bytes(
        struct.pack("<Q", len(bad_hdr)) + bad_hdr + b"\x00" * 16
    )
    with pytest.raises(LoopError, match="UTF-8"):
        load_export(d_utf8_st, cfg)

    # 3. wo_a_groups: False when wo_a target is absent
    et, ct_all, _ = _make_synthetic_weights(cfg, seed=44)
    ct_no_woa = {k: v for k, v in ct_all.items() if ".wo_a." not in k}
    d_bool_grp = tmp_path / "bool_woa_groups"
    d_bool_grp.mkdir()
    entry_sha = _write_safetensors(d_bool_grp / "entry.safetensors", et)
    core_sha = _write_safetensors(
        d_bool_grp / "core" / "adapter.safetensors", ct_no_woa
    )
    no_woa_targets = ["shexp_w1", "shexp_w2", "shexp_w3", "wkv", "wo_b", "wq_a", "wq_b"]
    (d_bool_grp / "core" / "adapter_config.json").write_text(
        json.dumps(
            {
                "format": "exl3-mlx-deepseek-short-text-v1-wide1",
                "activation_mode": "checkpoint",
                "rank": 4,
                "alpha": 8.0,
                "adapter_layers": [6, 7],
                "targets": no_woa_targets,
                "wo_a_groups": False,
                "adapter_sha256": core_sha,
            }
        )
    )
    (d_bool_grp / "loop.json").write_text(
        json.dumps(
            {
                "format": "sushi-dsv41-loop-v1",
                "core": [6, 8],
                "passes": 3,
                "entry_rank": 8,
                "hidden": cfg.dim,
                "hc_mult": cfg.hc_mult,
                "lora_rank": 4,
                "lora_scale": 2.0,
                "lora_round": "trainer",
                "control": False,
                "entry_sha256": entry_sha,
                "adapters": {
                    "core": {
                        "adapter_sha256": core_sha,
                        "layers": [6, 7],
                        "targets": no_woa_targets,
                    }
                },
            }
        )
    )
    with pytest.raises(LoopError, match="wo_a_groups"):
        load_export(d_bool_grp, cfg)

    # 4. Float layers [6.0, 7.0] in loop.json adapters.core.layers
    d_float_layers = _write_sushi_export(tmp_path / "float_layers", cfg)
    meta = json.loads((d_float_layers / "loop.json").read_text())
    meta["adapters"]["core"]["layers"] = [6.0, 7.0]
    (d_float_layers / "loop.json").write_text(json.dumps(meta))
    with pytest.raises(LoopError, match="adapter_layers"):
        load_export(d_float_layers, cfg)


@pytest.mark.asyncio
async def test_runtime_signature_and_model_settings_bad_loop_types(tmp_path):
    """Finding 4 (ca351e8) + mutants 6, 7, 8: bad omega in signature, non-str loop_adapter, ref/force_lm."""
    from omlx.engine_pool import EngineEntry, EnginePool
    from omlx.exceptions import ModelUnavailableError

    pool = EnginePool.__new__(EnginePool)
    pool._settings_manager = None
    pool._entries = {}
    pool._offload_warn_state = {}
    pool._entry_resident_size = lambda e: e.estimated_size
    pool._effective_qwen4_model_settings = lambda _e, s: s
    pool._effective_deepseek_v41_model_settings = lambda _e, s: s
    pool._wake_process_memory_enforcer = lambda **_kw: None
    pool._schedule_failed_load_reclaim = lambda *_a, **_kw: None

    async def _noop_splash(*_a, **_kw):
        return None

    pool._check_splash_launcher = _noop_splash
    pool._distributed_deployment_for_entry = lambda _e: None

    # Bad loopcd_omega in settings.to_dict() never crashes _engine_runtime_signature
    sig_none = pool._engine_runtime_signature(
        "m",
        SimpleNamespace(to_dict=lambda: {"loop_adapter": "/e", "loopcd_omega": None}),
    )
    sig_huge = pool._engine_runtime_signature(
        "m",
        SimpleNamespace(
            to_dict=lambda: {"loop_adapter": "/e", "loopcd_omega": 10**400}
        ),
    )
    assert isinstance(sig_none, tuple) and isinstance(sig_huge, tuple)

    # loopcd_ref changes runtime signature (mutant 6)
    sig_prev = pool._engine_runtime_signature(
        "m",
        SimpleNamespace(to_dict=lambda: {"loop_adapter": "/e", "loopcd_ref": "prev"}),
    )
    sig_first = pool._engine_runtime_signature(
        "m",
        SimpleNamespace(to_dict=lambda: {"loop_adapter": "/e", "loopcd_ref": "first"}),
    )
    assert sig_prev != sig_first

    # Non-string loop_adapter & bare loopcd_ref="first" refused by ModelSettings
    with pytest.raises(ValueError, match="string path"):
        ModelSettings(loop_adapter=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="require loop_adapter"):
        ModelSettings(loopcd_ref="first")

    # EnginePool refuses loop_adapter on deepseek_v41 with force_lm=True (effective_type="batched")
    v41_entry = EngineEntry(
        model_id="dsv41",
        model_path=str(tmp_path),
        model_type="vlm",
        estimated_size=1024,
        engine_type="vlm",
        config_model_type="deepseek_v41",
    )
    pool._entries = {"dsv41": v41_entry}
    with pytest.raises(ModelUnavailableError, match="single-host deepseek_v41"):
        await pool._load_engine(
            "dsv41", force_lm=True, runtime_settings=ModelSettings(loop_adapter="/e")
        )


def test_loop_digest_fold_exp_and_adapter_header_mutants(tmp_path):
    """Kill remaining loop.py mutants: fold exp > 20, adapter header checks, digest fields."""
    from omlx.patches.deepseek_v41.loop import LoopError, _can_fold_power_of_two_scale

    # Mutant 1: abs(exp) > 20 refused for power-of-two folding
    assert (
        _can_fold_power_of_two_scale(float(2**25), mx.array([1.0], mx.float32)) is False
    )

    cfg = _loop_config()
    # Mutant 2: engine_semantics, activation_mode, wo_a_groups mismatch refusals
    d_sem = _write_sushi_export(tmp_path / "bad_sem", cfg)
    ac = json.loads((d_sem / "core" / "adapter_config.json").read_text())
    ac["engine_semantics"] = "wrong-semantics"
    (d_sem / "core" / "adapter_config.json").write_text(json.dumps(ac))
    with pytest.raises(LoopError, match="engine_semantics"):
        load_export(d_sem, cfg)

    d_act = _write_sushi_export(tmp_path / "bad_act", cfg)
    ac = json.loads((d_act / "core" / "adapter_config.json").read_text())
    ac["activation_mode"] = "post_quant"
    (d_act / "core" / "adapter_config.json").write_text(json.dumps(ac))
    with pytest.raises(LoopError, match="activation_mode"):
        load_export(d_act, cfg)

    d_grp = _write_sushi_export(tmp_path / "bad_grp", cfg)
    ac = json.loads((d_grp / "core" / "adapter_config.json").read_text())
    ac["wo_a_groups"] = cfg.o_groups + 1
    (d_grp / "core" / "adapter_config.json").write_text(json.dumps(ac))
    with pytest.raises(LoopError, match="wo_a_groups"):
        load_export(d_grp, cfg)

    # Mutant 3: digest changes when control, lora_scale, or lora_round differ on identical tensors
    et, ct, dt = _make_synthetic_weights(cfg, seed=101)
    p_base = load_export(
        _write_sushi_export(
            tmp_path / "dig_base",
            cfg,
            lora_scale=2.0,
            lora_round="trainer",
            control=False,
            entry_tensors=et,
            core_tensors=ct,
            coda_tensors=dt,
        ),
        cfg,
    )
    p_ctrl = load_export(
        _write_sushi_export(
            tmp_path / "dig_ctrl",
            cfg,
            lora_scale=2.0,
            lora_round="trainer",
            control=True,
            entry_tensors=et,
            core_tensors=ct,
            coda_tensors=dt,
        ),
        cfg,
    )
    p_scale = load_export(
        _write_sushi_export(
            tmp_path / "dig_scale",
            cfg,
            lora_scale=1.5,
            lora_round="trainer",
            control=False,
            entry_tensors=et,
            core_tensors=ct,
            coda_tensors=dt,
        ),
        cfg,
    )
    p_round = load_export(
        _write_sushi_export(
            tmp_path / "dig_round",
            cfg,
            lora_scale=2.0,
            lora_round="sushi",
            control=False,
            entry_tensors=et,
            core_tensors=ct,
            coda_tensors=dt,
        ),
        cfg,
    )
    assert (
        len(
            {
                p_base.spec.digest,
                p_ctrl.spec.digest,
                p_scale.spec.digest,
                p_round.spec.digest,
            }
        )
        == 4
    )


def test_language_extra_cache_ratio_and_ced_skip_clears_extra_rings(tmp_path):
    """Kill remaining language.py mutants: positive compress_ratio on extra pass cache & skip_decoder clearing extra rings."""
    cfg = _loop_config(ced=True)
    exp = _write_sushi_export(tmp_path / "lang_mut", cfg)
    model = LanguageModel(cfg)
    load_reference_weights(model, seed=313)
    model.attach_loop(load_export(exp, cfg, depth=2))

    # Mutant 4: extra pass cache with positive compress_ratio=1 must fail closed
    bad_cache = model.make_cache()
    bad_cache[-1].compress_ratio = 1
    with pytest.raises(ValueError, match="window-only"):
        model(mx.array([[1, 2]]), cache=bad_cache)

    # Mutant 5: CED skip_decoder clears existing slot-1 windows on extra pass rings!
    cache = model.make_cache()
    model(mx.array([[2, 4, 6, 8]]), cache=cache)
    assert cache[10][1] is not None and cache[10][1].shape[1] == 4
    model._omlx_prefill(
        mx.array([[10, 12, 14, 16, 18, 20, 22]]), cache=cache, next_prefill_tokens=7
    )
    assert cache[5].has_pending()
    assert cache[10][1] is not None and cache[10][1].shape[1] == 0
    assert cache[11][1] is not None and cache[11][1].shape[1] == 0


# ── Fused decode with active LoRA, skip_shared MoE, and 429238004 review polish ──


def _build_affine_loop_model(cfg: ModelConfig, seed: int = 5151) -> LanguageModel:
    """Build an affine-quantized LanguageModel passing decode_fused.supported()."""
    model = LanguageModel(cfg)
    load_reference_weights(model, seed=seed, scale=0.03)
    fp32_keys = ("hc_", "attn_sink", "gate.bias", "compressor.")
    retyped = []
    for name, value in tree_flatten(model.parameters()):
        dt = mx.float32 if any(k in name for k in fp32_keys) else mx.bfloat16
        retyped.append((name, value.astype(dt)))
    model.load_weights(retyped, strict=True)
    bits_map = {
        "wq_a": 8,
        "wkv": 4,
        "wq_b": 4,
        "wo_b": 6,
        "w1": 2,
        "w3": 2,
        "w2": 3,
        "shared": 8,
    }
    for layer in model.layers:
        att, ffn = layer.attn, layer.ffn
        for name in ("wq_a", "wkv", "wq_b", "wo_b"):
            b = bits_map[name]
            p, s, bi = mx.quantize(
                getattr(att, name).weight.astype(mx.bfloat16), group_size=64, bits=b
            )
            setattr(
                att,
                name,
                QuantizedProjection(p, s, b, "affine", biases=bi, group_size=64),
            )
        p_woa, s_woa = mx.quantize(
            att.wo_a.weight.astype(mx.bfloat16), group_size=32, bits=8, mode="mxfp8"
        )[:2]
        att.wo_a.weight = mx.dequantize(
            p_woa, s_woa, None, group_size=32, bits=8, mode="mxfp8", dtype=mx.bfloat16
        )
        for name in ("w1", "w2", "w3"):
            be = bits_map[name]
            pe, se, bie = mx.quantize(
                getattr(ffn.experts, name).weight.astype(mx.bfloat16),
                group_size=64,
                bits=be,
            )
            setattr(
                ffn.experts,
                name,
                QuantizedProjection(pe, se, be, "affine", biases=bie, group_size=64),
            )
            bs = bits_map["shared"]
            ps, ss, bis = mx.quantize(
                getattr(ffn.shared_experts, name).weight.astype(mx.bfloat16),
                group_size=64,
                bits=bs,
            )
            setattr(
                ffn.shared_experts,
                name,
                QuantizedProjection(ps, ss, bs, "affine", biases=bis, group_size=64),
            )
    mx.eval(model.parameters())
    return model


def _make_site_adapter(
    cfg: ModelConfig,
    sites: set[str],
    *,
    rank: int = 8,
    scale: float = 2.0,
    rounding: str = "trainer",
    seed: int = 123,
) -> SideAdapter:
    rng = np.random.default_rng(seed)

    def pair2d(in_d: int, out_d: int) -> LoraPair:
        return LoraPair.create(
            mx.array(rng.standard_normal((in_d, rank)).astype(np.float32) * 0.05),
            mx.array(rng.standard_normal((rank, out_d)).astype(np.float32) * 0.05),
            scale,
            rounding,
        )

    q_out = cfg.n_heads * cfg.head_dim
    g_in = q_out // cfg.o_groups
    o_in = cfg.o_groups * cfg.o_lora_rank
    kwargs: dict[str, LoraPair] = {}
    if "q" in sites:
        kwargs["q"] = pair2d(cfg.dim, cfg.q_lora_rank)
    if "kv" in sites:
        kwargs["kv"] = pair2d(cfg.dim, cfg.head_dim)
    if "qb" in sites:
        kwargs["qb"] = pair2d(cfg.q_lora_rank, q_out)
    if "oa" in sites:
        kwargs["oa"] = LoraPair.create(
            mx.array(
                rng.standard_normal((cfg.o_groups, g_in, rank)).astype(np.float32)
                * 0.05
            ),
            mx.array(
                rng.standard_normal((cfg.o_groups, rank, cfg.o_lora_rank)).astype(
                    np.float32
                )
                * 0.05
            ),
            scale,
            rounding,
        )
    if "o" in sites:
        kwargs["o"] = pair2d(o_in, cfg.dim)
    if "sh1" in sites:
        kwargs["sh1"] = pair2d(cfg.dim, cfg.moe_inter_dim)
    if "sh3" in sites:
        kwargs["sh3"] = pair2d(cfg.dim, cfg.moe_inter_dim)
    if "sh2" in sites:
        kwargs["sh2"] = pair2d(cfg.moe_inter_dim, cfg.dim)
    return SideAdapter(**kwargs)


@pytest.mark.skipif(
    mx.default_device() != mx.gpu, reason="fused decode kernels are Metal-only"
)
@pytest.mark.parametrize("fmt", ["mxfp", "affine"])
@pytest.mark.parametrize("tiles", [False, True])
def test_fused_decode_moe_skip_shared_matches_routed_sum(fmt, tiles):
    """skip_shared=True returns exact FP32 routed sum without running the shared expert."""
    from omlx.patches.deepseek_v41 import decode_moe

    cfg = _loop_config(quantized_shapes=True)
    model = (
        _build_quantized_loop_model(cfg, seed=801)
        if fmt == "mxfp"
        else _build_affine_loop_model(cfg, seed=802)
    )
    moe = model.layers[6].ffn
    rng = np.random.default_rng(803)
    x = mx.array(rng.standard_normal((1, 1, cfg.dim)).astype(np.float32)).astype(
        mx.bfloat16
    )
    mx.eval(x)

    if tiles:
        full_out, full_idx, full_w = decode_moe.fused_decode_moe_nb(
            moe, x.reshape(1, -1), cfg, mma=True, skip_shared=False
        )
        routed_fp32, r_idx, r_w = decode_moe.fused_decode_moe_nb(
            moe, x.reshape(1, -1), cfg, mma=True, skip_shared=True
        )
        full_out = full_out.reshape(-1)
        routed_fp32 = routed_fp32.reshape(-1)
    else:
        full_out, full_idx, full_w = decode_moe.fused_decode_moe(
            moe, x, cfg, skip_shared=False
        )
        routed_fp32, r_idx, r_w = decode_moe.fused_decode_moe(
            moe, x, cfg, skip_shared=True
        )
        full_out = full_out.reshape(-1)
        routed_fp32 = routed_fp32.reshape(-1)

    assert routed_fp32.dtype == mx.float32
    assert mx.array_equal(full_idx, r_idx).item()
    assert mx.array_equal(full_w, r_w).item()

    # Recompute shared expert via unfused Expert and verify combine matches full_out
    shared_out = moe.shared_experts(x).reshape(-1)
    combined = (routed_fp32 + shared_out.astype(mx.float32)).astype(mx.bfloat16)
    mx.eval(full_out, combined)
    ref = np.asarray(full_out.astype(mx.float32))
    got = np.asarray(combined.astype(mx.float32))
    rel = float(np.max(np.abs(got - ref)) / max(float(np.max(np.abs(ref))), 1e-6))
    assert rel < 0.02, f"skip_shared combine mismatch: rel={rel}"


@pytest.mark.skipif(
    mx.default_device() != mx.gpu, reason="fused decode kernels are Metal-only"
)
@pytest.mark.parametrize(
    "sites",
    [
        {"q"},
        {"kv"},
        {"q", "kv"},
        {"qb"},
        {"oa"},
        {"o"},
        {"oa", "o"},
        {"q", "kv", "qb", "oa", "o"},  # attention-only -> has_shared=False!
        {"sh1"},
        {"sh3"},
        {"sh1", "sh3"},
        {"sh2"},
        {"sh1", "sh2"},
        {"q", "kv", "qb", "oa", "o", "sh1", "sh3", "sh2"},
    ],
)
@pytest.mark.parametrize("rounding", ["trainer", "sushi"])
def test_fused_decode_block_with_adapter_matches_unfused_every_site(
    monkeypatch, sites, rounding
):
    """Fused decode_block runs with every LoRA site subset and matches unfused Block."""
    from omlx.patches.deepseek_v41 import decode_moe

    cfg = _loop_config(quantized_shapes=True)
    model = _build_quantized_loop_model(cfg, seed=811)
    blk = model.layers[6]
    assert decode_fused.supported(blk, cfg)
    adapter = _make_site_adapter(
        cfg, sites, rank=8, scale=1.5 if rounding == "sushi" else 2.0, rounding=rounding
    )

    # Prefill to populate window + compressed caches
    c_unfused = model.make_cache()
    c_fused = model.make_cache()
    c_base = model.make_cache()
    prompt = mx.array([[3, 5, 7, 11, 13, 17, 19]])
    for c in (c_unfused, c_fused, c_base):
        mx.eval(model(prompt, cache=c))

    rng = np.random.default_rng(812)
    h = mx.array(
        rng.standard_normal((1, 1, cfg.hc_mult, cfg.dim)).astype(np.float32) * 0.5
    ).astype(mx.bfloat16)
    pre = mx.array(rng.uniform(0.1, 0.5, (1, 1, cfg.hc_mult)).astype(np.float32))
    shared_u = {
        "kv": c_unfused[5][2],
        "index_k": c_unfused[5][3],
        "idx": mx.array([[[0, 1, 2]]], mx.int32),
        "candidates": mx.array([[[0, 1]]], mx.int32),
    }
    shared_f = {
        "kv": c_fused[5][2],
        "index_k": c_fused[5][3],
        "idx": mx.array([[[0, 1, 2]]], mx.int32),
        "candidates": mx.array([[[0, 1]]], mx.int32),
    }
    shared_b = {
        "kv": c_base[5][2],
        "index_k": c_base[5][3],
        "idx": mx.array([[[0, 1, 2]]], mx.int32),
        "candidates": mx.array([[[0, 1]]], mx.int32),
    }

    # Unfused reference (force decode_fused.supported -> False)
    real_supported = decode_fused.supported
    monkeypatch.setattr(decode_fused, "supported", lambda *a, **kw: False)
    h_ref, fp_ref = blk(h, pre, c_unfused[6], shared_u, 7, None, adapter=adapter)
    mx.eval(h_ref, fp_ref)
    monkeypatch.setattr(decode_fused, "supported", real_supported)

    # Track fused decode_block & skip_shared calls
    calls = {"decode_block": 0, "skip_shared": []}
    real_db = decode_fused.decode_block
    real_moe = decode_moe.fused_decode_moe

    def counted_db(*args, **kwargs):
        calls["decode_block"] += 1
        return real_db(*args, **kwargs)

    def counted_moe(*args, **kwargs):
        calls["skip_shared"].append(bool(kwargs.get("skip_shared", False)))
        return real_moe(*args, **kwargs)

    monkeypatch.setattr(decode_fused, "decode_block", counted_db)
    monkeypatch.setattr(decode_moe, "fused_decode_moe", counted_moe)

    h_got, fp_got = blk(h, pre, c_fused[6], shared_f, 7, None, adapter=adapter)
    mx.eval(h_got, fp_got)

    assert calls["decode_block"] == 1, "Block.__call__ bailed out of decode_fused!"
    assert calls["skip_shared"] == [adapter.has_shared]

    # Compare vs unfused Block output
    ref_np = np.asarray(h_ref.astype(mx.float32))
    got_np = np.asarray(h_got.astype(mx.float32))
    rel = float(
        np.max(np.abs(got_np - ref_np)) / max(float(np.max(np.abs(ref_np))), 1e-6)
    )
    assert rel < 0.03, f"sites={sorted(sites)} rounding={rounding}: rel={rel}"

    # Verify adapter actually changed the fused output vs adapter=None
    h_base, _ = blk(h, pre, c_base[6], shared_b, 7, None, adapter=None)
    mx.eval(h_base)
    assert not mx.array_equal(
        h_got, h_base
    ).item(), f"site {sites} had no effect on fused output"


@pytest.mark.skipif(
    mx.default_device() != mx.gpu, reason="fused decode kernels are Metal-only"
)
@pytest.mark.parametrize("fmt", ["mxfp", "affine"])
@pytest.mark.parametrize("tiles", [False, True])
def test_fused_decode_block_with_adapter_affine_and_tiles(monkeypatch, fmt, tiles):
    """Fused decode_block with full 8-site adapter works for both MXFP/Affine and tiles=False/True."""
    cfg = _loop_config(quantized_shapes=True)
    model = (
        _build_quantized_loop_model(cfg, seed=821)
        if fmt == "mxfp"
        else _build_affine_loop_model(cfg, seed=822)
    )
    blk = model.layers[6]
    if tiles:
        object.__setattr__(blk, "_omlx_verify_exact", True)
    assert decode_fused.supported(blk, cfg)
    all_sites = {"q", "kv", "qb", "oa", "o", "sh1", "sh3", "sh2"}
    adapter = _make_site_adapter(cfg, all_sites, rank=20, scale=2.0, rounding="trainer")

    c_u, c_f = model.make_cache(), model.make_cache()
    prompt = mx.array([[3, 5, 7, 11, 13, 17, 19]])
    mx.eval(model(prompt, cache=c_u), model(prompt, cache=c_f))

    rng = np.random.default_rng(823)
    h = mx.array(
        rng.standard_normal((1, 1, cfg.hc_mult, cfg.dim)).astype(np.float32) * 0.5
    ).astype(mx.bfloat16)
    pre = mx.array(rng.uniform(0.1, 0.5, (1, 1, cfg.hc_mult)).astype(np.float32))
    su = {
        "kv": c_u[5][2],
        "index_k": c_u[5][3],
        "idx": mx.array([[[0, 1, 2]]], mx.int32),
        "candidates": mx.array([[[0, 1]]], mx.int32),
    }
    sf = {
        "kv": c_f[5][2],
        "index_k": c_f[5][3],
        "idx": mx.array([[[0, 1, 2]]], mx.int32),
        "candidates": mx.array([[[0, 1]]], mx.int32),
    }

    real_sup = decode_fused.supported
    monkeypatch.setattr(decode_fused, "supported", lambda *a, **kw: False)
    h_ref, _ = blk(h, pre, c_u[6], su, 7, None, adapter=adapter)
    mx.eval(h_ref)
    monkeypatch.setattr(decode_fused, "supported", real_sup)

    calls = {"decode_block": 0}
    real_db = decode_fused.decode_block

    def counted_db(*args, **kwargs):
        calls["decode_block"] += 1
        return real_db(*args, **kwargs)

    monkeypatch.setattr(decode_fused, "decode_block", counted_db)

    h_got, _ = blk(h, pre, c_f[6], sf, 7, None, adapter=adapter)
    mx.eval(h_got)
    assert (
        calls["decode_block"] == 1
    ), "affine/tiles adapted block bailed out of decode_fused!"
    ref_np = np.asarray(h_ref.astype(mx.float32))
    got_np = np.asarray(h_got.astype(mx.float32))
    rel = float(
        np.max(np.abs(got_np - ref_np)) / max(float(np.max(np.abs(ref_np))), 1e-6)
    )
    assert rel < 0.05, f"fmt={fmt} tiles={tiles}: rel={rel}"


@pytest.mark.skipif(
    mx.default_device() != mx.gpu, reason="fused decode kernels are Metal-only"
)
def test_fused_decode_loop_end_to_end_uses_fused_all_visits(tmp_path, monkeypatch):
    """End-to-end looped decode uses decode_fused.decode_block on ALL visits (including adapted core & coda)."""
    from omlx.patches.deepseek_v41.language import Block

    cfg = _loop_config(quantized_shapes=True)
    exp = _write_sushi_export(tmp_path / "fused_e2e", cfg)
    model = _build_quantized_loop_model(cfg, seed=831)
    assert all(decode_fused.supported(layer, cfg) for layer in model.layers)
    plan = load_export(exp, cfg, depth=2, cd_omega=0.3, cd_ref="prev")
    model.attach_loop(plan)

    calls = {"fused": 0}
    real_db = decode_fused.decode_block

    def counted_db(*args, **kwargs):
        calls["fused"] += 1
        return real_db(*args, **kwargs)

    monkeypatch.setattr(decode_fused, "decode_block", counted_db)

    prompt = mx.array([[3, 5, 7, 11, 13, 17]])
    c_fused = model.make_cache()
    mx.eval(model(prompt, cache=c_fused))

    # Decode 3 tokens; 10 layers + 2 extra core visits = 12 visits/token -> 36 fused calls
    for tok in (21, 23, 25):
        out = model(mx.array([[tok]]), cache=c_fused)
        mx.eval(out)
        assert bool(mx.all(mx.isfinite(out)).item())
    assert calls["fused"] == 3 * 12

    # Layer-by-layer fused vs unfused parity on an active loop step
    c_u = model.make_cache()
    c_f = model.make_cache()
    mx.eval(model(prompt, cache=c_u), model(prompt, cache=c_f))
    real_sup = decode_fused.supported
    fused_on = [False]
    monkeypatch.setattr(
        decode_fused, "supported", lambda layer, c: fused_on[0] and real_sup(layer, c)
    )
    unfused_rec, worst = [], 0.0
    real_block_call = Block.__call__

    def layer_by_layer(self, h, pre, *args, **kwargs):
        nonlocal worst
        if not fused_on[0]:
            res = real_block_call(self, h, pre, *args, **kwargs)
            unfused_rec.append((h, pre, res))
            return res
        h0, pre0, (expected, _) = unfused_rec.pop(0)
        out = real_block_call(self, h0, pre0, *args, **kwargs)
        ref = np.asarray(expected.astype(mx.float32))
        got = np.asarray(out[0].astype(mx.float32))
        worst = max(
            worst, float(np.abs(got - ref).max() / max(float(np.abs(ref).max()), 1e-6))
        )
        return out

    monkeypatch.setattr(Block, "__call__", layer_by_layer)
    for tok in (21, 23, 25):
        for fused_on[0], cache in ((False, c_u), (True, c_f)):
            mx.eval(model(mx.array([[tok]]), cache=cache))
        assert not unfused_rec
    assert worst < 0.03, worst


@pytest.mark.skipif(
    mx.default_device() != mx.gpu, reason="Metal LoRA decode helpers require GPU"
)
@pytest.mark.parametrize("rounding", ["trainer", "sushi"])
@pytest.mark.parametrize("scale", [2.0, 1.5])
@pytest.mark.parametrize("rank", [8, 16, 40])
def test_metal_lora_decode_helpers_parity(rounding, scale, rank):
    """Metal fused LoRA decode helpers match MLX reference across ranks, scales, and rounding."""
    from omlx.patches.deepseek_v41.activation import rope_activation
    from omlx.patches.deepseek_v41.loop import (
        lora_decode_add_fp32,
        lora_decode_grouped_aq,
        lora_decode_pair,
        lora_decode_rope,
        lora_decode_single,
        lora_decode_swiglu_aq,
    )
    from omlx.patches.deepseek_v41.quantization import quantize_activation

    rng = np.random.default_rng(900 + rank)
    dim, d1, d2, hd, rd, og, gin, ol, inter = 512, 256, 128, 256, 64, 4, 256, 128, 256
    nq = 2 * hd

    def bf16(shape):
        return mx.array(rng.standard_normal(shape).astype(np.float32)).astype(
            mx.bfloat16
        )

    def pair(i, o):
        return LoraPair.create(
            mx.array(rng.standard_normal((i, rank)).astype(np.float32) * 0.03),
            mx.array(rng.standard_normal((rank, o)).astype(np.float32) * 0.03),
            scale,
            rounding,
        )

    x, y1, y2 = bf16((dim,)), bf16((d1,)), bf16((d2,))
    p1, p2 = pair(dim, d1), pair(dim, d2)
    # 1. Single
    got_s = lora_decode_single(x, y1, p1)
    ref_s = apply_lora(x.reshape(1, dim), y1.reshape(1, d1), p1).reshape(-1)
    mx.eval(got_s, ref_s)
    np.testing.assert_allclose(
        np.asarray(got_s.astype(mx.float32)),
        np.asarray(ref_s.astype(mx.float32)),
        rtol=2e-2,
        atol=2e-2,
    )

    # 2. Pair (both, left-only, right-only)
    g1, g2 = lora_decode_pair(x, y1, p1, y2, p2)
    r2 = apply_lora(x.reshape(1, dim), y2.reshape(1, d2), p2).reshape(-1)
    mx.eval(g1, g2, r2)
    np.testing.assert_allclose(
        np.asarray(g1.astype(mx.float32)),
        np.asarray(ref_s.astype(mx.float32)),
        rtol=2e-2,
        atol=2e-2,
    )
    np.testing.assert_allclose(
        np.asarray(g2.astype(mx.float32)),
        np.asarray(r2.astype(mx.float32)),
        rtol=2e-2,
        atol=2e-2,
    )
    g1_only, g2_pass = lora_decode_pair(x, y1, p1, y2, None)
    assert mx.array_equal(g2_pass, y2).item()
    g1_pass, g2_only = lora_decode_pair(x, y1, None, y2, p2)
    assert mx.array_equal(g1_pass, y1).item()

    # 3. RoPE fused
    qr, yqb = bf16((d1,)), bf16((nq,))
    pqb = pair(d1, nq)
    cos = mx.array(np.cos(rng.uniform(-3, 3, (rd // 2,))).astype(np.float32))
    sin = mx.array(np.sin(rng.uniform(-3, 3, (rd // 2,))).astype(np.float32))
    got_r = lora_decode_rope(qr, yqb, pqb, cos, sin, hd, rd)
    ref_qb = apply_lora(qr.reshape(1, d1), yqb.reshape(1, nq), pqb)
    ref_r = rope_activation(ref_qb.reshape(1, 1, 2, hd), cos[None], sin[None]).reshape(
        -1
    )
    mx.eval(got_r, ref_r)
    np.testing.assert_allclose(
        np.asarray(got_r.astype(mx.float32)),
        np.asarray(ref_r.astype(mx.float32)),
        rtol=2e-2,
        atol=2e-2,
    )

    # 4. Grouped wo_a + act_quant (both fp32 and bf16 aq_dtype)
    xo, yo = bf16((og * gin,)), bf16((og * ol,))
    poa = LoraPair.create(
        mx.array(rng.standard_normal((og, gin, rank)).astype(np.float32) * 0.03),
        mx.array(rng.standard_normal((og, rank, ol)).astype(np.float32) * 0.03),
        scale,
        rounding,
    )
    for aq_dt in (mx.float32, mx.bfloat16):
        y_raw, yq = lora_decode_grouped_aq(xo, yo, poa, aq_dt)
        ref_y = apply_lora(
            xo.reshape(1, 1, og, gin), yo.reshape(1, 1, og, ol), poa
        ).reshape(-1)
        ref_yq = quantize_activation(ref_y.reshape(1, -1)).reshape(-1).astype(aq_dt)
        mx.eval(y_raw, yq, ref_y, ref_yq)
        assert y_raw.dtype == mx.bfloat16 and yq.dtype == aq_dt
        np.testing.assert_allclose(
            np.asarray(y_raw.astype(mx.float32)),
            np.asarray(ref_y.astype(mx.float32)),
            rtol=2e-2,
            atol=2e-2,
        )
        np.testing.assert_allclose(
            np.asarray(yq.astype(mx.float32)),
            np.asarray(ref_yq.astype(mx.float32)),
            rtol=0.1,
            atol=0.1,
        )

    # 5. SwiGLU + act_quant (all 4 combinations of sh1/sh3 presence)
    gb, ub = bf16((inter,)), bf16((inter,))
    psh1, psh3 = pair(dim, inter), pair(dim, inter)
    for s1, s3 in ((psh1, psh3), (psh1, None), (None, psh3), (None, None)):
        mid_g, midq_g = lora_decode_swiglu_aq(x, gb, ub, s1, s3, 7.0, mx.float32)
        g_ref = (
            apply_lora(x.reshape(1, dim), gb.reshape(1, inter), s1).reshape(-1)
            if s1
            else gb
        )
        u_ref = (
            apply_lora(x.reshape(1, dim), ub.reshape(1, inter), s3).reshape(-1)
            if s3
            else ub
        )
        gf = mx.minimum(g_ref.astype(mx.float32), 7.0)
        uf = mx.clip(u_ref.astype(mx.float32), -7.0, 7.0)
        mid_ref = (
            (mx.nn.silu(gf) * uf).astype(mx.bfloat16)
            if hasattr(mx, "nn")
            else (gf * mx.sigmoid(gf) * uf).astype(mx.bfloat16)
        )
        midq_ref = (
            quantize_activation(mid_ref.reshape(1, -1)).reshape(-1).astype(mx.float32)
        )
        mx.eval(mid_g, midq_g, mid_ref, midq_ref)
        assert mid_g.dtype == mx.bfloat16 and midq_g.dtype == mx.float32
        np.testing.assert_allclose(
            np.asarray(mid_g.astype(mx.float32)),
            np.asarray(mid_ref.astype(mx.float32)),
            rtol=3e-2,
            atol=3e-2,
        )
        np.testing.assert_allclose(
            np.asarray(midq_g.astype(mx.float32)),
            np.asarray(midq_ref.astype(mx.float32)),
            rtol=0.1,
            atol=0.1,
        )
        # Verify act_quant actually ran (not raw mid_g pass-through)
        assert not mx.array_equal(
            midq_g, mid_g.astype(mx.float32)
        ).item(), "midq must be FP8 act-quantized, not raw mid"

    # 6. sh2 + fused FP32 routed add
    mid_in, sh_b = bf16((inter,)), bf16((dim,))
    psh2 = pair(inter, dim)
    routed_fp32 = mx.array(rng.standard_normal((dim,)).astype(np.float32))
    got_add = lora_decode_add_fp32(mid_in, sh_b, psh2, routed_fp32)
    ref_sh = apply_lora(mid_in.reshape(1, inter), sh_b.reshape(1, dim), psh2).reshape(
        -1
    )
    ref_add = (routed_fp32 + ref_sh.astype(mx.float32)).astype(mx.bfloat16)
    mx.eval(got_add, ref_add)
    np.testing.assert_allclose(
        np.asarray(got_add.astype(mx.float32)),
        np.asarray(ref_add.astype(mx.float32)),
        rtol=2e-2,
        atol=2e-2,
    )


def test_vlm_start_forwards_raw_loopcd_settings(tmp_path, monkeypatch):
    """429238004 Review Finding 1 (LOW): VLMBatchedEngine.start forwards raw loopcd_omega / loopcd_ref."""
    import asyncio

    from omlx.engine.vlm import VLMBatchedEngine
    from omlx.patches.deepseek_v41 import loading as v41_loading

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "deepseek_v41"}))
    eng = VLMBatchedEngine.__new__(VLMBatchedEngine)
    eng._loaded = False
    eng._model_name = str(tmp_path)
    eng._trust_remote_code = False
    eng._model_settings = SimpleNamespace(
        loop_adapter="/e",
        loop_depth=2,
        loopcd_omega=True,
        loopcd_ref=123,
    )
    captured = {}

    def fake_load(*args, **kwargs):
        captured.update(kwargs)
        raise RuntimeError("stop")

    monkeypatch.setattr(v41_loading, "load", fake_load)
    with pytest.raises(RuntimeError, match="stop"):
        asyncio.run(eng.start())
    assert captured["loopcd_omega"] is True
    assert captured["loopcd_ref"] == 123


def test_loop_adapter_resident_bytes_non_path_returns_zero():
    """429238004 Review Finding 2 (LOW): non-pathlike inputs return 0 instead of raising TypeError."""
    assert loop_adapter_resident_bytes(123) == 0  # type: ignore[arg-type]
    assert loop_adapter_resident_bytes(None) == 0  # type: ignore[arg-type]


def test_load_and_load_export_refuse_non_path_loop_adapter(tmp_path):
    """429238004 Review Finding 3 (LOW): non-pathlike loop_adapter raises LoopError / ValueError."""
    from omlx.patches.deepseek_v41 import loading
    from omlx.patches.deepseek_v41.loop import LoopError

    cfg = _loop_config()
    with pytest.raises(LoopError):
        load_export(123, cfg)  # type: ignore[arg-type]
    with pytest.raises(LoopError):
        load_export(None, cfg)  # type: ignore[arg-type]

    ckpt = tmp_path / "ckpt_non_path"
    ckpt.mkdir()
    raw_cfg = {
        "model_type": "deepseek_v41",
        "dim": cfg.dim,
        "moe_inter_dim": cfg.moe_inter_dim,
        "n_layers": cfg.n_layers,
        "n_heads": cfg.n_heads,
        "q_lora_rank": cfg.q_lora_rank,
        "head_dim": cfg.head_dim,
        "rope_head_dim": cfg.rope_head_dim,
        "o_groups": cfg.o_groups,
        "o_lora_rank": cfg.o_lora_rank,
        "index_n_heads": cfg.index_n_heads,
        "index_head_dim": cfg.index_head_dim,
        "index_topk": cfg.index_topk,
        "n_routed_experts": cfg.n_routed_experts,
        "num_experts_per_tok": cfg.n_activated_experts,
        "sliding_window": cfg.window_size,
        "compress_ratios": list(cfg.compress_ratios),
        "kv_source_layer_ids": list(cfg.kv_source_layers),
        "index_source_layer_ids": list(cfg.index_source_layers),
        "candidate_source_layer_id": cfg.candidate_source_layer,
        "candidate_block_size": cfg.candidate_block_size,
        "candidate_topk_blocks": cfg.candidate_topk_blocks,
        "vocab_size": cfg.vocab_size,
        "omlx_deepseek_v41": {
            "version": 1,
            "quantized_modules": {},
            "engram_tables": {},
        },
    }
    (ckpt / "config.json").write_text(json.dumps(raw_cfg))
    (ckpt / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {}}))

    for bad_adapter in (False, 123):
        with pytest.raises(ValueError, match="loop_adapter must be a path"):
            loading.load(ckpt, loop_adapter=bad_adapter)  # type: ignore[arg-type]


def test_entry_weights_eval_now_false_and_429238004_mutants(tmp_path):
    """Test EntryWeights.create(eval_now=False) + kill surviving mutants from 429238004 review."""
    from omlx.patches.deepseek_v41.loop import (
        ADAPTER_FORMAT_BASE,
        LoopError,
        _is_power_of_two_fold_scale,
    )
    from omlx.scheduler import Scheduler

    # EntryWeights.create(..., eval_now=False)
    ew = EntryWeights.create(
        mx.ones((4, 32), mx.float32) * 0.1,
        mx.ones((4, 32), mx.float32) * 0.1,
        mx.zeros((64, 4), mx.float32),
        mx.zeros((4, 32), mx.float32),
        eval_now=False,
    )
    mx.eval(ew.gs, ew.gm, ew.a, ew.b, ew.tanh_gs)
    assert not ew.is_zero and ew.tanh_gs is not None

    # Mutant 1: negative large exponent 2**-25 must NOT fold
    assert _is_power_of_two_fold_scale(2.0**-25) is False
    assert _is_power_of_two_fold_scale(2.0**-10) is True

    # Mutant 2: base adapter format declaring "targets" raises LoopError
    cfg = _loop_config()
    exp_base = _write_sushi_export(tmp_path / "base_with_targets", cfg)
    core_cfg_path = exp_base / "core" / "adapter_config.json"
    core_cfg = json.loads(core_cfg_path.read_text())
    core_cfg["format"] = ADAPTER_FORMAT_BASE
    core_cfg["targets"] = ["wq_a", "wo_b"]
    core_cfg_path.write_text(json.dumps(core_cfg))
    with pytest.raises(LoopError, match="must not declare targets"):
        load_export(exp_base, cfg)

    # Mutant 3: unknown key in loop.json["adapters"] raises LoopError
    exp_unk = _write_sushi_export(tmp_path / "unknown_role", cfg)
    lj = json.loads((exp_unk / "loop.json").read_text())
    lj["adapters"]["extra_role"] = {}
    (exp_unk / "loop.json").write_text(json.dumps(lj))
    with pytest.raises(LoopError, match="unknown adapter roles"):
        load_export(exp_unk, cfg)

    # Mutant 4: attach_loop(None) detaches cleanly
    exp_ok = _write_sushi_export(tmp_path / "ok_detach", cfg)
    model = LanguageModel(cfg)
    load_reference_weights(model, seed=414)
    model.attach_loop(load_export(exp_ok, cfg, depth=2, cd_omega=0.3))
    assert model._loop_plan is not None and model._omlx_loop_revision is not None
    model.attach_loop(None)
    assert model._loop_plan is None
    assert model._loop_visits is None
    assert model._omlx_loop_revision is None

    # Mutant 5: list/tuple loop_thinking kwarg in _forward
    model.attach_loop(load_export(exp_ok, cfg, depth=2, cd_omega=0.3))
    c_batch = [
        type(a).merge([a, b]) for a, b in zip(model.make_cache(), model.make_cache())
    ]
    out_batch = model(
        mx.array([[3, 5], [3, 5]]), cache=c_batch, loop_thinking=[True, False]
    )
    mx.eval(out_batch)
    assert not mx.array_equal(out_batch[0], out_batch[1]).item()

    # Mutant 6: 1-token _do_external_prefill tags _loop_thinking on cache
    vlm_model = Model(cfg)
    vlm_model.language_model.attach_loop(
        load_export(exp_ok, cfg, depth=2, cd_omega=0.3)
    )
    adapter = VLMModelAdapter(vlm_model)
    sched = Scheduler.__new__(Scheduler)
    sched.model = adapter
    sched.config = SimpleNamespace()
    sched._turboquant_kv_bits = None
    sched._dflash_model = None
    req = Request(
        request_id="r1tok",
        prompt="hi",
        sampling_params=SamplingParams(max_tokens=4),
        loop_thinking=False,
    )
    req.prompt_token_ids = [7]
    cache_1tok, rem_toks = sched._do_external_prefill(req, [7], None)
    assert rem_toks == [7]
    assert getattr(cache_1tok[0], "_loop_thinking", True) is False


def test_lora_decode_rope_fallback_cpu_and_small_dims():
    """Review Finding 1 (HIGH): lora_decode_rope fallback works on CPU and non-mult32/small head_dim."""
    from omlx.patches.deepseek_v41.language import _rope_apply
    from omlx.patches.deepseek_v41.loop import lora_decode_rope

    rng = np.random.default_rng(1601)
    k, rank, head_dim, rope_head_dim, dout = 16, 4, 16, 4, 16
    x = mx.array(rng.standard_normal((k,)).astype(np.float32)).astype(mx.bfloat16)
    y = mx.array(rng.standard_normal((dout,)).astype(np.float32)).astype(mx.bfloat16)
    pair = LoraPair.create(
        mx.array(rng.standard_normal((k, rank)).astype(np.float32) * 0.05),
        mx.array(rng.standard_normal((rank, dout)).astype(np.float32) * 0.05),
        2.0,
        "trainer",
    )
    angles = rng.uniform(-2.0, 2.0, (rope_head_dim // 2,)).astype(np.float32)
    cos = mx.array(np.cos(angles))
    sin = mx.array(np.sin(angles))
    mx.eval(x, y, cos, sin)

    ref_qb = apply_lora(x.reshape(1, k), y.reshape(1, dout), pair)
    ref_rope = _rope_apply(
        ref_qb.reshape(1, 1, dout // head_dim, head_dim),
        cos.reshape(1, rope_head_dim // 2),
        sin.reshape(1, rope_head_dim // 2),
        False,
    ).reshape(-1)
    mx.eval(ref_rope)

    # (a) GPU fallback (dout=16 not divisible by 32)
    got_gpu = lora_decode_rope(x, y, pair, cos, sin, head_dim, rope_head_dim)
    mx.eval(got_gpu)
    assert mx.array_equal(got_gpu, ref_rope).item()

    # (b) CPU device fallback (must never call Metal-only rope_activation)
    prev_dev = mx.default_device()
    try:
        mx.set_default_device(mx.cpu)
        got_cpu = lora_decode_rope(x, y, pair, cos, sin, head_dim, rope_head_dim)
        mx.eval(got_cpu)
        assert mx.array_equal(got_cpu, ref_rope).item()
        # (c) rope_head_dim == 0 returns unrotated LoRA output
        got_rd0 = lora_decode_rope(
            x,
            y,
            pair,
            mx.zeros((0,), mx.float32),
            mx.zeros((0,), mx.float32),
            head_dim,
            0,
        )
        mx.eval(got_rd0)
        assert mx.array_equal(got_rd0, ref_qb.reshape(-1)).item()
    finally:
        mx.set_default_device(prev_dev)


@pytest.mark.skipif(
    mx.default_device() != mx.gpu, reason="Metal kernel compile check is GPU-only"
)
def test_lora_decode_single_and_add_fp32_non_mult32_dout():
    """Review Finding 2 (MEDIUM): MODE=0 and MODE=3 Metal kernels compile/run for dout % 32 != 0."""
    from omlx.patches.deepseek_v41.loop import lora_decode_add_fp32, lora_decode_single

    rng = np.random.default_rng(1602)
    k, dout, rank = 64, 16, 4
    x = mx.array(rng.standard_normal((k,)).astype(np.float32)).astype(mx.bfloat16)
    y = mx.array(rng.standard_normal((dout,)).astype(np.float32)).astype(mx.bfloat16)
    routed = mx.array(rng.standard_normal((dout,)).astype(np.float32))
    pair = LoraPair.create(
        mx.array(rng.standard_normal((k, rank)).astype(np.float32) * 0.05),
        mx.array(rng.standard_normal((rank, dout)).astype(np.float32) * 0.05),
        1.5,
        "trainer",
    )
    got_s = lora_decode_single(x, y, pair)
    ref_s = apply_lora(x.reshape(1, k), y.reshape(1, dout), pair).reshape(-1)
    got_add = lora_decode_add_fp32(x, y, pair, routed)
    ref_add = (routed + ref_s.astype(mx.float32)).astype(mx.bfloat16)
    mx.eval(got_s, ref_s, got_add, ref_add)
    np.testing.assert_allclose(
        np.asarray(got_s.astype(mx.float32)),
        np.asarray(ref_s.astype(mx.float32)),
        rtol=2e-2,
        atol=2e-2,
    )
    np.testing.assert_allclose(
        np.asarray(got_add.astype(mx.float32)),
        np.asarray(ref_add.astype(mx.float32)),
        rtol=2e-2,
        atol=2e-2,
    )


def test_lora_decode_fallbacks_aq_dtype_float32_and_empty():
    """Review Finding 3 (MEDIUM): aq_dtype=float16 fallback, float32/negative-limit swiglu, empty dout=0."""
    from omlx.patches.deepseek_v41.loop import (
        lora_decode_add_fp32,
        lora_decode_grouped_aq,
        lora_decode_pair,
        lora_decode_rope,
        lora_decode_single,
        lora_decode_swiglu_aq,
    )

    rng = np.random.default_rng(1603)
    # (a) aq_dtype=mx.float16 must cleanly fall back instead of failing Metal compile
    xo = mx.array(rng.standard_normal((2 * 32,)).astype(np.float32)).astype(mx.bfloat16)
    yo = mx.array(rng.standard_normal((2 * 32,)).astype(np.float32)).astype(mx.bfloat16)
    poa = LoraPair.create(
        mx.array(rng.standard_normal((2, 32, 4)).astype(np.float32) * 0.05),
        mx.array(rng.standard_normal((2, 4, 32)).astype(np.float32) * 0.05),
        1.0,
        "trainer",
    )
    y_raw, yq = lora_decode_grouped_aq(xo, yo, poa, mx.float16)
    mx.eval(y_raw, yq)
    assert y_raw.dtype == mx.bfloat16 and yq.dtype == mx.float16 and yq.shape == (64,)

    x = mx.array(rng.standard_normal((32,)).astype(np.float32)).astype(mx.bfloat16)
    gb = mx.array(rng.standard_normal((32,)).astype(np.float32)).astype(mx.bfloat16)
    ub = mx.array(rng.standard_normal((32,)).astype(np.float32)).astype(mx.bfloat16)
    p32 = LoraPair.create(
        mx.array(rng.standard_normal((32, 4)).astype(np.float32) * 0.05),
        mx.array(rng.standard_normal((4, 32)).astype(np.float32) * 0.05),
        1.0,
        "trainer",
    )
    m_f16, mq_f16 = lora_decode_swiglu_aq(x, gb, ub, p32, p32, 7.0, mx.float16)
    mx.eval(m_f16, mq_f16)
    assert m_f16.dtype == mx.bfloat16 and mq_f16.dtype == mx.float16

    # (b) float32 swiglu fallback preserves float32, ignores negative limit, clamps positive limit
    x_f32 = mx.zeros((32,), mx.float32)
    g_big = mx.full((32,), 6.0, mx.float32)
    u_big = mx.full((32,), 6.0, mx.float32)
    mid_neg, mq_neg = lora_decode_swiglu_aq(
        x_f32, g_big, u_big, None, None, -1.0, mx.float32
    )
    mid_pos, mq_pos = lora_decode_swiglu_aq(
        x_f32, g_big, u_big, None, None, 1.0, mx.float32
    )
    mx.eval(mid_neg, mq_neg, mid_pos, mq_pos)
    assert mid_neg.dtype == mx.float32 and mid_pos.dtype == mx.float32
    expected_unclamped = float(6.0 * (1.0 / (1.0 + math.exp(-6.0))) * 6.0)
    expected_clamped = float(1.0 * (1.0 / (1.0 + math.exp(-1.0))) * 1.0)
    np.testing.assert_allclose(
        np.asarray(mid_neg), expected_unclamped, rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        np.asarray(mid_pos), expected_clamped, rtol=1e-5, atol=1e-5
    )

    # (c) Empty dout=0 across all lora_decode_* helpers + non-fp32 cos/sin on lora_decode_rope
    p_empty = LoraPair.create(
        mx.zeros((32, 4), mx.float32), mx.zeros((4, 0), mx.float32), 1.0, "trainer"
    )
    y0 = mx.zeros((0,), mx.bfloat16)
    r0 = mx.zeros((0,), mx.float32)
    assert lora_decode_single(x, y0, p_empty).shape == (0,)
    o1, o2 = lora_decode_pair(x, y0, p_empty, y0, p_empty)
    assert o1.shape == (0,) and o2.shape == (0,)
    # lora_decode_pair with both None returns inputs unchanged
    p1_n, p2_n = lora_decode_pair(x, gb, None, ub, None)
    assert p1_n is gb and p2_n is ub
    assert lora_decode_rope(x, y0, p_empty, r0, r0, 16, 4).shape == (0,)
    assert lora_decode_add_fp32(x, y0, p_empty, r0).shape == (0,)
    # Empty inter=0 on lora_decode_swiglu_aq
    m0, mq0 = lora_decode_swiglu_aq(x, y0, y0, None, None, 7.0, mx.float32)
    assert m0.shape == (0,) and mq0.shape == (0,) and mq0.dtype == mx.float32
    p_grp_empty = LoraPair.create(
        mx.zeros((2, 32, 4), mx.float32),
        mx.zeros((2, 4, 0), mx.float32),
        1.0,
        "trainer",
    )
    gr, gq = lora_decode_grouped_aq(xo, y0, p_grp_empty, mx.float32)
    assert gr.shape == (0,) and gq.shape == (0,)
    # Non-fp32 cos/sin falls back cleanly
    cos_bf = mx.ones((2,), mx.bfloat16)
    sin_bf = mx.zeros((2,), mx.bfloat16)
    got_r_bf = lora_decode_rope(x, gb, p32, cos_bf, sin_bf, 32, 4)
    mx.eval(got_r_bf)
    assert got_r_bf.shape == (32,)


def test_woa_nb_rejects_mma_false_for_bf16_and_raw():
    """Review Finding 4 (LOW): woa_nb raises ValueError (not AssertionError) when mma=False."""
    cfg = _loop_config(quantized_shapes=True)
    model = _build_quantized_loop_model(cfg, seed=1604)
    att = model.layers[6].attn
    oq = mx.zeros((1, cfg.n_heads * cfg.head_dim), mx.float32)
    with pytest.raises(ValueError, match="matrix tiles"):
        decode_fused.woa_nb(att, oq, cfg, mma=False, quantize_out=False)
    with pytest.raises(ValueError, match="matrix tiles"):
        decode_fused.woa_nb(att, oq, cfg, mma=False, return_y=True)


def test_lora_pair_scale_arr_is_1d():
    """Review Finding 5 (OPT): LoraPair.scale_arr is preallocated as 1D shape (1,)."""
    p = LoraPair.create(
        mx.zeros((8, 4), mx.float32),
        mx.zeros((4, 8), mx.float32),
        scale=1.5,
        round_mode="trainer",
    )
    assert p.scale_arr is not None
    assert p.scale_arr.shape == (1,)
    assert p.scale_arr.dtype == mx.float32


@pytest.mark.skipif(
    mx.default_device() != mx.gpu, reason="Metal kernel rounding check is GPU-only"
)
def test_metal_lora_sushi_vs_trainer_rounding_exact():
    """Kill SUSHI->false mutants across all Metal LoRA kernels with exact BF16 half-ULP boundary."""
    from omlx.patches.deepseek_v41.loop import (
        lora_decode_pair,
        lora_decode_single,
        lora_decode_swiglu_aq,
    )

    # At y=1.0 (bf16 0x3f80), half-ULP is 2^-8 = 0.00390625.
    # For d = 2^-8 + 1e-5 = 0.00391625:
    # - trainer: bf16(1.0 + d) = 1.0078125 (0x3f81)
    # - sushi:   bf16(d) = 0.00390625 -> bf16(1.0 + 0.00390625) = 1.0 (0x3f80, round-to-even)
    d_val = np.float32(2**-8 + 1e-5)
    k, dout = 32, 32
    x = mx.concatenate([mx.array([1.0], mx.bfloat16), mx.zeros((k - 1,), mx.bfloat16)])
    y = mx.ones((dout,), mx.bfloat16)
    a = mx.concatenate(
        [mx.ones((1, 1), mx.float32), mx.zeros((k - 1, 1), mx.float32)], axis=0
    )
    b = mx.full((1, dout), float(d_val), mx.float32)

    p_tr = LoraPair.create(a, b, 1.0, "trainer")
    p_su = LoraPair.create(a, b, 1.0, "sushi")

    # 1) _LORA_B_SRC (single)
    s_tr = lora_decode_single(x, y, p_tr)
    s_su = lora_decode_single(x, y, p_su)
    mx.eval(s_tr, s_su)
    assert mx.all(s_tr.view(mx.uint16) == 0x3F81).item()
    assert mx.all(s_su.view(mx.uint16) == 0x3F80).item()

    # 2) _LORA_B_PAIR_SRC (both slots)
    p1_tr, p2_tr = lora_decode_pair(x, y, p_tr, y, p_tr)
    p1_su, p2_su = lora_decode_pair(x, y, p_su, y, p_su)
    mx.eval(p1_tr, p2_tr, p1_su, p2_su)
    assert mx.all(p1_tr.view(mx.uint16) == 0x3F81).item()
    assert mx.all(p2_tr.view(mx.uint16) == 0x3F81).item()
    assert mx.all(p1_su.view(mx.uint16) == 0x3F80).item()
    assert mx.all(p2_su.view(mx.uint16) == 0x3F80).item()

    # 3) _LORA_B_SWIGLU_AQ_SRC (both gate=sh1 and up=sh3)
    m_tr_g, _ = lora_decode_swiglu_aq(x, y, y, p_tr, None, 0.0, mx.float32)
    m_su_g, _ = lora_decode_swiglu_aq(x, y, y, p_su, None, 0.0, mx.float32)
    m_tr_u, _ = lora_decode_swiglu_aq(x, y, y, None, p_tr, 0.0, mx.float32)
    m_su_u, _ = lora_decode_swiglu_aq(x, y, y, None, p_su, 0.0, mx.float32)
    mx.eval(m_tr_g, m_su_g, m_tr_u, m_su_u)
    assert not mx.array_equal(m_tr_g, m_su_g).item()
    assert not mx.array_equal(m_tr_u, m_su_u).item()

    # 4) Metal SwiGLU limit > 0 vs limit < 0 (kills lim > 0.0f -> lim != 0.0f / deleted clamp)
    g_big = mx.full((dout,), 6.0, mx.bfloat16)
    u_big = mx.full((dout,), 6.0, mx.bfloat16)
    m_clamped, _ = lora_decode_swiglu_aq(x, g_big, u_big, None, None, 1.0, mx.float32)
    m_neg_lim, _ = lora_decode_swiglu_aq(x, g_big, u_big, None, None, -1.0, mx.float32)
    mx.eval(m_clamped, m_neg_lim)
    exp_clamped = float(1.0 * (1.0 / (1.0 + math.exp(-1.0))) * 1.0)
    exp_unclamped = float(6.0 * (1.0 / (1.0 + math.exp(-6.0))) * 6.0)
    np.testing.assert_allclose(
        np.asarray(m_clamped.astype(mx.float32)), exp_clamped, rtol=2e-2, atol=2e-2
    )
    np.testing.assert_allclose(
        np.asarray(m_neg_lim.astype(mx.float32)), exp_unclamped, rtol=2e-2, atol=2e-2
    )


@pytest.mark.skipif(
    mx.default_device() != mx.gpu, reason="Metal address-space test is GPU-only"
)
def test_metal_lora_decode_small_inputs_under_8_elems():
    """Review 73de52c6f Finding 1 (MEDIUM): Metal kernels compile/run when inputs have < 8 elements."""
    from omlx.patches.deepseek_v41.loop import (
        lora_decode_add_fp32,
        lora_decode_pair,
        lora_decode_single,
    )

    rng = np.random.default_rng(7301)

    def make_p(k, r, d):
        return LoraPair.create(
            mx.array(rng.standard_normal((k, r)).astype(np.float32) * 0.1),
            mx.array(rng.standard_normal((r, d)).astype(np.float32) * 0.1),
            1.5,
            "trainer",
        )

    # (a) k=4, r=1, dout=4 (x, a, b all < 8 elems -> constant address space in MLX)
    x4 = mx.array(rng.standard_normal((4,)).astype(np.float32)).astype(mx.bfloat16)
    y4 = mx.array(rng.standard_normal((4,)).astype(np.float32)).astype(mx.bfloat16)
    r4 = mx.array(rng.standard_normal((4,)).astype(np.float32))
    p_4_1_4 = make_p(4, 1, 4)
    got_s1 = lora_decode_single(x4, y4, p_4_1_4)
    ref_s1 = apply_lora(x4.reshape(1, 4), y4.reshape(1, 4), p_4_1_4).reshape(-1)
    got_a1 = lora_decode_add_fp32(x4, y4, p_4_1_4, r4)
    ref_a1 = (r4 + ref_s1.astype(mx.float32)).astype(mx.bfloat16)

    # (b) k=32, r=1, dout=4 (only b < 8 elems)
    x32 = mx.array(rng.standard_normal((32,)).astype(np.float32)).astype(mx.bfloat16)
    p_32_1_4 = make_p(32, 1, 4)
    got_s2 = lora_decode_single(x32, y4, p_32_1_4)
    ref_s2 = apply_lora(x32.reshape(1, 32), y4.reshape(1, 4), p_32_1_4).reshape(-1)

    # (c) lora_decode_pair with mixed address spaces: a1 (4*1=4 -> constant), a2 (4*2=8 -> device)
    p_4_2_4 = make_p(4, 2, 4)
    g1, g2 = lora_decode_pair(x4, y4, p_4_1_4, y4, p_4_2_4)
    ref_p2 = apply_lora(x4.reshape(1, 4), y4.reshape(1, 4), p_4_2_4).reshape(-1)

    mx.eval(got_s1, ref_s1, got_a1, ref_a1, got_s2, ref_s2, g1, g2, ref_p2)
    for got, ref in (
        (got_s1, ref_s1),
        (got_a1, ref_a1),
        (got_s2, ref_s2),
        (g1, ref_s1),
        (g2, ref_p2),
    ):
        np.testing.assert_allclose(
            np.asarray(got.astype(mx.float32)),
            np.asarray(ref.astype(mx.float32)),
            rtol=2e-2,
            atol=2e-2,
        )


@pytest.mark.skipif(
    mx.default_device() != mx.gpu, reason="Metal kernel input check is GPU-only"
)
def test_lora_decode_rope_zero_rope_dim_gpu_mult32(monkeypatch):
    """Review 73de52c6f Finding 2 (LOW): rope_head_dim=0 on GPU never sends 0-size inputs to Metal."""
    from omlx.patches.deepseek_v41 import loop as loop_mod

    rng = np.random.default_rng(7302)
    k, r, dout = 32, 4, 32
    x = mx.array(rng.standard_normal((k,)).astype(np.float32)).astype(mx.bfloat16)
    y = mx.array(rng.standard_normal((dout,)).astype(np.float32)).astype(mx.bfloat16)
    pair = LoraPair.create(
        mx.array(rng.standard_normal((k, r)).astype(np.float32) * 0.05),
        mx.array(rng.standard_normal((r, dout)).astype(np.float32) * 0.05),
        1.0,
        "trainer",
    )
    empty = mx.zeros((0,), mx.float32)

    recorded_sizes: list[list[int]] = []
    real_b_kernel = loop_mod._lora_b_kernel

    def wrapped_b_kernel():
        kern = real_b_kernel()

        def call(*args, **kwargs):
            inputs = kwargs.get("inputs") if "inputs" in kwargs else args[0]
            recorded_sizes.append([int(a.size) for a in inputs])
            return kern(*args, **kwargs)

        return call

    monkeypatch.setattr(loop_mod, "_lora_b_kernel", wrapped_b_kernel)
    got = loop_mod.lora_decode_rope(x, y, pair, empty, empty, 32, 0)
    ref = loop_mod.lora_decode_single(x, y, pair)
    mx.eval(got, ref)
    assert recorded_sizes, "expected _lora_b_kernel to be invoked"
    assert all(sz > 0 for sizes in recorded_sizes for sz in sizes)
    assert mx.array_equal(got, ref).item()


def test_entry_apply_delta_rms_match_exact_and_zero_short_circuit():
    """v4.1 delta_rms_match: tanh(gm) * (delta * (rms_af / rms_delta)) across 3D/4D and exact_rows."""
    rng = np.random.default_rng(4101)
    hc, dim, rank = 4, 64, 8
    anchor_np = rng.standard_normal((1, 4, hc, dim)).astype(np.float32)
    prev_np = rng.standard_normal((1, 4, hc, dim)).astype(np.float32)
    gs_np = rng.standard_normal((hc, dim)).astype(np.float32) * 0.2
    gm_np = rng.standard_normal((hc, dim)).astype(np.float32) * 0.5
    a_np = rng.standard_normal((2 * dim, rank)).astype(np.float32) * 0.1
    b_np = rng.standard_normal((rank, dim)).astype(np.float32) * 0.1

    anchor = mx.array(anchor_np, mx.bfloat16)
    prev = mx.array(prev_np, mx.bfloat16)
    ew_drm = EntryWeights.create(
        mx.array(gs_np), mx.array(gm_np), mx.array(a_np), mx.array(b_np),
        delta_rms_match=True,
    )
    ew_plain = EntryWeights.create(
        mx.array(gs_np), mx.array(gm_np), mx.array(a_np), mx.array(b_np),
        delta_rms_match=False,
    )
    assert ew_drm.delta_rms_match is True and ew_drm.tanh_gm is not None
    assert ew_plain.delta_rms_match is False and ew_plain.tanh_gm is None

    def ref_drm(a_bf: mx.array, p_bf: mx.array) -> mx.array:
        af = a_bf.astype(mx.float32)
        sf = p_bf.astype(mx.float32)
        rms_af = mx.sqrt(mx.mean(af * af, axis=-1, keepdims=True) + ENTRY_EPS)
        rms_sf = mx.sqrt(mx.mean(sf * sf, axis=-1, keepdims=True) + ENTRY_EPS)
        ns = sf / rms_sf
        na = af / rms_af
        rms_ns = mx.sqrt(mx.mean(ns * ns, axis=-1, keepdims=True) + ENTRY_EPS)
        s_hat = ns * (rms_af / rms_ns)
        delta = (mx.concatenate([ns, na], axis=-1) @ ew_drm.a) @ ew_drm.b
        rms_d = mx.sqrt(mx.mean(delta * delta, axis=-1, keepdims=True) + ENTRY_EPS)
        out = af + mx.tanh(ew_drm.gs) * (s_hat - af) + mx.tanh(ew_drm.gm) * (delta * (rms_af / rms_d))
        return out.astype(a_bf.dtype)

    for a_in, p_in in (
        (anchor[0, :1], prev[0, :1]),
        (anchor[0], prev[0]),
        (anchor, prev),
    ):
        got = entry_apply(a_in, p_in, ew_drm)
        got_ex = entry_apply(a_in, p_in, ew_drm, exact_rows=True)
        plain = entry_apply(a_in, p_in, ew_plain)
        exp = ref_drm(a_in, p_in)
        mx.eval(got, got_ex, plain, exp)
        np.testing.assert_allclose(
            np.asarray(got.astype(mx.float32)),
            np.asarray(exp.astype(mx.float32)),
            rtol=1e-2,
            atol=1e-2,
        )
        np.testing.assert_allclose(
            np.asarray(got_ex.astype(mx.float32)),
            np.asarray(exp.astype(mx.float32)),
            rtol=1e-2,
            atol=1e-2,
        )
        assert not mx.array_equal(got, plain).item()

    ew_zero = EntryWeights.create(
        mx.zeros((hc, dim), mx.float32),
        mx.zeros((hc, dim), mx.float32),
        mx.array(a_np),
        mx.array(b_np),
        delta_rms_match=True,
    )
    assert ew_zero.is_zero and ew_zero.tanh_gm is None
    assert entry_apply(anchor, prev, ew_zero) is anchor


def test_load_export_delta_rms_match_and_partial_coda_v41(tmp_path: Path):
    """v4.1 exports: partial coda (frozen trailing readout layers) and delta_rms_match parsing/digest."""
    from omlx.patches.deepseek_v41.loop import LoopError

    cfg = _loop_config()
    et, ct, dt = _make_synthetic_weights(cfg, core=(6, 8), coda_layers=(8,), passes=3, seed=4102)

    s_default = _write_sushi_export(
        tmp_path / "sushi_default", cfg, core=(6, 8), coda_layers=(8,),
        entry_tensors=et, core_tensors=ct, coda_tensors=dt,
    )
    s_false = _write_sushi_export(
        tmp_path / "sushi_false", cfg, core=(6, 8), coda_layers=(8,),
        entry_tensors=et, core_tensors=ct, coda_tensors=dt,
    )
    meta_f = json.loads((s_false / "loop.json").read_text())
    meta_f["delta_rms_match"] = False
    (s_false / "loop.json").write_text(json.dumps(meta_f, indent=2))

    s_true = _write_sushi_export(
        tmp_path / "sushi_true", cfg, core=(6, 8), coda_layers=(8,),
        entry_tensors=et, core_tensors=ct, coda_tensors=dt,
    )
    meta_t = json.loads((s_true / "loop.json").read_text())
    meta_t["delta_rms_match"] = True
    (s_true / "loop.json").write_text(json.dumps(meta_t, indent=2))

    p_def = load_export(s_default, cfg, depth=3)
    p_false = load_export(s_false, cfg, depth=3)
    p_true = load_export(s_true, cfg, depth=3)

    assert p_def.spec.delta_rms_match is False
    assert p_false.spec.delta_rms_match is False
    assert p_def.spec.digest == p_false.spec.digest
    assert p_true.spec.delta_rms_match is True
    assert p_true.spec.digest != p_false.spec.digest
    assert all(e.delta_rms_match and e.tanh_gm is not None for e in p_true.entries)

    # Partial coda (layer 8 adapted, layer 9 frozen readout) schedules cleanly.
    visits = p_true.visits(cfg.n_layers)
    coda_visits = {v.layer: v.adapter for v in visits if v.layer >= 8}
    assert coda_visits[8] is not None
    assert coda_visits[9] is None

    # Trainer layout spec.delta_rms_match parity + digest separation.
    t_false = _write_trainer_export(
        tmp_path / "tr_false", cfg, core=(6, 8),
        entry_tensors=et, core_tensors=ct, coda_tensors=dt,
    )
    t_true = _write_trainer_export(
        tmp_path / "tr_true", cfg, core=(6, 8),
        entry_tensors=et, core_tensors=ct, coda_tensors=dt,
    )
    tcfg = json.loads((t_true / "loop" / "loop_config.json").read_text())
    tcfg["spec"]["delta_rms_match"] = True
    (t_true / "loop" / "loop_config.json").write_text(json.dumps(tcfg, indent=2))

    pt_false = load_export(t_false, cfg, depth=3)
    pt_true = load_export(t_true, cfg, depth=3)
    assert pt_false.spec.delta_rms_match is False
    assert pt_true.spec.delta_rms_match is True
    assert pt_true.spec.digest != pt_false.spec.digest
    assert all(e.delta_rms_match and e.tanh_gm is not None for e in pt_true.entries)

    # Fail-closed rejection of non-boolean delta_rms_match in both layouts.
    meta_bad = json.loads((s_true / "loop.json").read_text())
    meta_bad["delta_rms_match"] = 1
    (s_true / "loop.json").write_text(json.dumps(meta_bad, indent=2))
    with pytest.raises(LoopError, match="delta_rms_match"):
        load_export(s_true, cfg, depth=3)

    tcfg_bad = json.loads((t_true / "loop" / "loop_config.json").read_text())
    tcfg_bad["spec"]["delta_rms_match"] = "true"
    (t_true / "loop" / "loop_config.json").write_text(json.dumps(tcfg_bad, indent=2))
    with pytest.raises(LoopError, match="delta_rms_match"):
        load_export(t_true, cfg, depth=3)
