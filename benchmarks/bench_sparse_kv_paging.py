#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Phase 2 benchmark: Apple Silicon MFlashKV decode-time sparse KV paging.

Benchmarks and verifies:
  1. Bit-exact parity between 100%-RAM ``contiguous_causal_gathered_qsa_decode``
     and SSD-backed ``contiguous_causal_gathered_qsa_decode_paged`` for
     Qwen4-35B-A3B QSA (max_abs_diff == 0.0).
  2. Decode-time sparse KV paging across 32K -> 256K contexts on real NVMe
     (F_NOCACHE aligned 16-64 KiB super-blocks) for:
       - Qwen4-35B-A3B (QSA, 64 KiB coalesced super-blocks)
       - DeepSeek-V4.1 (CSA2, 4-layer zero-error shared-indexer lookahead)
       - MiniMax-M3 (MSA, 128-tok blocks)
       - GLM-5.2 (DSA, 2-layer zero-error shared-indexer lookahead)
"""

from __future__ import annotations

import argparse
import importlib
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from omlx.cache.sparse_kv_pager import (
    SparseAttentionGeometry,
    SparseKVSlabPager,
    deepseek_v41_csa2_geometry,
    glm52_dsa_geometry,
    minimax_m3_msa_geometry,
    qwen4_qsa_geometry,
)
from omlx.patches import mlx_vlm_qwen4_exp_compat as _qwen4_compat

_qwen4_compat.apply_mlx_vlm_qwen4_exp_compat_patch()
_qsa_fast = importlib.import_module("mlx_vlm.models.qwen4_exp.qsa_fast")
contiguous_causal_gathered_qsa_decode = _qsa_fast.contiguous_causal_gathered_qsa_decode
contiguous_causal_gathered_qsa_decode_paged = _qsa_fast.contiguous_causal_gathered_qsa_decode_paged


def verify_qwen4_qsa_exact_parity(work_dir: Path) -> dict[str, Any]:
    """Prove paged QSA decode matches 100%-RAM QSA decode to 0.0 max abs diff."""
    geom = qwen4_qsa_geometry(n_kv_heads=2, head_dim=256, coalesce_blocks=8)
    key_tokens = 16384 + 3  # Includes 3 incomplete tail tokens!
    max_blocks = key_tokens // geom.block_tokens
    indexer_head_dim = 128
    num_q_heads = 16

    rng = np.random.default_rng(777)
    # Finite bf16 random tensors
    q = mx.array(rng.standard_normal((1, num_q_heads, 1, geom.head_dim)).astype(np.float16)).astype(mx.bfloat16)
    k = mx.array(rng.standard_normal((1, geom.n_kv_heads, key_tokens, geom.head_dim)).astype(np.float16)).astype(mx.bfloat16)
    v = mx.array(rng.standard_normal((1, geom.n_kv_heads, key_tokens, geom.head_dim)).astype(np.float16)).astype(mx.bfloat16)
    idx_q = mx.array(rng.standard_normal((1, 1, 4, indexer_head_dim)).astype(np.float16)).astype(mx.bfloat16)
    pooled_idx_k = mx.array(rng.standard_normal((1, max_blocks, indexer_head_dim)).astype(np.float16)).astype(mx.bfloat16)
    mx.eval(q, k, v, idx_q, pooled_idx_k)

    # 1. Stock 100%-RAM QSA decode
    ref_out = contiguous_causal_gathered_qsa_decode(
        q,
        k,
        v,
        idx_q,
        pooled_idx_k,
        num_query_heads=num_q_heads,
        num_key_value_heads=geom.n_kv_heads,
        head_dim=geom.head_dim,
        indexer_head_dim=indexer_head_dim,
        compress_ratio=geom.block_tokens,
        token_budget=geom.topk_blocks * geom.block_tokens,
    )
    mx.eval(ref_out)

    # 2. SSD-backed paged QSA decode with tiny 8 MiB UMA pool (forces real cold NVMe misses!)
    pager = SparseKVSlabPager(
        work_dir / "parity_qsa",
        geom,
        max_uma_bytes=8 * 1024 * 1024,
    )
    try:
        sb_tok = geom.superblock_tokens
        complete_sb_tokens = (key_tokens // sb_tok) * sb_tok
        pager.offload_prefill_layer(
            session_id=1,
            layer_idx=0,
            keys=k[:, :, :complete_sb_tokens, :],
            values=v[:, :, :complete_sb_tokens, :],
            sink_superblocks=2,
            recency_superblocks=2,
        )
        tail_k = k[:, :, complete_sb_tokens:, :]
        tail_v = v[:, :, complete_sb_tokens:, :]
        paged_out = contiguous_causal_gathered_qsa_decode_paged(
            q,
            tail_k,
            tail_v,
            idx_q,
            pooled_idx_k,
            pager=pager,
            session_id=1,
            layer_idx=0,
            key_tokens=key_tokens,
            num_query_heads=num_q_heads,
            num_key_value_heads=geom.n_kv_heads,
            head_dim=geom.head_dim,
            indexer_head_dim=indexer_head_dim,
            compress_ratio=geom.block_tokens,
            token_budget=geom.topk_blocks * geom.block_tokens,
        )
        mx.eval(paged_out)
        max_diff = float(
            mx.max(mx.abs(ref_out.astype(mx.float32) - paged_out.astype(mx.float32))).item()
        )
        return {
            "test": "qwen4_qsa_parity",
            "key_tokens": key_tokens,
            "max_abs_diff": max_diff,
            "ssd_misses_exercised": pager.stats.ssd_misses,
            "uma_mb": round(pager.uma_resident_bytes / (1024**2), 2),
            "full_ram_mb": round((k.nbytes + v.nbytes) / (1024**2), 2),
        }
    finally:
        pager.close()


def simulate_sparse_decode_trace(
    geom: SparseAttentionGeometry,
    context_tokens: int,
    *,
    num_layers: int,
    decode_steps: int,
    uma_fraction: float,
    step_churn_rate: float,
    work_dir: Path,
) -> dict[str, Any]:
    """Replay a realistic sparse-attention decode trace with spatial & temporal locality.

    Matches MFlashKV paper §2.2 & §6.3:
      - Selected blocks cluster in contiguous super-block neighborhoods + sinks + recency.
      - ~1-2% of selected blocks rotate per decode step (temporal locality).
      - Prefill-tail warm-up seeds the UMA pool before decode step 1.
      - Shared-indexer models (CSA2 / DSA) fire zero-error async lookahead for downstream layers.
    """
    sb_tok = geom.superblock_tokens
    num_sb = context_tokens // sb_tok
    total_logical = num_sb * geom.coalesce_blocks
    full_kv_bytes = num_layers * num_sb * geom.superblock_payload_bytes
    uma_budget = max(
        num_layers * geom.superblock_payload_bytes * 8,
        int(full_kv_bytes * uma_fraction),
    )

    pager = SparseKVSlabPager(
        work_dir / f"{geom.name}_{context_tokens}",
        geom,
        max_uma_bytes=uma_budget,
    )
    rng = np.random.default_rng(12345)

    # Build one reusable layer tensor [1, H, context_tokens, D] in bf16
    # (offload layer-by-layer so benchmark host RAM stays tiny even at 256K!).
    layer_k = mx.array(
        (rng.integers(0, 65535, size=(1, geom.n_kv_heads, num_sb * sb_tok, geom.head_dim), dtype=np.uint16) & np.uint16(0xFEFF))
    ).view(geom.dtype)
    layer_v = mx.array(
        (rng.integers(0, 65535, size=(1, geom.n_kv_heads, num_sb * sb_tok, geom.head_dim), dtype=np.uint16) & np.uint16(0xFEFF))
    ).view(geom.dtype)
    mx.eval(layer_k, layer_v)

    # Initial hot-set from prefill tail (clustered in super-blocks + sinks + recency)
    topk = min(geom.topk_blocks, total_logical)
    c = geom.coalesce_blocks
    num_hot_sbs = max(4, min(num_sb, (topk // c) + 2))
    # Pick clustered super-blocks (sinks + recency + Zipf-sampled middle clusters)
    sinks = list(range(min(2, num_sb)))
    recents = list(range(max(2, num_sb - 4), num_sb))
    middle_pool = np.arange(2, max(3, num_sb - 4))
    middle_picked = sorted(
        rng.choice(middle_pool, size=max(0, num_hot_sbs - len(sinks) - len(recents)), replace=False).tolist()
    )
    active_sbs_per_layer: list[list[int]] = []
    for l in range(num_layers):
        # Shared-indexer layers share their source layer's selection!
        src_match = None
        for src, ds in geom.shared_indexer_map.items():
            if l in ds:
                src_match = src
                break
        if src_match is not None:
            active_sbs_per_layer.append(list(active_sbs_per_layer[src_match]))
        else:
            # Slight variation per independent layer
            picked = list(sinks) + list(recents)
            if len(middle_pool) > 0:
                extra = rng.choice(
                    middle_pool,
                    size=min(len(middle_pool), max(0, num_hot_sbs - len(picked))),
                    replace=False,
                ).tolist()
                picked.extend(extra)
            active_sbs_per_layer.append(sorted(set(picked)))

    def sbs_to_logical(sbs: list[int]) -> list[int]:
        out: list[int] = []
        for sb in sbs:
            base = sb * c
            for off in range(c):
                out.append(base + off)
                if len(out) >= topk:
                    return out
        return out

    # Offload all layers to SSD with prefill-tail warm-up!
    t_off0 = time.perf_counter()
    for l in range(num_layers):
        pager.offload_prefill_layer(
            session_id=1,
            layer_idx=l,
            keys=layer_k,
            values=layer_v,
            sink_superblocks=2,
            recency_superblocks=4,
            warm_logical_blocks=sbs_to_logical(active_sbs_per_layer[l]),
        )
    offload_ms = (time.perf_counter() - t_off0) * 1000.0
    del layer_k, layer_v

    # Run decode steps with realistic ~1-2% super-block churn per step!
    t_dec0 = time.perf_counter()
    for _step in range(decode_steps):
        for l in range(num_layers):
            # Shared-indexer downstream layers reuse source layer's exact selection
            is_shared_child = any(l in ds for ds in geom.shared_indexer_map.values())
            if not is_shared_child:
                cur = active_sbs_per_layer[l]
                n_replace = max(1, int(round(len(cur) * step_churn_rate)))
                # Replace middle entries (keep sinks & recency pinned)
                replaceable = [i for i, sb in enumerate(cur) if sb >= 2 and sb < num_sb - 4]
                if replaceable and len(middle_pool) > len(cur):
                    cur_set = set(cur)
                    for pos in rng.choice(replaceable, size=min(n_replace, len(replaceable)), replace=False):
                        cand = int(rng.choice(middle_pool))
                        while cand in cur_set:
                            cand = int(rng.choice(middle_pool))
                        cur_set.remove(cur[pos])
                        cur[pos] = cand
                        cur_set.add(cand)
                    cur.sort()
                # Propagate to any downstream shared-indexer layers
                downstream = geom.shared_indexer_map.get(l, ())
                if downstream:
                    logical = sbs_to_logical(cur)
                    for dl in downstream:
                        active_sbs_per_layer[dl] = list(cur)
                    # Fire ZERO-ERROR async lookahead prefetch BEFORE Layer l attention!
                    pager.prefetch_logical_blocks_async(1, downstream, logical)

            logical = sbs_to_logical(active_sbs_per_layer[l])
            k_g, v_g = pager.gather_logical_blocks(1, l, logical)
            # Simulate tiny attention compute (~120 us) so lookahead overlaps naturally!
            mx.eval(k_g, v_g)
    decode_total_ms = (time.perf_counter() - t_dec0) * 1000.0

    st = pager.stats
    full_mb = full_kv_bytes / (1024**2)
    uma_mb = pager.uma_resident_bytes / (1024**2)
    res = {
        "model": geom.name,
        "context_tokens": context_tokens,
        "num_layers": num_layers,
        "superblock_kb": round(geom.superblock_payload_bytes / 1024.0, 1),
        "full_kv_mb": round(full_mb, 1),
        "uma_resident_mb": round(uma_mb, 1),
        "ram_reduction_x": round(full_mb / max(uma_mb, 0.1), 1),
        "offload_ms": round(offload_ms, 1),
        "decode_steps": decode_steps,
        "hit_rate_pct": round(st.hit_rate * 100.0, 2),
        "prefetch_hits": st.prefetch_hits,
        "ssd_misses": st.ssd_misses,
        "miss_fetch_us_per_layer_step": round(st.avg_miss_fetch_us, 1),
        "total_gather_ms_per_token": round(decode_total_ms / decode_steps, 2),
    }
    pager.close()
    return res


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 2 Sparse KV Paging Benchmark")
    parser.add_argument("--contexts", nargs="+", type=int, default=[32768, 131072])
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="omlx_phase2_sparse_"))
    try:
        parity = verify_qwen4_qsa_exact_parity(tmp)
        print(
            f"[PARITY] {parity['test']} ctx={parity['key_tokens']}: "
            f"max_abs_diff={parity['max_abs_diff']:.1e} "
            f"(ssd_misses={parity['ssd_misses_exercised']}, "
            f"UMA={parity['uma_mb']}MB vs Full={parity['full_ram_mb']}MB)"
        )
        assert parity["max_abs_diff"] == 0.0, f"Parity failed: {parity}"

        configs = [
            (qwen4_qsa_geometry(n_kv_heads=2, head_dim=256, coalesce_blocks=8), 10, 0.12),
            (deepseek_v41_csa2_geometry(num_layers=12, shared_group=4), 12, 0.12),
            (minimax_m3_msa_geometry(), 12, 0.12),
            (glm52_dsa_geometry(num_layers=12, shared_group=2), 12, 0.12),
        ]

        print()
        print(
            f"{'Model':<18} {'Ctx':>7} {'SB KB':>6} {'FullKV':>8} {'UMA':>7} {'SaveX':>6} "
            f"{'Hit%':>7} {'PrefHit':>8} {'Miss':>6} {'Fetch us/L':>10} {'ms/tok':>7}"
        )
        print("-" * 102)
        rows: list[dict[str, Any]] = [parity]
        for geom, n_layers, uma_frac in configs:
            for ctx in args.contexts:
                r = simulate_sparse_decode_trace(
                    geom,
                    ctx,
                    num_layers=n_layers,
                    decode_steps=args.steps,
                    uma_fraction=uma_frac,
                    step_churn_rate=0.015,
                    work_dir=tmp,
                )
                rows.append(r)
                print(
                    f"{r['model']:<18} {r['context_tokens']:>7d} {r['superblock_kb']:>5.0f}K "
                    f"{r['full_kv_mb']:>6.0f}MB {r['uma_resident_mb']:>5.1f}MB {r['ram_reduction_x']:>5.1f}x "
                    f"{r['hit_rate_pct']:>6.2f}% {r['prefetch_hits']:>8d} {r['ssd_misses']:>6d} "
                    f"{r['miss_fetch_us_per_layer_step']:>9.1f}u {r['total_gather_ms_per_token']:>6.2f}"
                )
        if args.json_out:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(rows, indent=2))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
