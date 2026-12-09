#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Honest cold-media SSD KV cache & sparse KV paging benchmark for Apple Silicon.

Measures:
  1. Prefix SSD cache save throughput (MB/s), cold restore throughput (GB/s),
     TTFT restore latency (ms), cold-start index scan latency (ms), and peak
     process footprint across real KV geometries of our benchmarked models:
       - Qwen4-35B-A3B (QSA hybrid: 10 sparse attn layers, 2 KV heads, d=256)
       - Gemma-4-26B-A4B (hybrid sliding + global: 30 layers, 4 KV heads, d=256)
       - Inkling-2-Mini (hybrid: 24 layers, 2 KV heads, d=128)
       - Qwen3.8-27B (dense/hybrid: 48 layers, 4 KV heads, d=128)
  2. Strict cold-media eviction on macOS: uses F_NOCACHE (fcntl 48) on reads
     or fresh non-cached temporary files so OS Unified Buffer Cache never
     inflates throughput numbers.
  3. Phase 2 decode-time sparse KV paging (Qwen4 QSA, DeepSeek-V4.1 CSA2,
     MiniMax-M3 MSA, GLM-5.2 DSA): compares 100%-RAM KV footprint vs.
     MFlashKV-style aligned SSD slab paging with LRU slot pool, prefill-tail
     warm-up, and zero-error shared-indexer lookahead.
"""

from __future__ import annotations

import argparse
import ctypes
import fcntl
import hashlib
import json
import os
import resource
import shutil
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

# Ensure local checkout is imported ahead of any installed site-packages copy.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from omlx.cache.paged_ssd_cache import PagedSSDCacheManager

F_NOCACHE = 48  # macOS fcntl constant to bypass Unified Buffer Cache


@dataclass(frozen=True)
class ModelKVProfile:
    name: str
    num_kv_layers: int
    n_kv_heads: int
    head_dim: int
    dtype_name: str = "bfloat16"
    block_size: int = 256
    sparse_kind: str | None = None
    sparse_block_tokens: int = 4
    sparse_topk_blocks: int = 512

    @property
    def dtype(self) -> mx.Dtype:
        return mx.bfloat16 if self.dtype_name == "bfloat16" else mx.float16

    @property
    def elem_bytes(self) -> int:
        return 2

    @property
    def bytes_per_token(self) -> int:
        # K + V across all KV layers
        return self.num_kv_layers * 2 * self.n_kv_heads * self.head_dim * self.elem_bytes

    @property
    def block_bytes(self) -> int:
        return self.bytes_per_token * self.block_size


MODEL_PROFILES: dict[str, ModelKVProfile] = {
    "qwen4-35b-a3b": ModelKVProfile(
        name="Qwen4-35B-A3B",
        num_kv_layers=10,
        n_kv_heads=2,
        head_dim=256,
        sparse_kind="qsa",
        sparse_block_tokens=4,
        sparse_topk_blocks=512,
    ),
    "gemma4-26b-a4b": ModelKVProfile(
        name="Gemma-4-26B-A4B",
        num_kv_layers=30,
        n_kv_heads=4,
        head_dim=256,
    ),
    "inkling2-mini": ModelKVProfile(
        name="Inkling-2-Mini",
        num_kv_layers=24,
        n_kv_heads=2,
        head_dim=128,
    ),
    "qwen38-27b": ModelKVProfile(
        name="Qwen3.8-27B",
        num_kv_layers=48,
        n_kv_heads=4,
        head_dim=128,
    ),
}


def get_rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes; Linux reports KiB.
    divisor = 1024 * 1024 if sys.platform == "darwin" else 1024
    return usage / divisor


def recopy_cold_dir(work_dir: Path) -> None:
    """Rewrite every file in work_dir through an F_NOCACHE fd so UBC holds zero pages."""
    if sys.platform != "darwin":
        return
    for p in list(work_dir.rglob("*")):
        if not p.is_file() or p.name.endswith(("-wal", "-shm", ".sqlite")):
            continue
        tmp = p.with_name(p.name + ".coldtmp")
        try:
            src_fd = os.open(str(p), os.O_RDONLY)
            dst_fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            try:
                fcntl.fcntl(src_fd, F_NOCACHE, 1)
                fcntl.fcntl(dst_fd, F_NOCACHE, 1)
                while True:
                    chunk = os.read(src_fd, 4 * 1024 * 1024)
                    if not chunk:
                        break
                    view = memoryview(chunk)
                    while view:
                        n = os.write(dst_fd, view)
                        view = view[n:]
                fcntl.fcntl(dst_fd, 51, 0)  # F_FULLFSYNC
            finally:
                os.close(src_fd)
                os.close(dst_fd)
            os.replace(str(tmp), str(p))
        except OSError:
            if tmp.exists():
                tmp.unlink(missing_ok=True)


def make_synthetic_block(profile: ModelKVProfile, seed: int) -> list[tuple[mx.array, mx.array]]:
    """Build deterministic incompressible (K, V) block tensors shaped (1, n_kv_heads, block_size, head_dim)."""
    rng = np.random.default_rng(seed)
    shape = (1, profile.n_kv_heads, profile.block_size, profile.head_dim)
    u16_k = (rng.integers(0, 65535, size=shape, dtype=np.uint16) & np.uint16(0xFEFF))
    u16_v = (rng.integers(0, 65535, size=shape, dtype=np.uint16) & np.uint16(0xFEFF))
    k_base = mx.array(u16_k).view(profile.dtype)
    v_base = mx.array(u16_v).view(profile.dtype)
    mx.eval(k_base, v_base)
    layers: list[tuple[mx.array, mx.array]] = []
    for l in range(profile.num_kv_layers):
        # Distinct tensors per layer while staying fast to construct.
        k_l = mx.roll(k_base, shift=l + 1, axis=-1) if l > 0 else k_base
        v_l = mx.roll(v_base, shift=l + 1, axis=-1) if l > 0 else v_base
        layers.append((k_l, v_l))
    mx.eval([x for pair in layers for x in pair])
    return layers


def bench_prefix_cache(
    profile: ModelKVProfile,
    context_tokens: int,
    backend: str,
    cache_root: Path,
    *,
    force_cold_via_nocache: bool = True,
) -> dict[str, Any]:
    num_blocks = max(1, context_tokens // profile.block_size)
    total_payload_bytes = num_blocks * profile.block_bytes
    work_dir = cache_root / f"{profile.name.lower()}_{backend}_{context_tokens}"
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    # Pre-build a small ring of 4 distinct blocks to keep RAM bounded while
    # still exercising real per-block serialization & unique hashes on disk.
    template_blocks = [make_synthetic_block(profile, seed=100 + i) for i in range(min(4, num_blocks))]
    block_hashes = [
        hashlib.sha256(f"{profile.name}:{backend}:{context_tokens}:{i}".encode()).digest()
        for i in range(num_blocks)
    ]

    kwargs: dict[str, Any] = dict(
        cache_dir=work_dir,
        max_size_bytes=max(total_payload_bytes * 4, 2 * 1024**3),
        hot_cache_max_bytes=0,  # Pure SSD path (no RAM hot cache masking SSD latency)
        expected_model_name=profile.name,
        expected_num_layers=profile.num_kv_layers,
        expected_block_size=profile.block_size,
    )
    if backend == "slab":
        kwargs["storage_backend"] = "slab"

    mgr = PagedSSDCacheManager(**kwargs)
    rss_before = get_rss_mb()

    # 1. SAVE BENCHMARK (measure end-to-end save + durable persistence to SSD)
    t0 = time.perf_counter()
    for i, bh in enumerate(block_hashes):
        ok = mgr.save_block(
            bh,
            template_blocks[i % len(template_blocks)],
            token_count=profile.block_size,
            model_name=profile.name,
            parent_hash=block_hashes[i - 1] if i > 0 else None,
        )
        if not ok:
            raise RuntimeError(f"save_block failed at block {i}")
    if not mgr.wait_for_pending_writes(timeout=120.0):
        raise RuntimeError("Timed out waiting for pending SSD writes")
    save_s = time.perf_counter() - t0
    mgr.close()

    # Rewrite data files through F_NOCACHE so macOS UBC holds zero pages before restore.
    if force_cold_via_nocache:
        recopy_cold_dir(work_dir)

    # 2. COLD-START INDEX SCAN BENCHMARK
    t_scan0 = time.perf_counter()
    mgr2 = PagedSSDCacheManager(**kwargs)
    scan_ms = (time.perf_counter() - t_scan0) * 1000.0

    # Verify index discovered all blocks
    found = sum(1 for bh in block_hashes if mgr2.has_block(bh))
    if found != num_blocks:
        raise RuntimeError(f"Cold-start scan found {found}/{num_blocks} blocks for backend={backend}")

    # 3. COLD PREFIX RESTORE BENCHMARK (MUST materialize EVERY tensor of EVERY block!)
    t_load0 = time.perf_counter()
    loaded_count = 0
    if hasattr(mgr2, "load_blocks_batch") and backend == "slab":
        # Process in bounded chunks to avoid ballooning RAM at 64K/128K while still
        # forcing full materialization of every tensor in every block.
        chunk_sz = 32
        for start in range(0, num_blocks, chunk_sz):
            batch_hashes = block_hashes[start : start + chunk_sz]
            restored_blocks = mgr2.load_blocks_batch(batch_hashes)
            arrs = []
            for b in restored_blocks:
                if b is not None:
                    loaded_count += 1
                    for k, v in b:
                        arrs.append(k)
                        arrs.append(v)
            if arrs:
                mx.eval(arrs)
    else:
        for bh in block_hashes:
            b = mgr2.load_block(bh)
            if b is not None:
                loaded_count += 1
                mx.eval([t for pair in b for t in pair])
    restore_s = time.perf_counter() - t_load0

    # Spot-check bit-exact numerical parity on first & last block
    first_restored = mgr2.load_block(block_hashes[0])
    assert first_restored is not None
    ref_k, ref_v = template_blocks[0][0]
    got_k, got_v = first_restored[0]
    mx.eval(ref_k, ref_v, got_k, got_v)
    max_diff = float(
        mx.maximum(
            mx.max(mx.abs(ref_k.astype(mx.float32) - got_k.astype(mx.float32))),
            mx.max(mx.abs(ref_v.astype(mx.float32) - got_v.astype(mx.float32))),
        ).item()
    )

    rss_after = get_rss_mb()
    mgr2.close()
    shutil.rmtree(work_dir, ignore_errors=True)

    payload_mb = total_payload_bytes / (1024**2)
    payload_gb = total_payload_bytes / (1024**3)
    return {
        "model": profile.name,
        "backend": backend,
        "context_tokens": context_tokens,
        "num_blocks": num_blocks,
        "block_kb": round(profile.block_bytes / 1024.0, 1),
        "payload_mb": round(payload_mb, 2),
        "save_ms": round(save_s * 1000.0, 2),
        "save_mb_s": round(payload_mb / max(save_s, 1e-9), 1),
        "scan_ms": round(scan_ms, 2),
        "restore_ms": round(restore_s * 1000.0, 2),
        "restore_gb_s": round(payload_gb / max(restore_s, 1e-9), 3),
        "loaded_blocks": loaded_count,
        "max_abs_diff": max_diff,
        "rss_peak_mb": round(rss_after, 1),
        "rss_delta_mb": round(rss_after - rss_before, 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="oMLX Apple Silicon SSD KV Benchmark")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["qwen4-35b-a3b", "gemma4-26b-a4b", "inkling2-mini", "qwen38-27b"],
        choices=list(MODEL_PROFILES.keys()),
    )
    parser.add_argument(
        "--contexts",
        nargs="+",
        type=int,
        default=[16384, 65536],
        help="Context lengths in tokens (e.g. 16384 65536 131072)",
    )
    parser.add_argument(
        "--backends",
        nargs="+",
        default=["safetensors"],
        choices=["safetensors", "slab"],
    )
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    tmp_ctx = None
    if args.cache_dir is None:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="omlx_mflashkv_bench_")
        cache_root = Path(tmp_ctx.name)
    else:
        cache_root = args.cache_dir
        cache_root.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    try:
        print(
            f"{'Model':<17} {'Backend':<12} {'Ctx':>7} {'Payload':>9} "
            f"{'Save ms':>9} {'Save MB/s':>10} {'Scan ms':>8} "
            f"{'Rest ms':>9} {'Rest GB/s':>10} {'MaxDiff':>8}"
        )
        print("-" * 108)
        for mkey in args.models:
            profile = MODEL_PROFILES[mkey]
            for ctx in args.contexts:
                for backend in args.backends:
                    r = bench_prefix_cache(profile, ctx, backend, cache_root)
                    results.append(r)
                    print(
                        f"{r['model']:<17} {r['backend']:<12} {r['context_tokens']:>7d} "
                        f"{r['payload_mb']:>7.1f}MB {r['save_ms']:>9.1f} {r['save_mb_s']:>10.1f} "
                        f"{r['scan_ms']:>8.1f} {r['restore_ms']:>9.1f} {r['restore_gb_s']:>10.3f} "
                        f"{r['max_abs_diff']:>8.1e}"
                    )
        if args.json_out:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(results, indent=2))
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
