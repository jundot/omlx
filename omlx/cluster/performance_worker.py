# SPDX-License-Identifier: Apache-2.0
"""Bounded synthetic MLX benchmark executed once on every cluster rank."""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import UTC, datetime
from typing import Any


def _evaluate(mx: Any, value: Any) -> None:
    mx.eval(value)


_DEFAULT_MATRIX_WIDTH = 4096
_DEFAULT_WORKING_SET_BYTES = 256 * 1024**2
_MAX_WORKING_SET_BYTES = 1024**3
_MAX_WEIGHT_BANKS = 64


def _weight_bank_count(width: int, working_set_bytes: int) -> int:
    """Choose distinct fp16 weight matrices without exceeding a positive working_set_bytes cap.

    ``working_set_bytes == 0`` explicitly selects single-matrix mode (1 bank of
    ``width x width`` fp16). Any positive budget smaller than one matrix raises
    ``ValueError`` rather than silently exceeding the requested cap.
    """
    if width < 1:
        raise ValueError(f"matrix width must be positive, got {width}")
    single_bytes = int(width) * int(width) * 2
    if working_set_bytes < 0:
        raise ValueError(
            f"working_set_bytes must be non-negative, got {working_set_bytes}"
        )
    if working_set_bytes == 0:
        return 1
    if working_set_bytes < single_bytes:
        raise ValueError(
            f"working_set_bytes ({working_set_bytes}) is smaller than one "
            f"{width}x{width} fp16 matrix ({single_bytes} bytes); "
            "use 0 for single-matrix mode"
        )
    banks = int(working_set_bytes) // single_bytes
    return min(_MAX_WEIGHT_BANKS, banks)


def _weight_rate(
    mx: Any,
    *,
    rows: int,
    width: int,
    warmup: int,
    iterations: int,
    working_set_bytes: int = _DEFAULT_WORKING_SET_BYTES,
) -> float:
    bank_count = _weight_bank_count(width, working_set_bytes)
    weights: list[Any] = []
    inputs: Any = None
    try:
        weights = [
            mx.random.uniform(low=-0.05, high=0.05, shape=(width, width)).astype(
                mx.float16
            )
            for _ in range(bank_count)
        ]
        inputs = mx.random.uniform(low=-0.05, high=0.05, shape=(rows, width)).astype(
            mx.float16
        )
        # Materialize weights and inputs before timing so warmup=0 never measures PRNG setup.
        _evaluate(mx, [*weights, inputs])
        total_bytes = sum(int(weight.nbytes) for weight in weights)
        for _ in range(warmup):
            _evaluate(mx, [inputs @ weight for weight in weights])
        started = time.perf_counter()
        for _ in range(iterations):
            _evaluate(mx, [inputs @ weight for weight in weights])
        elapsed = max(time.perf_counter() - started, 1e-9)
        return float(total_bytes * iterations / elapsed)
    finally:
        weights.clear()
        inputs = None
        clear_cache = getattr(mx, "clear_cache", None)
        if callable(clear_cache):
            clear_cache()


def _collective_measurements(
    mx: Any,
    *,
    payload_bytes: int,
    warmup: int,
    iterations: int,
) -> tuple[float, float]:
    for _ in range(warmup):
        _evaluate(mx, mx.distributed.all_sum(mx.array(1.0)))
    started = time.perf_counter()
    for _ in range(iterations):
        _evaluate(mx, mx.distributed.all_sum(mx.array(1.0)))
    latency = (time.perf_counter() - started) / iterations

    element_count = max(1, payload_bytes // 4)
    payload = mx.ones((element_count,), dtype=mx.float32)
    for _ in range(warmup):
        _evaluate(mx, mx.distributed.all_sum(payload))
    started = time.perf_counter()
    for _ in range(iterations):
        _evaluate(mx, mx.distributed.all_sum(payload))
    elapsed = max(time.perf_counter() - started, 1e-9)
    bandwidth = payload.nbytes * iterations / elapsed
    return float(latency), float(bandwidth)


def _run_probe(args: argparse.Namespace) -> dict[str, Any]:
    import mlx.core as mx

    from .jaccl_side_channel import init_cluster_group

    group = init_cluster_group(
        mx,
        backend="jaccl" if os.environ.get("MLX_JACCL_COORDINATOR") else None,
        strict=bool(os.environ.get("MLX_JACCL_COORDINATOR")),
    )
    rank = group.rank()
    barrier = mx.distributed.all_sum(mx.array(1), stream=mx.cpu)
    _evaluate(mx, barrier)
    working_set_bytes = int(
        getattr(args, "working_set_bytes", _DEFAULT_WORKING_SET_BYTES)
    )
    decode_rate = _weight_rate(
        mx,
        rows=1,
        width=args.matrix_width,
        warmup=args.warmup,
        iterations=args.iterations,
        working_set_bytes=working_set_bytes,
    )
    prefill_rate = _weight_rate(
        mx,
        rows=args.prefill_rows,
        width=args.matrix_width,
        warmup=args.warmup,
        iterations=args.iterations,
        working_set_bytes=working_set_bytes,
    )
    latency, bandwidth = _collective_measurements(
        mx,
        payload_bytes=args.payload_bytes,
        warmup=args.warmup,
        iterations=args.iterations,
    )
    _evaluate(mx, mx.distributed.all_sum(mx.array(1), stream=mx.cpu))
    return {
        "type": "performance_result",
        "rank": rank,
        "size": group.size(),
        "decode_weight_bytes_per_second": decode_rate,
        "prefill_weight_bytes_per_second": prefill_rate,
        "collective_latency_seconds": latency,
        "collective_bandwidth_bytes_per_second": bandwidth,
        "payload_bytes": args.payload_bytes,
        "matrix_width": args.matrix_width,
        "working_set_bytes": (
            _weight_bank_count(args.matrix_width, working_set_bytes)
            * args.matrix_width
            * args.matrix_width
            * 2
        ),
        "prefill_rows": args.prefill_rows,
        "samples": args.iterations,
        "measured_at": datetime.now(UTC).isoformat(),
    }


def run_probe(args: argparse.Namespace) -> dict[str, Any]:
    if not os.environ.get("MLX_JACCL_COORDINATOR"):
        return _run_probe(args)

    from .jaccl_lease import acquire_jaccl_communicator_lease

    with acquire_jaccl_communicator_lease(deployment_id="performance-probe"):
        return _run_probe(args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Internal oMLX performance probe")
    parser.add_argument("--payload-bytes", type=int, default=1024**2)
    parser.add_argument("--matrix-width", type=int, default=_DEFAULT_MATRIX_WIDTH)
    parser.add_argument(
        "--working-set-bytes",
        type=int,
        default=_DEFAULT_WORKING_SET_BYTES,
        help="Target fp16 weight working set in bytes (0 selects single-matrix mode)",
    )
    parser.add_argument("--prefill-rows", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=5)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not 4096 <= args.payload_bytes <= 64 * 1024**2:
        raise SystemExit("--payload-bytes must be between 4 KiB and 64 MiB")
    if not 128 <= args.matrix_width <= 8192:
        raise SystemExit("--matrix-width must be between 128 and 8192")
    if not 0 <= args.working_set_bytes <= _MAX_WORKING_SET_BYTES:
        raise SystemExit("--working-set-bytes must be between 0 and 1 GiB")
    single_matrix_bytes = args.matrix_width * args.matrix_width * 2
    if 0 < args.working_set_bytes < single_matrix_bytes:
        raise SystemExit(
            f"--working-set-bytes ({args.working_set_bytes}) must be 0 "
            f"(single-matrix mode) or at least one {args.matrix_width}x{args.matrix_width} "
            f"fp16 matrix ({single_matrix_bytes} bytes)"
        )
    if not 1 <= args.prefill_rows <= 1024:
        raise SystemExit("--prefill-rows must be between 1 and 1024")
    if not 0 <= args.warmup <= 20 or not 1 <= args.iterations <= 100:
        raise SystemExit("probe iteration counts are out of range")
    try:
        print(json.dumps(run_probe(args), sort_keys=True), flush=True)
    except Exception as exc:
        print(
            f"oMLX performance probe failed: {type(exc).__name__}: {exc}",
            flush=True,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
