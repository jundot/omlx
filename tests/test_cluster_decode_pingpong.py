# SPDX-License-Identifier: Apache-2.0
"""Tests for two-group ping-pong pipeline decode in omlx.cluster."""

from __future__ import annotations

import importlib
import json
import os
import socket
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import pytest

from omlx.cluster import inference_worker, runtime_optimizations
from omlx.cluster.launch import build_mlx_launch_argv
from omlx.cluster.performance import ExecutionSettings, execution_profile
from omlx.cluster.runtime_optimizations import (
    _cache_supports_pingpong,
    _extract_pingpong_row,
    _PingPongState,
    _recombine_pingpong_cache,
    _slice_batch_cache,
    install_runtime_optimizations,
)
from tests.test_cluster_pipeline_compat import _GLM5_NEXT_TEXT

mlx_generate = importlib.import_module("mlx_lm.generate")


class _ValidatedPipeline:
    pipeline_rank = 0
    pipeline_size = 2

    def __call__(self, inputs, cache=None):
        h = inputs
        if self.pipeline_rank != 0:
            h = mx.distributed.send(h, (self.pipeline_rank - 1) % self.pipeline_size)
        if self.pipeline_size > 1:
            h = mx.distributed.all_gather(h)[: h.shape[0]]
        return h


class _Group:
    def __init__(self, rank: int = 0, size: int = 2) -> None:
        self._rank = rank
        self._size = size

    def rank(self) -> int:
        return self._rank

    def size(self) -> int:
        return self._size


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _run_two_ranks(tmp_path: Path, worker_source: str, *worker_args: str) -> list[dict]:
    script = tmp_path / "worker.py"
    script.write_text(worker_source, encoding="utf-8")
    hostfile = tmp_path / "hosts.json"
    hostfile.write_text(
        json.dumps([f"127.0.0.1:{_free_port()}", f"127.0.0.1:{_free_port()}"]),
        encoding="utf-8",
    )
    procs = []
    for rank in (0, 1):
        env = dict(
            os.environ,
            MLX_RANK=str(rank),
            MLX_HOSTFILE=str(hostfile),
        )
        procs.append(
            subprocess.Popen(
                [sys.executable, str(script), *worker_args],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        )
    results = []
    try:
        for rank, proc in enumerate(procs):
            out, err = proc.communicate(timeout=90)
            assert (
                proc.returncode == 0
            ), f"rank {rank} failed (rc={proc.returncode}):\n{err}"
            lines = [line for line in out.splitlines() if line.strip()]
            assert lines, f"rank {rank} produced no output:\n{err}"
            results.append(json.loads(lines[-1]))
    except Exception:
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
        raise
    return results


def test_execution_settings_and_launch_cli_round_trip_pingpong():
    default = execution_profile("balanced")
    assert default.pipeline_decode_pingpong is False
    assert default.to_dict()["pipeline_decode_pingpong"] is False

    enabled = replace(default, pipeline_decode_pingpong=True)
    rebuilt = ExecutionSettings.from_dict(enabled.to_dict())
    assert rebuilt.pipeline_decode_pingpong is True

    parser = inference_worker.build_parser()
    base_cli = [
        "--model",
        "/tmp/m",
        "--backend",
        "ring",
        "--port",
        "8000",
        "--deployment-id",
        "dep-1",
        "--plan-hash",
        "hash-1",
        "--plan",
        "/tmp/plan.json",
    ]
    parsed_off = parser.parse_args(base_cli)
    assert (
        inference_worker._execution_settings(parsed_off).pipeline_decode_pingpong
        is False
    )

    parsed_on = parser.parse_args([*base_cli, "--pipeline-decode-pingpong"])
    assert (
        inference_worker._execution_settings(parsed_on).pipeline_decode_pingpong is True
    )

    from omlx.cluster.deployment import ClusterDeployment, ClusterHost
    from omlx.cluster.planner import PipelineAssignment

    assignments = (
        PipelineAssignment("local", 0, 3, 8, 5, 1, 1, 16),
        PipelineAssignment("peer", 1, 0, 3, 3, 1, 1, 8),
    )
    hosts = (
        ClusterHost("local", "127.0.0.1", ("10.0.0.1",)),
        ClusterHost("peer", "user@peer.local", ("10.0.0.2",)),
    )
    dep_off = ClusterDeployment(
        deployment_id="dep-off",
        model="org/model",
        backend="ring",
        hosts=hosts,
        assignments=assignments,
        plan_hash="a" * 64,
        execution=default,
    )
    argv_off = build_mlx_launch_argv(
        dep_off,
        hostfile=Path("/tmp/hosts.json"),
        api_port=8000,
        collective_port=18000,
        python_executable=sys.executable,
        state_dir="/tmp/state",
    )
    assert "--pipeline-decode-pingpong" not in argv_off

    dep_on = replace(dep_off, deployment_id="dep-on", execution=enabled)
    argv_on = build_mlx_launch_argv(
        dep_on,
        hostfile=Path("/tmp/hosts.json"),
        api_port=8000,
        collective_port=18000,
        python_executable=sys.executable,
        state_dir="/tmp/state",
    )
    assert "--pipeline-decode-pingpong" in argv_on


def test_pingpong_capability_gating_and_patch_restoration(monkeypatch):
    monkeypatch.setattr(
        runtime_optimizations, "_agree_across_ranks", lambda group, local: dict(local)
    )
    model = SimpleNamespace(model=_ValidatedPipeline())
    orig_extract = mlx_generate.GenerationBatch.extract_cache
    orig_filter = mlx_generate.GenerationBatch.filter
    orig_extend = mlx_generate.GenerationBatch.extend

    # Disabled by default: leaves extract/filter/extend untouched.
    with install_runtime_optimizations(
        model, _Group(0, 2), execution_profile("balanced"), batchable=True
    ) as caps:
        assert caps["pipeline_decode_pingpong"]["enabled"] is False
        assert caps["pipeline_decode_pingpong"]["active"] is False
        assert mlx_generate.GenerationBatch.extract_cache is orig_extract
        assert mlx_generate.GenerationBatch.filter is orig_filter
        assert mlx_generate.GenerationBatch.extend is orig_extend

    # Enabled on 2-rank pipeline without MTP: active and restored on exit.
    enabled = replace(execution_profile("balanced"), pipeline_decode_pingpong=True)
    with install_runtime_optimizations(
        model, _Group(0, 2), enabled, batchable=True
    ) as caps:
        assert caps["pipeline_decode_pingpong"]["enabled"] is True
        assert caps["pipeline_decode_pingpong"]["active"] is True
        assert mlx_generate.GenerationBatch.extract_cache is not orig_extract
        assert mlx_generate.GenerationBatch.filter is not orig_filter
        assert mlx_generate.GenerationBatch.extend is not orig_extend

    assert mlx_generate.GenerationBatch.extract_cache is orig_extract
    assert mlx_generate.GenerationBatch.filter is orig_filter
    assert mlx_generate.GenerationBatch.extend is orig_extend

    # Disabled when MTP is active.
    with_mtp = replace(enabled, mtp=True)
    with install_runtime_optimizations(
        model, _Group(0, 2), with_mtp, batchable=True
    ) as caps:
        assert caps["pipeline_decode_pingpong"]["active"] is False
        assert "MTP" in caps["pipeline_decode_pingpong"]["reason"]

    # Disabled when world_size != 2.
    with install_runtime_optimizations(
        model, _Group(0, 3), enabled, batchable=True
    ) as caps:
        assert caps["pipeline_decode_pingpong"]["active"] is False
        assert "world_size == 2" in caps["pipeline_decode_pingpong"]["reason"]

    # Disabled for pure tensor parallelism.
    with install_runtime_optimizations(
        model, _Group(0, 2), enabled, batchable=True, pipeline_parallel=False
    ) as caps:
        assert caps["pipeline_decode_pingpong"]["active"] is False


def test_pingpong_cache_helpers_fail_closed_on_unsplittable_or_empty_cache():
    from mlx_lm.models.cache import BatchKVCache

    assert _cache_supports_pingpong([]) is False
    assert _cache_supports_pingpong([SimpleNamespace(state=mx.array([0]))]) is False
    # Empty BatchKVCache (e.g. concurrent 1-token prompts) must fail closed.
    assert _cache_supports_pingpong([BatchKVCache([0, 0])]) is False


def test_pingpong_cache_split_extract_recombine_on_glm5_next_caches():
    from omlx.patches.glm5_next_mlx_lm import apply_glm5_next_mlx_lm_patch

    assert apply_glm5_next_mlx_lm_patch()
    from mlx_lm.models import glm5_next

    args = glm5_next.ModelArgs.from_dict(
        {"model_type": "glm5_next", "text_config": _GLM5_NEXT_TEXT}
    )
    model = glm5_next.Model(args)
    singles = [model.make_cache() for _ in range(4)]
    for idx, cache in enumerate(singles):
        out = model(mx.random.randint(0, 1024, (1, 8 + idx * 2)), cache=cache)
        mx.eval(out, [c.state for c in cache])
    merged = [
        type(singles[0][layer]).merge([single[layer] for single in singles])
        for layer in range(len(singles[0]))
    ]
    assert _cache_supports_pingpong(merged) is True

    state = _PingPongState(
        uids=("u0", "u1", "u2", "u3"),
        mid=2,
        cache_a=_slice_batch_cache(merged, [0, 1]),
        cache_b=_slice_batch_cache(merged, [2, 3]),
    )
    recombined = _recombine_pingpong_cache(state)
    assert len(recombined) == len(merged)
    assert _cache_supports_pingpong(recombined) is True

    row2 = _extract_pingpong_row(state, 2)
    assert len(row2) == len(merged)


def test_pingpong_steady_state_splits_once_not_per_token(monkeypatch):
    """Steady-state decode reuses split sub-caches without re-splitting per step."""

    monkeypatch.setattr(
        runtime_optimizations, "_agree_across_ranks", lambda group, local: dict(local)
    )
    monkeypatch.setattr(mx.distributed, "all_sum", lambda value, group=None: value)

    class _FakeCache:
        def __init__(self, rows: list[int]) -> None:
            self.rows = list(rows)
            self.state = mx.array(self.rows)

        def extract(self, idx: int) -> _FakeCache:
            return _FakeCache([self.rows[idx]])

        @classmethod
        def merge(cls, parts: list[_FakeCache]) -> _FakeCache:
            return cls([row for part in parts for row in part.rows])

    class _CountingModel:
        def __init__(self) -> None:
            self.model = _ValidatedPipeline()
            self.seen_batches: list[int] = []

        def __call__(self, inputs, cache=None):
            self.seen_batches.append(int(inputs.shape[0]))
            batch = int(inputs.shape[0])
            return mx.zeros((batch, 1, 16), dtype=mx.float32)

    split_calls = 0
    orig_slice = runtime_optimizations._slice_batch_cache

    def counting_slice(prompt_cache, indices):
        nonlocal split_calls
        split_calls += 1
        return orig_slice(prompt_cache, indices)

    monkeypatch.setattr(runtime_optimizations, "_slice_batch_cache", counting_slice)

    model = _CountingModel()
    settings = replace(execution_profile("balanced"), pipeline_decode_pingpong=True)
    with install_runtime_optimizations(
        model, _Group(0, 2), settings, batchable=True
    ) as caps:
        assert caps["pipeline_decode_pingpong"]["active"] is True
        initial_merged = _FakeCache([0, 1, 2, 3])
        batch = SimpleNamespace(
            model=model,
            uids=["a", "b", "c", "d"],
            prompt_cache=[initial_merged],
            _next_tokens=mx.array([1, 2, 3, 4], dtype=mx.uint32),
            _next_logprobs=[mx.zeros((16,)) for _ in range(4)],
            _current_tokens=None,
            _current_logprobs=None,
            logits_processors=[[] for _ in range(4)],
            samplers=[None for _ in range(4)],
            fallback_sampler=lambda lp: mx.argmax(lp, axis=-1).astype(mx.uint32),
            tokens=[[] for _ in range(4)],
            _token_context=[None for _ in range(4)],
        )
        for _ in range(5):
            mlx_generate.GenerationBatch._step(batch)

    # 2 calls on step 1 (group A + group B), 0 calls on steps 2..5.
    assert split_calls == 2
    assert model.seen_batches == [2] + [2, 2] * 4
    # Superseded merged cache is released at split time (no 2x KV retention).
    assert initial_merged not in batch.prompt_cache


_PINGPONG_PARITY_WORKER = r"""
import json
import sys
import mlx.core as mx

group = mx.distributed.init(backend="ring", strict=True)
rank = group.rank()

from mlx_lm.generate import BatchGenerator
from omlx.cluster.performance import execution_profile
from omlx.cluster.planner import PipelineAssignment, install_unequal_pipeline_plan
from omlx.cluster.runtime_optimizations import (
    install_runtime_optimizations,
    wait_for_pipeline_peers_on_host,
)
from omlx.patches.glm5_next_mlx_lm import apply_glm5_next_mlx_lm_patch
assert apply_glm5_next_mlx_lm_patch()
from mlx_lm.models import glm5_next
from mlx_vlm.models.glm5_next import language

text = json.loads(sys.argv[1])
scenario = sys.argv[2]
args = glm5_next.ModelArgs.from_dict({"model_type": "glm5_next", "text_config": text})

def build():
    mx.random.seed(11)
    m = glm5_next.Model(args)
    mx.eval(m.parameters())
    return m

def single_process_greedy(prompt, n_tokens):
    lm = build().language_model
    lm.model.__class__ = language.Glm5NextModel
    cache = lm.make_cache()
    logits = lm(mx.array([prompt]), cache=cache).logits
    out = []
    for _ in range(n_tokens):
        tok = mx.argmax(logits[:, -1], -1)
        out.append(int(tok.item()))
        logits = lm(tok[None], cache=cache).logits
    return out

def run_cluster(
    prompts,
    max_tokens,
    *,
    pingpong: bool,
    rank_zero_logits: bool = True,
    cancel_after=None,
    late_join=None,
):
    model = build()
    if not rank_zero_logits:
        model._omlx_supports_rank_zero_logits = False
    plan = (
        PipelineAssignment("a", 0, 3, 5, 1, 0, 0, 1),
        PipelineAssignment("b", 1, 0, 3, 1, 0, 0, 1),
    )
    with install_unequal_pipeline_plan(plan):
        model.model.pipeline(group)
    settings = execution_profile("balanced")
    from dataclasses import replace
    settings = replace(settings, pipeline_decode_pingpong=pingpong)
    with (
        install_runtime_optimizations(
            model, group, settings, batchable=True, pipeline_parallel=True
        ) as caps,
        wait_for_pipeline_peers_on_host(model),
    ):
        assert caps["pipeline_decode_pingpong"]["active"] is pingpong
        gen = BatchGenerator(model, stop_tokens=set(), prefill_step_size=64)
        uids = gen.insert(prompts, max_tokens)
        outputs = {u: [] for u in uids}
        finished_caches = {}
        step = 0
        late_inserted = False
        cancelled = False
        while True:
            prompt_resps, gen_resps = gen.next()
            if not prompt_resps and not gen_resps:
                if late_join and not late_inserted:
                    new_uids = gen.insert(late_join[0], late_join[1])
                    for u in new_uids:
                        outputs[u] = []
                    uids.extend(new_uids)
                    late_inserted = True
                    continue
                break
            if not gen_resps:
                continue
            step += 1
            for r in gen_resps:
                outputs[r.uid].append(r.token)
                if r.finish_reason is not None and r.prompt_cache is not None:
                    finished_caches[r.uid] = len(r.prompt_cache)
            if cancel_after is not None and not cancelled and step == cancel_after:
                gen.remove([uids[1]])
                cancelled = True
            if late_join and not late_inserted and step == 3:
                new_uids = gen.insert(late_join[0], late_join[1])
                for u in new_uids:
                    outputs[u] = []
                uids.extend(new_uids)
                late_inserted = True
        return [outputs[u] for u in uids], finished_caches

mx.random.seed(7)
prompts = [mx.random.randint(0, 1024, (14 + i * 3,)).tolist() for i in range(4)]

if scenario == "two_streams":
    ref = [single_process_greedy(prompts[i], 10) for i in range(2)]
    pp_out, pp_caches = run_cluster(prompts[:2], [10, 10], pingpong=True)
    plain_out, _ = run_cluster(prompts[:2], [10, 10], pingpong=False)
    assert pp_out == plain_out == ref, f"mismatch: pp={pp_out} plain={plain_out} ref={ref}"
    assert len(pp_caches) == 2
elif scenario == "four_uneven":
    limits = [5, 11, 7, 13]
    ref = [single_process_greedy(prompts[i], limits[i]) for i in range(4)]
    pp_out, pp_caches = run_cluster(prompts, limits, pingpong=True)
    plain_out, _ = run_cluster(prompts, limits, pingpong=False)
    assert pp_out == plain_out == ref, f"mismatch: pp={pp_out} plain={plain_out} ref={ref}"
    assert len(pp_caches) == 4
elif scenario == "four_uneven_no_rank_zero_logits":
    limits = [5, 11, 7, 13]
    ref = [single_process_greedy(prompts[i], limits[i]) for i in range(4)]
    pp_out, pp_caches = run_cluster(
        prompts, limits, pingpong=True, rank_zero_logits=False
    )
    assert pp_out == ref, f"no_rzl mismatch: pp={pp_out} ref={ref}"
    assert len(pp_caches) == 4
elif scenario == "mid_cancel":
    limits = [10, 10, 10, 10]
    ref = [single_process_greedy(prompts[i], limits[i]) for i in range(4)]
    pp_out, pp_caches = run_cluster(prompts, limits, pingpong=True, cancel_after=3)
    assert len(pp_out[1]) == 3
    for idx in (0, 2, 3):
        assert pp_out[idx] == ref[idx], f"stream {idx} mismatch: {pp_out[idx]} != {ref[idx]}"
elif scenario == "late_join":
    ref = [single_process_greedy(prompts[i], 9) for i in range(4)]
    pp_out, pp_caches = run_cluster(
        prompts[:2], [9, 9], pingpong=True, late_join=(prompts[2:], [9, 9])
    )
    assert pp_out == ref, f"late_join mismatch: {pp_out} != {ref}"
    assert len(pp_caches) == 4
else:
    raise ValueError(scenario)

print(json.dumps({"rank": rank, "scenario": scenario, "ok": True}), flush=True)
"""


@pytest.mark.slow
@pytest.mark.parametrize(
    "scenario",
    [
        "two_streams",
        "four_uneven",
        "four_uneven_no_rank_zero_logits",
        "mid_cancel",
        "late_join",
    ],
)
def test_glm5_next_pingpong_decode_parity_and_lifecycle(tmp_path, scenario):
    results = _run_two_ranks(
        tmp_path, _PINGPONG_PARITY_WORKER, json.dumps(_GLM5_NEXT_TEXT), scenario
    )
    assert [r["rank"] for r in results] == [0, 1]
    assert all(r["ok"] for r in results)
