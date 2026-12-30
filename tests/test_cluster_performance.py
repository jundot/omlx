# SPDX-License-Identifier: Apache-2.0
"""Performance-aware planner, launch probe, and runtime capability tests."""

import importlib
import json
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import pytest

from omlx.cluster import runtime_optimizations
from omlx.cluster.deployment import ClusterDeployment, ClusterHost
from omlx.cluster.launch import DistributedLaunchError, run_cluster_performance_probe
from omlx.cluster.performance import (
    NodePerformanceProfile,
    execution_profile,
    performance_profiles_from_records,
    tune_execution_settings,
)
from omlx.cluster.planner import (
    ModelLayout,
    NodeBudget,
    PipelineAssignment,
    plan_unequal_pipeline,
)
from omlx.cluster.runtime_optimizations import (
    _agree_across_ranks,
    install_runtime_optimizations,
    pipeline_prefill_schedule,
    wait_for_pipeline_peers_on_host,
)

mlx_generate = importlib.import_module("mlx_lm.generate")


@pytest.fixture(autouse=True)
def _ranks_agree(monkeypatch):
    """The fake two-rank groups below cannot run a real collective, so model a
    cluster whose other ranks validated exactly what this rank did."""
    monkeypatch.setattr(
        runtime_optimizations,
        "_agree_across_ranks",
        lambda group, local: dict(local),
    )


def _profile(node_id: str, rank: int, rate: float) -> NodePerformanceProfile:
    return NodePerformanceProfile(
        node_id=node_id,
        rank=rank,
        decode_weight_bytes_per_second=rate,
        prefill_weight_bytes_per_second=rate,
        collective_latency_seconds=0.001,
        collective_bandwidth_bytes_per_second=10_000,
        backend="ring",
        measured_at="2026-07-26T12:00:00+00:00",
        samples=5,
    )


def test_performance_planner_prefers_faster_node_without_exceeding_memory():
    model = ModelLayout(
        source="test",
        fixed_weight_bytes=0,
        layer_weight_bytes=(10,) * 8,
        activation_bytes_per_token=2,
    )
    plan = plan_unequal_pipeline(
        model,
        [
            NodeBudget(
                "slow",
                100,
                rank=0,
                performance=_profile("slow", 0, 10),
            ),
            NodeBudget(
                "fast",
                100,
                rank=1,
                performance=_profile("fast", 1, 40),
            ),
        ],
    )

    slow, fast = plan.assignments
    assert plan.optimization == "performance"
    assert fast.layer_count > slow.layer_count
    assert all(item.headroom_bytes >= 0 for item in plan.assignments)
    assert all(item.predicted_stage_seconds is not None for item in plan.assignments)
    assert plan.to_dict()["strategy"].startswith("performance_aware")


def test_partial_measurements_fall_back_to_original_memory_objective():
    model = ModelLayout(
        source="test",
        fixed_weight_bytes=0,
        layer_weight_bytes=(10,) * 8,
    )
    plan = plan_unequal_pipeline(
        model,
        [
            NodeBudget(
                "first",
                100,
                rank=0,
                performance=_profile("first", 0, 10),
            ),
            NodeBudget("second", 100, rank=1),
        ],
    )

    assert plan.optimization == "memory"
    assert [item.layer_count for item in plan.assignments] == [4, 4]
    assert all(item.predicted_stage_seconds is None for item in plan.assignments)


def test_execution_tuner_reduces_concurrency_and_caps_prompt_cache():
    settings = execution_profile("throughput")
    assignments = [
        SimpleNamespace(headroom_bytes=3 * 1024**3),
        SimpleNamespace(headroom_bytes=20 * 1024**3),
    ]

    tuned = tune_execution_settings(settings, assignments, backend="jaccl")

    assert tuned.decode_concurrency == 2
    assert tuned.prompt_concurrency == 1
    assert tuned.prefill_step_size == 512
    assert tuned.pipeline_microbatch_size == 1
    assert tuned.prompt_cache_size == 2
    assert tuned.prompt_cache_bytes is None
    assert tuned.ring_connections_per_ip == 1
    assert "critical headroom" in tuned.tuning_reason
    assert "prompt cache byte budget disabled" in tuned.tuning_reason


def test_prompt_cache_bytes_stay_disabled_when_auto_tuning_is_disabled():
    settings = replace(
        execution_profile("throughput", auto_tune=False),
        prompt_cache_size=16,
        prompt_cache_bytes=8 * 1024**3,
    )

    tuned = tune_execution_settings(
        settings,
        [
            SimpleNamespace(headroom_bytes=3 * 1024**3),
            SimpleNamespace(headroom_bytes=20 * 1024**3),
        ],
        backend="jaccl",
    )

    assert tuned.decode_concurrency == settings.decode_concurrency
    assert tuned.prompt_cache_size == 16
    assert tuned.prompt_cache_bytes is None
    assert "prompt cache byte budget disabled" in tuned.tuning_reason


def test_performance_profiles_reject_nonfinite_measurements():
    payload = _profile("node", 0, 10).to_dict()
    payload["decode_weight_bytes_per_second"] = float("nan")

    with pytest.raises(ValueError, match="finite positive"):
        NodePerformanceProfile.from_dict(payload)


def _deployment() -> ClusterDeployment:
    return ClusterDeployment(
        deployment_id="probe",
        model="org/model",
        backend="ring",
        hosts=(
            ClusterHost("local", "127.0.0.1", ("10.0.0.1",)),
            ClusterHost("peer", "peer.local", ("10.0.0.2",)),
        ),
        assignments=(
            PipelineAssignment("local", 0, 2, 4, 20, 0, 0, 100),
            PipelineAssignment("peer", 1, 0, 2, 20, 0, 0, 100),
        ),
        plan_hash="a" * 64,
        execution=replace(
            execution_profile("balanced"),
            ring_connections_per_ip=3,
        ),
    )


def test_cluster_performance_probe_uses_ring_connections_and_validates_ranks():
    def runner(argv, *, timeout, env):
        assert timeout == 12.0
        assert argv[argv.index("--connections-per-ip") + 1] == "3"
        assert "omlx.cluster.performance_worker" in argv
        assert env["SSH_ASKPASS_REQUIRE"] == "never"
        records = [
            {
                "type": "performance_result",
                "rank": rank,
                "size": 2,
                "decode_weight_bytes_per_second": 100 + rank,
                "prefill_weight_bytes_per_second": 200 + rank,
                "collective_latency_seconds": 0.001,
                "collective_bandwidth_bytes_per_second": 10_000,
                "samples": 5,
                "measured_at": "2026-07-26T12:00:00+00:00",
            }
            for rank in (0, 1)
        ]
        return subprocess.CompletedProcess(
            argv,
            0,
            stdout="\n".join(json.dumps(record) for record in records),
            stderr="",
        )

    report = run_cluster_performance_probe(
        _deployment(),
        timeout=12.0,
        python_executable="/opt/omlx/bin/python",
        runner=runner,
    )

    assert report["ok"] is True
    assert report["connections_per_ip"] == 3
    profiles = performance_profiles_from_records(
        [
            {"type": "noise"},
            *[
                {"type": "performance_result"} | profile
                for profile in report["profiles"]
            ],
        ],
        node_ids=("local", "peer"),
        backend="ring",
    )
    assert [profile.rank for profile in profiles] == [0, 1]


def test_cluster_performance_probe_never_passes_ring_connections_to_jaccl():
    deployment = replace(
        _deployment(),
        backend="jaccl",
        hosts=(
            ClusterHost(
                "local",
                "127.0.0.1",
                ("10.0.0.1",),
                (None, "rdma_en5"),
            ),
            ClusterHost(
                "peer",
                "peer.local",
                ("10.0.0.2",),
                ("rdma_en5", None),
            ),
        ),
    )

    def runner(argv, *, timeout, env):
        assert "--connections-per-ip" not in argv
        records = [
            {
                "type": "performance_result",
                "rank": rank,
                "size": 2,
                "decode_weight_bytes_per_second": 100 + rank,
                "prefill_weight_bytes_per_second": 200 + rank,
                "collective_latency_seconds": 0.001,
                "collective_bandwidth_bytes_per_second": 10_000,
                "samples": 5,
                "measured_at": "2026-07-26T12:00:00+00:00",
            }
            for rank in (0, 1)
        ]
        return subprocess.CompletedProcess(
            argv,
            0,
            stdout="\n".join(json.dumps(record) for record in records),
            stderr="",
        )

    report = run_cluster_performance_probe(deployment, runner=runner)

    assert report["ok"] is True
    assert report["backend"] == "jaccl"
    assert report["connections_per_ip"] == 1


@pytest.mark.parametrize("coordinator_ip", [None, "10.0.2.1"])
def test_ranks_learn_their_route_to_rank_zero_from_the_hostfile(coordinator_ip):
    hosts = (
        {"node_id": "local", "ssh": "127.0.0.1", "ips": ["10.0.1.1"]},
        {"node_id": "studio", "ssh": "studio.local", "ips": ["10.0.1.2"]},
        {
            "node_id": "mini",
            "ssh": "mini.local",
            "ips": ["10.0.2.3"],
            "coordinator_ip": coordinator_ip,
        },
    )
    deployment = replace(
        _deployment(),
        hosts=tuple(ClusterHost.from_dict(host) for host in hosts),
        assignments=(
            PipelineAssignment("local", 0, 4, 6, 20, 0, 0, 100),
            PipelineAssignment("studio", 1, 2, 4, 20, 0, 0, 100),
            PipelineAssignment("mini", 2, 0, 2, 20, 0, 0, 100),
        ),
    )
    launched = {}

    def runner(argv, *, timeout, env):
        hostfile = json.loads(Path(argv[argv.index("--hostfile") + 1]).read_text())
        exported = dict(item.split("=", 1) for item in hostfile["envs"])
        launched["exported"] = exported.get("OMLX_COORDINATOR_ADDRESSES")
        return subprocess.CompletedProcess(argv, 1, stdout="", stderr="")

    with pytest.raises(DistributedLaunchError):
        run_cluster_performance_probe(deployment, runner=runner)

    exported = None if coordinator_ip is None else "10.0.1.1,10.0.1.1,10.0.2.1"
    assert launched == {"exported": exported}


class _ValidatedPipeline:
    pipeline_rank = 0
    pipeline_size = 2

    def __init__(self):
        self.seen = []

    def __call__(self, value, cache=None):
        pipeline_rank = self.pipeline_rank
        pipeline_size = self.pipeline_size
        self.seen.append(value.tolist())
        if pipeline_rank != 0:
            value = mx.distributed.send(
                value,
                (pipeline_rank - 1) % pipeline_size,
            )
        if pipeline_size > 1:
            value = mx.distributed.all_gather(value)
        return value


class _Group:
    @staticmethod
    def rank():
        return 0

    @staticmethod
    def size():
        return 2


class _WorkerGroup:
    @staticmethod
    def rank():
        return 1

    @staticmethod
    def size():
        return 2


def test_sampling_rank_optimization_is_capability_gated_and_restored():
    settings = replace(
        execution_profile("balanced"),
        sampling_rank_only=True,
    )
    model = SimpleNamespace(model=_ValidatedPipeline())
    original_gather = mx.distributed.all_gather
    original_send = mx.distributed.send
    original_call = _ValidatedPipeline.__call__
    original_step = mlx_generate.GenerationBatch._step
    original_prompt = mlx_generate.PromptProcessingBatch.prompt

    with install_runtime_optimizations(
        model,
        _Group(),
        settings,
        batchable=True,
    ) as capabilities:
        assert capabilities["sampling_rank_only"]["active"] is True
        assert capabilities["rank_zero_logits"]["active"] is False
        assert capabilities["pipeline_prefill_overlap"]["active"] is True, (
            capabilities["pipeline_prefill_overlap"]["reason"]
        )
        assert mx.distributed.all_gather is not original_gather
        assert mx.distributed.send is not original_send
        assert _ValidatedPipeline.__call__ is not original_call
        assert mlx_generate.GenerationBatch._step is not original_step
        assert mlx_generate.PromptProcessingBatch.prompt is not original_prompt

    assert mx.distributed.all_gather is original_gather
    assert mx.distributed.send is original_send
    assert _ValidatedPipeline.__call__ is original_call
    assert mlx_generate.GenerationBatch._step is original_step
    assert mlx_generate.PromptProcessingBatch.prompt is original_prompt


def test_capability_vote_keeps_only_what_every_rank_supports(monkeypatch):
    class Group:
        @staticmethod
        def size():
            return 3

    local = {"prompt": True, "rank_zero_logits": False, "sampling": True}
    # The other two ranks support prompt overlap and sampling, but one of them
    # rejects sampling, so only prompt overlap survives. Votes are sorted by name.
    others = mx.array([2, 0, 1], dtype=mx.int32)
    monkeypatch.setattr(
        mx.distributed,
        "all_sum",
        lambda votes, group=None: votes + others,
    )

    assert _agree_across_ranks(Group(), local) == {
        "prompt": True,
        "rank_zero_logits": False,
        "sampling": False,
    }


def test_rank_zero_sampling_stays_off_when_another_rank_cannot_use_it(monkeypatch):
    """#3521: a rank that takes the token all-sum path while its peer runs
    MLX-LM's hidden-state gather deadlocks both, so no rank may enable it alone."""
    settings = replace(
        execution_profile("balanced"),
        sampling_rank_only=True,
    )
    model = SimpleNamespace(model=_ValidatedPipeline())
    original_gather = mx.distributed.all_gather
    original_send = mx.distributed.send
    original_step = mlx_generate.GenerationBatch._step
    votes = []

    def peer_rejects_sampling(group, local):
        votes.append(dict(local))
        return {**local, "sampling": False}

    monkeypatch.setattr(
        runtime_optimizations, "_agree_across_ranks", peer_rejects_sampling
    )

    with install_runtime_optimizations(
        model,
        _WorkerGroup(),
        settings,
        batchable=True,
    ) as capabilities:
        assert votes == [{"prompt": True, "rank_zero_logits": False, "sampling": True}]
        sampling = capabilities["sampling_rank_only"]
        assert sampling["active"] is False
        assert "another rank" in sampling["reason"]
        assert capabilities["pipeline_prefill_overlap"]["active"] is False
        assert mx.distributed.all_gather is original_gather
        assert mx.distributed.send is original_send
        assert mlx_generate.GenerationBatch._step is original_step


def test_worker_rank_skips_vocab_projection_when_adapter_declares_contract(
    monkeypatch,
):
    class Cache:
        state = mx.array([0])

    class RankLocalLogitsModel:
        _omlx_supports_rank_zero_logits = True
        _omlx_output_vocab_size = 32

        def __init__(self):
            self.model = _ValidatedPipeline()
            self.model.pipeline_rank = 1
            self.calls = []

        def __call__(self, value, cache=None, skip_logits=False):
            self.calls.append(skip_logits)
            value = self.model(value, cache=cache)
            if skip_logits:
                return None
            return mx.zeros((*value.shape, self._omlx_output_vocab_size))

    class Batch:
        def __init__(self, model):
            self.model = model
            self.uids = [1]
            self.prompt_cache = [Cache()]
            self.tokens = [[]]
            self.samplers = [None]
            self.fallback_sampler = lambda value: mx.argmax(value, axis=-1)
            self.logits_processors = [[]]
            self.state_machines = []
            self.max_tokens = [2]
            self._current_tokens = None
            self._current_logprobs = []
            self._next_tokens = mx.array([3], dtype=mx.uint32)
            self._next_logprobs = []
            self._token_context = []
            self._num_tokens = [0]
            self._matcher_states = []

    model = RankLocalLogitsModel()
    batch = Batch(model)
    settings = replace(
        execution_profile("balanced"),
        sampling_rank_only=True,
    )
    monkeypatch.setattr(
        mx.distributed,
        "all_sum",
        lambda value, group=None: value,
    )
    monkeypatch.setattr(mx.distributed, "send", lambda value, *_a, **_k: value)
    monkeypatch.setattr(mx.distributed, "all_gather", lambda value, **_k: value)
    monkeypatch.setattr(mx, "async_eval", lambda *_values: None)

    with install_runtime_optimizations(
        model,
        _WorkerGroup(),
        settings,
        batchable=True,
    ) as capabilities:
        assert capabilities["rank_zero_logits"]["active"] is True
        mlx_generate.GenerationBatch._step(batch)

    assert model.calls == [True]
    assert len(batch._next_logprobs) == 1
    assert batch._next_logprobs[0].shape == (32,)


@pytest.mark.parametrize("group", [_Group(), _WorkerGroup()])
def test_token_all_sum_is_scheduled_after_the_logprob_graph(monkeypatch, group):
    """#4743: with the token all-sum scheduled first, a CUDA rank deadlocks.
    The CPU stream finishes the collective, but its event-signal kernel launch
    blocks while the GPU spins waiting for that signal."""

    class Cache:
        state = mx.array([0])

    class LogitsModel:
        def __init__(self):
            self.model = _ValidatedPipeline()
            self.model.pipeline_rank = group.rank()

        def __call__(self, value, cache=None):
            value = self.model(value, cache=cache)
            return mx.zeros((*value.shape, 32))

    class Batch:
        def __init__(self, model):
            self.model = model
            self.uids = [1]
            self.prompt_cache = [Cache()]
            self.tokens = [[]]
            self.samplers = [None]
            self.fallback_sampler = lambda value: mx.argmax(value, axis=-1)
            self.logits_processors = [[]]
            self.state_machines = []
            self.max_tokens = [2]
            self._current_tokens = None
            self._current_logprobs = []
            self._next_tokens = mx.array([3], dtype=mx.uint32)
            self._next_logprobs = []
            self._token_context = []
            self._num_tokens = [0]
            self._matcher_states = []

    scheduled = []
    batch = Batch(LogitsModel())
    settings = replace(
        execution_profile("balanced"),
        sampling_rank_only=True,
    )
    monkeypatch.setattr(mx.distributed, "all_sum", lambda value, group=None: value)
    monkeypatch.setattr(mx.distributed, "send", lambda value, *_a, **_k: value)
    monkeypatch.setattr(mx.distributed, "all_gather", lambda value, **_k: value)
    monkeypatch.setattr(mx, "async_eval", lambda *values: scheduled.append(values))

    with install_runtime_optimizations(
        batch.model,
        group,
        settings,
        batchable=True,
    ) as capabilities:
        assert capabilities["sampling_rank_only"]["active"] is True
        mlx_generate.GenerationBatch._step(batch)

    assert len(scheduled) == 1
    assert scheduled[0][0] is batch._next_logprobs
    assert scheduled[0][-1] is batch._next_tokens


def test_pipeline_prefill_schedule_has_equal_fill_and_drain_timeline():
    schedules = [
        pipeline_prefill_schedule(10, 4, rank=rank, world_size=3)
        for rank in range(3)
    ]

    assert {len(schedule) for schedule in schedules} == {5}
    # MLX-LM runs the first stage on the highest rank and the final stage on
    # rank zero, so the Exo fill/drain offset is mirrored.
    assert [(slot.start, slot.end) for slot in schedules[0]] == [
        (None, None),
        (None, None),
        (0, 4),
        (4, 8),
        (8, 10),
    ]
    assert [(slot.start, slot.end) for slot in schedules[2]] == [
        (0, 4),
        (4, 8),
        (8, 10),
        (None, None),
        (None, None),
    ]
    assert all(sum(slot.is_real for slot in schedule) == 3 for schedule in schedules)


def test_staggered_prompt_queues_and_flushes_every_real_chunk(monkeypatch):
    sends = []
    gathers = []
    async_values = []
    original_prompt = mlx_generate.PromptProcessingBatch.prompt

    monkeypatch.setattr(
        mx.distributed,
        "send",
        lambda value, destination, **kwargs: sends.append(destination) or value,
    )
    monkeypatch.setattr(
        mx.distributed,
        "all_gather",
        lambda value, **kwargs: gathers.append(value) or value,
    )
    monkeypatch.setattr(mx, "async_eval", lambda *values: async_values.extend(values))

    class Cache:
        state = mx.array([0])

    class Batch:
        uids = ["request"]
        tokens = [[]]
        prompt_cache = [Cache()]
        prefill_step_size = 8

        def __init__(self):
            self.model = _ValidatedPipeline()
            self.model.pipeline_rank = 1

    settings = replace(
        execution_profile("balanced"),
        sampling_rank_only=True,
        async_overlap=True,
        prefill_step_size=8,
    )
    model = SimpleNamespace(model=_ValidatedPipeline())
    batch = Batch()

    with install_runtime_optimizations(
        model,
        _Group(),
        settings,
        batchable=True,
    ) as capabilities:
        assert capabilities["pipeline_prefill_overlap"]["active"] is True, (
            capabilities["pipeline_prefill_overlap"]["reason"]
        )
        mlx_generate.PromptProcessingBatch.prompt(batch, [list(range(9))])

    # The scheduler honours the same eight-token step the memory guard approved,
    # so 9 tokens make two real chunks. Each chunk reaches send; the final
    # hidden-state gather is skipped.
    assert sends == [0, 0]
    assert len(async_values) == 2
    assert gathers == []
    assert batch.tokens == [list(range(9))]
    assert mlx_generate.PromptProcessingBatch.prompt is original_prompt


def test_staggered_prompt_matches_stock_chunking_padding_and_cache_lifecycle(
    monkeypatch,
):
    """The faster scheduler must preserve MLX-LM's prompt/cache contract."""

    original_prompt = mlx_generate.PromptProcessingBatch.prompt
    monkeypatch.setattr(mx.distributed, "send", lambda value, *_a, **_k: value)
    monkeypatch.setattr(mx.distributed, "all_gather", lambda value, **_k: value)
    monkeypatch.setattr(mx, "async_eval", lambda *_values: None)

    class Cache:
        def __init__(self):
            self.state = mx.array([0])
            self.events = []

        def prepare(self, *, lengths, right_padding):
            self.events.append(("prepare", tuple(lengths), tuple(right_padding)))

        def finalize(self):
            self.events.append(("finalize",))

    class Batch:
        uids = ["first", "second"]
        prefill_step_size = 8

        def __init__(self):
            self.tokens = [[], []]
            self.prompt_cache = [Cache()]
            self.model = _ValidatedPipeline()
            self.model.pipeline_rank = 1

    prompts = [list(range(9)), list(range(20, 25))]
    stock = Batch()
    original_prompt(stock, [list(prompt) for prompt in prompts])

    patched = Batch()
    settings = replace(
        execution_profile("balanced"),
        sampling_rank_only=True,
        async_overlap=True,
        prefill_step_size=8,
    )
    with install_runtime_optimizations(
        SimpleNamespace(model=_ValidatedPipeline()),
        _Group(),
        settings,
        batchable=True,
    ):
        mlx_generate.PromptProcessingBatch.prompt(
            patched,
            [list(prompt) for prompt in prompts],
        )

    assert patched.model.seen == stock.model.seen
    assert [len(chunk[0]) for chunk in patched.model.seen] == [8, 1]
    assert patched.tokens == stock.tokens == prompts
    assert patched.prompt_cache[0].events == stock.prompt_cache[0].events


class _StagedPipeline:
    pipeline_size = 2

    def __call__(self, inputs, cache=None):
        hidden = mx.distributed.recv_like(inputs, 1)
        return mx.distributed.all_gather(mx.distributed.send(hidden, 1))


def test_peer_transfers_finish_on_host_around_prefill(monkeypatch):
    """#4547: Metal counts a GPU-side wait on a peer toward its ~5 s timeout."""

    evaluated = []
    monkeypatch.setattr(mx, "eval", lambda *values: evaluated.extend(values))
    for name in ("send", "recv", "recv_like", "all_gather"):
        monkeypatch.setattr(mx.distributed, name, lambda *a, _n=name, **k: (_n,))
    model = SimpleNamespace(model=_StagedPipeline())

    def forward(tokens):
        evaluated.clear()
        model.model(mx.zeros((1, tokens), dtype=mx.int32))
        return [v[0] if isinstance(v, tuple) else "inputs" for v in evaluated]

    with wait_for_pipeline_peers_on_host(model):
        assert forward(8) == ["recv_like", "send"]
        for _ in range(3):
            assert forward(1) == ["inputs", "recv_like", "send", "all_gather"]
        assert forward(1) == []


def test_sampling_rank_optimization_keeps_normal_path_for_unvalidated_model():
    settings = replace(
        execution_profile("interactive"),
        sampling_rank_only=True,
    )
    model = SimpleNamespace(model=SimpleNamespace())
    original_gather = mx.distributed.all_gather

    with install_runtime_optimizations(
        model,
        _Group(),
        settings,
        batchable=True,
    ) as capabilities:
        assert capabilities["sampling_rank_only"]["active"] is False
        assert capabilities["pipeline_prefill_overlap"]["active"] is False
        assert mx.distributed.all_gather is original_gather


def test_non_batchable_model_never_reports_continuous_batching_active():
    settings = execution_profile("balanced")
    model = SimpleNamespace(model=SimpleNamespace())

    with install_runtime_optimizations(
        model,
        _Group(),
        settings,
        batchable=False,
    ) as capabilities:
        batching = capabilities["coalesced_batching"]
        assert batching["enabled"] is True
        assert batching["active"] is False
        assert "sequentially" in batching["reason"]


def test_performance_worker_weight_bank_count_exceeds_slc_and_caps_small_widths():
    from omlx.cluster.performance_worker import (
        _DEFAULT_MATRIX_WIDTH,
        _DEFAULT_WORKING_SET_BYTES,
        _MAX_WEIGHT_BANKS,
        _weight_bank_count,
        build_parser,
    )

    defaults = build_parser().parse_args([])
    assert defaults.matrix_width == _DEFAULT_MATRIX_WIDTH
    assert defaults.working_set_bytes == _DEFAULT_WORKING_SET_BYTES
    # 4096x4096 fp16 = 32 MiB per bank -> 8 banks = 256 MiB (> Apple Silicon SLC).
    assert _weight_bank_count(4096, 256 * 1024**2) == 8
    assert _weight_bank_count(2048, 256 * 1024**2) == 32
    assert _weight_bank_count(4096, 0) == 1
    assert _weight_bank_count(128, 256 * 1024**2) == _MAX_WEIGHT_BANKS
    # Floor division guarantees allocated weights never exceed the requested cap.
    banks_8191 = _weight_bank_count(8191, 1024**3)
    assert banks_8191 * 8191 * 8191 * 2 <= 1024**3
    # Positive budgets smaller than one matrix must fail rather than exceed the cap.
    with pytest.raises(ValueError, match="smaller than one"):
        _weight_bank_count(8192, 1024**2)


def test_performance_worker_main_rejects_budget_smaller_than_one_matrix():
    from omlx.cluster import performance_worker

    with pytest.raises(SystemExit, match="single-matrix mode"):
        performance_worker.main(
            ["--matrix-width", "8192", "--working-set-bytes", str(1024**2)]
        )


def test_performance_worker_weight_rate_clears_cache_on_eval_failure(monkeypatch):
    from omlx.cluster import performance_worker

    cleared = []

    def boom(_mx, _value):
        raise RuntimeError("simulated eval failure")

    monkeypatch.setattr(performance_worker, "_evaluate", boom)
    monkeypatch.setattr(mx, "clear_cache", lambda: cleared.append(True))

    with pytest.raises(RuntimeError, match="simulated eval failure"):
        performance_worker._weight_rate(
            mx, rows=1, width=128, warmup=0, iterations=1, working_set_bytes=128 * 128 * 2
        )
    assert cleared == [True]


def test_performance_worker_weight_rate_materializes_bank_and_clears_cache(monkeypatch):
    from omlx.cluster import performance_worker

    eval_batches = []
    cleared = []

    monkeypatch.setattr(
        performance_worker,
        "_evaluate",
        lambda _mx, value: eval_batches.append(value),
    )
    monkeypatch.setattr(mx, "clear_cache", lambda: cleared.append(True))

    rate = performance_worker._weight_rate(
        mx,
        rows=1,
        width=128,
        warmup=0,
        iterations=2,
        working_set_bytes=128 * 128 * 2 * 4,
    )
    assert rate > 0
    # 1 pre-timing materialization (4 weights + 1 input) + 2 timed iterations (4 outputs each).
    assert len(eval_batches) == 3
    assert len(eval_batches[0]) == 5
    assert len(eval_batches[1]) == 4
    assert len(eval_batches[2]) == 4
    assert cleared == [True]
