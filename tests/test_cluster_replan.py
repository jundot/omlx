# SPDX-License-Identifier: Apache-2.0
"""Tests for the one-action cluster replan endpoint and its derivation helpers.

Everything is offline: the engine pool, peer liveness, preflight, and model
layout inspection are doubled, and the registry lives in a tmp_path.
"""

from dataclasses import replace
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from omlx.cluster import routes
from omlx.cluster.deployment import ClusterDeployment
from omlx.cluster.performance import NodePerformanceProfile
from omlx.cluster.planner import ModelLayout
from omlx.cluster.registry import configure_cluster_registry
from omlx.cluster.replan import (
    hosts_from_deployment,
    nodes_from_deployment,
    placement_view,
    summarize_deployment,
)

GIB = 1024**3


def _client() -> TestClient:
    app = FastAPI()
    app.include_router(routes.router)
    return TestClient(app)


def _layout(path):
    return ModelLayout(
        source=path,
        fixed_weight_bytes=1,
        layer_weight_bytes=(10, 10, 10, 10),
        supports_pipeline=True,
    )


def _install_layout(monkeypatch):
    monkeypatch.setattr(routes, "inspect_safetensors_layout", _layout)
    monkeypatch.setattr(
        routes,
        "preflight_remote_hosts",
        lambda deployment: [
            {"rank": rank, "node_id": host.node_id}
            for rank, host in enumerate(deployment.hosts)
        ],
    )
    # Route tests establish peer reachability out of band; never let the
    # synthetic hosts reach the real SSH liveness probe.
    monkeypatch.setattr(routes, "check_peers", lambda *args, **kwargs: ())


def _deployment_payload(model_path, *, capacity_large=100, capacity_small=60):
    return {
        "model_path": str(model_path),
        "backend": "ring",
        # The synthetic probe is the real network thing; replan coverage uses
        # the memory-only path.
        "auto_tune": False,
        "nodes": [
            {"node_id": "large", "capacity_bytes": capacity_large, "reserve_bytes": 10},
            {"node_id": "small", "capacity_bytes": capacity_small, "reserve_bytes": 10},
        ],
        "hosts": [
            {"node_id": "large", "ssh": "127.0.0.1", "ips": ["192.168.5.1"]},
            {"node_id": "small", "ssh": "studio.local", "ips": ["192.168.5.2"]},
        ],
    }


def _approval_for(payload):
    plan = routes._create_cluster_plan(
        routes.ClusterPlanRequest(
            model_path=payload["model_path"],
            nodes=payload["nodes"],
            execution_profile=payload.get("execution_profile", "balanced"),
            tensor_parallel_size=payload.get("tensor_parallel_size", 1),
            target_context_tokens=payload.get("target_context_tokens", 8192),
        )
    )
    return routes._placement_signature(plan.to_dict())


class _ReadyEngine:
    def __init__(self, deployment):
        self.deployment = deployment

    async def generate(self, *_args, **_kwargs):
        return SimpleNamespace(completion_tokens=1)

    def cluster_status(self):
        return {"phase": "ready", "ranks": []}


class _RecordingPool:
    """Engine-pool double that records the reload dance."""

    def __init__(self, model_path):
        self.model_path = str(model_path)
        self.model_id = "public-model"
        self.entry = SimpleNamespace(engine=None)
        self.reloads = 0

    def resolve_cluster_model_id(self, model_path):
        assert model_path == self.model_path
        return self.model_id

    def register_cluster_model(self, model_path, *, estimated_size):
        assert model_path == self.model_path
        assert estimated_size > 0
        return self.model_id, True

    def unregister_cluster_model(self, model_id):
        assert model_id == self.model_id
        return True

    def get_entry(self, model_id):
        assert model_id == self.model_id
        return self.entry

    async def prepare_cluster_reload(self, model_id):
        assert model_id == self.model_id
        self.reloads += 1
        self.entry.engine = None

    async def get_engine(self, model_id):
        assert model_id == self.model_id
        if self.entry.engine is None:
            deployment = routes.get_cluster_registry().get_for_model(self.model_path)
            self.entry.engine = _ReadyEngine(deployment)
        return self.entry.engine


class _BusyPool(_RecordingPool):
    def __init__(self, model_path):
        super().__init__(model_path)
        self.busy = False

    async def prepare_cluster_reload(self, model_id):
        if self.busy:
            from omlx.exceptions import ModelBusyError

            raise ModelBusyError(self.model_id, "replan the distributed cluster")
        await super().prepare_cluster_reload(model_id)


@pytest.fixture()
def active_deployment(tmp_path, monkeypatch):
    """Activate a two-node ring deployment and return its context."""

    configure_cluster_registry(tmp_path)
    model_path = tmp_path / "models" / "nemotron"
    model_path.mkdir(parents=True)
    _install_layout(monkeypatch)
    pool = _RecordingPool(model_path)
    monkeypatch.setattr(routes, "_get_engine_pool", lambda: pool)

    body = _deployment_payload(model_path)
    body["approved_placement"] = _approval_for(body)
    response = _client().post("/admin/api/cluster/deployments", json=body)
    assert response.status_code == 200, response.json()
    return SimpleNamespace(
        model_path=model_path,
        pool=pool,
        deployment=response.json()["deployment"],
    )


def test_nodes_from_deployment_round_trip(active_deployment):
    deployment = ClusterDeployment.from_dict(active_deployment.deployment)

    nodes = nodes_from_deployment(deployment)

    assert [node["node_id"] for node in nodes] == ["large", "small"]
    assert nodes[0]["capacity_bytes"] == 100
    assert nodes[0]["reserve_bytes"] == 10
    assert nodes[0]["role"] == "headless"
    # Split-control preferences are not recoverable from a signed plan.
    assert "max_weight_bytes" not in nodes[0]
    assert "target_weight_bytes" not in nodes[0]


def test_nodes_from_deployment_preserves_signed_performance(active_deployment):
    deployment = ClusterDeployment.from_dict(active_deployment.deployment)
    profiles = tuple(
        NodePerformanceProfile(
            node_id=assignment.node_id,
            rank=assignment.rank,
            decode_weight_bytes_per_second=100.0 - 40.0 * assignment.rank,
            prefill_weight_bytes_per_second=90.0 - 30.0 * assignment.rank,
            collective_latency_seconds=0.00003,
            collective_bandwidth_bytes_per_second=6.2e9,
            backend="ring",
            measured_at="2026-08-22T00:00:00+00:00",
            samples=5,
        )
        for assignment in deployment.assignments
    )
    deployment = replace(deployment, performance_profiles=profiles)

    nodes = nodes_from_deployment(deployment)

    assert nodes[0]["performance"] == profiles[0].to_dict()
    assert nodes[1]["performance"] == profiles[1].to_dict()


def test_hosts_from_deployment_round_trip(active_deployment):
    deployment = ClusterDeployment.from_dict(active_deployment.deployment)

    hosts = hosts_from_deployment(deployment)

    assert hosts[0]["ssh"] == "127.0.0.1"
    assert hosts[1]["ssh"] == "studio.local"
    assert hosts[1]["ips"] == ["192.168.5.2"]


def test_summarize_and_placement_view(active_deployment):
    deployment = ClusterDeployment.from_dict(active_deployment.deployment)

    summary = summarize_deployment(deployment)
    assert summary["deployment_id"] == deployment.deployment_id
    assert summary["world_size"] == 2
    assert summary["backend"] == "ring"
    assert len(summary["assignments"]) == 2

    # The placement view must feed the same diff machinery a plan dict does.
    signature = routes._placement_signature(placement_view(deployment))
    assert len(signature) == 16


def test_replan_preview_derives_current_cluster(active_deployment):
    response = _client().post(
        "/admin/api/cluster/replan",
        json={"deployment_id": active_deployment.deployment["deployment_id"]},
    )

    assert response.status_code == 200, response.json()
    payload = response.json()
    assert payload["mode"] == "preview"
    assert payload["derived"] == {
        "nodes": True,
        "hosts": True,
        "backend": True,
        "path_map": False,
    }
    assert payload["current"]["world_size"] == 2
    assert payload["changes"]["changed"] is False
    assert len(payload["steps"]) == 3
    assert payload["plan"]["placement_signature"]
    # A preview must not touch the pool at all.
    assert active_deployment.pool.reloads == 1  # only the initial activation


def test_replan_inherits_tensor_parallelism_and_context(tmp_path, monkeypatch):
    configure_cluster_registry(tmp_path)
    model_path = tmp_path / "models" / "nemotron"
    model_path.mkdir(parents=True)
    _install_layout(monkeypatch)
    monkeypatch.setattr(
        routes,
        "inspect_safetensors_layout",
        lambda path: replace(
            _layout(path),
            tensor_parallel_heads=2,
            tensor_parallel_kv_heads=2,
            tensor_parallel_divisors=(2,),
            supports_tensor_parallel=True,
        ),
    )
    pool = _RecordingPool(model_path)
    monkeypatch.setattr(routes, "_get_engine_pool", lambda: pool)

    body = _deployment_payload(model_path)
    body.update(tensor_parallel_size=2, target_context_tokens=32768)
    body["approved_placement"] = _approval_for(body)
    activation = _client().post("/admin/api/cluster/deployments", json=body)
    assert activation.status_code == 200, activation.json()

    deployment_id = activation.json()["deployment"]["deployment_id"]
    preview = _client().post(
        "/admin/api/cluster/replan",
        json={"deployment_id": deployment_id},
    )

    assert preview.status_code == 200, preview.json()
    assert preview.json()["plan"]["tensor_parallel_size"] == 2
    assert preview.json()["plan"]["cluster"]["target_context_tokens"] == 32768


def test_replan_carries_path_map_forward(tmp_path, monkeypatch):
    """A replan of a per-node-path deployment must not revert to same-path."""

    configure_cluster_registry(tmp_path)
    model_path = tmp_path / "models" / "nemotron"
    model_path.mkdir(parents=True)
    _install_layout(monkeypatch)
    pool = _RecordingPool(model_path)
    monkeypatch.setattr(routes, "_get_engine_pool", lambda: pool)

    path_map = {
        "large": str(model_path),
        "small": "/Volumes/shared/nemotron",
    }
    body = _deployment_payload(model_path)
    body["path_map"] = path_map
    plan = routes._create_cluster_plan(
        routes.ClusterPlanRequest(
            model_path=body["model_path"],
            nodes=body["nodes"],
            path_map=path_map,
        )
    )
    body["approved_placement"] = routes._placement_signature(plan.to_dict())
    response = _client().post("/admin/api/cluster/deployments", json=body)
    assert response.status_code == 200, response.json()
    deployment_id = response.json()["deployment"]["deployment_id"]
    assert response.json()["deployment"]["path_map"] == path_map

    preview = _client().post(
        "/admin/api/cluster/replan", json={"deployment_id": deployment_id}
    )
    assert preview.status_code == 200, preview.json()
    payload = preview.json()
    assert payload["derived"]["path_map"] is True
    assert payload["plan"]["path_map"] == path_map

    # An explicit override wins over the carried-forward map.
    override = _client().post(
        "/admin/api/cluster/replan",
        json={"deployment_id": deployment_id, "path_map": {}},
    )
    assert override.status_code == 200, override.json()
    assert override.json()["derived"]["path_map"] is False


def test_replan_preview_detects_changed_split(active_deployment):
    response = _client().post(
        "/admin/api/cluster/replan",
        json={
            "deployment_id": active_deployment.deployment["deployment_id"],
            "nodes": [
                {"node_id": "large", "capacity_bytes": 100, "reserve_bytes": 10},
                # A bigger reserve on the small node moves layers to the large one.
                {"node_id": "small", "capacity_bytes": 60, "reserve_bytes": 40},
            ],
        },
    )

    assert response.status_code == 200, response.json()
    payload = response.json()
    assert payload["derived"]["nodes"] is False
    assert payload["derived"]["hosts"] is True
    assert payload["changes"]["changed"] is True


def test_nano_options_replan_signed_and_persisted(active_deployment, monkeypatch):
    client = _client()
    path = "/admin/api/cluster/replan"
    body = {"deployment_id": active_deployment.deployment["deployment_id"]}
    current = active_deployment.pool.entry.engine.deployment
    assert not current.execution.nano_session
    assert client.post(path, json={**body, "nano_priority": 1}).status_code == 422
    body.update(nano_streaming=True, nano_prediction=True, nano_priority=True)
    assert client.post(path, json=body).status_code == 400  # incompatible model
    monkeypatch.setattr(
        routes,
        "inspect_safetensors_layout",
        lambda path: replace(
            _layout(path), layer_weight_bytes=(1,) * 40, nano_head_bytes=5,
        ),
    )
    assert client.post(path, json={**body, "mtp": True}).status_code == 400
    preview = client.post(path, json=body)
    assert preview.status_code == 200, preview.json()
    plan = preview.json()["plan"]
    assert sorted(a["start_layer"] for a in plan["assignments"]) == [0, 20]
    body["approved_placement"] = plan["placement_signature"]
    stale = client.post(path, json={**body, "nano_streaming": False})
    assert stale.status_code == 409
    assert active_deployment.pool.reloads == 1
    result = client.post(path, json=body)
    assert result.status_code == 200, result.json()
    stored = active_deployment.pool.entry.engine.deployment
    reloaded = ClusterDeployment.from_dict(stored.to_dict())
    for key in routes.NANO_OPTIONS:
        assert getattr(reloaded.execution, key) is True
    profile = client.post(path, json={"deployment_id": stored.deployment_id})
    assert profile.status_code == 200, profile.json()
    assert profile.json()["plan"]["placement_signature"] == plan["placement_signature"]


def test_nano_prediction_controls_require_signed_approval(active_deployment, monkeypatch):
    monkeypatch.setattr(
        routes,
        "inspect_safetensors_layout",
        lambda path: replace(
            _layout(path), layer_weight_bytes=(1,) * 40, nano_head_bytes=5,
        ),
    )
    client = _client()
    path = "/admin/api/cluster/replan"
    current = {"deployment_id": active_deployment.deployment["deployment_id"]}
    options = {
        "nano_input_residency": True,
        "nano_cache_only": True,
        "nano_reuse_first": True,
    }
    body = {**current, **options, "nano_prediction": True}
    for key in options:
        assert client.post(path, json={**body, key: 1}).status_code == 422
        assert client.post(path, json={**current, key: True}).status_code == 400
    preview = client.post(path, json=body)
    assert preview.status_code == 200, preview.json()
    plan = preview.json()["plan"]
    assert [a["start_layer"] for a in plan["assignments"]] == [21, 0]
    assert plan["model"]["nano_options"] == ["nano_prediction", *options]
    body["approved_placement"] = plan["placement_signature"]
    for key in options:
        assert client.post(path, json={**body, key: False}).status_code == 409
    assert active_deployment.pool.reloads == 1
    applied = client.post(path, json=body)
    assert applied.status_code == 200, applied.json()
    inherited = client.post(path, json=current).json()["plan"]
    assert inherited["placement_signature"] == plan["placement_signature"]
    disabled = {**current, **dict.fromkeys(options, False)}
    plain = client.post(path, json=disabled).json()["plan"]
    assert plain["model"]["nano_options"] == ["nano_prediction"]
    assert [a["start_layer"] for a in plain["assignments"]] == [20, 0]


def test_nano_prefix_and_draft_replan_approval(active_deployment, monkeypatch):
    layout = ModelLayout(
        source=str(active_deployment.model_path),
        fixed_weight_bytes=1_711_282_188,
        layer_weight_bytes=(1_289_265_328,) * 40,
        nano_head_bytes=1_814_867_968,
        kv_bytes_per_token_per_layer=256,
        supports_pipeline=True,
    )
    monkeypatch.setattr(routes, "inspect_safetensors_layout", lambda path: layout)
    client = _client()
    path = "/admin/api/cluster/replan"
    current = {"deployment_id": active_deployment.deployment["deployment_id"]}
    cache = {
        "nano_prefix_tokens": 128,
        "nano_prefix_sha256": "a" * 64,
        "nano_cache_mib": 320,
        "nano_cache_ttl_s": 60,
        "nano_reserve_mib": 2560,
    }
    body = {
        **current,
        **cache,
        "nano_prediction": True,
        "nano_draft_4bit": True,
        "nodes": [
            {"node_id": name, "capacity_bytes": 36 * GIB, "reserve_bytes": 3 * GIB}
            for name in ("large", "small")
        ],
    }
    for key, value, status in (
        ("nano_prediction", False, 400),
        ("nano_draft_4bit", "true", 422),
        ("nano_prefix_tokens", 129, 422),
        ("nano_prefix_tokens", 8192, 400),
        ("nano_prefix_sha256", "A" * 64, 400),
        ("nano_cache_mib", True, 422),
    ):
        assert client.post(path, json={**body, key: value}).status_code == status
    preview = client.post(path, json=body)
    assert preview.status_code == 200, preview.json()
    plan = preview.json()["plan"]
    assert [a["start_layer"] for a in plan["assignments"]] == [21, 0]
    body["approved_placement"] = plan["placement_signature"]
    # The checkpoint may change between preview and activation.
    with monkeypatch.context() as patch:
        patch.setattr(
            routes,
            "inspect_safetensors_layout",
            lambda path: replace(layout, nano_head_bytes=layout.nano_head_bytes - 1),
        )
        rejected = client.post(path, json=body)
        assert rejected.status_code == 400
        assert "4-bit draft table" in rejected.json()["detail"]
        assert active_deployment.pool.reloads == 1
        standard = {**body, "nano_draft_4bit": False, "approved_placement": None}
        assert client.post(path, json=standard).status_code == 200
    for key, value in (
        ("nano_prefix_tokens", 256),
        ("nano_prefix_sha256", "b" * 64),
        ("nano_cache_mib", 384),
        ("nano_cache_ttl_s", 61),
        ("nano_reserve_mib", 2561),
        ("nano_draft_4bit", False),
    ):
        assert client.post(path, json={**body, key: value}).status_code == 409
    assert active_deployment.pool.reloads == 1
    applied = client.post(path, json=body)
    assert applied.status_code == 200, applied.json()
    stored = active_deployment.pool.entry.engine.deployment
    restored = ClusterDeployment.from_dict(stored.to_dict())
    assert restored.execution.nano_draft_4bit
    for key, value in cache.items():
        assert getattr(restored.execution, key) == value
    inherited = client.post(path, json=current).json()["plan"]
    assert inherited["placement_signature"] == plan["placement_signature"]
    disabled = {**current, "nano_prefix_tokens": 0, "nano_prefix_sha256": ""}
    following = client.post(path, json=disabled).json()["plan"]
    assert following["model"]["nano_options"] == ["nano_prediction", "nano_draft_4bit"]


def test_nano_prediction_rebalances_then_restores_equal_stages(
    active_deployment, monkeypatch
):
    # Preserve the measured size of layer 20 and each half's total bytes.
    moved = 1_812_099_860
    weight, tail = divmod(25_785_306_552 - moved, 19)
    half = (moved,) + (weight,) * 18 + (weight + tail,)
    monkeypatch.setattr(
        routes,
        "inspect_safetensors_layout",
        lambda path: ModelLayout(
            source=path,
            fixed_weight_bytes=1_711_282_188,
            layer_weight_bytes=half * 2,
            nano_head_bytes=1_814_867_968,
            kv_bytes_per_token_per_layer=256,
            supports_pipeline=True,
        ),
    )
    body = {
        "deployment_id": active_deployment.deployment["deployment_id"],
        "nodes": [
            {
                "node_id": node,
                "capacity_bytes": capacity,
                "reserve_bytes": 450_000_000,
                "manual_memory_limit": True,
            }
            for node, capacity in (("large", 29_029_651_494), ("small", 30_150_672_384))
        ],
        "target_context_tokens": 67_584,
        "nano_streaming": True,
    }
    client = _client()
    path = "/admin/api/cluster/replan"
    for predict, cut in ((False, 20), (True, 21), (False, 20)):
        body["nano_prediction"] = predict
        preview = client.post(path, json=body)
        assert preview.status_code == 200, preview.json()
        plan = preview.json()["plan"]
        result = client.post(
            path, json={**body, "approved_placement": plan["placement_signature"]}
        )
        assert result.status_code == 200, result.json()
        stored = active_deployment.pool.entry.engine.deployment
        output, early = stored.assignments
        assert (output.start_layer, output.end_layer) == (cut, 40)
        assert (early.start_layer, early.end_layer) == (0, cut)
        assert min(output.headroom_bytes, early.headroom_bytes) >= 0
        if predict:
            assert output.layer_weight_bytes == 25_785_306_552 - moved + 1_814_867_968
            assert early.layer_weight_bytes == 25_785_306_552 + moved
            assert early.headroom_bytes == 28_652_200
            with pytest.raises(ValueError, match="Nano pipeline"):
                replace(stored, execution=replace(stored.execution, nano_prediction=False))
        body.pop("nodes", None)  # Exercise re-use of the saved node budgets.


def test_replan_applied_runs_full_dance(active_deployment):
    preview = (
        _client()
        .post(
            "/admin/api/cluster/replan",
            json={
                "deployment_id": active_deployment.deployment["deployment_id"],
                "target_context_tokens": 16384,
            },
        )
        .json()
    )

    response = _client().post(
        "/admin/api/cluster/replan",
        json={
            "deployment_id": active_deployment.deployment["deployment_id"],
            "target_context_tokens": 16384,
            "approved_placement": preview["plan"]["placement_signature"],
        },
    )

    assert response.status_code == 200, response.json()
    payload = response.json()
    assert payload["mode"] == "applied"
    assert payload["readiness"]["canary_passed"] is True
    assert (
        payload["replan"]["previous"]["deployment_id"]
        == (active_deployment.deployment["deployment_id"])
    )
    # One reload for the initial activation, one for the replan.
    assert active_deployment.pool.reloads == 2
    engine = active_deployment.pool.entry.engine
    assert engine.deployment.target_context_tokens == 16384


def test_replan_rejects_a_stale_approval(active_deployment):
    _client().post(
        "/admin/api/cluster/replan",
        json={"deployment_id": active_deployment.deployment["deployment_id"]},
    )

    response = _client().post(
        "/admin/api/cluster/replan",
        json={
            "deployment_id": active_deployment.deployment["deployment_id"],
            "target_context_tokens": 4096,
            "approved_placement": "f" * 16,
        },
    )

    assert response.status_code == 409
    assert "not the plan" in response.json()["detail"]
    assert active_deployment.pool.reloads == 1


@pytest.mark.parametrize(
    "change",
    [{"target_context_tokens": 16384}, {"path_map": {"small": "/models/new"}}],
    ids=["context", "path"],
)
def test_replan_refuses_to_interrupt_active_requests(tmp_path, monkeypatch, change):
    configure_cluster_registry(tmp_path)
    model_path = tmp_path / "models" / "nemotron"
    model_path.mkdir(parents=True)
    _install_layout(monkeypatch)
    pool = _BusyPool(model_path)
    monkeypatch.setattr(routes, "_get_engine_pool", lambda: pool)

    body = _deployment_payload(model_path)
    body["approved_placement"] = _approval_for(body)
    response = _client().post("/admin/api/cluster/deployments", json=body)
    assert response.status_code == 200, response.json()
    deployment_id = response.json()["deployment"]["deployment_id"]
    pool.busy = True

    preview = (
        _client()
        .post(
            "/admin/api/cluster/replan",
            json={
                "deployment_id": deployment_id,
                **change,
            },
        )
        .json()
    )
    response = _client().post(
        "/admin/api/cluster/replan",
        json={
            "deployment_id": deployment_id,
            **change,
            "approved_placement": preview["plan"]["placement_signature"],
        },
    )

    assert response.status_code == 409
    assert "serving a request" in response.json()["detail"]
    # The old deployment must survive a refused replan.
    listed = _client().get("/admin/api/cluster/deployments")
    assert listed.json()["deployments"][0]["deployment_id"] == deployment_id

    assert pool.entry.engine.deployment.path_map == {}
    assert listed.json()["deployments"][0]["path_map"] == {}


def test_replan_unknown_deployment_is_404(tmp_path, monkeypatch):
    configure_cluster_registry(tmp_path)
    _install_layout(monkeypatch)
    monkeypatch.setattr(
        routes, "_get_engine_pool", lambda: _RecordingPool(tmp_path / "m")
    )

    response = _client().post(
        "/admin/api/cluster/replan", json={"deployment_id": "nope"}
    )

    assert response.status_code == 404


def test_replan_without_context_requires_explicit_cluster(tmp_path, monkeypatch):
    configure_cluster_registry(tmp_path)
    _install_layout(monkeypatch)
    monkeypatch.setattr(
        routes, "_get_engine_pool", lambda: _RecordingPool(tmp_path / "m")
    )

    response = _client().post(
        "/admin/api/cluster/replan",
        json={"model_path": "/models/never-deployed"},
    )

    assert response.status_code == 400
    assert "nodes and hosts" in response.json()["detail"]


def test_replan_membership_change_adds_a_node(active_deployment):
    """N-node replan: explicit nodes/hosts express the membership change."""

    nodes = [
        {"node_id": "large", "capacity_bytes": 100, "reserve_bytes": 10},
        {"node_id": "small", "capacity_bytes": 60, "reserve_bytes": 10},
        {"node_id": "mini", "capacity_bytes": 50, "reserve_bytes": 10},
    ]
    hosts = [
        {"node_id": "large", "ssh": "127.0.0.1", "ips": ["192.168.5.1"]},
        {"node_id": "small", "ssh": "studio.local", "ips": ["192.168.5.2"]},
        {"node_id": "mini", "ssh": "mini.local", "ips": ["192.168.5.3"]},
    ]
    preview = _client().post(
        "/admin/api/cluster/replan",
        json={
            "deployment_id": active_deployment.deployment["deployment_id"],
            "nodes": nodes,
            "hosts": hosts,
        },
    )
    assert preview.status_code == 200, preview.json()
    assert preview.json()["plan"]["assignments"][2]["node_id"] == "mini"

    response = _client().post(
        "/admin/api/cluster/replan",
        json={
            "deployment_id": active_deployment.deployment["deployment_id"],
            "nodes": nodes,
            "hosts": hosts,
            "approved_placement": preview.json()["plan"]["placement_signature"],
        },
    )

    assert response.status_code == 200, response.json()
    payload = response.json()
    assert payload["deployment"].get("world_size", True)
    assert len(payload["deployment"]["assignments"]) == 3
    assert payload["replan"]["previous"]["world_size"] == 2
    ranks = sorted(
        (item["rank"], item["node_id"]) for item in payload["deployment"]["assignments"]
    )
    assert ranks == [(0, "large"), (1, "small"), (2, "mini")]


@pytest.mark.parametrize(
    "old_paths,new_paths",
    [
        ({}, {"small": "/models/new"}),
        ({"small": "/models/old"}, {"small": "/models/new"}),
        ({"small": "/models/old"}, {}),
        ({"small": "/models/old"}, {"small": "/models/old"}),
    ],
    ids=["add", "change", "remove", "unchanged"],
)
def test_replan_path_map_matches_resident_engine(
    active_deployment, old_paths, new_paths
):
    pool = active_deployment.pool
    current = replace(pool.entry.engine.deployment, path_map=old_paths)
    pool.entry.engine.deployment = current
    registry = routes.get_cluster_registry()
    registry.upsert(current)
    previous_engine = pool.entry.engine
    reloads = pool.reloads
    request = {"deployment_id": current.deployment_id, "path_map": new_paths}
    client = _client()
    preview = client.post("/admin/api/cluster/replan", json=request)
    assert preview.status_code == 200, preview.json()
    request["approved_placement"] = preview.json()["plan"]["placement_signature"]
    applied = client.post("/admin/api/cluster/replan", json=request)
    assert applied.status_code == 200, applied.json()
    assert pool.reloads == reloads + int(old_paths != new_paths)
    assert pool.entry.engine.deployment.path_map == new_paths
    assert registry.get(current.deployment_id).path_map == new_paths
    assert (pool.entry.engine is previous_engine) == (old_paths == new_paths)
