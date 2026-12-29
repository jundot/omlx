# SPDX-License-Identifier: Apache-2.0

import asyncio
import importlib.util
import json
import re
import struct
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten
from mlx_lm.models.switch_layers import SwitchGLU

from omlx import oq
from omlx.custom_kernels.trellis import codes, encode
from omlx.oqh import format as fmt
from omlx.oqh import targets
from omlx.oqh.writer import OqhWriter
from omlx.patches.bailing_moe_v3_vl import oq as ling
from tests.test_oqh_targets import ling33_config, ling33_shapes


@pytest.fixture
def ling_source(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text(json.dumps(ling33_config()))
    return source, tmp_path / "output"


@pytest.mark.parametrize("rate", [2.7, 8])
def test_ling_hadamard_rejects_unsupported_rates_before_opening_output(
    ling_source, rate
):
    source, output = ling_source
    with pytest.raises(ValueError, match="unsupported Ling oQh rate"):
        oq.quantize_oq_streaming(str(source), str(output), rate, hadamard=True)
    assert not output.exists()


@pytest.mark.parametrize(
    "options", [{"imatrix_cache_path": "unused"}, {"imatrix_strict": True}]
)
def test_ling_hadamard_rejects_imatrix_cache_options(ling_source, options):
    source, output = ling_source
    with pytest.raises(ValueError, match="Ling oQh does not use an imatrix cache"):
        oq.quantize_oq_streaming(str(source), str(output), 3, hadamard=True, **options)
    assert not output.exists()


def test_ling_hadamard_dispatches_mixed_bank_rates(ling_source, monkeypatch):
    source, output = ling_source
    seen = []
    monkeypatch.setattr(
        ling, "quantize", lambda *args, **kwargs: seen.append((args, kwargs))
    )
    oq.quantize_oq_streaming(
        str(source),
        str(output),
        2.5,
        hadamard=True,
        ling_oqh_bank_rates={4: 6, 71: 3.5},
    )
    assert len(seen) == 1
    assert seen[0][0][:2] == (source, output)
    assert seen[0][1]["rate"] == 2.5
    assert seen[0][1]["bank_rates"] == {4: 6, 71: 3.5}


@pytest.fixture
def oq_index_available(monkeypatch):
    if not hasattr(oq, "mistral_large5_oq"):  # conditional import needs MLX-VLM
        monkeypatch.setattr(
            oq,
            "mistral_large5_oq",
            SimpleNamespace(MODEL_TYPE="not-ling"),
            raising=False,
        )


@pytest.fixture
def tiny_ling_conversion(tmp_path, monkeypatch, oq_index_available):
    # Drive quantize and its real journal with one CPU shard. Substitute the
    # large VLM constructor and decoder walk, not the conversion identity.
    from omlx.patches import bailing_moe_v3_vl as package
    from omlx.patches.bailing_hybrid import apply_bailing_hybrid_patch

    apply_bailing_hybrid_patch()
    from mlx_lm.models import bailing_hybrid

    source, output = tmp_path / "source", tmp_path / "source-oQ3h"
    source.mkdir()
    config = ling33_config()
    (source / "config.json").write_text(json.dumps(config))
    key = "model.word_embeddings.weight"
    weights = mx.ones((2, 2), mx.float32)
    mx.save_safetensors(str(source / "model.safetensors"), {key: weights})
    wrapper = SimpleNamespace(
        __file__=str(Path(ling.__file__).with_name("model.py")),
        bailing_hybrid=bailing_hybrid,
        ModelArgs=SimpleNamespace(
            from_dict=lambda _: SimpleNamespace(text_config={"num_hidden_layers": 0})
        ),
        Model=lambda _: SimpleNamespace(
            sanitize=lambda x: x, parameters=lambda: {key: weights}
        ),
        VisionConfig=bailing_hybrid.ModelArgs,
        VisionModel=bailing_hybrid.LanguageModel,
        text_model_args=lambda args: args,
    )
    monkeypatch.setattr(package, "model", wrapper, raising=False)
    monkeypatch.setattr(oq, "HAS_MLX", True)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    # Do not change default_device: all tensor operations stay on CPU.
    monkeypatch.setattr(mx, "gpu", mx.default_device())
    monkeypatch.setattr(mx, "device_info", lambda: {"device_name": "CPU fixture"})
    monkeypatch.setattr(ling, "version", lambda _: "unchanged fixture version")
    monkeypatch.setenv("MLX_ENABLE_TF32", "0")
    monkeypatch.setattr(
        ling,
        "_inventory",
        lambda *_, **__: (set(), {-1: {key: ("F32", weights.shape)}}, {}, {}, {}, {}),
    )
    monkeypatch.setattr(
        oq,
        "load_mlx_lm_tokenizer",
        lambda *_: SimpleNamespace(encode=lambda _: [0, 1, 0, 1]),
    )
    observed = []

    def walk(dp, layer, args, calib, inventory, build, guard, progress):
        observed.append(calib.tolist())
        guard()
        build.write({key: dp.pop(key)})
        raise InterruptedError("stop after durable shard")

    monkeypatch.setattr(ling, "_walk", walk)

    def convert(samples=4):
        ling.quantize(
            source,
            output,
            config,
            preserve_mtp=False,
            samples=samples,
            length=2,
            progress=None,
        )

    return convert, output, observed


@pytest.mark.asyncio
@pytest.mark.parametrize("resume", [False, True], ids=["fresh", "fully-sealed"])
@pytest.mark.parametrize(
    "before_publish", [True, False], ids=["before-link", "after-link"]
)
async def test_ling_cancellation_follows_config_publication(
    tiny_ling_conversion,
    monkeypatch,
    resume,
    before_publish,
):
    from omlx.admin.oq_manager import OQManager, QuantStatus

    convert, output, _ = tiny_ling_conversion
    source = output.with_name("source")
    config = output / "config.json"
    journal = output / ling._JOURNAL
    if resume:
        with pytest.raises(InterruptedError, match="durable shard"):
            convert()

    def walk(dp, layer, args, calib, inventory, build, guard, progress):
        assert not resume, "a fully sealed resume must not walk the model"
        guard()
        key = "model.word_embeddings.weight"
        build.write({key: dp.pop(key)})

    monkeypatch.setattr(ling, "_walk", walk)
    reached = Event()
    release = Event()

    def pause():
        reached.set()
        assert release.wait(5)

    if before_publish:
        check_inventory = ling._Build._check_publish_inventory

        def check_then_pause(build, verified):
            check_inventory(build, verified)
            pause()

        monkeypatch.setattr(ling._Build, "_check_publish_inventory", check_then_pause)
    else:
        sync = ling._Build._sync

        def pause_before_sync(build):
            if config.exists():
                pause()
            sync(build)

        monkeypatch.setattr(ling._Build, "_sync", pause_before_sync)

    completed = []
    manager = OQManager(
        [str(source.parent)], on_complete=lambda: completed.append(output)
    )
    task = await manager.start_quantization(
        str(source),
        3,
        hadamard=True,
        imatrix_num_samples=4,
        imatrix_seq_length=2,
    )
    worker = manager._active_tasks[task.task_id]
    try:
        assert await asyncio.to_thread(reached.wait, 5), task.error
        assert config.exists() is not before_publish
        sealed = journal.read_bytes()
        cancel = asyncio.create_task(manager.cancel_quantization(task.task_id))
        scheduled = asyncio.get_running_loop().create_future()
        asyncio.get_running_loop().call_soon(scheduled.set_result, None)
        await scheduled
    finally:
        release.set()
        await worker

    result = await cancel
    if before_publish:
        assert not config.exists()
        assert result is True
        assert task.status is QuantStatus.CANCELLED
        assert completed == []
        assert journal.read_bytes() == sealed
        monkeypatch.setattr(ling._Build, "_check_publish_inventory", check_inventory)
        convert()
        assert config.is_file()
        assert journal.read_bytes() == sealed
    else:
        assert result is False
        assert task.status is QuantStatus.COMPLETED
        assert completed == [output]


@pytest.mark.asyncio
@pytest.mark.parametrize("listing", ["catalog", "admin"])
@pytest.mark.parametrize("direct", [False, True], ids=["parent-root", "direct-root"])
async def test_unpublished_ling_does_not_discover_its_nested_draft(
    tmp_path, listing, direct
):
    from omlx.admin.oq_manager import OQManager
    from omlx.model_discovery import discover_models

    output = tmp_path / "ling-output"
    standalone = tmp_path / "standalone-draft"
    standalone.mkdir()
    (standalone / "config.json").write_text(json.dumps({"model_type": "dspark"}))
    weights = standalone / "draft_model.safetensors"
    mx.save_safetensors(str(weights), {"probe": mx.ones((1,), mx.float32)})
    assets = {
        f"dspark/{file.name}": (file, ling._fingerprint(file)[0])
        for file in standalone.iterdir()
    }
    layout = {"w": ("F32", (1,))}
    config = ling33_config()
    config[fmt.CONFIG_KEY] = {"version": fmt.TRELLIS_VERSION, "tensors": {}}

    def cancel():
        raise InterruptedError("cancel before publishing config")

    async def paths(root):
        if listing == "catalog":
            return {Path(m.model_path) for m in discover_models(root).values()}
        sources, all_models = await OQManager([str(root)]).list_quantizable_models()
        return {Path(m["path"]) for m in sources + all_models}

    with ling._Build(output, {}, [layout], assets) as build:
        build.write({"w": mx.ones((1,), mx.float32)})
        with pytest.raises(InterruptedError, match="cancel before publishing"):
            build.finish(config, assets, guard=cancel)
    assert (output / "dspark" / "config.json").is_file()
    assert not (output / "config.json").exists()
    root = output if direct else tmp_path
    expected = set() if direct else {standalone}
    assert await paths(root) == expected

    with ling._Build(output, {}, [layout], assets) as build:
        build.finish(config, assets)
    assert await paths(tmp_path) == {output, standalone}


def test_ling_output_reloads_without_source_model_file(tiny_ling_conversion):
    from mlx_lm.utils import load_model

    _, output, _ = tiny_ling_conversion
    source = output.with_name("source")
    source_config = source / "config.json"
    config = json.loads(source_config.read_bytes())
    for section in (config, config["text_config"]):
        section["model_file"] = "not_present.py"
    source_bytes = json.dumps(config).encode()
    source_config.write_bytes(source_bytes)

    def convert():
        oq.quantize_oq_streaming(
            str(source),
            str(output),
            3,
            hadamard=True,
            imatrix_num_samples=4,
            imatrix_seq_length=2,
        )

    with pytest.raises(InterruptedError, match="durable shard"):
        convert()
    convert()

    class TinyReader(nn.Module):
        def __init__(self, _):
            super().__init__()
            self.model = nn.Module()
            self.model.word_embeddings = nn.Embedding(2, 2)

    # Only substitute the small architecture; keep the real loader, strict
    # weight checks and the default refusal to run external model code.
    args = SimpleNamespace(from_dict=lambda _: None)
    loaded, sealed = load_model(
        output, strict=True, get_model_classes=lambda **_: (TinyReader, args)
    )
    assert loaded.model.word_embeddings.weight.tolist() == [[1.0, 1.0], [1.0, 1.0]]
    assert "model_file" not in sealed
    assert "model_file" not in sealed["text_config"]
    assert source_config.read_bytes() == source_bytes


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["first", "final"])
async def test_ling_retry_after_directory_sync_failure(
    tiny_ling_conversion, monkeypatch, stage
):
    from omlx.admin.oq_manager import OQManager, QuantStatus

    _, output, _ = tiny_ling_conversion
    source = output.with_name("source")
    completed = []
    manager = OQManager(
        [str(source.parent)], on_complete=lambda: completed.append(output)
    )
    real_sync = ling._Build._sync
    fault = OSError(f"{stage} directory fsync failed")
    failed = None
    journal = output / ling._JOURNAL
    config = output / "config.json"
    walked = []

    def sync(build):
        nonlocal failed
        if failed is None and (stage == "first" or config.exists()):
            if stage == "first":
                assert (output / ling._META_TMP).is_file()
                assert not journal.exists()
                failed = {}
            else:
                assert not (output / ling._META_TMP).exists()
                failed = {
                    path: path.read_bytes()
                    for path in [journal, *output.glob("*.safetensors")]
                }
            raise fault
        real_sync(build)

    def walk(dp, layer, args, calib, inventory, build, guard, progress):
        walked.append(True)
        guard()
        key = "model.word_embeddings.weight"
        build.write({key: dp.pop(key)})

    async def submit():
        task = await manager.start_quantization(
            str(source),
            3,
            hadamard=True,
            imatrix_num_samples=4,
            imatrix_seq_length=2,
        )
        await manager._active_tasks[task.task_id]
        return task

    monkeypatch.setattr(ling._Build, "_sync", sync)
    monkeypatch.setattr(ling, "_walk", walk)
    failure = await submit()
    assert failure.status is QuantStatus.FAILED
    assert failure.error == str(fault)
    assert failed is not None
    assert completed == []
    assert not config.exists()
    assert all(path.read_bytes() == data for path, data in failed.items())
    retried = await submit()
    assert retried.status is QuantStatus.COMPLETED, retried.error
    assert config.is_file()
    assert len(walked) == 1
    assert completed == [output]


@pytest.mark.parametrize("change", ["extra", "replace", "edit"])
def test_first_directory_sync_cleanup_preserves_foreign_file(
    tmp_path, monkeypatch, change
):
    output = tmp_path / "out"
    stage = output / ling._META_TMP
    foreign = output / "unrelated" if change == "extra" else stage
    layout = {"w": ("F32", (1,))}

    def sync(build):
        assert stage.is_file()
        if change == "replace":
            stage.unlink()
        foreign.write_bytes(b"do not delete")
        raise OSError("initial directory fsync failed")

    with monkeypatch.context() as context:
        context.setattr(ling._Build, "_sync", sync)
        with (
            pytest.raises(OSError, match="initial directory fsync failed"),
            ling._Build(output, {}, [layout]),
        ):
            pytest.fail("writer unexpectedly opened the output")
    assert foreign.read_bytes() == b"do not delete"
    assert set(output.iterdir()) == {foreign}
    with (
        pytest.raises((OSError, ValueError)),
        ling._Build(output, {}, [layout]),
    ):
        pytest.fail("writer unexpectedly adopted foreign output")
    assert foreign.read_bytes() == b"do not delete"


@pytest.mark.parametrize("change", ["config", "new-stage"])
def test_final_sync_failure_does_not_remove_foreign_metadata(
    tmp_path, monkeypatch, change
):
    output = tmp_path / "out"
    config = output / "config.json"
    stage = output / ling._META_TMP
    foreign = config if change == "config" else stage
    layout = {"w": ("F32", (1,))}
    fault = OSError("final directory fsync failed")

    with ling._Build(output, {}, [layout]) as build:
        build.write({"w": mx.ones((1,), mx.float32)})
        real_sync = build._sync

        def sync():
            if config.exists():
                if change == "config":
                    config.unlink()
                foreign.write_bytes(b"foreign data")
                raise fault
            real_sync()

        monkeypatch.setattr(build, "_sync", sync)
        with pytest.raises(OSError) as error:
            build.finish({}, {})
        assert error.value is fault
    assert foreign.read_bytes() == b"foreign data"
    with (
        pytest.raises(ValueError, match="complete"),
        ling._Build(output, {}, [layout]),
    ):
        pytest.fail("writer unexpectedly adopted conflicting metadata")
    assert foreign.read_bytes() == b"foreign data"


@pytest.mark.parametrize("environment", [None, "0", "1"])
def test_ling_tf32_is_local_and_pinned(tiny_ling_conversion, monkeypatch, environment):
    convert, output, _ = tiny_ling_conversion
    if environment is None:
        monkeypatch.delenv("MLX_ENABLE_TF32", raising=False)
    else:
        monkeypatch.setenv("MLX_ENABLE_TF32", environment)
    original = ling._walk

    def checked(*args, **kwargs):
        assert mx.config.get("MLX_ENABLE_TF32", 1) == 0
        return original(*args, **kwargs)

    monkeypatch.setattr(ling, "_walk", checked)
    with mx.config.scoped_update(MLX_ENABLE_TF32=1):
        with pytest.raises(InterruptedError, match="durable shard"):
            convert()
        assert mx.config.get("MLX_ENABLE_TF32", 1) == 1
        identity = json.loads((output / ".ling-oqh.json").read_bytes())["identity"]
        assert identity["runtime"]["tf32"] == 0
        convert()
        assert mx.config.get("MLX_ENABLE_TF32", 1) == 1


@pytest.mark.parametrize(
    "dependency",
    [
        "mlx_lm.models.gated_delta",
        "omlx.patches.bailing_hybrid.csa",
        "omlx.patches.bailing_hybrid.swiglu_clamp",
        "mlx_lm.models.rope_utils",
    ],
)
def test_changed_original_forward_implementation_cannot_resume(
    tiny_ling_conversion,
    tmp_path,
    monkeypatch,
    dependency,
):
    convert, output, observed = tiny_ling_conversion
    module = __import__(dependency, fromlist=["__file__"])
    cloned = tmp_path / "dependency.py"
    cloned.write_bytes(Path(module.__file__).read_bytes())
    monkeypatch.setattr(module, "__file__", str(cloned))
    with pytest.raises(InterruptedError, match="durable shard"):
        convert()
    journal = (output / ".ling-oqh.json").read_bytes()
    original = cloned.read_bytes()
    cloned.write_bytes(original + b"\n# implementation identity changed\n")
    with pytest.raises(ValueError, match="resume identity changed"):
        convert()
    assert (output / ".ling-oqh.json").read_bytes() == journal
    assert len(observed) == 1 and not (output / "config.json").exists()
    cloned.write_bytes(original)
    convert()
    assert (output / "config.json").is_file()


@pytest.mark.parametrize("samples", [1, 2])
def test_tiny_calibration_does_not_allocate_the_zero_row_code_split(
    tiny_ling_conversion, samples
):
    convert, output, observed = tiny_ling_conversion
    with pytest.raises(InterruptedError, match="durable shard"):
        convert(samples=samples)
    assert observed == [[[0, 1]] * samples]
    convert(samples=samples)
    assert (output / "config.json").is_file()


def test_original_routed_coverage_never_uses_identity_fallback():
    observed = ling._Routes(2, 1, 4)
    x = mx.ones((1, 4, 128), mx.float32)
    observed.add(x, mx.zeros((1, 4, 1), mx.uint32))
    with pytest.raises(ValueError, match=r"expert 1 .* 0 .*need 4"):
        observed.check("layer 4")


def test_new_checkpoint_is_not_published_after_a_sealed_shard_changes(tmp_path):
    output = tmp_path / "out"
    with ling._Build(output, {}, [{"w": ("F32", (1,))}]) as build:
        build.write({"w": mx.array([1.0])})
        shard = output / build.names[0]
        with shard.open("r+b") as file:
            file.seek(-1, 2)
            file.write(b"\x01")
        with pytest.raises(ValueError, match="digest"):
            build.finish({}, {})
    assert not (output / "config.json").exists()


@pytest.mark.parametrize(
    "change",
    [
        "extra-root",
        "extra-nested",
        "missing-asset",
        "changed-asset",
        "symlink-asset",
        "changed-index",
        "missing-shard",
    ],
)
def test_finish_refuses_inventory_change_at_config_publication(
    tmp_path, monkeypatch, change
):
    output, source = tmp_path / "out", tmp_path / "asset"
    source.write_bytes(b"original asset")
    receipt = ling._fingerprint(source)[0]
    assets = {
        "tokenizer.json": (source, receipt),
        "dspark/draft.safetensors": (source, receipt),
    }
    config = {"model_type": "finish-fixture"}
    with ling._Build(output, {}, [{"w": ("F32", (1,))}], assets) as build:
        build.write({"w": mx.array([1.0])})
        sync = build._sync
        injected = False

        def change_at_publish():
            nonlocal injected
            sync()
            tmp = output / ling._META_TMP
            if injected or not tmp.exists() or tmp.read_bytes() != ling._bytes(config):
                return
            injected = True
            nested = output / "dspark/draft.safetensors"
            if change == "extra-root":
                (output / "extra.safetensors").write_bytes(b"extra")
            elif change == "extra-nested":
                (nested.parent / "extra").mkdir()
            elif change == "missing-asset":
                (output / "tokenizer.json").unlink()
            elif change == "changed-asset":
                nested.write_bytes(b"corrupt asset!")
            elif change == "symlink-asset":
                nested.unlink()
                nested.symlink_to(source)
            elif change == "changed-index":
                (output / ling._INDEX).write_text('{"weight_map": {}}')
            else:
                (output / build.names[0]).unlink()

        monkeypatch.setattr(build, "_sync", change_at_publish)
        with pytest.raises(ValueError, match="inventory"):
            build.finish(config, assets)
        assert injected
    assert not (output / "config.json").exists()


def test_finish_publishes_exact_inventory_with_assets(tmp_path):
    output, source = tmp_path / "out", tmp_path / "asset"
    source.write_bytes(b"original asset")
    receipt = ling._fingerprint(source)[0]
    assets = {
        "tokenizer.json": (source, receipt),
        "dspark/config.json": (source, receipt),
    }
    layout = {"w": ("F32", (1,))}
    with ling._Build(output, {}, [layout], assets) as build:
        build.write({"w": mx.array([1.0])})
    with ling._Build(output, {}, [layout], assets) as build:
        build.finish({}, assets)
        assert {p.name for p in output.iterdir()} == {
            ling._JOURNAL,
            ling._INDEX,
            build.names[0],
            "config.json",
            "tokenizer.json",
            "dspark",
        }
    assert {p.name for p in (output / "dspark").iterdir()} == {"config.json"}
    assert all((output / name).read_bytes() == source.read_bytes() for name in assets)


def test_t3_q8_and_original_precision_are_distinct_output_roles():
    kda = "model.layers.4.attention.q_proj.weight"
    source = mx.arange(128 * 64, dtype=mx.float32).reshape(128, 64) / 4096
    packed = ling._encode_passthrough(kda, source, {kda})
    assert set(packed) == {
        kda,
        kda.replace("weight", "scales"),
        kda.replace("weight", "biases"),
    }
    assert packed[kda].dtype == mx.uint32
    head = "lm_head.weight"
    assert ling._encode_passthrough(head, source, {kda})[head] is source
    with pytest.raises(ValueError, match="Q8"):
        ling._encode_passthrough(kda, source[:, :63], {kda})


def test_inventory_preserves_original_precision_and_pairs_the_t3_banks():
    cfg = ling33_config()
    cfg["text_config"]["layer_group_size"] = [1, 0] * 36
    q8 = "model.layers.4.attention.q_proj.weight"
    mla = "model.layers.5.attention.q_proj.weight"
    dense = "model.layers.4.attention.k_proj.weight"
    raw = {f"{key}.weight": ("BF16", shape) for key, shape in ling33_shapes().items()}
    raw.update(
        {
            q8: ("F8_E4M3", (128, 128)),
            mla: ("F8_E4M3", (128, 128)),
            dense: ("BF16", (128, 128)),
        }
    )
    raw.update(
        {
            f"model.layers.{i}.post_attention_layernorm.weight": ("BF16", (4096,))
            for i in range(72)
        }
    )
    raw["model.word_embeddings.weight"] = ("BF16", (128, 4096))
    discovered = {
        key: {"sources": [key], "shape": shape} for key, (_, shape) in raw.items()
    }
    for key in (q8, mla):
        raw[key + "_scale_inv"] = ("F32", (1, 1))
    chosen, layouts, _, entries, banks, routed = ling._inventory(
        cfg, raw, {q8, mla}, discovered, targets.ling33_bank_codes(3)
    )
    assert chosen == {q8}
    assert layouts[4][q8] == ("U32", (128, 32))
    assert layouts[4][dense] == layouts[5][mla] == ("BF16", (128, 128))
    assert len(entries) == 136 and len(banks) == len(routed) == 68
    assert {spec["code"] for spec in entries.values()} == {"t3"}
    assert routed[4]["model.layers.4.mlp.switch_mlp.down_proj.tq_isign"] == (
        "U32",
        (512, 5, 8),
    )

    overrides = {i: rate for i, rate in enumerate((2, 2.5, 3, 3.5, 4, 5, 6), 4)}
    _, _, _, mixed, _, output = ling._inventory(
        cfg, raw, {q8, mla}, discovered, targets.ling33_bank_codes(3, overrides)
    )
    for i, code in enumerate(codes.SPEC, 4):
        root = f"model.layers.{i}.mlp.switch_mlp"
        assert (
            mixed[f"{root}.gate_up_proj"]
            == mixed[f"{root}.down_proj"]
            == {"code": code}
        )
        assert output[i][f"{root}.gate_up_proj.tq_isign"] == ("U32", (1, 128))
        assert output[i][f"{root}.down_proj.tq_isign"] == ("U32", (512, 5, 8))
        for suffix, k in (("gate_up_proj", 4096), ("down_proj", 1280)):
            states = np.zeros((8 * (k // 16), 64), np.uint32)
            tiles = encode.tile_words(states, states, code)
            expected = codes.repack(tiles, code, 128, k).reshape(128, -1).shape[-1]
            assert output[i][f"{root}.{suffix}.tq_words"][1][-1] == expected


@pytest.mark.parametrize(
    "shape", [(0, 128, 128), (2, 128, 0), (2, 127, 128), (2, 128, 130), (2, 128, 2688)]
)
def test_bad_trellis_geometry_fails_with_writer_error(shape):
    with pytest.raises(ValueError, match="invalid trellis geometry"):
        ling._routed_layout(
            "model.layers.4.mlp.switch_mlp.down_proj", shape, False, "t6"
        )


@pytest.mark.parametrize("code", codes.SPEC)
def test_metal_backend_specializes_each_writer_code_without_launching(
    code, monkeypatch
):
    generated = []
    monkeypatch.setattr(
        mx.fast, "metal_kernel", lambda **kwargs: generated.append(kwargs)
    )
    for arch in ("applegpu_g14x", "applegpu_g15x", "applegpu_g17x"):
        monkeypatch.setattr(mx, "device_info", lambda arch=arch: {"architecture": arch})
        with monkeypatch.context() as m:
            m.setattr(encode, "_launch", encode._launch.__wrapped__)
            encode._search_kernel.__wrapped__(code)
            assert 0 < encode._launch(code)["threads"] <= 1024
    encode._decode_kernel.__wrapped__(code)
    assert len(generated) == 4 and all(code in k["name"] for k in generated)
    assert all(not re.search(r"@[A-Z0-9_]+@", k["source"]) for k in generated)
    assert encode.chunk_tiles(code) > 0


def _cpu_code_values(states, fine, code):
    """Reference feedback values for explicitly supplied packed state paths."""
    spec = codes.SPEC[code]
    host = np.asarray(states)
    if spec["kind"] == "syav":
        return mx.array(
            np.stack(
                [_decode_values(host[:, j], j % 4, code) for j in range(64)], axis=1
            )
        )
    phase = np.arange(64) % 4
    host = host & np.uint32((1 << spec["L"]) - 1)
    a = host * np.array(codes.STEP_K0, np.uint32)[phase]
    nibble = np.uint32(0xF0F0F0F)
    coarse = (a & nibble) + ((a >> 4) & nibble)
    if spec["NN"] == 3:
        coarse += (host * np.array(codes.STEP_K1, np.uint32)[phase]) & nibble
    lanes = np.arange(0, 32, 8, dtype=np.uint32)
    coarse = (coarse[..., None] >> lanes) & 255
    fine = (np.asarray(fine)[..., None] >> (lanes // 2)) & 15
    q = (coarse * spec["SC"] + fine * spec["DELTA"]).astype(np.float32)
    return mx.array((q - codes.CENTRE[code]) * encode.UNIT[code])


def test_banked_writer_preserves_expert_signs_across_spans(tmp_path, monkeypatch):
    path = "model.layers.4.mlp.switch_mlp.down_proj"
    shape = (2, 128, 128)

    def search(tiles, code):
        states = mx.zeros(tiles.shape[:2], dtype=mx.uint32)
        return states, states

    monkeypatch.setattr(encode, "values", _cpu_code_values)
    writer = OqhWriter(
        SimpleNamespace(output=tmp_path, weight_map={}),
        {"tensors": {path: {"code": "t3"}}},
        {path: shape},
        targets.LING33,
        0,
        lambda *_: None,
        search=search,
    )
    gram = mx.eye(128)
    for e in (1, 0):
        writer._start(
            path,
            (gram * (e + 1))[None],
            gram,
            path,
            {},
            experts=True,
            shared_isign=False,
            span=(e, shape[0]),
        )
        writer._step_while(1)
        assert bool(writer._out) == (e == 0)
    writer._flush_oqh()
    packed = mx.load(str(tmp_path / writer.weight_map[f"{path}.tq_words"]))
    assert {key: arr.shape for key, arr in packed.items()} == {
        key: dims
        for key, (_, dims) in ling._routed_layout(path, shape, False, "t3").items()
    }
    signs = np.unpackbits(
        np.asarray(packed[f"{path}.tq_osign"]).view(np.uint8).reshape(2, -1),
        axis=1,
        bitorder="little",
    )
    for e in range(2):
        np.testing.assert_array_equal(signs[e], fmt.make_signs(f"{path}.{e}", 128) < 0)
    assert mx.array_equal(
        packed[f"{path}.tq_rscale"][1], 2 * packed[f"{path}.tq_rscale"][0]
    ).item()


def test_mixed_walk_replays_all_native_codes_and_reopens_one_checkpoint(
    tmp_path, monkeypatch
):
    chosen = targets.ling33_bank_codes(
        3, dict(zip(range(4, 11), (2, 2.5, 3, 3.5, 4, 5, 6)))
    )
    chosen = [chosen[i] for i in range(4, 11)]
    args = SimpleNamespace(
        num_hidden_layers=len(chosen), num_experts=2, num_experts_per_tok=1
    )

    class Layer(nn.Module):
        is_global = False

        def __init__(self, args, layer):
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.switch_mlp = SwitchGLU(128, 128, 2)
            self.gain = mx.array(1.0)

        def __call__(self, x, *, mask=None):
            routes = (x[..., :1] > 0).astype(mx.uint32)
            return self.gain * x + self.mlp.switch_mlp(x, routes).squeeze(-2)

    embed = mx.ones((8, 128), mx.float32)
    embed[:, 0] = mx.array([-1, 1] * 4, mx.float32)
    embed_key = "model.word_embeddings.weight"
    source_data = {embed_key: embed}
    layouts, branches, bank_layouts, kv = {}, {}, {}, {}
    order = [{embed_key: ("F32", embed.shape)}]
    for i, code in enumerate(chosen):
        prefix = f"model.layers.{i}."
        bank = prefix + "mlp.switch_mlp"
        specs = [
            (bank + ".gate_up_proj", (2, 256, 128), True),
            (bank + ".down_proj", (2, 128, 128), False),
        ]
        layer = Layer(args, i)
        for proj in (
            layer.mlp.switch_mlp.gate_proj,
            layer.mlp.switch_mlp.up_proj,
            layer.mlp.switch_mlp.down_proj,
        ):
            proj.weight = mx.broadcast_to(mx.eye(128)[None] * 0.1, (2, 128, 128))
        source_data.update(
            {prefix + key: val for key, val in tree_flatten(layer.parameters())}
        )
        layouts[i] = {prefix + "gain": ("F32", ())}
        branches[i] = (bank, specs, code)
        bank_layouts[i] = {
            key: spec
            for projection in specs
            for key, spec in ling._routed_layout(*projection, code).items()
        }
        kv.update({path: {"code": code} for path, *_ in specs})
        order += [layouts[i], bank_layouts[i]]
    infile = tmp_path / "input.safetensors"
    mx.save_safetensors(str(infile), source_data)

    def plan():
        lazy = ling._OriginalIndex([infile])
        return oq._DiscoveredPlan(
            {
                key: {"shape": val.shape, "transform": "passthrough", "sources": [key]}
                for key, val in source_data.items()
            },
            lazy,
        )

    seen = []

    def states_for(code, tiles):
        spec = codes.SPEC[code]
        rng = np.random.default_rng(spec["W"])
        symbols = rng.integers(1 << spec["KS"], size=64, dtype=np.uint32)
        state = 0
        for sym in symbols[-4:]:
            state = (state << spec["KS"]) | int(sym)
        ring = np.empty(64, np.uint32)
        for j, sym in enumerate(symbols):
            state = ((state << spec["KS"]) | int(sym)) & 0xFFFFFFFF
            ring[j] = state
        fine = np.zeros(64, np.uint32)
        if "F" in spec:
            for lane in range(4):
                fine |= rng.integers(1 << spec["F"], size=64, dtype=np.uint32) << (
                    4 * lane
                )
        return [np.tile(a, (tiles, 1)) for a in (ring, fine)]

    def search(values, code):
        seen.append(code)
        return tuple(mx.array(a) for a in states_for(code, len(values)))

    monkeypatch.setattr(ling.rounding, "search_tiles", search)
    monkeypatch.setattr(ling.rounding.encode, "values", _cpu_code_values)
    inventory = (set(), layouts, {-1: [embed_key]}, kv, branches, bank_layouts)
    config = {fmt.CONFIG_KEY: {"version": 2, "tensors": kv}}
    inputs = mx.arange(8, dtype=mx.int32)[None]
    out = tmp_path / "mixed"

    def stop_after_second(phase, pct, detail, meta):
        if len(set(seen)) == 2:
            raise InterruptedError

    with (
        pytest.raises(InterruptedError),
        ling._Build(out, {"codes": chosen}, order) as build,
    ):
        ling._walk(
            plan(),
            Layer,
            args,
            inputs,
            inventory,
            build,
            lambda: None,
            stop_after_second,
        )
    assert not (out / "config.json").exists()
    with (
        pytest.raises(ValueError, match="identity"),
        ling._Build(out, {"codes": chosen[::-1]}, order),
    ):
        pass
    with ling._Build(out, {"codes": chosen}, order) as build:
        assert build.next == 5
        ling._walk(plan(), Layer, args, inputs, inventory, build, lambda: None, None)
        build.finish(config, {})
    assert list(dict.fromkeys(seen)) == chosen
    # 2 experts, both projections, eight 16-column feedback blocks each.
    assert all(seen.count(code) == 32 for code in chosen)
    cfg = json.loads((out / "config.json").read_bytes())
    index = json.loads((out / ling._INDEX).read_bytes())["weight_map"]
    assert cfg == config and set(index) == {key for layout in order for key in layout}
    for _, specs, code in branches.values():
        for prefix, (_, n, k), _ in specs:
            key = prefix + ".tq_words"
            shard = mx.load(str(out / index[key]))
            flat_tiles = n * k // codes.TILE_VALUES
            expected = codes.repack(
                encode.tile_words(*states_for(code, flat_tiles), code), code, n, k
            ).reshape(n, -1)
            assert np.count_nonzero(expected)
            for words in np.asarray(shard[key]):
                np.testing.assert_array_equal(words, expected)
            assert mx.min(shard[prefix + ".tq_rscale"]).item() > 0


def test_incomplete_shard_is_not_a_resume_seal(tmp_path):
    layout = {"w": ("F32", (2,))}
    output = tmp_path / "out"
    with ling._Build(output, {"pin": "one"}, [layout]) as build:
        assert not (output / "config.json").exists()
        build.write({"w": mx.array([1.0, 2.0])})
    shard = next(output.glob("*.safetensors"))
    data = shard.read_bytes()
    shard.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    with (
        pytest.raises(ValueError, match="digest"),
        ling._Build(output, {"pin": "one"}, [layout]),
    ):
        pass
    with (
        pytest.raises(ValueError, match="identity"),
        ling._Build(output, {"pin": "two"}, [layout]),
    ):
        pass
    assert not (output / "config.json").exists()


@pytest.mark.parametrize("name_linked", [False, True])
def test_recovers_pending_during_both_publish_windows(
    tmp_path, monkeypatch, name_linked
):
    layout = {"w": ("F32", (2,))}
    output = tmp_path / "out"
    with pytest.raises(InterruptedError), ling._Build(output, {}, [layout]) as build:

        def stop():
            if name_linked:
                ling.os.link(output / ling._SHARD_TMP, output / build.names[0])
            raise InterruptedError()

        monkeypatch.setattr(build, "_commit_pending", stop)
        build.write({"w": mx.array([1.0, 2.0])})
    assert not (output / "config.json").exists()
    with ling._Build(output, {}, [layout]) as resumed:
        assert resumed.next == 1
        resumed.finish({"model_type": "fixture"}, {})
    index = json.loads((output / ling._INDEX).read_text())
    assert index["metadata"]["total_size"] == 8
    assert mx.load(str(output / index["weight_map"]["w"]))["w"].tolist() == [1, 2]
    assert not (output / ling._SHARD_TMP).exists()
    with pytest.raises(ValueError, match="complete"), ling._Build(output, {}, [layout]):
        pass


def test_non_owned_symlink_output_is_untouched(tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    sentinel = other / ".refine-untouched"
    sentinel.write_text("keep")
    symlink = tmp_path / "out"
    symlink.symlink_to(other, target_is_directory=True)
    with pytest.raises(OSError), ling._Build(symlink, {}, [{"w": ("F32", (1,))}]):
        pass
    assert list(other.iterdir()) == [sentinel]
    assert sentinel.read_text() == "keep"


@pytest.mark.parametrize(
    "reader", [oq._LazyTensorIndex, ling._OriginalIndex], ids=["generic", "ling"]
)
def test_native_fp8_safetensors_index_and_lazy_source_round_trip(
    tmp_path, oq_index_available, reader
):
    weight, scales = "p.weight", "p.weight_scale_inv"
    n, k = 240, 192
    weight_bytes = n * k
    header = json.dumps(
        {
            weight: {
                "dtype": "F8_E4M3",
                "shape": [n, k],
                "data_offsets": [0, weight_bytes],
            },
            scales: {
                "dtype": "F32",
                "shape": [2, 2],
                "data_offsets": [weight_bytes, weight_bytes + 16],
            },
        }
    ).encode()
    shard = tmp_path / "model.safetensors"
    shard.write_bytes(
        struct.pack("<Q", len(header))
        + header
        + b"\x38" * weight_bytes
        + struct.pack("<4f", 0.5, 2.0, 4.0, 8.0)
    )
    index = tmp_path / ling._INDEX
    index.write_text(
        json.dumps({"weight_map": {weight: shard.name, scales: shard.name}})
    )
    raw, files, _, fp8 = ling._original_layout(tmp_path)
    assert raw[weight] == ("F8_E4M3", (n, k)) and fp8 == {weight}
    config = ling33_config()
    config["text_config"]["quantization_config"] = {
        "quant_method": "fp8",
        "weight_block_size": [128, 128],
    }
    restored = reader(files, config=config)[weight]
    assert restored.shape == (n, k) and restored.dtype == mx.bfloat16
    assert [
        restored[i, j].item()
        for i, j in ((127, 127), (127, 128), (128, 127), (128, 128))
    ] == [0.5, 2, 4, 8]
    index.write_text(json.dumps({"weight_map": {weight: shard.name}}))
    with pytest.raises(ValueError, match="index/header mismatch"):
        ling._original_layout(tmp_path)


def _decode_values(states, phase, code="t3"):
    r = states * np.uint32(codes.SYAV_K[phase])
    w = (r & np.uint32(0x87878787)) * np.uint32(17) + r
    data = ((w[..., None] >> np.arange(0, 32, 8, dtype=np.uint32)) & 255).astype(
        np.float32
    )
    return (data - codes.CENTRE[code]) * encode.UNIT[code]


def _fixture_cpu_t3(targets, code):
    """Portable nearest-state fixture; native Metal search remains untested on CPU."""
    assert code == "t3"
    data = np.asarray(targets)
    prev = np.zeros(data.shape[0], np.uint32)
    out = np.empty(data.shape[:2], np.uint32)
    for j in range(64):
        if j < 62:
            candidates = (prev[:, None] << 12) | np.arange(4096, dtype=np.uint32)
            error = (_decode_values(candidates, j % 4) - data[:, j, None]) ** 2
            prev = candidates[
                np.arange(len(candidates)), np.argmin(error.sum(-1), axis=1)
            ]
        else:
            prev = prev << 12  # Close the ring with at least 20 zero bits.
        out[:, j] = prev
    return mx.array(out), mx.zeros_like(mx.array(out))


def _reopen_matrix(tensors, e, shared):
    """Decode serialized t3 words independently of the writer and Metal."""
    words, scales, isign, osign = (
        np.asarray(tensors[f"tq_{k}"]) for k in ("words", "rscale", "isign", "osign")
    )
    words, scales, osign = words[e], scales[e], osign[e]
    isign = isign if shared else isign[e]
    n, k = words.shape[0], isign.size * 32
    assert k == 128  # One tail slab in this fixture.
    bits_per_tile, words_per_tile = 768, 24
    ordered = words.reshape(n // 16, words_per_tile // 4, k // 16, 4).transpose(
        0, 2, 1, 3
    )
    order = [
        6 * g + v
        for lo, hi in ((0, 4), (4, 6))
        for g in range(4)
        for v in range(lo, hi)
    ]
    ring = np.empty((n // 16, k // 16, words_per_tile), np.uint32)
    ring[..., order] = ordered.reshape(ring.shape)
    bits = np.unpackbits(ring.astype(">u4").view(np.uint8), axis=-1)
    unpacked = []
    for j in range(64):
        start = ((j + 1) * 12 - 32) % bits_per_tile
        window = bits[..., (start + np.arange(32)) % bits_per_tile]
        state = (
            window.astype(np.uint32) << np.arange(31, -1, -1, dtype=np.uint32)
        ).sum(-1, dtype=np.uint32)
        unpacked.append(_decode_values(state, j % 4))
    w = np.stack(unpacked, axis=2).reshape(n // 16, k // 16, 16, 16)
    w = w.transpose(0, 2, 1, 3).reshape(n, k) * (scales[:, None] / encode.UNIT["t3"])
    h = np.ones((1, 1), np.float32)
    while h.shape[0] < 128:
        h = np.block([[h, h], [h, -h]])
    h /= np.sqrt(128)

    def sign(words):
        return 1.0 - 2.0 * np.unpackbits(words.view(np.uint8), bitorder="little")

    w = (w @ h) * sign(isign)
    return (h @ w.reshape(-1, 128, k)).reshape(n, k) * sign(osign)[:, None]


def test_cpu_checkpoint_rounds_original_routes_and_reopens_strictly(
    tmp_path, monkeypatch
):
    from omlx.patches.bailing_hybrid import apply_bailing_hybrid_patch

    apply_bailing_hybrid_patch()
    from mlx_lm.models.bailing_hybrid import ClampedSwiGLU

    class Block(nn.Module):
        is_global = False

        def __init__(self, args, layer):
            super().__init__()
            self.attention = nn.Module()
            self.attention.q_proj = nn.Linear(128, 128, bias=False)
            self.mlp = nn.Module()
            self.mlp.switch_mlp = SwitchGLU(128, 128, 2, activation=ClampedSwiGLU(0.2))

        def __call__(self, x, *, mask=None):
            hidden = self.attention.q_proj(x)
            idx = (hidden[..., :1] > 0).astype(mx.uint32)
            return x + self.mlp.switch_mlp(hidden, idx).squeeze(-2)

    args = SimpleNamespace(num_hidden_layers=1, num_experts=2, num_experts_per_tok=1)
    source = tmp_path / "input.safetensors"
    original = Block(args, 0)
    mx.random.seed(71)
    original.mlp.switch_mlp.gate_proj.weight = mx.random.normal((2, 128, 128)) * 0.1
    original.mlp.switch_mlp.up_proj.weight = mx.random.normal((2, 128, 128)) * 0.1
    original.mlp.switch_mlp.down_proj.weight = mx.random.normal((2, 128, 128)) * 0.03
    original.attention.q_proj.weight = mx.eye(128)
    embed = mx.random.normal((16, 128))
    embed[:, 0] = mx.array([-1, 1] * 8, mx.float32)
    prefix = "model.layers.0."
    embedding = "model.word_embeddings.weight"
    mx.save_safetensors(
        str(source),
        {
            embedding: embed,
            **{prefix + name: arr for name, arr in tree_flatten(original.parameters())},
        },
    )
    raw = ling._layout(source)
    dp = oq._DiscoveredPlan(
        {
            key: {"shape": shp, "transform": "passthrough", "sources": [key]}
            for key, (_, shp) in raw.items()
        },
        ling._OriginalIndex([source]),
    )
    bank = prefix + "mlp.switch_mlp"
    specs = [
        (bank + ".gate_up_proj", (2, 256, 128), True),
        (bank + ".down_proj", (2, 128, 128), False),
    ]
    layout = {
        key: spec
        for row in specs
        for key, spec in ling._routed_layout(*row, "t3").items()
    }
    kda = prefix + "attention.q_proj.weight"
    trunk = {
        kda: ("U32", (128, 32)),
        kda.replace("weight", "scales"): ("F32", (128, 2)),
        kda.replace("weight", "biases"): ("F32", (128, 2)),
    }
    entries = {path: {"code": "t3"} for path, *_ in specs}
    inventory = (
        {kda},
        {0: trunk},
        {-1: [embedding]},
        entries,
        {0: (bank, specs, "t3")},
        {0: layout},
    )
    if not mx.metal.is_available():
        monkeypatch.setattr(ling.rounding, "search_tiles", _fixture_cpu_t3)
        monkeypatch.setattr(ling.rounding.encode, "values", _cpu_code_values)

    observed = []
    factor = ling.rounding.factor

    def capture(gram, signs):
        observed.append(np.asarray(gram)[0].copy())
        return factor(gram, signs)

    monkeypatch.setattr(ling.rounding, "factor", capture)
    out = tmp_path / "out"
    cfg = {
        fmt.CONFIG_KEY: {"version": 2, "tensors": entries},
        "quantization": {"bits": 8, "group_size": 64, "mode": "affine"},
    }
    with ling._Build(
        out, {"fixture": True}, [{embedding: raw[embedding]}, trunk, layout]
    ) as build:
        ling._walk(
            dp,
            Block,
            args,
            mx.arange(16, dtype=mx.int32)[None],
            inventory,
            build,
            lambda: None,
            None,
        )
        build.finish(cfg, {})
    for expert in range(2):
        x = embed[expert::2]
        proj = original.mlp.switch_mlp
        g, u = x @ proj.gate_proj.weight[expert].T, x @ proj.up_proj.weight[expert].T
        assert mx.any(nn.silu(g) > 0.2).item()
        mid = mx.minimum(nn.silu(g), 0.2) * mx.clip(u, -0.2, 0.2)
        np.testing.assert_allclose(observed[expert], np.asarray(x.T @ x), atol=1e-5)
        np.testing.assert_allclose(
            observed[2 + expert], np.asarray(mid.T @ mid), atol=2e-6
        )
    index = json.loads((out / ling._INDEX).read_bytes())["weight_map"]
    assert set(index) == {embedding, *trunk, *layout}
    assert json.loads((out / "config.json").read_bytes()) == cfg
    weights = {
        key.removeprefix(prefix): value
        for name in sorted(set(index.values()))
        for key, value in mx.load(str(out / name)).items()
        if key.startswith(prefix)
    }
    reopened = Block(args, 0)
    nn.quantize(
        reopened,
        bits=8,
        group_size=64,
        class_predicate=lambda path, _: path == "attention.q_proj",
    )
    if importlib.util.find_spec("mlx_vlm") is not None:
        from omlx.oqh import trellis

        assert trellis.swap_modules(reopened, weights) == 1
        reopened.load_weights(list(weights.items()), strict=True)
        assert reopened.mlp.switch_mlp.code == "t3"
    else:
        reopened.attention.q_proj.load_weights(
            [
                (key.removeprefix("attention.q_proj."), val)
                for key, val in weights.items()
                if key.startswith("attention.q_proj.")
            ],
            strict=True,
        )
    assert reopened.attention.q_proj.bits == 8
    # Compare with the same backend's Q8 identity, including its rounding.
    q = reopened.attention.q_proj
    identity = mx.eye(embed.shape[-1], dtype=embed.dtype)
    packed = mx.quantize(identity, group_size=64, bits=8)
    for actual, expected in zip((q.weight, q.scales, q.biases), packed):
        assert mx.array_equal(actual, expected).item()
    reference_q8 = mx.quantized_matmul(
        embed, *packed, transpose=True, group_size=64, bits=8
    )
    assert mx.array_equal(q(embed), reference_q8).item()
    for expert in range(2):

        def read(proj, shared, expert=expert):
            prefix = f"mlp.switch_mlp.{proj}."
            return _reopen_matrix(
                {
                    key.removeprefix(prefix): value
                    for key, value in weights.items()
                    if key.startswith(prefix)
                },
                expert,
                shared,
            )

        x = np.asarray(embed[expert::2])
        proj = original.mlp.switch_mlp
        gate_up = mx.concatenate(
            [proj.gate_proj.weight[expert], proj.up_proj.weight[expert]]
        )
        g, u = mx.split(mx.array(x) @ gate_up.T, 2, axis=-1)
        mid = np.asarray(mx.minimum(nn.silu(g), 0.2) * mx.clip(u, -0.2, 0.2))
        for inputs, reconstructed, source in (
            (x, read("gate_up_proj", True), gate_up),
            (mid, read("down_proj", False), proj.down_proj.weight[expert]),
        ):
            reference = inputs @ np.asarray(source).T
            assert np.linalg.norm(
                inputs @ reconstructed.T - reference
            ) < 0.6 * np.linalg.norm(reference)
    assert mx.array_equal(mx.load(str(out / index[embedding]))[embedding], embed).item()
