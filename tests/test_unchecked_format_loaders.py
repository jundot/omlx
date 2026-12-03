# SPDX-License-Identifier: Apache-2.0
"""Direct calls to unsupported readers obey the same rule as pool admission."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from omlx import formats
from omlx.cluster.progressive_loading import progressive_sharded_load
from omlx.engine import sts, stt, tts
from omlx.engine.splash import SplashEngine, SplashOptions
from omlx.engine.transformers_engine import TorchEmbeddingModel, TorchRerankerModel
from omlx.engine.transformers_llm import TransformersLLMEngine
from omlx.formats import testing
from omlx.models import embedding, reranker
from omlx.patches import qwen38_modelopt_mixed
from omlx.patches.deepseek_v41 import loading as deepseek_v41
from omlx.patches.ernie5_5 import loading as ernie5_5
from omlx.patches.mimo_v2 import omnimodal
from omlx.utils.model_loading import maybe_load_custom_quantization


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / "tiny-reranker"
    path.mkdir()
    (path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "llama",
                "omlx_quant_formats": {"toy": {}},
            }
        )
    )
    with testing.verified("llama"):
        yield path


def entered(*args, **kwargs):
    pytest.fail("unchecked loader reached its backend")


@pytest.mark.parametrize("role", ["jina", "causal", "vl_reranker", "encoder"])
def test_direct_model_load_refuses_even_when_the_backbone_is_verified(
    checkpoint, monkeypatch, role
):
    config = checkpoint / "config.json"
    dispatch = {
        "jina": ("JinaForRanking", "_load_jina_reranker"),
        "causal": ("Qwen3ForCausalLM", "_load_causal_lm"),
        "vl_reranker": ("Qwen3VLForConditionalGeneration", "_load_vl_reranker"),
    }
    if role == "encoder":
        model = embedding.MLXEmbeddingModel(str(checkpoint))
        monkeypatch.setattr(model, "_load_mlx_vlm", entered)
    else:
        arch, reader = dispatch[role]
        config.write_text(
            json.dumps({**json.loads(config.read_text()), "architectures": [arch]})
        )
        model = reranker.MLXRerankerModel(str(checkpoint))
        monkeypatch.setattr(model, reader, entered)
    with pytest.raises(formats.FormatRefusedError) as error:
        model.load()
    assert error.value.path == checkpoint and error.value.mode == "toy"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["stt", "sts", "tts", "external"])
async def test_direct_engine_start_refuses_before_audio_or_external_loading(
    checkpoint, monkeypatch, kind
):
    if kind == "external":
        engine = SplashEngine(
            str(checkpoint), "tiny", Mock(), checkpoint, checkpoint, SplashOptions()
        )
        monkeypatch.setattr(engine, "_load_tokenizer", entered)
    else:
        module, cls = {
            "stt": (stt, stt.STTEngine),
            "sts": (sts, sts.STSEngine),
            "tts": (tts, tts.TTSEngine),
        }[kind]
        monkeypatch.setattr(module, "get_mlx_executor", entered)
        engine = cls(str(checkpoint))
    with pytest.raises(formats.FormatRefusedError) as error:
        await engine.start()
    assert error.value.path == checkpoint and error.value.mode == "toy"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("module", "engine_type"),
    [(stt, stt.STTEngine), (sts, sts.STSEngine), (tts, tts.TTSEngine)],
)
async def test_audio_hub_readers_check_the_resolved_config_before_weights(
    checkpoint, monkeypatch, module, engine_type
):
    import mlx_audio.utils

    repo = "test-org/deepfilternet"
    downloads = []

    def snapshot(repo_id, *, allow_patterns=None, **kwargs):
        assert repo_id == repo
        assert set(allow_patterns or ()) == {"config.json"}
        downloads.append(repo_id)
        return str(checkpoint)

    monkeypatch.setattr(mlx_audio.utils, "snapshot_download", snapshot)
    monkeypatch.setattr(module, "get_mlx_executor", entered)
    with pytest.raises(formats.FormatRefusedError) as error:
        await engine_type(repo).start()
    assert downloads == [repo]
    assert error.value.path == checkpoint and error.value.mode == "toy"


@pytest.mark.parametrize(
    "reader",
    [deepseek_v41.load, ernie5_5.load, omnimodal.load, qwen38_modelopt_mixed.load],
)
def test_direct_special_checkpoint_readers_require_their_own_weight_layout(
    checkpoint, reader
):
    with pytest.raises(formats.FormatRefusedError) as error:
        reader(checkpoint)
    assert error.value.path == checkpoint and error.value.mode == "toy"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["torch_embed", "torch_rerank", "torch_llm"])
async def test_transformers_engine_readers_refuse_quant_format_checkpoints(
    checkpoint, monkeypatch, kind
):
    from omlx.engine import transformers_engine, transformers_llm

    monkeypatch.setattr(transformers_engine, "_load_on_mps", entered)
    monkeypatch.setattr(transformers_engine.AutoTokenizer, "from_pretrained", entered)
    monkeypatch.setattr(transformers_llm, "load_config", entered)
    if kind == "torch_embed":
        model = TorchEmbeddingModel(str(checkpoint))
        with pytest.raises(formats.FormatRefusedError) as error:
            model.load()
    elif kind == "torch_rerank":
        model = TorchRerankerModel(str(checkpoint))
        with pytest.raises(formats.FormatRefusedError) as error:
            model.load()
    else:
        engine = TransformersLLMEngine(str(checkpoint))
        with pytest.raises(formats.FormatRefusedError) as error:
            await engine.start()
    assert error.value.path == checkpoint and error.value.mode == "toy"


@pytest.mark.parametrize("method", ["paroquant", "compressed-tensors"])
def test_custom_quantization_never_preempts_the_checked_format_loader(
    checkpoint, monkeypatch, method
):
    file = checkpoint / "config.json"
    config = json.loads(file.read_text())
    config["quantization_config"] = {"quant_method": method}
    file.write_text(json.dumps(config))
    monkeypatch.setattr(
        qwen38_modelopt_mixed, "is_supported_config", lambda config: True
    )
    monkeypatch.setattr(qwen38_modelopt_mixed, "load", entered)
    with pytest.raises(formats.FormatRefusedError) as error:
        maybe_load_custom_quantization(str(checkpoint), is_vlm=True)
    assert error.value.path == checkpoint and error.value.mode == "toy"


@pytest.mark.parametrize("group", ["pipeline_group", "tensor_group"])
def test_custom_rank_loaders_refuse_before_dispatching_a_shard(
    checkpoint, monkeypatch, group
):
    config = json.loads((checkpoint / "config.json").read_text())
    family = "test_stage"
    config["model_type"] = family
    (checkpoint / "config.json").write_text(json.dumps(config))
    monkeypatch.setitem(
        sys.modules,
        f"mlx_lm.models.{family}",
        SimpleNamespace(
            load_pipeline_stage=entered,
            load_tensor_shard=entered,
        ),
    )
    utils = SimpleNamespace(
        _download=lambda *a, **kw: checkpoint,
        load_config=lambda path: json.loads((path / "config.json").read_text()),
        load_tokenizer=lambda *a, **kw: None,
    )
    with testing.verified(family), pytest.raises(formats.FormatRefusedError) as err:
        progressive_sharded_load(
            str(checkpoint), utils_module=utils, **{group: object()}
        )
    assert err.value.path == checkpoint and err.value.mode == "toy"


@pytest.mark.parametrize(
    "marker",
    [
        {"omlx_quant_formats": {}},
        {"text_config": {"omlx_quant_formats": {"toy": {}}}},
    ],
)
def test_expert_offload_refuses_before_opening_its_weight_store(
    tmp_path, monkeypatch, marker
):
    import mlx.nn as nn

    from omlx.patches import moe_expert_offload, moe_offload_compat

    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "qwen4_exp", **marker})
    )
    monkeypatch.setattr(moe_expert_offload, "CheckpointExpertStore", entered)
    assert moe_expert_offload.apply_moe_expert_offload(nn.Module(), tmp_path) == 0
    assert moe_offload_compat.moe_offload_compatibility(tmp_path) == (
        False,
        moe_offload_compat.IN_QUANT_FORMAT,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("engine_type", [stt.STTEngine, tts.TTSEngine, sts.STSEngine])
async def test_audio_hub_readers_name_the_missing_audio_extra(monkeypatch, engine_type):
    for name in tuple(sys.modules):
        if name.startswith("mlx_audio."):
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "mlx_audio", None)
    message = r"Install it with: pip install .*omlx\[audio\]"
    with pytest.raises(ImportError, match=message):
        await engine_type("test-org/deepfilternet").start()


def test_relative_audio_directory_is_checked_locally(checkpoint, monkeypatch):
    import mlx_audio.utils

    from omlx.patches.format_load import checked_audio_path

    monkeypatch.chdir(checkpoint.parent)
    monkeypatch.setattr(mlx_audio.utils, "get_model_path", entered)
    with pytest.raises(formats.FormatRefusedError) as refused:
        checked_audio_path(checkpoint.name, "audio_stt")
    assert (refused.value.path, refused.value.mode) == (checkpoint, "toy")


@pytest.mark.asyncio
@pytest.mark.parametrize("exists", [False, True], ids=["missing", "present"])
async def test_local_sts_checks_the_stock_config_once_before_loading(
    tmp_path, monkeypatch, exists
):
    import mlx_audio.utils

    source = tmp_path / "deepfilternet"
    config = source / "config.json"
    if exists:
        source.mkdir()
        config.write_text('{"model_type":"deepfilternet"}')
    engine = sts.STSEngine(str(source))
    events = []
    read = Path.read_text
    resolve = sts.checked_audio_path

    def observe_resolver(*args):
        events.append("resolve")
        return resolve(*args)

    def observe(path, *args, **kwargs):
        if path == config:
            events.append("config")
        return read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", observe)
    monkeypatch.setattr(sts, "checked_audio_path", observe_resolver)
    monkeypatch.setattr(mlx_audio.utils, "get_model_path", entered)
    monkeypatch.setattr(sts, "get_mlx_executor", lambda: None)
    monkeypatch.setitem(sts._FAMILY_LOADERS, "deepfilternet", events.append)
    await engine.start()
    assert events == ["config", str(source)]


def test_a_missing_absolute_audio_source_stays_local(tmp_path, monkeypatch):
    import mlx_audio.utils

    from omlx.patches.format_load import checked_audio_path

    source = str(tmp_path / "absent")
    monkeypatch.setattr(mlx_audio.utils, "get_model_path", entered)
    assert checked_audio_path(source, "audio_tts") == source


@pytest.mark.asyncio
async def test_stock_audio_hub_reads_weights_from_the_checked_snapshot(
    tmp_path, monkeypatch
):
    import mlx_audio.utils

    snapshot = tmp_path / ("a" * 40)
    snapshot.mkdir()
    (snapshot / "config.json").write_text('{"model_type":"deepfilternet"}')
    source = "test-org/deepfilternet"
    calls = []

    def resolve(repo, *, allow_patterns=None, revision=None):
        calls.append((repo, allow_patterns, revision))
        return snapshot

    seen = []
    monkeypatch.setattr(mlx_audio.utils, "get_model_path", resolve)
    monkeypatch.setattr(sts, "get_mlx_executor", lambda: None)
    monkeypatch.setitem(sts._FAMILY_LOADERS, "deepfilternet", seen.append)
    await sts.STSEngine(source).start()
    assert calls == [(source, ["config.json"], None), (source, None, snapshot.name)]
    assert seen == [str(snapshot)]


def test_inkling2_dflash2_hub_drafter_refuses_format_checkpoint(
    checkpoint, monkeypatch
):
    from omlx.speculative import dflash

    cfg_path = checkpoint / "config.json"
    cfg = json.loads(cfg_path.read_text())
    cfg["architectures"] = ["DFlash2DraftModel"]
    cfg_path.write_text(json.dumps(cfg))

    calls = []

    def fake_get_model_path(repo, *, allow_patterns=None, revision=None):
        calls.append((repo, allow_patterns, revision))
        return checkpoint

    monkeypatch.setattr(dflash, "get_model_path", fake_get_model_path)
    monkeypatch.setattr(dflash.mx, "load", entered)
    target = SimpleNamespace(model=SimpleNamespace(num_visits=4, embed_norm=object()))
    with pytest.raises(formats.FormatRefusedError) as error:
        dflash.load_dflash_drafter("org/dflash2", target)
    assert error.value.path == checkpoint and error.value.mode == "toy"
    assert calls == [("org/dflash2", ["config.json"], None)]


def test_inkling2_dflash2_hub_drafter_handles_varkw_get_model_path(
    tmp_path, checkpoint, monkeypatch
):
    from omlx.speculative import dflash

    cfg_path = checkpoint / "config.json"
    cfg = json.loads(cfg_path.read_text())
    cfg["architectures"] = ["DFlash2DraftModel"]
    cfg_path.write_text(json.dumps(cfg))

    target = SimpleNamespace(model=SimpleNamespace(num_visits=4, embed_norm=object()))

    calls: list[tuple[str, dict]] = []

    def fake_refused(repo, **kwargs):
        calls.append((repo, kwargs))
        return checkpoint

    monkeypatch.setattr(dflash, "get_model_path", fake_refused)
    monkeypatch.setattr(dflash.mx, "load", entered)
    with pytest.raises(formats.FormatRefusedError) as error:
        dflash.load_dflash_drafter("org/dflash2", target)
    assert error.value.path == checkpoint and error.value.mode == "toy"
    assert calls == [("org/dflash2", {"allow_patterns": ["config.json"]})]

    rev = "a" * 40
    stock = tmp_path / rev
    stock.mkdir()
    (stock / "config.json").write_text(
        json.dumps({"architectures": ["DFlash2DraftModel"]})
    )
    calls.clear()

    def fake_stock(repo, **kwargs):
        calls.append((repo, kwargs))
        return stock

    def stop_load(*args, **kwargs):
        raise RuntimeError("stop")

    monkeypatch.setattr(dflash, "get_model_path", fake_stock)
    monkeypatch.setattr(dflash, "_load_inkling2_dflash2", stop_load)
    with pytest.raises(RuntimeError, match="stop"):
        dflash.load_dflash_drafter("org/dflash2", target)
    assert calls == [
        ("org/dflash2", {"allow_patterns": ["config.json"]}),
        ("org/dflash2", {"revision": rev}),
    ]


def test_inkling2_dflash2_rechecks_config_after_unpinned_download(
    tmp_path, checkpoint, monkeypatch
):
    from omlx.speculative import dflash

    cfg_path = checkpoint / "config.json"
    cfg = json.loads(cfg_path.read_text())
    cfg["architectures"] = ["DFlash2DraftModel"]
    cfg_path.write_text(json.dumps(cfg))

    stock = tmp_path / "stock-probe"
    stock.mkdir()
    (stock / "config.json").write_text(
        json.dumps({"architectures": ["DFlash2DraftModel"]})
    )

    def fake_get_model_path(repo, *, allow_patterns=None):
        return stock if allow_patterns else checkpoint

    monkeypatch.setattr(dflash, "get_model_path", fake_get_model_path)
    monkeypatch.setattr(dflash.mx, "load", entered)
    target = SimpleNamespace(model=SimpleNamespace(num_visits=4, embed_norm=object()))
    with pytest.raises(formats.FormatRefusedError) as error:
        dflash.load_dflash_drafter("org/dflash2", target)
    assert error.value.path == checkpoint and error.value.mode == "toy"


def test_transformers_engine_problem_rejects_quant_format(tmp_path, monkeypatch):
    from omlx.engine import transformers_engine

    path = tmp_path / "qwen4-oqel"
    path.mkdir()
    (path / "model.safetensors").write_bytes(b"")
    (path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen4_exp",
                "text_config": {
                    "model_type": "qwen4_exp_text",
                    "quantization": {"bits": 4, "group_size": 64},
                },
                "omlx_quant_formats": {"oqel": {}},
            }
        )
    )
    monkeypatch.setattr(transformers_engine, "pytorch_version", lambda: "2.6.0")
    problem = transformers_engine.transformers_engine_problem("vlm", True, str(path))
    assert problem != "" and "oqel" in problem


@pytest.mark.asyncio
async def test_engine_pool_refuses_verified_format_checkpoint_for_transformers(
    tmp_path, monkeypatch
):
    from omlx.engine_pool import EngineEntry, EnginePool
    from omlx.model_settings import ModelSettings

    path = tmp_path / "qwen4-oqel"
    path.mkdir()
    (path / "model.safetensors").write_bytes(b"")
    (path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen4_exp",
                "text_config": {
                    "model_type": "qwen4_exp_text",
                    "quantization": {"bits": 4, "group_size": 64},
                },
                "omlx_quant_formats": {"oqel": {}},
            }
        )
    )
    pool = EnginePool()
    entry = EngineEntry(
        model_id="qwen4-oqel",
        model_path=str(path),
        model_type="vlm",
        engine_type="vlm",
        estimated_size=1,
    )
    pool._entries["qwen4-oqel"] = entry
    monkeypatch.setattr(pool, "_effective_qwen4_model_settings", entered)
    with pytest.raises(formats.FormatRefusedError) as error:
        await pool._load_engine(
            "qwen4-oqel",
            runtime_settings=ModelSettings(external_engine="transformers"),
        )
    assert error.value.path == path and error.value.mode == "oqel"


@pytest.mark.parametrize("cls", [TorchEmbeddingModel, TorchRerankerModel])
def test_torch_hub_readers_refuse_quant_format(checkpoint, monkeypatch, cls):
    import transformers.utils.hub

    from omlx.engine import transformers_engine

    monkeypatch.setattr(
        transformers.utils.hub,
        "cached_file",
        lambda repo, filename, **kw: str(checkpoint / filename),
    )
    monkeypatch.setattr(transformers_engine, "_load_on_mps", entered)
    monkeypatch.setattr(transformers_engine.AutoTokenizer, "from_pretrained", entered)
    model = cls("org/toy")
    with pytest.raises(formats.FormatRefusedError) as error:
        model.load()
    assert error.value.path == checkpoint and error.value.mode == "toy"


@pytest.mark.parametrize("cls", [TorchEmbeddingModel, TorchRerankerModel])
def test_torch_hub_readers_pin_checked_snapshot_revision(tmp_path, monkeypatch, cls):
    import transformers.utils.hub

    from omlx.engine import transformers_engine

    rev = "a" * 40
    snapshot = tmp_path / "snapshots" / rev
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text(
        json.dumps({"model_type": "xlm-roberta", "architectures": ["XLMRobertaModel"]})
    )
    tok_kwargs = {}
    mps_kwargs = {}

    def fake_tok(name, **kwargs):
        tok_kwargs.update(kwargs)
        return SimpleNamespace()

    def fake_mps(auto_class, name, trust_remote_code, **kwargs):
        mps_kwargs.update(kwargs)
        return SimpleNamespace(
            config=SimpleNamespace(hidden_size=8, num_labels=1), dtype="float32"
        )

    monkeypatch.setattr(
        transformers.utils.hub,
        "cached_file",
        lambda repo, filename, **kw: str(snapshot / filename),
    )
    monkeypatch.setattr(transformers_engine.AutoTokenizer, "from_pretrained", fake_tok)
    monkeypatch.setattr(transformers_engine, "_load_on_mps", fake_mps)
    model = cls("org/stock")
    if cls is TorchRerankerModel:
        monkeypatch.setattr(model, "_validate_architecture", lambda: None)
        monkeypatch.setattr(
            model, "_get_architecture", lambda: "XLMRobertaForSequenceClassification"
        )
    else:
        monkeypatch.setattr(model, "_resolve_pooling_mode", lambda: ("mean", "default"))
        monkeypatch.setattr(transformers_engine, "_dense_modules", lambda p: [])
        monkeypatch.setattr(
            transformers_engine,
            "torch",
            SimpleNamespace(
                nn=SimpleNamespace(
                    Sequential=lambda *a: SimpleNamespace(to=lambda d: None)
                )
            ),
        )
    model.load()
    assert tok_kwargs.get("revision") == rev
    assert mps_kwargs.get("revision") == rev


def test_torch_hub_revision_edge_cases(tmp_path, monkeypatch):
    import transformers.utils.hub

    from omlx.engine import transformers_engine

    # 1. CausalLM reranker branch also forwards pinned revision.
    orig_load_on_mps = transformers_engine._load_on_mps
    rev = "b" * 40
    snapshot = tmp_path / "snapshots" / rev
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    mps_kwargs = {}

    def fake_mps(auto_class, name, trust_remote_code, **kwargs):
        mps_kwargs.update(kwargs)
        return SimpleNamespace(
            config=SimpleNamespace(hidden_size=8, num_labels=2), dtype="float32"
        )

    monkeypatch.setattr(
        transformers.utils.hub,
        "cached_file",
        lambda repo, filename, **kw: str(snapshot / filename),
    )
    monkeypatch.setattr(
        transformers_engine.AutoTokenizer,
        "from_pretrained",
        lambda name, **kw: SimpleNamespace(),
    )
    monkeypatch.setattr(transformers_engine, "_load_on_mps", fake_mps)
    reranker_model = TorchRerankerModel("org/causal-reranker")
    monkeypatch.setattr(reranker_model, "_validate_architecture", lambda: None)
    monkeypatch.setattr(reranker_model, "_get_architecture", lambda: "Qwen3ForCausalLM")
    monkeypatch.setattr(reranker_model, "_init_causal_lm_prompt", lambda tok: None)
    reranker_model.load()
    assert mps_kwargs.get("revision") == rev

    # 2. Non-snapshots parent returns None (not a commit SHA).
    plain = tmp_path / "other" / "dir"
    plain.mkdir(parents=True)
    (plain / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    monkeypatch.setattr(
        transformers.utils.hub,
        "cached_file",
        lambda repo, filename, **kw: str(plain / filename),
    )
    assert (
        transformers_engine._refuse_transformers_format("org/plain", "Transformers")
        is None
    )

    # 3. _load_on_mps forwards revision to auto_class.from_pretrained.
    seen = {}

    class FakeAuto:
        @staticmethod
        def from_pretrained(name, **kwargs):
            seen.update(kwargs)
            return SimpleNamespace(to=lambda dev: SimpleNamespace())

    monkeypatch.setattr(
        transformers_engine,
        "torch",
        SimpleNamespace(mps=SimpleNamespace(synchronize=lambda: None)),
    )
    monkeypatch.setattr(transformers_engine, "record_mps_memory", lambda: None)
    orig_load_on_mps(FakeAuto, "org/model", False, revision=rev)
    assert seen.get("revision") == rev


def test_oq_refuses_verified_ernie5_5_native_reader(tmp_path):
    from omlx import oq

    src = tmp_path / "ernie55"
    src.mkdir()
    (src / "config.json").write_text(json.dumps({"model_type": "ernie5_5_moe"}))
    with (
        testing.verified("ernie5_5_moe"),
        pytest.raises(formats.FormatRefusedError, match="native reader"),
    ):
        oq.quantize_oq_streaming(
            str(src), str(tmp_path / "out"), 4, enhanced=True, quant_format="oqh_affine"
        )
