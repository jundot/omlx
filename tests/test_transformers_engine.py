# SPDX-License-Identifier: Apache-2.0
import asyncio
import base64
import functools
import io
import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi import HTTPException
from PIL import Image
from safetensors.numpy import save_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    PreTrainedTokenizerFast,
    Qwen2VLImageProcessorPil,
    Qwen3Config,
    Qwen3ForCausalLM,
    Qwen3VLProcessor,
    XLMRobertaConfig,
    XLMRobertaForSequenceClassification,
    XLMRobertaModel,
)

from omlx.adapter.output_parser import (
    OutputParserFactory,
    OutputParserFinalizeResult,
    OutputParserTokenResult,
)
from omlx.admin import routes as admin_routes
from omlx.cache import transformers_cache
from omlx.engine import transformers_engine, transformers_llm
from omlx.engine.embedding import EmbeddingEngine
from omlx.engine.reranker import RerankerEngine
from omlx.engine.transformers_llm import TransformersLLMEngine, _sample
from omlx.engine.vlm import _patch_video_processor_bug
from omlx.engine_core import get_mlx_executor
from omlx.engine_pool import EngineEntry, EnginePool
from omlx.exceptions import ModelLoadingError, ModelUnavailableError
from omlx.model_settings import ModelSettings
from omlx.request import SamplingParams
from omlx.scheduler import SchedulerConfig
from omlx.settings import GlobalSettings
from omlx.torch_runtime import latest_transformers, torch_runtime
from tests.test_transformers_cache import TINY_MODELS

needs_torch = pytest.mark.skipif(
    transformers_engine.pytorch_version() is None, reason="needs PyTorch"
)
needs_mps = pytest.mark.skipif(
    transformers_engine.pytorch_version() is None
    or not transformers_engine.torch.backends.mps.is_available(),
    reason="needs PyTorch with MPS",
)

_WORDS = ["<s>", "<pad>", "</s>", "<unk>", "yes", "no", "the", "cat", "sat", "on"]
_WORDS += ["a", "mat", "dog", "ran", "far", "away", "query", "document"]


def _pool(tmp_path: Path) -> EnginePool:
    pool = EnginePool()
    mlx_4bit = {"quantization": {"group_size": 64, "bits": 4}}
    for model_id, kind, config in (
        ("emb", "embedding", {}),
        ("rr", "reranker", {}),
        ("llm", "llm", {}),
        ("llm-4bit", "llm", mlx_4bit),
        ("jamba", "llm", {"model_type": "jamba"}),
        ("stt", "audio_stt", {}),
    ):
        path = tmp_path / model_id
        path.mkdir()
        (path / "config.json").write_text(json.dumps(config))
        (path / "model.safetensors").write_bytes(b"")
        pool._entries[model_id] = EngineEntry(
            model_id=model_id,
            model_path=str(path),
            model_type=kind,
            engine_type="batched" if kind == "llm" else kind,
            estimated_size=1,
        )
    return pool


@pytest.fixture
def global_settings(tmp_path, monkeypatch):
    settings = GlobalSettings(base_path=tmp_path / "omlx")
    settings.integrations.transformers_engine_enabled = True
    monkeypatch.setattr(admin_routes, "_get_global_settings", lambda: settings)
    monkeypatch.setattr("omlx.engine_pool.get_global_settings", lambda: settings)
    return settings


async def _put_engine(pool: EnginePool, model_id: str, engine_id: str) -> str:
    manager = MagicMock()
    manager.get_settings.return_value = ModelSettings()
    with (
        patch.object(admin_routes, "_get_engine_pool", return_value=pool),
        patch.object(admin_routes, "_get_settings_manager", return_value=manager),
        patch.object(admin_routes, "_get_server_state", return_value=MagicMock()),
    ):
        await admin_routes.update_model_settings(
            model_id,
            admin_routes.ModelSettingsRequest(external_engine=engine_id),
            is_admin=True,
        )
    return manager.set_settings.call_args.args[1].external_engine


async def test_settings_pick_transformers_for_hugging_face_checkpoints(
    tmp_path, monkeypatch, global_settings
):
    pool = _pool(tmp_path)
    monkeypatch.setattr(transformers_engine, "torch", SimpleNamespace(__version__="2"))

    for model_id in ("emb", "rr", "llm"):
        assert await _put_engine(pool, model_id, "transformers") == "transformers"
    with pytest.raises(HTTPException, match="quantized for MLX"):
        await _put_engine(pool, "llm-4bit", "transformers")
    with pytest.raises(HTTPException, match="jamba: Mamba1 layers"):
        await _put_engine(pool, "jamba", "transformers")
    (tmp_path / "llm" / "model.safetensors").unlink()
    with pytest.raises(HTTPException, match="needs safetensors or PyTorch weight"):
        await _put_engine(pool, "llm", "transformers")
    with pytest.raises(HTTPException, match="embedding and reranker models only"):
        await _put_engine(pool, "stt", "transformers")

    monkeypatch.setattr(transformers_engine, "torch", None)
    with pytest.raises(HTTPException, match="needs the PyTorch runtime"):
        await _put_engine(pool, "emb", "transformers")


@pytest.mark.parametrize(
    "config",
    [
        {
            "omlx_oqh": {
                "version": 1,
                "tensors": {
                    "language_model.layers.0.ffn.experts.w1": {
                        "bits": 3,
                        "block": 256,
                    }
                },
            }
        },
        {"quantization": {"group_size": 64, "bits": 4}},
        {"quantization_config": {"group_size": 64, "bits": 4}},
    ],
    ids=["omlx_oqh", "quantization", "quantization_config"],
)
def test_mlx_quantized_checkpoints_are_refused(tmp_path, config):
    path = tmp_path / "model"
    path.mkdir()
    (path / "config.json").write_text(json.dumps(config))
    (path / "model.safetensors").write_bytes(b"")
    assert transformers_engine.transformers_engine_problem(
        "batched", True, str(path)
    ) == (
        "The Transformers engine loads Hugging Face weights, and this "
        "checkpoint is quantized for MLX"
    )


@pytest.mark.parametrize(
    "enabled, torch, reason",
    [(True, None, "needs the PyTorch runtime"), (False, "2", "is turned off")],
)
async def test_load_without_the_engine_fails_instead_of_falling_back_to_mlx(
    tmp_path, monkeypatch, global_settings, enabled, torch, reason
):
    pool = _pool(tmp_path)
    pool._settings_manager = MagicMock()
    pool._settings_manager.get_settings.return_value = ModelSettings(
        external_engine="transformers"
    )
    global_settings.integrations.transformers_engine_enabled = enabled
    monkeypatch.setattr(
        transformers_engine, "torch", torch and SimpleNamespace(__version__=torch)
    )

    with pytest.raises(ModelLoadingError, match=reason):
        await pool.get_engine("emb")


async def test_load_failure_with_latest_transformers_names_the_version(
    tmp_path, monkeypatch, global_settings
):
    pool = _pool(tmp_path)
    pool._settings_manager = MagicMock()
    pool._settings_manager.get_settings.return_value = ModelSettings(
        external_engine="transformers"
    )
    monkeypatch.setattr(transformers_engine, "torch", SimpleNamespace(__version__="2"))
    latest = latest_transformers(global_settings.base_path)
    monkeypatch.setattr(latest, "active_version", "5.24.1")

    async def start(self):
        raise AttributeError("no attribute 'cumulative_length_linear'")

    monkeypatch.setattr(EmbeddingEngine, "start", start)

    with pytest.raises(ModelUnavailableError) as error:
        await pool.get_engine("emb")
    assert (
        "no attribute 'cumulative_length_linear'. The server runs the downloaded "
        "transformers 5.24.1; turning off Use latest transformers"
    ) in str(error.value)


async def test_engine_switch_turns_on_only_with_a_pytorch_runtime(
    monkeypatch, global_settings
):
    global_settings.integrations.transformers_engine_enabled = False
    monkeypatch.setattr(transformers_engine, "torch", None)
    switch = admin_routes.GlobalSettingsRequest(transformers_engine_enabled=True)

    with pytest.raises(HTTPException, match="Download the PyTorch runtime"):
        await admin_routes.update_global_settings(request=switch, is_admin=True)

    runtime = torch_runtime(global_settings.base_path)
    runtime.path.mkdir(parents=True)
    (runtime.path / "installed.json").write_text('{"size_bytes": 1}')
    await admin_routes.update_global_settings(request=switch, is_admin=True)
    status = admin_routes._transformers_status(global_settings)
    assert (status["runtime"]["state"], status["restart_required"]) == (
        "installed",
        True,
    )

    await admin_routes.remove_transformers_runtime(is_admin=True)
    assert not GlobalSettings.load(
        base_path=global_settings.base_path
    ).integrations.transformers_engine_enabled


def _write_tokenizer(path: Path, **kwargs: str) -> None:
    backend = Tokenizer(
        models.WordLevel({w: i for i, w in enumerate(_WORDS)}, unk_token="<unk>")
    )
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="<s>",
        pad_token="<pad>",
        eos_token="</s>",
        unk_token="<unk>",
        model_max_length=64,
        **kwargs,
    ).save_pretrained(path)


def _xlm_roberta(path: Path, model_class: type, **config: int) -> Path:
    model_class(
        XLMRobertaConfig(
            vocab_size=len(_WORDS),
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=64,
            max_position_embeddings=66,
            pad_token_id=1,
            **config,
        )
    ).save_pretrained(path)
    _write_tokenizer(path)
    return path


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))


def _mean_pooled_xlm_roberta(path: Path) -> Path:
    _xlm_roberta(path, XLMRobertaModel)
    (path / "1_Pooling").mkdir()
    (path / "1_Pooling" / "config.json").write_text(
        json.dumps({"pooling_mode_mean_tokens": True})
    )
    return path


def _gemma_with_dense_modules(path: Path) -> Path:
    torch = transformers_engine.torch
    torch.manual_seed(0)
    config = AutoConfig.for_model(
        "gemma3_text",
        vocab_size=len(_WORDS),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        max_position_embeddings=64,
        use_bidirectional_attention=True,
    )
    AutoModel.from_config(config).save_pretrained(path)
    _write_tokenizer(path)
    modules = ["Transformer", "Pooling", "Dense", "Dense", "Normalize"]
    (path / "modules.json").write_text(
        json.dumps(
            [
                {
                    "path": f"{i}_{kind}" if i else "",
                    "type": f"sentence_transformers.models.{kind}",
                }
                for i, kind in enumerate(modules)
            ]
        )
    )
    for name, (n_in, n_out) in (("2_Dense", (32, 128)), ("3_Dense", (128, 32))):
        (path / name).mkdir()
        (path / name / "config.json").write_text(
            json.dumps(
                {
                    "in_features": n_in,
                    "out_features": n_out,
                    "bias": False,
                    "activation_function": "torch.nn.modules.linear.Identity",
                }
            )
        )
        save_file(
            {"linear.weight": torch.randn(n_out, n_in).numpy() / math.sqrt(n_in)},
            str(path / name / "model.safetensors"),
        )
    return path


@needs_mps
@pytest.mark.parametrize(
    "checkpoint", [_mean_pooled_xlm_roberta, _gemma_with_dense_modules]
)
async def test_embeddings_match_the_mlx_engine(tmp_path, checkpoint):
    path = checkpoint(tmp_path / "tiny-embed")
    texts = ["the cat sat on a mat", "dog", "a dog ran far away " * 20]

    outputs = []
    for transformers in (False, True):
        engine = EmbeddingEngine(str(path), batch_size=2, transformers=transformers)
        await engine.start()
        outputs.append(await engine.embed(texts))
        await engine.stop()

    mlx, hf = outputs
    assert (hf.dimensions, hf.total_tokens) == (mlx.dimensions, mlx.total_tokens)
    for a, b in zip(mlx.embeddings, hf.embeddings):
        assert _cosine(a, b) > 0.9999


def _tiny_qwen3(path: Path) -> Path:
    Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=len(_WORDS),
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=256,
            tie_word_embeddings=False,
        )
    ).save_pretrained(path)
    _write_tokenizer(
        path,
        chat_template=(
            "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n"
            "{% endfor %}{% if add_generation_prompt %}assistant:{% endif %}"
        ),
    )
    return path


@needs_mps
async def test_rerank_matches_the_mlx_engine(tmp_path):
    classifier = _xlm_roberta(
        tmp_path / "tiny-classifier",
        XLMRobertaForSequenceClassification,
        num_labels=1,
    )
    causal = _tiny_qwen3(tmp_path / "tiny-reranker")
    documents = ["the cat sat on a mat", "a dog ran far away", "dog", "the mat"]

    for path in (classifier, causal):
        outputs = []
        for transformers in (False, True):
            engine = RerankerEngine(str(path), transformers=transformers)
            await engine.start()
            outputs.append(await engine.rerank("query cat", documents))
            await engine.stop()

        mlx, hf = outputs
        assert hf.scores == pytest.approx(mlx.scores, abs=1e-4)


def _tiny_causal_lm(path: Path, model_type: str, **overrides: object) -> Path:
    torch = transformers_engine.torch
    torch.manual_seed(0)
    config = AutoConfig.for_model(
        model_type,
        initializer_range=1.0,
        **{**TINY_MODELS[model_type], "vocab_size": len(_WORDS), **overrides},
    )
    AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16).save_pretrained(path)
    _write_tokenizer(path)
    return path


@needs_mps
async def test_llm_restores_its_prefix_cache_with_identical_output(tmp_path):
    torch = transformers_engine.torch
    path = _tiny_causal_lm(tmp_path / "tiny-gdn", "qwen3_5_text")
    prompt = torch.randint(len(_WORDS), (2100,)).tolist()
    scheduler_config = SchedulerConfig(
        paged_ssd_cache_dir=str(tmp_path / "cache"), gdn_ssd_split_enabled=True
    )

    runs = []
    for _ in range(2):
        engine = TransformersLLMEngine(str(path), scheduler_config=scheduler_config)
        await engine.start()
        for _ in range(2):
            output = await engine._engine.generate(
                prompt=prompt,
                sampling_params=SamplingParams(max_tokens=8, temperature=0.0),
            )
            runs.append((output.cached_tokens, output.output_token_ids))
        bypass = await engine._engine.generate(
            prompt=prompt,
            sampling_params=SamplingParams(max_tokens=1, temperature=0.0),
            bypass_prefix_cache=True,
        )
        await engine.stop()
        assert bypass.cached_tokens == 0

    assert [cached for cached, _ in runs] == [0, 2099, 2099, 2099]
    assert [tokens for _, tokens in runs] == [runs[0][1]] * 4


@needs_mps
@pytest.mark.parametrize(
    "model_type, overrides",
    [
        ("glm_moe_dsa", {}),
        ("minimax_m3_vl_text", {}),
        (
            "qwen4_exp_text",
            {"layer_types": ["indexed_attention"] * 4, "ple_layer_ids": []},
        ),
    ],
)
async def test_sliceable_caches_resume_an_exact_block_hit(
    tmp_path, model_type, overrides
):
    path = _tiny_causal_lm(tmp_path / "tiny", model_type, **overrides)
    prompt = transformers_engine.torch.randint(len(_WORDS), (600,)).tolist()
    params = SamplingParams(max_tokens=8, temperature=0.0, ignore_eos=True)
    cache = SchedulerConfig(
        paged_ssd_cache_dir=str(tmp_path / "cache"), prefill_step_size=511
    )

    outputs = []
    for scheduler_config, prompts in (
        (cache, (prompt, prompt[:512])),
        (None, (prompt[:512],)),
    ):
        engine = TransformersLLMEngine(str(path), scheduler_config=scheduler_config)
        await engine.start()
        for tokens in prompts:
            outputs.append(
                await engine._engine.generate(prompt=tokens, sampling_params=params)
            )
        await engine.stop()

    first, hit, cold = outputs
    assert (first.cached_tokens, hit.cached_tokens) == (0, 511)
    assert hit.output_token_ids == cold.output_token_ids


@needs_mps
@pytest.mark.parametrize(
    "checkpoint",
    [_tiny_qwen3, functools.partial(_tiny_causal_lm, model_type="qwen3_5_text")],
    ids=["store", "snapshot"],
)
async def test_a_failed_request_or_cache_store_leaves_other_requests_running(
    tmp_path, monkeypatch, checkpoint
):
    path = checkpoint(tmp_path / "tiny")
    engine = TransformersLLMEngine(
        str(path),
        scheduler_config=SchedulerConfig(paged_ssd_cache_dir=str(tmp_path / "cache")),
    )
    await engine.start()
    runner = engine._engine.engine.runner
    forward = runner._forward

    def forward_failing_bad(seq, ids):
        if seq.request.request_id == "bad":
            raise RuntimeError("forward failed")
        return forward(seq, ids)

    def export_failing(*args, **kwargs):
        raise ValueError("export failed")

    monkeypatch.setattr(runner, "_forward", forward_failing_bad)
    monkeypatch.setattr(transformers_llm, "export_cache_states", export_failing)
    params = SamplingParams(max_tokens=8, temperature=0.0, ignore_eos=True, stop=[""])
    outputs = await asyncio.gather(
        *(
            engine._engine.generate(
                prompt=[4, 5, 6, 7], sampling_params=params, request_id=request_id
            )
            for request_id in ("a", "bad", "b")
        ),
        return_exceptions=True,
    )
    await engine.stop()

    a, bad, b = outputs
    assert isinstance(bad, Exception) and "forward failed" in str(bad)
    assert [(o.finish_reason, len(o.output_token_ids)) for o in (a, b)] == [
        ("length", 8),
        ("length", 8),
    ]


@needs_mps
async def test_llm_without_prefix_cache_skips_the_cache_layout_check(
    tmp_path, monkeypatch
):
    path = _tiny_qwen3(tmp_path / "tiny")
    monkeypatch.delitem(transformers_cache._LAYER_PARTS, "DynamicLayer")

    engine = TransformersLLMEngine(str(path))
    await engine.start()
    output = await engine._engine.generate(
        prompt=[4, 5, 6],
        sampling_params=SamplingParams(max_tokens=4, temperature=0.0, ignore_eos=True),
    )
    await engine.stop()

    assert len(output.output_token_ids) == 4


@needs_mps
async def test_llm_cut_tool_call_keeps_length_finish(tmp_path):
    engine = TransformersLLMEngine(str(_tiny_qwen3(tmp_path / "tiny")))
    await engine.start()
    session = SimpleNamespace(
        process_token=lambda token: OutputParserTokenResult(),
        finalize=lambda: OutputParserFinalizeResult(
            tool_calls=[{"name": "write", "arguments": "{}"}],
            finish_reason="tool_calls",
        ),
    )
    engine._engine.engine.runner._parser = OutputParserFactory(
        kind="test", create_session=lambda tokenizer: session
    )
    output = await engine._engine.generate(
        prompt=[4, 5, 6],
        sampling_params=SamplingParams(max_tokens=2, temperature=0.0, ignore_eos=True),
    )
    await engine.stop()

    assert output.finish_reason == "length"


@needs_mps
async def test_engine_pool_sees_transformers_requests_and_skips_specprefill(
    tmp_path,
):
    path = _tiny_qwen3(tmp_path / "tiny")
    engine = TransformersLLMEngine(str(path))
    await engine.start()
    entry = EngineEntry(
        model_id="llm",
        model_path=str(path),
        model_type="llm",
        engine_type="batched",
        estimated_size=1,
    )
    entry.engine = engine
    pool = EnginePool()
    core = engine._engine.engine
    request_id = await core.add_request(
        [4, 5, 6], SamplingParams(max_tokens=64, ignore_eos=True)
    )
    busy = pool._entry_has_scheduler_work(entry)
    await core.abort_request(request_id)
    draft = pool._wanted_specprefill_draft(
        entry, ModelSettings(specprefill_enabled=True, specprefill_draft_model="d")
    )
    same_view = engine.scheduler is engine.scheduler
    await engine.stop()

    assert busy and draft is None and same_view


@needs_mps
async def test_admin_cache_stats_and_ssd_clear_reach_the_transformers_cache(
    tmp_path, monkeypatch, global_settings
):
    path = _tiny_qwen3(tmp_path / "tiny")
    cache_dir = global_settings.cache.get_ssd_cache_dir(global_settings.base_path)
    engine = TransformersLLMEngine(
        str(path),
        scheduler_config=SchedulerConfig(paged_ssd_cache_dir=str(cache_dir)),
    )
    await engine.start()
    await engine._engine.generate(
        prompt=transformers_engine.torch.randint(len(_WORDS), (600,)).tolist(),
        sampling_params=SamplingParams(max_tokens=4, temperature=0.0),
    )
    get_mlx_executor().submit(lambda: None).result()
    engine.scheduler.paged_ssd_cache_manager.wait_for_pending_writes(10)
    pool = SimpleNamespace(
        _entries={"llm": SimpleNamespace(engine=engine)},
        get_status=lambda: {"models": [{"id": "llm", "loaded": True}]},
    )
    monkeypatch.setattr(admin_routes, "_get_engine_pool", lambda: pool)
    monkeypatch.setattr(
        admin_routes, "_clear_cold_remote_cluster_cache_roots", lambda _: (0, 0)
    )

    def rows():
        payload = admin_routes._build_runtime_cache_observability(global_settings)
        return [
            (m["id"], m["num_files"], m["indexed_blocks"]) for m in payload["models"]
        ]

    before = rows()
    await admin_routes.clear_ssd_cache(is_admin=True)
    after = rows()
    await engine.stop()

    assert before == [("llm", 2, 2)]
    assert [row[:2] for row in after] == [("llm", 0)]


@needs_mps
async def test_vlm_keys_cache_blocks_by_image_and_matches_transformers(tmp_path):
    torch = transformers_engine.torch
    torch.manual_seed(0)
    _patch_video_processor_bug()
    vision_tokens = ["<|vision_start|>", "<|image_pad|>", "<|vision_end|>", "<|v|>"]
    text_config = {
        "vocab_size": len(_WORDS) + len(vision_tokens),
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 4,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 16,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 2,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
        "full_attention_interval": 2,
        "initializer_range": 1.0,
    }
    config = AutoConfig.for_model(
        "qwen3_5",
        text_config=text_config,
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 2,
            "out_hidden_size": 32,
        },
        vision_start_token_id=len(_WORDS),
        image_token_id=len(_WORDS) + 1,
        vision_end_token_id=len(_WORDS) + 2,
        video_token_id=len(_WORDS) + 3,
    )
    path = tmp_path / "tiny-vlm"
    model = AutoModelForImageTextToText.from_config(config, dtype=torch.float32)
    model.save_pretrained(path)
    template = (
        "{% for m in messages %}{% for p in m.content %}{% if p.type == 'image' %}"
        "<|vision_start|><|image_pad|><|vision_end|>{% else %}{{ p.text }}{% endif %}"
        "{% endfor %}{% endfor %}"
    )
    _write_tokenizer(path, extra_special_tokens=vision_tokens, chat_template=template)
    processor = Qwen3VLProcessor(
        image_processor=Qwen2VLImageProcessorPil(
            patch_size=16, size={"shortest_edge": 4096, "longest_edge": 16384}
        ),
        tokenizer=AutoTokenizer.from_pretrained(path),
        chat_template=template,
    )
    processor.save_pretrained(path)
    engine = TransformersLLMEngine(
        str(path),
        scheduler_config=SchedulerConfig(
            paged_ssd_cache_dir=str(tmp_path / "cache"), gdn_ssd_split_enabled=True
        ),
    )
    await engine.start()
    block = engine._engine.engine.runner.prefix_cache.block_size

    async def generate(seed: int):
        pixels = np.random.default_rng(seed).integers(0, 256, (128, 128, 3))
        image = io.BytesIO()
        Image.fromarray(pixels.astype(np.uint8)).save(image, format="PNG")
        url = "data:image/png;base64," + base64.b64encode(image.getvalue()).decode()
        content = [
            {"type": "text", "text": "a" * (block - 9)},
            {"type": "image_url", "image_url": {"url": url}},
            {"type": "text", "text": "aaa"},
        ]
        text, prompt = engine._image_prompt([{"role": "user", "content": content}], {})
        output = await engine._engine.generate(
            prompt=prompt,
            sampling_params=SamplingParams(
                max_tokens=8, temperature=0.0, ignore_eos=True
            ),
        )
        return text, prompt, output

    text, red, cold = await generate(0)
    _, _, hot = await generate(0)
    _, _, blue = await generate(1)
    await engine.stop()
    inputs = processor(text=[text], images=[red.images[0]], return_tensors="pt")
    expected = model.to("mps").generate(
        **inputs.to("mps"), max_new_tokens=8, min_new_tokens=8, do_sample=False
    )

    assert red.image_spans[0][0] < block < red.image_spans[0][1]
    assert [cold.cached_tokens, hot.cached_tokens, blue.cached_tokens] == [
        0,
        len(red) - 1,
        0,
    ]
    assert cold.output_token_ids == expected[0, len(red) :].tolist()
    assert hot.output_token_ids == cold.output_token_ids


@needs_torch
@pytest.mark.parametrize(
    "params, history, output, drawn",
    [
        (SamplingParams(temperature=1.0, top_p=0.7), [], [], {0, 1}),
        (SamplingParams(temperature=1.0, top_p=1.0, top_k=1), [], [], {0}),
        (SamplingParams(temperature=1.0, top_p=1.0, min_p=0.4), [], [], {0, 1}),
        (SamplingParams(temperature=0.0, repetition_penalty=3.0), [0], [], {1}),
        (SamplingParams(temperature=0.0, presence_penalty=2.0), [0], [], {0}),
        (SamplingParams(temperature=0.0, presence_penalty=2.0), [], [0] + [2] * 20, {1}),
    ],
)
def test_sampling_filters_follow_the_mlx_sampler(params, history, output, drawn):
    torch = transformers_engine.torch
    logits = torch.tensor([0.6, 0.3, 0.1]).log()
    generator = torch.Generator().manual_seed(0)

    assert {
        _sample(logits, params, history, output, generator) for _ in range(200)
    } == drawn
