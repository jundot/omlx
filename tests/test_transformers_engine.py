# SPDX-License-Identifier: Apache-2.0
import base64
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
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    AutoConfig,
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

from omlx.admin import routes as admin_routes
from omlx.engine import transformers_engine
from omlx.engine.embedding import EmbeddingEngine
from omlx.engine.reranker import RerankerEngine
from omlx.engine.transformers_llm import TransformersLLMEngine, _sample
from omlx.engine.vlm import _patch_video_processor_bug
from omlx.engine_pool import EngineEntry, EnginePool
from omlx.exceptions import ModelLoadingError
from omlx.model_settings import ModelSettings
from omlx.request import SamplingParams
from omlx.scheduler import SchedulerConfig
from omlx.settings import GlobalSettings
from omlx.torch_runtime import torch_runtime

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


@needs_mps
async def test_embeddings_match_the_mlx_engine(tmp_path):
    path = _xlm_roberta(tmp_path / "tiny-embed", XLMRobertaModel)
    (path / "1_Pooling").mkdir()
    (path / "1_Pooling" / "config.json").write_text(
        json.dumps({"pooling_mode_mean_tokens": True})
    )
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


@needs_mps
async def test_rerank_matches_the_mlx_engine(tmp_path):
    classifier = _xlm_roberta(
        tmp_path / "tiny-classifier",
        XLMRobertaForSequenceClassification,
        num_labels=1,
    )
    causal = tmp_path / "tiny-reranker"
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
    ).save_pretrained(causal)
    _write_tokenizer(
        causal,
        chat_template=(
            "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n"
            "{% endfor %}{% if add_generation_prompt %}assistant:{% endif %}"
        ),
    )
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


@needs_mps
async def test_llm_restores_its_prefix_cache_with_identical_output(tmp_path):
    torch = transformers_engine.torch
    torch.manual_seed(0)
    config = AutoConfig.for_model(
        "qwen3_5_text",
        vocab_size=len(_WORDS),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        full_attention_interval=2,
        initializer_range=1.0,
    )
    path = tmp_path / "tiny-gdn"
    AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16).save_pretrained(path)
    _write_tokenizer(path)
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
        await engine.stop()

    assert [cached for cached, _ in runs] == [0, 2099, 2099, 2099]
    assert [tokens for _, tokens in runs] == [runs[0][1]] * 4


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
    "params, history, drawn",
    [
        (SamplingParams(temperature=1.0, top_p=0.7), [], {0, 1}),
        (SamplingParams(temperature=1.0, top_p=1.0, top_k=1), [], {0}),
        (SamplingParams(temperature=1.0, top_p=1.0, min_p=0.4), [], {0, 1}),
        (SamplingParams(temperature=0.0, repetition_penalty=3.0), [0], {1}),
    ],
)
def test_sampling_filters_follow_the_mlx_sampler(params, history, drawn):
    torch = transformers_engine.torch
    logits = torch.tensor([0.6, 0.3, 0.1]).log()
    generator = torch.Generator().manual_seed(0)

    assert {_sample(logits, params, history, generator) for _ in range(200)} == drawn
