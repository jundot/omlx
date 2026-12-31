# SPDX-License-Identifier: Apache-2.0
"""Tests for ``VLMBatchedEngine._encode_missing_vision_features``."""

import importlib
from types import SimpleNamespace

import mlx.core as mx
import pytest
from PIL import Image
from test_mlx_vlm_muse_glimmer_compat import _tiny_config as _tiny_glimmer_config
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast

from omlx.cache.vision_feature_cache import VisionFeatureSSDCache
from omlx.engine.vlm import VLMBatchedEngine
from omlx.patches.mlx_vlm_muse_glimmer_compat import (
    apply_mlx_vlm_muse_glimmer_compat_patch,
)
from omlx.utils.image import image_hash_prefixes

_MODEL = "fake-model"
# t*h*w per image: 4, 4, 8 rows -> 1, 1, 2 merged tokens.
_GRIDS = [[1, 2, 2], [1, 2, 2], [1, 2, 4]]


class _FakeTower:
    spatial_merge_size = 2

    def __init__(self):
        self.calls = []
        self.patch_embed = SimpleNamespace(
            proj=SimpleNamespace(weight=mx.zeros((1,), dtype=mx.bfloat16))
        )

    def __call__(self, pv, grid_thw):
        # Tag every output row with the first input row value so tests can
        # tell which images reached the tower.
        self.calls.append((int(pv.shape[0]), grid_thw.tolist()))
        rows = int(pv.shape[0])
        return mx.full((rows // 4, 8), float(pv[0, 0].item())), []


def _make_engine(tower, cache=None):
    eng = VLMBatchedEngine.__new__(VLMBatchedEngine)
    eng._vlm_model = SimpleNamespace(
        vision_tower=tower, config=SimpleNamespace(model_type="qwen4_exp")
    )
    eng._model_name = _MODEL
    eng._vision_cache = cache
    return eng


@pytest.fixture
def cache():
    c = VisionFeatureSSDCache(cache_dir=None, max_memory_entries=10)
    yield c
    c.close()


def _pixel_values_3imgs():
    parts = [
        mx.zeros((4, 1536)),
        mx.ones((4, 1536)),
        mx.full((8, 1536), 2.0),
    ]
    return mx.concatenate(parts, axis=0)


def test_partial_miss_encodes_only_missing_image(cache):
    cache.put("h0", _MODEL, mx.zeros((1, 8)))
    cache.put("h2", _MODEL, mx.full((2, 8), 2.0))

    tower = _FakeTower()
    eng = _make_engine(tower, cache)
    pv = _pixel_values_3imgs()
    grid = mx.array(_GRIDS)
    cached = [cache.get("h0", _MODEL), None, cache.get("h2", _MODEL)]

    out = eng._encode_missing_vision_features(
        pv,
        {"image_grid_thw": grid},
        cached,
        ["h0", "h1", "h2"],
        image_token_count=4,
    )

    assert out is not None
    assert out.shape == (4, 8)
    # Only image 1's 4 patch rows reached the tower.
    assert tower.calls == [(4, [[1, 2, 2]])]
    # Combined features are in prompt order: img0(1 row)=0, img1(1 row)=1,
    # img2(2 rows)=2.
    vals = out[:, 0].tolist()
    assert vals == [0.0, 1.0, 2.0, 2.0]
    # The newly encoded image landed in the cache.
    assert cache.get("h1", _MODEL) is not None


def test_all_missing_returns_none_to_force_full_encode(cache):
    tower = _FakeTower()
    eng = _make_engine(tower)
    pv = _pixel_values_3imgs()
    grid = mx.array(_GRIDS)

    out = eng._encode_missing_vision_features(
        pv,
        {"image_grid_thw": grid},
        [None, None, None],
        ["h0", "h1", "h2"],
        image_token_count=4,
    )
    assert out is None
    assert tower.calls == []


def test_non_qwen_model_returns_none(cache):
    tower = _FakeTower()
    eng = _make_engine(tower)
    eng._vlm_model.config.model_type = "gemma3"
    pv = _pixel_values_3imgs()
    grid = mx.array(_GRIDS)

    out = eng._encode_missing_vision_features(
        pv,
        {"image_grid_thw": grid},
        [mx.zeros((1, 8)), None, mx.zeros((2, 8))],
        ["h0", "h1", "h2"],
        image_token_count=4,
    )
    assert out is None
    assert tower.calls == []


def test_cached_shape_disagreeing_with_grid_falls_back(cache):
    tower = _FakeTower()
    eng = _make_engine(tower)
    pv = _pixel_values_3imgs()
    grid = mx.array(_GRIDS)
    # Image 0 cached with the wrong token count for its grid.
    cached = [mx.zeros((3, 8)), None, mx.zeros((2, 8))]

    out = eng._encode_missing_vision_features(
        pv,
        {"image_grid_thw": grid},
        cached,
        ["h0", "h1", "h2"],
        image_token_count=4,
    )
    assert out is None
    assert tower.calls == []


def test_token_count_mismatch_rejects_combination(cache):
    tower = _FakeTower()
    eng = _make_engine(tower)
    pv = _pixel_values_3imgs()
    grid = mx.array(_GRIDS)
    cached = [mx.zeros((1, 8)), None, mx.zeros((2, 8))]

    out = eng._encode_missing_vision_features(
        pv,
        {"image_grid_thw": grid},
        cached,
        ["h0", "h1", "h2"],
        image_token_count=99,  # disagrees with 4 feature tokens
    )
    assert out is None


_CHAT_TEMPLATE = (
    "{% for m in messages %}<|start|> {{ m.role }} "
    "{% if m.content is string %}{{ m.content }} {% else %}"
    "{% for p in m.content %}"
    "{{ '<|patch|>' if p.type == 'image' else p.text }} "
    "{% endfor %}{% endif %}{% endfor %}"
)


def _tiny_muse_engine():
    apply_mlx_vlm_muse_glimmer_compat_patch()
    muse = importlib.import_module("mlx_vlm.models.muse_glimmer")
    config = _tiny_glimmer_config()
    words = ["<pad>", "<unk>", "<|start|>", "user", "assistant", "text"]
    media = ["<|video|>", "<|patch|>", "<|image_start|>", "<|image_end|>"]
    backend = Tokenizer(
        WordLevel({w: i for i, w in enumerate(words + media)}, unk_token="<unk>")
    )
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        unk_token="<unk>",
        additional_special_tokens=media,
    )
    engine = VLMBatchedEngine(model_name=_MODEL)
    engine._processor = muse.MuseGlimmerProcessor(
        image_processor=muse.MuseGlimmerImageProcessor(patch_size=2),
        tokenizer=tokenizer,
        chat_template=_CHAT_TEMPLATE,
        config=config,
    )
    engine._vlm_model = muse.Model(config)
    mx.eval(engine._vlm_model.parameters())
    return engine


def test_muse_glimmer_later_turn_encodes_only_the_new_image(cache, monkeypatch):
    engine = _tiny_muse_engine()
    images = [
        Image.new("RGB", (8, 4), (200, 30, 40)),
        Image.new("RGB", (4, 8), (20, 130, 60)),
        Image.new("RGB", (8, 8), (90, 50, 220)),
    ]
    messages = []
    for _ in images:
        content = [{"type": "image"}, {"type": "text", "text": "text"}]
        messages += [
            {"role": "user", "content": content},
            {"role": "assistant", "content": "text"},
        ]
    uncached = engine._prepare_vision_inputs(messages[:5], images)

    engine._vision_cache = cache
    engine._prepare_vision_inputs(messages[:3], images[:2])
    encoded, processed = [], []
    encode_image = engine._vlm_model.encode_image
    process_one = engine._processor.image_processor._process_one

    def spy_encode(pixel_values, image_grid_thw=None):
        encoded.append(image_grid_thw.tolist())
        return encode_image(pixel_values, image_grid_thw=image_grid_thw)

    def spy_process(image):
        processed.append(image.size)
        return process_one(image)

    monkeypatch.setattr(engine._vlm_model, "encode_image", spy_encode)
    monkeypatch.setattr(engine._processor.image_processor, "_process_one", spy_process)
    token_ids, embeds, _, _, _, key_ranges = engine._prepare_vision_inputs(
        messages[:5], images
    )

    assert encoded == [[[1, 4, 4]]]
    assert processed == [(8, 4), (4, 8), (8, 8)]
    assert mx.allclose(embeds, uncached[1], atol=1e-3).item()
    first_patches = [i + 1 for i, token in enumerate(token_ids) if token == 8]
    assert key_ranges == [
        (start, f"{key}:glimmer-position-ij-1")
        for start, key in zip(first_patches, image_hash_prefixes(images))
    ]
