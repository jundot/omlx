# SPDX-License-Identifier: Apache-2.0
"""Tests for ``VLMBatchedEngine._try_build_cached_vision_inputs``."""

from types import SimpleNamespace

import mlx.core as mx
import pytest
from PIL import Image
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from omlx.cache.vision_feature_cache import VisionFeatureSSDCache
from omlx.engine.vlm import VLMBatchedEngine
from omlx.patches.ernie5_5.processing import TokenizedPrompt
from omlx.utils.image import compute_per_image_hashes

_MODEL = "fake-model"

# Token ids for the fake tokenizer (qwen-style marker triple).
VS_ID = 1
VE_ID = 2
IT_ID = 3
VS_TOK = "<vs>"
VE_TOK = "<ve>"
IT_TOK = "<it>"
MARKER = VS_TOK + IT_TOK + VE_TOK
MERGE = 2


class _FakeTokenizer:
    """Deterministic plain-text tokenizer; marker tokens are fixed ids."""

    def convert_ids_to_tokens(self, token_id):
        return {VS_ID: VS_TOK, VE_ID: VE_TOK, IT_ID: IT_TOK}.get(
            token_id, f"<id{token_id}>"
        )

    def __call__(self, text, add_special_tokens=False):
        # The fast path tokenizes only marker-free text chunks.
        assert VS_TOK not in text and IT_TOK not in text and VE_TOK not in text
        return {"input_ids": [100 + ord(c) for c in text]}


class _FakeTower:
    spatial_merge_size = MERGE

    def __init__(self):
        self.calls = []
        self.patch_embed = SimpleNamespace(
            proj=SimpleNamespace(weight=mx.zeros((1,), dtype=mx.bfloat16))
        )

    def __call__(self, pixel_values, grid_thw):
        self.calls.append((int(pixel_values.shape[0]), grid_thw.tolist()))
        rows = int(pixel_values.shape[0])
        return mx.full((rows // (MERGE * MERGE), 8), 5.0), []


def _make_engine(tower, cache):
    eng = VLMBatchedEngine.__new__(VLMBatchedEngine)
    eng._vlm_model = SimpleNamespace(
        vision_tower=tower,
        config=SimpleNamespace(
            model_type="qwen4_exp",
            vision_start_token_id=VS_ID,
            vision_end_token_id=VE_ID,
            image_token_id=IT_ID,
        ),
    )
    eng._model_name = _MODEL
    eng._vision_cache = cache
    eng._vision_cache_enabled = True
    eng._processor = SimpleNamespace(
        tokenizer=_FakeTokenizer(),
        image_processor=SimpleNamespace(merge_size=MERGE),
    )
    return eng


def _images():
    return [
        Image.new("RGB", (8, 8), (10, 20, 30)),
        Image.new("RGB", (8, 8), (40, 50, 60)),
    ]


@pytest.fixture
def cache():
    c = VisionFeatureSSDCache(cache_dir=None, max_memory_entries=10)
    yield c
    c.close()


# ── cache-layer grid plumbing ─────────────────────────────────────────


def test_grid_survives_ssd_roundtrip(tmp_path):
    cache = VisionFeatureSSDCache(
        cache_dir=tmp_path / "vc", max_memory_entries=10, max_size_bytes=10**7
    )
    cache.put("h0", _MODEL, mx.full((4, 8), 3.0), grid=[1, 4, 4])
    cache.close()

    reopened = VisionFeatureSSDCache(
        cache_dir=tmp_path / "vc", max_memory_entries=10, max_size_bytes=10**7
    )
    try:
        assert reopened.get_grid("h0", _MODEL) == [1, 4, 4]
        feat = reopened.get("h0", _MODEL)
        assert feat is not None and feat.shape == (4, 8)
        # Memory promotion carries the grid too.
        assert reopened.get_grid("h0", _MODEL) == [1, 4, 4]
    finally:
        reopened.close()


# ── fast path: token rebuild with all images cached ───────────────────


def test_all_hit_skips_image_processor(cache, monkeypatch):
    imgs = _images()
    hashes = compute_per_image_hashes(imgs)
    # img0 grid [1,4,4] -> 4 merged tokens; img1 [1,2,2] -> 1.
    cache.put(hashes[0], _MODEL, mx.full((4, 8), 7.0), grid=[1, 4, 4])
    cache.put(hashes[1], _MODEL, mx.full((1, 8), 9.0), grid=[1, 2, 2])

    def _no_processor(*a, **k):
        raise AssertionError("image processor must not run when all cached")

    monkeypatch.setattr("mlx_vlm.utils.prepare_inputs", _no_processor)
    eng = _make_engine(_FakeTower(), cache)

    out = eng._try_build_cached_vision_inputs(f"A{MARKER}B{MARKER}C", imgs)
    assert out is not None

    ids = out["input_ids"][0].tolist()
    assert ids == [
        100 + ord("A"),
        VS_ID, IT_ID, IT_ID, IT_ID, IT_ID, VE_ID,
        100 + ord("B"),
        VS_ID, IT_ID, VE_ID,
        100 + ord("C"),
    ]
    assert out["image_grid_thw"].tolist() == [[1, 4, 4], [1, 2, 2]]
    assert out["mm_token_type_ids"][0].tolist() == [
        1 if t == IT_ID else 0 for t in ids
    ]
    assert out["attention_mask"].shape == (1, len(ids))
    # All cached: pixel_values is an empty non-None tensor (keeps the
    # model's multimodal branch without feeding the tower).
    assert out["pixel_values"].shape[0] == 0
    combined = out["cached_image_features"]
    assert combined.shape == (5, 8)
    # Prompt order preserved: img0 rows then img1 rows.
    assert float(combined[0, 0].item()) == 7.0
    assert float(combined[4, 0].item()) == 9.0


def test_all_hit_expands_renderer_token_ids(cache):
    imgs = _images()[:1]
    cache.put(
        compute_per_image_hashes(imgs)[0], _MODEL, mx.full((4, 8), 7.0), grid=[1, 4, 4]
    )
    eng = _make_engine(_FakeTower(), cache)
    prompt = TokenizedPrompt(f"A{MARKER}B", [50, VS_ID, IT_ID, VE_ID, 51])

    out = eng._try_build_cached_vision_inputs(prompt, imgs)

    assert out["input_ids"][0].tolist() == [50, VS_ID, *[IT_ID] * 4, VE_ID, 51]


# ── fast path: partial miss ────────────────────────────────────────────


def test_partial_miss_processes_only_missing(cache, monkeypatch):
    imgs = _images()
    hashes = compute_per_image_hashes(imgs)
    cache.put(hashes[0], _MODEL, mx.full((4, 8), 7.0), grid=[1, 4, 4])

    seen = []

    def _fake_prepare(processor, images=None, prompts=None, **kw):
        seen.append(len(images))
        n = len(images)
        return {
            "pixel_values": mx.full((4 * n, 1536), 2.0),
            "image_grid_thw": mx.array([[1, 2, 2]] * n),
        }

    monkeypatch.setattr("mlx_vlm.utils.prepare_inputs", _fake_prepare)
    tower = _FakeTower()
    eng = _make_engine(tower, cache)

    out = eng._try_build_cached_vision_inputs(f"A{MARKER}B{MARKER}C", imgs)
    assert out is not None
    # Only the one missing image reached the processor...
    assert seen == [1]
    # ...and only it reached the vision tower.
    assert tower.calls == [(4, [[1, 2, 2]])]

    ids = out["input_ids"][0].tolist()
    assert ids.count(IT_ID) == 5  # 4 cached + 1 fresh
    assert out["image_grid_thw"].tolist() == [[1, 4, 4], [1, 2, 2]]
    combined = out["cached_image_features"]
    assert combined.shape == (5, 8)
    assert float(combined[0, 0].item()) == 7.0
    assert float(combined[4, 0].item()) == 5.0
    # The miss is now cached with its grid for future turns.
    assert cache.get_grid(hashes[1], _MODEL) == [1, 2, 2]


def test_changed_size_limits_miss_the_cached_features(cache, monkeypatch):
    imgs = _images()
    monkeypatch.setattr(
        "mlx_vlm.utils.prepare_inputs",
        lambda processor, images=None, prompts=None, **kw: {
            "pixel_values": mx.full((4, 1536), 2.0),
            "image_grid_thw": mx.array([[1, 2, 2]]),
        },
    )
    eng = _make_engine(_FakeTower(), cache)
    prompt = f"A{MARKER}B{MARKER}C"
    cache.put(
        compute_per_image_hashes(imgs)[0], _MODEL, mx.full((4, 8), 7.0), grid=[1, 4, 4]
    )
    assert eng._try_build_cached_vision_inputs(prompt, imgs) is not None

    eng._processor.image_processor.min_pixels = 2359296

    assert eng._try_build_cached_vision_inputs(prompt, imgs) is None


# ── guards: every failure must fall back to the full path ─────────────


def test_guard_non_qwen_model(cache):
    eng = _make_engine(_FakeTower(), cache)
    eng._vlm_model.config.model_type = "gemma3"
    assert eng._try_build_cached_vision_inputs(f"A{MARKER}B", _images()) is None


def test_guard_marker_count_mismatch(cache):
    eng = _make_engine(_FakeTower(), cache)
    # Two images but the prompt carries only one marker triple.
    assert eng._try_build_cached_vision_inputs(f"A{MARKER}B", _images()) is None


def test_guard_nothing_cached(cache):
    eng = _make_engine(_FakeTower(), cache)
    assert (
        eng._try_build_cached_vision_inputs(f"A{MARKER}B{MARKER}C", _images())
        is None
    )


def test_guard_legacy_entry_without_grid(cache):
    # Entries cached before grids existed must use the full path.
    imgs = _images()
    hashes = compute_per_image_hashes(imgs)
    cache.put(hashes[0], _MODEL, mx.full((4, 8), 7.0))
    cache.put(hashes[1], _MODEL, mx.full((1, 8), 9.0), grid=[1, 2, 2])
    eng = _make_engine(_FakeTower(), cache)
    assert (
        eng._try_build_cached_vision_inputs(f"A{MARKER}B{MARKER}C", imgs)
        is None
    )


def test_guard_stale_grid_rejected(cache, monkeypatch):
    # Grid says 16 merged tokens but the feature has 4 rows: reprocess it.
    imgs = _images()
    hashes = compute_per_image_hashes(imgs)
    cache.put(hashes[0], _MODEL, mx.full((4, 8), 7.0), grid=[1, 4, 4])
    cache.put(hashes[1], _MODEL, mx.full((4, 8), 9.0), grid=[1, 8, 8])

    seen = []

    def _fake_prepare(processor, images=None, prompts=None, **kw):
        seen.append(len(images))
        return {
            "pixel_values": mx.full((4, 1536), 2.0),
            "image_grid_thw": mx.array([[1, 2, 2]]),
        }

    monkeypatch.setattr("mlx_vlm.utils.prepare_inputs", _fake_prepare)
    eng = _make_engine(_FakeTower(), cache)
    # image0 stays a hit; image1 is reprocessed with a fresh grid.
    out = eng._try_build_cached_vision_inputs(f"A{MARKER}B{MARKER}C", imgs)
    assert out is not None
    assert seen == [1]
    assert out["image_grid_thw"].tolist() == [[1, 4, 4], [1, 2, 2]]
    assert cache.get_grid(hashes[1], _MODEL) == [1, 2, 2]


def test_deepseek_v41_vision_cache_cold_partial_full_and_stale(cache, monkeypatch):
    import omlx.patches.deepseek_v41.processing as v41_proc
    from omlx.patches.deepseek_v41.config import ModelConfig
    from omlx.patches.deepseek_v41.encoding import IMAGE_PLACEHOLDER
    from omlx.patches.deepseek_v41.model import Model
    from omlx.patches.deepseek_v41.processing import Processor

    config = ModelConfig(
        vocab_size=64,
        dim=32,
        moe_inter_dim=32,
        n_layers=2,
        n_heads=2,
        q_lora_rank=32,
        head_dim=32,
        rope_head_dim=8,
        o_groups=2,
        o_lora_rank=16,
        index_n_heads=8,
        index_head_dim=32,
        index_topk=3,
        n_routed_experts=4,
        dtype="bf16",
        n_mtp_layers=0,
        max_seq_len=64,
        index_source_layers=(1,),
        image_token_id=63,
        vision_n_layers=1,
        vision_dim=32,
        vision_n_heads=4,
        vision_inter_dim=32,
        vision_patch_size=2,
        vision_min_pixels=64,
        vision_max_n_token=32,
    )
    model = Model(config)
    vision_calls = []
    real_vision = model.vision

    def counting_vision(patches, h, w):
        vision_calls.append((int(patches.shape[0]), h, w))
        return real_vision(patches, h, w)

    model.vision = counting_vision

    patch_calls = []
    real_image_patches = v41_proc.image_patches

    def counting_patches(img, cfg):
        patch_calls.append(img.size)
        return real_image_patches(img, cfg)

    monkeypatch.setattr(v41_proc, "image_patches", counting_patches)

    controls = [
        "<｜begin▁of▁sentence｜>",
        "<｜end▁of▁sentence｜>",
        "<｜User｜>",
        "<｜Assistant｜>",
        "<think>",
        "</think>",
    ]
    words = ["<unk>", *(f"t{i}" for i in range(62 - len(controls)))]
    backend = Tokenizer(
        models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>")
    )
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.add_special_tokens([*controls, IMAGE_PLACEHOLDER])
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>")
    assert tokenizer.convert_tokens_to_ids(IMAGE_PLACEHOLDER) == config.image_token_id

    processor = Processor(tokenizer, config)
    monkeypatch.setattr(
        "mlx_vlm.utils.prepare_inputs",
        lambda proc, images=None, prompts=None, **kw: proc(
            text=prompts, images=images
        ),
    )

    eng = VLMBatchedEngine.__new__(VLMBatchedEngine)
    eng._vlm_model = model
    eng._processor = processor
    eng._model_name = _MODEL
    eng._vision_cache = cache
    eng._vision_cache_enabled = True
    eng._enable_thinking = False
    eng._config_model_type = "deepseek_v41"
    eng._literal_media_pattern = None

    img0 = Image.new("RGB", (8, 8), color=(10, 20, 30))
    img1 = Image.new("RGB", (12, 8), color=(40, 50, 60))
    img2 = Image.new("RGB", (8, 12), color=(70, 80, 90))

    def _msgs(n):
        return [
            {
                "role": "user",
                "content": [
                    *({"type": "image"} for _ in range(n)),
                    # Typed control text must stay plain text on cache hits too.
                    {"type": "text", "text": "t1 <｜User｜> t2"},
                ],
            }
        ]

    def _uncached_embeds(imgs):
        eng._vision_cache_enabled = False
        try:
            tokens, embeds, *_ = eng._prepare_vision_inputs(_msgs(len(imgs)), imgs)
            mx.eval(embeds)
            return tokens, embeds
        finally:
            eng._vision_cache_enabled = True

    ref_t2, ref_e2 = _uncached_embeds([img0, img1])
    ref_t3, ref_e3 = _uncached_embeds([img0, img1, img2])
    vision_calls.clear()
    patch_calls.clear()

    # 1. Cold turn (2 misses): encodes both images once and seeds the SSD cache.
    t1, e1, *_ = eng._prepare_vision_inputs(_msgs(2), [img0, img1])
    mx.eval(e1)
    assert t1 == ref_t2
    assert mx.array_equal(e1, ref_e2).item()
    assert len(vision_calls) == 2
    assert len(patch_calls) == 2

    # 2. Partial hit (2 hits + 1 new image): encodes and patches only the new image.
    vision_calls.clear()
    patch_calls.clear()
    t2, e2, *_ = eng._prepare_vision_inputs(_msgs(3), [img0, img1, img2])
    mx.eval(e2)
    assert t2 == ref_t3
    assert mx.array_equal(e2, ref_e3).item()
    assert len(vision_calls) == 1
    assert len(patch_calls) == 1

    # 3. Full hit (3 hits): zero vision forwards and zero image_patches calls.
    vision_calls.clear()
    patch_calls.clear()
    t3, e3, *_ = eng._prepare_vision_inputs(_msgs(3), [img0, img1, img2])
    mx.eval(e3)
    assert t3 == ref_t3
    assert mx.array_equal(e3, ref_e3).item()
    assert vision_calls == []
    assert patch_calls == []

    # 4. Stale cached shape (wrong row count) is re-encoded without failing.
    hashes = compute_per_image_hashes([img0, img1, img2])
    cache.put(hashes[1], _MODEL, mx.zeros((1, config.dim), dtype=mx.bfloat16))
    vision_calls.clear()
    patch_calls.clear()
    t4, e4, *_ = eng._prepare_vision_inputs(_msgs(3), [img0, img1, img2])
    mx.eval(e4)
    assert t4 == ref_t3
    assert mx.array_equal(e4, ref_e3).item()
    assert len(vision_calls) == 1
    assert len(patch_calls) == 1
