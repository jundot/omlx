# SPDX-License-Identifier: Apache-2.0
"""Tests for encoding images in slices between decode steps (``vision_slices``)."""

import asyncio
import concurrent.futures
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx_vlm.models.gemma4.config import VisionConfig as Gemma4VisionConfig
from mlx_vlm.models.gemma4.vision import VisionModel as Gemma4VisionModel
from mlx_vlm.models.qwen3_5.config import VisionConfig as QwenVisionConfig
from mlx_vlm.models.qwen3_5.vision import VisionModel as QwenVisionModel

from omlx.engine import vision_slices as vs
from omlx.engine.vlm import VLMBatchedEngine
from omlx.patches.inkling2.vision import VisionArgs as Inkling2VisionArgs
from omlx.patches.inkling2.vision import VisionTower as Inkling2VisionTower


class _Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock(monkeypatch):
    c = _Clock()
    monkeypatch.setattr(vs.time, "perf_counter", c)
    return c


class _DictCache:
    def __init__(self):
        self.features = {}
        self.grids = {}

    def get(self, key, model_name):
        return self.features.get(key)

    def get_grid(self, key, model_name):
        return self.grids.get(key)

    def put(self, key, model_name, features, grid=None):
        self.features[key] = features
        if grid is not None:
            self.grids[key] = grid


def _image(patches, layer_s):
    return SimpleNamespace(size=(patches, 1), patches=patches, layer_s=layer_s)


class _FakeViT:
    """Advances the fake clock by each unit's cost and records the units."""

    num_layers = 4

    def __init__(self, clock):
        self.clock = clock
        self.units = []
        self.error = None

    def plan(self, cache, model_name, works, whole_hash):
        missing = [w for w in works if cache.get(w.image_hash, model_name) is None]
        for w in missing:
            w.claim = True
        return missing

    def begin(self, image):
        self.units.append(("begin", image.patches))
        self.clock.now += 0.01
        return mx.zeros((1,)), image, image.patches, [1, 1, 1]

    def layer(self, index, hidden, image):
        if self.error is not None:
            raise self.error
        self.units.append(("layer", image.patches, index))
        self.clock.now += image.layer_s
        return hidden + 1

    def finish(self, hidden, image):
        return hidden * 10

    def store(self, cache, model_name, work, works, whole_hash):
        cache.put(work.image_hash, model_name, work.features)


def _plan(vit, images, cache=None):
    cache = _DictCache() if cache is None else cache
    works = [vs.ImageWork(image=im, image_hash=f"h{i}") for i, im in enumerate(images)]
    missing = vit.plan(cache, "m", works, "whole")
    plan = vs.SlicedVisionEncode(
        vit,
        works,
        missing,
        lambda w: vit.store(cache, "m", w, works, "whole"),
        vs.SliceCosts(),
    )
    return plan, works, cache


def _run_all(plan, vit, clock, budget):
    """Run every slice; returns (seconds, units run) per slice."""
    slices = []
    while not plan.done:
        start, first = clock.now, len(vit.units)
        plan.run_slice(budget)
        slices.append((round(clock.now - start, 6), vit.units[first:]))
    return slices


def test_slices_are_about_equal_and_large_images_take_more(clock):
    vit = _FakeViT(clock)
    large_s = 0.02 * vs._cost_units(4000) / vs._cost_units(1000)
    plan, works, cache = _plan(vit, [_image(1000, 0.02), _image(4000, large_s)])

    slices = _run_all(plan, vit, clock, budget=0.25)

    lengths = [length for length, _ in slices]
    assert lengths == pytest.approx(
        [0.01, 0.09 + large_s, 2 * large_s, large_s], abs=1e-6
    )
    small = [
        i for i, (_, units) in enumerate(slices) if any(u[1] == 1000 for u in units)
    ]
    large = [
        i for i, (_, units) in enumerate(slices) if any(u[1] == 4000 for u in units)
    ]
    assert (small, large) == ([0, 1], [1, 2, 3])
    assert [w.features.item() for w in works] == [40.0, 40.0]
    assert set(cache.features) == {"h0", "h1"}


def test_a_layer_longer_than_the_budget_still_advances_one_layer_per_slice(clock):
    vit = _FakeViT(clock)
    plan, works, _ = _plan(vit, [_image(16000, 0.4)])

    lengths = [length for length, _ in _run_all(plan, vit, clock, budget=0.25)]

    assert lengths == [0.01, 0.4, 0.4, 0.4, 0.4]
    assert works[0].features.item() == 40.0


def _qwen_tower():
    mx.random.seed(0)
    config = QwenVisionConfig.from_dict(
        {
            "model_type": "qwen3_5",
            "depth": 3,
            "hidden_size": 32,
            "intermediate_size": 64,
            "out_hidden_size": 24,
            "num_heads": 2,
            "patch_size": 4,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "in_channels": 3,
            "num_position_embeddings": 64,
            "deepstack_visual_indexes": [],
        }
    )
    return QwenVisionModel(config)


def _qwen_model(tower):
    tokens = {1: "<vs>", 2: "<img>", 3: "<ve>"}
    tokenizer = SimpleNamespace(
        convert_ids_to_tokens=lambda ids: [tokens[i] for i in ids]
    )
    config = SimpleNamespace(
        vision_start_token_id=1, image_token_id=2, vision_end_token_id=3
    )
    model = SimpleNamespace(vision_tower=tower, config=config)
    return model, SimpleNamespace(tokenizer=tokenizer)


def test_qwen_vit_slices_match_the_towers_own_forward(monkeypatch):
    tower = _qwen_tower()
    grid = mx.array([[1, 4, 6]])
    pixel_values = mx.random.normal((24, 3 * 2 * 4 * 4))
    expected = tower(pixel_values, grid)[0]
    prompts_seen = []

    def prepare_inputs(processor, images, prompts):
        prompts_seen.append(prompts)
        return {"pixel_values": pixel_values, "image_grid_thw": grid}

    monkeypatch.setattr(vs, "prepare_inputs", prepare_inputs)
    model, processor = _qwen_model(tower)
    vit = vs.vision_slicer_for(model, "qwen3_5", processor)
    plan, works, cache = _plan(vit, [_image(24, 0.0)])
    while not plan.done:
        plan.run_slice(0.0)

    assert prompts_seen == [["<vs><img><ve>"]]
    assert plan.slices == 1 + 3
    assert mx.array_equal(works[0].features, expected).item()
    assert cache.grids["h0"] == [1, 4, 6]


def test_qwen_vit_with_deepstack_is_not_sliced():
    tower = _qwen_tower()
    tower.deepstack_visual_indexes = [1]
    model, processor = _qwen_model(tower)

    assert vs.vision_slicer_for(model, "qwen3_vl", processor) is None


def test_qwen_plan_reencodes_an_entry_from_another_resize_regime():
    model, processor = _qwen_model(_qwen_tower())
    vit = vs.vision_slicer_for(model, "qwen3_5", processor)
    cache = _DictCache()
    cache.put("h0", "m", mx.zeros((6, 8)), grid=[1, 4, 6])  # 24 patches / 4
    cache.put("h1", "m", mx.zeros((5, 8)), grid=[1, 4, 6])
    works = [vs.ImageWork(image=None, image_hash=h) for h in ("h0", "h1", "h2")]

    missing = vit.plan(cache, "m", works, "whole")

    assert [w.image_hash for w in missing] == ["h1", "h2"]


def _gemma4_slicer(monkeypatch, pixels):
    mx.random.seed(1)
    config = Gemma4VisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        global_head_dim=16,
        patch_size=4,
        position_embedding_size=64,
        pooling_kernel_size=2,
        default_output_length=6,
        standardize=True,
    )
    tower = Gemma4VisionModel(config)
    tower.std_bias = mx.random.normal((32,))
    tower.std_scale = mx.random.normal((32,))
    model = SimpleNamespace(vision_tower=tower, embed_vision=nn.Linear(32, 20))
    monkeypatch.setattr(
        vs,
        "prepare_inputs",
        lambda processor, images, prompts: {"pixel_values": pixels[images[0].name]},
    )
    vit = vs.vision_slicer_for(model, "gemma4", SimpleNamespace(image_token="<image>"))
    return model, vit


def _named(name):
    return SimpleNamespace(name=name, size=(16, 24))


def _encode_image(model, pixel_values):
    return model.embed_vision(model.vision_tower(pixel_values))


def test_gemma4_vit_slices_match_encode_image(monkeypatch):
    pixels = {"a": mx.random.normal((1, 3, 16, 24))}
    model, vit = _gemma4_slicer(monkeypatch, pixels)
    cache = _DictCache()
    works = [vs.ImageWork(image=_named("a"), image_hash="ha")]
    missing = vit.plan(cache, "m", works, "whole")
    plan = vs.SlicedVisionEncode(
        vit,
        works,
        missing,
        lambda w: vit.store(cache, "m", w, works, "whole"),
        vs.SliceCosts(),
    )
    while not plan.done:
        plan.run_slice(0.0)

    assert set(cache.features) == {"ha"}
    assert mx.array_equal(
        cache.features["ha"], _encode_image(model, pixels["a"])
    ).item()


def test_gemma4_multi_image_stores_the_whole_request_entry(monkeypatch):
    pixels = {
        "a": mx.random.normal((1, 3, 16, 24)),
        "b": mx.random.normal((1, 3, 24, 16)),
    }
    model, vit = _gemma4_slicer(monkeypatch, pixels)
    cache = _DictCache()
    cache.put("ha", "m", _encode_image(model, pixels["a"]))
    works = [vs.ImageWork(image=_named(k), image_hash=f"h{k}") for k in "ab"]
    missing = vit.plan(cache, "m", works, "whole")
    plan = vs.SlicedVisionEncode(
        vit,
        works,
        missing,
        lambda w: vit.store(cache, "m", w, works, "whole"),
        vs.SliceCosts(),
    )
    while not plan.done:
        plan.run_slice(1.0)

    expected = mx.concatenate([_encode_image(model, pixels[k]) for k in "ab"], axis=1)
    assert [w.image_hash for w in missing] == ["hb"]
    assert set(cache.features) == {"ha", "whole"}
    assert mx.array_equal(cache.features["whole"], expected).item()


def test_inkling2_per_image_entries_match_the_towers_own_forward(monkeypatch):
    mx.random.seed(2)
    args = Inkling2VisionArgs(
        hidden_size=32,
        num_hidden_layers=3,
        num_attention_heads=2,
        patch_size=4,
        posemb_grid_size=8,
        projection_hidden_dim=16,
    )
    tower = Inkling2VisionTower(args, text_hidden_size=20)
    embeddings = tower.backbone.embeddings
    embeddings.position_embedding = mx.random.normal((64, 32))
    embeddings.class_embedding = mx.random.normal((32,))
    blocks = {"a": mx.random.normal((6, 8, 8, 3)), "b": mx.random.normal((4, 8, 8, 3))}
    grids = {"a": [1, 2, 3], "b": [1, 4, 1]}
    monkeypatch.setattr(
        vs,
        "prepare_inputs",
        lambda processor, images, prompts: {
            "pixel_values": blocks[images[0].name],
            "image_grid_thw": mx.array([grids[images[0].name]]),
        },
    )
    model = SimpleNamespace(vision_tower=tower)
    vit = vs.vision_slicer_for(
        model, "inkling2_loop", SimpleNamespace(image_token="<i>")
    )
    cache = _DictCache()
    works = [vs.ImageWork(image=_named(k), image_hash=f"h{k}") for k in "ab"]
    missing = vit.plan(cache, "m", works, "whole")
    plan = vs.SlicedVisionEncode(
        vit,
        works,
        missing,
        lambda w: vit.store(cache, "m", w, works, "whole"),
        vs.SliceCosts(),
    )
    while not plan.done:
        plan.run_slice(0.0)

    whole = tower(
        mx.concatenate([blocks["a"], blocks["b"]]), mx.array([grids["a"], grids["b"]])
    )
    sliced = mx.concatenate([cache.features["ha"], cache.features["hb"]])
    assert set(cache.features) == {"ha", "hb"}
    assert mx.array_equal(sliced, whole).item()


class _Scheduler:
    def __init__(self, closed=0):
        self.closed = closed
        self.debt = []

    def _prefill_gate_open(self):
        if self.closed:
            self.closed -= 1
            return False
        return True

    def _accrue_decode_debt(self, seconds):
        self.debt.append(seconds)


@pytest.fixture
def executor():
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    yield pool
    pool.shutdown(wait=True)


def _lane(vit, executor, scheduler, cache):
    return vs.VisionSliceLane(
        vit,
        executor=executor,
        scheduler=scheduler,
        cache=cache,
        model_name="m",
        budget_s=0.25,
    )


async def test_slices_wait_for_owed_decode_time_and_charge_their_own(clock, executor):
    vit = _FakeViT(clock)
    scheduler = _Scheduler(closed=3)
    cache = _DictCache()
    lane = _lane(vit, executor, scheduler, cache)

    await lane.encode([_image(4000, 0.1)], ["h0"], "whole")

    assert "h0" in cache.features
    assert scheduler.closed == 0
    assert scheduler.debt == pytest.approx([0.01, 0.2, 0.2])


async def test_concurrent_requests_for_the_same_image_encode_it_once(clock, executor):
    vit = _FakeViT(clock)
    cache = _DictCache()
    lane = _lane(vit, executor, _Scheduler(), cache)
    shared = _image(4000, 0.1)

    await asyncio.gather(
        lane.encode([shared], ["same"], "w1"),
        lane.encode([shared, shared], ["same", "same"], "w2"),
        lane.encode([shared, _image(1000, 0.02)], ["same", "other"], "w3"),
    )

    begins = [u[1] for u in vit.units if u[0] == "begin"]
    assert sorted(begins) == [1000, 4000]
    assert set(cache.features) == {"same", "other"}
    assert lane._claims == {}


async def test_requests_encode_in_arrival_order(clock, executor):
    vit = _FakeViT(clock)
    lane = _lane(vit, executor, _Scheduler(), _DictCache())

    await asyncio.gather(
        lane.encode([_image(4000, 0.1), _image(4001, 0.1)], ["a", "b"], "w1"),
        lane.encode([_image(1000, 0.1)], ["c"], "w2"),
    )

    order = [u[1] for u in vit.units]
    assert order == [4000] * 5 + [4001] * 5 + [1000] * 5


async def test_a_tower_error_fails_the_request_and_frees_its_images(clock, executor):
    vit = _FakeViT(clock)
    vit.error = RuntimeError("tower")
    lane = _lane(vit, executor, _Scheduler(), _DictCache())

    with pytest.raises(RuntimeError, match="tower"):
        await lane.encode([_image(1000, 0.02)], ["h0"], "whole")

    assert lane._claims == {}


async def test_engine_slices_new_images_and_hands_the_decoded_media_to_the_job(
    monkeypatch,
):
    eng = VLMBatchedEngine.__new__(VLMBatchedEngine)
    calls = []

    class _Lane:
        async def encode(self, images, hashes, whole_hash):
            calls.append((images, hashes, whole_hash))

    media = ([], [], ["img"], [], [])
    eng._vision_slice_lane = _Lane()
    monkeypatch.setattr(
        eng, "_request_media_and_hashes", lambda messages: (media, ["h"], "whole")
    )
    kwargs = {}

    await eng._encode_new_images_in_slices([{"role": "user"}], kwargs)

    assert calls == [(["img"], ["h"], "whole")]
    assert kwargs["_vlm_request_media"] is media


def test_preparation_job_reuses_media_decoded_by_the_slicer(monkeypatch):
    eng = VLMBatchedEngine.__new__(VLMBatchedEngine)
    eng._vlm_model = SimpleNamespace(config=SimpleNamespace(model_type="qwen3_5"))
    eng._processor = SimpleNamespace()
    messages = [{"role": "user", "content": "hi"}]
    seen = {}

    def no_extract(messages):
        raise AssertionError("media decoded twice")

    def prepare(messages, images, **kwargs):
        seen["messages"] = messages
        return [1], None, None, None, 0, []

    monkeypatch.setattr(eng, "_extract_request_media", no_extract)
    monkeypatch.setattr(eng, "_prepare_vision_inputs", prepare)
    kwargs = {"_vlm_request_media": (messages, messages, [], [], [])}

    assert eng._process_chat_messages(messages, None, kwargs)[0] == [1]
    assert seen["messages"] is messages
    assert "_vlm_request_media" not in kwargs
