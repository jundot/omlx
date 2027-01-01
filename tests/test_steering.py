# SPDX-License-Identifier: Apache-2.0
"""Activation steering: packs, the projection, the DeepSeek-V4.1 hooks and request scoping."""

import json
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
from safetensors.numpy import save_file

from omlx.patches.deepseek_v41 import decode_fused
from omlx.patches.deepseek_v41.cache import DeepseekV41Cache
from omlx.patches.deepseek_v41.dspark import proposal_hidden
from omlx.patches.mlx_lm_mtp import batch_generator
from omlx.request import Request, SamplingParams
from omlx.scheduler import Scheduler, SchedulerConfig
from omlx.steering import SteeringPackError, list_packs, pack_for_model, rows
from omlx.steering.kernel import project
from omlx.steering.packs import load_pack, model_fingerprint
from tests.test_deepseek_v41 import _ENGRAM
from tests.test_deepseek_v41_fused_decode import (
    _dspark_build,
    _release_drafter,
    _full_draft_contexts,
    verify_exact,
)

pytestmark = pytest.mark.skipif(
    mx.default_device() != mx.gpu, reason="the projection kernel is Metal-only"
)


def orthonormal(layers, k, hidden, seed=0):
    normal = np.random.default_rng(seed).normal(size=(layers, hidden, k))
    return np.ascontiguousarray(
        np.linalg.qr(normal)[0].transpose(0, 2, 1), dtype=np.float32
    )


def write_pack(root, pack_id="steer", *, dirs, num_layers=2, **meta):
    folder = root / pack_id
    folder.mkdir(parents=True, exist_ok=True)
    save_file({"directions": dirs}, folder / "directions.safetensors")
    pack = {
        "name": f"Pack {pack_id}",
        "model_type": "deepseek_v41",
        "hidden_size": dirs.shape[-1],
        "num_layers": num_layers,
        "layers": [f"0-{num_layers - 1}"],
        "alpha": 1.0,
    }
    (folder / "pack.json").write_text(json.dumps(pack | meta))
    return folder


def write_model(path, *, hidden=8, layers=2, drafts=1, seed=0, **config):
    path.mkdir()
    text = {
        "hidden_size": hidden,
        "num_hidden_layers": layers,
        "num_nextn_predict_layers": drafts,
    }
    (path / "config.json").write_text(
        json.dumps({"model_type": "deepseek_v41", "text_config": text} | config)
    )
    rng = np.random.default_rng(seed)
    names = "layers.0.hc_attn_base", f"layers.{layers - 1}.hc_ffn_base"
    save_file(
        {f"language_model.{n}": rng.normal(size=24).astype(np.float32) for n in names},
        path / "model.safetensors",
    )
    return path


def model_pack(root, model, pack_id="steer", **meta):
    c = model._config
    dirs = orthonormal(c.n_layers + c.n_mtp_layers, 2, c.dim)
    write_pack(root, pack_id, dirs=dirs, num_layers=c.n_layers, **meta)
    return load_pack(root, pack_id)


def reference(row, step):
    """The projection of one row in MLX ops."""
    if step is None:
        return row
    directions, alpha = step
    x = row.astype(mx.float32)
    return (x - alpha * ((x @ directions.T) @ directions)).astype(row.dtype)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float32])
@pytest.mark.parametrize("shape", [(3, 64), (3, 5, 64), (3, 2, 4, 1024)])
def test_kernel_matches_the_reference_and_copies_stock_rows(shape, dtype):
    y = mx.random.normal(shape, key=mx.random.key(1)).astype(dtype)
    two, one = (mx.array(orthonormal(1, k, shape[-1])[0]) for k in (2, 1))
    steps = [(two, 1.25), None, (one, 1.0)]
    out = project(y, steps)
    assert mx.array_equal(out[1], y[1])
    for i in (0, 2):
        want = reference(y[i], steps[i]).astype(mx.float32)
        assert mx.abs(out[i].astype(mx.float32) - want).max() < 2e-2
        assert not mx.array_equal(out[i], y[i])


def test_kernel_refuses_tokens_that_do_not_split_into_rows():
    step = mx.array(orthonormal(1, 1, 64)[0]), 1.0
    with pytest.raises(ValueError, match="7 tokens do not split into 2 rows"):
        project(mx.zeros((7, 64)), [step, None])


DIRS = orthonormal(3, 2, 8)
SKEWED = np.repeat(DIRS[:, :1], 2, axis=1)


@pytest.mark.parametrize(
    ("meta", "dirs", "problem"),
    [
        ({"alpha": float("nan")}, DIRS, "alpha"),
        ({"alpha": -1}, DIRS, "alpha"),
        ({"alpha": 2.5}, DIRS, "alpha"),
        ({"alpha": "1"}, DIRS, "alpha"),
        ({"alpha": {"default": None}}, DIRS, "alpha"),
        ({"alpha": {"0": 1.0}}, DIRS, 'needs "default"'),
        ({"alpha": {"default": 1.0, "7": 1.0}}, DIRS, "not a steered layer: .'7'"),
        ({"layers": []}, DIRS, "layers"),
        ({"layers": ["a-b"]}, DIRS, "layers"),
        ({"layers": ["1-0"]}, DIRS, "not within the 2 layers"),
        ({"layers": ["0-99999999999"]}, DIRS, "not within the 2 layers"),
        ({"writers": 5}, DIRS, "writers"),
        ({"writers": ["head"]}, DIRS, "writers"),
        ({"mtp": "first"}, DIRS, "mtp"),
        ({"hidden_size": None}, DIRS, "hidden_size"),
        ({"model_type": "qwen3"}, DIRS, "model_type"),
        ({"strength": 1}, DIRS, "strength"),
        ({}, DIRS[:1], "the pack is for 2 layers of width 8"),
        ({}, DIRS * 2, "not orthonormal at layers 0-2"),
        ({}, SKEWED, "not orthonormal at layers 0-2"),
        ({}, DIRS * np.nan, "not finite"),
        ({}, DIRS.astype(np.float64), "must be float32"),
        ({}, orthonormal(3, 5, 8), "1 to 4 rows per layer"),
        ({}, DIRS * np.array([1, 0, 1], np.float32)[:, None, None], "steered layers 1"),
    ],
)
def test_broken_pack_is_refused(tmp_path, meta, dirs, problem):
    write_pack(tmp_path, dirs=dirs, **meta)
    with pytest.raises(SteeringPackError, match=problem):
        load_pack(tmp_path, "steer")


@pytest.mark.parametrize(
    ("file", "content"),
    [
        ("pack.json", b"{"),
        ("pack.json", b"[]"),
        ("directions.safetensors", b""),
        ("directions.safetensors", b"garbage"),
        ("directions.safetensors", None),
    ],
)
def test_broken_file_is_refused_and_does_not_hide_other_packs(tmp_path, file, content):
    model = write_model(tmp_path / "model")
    write_pack(tmp_path / "packs", "good", dirs=DIRS)
    broken = write_pack(tmp_path / "packs", "broken", dirs=DIRS) / file
    broken.unlink() if content is None else broken.write_bytes(content)
    listed = {p["id"]: p["error"] for p in list_packs(tmp_path / "packs", model)}
    assert listed["good"] is None
    assert "steering pack 'broken'" in listed["broken"]


@pytest.mark.parametrize("pack_id", ["../steer", ".steer", "a/b", ""])
def test_pack_id_is_a_folder_name(tmp_path, pack_id):
    with pytest.raises(SteeringPackError, match="invalid steering pack id"):
        load_pack(tmp_path, pack_id)


def test_pack_must_fit_the_model(tmp_path):
    model = write_model(tmp_path / "model")
    other = write_model(tmp_path / "other", seed=1)
    fingerprint = model_fingerprint(model)
    assert fingerprint != model_fingerprint(other)
    write_pack(tmp_path, dirs=DIRS, model_fingerprint=fingerprint)
    assert pack_for_model(tmp_path, "steer", model).meta.name == "Pack steer"
    wrong = [
        (other, f"made for the checkpoint {fingerprint}"),
        (write_model(tmp_path / "wide", hidden=16), "the model has 2 of width 16"),
        (write_model(tmp_path / "qwen", model_type="qwen3"), "the model is qwen3"),
        (tmp_path / "gone", "cannot read the model's config.json"),
    ]
    for path, problem in wrong:
        with pytest.raises(SteeringPackError, match=problem):
            pack_for_model(tmp_path, "steer", path)

    write_pack(tmp_path, "own", dirs=DIRS[:2], mtp="own")
    with pytest.raises(
        SteeringPackError, match="no directions for the model's 1 draft"
    ):
        pack_for_model(tmp_path, "own", model)


def test_fingerprint_reads_an_indexed_checkpoint(tmp_path):
    model = write_model(tmp_path / "model")
    want = model_fingerprint(model)
    (model / "model.safetensors").rename(model / "model-1.safetensors")
    save_file({"other": np.zeros(1, np.float32)}, model / "model-2.safetensors")
    names = "layers.0.hc_attn_base", "layers.1.hc_ffn_base"
    weight_map = {f"language_model.{n}": "model-1.safetensors" for n in names}
    weight_map["other"] = "model-2.safetensors"
    (model / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )
    assert model_fingerprint(model) == want


def test_changed_pack_is_read_again(tmp_path):
    model = write_model(tmp_path / "model")
    write_pack(tmp_path, dirs=DIRS)
    first = pack_for_model(tmp_path, "steer", model)
    assert pack_for_model(tmp_path, "steer", model) is first
    write_pack(tmp_path, dirs=DIRS, alpha=0.25)
    second = pack_for_model(tmp_path, "steer", model)
    assert second.step(0, "attn")[1] == 0.25
    assert second.cache_key != first.cache_key
    (tmp_path / "steer" / "directions.safetensors").unlink()
    with pytest.raises(SteeringPackError, match="cannot read"):
        pack_for_model(tmp_path, "steer", model)


def test_steps_follow_layers_writers_and_draft_mode(tmp_path):
    meta = {"layers": [1], "writers": ["ffn"], "alpha": {"default": 0.5, "1": 1.5}}
    write_pack(tmp_path, dirs=DIRS, **meta)
    pack = load_pack(tmp_path, "steer")
    assert pack.step(0, "ffn") is None
    assert pack.step(1, "attn") is None
    assert pack.step(1, "ffn")[1] == 1.5
    assert pack.draft_step(0, "ffn") is pack.step(1, "ffn")
    write_pack(tmp_path, dirs=DIRS, mtp="own", **meta)
    directions, alpha = load_pack(tmp_path, "steer").draft_step(0, "ffn")
    assert alpha == 0.5
    np.testing.assert_array_equal(directions, DIRS[2])
    write_pack(tmp_path, dirs=DIRS, mtp="none", **meta)
    assert load_pack(tmp_path, "steer").draft_step(0, "ffn") is None


def test_forward_refuses_rows_it_cannot_match():
    a, b = object(), object()
    model = SimpleNamespace(_omlx_steering_packs={7: a})
    with (
        pytest.raises(rows.SteeringScopeError, match="outside of any scope"),
        rows.forward(model, 1),
    ):
        pass
    with (
        pytest.raises(rows.SteeringScopeError, match="3 rows in a scope of 2"),
        rows.scope((a, b)),
        rows.forward(model, 3),
    ):
        pass
    with rows.scope((a, a)), rows.forward(model, 3):
        assert rows.active() == (a, a, a)
        with rows.forward(model, 1):
            assert rows.active() == (a, a, a)
    with rows.uid_scope(model, [7, 8]), rows.forward(model, 2):
        assert rows.active() == (a, None)
    assert rows.active() is None


@pytest.fixture
def writes(monkeypatch):
    """Every writer output of a forward with the packs of its rows."""
    calls = []
    real = rows.project

    def project_writer(y, layer, writer):
        out = real(y, layer, writer)
        calls.append((layer, writer, rows.active(), out))
        return out

    monkeypatch.setattr(rows, "project", project_writer)
    return calls


def assert_steered(writes, pack, n_layers):
    """Every writer of every layer ran, and steered rows keep no direction component."""
    seen = set()
    for layer, writer, packs, out in writes:
        seen.add((layer, writer))
        tokens = out.reshape(len(packs), -1, out.shape[-1]).astype(mx.float32)
        for row, row_pack in zip(tokens, packs):
            if row_pack is pack:
                left = mx.abs(row @ pack.step(layer, writer)[0].T).max()
                assert left < 2e-2 * mx.abs(row).max(), (layer, writer)
    want = {(i, w) for i in range(n_layers) for w in ("attn", "ffn")}
    assert seen == want | {(i, "engram") for i in _ENGRAM["engram_layer_ids"]}


@pytest.fixture
def steerable():
    """A DSpark model with Engram that decodes and verifies row by row exactly."""
    model = verify_exact(_dspark_build(**_ENGRAM))
    model.set_token_map(np.arange(4096) % 64)
    return model


def prefill(model, prompt, pack=None, step=64):
    cache = model.make_cache()
    with rows.scope((pack,)):
        for start in range(0, len(prompt) - 1, step):
            chunk = prompt[start : min(start + step, len(prompt) - 1)]
            mx.eval(model(mx.array([chunk]), cache=cache))
    return cache


def merged(caches):
    return [DeepseekV41Cache.merge(list(layer)) for layer in zip(*caches)]


def random_prompts(count, length=9):
    return np.random.default_rng(3).integers(3, 60, (count, length)).tolist()


def test_every_writer_is_steered_in_prefill(tmp_path, steerable, writes):
    pack = model_pack(tmp_path, steerable)
    prefill(steerable, random_prompts(1)[0], pack)
    assert_steered(writes, pack, steerable._config.n_layers)


@pytest.mark.parametrize("fused", [True, False])
@pytest.mark.parametrize("count", [1, 2, decode_fused.MAX_BATCH + 2])
def test_decode_steers_each_row_and_keeps_stock_rows(
    tmp_path, monkeypatch, steerable, writes, count, fused
):
    if not fused:
        monkeypatch.setattr(decode_fused, "supported", lambda blk, c: False)
    pack = model_pack(tmp_path, steerable)
    prompts = random_prompts(count)
    tokens = mx.array([p[-1:] for p in prompts])
    packs = [None if i % 3 else pack for i in range(count)]

    def decode(packs):
        caches = [prefill(steerable, p, q) for p, q in zip(prompts, packs)]
        writes.clear()
        with rows.scope(packs):
            return steerable(tokens, cache=merged(caches))

    stock, steered = decode([None] * count), decode([pack] * count)
    mixed = decode(packs)
    assert_steered(writes, pack, steerable._config.n_layers)
    for i, row_pack in enumerate(packs):
        assert mx.array_equal(mixed[i], (steered if row_pack else stock)[i])
        assert not mx.array_equal(steered[i], stock[i])


def test_shared_verify_steers_each_request(tmp_path, steerable, writes):
    pack = model_pack(tmp_path, steerable)
    prompts = random_prompts(2)
    blocks = mx.array(random_prompts(2, 3))

    def verify(packs):
        caches = [prefill(steerable, p, q) for p, q in zip(prompts, packs)]
        writes.clear()
        with rows.scope(packs):
            return steerable.mtp_verify_rows(blocks, caches)[0]

    stock, mixed = verify([None, None]), verify([None, pack])
    assert_steered(writes, pack, steerable._config.n_layers)
    assert mx.array_equal(mixed[0], stock[0])
    assert not mx.array_equal(mixed[1], stock[1])


@pytest.mark.parametrize("verified", [1, 2, 3])
def test_a_verify_with_its_first_layer_ahead_steers_like_one_without(
    tmp_path, steerable, writes, verified
):
    pack = model_pack(tmp_path, steerable)
    prompt, tokens = random_prompts(1)[0], [7, 8, 9]

    def verify(ahead):
        cache = prefill(steerable, prompt, pack)
        writes.clear()
        with rows.scope((pack,)):
            if ahead:
                steerable.dspark_expect(cache, 7, mx.array(tokens[1:], mx.uint32))
            return steerable(mx.array([tokens[:verified]]), cache=cache, n_confirmed=1)

    plain, ahead = verify(False), verify(True)
    assert_steered(writes, pack, steerable._config.n_layers)
    assert mx.array_equal(ahead, plain)


def test_attention_output_of_stock_rows_is_the_same_in_a_mixed_batch():
    count, dim = 8, 512
    model = _dspark_build(dim=dim)
    block, c = model.layers[0], model._config
    step = mx.array(orthonormal(1, 1, dim)[0]), 1.0
    keys = mx.random.split(mx.random.key(6), 3)
    oq = mx.random.normal((count, c.n_heads * c.head_dim), key=keys[0])
    h = mx.random.normal((count, c.hc_mult * dim), key=keys[1]).astype(mx.bfloat16)
    coef = mx.random.normal((count, (2 + c.hc_mult) * c.hc_mult), key=keys[2])
    packs = [None if i % 2 else "pack" for i in range(count)]
    steer = rows.Steer(packs, lambda x, _: project(x, [p and step for p in packs]))

    def run(steer):
        (y, sums, *_), out = decode_fused._attn_out(
            block, oq, h, coef, c, True, True, True, steer
        )
        return y, sums, out

    for got, stock in zip(run(steer), run(None)):
        assert mx.array_equal(got[1::2], stock[1::2])
        assert not mx.array_equal(got[::2], stock[::2])


@pytest.mark.parametrize("fused", [True, False])
def test_drafts_steer_each_request(tmp_path, monkeypatch, fused):
    model = _release_drafter()
    pack = model_pack(tmp_path, model)
    caches = _full_draft_contexts(model, 2)
    stages = range(len(model.mtp))
    taken, drafts = [], []
    real_block, real_draft = decode_fused.draft_block_nb, rows.project_draft

    def block(blk, *args):
        taken.append(blk.attn._layer - model._config.n_layers)
        return real_block(blk, *args)

    def project_draft(y, packs, stage, writer):
        out = real_draft(y, packs, stage, writer)
        drafts.append((stage, writer, out))
        return out

    monkeypatch.setattr(decode_fused, "draft_block_nb", block)
    monkeypatch.setattr(rows, "project_draft", project_draft)
    if not fused:
        monkeypatch.setattr(decode_fused, "supported", lambda blk, c: False)

    def hidden(packs):
        drafts.clear()
        layers = [[cache[s] for cache in caches] for s in stages]
        with rows.scope(packs):
            return proposal_hidden(model, mx.array([[5], [9]]), layers)

    stock, steered, mixed = (
        hidden([None, None]),
        hidden([pack, pack]),
        hidden([None, pack]),
    )
    assert taken == (list(stages) * 3 if fused else [])
    # A fused MoE output is steered in the parts that the next kernel adds.
    ran = list(dict.fromkeys(d[:2] for d in drafts))
    assert ran == [(s, w) for s in stages for w in ("attn", "ffn")]
    for stage, writer, out in drafts:
        row = out.reshape(2, -1, out.shape[-1])[1].astype(mx.float32)
        left = mx.abs(row @ pack.draft_step(stage, writer)[0].T).max()
        assert left < 2e-2 * mx.abs(row).max(), (stage, writer)
    assert mx.array_equal(mixed[0], stock[0])
    assert mx.array_equal(mixed[1], steered[1])
    assert not mx.array_equal(steered[1], stock[1])


def test_a_queued_draft_block_is_steered_like_the_plain_one(tmp_path):
    model = _release_drafter()
    pack = model_pack(tmp_path, model)
    c, accepted = model._config, 2
    width = len(c.dspark_target_layer_ids) * c.dim
    taps = mx.random.normal((1, c.window_size + 9, width), key=mx.random.key(2))
    taps, anchor = (0.5 * taps).astype(mx.bfloat16), mx.array([7])
    verified = taps[:, -4:]

    def draft(row_pack):
        queued, plain = model.make_mtp_cache(), model.make_mtp_cache()
        for cache in (queued, plain):
            model.dspark_append_context(taps[:, :-4], cache)
        row = mx.array([accepted])
        with rows.scope((row_pack,)):
            build = model.dspark_prepare_block(None, verified, row, anchor, 3, 3, queued)
            kept = verified[:, : accepted + 1]
            want, _ = model.dspark_forward(kept, anchor[None], plain, draft_length=3)
            return build(), want

    (stock, _), (got, want) = draft(None), draft(pack)
    off = mx.abs(got - want).max()
    assert off < 0.1 * mx.abs(got - stock).max()


@pytest.mark.parametrize("tokens", [1, 3])
def test_engram_adds_the_steered_value(tmp_path, steerable, tokens):
    pack = model_pack(tmp_path, steerable)
    c = steerable._config
    layer = c.engram_layer_ids[0]
    engram = steerable.layers[layer].engram
    h = mx.random.normal((2, tokens, c.hc_mult, c.dim), key=mx.random.key(4))
    # Small streams, so that their bf16 steps do not hide what the gate adds.
    h = (h / 64).astype(mx.bfloat16)
    ids = np.random.default_rng(4).integers(
        0, 8, (2, tokens, (c.engram_max_ngram_size - 1) * c.engram_n_heads)
    )

    def run(packs):
        with rows.scope(packs), rows.forward(steerable, 2):
            return engram(h, ids)

    stock, mixed = run((None, None)), run((None, pack))
    assert mx.array_equal(mixed[0], stock[0])
    added, plain = (
        (out[1].astype(mx.float32) - h[1].astype(mx.float32)) for out in (mixed, stock)
    )
    directions = pack.step(layer, "engram")[0].T
    assert mx.abs(added @ directions).max() < 0.2 * mx.abs(plain @ directions).max()


MAX_TOKENS, PREFILL_STEP = 24, 4


def greedy(model, prompt, pack):
    """The request decoded alone, one token at a time."""
    cache, token, out = prefill(model, prompt, pack, PREFILL_STEP), prompt[-1], []
    with rows.scope((pack,)):
        for _ in range(MAX_TOKENS):
            token = int(mx.argmax(model(mx.array([[token]]), cache=cache)[0, -1]))
            out.append(token)
    return out


def serve(scheduler, jobs, join_every=0, abort=None, **params):
    """Tokens of each job (prompt, pack); a job joins every ``join_every`` steps."""
    waiting, out = list(enumerate(jobs)), {}
    for step in range(1000):
        while waiting and (not join_every or step % join_every == 0):
            index, (prompt, pack) = waiting.pop(0)
            sampling = SamplingParams(
                max_tokens=MAX_TOKENS,
                temperature=0.0,
                ignore_eos=True,
                steering_pack=pack,
                **params,
            )
            scheduler.add_request(
                Request(request_id=f"r{index}", prompt=prompt, sampling_params=sampling)
            )
            if join_every:
                break
        for output in scheduler.step().outputs:
            assert not output.error, output.error
            out.setdefault(output.request_id, []).extend(output.new_token_ids)
        if abort is not None and len(out.get(f"r{abort}", ())) > 4:
            scheduler.abort_request(f"r{abort}")
            abort = None
        if not waiting and not scheduler.has_requests():
            break
    return [out[f"r{index}"] for index in range(len(jobs))]


@pytest.mark.parametrize("join_every", [0, 3])
@pytest.mark.parametrize(
    ("mtp", "config", "params"),
    [
        (False, {"decode_fairness": False}, {}),
        (False, {"chunked_prefill": True}, {}),
        (True, {"decode_fairness": False}, {}),
        (True, {"chunked_prefill": True}, {}),
        # A logits processor keeps a request out of the shared MTP activation.
        (True, {}, {"logits_observer": lambda tokens, logits: logits}),
        (
            True,
            {
                "paged_cache_block_size": 8,
                "hot_cache_only": True,
                "hot_cache_max_size": 1 << 28,
            },
            {},
        ),
    ],
    ids=["plain", "chunked", "mtp", "mtp-chunked", "mtp-processor", "mtp-cache"],
)
def test_requests_keep_their_own_pack_through_the_scheduler(
    tmp_path, monkeypatch, steerable, mock_tokenizer, mtp, config, params, join_every
):
    """Stock and steered requests share batches, prompts and the prefix cache, join
    and leave running batches; each gives the tokens it gives alone."""
    if mtp:  # oMLX applies this patch only for a checkpoint with draft heads
        batch_generator.apply()
    unscoped, real = [], rows.scoped_packs
    monkeypatch.setattr(
        rows,
        "scoped_packs",
        lambda n: unscoped.append(n) if rows._scope.get() is None else real(n),
    )
    steerable.configure_mtp(mtp, 3)
    verify_exact(steerable)
    steerable._omlx_mtp_depth_fixed = True
    packs = [None, model_pack(tmp_path, steerable, alpha=2.0)]
    packs.append(model_pack(tmp_path, steerable, "other", writers=["ffn"], alpha=2.0))
    jobs = [(p, pack) for p in random_prompts(3, 21) for pack in packs]
    want = [greedy(steerable, *job) for job in jobs]
    assert len({tuple(tokens) for tokens in want}) == len(jobs)
    scheduler = Scheduler(
        model=steerable,
        tokenizer=mock_tokenizer,
        config=SchedulerConfig(prefill_step_size=PREFILL_STEP, **config),
    )
    assert serve(scheduler, jobs, join_every, **params) == want
    got = serve(scheduler, jobs, join_every, abort=4, **params)
    assert got[4] == want[4][: len(got[4])]
    assert got[:4] + got[5:] == want[:4] + want[5:]
    assert unscoped == []  # drafts included: they would run stock without an error
    assert steerable._omlx_steering_packs == {}


def test_rebuilt_row_caches_stay_steered(
    tmp_path, monkeypatch, steerable, mock_tokenizer
):
    """A joining request can make MTP replay the running rows into new caches."""
    batch_generator.apply()
    for name in ("_feed_batch_mains_to_standard", "_handoff_mtp_for_late_join"):
        monkeypatch.setattr(batch_generator, name, lambda *args: False)
    rebuilt = []
    real = batch_generator._rebuild_singleton_cache
    monkeypatch.setattr(
        batch_generator,
        "_rebuild_singleton_cache",
        lambda model: rebuilt.append(1) or real(model),
    )
    steerable.configure_mtp(True, 3)
    steerable._omlx_mtp_depth_fixed = True
    pack = model_pack(tmp_path, steerable, alpha=2.0)
    jobs = [(prompt, pack) for prompt in random_prompts(3, 21)]
    config = SchedulerConfig(prefill_step_size=PREFILL_STEP)
    scheduler = Scheduler(model=steerable, tokenizer=mock_tokenizer, config=config)
    got = serve(scheduler, jobs, join_every=3)
    assert rebuilt
    # The replay runs in other chunks than the prefill, so late tokens can differ.
    assert [t[:4] for t in got] == [greedy(steerable, *job)[:4] for job in jobs]


def test_failed_engine_step_forgets_the_steered_rows(
    tmp_path, steerable, mock_tokenizer
):
    scheduler = Scheduler(model=steerable, tokenizer=mock_tokenizer)
    params = SamplingParams(steering_pack=model_pack(tmp_path, steerable))
    request = Request(request_id="r", prompt=[3] * 9, sampling_params=params)
    scheduler.add_request(request)
    scheduler.step()
    assert steerable._omlx_steering_packs
    scheduler.fail_all_requests()
    assert steerable._omlx_steering_packs == {}


def test_steered_request_prefills_alone_on_this_mac(
    tmp_path, steerable, mock_tokenizer
):
    scheduler = Scheduler(model=steerable, tokenizer=mock_tokenizer)
    adapter = SimpleNamespace(captures_layers=True)
    scheduler._prefill_helper = SimpleNamespace(adapter=adapter, accepts=lambda n: True)
    params = SamplingParams(steering_pack=model_pack(tmp_path, steerable))
    request = Request(request_id="r", prompt=[3] * 9, sampling_params=params)
    scheduler.add_request(request)
    assert request.packed_prefill_excluded
    assert not scheduler._start_helper_prefill(
        request, request.prompt, None, None, None
    )
