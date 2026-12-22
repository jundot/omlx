# SPDX-License-Identifier: Apache-2.0
"""Activation steering: packs, the row-masked projection and the DeepSeek-V4.1 writer hooks."""

import json

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.generate import BatchGenerator

import omlx.scheduler  # noqa: F401  (patches PromptProcessingBatch.prompt)
from omlx.patches.deepseek_v41 import decode_fused
from omlx.patches.deepseek_v41.cache import DeepseekV41Cache
from omlx.patches.deepseek_v41.dspark import proposal_hidden
from omlx.patches.deepseek_v41.language import Block
from omlx.patches.mlx_lm_mtp import batch_generator
from omlx.steering import SteeringPackError, list_packs, load_pack
from omlx.steering import rows as steering_rows
from omlx.steering.kernel import project, project_reference
from tests.test_deepseek_v41_fused_decode import (
    _dspark_build,
    _dspark_fused_build,
    _full_draft_contexts,
    build,
    verify_exact,
)

pytestmark = pytest.mark.skipif(
    mx.default_device() != mx.gpu, reason="the projection kernel is Metal-only"
)


def write_pack(root, pack_id, *, hidden, num_layers, extra_rows=0, k=2, seed=0, **meta):
    rng = np.random.default_rng(seed)
    dirs = np.zeros((num_layers + extra_rows, k, hidden), np.float32)
    for layer in range(dirs.shape[0]):
        q, _ = np.linalg.qr(rng.normal(size=(hidden, k)))
        dirs[layer] = q.T
    folder = root / pack_id
    folder.mkdir(parents=True)
    mx.save_safetensors(
        str(folder / "directions.safetensors"), {"directions": mx.array(dirs)}
    )
    payload = {
        "name": f"pack {pack_id}",
        "model_type": "deepseek_v41",
        "hidden_size": hidden,
        "num_layers": num_layers,
        "layers": [f"0-{num_layers - 1}"],
        "alpha": 1.0,
    }
    payload.update(meta)
    (folder / "pack.json").write_text(json.dumps(payload))
    return folder


def model_pack(root, model, pack_id="steer", **meta):
    c = model._config
    write_pack(
        root,
        pack_id,
        hidden=c.dim,
        num_layers=c.n_layers,
        extra_rows=c.n_mtp_layers,
        **meta,
    )
    return load_pack(root, pack_id)


def test_kernel_matches_reference_and_copies_alpha_zero_rows():
    rng = np.random.default_rng(1)
    y = mx.array(rng.normal(size=(3, 5, 256)).astype(np.float32)).astype(mx.bfloat16)
    dirs = []
    for k in (2, 0, 3):
        if not k:
            dirs.append(None)
            continue
        q, _ = np.linalg.qr(rng.normal(size=(256, k)))
        dirs.append(mx.array(q.T.astype(np.float32)))
    alphas = [1.25, 0.0, 0.5]
    out = project(y, dirs, alphas)
    ref = project_reference(y, dirs, alphas)
    assert mx.array_equal(out[1], y[1]).item()
    diff = mx.abs(out.astype(mx.float32) - ref.astype(mx.float32)).max().item()
    assert diff <= 2**-6 * mx.abs(ref.astype(mx.float32)).max().item()
    assert mx.array_equal(project(y, [None] * 3, alphas), y).item()


def test_packs_load_and_reject_broken_directions(tmp_path):
    write_pack(
        tmp_path,
        "good",
        hidden=8,
        num_layers=4,
        layers=["1-2"],
        alpha={"default": 1.0, "2": 0.5},
    )
    pack = load_pack(tmp_path, "good")
    assert (
        pack.layers == {1, 2} and pack.alpha_for(2) == 0.5 and pack.alpha_for(1) == 1.0
    )
    assert pack.direction(0, "attn") is None and pack.direction(1, "attn").shape == (
        2,
        8,
    )
    assert load_pack(tmp_path, "good") is pack
    assert pack.model_error("deepseek_v41", 8, 4, 0) is None
    assert "hidden size" in pack.model_error("deepseek_v41", 16, 4, 0)
    assert "qwen" in pack.model_error("qwen3_5", 8, 4, 0)

    folder = write_pack(tmp_path, "skewed", hidden=8, num_layers=2)
    dirs = mx.load(str(folder / "directions.safetensors"))["directions"]
    mx.save_safetensors(
        str(folder / "directions.safetensors"), {"directions": dirs * 2}
    )
    with pytest.raises(SteeringPackError, match="unit norm at layers 0-1"):
        load_pack(tmp_path, "skewed")

    folder = write_pack(tmp_path, "gap", hidden=8, num_layers=3, layers=[0, 1, 2])
    dirs = np.array(mx.load(str(folder / "directions.safetensors"))["directions"])
    dirs[1] = 0
    mx.save_safetensors(
        str(folder / "directions.safetensors"), {"directions": mx.array(dirs)}
    )
    with pytest.raises(SteeringPackError, match="without directions: 1"):
        load_pack(tmp_path, "gap")

    with pytest.raises(SteeringPackError, match="not found"):
        load_pack(tmp_path, "missing")
    with pytest.raises(SteeringPackError, match="invalid"):
        load_pack(tmp_path, "../good")
    listed = {item["id"]: item for item in list_packs(tmp_path)}
    assert listed["good"]["error"] is None and listed["good"]["name"] == "pack good"
    assert "unit norm" in listed["skewed"]["error"]


def test_mixed_scope_with_another_row_count_is_ambiguous():
    a, b = object(), object()
    with steering_rows.scope((a, None)):
        assert steering_rows.resolve(2) == (a, None)
        assert steering_rows.resolve(3, draft=True) is None
        with pytest.raises(steering_rows.AmbiguousRowsError):
            steering_rows.resolve(3)
    with steering_rows.scope((b, b)):
        assert steering_rows.resolve(5) == (b,) * 5
    with steering_rows.scope((None, None)):
        assert steering_rows.resolve(2) is None


@pytest.fixture
def recorded(monkeypatch):
    """Every writer output as it enters the streams, with the rows it was written for."""
    calls = []
    real = Block.write

    def write(self, x, writer):
        out = real(self, x, writer)
        calls.append((self.attn._layer, writer, steering_rows.active(), out))
        return out

    monkeypatch.setattr(Block, "write", write)
    return calls


def assert_steered(calls, pack, n_layers):
    """Every write of every layer was made, and steered rows carry no direction component."""
    seen = set()
    for layer, writer, packs, out in calls:
        seen.add((layer, writer))
        if packs is None:
            continue
        rows = out.reshape(len(packs), -1, out.shape[-1]).astype(mx.float32)
        for row, p in zip(rows, packs):
            if p is not pack:
                continue
            r = p.direction(layer, writer)
            ratio = mx.abs(row @ r.T).max() / mx.abs(row).max()
            assert ratio.item() < 2e-2, (layer, writer, ratio.item())
    assert seen == {(i, w) for i in range(n_layers) for w in ("attn", "ffn")}


def prefill(model, prompts):
    caches = []
    for prompt in prompts:
        cache = model.make_cache()
        mx.eval(model(mx.array([prompt[:-1]]), cache=cache))
        caches.append(cache)
    return caches


def merged(caches):
    return [
        DeepseekV41Cache.merge([rc[i] for rc in caches]) for i in range(len(caches[0]))
    ]


def test_steered_prefill_and_decode_paths(tmp_path, recorded):
    model = verify_exact(build())
    c = model._config
    pack = model_pack(tmp_path, model)
    zero = model_pack(tmp_path, model, "zero", alpha=0.0)
    prompts = [[3, 4, 5, 6, 7, 8, 9, 10], [11, 12, 13, 14, 15, 16, 17]]

    stock = prefill(model, prompts)
    with steering_rows.scope((zero,)):
        assert all(
            mx.array_equal(a.state[0][1], b.state[0][1]).item()
            for a, b in zip(prefill(model, prompts)[0], stock[0])
        )
    recorded.clear()
    with steering_rows.scope((pack,)):
        steered = prefill(model, prompts)
    assert_steered(recorded, pack, c.n_layers)

    tokens = mx.array([[p[-1]] for p in prompts])
    plain = model(tokens, cache=merged(prefill(model, prompts)))
    with steering_rows.scope((zero, zero)):
        assert mx.array_equal(
            model(tokens, cache=merged(prefill(model, prompts))), plain
        ).item()

    # A mixed batch: the stock row keeps its values, the steered row is steered on the
    # batched path and matches the same request decoded alone.
    recorded.clear()
    with steering_rows.scope((None, pack)):
        mixed = model(tokens, cache=merged([stock[0], steered[1]]))
    assert_steered(recorded, pack, c.n_layers)
    assert mx.array_equal(mixed[0], plain[0]).item()
    with steering_rows.scope((pack,)):
        alone = model(tokens[1:], cache=prefill_one(model, prompts[1], pack))
    assert mx.array_equal(mixed[1], alone[0]).item()


def prefill_one(model, prompt, pack, step=None):
    cache, body = model.make_cache(), prompt[:-1]
    step = step or len(body)
    with steering_rows.scope((pack,)):
        for s in range(0, len(body), step):
            mx.eval(model(mx.array([body[s : s + step]]), cache=cache))
    return cache


def test_verify_rows_together_steer_each_request(tmp_path, recorded):
    model = verify_exact(_dspark_build())
    pack = model_pack(tmp_path, model)
    rng = np.random.default_rng(3)
    prompts = [rng.integers(3, 60, 11).tolist(), rng.integers(3, 60, 7).tolist()]
    blocks = mx.array([rng.integers(3, 60, 3).tolist() for _ in prompts])

    stock_logits, _, _ = model.mtp_verify_rows(blocks, prefill(model, prompts))
    caches = [prefill(model, prompts[:1])[0], prefill_one(model, prompts[1], pack)]
    recorded.clear()
    with steering_rows.scope((None, pack)):
        logits, _, _ = model.mtp_verify_rows(blocks, caches)
    assert_steered(recorded, pack, model._config.n_layers)
    assert mx.array_equal(logits[0], stock_logits[0]).item()
    assert not mx.array_equal(logits[1], stock_logits[1]).item()


def greedy_alone(model, prompt, pack, steps):
    # The generator prefills prompt[:-1] in steps of 4; other chunks round differently.
    cache = prefill_one(model, prompt, pack, step=4)
    ids, out = mx.array([prompt[-1:]]), []
    with steering_rows.scope((pack,)):
        for _ in range(steps):
            token = int(mx.argmax(model(ids, cache=cache)[0, -1]).item())
            out.append(token)
            ids = mx.array([[token]])
    return out


def test_mtp_generation_keeps_each_request_on_its_own_pack(tmp_path, monkeypatch):
    """A stock and a steered request decode with DSpark in one batch generator; each
    reproduces its own greedy decoding, and the steered one differs from stock."""
    batch_generator.apply()
    model = _dspark_build()
    model.configure_mtp(True, 3)
    model._omlx_mtp_depth_fixed = True
    pack = model_pack(tmp_path, model, alpha=4.0)
    prompts = [[3 + j for j in range(9)], [12 + j for j in range(9)]]
    expected = [
        greedy_alone(model, prompts[0], None, 8),
        greedy_alone(model, prompts[1], pack, 8),
    ]
    assert expected[1] != greedy_alone(model, prompts[1], None, 8)
    together, drafted = [], []
    real_verify, real_draft = type(model).mtp_verify_rows, steering_rows.project_draft

    def verify(self, inputs, row_caches):
        together.append(steering_rows.resolve(inputs.shape[0]))
        return real_verify(self, inputs, row_caches)

    def draft(y, packs, stage, writer):
        drafted.append(packs)
        return real_draft(y, packs, stage, writer)

    monkeypatch.setattr(type(model), "mtp_verify_rows", verify)
    monkeypatch.setattr(steering_rows, "project_draft", draft)
    generator = BatchGenerator(
        model,
        max_tokens=8,
        prefill_step_size=4,
        prefill_batch_size=2,
        sampler=lambda logits: mx.argmax(logits, -1),
    )
    result = {}
    try:
        uids = generator.insert(prompts)
        steering_rows.bind(model, uids[1], pack)
        for _ in range(96):
            _, responses = generator.next()
            for response in responses:
                result.setdefault(response.uid, []).append(response.token)
            if all(len(result.get(uid, [])) >= 8 for uid in uids):
                break
    finally:
        generator.close()
        steering_rows.release_model(model)
    assert (None, pack) in together, "the two requests must verify in one forward"
    assert any(packs is not None and pack in packs for packs in drafted)
    for uid, want in zip(uids, expected):
        assert result[uid][:8] == want


def test_fused_dspark_drafts_steer_each_request(tmp_path, monkeypatch):
    model = _dspark_fused_build()
    pack = model_pack(tmp_path, model)
    caches = _full_draft_contexts(model, 2)
    anchors = mx.array([[5], [9]])
    stages = range(len(model.mtp))
    fused, writes = [], []
    real_block, real_draft = decode_fused.draft_block_nb, steering_rows.project_draft

    def block(*args):
        fused.append(args[-1])
        return real_block(*args)

    def draft(y, packs, stage, writer):
        out = real_draft(y, packs, stage, writer)
        writes.append((stage, writer, packs, out))
        return out

    monkeypatch.setattr(decode_fused, "draft_block_nb", block)
    monkeypatch.setattr(steering_rows, "project_draft", draft)

    def drafts(rows):
        with steering_rows.scope(rows):
            return proposal_hidden(model, anchors, [[cache[s] for cache in caches] for s in stages])

    stock, steered = drafts((None, None)), drafts((pack, pack))
    writes.clear()
    mixed = drafts((None, pack))
    assert fused == list(stages) * 3
    assert {(stage, writer) for stage, writer, _, _ in writes} == {
        (s, w) for s in stages for w in ("attn", "ffn")
    }
    for stage, writer, packs, out in writes:
        row = out[1].astype(mx.float32)
        r = packs[1].draft_direction(stage, writer)
        assert (mx.abs(row @ r.T).max() / mx.abs(row).max()).item() < 2e-2, (stage, writer)
    assert mx.array_equal(mixed[0], stock[0]).item()
    assert mx.array_equal(mixed[1], steered[1]).item()
    assert not mx.array_equal(steered[1], stock[1]).item()

