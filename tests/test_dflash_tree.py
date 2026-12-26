"""Draft trees: growth, acceptance walk, penalty windows and the LFM3 verify."""

from __future__ import annotations

import heapq
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.sample_utils import make_logits_processors
from mlx_vlm.models import lfm3
from mlx_vlm.speculative.drafters.dflash2.config import DFlash2Config
from mlx_vlm.speculative.drafters.dflash2.dflash2 import (
    CandidateSelector,
    DFlash2DraftModel,
)

from omlx.models.vlm import VLMModelAdapter
from omlx.patches.mlx_lm_mtp import batch_generator as bg
from omlx.patches.mlx_lm_mtp import cache_rollback, lfm3_tree
from omlx.speculative import dflash as dd
from omlx.speculative.dflash import tree as trees
from omlx.speculative.dflash.drafter import DFlashDrafter

VOCAB = 64
LAYERS = ["conv", "sliding_attention", "conv", "full_attention"]


def _target(seed=0):
    config = lfm3.ModelConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=len(LAYERS),
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=VOCAB,
        layer_types=LAYERS,
        sliding_window=8,
    )
    mx.random.seed(seed)
    vlm = lfm3.Model(config)
    mx.eval(vlm.parameters())
    return vlm


def _lattice(seed, positions=15):
    mx.random.seed(seed)
    selector = CandidateSelector(
        SimpleNamespace(
            selector_top_k=16, vocab_size=VOCAB, selector_rank=8, hidden_size=32
        )
    )
    for name in ("predecessor_codebook", "successor_codebook"):
        book = getattr(selector, name)
        book.weight = mx.random.normal(book.weight.shape)
    return (
        selector,
        mx.random.normal((1, positions, 32)),
        mx.random.normal((1, positions, VOCAB)) * 3,
    )


def _reference(selector, hidden, logits, anchor, nodes):
    logits, book = np.array(logits[0]), np.array(selector.successor_codebook.weight)
    before = np.array(selector.predecessor_codebook.weight)
    projected = np.array(selector.hidden_projection(hidden)[0])
    heap, order, count = [], [], 0

    def push(parent, previous, position, score):
        nonlocal count
        if position == len(logits):
            return
        top = np.argsort(-logits[position])[:16]
        scores = logits[position][top] + book[top] @ (
            before[previous] * projected[position]
        )
        scores = scores - np.log(np.exp(scores).sum())
        for token, value in zip(top, scores):
            count += 1
            heapq.heappush(
                heap, (-(score + value), count, parent, int(token), position)
            )

    push(0, anchor, 0, 0.0)
    while len(order) < nodes:
        score, _, parent, token, position = heapq.heappop(heap)
        order.append((parent, token))
        push(len(order), token, position + 1, -score)
    return order


@pytest.mark.parametrize("seed", range(4))
def test_tree_holds_the_likeliest_paths(seed):
    selector, hidden, logits = _lattice(seed)
    grown = trees.grow(selector, hidden, logits, mx.array([5]), None)
    order = _reference(selector, hidden, logits, 5, 15)
    assert list(zip(grown.parents.tolist()[1:], grown.tokens.tolist())) == order
    small = grown.best(7)
    assert small.rows == 8
    assert list(zip(small.parents.tolist()[1:], small.tokens.tolist())) == order[:7]
    for row, (parent, _) in enumerate(order, 1):
        path = [r for r in grown.lineage[row].tolist() if r >= 0]
        assert path[-2:] == [parent, row]
        assert grown.depths[row].item() == len(path) - 1
        assert [r for r, on in enumerate(grown.seen[row].tolist()) if on] == path


def test_walk_follows_the_targets_down_one_branch():
    selector, hidden, logits = _lattice(1)
    grown = trees.grow(selector, hidden, logits, mx.array([5]), None)
    lineage = [[r for r in row if r >= 0] for row in grown.lineage.tolist()]
    path = max(lineage, key=len)
    targets = [VOCAB] * grown.rows
    for row, child in zip(path, path[1:]):
        targets[row] = grown.tokens[child - 1].item()
    walked = grown.walk(mx.array(targets)).tolist()
    assert walked == path + [-1] * (grown.rows - len(path))
    assert grown.walk(mx.array([VOCAB] * grown.rows)).tolist()[:2] == [0, -1]


def test_windows_hold_each_rows_own_history():
    selector, hidden, logits = _lattice(2)
    grown = trees.grow(selector, hidden, logits, mx.array([5]), None)
    history = [*range(30, 50), 5]
    windows = grown.windows(mx.array(history), 6).tolist()
    for row, window in enumerate(windows):
        path = [r for r in grown.lineage[row].tolist() if r > 0]
        drafted = [grown.tokens[r - 1].item() for r in path]
        assert window == (history + drafted)[-6:]


@pytest.mark.parametrize(
    "prompt, steps", [(1, 0), (5, 0), (12, 0), (12, 1), (30, 5)]
)
def test_lfm3_tree_rows_match_decoding_each_path(prompt, steps):
    cache_rollback.apply()
    model = _target().language_model
    tokens = [(7 * i) % VOCAB for i in range(prompt + steps)]

    def cached(extra=()):
        caches = model.make_cache()
        model(mx.array([tokens[:prompt]]), cache=caches)
        out = None
        for token in [*tokens[prompt:], *extra]:
            out = model(mx.array([[token]]), cache=caches)
        return caches, out

    selector, hidden, logits = _lattice(3)
    grown = trees.grow(selector, hidden, logits, mx.array([5]), None)
    caches, _ = cached()
    assert lfm3_tree.supports(caches)
    verify = mx.concatenate([mx.array([5]), grown.tokens])
    out, captured, rows = lfm3_tree.verify(model, verify, caches, grown, [0, 3])
    assert [c.shape for c in captured] == [(1, 16, 16)] * 2
    lineage = [[r for r in row if r >= 0] for row in grown.lineage.tolist()]
    for path in lineage:
        _, plain = cached(verify[mx.array(path)].tolist())
        assert mx.allclose(out[0, path[-1]], plain.logits[0, -1], atol=1e-4)

    path = max(lineage, key=len)
    rows.path = mx.array(path + [0] * (grown.rows - len(path)))
    for kept in (len(path), 1):
        caches, _ = cached()
        rows.commit(caches, kept)
        expected, _ = cached(verify[mx.array(path[:kept])].tolist())
        for token in (9, 11, 13):
            step = mx.array([[token]])
            ours, plain = (model(step, cache=c).logits for c in (caches, expected))
            assert mx.allclose(ours, plain, atol=1e-4)


def _attach_drafter(vlm):
    config = DFlash2Config.from_dict(
        {
            "model_type": "qwen3",
            "hidden_size": 16,
            "intermediate_size": 24,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 4,
            "vocab_size": VOCAB,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 512,
            "num_target_layers": len(LAYERS),
            "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
            "tie_word_embeddings": False,
            "dflash_config": {
                "block_size": 16,
                "conv_group_size": 8,
                "conv_kernel_size": 2,
                "mask_token_id": 63,
                "selector_rank": 32,
                "selector_top_k": 16,
                "target_layer_ids": [0, 3],
            },
        }
    )
    draft = DFlash2DraftModel(config)
    draft.bind(vlm)
    drafter = dd.DFlashDrafter(
        draft, block_size=9, sized_block=16, sizes_verify=True, source_path="tiny"
    )
    drafter.drafts_trees = True
    dd.attach_drafter(vlm.language_model, drafter)


@pytest.mark.parametrize(
    "penalties",
    [{}, {"repetition_penalty": 1.3, "presence_penalty": 0.4}],
    ids=["plain", "penalties"],
)
def test_tree_requests_match_plain_decode(
    monkeypatch, apply_drafter_target, penalties
):
    from test_mlx_lm_mtp_patch import generate

    prompt, limit = [(5 * i) % VOCAB for i in range(24)], 60

    def run(model):
        processors = [make_logits_processors(**penalties)] if penalties else None
        return generate(model, [prompt], [limit], processors=processors)[0][0]

    expected = run(VLMModelAdapter(_target()))
    vlm = _target()
    model = VLMModelAdapter(vlm)
    apply_drafter_target(vlm.language_model)
    _attach_drafter(vlm)

    # An untrained drafter never agrees: put the true continuation on a branch.
    accepted, grow = [], trees.grow
    committed = lfm3_tree.TreeRows.commit

    def scripted(selector, hidden, logits, anchor, chain, **kwargs):
        grown = grow(selector, hidden, logits, anchor, chain, **kwargs)
        done = sum(accepted) + 2
        ahead = expected[done : done + 5]
        nodes, parents = grown.tokens.tolist(), grown.parents.tolist()
        if len(ahead) < 5:
            return grown
        tokens = [VOCAB - 1, *ahead[:2], VOCAB - 2, *ahead[2:], *nodes[7:]]
        parents = [0, 0, 0, 2, 2, 3, 5, 6, *[0] * 8]
        lineage = np.full((16, 16), -1, np.int32)
        for row, parent in enumerate(parents):
            above = [] if row == 0 else [r for r in lineage[parent] if r >= 0]
            lineage[row, : len(above) + 1] = [*above, row]
        seen = np.array([[c in row for c in range(16)] for row in lineage.tolist()])
        return trees.DraftTree(
            mx.array(tokens, dtype=mx.int32),
            mx.array(parents, dtype=mx.int32),
            mx.array((lineage >= 0).sum(1) - 1, dtype=mx.int32),
            mx.array(lineage),
            mx.array(seen),
            chain,
        )

    def counted(self, caches, kept):
        accepted.append(kept)
        return committed(self, caches, kept)

    monkeypatch.setattr("omlx.speculative.dflash.drafter.grow", scripted)
    monkeypatch.setattr(lfm3_tree.TreeRows, "commit", counted)
    assert run(model) == expected
    assert max(accepted) > 1


def test_only_mlx_lm_penalties_take_trees():
    penalties = make_logits_processors(
        repetition_penalty=1.1, repetition_context_size=33, presence_penalty=0.5
    )
    assert bg._penalty_window(penalties) == 33
    assert bg._penalty_window(None) == 0
    assert bg._penalty_window([*penalties, lambda tokens, logits: logits]) is None


def test_sizer_takes_the_larger_tree_only_while_it_pays():
    sizer = trees.TreeSizer({7: 20.0, 15: 30.0})
    for _ in range(30):
        sizer.note(15, 12, 7)
    sizer._cycles = 1
    sizer.note(15, 12, 7)
    assert sizer.nodes == 15
    for _ in range(40):
        sizer.note(15, 3, 3)
    sizer._cycles = 1
    sizer.note(15, 3, 3)
    assert sizer.nodes == 7
    fresh = trees.TreeSizer({})
    fresh.note(15, 1, 1)
    assert fresh.nodes == 7


def test_sizer_forgets_the_cost_of_a_kernel_compile(monkeypatch):
    clock = iter([0.0, 1.0, 1.4, 1.42, 1.44])
    monkeypatch.setattr(trees.time, "perf_counter", lambda: next(clock))
    sizer = trees.TreeSizer({})
    for _ in range(5):
        sizer.begin(15)
    assert sizer.costs[15] == pytest.approx(20.0)


def test_losing_trees_hand_the_request_to_plain_decoding(
    monkeypatch, apply_drafter_target
):
    from test_mlx_lm_mtp_patch import generate

    prompt, limit = [(5 * i) % VOCAB for i in range(24)], 60
    plain = VLMModelAdapter(_target())
    expected = generate(plain, [prompt], [limit])[0][0]
    vlm = _target()
    apply_drafter_target(vlm.language_model)
    _attach_drafter(vlm)
    parked, park = [], bg._park_mtp_to_standard

    def counted(gen_batch, state):
        parked.append(state.stats.cycles)
        return park(gen_batch, state)

    monkeypatch.setattr(bg, "_park_mtp_to_standard", counted)
    monkeypatch.setattr(trees.TreeSizer, "begin", lambda self, nodes: None)
    monkeypatch.setattr(
        vlm.language_model._omlx_drafter,
        "_tree_costs",
        {7: 1e6, 15: 1e6},
    )
    assert generate(VLMModelAdapter(vlm), [prompt], [limit])[0][0] == expected
    assert parked == [trees.TreeSizer.EXIT_CYCLES]


def test_smaller_tree_drafts_a_block_of_its_own_depth():
    sizer = trees.TreeSizer({})
    state = SimpleNamespace(tree_sizer=sizer, verifies_alone=True)
    drafter = SimpleNamespace(block_size=16, _grows_tree=DFlashDrafter._grows_tree)
    blocks = []
    for sizer.nodes in trees.TREE_SIZES:
        blocks.append(DFlashDrafter._next_block(drafter, [state]))
    assert blocks == [8, 16]
