"""Batched DFlash drafter: ring context, batched forward oracle, scheduler hooks."""

from __future__ import annotations

import gc
import json
import weakref
import zipfile
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_vlm.speculative.drafters.dflash2.config import DFlash2Config
from mlx_vlm.speculative.drafters.dflash2.dflash2 import DFlash2DraftModel
from mlx_vlm.speculative.drafters.dspark.config import DSparkConfig
from mlx_vlm.speculative.drafters.dspark.dspark import DSparkDraftModel
from mlx_vlm.speculative.drafters.laguna_dflash import (
    LagunaDFlashDraftModel,
)
from mlx_vlm.speculative.drafters.laguna_dflash import (
    ModelConfig as LagunaDFlashConfig,
)
from mlx_vlm.speculative.drafters.muse_glimmer_assistant import (
    ModelConfig as MuseAssistantConfig,
)
from mlx_vlm.speculative.drafters.muse_glimmer_assistant import (
    MuseGlimmerAssistantDraftModel,
)
from mlx_vlm.speculative.drafters.qwen3_dflash.config import (
    DFlashConfig as V1DFlashConfig,
)
from mlx_vlm.speculative.drafters.qwen3_dflash.dflash import DFlashDraftModel

from omlx.model_settings import ModelSettings
from omlx.request import Request, RequestStatus, SamplingParams
from omlx.scheduler import Scheduler
from omlx.speculative import dflash as dd
from omlx.speculative.dflash import drafter, kernels, selection, variants, vocabulary
from omlx.utils import gpu_timing
from omlx.utils.sampling import make_sampler

VOCAB = 64
HIDDEN = 32
TARGET_LAYERS = 6
TARGET_LAYER_IDS = [1, 3, 5]
WINDOW = 12
BLOCK = 4


def _tiny_params(**overrides):
    params = {
        "model_type": "qwen3",
        "hidden_size": HIDDEN,
        "intermediate_size": 48,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "vocab_size": VOCAB,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 4096,
        "num_target_layers": TARGET_LAYERS,
        "sliding_window": WINDOW,
        "layer_types": ["sliding_attention", "sliding_attention"],
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        "tie_word_embeddings": False,
        "dflash_config": {
            "block_size": BLOCK,
            "conv_group_size": 8,
            "conv_kernel_size": 2,
            "mask_token_id": VOCAB - 1,
            "selector_rank": 8,
            "selector_top_k": 4,
            "target_layer_ids": TARGET_LAYER_IDS,
        },
    }
    params.update(overrides)
    return params


def _tiny_config(**overrides):
    return DFlash2Config.from_dict(_tiny_params(**overrides))


def test_dflash2_num_target_layers_derives_from_target_ids():
    params = _tiny_params()
    del params["num_target_layers"]
    params["dflash_config"]["target_layer_ids"] = [30, 33, 40]
    assert DFlash2Config.from_dict(params).num_target_layers == 41


def _tiny_target():
    embed = nn.Embedding(VOCAB, HIDDEN)
    lm_head = nn.Linear(HIDDEN, VOCAB, bias=False)
    language = SimpleNamespace(
        config={
            "text_config": {
                "hidden_size": HIDDEN,
                "num_hidden_layers": TARGET_LAYERS,
                "vocab_size": VOCAB,
            }
        },
        model=SimpleNamespace(layers=[object()] * TARGET_LAYERS, embed_tokens=embed),
        lm_head=lm_head,
        rollback_speculative_cache=lambda *args, **kwargs: None,
    )
    mx.eval(embed.parameters(), lm_head.parameters())
    return SimpleNamespace(language_model=language)


def _tiny_drafter(seed=0):
    mx.random.seed(seed)
    model = DFlash2DraftModel(_tiny_config())
    # Random weights in float32 so both forwards share tight numerics.
    params = {
        key: mx.random.normal(value.shape) * 0.2
        for key, value in nn.utils.tree_flatten(model.parameters())
    }
    model.load_weights(list(params.items()), strict=False)
    model.bind(_tiny_target())
    mx.eval(model.parameters())
    return dd.DFlashDrafter(model, block_size=BLOCK, source_path="tiny")


def _tiny_laguna_drafter(seed=0):
    """Fused QKV, per-head output gate, causal block, per-capture norms."""
    config = LagunaDFlashConfig.from_dict(
        {
            "model_type": "laguna",
            "hidden_size": HIDDEN,
            "intermediate_size": 48,
            "num_hidden_layers": len(TARGET_LAYER_IDS),
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "vocab_size": VOCAB,
            "draft_vocab_size": VOCAB,
            "max_position_embeddings": 4096,
            "rope_theta": 10000.0,
            "layer_types": ["sliding_attention"] * len(TARGET_LAYER_IDS),
            "sliding_window": WINDOW,
            "gating": "per-head",
            "eagle_aux_hidden_state_layer_ids": [i + 1 for i in TARGET_LAYER_IDS],
            "dflash_config": {
                "block_size": BLOCK,
                "mask_token_id": VOCAB - 1,
                "target_layer_ids": TARGET_LAYER_IDS,
                "num_target_layers": TARGET_LAYERS,
                "causal": True,
            },
        }
    )
    mx.random.seed(seed)
    model = LagunaDFlashDraftModel(config)
    params = {
        key: mx.random.normal(value.shape) * 0.2
        for key, value in nn.utils.tree_flatten(model.parameters())
    }
    model.load_weights(list(params.items()), strict=False)
    target = _tiny_target()
    target.language_model.config = {
        "num_hidden_layers": TARGET_LAYERS,
        "vocab_size": VOCAB,
    }
    model.bind(target)
    mx.eval(model.parameters())
    return dd.DFlashDrafter(model, block_size=BLOCK, source_path="tiny")


def _tiny_muse_drafter(seed=0):
    """Encoder-held context projection, plain q/k/v projections."""
    config = MuseAssistantConfig.from_dict(
        {
            "hidden_size": HIDDEN,
            "intermediate_size": 48,
            "num_hidden_layers": len(TARGET_LAYER_IDS),
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "max_position_embeddings": 4096,
            "sliding_window": WINDOW,
            "block_size": BLOCK,
            "mask_token_id": VOCAB - 1,
            "target_layer_ids": TARGET_LAYER_IDS,
            "num_target_layers": TARGET_LAYERS,
            "vocab_size": VOCAB,
        }
    )
    mx.random.seed(seed)
    model = MuseGlimmerAssistantDraftModel(config)
    params = {
        key: mx.random.normal(value.shape) * 0.2
        for key, value in nn.utils.tree_flatten(model.parameters())
    }
    model.load_weights(list(params.items()), strict=False)
    target = _tiny_target()
    target.language_model.config = SimpleNamespace(
        model_type="muse_glimmer_text",
        hidden_size=HIDDEN,
        num_hidden_layers=TARGET_LAYERS,
        vocab_size=VOCAB,
    )
    model.bind(target)
    mx.eval(model.parameters())
    return dd.DFlashDrafter(model, block_size=BLOCK, source_path="tiny")


def _tiny_dspark_drafter(seed=0):
    """Anchor-slot block layout and Markov-corrected proposals."""
    config = DSparkConfig.from_dict(
        {
            "model_type": "qwen3",
            "hidden_size": HIDDEN,
            "intermediate_size": 48,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "vocab_size": VOCAB,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 4096,
            "num_target_layers": TARGET_LAYERS,
            "sliding_window": WINDOW,
            "layer_types": ["sliding_attention", "sliding_attention"],
            "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
            "tie_word_embeddings": False,
            # DSpark checkpoints count proposals; the verify block adds the anchor.
            "block_size": BLOCK - 1,
            "dflash_config": {
                "markov_rank": 8,
                "mask_token_id": VOCAB - 1,
                "projector_type": "dspark",
                "target_layer_ids": TARGET_LAYER_IDS,
            },
        }
    )
    mx.random.seed(seed)
    model = DSparkDraftModel(config)
    params = {
        key: mx.random.normal(value.shape) * 0.2
        for key, value in nn.utils.tree_flatten(model.parameters())
    }
    model.load_weights(list(params.items()), strict=False)
    model.bind(_tiny_target())
    mx.eval(model.parameters())
    return dd.DFlashDrafter(model, block_size=BLOCK, source_path="tiny")


def test_load_rejects_a_reduced_draft_vocabulary(monkeypatch):
    from omlx.speculative import dflash

    model = SimpleNamespace(d2t=mx.zeros((8,), dtype=mx.int32))
    monkeypatch.setattr(dflash, "load_drafter", lambda *a, **k: (model, "dflash"))
    with pytest.raises(ValueError, match="reduced vocabulary"):
        dflash.load_dflash_drafter("draft", _tiny_target())


def test_qwen4_causal_dflash2_reads_only_its_sliding_window(tmp_path, monkeypatch):
    config = _tiny_params(architectures=["DFlash2DraftModel"])
    config["dflash_config"]["target_layer_ids"] = [1, 3]
    model = DFlash2DraftModel(DFlash2Config.from_dict(config))
    mx.save_safetensors(
        str(tmp_path / "model.safetensors"),
        dict(nn.utils.tree_flatten(model.parameters())),
    )
    config.update(num_target_layers=None, is_causal=True)
    (tmp_path / "config.json").write_text(json.dumps(config))
    target = _tiny_target()
    target.language_model.model_type = "qwen4_moe_text"
    draft = dd.load_dflash_drafter(str(tmp_path), target, window_size=3)
    assert draft.model.config.num_target_layers == TARGET_LAYERS

    masks = []
    attention = mx.fast.scaled_dot_product_attention

    def record(*args, mask, **kwargs):
        masks.append(mask[0, 0].tolist())
        return attention(*args, mask=mask, **kwargs)

    monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", record)
    state = SimpleNamespace(uid=0, depth=3)
    hidden = [mx.zeros((1, 2, HIDDEN)) for _ in range(2)]
    draft.draft([(None, state, hidden, mx.array([9]), None)])
    assert [[i for i, valid in enumerate(row) if valid] for row in masks[0]] == [
        [0, 1, 6],
        [1, 6, 7],
        [6, 7, 8],
        [7, 8, 9],
    ]
    with pytest.raises(ValueError, match="num_target_layers"):
        DFlash2Config.from_dict(config)


def test_causal_dflash2_config_loads_for_any_target():
    assert DFlash2Config.from_dict(_tiny_params(is_causal=True)).is_causal


def _captured(n, seed):
    mx.random.seed(seed)
    return [mx.random.normal((1, n, HIDDEN)) for _ in TARGET_LAYER_IDS]


def _run_cycles(drafter, plan, cycle_offset=0):
    """plan: per cycle, {uid: (segment_len, anchor)}; returns proposals per cycle."""
    outputs = []
    for cycle, rows in enumerate(plan, start=cycle_offset):
        jobs = []
        states = []
        for uid, (n, anchor) in rows.items():
            state = SimpleNamespace(
                uid=uid, drafts=None, draft_lps=None, draft_accept_lps=None
            )
            committed = mx.array([anchor], dtype=mx.uint32)
            jobs.append(
                (
                    None,
                    state,
                    _captured(n, seed=1000 * cycle + uid * 7 + n),
                    committed,
                    None,
                )
            )
            states.append((uid, state))
        drafter.draft(jobs)
        outputs.append({uid: state.drafts.tolist() for uid, state in states})
    return outputs


@pytest.mark.parametrize(
    "make_drafter, window",
    [
        (_tiny_drafter, 1),
        (_tiny_drafter, WINDOW),
        (_tiny_laguna_drafter, WINDOW),
        (_tiny_muse_drafter, WINDOW),
        (_tiny_dspark_drafter, WINDOW),
    ],
)
def test_batched_forward_matches_rows_drafted_alone(make_drafter, window):
    """Padding, masks, vector RoPE offsets and ring writes must not leak across rows."""
    plan = [
        {0: (5, 3), 1: (1, 9)},
        {0: (2, 11), 1: (3, 4), 2: (7, 5)},
        {0: (4, 8), 1: (1, 1), 2: (2, 6)},
        {0: (6, 2), 2: (5, 7)},
        {0: (3, 12), 2: (9, 13)},
    ]
    expected = [{} for _ in plan]
    for uid in (0, 1, 2):
        alone = make_drafter()
        alone._window_size = window
        solo_plan = [{uid: rows[uid]} if uid in rows else {} for rows in plan]
        for cycle, rows in enumerate(solo_plan):
            if rows:
                expected[cycle].update(
                    _run_cycles(alone, [rows], cycle_offset=cycle)[0]
                )

    batched = make_drafter()
    batched._window_size = window
    got = _run_cycles(batched, plan)
    assert got == expected
    # The ring saw every context token, including the ones that fell out of
    # the window on the long segments.
    assert batched.context_length(0) == sum(rows[0][0] for rows in plan if 0 in rows)
    assert batched.context_length(2) == sum(rows[2][0] for rows in plan if 2 in rows)


def test_batched_forward_normalizes_the_sliced_hidden(monkeypatch):
    drafter = _tiny_drafter(seed=5)
    norm, shapes = drafter.model.norm, []

    def spy(hidden):
        shapes.append(hidden.shape)
        return norm(hidden)

    monkeypatch.setattr(drafter.model, "norm", spy)
    _run_cycles(drafter, [{0: (5, 2), 1: (4, 3)}])
    assert shapes == [(2, BLOCK - 1, HIDDEN)]


def test_predraft_adopt_matches_drafting_committed_rows():
    """A predraft over every verify row equals drafting the committed rows, and
    a discarded one leaves the ring as it was, across ring wrap-around."""

    def cycle(drafter, uid, captured, count, anchor, mode):
        state = SimpleNamespace(
            uid=uid, drafts=None, draft_lps=None, draft_accept_lps=None
        )
        if mode == "plain":
            committed = mx.array([anchor], dtype=mx.uint32)
            drafter.draft(
                [(None, state, [c[:, :count] for c in captured], committed, None)]
            )
        else:
            assert drafter.predraft(
                None, state, captured, mx.array([count - 1]) + 1, mx.array([anchor])
            )
            if mode == "adopt":
                drafter.adopt_predraft(state, count)
            else:
                drafter.discard_predraft()
                committed = mx.array([anchor], dtype=mx.uint32)
                drafter.draft(
                    [(None, state, [c[:, :count] for c in captured], committed, None)]
                )
        return state.drafts.tolist()

    counts = [2, 4, 1, 4, 3, 2, 4, 1]
    for mode in ("adopt", "discard"):
        plain, other = _tiny_drafter(), _tiny_drafter()
        for d in (plain, other):
            d.seed(0, _captured(WINDOW - 3, seed=77))
            d.draft(
                [
                    (
                        None,
                        SimpleNamespace(
                            uid=0, drafts=None, draft_lps=None, draft_accept_lps=None
                        ),
                        [],
                        mx.array([2], dtype=mx.uint32),
                        None,
                    )
                ]
            )
        for step, count in enumerate(counts):
            captured = _captured(BLOCK, seed=500 + step)
            expected = cycle(plain, 0, captured, count, step + 3, "plain")
            assert cycle(other, 0, captured, count, step + 3, mode) == expected
        assert other.context_length(0) == plain.context_length(0)


def test_pending_captures_stay_within_the_window():
    """Decode steps with drafting off keep only the attended rows, at their positions."""
    kept, tail = _tiny_drafter(), _tiny_drafter()
    rows = _captured(30, seed=9)
    for j in range(30):
        kept.observe([0], [layer[:, j : j + 1] for layer in rows])
    assert sum(p.shape[1] for p in kept._rows[0].pending) == kept.ring_slots
    tail._row(0).fed = 30 - tail.ring_slots
    tail.seed(0, [layer[:, 30 - tail.ring_slots :] for layer in rows])
    drafts = []
    for drafter in (kept, tail):
        state = SimpleNamespace(
            uid=0, drafts=None, draft_lps=None, draft_accept_lps=None
        )
        drafter.draft([(None, state, [], mx.array([5], dtype=mx.uint32), None)])
        drafts.append(state.drafts.tolist())
    assert drafts[0] == drafts[1]
    assert kept.context_length(0) == tail.context_length(0) == 30


def test_causal_dflash2_grows_short_ring_and_rejoins_a_full_batch():
    single, reference = _tiny_drafter(), _tiny_drafter()
    for drafter in (single, reference):
        drafter.causal = drafter.query_windows = True
        drafter._window_size = 300

    plan = [{0: (125, 2)}, {0: (7, 3)}, {0: (8, 4), 1: (3, 5)}, {0: (170, 6)}]
    for cycle, jobs in enumerate(plan):
        expected = _run_cycles(reference, [{**jobs, 2: (1, 9)}], cycle)[0]
        actual = _run_cycles(single, [jobs], cycle)[0]
        assert actual == {uid: expected[uid] for uid in jobs}
        if cycle == 0:
            assert single._cohort.pos.shape == (1, 128)
            state = SimpleNamespace(uid=0)
            assert single.predraft(
                None, state, _captured(7, seed=5), mx.array([1]), mx.array([3])
            )
            single.discard_predraft()
            assert single._cohort.pos[0, 125:132].tolist() == [-1] * 7
        elif cycle == 1:
            assert single._cohort.pos[0, :132].tolist() == list(range(132))
        else:
            assert single._cohort.pos[0].tolist() == reference._cohort.pos[0].tolist()


def test_detach_releases_target_while_drafter_is_still_held():
    class Language(SimpleNamespace):
        def speculative_argmax_from_hidden(self, hidden):
            return mx.argmax(self.lm_head(hidden), axis=-1)

    target = _tiny_target()
    target.language_model = Language(**vars(target.language_model))
    model = DFlash2DraftModel(_tiny_config()).bind(target)
    drafter = dd.DFlashDrafter(model, block_size=BLOCK, source_path="tiny")
    host = SimpleNamespace(_omlx_drafter=drafter, _omlx_mtp_decode_enabled=True)
    target_ref = weakref.ref(target.language_model)
    del target

    assert dd.detach_drafter(host) is drafter
    gc.collect()

    assert target_ref() is None


def test_detach_drops_the_draft_vocabulary():
    target = _tiny_target()
    model = DFlash2DraftModel(_tiny_config()).bind(target)
    vocab = SimpleNamespace(head=target.language_model.lm_head)
    drafter = dd.DFlashDrafter(
        model, block_size=BLOCK, source_path="tiny", vocabulary=vocab
    )
    host = SimpleNamespace(_omlx_drafter=drafter, _omlx_mtp_decode_enabled=True)

    dd.detach_drafter(host)

    assert drafter.vocabulary is None


def test_release_detaches_rows_and_new_cohort_reuses_ring():
    drafter = _tiny_drafter()
    _run_cycles(drafter, [{0: (3, 1), 1: (2, 2)}])
    assert drafter._cohort is not None and drafter._cohort.uids == (0, 1)
    drafter.release([1])
    assert drafter._cohort is None
    assert drafter._rows[0].keys is not None
    _run_cycles(drafter, [{0: (1, 3), 5: (2, 4)}])
    assert drafter._cohort.uids == (0, 5)
    assert drafter.context_length(0) == 4 and drafter.context_length(5) == 2


def test_prefill_seed_binds_to_uid_and_window_slicing():
    drafter = _tiny_drafter()
    drafter.seed_request("req", _captured(3, seed=1))
    drafter.bind_uid("req", 7)
    assert drafter._request_seeds == {}
    assert len(drafter._rows[7].pending) == 1
    drafter.release_request("req")

    scheduler = SimpleNamespace(model=SimpleNamespace(_omlx_drafter=drafter))
    request = SimpleNamespace(prompt_token_ids=list(range(30)), request_id="r")
    kwargs = {}
    # Chunk [0, 10) ends before the last WINDOW=12 tokens: nothing to capture.
    assert (
        Scheduler._dflash_prefill_capture(
            scheduler, request, scheduler.model, 0, 10, kwargs
        )
        is None
    )
    assert "capture_layer_ids" not in kwargs
    # Chunk [10, 25) overlaps the window starting at 30 - 12 = 18.
    keep = Scheduler._dflash_prefill_capture(
        scheduler, request, scheduler.model, 10, 15, kwargs
    )
    assert keep == 8
    assert kwargs["capture_layer_ids"] == TARGET_LAYER_IDS
    # A wrapped prefill model (ANE, specprefill) cannot capture.
    assert (
        Scheduler._dflash_prefill_capture(scheduler, request, object(), 10, 15, {})
        is None
    )

    output = SimpleNamespace(hidden_states=_captured(15, seed=2))
    Scheduler._dflash_seed_prefill(scheduler, request, output, keep, 10 + keep)
    assert drafter._request_seeds["r"][0].shape == (
        1,
        7,
        HIDDEN * len(TARGET_LAYER_IDS),
    )
    assert drafter._request_starts["r"] == 18


def _draft_one(drafter, uid, captured, anchor):
    state = SimpleNamespace(uid=uid, drafts=None, draft_lps=None, draft_accept_lps=None)
    drafter.draft([(None, state, captured, mx.array([anchor], dtype=mx.uint32), None)])
    return state.drafts.tolist()


def test_prefix_hit_restores_context_kept_from_finished_request():
    """Cached tokens never reach the drafter; their projected context comes
    from a finished request with the same tokens and drafts like the raw one."""
    raw = _captured(12, seed=3)
    rows = lambda lo, hi: [layer[:, lo:hi] for layer in raw]  # noqa: E731
    tokens = list(range(50, 70))

    drafter = _tiny_drafter()
    drafter.seed_request("a", rows(0, 10), position=0)
    drafter.bind_uid("a", 1)
    _draft_one(drafter, 1, rows(10, 11), 5)
    drafter.release([1])
    drafter.release_request("a", tokens)

    # Other prefixes, or a hit past the kept rows, restore nothing.
    assert drafter.prepare_request("x", [0] * 9, 9) == 0
    assert drafter.prepare_request("y", tokens, 12) == 0

    scheduler = SimpleNamespace(model=SimpleNamespace(_omlx_drafter=drafter))
    request = Request("b", tokens[:9] + [1, 2, 3], SamplingParams())
    request.prompt_token_ids = request.prompt
    # The first chunk starts at the 9 cached tokens, inside the window.
    Scheduler._dflash_prefill_capture(
        scheduler, request, scheduler.model, 9, 2, {}, first_chunk=True
    )
    restored, start = drafter._request_restored["b"]
    assert (start, restored.shape[1]) == (0, 9)
    drafter.seed_request("b", rows(9, 11), position=9)
    drafter.bind_uid("b", 2)
    assert drafter._rows[2].end == 11
    restored_drafts = _draft_one(drafter, 2, rows(11, 12), 7)

    reference = _tiny_drafter()
    reference.seed(9, rows(0, 11))
    assert restored_drafts == _draft_one(reference, 9, rows(11, 12), 7)


def test_cache_bypass_discards_drafter_context(mock_model, mock_tokenizer):
    drafter = _tiny_drafter()
    mock_model._omlx_drafter = drafter
    scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
    tokens = list(range(6))
    try:
        request = Request("a", tokens, SamplingParams(), bypass_prefix_cache=True)
        request.prompt_token_ids = tokens
        scheduler.running["a"] = request
        drafter.bind_uid("a", 0)
        row = drafter._row(0)
        row.history, row.history_end = [mx.zeros((1, 6, HIDDEN))], 6
        scheduler._cleanup_finished({"a"})
        assert drafter.prepare_request("next", tokens, 3) == 0
    finally:
        scheduler.shutdown()


def test_image_chat_restores_context_only_for_its_own_images(
    mock_model, mock_tokenizer
):
    drafter = _tiny_drafter()
    mock_model._omlx_drafter = drafter
    scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
    tokens = list(range(12))

    def request(request_id, *ranges):
        request = Request(request_id, tokens, SamplingParams())
        request.prompt_token_ids = tokens
        if ranges:
            request.vlm_cache_key_start, _ = ranges[0]
            _, request.vlm_image_hash = ranges[-1]
            request.vlm_cache_key_ranges = list(ranges)
        return request

    def restored_rows(request, cached):
        scheduler._dflash_prepare_request(request, cached)
        restored = drafter._request_restored.get(request.request_id)
        return 0 if restored is None else restored[0].shape[1]

    try:
        scheduler.running["a"] = request("a", (2, "cat"), (6, "cat+dog"))
        drafter.bind_uid("a", 0)
        row = drafter._row(0)
        row.history, row.history_end = [mx.zeros((1, 10, HIDDEN))], 10
        scheduler._cleanup_finished({"a"})

        same = request("same", (2, "cat"), (6, "cat+dog"), (11, "cat+dog+owl"))
        assert restored_rows(same, 9) == 9
        assert restored_rows(request("first", (2, "fox"), (6, "fox+dog")), 9) == 0
        assert restored_rows(request("second", (2, "cat"), (6, "cat+fox")), 9) == 0
        assert restored_rows(request("text"), 9) == 0
        before_second_image = request("early", (2, "cat"), (6, "cat+fox"))
        assert restored_rows(before_second_image, 6) == 6
    finally:
        scheduler.shutdown()


def test_prefix_hit_restores_context_kept_quantized():
    context = mx.random.normal((1, 10, 64))
    tokens = list(range(50, 70))
    drafter = _tiny_drafter()
    drafter.bind_uid("a", 1)
    row = drafter._row(1)
    row.history, row.history_end = [context], 10
    drafter.release_request("a", tokens)

    assert drafter.prepare_request("b", tokens, 9) == 9
    restored, _ = drafter._request_restored["b"]
    expected = mx.dequantize(
        *mx.quantize(context, group_size=64, bits=4), group_size=64, bits=4
    )
    assert mx.array_equal(restored, expected[:, :9]).item()


def test_finished_request_keeps_context_at_its_fed_end():
    """Rows queued while the batch decodes without drafting are not part of
    the kept context, so its end is the last fed position."""
    raw = _captured(12, seed=4)
    rows = lambda lo, hi: [layer[:, lo:hi] for layer in raw]  # noqa: E731
    drafter = _tiny_drafter()
    drafter.seed_request("a", rows(0, 6), position=0)
    drafter.bind_uid("a", 1)
    _draft_one(drafter, 1, rows(6, 8), 5)
    for position in range(8, 11):
        drafter.observe((1,), rows(position, position + 1))
    drafter.release_request("a", list(range(50, 70)))
    kept = drafter._kept["a"]
    assert (kept.end, kept.context.shape[1]) == (8, 8)


def test_released_context_is_dropped_once_its_request_is_gone():
    """A row the batch removes after its request finished, or a request that
    finishes without tokens, leaves no released context behind."""
    drafter = _tiny_drafter()
    drafter.seed_request("a", _captured(4, seed=5), position=0)
    drafter.bind_uid("a", 1)
    _draft_one(drafter, 1, _captured(1, seed=6), 5)
    # A scheduler-side stop finishes the request before the batch removal.
    drafter.release_request("a", list(range(50, 70)))
    drafter.release([1])
    assert not drafter._released

    drafter.seed_request("m", _captured(4, seed=7), position=0)
    drafter.bind_uid("m", 2)
    _draft_one(drafter, 2, _captured(1, seed=8), 6)
    drafter.release([2])
    drafter.release_request("m")
    assert not drafter._released


def test_resumed_prefill_keeps_its_first_preparation():
    """A prefill paused for eviction resumes with more cached tokens; the
    seeds of its first attempt already cover them, so nothing is restored
    on top."""
    raw = _captured(12, seed=9)
    rows = lambda lo, hi: [layer[:, lo:hi] for layer in raw]  # noqa: E731
    tokens = list(range(50, 70))
    drafter = _tiny_drafter()
    drafter.seed_request("a", rows(0, 10), position=0)
    drafter.bind_uid("a", 1)
    _draft_one(drafter, 1, rows(10, 11), 5)
    drafter.release([1])
    drafter.release_request("a", tokens)

    assert drafter.prepare_request("b", tokens, 4) == 4
    drafter.seed_request("b", rows(4, 6), position=4)
    assert drafter.prepare_request("b", tokens, 6) == 0
    drafter.bind_uid("b", 2)
    assert drafter._rows[2].end == 6


def test_fully_cached_prompt_binds_at_its_cached_position():
    """With every prompt token but the last cached and no kept context, the
    row still starts at the cached position, so it can be kept later."""
    drafter = _tiny_drafter()
    assert drafter.prepare_request("a", list(range(50, 70)), 19) == 0
    drafter.bind_uid("a", 1)
    assert drafter._rows[1].end == 19
    _draft_one(drafter, 1, _captured(1, seed=10), 5)
    drafter.release_request("a", list(range(50, 71)))
    assert drafter._kept["a"].end == 20


def test_new_batch_generator_resets_drafter_rows():
    """A replaced generator numbers rows from 0 again; rows of the old one
    must not leak into new requests, while kept contexts stay."""
    drafter = _tiny_drafter()
    drafter.seed_request("a", _captured(4, seed=11), position=0)
    drafter.bind_uid("a", 0)
    _draft_one(drafter, 0, _captured(1, seed=12), 5)
    drafter.release([0])
    drafter.release_request("a", list(range(50, 70)))
    drafter.seed_request("b", _captured(3, seed=13), position=0)
    drafter.bind_uid("b", 0)
    drafter.seed_request("c", _captured(2, seed=14), position=0)

    scheduler = SimpleNamespace(
        model=SimpleNamespace(_omlx_drafter=drafter),
        batch_generator=None,
        _create_batch_generator=lambda params: object(),
    )
    Scheduler._ensure_batch_generator(scheduler, SamplingParams())
    assert not drafter._rows and not drafter._request_uids
    assert "a" in drafter._kept and "c" in drafter._request_seeds


@pytest.mark.parametrize("failure", ["corruption", "overflow"])
def test_reprefill_retry_discards_failed_drafter_context(
    failure, mock_model, mock_tokenizer, monkeypatch
):
    drafter = _tiny_drafter()
    tokens = list(range(6))
    drafter.seed_request("finished", _captured(4, seed=90), position=0)
    drafter.bind_uid("finished", 0)
    _draft_one(drafter, 0, _captured(1, seed=91), 7)
    drafter.release([0])
    drafter.release_request("finished", tokens)

    mock_model._omlx_drafter = drafter
    scheduler = Scheduler(model=mock_model, tokenizer=mock_tokenizer)
    monkeypatch.setattr(scheduler, "_create_batch_generator", lambda params: object())
    try:
        request = Request(
            request_id="retry",
            prompt="example",
            prompt_token_ids=tokens,
            num_prompt_tokens=len(tokens),
            sampling_params=SamplingParams(),
            status=RequestStatus.RUNNING,
            cached_tokens=3,
        )
        scheduler.requests[request.request_id] = request
        scheduler.prefilling.append(request)
        assert drafter.prepare_request(request.request_id, tokens, 3) == 3
        drafter.seed_request(request.request_id, _captured(2, seed=92), position=3)

        if failure == "corruption":
            scheduler._recover_from_cache_error()
            scheduler._reschedule_running_requests(is_corruption=True)
        else:
            scheduler._recover_from_generation_overflow_error()
            scheduler._reschedule_generation_overflow_requests()

        assert list(scheduler.waiting) == [request]
        assert request.cached_tokens == 0
        scheduler._ensure_batch_generator(request.sampling_params)
        drafter.seed_request(request.request_id, _captured(5, seed=93), position=0)
        drafter.bind_uid(request.request_id, 0)
        assert drafter._rows[0].end == 5
        assert drafter._rows[0].pending_len == 5

        _draft_one(drafter, 0, _captured(1, seed=94), 7)
        drafter.release([0])
        drafter.release_request(request.request_id, tokens + [7, 8])
        assert drafter.prepare_request("next", tokens, len(tokens)) == len(tokens)
    finally:
        scheduler.shutdown()
        scheduler.deep_reset()


def test_sampled_rows_get_sparse_candidate_distributions():
    """Stochastic rows sample from the selector's candidates and expose q."""
    from omlx.utils.sampling import make_sampler

    mx.random.seed(5)
    drafter = _tiny_drafter()
    sampler = make_sampler(temp=1.0)
    rows = []
    for uid, seed in ((0, None), (1, sampler), (2, sampler)):
        rows.append(
            (
                SimpleNamespace(uid=uid),
                drafter._row(uid),
                mx.concatenate(_captured(3, seed=uid + 40), axis=-1),
                mx.array([uid + 1], dtype=mx.int32),
                seed,
            )
        )
    proposals = drafter._draft_batched(rows)
    assert len(proposals) == 3
    greedy_tokens, greedy_q = proposals[0]
    assert greedy_tokens.shape == (1, BLOCK - 1) and greedy_q == []
    for tokens, accept in proposals[1:]:
        assert tokens.shape == (1, BLOCK - 1)
        assert len(accept) == BLOCK - 1
        for position, q in enumerate(accept):
            assert q.shape == (VOCAB,)
            probs = mx.exp(q)
            # Mass lives on at most top_k candidates and includes the draft.
            assert (probs > 0).sum().item() <= drafter.model.candidate_selector.top_k
            assert abs(probs.sum().item() - 1.0) < 1e-3
            assert probs[tokens[0, position]].item() > 0


@pytest.mark.parametrize(
    "make_drafter, longest",
    [
        (_tiny_drafter, WINDOW - 1),
        (_tiny_laguna_drafter, WINDOW - 1),
        # Muse's reference windows each query; keep the context inside the
        # window of every block query.
        (_tiny_muse_drafter, WINDOW - BLOCK + 1),
        (_tiny_dspark_drafter, WINDOW - 1),
    ],
    ids=["dflash2", "laguna", "muse", "dspark"],
)
def test_short_context_matches_reference_draft_block(make_drafter, longest):
    """Ring slots not yet written must stay out of attention."""
    for length in (1, 3, longest):
        drafter = make_drafter()
        context = mx.concatenate(_captured(length, seed=60 + length), axis=-1)
        anchor = mx.array([7], dtype=mx.int32)
        cache = drafter.model.make_cache()
        for layer_cache in cache:
            layer_cache.offset = 0
        expected = drafter.model.draft_block(
            anchor, context, cache, BLOCK, lambda logits: mx.argmax(logits, axis=-1)
        )
        row = drafter._row(0)
        got = drafter._draft_batched(
            [(SimpleNamespace(uid=0), row, context, anchor, None)]
        )[0][0]
        if isinstance(got, list):
            got = mx.concatenate(got)[None]
        assert got.tolist() == expected.tolist()


def test_mimo_value_scale_and_mask_embedding_match_reference():
    """MiMo scales attention values and embeds masked block positions with a
    trained vector. The draft must equal a reference whose v_proj weights
    carry the scale and whose mask token embeds as that vector."""
    scale = 0.6
    mx.random.seed(11)
    mask = mx.random.normal((HIDDEN,))

    def build():
        config = V1DFlashConfig.from_dict(
            {
                "hidden_size": HIDDEN,
                "intermediate_size": 48,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "vocab_size": VOCAB,
                "max_position_embeddings": 4096,
                "tie_word_embeddings": False,
                "dflash_config": {
                    "mask_token_id": VOCAB - 1,
                    "target_layer_ids": TARGET_LAYER_IDS,
                    "num_target_layers": TARGET_LAYERS,
                    "attention_sink_bias": True,
                },
            }
        )
        mx.random.seed(0)
        model = DFlashDraftModel(config)
        params = {
            key: mx.random.normal(value.shape) * 0.2
            for key, value in nn.utils.tree_flatten(model.parameters())
        }
        model.load_weights(list(params.items()), strict=False)
        return model, _tiny_target()

    model, target = build()
    model.bind(target)
    drafter = dd.DFlashDrafter(
        model,
        block_size=BLOCK,
        source_path="tiny",
        value_scale=scale,
        mask_embedding=mask,
    )

    reference, ref_target = build()
    for layer in reference.layers:
        layer.self_attn.v_proj.weight = layer.self_attn.v_proj.weight * scale
    embed = ref_target.language_model.model.embed_tokens
    embed.weight[VOCAB - 1] = mask
    reference.bind(ref_target)
    mx.eval(reference.parameters(), embed.parameters())

    context = mx.concatenate(_captured(5, seed=90), axis=-1)
    anchor = mx.array([7], dtype=mx.int32)
    cache = reference.make_cache()
    expected = reference.draft_block(
        anchor, context, cache, BLOCK, lambda logits: mx.argmax(logits, axis=-1)
    )
    got = drafter._draft_batched(
        [(SimpleNamespace(uid=0), drafter._row(0), context, anchor, None)]
    )[0][0]
    assert got.tolist() == expected.tolist()


def test_mimo_mask_embedding_loads_for_another_thread(tmp_path):
    """The drafter loads on one executor thread and drafts on the engine's."""
    values = np.arange(HIDDEN, dtype=np.float32)
    path = tmp_path / "mask_embedding.pt"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("mask_embedding/byteorder", "little")
        archive.writestr(
            "mask_embedding/data/0",
            (values.view(np.uint32) >> 16).astype(np.uint16).tobytes(),
        )
    with ThreadPoolExecutor(max_workers=1) as executor:
        mask = executor.submit(variants.load_mask_embedding, path, HIDDEN).result()
    assert mask.dtype == mx.bfloat16
    assert (mask.astype(mx.float32) + 1).tolist() == (values + 1).tolist()


def test_mask_embedding_loads_from_safetensors(tmp_path):
    values = mx.arange(HIDDEN, dtype=mx.float32).reshape(1, HIDDEN)
    path = tmp_path / "mask_embedding.safetensors"
    mx.save_safetensors(str(path), {"mask_embedding": values})
    mask = variants.load_mask_embedding(path, HIDDEN)
    assert mask.dtype == mx.bfloat16
    assert mask.tolist() == values.reshape(HIDDEN).tolist()


def test_prefill_capture_accepts_bound_prefill_of_the_model():
    class Model:
        def _omlx_prefill(self, *args, **kwargs):
            return None

    model = Model()
    model._omlx_drafter = _tiny_drafter()
    scheduler = SimpleNamespace(model=model)
    request = SimpleNamespace(prompt_token_ids=list(range(30)), request_id="r")
    kwargs = {}
    keep = Scheduler._dflash_prefill_capture(
        scheduler, request, model._omlx_prefill, 10, 15, kwargs
    )
    assert keep == 8 and kwargs["capture_layer_ids"] == TARGET_LAYER_IDS
    other = Model()
    assert (
        Scheduler._dflash_prefill_capture(
            scheduler, request, other._omlx_prefill, 10, 15, {}
        )
        is None
    )


class _Selector(nn.Module):
    def __init__(self, vocab, rank, hidden):
        super().__init__()
        self.top_k = 16
        self.predecessor_codebook = nn.Embedding(vocab, rank)
        self.successor_codebook = nn.Embedding(vocab, rank)
        self.hidden_projection = nn.Linear(hidden, rank, bias=False)


def test_fused_selector_matches_candidate_sampling():
    """One-launch selector: q equals ``_sample_candidates`` on the same path."""
    from omlx.utils.sampling import make_sampler, top_k_indices

    mx.random.seed(8)
    vocab, rank, hidden, batch, length = 600, 64, 32, 2, BLOCK - 1
    selector = _Selector(vocab, rank, hidden)
    selector.update(
        nn.utils.tree_map(lambda p: (p * 3).astype(mx.bfloat16), selector.parameters())
    )
    states = mx.random.normal((batch, length, hidden)).astype(mx.bfloat16)
    logits = (mx.random.normal((batch, length, vocab)) * 4).astype(mx.bfloat16)
    anchors = mx.array([3, 9], dtype=mx.int32)
    candidates = top_k_indices(logits, 16)
    unary = mx.take_along_axis(logits, candidates, axis=-1).astype(mx.float32)
    projected = selector.hidden_projection(states).astype(mx.float32)
    for sampler in (make_sampler(temp=1.0, top_p=0.9, top_k=12), None):
        assert selection.fused_select_eligible(selector, states)
        proposals = selection.select_fused(
            selector, states, logits, anchors, [sampler, sampler]
        )
        for row, (tokens, accept) in enumerate(proposals):
            tokens = tokens.reshape(-1).tolist()
            previous = int(anchors[row])
            for position in range(length):
                edges = mx.sum(
                    selector.predecessor_codebook.weight[previous].astype(mx.float32)
                    * projected[row, position]
                    * selector.successor_codebook.weight[
                        candidates[row, position]
                    ].astype(mx.float32),
                    axis=-1,
                )
                scores = (unary[row, position] + edges)[None]
                picked = candidates[row, position].tolist().index(tokens[position])
                if sampler is None:
                    assert picked == int(mx.argmax(scores[0]).item())
                else:
                    _, expected = selection.sample_candidates(scores, sampler)
                    got = accept.logq[position]
                    assert mx.allclose(got, expected[0], atol=1e-4).item()
                    assert got[picked].item() > -float("inf")
                previous = tokens[position]


def _scattered_scripts():
    scripts = ["latin"] * 20000 + ["cjk"] * 10000
    scripts[5000] = "cyrillic"
    scripts[19990:20000] = ["common"] * 10
    scripts += ["hangul", "latin", "latin", "thai"] * 2250
    scripts += ["greek"] * 40 + [None] * 600
    return scripts, len(scripts) - 600


def test_draft_vocabulary_plans_ranges_groups_and_added_tail(monkeypatch):
    monkeypatch.setattr(vocabulary, "_GROUP_MAX_ROWS", 3000)
    scripts, first_added = _scattered_scripts()
    segments, segment_of, always = vocabulary.plan_segments(scripts, first_added)
    by_name = {segment.name.split("[")[0]: segment for segment in segments}

    assert (by_name["latin"].start, by_name["latin"].stop) == (0, 20032)
    assert (by_name["cjk"].start, by_name["cjk"].stop) == (20032, 30016)
    assert segment_of[5000] == 0
    assert by_name["hangul"].ids.tolist() == list(range(30016, 39000, 4))
    assert by_name["other"].ids.tolist() == list(range(39000, 39040))
    assert (segment_of[30017:39000:4] == -1).all()
    tail = segments[always[-1]]
    assert always[0] == 0 and (tail.start, tail.stop) == (39040, len(scripts))
    assert (segment_of[first_added:] == always[-1]).all()

    scripts[:1024] = ["hangul", "latin"] * 512
    segments, segment_of, always = vocabulary.plan_segments(scripts, first_added)
    group, latin, tail = (segments[index] for index in always)
    assert (latin.start, latin.stop) == (1024, 20032)
    assert group.ids.tolist() == sorted(
        [*range(1, 1024, 2), *range(30017, 39000, 4), *range(30018, 39000, 4)]
    )
    assert (tail.start, tail.stop) == (39040, len(scripts))
    assert (segment_of[0:1024:2] == segment_of[30016]).all()

    monkeypatch.setattr(vocabulary, "_SELECTION_MAX_VOCAB_SHARE", 0.5)
    assert vocabulary.plan_segments(scripts, first_added)[0] == []


def test_draft_vocabulary_scores_the_selected_rows_of_the_head(monkeypatch):
    monkeypatch.setattr(vocabulary, "_GROUP_MAX_ROWS", 3000)
    monkeypatch.setattr(vocabulary, "_LOGIT_WIDTH_STEP", 4096)
    mx.random.seed(5)
    scripts, first_added = _scattered_scripts()
    head = nn.QuantizedLinear(64, len(scripts), bias=False, group_size=64, bits=8)
    mx.eval(head.parameters())
    vocab = vocabulary.DraftVocabulary(
        head, *vocabulary.plan_segments(scripts, first_added)
    )
    hidden = mx.random.normal((2, 3, 64)).astype(mx.bfloat16)
    whole = head(hidden)

    rows = vocab.select([[7, 19995], [30016]])
    expected = [*range(20032), *range(30016, 39000, 4), *range(39040, len(scripts))]
    assert rows.rows == len(expected) and rows.vocab == len(scripts)
    assert rows.ids[: rows.rows].tolist() == expected
    assert rows.pad and (rows.rows + rows.pad) % 4096 == 0
    logits = vocab.logits(hidden, rows)
    assert mx.allclose(
        logits[..., : rows.rows], whole[..., rows.ids[: rows.rows]], atol=1e-4
    )
    assert mx.all(logits[..., rows.rows :] == -float("inf")).item()
    assert vocab.select([[7], [30020]]) is rows

    assert vocab.select([[7, 30017]]) is None
    assert vocab.select([[7, 25000]]) is None
    assert vocab.select([[], []]) is None

    capped = vocab.logits(hidden, rows, 2.0, softcap=3.0)
    expected = mx.tanh(whole[..., rows.ids[: rows.rows]] * 2.0 / 3.0) * 3.0
    assert mx.allclose(capped[..., : rows.rows], expected, atol=1e-3)
    assert mx.all(capped[..., rows.rows :] == -float("inf")).item()


def test_draft_vocabulary_leaves_padded_head_rows_unscored(monkeypatch):
    monkeypatch.setattr(vocabulary, "_GROUP_MAX_ROWS", 3000)
    scripts, first_added = _scattered_scripts()
    scripts[:1024] = ["hangul", "latin"] * 512
    valid = len(scripts)
    monkeypatch.setattr(vocabulary, "_list_tokens", lambda *_: (scripts, [first_added]))
    monkeypatch.setattr(vocabulary, "token_script", lambda script: script)
    head = nn.QuantizedLinear(64, valid + 512, bias=False, group_size=64, bits=8)
    mx.eval(head.parameters())
    vocab = vocabulary.DraftVocabulary.build(head, object(), valid)

    rows = vocab.select([[1, 30017]])
    assert rows.vocab == valid + 512
    assert int(rows.ids[: rows.rows].max().item()) == valid - 1
    assert vocab.select([[1, valid]]) is None


def test_fused_selector_maps_selected_rows_back_to_token_ids():
    mx.random.seed(9)
    vocab, rank, hidden, length = 4096, 64, 32, BLOCK - 1
    selector = _Selector(vocab, rank, hidden)
    selector.update(
        nn.utils.tree_map(lambda p: (p * 3).astype(mx.bfloat16), selector.parameters())
    )
    states = mx.random.normal((1, length, hidden)).astype(mx.bfloat16)
    logits = (mx.random.normal((1, length, vocab)) * 4).astype(mx.bfloat16)
    anchors = mx.array([3], dtype=mx.int32)
    ids = mx.array(np.r_[0:1024, 2048:3072].astype(np.int32))
    outside = mx.ones((vocab,), dtype=mx.bool_)
    outside[ids] = False
    masked = mx.where(outside, -float("inf"), logits)

    ((expected, _),) = selection.select_fused(selector, states, masked, anchors, [None])
    rows = vocabulary.Selection(operands=[], ids=ids, rows=2048, pad=0, vocab=vocab)
    ((tokens, _),) = selection.select_fused(
        selector, states, logits[..., ids], anchors, [None], rows=rows
    )
    assert tokens.tolist() == expected.tolist()
    ((tokens, _),) = selection.select_fused(
        selector, states, logits[..., ids], anchors, [None], valid_vocab_size=8, rows=rows
    )
    assert tokens.tolist() == expected.tolist()

    sampler = make_sampler(temp=1.0, top_p=0.9, top_k=12)
    ((tokens, accept),) = selection.select_fused(
        selector, states, logits[..., ids], anchors, [sampler], rows=rows
    )
    assert accept.vocab == vocab
    assert mx.all(~outside[accept.ids]).item()
    assert all(token in ids.tolist() for token in tokens.reshape(-1).tolist())


def test_fused_selection_reports_each_position_confidence():
    vocab, hidden, length = 600, 32, BLOCK - 1
    selector = _Selector(vocab, 64, hidden)
    selector.update(nn.utils.tree_map(lambda p: p * 0, selector.parameters()))
    states = mx.zeros((1, length, hidden))
    anchors = mx.array([3], dtype=mx.int32)
    flat = mx.zeros((1, length, vocab))
    peaked = mx.zeros((1, length, vocab))
    peaked[..., 7] = 40.0
    sampler = SimpleNamespace(temp=1.0, top_p=1.0, top_k=0, min_p=0.0)

    for samplers in ([None], [sampler]):
        ((_, unsure),) = selection.select_fused(
            selector, states, flat, anchors, samplers
        )
        ((tokens, sure),) = selection.select_fused(
            selector, states, peaked, anchors, samplers
        )
        assert unsure.conf.shape == (length,)
        assert np.allclose(np.array(unsure.conf), 1 / 16, atol=1e-3)
        assert np.allclose(np.array(sure.conf), 1.0, atol=1e-3)
        assert tokens.reshape(-1).tolist() == [7] * length
        assert selection.q_arrays(sure)[-1] is sure.conf


def test_wide_block_is_drafted_only_with_the_default_block_size():
    model = SimpleNamespace(
        config=SimpleNamespace(block_size=8, is_causal=True),
        candidate_selector=SimpleNamespace(top_k=16),
    )
    assert dd.reports_confidence(model)
    model.candidate_selector.top_k = 4
    assert not dd.reports_confidence(model)
    model.candidate_selector.top_k = 16
    model.markov_head = object()
    assert not dd.reports_confidence(model)

    drafter = _tiny_drafter()
    gen_batch = SimpleNamespace(
        samplers=[None], fallback_sampler=None, prompt_cache=[]
    )
    assert drafter.fixed_block == drafter.block_size == BLOCK
    assert drafter.depth_sizer(gen_batch, drafter.depth) is None

    wide = dd.DFlashDrafter(
        drafter.model, block_size=BLOCK - 2, sized_block=BLOCK, source_path="tiny"
    )
    assert (wide.fixed_block, wide.block_size, wide.depth) == (
        BLOCK - 2,
        BLOCK,
        BLOCK - 1,
    )
    sizer = wide.depth_sizer(gen_batch, wide.depth)
    assert (sizer.max_depth, sizer.base_depth) == (BLOCK - 1, BLOCK - 3)
    assert wide.depth_sizer(gen_batch, wide.depth).stats is sizer.stats
    state = SimpleNamespace(depth=wide.depth, controller=SimpleNamespace(cur=2))
    assert wide._proposal_count(state) == 2
    wide.model.config.is_causal = True
    assert wide._next_block([state]) == wide.fixed_block
    state.depth_sizer = sizer
    sizer.sizes_next = True
    assert wide._proposal_count(state) == wide.depth
    assert wide._next_block([state]) == wide.block_size


@pytest.mark.parametrize(
    ("tensor_units", "blocks"), [(True, [8, 8, 8, 8]), (False, [8, 6, 3, 3])]
)
def test_a_group_shares_its_draft_rows(monkeypatch, tensor_units, blocks):
    monkeypatch.setattr(dd.drafter, "is_nax_available", lambda: tensor_units)
    drafter = dd.DFlashDrafter(
        _tiny_drafter().model, block_size=16, sizes_verify=True, source_path="tiny"
    )
    state = SimpleNamespace(shares_rows=True)
    assert [drafter._next_block([state] * n) for n in (2, 4, 8, 16)] == blocks


def test_conv_kernel_matches_grouped_dynamic_convolve():
    from mlx_vlm.speculative.drafters.dflash2.dflash2 import (
        GroupedDynamicCausalConv,
    )

    mx.random.seed(4)
    conv = GroupedDynamicCausalConv(256, 2, 16)
    conv.base_kernel = (mx.random.normal((2, 2, 256)) * 0.5).astype(mx.bfloat16)
    conv.kernel_projection.weight = (mx.random.normal((64, 256)) * 0.05).astype(
        mx.bfloat16
    )
    x = mx.random.normal((3, BLOCK, 256)).astype(mx.bfloat16)
    expected, dynamic = conv.prepare(x)
    got, packed = kernels.conv_prepare(conv, x)
    assert mx.array_equal(got, expected).item()
    y = expected * 0.5
    assert mx.array_equal(
        kernels.conv_finish(conv, y, packed), conv.finish(y, dynamic)
    ).item()


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
@pytest.mark.parametrize("ring, block", [(2055, 8), (384, 5), (128, 2)])
def test_block_attention_kernel_matches_the_stock_op(ring, block):
    mx.random.seed(ring + block)
    heads, kv_heads, dim = 16, 2, 128

    def draw(*shape):
        return mx.random.normal(shape).astype(mx.bfloat16)

    queries = draw(1, heads, block, dim)
    ring_keys, ring_values = draw(1, kv_heads, ring, dim), draw(1, kv_heads, ring, dim)
    block_keys, block_values = draw(1, kv_heads, block, dim), draw(1, kv_heads, block, dim)
    slots = mx.arange(ring)
    history = mx.broadcast_to(((slots >= 9) & (slots < ring - 13))[None], (block, ring))
    steps = mx.arange(block)
    mask = mx.concatenate([history, steps[None, :] <= steps[:, None]], axis=1)[None, None]
    assert kernels.block_attention_eligible(queries, mask)
    got = kernels.block_attention(
        queries, ring_keys, ring_values, block_keys, block_values, mask[0, 0], dim**-0.5
    )
    want = mx.fast.scaled_dot_product_attention(
        queries,
        mx.concatenate([ring_keys, block_keys], axis=2),
        mx.concatenate([ring_values, block_values], axis=2),
        scale=dim**-0.5,
        mask=mask,
    )
    error = mx.abs(got.astype(mx.float32) - want.astype(mx.float32)).max().item()
    assert error <= 0.02 * mx.abs(want.astype(mx.float32)).max().item()


def test_faster_on_this_gpu_times_each_key_once(monkeypatch):
    monkeypatch.setattr(gpu_timing, "_FASTER", {})
    calls = []

    def build(name, array):
        def run():
            calls.append(name)
            return array

        return run

    one = mx.ones((4,))
    first = gpu_timing.faster_on_this_gpu(
        "key", build("candidate", one), build("stock", one)
    )
    timed = len(calls)
    assert timed > 0 and isinstance(first, bool)
    again = gpu_timing.faster_on_this_gpu(
        "key", build("candidate", one), build("stock", one)
    )
    assert again is first
    assert len(calls) == timed


def test_default_block_fills_one_matrix_tile_without_tensor_units(monkeypatch):
    model = SimpleNamespace(config=SimpleNamespace(block_size=16))
    monkeypatch.setattr(dd, "is_nax_available", lambda: False)
    assert dd.resolve_block_size(model, None) == 8
    assert dd.resolve_block_size(model, 9) == 9
    assert dd.resolve_block_size(model, None, max_rows=6) == 6


def test_resolve_block_size_clamps_to_trained_block_and_mtp_limit(monkeypatch):
    monkeypatch.setattr(dd, "is_nax_available", lambda: True)
    model = SimpleNamespace(config=SimpleNamespace(block_size=8))
    assert dd.resolve_block_size(model, None) == 8
    assert dd.resolve_block_size(model, 5) == 5
    assert dd.resolve_block_size(model, 16) == 8
    model.config.block_size = 16
    assert dd.resolve_block_size(model, None) == dd.MAX_LIGHTNING_MTP_DRAFT_TOKENS + 1
    # GLM-5.3's pooling undo log bounds a verify block at 8 rows.
    assert dd.resolve_block_size(model, None, max_rows=8) == 8
    with pytest.raises(ValueError):
        dd.resolve_block_size(model, 1)
    causal = SimpleNamespace(
        config=SimpleNamespace(block_size=8, is_causal=True), candidate_selector=None
    )
    assert dd.resolve_block_size(causal, None) == 4
    assert dd.resolve_block_size(causal, 8) == 8


def test_verify_mode_selects_adaptive_depth():
    assert dd.resolve_verify_mode(None) is True
    assert dd.resolve_verify_mode("adaptive") is True
    assert dd.resolve_verify_mode("dflash") is False
    assert dd.resolve_verify_mode("off") is False
    with pytest.raises(ValueError):
        dd.resolve_verify_mode("tree")
    # Settings saved before ddtree was removed load as adaptive.
    assert ModelSettings(dflash_verify_mode="ddtree").dflash_verify_mode == "adaptive"


def _tiny_minimax_dspark(seed=0, depth=None, fixed=False):
    from omlx.patches.minimax_m3_dspark import (
        MiniMaxDSparkConfig,
        MiniMaxDSparkDraftModel,
        wrap_minimax_dspark,
    )

    config = MiniMaxDSparkConfig(
        hidden_size=HIDDEN,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        rotary_dim=4,
        vocab_size=VOCAB,
        ffn_hidden_size=48,
        swiglu_alpha=1.702,
        swiglu_limit=7.0,
        swiglu_beta=1.0,
        block_size=BLOCK,
        mask_token_id=VOCAB - 1,
        target_layer_ids=TARGET_LAYER_IDS,
        sliding_window=WINDOW,
        markov_rank=8,
    )
    mx.random.seed(seed)
    model = MiniMaxDSparkDraftModel(config)
    params = {
        key: mx.random.normal(value.shape) * 0.2
        for key, value in nn.utils.tree_flatten(model.parameters())
    }
    model.load_weights(list(params.items()), strict=True)
    model.bind(_tiny_target())
    mx.eval(model.parameters())
    return wrap_minimax_dspark(model, "tiny", depth, fixed)


def _reference_minimax_dspark(model, context, anchor):
    """Greedy DSpark block straight from the definition.

    Context positions are 0..n-1 and the block sits at n..n+B-1. Query j
    sees context positions >= n + j - (window - 1) and the whole block; every
    block position proposes, each with the Markov bias of the previous token.
    """
    config = model.config
    n, block = context.shape[1], config.block_size
    slots = config.sliding_window - 1
    ctx = model.hidden_norm(model.fc(context))
    inputs = mx.array([[anchor] + [config.mask_token_id] * (block - 1)])
    h = model._embed_input_tokens(inputs)
    visible = mx.arange(n)[None, :] >= (n + mx.arange(block))[:, None] - slots
    mask = mx.concatenate([visible, mx.ones((block, block), dtype=mx.bool_)], axis=1)
    for layer in model.layers:
        attn = layer.self_attn

        def heads(x, count, length, head_dim=attn.head_dim):
            return x.reshape(1, length, count, head_dim).transpose(0, 2, 1, 3)

        x = layer.input_layernorm(h)
        q = model.rope(
            attn.q_norm(heads(attn.q_proj(x), attn.n_heads, block)), offset=n
        )
        kb = model.rope(
            attn.k_norm(heads(attn.k_proj(x), attn.n_kv_heads, block)), offset=n
        )
        kc = model.rope(
            attn.k_norm(heads(attn.k_proj(ctx), attn.n_kv_heads, n)), offset=0
        )
        vb = heads(attn.v_proj(x), attn.n_kv_heads, block)
        vc = heads(attn.v_proj(ctx), attn.n_kv_heads, n)
        out = mx.fast.scaled_dot_product_attention(
            q,
            mx.concatenate([kc, kb], axis=2),
            mx.concatenate([vc, vb], axis=2),
            scale=attn.scale,
            mask=mask[None, None],
        )
        h = h + attn.o_proj(out.transpose(0, 2, 1, 3).reshape(1, block, -1))
        h = h + layer.mlp(layer.post_attention_layernorm(h))
    logits = model._logits(model.norm(h))[0]
    proposals, previous = [], anchor
    for position in range(block):
        bias = model.markov_head.markov_w2(
            model.markov_head.markov_w1(mx.array([previous]))
        )[0]
        previous = int(mx.argmax(logits[position] + bias).item())
        proposals.append(previous)
    return proposals


def test_minimax_dspark_block_matches_reference_definition():
    drafter = _tiny_minimax_dspark()
    assert drafter.depth == BLOCK
    contexts, anchors = [], [5, 17, 30]
    # 15 then 4 then 6 context tokens: the window (11 slots) drops old ones.
    for cycle, (n, anchor) in enumerate(zip((15, 4, 6), anchors)):
        captured = _captured(n, seed=50 + cycle)
        contexts.append(mx.concatenate(captured, axis=-1))
        state = SimpleNamespace(
            uid=0, drafts=None, draft_lps=None, draft_accept_lps=None
        )
        drafter.draft(
            [(None, state, captured, mx.array([anchor], dtype=mx.uint32), None)]
        )
        expected = _reference_minimax_dspark(
            drafter.model, mx.concatenate(contexts, axis=1), anchor
        )
        assert state.drafts.tolist() == expected


def test_minimax_dspark_batched_rows_match_rows_drafted_alone():
    plan = [
        {0: (5, 3), 1: (14, 9)},
        {0: (2, 11), 1: (3, 4), 2: (7, 5)},
        {0: (4, 8), 2: (13, 6)},
    ]
    expected = [{} for _ in plan]
    for uid in (0, 1, 2):
        alone = _tiny_minimax_dspark()
        for cycle, rows in enumerate(plan):
            if uid in rows:
                expected[cycle].update(
                    _run_cycles(alone, [{uid: rows[uid]}], cycle_offset=cycle)[0]
                )
    assert _run_cycles(_tiny_minimax_dspark(), plan) == expected


def test_minimax_dspark_sanitize_maps_checkpoint_layout():
    from omlx.patches.minimax_m3_dspark import sanitize_dspark_weights

    prefix = "language_model.model.dspark."
    raw = mx.zeros((4, 64), dtype=mx.uint8)
    weights = {
        f"{prefix}fc.weight": mx.zeros((8, 16)),
        f"{prefix}hidden_norm.weight": mx.zeros((8,)),
        f"{prefix}final_norm.weight": mx.zeros((8,)),
        f"{prefix}layers.0.decoder_layer.self_attn.q_proj.weight": raw,
        f"{prefix}layers.0.decoder_layer.self_attn.q_proj.weight_scale_inv": mx.zeros(
            (4, 2), dtype=mx.uint8
        ),
        f"{prefix}markov_head.markov_w1.weight": mx.zeros((10, 2)),
        f"{prefix}confidence_head.proj.weight": mx.zeros((1, 10)),
        f"{prefix}confidence_head.proj.bias": mx.zeros((1,)),
    }

    sanitized = sanitize_dspark_weights(weights)

    assert set(sanitized) == {
        "fc.weight",
        "hidden_norm.weight",
        "norm.weight",
        "layers.0.self_attn.q_proj.weight",
        "layers.0.self_attn.q_proj.scales",
        "markov_head.markov_w1.weight",
    }
    assert sanitized["layers.0.self_attn.q_proj.weight"].dtype == mx.uint32
    assert sanitized["layers.0.self_attn.q_proj.weight"].shape == (4, 16)


def test_dspark_context_only_cycle_keeps_the_next_block():
    first, second = _captured(5, seed=31), _captured(4, seed=32)
    anchors = (mx.array([7], dtype=mx.uint32), mx.array([12], dtype=mx.uint32))

    drafting = _tiny_minimax_dspark()
    every_cycle = SimpleNamespace(uid=0, depth=BLOCK, controller=None)
    drafting.draft([(None, every_cycle, first, anchors[0], None)])
    drafting.draft([(None, every_cycle, second, anchors[1], None)])

    copying = _tiny_minimax_dspark()
    after_copy = SimpleNamespace(uid=0, depth=BLOCK, controller=None)
    copying.extend_context(after_copy, first)
    copying.draft([(None, after_copy, second, anchors[1], None)])

    assert after_copy.drafts.tolist() == every_cycle.drafts.tolist()


def test_minimax_dspark_depth_verifies_a_prefix_of_the_trained_block():
    captured, anchor = _captured(5, seed=33), mx.array([7], dtype=mx.uint32)
    full = _tiny_minimax_dspark()
    capped = _tiny_minimax_dspark(depth=2, fixed=True)
    assert capped.block_size == full.block_size and not capped.adaptive

    states = []
    for drafter in (full, capped):
        state = SimpleNamespace(uid=0, depth=BLOCK, controller=None)
        drafter.draft([(None, state, captured, anchor, None)])
        states.append(state)
    assert states[1].drafts.tolist() == states[0].drafts.tolist()[:2]


def test_dspark_context_only_cycles_queue_at_most_one_ring():
    drafter = _tiny_minimax_dspark()
    state = SimpleNamespace(uid=0, depth=BLOCK, controller=None)
    for cycle in range(6):
        drafter.extend_context(state, _captured(5, seed=40 + cycle))
    row = drafter._rows[0]
    assert row.pending_len == drafter.ring_slots
    assert row.pending_len + row.fed == 30


class _Embed(nn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.weight = mx.zeros((8, 4), dtype=dtype)


def _target(dtype):
    target = nn.Module()
    target.language_model = nn.Module()
    target.language_model.model = nn.Module()
    target.language_model.model.embed_tokens = _Embed(dtype)
    return target


def _bf16_drafter(scale=1.0):
    model = nn.Linear(4, 4)
    model.update({"weight": (mx.ones((4, 4)) * scale).astype(mx.bfloat16)})
    model.update({"bias": mx.ones((4,), dtype=mx.bfloat16)})
    return model


def test_drafter_cast_to_fp16_target():
    model = _bf16_drafter()
    assert dd.match_target_dtype(model, _target(mx.float16)) == 2
    assert model.weight.dtype == mx.float16 and model.bias.dtype == mx.float16


def test_drafter_kept_for_bf16_target_or_out_of_range_weights():
    model = _bf16_drafter()
    assert dd.match_target_dtype(model, _target(mx.bfloat16)) == 0
    assert model.weight.dtype == mx.bfloat16
    big = _bf16_drafter(scale=1e5)
    assert dd.match_target_dtype(big, _target(mx.float16)) == 0
    assert big.weight.dtype == mx.bfloat16


def test_drafter_kept_for_mxfp4_target():
    model = _bf16_drafter()
    target = _target(mx.float16)
    target.language_model.model.embed_tokens = nn.QuantizedEmbedding(
        8, 32, group_size=32, bits=4, mode="mxfp4"
    )
    assert dd.match_target_dtype(model, target) == 0
    assert model.weight.dtype == mx.bfloat16


def _as_dtype(drafter, dtype):
    drafter.model.update(
        nn.utils.tree_map(
            lambda p: p.astype(dtype)
            if isinstance(p, mx.array) and mx.issubdtype(p.dtype, mx.floating)
            else p,
            drafter.model.parameters(),
        )
    )
    mx.eval(drafter.model.parameters())
    return drafter


def test_fp16_drafter_survives_activations_past_fp16_range():
    """DFlash2 residuals and output convolutions exceed 65504 on real drafters."""
    plan = [{0: (5, 3), 1: (2, 9)}, {0: (1, 11), 1: (3, 4)}, {0: (2, 8), 1: (1, 1)}]

    def widened(dtype):
        drafter = _tiny_drafter(seed=3)
        # The real drafter's MLP output stays inside fp16 and its output
        # convolution widens it past 65504 (2e4 -> 1.5e5 on the Qwen3.8
        # DFlash2 drafter); scale both the same way here.
        for layer in drafter.model.layers:
            layer.mlp.down_proj.weight = layer.mlp.down_proj.weight * 5000.0
            layer.mlp_conv.base_kernel = layer.mlp_conv.base_kernel * 16.0
        return _as_dtype(drafter, dtype)

    reference = _run_cycles(widened(mx.float32), plan)
    got = _run_cycles(widened(mx.float16), plan)
    assert got == reference


def _tiny_inkling2():
    """Tiny Inkling 2 target with its DSpark drafter (recurrent Markov head)."""
    from test_inkling_vlm_mtp import _inkling2_tiny

    from omlx.patches.inkling2.dspark import (
        Inkling2DSparkConfig,
        Inkling2DSparkModel,
        wrap_inkling2_dspark,
    )

    model = _inkling2_tiny()
    mx.eval(model.parameters())
    config = Inkling2DSparkConfig(
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        intermediate_size=64,
        rms_norm_eps=1e-6,
        rope_theta=1e4,
        local_layer_ids=[0],
        sliding_window=16,
        block_size=5,
        markov_rank=128,
        target_layer_ids=[2, 5, 8, 12],
        vocab_size=320,
        unpadded_vocab_size=300,
        final_logit_softcapping=30.0,
    )
    mx.random.seed(5)
    draft = Inkling2DSparkModel(config)
    draft.load_weights(
        [
            (key, (mx.random.normal(value.shape) * 0.2).astype(value.dtype))
            for key, value in nn.utils.tree_flatten(draft.parameters())
        ],
        strict=False,
    )
    draft.bind(model)
    dd.attach_drafter(model, wrap_inkling2_dspark(draft, "tiny", fixed=True))
    return model


def test_inkling2_predraft_reads_the_newest_committed_row():
    """A block drafted before the host knows how many verify rows commit must
    start the recurrent head from the last row that does, not from the row of
    a rejected draft: adopting it equals drafting from the committed rows."""

    def captured(n, seed):
        mx.random.seed(seed)
        return [mx.random.normal((1, n, 128)).astype(mx.bfloat16) for _ in range(4)]

    def run(predraft):
        drafter = _tiny_inkling2()._omlx_drafter
        drafter.seed(0, captured(6, seed=77))
        blocks = []
        for step, count in enumerate([0, 5, 2, 4, 1, 3]):
            state = SimpleNamespace(uid=0, depth=4, controller=None)
            rows = captured(5, seed=500 + step) if count else []
            anchor = mx.array([step + 3], dtype=mx.uint32)
            if predraft and count:
                assert drafter.predraft(None, state, rows, mx.array([count]), anchor)
                drafter.adopt_predraft(state, count)
            else:
                kept = [c[:, :count] for c in rows]
                drafter.draft([(None, state, kept, anchor, None)])
            blocks.append(state.drafts.tolist())
        return blocks

    assert run(predraft=True) == run(predraft=False)


def test_dflash2_post_softcap_and_valid_vocab_clamp():
    mx.random.seed(3)
    selector = _Selector(VOCAB, 32, HIDDEN)
    logits = mx.zeros((1, BLOCK - 1, VOCAB), dtype=mx.float32)
    padded = mx.full((1, BLOCK - 1, 8), 1e4, dtype=mx.float32)
    logits = mx.concatenate([logits[..., : VOCAB - 8], padded], axis=-1)
    hidden = mx.zeros((1, BLOCK - 1, HIDDEN), dtype=mx.float32)
    anchors = mx.array([1], dtype=mx.int32)
    sampler = SimpleNamespace(temp=1.0, top_p=1.0, top_k=0, min_p=0.0)
    assert selection.fused_select_eligible(selector, hidden)
    fused = selection.select_fused(
        selector,
        hidden,
        logits,
        anchors,
        [sampler],
        post_softcap=30.0,
        valid_vocab_size=VOCAB - 8,
    )
    sampled = selection.select_sampled(
        selector,
        hidden,
        logits,
        anchors,
        [sampler],
        post_softcap=30.0,
        valid_vocab_size=VOCAB - 8,
    )
    toks_fused = fused[0][0].tolist()[0]
    toks_sampled = sampled[0][0].tolist()[0]
    assert all(0 <= t < VOCAB - 8 for t in toks_fused)
    assert all(0 <= t < VOCAB - 8 for t in toks_sampled)
    assert fused[0][1].vocab == VOCAB


def test_load_inkling2_casts_only_the_drafter_weights(tmp_path, monkeypatch):
    ckpt = {
        "model_type": "qwen3",
        "hidden_size": HIDDEN,
        "intermediate_size": 48,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "vocab_size": VOCAB,
        "max_position_embeddings": 4096,
        "num_target_layers": TARGET_LAYERS,
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        "architectures": ["DFlash2DraftModel"],
        "dflash_config": {
            "block_size": BLOCK,
            "conv_group_size": 8,
            "conv_kernel_size": 2,
            "mask_token_id": VOCAB - 1,
            "selector_rank": 8,
            "selector_top_k": 4,
            "target_layer_ids": TARGET_LAYER_IDS,
            "final_logit_softcapping": 30.0,
            "selector_softcap_mode": "after_correction",
        },
    }
    model = DFlash2DraftModel(DFlash2Config.from_dict(ckpt))
    weights = {
        key: value.astype(mx.bfloat16)
        for key, value in nn.utils.tree_flatten(model.parameters())
    }
    mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)
    (tmp_path / "config.json").write_text(json.dumps(ckpt))
    monkeypatch.setattr(dd, "get_model_path", lambda path: tmp_path)

    embed = nn.Embedding(VOCAB, HIDDEN)
    embed.weight = embed.weight.astype(mx.float16)
    head = nn.Linear(HIDDEN, VOCAB, bias=False)
    head.weight = head.weight.astype(mx.bfloat16)
    text = SimpleNamespace(
        num_visits=TARGET_LAYERS,
        embed=embed,
        embed_norm=nn.RMSNorm(HIDDEN),
        args=SimpleNamespace(
            hidden_size=HIDDEN, vocab_size=VOCAB, unpadded_vocab_size=VOCAB - 8
        ),
    )
    language = SimpleNamespace(model=text, lm_head=head)
    target = SimpleNamespace(language_model=language)

    drafter = dd.load_dflash_drafter("tiny-inkling2-dflash2", target)
    assert drafter.valid_vocab_size == VOCAB - 8
    assert drafter.post_softcap == 30.0
    assert drafter.model.lm_head is head
    assert head.weight.dtype == mx.bfloat16


def test_drafter_without_a_wide_block_reads_confidences_when_asked():
    drafter = _tiny_drafter()
    gen_batch = SimpleNamespace(
        samplers=[None], fallback_sampler=None, prompt_cache=[]
    )
    reader = dd.DFlashDrafter(
        drafter.model, block_size=BLOCK, sizes_verify=True, source_path="tiny"
    )
    sizer = reader.depth_sizer(gen_batch, reader.depth)
    assert sizer.reads and sizer.max_depth == BLOCK - 1
    state = SimpleNamespace(
        depth=reader.depth, controller=SimpleNamespace(cur=2), depth_sizer=sizer
    )
    assert reader._proposal_count(state) == reader.depth


def test_reading_drafter_drafts_its_wide_block_only_when_the_sizer_asks():
    drafter = _tiny_drafter()
    reader = dd.DFlashDrafter(
        drafter.model,
        block_size=BLOCK,
        sized_block=2 * BLOCK,
        sizes_verify=True,
        source_path="tiny",
    )
    gen_batch = SimpleNamespace(
        samplers=[None], fallback_sampler=None, prompt_cache=[]
    )
    sizer = reader.depth_sizer(gen_batch, BLOCK - 1)
    assert sizer.reads and (sizer.max_depth, sizer.base_depth) == (
        2 * BLOCK - 1,
        BLOCK - 1,
    )
    assert reader.depth == BLOCK - 1
    state = SimpleNamespace(uid=0, depth_sizer=sizer)

    def drafted():
        row = (
            state,
            reader._row(0),
            mx.concatenate(_captured(3, seed=40), axis=-1),
            mx.array([1], dtype=mx.int32),
            None,
        )
        ((tokens, _),) = reader._draft_batched([row], commit=False)
        return tokens.shape[-1]

    assert drafted() == BLOCK - 1
    sizer.wide_block = True
    assert drafted() == 2 * BLOCK - 1


@pytest.mark.parametrize(
    ("config_quantization", "quant_enabled", "expect_quantize"),
    [
        ({"group_size": 64, "bits": 4, "mode": "affine"}, True, False),
        (None, True, True),
        (None, False, False),
    ],
)
def test_load_dflash_drafter_skips_requantizing_prequantized_config(
    tmp_path, monkeypatch, config_quantization, quant_enabled, expect_quantize
):
    config = _tiny_params(architectures=["DFlash2DraftModel"])
    model = DFlash2DraftModel(DFlash2Config.from_dict(config))
    assert getattr(model.config, "quantization", None) is None
    mx.save_safetensors(
        str(tmp_path / "model.safetensors"),
        dict(nn.utils.tree_flatten(model.parameters())),
    )
    if config_quantization is not None:
        config["quantization"] = config_quantization
    (tmp_path / "config.json").write_text(json.dumps(config))

    calls = []

    def record_quantize(drafter_model, *, bits, group_size):
        calls.append((bits, group_size))
        return 0

    monkeypatch.setattr(dd, "quantize_drafter", record_quantize)
    dd.load_dflash_drafter(str(tmp_path), _tiny_target(), quant_enabled=quant_enabled)
    assert bool(calls) is expect_quantize


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_quantized_drafter_load_never_holds_the_full_drafter(tmp_path, dtype):
    config = _tiny_params(
        architectures=["DFlash2DraftModel"], intermediate_size=8192, num_hidden_layers=8
    )
    config["layer_types"] = ["sliding_attention"] * 8
    model = DFlash2DraftModel(DFlash2Config.from_dict(config))
    weights = {
        key: mx.random.normal(value.shape).astype(dtype)
        for key, value in nn.utils.tree_flatten(model.parameters())
    }
    mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)
    (tmp_path / "config.json").write_text(json.dumps(config))
    full = sum(value.nbytes for value in weights.values())
    del model, weights
    target = _tiny_target()
    target.language_model.model.embed_tokens.set_dtype(mx.float16)
    mx.eval(target.language_model.model.embed_tokens.parameters())

    gc.collect()
    before = mx.get_active_memory()
    mx.reset_peak_memory()
    draft = dd.load_dflash_drafter(
        str(tmp_path), target, quant_enabled=True, quant_group_size=32
    )
    assert draft.model.layers[0].mlp.up_proj.scales.dtype == mx.float16
    assert mx.get_peak_memory() - before < 0.75 * full


def _trained_block_case(monkeypatch):
    monkeypatch.setattr(drafter, "is_nax_available", lambda: False)
    attention = SimpleNamespace(is_causal=False)
    model = SimpleNamespace(
        candidate_selector=SimpleNamespace(top_k=16),
        config=SimpleNamespace(
            is_causal=False,
            block_size=8,
            hidden_size=2560,
            target_layer_ids=[5, 15, 25, 35, 45],
        ),
        layers=[SimpleNamespace(self_attn=attention)],
    )
    reader = drafter.DFlashDrafter(
        model, block_size=8, sized_block=16, sizes_verify=True, source_path="tiny"
    )
    batch = SimpleNamespace(
        uids=[5],
        model=SimpleNamespace(model_type="qwen4_exp_text"),
        samplers=[None],
        fallback_sampler=None,
        prompt_cache=[SimpleNamespace(offset=4088)],
        logits_processors=[[]],
    )
    return reader, batch


def test_training_window_preserves_native_block(monkeypatch):
    reader, batch = _trained_block_case(monkeypatch)
    sizer = reader.depth_sizer(batch, reader.depth)
    assert sizer.reads and sizer.greedy and sizer.max_depth == sizer.base_depth == 7
    assert type(sizer) is drafter._TrainedBlockSizer
    assert sizer.context == 4088
    for _ in range(30):
        sizer.note(7, 7)
        assert not sizer.wide_block
    assert reader._next_block([SimpleNamespace(depth_sizer=sizer)]) == 8
    assert reader.depth_sizer(batch, reader.depth).stats is sizer.stats
    batch.uids.append(6)
    other = reader.depth_sizer(batch, reader.depth)
    assert other.max_depth == 15 and other.stats is not sizer.stats


@pytest.mark.parametrize(
    "variant",
    [
        "sampling",
        "unknown",
        "processors",
        "mixed",
        "causal",
        "target",
        "nax",
        "geometry",
        "layers",
        "hidden",
        "fixed",
    ],
)
def test_training_window_leaves_other_requests_alone(monkeypatch, variant):
    reader, batch = _trained_block_case(monkeypatch)
    if variant == "sampling":
        batch.samplers[0] = SimpleNamespace(temp=1.0)
    elif variant == "unknown":
        batch.fallback_sampler = lambda x: x
    elif variant == "processors":
        batch.logits_processors[0].append(object())
    elif variant == "mixed":
        batch.group_size = 2
    elif variant == "causal":
        reader.causal = True
    elif variant == "target":
        batch.model.model_type = "other"
    elif variant == "nax":
        monkeypatch.setattr(drafter, "is_nax_available", lambda: True)
    elif variant == "geometry":
        reader.model.config.block_size = 16
    elif variant == "layers":
        reader.target_layer_ids = [1, 2]
    elif variant == "hidden":
        reader.model.config.hidden_size = 2048
    elif variant == "fixed":
        reader.adaptive = False
    sizer = reader.depth_sizer(batch, reader.depth)
    assert sizer.max_depth == 15
    assert type(sizer) is drafter.ConfidenceSizer
    assert sizer.stats is not reader._trained_stats


def test_training_window_separates_saved_controller_history(monkeypatch):
    reader, batch = _trained_block_case(monkeypatch)
    bg = drafter.bg
    monkeypatch.setattr(bg, "_mtp_depth_fixed", lambda model: False)
    monkeypatch.setattr(bg, "_dspark_host", lambda model: None)
    monkeypatch.setattr(
        bg, "_DepthController", lambda depth, **kw: SimpleNamespace(**kw)
    )
    history = object()
    batch.model._omlx_mtp_depth_seed = history
    a, b, c = SimpleNamespace(), SimpleNamespace(), SimpleNamespace()
    batch.samplers[0] = SimpleNamespace(temp=0.0)
    bg._attach_depth_control(batch, a, reader, reader.depth)
    assert a.controller.seed is None
    assert batch.model._omlx_mtp_depth_seed is history
    batch.samplers[0] = SimpleNamespace(temp=1.0)
    bg._attach_depth_control(batch, b, reader, reader.depth)
    assert b.controller.seed is history
    assert b.depth_sizer.stats is not a.depth_sizer.stats
    batch.samplers[0] = None
    bg._attach_depth_control(batch, c, reader, reader.depth)
    assert c.controller.seed is a.controller
    assert batch.model._omlx_mtp_depth_seed is b.controller


def test_copy_progress_is_not_a_drafter_observation(monkeypatch):
    reader, batch = _trained_block_case(monkeypatch)
    sizer = reader.depth_sizer(batch, reader.depth)
    prior = sizer.stats.table(sizer.context)
    sizer.interrupt()
    sizer.note_copy(15)
    assert sizer.context == 4104
    assert sizer.stats.table(sizer.context) is not prior
    assert sizer.stats.tokens == sizer.stats.ms == 0


def test_nonmonotone_block_costs_and_sparse_history(monkeypatch):
    reader, batch = _trained_block_case(monkeypatch)
    sizer = reader.depth_sizer(batch, reader.depth)
    timings = sizer.stats.table(sizer.context)[1]
    timings.update(
        {
            depth: [t, 1]
            for depth, t in enumerate((19.0, 22.0, 24.0, 28.0, 30.0, 37.0, 36.0), 1)
        }
    )
    initial = sizer._costs()
    assert initial[6] < initial[7]
    timings[6][1] = 9
    assert sizer._costs() == drafter.ConfidenceSizer._costs(sizer)
    for entry in timings.values():
        entry[1] = 8
    learned = sizer._costs()
    assert learned[6] == 37.0 and learned[7] == 36.0
    assert sizer._choose([1.0] * 7) == 7
    assert sizer._choose([1.0] * 5 + [0.01, 0.01]) == 5
    assert sizer._choose([0.01] * 7) == 1


@pytest.mark.parametrize("mode", ["same", "mismatch", "replaced", "wide"])
def test_compare_copy_without_replacing_the_ready_block(monkeypatch, mode):
    reader, batch = _trained_block_case(monkeypatch)
    sizer = reader.depth_sizer(batch, reader.depth)
    model_ids = list(range(7))
    early = SimpleNamespace(shape=(7,))
    offered = model_ids.copy()
    if mode == "wide":
        assert not sizer.offer_copy(early, list(range(15)))
        return
    if mode == "mismatch":
        offered[3] = 41
    assert sizer.offer_copy(early, offered)
    seen = early if mode != "replaced" else SimpleNamespace(shape=(7,))
    assert sizer.confirm_copy(seen, model_ids) is (mode == "same")
    assert not sizer.confirm_copy(early, model_ids)
    assert sizer.offer_copy(early, offered)
    sizer.interrupt()
    assert not sizer.confirm_copy(early, model_ids)


@pytest.mark.parametrize(
    "mode", ["match", "mismatch", "replaced", "no-read", "whole", "shared", "copy"]
)
def test_compare_prefetch_in_the_actual_host_read(monkeypatch, mode):
    reader, batch = _trained_block_case(monkeypatch)
    sizer = reader.depth_sizer(batch, reader.depth)
    bg = drafter.bg
    ids = list(range(7))
    drafts = mx.array(ids, dtype=mx.uint32)
    state = SimpleNamespace(
        drafts=drafts,
        copy_drafts=mode == "copy",
        controller=None,
        verifies_alone=mode != "shared",
        draft_lps=list(range(7)),
        draft_accept_lps=list(range(7)),
        earlier_conf=None,
        block_ids=[],
    )
    suggested = ids.copy()
    if mode == "mismatch":
        suggested[-1] = 71
    assert sizer.offer_copy(drafts, suggested)
    if mode == "replaced":
        state.drafts = mx.array(ids, dtype=mx.uint32)
    monkeypatch.setattr(bg, "_block_confidence", lambda obj: [1.0] * 7)
    monkeypatch.setattr(
        sizer, "reading", lambda width: mode not in ("no-read", "whole")
    )
    monkeypatch.setattr(sizer, "whole_block", lambda: mode == "whole")
    calls = []
    monkeypatch.setattr(sizer, "choose", lambda conf: calls.append(True) or 3)
    read = bg._read_block_depth(state, sizer, None)
    if mode == "match":
        assert read and not calls and state.copy_drafts
        assert not state.draft_lps and not state.draft_accept_lps
        assert state.block_ids == ids and state.drafts is drafts
    elif mode in ("mismatch", "replaced"):
        assert read and len(calls) == 1 and not state.copy_drafts
        assert state.drafts.tolist() == ids[:3]
        assert len(state.draft_accept_lps) == len(state.draft_lps) == 3
    else:
        assert read == (mode == "whole") and not calls
        assert state.copy_drafts == (mode == "copy")
        assert state.drafts is drafts
        if not read:
            sizer.interrupt()
    assert not sizer.confirm_copy(drafts, ids)


@pytest.mark.parametrize("n", range(2, 17))
def test_external_greedy_verify_packet(n):
    if not mx.metal.is_available():
        pytest.skip("requires Metal")
    bg = drafter.bg
    x = mx.random.normal((n, 248320), key=mx.random.key(n + 160)).astype(mx.bfloat16)
    x[0, :] = -float("inf")
    x[0, :4096] = 2.0
    x[0, 5] = 2.984375
    x[0, 1053] = 3.0
    expected = bg._logprobs(x)
    target = bg._greedy_targets(expected).tolist()
    assert target[0] == 5
    for first in sorted({0, n // 2, n - 1}):
        draft = target[:-1]
        if first < n - 1:
            draft[first] = (draft[first] + 1) % x.shape[-1]
        actual, packet = bg.greedy_verify(x, mx.array(draft, dtype=mx.uint32))
        assert packet.tolist() == [first, *target, *draft]
        assert mx.array_equal(actual.view(mx.uint16), expected.view(mx.uint16)).item()
