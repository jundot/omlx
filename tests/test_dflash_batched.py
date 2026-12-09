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
from mlx_vlm.speculative.drafters.dflash2.dflash2 import (
    DFlash2DraftModel,
    GroupedDynamicCausalConv,
)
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
from omlx.speculative.dflash import drafter as dflash_drafter
from omlx.speculative.dflash import kernels, selection, variants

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
    """lm_head must receive norm(h[:, 1:]), a fresh contiguous tensor; a
    non-contiguous slice of norm(h) takes MLX's slow 3-D quantized matmul."""

    drafter = _tiny_drafter(seed=5)
    model = drafter.model
    orig_norm = model.norm
    orig_logits = model._logits
    norm_inputs = []
    norm_outputs = []
    hidden_inputs = []

    def spy_norm(hidden):
        norm_inputs.append(hidden.shape)
        out = orig_norm(hidden)
        norm_outputs.append(out)
        return out

    def spy_logits(hidden):
        hidden_inputs.append(hidden)
        return orig_logits(hidden)

    monkeypatch.setattr(model, "norm", spy_norm)
    monkeypatch.setattr(model, "_logits", spy_logits)

    _run_cycles(drafter, [{0: (5, 2), 1: (4, 3)}])
    assert norm_inputs == [(2, BLOCK - 1, HIDDEN)]
    assert hidden_inputs[0] is norm_outputs[0]

    mx.random.seed(11)
    h = mx.random.normal((2, BLOCK, HIDDEN))
    sliced = orig_norm(h)[:, 1:]
    contiguous = orig_norm(h[:, 1:])
    mx.eval(sliced, contiguous)
    assert mx.array_equal(sliced, contiguous).item()

    bf16_norm = nn.RMSNorm(HIDDEN, eps=1e-6)
    bf16_norm.weight = orig_norm.weight.astype(mx.bfloat16)
    bf16_h = h.astype(mx.bfloat16)
    sliced = bf16_norm(bf16_h)[:, 1:]
    contiguous = bf16_norm(bf16_h[:, 1:])
    mx.eval(sliced, contiguous)
    assert mx.array_equal(sliced, contiguous).item()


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
    request = SimpleNamespace(prompt_token_ids=tokens[:9] + [1, 2, 3], request_id="b")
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


def _bit_view(arr: mx.array) -> mx.array:
    return (
        arr.view(mx.uint16)
        if arr.dtype in (mx.bfloat16, mx.float16)
        else arr.view(mx.uint32)
    )


@pytest.mark.parametrize(
    "dtype, res_dtype, hidden_size, group_size",
    [
        (mx.bfloat16, mx.bfloat16, 256, 16),
        (mx.float16, mx.float16, 256, 16),
        (mx.float16, mx.float32, 256, 16),
        (mx.float32, mx.float32, 32, 8),
        (mx.bfloat16, mx.bfloat16, 30, 6),
        (mx.float16, mx.float32, 30, 6),
        (mx.bfloat16, mx.bfloat16, 24, 6),
    ],
    ids=[
        "vec4-bf16",
        "vec4-fp16",
        "vec4-wide-fp16-fp32",
        "vec4-fp32",
        "scalar-bf16-h30",
        "scalar-wide-fp16-fp32-h30",
        "scalar-bf16-h24-gs6",
    ],
)
def test_conv_finish_add_is_bit_exact_across_dtypes_and_wide_fp16(
    dtype, res_dtype, hidden_size, group_size
):
    mx.random.seed(17)
    kernel_size = 2
    groups = hidden_size // group_size
    wide = dtype == mx.float16 and res_dtype == mx.float32
    conv = GroupedDynamicCausalConv(hidden_size, kernel_size, group_size)
    conv.base_kernel = (
        mx.random.normal((2, kernel_size, hidden_size)) * (8.0 if wide else 0.5)
    ).astype(dtype)
    conv.kernel_projection.weight = (
        mx.random.normal((2 * kernel_size * groups, hidden_size)) * 0.05
    ).astype(dtype)

    x = mx.random.normal((3, BLOCK, hidden_size)).astype(dtype)
    expected_prep, dynamic = conv.prepare(x)
    got_prep, packed = kernels.conv_prepare(conv, x)
    assert got_prep.dtype == dtype
    assert mx.array_equal(got_prep, expected_prep).item()
    assert mx.array_equal(_bit_view(got_prep), _bit_view(expected_prep)).item()

    if wide:
        y = mx.clip(
            mx.random.normal((3, BLOCK, hidden_size)) * 12000.0, -30000.0, 30000.0
        ).astype(dtype)
        residual = (mx.random.normal((3, BLOCK, hidden_size)) * 40000.0).astype(
            res_dtype
        )
    else:
        y = (mx.random.normal((3, BLOCK, hidden_size)) * 0.5).astype(dtype)
        residual = mx.random.normal((3, BLOCK, hidden_size)).astype(res_dtype)

    expected = residual + conv.finish(y.astype(res_dtype), dynamic)
    got = kernels.conv_finish_add(conv, y, packed, residual)
    mx.eval(expected, got)
    assert got.dtype == res_dtype
    if wide:
        assert mx.all(mx.isfinite(got)).item()
        assert mx.max(mx.abs(got)).item() > 65504.0
    assert mx.array_equal(got, expected).item()
    assert mx.array_equal(_bit_view(got), _bit_view(expected)).item()


@pytest.mark.parametrize("kernel_size", [1, 2, 4])
@pytest.mark.parametrize("length", [1, 4, 8])
@pytest.mark.parametrize("batch", [1, 4, 8])
def test_conv_vec4_and_scalar_paths_match_bit_for_bit(kernel_size, length, batch):
    hidden_size, group_size = 32, 8
    groups = hidden_size // group_size
    scalar_no_add = kernels._conv_kernel(False, False)
    scalar_add = kernels._conv_kernel(False, True)

    for dtype, res_dtype in ((mx.bfloat16, mx.bfloat16), (mx.float16, mx.float32)):
        mx.random.seed(100 * kernel_size + 10 * length + batch)
        conv = GroupedDynamicCausalConv(hidden_size, kernel_size, group_size)
        conv.base_kernel = (
            mx.random.normal((2, kernel_size, hidden_size)) * 0.5
        ).astype(dtype)
        conv.kernel_projection.weight = (
            mx.random.normal((2 * kernel_size * groups, hidden_size)) * 0.05
        ).astype(dtype)
        x = mx.random.normal((batch, length, hidden_size)).astype(dtype)
        y = mx.random.normal((batch, length, hidden_size)).astype(dtype)
        residual = mx.random.normal((batch, length, hidden_size)).astype(res_dtype)

        vec4_prep, packed = kernels.conv_prepare(conv, x)
        vec4_fin = kernels.conv_finish(conv, y, packed)
        vec4_add = kernels.conv_finish_add(conv, y, packed, residual)

        total = batch * length * hidden_size
        tg = (min(256, total), 1, 1)
        (scalar_prep,) = scalar_no_add(
            inputs=[x, packed, conv.base_kernel],
            template=[
                ("XT", x.dtype),
                ("BT", conv.base_kernel.dtype),
                ("OT", x.dtype),
                ("H", hidden_size),
                ("L", length),
                ("GS", group_size),
                ("G", groups),
                ("KS", kernel_size),
                ("SET", 0),
            ],
            grid=(total, 1, 1),
            threadgroup=tg,
            output_shapes=[x.shape],
            output_dtypes=[x.dtype],
        )
        (scalar_fin,) = scalar_no_add(
            inputs=[y, packed, conv.base_kernel],
            template=[
                ("XT", y.dtype),
                ("BT", conv.base_kernel.dtype),
                ("OT", y.dtype),
                ("H", hidden_size),
                ("L", length),
                ("GS", group_size),
                ("G", groups),
                ("KS", kernel_size),
                ("SET", 1),
            ],
            grid=(total, 1, 1),
            threadgroup=tg,
            output_shapes=[y.shape],
            output_dtypes=[y.dtype],
        )
        (scalar_res,) = scalar_add(
            inputs=[y, packed, conv.base_kernel, residual],
            template=[
                ("XT", y.dtype),
                ("BT", conv.base_kernel.dtype),
                ("OT", residual.dtype),
                ("H", hidden_size),
                ("L", length),
                ("GS", group_size),
                ("G", groups),
                ("KS", kernel_size),
                ("SET", 1),
            ],
            grid=(total, 1, 1),
            threadgroup=tg,
            output_shapes=[residual.shape],
            output_dtypes=[residual.dtype],
        )
        mx.eval(vec4_prep, scalar_prep, vec4_fin, scalar_fin, vec4_add, scalar_res)
        assert mx.array_equal(_bit_view(vec4_prep), _bit_view(scalar_prep)).item()
        assert mx.array_equal(_bit_view(vec4_fin), _bit_view(scalar_fin)).item()
        assert mx.array_equal(_bit_view(vec4_add), _bit_view(scalar_res)).item()


@pytest.mark.parametrize("dtype", [mx.float32, mx.float16], ids=["fp32", "wide-fp16"])
def test_drafter_uses_conv_finish_add_for_attention_and_mlp(dtype, monkeypatch):
    drafter = _as_dtype(_tiny_drafter(seed=2), dtype)
    add_calls = []
    finish_calls = []
    orig_add = kernels.conv_finish_add
    orig_finish = kernels.conv_finish

    def spy_add(conv, hidden, dynamic, residual):
        add_calls.append((hidden.dtype, residual.dtype))
        return orig_add(conv, hidden, dynamic, residual)

    def spy_finish(conv, hidden, dynamic):
        finish_calls.append(hidden.dtype)
        return orig_finish(conv, hidden, dynamic)

    monkeypatch.setattr(kernels, "conv_finish_add", spy_add)
    monkeypatch.setattr(kernels, "conv_finish", spy_finish)

    _run_cycles(drafter, [{0: (3, 1), 1: (2, 4)}])
    assert len(add_calls) == 2 * len(drafter.model.layers)
    assert finish_calls == []
    if dtype == mx.float16:
        assert all(
            hidden_dt == mx.float16 and res_dt == mx.float32
            for hidden_dt, res_dt in add_calls
        )


def test_conv_launch_selects_vec4_and_preserves_mixed_base_dtype():
    assert kernels._conv_launch(
        (2, 4, 32), 8, 2, mx.bfloat16, mx.bfloat16, mx.bfloat16, 0, False
    )[0] is kernels._conv_kernel(True, False)
    assert kernels._conv_launch(
        (2, 4, 24), 6, 2, mx.bfloat16, mx.bfloat16, mx.bfloat16, 0, False
    )[0] is kernels._conv_kernel(False, False)

    mx.random.seed(23)
    conv = GroupedDynamicCausalConv(32, 2, 8)
    conv.base_kernel = (mx.random.normal((2, 2, 32)) * 0.5).astype(mx.float16)
    conv.kernel_projection.weight = (mx.random.normal((16, 32)) * 0.05).astype(
        mx.float16
    )
    x = mx.random.normal((2, 4, 32)).astype(mx.float16)
    y = mx.random.normal((2, 4, 32)).astype(mx.float16)
    _, dynamic = conv.prepare(x)
    _, packed = kernels.conv_prepare(conv, x)
    expected = conv.finish(y.astype(mx.float32), dynamic)
    got = kernels.conv_finish(conv, y.astype(mx.float32), packed)
    mx.eval(expected, got)
    assert mx.array_equal(_bit_view(got), _bit_view(expected)).item()


def test_conv_launch_template_omits_redundant_add_res():
    template = kernels._conv_launch(
        (1, 4, 32), 8, 2, mx.bfloat16, mx.bfloat16, mx.bfloat16, 1, True
    )[1]
    assert "ADD_RES" not in dict(template)


def test_resolve_block_size_clamps_to_trained_block_and_mtp_limit():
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


def test_batched_scatter_handles_uniform_ragged_zero_length_and_wrap():
    """Batched scatter matches per-row drafting across uniform, ragged, zero-length,
    wrap-around, window=1, and predraft adopt/discard paths."""
    cap = WINDOW - 1 + BLOCK
    base_arr_zero = mx.array([0, 0], dtype=mx.int32)
    assert (
        dflash_drafter._scatter_plan([0, 0], [0, 0], cap, 1, 2, base_arr_zero) is None
    )

    u_bases = [10, 12, 14, 0]
    u_plan = dflash_drafter._scatter_plan(
        u_bases, [4, 4, 4, 4], cap, 4, 2, mx.array(u_bases, dtype=mx.int32)
    )
    assert u_plan is not None and u_plan[0] == "uniform"
    assert u_plan[1].tolist() == [[(b + j) % cap for j in range(4)] for b in u_bases]
    assert u_plan[2].tolist() == [[b + j for j in range(4)] for b in u_bases]
    assert u_plan[3].shape == (4, 1, 4, 1)

    r_bases = [12, 3, 14, 11]
    r_lens = [5, 0, 2, 7]
    r_plan = dflash_drafter._scatter_plan(
        r_bases, r_lens, cap, 7, 2, mx.array(r_bases, dtype=mx.int32)
    )
    assert r_plan is not None and r_plan[0] == "ragged"
    _, r_rows, r_slots, r_pos, kv_rows, kv_heads, kv_slots, kv_src = r_plan
    assert r_rows.tolist() == [0] * 5 + [2] * 2 + [3] * 7
    assert r_slots.tolist() == (
        [(12 + j) % cap for j in range(5)]
        + [(14 + j) % cap for j in range(2)]
        + [(11 + j) % cap for j in range(7)]
    )
    assert r_pos.tolist() == (
        list(range(12, 17)) + list(range(14, 16)) + list(range(11, 18))
    )
    assert len(kv_rows) == sum(r_lens) * 2
    assert set(kv_heads.tolist()) == {0, 1}
    assert kv_slots.shape == kv_src.shape == (sum(r_lens) * 2,)

    # (a) B=4 uniform lengths wrapping past capacity.
    uniform_plan = [
        {0: (4, 3), 1: (4, 5), 2: (4, 7), 3: (4, 9)},
        {0: (4, 11), 1: (4, 13), 2: (4, 15), 3: (4, 17)},
        {0: (4, 19), 1: (4, 21), 2: (4, 23), 3: (4, 25)},
        {0: (4, 27), 1: (4, 29), 2: (4, 31), 3: (4, 33)},
        {0: (4, 35), 1: (4, 37), 2: (4, 39), 3: (4, 41)},
    ]
    expected_u = [{} for _ in uniform_plan]
    for uid in range(4):
        alone = _tiny_drafter(seed=11)
        for c, rows in enumerate(uniform_plan):
            expected_u[c].update(
                _run_cycles(alone, [{uid: rows[uid]}], cycle_offset=c)[0]
            )
    batched_u = _tiny_drafter(seed=11)
    assert _run_cycles(batched_u, uniform_plan) == expected_u
    assert batched_u.context_length(0) == 20

    # (b) B=4 ragged lengths [5, 0, 2, 7] (with a zero-length row) across wrap boundary.
    def make_ctx(n, seed):
        if n == 0:
            return mx.zeros((1, 0, HIDDEN * len(TARGET_LAYER_IDS)))
        return mx.concatenate(_captured(n, seed=seed), axis=-1)

    seed_lens = [12, 13, 14, 11]
    ragged_steps = [([5, 0, 2, 7], [2, 4, 6, 8]), ([0, 3, 6, 1], [10, 12, 14, 16])]
    alone_out = [[None] * 4 for _ in ragged_steps]
    for uid in range(4):
        alone = _tiny_drafter(seed=12)
        alone._draft_batched(
            [
                (
                    SimpleNamespace(uid=uid),
                    alone._row(uid),
                    make_ctx(seed_lens[uid], seed=800 + uid),
                    mx.array([uid + 1], dtype=mx.int32),
                    None,
                )
            ]
        )
        for s_idx, (lens, anchors) in enumerate(ragged_steps):
            prop = alone._draft_batched(
                [
                    (
                        SimpleNamespace(uid=uid),
                        alone._row(uid),
                        make_ctx(lens[uid], seed=900 + s_idx * 10 + uid),
                        mx.array([anchors[uid]], dtype=mx.int32),
                        None,
                    )
                ]
            )
            alone_out[s_idx][uid] = prop[0][0].tolist()

    batched_r = _tiny_drafter(seed=12)
    batched_r._draft_batched(
        [
            (
                SimpleNamespace(uid=uid),
                batched_r._row(uid),
                make_ctx(seed_lens[uid], seed=800 + uid),
                mx.array([uid + 1], dtype=mx.int32),
                None,
            )
            for uid in range(4)
        ]
    )
    row1_pos_before = mx.array(batched_r._cohort.pos[1])
    row1_k0_before = mx.array(batched_r._cohort.keys[0][1, :, : batched_r.capacity, :])
    mx.eval(row1_pos_before, row1_k0_before)
    for s_idx, (lens, anchors) in enumerate(ragged_steps):
        props = batched_r._draft_batched(
            [
                (
                    SimpleNamespace(uid=uid),
                    batched_r._row(uid),
                    make_ctx(lens[uid], seed=900 + s_idx * 10 + uid),
                    mx.array([anchors[uid]], dtype=mx.int32),
                    None,
                )
                for uid in range(4)
            ]
        )
        assert [p[0].tolist() for p in props] == alone_out[s_idx]
        if s_idx == 0:
            # Zero-length row 1 ring slots must not be overwritten by neighboring rows.
            assert mx.array_equal(batched_r._cohort.pos[1], row1_pos_before).item()
            assert mx.array_equal(
                batched_r._cohort.keys[0][1, :, : batched_r.capacity, :],
                row1_k0_before,
            ).item()

    # (c) window == 1 (ring_slots == 0, sum(lengths) == 0).
    w1_plan = [{0: (3, 1), 1: (2, 2)}, {0: (4, 5), 1: (4, 6)}]
    expected_w1 = [{} for _ in w1_plan]
    for uid in (0, 1):
        alone = _tiny_drafter(seed=13)
        alone._window_size = 1
        for c, rows in enumerate(w1_plan):
            expected_w1[c].update(
                _run_cycles(alone, [{uid: rows[uid]}], cycle_offset=c)[0]
            )
    batched_w1 = _tiny_drafter(seed=13)
    batched_w1._window_size = 1
    assert _run_cycles(batched_w1, w1_plan) == expected_w1
    assert mx.all(batched_w1._cohort.pos == -1).item()

    # (d) predraft_batch (commit=False) with adopt and discard across wrap,
    # covering both uniform (unfed=[0,0,0,0]) and ragged (unfed=[2,0,1,0]).
    step_counts = [[2, 4, 1, 3], [3, 1, 4, 2], [4, 2, 3, 1]]
    for ragged in (False, True):
        unfed_init = [2, 0, 1, 0] if ragged else [0, 0, 0, 0]
        for mode in ("adopt", "discard"):
            plain = _tiny_drafter(seed=14)
            other = _tiny_drafter(seed=14)
            for d in (plain, other):
                init_jobs = []
                for uid in range(4):
                    d.seed(uid, _captured(WINDOW - 3, seed=70 + uid))
                    st = SimpleNamespace(
                        uid=uid, drafts=None, draft_lps=None, draft_accept_lps=None
                    )
                    init_jobs.append(
                        (None, st, [], mx.array([uid + 2], dtype=mx.uint32), None)
                    )
                d.draft(init_jobs)

            for step, counts in enumerate(step_counts):
                caps = [_captured(BLOCK, seed=600 + step * 10 + u) for u in range(4)]
                anchors = [step * 4 + u + 3 for u in range(4)]
                if step == 0 and ragged:
                    for u, extra in enumerate(unfed_init):
                        if extra:
                            extra_cap = _captured(extra, seed=650 + u)
                            plain.seed(u, extra_cap)
                            other.seed(u, extra_cap)

                plain_states = []
                plain_jobs = []
                for u in range(4):
                    st = SimpleNamespace(
                        uid=u, drafts=None, draft_lps=None, draft_accept_lps=None
                    )
                    plain_states.append(st)
                    plain_jobs.append(
                        (
                            None,
                            st,
                            [c[:, : counts[u]] for c in caps[u]],
                            mx.array([anchors[u]], dtype=mx.uint32),
                            None,
                        )
                    )
                plain.draft(plain_jobs)
                expected_drafts = [st.drafts.tolist() for st in plain_states]

                pos_snap = mx.array(other._cohort.pos)
                k0_snap = mx.array(other._cohort.keys[0][:, :, : other.capacity, :])
                feds_snap = mx.array(
                    [other._row(u).fed for u in range(4)], dtype=mx.int32
                )
                live_mask = (
                    (pos_snap >= 0)
                    & (pos_snap >= (feds_snap - other.ring_slots)[:, None])
                    & (pos_snap < feds_snap[:, None])
                )[:, None, :, None]
                mx.eval(pos_snap, k0_snap, live_mask)

                other_states = [
                    SimpleNamespace(
                        uid=u, drafts=None, draft_lps=None, draft_accept_lps=None
                    )
                    for u in range(4)
                ]
                items = [
                    (
                        None,
                        other_states[u],
                        caps[u],
                        mx.array([counts[u]], dtype=mx.int32),
                        mx.array([anchors[u]], dtype=mx.int32),
                    )
                    for u in range(4)
                ]
                assert other.predraft_batch(items)
                # commit=False must leave cohort pos and live committed ring slots untouched.
                assert mx.array_equal(other._cohort.pos, pos_snap).item()
                k0_cur = other._cohort.keys[0][:, :, : other.capacity, :]
                assert mx.all(mx.where(live_mask, k0_cur == k0_snap, True)).item()

                if mode == "adopt":
                    other.adopt_predraft_batch(other_states, counts)
                else:
                    other.discard_predraft()
                    assert mx.array_equal(other._cohort.pos, pos_snap).item()
                    k0_cur = other._cohort.keys[0][:, :, : other.capacity, :]
                    assert mx.all(mx.where(live_mask, k0_cur == k0_snap, True)).item()
                    fallback_jobs = [
                        (
                            None,
                            other_states[u],
                            [c[:, : counts[u]] for c in caps[u]],
                            mx.array([anchors[u]], dtype=mx.uint32),
                            None,
                        )
                        for u in range(4)
                    ]
                    other.draft(fallback_jobs)
                assert [st.drafts.tolist() for st in other_states] == expected_drafts
            for u in range(4):
                assert other.context_length(u) == plain.context_length(u)


def test_batched_scatter_uses_single_op_per_layer_not_per_row_loop(monkeypatch):
    """Uniform B=4 issues 1 pos + 2*L KV put_along_axis ops; ragged builds one plan
    and issues 1 scatter per ring tensor (never B per-row scatters)."""
    drafter = _tiny_drafter(seed=15)
    num_layers = len(drafter.model.layers)
    attn = drafter.model.layers[0].self_attn
    put_calls = []
    orig_put = mx.put_along_axis

    def spy_put(arr, indices, values, axis=None):
        put_calls.append((arr.shape, indices.shape, values.shape, axis))
        return orig_put(arr, indices, values, axis=axis)

    monkeypatch.setattr(mx, "put_along_axis", spy_put)

    # Uniform B=4 step: 1 pos call (axis=1) + 2*num_layers KV calls (axis=2).
    _run_cycles(drafter, [{0: (4, 1), 1: (4, 2), 2: (4, 3), 3: (4, 4)}])
    assert len(put_calls) == 1 + 2 * num_layers
    pos_calls = [c for c in put_calls if c[3] == 1]
    kv_calls = [c for c in put_calls if c[3] == 2]
    assert len(pos_calls) == 1
    assert pos_calls[0][:2] == ((4, drafter.capacity), (4, 4))
    assert len(kv_calls) == 2 * num_layers
    for arr_shape, idx_shape, val_shape, _ in kv_calls:
        assert arr_shape == (
            4,
            attn.n_kv_heads,
            drafter.capacity + drafter.block_size,
            attn.head_dim,
        )
        assert idx_shape == (4, 1, 4 + drafter.block_size, 1)
        assert val_shape == (
            4,
            attn.n_kv_heads,
            4 + drafter.block_size,
            attn.head_dim,
        )

    # Ragged B=4 step: 0 put_along_axis calls, 1 plan ("ragged"), 2*L ring scatters.
    put_calls.clear()
    plan_modes = []
    ring_calls = []
    orig_plan = dflash_drafter._scatter_plan
    orig_ring = dflash_drafter._scatter_ring

    def spy_plan(*args, **kwargs):
        res = orig_plan(*args, **kwargs)
        plan_modes.append(None if res is None else res[0])
        return res

    def spy_ring(ring, ctx, plan):
        ring_calls.append(None if plan is None else plan[0])
        return orig_ring(ring, ctx, plan)

    monkeypatch.setattr(dflash_drafter, "_scatter_plan", spy_plan)
    monkeypatch.setattr(dflash_drafter, "_scatter_ring", spy_ring)

    _run_cycles(drafter, [{0: (5, 2), 1: (1, 3), 2: (2, 4), 3: (7, 5)}])
    assert put_calls == []
    assert plan_modes == ["ragged"]
    assert ring_calls == ["ragged"] * (2 * num_layers)

    # window == 1 (all-zero lengths): 0 put_along_axis calls, plan is None.
    put_calls.clear()
    plan_modes.clear()
    ring_calls.clear()
    w1 = _tiny_drafter(seed=15)
    w1._window_size = 1
    _run_cycles(w1, [{0: (3, 1), 1: (2, 2)}])
    assert put_calls == []
    assert plan_modes == [None]
    assert ring_calls == [None] * (2 * num_layers)


def test_draft_batched_uses_ring_plus_tail_without_full_ring_concat(monkeypatch):
    """Active cohorts keep (B, n_kv, capacity + block_size, D) buffers and never
    call mx.concatenate on ring-sized tensors (DFlash2 B=1/B=4 + DSpark anchor_slot)."""
    orig_concat = mx.concatenate
    orig_pad = mx.pad
    forbidden_calls = []
    pad_calls = []

    def guarded_concat(arrays, axis=0, **kwargs):
        for arr in arrays:
            if arr.ndim == 4 and int(arr.shape[2]) >= cap_limit:
                forbidden_calls.append((arr.shape, axis))
                raise AssertionError(
                    f"full-ring mx.concatenate forbidden: shape={arr.shape}, axis={axis}"
                )
        return orig_concat(arrays, axis=axis, **kwargs)

    def guarded_pad(array, pad_width, mode="constant", **kwargs):
        if array.ndim == 4:
            pad_calls.append(array.shape)
        return orig_pad(array, pad_width, mode=mode, **kwargs)

    # (a) DFlash2 B=1 and B=4 multi-cycle draft + predraft across wrap boundary.
    plans = [
        (
            1,
            [{0: (5, 2)}, {0: (4, 5)}, {0: (4, 9)}, {0: (4, 13)}, {0: (4, 17)}],
        ),
        (
            4,
            [
                {0: (5, 1), 1: (4, 2), 2: (6, 3), 3: (4, 4)},
                {0: (4, 5), 1: (4, 6), 2: (4, 7), 3: (4, 8)},
                {0: (4, 9), 1: (4, 10), 2: (4, 11), 3: (4, 12)},
                {0: (4, 13), 1: (4, 14), 2: (4, 15), 3: (4, 16)},
            ],
        ),
    ]
    for batch, plan in plans:
        expected = [{} for _ in plan]
        for uid in range(batch):
            alone = _tiny_drafter(seed=21 + batch)
            for c, rows in enumerate(plan):
                expected[c].update(
                    _run_cycles(alone, [{uid: rows[uid]}], cycle_offset=c)[0]
                )
        drafter = _tiny_drafter(seed=21 + batch)
        cap_limit = drafter.capacity
        pad_calls.clear()
        with monkeypatch.context() as mp:
            mp.setattr(mx, "concatenate", guarded_concat)
            mp.setattr(mx, "pad", guarded_pad)
            got = _run_cycles(drafter, plan)
            assert got == expected
            assert drafter._cohort is not None
            for layer_k, layer_v in zip(drafter._cohort.keys, drafter._cohort.values):
                assert int(layer_k.shape[2]) == drafter.capacity + drafter.block_size
                assert int(layer_v.shape[2]) == drafter.capacity + drafter.block_size
            # Also exercise predraft_batch + adopt under the same concat guard.
            st_list = [
                SimpleNamespace(
                    uid=u, drafts=None, draft_lps=None, draft_accept_lps=None
                )
                for u in range(batch)
            ]
            items = [
                (
                    None,
                    st_list[u],
                    _captured(BLOCK, seed=1100 + batch * 10 + u),
                    mx.array([2], dtype=mx.int32),
                    mx.array([30 + u], dtype=mx.int32),
                )
                for u in range(batch)
            ]
            assert drafter.predraft_batch(items)
            drafter.adopt_predraft_batch(st_list, [2] * batch)
            assert drafter._cohort.keys[0].shape[2] == (
                drafter.capacity + drafter.block_size
            )
            assert len(pad_calls) == 2 * len(drafter.model.layers)
    assert forbidden_calls == []

    # (b) DSpark anchor_slot=True (local block == block_size - 1 < tail alloc).
    dspark_plan = [
        {0: (5, 2), 1: (4, 3)},
        {0: (4, 6), 1: (4, 7)},
        {0: (4, 10), 1: (4, 11)},
        {0: (4, 14), 1: (4, 15)},
    ]
    expected_ds = [{} for _ in dspark_plan]
    for uid in (0, 1):
        alone = _tiny_dspark_drafter(seed=29)
        for c, rows in enumerate(dspark_plan):
            expected_ds[c].update(
                _run_cycles(alone, [{uid: rows[uid]}], cycle_offset=c)[0]
            )
    dspark = _tiny_dspark_drafter(seed=29)
    assert bool(getattr(dspark.model.config, "sample_from_anchor", False))
    cap_limit = dspark.capacity
    pad_calls.clear()
    with monkeypatch.context() as mp:
        mp.setattr(mx, "concatenate", guarded_concat)
        mp.setattr(mx, "pad", guarded_pad)
        assert _run_cycles(dspark, dspark_plan) == expected_ds
        assert dspark._cohort is not None
        assert int(dspark._cohort.keys[0].shape[2]) == (
            dspark.capacity + dspark.block_size
        )
        assert int(dspark._cohort.values[0].shape[2]) == (
            dspark.capacity + dspark.block_size
        )
        assert len(pad_calls) == 2 * len(dspark.model.layers)
    assert forbidden_calls == []


def test_predraft_discard_preserves_ring_on_both_donated_and_overflow_unfed(
    monkeypatch,
):
    """Case A (unfed=0, can_donate=True): predraft donates in place, keeps cohort.pos
    immutable, clears cohort slots before scatter, and discard+smaller/zero draft or
    adopt matches plain oracle.
    Case B (unfed=2 overflow on wrapped ring, can_donate=False): cohort.keys/values
    stay bit-identical on predraft+discard, and commit=True clears stale _predraft."""

    def _make_pair(seed):
        plain = _tiny_drafter(seed=seed)
        other = _tiny_drafter(seed=seed)
        for d in (plain, other):
            jobs = []
            for uid in range(4):
                # Fill past ring_slots so ring is wrapped (min(fed, slots) == slots).
                d.seed(uid, _captured(WINDOW - 1, seed=310 + uid))
                st = SimpleNamespace(
                    uid=uid, drafts=None, draft_lps=None, draft_accept_lps=None
                )
                jobs.append((None, st, [], mx.array([uid + 1], dtype=mx.uint32), None))
            d.draft(jobs)
        return plain, other

    # Case A: unfed=0, can_donate=True (adopt + discard -> smaller count + n=0).
    plain_a, other_a = _make_pair(seed=31)
    seen_slot_states = []
    orig_put = mx.put_along_axis

    def spy_put(arr, indices, values, axis=None):
        # Verify cohort slots are cleared to None before KV ring scatter when donating.
        if axis == 2 and other_a._cohort is not None:
            seen_slot_states.append(
                (
                    any(k is None for k in other_a._cohort.keys),
                    any(v is None for v in other_a._cohort.values),
                )
            )
        return orig_put(arr, indices, values, axis=axis)

    with monkeypatch.context() as mp:
        mp.setattr(mx, "put_along_axis", spy_put)
        caps = [_captured(BLOCK, seed=1200 + u) for u in range(4)]
        pos_snap = mx.array(other_a._cohort.pos)
        mx.eval(pos_snap)
        states_a = [
            SimpleNamespace(uid=u, drafts=None, draft_lps=None, draft_accept_lps=None)
            for u in range(4)
        ]
        items_a = [
            (
                None,
                states_a[u],
                caps[u],
                mx.array([2], dtype=mx.int32),
                mx.array([40 + u], dtype=mx.int32),
            )
            for u in range(4)
        ]
        assert other_a.predraft_batch(items_a)
        assert other_a._predraft is not None
        assert other_a._predraft.keys is None
        assert other_a._predraft.values is None
        assert seen_slot_states and all(
            k_none and v_none for k_none, v_none in seen_slot_states
        )
        assert mx.array_equal(other_a._cohort.pos, pos_snap).item()

        # Discard, then draft with n=0 (direct _draft_batched) and compare to plain.
        other_a.discard_predraft()
        assert other_a._predraft is None
        assert mx.array_equal(other_a._cohort.pos, pos_snap).item()
        zero_ctx = mx.zeros((1, 0, HIDDEN * len(TARGET_LAYER_IDS)))
        p_plain_0 = plain_a._draft_batched(
            [
                (
                    SimpleNamespace(uid=u),
                    plain_a._row(u),
                    zero_ctx,
                    mx.array([50 + u], dtype=mx.int32),
                    None,
                )
                for u in range(4)
            ]
        )
        p_other_0 = other_a._draft_batched(
            [
                (
                    SimpleNamespace(uid=u),
                    other_a._row(u),
                    zero_ctx,
                    mx.array([50 + u], dtype=mx.int32),
                    None,
                )
                for u in range(4)
            ]
        )
        assert [p[0].tolist() for p in p_other_0] == [p[0].tolist() for p in p_plain_0]

        # Now draft with smaller counts [1, 2, 1, 3] after the discarded predraft.
        small_counts = [1, 2, 1, 3]
        plain_st = [
            SimpleNamespace(uid=u, drafts=None, draft_lps=None, draft_accept_lps=None)
            for u in range(4)
        ]
        other_st = [
            SimpleNamespace(uid=u, drafts=None, draft_lps=None, draft_accept_lps=None)
            for u in range(4)
        ]
        plain_a.draft(
            [
                (
                    None,
                    plain_st[u],
                    [c[:, : small_counts[u]] for c in caps[u]],
                    mx.array([20 + u], dtype=mx.uint32),
                    None,
                )
                for u in range(4)
            ]
        )
        other_a.draft(
            [
                (
                    None,
                    other_st[u],
                    [c[:, : small_counts[u]] for c in caps[u]],
                    mx.array([20 + u], dtype=mx.uint32),
                    None,
                )
                for u in range(4)
            ]
        )
        assert [s.drafts.tolist() for s in other_st] == [
            s.drafts.tolist() for s in plain_st
        ]

        # Now adopt a donated predraft (pre.keys is None -> cohort.keys stays intact).
        caps2 = [_captured(BLOCK, seed=1250 + u) for u in range(4)]
        adopt_counts = [3, 1, 4, 2]
        plain_st2 = [
            SimpleNamespace(uid=u, drafts=None, draft_lps=None, draft_accept_lps=None)
            for u in range(4)
        ]
        plain_a.draft(
            [
                (
                    None,
                    plain_st2[u],
                    [c[:, : adopt_counts[u]] for c in caps2[u]],
                    mx.array([25 + u], dtype=mx.uint32),
                    None,
                )
                for u in range(4)
            ]
        )
        other_st2 = [
            SimpleNamespace(uid=u, drafts=None, draft_lps=None, draft_accept_lps=None)
            for u in range(4)
        ]
        assert other_a.predraft_batch(
            [
                (
                    None,
                    other_st2[u],
                    caps2[u],
                    mx.array([adopt_counts[u]], dtype=mx.int32),
                    mx.array([25 + u], dtype=mx.int32),
                )
                for u in range(4)
            ]
        )
        assert other_a._predraft.keys is None
        other_a.adopt_predraft_batch(other_st2, adopt_counts)
        assert other_a._cohort.keys is not None and other_a._cohort.values is not None
        assert [s.drafts.tolist() for s in other_st2] == [
            s.drafts.tolist() for s in plain_st2
        ]
        # Follow-up draft after adopted donated predraft also matches oracle.
        caps3 = [_captured(2, seed=1280 + u) for u in range(4)]
        p_st3 = [
            SimpleNamespace(uid=u, drafts=None, draft_lps=None, draft_accept_lps=None)
            for u in range(4)
        ]
        o_st3 = [
            SimpleNamespace(uid=u, drafts=None, draft_lps=None, draft_accept_lps=None)
            for u in range(4)
        ]
        plain_a.draft(
            [
                (None, p_st3[u], caps3[u], mx.array([30 + u], dtype=mx.uint32), None)
                for u in range(4)
            ]
        )
        other_a.draft(
            [
                (None, o_st3[u], caps3[u], mx.array([30 + u], dtype=mx.uint32), None)
                for u in range(4)
            ]
        )
        assert [s.drafts.tolist() for s in o_st3] == [s.drafts.tolist() for s in p_st3]

    # Case B: unfed=2 on wrapped ring (min(fed, slots) + unfed + block > capacity
    # -> can_donate=False). Ring buffers must remain bit-identical on discard.
    plain_b, other_b = _make_pair(seed=32)
    extra = _captured(2, seed=1300)
    plain_b.seed(0, extra)
    other_b.seed(0, extra)
    k0_snap = mx.array(other_b._cohort.keys[0])
    v0_snap = mx.array(other_b._cohort.values[0])
    pos_b_snap = mx.array(other_b._cohort.pos)
    mx.eval(k0_snap, v0_snap, pos_b_snap)

    caps_b = [_captured(BLOCK, seed=1310 + u) for u in range(4)]
    states_b = [
        SimpleNamespace(uid=u, drafts=None, draft_lps=None, draft_accept_lps=None)
        for u in range(4)
    ]
    assert other_b.predraft_batch(
        [
            (
                None,
                states_b[u],
                caps_b[u],
                mx.array([2], dtype=mx.int32),
                mx.array([35 + u], dtype=mx.int32),
            )
            for u in range(4)
        ]
    )
    assert other_b._predraft is not None
    assert other_b._predraft.keys is not None
    assert other_b._predraft.values is not None
    assert mx.array_equal(other_b._cohort.keys[0], k0_snap).item()
    assert mx.array_equal(other_b._cohort.values[0], v0_snap).item()
    assert mx.array_equal(other_b._cohort.pos, pos_b_snap).item()

    other_b.discard_predraft()
    assert mx.array_equal(other_b._cohort.keys[0], k0_snap).item()
    assert mx.array_equal(other_b._cohort.values[0], v0_snap).item()
    assert mx.array_equal(other_b._cohort.pos, pos_b_snap).item()

    # Subsequent draft with 1 new row each matches plain oracle.
    p_st_b = [
        SimpleNamespace(uid=u, drafts=None, draft_lps=None, draft_accept_lps=None)
        for u in range(4)
    ]
    o_st_b = [
        SimpleNamespace(uid=u, drafts=None, draft_lps=None, draft_accept_lps=None)
        for u in range(4)
    ]
    plain_b.draft(
        [
            (
                None,
                p_st_b[u],
                [c[:, :1] for c in caps_b[u]],
                mx.array([40 + u], dtype=mx.uint32),
                None,
            )
            for u in range(4)
        ]
    )
    other_b.draft(
        [
            (
                None,
                o_st_b[u],
                [c[:, :1] for c in caps_b[u]],
                mx.array([40 + u], dtype=mx.uint32),
                None,
            )
            for u in range(4)
        ]
    )
    assert [s.drafts.tolist() for s in o_st_b] == [s.drafts.tolist() for s in p_st_b]

    # Case B stale _predraft cleared before scatter when commit=True runs without discard.
    extra2 = _captured(2, seed=1350)
    other_b.seed(0, extra2)
    assert other_b.predraft_batch(
        [
            (
                None,
                states_b[u],
                caps_b[u],
                mx.array([2], dtype=mx.int32),
                mx.array([45 + u], dtype=mx.int32),
            )
            for u in range(4)
        ]
    )
    assert other_b._predraft is not None
    predraft_during_scatter = []
    orig_scatter = dflash_drafter._scatter_ring

    def spy_predraft_cleared(ring, ctx, plan):
        predraft_during_scatter.append(other_b._predraft)
        return orig_scatter(ring, ctx, plan)

    with monkeypatch.context() as mp:
        mp.setattr(dflash_drafter, "_scatter_ring", spy_predraft_cleared)
        other_b.draft(
            [
                (
                    None,
                    o_st_b[u],
                    [c[:, :1] for c in caps_b[u]],
                    mx.array([50 + u], dtype=mx.uint32),
                    None,
                )
                for u in range(4)
            ]
        )
    assert other_b._predraft is None
    assert predraft_during_scatter and all(p is None for p in predraft_during_scatter)


def test_detach_cohort_strips_proposal_tail_and_rejoin_matches_oracle():
    """Detaching a cohort strips the proposal tail back to exact capacity so
    rejoining with a new UID matches solo drafting bit-for-bit."""
    plan = [
        {0: (5, 1), 1: (4, 2)},
        {0: (4, 3), 1: (4, 4)},
    ]
    rejoin_plan = [
        {0: (4, 5), 5: (6, 6)},
        {0: (4, 7), 5: (4, 8)},
        {0: (4, 9), 5: (4, 10)},
        {0: (4, 11), 5: (4, 12)},
    ]

    drafter = _tiny_drafter(seed=41)
    got_init = _run_cycles(drafter, plan)
    assert drafter._cohort is not None
    assert int(drafter._cohort.keys[0].shape[2]) == (
        drafter.capacity + drafter.block_size
    )
    assert int(drafter._cohort.values[0].shape[2]) == (
        drafter.capacity + drafter.block_size
    )

    drafter.release([1])
    assert drafter._cohort is None
    row0 = drafter._rows[0]
    assert row0.keys is not None and row0.values is not None
    for layer_k, layer_v in zip(row0.keys, row0.values):
        assert int(layer_k.shape[1]) == drafter.capacity
        assert int(layer_v.shape[1]) == drafter.capacity

    got_rejoin = _run_cycles(drafter, rejoin_plan, cycle_offset=len(plan))
    assert drafter._cohort is not None and drafter._cohort.uids == (0, 5)
    assert int(drafter._cohort.keys[0].shape[2]) == (
        drafter.capacity + drafter.block_size
    )

    # Compare UID 0 and UID 5 against independent solo oracles.
    solo0 = _tiny_drafter(seed=41)
    solo5 = _tiny_drafter(seed=41)
    for c, rows in enumerate(plan):
        assert (
            got_init[c][0] == _run_cycles(solo0, [{0: rows[0]}], cycle_offset=c)[0][0]
        )
    for c, rows in enumerate(rejoin_plan):
        offset = len(plan) + c
        exp0 = _run_cycles(solo0, [{0: rows[0]}], cycle_offset=offset)[0][0]
        exp5 = _run_cycles(solo5, [{5: rows[5]}], cycle_offset=offset)[0][5]
        assert got_rejoin[c][0] == exp0
        assert got_rejoin[c][5] == exp5


def test_exception_during_donated_update_restores_cohort_buffers(monkeypatch):
    """An exception mid-layer during a donated update restores each overwritten
    layer, so no None slots remain; recovery is bit-exact when
    min(fed, ring_slots) + n stays within capacity."""
    drafter = _tiny_drafter(seed=51)
    oracle = _tiny_drafter(seed=51)
    init = [{0: (5, 1), 1: (4, 2)}]
    assert _run_cycles(drafter, init) == _run_cycles(oracle, init)

    k1_before = mx.array(drafter._cohort.keys[1])
    v1_before = mx.array(drafter._cohort.values[1])
    pos_before = mx.array(drafter._cohort.pos)
    mx.eval(k1_before, v1_before, pos_before)

    orig_put = mx.put_along_axis
    calls = 0
    saw_cleared_on_fail = False

    def fail_on_layer1(arr, indices, values, axis=None):
        nonlocal calls, saw_cleared_on_fail
        if axis == 2:
            calls += 1
            # Layer 0 uses calls 1 (K) and 2 (V); layer 1 K is call 3.
            if calls == 3:
                saw_cleared_on_fail = (
                    drafter._cohort.keys[1] is None
                    and drafter._cohort.values[1] is None
                )
                raise RuntimeError("boom")
        return orig_put(arr, indices, values, axis=axis)

    with monkeypatch.context() as mp:
        mp.setattr(mx, "put_along_axis", fail_on_layer1)
        with pytest.raises(RuntimeError, match="boom"):
            drafter.draft(
                [
                    (
                        None,
                        SimpleNamespace(
                            uid=u, drafts=None, draft_lps=None, draft_accept_lps=None
                        ),
                        _captured(2, seed=1400 + u),
                        mx.array([20 + u], dtype=mx.uint32),
                        None,
                    )
                    for u in (0, 1)
                ]
            )

    assert saw_cleared_on_fail
    assert drafter._cohort.keys[0] is not None
    assert drafter._cohort.values[0] is not None
    assert drafter._cohort.keys[1] is not None
    assert drafter._cohort.values[1] is not None
    assert mx.array_equal(drafter._cohort.keys[1], k1_before).item()
    assert mx.array_equal(drafter._cohort.values[1], v1_before).item()
    assert mx.array_equal(drafter._cohort.pos, pos_before).item()

    # Subsequent draft succeeds and matches the oracle bit-for-bit.
    followup = [{0: (4, 30), 1: (4, 31)}, {0: (4, 32), 1: (4, 33)}]
    assert _run_cycles(drafter, followup, cycle_offset=1) == _run_cycles(
        oracle, followup, cycle_offset=1
    )
