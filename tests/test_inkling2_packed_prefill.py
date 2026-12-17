# SPDX-License-Identifier: Apache-2.0
"""Tests for Inkling 2 skip_logits and bit-exact packed prefill."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten, tree_map, tree_unflatten

import omlx.scheduler as scheduler_module
from omlx.models.vlm import VLMModelAdapter
from omlx.patches.inkling2.model import Model, ModelArgs
from omlx.patches.inkling2.vlm import Model as VLMInkling2Model
from omlx.prefill.packed import (
    PackedRow,
    packed_contended_finish_only,
    packed_min_row_tokens,
    packed_prefill_family,
    packed_supports_block_drafter,
    run_packed_prefill,
)
from omlx.request import Request, SamplingParams
from omlx.scheduler import Scheduler, SchedulerConfig, _PrefillChunkPlan, _PrefillState


def _build_inkling2(
    *,
    looped: bool = True,
    vlm_wrapped: bool = False,
    seed: int = 11,
):
    mx.random.seed(seed)
    text_cfg = dict(
        hidden_size=128,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=64,
        sliding_window_size=96,
        rel_extent=96,
        d_rel=16,
        sconv_kernel_size=4,
        n_routed_experts=16,
        num_experts_per_tok=4,
        vocab_size=256,
        unpadded_vocab_size=256,
        layer_types=[
            "sliding_attention",
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
        ],
        n_layers_per_attn_res_block=2,
    )
    if looped:
        text_cfg["loop_config"] = {
            "num_passes": 3,
            "core_start": 2,
            "core_end": 4,
            "gate_rank": 16,
        }
    model_type = "inkling2_loop" if looped else "inkling2"
    args = ModelArgs(
        model_type=model_type,
        text_config=text_cfg,
        quantization={"group_size": 64, "bits": 4, "mode": "affine"},
    )
    cls = VLMInkling2Model if vlm_wrapped else Model
    m = cls(args)

    def _rand_init(p):
        if p.dtype in (mx.float32, mx.bfloat16, mx.float16):
            return (mx.random.normal(p.shape) * 0.05).astype(p.dtype)
        if p.dtype == mx.uint32:
            return mx.random.randint(0, 2**31 - 1, p.shape, dtype=mx.uint32)
        return p

    m.update(tree_map(_rand_init, m.parameters()))
    nn.quantize(
        m,
        group_size=64,
        bits=4,
        class_predicate=lambda k, mod: isinstance(mod, nn.Linear) and k != "lm_head",
    )
    m.update(
        tree_unflatten(
            [
                (
                    k,
                    v.astype(mx.bfloat16)
                    if (v.dtype == mx.float32 and m.cast_predicate(k))
                    else v,
                )
                for k, v in tree_flatten(m.parameters())
            ]
        )
    )
    m.eval()
    if not vlm_wrapped:
        return m
    m.config = SimpleNamespace(
        model_type=model_type,
        image_token_id=args.image_token_id,
        eos_token_id=args.eos_token_id,
        vocab_size=args.text.vocab_size,
        text_config=args.text,
        vision_config=None,
    )
    return VLMModelAdapter(m)


class _DelegatingExperts(nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def unreduced(self, *args, **kwargs):
        return self.inner.unreduced(*args, **kwargs)


@pytest.mark.parametrize("looped", [False, True])
@pytest.mark.parametrize("vlm_wrapped", [False, True])
def test_inkling2_skip_logits_matches_full_cache_and_skips_lm_head(
    looped, vlm_wrapped
):
    model = _build_inkling2(looped=looped, vlm_wrapped=vlm_wrapped)
    inner = model._vlm_model if vlm_wrapped else model
    tokens = mx.random.randint(0, 256, (1, 72), dtype=mx.int32)
    nxt = mx.array([[13]], dtype=mx.int32)

    c_full = model.make_cache()
    model(tokens, cache=c_full)
    mx.eval([x.state for x in c_full])
    log_full = model(nxt, cache=c_full)
    mx.eval(log_full)

    c_skip = model.make_cache()
    with patch.object(
        inner, "logits_from_hidden", side_effect=AssertionError("lm_head should skip")
    ):
        model(tokens, cache=c_skip, skip_lm_head=True)
        mx.eval([x.state for x in c_skip])
    log_skip = model(nxt, cache=c_skip)
    mx.eval(log_skip)

    assert mx.array_equal(log_full, log_skip).item()


@pytest.mark.parametrize("opaque_experts", [False, True])
@pytest.mark.parametrize("looped", [False, True])
@pytest.mark.parametrize("vlm_wrapped", [False, True])
def test_inkling2_packed_prefill_matches_single_request_bit_exact(
    looped, vlm_wrapped, opaque_experts
):
    model = _build_inkling2(looped=looped, vlm_wrapped=vlm_wrapped, seed=19)
    inner = model._vlm_model if vlm_wrapped else model
    if opaque_experts:
        for layer in inner.model.layers:
            layer.mlp.experts = _DelegatingExperts(layer.mlp.experts)
    family = "inkling2_loop" if looped else "inkling2"
    assert packed_prefill_family(model) == family
    assert packed_min_row_tokens(model) == 64
    assert packed_supports_block_drafter(family)
    assert packed_contended_finish_only(family)
    assert not packed_contended_finish_only("qwen3_5_moe")

    # Unaligned lengths including a row whose prefix exceeds the sliding window (96).
    specs = [(17, 73), (0, 89), (103, 65)]
    toks = [mx.random.randint(0, 256, (1, p + n), dtype=mx.int32) for p, n in specs]
    num_visits = inner.model.num_visits
    cap_ids = [0, 3, num_visits - 1, num_visits]

    # Solo reference
    solo_caches, solo_caps, solo_logits = [], [], []
    for i, ((p, _), t) in enumerate(zip(specs, toks)):
        c = model.make_cache()
        if p:
            model(t[:, :p], cache=c, skip_lm_head=True)
            mx.eval([x.state for x in c])
        out = model(t[:, p:], cache=c, skip_lm_head=True, capture_layer_ids=cap_ids)
        mx.eval([x.state for x in c], out.hidden_states)
        solo_caches.append(c)
        solo_caps.append(out.hidden_states)
        lg = model(mx.array([[i + 1]], dtype=mx.int32), cache=c)
        mx.eval(lg)
        solo_logits.append(lg)

    # Packed prefill
    packed_caches = []
    for (p, _), t in zip(specs, toks):
        c = model.make_cache()
        if p:
            model(t[:, :p], cache=c, skip_lm_head=True)
            mx.eval([x.state for x in c])
        packed_caches.append(c)

    packed_out = run_packed_prefill(
        model,
        [
            PackedRow(f"r{i}", t[:, p:], packed_caches[i])
            for i, ((p, _), t) in enumerate(zip(specs, toks))
        ],
        capture_layer_ids=cap_ids,
    )
    mx.eval(
        [x.state for c in packed_caches for x in c],
        packed_out.hidden_states,
    )

    cursor = 0
    for i, (_, n) in enumerate(specs):
        for ci in range(len(cap_ids)):
            assert mx.array_equal(
                solo_caps[i][ci], packed_out.hidden_states[ci][:, cursor : cursor + n]
            ).item()
        lg = model(mx.array([[i + 1]], dtype=mx.int32), cache=packed_caches[i])
        mx.eval(lg)
        assert mx.array_equal(solo_logits[i], lg).item()
        cursor += n


def test_inkling2_packed_prefill_scheduler_seeds_block_drafter(monkeypatch):
    model = _build_inkling2(looped=True, vlm_wrapped=True, seed=23)
    num_visits = model._vlm_model.model.num_visits
    drafter = MagicMock()
    drafter.window = 40
    drafter.target_layer_ids = [0, 3, num_visits]

    scheduler = Scheduler(
        model=model,
        tokenizer=MagicMock(),
        config=SchedulerConfig(chunked_prefill=True, prefill_step_size=512),
    )
    monkeypatch.setattr(scheduler_module, "_block_drafter_for", lambda m: drafter)
    assert Scheduler._packed_prefill_ready(scheduler)

    # LoopCD reference visits disable packed prefill cleanly.
    model._vlm_model.model._reference_visits = ((4, 0),)
    assert not Scheduler._packed_prefill_ready(scheduler)
    model._vlm_model.model._reference_visits = ()
    assert Scheduler._packed_prefill_ready(scheduler)

    # Two requests: r0 has 100 tokens total (first chunk of 64 ends before window
    # start 100-40=60? 64 > 60 so last 4 tokens are captured), r1 has 80 tokens
    # total (chunk of 80 captures last 40 tokens starting at offset 40).
    t0 = mx.random.randint(0, 256, (1, 100), dtype=mx.int32)
    t1 = mx.random.randint(0, 256, (1, 80), dtype=mx.int32)
    req0 = Request(
        request_id="r0",
        prompt="",
        prompt_token_ids=t0[0].tolist(),
        sampling_params=SamplingParams(max_tokens=4),
    )
    req1 = Request(
        request_id="r1",
        prompt="",
        prompt_token_ids=t1[0].tolist(),
        sampling_params=SamplingParams(max_tokens=4),
    )
    st0 = _PrefillState(
        request=req0,
        tokens_remaining=t0,
        last_token=[int(t0[0, -1].item())],
        cache=model.make_cache(),
        tokens_processed=0,
        total_length=100,
        base_size=0,
        emitted_boundaries={},
        boundary_enabled=False,
        block_size=256,
    )
    st1 = _PrefillState(
        request=req1,
        tokens_remaining=t1,
        last_token=[int(t1[0, -1].item())],
        cache=model.make_cache(),
        tokens_processed=0,
        total_length=80,
        base_size=0,
        emitted_boundaries={},
        boundary_enabled=False,
        block_size=256,
    )
    plans = [
        _PrefillChunkPlan(
            state=st0,
            tokens=64,
            requested_step=512,
            gathered_core=False,
            qwen4_accounting=False,
            throttled=False,
            started=0.0,
        ),
        _PrefillChunkPlan(
            state=st1,
            tokens=80,
            requested_step=512,
            gathered_core=False,
            qwen4_accounting=False,
            throttled=False,
            started=0.0,
        ),
    ]
    scheduler._forward_packed_prefill(plans)

    assert drafter.seed_request.call_count == 2
    rid0, layers0, pos0 = drafter.seed_request.call_args_list[0].args
    rid1, layers1, pos1 = drafter.seed_request.call_args_list[1].args
    assert (rid0, pos0) == ("r0", 60)
    assert all(layer.shape == (1, 4, 128) for layer in layers0)
    assert (rid1, pos1) == ("r1", 40)
    assert all(layer.shape == (1, 40, 128) for layer in layers1)


def test_inkling2_contended_finish_only_preserves_finishing_head(monkeypatch):
    model = _build_inkling2(looped=True, vlm_wrapped=True, seed=29)
    scheduler = Scheduler(
        model=model,
        tokenizer=MagicMock(),
        config=SchedulerConfig(chunked_prefill=True, prefill_step_size=2048),
    )
    assert Scheduler._packed_prefill_ready(scheduler)
    monkeypatch.setattr(Scheduler, "_contended_prefill_cap", lambda self: 2048)

    def make_state(rid: str, length: int):
        toks = mx.zeros((1, length), dtype=mx.int32)
        req = Request(
            request_id=rid,
            prompt="",
            prompt_token_ids=[1] * (length + 1),
            sampling_params=SamplingParams(max_tokens=4),
        )
        st = _PrefillState(
            request=req,
            tokens_remaining=toks,
            last_token=[1],
            cache=model.make_cache(),
            tokens_processed=0,
            total_length=length + 1,
            base_size=0,
            emitted_boundaries={},
            boundary_enabled=False,
            block_size=256,
        )
        scheduler._prefill_states[rid] = st
        return req, st

    # Finishing head (1184 <= 2048) must not be split by a slightly shorter
    # companion (1172) that cannot also finish inside the 2048 cap.
    _, st_h = make_state("h", 1184)
    req_c1, _ = make_state("c1", 1172)
    plans = scheduler._plan_prefill_rows(st_h, [req_c1])
    assert [(p.state.request.request_id, p.tokens) for p in plans] == [("h", 1184)]

    # When a companion fits alongside the finishing head, both finish together.
    req_c2, _ = make_state("c2", 512)
    plans = scheduler._plan_prefill_rows(st_h, [req_c1, req_c2])
    assert [(p.state.request.request_id, p.tokens) for p in plans] == [
        ("h", 1184),
        ("c2", 512),
    ]

    # A head longer than cap (> 2048) cannot finish here, so it lets finishing
    # short companions ride and uses the remaining grid-aligned budget (256).
    _, st_long = make_state("long", 4096)
    req_s1, _ = make_state("s1", 544)
    req_s2, _ = make_state("s2", 569)
    req_s3, _ = make_state("s3", 652)
    plans = scheduler._plan_prefill_rows(st_long, [req_s1, req_s2, req_s3])
    assert [(p.state.request.request_id, p.tokens) for p in plans] == [
        ("long", 256),
        ("s1", 544),
        ("s2", 569),
        ("s3", 652),
    ]
