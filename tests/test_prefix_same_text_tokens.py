# SPDX-License-Identifier: Apache-2.0
"""A prompt that spells a stored reply's text with other tokens takes the
stored tokens, so the prefix cache restores past the reply."""

import logging
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from omlx.scheduler import Scheduler, _CacheKeys

_TEXT_ONLY = _CacheKeys(None, None, None)

# 1..26 are single letters; the rest are merges a sampler can split.
_VOCAB = {i: chr(ord("a") + i - 1) for i in range(1, 27)}
_VOCAB.update(
    {
        30: " `",
        31: "\n\n",
        32: " `\n\n",
        33: "**",
        34: "[",
        35: "**[",
        36: " (",
        37: "?).",
        38: " (?",
        39: ").",
        40: "",  # a control token that decodes to nothing
        41: "<ctl>",
    }
)


class _Tok:
    all_special_ids = [41]

    def decode(self, ids):
        return "".join(_VOCAB[int(i)] for i in ids)

    def encode(self, text, add_special_tokens=False):
        return [i for ch in text for i, v in _VOCAB.items() if v == ch and i <= 26]


def _scheduler(stored=(), block_size=4):
    sched = object.__new__(Scheduler)
    sched._cache_probe_seqs = deque(maxlen=4)
    for ref_id, seq in stored:
        sched._cache_probe_seqs.append((ref_id, seq, _TEXT_ONLY))
    sched.tokenizer = _Tok()
    sched.config = MagicMock(spec=[])
    sched.config.paged_cache_block_size = block_size
    sched._prefix_cache_for = lambda request: object()
    return sched


def _request(prompt, keys=_TEXT_ONLY, **extra):
    return SimpleNamespace(
        request_id="req-new",
        prompt_token_ids=list(prompt),
        num_prompt_tokens=len(prompt),
        vlm_extra_keys_for_cache=keys.extra_keys,
        vlm_extra_key_token_start_for_cache=keys.extra_key_token_start,
        vlm_extra_key_ranges_for_cache=keys.extra_key_ranges,
        generation_prompt_start=0,
        system_prefix_end=0,
        **extra,
    )


HEAD = [1, 2, 3, 4, 5, 6, 7, 8]  # earlier prompt
TAIL = [9, 10, 11, 12]  # rest of the reply, tokenized alike
NEW = [20, 21, 22]  # tool result and the next turn


class TestSameTextTokens:
    def test_takes_generated_split_and_reaches_reply_end(self, caplog):
        generated = HEAD + [30, 31, 33, 34] + TAIL  # " `", "\n\n", "**", "["
        rendered = HEAD + [32, 35] + TAIL + NEW  # " `\n\n", "**["
        sched = _scheduler([("req-old", generated)])
        request = _request(rendered)

        with caplog.at_level(logging.INFO, logger="omlx.scheduler"):
            sched._mend_same_text_tokens(request)

        assert request.prompt_token_ids == generated + NEW
        assert request.num_prompt_tokens == len(generated + NEW)
        assert "takes 4 stored tokens for 2 re-rendered ones" in caplog.text
        assert f"now shares {len(generated)} tokens (was {len(HEAD)})" in caplog.text

    def test_mends_every_place_in_one_reply(self):
        generated = HEAD + [30, 31, 9, 10, 36, 37, 11, 12]
        rendered = HEAD + [32, 9, 10, 38, 39, 11, 12] + NEW
        sched = _scheduler([("req-old", generated)])
        request = _request(rendered)

        sched._mend_same_text_tokens(request)

        assert request.prompt_token_ids == generated + NEW

    def test_rendered_split_finer_than_generated(self):
        generated = HEAD + [32] + TAIL
        rendered = HEAD + [30, 31] + TAIL + NEW
        sched = _scheduler([("req-old", generated)])
        request = _request(rendered)

        sched._mend_same_text_tokens(request)

        assert request.prompt_token_ids == generated + NEW

    def test_stored_sequence_ending_inside_the_split(self):
        generated = HEAD + [30, 31]
        rendered = HEAD + [32] + NEW
        sched = _scheduler([("req-old", generated)])
        request = _request(rendered)

        sched._mend_same_text_tokens(request)

        assert request.prompt_token_ids == generated + NEW

    def test_different_text_is_left_alone(self):
        generated = HEAD + [30, 31] + TAIL
        rendered = HEAD + [30, 33] + TAIL + NEW  # "**" is not "\n\n"
        sched = _scheduler([("req-old", generated)])
        request = _request(rendered)

        sched._mend_same_text_tokens(request)

        assert request.prompt_token_ids == rendered

    def test_same_text_that_does_not_realign_is_left_alone(self):
        # Same characters up to a point, then the sides go on differently.
        generated = HEAD + [30, 31, 1, 2]
        rendered = HEAD + [32, 3, 4]
        sched = _scheduler([("req-old", generated)])
        request = _request(rendered)

        sched._mend_same_text_tokens(request)

        assert request.prompt_token_ids == rendered

    def test_token_that_decodes_to_nothing_is_not_treated_as_text(self):
        generated = HEAD + [40, 32] + TAIL
        rendered = HEAD + [32] + TAIL + NEW
        sched = _scheduler([("req-old", generated)])
        request = _request(rendered)

        sched._mend_same_text_tokens(request)

        assert request.prompt_token_ids == rendered

    def test_special_token_is_not_mended(self):
        _VOCAB[42] = "<ctl>"  # same text as the special token 41
        try:
            generated = HEAD + [41] + TAIL
            rendered = HEAD + [42] + TAIL + NEW
            sched = _scheduler([("req-old", generated)])
            request = _request(rendered)

            sched._mend_same_text_tokens(request)

            assert request.prompt_token_ids == rendered
        finally:
            del _VOCAB[42]

    def test_full_match_and_no_store_change_nothing(self):
        generated = HEAD + TAIL
        sched = _scheduler([("req-old", generated)])
        request = _request(generated + NEW)
        sched._mend_same_text_tokens(request)
        assert request.prompt_token_ids == generated + NEW

        empty = _scheduler()
        request = _request(HEAD + [32])
        empty._mend_same_text_tokens(request)
        assert request.prompt_token_ids == HEAD + [32]

    def test_without_prefix_cache_or_with_image_keys_nothing_changes(self):
        generated = HEAD + [30, 31] + TAIL
        rendered = HEAD + [32] + TAIL + NEW

        sched = _scheduler([("req-old", generated)])
        sched._prefix_cache_for = lambda request: None
        request = _request(rendered)
        sched._mend_same_text_tokens(request)
        assert request.prompt_token_ids == rendered

        sched = _scheduler([("req-old", generated)])
        request = _request(rendered, keys=_CacheKeys(("img",), 2, None))
        sched._mend_same_text_tokens(request)
        assert request.prompt_token_ids == rendered

    def test_picks_the_stored_sequence_sharing_most(self):
        generated = HEAD + [30, 31] + TAIL
        sched = _scheduler([("req-a", [1, 2, 9, 9]), ("req-b", generated)])
        request = _request(HEAD + [32] + TAIL + NEW)

        sched._mend_same_text_tokens(request)

        assert request.prompt_token_ids == generated + NEW

    def test_generation_prompt_start_follows_the_new_length(self):
        generated = HEAD + [30, 31] + TAIL
        rendered = HEAD + [32] + TAIL + NEW
        sched = _scheduler([("req-old", generated)])
        request = _request(rendered, generation_prompt_text="uv")  # tokens 21, 22
        request.generation_prompt_start = len(rendered) - 2

        sched._mend_same_text_tokens(request)

        assert request.generation_prompt_start == len(generated + NEW) - 2

    def test_stored_array_sequence(self):
        from array import array

        generated = HEAD + [30, 31] + TAIL
        sched = _scheduler([("req-old", array("i", generated))])
        request = _request(HEAD + [32] + TAIL + NEW)

        sched._mend_same_text_tokens(request)

        assert request.prompt_token_ids == generated + NEW
        assert all(type(t) is int for t in request.prompt_token_ids)


_NEMOCHONK = (
    Path.home() / ".omlx/models/mlx-community/NemoChonk-Flash-422B-A24B-Preview-oQ4e-mtp"
)


@pytest.mark.skipif(not _NEMOCHONK.exists(), reason="NemoChonk tokenizer not present")
def test_nemochonk_reasoning_split_from_a_live_miss():
    """The 2026-12-26 miss: the reasoning text "e.g. `" + blank line + "**[AI"
    re-renders as one " `\\n\\n" token where the model wrote " `" then "\\n\\n"."""
    from omlx.patches.mistral_large5.processing import load_tokenizer

    tok = load_tokenizer(_NEMOCHONK)
    head = tok.encode("could make headline itself a citation marker? e.g.", add_special_tokens=False)
    rest = tok.encode("**[AI and democracy papers]** [1] and so on.", add_special_tokens=False)
    merged = tok.encode(" `\n\n", add_special_tokens=False)
    assert len(merged) == 1
    split = tok.encode(" `", add_special_tokens=False) + tok.encode("\n\n", add_special_tokens=False)
    assert tok.decode(split) == tok.decode(merged)

    generated = head + split + rest
    rendered = tok.encode(
        "could make headline itself a citation marker? e.g. `\n\n**[AI and democracy papers]** [1] and so on. Next turn.",
        add_special_tokens=False,
    )
    assert rendered[: len(head)] == head and rendered[: len(generated)] != generated

    sched = _scheduler([("req-old", generated)])
    sched.tokenizer = tok
    request = _request(rendered)

    sched._mend_same_text_tokens(request)

    assert request.prompt_token_ids[: len(generated)] == generated
    assert tok.decode(request.prompt_token_ids) == tok.decode(rendered)


def test_tokenizer_that_does_not_decode_text_is_not_trusted():
    """A decode that reads only the count (the suite's mock tokenizer) must
    not make different sequences of one length look alike."""

    class _CountTok:
        def decode(self, ids):
            return f"<decoded:{len(ids)} tokens>"

    generated = [20, 21, 22, 26, 27, 28, 29]
    rendered = [20, 21, 22, 30, 31, 0, 29]
    sched = _scheduler([("req-old", generated)])
    sched.tokenizer = _CountTok()
    request = _request(rendered)

    sched._mend_same_text_tokens(request)

    assert request.prompt_token_ids == rendered


def test_scheduler_restores_past_a_split_that_reads_the_same(tmp_path):
    """End to end on a tiny KV model: a stored sequence holds " `" then "\\n\\n",
    the next prompt spells the same text with the merged token. The prompt takes
    the stored tokens, the cache restores past the split, and the restored state
    matches a cold forward of the mended prompt."""
    import mlx.core as mx
    from mlx_lm.models import qwen3
    from mlx_lm.models.cache import make_prompt_cache

    from omlx.request import Request, SamplingParams
    from omlx.scheduler import SchedulerConfig
    from tests.conftest import MockTokenizer

    class _TextTokenizer(MockTokenizer):
        # 3..26 letters; 27 " `", 28 "\n\n", 29 " `\n\n"; 30, 31 more letters.
        _text = {i: chr(ord("a") + i - 3) for i in range(3, 27)}
        _text.update({27: " `", 28: "\n\n", 29: " `\n\n", 30: "y", 31: "z"})

        def decode(self, token_ids, skip_special_tokens=True):
            return "".join(self._text.get(int(t), "") for t in token_ids)

    def run(scheduler, prompt, request_id):
        request = Request(
            request_id=request_id,
            prompt=list(prompt),
            sampling_params=SamplingParams(max_tokens=1, temperature=0),
        )
        scheduler.add_request(request)
        for _ in range(50):
            scheduler.step()
            if request_id not in scheduler.requests:
                break
        for future in list(scheduler._inflight_store_futures.values()):
            future.result(timeout=30)
        scheduler._drain_pending_async_removes()
        return request

    def serve(mend):
        mx.random.seed(11)
        model = qwen3.Model(
            qwen3.ModelArgs(
                model_type="qwen3",
                hidden_size=32,
                num_hidden_layers=2,
                intermediate_size=64,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=16,
                rms_norm_eps=1e-6,
                vocab_size=32,
                max_position_embeddings=128,
                rope_theta=10000.0,
                tie_word_embeddings=False,
            )
        )
        scheduler = Scheduler(
            model,
            _TextTokenizer(vocab_size=32),
            SchedulerConfig(
                model_name="tiny",
                paged_ssd_cache_dir=str(tmp_path / f"cache-{mend}"),
                paged_cache_block_size=4,
            ),
        )
        scheduler._get_stop_tokens = set
        if not mend:
            scheduler._mend_same_text_tokens = lambda request: None
        head = list(range(3, 9))  # 6 tokens: the split falls inside block 2
        tail = [9, 10, 11, 12, 13, 14, 15, 16, 17, 18]
        stored = head + [27, 28] + tail  # 18 tokens
        rendered = head + [29] + tail + [19, 20, 21, 22]
        try:
            run(scheduler, stored, "turn-1")
            request = run(scheduler, rendered, "turn-2")
            tokens = list(request.prompt_token_ids)
            cached = request.cached_tokens
            if mend:
                prefix = scheduler.block_aware_cache
                table, remaining = prefix.fetch_cache("probe", tokens)
                restored = prefix.reconstruct_cache(table)
                with mx.stream(scheduler._stream):
                    cold = model(mx.array([tokens]), cache=make_prompt_cache(model))[:, -1]
                    warm = model(mx.array([remaining]), cache=restored)[:, -1]
                    mx.eval(cold, warm)
                assert mx.allclose(warm, cold, atol=1e-4)
                prefix.release_cache("probe")
            return tokens, cached, stored
        finally:
            scheduler.shutdown()

    plain_tokens, plain_cached, _ = serve(mend=False)
    tokens, cached, stored = serve(mend=True)

    assert plain_cached == 4  # the block below the split
    assert tokens[: len(stored)] == stored
    assert cached == 16  # every full block of the stored sequence
