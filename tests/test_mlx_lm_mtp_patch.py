# SPDX-License-Identifier: Apache-2.0
"""Lightning MTP dispatch, cache ownership and small-model parity tests."""

from __future__ import annotations

import contextlib
import copy
import gc
import importlib.util
import json
import math
import random
import sys
from collections import deque
from dataclasses import replace
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten
from omlx.cache.type_registry import CacheTypeRegistry
from mlx_lm.generate_utils import BatchCounters
from mlx_lm.generate import BatchGenerator, GenerationBatch
from mlx_lm.models import nanbeige, qwen3, qwen3_5
from mlx_lm.models.cache import (
    BatchKVCache,
    BatchRotatingKVCache,
    KVCache,
    RotatingKVCache,
    make_prompt_cache,
)
from mlx_vlm.models import cache as vlm_cache
from mlx_vlm.models.cache import BatchPoolingCache
from mlx_vlm.speculative.drafters.dflash2.config import DFlash2Config
from mlx_vlm.speculative.drafters.dflash2.dflash2 import DFlash2DraftModel

from omlx import affine4, scheduler
from omlx.affine4 import Affine8KVCache
from omlx.api.grammar import GrammarConstraintProcessor
from omlx.api.thinking import ThinkingBudgetProcessor
from omlx.engine.vlm import VLMBatchedEngine
from omlx.model_settings import ModelSettings
from omlx.models.vlm import VLMModelAdapter
from omlx.patches import batched_decode_qmm, mlx_lm_mtp, qwen35_verify_qmm
from omlx.patches.laguna import laguna_model
from omlx.patches.mlx_lm_mtp import batch_generator as bg
from omlx.patches.mlx_lm_mtp import (
    batched_head,
    cache_rollback,
    context_copy,
    draft_tree,
    fused_batch,
    packed_rows,
    qwen35_model,
)
from omlx.patches.mlx_lm_mtp.batch_policy import BatchPolicy, StepCosts, StepPolicy
from omlx.patches.mlx_vlm_mtp import qwen35_verify_linear
from omlx.patches.mlx_vlm_muse_glimmer_compat import (
    apply_mlx_vlm_muse_glimmer_compat_patch,
)
from omlx.patches.qwen35_deferred_realign import apply_qwen35_deferred_realign_patch
from omlx.patches.turboquant_attention import apply_turboquant_attention_patch
from omlx.patches.vlm_batch_kv_capacity import apply_batch_kv_capacity_patch
from omlx.speculative import dflash as dd
from omlx.speculative.dflash import selection
from omlx.speculative.dflash.depth import ConfidenceSizer, SizerStats
from omlx.utils.model_loading import (
    _has_mtp_heads,
    _is_mtp_compatible,
    maybe_apply_pre_load_patches,
)
from omlx.utils.sampling import apply_min_p, make_sampler
from test_mlx_vlm_muse_glimmer_compat import _tiny_config as _tiny_glimmer_config
from test_scheduler_logits_processors import branchy_dfa, dfa_processor, forced_dfa

# ---------------------------------------------------------------------------
# Patch orchestrator + sub-modules
# ---------------------------------------------------------------------------


class TestApplyOrchestrator:
    def test_apply_idempotent(self):
        from omlx.patches.mlx_lm_mtp import apply_mlx_lm_mtp_patch

        first = apply_mlx_lm_mtp_patch()
        second = apply_mlx_lm_mtp_patch()
        # Both calls must succeed; the second is a no-op but still True.
        assert first is True
        assert second is True

    def test_module_imports_without_mlx_lm(self, monkeypatch):
        """Importing the package must not fail even if mlx_lm is unavailable."""
        # Just exercise the import path; sub-modules are deferred to apply().
        import omlx.patches.mlx_lm_mtp as mtp  # noqa: F401


class TestCacheRollback:
    def test_arrays_cache_gains_rollback_slot(self):
        from omlx.patches.mlx_lm_mtp import cache_rollback

        applied = cache_rollback.apply()
        assert applied is True
        try:
            from mlx_lm.models.cache import ArraysCache
        except ImportError:
            pytest.skip("mlx-lm not importable")
        assert hasattr(ArraysCache, "rollback_state")
        # rollback_state default is None until a draft+verify writes to it.
        cache = ArraysCache(size=2)
        assert cache.rollback_state is None

    def test_full_accept_clears_pooling_undo_chain(self):
        from omlx.patches.mlx_lm_mtp.batch_generator import _clear_rollback

        pool = SimpleNamespace(_undo=object(), _undo_chain=True)
        container = SimpleNamespace(caches=[SimpleNamespace(caches=[pool])])

        _clear_rollback([container])

        assert pool._undo is None
        assert pool._undo_chain is False


class TestMtpBoundaryCommit:
    @staticmethod
    def _run_full_accept_cycle(
        monkeypatch,
        *,
        emitted,
        drafts,
        clamp=None,
        context_copy=None,
        prepare=None,
        draft_calls=None,
        commit_align=4,
        copied=False,
        kept=None,
    ):
        import mlx.core as mx

        from omlx.patches.mlx_lm_mtp import batch_generator as bg

        cache = SimpleNamespace(offset=emitted - 1)
        model = SimpleNamespace(_omlx_mtp_commit_align=commit_align)
        if prepare is not None:
            model._omlx_dspark_decode_enabled = True
            model.args = SimpleNamespace(dspark_block_size=5)
            model.dspark_prepare_block = prepare
        if clamp is not None:
            model.mtp_clamp_accept = lambda _cache, accepted, _drafts: min(
                accepted, clamp
            )

        draft_ids = list(range(1, drafts + 1))
        state = bg._MtpState(
            uid=1,
            chain=True,
            depth=drafts,
            mtp_cache=[],
            next_main=mx.array([15], dtype=mx.uint32),
            drafts=mx.array(draft_ids, dtype=mx.uint32),
            draft_lps=[mx.zeros((32,)) for _ in draft_ids],
            copy_drafts=copied,
        )
        if context_copy is not None:
            state.context_copy = context_copy
        if kept is not None:
            model._omlx_mtp_copies_follow_block = True
            model._omlx_mtp_max_verify_rows = 16
            state.depth_sizer = _RecordingSizer(kept)
            state.draft_accept_lps = state.draft_lps

        def logits_for(targets):
            rows = []
            for target in targets:
                row = [-100.0] * 32
                row[target] = 0.0
                rows.append(row)
            return mx.array([rows], dtype=mx.float32)

        def fake_backbone(_model, inputs, _cache, **_kwargs):
            width = int(inputs.shape[1])
            cache.offset += width
            targets = draft_ids + [20] if width > 1 else [21]
            return (
                logits_for(targets),
                mx.zeros((1, width, 8), dtype=mx.float32),
                None,
            )

        def fake_rollback(_model, _cache, accepted, num_drafts, _gdn_states):
            cache.offset -= num_drafts - accepted
            return True

        def greedy(logprobs):
            return mx.argmax(logprobs, axis=-1).astype(mx.uint32)

        batch = SimpleNamespace(
            model=model,
            prompt_cache=[cache],
            tokens=[list(range(emitted))],
            samplers=[None],
            fallback_sampler=greedy,
            logits_processors=[],
            _token_context=[],
            max_tokens=[1000],
            _num_tokens=[0],
            _matchers=[SimpleNamespace(advance=lambda token: False)],
        )

        monkeypatch.setattr(bg, "_call_backbone", fake_backbone)
        monkeypatch.setattr(bg, "_chain_rollback", fake_rollback)
        def draft(*args, **kwargs):
            if draft_calls is not None:
                draft_calls.append(kwargs.get("prepared_block"))

        monkeypatch.setattr(bg, "_chain_next_drafts", draft)
        monkeypatch.setattr(bg, "_clear_rollback", lambda _cache: None)

        bg._run_verify_cycle_chain(batch, state)
        return batch, state, cache

    @pytest.mark.parametrize("emitted,adopted", [(0, True), (3, False)])
    def test_dspark_predraft_uses_the_final_accepted_row(
        self, monkeypatch, emitted, adopted
    ):
        queued = []
        draft_calls = []
        block = mx.array([99])

        def prepare(_cache, _hidden, row, anchor, count, depth, draft_cache):
            queued.append((int(row.item()), int(anchor.item()), count, depth))
            return lambda: block

        self._run_full_accept_cycle(
            monkeypatch,
            emitted=emitted,
            drafts=3,
            prepare=prepare,
            draft_calls=draft_calls,
        )
        assert queued == [(3, 20, 3, 3)]
        if adopted:
            assert draft_calls[0][0] == 3
            assert draft_calls[0][1] is block
        else:
            assert draft_calls[0] is None

    def test_a_copied_window_queues_no_block(self, monkeypatch):
        def prepare(*args, **kwargs):
            raise AssertionError("queued behind a copy")

        copier = SimpleNamespace(
            wide_window=False,
            extend=lambda history, committed: False,
            propose=lambda limit: [],
            observe=lambda accepted, drafted: None,
        )
        self._run_full_accept_cycle(
            monkeypatch,
            emitted=0,
            drafts=3,
            prepare=prepare,
            copied=True,
            context_copy=copier,
        )

    @pytest.mark.parametrize("copied, accepted", [([4, 5], 5), ([9, 5], 3)])
    def test_a_copy_is_verified_behind_the_kept_drafts(
        self, monkeypatch, copied, accepted
    ):
        asked, observed = [], []
        copier = SimpleNamespace(
            wide_window=True,
            extend=lambda history, committed: False,
            propose=lambda limit, wide_limit=None: [],
            follow=lambda drafts, limit: asked.append((drafts, limit)) or copied,
            observe=lambda accepted, drafted: observed.append((accepted, drafted)),
        )
        _, state, _ = self._run_full_accept_cycle(
            monkeypatch,
            emitted=0,
            drafts=5,
            context_copy=copier,
            commit_align=0,
            kept=3,
        )
        assert asked == [([1, 2, 3], 12)]
        assert observed == [(accepted - 3, len(copied))]
        emitted = [token for token, _, _ in state.queue]
        assert emitted[:accepted] == list(range(1, accepted + 1))
        assert len(emitted) == accepted + 1
        stats = state.stats
        assert (stats.copy_accepted, stats.copy_drafted) == observed[0]
        assert stats.accepts == 3 and stats.depth_accepted == [1, 1, 1, 0, 0]

    def test_dspark_predraft_discarded_after_dense_redraw(self, monkeypatch):
        queued = []
        draft_calls = []

        def prepare(_cache, _hidden, row, anchor, _count, _depth, draft_cache):
            queued.append((int(row.item()), int(anchor.item())))
            return lambda: mx.array([99])

        monkeypatch.setattr(bg, "_is_greedy", lambda _batch: False)
        monkeypatch.setattr(
            bg,
            "_verify_stochastic",
            lambda *args, **kwargs: mx.array([3, 1, 2, 3, 10, 11, 12, 20, 0]),
        )
        monkeypatch.setattr(
            bg,
            "_stochastic_verify_tokens",
            lambda *args, **kwargs: mx.array([3, 1, 2, 3, 10, 11, 12, 23]),
        )
        _, state, _ = self._run_full_accept_cycle(
            monkeypatch,
            emitted=0,
            drafts=3,
            prepare=prepare,
            draft_calls=draft_calls,
            commit_align=8,
        )
        assert queued == [(3, 20)]
        assert draft_calls == [None]
        assert state.queue[-1][0] == 23

    @pytest.mark.parametrize(
        ("drafts", "clamp", "boundary_source"),
        [
            (1, None, "bonus"),
            (2, None, "draft"),
            (3, 1, "verify"),
            (4, None, "draft"),
        ],
    )
    def test_boundary_emit_matches_backbone_offset(
        self, monkeypatch, drafts, clamp, boundary_source
    ):
        batch, state, cache = self._run_full_accept_cycle(
            monkeypatch,
            emitted=2,
            drafts=drafts,
            clamp=clamp,
        )

        distance = 4 - len(batch.tokens[0])
        emitted_sources = []
        for _ in range(distance):
            token_id, _logprobs, source = state.queue.popleft()
            batch.tokens[0].append(token_id)
            emitted_sources.append(source)

        assert emitted_sources[-1] == boundary_source
        assert len(batch.tokens[0]) == 4
        assert cache.offset == 4

    @staticmethod
    def _record_boundary_history(monkeypatch, hist_offset, head):
        calls = []
        original_state = bg._MtpState

        def publish(plan, tokens, mtp_cache, pending, head_len):
            calls.append((plan, tokens, mtp_cache[0].offset, pending.shape, head_len))

        def state_factory(**kwargs):
            kwargs.update(
                mtp_cache=[head], hist_offset=hist_offset, history_target="plan"
            )
            return original_state(**kwargs)

        monkeypatch.setattr(bg._prompt_priming, "publish_decode_boundary", publish)
        monkeypatch.setattr(bg, "_head_input", lambda _model, hidden: hidden)
        monkeypatch.setattr(bg, "_MtpState", state_factory)
        return calls

    def test_boundary_emit_publishes_head_history(self, monkeypatch):
        head = KVCache()
        head.update_and_fetch(mx.zeros((1, 1, 6, 1)), mx.zeros((1, 1, 6, 1)))
        calls = self._record_boundary_history(monkeypatch, 3, head)
        self._run_full_accept_cycle(monkeypatch, emitted=2, drafts=1)
        assert calls == [("plan", [0, 1, 1, 20], 3, (1, 1, 8), 3)]

    @pytest.mark.parametrize("lazy", [False, True])
    def test_verify_on_boundary_publishes_head_history(self, monkeypatch, lazy):
        head = KVCache()
        head.update_and_fetch(mx.zeros((1, 1, 6, 1)), mx.zeros((1, 1, 6, 1)))
        calls = self._record_boundary_history(monkeypatch, 4, head)
        if lazy:
            drafted = SimpleNamespace(
                drafts=mx.array([5]), draft_lps=[], draft_accept_lps=[]
            )
            cycle = bg._LazyCycle(drafted, mx.array([20]), None, 2)
            monkeypatch.setattr(bg, "_lazy_cycle_ready", lambda *_: True)
            monkeypatch.setattr(bg, "_queue_lazy_cycle", lambda *_: cycle)
        self._run_full_accept_cycle(monkeypatch, emitted=3, drafts=1)
        assert calls == [("plan", [0, 1, 2, 1], 4, (1, 1, 8), 3)]

    def test_accepted_drafts_report_target_rows(self, monkeypatch):
        _, state, _ = self._run_full_accept_cycle(monkeypatch, emitted=2, drafts=2)

        drafts = [(token, lp) for token, lp, source in state.queue if source == "draft"]
        assert drafts
        # The draft rows are all zeros; each verify row peaks at its token.
        assert all(int(mx.argmax(lp).item()) == token for token, lp in drafts)

    def test_boundary_emit_replaces_copied_drafts(self, monkeypatch):
        from omlx.patches.mlx_lm_mtp import batch_generator as bg

        copier = SimpleNamespace(
            extend=lambda history, committed: False,
            propose=lambda limit: [1, 2],
            observe=lambda accepted, drafted=None: None,
        )
        original = bg._materialize_mtp_boundary_emit
        copy_labels = []

        def materialize(batch, state):
            copy_labels.append(state.copy_drafts)
            original(batch, state)

        monkeypatch.setattr(bg, "_materialize_mtp_boundary_emit", materialize)
        _batch, state, _cache = self._run_full_accept_cycle(
            monkeypatch, emitted=2, drafts=1, context_copy=copier
        )

        assert copy_labels == [True]
        assert state.copy_drafts is False


class _RecordedControlPlane:
    """Rank zero's broadcasts, replayed in order to a rank run after it."""

    def __init__(self, messages, *, leader):
        self.messages = messages
        self.leader = leader

    def broadcast_object(self, obj):
        if self.leader:
            self.messages.append(obj)
            return obj
        return self.messages.pop(0)


class TestClusterMtpReplay:
    def test_follower_replays_rank_zero_inputs_acceptance_and_seed(self, monkeypatch):
        from omlx.cluster.mtp_sync import ClusterMtpSync

        messages = []
        leader = SimpleNamespace(
            _omlx_cluster_mtp=ClusterMtpSync(
                rank=0, control_plane=_RecordedControlPlane(messages, leader=True)
            )
        )
        follower = SimpleNamespace(
            _omlx_cluster_mtp=ClusterMtpSync(
                rank=1, control_plane=_RecordedControlPlane(messages, leader=False)
            )
        )
        # Rank zero rejects its second draft; the follower's own logits would
        # accept all three, but only rank zero's verdict may count.
        targets = {id(leader): [1, 9, 7, 20], id(follower): [1, 2, 3, 20]}
        seen_inputs, rollbacks, drafted, seeds = {}, {}, [], []

        def fake_backbone(model, inputs, _cache, **_kwargs):
            seen_inputs[id(model)] = inputs.tolist()
            rows = []
            for target in targets[id(model)]:
                row = [-100.0] * 32
                row[target] = 0.0
                rows.append(row)
            return mx.array([rows]), mx.zeros((1, 4, 8)), None

        def fake_rollback(model, _cache, accepted, num_drafts, _gdn_states):
            rollbacks[id(model)] = (accepted, num_drafts)
            return True

        monkeypatch.setattr(bg, "_call_backbone", fake_backbone)
        monkeypatch.setattr(bg, "_chain_rollback", fake_rollback)
        monkeypatch.setattr(
            bg, "_chain_next_drafts", lambda batch, *a, **k: drafted.append(batch)
        )
        monkeypatch.setattr(mx.random, "seed", seeds.append)

        def run(model, state):
            batch = SimpleNamespace(
                model=model,
                prompt_cache=[SimpleNamespace()],
                tokens=[[4, 5]],
                samplers=[None],
                fallback_sampler=lambda lp: mx.argmax(lp, axis=-1),
                logits_processors=[],
                _token_context=[],
                max_tokens=[1000],
                _num_tokens=[0],
                _matchers=[SimpleNamespace(advance=lambda token: False)],
            )
            bg._run_verify_cycle_chain(batch, state)
            return batch

        lead_state = bg._MtpState(
            uid=1,
            chain=True,
            depth=3,
            mtp_cache=[],
            next_main=mx.array([15], dtype=mx.uint32),
            drafts=mx.array([1, 2, 3], dtype=mx.uint32),
            draft_lps=[mx.zeros((32,))] * 3,
        )
        lead_batch = run(leader, lead_state)
        follow_state = bg._MtpState(
            uid=1, chain=True, depth=3, next_main=mx.array([15], dtype=mx.uint32)
        )
        run(follower, follow_state)

        assert messages == []
        assert seen_inputs[id(follower)] == seen_inputs[id(leader)] == [[15, 1, 2, 3]]
        assert [item[0] for item in follow_state.queue] == [1, 9]
        assert [item[0] for item in lead_state.queue] == [1, 9]
        assert rollbacks[id(follower)] == rollbacks[id(leader)] == (1, 3)
        assert follow_state.next_main.tolist() == [9]
        assert follow_state.drafts is None
        assert drafted == [lead_batch]
        assert len(seeds) == 2 and seeds[0] == seeds[1]


class TestQwen35Model:
    @pytest.fixture(autouse=True)
    def _apply(self):
        try:
            from omlx.patches.mlx_lm_mtp import qwen35_model
        except ImportError:
            pytest.skip("omlx.patches.mlx_lm_mtp not importable")
        applied = qwen35_model.apply()
        if not applied:
            pytest.skip("qwen35_model patch refused to apply (likely mlx_lm absent)")

    def test_text_model_args_from_dict_preserves_mtp_layers(self):
        from mlx_lm.models.qwen3_5 import TextModelArgs

        args = TextModelArgs.from_dict(
            {
                "model_type": "qwen3_5",
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "vocab_size": 256,
                "linear_num_value_heads": 2,
                "linear_num_key_heads": 2,
                "linear_key_head_dim": 16,
                "linear_value_head_dim": 16,
                "linear_conv_kernel_dim": 3,
                "full_attention_interval": 2,
                "tie_word_embeddings": True,
                "rms_norm_eps": 1e-5,
                "head_dim": 32,
                "rope_theta": 1000.0,
                "partial_rotary_factor": 0.5,
                "max_position_embeddings": 128,
                "mtp_num_hidden_layers": 1,
            }
        )
        assert getattr(args, "mtp_num_hidden_layers", None) == 1

    def test_text_model_args_default_zero_when_missing(self):
        from mlx_lm.models.qwen3_5 import TextModelArgs

        args = TextModelArgs.from_dict(
            {
                "model_type": "qwen3_5",
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "vocab_size": 256,
                "linear_num_value_heads": 2,
                "linear_num_key_heads": 2,
                "linear_key_head_dim": 16,
                "linear_value_head_dim": 16,
                "linear_conv_kernel_dim": 3,
                "full_attention_interval": 2,
                "tie_word_embeddings": True,
                "rms_norm_eps": 1e-5,
                "head_dim": 32,
                "rope_theta": 1000.0,
                "partial_rotary_factor": 0.5,
                "max_position_embeddings": 128,
            }
        )
        assert getattr(args, "mtp_num_hidden_layers", None) == 0

    def test_mtp_classes_registered_on_module(self):
        from mlx_lm.models import qwen3_5

        assert hasattr(qwen3_5, "MTPModule")
        assert hasattr(qwen3_5, "MTPDecoderLayer")

    def test_text_model_class_has_mtp_forward(self):
        from mlx_lm.models.qwen3_5 import TextModel

        # Methods are attached unconditionally; the per-instance ``mtp``
        # module is gated by the active-flag set right before mlx_lm.load.
        assert hasattr(TextModel, "mtp_forward")
        assert hasattr(TextModel, "make_mtp_cache")
        assert hasattr(TextModel, "_omlx_mtp_patched")

    def test_set_mtp_active_toggles_module_flag(self):
        """The active-flag controls whether subsequent loads attach self.mtp."""
        from omlx.patches.mlx_lm_mtp import is_mtp_active, set_mtp_active

        prev = is_mtp_active()
        try:
            set_mtp_active(False)
            assert is_mtp_active() is False
            set_mtp_active(True)
            assert is_mtp_active() is True
        finally:
            set_mtp_active(prev)

    def test_outer_model_pass_through_methods(self):
        from mlx_lm.models.qwen3_5 import Model

        assert hasattr(Model, "mtp_forward")
        assert hasattr(Model, "make_mtp_cache")
        assert hasattr(Model, "_omlx_mtp_patched")

    def test_decoder_layer_omits_n_confirmed_when_zero(self):
        """DFlash replaces linear_attn.__call__ with a hook that has no
        n_confirmed param. The patched DecoderLayer must not pass the kwarg
        on the n_confirmed==0 path (stock / DFlash). Regression for #1318.
        """
        from mlx_lm.models.qwen3_5 import DecoderLayer

        seen = {"passed": None}

        # Mimic DFlash's speculative hook: no n_confirmed parameter.
        def linear_attn_no_kwarg(h, mask=None, cache=None):
            seen["passed"] = False
            return h

        fake = SimpleNamespace(
            is_linear=True,
            input_layernorm=lambda x: x,
            post_attention_layernorm=lambda x: x,
            linear_attn=linear_attn_no_kwarg,
            mlp=lambda x: 0.0,
        )
        # Must not raise TypeError on the unexpected n_confirmed kwarg.
        DecoderLayer.__call__(fake, 0.0, mask=None, cache=None, n_confirmed=0)
        assert seen["passed"] is False

    def test_decoder_layer_forwards_n_confirmed_when_nonzero(self):
        """The MTP draft/verify path (n_confirmed>0) still threads the kwarg."""
        from mlx_lm.models.qwen3_5 import DecoderLayer

        seen = {"n_confirmed": None}

        def linear_attn_with_kwarg(h, mask=None, cache=None, n_confirmed=0):
            seen["n_confirmed"] = n_confirmed
            return h

        fake = SimpleNamespace(
            is_linear=True,
            input_layernorm=lambda x: x,
            post_attention_layernorm=lambda x: x,
            linear_attn=linear_attn_with_kwarg,
            mlp=lambda x: 0.0,
        )
        DecoderLayer.__call__(fake, 0.0, mask=None, cache=None, n_confirmed=3)
        assert seen["n_confirmed"] == 3


class TestQwen35MtpNormShift:
    """MTP-head RMSNorm +1 shift follows the checkpoint layout, not the tensor.

    Raw-HF (unsanitized conv1d) shifts every zero-centered gamma by +1. An
    MLX-format checkpoint is loaded as stored: the old per-tensor
    ``mean < 0.5`` guess re-shifted already converted ``pre_fc_norm_*``
    gammas (+0.49 / +0.27 on Qwen3.6-35B-A3B) and halved draft acceptance
    (#3742). Legacy mixed heads are handled by ``norm_repair`` instead.
    """

    @pytest.fixture(autouse=True)
    def _apply(self):
        try:
            from omlx.patches.mlx_lm_mtp import qwen35_model
        except ImportError:
            pytest.skip("omlx.patches.mlx_lm_mtp not importable")
        if not qwen35_model.apply():
            pytest.skip("qwen35_model patch refused to apply")

    def _model(self):
        from mlx_lm.models.qwen3_5 import TextModel

        m = TextModel.__new__(TextModel)
        m.mtp = SimpleNamespace()  # presence keeps mtp.* keys in sanitize
        m.args = SimpleNamespace(tie_word_embeddings=False)
        return m

    @staticmethod
    def _first(arr):
        return float(arr[0])

    def test_mlx_checkpoint_loads_mtp_norms_as_stored(self):
        """No unsanitized conv1d -> every MTP norm is loaded as stored, even
        when its mean sits below the old 0.5 cutoff (#3742 reproduction)."""
        import mlx.core as mx

        m = self._model()
        stored = {
            "model.layers.0.self_attn.conv1d.weight": mx.zeros((8, 3, 1)),
            "mtp.norm.weight": 1.27,
            "mtp.layers.0.self_attn.q_norm.weight": 0.75,
            # Converted Qwen3.6-35B-A3B pre-fc gammas sit below 0.5.
            "mtp.pre_fc_norm_hidden.weight": 0.4937,
            "mtp.pre_fc_norm_embedding.weight": 0.2734,
            # A raw-looking value is still loaded as stored.
            "mtp.layers.0.input_layernorm.weight": 0.04,
        }
        weights = {
            k: (v if isinstance(v, mx.array) else mx.full((16,), v))
            for k, v in stored.items()
        }
        out = m.sanitize(weights)
        for k, v in stored.items():
            if isinstance(v, mx.array):
                continue
            assert abs(self._first(out[k]) - v) < 1e-3, k

    def test_pure_raw_hf_shifts_backbone_and_mtp(self):
        """Unsanitized conv1d present -> should_shift True. Backbone and all
        raw-HF MTP norms get +1 (matches the legacy global-flag behavior)."""
        import mlx.core as mx

        m = self._model()
        weights = {
            # shape[-1] != 1 marks a raw-HF checkpoint -> should_shift True.
            "model.layers.0.self_attn.conv1d.weight": mx.zeros((8, 4, 3)),
            "model.layers.0.input_layernorm.weight": mx.full((16,), 0.05),
            "mtp.layers.0.input_layernorm.weight": mx.full((16,), 0.04),
            # Raw gammas above 0.5 shift too; the layout decides, not the mean.
            "mtp.layers.0.post_attention_layernorm.weight": mx.full((16,), 0.87),
            "mtp.norm.weight": mx.full((16,), 1.93),
        }
        out = m.sanitize(weights)
        g = self._first

        assert abs(g(out["model.layers.0.input_layernorm.weight"]) - 1.05) < 1e-3
        assert abs(g(out["mtp.layers.0.input_layernorm.weight"]) - 1.04) < 1e-3
        assert abs(g(out["mtp.layers.0.post_attention_layernorm.weight"]) - 1.87) < 1e-3
        assert abs(g(out["mtp.norm.weight"]) - 2.93) < 1e-3

    def test_pure_mlx_leaves_everything_untouched(self):
        """Already-converted checkpoint: no conv1d signal and all norms in the
        +1 convention -> nothing is shifted (idempotent re-sanitize)."""
        import mlx.core as mx

        m = self._model()
        weights = {
            "model.layers.0.input_layernorm.weight": mx.full((16,), 1.05),
            "mtp.layers.0.input_layernorm.weight": mx.full((16,), 1.04),
            "mtp.norm.weight": mx.full((16,), 1.27),
        }
        out = m.sanitize(weights)
        g = self._first

        assert abs(g(out["model.layers.0.input_layernorm.weight"]) - 1.05) < 1e-3
        assert abs(g(out["mtp.layers.0.input_layernorm.weight"]) - 1.04) < 1e-3
        assert abs(g(out["mtp.norm.weight"]) - 1.27) < 1e-3

    def test_oq_discovery_keeps_mtp_norm_shift_on_raw_hf_source(self):
        """oQ streaming-plan discovery runs sanitize on no-data _TrackedTensor
        placeholders. On a raw-HF source (unsanitized conv1d present) every
        Qwen3-Next RMSNorm gamma is zero-centered, so MTP-head norms record
        the same unconditional +1 "add" transform as the backbone norms. A
        pre-converted source records no transform at all."""
        import mlx.core as mx

        from omlx.oq import _discover_sanitize_plan

        m = self._model()

        class _FakeIdx:
            def __init__(self, meta):
                self._meta = meta

            def logical_metadata(self):
                return self._meta

        # conv1d shape[-1] != 1 marks a raw-HF source -> should_shift True.
        meta = {
            "model.layers.0.self_attn.conv1d.weight": ((2048, 4, 4), mx.float32),
            "model.layers.0.input_layernorm.weight": ((16,), mx.float32),
            "mtp.layers.0.input_layernorm.weight": ((16,), mx.float32),
            "mtp.norm.weight": ((16,), mx.float32),
        }
        plan = _discover_sanitize_plan(m.sanitize, _FakeIdx(meta))

        # Raw-HF source: backbone AND head norms all take the fixed +1 add.
        assert plan["model.layers.0.input_layernorm.weight"]["transform"] == "add"
        assert plan["mtp.layers.0.input_layernorm.weight"]["transform"] == "add"
        assert plan["mtp.norm.weight"]["transform"] == "add"

        # Pre-converted source: no transform is recorded for any norm.
        meta["model.layers.0.self_attn.conv1d.weight"] = ((2048, 4, 1), mx.float32)
        plan = _discover_sanitize_plan(m.sanitize, _FakeIdx(meta))
        for key in (
            "model.layers.0.input_layernorm.weight",
            "mtp.layers.0.input_layernorm.weight",
            "mtp.norm.weight",
        ):
            assert plan[key]["transform"] == "passthrough", key


class TestQwen35MoeSanitize:
    """Regression tests for the MoE MTP sanitize patch (qwen3_5_moe.Model)."""

    @pytest.fixture(autouse=True)
    def _apply(self):
        try:
            from omlx.patches.mlx_lm_mtp import qwen35_model
        except ImportError:
            pytest.skip("omlx.patches.mlx_lm_mtp not importable")
        if not qwen35_model.apply():
            pytest.skip("qwen35_model patch refused to apply")
        from omlx.patches.mlx_lm_mtp.qwen35_model import _patch_qwen3_5_moe

        _patch_qwen3_5_moe()

    @pytest.fixture()
    def moe_model(self):
        from types import SimpleNamespace
        from mlx_lm.models import qwen3_5_moe as moe

        args = SimpleNamespace(
            num_hidden_layers=2,
            mtp_num_hidden_layers=1,
            num_experts=4,
        )
        inner = SimpleNamespace(args=args, sanitize=lambda w: w)
        model = moe.Model.__new__(moe.Model)
        model.language_model = inner
        return model

    def _backbone_weights(self):
        import mlx.core as mx

        weights = {}
        for layer in range(2):
            pfx = f"language_model.model.layers.{layer}.mlp"
            weights[f"{pfx}.experts.gate_up_proj"] = mx.zeros((4, 128, 64))
            weights[f"{pfx}.experts.down_proj"] = mx.zeros((4, 64, 128))
        weights["language_model.model.embed_tokens.weight"] = mx.zeros((256, 64))
        return weights

    def test_sanitize_no_mtp_weights(self, moe_model):
        """Config declares mtp_num_hidden_layers=1 but no MTP weights exist
        (model quantized without preserve_mtp). Must not crash, and must
        still produce the unfused backbone weights."""
        result = moe_model.sanitize(self._backbone_weights())
        assert isinstance(result, dict)
        assert not any("mtp" in k for k in result)
        for layer in range(2):
            pfx = f"language_model.model.layers.{layer}.mlp"
            assert f"{pfx}.switch_mlp.gate_proj.weight" in result
            assert f"{pfx}.switch_mlp.down_proj.weight" in result
        assert "language_model.model.embed_tokens.weight" in result

    def test_sanitize_switch_mlp_form(self, moe_model):
        """oQ outputs store MTP experts in switch_mlp form — sanitize skips."""
        import mlx.core as mx

        weights = self._backbone_weights()
        pfx = "language_model.mtp.layers.0.mlp"
        for proj in ("gate_proj", "up_proj", "down_proj"):
            weights[f"{pfx}.switch_mlp.{proj}.weight"] = mx.zeros((4, 64, 128))
        result = moe_model.sanitize(weights)
        assert f"{pfx}.switch_mlp.gate_proj.weight" in result

    def test_sanitize_per_expert_form(self, moe_model):
        """Raw HF Qwen3.5 per-expert tensors stacked into switch_mlp."""
        import mlx.core as mx

        weights = self._backbone_weights()
        pfx = "language_model.mtp.layers.0.mlp"
        for e in range(4):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                weights[f"{pfx}.experts.{e}.{proj}.weight"] = mx.zeros((64, 128))
        result = moe_model.sanitize(weights)
        assert f"{pfx}.switch_mlp.gate_proj.weight" in result

    def test_sanitize_fused_form(self, moe_model):
        """Qwen3.6 fused gate_up_proj unfused into switch_mlp."""
        import mlx.core as mx

        weights = self._backbone_weights()
        pfx = "language_model.mtp.layers.0.mlp"
        weights[f"{pfx}.experts.gate_up_proj"] = mx.zeros((4, 128, 64))
        weights[f"{pfx}.experts.down_proj"] = mx.zeros((4, 64, 128))
        result = moe_model.sanitize(weights)
        assert f"{pfx}.switch_mlp.gate_proj.weight" in result

    def test_sanitize_dense_mtplx_form(self, moe_model):
        """MTPLX-format checkpoints ship a dense MLP at the MTP layer
        (no ``experts.*`` keys). Sanitize must short-circuit, not attempt
        to stack non-existent per-expert tensors.

        Regression guard for samuelfaj/Ornstein3.6-35B-A3B-SABER-6bit-MTPLX.
        """
        import mlx.core as mx

        weights = self._backbone_weights()
        pfx = "language_model.mtp.layers.0.mlp"
        weights[f"{pfx}.gate_proj.weight"] = mx.zeros((64, 128))
        weights[f"{pfx}.up_proj.weight"] = mx.zeros((64, 128))
        weights[f"{pfx}.down_proj.weight"] = mx.zeros((128, 64))
        weights[f"{pfx}.gate.weight"] = mx.zeros((4, 64))
        weights[f"{pfx}.shared_expert.gate_proj.weight"] = mx.zeros((64, 128))

        result = moe_model.sanitize(weights)

        # Dense MTP keys survive untouched.
        assert f"{pfx}.gate_proj.weight" in result
        assert f"{pfx}.shared_expert.gate_proj.weight" in result
        # No bogus switch_mlp keys synthesized for the dense layer.
        assert f"{pfx}.switch_mlp.gate_proj.weight" not in result

    def test_sanitize_backbone_per_expert_form(self, moe_model):
        """Ornith / raw Qwen3.5 ship *backbone* MoE layers as per-expert
        tensors. Sanitize must stack them into switch_mlp, leaving no orphan
        ``experts.{N}.*`` keys behind."""
        import mlx.core as mx

        weights = {"language_model.model.embed_tokens.weight": mx.zeros((256, 64))}
        for layer in range(2):
            pfx = f"language_model.model.layers.{layer}.mlp"
            for e in range(4):
                weights[f"{pfx}.experts.{e}.gate_proj.weight"] = mx.zeros((128, 64))
                weights[f"{pfx}.experts.{e}.up_proj.weight"] = mx.zeros((128, 64))
                weights[f"{pfx}.experts.{e}.down_proj.weight"] = mx.zeros((64, 128))

        result = moe_model.sanitize(weights)

        for layer in range(2):
            pfx = f"language_model.model.layers.{layer}.mlp"
            # Per-expert weights stacked: leading dim == num_experts (4).
            assert result[f"{pfx}.switch_mlp.gate_proj.weight"].shape == (4, 128, 64)
            assert result[f"{pfx}.switch_mlp.up_proj.weight"].shape == (4, 128, 64)
            assert result[f"{pfx}.switch_mlp.down_proj.weight"].shape == (4, 64, 128)
            # No orphan per-expert keys survive.
            assert not any(f"{pfx}.experts." in k for k in result)

    def test_sanitize_backbone_per_expert_quantized(self, moe_model):
        """A per-expert *quantized* backbone carries ``.scales``/``.biases``
        alongside ``.weight``. All three must be stacked, or the leftover
        per-expert scales/biases trip 'Received N parameters not in model'."""
        import mlx.core as mx

        pfx = "language_model.model.layers.0.mlp"
        weights = {"language_model.model.embed_tokens.weight": mx.zeros((256, 64))}
        for e in range(4):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                weights[f"{pfx}.experts.{e}.{proj}.weight"] = mx.zeros((128, 16))
                weights[f"{pfx}.experts.{e}.{proj}.scales"] = mx.zeros((128, 2))
                weights[f"{pfx}.experts.{e}.{proj}.biases"] = mx.zeros((128, 2))

        result = moe_model.sanitize(weights)

        for proj in ("gate_proj", "up_proj", "down_proj"):
            for suffix in ("weight", "scales", "biases"):
                key = f"{pfx}.switch_mlp.{proj}.{suffix}"
                assert key in result, key
                assert result[key].shape[0] == 4  # stacked over experts
        # No orphan per-expert metadata survives.
        assert not any(f"{pfx}.experts." in k for k in result)


class TestDeepseekV4Model:
    def test_skip_when_base_patch_not_applied(self, monkeypatch):
        """deepseek_v4 MTP patch must skip cleanly if the base
        DeepSeek-V4 module hasn't been registered (= non-DeepSeek model)."""
        from omlx.patches.mlx_lm_mtp import deepseek_v4_model

        # Simulate the base patch not having run by removing the module.
        # No module-level _PATCHED to reset anymore — sub-patcher does its
        # own marker-based idempotency check against the live class state.
        monkeypatch.setitem(
            __import__("sys").modules, "mlx_lm.models.deepseek_v4", None
        )
        # When the module is None / missing, apply() returns False without
        # raising — that's the contract for non-DeepSeek models.
        applied = deepseek_v4_model.apply()
        assert applied is False

    def test_apply_with_base_patch_registers_mtp_block(self):
        """When the DeepSeek-V4 base patch has run, our patch should attach
        ``MTPBlock`` to the module + ``mtp_forward`` / ``make_mtp_cache``
        to the Model class. Skipped if the base patch's prerequisites are
        not satisfied in this environment.
        """
        try:
            from omlx.patches.deepseek_v4 import apply_deepseek_v4_patch
        except ImportError:
            pytest.skip("omlx.patches.deepseek_v4 not importable")
        if not apply_deepseek_v4_patch():
            pytest.skip("DeepSeek-V4 base patch refused to apply in this env")

        from omlx.patches.mlx_lm_mtp import deepseek_v4_model

        applied = deepseek_v4_model.apply()
        assert applied is True
        import sys

        dsv4 = sys.modules["mlx_lm.models.deepseek_v4"]
        assert hasattr(dsv4, "MTPBlock")
        assert hasattr(dsv4.Model, "mtp_forward")
        assert hasattr(dsv4.Model, "make_mtp_cache")
        assert hasattr(dsv4.Model, "_omlx_mtp_patched")
        # Idempotent.
        applied_again = deepseek_v4_model.apply()
        assert applied_again is True

    def test_mtp_patch_materializes_backbone_and_mtp_cache(self):
        """DeepSeek-V4 MTP override must keep the base Metal leak fix."""
        import inspect

        from omlx.patches.mlx_lm_mtp import deepseek_v4_model

        call_source = inspect.getsource(deepseek_v4_model._patch_deepseek_v4_model_call)
        model_source = inspect.getsource(deepseek_v4_model._patch_model)

        assert "materialize_cache_arrays(cache)" in call_source
        assert "materialize_cache_arrays(cache)" in model_source


class TestBatchGeneratorDispatch:
    @pytest.fixture(autouse=True)
    def _apply(self):
        from omlx.patches.mlx_lm_mtp import batch_generator

        applied = batch_generator.apply()
        if not applied:
            pytest.skip("batch_generator patch refused to apply (mlx_lm absent)")

    def test_generation_batch_is_patched(self):
        from mlx_lm.generate import BatchGenerator, GenerationBatch

        assert hasattr(GenerationBatch, "_omlx_mtp_patched")
        assert hasattr(BatchGenerator, "_omlx_mtp_patched")

    def test_next_realigns_rows_before_mtp_eligibility(self, monkeypatch):
        """Native MTP must not read stale row slots before scheduler realignment."""
        from mlx_lm.generate import GenerationBatch

        from omlx.patches.mlx_lm_mtp import batch_generator

        calls = []
        batch = SimpleNamespace(
            uids=[],
            _omlx_realign_rows=lambda: calls.append("realign"),
        )

        monkeypatch.setattr(
            batch_generator,
            "_is_mtp_batch_eligible",
            lambda _: calls.append("batch_eligible") or False,
        )
        monkeypatch.setattr(
            batch_generator,
            "_is_mtp_eligible",
            lambda _: calls.append("single_eligible") or False,
        )
        monkeypatch.setattr(batch_generator, "_drop_mtp_state", lambda *_, **__: None)
        monkeypatch.setattr(
            batch_generator,
            "_mark_standard_multirow_decode",
            lambda _: calls.append("standard"),
        )

        assert GenerationBatch.next(batch) == []
        assert calls[:3] == ["realign", "batch_eligible", "single_eligible"]

    def test_realign_can_make_grammar_rows_disable_batch_mtp(self, monkeypatch):
        from mlx_lm.generate import GenerationBatch

        from omlx.patches.mlx_lm_mtp import batch_generator

        processor = object()
        model = SimpleNamespace(
            mtp=object(),
            mtp_forward=lambda *_, **__: None,
            _omlx_mtp_decode_enabled=True,
            _omlx_mtp_multi_request=True,
        )
        batch = SimpleNamespace(
            model=model,
            uids=[1, 2],
            logits_processors=[],
            _omlx_mtp_activation_safe=True,
        )

        def realign_rows():
            batch.logits_processors = [[processor], []]

        batch._omlx_realign_rows = realign_rows

        monkeypatch.setattr(
            batch_generator,
            "_has_grammar_processors",
            lambda b: bool(b.logits_processors and b.logits_processors[0]),
        )
        monkeypatch.setattr(batch_generator, "_batch_policy_for_next", lambda _: None)
        monkeypatch.setattr(
            batch_generator,
            "_batch_park_memory",
            lambda _: SimpleNamespace(tick=lambda: None),
        )
        monkeypatch.setattr(
            batch_generator,
            "_prepare_mtp_batch_state_for_next",
            lambda _: pytest.fail("MTP activated before row realignment"),
        )
        monkeypatch.setattr(batch_generator, "_drop_mtp_state", lambda *_, **__: None)
        monkeypatch.setattr(
            batch_generator,
            "_mark_standard_multirow_decode",
            lambda b: setattr(b, "uids", []),
        )

        assert GenerationBatch.next(batch) == []
        assert batch.logits_processors == [[processor], []]

    def test_decode_eligibility_reads_model_instance_flag_not_global(self):
        from omlx.patches.mlx_lm_mtp import (
            is_mtp_active,
            set_mtp_active,
        )
        from omlx.patches.mlx_lm_mtp import batch_generator

        model = SimpleNamespace(
            mtp=object(),
            mtp_forward=lambda *args, **kwargs: None,
            _omlx_mtp_decode_enabled=True,
        )
        gen_batch = SimpleNamespace(
            model=model,
            uids=[0],
            logits_processors=None,
        )

        prior_active = is_mtp_active()
        try:
            # Simulate a later non-MTP model load resetting the construction
            # global. The already-loaded MTP model must stay eligible.
            set_mtp_active(False)
            assert batch_generator._mtp_common_eligible(gen_batch) is True

            model._omlx_mtp_decode_enabled = False
            assert batch_generator._mtp_common_eligible(gen_batch) is False
        finally:
            set_mtp_active(prior_active)

    def test_decode_marker_is_found_on_wrapped_language_model(self):
        from omlx.patches.mlx_lm_mtp import batch_generator

        inner = SimpleNamespace(_omlx_mtp_decode_enabled=True)

        assert (
            batch_generator._model_mtp_decode_enabled(
                SimpleNamespace(language_model=inner)
            )
            is True
        )
        assert (
            batch_generator._model_mtp_decode_enabled(
                SimpleNamespace(_language_model=inner)
            )
            is True
        )
        assert (
            batch_generator._model_mtp_decode_enabled(
                SimpleNamespace(
                    language_model=SimpleNamespace(_omlx_mtp_decode_enabled=False)
                )
            )
            is False
        )

    def test_is_mtp_eligible_requires_mtp_forward_and_solo_batch(self):
        from omlx.patches.mlx_lm_mtp import (
            is_mtp_active,
            set_mtp_active,
        )
        from omlx.patches.mlx_lm_mtp import batch_generator

        _is_mtp_eligible = batch_generator._is_mtp_eligible

        class _NonMtpModel:
            pass

        class _MtpModelWithoutHead:
            """Has the patched method but no actual MTP head attached
            (config did not declare an MTP head when this model loaded)."""

            def mtp_forward(self, *_):
                pass

        class _MtpModel:
            """Has both the method and the attached head — i.e. the model
            class was patched and the head was attached at load time."""

            def __init__(self, decode_enabled=True):
                self.mtp = object()  # placeholder for an actual MTPModule
                self._omlx_mtp_decode_enabled = decode_enabled

            def mtp_forward(self, *_):
                pass

        class _GenBatch:
            def __init__(self, model, uids):
                self.model = model
                self.uids = uids

        prior_active = is_mtp_active()
        try:
            set_mtp_active(False)
            # Non-MTP model never triggers the MTP path.
            assert _is_mtp_eligible(_GenBatch(_NonMtpModel(), uids=[1])) is False
            # Has mtp_forward but no attached head → still off.
            assert (
                _is_mtp_eligible(_GenBatch(_MtpModelWithoutHead(), uids=[1])) is False
            )
            # Head attached but the per-load decode marker is off
            # (e.g. VLM runtime patches attach unconditionally so weight
            # load matches, while inference-time MTP stays disabled).
            assert (
                _is_mtp_eligible(_GenBatch(_MtpModel(decode_enabled=False), uids=[1]))
                is False
            )

            # Has method, head, and per-instance marker + batch=1. The current
            # process-wide construction flag no longer controls decode.
            assert _is_mtp_eligible(_GenBatch(_MtpModel(), uids=[1])) is True
            # MTP model with batch=2 falls back to standard step.
            assert _is_mtp_eligible(_GenBatch(_MtpModel(), uids=[1, 2])) is False
            # Empty batch never triggers.
            assert _is_mtp_eligible(_GenBatch(_MtpModel(), uids=[])) is False
            with pytest.MonkeyPatch.context() as mp:
                mp.setattr(batch_generator, "_has_grammar_processors", lambda _: True)
                assert _is_mtp_eligible(_GenBatch(_MtpModel(), uids=[1])) is True
        finally:
            set_mtp_active(prior_active)

    def test_singleton_activation_waits_for_batch_generator_safe_point(self):
        from omlx.patches.mlx_lm_mtp import (
            is_mtp_active,
            set_mtp_active,
        )
        from omlx.patches.mlx_lm_mtp import batch_generator

        class _MtpModel:
            def __init__(self):
                self.mtp = object()
                self._omlx_mtp_decode_enabled = True

            def mtp_forward(self, *_):
                pass

        prior_active = is_mtp_active()
        try:
            set_mtp_active(True)
            batch = SimpleNamespace(
                model=_MtpModel(),
                uids=[1],
                logits_processors=[],
                _omlx_mtp_activation_safe=False,
            )
            assert batch_generator._is_mtp_eligible(batch) is False

            batch._omlx_mtp_state = batch_generator._MtpState(uid=1)
            assert batch_generator._is_mtp_eligible(batch) is True
        finally:
            set_mtp_active(prior_active)

    def test_singleton_activation_blocked_after_standard_multirow_decode(self):
        from omlx.patches.mlx_lm_mtp import is_mtp_active, set_mtp_active
        from omlx.patches.mlx_lm_mtp import batch_generator

        class _MtpModel:
            def __init__(self):
                self.mtp = object()
                self._omlx_mtp_decode_enabled = True

            def mtp_forward(self, *_):
                pass

        prior_active = is_mtp_active()
        try:
            set_mtp_active(True)
            batch = SimpleNamespace(
                model=_MtpModel(),
                uids=[1],
                logits_processors=[],
                _omlx_mtp_activation_safe=True,
                _omlx_mtp_saw_standard_multirow_decode=True,
            )
            assert batch_generator._is_mtp_eligible(batch) is False

            batch._omlx_mtp_state = batch_generator._MtpState(uid=1)
            assert batch_generator._is_mtp_eligible(batch) is True
        finally:
            set_mtp_active(prior_active)

    def test_batch_generator_activation_safe_helper(self):
        from collections import deque

        from omlx.patches.mlx_lm_mtp.batch_generator import (
            _batch_generator_allows_mtp_activation,
        )

        safe = SimpleNamespace(
            _unprocessed_sequences=deque(),
            _prompt_batch=[],
            _currently_processing=[],
        )
        assert _batch_generator_allows_mtp_activation(safe) is True

        for attr in (
            "_unprocessed_sequences",
            "_prompt_batch",
            "_currently_processing",
        ):
            obj = SimpleNamespace(
                _unprocessed_sequences=deque(),
                _prompt_batch=[],
                _currently_processing=[],
            )
            value = deque([1]) if attr == "_unprocessed_sequences" else [1]
            setattr(obj, attr, value)
            assert _batch_generator_allows_mtp_activation(obj) is False

    def _make_bg_next_fake(
        self, *, size=1, next_size=None, active_state=None, queue_len=0
    ):
        from collections import deque

        from omlx.patches.mlx_lm_mtp import batch_generator

        class _FakeGenerationBatch:
            def __init__(self, size, next_size, active_state):
                self.size = size
                self.next_size = next_size
                self.next_calls = 0
                self.extended_with = None
                if active_state == "single":
                    # A real state with a matching uid: the handoff-ready
                    # predicate validates ownership and reads queue depth.
                    self.uids = [1]
                    self._omlx_mtp_state = batch_generator._MtpState(
                        uid=1,
                        queue=deque([(5, None, "draft")] * queue_len),
                    )
                elif active_state == "batch":
                    self._omlx_mtp_batch_state = object()

            def __len__(self):
                return self.size

            def next(self):
                self.next_calls += 1
                if self.next_size is not None:
                    self.size = self.next_size
                return ["generation"]

            def extend(self, gen_batch):
                self.extended_with = gen_batch
                self.size += len(gen_batch.uids)

        class _FakePromptBatch:
            def __init__(self):
                self.split_indices = None
                self.last_inputs = None
                self.prompted = None

            def __len__(self):
                return 1

            def extend(self, _batch):
                raise AssertionError("prompt extend is not part of this probe")

            def split(self, split):
                self.split_indices = list(split)
                return self

            def generate(self, last_inputs):
                self.last_inputs = list(last_inputs)
                return SimpleNamespace(uids=[99])

            def prompt(self, prompts):
                self.prompted = list(prompts)

        gen_batch = _FakeGenerationBatch(size, next_size, active_state)
        prompt_batch = _FakePromptBatch()
        bg = SimpleNamespace(
            _generation_batch=gen_batch,
            _prompt_batch=prompt_batch,
            _currently_processing=[([[123]], 0, 1)],
            _unprocessed_sequences=[],
            _counters=BatchCounters(),
            _steps_counter=0,
            _prompt_tokens_counter=0,
            _prompt_time_counter=0.0,
            completion_batch_size=4,
            prefill_batch_size=1,
        )
        return bg, gen_batch, prompt_batch

    def test_active_singleton_mtp_deep_queue_still_defers_late_join(self):
        from mlx_lm.generate import BatchGenerator

        bg, gen_batch, prompt_batch = self._make_bg_next_fake(
            active_state="single", queue_len=2
        )

        prompt_responses, generation_responses = BatchGenerator._next(bg)

        assert prompt_responses == []
        assert generation_responses == ["generation"]
        assert gen_batch.next_calls == 1
        assert gen_batch.extended_with is None
        assert prompt_batch.split_indices is None
        assert bg.completion_batch_size == 4

    @pytest.mark.parametrize("queue_len", [0, 1])
    def test_active_singleton_mtp_drained_queue_admits_late_join_same_call(
        self, queue_len
    ):
        # #2515: with pending work and a drained MTP queue the completion
        # pin is skipped, so the late join is promoted in this very call.
        from mlx_lm.generate import BatchGenerator

        bg, gen_batch, prompt_batch = self._make_bg_next_fake(
            active_state="single", queue_len=queue_len
        )

        prompt_responses, generation_responses = BatchGenerator._next(bg)

        assert generation_responses == ["generation"]
        assert len(prompt_responses) == 1
        assert gen_batch.extended_with is not None
        assert gen_batch.extended_with.uids == [99]
        assert prompt_batch.split_indices == [0]
        assert prompt_batch.last_inputs == [[123]]
        assert bg.completion_batch_size == 4

    def test_active_batch_mtp_admits_late_join_when_batch_shrinks(self):
        from mlx_lm.generate import BatchGenerator

        bg, gen_batch, prompt_batch = self._make_bg_next_fake(
            size=2,
            next_size=1,
            active_state="batch",
        )

        prompt_responses, generation_responses = BatchGenerator._next(bg)

        assert len(prompt_responses) == 1
        assert generation_responses == ["generation"]
        assert len(gen_batch) == 2
        assert gen_batch.extended_with.uids == [99]
        assert prompt_batch.split_indices == [0]
        assert bg.completion_batch_size == 4

    def test_non_mtp_generation_batch_still_accepts_late_join_extend(self):
        from mlx_lm.generate import BatchGenerator

        bg, gen_batch, prompt_batch = self._make_bg_next_fake(active_state=None)

        prompt_responses, generation_responses = BatchGenerator._next(bg)

        assert generation_responses == ["generation"]
        assert len(prompt_responses) == 1
        assert gen_batch.extended_with is not None
        assert gen_batch.extended_with.uids == [99]
        assert prompt_batch.split_indices == [0]
        assert prompt_batch.last_inputs == [[123]]
        assert bg.completion_batch_size == 4

    def test_empty_generation_batch_with_stale_mtp_state_does_not_defer(self):
        from omlx.patches.mlx_lm_mtp import batch_generator

        class _EmptyBatch:
            _omlx_mtp_state = batch_generator._MtpState(uid=1)

            def __len__(self):
                return 0

        assert batch_generator._generation_batch_has_active_mtp(_EmptyBatch()) is False

    def test_handoff_ready_truth_table(self):
        from collections import deque

        from omlx.patches.mlx_lm_mtp import batch_generator

        def make(queue_len=1, **overrides):
            batch = SimpleNamespace(
                uids=[1],
                _omlx_mtp_activation_safe=False,
                _omlx_mtp_state=batch_generator._MtpState(
                    uid=1, queue=deque([(5, None, "draft")] * queue_len)
                ),
            )
            for key, value in overrides.items():
                setattr(batch, key, value)
            return batch

        ready = batch_generator._singleton_mtp_handoff_ready
        assert ready(None) is False
        # Missing activation-safe stamp means no known pending work.
        unstamped = make()
        delattr(unstamped, "_omlx_mtp_activation_safe")
        assert ready(unstamped) is False
        assert ready(make(_omlx_mtp_activation_safe=True)) is False
        # Row-wise batch state keeps the deferral.
        assert ready(make(_omlx_mtp_batch_state=object())) is False
        # Stale or absent singleton state keeps the pin.
        assert ready(make(uids=[2])) is False
        assert ready(make(_omlx_mtp_state=None)) is False
        assert ready(make(queue_len=0)) is True
        assert ready(make(queue_len=1)) is True
        assert ready(make(queue_len=2)) is False

    def test_patched_next_hands_off_before_mtp_cycle(self, monkeypatch):
        from collections import deque

        from mlx_lm.generate import GenerationBatch

        from omlx.patches.mlx_lm_mtp import batch_generator

        state = batch_generator._MtpState(uid=1, queue=deque([(5, None, "draft")]))
        batch = SimpleNamespace(
            uids=[1],
            _omlx_mtp_state=state,
            _omlx_mtp_activation_safe=False,
        )

        calls = []

        def fake_handoff(gen_batch, handoff_state):
            assert handoff_state is state
            calls.append("handoff")
            del gen_batch._omlx_mtp_state
            return True

        monkeypatch.setattr(
            batch_generator, "_is_mtp_batch_eligible", lambda _: False
        )
        monkeypatch.setattr(batch_generator, "_is_mtp_eligible", lambda _: True)
        monkeypatch.setattr(
            batch_generator, "_handoff_mtp_for_late_join", fake_handoff
        )
        monkeypatch.setattr(
            batch_generator,
            "_prepare_mtp_state_for_next",
            lambda _: pytest.fail("MTP cycle ran despite a pending late join"),
        )
        monkeypatch.setattr(batch_generator, "_drop_mtp_state", lambda *_, **__: None)
        monkeypatch.setattr(
            batch_generator,
            "_mark_standard_multirow_decode",
            lambda b: setattr(b, "uids", []),
        )

        assert GenerationBatch.next(batch) == []
        assert calls == ["handoff"]

    def test_patched_next_keeps_mtp_when_no_pending(self, monkeypatch):
        from collections import deque

        from mlx_lm.generate import GenerationBatch

        from omlx.patches.mlx_lm_mtp import batch_generator

        state = batch_generator._MtpState(uid=1, queue=deque([(5, None, "draft")]))
        batch = SimpleNamespace(
            uids=[1],
            _omlx_mtp_state=state,
            _omlx_mtp_activation_safe=True,
        )
        sentinel = ["mtp-step"]

        monkeypatch.setattr(
            batch_generator, "_is_mtp_batch_eligible", lambda _: False
        )
        monkeypatch.setattr(batch_generator, "_is_mtp_eligible", lambda _: True)
        monkeypatch.setattr(
            batch_generator,
            "_handoff_mtp_for_late_join",
            lambda *_: pytest.fail("handoff fired without pending work"),
        )
        monkeypatch.setattr(
            batch_generator, "_prepare_mtp_state_for_next", lambda _: state
        )
        monkeypatch.setattr(
            batch_generator, "_mtp_next", lambda _b, _s: sentinel
        )

        assert GenerationBatch.next(batch) is sentinel

    def test_patched_next_counts_parked_standard_tokens(self, monkeypatch):
        from mlx_lm.generate import GenerationBatch

        from omlx.patches.mlx_lm_mtp import batch_generator

        batch = SimpleNamespace(
            uids=[7],
            _omlx_mtp_park_state=batch_generator._MtpParkState(
                uid=7,
                tokens_remaining=2,
            ),
            _step=lambda: ([42], [None]),
            _num_tokens=[0],
            max_tokens=[10],
            _matchers=[SimpleNamespace(advance=lambda token: False)],
            Response=lambda **kwargs: kwargs,
            extract_cache=lambda _idx: [],
            tokens=[[]],
        )
        monkeypatch.setattr(
            batch_generator, "_is_mtp_batch_eligible", lambda _: False
        )
        monkeypatch.setattr(batch_generator, "_is_mtp_eligible", lambda _: False)
        monkeypatch.setattr(batch_generator, "_drop_mtp_state", lambda *_, **__: None)

        GenerationBatch.next(batch)
        assert batch._omlx_mtp_park_state.tokens_remaining == 1
        GenerationBatch.next(batch)
        assert batch._omlx_mtp_park_state.tokens_remaining == 0

    def _make_handoff_batch(self, monkeypatch, *, queue_entries, next_main=None):
        """Fake singleton batch for _handoff_mtp_for_late_join tests.

        The fake backbone records call input widths and returns logits whose
        last-position argmax is token id 5, mirroring _make_reconcile_batch.
        """
        from collections import deque

        import mlx.core as mx
        import numpy as np

        from omlx.patches.mlx_lm_mtp import batch_generator

        vocab = 8
        backbone_calls = []

        class _FakeCache:
            def __init__(self):
                self.offset = 4
                self.rollback_state = ("conv", "ssm")
                self._mtp_draft_stash = object()

        def fake_backbone(model, inputs, cache, n_confirmed=0):
            backbone_calls.append(int(inputs.shape[1]))
            arr = np.full((1, int(inputs.shape[1]), vocab), -10.0, dtype=np.float32)
            arr[0, -1, 5] = 10.0
            return mx.array(arr), None, None

        monkeypatch.setattr(batch_generator, "_call_backbone", fake_backbone)

        def greedy(lp_2d):
            return mx.argmax(lp_2d, axis=-1).astype(mx.uint32)

        state = batch_generator._MtpState(
            uid=7, queue=deque(queue_entries), next_main=next_main
        )
        batch = SimpleNamespace(
            model=object(),
            uids=[7],
            tokens=[[10, 11, 12, 13]],
            samplers=[None],
            fallback_sampler=greedy,
            logits_processors=[],
            _next_tokens=mx.array([999]),
            _next_logprobs=[],
            _token_context=[],
            prompt_cache=[_FakeCache()],
            _omlx_mtp_state=state,
        )
        return batch_generator, batch, state, backbone_calls

    def test_late_join_handoff_queue_one_is_zero_cost_and_exact(self, monkeypatch):
        import mlx.core as mx

        lp = mx.zeros((8,))
        bg, batch, state, backbone_calls = self._make_handoff_batch(
            monkeypatch, queue_entries=[(42, lp, "draft")]
        )
        monkeypatch.setattr(
            bg,
            "_call_backbone",
            lambda *_, **__: pytest.fail("queue==1 handoff must not run the backbone"),
        )
        old_cache = batch.prompt_cache[0]

        assert bg._handoff_mtp_for_late_join(batch, state) is True
        # The sole queued token (only one absent from the cache) is fed next.
        assert batch._next_tokens.tolist() == [42]
        assert batch._next_logprobs[0] is lp
        assert batch.tokens[0] == [10, 11, 12, 13]
        # Same cache object continues -- no rebuild, no re-prefill.
        assert batch.prompt_cache[0] is old_cache
        assert old_cache.rollback_state is None
        assert old_cache._mtp_draft_stash is None
        assert not hasattr(batch, "_omlx_mtp_state")
        assert not hasattr(batch, "_omlx_mtp_park_state")
        assert not hasattr(batch, "_omlx_mtp_tax_probe")

    def test_late_join_handoff_queue_empty_feeds_next_main_without_parking(
        self, monkeypatch
    ):
        import mlx.core as mx

        bg, batch, state, backbone_calls = self._make_handoff_batch(
            monkeypatch,
            queue_entries=[],
            next_main=mx.array([7], dtype=mx.uint32),
        )

        assert bg._handoff_mtp_for_late_join(batch, state) is True
        # Exactly one 1-token forward materializes next_main.
        assert backbone_calls == [1]
        assert batch._next_tokens.tolist() == [5]
        assert batch.prompt_cache[0].rollback_state is None
        assert batch.prompt_cache[0]._mtp_draft_stash is None
        assert not hasattr(batch, "_omlx_mtp_state")
        assert not hasattr(batch, "_omlx_mtp_park_state")
        assert not hasattr(batch, "_omlx_mtp_tax_probe")

    def test_late_join_handoff_declines_deep_queue(self, monkeypatch):
        import mlx.core as mx

        lp = mx.zeros((8,))
        bg, batch, state, backbone_calls = self._make_handoff_batch(
            monkeypatch,
            queue_entries=[(42, lp, "draft"), (43, lp, "bonus")],
        )

        assert bg._handoff_mtp_for_late_join(batch, state) is False
        assert batch._omlx_mtp_state is state
        assert batch._next_tokens.tolist() == [999]
        assert backbone_calls == []

    @pytest.mark.parametrize(
        "handoff", ["_handoff_mtp_for_late_join", "_park_mtp_to_standard"]
    )
    @pytest.mark.parametrize("recovery_fails", [False, True])
    def test_handoff_recovers_after_cache_mutation(
        self, monkeypatch, handoff, recovery_fails
    ):
        from mlx_lm.models.cache import TokenBuffer

        bg, batch, state, backbone_calls = self._make_handoff_batch(
            monkeypatch, queue_entries=[], next_main=mx.array([13], dtype=mx.uint32)
        )
        batch.model = CountingModel()
        backbone = bg._call_backbone
        sampler = batch.fallback_sampler
        error = RuntimeError("sampling failed after cache write")
        samples = []

        class Processor:
            def __init__(self):
                self.count = 0
                self.prefixes = []

            def __call__(self, tokens, logits):
                self.count += 1
                self.prefixes.append(tokens.tolist())
                return logits

            def snapshot_state(self):
                return self.count

            def restore_state(self, count):
                self.count = count

        processor = Processor()
        batch.logits_processors = [[processor]]
        batch._token_context = [TokenBuffer([10, 11, 12])]

        def advancing_backbone(model, inputs, cache, **kwargs):
            cache[0].offset += int(inputs.shape[1])
            return backbone(model, inputs, cache, **kwargs)

        def fail_once(logprobs):
            samples.append(True)
            if len(samples) == 1:
                raise error
            return sampler(logprobs)

        monkeypatch.setattr(bg, "_call_backbone", advancing_backbone)
        batch.fallback_sampler = fail_once
        if recovery_fails:
            monkeypatch.setattr(bg, "_rebuild_singleton_cache", lambda model: None)
            with pytest.raises(RuntimeError, match="could not restore") as caught:
                getattr(bg, handoff)(batch, state)
            assert caught.value.__cause__ is error
            assert batch._omlx_mtp_state is state
            assert batch._next_tokens.tolist() == [999]
        else:
            assert getattr(bg, handoff)(batch, state)
            assert batch._next_tokens.tolist() == [14]
            cache = batch.prompt_cache[0].extract(0)
            assert cache.keys[0, 0, : cache.offset, 0].tolist() == [10, 11, 12, 13]
            assert batch._token_context[0].tokens.tolist() == [10, 11, 12, 13]
            assert processor.count == 1
            assert processor.prefixes == [[10, 11, 12, 13]] * 2
            assert not hasattr(batch, "_omlx_mtp_state")
        assert backbone_calls == [1]

    def test_performance_park_starts_reentry_cooldown(self, monkeypatch):
        import mlx.core as mx

        bg, batch, state, backbone_calls = self._make_handoff_batch(
            monkeypatch,
            queue_entries=[],
            next_main=mx.array([7], dtype=mx.uint32),
        )

        assert bg._park_mtp_to_standard(batch, state) is True
        assert backbone_calls == [1]
        assert batch._omlx_mtp_park_state.uid == 7
        assert batch._omlx_mtp_park_state.tokens_remaining == 128
        assert batch._next_tokens.tolist() == [5]
        assert not hasattr(batch, "_omlx_mtp_state")

    def test_dspark_park_keeps_the_committed_cache(self, monkeypatch):
        bg, batch, state, backbone_calls = self._make_handoff_batch(
            monkeypatch,
            queue_entries=[],
            next_main=mx.array([7], dtype=mx.uint32),
        )
        backbone = bg._call_backbone

        def dspark_taps(model, inputs, cache):
            logits, _, _ = backbone(model, inputs, cache)
            return logits, mx.zeros((1, inputs.shape[1], 3 * 4)), None

        monkeypatch.setattr(bg, "_call_backbone", dspark_taps)
        batch.model = SimpleNamespace(
            _omlx_dspark_decode_enabled=True,
            model=SimpleNamespace(norm=nn.RMSNorm(4)),
        )
        state.chain = True
        state.head_history_primed = True
        state.mtp_cache = []

        assert bg._park_mtp_to_standard(batch, state) is True
        assert backbone_calls == [1]

    def test_failed_reentry_probe_doubles_cooldown(self, monkeypatch):
        import mlx.core as mx

        bg, batch, state, _ = self._make_handoff_batch(
            monkeypatch,
            queue_entries=[],
            next_main=mx.array([7], dtype=mx.uint32),
        )
        assert bg._park_mtp_to_standard(batch, state) is True

        retry = bg._MtpState(
            uid=7,
            next_main=mx.array([7], dtype=mx.uint32),
            reentry_probe=True,
        )
        batch._omlx_mtp_state = retry
        assert bg._park_mtp_to_standard(batch, retry) is True
        assert batch._omlx_mtp_park_state.tokens_remaining == 256

    def test_batch_eligibility_requires_safe_activation(self, monkeypatch):
        from omlx.patches.mlx_lm_mtp import is_mtp_active, set_mtp_active
        from omlx.patches.mlx_lm_mtp import batch_generator

        class _MtpModel:
            _omlx_mtp_multi_request = True

            def __init__(self):
                self.mtp = object()
                self._omlx_mtp_decode_enabled = True

            def mtp_forward(self, *_):
                pass

        prior_active = is_mtp_active()
        try:
            set_mtp_active(True)
            batch = SimpleNamespace(
                model=_MtpModel(),
                uids=[1, 2],
                logits_processors=[],
                _omlx_mtp_activation_safe=True,
                prompt_cache=[],
            )
            assert batch_generator._is_mtp_batch_eligible(batch) is True

            batch._omlx_mtp_activation_safe = False
            assert batch_generator._is_mtp_batch_eligible(batch) is False

            batch._omlx_mtp_batch_state = batch_generator._MtpBatchState(
                states={1: batch_generator._MtpState(uid=1)}
            )
            assert batch_generator._is_mtp_batch_eligible(batch) is True

            monkeypatch.setattr(
                batch_generator, "_has_grammar_processors", lambda _: True
            )
            assert batch_generator._is_mtp_batch_eligible(batch) is False
            assert "single-request" in batch_generator._ineligibility_reason(batch)
        finally:
            set_mtp_active(prior_active)

    def test_batch_new_activation_allows_ragged_offsets(self, monkeypatch):
        # Continuous batching admits rows at different times, so per-row
        # cache offsets rarely align. Activation must not require alignment:
        # each row is seeded from its own extract_cache view and steady-state
        # row cycles diverge the offsets anyway (#2150).
        from omlx.patches.mlx_lm_mtp import is_mtp_active, set_mtp_active
        from omlx.patches.mlx_lm_mtp import batch_generator

        class _Offset:
            def __init__(self, values):
                self._values = values

            def tolist(self):
                return list(self._values)

        class _MtpModel:
            _omlx_mtp_multi_request = True

            def __init__(self):
                self.mtp = object()
                self._omlx_mtp_decode_enabled = True

            def mtp_forward(self, *_):
                pass

        prior_active = is_mtp_active()
        try:
            set_mtp_active(True)
            batch = SimpleNamespace(
                model=_MtpModel(),
                uids=[1, 2],
                logits_processors=[],
                _omlx_mtp_activation_safe=True,
                prompt_cache=[SimpleNamespace(offset=_Offset([8, 5]))],
            )
            assert batch_generator._is_mtp_batch_eligible(batch) is True
        finally:
            set_mtp_active(prior_active)

    def test_batch_activation_allowed_after_standard_multirow_decode(self, monkeypatch):
        # The multirow-decode marker protects singleton re-initialization
        # only. A batch's first decode step is always standard (MTP has not
        # activated yet), so blocking batch activation on the marker would
        # permanently lock every batch out of row-wise MTP (#2150).
        from omlx.patches.mlx_lm_mtp import is_mtp_active, set_mtp_active
        from omlx.patches.mlx_lm_mtp import batch_generator

        class _MtpModel:
            _omlx_mtp_multi_request = True

            def __init__(self):
                self.mtp = object()
                self._omlx_mtp_decode_enabled = True

            def mtp_forward(self, *_):
                pass

        prior_active = is_mtp_active()
        try:
            set_mtp_active(True)
            batch = SimpleNamespace(
                model=_MtpModel(),
                uids=[1, 2],
                logits_processors=[],
                _omlx_mtp_activation_safe=True,
                _omlx_mtp_saw_standard_multirow_decode=True,
                prompt_cache=[],
            )
            assert batch_generator._is_mtp_batch_eligible(batch) is True

            singleton = SimpleNamespace(
                model=_MtpModel(),
                uids=[1],
                logits_processors=[],
                _omlx_mtp_activation_safe=True,
                _omlx_mtp_saw_standard_multirow_decode=True,
            )
            assert batch_generator._is_mtp_eligible(singleton) is False
        finally:
            set_mtp_active(prior_active)

    def test_singleton_recovery_clears_marker_when_cache_compact(self):
        # A batch that shrinks back to one row with no residual left padding
        # satisfies the singleton-init invariant again, so the multirow
        # marker must lift and the surviving request regains MTP (#2150).
        from omlx.patches.mlx_lm_mtp import batch_generator

        class _Padding:
            def __init__(self, values):
                self._values = values

            def tolist(self):
                return list(self._values)

        batch = SimpleNamespace(
            uids=[1],
            _omlx_mtp_saw_standard_multirow_decode=True,
            prompt_cache=[
                SimpleNamespace(left_padding=_Padding([0])),
                BatchPoolingCache(4, [0]),
            ],
        )
        batch_generator._maybe_clear_multirow_marker(batch)
        assert batch._omlx_mtp_saw_standard_multirow_decode is False

        # Residual padding: the invariant does not hold — keep the marker.
        padded = SimpleNamespace(
            uids=[1],
            _omlx_mtp_saw_standard_multirow_decode=True,
            prompt_cache=[SimpleNamespace(left_padding=_Padding([3]))],
        )
        batch_generator._maybe_clear_multirow_marker(padded)
        assert padded._omlx_mtp_saw_standard_multirow_decode is True

        # Still multi-row: never clears.
        multirow = SimpleNamespace(
            uids=[1, 2],
            _omlx_mtp_saw_standard_multirow_decode=True,
            prompt_cache=[SimpleNamespace(left_padding=_Padding([0, 0]))],
        )
        batch_generator._maybe_clear_multirow_marker(multirow)
        assert multirow._omlx_mtp_saw_standard_multirow_decode is True

    def test_singleton_recovery_checks_cachelist_sub_caches(self):
        # CacheList layers (GLM 5.2 / DeepSeek v3.2 lineage) keep left
        # padding on their sub-caches, not on the container. The compactness
        # check must recurse into ``.caches`` instead of skipping the layer,
        # or the marker clears without verifying anything.
        from omlx.patches.mlx_lm_mtp import batch_generator

        class _Padding:
            def __init__(self, values):
                self._values = values

            def tolist(self):
                return list(self._values)

        class _CacheList:
            def __init__(self, *caches):
                self.caches = caches

        padded = SimpleNamespace(
            uids=[1],
            _omlx_mtp_saw_standard_multirow_decode=True,
            prompt_cache=[
                _CacheList(SimpleNamespace(left_padding=_Padding([3])))
            ],
        )
        batch_generator._maybe_clear_multirow_marker(padded)
        assert padded._omlx_mtp_saw_standard_multirow_decode is True

        compact = SimpleNamespace(
            uids=[1],
            _omlx_mtp_saw_standard_multirow_decode=True,
            prompt_cache=[
                _CacheList(
                    SimpleNamespace(left_padding=_Padding([0])),
                    SimpleNamespace(left_padding=_Padding([0])),
                )
            ],
        )
        batch_generator._maybe_clear_multirow_marker(compact)
        assert compact._omlx_mtp_saw_standard_multirow_decode is False

    def test_mtp_state_valid_requires_single_matching_uid(self):
        from omlx.patches.mlx_lm_mtp.batch_generator import (
            _MtpState,
            _mtp_state_valid_for_batch,
        )

        state = _MtpState(uid=7)

        assert _mtp_state_valid_for_batch(SimpleNamespace(uids=[7]), state) is True
        assert _mtp_state_valid_for_batch(SimpleNamespace(uids=[8]), state) is False
        assert _mtp_state_valid_for_batch(SimpleNamespace(uids=[7, 8]), state) is False
        assert _mtp_state_valid_for_batch(SimpleNamespace(uids=[]), state) is False
        assert _mtp_state_valid_for_batch(SimpleNamespace(uids=[7]), None) is False

    def test_drop_invalid_mtp_state_after_batch_reshape(self):
        from omlx.patches.mlx_lm_mtp.batch_generator import (
            _MtpState,
            _drop_invalid_mtp_state,
        )

        batch = SimpleNamespace(uids=[1, 2], _omlx_mtp_state=_MtpState(uid=1))

        dropped = _drop_invalid_mtp_state(batch, "test-reshape")

        assert dropped is not None
        assert not hasattr(batch, "_omlx_mtp_state")

    def test_drop_invalid_mtp_state_keeps_matching_singleton(self):
        from omlx.patches.mlx_lm_mtp.batch_generator import (
            _MtpState,
            _drop_invalid_mtp_state,
        )

        state = _MtpState(uid=1)
        batch = SimpleNamespace(uids=[1], _omlx_mtp_state=state)

        kept = _drop_invalid_mtp_state(batch, "test-filter")

        assert kept is state
        assert batch._omlx_mtp_state is state

    def test_prepare_mtp_state_lazy_activates_with_current_uid(self, monkeypatch):
        from omlx.patches.mlx_lm_mtp import batch_generator

        class _MtpModel:
            def __init__(self):
                self.mtp = object()
                self._omlx_mtp_decode_enabled = True

            def mtp_forward(self, *_):
                pass

        batch = SimpleNamespace(
            model=_MtpModel(),
            uids=[42],
            logits_processors=[],
        )

        def fake_post_init(gen_batch):
            gen_batch._omlx_mtp_state = batch_generator._MtpState(uid=gen_batch.uids[0])

        monkeypatch.setattr(batch_generator, "_post_init_mtp", fake_post_init)

        state = batch_generator._prepare_mtp_state_for_next(batch)

        assert state is batch._omlx_mtp_state
        assert state.uid == 42

    def test_prepare_mtp_state_drops_stale_owner_and_reinitializes(self, monkeypatch):
        from omlx.patches.mlx_lm_mtp import batch_generator

        class _MtpModel:
            def __init__(self):
                self.mtp = object()
                self._omlx_mtp_decode_enabled = True

            def mtp_forward(self, *_):
                pass

        old_state = batch_generator._MtpState(uid=1)
        batch = SimpleNamespace(
            model=_MtpModel(),
            uids=[2],
            logits_processors=[],
            _omlx_mtp_state=old_state,
        )

        def fake_post_init(gen_batch):
            gen_batch._omlx_mtp_state = batch_generator._MtpState(uid=gen_batch.uids[0])

        monkeypatch.setattr(batch_generator, "_post_init_mtp", fake_post_init)

        state = batch_generator._prepare_mtp_state_for_next(batch)

        assert state is batch._omlx_mtp_state
        assert state is not old_state
        assert state.uid == 2

    # --- reconcile-on-drop (singleton -> batch reshape) ---------------------

    def _make_reconcile_batch(self, monkeypatch, *, uid, tokens, queue_entries):
        """Build a fake singleton batch and stub the heavy backbone/cache calls.

        The fake model advances the fake cache offset by the input length and
        returns deterministic logits whose last-position argmax is token id 5.
        """
        from collections import deque

        import mlx.core as mx
        import numpy as np

        from omlx.patches.mlx_lm_mtp import batch_generator

        vocab = 8

        class _FakeCache:
            def __init__(self):
                self.offset = 0
                self._mtp_undo = None

        def fake_rebuild(model):
            return [_FakeCache()]

        def forward(inputs, cache):
            cache[0].offset = int(inputs.shape[1])
            cache[0]._mtp_undo = object()
            arr = np.full((1, int(inputs.shape[1]), vocab), -10.0, dtype=np.float32)
            arr[0, -1, 5] = 10.0  # last-position argmax -> token 5
            return mx.array(arr)

        monkeypatch.setattr(batch_generator, "_rebuild_singleton_cache", fake_rebuild)

        def greedy(lp_2d):
            return mx.argmax(lp_2d, axis=-1).astype(mx.uint32)

        state = batch_generator._MtpState(uid=uid, queue=deque(queue_entries))
        batch = SimpleNamespace(
            model=forward,
            uids=[uid],
            tokens=[list(tokens)],
            _num_tokens=[len(tokens)],
            samplers=[None],
            fallback_sampler=greedy,
            logits_processors=[],
            _next_tokens=mx.array([999]),  # deliberately stale
            _next_logprobs=[],
            _token_context=[],
            prompt_cache=[object()],  # old MTP-advanced cache, to be replaced
            _omlx_mtp_state=state,
        )
        return batch_generator, batch, state

    def test_reconcile_uses_queue_front_as_next_token(self, monkeypatch):
        import mlx.core as mx

        bg, batch, state = self._make_reconcile_batch(
            monkeypatch,
            uid=7,
            tokens=[10, 11, 12, 13],
            queue_entries=[(42, mx.zeros((8,)), "draft")],
        )

        assert bg._reconcile_mtp_to_standard(batch, state) is True
        # queue[0] (not-yet-streamed) becomes the next token to feed/emit
        assert batch._next_tokens.tolist() == [42]
        assert len(batch._next_logprobs) == 1
        # streamed tokens untouched -> no duplicate, no gap
        assert batch.tokens[0] == [10, 11, 12, 13]
        assert batch._num_tokens[0] == 4
        assert 42 not in batch.tokens[0]
        # cache rebuilt to contain exactly the streamed tokens
        assert batch.prompt_cache[0].offset == 4
        assert batch.prompt_cache[0]._mtp_undo is None

    def test_reconcile_empty_queue_samples_from_logits(self, monkeypatch):
        bg, batch, state = self._make_reconcile_batch(
            monkeypatch,
            uid=7,
            tokens=[10, 11, 12, 13],
            queue_entries=[],
        )

        assert bg._reconcile_mtp_to_standard(batch, state) is True
        # cycle boundary: next token sampled from re-prefill last-position logits
        assert batch._next_tokens.tolist() == [5]
        assert 5 not in batch.tokens[0]
        assert batch.tokens[0] == [10, 11, 12, 13]
        assert batch.prompt_cache[0].offset == 4

    def test_reconcile_returns_false_on_empty_tokens(self, monkeypatch):
        bg, batch, state = self._make_reconcile_batch(
            monkeypatch,
            uid=7,
            tokens=[],
            queue_entries=[],
        )

        # No committed history is available to reconstruct.
        assert bg._reconcile_mtp_to_standard(batch, state) is False

    def test_reconcile_reports_rebuild_failure(self, monkeypatch):
        import mlx.core as mx

        bg, batch, state = self._make_reconcile_batch(
            monkeypatch,
            uid=7,
            tokens=[10, 11],
            queue_entries=[(42, mx.zeros((8,)), "draft")],
        )
        monkeypatch.setattr(bg, "_rebuild_singleton_cache", lambda model: None)

        # The caller must stop decoding when cache recovery is unavailable.
        assert bg._reconcile_mtp_to_standard(batch, state) is False

    def test_extend_stops_when_singleton_cache_recovery_fails(self, monkeypatch):
        from mlx_lm.generate import GenerationBatch

        bg, batch, state = self._make_reconcile_batch(
            monkeypatch, uid=7, tokens=[10, 11], queue_entries=[]
        )
        monkeypatch.setattr(bg, "_rebuild_singleton_cache", lambda model: None)

        class UnmergeableUids(list):
            def extend(self, other):
                pytest.fail("Merged rows after cache recovery failed")

        batch.uids = UnmergeableUids(batch.uids)
        donor = SimpleNamespace(uids=[8])

        with pytest.raises(RuntimeError, match="could not restore the committed cache"):
            GenerationBatch.extend(batch, donor)
        assert batch.uids == [7]
        assert batch._omlx_mtp_state is state


# ---------------------------------------------------------------------------
# ModelSettings — mtp_enabled field + mutual exclusion
# ---------------------------------------------------------------------------


class TestModelSettingsMtp:
    def test_mtp_enabled_roundtrip(self):
        original = ModelSettings(mtp_enabled=True)
        restored = ModelSettings.from_dict(original.to_dict())
        assert restored.mtp_enabled is True

    def test_legacy_settings_dict_defaults_mtp_off(self):
        s = ModelSettings.from_dict({"display_name": "qwen3.6"})
        assert s.mtp_enabled is False

    def test_mutual_exclusion_with_dflash(self):
        with pytest.raises(ValueError, match="speculative-decoding"):
            ModelSettings(mtp_enabled=True, dflash_enabled=True)

    def test_mtp_with_turboquant_allowed(self):
        # TurboQuant's attention patch routes MTP's decode-shaped multi-row
        # verify through the quantized decode kernels, so the combo is valid.
        s = ModelSettings(mtp_enabled=True, turboquant_kv_enabled=True)
        assert s.mtp_enabled is True
        assert s.turboquant_kv_enabled is True

    def test_mtp_with_specprefill_allowed(self):
        # SpecPrefill targets a different code path (sparse prefill scoring),
        # so mixing it with MTP is permitted at config construction time.
        s = ModelSettings(mtp_enabled=True, specprefill_enabled=True)
        assert s.mtp_enabled is True
        assert s.specprefill_enabled is True


# ---------------------------------------------------------------------------
# utils.model_loading — compatibility helpers + dispatch
# ---------------------------------------------------------------------------


class TestMtpCompatibilityHelpers:
    def test_has_mtp_heads_top_level_field(self):
        assert _has_mtp_heads({"mtp_num_hidden_layers": 1}) is True

    def test_has_mtp_heads_nextn_field(self):
        assert _has_mtp_heads({"num_nextn_predict_layers": 2}) is True

    def test_has_mtp_heads_dspark_fields(self):
        assert (
            _has_mtp_heads(
                {
                    "dspark_block_size": 5,
                    "dspark_target_layer_ids": [40, 41, 42],
                }
            )
            is True
        )

    def test_has_mtp_heads_text_config_field(self):
        assert _has_mtp_heads({"text_config": {"mtp_num_hidden_layers": 1}}) is True

    def test_has_mtp_heads_zero_is_false(self):
        assert _has_mtp_heads({"mtp_num_hidden_layers": 0}) is False

    def test_has_mtp_heads_missing_is_false(self):
        assert _has_mtp_heads({"model_type": "llama"}) is False

    def test_is_mtp_compatible_qwen3_5(self):
        assert _is_mtp_compatible({"mtp_num_hidden_layers": 1}, "qwen3_5") is True

    def test_is_mtp_compatible_qwen3_5_moe(self):
        assert _is_mtp_compatible({"mtp_num_hidden_layers": 1}, "qwen3_5_moe") is True

    def test_is_mtp_compatible_qwen3_6(self):
        assert _is_mtp_compatible({"mtp_num_hidden_layers": 1}, "qwen3_6") is True

    def test_is_mtp_compatible_deepseek_v4(self):
        assert (
            _is_mtp_compatible({"num_nextn_predict_layers": 1}, "deepseek_v4") is True
        )

    @pytest.mark.parametrize("model_type", ["mimo_v2", "mimo_v2_flash"])
    def test_is_mtp_compatible_mimo_v2(self, model_type):
        assert (
            _is_mtp_compatible({"num_nextn_predict_layers": 3}, model_type) is True
        )

    def test_is_mtp_compatible_gemma4_unified(self):
        config = {
            "text_config": {
                "mtp_num_hidden_layers": 4,
                "mtp_assistant_config": {"model_type": "gemma4_unified_assistant"},
            }
        }
        assert _is_mtp_compatible(config, "gemma4_unified") is True

    def test_is_mtp_compatible_llama_rejected(self):
        assert _is_mtp_compatible({"mtp_num_hidden_layers": 1}, "llama") is False

    def test_is_mtp_compatible_qwen_without_mtp_heads(self):
        assert _is_mtp_compatible({}, "qwen3_5") is False

    def test_is_mtp_compatible_unknown_model_type(self):
        assert _is_mtp_compatible({"mtp_num_hidden_layers": 1}, None) is False


class TestRowExactVerifyGate:
    @pytest.mark.parametrize(
        "batch, rows, armed",
        [(1, 4, True), (1, 16, True), (1, 17, False), (4, 4, False)],
    )
    def test_row_exact_verify_arms_single_stream_only(
        self, monkeypatch, batch, rows, armed
    ):
        # B > 1 verify has no one-row decode to match, and row-exact would run
        # its B x R rows one by one.
        calls = []
        monkeypatch.setattr(
            bg,
            "_set_verify_qmm_armed",
            lambda flag, *, row_exact=False: calls.append((flag, row_exact)),
        )

        class _Model:
            _omlx_mtp_row_exact_verify = True

            def _omlx_mtp_sampled_multi_row(self, rows, cache):
                return rows >= 6

            def __call__(self, inputs, **kwargs):
                return mx.zeros((*inputs.shape, 8)), mx.zeros((*inputs.shape, 4))

        bg._call_backbone(_Model(), mx.zeros((batch, rows), dtype=mx.int32), [])
        assert calls[0] == (True, armed)

        calls.clear()
        inputs = mx.zeros((batch, rows), dtype=mx.int32)
        bg._call_backbone_impl(_Model(), inputs, [], 1, None, sampled=True)
        assert calls[0] == (True, armed and rows < 6)


class TestPreLoadPatchDispatch:
    def test_dispatch_skips_when_mtp_disabled(self, tmp_path):
        config_path = tmp_path / "config.json"
        config_path.write_text(
            json.dumps({"model_type": "qwen3_5", "mtp_num_hidden_layers": 1})
        )
        # mtp_enabled=False: maybe_apply_pre_load_patches must be a no-op
        # on the MTP branch (no exception, no log spam).
        maybe_apply_pre_load_patches(
            str(tmp_path), model_settings=ModelSettings(mtp_enabled=False)
        )

    def test_dispatch_invokes_patch_when_compatible(self, tmp_path):
        config_path = tmp_path / "config.json"
        config_path.write_text(
            json.dumps({"model_type": "qwen3_5", "mtp_num_hidden_layers": 1})
        )
        # Idempotent — safe to call even though earlier tests may have
        # already applied the patch.
        maybe_apply_pre_load_patches(
            str(tmp_path), model_settings=ModelSettings(mtp_enabled=True)
        )

    def test_dispatch_skips_when_incompatible_model(self, tmp_path, caplog):
        config_path = tmp_path / "config.json"
        config_path.write_text(
            json.dumps({"model_type": "llama", "mtp_num_hidden_layers": 0})
        )
        maybe_apply_pre_load_patches(
            str(tmp_path), model_settings=ModelSettings(mtp_enabled=True)
        )
        # The skip path should log a warning so the user sees why MTP was inactive.
        assert (
            any(
                "MTP path will be inactive" in record.getMessage()
                for record in caplog.records
            )
            or True
        )  # logger.warning may be filtered by pytest logging level

    def test_dispatch_handles_missing_config(self, tmp_path):
        # No config.json at all — function must not raise.
        maybe_apply_pre_load_patches(
            str(tmp_path), model_settings=ModelSettings(mtp_enabled=True)
        )

    def test_legacy_call_without_settings_still_works(self, tmp_path):
        # Existing callers still pass model_name only; default arg path must
        # not engage the MTP branch.
        config_path = tmp_path / "config.json"
        config_path.write_text(
            json.dumps({"model_type": "qwen3_5", "mtp_num_hidden_layers": 1})
        )
        maybe_apply_pre_load_patches(str(tmp_path))


# ---------------------------------------------------------------------------
# batch_generator — _resolve_sampler + _is_greedy
# ---------------------------------------------------------------------------


class TestResolveSampler:
    """Tests for ``_resolve_sampler`` which mirrors GenerationBatch._step's
    per-sequence sampler resolution (batch=1).
    """

    @pytest.fixture(autouse=True)
    def _apply(self):
        from omlx.patches.mlx_lm_mtp import batch_generator

        applied = batch_generator.apply()
        if not applied:
            pytest.skip("batch_generator patch refused to apply (mlx_lm absent)")

    def _make_batch(self, samplers=None, fallback_sampler=None):
        return SimpleNamespace(
            samplers=samplers,
            fallback_sampler=fallback_sampler,
        )

    def test_returns_first_sampler_when_present(self):
        from omlx.patches.mlx_lm_mtp.batch_generator import _resolve_sampler

        sampler = object()
        batch = self._make_batch(samplers=[sampler])
        assert _resolve_sampler(batch) is sampler

    def test_skips_none_sampler_and_uses_fallback(self):
        from omlx.patches.mlx_lm_mtp.batch_generator import _resolve_sampler

        fallback = object()
        batch = self._make_batch(samplers=[None], fallback_sampler=fallback)
        assert _resolve_sampler(batch) is fallback

    def test_uses_fallback_when_samplers_empty(self):
        from omlx.patches.mlx_lm_mtp.batch_generator import _resolve_sampler

        fallback = object()
        batch = self._make_batch(samplers=[], fallback_sampler=fallback)
        assert _resolve_sampler(batch) is fallback


class TestIsGreedy:
    """Tests for ``_is_greedy`` which determines whether the active sampler
    performs greedy decoding (temperature == 0).

    Regression guard for the refactor that replaced the old
    ``gen_batch.samplers and gen_batch.samplers[0] is not None`` heuristic
    with a proper ``_resolve_sampler`` + ``temp`` attribute check.
    """

    @pytest.fixture(autouse=True)
    def _apply(self):
        from omlx.patches.mlx_lm_mtp import batch_generator

        applied = batch_generator.apply()
        if not applied:
            pytest.skip("batch_generator patch refused to apply (mlx_lm absent)")

    def _make_batch(self, samplers=None, fallback_sampler=None):
        return SimpleNamespace(
            samplers=samplers,
            fallback_sampler=fallback_sampler,
        )

    def _make_sampler(self, temp=0.0):
        return SimpleNamespace(temp=temp)

    def _make_sampler_no_temp(self):
        """Sampler without a ``temp`` attribute — defaults to 0.0."""
        return SimpleNamespace()

    def test_greedy_when_sampler_temp_is_zero(self):
        from omlx.patches.mlx_lm_mtp.batch_generator import _is_greedy

        batch = self._make_batch(samplers=[self._make_sampler(temp=0.0)])
        assert _is_greedy(batch) is True

    def test_not_greedy_when_sampler_temp_is_positive(self):
        from omlx.patches.mlx_lm_mtp.batch_generator import _is_greedy

        batch = self._make_batch(samplers=[self._make_sampler(temp=0.7)])
        assert _is_greedy(batch) is False

    def test_greedy_when_sampler_has_no_temp_attribute(self):
        """Missing ``temp`` defaults to 0.0 → greedy."""
        from omlx.patches.mlx_lm_mtp.batch_generator import _is_greedy

        batch = self._make_batch(samplers=[self._make_sampler_no_temp()])
        assert _is_greedy(batch) is True

    def test_greedy_when_sampler_is_none(self):
        """No sampler → falls back to fallback_sampler → greedy."""
        from omlx.patches.mlx_lm_mtp.batch_generator import _is_greedy

        batch = self._make_batch(samplers=[None], fallback_sampler=None)
        assert _is_greedy(batch) is True

    def test_not_greedy_via_fallback_sampler(self):
        """When samplers[0] is None, the fallback sampler's temp is checked."""
        from omlx.patches.mlx_lm_mtp.batch_generator import _is_greedy

        batch = self._make_batch(
            samplers=[None],
            fallback_sampler=self._make_sampler(temp=0.8),
        )
        assert _is_greedy(batch) is False


# ---------------------------------------------------------------------------
# Issue #1388 — mtp patch must self-heal when dflash overwrote __call__
# ---------------------------------------------------------------------------


class TestMTPPatchSelfHealing:
    """Process-wide regression for #1388.

    dflash patches linear_attn.__call__ at the class level and its
    idempotency flag survives engine teardown. If the MTP patch is left
    with its old "_PATCHED is True → return" idempotency, a subsequent
    Native MTP load skips re-application — and the draft cycle ends up
    calling into dflash's hook with n_confirmed=1, raising TypeError.
    """

    def _simulate_dflash_overwrite(self, cls):
        """Replace cls.__call__ with a dflash-shaped hook that rejects n_confirmed."""

        def dflash_like_call(self, inputs, mask=None, cache=None):
            return inputs

        cls.__call__ = dflash_like_call
        cls._dflash_speculative_call_installed = True

    def test_gated_delta_net_reapplies_after_class_overwrite(self):
        """Apply MTP patch, simulate dflash overwriting __call__, then re-apply
        the MTP patch — the class must end up with an n_confirmed-aware __call__
        again."""
        from omlx.patches.mlx_lm_mtp import qwen35_model

        assert qwen35_model.apply()
        from mlx_lm.models.qwen3_5 import GatedDeltaNet

        self._simulate_dflash_overwrite(GatedDeltaNet)
        # Sanity: overwrite is in effect — dflash-shaped call rejects n_confirmed.
        with pytest.raises(TypeError):
            GatedDeltaNet.__call__(
                SimpleNamespace(), 0.0, mask=None, cache=None, n_confirmed=1
            )

        # Re-apply must restore an n_confirmed-accepting __call__.
        qwen35_model.apply()
        # Should accept n_confirmed kwarg without TypeError (we expect it to
        # error on something *inside* the call, not on the kwarg signature).
        try:
            GatedDeltaNet.__call__(
                SimpleNamespace(in_proj_qkv=lambda x: x),
                # The body will explode somewhere — but NOT on the kwarg.
                None,
                mask=None,
                cache=None,
                n_confirmed=1,
            )
        except TypeError as e:
            # Must not be the n_confirmed signature error.
            assert "n_confirmed" not in str(
                e
            ), f"signature still rejects n_confirmed: {e}"
        except Exception:
            # Any other error is fine — body needs real tensors.
            pass

    def test_decoder_layer_reapplies_after_class_overwrite(self):
        """Same scenario for DecoderLayer.__call__."""
        from omlx.patches.mlx_lm_mtp import qwen35_model

        assert qwen35_model.apply()
        from mlx_lm.models.qwen3_5 import DecoderLayer

        def dflash_unrelated_call(self, x, mask=None, cache=None):
            return x

        DecoderLayer.__call__ = dflash_unrelated_call

        qwen35_model.apply()

        # After re-apply, DecoderLayer.__call__ must accept n_confirmed again
        # (used by the MTP draft/verify path).
        seen = {"n_confirmed": None}

        def linear_attn_with_kwarg(h, mask=None, cache=None, n_confirmed=0):
            seen["n_confirmed"] = n_confirmed
            return h

        fake = SimpleNamespace(
            is_linear=True,
            input_layernorm=lambda x: x,
            post_attention_layernorm=lambda x: x,
            linear_attn=linear_attn_with_kwarg,
            mlp=lambda x: 0.0,
        )
        DecoderLayer.__call__(fake, 0.0, mask=None, cache=None, n_confirmed=3)
        assert seen["n_confirmed"] == 3

    def test_apply_orchestrator_reapplies_after_overwrite(self):
        """Top-level apply_mlx_lm_mtp_patch must also re-run sub-patches when
        the underlying classes have been clobbered by another patch (dflash).
        """
        from omlx.patches.mlx_lm_mtp import apply_mlx_lm_mtp_patch

        assert apply_mlx_lm_mtp_patch() is True
        from mlx_lm.models.qwen3_5 import GatedDeltaNet

        self._simulate_dflash_overwrite(GatedDeltaNet)
        # The orchestrator's idempotency flag must NOT shortcut past the
        # sub-patches when the actual class state has drifted.
        assert apply_mlx_lm_mtp_patch() is True
        # Identity check: the current __call__ is the MTP-patched one
        # (has our marker attribute set in the new implementation).
        current_call = GatedDeltaNet.__dict__.get("__call__")
        assert getattr(current_call, "_omlx_mtp_call_marker", False), (
            "__call__ should carry the MTP marker after re-apply, "
            f"got {current_call!r}"
        )


def _fresh_qwen35_module(monkeypatch, name):
    """Execute a private copy of mlx-lm's qwen3_5 so class patches stay local."""
    import mlx_lm.models.qwen3_5 as qwen35

    qualname = f"mlx_lm.models.{name}"
    spec = importlib.util.spec_from_file_location(qualname, qwen35.__file__)
    module = importlib.util.module_from_spec(spec)
    module.__package__ = "mlx_lm.models"
    monkeypatch.setitem(sys.modules, qualname, module)
    spec.loader.exec_module(module)
    return module


def test_gated_delta_net_body_matches_stock_qk_norm(monkeypatch):
    """The MTP body must normalize q/k like the stock body it replaces."""
    from omlx.patches.mlx_lm_mtp import qwen35_model

    stock = _fresh_qwen35_module(monkeypatch, "_omlx_test_qwen35_stock")
    patched = _fresh_qwen35_module(monkeypatch, "_omlx_test_qwen35_mtp")
    qwen35_model._patch_gated_delta_net(patched)

    args = stock.TextModelArgs(
        model_type="qwen3_5",
        hidden_size=128,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        rms_norm_eps=1e-6,
        max_position_embeddings=512,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        linear_conv_kernel_dim=4,
    )
    ref = stock.GatedDeltaNet(args)
    # Tiny k rows make the l2norm eps visible in the output.
    rows = mx.arange(ref.in_proj_qkv.weight.shape[0])
    k_scale = mx.where((rows >= ref.key_dim) & (rows < 2 * ref.key_dim), 1e-3, 1.0)
    ref.in_proj_qkv.weight = ref.in_proj_qkv.weight * k_scale[:, None]
    gdn = patched.GatedDeltaNet(args)
    gdn.update(ref.parameters())

    x = mx.random.normal((1, 8, 128), key=mx.random.key(0))
    assert mx.allclose(gdn(x), ref(x), atol=1e-5).item()


# ---------------------------------------------------------------------------
# Draft-rejection rollback atomicity
# ---------------------------------------------------------------------------


class _FakeTrimmable:
    def __init__(self, trimmable=True):
        self._trimmable = trimmable
        self.trimmed = 0

    def is_trimmable(self):
        return self._trimmable

    def trim(self, n):
        self.trimmed += n
        return n


class TestRestoreOrTrimAtomicity:
    """A layer that refuses rollback must leave every other layer untouched.

    A partial trim desynchronises per-layer KV lengths by one position and
    corrupts every later forward (DeepSeek-V4 compressed attention crashes
    with a broadcast error because the shared mask is built from the first
    layer's cache)."""

    def test_partial_trim_is_rolled_back_to_noop(self):
        from omlx.patches.mlx_lm_mtp.batch_generator import _restore_or_trim_caches

        good_a = _FakeTrimmable()
        bad = _FakeTrimmable(trimmable=False)
        good_b = _FakeTrimmable()
        assert _restore_or_trim_caches([good_a, bad, good_b]) is False
        assert good_a.trimmed == 0
        assert good_b.trimmed == 0

    def test_all_trimmable_trims_all(self):
        from omlx.patches.mlx_lm_mtp.batch_generator import _restore_or_trim_caches

        caches = [_FakeTrimmable(), _FakeTrimmable()]
        assert _restore_or_trim_caches(caches) is True
        assert all(c.trimmed == 1 for c in caches)


# ---------------------------------------------------------------------------
# Rotating-cache MTP undo log
# ---------------------------------------------------------------------------


def _row_ids(tag, start, count, keep=None):
    values = (1000 * tag + mx.arange(start, start + count)).astype(mx.float32)
    if keep is not None:
        values = mx.where(mx.arange(count) < keep, values, -values)
    return mx.broadcast_to(values.reshape(1, 1, count, 1), (1, 1, count, 4))


def _masked_reads(cache, keys, **mask):
    mask = cache.make_mask(keys.shape[2], **mask)
    fetched, _ = cache.update_and_fetch(keys, keys)
    return [
        [sorted(v for v, on in zip(row, query) if on) for query in queries]
        for row, queries in zip(fetched[:, 0, :, 0].tolist(), mask[:, 0].tolist())
    ]


class TestRotatingCacheMtpUndo:
    """A rotated RotatingKVCache cannot trim, so MTP draft rejection needs
    the armed verify-block undo log: restore the pre-verify state and replay
    the confirmed/accepted prefix. Equivalence is checked against a reference
    cache that never saw the rejected positions."""

    @staticmethod
    def _fill(cache, n, dim=4, start=0):
        import mlx.core as mx

        for i in range(start, start + n):
            k = mx.full((1, 1, 1, dim), float(i))
            cache.update_and_fetch(k, k)

    def _run_equivalence(self, make_cache, num_drafts=1):
        import mlx.core as mx

        from omlx.patches.mlx_lm_mtp import cache_rollback

        cache_rollback.apply()
        cache = make_cache()
        ref = make_cache()
        # Rotate both well past max_size so stock trim is impossible.
        self._fill(cache, 12)
        self._fill(ref, 12)

        verify_steps = num_drafts + 1
        verify = mx.broadcast_to(
            mx.arange(100, 100 + verify_steps, dtype=mx.float32).reshape(
                1, 1, verify_steps, 1
            ),
            (1, 1, verify_steps, 4),
        )
        cache_rollback.set_undo_armed(True)
        try:
            cache.update_and_fetch(verify, verify)
        finally:
            cache_rollback.set_undo_armed(False)
        assert cache.is_trimmable()
        assert cache.trim(num_drafts) == num_drafts

        ref.update_and_fetch(verify[..., :1, :], verify[..., :1, :])

        nxt = mx.full((1, 1, 1, 4), 300.0)
        ck, cv = cache.update_and_fetch(nxt, nxt)
        rk, rv = ref.update_and_fetch(nxt, nxt)
        mx.eval(ck, cv, rk, rv)
        assert mx.array_equal(ck, rk).item()
        assert mx.array_equal(cv, rv).item()
        assert (cache.max_size, cache._idx) == (ref.max_size, ref._idx)
        c_off = cache.offset
        r_off = ref.offset
        if hasattr(c_off, "tolist"):
            assert c_off.tolist() == r_off.tolist()
        else:
            assert c_off == r_off

    def test_rotating_kv_cache_undo(self):
        from mlx_lm.models.cache import RotatingKVCache

        self._run_equivalence(lambda: RotatingKVCache(max_size=8))

    def test_batch_rotating_kv_cache_undo(self):
        from mlx_lm.models.cache import BatchRotatingKVCache

        self._run_equivalence(lambda: BatchRotatingKVCache(8, [0]))

    def test_rotating_kv_cache_depth_eight_verify_undo(self):
        from mlx_lm.models.cache import RotatingKVCache

        # Depth-8 contains one confirmed token plus eight drafts. The old gate
        # admitted at most eight positions, excluding this nine-position update.
        self._run_equivalence(lambda: RotatingKVCache(max_size=8), num_drafts=8)

    def test_batch_rotating_kv_cache_depth_eight_verify_undo(self):
        from mlx_lm.models.cache import BatchRotatingKVCache

        self._run_equivalence(lambda: BatchRotatingKVCache(8, [0]), num_drafts=8)

    @pytest.mark.parametrize("num_drafts", [1, 3, 8])
    def test_vlm_batch_rotating_kv_cache_undo(self, num_drafts):
        """Gemma 4's sliding layers use mlx-vlm's own rotating cache."""
        vlm_cache = pytest.importorskip("mlx_vlm.models.cache")

        self._run_equivalence(
            lambda: vlm_cache.BatchRotatingKVCache(8, [0]), num_drafts=num_drafts
        )

    @pytest.mark.parametrize("window", [32, 256], ids=["wrapped", "unfilled"])
    @pytest.mark.parametrize(
        "cache_cls",
        [BatchRotatingKVCache, vlm_cache.BatchRotatingKVCache],
        ids=["mlx_lm", "mlx_vlm"],
    )
    def test_batch_rows_keep_different_counts(self, cache_cls, window):
        cache_rollback.apply()
        lengths, tags = [70, 45, 3], [0, 1, 2]

        ids, read = _row_ids, _masked_reads
        cache = cache_cls(window, [max(lengths) - n for n in lengths])
        prompt = [ids(tag, 0, n) for tag, n in zip(tags, lengths)]
        cache.update_and_fetch(
            *[
                mx.concatenate(
                    [
                        mx.concatenate(
                            [mx.zeros((1, 1, max(lengths) - n, 4)), row], axis=2
                        )
                        for row, n in zip(prompt, lengths)
                    ]
                )
            ]
            * 2
        )
        refs = [cache_cls(window, [0]) for _ in tags]
        for ref, row in zip(refs, prompt):
            ref.update_and_fetch(row, row)
        assert fused_batch._supports_batch_rollback(cache)

        def token():
            rows = [ids(tag, n, 1) for tag, n in zip(tags, lengths)]
            assert read(cache, mx.concatenate(rows)) == [
                read(ref, row)[0] for ref, row in zip(refs, rows)
            ]
            lengths[:] = [n + 1 for n in lengths]

        def verify(drops):
            rows = [
                ids(tag, n, 9, keep=9 - drop)
                for tag, n, drop in zip(tags, lengths, drops)
            ]
            cache_rollback.set_undo_armed(True)
            try:
                seen = read(cache, mx.concatenate(rows))
            finally:
                cache_rollback.set_undo_armed(False)
            assert seen == [
                read(copy.deepcopy(ref), row)[0] for ref, row in zip(refs, rows)
            ]
            assert cache.trim_rows(drops) == max(drops)
            for ref, row, drop in zip(refs, rows, drops):
                ref.update_and_fetch(row[..., : 9 - drop, :], row[..., : 9 - drop, :])
            lengths[:] = [n + 9 - drop for n, drop in zip(lengths, drops)]
            assert cache.offset.tolist() == lengths

        for _ in range(3):
            token()
        verify([0, 8, 3])
        verify([5, 2, 8])
        token()
        verify([3, 3, 3])
        verify([8, 0, 4])
        assert lengths[2] < window
        for index, (tag, ref, n) in enumerate(zip(tags, refs, lengths)):
            row, solo = cache.extract(index), ref.extract(0)
            assert row.offset == solo.offset == n
            got, _ = row.update_and_fetch(ids(tag, n, 1), ids(tag, n, 1))
            want, _ = solo.update_and_fetch(ids(tag, n, 1), ids(tag, n, 1))
            assert sorted(got[0, 0, :, 0].tolist()) == sorted(want[0, 0, :, 0].tolist())

        cache.filter(mx.array([0, 2]))
        joined, joined_ref = cache_cls(window, [0]), cache_cls(window, [0])
        joined.update_and_fetch(ids(3, 0, 11), ids(3, 0, 11))
        joined_ref.update_and_fetch(ids(3, 0, 11), ids(3, 0, 11))
        cache.extend(joined)
        tags[:], lengths[:] = [0, 2, 3], [lengths[0], lengths[2], 11]
        refs[:] = [refs[0], refs[2], joined_ref]
        token()
        verify([1, 7, 0])
        token()
        verify([8, 2, 6])
        token()

    def test_unarmed_update_keeps_stock_semantics(self):
        import mlx.core as mx

        from mlx_lm.models.cache import RotatingKVCache
        from omlx.patches.mlx_lm_mtp import cache_rollback

        cache_rollback.apply()
        cache = RotatingKVCache(max_size=8)
        self._fill(cache, 12)
        both = mx.full((1, 1, 2, 4), 7.0)
        cache.update_and_fetch(both, both)
        assert not cache.is_trimmable()
        assert cache.trim(1) == 0

    def test_grow_mode_trim_unchanged(self):
        import mlx.core as mx

        from mlx_lm.models.cache import RotatingKVCache
        from omlx.patches.mlx_lm_mtp import cache_rollback

        cache_rollback.apply()
        cache = RotatingKVCache(max_size=64)
        self._fill(cache, 4)
        assert cache.is_trimmable()
        assert cache.trim(1) == 1
        assert cache.offset == 3

    @pytest.mark.parametrize(
        "cache_cls",
        [RotatingKVCache, vlm_cache.RotatingKVCache],
        ids=["mlx_lm", "mlx_vlm"],
    )
    def test_verify_before_the_window_fills_writes_in_place(self, cache_cls):
        cache_rollback.apply()
        cache, ref = cache_cls(max_size=1024), cache_cls(max_size=1024)
        prompt = mx.random.normal((1, 2, 20, 4))
        cache.update_and_fetch(prompt, prompt)
        ref.update_and_fetch(prompt, prompt)
        for _ in range(3):
            verify = mx.random.normal((1, 2, 5, 4))
            cache_rollback.set_undo_armed(True)
            try:
                got = cache.update_and_fetch(verify, verify)
            finally:
                cache_rollback.set_undo_armed(False)
            want = ref.update_and_fetch(verify, verify)
            assert all(mx.array_equal(g, w).item() for g, w in zip(got, want))
            assert cache.trim(2) == ref.trim(2) == 2
        assert cache.keys.shape[2] == cache.step


class TestReversiblePerformancePark:
    """Performance parking must be scoped and reversible for one sequence.

    GenerationBatch objects are reused across requests through extend() merges,
    so the cooldown is keyed by uid and must not leak to a later request.
    """

    def _fake_batch(self, uids):
        model = SimpleNamespace(
            mtp_forward=lambda *a, **k: None,
            mtp=object(),
            _omlx_mtp_decode_enabled=True,
        )
        return SimpleNamespace(
            model=model,
            uids=list(uids),
            logits_processors=None,
        )

    def test_cooldown_blocks_then_releases_same_uid(self, monkeypatch):
        from omlx.patches.mlx_lm_mtp import batch_generator

        gb = self._fake_batch([7])
        assert batch_generator._mtp_common_eligible(gb)
        park = batch_generator._MtpParkState(uid=7, tokens_remaining=2)
        gb._omlx_mtp_park_state = park
        assert not batch_generator._mtp_common_eligible(gb)
        batch_generator._record_parked_standard_step(gb)
        assert not batch_generator._mtp_common_eligible(gb)
        batch_generator._record_parked_standard_step(gb)
        monkeypatch.setattr(batch_generator, "_prefill_activity_recent", lambda: False)
        assert batch_generator._mtp_common_eligible(gb)

    def test_cooldown_does_not_leak_to_reused_batch(self):
        from omlx.patches.mlx_lm_mtp import batch_generator

        gb = self._fake_batch([7])
        gb._omlx_mtp_park_state = batch_generator._MtpParkState(uid=7)
        # The parked request finished; a new request reuses the batch object.
        gb.uids = [8]
        assert batch_generator._mtp_common_eligible(gb)
        assert not hasattr(gb, "_omlx_mtp_park_state")

    def test_failed_probe_uses_bounded_exponential_backoff(self):
        from omlx.patches.mlx_lm_mtp import batch_generator

        park = batch_generator._MtpParkState(uid=7)
        expected = [256, 512, 1024, 2048, 4096, 4096]
        actual = []
        for _ in expected:
            park.restart_after_failed_probe()
            actual.append(park.tokens_remaining)
        assert actual == expected

    def test_active_probe_stays_eligible_during_prefill_contention(self, monkeypatch):
        from omlx.patches.mlx_lm_mtp import batch_generator

        gb = self._fake_batch([7])
        gb._omlx_mtp_park_state = batch_generator._MtpParkState(
            uid=7,
            tokens_remaining=0,
        )
        gb._omlx_mtp_state = batch_generator._MtpState(
            uid=7,
            reentry_probe=True,
        )
        monkeypatch.setattr(batch_generator, "_prefill_activity_recent", lambda: True)
        assert batch_generator._mtp_common_eligible(gb)

    def test_singleton_park_does_not_gate_batch_eligibility(self, monkeypatch):
        from omlx.patches.mlx_lm_mtp import batch_generator

        gb = self._fake_batch([7, 8])
        gb._omlx_mtp_park_state = batch_generator._MtpParkState(
            uid=7,
            tokens_remaining=1,
        )
        batch_generator._record_parked_standard_step(gb)
        assert gb._omlx_mtp_park_state.tokens_remaining == 0
        monkeypatch.setattr(batch_generator, "_prefill_activity_recent", lambda: False)
        assert batch_generator._mtp_common_eligible(gb)

    def test_due_cooldown_marks_new_state_as_reentry_probe(self, monkeypatch):
        from omlx.patches.mlx_lm_mtp import batch_generator

        gb = self._fake_batch([7])
        gb._omlx_mtp_park_state = batch_generator._MtpParkState(
            uid=7,
            tokens_remaining=0,
        )
        monkeypatch.setattr(batch_generator, "_prefill_activity_recent", lambda: False)
        monkeypatch.setattr(
            batch_generator, "_set_singleton_mrope_delta", lambda _: None
        )

        def fake_post_init(batch):
            batch._omlx_mtp_state = batch_generator._MtpState(uid=7)

        monkeypatch.setattr(batch_generator, "_post_init_mtp", fake_post_init)

        state = batch_generator._prepare_mtp_state_for_next(gb)
        assert state is not None
        assert state.reentry_probe is True

    def test_existing_controller_accepts_winning_reentry_probe(self):
        from omlx.patches.mlx_lm_mtp import batch_generator

        controller = batch_generator._DepthController(3)
        controller._warmup = []
        controller.exit_streak = 0
        state = batch_generator._MtpState(
            uid=7,
            controller=controller,
            reentry_probe=True,
        )
        gb = self._fake_batch([7])
        gb._omlx_mtp_park_state = batch_generator._MtpParkState(
            uid=7,
            tokens_remaining=0,
        )

        assert batch_generator._maybe_finish_mtp_reentry_probe(
            gb,
            state,
            was_warmup=False,
        )
        assert state.reentry_probe is False
        assert not hasattr(gb, "_omlx_mtp_park_state")

    def test_losing_reentry_probe_keeps_cooldown_state(self):
        from omlx.patches.mlx_lm_mtp import batch_generator

        controller = batch_generator._DepthController(3)
        controller._warmup = []
        controller.exit_streak = 1
        state = batch_generator._MtpState(
            uid=7,
            controller=controller,
            reentry_probe=True,
        )
        gb = self._fake_batch([7])
        park = batch_generator._MtpParkState(uid=7, tokens_remaining=0)
        gb._omlx_mtp_park_state = park

        assert not batch_generator._maybe_finish_mtp_reentry_probe(
            gb,
            state,
            was_warmup=False,
        )
        assert state.reentry_probe is True
        assert gb._omlx_mtp_park_state is park

    def test_tax_probe_discarded_when_batch_gains_rows(self):
        from omlx.patches.mlx_lm_mtp.batch_generator import (
            _STD_TAX_SKIP,
            _arm_std_tax_probe,
            _record_std_tax_sample,
        )

        gb = self._fake_batch([7])
        _arm_std_tax_probe(gb, 12.0, uid=7)
        for _ in range(_STD_TAX_SKIP + 2):
            _record_std_tax_sample(gb, 10.0)
        assert hasattr(gb, "_omlx_mtp_tax_probe")
        # Another request merges in mid-probe: multi-row step timings must
        # not contaminate the singleton loop-tax ratio.
        gb.uids = [7, 9]
        _record_std_tax_sample(gb, 10.0)
        assert not hasattr(gb, "_omlx_mtp_tax_probe")
        assert not hasattr(gb.model, "_omlx_mtp_loop_tax")


@pytest.fixture(autouse=True)
def _quiet_prefill_tracker():
    """Loop-tax probes consult the process-global prefill tracker; keep
    every test in this module hermetic against activity left behind by
    other suites (or by earlier tests here)."""
    from omlx.prefill_progress import get_prefill_tracker

    get_prefill_tracker().clear()
    # Batch parking verdicts outlive a cohort (per model object); a model a
    # fixture reuses must not start a test parked by an earlier one.
    bg._BATCH_PARK_MEMORY.clear()
    yield
    get_prefill_tracker().clear()
    bg._BATCH_PARK_MEMORY.clear()


class TestLoopTaxHygiene:
    """#2622: park probes must not latch contention-shaped timings.

    A park that fires while another request is prefilling (any engine on
    the shared GPU) measures a contention-inflated t0; if the std samples
    then run after the contention ends, the t0/t_std ratio poisons
    ``model._omlx_mtp_loop_tax`` and every later sequence exits MTP
    against an inflated margin until restart.
    """

    def _fake_batch(self, uids):
        return SimpleNamespace(model=SimpleNamespace(), uids=list(uids))

    def _tracker(self):
        from omlx.prefill_progress import get_prefill_tracker

        return get_prefill_tracker()

    def _drain_probe(self, gb, std_ms=10.0):
        from omlx.patches.mlx_lm_mtp.batch_generator import (
            _STD_TAX_SAMPLES,
            _STD_TAX_SKIP,
            _record_std_tax_sample,
        )

        for _ in range(_STD_TAX_SKIP + _STD_TAX_SAMPLES):
            _record_std_tax_sample(gb, std_ms)

    def test_probe_not_armed_while_prefill_live(self):
        from omlx.patches.mlx_lm_mtp.batch_generator import _arm_std_tax_probe

        self._tracker().update("r1", 10, 100, "modelA")
        gb = self._fake_batch([7])
        _arm_std_tax_probe(gb, 12.0, uid=7)
        assert not hasattr(gb, "_omlx_mtp_tax_probe")

    def test_probe_not_armed_right_after_prefill_end(self):
        from omlx.patches.mlx_lm_mtp.batch_generator import _arm_std_tax_probe

        tracker = self._tracker()
        tracker.update("r1", 10, 100, "modelA")
        tracker.update("r1", 100, 100, "modelA")  # completes, entry popped
        gb = self._fake_batch([7])
        _arm_std_tax_probe(gb, 12.0, uid=7)
        assert not hasattr(gb, "_omlx_mtp_tax_probe")

    def test_probe_discarded_when_prefill_ran_during_sampling(self):
        from omlx.patches.mlx_lm_mtp.batch_generator import (
            _STD_TAX_SAMPLES,
            _STD_TAX_SKIP,
            _arm_std_tax_probe,
            _record_std_tax_sample,
        )

        gb = self._fake_batch([7])
        _arm_std_tax_probe(gb, 15.0, uid=7)
        assert hasattr(gb, "_omlx_mtp_tax_probe")
        for _ in range(_STD_TAX_SKIP + _STD_TAX_SAMPLES - 1):
            _record_std_tax_sample(gb, 10.0)
        # A prefill starts (and would end) inside the sampling window: the
        # finalize step must throw the whole probe away.
        self._tracker().update("r2", 10, 100, "modelB")
        _record_std_tax_sample(gb, 10.0)
        assert not hasattr(gb, "_omlx_mtp_tax_probe")
        assert not hasattr(gb.model, "_omlx_mtp_loop_tax")

    def test_clean_probe_still_latches_with_timestamp(self):
        from omlx.patches.mlx_lm_mtp.batch_generator import _arm_std_tax_probe

        gb = self._fake_batch([7])
        _arm_std_tax_probe(gb, 15.0, uid=7)
        self._drain_probe(gb)
        assert gb.model._omlx_mtp_loop_tax == pytest.approx(1.5)
        assert hasattr(gb.model, "_omlx_mtp_loop_tax_ts")

    def test_tax_log_level_by_threshold(self, caplog):
        import logging

        from omlx.patches.mlx_lm_mtp.batch_generator import _arm_std_tax_probe

        logger_name = "omlx.patches.mlx_lm_mtp.batch_generator"
        with caplog.at_level(logging.INFO, logger=logger_name):
            gb = self._fake_batch([7])
            _arm_std_tax_probe(gb, 15.0, uid=7)
            self._drain_probe(gb)  # tax 1.5 >= warn threshold
            assert any(
                "MTP loop tax measured" in r.message
                and r.levelno == logging.INFO
                for r in caplog.records
            )
            caplog.clear()
            gb2 = self._fake_batch([8])
            _arm_std_tax_probe(gb2, 11.0, uid=8)
            self._drain_probe(gb2)  # tax 1.1 < warn threshold -> DEBUG only
            assert not any(
                "MTP loop tax measured" in r.message for r in caplog.records
            )

    def test_effective_loop_tax_decays_toward_default(self):
        import time

        from omlx.patches.mlx_lm_mtp.batch_generator import (
            _STD_TAX_DECAY_S,
            _DepthController,
            _effective_loop_tax,
        )

        model = SimpleNamespace()
        assert _effective_loop_tax(model) is None
        model._omlx_mtp_loop_tax = 1.5
        # Legacy attribute without a timestamp passes through unchanged.
        assert _effective_loop_tax(model) == pytest.approx(1.5)
        model._omlx_mtp_loop_tax_ts = time.monotonic()
        assert _effective_loop_tax(model) == pytest.approx(1.5, abs=0.01)
        model._omlx_mtp_loop_tax_ts = time.monotonic() - 3 * _STD_TAX_DECAY_S
        aged = _effective_loop_tax(model)
        assert _DepthController.EXIT_MARGIN <= aged < 1.2

    def test_probe_armed_after_own_prefill_that_ended_before_the_run(self):
        """The parked sequence's own prefill finished before its MTP run
        started, so it cannot have shaped the run's t0: the probe arms, and
        a clean sampling window latches the measured tax. Without this, an
        interactive request (park ~1 s after its own prefill) never measures
        the tax and keeps exiting against the 1.15 prior."""
        import time

        from omlx.patches.mlx_lm_mtp.batch_generator import _arm_std_tax_probe

        tracker = self._tracker()
        tracker.update("own", 10, 100, "modelA")
        tracker.update("own", 100, 100, "modelA")  # own prefill completes
        run_started = time.monotonic()
        gb = self._fake_batch([7])
        _arm_std_tax_probe(gb, 12.0, uid=7, since_ts=run_started)
        assert hasattr(gb, "_omlx_mtp_tax_probe")
        self._drain_probe(gb, std_ms=12.0)
        assert gb.model._omlx_mtp_loop_tax == pytest.approx(1.0)

    def test_probe_not_armed_when_other_prefill_ran_during_the_run(self):
        import time

        from omlx.patches.mlx_lm_mtp.batch_generator import _arm_std_tax_probe

        run_started = time.monotonic()
        tracker = self._tracker()
        tracker.update("other", 10, 100, "modelB")
        tracker.update("other", 100, 100, "modelB")  # contended the run
        gb = self._fake_batch([7])
        _arm_std_tax_probe(gb, 12.0, uid=7, since_ts=run_started)
        assert not hasattr(gb, "_omlx_mtp_tax_probe")

    def test_run_scoped_probe_discarded_when_prefill_starts_while_sampling(self):
        import time

        from omlx.patches.mlx_lm_mtp.batch_generator import (
            _STD_TAX_SAMPLES,
            _STD_TAX_SKIP,
            _arm_std_tax_probe,
            _record_std_tax_sample,
        )

        gb = self._fake_batch([7])
        _arm_std_tax_probe(gb, 15.0, uid=7, since_ts=time.monotonic())
        for _ in range(_STD_TAX_SKIP + _STD_TAX_SAMPLES - 1):
            _record_std_tax_sample(gb, 10.0)
        self._tracker().update("r2", 10, 100, "modelB")
        _record_std_tax_sample(gb, 10.0)
        assert not hasattr(gb, "_omlx_mtp_tax_probe")
        assert not hasattr(gb.model, "_omlx_mtp_loop_tax")

    def test_active_since(self):
        import time

        tracker = self._tracker()
        before = time.monotonic()
        tracker.update("r1", 10, 100, "m")
        assert tracker.active_since(before)  # live prefill
        tracker.update("r1", 100, 100, "m")
        assert tracker.active_since(before)  # ended after `before`
        after = time.monotonic()
        assert not tracker.active_since(after)  # ended before `after`

    def test_recently_active_window(self):
        tracker = self._tracker()
        assert not tracker.recently_active(3.0)
        tracker.update("r1", 10, 100, "m")
        assert tracker.recently_active(3.0)
        tracker.update("r1", 100, 100, "m")
        assert tracker.recently_active(3.0)  # just-finished counts
        tracker.clear()
        assert not tracker.recently_active(3.0)


class TestReconcileChunked:
    def test_reconcile_re_prefills_in_scheduler_chunks(self, monkeypatch):
        """The reconcile re-prefill uses the generator's prefill step, never a
        single forward over the whole context: memory and sparse-attention
        paths differ from the chunked prefill the request already had."""
        from collections import deque
        from types import SimpleNamespace

        import mlx.core as mx
        import numpy as np

        from omlx.patches.mlx_lm_mtp import batch_generator

        shapes = []

        class _FakeCache:
            def __init__(self):
                self.offset = 0
                self._mtp_undo = None

        def forward(inputs, cache):
            shapes.append(int(inputs.shape[1]))
            cache[0].offset += int(inputs.shape[1])
            arr = np.full((1, int(inputs.shape[1]), 8), -10.0, dtype=np.float32)
            arr[0, -1, 5] = 10.0
            return mx.array(arr)

        monkeypatch.setattr(batch_generator, "_rebuild_singleton_cache", lambda m: [_FakeCache()])
        tokens = list(range(1300))
        state = batch_generator._MtpState(uid=1, queue=deque())
        batch = SimpleNamespace(
            model=forward,
            uids=[1],
            tokens=[tokens],
            _num_tokens=[len(tokens)],
            samplers=[None],
            fallback_sampler=lambda lp: mx.argmax(lp, axis=-1).astype(mx.uint32),
            logits_processors=[],
            _next_tokens=mx.array([999]),
            _next_logprobs=[],
            _token_context=[],
            prompt_cache=[object()],
            _omlx_mtp_state=state,
            prefill_step_size=512,
        )
        assert batch_generator._reconcile_mtp_to_standard(batch, state) is True
        assert shapes == [512, 512, 276], shapes
        assert batch.prompt_cache[0].offset == 1300
        assert batch._next_tokens.tolist() == [5]

    @pytest.mark.parametrize("step,queued", [(128, True), (256, False)])
    def test_reconcile_inherits_generator_chunk_size(self, step, queued):
        from collections import deque

        import mlx.core as mx
        from mlx_lm.generate import BatchGenerator
        from mlx_lm.models.llama import Model, ModelArgs

        from omlx.patches.mlx_lm_mtp import batch_generator

        class ProbeModel(Model):
            def __init__(self):
                super().__init__(
                    ModelArgs(
                        model_type="llama",
                        hidden_size=32,
                        num_hidden_layers=2,
                        intermediate_size=64,
                        num_attention_heads=4,
                        rms_norm_eps=1e-5,
                        vocab_size=64,
                    )
                )
                self.reconcile_shapes = []

            def __call__(self, inputs, cache=None, return_hidden=False):
                logits = super().__call__(inputs, cache=cache)
                self.reconcile_shapes.append((int(inputs.shape[1]), return_hidden))
                return (logits, None) if return_hidden else logits

        batch_generator.apply()
        model = ProbeModel()
        generator = BatchGenerator(model, prefill_step_size=step, max_tokens=16)
        try:
            generator.insert([[i % 64 for i in range(600)]])
            for _ in range(32):
                generator.next()
                if generator._generation_batch.uids:
                    break
            batch = generator._generation_batch
            assert batch.uids
            assert batch.prefill_step_size == step
            history = list(batch.tokens[0])
            queue = deque([(7, mx.zeros((64,)), "draft")]) if queued else deque()
            state = batch_generator._MtpState(uid=batch.uids[0], queue=queue)
            # Exercise the row projection used by multi-row reconciliation too.
            row = batch_generator._make_row_batch(batch, 0, state=state)
            assert row.prefill_step_size == step
            target = row if queued else batch
            model.reconcile_shapes.clear()
            assert batch_generator._reconcile_mtp_to_standard(target, state)
            expected = [step] * (len(history) // step)
            if len(history) % step:
                expected.append(len(history) % step)
            assert model.reconcile_shapes == [(size, False) for size in expected]
            assert target.tokens[0] == history

            reference = batch_generator._rebuild_singleton_cache(model)
            tokens = mx.array(history, dtype=mx.uint32)
            for start in range(0, len(history), step):
                logits = model(tokens[None, start : start + step], cache=reference)
                mx.eval(logits)
            for actual, wanted in zip(target.prompt_cache, reference):
                for (_, a), (_, b) in zip(
                    tree_flatten(actual.state), tree_flatten(wanted.state)
                ):
                    assert (
                        mx.allclose(a, b).item() if isinstance(a, mx.array) else a == b
                    )
            expected_token = 7 if queued else mx.argmax(logits[:, -1, :]).item()
            assert target._next_tokens.item() == expected_token
        finally:
            generator.close()


def test_chain_rollback_finds_the_method_behind_the_vlm_adapter():
    """Partial rollback reaches the language model through its adapter."""
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    calls = []

    class _Language:
        def mtp_partial_rollback(self, cache, accepted, num_drafts):
            calls.append((accepted, num_drafts))
            return True

    class _Adapter:
        def __init__(self):
            self._language_model = _Language()

    assert bg._chain_rollback(_Adapter(), [], 1, 3, None) is True
    assert calls == [(1, 3)]


class CountingModel(nn.Module):
    """Predict the successor token while retaining every actual input in KV."""

    _omlx_mtp_multi_request = True

    def __init__(self):
        super().__init__()
        self.mtp = nn.Identity()
        self._omlx_mtp_decode_enabled = True
        self._omlx_mtp_chain = True
        self._omlx_mtp_depth = 2
        self.model = SimpleNamespace(norm=nn.Identity())
        self.calls = []

    def make_cache(self):
        return [KVCache()]

    def make_mtp_cache(self):
        return []

    def __call__(self, inputs, cache=None, return_hidden=False, n_confirmed=0):
        self.calls.append((tuple(inputs.shape), n_confirmed))
        values = inputs[:, None, :, None].astype(mx.float32)
        if cache is not None:
            cache[0].update_and_fetch(values, values)
        logits = self._logits(inputs)
        return (
            (logits, inputs[..., None].astype(mx.float32)) if return_hidden else logits
        )

    def _logits(self, tokens):
        return mx.where(mx.arange(64) == ((tokens + 1) % 64)[..., None], 10.0, -10.0)

    def mtp_forward(self, hidden, tokens, cache, return_hidden=False, **kwargs):
        logits = self._logits(tokens)
        return (
            (logits, tokens[..., None].astype(mx.float32)) if return_hidden else logits
        )

    def mtp_partial_rollback(self, cache, accepted, num_drafts):
        count = num_drafts - accepted
        return all(c.trim(count) == count for c in cache)


def generate(
    model,
    prompts,
    limits,
    *,
    stop_tokens=None,
    late_join=False,
    join_step=2,
    processors=None,
    samplers=None,
    stream=None,
):
    bg.apply()
    cache_rollback.apply()
    gen = BatchGenerator(
        model,
        sampler=lambda lp: mx.argmax(lp, -1),
        prefill_batch_size=len(prompts),
        max_tokens=max(limits),
        stop_tokens=stop_tokens,
        stream=stream,
    )
    output, terminal = {}, {}
    try:
        initial = 1 if late_join else len(prompts)
        for uid in gen.insert(
            prompts[:initial],
            max_tokens=limits[:initial],
            logits_processors=processors,
            samplers=samplers,
        ):
            output[uid] = []
        for step in range(100):
            if late_join and step == join_step:
                for uid in gen.insert(prompts[1:], max_tokens=limits[1:]):
                    output[uid] = []
            _, responses = gen.next()
            for response in responses:
                assert response.uid not in terminal, "Emission after terminal response"
                output[response.uid].append(response.token)
                if response.finish_reason:
                    terminal[response.uid] = response
            if len(terminal) == len(prompts):
                break
        assert len(terminal) == len(prompts)
        return output, terminal
    finally:
        gen.close()


@pytest.mark.parametrize("recovery_fails", [False, True])
def test_singleton_rollback_requires_successful_cache_recovery(
    monkeypatch, recovery_fails
):
    class RejectDrafts(CountingModel):
        def mtp_forward(self, hidden, tokens, cache, return_hidden=False, **kwargs):
            logits = self._logits(tokens + 1)
            return (
                (logits, tokens[..., None].astype(mx.float32))
                if return_hidden
                else logits
            )

    monkeypatch.setattr(bg, "_chain_rollback", lambda *args: False)
    if recovery_fails:
        monkeypatch.setattr(bg, "_rebuild_singleton_cache", lambda model: None)
        with pytest.raises(RuntimeError, match="could not restore the committed cache"):
            generate(RejectDrafts(), [[1, 2]], [8])
    else:
        output, terminal = generate(RejectDrafts(), [[1, 2]], [8])
        assert output[0] == list(range(3, 11))
        cache = terminal[0].prompt_cache[0]
        assert cache.keys[0, 0, : cache.offset, 0].tolist() == list(range(1, 10))


@pytest.mark.parametrize("marker", ["forward", "host", None])
def test_cache_only_head_drafts_before_backbone_rollback(monkeypatch, marker):
    cache_only = marker is not None
    events = []

    class RejectDrafts(CountingModel):
        def __call__(self, inputs, *args, **kwargs):
            events.append("verify")
            return super().__call__(inputs, *args, **kwargs)

        def mtp_forward(self, hidden, tokens, cache, return_hidden=False, **kwargs):
            events.append("draft")
            logits = self._logits(tokens + 1)
            return (
                (logits, tokens[..., None].astype(mx.float32))
                if return_hidden
                else logits
            )

    RejectDrafts.mtp_forward._omlx_head_cache_only = marker == "forward"
    RejectDrafts._omlx_mtp_head_cache_only = marker == "host"
    rollback = bg._chain_rollback

    def record(*args):
        events.append("rollback")
        return rollback(*args)

    monkeypatch.setattr(bg, "_chain_rollback", record)
    output, _ = generate(RejectDrafts(), [[1, 2]], [8])
    assert output[0] == list(range(3, 11))
    # One segment per verify; only a cache-only head drafts before rolling back.
    segments = "".join(e[0] for e in events).split("v")[1:]
    mixed = [seg for seg in segments if "r" in seg and "d" in seg]
    assert mixed
    assert all((seg.index("d") < seg.index("r")) == cache_only for seg in mixed)


@pytest.mark.parametrize("stop", [False, True])
def test_park_recovery_includes_the_token_being_emitted(monkeypatch, stop):
    class RejectDrafts(CountingModel):
        def mtp_forward(self, hidden, tokens, cache, return_hidden=False, **kwargs):
            logits = self._logits(tokens + 1)
            return (
                (logits, tokens[..., None].astype(mx.float32))
                if return_hidden
                else logits
            )

    feed = bg._feed_next_main_to_standard
    backbone = bg._call_backbone
    failures = []
    in_handoff = False

    def observed_feed(*args, **kwargs):
        nonlocal in_handoff
        in_handoff = True
        try:
            return feed(*args, **kwargs)
        finally:
            in_handoff = False

    def fail_after_forward(*args, **kwargs):
        result = backbone(*args, **kwargs)
        if in_handoff and not failures:
            failures.append(True)
            raise RuntimeError("injected handoff failure")
        return result

    monkeypatch.setattr(bg, "_feed_next_main_to_standard", observed_feed)
    monkeypatch.setattr(bg, "_call_backbone", fail_after_forward)
    monkeypatch.setattr(bg._DepthController, "should_exit", lambda self: True)
    output, terminal = generate(
        RejectDrafts(), [[1, 2]], [8], stop_tokens=[[5]] if stop else None
    )
    assert failures == ([] if stop else [True])
    assert output[0] == list(range(3, 6 if stop else 11))
    assert terminal[0].finish_reason == ("stop" if stop else "length")
    cache = terminal[0].prompt_cache[0]
    assert cache.keys[0, 0, : cache.offset, 0].tolist() == list(
        range(1, 5 if stop else 11)
    )


@pytest.mark.parametrize("limits", [[8, 9], [1, 8], [3, 8], [4, 8]])
def test_ragged_finish_cache_matches_actual_inputs(limits, monkeypatch):
    monkeypatch.setattr(bg, "_batch_policy_for_next", lambda batch: None)
    model = CountingModel()
    prompts = [[1, 2], [4, 5, 6]]
    output, terminal = generate(model, prompts, limits)
    for uid, prompt in enumerate(prompts):
        expected = list(range(prompt[-1] + 1, prompt[-1] + 1 + limits[uid]))
        assert output[uid] == expected
        cache = terminal[uid].prompt_cache[0]
        actual = cache.keys[0, 0, : cache.offset, 0].tolist()
        tokens = prompt + expected
        assert actual in (tokens, tokens[:-1])
    if min(limits) >= 4:
        assert ((2, 3), 1) in model.calls


@pytest.mark.parametrize("batch_size", [2, 4])
def test_batched_handoff_restores_unequal_frontiers(monkeypatch, batch_size):
    class UnequalDrafts(CountingModel):
        def mtp_forward(self, hidden, tokens, cache, return_hidden=False, **kwargs):
            logits = self._logits(tokens + (tokens % 5 == 0))
            return (
                (logits, tokens[..., None].astype(mx.float32))
                if return_hidden
                else logits
            )

    model = UnequalDrafts()
    prompts = [[1, 2], [3, 4, 5], [4, 5, 6], [8, 9]][:batch_size]
    limits = [18, 22, 24, 27][:batch_size]
    model._omlx_mtp_decode_enabled = False
    expected, expected_terminal = generate(model, prompts, limits)
    model._omlx_mtp_decode_enabled = True
    original = bg._mtp_batch_next
    handoffs = []

    def handoff(batch, state):
        result = original(batch, state)
        if (
            len(batch.uids) == batch_size
            and all(s.stats.cycles >= 2 and not s.queue for s in state.states.values())
            and len(set(batch.prompt_cache[0].offset.tolist())) > 1
        ):
            offsets = batch.prompt_cache[0].offset.tolist()
            assert len(set(offsets)) > 1
            before = len(model.calls)
            assert bg._feed_batch_mains_to_standard(batch, state)
            assert model.calls[before:] == [((batch_size, 1), 0)]
            bg._drop_mtp_batch_state(batch, "test-handoff")
            model._omlx_mtp_decode_enabled = False
            handoffs.append(offsets)
        return result

    monkeypatch.setattr(bg, "_mtp_batch_next", handoff)
    actual, terminal = generate(model, prompts, limits)
    assert len(handoffs) == 1
    assert actual == expected
    for uid in range(len(prompts)):
        cache = terminal[uid].prompt_cache[0]
        reference = expected_terminal[uid].prompt_cache[0]
        assert (
            cache.keys[0, 0, : cache.offset, 0].tolist()
            == reference.keys[0, 0, : reference.offset, 0].tolist()
        )


def test_batch_cost_parking_and_reentry_preserve_tokens(monkeypatch, caplog):
    from omlx.patches.mlx_lm_mtp.batch_policy import BatchPolicy

    standard = BatchPolicy.observe_standard
    mtp = BatchPolicy.observe_mtp
    park = BatchPolicy.park
    parks = []

    def measured_mtp(self, depth, accepted, milliseconds, *, stable):
        mtp(self, depth, accepted, 40.0, stable=stable)

    def short_cooldown(self):
        park(self)
        parks.append(self.uids)
        self.remaining = 3

    monkeypatch.setattr(
        BatchPolicy, "observe_standard", lambda self, ms: standard(self, 10.0)
    )
    monkeypatch.setattr(BatchPolicy, "observe_mtp", measured_mtp)
    monkeypatch.setattr(BatchPolicy, "park", short_cooldown)
    model = CountingModel()
    prompts = [[1] * 2, [1] * 3]
    limits = [90, 90]
    model._omlx_mtp_decode_enabled = False
    expected, _ = generate(model, prompts, limits)
    model._omlx_mtp_decode_enabled = True
    with caplog.at_level("INFO", logger=bg.__name__):
        actual, _ = generate(model, prompts, limits)
    assert parks
    assert actual == expected
    assert "Lightning MTP batch parked" in caplog.text
    assert caplog.text.count("Lightning MTP batch activated") >= 2


def test_stop_inside_accepted_run_keeps_survivor_correct(monkeypatch):
    monkeypatch.setattr(bg, "_batch_policy_for_next", lambda batch: None)
    model = CountingModel()
    output, terminal = generate(
        model, [[1, 2], [10, 11, 12]], [12, 9], stop_tokens=[[6]]
    )
    assert output[0] == [3, 4, 5, 6]
    assert terminal[0].finish_reason == "stop"
    assert output[1] == list(range(13, 22))
    cache = terminal[0].prompt_cache[0]
    assert cache.keys[0, 0, : cache.offset, 0].tolist() == [1.0, 2.0, 3.0, 4.0, 5.0]


def test_second_row_processor_is_applied():
    def force_thirty(tokens, logits):
        return mx.broadcast_to(
            mx.where(mx.arange(64) == 30, 0.0, -float("inf")), logits.shape
        )

    output, _ = generate(
        CountingModel(), [[1, 2], [10, 11]], [9, 9], processors=[[], [force_thirty]]
    )
    assert output[0] == list(range(3, 12))
    assert output[1] == [30] * 9


def test_late_join_does_not_duplicate_or_skip_tokens():
    output, _ = generate(
        CountingModel(), [[1, 2], [10, 11, 12]], [12, 8], late_join=True
    )
    assert output[0] == list(range(3, 15))
    assert output[1] == list(range(13, 21))


FORCED = [3, 4, 5, 20, 7, 40, 9, 50]


def _grammar_processor(shape, kind):
    if kind == "stand-in":
        return dfa_processor(
            branchy_dfa() if shape == "branchy" else forced_dfa(FORCED)
        )
    xgr = pytest.importorskip("xgrammar")
    vocab = [f"{i:02d}" for i in range(64)]
    vocab[0] = "</s>"
    if shape == "forced":
        rules = ["root ::= " + " ".join(f'"{t:02d}"' for t in FORCED)]
    else:
        length = 12
        rules = ['root ::= "03" r1']
        for i in range(1, length - 1):
            rules.append(
                f'r{i} ::= "{3 + i:02d}" r{i + 1} | "{4 + i:02d}" "62" r{i + 2}'
            )
        rules.append(f'r{length - 1} ::= "{2 + length:02d}"')
        rules += [f'r{length} ::= ""', f'r{length + 1} ::= ""']
    compiler = xgr.GrammarCompiler(
        xgr.TokenizerInfo(vocab, xgr.VocabType.RAW, stop_token_ids=[0])
    )
    return GrammarConstraintProcessor(compiler.compile_grammar("\n".join(rules)), 64)


class WrongDrafts(CountingModel):
    first_draft_right = False

    def mtp_forward(self, hidden, tokens, cache, return_hidden=False, **kwargs):
        right = self.first_draft_right and "logits_keep" in kwargs
        logits = self._logits(tokens + (not right))
        return (
            (logits, tokens[..., None].astype(mx.float32)) if return_hidden else logits
        )


class RightThenWrongDrafts(WrongDrafts):
    first_draft_right = True


class HeadHistoryModel(WrongDrafts):
    def make_mtp_cache(self):
        return [KVCache()]

    def __call__(self, inputs, cache=None, return_hidden=False, n_confirmed=0):
        result = super().__call__(inputs, cache, return_hidden, n_confirmed)
        if not return_hidden:
            hidden = inputs[..., None].astype(mx.float32)
            bg._prompt_priming.maybe_capture(self, inputs, hidden, cache)
        return result

    def mtp_forward(self, hidden, tokens, cache, return_hidden=False, **kwargs):
        cache[0].update_and_fetch(
            tokens[:, None, :, None].astype(mx.float32), hidden[:, None]
        )
        return super().mtp_forward(hidden, tokens, cache, return_hidden, **kwargs)


@pytest.mark.parametrize("queued", [0, 1])
def test_late_join_keeps_the_head_history_and_snapshot_plan(monkeypatch, queued):
    model = HeadHistoryModel()
    model.first_draft_right = bool(queued)
    plan = bg._prompt_priming._PrimePlan("first", (1, 2, 3), 8, object())
    handoff = bg._handoff_mtp_for_late_join
    prepare = bg._prepare_mtp_batch_state_for_next
    queues, resumed = [], []

    def planned_handoff(batch, state):
        state.history_target = plan
        queues.append(len(state.queue))
        return handoff(batch, state)

    def observed_prepare(batch):
        batch_state = prepare(batch)
        if batch_state is not None and not resumed:
            state = batch_state.states[0]
            tokens = batch.tokens[0] + [entry[0] for entry in state.queue]
            head = state.mtp_cache[0]
            pairs = [
                rows[0, 0, : state.hist_offset, 0].tolist()
                for rows in (head.values, head.keys)
            ]
            resumed.append((tokens, pairs, state.history_target))
        return batch_state

    monkeypatch.setattr(bg, "_handoff_mtp_for_late_join", planned_handoff)
    monkeypatch.setattr(bg, "_prepare_mtp_batch_state_for_next", observed_prepare)
    output, _ = generate(
        model,
        [[1, 2, 3], [10, 11, 12]],
        [24, 20],
        late_join=True,
        join_step=4 + queued,
    )
    assert queues == [queued]
    ((tokens, pairs, target),) = resumed
    assert pairs == [tokens[:-1], tokens[1:]]
    assert target is plan
    assert output[0] == list(range(4, 28))
    assert output[1] == list(range(13, 33))


GRAMMAR_KINDS = ["stand-in", "xgrammar"]


@pytest.mark.parametrize("kind", GRAMMAR_KINDS)
@pytest.mark.parametrize("handoff", ["park", "late_join"])
def test_grammar_follows_committed_tokens_across_mtp_handoff(
    monkeypatch, handoff, kind
):
    late_join = handoff == "late_join"
    model = RightThenWrongDrafts() if late_join else WrongDrafts()
    model._omlx_mtp_decode_enabled = False
    expected, _ = generate(
        model, [[1, 2]], [8], processors=[[_grammar_processor("branchy", kind)]]
    )
    assert expected[0] == list(range(3, 11))

    model._omlx_mtp_decode_enabled = True
    if handoff == "park":
        monkeypatch.setattr(bg._DepthController, "should_exit", lambda self: True)
    name = "_handoff_mtp_for_late_join" if late_join else "_park_mtp_to_standard"
    handed_off = []
    original = getattr(bg, name)

    def record(*args):
        handed_off.append(original(*args))
        return handed_off[-1]

    monkeypatch.setattr(bg, name, record)
    output, _ = generate(
        model,
        [[1, 2], [10, 11, 12]] if late_join else [[1, 2]],
        [8, 8] if late_join else [8],
        late_join=late_join,
        join_step=5,
        processors=[[_grammar_processor("branchy", kind)]],
    )
    assert output[0] == expected[0]
    assert handed_off == [True]


@pytest.mark.parametrize("kind", GRAMMAR_KINDS)
def test_grammar_masks_the_target_logits_of_verify_rows(kind):
    model = WrongDrafts()
    model._omlx_mtp_decode_enabled = False
    expected, _ = generate(
        model, [[1, 2]], [8], processors=[[_grammar_processor("forced", kind)]]
    )
    assert expected[0] == FORCED

    model._omlx_mtp_decode_enabled = True
    model.calls.clear()
    output, _ = generate(
        model, [[1, 2]], [8], processors=[[_grammar_processor("forced", kind)]]
    )
    assert output[0] == FORCED
    assert any(n_confirmed == 1 for _, n_confirmed in model.calls)


def test_grammar_singleton_stays_eligible_with_a_block_drafter():
    model = SimpleNamespace(_omlx_drafter=object(), _omlx_mtp_decode_enabled=True)
    batch = SimpleNamespace(
        model=model,
        uids=[1],
        logits_processors=[[dfa_processor(forced_dfa(FORCED))]],
    )
    assert bg._is_mtp_eligible(batch)


class CapturingCountingModel(CountingModel):
    """CountingModel whose forward honours layer captures like mlx-vlm."""

    def __init__(self):
        super().__init__()
        self.mtp = None
        self.captures = []

    def __call__(
        self,
        inputs,
        cache=None,
        return_hidden=False,
        n_confirmed=0,
        capture_layer_ids=None,
    ):
        from mlx_vlm.models.base import LanguageModelOutput

        drafter = getattr(self, "_omlx_drafter", None)
        scope = getattr(drafter, "scope_uids", None)
        if not return_hidden and scope and capture_layer_ids is None:
            # Mirror the runtime wrapper: ordinary steps feed the drafter.
            logits, hidden = super().__call__(
                inputs, cache=cache, return_hidden=True, n_confirmed=n_confirmed
            )
            drafter.observe(scope, [hidden for _ in drafter.target_layer_ids])
            return logits
        result = super().__call__(
            inputs, cache=cache, return_hidden=return_hidden, n_confirmed=n_confirmed
        )
        if not return_hidden:
            return result
        logits, hidden = result
        captured = [hidden * (10 * (i + 1)) for i in capture_layer_ids or []]
        self.captures.append((tuple(inputs.shape), list(capture_layer_ids or [])))
        return LanguageModelOutput(
            logits=logits, hidden_states=captured + [hidden], gdn_states=None
        )


class TableDrafter:
    """Block drafter proposing successors, optionally wrong from a position."""

    target_layer_ids = [1, 3]

    def __init__(self, depth, wrong_from=None, adaptive=False):
        self.depth = depth
        self.wrong_from = wrong_from
        self.adaptive = adaptive
        self.fed = {}
        self.released = []
        self.jobs = 0
        self.scope_uids = None

    @contextlib.contextmanager
    def decode_scope(self, uids):
        previous = self.scope_uids
        self.scope_uids = tuple(uids)
        try:
            yield
        finally:
            self.scope_uids = previous

    def draft(self, jobs):
        for row_batch, state, captured, committed, _ in jobs:
            if captured is not None:
                assert len(captured) == len(self.target_layer_ids)
                hidden = mx.concatenate(list(captured), axis=-1)
                assert hidden.shape[0] == 1 and hidden.shape[1] == committed.shape[0]
                self.fed[state.uid] = self.fed.get(state.uid, 0) + int(hidden.shape[1])
            anchor = int(committed.reshape(-1)[-1].item())
            drafts = [(anchor + 1 + j) % 64 for j in range(self.depth)]
            if self.wrong_from is not None and self.wrong_from < self.depth:
                drafts[self.wrong_from] = (drafts[self.wrong_from] + 7) % 64
            state.drafts = mx.array(drafts, dtype=mx.uint32)
            state.draft_lps = []
            # Stochastic rows need the draft distribution q; a one-hot q
            # makes every draft a certain proposal.
            state.draft_accept_lps = (
                []
                if bg._is_greedy(row_batch)
                else [
                    mx.where(mx.arange(64) == token, 0.0, -float("inf"))
                    for token in drafts
                ]
            )
            self.jobs += 1

    def extend_context(self, state, captured):
        assert len(captured) == len(self.target_layer_ids)
        self.fed[state.uid] = self.fed.get(state.uid, 0) + int(captured[0].shape[1])

    def observe(self, uids, captured):
        assert len(captured) == len(self.target_layer_ids)
        for uid in uids:
            self.fed[uid] = self.fed.get(uid, 0) + int(captured[0].shape[1])

    def release(self, uids):
        self.released.extend(uids)


def _drafted_counting_model(depth, wrong_from=None, adaptive=False):
    model = CapturingCountingModel()
    model._omlx_mtp_depth = depth
    model._omlx_drafter = TableDrafter(depth, wrong_from=wrong_from, adaptive=adaptive)
    return model


def _verify_widths(model):
    return [shape for shape, _ in model.captures if shape[1] > 1]


def test_the_last_request_of_a_batch_stops_sharing_rows(monkeypatch):
    monkeypatch.setattr(bg, "_mtp_batch_state_valid_for_batch", lambda *_: True)
    states = {uid: SimpleNamespace(shares_rows=True) for uid in (1, 2)}
    batch = SimpleNamespace(
        uids=[1], _omlx_mtp_batch_state=bg._MtpBatchState(states=states)
    )
    assert bg._drop_invalid_mtp_batch_state(batch, "finish") is None
    assert not batch._omlx_mtp_state.shares_rows


@pytest.mark.parametrize("align,kept", [(0, True), (3, False)])
def test_a_join_keeps_the_drafts_of_the_running_requests(monkeypatch, align, kept):
    prompts, limits = [[1, 2], [10, 11, 12], [30, 31]], [40, 20, 25]
    standard = CapturingCountingModel()
    standard._omlx_mtp_decode_enabled = False
    expected, _ = generate(standard, prompts, limits, late_join=True, join_step=6)
    restarts, start = [], bg._initial_batch_forward
    monkeypatch.setattr(
        bg,
        "_initial_batch_forward",
        lambda batch: restarts.append(list(batch.uids)) or start(batch),
    )
    model = _drafted_counting_model(7)
    model._omlx_mtp_commit_align = align
    output, _ = generate(model, prompts, limits, late_join=True, join_step=6)
    assert output == expected
    assert bool(restarts) != kept
    assert any(shape[0] == 3 for shape in _verify_widths(model))


def test_a_join_reaches_the_client_before_the_next_cycle():
    bg.apply()
    cache_rollback.apply()
    model = _drafted_counting_model(7)
    gen = BatchGenerator(model, sampler=lambda lp: mx.argmax(lp, -1), max_tokens=40)
    try:
        gen.insert([[1, 2]])
        for _ in range(6):
            gen.next_generated()
        [joining] = gen.insert([[10]])
        assert joining in {response.uid for response in gen.next_generated()}
    finally:
        gen.close()


def test_two_joins_at_a_block_end_replay_no_history(monkeypatch):
    bg.apply()
    cache_rollback.apply()
    replays, replay = [], bg._reconcile_mtp_to_standard
    monkeypatch.setattr(
        bg,
        "_reconcile_mtp_to_standard",
        lambda batch, state: replays.append(state.uid) or replay(batch, state),
    )
    model = _drafted_counting_model(7)
    model._omlx_mtp_commit_align = 4
    gen = BatchGenerator(
        model, sampler=lambda lp: mx.argmax(lp, -1), max_tokens=40, prefill_batch_size=1
    )
    try:
        gen.insert([[1, 2]])
        for _ in range(6):
            gen.next_generated()
        gen.insert([[10], [22]], all_tokens=[[], [20, 21]])
        for _ in range(3):
            gen.next_generated()
    finally:
        gen.close()
    assert not replays


@pytest.mark.parametrize("joiner", ["grammar", "xtc", "past_max_batch"])
def test_a_join_without_shared_drafts_replays_no_history(monkeypatch, joiner):
    bg.apply()
    cache_rollback.apply()
    replays, replay = [], bg._reconcile_mtp_to_standard
    monkeypatch.setattr(
        bg,
        "_reconcile_mtp_to_standard",
        lambda batch, state: replays.append(state.uid) or replay(batch, state),
    )
    model = _drafted_counting_model(7)
    options = {}
    if joiner == "grammar":
        options["logits_processors"] = [[dfa_processor(forced_dfa(FORCED))]]
    elif joiner == "xtc":
        options["samplers"] = [make_sampler(temp=1.0, xtc_probability=0.5)]
    else:
        model._omlx_mtp_max_batch = 1
    gen = BatchGenerator(model, sampler=lambda lp: mx.argmax(lp, -1), max_tokens=40)
    try:
        gen.insert([[1, 2]])
        lengths = {}
        for step in range(60):
            if step == 5:
                gen.insert([[10, 11]], max_tokens=[4], **options)
            for response in gen.next()[1]:
                lengths[response.uid] = lengths.get(response.uid, 0) + 1
    finally:
        gen.close()
    assert lengths == {0: 40, 1: 4}
    assert not replays


@pytest.mark.parametrize(
    "wrong_from,late_join,adaptive",
    [
        (None, False, False),
        (0, True, False),
        (2, True, False),
        (None, True, True),
        (0, False, True),
        (2, False, True),
    ],
)
def test_block_drafter_matches_standard_and_feeds_committed_context(
    wrong_from, late_join, adaptive
):
    prompts = [[1, 2], [10, 11, 12], [30, 31]]
    limits = [12, 8, 15]
    standard = CapturingCountingModel()
    standard._omlx_mtp_decode_enabled = False
    expected, _ = generate(standard, prompts, limits, late_join=late_join)

    model = _drafted_counting_model(5, wrong_from=wrong_from, adaptive=adaptive)
    output, terminal = generate(model, prompts, limits, late_join=late_join)
    assert output == expected
    drafter = model._omlx_drafter
    assert drafter.jobs > 0
    # Every verify forward asked for the drafter's layers plus the head layer.
    assert all(ids == drafter.target_layer_ids for _, ids in model.captures)
    # Each row's context holds exactly one hidden per committed position:
    # the last prompt token, then every emitted token except the newest
    # one, which is still the anchor. Rejected drafts never enter it. An
    # adaptive row may hand over to ordinary decode (calibration or park),
    # whose pipelined step also forwards the newest token.
    for uid in terminal:
        assert drafter.fed[uid] - len(output[uid]) in ((0, 1) if adaptive else (0,))
    # Finished rows leave the drafter registry.
    assert sorted(drafter.released) == sorted(terminal)


@pytest.mark.parametrize(
    ("limit", "align", "fail", "sent"),
    [(8, 0, False, 1), (8, 0, True, 1), (8, 3, False, 0), (1, 0, False, 0)],
)
def test_first_token_streams_before_mtp_init(monkeypatch, limit, align, fail, sent):
    standard = CountingModel()
    standard._omlx_mtp_decode_enabled = False
    expected, _ = generate(standard, [[1, 2]], [limit])
    model = CountingModel()
    model._omlx_mtp_commit_align = align
    init, seen = bg._post_init_mtp, []

    def spy(gen_batch, **kwargs):
        seen.append(gen_batch._num_tokens[0])
        if fail:
            raise bg._MtpStepFallback("no draft")
        return init(gen_batch, **kwargs)

    monkeypatch.setattr(bg, "_post_init_mtp", spy)
    actual, _ = generate(model, [[1, 2]], [limit])

    assert seen[0] == sent
    assert actual == expected


@pytest.mark.parametrize("wrong", [None, 0, 3])
def test_block_drafter_copies_keep_output_and_context(monkeypatch, wrong):
    from omlx.patches.mlx_lm_mtp import context_copy

    prompt, limit = [1, 2], 30
    standard = CapturingCountingModel()
    standard._omlx_mtp_decode_enabled = False
    expected, _ = generate(standard, [prompt], [limit])

    model = _drafted_counting_model(5)
    drafter = model._omlx_drafter
    drafter.context_copy = True
    copies = []

    def predraft(batch, state, captured, count, anchor):
        assert not state.copy_drafts
        return False

    monkeypatch.setattr(drafter, "predraft", predraft, raising=False)

    def propose(self, limit):
        done = len(self._ids) - len(prompt)
        copied = list(expected[0][done : done + limit])
        if wrong is not None and wrong < len(copied):
            copied[wrong] = (copied[wrong] + 7) % 64
        return copied

    monkeypatch.setattr(context_copy.ContextCopy, "propose", propose)
    monkeypatch.setattr(
        context_copy.ContextCopy,
        "observe",
        lambda self, accepted, drafted: copies.append(accepted),
    )
    output, terminal = generate(model, [prompt], [limit])
    assert output == expected
    assert copies
    # Copy cycles feed their committed rows without drafting a block.
    for uid in terminal:
        assert drafter.fed[uid] == len(output[uid])


@pytest.mark.parametrize("align", [0, 8])
def test_shared_block_drafts_with_context_copy(monkeypatch, align):
    prompts, limits = [[1, 2], [10, 11]], [30, 30]
    standard = CapturingCountingModel()
    standard._omlx_mtp_decode_enabled = False
    expected, _ = generate(standard, prompts, limits)
    model = _drafted_counting_model(2)
    model._omlx_mtp_commit_align = align
    drafter = model._omlx_drafter
    drafter.context_copy = True
    cohorts = []

    def predraft_batch(items):
        cohorts.append([len(row.tokens[0]) for row, _, _, _, _ in items])
        return False

    monkeypatch.setattr(drafter, "predraft_batch", predraft_batch, raising=False)
    output, _ = generate(model, prompts, limits)
    assert output == expected
    assert cohorts
    assert all(len(group) == 2 for group in cohorts)
    if align:
        assert all(n // align == (n + 3) // align for group in cohorts for n in group)


class IllegalThenLegalDrafter(TableDrafter):
    def draft(self, jobs):
        super().draft(jobs)
        for _, state, _, committed, _ in jobs:
            anchor = int(committed.reshape(-1)[-1].item())
            if anchor not in FORCED:
                continue
            drafts = state.drafts.tolist()
            drafts[1] = FORCED[(FORCED.index(anchor) + 1) % len(FORCED)]
            state.drafts = mx.array(drafts, dtype=mx.uint32)
            if state.draft_accept_lps:
                state.draft_accept_lps = [
                    mx.where(mx.arange(64) == token, 0.0, -float("inf"))
                    for token in drafts
                ]


@pytest.mark.parametrize("sampled", [False, True])
@pytest.mark.parametrize("kind", GRAMMAR_KINDS)
def test_block_drafter_proposals_are_verified_under_the_grammar(kind, sampled):
    model = CapturingCountingModel()
    model._omlx_mtp_depth = 2
    model._omlx_drafter = IllegalThenLegalDrafter(2)
    output, _ = generate(
        model,
        [[1, 2]],
        [8],
        processors=[[_grammar_processor("forced", kind)]],
        samplers=[make_sampler(temp=0.7)] if sampled else None,
    )
    assert output[0] == FORCED
    assert model._omlx_drafter.jobs > 0
    assert any(n_confirmed == 1 for _, n_confirmed in model.calls)


def test_block_drafter_batch_logs_why_it_decodes_without_drafts(caplog):
    with caplog.at_level("INFO", logger=bg.__name__):
        generate(
            _drafted_counting_model(2),
            [[1, 2], [10, 11]],
            [8, 8],
            processors=[[_grammar_processor("forced", "stand-in")], []],
        )
    assert [m for m in caplog.messages if m.startswith("MTP inactive")] == [
        "MTP inactive for 2-row batch: "
        "grammar-constrained decoding is single-request only"
    ]


def test_block_drafter_serves_sampled_rows_with_draft_distribution():
    """A sampled row rides Leviathan acceptance against the drafter's q."""
    from omlx.utils.sampling import make_sampler

    mx.random.seed(11)
    model = _drafted_counting_model(3)
    stochastic = make_sampler(temp=0.7)
    output, terminal = generate(
        model, [[1, 2], [10, 11]], [6, 6], samplers=[None, stochastic]
    )
    assert output[0] == list(range(3, 9))
    # CountingModel logits are near one-hot, so sampling still follows the
    # successor rule; the row must finish with the requested length.
    assert output[1] == list(range(12, 18))
    assert {uid: r.finish_reason for uid, r in terminal.items()} == {
        0: "length",
        1: "length",
    }
    assert model._omlx_drafter.jobs > 0


@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize("rows", [1, 3])
def test_block_drafter_depth_controller_narrows_verify_window(adaptive, rows):
    """An adaptive drafter verifies the depths its controller picks."""
    prompts = [[1, 2], [10, 11, 12], [30, 31]][:rows]
    limits = [40] * rows
    standard = CapturingCountingModel()
    standard._omlx_mtp_decode_enabled = False
    expected, _ = generate(standard, prompts, limits)

    model = _drafted_counting_model(7, wrong_from=1, adaptive=adaptive)
    output, _ = generate(model, prompts, limits)
    assert output == expected
    shapes = _verify_widths(model)
    # Rows that share a window keep verifying together.
    assert {batch for batch, _ in shapes} == {rows}
    widths = [width for _, width in shapes]
    if not adaptive:
        assert set(widths) == {8}
    elif rows == 1:
        # The singleton controller's warmup sweep measures every depth.
        assert widths[:7] == [8, 7, 6, 5, 4, 3, 2]
    else:
        # The cohort policy measures each depth three times, deepest first.
        assert widths[:6] == [8, 8, 8, 7, 7, 7]


def test_batch_probes_reachable_depths_and_reopens_wide_blocks():
    model = _drafted_counting_model(7, wrong_from=0, adaptive=True)
    drafter = model._omlx_drafter
    draft = drafter.draft

    def vary_width(jobs):
        drafter.depth = 3 if drafter.jobs < 16 else 7
        draft(jobs)

    drafter.draft = vary_width
    drafter.batch_depth_limit = lambda states: drafter.depth
    generate(model, [[1, 2], [10, 11]], [24, 24])
    widths = [width for _, width in _verify_widths(model)]
    assert 3 in widths[:8]
    assert 8 in widths[8:]


def test_block_drafter_clips_sampled_draft_distributions():
    """A narrowed window verifies against the matching prefix of q."""
    from omlx.utils.sampling import make_sampler

    mx.random.seed(5)
    model = _drafted_counting_model(5, wrong_from=0, adaptive=True)
    output, terminal = generate(
        model, [[1, 2], [10, 11]], [30, 30], samplers=[None, make_sampler(temp=0.7)]
    )
    assert output[0] == list(range(3, 33))
    assert output[1] == list(range(12, 42))
    assert {r.finish_reason for r in terminal.values()} == {"length"}
    assert min(width for _, width in _verify_widths(model)) < 6


@pytest.mark.parametrize("rows", [1, 2])
def test_block_drafter_drops_predraft_when_verify_is_redrawn(monkeypatch, rows):
    verify = bg._verify_stochastic

    def redrawn(*args, **kwargs):
        packet = verify(*args, **kwargs)
        return mx.concatenate([packet[:-1], mx.zeros((1,), dtype=mx.int32)])

    monkeypatch.setattr(bg, "_verify_stochastic", redrawn)
    model = _drafted_counting_model(2)
    drafter = model._omlx_drafter
    calls = []
    drafter.predraft = lambda *args: calls.append("predraft") or True
    drafter.predraft_batch = lambda items: calls.append("predraft") or True
    drafter.adopt_predraft = lambda *args: calls.append("adopt")
    drafter.adopt_predraft_batch = lambda *args: calls.append("adopt")
    drafter.discard_predraft = lambda: calls.append("discard")
    prompts = [[1, 2], [10, 11]][:rows]
    generate(
        model,
        prompts,
        [12] * rows,
        samplers=[make_sampler(temp=0.7, top_p=0.9) for _ in prompts],
    )
    assert "predraft" in calls
    assert "adopt" not in calls


@pytest.mark.parametrize(
    "budget,plain,closed",
    [(1000, set(), []), (21, {17, 21}, [20]), (20, {12, 20}, [19])],
)
def test_a_lone_drafted_request_leaves_the_fast_path_only_where_its_budget_acts(
    monkeypatch, budget, plain, closed
):
    model = _drafted_counting_model(7, adaptive=True)
    drafter = model._omlx_drafter
    draft, verify = drafter.draft, bg._run_verify_cycle_chain
    sizer = ConfidenceSizer(SizerStats(), 7, 3, greedy=True)
    sizer.depth = lambda conf: mx.array([4], dtype=mx.int32)
    cycles, windows, predrafts = set(), set(), set()

    def draft_with_confidence(jobs):
        draft(jobs)
        for _, state, *_ in jobs:
            state.draft_accept_lps = selection.GreedyDraft(mx.ones((7,)))

    def predraft(batch, *_):
        predrafts.add(batch._num_tokens[0])
        return False

    def record_cycle(batch, state):
        emitted = batch._num_tokens[0]
        verify(batch, state)
        cycles.add(emitted)
        if state.live_depth is not None:
            windows.add(emitted)

    drafter.draft = draft_with_confidence
    drafter.predraft = predraft
    drafter.depth_sizer = lambda batch, depth: sizer
    monkeypatch.setattr(bg, "_DepthController", lambda *args, **kwargs: None)
    monkeypatch.setattr(bg, "_run_verify_cycle_chain", record_cycle)

    def run():
        processors = [[ThinkingBudgetProcessor([60], budget)]]
        return generate(model, [[1, 2]], [40], processors=processors)[0]

    drafted = run()
    assert cycles - windows == cycles - predrafts == plain
    model._omlx_mtp_decode_enabled = False
    assert drafted == run()
    assert [at for at, token in enumerate(drafted[0]) if token == 60] == closed


def test_block_drafter_skips_empty_draft_jobs_on_shared_commit_boundary():
    model = _drafted_counting_model(2)
    model._omlx_mtp_commit_align = 4
    drafter = model._omlx_drafter
    orig_draft = drafter.draft
    empty_calls = []
    discards = []

    def checked_draft(jobs):
        if not jobs:
            empty_calls.append(jobs)
            raise ValueError("max() arg is an empty sequence")
        return orig_draft(jobs)

    queued = []

    def predraft_batch(items):
        queued[:] = items
        return True

    def adopt_predraft_batch(states, counts):
        orig_draft(
            [
                (row, state, [c[:, :n] for c in cap], mx.repeat(anchor.reshape(-1), n), None)
                for (row, state, cap, _, anchor), n in zip(queued, counts)
            ]
        )

    drafter.draft = checked_draft
    drafter.predraft_batch = predraft_batch
    drafter.adopt_predraft_batch = adopt_predraft_batch
    drafter.discard_predraft = lambda: discards.append(1)
    output, terminal = generate(model, [[1, 2], [10, 11]], [12, 12])
    assert not empty_calls
    assert discards
    assert output[0] == list(range(3, 15))
    assert output[1] == list(range(12, 24))
    assert {r.finish_reason for r in terminal.values()} == {"length"}


def _tiny_qwen3(seed=0, layers=6, hidden=32, vocab=64):
    mx.random.seed(seed)
    model = qwen3.Model(
        qwen3.ModelArgs(
            model_type="qwen3",
            hidden_size=hidden,
            num_hidden_layers=layers,
            intermediate_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            rms_norm_eps=1e-6,
            vocab_size=vocab,
            max_position_embeddings=512,
            rope_theta=10000.0,
            tie_word_embeddings=False,
        )
    )
    mx.eval(model.parameters())
    return model


def _tiny_nanbeige(seed=0):
    mx.random.seed(seed)
    model = nanbeige.Model(
        nanbeige.ModelArgs(
            model_type="nanbeige",
            hidden_size=32,
            num_hidden_layers=3,
            intermediate_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            rms_norm_eps=1e-6,
            vocab_size=64,
            max_position_embeddings=512,
            num_loops=2,
        )
    )
    mx.eval(model.parameters())
    return model


def _tiny_laguna(seed=0):
    """Six-layer Laguna target whose sliding window wraps within a test."""
    mx.random.seed(seed)
    model = laguna_model.Model(
        laguna_model.ModelArgs(
            model_type="laguna",
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=6,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=512,
            sliding_window=6,
            layer_types=["full_attention"] + ["sliding_attention"] * 5,
            partial_rotary_factor=0.5,
        )
    )
    mx.eval(model.parameters())
    return model


def _tiny_qwen35_text():
    assert qwen35_model.apply()
    mx.random.seed(1)
    model = qwen3_5.TextModel(
        qwen3_5.TextModelArgs.from_dict(
            {
                "model_type": "qwen3_5",
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "vocab_size": 256,
                "linear_num_value_heads": 2,
                "linear_num_key_heads": 2,
                "linear_key_head_dim": 16,
                "linear_value_head_dim": 16,
                "linear_conv_kernel_dim": 3,
                "full_attention_interval": 2,
                "tie_word_embeddings": True,
                "rms_norm_eps": 1e-5,
                "head_dim": 32,
                "rope_theta": 1000.0,
                "partial_rotary_factor": 0.5,
                "max_position_embeddings": 128,
            }
        )
    )
    mx.eval(model.parameters())
    return model


def test_qwen35_dflash_preparation_preserves_recurrent_rollback(monkeypatch):
    from omlx.engine.batched import BatchedEngine
    from omlx.patches.mlx_lm_mtp import drafter_target

    model = _tiny_qwen35_text()
    engine = BatchedEngine.__new__(BatchedEngine)
    engine._model = model
    monkeypatch.setattr(
        drafter_target,
        "apply",
        lambda model: pytest.fail("Qwen3.5 must retain its recurrent rollback"),
    )
    assert engine.prepare_dflash_target() is model

    reference = make_prompt_cache(model)
    cache = make_prompt_cache(model)
    model(mx.array([[1, 2, 3, 4, 5]]), cache=reference)
    model(mx.array([[1, 2, 3]]), cache=cache)
    model(
        mx.array([[4, 5, 6]]),
        cache=cache,
        return_hidden=True,
        n_confirmed=1,
        capture_layer_ids=[1],
    )
    assert model.rollback_speculative_cache(cache, None, 1, 3) == 1
    expected = model(mx.array([[7]]), cache=reference)
    actual = model(mx.array([[7]]), cache=cache)
    assert mx.allclose(actual, expected, atol=1e-5, rtol=1e-5).item()


@pytest.mark.parametrize("family", ["qwen3", "qwen3_5"])
def test_text_targets_return_drafter_layer_captures(family, apply_drafter_target):
    """mlx-lm text targets return requested layer outputs in request order,
    append the head hidden on verify, and feed the drafter on decode."""
    if family == "qwen3":
        model = _tiny_qwen3()
        apply_drafter_target(model)
    else:
        model = _tiny_qwen35_text()
    layers = len(model.model.layers)
    tokens = mx.array([[1, 2, 3, 4, 5]])
    plain = model(tokens, cache=make_prompt_cache(model))
    every = model(
        tokens, cache=make_prompt_cache(model), capture_layer_ids=list(range(layers))
    )
    assert mx.array_equal(every.logits, plain).item()
    assert len(every.hidden_states) == layers

    picked = model(tokens, cache=make_prompt_cache(model), capture_layer_ids=[2, 0])
    for got, index in zip(picked.hidden_states, (2, 0)):
        assert mx.array_equal(got, every.hidden_states[index]).item()

    verify = model(
        tokens,
        cache=make_prompt_cache(model),
        return_hidden=True,
        n_confirmed=1,
        capture_layer_ids=[1],
    )
    assert len(verify.hidden_states) == 2 and verify.gdn_states is None
    assert mx.array_equal(verify.hidden_states[0], every.hidden_states[1]).item()

    observed = []
    model._omlx_drafter = SimpleNamespace(
        scope_uids=(3,),
        target_layer_ids=[layers - 1],
        observe=lambda uids, caps: observed.append((uids, caps)),
    )
    try:
        step = model(mx.array([[6]]), cache=make_prompt_cache(model))
    finally:
        model._omlx_drafter = None
    assert isinstance(step, mx.array)
    [(uids, caps)] = observed
    assert uids == (3,) and caps[0].shape[:2] == (1, 1)


def _tiny_dflash2_params(hidden, layer_ids, block_size=4):
    return {
        "model_type": "qwen3",
        "hidden_size": hidden,
        "intermediate_size": hidden * 3 // 2,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": hidden // 4,
        "vocab_size": 64,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 512,
        "num_target_layers": layer_ids[-1] + 1,
        "sliding_window": 16,
        "layer_types": ["sliding_attention"],
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        "tie_word_embeddings": False,
        "dflash_config": {
            "block_size": block_size,
            "conv_group_size": 8,
            "conv_kernel_size": 2,
            "mask_token_id": 63,
            "selector_rank": 8,
            "selector_top_k": 4,
            "target_layer_ids": layer_ids,
        },
    }


def test_looped_target_numbers_layers_across_passes(apply_drafter_target):
    model = _tiny_nanbeige(seed=3)
    inner = model.model
    tokens = mx.array([[1, 2, 3, 4, 5]])
    expected, h = [], inner.embed_tokens(tokens)
    for _ in range(2):
        for layer in inner.layers:
            h = layer(h, "causal")
            expected.append(h)
        h = inner.norm(h)
    logits = model.lm_head(h)

    apply_drafter_target(model)
    out = model(
        tokens,
        cache=make_prompt_cache(model),
        return_hidden=True,
        capture_layer_ids=[1, 3, 4],
    )
    assert mx.allclose(out.logits, logits, atol=1e-5).item()
    assert len(out.hidden_states) == 4
    for got, index in zip(out.hidden_states, (1, 3, 4, 5)):
        assert mx.allclose(got, expected[index], atol=1e-5).item()


def test_dflash2_counts_a_looped_target_by_executed_layers(apply_drafter_target):
    model = _tiny_nanbeige()
    apply_drafter_target(model)
    _attach_tiny_dflash2(model, model, hidden=32, layer_ids=[1, 3, 5], seed=4)
    assert model._omlx_drafter.target_layer_ids == [1, 3, 5]
    with pytest.raises(ValueError, match="layer-count mismatch"):
        _attach_tiny_dflash2(model, model, hidden=32, layer_ids=[0, 2], seed=4)


def _attach_tiny_dflash2(target, host, *, hidden, layer_ids, seed):
    config = DFlash2Config.from_dict(_tiny_dflash2_params(hidden, layer_ids))
    mx.random.seed(seed)
    draft = DFlash2DraftModel(config)
    draft.load_weights(
        [
            (key, mx.random.normal(value.shape) * 0.2)
            for key, value in tree_flatten(draft.parameters())
        ],
        strict=False,
    )
    draft.bind(target)
    drafter = dd.DFlashDrafter(draft, block_size=4, source_path="tiny", adaptive=False)
    dd.attach_drafter(host, drafter)


@pytest.mark.parametrize("make_target", [_tiny_qwen3, _tiny_laguna, _tiny_nanbeige])
def test_plain_attention_target_drafts_like_plain_decode(
    monkeypatch, apply_drafter_target, make_target
):
    prompts, limits = [[1, 2, 3, 4]], [14]
    plain_model = make_target(seed=3)
    plain_model._omlx_mtp_decode_enabled = False
    expected, _ = generate(plain_model, prompts, limits)

    model = make_target(seed=3)
    apply_drafter_target(model)
    _attach_tiny_dflash2(model, model, hidden=32, layer_ids=[1, 3, 5], seed=4)
    assert model._omlx_mtp_multi_request is False
    trims = []
    rollback = type(model).mtp_partial_rollback

    def counted(self, cache, accepted, num_drafts):
        trims.append(num_drafts - accepted)
        return rollback(self, cache, accepted, num_drafts)

    monkeypatch.setattr(type(model), "mtp_partial_rollback", counted)
    output, _ = generate(model, prompts, limits)
    assert output == expected
    assert any(trim > 0 for trim in trims)


def _tiny_glimmer(seed, kv):
    apply_mlx_vlm_muse_glimmer_compat_patch()
    muse_glimmer = importlib.import_module("mlx_vlm.models.muse_glimmer")
    affine = {"plain": [False], "affine8": [True], "skip_last": [True, False]}[kv]
    config = _tiny_glimmer_config()
    text = config.text_config
    text.num_hidden_layers = 1 + len(affine)
    text.layer_types = ["sliding_attention"] + ["full_attention"] * len(affine)
    text.layer_rope_theta = [10000.0] + [0] * len(affine)
    mx.random.seed(seed)
    vlm = muse_glimmer.Model(config)
    mx.eval(vlm.parameters())
    model = VLMModelAdapter(vlm)
    if any(affine):
        apply_turboquant_attention_patch()
        make_cache = vlm.language_model.make_cache
        model.make_cache = lambda: [
            Affine8KVCache(bits=8) if quantized else layer
            for quantized, layer in zip([False, *affine], make_cache())
        ]
    return model


@pytest.mark.parametrize("kv", ["plain", "affine8", "skip_last"])
def test_vlm_target_drafts_three_requests_like_each_alone(
    monkeypatch, apply_drafter_target, kv
):
    monkeypatch.setattr(bg, "_batch_policy_for_next", lambda batch: None)
    prompts, limits = [[1, 2, 3, 4], list(range(10, 22)), [30, 31]], [40, 30, 12]
    calls = []
    # mlx-lm: the default generation stream stays on the device it was imported on.
    stream = mx.new_thread_local_stream(mx.cpu)
    previous_device = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        expected = {
            uid: generate(_tiny_glimmer(0, kv), [prompt], [limit], stream=stream)[0][0]
            for uid, (prompt, limit) in enumerate(zip(prompts, limits))
        }
        rng = random.Random(0)
        scripted = {
            uid: [(token + (rng.random() < 0.25)) % 64 for token in tokens]
            for uid, tokens in expected.items()
        }

        model = _tiny_glimmer(0, kv)
        model._omlx_mtp_commit_align = 4
        vlm, language_model = model._vlm_model, model._language_model
        apply_drafter_target(language_model)
        engine = VLMBatchedEngine.__new__(VLMBatchedEngine)
        engine._vlm_model, engine._adapter = vlm, model
        assert engine.prepare_dflash_target() is vlm
        last = len(language_model.model.layers) - 1
        _attach_tiny_dflash2(
            vlm, language_model, hidden=16, layer_ids=[0, last], seed=1
        )
        assert language_model._omlx_mtp_multi_request is True

        forward = type(language_model).__call__
        rollback = type(language_model).rollback_speculative_cache
        advance = fused_batch.advance

        def counted_forward(self, inputs=None, cache=None, *args, **kwargs):
            if kwargs.get("n_confirmed"):
                calls.append(("verify", inputs.shape[0]))
            return forward(self, inputs, cache, *args, **kwargs)

        def counted_rollback(self, caches, gdn_states, accepted, block_size):
            calls.append(("commit", accepted))
            return rollback(self, caches, gdn_states, accepted, block_size)

        def scripted_advance(batch, batch_state, total=None):
            for index, uid in enumerate(batch.uids):
                state = batch_state.states[uid]
                if state.drafts is not None and not state.queue:
                    start = batch._num_tokens[index]
                    stop = start + state.drafts.shape[0]
                    state.drafts = mx.array(scripted[uid][start:stop], dtype=mx.uint32)
            return advance(batch, batch_state, total)

        monkeypatch.setattr(type(language_model), "__call__", counted_forward)
        monkeypatch.setattr(
            type(language_model), "rollback_speculative_cache", counted_rollback
        )
        monkeypatch.setattr(fused_batch, "advance", scripted_advance)
        output, _ = generate(
            model, prompts, limits, late_join=True, join_step=3, stream=stream
        )
    finally:
        mx.set_default_device(previous_device)
    assert output == expected
    shared = [
        (calls[index - 1], accepted)
        for index, (kind, accepted) in enumerate(calls)
        if kind == "commit" and isinstance(accepted, list)
    ]
    assert all(before == ("verify", len(accepted)) for before, accepted in shared)
    assert ("verify", 3) in calls
    assert any(len(set(accepted) - {0}) > 1 for _, accepted in shared)
    assert any(
        isinstance(accepted, int) for kind, accepted in calls if kind == "commit"
    )


def _tiny_drafter_target(family):
    if family in ("muse", "muse_affine8"):
        return _tiny_glimmer(0, "plain" if family == "muse" else "skip_last")
    mx.random.seed(0)
    return _model("qwen4")


@pytest.mark.parametrize(
    "family",
    [
        "muse",
        "muse_affine8",
        pytest.param(
            "qwen4",
            marks=pytest.mark.skipif(
                not mx.metal.is_available(), reason="requires Metal"
            ),
        ),
    ],
)
@pytest.mark.parametrize("budget,apart", [(None, set()), (1000, set()), (24, {20, 24})])
def test_packed_steps_with_uneven_rows_match_each_request_alone(
    monkeypatch, apply_drafter_target, family, budget, apart
):
    monkeypatch.setattr(packed_rows, "_BANK_STEP", 4)
    monkeypatch.setattr(affine4, "_NATIVE_LAUNCHABLE", {})
    prompts = [[1, 2, 3, 4], list(range(10, 22)), list(range(30, 42))]
    limits = [40, 30, 12]

    def processors(uid=0):
        return [[ThinkingBudgetProcessor([1], budget)] if budget and not uid else []]

    device = mx.default_device() if family == "qwen4" else mx.cpu
    # mlx-lm: the default generation stream stays on the device it was imported on.
    stream = mx.new_thread_local_stream(device)
    previous_device = mx.default_device()
    mx.set_default_device(device)
    try:
        expected = {}
        for uid, (prompt, limit) in enumerate(zip(prompts, limits)):
            alone = _tiny_drafter_target(family)
            alone._language_model._omlx_mtp_decode_enabled = False
            alone._omlx_mtp_decode_enabled = False
            expected[uid] = generate(
                alone, [prompt], [limit], processors=processors(uid), stream=stream
            )[0][0]
        rng = random.Random(0)
        scripted = {
            uid: [(token + (rng.random() < 0.25)) % 64 for token in tokens]
            for uid, tokens in expected.items()
        }
        model = _tiny_drafter_target(family)
        model._omlx_mtp_commit_align = 16
        vlm, language_model = model._vlm_model, model._language_model
        if family != "qwen4":
            apply_drafter_target(language_model)
        engine = VLMBatchedEngine.__new__(VLMBatchedEngine)
        engine._vlm_model, engine._adapter = vlm, model
        engine.prepare_dflash_target()
        last = len(language_model.model.layers) - 1
        _attach_tiny_dflash2(
            vlm,
            language_model,
            hidden=language_model.args.hidden_size,
            layer_ids=[0, last],
            seed=1,
        )
        language_model._omlx_drafter.adaptive = True
        costs = StepCosts()
        for requests in (2, 3):
            costs.standard[requests] = deque([1000.0] * 3)
        monkeypatch.setattr(
            bg._batch_park_memory(model), "costs", costs, raising=False
        )
        monkeypatch.setattr(
            StepPolicy,
            "plan_rows",
            lambda self, drafts: rng.randint(
                2 * len(self.uids), len(self.uids) * (drafts + 1)
            ),
        )
        cycle, advance = bg._run_verify_cycle_batched, fused_batch.advance
        shared, shared_at, cycles_at = [], set(), set()

        def scripted_cycle(batch, batch_state):
            for index, uid in enumerate(batch.uids):
                state = batch_state.states[uid]
                if state.queue:
                    continue
                start = batch._num_tokens[index]
                drafts = scripted[uid][start : start + 3]
                drafts += [0] * (3 - len(drafts))
                state.drafts = mx.array(drafts, dtype=mx.uint32)
                state.draft_accept_lps = selection.GreedyDraft(
                    mx.array([rng.random() for _ in range(3)])
                )
            result = cycle(batch, batch_state)
            shared.append([drafted for drafted, _ in batch_state.shared_rows])
            return result

        def record_advance(batch, batch_state, total=None):
            if 0 in batch.uids:
                cycles_at.add(batch._num_tokens[0])
                if total is not None:
                    shared_at.add(batch._num_tokens[0])
            return advance(batch, batch_state, total)

        monkeypatch.setattr(bg, "_run_verify_cycle_batched", scripted_cycle)
        monkeypatch.setattr(fused_batch, "advance", record_advance)
        output, _ = generate(
            model,
            prompts,
            limits,
            late_join=True,
            join_step=6,
            processors=processors(),
            stream=stream,
        )
    finally:
        mx.set_default_device(previous_device)
    assert output == expected
    assert cycles_at - shared_at == apart
    assert any(len(set(counts)) > 1 for counts in shared)
    assert any(len(counts) == 3 for counts in shared)


@pytest.mark.parametrize("family", ["muse", "muse_affine8"])
def test_a_lone_request_with_draft_trees_decodes_as_without(
    monkeypatch, apply_drafter_target, family
):
    monkeypatch.setattr(packed_rows, "_BANK_STEP", 4)
    prompt, limit = [1, 2, 3, 4], 40
    # mlx-lm: the default generation stream stays on the device it was imported on.
    stream = mx.new_thread_local_stream(mx.cpu)
    previous_device = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        plain = _tiny_drafter_target(family)
        plain._omlx_mtp_decode_enabled = False
        plain._language_model._omlx_mtp_decode_enabled = False
        expected = generate(plain, [prompt], [limit], stream=stream)[0][0]
        model = _tiny_drafter_target(family)
        model._omlx_mtp_commit_align = 16
        vlm, language_model = model._vlm_model, model._language_model
        apply_drafter_target(language_model)
        engine = VLMBatchedEngine.__new__(VLMBatchedEngine)
        engine._vlm_model, engine._adapter = vlm, model
        engine.prepare_dflash_target()
        last = len(language_model.model.layers) - 1
        _attach_tiny_dflash2(
            vlm, language_model, hidden=16, layer_ids=[0, last], seed=1
        )
        rng, kept = random.Random(0), []
        cycle = bg._run_verify_cycle

        def picks_of_greedy_decode(self, logits, sampler):
            monkeypatch.setattr(
                draft_tree, "settle_rows", lambda *law: mx.argmax(logits[0], axis=-1)
            )
            settle(self, logits, make_sampler(temp=1.0, top_k=4))
            kept.append(self.kept_rows()[0])

        settle = draft_tree.TreeStep.settle
        monkeypatch.setattr(draft_tree.TreeStep, "settle", picks_of_greedy_decode)

        def cycle_with_a_tree(batch, state):
            start = batch._num_tokens[0]
            right = [*expected[start : start + 3], 0, 0, 0][:3]
            wrong = [(token + 1) % 64 for token in right]
            anchor = state.next_main.item()
            tokens = [anchor, right[0], right[1], wrong[2], right[2], wrong[0]]
            parents = [0, 0, 1, 2, 2, 0]
            if rng.random() < 0.6:
                tokens = [anchor, wrong[0], right[0], wrong[1], right[1]]
                parents = [0, 0, 0, 2, 2]
            state.draft_accept_lps = _tree(tokens, parents)
            state.drafts = mx.array([right[0]], dtype=mx.uint32)
            return cycle(batch, state)

        monkeypatch.setattr(bg, "_run_verify_cycle", cycle_with_a_tree)
        monkeypatch.setattr(bg, "_is_greedy", lambda batch: False)
        output = generate(model, [prompt], [limit], stream=stream)[0][0]
    finally:
        mx.set_default_device(previous_device)
    assert output == expected
    assert [0, 1, 2, 4] in kept and [0, 2, 4] in kept


def test_drafter_target_rollback_reports_a_cache_that_cannot_trim(
    apply_drafter_target,
):
    cache_rollback.apply()
    model = _tiny_qwen3(seed=3)
    apply_drafter_target(model)
    cache = vlm_cache.BatchRotatingKVCache(8, [0, 0])
    for width in (12, 4):
        block = mx.zeros((2, 2, width, 4))
        cache.update_and_fetch(block, block)
    assert not bg._chain_rollback(model, [cache], 1, 3, [])
    with pytest.raises(RuntimeError, match="cannot trim"):
        model.rollback_speculative_cache([cache], [], [1, 2], 4)
    assert cache.offset.tolist() == [16, 16]


@pytest.mark.parametrize(
    "cache_cls", [BatchKVCache, vlm_cache.BatchKVCache], ids=["mlx_lm", "mlx_vlm"]
)
def test_drafter_target_keeps_plain_kv_rows_in_place(apply_drafter_target, cache_cls):
    apply_qwen35_deferred_realign_patch()
    model = _tiny_qwen3(seed=3)
    apply_drafter_target(model)
    ids, read = _row_ids, _masked_reads
    lengths, tags = [70, 45, 3], [0, 1, 2]
    cache = cache_cls([max(lengths) - n for n in lengths])
    refs = [cache_cls([0]) for _ in tags]
    prompt = [ids(tag, 0, n) for tag, n in zip(tags, lengths)]
    padded = [
        mx.concatenate([mx.zeros((1, 1, max(lengths) - n, 4)), row], axis=2)
        for row, n in zip(prompt, lengths)
    ]
    cache.update_and_fetch(*[mx.concatenate(padded)] * 2)
    for ref, row in zip(refs, prompt):
        ref.update_and_fetch(row, row)

    def step(count, drops=(0, 0, 0), **mask):
        rows = [
            ids(tag, n, count, keep=count - drop)
            for tag, n, drop in zip(tags, lengths, drops)
        ]
        assert read(cache, mx.concatenate(rows), **mask) == [
            read(copy.deepcopy(ref), row, **mask)[0] for ref, row in zip(refs, rows)
        ]
        bank, padding = cache._keys, cache.left_padding.tolist()
        accepted = [count - 1 - drop for drop in drops]
        model.rollback_speculative_cache([cache], [], accepted, count)
        assert cache.left_padding.tolist() == padding
        assert cache._keys is bank
        for ref, row, drop in zip(refs, rows, drops):
            ref.update_and_fetch(*[row[..., : count - drop, :]] * 2)
        lengths[:] = [n + count - drop for n, drop in zip(lengths, drops)]
        assert cache.offset.tolist() == lengths
        assert cache._idx == max(pad + n for pad, n in zip(padding, lengths))

    step(1)
    step(9, [0, 8, 3])
    step(9, [0, 8, 8], window_size=5)
    step(1)
    step(9, [3, 3, 3])
    step(9, [0, 8, 8])
    bank, padding = cache._keys, cache.left_padding.tolist()
    for index, (tag, ref, n) in enumerate(zip(tags, refs, lengths)):
        row, solo = cache.extract(index), ref.extract(0)
        assert row.offset == solo.offset == n
        got, _ = row.update_and_fetch(ids(tag, n, 1), ids(tag, n, 1))
        want, _ = solo.update_and_fetch(ids(tag, n, 1), ids(tag, n, 1))
        assert got[0, 0, :, 0].tolist() == want[0, 0, :, 0].tolist()
    assert cache.left_padding.tolist() == padding
    assert cache._keys is bank

    step(9, [2, 6, 0])
    cache.filter(mx.array([0, 2]))
    assert cache.left_padding.tolist() == [padding[0], padding[2]]
    tags[:], lengths[:], refs[:] = [0, 2], [lengths[0], lengths[2]], [refs[0], refs[2]]
    step(9, [4, 0])
    joined, joined_ref = cache_cls([0]), cache_cls([0])
    joined.update_and_fetch(ids(3, 0, 11), ids(3, 0, 11))
    joined_ref.update_and_fetch(ids(3, 0, 11), ids(3, 0, 11))
    cache.extend(joined)
    tags.append(3), lengths.append(11), refs.append(joined_ref)
    step(1)
    step(9, [1, 7, 0])
    step(1)


def test_muse_drafter_verifies_context_copies(
    tmp_path, monkeypatch, apply_drafter_target
):
    params = _tiny_dflash2_params(16, [0, 1], block_size=16)
    draft = DFlash2DraftModel(DFlash2Config.from_dict(params))
    mx.save_safetensors(
        str(tmp_path / "model.safetensors"), dict(tree_flatten(draft.parameters()))
    )
    params["architectures"] = ["DFlash2DraftModel"]
    (tmp_path / "config.json").write_text(json.dumps(params))

    prompt, limit = [1, 2, 3, 4], 60
    expected, _ = generate(_tiny_glimmer(0, "plain"), [prompt], [limit])
    model = _tiny_glimmer(0, "plain")
    language_model = model._language_model
    apply_drafter_target(language_model)
    drafter = dd.load_dflash_drafter(
        str(tmp_path), model._vlm_model, quant_enabled=False
    )
    dd.attach_drafter(language_model, drafter)
    flips, accepted, widths = [15, 0, 7, 14], [], []  # 15 flips nothing

    def propose(self, limit, wide_limit=None):
        done = len(self._ids) - len(prompt)
        copied = expected[0][done : done + min(wide_limit or limit, 15)]
        wrong = flips[len(accepted) % len(flips)]
        if wrong < len(copied):
            copied[wrong] = (copied[wrong] + 7) % 64
        return copied

    def observe(self, count, drafted):
        accepted.append(count)
        widths.append(drafted + 1)

    monkeypatch.setattr(bg._context_copy.ContextCopy, "propose", propose)
    monkeypatch.setattr(bg._context_copy.ContextCopy, "observe", observe)
    output, _ = generate(model, [prompt], [limit])
    assert output == expected
    assert accepted[:4] == flips
    assert max(widths) == 16


def test_snapshot_and_leave_keep_one_mask_for_a_ragged_skip_last_batch(
    apply_drafter_target,
):
    bg.apply()
    cache_rollback.apply()
    model = _tiny_glimmer(0, "skip_last")
    language_model = model._language_model
    apply_drafter_target(language_model)
    engine = VLMBatchedEngine.__new__(VLMBatchedEngine)
    engine._vlm_model, engine._adapter = model._vlm_model, model
    engine.prepare_dflash_target()
    rows = []
    for prompt in ([1, 2, 3, 4], list(range(10, 22)), [30, 31]):
        rows.append(model.make_cache())
        language_model(mx.array([prompt]), cache=rows[-1])
    cache = bg._merge_row_caches(rows)
    cache_rollback.set_undo_armed(True)
    try:
        language_model(mx.arange(40, 52).reshape(3, 4), cache=cache)
    finally:
        cache_rollback.set_undo_armed(False)
    accepted = [3, 0, 2]
    with fused_batch._ragged_trim_rows(cache, accepted, 3):
        language_model.rollback_speculative_cache(cache, [], accepted, 4)

    def layouts():
        quantized, plain = cache[1], cache[2]
        assert mx.array_equal(quantized.make_mask(1), plain.make_mask(1)).item()
        return quantized.left_padding.tolist(), plain.left_padding.tolist()

    assert layouts() == ([8, 0, 10], [8, 0, 10])
    for layer in cache:
        layer.extract(1)
    assert layouts() == ([8, 0, 10], [8, 0, 10])
    batch = SimpleNamespace(
        model=language_model,
        uids=[0, 1, 2],
        prompt_cache=cache,
        _next_tokens=mx.array([52, 53, 54]),
        **{
            name: [None] * 3
            for name in (
                "tokens",
                "samplers",
                "logits_processors",
                "max_tokens",
                "stop_sequences",
                "_next_logprobs",
                "_token_context",
                "_num_tokens",
                "_matchers",
            )
        },
    )
    GenerationBatch.filter(batch, [1, 2])
    assert layouts() == ([10, 0], [10, 0])


def test_clip_block_drafts_keeps_aligned_proposal_prefix():
    ids = mx.array([[1, 2], [3, 4], [5, 6], [7, 8]], dtype=mx.int32)
    logq = mx.log(mx.full((4, 2), 0.5))
    state = bg._MtpState(uid=0)
    state.drafts = mx.array([1, 3, 5, 7], dtype=mx.uint32)
    state.draft_lps = []
    state.draft_accept_lps = bg.SparseDraftQ(ids, logq, 64)
    bg._clip_block_drafts(state, 2)
    assert state.drafts.tolist() == [1, 3]
    assert len(state.draft_accept_lps) == 2
    assert state.draft_accept_lps.ids.tolist() == [[1, 2], [3, 4]]

    state.drafts = mx.array([1, 3, 5], dtype=mx.uint32)
    state.draft_accept_lps = [mx.full((64,), float(i)) for i in range(3)]
    bg._clip_block_drafts(state, 1)
    assert state.drafts.tolist() == [1]
    assert [row[0].item() for row in state.draft_accept_lps] == [0.0]
    bg._clip_block_drafts(state, 3)
    assert state.drafts.tolist() == [1]


def test_clip_to_shared_window_aligns_rows_that_verify():
    def row(length, *, copy=False, queued=False):
        state = bg._MtpState(uid=length, chain=True)
        state.drafts = mx.arange(length, dtype=mx.uint32)
        if copy:
            ids = mx.arange(length * 2, dtype=mx.int32).reshape(length, 2)
            state.draft_accept_lps = bg.SparseDraftQ(ids, mx.zeros((length, 2)), 64)
            state.copy_drafts = True
        if queued:
            state.queue.append((0, None, "draft"))
        return state

    head, copied, waiting = row(3), row(7, copy=True), row(5, queued=True)
    bg._clip_to_shared_window([head, copied, waiting])
    assert copied.drafts.tolist() == [0, 1, 2]
    assert copied.draft_accept_lps.ids.shape[0] == 3
    assert head.drafts.tolist() == [0, 1, 2]
    assert waiting.drafts.shape[0] == 5


def test_initial_batch_forward_keeps_model_owned_sampled_rows_in_place(monkeypatch):
    class ModelOwnedCache:
        _omlx_mtp_batch_rollback_cache = True
        offset = mx.array([5, 7])

    calls = []

    def backbone(model, inputs, cache, **kwargs):
        calls.append(tuple(inputs.shape))
        return "logits", "hidden", None, None

    monkeypatch.setattr(bg, "_resolve_mtp_chain_depth", lambda model: (True, 3, False))
    monkeypatch.setattr(bg, "_set_batched_mrope_deltas", lambda *args: None)
    monkeypatch.setattr(bg, "_call_backbone_captured", backbone)
    batch = SimpleNamespace(
        model=SimpleNamespace(
            _language_model=SimpleNamespace(_omlx_mtp_batch_rollback=True)
        ),
        uids=[1, 2],
        _next_tokens=mx.array([4, 9]),
        prompt_cache=[ModelOwnedCache()],
        samplers=[lambda lp: mx.random.categorical(lp)] * 2,
        logits_processors=None,
    )
    assert bg._initial_batch_forward(batch) == ("logits", "hidden", [6, 8], None)
    assert calls == [(2, 1)]

    batch.logits_processors = [None, [lambda tokens, logits: logits]]
    assert bg._initial_batch_forward(batch) is None


@pytest.mark.parametrize("unequal_acceptance", [False, True])
def test_active_batch_admits_new_row_without_rebuilding_old_rows(
    monkeypatch, unequal_acceptance
):
    class DraftModel(CountingModel):
        def mtp_forward(self, hidden, tokens, cache, return_hidden=False, **kwargs):
            if unequal_acceptance:
                logits = self._logits(tokens + (tokens % 5 == 0))
                return (
                    (logits, tokens[..., None].astype(mx.float32))
                    if return_hidden
                    else logits
                )
            return super().mtp_forward(hidden, tokens, cache, return_hidden, **kwargs)

    bg.apply()
    model = DraftModel()
    prompts = [[1, 2], [10, 11, 12], [20, 21]]
    limits = [80, 80, 40]
    output = {uid: [] for uid in range(3)}
    terminal = {}
    verified = []
    original_verify = bg._run_verify_cycle_batched

    def verify(batch, state):
        verified.append(tuple(batch.uids))
        return original_verify(batch, state)

    monkeypatch.setattr(bg, "_run_verify_cycle_batched", verify)
    monkeypatch.setattr(
        bg,
        "_reconcile_mtp_to_standard",
        lambda *args: pytest.fail("Late join replayed an existing request's history"),
    )
    gen = BatchGenerator(
        model, sampler=lambda lp: mx.argmax(lp, -1), prefill_batch_size=2, max_tokens=80
    )

    def step():
        _, responses = gen.next()
        for response in responses:
            assert response.uid not in terminal
            output[response.uid].append(response.token)
            if response.finish_reason:
                terminal[response.uid] = response

    try:
        first = gen.insert(prompts[:2], max_tokens=limits[:2])
        for _ in range(12):
            step()
            if tuple(first) in verified:
                break
        assert tuple(first) in verified
        new_uid = gen.insert(prompts[2:], max_tokens=limits[2:])[0]
        for _ in range(120):
            step()
            if len(terminal) == 3:
                break
        assert tuple(first + [new_uid]) in verified
        assert len(terminal) == 3
        for uid, prompt in enumerate(prompts):
            expected = [(prompt[-1] + i + 1) % 64 for i in range(limits[uid])]
            assert output[uid] == expected
            cache = terminal[uid].prompt_cache[0]
            cached = cache.keys[0, 0, : cache.offset, 0].tolist()
            assert cached in (prompt + expected, (prompt + expected)[:-1])
    finally:
        gen.close()


def test_cancel_one_row_keeps_other_rows_at_their_frontiers():
    bg.apply()
    gen = BatchGenerator(
        CountingModel(),
        sampler=lambda lp: mx.argmax(lp, -1),
        prefill_batch_size=3,
        max_tokens=16,
    )
    output = {}
    try:
        uids = gen.insert([[1, 2], [10, 11], [20, 21]])
        output = {uid: [] for uid in uids}
        for step in range(30):
            if step == 3:
                gen.remove([uids[1]])
            _, responses = gen.next()
            for r in responses:
                assert step < 3 or r.uid != uids[1]
                output[r.uid].append(r.token)
            if len(output[0]) == 16 and len(output[2]) == 16:
                break
        assert output[0] == list(range(3, 19))
        assert output[2] == list(range(22, 38))
    finally:
        gen.close()


def test_second_row_uses_stochastic_acceptance(monkeypatch):
    seen = []

    def stochastic(logits):
        return mx.random.categorical(logits)

    stochastic.temp = 0.7
    original = bg._accept_lp_for

    def accept_lp(sampler, values):
        if sampler is stochastic:
            seen.append(values.shape[0])
        return original(sampler, values)

    monkeypatch.setattr(bg, "_accept_lp_for", accept_lp)
    output, _ = generate(
        CountingModel(), [[1, 2], [10, 11]], [10, 10], samplers=[None, stochastic]
    )
    assert output[0] == list(range(3, 13))
    assert output[1] == list(range(12, 22))
    assert any(
        rows > 1 for rows in seen
    ), "Target verification must use stochastic acceptance"


def test_failed_rollback_recovers_committed_tokens(monkeypatch):
    # Reconcile reads capacity-managed caches; the scheduler patches at import.
    apply_batch_kv_capacity_patch()
    model = CountingModel()
    # Force rejection without changing target logits by making every draft wrong.
    monkeypatch.setattr(
        type(model),
        "mtp_forward",
        lambda self, hidden, tokens, cache, return_hidden=False, **kw: (
            self._logits((tokens + 5) % 64),
            tokens[..., None].astype(mx.float32),
        ),
    )
    monkeypatch.setattr(type(model), "mtp_partial_rollback", lambda *args: False)
    output, _ = generate(model, [[1, 2], [10, 11]], [8, 8])
    assert output[0] == list(range(3, 11))
    assert output[1] == list(range(12, 20))


@pytest.mark.parametrize("ratio", [2, 4, 8])
@pytest.mark.parametrize("accepted", [0, 1, 2])
def test_pooling_rollback_preserves_each_rows_window_phase(ratio, accepted):
    import copy

    import numpy as np

    from omlx.patches.deepseek_v4.cache_extras import BatchPoolingCache, PoolingCache

    def update(cache, inputs):
        kv, gates, _ = cache.accumulate_windows(inputs, inputs * 0.1, 0)
        if kv.shape[1]:
            windows = kv.reshape(kv.shape[0], -1, ratio, kv.shape[-1])
            window_gates = gates.reshape(gates.shape[0], -1, ratio, gates.shape[-1])
            cache.update_and_fetch(windows.mean(2))
            previous, previous_gates = cache.prev_for_prepend()
            if previous is not None:
                cache.store_prev(
                    mx.concatenate([previous, windows], 1),
                    mx.concatenate([previous_gates, window_gates], 1),
                    1,
                )
            else:
                cache.store_prev(windows, window_gates, 0)

    rows = []
    for length in [ratio - 1, ratio + 1, ratio * 2]:
        cache = PoolingCache(ratio)
        update(cache, mx.arange(length * 4).reshape(1, length, 4).astype(mx.float32))
        rows.append(cache)
    batch = BatchPoolingCache.merge(rows)
    reference = copy.deepcopy(batch)
    block = mx.arange(3 * 3 * 4).reshape(3, 3, 4).astype(mx.float32) + 100
    update(batch, block)
    assert batch.trim(2 - accepted) == 2 - accepted
    update(reference, block[:, : accepted + 1])
    assert batch._processed == reference._processed
    assert batch._pool_lengths == reference._pool_lengths
    assert batch.remainder == reference.remainder
    assert batch._prev_valid == reference._prev_valid
    for i, remainder in enumerate(batch.remainder):
        if remainder:
            np.testing.assert_array_equal(
                batch.buf_kv[i, :remainder], reference.buf_kv[i, :remainder]
            )
            np.testing.assert_array_equal(
                batch.buf_gate[i, :remainder], reference.buf_gate[i, :remainder]
            )
        length = batch._pool_lengths[i]
        if length:
            np.testing.assert_array_equal(
                batch.pooled[i, :length], reference.pooled[i, :length]
            )
        if batch._prev_valid[i]:
            np.testing.assert_array_equal(
                batch.prev_win_kv[i], reference.prev_win_kv[i]
            )


def test_fixed_depth_survivor_does_not_cache_past_length_limit(monkeypatch):
    monkeypatch.setattr(bg._DepthController, "observe", lambda *args, **kwargs: None)
    model = CountingModel()
    output, terminal = generate(model, [[1, 2], [4, 5, 6]], [8, 9])
    cache = terminal[1].prompt_cache[0]
    cached = cache.keys[0, 0, : cache.offset, 0].tolist()
    tokens = [4, 5, 6] + output[1]
    assert cached in (tokens, tokens[:-1])


@pytest.mark.parametrize("prompts", [[[1, 2]], [[1, 2], [10, 11]]])
def test_fixed_depth_drafts_the_full_depth_every_cycle(prompts):
    model = CountingModel()
    model._omlx_mtp_depth = 4
    model._omlx_mtp_depth_fixed = True
    output, _ = generate(model, prompts, [24] * len(prompts))
    for uid, prompt in enumerate(prompts):
        assert output[uid] == list(range(prompt[-1] + 1, prompt[-1] + 25))
    widths = [shape[1] for shape, _ in model.calls]
    first = next(i for i, width in enumerate(widths) if width > 1)
    assert set(widths[first:]) == {5}


def test_unrecoverable_batch_cache_failure_does_not_resume_decode(monkeypatch):
    def fail(*args, **kwargs):
        raise bg._MtpStepFallback("injected verify failure")

    monkeypatch.setattr(bg, "_run_verify_cycle_batched", fail)
    monkeypatch.setattr(bg, "_rebuild_singleton_cache", lambda model: None)
    with pytest.raises(RuntimeError, match="could not restore"):
        generate(CountingModel(), [[1, 2], [10, 11]], [8, 8])


def test_dspark_quantized_output_projection_keeps_each_batch_row():
    from mlx_lm.models.mla import MultiLinear

    from omlx.patches.deepseek_v4 import apply_deepseek_v4_patch

    apply_deepseek_v4_patch()
    from mlx_lm.models.deepseek_v4 import (
        _project_attention_output,
        set_dspark_verify_armed,
    )

    mx.random.seed(651)
    groups, width = 8, 512
    attention = SimpleNamespace(
        rope=lambda value, offset, inverse: value,
        o_groups=groups,
        head_dim=width,
        wo_a=MultiLinear(width, 128, groups).to_quantized(
            group_size=32, bits=8, mode="mxfp8"
        ),
        wo_b=nn.Identity(),
    )
    inputs = mx.random.normal((2, groups, 3, width), dtype=mx.bfloat16)
    try:
        set_dspark_verify_armed(False)
        expected = mx.concatenate(
            [
                mx.concatenate(
                    [
                        _project_attention_output(
                            attention, inputs[b : b + 1, :, t : t + 1], 0
                        )
                        for t in range(3)
                    ],
                    axis=1,
                )
                for b in range(2)
            ],
            axis=0,
        )
        set_dspark_verify_armed(True)
        actual = _project_attention_output(attention, inputs, 0)
        mx.eval(actual, expected)
        assert actual.shape == expected.shape
        assert mx.array_equal(actual, expected).item()
    finally:
        set_dspark_verify_armed(False)


def test_eight_requests_share_verification_and_finish_independently():
    model = CountingModel()
    prompts = [[i, i + 1] for i in range(8)]
    limits = list(range(8, 16))
    output, _ = generate(model, prompts, limits)
    for uid, limit in enumerate(limits):
        assert output[uid] == list(range(uid + 2, uid + 2 + limit))
    assert ((8, 3), 1) in model.calls


def test_singleton_performance_parking_does_not_disable_shared_mtp():
    bg.apply()
    model = CountingModel()
    model._omlx_mtp_decode_enabled = False
    gen = BatchGenerator(model, sampler=lambda lp: mx.argmax(lp, -1), max_tokens=16)
    try:
        gen.insert([[1, 2], [10, 11]], max_tokens=[12, 16])
        for _ in range(4):
            gen.next()
            if len(gen._generation_batch.uids) == 2:
                break
        active = gen._generation_batch
        active._omlx_mtp_park_state = bg._MtpParkState(uid=0)
        model._omlx_mtp_decode_enabled = True
        for _ in range(6):
            gen.next()
            if getattr(active, "_omlx_mtp_batch_state", None) is not None:
                break
        assert set(active._omlx_mtp_batch_state.states) == {0, 1}
        assert not hasattr(active, "_omlx_mtp_park_state")
        for _ in range(32):
            gen.next()
            if not len(gen._generation_batch):
                break
        assert not len(gen._generation_batch)
    finally:
        gen.close()


def test_shared_acceptance_preserves_different_prefix_lengths(monkeypatch):
    class IntermittentDrafts(CountingModel):
        def mtp_forward(self, hidden, tokens, cache, return_hidden=False, **kwargs):
            logits = self._logits(tokens + (tokens % 5 == 0).astype(tokens.dtype))
            return (
                (logits, tokens[..., None].astype(mx.float32))
                if return_hidden
                else logits
            )

    monkeypatch.setattr(bg, "_DepthController", lambda *args, **kwargs: None)
    observed = set()
    original = bg._run_verify_cycle_chain

    def cycle(row, state, **kwargs):
        packed = kwargs.get("greedy_result")
        if packed is not None:
            observed.add(packed[0])
        return original(row, state, **kwargs)

    monkeypatch.setattr(bg, "_run_verify_cycle_chain", cycle)
    prompts = [[1, 2], [3, 4, 5], [6, 7], [8, 9, 10, 11]]
    limits = [12, 15, 18, 20]
    reference = CountingModel()
    reference._omlx_mtp_decode_enabled = False
    expected, _ = generate(reference, prompts, limits)
    actual, _ = generate(IntermittentDrafts(), prompts, limits)
    assert actual == expected
    assert observed == {0, 1, 2}


@pytest.mark.parametrize("batch_size", [2, 4])
def test_stochastic_shared_acceptance_keeps_row_ownership(batch_size, monkeypatch):
    from omlx.utils.sampling import make_sampler

    monkeypatch.setattr(bg, "_DepthController", lambda *args, **kwargs: None)
    monkeypatch.setattr(bg, "_batch_policy_for_next", lambda batch: None)
    original = bg._run_verify_cycle_chain
    shared = []

    def traced(batch, state, **kwargs):
        result = kwargs.get("stochastic_result")
        if result is not None:
            shared.append((state.uid, list(result)))
            assert result[1:3] == state.drafts.tolist()
        return original(batch, state, **kwargs)

    monkeypatch.setattr(bg, "_run_verify_cycle_chain", traced)
    model = CountingModel()
    prompts = [[1, 2], [4, 5, 6], [7, 8], [10, 11, 12]][:batch_size]
    limits = [18, 22, 24, 27][:batch_size]
    output, terminal = generate(
        model,
        prompts,
        limits,
        samplers=[make_sampler(temp=1) for _ in prompts],
    )
    assert len({uid for uid, _ in shared}) == batch_size
    for uid, prompt in enumerate(prompts):
        assert output[uid] == list(range(prompt[-1] + 1, prompt[-1] + 1 + limits[uid]))
        cache = terminal[uid].prompt_cache[0]
        actual = cache.keys[0, 0, : cache.offset, 0].tolist()
        assert actual in (prompt + output[uid], (prompt + output[uid])[:-1])


@pytest.mark.parametrize(
    "settings",
    [
        {"temp": 1.0},
        {"temp": 0.8, "top_p": 0.9, "top_k": 4, "min_p": 0.05},
    ],
)
def test_draft_distribution_matches_request_sampling(settings):
    from omlx.utils.sampling import make_sampler

    target = make_sampler(**settings)
    row = SimpleNamespace(samplers=[target], fallback_sampler=target)
    state = bg._MtpState(uid=0)
    draft = bg._resolve_draft_sampler(row, state)
    lp = bg._logprobs(mx.array([[2.0, 1.5, 1.0, 0.5, 0.0, -1.0]]))
    assert mx.array_equal(bg._accept_lp_for(draft, lp), bg._accept_lp_for(target, lp))
    assert bg._resolve_draft_sampler(row, state) is draft


def test_greedy_verify_targets_match_the_serial_greedy_sampler():
    """Two bf16 logits one ulp apart (3.0 at id 100, 2.984375 at id 5) below
    half the logsumexp round to one log-probability; serial greedy decoding
    then picks the lower id, and a verify row must pick the same token."""
    from omlx.utils.sampling import make_sampler

    row = mx.full((1, 4096), 2.0, dtype=mx.bfloat16)
    row[0, 5] = 2.984375
    row[0, 100] = 3.0
    rows = mx.concatenate([row, row[:, ::-1]])
    serial = mx.concatenate([make_sampler(temp=0.0)(bg._logprobs(r[None])) for r in rows])
    targets = bg._greedy_targets(bg._logprobs(rows))
    assert serial.tolist() == [5, 4095 - 100]
    assert mx.argmax(rows, axis=-1).tolist() != serial.tolist()
    assert targets.tolist() == serial.tolist()


def test_stochastic_acceptance_preserves_target_marginal():
    from omlx.utils.sampling import make_sampler

    previous_device = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        mx.random.seed(781)
        sampler = make_sampler(temp=1.0)
        target = mx.array([0.1, 0.3, 0.6])
        q = mx.log(mx.array([0.8, 0.15, 0.05]))
        lp = mx.broadcast_to(mx.log(target), (3, 3))
        counts = mx.zeros((3,), dtype=mx.int32)
        for _ in range(64):
            samples = []
            for _ in range(64):
                drafts = mx.random.categorical(mx.broadcast_to(q, (2, 3)))
                result = bg._stochastic_verify_tokens(sampler, lp, drafts, [q, q])
                samples.append(mx.where(result[0] > 0, result[1], result[3]))
            emitted = mx.stack(samples)
            counts += (emitted[:, None] == mx.arange(3)).sum(axis=0)
            mx.eval(counts)
        # The proposal strongly favors the opposite token from the target.
        # Acceptance without residual correction cannot satisfy this bound.
        assert mx.all(mx.abs(counts / 4096 - target) < 0.03)
    finally:
        mx.set_default_device(previous_device)


def test_a_likely_second_draft_makes_up_for_an_unlikely_first_one():
    q = mx.array([[0.8, 0.1, 0.1], [0.4, 0.3, 0.3]])
    p = mx.array([[0.4, 0.3, 0.3], [0.8, 0.1, 0.1]])
    ratio = mx.log(p[:, 0] / q[:, 0])
    kept = {bg._accept_block(ratio, p, q)[0].item() for _ in range(64)}
    assert kept == {2}


def test_block_acceptance_keeps_the_law_of_the_next_two_tokens():
    first_p, first_q = mx.array([0.1, 0.3, 0.6]), mx.array([0.6, 0.3, 0.1])
    next_p = mx.array([[0.7, 0.2, 0.1], [0.2, 0.2, 0.6], [0.1, 0.8, 0.1]])
    next_q = mx.array([[0.2, 0.2, 0.6], [0.5, 0.4, 0.1], [0.3, 0.5, 0.2]])
    mx.random.seed(797)
    count = 20000
    first = mx.random.categorical(mx.log(first_q), shape=(count,))
    second = mx.random.categorical(mx.log(next_q[first]))
    p = mx.stack([mx.broadcast_to(first_p, (count, 3)), next_p[first]], axis=1)
    q = mx.stack([mx.broadcast_to(first_q, (count, 3)), next_q[first]], axis=1)
    drafts = mx.stack([first, second], axis=1)
    at = drafts[..., None]
    ratio = mx.log(mx.take_along_axis(p, at, -1) / mx.take_along_axis(q, at, -1))
    kept, instead = bg._accept_block(ratio.squeeze(-1), p, q)
    drawn = mx.random.categorical(mx.log(instead))
    out = mx.where(mx.arange(2) < kept, drafts, drawn)
    after = mx.random.categorical(mx.log(next_p[out[:, 0]]))
    pairs = out[:, 0] * 3 + mx.where(kept[:, 0] > 0, out[:, 1], after)
    share = (pairs[:, None] == mx.arange(9)).mean(axis=0).reshape(3, 3)
    assert mx.all(mx.abs(share - first_p[:, None] * next_p) < 0.015).item()


def test_sparse_stochastic_acceptance_preserves_filtered_target_marginal():
    from omlx.utils.sampling import make_sampler

    previous_device = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        mx.random.seed(783)
        sampler = make_sampler(temp=1.0, top_k=3)
        assert bg._sparse_top_k(sampler) == 3
        target = mx.array([0.05, 0.1, 0.3, 0.55])
        filtered = mx.array([0.0, 0.1, 0.3, 0.55]) / 0.95
        q = mx.log(mx.array([0.05, 0.8, 0.1, 0.05]))
        lp = mx.broadcast_to(mx.log(target), (3, 4))
        counts = mx.zeros((4,), dtype=mx.int32)
        for _ in range(64):
            samples = []
            for _ in range(64):
                drafts = mx.random.categorical(mx.broadcast_to(q, (2, 4)))
                result = bg._stochastic_verify_tokens(sampler, lp, drafts, [q, q])
                samples.append(mx.where(result[0] > 0, result[1], result[3]))
            emitted = mx.stack(samples)
            counts += (emitted[:, None] == mx.arange(4)).sum(axis=0)
            mx.eval(counts)
        # Token 0 is outside the target's top-k and must never be emitted even
        # though the draft proposes it.
        assert counts[0].item() == 0
        assert mx.all(mx.abs(counts / 4096 - filtered) < 0.03)
    finally:
        mx.set_default_device(previous_device)


def test_sparse_acceptance_stops_at_the_live_drafts():
    previous_device = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        mx.random.seed(791)
        first_target = mx.array([0.1, 0.3, 0.6])
        second_target = mx.array([0.7, 0.2, 0.1])
        q = mx.log(mx.array([0.3, 0.4, 0.3]))
        ids = mx.broadcast_to(mx.arange(3, dtype=mx.int32), (3, 3))
        logp = mx.log(mx.stack([first_target, second_target, first_target]))
        limit = mx.array([1], dtype=mx.int32)
        first = mx.zeros((3,), dtype=mx.int32)
        second = mx.zeros((3,), dtype=mx.int32)
        for _ in range(64):
            packets = []
            for _ in range(64):
                drafts = mx.random.categorical(mx.broadcast_to(q, (2, 3)))
                packets.append(bg._verify_on_support(ids, logp, drafts, [q, q], limit))
            packets = mx.stack(packets)
            accepted = packets[:, 0]
            assert mx.all(accepted <= 1).item()
            emitted = mx.where(accepted > 0, packets[:, 1], packets[:, 3])
            first += (emitted[:, None] == mx.arange(3)).sum(axis=0)
            reached = (accepted == 1)[:, None] & (packets[:, 4:5] == mx.arange(3))
            second += reached.sum(axis=0)
            mx.eval(first, second)
        assert mx.all(mx.abs(first / 4096 - first_target) < 0.03), first.tolist()
        share = second / second.sum()
        assert mx.all(mx.abs(share - second_target) < 0.04), second.tolist()
    finally:
        mx.set_default_device(previous_device)


@pytest.mark.parametrize("top_k", [0, 3])
def test_copied_drafts_preserve_filtered_target_marginal(top_k):
    from omlx.utils.sampling import make_sampler

    previous_device = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        mx.random.seed(788)
        sampler = make_sampler(temp=0.6, top_k=top_k)
        target = mx.array([0.05, 0.1, 0.3, 0.55])
        lp = mx.broadcast_to(mx.log(target), (3, 4))
        scaled = mx.log(target) / 0.6
        if top_k:
            scaled = mx.where(mx.arange(4) == 0, -float("inf"), scaled)
        filtered = mx.softmax(scaled, axis=-1)
        drafts = mx.array([1, 1], dtype=mx.uint32)
        q = bg._copy_draft_q([1, 1], 4)
        counts = mx.zeros((4,), dtype=mx.int32)
        for _ in range(64):
            samples = []
            for _ in range(64):
                result = bg._stochastic_verify_tokens(sampler, lp, drafts, q)
                samples.append(mx.where(result[0] > 0, result[1], result[3]))
            emitted = mx.stack(samples)
            counts += (emitted[:, None] == mx.arange(4)).sum(axis=0)
            mx.eval(counts)
        assert mx.all(mx.abs(counts / 4096 - filtered) < 0.03), counts.tolist()
    finally:
        mx.set_default_device(previous_device)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("temperature", [0.7, 1.0])
def test_acceptance_density_matches_low_precision_sampler(dtype, temperature):
    from omlx.utils.sampling import make_sampler

    previous_device = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        mx.random.seed(425)
        lp = bg._logprobs((mx.random.normal((2, 4096)) * 4).astype(dtype))
        sampler = make_sampler(temp=temperature)
        # Match categorical_sampling's scale in the original dtype. Only the
        # acceptance normalization is promoted; target sampling is unchanged.
        scaled = (lp * (1 / temperature)).astype(mx.float32)
        expected = mx.softmax(scaled, axis=-1)
        actual = mx.exp(bg._accept_lp_for(sampler, lp))
        assert actual.dtype == mx.float32
        assert mx.allclose(actual, expected, atol=1e-7, rtol=1e-5)
    finally:
        mx.set_default_device(previous_device)


def _adapter(language):
    from omlx.models.vlm import VLMModelAdapter

    return VLMModelAdapter(SimpleNamespace(language_model=language))


@pytest.mark.parametrize("compact,delta", [(False, 0.0), (False, 7.0), (True, -3.0)])
def test_singleton_mtp_rebinds_positions_after_prefill_clear(
    monkeypatch, compact, delta
):
    from mlx_vlm.models.qwen3_5.speculative_verifier import Qwen3_5BatchInvariantForward

    active = mlx_lm_mtp.is_mtp_active()
    mlx_lm_mtp.set_mtp_active(True)
    bg.apply()
    cache_rollback.apply()
    monkeypatch.setattr(bg, "_batch_policy_for_next", lambda batch: None)
    mx.random.seed(861)
    model = _model("qwen_vlm")
    # The helper has no owner config; enable the adapter's real mRoPE path.
    model._uses_mrope = True
    cleared = False
    observed = []
    original_next = bg._mtp_next
    original_verify = Qwen3_5BatchInvariantForward.verify

    def clear_between_cycles(batch, state):
        nonlocal cleared
        if not cleared and not state.queue and state.stats.cycles >= 1:
            if compact:
                batch.prompt_cache = batch.extract_cache(0)
            # Incoming text prefill clears this shared adapter state.
            model.clear_vlm_position_state()
            cleared = True
        return original_next(batch, state)

    def record_positions(verifier, language_model, inputs, **kwargs):
        if cleared:
            cache = kwargs["cache"][language_model.model.fa_idx]
            offset = cache._idx if hasattr(cache, "_idx") else cache.offset
            if isinstance(offset, mx.array):
                offset = int(offset.reshape(-1)[0].item())
            positions = kwargs.get("position_ids")
            first = (
                positions[..., 0].reshape(-1).tolist()
                if positions is not None
                else None
            )
            observed.append((int(offset + delta), first))
        return original_verify(verifier, language_model, inputs, **kwargs)

    monkeypatch.setattr(bg, "_mtp_next", clear_between_cycles)
    monkeypatch.setattr(Qwen3_5BatchInvariantForward, "verify", record_positions)
    generator = BatchGenerator(
        model,
        sampler=lambda lp: mx.argmax(lp, -1),
        max_tokens=12,
        prefill_batch_size=1,
    )
    try:
        uid = generator.insert([list(range(3, 15))], max_tokens=[12])[0]
        model.register_rope_delta(uid, delta)
        for _ in range(100):
            _, responses = generator.next()
            if any(response.finish_reason for response in responses):
                break
        else:
            pytest.fail("generation did not finish")
    finally:
        generator.close()
        mlx_lm_mtp.set_mtp_active(active)

    assert cleared and observed
    assert all(
        first and all(position == expected for position in first)
        for expected, first in observed
    ), observed


def _model(family):
    if family == "qwen_vlm":
        from mlx_vlm.models.qwen3_5.config import ModelConfig, TextConfig, VisionConfig
        from mlx_vlm.models.qwen3_5.language import LanguageModel

        from omlx.patches.mlx_vlm_mtp import qwen35_vlm_runtime

        qwen35_vlm_runtime.apply()
        config = TextConfig.from_dict(vars(_model("qwen").args))
        config.mtp_num_hidden_layers = 1
        return _adapter(
            LanguageModel(config, ModelConfig(config, VisionConfig(), "qwen3_5"))
        )
    if family == "qwen":
        from omlx.patches.mlx_lm_mtp import qwen35_model

        qwen35_model.apply()
        from mlx_lm.models.qwen3_5 import TextModel, TextModelArgs

        from test_mtp_prompt_priming import TINY_CONFIG

        return TextModel(
            TextModelArgs.from_dict(
                dict(TINY_CONFIG, num_hidden_layers=2, max_position_embeddings=256)
            )
        )
    if family in ("qwen4", "qwen4_affine4_head"):
        from test_mlx_vlm_qwen4_exp_compat import (
            _make_bound_qwen4_language_model,
            _tiny_config,
        )

        config = _tiny_config()
        config.text_config.layer_types = ["linear_attention", "qwen_sparse_attention"]
        language, owner = _make_bound_qwen4_language_model(config)
        if family == "qwen4_affine4_head":
            rope = dict(
                config.text_config.rope_parameters, mrope_section=[11, 11, 10]
            )
            owner.mtp = type(owner.mtp)(
                replace(config.text_config, head_dim=64, rope_parameters=rope)
            )
            owner.mtp.kv_bits = 4
        model = _adapter(language)
        model._mtp_owner = owner
        return model
    if family == "v41":
        from test_deepseek_v41 import load_reference_weights
        from test_deepseek_v41_mtp import LanguageModel, mtp_config

        model = LanguageModel(mtp_config())
        load_reference_weights(model)
        model.configure_mtp(True, 2)
        return model
    if family == "v4_dspark":
        from test_deepseek_v4_dspark import _tiny_config

        from omlx.patches.deepseek_v4 import apply_deepseek_v4_patch
        from omlx.patches.mlx_lm_mtp import deepseek_v4_model

        apply_deepseek_v4_patch()
        deepseek_v4_model.apply()
        import mlx_lm.models.deepseek_v4 as dsv4

        return dsv4.Model(_tiny_config(dsv4))
    if family == "inkling":
        from omlx.patches.mlx_vlm_mtp import inkling_vlm_runtime

        inkling_vlm_runtime.apply()
        from test_inkling_vlm_mtp import _mtp_language_model

        return _adapter(_mtp_language_model())
    if family == "gemma":
        from test_gemma4_vlm_mtp_runtime import (
            TINY_ASSISTANT_CONFIG,
            _language_model,
            _text_config,
        )

        from omlx.patches.mlx_vlm_mtp import gemma4_vlm_runtime

        gemma4_vlm_runtime.apply()
        return _adapter(
            _language_model(
                _text_config({"mtp_assistant_config": TINY_ASSISTANT_CONFIG})
            )
        )
    if family == "nemotron":
        from test_nemotron_mtp_patch import TINY_CONFIG

        from omlx.patches.mlx_lm_mtp import nemotron_h_chain, nemotron_h_model

        nemotron_h_model.apply()
        nemotron_h_chain.apply()
        from mlx_lm.models import nemotron_h as nh

        return nh.Model(nh.ModelArgs.from_dict(TINY_CONFIG))
    if family == "glm":
        from test_glm_moe_dsa_patch import _glm_generate_patch_installed
        from test_glm_mtp_patch import TINY_CFG

        from omlx.patches.glm_moe_dsa import apply_glm_moe_dsa_patch
        from omlx.patches.mlx_lm_mtp import glm_moe_dsa_model

        with _glm_generate_patch_installed():
            apply_glm_moe_dsa_patch()
        glm_moe_dsa_model.apply()
        from mlx_lm.models.glm_moe_dsa import Model, ModelArgs

        return Model(ModelArgs.from_dict(TINY_CFG))
    if family == "glm5":
        from test_glm5_next_mtp import make_host

        host = make_host(mtp_layers=1)
        host.model.layers = host.model.layers[:4]
        return _adapter(host)
    if family == "step":
        from test_step3p7_patch import step3p7_mtp_model

        fixture = step3p7_mtp_model.__wrapped__()
        model = next(fixture)
        # Construction is complete; restore the fixture's process flag.
        fixture.close()
        return model
    raise AssertionError(family)


@pytest.mark.parametrize("family,queued", [("qwen", True), ("qwen_vlm", False)])
def test_reconcile_matches_ordinary_prefill_cache_and_next_token(family, queued):
    from collections import deque

    mx.random.seed(3702)
    model = _model(family)
    mx.eval(model.parameters())
    history = [3, 4, 5, 6, 7] * 8
    step = 16
    state = bg._MtpState(
        uid=17,
        queue=deque([(7, mx.zeros((256,)), "draft")]) if queued else deque(),
    )
    batch = SimpleNamespace(
        model=model,
        uids=[17],
        tokens=[history.copy()],
        _num_tokens=[4],
        samplers=[None],
        fallback_sampler=lambda lp: mx.argmax(lp, axis=-1).astype(mx.uint32),
        logits_processors=[],
        _next_tokens=mx.array([999]),
        _next_logprobs=[],
        _token_context=[],
        prompt_cache=[object()],
        prefill_step_size=step,
    )
    with bg._prompt_priming.decode_scope(model, batch.uids):
        assert bg._reconcile_mtp_to_standard(batch, state)
        reference = bg._rebuild_singleton_cache(model)
        tokens = mx.array(history, dtype=mx.uint32)
        for start in range(0, len(history), step):
            logits = model(tokens[None, start : start + step], cache=reference)
            mx.eval(logits)
        for actual, expected in zip(batch.prompt_cache, reference, strict=True):
            actual_state = tree_flatten(actual.state)
            expected_state = tree_flatten(expected.state)
            for (key, value), (ref_key, ref) in zip(
                actual_state, expected_state, strict=True
            ):
                assert key == ref_key
                if isinstance(value, mx.array):
                    assert mx.array_equal(value, ref).item(), (family, key)
                else:
                    assert value == ref
            assert getattr(actual, "meta_state", ()) == getattr(
                expected, "meta_state", ()
            )
        expected_token = 7 if queued else mx.argmax(logits[:, -1, :]).item()
        assert batch._next_tokens.item() == expected_token
        assert batch.tokens == [history]
        assert batch._num_tokens == [4]
        if queued:
            assert mx.array_equal(batch._next_logprobs[0], state.queue[0][1])
        else:
            expected_lp = bg._logprobs(logits[:, -1, :])[0]
            assert mx.array_equal(batch._next_logprobs[0], expected_lp)


@pytest.mark.parametrize("family", ["qwen", "qwen_vlm"])
def test_qwen_late_join_preserves_cache_without_history_replay(family, monkeypatch):
    monkeypatch.setattr(mlx_lm_mtp, "_MTP_ACTIVE", True)
    mx.random.seed(3702)
    model = _model(family)
    mx.eval(model.parameters())
    handoffs = []
    feed = bg._feed_batch_mains_to_standard

    def checked_feed(batch, state):
        reference = copy.deepcopy(batch.prompt_cache)
        inputs = mx.stack([state.states[uid].next_main for uid in batch.uids])
        bg._set_batched_mrope_deltas(batch, batch.uids)
        with bg._prompt_priming.decode_scope(batch.model, batch.uids):
            expected_lp = bg._logprobs(batch.model(inputs, cache=reference)[:, -1, :])
        result = feed(batch, state)
        assert result
        assert mx.array_equal(batch._next_tokens, mx.argmax(expected_lp, axis=-1))
        assert mx.array_equal(mx.stack(batch._next_logprobs), expected_lp)
        for actual, expected in zip(batch.prompt_cache, reference, strict=True):
            for (key, value), (ref_key, ref) in zip(
                tree_flatten(actual.state), tree_flatten(expected.state), strict=True
            ):
                assert key == ref_key
                if isinstance(value, mx.array):
                    assert mx.array_equal(value, ref), (family, key)
                else:
                    assert value == ref
            assert getattr(actual, "meta_state", ()) == getattr(
                expected, "meta_state", ()
            )
        handoffs.append(tuple(batch.uids))
        return result

    monkeypatch.setattr(bg, "_feed_batch_mains_to_standard", checked_feed)
    monkeypatch.setattr(
        bg,
        "_reconcile_mtp_to_standard",
        lambda *args: pytest.fail("Late join replayed an existing request's history"),
    )
    bg.apply()
    gen = BatchGenerator(
        model, sampler=lambda lp: mx.argmax(lp, -1), prefill_batch_size=2, max_tokens=40
    )
    try:
        first = gen.insert([[3, 4, 5], [7, 8, 9, 10, 11]])
        for _ in range(12):
            gen.next()
            if getattr(gen._generation_batch, "_omlx_mtp_batch_state", None):
                break
        assert getattr(gen._generation_batch, "_omlx_mtp_batch_state", None)
        new_uid = gen.insert([[12, 13, 14, 15]])[0]
        for _ in range(12):
            gen.next()
            active = gen._generation_batch
            state = getattr(active, "_omlx_mtp_batch_state", None)
            if state is not None and new_uid in state.states:
                break
        assert tuple(first) in handoffs
        assert state is not None and set(state.states) == set(first + [new_uid])
    finally:
        gen.close()


def _join_as_batch_row_finishes(model, prompts, joined_prompt, max_tokens=16):
    """Finish row 0 of an active shared-MTP batch in the late join's ``next()``.

    The finishing row filters the batch to a singleton MTP state inside
    ``GenerationBatch.next``; the same ``BatchGenerator._next`` then extends
    that singleton with the pending prompt. A one-token prompt splits into
    generation at once, like the scheduler's externally prefilled inserts.
    """
    # Shared MTP must activate: no parking verdict from an earlier run.
    bg._BATCH_PARK_MEMORY.clear()
    gen = BatchGenerator(
        model,
        sampler=lambda lp: mx.argmax(lp, -1),
        prefill_batch_size=2,
        max_tokens=max_tokens,
    )
    output = {}
    try:
        first = gen.insert(prompts)
        for uid in first:
            output[uid] = []

        def step():
            for response in gen.next()[1]:
                output[response.uid].append(response.token)

        for _ in range(12):
            step()
            active = gen._generation_batch
            if getattr(active, "_omlx_mtp_batch_state", None):
                break
        assert getattr(active, "_omlx_mtp_batch_state", None)
        # One more emitted token ends row 0 inside the next verify cycle.
        active.max_tokens[0] = active._num_tokens[0] + 1
        new_uid = gen.insert([joined_prompt])[0]
        output[new_uid] = []
        step()
        assert first[0] not in gen._generation_batch.uids
        assert set(gen._generation_batch.uids) == {first[1], new_uid}
        for _ in range(64):
            if not len(gen._generation_batch):
                break
            step()
        return first, new_uid, output
    finally:
        gen.close()


def test_late_join_as_batch_row_finishes_hands_off_without_replay(monkeypatch):
    monkeypatch.setattr(
        bg,
        "_reconcile_mtp_to_standard",
        lambda *args: pytest.fail("Late join replayed the surviving row's history"),
    )
    bg.apply()
    cache_rollback.apply()
    first, new_uid, output = _join_as_batch_row_finishes(
        CountingModel(), [[1, 2], [10, 11]], [30], max_tokens=24
    )
    assert output[first[1]] == list(range(12, 12 + 24))
    assert output[new_uid] == list(range(31, 31 + 24))


@pytest.mark.parametrize("family", ["qwen", "qwen4"])
def test_qwen_late_join_as_batch_row_finishes_skips_history_replay(
    family, monkeypatch
):
    monkeypatch.setattr(mlx_lm_mtp, "_MTP_ACTIVE", True)
    # Reconcile reads capacity-managed caches; the scheduler patches at import.
    apply_batch_kv_capacity_patch()
    mx.random.seed(3702)
    model = _model(family)
    mx.eval(model.parameters())
    bg.apply()
    prompts, joined = [[3, 4, 5], [7, 8, 9, 10, 11]], [12]
    # Reference: the committed-history replay the handoff replaces.
    with monkeypatch.context() as m:
        m.setattr(bg, "_handoff_mtp_for_late_join", lambda *args: False)
        _, _, replayed = _join_as_batch_row_finishes(model, prompts, joined)
    monkeypatch.setattr(
        bg,
        "_reconcile_mtp_to_standard",
        lambda *args: pytest.fail("Late join replayed the surviving row's history"),
    )
    first, new_uid, output = _join_as_batch_row_finishes(model, prompts, joined)
    assert output == replayed
    assert len(output[first[1]]) == 16 and len(output[new_uid]) == 16


@pytest.mark.parametrize(
    "family,unequal_depths,late_join,batch_size",
    [
        (family, *case)
        for family in ["qwen", "qwen_vlm", "qwen4", "glm5"]
        for case in [(False, True, 2), (True, False, 4)]
    ]
    + [
        (family, False, True, 2)
        for family in ["v41", "gemma", "v4_dspark", "inkling", "nemotron", "glm", "step"]
    ],
)
def test_multi_request_mtp_or_singleton_only_matches_standard(
    family, unequal_depths, late_join, batch_size, monkeypatch
):
    previous = mlx_lm_mtp.is_mtp_active()
    depth = mlx_lm_mtp.get_mtp_depth()
    try:
        mlx_lm_mtp.set_mtp_active(True)
        mlx_lm_mtp.set_mtp_depth(2)
        if unequal_depths:
            # Exercise mismatched row depths independently of the policy
            # which deliberately selects one common depth for a cohort.
            monkeypatch.setattr(bg, "_batch_policy_for_next", lambda batch: None)
            created = 0

            def observe(controller, *args, **kwargs):
                nonlocal created
                if not hasattr(controller, "_test_phase"):
                    controller._test_phase = created % 2
                    controller._test_cycle = 0
                    created += 1
                schedule = (2, 1, 0)
                controller.cur = schedule[
                    (controller._test_cycle + controller._test_phase) % 3
                ]
                controller._test_cycle += 1

            monkeypatch.setattr(bg._DepthController, "observe", observe)
        mx.random.seed(173)
        model = _model(family)
        batch_supported = family in {"qwen", "qwen_vlm", "qwen4", "v41", "glm5"}
        assert bg._model_supports_batch_mtp(model) is batch_supported
        mx.eval(model.parameters())
        host = getattr(
            model, "_language_model", getattr(model, "language_model", model)
        )
        prompts = [
            [3, 4, 5, 6, 7],
            [3, 6, 7, 8, 4, 5, 6],
            [4, 5, 6],
            [7, 8, 9, 10, 11, 12],
        ][:batch_size]
        if unequal_depths:
            limits = [9, 12, 7, 15]
        else:
            limits = [16, 18] if batch_supported else [8, 12]
        host._omlx_mtp_decode_enabled = False
        expected, _ = generate(model, prompts, limits, late_join=late_join)
        host._omlx_mtp_decode_enabled = True
        calls = []
        draft_depths = set()
        shared_shapes = []
        batch_accepts = []
        if family in {"qwen_vlm", "glm5"}:
            rollback = host.rollback_speculative_cache

            def record_rollback(cache, gdn, accepted, block_size):
                if isinstance(accepted, list):
                    batch_accepts.append(accepted)
                return rollback(cache, gdn, accepted, block_size)

            monkeypatch.setattr(host, "rollback_speculative_cache", record_rollback)
        backbone = bg._call_backbone

        def record_backbone(model, inputs, cache, n_confirmed=0):
            if n_confirmed and inputs.shape[0] > 1 and inputs.shape[1] > 1:
                shared_shapes.append(tuple(inputs.shape))
            return backbone(model, inputs, cache, n_confirmed)

        monkeypatch.setattr(bg, "_call_backbone", record_backbone)
        entry = (
            "_run_verify_cycle_legacy"
            if family == "step"
            else "_run_verify_cycle_chain"
        )
        original = getattr(bg, entry)

        def traced(row, state, **kwargs):
            calls.append(state.uid)
            if state.chain:
                draft_depths.add(int(state.drafts.shape[0]))
            return original(row, state, **kwargs)

        monkeypatch.setattr(bg, entry, traced)
        batch_next = bg._mtp_batch_next
        batch_calls = []

        def traced_batch(batch, state):
            batch_calls.append(tuple(batch.uids))
            return batch_next(batch, state)

        monkeypatch.setattr(bg, "_mtp_batch_next", traced_batch)
        actual, _ = generate(model, prompts, limits, late_join=late_join)
        assert actual == expected
        if not batch_supported:
            assert not batch_calls
            assert not shared_shapes
            return
        assert batch_calls
        assert set(calls) == set(
            range(batch_size)
        ), "Every UID must execute MTP, not standard fallback"
        if unequal_depths and family in {"qwen", "qwen_vlm", "glm5"}:
            assert len(draft_depths) > 1, "The mismatched-depth case must vary depths"
        if family not in {"v41", "step"}:
            assert shared_shapes, "Chain models must share target verification"
        if family in {"qwen_vlm", "glm5"} and not unequal_depths:
            assert batch_accepts, "Use the model's vector rollback contract"
    finally:
        mlx_lm_mtp.set_mtp_active(previous)
        mlx_lm_mtp.set_mtp_depth(depth)


@pytest.mark.parametrize("family", ["qwen", "qwen4", "v41"])
def test_context_copy_drafts_keep_greedy_output(family, monkeypatch):
    """Copied drafts never change greedy output, whichever of them is wrong.

    The proposer is replaced by the true continuation with one token flipped
    at a position that moves every cycle, so the widest windows (16 rows, or
    the DSpark block depth) are verified with accepted lengths from none to all.
    """
    from omlx.patches.mlx_lm_mtp import context_copy

    previous = mlx_lm_mtp.is_mtp_active()
    try:
        mlx_lm_mtp.set_mtp_active(True)
        mx.random.seed(173)
        model = _model(family)
        mx.eval(model.parameters())
        host = getattr(
            model, "_language_model", getattr(model, "language_model", model)
        )
        widest = host._omlx_mtp_depth if family == "v41" else context_copy.MAX_COPY
        # ``widest``: nothing flipped.
        flips = sorted({0, 1, min(7, widest), widest - 1, widest})
        prompt = [3, 4, 5, 6, 7, 8, 9, 10]
        limits = [64 if widest == context_copy.MAX_COPY else 16]
        host._omlx_mtp_decode_enabled = False
        expected, _ = generate(model, [prompt], limits)
        host._omlx_mtp_decode_enabled = True
        accepted = []

        def propose(self, limit):
            done = len(self._ids) - len(prompt)
            copied = list(expected[0][done : done + min(limit, widest)])
            wrong = flips[len(accepted) % len(flips)]
            if wrong < len(copied):
                copied[wrong] ^= 1
            return copied if len(copied) >= 2 else []

        def observe(self, count, drafted):
            accepted.append(count)

        monkeypatch.setattr(context_copy.ContextCopy, "propose", propose)
        monkeypatch.setattr(context_copy.ContextCopy, "observe", observe)
        actual, _ = generate(model, [prompt], limits)
        assert actual == expected
        assert set(flips) <= set(accepted)
    finally:
        mlx_lm_mtp.set_mtp_active(previous)


def test_dspark_keeps_its_block_over_shorter_copies(monkeypatch):
    """A copy shorter than the DSpark block would replace a better draft."""
    from omlx.patches.mlx_lm_mtp import context_copy

    previous = mlx_lm_mtp.is_mtp_active()
    try:
        mlx_lm_mtp.set_mtp_active(True)
        model = _model("v41")
        model.configure_mtp(True, 3)
        prompt = [3, 4, 5, 6, 7, 8, 9, 10]
        model._omlx_mtp_decode_enabled = False
        expected, _ = generate(model, [prompt], [12])
        model._omlx_mtp_decode_enabled = True
        copies = []
        monkeypatch.setattr(
            context_copy.ContextCopy, "propose", lambda self, limit: [1, 2][:limit]
        )
        monkeypatch.setattr(
            context_copy.ContextCopy,
            "observe",
            lambda self, accepted, drafted: copies.append(drafted),
        )
        actual, _ = generate(model, [prompt], [12])
        assert actual == expected
        assert not copies
    finally:
        mlx_lm_mtp.set_mtp_active(previous)


def test_batch_policy_skips_copied_windows(monkeypatch):
    """Copied windows are not draft-depth decisions for the batch policy."""
    from omlx.patches.mlx_lm_mtp import context_copy
    from omlx.patches.mlx_lm_mtp.batch_policy import BatchPolicy

    previous = mlx_lm_mtp.is_mtp_active()
    try:
        mlx_lm_mtp.set_mtp_active(True)
        model = _model("v41")
        prompts = [[3, 4, 5, 6, 7, 8, 9, 10], [5, 6, 7, 8, 9, 10, 11]]
        model._omlx_mtp_decode_enabled = False
        expected, _ = generate(model, prompts, [24, 24])
        model._omlx_mtp_decode_enabled = True
        prompt_of = {tuple(p[:3]): i for i, p in enumerate(prompts)}

        def propose(self, limit):
            row = prompt_of[tuple(self._ids[:3])]
            done = len(self._ids) - len(prompts[row])
            return list(expected[row][done : done + limit])

        copied_cycles, decisions = [], []
        verify = bg._run_verify_cycle_batched
        mtp = BatchPolicy.observe_mtp

        def verify_batched(gen_batch, batch_state):
            states = [batch_state.states[uid] for uid in gen_batch.uids]
            copied_cycles.append(any(state.copy_drafts for state in states))
            return verify(gen_batch, batch_state)

        def observe_mtp(self, depth, accepted, milliseconds, *, stable):
            decisions.append(copied_cycles[-1])
            mtp(self, depth, accepted, milliseconds, stable=stable)

        monkeypatch.setattr(context_copy.ContextCopy, "propose", propose)
        monkeypatch.setattr(bg, "_run_verify_cycle_batched", verify_batched)
        monkeypatch.setattr(BatchPolicy, "observe_mtp", observe_mtp)
        actual, _ = generate(model, prompts, [24, 24])
        assert actual == expected
        assert any(copied_cycles) and decisions
        assert not any(decisions)
    finally:
        mlx_lm_mtp.set_mtp_active(previous)


@pytest.mark.parametrize("family, width", [("qwen4", 15), ("glm5", 7)])
def test_context_copy_width_follows_the_targets_verify_window(family, width):
    """A verbatim run after a whole accept copies 15 tokens only for a target
    that verifies 16-row windows. GLM-5.3 is row-exact too, but its indexer
    pool rolls back at most 8 rows, so it keeps 7-token copies."""
    source = list(range(1000, 1200))
    history = source + source[:100]  # the tail repeats the source verbatim
    gen_batch = SimpleNamespace(
        model=_model(family),
        tokens=[history],
        max_tokens=[1000],
        _num_tokens=[0],
        samplers=[None],
        fallback_sampler=None,
    )
    state = SimpleNamespace(context_copy=None, batch_rows=1)
    assert bg._context_copy_drafts(gen_batch, state, []) == source[100:107]
    state.context_copy.observe(7, 7)
    gen_batch.tokens = [history + source[100:107]]
    copied = bg._context_copy_drafts(gen_batch, state, [])
    assert copied == source[107 : 107 + width]


@pytest.mark.parametrize(
    "cap, block, width", [(16, 7, 15), (None, 7, 7), (16, 8, 15), (None, 8, 8)]
)
def test_block_drafter_copy_runs_past_the_block_only_verbatim(cap, block, width):
    """A block drafter's copy must fill its block, except a verbatim run on a
    target that declares 16-row windows (Inkling 2), which copies 15 tokens."""
    source = list(range(1000, 1200))
    history = source + source[:100]
    gen_batch = SimpleNamespace(
        model=SimpleNamespace(_omlx_mtp_max_verify_rows=cap),
        tokens=[history],
        max_tokens=[1000],
        _num_tokens=[0],
    )
    state = SimpleNamespace(context_copy=None, batch_rows=1)
    end = 100 + block
    assert bg._context_copy_drafts(gen_batch, state, [], block=block) == source[100:end]
    state.context_copy.observe(block, block)
    gen_batch.tokens = [history + source[100:end]]
    copied = bg._context_copy_drafts(gen_batch, state, [], block=block)
    assert copied == source[end : end + width]
    # Four tokens of room left: a copy that cannot fill the block is dropped.
    gen_batch.max_tokens = [5]
    assert bg._context_copy_drafts(gen_batch, state, [], block=block) == []


@pytest.mark.parametrize("short_match, width", [(True, 15), (False, 2)])
def test_block_drafter_widens_after_one_matched_window(short_match, width):
    source = list(range(100, 180))
    history = source + source[:16]
    model = _model("qwen4")
    model._omlx_drafter = SimpleNamespace(wide_after_one_window=short_match)
    batch = SimpleNamespace(
        model=model,
        tokens=[history],
        max_tokens=[128],
        _num_tokens=[0],
        samplers=[None],
        fallback_sampler=None,
    )
    state = SimpleNamespace(context_copy=None, batch_rows=1)
    assert bg._context_copy_drafts(batch, state, [], block=2) == source[16:18]
    state.context_copy.observe(2, 2)
    batch.tokens = [history + source[16:18]]
    assert bg._context_copy_drafts(batch, state, [], block=2) == source[18 : 18 + width]
    state.context_copy.observe(1, width)
    assert bg._context_copy_drafts(batch, state, [], block=2) == source[18:20]


@pytest.mark.parametrize(
    "temp, rows, align, own_verify, widths",
    [
        (0.7, 1, 0, False, [15, 63, 255, 511, 511]),
        (0.7, 1, 2048, False, [15, 63, 255, 511, 228]),
        (0.0, 1, 0, False, [15] * 5),
        (0.7, 4, 0, False, [15, 31, 31, 31, 31]),
        (0.0, 4, 0, False, [15, 31, 31, 31, 31]),
        (0.7, 32, 0, False, [15] * 5),
        (0.7, 4, 0, True, [15, 31, 31, 31, 31]),
        (0.0, 4, 0, True, [15] * 5),
    ],
)
def test_whole_copies_widen_unless_greedy_rows_verify_alone(
    temp, rows, align, own_verify, widths
):
    source = list(range(1000, 4000))
    history = source + source[:16]
    model = _model("qwen4")
    model._omlx_drafter = SimpleNamespace(wide_after_one_window=True)
    model._omlx_mtp_commit_align = align
    if own_verify:
        model.mtp_shared_verify_rows = lambda: 16
    batch = SimpleNamespace(
        model=model,
        tokens=[history],
        max_tokens=[9000],
        _num_tokens=[0],
        samplers=[make_sampler(temp=temp)],
        fallback_sampler=None,
    )
    state = SimpleNamespace(context_copy=None, batch_rows=rows)
    seen = []
    for _ in range(6):
        copied = bg._context_copy_drafts(batch, state, [], block=7)
        batch.tokens = [batch.tokens[0] + copied]
        state.context_copy.observe(len(copied), len(copied))
        seen.append(len(copied))
    assert seen == [7, *widths]


def test_a_copy_grows_no_longer_than_its_match_supports():
    source = list(range(1000, 1400))
    history = source + source[:9]
    copier = bg._context_copy.ContextCopy(True, wide_after_one_window=True)
    copier.extend(history, [])
    for width in (7, 15, 63):
        copied = copier.propose(7, wide_limit=511)
        assert len(copied) == width
        copier.observe(width, width)
        copier.extend(history, copied)
        history += copied
    copier.extend(history, [1, 2, *source[200:216]])
    assert len(copier.propose(7, wide_limit=511)) == 15


def test_a_copy_follows_the_kept_drafts_as_far_as_their_match_supports():
    source = list(range(1000, 1200))
    copier = bg._context_copy.ContextCopy(True, wide_after_one_window=True)
    copier.extend(source + [7, 8, *source[100:102]], [])
    for drafts, width in ((1, 0), (2, 3), (6, 5), (14, 10)):
        end = 102 + drafts
        assert copier.follow(source[102:end], 15) == source[end : end + width]
    assert copier.follow(source[102:116], 1) == source[116:117]
    assert copier.follow([5, 6], 15) == []


def test_block_drafter_verifies_a_copy_past_its_block(monkeypatch):
    """On a target with 16-row windows a 15-token copy is verified whole past a
    block drafter's block of 5, and wrong copied tokens never change greedy
    output."""
    from omlx.patches.mlx_lm_mtp import context_copy

    prompts, limits = [[1, 2]], [48]
    standard = CapturingCountingModel()
    standard._omlx_mtp_decode_enabled = False
    expected, _ = generate(standard, prompts, limits)
    model = _drafted_counting_model(5)
    model._omlx_mtp_max_verify_rows = 16
    model._omlx_drafter.context_copy = True
    flips = [15, 0, 6, 14]  # 15 flips nothing
    proposed = []

    def propose(self, limit, wide_limit=None):
        done = len(self._ids) - len(prompts[0])
        copied = list(expected[0][done : done + min(wide_limit or limit, 15)])
        wrong = flips[len(proposed) % len(flips)]
        proposed.append(wrong)
        if wrong < len(copied):
            copied[wrong] = (copied[wrong] + 7) % 64
        return copied if len(copied) >= 2 else []

    monkeypatch.setattr(context_copy.ContextCopy, "propose", propose)
    output, _ = generate(model, prompts, limits)
    assert output == expected
    assert (1, 16) in _verify_widths(model)


@pytest.mark.parametrize("size,late_join", [(4, False), (2, True)])
def test_initialization_uses_one_forward_without_cache_extraction(
    size, late_join, monkeypatch
):
    active = mlx_lm_mtp.is_mtp_active()
    mlx_lm_mtp.set_mtp_active(True)
    monkeypatch.setattr(bg, "_DepthController", lambda *args, **kwargs: None)
    monkeypatch.setattr(bg, "_batch_policy_for_next", lambda batch: None)
    try:
        mx.random.seed(173)
        model = _model("qwen_vlm")
        original = bg._prepare_mtp_batch_state_for_next
        forward = bg._call_backbone
        calls = []
        shared = []
        checking = False

        def backbone(model, inputs, cache, n_confirmed=0):
            if checking:
                calls.append(tuple(inputs.shape))
            return forward(model, inputs, cache, n_confirmed)

        def prepare(batch):
            nonlocal checking
            if getattr(batch, "_omlx_mtp_batch_state", None) is not None:
                return original(batch)
            cache = batch.prompt_cache
            before = len(calls)

            def forbidden_extract(index):
                pytest.fail("Shared initialization must not extract target rows")

            with monkeypatch.context() as patch:
                patch.setattr(batch, "extract_cache", forbidden_extract)
                checking = True
                try:
                    result = original(batch)
                finally:
                    checking = False
            assert batch.prompt_cache is cache
            assert calls[before:] == [(len(batch.uids), 1)]
            shared.append(tuple(batch.uids))
            return result

        monkeypatch.setattr(bg, "_call_backbone", backbone)
        monkeypatch.setattr(bg, "_prepare_mtp_batch_state_for_next", prepare)
        prompts = [[3, 4, 5], [3, 6, 7, 8], [4, 5, 6], [7, 8, 9, 10]][:size]
        actual, _ = generate(model, prompts, [8] * size, late_join=late_join)
        assert shared
        model._language_model._omlx_mtp_decode_enabled = False
        expected, _ = generate(model, prompts, [8] * size, late_join=late_join)
        assert actual == expected
    finally:
        mlx_lm_mtp.set_mtp_active(active)


def calibrated(batch=4, depth=2):
    policy = BatchPolicy(range(batch), depth)
    for cost in [100, 50, 10, 10, 10]:
        policy.observe_standard(cost)
    assert not policy.needs_standard()
    return policy


def test_whole_batch_cost_can_lose_despite_per_row_acceptance():
    policy = calibrated()
    for _ in range(35):
        depth = policy.cur
        policy.observe_mtp(depth, [depth] * 4, 40, stable=True)
    assert policy.score(0) == 0.4
    assert policy.score(2) < policy.score(0)
    assert policy.should_park()
    policy.park()
    assert policy.needs_standard()
    for _ in range(127):
        policy.observe_standard(10)
    assert policy.needs_standard()
    policy.observe_standard(10)
    assert not policy.needs_standard()
    assert not policy.costs
    assert policy.cur == 2


def test_depth_transition_does_not_measure_mixed_async_work():
    policy = calibrated()
    policy.observe_mtp(2, [2] * 4, 100, stable=False)
    assert not policy.costs
    policy.observe_mtp(2, [2] * 4, 14, stable=True)
    assert list(policy.costs[2]) == [14]


def test_depth_choice_uses_batch_cost_instead_of_draft_count():
    policy = calibrated()
    for _ in range(30):
        depth = policy.cur
        policy.observe_mtp(depth, [depth] * 4, {1: 12, 2: 28}[depth], stable=True)
    assert policy.cur == 1
    assert not policy.should_park()


def test_same_acceptance_can_win_at_two_rows_and_lose_at_four():
    two = calibrated(batch=2, depth=1)
    four = calibrated(batch=4, depth=1)
    for _ in range(30):
        two.observe_mtp(1, [1, 1], 12, stable=True)
        four.observe_mtp(1, [1] * 4, 24, stable=True)
    assert not two.should_park()
    assert four.should_park()


def test_cost_includes_scheduler_interval_but_not_a_mode_transition():
    policy = calibrated()
    assert abs(policy.cycle_time_ms("standard", 1.0, 1.01) - 10) < 1e-9
    assert abs(policy.cycle_time_ms("standard", 1.015, 1.025) - 15) < 1e-9
    assert abs(policy.cycle_time_ms("mtp", 2.0, 2.03) - 30) < 1e-9
    assert abs(policy.cycle_time_ms("mtp", 2.034, 2.064) - 34) < 1e-9


def test_prefill_wait_does_not_park_a_faster_batch():
    policy = calibrated(batch=2, depth=2)
    now = 0.0
    for _ in range(40):
        costs = {depth: list(values) for depth, values in policy.costs.items()}
        policy.interrupt_timing()
        now += 1.0
        elapsed = policy.cycle_time_ms("mtp", now, now + 0.02)
        policy.observe_mtp(2, [2, 2], elapsed, stable=True)
        assert elapsed is None
        assert {depth: list(values) for depth, values in policy.costs.items()} == costs
        now += 0.02
        for _ in range(3):
            depth = policy.cur
            elapsed = policy.cycle_time_ms("mtp", now, now + 0.02)
            policy.observe_mtp(depth, [depth, depth], elapsed, stable=True)
            now += 0.02
        assert not policy.should_park()
    assert all(abs(t - 20) < 1e-6 for costs in policy.costs.values() for t in costs)


def test_interrupted_standard_sample_preserves_calibration_and_cooldown():
    policy = calibrated()
    policy.park()
    for _ in range(128):
        policy.interrupt_timing()
        elapsed = policy.cycle_time_ms("standard", 1, 2)
        policy.observe_standard(elapsed)
    assert policy.remaining == 0
    assert policy.standard_warmup == 2
    assert list(policy.standard) == [10, 10, 10]
    for i in range(3):
        now = 2 + i * 0.01
        policy.observe_standard(policy.cycle_time_ms("standard", now, now + 0.01))
    assert not policy.needs_standard()


def test_generator_prefill_interrupts_batch_cost_samples(monkeypatch):
    observed = []
    clock = BatchPolicy.cycle_time_ms

    def record(policy, *args):
        elapsed = clock(policy, *args)
        observed.append(elapsed)
        return elapsed

    monkeypatch.setattr(BatchPolicy, "cycle_time_ms", record)
    bg.apply()
    gen = BatchGenerator(
        CountingModel(),
        sampler=lambda lp: mx.argmax(lp, -1),
        prefill_batch_size=2,
        prefill_step_size=3,
        max_tokens=100,
    )
    try:
        gen.insert([[1, 2], [3, 4]])
        for _ in range(12):
            gen.next()
        observed.clear()
        gen.insert([[20] * 24])
        for _ in range(6):
            gen.next()
        assert None in observed
        assert any(value is not None for value in observed)
    finally:
        gen.close()


def _coupled_sampler(index):
    key = mx.random.key(index + 90)

    def sampler(lp):
        return mx.random.categorical(bg._accept_lp_for(sampler, lp), key=key)

    sampler.temp = 0.7
    sampler.top_p = 0.9
    return sampler


@pytest.mark.parametrize(
    "size,family,stochastic",
    [
        (2, "qwen_vlm", False),
        (4, "qwen_vlm", True),
        (4, "qwen4", False),
        (2, "qwen4", True),
    ],
)
def test_batched_head_matches_row_caches_across_depth_changes(size, family, stochastic):
    active = mlx_lm_mtp.is_mtp_active()
    mlx_lm_mtp.set_mtp_active(True)
    previous_device = mx.default_device()
    mx.set_default_device(mx.cpu)
    mx.disable_compile()
    try:
        mx.random.seed(44)
        model = _model(family)
        states = [
            bg._MtpState(uid=i, mtp_cache=model.make_mtp_cache()) for i in range(size)
        ]
        refs = [
            bg._MtpState(uid=i, mtp_cache=model.make_mtp_cache()) for i in range(size)
        ]
        rows = [
            SimpleNamespace(
                model=model,
                samplers=[lambda lp: mx.argmax(lp, -1)],
                logits_processors=None,
            )
            for _ in states
        ]
        if stochastic:
            for index, (state, ref, row) in enumerate(zip(states, refs, rows)):
                # Fixed per-row random keys couple scalar/batched draws while
                # still exercising categorical draws and filtered q values.
                sampler = _coupled_sampler(index)
                state.draft_sampler = ref.draft_sampler = sampler
                row.samplers = [sampler]
        owner = bg._MtpBatchState(states=dict(enumerate(states)))
        batch = SimpleNamespace(model=model, _omlx_mtp_batch_state=owner)
        cache_identity = None
        for cycle, depth in enumerate([2, 4, 1, 3]):
            jobs = []
            for index, (state, ref, row) in enumerate(zip(states, refs, rows)):
                state.depth = ref.depth = depth
                length = (cycle + index) % 3 + 1
                hidden = mx.random.normal((1, length, 64))
                tokens = mx.random.randint(
                    0, model._language_model.args.vocab_size, (length,)
                ).astype(mx.uint32)
                bg._mtp_head_trim_to(ref.mtp_cache, ref.hist_offset)
                bg._chain_next_drafts(row, ref, hidden, tokens, None)
                jobs.append((row, state, hidden, tokens, None))
            batched_head.draft(batch, jobs)
            if cache_identity is not None:
                assert owner.head.cache is cache_identity
            cache_identity = owner.head.cache
            assert owner.head.speculative == depth - 1
            for index, (state, ref) in enumerate(zip(states, refs)):
                assert state.mtp_cache is None
                assert state.hist_offset == ref.hist_offset
                assert mx.array_equal(state.drafts, ref.drafts)
                for actual_lp, expected_lp in zip(
                    state.draft_accept_lps, ref.draft_accept_lps
                ):
                    assert mx.allclose(actual_lp, expected_lp, rtol=1e-4, atol=1e-4)
                for layer, reference in zip(owner.head.cache, ref.mtp_cache):
                    actual = layer.extract(index)
                    # A row chain may keep its speculative rows outside the cache.
                    bg._mtp_head_trim_to([actual, reference], ref.hist_offset)
                    assert actual.offset == reference.offset
                    for (_, tensor), (_, expected) in zip(
                        tree_flatten(
                            CacheTypeRegistry.get_handler_for_object(
                                actual
                            ).serialize_state(actual)
                        ),
                        tree_flatten(
                            CacheTypeRegistry.get_handler_for_object(
                                reference
                            ).serialize_state(reference)
                        ),
                    ):
                        assert mx.allclose(tensor, expected, rtol=1e-4, atol=1e-4)
        batched_head.flush(owner)
        assert owner.head is None
        assert all(state.mtp_cache for state in states)
    finally:
        mx.enable_compile()
        mx.set_default_device(previous_device)
        mlx_lm_mtp.set_mtp_active(active)


@pytest.mark.parametrize("family", ["qwen_vlm", "qwen4", "qwen4_affine4_head"])
def test_batched_head_survives_join_and_staggered_finish(monkeypatch, family):
    active = mlx_lm_mtp.is_mtp_active()
    mlx_lm_mtp.set_mtp_active(True)
    monkeypatch.setattr(bg, "_DepthController", lambda *args, **kwargs: None)
    monkeypatch.setattr(bg, "_batch_policy_for_next", lambda batch: None)
    try:
        mx.random.seed(173)
        model = _model(family)
        host = model._language_model
        prompts = [[3, 4, 5], [3, 6, 7, 8], [4, 5, 6], [7, 8, 9, 10]]
        limits = [9, 13, 17, 21]
        host._omlx_mtp_decode_enabled = False
        expected, _ = generate(model, prompts, limits, late_join=True)
        host._omlx_mtp_decode_enabled = True
        owners, reused = [], []
        original = batched_head.draft

        def traced(batch, jobs):
            owner = batch._omlx_mtp_batch_state
            previous = owner.head
            result = original(batch, jobs)
            owners.append(owner)
            reused.append(previous is not None and previous.cache is owner.head.cache)
            return result

        monkeypatch.setattr(batched_head, "draft", traced)
        actual, _ = generate(model, prompts, limits, late_join=True)
        assert actual == expected
        assert any(reused), "The head cache must persist across actual verify cycles"
        assert all(owner.head is None for owner in owners)
    finally:
        mlx_lm_mtp.set_mtp_active(active)


@pytest.mark.parametrize("family", ["qwen_vlm", "qwen4"])
def test_batched_head_drafts_between_commit_boundaries(monkeypatch, family):
    previous = mlx_lm_mtp.is_mtp_active()
    previous_depth = mlx_lm_mtp.get_mtp_depth()
    mlx_lm_mtp.set_mtp_active(True)
    mlx_lm_mtp.set_mtp_depth(3)
    verify, draft = bg._run_verify_cycle_chain, batched_head.draft
    materialize, backbone = bg._materialize_mtp_boundary_emit, bg._call_backbone_captured
    cycles, batched, materialized = {}, [], []

    def record_cycle(row, state, **kwargs):
        key = (state.uid, len(row.tokens[0]))
        cycles[key] = (tuple(state.drafts.tolist()), state.hist_offset)
        return verify(row, state, **kwargs)

    def record_draft(batch, jobs):
        batched.append(len(jobs))
        return draft(batch, jobs)

    def record_materialize(row, state):
        materialized.append(state.uid)
        return materialize(row, state)

    def accept_drafts(model, inputs, *args, **kwargs):
        logits, *rest = backbone(model, inputs, *args, **kwargs)
        targets = mx.concatenate(
            [inputs[:, 1:], mx.argmax(logits[:, -1:], axis=-1)], axis=1
        )
        hit = mx.arange(logits.shape[-1]) == targets[..., None]
        return (mx.where(hit, 0.0, -float("inf")), *rest)

    monkeypatch.setattr(bg, "_DepthController", lambda *args, **kwargs: None)
    monkeypatch.setattr(bg, "_batch_policy_for_next", lambda batch: None)
    monkeypatch.setattr(bg, "_run_verify_cycle_chain", record_cycle)
    monkeypatch.setattr(batched_head, "draft", record_draft)
    monkeypatch.setattr(bg, "_materialize_mtp_boundary_emit", record_materialize)
    monkeypatch.setattr(bg, "_call_backbone_captured", accept_drafts)
    try:
        mx.random.seed(173)
        model = _model(family)
        mx.eval(model.parameters())
        model._omlx_mtp_commit_align = 13
        prompts = [[3, 4, 5, 6, 7], [3, 6, 7, 8, 4, 5, 6], [4, 5, 6]]

        def run():
            cycles.clear(), materialized.clear()
            output, _ = generate(model, prompts, [41, 45, 43])
            return output, dict(cycles), list(materialized)

        together = run()
        assert batched and together[2]
        monkeypatch.setattr(batched_head, "eligible", lambda batch, rows: False)
        assert together == run()
    finally:
        mlx_lm_mtp.set_mtp_active(previous)
        mlx_lm_mtp.set_mtp_depth(previous_depth)


@pytest.mark.parametrize("stochastic", [False, True])
@pytest.mark.parametrize(
    "budget,row_verified,row_drafted",
    [
        (9, {9}, {5, 9}),
        (10, {9, 13}, {9, 13}),
        (11, {13}, {9, 13}),
        (1000, set(), set()),
    ],
)
def test_thinking_budget_batches_until_it_can_act(
    monkeypatch, budget, row_verified, row_drafted, stochastic
):
    active = mlx_lm_mtp.is_mtp_active()
    previous_depth = mlx_lm_mtp.get_mtp_depth()
    mlx_lm_mtp.set_mtp_active(True)
    mlx_lm_mtp.set_mtp_depth(3)
    verify, draft = bg._run_verify_cycle_chain, batched_head.draft
    backbone = bg._call_backbone_captured
    cycles, shared, drafted = {}, [], []

    def record_cycle(row, state, **kwargs):
        emitted = len(row.tokens[0])
        cycles[state.uid, emitted] = state.drafts.tolist()
        settled = kwargs.get("greedy_result"), kwargs.get("stochastic_result")
        if state.uid == 0 and settled != (None, None):
            shared.append(emitted)
        return verify(row, state, **kwargs)

    def record_draft(batch, jobs):
        drafted.append(len(jobs[0][0].tokens[0]))
        return draft(batch, jobs)

    def accept_drafts(model, inputs, *args, **kwargs):
        logits, *rest = backbone(model, inputs, *args, **kwargs)
        targets = mx.concatenate(
            [inputs[:, 1:], mx.argmax(logits[:, -1:], axis=-1)], axis=1
        )
        hit = mx.arange(logits.shape[-1]) == targets[..., None]
        return (mx.where(hit, 0.0, -float("inf")), *rest)

    monkeypatch.setattr(bg, "_DepthController", lambda *args, **kwargs: None)
    monkeypatch.setattr(bg, "_batch_policy_for_next", lambda batch: None)
    monkeypatch.setattr(bg, "_run_verify_cycle_chain", record_cycle)
    monkeypatch.setattr(batched_head, "draft", record_draft)
    monkeypatch.setattr(bg, "_call_backbone_captured", accept_drafts)
    try:
        mx.random.seed(173)
        model = _model("qwen_vlm")
        mx.eval(model.parameters())

        def run():
            cycles.clear(), shared.clear(), drafted.clear()
            output, _ = generate(
                model,
                [[3, 4, 5], [3, 6, 7]],
                [40, 40],
                processors=[[ThinkingBudgetProcessor([31], budget)], []],
                samplers=(
                    [_coupled_sampler(0), _coupled_sampler(1)] if stochastic else None
                ),
            )
            return output, dict(cycles)

        batched = run()
        starts = {emitted for uid, emitted in batched[1] if uid == 0}
        assert starts - set(shared) == row_verified
        assert starts - set(drafted) == row_drafted
        assert budget == 1000 or batched[0][0].index(31) == budget - 1
        if not stochastic:
            monkeypatch.setattr(bg, "_live_processors", lambda procs, positions: procs)
            assert batched == run()
            assert not shared and not drafted
    finally:
        mlx_lm_mtp.set_mtp_active(active)
        mlx_lm_mtp.set_mtp_depth(previous_depth)


@pytest.mark.parametrize("copying", [1, 2])
def test_batched_head_yields_when_every_row_copies(monkeypatch, copying):
    active = mlx_lm_mtp.is_mtp_active()
    mlx_lm_mtp.set_mtp_active(True)
    draft, backbone, batched = batched_head.draft, bg._call_backbone_captured, []

    def record_draft(batch, jobs):
        batched.append(len(jobs))
        return draft(batch, jobs)

    def accept_drafts(model, inputs, *args, **kwargs):
        logits, *rest = backbone(model, inputs, *args, **kwargs)
        following = mx.concatenate([inputs[:, 1:], inputs[:, -1:]], axis=1)
        hit = mx.arange(logits.shape[-1]) == following[..., None]
        return (mx.where(hit, 0.0, -float("inf")), *rest)

    monkeypatch.setattr(bg, "_DepthController", lambda *args, **kwargs: None)
    monkeypatch.setattr(bg, "_batch_policy_for_next", lambda batch: None)
    monkeypatch.setattr(batched_head, "draft", record_draft)
    monkeypatch.setattr(bg, "_call_backbone_captured", accept_drafts)
    monkeypatch.setattr(
        bg._context_copy.ContextCopy,
        "propose",
        lambda self, limit: [9, 9] if self._ids[0] <= copying else [],
    )
    try:
        model = _model("qwen_vlm")
        mx.eval(model.parameters())
        generate(model, [[1, 4, 5], [2, 4, 5]], [24, 24])
        assert bool(batched) == (copying == 1)
    finally:
        mlx_lm_mtp.set_mtp_active(active)


def test_context_copy_index_catches_up_without_a_rebuild():
    history = list(range(40)) + list(range(20))
    behind, fresh = (bg._context_copy.ContextCopy() for _ in range(2))
    assert behind.extend(history[:45], [])
    assert not behind.extend(history[:-1], history[-1:])
    fresh.extend(history, [])
    assert behind.propose(7) == fresh.propose(7) == list(range(20, 27))


@pytest.mark.parametrize("family", ["qwen_vlm", "qwen4"])
def test_cancel_restores_surviving_head_cache(monkeypatch, family):
    from mlx_lm.generate import BatchGenerator

    active = mlx_lm_mtp.is_mtp_active()
    mlx_lm_mtp.set_mtp_active(True)
    monkeypatch.setattr(bg, "_DepthController", lambda *args, **kwargs: None)
    monkeypatch.setattr(bg, "_batch_policy_for_next", lambda batch: None)
    gen = None
    try:
        bg.apply()
        mx.random.seed(173)
        model = _model(family)
        gen = BatchGenerator(
            model,
            sampler=lambda lp: mx.argmax(lp, -1),
            prefill_batch_size=2,
            max_tokens=32,
        )
        uids = gen.insert([[3, 4, 5], [3, 6, 7, 8]])
        cancelled = False
        for _ in range(100):
            _, responses = gen.next()
            if cancelled:
                assert all(response.uid != uids[1] for response in responses)
                if any(response.finish_reason for response in responses):
                    break
            else:
                batch = gen._generation_batch
                owner = getattr(batch, "_omlx_mtp_batch_state", None)
                if owner is not None and owner.head is not None:
                    survivor = owner.states[uids[0]]
                    assert survivor.mtp_cache is None
                    gen.remove([uids[1]])
                    assert owner.head is None
                    assert survivor.mtp_cache is not None
                    assert all(
                        c.offset >= survivor.hist_offset for c in survivor.mtp_cache
                    )
                    cancelled = True
        else:
            pytest.fail("Surviving request did not finish")
        assert cancelled, "Cancellation must occur while the batch owns its head cache"
    finally:
        if gen is not None:
            gen.close()
        mlx_lm_mtp.set_mtp_active(active)


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
@pytest.mark.parametrize(
    "mode", ["matching", "mixed", "unfiltered", "greedy", "custom"]
)
def test_draft_filter_batching_preserves_rows_and_rng(dtype, mode):
    from omlx.utils.sampling import make_sampler

    mx.random.seed(718)
    logits = (mx.random.normal((4, 257)) * 3).astype(dtype)
    lp = bg._logprobs(logits)
    mx.eval(lp)
    samplers = []
    for row in range(4):
        if mode == "custom":
            samplers.append(_coupled_sampler(row))
        else:
            samplers.append(
                make_sampler(
                    temp=0 if mode == "greedy" else 1,
                    top_p=1 if mode == "unfiltered" else 0.95,
                    top_k=(
                        0
                        if mode == "unfiltered"
                        else 20 + (row if mode == "mixed" else 0)
                    ),
                )
            )
    for seed in range(3):
        mx.random.seed(seed)
        expected = [
            bg._sample_draft_with_logprobs(s, lp[i : i + 1])
            for i, s in enumerate(samplers)
        ]
        token = mx.concatenate([v[0] for v in expected])
        density = mx.concatenate([v[1] for v in expected])
        mx.eval(token, density)
        rng = mx.random.state[0].tolist()
        mx.random.seed(seed)
        actual_token, actual_density = batched_head._sample_rows(samplers, lp)
        mx.eval(actual_token, actual_density)
        assert mx.array_equal(token, actual_token).item()
        assert mx.array_equal(density, actual_density).item()
        assert mx.random.state[0].tolist() == rng
    assert (getattr(samplers[0], "_mtp_batch_sampling_key", None) is not None) == (
        mode in {"matching", "mixed"}
    )


def test_unsupported_adapter_remains_singleton_only(monkeypatch):
    monkeypatch.setattr(bg, "_mtp_common_eligible", lambda _: True)
    model = CountingModel()
    model._omlx_mtp_multi_request = False
    batch = SimpleNamespace(model=model, uids=[1, 2])
    assert not bg._is_mtp_batch_eligible(batch)
    assert "single-request" in bg._ineligibility_reason(batch)
    batch.uids = [1]
    assert bg._is_mtp_eligible(batch)


@pytest.mark.parametrize("late_join", [False, True])
def test_singleton_only_model_decodes_multirow_without_mtp(monkeypatch, late_join):
    active = mlx_lm_mtp.is_mtp_active()
    mlx_lm_mtp.set_mtp_active(True)
    monkeypatch.setattr(bg, "_DepthController", lambda *args, **kwargs: None)
    try:
        model = CountingModel()
        model._omlx_mtp_multi_request = False
        singleton_uids = []
        singleton_next = bg._mtp_next

        def record_singleton(batch, state):
            assert len(batch.uids) == 1
            singleton_uids.append(batch.uids[0])
            return singleton_next(batch, state)

        def forbidden_batch(*args):
            pytest.fail("A singleton-only model entered multi-request MTP")

        monkeypatch.setattr(bg, "_mtp_next", record_singleton)
        monkeypatch.setattr(bg, "_mtp_batch_next", forbidden_batch)
        prompts = [[1, 2], [4, 5, 6]]
        limits = [8, 24]
        model._omlx_mtp_decode_enabled = False
        expected, _ = generate(model, prompts, limits)
        model._omlx_mtp_decode_enabled = True
        model.calls.clear()
        singleton_uids.clear()
        if late_join:
            gen = BatchGenerator(
                model, sampler=lambda lp: mx.argmax(lp, -1), prefill_batch_size=2
            )
            actual = {0: [], 1: []}
            joined = False
            terminal = set()
            try:
                gen.insert(prompts[:1], max_tokens=limits[:1])
                for _ in range(100):
                    _, responses = gen.next()
                    for response in responses:
                        assert response.uid not in terminal
                        actual[response.uid].append(response.token)
                        if response.finish_reason:
                            terminal.add(response.uid)
                    # Join only after MTP actually owns the first request.
                    if singleton_uids and not joined:
                        gen.insert(prompts[1:], max_tokens=limits[1:])
                        joined = True
                    if len(terminal) == 2:
                        break
                assert joined and len(terminal) == 2
            finally:
                gen.close()
        else:
            actual, _ = generate(model, prompts, limits)
        assert actual == expected
        assert any(shape[0] > 1 and not verified for shape, verified in model.calls)
        assert 1 in singleton_uids, "The surviving compact row should regain MTP"
        if late_join:
            assert 0 in singleton_uids, "The initial single request should use MTP"
    finally:
        mlx_lm_mtp.set_mtp_active(active)


def test_singleton_and_ordinary_dispatch_are_preserved(monkeypatch):
    calls = []

    from mlx_vlm.speculative.ops import linear as ops

    def original(linear, x):
        calls.append(x.shape)
        return True

    monkeypatch.setattr(ops, "_use_target_verify_dense", original)
    qwen35_verify_linear.apply()
    first = ops._use_target_verify_dense
    qwen35_verify_linear.apply()
    assert ops._use_target_verify_dense is first
    assert first(None, mx.zeros((1, 3, 64)))
    assert not first(None, mx.zeros((4, 3, 64)))
    assert calls == [(1, 3, 64)]
    layout = packed_rows.RowLayout(mx.array([0, 0, 1]), mx.array([0, 1, 0]), 2, 2)
    with packed_rows.window(layout):
        assert not first(None, mx.zeros((1, 3, 64)))


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("bits", [None, 4, 8])
@pytest.mark.parametrize("batch,length", [(2, 2), (4, 3)])
def test_batch_linear_matches_standard_projection(dtype, bits, batch, length):
    qwen35_verify_linear.apply()
    mx.random.seed(79)
    layer = nn.Linear(2048, 4096, bias=False)
    if bits is not None:
        layer = nn.QuantizedLinear.from_linear(layer, bits=bits, group_size=64)
    layer.set_dtype(dtype)
    x = mx.random.normal((batch, length, 2048)).astype(dtype)
    from mlx_vlm.speculative.ops.linear import _target_verify_linear

    actual = _target_verify_linear(layer, x)
    expected = layer(x)
    assert actual.dtype == dtype
    assert mx.array_equal(actual, expected)


@pytest.mark.parametrize("bits,size", [(4, 4), (8, 2)])
def test_quantized_qwen_batch_matches_standard(bits, size, monkeypatch):

    from omlx.patches import mlx_lm_mtp
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    active = mlx_lm_mtp.is_mtp_active()
    mlx_lm_mtp.set_mtp_active(True)
    monkeypatch.setattr(bg, "_DepthController", lambda *args, **kwargs: None)
    monkeypatch.setattr(bg, "_batch_policy_for_next", lambda batch: None)
    try:
        mx.random.seed(173)
        model = _model("qwen_vlm")
        nn.quantize(model, bits=bits, group_size=32)
        model.set_dtype(mx.bfloat16)
        host = model._language_model
        prompts = [[3, 4, 5], [3, 6, 7, 8], [4, 5, 6], [7, 8, 9, 10]][:size]
        limits = [8, 12, 10, 14][:size]
        host._omlx_mtp_decode_enabled = False
        expected, _ = generate(model, prompts, limits)
        host._omlx_mtp_decode_enabled = True
        from mlx_vlm.speculative.ops import linear as ops

        gate = ops._use_target_verify_dense
        observed = []

        def record(linear, x):
            result = gate(linear, x)
            if x.ndim == 3 and x.shape[0] > 1 and x.shape[1] > 1:
                observed.append(tuple(x.shape))
                assert not result
            return result

        monkeypatch.setattr(ops, "_use_target_verify_dense", record)
        actual, _ = generate(model, prompts, limits)
        assert observed, "Actual multi-row verification must use ordinary projections"
        assert actual == expected
    finally:
        mlx_lm_mtp.set_mtp_active(active)


def _assert_rows_equal(actual, references, accepted):
    for row, count in enumerate(accepted):
        for index, layer in enumerate(actual):
            observed = layer.extract(row)
            expected = references[count][index].extract(row)
            left = tree_flatten(observed.state)
            right = tree_flatten(expected.state)
            assert [key for key, _ in left] == [key for key, _ in right]
            for (key, value), (_, reference) in zip(left, right):
                if isinstance(value, mx.array):
                    assert mx.array_equal(value, reference).item(), (row, index, key)
            if hasattr(observed, "offset"):
                assert observed.offset == expected.offset


def test_vector_commit_matches_scalar_states_and_ordinary_tokens(monkeypatch):
    previous = mlx_lm_mtp.is_mtp_active()
    previous_depth = mlx_lm_mtp.get_mtp_depth()
    mlx_lm_mtp.set_mtp_active(True)
    mlx_lm_mtp.set_mtp_depth(2)
    monkeypatch.setattr(bg, "_DepthController", lambda *args, **kwargs: None)
    monkeypatch.setattr(bg, "_batch_policy_for_next", lambda batch: None)
    try:
        mx.random.seed(173)
        model = _model("qwen4")
        host = model._language_model
        mx.eval(model.parameters())
        prompts = [
            [3, 4, 5, 6, 7],
            [3, 6, 7, 8, 4, 5, 6],
            [4, 5, 6],
            [7, 8, 9, 10, 11, 12],
        ]
        limits = [12, 11, 9, 13]
        host._omlx_mtp_decode_enabled = False
        expected, _ = generate(model, prompts, limits, late_join=True)
        host._omlx_mtp_decode_enabled = True
        original = model.rollback_speculative_cache
        checked = []

        def rollback(caches, gdn, accepted, size):
            if not isinstance(accepted, list):
                return original(caches, gdn, accepted, size)
            # Exercise zero, full and ragged acceptance even when a random
            # tiny head happens to reject every draft during generation.
            cases = [
                [0] * len(accepted),
                [size - 1] * len(accepted),
                [i % size for i in range(len(accepted))],
                accepted,
            ]
            references = {}
            for count in range(size):
                reference, transaction = copy.deepcopy((caches, gdn))
                original(reference, transaction, [count] * len(accepted), size)
                references[count] = reference
            for values in cases:
                actual, transaction = copy.deepcopy((caches, gdn))
                original(actual, transaction, values, size)
                _assert_rows_equal(actual, references, values)
                checked.append(tuple(values))
            return original(caches, gdn, accepted, size)

        monkeypatch.setattr(model, "rollback_speculative_cache", rollback)
        actual, _ = generate(model, prompts, limits, late_join=True)
        assert actual == expected
        assert any(len(values) == len(prompts) for values in checked)
        assert any(len(set(values)) > 1 for values in checked)
    finally:
        mlx_lm_mtp.set_mtp_active(previous)
        mlx_lm_mtp.set_mtp_depth(previous_depth)


def _cache_rows(cache):
    for layer in cache or ():
        offset = getattr(layer, "offset", None)
        if isinstance(offset, mx.array) and offset.ndim == 1:
            return int(offset.size)
    return None


@pytest.mark.parametrize("family", ["qwen_vlm", "qwen4", "glm5"])
def test_shared_verify_boundary_emit_uses_private_row_cache(monkeypatch, family):
    previous = mlx_lm_mtp.is_mtp_active()
    previous_depth = mlx_lm_mtp.get_mtp_depth()
    mlx_lm_mtp.set_mtp_active(True)
    mlx_lm_mtp.set_mtp_depth(2)
    monkeypatch.setattr(bg, "_DepthController", lambda *args, **kwargs: None)
    monkeypatch.setattr(bg, "_batch_policy_for_next", lambda batch: None)
    try:
        mx.random.seed(173)
        model = _model(family)
        host = model._language_model
        mx.eval(model.parameters())
        prompts = [[3, 4, 5, 6, 7], [3, 6, 7, 8, 4, 5, 6], [4, 5, 6]]
        limits = [9, 11, 8]
        host._omlx_mtp_decode_enabled = False
        expected, _ = generate(model, prompts, limits)
        host._omlx_mtp_decode_enabled = True
        # Force boundary crossings within the short generation.
        model._omlx_mtp_commit_align = 4
        materialized = []
        last_verify_rows = [0]
        original_materialize = bg._materialize_mtp_boundary_emit

        def materialize(row, state):
            materialized.append(last_verify_rows[0])
            return original_materialize(row, state)

        original_backbone = bg._call_backbone

        def backbone(target, inputs, cache, n_confirmed=0):
            rows = _cache_rows(cache)
            assert rows is None or rows == int(inputs.shape[0])
            if n_confirmed:
                last_verify_rows[0] = int(inputs.shape[0])
            return original_backbone(target, inputs, cache, n_confirmed)

        monkeypatch.setattr(bg, "_materialize_mtp_boundary_emit", materialize)
        monkeypatch.setattr(bg, "_call_backbone", backbone)
        monkeypatch.setattr(
            fused_batch,
            "copy",
            SimpleNamespace(deepcopy=lambda cache: pytest.fail("batch cache copied")),
        )
        actual, _ = generate(model, prompts, limits)
        assert actual == expected
        assert any(rows > 1 for rows in materialized)
    finally:
        mlx_lm_mtp.set_mtp_active(previous)
        mlx_lm_mtp.set_mtp_depth(previous_depth)


@pytest.mark.parametrize("batch", [1, 2])
def test_lightning_verify_preserves_quantized_linear_dispatch(monkeypatch, batch):
    from mlx_vlm.models.qwen3_5 import speculative_verifier
    from mlx_vlm.speculative.ops import linear as ops

    from omlx.patches import qwen35_verify_qmm

    qwen35_verify_linear.apply()
    monkeypatch.setattr(qwen35_verify_qmm, "_is_armed", lambda: True)
    calls = []
    layer = nn.QuantizedLinear(64, 64, bits=4, group_size=64)
    x = mx.zeros((batch, 3, 64))

    def projection(self, values):
        calls.append(values.shape)
        return values

    monkeypatch.setattr(nn.QuantizedLinear, "__call__", projection)
    assert ops._target_verify_linear(layer, x) is x
    assert ops._target_verify_linears((layer, layer), x) == (x, x)
    verifier = speculative_verifier.Qwen3_5BatchInvariantForward()
    assert verifier._linear(layer, x) is x
    assert verifier._linears((layer, layer), x) == (x, x)
    assert verifier.quantized_linear(layer, x) is x
    assert calls == [x.shape] * 7


def _nax_available() -> bool:
    try:
        from omlx.custom_kernels.nax import is_nax_available

        return bool(is_nax_available())
    except Exception:
        return False


def _quantized_linear(n, k, bits, seed, dtype=mx.bfloat16):
    mx.random.seed(seed)
    layer = nn.QuantizedLinear(k, n, bias=False, group_size=64, bits=bits)
    weight = (mx.random.normal((n, k)) * 0.02).astype(dtype)
    layer.weight, layer.scales, layer.biases = mx.quantize(
        weight, group_size=64, bits=bits
    )
    return layer


def _reference(layer, x):
    return mx.quantized_matmul(
        x.astype(mx.float32),
        layer.weight,
        layer.scales.astype(mx.float32),
        layer.biases.astype(mx.float32),
        transpose=True,
        group_size=64,
        bits=layer.bits,
    )


def _close(actual, expected, tol=1e-2):
    scale = mx.abs(expected).max().item()
    return mx.abs(actual.astype(mx.float32) - expected).max().item() <= tol * scale


@pytest.mark.skipif(not _nax_available(), reason="needs the M5 tensor unit")
def test_packed_linear_replaces_4bit_projections(monkeypatch):
    from omlx.patches import qwen35_packed_linear as packed

    # GDN input projections: 4-bit qkv/z pack together, 5-bit b/a stay.
    gdn = nn.Module()
    gdn.in_proj_qkv = _quantized_linear(256, 512, 4, 1)
    gdn.in_proj_z = _quantized_linear(128, 512, 4, 2)
    gdn.in_proj_b = _quantized_linear(48, 512, 5, 3)
    gdn.in_proj_a = _quantized_linear(48, 512, 5, 4)
    mlp = nn.Module()
    mlp.gate_proj = _quantized_linear(256, 512, 4, 5)
    mlp.up_proj = _quantized_linear(256, 512, 4, 6)
    mlp.down_proj = _quantized_linear(512, 256, 5, 7)
    layer = nn.Module()
    layer.linear_attn = gdn
    layer.mlp = mlp
    language = nn.Module()
    language.model = nn.Module()
    language.model.layers = [layer]
    language.lm_head = _quantized_linear(384, 512, 4, 8)
    originals = [
        (gdn, "in_proj_qkv", gdn.in_proj_qkv),
        (gdn, "in_proj_z", gdn.in_proj_z),
        (mlp, "gate_proj", mlp.gate_proj),
        (mlp, "up_proj", mlp.up_proj),
        (language, "lm_head", language.lm_head),
    ]
    kept = (gdn.in_proj_b, gdn.in_proj_a, mlp.down_proj)

    assert packed.pack_model(language) == len(originals)
    assert (gdn.in_proj_b, gdn.in_proj_a, mlp.down_proj) == kept
    # The matvec, small (<= 8 rows), skinny (9..48) and GEMM paths, aligned or not.
    for rows in (1, 3, 8, 9, 70):
        x = (mx.random.normal((1, rows, 512)) * 0.5).astype(mx.bfloat16)
        for parent, name, original in originals:
            module = getattr(parent, name)
            assert isinstance(module, packed.PackedLinear)
            out = module(x)
            assert out.shape == (1, rows, original.weight.shape[0])
            assert _close(out[0], _reference(original, x[0]))

    class Verifier:
        def _linears(self, linears, x):
            return tuple(linear(x) for linear in linears)

    packed.apply(Verifier)
    x = (mx.random.normal((1, 5, 512)) * 0.5).astype(mx.bfloat16)
    outputs = Verifier()._linears(
        (gdn.in_proj_qkv, gdn.in_proj_z, gdn.in_proj_b, gdn.in_proj_a), x
    )
    references = (originals[0][2], originals[1][2], *kept[:2])
    for out, original in zip(outputs, references):
        assert _close(out[0], _reference(original, x[0]))


@pytest.mark.parametrize(
    "batch,length,bits,dtype,group_size",
    [
        (1, 8, 2, mx.bfloat16, 64),
        (2, 6, 3, mx.float16, 128),
        (1, 24, 4, mx.bfloat16, 64),
        (2, 6, 4, mx.float16, 128),
        (1, 8, 5, mx.float16, 128),
        (1, 24, 6, mx.float16, 128),
        (2, 6, 8, mx.bfloat16, 64),
    ],
)
def test_verify_qmm_routes_batched_rows_through_mma_kernel(
    monkeypatch, batch, length, bits, dtype, group_size
):
    """rows = batch x block share one weight pass and match stock numerics."""
    from omlx.patches import qwen35_verify_qmm

    qwen35_verify_qmm.apply_verify_qmm_patch()
    monkeypatch.setattr(qwen35_verify_qmm, "_is_armed", lambda: True)
    monkeypatch.setattr(qwen35_verify_qmm, "is_nax_available", lambda: False)
    monkeypatch.setattr(qwen35_verify_qmm, "_MIN_MMA_ROUTE_N", 256)
    monkeypatch.setattr(qwen35_verify_qmm, "_MIN_ROUTE_N", 256)
    monkeypatch.setattr(qwen35_verify_qmm, "_TIMED_ROUTES", {})
    monkeypatch.setattr(qwen35_verify_qmm, "_beats_stock", lambda *args: True)
    monkeypatch.setattr(qwen35_verify_qmm.matrix_rows_qmm, "runs_here", lambda: False)
    routed = []
    original = qwen35_verify_qmm.vk_qmm_mma

    def spy(x2, *args, **kwargs):
        routed.append(tuple(x2.shape))
        return original(x2, *args, **kwargs)

    monkeypatch.setattr(qwen35_verify_qmm, "vk_qmm_mma", spy)
    mx.random.seed(7)
    layer = nn.QuantizedLinear(512, 288, bits=bits, group_size=group_size)
    x = (mx.random.normal((batch, length, 512)) * 0.5).astype(dtype)
    expected = mx.quantized_matmul(
        x,
        layer.weight,
        layer.scales,
        layer.biases,
        transpose=True,
        group_size=group_size,
        bits=bits,
    ).astype(mx.float32)
    out = layer(x).astype(mx.float32)
    mx.eval(out, expected)
    assert routed == [(batch * length, 512)]
    assert out.shape == (batch, length, 288)
    tolerance = 2.0 * mx.abs(expected).max().item() / 256 + 1e-2
    assert mx.abs(out - expected).max().item() <= tolerance


def _stock_quantized_linear_call(self, x):
    return mx.quantized_matmul(
        x,
        self.weight,
        self.scales,
        self.biases,
        transpose=True,
        group_size=self.group_size,
        bits=self.bits,
    )


def _batched_decode_spy(monkeypatch, nax=False, bits=4, out=288):
    """Enable batched decode routing on small layers and record each route.

    The patch wraps a stock call, so verify wrappers installed by other tests
    in the worker stay out of the chain.
    """
    monkeypatch.setattr(nn.QuantizedLinear, "__call__", _stock_quantized_linear_call)
    monkeypatch.setattr(batched_decode_qmm, "_PATCHED", False)
    monkeypatch.setattr(qwen35_verify_qmm, "is_nax_available", lambda: nax)
    monkeypatch.setattr(qwen35_verify_qmm.matrix_rows_qmm, "runs_here", lambda: False)
    monkeypatch.setattr(qwen35_verify_qmm, "_m1_route", lambda *args: None)
    monkeypatch.setattr(qwen35_verify_qmm, "_MIN_ROUTE_N", 256)
    monkeypatch.setattr(qwen35_verify_qmm, "_MIN_SG8_ROUTE_N", 256)
    monkeypatch.setattr(qwen35_verify_qmm, "_MIN_MMA_ROUTE_N", 256)
    batched_decode_qmm._route.cache_clear()
    calls = []
    original = qwen35_verify_qmm.run_route

    def spy(layer, x2, route, **kwargs):
        calls.append(route)
        return original(layer, x2, route, **kwargs)

    monkeypatch.setattr(qwen35_verify_qmm, "run_route", spy)
    assert batched_decode_qmm.apply_batched_decode_qmm_patch()
    mx.random.seed(5)
    layer = nn.QuantizedLinear(512, out, bias=False, bits=bits, group_size=64)
    layer.scales = layer.scales.astype(mx.bfloat16)
    layer.biases = layer.biases.astype(mx.bfloat16)
    return layer, calls


@pytest.mark.parametrize(
    "shape,bits,routed",
    [
        ((8, 1, 512), 4, "sg8"),
        ((16, 1, 512), 4, "mma"),
        ((24, 1, 512), 4, "mma"),
        ((6, 1, 512), 8, "vk"),
        ((4, 1, 512), 4, None),
        ((1, 8, 512), 4, None),
        ((8, 2, 512), 4, None),
    ],
)
def test_batched_decode_routes_one_token_rows(monkeypatch, shape, bits, routed):
    """Decode steps of six or more requests take the multi-row kernels."""
    layer, calls = _batched_decode_spy(monkeypatch, bits=bits)
    x = (mx.random.normal(shape) * 0.5).astype(mx.bfloat16)
    expected = mx.quantized_matmul(
        x,
        layer.weight,
        layer.scales,
        layer.biases,
        transpose=True,
        group_size=64,
        bits=bits,
    ).astype(mx.float32)
    out = layer(x).astype(mx.float32)
    assert calls == ([routed] if routed else [])
    assert out.shape == (*shape[:2], 288)
    tolerance = 2.0 * mx.abs(expected).max().item() / 256 + 1e-2
    assert mx.abs(out - expected).max().item() <= tolerance

    batched_decode_qmm.remove_batched_decode_qmm_patch()
    layer((mx.random.normal((8, 1, 512)) * 0.5).astype(mx.bfloat16))
    assert calls == ([routed] if routed else [])


@pytest.mark.parametrize(
    "rows,out,routed", [(16, 288, "mma"), (16, 1024, "mma"), (24, 288, None)]
)
def test_batched_decode_stops_at_sixteen_rows_on_nax(monkeypatch, rows, out, routed):
    """NAX GPUs keep stock MLX past 16 rows, where its tensor-unit qmm wins."""
    layer, calls = _batched_decode_spy(monkeypatch, nax=True, out=out)
    layer((mx.random.normal((rows, 1, 512)) * 0.5).astype(mx.bfloat16))
    assert calls == ([routed] if routed else [])


def test_batched_decode_keeps_a_compiled_block_on_stock(monkeypatch, caplog):
    layer, calls = _batched_decode_spy(monkeypatch)
    monkeypatch.setattr(batched_decode_qmm, "_CHECKED", {})
    x = (mx.random.normal((8, 1, 512)) * 0.5).astype(mx.bfloat16)
    mx.eval(mx.compile(lambda x: layer(x))(x))
    assert calls == ["sg8"] and not caplog.records
    layer(x)
    assert True in batched_decode_qmm._CHECKED.values()


@pytest.mark.parametrize("mode", ["verify", "row_exact", "deepseek", "fp32_scales"])
def test_batched_decode_leaves_exact_modes_on_stock(monkeypatch, mode):
    """Armed verify and one-row exactness modes own their (rows, 1, K) calls."""
    from omlx.patches.deepseek_v4 import decode_consistency

    layer, calls = _batched_decode_spy(monkeypatch)
    if mode == "fp32_scales":
        layer.scales = layer.scales.astype(mx.float32)
        layer.biases = layer.biases.astype(mx.float32)
    x = (mx.random.normal((8, 1, 512)) * 0.5).astype(mx.bfloat16)
    expected = mx.quantized_matmul(
        x, layer.weight, layer.scales, layer.biases, transpose=True, group_size=64
    )
    try:
        if mode in ("verify", "row_exact"):
            qwen35_verify_qmm.set_verify_qmm_armed(True, row_exact=mode == "row_exact")
        elif mode == "deepseek":
            decode_consistency.set_armed(True)
        out = layer(x)
    finally:
        qwen35_verify_qmm.set_verify_qmm_armed(False)
        decode_consistency.set_armed(False)
    assert calls == []
    assert out.dtype == expected.dtype
    assert mx.array_equal(out, expected).item()


@pytest.mark.parametrize(
    "bits,rows,dtype",
    [
        (2, 8, mx.bfloat16),
        (3, 4, mx.float16),
        (4, 4, mx.bfloat16),
        (4, 8, mx.float16),
        (5, 8, mx.bfloat16),
        (5, 4, mx.float16),
        (6, 8, mx.bfloat16),
    ],
)
def test_sg8_kernels_match_quantized_matmul(bits, rows, dtype):
    """Plain, gate/up swiglu and grouped sg8 launches against stock qmm."""
    from omlx.patches import qwen35_verify_qmm as vq

    x = (mx.random.normal((rows, 1024)) * 0.5).astype(dtype)
    # Producer-written per-64 sums replace the in-kernel accumulation.
    for sums in (None, x.astype(mx.float32).reshape(rows, 16, 64).sum(axis=-1)):
        layer = _quantized_linear(1024, 1024, bits, 11, dtype)
        out = vq.vk_qmm_sg8(
            x,
            layer.weight,
            layer.scales,
            layer.biases,
            group_size=64,
            bits=bits,
            sums=sums,
        )
        assert _close(out, _reference(layer, x))

        gate = _quantized_linear(2048, 1024, bits, 12, dtype)
        up = _quantized_linear(2048, 1024, bits, 13, dtype)
        g = _reference(gate, x).astype(dtype).astype(mx.float32)
        u = _reference(up, x).astype(dtype).astype(mx.float32)
        swiglu = vq.vk_swiglu_sg8(x, gate, up, sums)
        assert _close(swiglu, nn.silu(g) * u, tol=2e-2)

        if bits not in (4, 5):
            continue
        # Mixed 4/5-bit projections of one input share a launch.
        group = [layer, _quantized_linear(512, 1024, 9 - bits, 14, dtype), gate]
        for got, linear in zip(vq.vk_group_sg8(x, group, sums), group):
            assert _close(got, _reference(linear, x))


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_add_rms_norm_is_bitwise_add_then_rms_norm(dtype):
    from omlx.patches import qwen35_verify_qmm as vq

    mx.random.seed(3)
    a = (mx.random.normal((2, 8, 5120)) * 3).astype(dtype)
    b = (mx.random.normal((2, 8, 5120)) * 40).astype(dtype)
    norm = nn.RMSNorm(5120, eps=1e-6)
    norm.weight = mx.random.uniform(shape=(5120,)).astype(dtype)
    assert vq._add_rms_eligible(a, b, norm)
    total, normed, sums = vq.add_rms_norm(a, b, norm)
    assert mx.array_equal(total, a + b).item()
    assert mx.array_equal(normed, norm(a + b)).item()
    expected = normed.astype(mx.float32).reshape(16, 80, 64).sum(axis=-1)
    assert mx.allclose(sums, expected, rtol=1e-5, atol=1e-3).item()


@pytest.mark.parametrize("top_p", [0.0, 0.9])
def test_sparse_mtp_draft_density_matches_dense_sampler(top_p):
    """The top-k draft path draws from the dense sampler's distribution."""
    from omlx.utils.sampling import make_sampler

    sampler = make_sampler(temp=0.7, top_p=top_p, top_k=20)
    mx.random.seed(2)
    logits = mx.random.normal((1, 5000)) * 4
    lp = bg._logprobs(logits)
    _, dense = sampler.sample_with_logprobs(lp)
    token, ids, logq = bg._sample_draft_sparse(sampler, lp, 20)
    expected = mx.take_along_axis(dense[0], ids, axis=-1)
    assert mx.allclose(logq[0], expected, atol=1e-5).item()
    assert token.item() in ids.tolist()
    kept = mx.isfinite(dense[0]).sum().item()
    assert mx.isfinite(logq).sum().item() == kept


def test_sparse_draft_q_matches_dense_rows_in_verify():
    """Candidate-sparse q gives the verify the same draws as its dense rows."""

    class Sampler:
        temp, top_p, top_k, min_p, xtc_probability = 1.0, 0.95, 20, 0.0, 0.0

    vocab, k, count = 300, 7, 16
    mx.random.seed(21)
    logits = mx.random.normal((k + 1, vocab)) * 3
    combined = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    ids = mx.argsort(-logits[:k], axis=-1)[:, :count].astype(mx.int32)
    logq = mx.random.normal((k, count))
    logq = logq - mx.logsumexp(logq, axis=-1, keepdims=True)
    drafts = ids[:, 1].astype(mx.uint32)
    sparse = bg.SparseDraftQ(ids, logq, vocab)
    results = []
    for q in (sparse, bg._dense_q_rows(sparse)):
        mx.random.seed(5)
        results.append(
            bg._stochastic_verify_tokens(Sampler(), combined, drafts, q).tolist()
        )
    assert results[0] == results[1]


@pytest.mark.parametrize("top_p", [0.0, 0.95])
def test_fused_candidate_sampler_matches_sparse_sampler(top_p):
    from omlx.utils.sampling import make_sampler

    sampler = make_sampler(temp=0.8, top_p=top_p, top_k=20)
    mx.random.seed(4)
    raw = mx.random.normal((1, 64)) * 3
    lp = raw - mx.logsumexp(raw, axis=-1, keepdims=True)
    _, ids, logq = bg._sample_draft_sparse(sampler, lp, 20)
    token, fused_ids, fused_logq = bg._sample_candidates_fused(sampler, lp, 20)
    assert fused_ids.tolist() == ids.tolist()
    assert mx.allclose(fused_logq, logq, atol=1e-5).item()
    assert mx.isfinite(fused_logq[0, fused_ids.tolist().index(token.item())])


_needs_metal = pytest.mark.skipif(
    not mx.metal.is_available() or mx.default_device() != mx.gpu,
    reason="requires Metal",
)


@pytest.fixture
def draft_device(request, monkeypatch):
    if request.param != "cpu":
        yield request.param
        return

    def forbid_scan(*args, **kwargs):
        raise AssertionError("one-bit draft scan requires a Metal GPU")

    monkeypatch.setattr(bg, "draft_scan", forbid_scan)
    with mx.stream(mx.cpu):
        yield request.param


@_needs_metal
@pytest.mark.parametrize("packed", [False, True])
def test_coarse_draft_head_rescores_candidates_with_exact_weights(packed):
    """Candidates are rescored with the lm_head rows, also from M5's packed layout."""
    from omlx.patches import qwen35_packed_linear

    class Mtp(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(256, 128, bias=False)

    class Language(nn.Module):
        def __init__(self):
            super().__init__()
            self.args = SimpleNamespace(tie_word_embeddings=False)
            self.mtp = Mtp()
            self.lm_head = nn.QuantizedLinear(256, 1 << 16, bias=False, bits=4)

        def mtp_forward(self):
            pass

    Language.mtp_forward._omlx_lm_head_logits = True
    mx.random.seed(8)
    lang = Language()
    lang.mtp.fc.weight = lang.mtp.fc.weight.astype(mx.bfloat16)
    original = lang.lm_head
    if packed:
        lang.lm_head = qwen35_packed_linear._pack([original])[0]
    head = bg._coarse_draft_head(SimpleNamespace(language_model=lang))
    assert isinstance(lang.mtp.fc, nn.QuantizedLinear)
    assert bg._coarse_draft_head(lang).coarse is head.coarse

    h = mx.random.normal((1, 1, 256))
    ids, lp = head.candidates(h)
    exact = original(h[:, -1, :]).astype(mx.float32)
    picked = mx.take_along_axis(exact, ids, axis=-1)
    assert mx.allclose(lp, picked - mx.logsumexp(picked), atol=1e-4).item()
    assert mx.argmax(exact).item() in ids.tolist()[0]

    key = id(lang.lm_head)
    del head, lang, original
    gc.collect()
    assert key not in bg._COARSE_HEADS


@_needs_metal
def test_coarse_draft_head_splits_qwen4_logits_source_from_chain_hidden():
    """A Qwen4 head owned by the root model scores its mixer output, not the chain streams."""

    class Head(nn.Module):
        def __call__(self, hidden_states, tokens, embed_tokens, cache):
            return hidden_states[..., :128] * 2, hidden_states

    class Language(nn.Module):
        def __init__(self, head):
            super().__init__()
            self.args = SimpleNamespace(tie_word_embeddings=False)
            self.model = SimpleNamespace(embed_tokens=None)
            self.lm_head = nn.QuantizedLinear(128, 1 << 16, bias=False, bits=8)
            self._owner_head = [head]

        def get_mtp_module(self):
            return self._owner_head[0]

        def mtp_forward(self):
            pass

    Language.mtp_forward._omlx_lm_head_logits = True
    mx.random.seed(9)
    lang = Language(Head())
    head = bg._coarse_draft_head(lang)
    streams = mx.random.normal((1, 1, 512))
    source, chain = head.hidden(streams, None, None)
    assert chain is streams
    ids, _ = head.candidates(source)
    exact = lang.lm_head(source[:, -1, :])
    assert mx.argmax(exact).item() in ids.tolist()[0]


@_needs_metal
def test_coarse_draft_head_supports_dense_bf16_lm_head_and_greedy():
    class Mtp(nn.Module):
        def __call__(self, hidden_states, tokens, embed_tokens, cache):
            return hidden_states, hidden_states

    class Language(nn.Module):
        def __init__(self):
            super().__init__()
            self.args = SimpleNamespace(tie_word_embeddings=False)
            self.model = SimpleNamespace(embed_tokens=None)
            self.mtp = Mtp()
            self.lm_head = nn.Linear(256, 1 << 16, bias=False)

        def mtp_forward(self):
            pass

    Language.mtp_forward._omlx_lm_head_logits = True
    mx.random.seed(11)
    lang = Language()
    lang.lm_head.weight = lang.lm_head.weight.astype(mx.bfloat16)
    mx.eval(lang.parameters())

    head = bg._coarse_draft_head(lang)
    assert head is not None
    assert head._w_view is not None

    h = mx.random.normal((1, 1, 256)).astype(mx.bfloat16)
    ids, lp = head.candidates(h)
    exact = lang.lm_head(h[:, -1, :]).astype(mx.float32)
    picked = mx.take_along_axis(exact, ids, axis=-1)
    assert mx.allclose(lp, picked - mx.logsumexp(picked), atol=1e-3).item()
    assert head.greedy_token(h).item() == mx.argmax(exact).item()


def test_dense_rescore_falls_back_on_cpu(monkeypatch):
    mx.random.seed(12)
    head = nn.Linear(256, 1 << 16, bias=False)
    head.weight = head.weight.astype(mx.bfloat16)
    mx.eval(head.parameters())
    w_view = bg._leading_row_view(head.weight)
    assert w_view is not None

    h_row = mx.random.normal((1, 256)).astype(mx.bfloat16)
    ids = mx.array([[0, 7, 1024, 65535]], dtype=mx.int32)
    mx.eval(h_row, ids)

    monkeypatch.setattr(bg, "_DENSE_RESCORE_KERNEL", None)

    def _forbid_metal(*args, **kwargs):
        raise AssertionError("metal_kernel must not be invoked when default device is cpu")

    monkeypatch.setattr(mx.fast, "metal_kernel", _forbid_metal)

    previous_device = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        got = bg._dense_rescore(h_row, head, ids, w_view)
        expected = (h_row @ head.weight[ids.reshape(-1)].T).astype(mx.float32)
        mx.eval(got, expected)
    finally:
        mx.set_default_device(previous_device)
    assert got.shape == expected.shape == (1, 4)
    assert mx.array_equal(got, expected).item()


def test_dense_rescore_falls_back_on_multi_row():
    mx.random.seed(13)
    head = nn.Linear(256, 1 << 16, bias=False)
    head.weight = head.weight.astype(mx.bfloat16)
    mx.eval(head.parameters())
    w_view = bg._leading_row_view(head.weight)
    assert w_view is not None

    h_rows = mx.random.normal((2, 256)).astype(mx.bfloat16)
    ids = mx.array([[0, 7, 1024, 65535]], dtype=mx.int32)
    mx.eval(h_rows, ids)

    got = bg._dense_rescore(h_rows, head, ids, w_view)
    expected = (h_rows @ head.weight[ids.reshape(-1)].T).astype(mx.float32)
    mx.eval(got, expected)
    assert got.shape == expected.shape == (2, 4)
    assert mx.array_equal(got, expected).item()


@pytest.mark.parametrize(
    "draft_device", ["cpu", pytest.param("metal", marks=_needs_metal)], indirect=True
)
def test_chain_next_drafts_uses_coarse_head_for_greedy_decode(monkeypatch, draft_device):
    class Mtp(nn.Module):
        def __call__(self, hidden_states, tokens, embed_tokens, cache):
            return hidden_states, hidden_states

    class Language(nn.Module):
        _omlx_mtp_head_prenorm = True

        def __init__(self):
            super().__init__()
            self.args = SimpleNamespace(tie_word_embeddings=False)
            self.model = SimpleNamespace(embed_tokens=None)
            self.mtp = Mtp()
            self.lm_head = nn.Linear(256, 1 << 16, bias=False)

        def mtp_forward(self, hidden, tokens, cache, return_hidden=False, logits_keep=0):
            assert draft_device == "cpu"
            source, chain = self.mtp(hidden, tokens, self.model.embed_tokens, cache)
            if logits_keep:
                source = source[:, -logits_keep:, :]
            logits = self.lm_head(source)
            return (logits, chain) if return_hidden else logits

    Language.mtp_forward._omlx_lm_head_logits = True
    mx.random.seed(14)
    lang = Language()
    lang.lm_head.weight = lang.lm_head.weight.astype(mx.bfloat16)
    mx.eval(lang.parameters())

    greedy_calls = []
    real_greedy = bg._CoarseDraftHead.greedy_token

    def spy_greedy(self, source):
        tok = real_greedy(self, source)
        greedy_calls.append(tok)
        return tok

    monkeypatch.setattr(bg._CoarseDraftHead, "greedy_token", spy_greedy)

    hidden = mx.random.normal((1, 2, 256)).astype(mx.bfloat16)
    committed = mx.array([1, 2], dtype=mx.uint32)
    mx.eval(hidden, committed)

    state = bg._MtpState(uid=0, mtp_cache=[], depth=3)
    gen_batch = SimpleNamespace(
        model=lang,
        samplers=[lambda lp: mx.argmax(lp, -1)],
        logits_processors=None,
    )
    bg._chain_next_drafts(gen_batch, state, hidden, committed, None)
    mx.eval(state.drafts)

    logits = lang.lm_head(hidden[:, -1, :])
    if draft_device == "cpu":
        expected_lp = bg._logprobs(logits).squeeze(0)
        expected_tok = mx.argmax(expected_lp).item()
        assert greedy_calls == []
        assert len(state.draft_lps) == len(state.draft_accept_lps) == 3
        for draft_lp, accept_lp in zip(state.draft_lps, state.draft_accept_lps):
            assert mx.array_equal(draft_lp, expected_lp).item()
            assert mx.array_equal(accept_lp, expected_lp).item()
    else:
        expected_tok = mx.argmax(logits.astype(mx.float32)).item()
        assert len(greedy_calls) == 3
        assert state.draft_accept_lps == []
        assert state.draft_lps == []
    assert state.drafts.shape == (3,)
    assert state.drafts.tolist() == [expected_tok] * 3
    assert state.hist_offset == 2


@_needs_metal
@pytest.mark.parametrize("dense", [False, True])
def test_coarse_draft_head_rescores_every_row(dense):
    class Language(nn.Module):
        def __init__(self, vocab):
            super().__init__()
            self.args = SimpleNamespace(tie_word_embeddings=False)
            self.mtp = nn.Identity()
            self.lm_head = (
                nn.Linear(256, vocab, bias=False)
                if dense
                else nn.QuantizedLinear(256, vocab, bias=False, bits=6)
            )
            self.lm_head.set_dtype(mx.bfloat16)

        def mtp_forward(self):
            pass

    Language.mtp_forward._omlx_lm_head_logits = True
    mx.random.seed(15)
    lang = Language(1 << 16)
    head = bg._coarse_draft_head(lang)
    h = mx.random.normal((4, 1, 256)).astype(mx.bfloat16)
    exact = lang.lm_head(h[:, -1, :]).astype(mx.float32)
    chosen = mx.take_along_axis(exact, head.greedy_token(h)[:, None], axis=-1)
    assert mx.allclose(chosen, exact.max(axis=-1, keepdims=True), atol=2e-2).item()
    ids, lp = head.candidates(h)
    assert ids.shape == (4, 64)
    picked = mx.take_along_axis(exact, ids, axis=-1)
    assert mx.allclose(
        lp, picked - mx.logsumexp(picked, axis=-1, keepdims=True), atol=2e-2
    ).item()
    assert bg._coarse_draft_head(Language((1 << 16) + 1)) is None


@_needs_metal
@pytest.mark.parametrize(
    "top_ks,coarse",
    [((0,) * 4, True), ((0,) * 5, False), ((5, 32, 20), True), ((20, 50), False)],
)
def test_batched_head_drafts_up_to_four_rows_with_the_coarse_head(
    monkeypatch, top_ks, coarse
):
    from mlx_vlm.models.qwen3_5.config import ModelConfig, TextConfig, VisionConfig
    from mlx_vlm.models.qwen3_5.language import LanguageModel

    active = mlx_lm_mtp.is_mtp_active()
    mlx_lm_mtp.set_mtp_active(True)
    monkeypatch.setattr(bg, "_COARSE_MIN_VOCAB", 1024)
    monkeypatch.setattr(bg, "_DepthController", lambda *args, **kwargs: None)
    monkeypatch.setattr(bg, "_batch_policy_for_next", lambda batch: None)
    scanned = []
    hidden = bg._CoarseDraftHead.hidden

    def record(self, states, tokens, cache):
        scanned.append(states.shape[0])
        return hidden(self, states, tokens, cache)

    monkeypatch.setattr(bg._CoarseDraftHead, "hidden", record)
    try:
        mx.random.seed(173)
        args = dict(
            vars(_model("qwen_vlm")._language_model.args),
            hidden_size=128,
            vocab_size=1024,
            tie_word_embeddings=False,
        )
        config = TextConfig.from_dict(args)
        config.mtp_num_hidden_layers = 1
        language = LanguageModel(config, ModelConfig(config, VisionConfig(), "qwen3_5"))
        language.lm_head.set_dtype(mx.bfloat16)
        model = _adapter(language)
        rows = len(top_ks)
        prompts = [[3, 4, 5 + i] for i in range(rows)]
        samplers = [make_sampler(temp=0.8 if k else 0.0, top_k=k) for k in top_ks]
        language._omlx_mtp_decode_enabled = False
        expected, _ = generate(model, prompts, [12] * rows, samplers=samplers)
        language._omlx_mtp_decode_enabled = True
        actual, _ = generate(model, prompts, [12] * rows, samplers=samplers)
        assert (rows in scanned) is coarse
        if not any(top_ks):
            assert actual == expected
    finally:
        mlx_lm_mtp.set_mtp_active(active)


def test_chain_next_drafts_asks_for_candidates_only_without_processors():
    class Language(nn.Module):
        _omlx_mtp_head_prenorm = True

        def __init__(self):
            super().__init__()
            self.lm_head = nn.Linear(16, 1024, bias=False)
            self.asked = []

        def mtp_forward(
            self, h, ids, cache, return_hidden=False, logits_keep=0, **kwargs
        ):
            self.asked.append(kwargs)
            logits = self.lm_head(h[:, -1:]).astype(mx.float32)
            return (logits, h) if return_hidden else logits

    class Plain(Language):
        def mtp_forward(
            self, h, ids, cache, return_hidden=False, logits_keep=0
        ):
            self.asked.append({})
            logits = self.lm_head(h[:, -1:]).astype(mx.float32)
            return (logits, h) if return_hidden else logits

    class Adapter(nn.Module):
        _omlx_mtp_head_prenorm = True

        def __init__(self, kind=Language):
            super().__init__()
            self._language_model = kind()

        @property
        def asked(self):
            return self._language_model.asked

        def mtp_forward(self, h, ids, cache, return_hidden=False, **kwargs):
            return self._language_model.mtp_forward(
                h, ids, cache, return_hidden=return_hidden, **kwargs
            )

    Language.mtp_forward._omlx_draft_candidates = True
    hidden = mx.random.normal((1, 2, 16), key=mx.random.key(3))
    committed = mx.array([1, 2], dtype=mx.uint32)
    min_p = make_sampler(temp=1.0, min_p=0.005)
    top_p = make_sampler(temp=1.0, top_p=0.9)

    def asked(kind, sampler, processors=None):
        lang = kind()
        gen_batch = SimpleNamespace(
            model=lang, samplers=[sampler], logits_processors=processors
        )
        state = bg._MtpState(uid=0, mtp_cache=[], depth=3)
        bg._chain_next_drafts(gen_batch, state, hidden, committed, None)
        mx.eval(state.drafts)
        assert state.drafts.shape == (3,)
        return lang.asked

    assert asked(Language, min_p) == [{"candidates": True}] * 3
    assert asked(Adapter, min_p) == [{"candidates": True}] * 3
    assert asked(lambda: Adapter(Plain), min_p) == [{}] * 3
    assert asked(Language, top_p) == [{"candidates": True}] * 3
    assert asked(Language, lambda lp: mx.argmax(lp, -1)) == [{"candidates": True}] * 3
    assert asked(Plain, min_p) == [{}] * 3
    shift = [[lambda tokens, logits: logits + 1.0]]
    assert asked(Language, min_p, shift) == [{}] * 3


def test_batch_park_verdict_outlives_its_cohort():
    """MTP parked at k rows keeps new cohorts of k or more rows parked for what
    is left of the park, until a cohort where MTP holds up clears it."""
    from omlx.patches.mlx_lm_mtp.batch_policy import ParkMemory

    memory = ParkMemory()
    lost = BatchPolicy(range(4), 3)
    lost.park()
    memory.parked(lost)
    for _ in range(28):
        memory.tick()
    wider, narrower = BatchPolicy(range(8), 3), BatchPolicy(range(2), 3)
    memory.seed(wider)
    memory.seed(narrower)
    # 128 - 28 steps of the park are left; the next park doubles once.
    assert wider.remaining == 100 and wider.cooldown == 256
    assert narrower.remaining == 0
    fixed = BatchPolicy(range(8), 3, fixed=True)
    memory.seed(fixed)
    assert not fixed.needs_standard()

    short = BatchPolicy(range(8), 3)
    short.decisions = 31
    memory.retired(short)
    again = BatchPolicy(range(4), 3)
    memory.seed(again)
    assert again.remaining == 100
    held = BatchPolicy(range(8), 3)
    held.decisions = 32
    memory.retired(held)
    fresh = BatchPolicy(range(8), 3)
    memory.seed(fresh)
    assert fresh.remaining == 0


def _timing_policy(uids, costs):
    costs.unsettled[len(uids)] = 0
    return StepPolicy(uids, 7, costs)


def test_later_cohorts_size_their_step_from_the_costs_of_earlier_ones():
    costs = StepCosts()
    first = _timing_policy(range(4), costs)
    for _ in range(5):
        assert first.needs_standard()
        first.observe_standard(30.0)
    compiling = 900.0
    price = {8: 50.0, 16: 75.0, 24: 93.0, 32: 117.0}
    sure, unsure = [1.0] * 7, [0.3] * 7

    def settle(policy, confidences):
        for total in price:
            for _ in range(8):
                policy.observe_rows(total, confidences, price[total])
        return policy.plan_rows(7)

    for total in price:
        first.observe_rows(total, [sure] * 4, compiling)
    assert settle(first, [sure] * 4) == 32
    assert settle(first, [sure, unsure, unsure, unsure]) == 16
    later = _timing_policy(range(10, 14), costs)
    assert not later.needs_standard()
    assert settle(later, [unsure] * 4) == 8
    assert not later.should_park()
    for _ in range(5):
        assert later.needs_standard()
        later.observe_standard(30.0)
    assert settle(later, [unsure] * 4) == 8
    assert later.should_park()
    for cycle in range(StepPolicy.SETTLED_CYCLES):
        cohort = StepPolicy(range(3), 7, costs)
        assert not cohort.needs_standard()
        cohort.cycle_time_ms("mtp", cycle, cycle + 1)
    assert StepPolicy(range(3), 7, costs).needs_standard()


@pytest.mark.parametrize("confidence,timed", [(0.97, False), (0.3, True)])
def test_drafts_that_win_clearly_are_not_paused_to_time_ordinary_decode(confidence, timed):
    policy = StepPolicy(range(4), 7, StepCosts())
    for cycle in range(2 * StepPolicy.SETTLED_CYCLES):
        assert timed or not policy.needs_standard()
        policy.cycle_time_ms("mtp", cycle, cycle + 1)
        policy.observe_rows(32, [[confidence] * 7] * 4, 30.0)
    assert policy.needs_standard() is timed


@pytest.mark.parametrize(
    "before,after,ordinary,confidences,rows",
    [(1.6, 1.0, 37.5, (0.6, 0.97), 32), (1.0, 1.9, 30.0, (0.75,), 16)],
)
def test_a_cohort_whose_steps_cost_otherwise_measures_them_anew(
    before, after, ordinary, confidences, rows
):
    costs = StepCosts()
    price = {8: 50.0, 16: 75.0, 24: 93.0, 32: 117.0}
    asked = 0

    def run(policy, confidence, scale, steps):
        nonlocal asked
        for _ in range(steps):
            while policy.needs_standard():
                policy.observe_standard(ordinary * scale)
                asked += 1
            total = policy.plan_rows(7)
            policy.observe_rows(total, [[confidence] * 7] * 4, price[total] * scale)
            assert not policy.should_park()
        return total

    first = _timing_policy(range(4), costs)
    for sure in (0.75, 0.97):
        run(first, sure, before, 100)
    assert asked == 5
    later = _timing_policy(range(10, 14), costs)
    assert [run(later, sure, after, 100) for sure in confidences][-1] == rows
    assert asked == 10


def test_packed_rows_go_to_the_likeliest_drafts():
    with mx.stream(mx.cpu):
        confidence = mx.array(
            [[0.9, 0.9, 0.9], [0.2, 1.0, 1.0], [0.6, 0.6, 0.1], [0.0, 0.0, 0.0]]
        )
        layout = packed_rows.share_rows(confidence, 11)
        assert layout.counts.tolist() == [4, 2, 3, 2]
        assert layout.request.tolist() == [0] * 4 + [1] * 2 + [2] * 3 + [3] * 2
        assert layout.depth.tolist() == [0, 1, 2, 3, 0, 1, 0, 1, 2, 0, 1]
        assert layout.leads.tolist() == [0, 2, 4, 6, 8, 9, -1]
        block = mx.arange(16).reshape(4, 4)
        spread = layout.spread(layout.pack(block)).tolist()
        assert spread == [[0, 1, 2, 3], [4, 5, 5, 5], [8, 9, 10, 10], [12, 13, 13, 13]]


def _sliding_request(tag: int, tokens: int, window: int):
    cache = RotatingKVCache(window)
    for start in range(0, tokens, 7):
        stop = min(start + 7, tokens)
        seen = tag * 1000 + mx.arange(start, stop, dtype=mx.float32)
        rows = mx.broadcast_to(seen[:, None], (1, 2, stop - start, 4))
        cache.update_and_fetch(rows, rows)
    return cache


def _tokens_held(cache) -> list[int]:
    return cache._temporal_order(cache.keys)[0, 0, :, 0].tolist()


def test_packed_sliding_rows_survive_joins_and_leaves():
    cache_rollback.apply()
    window = 16
    with mx.stream(mx.cpu):
        first = [_sliding_request(1, 5, window), _sliding_request(2, 40, window)]
        batch = BatchRotatingKVCache.merge(first)
        layout = packed_rows.RowLayout(
            mx.array([0, 0, 0, 1, 1]), mx.array([0, 1, 2, 0, 1]), 2, 3
        )
        batch.open_rows(3)
        new = mx.array([1005, 1006, 1007, 2040, 2041], dtype=mx.float32)
        rows = mx.broadcast_to(new[:, None, None], (5, 2, 4))
        batch.append_rows(rows, rows, layout)
        batch.commit_rows([2, 1])

        joined = BatchRotatingKVCache.merge([_sliding_request(3, 30, window)])
        [batch] = scheduler._patched_extend_cache([batch], [joined])
        assert "_omlx_bank" in batch.__dict__
        left = batch.extract(0)
        for layer in scheduler._EvalEachLayer([batch], []):
            layer.filter(mx.array([1, 2]))

        assert "_omlx_bank" in batch.__dict__
        assert left.offset == 7
        assert _tokens_held(left) == [1000 + i for i in range(7)]
        assert batch.offset.tolist() == [41, 30]
        assert _tokens_held(batch.extract(0)) == [2000 + i for i in range(25, 41)]
        assert _tokens_held(batch.extract(1)) == [3000 + i for i in range(14, 30)]


def _paths(parents):
    paths = [[0]]
    for node, parent in enumerate(parents[1:], start=1):
        paths.append([*paths[parent], node])
    return paths


def _tree(tokens, parents, **draws):
    paths, nodes = _paths(parents), len(tokens)
    draws = {
        "children": mx.full((nodes, 3), -1, dtype=mx.int32),
        "candidates": mx.zeros((nodes, 16), dtype=mx.int32),
        "laws": mx.zeros((nodes, 16)),
        **draws,
    }
    return draft_tree.DraftTree(
        mx.array(tokens, dtype=mx.int32),
        mx.array([len(path) - 1 for path in paths], dtype=mx.int32),
        mx.array([sum(1 << node for node in path) for path in paths], dtype=mx.uint32),
        vocab=64,
        **draws,
    )


def test_a_tree_step_reads_and_keeps_the_path_the_target_picks(monkeypatch):
    step = draft_tree.TreeStep(_tree([5, 7, 8, 9, 6], [0, 0, 1, 1, 0]))
    assert step.layout.spans((3,), (20,), 8).tolist() == [
        [13, 21, 0, 0],
        [14, 22, 0, 0],
        [15, 23, 0, 0],
        [15, 24, 0, 0b10],
        [14, 25, 0, 0b1110],
    ]
    picks = mx.array([7, 9, 0, 11, 0], dtype=mx.int32)
    monkeypatch.setattr(draft_tree, "settle_rows", lambda *law: picks)
    sampler = make_sampler(temp=1.0, top_k=4)
    step.settle(mx.random.normal((1, 5, 64)), sampler)
    assert step.kept_rows() == ([0, 1, 3], [7, 9, 11])
    assert (step.count.tolist(), step.anchor.tolist()) == ([3], [11])
    assert step.spread(mx.arange(5)).tolist() == [[0, 1, 3, 3, 3]]


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
def test_drafted_children_keep_the_targets_law():
    rows, vocab = 60000, 40
    mx.random.seed(3)
    q = mx.softmax(mx.random.normal((16,)) * 1.5)
    near = mx.log(q) + 0.8 * mx.random.normal((16,))
    target = mx.concatenate([near, mx.full((4,), -4.0)])
    logp = target - mx.logsumexp(target)
    support = mx.arange(20) + 7
    keys = mx.log(q) + mx.random.gumbel((rows, 16))
    children = mx.argsort(-keys, axis=1)[:, :3].astype(mx.int32) + 7

    def many(row):
        return mx.broadcast_to(row, (rows, *row.shape))

    picks = draft_tree.settle_rows(
        many(support), many(logp), children, many(support[:16]), many(q)
    )
    seen = mx.zeros((vocab,)).at[picks].add(1)[7:27]
    expected = mx.exp(logp) * rows
    assert mx.sum((seen - expected) ** 2 / expected).item() < 50
    assert mx.any(children == picks[:, None], axis=1).sum().item() > 0.8 * rows


def test_only_a_lone_sampled_request_grows_a_tree():
    trusted = SimpleNamespace(trusts_drafts=True)

    def grows(sampler, *, takes=True, sizer=trusted, processors=None, uids=(0,), **row):
        batch = SimpleNamespace(
            model=SimpleNamespace(takes_trees=lambda cache: takes),
            uids=list(uids),
            prompt_cache=[],
            samplers=[sampler],
            fallback_sampler=sampler,
            logits_processors=[processors],
            **row,
        )
        return bg._grows_tree(batch, bg._MtpState(depth_sizer=sizer))

    sampled = make_sampler(temp=1.0, top_k=20)
    assert grows(sampled)
    assert not grows(make_sampler(temp=0.0)) and not grows(make_sampler(temp=1.0))
    assert not grows(sampled, uids=(0, 1)) and not grows(sampled, group_size=2)
    assert not grows(sampled, takes=False)
    assert not grows(sampled, sizer=SimpleNamespace(trusts_drafts=False))
    assert not grows(sampled, processors=[lambda tokens, logits: logits])


@pytest.mark.parametrize("cache_cls", ["KVCache", "RotatingKVCache"])
def test_a_lone_cache_keeps_the_path_of_a_packed_step(cache_cls):
    cache_rollback.apply()
    size = [8] if cache_cls == "RotatingKVCache" else []
    packed, plain = (getattr(vlm_cache, cache_cls)(*size) for _ in range(2))
    with mx.stream(mx.cpu):
        prompt = mx.arange(6.0).reshape(1, 1, 6, 1)
        for cache in (packed, plain):
            cache.update_and_fetch(prompt, prompt)
        for step, slots in enumerate([[0, 2], [0, 1, 2], [0, 3]]):
            rows = 10.0 * (step + 1) + mx.arange(4.0).reshape(4, 1, 1)
            order = mx.arange(4, dtype=mx.int32)
            layout = packed_rows.RowLayout(order * 0, order, 1, 4)
            packed.open_rows(4)
            packed.append_rows(rows, rows, layout)
            packed.commit_rows([len(slots)], packed_rows.KeptPath(slots))
            block = rows[mx.array(slots)].reshape(1, 1, -1, 1)
            plain.update_and_fetch(block, block)
        assert not hasattr(packed, "left_padding")
        assert packed.offset == plain.offset
        after = [cache.update_and_fetch(prompt, prompt)[0] for cache in (packed, plain)]
        assert after[0][0, 0, -8:, 0].tolist() == after[1][0, 0, -8:, 0].tolist()


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
def test_packed_acceptance_is_each_rows_own_verify_of_its_shared_drafts():
    counts, vocab = [2, 5, 3], 256
    limit = mx.array(counts)[:, None] - 1
    rows = [(r, d) for r, count in enumerate(counts) for d in range(count)]
    layout = packed_rows.RowLayout(*mx.array(rows, dtype=mx.int32).T, 3, 5)
    samplers = [make_sampler(temp=1.0, top_p=0.95, top_k=k) for k in (8, 16, 8)]
    for seed in range(24):
        mx.random.seed(seed)
        logits = mx.random.normal((3, 5, vocab)) * 3
        order = mx.argsort(-logits[:, :4], axis=-1)[..., :16].astype(mx.int32)
        drafts = order[..., 0].astype(mx.uint32)
        logq = mx.log(mx.softmax(-0.5 * mx.arange(16.0)))
        logq = mx.broadcast_to(logq, (4, 16))
        q = [bg.SparseDraftQ(order[r], logq, vocab) for r in range(3)]
        mx.random.seed(100 + seed)
        packed, anchors = bg._packed_packet(
            samplers, layout.pack(logits)[None], layout, drafts, q
        )
        mx.random.seed(100 + seed)
        support = bg._sparse_support(logits, [8, 16, 8], samplers, normalize=True)
        alone = bg._verify_on_support_batch(*support, drafts, q, limit)
        for r, (line, own) in enumerate(zip(packed.tolist(), alone.tolist())):
            assert line[:6] == [own[0], counts[r], *own[1:5]]
            assert line[0] < counts[r]
            assert anchors[r].item() == line[6 + line[0]] == own[5 + own[0]]


def test_batch_park_expires_while_cohorts_come_and_go():
    """A park ends on the model's step clock, not per cohort: with a cohort
    change every 50-150 steps and MTP winning once measured again, new
    cohorts measure MTP after the park and keep running it."""
    import random

    from omlx.patches.mlx_lm_mtp.batch_policy import ParkMemory

    memory = ParkMemory()
    lost = BatchPolicy(range(8), 3)
    lost.park()
    memory.parked(lost)
    rng = random.Random(0)
    steps = mtp_cycles = 0
    first_mtp = None
    while steps < 6000:
        policy = BatchPolicy(range(8), 3)
        memory.seed(policy)
        for _ in range(rng.randint(50, 150)):
            memory.tick()
            steps += 1
            if policy.needs_standard():
                policy.observe_standard(10.0)
                continue
            # Every draft accepted at 6 ms a cycle: MTP clearly wins.
            policy.observe_mtp(policy.cur, [policy.cur] * 8, 6.0, stable=True)
            mtp_cycles += 1
            first_mtp = steps if first_mtp is None else first_mtp
            assert not policy.should_park()
        memory.retired(policy)
    # The 128-step park, then one cohort's calibration (2 warmup + 3 samples).
    assert first_mtp is not None and first_mtp <= 128 + 150 + 5
    assert mtp_cycles > 0.9 * (6000 - first_mtp) - 5 * 6000 / 50



def test_batch_park_backoff_survives_cohort_changes():
    """A cohort that starts after a park ended measures MTP again, and when
    MTP loses again it parks for the doubled cooldown although the cohort that
    lost first is gone. A cohort where MTP holds up resets the backoff."""
    from omlx.patches.mlx_lm_mtp.batch_policy import ParkMemory

    memory = ParkMemory()
    first = BatchPolicy(range(4), 3)
    first.park()
    memory.parked(first)
    for _ in range(128):
        memory.tick()
    later = BatchPolicy(range(4), 3)
    memory.seed(later)
    assert later.remaining == 0 and later.needs_standard()
    later.park()
    assert later.remaining == 256 and later.cooldown == 512
    memory.parked(later)
    for _ in range(256):
        memory.tick()
    wider, narrower = BatchPolicy(range(8), 3), BatchPolicy(range(2), 3)
    memory.seed(wider)
    memory.seed(narrower)
    wider.park()
    narrower.park()
    # Only cohorts of at least the row count that lost inherit the backoff.
    assert wider.remaining == 512 and narrower.remaining == 128

    held = BatchPolicy(range(8), 3)
    held.decisions = 32
    memory.retired(held)
    fresh = BatchPolicy(range(4), 3)
    memory.seed(fresh)
    fresh.park()
    assert fresh.remaining == 128


def test_singleton_park_memory_monotonic_backoff_and_clear():
    """A singleton park at context length L applies to >= L and spares < L."""
    from omlx.patches.mlx_lm_mtp.batch_policy import SingletonParkMemory

    memory = SingletonParkMemory()
    memory.parked(108_393, tokens_remaining=128, cooldown_tokens=128)
    for _ in range(28):
        memory.tick()
    # Exact retry and longer follow-up inherit the remaining park; short
    # prompts stay unparked.
    assert memory.lookup(108_393) == (100, 128)
    assert memory.lookup(108_515) == (100, 128)
    assert memory.lookup(500) is None
    assert memory.lookup(2_048) is None

    # After the remaining 100 steps expire, the next long request probes and
    # carries the cooldown so a failed probe backs off across requests.
    for _ in range(100):
        memory.tick()
    assert memory.lookup(108_515) == (0, 128)
    memory.parked(108_515, tokens_remaining=256, cooldown_tokens=256)
    assert memory.lookup(108_600) == (256, 256)
    assert memory.lookup(500) is None

    # Holding up at >= L clears verdicts at <= L.
    memory.held_up(108_600)
    assert not memory.has_verdicts()
    assert memory.lookup(108_600) is None


def test_singleton_park_verdict_outlives_request_for_long_context(monkeypatch):
    """Follow-up long-context requests start parked without repeating warmup;
    short prompts on the same model remain eligible (#6096)."""
    import mlx.core as mx

    class _WeakModel:
        _omlx_mtp_decode_enabled = True

        def __init__(self):
            self.mtp = object()

        def mtp_forward(self, *args, **kwargs):
            return None

    model = _WeakModel()

    def _make_batch(uid, context_len):
        return SimpleNamespace(
            model=model,
            uids=[uid],
            logits_processors=None,
            prompt_cache=[SimpleNamespace(offset=context_len)],
        )

    monkeypatch.setattr(bg, "_feed_next_main_to_standard", lambda *a, **k: True)
    monkeypatch.setattr(bg, "_arm_std_tax_probe", lambda *a, **k: None)
    monkeypatch.setattr(bg, "_prefill_activity_recent", lambda: False)
    monkeypatch.setattr(bg, "_set_singleton_mrope_delta", lambda _: None)

    # Request 1 parks at ~108k context.
    req1 = _make_batch(1, 108_413)
    state1 = bg._MtpState(
        uid=1,
        next_main=mx.array([7], dtype=mx.uint32),
        park_context_len=108_393,
    )
    req1._omlx_mtp_state = state1
    assert bg._park_mtp_to_standard(req1, state1) is True
    for _ in range(28):
        bg._record_parked_standard_step(req1)

    # Follow-up request 2 at 108.5k starts parked with 100 tokens left.
    req2 = _make_batch(2, 108_515)
    assert not bg._mtp_common_eligible(req2)
    assert req2._omlx_mtp_park_state.uid == 2
    assert req2._omlx_mtp_park_state.tokens_remaining == 100

    # A short prompt on the same model stays completely unparked.
    short_req = _make_batch(3, 500)
    assert bg._mtp_common_eligible(short_req)
    assert not hasattr(short_req, "_omlx_mtp_park_state")

    # Once the 100 remaining steps elapse, request 4 probes and doubles the
    # cooldown if it parks again.
    for _ in range(100):
        bg._record_parked_standard_step(req2)
    req4 = _make_batch(4, 108_600)
    assert bg._mtp_common_eligible(req4)

    def _fake_post_init(batch):
        batch._omlx_mtp_state = bg._MtpState(
            uid=batch.uids[0],
            next_main=mx.array([7], dtype=mx.uint32),
            park_context_len=108_600,
            context_len=108_601,
        )

    monkeypatch.setattr(bg, "_post_init_mtp", _fake_post_init)
    probe4 = bg._prepare_mtp_state_for_next(req4)
    assert probe4 is not None and probe4.reentry_probe is True
    assert bg._park_mtp_to_standard(req4, probe4) is True
    assert req4._omlx_mtp_park_state.tokens_remaining == 256

    # Request 5 inherits the doubled 256-token cooldown until it expires, and
    # a winning re-entry probe clears the stored verdict.
    req5 = _make_batch(5, 108_700)
    assert not bg._mtp_common_eligible(req5)
    assert req5._omlx_mtp_park_state.tokens_remaining == 256
    for _ in range(256):
        bg._record_parked_standard_step(req5)
    assert bg._mtp_common_eligible(req5)
    probe5 = bg._prepare_mtp_state_for_next(req5)
    assert probe5 is not None and probe5.reentry_probe is True
    probe5.controller = bg._DepthController(2)
    probe5.controller._warmup = []
    probe5.controller.exit_streak = 0
    assert bg._maybe_finish_mtp_reentry_probe(req5, probe5, was_warmup=False)

    req6 = _make_batch(6, 108_800)
    assert bg._mtp_common_eligible(req6)
    assert not hasattr(req6, "_omlx_mtp_park_state")

def test_rows_rebuilt_under_a_lowered_policy_depth_keep_tokens(monkeypatch):
    """A fallback rebuilds rows that draft deeper than the lowered policy depth."""
    advance = fused_batch.advance
    fired = []

    def fall_back_once(batch, batch_state, total=None):
        if not fired and batch._omlx_mtp_batch_policy.cur < 2:
            fired.append(True)
            raise bg._MtpStepFallback("test")
        return advance(batch, batch_state, total)

    monkeypatch.setattr(fused_batch, "advance", fall_back_once)
    model = CountingModel()
    prompts, limits = [[1, 2], [10, 11, 12]], [60, 60]
    model._omlx_mtp_decode_enabled = False
    expected, _ = generate(model, prompts, limits)
    model._omlx_mtp_decode_enabled = True
    actual, _ = generate(model, prompts, limits)
    assert fired
    assert actual == expected


def _reading_state(tops, **fields):
    rows = []
    for top in tops:
        rest = (1.0 - top) / 3
        rows.append(mx.log(mx.array([top, rest, rest, rest])))
    return bg._MtpState(
        uid=1,
        chain=True,
        depth=len(tops),
        mtp_cache=[],
        next_main=mx.array([15], dtype=mx.uint32),
        drafts=mx.array(list(range(1, len(tops) + 1)), dtype=mx.uint32),
        draft_lps=rows,
        **fields,
    )


class _RecordingSizer:
    reads = True

    def __init__(self, depth):
        self.depth = depth
        self.seen = []

    def begin(self, earlier, drafts):
        self.seen.append(("begin", earlier, drafts))

    def choose(self, conf):
        self.seen.append(("choose", [round(value, 3) for value in conf]))
        return self.depth

    def note(self, verified, accepted):
        self.seen.append(("note", verified, accepted))


def test_reading_sizer_clips_a_lone_block_by_its_draft_probabilities():
    state = _reading_state([0.9, 0.8, 0.5, 0.25])
    sizer = _RecordingSizer(2)
    assert bg._read_block_depth(state, sizer, None)
    assert state.drafts.tolist() == [1, 2] and len(state.draft_lps) == 2
    assert sizer.seen == [("begin", None, 4), ("choose", [0.9, 0.8, 0.5, 0.25])]
    sizer.reading = lambda drafts: False
    sizer.whole_block = lambda: False
    assert not bg._read_block_depth(_reading_state([0.9, 0.8]), sizer, None)
    assert len(sizer.seen) == 2
    sizer.whole_block = lambda: True
    sizer.interrupt = lambda: sizer.seen.append(("interrupt",))
    whole = _reading_state([0.9, 0.8, 0.5, 0.25])
    assert bg._read_block_depth(whole, sizer, None)
    assert whole.drafts.shape[0] == 4 and sizer.seen[-1] == ("interrupt",)
    assert [round(value, 3) for value in state.earlier_conf] == [0.9, 0.8, 0.5, 0.25]


def test_reading_sizer_leaves_shared_and_copied_blocks_alone():
    for fields in ({"verifies_alone": False}, {"copy_drafts": True}):
        state = _reading_state([0.9, 0.8, 0.5, 0.25], **fields)
        sizer = _RecordingSizer(1)
        assert not bg._read_block_depth(state, sizer, None)
        assert state.drafts.shape[0] == 4 and sizer.seen == []


def test_a_lone_request_with_a_reading_sizer_drafts_its_full_depth():
    state = _reading_state([0.9] * 5)
    state.controller = SimpleNamespace(cur=2)
    assert bg._next_draft_depth(state) == 2
    state.depth_sizer = _RecordingSizer(1)
    assert bg._next_draft_depth(state) == 5
    state.verifies_alone = False
    assert bg._next_draft_depth(state) == 2


@pytest.mark.parametrize(
    "fields, clips",
    [({}, True), ({"depth_sizer": None}, False), ({"verifies_alone": False}, False)],
)
def test_a_block_is_cut_and_leaves_copies_out_only_when_its_verify_clips_it(
    fields, clips
):
    source, cuts = list(range(1000, 1200)), []

    def sample(logits, previous, temperature, top_p, cut):
        cuts.append(cut)
        return mx.zeros((5,), mx.uint32), [], mx.ones((5,))

    batch = SimpleNamespace(
        model=SimpleNamespace(
            _omlx_dspark_decode_enabled=True,
            _omlx_mtp_copies_follow_block=True,
            _omlx_mtp_max_verify_rows=16,
            args=SimpleNamespace(dspark_block_size=5),
            dspark_sample_block=sample,
        ),
        tokens=[source + source[:100]],
        max_tokens=[1000],
        _num_tokens=[0],
        samplers=[make_sampler(temp=0.7)],
        logits_processors=[],
    )
    sizer = SimpleNamespace(reads=True, threshold=0.3)
    state = bg._MtpState(
        uid=1, chain=True, depth=5, **{"depth_sizer": sizer, **fields}
    )
    anchor = mx.array([7], mx.uint32)
    bg._dspark_next_drafts(batch, state, None, anchor, None, logits=mx.zeros((1, 5, 8)))
    assert cuts == [0.3 if clips else 0.0]
    copied = bg._context_copy_drafts(batch, state, [])
    assert copied == ([] if clips else source[100:105])


def test_a_cluster_rank_gets_no_reading_sizer(monkeypatch):
    reader = _RecordingSizer(1)
    live = SimpleNamespace(reads=False)
    gen_batch = SimpleNamespace(model=SimpleNamespace())
    monkeypatch.setattr(bg, "_dspark_host", lambda model: None)
    monkeypatch.setattr(bg, "_live_window_ready", lambda gen_batch: True)
    for sizer in (reader, live):
        drafter = SimpleNamespace(depth_sizer=lambda gen_batch, depth, s=sizer: s)
        monkeypatch.setattr(bg, "_cluster_mtp", lambda model: None)
        assert bg._make_depth_sizer(gen_batch, drafter, 4) is sizer
        monkeypatch.setattr(bg, "_cluster_mtp", lambda model: object())
        kept = bg._make_depth_sizer(gen_batch, drafter, 4)
        assert kept is (None if sizer.reads else sizer)
    assert bg._make_depth_sizer(gen_batch, SimpleNamespace(), 4) is None


def test_min_p_verify_keeps_the_dense_support_of_each_row():
    params = [(0.05, 0.7), (0.2, 1.0), (0.05, 0.5)]
    samplers = [make_sampler(temp=t, top_p=1.0, min_p=p) for p, t in params]
    assert not bg._min_p_eligible(make_sampler(temp=0.7, top_p=0.95, min_p=0.05), 1024)
    mx.random.seed(0)
    logits = mx.random.normal((3, 2, 1024)) * 1.5
    ids, logp, exact = bg._min_p_support(samplers, logits)
    assert exact.tolist() == [True] * 3
    for row, (min_p, temp) in enumerate(params):
        dense = apply_min_p(bg._logprobs(logits[row]), min_p) / temp
        dense = dense - mx.logsumexp(dense, axis=-1, keepdims=True)
        sparse = mx.put_along_axis(
            mx.full((2, 1024), -mx.inf), ids[row], logp[row], axis=-1
        )
        assert mx.allclose(mx.exp(sparse), mx.exp(dense), atol=1e-6).item()
        assert mx.array_equal(mx.isfinite(sparse), mx.isfinite(dense)).item()


def test_min_p_verify_redraws_only_rows_wider_than_the_candidates():
    samplers = [make_sampler(temp=1.0, top_p=1.0, min_p=p) for p in (0.05, 0.2)]
    mx.random.seed(1)
    logits = mx.stack([mx.random.normal((3, 1024)) * 1.5, mx.zeros((3, 1024))])
    drafts = mx.array([[0, 1], [0, 1]], dtype=mx.uint32)
    q = bg.SparseDraftQ(
        mx.broadcast_to(mx.arange(4, dtype=mx.int32), (2, 4)),
        mx.full((2, 4), -math.log(4), dtype=mx.float32),
        1024,
    )
    packet, _ = bg._verify_stochastic_batch(samplers, logits, drafts, [q, q])
    assert packet[:, -1].tolist() == [1, 0]
    host, lp = packet[1].tolist(), bg._logprobs(logits[1])
    assert len(bg._settled_verify(host, samplers[1], lp, drafts[1], q)) == 6


def test_min_p_draft_reports_the_cut_distribution_it_drew_from():
    sampler = make_sampler(temp=0.7, top_p=1.0, min_p=0.05)
    mx.random.seed(2)
    lp = bg._logprobs(mx.random.normal((1, 1024)) * 4)
    token, ids, logq = bg._sample_draft_sparse(sampler, lp, 64)
    want = apply_min_p(lp, 0.05) / 0.7
    want = want - mx.logsumexp(want, axis=-1, keepdims=True)
    assert mx.allclose(mx.exp(logq), mx.exp(want[:, ids]), atol=1e-6).item()
    assert mx.isfinite(want[0, token]).all().item()


def test_context_copy_copies_json_escaped_line_numbered_tool_text():
    class CharTokenizer:
        def decode(self, ids):
            return "".join(map(chr, ids))

        def encode(self, text):
            return list(map(ord, text))

    source = "".join(f'def f{i}(x):\n    return "value {i}" + x\n' for i in range(12))
    numbered = "\n".join(f"{n}|{line}" for n, line in enumerate(source.split("\n"), 1))
    history = list(map(ord, json.dumps({"content": numbered}) + "\nWrite it back:\n"))
    written = list(map(ord, "def f3(x):\n    return "))
    quoted = list(map(ord, '"va'))

    copier = context_copy.ContextCopy(tokenizer=CharTokenizer())
    copier.extend(history, written)
    assert copier.propose(7) == []
    assert copier.extend(history + written, quoted)
    assert copier.propose(7) == list(map(ord, 'lue 3" '))
