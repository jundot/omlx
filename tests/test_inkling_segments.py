# SPDX-License-Identifier: Apache-2.0
"""Tests for Inkling 2 NoPE KV segment storage, stitching, and endpoints."""

import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from fastapi.testclient import TestClient  # noqa: E402
import mlx.nn as nn  # noqa: E402
from mlx_lm.models.cache import ArraysCache, KVCache  # noqa: E402

import omlx.server as server  # noqa: E402
from omlx.api.decisions_models import (  # noqa: E402
    ChoiceQuestion,
    DecisionChoiceOption,
    PredicateQuestion,
)
from omlx.cache.inkling_segments import (  # noqa: E402
    CODEC_AFFINE4_G64,
    InklingAdapterRegistry,
    InklingSegmentStore,
    SegmentMissingError,
    _prefill_batched_option_logits,
    _question_tail_ids,
    _sink_prefix_ids,
    _stack_adapters_for_slots,
    active_inkling_adapter,
    is_inkling_model,
)
from omlx.engine.base import BaseEngine  # noqa: E402
from omlx.lora_adapters import AdapterError, load_inkling_resident_adapter  # noqa: E402
from omlx.patches.inkling2 import cache as inkling_cache  # noqa: E402
from omlx.patches.inkling2.model import Inkling2Attention, Inkling2TextModel, TextArgs  # noqa: E402


class _TinyInklingTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [ord(c) % 127 + 1 for c in text]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        return "".join(chr((i - 1) % 95 + 32) for i in ids)

    def apply_chat_template(
        self,
        messages: list[dict],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        continue_final_message: bool = False,
        reasoning_effort: str = "none",
    ) -> str:
        del tokenize, add_generation_prompt, reasoning_effort
        parts = ["<sys>"]
        for msg in messages:
            parts.append(f"<{msg['role']}>{msg['content']}")
            if not (continue_final_message and msg is messages[-1]):
                parts.append("</msg>")
        return "".join(parts)


class _TinyInklingBody:
    def __init__(self, window: int = 8):
        self.window = window

    def cache_layout(self) -> list[tuple[int | None, int]]:
        return [(0, 1), (None, 2)]


class _TinyInklingModel:
    def __init__(self, vocab: int = 128, head_dim: int = 64, window: int = 8):
        self.args = SimpleNamespace(text=SimpleNamespace(sliding_window_size=window))
        self.model = _TinyInklingBody(window=window)
        self.vocab = vocab
        self.head_dim = head_dim
        self.window = window
        mx.random.seed(11)
        self.embed = mx.random.normal((vocab, head_dim)).astype(mx.bfloat16) * 0.25
        self.proj = mx.random.normal((head_dim, vocab)).astype(mx.bfloat16) * 0.25
        mx.eval(self.embed, self.proj)

    def make_cache(self) -> list:
        return [
            KVCache(),
            ArraysCache(4),
            inkling_cache.ArraysCache(window=self.window),
        ]

    def restore_cache(self, cache: list) -> list:
        inkling_cache.ArraysCache.adopt(cache[2], self.window)
        return cache

    def __call__(self, inputs: mx.array, cache: list | None = None) -> mx.array:
        x = self.embed[inputs]  # (B, L, D)
        batch, length, dim = x.shape
        k_in = x[:, None, :, :]
        v_in = x[:, None, :, :]
        if cache is not None:
            k_all, v_all = cache[0].update_and_fetch(k_in, v_in)
            cache[1].cache[0] = x[:, -1:, :]
            prev_k = cache[2].cache[inkling_cache.KEYS]
            if prev_k is None:
                win_k = k_in[:, :, -self.window :, :]
            else:
                win_k = mx.concatenate([prev_k, k_in], axis=2)[:, :, -self.window :, :]
            cache[2].cache[inkling_cache.KEYS] = win_k
            cache[2].cache[inkling_cache.VALUES] = win_k
            cache[2].cache[inkling_cache.CONV] = x[:, -1:, :]
            cache[2].cache[inkling_cache.PADDING] = mx.zeros((batch,), dtype=mx.int32)
            # Global NoPE attention summary + local sliding mean
            ctx_global = mx.mean(v_all, axis=2)  # (B, 1, D)
            ctx_local = mx.mean(win_k, axis=2)  # (B, 1, D)
            h = x + 0.5 * ctx_global + 0.5 * ctx_local
        else:
            h = x
        return h @ self.proj


def test_segment_build_idempotency_disk_roundtrip_and_tail_eviction(tmp_path):
    model = _TinyInklingModel(window=8)
    tok = _TinyInklingTokenizer()
    assert is_inkling_model(model)
    assert not is_inkling_model(object())

    store = InklingSegmentStore(max_bytes=16 * 1024 * 1024, disk_dir=tmp_path)
    seg_a, built_a = store.build_segment(
        model, tok, "inkling-test", "a.rs", "fn alpha() -> i32 { 1 }", keep_tail=True
    )
    assert built_a is True
    assert seg_a.tail is not None
    assert seg_a.kv_bytes > 0

    seg_a2, built_a2 = store.build_segment(
        model, tok, "inkling-test", "a.rs", "fn alpha() -> i32 { 1 }", keep_tail=True
    )
    assert built_a2 is False
    assert seg_a2.segment_id == seg_a.segment_id

    # Reload from SSD into a fresh store: global KV survives, sliding tail is not on disk.
    cold_store = InklingSegmentStore(max_bytes=16 * 1024 * 1024, disk_dir=tmp_path)
    reloaded = cold_store.get(seg_a.segment_id)
    assert reloaded is not None
    assert reloaded.tokens == seg_a.tokens
    assert reloaded.tail is None

    # Tight RAM cap drops optional tails before evicting compact global KV.
    budget = seg_a.kv_bytes * 2 + seg_a.tail_ids.nbytes * 2 + 1024
    tight = InklingSegmentStore(max_bytes=budget)
    s1, _ = tight.build_segment(
        model, tok, "inkling-test", "a.rs", "fn alpha() -> i32 { 1 }", keep_tail=True
    )
    s2, _ = tight.build_segment(
        model, tok, "inkling-test", "b.rs", "fn beta() -> i32 { 2 }", keep_tail=True
    )
    assert tight.get(s1.segment_id) is not None
    assert tight.get(s2.segment_id) is not None
    assert tight.nbytes <= tight.max_bytes


def test_segment_stitch_assembly_and_batched_decisions():
    model = _TinyInklingModel(window=8)
    tok = _TinyInklingTokenizer()
    store = InklingSegmentStore(max_bytes=16 * 1024 * 1024)

    s1, _ = store.build_segment(
        model, tok, "inkling-test", "a.rs", "pub fn alpha_one() { /* file a */ }", keep_tail=False
    )
    s2, _ = store.build_segment(
        model, tok, "inkling-test", "b.rs", "pub fn beta_two() { /* file b */ }", keep_tail=False
    )
    s2_tail, _ = store.build_segment(
        model, tok, "inkling-test", "c.rs", "pub fn gamma_three() { /* file c */ }", keep_tail=True
    )

    with pytest.raises(SegmentMissingError) as exc:
        store.assemble_cache(model, tok, "inkling-test", [s1.segment_id, "deadbeef"])
    assert exc.value.missing == ["deadbeef"]

    cache_notail, reprefill, total_tok, reused_tok = store.assemble_cache(
        model, tok, "inkling-test", [s1.segment_id, s2.segment_id]
    )
    assert len(reprefill) > 0
    assert reused_tok > 0 and total_tok > reused_tok
    assert cache_notail[0].offset == total_tok - len(reprefill)
    assert all(slot is None for slot in cache_notail[1].cache)
    assert all(
        slot is None
        for slot in cache_notail[2].cache[inkling_cache.CONV : inkling_cache.CONV + 4]
    )
    assert cache_notail[2].cache[inkling_cache.KEYS] is not None
    assert cache_notail[2].cache[inkling_cache.VALUES] is not None

    # Single-file mount with keep_tail=True skips re-prefill; trailing_tokens reduces trim.
    cache_tail1, reprefill_tail1, total_tok_tail1, reused_tail1 = store.assemble_cache(
        model, tok, "inkling-test", [s2_tail.segment_id]
    )
    assert reprefill_tail1 == []
    assert cache_tail1[0].offset == total_tok_tail1 == reused_tail1

    _, reprefill_trimmed, _, _ = store.assemble_cache(
        model, tok, "inkling-test", [s1.segment_id], trailing_tokens=model.window
    )
    assert reprefill_trimmed == []

    cache_tail2, reprefill_tail2, total_tok_tail2, reused_tail2 = store.assemble_cache(
        model, tok, "inkling-test", [s1.segment_id, s2_tail.segment_id]
    )
    assert len(reprefill_tail2) > 0
    assert cache_tail2[0].offset == total_tok_tail2 - len(reprefill_tail2)
    assert reused_tail2 < total_tok_tail2

    questions = [
        PredicateQuestion(type="predicate", name="q1", instructions="Has alpha?"),
        ChoiceQuestion(
            type="choice",
            name="q2",
            instructions="Which file?",
            choices=[
                DecisionChoiceOption(value="a"),
                DecisionChoiceOption(value="b"),
            ],
        ),
    ]
    res = store.decide_segments(
        model,
        tok,
        "inkling-test",
        [s1.segment_id, s2.segment_id],
        questions,
    )
    assert len(res["answers"]) == 2
    assert res["answers"][0]["type"] == "predicate"
    assert res["answers"][1]["type"] == "choice"
    assert res["cached_tokens"] > 0
    assert res["cached_tokens"] < res["input_tokens"]

    # Batched multi-question probabilities match single-question calls.
    res_q1 = store.decide_segments(
        model,
        tok,
        "inkling-test",
        [s1.segment_id, s2.segment_id],
        [questions[0]],
    )
    assert res["answers"][0]["probability"] == pytest.approx(
        res_q1["answers"][0]["probability"], abs=1e-3
    )


def test_inkling_option_logits_avoid_bf16_ulp_ties():
    head = nn.Linear(64, 4, bias=False)
    row0 = mx.concatenate([mx.full((32,), 0.75), mx.full((32,), 0.000625)])
    head.weight = mx.stack([row0, mx.zeros((64,)), mx.zeros((64,)), mx.zeros((64,))]).astype(
        mx.bfloat16
    )

    h_a = mx.ones((1, 1, 64), dtype=mx.bfloat16)
    h_b = mx.concatenate(
        [mx.ones((1, 1, 32), dtype=mx.bfloat16), mx.full((1, 1, 32), 2.0, dtype=mx.bfloat16)],
        axis=2,
    )
    assert float(head(h_a)[0, 0, 0]) == float(head(h_b)[0, 0, 0])

    class _StubBody:
        _reference_visits = None

        def __call__(self, chunk, cache, embeds, capture=None):
            del chunk, cache, embeds, capture
            return mx.concatenate([h_a, h_b], axis=0)

    stub = SimpleNamespace(model=_StubBody(), lm_head=head, _softcap=30.0)
    out = _prefill_batched_option_logits(stub, [[1], [1]], [], mx.array([0, 1]))
    assert float(out[1, 0]) > float(out[0, 0])


def test_segments_and_systemone_http_endpoints(monkeypatch, tmp_path):
    model = _TinyInklingModel(window=8)
    tok = _TinyInklingTokenizer()

    class _FakeEngine(BaseEngine):
        def __init__(self, m, t):
            self.model = m
            self._model = m
            self._tokenizer = t

        @property
        def model_name(self) -> str:
            return "inkling-test"

        @property
        def tokenizer(self):
            return self._tokenizer

        async def start(self) -> None:
            pass

        async def stop(self) -> None:
            pass

        async def generate(self, *args, **kwargs):
            raise NotImplementedError

        async def stream_generate(self, *args, **kwargs):
            raise NotImplementedError

        async def chat(self, *args, **kwargs):
            raise NotImplementedError

        async def stream_chat(self, *args, **kwargs):
            raise NotImplementedError

        @property
        def model_type(self) -> str:
            return "inkling2_loop"

        def get_stats(self):
            return {}

        def get_cache_stats(self):
            return {}

        def get_model_info(self):
            return {}

    engine = _FakeEngine(model, tok)

    class _FakePool:
        _entries = {}
        _scheduler_config = None

        def resolve_model_id(self, model_id, settings_manager=None):
            del settings_manager
            return model_id

        def get_entry(self, model_id):
            del model_id
            return SimpleNamespace(engine_type="llm")

        async def get_engine(self, model_id, _lease=False):
            del model_id, _lease
            return engine

        async def release_engine(self, model_id):
            del model_id

    monkeypatch.setattr(server._server_state, "engine_pool", _FakePool())
    monkeypatch.setattr(
        server._server_state,
        "inkling_segment_store",
        InklingSegmentStore(max_bytes=16 * 1024 * 1024, disk_dir=tmp_path),
    )
    monkeypatch.setattr(server._server_state, "api_key", None)

    client = TestClient(server.app)

    r1 = client.post(
        "/v1/segments",
        json={
            "model": "inkling-test",
            "path": "src/alpha.rs",
            "content": "pub fn alpha() -> u32 { 42 }",
        },
    )
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["built"] is True
    assert d1["tokens"] > 0 and d1["bytes"] > 0

    r1_dup = client.post(
        "/v1/segments",
        json={
            "model": "inkling-test",
            "path": "src/alpha.rs",
            "content": "pub fn alpha() -> u32 { 42 }",
        },
    )
    assert r1_dup.status_code == 200
    assert r1_dup.json()["built"] is False
    assert r1_dup.json()["segment"] == d1["segment"]

    r_sys = client.post(
        "/v1/systemone",
        json={
            "model": "inkling-test",
            "state": {"segments": [d1["segment"]], "text": "Focus on return types."},
            "questions": {
                "has_fn": {"type": "noul", "instructions": "Does it define alpha?"},
                "kind": {
                    "type": "choice",
                    "instructions": "Language?",
                    "criteria": {"rust": None, "python": None},
                },
            },
        },
    )
    assert r_sys.status_code == 200
    body = r_sys.json()
    assert set(body["answers"]) == {"has_fn", "kind"}
    assert body["answers"]["has_fn"]["type"] == "noul"
    assert body["answers"]["kind"]["type"] == "choice"

    r_miss = client.post(
        "/v1/systemone",
        json={
            "model": "inkling-test",
            "state": {"segments": ["nonexistent_segment_id", "../../etc/passwd"]},
            "questions": {
                "has_fn": {"type": "noul", "instructions": "Does it define alpha?"},
            },
        },
    )
    assert r_miss.status_code == 409
    assert r_miss.json() == {"missing": ["nonexistent_segment_id", "../../etc/passwd"]}

    # In-flight eviction between pre-flight and decide_segments returns the same 409 shape.
    monkeypatch.setattr(
        server._server_state.inkling_segment_store,
        "missing_segments",
        lambda *args, **kwargs: [],
    )
    r_inflight_miss = client.post(
        "/v1/systemone",
        json={
            "model": "inkling-test",
            "state": {"segments": ["a" * 64]},
            "questions": {
                "has_fn": {"type": "noul", "instructions": "Does it define alpha?"},
            },
        },
    )
    assert r_inflight_miss.status_code == 409
    assert r_inflight_miss.json() == {"missing": ["a" * 64]}

    # Non-Inkling model rejected with 400.
    engine.model = object()
    engine._model = engine.model
    r_bad = client.post(
        "/v1/segments",
        json={"model": "not-inkling", "content": "hello world"},
    )
    assert r_bad.status_code == 400


def test_segment_id_rejects_path_traversal(tmp_path):
    model = _TinyInklingModel(window=8)
    tok = _TinyInklingTokenizer()
    cache_dir = tmp_path / "cache"
    store = InklingSegmentStore(max_bytes=16 * 1024 * 1024, disk_dir=cache_dir)
    seg, _ = store.build_segment(
        model, tok, "inkling-test", "a.rs", "pub fn a() -> u32 { 1 }"
    )
    # Place a valid-looking segment pair outside cache_dir to prove traversal cannot read it.
    (tmp_path / "escaped.safetensors").write_bytes(
        (cache_dir / f"{seg.segment_id}.safetensors").read_bytes()
    )
    (tmp_path / "escaped.json").write_text(
        (cache_dir / f"{seg.segment_id}.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    cold = InklingSegmentStore(max_bytes=16 * 1024 * 1024, disk_dir=cache_dir)
    for bad_id in ("../escaped", str(tmp_path / "escaped"), "../../etc/passwd", "not-hex"):
        assert cold.has_segment(bad_id, "inkling-test") is False
        assert cold.get(bad_id) is None


def test_segment_disk_eviction_bounds_usage(tmp_path):
    model = _TinyInklingModel(window=8)
    tok = _TinyInklingTokenizer()
    probe = InklingSegmentStore(max_bytes=16 * 1024 * 1024, disk_dir=tmp_path / "probe")
    s0, _ = probe.build_segment(
        model, tok, "inkling-test", "p.rs", "pub fn p() -> u64 { 1 }\n" * 6
    )
    pair_size = (
        (tmp_path / "probe" / f"{s0.segment_id}.safetensors").stat().st_size
        + (tmp_path / "probe" / f"{s0.segment_id}.json").stat().st_size
    )

    cache_dir = tmp_path / "bounded"
    cache_dir.mkdir(parents=True, exist_ok=True)
    stale_w = cache_dir / f".{'a' * 64}.tmp.safetensors"
    stale_m = cache_dir / f"{'a' * 64}.json.tmp"
    stale_w.write_bytes(b"stale")
    stale_m.write_text("stale", encoding="utf-8")
    store = InklingSegmentStore(
        max_bytes=16 * 1024 * 1024, disk_dir=cache_dir, max_disk_bytes=int(pair_size * 2.4)
    )
    assert not stale_w.exists() and not stale_m.exists()
    s1, _ = store.build_segment(
        model, tok, "inkling-test", "f1.rs", "pub fn f1() -> u64 { 1 }\n" * 6
    )
    s2, _ = store.build_segment(
        model, tok, "inkling-test", "f2.rs", "pub fn f2() -> u64 { 2 }\n" * 6
    )
    # Age s2 relative to s1 so LRU disk eviction drops s2 when s3 arrives.
    os.utime(cache_dir / f"{s2.segment_id}.json", (1_000_000, 1_000_000))
    os.utime(cache_dir / f"{s1.segment_id}.json", (2_000_000, 2_000_000))
    s3, _ = store.build_segment(
        model, tok, "inkling-test", "f3.rs", "pub fn f3() -> u64 { 3 }\n" * 6
    )

    total_disk = sum(p.stat().st_size for p in cache_dir.iterdir() if p.is_file())
    assert total_disk <= store.max_disk_bytes
    cold = InklingSegmentStore(max_bytes=16 * 1024 * 1024, disk_dir=cache_dir)
    assert cold.has_segment(s1.segment_id, "inkling-test") is True
    assert cold.has_segment(s2.segment_id, "inkling-test") is False
    assert cold.has_segment(s3.segment_id, "inkling-test") is True


def test_inkling_segment_codec_roundtrip_and_unknown_codec(tmp_path):
    model = _TinyInklingModel(window=8)
    tok = _TinyInklingTokenizer()
    body = "pub fn compute(x: u64) -> u64 { x.wrapping_mul(31) + 7 }\n" * 6

    store = InklingSegmentStore(max_bytes=16 * 1024 * 1024, disk_dir=tmp_path)
    seg, built = store.build_segment(
        model, tok, "inkling-test", "src/math.rs", body, keep_tail=False
    )
    assert built is True
    assert seg.codec == CODEC_AFFINE4_G64
    meta = json.loads((tmp_path / f"{seg.segment_id}.json").read_text(encoding="utf-8"))
    assert meta["codec"] == CODEC_AFFINE4_G64

    reloaded = InklingSegmentStore(max_bytes=16 * 1024 * 1024, disk_dir=tmp_path)
    got = reloaded.get(seg.segment_id)
    assert got is not None and got.codec == CODEC_AFFINE4_G64
    cache, _, _, _ = reloaded.assemble_cache(model, tok, "inkling-test", [seg.segment_id])
    assert cache[0].offset > 0

    # Missing or unknown codec headers are rejected safely as misses.
    bad_id = "f" * 64
    bad_meta = dict(meta, segment_id=bad_id, codec="unknown_codec")
    (tmp_path / f"{bad_id}.json").write_text(json.dumps(bad_meta), encoding="utf-8")
    (tmp_path / f"{bad_id}.safetensors").write_bytes(b"")
    assert reloaded.has_segment(bad_id, "inkling-test") is False
    assert reloaded.get(bad_id) is None

    no_codec_id = "e" * 64
    no_codec_meta = dict(meta, segment_id=no_codec_id)
    no_codec_meta.pop("codec", None)
    (tmp_path / f"{no_codec_id}.json").write_text(json.dumps(no_codec_meta), encoding="utf-8")
    (tmp_path / f"{no_codec_id}.safetensors").write_bytes(b"")
    assert reloaded.has_segment(no_codec_id, "inkling-test") is False
    assert reloaded.get(no_codec_id) is None


def test_base_model_plain_text_fallback_without_chat_template():
    class _BaseTokenizer(_TinyInklingTokenizer):
        chat_template = None

        def __init__(self):
            self.seen: list[str] = []

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            self.seen.append(text)
            return super().encode(text, add_special_tokens=add_special_tokens)

        def apply_chat_template(self, *args, **kwargs):
            raise ValueError("Cannot use chat template functions because tokenizer.chat_template is not set")

    tok = _BaseTokenizer()
    _sink_prefix_ids(tok)
    _question_tail_ids(tok, "Question: Compiles?\nOptions:\nA. Yes\nB. No")
    assert tok.seen[0] == "Reference files:\n"
    assert tok.seen[1].endswith("\nAnswer:") and not tok.seen[1].endswith(" ")

    model = _TinyInklingModel(window=8)
    store = InklingSegmentStore(max_bytes=16 * 1024 * 1024)
    seg, _ = store.build_segment(model, tok, "inkling-base", "src/lib.rs", "pub fn f() -> u32 { 1 }")
    res = store.decide_segments(
        model,
        tok,
        "inkling-base",
        [seg.segment_id],
        [PredicateQuestion(type="predicate", name="ok", instructions="Compiles?")],
    )
    assert res["answers"][0]["type"] == "predicate"
def _tiny_inkling_attn_model():
    text_args = TextArgs(
        hidden_size=32,
        num_hidden_layers=2,
        vocab_size=256,
        unpadded_vocab_size=256,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        swa_num_attention_heads=2,
        swa_num_key_value_heads=1,
        swa_head_dim=16,
        sliding_window_size=8,
        d_rel=4,
        rel_extent=8,
        local_layer_ids=[0],
        sconv_kernel_size=2,
        n_layers_per_attn_res_block=2,
        n_routed_experts=2,
        num_experts_per_tok=1,
        intermediate_size=16,
    )
    layers = [
        SimpleNamespace(attn=Inkling2Attention(text_args, 0)),
        SimpleNamespace(attn=Inkling2Attention(text_args, 1)),
    ]
    return SimpleNamespace(layers=layers, model=SimpleNamespace(layers=layers))


def _write_peft_inkling_adapter(
    folder: Path,
    *,
    swa_rank: int = 2,
    global_rank: int = 4,
    fill: float = 0.25,
    alora: bool = True,
) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    cfg = {
        "peft_type": "LORA",
        "r": swa_rank,
        "lora_alpha": swa_rank * 2,
        "alpha_pattern": {"layers\\.1\\..*": global_rank * 2},
        "bias": "none",
    }
    if alora:
        cfg["alora_invocation_tokens"] = [1, 2, 3]
    (folder / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    tensors = {}
    for layer_idx, rank in ((0, swa_rank), (1, global_rank)):
        for name, in_d, out_d in (
            ("q_proj", 32, 32),
            ("k_proj", 32, 16),
            ("v_proj", 32, 16),
            ("o_proj", 32, 32),
        ):
            base = f"base_model.model.model.layers.{layer_idx}.self_attn.{name}.linear"
            tensors[f"{base}.lora_A.weight"] = mx.full((rank, in_d), fill, dtype=mx.bfloat16)
            tensors[f"{base}.lora_B.weight"] = mx.full((out_d, rank), fill, dtype=mx.bfloat16)
    mx.save_safetensors(str(folder / "adapter_model.safetensors"), tensors)
    return folder


def test_resident_inkling_alora_load_hot_reload_and_unmerged_base(tmp_path):
    model = _tiny_inkling_attn_model()
    adapter_dir = _write_peft_inkling_adapter(tmp_path / "rust-v1", fill=0.25)

    in_proj_before = np.asarray(model.layers[0].attn.in_proj.weight.tolist())
    o_proj_before = np.asarray(model.layers[1].attn.o_proj.weight.tolist())

    registry = InklingAdapterRegistry(max_bytes=16 * 1024 * 1024)
    a1 = registry.get(model, "inkling-test", "rust-v1", adapter_dir)
    assert a1.ranks == (2, 4)
    assert sorted(a1.layers) == [0, 1]
    assert set(a1.layers[0]) == {"q_proj", "k_proj", "v_proj", "o_proj"}

    assert np.array_equal(in_proj_before, np.asarray(model.layers[0].attn.in_proj.weight.tolist()))
    assert np.array_equal(o_proj_before, np.asarray(model.layers[1].attn.o_proj.weight.tolist()))

    x = mx.ones((2, 3, 32), dtype=mx.bfloat16)
    base_q = mx.zeros((2, 3, 32), dtype=mx.bfloat16)
    assert float(mx.max(mx.abs(model.layers[1].attn._lora("q_proj", x, base_q))).item()) == 0.0
    with active_inkling_adapter(model, a1):
        assert float(mx.max(mx.abs(model.layers[1].attn._lora("q_proj", x, base_q))).item()) > 0.0
    assert float(mx.max(mx.abs(model.layers[1].attn._lora("q_proj", x, base_q))).item()) == 0.0

    _write_peft_inkling_adapter(tmp_path / "rust-v1", fill=0.5)
    a2 = registry.get(model, "inkling-test", "rust-v1", adapter_dir)
    assert a2.fingerprint != a1.fingerprint
    assert len(registry.list_entries()) == 1

    bad_dir = tmp_path / "bad-moe"
    bad_dir.mkdir()
    (bad_dir / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": 2, "lora_alpha": 4, "bias": "none"}),
        encoding="utf-8",
    )
    mx.save_safetensors(
        str(bad_dir / "adapter_model.safetensors"),
        {
            "model.layers.0.mlp.gate.lora_A.weight": mx.ones((2, 32), dtype=mx.bfloat16),
            "model.layers.0.mlp.gate.lora_B.weight": mx.ones((32, 2), dtype=mx.bfloat16),
        },
    )
    with pytest.raises(AdapterError):
        load_inkling_resident_adapter(model, bad_dir)


def test_decide_segments_suffix_alora_and_domain_grouping(tmp_path):
    class _AloraMultimodalTinyModel(_TinyInklingModel):
        def __init__(self, vocab: int = 128, head_dim: int = 64, window: int = 8):
            super().__init__(vocab=vocab, head_dim=head_dim, window=window)
            self.args = SimpleNamespace(
                text=SimpleNamespace(sliding_window_size=window),
                image_token_id=127,
            )
            self.model.layers = [SimpleNamespace(attn=SimpleNamespace())]
            self.encoded_image_calls = 0
            self.batch_calls: list[tuple[int, Any]] = []

        def encode_image(self, pixel_values: mx.array, image_grid_thw) -> mx.array:
            self.encoded_image_calls += 1
            mean_rgb = float(mx.mean(pixel_values).item())
            return mx.full((pixel_values.shape[0], self.head_dim), mean_rgb, dtype=mx.bfloat16)

        def embed_inputs(self, inputs, pixel_values=None, image_grid_thw=None, features=None):
            base = self.embed[inputs % self.vocab]
            if features is None:
                return base
            mask = inputs == self.args.image_token_id
            rows = mx.cumsum(mask.flatten()).reshape(mask.shape) - 1
            rows = features[mx.maximum(rows, 0)].astype(base.dtype)
            return mx.where(mask[..., None], rows, base)

        def __call__(self, inputs, cache=None, input_embeddings=None, **kwargs):
            alora = getattr(self.model.layers[0].attn, "_omlx_alora", None)
            x = input_embeddings if input_embeddings is not None else self.embed[inputs % self.vocab]
            batch, length, _ = x.shape
            tag = None if alora is None else float(alora["q_proj"][1][0, 0].item())
            self.batch_calls.append((batch, tag))
            if alora is not None:
                x = x + tag
            k_in = x[:, None, :, :]
            v_in = x[:, None, :, :]
            if cache is not None:
                _, v_all = cache[0].update_and_fetch(k_in, v_in)
                cache[1].cache[0] = x[:, -1:, :]
                prev_k = cache[2].cache[inkling_cache.KEYS]
                win_k = (
                    k_in[:, :, -self.window :, :]
                    if prev_k is None
                    else mx.concatenate([prev_k, k_in], axis=2)[:, :, -self.window :, :]
                )
                cache[2].cache[inkling_cache.KEYS] = win_k
                cache[2].cache[inkling_cache.VALUES] = win_k
                cache[2].cache[inkling_cache.PADDING] = mx.zeros((batch,), dtype=mx.int32)
                h = x + 0.5 * mx.mean(v_all, axis=2) + 0.5 * mx.mean(win_k, axis=2)
            else:
                h = x
            return h @ self.proj

    model = _AloraMultimodalTinyModel(window=8)
    tok = _TinyInklingTokenizer()
    store = InklingSegmentStore(max_bytes=16 * 1024 * 1024, disk_dir=tmp_path)
    seg, _ = store.build_segment(
        model, tok, "inkling-test", "src/ui.tsx", "export const Banner = () => <div/>;"
    )

    a1 = SimpleNamespace(layers={0: {"q_proj": (mx.ones((1, 1)), mx.full((1, 1), 0.7))}})
    a2 = SimpleNamespace(layers={0: {"q_proj": (mx.ones((1, 1)), mx.full((1, 1), -0.7))}})
    questions = [
        PredicateQuestion(type="predicate", name="q1", instructions="Passes rust check?"),
        PredicateQuestion(type="predicate", name="q2", instructions="Looks clean?"),
        PredicateQuestion(type="predicate", name="q3", instructions="No missing imports?"),
        PredicateQuestion(type="predicate", name="q4", instructions="Base check?"),
    ]
    model.batch_calls.clear()
    res = store.decide_segments(
        model,
        tok,
        "inkling-test",
        [seg.segment_id],
        questions,
        trailing_text="diff: updated Banner",
        adapters={"rust": a1, "taste": a2},
        question_adapters=["rust", "taste", "rust", None],
    )
    assert [a["name"] for a in res["answers"]] == ["q1", "q2", "q3", "q4"]
    assert getattr(model.model.layers[0].attn, "_omlx_alora", None) is None
    assert (2, pytest.approx(0.7, abs=1e-4)) in model.batch_calls


def test_server_systemone_alora_and_adapters_endpoint(monkeypatch, tmp_path):
    tiny_real = _tiny_inkling_attn_model()
    adapter_dir = _write_peft_inkling_adapter(tmp_path / "adapters" / "rust-v1")

    model = _TinyInklingModel(window=8)
    model.model.layers = tiny_real.layers
    model.layers = tiny_real.layers
    tok = _TinyInklingTokenizer()

    class _FakeEngine(BaseEngine):
        def __init__(self, m, t):
            self.model = m
            self._model = m
            self._tok = t

        @property
        def model_name(self) -> str:
            return "inkling-test"

        @property
        def tokenizer(self):
            return self._tok

        async def start(self) -> None:
            return None

        async def stop(self) -> None:
            return None

        async def generate(self, *args, **kwargs):
            raise NotImplementedError

        async def stream_generate(self, *args, **kwargs):
            raise NotImplementedError

        async def chat(self, *args, **kwargs):
            raise NotImplementedError

        async def stream_chat(self, *args, **kwargs):
            raise NotImplementedError

        @property
        def model_type(self) -> str:
            return "llm"

        def get_stats(self):
            return {}

        def get_cache_stats(self):
            return {}

        def get_model_info(self):
            return {}

    engine = _FakeEngine(model, tok)

    class _FakePool:
        _entries = {}
        _scheduler_config = None

        def resolve_model_id(self, model_id, settings_manager=None):
            del settings_manager
            return model_id

        def get_entry(self, model_id):
            del model_id
            return SimpleNamespace(engine_type="llm")

        async def get_engine(self, model_id, **kwargs):
            return engine

        async def release_engine(self, model_id):
            del model_id

        def lora_adapters(self):
            return {"rust-v1": str(adapter_dir)}

        def discover_models(self):
            return None

    monkeypatch.setattr(server._server_state, "engine_pool", _FakePool())
    monkeypatch.setattr(
        server._server_state,
        "inkling_segment_store",
        InklingSegmentStore(max_bytes=16 * 1024 * 1024, disk_dir=tmp_path / "segs"),
    )
    monkeypatch.setattr(
        server._server_state,
        "inkling_adapter_registry",
        InklingAdapterRegistry(max_bytes=16 * 1024 * 1024),
    )
    monkeypatch.setattr(server._server_state, "api_key", None)

    client = TestClient(server.app)
    r_seg = client.post(
        "/v1/segments",
        json={"model": "inkling-test", "path": "a.rs", "content": "fn main() {}"},
    )
    assert r_seg.status_code == 200
    seg_id = r_seg.json()["segment"]

    r_ok = client.post(
        "/v1/systemone",
        json={
            "model": "inkling-test",
            "adapter": "rust-v1",
            "state": {"segments": [seg_id], "text": "fn main() { println!(); }"},
            "questions": {"ok": {"type": "noul", "instructions": "Compiles?"}},
        },
    )
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["usage"]["cached_tokens"] > 0

    r_list = client.get("/v1/adapters")
    assert r_list.status_code == 200
    listed = r_list.json()
    assert listed["discovered"] == [{"name": "rust-v1", "path": str(adapter_dir)}]
    assert len(listed["resident"]) == 1
    assert listed["resident"][0]["ranks"] == [2, 4]

    r_missing = client.post(
        "/v1/systemone",
        json={
            "model": "inkling-test",
            "adapter": "no-such-adapter",
            "state": {"segments": [seg_id]},
            "questions": {"ok": {"type": "noul", "instructions": "Compiles?"}},
        },
    )
    assert r_missing.status_code == 404


def test_inkling_stacked_3d_per_slot_alora(tmp_path):
    mx.random.seed(19)
    text_args = TextArgs(
        hidden_size=32,
        num_hidden_layers=2,
        vocab_size=64,
        unpadded_vocab_size=64,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        swa_num_attention_heads=2,
        swa_num_key_value_heads=1,
        swa_head_dim=16,
        sliding_window_size=8,
        d_rel=4,
        rel_extent=8,
        local_layer_ids=[0],
        sconv_kernel_size=2,
        n_layers_per_attn_res_block=2,
        n_routed_experts=4,
        num_experts_per_tok=2,
        intermediate_size=16,
        expert_formats=["nvfp4", "nvfp4"],
    )
    body = Inkling2TextModel(text_args)
    wrapper = SimpleNamespace(model=body, layers=body.layers)
    mx.eval(body.parameters())

    a1 = load_inkling_resident_adapter(
        wrapper, _write_peft_inkling_adapter(tmp_path / "a1", swa_rank=2, global_rank=4, fill=0.1)
    )
    a2 = load_inkling_resident_adapter(
        wrapper, _write_peft_inkling_adapter(tmp_path / "a2", swa_rank=2, global_rank=2, fill=-0.15)
    )

    x = mx.ones((3, 4, 32), dtype=mx.bfloat16)
    base = mx.zeros((3, 4, 32), dtype=mx.bfloat16)
    stacked = _stack_adapters_for_slots([a1, a2, None])
    with active_inkling_adapter(wrapper, stacked):
        got_3d = body.layers[1].attn._lora("q_proj", x, base)
    refs = []
    for slot, adapter in enumerate((a1, a2, None)):
        with active_inkling_adapter(wrapper, adapter):
            refs.append(body.layers[1].attn._lora("q_proj", x[slot : slot + 1], base[slot : slot + 1]))
    ref_3d = mx.concatenate(refs, axis=0)
    mx.eval(got_3d, ref_3d)
    assert np.allclose(np.asarray(got_3d.tolist()), np.asarray(ref_3d.tolist()), atol=1e-3)



def test_server_adapters_reload_endpoint(monkeypatch, tmp_path):
    tiny_real = _tiny_inkling_attn_model()
    adapter_dir = _write_peft_inkling_adapter(tmp_path / "adapters" / "rust-v1")
    reg = InklingAdapterRegistry(max_bytes=16 * 1024 * 1024)
    reg.get(tiny_real, "inkling-test", "rust-v1", adapter_dir)

    class _Pool:
        def discover_models(self):
            return None

        def lora_adapters(self):
            return {"rust-v1": str(adapter_dir)}

    monkeypatch.setattr(server._server_state, "engine_pool", _Pool())
    monkeypatch.setattr(server._server_state, "inkling_adapter_registry", reg)
    monkeypatch.setattr(server._server_state, "api_key", None)

    client = TestClient(server.app)
    r = client.post("/v1/adapters/reload", json={"name": "rust-v1"})
    assert r.status_code == 200
    body = r.json()
    assert body["evicted"] == 1
    assert body["resident"] == []
    assert body["discovered"] == [{"name": "rust-v1", "path": str(adapter_dir)}]
