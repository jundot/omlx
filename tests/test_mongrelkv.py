# SPDX-License-Identifier: Apache-2.0
"""Integration and fail-closed security tests for MongrelKV in oMLX."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from fastapi.testclient import TestClient
from mlx_lm.models import gemma4_text, nemotron_h
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache, RotatingKVCache

try:
    from mlx_lm.models.rope_utils import ProportionalRoPE
except ImportError:
    from mlx_lm.layers.rope import ProportionalRoPE
from mongrelkv import (
    BASE_FINGERPRINT_FILENAME,
    BASE_FINGERPRINT_SCHEMA_V2,
    CHSP_MAGIC,
    HYBRID_ENVELOPE_BYTES,
    MHSP_INDEXER_RING_ENTRIES,
    MHSP_MAGIC,
    MHSP_PRESENCE_CONV,
    MHSP_PRESENCE_GDN,
    MHSP_PRESENCE_INDEXER,
    MHSP_PRESENCE_KV,
    CascadeAttnLayer,
    CascadeHeader,
    CascadeKvType,
    CascadeMambaLayer,
    CascadeStatePage,
    HybridEnvelope,
    HybridRecurrentQuant,
    KvQuantKind,
    MongrelKVCompatibilityError,
    Qwen4GdnState,
    Qwen4Header,
    Qwen4IndexerState,
    Qwen4KvType,
    Qwen4LayerRow,
    Qwen4LayerState,
    Qwen4StatePage,
    compute_crc32,
    compute_sha256_hex,
    compute_system_prompt_sha256,
    encode_chsp,
    encode_hybrid_kv_tensor,
    encode_mhsp,
    encode_mkkv_v2,
    load_mongrelkv_page,
    parse_chsp,
    parse_mhsp,
    parse_mkkv,
    rebase_partial_rope_keys,
    run_conformance_suite,
    sign_manifest_hmac,
)

import omlx.cli as omlx_cli
import omlx.mongrelkv as omlx_mk
import omlx.server as omlx_server
from omlx.cli import _has_cli_overrides
from omlx.engine.base import GenerationOutput
from omlx.engine_pool import EngineEntry, EnginePool
from omlx.exceptions import InvalidRequestError
from omlx.mongrelkv import (
    MongrelKVRequestOptions,
    escape_untrusted_cache_salt,
    extract_anthropic_system_prompt,
    hydrate_omlx_prompt_cache,
    messages_contain_multimodal_media,
    normalize_mongrel_kv_request,
    prepare_mongrelkv_injection,
    reject_unsupported_mongrel_kv_fields,
    validate_mongrelkv_model_compatibility,
)
from omlx.request import Request, SamplingParams
from omlx.scheduler import Scheduler, SchedulerConfig
from omlx.settings import GlobalSettings


def _fp(seed: int) -> bytes:
    return bytes([seed & 0xFF]) * 32


def _tok_sha(tok_hist: np.ndarray) -> bytes:
    return hashlib.sha256(np.asarray(tok_hist, dtype="<i4").tobytes()).digest()


def _make_canonical_manifest(
    raw_bytes: bytes,
    page_bytes: bytes,
    *,
    payload_reference: str,
    system_prompt_sha256: str | None = None,
    vo_basis_sha256: str | None = None,
    is_oscar_rv_folded: bool | None = None,
    captured_token_origin: int | None = None,
    hmac_key: bytes | None = None,
) -> dict:
    from mongrelkv import compute_combined_page_checksum

    manifest: dict = {
        "memory_id": 1,
        "revision_id": 1,
        "parent_id": None,
        "lineage_id": 1,
        "principal_scope": [1, 1],
        "policy_generation": 1,
        "transaction_generation": 1,
        "valid_from_ts": 0,
        "valid_to_ts": 0,
        "content_hash": compute_sha256_hex(raw_bytes),
        "source_byte_ranges": [[0, len(raw_bytes)]],
        "tokenizer_fingerprint": "0" * 64,
        "token_ids": [1, 2, 3],
        "byte_token_map": [[0, 0]],
        "embedder_fingerprint": "0" * 64,
        "representation_kind": "mongrel_kv",
        "model_fingerprint": "0" * 64,
        "adapter_fingerprint": None,
        "layer_set": [5, 11, 17, 23],
        "shape": [4, 3, 2],
        "dtype": "mixed_v2",
        "quantization": "mixed_v2",
        "position_contract": "engine_post_rope",
        "payload_reference": payload_reference,
        "checksum": compute_combined_page_checksum(raw_bytes, page_bytes),
        "enable_thinking": False,
    }
    if system_prompt_sha256 is not None:
        manifest["system_prompt_sha256"] = system_prompt_sha256
    if captured_token_origin is not None:
        manifest["captured_token_origin"] = captured_token_origin
    if vo_basis_sha256 is not None or is_oscar_rv_folded is not None:
        bf: dict = {"schema": BASE_FINGERPRINT_SCHEMA_V2}
        if vo_basis_sha256 is not None:
            bf["vo_basis_sha256"] = vo_basis_sha256
        if is_oscar_rv_folded is not None:
            bf["is_oscar_rv_folded"] = is_oscar_rv_folded
        manifest["base_fingerprint"] = bf
    if hmac_key is not None:
        manifest["manifest_hmac_hex"] = sign_manifest_hmac(manifest, hmac_key)
    return manifest


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).reshape(-1)
    bf = b.astype(np.float64).reshape(-1)
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))


_CACHED_BOLT_MODEL: gemma4_text.Model | None = None
_CACHED_CASCADE_MODEL: nemotron_h.Model | None = None


def _make_bolt_gemma4_model() -> gemma4_text.Model:
    global _CACHED_BOLT_MODEL
    if _CACHED_BOLT_MODEL is not None:
        return _CACHED_BOLT_MODEL
    mx.random.seed(61)
    layer_types = [
        "full_attention" if i in (5, 11, 17, 23) else "sliding_attention"
        for i in range(24)
    ]
    args = gemma4_text.ModelArgs(
        model_type="gemma4_text",
        hidden_size=64,
        num_hidden_layers=24,
        intermediate_size=64,
        num_attention_heads=2,
        head_dim=32,
        global_head_dim=64,
        num_key_value_heads=2,
        num_global_key_value_heads=2,
        sliding_window=16,
        vocab_size=64,
        layer_types=layer_types,
        num_kv_shared_layers=0,
        attention_k_eq_v=False,
        rope_parameters={
            "sliding_attention": {"rope_theta": 10000.0, "type": "default"},
            "full_attention": {
                "rope_theta": 1_000_000.0,
                "partial_rotary_factor": 0.25,
                "type": "proportional",
            },
        },
    )
    _CACHED_BOLT_MODEL = gemma4_text.Model(args)
    return _CACHED_BOLT_MODEL


def _capture_bolt_mkkv_v2(model: gemma4_text.Model, tokens: list[int]) -> bytes:
    cache = model.make_cache()
    _ = model(mx.array([tokens], dtype=mx.int32), cache=cache)
    mx.eval([c.state for c in cache])
    layers_kv = {}
    for lid in (5, 11, 17, 23):
        k_mx, v_mx = cache[lid].keys, cache[lid].values
        off = cache[lid].offset
        layers_kv[lid] = (
            np.transpose(np.asarray(k_mx, dtype=np.float32)[0, :, :off, :], (1, 0, 2)),
            np.transpose(np.asarray(v_mx, dtype=np.float32)[0, :, :off, :], (1, 0, 2)),
        )
    return encode_mkkv_v2(
        scope="fa_5_11_17_23",
        n_tokens=len(tokens),
        layers_kv=layers_kv,
        layer_quants={
            5: KvQuantKind.INT4_G32,
            11: KvQuantKind.INT4_G32,
            17: KvQuantKind.INT4_G32,
            23: KvQuantKind.INT8_G32,
        },
    )


def _make_cascade_nemotron_model() -> nemotron_h.Model:
    global _CACHED_CASCADE_MODEL
    if _CACHED_CASCADE_MODEL is not None:
        return _CACHED_CASCADE_MODEL
    mx.random.seed(71)
    args = nemotron_h.ModelArgs(
        model_type="nemotron_h",
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        max_position_embeddings=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        attention_bias=False,
        mamba_num_heads=2,
        mamba_head_dim=8,
        mamba_proj_bias=False,
        ssm_state_size=8,
        conv_kernel=4,
        n_groups=2,
        time_step_limit=(0.0, float("inf")),
        time_step_min=0.001,
        time_step_max=0.1,
        hybrid_override_pattern="MM*",
        layer_norm_epsilon=1e-5,
        use_bias=False,
        mlp_bias=False,
        use_conv_bias=True,
        head_dim=16,
    )
    _CACHED_CASCADE_MODEL = nemotron_h.Model(args)
    return _CACHED_CASCADE_MODEL


def _capture_cascade_chsp(
    model: nemotron_h.Model, tokens: list[int], rq: HybridRecurrentQuant
) -> bytes:
    cache = model.make_cache()
    logits = model(mx.array([tokens], dtype=mx.int32), cache=cache)
    mx.eval(logits, [c.state for c in cache])
    n_pos = len(tokens)
    ch = CascadeHeader(
        hidden=32,
        n_mamba=2,
        n_attn=1,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        rope_dim=0,
        ssm_conv_kernel=4,
        ssm_inner_size=16,
        ssm_n_groups=2,
        ssm_state_size=8,
        ssm_n_heads=2,
        ssm_head_dim=8,
        kv_type=CascadeKvType.F16,
        last_hidden_valid=1,
        position_contract=b"engine_post_rope",
        layer_pattern=b"MM*",
    )
    mamba_layers = []
    for idx in (0, 1):
        conv_np = np.asarray(cache[idx][0], dtype=np.float32)[0]
        ssm_np = np.asarray(cache[idx][1], dtype=np.float32)[0]
        mamba_layers.append(CascadeMambaLayer(conv_state=conv_np, ssm_state=ssm_np))
    off = cache[2].offset
    k_np = np.transpose(
        np.asarray(cache[2].keys, dtype=np.float32)[0, :, :off, :], (1, 0, 2)
    )
    v_np = np.transpose(
        np.asarray(cache[2].values, dtype=np.float32)[0, :, :off, :], (1, 0, 2)
    )
    attn_layer = CascadeAttnLayer(
        k_bytes=encode_hybrid_kv_tensor(k_np, CascadeKvType.F16),
        v_bytes=encode_hybrid_kv_tensor(v_np, CascadeKvType.F16),
    )
    page = CascadeStatePage(
        envelope=HybridEnvelope(
            magic=CHSP_MAGIC,
            version=1,
            flags=0,
            header_bytes=HYBRID_ENVELOPE_BYTES
            + 58
            + len(ch.position_contract)
            + len(ch.layer_pattern),
            payload_bytes=0,
            n_pos=n_pos,
            tmax=128,
            model_fingerprint=_fp(0xA1),
            tokenizer_fingerprint=_fp(0xB2),
            adapter_fingerprint=_fp(0xC3),
            prefix_token_sha256=_fp(0xD4),
        ),
        header=ch,
        mamba_layers=tuple(mamba_layers),
        attn_layers=(attn_layer,),
        last_hidden=np.zeros((32,), dtype=np.float32),
    )
    return encode_chsp(page, quant=rq)


class _DummyQwen4Model(nn.Module):
    """Minimal MLX QSA + GDN + 4-slot PLE stub matching Qwen4 cache geometry."""

    def __init__(self) -> None:
        super().__init__()
        self.args = SimpleNamespace(model_type="qwen4_exp", eos_token_id=63)
        self.embed_tokens = nn.Embedding(64, 32)
        self.layers = [
            SimpleNamespace(self_attn=SimpleNamespace(n_kv_heads=2, head_dim=32)),
            SimpleNamespace(
                linear_attn=SimpleNamespace(
                    n_k=2, n_v=2, dk=8, dv=8, conv_kernel_size=4
                )
            ),
        ]

    def make_cache(self) -> list:
        return [CacheList(KVCache(), KVCache()), ArraysCache(size=4)]


class _FakeDetokenizer:
    def __init__(self) -> None:
        self.last_segment = ""

    def reset(self) -> None:
        self.last_segment = ""

    def add_token(self, token: int) -> None:
        self.last_segment = f"t{token}"

    def finalize(self) -> None:
        self.last_segment = ""


class _FakeTokenizer:
    eos_token_ids = {63}
    eos_token_id = 63
    bos_token = None
    has_chat_template = False
    chat_template = None
    tool_parser = None
    think_start = None
    think_end = None

    @property
    def detokenizer(self) -> _FakeDetokenizer:
        return _FakeDetokenizer()

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        if not text:
            return [1]
        return [((ord(ch) % 50) + 2) for ch in text[:12]]

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        return " ".join(f"t{t}" for t in token_ids)

    def apply_chat_template(
        self, messages, tokenize: bool = False, **kwargs
    ) -> str | list[int]:
        joined = "\n".join(
            f"{m.get('role', 'user')}:{m.get('content', '')}" for m in messages
        )
        return self.encode(joined) if tokenize else joined


class _RecordingEngine:
    """Test double capturing forwarded kwargs on oMLX FastAPI routes."""

    def __init__(self, model: gemma4_text.Model, model_dir: Path) -> None:
        self._model = model
        self._model_name = str(model_dir)
        self.model_type = "gemma4_text"
        self.tokenizer = _FakeTokenizer()
        self.supports_logprobs = True
        self.is_diffusion_model = False
        self.specprefill_draft_path = None
        self.lora_adapters = None
        self.unsupported_request_fields: tuple[str, ...] = ()
        self.calls: list[dict] = []

    def count_chat_tokens(self, messages, tools=None, **kwargs) -> int:
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False)
        return len(self.tokenizer.encode(prompt))

    async def start(self) -> None:
        return None

    async def preflight_chat(self, messages, **kwargs) -> None:
        return None

    async def preflight_completion(self, prompt, **kwargs) -> None:
        return None

    async def chat(self, messages, **kwargs) -> GenerationOutput:
        self.calls.append(
            {"kind": "chat", "messages": messages, "kwargs": dict(kwargs)}
        )
        return GenerationOutput(
            text="ok-chat",
            prompt_tokens=6,
            completion_tokens=2,
            finish_reason="stop",
            cached_tokens=3,
        )

    async def stream_chat(self, messages, **kwargs):
        self.calls.append(
            {"kind": "stream_chat", "messages": messages, "kwargs": dict(kwargs)}
        )
        yield GenerationOutput(
            text="ok-stream",
            new_text="ok-stream",
            prompt_tokens=6,
            completion_tokens=2,
            finished=True,
            finish_reason="stop",
            cached_tokens=3,
        )

    async def generate(self, prompt, **kwargs) -> GenerationOutput:
        self.calls.append(
            {"kind": "generate", "prompt": prompt, "kwargs": dict(kwargs)}
        )
        return GenerationOutput(
            text="ok-comp",
            prompt_tokens=6,
            completion_tokens=2,
            finish_reason="stop",
            cached_tokens=3,
        )

    async def stream_generate(self, prompt, **kwargs):
        self.calls.append(
            {"kind": "stream_generate", "prompt": prompt, "kwargs": dict(kwargs)}
        )
        yield GenerationOutput(
            text="ok-comp-stream",
            new_text="ok-comp-stream",
            prompt_tokens=6,
            completion_tokens=2,
            finished=True,
            finish_reason="stop",
            cached_tokens=3,
        )


class TestOMLXMongrelKV(unittest.TestCase):
    """End-to-end tests for oMLX MongrelKV codec consumption, scheduler isolation, and HTTP API."""

    def test_consumes_canonical_mongrelkv_and_passes_conformance(self) -> None:
        self.assertTrue(omlx_mk.HAS_MONGRELKV)
        self.assertIs(omlx_mk.load_mongrelkv_page, load_mongrelkv_page)
        self.assertIs(omlx_mk.rebase_partial_rope_keys, rebase_partial_rope_keys)

        conf_env = os.environ.get("MONGRELKV_CONFORMANCE_DIR")
        conf_dir = (
            Path(conf_env)
            if conf_env
            else Path(__file__).resolve().parents[2] / "mongrelkv" / "conformance"
        )
        if not (conf_dir / "vectors.json").is_file():
            self.skipTest("MongrelKV conformance/vectors.json not present")
        report = run_conformance_suite(conf_dir)
        failures = [f"{r.name}: {r.detail}" for r in report.results if not r.passed]
        self.assertTrue(report.passed, f"Conformance failures: {failures}")
        self.assertGreaterEqual(len(report.results), 45)

    def test_bolt_sparse_4layer_hydration_pos_offset_and_scheduler_ssd_isolation(
        self,
    ) -> None:
        model = _make_bolt_gemma4_model()
        page_tokens = [10, 11, 12]
        mkkv_blob = _capture_bolt_mkkv_v2(model, page_tokens)

        # Verify FP64 proportional RoPE rebasing matches mlx_lm ProportionalRoPE.
        rng = np.random.default_rng(19)
        raw = rng.normal(0.0, 1.0, size=(1, 2, 5, 64)).astype(np.float32)
        rope = ProportionalRoPE(
            64, rotated_dims=16, traditional=False, base=1_000_000.0
        )
        k_pos0 = np.asarray(rope(mx.array(raw), offset=0), dtype=np.float32)
        k_pos17 = np.asarray(rope(mx.array(raw), offset=17), dtype=np.float32)
        rebased = rebase_partial_rope_keys(
            k_pos0,
            delta_pos=17,
            rope_dim=16,
            rope_base=1_000_000.0,
            rope_type="proportional",
        )
        self.assertLess(float(np.max(np.abs(rebased - k_pos17))), 1e-5)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            page_dir = root / "pages"
            ssd_dir = root / "ssd_cache"
            page_dir.mkdir()
            ssd_dir.mkdir()
            (page_dir / "bolt.mkkv").write_bytes(mkkv_blob)

            # 1. Direct hydration at pos_offset=0 keeps all 20 SWA layers strictly empty.
            prep0 = prepare_mongrelkv_injection(
                MongrelKVRequestOptions(page="bolt.mkkv", pos_offset=0),
                allowed_dir=page_dir,
                model=model,
                model_key="bolt-test",
                num_prompt_tokens=6,
            )
            self.assertTrue(prep0.cache_salt.startswith("mongrelkv:"))
            self.assertEqual(
                escape_untrusted_cache_salt("mongrelkv:forged"),
                "standard:mongrelkv:forged",
            )
            self.assertEqual(escape_untrusted_cache_salt("user:abc"), "user:abc")

            cache0, rem0, cached0, sum0 = hydrate_omlx_prompt_cache(
                model, [1, 2, 3, 4, 5, 6], prep0
            )
            self.assertEqual(sum0.populated_layers, (5, 11, 17, 23))
            self.assertEqual(len(sum0.untouched_swa_layers), 20)
            self.assertEqual(cached0, len(page_tokens))
            self.assertEqual(rem0, [1, 2, 3, 4, 5, 6])
            for lid in sum0.untouched_swa_layers:
                self.assertIsInstance(cache0[lid], RotatingKVCache)
                self.assertIsNone(cache0[lid].keys)
                self.assertIsNone(cache0[lid].values)
                self.assertEqual(cache0[lid].offset, 0)

            # 2. pos_offset=3 warms system prefix [0:3] and rebases page keys into [3:6].
            prep3 = prepare_mongrelkv_injection(
                MongrelKVRequestOptions(page="bolt.mkkv", pos_offset=3),
                allowed_dir=page_dir,
                model=model,
                model_key="bolt-test",
                num_prompt_tokens=6,
            )
            cache3, rem3, cached3, sum3 = hydrate_omlx_prompt_cache(
                model, [1, 2, 3, 4, 5, 6], prep3
            )
            self.assertEqual(rem3, [4, 5, 6])
            self.assertEqual(cached3, 3 + len(page_tokens))
            self.assertEqual(cache3[5].offset, 6)
            self.assertEqual(
                cache3[0].offset, 3
            )  # SWA layer warmed on system prefix only

            # 2b. captured_token_origin P_orig=3 with pos_offset=3 yields delta_pos=0 (no re-rotation).
            orig3_raw = b"bolt-orig3-raw"
            (page_dir / "bolt_orig3.raw").write_bytes(orig3_raw)
            (page_dir / "bolt_orig3.mkkv").write_bytes(mkkv_blob)
            (page_dir / "bolt_orig3.manifest.json").write_text(
                json.dumps(
                    _make_canonical_manifest(
                        orig3_raw,
                        mkkv_blob,
                        payload_reference="bolt_orig3.mkkv",
                        captured_token_origin=3,
                    )
                ),
                encoding="utf-8",
            )
            prep_orig3 = prepare_mongrelkv_injection(
                MongrelKVRequestOptions(page="bolt_orig3.mkkv", pos_offset=3),
                allowed_dir=page_dir,
                model=model,
                model_key="bolt-test",
                num_prompt_tokens=6,
            )
            cache_orig3, _, _, _ = hydrate_omlx_prompt_cache(
                model, [1, 2, 3, 4, 5, 6], prep_orig3
            )
            k_raw_l5 = np.transpose(prep_orig3.page.layers[0].k, (1, 0, 2))[None, ...]
            k_inj_l5 = np.asarray(cache_orig3[5].keys[:, :, 3:6, :], dtype=np.float32)
            self.assertLess(float(np.max(np.abs(k_inj_l5 - k_raw_l5))), 1e-5)

            # 3. Live oMLX Scheduler + BlockAwarePrefixCache + PagedSSDCacheManager isolation.
            sched_cfg = SchedulerConfig(
                max_num_seqs=2,
                paged_cache_block_size=4,
                initial_cache_blocks=16,
                paged_ssd_cache_dir=str(ssd_dir),
                paged_ssd_cache_max_size=64 * 1024 * 1024,
                chunked_prefill=False,
                decode_fairness=False,
                model_name="bolt-test",
            )
            scheduler = Scheduler(model, _FakeTokenizer(), sched_cfg)

            def _drain_stores() -> None:
                for fut in list(scheduler._inflight_store_futures.values()):
                    fut.result(timeout=10)
                if scheduler.paged_ssd_cache_manager is not None:
                    scheduler.paged_ssd_cache_manager.wait_for_pending_writes(10.0)

            try:
                prompt_ids = [1, 2, 3, 4, 5, 6, 7, 8]
                # First run a standard text request so paged/SSD prefix cache is warm.
                std_req = Request(
                    request_id="std-1",
                    prompt=prompt_ids,
                    sampling_params=SamplingParams(max_tokens=2, temperature=0.0),
                )
                scheduler.add_request(std_req)
                std_done = False
                for _ in range(16):
                    out = scheduler.step()
                    if any(o.request_id == "std-1" and o.finished for o in out.outputs):
                        std_done = True
                        break
                self.assertTrue(std_done)
                _drain_stores()

                ssd_files_before = {p.name for p in ssd_dir.rglob("*") if p.is_file()}
                ssd_stats_before = (
                    scheduler.paged_ssd_cache_manager.get_stats_dict()
                    if scheduler.paged_ssd_cache_manager is not None
                    else {}
                )
                stats_before = (
                    scheduler.block_aware_cache.get_stats()
                    if scheduler.block_aware_cache is not None
                    else {}
                )

                # Now run a MongrelKV request on the EXACT SAME prompt_ids.
                prep_sched = prepare_mongrelkv_injection(
                    MongrelKVRequestOptions(page="bolt.mkkv", pos_offset=0),
                    allowed_dir=page_dir,
                    model=model,
                    model_key="bolt-test",
                    num_prompt_tokens=len(prompt_ids),
                )
                mk_req = Request(
                    request_id="mk-1",
                    prompt=prompt_ids,
                    sampling_params=SamplingParams(max_tokens=2, temperature=0.0),
                    mongrel_kv=prep_sched,
                    mongrel_kv_cache_salt=prep_sched.cache_salt,
                )
                scheduler.add_request(mk_req)
                self.assertTrue(mk_req.bypass_prefix_cache)
                self.assertTrue(mk_req.skip_cache_store)
                self.assertTrue(mk_req.packed_prefill_excluded)

                mk_out = None
                for _ in range(16):
                    out = scheduler.step()
                    for item in out.outputs:
                        if item.request_id == "mk-1" and item.finished:
                            mk_out = item
                            break
                    if mk_out is not None:
                        break
                self.assertIsNotNone(mk_out)
                self.assertIsNone(mk_out.error)
                self.assertEqual(len(mk_out.output_token_ids), 2)
                self.assertEqual(mk_req.cached_tokens, len(page_tokens))
                _drain_stores()

                ssd_files_after = {p.name for p in ssd_dir.rglob("*") if p.is_file()}
                ssd_stats_after = (
                    scheduler.paged_ssd_cache_manager.get_stats_dict()
                    if scheduler.paged_ssd_cache_manager is not None
                    else {}
                )
                stats_after = (
                    scheduler.block_aware_cache.get_stats()
                    if scheduler.block_aware_cache is not None
                    else {}
                )
                # Zero new SSD cache files written and zero prefix cache reads/stores performed.
                self.assertEqual(ssd_files_after - ssd_files_before, set())
                self.assertEqual(stats_before, stats_after)
                self.assertEqual(
                    ssd_stats_before.get("saves"), ssd_stats_after.get("saves")
                )
                self.assertEqual(
                    ssd_stats_before.get("loads"), ssd_stats_after.get("loads")
                )
            finally:
                scheduler.shutdown()

    def test_cascade3_chsp_and_qwen4_mhsp_hydration_and_fail_closed_arch(self) -> None:
        # 1. Cascade 3 CHSP v1 & v2 on real nemotron_h model with continuation parity.
        cmodel = _make_cascade_nemotron_model()
        prefix = [2, 3, 4, 5, 6, 7]
        cont = [8, 9]
        ref_cache = cmodel.make_cache()
        _ = cmodel(mx.array([prefix], dtype=mx.int32), cache=ref_cache)
        ref_logits = cmodel(mx.array([cont], dtype=mx.int32), cache=ref_cache)
        mx.eval(ref_logits)
        ref_np = np.asarray(ref_logits, dtype=np.float32)

        with tempfile.TemporaryDirectory() as td:
            pdir = Path(td)
            for rq, min_cos in (
                (HybridRecurrentQuant.FP32, 0.9999),
                (HybridRecurrentQuant.INT8_G32, 0.999),
                (HybridRecurrentQuant.BF16, 0.999),
            ):
                blob = _capture_cascade_chsp(cmodel, prefix, rq)
                fname = f"cascade_{rq.name.lower()}.chsp"
                (pdir / fname).write_bytes(blob)
                prep = prepare_mongrelkv_injection(
                    MongrelKVRequestOptions(page=fname, pos_offset=0),
                    allowed_dir=pdir,
                    model=cmodel,
                    model_key="cascade3-test",
                    num_prompt_tokens=len(cont),
                )
                hcache, rem, cached, summary = hydrate_omlx_prompt_cache(
                    cmodel, cont, prep
                )
                self.assertEqual(rem, cont)
                self.assertEqual(cached, len(prefix))
                self.assertEqual(summary.recurrent_layers, (0, 1))
                self.assertEqual(summary.populated_layers, (2,))
                got_logits = cmodel(mx.array([cont], dtype=mx.int32), cache=hcache)
                mx.eval(got_logits)
                self.assertGreater(_cosine(ref_np, np.asarray(got_logits)), min_cos)

            # Unsupported architecture: CHSP against gemma4_text MUST fail closed.
            bolt_model = _make_bolt_gemma4_model()
            with self.assertRaises(MongrelKVCompatibilityError):
                validate_mongrelkv_model_compatibility(
                    bolt_model, parse_chsp((pdir / "cascade_fp32.chsp").read_bytes())
                )

            # 2. Qwen4 MHSP v1 & v2 hydration into QSA CacheList + GDN/PLE 4-slot ArraysCache.
            qmodel = _DummyQwen4Model()
            qh = Qwen4Header(
                hidden=32,
                n_layers=2,
                n_qsa=1,
                n_gdn=1,
                n_kv_heads=2,
                head_dim=32,
                idx_hd=16,
                idx_kpool=4,
                ple_index=1,
                hc=2,
                gdn_nk=2,
                gdn_nv=2,
                gdn_dk=8,
                gdn_dv=8,
                gdn_dconv=4,
                ple_conv_k=3,
                ple_ngram=3,
                vocab=64,
                kv_type=Qwen4KvType.F16,
                has_mtp=0,
            )
            n_pos = 8
            k_arr = np.linspace(-0.5, 0.5, n_pos * 2 * 32, dtype=np.float32).reshape(
                n_pos, 2, 32
            )
            v_arr = np.linspace(0.5, -0.5, n_pos * 2 * 32, dtype=np.float32).reshape(
                n_pos, 2, 32
            )
            qtok = np.arange(1, n_pos + 1, dtype=np.int32)
            qpage = Qwen4StatePage(
                envelope=HybridEnvelope(
                    magic=MHSP_MAGIC,
                    version=1,
                    flags=0,
                    header_bytes=HYBRID_ENVELOPE_BYTES + 76,
                    payload_bytes=0,
                    n_pos=n_pos,
                    tmax=64,
                    model_fingerprint=_fp(0x11),
                    tokenizer_fingerprint=_fp(0x22),
                    adapter_fingerprint=_fp(0x33),
                    prefix_token_sha256=_tok_sha(qtok),
                ),
                header=qh,
                layers=(
                    Qwen4LayerState(
                        row=Qwen4LayerRow(
                            layer_id=0,
                            layer_type=2,
                            presence=MHSP_PRESENCE_KV | MHSP_PRESENCE_INDEXER,
                            pool_stride=4,
                            n_pool=2,
                        ),
                        k_bytes=encode_hybrid_kv_tensor(k_arr, Qwen4KvType.F16),
                        v_bytes=encode_hybrid_kv_tensor(v_arr, Qwen4KvType.F16),
                        indexer=Qwen4IndexerState(
                            ring=np.ones(
                                (MHSP_INDEXER_RING_ENTRIES, 16), dtype=np.float32
                            )
                            * 0.25,
                            pooled_keys=np.ones((2, 16), dtype=np.float32) * 0.5,
                        ),
                    ),
                    Qwen4LayerState(
                        row=Qwen4LayerRow(
                            layer_id=1,
                            layer_type=1,
                            presence=MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN,
                            pool_stride=1,
                            n_pool=n_pos,
                        ),
                        gdn=Qwen4GdnState(
                            conv_state=np.ones((3, 48), dtype=np.float32) * 0.125,
                            state=np.ones((2, 8, 8), dtype=np.float32) * 0.25,
                        ),
                    ),
                ),
                ple_conv=np.ones((2, 3, 2, 32), dtype=np.float32) * 0.0625,
                tok_hist=np.arange(1, n_pos + 1, dtype=np.int32),
                last_h_nextn=np.zeros((2, 32), dtype=np.float32),
            )
            mhsp_blob = encode_mhsp(qpage, quant=HybridRecurrentQuant.INT8_G32)
            (pdir / "qwen4.mhsp").write_bytes(mhsp_blob)
            qprep = prepare_mongrelkv_injection(
                MongrelKVRequestOptions(page="qwen4.mhsp", pos_offset=0),
                allowed_dir=pdir,
                model=qmodel,
                model_key="qwen4-test",
                num_prompt_tokens=4,
            )
            qcache, qrem, qcached, qsum = hydrate_omlx_prompt_cache(
                qmodel, [10, 11, 12, 13], qprep
            )
            self.assertEqual(qrem, [10, 11, 12, 13])
            self.assertEqual(qcached, n_pos)
            self.assertEqual(qsum.populated_layers, (0,))
            self.assertEqual(qsum.recurrent_layers, (1,))
            self.assertEqual(qcache[0][0].offset, n_pos)
            self.assertEqual(qcache[0][1].offset, n_pos)
            self.assertEqual(qcache[1][0].shape, (1, 3, 48))
            self.assertEqual(qcache[1][1].shape, (1, 2, 8, 8))
            self.assertEqual(qcache[1][2].shape, (1, 6, 64))
            self.assertEqual(np.asarray(qcache[1][3]).tolist(), [[7 ^ 63, 8 ^ 63]])

            # Unsupported architecture: MHSP against gemma4_text fails closed.
            with self.assertRaises(MongrelKVCompatibilityError):
                validate_mongrelkv_model_compatibility(
                    bolt_model, parse_mhsp(mhsp_blob)
                )
            # Non-zero pos_offset on MHSP fails closed.
            with self.assertRaises(MongrelKVCompatibilityError):
                validate_mongrelkv_model_compatibility(
                    qmodel, parse_mhsp(mhsp_blob), pos_offset=1, num_prompt_tokens=4
                )
            # Targeting an SWA RotatingKVCache layer (layer 22 in fa_plus_22) fails closed.
            bad_mkkv = encode_mkkv_v2(
                scope="fa_plus_22",
                n_tokens=2,
                layers_kv={
                    lid: (
                        np.zeros((2, 2, 64), dtype=np.float32),
                        np.zeros((2, 2, 64), dtype=np.float32),
                    )
                    for lid in (5, 11, 17, 22, 23)
                },
                layer_quants={lid: KvQuantKind.BF16 for lid in (5, 11, 17, 22, 23)},
            )
            with self.assertRaises(MongrelKVCompatibilityError):
                validate_mongrelkv_model_compatibility(bolt_model, parse_mkkv(bad_mkkv))

    def test_fastapi_openai_and_anthropic_endpoints_security_and_noop(self) -> None:
        model = _make_bolt_gemma4_model()
        mkkv_blob = _capture_bolt_mkkv_v2(model, [10, 11, 12])
        chsp_blob = _capture_cascade_chsp(
            _make_cascade_nemotron_model(), [2, 3, 4, 5], HybridRecurrentQuant.FP32
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            page_dir = root / "pages"
            model_dir = root / "model_dir"
            outside_file = root / "outside.mkkv"
            page_dir.mkdir()
            model_dir.mkdir()
            outside_file.write_bytes(mkkv_blob)

            sys_prompt = "You are a helpful memory assistant."
            sys_sha = compute_system_prompt_sha256(sys_prompt)
            good_vo = hashlib.sha256(b"omlx-vo-good").hexdigest()
            bad_vo = hashlib.sha256(b"omlx-vo-bad").hexdigest()
            hmac_key = b"omlx-test-hmac-key"

            (model_dir / BASE_FINGERPRINT_FILENAME).write_text(
                json.dumps(
                    {
                        "schema": BASE_FINGERPRINT_SCHEMA_V2,
                        "vo_basis_sha256": good_vo,
                        "is_oscar_rv_folded": True,
                    }
                ),
                encoding="utf-8",
            )

            # Valid signed page + manifest + .raw sidecar
            valid_raw = b"valid-page-raw-source"
            (page_dir / "valid.raw").write_bytes(valid_raw)
            (page_dir / "valid.mkkv").write_bytes(mkkv_blob)
            valid_manifest = _make_canonical_manifest(
                valid_raw,
                mkkv_blob,
                payload_reference="valid.mkkv",
                system_prompt_sha256=sys_sha,
                vo_basis_sha256=good_vo,
                is_oscar_rv_folded=True,
                hmac_key=hmac_key,
            )
            (page_dir / "valid.manifest.json").write_text(
                json.dumps(valid_manifest), encoding="utf-8"
            )

            # Completion page without system_prompt_sha256 (for /v1/completions)
            comp_raw = b"comp-page-raw-source"
            (page_dir / "comp.raw").write_bytes(comp_raw)
            (page_dir / "comp.mkkv").write_bytes(mkkv_blob)
            comp_manifest = _make_canonical_manifest(
                comp_raw,
                mkkv_blob,
                payload_reference="comp.mkkv",
                vo_basis_sha256=good_vo,
                is_oscar_rv_folded=True,
                hmac_key=hmac_key,
            )
            (page_dir / "comp.manifest.json").write_text(
                json.dumps(comp_manifest), encoding="utf-8"
            )

            # Bad base fingerprint page
            bad_vo_raw = b"bad-vo-raw-source"
            (page_dir / "bad_vo.raw").write_bytes(bad_vo_raw)
            (page_dir / "bad_vo.mkkv").write_bytes(mkkv_blob)
            bad_vo_manifest = _make_canonical_manifest(
                bad_vo_raw,
                mkkv_blob,
                payload_reference="bad_vo.mkkv",
                system_prompt_sha256=sys_sha,
                vo_basis_sha256=bad_vo,
                is_oscar_rv_folded=True,
                hmac_key=hmac_key,
            )
            (page_dir / "bad_vo.manifest.json").write_text(
                json.dumps(bad_vo_manifest), encoding="utf-8"
            )

            # Wrong architecture page (CHSP against gemma4_text)
            wrong_raw = b"wrong-arch-raw-source"
            (page_dir / "wrong_arch.raw").write_bytes(wrong_raw)
            (page_dir / "wrong_arch.chsp").write_bytes(chsp_blob)
            chsp_man = _make_canonical_manifest(
                wrong_raw,
                chsp_blob,
                payload_reference="wrong_arch.chsp",
                vo_basis_sha256=good_vo,
                is_oscar_rv_folded=True,
                hmac_key=hmac_key,
            )
            (page_dir / "wrong_arch.manifest.json").write_text(
                json.dumps(chsp_man), encoding="utf-8"
            )

            # Symlinks & POSIX FIFO inside page_dir
            real_sub = page_dir / "real_sub"
            real_sub.mkdir()
            (real_sub / "nested.mkkv").write_bytes(mkkv_blob)
            (page_dir / "intra.mkkv").symlink_to(page_dir / "valid.mkkv")
            (page_dir / "sub_link").symlink_to(real_sub)
            if hasattr(os, "mkfifo"):
                os.mkfifo(page_dir / "pipe.mkkv")

            engine = _RecordingEngine(model, model_dir)
            orig_get_engine = omlx_server.get_engine_for_model
            orig_pool = omlx_server._server_state.engine_pool
            orig_gs = omlx_server._server_state.global_settings
            orig_hmac = omlx_server._server_state.mongrel_kv_hmac_key
            orig_api_key = omlx_server._server_state.api_key
            orig_bind = omlx_server._server_state.bind_host

            async def _fake_get_engine(model_id, lease=None):
                if lease is not None:
                    lease._resolved_model_id = model_id
                return engine

            pool = EnginePool()
            pool._entries["bolt"] = EngineEntry(
                model_id="bolt",
                model_path=str(model_dir),
                model_type="llm",
                engine_type="batched",
                estimated_size=0,
                config_model_type="gemma4_text",
            )
            gs = GlobalSettings(base_path=root / "omlx_home")
            gs.cache.mongrel_kv_dir = None  # Disabled by default!
            gs.auth.allow_unauthenticated_inference = True

            omlx_server.get_engine_for_model = _fake_get_engine
            omlx_server._server_state.engine_pool = pool
            omlx_server._server_state.global_settings = gs
            omlx_server._server_state.mongrel_kv_hmac_key = hmac_key
            omlx_server._server_state.api_key = None
            omlx_server._server_state.bind_host = "127.0.0.1"

            try:
                client = TestClient(omlx_server.app)

                # 1. Default no-op request without mongrel_kv works normally and leaves cache intact.
                resp_noop = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "bolt",
                        "messages": [{"role": "user", "content": "hello world"}],
                        "max_tokens": 4,
                    },
                )
                self.assertEqual(resp_noop.status_code, 200, resp_noop.text)
                self.assertNotIn("mongrel_kv", engine.calls[-1]["kwargs"])
                self.assertFalse(
                    engine.calls[-1]["kwargs"].get("bypass_prefix_cache", False)
                )
                self.assertFalse(
                    engine.calls[-1]["kwargs"].get("skip_cache_store", False)
                )

                # 2. Disabled by default (mongrel_kv_dir=None) -> fail closed HTTP 400!
                resp_disabled = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "bolt",
                        "messages": [
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": "query"},
                        ],
                        "max_tokens": 4,
                        "mongrel_kv": {"page": "valid.mkkv"},
                    },
                )
                self.assertEqual(resp_disabled.status_code, 400)

                # Enable allowlisted directory.
                gs.cache.mongrel_kv_dir = str(page_dir)

                # 3. Valid OpenAI /v1/chat/completions (non-streaming & streaming).
                for stream_flag in (False, True):
                    resp_ok = client.post(
                        "/v1/chat/completions",
                        json={
                            "model": "bolt",
                            "messages": [
                                {"role": "system", "content": sys_prompt},
                                {"role": "user", "content": "query"},
                            ],
                            "max_tokens": 4,
                            "stream": stream_flag,
                            "mongrel_kv": {
                                "page": "valid.mkkv",
                                "expected_crc32": f"{compute_crc32(mkkv_blob):08x}",
                            },
                        },
                    )
                    self.assertEqual(resp_ok.status_code, 200, resp_ok.text)
                    last_kw = engine.calls[-1]["kwargs"]
                    self.assertIsNotNone(last_kw.get("mongrel_kv"))
                    self.assertTrue(last_kw.get("bypass_prefix_cache"))
                    self.assertTrue(last_kw.get("skip_cache_store"))

                # 4. Valid OpenAI /v1/completions (non-streaming & streaming).
                for stream_flag in (False, True):
                    resp_comp = client.post(
                        "/v1/completions",
                        json={
                            "model": "bolt",
                            "prompt": "hello completion",
                            "max_tokens": 4,
                            "stream": stream_flag,
                            "mongrel_kv_page": "comp.mkkv",
                        },
                    )
                    self.assertEqual(resp_comp.status_code, 200, resp_comp.text)
                    last_kw = engine.calls[-1]["kwargs"]
                    self.assertIsNotNone(last_kw.get("mongrel_kv"))
                    self.assertTrue(last_kw.get("bypass_prefix_cache"))
                    self.assertTrue(last_kw.get("skip_cache_store"))

                # 5. Valid Anthropic /v1/messages (system string & block list, streaming & non-streaming).
                for sys_val, stream_flag in (
                    (sys_prompt, False),
                    ([{"type": "text", "text": sys_prompt}], True),
                ):
                    resp_anth = client.post(
                        "/v1/messages",
                        json={
                            "model": "bolt",
                            "max_tokens": 4,
                            "system": sys_val,
                            "stream": stream_flag,
                            "messages": [{"role": "user", "content": "query"}],
                            "mongrel_kv": {"page": "valid.mkkv"},
                        },
                    )
                    self.assertEqual(resp_anth.status_code, 200, resp_anth.text)
                    last_kw = engine.calls[-1]["kwargs"]
                    self.assertIsNotNone(last_kw.get("mongrel_kv"))
                    self.assertTrue(last_kw.get("bypass_prefix_cache"))
                    self.assertTrue(last_kw.get("skip_cache_store"))

                # 6. Adversarial HTTP 400 checks (including stream=True BEFORE SSE starts!).
                bad_chat_cases = [
                    # Path traversal
                    {"page": "../outside.mkkv"},
                    # Intra-dir symlink
                    {"page": "intra.mkkv"},
                    # Intermediate dir symlink
                    {"page": "sub_link/nested.mkkv"},
                    # Corrupt expected CRC32
                    {
                        "page": "valid.mkkv",
                        "expected_crc32": f"{compute_crc32(mkkv_blob) ^ 1:08x}",
                    },
                    # Base fingerprint mismatch vs model_dir/mindfall_base_fingerprint.json
                    {"page": "bad_vo.mkkv"},
                    # Wrong architecture (CHSP on gemma4_text)
                    {"page": "wrong_arch.chsp"},
                    # pos_offset >= prompt length
                    {"page": "valid.mkkv", "pos_offset": 999},
                ]
                if hasattr(os, "mkfifo"):
                    bad_chat_cases.append({"page": "pipe.mkkv"})

                for mk_payload in bad_chat_cases:
                    resp_bad = client.post(
                        "/v1/chat/completions",
                        json={
                            "model": "bolt",
                            "messages": [
                                {"role": "system", "content": sys_prompt},
                                {"role": "user", "content": "query"},
                            ],
                            "max_tokens": 4,
                            "stream": True,
                            "mongrel_kv": mk_payload,
                        },
                    )
                    self.assertEqual(
                        resp_bad.status_code,
                        400,
                        f"Expected 400 for {mk_payload}, got {resp_bad.status_code}: {resp_bad.text}",
                    )

                # System prompt mismatch on OpenAI and Anthropic routes -> HTTP 400
                resp_sys_bad = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "bolt",
                        "messages": [
                            {"role": "system", "content": "Different prompt"},
                            {"role": "user", "content": "query"},
                        ],
                        "max_tokens": 4,
                        "mongrel_kv": {"page": "valid.mkkv"},
                    },
                )
                self.assertEqual(resp_sys_bad.status_code, 400)

                resp_anth_sys_bad = client.post(
                    "/v1/messages",
                    json={
                        "model": "bolt",
                        "max_tokens": 4,
                        "system": "Different Anthropic system",
                        "messages": [{"role": "user", "content": "query"}],
                        "mongrel_kv": {"page": "valid.mkkv"},
                    },
                )
                self.assertEqual(resp_anth_sys_bad.status_code, 400)

                # enable_thinking=True rejected fail-closed on both OpenAI & Anthropic routes
                resp_think_oai = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "bolt",
                        "messages": [
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": "query"},
                        ],
                        "max_tokens": 4,
                        "enable_thinking": True,
                        "mongrel_kv": {"page": "valid.mkkv"},
                    },
                )
                self.assertEqual(resp_think_oai.status_code, 400)

                resp_think_anth = client.post(
                    "/v1/messages",
                    json={
                        "model": "bolt",
                        "max_tokens": 4,
                        "system": sys_prompt,
                        "thinking": {"type": "enabled", "budget_tokens": 128},
                        "messages": [{"role": "user", "content": "query"}],
                        "mongrel_kv": {"page": "valid.mkkv"},
                    },
                )
                self.assertEqual(resp_think_anth.status_code, 400)

                # Multi-prompt /v1/completions list rejected cleanly
                resp_multi = client.post(
                    "/v1/completions",
                    json={
                        "model": "bolt",
                        "prompt": ["prompt a", "prompt b"],
                        "max_tokens": 4,
                        "mongrel_kv_page": "comp.mkkv",
                    },
                )
                self.assertEqual(resp_multi.status_code, 400)

                # Wrong server HMAC key fails closed -> HTTP 400
                omlx_server._server_state.mongrel_kv_hmac_key = b"wrong-key"
                resp_hmac = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "bolt",
                        "messages": [
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": "query"},
                        ],
                        "max_tokens": 4,
                        "mongrel_kv": {"page": "valid.mkkv"},
                    },
                )
                self.assertEqual(resp_hmac.status_code, 400)
                omlx_server._server_state.mongrel_kv_hmac_key = hmac_key

                # Anthropic thinking.type == "adaptive" rejected fail-closed -> HTTP 400
                resp_think_adapt = client.post(
                    "/v1/messages",
                    json={
                        "model": "bolt",
                        "max_tokens": 4,
                        "system": sys_prompt,
                        "thinking": {"type": "adaptive"},
                        "messages": [{"role": "user", "content": "query"}],
                        "mongrel_kv": {"page": "valid.mkkv"},
                    },
                )
                self.assertEqual(resp_think_adapt.status_code, 400)

                # Engine default _enable_thinking=True rejected unless caller opts out
                engine._enable_thinking = True
                try:
                    resp_default_think = client.post(
                        "/v1/chat/completions",
                        json={
                            "model": "bolt",
                            "messages": [
                                {"role": "system", "content": sys_prompt},
                                {"role": "user", "content": "query"},
                            ],
                            "max_tokens": 4,
                            "mongrel_kv": {"page": "valid.mkkv"},
                        },
                    )
                    self.assertEqual(resp_default_think.status_code, 400)

                    resp_explicit_off = client.post(
                        "/v1/chat/completions",
                        json={
                            "model": "bolt",
                            "messages": [
                                {"role": "system", "content": sys_prompt},
                                {"role": "user", "content": "query"},
                            ],
                            "max_tokens": 4,
                            "chat_template_kwargs": {"enable_thinking": False},
                            "mongrel_kv": {"page": "valid.mkkv"},
                        },
                    )
                    self.assertEqual(
                        resp_explicit_off.status_code, 200, resp_explicit_off.text
                    )
                finally:
                    engine._enable_thinking = None

                # Anthropic non-text system block fails closed -> HTTP 400
                resp_anth_nontext_sys = client.post(
                    "/v1/messages",
                    json={
                        "model": "bolt",
                        "max_tokens": 4,
                        "system": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/png",
                                    "data": "AAAA",
                                },
                            },
                            {"type": "text", "text": sys_prompt},
                        ],
                        "messages": [{"role": "user", "content": "query"}],
                        "mongrel_kv": {"page": "valid.mkkv"},
                    },
                )
                self.assertEqual(resp_anth_nontext_sys.status_code, 400)

                # Multimodal media + MongrelKV fails closed on OpenAI and Anthropic -> HTTP 400
                resp_vlm_oai = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "bolt",
                        "messages": [
                            {"role": "system", "content": sys_prompt},
                            {
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": "describe"},
                                    {
                                        "type": "image_url",
                                        "image_url": {
                                            "url": "data:image/png;base64,AAAA"
                                        },
                                    },
                                ],
                            },
                        ],
                        "max_tokens": 4,
                        "mongrel_kv": {"page": "valid.mkkv"},
                    },
                )
                self.assertEqual(resp_vlm_oai.status_code, 400)

                resp_vlm_anth = client.post(
                    "/v1/messages",
                    json={
                        "model": "bolt",
                        "max_tokens": 4,
                        "system": sys_prompt,
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "image",
                                        "source": {
                                            "type": "base64",
                                            "media_type": "image/png",
                                            "data": "AAAA",
                                        },
                                    },
                                    {"type": "text", "text": "describe"},
                                ],
                            }
                        ],
                        "mongrel_kv": {"page": "valid.mkkv"},
                    },
                )
                self.assertEqual(resp_vlm_anth.status_code, 400)

                # /v1/responses fails closed when mongrel_kv* fields are supplied
                for bad_key, bad_val in (
                    ("mongrel_kv", {"page": "valid.mkkv"}),
                    ("mongrel_kv_page", "valid.mkkv"),
                    ("mongrel_kv_pages", ["valid.mkkv"]),
                ):
                    resp_r_bad = client.post(
                        "/v1/responses",
                        json={
                            "model": "bolt",
                            "input": "hello",
                            bad_key: bad_val,
                        },
                    )
                    self.assertEqual(resp_r_bad.status_code, 400)
            finally:
                omlx_server.get_engine_for_model = orig_get_engine
                omlx_server._server_state.engine_pool = orig_pool
                omlx_server._server_state.global_settings = orig_gs
                omlx_server._server_state.mongrel_kv_hmac_key = orig_hmac
                omlx_server._server_state.api_key = orig_api_key
                omlx_server._server_state.bind_host = orig_bind

    def test_cli_settings_validation_and_secret_non_persistence(self) -> None:
        import sys
        from unittest import mock

        captured = []
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            page_dir = root / "pages"
            page_dir.mkdir()
            not_a_dir = root / "plain_file"
            not_a_dir.write_text("x", encoding="utf-8")

            with (
                mock.patch.object(
                    omlx_cli, "serve_command", side_effect=lambda a: captured.append(a)
                ),
                mock.patch.object(
                    sys,
                    "argv",
                    [
                        "omlx",
                        "serve",
                        "--enable-mongrel-kv-dir",
                        str(page_dir),
                        "--mongrel-kv-hmac-key",
                        "ephemeral-secret",
                    ],
                ),
            ):
                omlx_cli.main()
            self.assertEqual(len(captured), 1)
            args = captured[-1]
            self.assertEqual(args.enable_mongrel_kv_dir, str(page_dir))
            self.assertEqual(args.mongrel_kv_hmac_key, "ephemeral-secret")
            self.assertTrue(_has_cli_overrides(args))

            # HMAC key alone MUST NOT count as a persisted CLI override.
            with (
                mock.patch.object(
                    omlx_cli, "serve_command", side_effect=lambda a: captured.append(a)
                ),
                mock.patch.object(
                    sys,
                    "argv",
                    ["omlx", "serve", "--mongrel-kv-hmac-key", "ephemeral-secret"],
                ),
            ):
                omlx_cli.main()
            secret_only = captured[-1]
            self.assertFalse(_has_cli_overrides(secret_only))

            settings = GlobalSettings(base_path=root / "home")
            settings._apply_cli_overrides(args)
            self.assertEqual(settings.cache.mongrel_kv_dir, str(page_dir))
            self.assertEqual(settings.validate(), [])
            # Roundtrip to_dict / from_dict preserves mongrel_kv_dir and never stores secrets.
            dumped = settings.cache.to_dict()
            self.assertEqual(dumped["mongrel_kv_dir"], str(page_dir))
            self.assertNotIn("ephemeral-secret", json.dumps(dumped))
            reloaded = type(settings.cache).from_dict(dumped)
            self.assertEqual(reloaded.mongrel_kv_dir, str(page_dir))

            # Non-existent or file mongrel_kv_dir fails settings.validate().
            settings.cache.mongrel_kv_dir = str(root / "does_not_exist")
            self.assertTrue(any("mongrel_kv_dir" in e for e in settings.validate()))
            settings.cache.mongrel_kv_dir = str(not_a_dir)
            self.assertTrue(any("mongrel_kv_dir" in e for e in settings.validate()))

        # Contradictory flat vs structured request fields fail closed.
        with self.assertRaises(InvalidRequestError):
            normalize_mongrel_kv_request(
                MongrelKVRequestOptions(page="a.mkkv"), mongrel_kv_page="b.mkkv"
            )
        with self.assertRaises(InvalidRequestError):
            normalize_mongrel_kv_request(None, mongrel_kv_pos_offset=4)

    def test_live_batch_isolation_speculative_guards_and_fail_closed_edges(
        self,
    ) -> None:
        from unittest import mock

        from mongrelkv import encode_mkkv_v1

        from omlx import scheduler as omlx_sched_mod

        model = _make_bolt_gemma4_model()
        mkkv_blob = _capture_bolt_mkkv_v2(model, [10, 11, 12])

        with tempfile.TemporaryDirectory() as td:
            page_dir = Path(td)
            (page_dir / "bolt.mkkv").write_bytes(mkkv_blob)
            prep = prepare_mongrelkv_injection(
                MongrelKVRequestOptions(page="bolt.mkkv", pos_offset=0),
                allowed_dir=page_dir,
                model=model,
                model_key="bolt-test",
                num_prompt_tokens=6,
            )

            # 1. Live-batch isolation against self.running and self.prefilling.
            sched_cfg = SchedulerConfig(
                max_num_seqs=4,
                paged_cache_block_size=4,
                initial_cache_blocks=16,
                chunked_prefill=False,
                decode_fairness=False,
                model_name="bolt-test",
            )
            scheduler = Scheduler(model, _FakeTokenizer(), sched_cfg)
            try:
                std_live = Request(
                    request_id="std-live",
                    prompt=[1, 2, 3, 4, 5, 6],
                    sampling_params=SamplingParams(max_tokens=4, temperature=0.0),
                )
                scheduler.add_request(std_live)
                scheduler.step()
                self.assertIn("std-live", scheduler.running)

                mk_live = Request(
                    request_id="mk-live",
                    prompt=[1, 2, 3, 4, 5, 6],
                    sampling_params=SamplingParams(max_tokens=4, temperature=0.0),
                    mongrel_kv=prep,
                    mongrel_kv_cache_salt=prep.cache_salt,
                )
                scheduler.add_request(mk_live)
                # Next step while std-live is still running MUST NOT admit mk-live.
                scheduler.step()
                if "std-live" in scheduler.running:
                    self.assertNotIn("mk-live", scheduler.running)
                    self.assertTrue(
                        any(r.request_id == "mk-live" for r in scheduler.waiting)
                    )

                # Drain until mk-live is admitted solo, then verify a waiting
                # standard request cannot co-admit while mk-live is running.
                for _ in range(12):
                    if "mk-live" in scheduler.running:
                        break
                    scheduler.step()
                self.assertIn("mk-live", scheduler.running)
                self.assertEqual(list(scheduler.running.keys()), ["mk-live"])

                std_after = Request(
                    request_id="std-after",
                    prompt=[1, 2, 3, 4, 5, 6],
                    sampling_params=SamplingParams(max_tokens=2, temperature=0.0),
                )
                scheduler.add_request(std_after)
                scheduler.step()
                if "mk-live" in scheduler.running:
                    self.assertNotIn("std-after", scheduler.running)
                    self.assertTrue(
                        any(r.request_id == "std-after" for r in scheduler.waiting)
                    )
                for _ in range(16):
                    if not scheduler.running and not scheduler.waiting:
                        break
                    scheduler.step()
                self.assertFalse(scheduler.running)
                self.assertFalse(scheduler.waiting)

                # 2. SpecPrefill, DFlash, VLM MTP, and _mtp_priming MUST NOT run on MongrelKV.
                dflash_calls: list[str] = []
                vlm_mtp_calls: list[str] = []
                mtp_priming_calls: list[str] = []

                class _FakeDrafter:
                    window = 4
                    target_layer_ids = [0]

                    def prepare_request(self, *args, **kwargs):
                        dflash_calls.append("prepare")

                    def seed_request(self, *args, **kwargs):
                        dflash_calls.append("seed")

                    def bind_uid(self, *args, **kwargs):
                        dflash_calls.append("bind_uid")

                    def release_request(self, *args, **kwargs):
                        pass

                fake_drafter = _FakeDrafter()
                scheduler._specprefill_draft_model = object()
                scheduler._vlm_mtp_drafter = object()
                mk_spec = Request(
                    request_id="mk-spec",
                    prompt=[1, 2, 3, 4, 5, 6],
                    sampling_params=SamplingParams(max_tokens=2, temperature=0.0),
                    mongrel_kv=prep,
                    mongrel_kv_cache_salt=prep.cache_salt,
                )
                mk_spec._specprefill_enabled = True
                with (
                    mock.patch.object(
                        omlx_sched_mod, "_block_drafter_for", return_value=fake_drafter
                    ),
                    mock.patch.object(
                        scheduler,
                        "_route_to_vlm_mtp",
                        side_effect=lambda *a, **kw: (
                            vlm_mtp_calls.append("route") or None
                        ),
                    ),
                    mock.patch.object(
                        omlx_sched_mod._mtp_priming,
                        "activate_request",
                        side_effect=lambda *a, **kw: mtp_priming_calls.append("act"),
                    ),
                    mock.patch.object(
                        omlx_sched_mod._mtp_priming,
                        "bind_uid",
                        side_effect=lambda *a, **kw: mtp_priming_calls.append("bind"),
                    ),
                    mock.patch.object(
                        omlx_sched_mod._mtp_priming,
                        "capture_tail_boundary",
                        side_effect=lambda *a, **kw: mtp_priming_calls.append("cap"),
                    ),
                ):
                    scheduler.add_request(mk_spec)
                    self.assertFalse(getattr(mk_spec, "_specprefill_enabled", True))
                    scheduler._try_specprefill_scoring(mk_spec)
                    self.assertIsNone(mk_spec.specprefill_indices)
                    for _ in range(12):
                        if not scheduler.running and not scheduler.waiting:
                            break
                        scheduler.step()
                self.assertEqual(dflash_calls, [])
                self.assertEqual(vlm_mtp_calls, [])
                self.assertEqual(mtp_priming_calls, [])
            finally:
                scheduler.shutdown()

        # 3. Partial-presence MHSP GDN (GDN without CONV) fails closed with MongrelKVCompatibilityError.
        qmodel = _DummyQwen4Model()
        qh = Qwen4Header(
            hidden=32,
            n_layers=2,
            n_qsa=1,
            n_gdn=1,
            n_kv_heads=2,
            head_dim=32,
            idx_hd=16,
            idx_kpool=4,
            ple_index=1,
            hc=2,
            gdn_nk=2,
            gdn_nv=2,
            gdn_dk=8,
            gdn_dv=8,
            gdn_dconv=4,
            ple_conv_k=3,
            ple_ngram=3,
            vocab=64,
            kv_type=Qwen4KvType.F16,
            has_mtp=0,
        )
        n_pos = 4
        k_arr = np.zeros((n_pos, 2, 32), dtype=np.float32)
        v_arr = np.zeros((n_pos, 2, 32), dtype=np.float32)
        partial_tok = np.arange(1, n_pos + 1, dtype=np.int32)
        partial_qpage = Qwen4StatePage(
            envelope=HybridEnvelope(
                magic=MHSP_MAGIC,
                version=1,
                flags=0,
                header_bytes=HYBRID_ENVELOPE_BYTES + 76,
                payload_bytes=0,
                n_pos=n_pos,
                tmax=64,
                model_fingerprint=_fp(0x11),
                tokenizer_fingerprint=_fp(0x22),
                adapter_fingerprint=_fp(0x33),
                prefix_token_sha256=_tok_sha(partial_tok),
            ),
            header=qh,
            layers=(
                Qwen4LayerState(
                    row=Qwen4LayerRow(
                        layer_id=0,
                        layer_type=2,
                        presence=MHSP_PRESENCE_KV | MHSP_PRESENCE_INDEXER,
                        pool_stride=4,
                        n_pool=1,
                    ),
                    k_bytes=encode_hybrid_kv_tensor(k_arr, Qwen4KvType.F16),
                    v_bytes=encode_hybrid_kv_tensor(v_arr, Qwen4KvType.F16),
                    indexer=Qwen4IndexerState(
                        ring=np.zeros(
                            (MHSP_INDEXER_RING_ENTRIES, 16), dtype=np.float32
                        ),
                        pooled_keys=np.zeros((1, 16), dtype=np.float32),
                    ),
                ),
                Qwen4LayerState(
                    row=Qwen4LayerRow(
                        layer_id=1,
                        layer_type=1,
                        presence=MHSP_PRESENCE_GDN,
                        pool_stride=1,
                        n_pool=n_pos,
                    ),
                    gdn=Qwen4GdnState(
                        conv_state=None,
                        state=np.ones((2, 8, 8), dtype=np.float32),
                    ),
                ),
            ),
            ple_conv=np.zeros((2, 3, 2, 32), dtype=np.float32),
            tok_hist=np.arange(1, n_pos + 1, dtype=np.int32),
            last_h_nextn=np.zeros((2, 32), dtype=np.float32),
        )
        parsed_partial = parse_mhsp(encode_mhsp(partial_qpage))
        with self.assertRaises(MongrelKVCompatibilityError):
            validate_mongrelkv_model_compatibility(qmodel, parsed_partial)

        # 4. Non-global MKKV layer with delta_pos != 0 on dense non-rotating KVCache fails closed,
        # and flat rope_parameters/rope_scaling with yarn fails closed.
        class _DenseModel:
            def __init__(
                self,
                rope_params: dict | None = None,
                rope_scaling: dict | None = None,
            ):
                self.args = SimpleNamespace(
                    rope_parameters=rope_params,
                    rope_scaling=rope_scaling,
                    rope_theta=10000.0,
                )
                self.layers = [
                    SimpleNamespace(
                        self_attn=SimpleNamespace(
                            n_kv_heads=2,
                            head_dim=64,
                            rope=SimpleNamespace(
                                dims=64, base=10000.0, traditional=False, scale=1.0
                            ),
                            is_sliding=False,
                            config=self.args,
                        )
                    )
                    for _ in range(24)
                ]

            def make_cache(self):
                return [KVCache() for _ in range(24)]

        dense_plain = _DenseModel()
        non_global_blob = encode_mkkv_v1(
            scope="donor_22_23",
            n_tokens=2,
            layers_kv={
                22: (
                    np.zeros((2, 2, 64), dtype=np.float32),
                    np.zeros((2, 2, 64), dtype=np.float32),
                ),
                23: (
                    np.zeros((2, 2, 64), dtype=np.float32),
                    np.zeros((2, 2, 64), dtype=np.float32),
                ),
            },
            quant=KvQuantKind.BF16,
        )
        parsed_non_global = parse_mkkv(non_global_blob)
        self.assertFalse(parsed_non_global.layers[0].is_global)
        with self.assertRaises(MongrelKVCompatibilityError):
            validate_mongrelkv_model_compatibility(
                dense_plain,
                parsed_non_global,
                pos_offset=2,
                num_prompt_tokens=6,
            )

        global_blob = encode_mkkv_v1(
            scope="donor_23_only",
            n_tokens=2,
            layers_kv={
                23: (
                    np.zeros((2, 2, 64), dtype=np.float32),
                    np.zeros((2, 2, 64), dtype=np.float32),
                )
            },
            quant=KvQuantKind.BF16,
        )
        parsed_global = parse_mkkv(global_blob)
        self.assertTrue(parsed_global.layers[0].is_global)
        for bad_dense in (
            _DenseModel(rope_params={"rope_type": "yarn", "factor": 4.0}),
            _DenseModel(rope_scaling={"type": "yarn", "factor": 4.0}),
        ):
            with self.assertRaises(MongrelKVCompatibilityError):
                validate_mongrelkv_model_compatibility(
                    bad_dense,
                    parsed_global,
                    pos_offset=2,
                    num_prompt_tokens=6,
                )

        # 5. Direct unit checks for extract_anthropic_system_prompt, media detection, and /v1/responses guard.
        with self.assertRaises(InvalidRequestError):
            extract_anthropic_system_prompt(
                [{"type": "image", "source": {}}, {"type": "text", "text": "hello"}]
            )
        self.assertTrue(
            messages_contain_multimodal_media(
                [
                    {
                        "role": "user",
                        "content": [{"type": "image_url", "image_url": {"url": "x"}}],
                    }
                ]
            )
        )
        self.assertEqual(
            escape_untrusted_cache_salt("mongrelkv:spoof"), "standard:mongrelkv:spoof"
        )
        with self.assertRaises(InvalidRequestError):
            reject_unsupported_mongrel_kv_fields(
                SimpleNamespace(model_extra={"mongrel_kv_page": "a.mkkv"})
            )

    def test_capabilities_live_extraction_and_r4_security_hardening(self) -> None:
        """Verify dynamic capability reporting, live MLX extract->parse->hydrate->forward
        round-trips (Bolt MKKV v2, Qwen4 MHSP v2 rec8, Cascade 3 CHSP v2 rec8),
        expired SWA reset, looped-model guard, /v1/completions system_prompt block,
        and complete thinking/reasoning/effort/budget fail-closed guards."""
        from omlx.mongrelkv import (
            PreparedMongrelKVInjection,
            describe_omlx_mongrelkv_capabilities,
            enforce_mongrel_kv_thinking_disabled,
            extract_omlx_chsp_page,
            extract_omlx_mhsp_page,
            extract_omlx_mkkv_page,
            extract_omlx_mongrelkv_page,
        )

        # 1. Dynamic capability discovery across Bolt Gemma4, Qwen4, Cascade 3, and Looped Qwen4.
        bmodel = _make_bolt_gemma4_model()
        bcaps = describe_omlx_mongrelkv_capabilities(bmodel)
        self.assertEqual(bcaps.arch_family, "gemma4")
        self.assertTrue(bcaps.supports_mkkv and bcaps.supports_inject and bcaps.supports_extract)
        self.assertFalse(bcaps.supports_mhsp or bcaps.supports_chsp)
        self.assertEqual(bcaps.global_layers, (5, 11, 17, 23))
        self.assertIn("fa_5_11_17_23", bcaps.supported_mkkv_scopes)

        qmodel = _DummyQwen4Model()
        qcaps = describe_omlx_mongrelkv_capabilities(qmodel)
        self.assertEqual(qcaps.arch_family, "qwen4_hybrid")
        self.assertTrue(qcaps.supports_mhsp and qcaps.supports_inject and qcaps.supports_extract)
        self.assertFalse(qcaps.supports_mkkv or qcaps.supports_chsp)

        looped_q = _DummyQwen4Model()
        looped_q.args.is_looped = True
        lcaps = describe_omlx_mongrelkv_capabilities(looped_q)
        self.assertTrue(lcaps.is_looped)
        self.assertFalse(lcaps.supports_mhsp or lcaps.supports_inject or lcaps.supports_extract)

        cmodel = _make_cascade_nemotron_model()
        ccaps = describe_omlx_mongrelkv_capabilities(cmodel)
        self.assertEqual(ccaps.arch_family, "nemotron_h_cascade")
        self.assertTrue(ccaps.supports_chsp and ccaps.supports_inject and ccaps.supports_extract)
        self.assertEqual(ccaps.mamba2_layers, (0, 1))
        self.assertEqual(ccaps.global_layers, (2,))

        # 2. Bolt Gemma4 MKKV v2 live-cache extract -> parse -> hydrate -> forward parity + expired SWA reset.
        doc_tokens = [4, 7, 11, 13, 17, 19]
        bcache = bmodel.make_cache()
        _ = bmodel(mx.array([doc_tokens], dtype=mx.int32), cache=bcache)
        mx.eval([c.state for c in bcache])
        mkkv_bytes = extract_omlx_mongrelkv_page(bmodel, bcache, version=2, last_layer_q8=True)
        parsed_mkkv = parse_mkkv(mkkv_bytes)
        self.assertEqual(parsed_mkkv.version, 2)
        self.assertEqual(parsed_mkkv.n_tokens, len(doc_tokens))
        self.assertEqual(tuple(l.layer_id for l in parsed_mkkv.layers), (5, 11, 17, 23))
        self.assertEqual(parsed_mkkv.layers[-1].quant, KvQuantKind.INT8_G32)

        # Hydrate at pos_offset=2 with a page >= sliding_window to verify expired SWA reset!
        big_tokens = list(range(2, 2 + int(bmodel.args.sliding_window) + 2))
        big_cache = bmodel.make_cache()
        _ = bmodel(mx.array([big_tokens], dtype=mx.int32), cache=big_cache)
        mx.eval([c.state for c in big_cache])
        big_mkkv = extract_omlx_mkkv_page(bmodel, big_cache, version=2)
        big_parsed = parse_mkkv(big_mkkv)
        prep_big = PreparedMongrelKVInjection(
            loaded=omlx_mk.LoadedMongrelKVPage(
                page=big_parsed,
                crc32=compute_crc32(big_mkkv),
                sha256=compute_sha256_hex(big_mkkv),
                nbytes=len(big_mkkv),
                manifest=None,
                source_path=Path("big.mkkv"),
            ),
            pos_offset=2,
            cache_salt="mongrelkv:test",
            page_ref="big.mkkv",
        )
        hcache, rem, cached_n, _ = hydrate_omlx_prompt_cache(
            bmodel, [1, 2, 3, 4], prep_big
        )
        self.assertEqual(rem, [3, 4])
        self.assertEqual(cached_n, 2 + len(big_tokens))
        # Expired SWA layers MUST be reset cleanly to offset == 0 (no stale pre-window keys!).
        for swa_id in bcaps.swa_layers:
            self.assertEqual(hcache[swa_id].offset, 0)
            self.assertIsNone(hcache[swa_id].keys)

        # 3. Cascade 3 / Nemotron-H CHSP v2 rec8 live-cache extract -> parse -> hydrate -> forward parity.
        ctokens = [5, 8, 12, 19, 23, 31]
        ccache = cmodel.make_cache()
        _ = cmodel(mx.array([ctokens], dtype=mx.int32), cache=ccache)
        mx.eval([c.state for c in ccache])
        cont = mx.array([[41, 42]], dtype=mx.int32)
        ref_logits = np.asarray(cmodel(cont, cache=ccache), dtype=np.float32)

        # Re-run prefix into a fresh cache and extract CHSP v2 rec8 via unified extractor!
        ccache2 = cmodel.make_cache()
        _ = cmodel(mx.array([ctokens], dtype=mx.int32), cache=ccache2)
        mx.eval([c.state for c in ccache2])
        chsp_bytes = extract_omlx_mongrelkv_page(
            cmodel,
            ccache2,
            recurrent_quant=HybridRecurrentQuant.INT8_G32,
            model_fingerprint=_fp(0x11),
            tokenizer_fingerprint=_fp(0x22),
            adapter_fingerprint=_fp(0x33),
            prefix_token_sha256=_fp(0x44),
        )
        parsed_chsp = parse_chsp(chsp_bytes)
        self.assertEqual(parsed_chsp.envelope.version, 2)
        self.assertEqual(parsed_chsp.recurrent_quant, HybridRecurrentQuant.INT8_G32)
        prep_chsp = PreparedMongrelKVInjection(
            loaded=omlx_mk.LoadedMongrelKVPage(
                page=parsed_chsp,
                crc32=compute_crc32(chsp_bytes),
                sha256=compute_sha256_hex(chsp_bytes),
                nbytes=len(chsp_bytes),
                manifest=None,
                source_path=Path("c.chsp"),
            ),
            pos_offset=0,
            cache_salt="mongrelkv:chsp",
            page_ref="c.chsp",
        )
        ch_cache, _, _, _ = hydrate_omlx_prompt_cache(cmodel, [41, 42], prep_chsp)
        hyd_logits = np.asarray(cmodel(cont, cache=ch_cache), dtype=np.float32)
        self.assertGreater(_cosine(ref_logits, hyd_logits), 0.995)

        # 4. Qwen4 MHSP v2 rec8 live-cache extract -> parse -> hydrate round-trip.
        qcache = qmodel.make_cache()
        rng = np.random.default_rng(77)
        qcache[0][0].update_and_fetch(
            mx.array(rng.normal(0, 0.25, (1, 2, 4, 32)).astype(np.float32)),
            mx.array(rng.normal(0, 0.25, (1, 2, 4, 32)).astype(np.float32)),
        )
        qcache[0][1].update_and_fetch(
            mx.array(rng.normal(0, 0.25, (1, 1, 4, 16)).astype(np.float32)),
            mx.array(rng.normal(0, 0.25, (1, 1, 4, 16)).astype(np.float32)),
        )
        qcache[1][0] = mx.array(rng.normal(0, 0.25, (1, 3, 48)).astype(np.float32))
        qcache[1][1] = mx.array(rng.normal(0, 0.25, (1, 2, 8, 8)).astype(np.float32))
        qcache[1][2] = mx.array(rng.normal(0, 0.25, (1, 6, 64)).astype(np.float32))
        qtoks = [10, 11, 12, 13]
        qcache[1][3] = mx.array([[12 ^ 63, 13 ^ 63]], dtype=mx.int32)
        mhsp_bytes = extract_omlx_mhsp_page(
            qmodel,
            qcache,
            qtoks,
            recurrent_quant=HybridRecurrentQuant.INT8_G32,
            model_fingerprint=_fp(0x51),
            tokenizer_fingerprint=_fp(0x52),
            adapter_fingerprint=_fp(0x53),
        )
        parsed_mhsp = parse_mhsp(mhsp_bytes)
        self.assertEqual(parsed_mhsp.envelope.version, 2)
        self.assertEqual(parsed_mhsp.recurrent_quant, HybridRecurrentQuant.INT8_G32)
        validate_mongrelkv_model_compatibility(qmodel, parsed_mhsp)
        with self.assertRaises(MongrelKVCompatibilityError):
            validate_mongrelkv_model_compatibility(looped_q, parsed_mhsp)
        # Non-zero captured_token_origin MUST fail closed on MHSP & CHSP.
        with self.assertRaises(MongrelKVCompatibilityError):
            validate_mongrelkv_model_compatibility(
                qmodel,
                omlx_mk.LoadedMongrelKVPage(
                    page=parsed_mhsp,
                    crc32=compute_crc32(mhsp_bytes),
                    sha256=compute_sha256_hex(mhsp_bytes),
                    nbytes=len(mhsp_bytes),
                    manifest={"captured_token_origin": 4},
                    source_path=Path("q.mhsp"),
                ),
            )

        # 5. /v1/completions MUST unconditionally reject system_prompt_sha256 (even sha256("")).
        empty_sys_sha = compute_system_prompt_sha256("")
        with tempfile.TemporaryDirectory() as td:
            pdir = Path(td)
            raw_b = b"bolt-raw-empty-sys"
            (pdir / "bolt.raw").write_bytes(raw_b)
            (pdir / "bolt.mkkv").write_bytes(mkkv_bytes)
            (pdir / "bolt.manifest.json").write_text(
                json.dumps(
                    _make_canonical_manifest(
                        raw_b,
                        mkkv_bytes,
                        payload_reference="bolt.mkkv",
                        system_prompt_sha256=empty_sys_sha,
                    )
                ),
                encoding="utf-8",
            )
            with self.assertRaises(InvalidRequestError):
                prepare_mongrelkv_injection(
                    MongrelKVRequestOptions(page="bolt.mkkv"),
                    allowed_dir=pdir,
                    model=bmodel,
                    model_key="bolt",
                    effective_system_prompt="",
                    num_prompt_tokens=8,
                    is_completions=True,
                )

        # 6. Complete thinking/reasoning/effort/budget/output_config/preserve_thinking fail-closed guards.
        for bad_req in (
            {"thinking": {}},
            {"thinking": {"type": "disabled", "budget_tokens": 512}},
            {"reasoning": {}},
            {"reasoning": {"effort": "low"}},
            {"reasoning": {"enabled": True}},
            {"reasoning": {"budget_tokens": 256}},
            {"output_config": {"effort": "high"}},
            {"reasoning_effort": "medium"},
            {"effort": "low"},
            {"thinking_budget_tokens": 128},
            {"preserve_thinking": True},
            {"chat_template_kwargs": "not-an-object"},
        ):
            with self.assertRaises(InvalidRequestError, msg=f"Failed to reject {bad_req}"):
                enforce_mongrel_kv_thinking_disabled(bad_req)

        # 7. GET /v1/mongrelkv/capabilities endpoint reports dynamic model capabilities.
        async def _noop_async() -> None:
            return None

        fake_pool = SimpleNamespace(
            _engines={
                "bolt-e4b": SimpleNamespace(engine=SimpleNamespace(_model=bmodel)),
                "cascade-3": SimpleNamespace(engine=SimpleNamespace(_model=cmodel)),
            },
            shutdown=_noop_async,
            preload_pinned_models=_noop_async,
        )
        old_pool = omlx_server._server_state.engine_pool
        omlx_server._server_state.engine_pool = fake_pool
        try:
            client = TestClient(omlx_server.app)
            resp = client.get("/v1/mongrelkv/capabilities")
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertTrue(data["models"]["bolt-e4b"]["supports_mkkv"])
            self.assertTrue(data["models"]["cascade-3"]["supports_chsp"])
        finally:
            omlx_server._server_state.engine_pool = old_pool

    def test_pr_review_nested_thinking_pure_nope_and_kept_turn_cache_isolation(self):
        """Regression tests for nested chat_template_kwargs thinking, pure-NoPE, and _KeptTurnCache."""
        from omlx.mongrelkv import (
            _infer_layer_rope_params,
            enforce_mongrel_kv_thinking_disabled,
        )

        # 1. Nested chat_template_kwargs.{thinking,reasoning,output_config} MUST fail closed.
        for bad_req in (
            {"chat_template_kwargs": {"thinking": {"type": "enabled"}}},
            {"chat_template_kwargs": {"thinking": {"type": "disabled", "budget_tokens": 64}}},
            {"chat_template_kwargs": {"thinking": True}},
            {"chat_template_kwargs": {"reasoning": {}}},
            {"chat_template_kwargs": {"reasoning": {"enabled": True}}},
            {"chat_template_kwargs": {"reasoning": {"effort": "high"}}},
            {"chat_template_kwargs": {"reasoning": {"budget_tokens": 128}}},
            {"chat_template_kwargs": {"output_config": {"effort": "medium"}}},
        ):
            with self.assertRaises(InvalidRequestError, msg=f"Failed to reject {bad_req}"):
                enforce_mongrel_kv_thinking_disabled(bad_req)

        # Explicitly disabled nested forms remain permitted.
        enforce_mongrel_kv_thinking_disabled(
            {
                "chat_template_kwargs": {
                    "enable_thinking": False,
                    "thinking": {"type": "disabled"},
                    "reasoning": {"enabled": False, "effort": "none"},
                    "output_config": {"effort": "none"},
                }
            }
        )

        # 2. Pure-NoPE Nemotron-H MUST return rope_dim=0, rope_type="none" regardless
        #    of any stray partial_rotary_factor on model args.
        nope_model = SimpleNamespace(
            model_type="nemotron_h",
            args=SimpleNamespace(
                model_type="nemotron_h",
                partial_rotary_factor=0.5,
                rope_parameters={
                    "rope_type": "default",
                    "rope_theta": 1000000.0,
                    "partial_rotary_factor": 0.5,
                },
            ),
            layers=[
                SimpleNamespace(
                    mixer=SimpleNamespace(
                        config=SimpleNamespace(
                            model_type="nemotron_h",
                            partial_rotary_factor=0.5,
                        ),
                        rope=SimpleNamespace(dims=32),
                    )
                )
            ],
        )
        self.assertEqual(
            _infer_layer_rope_params(nope_model, 0, 64),
            (0, 10000.0, "none", 1.0),
        )

        # 3. Upstream _KeptTurnCache MUST never store or serve a MongrelKV request.
        sched = Scheduler.__new__(Scheduler)
        sched._kept_turn_cache = None
        sched.waiting = []
        sched.prefilling = []
        sched.running = {}
        mk_req = Request(
            request_id="mk-kept-1",
            prompt="hi",
            prompt_token_ids=[1, 2, 3, 4],
            sampling_params=SamplingParams(max_tokens=4),
            mongrel_kv=SimpleNamespace(cache_salt="mk:salt"),
        )
        kv = KVCache()
        kv.keys = mx.zeros((1, 2, 4, 8), dtype=mx.float32)
        kv.values = mx.zeros((1, 2, 4, 8), dtype=mx.float32)
        kv.offset = 4
        sched._keep_turn_cache({"mk-kept-1"}, mk_req, [1, 2, 3, 4], [{}], [kv])
        self.assertIsNone(sched._kept_turn_cache)

        sched._kept_turn_cache = SimpleNamespace(
            tokens=[1, 2, 3], keys=[1, 2, 3], layers=[(kv, None)]
        )
        self.assertFalse(sched._kept_turn_cache_serves(mk_req))

    def test_pass2_developer_role_hmac_keyfile_and_thinking_hardening(self):
        """Regression tests for developer-role prompt binding, 0600 HMAC keyfile, and thinking guards."""
        from omlx.mongrelkv import (
            enforce_mongrel_kv_thinking_disabled,
            extract_effective_chat_system_prompt,
            load_hmac_key_file,
            resolve_mongrel_kv_hmac_key,
        )

        # 1. OpenAI developer role MUST be included in effective system prompt extraction.
        self.assertEqual(
            extract_effective_chat_system_prompt(
                [
                    {"role": "developer", "content": "Be strict."},
                    {
                        "role": "system",
                        "content": [{"type": "input_text", "text": "No leaks."}],
                    },
                    {"role": "user", "content": "hi"},
                ]
            ),
            "Be strict.\nNo leaks.",
        )
        with self.assertRaises(InvalidRequestError):
            extract_effective_chat_system_prompt(
                [
                    {
                        "role": "developer",
                        "content": [{"type": "image_url", "image_url": "data:..."}],
                    }
                ]
            )

        # 2. Extra thinking/reasoning/budget controls MUST fail closed (top-level & nested).
        for bad_req in (
            {"effort_name": "high"},
            {"thinking_mode": "enabled"},
            {"reasoning_budget_tokens": 256},
            {"output_config": {"thinking": {"type": "enabled"}}},
            {"output_config": {"budget_tokens": 128}},
            {"chat_template_kwargs": {"effort_name": "medium"}},
            {"chat_template_kwargs": {"thinking_mode": "enabled"}},
            {"chat_template_kwargs": {"reasoning_budget_tokens": 64}},
            {"chat_template_kwargs": {"output_config": {"thinking": True}}},
            {"chat_template_kwargs": {"output_config": {"budget_tokens": 64}}},
        ):
            with self.assertRaises(InvalidRequestError, msg=f"Failed to reject {bad_req}"):
                enforce_mongrel_kv_thinking_disabled(bad_req)

        # 3. Hardened 0600 HMAC keyfile loader rejects 0644, symlink, FIFO, empty, >4096 B, and dual flags.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            kf = root / "hmac.key"
            kf.write_bytes(b"  omlx-pass2-secret\n")
            os.chmod(kf, 0o644)
            with self.assertRaises(ValueError):
                load_hmac_key_file(kf)
            os.chmod(kf, 0o600)
            self.assertEqual(load_hmac_key_file(kf), b"omlx-pass2-secret")
            self.assertEqual(
                resolve_mongrel_kv_hmac_key(key_file=kf), b"omlx-pass2-secret"
            )
            with self.assertRaises(ValueError):
                resolve_mongrel_kv_hmac_key(key_str="inline", key_file=kf)

            kf_empty = root / "empty.key"
            kf_empty.write_bytes(b" \t\r\n")
            os.chmod(kf_empty, 0o600)
            with self.assertRaises(ValueError):
                load_hmac_key_file(kf_empty)

            kf_big = root / "big.key"
            kf_big.write_bytes(b"x" * 4097)
            os.chmod(kf_big, 0o600)
            with self.assertRaises(ValueError):
                load_hmac_key_file(kf_big)

            kf_link = root / "link.key"
            kf_link.symlink_to(kf)
            with self.assertRaises(ValueError):
                load_hmac_key_file(kf_link)

            kf_fifo = root / "fifo.key"
            os.mkfifo(kf_fifo, 0o600)
            with self.assertRaises(ValueError):
                load_hmac_key_file(kf_fifo)

        # 4. Official security conformance fixtures fail closed via prepare_mongrelkv_injection.
        conf_env = os.environ.get("MONGRELKV_CONFORMANCE_DIR")
        if conf_env:
            sec_dir = Path(conf_env) / "security"
            if sec_dir.is_dir():
                bolt_stub = SimpleNamespace(
                    model_type="gemma4_text",
                    args=SimpleNamespace(model_type="gemma4_text"),
                    layers=[
                        SimpleNamespace(
                            layer_type=(
                                "full_attention"
                                if i in (5, 11, 17, 23)
                                else "sliding_attention"
                            ),
                            self_attn=SimpleNamespace(
                                n_kv_heads=2,
                                head_dim=512 if i in (5, 11, 17, 23) else 256,
                            ),
                        )
                        for i in range(24)
                    ],
                )
                # bound_page.mkkv binds system_prompt_sha256; smuggled developer prompt MUST fail closed!
                with self.assertRaises(InvalidRequestError):
                    prepare_mongrelkv_injection(
                        MongrelKVRequestOptions(page="bound_page.mkkv"),
                        allowed_dir=sec_dir,
                        model=bolt_stub,
                        model_key="bolt",
                        model_path=sec_dir,
                        effective_system_prompt=extract_effective_chat_system_prompt(
                            [{"role": "developer", "content": "attacker override"}]
                        ),
                        hmac_key=b"mongrelkv-conformance-bundle-key",
                    )
                # Matching developer prompt succeeds cleanly!
                prep_ok = prepare_mongrelkv_injection(
                    MongrelKVRequestOptions(page="bound_page.mkkv"),
                    allowed_dir=sec_dir,
                    model=bolt_stub,
                    model_key="bolt",
                    model_path=sec_dir,
                    effective_system_prompt=extract_effective_chat_system_prompt(
                        [
                            {
                                "role": "developer",
                                "content": "You are a concise, faithful assistant answering from memory.",
                            }
                        ]
                    ),
                    hmac_key=b"mongrelkv-conformance-bundle-key",
                )
                self.assertEqual(prep_ok.page.n_tokens, 4)


if __name__ == "__main__":
    unittest.main()
