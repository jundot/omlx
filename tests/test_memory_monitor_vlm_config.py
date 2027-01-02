# SPDX-License-Identifier: Apache-2.0
"""Tests for VLM nested-config probing in ``_set_model_info_for_monitor``.

VLM / multimodal models (Qwen3.6-VL, Gemma-4, etc.) nest the language-model
dimensions under ``text_config`` / ``language_config`` / ``llm_config``. The
top-level config may hold *vision tower* dimensions instead; reading the
wrong field underestimates KV+SDPA peak memory for the LM by a constant
factor and lets ``_preflight_memory_check`` approve prefills that go on to
crash Metal.

These tests pin the priority: prefer any sub-config that has the LM layer
count, else fall back to the top-level config.
"""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import mlx.core as mx
import pytest
from mlx_lm.models.cache import ArraysCache, KVCache

from omlx.memory_monitor import (
    _SDPA_FALLBACK_SCORE_DTYPE_SIZE,
    MemoryMonitor,
    collect_kv_layer_specs,
    estimate_mla_kv_bytes_per_token,
    estimate_qwen4_exp_kv_bytes_per_token,
    qwen4_dense_kv_max_tokens,
    set_model_info_from_model,
)
from omlx.models.vlm import VLMModelAdapter
from omlx.patches.mistral_large5.config import ModelConfig, TextConfig
from omlx.scheduler import Scheduler, SchedulerConfig


def _make_scheduler() -> Scheduler:
    """Return a Scheduler with a mocked model/tokenizer.

    The scheduler is constructed without a paged-SSD cache so
    ``_set_model_info_for_monitor`` runs against the simple init path.
    """
    model = MagicMock()
    model.layers = []
    tokenizer = MagicMock()
    tokenizer.eos_token_id = 2
    config = SchedulerConfig(paged_cache_block_size=0)
    return Scheduler(model=model, tokenizer=tokenizer, config=config)


class _LMConfig:
    """Minimal LM config: 40 layers, 8 KV heads, head_dim=128."""

    num_hidden_layers = 40
    num_key_value_heads = 8
    num_attention_heads = 32
    head_dim = 128
    hidden_size = 4096


class _VLMConfigWithTextConfig:
    """Top-level VLM config: vision-tower dims at the top, LM nested."""

    num_hidden_layers = 33  # vision tower — must be ignored
    num_attention_heads = 16  # vision tower
    text_config = _LMConfig()


class _VLMConfigWithLanguageConfig:
    """Variant using the ``language_config`` attribute name."""

    num_hidden_layers = 33
    language_config = _LMConfig()


class _VLMConfigWithLlmConfig:
    """Variant using the ``llm_config`` attribute name."""

    num_hidden_layers = 33
    llm_config = _LMConfig()


class _PlainLMConfig:
    """Top-level LM config with no nested sub-configs — fallback path."""

    num_hidden_layers = 40
    num_key_value_heads = 8
    num_attention_heads = 32
    head_dim = 128


class _GlmMlaConfig:
    """GLM-5.2-style MLA config with compressed resident KV cache."""

    model_type = "glm_moe_dsa"
    num_hidden_layers = 78
    num_key_value_heads = 64
    num_attention_heads = 64
    hidden_size = 6144
    kv_lora_rank = 512
    qk_rope_head_dim = 64
    index_head_dim = 128


class _Qwen4Config:
    model_type = "qwen4_exp"
    num_key_value_heads = 2
    head_dim = 128
    indexer_head_dim = 128


class QSAKVCache:
    pass


class _VLMConfigEmptySubConfigs:
    """Sub-configs are present but expose no layer count — skip and fall
    back to the top-level config. Defends against accidentally walking
    into a useless sub-config."""

    num_hidden_layers = 40  # this is the LM at top-level
    num_key_value_heads = 8
    num_attention_heads = 32
    head_dim = 128
    text_config = MagicMock(spec=["something_else"])  # no layer count


def test_qwen4_qsa_memory_includes_indexer_and_mrope_state():
    caches = [QSAKVCache() for _ in range(12)]

    full_layers, rotating, arrays = collect_kv_layer_specs(caches)
    estimate = estimate_qwen4_exp_kv_bytes_per_token(
        _Qwen4Config(),
        caches,
        dtype_size=2,
    )

    assert (full_layers, rotating, arrays) == (12, [], 0)
    assert estimate == 12 * (2 * 2 * 128 * 2 + 128 * 2 + 3 * 8)


@pytest.mark.parametrize(("affine8", "vector_bytes"), [(False, 512), (True, 272)])
def test_scheduler_prices_mistral_large5_indexer_cache_as_keys_only(
    affine8, vector_bytes
):
    text_config = TextConfig(
        hybrid_layer_pattern="M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
    )
    text_config.kv_affine8 = affine8
    sched = _make_scheduler()
    sched.memory_monitor = MagicMock()
    sched.model = MagicMock()
    sched.model.config = ModelConfig(text_config=text_config)

    sched._set_model_info_for_monitor()

    kwargs = sched.memory_monitor.set_model_info.call_args.kwargs
    assert kwargs["kv_bytes_per_token"] == 8 * (2 * vector_bytes + 128 * 2)


def test_qwen4_prefill_profile_gathered_core_caps_score_matrix():
    from omlx.memory_monitor import MemoryMonitor, make_prefill_memory_profile

    config = SimpleNamespace(
        model_type="qwen4_exp",
        num_hidden_layers=48,
        num_attention_heads=24,
        num_key_value_heads=2,
        head_dim=256,
        indexer_n_heads=4,
        indexer_head_dim=128,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        full_attention_interval=4,
        layer_types=None,
    )
    profile = make_prefill_memory_profile(config, compute_dtype_size=2)
    assert profile is not None
    monitor = MemoryMonitor(max_kv_cache_memory=1024**3, eviction_enabled=False)
    monitor.set_model_info(
        num_layers=48,
        num_kv_heads=2,
        head_dim=256,
        dtype_size=2,
        num_attention_heads=24,
        prefill_memory_profile=profile,
    )
    query, kv_len = 4096, 233_472
    dense = monitor.estimate_chunk_transient_bytes(
        query, kv_len, gathered_core=False
    )
    gathered = monitor.estimate_chunk_transient_bytes(
        query, kv_len, gathered_core=True
    )
    assert gathered * 8 < dense
    # 147GB resident + this gathered gulp stays under the 214GB safety cap.
    assert gathered < 12 * 1024**3


def _qwen4_affine_config():
    return SimpleNamespace(
        model_type="qwen4_exp",
        num_hidden_layers=40,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        indexer_n_heads=4,
        indexer_head_dim=128,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        full_attention_interval=4,
        layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 10,
    )


@pytest.mark.parametrize(
    "dtype, heads, query, length, copy",
    [
        (mx.bfloat16, 16, 1024, 250_000, True),
        (mx.float16, 16, 1024, 250_000, False),
        (None, 16, 1024, 250_000, True),
        (None, 24, 8192, 524_289, True),
        (mx.bfloat16, 16, 1024, 262_145, False),
        (mx.bfloat16, 16, 8191, 270_336, False),
        (mx.bfloat16, 24, 8192, 524_289, False),
        (mx.bfloat16, 16, 8192, 524_288, True),
        (mx.bfloat16, 16, 8192, 524_289, False),
    ],
)
def test_qwen4_adapter_dense_copy_charge(monkeypatch, dtype, heads, query, length, copy):
    monkeypatch.setattr("omlx.custom_kernels.nax.is_nax_available", lambda: True)
    monkeypatch.setattr("omlx.memory_monitor.get_apple_gpu_generation", lambda: 17)
    config = _qwen4_affine_config()
    config.num_attention_heads = heads
    embedding = SimpleNamespace(weight=mx.zeros((1, 1), mx.uint32))
    if dtype is not None:
        embedding.scales = mx.ones((1, 1), dtype)
    lm = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=embedding),
        make_cache=lambda: [
            QSAKVCache() if (i + 1) % 4 == 0 else ArraysCache(size=2)
            for i in range(40)
        ],
    )
    sched = _make_scheduler()
    sched.model = VLMModelAdapter(SimpleNamespace(config=config, language_model=lm))
    sched.memory_monitor = MemoryMonitor(None, eviction_enabled=False)
    sched._turboquant_kv_bits = 8.0
    sched._turboquant_kv_scheme = "affine8"
    sched._turboquant_skip_last = False
    sched._set_model_info_for_monitor()

    profile = sched.memory_monitor._prefill_memory_profile
    reference = replace(profile, kv_dtype_size=profile.dtype_size)
    total = profile.estimate_prefill_transient_bytes(query, length, gathered_core=True)
    base = reference.estimate_prefill_transient_bytes(query, length, gathered_core=True)
    # Two K/V heads, each with 512 BF16 bytes and 272 affine8 bytes per K or V.
    assert total - base == (4 * (512 + 272) * length if copy else 0)


@pytest.mark.parametrize(
    "generation, query, limit",
    [(13, 64, 131_072), (13, 65, 262_144), (16, 64, 32_768)],
)
def test_qwen4_affine8_admission_prices_packed_qsa_kv(
    monkeypatch, generation, query, limit
):
    monkeypatch.setattr("omlx.memory_monitor.get_apple_gpu_generation", lambda: generation)
    for bits in (4, 8):
        assert qwen4_dense_kv_max_tokens(
            bits, tensor_units=False, query_tokens=query
        ) == limit
    monkeypatch.setattr("omlx.custom_kernels.nax.is_nax_available", lambda: False)
    config = _qwen4_affine_config()
    sched = _make_scheduler()
    sched.model = MagicMock()
    sched.model.config = config
    sched.model._language_model = None
    sched.model.language_model = None
    del sched.model.args
    sched.model.make_cache.return_value = [
        QSAKVCache() if (i + 1) % 4 == 0 else ArraysCache(size=2) for i in range(40)
    ]
    sched.memory_monitor = MemoryMonitor(None, eviction_enabled=False)
    sched._turboquant_kv_bits = 8.0
    sched._turboquant_kv_scheme = "affine8"
    sched._turboquant_skip_last = True

    sched._set_model_info_for_monitor()

    assert sched.memory_monitor.is_qwen4_gathered_prefill_profile() is True
    per_token = 9 * 2 * 2 * 272 + 2 * 2 * 512 + 10 * 280
    assert sched.memory_monitor.estimate_prompt_kv_bytes(1000) == per_token * 1000
    assert (
        sched.memory_monitor.estimate_chunk_transient_bytes(
            query, limit, gathered_core=True
        )
        > 2 * 2 * 256 * 2 * limit
    )
    assert (
        sched.memory_monitor.estimate_chunk_transient_bytes(
            query, limit + 1, gathered_core=True
        )
        < 2 * 2 * 256 * 2 * (limit + 1)
    )
    config.num_attention_heads = 24
    sched._set_model_info_for_monitor()
    assert (
        sched.memory_monitor.estimate_chunk_transient_bytes(
            query, limit + 1, gathered_core=True
        )
        > 2 * 2 * 256 * 2 * (limit + 1)
    )


class TestSetModelInfoForMonitorVLMWalk:
    """``_set_model_info_for_monitor`` must prefer LM dimensions from a
    nested sub-config when one exists, otherwise fall back to top-level."""

    def test_picks_text_config_over_top_level_vision_dims(self):
        sched = _make_scheduler()
        # Scheduler.__init__ now constructs a MemoryMonitor in
        # estimator-only mode (eviction_enabled=False) so preflight
        # estimation works without prior set_model_info. Replace with
        # a MagicMock so we can inspect the set_model_info call.
        sched.memory_monitor = MagicMock()
        sched.model = MagicMock()
        sched.model.config = _VLMConfigWithTextConfig()
        # ``hasattr`` on a MagicMock auto-creates ``args``; remove it so
        # the config branch picks ``config`` and not ``args``.
        del sched.model.args

        sched._set_model_info_for_monitor()

        sched.memory_monitor.set_model_info.assert_called_once()
        kwargs = sched.memory_monitor.set_model_info.call_args.kwargs
        assert kwargs["num_layers"] == 40, (
            "Should have read the 40-layer LM from text_config, not the "
            "33-layer vision tower at the top level"
        )

    def test_picks_language_config_over_top_level(self):
        sched = _make_scheduler()
        sched.memory_monitor = MagicMock()
        sched.model = MagicMock()
        sched.model.config = _VLMConfigWithLanguageConfig()
        del sched.model.args

        sched._set_model_info_for_monitor()

        kwargs = sched.memory_monitor.set_model_info.call_args.kwargs
        assert kwargs["num_layers"] == 40

    def test_picks_llm_config_over_top_level(self):
        sched = _make_scheduler()
        sched.memory_monitor = MagicMock()
        sched.model = MagicMock()
        sched.model.config = _VLMConfigWithLlmConfig()
        del sched.model.args

        sched._set_model_info_for_monitor()

        kwargs = sched.memory_monitor.set_model_info.call_args.kwargs
        assert kwargs["num_layers"] == 40

    def test_falls_back_to_top_level_when_no_subconfig(self):
        """Plain LM (no sub-configs) must still work — regression guard
        against the walking helper accidentally requiring a sub-config."""
        sched = _make_scheduler()
        sched.memory_monitor = MagicMock()
        sched.model = MagicMock()
        sched.model.config = _PlainLMConfig()
        del sched.model.args

        sched._set_model_info_for_monitor()

        kwargs = sched.memory_monitor.set_model_info.call_args.kwargs
        assert kwargs["num_layers"] == 40

    def test_falls_back_when_subconfig_lacks_layer_count(self):
        """Sub-config without ``num_hidden_layers`` or ``n_layer`` must
        not be selected — the top-level LM dims win."""
        sched = _make_scheduler()
        sched.memory_monitor = MagicMock()
        sched.model = MagicMock()
        sched.model.config = _VLMConfigEmptySubConfigs()
        del sched.model.args

        sched._set_model_info_for_monitor()

        kwargs = sched.memory_monitor.set_model_info.call_args.kwargs
        assert kwargs["num_layers"] == 40

    def test_n_layer_alias_also_triggers_subconfig_selection(self):
        """GPT-style configs use ``n_layer`` instead of ``num_hidden_layers``.
        The walking helper must recognize both."""

        class _GPTStyleLM:
            n_layer = 24
            n_head = 16
            n_embd = 1024

        class _VLMWithGPTStyleSub:
            num_hidden_layers = 12  # vision tower
            text_config = _GPTStyleLM()

        sched = _make_scheduler()
        sched.memory_monitor = MagicMock()
        sched.model = MagicMock()
        sched.model.config = _VLMWithGPTStyleSub()
        del sched.model.args

        sched._set_model_info_for_monitor()

        kwargs = sched.memory_monitor.set_model_info.call_args.kwargs
        assert (
            kwargs["num_layers"] == 24
        ), "GPT-style ``n_layer`` in the sub-config should be recognized"


class TestMlaKvMemoryEstimate:
    def _glm_cache(self):
        from mlx_lm.models.cache import CacheList, KVCache

        return [CacheList(KVCache(), KVCache()) for _ in range(21)] + [
            CacheList(KVCache()) for _ in range(57)
        ]

    def test_glm_mla_helper_uses_latent_cache_dims(self):
        bytes_per_token = estimate_mla_kv_bytes_per_token(
            _GlmMlaConfig(),
            self._glm_cache(),
            dtype_size=2,
        )

        assert bytes_per_token == (78 * (512 + 64) + 21 * 128) * 2

    def test_monitor_uses_mla_kv_override_for_prompt_kv(self):
        bytes_per_token = estimate_mla_kv_bytes_per_token(
            _GlmMlaConfig(),
            self._glm_cache(),
            dtype_size=2,
        )
        monitor = MemoryMonitor(max_kv_cache_memory=None, eviction_enabled=False)
        monitor.set_model_info(
            num_layers=78,
            num_kv_heads=64,
            head_dim=96,
            dtype_size=2,
            num_attention_heads=64,
            num_kv_cache_layers=99,
            compute_dtype_size=2,
            kv_bytes_per_token=bytes_per_token,
        )

        tokens = 32767
        standard = tokens * 99 * 64 * 96 * 2 * 2
        actual = monitor.estimate_prompt_kv_bytes(tokens)
        assert actual == tokens * bytes_per_token
        assert actual < standard / 20

    def test_nope_mla_accepts_zero_rope_and_prices_pooling_ratio(self):
        from omlx.patches.deepseek_v4 import apply_pooling_cache_support

        apply_pooling_cache_support()
        from mlx_lm.models.cache import CacheList, KVCache, PoolingCache

        config = type(
            "NopeMlaConfig",
            (),
            {"kv_lora_rank": 512, "qk_rope_head_dim": 0, "index_head_dim": 128},
        )()
        caches = [CacheList(KVCache(), PoolingCache(4)) for _ in range(11)]

        assert estimate_mla_kv_bytes_per_token(config, caches, 2) == (
            11 * (512 + 128 / 4) * 2
        )

    def test_absorbed_mla_plain_kv_cache_prices_latent(self):
        """DeepSeek-V3-style MLA keeps latent + RoPE key in a plain KVCache."""
        from mlx_lm.models.cache import ArraysCache, KVCache

        config = type(
            "DeepseekV3Config", (), {"kv_lora_rank": 512, "qk_rope_head_dim": 64}
        )()
        caches = [KVCache() for _ in range(61)] + [ArraysCache(2)]

        assert (
            estimate_mla_kv_bytes_per_token(config, caches, 2, latent_kv_cache=True)
            == 61 * (512 + 64) * 2
        )
        # Expanded MLA caches full K/V, so the uniform formula still applies.
        assert estimate_mla_kv_bytes_per_token(config, caches, 2) is None

    def test_scheduler_detects_absorbed_mla_from_modules(self):
        from mlx_lm.models.cache import KVCache

        class _Attention:
            embed_q = object()
            unembed_out = object()

        config = type(
            "DeepseekV3Config",
            (),
            {
                "kv_lora_rank": 512,
                "qk_rope_head_dim": 64,
                "num_hidden_layers": 61,
                "num_attention_heads": 128,
                "num_key_value_heads": 128,
                "hidden_size": 7168,
            },
        )()
        sched = _make_scheduler()
        sched.memory_monitor = MagicMock()
        sched.model = MagicMock()
        sched.model.config = config
        sched.model.make_cache.return_value = [KVCache() for _ in range(61)]
        sched.model.modules.return_value = [object(), _Attention()]
        del sched.model.args
        sched._mla_latent_model = None

        sched._set_model_info_for_monitor()

        kwargs = sched.memory_monitor.set_model_info.call_args.kwargs
        assert kwargs["kv_bytes_per_token"] == 61 * (512 + 64) * 2

    def test_ling33_admission_prices_raw_index_features_and_fixed_state(self):
        text = SimpleNamespace(
            model_type="bailing_hybrid",
            num_hidden_layers=72,
            num_attention_heads=64,
            num_key_value_heads=64,
            head_dim=128,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            index_head_dim=128,
            index_compress_ratio=4,
        )
        config = SimpleNamespace(model_type="bailing_moe_v3_vl", text_config=text)
        caches = [KVCache() if i % 8 == 7 else ArraysCache(4) for i in range(72)]
        attention = SimpleNamespace(w_kc=object(), w_vc=object())
        sched = _make_scheduler()
        sched.model = SimpleNamespace(
            config=config,
            dtype=mx.bfloat16,
            modules=lambda: [attention],
            make_cache=lambda: caches,
        )
        sched._turboquant_kv_bits = 4
        sched._mla_model = sched._mla_latent_model = None
        sched._set_model_info_for_monitor()

        assert not sched._turboquant_eligible(caches)
        assert sched.memory_monitor.estimate_prompt_kv_bytes(1) == 16_704
        assert sched.memory_monitor.estimate_block_memory(2048) == 34_209_792
        monitor = MemoryMonitor(None, eviction_enabled=False)
        set_model_info_from_model(monitor, sched.model)
        assert monitor.estimate_prompt_kv_bytes(1) == 16_704

        assert sched.memory_monitor.fixed_state_bytes == 0
        for cache in caches:
            if isinstance(cache, ArraysCache):
                for slot in range(4):
                    cache[slot] = mx.zeros((1, 1), dtype=mx.bfloat16)
        sched._maybe_record_fixed_state_bytes(caches)
        assert sched.memory_monitor.fixed_state_bytes == 504
        caches[0][0] = mx.zeros((1, 2), dtype=mx.bfloat16)
        sched._maybe_record_fixed_state_bytes(caches)
        estimate = sched._admission_estimate(
            num_prompt_tokens=2061, cached_tokens=2048, current=1024
        )
        assert estimate.kv_exact == 13 * 16_704 + 504

    def test_scheduler_passes_mla_kv_override_to_monitor(self):
        sched = _make_scheduler()
        sched.memory_monitor = MagicMock()
        sched.model = MagicMock()
        sched.model.config = _GlmMlaConfig()
        sched.model.make_cache.return_value = self._glm_cache()
        del sched.model.args

        sched._set_model_info_for_monitor()

        kwargs = sched.memory_monitor.set_model_info.call_args.kwargs
        assert kwargs["num_layers"] == 78
        assert kwargs["num_kv_heads"] == 64
        assert kwargs["num_kv_cache_layers"] == 99
        assert kwargs["kv_bytes_per_token"] == (78 * (512 + 64) + 21 * 128) * 2


class TestSetModelInfoTurboQuantDtype:
    def _make_sched_with_config(self, config) -> Scheduler:
        from mlx_lm.models.cache import KVCache

        sched = _make_scheduler()
        sched.memory_monitor = MagicMock()
        sched.model = MagicMock()
        sched.model.config = config
        sched.model._language_model = None
        sched.model.language_model = None
        sched.model.make_cache.return_value = [KVCache() for _ in range(40)]
        del sched.model.args
        return sched

    def test_no_turboquant_uses_full_dtype(self):
        sched = self._make_sched_with_config(_PlainLMConfig())
        sched._turboquant_kv_bits = None

        sched._set_model_info_for_monitor()

        kwargs = sched.memory_monitor.set_model_info.call_args.kwargs
        assert kwargs["dtype_size"] == 2

    @pytest.mark.parametrize(
        "dim,skip_last,scheme,bits,cache_class",
        [
            (63, False, "affine4", 4, "Affine4KVCache"),
            (256, True, "affine8", 8, "Affine8KVCache"),
        ],
    )
    def test_affine_prefill_prices_packed_words_and_fp32_scales(
        self, dim, skip_last, scheme, bits, cache_class
    ):
        from mlx_lm.models.cache import ArraysCache, KVCache

        from omlx import affine4

        config = SimpleNamespace(
            num_hidden_layers=64,
            num_key_value_heads=4,
            num_attention_heads=24,
            head_dim=dim,
        )
        sched = self._make_sched_with_config(config)
        sched.model.make_cache.return_value = [
            KVCache() if (i + 1) % 4 == 0 else ArraysCache(size=2) for i in range(64)
        ]
        sched._turboquant_kv_bits = float(bits)
        sched._turboquant_kv_scheme = scheme
        sched._turboquant_skip_last = skip_last
        sched.memory_monitor = MemoryMonitor(None, eviction_enabled=False)
        sched._set_model_info_for_monitor()
        native = KVCache()
        native.update_and_fetch(
            mx.ones((1, 4, 256, dim), mx.bfloat16),
            mx.ones((1, 4, 256, dim), mx.bfloat16),
        )
        packed = getattr(affine4, cache_class).from_cache(native)
        expected = (
            (15 * packed.nbytes + native.nbytes) if skip_last else 16 * packed.nbytes
        )
        assert sched.memory_monitor.estimate_prompt_kv_bytes(256) == expected
        assert sched.memory_monitor.estimate_block_memory(256) == expected
        # Even a tiny query needs one layer's full unpacked history.
        workspace = sched.memory_monitor.estimate_chunk_transient_bytes(32, 200000)
        assert workspace >= 2 * 4 * 200000 * dim * 4
        assert workspace < 2 * 4 * 200000 * dim * 4 + 128 * 1024**2

    def test_turboquant_4bit_without_skip_last_uses_quantized_dtype(self):
        sched = self._make_sched_with_config(_PlainLMConfig())
        sched._turboquant_kv_bits = 4.0
        sched._turboquant_skip_last = False

        sched._set_model_info_for_monitor()

        kwargs = sched.memory_monitor.set_model_info.call_args.kwargs
        expected = 4.0 / 8.0 + 2.0 / 128
        assert abs(kwargs["dtype_size"] - expected) < 1e-9
        # Prefill holds fp16 KV until conversion, then both copies.
        assert abs(kwargs["prefill_dtype_size"] - (2.0 + expected)) < 1e-9

    def test_turboquant_prefill_kv_is_priced_at_full_width(self):
        monitor = MemoryMonitor(max_kv_cache_memory=None, eviction_enabled=False)
        quantized = 4.0 / 8.0 + 2.0 / 128
        monitor.set_model_info(
            num_layers=40,
            num_kv_heads=8,
            head_dim=128,
            dtype_size=quantized,
            prefill_dtype_size=2.0 + quantized,
        )
        per_token_fp16 = 40 * 8 * 128 * 2 * 2
        assert monitor.estimate_prompt_kv_bytes(1000) == pytest.approx(
            1000 * per_token_fp16 * (2.0 + quantized) / 2.0
        )

    def test_turboquant_4bit_default_skip_last_keeps_one_full_dtype_layer(self):
        sched = self._make_sched_with_config(_PlainLMConfig())
        sched._turboquant_kv_bits = 4.0
        sched._turboquant_skip_last = True

        sched._set_model_info_for_monitor()

        kwargs = sched.memory_monitor.set_model_info.call_args.kwargs
        quantized = 4.0 / 8.0 + 2.0 / 128
        expected = (39 * quantized + 2.0) / 40
        assert abs(kwargs["dtype_size"] - expected) < 1e-9

    def test_turboquant_8bit_without_skip_last_uses_quantized_dtype(self):
        sched = self._make_sched_with_config(_PlainLMConfig())
        sched._turboquant_kv_bits = 8.0
        sched._turboquant_skip_last = False

        sched._set_model_info_for_monitor()

        kwargs = sched.memory_monitor.set_model_info.call_args.kwargs
        expected = 8.0 / 8.0 + 2.0 / 128
        assert abs(kwargs["dtype_size"] - expected) < 1e-9

    def test_turboquant_dtype_with_vlm_nested_config(self):
        sched = self._make_sched_with_config(_VLMConfigWithTextConfig())
        sched._turboquant_kv_bits = 4.0
        sched._turboquant_skip_last = False

        sched._set_model_info_for_monitor()

        kwargs = sched.memory_monitor.set_model_info.call_args.kwargs
        assert kwargs["num_layers"] == 40
        expected = 4.0 / 8.0 + 2.0 / 128
        assert abs(kwargs["dtype_size"] - expected) < 1e-9

    def test_turboquant_hybrid_arrays_cache_counts_only_kv_layers(self):
        from mlx_lm.models.cache import ArraysCache, KVCache

        sched = self._make_sched_with_config(_VLMConfigWithTextConfig())
        sched.model.make_cache.return_value = [
            KVCache() if (i + 1) % 4 == 0 else ArraysCache(size=2) for i in range(40)
        ]
        sched._turboquant_kv_bits = 4.0
        sched._turboquant_skip_last = True

        sched._set_model_info_for_monitor()

        kwargs = sched.memory_monitor.set_model_info.call_args.kwargs
        quantized = 4.0 / 8.0 + 2.0 / 128
        expected = (9 * quantized + 2.0) / 10
        assert kwargs["num_kv_cache_layers"] == 10
        assert abs(kwargs["dtype_size"] - expected) < 1e-9

    def test_turboquant_arrays_cache_only_uses_full_dtype(self):
        from mlx_lm.models.cache import ArraysCache

        sched = self._make_sched_with_config(_PlainLMConfig())
        sched.model.make_cache.return_value = [ArraysCache(size=2) for _ in range(40)]
        sched._turboquant_kv_bits = 4.0
        sched._turboquant_skip_last = False

        sched._set_model_info_for_monitor()

        kwargs = sched.memory_monitor.set_model_info.call_args.kwargs
        assert kwargs["dtype_size"] == 2

    def test_turboquant_ineligible_cache_uses_full_dtype(self):
        sched = self._make_sched_with_config(_PlainLMConfig())
        sched.model.make_cache.return_value = [object()]
        sched._turboquant_kv_bits = 4.0
        sched._turboquant_skip_last = False

        sched._set_model_info_for_monitor()

        kwargs = sched.memory_monitor.set_model_info.call_args.kwargs
        assert kwargs["dtype_size"] == 2

    def test_turboquant_mla_model_uses_full_dtype(self):
        class _MLAConfig(_PlainLMConfig):
            kv_lora_rank = 512

        sched = self._make_sched_with_config(_MLAConfig())
        sched._turboquant_kv_bits = 4.0
        sched._turboquant_skip_last = False

        sched._set_model_info_for_monitor()

        kwargs = sched.memory_monitor.set_model_info.call_args.kwargs
        assert kwargs["dtype_size"] == 2

    def test_turboquant_attention_sink_model_uses_full_dtype(self):
        sched = self._make_sched_with_config(_PlainLMConfig())
        sched.model.modules = lambda: [{"sinks": mx.zeros((8,))}]
        sched._turboquant_kv_bits = 4.0
        sched._turboquant_skip_last = True

        sched._set_model_info_for_monitor()

        kwargs = sched.memory_monitor.set_model_info.call_args.kwargs
        assert kwargs["dtype_size"] == 2

    def test_reported_scale_fits_after_turboquant_skip_last_accounting(self):
        tokens = 327_872
        ceiling = 44.0 * 1024**3
        current = 27.17 * 1024**3
        headroom = ceiling - current

        monitor = MemoryMonitor(max_kv_cache_memory=None, eviction_enabled=False)
        monitor.set_model_info(
            num_layers=40,
            num_kv_heads=8,
            head_dim=128,
            dtype_size=2,
            num_attention_heads=32,
            num_kv_cache_layers=40,
        )
        full_dtype_peak = monitor.estimate_prefill_peak_bytes(
            tokens, 2048, cached_tokens=0
        )

        quantized = 4.0 / 8.0 + 2.0 / 128
        skip_last_dtype = (39 * quantized + 2.0) / 40
        monitor.set_model_info(
            num_layers=40,
            num_kv_heads=8,
            head_dim=128,
            dtype_size=skip_last_dtype,
            num_attention_heads=32,
            num_kv_cache_layers=40,
        )
        turboquant_peak = monitor.estimate_prefill_peak_bytes(
            tokens, 2048, cached_tokens=0
        )

        assert full_dtype_peak > headroom
        assert turboquant_peak < headroom


class TestSdpaDispatchEstimate:
    """MemoryMonitor mirrors MLX SDPA full/vector dispatch support."""

    def test_estimate_prefill_uses_full_fallback_for_head_dim_256(self):
        """head_dim=256 is not supported by MLX fused full prefill."""
        monitor = MemoryMonitor(max_kv_cache_memory=None, eviction_enabled=False)
        monitor.set_model_info(
            num_layers=28,
            num_kv_heads=4,
            num_attention_heads=28,
            head_dim=256,
            dtype_size=2,
        )
        n_q = 28
        hd = 256
        chunk = 512
        new_tokens = 327872
        full_kv_len = new_tokens

        eff_chunk = min(chunk, new_tokens)
        output_only = n_q * eff_chunk * hd * 4
        expected_attn = n_q * eff_chunk * full_kv_len * _SDPA_FALLBACK_SCORE_DTYPE_SIZE
        expected_attn += output_only
        kv = monitor.estimate_prompt_kv_bytes(new_tokens)
        expected_peak = expected_attn + kv

        actual = monitor.estimate_prefill_peak_bytes(new_tokens, chunk, cached_tokens=0)
        assert actual == expected_peak, (
            f"head_dim=256 should use full-score fallback formula "
            f"({expected_peak:,} bytes), "
            f"got {actual:,} bytes"
        )
        assert output_only < expected_attn

    def test_estimate_chunk_transient_uses_full_fallback_for_head_dim_256(self):
        """head_dim=256 full prefill transient must include fp32 scores."""
        monitor = MemoryMonitor(max_kv_cache_memory=None, eviction_enabled=False)
        monitor.set_model_info(
            num_layers=28,
            num_kv_heads=4,
            num_attention_heads=28,
            head_dim=256,
            dtype_size=2,
        )
        n_q = 28
        hd = 256
        n_tokens = 512
        kv_len = 327872

        output_only = n_q * n_tokens * hd * 4
        expected = n_q * n_tokens * kv_len * _SDPA_FALLBACK_SCORE_DTYPE_SIZE
        expected += output_only
        actual = monitor.estimate_chunk_transient_bytes(n_tokens, kv_len)
        assert actual == expected, (
            f"head_dim=256 chunk transient should be {expected:,} bytes, "
            f"got {actual:,} bytes"
        )
        assert actual > output_only
