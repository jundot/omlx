# SPDX-License-Identifier: Apache-2.0
"""Regression tests for mixed quantized/plain QSA caches in Qwen4ExpModel.

When affine KV compression is enabled with ``turboquant_skip_last=True``,
earlier QSA layers use ``BatchQSAQuantizedKVCache`` while the skipped final
QSA layer uses ``BatchQSAKVCache``.  After a batched speculative rollback
(``trim_right`` with positive per-row trims), the two cache classes diverge
in ``_idx`` and ``left_padding``.  ``Qwen4ExpModel.__call__`` must build the
attention mask per distinct cache type rather than reusing ``cache[fa_idx]``'s
mask across all QSA layers, which otherwise triggers a ``[broadcast_shapes]``
error when combining the attention mask with the layer's ``qsa_mask``.
"""

from __future__ import annotations

import importlib

import mlx.core as mx
import pytest

from omlx.patches import mlx_vlm_qwen4_exp_compat as compat

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")

compat.apply_mlx_vlm_qwen4_exp_compat_patch()
language = importlib.import_module("mlx_vlm.models.qwen4_exp.language")
qwen4_exp = importlib.import_module("mlx_vlm.models.qwen4_exp")

BatchQSAKVCache = language.BatchQSAKVCache
BatchQSAQuantizedKVCache = language.BatchQSAQuantizedKVCache
QSAKVCache = language.QSAKVCache
QSAQuantizedKVCache = language.QSAQuantizedKVCache
_create_qwen3_5_attention_mask = language._create_qwen3_5_attention_mask


def _tiny_text_config():
    return qwen4_exp.TextConfig(
        model_type="qwen4_exp_text",
        hidden_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=3,
        num_experts=2,
        num_experts_per_tok=1,
        shared_expert_intermediate_size=16,
        moe_intermediate_size=16,
        rms_norm_eps=1e-6,
        vocab_size=64,
        max_position_embeddings=4096,
        hc_count=2,
        hc_lowrank=8,
        layer_types=["full_attention", "linear_attention", "full_attention"],
        ple_layer_ids=[],
        ple_embed_dim=16,
        ple_conv_kernel_size=3,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=17,
        make_ngram_vocab_size_divisible_by=4,
        split_ngram_parts=4,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=4,
        indexer_compress_ratio=4,
        eos_token_id=1,
        rope_parameters={
            "type": "default",
            "mrope_interleaved": True,
            "mrope_section": [2, 1, 1],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10_000_000,
        },
    )


def _make_mixed_qsa_pair(seq_lens=(10, 8), kv_heads=2, head_dim=32, idx_dim=16):
    q_rows = []
    f_rows = []
    for seed, length in enumerate(seq_lens):
        k = mx.random.normal((1, kv_heads, length, head_dim), key=mx.random.key(seed))
        v = mx.random.normal(
            (1, kv_heads, length, head_dim), key=mx.random.key(seed + 10)
        )
        ik = mx.random.normal((1, length, idx_dim), key=mx.random.key(seed + 20))
        ip = mx.arange(length, dtype=mx.int32)[None]

        qc = QSAQuantizedKVCache(group_size=32, bits=4)
        qc.update_and_fetch(k, v)
        qc.update_indexer(ik, ip)
        q_rows.append(qc)

        fc = QSAKVCache()
        fc.update_and_fetch(k, v)
        fc.update_indexer(ik, ip)
        f_rows.append(fc)

    return BatchQSAQuantizedKVCache.merge(q_rows), BatchQSAKVCache.merge(f_rows)


def test_mixed_qsa_caches_diverge_on_trim_right():
    q_cache, f_cache = _make_mixed_qsa_pair(seq_lens=(10, 8))

    q_cache.trim_right([1, 2])
    f_cache.trim_right([1, 2])

    assert q_cache.kv_cache._idx == 10
    assert f_cache.kv_cache._idx == 9

    hidden = mx.zeros((2, 2, 64), dtype=mx.float16)
    q_mask = _create_qwen3_5_attention_mask(hidden, q_cache)
    f_mask = _create_qwen3_5_attention_mask(hidden, f_cache)
    assert q_mask.shape[-1] == 12
    assert f_mask.shape[-1] == 11


def test_qwen4_model_forward_with_mixed_qsa_caches_after_trim_right():
    """End-to-end forward pass with mixed quantized + plain QSA caches (#6601)."""
    mx.random.seed(0)
    args = _tiny_text_config()
    model = language.Qwen4ExpModel(args)

    # Build two separate single-row caches, prefill them to different lengths,
    # then merge into a batch=2 cache with layer 0 quantized and layer 2 plain.
    row_caches = []
    for prompt_len in (12, 9):
        caches = [
            QSAQuantizedKVCache(group_size=32, bits=4),
            language.ArraysCache(size=2),
            QSAKVCache(),
        ]
        tokens = mx.arange(1, prompt_len + 1, dtype=mx.int32)[None]
        out = model(tokens, cache=caches)
        mx.eval(out)
        row_caches.append(caches)

    batch_caches = [
        BatchQSAQuantizedKVCache.merge([row_caches[0][0], row_caches[1][0]]),
        type(row_caches[0][1]).merge([row_caches[0][1], row_caches[1][1]]),
        BatchQSAKVCache.merge([row_caches[0][2], row_caches[1][2]]),
    ]

    # Simulate batched speculative verify + asymmetric rollback on both QSA
    # layers (e.g. DFlash2 / Lightning MTP).
    for trim_rows in ([1, 2], [0, 1], [1, 0]):
        verify_tokens = mx.array([[5, 6, 7], [8, 9, 10]], dtype=mx.int32)
        out = model(verify_tokens, cache=batch_caches)
        mx.eval(out)

        batch_caches[0].trim_right(trim_rows)
        batch_caches[2].trim_right(trim_rows)

        # Before this fix, the next forward pass raised:
        # ValueError: [broadcast_shapes] Shapes (2,1,2,K+1) and (2,1,2,K) cannot be broadcast.
        next_tokens = mx.array([[11, 12], [13, 14]], dtype=mx.int32)
        out_after = model(next_tokens, cache=batch_caches)
        mx.eval(out_after)
        assert out_after.shape == (2, 2, args.hidden_size)
