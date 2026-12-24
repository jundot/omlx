# SPDX-License-Identifier: Apache-2.0
"""Model-free DFly2.1 configuration and draft math checks."""

import unittest
from math import exp, sqrt

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten

from omlx.patches.hy_v4.config import ModelConfig
from omlx.patches.hy_v4.dfly import DFlyConfig, DFlyModel


def _config(**overrides):
    return ModelConfig.from_dict(
        {
            "dfly_num_hidden_layers": 1,
            "dfly_target_kv_layers": [1],
            "dfly_mask_token_id": 4,
            "text_config": {
                "num_hidden_layers": 2,
                "vocab_size": 5,
                "hidden_size": 2,
                "num_attention_heads": 1,
                "q_lora_rank": 2,
                "kv_lora_rank": 2,
                "qk_nope_head_dim": 2,
                "qk_rope_head_dim": 2,
                "v_head_dim": 2,
            },
            **overrides,
        }
    )


def _draft(config):
    return DFlyModel(config.text_config, DFlyConfig.from_model(config, 6, False), 2)


class TestDFly21Config(unittest.TestCase):
    def test_parse_anchor_and_draft_head_precision(self):
        config = _config(dfly_sample_from_anchor=True, dfly_enable_lm_head_fp32=False)
        cfg = DFlyConfig.from_model(config, 6, False)
        self.assertIs(cfg.sample_from_anchor, True)
        self.assertIs(cfg.enable_lm_head_fp32, False)

    def test_default_is_legacy(self):
        cfg = DFlyConfig.from_model(_config(), 6, False)
        self.assertIs(cfg.sample_from_anchor, False)
        self.assertIsNone(cfg.enable_lm_head_fp32)
        self.assertEqual(cfg.block_size, 6)
        self.assertEqual(cfg.index_layers, (1,))
        self.assertEqual(cfg.logit_correction_rank, 128)

    def test_explicit_slot0_takes_precedence_over_fuse012_alias(self):
        config = _config(dfly_mtp_fusion="slot0", dfly_use_mtp_fuse012=True)
        cfg = DFlyConfig.from_model(config, 6, False)
        self.assertIs(cfg.use_mtp_fuse012, False)

    def test_hidden_and_logit_correction_are_mutually_exclusive(self):
        config = _config(
            dfly_enable_hidden_correction=True,
            dfly_enable_logit_correction=True,
            dfly_logit_correction_rank=1,
        )
        with self.assertRaisesRegex(ValueError, "cannot enable both"):
            DFlyConfig.from_model(config, 6, False)


@pytest.mark.parametrize("field", ["dfly_target_kv_layers", "dfly_target_index_layer"])
@pytest.mark.parametrize("mapping", [[-1], [2], [True], [1.0], [], {1: 0}, 1])
def test_target_mappings_require_one_valid_layer_per_draft_layer(field, mapping):
    with pytest.raises(ValueError, match=field):
        DFlyConfig.from_model(_config(**{field: mapping}), 6, False)


@pytest.mark.parametrize("field", ["dfly_target_kv_layers", "dfly_target_index_layer"])
def test_target_mappings_reject_sliding_cache_sources(field):
    config = _config(
        text_config={
            "num_hidden_layers": 2,
            "model_type": "hy_v4_flash",
            "layer_types": ["sliding_attention", "deepseek_sparse_attention"],
        },
        **{field: [0]},
    )
    with pytest.raises(ValueError, match=field):
        DFlyConfig.from_model(config, 6, False)


def test_index_source_requires_an_indexer_or_inherited_selection():
    config = _config(
        dfly_target_kv_layers=[2],
        dfly_target_index_layer=[1],
        text_config={
            "num_hidden_layers": 3,
            "layer_types": [
                "sliding_attention",
                "indexed_attention",
                "indexed_attention",
            ],
            "indexer_types": ["full", "shared", "full"],
        },
    )
    with pytest.raises(ValueError, match="dfly_target_index_layer"):
        DFlyConfig.from_model(config, 6, False)


@pytest.mark.parametrize(
    ("model_type", "first_indexer"), [("hy_v4", "full"), ("hy_v4_flash", "shared")]
)
def test_sparse_shared_index_source_remains_supported(model_type, first_indexer):
    config = _config(
        dfly_target_kv_layers=[0],
        dfly_target_index_layer=[1],
        text_config={
            "num_hidden_layers": 2,
            "model_type": model_type,
            "indexer_types": [first_indexer, "shared"],
        },
    )
    cfg = DFlyConfig.from_model(config, 6, False)
    assert (cfg.kv_layers, cfg.index_layers) == ((0,), (1,))


@pytest.mark.parametrize("token_id", [None, -1, 5, True, 4.5, "4"])
def test_mask_token_must_be_an_integer_in_the_target_vocabulary(token_id):
    with pytest.raises(ValueError, match="dfly_mask_token_id"):
        DFlyConfig.from_model(_config(dfly_mask_token_id=token_id), 6, False)


@pytest.mark.parametrize("block_size", [-1, 0, 1, True, 2.5, "6"])
def test_block_size_must_include_an_anchor_and_at_least_one_draft(block_size):
    with pytest.raises(ValueError, match="dfly_block_size"):
        DFlyConfig.from_model(_config(dfly_block_size=block_size), 6, False)


@pytest.mark.parametrize("depth", [0, -1, True, 2.5, "5", None])
def test_block_size_fallback_requires_positive_integer_draft_depth(depth):
    config = _config(speculative_config={"num_speculative_tokens": depth})
    with pytest.raises(ValueError, match="num_speculative_tokens"):
        DFlyConfig.from_model(config, 6, False)


def test_block_size_fallback_rejects_non_object_speculative_config():
    with pytest.raises(ValueError, match="speculative_config"):
        DFlyConfig.from_model(_config(speculative_config=[]), 6, False)


def test_block_size_uses_speculative_depth_only_when_unspecified():
    speculative = {"num_speculative_tokens": 3}
    implicit = DFlyConfig.from_model(_config(speculative_config=speculative), 6, False)
    config = _config(
        dfly_block_size=2, speculative_config=speculative, dfly_mask_token_id=0
    )
    explicit = DFlyConfig.from_model(config, 6, False)
    assert implicit.block_size == 4
    assert (explicit.block_size, explicit.mask_token_id) == (2, 0)


@pytest.mark.parametrize("rank", [0, -1, True, 1.5, "4", None])
def test_logit_correction_rank_requires_a_positive_integer(rank):
    config = _config(dfly_enable_logit_correction=True, dfly_logit_correction_rank=rank)
    with pytest.raises(ValueError, match="dfly_logit_correction_rank"):
        DFlyConfig.from_model(config, 6, False)


@pytest.mark.parametrize("layers", [True, 1.5, "1"])
def test_draft_layer_count_is_not_coerced(layers):
    with pytest.raises(ValueError, match="dfly_num_hidden_layers"):
        DFlyConfig.from_model(_config(dfly_num_hidden_layers=layers), 6, False)


@pytest.mark.parametrize(
    "field",
    [
        "dfly_use_mtp_fuse012",
        "dfly_enable_confidence_head",
        "dfly_confidence_head_with_lc",
    ],
)
@pytest.mark.parametrize("value", ["false", 0, None])
def test_fusion_and_confidence_flags_require_booleans(field, value):
    config = _config(dfly_mtp_fusion="slot0", **{field: value})
    with pytest.raises(ValueError, match=field):
        DFlyConfig.from_model(config, 6, False)


class TestDFlyFusion(unittest.TestCase):
    def _check_block(self, *, legacy=False, **config_fields):
        config = _config(**config_fields)
        draft = _draft(config)
        draft.layers = []
        draft.final_norm = nn.Identity()
        draft.mtp_fusion.eh_proj.weight = mx.array(
            [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
        )
        draft.mtp_fusion.gate = mx.array([1.0, 2.0])
        if not legacy:
            draft.mtp_fusion.gate1 = mx.array([3.0, 4.0])
            draft.mtp_fusion.gate2 = mx.array([5.0, 6.0])
        embed = mx.array([[1, 1], [0, 0], [0, 0], [0, 0], [10, 20]], dtype=mx.float32)
        e = 1 / sqrt(1 + config.text_config.rms_norm_eps)
        h = 2 / sqrt(4 + config.text_config.rms_norm_eps)
        expected = [[1 + e, 1 + 2 * h], [10, 20], [10, 20], [10, 20]]
        if not legacy:
            expected[1:3] = [[10 + 3 * e, 20 + 4 * h], [10 + 5 * e, 20 + 6 * h]]
        for width in (1, 2, 3, 4):
            with self.subTest(width=width):
                actual = draft.block_hidden(
                    lambda ids: embed[ids],
                    mx.array([[[-2.0, 2.0]]]),
                    mx.array([0]),
                    0,
                    [],
                    width,
                )
                np.testing.assert_allclose(
                    np.asarray(actual), [expected[:width]], atol=2e-5
                )

    def test_fuse012_reuses_anchor_projection_on_first_three_rows(self):
        self._check_block(dfly_mtp_fusion="fuse012")

    def test_fuse012_boolean_alias(self):
        self._check_block(dfly_use_mtp_fuse012=True)

    def test_fuse012_rounds_gate_product_and_residual_once(self):
        draft = _draft(_config(dfly_mtp_fusion="fuse012"))
        draft.layers = []
        draft.final_norm = nn.Identity()
        fusion = draft.mtp_fusion
        fusion.enorm.weight = fusion.hnorm.weight = mx.ones((2,), dtype=mx.float16)
        fusion.eh_proj.weight = mx.array(
            [[0, 0, 0.9, 0], [0, 0, 0, 0.9]], dtype=mx.float16
        )
        fusion.gate = fusion.gate1 = fusion.gate2 = mx.full((2,), 0.1, dtype=mx.float16)
        block = draft.block_hidden(
            lambda ids: mx.full((*ids.shape, 2), 0.33, dtype=mx.float16),
            mx.ones((1, 1, 2), dtype=mx.float16),
            mx.array([0]),
            0,
            [],
            3,
        )
        expected = np.full((1, 3, 2), 0.420166015625, dtype=np.float16)
        np.testing.assert_array_equal(np.asarray(block), expected)

    def test_legacy_only_fuses_the_anchor(self):
        self._check_block(legacy=True)


class TestDFlyLogitCorrection(unittest.TestCase):
    def test_correct_logits_uses_per_row_previous_token_and_per_slot_scale(self):
        config = _config(
            dfly_block_size=3,
            dfly_enable_logit_correction=True,
            dfly_logit_correction_intermediate_size=2,
            dfly_logit_correction_num_slots=2,
            dfly_logit_correction_rank=1,
        )
        draft = _draft(config)
        lc = draft.logit_correction
        lc.gate_proj.weight = mx.array([[1, 0, 0, 0], [0, 0, 0, 1]], dtype=mx.float32)
        lc.up_proj.weight = mx.array([[0, 0, 1, 0], [0, 1, 0, 0]], dtype=mx.float32)
        lc.down_proj.weight = mx.array([[3.0, -2.0]])
        lc.out_proj.weight = mx.array([[0.0], [1.0], [-2.0], [3.0], [-4.0]])
        lc.slot_scale = mx.array([2.0, -1.0])

        hidden = mx.array([[3.0, 4.0], [-2.0, 1.0]])
        embeddings = mx.array(
            [[0, 0], [1, 2], [2, -2], [0, 0], [0, 0]], dtype=mx.float32
        )
        logits = mx.array([[1, 2, 3, 4, 5], [5, 4, 3, 2, 1]], dtype=mx.float32)
        eps = config.text_config.rms_norm_eps
        residuals = []
        for (h0, h1), (e0, e1) in [((3, 4), (1, 2)), ((-2, 1), (2, -2))]:
            h_rms = sqrt((h0 * h0 + h1 * h1) / 2 + eps)
            e_rms = sqrt((e0 * e0 + e1 * e1) / 2 + eps)
            gate_h, gate_e = h0 / h_rms, e1 / e_rms
            residuals.append(
                3 * gate_h / (1 + exp(-gate_h)) * e0 / e_rms
                - 2 * gate_e / (1 + exp(-gate_e)) * h1 / h_rms
            )
        projected = np.outer(residuals, [0, 1, -2, 3, -4])
        for index, scale in enumerate([2.0, -1.0]):
            with self.subTest(index=index):
                actual = draft.correct_logits(
                    lambda ids: embeddings[ids], hidden, mx.array([1, 2]), index, logits
                )
                self.assertEqual(actual.dtype, logits.dtype)
                np.testing.assert_allclose(
                    np.asarray(actual),
                    np.asarray(logits) + scale * projected,
                    atol=2e-5,
                )

    def test_legacy_does_not_modify_logits(self):
        draft = _draft(_config())
        self.assertIn("hidden_correction", draft)
        logits = mx.array([[1, 2, 3, 4, 5]], dtype=mx.float32)
        actual = draft.correct_logits(None, mx.zeros((1, 2)), mx.array([1]), 0, logits)
        self.assertIs(actual, logits)


class TestDFlyWeightLayout(unittest.TestCase):
    def test_dfly21_loads_fusion_logit_and_confidence_weights_strictly(self):
        config = _config(
            dfly_block_size=4,
            dfly_sample_from_anchor=True,
            dfly_mtp_fusion="fuse012",
            dfly_enable_hidden_correction=False,
            dfly_enable_logit_correction=True,
            dfly_logit_correction_intermediate_size=3,
            dfly_logit_correction_rank=1,
            dfly_logit_correction_num_slots=3,
            dfly_enable_confidence_head=True,
            dfly_confidence_head_with_lc=True,
        )
        draft = _draft(config)
        expected = {
            "confidence_head.proj.bias": (1,),
            "confidence_head.proj.weight": (1, 3),
            "logit_correction.down_proj.weight": (1, 3),
            "logit_correction.embed_norm.weight": (2,),
            "logit_correction.gate_proj.weight": (3, 4),
            "logit_correction.hidden_norm.weight": (2,),
            "logit_correction.out_proj.weight": (5, 1),
            "logit_correction.slot_scale": (3,),
            "logit_correction.up_proj.weight": (3, 4),
            "mtp_fusion.eh_proj.weight": (2, 4),
            "mtp_fusion.enorm.weight": (2,),
            "mtp_fusion.gate": (2,),
            "mtp_fusion.gate1": (2,),
            "mtp_fusion.gate2": (2,),
            "mtp_fusion.hnorm.weight": (2,),
        }
        weights = dict(tree_flatten(draft.parameters()))
        self.assertEqual(
            {
                key: value.shape
                for key, value in weights.items()
                if not key.startswith(("layers.", "final_norm."))
            },
            expected,
        )
        weights.update({key: mx.full(shape, 0.75) for key, shape in expected.items()})
        draft.load_weights(list(weights.items()), strict=True)
        loaded = dict(tree_flatten(draft.parameters()))
        for key in expected:
            np.testing.assert_array_equal(np.asarray(loaded[key]), 0.75)
