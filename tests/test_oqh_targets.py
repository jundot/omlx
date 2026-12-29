# SPDX-License-Identifier: Apache-2.0

import unittest
from unittest.mock import patch

import numpy as np
import pytest

from omlx.custom_kernels.trellis import codes
from omlx.oqh import format as fmt
from omlx.oqh import targets


@pytest.mark.parametrize(
    "rate,code",
    [(2, "t2"), (2.5, "t2p5"), (3.5, "t3p5"), (4, "t4"), (5, "t5"), (6, "t6")],
)
def test_uniform_ling_plan_prices_all_native_codes(rate, code):
    shapes = ling33_shapes()
    plan = targets.ling33_plan(ling33_config(), shapes, rate=rate)
    assert plan["tensors"] == dict.fromkeys(shapes, {"kind": "trellis", "code": code})
    # Same scale/sign overhead at every rate; verify the full model budget.
    payload = 547_608_330_240 * int(2 * rate) // 16 + 961_513_472
    assert plan["groups"]["routed"] == {
        "budget": payload,
        "bytes": payload,
        "units": 68,
    }


def test_ling_plan_allows_only_one_supported_rate_per_routed_bank():
    cfg, shapes = ling33_config(), ling33_shapes()
    both = targets.ling33_plan(cfg, shapes, rate=3, bank_rates={4: 2.5, 71: 6})
    for path, spec in both["tensors"].items():
        assert spec["code"] == {4: "t2p5", 71: "t6"}.get(int(path.split(".")[2]), "t3")
    for value in (
        {3: 2},
        {72: 3},
        {4: 2.7},
        {4: "t3"},
        {4: True},
        {4: float("nan")},
        {"4": 2},
        {"model.layers.4.mlp.switch_mlp.down_proj": 2},
        [(4, 2)],
    ):
        with pytest.raises(ValueError, match="(rate|bank)"):
            targets.ling33_plan(cfg, shapes, bank_rates=value)


def ling33_config():
    return {
        "model_type": "bailing_moe_v3_vl",
        "text_config": {
            "num_hidden_layers": 72,
            "first_k_dense_replace": 4,
            "hidden_size": 4096,
            "moe_intermediate_size": 1280,
            "num_experts": 512,
            "num_experts_per_tok": 8,
            "num_nextn_predict_layers": 0,
            "index_compress_ratio": 4,
        },
    }


def ling33_shapes():
    return {
        f"model.layers.{layer}.mlp.switch_mlp.{proj}_proj": shape
        for layer in range(4, 72)
        for proj, shape in (
            ("gate", (512, 1280, 4096)),
            ("up", (512, 1280, 4096)),
            ("down", (512, 4096, 1280)),
        )
    }


class TestLing33Targets(unittest.TestCase):
    def test_routed_only_scheme_stays_off_for_conversion_with_native_reader(self):
        config = ling33_config()
        scheme = targets.scheme_for(config)
        self.assertIsNotNone(scheme)
        base = "model.layers.4.mlp.switch_mlp."
        for projection, shape, rotation in (
            ("gate_proj", (512, 1280, 4096), ("layers.4.post", 4096)),
            ("up_proj", (512, 1280, 4096), ("layers.4.post", 4096)),
            (
                "down_proj",
                (512, 4096, 1280),
                ("layers.4.mlp.switch_mlp.down_proj", 256),
            ),
        ):
            path = base + projection
            self.assertTrue(scheme.is_target(path + ".weight", shape))
            self.assertFalse(scheme.is_target(path, shape[1:]))
            self.assertEqual(scheme.rotation(path, shape[-1]), rotation)
        for path in (
            base.replace(".4.", ".3.") + "gate_proj",
            base.replace(".4.", ".72.") + "gate_proj",
            base.replace("switch_mlp.", "shared_experts.") + "gate_proj",
            base.replace("switch_mlp.", "experts.0.") + "gate_proj",
            base + "gate_up_proj",
            "model.layers.4.attention.q_proj",
            "dspark." + base + "gate_proj",
        ):
            self.assertFalse(scheme.is_target(path), path)
        self.assertFalse(scheme.interleaved_gate_up)
        self.assertIsNone(scheme.group_size(4))
        with patch.object(
            fmt, "TRELLIS_TYPES", fmt.TRELLIS_TYPES | {config["model_type"]}
        ):
            self.assertFalse(targets.supports(config))
            self.assertTrue(targets.supports({"model_type": "qwen3_5_moe"}))
        config["text_config"]["num_nextn_predict_layers"] = 1
        self.assertIsNone(targets.scheme_for(config))

    def test_fixed_t3_plan_prices_the_sealed_routed_layout(self):
        shapes = ling33_shapes()
        plan = targets.ling33_t3_plan(
            ling33_config(), {**shapes, "model.layers.4.attention.q_proj": (4096, 4096)}
        )
        self.assertEqual(plan, targets.ling33_plan(ling33_config(), shapes, rate=3))
        self.assertEqual(
            plan["tensors"], dict.fromkeys(shapes, {"kind": "trellis", "code": "t3"})
        )
        self.assertEqual(
            plan["groups"],
            {
                "routed": {
                    "budget": 206_314_637_312,
                    "bytes": 206_314_637_312,
                    "units": 68,
                }
            },
        )
        base = "model.layers.4.mlp.switch_mlp."
        bank = {p: s for p, s in shapes.items() if p.startswith(base)}
        self.assertEqual(targets.whole_units(set(bank) - {base + "up_proj"}), set())
        outputs = targets.trellis_outputs(bank)
        self.assertEqual(
            outputs,
            [
                (base + "gate_up_proj", (512, 2560, 4096), True),
                (base + "down_proj", (512, 4096, 1280), False),
            ],
        )
        for (_, shape, shared), words_per_row, nbytes in zip(
            outputs,
            (384, 120),
            (2_018_673_152, 1_015_365_632),
        ):
            _, n, k = shape
            tiles = np.zeros(n * k // 256 * codes.SPEC["t3"]["W"], np.uint32)
            self.assertEqual(codes.repack(tiles, "t3", n, k).size, n * words_per_row)
            self.assertEqual(targets.trellis_bytes(shape, "t3", shared), nbytes)

    def test_fixed_t3_plan_rejects_missing_or_wrong_source(self):
        config = ling33_config()
        shapes = ling33_shapes()
        path = "model.layers.71.mlp.switch_mlp.down_proj"
        del shapes[path]
        with self.assertRaisesRegex(ValueError, path):
            targets.ling33_t3_plan(config, shapes)
        for shape in ((511, 4096, 1280), None):
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, path):
                targets.ling33_t3_plan(config, {**shapes, path: shape})
        config[fmt.CONFIG_KEY] = {"version": 2}
        with self.assertRaisesRegex(ValueError, "source"):
            targets.ling33_t3_plan(config, ling33_shapes())
