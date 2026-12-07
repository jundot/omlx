"""Tests for mtp_num_experts / mtp_num_experts_per_tok in Qwen3.5 MoE MTP runners."""

from types import SimpleNamespace
from unittest.mock import patch


def _make_dummy_args(**overrides):
    base = dict(
        hidden_size=64,
        intermediate_size=128,
        rms_norm_eps=1e-6,
        num_experts=205,
        num_experts_per_tok=8,
        mtp_num_hidden_layers=1,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def test_lm_mtp_decoder_layer_uses_mtp_num_experts():
    import mlx.nn as nn

    from omlx.patches.mlx_lm_mtp.qwen35_model import _register_mtp_classes

    captured = {}

    class DummyAttention(nn.Module):
        def __init__(self, args):
            super().__init__()

    class DummySparseMoe(nn.Module):
        def __init__(self, args):
            super().__init__()
            captured["num_experts"] = args.num_experts
            captured["num_experts_per_tok"] = args.num_experts_per_tok

    class DummyMLP(nn.Module):
        def __init__(self, h, i):
            super().__init__()

    q35 = SimpleNamespace(
        Attention=DummyAttention,
        SparseMoeBlock=DummySparseMoe,
        MLP=DummyMLP,
        create_attention_mask=lambda *a, **k: None,
    )
    _register_mtp_classes(q35)

    # 1. Explicit override (pruned backbone=205, unpruned MTP=256)
    args = _make_dummy_args(mtp_num_experts=256, mtp_num_experts_per_tok=10)
    q35.MTPDecoderLayer(args)
    assert captured == {"num_experts": 256, "num_experts_per_tok": 10}
    assert args.num_experts == 205  # original args not mutated

    # 2. Fallback to backbone num_experts when mtp_num_experts is absent
    captured.clear()
    args_default = _make_dummy_args()
    q35.MTPDecoderLayer(args_default)
    assert captured == {"num_experts": 205, "num_experts_per_tok": 8}


def test_vlm_mtp_decoder_layer_uses_mtp_num_experts():
    import mlx.nn as nn

    from omlx.patches.mlx_vlm_mtp.qwen35_moe_vlm_runtime import (
        _register_mtp_classes_for_vlm,
    )

    captured = {}

    class DummyAttention(nn.Module):
        def __init__(self, args):
            super().__init__()

    class DummySparseMoe(nn.Module):
        def __init__(self, args):
            super().__init__()
            captured["num_experts"] = args.num_experts
            captured["num_experts_per_tok"] = args.num_experts_per_tok

    class DummyMLP(nn.Module):
        def __init__(self, h, i):
            super().__init__()

    q35moe_lang = SimpleNamespace(
        Qwen3_5MoeSparseMoeBlock=DummySparseMoe,
    )

    with (
        patch("mlx_vlm.models.qwen3_5.language.Qwen3_5Attention", DummyAttention),
        patch("mlx_vlm.models.qwen3_5.language.Qwen3_5MLP", DummyMLP),
    ):
        _register_mtp_classes_for_vlm(q35moe_lang)

        # 1. Explicit override
        args = _make_dummy_args(mtp_num_experts=256, mtp_num_experts_per_tok=10)
        q35moe_lang.MTPDecoderLayer(args)
        assert captured == {"num_experts": 256, "num_experts_per_tok": 10}
        assert args.num_experts == 205

        # 2. Fallback when mtp_num_experts is None
        captured.clear()
        args_default = _make_dummy_args(mtp_num_experts=None)
        q35moe_lang.MTPDecoderLayer(args_default)
        assert captured == {"num_experts": 205, "num_experts_per_tok": 8}
