# SPDX-License-Identifier: Apache-2.0
"""Tests for length-grouped encoder batching and padding waste limits (#7330)."""

import random
from types import SimpleNamespace

from omlx.models.base_model import (
    ENCODER_BATCH_MAX_PAD_RATIO,
    ENCODER_BATCH_MIN_PAD_TOKENS,
    ENCODER_BATCH_TOKEN_BUDGET,
    token_budget_batches,
)
from omlx.models.embedding import MLXEmbeddingModel


class TestTokenBudgetBatches:
    """Verify budget enforcement, padding waste bounds, and short-input grouping."""

    def test_splits_long_outlier_from_short_inputs_under_budget(self):
        """Issue #7330 example: 320, 379, 623, 8192 must not pad all 4 to 8192."""
        lengths = [320, 379, 623, 8192]
        batches = token_budget_batches(lengths, ENCODER_BATCH_TOKEN_BUDGET)

        # The 8192-token outlier runs alone instead of padding the short rows.
        assert [3] in batches
        padded_tokens = sum(len(b) * max(lengths[i] for i in b) for b in batches)
        real_tokens = sum(lengths)
        assert padded_tokens < real_tokens * 1.1
        assert sorted(i for b in batches for i in b) == [0, 1, 2, 3]

    def test_splits_15_short_and_1_medium_input(self):
        """Issue #7330 repro case 2: 15x100 + 1x2000 splits the outlier."""
        lengths = [2000] + [100] * 15
        batches = token_budget_batches(lengths, ENCODER_BATCH_TOKEN_BUDGET)

        assert len(batches) == 2
        assert sorted(batches[0]) == list(range(1, 16))
        assert batches[1] == [0]

    def test_keeps_similar_short_inputs_in_single_batch(self):
        """Issue #7330 control case: 16 short similar-length inputs stay together."""
        lengths = [90 + (i % 25) for i in range(16)]
        batches = token_budget_batches(lengths, ENCODER_BATCH_TOKEN_BUDGET)

        assert len(batches) == 1
        assert sorted(batches[0]) == list(range(16))

    def test_does_not_split_tiny_inputs_below_min_pad_tokens(self):
        """Small padding differences (<= min_pad_tokens) avoid extra forward passes."""
        lengths = [10, 50, 120]
        batches = token_budget_batches(lengths, ENCODER_BATCH_TOKEN_BUDGET)

        assert len(batches) == 1
        assert batches[0] == [0, 1, 2]

    def test_preserves_budget_when_all_items_are_equal_length(self):
        """Equal-length inputs still split when count * length exceeds budget."""
        lengths = [4096] * 10
        batches = token_budget_batches(lengths, ENCODER_BATCH_TOKEN_BUDGET)

        assert [len(b) for b in batches] == [8, 2]
        assert all(len(b) * 4096 <= ENCODER_BATCH_TOKEN_BUDGET for b in batches)

    def test_handles_empty_and_zero_length_inputs(self):
        assert token_budget_batches([], ENCODER_BATCH_TOKEN_BUDGET) == []
        assert token_budget_batches([0, 0, 5], ENCODER_BATCH_TOKEN_BUDGET) == [
            [0, 1, 2]
        ]

    def test_randomized_invariants(self):
        """Every multi-item batch respects both budget and padding waste invariants."""
        rng = random.Random(7330)
        for _ in range(500):
            count = rng.randint(1, 32)
            lengths = [
                rng.choice(
                    [
                        rng.randint(1, 128),
                        rng.randint(129, 1024),
                        rng.randint(1025, 8192),
                    ]
                )
                for _ in range(count)
            ]
            batches = token_budget_batches(lengths, ENCODER_BATCH_TOKEN_BUDGET)

            seen = [i for b in batches for i in b]
            assert sorted(seen) == list(range(count))
            for batch in batches:
                assert batch
                if len(batch) > 1:
                    batch_lengths = [lengths[i] for i in batch]
                    padded = len(batch) * max(batch_lengths)
                    waste = padded - sum(batch_lengths)
                    assert padded <= ENCODER_BATCH_TOKEN_BUDGET
                    assert (
                        waste <= ENCODER_BATCH_MIN_PAD_TOKENS
                        or waste <= ENCODER_BATCH_MAX_PAD_RATIO * padded
                    )


class TestEmbeddingPaddingSplitTrigger:
    """Verify embed() splits excessive padding even when len * max_length <= budget."""

    def test_two_inputs_with_8k_max_length_still_split_on_padding_waste(self):
        """2 * 8192 <= 32768 budget, yet a 200-token + 8192-token pair must split."""
        model = MLXEmbeddingModel("test-embed")
        model._loaded = True
        model._using_native = True
        model.model = SimpleNamespace(
            config=SimpleNamespace(max_position_embeddings=8192)
        )

        class WordTokenizer:
            def __call__(self, texts, *, padding=True, truncation=True, max_length=512):
                del padding
                ids = []
                for text in texts:
                    n = len(text.split())
                    ids.append([1] * (min(n, max_length) if truncation else n))
                return {"input_ids": ids}

        model.processor = WordTokenizer()

        recorded_batches: list[list[str]] = []

        def fake_embed_batch(
            processor,
            normalized_inputs,
            max_length,
            padding,
            truncation,
            uses_custom_embedding_inputs,
        ):
            del processor, max_length, padding, truncation, uses_custom_embedding_inputs
            batch_texts = [item["text"] for item in normalized_inputs]
            recorded_batches.append(batch_texts)
            rows = [[float(len(t.split()))] for t in batch_texts]
            tokens = sum(len(t.split()) for t in batch_texts)
            return rows, tokens

        model._embed_batch = fake_embed_batch

        short_text = " ".join(["s"] * 200)
        long_text = " ".join(["l"] * 8192)
        output = model.embed([long_text, short_text], max_length=8192)

        assert len(recorded_batches) == 2
        assert recorded_batches == [[short_text], [long_text]]
        # Output preserves the caller's original order ([long, short]).
        assert output.embeddings == [[8192.0], [200.0]]
        assert output.total_tokens == 8392

    def test_non_callable_processor_without_encode_does_not_crash(self):
        """Mock processors without __call__ or encode fall back to a single batch."""
        model = MLXEmbeddingModel("test-embed")
        model._loaded = True
        model.model = SimpleNamespace(
            config=SimpleNamespace(max_position_embeddings=8192)
        )
        model.processor = SimpleNamespace()

        recorded_batches: list[int] = []

        def fake_embed_batch(
            processor,
            normalized_inputs,
            max_length,
            padding,
            truncation,
            uses_custom_embedding_inputs,
        ):
            del processor, max_length, padding, truncation, uses_custom_embedding_inputs
            recorded_batches.append(len(normalized_inputs))
            return [[1.0] for _ in normalized_inputs], len(normalized_inputs)

        model._embed_batch = fake_embed_batch

        output = model.embed(["a", "b"], max_length=8192)

        assert recorded_batches == [2]
        assert len(output.embeddings) == 2
