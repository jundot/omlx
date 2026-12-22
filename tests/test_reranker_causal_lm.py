# SPDX-License-Identifier: Apache-2.0
"""Tests for CausalLM-based reranker support."""

import json
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from safetensors.numpy import save_file

try:
    import mlx.core as mx

    HAS_MLX = True
except ImportError:
    HAS_MLX = False

from omlx.models.reranker import MLXRerankerModel, RerankOutput


class TestXLMRobertaReranker:
    """Tests for native XLM-RoBERTa sequence-classification rerankers."""

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    def test_load_xlm_roberta_switches_to_eval_mode(self, tmp_path):
        """Native reranker load must disable dropout for deterministic scores."""
        from mlx.utils import tree_flatten
        from omlx.models.xlm_roberta import Model, ModelArgs

        config = {
            "model_type": "xlm-roberta",
            "architectures": ["XLMRobertaForSequenceClassification"],
            "hidden_size": 4,
            "num_hidden_layers": 1,
            "vocab_size": 16,
            "num_attention_heads": 1,
            "intermediate_size": 8,
            "max_position_embeddings": 8,
            "attention_probs_dropout_prob": 0.5,
            "hidden_dropout_prob": 0.5,
            "classifier_dropout": 0.5,
            "pad_token_id": 1,
            "num_labels": 1,
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        source_model = Model(ModelArgs(**config))
        mx.save_safetensors(
            str(tmp_path / "model.safetensors"),
            {name: value for name, value in tree_flatten(source_model.parameters())},
        )

        loader = MLXRerankerModel(str(tmp_path))
        with patch(
            "transformers.AutoTokenizer.from_pretrained",
            return_value=MagicMock(),
        ):
            loaded_model, _ = loader._load_xlm_roberta()

        assert loaded_model.training is False

    def test_max_length_defaults_to_tokenizer_limit_and_is_capped(self, tmp_path):
        """Encoder rerankers default to the tokenizer limit and never exceed it."""
        model = MLXRerankerModel(str(tmp_path))
        model._loaded = True
        model.processor = MagicMock(model_max_length=8192)
        result = RerankOutput(scores=[0.9], indices=[0], total_tokens=10)

        with patch.object(
            model, "_rerank_seq_classification", return_value=result
        ) as mock_method:
            model.rerank("query", ["doc"])
            model.rerank("query", ["doc"], max_length=1024)
            model.rerank("query", ["doc"], max_length=8194)
            # transformers' "no limit" sentinel keeps the legacy 512 default.
            model.processor = MagicMock(model_max_length=int(1e30))
            model.rerank("query", ["doc"])

        lengths = [call.args[2] for call in mock_method.call_args_list]
        assert lengths == [8192, 1024, 8192, 512]

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    def test_seq_classification_batches_keep_document_order(self, tmp_path):
        """Length-sorted batches must fit the token budget and keep input order."""

        class PairTokenizer:
            def __call__(self, queries, documents, max_length, truncation):
                return {"input_ids": [[5] * len(doc.split()) for doc in documents]}

            def pad(self, encoded, return_tensors):
                rows = encoded["input_ids"]
                width = max(len(row) for row in rows)
                return {
                    "input_ids": np.array(
                        [row + [0] * (width - len(row)) for row in rows]
                    ),
                    "attention_mask": np.array(
                        [[1] * len(row) + [0] * (width - len(row)) for row in rows]
                    ),
                }

        shapes = []

        def fake_model(input_ids, attention_mask):
            shapes.append(input_ids.shape)
            outputs = MagicMock(spec=[])
            # Score each row by its unpadded length to identify the document.
            outputs.pooler_output = attention_mask.sum(axis=1, keepdims=True).astype(
                mx.float32
            )
            return outputs

        model = MLXRerankerModel(str(tmp_path))
        model.processor = PairTokenizer()
        model.model = fake_model
        docs = ["a b c d e f g", "a b c", "a b c d e", "a b c"]

        with patch("omlx.models.reranker.ENCODER_BATCH_TOKEN_BUDGET", 12):
            result = model._rerank_seq_classification("query", docs, max_length=64)

        assert result.scores == [7.0, 3.0, 5.0, 3.0]
        assert result.indices[0] == 0
        # Usage counts the tokenized (truncated) pairs, not the raw text.
        assert result.total_tokens == 18
        assert len(shapes) == 3
        assert all(batch * width <= 12 for batch, width in shapes)


class TestCausalLMReranker:
    """Tests for CausalLM reranker (e.g., Qwen3-Reranker) functionality."""

    def _make_model_dir(self, tmp_path, name="Qwen3-Reranker-0.6B"):
        """Create a mock model directory with CausalLM reranker config."""
        model_dir = tmp_path / name
        model_dir.mkdir()
        config = {
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
        }
        (model_dir / "config.json").write_text(json.dumps(config))
        return model_dir

    def test_validate_architecture_accepts_causal_lm_reranker(self, tmp_path):
        """CausalLM architecture is accepted when directory name contains 'reranker'."""
        model_dir = self._make_model_dir(tmp_path, "Qwen3-Reranker-0.6B")
        model = MLXRerankerModel(str(model_dir))
        # Should not raise
        model._validate_architecture()

    def test_validate_architecture_rejects_plain_causal_lm(self, tmp_path):
        """CausalLM architecture is rejected when directory name lacks reranker hint."""
        model_dir = self._make_model_dir(tmp_path, "Qwen3-0.6B")
        model = MLXRerankerModel(str(model_dir))
        with pytest.raises(ValueError, match="does not contain"):
            model._validate_architecture()

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    def test_rerank_causal_lm_scoring(self, tmp_path):
        """Test _rerank_causal_lm produces correct scores from mocked logits."""
        model_dir = self._make_model_dir(tmp_path)

        model = MLXRerankerModel(str(model_dir))
        model._is_causal_lm = True
        model._loaded = True
        model._token_true_id = 9693  # "yes"
        model._token_false_id = 2152  # "no"
        model._prefix_tokens = [1, 2, 3]
        model._suffix_tokens = [4, 5]

        # Mock tokenizer: return simple token IDs for each document
        mock_tokenizer = MagicMock()
        mock_tokenizer.return_value = {
            "input_ids": [[10, 11, 12], [20, 21, 22]],
        }
        model.processor = mock_tokenizer

        vocab_size = 10000
        call_count = [0]

        def mock_backbone(input_ids, cache=None):
            return mx.zeros((1, input_ids.shape[1], 8), dtype=mx.float32)

        def mock_head(hidden):
            logits = np.zeros((1, 1, vocab_size), dtype=np.float32)
            if call_count[0] == 0:
                logits[0, -1, 9693] = 5.0
                logits[0, -1, 2152] = 0.0
            else:
                logits[0, -1, 9693] = 0.0
                logits[0, -1, 2152] = 5.0
            call_count[0] += 1
            return mx.array(logits)

        mock_model = MagicMock()
        mock_model.args.tie_word_embeddings = False
        mock_model.model.side_effect = mock_backbone
        mock_model.lm_head.side_effect = mock_head
        model.model = mock_model

        result = model._rerank_causal_lm(
            "test query", ["relevant doc", "irrelevant doc"]
        )

        assert isinstance(result, RerankOutput)
        assert len(result.scores) == 2
        # Doc 0 should have high score (yes >> no)
        assert result.scores[0] > 0.9
        # Doc 1 should have low score (no >> yes)
        assert result.scores[1] < 0.1
        # Sorted indices: doc 0 first
        assert result.indices == [0, 1]
        assert result.total_tokens > 0

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    @pytest.mark.parametrize(
        ("instruction", "expected"),
        [
            (None, MLXRerankerModel._CAUSAL_LM_DEFAULT_INSTRUCTION),
            ("", MLXRerankerModel._CAUSAL_LM_DEFAULT_INSTRUCTION),
            ("Find numeric limits", "Find numeric limits"),
        ],
    )
    def test_rerank_fills_instruct_slot(self, tmp_path, instruction, expected):
        model = MLXRerankerModel(str(self._make_model_dir(tmp_path)))
        model._is_causal_lm = True
        model._loaded = True
        model._token_true_id = 1
        model._token_false_id = 0
        model._prefix_tokens = []
        model._suffix_tokens = []
        model.processor = MagicMock(return_value={"input_ids": [[10], [11]]})
        mock_model = MagicMock()
        mock_model.args.tie_word_embeddings = False
        mock_model.model.side_effect = lambda input_ids, cache=None: mx.zeros(
            (1, input_ids.shape[1], 2), dtype=mx.float32
        )
        mock_model.lm_head.side_effect = lambda hidden: mx.zeros(
            (1, 1, 2), dtype=mx.float32
        )
        model.model = mock_model

        model.rerank("q", ["d1", "d2"], instruction=instruction)

        assert model.processor.call_args.args[0] == [
            f"<Instruct>: {expected}\n<Query>: q\n<Document>: d1",
            f"<Instruct>: {expected}\n<Query>: q\n<Document>: d2",
        ]

    def test_rerank_causal_lm_empty_documents(self, tmp_path):
        """Test rerank with empty document list returns empty result."""
        model_dir = self._make_model_dir(tmp_path)
        model = MLXRerankerModel(str(model_dir))
        model._is_causal_lm = True
        model._loaded = True

        result = model.rerank("test query", [])
        assert result.scores == []
        assert result.indices == []
        assert result.total_tokens == 0

    def test_rerank_dispatches_to_causal_lm(self, tmp_path):
        """Test that rerank() dispatches to _rerank_causal_lm when _is_causal_lm is True."""
        model_dir = self._make_model_dir(tmp_path)
        model = MLXRerankerModel(str(model_dir))
        model._is_causal_lm = True
        model._loaded = True

        mock_result = RerankOutput(scores=[0.9], indices=[0], total_tokens=10)
        with patch.object(
            model, "_rerank_causal_lm", return_value=mock_result
        ) as mock_method:
            result = model.rerank("query", ["doc"])
            mock_method.assert_called_once()
            assert result.scores == [0.9]

    def test_max_length_default_for_causal_lm(self, tmp_path):
        """Test that CausalLM reranker uses 8192 as effective max_length by default."""
        model_dir = self._make_model_dir(tmp_path)
        model = MLXRerankerModel(str(model_dir))
        model._is_causal_lm = True
        model._loaded = True

        mock_result = RerankOutput(scores=[0.5], indices=[0], total_tokens=10)
        with patch.object(
            model, "_rerank_causal_lm", return_value=mock_result
        ) as mock_method:
            model.rerank("query", ["doc"])
            # max_length=None should use default 8192 for CausalLM
            args, _ = mock_method.call_args
            assert args[2] == 8192  # query, documents, max_length

    def test_max_length_explicit_override(self, tmp_path):
        """Test that explicit max_length is respected even for CausalLM."""
        model_dir = self._make_model_dir(tmp_path)
        model = MLXRerankerModel(str(model_dir))
        model._is_causal_lm = True
        model._loaded = True

        mock_result = RerankOutput(scores=[0.5], indices=[0], total_tokens=10)
        with patch.object(
            model, "_rerank_causal_lm", return_value=mock_result
        ) as mock_method:
            model.rerank("query", ["doc"], max_length=1024)
            args, _ = mock_method.call_args
            assert args[2] == 1024

    def test_max_length_512_explicit_respected_for_causal_lm(self, tmp_path):
        """Test that explicitly passing max_length=512 is respected (not overridden)."""
        model_dir = self._make_model_dir(tmp_path)
        model = MLXRerankerModel(str(model_dir))
        model._is_causal_lm = True
        model._loaded = True

        mock_result = RerankOutput(scores=[0.5], indices=[0], total_tokens=10)
        with patch.object(
            model, "_rerank_causal_lm", return_value=mock_result
        ) as mock_method:
            model.rerank("query", ["doc"], max_length=512)
            args, _ = mock_method.call_args
            assert args[2] == 512

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    def test_causal_lm_scores_releases_the_buffer_pool(self, tmp_path):
        """Documents of varying length leave the Metal pool empty afterwards.

        Every document forwards a different sequence length, so each one parks
        a differently sized block in the pool. Scoring returns those blocks
        instead of leaving them pooled for whatever request runs next.
        """
        model = MLXRerankerModel(str(self._make_model_dir(tmp_path)))
        model._is_causal_lm = True
        model._loaded = True
        model._token_true_id = 9693
        model._token_false_id = 2152
        model._prefix_tokens = [1, 2, 3]
        model._suffix_tokens = [4, 5]
        model.processor = MagicMock(
            return_value={
                "input_ids": [[10, 11, 12], [20, 21, 22], [30, 31, 32], [40, 41, 42]]
            }
        )

        forwarded = [0]

        def mock_backbone(input_ids, cache=None):
            forwarded[0] += 1
            hidden = mx.zeros((1, input_ids.shape[1], 8), dtype=mx.float32)
            # A transient per document, each a different size, as varying
            # document lengths produce inside one request.
            transient = mx.ones((forwarded[0] * 512, 2048), dtype=mx.float32)
            mx.eval(transient)
            del transient
            return hidden

        mock_model = MagicMock()
        mock_model.args.tie_word_embeddings = False
        mock_model.model.side_effect = mock_backbone
        mock_model.lm_head.side_effect = lambda hidden: mx.zeros(
            (1, 1, 10000), dtype=mx.float32
        )
        model.model = mock_model

        mx.clear_cache()
        model._causal_lm_scores([[1, 2, 3, 4], [5, 6, 7], [8, 9, 10], [11, 12, 13]], 3)

        assert mx.get_cache_memory() < 1024 * 1024


class TestCausalLMPromptAffixes:
    """Tests for prefix/suffix extraction across chat template shapes."""

    # The reranker-native template Qwen/Qwen3-Reranker-0.6B ships as
    # chat_template.jinja since its 2026-04 sentence-transformers update.
    # It only understands system/query/document roles and drops user messages.
    _NATIVE_TEMPLATE = (
        '{%- set instruction = messages | selectattr("role", "eq", "system") '
        '| map(attribute="content") | first | default("Given a web search '
        'query, retrieve relevant passages that answer the query") -%}\n'
        '{%- set query_text = messages | selectattr("role", "eq", "query") '
        '| map(attribute="content") | first -%}\n'
        '{%- set document_text = messages | selectattr("role", "eq", '
        '"document") | map(attribute="content") | first -%}\n'
        "<|im_start|>system\n"
        "Judge whether the Document meets the requirements based on the Query "
        "and the Instruct provided. Note that the answer can only be "
        '"yes" or "no".<|im_end|>\n'
        "<|im_start|>user\n"
        "<Instruct>: {{ instruction }}\n"
        "<Query>: {{ query_text }}\n"
        "<Document>: {{ document_text }}<|im_end|>\n"
        "<|im_start|>assistant\n"
        # The upstream file ends with "</think>\n\n\n"; jinja strips exactly
        # one trailing newline, so the rendered suffix ends with "</think>\n\n"
        # — byte-identical to the standard-template path.
        "<think>\n\n</think>\n\n\n"
    )

    _EXPECTED_PREFIX = (
        "<|im_start|>system\n"
        "Judge whether the Document meets the requirements based on the Query "
        "and the Instruct provided. Note that the answer can only be "
        '"yes" or "no".<|im_end|>\n'
        "<|im_start|>user\n"
    )
    _EXPECTED_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    class _StandardTokenizer:
        """Mimics a standard system/user chat template (e.g., Qwen3 ChatML)."""

        def apply_chat_template(
            self, messages, tokenize=False, add_generation_prompt=True
        ):
            rendered = ""
            for message in messages:
                rendered += (
                    f"<|im_start|>{message['role']}\n"
                    f"{message['content']}<|im_end|>\n"
                )
            if add_generation_prompt:
                rendered += "<|im_start|>assistant\n"
            return rendered

    class _NativeTokenizer:
        """Mock tokenizer that renders a hard-coded reranker-native Jinja
        template (mirroring the upstream Qwen3-Reranker chat_template.jinja)."""

        def __init__(self, template):
            self._template = template

        def apply_chat_template(
            self, messages, tokenize=False, add_generation_prompt=True
        ):
            jinja2 = pytest.importorskip("jinja2")
            return (
                jinja2.Environment()
                .from_string(self._template)
                .render(
                    messages=messages,
                    add_generation_prompt=add_generation_prompt,
                )
            )

    def test_standard_template_extracts_affixes(self):
        """Sentinel split on a system/user template yields prefix and suffix."""
        model = MLXRerankerModel("unused")
        prefix, suffix = model._extract_causal_lm_affixes(self._StandardTokenizer())

        assert prefix == self._EXPECTED_PREFIX
        assert suffix == self._EXPECTED_SUFFIX

    def test_native_template_extracts_affixes(self):
        """The reranker-native template (query/document roles) is detected
        after the standard system/user attempt falls through, and yields the
        same affixes as the standard template path."""
        model = MLXRerankerModel("unused")
        tokenizer = self._NativeTokenizer(self._NATIVE_TEMPLATE)

        role_calls = []
        original_apply = tokenizer.apply_chat_template

        def recording_apply(messages, **kwargs):
            role_calls.append([m["role"] for m in messages])
            return original_apply(messages, **kwargs)

        tokenizer.apply_chat_template = recording_apply
        prefix, suffix = model._extract_causal_lm_affixes(tokenizer)

        assert prefix == self._EXPECTED_PREFIX
        assert suffix == self._EXPECTED_SUFFIX
        # The standard system/user attempt must run first and fall through
        # (the native template drops the user message, so the sentinel never
        # appears), then the native query/document attempt succeeds.
        assert role_calls == [
            ["system", "user"],
            ["system", "query", "document"],
        ]

    def test_standard_template_think_prefill_not_duplicated(self):
        """A standard template that already emits a think prefill must not
        get a second <think> block appended."""
        model = MLXRerankerModel("unused")

        class _ThinkingTokenizer(self._StandardTokenizer):
            def apply_chat_template(self, messages, **kwargs):
                return super().apply_chat_template(messages, **kwargs) + (
                    "<think>\n\n</think>\n\n"
                )

        prefix, suffix = model._extract_causal_lm_affixes(_ThinkingTokenizer())

        assert prefix == self._EXPECTED_PREFIX
        assert suffix == self._EXPECTED_SUFFIX
        assert suffix.count("<think>") == 1

    def test_missing_chat_template_raises_clear_error(self):
        """A tokenizer with chat_template=None fails fast with a clear error
        instead of an opaque rendering failure."""
        model = MLXRerankerModel("unused")

        class _NoTemplateTokenizer:
            chat_template = None

        with pytest.raises(ValueError, match="no chat template"):
            model._extract_causal_lm_affixes(_NoTemplateTokenizer())

    def test_native_template_rendering_error_falls_through(self):
        """A template that raises on both shapes surfaces both errors."""
        model = MLXRerankerModel("unused")
        tokenizer = MagicMock()
        tokenizer.apply_chat_template.side_effect = RuntimeError("bad template")

        with pytest.raises(
            ValueError, match="Could not extract CausalLM reranker"
        ) as excinfo:
            model._extract_causal_lm_affixes(tokenizer)

        # Both attempts' errors are in the message, and the original exception
        # is chained for debugging.
        assert "bad template" in str(excinfo.value)
        assert isinstance(excinfo.value.__cause__, RuntimeError)

    def test_incompatible_template_raises_value_error(self):
        """A template matching neither shape raises instead of mis-splitting,
        and the error includes both rendered attempts."""
        model = MLXRerankerModel("unused")
        tokenizer = MagicMock()
        tokenizer.apply_chat_template.return_value = "static output, no slots"

        with pytest.raises(ValueError, match="query/document attempt") as excinfo:
            model._extract_causal_lm_affixes(tokenizer)

        assert "static output, no slots" in str(excinfo.value)


class _JinaWordTokenizer:
    """One token per word; Jina special tokens map to 2001 (doc) and 2002 (query)."""

    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        ids = []
        for piece in text.replace("\n", " ").split():
            if "<|rerank_token|>" in piece:
                ids.append(2002)
                remainder = piece.replace("<|rerank_token|>", "")
                if remainder:
                    ids.append(7)
            elif "<|embed_token|>" in piece:
                ids.append(2001)
                remainder = piece.replace("<|embed_token|>", "")
                if remainder:
                    ids.append(7)
            else:
                ids.append(7)
        return ids

    def decode(self, token_ids, skip_special_tokens=False):
        del skip_special_tokens
        return " ".join(["tok"] * len(token_ids))


class TestJinaReranker:
    """Focused tests for Jina listwise reranker internals."""

    def _make_jina_model_dir(self, tmp_path, name="jina-reranker-v3-mlx", *, v35=False):
        """Create a mock model directory with Jina architecture config."""
        model_dir = tmp_path / name
        model_dir.mkdir()
        config = {
            "model_type": "qwen3",
            "architectures": ["JinaForRanking"],
        }
        if v35:
            config.update(
                {
                    "num_hidden_layers": 4,
                    "layer_types": [
                        "sliding_attention",
                        "full_attention",
                        "sliding_attention",
                        "full_attention",
                    ],
                    "sliding_window": 1024,
                    "use_sliding_window": True,
                }
            )
        (model_dir / "config.json").write_text(json.dumps(config))
        return model_dir

    def test_detect_jina_v35_from_attention_config(self, tmp_path):
        """Only configs with explicit layer_types use v3.5 scoring."""
        v3_dir = self._make_jina_model_dir(tmp_path, name="v3")
        v35_dir = self._make_jina_model_dir(tmp_path, name="v35", v35=True)

        assert MLXRerankerModel(str(v3_dir))._detect_jina_v35() is False
        assert MLXRerankerModel(str(v35_dir))._detect_jina_v35() is True

    def test_detect_jina_v35_rejects_missing_sliding_window(self, tmp_path):
        """A partial v3.5 config must fail instead of silently using full attention."""
        model_dir = self._make_jina_model_dir(tmp_path, name="v35", v35=True)
        config_path = model_dir / "config.json"
        config = json.loads(config_path.read_text())
        config["sliding_window"] = None
        config_path.write_text(json.dumps(config))

        with pytest.raises(ValueError, match="positive sliding_window"):
            MLXRerankerModel(str(model_dir))._detect_jina_v35()

    def test_resolve_token_id_uses_fallback_paths(self):
        """_resolve_token_id should resolve IDs from decoder and convert fallback."""
        model = MLXRerankerModel("unused")

        class _TokenInfo:
            def __init__(self, content):
                self.content = content

        tokenizer = MagicMock()
        tokenizer.added_tokens_decoder = {
            32000: _TokenInfo("<|embed_token|>"),
        }
        tokenizer.convert_tokens_to_ids.side_effect = lambda token: (
            32001 if token == "<|rerank_token|>" else None
        )
        tokenizer.get_added_vocab.return_value = {}

        assert model._resolve_token_id(tokenizer, "<|embed_token|>") == 32000
        assert model._resolve_token_id(tokenizer, "<|rerank_token|>") == 32001

    def test_format_jina_prompt_upstream_parity_invariants(self):
        """_format_jina_prompt should preserve upstream prompt shape and token placement."""
        model = MLXRerankerModel("unused")

        query = "what is green tea"
        docs = ["green tea health benefits", "coffee market prices"]
        instruction = "Prioritize passages that directly answer the question."

        prompt_with_instruction = model._format_jina_prompt(
            query,
            docs,
            instruction=instruction,
        )

        expected_system_prompt = (
            "You are a search relevance expert who can determine a ranking of the "
            "passages based on how relevant they are to the query. If the query is "
            "a question, how relevant a passage is depends on how well it answers "
            "the question. If not, try to analyze the intent of the query and "
            "assess how well each passage satisfies the intent. If an instruction "
            "is provided, you should follow the instruction when determining the "
            "ranking."
        )

        assert expected_system_prompt in prompt_with_instruction
        assert '<passage id="0">' in prompt_with_instruction
        assert '<passage id="1">' in prompt_with_instruction
        assert prompt_with_instruction.index(
            '<passage id="0">'
        ) < prompt_with_instruction.index("<query>")
        assert (
            '<passage id="0">\ngreen tea health benefits<|embed_token|>\n</passage>'
            in prompt_with_instruction
        )
        assert (
            "<query>\nwhat is green tea<|rerank_token|>\n</query>"
            in prompt_with_instruction
        )
        assert (
            "<instruct>\n"
            "Prioritize passages that directly answer the question.\n"
            "</instruct>\n" in prompt_with_instruction
        )
        assert (
            "<|im_start|>assistant\n<think>\n\n</think>\n\n" in prompt_with_instruction
        )
        assert "</query><|im_end|>" in prompt_with_instruction

        prompt_without_instruction = model._format_jina_prompt(query, docs)
        assert "<instruct>" not in prompt_without_instruction
        assert prompt_without_instruction.count("<|rerank_token|>") == 1

    def test_format_jina_prompt_emits_dual_rerank_tokens(self):
        """v3.5 dual matching: exactly two '<|rerank_token|>' markers, an
        early one in the header (before any passages) and a late one in the
        closing <query> block. Regression test for jundot/omlx#2422 follow-up
        (dual matching / block fusion)."""
        model = MLXRerankerModel("unused")
        model._is_jina_v35 = True

        query = "what is green tea"
        docs = ["green tea health benefits", "coffee market prices"]

        prompt = model._format_jina_prompt(query, docs)

        assert prompt.count("<|rerank_token|>") == 2

        early_pos = prompt.index("<|rerank_token|>")
        late_pos = prompt.rindex("<|rerank_token|>")
        first_passage_pos = prompt.index("<passage")

        assert early_pos < first_passage_pos
        assert f"to query: {query}<|rerank_token|>\n" in prompt[:first_passage_pos]
        assert prompt[late_pos:].startswith("<|rerank_token|>\n</query>")
        assert f"<query>\n{query}<|rerank_token|>\n</query>" in prompt

    def test_load_jina_projector_missing_file_raises_clear_error(self, tmp_path):
        """Missing projector.safetensors should raise a clear FileNotFoundError."""
        model = MLXRerankerModel("unused")

        with pytest.raises(FileNotFoundError, match="projector.safetensors"):
            model._load_jina_projector(tmp_path)

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    def test_get_jina_hidden_states_accepts_3d_tensor(self):
        """_get_jina_hidden_states should return 3D backbone outputs unchanged."""
        model = MLXRerankerModel("unused")
        expected = mx.array(np.zeros((1, 4, 8), dtype=np.float32))

        model.model = MagicMock()
        model.model.model = MagicMock(return_value=expected)

        input_ids = mx.array([[1, 2, 3, 4]])
        actual = model._get_jina_hidden_states(input_ids)

        assert actual.shape == (1, 4, 8)
        assert np.allclose(np.array(actual.tolist()), np.array(expected.tolist()))

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    def test_get_jina_hidden_states_expands_2d_tensor(self):
        """_get_jina_hidden_states should expand 2D backbone outputs to batch form."""
        model = MLXRerankerModel("unused")
        returned = mx.array(np.zeros((4, 8), dtype=np.float32))

        model.model = MagicMock()
        model.model.model = MagicMock(return_value=returned)

        input_ids = mx.array([[1, 2, 3, 4]])
        actual = model._get_jina_hidden_states(input_ids)

        assert actual.shape == (1, 4, 8)

    def test_get_jina_hidden_states_missing_backbone_raises_clear_error(self):
        """_get_jina_hidden_states should fail clearly when model.model is missing."""
        model = MLXRerankerModel("unused")
        model.model = object()

        with pytest.raises(ValueError, match="Could not find Jina model backbone"):
            model._get_jina_hidden_states("input_ids")

    def test_get_jina_hidden_states_rejects_unsupported_output(self):
        """_get_jina_hidden_states should reject non-tensor backbone outputs."""
        model = MLXRerankerModel("unused")

        class _UnsupportedOutput:
            pass

        model.model = MagicMock()
        model.model.model = MagicMock(return_value=_UnsupportedOutput())

        with pytest.raises(
            ValueError, match="did not return hidden states as a tensor"
        ):
            model._get_jina_hidden_states("input_ids")

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    def test_get_jina_hidden_states_rejects_invalid_tensor_rank(self):
        """_get_jina_hidden_states should reject tensor outputs with unsupported rank."""
        model = MLXRerankerModel("unused")
        invalid = mx.array(np.zeros((1, 2, 3, 4), dtype=np.float32))
        model.model = MagicMock()
        model.model.model = MagicMock(return_value=invalid)
        input_ids = mx.array([[1, 2, 3, 4]])
        with pytest.raises(ValueError, match="Jina hidden states must be rank 2 or 3"):
            model._get_jina_hidden_states(input_ids)

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    def test_load_jina_projector_two_layer_mlp(self, tmp_path):
        """Projector should apply linear1 -> ReLU -> linear2 exactly."""
        model_dir = self._make_jina_model_dir(tmp_path)
        model = MLXRerankerModel(str(model_dir))

        w1 = np.zeros((512, 1024), dtype=np.float32)
        w2 = np.zeros((512, 512), dtype=np.float32)

        w1[0, 0] = 1.5
        w1[1, 1] = -2.0
        w1[2, 2] = 0.5

        w2[0, 0] = 1.0
        w2[1, 1] = -3.0
        w2[3, 2] = 2.0

        save_file(
            {
                "linear1.weight": w1,
                "linear2.weight": w2,
            },
            str(model_dir / "projector.safetensors"),
        )

        projector = model._load_jina_projector(model_dir)

        x = np.zeros((2, 1024), dtype=np.float32)
        x[0, 0] = 2.0
        x[0, 1] = 1.0
        x[0, 2] = 4.0
        x[1, 0] = -3.0
        x[1, 1] = 5.0
        x[1, 2] = -2.0

        projected = projector(mx.array(x))
        mx.eval(projected)

        expected = np.maximum(x @ w1.T, 0.0) @ w2.T
        actual = np.array(projected.tolist(), dtype=np.float32)
        assert np.allclose(actual, expected, atol=1e-6)

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    def test_load_jina_projector_v35_sequential_keys(self, tmp_path):
        """v3.5 exports the projector from an nn.Sequential container, so keys
        are index-named ("projector.0"/"projector.2") instead of v3's
        "linear1"/"linear2". Same architecture, same math -- should load
        identically. Regression test for jundot/omlx#2422."""
        model_dir = self._make_jina_model_dir(
            tmp_path, name="jina-reranker-v3.5-mlx", v35=True
        )
        model = MLXRerankerModel(str(model_dir))

        w1 = np.zeros((512, 1024), dtype=np.float32)
        w2 = np.zeros((512, 512), dtype=np.float32)

        w1[0, 0] = 1.5
        w1[1, 1] = -2.0
        w1[2, 2] = 0.5

        w2[0, 0] = 1.0
        w2[1, 1] = -3.0
        w2[3, 2] = 2.0

        save_file(
            {
                "projector.0.weight": w1,
                "projector.2.weight": w2,
            },
            str(model_dir / "projector.safetensors"),
        )

        projector = model._load_jina_projector(model_dir)

        x = np.zeros((2, 1024), dtype=np.float32)
        x[0, 0] = 2.0
        x[0, 1] = 1.0
        x[0, 2] = 4.0
        x[1, 0] = -3.0
        x[1, 1] = 5.0
        x[1, 2] = -2.0

        projected = projector(mx.array(x))
        mx.eval(projected)

        expected = np.maximum(x @ w1.T, 0.0) @ w2.T
        actual = np.array(projected.tolist(), dtype=np.float32)
        assert np.allclose(actual, expected, atol=1e-6)

    def test_load_jina_projector_unrecognized_keys_raises_clear_error(self, tmp_path):
        """Neither v3 nor v3.5 key scheme present should raise a clear error
        listing both expected schemes and the actual available keys."""
        model_dir = self._make_jina_model_dir(tmp_path)
        model = MLXRerankerModel(str(model_dir))

        save_file(
            {"some.other.weight": np.zeros((512, 1024), dtype=np.float32)},
            str(model_dir / "projector.safetensors"),
        )

        with pytest.raises(ValueError, match="none of the expected key schemes"):
            model._load_jina_projector(model_dir)

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    def test_rerank_jina_returns_scores_and_sorted_indices(self, tmp_path):
        """_rerank_jina should produce per-doc scores and descending indices."""
        model_dir = self._make_jina_model_dir(tmp_path)
        model = MLXRerankerModel(str(model_dir))
        model._loaded = True
        model._is_jina_reranker = True
        model._doc_embed_token_id = 2001
        model._query_embed_token_id = 2002
        model._jina_projector = lambda x: x

        model.processor = _JinaWordTokenizer()

        def _fake_hidden_states(input_ids):
            token_ids = input_ids[0].tolist()
            hidden_states = np.zeros((1, len(token_ids), 2), dtype=np.float32)
            doc_vectors = ([0.6, 0.8], [0.95, 0.1], [-0.2, 0.0])
            doc_idx = 0
            for pos, token_id in enumerate(token_ids):
                if token_id == 2002:
                    hidden_states[0, pos, :] = np.array([1.0, 0.0], dtype=np.float32)
                elif token_id == 2001 and doc_idx < len(doc_vectors):
                    hidden_states[0, pos, :] = np.array(
                        doc_vectors[doc_idx], dtype=np.float32
                    )
                    doc_idx += 1
            return mx.array(hidden_states)

        with patch.object(
            model, "_get_jina_hidden_states", side_effect=_fake_hidden_states
        ):
            result = model._rerank_jina(
                "query", ["doc a", "doc b", "doc c"], max_length=256
            )

        assert len(result.scores) == 3
        assert result.scores[1] > result.scores[0] > result.scores[2]
        assert result.indices == [1, 0, 2]
        assert result.total_tokens > 0

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    def test_rerank_jina_reads_late_rerank_token_position(self, tmp_path):
        """_rerank_jina must score from the LATE rerank-token position, not
        the early one. Gives the early and late positions different hidden
        vectors, where only reading the late one produces the correct
        ranking. Proves query_positions[1] is actually selected, not just
        coincidentally passing when both positions happen to match."""
        model_dir = self._make_jina_model_dir(tmp_path)
        model = MLXRerankerModel(str(model_dir))
        model._is_jina_reranker = True
        model._is_jina_v35 = True
        model._doc_embed_token_id = 2001
        model._query_embed_token_id = 2002
        model._jina_projector = lambda x: x

        model.processor = _JinaWordTokenizer()

        def _fake_hidden_states(input_ids):
            token_ids = input_ids[0].tolist()
            hidden_states = np.zeros((1, len(token_ids), 2), dtype=np.float32)
            doc_vectors = ([0.6, 0.8], [0.95, 0.1], [-0.2, 0.0])
            doc_idx = 0
            seen_query_tokens = 0
            for pos, token_id in enumerate(token_ids):
                if token_id == 2002:
                    if seen_query_tokens == 0:
                        # Early position: would reverse the ranking if used.
                        hidden_states[0, pos, :] = np.array(
                            [0.0, -1.0], dtype=np.float32
                        )
                    else:
                        # Late position: the correct query vector.
                        hidden_states[0, pos, :] = np.array(
                            [1.0, 0.0], dtype=np.float32
                        )
                    seen_query_tokens += 1
                elif token_id == 2001 and doc_idx < len(doc_vectors):
                    hidden_states[0, pos, :] = np.array(
                        doc_vectors[doc_idx], dtype=np.float32
                    )
                    doc_idx += 1
            return mx.array(hidden_states)

        with patch.object(
            model, "_get_jina_hidden_states", side_effect=_fake_hidden_states
        ):
            result = model._rerank_jina(
                "query", ["doc a", "doc b", "doc c"], max_length=256
            )

        assert result.indices == [1, 0, 2], (
            "Ranking only matches if the LATE rerank-token position was used; "
            f"got {result.indices}, which suggests the early position was "
            "read instead."
        )

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    def test_rerank_jina_wrong_rerank_token_count_raises(self, tmp_path):
        """A chunk with a rerank-token count other than exactly 2 must raise
        clearly, not silently index into whatever count is actually present.
        Covers both too few (1) and too many (3)."""
        model_dir = self._make_jina_model_dir(tmp_path)
        model = MLXRerankerModel(str(model_dir))
        model._is_jina_reranker = True
        model._is_jina_v35 = True
        model._doc_embed_token_id = 2001
        model._query_embed_token_id = 2002
        model._jina_projector = lambda x: x

        class _FixedCountTokenizer:
            """Returns a fixed token sequence regardless of prompt content,
            isolating the rerank-token count check from prompt formatting."""

            def __init__(self, rerank_token_count):
                self._count = rerank_token_count

            def encode(self, text, add_special_tokens=False):
                del text, add_special_tokens
                return [2002] * self._count + [2001]

            def decode(self, token_ids, skip_special_tokens=False):
                del skip_special_tokens
                return " ".join(["tok"] * len(token_ids))

        for bad_count in (1, 3):
            model.processor = _FixedCountTokenizer(bad_count)
            with (
                patch.object(
                    model,
                    "_get_jina_hidden_states",
                    return_value=mx.zeros((1, bad_count + 1, 2)),
                ),
                pytest.raises(ValueError, match="must contain 2"),
            ):
                model._rerank_jina("query", ["doc a"], max_length=256)

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    def test_fuse_query_vectors_weighted_average(self):
        """_fuse_query_vectors must compute a true weighted average, not a
        plain mean. Uses unequal weights so the two would differ, and
        asserts the exact hand-computed expected result."""
        model = MLXRerankerModel("unused")

        query_vecs = [
            mx.array([1.0, 0.0]),
            mx.array([0.0, 1.0]),
            mx.array([1.0, 1.0]),
        ]
        weights = [2.0, 1.0, 1.0]

        fused = model._fuse_query_vectors(query_vecs, weights)
        mx.eval(fused)

        # weighted sum = 2*[1,0] + 1*[0,1] + 1*[1,1] = [3,2]; / total weight
        # (4.0) = [0.75, 0.5]. Independently hand-computed, not derived by
        # running the code and copying its output.
        expected = np.array([0.75, 0.5], dtype=np.float32)
        actual = np.array(fused.tolist(), dtype=np.float32)
        assert np.allclose(actual, expected, atol=1e-6), (actual, expected)

        # A plain (unweighted) mean would give [0.6667, 0.6667] - assert the
        # result is NOT that, to confirm weighting actually has an effect
        # rather than the weights being silently ignored.
        plain_mean = np.array([2.0 / 3.0, 2.0 / 3.0], dtype=np.float32)
        assert not np.allclose(actual, plain_mean, atol=1e-3)

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    def test_rerank_jina_block_fusion_across_chunks(self, tmp_path):
        """Block fusion must combine evidence across chunks, not just pass
        through each chunk's own provisional score.

        Forces 3 documents into 3 separate chunks (max_length=115 fits
        exactly 1 doc, never 2 - see the empirically measured token counts
        below). Each chunk's query vector perfectly matches its own
        document, so every per-chunk cos score and block_weight is 1.0 -
        naive per-chunk scoring (the old v3-style behavior) would tie all
        three at 1.0, preserving original order [0, 1, 2]. With fusion, the
        query vectors combine into [0.6667, 0.3333] (2 of 3 chunks vote for
        [1, 0]), giving final scores [0.8944, 0.4472, 0.8944] and ranking
        [0, 2, 1] - a different ranking than naive scoring would produce,
        proving fusion is actually applied, not a no-op.
        """
        model_dir = self._make_jina_model_dir(tmp_path)
        model = MLXRerankerModel(str(model_dir))
        model._is_jina_reranker = True
        model._is_jina_v35 = True
        model._doc_embed_token_id = 2001
        model._query_embed_token_id = 2002
        model._jina_projector = lambda x: x

        model.processor = _JinaWordTokenizer()

        # Empirically measured under this tokenizer: 1 doc -> 114 tokens,
        # 2 docs -> 120 tokens. max_length=115 fits exactly 1 doc per chunk,
        # never 2, forcing 3 documents into 3 separate chunks.
        chunk_vectors = [
            ([1.0, 0.0], [1.0, 0.0]),  # chunk 1 (doc a): perfect match
            ([0.0, 1.0], [0.0, 1.0]),  # chunk 2 (doc b): perfect match
            ([1.0, 0.0], [1.0, 0.0]),  # chunk 3 (doc c): perfect match,
            # same direction as chunk 1
        ]
        call_count = [0]

        def _fake_hidden_states(input_ids):
            token_ids = input_ids[0].tolist()
            hidden_states = np.zeros((1, len(token_ids), 2), dtype=np.float32)
            query_vec, doc_vec = chunk_vectors[call_count[0]]
            call_count[0] += 1
            for pos, token_id in enumerate(token_ids):
                if token_id == 2002:
                    # Both positions get the same vector here - this test
                    # targets fusion, not late-position selection (already
                    # covered by test_rerank_jina_reads_late_rerank_token_position).
                    hidden_states[0, pos, :] = np.array(query_vec, dtype=np.float32)
                elif token_id == 2001:
                    hidden_states[0, pos, :] = np.array(doc_vec, dtype=np.float32)
            return mx.array(hidden_states)

        with patch.object(
            model, "_get_jina_hidden_states", side_effect=_fake_hidden_states
        ):
            result = model._rerank_jina(
                "query", ["doc a", "doc b", "doc c"], max_length=115
            )

        assert call_count[0] == 3, (
            f"Expected 3 separate chunks (1 doc each), got {call_count[0]} "
            "calls - adjust max_length if the fake tokenizer's boilerplate "
            "token count has changed."
        )

        expected_scores = [
            0.8944271909999159,
            0.4472135954999579,
            0.8944271909999159,
        ]
        assert result.scores == pytest.approx(expected_scores, abs=1e-6)
        assert result.indices == [0, 2, 1]

        # Naive (no-fusion) per-chunk scores would all be 1.0 (every doc
        # perfectly matches its own chunk's query), tying all three and
        # preserving original order [0, 1, 2] - confirm we do NOT get that.
        assert result.indices != [0, 1, 2]

        # The same per-chunk vectors on v3 must keep the original independent
        # scoring path instead of applying v3.5 block fusion.
        call_count[0] = 0
        model._is_jina_v35 = False
        with patch.object(
            model, "_get_jina_hidden_states", side_effect=_fake_hidden_states
        ):
            v3_result = model._rerank_jina(
                "query", ["doc a", "doc b", "doc c"], max_length=115
            )

        assert v3_result.scores == pytest.approx([1.0, 1.0, 1.0], abs=1e-6)
        assert v3_result.indices == [0, 1, 2]

    def test_rerank_dispatch_and_max_length_for_jina(self, tmp_path):
        """rerank() should dispatch to _rerank_jina and honor max_length semantics."""
        model_dir = self._make_jina_model_dir(tmp_path)
        model = MLXRerankerModel(str(model_dir))
        model._loaded = True
        model._is_jina_reranker = True

        mock_result = RerankOutput(scores=[0.9], indices=[0], total_tokens=10)
        with patch.object(
            model, "_rerank_jina", return_value=mock_result
        ) as mock_method:
            model.rerank("query", ["doc"])
            args, _ = mock_method.call_args
            assert args[2] == 8192

        # The default listwise window follows the tokenizer, as in the reference.
        model.processor = MagicMock(model_max_length=131072)
        with patch.object(
            model, "_rerank_jina", return_value=mock_result
        ) as mock_method:
            model.rerank("query", ["doc"])
            args, _ = mock_method.call_args
            assert args[2] == 131072

        with patch.object(
            model, "_rerank_jina", return_value=mock_result
        ) as mock_method:
            model.rerank("query", ["doc"], max_length=1024)
            args, _ = mock_method.call_args
            assert args[2] == 1024

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    def test_rerank_jina_v35_truncates_query_and_docs_to_reference_limits(
        self, tmp_path
    ):
        """A query longer than the window used to raise instead of being cut."""
        model = MLXRerankerModel(str(self._make_jina_model_dir(tmp_path)))
        model._is_jina_reranker = True
        model._is_jina_v35 = True
        model._doc_embed_token_id = 2001
        model._query_embed_token_id = 2002
        model._jina_projector = lambda x: x
        model.processor = _JinaWordTokenizer()

        with (
            patch.object(
                model, "_format_jina_prompt", wraps=model._format_jina_prompt
            ) as format_prompt,
            patch.object(
                model,
                "_get_jina_hidden_states",
                side_effect=lambda ids: mx.ones((1, ids.shape[1], 2)),
            ),
        ):
            model._rerank_jina("q " * 10000, ["d " * 10000], max_length=8192)

        query, docs = format_prompt.call_args_list[0].args[:2]
        assert len(query.split()) == 2048 - 64
        assert len(docs[0].split()) == 8192 - 1

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    def test_rerank_jina_v35_caps_docs_per_block(self, tmp_path):
        model = MLXRerankerModel(str(self._make_jina_model_dir(tmp_path)))
        model._is_jina_reranker = True
        model._is_jina_v35 = True
        model._doc_embed_token_id = 2001
        model._query_embed_token_id = 2002
        model._jina_projector = lambda x: x
        model.processor = _JinaWordTokenizer()

        with patch.object(
            model,
            "_get_jina_hidden_states",
            side_effect=lambda ids: mx.ones((1, ids.shape[1], 2)),
        ) as hidden_states:
            result = model._rerank_jina("query", ["doc"] * 130, max_length=131072)

        assert hidden_states.call_count == 2
        assert len(result.scores) == 130


class TestRerankerCompileFallback:
    """Tests for reranker compiled path fallback behavior."""

    def _make_model_dir(self, tmp_path, name="bge-reranker-v2-m3"):
        """Create a mock model directory with SequenceClassification config."""
        model_dir = tmp_path / name
        model_dir.mkdir()
        config = {
            "model_type": "modernbert",
            "architectures": ["ModernBertForSequenceClassification"],
        }
        (model_dir / "config.json").write_text(json.dumps(config))
        return model_dir

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    def test_compiled_path_fallback_on_failure(self, tmp_path):
        """Test that _rerank_seq_classification falls back to eager on compile failure."""
        model_dir = self._make_model_dir(tmp_path)
        model = MLXRerankerModel(str(model_dir))
        model._loaded = True
        model._is_causal_lm = False
        model._is_compiled = True
        model._compiled_seq_logits = MagicMock(side_effect=RuntimeError("compile fail"))

        # Mock processor
        mock_processor = MagicMock()
        mock_processor.return_value = {
            "input_ids": [[1, 2, 3, 4]],
            "attention_mask": [[1, 1, 1, 1]],
        }
        mock_processor.pad.return_value = {
            "input_ids": np.array([[1, 2, 3, 4]]),
            "attention_mask": np.array([[1, 1, 1, 1]]),
        }
        model.processor = mock_processor

        # Mock model to return pooler_output
        mock_outputs = MagicMock(spec=[])
        mock_outputs.pooler_output = mx.array([[0.85]])
        model.model = MagicMock(return_value=mock_outputs)

        result = model._rerank_seq_classification("query", ["doc"])

        assert len(result.scores) == 1
        # Compiled path failed, eager path should have been used
        model.model.assert_called_once()

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    def test_eager_path_when_not_compiled(self, tmp_path):
        """Test that _rerank_seq_classification uses eager path when not compiled."""
        model_dir = self._make_model_dir(tmp_path)
        model = MLXRerankerModel(str(model_dir))
        model._loaded = True
        model._is_causal_lm = False
        model._is_compiled = False
        model._compiled_seq_logits = None

        mock_processor = MagicMock()
        mock_processor.return_value = {
            "input_ids": [[1, 2, 3]],
            "attention_mask": [[1, 1, 1]],
        }
        mock_processor.pad.return_value = {
            "input_ids": np.array([[1, 2, 3]]),
            "attention_mask": np.array([[1, 1, 1]]),
        }
        model.processor = mock_processor

        mock_outputs = MagicMock(spec=[])
        mock_outputs.pooler_output = mx.array([[0.7]])
        model.model = MagicMock(return_value=mock_outputs)

        result = model._rerank_seq_classification("query", ["doc"])

        assert len(result.scores) == 1
        model.model.assert_called_once()

    def test_try_compile_skips_causal_lm(self, tmp_path):
        """Test that _try_compile returns False for causal-lm rerankers."""
        model_dir = tmp_path / "Qwen3-Reranker-0.6B"
        model_dir.mkdir()
        config = {
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
        }
        (model_dir / "config.json").write_text(json.dumps(config))

        model = MLXRerankerModel(str(model_dir))
        model._is_causal_lm = True
        model.model = MagicMock()

        result = model._try_compile()

        assert result is False
        assert model._compiled_seq_logits is None


class TestRerankerClose:
    """Tests for reranker unload resource release."""

    def test_close_releases_compiled_model_and_processor_resources(self):
        """close() should drop wrapper references before clearing MLX caches."""
        model = MLXRerankerModel("test-model")
        model.model = MagicMock()
        model.processor = MagicMock()
        model._loaded = True
        model._num_labels = 1
        model._is_causal_lm = True
        model._is_jina_reranker = True
        model._is_vl_reranker = True
        model._token_true_id = 1
        model._token_false_id = 2
        model._doc_embed_token_id = 3
        model._query_embed_token_id = 4
        model._jina_projector = MagicMock()
        model._is_jina_v35 = True
        model._prefix_tokens = [5]
        model._suffix_tokens = [6]
        model._is_compiled = True
        model._compiled_seq_logits = MagicMock()

        with (
            patch("omlx.models.reranker.gc.collect") as collect,
            patch("omlx.models.reranker.mx") as mock_mx,
        ):
            model.close()

        assert model.model is None
        assert model.processor is None
        assert model._compiled_seq_logits is None
        assert model._loaded is False
        assert model._num_labels is None
        assert model._is_causal_lm is False
        assert model._is_jina_reranker is False
        assert model._is_vl_reranker is False
        assert model._token_true_id is None
        assert model._token_false_id is None
        assert model._doc_embed_token_id is None
        assert model._query_embed_token_id is None
        assert model._jina_projector is None
        assert model._is_jina_v35 is False
        assert model._prefix_tokens is None
        assert model._suffix_tokens is None
        assert model._is_compiled is False
        mock_mx.synchronize.assert_called_once()
        mock_mx.clear_cache.assert_called_once()
        assert collect.call_count == 2


class TestCausalLMSharedPrefix:
    """The instruction + query run is forwarded once per request, not per document.

    Every document in a request shares the prompt run up to "<Document>: ",
    so only the first document needs it inside its own forward pass; the
    remaining documents continue from that cache. Regression tests for
    jundot/omlx#3913, where the shared run was recomputed for every document.

    Scores are compared on a tiny float32 model, where replaying a document on
    the prefilled run is exact; real quantized models also carry
    shape-dependent kernel rounding that is invisible to this comparison.
    """

    _PREFIX = [1, 2]
    _SUFFIX = [3]
    _SHARED = [100, 101, 102, 103, 104]

    class _RecordingBackbone:
        def __init__(self, backbone, runs):
            self._backbone = backbone
            self._runs = runs

        def __getattr__(self, name):
            return getattr(self._backbone, name)

        def __call__(self, input_ids, cache=None):
            self._runs.append(input_ids.shape[1])
            return self._backbone(input_ids, cache=cache)

    class _RecordingModel:
        """Forwards to a model and records the length of every token run."""

        def __init__(self, inner):
            self.inner = inner
            self.runs: list[int] = []
            self.model = TestCausalLMSharedPrefix._RecordingBackbone(
                inner.model, self.runs
            )

        def __getattr__(self, name):
            # make_prompt_cache reads make_cache/layers off the model.
            return getattr(self.inner, name)

        def __call__(self, input_ids, cache=None):
            return self.inner(input_ids, cache=cache)

    class _PromptTokenizer:
        """Yields the shared prompt run plus the document's own characters."""

        def __init__(self, shared):
            self._shared = shared

        def __call__(self, texts, max_length=None, **_kwargs):
            runs = [
                list(self._shared)
                + [ord(char) for char in text.split("<Document>: ")[1]]
                for text in texts
            ]
            if max_length is not None:
                runs = [run[:max_length] for run in runs]
            return {"input_ids": runs}

    @staticmethod
    def _tiny_qwen3():
        """A real Qwen3 CausalLM with tiny dimensions and random weights.

        Random weights are enough to exercise the genuine mlx-lm
        attention/cache path, and comparing the two scoring strategies on one
        model instance isolates the change under test.
        """
        from mlx_lm.models import qwen3

        mx.random.seed(0)
        return qwen3.Model(
            qwen3.ModelArgs(
                model_type="qwen3",
                hidden_size=32,
                num_hidden_layers=2,
                intermediate_size=64,
                num_attention_heads=4,
                rms_norm_eps=1e-6,
                vocab_size=512,
                num_key_value_heads=2,
                max_position_embeddings=512,
                head_dim=8,
                tie_word_embeddings=False,
                rope_theta=1_000_000.0,
            )
        )

    @classmethod
    def _pair_runs(cls, documents, max_content_tokens=None):
        """The full prefix + content + suffix sequence of every pair."""
        runs = [list(cls._SHARED) + [ord(char) for char in doc] for doc in documents]
        if max_content_tokens is not None:
            runs = [run[:max_content_tokens] for run in runs]
        return [list(cls._PREFIX) + run + list(cls._SUFFIX) for run in runs]

    @staticmethod
    def _per_document_scores(model, runs, true_id, false_id):
        """The pre-#3913 scoring loop: one full forward pass per document."""
        scores = []
        for ids in runs:
            logits = model(mx.array([ids]))
            last_logits = logits[0, -1, :]
            paired = mx.array([last_logits[false_id], last_logits[true_id]])
            probs = mx.softmax(paired)
            mx.eval(probs)
            scores.append(probs[1].item())
        return scores

    def _make_reranker(self, tmp_path, model, tokenizer):
        model_dir = tmp_path / "Qwen3-Reranker-tiny"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(
            json.dumps({"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"]})
        )
        reranker = MLXRerankerModel(str(model_dir))
        reranker._is_causal_lm = True
        reranker._loaded = True
        reranker._token_true_id = 1
        reranker._token_false_id = 0
        reranker._prefix_tokens = self._PREFIX
        reranker._suffix_tokens = self._SUFFIX
        reranker.processor = tokenizer
        reranker.model = model
        return reranker

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    @pytest.mark.parametrize(
        ("documents", "expected_runs"),
        [
            pytest.param(["aa", "bb", "cc", "dd"], [10, 3, 3, 3], id="four-documents"),
            pytest.param(["aa"], [10], id="single-document"),
        ],
    )
    def test_shared_prompt_run_is_forwarded_once(
        self, tmp_path, documents, expected_runs
    ):
        """Only the first pass carries the shared run; a single-document request
        is still exactly one full pass."""
        model = self._RecordingModel(self._tiny_qwen3())
        reranker = self._make_reranker(
            tmp_path, model, self._PromptTokenizer(self._SHARED)
        )

        result = reranker._rerank_causal_lm("query", documents)

        # 2 prefix + 5 shared + 2 document + 1 suffix for the first pass, then
        # 2 document + 1 suffix per remaining document.
        assert model.runs == expected_runs
        # The API-visible token accounting still counts every pair in full.
        assert result.total_tokens == 10 * len(documents)

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    @pytest.mark.parametrize(
        ("documents", "distinct"),
        [
            pytest.param(["aa"], True, id="one-document"),
            pytest.param(["aa", "bb"], True, id="two-documents"),
            pytest.param(
                ["alpha", "beta", "gamma", "delta", "epsilon"],
                True,
                id="five-documents",
            ),
            pytest.param(["aa", "aa", "aa"], False, id="identical-documents"),
            pytest.param(["", "aa"], True, id="shortest-document-first"),
        ],
    )
    def test_scores_match_a_per_document_forward(self, tmp_path, documents, distinct):
        """Replaying a document's own tokens on the prefilled cache must yield
        the same yes/no probability as the full per-document forward."""
        model = self._tiny_qwen3()
        reranker = self._make_reranker(
            tmp_path, model, self._PromptTokenizer(self._SHARED)
        )
        runs = self._pair_runs(documents)
        expected = self._per_document_scores(model, runs, 1, 0)
        # Guards against a vacuous comparison: documents that differ must
        # actually score differently before the change.
        assert len({round(score, 4) for score in expected}) == (
            len(documents) if distinct else 1
        )

        result = reranker._rerank_causal_lm("query", documents)

        assert [round(score, 4) for score in result.scores] == [
            round(score, 4) for score in expected
        ]
        if distinct:
            # Identical documents tie, and reusing the cache can move a tie by
            # less than the 1e-4 compared above, so only distinct scores pin
            # the ordering.
            assert result.indices == sorted(
                range(len(documents)), key=lambda index: -expected[index]
            )

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    def test_scores_match_a_per_document_forward_when_truncated(self, tmp_path):
        """Truncation still applies to the content run only, and the truncated
        shared run is still forwarded once."""
        documents = ["aa", "bb", "cc"]
        # max_length 9 leaves 9 - 2 prefix - 1 suffix = 6 content tokens, so
        # every content keeps the 5-token shared run plus its first character.
        max_content_tokens = 9 - len(self._PREFIX) - len(self._SUFFIX)
        model = self._tiny_qwen3()
        recorder = self._RecordingModel(model)
        reranker = self._make_reranker(
            tmp_path, recorder, self._PromptTokenizer(self._SHARED)
        )
        runs = self._pair_runs(documents, max_content_tokens)
        expected = self._per_document_scores(model, runs, 1, 0)

        result = reranker._rerank_causal_lm("query", documents, max_length=9)

        assert recorder.runs == [9, 2, 2]
        assert [round(score, 4) for score in result.scores] == [
            round(score, 4) for score in expected
        ]

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    def test_no_documents_forwards_nothing(self, tmp_path):
        """An empty document list still forwards nothing and returns empty."""
        model = self._RecordingModel(self._tiny_qwen3())
        reranker = self._make_reranker(
            tmp_path, model, self._PromptTokenizer(self._SHARED)
        )

        result = reranker._rerank_causal_lm("query", [])

        assert (result.scores, result.indices, result.total_tokens) == ([], [], 0)
        assert model.runs == []


class TestCausalLMScorePrecision:
    class _GapModel:
        """Tiny model whose last-position logits have a given yes - no gap."""

        def __init__(self, inner, gaps):
            self.inner = inner
            self.gaps = list(gaps)

        def __getattr__(self, name):
            return getattr(self.inner, name)

        def __call__(self, input_ids, cache=None):
            return self.inner(input_ids, cache=cache)

        def lm_head(self, hidden):
            logits = np.zeros((1, 1, self.inner.args.vocab_size), dtype=np.float32)
            logits[0, -1, 1] = self.gaps.pop(0)
            return mx.array(logits).astype(mx.bfloat16)

    @pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
    def test_score_is_the_yes_probability(self, tmp_path):
        helpers = TestCausalLMSharedPrefix()
        gaps = [-2.0, 0.0, 3.0, 6.0]
        reranker = helpers._make_reranker(
            tmp_path,
            self._GapModel(helpers._tiny_qwen3(), gaps),
            helpers._PromptTokenizer(helpers._SHARED),
        )
        result = reranker._rerank_causal_lm("query", ["d"] * len(gaps))

        assert result.scores == pytest.approx(
            [0.11920292, 0.5, 0.95257413, 0.99752738], abs=1e-7
        )
