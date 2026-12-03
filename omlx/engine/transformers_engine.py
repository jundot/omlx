# SPDX-License-Identifier: Apache-2.0
"""Serve embedding and reranker checkpoints with Hugging Face Transformers on
PyTorch MPS instead of MLX."""

import gc
import json
import logging
from pathlib import Path

import numpy as np
from safetensors import safe_open
from transformers import (
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DynamicCache,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from ..cache.transformers_cache import _REFUSED_MODEL_TYPES
from ..formats import FormatRefusedError
from ..model_discovery import (
    CAUSAL_LM_RERANKER_ARCHITECTURES,
    MULTIMODAL_RERANKER_ARCHITECTURES,
)
from ..models.embedding import MLXEmbeddingModel, sentence_transformers_dense_modules
from ..models.reranker import MLXRerankerModel
from ..patches.format_load import refuse_format_checkpoint
from ..utils.metal_sync import record_torch_mps_bytes

try:
    import torch
except ImportError:
    torch = None

logger = logging.getLogger(__name__)

TRANSFORMERS_ENGINE = "transformers"
TRANSFORMERS_ENGINE_TYPES = ("batched", "vlm", "embedding", "reranker")
_SAFETENSORS_FLOAT_DTYPES = {"BF16": "bfloat16", "F16": "float16", "F32": "float32"}


def pytorch_version() -> str | None:
    """The PyTorch version this process runs the engine with, else None."""
    if torch is None or torch.__version__.endswith("+omlx-stub"):
        return None
    return torch.__version__


def transformers_engine_problem(
    engine_type: str, enabled: bool, model_path: str
) -> str:
    """Why the Transformers engine cannot serve the model of ``engine_type`` at
    ``model_path``.

    Empty when it can.
    """
    if engine_type not in TRANSFORMERS_ENGINE_TYPES:
        return (
            "The Transformers engine serves language, embedding and reranker "
            "models only"
        )
    path = Path(model_path)
    if not any(path.glob("*.safetensors")) and not any(path.glob("pytorch_model*.bin")):
        return "The Transformers engine needs safetensors or PyTorch weight files"
    config = json.loads((path / "config.json").read_text())
    try:
        refuse_format_checkpoint(path, "Transformers", config=config)
    except FormatRefusedError as err:
        return str(err)
    quantization = config.get("quantization_config") or config.get("quantization")
    if quantization and "quant_method" not in quantization:
        return (
            "The Transformers engine loads Hugging Face weights, and this "
            "checkpoint is quantized for MLX"
        )
    for model_type in _config_model_types(config) & _REFUSED_MODEL_TYPES.keys():
        return f"{model_type}: {_REFUSED_MODEL_TYPES[model_type]}"
    if not enabled:
        return "The Transformers engine is turned off in Settings > Integrations"
    if pytorch_version() is None:
        return (
            "The Transformers engine needs the PyTorch runtime. Download it in "
            "Settings > Integrations, then restart the server"
        )
    return ""


def record_mps_memory() -> None:
    """Record the PyTorch MPS tensor bytes for the memory accounting; call it
    on the PyTorch thread."""
    record_torch_mps_bytes(torch.mps.current_allocated_memory())


def transformers_engine_note(model_path: str) -> str:
    """A caveat to show next to the Transformers engine for the model at
    ``model_path``; empty when there is none."""
    config = json.loads((Path(model_path) / "config.json").read_text())
    if "minimax" in _config_model_types(config):
        return (
            "Transformers serves this model, but continuing a cached prompt runs "
            "token by token and can be slow."
        )
    return ""


def _config_model_types(config: dict) -> set[str]:
    return {
        config.get("model_type"),
        (config.get("text_config") or {}).get("model_type"),
    }


def _checkpoint_dtype(model_path: Path) -> "torch.dtype | str":
    dtypes = set()
    for shard in model_path.glob("*.safetensors"):
        with safe_open(str(shard), framework="pt") as fh:
            names = fh.keys()
            dtypes.update(fh.get_slice(name).get_dtype() for name in names)
    floats = dtypes & _SAFETENSORS_FLOAT_DTYPES.keys()
    if len(floats) != 1:
        return "auto"
    return getattr(torch, _SAFETENSORS_FLOAT_DTYPES[floats.pop()])


def _load_on_mps(
    auto_class: type,
    model_name: str,
    trust_remote_code: bool,
    *,
    revision: str | None = None,
) -> PreTrainedModel:
    kwargs: dict[str, object] = {
        "dtype": _checkpoint_dtype(Path(model_name)),
        "use_kernels": False,
        "trust_remote_code": trust_remote_code,
    }
    if revision is not None:
        kwargs["revision"] = revision
    model = auto_class.from_pretrained(model_name, **kwargs).to("mps")
    torch.mps.synchronize()
    record_mps_memory()
    return model


def _dense_modules(model_path: Path) -> list["torch.nn.Module"]:
    layers = []
    for path, config, activation in sentence_transformers_dense_modules(model_path):
        if not hasattr(torch.nn, activation):
            raise ValueError(
                f"The Transformers engine does not run the Dense activation {activation}"
            )
        linear = torch.nn.Linear(
            config["in_features"], config["out_features"], bias=config.get("bias", True)
        )
        with safe_open(str(path / "model.safetensors"), framework="pt") as fh:
            linear.load_state_dict(
                {key: fh.get_tensor(f"linear.{key}") for key in linear.state_dict()}
            )
        layers += [linear, getattr(torch.nn, activation)()]
    return layers


def _pool(hidden: "torch.Tensor", mask: "torch.Tensor", mode: str | None):
    if mode == "cls":
        return hidden[:, 0]
    if mode == "lasttoken":
        last = mask.shape[1] - 1 - mask.flip(1).argmax(dim=1)
        return hidden[torch.arange(hidden.shape[0], device=hidden.device), last]
    weights = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1e-9)


def _refuse_transformers_format(model_name: str, loader: str) -> str | None:
    local = Path(model_name).expanduser()
    if local.exists() or local.is_absolute():
        refuse_format_checkpoint(local, loader)
        return None
    from transformers.utils.hub import cached_file

    cfg = cached_file(model_name, "config.json")
    if cfg is not None:
        snapshot = Path(cfg).parent
        refuse_format_checkpoint(snapshot, loader)
        return snapshot.name if snapshot.parent.name == "snapshots" else None
    return None


class _OnMPS:
    def close(self) -> None:
        self.model = None
        self.processor = None
        self._head = None
        self._loaded = False
        gc.collect()
        torch.mps.empty_cache()
        record_mps_memory()


class TorchEmbeddingModel(_OnMPS, MLXEmbeddingModel):
    """Embedding model served by Hugging Face Transformers on PyTorch MPS.

    Pools the last hidden state with the checkpoint's declared mode (mean when
    none is declared), runs the sentence-transformers Dense modules listed in
    ``modules.json`` and L2-normalizes the result. Text inputs only.
    """

    def load(self) -> None:
        if self._loaded:
            return
        revision = _refuse_transformers_format(
            self.model_name, "Transformers embedding"
        )
        self._pooling_mode, self._pooling_source = self._resolve_pooling_mode()
        tok_kwargs: dict[str, object] = {"trust_remote_code": self.trust_remote_code}
        if revision is not None:
            tok_kwargs["revision"] = revision
        self.processor = AutoTokenizer.from_pretrained(self.model_name, **tok_kwargs)
        head = torch.nn.Sequential(*_dense_modules(Path(self.model_name)))
        self.model = _load_on_mps(
            AutoModel, self.model_name, self.trust_remote_code, revision=revision
        )
        self._head = head.to("mps")
        self._hidden_size = self.model.config.hidden_size
        self._loaded = True
        logger.info(
            "Embedding model loaded via Transformers: %s (dtype=%s, pooling=%s, "
            "source: %s)",
            self.model_name,
            self.model.dtype,
            self._pooling_mode or "mean",
            self._pooling_source,
        )

    def effective_max_length(self, max_length: int | None = None) -> int:
        limit = self._positive_context_length(
            getattr(self.processor, "model_max_length", None)
        )
        resolved = super().effective_max_length(max_length)
        return min(resolved, limit) if limit else resolved

    def _embed_batch(
        self,
        processor: PreTrainedTokenizerBase,
        normalized_inputs: list[dict[str, str]],
        max_length: int,
        padding: bool,
        truncation: bool,
        uses_custom_embedding_inputs: bool,
    ) -> tuple[list[list[float]], int]:
        encoded = processor(
            [item["text"] for item in normalized_inputs if "text" in item],
            padding=padding,
            truncation=truncation,
            max_length=max_length,
            return_tensors="pt",
        ).to("mps")
        mask = encoded["attention_mask"]
        with torch.inference_mode():
            hidden = self.model(**encoded).last_hidden_state
            pooled = self._head(_pool(hidden, mask, self._pooling_mode).float())
            rows = torch.nn.functional.normalize(pooled, dim=-1).tolist()
            tokens = int(mask.sum())
        torch.mps.synchronize()
        return rows, tokens


class TorchRerankerModel(_OnMPS, MLXRerankerModel):
    """Reranker served by Hugging Face Transformers on PyTorch MPS.

    Serves sequence-classification heads and yes/no CausalLM rerankers.
    """

    def load(self) -> None:
        if self._loaded:
            return
        revision = _refuse_transformers_format(self.model_name, "Transformers reranker")
        self._validate_architecture()
        arch = self._get_architecture()
        if arch in MULTIMODAL_RERANKER_ARCHITECTURES or arch == "JinaForRanking":
            raise ValueError(f"The Transformers engine does not serve {arch} rerankers")
        tok_kwargs: dict[str, object] = {"trust_remote_code": self.trust_remote_code}
        if revision is not None:
            tok_kwargs["revision"] = revision
        self.processor = AutoTokenizer.from_pretrained(self.model_name, **tok_kwargs)
        self._is_causal_lm = arch in CAUSAL_LM_RERANKER_ARCHITECTURES
        if self._is_causal_lm:
            self._init_causal_lm_prompt(self.processor)
            self.model = _load_on_mps(
                AutoModelForCausalLM,
                self.model_name,
                self.trust_remote_code,
                revision=revision,
            )
            self._num_labels = 2
        else:
            self.model = _load_on_mps(
                AutoModelForSequenceClassification,
                self.model_name,
                self.trust_remote_code,
                revision=revision,
            )
            self._num_labels = self.model.config.num_labels
        self._loaded = True
        logger.info(
            "Reranker model loaded via Transformers: %s (arch=%s, dtype=%s)",
            self.model_name,
            arch,
            self.model.dtype,
        )

    def _causal_lm_scores(
        self, all_input_ids: list[list[int]], shared_len: int
    ) -> list[float]:
        scores = []
        cache = DynamicCache(config=self.model.config)
        with torch.inference_mode():
            for index, ids in enumerate(all_input_ids):
                tail = ids if index == 0 else ids[shared_len:]
                logits = self.model(
                    input_ids=torch.tensor([tail], device="mps"),
                    cache=cache,
                    logits_to_keep=1,
                ).logits[0, -1]
                cache.crop(shared_len - len(ids))
                scores.append(
                    self._yes_probability(
                        logits[self._token_true_id].item(),
                        logits[self._token_false_id].item(),
                    )
                )
        torch.mps.synchronize()
        return scores

    def _seq_classification_scores(
        self, input_ids: np.ndarray, attention_mask: np.ndarray
    ) -> list[float]:
        with torch.inference_mode():
            logits = self.model(
                input_ids=torch.from_numpy(input_ids).to("mps"),
                attention_mask=torch.from_numpy(attention_mask).to("mps"),
            ).logits.float()
            probs = logits.sigmoid() if logits.shape[-1] == 1 else logits.softmax(-1)
            scores = probs[:, -1].tolist()
        torch.mps.synchronize()
        return scores
