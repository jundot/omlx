# SPDX-License-Identifier: Apache-2.0
"""
NVIDIA Nemotron 3.5 Decision 8B served through ``/v1/systemone``.

The checkpoint is a bidirectional Ministral 3 Transformer with label-token
readout at a trailing mask token, described by ``decision.json`` and
``decision_template.jinja``. This module runs the documented accuracy layout
(``state_sees_own_question``): one fully bidirectional forward pass per
question, projecting only the question's candidate rows in FP32.
"""

import json
import math
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeGuard

import mlx.core as mx
import numpy as np
from mlx_lm.models.ministral3 import _get_llama_4_attn_scale

from ..model_discovery import NEMOTRON_DECISION_CONFIG, NEMOTRON_DECISION_TEMPLATE
from ..utils.model_loading import (
    lm_load_compat,
    materialize_lazy_state,
    maybe_apply_pre_load_patches,
)
from .d3 import check_json
from .decision import (
    ChunkSize,
    DecisionContextLengthError,
    DecisionRequestError,
    output_rows,
    round4,
)
from .openjev import choice_confidence, score_confidence

NOUL_OPTIONS = ("false", "true")
QUESTION_KINDS = ("choice", "score", "noul")
DEFAULT_NOUL_DESCRIPTIONS = {
    "false": "No, the condition does not hold.",
    "true": "Yes, the condition holds.",
}
DEFAULT_MAX_INPUT_TOKENS = 131072
DEFAULT_MAX_QUESTIONS = 512
DEFAULT_MAX_CANDIDATES = 1024


def _is_int(value: object) -> TypeGuard[int]:
    return type(value) is int


@dataclass(frozen=True)
class NemotronConfig:
    """Validated subset of a checkpoint's ``decision.json``."""

    labels: dict[str, list[str]]
    temperature: dict[str, float]
    max_candidates_per_read: int
    max_questions: int
    max_input_tokens: int
    readout_token_id: int
    state_end_token_id: int | None


@dataclass(frozen=True)
class NemotronQuestion:
    id: str
    kind: str
    instructions: Any
    options: list[str]
    descriptions: list[Any]
    labels: list[str]
    candidate_ids: list[int]


@dataclass(frozen=True)
class NemotronSequence:
    question: NemotronQuestion
    ids: np.ndarray


@dataclass(frozen=True)
class NemotronPlan:
    questions: dict[str, Any]
    sequences: list[NemotronSequence]


def load_decision_config(model_path: Path) -> tuple[NemotronConfig, str]:
    """Read and validate ``decision.json`` and ``decision_template.jinja``."""
    raw = json.loads((model_path / NEMOTRON_DECISION_CONFIG).read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"{NEMOTRON_DECISION_CONFIG} must be a JSON object")
    template = (model_path / NEMOTRON_DECISION_TEMPLATE).read_text()
    if not template.strip():
        raise ValueError(f"{NEMOTRON_DECISION_TEMPLATE} must not be empty")

    readout_token_id = raw.get("readout_token_id")
    if not _is_int(readout_token_id) or readout_token_id < 0:
        raise ValueError("readout_token_id must be a nonnegative integer")
    state_end_token_id = raw.get("state_end_token_id")
    if state_end_token_id is not None and (
        not _is_int(state_end_token_id)
        or state_end_token_id < 0
        or state_end_token_id == readout_token_id
    ):
        raise ValueError(
            "state_end_token_id must be a distinct nonnegative integer or null"
        )

    noul_options = raw.get("noul_options")
    if noul_options != list(NOUL_OPTIONS):
        raise ValueError("noul_options must be ['false', 'true']")

    max_candidates = raw.get("max_candidates_per_read", DEFAULT_MAX_CANDIDATES)
    max_questions = raw.get("max_questions", DEFAULT_MAX_QUESTIONS)
    max_input_tokens = raw.get("max_input_tokens", DEFAULT_MAX_INPUT_TOKENS)
    for name, value in (
        ("max_candidates_per_read", max_candidates),
        ("max_questions", max_questions),
        ("max_input_tokens", max_input_tokens),
    ):
        if not _is_int(value) or value < 1:
            raise ValueError(f"{name} must be a positive integer")

    raw_labels = raw.get("labels")
    raw_temps = raw.get("temperature")
    if raw_temps is None:
        raw_temps = {}
    if not isinstance(raw_labels, dict):
        raise ValueError("labels must be a JSON object")
    if not isinstance(raw_temps, dict):
        raise ValueError("temperature must be a JSON object")

    labels: dict[str, list[str]] = {}
    temperature: dict[str, float] = {}
    for kind in QUESTION_KINDS:
        entries = raw_labels.get(kind)
        if (
            not isinstance(entries, list)
            or not entries
            or any(not isinstance(item, str) or not item for item in entries)
            or len(set(entries)) != len(entries)
        ):
            raise ValueError(f"labels.{kind} must be a nonempty list of unique strings")
        labels[kind] = list(entries)
        raw_temp = raw_temps.get(kind, 1.0)
        temp = float(raw_temp) if isinstance(raw_temp, int | float) else math.nan
        if isinstance(raw_temp, bool) or not math.isfinite(temp) or temp <= 0:
            raise ValueError(f"temperature.{kind} must be a positive finite number")
        temperature[kind] = temp

    return (
        NemotronConfig(
            labels=labels,
            temperature=temperature,
            max_candidates_per_read=max_candidates,
            max_questions=max_questions,
            max_input_tokens=max_input_tokens,
            readout_token_id=readout_token_id,
            state_end_token_id=state_end_token_id,
        ),
        template,
    )


def resolve_label_ids(tokenizer: Any, labels: dict[str, list[str]]) -> dict[str, int]:
    """Map every configured answer label to its single non-unk token id."""
    label_ids: dict[str, int] = {}
    unk_id = tokenizer.unk_token_id
    for kind in QUESTION_KINDS:
        seen_ids: set[int] = set()
        for code in labels[kind]:
            token_id = label_ids.get(code)
            if token_id is None:
                ids = tokenizer.encode(code, add_special_tokens=False)
                if len(ids) != 1 or ids[0] == unk_id:
                    raise ValueError(
                        f"label {code!r} for {kind} is not a single known token"
                    )
                token_id = int(ids[0])
                label_ids[code] = token_id
            if token_id in seen_ids:
                raise ValueError(
                    f"labels.{kind} contains codes mapping to the same token id "
                    f"{token_id}"
                )
            seen_ids.add(token_id)
    return label_ids


def normalize_question(
    question_id: str,
    question: dict[str, Any],
    config: NemotronConfig,
    label_ids: dict[str, int],
) -> NemotronQuestion:
    """Validate one System One question against the checkpoint rules."""
    if not isinstance(question_id, str) or not question_id:
        raise DecisionRequestError("question id must be a nonempty string")
    if not isinstance(question, dict):
        raise DecisionRequestError(f"questions.{question_id}: must be an object")
    kind = question.get("type")
    if kind not in QUESTION_KINDS:
        raise DecisionRequestError(
            f"questions.{question_id}: unsupported type {kind!r} "
            "(choice, noul or score)"
        )
    if "instructions" not in question:
        raise DecisionRequestError(f"questions.{question_id}: instructions is required")
    if set(question) - {"type", "instructions", "criteria"}:
        raise DecisionRequestError(
            f"questions.{question_id}: unsupported question fields"
        )
    instructions = question["instructions"]
    check_json(instructions, f"questions.{question_id}.instructions")
    criteria = question.get("criteria")
    if criteria is not None:
        check_json(criteria, f"questions.{question_id}.criteria")

    if kind == "noul":
        if criteria is not None and (
            not isinstance(criteria, dict) or set(criteria) - set(NOUL_OPTIONS)
        ):
            raise DecisionRequestError(
                f"questions.{question_id}: noul criteria may only contain "
                "'false' and 'true'"
            )
        given = criteria or {}
        options = list(NOUL_OPTIONS)
        descriptions = [
            given.get("false", DEFAULT_NOUL_DESCRIPTIONS["false"]),
            given.get("true", DEFAULT_NOUL_DESCRIPTIONS["true"]),
        ]
    elif kind == "choice":
        if (
            not isinstance(criteria, dict)
            or len(criteria) < 2
            or any(not isinstance(key, str) or not key for key in criteria)
        ):
            raise DecisionRequestError(
                f"questions.{question_id}: choice criteria must contain at least "
                "two named options"
            )
        options = list(criteria)
        descriptions = list(criteria.values())
    else:
        if not isinstance(criteria, list) or len(criteria) < 2:
            raise DecisionRequestError(
                f"questions.{question_id}: score criteria must contain at least "
                "two ordered levels"
            )
        options = [str(index) for index in range(len(criteria))]
        descriptions = list(criteria)

    max_options = min(len(config.labels[kind]), config.max_candidates_per_read)
    if len(options) > max_options:
        raise DecisionRequestError(
            f"questions.{question_id}: {len(options)} options exceeds limit "
            f"{max_options}"
        )
    codes = config.labels[kind][: len(options)]
    return NemotronQuestion(
        id=question_id,
        kind=kind,
        instructions=instructions,
        options=options,
        descriptions=descriptions,
        labels=codes,
        candidate_ids=[label_ids[code] for code in codes],
    )


def _render_part(tokenizer: Any, template: str, content: str, part: str) -> list[int]:
    return list(
        tokenizer.apply_chat_template(
            [{"role": "user", "content": ""}],
            chat_template=template,
            decision_content=content,
            decision_part=part,
            sanitize_control_tokens=True,
            tokenize=True,
            return_dict=False,
            add_generation_prompt=False,
        )
    )


def encode_request(
    tokenizer: Any,
    template: str,
    config: NemotronConfig,
    label_ids: dict[str, int],
    request: dict[str, Any],
    max_positions: int | None,
) -> NemotronPlan:
    """Validate and tokenize one request in ``state_sees_own_question`` layout."""
    if request.get("images") or request.get("videos"):
        raise DecisionRequestError("this model does not take images or videos")
    if "assets" in request and (
        not isinstance(request["assets"], dict) or request["assets"]
    ):
        raise DecisionRequestError("assets must be an empty object")
    if "state" not in request or request["state"] is None:
        raise DecisionRequestError("state is required")
    state = request["state"]
    check_json(state, "state")
    questions = request.get("questions")
    if (
        not isinstance(questions, dict)
        or not 1 <= len(questions) <= config.max_questions
    ):
        raise DecisionRequestError(
            f"questions must contain 1 to {config.max_questions} named questions"
        )

    limit = (
        config.max_input_tokens
        if max_positions is None
        else min(config.max_input_tokens, max_positions)
    )
    readout_id = config.readout_token_id
    separator = config.state_end_token_id
    state_ids: list[int] = []
    if separator is not None:
        # Leave the outer JSON object open so each question appends cleanly.
        state_json = json.dumps({"state": state}, ensure_ascii=False)[:-1]
        state_ids = _render_part(tokenizer, template, state_json, "state")
        if separator in state_ids or readout_id in state_ids:
            raise DecisionRequestError(
                "state already contains a reserved readout or separator token"
            )
        state_ids.append(separator)

    sequences: list[NemotronSequence] = []
    for question_id, raw_question in questions.items():
        item = normalize_question(question_id, raw_question, config, label_ids)
        options_payload = [
            {"code": code, "label": opt, "meaning": desc}
            for code, opt, desc in zip(
                item.labels, item.options, item.descriptions, strict=True
            )
        ]
        question_fields = {"question": item.instructions, "options": options_payload}
        if separator is None:
            content = json.dumps(
                {"state": state, **question_fields}, ensure_ascii=False
            )
            q_ids = _render_part(tokenizer, template, content, "full")
        else:
            suffix = ", " + json.dumps(question_fields, ensure_ascii=False)[1:]
            q_ids = _render_part(tokenizer, template, suffix, "question")
            if separator in q_ids:
                raise DecisionRequestError(
                    f"questions.{item.id}: contains reserved separator token"
                )
        if not q_ids or q_ids[-1] != readout_id or q_ids.count(readout_id) != 1:
            raise DecisionRequestError(
                "decision template must produce exactly one trailing readout token"
            )
        full_ids = q_ids if separator is None else state_ids + q_ids
        if len(full_ids) > limit:
            raise DecisionContextLengthError(
                f"questions.{item.id}: {len(full_ids)} tokens exceeds limit {limit}; "
                "input is not truncated"
            )
        sequences.append(NemotronSequence(item, np.asarray(full_ids, dtype=np.int32)))

    return NemotronPlan(questions=questions, sequences=sequences)


def format_answer(question: NemotronQuestion, probabilities: list[float]) -> dict:
    """Build a System One answer from probabilities in option order."""
    if question.kind == "noul":
        return {"type": "noul", "noul": round4(probabilities[1])}
    rounded = {
        opt: round4(p) for opt, p in zip(question.options, probabilities, strict=True)
    }
    if question.kind == "score":
        expected = sum(index * p for index, p in enumerate(probabilities))
        return {
            "type": "score",
            "score": round4(expected),
            "confidence": round4(score_confidence(probabilities)),
            "legend": dict(zip(question.options, question.descriptions, strict=True)),
            "probabilities": rounded,
        }
    best = int(np.argmax(probabilities))
    return {
        "type": "choice",
        "choice": question.options[best],
        "confidence": round4(choice_confidence(probabilities)),
        "probabilities": rounded,
    }


class NemotronDecisionModel:
    """NVIDIA Nemotron 3.5 Decision 8B on a bidirectional Ministral 3 backbone."""

    has_vision = False

    def __init__(self, model_path: str, trust_remote_code: bool = False):
        self.model_path = model_path
        self.trust_remote_code = trust_remote_code
        self.model: Any = None
        self._text_model: Any = None
        self._lm_head: Any = None
        self._tokenizer: Any = None
        self._config: NemotronConfig
        self._template = ""
        self._label_ids: dict[str, int] = {}
        self._attn_scale_beta = 0.0
        self._orig_max_pos = DEFAULT_MAX_INPUT_TOKENS
        self._max_positions: int | None = None

    def load(self) -> None:
        path = Path(self.model_path)
        config, template = load_decision_config(path)
        model_config = json.loads((path / "config.json").read_text())
        maybe_apply_pre_load_patches(self.model_path)
        model, wrapper = lm_load_compat(
            self.model_path, trust_remote_code=self.trust_remote_code
        )
        materialize_lazy_state(model)
        tokenizer = wrapper._tokenizer
        if (
            config.state_end_token_id is not None
            and config.state_end_token_id not in tokenizer.added_tokens_decoder
        ):
            raise ValueError(
                "state_end_token_id must identify an added tokenizer token"
            )
        label_ids = resolve_label_ids(tokenizer, config.labels)
        vocab_size = model_config.get("vocab_size")
        if _is_int(vocab_size) and vocab_size > 0:
            checked_ids = [config.readout_token_id, *label_ids.values()]
            if config.state_end_token_id is not None:
                checked_ids.append(config.state_end_token_id)
            for token_id in checked_ids:
                if token_id >= vocab_size:
                    raise ValueError(
                        f"decision token id {token_id} is outside vocab_size "
                        f"{vocab_size}"
                    )
        rope = model_config.get("rope_parameters") or {}
        max_positions = model_config.get("max_position_embeddings")
        self.model = model
        self._text_model = model.model
        lm_head = getattr(model, "lm_head", None)
        self._lm_head = self._text_model.embed_tokens if lm_head is None else lm_head
        self._tokenizer = tokenizer
        self._config = config
        self._template = template
        self._label_ids = label_ids
        self._attn_scale_beta = float(rope.get("llama_4_scaling_beta", 0.0))
        self._orig_max_pos = int(
            rope.get(
                "original_max_position_embeddings",
                max_positions or DEFAULT_MAX_INPUT_TOKENS,
            )
        )
        self._max_positions = int(max_positions) if max_positions else None

    def close(self) -> None:
        self.model = None
        self._text_model = None
        self._lm_head = None
        self._tokenizer = None

    def encode(self, request: dict[str, Any], truncate: bool = True) -> NemotronPlan:
        """Validate and tokenize the request; ``truncate`` is accepted for API symmetry."""
        return encode_request(
            self._tokenizer,
            self._template,
            self._config,
            self._label_ids,
            request,
            self._max_positions,
        )

    def run(
        self, plan: NemotronPlan, chunk_size: ChunkSize
    ) -> Generator[int, None, dict]:
        """Run one bidirectional forward per question in layer steps and read out."""
        layers = self._text_model.layers
        depth = len(layers)
        answers: dict[str, dict] = {}
        input_tokens = 0
        for seq in plan.sequences:
            length = len(seq.ids)
            hidden = self._text_model.embed_tokens(mx.array(seq.ids)[None])
            attn_scale = _get_llama_4_attn_scale(
                length, 0, self._attn_scale_beta, self._orig_max_pos
            ).astype(hidden.dtype)
            done = 0
            while done < depth:
                end = min(depth, done + max(1, chunk_size() * depth // length))
                for layer in layers[done:end]:
                    hidden = layer(hidden, attn_scale, None, None)
                mx.eval(hidden)
                yield length * end // depth - length * done // depth
                done = end
            last_hidden = self._text_model.norm(hidden[0, -1]).astype(mx.float32)
            rows = output_rows(
                self._lm_head,
                mx.array(seq.question.candidate_ids, dtype=mx.int32),
            ).astype(mx.float32)
            temp = self._config.temperature[seq.question.kind]
            probs = mx.softmax((last_hidden @ rows.T) / temp, axis=-1)
            mx.eval(probs)
            answers[seq.question.id] = format_answer(
                seq.question, [float(p) for p in np.asarray(probs)]
            )
            input_tokens += length
        return {"answers": answers, "input_tokens": input_tokens}
