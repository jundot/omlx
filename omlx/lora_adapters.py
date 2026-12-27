"""LoRA adapters applied on top of a loaded model.

The adapter stays separate from the base weights: each targeted projection is
wrapped so it returns base(x) + (x @ A) @ B. Merging the update into quantized
weights would round most of it away, so the base module is never changed.

Two on-disk formats are read:
- Hugging Face PEFT: adapter_config.json (peft_type LORA) + adapter_model.safetensors
- mlx-lm / mlx-vlm: adapter_config.json with lora_parameters + adapters.safetensors

Only projections inside the decoder layers can be targeted, plus the untied
LM head of Qwen4 models. Embeddings, vision towers and MoE experts are refused
with a reason.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten

from .model_settings import is_qwen4_exp_model_type
from .oqh import runtime as oqh_runtime
from .patches.inkling2.model import Inkling2Attention
from .patches.mistral_large5.config import blocks_of_sublayers
from .patches.mistral_large5.gdp import MistralGDPAttention
from .patches.mistral_large5.release import (
    FUSED_PART,
    GDP_FUSIONS,
    MQA_FUSIONS,
    rename,
)

CONFIG_FILE = "adapter_config.json"
PEFT_WEIGHTS = "adapter_model.safetensors"
MLX_WEIGHTS = "adapters.safetensors"

_PEFT_KEY = re.compile(
    r"^(?:base_model\.model\.)?(.+)\.lora_([AB])(?:\.default)?\.weight$"
)
_MLX_KEY = re.compile(r"^(.+)\.lora_([ab])$")
_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.(.+)$")
_LM_HEAD = re.compile(r"^(?:language_model\.)?lm_head$")
# Containers whose "layers.N" is not the language-model decoder stack.
_NON_DECODER = re.compile(r"vision|visual|audio|image|encoder|projector|mtp")

# PEFT options that change the forward beyond base(x) + scale * B(A(x)).
_PEFT_UNSUPPORTED = {
    "use_dora": "DoRA adapters",
    "modules_to_save": "adapters that also replace whole modules (modules_to_save)",
    "trainable_token_indices": "adapters that train token embeddings",
    "target_parameters": "adapters that target raw parameters such as MoE experts",
    "layer_replication": "adapters with layer replication",
    "use_qalora": "QA-LoRA adapters",
    "alora_invocation_tokens": "activated LoRA (aLoRA) adapters",
    "arrow_config": "Arrow multi-adapter routing",
    "lora_bias": "adapters with a LoRA bias",
    "fan_in_fan_out": "fan-in/fan-out (Conv1D) adapters",
    "loftq_config": "LoftQ adapters, which need their own quantized base,",
}
# Unconverted PiSSA, OLoRA and CorDA adapters are trained on a residual base.
_RESIDUAL_INITS = ("pissa", "olora", "corda")
# Router and expert projections: decode paths read their weights directly.
_MOE_PROJECTIONS = ("gate", "router", "shared_expert_gate")
_MAX_HEADER = 100 << 20
_NO_HEAD_ADAPTER = "this model does not take LM head adapters"


class AdapterError(ValueError):
    """The adapter cannot be applied; the message says why."""


@dataclass(frozen=True)
class AdapterInfo:
    """What the admin UI shows about an adapter folder."""

    path: str
    format: str  # "peft" or "mlx"
    base_model: str | None
    rank: int
    targets: tuple[str, ...]  # Projection names, e.g. ("down_proj", "q_proj")
    num_layers: int  # Highest decoder layer it touches + 1
    dims: tuple[int, ...]  # Input and output widths of the targeted projections
    size: int  # Weight file bytes on disk
    resident_bytes: int  # Bytes once loaded in a 16-bit activation dtype
    problem: str | None  # Why oMLX cannot apply it; None when it can

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "format": self.format,
            "base_model": self.base_model,
            "rank": self.rank,
            "targets": list(self.targets),
            "num_layers": self.num_layers,
            "size": self.size,
            "problem": self.problem,
        }


@dataclass(frozen=True)
class _Spec:
    format: str
    weights: Path
    config: dict


class InklingLoRASegment(nn.Module):
    """A PEFT delta over one primary Inkling attention output segment."""

    def __init__(self, a: mx.array, b: mx.array):
        super().__init__()
        self.lora_a = a
        self.lora_b = b
        self.freeze()

    def __call__(self, x: mx.array, base: mx.array) -> mx.array:
        out = mx.addmm(base, x @ self.lora_a.T, self.lora_b)
        return out if out.dtype == base.dtype else out.astype(base.dtype)


class _AdapterChoice(nn.Module):
    """Holds several adapters' (lora_a, lora_b) and exposes the selected pair.

    ``adapters`` maps each adapter path to its pair, or to None when that adapter
    leaves this projection alone. Only the selected pair is module state, so a
    graph compiled with this module as an input follows a switch. mx.compile
    matches a trace by the flat list of input shapes: the empty ``idle`` array
    keeps two adapters that change different projections from sharing one.
    """

    def __init__(self, adapters: dict[str, tuple[mx.array, mx.array] | None]):
        super().__init__()
        object.__setattr__(self, "adapters", adapters)
        self.select(None)

    def select(self, adapter: str | None) -> None:
        for name in ("lora_a", "lora_b", "idle"):
            self.pop(name, None)
        pair = self.adapters.get(adapter)
        if pair is None:
            self.idle = mx.zeros((0,))
        else:
            self.lora_a, self.lora_b = pair


class MultiInklingLoRASegment(_AdapterChoice):
    def __init__(self, adapters: dict[str, tuple[mx.array, mx.array] | None]):
        super().__init__(adapters)
        self.freeze()

    def __call__(self, x: mx.array, base: mx.array) -> mx.array:
        if "lora_a" not in self:
            return base
        out = mx.addmm(base, x @ self.lora_a.T, self.lora_b)
        return out if out.dtype == base.dtype else out.astype(base.dtype)


class LoRALinear(nn.Module):
    """base(x) + x @ lora_a.T @ lora_b, with the LoRA scale folded into lora_b.

    lora_a is [rank, in] and lora_b is [rank, out], both row-contiguous: the
    layouts the small decode and verify matmuls read fastest.
    """

    def __init__(self, base: nn.Module, lora_a: mx.array, lora_b: mx.array):
        super().__init__()
        self.base = base
        self.lora_a = lora_a
        self.lora_b = lora_b
        self.freeze()

    def __call__(self, x: mx.array) -> mx.array:
        return self.add_delta(x, self.base(x))

    def add_delta(self, x: mx.array, y: mx.array) -> mx.array:
        # One kernel for the up-projection and the add: decode is launch-bound.
        out = mx.addmm(y, x @ self.lora_a.T, self.lora_b)
        return out if out.dtype == y.dtype else out.astype(y.dtype)


class MultiLoRALinear(_AdapterChoice):
    """``LoRALinear`` for the adapter ``set_adapter`` selects out of several."""

    def __init__(
        self, base: nn.Module, adapters: dict[str, tuple[mx.array, mx.array] | None]
    ):
        super().__init__(adapters)
        self.base = base
        self.freeze()

    def __call__(self, x: mx.array) -> mx.array:
        return self.add_delta(x, self.base(x))

    def add_delta(self, x: mx.array, y: mx.array) -> mx.array:
        if "lora_a" not in self:
            return y
        out = mx.addmm(y, x @ self.lora_a.T, self.lora_b)
        return out if out.dtype == y.dtype else out.astype(y.dtype)


class SwappedLoRA:
    """Swaps a projection for a ``LoRALinear`` only while an adapter changes it.

    For owners with ``set_projection``: their fused kernels need the plain
    projection, so an idle wrapper would slow every request of the base model.
    """

    def __init__(
        self,
        owner: nn.Module,
        name: str,
        base: nn.Module,
        adapters: dict[str, tuple[mx.array, mx.array] | None],
    ):
        self.owner = owner
        self.name = name
        self.base = base
        self.adapters = adapters
        self.modules = {
            path: LoRALinear(base, *pair) for path, pair in adapters.items() if pair
        }

    def select(self, adapter: str | None) -> None:
        module = self.modules.get(adapter, self.base)
        if self.owner[self.name] is not module:
            self.owner.set_projection(self.name, module)


_LINEAR_WRAPPERS = (LoRALinear, MultiLoRALinear)


def lora_base(module: nn.Module) -> nn.Module:
    """The projection a LoRA wrapper wraps, else ``module`` itself."""
    return module.base if isinstance(module, _LINEAR_WRAPPERS) else module


def lora_add(module: nn.Module, x: mx.array, y: mx.array) -> mx.array:
    """``y = lora_base(module)(x)`` plus ``module``'s adapter term, if it has one."""
    return module.add_delta(x, y) if isinstance(module, _LINEAR_WRAPPERS) else y


def is_adapter_dir(path: Path) -> bool:
    return (path / CONFIG_FILE).is_file()


def _read_spec(path: Path) -> _Spec:
    try:
        config = json.loads((path / CONFIG_FILE).read_text())
    except (OSError, ValueError) as e:
        raise AdapterError(f"Cannot read {CONFIG_FILE}: {e}") from e
    if not isinstance(config, dict):
        raise AdapterError(f"{CONFIG_FILE} is not a JSON object")

    if "peft_type" in config:
        peft_type = str(config.get("peft_type") or "")
        if peft_type.upper() != "LORA":
            raise AdapterError(f"PEFT type {peft_type} is not supported, only LoRA")
        for key, label in _PEFT_UNSUPPORTED.items():
            if config.get(key):
                raise AdapterError(f"{label} are not supported")
        init = config.get("init_lora_weights")
        if isinstance(init, str) and init.lower().startswith(_RESIDUAL_INITS):
            raise AdapterError(
                f"{init} adapters need the residual base they were trained on; "
                "convert the adapter to plain LoRA first"
            )
        if config.get("bias") not in (None, "none"):
            raise AdapterError("adapters that train biases are not supported")
        if not isinstance(config.get("lora_alpha"), (int, float)):
            raise AdapterError("lora_alpha is missing from the adapter config")
        weights = path / PEFT_WEIGHTS
        fmt = "peft"
    else:
        fine_tune_type = config.get("fine_tune_type", "lora")
        if fine_tune_type == "dora":
            raise AdapterError("DoRA adapters are not supported")
        if fine_tune_type != "lora":
            raise AdapterError(f"fine_tune_type {fine_tune_type} is not a LoRA adapter")
        params = config.get("lora_parameters")
        if not isinstance(params, dict) or not isinstance(
            params.get("scale"), (int, float)
        ):
            raise AdapterError(
                "lora_parameters.scale is missing from the adapter config"
            )
        weights = path / MLX_WEIGHTS
        fmt = "mlx"
    if not weights.is_file():
        raise AdapterError(f"{weights.name} is missing")
    return _Spec(format=fmt, weights=weights, config=config)


def _header(path: Path) -> bytes:
    try:
        with open(path, "rb") as f:
            (length,) = struct.unpack("<Q", f.read(8))
            if length > _MAX_HEADER:
                raise ValueError(f"header length {length}")
            return f.read(length)
    except (OSError, ValueError, struct.error) as e:
        raise AdapterError(f"Cannot read {path.name}: {e}") from e


def _header_shapes(path: Path) -> dict[str, list[int]]:
    try:
        header = json.loads(_header(path))
        header.pop("__metadata__", None)
        return {key: list(value["shape"]) for key, value in header.items()}
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        raise AdapterError(f"{path.name} has a malformed safetensors header") from e


def _split_key(spec: _Spec, key: str) -> tuple[str, str] | None:
    """Return (module path, "a" | "b"), or None for a tensor that is not A or B."""
    match = (_PEFT_KEY if spec.format == "peft" else _MLX_KEY).match(key)
    if match is None:
        return None
    return match.group(1), match.group(2).lower()


def _a_in_rank(spec: _Spec, shape) -> tuple[int, int]:
    # PEFT stores A as [rank, in]; mlx stores lora_a as [in, rank].
    return (shape[1], shape[0]) if spec.format == "peft" else (shape[0], shape[1])


def _b_out_rank(spec: _Spec, shape) -> tuple[int, int]:
    # PEFT stores B as [out, rank]; mlx stores lora_b as [rank, out].
    return (shape[0], shape[1]) if spec.format == "peft" else (shape[1], shape[0])


def _location(module_path: str) -> tuple[int | None, str] | None:
    if _LM_HEAD.match(module_path):
        return None, "lm_head"
    match = _LAYER.search(module_path)
    if match is None or _NON_DECODER.search(module_path[: match.start()]):
        return None
    return int(match.group(1)), match.group(2)


def _pairs(spec: _Spec, shapes: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Group A and B by module path as {path: {"a": (key, shape), "b": ...}}.

    Raises for anything that cannot be applied.
    """
    pairs: dict[str, dict[str, Any]] = {}
    foreign = []
    for key, shape in shapes.items():
        split = _split_key(spec, key)
        if split is None or len(shape) != 2:
            foreign.append(key)
            continue
        pairs.setdefault(split[0], {})[split[1]] = (key, shape)
    if foreign:
        raise AdapterError(
            "the adapter holds tensors oMLX does not apply: " + ", ".join(foreign[:3])
        )
    if not pairs:
        raise AdapterError("the adapter holds no LoRA tensors")
    outside = []
    for module_path, pair in pairs.items():
        if set(pair) != {"a", "b"}:
            raise AdapterError(f"{module_path} is missing its LoRA A or B tensor")
        if _a_in_rank(spec, pair["a"][1])[1] != _b_out_rank(spec, pair["b"][1])[1]:
            raise AdapterError(f"{module_path} has LoRA A and B of different ranks")
        if _location(module_path) is None:
            outside.append(module_path)
    if outside:
        raise AdapterError(
            "only the LM head and projections inside the decoder layers can be "
            f"adapted; the adapter also targets {outside[0]}"
        )
    return pairs


def read_adapter_info(path: str | Path) -> AdapterInfo | None:
    """Describe an adapter folder; None when it is not one."""
    path = Path(path)
    if not is_adapter_dir(path):
        return None
    fmt, base_model, problem = "peft", None, None
    rank = num_layers = size = resident = 0
    targets: set[str] = set()
    dims: set[int] = set()
    try:
        raw = json.loads((path / CONFIG_FILE).read_text())
        if isinstance(raw, dict):
            fmt = "peft" if "peft_type" in raw else "mlx"
            base_model = raw.get("base_model_name_or_path") or raw.get("model")
        spec = _read_spec(path)
        size = spec.weights.stat().st_size
        pairs = _pairs(spec, _header_shapes(spec.weights))
        for module_path, pair in pairs.items():
            in_dims, r = _a_in_rank(spec, pair["a"][1])
            out_dims, _ = _b_out_rank(spec, pair["b"][1])
            layer, name = _location(module_path)
            rank = max(rank, r)
            if layer is not None:
                num_layers = max(num_layers, layer + 1)
            targets.add(name.removesuffix(".linear").rsplit(".", 1)[-1])
            dims.update((in_dims, out_dims))
            resident += 2 * r * (in_dims + out_dims)
    except (AdapterError, OSError, ValueError) as e:
        problem = str(e)
    return AdapterInfo(
        path=str(path),
        format=fmt,
        base_model=base_model if isinstance(base_model, str) else None,
        rank=rank,
        targets=tuple(sorted(targets)),
        num_layers=num_layers,
        dims=tuple(sorted(dims)),
        size=size,
        resident_bytes=resident,
        problem=problem,
    )


@functools.lru_cache(maxsize=64)
def _cached_info(path: str, stamps: tuple) -> AdapterInfo | None:
    return read_adapter_info(path)


def adapter_info(path: str | Path) -> AdapterInfo | None:
    """read_adapter_info, cached until the adapter config or weights change."""
    path = Path(path).expanduser()
    stamps = []
    for name in (CONFIG_FILE, PEFT_WEIGHTS, MLX_WEIGHTS):
        try:
            stat = (path / name).stat()
        except OSError:
            if name == CONFIG_FILE:
                return None
            continue
        stamps.append((name, stat.st_mtime_ns, stat.st_size))
    return _cached_info(str(path), tuple(stamps))


def _text_config(config: dict) -> dict:
    text = config.get("text_config")
    return text if isinstance(text, dict) else config


def compatibility_problem(info: AdapterInfo, model_config: dict) -> str | None:
    """Cheap check against a model config before loading; load checks every shape."""
    if info.problem:
        return info.problem
    text = _text_config(model_config)
    layers = text.get("num_hidden_layers") or text.get("n_layer")
    hidden = text.get("hidden_size")
    if not isinstance(layers, int) or not isinstance(hidden, int):
        return "the model config does not describe decoder layers"
    if sublayers := text.get("hybrid_layer_pattern"):
        layers = len(sublayers)
    if info.num_layers > layers:
        return (
            f"the adapter targets {info.num_layers} decoder layers; "
            f"the model has {layers}"
        )
    if hidden not in info.dims:
        return f"no adapted projection reads or writes the model width {hidden}"
    if "lm_head" in info.targets:
        if not is_qwen4_exp_model_type(model_config.get("model_type")):
            return _NO_HEAD_ADAPTER
        if text.get("tie_word_embeddings"):
            return "the model reuses its embeddings as the LM head"
    return None


def _scale_for(spec: _Spec, module_path: str, rank: int) -> float:
    if spec.format == "mlx":
        return float(spec.config["lora_parameters"]["scale"])
    alpha = float(spec.config["lora_alpha"])
    # PEFT matches pattern keys against the module name, or a dotted suffix of it.
    for pattern, value in (spec.config.get("alpha_pattern") or {}).items():
        if re.match(rf"(.*\.)?({pattern})$", module_path):
            alpha = float(value)
            break
    denominator = math.sqrt(rank) if spec.config.get("use_rslora") else rank
    return alpha / denominator


def _language_model(model: nn.Module) -> nn.Module:
    language_model = getattr(model, "language_model", None)
    return model if language_model is None else language_model


def _decoder_layers(model: nn.Module) -> list[nn.Module]:
    layers = getattr(_language_model(model), "layers", None)
    if not isinstance(layers, (list, tuple)) or not layers:
        raise AdapterError("this model does not expose its decoder layers")
    return list(layers)


def _linear_dims(module: nn.Module) -> tuple[int, int] | None:
    if isinstance(module, nn.QuantizedLinear):
        return module.weight.shape[1] * 32 // module.bits, module.weight.shape[0]
    if isinstance(module, nn.Linear):
        return module.weight.shape[1], module.weight.shape[0]
    in_dims = getattr(module, "input_dims", None)
    out_dims = getattr(module, "output_dims", None)
    if isinstance(in_dims, int) and isinstance(out_dims, int):
        return in_dims, out_dims
    return None


def _activation_dtype(module: nn.Module) -> mx.Dtype:
    floats = (mx.bfloat16, mx.float16, mx.float32)
    # Quantized scales, oQh row scales, then dense weights follow the activations.
    for name in ("scales", "rscale", "weight"):
        value = module.get(name)
        if isinstance(value, mx.array) and value.dtype in floats:
            return value.dtype
    for _, value in tree_flatten(module.parameters()):
        if value.dtype in floats:
            return value.dtype
    return mx.bfloat16


def _probe_out_dims(module: nn.Module, in_dims: int, dtype: mx.Dtype) -> int:
    """Output width of a projection type without dimension attributes."""
    try:
        out = module(mx.zeros((1, in_dims), dtype=dtype))
        mx.eval(out)
    except Exception as e:
        raise AdapterError(f"the projection does not take {in_dims} inputs: {e}") from e
    return out.shape[-1]


def _target(layer: nn.Module, name: str) -> nn.Module:
    module = dict(layer.named_modules()).get(name)
    if module is None:
        raise AdapterError(f"the model has no projection {name}")
    if isinstance(module, LoRALinear):
        raise AdapterError(f"{name} already has an adapter")
    if "Switch" in type(module).__name__ or name.rsplit(".", 1)[-1] in _MOE_PROJECTIONS:
        raise AdapterError(f"{name} is a MoE router or expert, which is not supported")
    if module.children() and not hasattr(module, "input_dims"):
        raise AdapterError(f"{name} is not a linear projection")
    return module


def fingerprint(path: str | Path) -> str:
    """Hash of the adapter config, the weights header, size and modification time.

    It keys the SSD cache, so a replaced weights file gets a new one without
    reading every tensor a second time.
    """
    spec = _read_spec(Path(path).expanduser())
    stat = spec.weights.stat()
    digest = hashlib.blake2b(digest_size=8)
    digest.update(json.dumps(spec.config, sort_keys=True).encode())
    digest.update(_header(spec.weights))
    digest.update(f"{stat.st_size}:{stat.st_mtime_ns}".encode())
    return digest.hexdigest()


def _updates(
    spec: _Spec, weights: dict[str, mx.array], pairs: dict[str, dict[str, Any]]
) -> dict[str, tuple[mx.array, mx.array]]:
    updates = {}
    for module_path, pair in pairs.items():
        a, b = weights[pair["a"][0]], weights[pair["b"][0]]
        if spec.format == "peft":
            b = b.T
        else:
            a = a.T
        updates[module_path] = a, b * _scale_for(spec, module_path, a.shape[0])
    return updates


def _mistral_part_widths(attn: nn.Module) -> dict[str, int]:
    if isinstance(attn, MistralGDPAttention):
        return {
            "wq": attn.q_dim,
            "wk": attn.k_dim,
            "wv": attn.v_dim,
            "wo_gate": attn.output_dim,
            "w_decay": attn.num_v_heads,
            "w_beta": attn.num_v_heads * attn.num_householder,
        }
    return {"wq": attn.q_size, "wk": attn.k_size, "wv": attn.v_size}


def _from_mistral_release(
    updates: dict[str, tuple[mx.array, mx.array]], language_model: nn.Module
) -> dict[str, tuple[mx.array, mx.array]]:
    blocks = blocks_of_sublayers(language_model.config.hybrid_layer_pattern)
    runtime = {}
    fused: dict[int, dict[str, tuple[mx.array, mx.array]]] = {}
    for module_path, update in updates.items():
        index, name = _location(module_path)
        if index is None or name.startswith(("self_attn.", "mlp.")):
            runtime[module_path] = update
            continue
        if index >= len(blocks):
            raise AdapterError(
                f"the adapter targets sublayer {index}; the model has {len(blocks)}"
            )
        block = blocks[index]
        if part := FUSED_PART.fullmatch(f"{name}.weight"):
            fused.setdefault(block, {})[part[1]] = update
            continue
        try:
            name = rename(f"{name}.weight").removesuffix(".weight")
        except ValueError as e:
            raise AdapterError(str(e)) from e
        runtime[f"layers.{block}.{name}"] = update

    for block, parts in fused.items():
        attn = language_model.layers[block].self_attn
        widths = _mistral_part_widths(attn)
        for name, (a, b) in parts.items():
            dims = attn.hidden_size, widths.get(name)
            if dims != (a.shape[1], b.shape[1]):
                raise AdapterError(
                    f"attention.{name} of block {block} is {dims[0]} -> {dims[1]}; "
                    f"the adapter expects {a.shape[1]} -> {b.shape[1]}"
                )
        gdp = isinstance(attn, MistralGDPAttention)
        for projection, names in GDP_FUSIONS if gdp else MQA_FUSIONS:
            present = [name for name in names if name in parts]
            if not present:
                continue
            a = mx.concatenate([parts[name][0] for name in present])
            b = mx.zeros((a.shape[0], sum(widths[name] for name in names)), a.dtype)
            row = column = 0
            for name in names:
                if name in parts:
                    part = parts[name][1]
                    rows = slice(row, row + part.shape[0])
                    b[rows, column : column + widths[name]] = part
                    row = rows.stop
                column += widths[name]
            runtime[f"layers.{block}.self_attn.{projection}"] = a, b
    return runtime


def _plan_adapter(model: nn.Module, path: Path) -> tuple[list, list]:
    if not path.is_dir():
        raise AdapterError(f"LoRA adapter folder not found: {path}")
    spec = _read_spec(path)
    # mlx: load raises RuntimeError for a truncated or corrupt safetensors file.
    try:
        weights = mx.load(str(spec.weights))
    except RuntimeError as e:
        raise AdapterError(f"Cannot read {spec.weights.name}: {e}") from e
    pairs = _pairs(spec, {key: list(value.shape) for key, value in weights.items()})
    layers = _decoder_layers(model)
    updates = _updates(spec, weights, pairs)
    language_model = _language_model(model)
    if getattr(language_model, "model_type", None) == "mistral_large5":
        updates = _from_mistral_release(updates, language_model)

    plan = []
    sidecars = []
    for module_path, (a, b) in updates.items():
        index, name = _location(module_path)
        if index is not None and index >= len(layers):
            raise AdapterError(
                f"the adapter targets layer {index}; the model has {len(layers)}"
            )
        parent = language_model if index is None else layers[index]
        if index is None and not is_qwen4_exp_model_type(
            getattr(parent, "model_type", None)
        ):
            raise AdapterError(_NO_HEAD_ADAPTER)
        inkling = None
        segment = None
        if name.startswith("self_attn.") and name.endswith(".linear"):
            attn = getattr(parent, "attn", None)
            segment = name[len("self_attn.") : -len(".linear")]
            if (
                isinstance(attn, Inkling2Attention)
                and spec.format == "peft"
                and segment in ("q_proj", "k_proj", "v_proj", "o_proj")
            ):
                inkling = attn
        sidecar = inkling is not None and segment != "o_proj"
        target = "attn.o_proj" if inkling is not None else name
        if sidecar:
            if getattr(inkling, "lora_" + segment, None) is not None:
                raise AdapterError(f"{name} already has an adapter")
            base = inkling.in_proj if inkling.sliding else getattr(inkling, segment)
        else:
            base = _target(parent, target)
        dtype = _activation_dtype(base)
        dims = _linear_dims(base) or (
            a.shape[1],
            _probe_out_dims(base, a.shape[1], dtype),
        )
        if sidecar:
            if segment == "q_proj":
                dims = (dims[0], inkling.n_heads * inkling.head_dim)
            else:
                dims = (dims[0], inkling.dkv)
        if dims != (a.shape[1], b.shape[1]):
            raise AdapterError(
                f"{module_path} is {dims[0]} -> {dims[1]}; the adapter "
                f"expects {a.shape[1]} -> {b.shape[1]}"
            )
        a = mx.contiguous(a.astype(dtype))
        b = mx.contiguous(b.astype(dtype))
        if sidecar:
            sidecars.append((parent, inkling, segment, a, b))
        else:
            plan.append((parent, target, base, a, b))

    for layer, attn, *_ in sidecars:
        if attn.sliding and (
            type(attn.in_proj) not in (nn.Linear, nn.QuantizedLinear)
            or any(
                planned_layer is layer and planned_name == "attn.in_proj"
                for planned_layer, planned_name, *_ in plan
            )
        ):
            raise AdapterError(
                "cannot combine an Inkling attention sidecar with a wrapped in_proj"
            )
    return plan, sidecars


def apply_adapter(model: nn.Module, path: str | Path) -> int:
    """Wrap the projections the adapter targets; return how many were wrapped.

    Every target is checked before any module is replaced, so a refused
    adapter leaves the model unchanged.
    """
    path = Path(path).expanduser()
    plan, sidecars = _plan_adapter(model, path)
    signature = fingerprint(path)
    for _, attn, segment, a, b in sidecars:
        setattr(attn, "lora_" + segment, InklingLoRASegment(a, b))
        object.__setattr__(attn, "_omlx_lora_signature", signature)
    for layer, name, base, a, b in plan:
        wrapped = LoRALinear(base, a, b)
        # Plain attribute: read by the SSD cache numerics revision.
        if name != "lm_head":
            object.__setattr__(wrapped, "_omlx_lora_signature", signature)
        layer.update_modules(tree_unflatten([(name, wrapped)]))
    # oQh fused MLPs call matmul_rotated on their projections, which a wrapper lacks.
    oqh_runtime.release_wrapped(model)
    mx.eval([(entry[3], entry[4]) for entry in plan + sidecars])
    return len(plan) + len(sidecars)


def _capture_in_compiled_layer(layer: nn.Module, wrapper: nn.Module) -> None:
    captured = getattr(layer, "_omlx_lora_modules", None)
    if captured is not None:
        captured.append(wrapper)
    # Kimi K3 in mlx-vlm and mlx-lm compiles _decode_core without inputs.
    attn = getattr(layer, "self_attn", None)
    if hasattr(attn, "_decode_core"):
        attn._step = mx.compile(attn._decode_core, inputs=attn.state)


def apply_adapter_set(
    model: nn.Module, paths: list[str | None]
) -> tuple[list[_AdapterChoice | SwappedLoRA], dict[str, str]]:
    """Wrap each targeted projection once for every adapter in ``paths``.

    None in ``paths`` is the base model alone. An adapter that cannot be applied
    is left out. Returns the switchable wrappers and, by path, why each
    left-out adapter was refused.
    """
    errors: dict[str, str] = {}
    signatures: list[tuple[str, str]] = []
    linears: dict[tuple[int, str], tuple[nn.Module, str, nn.Module, dict]] = {}
    segments: dict[tuple[int, str], tuple[nn.Module, nn.Module, str, dict]] = {}
    for path in filter(None, paths):
        try:
            plan, sidecars = _plan_adapter(model, Path(path).expanduser())
            signatures.append((path, fingerprint(path)))
        except AdapterError as e:
            errors[path] = str(e)
            continue
        for layer, name, base, a, b in plan:
            entry = linears.setdefault((id(layer), name), (layer, name, base, {}))
            entry[3][path] = (a, b)
        for layer, attn, segment, a, b in sidecars:
            entry = segments.setdefault((id(attn), segment), (layer, attn, segment, {}))
            entry[3][path] = (a, b)

    loaded = [path for path, _ in signatures]
    signature = hashlib.blake2b(json.dumps(signatures).encode(), digest_size=8)
    wrappers: list[_AdapterChoice | SwappedLoRA] = []
    for layer, name, base, pairs in linears.values():
        adapters = {path: pairs.get(path) for path in loaded}
        owner_name, _, leaf = name.rpartition(".")
        owner = dict(layer.named_modules())[owner_name]
        if hasattr(owner, "set_projection"):
            object.__setattr__(owner, "_omlx_lora_signature", signature.hexdigest())
            wrappers.append(SwappedLoRA(owner, leaf, base, adapters))
            continue
        wrapper = MultiLoRALinear(base, adapters)
        if name != "lm_head":
            object.__setattr__(wrapper, "_omlx_lora_signature", signature.hexdigest())
        layer.update_modules(tree_unflatten([(name, wrapper)]))
        _capture_in_compiled_layer(layer, wrapper)
        wrappers.append(wrapper)
    for layer, attn, segment, pairs in segments.values():
        wrapper = MultiInklingLoRASegment({path: pairs.get(path) for path in loaded})
        object.__setattr__(wrapper, "_omlx_lora_signature", signature.hexdigest())
        setattr(attn, "lora_" + segment, wrapper)
        _capture_in_compiled_layer(layer, wrapper)
        wrappers.append(wrapper)
    oqh_runtime.release_wrapped(model)
    mx.eval([p for w in wrappers for p in w.adapters.values() if p is not None])
    return wrappers, errors


def set_adapter(
    wrappers: list[_AdapterChoice | SwappedLoRA], adapter: str | None
) -> None:
    """Point the wrappers from ``apply_adapter_set`` at ``adapter``; None: no adapter."""
    if adapter is not None and (not wrappers or adapter not in wrappers[0].adapters):
        raise AdapterError(f"LoRA adapter {adapter} is not loaded in this model")
    for wrapper in wrappers:
        wrapper.select(adapter)
