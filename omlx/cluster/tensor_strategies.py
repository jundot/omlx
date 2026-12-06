# SPDX-License-Identifier: Apache-2.0
"""Capability-gated, layer-at-a-time tensor-parallel sharding.

MLX model sharding is architecture-specific. This module keeps an explicit
registry for oMLX adapters and uses a carefully bounded native fallback for
models whose installed MLX-LM class already implements ``shard()``.
"""

from __future__ import annotations

import ast
import inspect
import textwrap
from collections.abc import Callable
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

ProgressCallback = Callable[[dict[str, Any]], None]


@dataclass(frozen=True)
class TensorStrategy:
    name: str
    model_types: tuple[str, ...]
    source: str


_ADAPTERS: dict[str, Callable[..., None]] = {}


def _register(
    strategy: TensorStrategy,
) -> Callable[[Callable[..., None]], Callable[..., None]]:
    def decorator(function: Callable[..., None]) -> Callable[..., None]:
        for model_type in strategy.model_types:
            if model_type in _ADAPTERS:
                raise RuntimeError(f"duplicate tensor strategy for {model_type}")
            _ADAPTERS[model_type] = function
        function._omlx_tensor_strategy = strategy  # type: ignore[attr-defined]
        return function

    return decorator


QWEN3_NEXT = TensorStrategy(
    name="qwen3_next",
    model_types=("qwen3_next", "qwen3_next_moe"),
    source="oMLX adapter derived from Exo's section-aware Qwen strategy",
)
NEMOTRON_H = TensorStrategy(
    name="nemotron_h",
    model_types=("nemotron_h",),
    source="oMLX adapter derived from Exo's attention/Mamba/MoE strategy",
)
GLM5_NEXT = TensorStrategy(
    name="glm5_next",
    model_types=("glm5_next",),
    source="oMLX adapter for the vendored GLM-5.3 KDA, sparse MLA and MoE layers",
)
QWEN3_5 = TensorStrategy(
    name="qwen3_5",
    model_types=("qwen3_5", "qwen3_5_moe"),
    source="MLX-LM's Qwen3.5 shard() per layer, with the lm_head kept whole",
)
MINISTRAL3 = TensorStrategy(
    name="ministral3",
    model_types=("ministral3",),
    source="MLX-LM's Ministral 3 shard() per layer, with the lm_head split once",
)
MUSE_SPARK = TensorStrategy(
    name="muse_spark",
    model_types=("muse_spark",),
    source="oMLX adapter for MLX-LM's Muse Spark attention and experts",
)
KIMI_K31 = TensorStrategy(
    name="kimi_k31",
    model_types=("kimi_k31",),
    source="MLX-LM's Kimi K3 shard() per layer",
)


def registered_model_types() -> frozenset[str]:
    return frozenset(_ADAPTERS)


def supports_model_type(model_type: str, *, native_shard: bool = False) -> bool:
    return bool(native_shard or model_type in _ADAPTERS)


def _model_type(model: Any) -> str:
    for candidate in (
        getattr(model, "model_type", None),
        getattr(getattr(model, "args", None), "model_type", None),
        getattr(getattr(model, "config", None), "model_type", None),
    ):
        if isinstance(candidate, str) and candidate:
            return candidate
    return type(model).__name__.lower()


def _emit(
    callback: ProgressCallback | None,
    *,
    strategy: str,
    layer: int,
    loaded: int,
    total: int,
) -> None:
    if callback is not None:
        callback(
            {
                "phase": "tensor_sharding",
                "strategy": strategy,
                "layer": layer,
                "layers_loaded": loaded,
                "layers_total": total,
            }
        )


def _common_layer_owner(model: Any) -> tuple[Any, list[Any]]:
    """Find the concrete module that owns the mutable transformer layer list."""

    queue = [model]
    seen: set[int] = set()
    while queue:
        candidate = queue.pop(0)
        if id(candidate) in seen:
            continue
        seen.add(id(candidate))
        descriptor = inspect.getattr_static(type(candidate), "layers", None)
        read_only_property = (
            isinstance(descriptor, property) and descriptor.fset is None
        )
        layers = getattr(candidate, "layers", None)
        if isinstance(layers, list) and not read_only_property:
            return candidate, layers
        for name in ("model", "backbone", "language_model", "transformer"):
            child = getattr(candidate, name, None)
            if child is not None and not isinstance(child, (str, bytes)):
                queue.append(child)
    raise RuntimeError(
        f"tensor strategy cannot locate the layer container on {type(model).__name__}"
    )


def _native_layerwise_shard(
    model: Any,
    group: Any,
    mx: Any,
    progress: ProgressCallback | None,
) -> None:
    """Run a native ``shard()`` one materialized layer at a time.

    Native MLX-LM implementations in the pinned release iterate only their
    layer list. Temporarily presenting one layer preserves their
    architecture-specific logic while ensuring the unsharded layer is
    materialized before FAST_SYNCH sees any sharding graph.
    """

    supported, reason = native_shard_is_layer_local(getattr(model, "shard", None))
    if not supported:
        raise RuntimeError(
            "native tensor strategy cannot safely shard one layer at a time: "
            + reason
        )
    owner, layers = _common_layer_owner(model)
    original = list(layers)
    if not original or any(layer is None for layer in original):
        raise RuntimeError("native tensor sharding requires a complete model")
    total = len(original)
    try:
        for index, layer in enumerate(original):
            mx.eval(layer.parameters())
            owner.layers = [layer]
            model.shard(group)
            mx.eval(layer.parameters())
            mx.clear_cache()
            _emit(
                progress,
                strategy="native",
                layer=index,
                loaded=index + 1,
                total=total,
            )
    finally:
        owner.layers = original


def native_shard_is_layer_local(shard: Any) -> tuple[bool, str]:
    """Prove repeated native ``shard()`` calls cannot re-shard fixed weights.

    Progressive loading temporarily exposes one transformer layer and invokes
    the installed architecture's native method once per layer. That is safe
    only when the method's mutating work lives in one top-level layer loop.
    Architectures with embedding/head sharding outside that loop must get an
    explicit adapter instead of being guessed at runtime.
    """

    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(shard)))
    except (OSError, TypeError, IndentationError, SyntaxError):
        return False, "native shard source is unavailable for validation"
    function = next(
        (
            node
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        ),
        None,
    )
    if function is None:
        return False, "native shard method could not be inspected"

    layer_loops = 0
    for statement in function.body:
        if isinstance(statement, ast.For):
            iterator = statement.iter
            if not isinstance(iterator, ast.Attribute) or iterator.attr != "layers":
                return False, "native shard iterates a non-layer top-level collection"
            layer_loops += 1
            continue
        if isinstance(
            statement,
            (
                ast.Assert,
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.Import,
                ast.ImportFrom,
            ),
        ):
            continue
        if isinstance(statement, ast.Expr):
            if isinstance(statement.value, ast.Constant) and isinstance(
                statement.value.value, str
            ):
                continue
            return False, "native shard performs work outside its layer loop"
        if isinstance(statement, (ast.Assign, ast.AnnAssign)):
            targets = (
                statement.targets
                if isinstance(statement, ast.Assign)
                else [statement.target]
            )
            if all(isinstance(target, ast.Name) for target in targets):
                continue
            return False, "native shard mutates model state outside its layer loop"
        if isinstance(statement, ast.Return) and statement.value is None:
            continue
        return False, "native shard has unsupported control flow outside its layer loop"
    if layer_loops != 1:
        return False, f"native shard has {layer_loops} top-level layer loops"
    return True, "native shard is confined to one layer loop"


def _require_divisible(value: int, divisor: int, label: str) -> None:
    if value <= 0 or value % divisor:
        raise ValueError(f"{label} ({value}) is not divisible by {divisor} ranks")


def _wrap_sharded_moe(inner: Any, group: Any, mx: Any) -> Any:
    """Add the collective that in-place expert weight slicing does not provide."""

    import mlx.nn as nn
    from mlx.nn.layers.distributed import sum_gradients

    class ShardedMoE(nn.Module):
        def __init__(self, module: Any):
            super().__init__()
            self.inner = module

        def __call__(self, value: Any, *args: Any, **kwargs: Any) -> Any:
            value = sum_gradients(group)(value)
            output = self.inner(value, *args, **kwargs)
            return mx.distributed.all_sum(output, group=group)

    return ShardedMoE(inner)


def _uneven_group_ranges(total_groups: int, size: int) -> list[tuple[int, int]]:
    """Contiguous per-rank ``[lo, hi)`` group ranges covering ``total_groups``.

    When ``total_groups`` is not divisible by ``size`` the first
    ``total_groups % size`` ranks receive one extra group. Low ranks get the
    slightly larger shard on purpose: rank 0 is the coordinator, usually the
    higher-memory node, so it absorbs the few-percent skew.
    """

    base, rem = divmod(total_groups, size)
    ranges: list[tuple[int, int]] = []
    lo = 0
    for r in range(size):
        hi = lo + base + (1 if r < rem else 0)
        ranges.append((lo, hi))
        lo = hi
    return ranges


def _shard_switch_mlp_uneven(
    switch_mlp: Any, group: Any, mx: Any, rank: int, size: int
) -> None:
    """Group-aligned (possibly uneven) tensor-parallel split of a quantized MoE.

    ``fc1`` is column-parallel — each rank owns a contiguous block of
    intermediate neurons — and ``fc2`` is row-parallel over that same block.
    ``fc2``'s intermediate axis is the quantization-group axis, so the split
    must land on group boundaries. When the group count is not divisible by the
    world size (Nemotron-H's MoE has 29 groups; world size 2 wants 14.5) the
    even ``mx.split`` inside ``shard_inplace`` raises. We slice explicit,
    possibly unequal, group ranges instead. The recombining ``all_sum`` in
    :func:`_wrap_sharded_moe` is shape-agnostic, so unequal per-rank widths sum
    back to the full result exactly (verified to fp noise on mlx 0.31.x).
    """

    from mlx.nn.layers.distributed import shard_inplace

    fc1 = switch_mlp.fc1
    fc2 = switch_mlp.fc2

    # Non-quantized experts have no group constraint; the stock even split is
    # correct and simpler.
    if not hasattr(fc2, "scales"):
        shard_inplace(fc1, "all-to-sharded", group=group)
        shard_inplace(fc2, "sharded-to-all", group=group)
        return

    # One scales column per quant group along fc2's intermediate (contraction)
    # axis. This is the axis that must divide the world size and, at TP=2 for
    # Nemotron-H, does not (29 is prime).
    groups = int(fc2.scales.shape[-1])
    lo, hi = _uneven_group_ranges(groups, size)[rank]

    # fc1: column-parallel. Its output rows *are* the intermediate neurons, so
    # slicing the same group block keeps fc1's output aligned with fc2's input.
    # Output is axis 1 of the 3D (experts, out, in) expert tensors.
    neurons_per_group = int(fc1.weight.shape[1]) // groups
    nlo, nhi = lo * neurons_per_group, hi * neurons_per_group
    fc1.weight = mx.contiguous(fc1.weight[:, nlo:nhi, :])
    if hasattr(fc1, "scales"):
        fc1.scales = mx.contiguous(fc1.scales[:, nlo:nhi, :])
    if getattr(fc1, "biases", None) is not None:
        fc1.biases = mx.contiguous(fc1.biases[:, nlo:nhi, :])

    # fc2: row-parallel over the packed intermediate axis. Packed columns per
    # group = packed width / group count (8 for 4-bit: 32/4 values per uint32);
    # scales/biases carry exactly one column per group.
    packed_per_group = int(fc2.weight.shape[-1]) // groups
    plo, phi = lo * packed_per_group, hi * packed_per_group
    fc2.weight = mx.contiguous(fc2.weight[..., plo:phi])
    fc2.scales = mx.contiguous(fc2.scales[..., lo:hi])
    if getattr(fc2, "biases", None) is not None:
        fc2.biases = mx.contiguous(fc2.biases[..., lo:hi])


@_register(QWEN3_NEXT)
def _shard_qwen3_next(
    model: Any,
    group: Any,
    mx: Any,
    progress: ProgressCallback | None,
) -> None:
    from mlx.nn.layers.distributed import shard_inplace, shard_linear
    from mlx_lm.models.qwen3_next import Qwen3NextSparseMoeBlock

    layers = list(model.layers)
    size = int(group.size())
    rank = int(group.rank())
    total = len(layers)
    for index, layer in enumerate(layers):
        mx.eval(layer.parameters())
        if layer.is_linear:
            attention = layer.linear_attn
            _require_divisible(attention.num_k_heads, size, "linear key heads")
            _require_divisible(attention.num_v_heads, size, "linear value heads")
            attention.in_proj_qkvz = shard_linear(
                attention.in_proj_qkvz,
                "all-to-sharded",
                group=group,
            )
            attention.in_proj_ba = shard_linear(
                attention.in_proj_ba,
                "all-to-sharded",
                group=group,
            )
            attention.out_proj = shard_linear(
                attention.out_proj,
                "sharded-to-all",
                group=group,
            )

            key_dim = int(attention.key_dim)
            value_dim = int(attention.value_dim)
            key_shard = key_dim // size
            value_shard = value_dim // size
            indices = mx.concatenate(
                [
                    mx.arange(rank * key_shard, (rank + 1) * key_shard),
                    mx.arange(
                        key_dim + rank * key_shard,
                        key_dim + (rank + 1) * key_shard,
                    ),
                    mx.arange(
                        2 * key_dim + rank * value_shard,
                        2 * key_dim + (rank + 1) * value_shard,
                    ),
                ]
            )
            attention.conv1d.weight = mx.contiguous(attention.conv1d.weight[indices])
            if getattr(attention.conv1d, "bias", None) is not None:
                attention.conv1d.bias = mx.contiguous(attention.conv1d.bias[indices])
            attention.conv1d.groups = key_shard * 2 + value_shard
            heads = attention.num_v_heads // size
            attention.A_log = mx.contiguous(
                attention.A_log[rank * heads : (rank + 1) * heads]
            )
            attention.dt_bias = mx.contiguous(
                attention.dt_bias[rank * heads : (rank + 1) * heads]
            )
            attention.num_k_heads //= size
            attention.num_v_heads //= size
            attention.key_dim //= size
            attention.value_dim //= size
            attention.conv_dim = attention.key_dim * 2 + attention.value_dim
        else:
            attention = layer.self_attn
            _require_divisible(
                attention.num_attention_heads,
                size,
                "attention heads",
            )
            _require_divisible(
                attention.num_key_value_heads,
                size,
                "KV heads",
            )
            attention.q_proj = shard_linear(
                attention.q_proj,
                "all-to-sharded",
                group=group,
            )
            attention.k_proj = shard_linear(
                attention.k_proj,
                "all-to-sharded",
                group=group,
            )
            attention.v_proj = shard_linear(
                attention.v_proj,
                "all-to-sharded",
                group=group,
            )
            attention.o_proj = shard_linear(
                attention.o_proj,
                "sharded-to-all",
                group=group,
            )
            attention.num_attention_heads //= size
            attention.num_key_value_heads //= size

        mlp = layer.mlp
        if isinstance(mlp, Qwen3NextSparseMoeBlock):
            for name, sharding in (
                ("gate_proj", "all-to-sharded"),
                ("down_proj", "sharded-to-all"),
                ("up_proj", "all-to-sharded"),
            ):
                shard_inplace(
                    getattr(mlp.switch_mlp, name),
                    sharding,
                    group=group,
                )
                shard_inplace(
                    getattr(mlp.shared_expert, name),
                    sharding,
                    group=group,
                )
            layer.mlp = _wrap_sharded_moe(mlp, group, mx)
        else:
            mlp.gate_proj = shard_linear(
                mlp.gate_proj, "all-to-sharded", group=group
            )
            mlp.down_proj = shard_linear(
                mlp.down_proj, "sharded-to-all", group=group
            )
            mlp.up_proj = shard_linear(
                mlp.up_proj, "all-to-sharded", group=group
            )
        mx.eval(layer.parameters())
        mx.clear_cache()
        _emit(
            progress,
            strategy=QWEN3_NEXT.name,
            layer=index,
            loaded=index + 1,
            total=total,
        )


@_register(NEMOTRON_H)
def _shard_nemotron_h(
    model: Any,
    group: Any,
    mx: Any,
    progress: ProgressCallback | None,
) -> None:
    from mlx.nn.layers.distributed import shard_inplace, shard_linear
    from mlx_lm.models.nemotron_h import (
        NemotronHAttention,
        NemotronHMamba2Mixer,
        NemotronHMoE,
    )

    layers = list(model.layers)
    size = int(group.size())
    rank = int(group.rank())
    total = len(layers)
    for index, layer in enumerate(layers):
        mx.eval(layer.parameters())
        mixer = layer.mixer
        if isinstance(mixer, NemotronHAttention):
            _require_divisible(mixer.num_heads, size, "attention heads")
            _require_divisible(mixer.num_key_value_heads, size, "KV heads")
            mixer.q_proj = shard_linear(
                mixer.q_proj, "all-to-sharded", group=group
            )
            mixer.k_proj = shard_linear(
                mixer.k_proj, "all-to-sharded", group=group
            )
            mixer.v_proj = shard_linear(
                mixer.v_proj, "all-to-sharded", group=group
            )
            mixer.o_proj = shard_linear(
                mixer.o_proj, "sharded-to-all", group=group
            )
            mixer.num_heads //= size
            mixer.num_key_value_heads //= size
        elif isinstance(mixer, NemotronHMamba2Mixer):
            _require_divisible(mixer.num_heads, size, "Mamba heads")
            _require_divisible(mixer.n_groups, size, "Mamba groups")
            heads = mixer.num_heads // size
            groups = mixer.n_groups // size
            intermediate = heads * mixer.head_dim
            bc = groups * mixer.ssm_state_size
            full_intermediate = mixer.intermediate_size
            full_bc = mixer.n_groups * mixer.ssm_state_size
            indices = mx.concatenate(
                [
                    mx.arange(rank * intermediate, (rank + 1) * intermediate),
                    mx.arange(
                        full_intermediate + rank * intermediate,
                        full_intermediate + (rank + 1) * intermediate,
                    ),
                    mx.arange(
                        2 * full_intermediate + rank * bc,
                        2 * full_intermediate + (rank + 1) * bc,
                    ),
                    mx.arange(
                        2 * full_intermediate + full_bc + rank * bc,
                        2 * full_intermediate + full_bc + (rank + 1) * bc,
                    ),
                    mx.arange(
                        2 * full_intermediate
                        + 2 * full_bc
                        + rank * heads,
                        2 * full_intermediate
                        + 2 * full_bc
                        + (rank + 1) * heads,
                    ),
                ]
            )
            mixer.in_proj.weight = mx.contiguous(mixer.in_proj.weight[indices])
            # ``in_proj`` is frequently quantized (per-tensor override in the
            # checkpoint's quantization dict). Its scales/biases carry one row
            # per weight row, so they must be gathered with the *same* row
            # ``indices`` — otherwise the sharded module keeps full-height
            # scales against a half-height weight and the first Mamba forward
            # fails a shape check. Row slicing is group-safe because quant
            # groups run along the input (column) axis, untouched here.
            if hasattr(mixer.in_proj, "scales"):
                mixer.in_proj.scales = mx.contiguous(mixer.in_proj.scales[indices])
            if getattr(mixer.in_proj, "biases", None) is not None:
                mixer.in_proj.biases = mx.contiguous(mixer.in_proj.biases[indices])
            # The affine layer bias (mamba_proj_bias) is per output row too.
            if getattr(mixer.in_proj, "bias", None) is not None:
                mixer.in_proj.bias = mx.contiguous(mixer.in_proj.bias[indices])
            mixer.out_proj = shard_linear(
                mixer.out_proj, "sharded-to-all", group=group
            )
            conv_indices = mx.concatenate(
                [
                    mx.arange(rank * intermediate, (rank + 1) * intermediate),
                    mx.arange(
                        full_intermediate + rank * bc,
                        full_intermediate + (rank + 1) * bc,
                    ),
                    mx.arange(
                        full_intermediate + full_bc + rank * bc,
                        full_intermediate + full_bc + (rank + 1) * bc,
                    ),
                ]
            )
            mixer.conv1d.weight = mx.contiguous(mixer.conv1d.weight[conv_indices])
            if getattr(mixer.conv1d, "bias", None) is not None:
                mixer.conv1d.bias = mx.contiguous(mixer.conv1d.bias[conv_indices])
            mixer.conv1d.groups = intermediate + 2 * bc
            start = rank * heads
            end = start + heads
            mixer.dt_bias = mx.contiguous(mixer.dt_bias[start:end])
            mixer.A_log = mx.contiguous(mixer.A_log[start:end])
            mixer.D = mx.contiguous(mixer.D[start:end])
            mixer.norm.weight = mx.contiguous(
                mixer.norm.weight[
                    rank * intermediate : (rank + 1) * intermediate
                ]
            )
            mixer.num_heads = heads
            mixer.n_groups = groups
            mixer.intermediate_size = intermediate
            mixer.conv_dim = intermediate + 2 * bc
            mixer.heads_per_group = heads // groups
        elif isinstance(mixer, NemotronHMoE):
            # Routed experts: group-aligned split that tolerates a quant-group
            # count not divisible by the world size (Nemotron-H has 29).
            _shard_switch_mlp_uneven(mixer.switch_mlp, group, mx, rank, size)
            if hasattr(mixer, "shared_experts"):
                shard_inplace(
                    mixer.shared_experts.up_proj,
                    "all-to-sharded",
                    group=group,
                )
                shard_inplace(
                    mixer.shared_experts.down_proj,
                    "sharded-to-all",
                    group=group,
                )
            layer.mixer = _wrap_sharded_moe(mixer, group, mx)
        mx.eval(layer.parameters())
        mx.clear_cache()
        _emit(
            progress,
            strategy=NEMOTRON_H.name,
            layer=index,
            loaded=index + 1,
            total=total,
        )


def _glm5_rows(path: str, weight: Any) -> Any:
    # Per-expert NVFP4 tensor scales stay whole: every rank keeps every expert.
    # oQh input signs stay whole; its row scales split with the rows.
    if path.endswith(("global_scale", "oqh_signs")):
        return None
    if path.endswith("rscale"):
        return -1
    return -1 if path.endswith("bias") else max(weight.ndim - 2, 0)


def _glm5_columns(path: str, weight: Any) -> Any:
    # An input split keeps every oQh row scale and whole blocks of signs.
    if path.endswith(("bias", "global_scale", "rscale")):
        return None
    if path.endswith("oqh_signs"):
        return 0
    return -1


def _sum_outputs(module: Any, group: Any, mx: Any) -> None:
    """Make ``module`` all-sum its output and keep its type.

    The fused decode paths and the cache factory read attributes of the
    attention and MLP modules, so a wrapper module cannot replace them.
    """

    base = type(module)

    class Summed(base):  # type: ignore[misc, valid-type]
        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            output = base.__call__(self, *args, **kwargs)
            return mx.distributed.all_sum(output, group=group)

    Summed.__name__ = Summed.__qualname__ = base.__name__
    module.__class__ = Summed


def _shard_glm5_mlp(mlp: Any, group: Any) -> None:
    from mlx.nn.layers.distributed import shard_inplace

    shard_inplace(mlp.gate_proj, _glm5_rows, group=group)
    shard_inplace(mlp.up_proj, _glm5_rows, group=group)
    shard_inplace(mlp.down_proj, _glm5_columns, group=group)


@_register(GLM5_NEXT)
def _shard_glm5_next(
    model: Any,
    group: Any,
    mx: Any,
    progress: ProgressCallback | None,
) -> None:
    # Projections are sliced in place: the model calls its quantized matmul
    # kernels on them directly, which would skip a sharded linear's all_sum.
    from mlx.nn.layers.distributed import shard_inplace

    layers = list(model.layers)
    size = int(group.size())
    rank = int(group.rank())
    total = len(layers)
    for index, layer in enumerate(layers):
        mx.eval(layer.parameters())
        attention = layer.self_attn
        if "bias" in attention.o_proj:
            raise ValueError("GLM-5.3 tensor parallelism needs a bias-free o_proj")
        if layer.is_linear:
            _require_divisible(attention.num_heads, size, "linear attention heads")
            heads = attention.num_heads // size
            width = heads * attention.head_dim
            gate = attention.forget_gate
            for projection in (
                attention.q_proj,
                attention.k_proj,
                attention.v_proj,
                attention.b_proj,
                attention.g_b_proj,
                gate.f_b_proj,
            ):
                shard_inplace(projection, _glm5_rows, group=group)
            shard_inplace(attention.o_proj, _glm5_columns, group=group)
            # The short conv runs over q|k|v channels.
            channels = mx.concatenate(
                [
                    mx.arange(start + rank * width, start + (rank + 1) * width)
                    for start in range(0, 3 * attention.qkv_dim, attention.qkv_dim)
                ]
            )
            attention.conv1d.weight = mx.contiguous(attention.conv1d.weight[channels])
            gate.A_log = mx.contiguous(mx.split(gate.A_log, size)[rank])
            gate.dt_bias = mx.contiguous(mx.split(gate.dt_bias, size)[rank])
            attention.num_heads = gate.num_heads = heads
            attention.qkv_dim = gate.qkv_dim = width
            attention.conv_dim = attention.conv1d.groups = 3 * width
        else:
            _require_divisible(attention.num_heads, size, "attention heads")
            heads = attention.num_heads // size
            shard_inplace(attention.q_b_proj, _glm5_rows, group=group)
            shard_inplace(attention.o_proj, _glm5_columns, group=group)
            for projection in (attention.embed_q, attention.unembed_out):
                projection.apply(lambda w: mx.contiguous(mx.split(w, size)[rank]))
            attention.num_heads = heads
        # The latent projections, the indexer and the router stay replicated.
        _sum_outputs(attention, group, mx)

        mlp = layer.mlp
        if hasattr(mlp, "switch_mlp"):
            switch = mlp.switch_mlp
            shard_inplace(switch.gate_proj, _glm5_rows, group=group)
            shard_inplace(switch.up_proj, _glm5_rows, group=group)
            shard_inplace(switch.down_proj, _glm5_columns, group=group)
            if mlp.shared_experts is not None:
                _shard_glm5_mlp(mlp.shared_experts, group)
        else:
            _shard_glm5_mlp(mlp, group)
        _sum_outputs(mlp, group, mx)
        mx.eval(layer.parameters())
        mx.clear_cache()
        _emit(
            progress,
            strategy=GLM5_NEXT.name,
            layer=index,
            loaded=index + 1,
            total=total,
        )


def _shard_layers(
    layers: list[Any],
    shard_layer: Callable[[Any], None],
    mx: Any,
    progress: ProgressCallback | None,
    strategy: TensorStrategy,
) -> None:
    total = len(layers)
    for index, layer in enumerate(layers):
        mx.eval(layer.parameters())
        shard_layer(layer)
        mx.eval(layer.parameters())
        mx.clear_cache()
        _emit(
            progress,
            strategy=strategy.name,
            layer=index,
            loaded=index + 1,
            total=total,
        )


def _shard_vocab_head(
    owner: Any,
    vocab_size: int,
    group: Any,
    mx: Any,
    shard_linear: Callable[..., Any] | None = None,
) -> None:
    """Split an untied lm_head over the vocabulary, as MLX-LM's shard() does.

    The model's forward then gathers the logits over ``sharding_group``.
    ``shard_linear`` is the model's own splitter, if it has one.
    """
    from mlx.nn.layers import distributed

    split = shard_linear or distributed.shard_linear
    _require_divisible(int(vocab_size), int(group.size()), "vocabulary")
    mx.eval(owner.lm_head.parameters())
    owner.lm_head = split(owner.lm_head, "all-to-sharded", group=group)
    owner.sharding_group = group
    mx.eval(owner.lm_head.parameters())


@_register(QWEN3_5)
def _shard_qwen3_5(
    model: Any,
    group: Any,
    mx: Any,
    progress: ProgressCallback | None,
) -> None:
    # MLX-LM's shard() on a view with one layer and tied embeddings shards only
    # that layer. The lm_head stays whole: Lightning MTP drafts on rank zero
    # alone, and a vocabulary-split head needs every rank to gather its logits.
    tied = SimpleNamespace(args=SimpleNamespace(tie_word_embeddings=True))

    def shard_layer(layer: Any) -> None:
        type(model).shard(SimpleNamespace(language_model=tied, layers=[layer]), group)

    _shard_layers(list(model.layers), shard_layer, mx, progress, QWEN3_5)


@_register(MINISTRAL3)
def _shard_ministral3(
    model: Any,
    group: Any,
    mx: Any,
    progress: ProgressCallback | None,
) -> None:
    # MLX-LM's shard() splits the lm_head once and then each layer, so the
    # head is split here and each layer through a one-layer view. Its splitter
    # also handles FP8 linears.
    from mlx_lm.models.ministral3 import _shard_linear

    if not model.args.tie_word_embeddings:
        _shard_vocab_head(model, model.args.vocab_size, group, mx, _shard_linear)
    tied = SimpleNamespace(tie_word_embeddings=True)

    def shard_layer(layer: Any) -> None:
        view = SimpleNamespace(args=tied, model=SimpleNamespace(layers=[layer]))
        type(model).shard(view, group)

    _shard_layers(list(model.model.layers), shard_layer, mx, progress, MINISTRAL3)


@_register(KIMI_K31)
def _shard_kimi_k31(
    model: Any,
    group: Any,
    mx: Any,
    progress: ProgressCallback | None,
) -> None:
    def shard_layer(layer: Any) -> None:
        type(model).shard(SimpleNamespace(layers=[layer]), group)

    _shard_layers(list(model.layers), shard_layer, mx, progress, KIMI_K31)


@_register(MUSE_SPARK)
def _shard_muse_spark(
    model: Any,
    group: Any,
    mx: Any,
    progress: ProgressCallback | None,
) -> None:
    from mlx.nn.layers.distributed import shard_linear
    from mlx_lm.models.muse_spark import shard_experts_inplace

    size = int(group.size())
    _require_divisible(model.args.text.num_key_value_heads, size, "KV heads")
    _shard_vocab_head(model, model.args.text.vocab_size, group, mx)

    def shard_layer(layer: Any) -> None:
        attention = layer.self_attn
        q_dim = attention.n_heads * attention.head_dim
        kv_dim = attention.n_kv_heads * attention.head_dim
        attention.qkvg_proj = shard_linear(
            attention.qkvg_proj,
            "all-to-sharded",
            segments=[q_dim, q_dim + kv_dim, q_dim + 2 * kv_dim],
            group=group,
        )
        attention.o_proj = shard_linear(attention.o_proj, "sharded-to-all", group=group)
        attention.n_heads //= size
        attention.n_kv_heads //= size
        # The MoE sums the expert outputs over the group.
        layer.mlp.sharding_group = group
        experts = layer.mlp.experts
        shard_experts_inplace(experts.gate_proj, "all-to-sharded", group)
        shard_experts_inplace(experts.down_proj, "sharded-to-all", group)
        shard_experts_inplace(experts.up_proj, "all-to-sharded", group)

    _shard_layers(list(model.layers), shard_layer, mx, progress, MUSE_SPARK)


def _refuse_recorded_module(module: Any) -> None:
    refuse = getattr(module, "__dict__", {}).get("_omlx_refuse_sharding")
    if refuse is not None:
        refuse()


def format_layer(
    model: Any, *, refuse_recorded: bool = False
) -> tuple[str, Any] | None:
    """A quant format's layer that ``model`` holds, with its path, or None:
    no strategy splits a format's tensors. A model is walked through its
    ``named_modules`` (an ``nn.Module``'s). During sharding, a checkpoint
    refusal from any submodule takes precedence over a bare format layer."""
    named_modules = getattr(model, "named_modules", None)
    if not callable(named_modules):
        return None
    from ..formats.linear import _FormatLayer

    first = None
    for name, module in named_modules():
        if refuse_recorded:
            _refuse_recorded_module(module)
        if first is None and isinstance(module, _FormatLayer):
            first = name, module
            if not refuse_recorded:
                return first
    return first


def _refuse_format_layers(model: Any, *, operation: str = "tensor parallelism") -> None:
    """Refuse a model that holds a quant format's layer, naming one."""
    _refuse_recorded_module(model)
    held = format_layer(model, refuse_recorded=True)
    if held is not None:
        name, module = held
        raise RuntimeError(
            f"{operation} cannot shard {name}: a layer of quant "
            f"format {module.mode!r}, which no strategy splits; serve this "
            "model on one machine"
        )


def apply_tensor_strategy(
    model: Any,
    group: Any,
    *,
    mx_module: Any,
    progress: ProgressCallback | None = None,
) -> str:
    """Shard ``model`` with the registered adapter or its native implementation.

    A model that holds a quant format's layer is refused: no strategy splits
    a format's tensors."""

    _refuse_format_layers(model)
    model_type = _model_type(model)
    adapter = _ADAPTERS.get(model_type)
    if adapter is not None:
        strategy = adapter._omlx_tensor_strategy  # type: ignore[attr-defined]
        adapter(model, group, mx_module, progress)
        return strategy.name
    if not callable(getattr(model, "shard", None)):
        raise RuntimeError(
            f"tensor parallelism is unsupported for model type {model_type!r}: "
            "no registered strategy and no native shard method"
        )
    _native_layerwise_shard(model, group, mx_module, progress)
    return "native"


__all__ = [
    "GLM5_NEXT",
    "MINISTRAL3",
    "MUSE_SPARK",
    "NEMOTRON_H",
    "QWEN3_5",
    "QWEN3_NEXT",
    "TensorStrategy",
    "apply_tensor_strategy",
    "native_shard_is_layer_local",
    "registered_model_types",
    "supports_model_type",
]
