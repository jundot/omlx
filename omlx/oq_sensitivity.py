# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import contextlib
import copy
import functools
import sys
import threading
import types
from collections.abc import Callable, Iterator

import mlx.core as mx
import mlx.nn as nn

_LABEL_SAMPLES = 1
_ROW_BLOCK = 16
_measuring = threading.local()
_one_measurement = threading.Lock()


def _active() -> bool:
    return getattr(_measuring, "active", False)


def _while_measuring(reference, original):
    @functools.wraps(original)
    def call(*args, **kwargs):
        return (reference if _active() else original)(*args, **kwargs)

    return call


class _Flag:
    def __init__(self, measuring, original):
        self.measuring, self.original = measuring, original

    def __bool__(self) -> bool:
        return bool(self.measuring if _active() else self.original)


def _without_index_grad(x):
    if isinstance(x, mx.array) and not mx.issubdtype(x.dtype, mx.floating):
        return mx.stop_gradient(x)
    return x


def _sdpa_with_sink_grad(fast_sdpa):
    def sdpa(q, k, v, *, scale, mask=None, sinks=None, **kwargs):
        # mlx: the fused attention has no backward pass with sinks.
        if sinks is None:
            return fast_sdpa(q, k, v, scale=scale, mask=mask, **kwargs)
        heads = q.shape[1]
        if k.shape[1] != heads:
            k = mx.repeat(k, heads // k.shape[1], axis=1)
            v = mx.repeat(v, heads // v.shape[1], axis=1)
        scores = (q.astype(mx.float32) * scale) @ k.astype(mx.float32).swapaxes(-1, -2)
        if isinstance(mask, str):
            q_len, k_len = scores.shape[-2:]
            mask = mx.arange(k_len)[None] <= mx.arange(k_len - q_len, k_len)[:, None]
        if mask is not None:
            if mask.dtype == mx.bool_:
                scores = mx.where(mask, scores, -mx.inf)
            else:
                scores = scores + mask
        sink = mx.broadcast_to(
            sinks.astype(mx.float32).reshape(-1, 1, 1), scores.shape[:-1] + (1,)
        )
        probs = mx.softmax(mx.concatenate([scores, sink], axis=-1), axis=-1)
        return (probs[..., :-1] @ v.astype(mx.float32)).astype(q.dtype)

    return sdpa


def _norm_add_norm(branch, stream, *, alpha, beta, post_weight, post_eps, next_norm):
    x = branch if post_weight is None else post_weight * branch
    h = alpha * stream + beta * mx.fast.rms_norm(x, None, post_eps)
    return h, None if next_norm is None else next_norm(h).astype(branch.dtype)


def _qk_norm(qkvg, *, n_heads, n_kv_heads, head_dim, eps, query_scale):
    tokens = qkvg.shape[:-1]
    q_dim = n_heads * head_dim
    q = qkvg[..., :q_dim].reshape(*tokens, n_heads, head_dim)
    k = qkvg[..., q_dim : q_dim + n_kv_heads * head_dim]
    k = k.reshape(*tokens, n_kv_heads, head_dim)
    q = mx.fast.rms_norm(q, None, eps).astype(mx.float32) * query_scale
    return q.astype(qkvg.dtype), mx.fast.rms_norm(k, None, eps)


def _qk_norm_rope(qkvg, *, rope_base, offset, **norm_args):
    def rope(x):
        x = x.swapaxes(-2, -3)
        x = mx.fast.rope(
            x, x.shape[-1], traditional=True, base=rope_base, scale=1.0, offset=offset
        )
        return x.swapaxes(-2, -3)

    q, k = _qk_norm(qkvg, **norm_args)
    return rope(q), rope(k)


def _expert_routing(logits, expert_bias, *, top_k, multiplier, score_eps, route_scale):
    scores = mx.sigmoid(logits * multiplier)
    inds = mx.argsort(-(scores + expert_bias), axis=-1)[..., :top_k]
    weights = mx.take_along_axis(scores, inds, axis=-1)
    weights = weights / (weights.sum(-1, keepdims=True) + score_eps) * route_scale
    return [inds.astype(mx.uint32), weights]


def _post_expert_norm_combine(experts, weights, *, norm_weight, eps):
    normed = mx.fast.rms_norm(norm_weight * experts, None, eps)
    return (normed * weights[..., None]).sum(axis=-2).astype(experts.dtype)


def _rms_norm_sigmoid_gate(x, gate, *, eps):
    batch, heads, length, dim = x.shape
    normed = mx.fast.rms_norm(x.astype(mx.float32), None, eps)
    normed = normed.transpose(0, 2, 1, 3).reshape(batch, length, heads * dim)
    return (normed * mx.sigmoid(gate.astype(mx.float32))).astype(x.dtype)


def _ngram_gate(layer, hidden, keys, values):
    streams = (*hidden.shape[:-1], layer.hc_count, layer.hidden_size)
    k = layer.norm_key(keys).reshape(streams)
    q = layer.norm_query(hidden).reshape(streams)
    gate = (k * q).sum(axis=-1, keepdims=True) / layer.hidden_size**0.5
    gate = mx.sign(gate) * mx.sqrt(mx.maximum(mx.abs(gate), 1e-6))
    gated = (mx.sigmoid(gate) * values[..., None, :]).reshape(hidden.shape)
    return gated, layer.norm_conv(gated)


_MUSE_SPARK_MODULES = ("mlx_lm.models.muse_spark", "mlx_vlm.models.muse_spark.language")
_MUSE_SPARK_KERNELS = {
    "norm_add_norm": _norm_add_norm,
    "qk_norm": _qk_norm,
    "qk_norm_rope": _qk_norm_rope,
    "expert_routing": _expert_routing,
    "post_expert_norm_combine": _post_expert_norm_combine,
    "rms_norm_sigmoid_gate": _rms_norm_sigmoid_gate,
}
_INKLING2_DISPATCH_MODULES = (
    "kernels",
    "model",
    "expert_mma",
    "verify_experts",
    "fused",
    "verify_attention",
)


def _unfused_next_norm(module):
    call = module.TransformerBlock.__call__

    def unfused(self, *args, next_norm=None, **kwargs):
        return call(self, *args, **kwargs)

    return _while_measuring(unfused, call)


def _gpu_hidden(module):
    view = types.SimpleNamespace(**vars(mx))
    view.default_device = _while_measuring(lambda: mx.cpu, mx.default_device)
    return view


_V41 = "omlx.patches.deepseek_v41."
_V41_DISPATCH_MODULES = ("language", "routing", "hyper_connection", "engram")
_V41_ACTIVATION_MODULES = ("language", "quantization")
_V41_ATTENTION_KV_FORMATS = frozenset({(8, 32, False), (4, 16, True)})


def _straight_through(round_trip):
    def rounded(x, *args, **kwargs):
        y = round_trip(x, *args, **kwargs)
        return mx.stop_gradient(y) + (x - mx.stop_gradient(x)).astype(y.dtype)

    return rounded


def _v41_float_kv(module):
    pack = module.pack_activation
    unpack = sys.modules[_V41 + "quantization"].unpack_activation
    round_trip = _straight_through(lambda x, *f: unpack(pack(x, *f), *f, mx.float32))

    def carry(x, bits=8, group_size=32, e4m3_scale=False):
        if (bits, group_size, e4m3_scale) not in _V41_ATTENTION_KV_FORMATS:
            return pack(x, bits, group_size, e4m3_scale)
        return round_trip(x, bits, group_size, e4m3_scale)

    return _while_measuring(carry, pack)


def _v41_float_attention(module):
    def attend(q, window, pooled, wi, ci, sink, scale):
        wi, ci = mx.stop_gradient(wi), mx.stop_gradient(ci)
        rows = [window[0][mx.maximum(wi[0], 0)][None]]
        if ci.shape[-1]:
            rows.append(pooled[0][mx.maximum(ci[0], 0)][None])
        return module.sparse_attention(
            q, mx.concatenate(rows, -2), mx.concatenate([wi, ci], -1), sink, scale
        )

    return _while_measuring(attend, module.packed_sparse_attention)


def _native_attention_hidden(module):
    view = types.SimpleNamespace(**vars(module.attn_fast))
    view.NATIVE_AVAILABLE = _Flag(False, module.attn_fast.NATIVE_AVAILABLE)
    return view


_OPS_INSTEAD_OF_KERNELS: tuple[tuple[str, str, Callable], ...] = (
    (
        "mlx_vlm.models.qwen4_exp.hc_fused",
        "_DISABLED",
        lambda m: _Flag(True, m._DISABLED),
    ),
    (
        "mlx_vlm.models.qwen4_exp.language",
        "_DEPTHWISE_CONV_STATE",
        lambda m: {
            **m._DEPTHWISE_CONV_STATE,
            "enabled": _Flag(False, m._DEPTHWISE_CONV_STATE["enabled"]),
        },
    ),
    (
        "mlx_vlm.models.qwen4_exp.language",
        "_ngram_gate",
        lambda m: _while_measuring(_ngram_gate, m._ngram_gate),
    ),
    (
        "omlx.patches.prompt_tiles",
        "narrow_product",
        lambda m: _while_measuring(lambda *args, **layout: None, m.narrow_product),
    ),
    (
        "mlx_vlm.models.glm5_next.hc_prefill",
        "_DISABLED",
        lambda m: _Flag(True, m._DISABLED),
    ),
    (
        "mlx_vlm.models.glm5_next.language",
        "_DECODE_FUSION",
        lambda m: _Flag(False, m._DECODE_FUSION),
    ),
    (
        "mlx_vlm.models.glm5_next.language",
        "_hc_expand",
        lambda m: _while_measuring(
            functools.partial(m._hc_expand, use_kernel=False), m._hc_expand
        ),
    ),
    *(
        (
            module,
            "gated_delta_kernel",
            lambda m: _while_measuring(m.gated_delta_ops, m.gated_delta_kernel),
        )
        for module in (
            "mlx_vlm.models.glm5_next.gated_delta",
            "mlx_lm.models.bailing_hybrid",
        )
    ),
    (
        "omlx.patches.m5_gather_qmm",
        "_on_nax_host",
        lambda m: _while_measuring(lambda: False, m._on_nax_host),
    ),
    *(
        (
            module,
            name,
            lambda m, name=name: _while_measuring(
                lambda *a, **k: None, getattr(m, name)
            ),
        )
        for module, name in (
            ("omlx.utils.nax_attention", "nax_banded_sink_attention"),
            ("omlx.utils.fast_attention", "nax_mixed_head_dim_attention"),
        )
    ),
    (
        "omlx.patches.hy_v4.kernels",
        "available",
        lambda m: _while_measuring(lambda: False, m.available),
    ),
    ("omlx.patches.hy_v4.layers", "attn_fast", _native_attention_hidden),
    (
        "omlx.patches.flint_decode",
        "_fused_rows",
        lambda m: _while_measuring(lambda x: False, m._fused_rows),
    ),
    (
        "omlx.patches.mlx_vlm_muse_glimmer_compat.norm_kernels",
        "fits",
        lambda m: _while_measuring(lambda x: False, m.fits),
    ),
    (
        "omlx.patches.mlx_vlm_muse_glimmer_compat.span_attention",
        "fits",
        lambda m: _while_measuring(lambda *a, **k: False, m.fits),
    ),
    (
        "omlx.custom_kernels.quant_matmul.fast",
        "has_symbol",
        lambda m: _while_measuring(lambda name: False, m.has_symbol),
    ),
    (
        "mlx_lm.models.deepseek_v4",
        "_DEEPSEEK_V4_SPARSE_ATTENTION_NATIVE_DISABLED",
        lambda m: _Flag(True, m._DEEPSEEK_V4_SPARSE_ATTENTION_NATIVE_DISABLED),
    ),
    *(
        (
            "mlx_lm.models.deepseek_v4",
            name,
            lambda m, name=name: _while_measuring(
                lambda *a, **k: None, getattr(m, name)
            ),
        )
        for name in ("wsdpa_prefill", "wsdpa_topk_prefill")
    ),
    *(
        (f"omlx.patches.inkling2.{name}", "mx", _gpu_hidden)
        for name in _INKLING2_DISPATCH_MODULES
    ),
    *((_V41 + name, "mx", _gpu_hidden) for name in _V41_DISPATCH_MODULES),
    *(
        (
            _V41 + name,
            "quantize_activation",
            lambda m: _while_measuring(
                _straight_through(m.quantize_activation), m.quantize_activation
            ),
        )
        for name in _V41_ACTIVATION_MODULES
    ),
    (_V41 + "language", "pack_activation", _v41_float_kv),
    (_V41 + "language", "packed_sparse_attention", _v41_float_attention),
    (
        "omlx.custom_kernels.attention.fast",
        "has_symbol",
        lambda m: _while_measuring(lambda name: False, m.has_symbol),
    ),
    *(
        (
            module,
            name,
            lambda m, name=name, reference=reference: _while_measuring(
                reference, getattr(m, name)
            ),
        )
        for module in _MUSE_SPARK_MODULES
        for name, reference in _MUSE_SPARK_KERNELS.items()
    ),
    *(
        (module, "TransformerBlock.__call__", _unfused_next_norm)
        for module in _MUSE_SPARK_MODULES
    ),
)


def _cut_indices(gather):
    def call(*args, **kwargs):
        for key in ("lhs_indices", "rhs_indices"):
            if key in kwargs:
                kwargs[key] = _without_index_grad(kwargs[key])
        return gather(*args, **kwargs)

    return call


@contextlib.contextmanager
def _differentiable(model: nn.Module) -> Iterator[None]:
    saved = []

    def swap(owner, name, value):
        saved.append((owner, name, getattr(owner, name)))
        setattr(owner, name, value)

    def guarded_async_eval(*args, **kwargs):
        try:
            return async_eval(*args, **kwargs)
        except ValueError as e:
            # mlx: async_eval refuses to run inside a function transformation.
            if "graph transformation" not in str(e):
                raise

    take, take_along_axis, getitem = mx.take, mx.take_along_axis, mx.array.__getitem__
    put_along_axis = mx.put_along_axis
    async_eval = mx.async_eval
    rerouted = sys.modules.get("omlx.patches.m5_gather_qmm")
    gather_qmm = getattr(rerouted, "_original_gather_qmm", None) or mx.gather_qmm
    training = model.training
    _one_measurement.acquire()
    _measuring.active = True
    try:
        swap(mx, "async_eval", _while_measuring(guarded_async_eval, async_eval))
        swap(
            mx,
            "take",
            _while_measuring(
                lambda a, i, *r, **k: take(a, _without_index_grad(i), *r, **k), take
            ),
        )
        swap(
            mx,
            "take_along_axis",
            _while_measuring(
                lambda a, i, *r, **k: take_along_axis(
                    a, _without_index_grad(i), *r, **k
                ),
                take_along_axis,
            ),
        )
        swap(
            mx,
            "put_along_axis",
            _while_measuring(
                lambda a, i, *r, **k: put_along_axis(
                    a, _without_index_grad(i), *r, **k
                ),
                put_along_axis,
            ),
        )
        swap(
            mx, "gather_mm", _while_measuring(_cut_indices(mx.gather_mm), mx.gather_mm)
        )
        swap(
            mx, "gather_qmm", _while_measuring(_cut_indices(gather_qmm), mx.gather_qmm)
        )
        swap(
            mx.array,
            "__getitem__",
            _while_measuring(
                lambda self, key: getitem(
                    self,
                    (
                        tuple(_without_index_grad(k) for k in key)
                        if isinstance(key, tuple)
                        else _without_index_grad(key)
                    ),
                ),
                getitem,
            ),
        )
        swap(
            mx.fast,
            "scaled_dot_product_attention",
            _while_measuring(
                _sdpa_with_sink_grad(mx.fast.scaled_dot_product_attention),
                mx.fast.scaled_dot_product_attention,
            ),
        )
        for module_name, name, value in _OPS_INSTEAD_OF_KERNELS:
            module = sys.modules.get(module_name)
            owner_name, _, attr = name.rpartition(".")
            owner = getattr(module, owner_name, None) if owner_name else module
            if owner is not None and hasattr(owner, attr):
                swap(owner, attr, value(module))
        for module in model.modules():
            for name in _FUSED_PATH_FLAGS:
                if getattr(module, name, False) is not False:
                    swap(module, name, False)
        model.train()
        yield
    finally:
        _measuring.active = False
        model.train(training)
        for owner, name, value in reversed(saved):
            setattr(owner, name, value)
        _one_measurement.release()


def _float_weight(module: nn.Module) -> mx.array:
    if not hasattr(module, "scales"):
        return module.weight
    weight = mx.dequantize(
        module.weight,
        module.scales,
        module.get("biases"),
        group_size=module.group_size,
        bits=module.bits,
        mode=getattr(module, "mode", "affine"),
        global_scale=None if "global_scale" not in module else mx.array(1.0),
    )
    if "global_scale" in module:
        scale = module.global_scale.astype(mx.float32)
        scale = scale.reshape(scale.shape + (1,) * (weight.ndim - scale.ndim))
        weight = (weight.astype(mx.float32) * scale).astype(mx.bfloat16)
    return weight


_WIDTH_ATTRIBUTES = ("bits", "group_size", "mode", "biases", "global_scale")
_FUSED_PATH_FLAGS = ("fuse_in", "compile_ffn", "_fused_gu_ready")


def _set_width(module: nn.Module, bits: int, group_size: int):
    if not hasattr(module, "scales"):
        q, scales, biases = mx.quantize(module.weight, group_size=group_size, bits=bits)
        module.weight = mx.dequantize(
            q, scales, biases, group_size=group_size, bits=bits
        ).astype(module.weight.dtype)
        return
    if bits >= module.bits:
        return
    weight = _float_weight(module)
    module.weight, module.scales, module.biases = mx.quantize(
        weight, group_size=group_size, bits=bits
    )
    module.bits, module.group_size, module.mode = bits, group_size, "affine"
    if "global_scale" in module:
        module.global_scale = None


@contextlib.contextmanager
def _widths(tensors, which: int) -> Iterator[None]:
    saved = []
    for module, low, high, group_size in tensors:
        attrs = {k: v for k, v in vars(module).items() if k in _WIDTH_ATTRIBUTES}
        saved.append((module, dict(module), attrs))
        _set_width(module, (low, high)[which], group_size)
    try:
        yield
    finally:
        for module, params, attrs in reversed(saved):
            for key in [k for k in module if k not in params]:
                del module[key]
            for key, value in params.items():
                setattr(module, key, value)
            for key, value in attrs.items():
                setattr(module, key, value)


def _copied(args, kwargs):
    def copy_arg(value):
        if isinstance(value, (mx.array, nn.Module, str, int, float, tuple, type(None))):
            return value
        return copy.copy(value)

    return tuple(copy_arg(v) for v in args), {k: copy_arg(v) for k, v in kwargs.items()}


@contextlib.contextmanager
def _recorded(targets, calls, eps) -> Iterator[dict]:
    blocks = {id(block): layer for layer, (block, _) in targets.items()}
    originals = {}
    for cls in {type(block) for block, _ in targets.values()}:
        originals[cls] = cls.__call__

        @functools.wraps(originals[cls])
        def hooked(self, *args, _call=originals[cls], **kwargs):
            layer = blocks.get(id(self))
            if layer is None:
                return _call(self, *args, **kwargs)
            visits = calls.setdefault(layer, [])
            visits.append(_copied(args, kwargs))
            out = _call(self, *args, **kwargs)
            delta = eps.get((layer, len(visits) - 1))
            if delta is None:
                return out
            if isinstance(out, tuple):
                return (out[0] + delta, *out[1:])
            return out + delta

        cls.__call__ = hooked
    try:
        yield originals
    finally:
        for cls, call in originals.items():
            cls.__call__ = call


def _first(out):
    return out[0] if isinstance(out, tuple) else out


def _output(out) -> tuple[mx.array, bool]:
    hidden = getattr(out, "last_hidden_state", None)
    if hidden is not None:
        return hidden.astype(mx.float32), False
    logits = getattr(out, "logits", None)
    if logits is None:
        logits = _first(out)
    logits = logits.astype(mx.float32)
    return logits - mx.logsumexp(logits, axis=-1, keepdims=True), True


def _sample(reference: mx.array, categorical: bool, key: mx.array) -> mx.array:
    if categorical:
        return mx.random.categorical(reference, key=key)
    return mx.random.normal(reference.shape, key=key)


def _log_likelihood(out, sample: mx.array, categorical: bool) -> mx.array:
    return _picked(_output(out)[0], sample, categorical)


def _picked(out: mx.array, sample: mx.array, categorical: bool) -> mx.array:
    if categorical:
        return mx.take_along_axis(out, sample[..., None], axis=-1).sum()
    return (out * sample).sum()


def _deltas(runs: list[Callable[[], mx.array]], tensors) -> list | None:
    if not tensors:
        return None
    outs = []
    for which in (0, 1):
        with _widths(tensors, which):
            outs.append([run() for run in runs])
            mx.eval(outs[-1])
    return [high.astype(mx.float32) - low for low, high in zip(*outs)]


def _token_dot(cotangent: mx.array, delta: mx.array | None) -> mx.array:
    if delta is None:
        return mx.zeros(cotangent.shape[:2])
    return (cotangent * delta).reshape(*cotangent.shape[:2], -1).sum(-1)


def _add_normalized(scores: dict, fisher: dict) -> None:
    for group, by_layer in fisher.items():
        stacked = mx.stack(list(by_layer.values()))
        total = mx.sqrt(mx.maximum(stacked.sum(axis=0), 1e-30))
        per_layer = (stacked / total).sum(axis=(1, 2)).tolist()
        for layer, value in zip(by_layer, per_layer):
            scores[group][layer] = scores[group].get(layer, 0.0) + value


def layer_fisher(
    model: nn.Module,
    forward: Callable[[mx.array], object],
    calib: mx.array,
    targets: dict[int, tuple[nn.Module, dict[str, list[tuple]]]],
) -> dict[str, dict[int, float]]:
    """Score each decoder layer by how much its planned widening moves the output.

    ``targets`` maps a layer index to its decoder block and, per named group
    of plan decisions, the tensors the plan decides for that layer as
    (module, low_bits, high_bits, group_size). ``forward`` runs token ids
    through ``model``. For each group, the score sums over calibration tokens
    the expected squared change of the log-likelihood of an output sampled
    from the model (a token from its logits, or a Gaussian direction on its
    hidden states) when the layer's output moves from its low-width to its
    high-width value. Each token's contributions are divided by the square
    root of its total over all layers, so a few outlier tokens do not decide
    the ranking.
    """
    groups = sorted({g for _, by_group in targets.values() for g in by_group})
    calls: dict[int, list] = {}
    eps: dict[tuple[int, int], mx.array] = {}
    outputs: dict[tuple[int, int], mx.array] = {}

    def sampled_log_likelihood(perturbations, ids, visits, key):
        calls.clear()
        eps.clear()
        eps.update(zip(visits, perturbations))
        out, categorical = _output(forward(ids))
        return _picked(
            out, _sample(mx.stop_gradient(out), categorical, key), categorical
        )

    def replay(block, call):
        args, kwargs = _copied(*call)
        return _first(originals[type(block)](block, *args, **kwargs))

    def row_gradients(ids, key):
        if not outputs:
            calls.clear()
            eps.clear()
            mx.eval(_output(forward(ids))[0])
            for layer, visits in calls.items():
                for v, call in enumerate(visits):
                    outputs[(layer, v)] = mx.zeros_like(replay(targets[layer][0], call))
        grads = []
        for sub in mx.random.split(key, _LABEL_SAMPLES):
            loss = functools.partial(
                sampled_log_likelihood, ids=ids, visits=list(outputs), key=sub
            )
            grads.append(dict(zip(outputs, mx.grad(loss)(list(outputs.values())))))
            mx.eval(list(grads[-1].values()))
        return {layer: list(visits) for layer, visits in calls.items()}, grads

    def block_fisher(rows):
        fisher = [{group: {} for group in groups} for _ in rows]
        for layer, (block, by_group) in targets.items():
            runs = [
                (r, v)
                for r, (recorded, _) in enumerate(rows)
                for v in range(len(recorded.get(layer, ())))
            ]
            if not runs:
                continue
            for group in groups:
                deltas = _deltas(
                    [
                        functools.partial(replay, block, rows[r][0][layer][v])
                        for r, v in runs
                    ],
                    by_group.get(group),
                )
                delta = dict(zip(runs, deltas or [None] * len(runs)))
                for r, (recorded, grads) in enumerate(rows):
                    if layer not in recorded:
                        continue
                    for sample in grads:
                        dot = sum(
                            _token_dot(sample[(layer, v)], delta[(r, v)])
                            for v in range(len(recorded[layer]))
                        )
                        fisher[r][group][layer] = (
                            fisher[r][group].get(layer, 0.0)
                            + dot * dot / _LABEL_SAMPLES
                        )
                mx.eval([f[group][layer] for f in fisher if layer in f[group]])
        return fisher

    scores = {group: dict.fromkeys(targets, 0.0) for group in groups}
    keys = mx.random.split(mx.random.key(0), calib.shape[0])
    with _differentiable(model), _recorded(targets, calls, eps) as originals:
        for start in range(0, calib.shape[0], _ROW_BLOCK):
            rows = [
                row_gradients(calib[i : i + 1], keys[i])
                for i in range(start, min(start + _ROW_BLOCK, calib.shape[0]))
            ]
            for row_fisher in block_fisher(rows):
                _add_normalized(scores, row_fisher)
            del rows
            mx.clear_cache()
    return scores


def _head_cotangents(head: nn.Module, x: mx.array, key: mx.array) -> list[mx.array]:
    reference, categorical = _output(head(x))

    def log_likelihood(hidden, sample):
        return _log_likelihood(head(hidden), sample, categorical)

    grad = mx.grad(log_likelihood)
    cotangents = [
        grad(x, _sample(reference, categorical, sub))
        for sub in mx.random.split(key, _LABEL_SAMPLES)
    ]
    mx.eval(cotangents)
    return cotangents


def _layer_row(step, x: mx.array, cotangents: list, deltas: dict):
    fisher = dict.fromkeys(deltas, 0.0)
    passed = []
    for cotangent in cotangents:
        _, (grad,) = mx.vjp(step, [x], [cotangent])
        passed.append(grad)
        for group, delta in deltas.items():
            dot = _token_dot(cotangent, delta)
            fisher[group] = fisher[group] + dot * dot / _LABEL_SAMPLES
    mx.eval(passed, list(fisher.values()))
    return passed, fisher


def streamed_layer_fisher(
    inputs: list[mx.array],
    forward_layers: Iterator[tuple[int, nn.Module, Callable]],
    make_head: Callable[[], nn.Module],
    reverse_layers: Iterator[tuple[int, nn.Module, Callable, dict[str, list]]],
) -> dict[str, dict[int, float]]:
    """``layer_fisher`` for a model read one decoder layer at a time.

    ``inputs`` holds the first layer's input for each calibration row.
    ``forward_layers`` yields each layer's (index, block, run) from the first
    layer on and ``reverse_layers`` yields (index, block, run, groups) from
    the last layer back, where ``run(row, x)`` is the block's output for
    row ``row`` and ``groups`` are the layer's planned tensors as in
    ``layer_fisher``. ``make_head`` builds the module that maps the last
    layer's output to the model output. The gradient reaches a layer only
    through its input, so state a layer passes on outside its output carries
    none.
    """
    boundaries = {}
    hidden = list(inputs)
    for layer, block, run in forward_layers:
        boundaries[layer] = hidden
        with _differentiable(block):
            hidden = [run(row, x) for row, x in enumerate(hidden)]
            mx.eval(hidden)
        del block, run
    keys = mx.random.split(mx.random.key(0), len(hidden))
    head = make_head()
    with _differentiable(head):
        cotangents = [_head_cotangents(head, x, key) for x, key in zip(hidden, keys)]
    del head, hidden
    layers = list(boundaries)
    fisher = [{} for _ in cotangents]
    for layer, block, run, groups in reverse_layers:
        with _differentiable(block):
            inputs = boundaries.pop(layer)
            deltas = {
                group: _deltas(
                    [functools.partial(run, row, x) for row, x in enumerate(inputs)],
                    tensors,
                )
                for group, tensors in groups.items()
            }
            for row, x in enumerate(inputs):
                step = functools.partial(run, row)
                cotangents[row], by_group = _layer_row(
                    step,
                    x,
                    cotangents[row],
                    {g: d[row] if d else None for g, d in deltas.items()},
                )
                for group, value in by_group.items():
                    fisher[row].setdefault(group, {})[layer] = value
        del block, run, groups, step
    scores = {group: dict.fromkeys(layers, 0.0) for group in fisher[0]}
    for row_fisher in fisher:
        _add_normalized(scores, row_fisher)
    return scores
