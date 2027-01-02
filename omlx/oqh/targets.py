"""Which tensors an oQh build quantizes, and the rotation each one reads.

Every linear reading one producer output shares one sign vector: the producer
rotates its output once. In families that run tensor parallel, linears whose
input axis is split across ranks (attention and GDN output, down projections)
use blocks that fit one rank.
"""

from __future__ import annotations

import heapq
import re
from dataclasses import dataclass

from ..custom_kernels.trellis import codes
from ..patches.bailing_moe_v3_vl import MODEL_TYPE as LING_VL_MODEL_TYPE
from ..patches.bailing_moe_v3_vl import is_ling_dspark_target
from . import format as fmt

_LAYER = re.compile(r"^(?P<prefix>.*?)layers\.(?P<idx>\d+)\.(?P<rest>.+)$")

# Producer of each target, by the path below ``layers.<i>``.
_QWEN_ROLES = {
    "linear_attn.in_proj_qkv": "in",
    "linear_attn.in_proj_z": "in",
    "linear_attn.in_proj_a": "in",
    "linear_attn.in_proj_b": "in",
    "self_attn.q_proj": "in",
    "self_attn.k_proj": "in",
    "self_attn.v_proj": "in",
    "linear_attn.out_proj": "own",
    "self_attn.o_proj": "own",
    "mlp.gate_proj": "post",
    "mlp.up_proj": "post",
    "mlp.down_proj": "own",
    "mlp.shared_expert.gate_proj": "post",
    "mlp.shared_expert.up_proj": "post",
    "mlp.shared_expert.down_proj": "own",
    "mlp.switch_mlp.gate_proj": "post",
    "mlp.switch_mlp.up_proj": "post",
    "mlp.switch_mlp.down_proj": "own",
}
_ROUTED_ROLES = {
    k: v for k, v in _QWEN_ROLES.items() if k.startswith("mlp.switch_mlp.")
}
_QWEN4_ROLES = {
    **_QWEN_ROLES,
    "self_attn.indexer.index_qk_proj": "in",
    "ple.key_proj": "own",
    "ple.value_proj": "own",
}
_GLM5_NEXT_ROLES = {
    "self_attn.q_proj": "in",
    "self_attn.k_proj": "in",
    "self_attn.v_proj": "in",
    "self_attn.forget_gate.f_a_proj": "in",
    "self_attn.g_a_proj": "in",
    "self_attn.forget_gate.f_b_proj": "own",
    "self_attn.g_b_proj": "own",
    "self_attn.o_proj": "own",
    "self_attn.q_a_proj": "in",
    "self_attn.kv_a_proj_with_mqa": "in",
    "self_attn.q_b_proj": "own",
    "self_attn.indexer.wq_b": "own",
    "self_attn.indexer.wk": "in",
    "mlp.gate_proj": "post",
    "mlp.up_proj": "post",
    "mlp.down_proj": "own",
    "mlp.shared_experts.gate_proj": "post",
    "mlp.shared_experts.up_proj": "post",
    "mlp.shared_experts.down_proj": "own",
    **_ROUTED_ROLES,
}
_V41_ROLES = {
    "attn.wq_a": "in",
    "attn.wkv": "in",
    "attn.wq_b": "own",
    "attn.wo_b": "own",
    "attn.indexer.wq_b": "own",
    "attn.indexer.wk": "own",
    "ffn.shared_experts.w1": "post",
    "ffn.shared_experts.w3": "post",
    "ffn.shared_experts.w2": "own",
    "ffn.experts.w1": "post",
    "ffn.experts.w3": "post",
    "ffn.experts.w2": "own",
}
_INKLING2_ROLES = {"mlp.experts.w13": "post", "mlp.experts.w2": "own"}
_HY_V4_ROLES = {
    "self_attn.q_a_proj": "in",
    "self_attn.linear_gate": "in",
    "self_attn.q_b_proj": "own",
    "self_attn.o_proj": "own",
    "self_attn.indexer.wq_b": "own",
    "self_attn.indexer.wk": "in",
    "self_attn.compressed_indexer.query_projection": "own",
    "self_attn.compressed_indexer.token_key_projection": "in",
    "mlp.gate_proj": "post",
    "mlp.up_proj": "post",
    "mlp.down_proj": "own",
    "mlp.shared_experts.gate_proj": "post",
    "mlp.shared_experts.up_proj": "post",
    "mlp.shared_experts.down_proj": "own",
    "mlp.routed_expert_down_proj": "post",
    "mlp.routed_expert_up_proj": "own",
    **_ROUTED_ROLES,
}
_ERNIE5_5_ROLES = {
    "attn.wq_a": "in",
    "attn.wkv": "in",
    "attn.q_a_proj": "in",
    "attn.indexer.wk": "in",
    "attn.wq_b": "own",
    "attn.q_b_proj": "own",
    "attn.o_gate": "own",
    "attn.wo_b": "own",
    "attn.indexer.wq_b": "own",
    "ffn.gate_proj": "post",
    "ffn.up_proj": "post",
    "ffn.down_proj": "own",
    "ffn.fc1_latent_proj": "post",
    "ffn.fc2_latent_proj": "own",
    "ffn.shared_experts.gate_proj": "post",
    "ffn.shared_experts.up_proj": "post",
    "ffn.shared_experts.down_proj": "own",
    "ffn.switch_mlp.gate_proj": "post",
    "ffn.switch_mlp.up_proj": "post",
    "ffn.switch_mlp.down_proj": "own",
}
_LFM3_ROLES = {
    "self_attn.q_proj": "in",
    "self_attn.k_proj": "in",
    "self_attn.v_proj": "in",
    "self_attn.o_proj": "own",
    "conv.in_proj": "in",
    "conv.out_proj": "own",
    "feed_forward.w1": "post",
    "feed_forward.w3": "post",
    "feed_forward.w2": "own",
}
_MISTRAL_LARGE5_ROLES = {
    "self_attn.wqkv_gate": "in",
    "self_attn.qkv_proj": "in",
    "self_attn.o_proj": "own",
    "self_attn.indexer.wq_b": "own",
    "mlp.w1": "post",
    "mlp.w2": "own",
    "mlp.shared_experts.w1": "post",
    "mlp.shared_experts.w2": "own",
    "mlp.routed_expert_down_proj": "shortcut",
    "mlp.routed_expert_up_proj": "own",
    "mlp.switch_mlp.w1": "own",
    "mlp.switch_mlp.w2": "own",
}
_MUSE_GLIMMER_ROLES = {
    "self_attn.q_proj": "in",
    "self_attn.k_proj": "in",
    "self_attn.v_proj": "in",
    "self_attn.gate_proj": "in",
    "self_attn.o_proj": "own",
    "mlp.gate_proj": "post",
    "mlp.up_proj": "post",
    "mlp.down_proj": "own",
}


def _split(path: str):
    path = path.removesuffix(".weight")
    m = _LAYER.match(path)
    if m is None or any(h in m.group("prefix") for h in ("mtp", "dfly", "dspark")):
        return None
    return m


@dataclass(frozen=True)
class Scheme:
    """The oQh targets of one model family."""

    roles: dict
    tensor_parallel: bool
    max_level: float = 8
    # Whether levels from fmt.AFFINE_LEVEL keep group scales; the fused MoE
    # kernels of the other families read row scales only.
    group_scales: bool = False
    interleaved_gate_up: bool = False
    gated_experts: bool = True
    writer_available: bool = True

    def group_size(self, oq_level) -> int | None:
        """Group size of the rotated weights at this level, None for row scales."""
        if self.group_scales and float(oq_level) >= fmt.AFFINE_LEVEL:
            return fmt.AFFINE_GROUP_SIZE
        return None

    def role(self, path: str) -> str | None:
        m = _split(path)
        return None if m is None else self.roles.get(m.group("rest"))

    def rotation(self, path: str, in_dim: int) -> tuple[str, int]:
        """(signs key, block) of a target's input rotation."""
        m = _split(path)
        rest = m.group("rest")
        layer = f"layers.{m.group('idx')}"
        if self.roles[rest] == "own":
            block = fmt.block_for(in_dim, row_parallel=self.tensor_parallel)
            return f"{layer}.{rest}", block
        return f"{layer}.{self.roles[rest]}", fmt.block_for(in_dim)

    def is_target(self, path: str, shape: tuple | None = None) -> bool:
        """A decoder linear the trellis kernels can serve."""
        if self.role(path) is None:
            return False
        return shape is None or trellis_fits(shape)


_LING33_LAYERS = range(4, 72)
_LING33_EXPERTS = 512
_LING33_HIDDEN = 4096
_LING33_INTER = 1280
_LING33_SHAPES = {
    f"model.layers.{layer}.mlp.switch_mlp.{proj}": (_LING33_EXPERTS, n, k)
    for layer in _LING33_LAYERS
    for proj, n, k in (
        ("gate_proj", _LING33_INTER, _LING33_HIDDEN),
        ("up_proj", _LING33_INTER, _LING33_HIDDEN),
        ("down_proj", _LING33_HIDDEN, _LING33_INTER),
    )
}


class _Ling33Scheme(Scheme):
    def role(self, path: str) -> str | None:
        if path.removesuffix(".weight") not in _LING33_SHAPES:
            return None
        return super().role(path)

    def is_target(self, path: str, shape: tuple | None = None) -> bool:
        expected = _LING33_SHAPES.get(path.removesuffix(".weight"))
        return expected is not None and (shape is None or tuple(shape) == expected)

    def rotation(self, path: str, in_dim: int) -> tuple[str, int]:
        key, block = super().rotation(path, in_dim)
        return key, _LING33_HIDDEN if in_dim == _LING33_HIDDEN else block


# Qwen3.5, Qwen3.6 and Qwen3.8 checkpoints all use qwen3_5 / qwen3_5_moe. Their
# blocks also fit two ranks; at the 256 cap that costs nothing, although the
# planner does not split Qwen oQh models.
QWEN = Scheme(_QWEN_ROLES, tensor_parallel=True, group_scales=True)
QWEN4_EXP = Scheme(_QWEN4_ROLES, tensor_parallel=False, group_scales=True)
GLM5_NEXT = Scheme(_GLM5_NEXT_ROLES, tensor_parallel=True, group_scales=True)
DEEPSEEK_V41 = Scheme(_V41_ROLES, tensor_parallel=True, max_level=4)
HY_V4 = Scheme(_HY_V4_ROLES, tensor_parallel=False, group_scales=True)
ERNIE5_5 = Scheme(_ERNIE5_5_ROLES, tensor_parallel=False, max_level=4)
INKLING2 = Scheme(_INKLING2_ROLES, tensor_parallel=False, interleaved_gate_up=True)
LING33 = _Ling33Scheme(_ROUTED_ROLES, tensor_parallel=False, writer_available=False)
_SCHEMES = {
    "deepseek_v41": DEEPSEEK_V41,
    "ernie5_5_moe": ERNIE5_5,
    "flint": Scheme(_ROUTED_ROLES, tensor_parallel=False, group_scales=True),
    "hy_v4_vl": HY_V4,
    "hy_v4_flash": HY_V4,
    "inkling2_loop": INKLING2,
    "lfm3": Scheme(_LFM3_ROLES, tensor_parallel=False, group_scales=True),
    "mistral_large5": Scheme(
        _MISTRAL_LARGE5_ROLES, tensor_parallel=False, max_level=3.5, gated_experts=False
    ),
    "muse_glimmer": Scheme(
        _MUSE_GLIMMER_ROLES, tensor_parallel=False, group_scales=True
    ),
    "qwen3_5": QWEN,
    "qwen3_5_moe": QWEN,
    "qwen4_exp": QWEN4_EXP,
    "qwen4_moe": QWEN4_EXP,
    "glm5_next": GLM5_NEXT,
}


def scheme_for(config: dict) -> Scheme | None:
    if config.get("model_type") == LING_VL_MODEL_TYPE:
        if not is_ling_dspark_target(config):
            return None
        text = config["text_config"]
        if (
            not text.get("use_bias")
            and text.get("first_k_dense_replace") == _LING33_LAYERS.start
            and text.get("hidden_size") == _LING33_HIDDEN
            and text.get("moe_intermediate_size") == _LING33_INTER
            and text.get("num_experts") == _LING33_EXPERTS
            and text.get("num_experts_per_tok") == 8
        ):
            return LING33
        return None
    text = config.get("text_config") or {}
    for model_type in (config.get("model_type"), text.get("model_type")):
        name = str(model_type or "").replace("-", "_").removesuffix("_text")
        if name in _SCHEMES:
            return _SCHEMES[name]
    return None


def supports(config: dict) -> bool:
    """Whether oQ can write and the native loader can read this model's oQh."""
    scheme = scheme_for(config)
    return (
        scheme is not None
        and scheme.writer_available
        and config.get("model_type") in fmt.TRELLIS_TYPES
    )


# Tie order among targets of the same width: down projections first measured best
# on Qwen3.5-9B, then the mixers, then gate / up.
_REINVEST_RANK = {
    "down_proj": 0,
    "gate_proj": 2,
    "up_proj": 2,
    "w2": 0,
    "w1": 2,
    "w3": 2,
}
_BITS_LADDER = (2, 3, 4, 5, 6, 8)


def _reinvest_rank(path: str) -> int:
    return _REINVEST_RANK.get(path.rsplit(".", 1)[-1], 1)


def _affine_bytes(shape: tuple, spec: dict) -> int:
    n = 1
    for d in shape:
        n *= d
    rows = n // shape[-1]
    groups = shape[-1] // int(spec["group_size"])
    scale = 4 if spec.get("mode", "affine") == "affine" else 1
    return (n * int(spec["bits"]) + 7) // 8 + rows * groups * scale


def _partner(path: str, bits: dict) -> str | None:
    for a, b in (
        ("gate_proj", "up_proj"),
        ("up_proj", "gate_proj"),
        ("w1", "w3"),
        ("w3", "w1"),
    ):
        if path.endswith(a):
            other = path[: -len(a)] + b
            return other if other in bits else None
    return None


def reinvest(
    named_shapes: dict,
    planned: dict,
    layer_scores: dict,
    group_size: int | None = None,
    routed_scores: dict | None = None,
) -> dict[str, int]:
    """{path: bits} of the oQh targets within the bytes of their affine plan.

    planned: {path: {"bits", "group_size"}} the main pass would write.
    group_size: the rotated weights' group size, None for row scales.
    At equal width rotated weights round coarser than the affine plan, so the
    bytes their smaller scales free must buy bits where the error is largest:
    the narrowest target gets one more bit first (water-filling), ties broken
    by _REINVEST_RANK, then the most sensitive layer. Gate and up of one MLP at
    the same width rise together, so they still fuse into one projection.
    """
    bits = {p: int(v["bits"]) for p, v in planned.items()}

    def cost(path: str, width: int) -> int:
        return price(named_shapes[path], width, group_size)

    slack = sum(
        _affine_bytes(named_shapes[p], v) - cost(p, bits[p]) for p, v in planned.items()
    )

    def key(path: str) -> tuple:
        layer = int(_split(path).group("idx"))
        score = _layer_score(path, layer, layer_scores, routed_scores)
        return (bits[path], _reinvest_rank(path), -score, layer, path)

    heap = [key(p) for p in bits]
    heapq.heapify(heap)
    while heap:
        entry = heapq.heappop(heap)
        p = entry[-1]
        if entry[0] != bits[p]:
            continue  # Raised with its partner since this entry was pushed.
        wider = next((b for b in _BITS_LADDER if b > bits[p]), None)
        if wider is None:
            continue
        partner = _partner(p, bits)
        group = (p, partner) if partner and bits[partner] == bits[p] else (p,)
        delta = sum(cost(q, wider) - cost(q, bits[q]) for q in group)
        if delta > slack:
            continue
        slack -= delta
        for q in group:
            bits[q] = wider
            heapq.heappush(heap, key(q))
    return bits


def price(shape: tuple, bits: int, group_size: int | None = None) -> int:
    """Serialized bytes of a target at ``bits``: codes, scales and signs.

    Row scales take one bf16 per row; group scales a bf16 scale and bias per group.
    """
    n = 1
    for d in shape:
        n *= d
    rows = n // shape[-1]
    scales = 2 * rows if group_size is None else 4 * rows * (shape[-1] // group_size)
    return (n * bits + 7) // 8 + scales + 2 * shape[-1]


_TRELLIS_RATE = {code: spec["W"] * 32 / codes.TILE_VALUES for code, spec in codes.SPEC.items()}
TRELLIS_LADDER = tuple(sorted(_TRELLIS_RATE, key=_TRELLIS_RATE.get))
_ROUTED_UNIT = re.compile(
    r"^(?P<pre>.+\.(?:switch_mlp|experts))\.(?P<proj>(?:gate|up|down)_proj|w13|w[123])$"
)
_PROJ = {"gate_proj": "gate", "up_proj": "up", "down_proj": "down", "w1": "gate"}
_PROJ.update({"w3": "up", "w2": "down", "gate": "gate", "up": "up", "down": "down"})
_PROJ.update({"w13": "gate_up"})
_SHARED_UNIT = re.compile(r"^(?P<pre>.+\.shared_expert)\.(?P<proj>gate|up|down)_proj$")
_SHARED_EXPERTS = re.compile(
    r"^(?P<pre>.+\.shared_experts)\.(?:(?:gate|up|down)_proj|w[123])$"
)
_DENSE_PAIR = re.compile(r"^(?P<pre>.+\.(?:mlp|ffn))\.(?P<proj>gate|up)_proj$")
_FEED_FORWARD_PAIR = re.compile(r"^(?P<pre>.+\.feed_forward)\.w[13]$")


def _numel(shape) -> int:
    n = 1
    for d in shape:
        n *= d
    return n


def trellis_fits(shape) -> bool:
    """Whether the dense trellis kernels take a ``[..., N, K]`` matrix."""
    k = shape[-1]
    return shape[-2] % 128 == 0 and k % 128 == 0 and (k % 512 == 0 or k < 2560)


def _layer_score(path: str, layer: int, scores: dict, routed_scores) -> float:
    if routed_scores and expert_projection(path) is not None:
        scores = routed_scores
    return float(scores.get(str(layer), 0.0))


def expert_projection(path: str) -> tuple[str, str] | None:
    """(experts module path, gate | up | down) of a routed expert target, else None."""
    m = _ROUTED_UNIT.match(path)
    return None if m is None else (m["pre"], _PROJ[m["proj"]])


def whole_units(paths, gated: bool = True) -> set[str]:
    """The paths left once expert units with a projection missing are dropped.

    Format version 2 stores an expert stack's gate and up (a non-gated expert's
    ``w1``) as one tensor next to its down projection, so a routed or shared
    expert is a target whole or not at all. A ``shared_expert`` runs in one
    launch with its block's routed experts, so it is a target only with them.
    """
    found: dict[str, set] = {}
    for path in paths:
        m = _ROUTED_UNIT.match(path) or _SHARED_UNIT.match(path)
        if m:
            found.setdefault(m["pre"], set()).add(_PROJ[m["proj"]])
    units = ({"gate", "up", "down"}, {"gate_up", "down"}) if gated else ({"gate", "down"},)
    whole = {pre for pre, kinds in found.items() if kinds in units}
    whole -= {
        pre
        for pre in whole
        if pre.endswith(".shared_expert")
        and pre.removesuffix(".shared_expert") + ".switch_mlp" not in whole
    }
    return {
        p
        for p in paths
        if (m := _ROUTED_UNIT.match(p) or _SHARED_UNIT.match(p)) is None
        or m["pre"] in whole
    }


def trellis_bytes(shape, code: str, shared_isign: bool) -> int:
    """Serialized bytes of a trellis matrix or expert stack: words, scales, signs."""
    *lead, n, k = shape
    e = _numel(lead)
    packed = e * n * k * codes.SPEC[code]["W"] * 4 // codes.TILE_VALUES
    return packed + e * (4 * n + n // 8) + (k // 8 if shared_isign else e * k // 8)


def trellis_outputs(members: dict) -> list[tuple[str, tuple, bool]]:
    """(path, shape, shared input signs) of the trellis tensors one unit writes.

    Routed and shared experts store gate and up as one ``gate_up_proj``.
    """
    paths = sorted(members)
    m = _ROUTED_UNIT.match(paths[0]) or _SHARED_UNIT.match(paths[0])
    if m is None:
        return [(p, tuple(members[p]), True) for p in paths]
    by = {
        _PROJ[(_ROUTED_UNIT.match(p) or _SHARED_UNIT.match(p))["proj"]]: p
        for p in paths
    }
    if "gate_up" in by:
        gate_up = tuple(members[by["gate_up"]])
    else:
        gate = tuple(members[by["gate"]])
        gate_up = (*gate[:-2], (2 if "up" in by else 1) * gate[-2], gate[-1])
    base = m["pre"]
    routed = _ROUTED_UNIT.match(paths[0]) is not None
    return [
        (f"{base}.gate_up_proj", gate_up, True),
        (f"{base}.down_proj", tuple(members[by["down"]]), not routed),
    ]


def _unit_of(path: str) -> str:
    for rx, suffix in (
        (_ROUTED_UNIT, ""),
        (_SHARED_UNIT, ""),
        (_SHARED_EXPERTS, ""),
        (_DENSE_PAIR, ".gate_up"),
        (_FEED_FORWARD_PAIR, ".gate_up"),
    ):
        m = rx.match(path)
        if m:
            return m["pre"] + suffix
    return path


def _trellis_group(path: str) -> str:
    if _ROUTED_UNIT.match(path):
        return "routed"
    if ".shared_expert" in path:
        return "shared"
    if re.search(r"\.(?:mlp|ffn|feed_forward)\.", path):
        return "mlp"
    return "attn"


def trellis_plan(
    bits: dict,
    shapes: dict,
    sensitivity: dict,
    group_size: int | None = None,
    routed_scores: dict | None = None,
) -> dict:
    """oQh trellis codes for the planned widths, at the bytes those widths price to.

    Returns ``{"tensors": {path: spec}, "groups": {group: accounting}}``. A spec
    is ``{"kind": "trellis", "code"}``. Units share one code: a layer's routed
    experts, its shared expert's gate, up and down (they fold into the routed
    launches), a dense MLP's gate and up, every other target alone. A unit
    starts at the widest code at or below its mean width, so an 8-bit target
    starts at the top code. Each group
    (routed, shared, attention, MLP) is budgeted at ``price`` of its widths; over
    budget, the widest, then least sensitive unit steps down one code, and the
    slack buys steps in ``reinvest`` order. What a group cannot spend or absorb
    moves to the group with the most trellis weights, fitted last.
    """
    if not bits:
        return {"tensors": {}, "groups": {}}
    units: dict[str, dict] = {}
    tensors: dict[str, dict] = {}
    groups: dict[str, dict] = {}
    for path, width in bits.items():
        shape = tuple(shapes[path])
        group = groups.setdefault(_trellis_group(path), {"budget": 0, "units": set()})
        group["budget"] += price(shape, width, group_size)
        units.setdefault(_unit_of(path), {})[path] = shape
        group["units"].add(_unit_of(path))

    def cost(key: str, code: str) -> int:
        return sum(
            trellis_bytes(s, code, sh) for _, s, sh in trellis_outputs(units[key])
        )

    def order(key: str, code: str) -> tuple:
        m = _LAYER.search(key)
        layer = int(m.group("idx")) if m else -1
        rank = min(_reinvest_rank(p) for p in units[key])
        score = _layer_score(next(iter(units[key])), layer, sensitivity, routed_scores)
        return (_TRELLIS_RATE[code], rank, -score, layer, key)

    code_of = {}
    for key, members in units.items():
        mean = sum(_numel(s) * bits[p] for p, s in members.items()) / sum(
            _numel(s) for s in members.values()
        )
        code_of[key] = max(
            (c for c in TRELLIS_LADDER if _TRELLIS_RATE[c] <= mean + 1e-9),
            key=lambda c: _TRELLIS_RATE[c],
            default=TRELLIS_LADDER[0],
        )

    def fit(group: dict) -> int:
        keys = sorted(group["units"])
        slack = group["budget"] + group["transfer"]
        slack -= sum(cost(k, code_of[k]) for k in keys)
        while slack < 0:
            lower = [k for k in keys if code_of[k] != TRELLIS_LADDER[0]]
            if not lower:
                break
            k = max(lower, key=lambda k: order(k, code_of[k]))
            down = TRELLIS_LADDER[TRELLIS_LADDER.index(code_of[k]) - 1]
            slack += cost(k, code_of[k]) - cost(k, down)
            code_of[k] = down
        heap = [order(k, code_of[k]) for k in keys]
        heapq.heapify(heap)
        while heap:
            entry = heapq.heappop(heap)
            k = entry[-1]
            if entry[0] != _TRELLIS_RATE[code_of[k]]:
                continue
            i = TRELLIS_LADDER.index(code_of[k])
            if i + 1 == len(TRELLIS_LADDER):
                continue
            delta = cost(k, TRELLIS_LADDER[i + 1]) - cost(k, code_of[k])
            if delta > slack:
                continue
            slack -= delta
            code_of[k] = TRELLIS_LADDER[i + 1]
            heapq.heappush(heap, order(k, code_of[k]))
        return slack

    weights = {
        name: sum(_numel(s) for k in g["units"] for s in units[k].values())
        for name, g in groups.items()
    }
    sink = max(weights, key=weights.get)
    for g in groups.values():
        g["transfer"] = 0
    for name, g in groups.items():
        if name != sink:
            groups[sink]["transfer"] += fit(g)
    if fit(groups[sink]) < 0:
        raise ValueError(
            "oQh trellis codes exceed the planned bytes at the lowest code"
        )
    for key, members in units.items():
        for path in members:
            tensors[path] = {"kind": "trellis", "code": code_of[key]}
    report = {}
    for name, g in groups.items():
        spent = sum(cost(k, code_of[k]) for k in g["units"])
        report[name] = {"budget": g["budget"], "bytes": spent, "units": len(g["units"])}
    return {"tensors": tensors, "groups": report}


def ling33_bank_codes(rate: float, bank_rates: dict[int, float] | None = None) -> dict[int, str]:
    """Resolve one trellis code per bank; partial overrides inherit the default."""
    code_for_rate = {rate: code for code, rate in _TRELLIS_RATE.items()}

    def code(value, label):
        if type(value) not in (int, float) or value not in code_for_rate:
            rates = ", ".join(f"{r:g}" for r in sorted(code_for_rate))
            raise ValueError(f"unsupported Ling oQh rate {value!r} for {label}; expected one of {rates}")
        return code_for_rate[value]

    default = code(rate, "the default")
    result = dict.fromkeys(_LING33_LAYERS, default)
    if bank_rates is not None:
        if not isinstance(bank_rates, dict):
            raise ValueError("Ling oQh bank rates must map routed layer integers to rates")
        for layer, val in bank_rates.items():
            if type(layer) is not int or layer not in result:
                raise ValueError(f"invalid Ling oQh bank layer {layer!r}; expected 4–71")
            result[layer] = code(val, f"bank layer {layer}")
    return result


def ling33_plan(config: dict, shapes: dict[str, tuple[int, ...]], *,
                rate: float = 3, bank_rates: dict[int, float] | None = None) -> dict:
    """Plan Ling 3.3's routed trellis banks from canonical source shapes.

    The routed budget is the required payload reservation, not an affine oQ
    level. This does not admit a writer or validate the source tensor values.
    """
    if (
        scheme_for(config) is not LING33
        or fmt.is_oqh_config(config)
        or "quantization" in config
    ):
        raise ValueError("expected a Ling 3.3 Flash source config")
    return _ling33_plan(shapes, ling33_bank_codes(rate, bank_rates))


def _ling33_plan(shapes, selected):
    banks: dict[int, dict] = {}
    tensors = {}
    for path, expected in _LING33_SHAPES.items():
        actual = shapes.get(path)
        if actual != expected:
            raise ValueError(f"{path}: expected source shape {expected}, got {actual}")
        layer = int(_split(path).group("idx"))
        banks.setdefault(layer, {})[path] = expected
        tensors[path] = {"kind": "trellis", "code": selected[layer]}
    size = sum(
        trellis_bytes(shape, selected[layer], shared)
        for layer, bank in banks.items()
        for _, shape, shared in trellis_outputs(bank)
    )
    return {
        "tensors": tensors,
        "groups": {"routed": {"budget": size, "bytes": size, "units": len(banks)}},
    }


def ling33_t3_plan(config: dict, shapes: dict[str, tuple[int, ...]]) -> dict:
    """The original fixed t3 recipe, with no per-bank overrides."""
    return ling33_plan(config, shapes, rate=3)


def affine_blocks(
    plan: dict,
    shapes: dict,
    sensitivity: dict,
    affine: dict,
    routed_scores: dict | None = None,
) -> list[str]:
    """Targets that leave a trellis plan for their ``affine`` spec, a block at a time.

    The bytes the plan's groups leave unspent buy blocks (one layer's attention,
    deltanet or MLP targets): the mixers first, then the MLP blocks of the most
    sensitive layers. Only blocks whose targets all sit at the top code qualify,
    and a block moves whole, so every fused launch keeps one format.
    """
    tensors = plan["tensors"]
    left = sum(g["budget"] - g["bytes"] for g in plan["groups"].values())
    top = TRELLIS_LADDER[-1]
    blocks: dict[tuple, list[str]] = {}
    for path in tensors:
        m = _split(path)
        mlp = _trellis_group(path) != "attn"
        kind = m.group("rest").split(".")[0]
        blocks.setdefault((mlp, int(m.group("idx")), kind), []).append(path)

    def order(key: tuple) -> tuple:
        mlp, layer, kind = key
        score = _layer_score(blocks[key][0], layer, sensitivity, routed_scores)
        return (mlp, -score, layer, kind)

    moved = []
    for key in sorted(blocks, key=order):
        members = blocks[key]
        if any(tensors[p]["code"] != top for p in members):
            continue
        units: dict[str, dict] = {}
        for p in members:
            units.setdefault(_unit_of(p), {})[p] = shapes[p]
        trellis = sum(
            trellis_bytes(s, top, sh)
            for u in units.values()
            for _, s, sh in trellis_outputs(u)
        )
        cost = sum(_affine_bytes(shapes[p], affine[p]) for p in members) - trellis
        if cost > left:
            continue
        left -= cost
        moved += members
    return moved
