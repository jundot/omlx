# SPDX-License-Identifier: Apache-2.0
"""Given a fake qwen4_exp trunk, When the loop patch runs a plan over it, Then a
model without an adapter and a T=1 model are bit-identical to the stock trunk, a
T=2 plan whose gates, entry weights and LoRA inputs are zero is bit-identical to
that T=1 run, an adapter tensor reaches the stream only where its core step or
coda index applies, each pass has its own cache, and the router LoRA reaches the scores ahead of top-k. Pure MLX
against the vendored trunk with stub layers; no checkpoint, no GPU.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from omlx.patches.mlx_vlm_qwen4_exp_compat import apply_mlx_vlm_qwen4_exp_compat_patch

apply_mlx_vlm_qwen4_exp_compat_patch()

import mlx_vlm.models.qwen4_exp.language as lang  # noqa: E402  (needs the compat patch)

from omlx.patches.qwen4_loop.forward_patch import (  # noqa: E402
    apply_qwen4_loop_patch,
    attach_loop_adapter,
    detach_loop_adapter,
    is_forward_patch_applied,
    revert_qwen4_loop_patch,
)
from omlx.patches.qwen4_loop.loader import LoopConfig  # noqa: E402
from omlx.patches.qwen4_loop.lora_patch import (  # noqa: E402
    _add_slice,
    active_loras,
    applications_retired,
    apply_qwen4_lora_patch,
    check_slot_widths,
    clear_applications,
    is_lora_patch_applied,
    retire_application,
    select_application,
    slice_width,
)
from omlx.patches.qwen4_loop.materialize import (  # noqa: E402
    CodaLoRA,
    CoreLoRA,
    LoopAdapterWeights,
)
from omlx.patches.qwen4_loop.mapping import AdapterSpec  # noqa: E402
from omlx.patches.qwen4_loop.schedule import WEIGHT_LAYERS, LoopSchedule  # noqa: E402

WIDTH = 32
# The stock GDN packs key, key and value heads into one projection; in_proj_z is
# the gate of the value heads and the recurrence reduces them to that width.
KEY_DIM = 8
VALUE_DIM = WIDTH
PACK_WIDTH = 2 * KEY_DIM + VALUE_DIM
# The real trunk's full attention is gated: the value-head count sets how wide the
# attention is and q_proj holds half queries and half gate, so the projection that
# writes the mixer out reads a region wider than the stream it writes.
VALUE_HEADS = 2
VALUE_HEAD_DIM = 32
ATTENTION_DIM = VALUE_HEADS * VALUE_HEAD_DIM
RANK = 4
ALPHA = 8.0
INTERMEDIATE = 8
ROUTER_SLOTS = 4
CORE_START, CORE_END = 16, 20
CORE_COUNT = CORE_END - CORE_START
CODA_LORA_LAYERS = 2

# Every projection key a staged slot can carry, with the width of the region the
# reference lays its slice in: the output of the projection the LoRA rides on, the
# mixer's own output for the two that write it out.
GDN_WIDTHS = {
    "in_proj_qkv": PACK_WIDTH,
    "in_proj_z": VALUE_DIM,
    "in_proj_b": 2,
    "in_proj_a": 2,
    "out_proj": WIDTH,
}
ATTENTION_WIDTHS = {
    "q_proj": 2 * ATTENTION_DIM,
    "k_proj": WIDTH,
    "v_proj": WIDTH,
    "o_proj": WIDTH,
}
MOE_WIDTHS = {
    "gate": ROUTER_SLOTS,
    "gate_proj": INTERMEDIATE,
    "up_proj": INTERMEDIATE,
    "down_proj": WIDTH,
}
SLOT_WIDTHS = GDN_WIDTHS | MOE_WIDTHS
# The tensor a staged lora_a reads. Every pair but down_proj reads the stream, the
# two mixer-output pairs included: the reference reads their low-rank input from
# the same normalized stream the mixer itself was handed.
PROJECTION_INPUTS = {name: WIDTH for name in SLOT_WIDTHS}
PROJECTION_INPUTS["down_proj"] = INTERMEDIATE


def _zs(*shape) -> np.ndarray:
    return np.zeros(shape, dtype=np.float32)


def _ones(*shape) -> np.ndarray:
    return np.ones(shape, dtype=np.float32)


def _live(seed: int, *shape) -> np.ndarray:
    return _random(seed)(shape).astype(np.float32) * 0.1


def _random(seed: int):
    return np.random.default_rng(seed).standard_normal


def _gate_rows(passes: int) -> int:
    """The stored row count of a gate table: one row per repeated pass.

    The reference sizes its per-pass weights at ``extraPasses`` (``ref_LoopedQwen4Exp
    .cpp``), one entry for each pass after the unadapted first one, and both folds
    index a row by ``pass_index``. A longer table would only feed the last row to the
    passes beyond it, because ``clamp_slot`` caps an index at the stored height.
    """
    return max(passes - 1, 1)


# -- the fake trunk ------------------------------------------------------------


class FakeCache:
    """A cache that counts the saved-state reads and writes the loop performs."""

    def __init__(self) -> None:
        self._state = None
        self._meta = None
        self.reads = 0
        self.writes = 0

    @property
    def state(self):
        self.reads += 1
        return self._state

    @state.setter
    def state(self, value):
        self.writes += 1
        self._state = value

    @property
    def meta_state(self):
        return self._meta

    @meta_state.setter
    def meta_state(self, value):
        self._meta = value


class _Mix(nn.Module):
    """A GDN mixer with the five projections the adapter stages for one.

    The widths match ``Qwen3_5GatedDeltaNet``: ``in_proj_qkv`` holds the key, key
    and value heads, the recurrence reduces them to ``value_dim``, and ``in_proj_z``
    gates that state at the same width before ``out_proj`` reads it. The fake stands
    in for the convolution, the recurrence and the gated norm, which are the trunk's
    own math and carry no adapter tensor.
    """

    def __init__(self) -> None:
        super().__init__()
        self.in_proj_qkv = nn.Linear(WIDTH, PACK_WIDTH, bias=False)
        self.in_proj_z = nn.Linear(WIDTH, VALUE_DIM, bias=False)
        self.in_proj_b = nn.Linear(WIDTH, 2, bias=False)
        self.in_proj_a = nn.Linear(WIDTH, 2, bias=False)
        self.out_proj = nn.Linear(VALUE_DIM, WIDTH, bias=False)

    def __call__(self, x, mask=None, cache=None):
        packed = self.in_proj_qkv(x)
        self.in_proj_b(x)
        self.in_proj_a(x)
        state = packed[..., KEY_DIM * 2 :] * mx.sigmoid(self.in_proj_z(x))
        return self.out_proj(state)


class _Att(nn.Module):
    """Full attention as the trunk shapes it: half of ``q_proj`` holds the queries
    of each head and half its gate, the gate scales those queries, and ``o_proj``
    writes the mixer's result out to the stream."""

    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.Linear(WIDTH, 2 * ATTENTION_DIM, bias=False)
        self.k_proj = nn.Linear(WIDTH, WIDTH, bias=False)
        self.v_proj = nn.Linear(WIDTH, WIDTH, bias=False)
        self.o_proj = nn.Linear(ATTENTION_DIM, WIDTH, bias=False)

    def __call__(self, x, mask=None, cache=None, position_ids=None, target_verify=False):
        q_gate = self.q_proj(x)
        self.k_proj(x)
        self.v_proj(x)
        # Queries and gate interleave per head, as the trunk's split of q_proj does.
        packed = q_gate.reshape(q_gate.shape[:-1] + (VALUE_HEADS, 2 * VALUE_HEAD_DIM))
        queries, gate = mx.split(packed, 2, axis=-1)
        return self.o_proj((queries * mx.sigmoid(gate)).flatten(start_axis=-2))


class _Expert(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(WIDTH, INTERMEDIATE, bias=False)
        self.up_proj = nn.Linear(WIDTH, INTERMEDIATE, bias=False)
        self.down_proj = nn.Linear(INTERMEDIATE, WIDTH, bias=False)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class _SwitchGlu(nn.Module):
    """Routed experts shaped like SwitchGLU, recording the ids it was handed."""

    def __init__(self, num_experts: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(WIDTH, WIDTH, bias=False)
        self.up_proj = nn.Linear(WIDTH, WIDTH, bias=False)
        self.num_experts = num_experts
        self.selected = None

    def __call__(self, x, inds):
        self.selected = np.array(inds)
        mixed = nn.silu(self.gate_proj(x)) * self.up_proj(x)
        rows = mx.stack([mixed] * self.num_experts, axis=-2)
        return mx.take_along_axis(rows, mx.expand_dims(inds, axis=-1), axis=-2)


class _MoE(nn.Module):
    """The stock MoE block shape: routed slots only, separate shared gate."""

    def __init__(self) -> None:
        super().__init__()
        self.gate = nn.Linear(WIDTH, ROUTER_SLOTS, bias=False)
        self.top_k = 2
        self.norm_topk_prob = False
        self.switch_mlp = _SwitchGlu(ROUTER_SLOTS)
        self.shared_expert = _Expert()
        self.shared_expert_gate = nn.Linear(WIDTH, 1, bias=False)

    def _shared_expert_scale(self, x):
        return mx.sigmoid(self.shared_expert_gate(x))

    def __call__(self, x):
        gates = mx.softmax(self.gate(x), axis=-1, precise=True)
        return self._route(x, gates)

    def _route(self, x, gates):
        inds = mx.stop_gradient(mx.argpartition(gates, kth=-self.top_k, axis=-1)[..., -self.top_k :])
        scores = mx.take_along_axis(gates, inds, axis=-1)
        y = (self.switch_mlp(x, inds) * scores[..., None]).sum(axis=-2)
        return y + self._shared_expert_scale(x) * self.shared_expert(x)


class _HC(nn.Module):
    """Qwen4ExpGatedResidual with one stream: mixed == residual == written.

    The injection gate is the trunk's learned ``2 * sigmoid(w(normed) / hc)``, so
    the stream keeps its magnitude across layers instead of decaying to noise.
    """

    def __init__(self, combine: bool) -> None:
        super().__init__()
        self.combine = combine
        self.norm = nn.RMSNorm(WIDTH)
        self.projection = nn.Linear(WIDTH, WIDTH, bias=False)
        if combine:
            self.block_inject_weight = nn.Linear(WIDTH, 1, bias=False)

    def __call__(self, hyper_input, target_verify=False, write=None):
        if write is not None:
            bias, gate = write
            hyper_input = hyper_input + bias * gate
        if self.combine:
            injection_weights = 2 * mx.sigmoid(self.block_inject_weight(hyper_input))
            return self.projection(self.norm(hyper_input)), hyper_input, injection_weights
        return self.projection(hyper_input)


class _Layer(nn.Module):
    def __init__(self, index: int) -> None:
        super().__init__()
        # Layer 3 is the fake full-attention layer, so the fake cache list never
        # meets a window cache that needs a shaped mask.
        self.is_linear = (index + 1) % 4 != 0
        if self.is_linear:
            self.linear_attn = _Mix()
        else:
            self.self_attn = _Att()
        self.mlp = _MoE()
        self.attn_hyper_connection = _HC(True)
        self.mlp_hyper_connection = _HC(True)

    def __call__(
        self,
        hidden_states,
        input_ids,
        mask,
        cache,
        position_ids,
        gdn_sink=None,
        target_verify=False,
        write=None,
        defer_write=False,
    ):
        mixed, hyper_input, stream_weights = self.attn_hyper_connection(
            hidden_states, target_verify=target_verify, write=write
        )
        branch = (
            self.linear_attn(mixed, cache=cache)
            if self.is_linear
            else self.self_attn(mixed, cache=cache)
        )
        out, _, _ = self.mlp_hyper_connection(
            self.mlp(mixed),
            target_verify=target_verify,
            write=(branch, stream_weights),
        )
        if defer_write:
            return out, branch, stream_weights
        return out


STOCK_TRUNK = copy.copy(lang.Qwen4ExpModel)





def _make_model(trunk_class=None) -> nn.Module:
    model = nn.Module()
    model.args = SimpleNamespace(hc_count=1)
    model.layers = [_Layer(index) for index in range(WEIGHT_LAYERS)]
    model.embed_tokens = nn.Embedding(16, WIDTH)
    model.hyper_connection_mixer = _HC(combine=False)
    model.ssm_idx = 0
    model.fa_idx = 3
    model._omlx_mtp_prime_host = None
    model.__class__ = trunk_class or lang.Qwen4ExpModel
    return model


def _wrap(layer: nn.Module) -> nn.Module:
    apply_qwen4_lora_patch(SimpleNamespace(layers=[layer]))
    return layer


# -- the staged adapter --------------------------------------------------------


def _config(passes: int, omega: float = 0.0) -> LoopConfig:
    return LoopConfig(
        core_start=CORE_START,
        core_end=CORE_END,
        num_passes=passes,
        coda_lora_layers=CODA_LORA_LAYERS,
        lora_rank=RANK,
        lora_alpha=ALPHA,
        lora_moe_router=True,
        loop_cd_omega=omega,
    )


def _slot(widths: dict, factory) -> dict:
    return {name: factory(name, out) for name, out in widths.items()}


def _core_loras(seed: int, gate_rows: int = CORE_COUNT) -> dict:
    """A linear layer's core slot; zero ``lora_a`` adds nothing until asked."""
    random = _random(seed)

    def pair(name: str, out: int) -> CoreLoRA:
        return CoreLoRA(
            lora_a=_zs(RANK, PROJECTION_INPUTS[name]),
            lora_b=random((out, RANK)).astype(np.float32) * 0.1,
            pass_delta=_zs(gate_rows, RANK),
            rem_delta=_zs(gate_rows, RANK),
        )

    return _slot(SLOT_WIDTHS, pair)


def _coda_loras(seed: int) -> dict:
    random = _random(seed)

    def pair(name: str, out: int) -> CodaLoRA:
        return CodaLoRA(
            lora_a=_zs(RANK, PROJECTION_INPUTS[name]),
            b_eff=random((out, RANK)).astype(np.float32) * 0.1,
        )

    return _slot(SLOT_WIDTHS, pair)


def _adapter(config: LoopConfig) -> LoopAdapterWeights:
    """A staged adapter whose entry, mixer and LoRA contributions are all zero."""
    adapter = LoopAdapterWeights(config, AdapterSpec.__new__(AdapterSpec))
    passes = config.num_passes
    rows = _gate_rows(passes)
    adapter.workspace = {
        # A zero norm weight would zero s_hat and the concatenation whatever the
        # entry projections hold, so both are staged as normalizing weights.
        "norm_s.weight": _ones(WIDTH),
        "norm_a.weight": _ones(WIDTH),
        "entry_a": _zs(RANK, 2 * WIDTH),
        "entry_b": _zs(WIDTH, RANK),
        "g_state_base": _zs(WIDTH),
        "g_state_pass": _zs(passes, WIDTH),
        "g_state_rem": _zs(passes, WIDTH),
        "g_mix_base": _zs(WIDTH),
        "g_mix_pass": _zs(passes, WIDTH),
        "g_mix_rem": _zs(passes, WIDTH),
        # The stored gate tables hold every row the reference can index, so the
        # clamped-index path is out of the picture here.
    }
    for step in range(CORE_COUNT):
        adapter.mixers[step] = {
            # A zero mixer norm weight would zero delta whatever mix_a and mix_b
            # hold, so it is staged as a normalizing weight.
            "norm.weight": _ones(WIDTH),
            "mix_a": _live(21 + step, RANK, WIDTH),
            "mix_b": _live(41 + step, WIDTH, RANK),
            "delta_kappa": _zs(WIDTH),
            "dkappa_pass": _zs(rows, WIDTH),
            "dkappa_rem": _zs(rows, WIDTH),
            "gamma": _zs(WIDTH),
            "gamma_pass": _zs(rows, WIDTH),
            "gamma_rem": _zs(rows, WIDTH),
        }
        adapter.core_loras[step] = _core_loras(11 + step, rows)
    for coda_index in range(config.coda_lora_layers):
        adapter.coda_loras[coda_index] = _coda_loras(31 + coda_index)
    return adapter


def _install(model, passes: int) -> LoopAdapterWeights:
    config = _config(passes)
    adapter = _adapter(config)
    attach_loop_adapter(model, config, LoopSchedule(config), adapter)
    apply_qwen4_lora_patch(model)
    return adapter


def _run(model, inputs, passes: int, adapter: LoopAdapterWeights | None = None):
    """Run ``model`` with a T=``passes`` plan, on a staged adapter or a fresh one.

    Reachability tests re-stage tensors on the adapter they published, so they pass
    the same one in again; a fresh adapter would replace what they wrote.
    """
    caches = [FakeCache() for _ in range(LoopSchedule(_config(passes)).applications)]
    if adapter is None:
        adapter = _install(model, passes)
    return model(inputs, cache=caches), caches, adapter


def _write(shape) -> np.ndarray:
    return np.ones(shape, dtype=np.float32) * 0.5


def _gated_row(rows: np.ndarray, row: int) -> np.ndarray:
    out = rows.copy()
    out[row] += 1.0
    return out


def _write_lora(
    slot: dict,
    key: str,
    lora_a: np.ndarray | None = None,
    rem_row: int | None = None,
    pass_row: int | None = None,
) -> None:
    """Re-stage one pair with a live ``lora_a`` and/or a gated delta row."""
    pair = slot[key]
    slot[key] = CoreLoRA(
        lora_a=_write((RANK, PROJECTION_INPUTS[key])) if lora_a is None else lora_a,
        lora_b=pair.lora_b,
        pass_delta=pair.pass_delta if pass_row is None else _gated_row(pair.pass_delta, pass_row),
        rem_delta=pair.rem_delta if rem_row is None else _gated_row(pair.rem_delta, rem_row),
    )


def _write_gate(rows: np.ndarray, row: int, value: float = 1.0) -> np.ndarray:
    out = rows.copy()
    out[row] += value
    return out


def _write_coda(slot: dict, key: str, b_eff: np.ndarray) -> None:
    pair = slot[key]
    slot[key] = CodaLoRA(
        lora_a=pair.lora_a, b_eff=pair.b_eff + b_eff
    )


@pytest.fixture(scope="module", autouse=True)
def _trunk_environment():
    """Run the trunk with the fused write and eager dispatch off, no masks."""
    writes = lang.hc_fused.write_enabled
    eager = lang._EAGER_DISPATCH
    fa_mask = lang._create_qwen3_5_attention_mask
    ssm_mask = lang.q35_language._create_qwen3_5_ssm_mask
    lang.hc_fused.write_enabled = lambda: False
    lang._EAGER_DISPATCH = False
    lang._create_qwen3_5_attention_mask = lambda hidden_states, cache: None
    lang.q35_language._create_qwen3_5_ssm_mask = lambda hidden_states, cache: None
    assert apply_qwen4_loop_patch() is True
    yield
    lang.hc_fused.write_enabled = writes
    lang._EAGER_DISPATCH = eager
    lang._create_qwen3_5_attention_mask = fa_mask
    lang.q35_language._create_qwen3_5_ssm_mask = ssm_mask
    clear_applications()
    assert revert_qwen4_loop_patch() is True


@pytest.fixture(autouse=True)
def _no_published_slot():
    """A published slot is global state, so no test inherits one from another."""
    clear_applications()
    yield
    clear_applications()


@pytest.fixture
def model():
    mx.random.seed(7)
    made = _make_model()
    yield made
    detach_loop_adapter(made)


@pytest.fixture
def twin():
    """A second trunk whose seeded weights match ``model``'s."""
    mx.random.seed(7)
    made = _make_model()
    yield made
    detach_loop_adapter(made)


@pytest.fixture
def inputs():
    return mx.array([[1, 2, 3]])


# -- the diversion stays inert without an adapter ------------------------------


def test_the_second_patch_call_reports_nothing_to_do():
    assert is_forward_patch_applied() is True
    assert apply_qwen4_loop_patch() is False


def test_a_model_without_an_adapter_matches_the_stock_trunk_bit_for_bit(model, twin, inputs):
    twin.__class__ = STOCK_TRUNK
    stock_call = STOCK_TRUNK.__call__
    assert model(inputs, cache=[FakeCache() for _ in model.layers]).tolist() == stock_call(
        twin, inputs, cache=[FakeCache() for _ in twin.layers]
    ).tolist()


def test_a_t1_plan_matches_the_stock_trunk_bit_for_bit(model, twin, inputs):
    twin.__class__ = STOCK_TRUNK
    stock_call = STOCK_TRUNK.__call__
    expected = stock_call(twin, inputs, cache=[FakeCache() for _ in twin.layers]).tolist()
    caches = [FakeCache() for _ in model.layers]
    _install(model, 1)
    assert model(inputs, cache=caches).tolist() == expected
    # The stock plan never touches a cache's saved state.
    assert [cache.reads for cache in caches] == [0] * WEIGHT_LAYERS


# -- the repeated pass ---------------------------------------------------------


def test_a_second_pass_with_zero_adapter_weights_repeats_the_first(model, inputs):
    plain = _run(model, inputs, 1)[0].tolist()
    assert _run(model, inputs, 2)[0].tolist() == plain


def _live_mixer(adapter: LoopAdapterWeights, step: int) -> None:
    """Give one core step a mixer that contributes as soon as the pass runs it."""
    mixer = adapter.mixers[step]
    mixer["mix_a"] = _write((RANK, WIDTH))
    mixer["mix_b"] = _write((WIDTH, RANK))
    mixer["gamma"] = mixer["gamma"] + 1.0


def test_the_mixer_of_every_core_step_of_a_repeated_pass_reaches_the_stream(
    model, inputs
):
    plain = _run(model, inputs, 1)[0].tolist()
    # usesCoreAdapter runs a mixer at every core layer of a repeated pass, each core
    # step with its own mixer and its own gates, so every step reaches the stream.
    for step in range(CORE_COUNT):
        _, _, adapter = _run(model, inputs, 2)
        _live_mixer(adapter, step)
        assert _run(model, inputs, 2, adapter)[0].tolist() != plain, f"step {step}"


def test_a_live_mixer_gate_reaches_the_stream(model, inputs):
    plain = _run(model, inputs, 1)[0].tolist()
    # out = h * (1 + dk) + gamma * delta(h, m_prev), so a live gate carries the mixer
    # whether or not its low-rank projections hold anything. A repeated pass reads
    # the gate row of its own pass, and the last stored row is the last such pass.
    for step in range(CORE_COUNT):
        _, _, adapter = _run(model, inputs, 4)
        mixer = adapter.mixers[step]
        mixer["gamma_pass"] = _write_gate(mixer["gamma_pass"], _gate_rows(4) - 1)
        assert _run(model, inputs, 4, adapter)[0].tolist() != plain, f"step {step}"


# Core steps on a GDN layer; every 4th core step carries self_attn instead, so it
# has no GDN slot to write.
GDN_CORE_STEPS = [step for step in range(CORE_COUNT) if _Layer(CORE_START + step).is_linear]


def test_every_gdn_core_step_of_a_repeated_pass_applies_its_own_lora(model, inputs):
    plain = _run(model, inputs, 1)[0].tolist()
    # T=2 runs the core span twice, so each core step is applied once adapted; the
    # core step on a full-attention layer has no GDN slot to publish.
    for step in range(CORE_COUNT):
        _, _, adapter = _run(model, inputs, 2)
        _write_lora(adapter.core_loras[step], "in_proj_qkv")
        reaches = _run(model, inputs, 2, adapter)[0].tolist() != plain
        assert reaches == (step in GDN_CORE_STEPS), f"step {step}"


def test_the_remaining_gate_rows_run_backwards_from_the_last_pass():
    schedule = LoopSchedule(_config(4))
    assert [schedule.rem_index(pass_index) for pass_index in range(4)] == [3, 2, 1, 0]


def test_each_repeated_pass_reads_the_gate_row_its_pair_folds(model, inputs):
    plain = _run(model, inputs, 1)[0].tolist()
    # Pass p folds pass_delta[p], and a three-pass plan stores one row per repeated
    # pass, so every stored row belongs to the pass that reads it. Which of them a
    # pass reads is not visible here: the fold scales the delta along its rank axis,
    # and in this stream every core reader sees an identical scaling.
    rows = _gate_rows(3)
    assert rows == 2
    for pass_index in range(1, 3):
        _, _, adapter = _run(model, inputs, 3)
        for step in GDN_CORE_STEPS:
            _write_lora(adapter.core_loras[step], "in_proj_qkv", pass_row=pass_index - 1)
        assert _run(model, inputs, 3, adapter)[0].tolist() != plain, f"pass {pass_index}"


def _stage_entry(adapter: LoopAdapterWeights, gate_row: int) -> None:
    adapter.workspace["entry_a"] = _write((RANK, 2 * WIDTH))
    adapter.workspace["entry_b"] = _write((WIDTH, RANK))
    adapter.workspace["g_mix_pass"] = _write_gate(adapter.workspace["g_mix_pass"], gate_row)


def test_the_workspace_entry_of_a_repeated_pass_reaches_the_stream(model, inputs):
    plain = _run(model, inputs, 1)[0].tolist()
    # Only g_mix gates the entry's low-rank contribution, so a live entry projection
    # reaches the stream exactly when a repeated pass reads that gate row.
    _, _, adapter = _run(model, inputs, 2)
    _stage_entry(adapter, 0)
    assert _run(model, inputs, 2, adapter)[0].tolist() != plain


def test_given_two_workspace_rows_when_only_one_pass_repeats_then_row_one_is_unused(
    model, inputs
):
    plain = _run(model, inputs, 1)[0].tolist()
    _, _, adapter = _run(model, inputs, 2)
    _stage_entry(adapter, 1)
    assert _run(model, inputs, 2, adapter)[0].tolist() == plain


def test_given_a_live_adapter_when_writes_are_deferred_then_the_output_matches_eager_writes(
    model, inputs, monkeypatch
):
    mix = _HC.__call__

    def layer(self, h, tokens, mask, cache, position_ids, *, write, defer_write, **kwargs):
        if write is not None:
            h = lang._hc_write(h, *write)
        branch = h * 0.125
        gate = mx.ones((*h.shape[:-1], 1))
        if defer_write:
            return h, branch, gate
        return lang._hc_write(h, branch, gate)

    def mixer(self, h, *, target_verify=False, write=None):
        if write is None:
            return mix(self, h, target_verify=target_verify)
        residual = lang._hc_write(h, *write)
        return mix(self, residual, target_verify=target_verify), residual

    monkeypatch.setattr(_Layer, "__call__", layer)
    monkeypatch.setattr(_HC, "__call__", mixer)
    adapter = _install(model, 2)
    _stage_entry(adapter, 0)
    eager = _run(model, inputs, 2, adapter)[0].tolist()
    monkeypatch.setattr(lang.hc_fused, "write_enabled", lambda: True)
    assert _run(model, inputs, 2, adapter)[0].tolist() == eager


# -- cache isolation between passes --------------------------------------------


def test_given_two_passes_when_verify_rejects_a_token_then_each_pass_keeps_its_own_prefix(
    model, inputs, monkeypatch
):
    from mlx_vlm.speculative.cache_state import start_speculative_cache

    apply = _Layer.__call__
    pass_inputs = iter((1, 10, 100, 1000))

    def record(self, h, tokens, mask, cache, position_ids, **kwargs):
        if self is model.layers[CORE_START]:
            seed = next(pass_inputs)
            values = mx.cumsum(tokens * seed, axis=1)
            if cache[1] is not None:
                values = values + cache[1][:, None]
            cache.record_speculative_states(1, values[:, :-1], values[:, -1])
            cache[1] = values[:, -1]
        return apply(self, h, tokens, mask, cache, position_ids, **kwargs)

    monkeypatch.setattr(_Layer, "__call__", record)
    _install(model, 2)
    language_model = SimpleNamespace(model=model, layers=model.layers)
    cache = lang.LanguageModel.make_cache(language_model)
    model(inputs[:, :1], cache=cache)
    transaction = start_speculative_cache(cache, 2)
    model(inputs[:, 1:], cache=cache)
    transaction.commit(1)

    early = cache[WEIGHT_LAYERS]
    final = cache[CORE_START]
    assert (early[1].tolist(), final[1].tolist()) == ([201], [2010])


# -- the published LoRA slot ---------------------------------------------------


def _pair(
    seed: int, out: int = WIDTH, in_dims: int = WIDTH, gate_rows: int = CORE_COUNT
) -> CoreLoRA:
    random = _random(seed)
    return CoreLoRA(
        lora_a=random((RANK, in_dims)).astype(np.float32) * 0.2,
        lora_b=random((out, RANK)).astype(np.float32) * 0.2,
        pass_delta=random((gate_rows, RANK)).astype(np.float32) * 0.1,
        rem_delta=random((gate_rows, RANK)).astype(np.float32) * 0.1,
    )


def test_a_projection_gains_the_fold_of_its_own_pair():
    layer = _wrap(_Layer(17))
    pair = _pair(5, out=PACK_WIDTH, gate_rows=4)
    select_application(layer, {"in_proj_qkv": pair}, ALPHA, pass_index=2, rem_index=1)
    x = mx.array(_random(9)((1, 3, WIDTH)).astype(np.float32))
    projection = layer.linear_attn.in_proj_qkv
    with applications_retired():
        plain = np.array(projection(x), dtype=np.float32)
    b_eff = pair.b_eff(ALPHA, 2, 1).astype(np.float64)
    expected = plain + (
        (np.array(x, dtype=np.float64) @ pair.lora_a.astype(np.float64).T) @ b_eff.T
    ).astype(np.float32)
    assert np.allclose(np.array(projection(x), dtype=np.float32), expected, rtol=1e-5, atol=1e-6)


def test_an_unselected_projection_of_the_same_layer_runs_stock():
    layer = _wrap(_Layer(17))
    select_application(layer, {"in_proj_qkv": _pair(5, out=PACK_WIDTH)}, ALPHA, 1, 1)
    x = mx.array(_random(12)((1, 3, WIDTH)).astype(np.float32))
    projection = layer.linear_attn.in_proj_z
    with applications_retired():
        plain = projection(x).tolist()
    assert projection(x).tolist() == plain


def test_retiring_an_application_returns_its_projections_to_stock():
    layer = _wrap(_Layer(17))
    select_application(layer, {"in_proj_qkv": _pair(5, out=PACK_WIDTH)}, ALPHA, 1, 1)
    x = mx.array(_random(13)((1, 3, WIDTH)).astype(np.float32))
    projection = layer.linear_attn.in_proj_qkv
    with applications_retired():
        plain = projection(x).tolist()
    assert projection(x).tolist() != plain
    retire_application(layer)
    assert projection(x).tolist() == plain
    assert active_loras(projection) is None


def test_a_slot_published_for_one_layer_reaches_no_other():
    first, second = _wrap(_Layer(17)), _wrap(_Layer(21))
    select_application(first, {"in_proj_qkv": _pair(5, out=PACK_WIDTH)}, ALPHA, 1, 1)
    x = mx.array(_random(14)((1, 3, WIDTH)).astype(np.float32))
    other = second.linear_attn.in_proj_qkv
    adapted = other(x).tolist()
    with applications_retired():
        assert other(x).tolist() == adapted
    clear_applications()


def test_the_shared_expert_gains_the_slice_of_its_own_projection():
    layer = _wrap(_Layer(17))
    pair = _pair(15, out=8)
    select_application(layer, {"gate_proj": pair}, ALPHA, 1, 1)
    x = mx.array(_random(16)((1, 3, WIDTH)).astype(np.float32))
    expert = layer.mlp.shared_expert
    with applications_retired():
        plain = np.array(expert(x), dtype=np.float32)
        gate = np.array(expert.gate_proj(x), dtype=np.float32)
    b_eff = (pair.lora_b * (ALPHA / RANK) * (1.0 + pair.pass_delta[1] + pair.rem_delta[1])).astype(
        np.float64
    )
    delta = np.array(
        mx.array(
            (np.array(x, dtype=np.float64) @ pair.lora_a.astype(np.float64).T) @ b_eff.T
        ).astype(mx.float32),
        dtype=np.float32,
    )
    # The slice lands on gate_proj, so the expert's own swiglu sees it from there.
    expected = np.array(
        expert.down_proj(nn.silu(mx.array(gate + delta)) * expert.up_proj(x)),
        dtype=np.float32,
    )
    assert np.allclose(np.array(expert(x), dtype=np.float32), expected, rtol=1e-4, atol=1e-5)
    assert expected.tolist() != plain.tolist()


def test_a_pair_reports_its_slice_width():
    pair = CoreLoRA(
        lora_a=_zs(RANK, WIDTH),
        lora_b=np.ones((WIDTH, RANK), dtype=np.float32),
        pass_delta=_zs(CORE_COUNT, RANK),
        rem_delta=_zs(CORE_COUNT, RANK),
    )
    coda = CodaLoRA(
        lora_a=_zs(RANK, WIDTH),
        b_eff=np.ones((8, RANK), dtype=np.float32),
    )
    assert slice_width(pair) == WIDTH
    assert slice_width(coda) == 8


def _core_pair_of(width: int) -> CoreLoRA:
    return CoreLoRA(
        lora_a=_zs(RANK, WIDTH),
        lora_b=np.ones((width, RANK), dtype=np.float32),
        pass_delta=_zs(CORE_COUNT, RANK),
        rem_delta=_zs(CORE_COUNT, RANK),
    )


def test_a_full_slot_for_a_linear_layer_is_accepted():
    slot = {
        name: _core_pair_of(width) for name, width in (GDN_WIDTHS | MOE_WIDTHS).items()
    }
    check_slot_widths(_Layer(17), slot)


def test_a_full_slot_for_an_attention_layer_is_accepted():
    slot = {
        name: _core_pair_of(width)
        for name, width in (ATTENTION_WIDTHS | MOE_WIDTHS).items()
    }
    check_slot_widths(_Layer(19), slot)


def test_a_gdn_output_pair_is_measured_against_the_stream():
    # The reference lays this slice in the stream out_proj writes, so a pair as
    # wide as the packed heads feeding the mixer is refused.
    with pytest.raises(ValueError, match=f"{PACK_WIDTH}.*{WIDTH}"):
        check_slot_widths(_Layer(17), {"out_proj": _core_pair_of(PACK_WIDTH)})
    check_slot_widths(_Layer(17), {"out_proj": _core_pair_of(WIDTH)})


def test_an_attention_output_pair_is_measured_against_the_stream():
    # Same for o_proj, whose input is the wider gated attention.
    with pytest.raises(ValueError, match=f"{ATTENTION_DIM}.*{WIDTH}"):
        check_slot_widths(_Layer(19), {"o_proj": _core_pair_of(ATTENTION_DIM)})
    check_slot_widths(_Layer(19), {"o_proj": _core_pair_of(WIDTH)})


def test_a_slot_the_layer_has_no_projection_for_is_refused():
    with pytest.raises(ValueError, match="shared_gate"):
        check_slot_widths(_Layer(17), {"shared_gate": _core_pair_of(1)})
    # An attention layer has no GDN projections to adapt.
    with pytest.raises(ValueError, match="in_proj_qkv"):
        check_slot_widths(_Layer(19), {"in_proj_qkv": _core_pair_of(PACK_WIDTH)})


def test_wrapping_a_model_twice_wraps_no_layer_again(model):
    assert apply_qwen4_lora_patch(model) == WEIGHT_LAYERS
    assert apply_qwen4_lora_patch(model) == 0
    assert is_lora_patch_applied(model) is True


def test_an_empty_slot_leaves_the_layer_on_the_stock_path(model):
    apply_qwen4_lora_patch(model)
    mixer = model.layers[0].linear_attn
    select_application(model.layers[0], {}, ALPHA, 0, 0)
    assert active_loras(mixer) is None


# -- the router LoRA reaches the scores ----------------------------------------


def _adjusted_scores(mlp, x) -> mx.array:
    """The router scores with the published slot's fold, recomputed by hand."""
    selected = active_loras(mlp)
    pair = selected.projections[ROUTER_KEY]
    with applications_retired():
        scores = mlp.gate(x)
    return _add_slice(scores, x, pair.lora_a, selected.b_eff(ROUTER_KEY))


def _selected_experts(mlp, x) -> np.ndarray:
    """The routed ids the block selected, as its switch received them.

    The block runs with its slot published so the gate emits adjusted scores.
    """
    mlp(x)
    return mlp.switch_mlp.selected


ROUTER_KEY = "gate"


def test_the_router_delta_decides_which_experts_the_block_selects():
    layer = _wrap(_Layer(17))
    mlp = layer.mlp
    pair = _pair(21, out=ROUTER_SLOTS)
    x = mx.array(_random(22)((1, 3, WIDTH)).astype(np.float32) * 2.0)
    chosen: set = set()
    for scale in (0.5, 1.0, 2.0, 4.0):
        pair = CoreLoRA(
            lora_a=pair.lora_a * scale,
            lora_b=pair.lora_b,
            pass_delta=pair.pass_delta,
            rem_delta=pair.rem_delta,
        )
        select_application(layer, {ROUTER_KEY: pair}, ALPHA, 1, 2)
        gates = mx.softmax(_adjusted_scores(mlp, x), axis=-1, precise=True)
        expected = np.sort(
            np.array(mx.argpartition(gates, kth=-mlp.top_k, axis=-1)[..., -mlp.top_k :]), axis=-1
        )
        selected = np.sort(_selected_experts(mlp, x), axis=-1)
        assert selected.tolist() == expected.tolist()
        chosen.update(selected.reshape(-1).tolist())
        clear_applications()
    # The delta moved the block over more than one expert pair, so the top-k came
    # from the adjusted scores and not from the plain router.
    assert len(chosen) > 2


def test_a_block_without_a_router_slot_selects_as_the_stock_block():
    layer = _wrap(_Layer(17))
    x = mx.array(_random(25)((1, 3, WIDTH)).astype(np.float32))
    stock = _selected_experts(layer.mlp, x).tolist()
    plain = layer.mlp(x).tolist()
    select_application(layer, {"gate_proj": _pair(26, out=8)}, ALPHA, 1, 1)
    assert _selected_experts(layer.mlp, x).tolist() == stock
    clear_applications()
    assert layer.mlp(x).tolist() == plain


def test_given_router_and_shared_expert_loras_when_routing_then_both_deltas_apply():
    layer = _wrap(_Layer(17))
    mlp = layer.mlp
    x = mx.array(_random(26)((1, 3, WIDTH)).astype(np.float32))
    router = _pair(27, out=ROUTER_SLOTS)
    shared = _pair(28, out=INTERMEDIATE)
    select_application(layer, {ROUTER_KEY: router, "gate_proj": shared}, ALPHA, 1, 1)

    selected = active_loras(mlp)
    expert = mlp.shared_expert
    scores = _adjusted_scores(mlp, x)
    with applications_retired():
        gates = mx.softmax(scores, axis=-1, precise=True)
        routed_and_plain_shared = mlp._route(x, gates)
        gate = _add_slice(expert.gate_proj(x), x, shared.lora_a, selected.b_eff("gate_proj"))
        adapted_shared = expert.down_proj(nn.silu(gate) * expert.up_proj(x))
        expected = routed_and_plain_shared + mlp._shared_expert_scale(x) * (
            adapted_shared - expert(x)
        )
    np.testing.assert_allclose(np.array(mlp(x)), np.array(expected), rtol=1e-5, atol=1e-6)
    with applications_retired():
        verify_scores = lang._VERIFIER._linear(mlp.gate, x)
    expected_scores = _add_slice(verify_scores, x, router.lora_a, selected.b_eff(ROUTER_KEY))
    np.testing.assert_array_equal(
        np.array(lang._VERIFIER._linear(mlp.gate, x)), np.array(expected_scores)
    )


def test_a_router_slot_wider_than_the_gate_is_refused():
    layer = _wrap(_Layer(17))
    x = mx.array(_random(27)((1, 3, WIDTH)).astype(np.float32))
    select_application(layer, {"gate": _core_pair_of(8)}, ALPHA, 1, 1)
    with pytest.raises(ValueError, match="8 wide but mlp.gate emits 4"):
        layer.mlp(x)
    clear_applications()


# -- the coda slot -------------------------------------------------------------


def test_a_coda_slot_reaches_only_the_coda_layers_it_was_staged_for(model, inputs):
    plain = _run(model, inputs, 1)[0].tolist()
    # A coda slot is ungated, so its own weight layer is the only reader it has.
    for coda_index in range(CODA_LORA_LAYERS):
        _, _, adapter = _run(model, inputs, 2)
        width = GDN_WIDTHS["in_proj_qkv"]
        adapter.coda_loras[coda_index]["in_proj_qkv"] = CodaLoRA(
            lora_a=_write((RANK, WIDTH)), b_eff=_write((width, RANK))
        )
        assert _run(model, inputs, 2, adapter)[0].tolist() != plain, f"coda {coda_index}"
    # The schedule hands a coda slot to the first coda layers only, so a layer
    # beyond that index runs with no published slot at all.
    plan = LoopSchedule(_config(2)).plan()
    coda_indices = {visit.coda_index for visit in plan if visit.coda_index is not None}
    assert coda_indices == set(range(CODA_LORA_LAYERS))
