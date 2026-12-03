# SPDX-License-Identifier: Apache-2.0
"""Recurrent-depth schedule for Looped-Qwen3.8 Flash-Next.

A port of ``LoopedQwen4ExpSchedule`` from splash PR #921
(``runtime/model/LoopedQwen4Exp.hpp``): it maps each logical *application*
(a model-layer visit in execution order) to its weight layer and pass, and
decides, per application, where the workspace entry runs, where the previous
stream state (m_prev) and the contrastive-exit reference are saved, and where
the (ungated) coda LoRAs apply. This is the spine the forward (Slice C host)
iterates; it is pure integer arithmetic, so it is proven here before any layer
code is touched.

The three spans are, per the PR header:
  prelude [0, core_start)   run once (PLE lives here)
  core    [core_start, core_end)  run num_passes times
  coda    [core_end, 48)    run once; the first coda_lora_layers take LoRA
"""

from __future__ import annotations

from dataclasses import dataclass

from .loader import LoopConfig

# Qwen4ExpLayout constants (runtime/model/Qwen4Exp.hpp).
WEIGHT_LAYERS = 48
FULL_ATTENTION_PERIOD = 4
PLE_LAYER = 1
MAX_PASSES = 8


def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(value, high))


class LoopSchedule:
    """The application<->(weight layer, pass) map for a looped qwen4 forward.

    Constructed from a validated :class:`LoopConfig`; ``core_start`` /
    ``core_end`` are the *weight-layer* span that repeats. ``T=1`` reduces to
    the plain 48-layer forward (no extra applications), which is the on/off
    acceptance criterion.
    """

    def __init__(self, config: LoopConfig) -> None:
        self.config = config
        self.num_passes = config.num_passes
        self.core_start = config.core_start
        self.core_end = config.core_end
        self.core_count = config.core_end - config.core_start
        self.extra_passes = self.num_passes - 1 if self.num_passes > 1 else 0
        self.applications = WEIGHT_LAYERS + self.extra_passes * self.core_count
        self._core_span = self.num_passes * self.core_count
        self.resolved_ref_pass = self._resolved_ref_pass()

    def _resolved_ref_pass(self) -> int:
        """1-indexed contrastive-exit reference pass, ``"prev"`` -> ``T-1``.

        Mirrors ``resolvedRefPass`` (clamped to ``[1, T-1]``); the checkpoint
        spells it as ``loop_cd_ref`` rather than a number, where "prev" is the
        second-to-last stream state ``s_{T-2}``.
        """
        if self.num_passes < 2:
            return 0
        ref = self.num_passes - 1 if self.config.loop_cd_ref in ("prev", "", None) else int(self.config.loop_cd_ref)
        return _clamp(ref, 1, self.num_passes - 1)

    def valid(self) -> bool:
        """Whether the config yields a schedule the engine can run: passes in
        ``1..8``, the core span aligned to full-attention boundaries so a pass
        restarts on a block edge, and PLE kept in the prelude."""
        return (
            1 <= self.num_passes <= MAX_PASSES
            and self.core_start > PLE_LAYER
            and self.core_start < self.core_end
            and self.core_end < WEIGHT_LAYERS
            and self.core_start % FULL_ATTENTION_PERIOD == 0
            and self.core_end % FULL_ATTENTION_PERIOD == 0
        )

    def weight_layer(self, app: int) -> int:
        """The weight layer applied at application ``app`` (repeats in core)."""
        if app < self.core_start:
            return app
        if app < self.core_start + self._core_span:
            return self.core_start + (app - self.core_start) % self.core_count
        return self.core_end + (app - self.core_start - self._core_span)

    def is_prelude(self, app: int) -> bool:
        return app < self.core_start

    def is_core(self, app: int) -> bool:
        return self.core_start <= app < self.core_start + self._core_span

    def is_coda(self, app: int) -> bool:
        return app >= self.core_start + self._core_span

    def pass_index(self, app: int) -> int:
        """0-indexed pass within the core (0..T-1); 0 outside the core."""
        if not self.is_core(app):
            return 0
        return (app - self.core_start) // self.core_count

    def core_index(self, app: int) -> int:
        """0-indexed offset within the core span [0, core_count)."""
        return (app - self.core_start) % self.core_count

    def uses_core_adapter(self, app: int) -> bool:
        """Every core application after the first pass mixes and adapts.

        ``usesCoreAdapter`` gates the cross-pass mixer and the LoRA slice, and the
        reference applies it at *every* core layer of those passes, selecting the
        mixer and LoRA slot by :meth:`core_index`.
        """
        return self.is_core(app) and self.pass_index(app) > 0

    def saves_anchor(self, app: int) -> bool:
        """The application whose output is the workspace anchor (last prelude)."""
        return self.num_passes > 1 and app + 1 == self.core_start

    def runs_workspace_entry(self, app: int) -> bool:
        """WorkspaceEntry runs once per pass, at that pass's first core layer."""
        return self.is_core(app) and self.pass_index(app) > 0 and self.core_index(app) == 0

    def saves_m_prev(self, app: int) -> bool:
        """Save the stream state to feed the next pass's cross-pass mixer: the
        last core layer of every pass except the final one."""
        return (
            self.num_passes > 1
            and self.is_core(app)
            and self.core_index(app) + 1 == self.core_count
            and self.pass_index(app) + 1 < self.num_passes
        )

    def saves_cd_ref(self, app: int) -> bool:
        """Save the contrastive-exit reference stream (only when omega is set)."""
        if self.num_passes < 2 or self.config.loop_cd_omega == 0.0:
            return False
        ref_pass_zero = self.resolved_ref_pass - 1
        return (
            self.is_core(app)
            and self.core_index(app) + 1 == self.core_count
            and self.pass_index(app) == ref_pass_zero
        )

    def runs_loop_cd(self, app: int) -> bool:
        """Apply the contrastive exit at the last core layer of the final pass
        (only when omega is set; with ``omega=0`` this never runs)."""
        return (
            self.num_passes >= 2
            and self.config.loop_cd_omega != 0.0
            and self.is_core(app)
            and self.core_index(app) + 1 == self.core_count
            and self.pass_index(app) + 1 == self.num_passes
        )

    def coda_index(self, app: int) -> int | None:
        """The coda-LoRA index for an application in the first tail layers, or
        ``None`` (no coda LoRA — including every application when T=1)."""
        if self.num_passes <= 1 or not self.is_coda(app):
            return None
        idx = app - (self.core_start + self._core_span)
        return idx if idx < self.config.coda_lora_layers else None

    def gate_row_index(self, pass_index: int) -> int:
        """The stored per-pass gate/LoRA row for ``pass_index``.

        The checkpoint stores one row per repeated pass, and both the loader
        (``LoopedQwen4Exp.cpp:209-211``) and the runtime
        (``LoopedQwen4ExpTarget.cpp:265,467,473``) name it ``pass - 1``: the first
        repeated pass reads row 0.
        """
        return pass_index - 1

    def rem_index(self, pass_index: int) -> int:
        """The remaining-pass index used to gate a core visit.

        The reference loop (``LoopedQwen4Exp.cpp:210``) counts it down from
        ``numPasses - 1`` over the repeated passes 1 .. T-1, so the rows of one
        visit always sum to ``T-2`` with :meth:`gate_row_index`. Row-clamping
        stays in :func:`~.mapping.fold_b_eff`, mirroring ``clampSlot``.
        """
        return max(0, self.num_passes - 1 - pass_index)

    def visit(self, app: int) -> "Visit":
        """The full action set the host applies at application ``app``.

        This is the single contract between :mod:`schedule` and the forward host:
        one call gives every decision, so the host contains no schedule logic of
        its own to get wrong.
        """
        return Visit(
            app=app,
            weight_layer=self.weight_layer(app),
            pass_index=self.pass_index(app),
            core_index=self.core_index(app),
            use_adapter=self.uses_core_adapter(app),
            gate_row_index=self.gate_row_index(self.pass_index(app)),
            rem_index=self.rem_index(self.pass_index(app)),
            workspace_entry=self.runs_workspace_entry(app),
            saves_anchor=self.saves_anchor(app),
            saves_m_prev=self.saves_m_prev(app),
            runs_loop_cd=self.runs_loop_cd(app),
            saves_cd_ref=self.saves_cd_ref(app),
            coda_index=self.coda_index(app),
        )

    def plan(self) -> list["Visit"]:
        """The full ordered list of visits the host runs, ``applications`` long.

        T=1 gives ``[0..47]`` straight (the stock forward: every weight layer once,
        no adapter/workspace/loop_cd). T>1 repeats the core span and raises the
        boundary flags where the schedule says so. The host holds no schedule
        logic; it just iterates this plan.
        """
        return [self.visit(app) for app in range(self.applications)]

    def map_physical_to_final(self, physical_layer: int) -> int:
        """Remap a physical draft-tap layer to its final application index."""
        if physical_layer < self.core_start:
            return physical_layer
        return physical_layer + self.extra_passes * self.core_count


@dataclass(frozen=True)
class Visit:
    """Everything the host must decide for one application (layer visit).

    ``weight_layer`` is the (repeating) weight layer to run; ``core_index``
    selects the core step whose mixer and LoRA slot the adapter supplies for this
    application. The boolean flags say whether to fold+add the LoRA adapter, run
    the workspace entry, save the anchor / m_prev / contrastive reference, apply
    the contrastive exit, and ``coda_index`` is the ungated coda-LoRA slot or
    ``None``.
    """

    app: int
    weight_layer: int
    pass_index: int
    #: Offset within the core span, which selects the core step's mixer and LoRA.
    core_index: int
    use_adapter: bool
    #: The stored per-pass gate/LoRA row, ``pass_index - 1`` for a repeated pass.
    gate_row_index: int
    rem_index: int
    workspace_entry: bool
    saves_anchor: bool
    saves_m_prev: bool
    runs_loop_cd: bool
    saves_cd_ref: bool
    coda_index: int | None
