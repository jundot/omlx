# SPDX-License-Identifier: Apache-2.0
"""MTP rollback support for mlx-lm cache classes.

Two pieces:

1. ``rollback_state`` slot on ``ArraysCache`` (PR 990): GatedDeltaNet
   snapshots ``(conv_state, ssm_state)`` after the confirmed prefix of an
   MTP draft+verify forward, then restores it when the draft is rejected.

2. A verify-block undo log on ``RotatingKVCache`` / ``BatchRotatingKVCache``
   (the mlx-lm classes and mlx-vlm's own copies):
   a rotated rotating cache is not trimmable (the slot of the evicted token
   has been overwritten), so an MTP draft rejection could not discard the
   rejected positions exactly and phantom tokens progressively corrupted
   output (hit on DeepSeek-V4-Flash, sliding_window=128). A multi-token verify
   update takes the
   ``_update_concat`` path, which only rebinds ``keys``/``values`` (no
   in-place setitem), so stashing the pre-update attribute references plus
   the update's inputs gives an exact undo. ``trim(rejected)`` then restores
   the snapshot and replays the confirmed/accepted prefix. Stashing is armed
   only around MTP-managed backbone forwards (``batch_generator._call_backbone``)
   so non-MTP flows keep stock trim semantics. The batch classes also take
   one count per row (``trim_rows``), for rows that accept different prefixes
   of one shared verify block.
"""

from __future__ import annotations

import logging
import sys
import threading

try:
    from mlx_vlm.models import cache as vlm_cache
except ImportError:  # Cluster ranks can run without mlx-vlm.
    vlm_cache = None

from .packed_rows import SlidingBank

logger = logging.getLogger(__name__)

# Invariant: a banked cache holds none of these, so an outside read restores them.
_BANKED_FIELDS = ("keys", "values", "left_padding", "_idx", "_offset", "rotated")

# Thread-local so concurrent engine steps of other models never see the
# flag armed by an MTP verify forward running on a different engine thread.
_UNDO_ARMED = threading.local()


def set_undo_armed(flag: bool) -> None:
    """Arm/disarm the rotating-cache undo stash (MTP backbone forwards only)."""
    _UNDO_ARMED.value = bool(flag)


def _is_undo_armed() -> bool:
    # Resolve the flag through sys.modules: the wrapped methods live on
    # foreign (mlx-lm) classes and outlive this module object if it is ever
    # re-imported (e.g. tests that patch.dict sys.modules), so a closure
    # over this instance's _UNDO_ARMED could go stale.
    mod = sys.modules.get(__name__)
    armed = getattr(mod, "_UNDO_ARMED", None) if mod is not None else None
    if armed is None:
        armed = _UNDO_ARMED
    return getattr(armed, "value", False)


def _is_decode_consistent_armed() -> bool:
    try:
        from omlx.patches.deepseek_v4.decode_consistency import is_armed

        return is_armed()
    except Exception:
        return False


def stage_functional_rotating_update(
    self, keys, values, *, decode_consistent=True
) -> None:
    """Stage undo for a rotating-cache update that only rebinds arrays.

    DeepSeek's decode-consistent verify builds its physical-ring snapshots
    from the pre-update cache and then rebinds the cache to the final one.
    The old array wrappers are never mutated, so retaining their references
    is sufficient and avoids the defensive full-cache copy used for setitem.
    Non-decode-consistent callers replay the accepted rows as one concat.
    """
    if not _is_undo_armed():
        self._mtp_undo = None
        return
    fields = ("keys", "values", "offset", "_idx")
    fields += tuple(
        field
        for field in ("_offset", "rotated", "left_padding")
        if hasattr(self, field)
    )
    snap = {field: getattr(self, field) for field in fields}
    self._mtp_undo = (snap, keys, values, decode_consistent)


def _wrap_rotating(cls, fields, grow_in_place=False, per_row=False) -> None:
    """Wrap update_and_fetch / is_trimmable / trim with the MTP undo log."""
    if getattr(cls, "_omlx_mtp_undo_attached", False):
        return

    import mlx.core as mx

    orig_update = cls.update_and_fetch
    orig_is_trimmable = cls.is_trimmable
    orig_trim = cls.trim

    def write_block_in_place(self, keys, values):
        self._mtp_undo = None
        need = self.offset + keys.shape[2]
        have = self.keys.shape[2]
        if need > have:
            rows = min(self.max_size, -(-need // self.step) * self.step) - have
            batch, heads = keys.shape[:2]
            self.keys = mx.concatenate(
                [self.keys, mx.zeros((batch, heads, rows, keys.shape[3]), keys.dtype)],
                axis=2,
            )
            self.values = mx.concatenate(
                [
                    self.values,
                    mx.zeros((batch, heads, rows, values.shape[3]), values.dtype),
                ],
                axis=2,
            )
        return self._update_in_place(keys, values)

    def update_and_fetch(self, keys, values):
        # DSpark's decode-consistent verify advances the cache with several
        # M=1 updates; a depth-k Lightning verify uses one update containing the
        # confirmed token plus every draft token (currently up to M=9 for
        # depth-8 drafting). Preserve one pre-block snapshot for both forms
        # so rejection can restore exactly. Undo is scoped by _call_backbone;
        # record every non-empty armed update instead of duplicating the
        # supported draft-depth limit here.
        steps = keys.shape[2]
        armed = _is_undo_armed()
        existing = getattr(self, "_mtp_undo", None)
        decode_consistent = steps == 1 or _is_decode_consistent_armed()
        if (
            grow_in_place
            and armed
            and not decode_consistent
            and self.keys is not None
            and self.offset + steps < self.max_size
        ):
            return write_block_in_place(self, keys, values)
        chained = decode_consistent and armed and existing is not None and existing[3]
        if chained:
            snap, old_keys, old_values, _ = existing
            self._mtp_undo = (
                snap,
                mx.concatenate([old_keys, keys], axis=2),
                mx.concatenate([old_values, values], axis=2),
                True,
            )
        elif armed and steps >= 1:
            snap = {}
            for f in fields:
                v = getattr(self, f)
                if isinstance(v, mx.array):
                    # Detach: += / setitem mutate the same wrapper object,
                    # so a plain reference would see the post-update value.
                    v = v + 0
                snap[f] = v
            self._mtp_undo = (snap, keys, values, decode_consistent)
        else:
            self._mtp_undo = None
        return orig_update(self, keys, values)

    def is_trimmable(self):
        if orig_is_trimmable(self):
            return True
        return getattr(self, "_mtp_undo", None) is not None

    def trim(self, n):
        if orig_is_trimmable(self):
            self._mtp_undo = None
            return orig_trim(self, n)
        undo = getattr(self, "_mtp_undo", None)
        self._mtp_undo = None
        if undo is None:
            return 0
        snap, keys, values, decode_consistent = undo
        k = keys.shape[2] - n
        if k < 0:
            return 0
        for f, v in snap.items():
            setattr(self, f, v)
        if k > 0:
            # A decode-consistent verify must also leave the committed cache
            # in the same physical ring layout as k ordinary M=1 updates.
            if decode_consistent:
                for idx in range(k):
                    orig_update(
                        self,
                        keys[..., idx : idx + 1, :],
                        values[..., idx : idx + 1, :],
                    )
            else:
                orig_update(self, keys[..., :k, :], values[..., :k, :])
            self._mtp_undo = None
        return n

    def trim_rows(self, counts):
        counts = [int(n) for n in counts]
        if len(set(counts)) == 1:
            return self.trim(counts[0])
        undo = self._mtp_undo
        if undo is None or undo[3]:
            return 0
        self._mtp_undo = None
        snap, keys, values, _ = undo
        keep = [keys.shape[2] - n for n in counts]
        longest = max(keep)
        for f, v in snap.items():
            setattr(self, f, v)
        orig_update(self, keys[..., :longest, :], values[..., :longest, :])
        # Invariant: left_padding masks a rolled tail, or the next update trims it.
        self._lengths = self.offset - mx.array([longest - k for k in keep])
        self.finalize()
        return max(counts)

    def open_rows(self, rows):
        bank = self.__dict__.get("_omlx_bank")
        if bank is None:
            self._temporal_order()
            padding = [max(0, pad) for pad in self.left_padding.tolist()]
            ends = [self._idx] * len(padding)
            bank = SlidingBank(self.keys, self.values, padding, ends, self.max_size)
            for field in _BANKED_FIELDS:
                del self.__dict__[field]
            self._omlx_bank = bank
        bank.reserve(rows)
        return tuple(bank.starts), tuple(bank.ends)

    def append_rows(self, keys, values, layout):
        return self._omlx_bank.append(keys, values, layout)

    def commit_rows(self, kept):
        self._omlx_bank.commit(kept)
        self.offset = self.offset + mx.array(kept, dtype=self.offset.dtype)

    def restore_banked_field(self, name):
        bank = self.__dict__.get("_omlx_bank")
        if bank is None or name not in _BANKED_FIELDS:
            raise AttributeError(name)
        del self.__dict__["_omlx_bank"]
        self.keys, self.values, padding = bank.aligned()
        self.left_padding = mx.array(padding)
        self._idx = int(self.keys.shape[2])
        self._offset = max(self._idx, *self.offset.tolist())
        self.rotated = False
        return self.__dict__[name]

    cls.update_and_fetch = update_and_fetch
    cls.is_trimmable = is_trimmable
    cls.trim = trim
    if per_row:
        cls.open_rows = open_rows
        cls.append_rows = append_rows
        cls.commit_rows = commit_rows
        cls.__getattr__ = restore_banked_field
        cls.trim_rows = trim_rows
        cls._omlx_mtp_batch_rollback_cache = True
    cls._mtp_undo = None
    cls._omlx_mtp_undo_attached = True


def _fix_wrapped_mask(cls) -> None:
    if getattr(cls, "_omlx_wrapped_mask_fixed", False):
        return
    original = cls.make_mask

    def make_mask(self, length, window_size=None, return_array=False):
        # mlx-lm: make_mask reads _idx as the window length, not as a ring cursor.
        cursor = self._idx
        if length > 1 and self.rotated:
            self._idx = self.keys.shape[2]
        try:
            return original(self, length, window_size, return_array)
        finally:
            self._idx = cursor

    cls.make_mask = make_mask
    cls._omlx_wrapped_mask_fixed = True


def _attach_rotating_undo() -> bool:
    try:
        from mlx_lm.models.cache import BatchRotatingKVCache, RotatingKVCache
    except ImportError:
        logger.debug("mlx_lm.models.cache not importable; skipping rotating undo")
        return False

    _wrap_rotating(
        RotatingKVCache, ("keys", "values", "offset", "_idx"), grow_in_place=True
    )
    _wrap_rotating(
        BatchRotatingKVCache,
        ("keys", "values", "offset", "_offset", "_idx", "rotated", "left_padding"),
        per_row=True,
    )
    _fix_wrapped_mask(BatchRotatingKVCache)
    if vlm_cache is None:
        return True
    # mlx-vlm's own rotating caches (Gemma 4 sliding layers) share the
    # layout; their stock trim leaves rejected rows in a full window.
    _wrap_rotating(
        vlm_cache.RotatingKVCache,
        ("keys", "values", "offset", "_idx"),
        grow_in_place=True,
    )
    _wrap_rotating(
        vlm_cache.BatchRotatingKVCache,
        ("keys", "values", "offset", "_offset", "_idx", "rotated", "left_padding"),
        per_row=True,
    )
    _fix_wrapped_mask(vlm_cache.BatchRotatingKVCache)
    return True


def apply() -> bool:
    """Attach ``rollback_state = None`` to ``ArraysCache`` (idempotent).

    Idempotency is checked against the live class attribute, not a
    module-level flag — keeps the patch consistent with the rest of
    mlx_lm_mtp after the #1388 self-healing refactor.
    """
    try:
        from mlx_lm.models.cache import ArraysCache
    except ImportError:
        logger.debug("mlx_lm.models.cache not importable; skipping rollback_state")
        return False

    _attach_rotating_undo()

    if hasattr(ArraysCache, "_omlx_rollback_attached"):
        return True

    if hasattr(ArraysCache, "rollback_state"):
        # Upstream may have added it natively (e.g. once PR 990 lands).
        ArraysCache._omlx_rollback_attached = "upstream"
        return True

    ArraysCache.rollback_state = None
    ArraysCache._omlx_rollback_attached = "patch"
    return True
