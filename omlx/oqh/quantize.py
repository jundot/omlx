# SPDX-License-Identifier: Apache-2.0
# Portions Copyright 2026 Morrowmake (https://github.com/Morrowmake/fitq), adapted for oMLX.
# Licensed under the Apache License, Version 2.0. Rounding recipe from FITQ fitq/convert/rounding.py and trellis.py; batched jobs and planner Grams are new.
"""oQh trellis rounding: block LDLQ around the tile search, many matrices at once.

A job is one matrix or a stack of experts ``[E, N, K]`` with the Gram of its
input (one per expert for experts). The weight is rotated into the stored
basis (signed Hadamard blocks of ``rot_in`` inputs and 128 outputs), each row
takes the fp16 RMS of its rotated values as its scale, and the 16-column
blocks are rounded in order: a block is searched as 16 x 16 tiles, and its
error feeds the later columns through the upper factor ``U`` of the damped
inverse Gram (``H^-1 = U^T U``, lazy windows of 128 columns). The Engine
searches the current block of every pending job of one code in the same
launches.
"""

from __future__ import annotations

import functools
from concurrent.futures import ThreadPoolExecutor

import mlx.core as mx
import numpy as np

from ..custom_kernels.trellis import codes, encode
from . import format as fmt

ROT_OUT = 128
_LAZY = 128
_DAMP = 0.01
_POOL = ThreadPoolExecutor(8)
_NEAR_ZERO_TILE = np.random.default_rng(0).standard_normal((1, 64, 4)) * 1e-4


def rot_in_for(k: int) -> int:
    """The input rotation block of a matrix with ``k`` inputs."""
    return min(k & -k, 4096)


def packed_shapes(shape, code, shared_isign):
    """Shape of each serialized part for a stack ``[E, N, K]``."""
    e, n, k = shape
    rot = rot_in_for(k)
    isign = (k // rot, rot // 32)
    return {
        "tq_words": (e, n, codes.SPEC[code]["W"] * k // codes.TILE_VALUES),
        "tq_rscale": (e, n),
        "tq_osign": (e, n // ROT_OUT, ROT_OUT // 32),
        "tq_isign": isign if shared_isign else (e, *isign),
    }


def negative_signs(key: str, n: int) -> np.ndarray:
    """The rotation signs of ``key`` as a mask of the negative ones."""
    return fmt.make_signs(key, n) < 0


def pack_signs(neg: np.ndarray, block: int) -> np.ndarray:
    """``[n]`` negative mask -> uint32 bits ``[n / block, block / 32]``, bit set for -1."""
    bits = np.packbits(neg.astype(np.uint8), bitorder="little").view("<u4")
    return np.ascontiguousarray(bits.reshape(-1, block // 32))


def _rotate(w: mx.array, neg: np.ndarray, block: int) -> mx.array:
    sign = mx.array(np.where(neg, -1.0, 1.0).astype(np.float32))
    shape = w.shape
    y = (w * sign).reshape(*shape[:-1], shape[-1] // block, block)
    return mx.hadamard_transform(y).reshape(shape)


def stored_basis(w: mx.array, ineg: np.ndarray, oneg: np.ndarray) -> mx.array:
    """``V W U^T`` of ``w [E, N, K]`` with output signs ``oneg [E, N]``, in float32."""
    y = _rotate(w.astype(mx.float32), ineg, rot_in_for(w.shape[-1]))
    yt = mx.swapaxes(y, -1, -2)
    sign = mx.array(np.where(oneg, -1.0, 1.0).astype(np.float32))[:, None, :]
    shape = yt.shape
    yt = (yt * sign).reshape(*shape[:-1], shape[-1] // ROT_OUT, ROT_OUT)
    return mx.swapaxes(mx.hadamard_transform(yt).reshape(shape), -1, -2)


def _factor(h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h = h.astype(np.float64)
    d = np.diagonal(h).copy()
    dead = d <= 0
    if dead.all():
        h = np.eye(h.shape[0])
        dead[:] = False
    else:
        h[dead, :] = 0
        h[:, dead] = 0
        h[np.diag_indices_from(h)] += _DAMP * d[~dead].mean()
        h[dead, dead] = 1.0
    lower = mx.array(np.linalg.cholesky(h[::-1, ::-1]), dtype=mx.float64)
    inverse = np.asarray(mx.linalg.tri_inv(lower, stream=mx.cpu))
    return inverse[::-1, ::-1].astype(np.float32), dead


def factor(grams: mx.array, ineg: np.ndarray) -> tuple[mx.array, mx.array, np.ndarray]:
    """``U``, the inverses of its 16 x 16 diagonal blocks and the dead inputs.

    ``grams [E, K, K]`` are input Grams in the plain basis. They are rotated
    like the weight's inputs and factored in float64 on the CPU. A dead input
    (zero diagonal) gets weight zero; an all-zero Gram stands for the identity.
    """
    k = grams.shape[-1]
    g = _rotate(grams.astype(mx.float32), ineg, rot_in_for(k))
    g = _rotate(mx.swapaxes(g, -1, -2), ineg, rot_in_for(k))
    g = np.array((g + mx.swapaxes(g, -1, -2)) * 0.5)
    parts = list(_POOL.map(_factor, list(g)))
    u = np.stack([p[0] for p in parts])
    dead = np.stack([p[1] for p in parts])
    nb = k // 16
    blocks = u.reshape(len(u), nb, 16, nb, 16)[:, np.arange(nb), :, np.arange(nb), :]
    ub = np.linalg.inv(np.transpose(blocks, (1, 0, 2, 3)).astype(np.float64))
    return mx.array(u), mx.array(ub.astype(np.float32)), dead


def _row_scales(wr: mx.array) -> mx.array:
    rms = mx.sqrt(mx.mean(wr * wr, axis=-1))
    return rms.astype(mx.float16).astype(mx.float32)


class Job:
    """One matrix or expert stack ``w [E, N, K]`` rounded with its factored Grams."""

    def __init__(self, code, w, ineg, oneg, factors, on_done):
        self.code, self.ineg, self.oneg, self.on_done = code, ineg, oneg, on_done
        u, ub, dead = factors
        wr = stored_basis(w, ineg, oneg)
        if dead.any():
            wr = wr * mx.array((~dead).astype(np.float32))[:, None, :]
        self.e, self.n, self.k = wr.shape
        self.scale = _row_scales(wr)
        mx.eval(wr, self.scale)
        zeroed = ~np.array(self.scale).any(axis=-1) & ~dead.any(axis=-1)
        if zeroed.any():
            peak = mx.maximum(mx.max(w, axis=(1, 2)), -mx.min(w, axis=(1, 2)))
            lost = int((zeroed & np.array(peak > 1e-4)).sum())
            if lost:
                raise RuntimeError(
                    f"oQh trellis {code}: {lost}/{self.e} non-zero slices collapsed "
                    "to all-zero scales after basis rotation (likely Metal memory pressure)"
                )
        self._inv = mx.where(self.scale > 0, 1.0 / self.scale, 0.0)[:, :, None]
        self.states, self.fines = [], []
        self._steps = self._blocks(wr, u, ub)
        self.block = next(self._steps)

    @property
    def tiles(self) -> int:
        return self.e * self.n // 16

    def _blocks(self, wr, u, ub):
        rest = wr
        for i1 in range(0, self.k, _LAZY):
            i2 = min(i1 + _LAZY, self.k)
            w1, rest = rest[:, :, : i2 - i1], rest[:, :, i2 - i1 :]
            errs = []
            for j in range(0, i2 - i1, 16):
                wb = w1[:, :, j : j + 16]
                err = (wb - (yield wb)) @ ub[:, (i1 + j) // 16]
                if j + 16 < i2 - i1:
                    later = err @ u[:, i1 + j : i1 + j + 16, i1 + j + 16 : i2]
                    w1 = mx.concatenate(
                        [w1[:, :, : j + 16], w1[:, :, j + 16 :] - later], 2
                    )
                errs.append(err)
            if i2 < self.k:
                rest = rest - mx.concatenate(errs, 2) @ u[:, i1:i2, i2:]

    def targets(self) -> mx.array:
        """The current block as tiles ``[E N / 16, 64, 4]`` in code units of each row."""
        return (self.block * self._inv).reshape(-1, 64, 4)

    def feed(self, states, fine, vals) -> bool:
        """Take the searched block; False once the last block is in."""
        self.states.append(states)
        self.fines.append(fine)
        rounded = vals.reshape(self.e, self.n, 16) * self.scale[:, :, None]
        try:
            self.block = self._steps.send(rounded)
        except StopIteration:
            self.block = None
            return False
        return True

    def finish(self) -> None:
        nb = self.k // 16
        states = np.stack([np.array(s) for s in self.states], 1)
        fines = np.stack([np.array(f) for f in self.fines], 1)
        self.states = self.fines = None
        per = self.n // 16 * nb
        shape = packed_shapes((self.e, self.n, self.k), self.code, True)["tq_words"]
        words = [
            codes.repack(
                encode.tile_words(
                    states.reshape(self.e, per, 64)[e],
                    fines.reshape(self.e, per, 64)[e],
                    self.code,
                ),
                self.code,
                self.n,
                self.k,
            )
            for e in range(self.e)
        ]
        rot_in = rot_in_for(self.k)
        self.on_done(
            {
                "tq_words": np.stack(words).reshape(shape),
                "tq_rscale": np.array(self.scale) * np.float32(encode.UNIT[self.code]),
                "tq_isign": pack_signs(self.ineg, rot_in),
                "tq_osign": np.stack([pack_signs(o, ROT_OUT) for o in self.oneg]),
            }
        )


@functools.cache
def _zero_tile_states(code: str) -> tuple[mx.array, mx.array]:
    states, fine, status = encode.search(mx.array(_NEAR_ZERO_TILE, mx.float32), code)
    if status.item():
        raise RuntimeError(f"oQh trellis search found no {code} states near zero")
    return states, fine


def search_tiles(x: mx.array, code: str) -> tuple[mx.array, mx.array]:
    """``(states, fine)`` of tiles ``x [B, 64, 4]`` from the Metal search.

    All-zero tiles take the states found near zero.
    """
    live = np.flatnonzero(np.array(mx.any(x != 0, axis=(1, 2))))
    zero_states, zero_fine = _zero_tile_states(code)
    states = mx.repeat(zero_states, x.shape[0], axis=0)
    fine = mx.repeat(zero_fine, x.shape[0], axis=0)
    step = encode.chunk_tiles(code)
    for c0 in range(0, len(live), step):
        idx = mx.array(live[c0 : c0 + step].astype(np.int32))
        st, fi, status = encode.search(x[idx], code)
        mx.eval(st, fi, status)
        failed = int(mx.sum(status != 0).item())
        if failed:
            raise RuntimeError(
                f"oQh trellis search left {failed} {code} tiles unfinished"
            )
        states[idx] = st
        fine[idx] = fi
    return states, fine


class Engine:
    """Rounds jobs in lockstep: one search per code and 16-column block step."""

    def __init__(self, search=None):
        self.jobs: list[Job] = []
        self.tiles_done = 0
        self.search = search or search_tiles

    def add(self, path, code, w, ineg, factors, on_done, *, first=0) -> np.ndarray:
        """Enqueue an expert span and return its whole-bank output sign masks."""
        experts, rows, _ = w.shape
        oneg = np.stack([negative_signs(f"{path}.{e}", rows) for e in range(first, first + experts)])
        self.jobs.append(Job(code, w, ineg, oneg, factors, on_done))
        return oneg

    def pending_tiles(self) -> int:
        return sum(j.tiles for j in self.jobs)

    def pending_bytes(self) -> int:
        return sum(4 * j.e * j.k * (j.n + j.k) for j in self.jobs)

    def step(self) -> None:
        by_code: dict[str, list[Job]] = {}
        for job in self.jobs:
            by_code.setdefault(job.code, []).append(job)
        done = []
        for code, jobs in by_code.items():
            x = mx.concatenate([j.targets() for j in jobs])
            states, fine = self.search(x, code)
            vals = encode.values(states, fine, code)
            start = 0
            for j in jobs:
                stop = start + j.tiles
                if not j.feed(states[start:stop], fine[start:stop], vals[start:stop]):
                    done.append(j)
                start = stop
            mx.eval([j.block for j in jobs if j.block is not None])
            self.tiles_done += x.shape[0]
        for job in done:
            self.jobs.remove(job)
            job.finish()
        # mlx: freed buffers stay cached until a same-size request reuses them, and the steps keep changing sizes.
        mx.clear_cache()
