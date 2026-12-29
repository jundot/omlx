# SPDX-License-Identifier: Apache-2.0
"""Ling 3.3 Flash's routed trellis / KDA Q8 oQh v2 recipe.

Keep this separate from the generic oQ budget and refinement paths. Calibration
walks the original BF16 (or exactly expanded block-FP8) decoder, never its output.
A compatible Ling oQh v2 reader is required to run a finished checkpoint;
the writer does not depend on the reader's format admission policy.
"""

from __future__ import annotations

import copy
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import stat
from functools import wraps
from importlib.metadata import version
from inspect import getmodule
from pathlib import Path

import mlx.core as mx
import numpy as np
from safetensors import safe_open

from ... import oq
from ...custom_kernels.trellis import codes
from ...oqh import format as fmt
from ...oqh import quantize as rounding
from ...oqh import targets

_LAYER = re.compile(r"^model\.layers\.(\d+)\.")
_KDA = {f"attention.{p}_proj.weight" for p in "qkvfgo"}
_ORIGINAL = {"BF16", "F32"}
_DTYPES = {"BF16": mx.bfloat16, "F32": mx.float32, "U32": mx.uint32}
_BYTES = {"BF16": 2, "F32": 4, "U32": 4}
_MIN_ROUTES = 4
_MAX_ROUTES = 512
_FP8_BLOCK = (128, 128)
_JOURNAL = ".ling-oqh.json"
_META_TMP = ".ling-meta.tmp"
_SHARD_TMP = ".ling-shard.tmp.safetensors"
_INDEX = "model.safetensors.index.json"
_RECIPE = "ling33-oqh-t3-kda-q8-g64-v1"
_RATE_RECIPE = "ling33-oqh-bank-trellis-kda-q8-g64-v1"


def _require(ok, error):
    if not ok:
        raise ValueError(f"Ling oQh: {error}")


def _stamp(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _fingerprint(path, *, links=False):
    st = path.stat() if links else path.lstat()
    _require(stat.S_ISREG(st.st_mode), f"not a regular file: {path}")
    with path.open("rb") as f:
        _require(_stamp(st) == _stamp(os.fstat(f.fileno())), f"file changed: {path}")
        digest = hashlib.file_digest(f, "sha256").hexdigest()
        _require(_stamp(st) == _stamp(os.fstat(f.fileno())), f"file changed: {path}")
    _require(_stamp(st) == _stamp(path.stat()), f"file changed: {path}")
    return {"bytes": st.st_size, "sha256": digest}, _stamp(st)


def _unique(items):
    data = dict(items)
    _require(len(data) == len(items), "duplicate JSON key")
    return data


def _json(path):
    return json.loads(path.read_bytes(), object_pairs_hook=_unique)


def _bytes(value):
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def _layout(path):
    # The safetensors parser independently checks header extent, nonoverlapping
    # offsets, tensor byte lengths and trailing data without loading the weights.
    with path.open("rb") as fd:
        size = int.from_bytes(fd.read(8), "little")
        _require(
            0 < size <= 100_000_000, f"invalid safetensors header size: {path.name}"
        )
        json.loads(fd.read(size), object_pairs_hook=_unique)
    with safe_open(path, framework="np") as f:
        return {
            key: (f.get_slice(key).get_dtype(), tuple(f.get_slice(key).get_shape()))
            for key in f.keys()  # noqa: SIM118 - safe_open is not a dict
        }


def _original_layout(source):
    index = oq._find_weight_index(source)
    found = {p.name for p in source.glob("*.safetensors")}
    mapping = _json(index)["weight_map"] if index else None
    if index:
        _require(
            isinstance(mapping, dict)
            and mapping
            and all(
                isinstance(name, str) and name in found for name in mapping.values()
            )
            and set(mapping.values()) == found,
            "invalid source shard index",
        )
    _require(found, "no source safetensors")
    files = [source / name for name in sorted(found)]
    raw, seen = {}, {}
    for file in files:
        for key, spec in _layout(file).items():
            _require(key not in raw, f"duplicate source tensor {key}")
            raw[key], seen[key] = spec, file.name
    _require(not index or seen == mapping, "source index/header mismatch")
    fp8 = set()
    for key, (dtype, shape) in raw.items():
        _require(
            not any(s in key for s in (".tq_", ".oqh_", ".scales", ".biases"))
            and not key.startswith(("mtp.", "dspark.")),
            f"not an original tensor: {key}",
        )
        if dtype == "F8_E4M3":
            _require(
                key.endswith(".weight")
                and len(shape) == 2
                and raw.get(key + "_scale_inv")
                == ("F32", tuple((d + b - 1) // b for d, b in zip(shape, _FP8_BLOCK))),
                f"unsupported FP8 block layout: {key}",
            )
            fp8.add(key)
        else:
            _require(dtype in _ORIGINAL, f"unsupported original dtype {dtype}: {key}")
    for key in raw:
        if key.endswith("_scale_inv"):
            _require(
                key.removesuffix("_scale_inv") in fp8, f"unpaired source scale {key}"
            )
    return raw, files, index, fp8


class _OriginalIndex(oq._LazyTensorIndex):
    def _dequant_one(self, key):
        scale = self.load_source(self._fp8_pairs[key])
        _require(mx.all(mx.isfinite(scale) & (scale > 0)).item(), "invalid FP8 scales")
        x = oq._block_dequant_fp8(
            self.load_source(key), scale, "F8_E4M3", "F32", block_size=_FP8_BLOCK
        )
        _require(mx.isfinite(x).all().item(), f"nonfinite expanded tensor {key}")
        return x


def _encode_passthrough(key, value, q8):
    _require(
        value.dtype in (mx.bfloat16, mx.float32) and mx.isfinite(value).all().item(),
        f"invalid original tensor {key}",
    )
    if key not in q8:
        return {key: value}
    _require(
        value.ndim == 2 and value.shape[-1] % 64 == 0, f"invalid KDA Q8 shape {key}"
    )
    w, s, b = mx.quantize(value, group_size=64, bits=8, mode="affine")
    _require(
        mx.all(mx.isfinite(s) & mx.isfinite(b)).item(), f"nonfinite Q8 tensor {key}"
    )
    stem = key.removesuffix("weight")
    return {key: w, stem + "scales": s, stem + "biases": b}


class _Routes:
    """Bounded per-expert rows with full (uncapped) route accounting."""

    def __init__(self, experts, top_k, minimum=_MIN_ROUTES):
        self.top_k, self.minimum = top_k, minimum
        self.counts = np.zeros(experts, np.int64)
        self.rows = [[] for _ in range(experts)]

    def add(self, x, indices):
        k = x.shape[-1]
        ids = np.asarray(indices)
        n_experts = len(self.rows)
        _require(
            ids.size > 0
            and ids.dtype.kind in "iu"
            and ids.min() >= 0
            and ids.max() < n_experts
            and ids.size % self.top_k == 0,
            "calibration route IDs do not match the source router",
        )
        _require(
            x.dtype in (mx.bfloat16, mx.float32) and mx.isfinite(x).all().item(),
            "nonfinite or unsupported calibration activations",
        )
        rows = x.reshape(-1, k)
        if rows.shape[0] == ids.size:
            row_ids = np.arange(ids.size)
        else:
            _require(
                ids.ndim > 1
                and ids.shape[-1] == self.top_k
                and rows.shape[0] * self.top_k == ids.size,
                "calibration row/route shape mismatch",
            )
            row_ids = np.repeat(np.arange(rows.shape[0]), self.top_k)
        ids = ids.astype(np.int64, copy=False).reshape(-1)
        counts = np.bincount(ids, minlength=n_experts)
        ends = counts.cumsum()
        order = row_ids[np.argsort(ids, kind="stable")]
        # Preserve BF16 bit patterns while storing the panel outside the MLX
        # graph/cache; each expert's deterministic first 512 rows suffice.
        host = np.asarray(rows.view(mx.uint16) if rows.dtype == mx.bfloat16 else rows)
        for expert in np.flatnonzero(counts):
            begin = ends[expert] - counts[expert]
            keep = min(int(counts[expert]), _MAX_ROUTES - self.counts[expert])
            if keep > 0:
                self.rows[expert].append(host[order[begin : begin + keep]])
        self.counts += counts
        return ids

    def check(self, layer):
        bad = np.flatnonzero(self.counts < self.minimum)
        if bad.size:
            expert = int(bad[0])
            raise ValueError(
                f"Ling oQh {layer}: expert {expert} observed {self.counts[expert]} routes, need {self.minimum}"
            )

    def gram(self, expert):
        a = mx.array(np.concatenate(self.rows[expert]))
        if a.dtype == mx.uint16:
            a = a.view(mx.bfloat16)
        a = a.astype(mx.float32)
        gram = a.T @ a
        _require(
            mx.isfinite(gram).all().item() and mx.any(mx.diag(gram) > 0).item(),
            f"empty or nonfinite Gram for expert {expert}",
        )
        return gram[None]


def _forward_routed(block, working, mask, experts, top_k, layer):
    routed = block.mlp.switch_mlp
    originals = routed.up_proj, routed.down_proj
    inputs, mids = _Routes(experts, top_k), _Routes(experts, top_k)
    calls = []

    class Capture(oq.nn.Module):
        def __init__(self, module, rows):
            super().__init__()
            self.inner = module
            object.__setattr__(self, "_rows", rows)

        def __call__(self, x, idx, **kwargs):
            calls.append(self._rows.add(x, idx))
            return self.inner(x, idx, **kwargs)

    try:
        routed.up_proj, routed.down_proj = Capture(originals[0], inputs), Capture(
            originals[1], mids
        )
        for slot, x in enumerate(working):
            calls.clear()
            y = block(x, mask=mask)
            _require(
                mx.isfinite(y).all().item() and y.shape == x.shape,
                f"invalid source forward at layer {layer}",
            )
            _require(
                len(calls) == 2
                and np.array_equal(*calls)
                and calls[0].size == math.prod(x.shape[:-1]) * top_k,
                f"incomplete or inconsistent original inputs at layer {layer}",
            )
            working[slot] = y
    finally:
        routed.up_proj, routed.down_proj = originals
    inputs.check(f"layer {layer} gate/up")
    mids.check(f"layer {layer} down")
    return routed, (inputs, mids)


def _routed_layout(path, shape, shared, code):
    _require(code in codes.SPEC, f"unsupported trellis code {code!r}: {path}")
    _require(
        len(shape) == 3
        and all(type(d) is int and d > 0 for d in shape)
        and shape[0] < 1024
        and targets.trellis_fits(shape),
        f"invalid trellis geometry {path}",
    )
    _, n, k = shape
    _require(
        n % rounding.ROT_OUT == 0 and rounding.rot_in_for(k) >= 32,
        f"invalid trellis geometry {path}",
    )
    _require(
        codes.SPEC[code]["W"] * k % codes.TILE_VALUES == 0,
        f"invalid packed row width {path}",
    )
    return {
        f"{path}.{part}": ("F32" if part == "tq_rscale" else "U32", dims)
        for part, dims in rounding.packed_shapes(shape, code, shared).items()
    }


def _encode_routed(routed, routes, bank, output_specs, code):
    outputs = {}
    for (path, shape, shared), rows in zip(output_specs, routes, strict=True):
        experts, n, k = shape
        layout = _routed_layout(path, shape, shared, code)
        arrays = {
            key: np.empty(s, dtype=np.float32 if dtype == "F32" else np.uint32)
            for key, (dtype, s) in layout.items()
        }
        key, rot = targets.LING33.rotation(
            bank + (".gate_proj" if shared else ".down_proj"), k
        )
        _require(rot == rounding.rot_in_for(k), f"unexpected input rotation at {path}")
        ineg = rounding.negative_signs(key, k)
        isign = rounding.pack_signs(ineg, rot)
        engine = rounding.Engine()
        for e in range(experts):
            w = (
                mx.concatenate([routed.gate_proj.weight[e], routed.up_proj.weight[e]])
                if shared
                else routed.down_proj.weight[e]
            )
            _require(w.shape == (n, k), f"source weight shape changed: {path}")
            factors = rounding.factor(rows.gram(e), ineg)
            _require(
                not factors[2].all()
                and mx.isfinite(factors[0]).all().item()
                and mx.isfinite(factors[1]).all().item(),
                f"invalid LDLQ factor: {path} expert {e}",
            )
            parts = []
            (oneg,) = engine.add(
                path, code, w[None], ineg, factors, parts.append, first=e
            )
            while engine.jobs:
                engine.step()
            _require(len(parts) == 1, f"missing packed expert: {path} expert {e}")
            packed = parts[0]
            _require(
                set(packed) == {key.rsplit(".", 1)[-1] for key in layout}
                and np.array_equal(packed["tq_isign"], isign)
                and np.array_equal(
                    packed["tq_osign"][0], rounding.pack_signs(oneg, rounding.ROT_OUT)
                ),
                f"incomplete expert or sign mismatch: {path} expert {e}",
            )
            for suffix, value in packed.items():
                key = f"{path}.{suffix}"
                dest = (
                    arrays[key] if suffix == "tq_isign" and shared else arrays[key][e]
                )
                src = value if suffix == "tq_isign" else value[0]
                _require(
                    dest.shape == src.shape
                    and dest.dtype == src.dtype
                    and (
                        suffix != "tq_rscale" or np.all(np.isfinite(src) & (src >= 0))
                    ),
                    f"invalid packed tensor: {key} expert {e}",
                )
                dest[...] = src
        outputs.update({key: mx.array(a) for key, a in arrays.items()})
    return outputs


class _Build:
    """One writer, exact planned shard set, durable pending/committed receipts."""

    def __init__(self, output, identity, layouts, assets=()):
        self.output, self.identity, self.layouts = output, identity, layouts
        self.assets = set(assets)
        self.names = [
            f"model-{i:05d}-of-{len(layouts):05d}.safetensors"
            for i in range(1, len(layouts) + 1)
        ]
        all_keys = [k for layout in layouts for k in layout]
        _require(
            len(all_keys) == len(set(all_keys)) and all(layouts),
            "overlapping or empty output layout",
        )

    def __enter__(self):
        try:
            self.output.mkdir(mode=0o700)
            created = True
        except FileExistsError:
            created = False
        self.fd = os.open(self.output, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            st = os.fstat(self.fd)
            _require(
                st.st_uid == os.getuid() and not st.st_mode & 0o022,
                "output directory is not private to its owner",
            )
            file = self.output / _JOURNAL
            if created:
                self.state = {"identity": self.identity, "sealed": [], "pending": None}
                try:
                    self._atomic(file, [_bytes(self.state)], bootstrap=True)
                except BaseException as error:
                    # Release only our empty reservation. If a journal was
                    # linked or any other file is present, leave it intact.
                    try:
                        self._check_root()
                        self.output.rmdir()
                    except (OSError, ValueError) as cleanup:
                        error.add_note(
                            f"Could not release Ling output directory: {cleanup}"
                        )
                    raise
            else:
                _require(
                    not os.path.lexists(self.output / "config.json"),
                    "output already complete or not owned",
                )
                _require(
                    stat.S_ISREG(file.lstat().st_mode),
                    "missing or unsafe resume journal",
                )
                self.state = _json(file)
            self._resume()
        except BaseException:
            os.close(self.fd)
            raise
        return self

    def __exit__(self, *_):
        os.close(self.fd)

    def _check_root(self):
        ours, actual = os.fstat(self.fd), self.output.lstat()
        _require(
            (ours.st_dev, ours.st_ino) == (actual.st_dev, actual.st_ino),
            "output directory changed",
        )

    def _sync(self):
        self._check_root()
        os.fsync(self.fd)

    def _remove_tmp(self, name):
        path = self.output / name
        if os.path.lexists(path):
            _require(stat.S_ISREG(path.lstat().st_mode), f"unsafe staging file {name}")
            path.unlink()
            self._sync()

    def _unlink_owned_metadata(self, name, staged):
        # Compare the entry to the still-open file. Links legitimately change
        # ctime, but a replaced or edited file is not ours to remove.
        self._check_root()
        try:
            actual = os.stat(name, dir_fd=self.fd, follow_symlinks=False)
        except FileNotFoundError:
            return
        _require(_stamp(actual)[:-1] == _stamp(staged)[:-1], f"changed metadata: {name}")
        os.unlink(name, dir_fd=self.fd)

    def _atomic(
        self,
        target,
        chunks,
        *,
        replace=False,
        before_publish=None,
        publish=None,
        bootstrap=False,
    ):
        tmp = self.output / _META_TMP
        with tmp.open("xb") as f:
            staged = os.fstat(f.fileno())
            try:
                for chunk in chunks:
                    f.write(chunk)
                f.flush()
                staged = os.fstat(f.fileno())
                os.fsync(f.fileno())
                self._sync()
            except BaseException as error:
                if bootstrap:
                    try:
                        self._unlink_owned_metadata(tmp.name, staged)
                    except (OSError, ValueError) as cleanup:
                        error.add_note(f"Could not remove initial Ling metadata: {cleanup}")
                raise
            if replace:
                os.replace(tmp, target)
            else:
                if before_publish is not None:
                    before_publish(_stamp(staged))
                if publish is None:
                    os.link(tmp, target)
                else:
                    publish(lambda: os.link(tmp, target))
                if target.parent != self.output:
                    fd = os.open(
                        target.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
                    )
                    try:
                        os.fsync(fd)
                    finally:
                        os.close(fd)
                self._unlink_owned_metadata(tmp.name, staged)
            try:
                self._sync()
            except (OSError, ValueError) as error:
                if before_publish is None:
                    raise
                # A failed final sync is not a sealed checkpoint. Undo only
                # our config link and leave the verified journal for retry.
                try:
                    _require(
                        not os.path.lexists(tmp),
                        "metadata staging name was occupied during publication",
                    )
                    self._unlink_owned_metadata(target.name, staged)
                    self._sync()
                except (OSError, ValueError) as cleanup:
                    error.add_note(f"Could not durably roll back Ling config: {cleanup}")
                raise

    def _journal(self):
        self._atomic(self.output / _JOURNAL, [_bytes(self.state)], replace=True)

    def _check(self, path, index, record=None):
        data, s = _fingerprint(path)
        if record is not None:
            _require(data == record, f"shard digest/size mismatch: {path.name}")
        _require(
            _layout(path) == self.layouts[index],
            f"shard tensor layout mismatch: {path.name}",
        )
        _require(_stamp(path.lstat()) == s, f"shard changed on readback: {path.name}")
        return data, s

    @property
    def next(self):
        return len(self.state["sealed"])

    def _resume(self):
        _require(self.state.get("identity") == self.identity, "resume identity changed")
        _require(
            set(self.state) == {"identity", "sealed", "pending"}
            and isinstance(self.state["sealed"], list)
            and self.next <= len(self.names),
            "invalid resume journal",
        )
        pending = self.state["pending"]
        _require(
            pending is None or self.next < len(self.names), "unexpected pending shard"
        )
        allowed = {
            _JOURNAL,
            _META_TMP,
            _SHARD_TMP,
            *self.names[: self.next + (pending is not None)],
        }
        if self.next == len(self.names):
            allowed.update({_INDEX, *(p.split("/", 1)[0] for p in self.assets)})
        _require(
            {p.name for p in self.output.iterdir()} <= allowed,
            "unexpected output files",
        )
        for folder in {name.split("/", 1)[0] for name in self.assets if "/" in name}:
            path = self.output / folder
            if os.path.lexists(path):
                _require(
                    stat.S_ISDIR(path.lstat().st_mode)
                    and {f"{folder}/{p.name}" for p in path.iterdir()} <= self.assets,
                    f"unsafe or unexpected files in {folder}",
                )
        for i, receipt in enumerate(self.state["sealed"]):
            _require(isinstance(receipt, dict), "missing shard receipt")
            self._check(self.output / self.names[i], i, receipt)
        self._remove_tmp(_META_TMP)
        if pending is not None:
            _require(isinstance(pending, dict), "invalid pending shard receipt")
            self._commit_pending()
        else:
            self._remove_tmp(_SHARD_TMP)

    def _commit_pending(self):
        receipt, i = self.state["pending"], self.next
        shard, tmp = self.output / self.names[i], self.output / _SHARD_TMP
        if os.path.lexists(shard):
            self._check(shard, i, receipt)
            if os.path.lexists(tmp):
                self._check(tmp, i, receipt)
        else:
            self._check(tmp, i, receipt)
            os.link(tmp, shard)
        self._sync()  # Durable shard name before journal advances.
        self.state["sealed"].append(receipt)
        self.state["pending"] = None
        self._journal()
        self._remove_tmp(_SHARD_TMP)

    def write(self, tensors):
        i = self.next
        _require(i < len(self.names), "too many output shards")
        expected = self.layouts[i]
        _require(
            set(tensors) == set(expected)
            and all(
                tensors[k].dtype == _DTYPES[dtype] and tensors[k].shape == shape
                for k, (dtype, shape) in expected.items()
            ),
            "writer produced the wrong tensors",
        )
        tmp = self.output / _SHARD_TMP
        _require(not os.path.lexists(tmp), "staging file already exists")
        mx.save_safetensors(str(tmp), tensors, metadata={"format": "mlx"})
        with tmp.open("rb") as f:
            os.fsync(f.fileno())
        self.state["pending"], _ = self._check(tmp, i)
        self._journal()
        self._commit_pending()

    def _check_publish_inventory(self, verified):
        """No unplanned paths; each admitted leaf still has its verified inode and bytes."""
        remaining = {Path(name): stamp for name, stamp in verified.items()}
        directories = {parent for path in remaining for parent in path.parents} - {
            Path(".")
        }

        def scan(folder):
            for item in (self.output / folder).iterdir():
                name = folder / item.name
                st = item.lstat()
                if name in directories:
                    _require(
                        stat.S_ISDIR(st.st_mode),
                        f"unsafe publish inventory directory: {name}",
                    )
                    scan(name)
                else:
                    _require(
                        stat.S_ISREG(st.st_mode)
                        and remaining.pop(name, None) == _stamp(st),
                        f"unexpected or changed publish inventory file: {name}",
                    )

        self._check_root()
        scan(Path("."))
        _require(
            not remaining,
            f"missing publish inventory files: {', '.join(map(str, sorted(remaining)))}",
        )
        self._check_root()

    def finish(self, config, assets, *, guard=None, publish=None):
        _require(
            self.next == len(self.names) and set(assets) == self.assets,
            "incomplete output inventory",
        )
        total = sum(
            math.prod(shape) * _BYTES[dtype]
            for layout in self.layouts
            for dtype, shape in layout.values()
        )
        index = {
            "metadata": {"total_size": total},
            "weight_map": {
                key: name
                for name, layout in zip(self.names, self.layouts, strict=True)
                for key in layout
            },
        }
        verified = {}
        for name, (source, receipt) in assets.items():
            target = self.output / name
            if target.parent != self.output:
                target.parent.mkdir(mode=0o700, exist_ok=True)
                _require(
                    stat.S_ISDIR(target.parent.lstat().st_mode),
                    f"unsafe asset directory {target.parent}",
                )
            if not os.path.lexists(target):
                with source.open("rb") as f:
                    self._atomic(target, iter(lambda: f.read(4 << 20), b""))
            data, verified[name] = _fingerprint(target)
            _require(data == receipt, f"asset digest mismatch: {name}")
        idx_path = self.output / _INDEX
        index_bytes = _bytes(index)
        if not os.path.lexists(idx_path):
            self._atomic(idx_path, [index_bytes])
        for name, expected in ((_INDEX, index_bytes), (_JOURNAL, _bytes(self.state))):
            data, verified[name] = _fingerprint(self.output / name)
            _require(
                data["bytes"] == len(expected)
                and data["sha256"] == hashlib.sha256(expected).hexdigest(),
                f"output metadata mismatch: {name}",
            )
        for i, receipt in enumerate(self.state["sealed"]):
            name = self.names[i]
            _, verified[name] = self._check(self.output / name, i, receipt)

        def verify_before_publish(staged):
            if guard is not None:
                guard()
            # Re-stat after the last readback and config staging; do not hash
            # the checkpoint twice. Only the staged config may be in flight.
            self._check_publish_inventory({**verified, _META_TMP: staged})

        self._atomic(
            self.output / "config.json",
            [_bytes(config)],
            before_publish=verify_before_publish,
            publish=publish,
        )


def _inventory(config, raw, fp8, discovered, selected):
    """Bind source, per-layer writer, and reader layouts before output exists."""
    text = config["text_config"]
    layers = text["num_hidden_layers"]
    schedule = text.get("layer_group_size")
    _require(
        isinstance(schedule, list)
        and len(schedule) == layers
        and all(type(k) is int and k in (0, 1) for k in schedule),
        "invalid KDA/MLA schedule",
    )
    shapes = {
        key.removesuffix(".weight"): tuple(info["shape"])
        for key, info in discovered.items()
        if key.endswith(".weight")
    }
    plan = targets._ling33_plan(shapes, selected)
    routed = {key + ".weight" for key in plan["tensors"]}
    used = {src for info in discovered.values() for src in info["sources"]}
    allowed_dropped = {key + "_scale_inv" for key in fp8}
    if text.get("tie_word_embeddings"):
        allowed_dropped.add("lm_head.weight")
    _require(
        set(raw) - used <= allowed_dropped, "sanitizer would drop original tensors"
    )

    q8, layout, groups = set(), {}, {}
    for key, info in discovered.items():
        if key in routed:
            _require(
                all(raw[src][0] == "BF16" or src in fp8 for src in info["sources"]),
                f"expected original BF16 or block-FP8 routed weights: {key}",
            )
            continue
        sources = info["sources"]
        (dtype,) = {"BF16" if src in fp8 else raw[src][0] for src in sources}
        shape = tuple(info["shape"])
        _require(dtype in _ORIGINAL, f"invalid normalized original dtype: {key}")
        _require(
            not any(
                s in key for s in (".switch_mlp.", ".mlp.experts.", ".tq_", ".oqh_")
            ),
            f"unexpected routed tensor: {key}",
        )
        match = _LAYER.match(key)
        layer = int(match[1]) if match else -1
        _require(layer < layers, f"unexpected layer tensor: {key}")
        groups.setdefault(layer, []).append(key)
        dest = layout.setdefault(layer, {})
        if (
            match
            and schedule[layer] == 1
            and key[match.end() :] in _KDA
            and sources == [key]
            and key in fp8
        ):
            _require(
                len(shape) == 2 and shape[-1] % 64 == 0, f"invalid KDA Q8 shape: {key}"
            )
            q8.add(key)
            n, k = shape
            stem = key.removesuffix("weight")
            dest.update(
                {
                    key: ("U32", (n, k // 4)),
                    stem + "scales": (dtype, (n, k // 64)),
                    stem + "biases": (dtype, (n, k // 64)),
                }
            )
        else:
            dest[key] = (dtype, shape)
    entries, banks, routed_layout = {}, {}, {}
    for layer in range(text["first_k_dense_replace"], layers):
        bank = f"model.layers.{layer}.mlp.switch_mlp"
        members = {
            f"{bank}.{proj}_proj": shapes[f"{bank}.{proj}_proj"]
            for proj in ("gate", "up", "down")
        }
        code = plan["tensors"][f"{bank}.gate_proj"]["code"]
        _require(
            code in codes.SPEC
            and all(
                plan["tensors"].get(key) == {"kind": "trellis", "code": code}
                for key in members
            ),
            f"unsupported or partial routed plan: {bank}",
        )
        specs = targets.trellis_outputs(members)
        banks[layer] = (bank, specs, code)
        routed_layout[layer] = {}
        for path, shape, shared in specs:
            entries[path] = {"code": code}
            routed_layout[layer].update(_routed_layout(path, shape, shared, code))
    _require(
        sum(
            math.prod(s) * _BYTES[d]
            for bank in routed_layout.values()
            for d, s in bank.values()
        )
        == plan["groups"]["routed"]["bytes"],
        "planner and packed geometry disagree",
    )
    _require(set(layout) == set(range(-1, layers)), "missing original layer shards")
    return q8, layout, groups, entries, banks, routed_layout


def _walk(dp, layer_cls, args, calib, inventory, build, guard, progress):
    q8, layout, groups, _, banks, routed_layout = inventory
    root = {key: dp.pop(key) for key in groups[-1]}
    w = root["model.word_embeddings.weight"]
    _require(
        calib.dtype in (mx.int32, mx.uint32)
        and calib.ndim == 2
        and min(calib.shape) > 0
        and mx.all((calib >= 0) & (calib < w.shape[0])).item(),
        "invalid calibration token panel",
    )
    working = [w[calib[i : i + 1]] for i in range(calib.shape[0])]
    mx.eval(working)
    mask = oq.create_attention_mask(working[0], None, return_array=True)
    if build.next == 0:
        guard()
        build.write(
            {
                key: value
                for name, w in root.items()
                for key, value in _encode_passthrough(name, w, q8).items()
            }
        )
    del root, w
    shard = 1
    for layer in range(args.num_hidden_layers):
        guard()
        if build.next == len(build.names):
            break  # Every shard was independently revalidated on resume.
        items = oq._streamed_layer_items(dp, layer, prefix="model.layers.")
        trunk = None
        if build.next == shard:
            prefix = f"model.layers.{layer}."
            trunk = {
                key: value
                for name, w in items
                if prefix + name in layout[layer]
                for key, value in _encode_passthrough(prefix + name, w, q8).items()
            }
        shard += 1
        block = layer_cls(args, layer)
        block.eval()
        block.load_weights(items, strict=True)
        del items
        layer_mask = mask if block.is_global else None
        if layer in banks and build.next <= shard:
            routed, routes = _forward_routed(
                block,
                working,
                layer_mask,
                args.num_experts,
                args.num_experts_per_tok,
                layer,
            )
            # Compute with the original full layer first. Neither quantized
            # KDA nor rounded gate/up can feed the next layer or down's Gram.
            if trunk is not None:
                guard()
                build.write(trunk)
            del trunk, block
            bank, specs, code = banks[layer]
            tensors = _encode_routed(routed, routes, bank, specs, code)
            guard()
            build.write(tensors)
            del tensors, routed, routes
        else:
            for i, hidden in enumerate(working):
                y = block(hidden, mask=layer_mask)
                _require(
                    y.shape == hidden.shape and mx.isfinite(y).all().item(),
                    f"invalid source forward at layer {layer}",
                )
                working[i] = y
            del block
            if trunk is not None:
                guard()
                build.write(trunk)
            del trunk
        shard += layer in routed_layout
        mx.clear_cache()
        oq._emit_progress(
            progress,
            "oqh",
            10 + 88 * (layer + 1) / args.num_hidden_layers,
            f"Ling oQh: verified {build.next}/{len(build.names)} shards",
        )


def _implementation_files(ling):
    """Files behind the original-model walk, calibration and output encoding."""
    from mlx_lm import tokenizer_utils

    from ...custom_kernels.quant_matmul import fast as nax_dispatch
    from .. import bailing_hybrid as hybrid_patch
    from .. import bailing_moe_v3_vl as ling_patch
    from ..bailing_hybrid import dspark, swiglu_clamp

    hybrid = ling.bailing_hybrid
    modules = (
        oq,
        rounding,
        rounding.encode,
        codes,
        targets,
        fmt,
        ling_patch,
        hybrid_patch,
        dspark,
        swiglu_clamp,
        tokenizer_utils,
        mx,
        nax_dispatch,
        # The vendor module is registered under mlx_lm; follow the functions
        # the active decoder actually imported, not its package's stock filename.
        *(
            getmodule(symbol)
            for symbol in (
                hybrid.gated_delta_kernel,
                hybrid.gated_delta_ops,
                hybrid.normalize_qk,
                hybrid.csa_prefill,
                hybrid.supports_csa_prefill,
                hybrid.bailing_kda_decode_step,
                hybrid.create_attention_mask,
                hybrid.initialize_rope,
                hybrid.MultiLinear,
                hybrid.SwitchGLU,
                hybrid.swiglu,
                ling.VisionConfig,
                ling.VisionModel,
            )
        ),
    )
    paths = {module.__name__: Path(module.__file__) for module in modules}
    paths.update(
        {
            "ling.writer": Path(__file__),
            "ling.vl_model": Path(ling.__file__),
            "ling.text_model": Path(hybrid.__file__),
        }
    )
    for name in ("oq_calibration_data.json", "oqe_calibration_data.json"):
        paths[name] = Path(oq.__file__).with_name(name)
    # These packaged companions can differ without a version bump (e.g. a
    # rebuilt MLX wheel with different Metal kernels).
    for name in ("libmlx.dylib", "mlx.metallib"):
        path = Path(mx.__file__).parent / "lib" / name
        if path.exists():
            paths[name] = path
    extension = nax_dispatch._ext
    if extension is not None:
        paths[extension.__name__] = Path(extension.__file__)
    return paths


def _calibration_precision(fn):
    @wraps(fn)
    def wrapped(*args, **kwargs):
        # Match the original calibration without changing concurrent inference.
        with mx.config.scoped_update(MLX_ENABLE_TF32=0):
            return fn(*args, **kwargs)

    return wrapped


@_calibration_precision
def quantize(
    source: Path,
    output: Path,
    config: dict,
    *,
    preserve_mtp,
    samples,
    length,
    progress,
    rate: float = 3,
    bank_rates: dict[int, float] | None = None,
    publish=None,
):
    _require(
        targets.scheme_for(config) is targets.LING33 and not fmt.is_oqh_config(config),
        "expected an original Ling 3.3 Flash source",
    )
    if isinstance(bank_rates, dict):
        bank_rates = bank_rates.copy()
    selected = targets.ling33_bank_codes(rate, bank_rates)
    _require(
        type(samples) is int and type(length) is int and samples > 0 and length > 1,
        "invalid calibration panel size",
    )
    source = source.resolve(strict=True)
    output = Path(os.path.abspath(output))
    _require(
        output.parent == output.parent.resolve(strict=True)
        and output != source
        and source not in output.parents
        and output not in source.parents,
        "output must be separate from source and use a real parent directory",
    )
    _require(
        oq.HAS_MLX and mx.metal.is_available() and mx.default_device() == mx.gpu,
        "native MLX, MLX-LM, MLX-VLM and Apple Metal are required",
    )
    _require(
        mx.config.get("MLX_ENABLE_TF32", 1) == 0, "TF32 is enabled during calibration"
    )
    _require(
        "quantization" not in config and "quantization" not in config["text_config"],
        "already quantized sources are not admitted",
    )
    from . import model as ling

    implementations = {
        name: (path, *_fingerprint(path, links=True))
        for name, path in _implementation_files(ling).items()
    }
    raw, files, index, fp8 = _original_layout(source)
    for section in (config, config["text_config"]):
        enc = section.get("quantization_config")
        if enc is not None:
            _require(
                isinstance(enc, dict)
                and enc.get("quant_method") == "fp8"
                and enc.get("weight_block_size") == list(_FP8_BLOCK)
                and "routed_experts_quant_method" not in enc,
                "unsupported native source quantization",
            )
    if fp8:
        _require(
            any(
                section.get("quantization_config")
                for section in (config, config["text_config"])
            ),
            "source FP8 recipe must be declared",
        )
    sidecar_names = (
        *oq._SIDECAR_PATTERNS,
        *oq._MULTIMODAL_SIDECAR_PATTERNS,
        "LICENSE",
        "LICENSE.txt",
    )
    sidecars = {
        name: source / name for name in sidecar_names if (source / name).exists()
    }
    draft = oq._nested_bundled_draft(source)
    _require(
        not preserve_mtp or isinstance(draft, tuple),
        "no valid bundled Ling DSpark draft to preserve",
    )
    if isinstance(draft, tuple):
        sidecars.update({f"dspark/{p.name}": p for p in draft})
    source_files = {
        p.name: p for p in [source / "config.json", *files, *([index] if index else [])]
    }
    source_files.update(sidecars)
    receipts, stamps = {}, {}
    for name, path in source_files.items():
        receipts[name], stamps[name] = _fingerprint(path, links=True)

    def guard():
        _require(
            mx.config.get("MLX_ENABLE_TF32", 1) == 0, "calibration precision changed"
        )
        _require(
            all(
                _stamp(path.stat()) == stamps[name]
                for name, path in source_files.items()
            ),
            "original source changed during conversion",
        )
        _require(
            all(
                _stamp(path.stat()) == stamp
                for path, _, stamp in implementations.values()
            ),
            "converter implementation changed during conversion",
        )

    _require(_json(source / "config.json") == config, "config changed during admission")
    guard()
    # Strip external loader directives: the entire walk uses the built-in Ling
    # classes with decoded original weights (no proxy or remote model code).
    clean = copy.deepcopy(config)
    for section in (clean, clean["text_config"]):
        for key in ("quantization_config", "auto_map", "model_file"):
            section.pop(key, None)
    args = ling.ModelArgs.from_dict(clean)
    original = ling.Model(args)
    lazy = _OriginalIndex(files, config=clean)
    _require(
        lazy._fp8_pairs == {k: k + "_scale_inv" for k in fp8},
        "unexpected source FP8 pairing",
    )
    discovered = oq._discover_sanitize_plan(original.sanitize, lazy)
    _require(discovered is not None, "could not establish the native sanitize plan")
    shapes = {key: arr.shape for key, arr in oq.tree_flatten(original.parameters())}
    _require(
        shapes == {key: tuple(info["shape"]) for key, info in discovered.items()},
        "sanitized source does not exactly cover the native model",
    )
    del original
    inventory = _inventory(config, raw, fp8, discovered, selected)
    _, layouts, _, entries, _, routed_layout = inventory
    order = [layouts[-1]]
    for layer in range(args.text_config["num_hidden_layers"]):
        order.append(layouts[layer])
        if layer in routed_layout:
            order.append(routed_layout[layer])
    clean[fmt.CONFIG_KEY] = {"version": fmt.TRELLIS_VERSION, "tensors": entries}
    if inventory[0]:
        clean["quantization"] = {"bits": 8, "group_size": 64, "mode": "affine"}
    tokenizer = oq.load_mlx_lm_tokenizer(
        source, {"trust_remote_code": False, "local_files_only": True}
    )
    calib = oq._load_builtin_calibration(
        tokenizer, "code_multilingual", samples, length
    )
    _require(
        calib.shape == (samples, length),
        "built-in corpus did not supply the requested calibration panel",
    )
    guard()
    identity = {
        "recipe": _RECIPE if set(selected.values()) == {"t3"} else _RATE_RECIPE,
        "source_files": receipts,
        "runtime": {
            "mlx": mx.__version__,
            "mlx-lm": version("mlx-lm"),
            "mlx-vlm": version("mlx-vlm"),
            "numpy": version("numpy"),
            "safetensors": version("safetensors"),
            "tf32": mx.config.get("MLX_ENABLE_TF32", 1),
        },
        "device": str(mx.device_info()["device_name"]),
        "tokens": hashlib.sha256(np.asarray(calib).tobytes()).hexdigest(),
        "token_shape": list(calib.shape),
        "layout": hashlib.sha256(_bytes(order)).hexdigest(),
        "config": hashlib.sha256(_bytes(clean)).hexdigest(),
        "encoder": {
            name: receipt["sha256"] for name, (_, receipt, _) in implementations.items()
        },
    }
    assets = {name: (path, receipts[name]) for name, path in sidecars.items()}
    with _Build(output, identity, order, assets) as build:
        remaining = sum(
            math.prod(shape) * _BYTES[dtype]
            for layout in order[build.next :]
            for dtype, shape in layout.values()
        )
        remaining += sum(
            receipt["bytes"]
            for name, (_, receipt) in assets.items()
            if not (output / name).exists()
        )
        _require(
            shutil.disk_usage(output).free >= remaining + (64 << 20),
            "not enough disk space for the remaining checkpoint and metadata reserve",
        )
        if build.next < len(order):
            _walk(
                oq._DiscoveredPlan(discovered, lazy),
                ling.bailing_hybrid.DecoderLayer,
                ling.text_model_args(args),
                calib,
                inventory,
                build,
                guard,
                progress,
            )
        guard()
        build.finish(clean, assets, guard=guard, publish=publish)
    oq._emit_progress(progress, "complete", 100.0, "Ling oQh: checkpoint sealed")
