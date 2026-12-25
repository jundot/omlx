# SPDX-License-Identifier: Apache-2.0
"""Bounded expert residency for V4.1, preserving its projection arithmetic.

Non-resident experts are read from the checkpoint's own safetensors shards
with positional ``os.preadv`` calls on a small reader pool of their own. An
expert slab is megabytes of contiguous bytes, the opposite access pattern
from the sparse Engram row gathers that ``storage.TensorFile`` serves through
an ``MADV_RANDOM`` mapping: a faulting gather reads one page per fault, while
a positional read lets the kernel issue large requests. Routing is computed
exactly as shipped; a miss changes when an expert's weights are read, never
which expert runs.
"""

import contextlib
import fcntl
import hashlib
import json
import math
import os
import weakref
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from threading import Event, Lock, Thread

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ...oqh import format as oqh_format
from ...oqh import offload as trellis_offload
from ...oqh.trellis import TrellisExperts
from ...oqh.modules import OqhSwitchLinear
from ...oqh.runtime import install_expert_rotation
from .convert import repack_weight, source_quantization_spec
from .quantization import QuantizedProjection
from .residency import (
    checkpoint_signature,
    deepseek_v41_residency_estimate,
    header_with_offset,
)
from .storage import SAFETENSORS_NUMPY_DTYPES, _F_NOCACHE, _F_RDAHEAD, decode_array

_PROJECTIONS = ("w1", "w3", "w2")
_FLOAT_BYTES = {"BF16": 2, "F16": 2, "F32": 4}
_DEFAULT_HOT_MANIFEST_PATH = Path.home() / ".omlx" / "v41_hot_experts.json"
_HOT_INIT_DEFAULT_K = 288
_HOT_INIT_DEFAULT_SYNC_K = 80
_HOT_INIT_DEFAULT_BATCH = 4
_HOT_MANIFEST_MIN_LAYERS = 16


def _hot_manifest_path():
    raw = os.environ.get("OMLX_V41_HOT_MANIFEST", "").strip()
    if raw:
        return Path(raw).expanduser(), True
    return _DEFAULT_HOT_MANIFEST_PATH, False


def _checkpoint_id(path):
    try:
        sig = checkpoint_signature(path)
    except OSError:
        return None
    return hashlib.sha256(repr(sig).encode("utf-8")).hexdigest()[:16]
# Host bytes one residency update may hold in flight before the serial slot
# writes drain them (about 32 oQ3e experts). A prefill read-ahead holds up to
# the same amount through a chunk's eval.
INFLIGHT_BYTES = 512 * 1024 * 1024
# Expert reads get their own pool: the Engram page pool runs long sequential
# page touches that would otherwise queue ahead of a layer's misses.
EXPERT_IO_WORKERS = 24
# Eviction keeps the experts with the highest decayed use count. One unit of
# time is one residency update of a layer (a decode step, a verify block or a
# prefill chunk), and a use loses half its weight after this many updates.
# Plain recency let every prefill chunk, which routes through most experts,
# push the decode working set out of the cache. Measured on M4 Max with
# 4K/91K prompts of mixed content: 16 < 32 < 64 ~ 128 per decode cycle.
EVICTION_HALF_LIFE = 64
_EXPERT_IO_POOL = ThreadPoolExecutor(
    max_workers=EXPERT_IO_WORKERS, thread_name_prefix="v41-expert-io"
)

# One positional read: a whole tensor, or one leading-axis row of it.
Slab = namedtuple("Slab", "key expert fd offset nbytes dtype shape")


def _fields(spec):
    """Tensor fields of a projection: packed weights plus quantization metadata."""
    if not spec:
        return ["weight"]
    if spec["mode"] == "trellis":
        return spec["fields"]
    if spec["mode"] == "oqh_row":
        return ["weight", "rscale"]
    return ["weight", "scales"] + (["biases"] if spec["mode"] == "affine" else [])


def _to_numpy(slab, raw):
    return np.frombuffer(raw, dtype=SAFETENSORS_NUMPY_DTYPES[slab.dtype]).reshape(
        slab.shape
    )


def _to_array(slab, raw):
    array = _to_numpy(slab, raw)
    if slab.dtype == "BF16":
        return mx.array(array).view(mx.bfloat16)
    if slab.dtype.startswith("F8_"):
        return decode_array(array, slab.dtype)
    return mx.array(array)


class ExpertOffloadPlan:
    """Validate every routed tensor before promising any memory savings."""

    def __init__(self, path, raw, mapping, config, fraction, mtp_resident=False):
        if not 0 < fraction <= 1:
            raise ValueError("MoE resident fraction must be in (0, 1]")
        self.path = Path(path)
        self.mapping = mapping
        self.converted = raw.get("omlx_deepseek_v41")
        self.oqh = oqh_format.oqh_paths(raw)
        self.trellis = self.converted is not None and trellis_offload.is_trellis(raw)
        if oqh_format.is_oqh_config(raw) and not self.oqh and not self.trellis:
            version = (raw.get(oqh_format.CONFIG_KEY) or {}).get("version")
            if int(version or 0) != oqh_format.FORMAT_VERSION:
                raise ValueError(f"Unsupported oQh format version: {version}")
            raise ValueError("oQh config lists no expert tensors")
        self.config = raw
        self.count = config.n_routed_experts
        self.floor = config.n_activated_experts
        self.capacity = min(self.count, max(self.floor, round(self.count * fraction)))
        self.mtp_resident = bool(mtp_resident)
        self.layers = {}
        self.layer_bytes = {}
        self.excluded_keys = set()
        self.full_bytes = 0
        self._headers = {}
        self._data_start = {}
        self._fds = {}
        self._lock = Lock()
        self._closed = False
        self._use_nocache = os.environ.get("OMLX_V41_NOCACHE", "0") != "0"
        self._slot_banks = {}
        self._warm_fill_lock = Lock()
        self._warm_fill_queue = []
        self._warm_fill_thread = None
        self._warm_fill_cancel = Event()
        self.draft_bytes = 0
        if self.converted is not None:
            for key in mapping:
                if key.startswith("language_model.mtp."):
                    # _entry excludes the tensor from loading; resident draft weights must stay included.
                    if self.mtp_resident:
                        entry = self._header(self.mapping[key])[key]
                    else:
                        entry = self._entry(key)
                    self.draft_bytes += (
                        entry["data_offsets"][1] - entry["data_offsets"][0]
                    )
        for layer in range(config.n_layers):
            prefix = f"language_model.layers.{layer}.ffn.experts"
            if self.trellis:
                size = trellis_offload.expert_bytes(
                    raw,
                    prefix,
                    self.count,
                    config.dim,
                    config.moe_inter_dim,
                    self._trellis_spec,
                )
                self.layers[prefix] = {
                    p: {"mode": "trellis", "fields": fields}
                    for p, fields in trellis_offload.PAGED_FIELDS.items()
                }
                self.layer_bytes[prefix] = size * self.count
                self.full_bytes += size * self.count
                continue
            specs = {}
            self.layer_bytes[prefix] = 0
            for proj in _PROJECTIONS:
                shape = (
                    (config.dim, config.moe_inter_dim)
                    if proj == "w2"
                    else (config.moe_inter_dim, config.dim)
                )
                specs[proj] = self._projection(prefix, proj, shape)
            self.layers[prefix] = specs
        self.expert_bytes = (
            self.full_bytes // (self.count * len(self.layers)) if self.layers else 0
        )
        self._hot_manifest = self._load_hot_manifest()

    def _load_hot_manifest(self):
        manifest_path, explicit = _hot_manifest_path()
        try:
            if not manifest_path.exists():
                return {}
            data = json.loads(manifest_path.read_text())
        except Exception:
            return {}
        if not isinstance(data, dict):
            return {}
        if "layers" in data and isinstance(data["layers"], dict):
            if data.get("count") not in (None, self.count):
                return {}
            if not explicit:
                sig = _checkpoint_id(self.path)
                if sig is None or data.get("signature") != sig:
                    return {}
            return data["layers"]
        # Legacy flat {prefix: [expert_ids]} format: require an explicit path
        # or a full-sized model so unit tests never pick up a real manifest.
        if explicit or (len(self.layers) >= _HOT_MANIFEST_MIN_LAYERS and self.count >= 64):
            return data
        return {}

    def save_hot_manifest(self, top_k=_HOT_INIT_DEFAULT_K):
        if os.environ.get("OMLX_V41_HOT_SAVE", "1") == "0" or not self._slot_banks:
            return
        manifest_path, explicit = _hot_manifest_path()
        if not explicit and len(self.layers) < _HOT_MANIFEST_MIN_LAYERS:
            return
        try:
            out = dict(self._hot_manifest)
            changed = False
            decay = math.log(2.0) / EVICTION_HALF_LIFE
            for prefix, bank in list(self._slot_banks.items()):
                with bank._slot_lock:
                    if bank._clock < 16 or not bank._uses:
                        continue
                    limit = min(int(top_k), int(bank.full_capacity))
                    ranked = sorted(
                        bank._uses.keys(),
                        key=lambda e: bank._hotness(e, decay),
                        reverse=True,
                    )[:limit]
                if ranked:
                    out[prefix] = [int(e) for e in ranked]
                    changed = True
            if changed:
                payload = {
                    "signature": _checkpoint_id(self.path),
                    "count": self.count,
                    "layers": out,
                }
                manifest_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = manifest_path.with_suffix(".tmp")
                tmp.write_text(json.dumps(payload))
                tmp.replace(manifest_path)
                self._hot_manifest = out
        except Exception:
            pass

    def _enqueue_warm_fill(self, bank, expert_ids, *, rank_offset=0, total_want=0):
        """Queue remaining hot-manifest experts for non-blocking background warm-fill."""
        if not expert_ids or self._closed or self.trellis:
            return
        with self._warm_fill_lock:
            if self._closed or self._warm_fill_cancel.is_set():
                return
            self._warm_fill_queue.append(
                (bank, list(expert_ids), int(rank_offset), int(total_want))
            )
            if self._warm_fill_thread is None or not self._warm_fill_thread.is_alive():
                self._warm_fill_thread = Thread(
                    target=self._warm_fill_worker,
                    name="v41-warm-fill",
                    daemon=True,
                )
                self._warm_fill_thread.start()

    def _warm_fill_worker(self):
        """Sequentially warm-fill free resident slots via small host-staged reads."""
        batch_n = max(
            1,
            min(
                8,
                int(os.environ.get("OMLX_V41_HOT_INIT_BATCH", str(_HOT_INIT_DEFAULT_BATCH))),
            ),
        )
        while not self._closed and not self._warm_fill_cancel.is_set():
            with self._warm_fill_lock:
                if not self._warm_fill_queue:
                    return
                bank, expert_ids, rank_offset, total_want = self._warm_fill_queue.pop(0)
            projs = bank.projections
            prefix = bank.prefix
            n_total = max(1, total_want)
            idx = 0
            while (
                idx < len(expert_ids)
                and not self._closed
                and not self._warm_fill_cancel.is_set()
            ):
                with bank._slot_lock:
                    if self._closed or not bank.free or not bank._views_current():
                        break
                    avail = min(batch_n, len(bank.free))
                    batch = []
                    while idx < len(expert_ids) and len(batch) < avail:
                        expert = expert_ids[idx]
                        rank = rank_offset + idx
                        idx += 1
                        if expert not in bank.slot_of and expert not in bank._loading:
                            batch.append((expert, rank))
                if not batch:
                    continue
                staged = []
                for expert, rank in batch:
                    if self._closed or self._warm_fill_cancel.is_set():
                        break
                    raw_fields = []
                    try:
                        for proj in projs:
                            for slab in self.slabs(prefix, proj, expert):
                                field = slab.key.rsplit(".", 1)[1]
                                raw_fields.append((proj, field, self.read(slab)))
                    except (OSError, RuntimeError, ValueError):
                        continue
                    staged.append((expert, rank, raw_fields))
                for expert, rank, raw_fields in staged:
                    if self._closed or self._warm_fill_cancel.is_set():
                        break
                    with bank._slot_lock:
                        if (
                            self._closed
                            or not bank.free
                            or not bank._views_current()
                            or expert in bank.slot_of
                            or expert in bank._loading
                        ):
                            continue
                        slot = bank.free.pop()
                        try:
                            for proj, field, raw in raw_fields:
                                view = bank._views[proj][field][2][slot]
                                np.copyto(
                                    view.reshape(-1).view(np.uint8),
                                    np.frombuffer(raw, dtype=np.uint8),
                                )
                        except BaseException:
                            bank.free.append(slot)
                            continue
                        if expert not in bank._uses:
                            seed_cnt = 1.0 + 1.5 * max(0.0, 1.0 - rank / n_total)
                            bank._uses[expert] = (seed_cnt, bank._clock)
                        bank.slot_of[expert] = slot

    def wait_warm_fill(self, timeout=None):
        """Wait for any queued background hot-init warm-fill to complete."""
        with self._warm_fill_lock:
            thread = self._warm_fill_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)

    def _stop_warm_fill(self):
        self._warm_fill_cancel.set()
        with self._warm_fill_lock:
            self._warm_fill_queue.clear()
            thread = self._warm_fill_thread
            self._warm_fill_thread = None
        if thread is not None and thread.is_alive():
            thread.join()

    def _trellis_spec(self, key):
        entry = self._entry(key)
        shape = tuple(entry["shape"])
        start, end = entry["data_offsets"]
        if start < 0 or end - start != 4 * math.prod(shape):
            raise ValueError(f"Invalid trellis expert byte length: {key}")
        return shape, entry["dtype"]

    def bind(self, expert, prefix):
        if not self.trellis:
            wrapped = OffloadedExpert(expert, self, prefix)
            return wrapped, wrapped.slots
        weights = {}
        for proj in self.layers[prefix]:
            for slab in self.slabs(prefix, proj, 0):
                dtype = mx.float32 if slab.dtype == "F32" else mx.uint32
                weights[slab.key] = mx.zeros((self.capacity, *slab.shape), dtype)
        signs = self.slab(f"{prefix}.gate_up_proj.tq_isign")
        weights[signs.key] = _to_array(signs, self.read(signs))
        routed = TrellisExperts(expert, prefix, weights)
        slots = _ExpertSlots(weakref.proxy(routed), self, prefix)
        object.__setattr__(routed, "cache", slots)
        return routed, slots

    def _header(self, filename):
        if filename not in self._headers:
            full = self.path / filename
            stat = full.stat()
            header, start = header_with_offset(
                str(full), stat.st_size, stat.st_mtime_ns
            )
            self._headers[filename] = header
            self._data_start[filename] = start
        return self._headers[filename]

    def _entry(self, key):
        entry = self._header(self.mapping[key])[key]
        self.excluded_keys.add(key)
        return entry

    def _projection(self, prefix, proj, logical):
        if self.converted is not None:
            name = f"{prefix}.{proj}"
            if name in self.oqh:
                return self._oqh_projection(prefix, name, logical)
            spec = self.converted.get("quantized_modules", {}).get(name)
            entries = {f: self._entry(f"{name}.{f}") for f in _fields(spec)}
            for field, entry in entries.items():
                shape = (self.count, *logical)
                dtype = entry["dtype"]
                if spec:
                    bits, group = spec["bits"], spec.get("group_size", 32)
                    if logical[-1] % group:
                        raise ValueError(f"Invalid expert group size: {name}")
                    shape = (
                        self.count,
                        logical[0],
                        (
                            logical[1] * bits // 32
                            if field == "weight"
                            else logical[1] // group
                        ),
                    )
                    allowed = (
                        {"U32"}
                        if field == "weight"
                        else (set(_FLOAT_BYTES) if spec["mode"] == "affine" else {"U8"})
                    )
                    if dtype not in allowed:
                        raise ValueError(f"Invalid expert dtype: {name}.{field}")
                elif dtype not in _FLOAT_BYTES:
                    raise ValueError(f"Unsupported expert dtype: {name}")
                if tuple(entry["shape"]) != shape:
                    raise ValueError(f"Invalid expert shape: {name}.{field}")
            size = sum(
                e["data_offsets"][1] - e["data_offsets"][0] for e in entries.values()
            )
        else:
            base = prefix.removeprefix("language_model.")
            signature = None
            size = 0
            for expert in range(self.count):
                name = f"{base}.{expert}.{proj}"
                entry = self._entry(name + ".weight")
                dtype = entry["dtype"]
                if dtype.startswith("F8_E4M3") or dtype in ("I8", "U8"):
                    bits = 8 if dtype.startswith("F8_E4M3") else 4
                    scale = self._entry(name + ".scale")
                    expected = (logical[0], logical[1] * bits // 8)
                    scale_shape = (
                        math.ceil(logical[0] / 32) if bits == 8 else logical[0],
                        logical[1] // 32,
                    )
                    if (
                        not scale["dtype"].startswith("F8_E8M0")
                        or tuple(scale["shape"]) != scale_shape
                    ):
                        raise ValueError(f"Invalid expert scales: {name}")
                    current = {"bits": bits, "mode": f"mxfp{bits}"}
                    size += math.prod(expected) + logical[0] * logical[1] // 32
                elif dtype == "U32":
                    # mlx_lm affine packing: the declared format fixes the
                    # logical width, and the shapes below must agree with it.
                    current = source_quantization_spec(self.config, name)
                    if current is None:
                        raise ValueError(
                            f"Expert is declared dense but stored packed: {name}"
                        )
                    bits, group = current["bits"], current["group_size"]
                    expected = (logical[0], logical[1] * bits // 32)
                    entries = {
                        "weight": entry,
                        "scales": self._entry(name + ".scales"),
                        "biases": self._entry(name + ".biases"),
                    }
                    for field, item in entries.items():
                        want = (
                            expected
                            if field == "weight"
                            else (logical[0], logical[1] // group)
                        )
                        allowed = {"U32"} if field == "weight" else set(_FLOAT_BYTES)
                        if item["dtype"] not in allowed or tuple(item["shape"]) != want:
                            raise ValueError(f"Invalid expert tensor: {name}.{field}")
                    if entries["scales"]["dtype"] != entries["biases"]["dtype"]:
                        raise ValueError(f"Affine metadata dtypes differ: {name}")
                    # Count every field: expert_bytes sizes the INFLIGHT window.
                    size += sum(
                        item["data_offsets"][1] - item["data_offsets"][0]
                        for item in entries.values()
                    )
                elif dtype in _FLOAT_BYTES:
                    expected, current = logical, None
                    if name + ".scale" in self.mapping:
                        raise ValueError(f"Unexpected expert scales: {name}")
                    size += math.prod(logical) * _FLOAT_BYTES[dtype]
                else:
                    raise ValueError(f"Unsupported expert dtype: {name}")
                if tuple(entry["shape"]) != expected:
                    raise ValueError(f"Invalid expert shape: {name}")
                item = (dtype, current)
                if expert and item != signature:
                    raise ValueError(f"Mixed expert formats within {prefix}.{proj}")
                signature, spec = item, current
        self.full_bytes += size
        self.layer_bytes[prefix] += size
        return spec

    def _oqh_projection(self, prefix, name, logical):
        entry = self.oqh[name]
        bits, block = int(entry["bits"]), int(entry["block"])
        if bits not in oqh_format.SUPPORTED_BITS:
            raise ValueError(f"Unsupported oQh bits: {name}")
        output, width = logical
        if block not in (128, 256) or width % block:
            raise ValueError(f"Unsupported oQh rotation block: {name}")
        weight = self._entry(f"{name}.weight")
        rscale = self._entry(f"{name}.rscale")
        signs = self._entry(f"{name}.oqh_signs")
        if weight["dtype"] != "U32" or tuple(weight["shape"]) != (
            self.count,
            output,
            width * bits // 32,
        ):
            raise ValueError(f"Invalid oQh expert weight: {name}")
        if rscale["dtype"] not in _FLOAT_BYTES or tuple(rscale["shape"]) != (
            self.count,
            output,
        ):
            raise ValueError(f"Invalid oQh expert row scale: {name}")
        if signs["dtype"] not in _FLOAT_BYTES or tuple(signs["shape"]) != (
            width // block,
            block,
        ):
            raise ValueError(f"Invalid oQh expert signs: {name}")
        size = sum(
            e["data_offsets"][1] - e["data_offsets"][0] for e in (weight, rscale)
        )
        self.full_bytes += size
        self.layer_bytes[prefix] += size
        return {
            "mode": "oqh_row",
            "bits": bits,
            "block": block,
            "input_dims": width,
            "output_dims": output,
        }

    def shared(self, prefix, proj):
        """Read the rotation signs whole: they have no expert axis to stream."""
        key = f"{prefix}.{proj}.oqh_signs"
        slab = self.slab(key)
        return _to_array(slab, self.read(slab))

    def resident_bytes_at(self, capacity):
        """Expert bytes resident with ``capacity`` slots per layer."""
        return sum(size * capacity // self.count for size in self.layer_bytes.values())

    @property
    def resident_bytes(self):
        return self.resident_bytes_at(self.capacity)

    def _fd(self, filename):
        with self._lock:
            if self._closed:
                raise RuntimeError("MoE expert store is closed")
            fd = self._fds.get(filename)
            if fd is None:
                fd = self._fds[filename] = os.open(self.path / filename, os.O_RDONLY)
                if _F_RDAHEAD is not None:
                    with contextlib.suppress(OSError):
                        fcntl.fcntl(fd, _F_RDAHEAD, 0)
                if self._use_nocache and _F_NOCACHE is not None:
                    with contextlib.suppress(OSError):
                        fcntl.fcntl(fd, _F_NOCACHE, 1)
            return fd

    def slab(self, key, expert=None):
        """Read plan for one tensor, or for one leading-axis row of it."""
        filename = self.mapping[key]
        entry = self._header(filename)[key]
        dtype = entry["dtype"]
        if dtype not in SAFETENSORS_NUMPY_DTYPES:
            raise ValueError(f"Unsupported source tensor dtype: {dtype}")
        shape = tuple(entry["shape"])
        start, end = entry["data_offsets"]
        nbytes = end - start
        itemsize = np.dtype(SAFETENSORS_NUMPY_DTYPES[dtype]).itemsize
        if nbytes != math.prod(shape) * itemsize:
            raise ValueError(f"Invalid tensor byte length: {key}")
        if expert is not None:
            if not shape or not 0 <= expert < shape[0]:
                raise IndexError(f"Expert {expert} outside {key}")
            nbytes //= shape[0]
            start += expert * nbytes
            shape = shape[1:]
        return Slab(
            key,
            expert,
            self._fd(filename),
            self._data_start[filename] + start,
            nbytes,
            dtype,
            shape,
        )

    @staticmethod
    def read(slab):
        """The slab's bytes. Positional reads only, so any thread may call it."""
        buffer = bytearray(slab.nbytes)
        view = memoryview(buffer)
        done = 0
        while done < slab.nbytes:
            count = os.preadv(slab.fd, [view[done:]], slab.offset + done)
            if count <= 0:
                raise ValueError(f"Truncated tensor data: {slab.key}")
            done += count
        return buffer

    @staticmethod
    def read_into(slab, dst):
        """Read the slab's bytes straight into ``dst``, a writable host view."""
        view = memoryview(dst.reshape(-1).view(np.uint8))
        if view.nbytes != slab.nbytes:
            raise ValueError(f"Slot size does not match tensor data: {slab.key}")
        done = 0
        while done < slab.nbytes:
            count = os.preadv(slab.fd, [view[done:]], slab.offset + done)
            if count <= 0:
                raise ValueError(f"Truncated tensor data: {slab.key}")
            done += count
        return done

    def slabs(self, prefix, proj, expert):
        """Read plans for one expert's projection, in decode order."""
        if self.converted is not None:
            return [
                self.slab(f"{prefix}.{proj}.{field}", expert)
                for field in _fields(self.layers[prefix][proj])
            ]
        name = f"{prefix.removeprefix('language_model.')}.{expert}.{proj}"
        spec = self.layers[prefix][proj]
        if spec and spec["mode"] == "affine":
            # Affine source: mlx_lm stores plural metadata beside the weight.
            return [self.slab(name + "." + field) for field in _fields(spec)]
        slabs = [self.slab(name + ".weight")]
        if name + ".scale" in self.mapping:
            slabs.append(self.slab(name + ".scale"))
        return slabs

    def decode(self, slabs, raws):
        """Projection arrays from the slabs' bytes, keyed by field."""
        if self.converted is not None or slabs[0].dtype == "U32":
            # The packed weight stays uint32: QuantizedProjection drives the
            # quantized matmul, so dequantizing here would defeat the point.
            return {
                slab.key.rsplit(".", 1)[1]: _to_array(slab, raw)
                for slab, raw in zip(slabs, raws)
            }
        scale = _to_numpy(slabs[1], raws[1]) if len(slabs) > 1 else None
        return repack_weight(
            _to_numpy(slabs[0], raws[0]),
            slabs[0].dtype,
            scale,
            slabs[1].dtype if scale is not None else None,
        )[0]

    def fetch(self, prefix, proj, expert):
        slabs = self.slabs(prefix, proj, expert)
        return self.decode(slabs, [self.read(slab) for slab in slabs])

    def close(self):
        """Release the shard descriptors.

        Reads in flight must have drained: the engine closes a model after its
        executor is idle, and ``ensure_ids`` and ``_sorted`` wait for every
        read they started before they return or raise.
        """
        self._stop_warm_fill()
        self.save_hot_manifest()
        with self._lock:
            self._closed = True
            fds, self._fds = self._fds, {}
        for fd in fds.values():
            with contextlib.suppress(OSError):
                os.close(fd)


class _ExpertSlots:
    def __init__(self, expert, plan, prefix):
        self.expert, self.plan, self.prefix = expert, plan, prefix
        # Runtime bank size. The shared plan keeps its loaded capacity, so a
        # resize here leaves every other layer's bank alone.
        self.capacity = plan.capacity
        self.slot_of = {}
        self.free = list(range(self.capacity))
        self.hits = self.misses = 0
        self.fetched_bytes = 0
        # Experts whose reads a prefill started early: expert -> the same
        # ``(proj, slabs, futures)`` shape ``ensure_ids`` builds.
        self._ahead = {}
        self.projections = plan.layers[prefix]
        if not plan.trellis:
            self._allocate(expert, plan, prefix)
        mx.eval(expert.parameters())
        expert.eval()
        install_expert_rotation(expert)
        self._clock = 0
        self._uses = {}
        self._slot_lock = Lock()
        self._loading = set()
        self._views = self._slot_views()
        plan._slot_banks[prefix] = self
        self._maybe_hot_init()

    def _maybe_hot_init(self):
        """Preload top-K hot experts from the checkpoint manifest into free slots.

        Loads up to ``OMLX_V41_HOT_INIT_SYNC_K`` (default 80) synchronously so
        startup stays fast, and asynchronously warm-fills remaining manifest
        slots up to ``OMLX_V41_HOT_INIT_K`` (default 288, capped at capacity).
        """
        hot_k = int(os.environ.get("OMLX_V41_HOT_INIT_K", str(_HOT_INIT_DEFAULT_K)))
        if hot_k <= 0 or self._views is None or self.plan.trellis:
            return
        hot_ids = self.plan._hot_manifest.get(self.prefix)
        if not hot_ids:
            return
        want = list(
            dict.fromkeys(int(e) for e in hot_ids if 0 <= int(e) < self.plan.count)
        )[: min(hot_k, self.capacity)]
        if not want:
            return
        async_warm = os.environ.get("OMLX_V41_HOT_INIT_ASYNC", "1") != "0"
        sync_k = (
            max(0, int(os.environ.get("OMLX_V41_HOT_INIT_SYNC_K", str(_HOT_INIT_DEFAULT_SYNC_K))))
            if async_warm
            else len(want)
        )
        sync_want = want[:sync_k]
        async_tail = want[sync_k:]
        if sync_want:
            placed = []
            reads = {}
            for expert in sync_want:
                if not self.free or expert in self.slot_of:
                    break
                slot = self.free.pop()
                placed.append((expert, slot))
            try:
                for expert, slot in placed:
                    reads[expert] = []
                    for proj in self.projections:
                        fields = self._views[proj]
                        for slab in self.plan.slabs(self.prefix, proj, expert):
                            view = fields[slab.key.rsplit(".", 1)[1]][2][slot]
                            reads[expert].append(
                                _EXPERT_IO_POOL.submit(self.plan.read_into, slab, view)
                            )
                n_total = max(1, len(want))
                for rank, (expert, slot) in enumerate(placed):
                    try:
                        for future in reads[expert]:
                            future.result()
                    except BaseException:
                        self.free.append(slot)
                        continue
                    seed_cnt = 1.0 + 1.5 * (1.0 - rank / n_total)
                    self._uses[expert] = (seed_cnt, 0)
                    self.slot_of[expert] = slot
            finally:
                for futures in reads.values():
                    for future in futures:
                        if not future.cancel():
                            future.exception()
        if async_tail and self.free:
            self.plan._enqueue_warm_fill(
                self, async_tail, rank_offset=len(sync_want), total_want=len(want)
            )

    def _allocate(self, expert, plan, prefix):
        for proj in _PROJECTIONS:
            sample = plan.fetch(prefix, proj, 0)
            values = {
                field: mx.zeros((self.capacity, *array.shape), dtype=array.dtype)
                for field, array in sample.items()
            }
            spec = plan.layers[prefix][proj]
            if spec and spec["mode"] == "oqh_row":
                lin = OqhSwitchLinear(
                    spec["input_dims"],
                    spec["output_dims"],
                    self.capacity,
                    spec["bits"],
                    spec["block"],
                )
                lin.weight, lin.rscale = values["weight"], values["rscale"]
                lin.oqh_signs = plan.shared(prefix, proj)
                setattr(expert, proj, lin)
            elif spec:
                setattr(expert, proj, QuantizedProjection(**values, **spec))
            else:
                getattr(expert, proj).weight = values["weight"]

    def _slot_views(self):
        """Writable host views of each slot array, when slabs land there byte for byte.

        Unified memory lets a positional read fill a resident slot directly,
        replacing a host buffer, an ``mx.array`` copy and one ``slice_update``
        per field. Only layouts whose stored bytes are the slot's bytes qualify;
        anything that ``decode`` converts keeps the copying path.
        """
        raw_dtypes = {"U32": mx.uint32, "U8": mx.uint8, "BF16": mx.bfloat16,
                      "F16": mx.float16, "F32": mx.float32}
        views = {}
        try:
            for proj in self.projections:
                lin = getattr(self.expert, proj)
                fields = {}
                for slab in self.plan.slabs(self.prefix, proj, 0):
                    field = slab.key.rsplit(".", 1)[1]
                    owner = lin[field]
                    if raw_dtypes.get(slab.dtype) != owner.dtype:
                        return None
                    target = owner.view(mx.uint16) if owner.dtype == mx.bfloat16 else owner
                    mx.eval(target)
                    view = np.asarray(memoryview(target))
                    if view.shape[0] != self.capacity or view[0].nbytes != slab.nbytes:
                        return None
                    if _data_ptr(owner) != view.ctypes.data:
                        return None
                    fields[field] = (owner, target, view)
                views[proj] = fields
        except (TypeError, ValueError, KeyError, BufferError):
            return None
        return views

    def _views_current(self):
        """The views still alias the buffers the expert computes with.

        Checked before every in-place write. Identity alone is not enough:
        ``array[i] = value`` keeps the Python object but may move it to a new
        buffer, so the data pointer is compared as well.
        """
        views = self._views
        if views is None:
            return False
        for proj, fields in views.items():
            lin = getattr(self.expert, proj)
            for field, (owner, _, view) in fields.items():
                current = lin[field]
                if current is not owner or _data_ptr(current) != view.ctypes.data:
                    self._views = None
                    return False
        return True

    def _score(self, needed):
        self._clock += 1
        now, decay = self._clock, math.log(2.0) / EVICTION_HALF_LIFE
        for expert in needed:
            count, then = self._uses.get(expert, (0.0, now))
            self._uses[expert] = (count * math.exp(-decay * (now - then)) + 1.0, now)

    def _hotness(self, expert, decay):
        """The ranking key ``_victim`` and ``_resize`` share: higher is hotter.

        ``log(count) - decay * (now - then)`` orders the decayed counts; the
        ``now`` term is common to every candidate, so ``then`` stands in for it.
        """
        count, then = self._uses.get(expert, (1.0, 0))
        return math.log(count) + decay * then

    def _victim(self, protected):
        """The resident expert outside ``protected`` with the lowest decayed count.

        Ties go to the least recently used, the order ``slot_of`` keeps.
        """
        decay = math.log(2.0) / EVICTION_HALF_LIFE
        best, best_key = None, None
        for expert in self.slot_of:
            if expert in protected:
                continue
            key = self._hotness(expert, decay)
            if best_key is None or key < best_key:
                best, best_key = expert, key
        return best

    @property
    def full_capacity(self):
        """The plan's loaded slot count; ``restore_slots`` grows back to it."""
        return self.plan.capacity

    @property
    def floor(self):
        """The routing top-k floor the release cannot shrink below."""
        return self.plan.floor

    @property
    def expert_bytes(self):
        """Resident bytes one slot costs, as the plan's per-expert average."""
        return self.plan.layer_bytes[self.prefix] // self.plan.count

    def release_slots(self, target):
        """Shrink this bank to ``target`` slots, keeping the hottest experts.

        Returns the bytes given up. The shared plan keeps its loaded capacity,
        so the other layers' banks are untouched."""
        target = max(self.floor, min(int(target), self.full_capacity))
        if target >= self.capacity:
            return 0
        freed = (self.capacity - target) * self.expert_bytes
        self._resize(target)
        return freed

    def restore_slots(self):
        """Grow back to the plan's capacity; misses refill the empty slots."""
        if self.capacity >= self.full_capacity:
            return 0
        added = (self.full_capacity - self.capacity) * self.expert_bytes
        self._resize(self.full_capacity)
        return added

    def _resize(self, capacity):
        """Move the bank to ``capacity`` slots, keeping the hottest experts.

        ``slot_of`` is ordered least to most recently used, which is the order
        ``_victim`` breaks ties by, so the kept experts are compacted in that
        order and the new slots trail them. Every replacement array is
        materialized before the bank publishes the new capacity, so a failed
        allocation leaves the old bank in place."""
        with self._slot_lock:
            decay = math.log(2.0) / EVICTION_HALF_LIFE
            order = list(self.slot_of)
            compact = len(order) > capacity
            if compact:
                recent = {expert: i for i, expert in enumerate(order)}
                keep = sorted(
                    order, key=lambda e: (-self._hotness(e, decay), -recent[e])
                )[:capacity]
                keep.sort(key=recent.__getitem__)
            else:
                keep = order
            # A bank whose slots are already 0..n-1 needs no gather: every kept
            # expert sits in the slot it keeps. That is the restore path, and the
            # copy covers the whole bank, so skipping the gather holds the
            # transient at old + new instead of old + gather + new.
            in_place = not compact and sorted(self.slot_of.values()) == list(
                range(len(order))
            )
            index = (
                None
                if in_place
                else mx.array([self.slot_of[expert] for expert in keep], dtype=mx.int32)
            )
            replacements = []
            for proj in self.projections:
                lin = getattr(self.expert, proj)
                for field in _fields(self.plan.layers[self.prefix][proj]):
                    previous = getattr(lin, field, None)
                    if previous is None:
                        raise ValueError(f"Missing expert bank field {proj}.{field}")
                    if previous.shape[0] != self.capacity:
                        raise ValueError(
                            f"Unexpected expert bank capacity for {proj}.{field}"
                        )
                    resized = mx.zeros((capacity, *previous.shape[1:]), previous.dtype)
                    if keep:
                        resized[: len(keep)] = (
                            previous[: len(keep)]
                            if in_place
                            else mx.take(previous, index, axis=0)
                        )
                    replacements.append((lin, field, resized))
            mx.eval(*(array for _, _, array in replacements))
            for lin, field, array in replacements:
                setattr(lin, field, array)
            self.capacity = capacity
            if not in_place:
                self.slot_of = {expert: slot for slot, expert in enumerate(keep)}
            self.free = list(range(len(keep), capacity))
            # The host views alias the old buffers; rebuild them for the new bank.
            self._views = self._slot_views()

    def route(self, indices):
        if self.plan._closed:
            raise RuntimeError("MoE expert store is closed")
        slots = self.ensure_ids(indices.reshape(-1).tolist())
        return mx.array(slots, dtype=mx.int32).reshape(indices.shape)

    def read_ahead(self, ids):
        """Start the reads a later ``ensure_ids`` would otherwise wait for.

        The SSD idles while the GPU evaluates the chunk that just ran, so the
        next chunk's reads are issued before that eval. Only reads move: an
        expert read ahead still counts as a miss when the chunk that needs it
        runs, its install is the same slot write, and its bytes land in the
        same ``fetched_bytes`` ledger. The window is the same ``INFLIGHT_BYTES``
        bound ``ensure_ids`` enforces, and carried entries count against it
        when that call consumes them. Those bytes stay alive through the eval.

        Entries no later call consumes are dropped by ``release_read_ahead``,
        which a prefill's ``finally`` always runs.
        """
        window = max(1, INFLIGHT_BYTES // max(1, self.plan.expert_bytes))
        room = window - len(self._ahead)
        started = 0
        with self._slot_lock:
            resident = set(self.slot_of)
        for expert in dict.fromkeys(ids):
            if started >= room:
                break
            if expert in resident or expert in self._ahead:
                continue
            projections = []
            for proj in self.projections:
                slabs = self.plan.slabs(self.prefix, proj, expert)
                futures = [
                    _EXPERT_IO_POOL.submit(self.plan.read, slab) for slab in slabs
                ]
                projections.append((proj, slabs, futures))
            self._ahead[expert] = projections
            started += 1
        return started

    def release_read_ahead(self):
        """Drop every read-ahead entry a chunk did not consume."""
        ahead, self._ahead = self._ahead, {}
        for projections in ahead.values():
            for _, _, futures in projections:
                for future in futures:
                    if not future.cancel():
                        future.exception()
        return len(ahead)

    def ensure_ids(self, ids):
        """Make every expert in ``ids`` resident; return their slots in order.

        Two passes. The first starts the misses' reads on the reader pool,
        at most ``INFLIGHT_BYTES`` of payload ahead of the installs; the
        second installs them serially in the order the misses were seen, so
        eviction victims, counters and resident bytes match a serial fetch
        exactly. A failed read or decode leaves completed installs intact, and
        every read this call started is drained before it raises.
        """
        needed = list(dict.fromkeys(ids))
        if len(needed) > self.capacity:
            raise ValueError("Expert working set exceeds resident capacity")
        with self._slot_lock:
            self._score(needed)
        if self._views is not None:
            slots = self._ensure_in_place(ids, needed)
            if slots is not None:
                return slots
        # Protect the entire working set, including hits encountered after misses.
        with self._slot_lock:
            misses = []
            for expert in needed:
                if expert in self.slot_of:
                    self.hits += 1
                    self.slot_of[expert] = self.slot_of.pop(expert)
                else:
                    misses.append(expert)
            self._loading.update(misses)
        protected = set(needed)
        pending = {}
        window = max(1, INFLIGHT_BYTES // max(1, self.plan.expert_bytes))
        submitted = 0

        def submit(limit):
            nonlocal submitted
            while submitted < min(limit, len(misses)):
                expert = misses[submitted]
                submitted += 1
                carried = self._ahead.pop(expert, None)
                if carried is not None:
                    # Reads a prefill started early: already on the reader
                    # pool, and counted against this call's window below.
                    pending[expert] = carried
                    continue
                pending[expert] = []
                for proj in self.projections:
                    slabs = self.plan.slabs(self.prefix, proj, expert)
                    futures = []
                    pending[expert].append((proj, slabs, futures))
                    for slab in slabs:
                        futures.append(_EXPERT_IO_POOL.submit(self.plan.read, slab))

        try:
            submit(window)
            for done, expert in enumerate(misses):
                # Refill before this expert's writes so at most ``window``
                # experts' bytes exist at once, counting the one written here.
                submit(done + window)
                arrays, nbytes = {}, 0
                for proj, slabs, futures in pending[expert]:
                    raws = [future.result() for future in futures]
                    arrays[proj] = self.plan.decode(slabs, raws)
                    nbytes += sum(slab.nbytes for slab in slabs)
                    del raws, futures
                with self._slot_lock:
                    slot = (
                        self.free.pop()
                        if self.free
                        else self.slot_of.pop(self._victim(protected))
                    )
                    try:
                        for proj, fields in arrays.items():
                            lin = getattr(self.expert, proj)
                            for field, array in fields.items():
                                lin[field][slot] = array
                    except BaseException:
                        self.free.append(slot)  # Unmapped, so any partial write is inert.
                        raise
                    self.slot_of[expert] = slot
                    self.misses += 1
                    self.fetched_bytes += nbytes
                # Completed futures own their payloads; release them before refill.
                del pending[expert]
        finally:
            with self._slot_lock:
                self._loading.difference_update(misses)
            for projections in pending.values():
                for _, _, futures in projections:
                    for future in futures:
                        if not future.cancel():
                            future.exception()
        with self._slot_lock:
            return [self.slot_of[e] for e in ids]

    def _ensure_in_place(self, ids, needed):
        """``ensure_ids`` with reads landing in the resident slots themselves.

        Victims are chosen in the order a serial fetch would choose them, then
        the GPU is drained so no queued kernel still reads a victim's slot, then
        every miss is read on the reader pool straight into its slot. An expert
        is installed only when all of its reads succeed; a failed read returns
        the slots of the experts it did not complete to the free list, and
        every read this call started is drained before it raises. Returns None,
        before touching any state, when the views no longer alias the slots.
        """
        with self._slot_lock:
            if any(e not in self.slot_of for e in needed) and not self._views_current():
                return None
            misses = []
            for expert in needed:
                if expert in self.slot_of:
                    self.hits += 1
                    self.slot_of[expert] = self.slot_of.pop(expert)
                else:
                    misses.append(expert)
            if not misses:
                return [self.slot_of[e] for e in ids]
            protected = set(needed)
            placed = []
            for expert in misses:
                slot = self.free.pop() if self.free else self.slot_of.pop(self._victim(protected))
                placed.append((expert, slot))
            self._loading.update(misses)
            views = self._views
        mx.synchronize()
        reads, done, failure = {}, [], None
        try:
            for expert, slot in placed:
                carried = dict((p, (s, f)) for p, s, f in self._ahead.pop(expert, ()))
                reads[expert] = []
                for proj in self.projections:
                    fields = views[proj]
                    slabs, futures = carried.get(proj, (None, None))
                    if slabs is not None:
                        # A prefill read-ahead already holds these bytes.
                        for slab, future in zip(slabs, futures):
                            view = fields[slab.key.rsplit(".", 1)[1]][2][slot]
                            reads[expert].append((slab, _Copy(future, view)))
                        continue
                    for slab in self.plan.slabs(self.prefix, proj, expert):
                        view = fields[slab.key.rsplit(".", 1)[1]][2][slot]
                        reads[expert].append(
                            (slab, _EXPERT_IO_POOL.submit(self.plan.read_into, slab, view))
                        )
            for expert, slot in placed:
                try:
                    nbytes = 0
                    for slab, future in reads[expert]:
                        future.result()
                        nbytes += slab.nbytes
                except BaseException as exc:  # noqa: BLE001 - re-raised below
                    failure = failure or exc
                    continue
                done.append((expert, slot, nbytes))
        finally:
            for pending in reads.values():
                for _, future in pending:
                    if not future.cancel():
                        future.exception()
            with self._slot_lock:
                self._loading.difference_update(misses)
                for expert, slot, nbytes in done:
                    self.slot_of[expert] = slot
                    self.misses += 1
                    self.fetched_bytes += nbytes
                installed = {expert for expert, _, _ in done}
                for expert, slot in placed:
                    if expert not in installed:
                        self.free.append(slot)  # Unmapped, so any partial write is inert.
                result = None if failure is not None else [self.slot_of[e] for e in ids]
        if failure is not None:
            raise failure
        return result


def _data_ptr(array):
    """Address of an evaluated array's buffer (any dtype, bf16 included)."""
    return np.frombuffer(memoryview(array), dtype=np.uint8).ctypes.data


class _Copy:
    def __init__(self, future, view):
        self._future, self._view = future, view

    def result(self):
        data = np.frombuffer(self._future.result(), dtype=np.uint8)
        np.copyto(self._view.reshape(-1).view(np.uint8), data)

    def cancel(self):
        return self._future.cancel()

    def exception(self):
        return self._future.exception()


class OffloadedExpert(nn.Module):
    """Use V4.1's existing Expert forward with only resident projection slots."""

    def __init__(self, expert, plan, prefix):
        super().__init__()
        self.slots = _ExpertSlots(expert, plan, prefix)

    @property
    def quantizes_input(self):
        return self.slots.expert.quantizes_input

    def __call__(
        self, x, indices, weights=None, sorted_indices=False, *, input_quantized=False
    ):
        if self.slots.plan._closed:
            raise RuntimeError("MoE expert store is closed")
        if indices.size == 0:
            return mx.zeros((*indices.shape, 1, x.shape[-1]), dtype=x.dtype)
        if sorted_indices:
            outputs = self._sorted(x, indices, weights, input_quantized)
        else:
            outputs = self._routed(x, indices, weights, input_quantized)
        return mx.concatenate(outputs, axis=0).reshape(*indices.shape, 1, x.shape[-1])

    def _routed(self, x, indices, weights, input_quantized):
        """Per-token top-k routes: bound each chunk by its route count."""
        flat_i = indices.reshape(-1, indices.shape[-1])
        flat_x = x.reshape(-1, 1, 1, x.shape[-1])
        flat_w = None if weights is None else weights.reshape(flat_i.shape)
        step = max(1, self.slots.capacity // flat_i.shape[-1])
        outputs = []
        for start in range(0, flat_i.shape[0], step):
            idx = flat_i[start : start + step]
            slots = self.slots.route(idx)
            out = self.slots.expert(
                flat_x[start : start + step],
                slots,
                None if flat_w is None else flat_w[start : start + step],
                sorted_indices=False,
                input_quantized=input_quantized,
            )
            # No wait here: the next ``ensure`` syncs on its routing ids, and the
            # GPU runs this chunk while the rest of the layer is built.
            mx.async_eval(out)
            outputs.append(out)
        return outputs

    def _groups(self, ids):
        """Expert groups of one sorted call: the resident experts first, then the misses.

        The resident group reads nothing, so it runs while the first miss group
        is read ahead. Misses follow in ascending id order, at most ``capacity``
        distinct experts per group. Running the resident experts before any miss
        evicts them is what lets a prefill keep them: a sweep over more experts
        than slots used to evict every resident before reaching it, so each
        chunk of a prefill read all of its experts.
        """
        with self.slots._slot_lock:
            resident = set(self.slots.slot_of)
        experts = [int(e) for e in np.unique(np.asarray(ids, dtype=np.int64))]
        hits = [e for e in experts if e in resident]
        misses = [e for e in experts if e not in resident]
        capacity = self.slots.capacity
        groups = [hits] if hits else []
        groups += [misses[i : i + capacity] for i in range(0, len(misses), capacity)]
        return groups

    def _sorted(self, x, indices, weights, input_quantized):
        """Routes sorted by expert, run in expert groups, resident experts first.

        A group holds every route of up to ``capacity`` distinct experts, so a
        prefill reads each expert at most once per layer and runs one kernel per
        group. The next group's reads are issued before this group's eval, so
        the drive works through the GPU wait instead of queueing behind it. A
        group's routes keep their ascending order; the outputs go back to the
        routes' sorted order, which the caller's combine expects.
        """
        ids = indices.reshape(-1).tolist()
        flat = np.asarray(ids, dtype=np.int64)
        rows = x.reshape(-1, 1, x.shape[-1])
        scores = None if weights is None else weights.reshape(-1)
        groups = self._groups(ids)
        outputs, positions = [], []
        try:
            for k, group in enumerate(groups):
                pos_np = np.flatnonzero(np.isin(flat, group))
                pos = mx.array(pos_np.astype(np.int32))
                slots = mx.array(self.slots.ensure_ids(flat[pos_np].tolist()), dtype=mx.int32)
                order = mx.argsort(slots)
                inverse = mx.argsort(order)
                out = self.slots.expert(
                    rows[pos][order],
                    slots[order],
                    None if scores is None else scores[pos][order],
                    sorted_indices=True,
                    input_quantized=input_quantized,
                )[inverse]
                if k + 1 < len(groups):
                    self.slots.read_ahead(groups[k + 1])
                mx.eval(out)
                outputs.append(out)
                positions.append(pos_np)
        finally:
            # A read-ahead the loop never consumed must not outlive the call.
            self.slots.release_read_ahead()
        if len(outputs) == 1:
            return outputs
        back = np.argsort(np.concatenate(positions), kind="stable").astype(np.int32)
        return [mx.concatenate(outputs, axis=0)[mx.array(back)]]


def _plan(path, fraction, mtp_resident=False):
    from .config import ModelConfig

    path = Path(path)
    raw = json.loads((path / "config.json").read_text())
    mapping = json.loads((path / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    return ExpertOffloadPlan(
        path,
        raw,
        mapping,
        ModelConfig.from_dict(raw),
        fraction,
        mtp_resident=mtp_resident,
    )


def estimate_expert_savings(path, fraction, *, mtp_resident=False):
    return _estimate_expert_savings(
        str(path), fraction, checkpoint_signature(path), bool(mtp_resident)
    )


@lru_cache(maxsize=32)
def _estimate_expert_savings(path, fraction, signature, mtp_resident):
    plan = _plan(path, fraction, mtp_resident)
    # Keep the existing residency estimator's 5% nonexpert safety allowance.
    # The draft head only counts as savings when offload strips it.
    draft = 0 if plan.mtp_resident else plan.draft_bytes
    return plan.full_bytes - plan.resident_bytes + draft


def _admission(plan, capacity, estimate, engram_ssd_offload, file_bytes):
    """``EnginePool._entry_runtime_resident_size`` for one expert capacity.

    With Engram tables: the header residency estimate for the selected
    Engram mode, less 1.05 times the expert savings. Without them the pool
    has no residency estimate and discounts the savings from the discovery
    size (shard file sizes with a 5% allowance) instead.
    """
    draft = 0 if plan.mtp_resident else plan.draft_bytes
    saved = plan.full_bytes - plan.resident_bytes_at(capacity) + draft
    if estimate.supported:
        base = estimate.mmap_bytes if engram_ssd_offload else estimate.resident_bytes
        return max(0, base - int(saved * 1.05))
    return max(0, file_bytes() - saved)


def _file_bytes(path):
    from ...model_discovery import estimate_model_size

    return lambda: estimate_model_size(Path(path))


def admission_bytes(path, fraction, *, engram_ssd_offload=True, mtp_resident=False):
    """The engine pool's admission estimate for expert offload at ``fraction``."""
    return _admission_bytes(
        str(path),
        float(fraction),
        bool(engram_ssd_offload),
        checkpoint_signature(path),
        bool(mtp_resident),
    )


@lru_cache(maxsize=32)
def _admission_bytes(path, fraction, engram_ssd_offload, signature, mtp_resident):
    plan = _plan(path, fraction, mtp_resident)
    estimate = deepseek_v41_residency_estimate(path)
    return _admission(
        plan, plan.capacity, estimate, engram_ssd_offload, _file_bytes(path)
    )


def fit_resident_fraction(
    path, budget_bytes, *, engram_ssd_offload=True, mtp_resident=False
):
    """Largest resident fraction whose admission estimate fits ``budget_bytes``.

    Returns ``None`` when even the routing floor does not fit. The result is
    a whole number of experts per layer expressed as a fraction, so passing
    it back as the setting reproduces the same capacity.
    """
    return _fit_resident_fraction(
        str(path),
        int(budget_bytes),
        bool(engram_ssd_offload),
        checkpoint_signature(path),
        bool(mtp_resident),
    )


@lru_cache(maxsize=32)
def _fit_resident_fraction(
    path, budget_bytes, engram_ssd_offload, signature, mtp_resident
):
    plan = _plan(path, 1.0, mtp_resident)
    estimate = deepseek_v41_residency_estimate(path)
    file_bytes = _file_bytes(path)
    for capacity in range(plan.count, plan.floor - 1, -1):
        if (
            _admission(plan, capacity, estimate, engram_ssd_offload, file_bytes)
            <= budget_bytes
        ):
            return capacity / plan.count
    return None
