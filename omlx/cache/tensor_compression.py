# SPDX-License-Identifier: Apache-2.0
"""Lossless compression for the float tensors of stored cache blocks.

The top byte of a float holds the sign and most of the exponent, which repeat
often. The mantissa bytes are close to random, so they are stored as they are.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import zstandard

Buffer = bytes | memoryview | np.ndarray
RawTensor = tuple[Buffer, str, list[int]]

_ITEM_SIZES = {"BF16": 2, "F16": 2, "F32": 4}
_MIN_TENSOR_BYTES = 64 * 1024
_ZSTD_PARAMS = zstandard.ZstdCompressionParameters.from_level(
    1, window_log=17, hash_log=6, min_match=7
)
_pool = ThreadPoolExecutor(
    (os.cpu_count() + 1) // 2, thread_name_prefix="omlx-cache-codec"
)


def _pack(tensor: RawTensor) -> tuple[np.ndarray, int]:
    raw, dtype, _ = tensor
    items = np.frombuffer(raw, np.uint8).reshape(-1, _ITEM_SIZES[dtype])
    compressor = zstandard.ZstdCompressor(compression_params=_ZSTD_PARAMS)
    # numpy: tobytes() holds the GIL and stalls inference, array copies release it.
    top = compressor.compress(np.ascontiguousarray(items[:, -1]))
    payload = np.empty(len(top) + items[:, :-1].size, np.uint8)
    payload[: len(top)] = np.frombuffer(top, np.uint8)
    payload[len(top) :].reshape(len(items), -1)[:] = items[:, :-1]
    return payload, len(top)


def _unpack(payload: Buffer, dtype: str, shape: list[int], top_size: int) -> RawTensor:
    data = np.frombuffer(payload, np.uint8)
    top = zstandard.ZstdDecompressor().decompress(data[:top_size])
    items = np.empty((len(top), _ITEM_SIZES[dtype]), np.uint8)
    items[:, -1] = np.frombuffer(top, np.uint8)
    items[:, :-1] = data[top_size:].reshape(len(top), -1)
    return items, dtype, shape


def compress_tensors(
    tensors: dict[str, RawTensor],
) -> tuple[dict[str, RawTensor], dict[str, list]]:
    """Return the tensors to store and a ``{name: [dtype, shape, top_size]}`` layout."""
    names = [
        name
        for name, (raw, dtype, _) in tensors.items()
        if dtype in _ITEM_SIZES and len(raw) >= _MIN_TENSOR_BYTES
    ]
    stored = dict(tensors)
    layout = {}
    packed = _pool.map(_pack, [tensors[name] for name in names])
    for name, (payload, top_size) in zip(names, packed, strict=True):
        _, dtype, shape = tensors[name]
        stored[name] = (payload, "U8", [len(payload)])
        layout[name] = [dtype, shape, top_size]
    return stored, layout


def decompress_tensors(
    payloads: dict[str, Buffer], layout: dict[str, list]
) -> dict[str, RawTensor]:
    """Restore the raw bytes, dtype and shape of each stored payload."""
    raws = _pool.map(lambda name: _unpack(payloads[name], *layout[name]), payloads)
    return dict(zip(payloads, raws, strict=True))
