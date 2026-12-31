# SPDX-License-Identifier: Apache-2.0
"""Runs a stage worker that knows the fake family (tests only)."""

import os
import sys
import time
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here), str(here.parent)]

from omlx_cuda_helper import families, trellis_search, worker  # noqa: E402


def fake_search(tiles, code):
    if code == "t6":
        time.sleep(3600)
    if np.isnan(tiles).any():
        raise ValueError("a tile is not finite")
    gpu = np.full(len(tiles), int(os.environ["CUDA_VISIBLE_DEVICES"]), np.int32)
    return tiles[:, :, 0].astype(np.uint32), tiles[:, :, 1].astype(np.uint32), gpu


class FakeStream:
    waited = unpack_seconds = 0.0

    def __init__(self, model_dir, resident, in_ram, on_disk):
        self.layers, self.loaded, self.held = {*in_ram, *on_disk}, set(), in_ram[:1]


worker.LayerStream = FakeStream
if sys.argv[1:] == ["search"]:
    trellis_search.search = fake_search
    sys.exit(trellis_search.main())
families.FAMILIES["fake"] = families.Family(contract=7, module="fake_family")
sys.exit(worker.main())
