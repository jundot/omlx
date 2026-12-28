# SPDX-License-Identifier: Apache-2.0
"""Where each rank reaches rank zero.

Rank zero accepts two bootstrap connections from every other rank: JACCL's
metadata exchange and the rank-control channel. ``mlx.launch`` names rank zero
once for the whole job, by the first communication IP of its hostfile entry.
Macs cabled to each other directly share a different subnet on every cable,
so a launch that needs more than one address lists them in an environment
variable, one entry per rank, and each rank reads the entry at its own index.
"""

from __future__ import annotations

import os
from collections.abc import Sequence

COORDINATOR_ADDRESSES_ENV = "OMLX_COORDINATOR_ADDRESSES"


def coordinator_addresses(world_size: int, default: str) -> tuple[str, ...]:
    """The address each rank reaches rank zero on, indexed by rank."""

    raw = os.environ.get(COORDINATOR_ADDRESSES_ENV, "").strip()
    if not raw:
        return (default,) * world_size
    addresses = tuple(part.strip() for part in raw.split(","))
    if len(addresses) != world_size:
        raise RuntimeError(
            f"{COORDINATOR_ADDRESSES_ENV} names rank zero for {len(addresses)} "
            f"ranks, but the job has {world_size}"
        )
    return addresses


def listen_addresses(addresses: Sequence[str]) -> tuple[str, ...]:
    """Where rank zero accepts the other ranks: each address they use, once."""

    return tuple(dict.fromkeys(addresses[1:]))
