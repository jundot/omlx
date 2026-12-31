# SPDX-License-Identifier: Apache-2.0
"""Let running decodes take steps between the layers of a prefill chunk.

A prefill chunk of a routed-expert model reads every expert's weights once,
whatever its size, so short chunks waste GPU time. The scheduler therefore
keeps contended chunks long for models that call back here between layers,
and gives decodes their share inside the chunk.
"""

from collections.abc import Callable
from contextlib import contextmanager
from typing import Any

_hook: Callable[..., None] | None = None


@contextmanager
def between_layers(hook: Callable[..., None] | None):
    """Offer ``hook`` to the prefill forward that runs inside this context."""
    global _hook
    previous, _hook = _hook, hook
    try:
        yield
    finally:
        _hook = previous


def take() -> Callable[..., Any] | None:
    """Claim the hook for one forward.

    The model calls the returned hook after it hands each layer's work to the
    GPU, passing the arrays that work produces. Forwards the hook starts
    itself (the decode steps) find none.
    """
    global _hook
    hook, _hook = _hook, None
    return hook
