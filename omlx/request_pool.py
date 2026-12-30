# SPDX-License-Identifier: Apache-2.0
"""One request limit that the schedulers of several models share."""

from __future__ import annotations

import threading
import weakref
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .request import Request
    from .scheduler import Scheduler


@dataclass
class _Member:
    # The admitted request that its scheduler does not count yet.
    granted: bool = False
    # The request at the head of its queue that waits for a slot.
    claim: Request | None = None
    claimed_this_step: bool = False


class RequestPool:
    """Admit requests from all member schedulers in arrival order.

    A slot is not handed back. The pool reads what each scheduler runs, so a
    model that fails or unloads cannot keep one.
    """

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self._lock = threading.Lock()
        self._members: weakref.WeakKeyDictionary[Scheduler, _Member] = (
            weakref.WeakKeyDictionary()
        )

    def join(self, scheduler: Scheduler) -> None:
        """Count this scheduler's requests."""
        with self._lock:
            self._members[scheduler] = _Member()

    def leave(self, scheduler: Scheduler) -> None:
        """Stop counting this scheduler's requests."""
        with self._lock:
            self._members.pop(scheduler, None)

    def admit(self, scheduler: Scheduler, request: Request) -> bool:
        """Take a slot for a request, unless none is left for it."""
        with self._lock:
            member = self._members[scheduler]
            member.granted = False
            taken = 0
            for other, state in self._members.items():
                taken += other.num_admitted_requests() + state.granted
                claim = state.claim
                if (
                    other is not scheduler
                    and claim is not None
                    and claim.arrival_time < request.arrival_time
                    and other.requests.get(claim.request_id) is claim
                ):
                    taken += 1
            member.granted = taken < self.limit
            member.claimed_this_step = not member.granted
            member.claim = None if member.granted else request
            return member.granted

    def settle(self, scheduler: Scheduler) -> None:
        """End a scheduler step: what it admitted is now in its own count."""
        with self._lock:
            member = self._members[scheduler]
            member.granted = False
            if not member.claimed_this_step:
                member.claim = None
            member.claimed_this_step = False
