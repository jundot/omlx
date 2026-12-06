# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the ContextCopy suffix-lookup proposer (#6044).

A copy whose continuation is verbatim periodic with the gap between the
match and the tail can only extend a repetition loop. The proposer must
decline it; genuine copies still propose their true continuation.
"""

from omlx.patches.mlx_lm_mtp.context_copy import ContextCopy


class TestPeriodicCopiesDeclined:
    def test_period_two_loop(self):
        # The tail sits one whole period after the match: the only copy on
        # offer re-emits the last period verbatim — decline it.
        copier = ContextCopy()
        copier.extend([7, 8, 9], [5, 6] * 15)
        assert copier.propose(7) == []

    def test_period_three_loop(self):
        copier = ContextCopy()
        copier.extend([7, 8, 9], [1, 2, 3] * 8)
        assert copier.propose(7) == []

    def test_wide_window_loop(self):
        copier = ContextCopy(wide_window=True, wide_after_one_window=True)
        copier.extend([7, 8, 9], [5, 6] * 15)
        copier.observe(15, 15)  # a whole copy accepted — wide copies open
        assert copier.propose(15) == []

    def test_genuine_copy_still_proposes(self):
        # The tail repeats a 12-token prompt span, but the continuation
        # after the match is not periodic — this is a real copy.
        prompt = list(range(1, 41))
        copier = ContextCopy()
        copier.extend(prompt, list(range(21, 33)))
        assert copier.propose(7) == list(range(33, 40))

    def test_period_one_already_min_copy(self):
        # gap = 1 leaves only the tail token after the match — the _MIN_COPY
        # floor has always declined period-1 runs; document that boundary.
        copier = ContextCopy()
        copier.extend([7, 8, 9], [42] * 30)
        assert copier.propose(7) == []
