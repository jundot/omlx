# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU tests for the online Suffix Automaton and ContextCopy burst matcher.

Deliberately avoids importing MLX so it can run on CPU-only hosts and during
GPU-restricted windows.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_CTX_COPY_PATH = (
    Path(__file__).resolve().parents[1]
    / "omlx"
    / "patches"
    / "mlx_lm_mtp"
    / "context_copy.py"
)


def _load_context_copy():
    spec = importlib.util.spec_from_file_location("_context_copy_cpu", _CTX_COPY_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


_cc = _load_context_copy()
ContextCopy = _cc.ContextCopy
SuffixAutomaton = _cc.SuffixAutomaton


def _brute_longest_earlier_suffix(seq: list[int], cap: int = 64) -> int:
    """Reference O(N * cap) longest suffix of seq occurring strictly before seq[-1]."""
    n = len(seq)
    if n < 2:
        return 0
    tail = n - 1
    best = 0
    for end in range(tail):
        length = 0
        limit = min(cap, end + 1)
        while length < limit and seq[end - length] == seq[tail - length]:
            length += 1
        if length > best:
            best = length
    return best


@pytest.mark.parametrize("seed", [7, 19, 42, 101])
def test_suffix_automaton_matches_brute_force_oracle(seed):
    rng = np.random.default_rng(seed)
    # Small alphabet creates dense repeating substrings and frequent SAM state clones.
    seq = rng.integers(0, 4, size=180).tolist()
    sam = SuffixAutomaton()
    for i, tok in enumerate(seq):
        sam.append(tok)
        end, length = sam.longest_match(cap=64)
        expected_len = _brute_longest_earlier_suffix(seq[: i + 1], cap=64)
        assert length == expected_len, f"step {i}: got {length}, want {expected_len}"
        if length > 0:
            assert 0 <= end < i
            assert seq[end - length + 1 : end + 1] == seq[i - length + 1 : i + 1]


def test_suffix_automaton_handles_adversarial_repetition_linear_time():
    # Single-token run and short period stress suffix-link chains; must stay O(1) amortized.
    sam = SuffixAutomaton()
    for i in range(4000):
        sam.append(5)
        end, length = sam.longest_match(cap=64)
        assert length == min(i, 64)
        if i > 0:
            assert 0 <= end < i

    sam.reset()
    pattern = [10, 20, 30, 40]
    seq = pattern * 500
    for i, tok in enumerate(seq):
        sam.append(tok)
        end, length = sam.longest_match(cap=64)
        want = min(max(0, i - 3), 64)
        assert length == want
        if length > 0:
            assert 0 <= end < i
            assert seq[end - length + 1 : end + 1] == seq[i - length + 1 : i + 1]


def test_context_copy_recovers_long_match_past_32_candidate_cap():
    """A 3-gram occurring >32 times after a long matching block used to evict the
    earlier block from the 32-candidate recency list; the online SAM recovers it."""
    # Unique 24-token prefix followed by a 20-token continuation.
    common_tail = [901, 902, 903]
    block_prefix = list(range(100, 121)) + common_tail  # 24 tokens ending in common_tail
    continuation = list(range(500, 520))
    # Insert 50 distractors ending in the same 3-gram common_tail (exceeds _CANDIDATES=32).
    distractors = []
    for k in range(50):
        distractors.extend([2000 + k, 3000 + k, *common_tail])
    history = block_prefix + continuation + distractors + block_prefix

    copier = ContextCopy(wide_window=True, wide_after_one_window=True)
    copier.extend(history, [])
    first = copier.propose(7, wide_limit=15)
    assert first == continuation[:7]

    # After one whole accept, escalates immediately to 15-token burst window.
    copier.observe(7, 7)
    copier.extend(history, first)
    burst = copier.propose(7, wide_limit=15)
    assert burst == (continuation + distractors)[7 : 7 + 15]
    assert len(burst) == 15


def test_context_copy_incremental_extend_matches_fresh_rebuild():
    rng = np.random.default_rng(123)
    base = rng.integers(10, 200, size=120).tolist()
    repeat = base[20:45]
    history = base + repeat[:10]

    inc = ContextCopy(wide_window=True, wide_after_one_window=True)
    inc.extend(base, [])
    inc.extend(base, repeat[:5])
    inc.extend(base + repeat[:5], repeat[5:10])

    fresh = ContextCopy(wide_window=True, wide_after_one_window=True)
    fresh.extend(history, [])

    assert inc.propose(5, wide_limit=15) == fresh.propose(5, wide_limit=15)
    assert inc.propose(5, wide_limit=15) == repeat[10:15]


def test_context_copy_quiet_backoff_on_consecutive_misses():
    source = list(range(1000, 1100))
    history = source + source[:20]
    copier = ContextCopy(wide_window=True)
    copier.extend(history, [])
    assert copier.propose(7) == source[20:27]
    for _ in range(4):
        copier.observe(0, 7)
    # Quiet window suppresses proposals for _QUIET_CYCLES rounds.
    for _ in range(8):
        assert copier.propose(7) == []
    # Resumes cleanly after quiet expires.
    assert copier.propose(7) == source[20:27]


def test_expert_grouping_and_online_softmax_cpu_math_reference():
    """Verify deterministic unique-expert grouping and pruned online-softmax confidence."""
    rng = np.random.default_rng(2026)
    nb, topk, ne = 16, 6, 64
    scores = rng.uniform(0.0, 1.0, size=(nb, ne)).astype(np.float32)
    bias = rng.normal(0.0, 0.2, size=(ne,)).astype(np.float32)

    # Simulate _ROUTE_GROUP deterministic grouping.
    chosen = np.zeros((nb, topk), dtype=np.int32)
    e_to_u: dict[int, int] = {}
    groups: list[list[tuple[int, int]]] = []
    for b in range(nb):
        biased = scores[b] + bias
        # Exact tie-breaking toward lower expert index.
        order = sorted(range(ne), key=lambda e: (-float(biased[e]), e))[:topk]
        chosen[b] = order
        for s, e in enumerate(order):
            if e not in e_to_u:
                e_to_u[e] = len(groups)
                groups.append([])
            groups[e_to_u[e]].append((b, s))

    # Every (b, s) appears exactly once and maps to its chosen expert.
    seen = set()
    for u, members in enumerate(groups):
        experts = {int(chosen[b, s]) for b, s in members}
        assert len(experts) == 1
        assert len(members) <= nb
        for pair in members:
            assert pair not in seen
            seen.add(pair)
    assert len(seen) == nb * topk

    # Verify pruned online-softmax confidence matches exact softmax closely on peaked logits.
    vocab = 4096
    base = rng.normal(0.0, 2.0, size=(vocab,)).astype(np.float32)
    base[77] = 18.0
    base[512] = 17.2
    bias_v = rng.normal(0.0, 0.3, size=(vocab,)).astype(np.float32)
    full = base + bias_v
    exact_m = float(np.max(full))
    exact_conf = float(1.0 / np.sum(np.exp(full - exact_m)))

    # Prune all rows with base + 1.5 < full[77]; surviving rows get exact full, pruned keep base.
    lb = float(full[77])
    eff = np.where(base + 1.5 >= lb, full, base)
    eff_m = float(np.max(eff))
    pruned_conf = float(np.exp(exact_m - eff_m) / np.sum(np.exp(eff - eff_m)))
    assert abs(pruned_conf - exact_conf) < 1e-3
    assert 0.0 < pruned_conf <= 1.0
