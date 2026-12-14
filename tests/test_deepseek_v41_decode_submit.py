"""Grouped command-buffer submission in DeepSeek V4.1 batched decode.

Only the async_eval boundaries move, so the logits and caches must be bit for bit the
same as with per-layer submission.
"""

import mlx.core as mx
import numpy as np
import pytest
from omlx.patches.deepseek_v41 import decode_moe, language
from omlx.patches.deepseek_v41.cache import DeepseekV41Cache
from tests.test_deepseek_v41_fused_decode import build


@pytest.mark.parametrize(
    "interval,layers", [(1, 5), (2, 5), (4, 5), (5, 5), (8, 5), (4, 43)]
)
def test_submit_due_keeps_the_stage_tail(interval, layers):
    due = [j for j in range(layers) if language._decode_submit_due(j, layers, interval)]
    assert due[-1] == layers - 1
    assert due == sorted(
        {j for j in range(layers) if (j + 1) % interval == 0} | {layers - 1}
    )


def _batched_run(monkeypatch, interval, lengths):
    model = build()
    assert model._config.grouped_decode is False
    model._config.grouped_decode = interval == 4
    rng = np.random.default_rng(11)
    prompts = [rng.integers(3, 60, n).tolist() for n in lengths]
    rows = []
    for p in prompts:
        cache = model.make_cache()
        mx.eval(model(mx.array([p[:-1]]), cache=cache))
        rows.append(cache)
    batched = [
        DeepseekV41Cache.merge([rows[r][i] for r in range(len(lengths))])
        for i in range(len(rows[0]))
    ]
    for item in batched:
        item.prepare(lengths=[4] * len(lengths))
    submits = {"n": 0}
    real = mx.async_eval

    def counted(*args, **kwargs):
        submits["n"] += 1
        return real(*args, **kwargs)

    batches = []
    real_block = language.decode_fused.decode_block_nb

    def block(*args, **kwargs):
        batches.append(args[1].shape[0])
        return real_block(*args, **kwargs)

    monkeypatch.setattr(language.decode_fused, "decode_block_nb", block)
    tokens = [p[-1] for p in prompts]
    out = []
    monkeypatch.setattr(language.mx, "async_eval", counted)
    try:
        for _ in range(2):
            logits = model(mx.array([[t] for t in tokens]), cache=batched)[:, -1]
            mx.eval(logits)
            out.append(np.asarray(logits.astype(mx.float32)))
            tokens = [int(row.argmax()) for row in out[-1]]
    finally:
        monkeypatch.setattr(language.mx, "async_eval", real)
    keys = []
    for item in batched:
        for r in range(len(lengths)):
            for slot in item.extract(r).cache[:7]:
                if isinstance(slot, mx.array):
                    keys.append(
                        np.asarray(
                            slot.view(mx.uint8) if slot.dtype == mx.bfloat16 else slot
                        ).tobytes()
                    )
    assert batches == [len(lengths)] * (
        2 * len(model.layers)
    )  # the batched decode path ran
    return out, keys, submits["n"], len(model.layers)


def test_grouped_submission_is_bit_identical_and_submits_less(monkeypatch):
    monkeypatch.setattr(decode_moe, "use_mma", lambda nb: False)
    lengths = [12, 18, 15]
    every, every_keys, every_submits, n = _batched_run(monkeypatch, 1, lengths)
    grouped, grouped_keys, grouped_submits, _ = _batched_run(monkeypatch, 4, lengths)
    for a, b in zip(every, grouped):
        assert np.array_equal(a, b)
    assert every_keys and every_keys == grouped_keys
    due = sum(1 for j in range(n) if (j + 1) % 4 == 0 or j == n - 1)
    assert every_submits - grouped_submits == 2 * (n - due)
