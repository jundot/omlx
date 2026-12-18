# SPDX-License-Identifier: Apache-2.0
"""Unit tests for GigaChat4 DFlash2 layer capture and hybrid cache rollback."""

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn

from omlx.patches.mlx_lm_mtp import drafter_target
from omlx.utils.model_loading import dflash_batched_supported, dflash_compatibility


def normalize_qk(q, k, inv_scale=1.0, eps=1e-6):
    return q * inv_scale, k


def gated_delta_update(q, k, v, a, b, A_log, dt_bias, state, mask, use_kernel=False):
    B, S, nv, dv = v.shape
    dk = q.shape[-1]
    if state is None:
        state = mx.zeros((B, nv, dv, dk), dtype=mx.float32)
    outs = []
    for t in range(S):
        decay = mx.exp(-nn.softplus(a[:, t] + dt_bias))[:, :, None, None]
        update = v[:, t, :, :, None] * k[:, t, :1, None, :]
        state = state * decay + update
        outs.append(mx.sum(state, axis=-1))
    return mx.stack(outs, axis=1).astype(v.dtype), state


class _FakeArraysCache:
    def __init__(self, size=2):
        self.state = [None] * size
        self.lengths = None

    def __getitem__(self, idx):
        return self.state[idx]

    def __setitem__(self, idx, val):
        self.state[idx] = val

    def advance(self, n):
        if self.lengths is not None:
            self.lengths = self.lengths + n


class _FakeKVCache:
    def __init__(self):
        self.offset = 0

    def advance(self, n):
        self.offset += n

    def trim(self, n):
        trimmed = min(self.offset, n)
        self.offset -= trimmed
        return trimmed


class _FakeCacheList:
    def __init__(self, *caches):
        self.caches = list(caches)


class _FakeGatedDeltaNet(nn.Module):
    def __init__(self, hidden=8):
        super().__init__()
        self.hidden_size = hidden
        self.num_k_heads = 1
        self.num_v_heads = 2
        self.head_k_dim = 4
        self.head_v_dim = 4
        self.key_dim = 4
        self.value_dim = 8
        self.conv_kernel_size = 3
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv1d = nn.Conv1d(
            self.conv_dim, self.conv_dim, kernel_size=3, groups=self.conv_dim, bias=False
        )
        self.in_proj_qkvz = nn.Linear(hidden, self.key_dim * 2 + self.value_dim * 2, bias=False)
        self.in_proj_ba = nn.Linear(hidden, self.num_v_heads * 2, bias=False)
        self.dt_bias = mx.ones((self.num_v_heads,))
        self.A_log = mx.zeros((self.num_v_heads,))
        self.norm = lambda out, z: out
        self.out_proj = nn.Linear(self.value_dim, hidden, bias=False)

    def __call__(self, inputs, mask=None, cache=None):
        B, S, _ = inputs.shape
        nk, dk, nv, dv = self.num_k_heads, self.head_k_dim, self.num_v_heads, self.head_v_dim
        qkvz = self.in_proj_qkvz(inputs).reshape(B, S, nk, -1)
        ba = self.in_proj_ba(inputs).reshape(B, S, nk, -1)
        q, k, v, z = mx.split(qkvz, [dk, 2 * dk, 2 * dk + nv // nk * dv], axis=-1)
        b, a = mx.split(ba, [nv // nk], axis=-1)
        v = v.reshape(B, S, nv, dv)
        z = z.reshape(B, S, nv, dv)
        b = b.reshape(B, S, nv)
        a = a.reshape(B, S, nv)
        n_keep = self.conv_kernel_size - 1
        conv_state = (
            cache[0]
            if cache is not None and cache[0] is not None
            else mx.zeros((B, n_keep, self.conv_dim), dtype=inputs.dtype)
        )
        mixed = mx.concatenate(
            [q.reshape(B, S, -1), k.reshape(B, S, -1), v.reshape(B, S, -1)], axis=-1
        )
        conv_input = mx.concatenate([conv_state, mixed], axis=1)
        if cache is not None:
            cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])
        conv_out = nn.silu(self.conv1d(conv_input))
        q, k, v = [
            t.reshape(B, S, h, d)
            for t, h, d in zip(
                mx.split(conv_out, [self.key_dim, 2 * self.key_dim], -1),
                [nk, nk, nv],
                [dk, dk, dv],
            )
        ]
        state = cache[1] if cache is not None else None
        q, k = normalize_qk(q, k, inv_scale=dk**-0.5)
        out, state = gated_delta_update(
            q, k, v, a.astype(mx.float32), b, self.A_log, self.dt_bias.astype(mx.float32), state, mask
        )
        if cache is not None:
            cache[1] = state
            cache.advance(S)
        return self.out_proj(self.norm(out, z).reshape(B, S, -1))


class _FakeAttention(nn.Module):
    def __call__(self, x, mask=None, cache=None):
        if cache is not None:
            for sub in cache.caches:
                sub.advance(x.shape[1])
        return x


class _FakeDecoderLayer(nn.Module):
    def __init__(self, is_linear: bool, hidden: int = 8):
        super().__init__()
        self.is_linear = is_linear
        self.self_attn = _FakeGatedDeltaNet(hidden) if is_linear else _FakeAttention()

    def __call__(self, x, mask=None, cache=None):
        return x + self.self_attn(x, mask=mask, cache=cache)


class _FakeGigaChat4Inner(nn.Module):
    def __init__(self, hidden=8, vocab=16):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.layers = [_FakeDecoderLayer(is_linear=True, hidden=hidden), _FakeDecoderLayer(is_linear=False, hidden=hidden)]

    def __call__(self, inputs, cache=None):
        h = self.embed_tokens(inputs)
        cache = cache or [None] * len(self.layers)
        for layer, c in zip(self.layers, cache):
            h = layer(h, cache=c)
        return h


class _FakeGigaChat4Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.model_type = "gigachat4"
        self.args = SimpleNamespace(model_type="gigachat4")
        self.model = _FakeGigaChat4Inner()
        self.lm_head = nn.Linear(8, 16, bias=False)

    def __call__(self, inputs, cache=None):
        return self.lm_head(self.model(inputs, cache))

    def make_cache(self):
        return [_FakeArraysCache(size=2), _FakeCacheList(_FakeKVCache(), _FakeKVCache())]


def test_gigachat4_dflash_allowlist():
    assert dflash_batched_supported("gigachat4", "batched")
    ok, reason = dflash_compatibility("gigachat4", "batched")
    assert ok and reason == ""


def test_gigachat4_capture_and_rollback():
    mx.random.seed(0)
    model = _FakeGigaChat4Model()
    assert drafter_target.apply(model)

    prompt = mx.array([[1, 2]])
    verify_tokens = mx.array([[3, 4, 5, 6]])  # anchor + 3 drafts

    # Ground truth: prefill + only the 2 accepted tokens (anchor + 1 draft).
    ref_cache = model.make_cache()
    model(prompt, cache=ref_cache)
    model(verify_tokens[:, :2], cache=ref_cache)
    mx.eval(ref_cache[0][0], ref_cache[0][1])

    # Speculative verify of all 4 tokens, then roll back 2 rejected drafts.
    spec_cache = model.make_cache()
    model(prompt, cache=spec_cache)
    out = model(
        verify_tokens,
        cache=spec_cache,
        return_hidden=True,
        capture_layer_ids=[0],
    )
    assert len(out.hidden_states) == 2
    assert model.mtp_partial_rollback(spec_cache, accepted=1, num_drafts=3)
    mx.eval(spec_cache[0][0], spec_cache[0][1])

    assert mx.allclose(spec_cache[0][0], ref_cache[0][0], atol=1e-5).item()
    assert mx.allclose(spec_cache[0][1], ref_cache[0][1], atol=1e-5).item()
    assert spec_cache[1].caches[0].offset == ref_cache[1].caches[0].offset == 4
    assert spec_cache[1].caches[1].offset == ref_cache[1].caches[1].offset == 4


if __name__ == "__main__":
    test_gigachat4_dflash_allowlist()
    test_gigachat4_capture_and_rollback()
    print("ALL TESTS PASSED")
