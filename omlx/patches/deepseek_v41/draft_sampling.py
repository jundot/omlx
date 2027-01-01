# SPDX-License-Identifier: MIT
"""The draws of a sampled DSpark cycle: its drafts, how many the target keeps, the token after.

Every draw sums groups of 256 tokens in one launch; a single simdgroup then picks a group and
one of its tokens.
"""

from functools import cache

import mlx.core as mx

_HEADER = r"""
template <uint G>
inline float2 total(const device float* sums, uint lane) {
    float top = -INFINITY, all = 0;
    for (uint g = lane; g < G; g += 32) top = max(top, sums[2 * g]);
    top = simd_max(top);
    for (uint g = lane; g < G; g += 32) all += sums[2 * g + 1] * exp(sums[2 * g] - top);
    return float2(top, simd_sum(all));
}
struct Pick { uint at; float rest; };
template <uint C>
inline Pick pick(thread const float (&mass)[C], uint lane, float part) {
    float sum = 0;
    for (uint i = 0; i < C; ++i) sum += mass[i];
    const float want = part * simd_sum(sum);
    float before = simd_prefix_exclusive_sum(sum), rest = 0;
    uint last = 0;
    for (uint i = 0; i < C; ++i) {
        if (mass[i] > 0 && before <= want) { last = lane * C + i; rest = (want - before) / mass[i]; }
        before += mass[i];
    }
    const uint at = simd_max(last);
    return {at, simd_max(last == at ? rest : 0.0f)};
}
"""
_SCORE_SOURCE = r"""
    const uint group = threadgroup_position_in_grid.x, sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup, first = group * 256 + sg * 8;
    float reach = 1, v = -INFINITY;
    for (int i = 0; i < place; ++i) reach *= trail[2 * i + 1];
    float bias[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (reach >= cut) {
        const device bfloat16_t* e = embed + size_t(tokens[place]) * K;
        for (uint k = lane * 8; k < K; k += 256) {
            const float4 a = float4(*(const device vec<bfloat16_t, 4>*)(e + k));
            const float4 b = float4(*(const device vec<bfloat16_t, 4>*)(e + k + 4));
            for (uint r = 0; r < 8; ++r) {
                const device bfloat16_t* w = weight + size_t(first + r) * K + k;
                bias[r] += dot(a, float4(*(const device vec<bfloat16_t, 4>*)w));
                bias[r] += dot(b, float4(*(const device vec<bfloat16_t, 4>*)(w + 4)));
            }
        }
        for (uint r = 0; r < 8; ++r) bias[r] = simd_sum(bias[r]);
    }
    if (lane < 8) {
        v = logits[size_t(place) * N + first + lane] + bias[lane];
        scores[first + lane] = v;
    }
    threadgroup float3 held[32];
    const float high = simd_max(v), all = simd_sum(exp(v - high));
    const float heated = simd_sum(exp((v - high) * heat));
    if (lane == 0) held[sg] = float3(high, all, heated);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg > 0) return;
    const float3 part = held[lane];
    const float top = simd_max(part.x), d = part.x - top;
    const float2 mass = simd_sum(float2(part.y * exp(d), part.z * exp(d * heat)));
    if (lane > 0) return;
    sums[2 * group] = top;
    sums[2 * group + 1] = mass.x;
    warm[2 * group] = top * heat;
    warm[2 * group + 1] = mass.y;
"""
_PICK_SOURCE = r"""
    const uint lane = thread_index_in_simdgroup;
    constexpr uint C = (G + 31) / 32;
    const float2 spread = total<G>(sums, lane), heated = total<G>(warm, lane);
    const float highest = 1 / spread.y;
    float mass[C], p[8], sure = 0;
    for (uint i = 0; i < C; ++i) {
        const uint g = lane * C + i;
        mass[i] = g < G ? warm[2 * g + 1] * exp(warm[2 * g] - heated.x) : 0;
    }
    const Pick group = pick(mass, lane, uniform[place]);
    for (uint i = 0; i < 8; ++i) {
        const float v = scores[group.at * 256 + lane * 8 + i];
        p[i] = v >= floors[0] ? exp((v - spread.x) * heat) : 0;
    }
    const uint token = group.at * 256 + pick(p, lane, group.rest).at;
    const device bfloat16_t* e = embed + size_t(tokens[place]) * K;
    for (uint k = lane; k < K; k += 32) sure += float(e[k]) * confidence[k];
    sure = simd_sum(sure) + hidden_confidence[place];
    if (lane > 0) return;
    for (int i = 0; i <= place; ++i) next_tokens[i] = tokens[i];
    for (int i = 0; i < 2 * place; ++i) next_trail[i] = trail[i];
    next_tokens[place + 1] = token;
    next_trail[2 * place] = heated.x + log(heated.y);
    next_trail[2 * place + 1] = 1 / (1 + exp((log(max(1 - highest, 1e-3f) / highest) - 2 * sure) / 3));
"""
_NORM_SOURCE = r"""
    const uint group = threadgroup_position_in_grid.x, row = threadgroup_position_in_grid.y;
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const float score = logits[(size_t(row) * G + group) * 256 + sg * 32 + lane];
    const float v = score >= floors[row] ? score * heat : -INFINITY;
    threadgroup float2 held[8];
    const float high = max(simd_max(v), -FLT_MAX), all = simd_sum(exp(v - high));
    if (lane == 0) held[sg] = float2(high, all);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg > 0) return;
    const float2 part = lane < 8 ? held[lane] : float2(-FLT_MAX, 0);
    const float top = simd_max(part.x), sum = simd_sum(part.y * exp(part.x - top));
    if (lane == 0) { sums[2 * (row * G + group)] = top; sums[2 * (row * G + group) + 1] = sum; }
"""
_LADDER_HEADER = "inline float rung(int i) { return i < 0 ? -1.0f : 0.05f * i + 0.0035f * i * i; }\n"
_LADDER_SOURCE = r"""
    const uint group = threadgroup_position_in_grid.x, row = threadgroup_position_in_grid.y;
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const float under = total<G>(sums + 2 * row * G, lane).x - logits[(size_t(row) * G + group) * 256 + sg * 32 + lane];
    const float mass = exp(-under);
    threadgroup float held[8][64];
    for (int i = 0; i < 64; ++i) {
        const float part = simd_sum(under <= rung(i) ? mass : 0);
        if (lane == 0) held[sg][i] = part;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg > 0) return;
    for (uint i = lane; i < 64; i += 32) {
        float part = 0;
        for (uint s = 0; s < 8; ++s) part += held[s][i];
        masses[(row * G + group) * 64 + i] = part;
    }
"""
_SPAN_SOURCE = r"""
    const uint lane = thread_index_in_simdgroup, row = threadgroup_position_in_grid.y;
    const float2 spread = total<G>(sums + 2 * row * G, lane);
    const float want = top_p * spread.y;
    float part[2] = {0, 0};
    for (uint g = 0; g < G; ++g)
        for (uint i = 0; i < 2; ++i) part[i] += masses[(row * G + g) * 64 + i * 32 + lane];
    const uint at = simd_min(part[0] >= want ? lane : part[1] >= want ? 32 + lane : 64);
    const float above = simd_max(max(lane < at ? part[0] : 0, 32 + lane < at ? part[1] : 0));
    if (lane > 0) return;
    spans[4 * row] = spread.x;
    spans[4 * row + 1] = float(at);
    spans[4 * row + 2] = above;
    spans[4 * row + 3] = want;
"""
_BAND_SOURCE = r"""
    const uint row = thread_position_in_grid.y;
    const device float* span = spans + 4 * row;
    const float v = logits[size_t(row) * G * 256 + thread_position_in_grid.x], under = span[0] - v;
    const int at = int(span[1]);
    if (under <= rung(at - 1) || (at < 64 && under > rung(at))) return;
    const uint place = atomic_fetch_add_explicit(&band[row * (CAP + 1)], 1, memory_order_relaxed);
    if (place < CAP) atomic_store_explicit(&band[row * (CAP + 1) + 1 + place], as_type<uint>(v), memory_order_relaxed);
"""
_FLOOR_SOURCE = r"""
    const uint row = threadgroup_position_in_grid.y, me = thread_index_in_threadgroup;
    const device float* span = spans + 4 * row;
    const device uint* held = band + row * (CAP + 1);
    const int at = int(span[1]);
    const uint count = min(held[0], uint(CAP));
    const float v = me < count ? as_type<float>(held[1 + me]) : INFINITY;
    float above = span[2];
    for (uint i = 0; i < count; ++i) {
        const float other = as_type<float>(held[1 + i]);
        above += other > v ? exp(other - span[0]) : 0;
    }
    threadgroup float lows[32];
    const float low = simd_min(me < count && above < span[3] ? v : INFINITY);
    if (simd_is_first()) lows[simdgroup_index_in_threadgroup] = low;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdgroup_index_in_threadgroup > 0) return;
    const float floor = simd_min(lows[thread_index_in_simdgroup]);
    if (me > 0) return;
    exact[row] = held[0] <= CAP;
    floors[row] = held[0] <= CAP ? floor : at < 64 ? span[0] - rung(at) : -INFINITY;
"""
_REACH_SOURCE = r"""
    const uint lane = thread_index_in_simdgroup;
    float reach = 1;
    for (int row = 0; row < rows; ++row) {
        const float2 spread = total<G>(sums + 2 * row * G, lane);
        const float norm = spread.x + log(spread.y);
        if (lane == 0) { state[2 * row] = norm; state[2 * row + 1] = reach; }
        if (row + 1 < rows) {
            const size_t at = size_t(row) * G * 256 + drafts[row];
            const float ratio = exp(logits[at] * heat - norm - drawn[at]);
            reach = logits[at] >= floors[row] ? min(1.0f, reach * ratio) : 0;
        }
    }
"""
_LEFT_HEADER = r"""
inline float left_at(
    const device float* logits, const device float* drawn, const device float* state, float floor, float heat,
    size_t at, bool last) {
    const float p = logits[at] >= floor ? exp(logits[at] * heat - state[0]) : 0;
    return last ? p : max(state[1] * p - exp(drawn[at]), 0.0f);
}
"""
_LEFT_SOURCE = r"""
    const uint group = threadgroup_position_in_grid.x, row = threadgroup_position_in_grid.y;
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const size_t at = (size_t(row) * G + group) * 256 + sg * 32 + lane;
    threadgroup float held[8];
    const float sum = simd_sum(left_at(logits, drawn, state + 2 * row, floors[row], heat, at, int(row) + 1 == rows));
    if (lane == 0) held[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg > 0) return;
    const float all = simd_sum(lane < 8 ? held[lane] : 0);
    if (lane == 0) left[row * G + group] = all;
"""
_SETTLE_SOURCE = r"""
    const uint lane = thread_index_in_simdgroup;
    constexpr uint C = (G + 31) / 32;
    const int k = rows - 1;
    int kept = k, valid = 1;
    for (int row = 0; row < rows; ++row) valid = min(valid, int(exact[row]));
    for (int row = k; row >= 0; --row) {
        float sum = 0;
        for (uint g = lane; g < G; g += 32) sum += left[row * G + g];
        sum = simd_sum(sum);
        const float reach = state[2 * row + 1];
        const bool stops = row == k ? uniform[row] < reach : uniform[row] * (sum + 1 - reach) < sum;
        if (sum > 0) kept = row;
        if (sum > 0 && stops) break;
    }
    float mass[C], p[8];
    for (uint i = 0; i < C; ++i) mass[i] = lane * C + i < G ? left[kept * G + lane * C + i] : 0;
    const Pick group = pick(mass, lane, uniform[rows]);
    const size_t first = (size_t(kept) * G + group.at) * 256 + lane * 8;
    for (uint i = 0; i < 8; ++i)
        p[i] = left_at(logits, drawn, state + 2 * kept, floors[kept], heat, first + i, kept == k);
    const uint token = group.at * 256 + pick(p, lane, group.rest).at;
    if (lane > 0) return;
    packet[0] = kept;
    for (int i = 0; i < k; ++i) packet[1 + i] = drafts[i];
    for (int i = 0; i <= k; ++i) packet[1 + k + i] = token;
    packet[2 * k + 2] = valid;
"""



_BAND_TOKENS = 1024
# mlx: inputs under 8 values change a kernel's signature, so these keep one size.
_MAX_ROWS = 16


@cache
def _kernel(name, inputs, outputs, source, header="", atomic=False):
    return mx.fast.metal_kernel(
        name=f"v41_{name}",
        input_names=inputs.split(),
        output_names=outputs.split(),
        source=source,
        header=header,
        atomic_outputs=atomic,
    )


def _wide(rows, groups):
    return {"template": [("G", groups)], "grid": (groups * 256, rows, 1), "threadgroup": (256, 1, 1)}


def _narrow(rows, groups, width=32):
    return {"template": [("G", groups)], "grid": (width, rows, 1), "threadgroup": (width, 1, 1)}


def _fits(logits):
    rows, vocab = logits.shape
    return logits.dtype == mx.float32 and vocab % 256 == 0 and vocab >= 1024 and rows <= _MAX_ROWS


def _heat(temperature):
    # Invariant: at this heat only the highest score keeps a density above zero.
    return mx.array(1 / temperature if temperature else 1e30, mx.float32)


@cache
def _no_floors():
    floors, exact = mx.full((_MAX_ROWS,), -mx.inf), mx.ones((_MAX_ROWS,))
    mx.eval(floors, exact)
    return floors, exact


def _sums(logits, floors, heat):
    rows, groups = logits.shape[0], logits.shape[1] // 256
    return _kernel("row_sums", "logits floors heat", "sums", _NORM_SOURCE)(
        inputs=[logits, floors, heat], **_wide(rows, groups),
        output_shapes=[(rows, groups, 2)], output_dtypes=[mx.float32],
    )[0]


def nucleus_floors(logits, sums, top_p):
    """The lowest score that top-p sampling keeps in each row of ``logits`` [R, V], ties
    included, and whether it is that score: a row with more than _BAND_TOKENS scores close
    to the cut keeps them all instead. ``sums``: _sums of the rows without a floor."""
    if top_p >= 1:
        return _no_floors()
    rows, groups = logits.shape[0], logits.shape[1] // 256
    header = f"constant uint CAP = {_BAND_TOKENS};\n" + _HEADER + _LADDER_HEADER
    masses = _kernel("nucleus_ladder", "logits sums", "masses", _LADDER_SOURCE, header)(
        inputs=[logits, sums], **_wide(rows, groups),
        output_shapes=[(rows, groups, 64)], output_dtypes=[mx.float32],
    )[0]
    spans = _kernel("nucleus_span", "sums masses top_p", "spans", _SPAN_SOURCE, header)(
        inputs=[sums, masses, mx.array(top_p, mx.float32)], **_narrow(rows, groups),
        output_shapes=[(4 * _MAX_ROWS,)], output_dtypes=[mx.float32],
    )[0]
    band = _kernel("nucleus_band", "logits spans", "band", _BAND_SOURCE, header, atomic=True)(
        inputs=[logits, spans], **_wide(rows, groups),
        output_shapes=[(rows, _BAND_TOKENS + 1)], output_dtypes=[mx.uint32], init_value=0,
    )[0]
    return _kernel("nucleus_floor", "spans band", "floors exact", _FLOOR_SOURCE, header)(
        inputs=[spans, band], **_narrow(rows, groups, _BAND_TOKENS),
        output_shapes=[(_MAX_ROWS,)] * 2, output_dtypes=[mx.float32] * 2,
    )


def sample_block(markov, hidden_confidence, confidence, logits, anchor, temperature, top_p, cut):
    """Draw a block's drafts from its logits [D, V], each biased by the draft before it.

    Returns the drafts, the log densities each was drawn from and the confidence that the
    target accepts each one: the odds of the confidence head (``hidden_confidence`` and
    ``confidence``, see ConfidenceHead.split) weighted two to one with those of the most
    likely token. A draft after the point where the confidences multiply to less than
    ``cut`` goes without its bias. None where the kernels do not apply.
    """
    # Invariant: no confidence reads the draft of its own row, or the cut would bias the token there.
    embed, weight = markov.embed.weight, markov.head.weight
    (depth, vocab), width = logits.shape, weight.shape[1]
    groups = vocab // 256
    if not _fits(logits) or not embed.dtype == weight.dtype == mx.bfloat16 or width % 32:
        return None
    score = _kernel(
        "markov_score",
        "embed weight tokens logits trail place heat cut",
        "scores sums warm",
        _SCORE_SOURCE,
    )
    pick = _kernel(
        "markov_pick",
        "scores sums warm floors embed confidence hidden_confidence tokens trail uniform place heat",
        "next_tokens next_trail",
        _PICK_SOURCE,
        _HEADER,
    )
    heat = _heat(temperature)
    uniform = mx.random.uniform(shape=(depth,)) if temperature else mx.zeros((depth,))
    tokens = mx.concatenate([anchor.astype(mx.uint32), mx.zeros((depth,), mx.uint32)])
    trail, cut, densities = mx.zeros((2 * _MAX_ROWS,)), mx.array(cut, mx.float32), []
    for step in range(depth):
        place = mx.array(step, mx.int32)
        scores, sums, warm = score(
            inputs=[embed, weight, tokens, logits, trail, place, heat, cut],
            template=[("N", vocab), ("K", width)],
            grid=(groups * 1024, 1, 1),
            threadgroup=(1024, 1, 1),
            output_shapes=[(vocab,), (groups, 2), (groups, 2)],
            output_dtypes=[mx.float32] * 3,
        )
        floors, _ = nucleus_floors(scores[None], sums, top_p)
        if top_p < 1:
            warm = _sums(scores[None], floors, heat)
        tokens, trail = pick(
            inputs=[
                scores, sums, warm, floors, embed, confidence, hidden_confidence,
                tokens, trail, uniform, place, heat,
            ],
            template=[("G", groups), ("K", width)],
            grid=(32, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(depth + 1,), (2 * _MAX_ROWS,)],
            output_dtypes=[mx.uint32, mx.float32],
        )
        density = scores * heat - trail[2 * step]
        densities.append(density if top_p >= 1 else mx.where(scores >= floors[0], density, -mx.inf))
    return tokens[1:], densities, trail[1 : 2 * depth : 2]


def settle_block(logits, drafts, densities, temperature, top_p):
    """How many of ``drafts`` the target's rows [k + 1, V] keep, and the token after them.

    Judges the block as a whole (https://arxiv.org/abs/2403.10444): the tokens follow the
    target's law, and no rule that keeps a prefix keeps more on average. Returns the packet
    of _verify_stochastic, with the token after the kept drafts in every place it can be read
    from, or None where the kernels do not apply.
    """
    if not _fits(logits):
        return None
    rows, groups = logits.shape[0], logits.shape[1] // 256
    heat, count = _heat(temperature), mx.array(rows, mx.int32)
    drawn, uniform = mx.stack(densities), mx.random.uniform(shape=(_MAX_ROWS + 1,))
    drafts = mx.pad(drafts.astype(mx.uint32), (0, _MAX_ROWS + 1 - rows))
    floors, exact = _no_floors()
    if top_p < 1:
        floors, exact = nucleus_floors(logits, _sums(logits, floors, _heat(1.0)), top_p)
    state = _kernel("settle_reach", "logits drafts drawn sums floors rows heat", "state", _REACH_SOURCE, _HEADER)(
        inputs=[logits, drafts, drawn, _sums(logits, floors, heat), floors, count, heat],
        **_narrow(1, groups), output_shapes=[(2 * _MAX_ROWS,)], output_dtypes=[mx.float32],
    )[0]
    left = _kernel("settle_left", "logits drawn state floors rows heat", "left", _LEFT_SOURCE, _LEFT_HEADER)(
        inputs=[logits, drawn, state, floors, count, heat],
        **_wide(rows, groups), output_shapes=[(rows, groups)], output_dtypes=[mx.float32],
    )[0]
    return _kernel(
        "settle", "logits drafts drawn state left floors exact uniform rows heat", "packet",
        _SETTLE_SOURCE, _HEADER + _LEFT_HEADER,
    )(
        inputs=[logits, drafts, drawn, state, left, floors, exact, uniform, count, heat],
        **_narrow(1, groups), output_shapes=[(2 * rows + 1,)], output_dtypes=[mx.int32],
    )[0]
