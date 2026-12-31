# SPDX-License-Identifier: Apache-2.0
"""Optional INT8 history for Glimmer global attention during long prefills.

The BF16 KV cache stays authoritative. Pack only completed key blocks for
this call, then use the original BF16 rows for each query's causal block.
"""

import functools
from contextlib import contextmanager
from contextvars import ContextVar

import mlx.core as mx

from omlx.custom_kernels.launch import launches
from omlx.custom_kernels.nax import is_nax_available
from omlx.custom_kernels.nax_tiles import NAX_TILE_HEADER
from omlx.patches.mlx_lm_mtp import packed_rows
from omlx.patches.mlx_vlm_mtp.qwen35_verify_linear import verify_is_armed

START = 32768
_CENTER = 4096
_SPAN = 8192
_BK = 64
_BQ = 16
_D = 128
_LOG2E = 1.4426950408889634

_ROTATE = """
    // Both operands use the same signs. The query scale absorbs H^T H = 128 I.
    inline float4 rotate_qk_128(float4 a, uint lane) {
        constexpr uint4 signs(0x800118ccu, 0xc03554c7u, 0x2cc918bdu, 0x14dabe2au);
        a *= 1.0f - 2.0f * float4((signs >> lane) & 1u);
        a = float4(a.x + a.y, a.x - a.y, a.z + a.w, a.z - a.w);
        a = float4(a.xy + a.zw, a.xy - a.zw);
        #pragma clang loop unroll(full)
        for (ushort jump = 1; jump < 32; jump <<= 1) {
            float4 peer = simd_shuffle_xor(a, jump);
            a = (lane & jump) ? peer - a : peer + a;
        }
        return a;
    }
"""

_QUERY = """
    int r = int(threadgroup_position_in_grid.x);
    int x = int(thread_index_in_simdgroup);
    int pos = r * (D / 4) + x;
    float4 q = rotate_qk_128(float4(((const device bfloat4*)X)[pos]), x);
    float4 a = abs(q);
    float s = max(simd_max(max(max(a.x, a.y), max(a.z, a.w))) / 127.0f, 1.0e-20f);
    if (!x) QS[r] = s * (Scale[0] / D);
    ((device char4*)Q)[pos] = char4(rint(q / s));
"""

_PACK = """
    int b = int(threadgroup_position_in_grid.x);
    int h = b / (int(X_shape[2]) / BK);
    int start = b * BK * D;
    int first = b * BK - h * int(X_shape[2]);
    auto keys = X + h * X_strides[1] + first * X_strides[2];
    auto vals = Y + h * Y_strides[1] + first * Y_strides[2];
    int lane = int(thread_index_in_simdgroup);
    int col = lane * 4;
    float4 mean = *((const device float4*)(KM + h * D + col));
    for (int j = int(simdgroup_index_in_threadgroup); j < BK; j += 4) {
        float4 k;
        for (int u = 0; u < 4; ++u)
            k[u] = float(keys[j * X_strides[2] + (col + u) * X_strides[3]]) - mean[u];
        k = rotate_qk_128(k, lane);
        float4 a = abs(k);
        float sk = max(simd_max(max(max(a.x, a.y), max(a.z, a.w))) / 127.0f, 1.0e-20f);
        if (!lane) KS[b * BK + j] = sk;
        int kpos = ((col / 16) * BK + j) * 16 + col % 16;
        *((device char4*)(K + start + kpos)) = char4(rint(k / sk));
    }
    int c = int(thread_index_in_threadgroup);
    float v[BK], peak = 0.0f;
    #pragma clang loop unroll(full)
    for (int j = 0; j < BK; ++j) {
        v[j] = float(vals[j * Y_strides[2] + c * Y_strides[3]]) - VM[h * D + c];
        peak = max(peak, abs(v[j]));
    }
    float sv = max(peak / 127.0f, 1.0e-20f);
    VS[b * D + c] = half(sv);
    #pragma clang loop unroll(full)
    for (int j = 0; j < BK; ++j) {
        int vpos = ((j / 16) * D + c) * 16 + (j % 16);
        V[start + vpos] = char(rint(v[j] / sv));
    }
"""

_STEP = """
    {
        int block = (g * (int(K_shape[1]) * BK) + t) / BK;
        auto kd = K + block * BK * D;
        auto vd = V + (block * BK) * D;
        float s[R][L][4];

        U for (int j = 0; j < BK / BN; ++j) {
            U for (int e = 0; e < BQ * BN / 32; ++e) c[e] = 0;
            U for (int d = 0; d < D; d += 64) {
                U for (int z = 0; z < 2; ++z) {
                    U for (int f = 0; f < 2; ++f) {
                        int col = d + 32 * z + 16 * f + x;
                        U for (int i = 0; i < R; ++i) {
                            char4 q = *((const device char4*)(Q + (h * M + first + y + 8 * i) * D + col));
                            U for (int u = 0; u < 4; ++u) a[(i / 2 * 2 + f) * 8 + (i % 2) * 4 + u] = q[u];
                        }
                        U for (int i = 0; i < W; ++i) {
                            char4 k = *((const device char4*)(kd + ((col / 16) * BK + j * BN + y + 8 * i) * 16 + x));
                            U for (int u = 0; u < 4; ++u) b[(f * W + i) * 4 + u] = k[u];
                        }
                    }
                    op.run(a, b, c);
                }
            }
            U for (int e = 0; e < BQ * BN / 32; ++e) {
                int i = (e / (BN / 2)) * 2 + (e / 4) % 2;
                int l = j * (BN / 16) + (e / 8) % (BN / 16);
                float ks = KS[block * BK + l * 16 + x + e % 4];
                float score = float(c[e]) * (qs[i] * ks);
                s[i][l][e % 4] = score;
            }
        }
        float ps[R], keep[R];
        U for (int i = 0; i < R; ++i) {
            float peak = -INFINITY;
            U for (int j = 0; j < L; ++j) U for (int u = 0; u < 4; ++u) peak = max(peak, s[i][j][u]);
            peak = max(peak, simd_shuffle_xor(peak, ushort(1)));
            peak = max(peak, simd_shuffle_xor(peak, ushort(8)));
            float m = max(top[i], peak);
            keep[i] = fast::exp2(top[i] - m);
            top[i] = m;
            float fac = fast::exp2(peak - m);
            // Accumulate block averages so a persistent shift from VM fits in half.
            ps[i] = fac / (127.0f * BK);
            float sum = 0.0f;
            U for (int j = 0; j < L; ++j) U for (int u = 0; u < 4; ++u) {
                float p = fast::exp2(s[i][j][u] - peak);
                sum += p;
                s[i][j][u] = rint(p * 127.0f);
            }
            mass[i] = mass[i] * keep[i] + sum * fac;
        }
        U for (int d = 0; d < D; d += BN) {
            U for (int e = 0; e < BQ * BN / 32; ++e) c[e] = 0;
            U for (int j = 0; j < BK / 32; ++j) {
                U for (int f = 0; f < 2; ++f) {
                    U for (int i = 0; i < R; ++i) U for (int u = 0; u < 4; ++u)
                        a[(i / 2 * 2 + f) * 8 + (i % 2) * 4 + u] = char(s[i][2 * j + f][u]);
                    U for (int i = 0; i < W; ++i) {
                        char4 v = *((const device char4*)(vd + ((2 * j + f) * D + d + y + i * 8) * 16 + x));
                        U for (int u = 0; u < 4; ++u) b[(f * W + i) * 4 + u] = v[u];
                    }
                }
                op.run(a, b, c);
            }
            U for (int e = 0; e < BQ * BN / 32; ++e) {
                int i = (e / (BN / 2)) * 2 + (e / 4) % 2;
                int l = d / 16 + (e / 8) % (BN / 16);
                int u = e % 4;
                float vs = float(VS[block * D + l * 16 + x + u]);
                acc[i][l][u] = half(float(acc[i][l][u]) * keep[i] + float(c[e]) * ps[i] * vs);
            }
        }
    }
"""

_MERGE = """
    inline float2 merge_window(thread float2 &state, float2 next) {
        if (next.x == -INFINITY) return float2(1, 0);
        float high = max(state.x, next.x);
        float2 weights = fast::exp2(float2(state.x, next.x) - high);
        state = float2(high, state.y * weights.x + next.y * weights.y);
        return weights;
    }
"""

_HISTORY = """
    using namespace mpp::tensor_ops;
    #define U OMLX_NAX_UNROLL
    constexpr int BQ = 16;
    constexpr int BK = 64;
    constexpr int BN = 32;
    constexpr int WM = 4;
    constexpr int R = BQ / 8;
    constexpr int L = BK / 16;
    constexpr int W = BN / 8;
    constexpr auto desc = matmul2d_descriptor(BQ, BN, 32, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto a = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
    auto b = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int>();
    auto c = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a)>, metal::remove_addrspace_t<decltype(b)>, int>();

    short2 xy = omlx_nax::BaseNAXFrag::get_coord();
    int x = xy.x, y = xy.y, sg = simdgroup_index_in_threadgroup;
    int M = int(Q_shape[2]);
    int off = Pos[0];
    int part = int(threadgroup_position_in_grid.y);
    int lo = Pos[1] + part * SPAN;

    int gid = int(threadgroup_position_in_grid.x);
    int nx = M / BQ;
    int hx = gid / nx;
    int bx = gid % nx;
    int h = hx * WM + sg;
    int g = h / GQA;
    int first = bx * BQ;

    int edge = min(lo + SPAN, ((off + first) / BK) * BK);

    float top[R], mass[R] = {}, qs[R];
    half acc[R][D / 16][4] = {};
    U for (int i = 0; i < R; ++i) {
        top[i] = -INFINITY;
        qs[i] = QS[h * M + first + y + i * 8];
    }

    // Peel the last complete block so Metal can schedule loads across loop iterations.
    for (int t = lo; t < edge - BK; t += BK)
    // STEP
    if (lo < edge) {
        int t = edge - BK;
        // STEP
    }

    U for (int i = 0; i < R; ++i) {
        int row = (part * Q_shape[1] + h) * M + first + y + i * 8;
        mass[i] += simd_shuffle_xor(mass[i], ushort(1));
        mass[i] += simd_shuffle_xor(mass[i], ushort(8));
        float2 state = float2(top[i], mass[i]);
        float2 weights;
        if (Pos[1] > 0) {
            float2 prev = ((const device float2*)State)[row];
            weights = merge_window(prev, state);
            state = prev;
        }
        if (!x) ((device float2*)Stats)[row] = state;
        U for (int l = 0; l < D / 16; ++l) U for (int u = 0; u < 4; ++u) {
            int z = l * 16 + x + u;
            float val = float(acc[i][l][u]);
            if (Pos[1] > 0) val = Prev[row * D + z] * weights.x + val * weights.y;
            O[row * D + z] = val;
        }
    }
""".replace("// STEP", _STEP)

_DIAGONAL = """
    // A shared block scale is causal only after the last key in the block.
    using namespace omlx_nax;
    using F = BaseNAXFrag;
    using Tile = F::dtype_frag_t<bfloat>;
    using Acc = F::dtype_frag_t<float>;
    #define U OMLX_NAX_UNROLL
    const int m = Q_shape[2];
    const int group = threadgroup_position_in_grid.x;
    const int head = (group / (m / 16)) * 4 + simdgroup_index_in_threadgroup;
    const int g = head / GQA;
    const int first = group % (m / 16) * 16;
    const int pos = Pos[0] + first;
    const int block = (pos / 64) * 64;
    const int local = block - (Pos[0] / 64) * 64;
    const float scale = Scale[0];
    const short2 xy = F::get_coord();
    const auto q = Q + (head * m + first) * D;
    const auto k = K + (g * K_shape[2] + local) * D;
    const auto v = V + (g * V_shape[2] + local) * D;

    Acc scores[4] = {};
    float shift[2] = {};
    U for (int d = 0; d < D; d += 16) {
        Tile query;
        F::load<bfloat>(query, q + d, Int<D>{}, Int<1>{});
        U for (int j = 0; j < 4; j += 2) {
            Tile k0, k1;
            F::load<bfloat>(k0, k + j * 16 * D + d, Int<D>{}, Int<1>{});
            F::load<bfloat>(k1, k + (j + 1) * 16 * D + d, Int<D>{}, Int<1>{});
            F::mma(scores[j], scores[j + 1], query, metal::false_type{}, k0, k1, metal::true_type{});
        }
        U for (int i = 0; i < 2; ++i) U for (int c = 0; c < 4; ++c)
            shift[i] += float(query[4 * i + c]) * KM[g * D + d + xy.x + c];
    }

    Tile p[4];
    float inv[2], hist[2], bias[2];
    float4 partial[2][D / 16];
    U for (int i = 0; i < 2; ++i) {
        const int row = first + xy.y + i * 8;
        const int stride = Stats_shape[2];
        const int idx = head * stride + clamp(row - int(Pos[2]), 0, stride - 1);
        const int limit = pos - block + xy.y + i * 8;
        shift[i] += simd_shuffle_xor(shift[i], ushort(1));
        shift[i] += simd_shuffle_xor(shift[i], ushort(8));
        const auto numerator = (const device float4*)(Hist + idx * D + xy.x);
        float2 state = ((const device float2*)Stats)[idx];
        U for (int j = 0; j < D / 16; ++j) partial[i][j] = numerator[j * 4];
        for (int part = 1; part < Stats_shape[0]; ++part) {
            int delta = part * Q_shape[1] * stride;
            float2 next = ((const device float2*)Stats)[idx + delta];
            float2 w = merge_window(state, next);
            U for (int j = 0; j < D / 16; ++j)
                partial[i][j] = partial[i][j] * w.x + numerator[delta * (D / 4) + j * 4] * w.y;
        }
        // Undo the constant score shift for the centered historical keys.
        const float past = state.x + shift[i] * scale;
        float peak = past;
        U for (int j = 0; j < 4; ++j) U for (int c = 0; c < 4; ++c) {
            const int z = 4 * i + c;
            float s = j * 16 + xy.x + c <= limit ? scores[j][z] * scale : -INFINITY;
            scores[j][z] = s;
            peak = max(peak, s);
        }
        peak = max(peak, simd_shuffle_xor(peak, ushort(1)));
        peak = max(peak, simd_shuffle_xor(peak, ushort(8)));
        float sum = 0.0f;
        U for (int j = 0; j < 4; ++j) U for (int c = 0; c < 4; ++c) {
            const int z = 4 * i + c;
            float w = fast::exp2(scores[j][z] - peak);
            p[j][z] = bfloat(w);
            sum += w;
        }
        sum += simd_shuffle_xor(sum, ushort(1));
        sum += simd_shuffle_xor(sum, ushort(8));
        hist[i] = fast::exp2(past - peak);
        bias[i] = hist[i] * state.y;
        // Only the history numerator was divided by the 64-key block width.
        hist[i] *= 64.0f;
        inv[i] = 1.0f / (bias[i] + sum);
    }
    U for (int d = 0; d < D; d += 32) {
        Acc out[2] = {};
        U for (int j = 0; j < 4; ++j) {
            Tile v0, v1;
            F::load<bfloat>(v0, v + j * 16 * D + d, Int<D>{}, Int<1>{});
            F::load<bfloat>(v1, v + j * 16 * D + d + 16, Int<D>{}, Int<1>{});
            F::mma(out[0], out[1], p[j], metal::false_type{}, v0, v1, metal::false_type{});
        }
        U for (int i = 0; i < 2; ++i) U for (int j = 0; j < 2; ++j) {
            const int row = head * m + first + xy.y + i * 8;
            U for (int c = 0; c < 4; ++c) {
                int col = d + j * 16 + xy.x + c;
                float val = out[j][i * 4 + c];
                val += partial[i][d / 16 + j][c] * hist[i] + VM[g * D + col] * bias[i];
                O[row * D + col] = bfloat(val * inv[i]);
            }
        }
    }
"""


@functools.cache
def _kernels():
    return (
        mx.fast.metal_kernel(
            name="glimmer_int8_query",
            input_names=["X", "Scale"],
            output_names=["Q", "QS"],
            header=_ROTATE,
            source=_QUERY,
        ),
        mx.fast.metal_kernel(
            name="glimmer_int8_pack",
            input_names=["X", "KM", "Y", "VM"],
            output_names=["K", "KS", "V", "VS"],
            header=_ROTATE,
            source=_PACK,
            ensure_row_contiguous=False,
        ),
        mx.fast.metal_kernel(
            name="glimmer_int8_history",
            input_names=["Q", "QS", "K", "KS", "V", "VS", "Pos", "Prev", "State"],
            output_names=["O", "Stats"],
            header=NAX_TILE_HEADER + _MERGE,
            source=_HISTORY,
        ),
        mx.fast.metal_kernel(
            name="glimmer_bf16_diagonal",
            input_names=["Q", "K", "V", "KM", "VM", "Hist", "Stats", "Pos", "Scale"],
            output_names=["O"],
            header=NAX_TILE_HEADER + _MERGE,
            source=_DIAGONAL,
        ),
    )


def attend(q, k, v, scale):
    """Attend to the complete history and the current causal block."""
    query, pack, history, diagonal = _kernels()
    n = k.shape[2]
    heads, rows = q.shape[1:3]
    kv_heads = k.shape[1]
    offset = n - rows
    # Keep every 16-row tile within one 64-token causal block, even after a prefix hit.
    left, right = offset % _BQ, -n % _BQ
    if left or right:
        q = mx.pad(q, [(0, 0), (0, 0), (left, right), (0, 0)])
    factor = mx.array([_LOG2E * scale], mx.float32)
    # Two heads can share a history tile when every row sees the same completed blocks.
    pair = rows <= 8 and offset % _BK + rows <= _BK
    per_head = 8 if pair else q.shape[2]
    skip = min(left, q.shape[2] - per_head)
    x = q[:, :, skip : skip + per_head].reshape(1, heads // 2, _BQ, _D) if pair else q
    codes, scales = query(
        inputs=[x, factor],
        template=[("D", _D)],
        grid=(x.size // _D * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[x.shape, x.shape[:-1]],
        output_dtypes=[mx.int8, mx.float32],
    )
    blocks = (n - 1) // _BK
    end = blocks * _BK
    km = mx.mean(k[:, :, :_CENTER].astype(mx.float32), axis=2)
    vm = mx.mean(v[:, :, :_CENTER].astype(mx.float32), axis=2)
    packed = pack(
        inputs=[k[:, :, :end], km, v[:, :, :end], vm],
        template=[("BK", _BK), ("D", _D)],
        grid=(kv_heads * blocks * _D, 1, 1),
        threadgroup=(_D, 1, 1),
        output_shapes=[(kv_heads, blocks, d) for d in (_BK * _D, _BK, _BK * _D, _D)],
        output_dtypes=[mx.int8, mx.float32, mx.int8, mx.float16],
    )
    windows = (end + _SPAN - 1) // _SPAN
    # Short tails have too few query tiles to occupy the GPU. Split only the
    # work, keeping the FP32 merge order and bounding the numerator buffer.
    parts = windows if q.shape[2] <= 256 and windows * q.size * 4 <= (128 << 20) else 1
    shape = (parts, heads, per_head, _D)
    values, stats = km, vm
    for lo in range(0, end, _SPAN * parts):
        position = mx.array([offset - left, lo, skip], mx.int32)
        values, stats = history(
            inputs=[codes, scales, *packed, position, values, stats],
            template=[("SPAN", _SPAN), ("GQA", x.shape[1] // kv_heads), ("D", _D)],
            grid=(x.size // (_D * _BQ) * 32, parts, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[shape, (*shape[:-1], 2)],
            output_dtypes=[mx.float32, mx.float32],
        )

    start = offset // _BK * _BK
    keys, vals = k[:, :, start:], v[:, :, start:]
    if n % _BK:
        pad = [(0, 0), (0, 0), (0, -n % _BK), (0, 0)]
        keys, vals = mx.pad(keys, pad), mx.pad(vals, pad)
    result = diagonal(
        inputs=[q, keys, vals, km, vm, values, stats, position, factor],
        template=[("GQA", heads // kv_heads), ("D", _D)],
        grid=(q.size // (_D * _BQ) * 32, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[q.shape],
        output_dtypes=[mx.bfloat16],
    )[0]
    return result[:, :, left : left + rows]


def _probe():
    q = mx.zeros((1, 32, _BQ, _D), dtype=mx.bfloat16)
    kv = mx.zeros((1, 2, _CENTER + _BQ, _D), dtype=mx.bfloat16)
    return attend(q, kv, kv, _D**-0.5)


def enable(model) -> int:
    """Opt the loaded Glimmer model's supported global layers into INT8 prefill."""
    if not is_nax_available():
        return 0
    layers = [
        layer.self_attn for layer in model.language_model.layers if not layer.is_sliding
    ]
    if not layers or any(
        (a.n_heads, a.n_kv_heads, a.head_dim) != (32, 2, _D) for a in layers
    ):
        return 0
    if not launches("glimmer_int8_prefill", _probe):
        return 0
    for attn in layers:
        attn.glimmer_int8_prefill = True
    return len(layers)


def _is_prefill(rows):
    # A short final chunk must use the same math as the start of a longer one.
    return rows > 1 and not verify_is_armed() and not packed_rows.sharing()


def _causal(mask, n):
    if isinstance(mask, list):
        return mask == [(0, n)]
    return isinstance(mask, str) and mask == "causal"


a8_continuation = ContextVar("glimmer_a8_continuation", default=None)


@contextmanager
def prefill_window(attn, x, cache, mask):
    """Keep an opted-in model's A8 projections consistent across long prompt tails."""
    rows = x.shape[1]
    if not attn.glimmer_int8_prefill or cache is None or not _is_prefill(rows):
        yield
        return
    config = getattr(attn, "_omlx_oq_a8_config", None)
    offset = getattr(cache, "_idx", cache.offset)
    keys = getattr(cache, "keys", None)
    if (
        config is None
        or rows >= config.min_tokens
        or x.shape[0] != 1
        or x.dtype != mx.bfloat16
        or not isinstance(offset, int)
        or offset < max(START, config.min_tokens)
        or not isinstance(keys, mx.array)
        or keys.dtype != x.dtype
        or not _causal(mask, offset + rows)
    ):
        yield
        return
    token = a8_continuation.set(config)
    try:
        yield
    finally:
        a8_continuation.reset(token)


def fits(q, k, v, mask) -> bool:
    """Only accelerate unpadded, single-request causal BF16 prefill."""
    if q.shape[0] != 1 or q.dtype != mx.bfloat16:
        return False
    if not isinstance(k, mx.array) or not isinstance(v, mx.array):
        return False
    if k.dtype != q.dtype or v.dtype != q.dtype or k.shape != v.shape:
        return False
    n = k.shape[2]
    if n <= START or n < q.shape[2] or not _is_prefill(q.shape[2]):
        return False
    return _causal(mask, n)
