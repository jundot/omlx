# SPDX-License-Identifier: Apache-2.0
"""NAX kernels for Glimmer INT8 history and its causal BF16 block."""

import functools

import mlx.core as mx

from omlx.custom_kernels.nax_tiles import NAX_TILE_HEADER

_QK = """
    // The same orthogonal rotation spreads outliers in queries and keys.
    // The query scale absorbs the unnormalized Hadamard factor H^T H = 128 I.
    inline char4 quantize_qk(float4 a, uint lane, thread float &scale) {
        constexpr uint4 signs(0x800118ccu, 0xc03554c7u, 0x2cc918bdu, 0x14dabe2au);
        a *= 1.0f - 2.0f * float4((signs >> lane) & 1u);
        a = float4(a.x + a.y, a.x - a.y, a.z + a.w, a.z - a.w);
        a = float4(a.xy + a.zw, a.xy - a.zw);
        #pragma clang loop unroll(full)
        for (ushort jump = 1; jump < 32; jump <<= 1) {
            float4 peer = simd_shuffle_xor(a, jump);
            a = (lane & jump) ? peer - a : peer + a;
        }
        float4 v = abs(a);
        scale = max(simd_max(max(max(v.x, v.y), max(v.z, v.w))) / 127.0f, 1.0e-20f);
        return char4(rint(a / scale));
    }
"""

_QUERY = """
    int row = threadgroup_position_in_grid.x;
    int lane = thread_index_in_simdgroup;
    int pos = row * (D / 4) + lane;
    float scale;
    float4 q = float4(((const device bfloat4*)X)[pos]);
    ((device char4*)Q)[pos] = quantize_qk(q, lane, scale);
    if (!lane) QS[row] = scale * (Scale[0] / D);
"""

_PACK = """
    int b = int(threadgroup_position_in_grid.x);
    int h = b / (int(X_shape[2]) / BK);
    int start = b * BK * D;
    int first = (b * BK) % int(X_shape[2]);
    auto keys = X + h * X_strides[1] + first * X_strides[2];
    auto vals = Y + h * Y_strides[1] + first * Y_strides[2];
    int lane = int(thread_index_in_simdgroup);
    int col = lane * 4;
    float4 mean = *((const device float4*)(KM + h * D + col));
    for (int j = int(simdgroup_index_in_threadgroup); j < BK; j += 4) {
        float4 k;
        for (int u = 0; u < 4; ++u)
            k[u] = float(keys[j * X_strides[2] + (col + u) * X_strides[3]]) - mean[u];
        float scale;
        int kpos = ((col / 16) * BK + j) * 16 + col % 16;
        *((device char4*)(K + start + kpos)) = quantize_qk(k, lane, scale);
        if (!lane) KS[b * BK + j] = scale;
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

_ATTENTION = NAX_TILE_HEADER + """
    #define U OMLX_NAX_UNROLL
    // A row of a NAX fragment spans the four lanes selected by bits 0 and 3.
    inline float row_max(float x) {
        x = max(x, simd_shuffle_xor(x, ushort(1)));
        return max(x, simd_shuffle_xor(x, ushort(8)));
    }
    inline float row_sum(float x) {
        x += simd_shuffle_xor(x, ushort(1));
        return x + simd_shuffle_xor(x, ushort(8));
    }
    inline float2 merge_window(thread float2 &state, float2 next) {
        if (next.x == -INFINITY) return float2(1, 0);
        float high = max(state.x, next.x);
        float2 weights = fast::exp2(float2(state.x, next.x) - high);
        state = float2(high, state.y * weights.x + next.y * weights.y);
        return weights;
    }
"""

_BLOCK = """
        int block = g * int(K_shape[1]) + index;
        auto kd = K + block * BK * D;
        auto vd = V + block * BK * D;
        float4 scores[R][L];

        U for (int j = 0; j < BK / BN; ++j) {
            U for (int e = 0; e < BQ * BN / 32; ++e) c[e] = 0;
            U for (int d = 0; d < D; d += 32) {
                U for (int f = 0; f < 2; ++f) {
                    int col = d + 16 * f + x;
                    U for (int i = 0; i < R; ++i) {
                        int row = h * M + first + y + 8 * i;
                        char4 q = *((const device char4*)(Q + row * D + col));
                        U for (int u = 0; u < 4; ++u) a[(f * R + i) * 4 + u] = q[u];
                    }
                    U for (int i = 0; i < W; ++i) {
                        int row = (col / 16) * BK + j * BN + y + 8 * i;
                        char4 k = *((const device char4*)(kd + row * 16 + x));
                        U for (int u = 0; u < 4; ++u) b[(f * W + i) * 4 + u] = k[u];
                    }
                }
                op.run(a, b, c);
            }
            U for (int e = 0; e < BQ * BN / 32; ++e) {
                int i = (e / 4) % 2;
                int l = j * (BN / 16) + e / 8;
                float ks = KS[block * BK + l * 16 + x + e % 4];
                scores[i][l][e % 4] = float(c[e]) * (qs[i] * ks);
            }
        }
        float ps[R], keep[R];
        U for (int i = 0; i < R; ++i) {
            float peak = -INFINITY;
            U for (int j = 0; j < L; ++j)
                U for (int u = 0; u < 4; ++u) peak = max(peak, scores[i][j][u]);
            peak = row_max(peak);
            float m = max(top[i], peak);
            keep[i] = fast::exp2(top[i] - m);
            top[i] = m;
            float fac = fast::exp2(peak - m);
            // Accumulate block averages so a persistent shift from VM fits in half.
            ps[i] = fac / (127.0f * BK);
            float sum = 0.0f;
            U for (int j = 0; j < L; ++j) {
                float4 p = fast::exp2(scores[i][j] - peak);
                U for (int u = 0; u < 4; ++u) sum += p[u];
                scores[i][j] = rint(p * 127.0f);
            }
            mass[i] = mass[i] * keep[i] + sum * fac;
        }
        U for (int d = 0; d < D; d += BN) {
            U for (int e = 0; e < BQ * BN / 32; ++e) c[e] = 0;
            U for (int j = 0; j < BK / 32; ++j) {
                U for (int f = 0; f < 2; ++f) {
                    U for (int i = 0; i < R; ++i) U for (int u = 0; u < 4; ++u)
                        a[(f * R + i) * 4 + u] = char(scores[i][2 * j + f][u]);
                    U for (int i = 0; i < W; ++i) {
                        int row = (2 * j + f) * D + d + y + i * 8;
                        char4 v = *((const device char4*)(vd + row * 16 + x));
                        U for (int u = 0; u < 4; ++u) b[(f * W + i) * 4 + u] = v[u];
                    }
                }
                op.run(a, b, c);
            }
            U for (int e = 0; e < BQ * BN / 32; ++e) {
                int i = (e / 4) % 2;
                int l = d / 16 + e / 8;
                int u = e % 4;
                float vs = float(VS[block * D + l * 16 + x + u]);
                acc[i][l][u] = half(float(acc[i][l][u]) * keep[i] + float(c[e]) * ps[i] * vs);
            }
        }
"""

_HISTORY = """
    using namespace mpp::tensor_ops;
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
    int M = Q_shape[2];
    int part = int(threadgroup_position_in_grid.y);
    int begin = (Pos[1] + part * SPAN) / BK;

    int gid = threadgroup_position_in_grid.x;
    int nx = M / BQ;
    int h = (gid / nx) * WM + sg;
    int g = h / GQA;
    int first = (gid % nx) * BQ;

    int end = min(begin + SPAN / BK, (int(Pos[0]) + first) / BK);

    float top[R], mass[R] = {}, qs[R];
    half acc[R][D / 16][4] = {};
    U for (int i = 0; i < R; ++i) {
        top[i] = -INFINITY;
        qs[i] = QS[h * M + first + y + i * 8];
    }

    // Metal schedules loads across iterations only with the last block peeled.
    for (int index = begin; index < end - 1; ++index) {
$BLOCK
    }
    if (begin < end) {
        int index = end - 1;
$BLOCK
    }

    U for (int i = 0; i < R; ++i) {
        int row = (part * Q_shape[1] + h) * M + first + y + i * 8;
        float2 state = float2(top[i], row_sum(mass[i]));
        float2 weights = float2(0, 1);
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
""".replace("$BLOCK", _BLOCK)

_DIAGONAL = """
    // A shared block scale is causal only after the last key in the block.
    using namespace omlx_nax;
    using F = BaseNAXFrag;
    using Tile = F::dtype_frag_t<bfloat>;
    using Acc = F::dtype_frag_t<float>;
    const int m = Q_shape[2];
    const int group = threadgroup_position_in_grid.x;
    const int head = (group / (m / BQ)) * 4 + simdgroup_index_in_threadgroup;
    const int g = head / GQA;
    const int first = group % (m / BQ) * BQ;
    const int pos = Pos[0] + first;
    const int block = (pos / BK) * BK;
    const int local = block - (Pos[0] / BK) * BK;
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
        const float past = state.x + row_sum(shift[i]) * scale;
        float peak = past;
        U for (int j = 0; j < 4; ++j) U for (int c = 0; c < 4; ++c) {
            const int z = 4 * i + c;
            float s = j * 16 + xy.x + c <= limit ? scores[j][z] * scale : -INFINITY;
            scores[j][z] = s;
            peak = max(peak, s);
        }
        peak = row_max(peak);
        float sum = 0.0f;
        U for (int j = 0; j < 4; ++j) U for (int c = 0; c < 4; ++c) {
            const int z = 4 * i + c;
            float w = fast::exp2(scores[j][z] - peak);
            p[j][z] = bfloat(w);
            sum += w;
        }
        hist[i] = fast::exp2(past - peak);
        bias[i] = hist[i] * state.y;
        // Only the history numerator was divided by the 64-key block width.
        hist[i] *= BK;
        inv[i] = 1.0f / (bias[i] + row_sum(sum));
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
def kernels():
    """Build the four kernels lazily, sharing the QK and softmax helpers."""
    kernel = mx.fast.metal_kernel
    history = ["Q", "QS", "K", "KS", "V", "VS", "Pos", "Prev", "State"]
    diagonal = ["Q", "K", "V", "KM", "VM", "Hist", "Stats", "Pos", "Scale"]
    return (
        kernel("glimmer_int8_query", ["X", "Scale"], ["Q", "QS"], _QUERY, header=_QK),
        kernel(
            "glimmer_int8_pack",
            ["X", "KM", "Y", "VM"],
            ["K", "KS", "V", "VS"],
            _PACK,
            header=_QK,
            ensure_row_contiguous=False,
        ),
        kernel("glimmer_int8_history", history, ["O", "Stats"], _HISTORY, _ATTENTION),
        kernel("glimmer_bf16_diagonal", diagonal, ["O"], _DIAGONAL, _ATTENTION),
    )
