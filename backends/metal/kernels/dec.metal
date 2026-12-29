#include <metal_stdlib>
#ifdef __HAVE_TENSOR__
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

// Kernels of the language-model decoder, in the reference regime of common.metal.
//
// A dot product over n inputs of a weight row (n % 64 == 0) is 8 chains over consecutive eighths of the inputs, each a
// fused multiply-add chain from zero, added in order. The matrix kernel (many tokens) and the streaming kernels (one
// token) compute exactly this, so a position has the same bits from either. A block-quantized weight is the f32 value
// scale * q + offset (quant.h), rounded once; the matrix kernel gets them unpacked.

// the tensor_type of each matrix a kernel reads, in the order of its buffers; a pipeline is built for a set of types
constant uint T0 [[function_constant(0)]];
constant uint T1 [[function_constant(1)]];
constant uint T2 [[function_constant(2)]];
constant uint T3 [[function_constant(3)]];

enum : uint { Q5_0 = 6, Q5_1 = 7, Q8_0 = 8, Q4_K = 12, Q5_K = 13, Q6_K = 14, BF16 = 30 };

// bytes from one row of n weights to the next; a K row is padded to whole blocks
static inline ulong row_bytes(uint T, uint n) {
    switch (T) {
        case Q5_0: return n / 32 * 22;
        case Q5_1: return n / 32 * 24;
        case Q8_0: return n / 32 * 34;
        case Q4_K: return (n + 255) / 256 * 144;
        case Q5_K: return (n + 255) / 256 * 176;
        case Q6_K: return (n + 255) / 256 * 210;
        default:   return n * 2;
    }
}

// weights of a group: they share a scale and an offset, but in Q6_K each half has its own scale and no offset
constant uint GROUP = 32;

struct group {
    float scale, offset;             // Q6_K: the scales of the halves
    device const uchar * lo, * hi;   // the low bits of its weights (bf16: the weights), and the high ones
    uint lo_shift, hi_shift;
};

static inline float f16_at(device const uchar * p) { return *(device const half *) p; }
static inline uint  u32_at(device const uchar * p) { return as_type<uint>(ushort2(*(device const packed_ushort2 *) p)); }   // p is even

// the group that holds weight i of a row
static inline group group_at(uint T, device const uchar * row, uint i) {
    const uint j = i % 256;
    switch (T) {
        case Q5_0: case Q5_1: {
            device const uchar * b = row + i / 32 * (T == Q5_0 ? 22 : 24);
            device const uchar * h = b + (T == Q5_0 ? 2 : 4);
            return { f16_at(b), T == Q5_0 ? 0 : f16_at(b + 2), h + 4, h, 0, 0 };
        }
        case Q8_0: {
            device const uchar * b = row + i / 32 * 34;
            return { f16_at(b), 0, b + 2, b, 0, 0 };
        }
        case Q6_K: {
            device const uchar * b = row + i / 256 * 210;
            const float2 s = f16_at(b + 208) * float2(*(device const packed_char2 *) (b + 192 + j / 32 * 2));
            return { s.x, s.y, b + j / 128 * 64 + (j & 32), b + 128 + j / 128 * 32, (j & 64) / 16, j % 128 / 32 * 2 };
        }
        case Q4_K: case Q5_K: {
            device const uchar * b = row + i / 256 * (T == Q4_K ? 144 : 176);
            const uint n = j / 32, k = 8 * (n & 3);
            const uint3 u = *(device const packed_uint3 *) (b + 4);   // 6-bit scales and minima
            const uint t = u.z >> k;
            const uint sc = n < 4 ? u.x >> k & 63 : (t & 15) | (u.x >> k & 0xC0) >> 2, m = n < 4 ? u.y >> k & 63 : (t >> 4 & 15) | (u.y >> k & 0xC0) >> 2;
            return { f16_at(b) * sc, -(f16_at(b + 2) * m), b + (T == Q4_K ? 16 : 48) + j / 64 * 32, b + 16, (j & 32) / 8, n };
        }
        default: return { 1, 0, row + i / 32 * 64, row, 0, 0 };
    }
}

// its weights l .. l + 3, l % 4 == 0
static inline float4 weights(uint T, group g, uint l) {
    switch (T) {
        case Q8_0: return float4(as_type<char4>(u32_at(g.lo + l))) * g.scale;
        case Q4_K: return fma(float4(as_type<uchar4>(*(device const uint *) (g.lo + l) >> g.lo_shift & 0x0f0f0f0f)), float4(g.scale), float4(g.offset));
        case Q5_K: {
            const uint v = (*(device const uint *) (g.lo + l) >> g.lo_shift & 0x0f0f0f0f) | (*(device const uint *) (g.hi + l) >> g.hi_shift & 0x01010101) << 4;
            return fma(float4(as_type<uchar4>(v)), float4(g.scale), float4(g.offset));
        }
        case Q6_K: {
            const uint v = (u32_at(g.lo + l) >> g.lo_shift & 0x0f0f0f0f) | (u32_at(g.hi + l) >> g.hi_shift & 0x03030303) << 4;
            return (float4(as_type<uchar4>(v)) - 32.0f) * (l & 16 ? g.offset : g.scale);
        }
        case Q5_0: case Q5_1: {
            const uint4 h = uint4(u32_at(g.hi)) >> (uint4(0, 1, 2, 3) + l) & 1;
            const float4 q = float4(uint4(as_type<uchar4>(u32_at(g.lo + l % 16) >> (l & 16) / 4 & 0x0f0f0f0f)) | h << 4);
            return T == Q5_0 ? (q - 16.0f) * g.scale : fma(q, float4(g.scale), float4(g.offset));
        }
        default: return as_type<float4>(uint4(((device const ushort4 *) g.lo)[l / 4]) << 16);
    }
}

static inline float chain4(float4 x, float4 w, float p) { return fma(x.w, w.w, fma(x.z, w.z, fma(x.y, w.y, fma(x.x, w.x, p)))); }

// the chain over the n weights of a row from weight at on, which is x[0]'s; at % 8 == n % 8 == 0
static inline float chain(uint T, device const float * x, device const uchar * row, uint at, uint n) {
    float p = 0;
    group g = {};
    for (uint b = 0; b < n; b += 8) {
        const uint i = at + b;
        if (b == 0 || i % GROUP == 0) g = group_at(T, row, i);
        for (uint j = 0; j < 8; j += 4) p = chain4(*(device const packed_float4 *) (x + b + j), weights(T, g, i % GROUP + j), p);
    }
    return p;
}

// the 8 chains of a row sit in 8 consecutive lanes
static inline float fold8(float p, ushort ti) {
    float s = 0;
    for (ushort c = 0; c < 8; ++c) s += simd_shuffle(p, (ushort) ((ti & 0xfff8) + c));
    return s;
}

static inline float swiglu(float g, float u) { return g / (1.0f + exp(-g)) * u; }

// ---- prompt embeddings

struct EmbedArgs { uint c4; };

// SLOT[t] = (slot_kind, index): a row of the token table, of the global or tile features, or a fixed vector
kernel void embed(constant EmbedArgs & a [[buffer(0)]], device const uint2 * SLOT [[buffer(1)]], device const uchar * TOK [[buffer(2)]],
                  device const float4 * GLOBAL [[buffer(3)]], device const float4 * TILES [[buffer(4)]], device const float4 * NEWLINE [[buffer(5)]],
                  device const float4 * SEP [[buffer(6)]], device float4 * Y [[buffer(7)]], uint2 gid [[thread_position_in_grid]]) {
    const uint2 s = SLOT[gid.y];
    const ulong at = (ulong) s.y * a.c4 + gid.x;
    float4 v;
    switch (s.x) {
        case 0: {
            device const uchar * row = TOK + s.y * row_bytes(T0, a.c4 * 4);
            v = weights(T0, group_at(T0, row, gid.x * 4), gid.x * 4 % GROUP);
            break;
        }
        case 1: v = GLOBAL[at]; break;
        case 2: v = TILES[at]; break;
        case 3: v = NEWLINE[gid.x]; break;
        default: v = SEP[gid.x];
    }
    Y[(ulong) gid.y * a.c4 + gid.x] = v;
}

// ---- linear layers

struct MmArgs { uint n_in; uint n_out; uint routed; uint res; uint chunk; uint e0; };

// Y[t][o] = (R[t][o] +) X[t] . W[o], 16 tokens x 32 outputs per simdgroup. A row of a tile takes nothing from the
// other rows: a padding row may hold anything. routed: tile tg.x reads the matrix TILE[tg.x] of the stack W. With f32
// weights, unpacked ones, W starts at expert e0, whose first tile is AT[chunk].
#ifdef __HAVE_TENSOR__

// A chain is one run of the tensor matmul over an eighth of the inputs: like the matrix unit it fuses in input
// order (the tests compare its bits with the streaming kernels). The partial sums are added in registers.
template <typename T>
kernel void mm(constant MmArgs & a [[buffer(0)]], device const float * X [[buffer(1)]], device const T * W [[buffer(2)]],
               device float * Y [[buffer(3)]], device const float * R [[buffer(4)]], device const uint * TILE [[buffer(5)]],
               device const uint * AT [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]]) {
    const int k = a.n_in, per = k / 8;
    const uint tile = tg.x + (sizeof(T) == 4 && a.routed ? AT[a.chunk] : 0);
    const ulong at = (ulong) tile * 16 * a.n_out + tg.y * 32;
    device float * x = (device float *) X + (ulong) tile * 16 * a.n_in;
    device T * w = (device T *) W + ((ulong) (a.routed ? TILE[tile] - a.e0 : 0) * a.n_out + tg.y * 32) * a.n_in;
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(16, 32, static_cast<int>(dynamic_extent), false, true, false), execution_simdgroups<1>> op;
    auto tx = tensor(x, dextents<int32_t, 2>(per, 16), array<int, 2>({ 1, k }));
    auto tw = tensor(w, dextents<int32_t, 2>(per, 32), array<int, 2>({ 1, k }));
    auto sum = op.template get_destination_cooperative_tensor<decltype(tx), decltype(tw), float>();
    auto part = op.template get_destination_cooperative_tensor<decltype(tx), decltype(tw), float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < sum.get_capacity(); ++i) if (sum.is_valid_element(i)) sum[i] = 0.0f;
    for (int c = 0; c < 8; ++c) {
        tx = tensor(x + c * per, dextents<int32_t, 2>(per, 16), array<int, 2>({ 1, k }));
        tw = tensor(w + c * per, dextents<int32_t, 2>(per, 32), array<int, 2>({ 1, k }));
        op.run(tx, tw, part);
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < sum.get_capacity(); ++i) if (sum.is_valid_element(i)) sum[i] += part[i];
    }
    if (a.res) {
        part.load(tensor((device float *) R + at, dextents<int32_t, 2>(32, 16), array<int, 2>({ 1, (int) a.n_out })));
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < sum.get_capacity(); ++i) if (sum.is_valid_element(i)) sum[i] += part[i];
    }
    sum.store(tensor(Y + at, dextents<int32_t, 2>(32, 16), array<int, 2>({ 1, (int) a.n_out })));
}

#else

// Before Metal 4: a chain is a run of matrix multiply-accumulates, and adding is a multiplication by the identity
// from the right, which is exact. Same bits, about three quarters of the speed.
template <typename T>
kernel void mm(constant MmArgs & a [[buffer(0)]], device const float * X [[buffer(1)]], device const T * W [[buffer(2)]],
               device float * Y [[buffer(3)]], device const float * R [[buffer(4)]], device const uint * TILE [[buffer(5)]],
               device const uint * AT [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]]) {
    const uint tile = tg.x + (sizeof(T) == 4 && a.routed ? AT[a.chunk] : 0), t0 = tile * 16, o0 = tg.y * 32, per = a.n_in / 64;
    device const float * x = X + (ulong) t0 * a.n_in;
    device const T * w = W + ((ulong) (a.routed ? TILE[tile] - a.e0 : 0) * a.n_out + o0) * a.n_in;
    const simdgroup_float8x8 one = simdgroup_float8x8(1.0f);
    simdgroup_float8x8 ms[8], mp[8];
    for (uint i = 0; i < 8; ++i) ms[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    for (uint c = 0; c < 8; ++c) {
        for (uint i = 0; i < 8; ++i) mp[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        for (uint b = c * per; b < (c + 1) * per; ++b) {
            simdgroup_float8x8 mx[2];
            for (uint r = 0; r < 2; ++r) simdgroup_load(mx[r], x + (ulong) r * 8 * a.n_in + 8 * b, a.n_in);
            for (uint j = 0; j < 4; ++j) {
                simdgroup_matrix<T, 8, 8> mw;
                simdgroup_load(mw, w + (ulong) j * 8 * a.n_in + 8 * b, a.n_in, 0, true);
                for (uint r = 0; r < 2; ++r) simdgroup_multiply_accumulate(mp[r * 4 + j], mx[r], mw, mp[r * 4 + j]);
            }
        }
        for (uint i = 0; i < 8; ++i) simdgroup_multiply_accumulate(ms[i], mp[i], one, ms[i]);
    }
    for (uint r = 0; r < 2; ++r) for (uint j = 0; j < 4; ++j) {
        const ulong at = (ulong) (t0 + 8 * r) * a.n_out + o0 + 8 * j;
        if (a.res) {
            simdgroup_float8x8 mr;
            simdgroup_load(mr, R + at, a.n_out);
            simdgroup_multiply_accumulate(ms[r * 4 + j], mr, one, ms[r * 4 + j]);
        }
        simdgroup_store(ms[r * 4 + j], Y + at, a.n_out);
    }
}

#endif

#define MM(name, T) \
    template [[host_name(name)]] kernel void mm<T>(constant MmArgs & a [[buffer(0)]], device const float * X [[buffer(1)]], device const T * W [[buffer(2)]], \
                                                   device float * Y [[buffer(3)]], device const float * R [[buffer(4)]], device const uint * TILE [[buffer(5)]], \
                                                   device const uint * AT [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]]);
MM("mm", bfloat)
MM("mm_f32", float)

struct UnpackArgs { uint n_in; uint n_out; uint row0; uint routed; uint e0; };

// F = the weights of the rows from row0 on, of the matrices of the stack W from e0 on, in f32; a thread unpacks 32.
// routed: not of the experts without a token.
kernel void unpack(constant UnpackArgs & a [[buffer(0)]], device const uchar * W [[buffer(1)]], device float4 * F [[buffer(2)]],
                   device const uint * CNT [[buffer(3)]], uint3 gid [[thread_position_in_grid]], uint3 grid [[threads_per_grid]]) {
    const uint e = a.e0 + gid.z;
    if (a.routed && CNT[e] == 0) return;
    device const uchar * row = W + ((ulong) e * a.n_out + a.row0 + gid.y) * row_bytes(T0, a.n_in);
    device float4 * out = F + ((ulong) gid.z * grid.y + gid.y) * (a.n_in / 4) + gid.x * 8;
    const group g = group_at(T0, row, gid.x * GROUP);
    for (uint j = 0; j < GROUP; j += 4) out[j / 4] = weights(T0, g, j);
}

struct SvArgs { uint n_in; uint n_out; uint res; };

// One token: Y_i[o] = (R[o] +) X . W_i[o] for the matrix i = tg.y of up to three of one type. One simdgroup streams 4 rows,
// a lane owns one chain of one row.
kernel void sv(constant SvArgs & a [[buffer(0)]], device const float * X [[buffer(1)]], device const uchar * W0 [[buffer(2)]],
               device const uchar * W1 [[buffer(3)]], device const uchar * W2 [[buffer(4)]], device float * Y0 [[buffer(5)]],
               device float * Y1 [[buffer(6)]], device float * Y2 [[buffer(7)]], device const float * R [[buffer(8)]],
               uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]]) {
    const uint row = tg.x * 4 + ti / 8, c = ti % 8, per = a.n_in / 8;
    device const uchar * W = tg.y == 0 ? W0 : tg.y == 1 ? W1 : W2;
    device float * Y = tg.y == 0 ? Y0 : tg.y == 1 ? Y1 : Y2;
    const float s = fold8(chain(T0, X + c * per, W + row * row_bytes(T0, a.n_in), c * per, per), ti);
    if (c == 0) Y[row] = a.res ? R[row] + s : s;
}

struct FewArgs { uint n_in; uint n_out; uint routed; uint res; uint rows; };

// the first M rows of a tile times 4 output rows from o0 on; a weight is read once for all of them, a lane owns one chain
template <uint M>
static inline void few_rows(constant FewArgs & a, device const float * x, device const uchar * w, device float * y, device const float * r, uint o0, ushort ti) {
    const uint c = ti % 8, per = a.n_in / 8, at = c * per, o = o0 + ti / 8;
    device const uchar * row = w + o * row_bytes(T0, a.n_in);
    float p[M];
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) p[m] = 0;
    group g = {};
    for (uint b = 0; b < per; b += 8) {
        const uint i = at + b;
        if (b == 0 || i % GROUP == 0) g = group_at(T0, row, i);
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 8; j += 4) {
            const float4 v = weights(T0, g, i % GROUP + j);
            #pragma clang loop unroll(full)
            for (uint m = 0; m < M; ++m) p[m] = chain4(*(device const packed_float4 *) (x + m * a.n_in + i + j), v, p[m]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) {
        const float s = fold8(p[m], ti);
        if (c == 0) y[m * a.n_out + o] = a.res ? r[m * a.n_out + o] + s : s;
    }
}

// the first 8 H rows of a tile times 8 output rows from o0 on, on the matrix unit: F holds the unpacked weights of 32 inputs
template <uint H>
static inline void few_tile(constant FewArgs & a, device const float * x, device const uchar * w, device float * y, device const float * r, uint o0, ushort ti,
                            threadgroup float * F) {
    const simdgroup_float8x8 one = simdgroup_float8x8(1.0f);
    simdgroup_float8x8 ms[H], mp[H];
    for (uint h = 0; h < H; ++h) ms[h] = mp[h] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    device const uchar * row = w + (o0 + ti / 4) * row_bytes(T0, a.n_in);
    const uint per = a.n_in / 8, l = ti % 4 * 8;
    for (uint i = 0; i < a.n_in; i += GROUP) {
        const group g = group_at(T0, row, i);
        for (uint j = l; j < l + 8; j += 4) *(threadgroup float4 *) (F + ti / 4 * GROUP + j) = weights(T0, g, j);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint b = 0; b < GROUP; b += 8) {
            simdgroup_float8x8 mw;
            simdgroup_load(mw, F + b, GROUP, 0, true);
            for (uint h = 0; h < H; ++h) {
                simdgroup_float8x8 mx;
                simdgroup_load(mx, x + (ulong) h * 8 * a.n_in + i + b, a.n_in);
                simdgroup_multiply_accumulate(mp[h], mx, mw, mp[h]);
            }
            if ((i + b + 8) % per) continue;
            for (uint h = 0; h < H; ++h) {   // the end of a chain
                simdgroup_multiply_accumulate(ms[h], mp[h], one, ms[h]);
                mp[h] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint h = 0; h < H; ++h) {
        const ulong at = (ulong) h * 8 * a.n_out + o0;
        if (a.res) {
            simdgroup_float8x8 mr;
            simdgroup_load(mr, r + at, a.n_out);
            simdgroup_multiply_accumulate(ms[h], mr, one, ms[h]);
        }
        simdgroup_store(ms[h], y + at, a.n_out);
    }
}

// mm for few rows, straight from stored weights of any type: the same tiles and bits, in smaller pieces, 8 simdgroups to
// 32 output rows. CNT[e] = rows of expert e.
kernel void few(constant FewArgs & a [[buffer(0)]], device const float * X [[buffer(1)]], device const uchar * W [[buffer(2)]],
                device float * Y [[buffer(3)]], device const float * R [[buffer(4)]], device const uint * TILE [[buffer(5)]],
                device const uint * CNT [[buffer(6)]], threadgroup float * F [[threadgroup(0)]], uint3 tg [[threadgroup_position_in_grid]],
                ushort ti [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint e = a.routed ? TILE[tg.x] : 0, n = a.routed ? CNT[e] : a.rows - tg.x * 16, o0 = tg.y * 32;
    device const float * x = X + (ulong) tg.x * 16 * a.n_in;
    device const uchar * w = W + (ulong) e * a.n_out * row_bytes(T0, a.n_in);
    device float * y = Y + (ulong) tg.x * 16 * a.n_out;
    device const float * r = R + (ulong) tg.x * 16 * a.n_out;
    if (n > 4) {
        if (sg >= 4) return;
        threadgroup float * f = F + sg * 8 * GROUP;
        if (n <= 8) few_tile<1>(a, x, w, y, r, o0 + sg * 8, ti, f);
        else few_tile<2>(a, x, w, y, r, o0 + sg * 8, ti, f);
    }
    else if (n == 1) few_rows<1>(a, x, w, y, r, o0 + sg * 4, ti);
    else if (n == 2) few_rows<2>(a, x, w, y, r, o0 + sg * 4, ti);
    else few_rows<4>(a, x, w, y, r, o0 + sg * 4, ti);
}

// ---- attention

struct RopeArgs { uint n_embd; uint head_dim; uint pos0; };

// In place over the head: pairs (j, j + head_dim / 2), row t of A (gid.z = 0) and B (1) is position pos0 + t,
// TAB[pos][j] = (cos, sin).
kernel void rope(constant RopeArgs & a [[buffer(0)]], device const float2 * TAB [[buffer(1)]], device float * A [[buffer(2)]],
                 device float * B [[buffer(3)]], uint3 gid [[thread_position_in_grid]]) {
    const uint pairs = a.head_dim / 2, j = gid.x % pairs, h = gid.x / pairs;
    device float * x = (gid.z == 0 ? A : B) + (ulong) gid.y * a.n_embd + h * a.head_dim + j;
    const float2 cs = TAB[(ulong) (a.pos0 + gid.y) * pairs + j];
    const float x1 = x[0], x2 = x[pairs];
    x[0] = x1 * cs.x - x2 * cs.y;
    x[pairs] = x2 * cs.x + x1 * cs.y;
}

struct AttnArgs { uint n_embd; uint n_head; uint pos0; uint q0; uint ld; uint n_ref; uint lim; uint ring; float scale; };

// The keys of the query at position i, oldest first: the positions before n_ref, then the latest ones up to i, lim
// keys at most (n_ref + the window). K and V hold position j in row j before n_ref, in row n_ref + (j - n_ref) % ring
// from there on.
static inline uint key_count(constant AttnArgs & a, uint i) { return min(i + 1, a.lim); }

// slot in the ring of the oldest key that is not before n_ref
static inline uint key_first(constant AttnArgs & a, uint i) { return (i + 1 - key_count(a, i)) % a.ring; }

static inline uint key_row(constant AttnArgs & a, uint m, uint first) {
    const uint s = m - a.n_ref + first;
    return m < a.n_ref ? m : a.n_ref + (s < a.ring ? s : s - a.ring);
}

// The keys of the query at position i that go to the chains in runs: the largest multiple of 32 within the keys of
// the first query of its tile of 16 positions. Every query of the tile has them, and at most 32 keys more.
static inline uint key_lead(constant AttnArgs & a, uint i) { return min((i & ~15u) + 1, a.lim) / 32 * 32; }

// One order for the sums of the attention, whichever kernel computes them. For a query and a head:
//   score of a key  = scale * (q . k), the dot product one fused multiply-add chain from zero over the head, in order
//   weight of a key = exp(score - the largest score)
//   32 chains       hold the keys: chain l has run l of the 32 equal runs of the first key_lead keys, then key
//                   key_lead + l. A chain starts from zero and takes its keys in order. The 32 chains add up
//                   pairwise: 0 + 1, 2 + 3, ..., then those sums pairwise, down to one.
//   mix             = (weight * value, fused multiply-add, in the chains) / (the weights in the chains)
// A prefill is tiles of 16 queries from position 0. The matrix kernels compute the scores of the first key_lead keys
// and the run of every chain for a whole tile; the last key of a chain follows on its own. A decode step streams
// all of it.

// the pairwise sum of what the 32 lanes hold
static inline float pairwise(float p) {
    for (ushort b = 1; b < 32; b <<= 1) p += simd_shuffle_xor(p, b);
    return p;
}

static inline float4 pairwise(float4 p) {
    for (ushort b = 1; b < 32; b <<= 1) p += simd_shuffle_xor(p, b);
    return p;
}

// q . k over a head of 4 * hd4 values; k f32 or f16 (the cache)
template <typename T4>
static inline float score(device const float4 * q, device const T4 * k, uint hd4) {
    float p = 0;
    for (uint i = 0; i < hd4; ++i) {
        const float4 x = q[i], y = float4(k[i]);
        p = fma(x.x, y.x, p);
        p = fma(x.y, y.y, p);
        p = fma(x.z, y.z, p);
        p = fma(x.w, y.w, p);
    }
    return p;
}

// S[q][h][m] = the score of key m for query q0 + q; one thread per score
template <typename T4>
kernel void attn_scores(constant AttnArgs & a [[buffer(0)]], device const float4 * Q [[buffer(1)]], device const T4 * K [[buffer(2)]],
                        device float * S [[buffer(3)]], uint3 gid [[thread_position_in_grid]]) {
    const uint m = gid.x, h = gid.y, t = a.q0 + gid.z, pos = a.pos0 + t, hd4 = a.n_embd / a.n_head / 4;
    if (m >= key_count(a, pos)) return;
    const float p = score(Q + ((ulong) t * a.n_head + h) * hd4, K + ((ulong) key_row(a, m, key_first(a, pos)) * a.n_head + h) * hd4, hd4);
    S[((ulong) gid.z * a.n_head + h) * a.ld + m] = p * a.scale;
}

#define ATTN_SCORES(name, T4) \
    template [[host_name(name)]] kernel void attn_scores<T4>(constant AttnArgs & a [[buffer(0)]], device const float4 * Q [[buffer(1)]], \
                                                            device const T4 * K [[buffer(2)]], device float * S [[buffer(3)]], uint3 gid [[thread_position_in_grid]]);
ATTN_SCORES("attn_scores", float4)
ATTN_SCORES("attn_scores_f16", half4)
#undef ATTN_SCORES

// Y[q0 + q][h] from the scores of a query whose keys all stream. One simdgroup per 8 values of a head, a lane a chain.
template <typename T4>
kernel void attn_mix(constant AttnArgs & a [[buffer(0)]], device const float * S [[buffer(1)]], device const T4 * V [[buffer(2)]],
                     device float4 * Y [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]]) {
    const uint h = tg.y, t = a.q0 + tg.z, pos = a.pos0 + t, n_key = key_count(a, pos), first = key_first(a, pos), n = key_lead(a, pos) / 32;
    const uint c4 = a.n_embd / 4, col = h * (c4 / a.n_head) + tg.x * 2, last = 32 * n + ti;
    device const float * s = S + ((ulong) tg.z * a.n_head + h) * a.ld;
    float mx = last < n_key ? s[last] : -INFINITY;
    for (uint m = ti * n; m < (ti + 1) * n; ++m) mx = max(mx, s[m]);
    mx = simd_max(mx);
    float4 y0 = 0, y1 = 0;
    float den = 0;
    for (uint m = ti * n; m < (ti + 1) * n; ++m) {
        const float e = exp(s[m] - mx);
        device const T4 * v = V + (ulong) key_row(a, m, first) * c4 + col;
        den += e;
        y0 = fma(float4(e), float4(v[0]), y0);
        y1 = fma(float4(e), float4(v[1]), y1);
    }
    if (last < n_key) {
        const float e = exp(s[last] - mx);
        device const T4 * v = V + (ulong) key_row(a, last, first) * c4 + col;
        den += e;
        y0 = fma(float4(e), float4(v[0]), y0);
        y1 = fma(float4(e), float4(v[1]), y1);
    }
    den = pairwise(den);
    y0 = pairwise(y0);
    y1 = pairwise(y1);
    if (ti == 0) {
        Y[(ulong) t * c4 + col] = y0 / den;
        Y[(ulong) t * c4 + col + 1] = y1 / den;
    }
}

#define ATTN_MIX(name, T4) \
    template [[host_name(name)]] kernel void attn_mix<T4>(constant AttnArgs & a [[buffer(0)]], device const float * S [[buffer(1)]], device const T4 * V [[buffer(2)]], \
                                                         device float4 * Y [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], \
                                                         ushort ti [[thread_index_in_simdgroup]]);
ATTN_MIX("attn_mix", float4)
ATTN_MIX("attn_mix_f16", half4)
#undef ATTN_MIX

// KC, VC = K, V rounded to f16 (to nearest even); K, V the rounded values
kernel void store_kv(constant uint & unused [[buffer(0)]], device float4 * K [[buffer(1)]], device float4 * V [[buffer(2)]], device half4 * KC [[buffer(3)]],
                     device half4 * VC [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
    const half4 k = half4(K[gid]), v = half4(V[gid]);
    KC[gid] = k;
    VC[gid] = v;
    K[gid] = float4(k);
    V[gid] = float4(v);
}

kernel void store_kv_f32(constant uint & unused [[buffer(0)]], device const float4 * K [[buffer(1)]], device const float4 * V [[buffer(2)]],
                         device float4 * KC [[buffer(3)]], device float4 * VC [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
    KC[gid] = K[gid];
    VC[gid] = V[gid];
}

kernel void store_row(constant uint & unused [[buffer(0)]], device const float4 * X [[buffer(1)]], device float4 * Y [[buffer(2)]],
                      uint gid [[thread_position_in_grid]]) { Y[gid] = X[gid]; }

// Of a query of a tile, after attn_scores_mm: S[q][h][m] becomes the weight of key m, DEN[q][h] the weights in the
// chains. One simdgroup per query and head, a lane a chain; it computes the score of its last key first.
kernel void attn_soft(constant AttnArgs & a [[buffer(0)]], device const float4 * Q [[buffer(1)]], device const float4 * K [[buffer(2)]],
                      device float * S [[buffer(3)]], device float * DEN [[buffer(4)]],
                      uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]]) {
    const uint h = tg.x, t = a.q0 + tg.y, pos = a.pos0 + t, n_key = key_count(a, pos), n = key_lead(a, pos) / 32, hd4 = a.n_embd / a.n_head / 4;
    const uint last = 32 * n + ti;
    device float * s = S + ((ulong) tg.y * a.n_head + h) * a.ld;
    float mx = -INFINITY;
    if (last < n_key) {
        s[last] = score(Q + ((ulong) t * a.n_head + h) * hd4, K + ((ulong) key_row(a, last, key_first(a, pos)) * a.n_head + h) * hd4, hd4) * a.scale;
        mx = s[last];
    }
    for (uint m = ti * n; m < (ti + 1) * n; ++m) mx = max(mx, s[m]);
    mx = simd_max(mx);
    float den = 0;
    for (uint m = ti * n; m < (ti + 1) * n; ++m) {
        s[m] = exp(s[m] - mx);
        den += s[m];
    }
    if (last < n_key) {
        s[last] = exp(s[last] - mx);
        den += s[last];
    }
    den = pairwise(den);
    if (ti == 0) DEN[tg.y * a.n_head + h] = den;
}

#ifdef __HAVE_TENSOR__

#define EACH(t) _Pragma("clang loop unroll(full)") for (ushort i = 0; i < t.get_capacity(); ++i) if (t.is_valid_element(i))

// The scores of 16 queries x 32 keys of a head, for the first key_lead keys. The chain is one run of the tensor
// matmul over the head.
kernel void attn_scores_mm(constant AttnArgs & a [[buffer(0)]], device const float * Q [[buffer(1)]], device const float * K [[buffer(2)]],
                           device float * S [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]]) {
    const int c = a.n_embd, hd = a.n_embd / a.n_head, ld = a.n_head * a.ld;
    const uint j0 = tg.x * 32, h = tg.y, t0 = a.q0 + tg.z * 16;
    if (j0 >= key_lead(a, a.pos0 + t0)) return;
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(16, 32, static_cast<int>(dynamic_extent), false, true, false), execution_simdgroups<1>> op;
    auto tq = tensor((device float *) Q + (ulong) t0 * c + h * hd, dextents<int32_t, 2>(hd, 16), array<int, 2>({ 1, c }));
    auto tk = tensor((device float *) K + (ulong) j0 * c + h * hd, dextents<int32_t, 2>(hd, 32), array<int, 2>({ 1, c }));
    auto s = op.get_destination_cooperative_tensor<decltype(tq), decltype(tk), float>();
    op.run(tq, tk, s);
    EACH(s) s[i] = s[i] * a.scale;
    s.store(tensor(S + ((ulong) tg.z * 16 * a.n_head + h) * a.ld + j0, dextents<int32_t, 2>(32, 16), array<int, 2>({ 1, ld })));
}

// chain l of the tile into the cooperative tensor s: its run is one run of the tensor matmul, its last key follows
// value by value. A row past the queries of the pass has no last key.
#define CHAIN(l, s) \
    if (n) { \
        te = tensor(e + (l) * n, dextents<int32_t, 2>(n, 16), array<int, 2>({ 1, ld })); \
        tv = tensor(v + (ulong) (l) * n * c, dextents<int32_t, 2>(32, n), array<int, 2>({ 1, c })); \
        op.run(te, tv, s); \
    } \
    EACH(s) { \
        const auto at = s.get_multidimensional_index(i); \
        const uint m = 32 * n + (l); \
        const float run = n ? s[i] : 0.0f; \
        s[i] = m < min(key_count(a, a.pos0 + t0 + at[1]), a.ld) ? fma(e[(ulong) at[1] * ld + m], v[(ulong) m * c + at[0]], run) : run; \
    }

// Y[q][h] of a tile, 16 queries x 32 values of a head: the chains of the mix and their sum / DEN. s1 ... s32 are
// sums of that many chains.
kernel void attn_mix_mm(constant AttnArgs & a [[buffer(0)]], device const float * E [[buffer(1)]], device const float * V [[buffer(2)]],
                        device const float * DEN [[buffer(3)]], device float * Y [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]]) {
    const int c = a.n_embd, ld = a.n_head * a.ld;
    const uint h = tg.y, t0 = a.q0 + tg.z * 16, col = h * (a.n_embd / a.n_head) + tg.x * 32;
    const int n = key_lead(a, a.pos0 + t0) / 32;
    device float * e = (device float *) E + ((ulong) tg.z * 16 * a.n_head + h) * a.ld;
    device float * v = (device float *) V + col;
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(16, 32, static_cast<int>(dynamic_extent), false, false, false), execution_simdgroups<1>> op;
    auto te = tensor(e, dextents<int32_t, 2>(n, 16), array<int, 2>({ 1, ld }));
    auto tv = tensor(v, dextents<int32_t, 2>(32, n), array<int, 2>({ 1, c }));
    auto s1 = op.get_destination_cooperative_tensor<decltype(te), decltype(tv), float>();
    auto s2 = op.get_destination_cooperative_tensor<decltype(te), decltype(tv), float>();
    auto s4 = op.get_destination_cooperative_tensor<decltype(te), decltype(tv), float>();
    auto s8 = op.get_destination_cooperative_tensor<decltype(te), decltype(tv), float>();
    auto s16 = op.get_destination_cooperative_tensor<decltype(te), decltype(tv), float>();
    auto s32 = op.get_destination_cooperative_tensor<decltype(te), decltype(tv), float>();
    for (int l = 0; l < 32; l += 2) {
        CHAIN(l, s2)
        CHAIN(l + 1, s1)
        EACH(s2) s2[i] += s1[i];
        if (!(l & 2)) { EACH(s4) s4[i] = s2[i]; continue; }
        EACH(s4) s4[i] += s2[i];
        if (!(l & 4)) { EACH(s8) s8[i] = s4[i]; continue; }
        EACH(s8) s8[i] += s4[i];
        if (!(l & 8)) { EACH(s16) s16[i] = s8[i]; continue; }
        EACH(s16) s16[i] += s8[i];
        if (!(l & 16)) { EACH(s32) s32[i] = s16[i]; continue; }
        EACH(s32) s32[i] += s16[i];
    }
    EACH(s32) s32[i] = s32[i] / DEN[(tg.z * 16 + s32.get_multidimensional_index(i)[1]) * a.n_head + h];
    s32.store(tensor(Y + (ulong) t0 * c + col, dextents<int32_t, 2>(32, 16), array<int, 2>({ 1, c })));
}

#undef CHAIN
#undef EACH

#else

// Before Metal 4: the chain of a score is a run of matrix multiply-accumulates, the scale a multiplication by a
// diagonal matrix, which is exact.
kernel void attn_scores_mm(constant AttnArgs & a [[buffer(0)]], device const float * Q [[buffer(1)]], device const float * K [[buffer(2)]],
                           device float * S [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]]) {
    const uint j0 = tg.x * 32, h = tg.y, t0 = a.q0 + tg.z * 16, hd = a.n_embd / a.n_head;
    if (j0 >= key_lead(a, a.pos0 + t0)) return;
    device const float * q = Q + (ulong) t0 * a.n_embd + h * hd;
    device const float * k = K + (ulong) j0 * a.n_embd + h * hd;
    const simdgroup_float8x8 scale = simdgroup_float8x8(a.scale);
    simdgroup_float8x8 ms[8];
    for (uint i = 0; i < 8; ++i) ms[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    for (uint b = 0; b < hd; b += 8) {
        simdgroup_float8x8 mq[2];
        for (uint r = 0; r < 2; ++r) simdgroup_load(mq[r], q + (ulong) r * 8 * a.n_embd + b, a.n_embd);
        for (uint j = 0; j < 4; ++j) {
            simdgroup_float8x8 mk;
            simdgroup_load(mk, k + (ulong) j * 8 * a.n_embd + b, a.n_embd, 0, true);
            for (uint r = 0; r < 2; ++r) simdgroup_multiply_accumulate(ms[r * 4 + j], mq[r], mk, ms[r * 4 + j]);
        }
    }
    for (uint r = 0; r < 2; ++r) for (uint j = 0; j < 4; ++j) {
        simdgroup_float8x8 m;
        simdgroup_multiply(m, ms[r * 4 + j], scale);
        simdgroup_store(m, S + ((ulong) (tg.z * 16 + 8 * r) * a.n_head + h) * a.ld + j0 + 8 * j, a.n_head * a.ld);
    }
}

// Before Metal 4 the mix of a tile streams too: a lane a value, its 16 queries one after the other. acc[b] is a
// sum of 2^b chains that waits for its pair.
kernel void attn_mix_mm(constant AttnArgs & a [[buffer(0)]], device const float * E [[buffer(1)]], device const float * V [[buffer(2)]],
                        device const float * DEN [[buffer(3)]], device float * Y [[buffer(4)]],
                        uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]]) {
    const uint h = tg.y, t0 = a.q0 + tg.z * 16, col = h * (a.n_embd / a.n_head) + tg.x * 32 + ti, n = key_lead(a, a.pos0 + t0) / 32;
    for (uint r = 0; r < 16; ++r) {
        const uint n_key = min(key_count(a, a.pos0 + t0 + r), a.ld);
        device const float * e = E + ((ulong) (tg.z * 16 + r) * a.n_head + h) * a.ld;
        float acc[6];
        for (uint l = 0; l < 32; ++l) {
            float x = 0;
            for (uint m = l * n; m < (l + 1) * n; ++m) x = fma(e[m], V[(ulong) m * a.n_embd + col], x);
            if (32 * n + l < n_key) x = fma(e[32 * n + l], V[(ulong) (32 * n + l) * a.n_embd + col], x);
            uint b = 0;
            for (; l >> b & 1; ++b) x = acc[b] + x;
            acc[b] = x;
        }
        Y[(ulong) (t0 + r) * a.n_embd + col] = acc[5] / DEN[(tg.z * 16 + r) * a.n_head + h];
    }
}

#endif

// ---- expert routing

struct RouteArgs { uint n_embd; uint n_expert; uint n_used; };

// LOG[t][e] = XN[t] . W[e] over f32 weights, in the order of the other dot products; 4 experts per simdgroup
kernel void router(constant RouteArgs & a [[buffer(0)]], device const float * XN [[buffer(1)]], device const float * W [[buffer(2)]],
                   device float * LOG [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]]) {
    const uint e = tg.x * 4 + ti / 8, c = ti % 8, per = a.n_embd / 8;
    device const float * x = XN + (ulong) tg.y * a.n_embd + c * per;
    device const float * w = W + (ulong) e * a.n_embd + c * per;
    float p = 0;
    for (uint b = 0; b < per; b += 8) for (uint j = 0; j < 8; ++j) p = fma(x[b + j], w[b + j], p);
    const float s = fold8(p, ti);
    if (c == 0) LOG[tg.y * a.n_expert + e] = s;
}

// One simdgroup per token, two of the 64 experts per lane: the n_used largest logits in descending order, ties to
// the lower index, and their softmax probabilities as they are.
kernel void topk(constant RouteArgs & a [[buffer(0)]], device const float * LOG [[buffer(1)]], device uint * SEL [[buffer(2)]],
                 device float * WSEL [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]]) {
    const uint t = tg.x, e0 = 2 * ti, e1 = e0 + 1;
    float l0 = LOG[t * a.n_expert + e0], l1 = LOG[t * a.n_expert + e1];
    const float m = simd_max(max(l0, l1));
    const float sum = simd_sum(exp(l0 - m) + exp(l1 - m));
    for (uint k = 0; k < a.n_used; ++k) {
        const float bv = simd_max(max(l0, l1));
        const uint best = simd_min(l0 == bv ? e0 : (l1 == bv ? e1 : 0xffffffffu));
        if (ti == 0) {
            SEL[t * a.n_used + k] = best;
            WSEL[t * a.n_used + k] = exp(bv - m) / sum;
        }
        if (best == e0) l0 = -INFINITY;
        if (best == e1) l1 = -INFINITY;
    }
}

// ---- routed experts of a prefill: the selections grouped by expert, each group padded to whole tiles of 16 rows

struct GroupArgs { uint n_tok; uint n_used; uint n_expert; uint up_blocks; uint down_blocks; };

static inline uint selected(device const uint * SEL, uint t, uint n_used, uint e) {
    for (uint k = 0; k < n_used; ++k) if (SEL[t * n_used + k] == e) return k;
    return n_used;
}

// CNT[e] = tokens that selected expert e; one simdgroup per expert, the lanes share the tokens
kernel void expert_count(constant GroupArgs & a [[buffer(0)]], device const uint * SEL [[buffer(1)]], device uint * CNT [[buffer(2)]],
                         uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]]) {
    const uint per = (a.n_tok + 31) / 32;
    uint n = 0;
    for (uint t = ti * per; t < min((ti + 1) * per, a.n_tok); ++t) n += selected(SEL, t, a.n_used, tg.x) < a.n_used;
    n = simd_sum(n);
    if (ti == 0) CNT[tg.x] = n;
}

// ROW[t * n_used + k] = row of that selection in the grouped buffers, SRC[row] = its token or none for padding,
// TILE[tile] = expert of the tile, IND = the grids of the routed matrix kernels and the number of rows.
kernel void expert_rows(constant GroupArgs & a [[buffer(0)]], device const uint * SEL [[buffer(1)]], device const uint * CNT [[buffer(2)]],
                        device uint * ROW [[buffer(3)]], device uint * SRC [[buffer(4)]], device uint * TILE [[buffer(5)]],
                        device uint * IND [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]]) {
    const uint e = tg.x, per = (a.n_tok + 31) / 32, t_begin = ti * per, t_end = min((ti + 1) * per, a.n_tok);
    uint before = 0;
    for (uint i = ti; i < e; i += 32) before += (CNT[i] + 15) / 16;
    const uint tile0 = simd_sum(before), tiles = (CNT[e] + 15) / 16;
    uint n = 0;
    for (uint t = t_begin; t < t_end; ++t) n += selected(SEL, t, a.n_used, e) < a.n_used;
    uint row = tile0 * 16 + simd_prefix_exclusive_sum(n);
    for (uint t = t_begin; t < t_end; ++t) {
        const uint k = selected(SEL, t, a.n_used, e);
        if (k < a.n_used) {
            ROW[t * a.n_used + k] = row;
            SRC[row++] = t;
        }
    }
    for (uint i = CNT[e] + ti; i < tiles * 16; i += 32) SRC[tile0 * 16 + i] = 0xffffffffu;
    for (uint i = ti; i < tiles; i += 32) TILE[tile0 + i] = e;
    if (e == a.n_expert - 1 && ti == 0) {
        const uint n_tile = tile0 + tiles;
        IND[0] = n_tile; IND[1] = a.up_blocks; IND[2] = 1;
        IND[3] = n_tile; IND[4] = a.down_blocks; IND[5] = 1;
        IND[6] = n_tile * 16;
    }
}

struct ChunkArgs { uint per; uint n_expert; uint up_blocks; uint down_blocks; };

// For the experts unpacked per at a time: GRID[chunk] = the grids of the routed matrix kernels over its tiles,
// AT[chunk] = the first of them
kernel void expert_chunks(constant ChunkArgs & a [[buffer(0)]], device const uint * CNT [[buffer(1)]], device uint * GRID [[buffer(2)]],
                          device uint * AT [[buffer(3)]], uint chunk [[thread_position_in_grid]]) {
    uint at = 0, n = 0;
    for (uint e = 0; e < min((chunk + 1) * a.per, a.n_expert); ++e) {
        const uint tiles = (CNT[e] + 15) / 16;
        if (e < chunk * a.per) at += tiles;
        else n += tiles;
    }
    AT[chunk] = at;
    device uint * g = GRID + chunk * 6;
    g[0] = n; g[1] = a.up_blocks; g[2] = 1;
    g[3] = n; g[4] = a.down_blocks; g[5] = 1;
}

struct RowsArgs { uint c4; uint grouped; uint n_used; uint shared; uint res; };

// XG[row] = XN[SRC[row]], zero for a padding row
kernel void gather_rows(constant RowsArgs & a [[buffer(0)]], device const float4 * XN [[buffer(1)]], device const uint * SRC [[buffer(2)]],
                        device const uint * IND [[buffer(3)]], device float4 * XG [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    if (gid.y >= IND[6]) return;
    const uint src = SRC[gid.y];
    XG[(ulong) gid.y * a.c4 + gid.x] = src == 0xffffffffu ? float4(0) : XN[(ulong) src * a.c4 + gid.x];
}

// A = silu(G) * U, in place allowed; grouped: only the rows in use
kernel void swiglu_rows(constant RowsArgs & a [[buffer(0)]], device const float4 * G [[buffer(1)]], device const float4 * U [[buffer(2)]],
                        device const uint * IND [[buffer(3)]], device float4 * A [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    if (a.grouped && gid.y >= IND[6]) return;
    const ulong i = (ulong) gid.y * a.c4 + gid.x;
    const float4 g = G[i], u = U[i];
    A[i] = float4(swiglu(g.x, u.x), swiglu(g.y, u.y), swiglu(g.z, u.z), swiglu(g.w, u.w));
}

// Y[t] = (R[t] +) sum over the selections in rank order of WSEL * DOWN[ROW] (+ SH[t])
kernel void moe_mix(constant RowsArgs & a [[buffer(0)]], device const float4 * DOWN [[buffer(1)]], device const uint * ROW [[buffer(2)]],
                    device const float * WSEL [[buffer(3)]], device const float4 * SH [[buffer(4)]], device const float4 * R [[buffer(5)]],
                    device float4 * Y [[buffer(6)]], uint2 gid [[thread_position_in_grid]]) {
    float4 m = 0;
    for (uint k = 0; k < a.n_used; ++k) {
        const uint s = gid.y * a.n_used + k;
        m = fma(float4(WSEL[s]), DOWN[(ulong) ROW[s] * a.c4 + gid.x], m);
    }
    const ulong i = (ulong) gid.y * a.c4 + gid.x;
    if (a.shared) m = m + SH[i];
    Y[i] = a.res ? R[i] + m : m;
}

// ---- feed-forward of one token

// chain over the same inputs for a row of each of two matrices
static inline void chain2(uint TU, uint TG, device const float * x, device const uchar * wu, device const uchar * wg, uint at, uint n, thread float & pu, thread float & pg) {
    group gu = {}, gg = {};
    for (uint b = 0; b < n; b += 8) {
        const uint i = at + b;
        if (b == 0 || i % GROUP == 0) gu = group_at(TU, wu, i);
        if (b == 0 || i % GROUP == 0) gg = group_at(TG, wg, i);
        for (uint j = 0; j < 8; j += 4) {
            const float4 v = *(device const packed_float4 *) (x + b + j);
            pu = chain4(v, weights(TU, gu, i % GROUP + j), pu);
            pg = chain4(v, weights(TG, gg, i % GROUP + j), pg);
        }
    }
}

struct FfnInArgs { uint n_in; uint rows; uint n_routed; };

// A[slot][row] = silu(X . Wg[row]) * (X . Wu[row]). Slot tg.y < n_routed reads the matrices SEL[slot] of the expert
// stacks, the slots after them read consecutive runs of `rows` rows of the dense pair. One simdgroup streams
// 4 rows of both matrices.
kernel void ffn_in(constant FfnInArgs & a [[buffer(0)]], device const float * X [[buffer(1)]], device const uchar * WU_E [[buffer(2)]],
                   device const uchar * WG_E [[buffer(3)]], device const uchar * WU_D [[buffer(4)]], device const uchar * WG_D [[buffer(5)]],
                   device const uint * SEL [[buffer(6)]], device float * A [[buffer(7)]],
                   uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]]) {
    const uint slot = tg.y, row = tg.x * 4 + ti / 8, c = ti % 8, per = a.n_in / 8;
    const bool routed = slot < a.n_routed;
    const ulong at = (ulong) (routed ? SEL[slot] : slot - a.n_routed) * a.rows + row;
    device const float * x = X + c * per;
    float pu = 0, pg = 0;
    if (T0 == T2 && T1 == T3) {
        chain2(T0, T1, x, (routed ? WU_E : WU_D) + at * row_bytes(T0, a.n_in), (routed ? WG_E : WG_D) + at * row_bytes(T1, a.n_in), c * per, per, pu, pg);
    } else if (routed) {
        chain2(T0, T1, x, WU_E + at * row_bytes(T0, a.n_in), WG_E + at * row_bytes(T1, a.n_in), c * per, per, pu, pg);
    } else {
        chain2(T2, T3, x, WU_D + at * row_bytes(T2, a.n_in), WG_D + at * row_bytes(T3, a.n_in), c * per, per, pu, pg);
    }
    const float u = fold8(pu, ti), g = fold8(pg, ti);
    if (c == 0) A[slot * a.rows + row] = swiglu(g, u);
}

struct MoeOutArgs { uint n_ff; uint n_ffs; uint n_out; uint n_used; uint res; };

// Y[o] = (R[o] +) sum over the selections in rank order of WSEL[k] * (A[k] . WD_E[SEL[k]][o]) + A[n_used] . WD_S[o].
// One simdgroup per output: 4 dot products at a time, the selections first, the shared expert last.
kernel void moe_out(constant MoeOutArgs & a [[buffer(0)]], device const float * A [[buffer(1)]], device const uchar * WD_E [[buffer(2)]],
                    device const uchar * WD_S [[buffer(3)]], device const uint * SEL [[buffer(4)]], device const float * WSEL [[buffer(5)]],
                    device const float * R [[buffer(6)]], device float * Y [[buffer(7)]],
                    uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]]) {
    const uint row = tg.x, c = ti % 8, per = a.n_ff / 8, per_s = a.n_ffs / 8;
    float d[2];
    for (uint pass = 0; pass < 2; ++pass) {
        const uint k = pass * 4 + ti / 8;
        float p = 0;
        if (k < a.n_used) p = chain(T0, A + k * a.n_ff + c * per, WD_E + ((ulong) SEL[k] * a.n_out + row) * row_bytes(T0, a.n_ff), c * per, per);
        else if (k == a.n_used) p = chain(T1, A + k * a.n_ff + c * per_s, WD_S + row * row_bytes(T1, a.n_ffs), c * per_s, per_s);
        d[pass] = fold8(p, ti);
    }
    float m = 0;
    for (uint k = 0; k < a.n_used; ++k) m = fma(WSEL[k], simd_broadcast(d[k / 4], (ushort) (k % 4 * 8)), m);
    m = m + simd_broadcast(d[a.n_used / 4], (ushort) (a.n_used % 4 * 8));
    if (ti == 0) Y[row] = a.res ? R[row] + m : m;
}

// ---- greedy choice

struct ArgmaxArgs { uint n; uint n_part; uint n_banned; };

static inline bool is_banned(device const uint * BAN, uint n, uint id) {
    uint lo = 0, hi = n;
    while (lo < hi) {
        const uint mid = (lo + hi) / 2;
        if (BAN[mid] < id) lo = mid + 1; else hi = mid;
    }
    return lo < n && BAN[lo] == id;
}

// best allowed logit of each of n_part runs of the vocabulary, the lowest id among equals; id none if all are banned
kernel void argmax_part(constant ArgmaxArgs & a [[buffer(0)]], device const float * LOGITS [[buffer(1)]], device const uint * BAN [[buffer(2)]],
                        device float * PV [[buffer(3)]], device uint * PI [[buffer(4)]],
                        uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]]) {
    const uint per = (a.n + a.n_part - 1) / a.n_part, i0 = tg.x * per, i1 = min(i0 + per, a.n);
    float bv = -INFINITY;
    uint bi = 0xffffffffu;
    for (uint i = i0 + ti; i < i1; i += 32) {
        const float v = LOGITS[i];
        if ((bi == 0xffffffffu || v > bv) && !is_banned(BAN, a.n_banned, i)) { bv = v; bi = i; }
    }
    const float mv = simd_max(bv);
    const uint mi = simd_min(bv == mv ? bi : 0xffffffffu);
    if (ti == 0) { PV[tg.x] = mv; PI[tg.x] = mi; }
}

// the best of the runs
kernel void argmax_final(constant ArgmaxArgs & a [[buffer(0)]], device const float * PV [[buffer(1)]], device const uint * PI [[buffer(2)]],
                         device uint * ID [[buffer(3)]], ushort ti [[thread_index_in_simdgroup]]) {
    float bv = -INFINITY;
    uint bi = 0xffffffffu;
    for (uint p = ti; p < a.n_part; p += 32) {
        if (PI[p] != 0xffffffffu && (bi == 0xffffffffu || PV[p] > bv)) { bv = PV[p]; bi = PI[p]; }
    }
    const float mv = simd_max(bv);
    const uint mi = simd_min(bv == mv ? bi : 0xffffffffu);
    if (ti == 0) ID[0] = mi;
}

// ---- routed attention (DASH, Unlimited-OCR-2): blocks of 32 positions, router vectors of 128 values, a window of
// 128 positions, at most 12 kept remote blocks. Prefill and decode run these same kernels, query by query.
//
// The sums, for a query and a head over the keys of its list (the kept blocks ascending, then the window):
//   score of a key = scale * (q . k) + the bias of its block, the dot product one fused multiply-add chain in order
//   32 chains      chain l holds the keys l, l + 32, l + 64, ... of the list in order, from zero; the chains add
//                  up pairwise as in the other attention kernels
//   mix            = (weight * value in the chains) / (the weights in the chains), weight = exp(score - largest)
// A block summary: lane t the key 32 b + t, its weight softmax over the lanes (sum pairwise), the summary per value
// one fused multiply-add chain over t in order. A router score: one chain over the 128 values in order.

constant float DASH_INV_SQRT_D = 0.08838834764831845f;   // 1 / sqrt(128), as the reference's float32

static inline float dot128(device const float4 * a, device const float4 * b) {
    float p = 0;
    for (uint i = 0; i < 32; ++i) {
        const float4 x = a[i], y = b[i];
        p = fma(x.x, y.x, p);
        p = fma(x.y, y.y, p);
        p = fma(x.z, y.z, p);
        p = fma(x.w, y.w, p);
    }
    return p;
}

struct DashSumArgs { uint first; uint n_blk; };

// KBAR[b] for the blocks first..; one simdgroup per block, lane l writes values 4 l .. 4 l + 3
kernel void dash_summary(constant DashSumArgs & a [[buffer(0)]], device const float4 * K [[buffer(1)]], device const float4 * HEAD [[buffer(2)]],
                         device float4 * KBAR [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]]) {
    if (tg.x >= a.n_blk) return;
    const uint b = a.first + tg.x;
    const float s = dot128(K + (ulong) (b * 32 + ti) * 32, HEAD) * DASH_INV_SQRT_D;
    const float e = exp(s - simd_max(s));
    const float w = e / pairwise(e);
    float4 acc = 0;
    for (ushort t = 0; t < 32; ++t) acc = fma(float4(simd_shuffle(w, t)), K[(ulong) (b * 32 + t) * 32 + ti], acc);
    KBAR[(ulong) b * 32 + ti] = acc;
}

struct DashRouteArgs { uint pos0; uint n_pages; uint n_blocks; float idx_scale; float floor; float inv_sigma; uint z; };

// SEL[t] (dash_sel: n, blk[12], bias[12] as words) of query t; one simdgroup per query, lane l the remote blocks
// l, l + 32, ...; the scaled scores wait in threadgroup memory (4096 blocks at most)
kernel void dash_route(constant DashRouteArgs & a [[buffer(0)]], device const float4 * IQ [[buffer(1)]], device const float4 * KBAR [[buffer(2)]],
                       device const int2 * PAGES [[buffer(3)]], device const int * QP [[buffer(4)]], device uint * SEL [[buffer(5)]],
                       device float * Z [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]]) {
    threadgroup float xs[4096];
    threadgroup uchar cs[4096];
    const uint t = tg.x, qb = (a.pos0 + t) / 32, n_rem = qb >= 4 ? qb - 3 : 0;
    device uint * sel = SEL + (ulong) t * 32;
    if (n_rem == 0) {
        if (ti == 0) sel[0] = 0;
        return;
    }
    const int qp = QP[t];
    device const float4 * q = IQ + (ulong) t * 32;
    // the candidates are prompt blocks: only they get a score, unless there is none
    const uint nb = min(n_rem, a.n_pages);
    uint n_cand = 0;
    for (uint b = ti; b < nb; b += 32) {
        const int2 pg = PAGES[b];
        const bool c = qp >= 0 && pg.x >= 0 && pg.x <= qp && qp <= pg.y;
        cs[b] = c;
        n_cand += c;
    }
    n_cand = simd_sum(n_cand);
    const bool all = n_cand == 0;   // no candidate: every remote block is one
    const uint n_scan = all ? n_rem : nb;
    if (all) n_cand = n_rem;
    for (uint b = ti; b < (a.z ? n_rem : n_scan); b += 32) {
        const bool c = all || (b < nb && cs[b]);
        if (!c && !a.z) { xs[b] = -INFINITY; continue; }
        const float z = dot128(q, KBAR + (ulong) b * 32) * DASH_INV_SQRT_D;
        if (a.z) Z[(ulong) t * a.n_blocks + b] = z;
        xs[b] = c ? z * a.idx_scale : -INFINITY;
    }
    uint m = min(n_cand, 16u);
    float xv[16];
    uint xi[16];
    for (uint r = 0; r < m; ++r) {   // the best left, ties to the lower block
        float best = -INFINITY;
        uint bi = 0xffffffffu;
        for (uint b = ti; b < n_scan; b += 32) if (xs[b] > best) { best = xs[b]; bi = b; }
        const float bv = simd_max(best);
        const uint pick = simd_min(best == bv ? bi : 0xffffffffu);
        if (pick == 0xffffffffu) { m = r; break; }   // nothing finite is left
        if (pick % 32 == ti) xs[pick] = -INFINITY;
        xv[r] = bv;
        xi[r] = pick;
    }
    const uint keep = min(m, 12u);
    if (m == 0) {
        if (ti == 0) sel[0] = 0;
        return;
    }
    // entmax-1.5 over the m sorted values, in the reference's order
    float x[16], tau[16], s1 = 0, s2 = 0;
    uint support = 0;
    for (uint r = 0; r < m; ++r) {
        x[r] = (xv[r] - xv[0]) / 2;
        s1 += x[r];
        s2 += x[r] * x[r];
        const float rho = r + 1, mean = s1 / rho, msq = s2 / rho, ss = rho * (msq - mean * mean);
        tau[r] = mean - sqrt(max((1 - ss) / rho, 0.0f));
        support += tau[r] <= x[r];
    }
    const float ts = tau[max(support, 1u) - 1];
    float lp[12], mu = 0;
    for (uint r = 0; r < keep; ++r) {
        const float p = max(x[r] - ts, 0.0f);
        lp[r] = log(max(p * p, a.floor));
        mu += lp[r];
    }
    mu /= keep;
    if (ti != 0) return;
    // ascending by block
    for (uint r = 1; r < keep; ++r) {
        const uint bk = xi[r];
        const float lk = lp[r];
        uint j = r;
        for (; j > 0 && xi[j - 1] > bk; --j) { xi[j] = xi[j - 1]; lp[j] = lp[j - 1]; }
        xi[j] = bk;
        lp[j] = lk;
    }
    sel[0] = keep;
    for (uint r = 0; r < keep; ++r) {
        sel[1 + r] = xi[r];
        sel[13 + r] = as_type<uint>((lp[r] - mu) * a.inv_sigma);
    }
}

struct DashAttnArgs { uint n_embd; uint n_head; uint pos0; uint q0; float scale; };

// the start of the window of the query at pos, and the number of keys in its list
static inline uint dash_window(uint pos) { return pos >= 127 ? pos - 127 : 0; }

static inline uint dash_n_keys(device const uint * sel, uint pos) {
    const uint ws = dash_window(pos);
    uint n = pos - ws + 1;
    for (uint k = 0; k < sel[0]; ++k) n += min(32u, ws - sel[1 + k] * 32);
    return n;
}

// key m of the list of the query at pos: its position and bias
static inline uint dash_key(device const uint * sel, uint pos, uint m, thread float & bias) {
    const uint ws = dash_window(pos);
    for (uint k = 0; k < sel[0]; ++k) {
        const uint first = sel[1 + k] * 32, cnt = min(32u, ws - first);
        if (m < cnt) {
            bias = as_type<float>(sel[13 + k]);
            return first + m;
        }
        m -= cnt;
    }
    bias = 0;
    return ws + m;
}

// S[q][h][m] = the score of key m of query q0 + q, KP[q][m] its position; one thread per score; K f32 or f16 (the cache)
template <typename T4>
kernel void dash_scores(constant DashAttnArgs & a [[buffer(0)]], device const float4 * Q [[buffer(1)]], device const T4 * K [[buffer(2)]],
                        device const uint * SEL [[buffer(3)]], device float * S [[buffer(4)]], device uint * KP [[buffer(5)]],
                        uint3 gid [[thread_position_in_grid]]) {
    const uint m = gid.x, h = gid.y, t = a.q0 + gid.z, pos = a.pos0 + t, hd4 = a.n_embd / a.n_head / 4;
    device const uint * sel = SEL + (ulong) t * 32;
    if (m >= dash_n_keys(sel, pos)) return;
    float bias;
    const uint j = dash_key(sel, pos, m, bias);
    S[((ulong) gid.z * a.n_head + h) * 512 + m] = score(Q + ((ulong) t * a.n_head + h) * hd4, K + ((ulong) j * a.n_head + h) * hd4, hd4) * a.scale + bias;
    if (h == 0) KP[(ulong) gid.z * 512 + m] = j;
}

#define DASH_SCORES(name, T4) \
    template [[host_name(name)]] kernel void dash_scores<T4>(constant DashAttnArgs & a [[buffer(0)]], device const float4 * Q [[buffer(1)]], \
                                                            device const T4 * K [[buffer(2)]], device const uint * SEL [[buffer(3)]], \
                                                            device float * S [[buffer(4)]], device uint * KP [[buffer(5)]], uint3 gid [[thread_position_in_grid]]);
DASH_SCORES("dash_scores", float4)
DASH_SCORES("dash_scores_f16", half4)
#undef DASH_SCORES

// Y[q0 + q][h]: one simdgroup per 8 values of a head, lane l chain l
template <typename T4>
kernel void dash_mix(constant DashAttnArgs & a [[buffer(0)]], device const float * S [[buffer(1)]], device const uint * KP [[buffer(2)]],
                     device const T4 * V [[buffer(3)]], device const uint * SEL [[buffer(4)]], device float4 * Y [[buffer(5)]],
                     uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]]) {
    const uint h = tg.y, t = a.q0 + tg.z, pos = a.pos0 + t, n_key = dash_n_keys(SEL + (ulong) t * 32, pos);
    const uint c4 = a.n_embd / 4, col = h * (c4 / a.n_head) + tg.x * 2;
    device const float * s = S + ((ulong) tg.z * a.n_head + h) * 512;
    device const uint * kp = KP + (ulong) tg.z * 512;
    float mx = -INFINITY;
    for (uint m = ti; m < n_key; m += 32) mx = max(mx, s[m]);
    mx = simd_max(mx);
    float4 y0 = 0, y1 = 0;
    float den = 0;
    for (uint m = ti; m < n_key; m += 32) {
        const float e = exp(s[m] - mx);
        device const T4 * v = V + (ulong) kp[m] * c4 + col;
        den += e;
        y0 = fma(float4(e), float4(v[0]), y0);
        y1 = fma(float4(e), float4(v[1]), y1);
    }
    den = pairwise(den);
    y0 = pairwise(y0);
    y1 = pairwise(y1);
    if (ti == 0) {
        Y[(ulong) t * c4 + col] = y0 / den;
        Y[(ulong) t * c4 + col + 1] = y1 / den;
    }
}

#define DASH_MIX(name, T4) \
    template [[host_name(name)]] kernel void dash_mix<T4>(constant DashAttnArgs & a [[buffer(0)]], device const float * S [[buffer(1)]], \
                                                         device const uint * KP [[buffer(2)]], device const T4 * V [[buffer(3)]], \
                                                         device const uint * SEL [[buffer(4)]], device float4 * Y [[buffer(5)]], \
                                                         uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]]);
DASH_MIX("dash_mix", float4)
DASH_MIX("dash_mix_f16", half4)
#undef DASH_MIX
