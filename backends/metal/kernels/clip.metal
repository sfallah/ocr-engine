#include <metal_stdlib>
using namespace metal;

// Kernels of the CLIP tower in the reference regime. The tokens of an image are padded to whole tiles of 8 rows,
// so every image of a batch starts a tile.

struct ClipEmbedArgs { uint c4; uint n; uint stride; };

// gid.x counts float4 of a row, gid.y the tokens of an image, gid.z images
kernel void embed(constant ClipEmbedArgs & a [[buffer(0)]], device const float4 * X [[buffer(1)]], device const float4 * cls [[buffer(2)]],
                  device const float4 * pos [[buffer(3)]], device float4 * Y [[buffer(4)]], uint3 gid [[thread_position_in_grid]]) {
    float4 x = cls[gid.x];
    if (gid.y > 0) x = X[((ulong) gid.z * a.n + gid.y - 1) * a.c4 + gid.x];
    Y[((ulong) gid.z * a.stride + gid.y) * a.c4 + gid.x] = x + pos[(ulong) gid.y * a.c4 + gid.x];
}

struct ClipAttnArgs { uint n; uint heads; };

// One simdgroup per (8 queries, head, image), heads of 64. Scores and weighted sums are matrix products over
// blocks of 8 keys; S holds the 8 score rows, then exp(score - max) in their place. Lane i does the softmax of
// keys i, i + 32, ... for all 8 queries, and finishes columns 2i, 2i + 1 of the output.
// The keys after the last whole block are added by the lanes, so the padding rows of QKV are never read as
// values. As keys they only give score columns that nothing reads, as queries only rows of Y past n.
kernel void attn(constant ClipAttnArgs & a [[buffer(0)]], device const float * QKV [[buffer(1)]], device float * Y [[buffer(2)]],
                 threadgroup float * S [[threadgroup(0)]],
                 uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]]) {
    const uint c = a.heads * 64, row = 3 * c, n8 = (a.n + 7) / 8 * 8, whole = a.n / 8 * 8;
    QKV += (ulong) tg.z * n8 * row;
    Y += (ulong) tg.z * n8 * c;
    device const float * Q = QKV + (ulong) tg.x * 8 * row + tg.y * 64;
    device const float * K = QKV + c + tg.y * 64;
    device const float * V = K + c;
    simdgroup_float8x8 mq[8], mo[8];
    for (uint i = 0; i < 8; ++i) {
        simdgroup_load(mq[i], Q + 8 * i, row);
        mo[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
    for (uint kb = 0; kb < n8; kb += 8) {
        simdgroup_float8x8 ms = make_filled_simdgroup_matrix<float, 8>(0.0f);
        for (uint i = 0; i < 8; ++i) {
            simdgroup_float8x8 mk;
            simdgroup_load(mk, K + (ulong) kb * row + 8 * i, row, 0, true);
            simdgroup_multiply_accumulate(ms, mq[i], mk, ms);
        }
        simdgroup_store(ms, S + kb, n8);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sum[8];
    for (uint r = 0; r < 8; ++r) {
        threadgroup float * s = S + r * n8;
        float m = -INFINITY, l = 0;
        for (uint t = ti; t < a.n; t += 32) m = max(m, s[t]);
        m = simd_max(m);
        for (uint t = ti; t < a.n; t += 32) {
            const float p = exp((s[t] - m) * 0.125f);   // the scores are q k^T / 8
            s[t] = p;
            l += p;
        }
        sum[r] = simd_sum(l);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kb = 0; kb < whole; kb += 8) {
        simdgroup_float8x8 mp;
        simdgroup_load(mp, S + kb, n8);
        for (uint j = 0; j < 8; ++j) {
            simdgroup_float8x8 mv;
            simdgroup_load(mv, V + (ulong) kb * row + 8 * j, row);
            simdgroup_multiply_accumulate(mo[j], mp, mv, mo[j]);
        }
    }
    device float * y = Y + (ulong) tg.x * 8 * c + tg.y * 64;
    for (uint j = 0; j < 8; ++j) simdgroup_store(mo[j], y + 8 * j, c);
    threadgroup_barrier(mem_flags::mem_device);

    device const float2 * v = (device const float2 *) V + ti;
    device float2 * o = (device float2 *) y + ti;
    for (uint r = 0; r < 8; ++r, o += c / 2) {
        float2 x = *o;
        for (uint t = whole; t < a.n; ++t) x += S[r * n8 + t] * v[(ulong) t * (row / 2)];
        *o = x / sum[r];
    }
}

struct ClipConcatArgs { uint ca4; uint cb4; uint n; uint stride; };

// gid.x counts float4 of an output row, gid.y the rows of an image, gid.z images
kernel void concat(constant ClipConcatArgs & a [[buffer(0)]], device const float4 * A [[buffer(1)]], device const float4 * B [[buffer(2)]],
                   device float4 * Y [[buffer(3)]], uint3 gid [[thread_position_in_grid]]) {
    const ulong row = (ulong) gid.z * a.n + gid.y;
    float4 v;
    if (gid.x < a.ca4) v = A[((ulong) gid.z * a.stride + gid.y) * a.ca4 + gid.x];
    else v = B[row * a.cb4 + gid.x - a.ca4];
    Y[row * (a.ca4 + a.cb4) + gid.x] = v;
}
