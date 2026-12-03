#include <metal_stdlib>
using namespace metal;

// Kernels of the Qwen2 tower of DeepSeek-OCR-2 in the reference regime. The sequence of an image is n rows, a
// multiple of 16: its SAM tokens, then as many queries.

struct QwenRopeArgs { uint c; uint n; };

// X = rot(X + bias): the pairs (j, j + 32) of a head, a row by its position in its sequence, TAB[position][j] =
// (cos, sin). gid.x counts the pairs of a row, gid.y rows.
kernel void rope(constant QwenRopeArgs & a [[buffer(0)]], device const float2 * TAB [[buffer(1)]], device const float * bias [[buffer(2)]],
                 device float * X [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
    const uint j = gid.x % 32, i = gid.x / 32 * 64 + j;
    device float * x = X + (ulong) gid.y * a.c + i;
    const float2 cs = TAB[(ulong) (gid.y % a.n) * 32 + j];
    const float x1 = x[0] + bias[i], x2 = x[32] + bias[i + 32];
    x[0] = x1 * cs.x - x2 * cs.y;
    x[32] = x2 * cs.x + x1 * cs.y;
}

struct QwenAttnArgs { uint n; uint heads; uint kv_heads; };

// One simdgroup per (8 queries, head, image), heads of 64; query head h reads key head h / (heads / kv_heads).
// Query i sees the keys before max(n / 2, i + 1). Scores and weighted sums are matrix products over blocks of 8
// keys, up to the last key any of the 8 queries sees; S holds the 8 score rows, then exp(score - max) in their
// place, zero for a key its query does not see. Lane i does the softmax of keys i, i + 32, ... for all 8 queries,
// and finishes columns 2i, 2i + 1 of the output.
kernel void attn(constant QwenAttnArgs & a [[buffer(0)]], device const float * Q [[buffer(1)]], device const float * K [[buffer(2)]],
                 device const float * V [[buffer(3)]], device float * Y [[buffer(4)]], threadgroup float * S [[threadgroup(0)]],
                 uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]]) {
    const uint c = a.heads * 64, ck = a.kv_heads * 64, n = a.n, q0 = tg.x * 8, nk = max(n / 2, q0 + 8);
    const ulong kv = (ulong) tg.z * n * ck + tg.y / (a.heads / a.kv_heads) * 64;
    device const float * q = Q + ((ulong) tg.z * n + q0) * c + tg.y * 64;
    device const float * k = K + kv;
    device const float * v = V + kv;
    simdgroup_float8x8 mq[8], mo[8];
    for (uint i = 0; i < 8; ++i) {
        simdgroup_load(mq[i], q + 8 * i, c);
        mo[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
    for (uint kb = 0; kb < nk; kb += 8) {
        simdgroup_float8x8 ms = make_filled_simdgroup_matrix<float, 8>(0.0f);
        for (uint i = 0; i < 8; ++i) {
            simdgroup_float8x8 mk;
            simdgroup_load(mk, k + (ulong) kb * ck + 8 * i, ck, 0, true);
            simdgroup_multiply_accumulate(ms, mq[i], mk, ms);
        }
        simdgroup_store(ms, S + kb, n);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sum[8];
    for (uint r = 0; r < 8; ++r) {
        threadgroup float * s = S + r * n;
        const uint lim = max(n / 2, q0 + r + 1);
        float m = -INFINITY, l = 0;
        for (uint t = ti; t < lim; t += 32) m = max(m, s[t]);
        m = simd_max(m);
        for (uint t = ti; t < nk; t += 32) {
            const float p = t < lim ? exp((s[t] - m) * 0.125f) : 0.0f;   // the scores are q k^T / 8
            s[t] = p;
            l += p;
        }
        sum[r] = simd_sum(l);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kb = 0; kb < nk; kb += 8) {
        simdgroup_float8x8 mp;
        simdgroup_load(mp, S + kb, n);
        for (uint j = 0; j < 8; ++j) {
            simdgroup_float8x8 mv;
            simdgroup_load(mv, v + (ulong) kb * ck + 8 * j, ck);
            simdgroup_multiply_accumulate(mo[j], mp, mv, mo[j]);
        }
    }
    device float * y = Y + ((ulong) tg.z * n + q0) * c + tg.y * 64;
    for (uint j = 0; j < 8; ++j) simdgroup_store(mo[j], y + 8 * j, c);
    threadgroup_barrier(mem_flags::mem_device);

    device float2 * o = (device float2 *) y + ti;
    for (uint r = 0; r < 8; ++r, o += c / 2) *o = *o / sum[r];
}

struct QwenSwigluArgs { uint c4; };

// Y = silu(G) * U; gid.x counts float4 of a row
kernel void swiglu(constant QwenSwigluArgs & a [[buffer(0)]], device const float4 * G [[buffer(1)]], device const float4 * U [[buffer(2)]],
                   device float4 * Y [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
    const ulong i = (ulong) gid.y * a.c4 + gid.x;
    const float4 g = G[i];
    Y[i] = g / (1.0f + exp(-g)) * U[i];
}
