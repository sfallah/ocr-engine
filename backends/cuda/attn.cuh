// Fused attention over heads of 64 in exact f32, shared by the SAM and CLIP ops. The scores are never stored.
//
// A block takes BQ = 64 or 128 queries of one (group, head) and walks the keys in blocks of 64, in order, the next
// block loaded into registers while the current one is used. Its 2 BQ threads hold 8 queries x 4 keys of the scores
// and 8 queries x 4 columns of the output: both products are FFMA register tiles over shared memory, every score
// one fma chain over the 64 columns in order, every output one chain over the keys in order. The softmax is online: per key block the row maximum, exp(s - max) and a rescale of the sum and
// the output by exp(old max - new max). Every value depends only on n and the data, so a row gives the same bits
// in any batch.
//
// GQ (the Qwen2 tower): the keys and values have fewer heads than the queries and strides of their own, and query i
// sees the keys before max(half, i + 1) only. A block walks the keys up to the last one any of its queries sees; a
// key a query does not see has probability 0 for it, which leaves its sum and its output as they are.
#pragma once

#include "cuda_ctx.h"

namespace eng {

struct attn_args {
    const float * q, * k, * v;      // the rows of group z, head h start at base + z * zs + h * hs, ld apart
    float *       y;                // likewise with ys, yhs, ldy
    uint64_t      zs, hs, ys, yhs;
    uint32_t      ld, ldy, n, heads;
    float         scale;
    const float * rel_h, * rel_w;   // [z][h][n][side]: the bias of key (kh, kw) is rel_h[kh] + rel_w[kw]; or none
    uint32_t      side;
    // GQ: the rows of k and v of group z, query head h start at base + z * kzs + (h / kdiv) * hs, kld apart
    uint64_t      kzs;
    uint32_t      kld, kdiv, half;
};

constexpr int ATT_B = 64;   // keys per step

// a 64 x 64 f32 tile as float4, chunks of a row permuted by the row's group of 4: the reads of the products
// below hit distinct banks
__device__ inline int att_swz(int r, int c4) { return r * 16 + (c4 ^ ((r >> 2) & 7)); }

template <int BQ> constexpr size_t attn_smem() { return (size_t) (2 * BQ + ATT_B) * 64 * 4; }

template <bool REL, int BQ, bool GQ = false>
__global__ void __launch_bounds__(2 * BQ, 128 / BQ) k_attn(const attn_args a) {
    constexpr int NT = 2 * BQ, KV = ATT_B * 16 / NT;   // float4 of K and of V a thread loads per step
    extern __shared__ float4 smem[];
    float4 * sq = smem, * sk = sq + BQ * 16, * sv = sk + BQ * 16;   // sk holds the keys, then the probabilities
    const int t = threadIdx.x, qg = t / 16, cg = t % 16;
    const uint32_t z = blockIdx.z, h = blockIdx.y, q0 = blockIdx.x * BQ, n = a.n;
    const uint64_t base = z * a.zs + h * a.hs, kbase = GQ ? z * a.kzs + (h / a.kdiv) * a.hs : base;
    const float * Q = a.q + base, * K = a.k + kbase, * V = a.v + kbase;
    const uint32_t kld = GQ ? a.kld : a.ld;
    const uint32_t nk = GQ ? min(n, max(a.half, q0 + BQ)) : n;   // the keys the block walks
    const float4 zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int f = t + NT * i, r = f / 16, c = f % 16;
        sq[att_swz(r, c)] = q0 + r < n ? *(const float4 *) (Q + (size_t) (q0 + r) * a.ld + c * 4) : zero;
    }
    float4 pk[KV], pv[KV];
    const auto fetch = [&](uint32_t k0) {
        #pragma unroll
        for (int i = 0; i < KV; ++i) {
            const int f = t + NT * i, r = f / 16, c = f % 16;
            const bool in = k0 + r < n;
            pk[i] = in ? *(const float4 *) (K + (size_t) (k0 + r) * kld + c * 4) : zero;
            pv[i] = in ? *(const float4 *) (V + (size_t) (k0 + r) * kld + c * 4) : zero;
        }
    };
    fetch(0);
    const uint64_t rel_row = ((uint64_t) z * a.heads + h) * n;

    float o[8][4], m[8], l[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        m[i] = -INFINITY;
        l[i] = 0.0f;
        #pragma unroll
        for (int d = 0; d < 4; ++d) o[i][d] = 0.0f;
    }

    for (uint32_t k0 = 0; k0 < nk; k0 += ATT_B) {
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < KV; ++i) {
            const int f = t + NT * i, r = f / 16, c = f % 16;
            sk[att_swz(r, c)] = pk[i];
            sv[att_swz(r, c)] = pv[i];
        }
        __syncthreads();
        if (k0 + ATT_B < nk) fetch(k0 + ATT_B);

        float s[8][4];
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j) s[i][j] = 0.0f;
        #pragma unroll 4
        for (int c = 0; c < 16; ++c) {
            float4 kv[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) kv[j] = sk[att_swz(cg * 4 + j, c)];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float4 qv = sq[att_swz(qg * 8 + i, c)];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    s[i][j] = fmaf(qv.x, kv[j].x, s[i][j]);
                    s[i][j] = fmaf(qv.y, kv[j].y, s[i][j]);
                    s[i][j] = fmaf(qv.z, kv[j].z, s[i][j]);
                    s[i][j] = fmaf(qv.w, kv[j].w, s[i][j]);
                }
            }
        }

        uint32_t kh[4], kw[4];
        bool live[4];
        const uint32_t key0 = k0 + cg * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t key = key0 + j;
            live[j] = key < n;
            if (REL) { kh[j] = key / a.side; kw[j] = key % a.side; }
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t q = min(q0 + qg * 8 + i, n - 1);
            const float * rh = REL ? a.rel_h + (rel_row + q) * a.side : nullptr;
            const float * rw = REL ? a.rel_w + (rel_row + q) * a.side : nullptr;
            const uint32_t lim = GQ ? max(a.half, q + 1) : n;   // the keys query q sees
            float mx = -INFINITY;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float x = s[i][j] * a.scale;
                if (REL && live[j]) x = x + __ldg(rh + kh[j]) + __ldg(rw + kw[j]);
                s[i][j] = live[j] && (!GQ || key0 + j < lim) ? x : -INFINITY;
                mx = fmaxf(mx, s[i][j]);
            }
            #pragma unroll
            for (int w = 1; w < 16; w <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, w));
            const float mn = fmaxf(m[i], mx), corr = expf(m[i] - mn);
            m[i] = mn;
            #pragma unroll
            for (int j = 0; j < 4; ++j) s[i][j] = expf(s[i][j] - mn);
            l[i] = l[i] * corr + ((s[i][0] + s[i][1]) + (s[i][2] + s[i][3]));
            #pragma unroll
            for (int d = 0; d < 4; ++d) o[i][d] *= corr;
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 8; ++i) sk[att_swz(qg * 8 + i, cg)] = make_float4(s[i][0], s[i][1], s[i][2], s[i][3]);
        __syncthreads();

        #pragma unroll 4
        for (int c = 0; c < 16; ++c) {
            float4 vv[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) vv[j] = sv[att_swz(c * 4 + j, cg)];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float4 p = sk[att_swz(qg * 8 + i, c)];
                o[i][0] = fmaf(p.x, vv[0].x, o[i][0]); o[i][1] = fmaf(p.x, vv[0].y, o[i][1]); o[i][2] = fmaf(p.x, vv[0].z, o[i][2]); o[i][3] = fmaf(p.x, vv[0].w, o[i][3]);
                o[i][0] = fmaf(p.y, vv[1].x, o[i][0]); o[i][1] = fmaf(p.y, vv[1].y, o[i][1]); o[i][2] = fmaf(p.y, vv[1].z, o[i][2]); o[i][3] = fmaf(p.y, vv[1].w, o[i][3]);
                o[i][0] = fmaf(p.z, vv[2].x, o[i][0]); o[i][1] = fmaf(p.z, vv[2].y, o[i][1]); o[i][2] = fmaf(p.z, vv[2].z, o[i][2]); o[i][3] = fmaf(p.z, vv[2].w, o[i][3]);
                o[i][0] = fmaf(p.w, vv[3].x, o[i][0]); o[i][1] = fmaf(p.w, vv[3].y, o[i][1]); o[i][2] = fmaf(p.w, vv[3].z, o[i][2]); o[i][3] = fmaf(p.w, vv[3].w, o[i][3]);
            }
        }
    }

    float * Y = a.y + z * a.ys + h * a.yhs;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float sum = l[i];
        #pragma unroll
        for (int w = 1; w < 16; w <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, w);
        const float inv = 1.0f / sum;
        const uint32_t q = q0 + qg * 8 + i;
        if (q < n) *(float4 *) (Y + (size_t) q * a.ldy + cg * 4) = make_float4(o[i][0] * inv, o[i][1] * inv, o[i][2] * inv, o[i][3] * inv);
    }
}

template <bool REL, int BQ>
void attn_launch_bq(gpu * g, const attn_args & a, uint32_t groups) {
    static const bool set = [] { CUDA_CHECK(cudaFuncSetAttribute(k_attn<REL, BQ>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) attn_smem<BQ>())); return true; }();
    (void) set;
    const dim3 grid((a.n + BQ - 1) / BQ, a.heads, groups);
    k_attn<REL, BQ><<<grid, 2 * BQ, attn_smem<BQ>(), cuda_stream(g)>>>(a);
    CUDA_LAUNCHED();
}

// the grouped, masked attention of the Qwen2 tower: a.kzs, a.kld, a.kdiv and a.half are set
inline void attn_launch_grouped(gpu * g, const attn_args & a, uint32_t groups) {
    static const bool set = [] { CUDA_CHECK(cudaFuncSetAttribute(k_attn<false, 64, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) attn_smem<64>())); return true; }();
    (void) set;
    const dim3 grid((a.n + 63) / 64, a.heads, groups);
    k_attn<false, 64, true><<<grid, 128, attn_smem<64>(), cuda_stream(g)>>>(a);
    CUDA_LAUNCHED();
}

// 128 queries a block where there are enough of them, 64 for the windows, the CLIP tower and older cards (48 KB of shared memory)
inline void attn_launch(gpu * g, const attn_args & a, uint32_t groups) {
    const bool big = a.n >= 1024 && tensor_cores(g);
    if (a.rel_h) { if (big) attn_launch_bq<true, 128>(g, a, groups); else attn_launch_bq<true, 64>(g, a, groups); }
    else         { if (big) attn_launch_bq<false, 128>(g, a, groups); else attn_launch_bq<false, 64>(g, a, groups); }
}

} // namespace eng
