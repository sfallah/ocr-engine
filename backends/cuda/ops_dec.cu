// The decoder ops of ops_dec.h on CUDA.
//
// Summation order. A dot product over the inputs of a bf16 weight row: the f32 activation is cut into PIECES bf16
// pieces (x = hi + mid + lo exactly with three), so every product with the stored bf16 weight is exact. Per step of
// 16 inputs the pieces go lo to hi through mma.sync m16n8k16 into a zeroed f32 fragment (the tensor core's own
// rounding covers one step), and the steps are added to the f32 sum in input order with IEEE adds. The matrix
// kernel of a prefill (tokens as the rows of A, weight rows as the columns of B) and the streaming kernels of a decode
// step (the token as row 0 of A, the other rows zero) issue exactly these steps, and an element of an mma result
// depends only on its own row and column, so a position has the same bits from either, at any batch size.
// The router's dot product over f32 weights is 32 fused chains over consecutive 32nds of the inputs, added by a
// butterfly; one kernel computes it for any number of tokens. RMS norms are one fused chain of squares per lane,
// added by a butterfly; the step kernels norm their input with the same code.
//
// Attention, for a query at position i and a head:
//   score of key j  = scale * (q . k), one fused chain from zero over the head in order
//   weight          = expf(score - the largest score of the query's keys)
//   chains          = NCH chains; key j goes to chain (j / KB) % NCH, a chain takes its keys in position order,
//                     fused multiply-adds from zero; the chains are added in order 0 .. NCH - 1 from zero
//   mix             = (the chains of weight * value) / (the chains of the weights, summed the same way)
// The tiled kernels of a prefill run the chains one after the other over key blocks; a decode step runs them in
// parallel and adds them in a second kernel. Keys that are not the query's are skipped, never multiplied by zero.
//
// Block-quantized weights have kernels and a summation order of their own: quant.cuh. So have cards without tensor cores: fma.cuh.
//
// Elementwise arithmetic is written with the _rn intrinsics where a contraction would change the bits between the
// kernel of a prefill and that of a step.
#include "cuda_ctx.h"
#include "dec.h"
#include "ops_dec.h"
#include "quant.h"

#include <memory>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>

namespace eng {

namespace {

constexpr uint32_t KB = 32;        // keys per block of the attention chains
constexpr uint32_t NCH = 32;       // chains of the attention sums
constexpr size_t   S_BUDGET = 512u << 20;   // bytes of scores per attention pass of a prefill
constexpr uint32_t N_PART = 128;   // runs of the vocabulary in the greedy choice
constexpr uint32_t FEW = 16;       // rows of one fragment of the tensor core: up to so many, the matrix kernels take tiles of 16
// rows of a tile of the routed matrix kernel for n tokens; the groups of the experts are padded to it
__host__ __device__ constexpr uint32_t tile_rows(uint32_t n) { return n <= FEW ? 16 : 32; }
constexpr uint32_t NONE = 0xffffffffu;
constexpr size_t   MIX_ROWS = 16384;   // rows of a feed-forward step of mixed types
constexpr int PIECES = 3;         // bf16 pieces of an activation: with three, x = hi + mid + lo exactly

void require(bool ok, const char * what) {
    if (!ok) { fprintf(stderr, "ops_dec: %s\n", what); abort(); }
}

__device__ __forceinline__ float bf_lo(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bf_hi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }

__device__ __forceinline__ float swiglu(float g, float u) { return __fmul_rn(__fdiv_rn(g, __fadd_rn(1.0f, expf(-g))), u); }

// ---- the dot product over bf16 weights: x in PIECES bf16 pieces against the exact weights on mma.sync

__device__ __forceinline__ uint32_t bf16_bits(float x) { return (uint32_t) __bfloat16_as_ushort(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float bf16_val(uint32_t b) { return __uint_as_float(b << 16); }

// the cache in its type, f32 or f16: one value to p, rounded to nearest even
// four values of the cache as loaded, then as f32: a batch of loads goes out before any convert
template <typename T> struct raw4_t;
template <> struct raw4_t<float> { using type = float4; };
template <> struct raw4_t<__half> { using type = uint2; };
__device__ __forceinline__ float4 ldraw(const float * p) { return *(const float4 *) p; }
__device__ __forceinline__ uint2 ldraw(const __half * p) { return *(const uint2 *) p; }
__device__ __forceinline__ float4 cvt4(float4 r) { return r; }
__device__ __forceinline__ float4 cvt4(uint2 r) {
    const float2 a = __half22float2(__halves2half2(__ushort_as_half((unsigned short) (r.x & 0xffff)), __ushort_as_half((unsigned short) (r.x >> 16))));
    const float2 b = __half22float2(__halves2half2(__ushort_as_half((unsigned short) (r.y & 0xffff)), __ushort_as_half((unsigned short) (r.y >> 16))));
    return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ void st1(float * p, float v) { *p = v; }
__device__ __forceinline__ void st1(__half * p, float v) { *p = __float2half_rn(v); }

// x -> PIECES bf16, hi first; the remainders are exact in f32
__device__ __forceinline__ void split(float x, uint32_t (&p)[PIECES]) {
#pragma unroll
    for (int i = 0; i < PIECES; ++i) {
        p[i] = bf16_bits(x);
        x -= bf16_val(p[i]);
    }
}

__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if HAS_MMA
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    __trap();
#endif
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void * p) {
    const uint32_t a = (uint32_t) __cvta_generic_to_shared(p);
#if HAS_MMA
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
#else
    __trap();
#endif
}

__device__ __forceinline__ void cp_async16(void * dst, const void * src) {
    const uint32_t d = (uint32_t) __cvta_generic_to_shared(dst);
#if HAS_MMA
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(src));
#else
    __trap();
#endif
}
__device__ __forceinline__ void cp_commit() {
#if HAS_MMA
    asm volatile("cp.async.commit_group;\n");
#endif
}
template <int N> __device__ __forceinline__ void cp_wait() {
#if HAS_MMA
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

// A step of 16 inputs is the pieces lo to hi into a zeroed fragment, which is then added to the f32 sum. The kernels
// issue the steps of many fragments piece by piece, so the tensor core is not waiting on one chain.

// One token, a warp: the sums of MV_R consecutive weight rows (row stride `stride`), x in shared memory, n % 64 == 0.
// The token is row 0 of the A fragment, the rows the columns of B, as in the prefill kernel. The weights stream
// through NS stages of shared memory, 64 inputs of the rows each. Lane t < 4 ends with rows 8j + 2t + c in out[j][c].
// The second half of the rows can sit elsewhere: row MV_R / 2 + r is weight row half + r.
constexpr int MV_KC = 64, MV_LD = MV_KC / 2 + 4;   // words per row of a stage: 16-byte reads of 8 rows hit distinct banks
constexpr int MV_R = 16, MV_NJ = MV_R / 8;   // rows of a warp of the step kernels
// xp: the pieces of x, xp[p][i] = the bf16 pair (2i, 2i + 1) of piece p, as split() cuts them (make_pieces).
__device__ __forceinline__ void make_pieces(const float * x, uint32_t * __restrict__ xp, uint32_t n) {
    constexpr int U = 8;   // loads of a thread in flight: all of them before the first split
    const uint32_t n4 = n / 4, h = n / 2;
    for (uint32_t i0 = threadIdx.x; i0 < n4; i0 += U * blockDim.x) {
        float4 v[U];
#pragma unroll
        for (int u = 0; u < U; u++) {
            const uint32_t i = i0 + u * blockDim.x;
            if (i < n4) v[u] = ((const float4 *) x)[i];
        }
#pragma unroll
        for (int u = 0; u < U; u++) {
            const uint32_t i = i0 + u * blockDim.x;
            if (i >= n4) break;
            uint32_t p0[PIECES], p1[PIECES], p2[PIECES], p3[PIECES];
            split(v[u].x, p0); split(v[u].y, p1); split(v[u].z, p2); split(v[u].w, p3);
#pragma unroll
            for (int p = 0; p < PIECES; p++) {
                xp[p * h + 2 * i] = p0[p] | p1[p] << 16;
                xp[p * h + 2 * i + 1] = p2[p] | p3[p] << 16;
            }
        }
    }
}

// stage c of the weights of warp_rows into shared memory
template <int NS, int R>
__device__ __forceinline__ void mv_issue(const uint16_t * __restrict__ w, size_t stride, uint32_t * st, uint32_t half, int c) {
    const int lane = threadIdx.x & 31;
    uint32_t * s = st + (c % NS) * R * MV_LD;
#pragma unroll
    for (int it = 0; it < (R * 8 + 31) / 32; it++) {
        const int i = lane + 32 * it, r = i / 8, seg = i % 8;
        if (i < R * 8) cp_async16(s + r * MV_LD + seg * 4, w + (r < R / 2 ? r : half + r - R / 2) * stride + (size_t) c * MV_KC + seg * 8);
    }
}

// The first NS - 1 stages; a kernel starts them before it prepares x, which they do not need.
template <int NS, int R = MV_R>
__device__ __forceinline__ void warp_rows_start(const uint16_t * __restrict__ w, size_t stride, uint32_t n, uint32_t * st, uint32_t half = R / 2) {
#pragma unroll
    for (int c = 0; c < NS - 1; c++) {
        if (c < (int) (n / MV_KC)) mv_issue<NS, R>(w, stride, st, half, c);
        cp_commit();
    }
}

// after warp_rows_start with the same arguments
template <int NS, int R = MV_R, int NJ = R / 8>
__device__ __forceinline__ void warp_rows(const uint16_t * __restrict__ w, size_t stride, const uint32_t * xp, uint32_t n, uint32_t * st, float (&out)[NJ][2],
                                          uint32_t half = R / 2) {
    const int lane = threadIdx.x & 31, g = lane / 4, t = lane % 4;
    const int nk = n / MV_KC;
    const auto issue = [&](int c) { mv_issue<NS, R>(w, stride, st, half, c); };
#pragma unroll
    for (int j = 0; j < NJ; j++) out[j][0] = out[j][1] = 0.0f;
    for (int c = 0; c < nk; c++) {
        cp_wait<NS - 2>();
        __syncwarp();
        const uint32_t * s = st + (c % NS) * R * MV_LD;
        uint32_t a[4][PIECES][4] = {};
        if (g == 0) {
#pragma unroll
            for (int kb = 0; kb < 4; kb++)
#pragma unroll
                for (int p = 0; p < PIECES; p++) {
                    const uint32_t * x = xp + p * (n / 2) + c * (MV_KC / 2) + kb * 8 + t;
                    a[kb][p][0] = x[0];
                    a[kb][p][2] = x[4];
                }
        }
        float d[4][NJ][4];
        uint32_t b[4][NJ][2];
#pragma unroll
        for (int kb = 0; kb < 4; kb++)
#pragma unroll
            for (int j = 0; j < NJ; j++) {
                const uint32_t * row = s + (8 * j + g) * MV_LD + kb * 8 + t;
                b[kb][j][0] = row[0];
                b[kb][j][1] = row[4];
                d[kb][j][0] = d[kb][j][1] = d[kb][j][2] = d[kb][j][3] = 0.0f;
            }
#pragma unroll
        for (int p = PIECES - 1; p >= 0; --p)
#pragma unroll
            for (int kb = 0; kb < 4; kb++)
#pragma unroll
                for (int j = 0; j < NJ; j++) mma_bf16(d[kb][j], a[kb][p], b[kb][j][0], b[kb][j][1]);
#pragma unroll
        for (int kb = 0; kb < 4; kb++)
#pragma unroll
            for (int j = 0; j < NJ; j++) {
                out[j][0] += d[kb][j][0];
                out[j][1] += d[kb][j][1];
            }
        __syncwarp();
        if (c + NS - 1 < nk) issue(c + NS - 1);
        cp_commit();
    }
}

constexpr int MV_NS = 4;   // stages of the weight stream of a warp

// One warp: y = rmsnorm(x) * gamma over c values (c % 128 == 0, c <= 2048). Lane l holds float4 l, l + 32, ...; its
// squares go into one fused chain in that order, the lanes are added by a butterfly.
constexpr int NORM_V = 16;
__device__ __forceinline__ float warp_sum_(float v) {   // warp_sum, needed before it is defined
    for (int m = 16; m; m >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, m));
    return v;
}
__device__ __forceinline__ void warp_norm(const float * x, const float * gamma, float * y, uint32_t c, float eps) {
    const uint32_t lane = threadIdx.x & 31, per = c / 128;
    const float4 * x4 = (const float4 *) x;
    float4 v[NORM_V];
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < NORM_V; i++) {
        if (i >= (int) per) break;
        v[i] = x4[lane + 32 * i];
        s = fmaf(v[i].x, v[i].x, s); s = fmaf(v[i].y, v[i].y, s); s = fmaf(v[i].z, v[i].z, s); s = fmaf(v[i].w, v[i].w, s);
    }
    s = warp_sum_(s);
    const float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(s, (float) c), eps)));
#pragma unroll
    for (int i = 0; i < NORM_V; i++) {
        if (i >= (int) per) break;
        const float4 g = ((const float4 *) gamma)[lane + 32 * i];
        ((float4 *) y)[lane + 32 * i] = make_float4(__fmul_rn(__fmul_rn(v[i].x, inv), g.x), __fmul_rn(__fmul_rn(v[i].y, inv), g.y),
                                                    __fmul_rn(__fmul_rn(v[i].z, inv), g.z), __fmul_rn(__fmul_rn(v[i].w, inv), g.w));
    }
}

__global__ void __launch_bounds__(256) k_norm(const float * X, const float * gamma, float * Y, uint32_t n, uint32_t c, float eps) {
    pdl_wait();
    const uint32_t r = blockIdx.x * 8 + threadIdx.x / 32;
    if (r < n) warp_norm(X + (size_t) r * c, gamma, Y + (size_t) r * c, c, eps);
}
constexpr size_t MV_STAGE = (size_t) MV_NS * MV_R * MV_LD * 4;   // bytes of a warp's stages

__host__ __device__ constexpr size_t pieces_bytes(uint32_t n) { return (size_t) PIECES * n * 2; }

__device__ __forceinline__ float warp_max(float v) {
    for (int m = 16; m; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {   // a butterfly: every lane gets the same bits
    for (int m = 16; m; m >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, m));
    return v;
}
// ---- prompt embeddings

__global__ void k_embed(const uint2 * slots, const uint16_t * tok, const float4 * global, const float4 * tiles, const float4 * newline,
                        const float4 * sep, float4 * y, uint32_t c4) {
    pdl_wait();
    const uint2 s = slots[blockIdx.x];
    for (uint32_t i = threadIdx.x; i < c4; i += blockDim.x) {
        const size_t at = (size_t) s.y * c4 + i;
        float4 v;
        switch (s.x) {
            case SLOT_TOKEN: {
                if (!tok) return;   // k_q_embed writes it
                const uint2 w = ((const uint2 *) tok)[at];
                v = make_float4(bf_lo(w.x), bf_hi(w.x), bf_lo(w.y), bf_hi(w.y));
                break;
            }
            case SLOT_GLOBAL: v = global[at]; break;
            case SLOT_LOCAL: v = tiles[at]; break;
            case SLOT_NEWLINE: v = newline[i]; break;
            default: v = sep[i];
        }
        y[(size_t) blockIdx.x * c4 + i] = v;
    }
}

// ---- linear layers

// One token: y_m[o] = (r[o] +) x . w_m[o] for the matrix m = blockIdx.y; a warp 32 outputs.
struct gemv_args {
    const uint16_t * w[3];
    float *          y[3];
};

// GV_R rows a warp
template <int GV_R>
__global__ void __launch_bounds__(32) k_gemv(const float * x, gemv_args a, const float * r, uint32_t n_in, uint32_t n_out, const float * gamma, float eps) {
    extern __shared__ __align__(16) float sm[];
    float * xs = sm;                                              // the normed x, when there is a norm
    uint32_t * xp = (uint32_t *) (sm + (gamma ? n_in : 0));
    uint32_t * st = xp + pieces_bytes(n_in) / 4 + (threadIdx.x / 32) * (MV_STAGE / 4);
    const uint32_t r0 = (blockIdx.x + threadIdx.x / 32) * GV_R;
    if (r0 < n_out) warp_rows_start<MV_NS, GV_R>(a.w[blockIdx.y] + (size_t) r0 * n_in, n_in, n_in, st);
    pdl_wait();   // the weights above do not depend on the kernel before
    if (gamma) {
        if (threadIdx.x < 32) warp_norm(x, gamma, xs, n_in, eps);
        __syncthreads();
    }
    make_pieces(gamma ? xs : x, xp, n_in);
    __syncthreads();
    if (r0 >= n_out) return;
    float out[GV_R / 8][2];
    warp_rows<MV_NS, GV_R>(a.w[blockIdx.y] + (size_t) r0 * n_in, n_in, xp, n_in, st, out);
    const uint32_t lane = threadIdx.x % 32;
    if (lane >= 4) return;
#pragma unroll
    for (int j = 0; j < GV_R / 8; j++)
#pragma unroll
        for (int c = 0; c < 2; c++) {
            const uint32_t o = r0 + 8 * j + 2 * lane + c;
            a.y[blockIdx.y][o] = r ? __fadd_rn(r[o], out[j][c]) : out[j][c];
        }
}

// k_gemv<16> with 8 rows a warp and GL_KC inputs of each row a stage, the same steps in the same order; the GL_W
// warps of a block share x. The GB10 streams long runs of few rows faster: the head 1374 -> 1278 us. With one warp a
// block it is as fast on the RTX 4000 at full clock, but a decode there runs at ~1800 MHz (70 W limit), where it took
// 1259 us; two warps keep it at 1225. n_in is fixed at compile time: as a runtime value the loop is not unrolled
// and the head takes 1448 us.
constexpr int GL_R = 8, GL_W = 2, GL_KC = 640, GL_NS = 2, GL_LD = GL_KC / 2 + 4;
constexpr size_t GL_STAGES = (size_t) GL_NS * GL_R * GL_LD * 4;
__device__ __forceinline__ void gl_issue(const uint16_t * __restrict__ w, uint32_t n, uint32_t * st, int c) {
    constexpr int SEGS = GL_KC / 8;
    uint32_t * s = st + (c % GL_NS) * GL_R * GL_LD;
#pragma unroll
    for (int it = 0; it < GL_R * SEGS / 32; it++) {
        const int i = (threadIdx.x & 31) + 32 * it, r = i / SEGS, seg = i % SEGS;
        cp_async16(s + r * GL_LD + seg * 4, w + (size_t) r * n + (size_t) c * GL_KC + seg * 8);
    }
}
template <uint32_t n_in>
__global__ void __launch_bounds__(32 * GL_W) k_gemv_long(const float * x, gemv_args a, const float * r, uint32_t n_out, const float * gamma, float eps) {
    extern __shared__ __align__(16) float sm[];
    float * xs = sm;
    uint32_t * xp = (uint32_t *) (sm + (gamma ? n_in : 0));
    uint32_t * st = xp + pieces_bytes(n_in) / 4 + (threadIdx.x / 32) * (GL_STAGES / 4);
    const uint32_t r0 = (blockIdx.x * GL_W + threadIdx.x / 32) * GL_R;
    const uint16_t * w = a.w[blockIdx.y] + (size_t) r0 * n_in;
    constexpr int nk = n_in / GL_KC;
#pragma unroll
    for (int c = 0; c < GL_NS - 1; c++) {
        if (c < nk) gl_issue(w, n_in, st, c);
        cp_commit();
    }
    pdl_wait();   // the weights above do not depend on the kernel before
    if (gamma) {
        if (threadIdx.x < 32) warp_norm(x, gamma, xs, n_in, eps);
        __syncthreads();
    }
    make_pieces(gamma ? xs : x, xp, n_in);
    __syncthreads();
    const int lane = threadIdx.x & 31, g = lane / 4, t = lane % 4;
    float out[2] = { 0.0f, 0.0f };
    for (int c = 0; c < nk; c++) {
        cp_wait<GL_NS - 2>();
        __syncwarp();
        if (c + GL_NS - 1 < nk) gl_issue(w, n_in, st, c + GL_NS - 1);   // its buffer was read in the step before
        cp_commit();
        const uint32_t * s = st + (c % GL_NS) * GL_R * GL_LD;
#pragma unroll 1
        for (int q = 0; q < GL_KC / MV_KC; q++) {
            const uint32_t k0 = c * GL_KC + q * MV_KC;
            uint32_t av[4][PIECES][4] = {};
            if (g == 0) {
#pragma unroll
                for (int kb = 0; kb < 4; kb++)
#pragma unroll
                    for (int p = 0; p < PIECES; p++) {
                        const uint32_t * xv = xp + p * (n_in / 2) + k0 / 2 + kb * 8 + t;
                        av[kb][p][0] = xv[0];
                        av[kb][p][2] = xv[4];
                    }
            }
            float d[4][4];
            uint32_t b[4][2];
#pragma unroll
            for (int kb = 0; kb < 4; kb++) {
                const uint32_t * row = s + g * GL_LD + q * (MV_KC / 2) + kb * 8 + t;
                b[kb][0] = row[0];
                b[kb][1] = row[4];
                d[kb][0] = d[kb][1] = d[kb][2] = d[kb][3] = 0.0f;
            }
#pragma unroll
            for (int p = PIECES - 1; p >= 0; --p)
#pragma unroll
                for (int kb = 0; kb < 4; kb++) mma_bf16(d[kb], av[kb][p], b[kb][0], b[kb][1]);
#pragma unroll
            for (int kb = 0; kb < 4; kb++) {
                out[0] += d[kb][0];
                out[1] += d[kb][1];
            }
        }
        __syncwarp();
    }
    if (lane >= 4) return;
#pragma unroll
    for (int c = 0; c < 2; c++) {
        const uint32_t o = r0 + 2 * lane + c;
        a.y[blockIdx.y][o] = r ? __fadd_rn(r[o], out[c]) : out[c];
    }
}

// One token at position pos: q, k, v = rmsnorm(x) W^T, q and k rotated. A block a warp: MV_R rows of v, or for q and k
// rows h * hd + b MV_R / 2 .. and the MV_R / 2 rows hd / 2 after them, the pairs of the rotation in one lane.
template <typename T>
__global__ void __launch_bounds__(32) k_attn_in_step(const float * x, const float * gamma, float eps, const uint16_t * wq, const uint16_t * wk, const uint16_t * wv,
                                                     const float2 * tab, float * q, T * k, T * v, uint32_t c, uint32_t hd, uint32_t pos) {
    extern __shared__ __align__(16) float sm[];
    float * xs = sm;
    uint32_t * xp = (uint32_t *) (sm + c), * st = xp + pieces_bytes(c) / 4;
    const uint32_t mat = blockIdx.x / (c / MV_R), w = blockIdx.x % (c / MV_R), lane = threadIdx.x;
    const uint32_t per = hd / MV_R, h = w / per, b = w % per, half = hd / 2;
    const uint16_t * wm = mat == 2 ? wv + (size_t) w * MV_R * c : (mat ? wk : wq) + (size_t) (h * hd + b * (MV_R / 2)) * c;
    warp_rows_start<MV_NS>(wm, c, c, st, mat == 2 ? MV_R / 2 : half);
    pdl_wait();   // the weights above do not depend on the kernel before
    warp_norm(x, gamma, xs, c, eps);
    __syncwarp();
    make_pieces(xs, xp, c);
    __syncwarp();
    float out[MV_NJ][2];
    if (mat == 2) {
        const uint32_t r0 = w * MV_R;
        warp_rows<MV_NS>(wm, c, xp, c, st, out);
        if (lane < 4)
#pragma unroll
            for (int j = 0; j < MV_NJ; j++) { st1(v + r0 + 8 * j + 2 * lane, out[j][0]); st1(v + r0 + 8 * j + 2 * lane + 1, out[j][1]); }
        return;
    }
    warp_rows<MV_NS>(wm, c, xp, c, st, out, half);
    if (lane >= 4) return;
#pragma unroll
    for (int j = 0; j < MV_NJ / 2; j++)
#pragma unroll
        for (int cc = 0; cc < 2; cc++) {
            const uint32_t jj = b * (MV_R / 2) + 8 * j + 2 * lane + cc;
            const float2 cs = tab[(size_t) pos * half + jj];
            const float x1 = out[j][cc], x2 = out[j + MV_NJ / 2][cc];
            const float y1 = __fsub_rn(__fmul_rn(x1, cs.x), __fmul_rn(x2, cs.y)), y2 = __fadd_rn(__fmul_rn(x2, cs.x), __fmul_rn(x1, cs.y));
            if (mat) { st1(k + h * hd + jj, y1); st1(k + h * hd + half + jj, y2); }
            else { q[h * hd + jj] = y1; q[h * hd + half + jj] = y2; }
        }
}

// Y[t][o] = (R[t][o] +) X[t] . W[o]: BM x BN outputs per block of WM x WN warps, BK inputs per stage. The weights
// stream through NSB stages of shared memory (cp.async); x goes through registers one stage ahead and is split when it
// is stored. Per step of 16 inputs the pieces go lo to hi into a zeroed fragment, which is then added to the sum: the
// order of warp_rows. routed: the rows of tile blockIdx.y take the matrix TILE[blockIdx.y] of the stack W; info[0] =
// tiles in use. n_out % BN == 0, n_in % BK == 0.
// matrices of one shape applied to the same rows: y[i] = x w[i]^T, blockIdx.z = i
struct mm_mats { const void * w[3]; float * y[3]; };

template <int BM, int BN, int WM, int WN, int NSB, int BK>
__global__ void __launch_bounds__(WM * WN * 32) k_mm(const float * X, mm_mats a, const float * R,
                                                    uint32_t n, uint32_t n_in, uint32_t n_out, const uint32_t * tile, const uint32_t * info) {
    constexpr int NT = WM * WN * 32, LD = BK + 8;
    constexpr int TM = BM / WM, TN = BN / WN, MI = TM / 16, NJ = TN / 8;
    constexpr int A4 = BM * BK / 4 / NT, B8 = BN * BK / 8 / NT;
    static_assert(A4 >= 1 && B8 >= 1 && NJ % 2 == 0, "tile shape");
    extern __shared__ __align__(16) uint16_t smem_mm[];
    uint16_t (*As)[BM][LD] = (uint16_t (*)[BM][LD]) smem_mm;
    uint16_t (*Bs)[BN][LD] = (uint16_t (*)[BN][LD]) (smem_mm + PIECES * BM * LD);
    if (tile) pdl_wait();   // else the weights do not depend on the kernel before
    if (info && blockIdx.y >= info[0]) return;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, wm = warp / WN, wn = warp % WN;
    const uint32_t m0 = blockIdx.y * BM, o0 = blockIdx.x * BN;
    float * Y = a.y[blockIdx.z];
    const uint16_t * w = (const uint16_t *) a.w[blockIdx.z] + (tile ? (size_t) tile[blockIdx.y] * n_out * n_in : 0) + (size_t) o0 * n_in;
    const int nk = n_in / BK;

    float acc[MI][NJ][4];
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int j = 0; j < NJ; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][j][c] = 0.0f;

    const auto issue = [&](int kt) {
        if (kt < nk)
#pragma unroll
            for (int j = 0; j < B8; ++j) {
                const int f = tid + NT * j, r = f / (BK / 8), c = f % (BK / 8);
                cp_async16(&Bs[kt % NSB][r][c * 8], w + (size_t) r * n_in + kt * BK + c * 8);
            }
        cp_commit();
    };
    float4 ra[A4];
    const auto gload = [&](int kt) {
#pragma unroll
        for (int j = 0; j < A4; ++j) {
            const int f = tid + NT * j, r = f / (BK / 4), c = f % (BK / 4);
            const uint32_t gr = m0 + r;
            ra[j] = gr < n ? *(const float4 *) (X + (size_t) gr * n_in + kt * BK + c * 4) : make_float4(0, 0, 0, 0);
        }
    };
    const auto sstore = [&]() {
#pragma unroll
        for (int j = 0; j < A4; ++j) {
            const int f = tid + NT * j, r = f / (BK / 4), c = f % (BK / 4);
            uint32_t p0[PIECES], p1[PIECES], p2[PIECES], p3[PIECES];
            split(ra[j].x, p0); split(ra[j].y, p1); split(ra[j].z, p2); split(ra[j].w, p3);
#pragma unroll
            for (int p = 0; p < PIECES; ++p) *(uint2 *) &As[p][r][c * 4] = make_uint2(p0[p] | p1[p] << 16, p2[p] | p3[p] << 16);
        }
    };

#pragma unroll
    for (int st = 0; st < NSB - 1; ++st) issue(st);
    if (!tile) pdl_wait();
    gload(0);
    for (int kt = 0; kt < nk; ++kt) {
        sstore();
        cp_wait<NSB - 2>();
        __syncthreads();
        if (kt + 1 < nk) gload(kt + 1);
        issue(kt + NSB - 1);
        const int sb = kt % NSB;
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            uint32_t b[NJ][2];
#pragma unroll
            for (int j = 0; j < NJ; j += 2) {
                uint32_t r[4];
                ldmatrix_x4(r, &Bs[sb][wn * TN + j * 8 + (lane % 8) + (lane / 16) * 8][kk + ((lane / 8) % 2) * 8]);
                b[j][0] = r[0]; b[j][1] = r[1]; b[j + 1][0] = r[2]; b[j + 1][1] = r[3];
            }
            uint32_t a[MI][PIECES][4];
#pragma unroll
            for (int i = 0; i < MI; ++i)
#pragma unroll
                for (int p = 0; p < PIECES; ++p) ldmatrix_x4(a[i][p], &As[p][wm * TM + i * 16 + lane % 16][kk + (lane / 16) * 8]);
            float t[MI][NJ][4];
#pragma unroll
            for (int i = 0; i < MI; ++i)
#pragma unroll
                for (int j = 0; j < NJ; ++j) t[i][j][0] = t[i][j][1] = t[i][j][2] = t[i][j][3] = 0.0f;
#pragma unroll
            for (int p = PIECES - 1; p >= 0; --p)
#pragma unroll
                for (int i = 0; i < MI; ++i)
#pragma unroll
                    for (int j = 0; j < NJ; ++j) mma_bf16(t[i][j], a[i][p], b[j][0], b[j][1]);
#pragma unroll
            for (int i = 0; i < MI; ++i)
#pragma unroll
                for (int j = 0; j < NJ; ++j)
#pragma unroll
                    for (int c = 0; c < 4; ++c) acc[i][j][c] += t[i][j][c];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < MI; ++i) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t r = m0 + wm * TM + i * 16 + lane / 4 + h * 8;
            if (r >= n) continue;
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                const uint32_t o = o0 + wn * TN + j * 8 + (lane % 4) * 2;
                float2 v = make_float2(acc[i][j][2 * h], acc[i][j][2 * h + 1]);
                if (R) { const float2 q = *(const float2 *) (R + (size_t) r * n_out + o); v.x = __fadd_rn(q.x, v.x); v.y = __fadd_rn(q.y, v.y); }
                *(float2 *) (Y + (size_t) r * n_out + o) = v;
            }
        }
    }
}

template <int BM, int BN, int WM, int WN, int NSB, int BK = 32>
void launch_mm(gpu * g, uint32_t blocks_y, const float * x, const mm_mats & a, uint32_t mats, const float * r, uint32_t n, uint32_t n_in, uint32_t n_out,
               const uint32_t * tile, const uint32_t * info) {
    constexpr size_t smem = (size_t) (PIECES * BM + NSB * BN) * (BK + 8) * 2;
    static bool attr = false;
    if (!attr) { CUDA_CHECK(cudaFuncSetAttribute(k_mm<BM, BN, WM, WN, NSB, BK>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem)); attr = true; }
    pdl_launch(g, k_mm<BM, BN, WM, WN, NSB, BK>, dim3(n_out / BN, blocks_y, mats), dim3(WM * WN * 32), smem, x, a, r, n, n_in, n_out, tile, info);
}
// ---- attention

struct attn_args {
    uint32_t c, n_head, hd;
    uint32_t pos0, q0, nq;   // the queries of this pass: rows q0 .. q0 + nq - 1, positions pos0 + row
    uint32_t n_ref, lim, ring;
    uint32_t ld;             // scores per (query, head) in the scratch
    uint32_t by_pos;         // the scratch holds the score of key j at j (a prefill), else at its index among the query's keys
    float    scale;
};

// The keys of position i: [0, min(n_ref, i + 1)) and [win_first(i), i].
__device__ __forceinline__ uint32_t win_first(const attn_args & a, uint32_t i) { return i + 1 > a.lim ? i + 1 - (a.lim - a.n_ref) : a.n_ref; }
__device__ __forceinline__ uint32_t n_keys(const attn_args & a, uint32_t i) { return min(i + 1, a.lim); }
__device__ __forceinline__ bool key_of(const attn_args & a, uint32_t i, uint32_t j) { return j <= i && (j < a.n_ref || j >= win_first(a, i)); }
__device__ __forceinline__ uint32_t key_row(const attn_args & a, uint32_t j) { return j < a.n_ref ? j : a.n_ref + (j - a.n_ref) % a.ring; }
// position of the m-th key of position i
__device__ __forceinline__ uint32_t key_pos(const attn_args & a, uint32_t i, uint32_t m) { return m < a.n_ref ? m : win_first(a, i) + (m - a.n_ref); }
__device__ __forceinline__ uint32_t key_slot(const attn_args & a, uint32_t i, uint32_t j) { return a.by_pos || j < a.n_ref ? j : a.n_ref + (j - win_first(a, i)); }

// Decode step, one query: S[h][m] = the score of its m-th key. A block a head and 32 keys; the keys go through
// shared memory, a thread computes one score.
// BMX[h][block] = the largest score of the block
template <typename T>
__device__ __forceinline__ void scores_step(const attn_args & a, const float * Q, const T * K, float * __restrict__ S, float * __restrict__ BMX,
                                            uint32_t blk, uint32_t nb) {
    __shared__ float ks[32][129];
    __shared__ __align__(16) float qs[128];
    const uint32_t h = blockIdx.y, lane = threadIdx.x, i = a.pos0 + a.q0, nk = n_keys(a, i);
    const uint32_t m0 = blk * 32;
    for (uint32_t d = lane; d < a.hd; d += 32) qs[d] = Q[(size_t) a.q0 * a.c + h * a.hd + d];
#pragma unroll
    for (uint32_t r0 = 0; r0 < 32; r0 += 16) {
        typename raw4_t<T>::type raw[16];
#pragma unroll
        for (uint32_t u = 0; u < 16; u++) {
            const uint32_t m = m0 + r0 + u;
            raw[u] = m < nk ? ldraw(K + (size_t) key_row(a, key_pos(a, i, m)) * a.c + h * a.hd + lane * 4) : typename raw4_t<T>::type{};
        }
        float4 v[16];
#pragma unroll
        for (uint32_t u = 0; u < 16; u++) v[u] = cvt4(raw[u]);
#pragma unroll
        for (uint32_t u = 0; u < 16; u++) {
            ks[r0 + u][lane * 4] = v[u].x; ks[r0 + u][lane * 4 + 1] = v[u].y; ks[r0 + u][lane * 4 + 2] = v[u].z; ks[r0 + u][lane * 4 + 3] = v[u].w;
        }
    }
    __syncwarp();
    const uint32_t m = m0 + lane;
    float p = 0.0f;
#pragma unroll 16
    for (uint32_t d = 0; d < 128; d++) p = fmaf(qs[d], ks[lane][d], p);
    p = __fmul_rn(p, a.scale);
    if (m < nk) S[(size_t) h * a.ld + m] = p;
    const float mx = warp_max(m < nk ? p : -INFINITY);
    if (lane == 0) BMX[h * nb + blk] = mx;
}

template <typename T>
__global__ void k_scores_step(attn_args a, const float * Q, const T * K, float * __restrict__ S, float * __restrict__ BMX) {
    pdl_wait();
    scores_step(a, Q, K, S, BMX, blockIdx.x, gridDim.x);
}

// Prefill: S[q][h][j] = the score of key j for the query in row q0 + q, over tiles of 64 queries x 64 keys of a head;
// a thread 4 x 4, the head in chunks of 32; BMX[q][h][tile] = the largest score of the query's keys in the tile. Tiles
// without a key of their queries are skipped.
__global__ void __launch_bounds__(256) k_scores_tile(attn_args a, const float * __restrict__ Q, const float * __restrict__ K, float * __restrict__ S,
                                                     float * __restrict__ BMX) {
    __shared__ __align__(16) float qs[32][68];
    __shared__ __align__(16) float ks[32][68];
    const uint32_t h = blockIdx.y, j0 = blockIdx.x * 64, r0 = a.q0 + blockIdx.z * 64;
    const uint32_t i_lo = a.pos0 + r0, i_hi = a.pos0 + min(r0 + 64, a.q0 + a.nq) - 1;
    if (j0 > i_hi) return;
    if (j0 + 63 >= a.n_ref && j0 + 63 < win_first(a, i_lo) && j0 >= a.n_ref) return;
    const uint32_t tid = threadIdx.x, tx = tid % 16, ty = tid / 16;
    float acc[4][4] = {};
    for (uint32_t d0 = 0; d0 < 128; d0 += 32) {
        for (uint32_t idx = tid; idx < 64 * 8; idx += 256) {
            const uint32_t r = idx / 8, dq = idx % 8;
            const uint32_t row = r0 + r;
            const float4 q = row < a.q0 + a.nq ? *(const float4 *) (Q + (size_t) row * a.c + h * a.hd + d0 + 4 * dq) : make_float4(0, 0, 0, 0);
            qs[4 * dq][r] = q.x; qs[4 * dq + 1][r] = q.y; qs[4 * dq + 2][r] = q.z; qs[4 * dq + 3][r] = q.w;
            const uint32_t j = j0 + r;
            const float4 k = j <= i_hi ? *(const float4 *) (K + (size_t) key_row(a, j) * a.c + h * a.hd + d0 + 4 * dq) : make_float4(0, 0, 0, 0);
            ks[4 * dq][r] = k.x; ks[4 * dq + 1][r] = k.y; ks[4 * dq + 2][r] = k.z; ks[4 * dq + 3][r] = k.w;
        }
        __syncthreads();
#pragma unroll 8
        for (uint32_t d = 0; d < 32; d++) {
            const float4 qv = *(const float4 *) &qs[d][ty * 4], kv = *(const float4 *) &ks[d][tx * 4];
            const float qq[4] = { qv.x, qv.y, qv.z, qv.w }, kk[4] = { kv.x, kv.y, kv.z, kv.w };
#pragma unroll
            for (int x = 0; x < 4; x++)
#pragma unroll
                for (int y = 0; y < 4; y++) acc[x][y] = fmaf(qq[x], kk[y], acc[x][y]);
        }
        __syncthreads();
    }
    const uint32_t tiles = (a.ld + 63) / 64;
#pragma unroll
    for (int x = 0; x < 4; x++) {
        const uint32_t row = r0 + ty * 4 + x;
        const bool in = row < a.q0 + a.nq;
        float mx = -INFINITY;
#pragma unroll
        for (int y = 0; y < 4; y++) {
            const uint32_t j = j0 + tx * 4 + y;
            const float v = __fmul_rn(acc[x][y], a.scale);
            if (in && j < a.ld) {
                S[((size_t) (row - a.q0) * a.n_head + h) * a.ld + j] = v;
                if (key_of(a, a.pos0 + row, j)) mx = fmaxf(mx, v);
            }
        }
        for (int m = 8; m; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, m));
        if (in && tx == 0) BMX[((size_t) (row - a.q0) * a.n_head + h) * tiles + blockIdx.x] = mx;
    }
}

// Decode step: P[h][chain][hd] = the chain of weight * value, DC[h][chain] = the chain of the weights, the weights
// exp(score - the largest); a block a head and a chain, a lane 4 values.
template <typename T>
__device__ __forceinline__ void mix_step(const attn_args & a, const float * S, const float * BMX, uint32_t nb, const T * V,
                                         float * __restrict__ P, float * __restrict__ DC) {
    const uint32_t h = blockIdx.x, ch = blockIdx.y, lane = threadIdx.x, i = a.pos0 + a.q0;
    const uint32_t r1 = min(a.n_ref, i + 1), w0 = win_first(a, i);
    const float * s = S + (size_t) h * a.ld;
    float mx = -INFINITY;
    for (uint32_t b = lane; b < nb; b += 32) mx = fmaxf(mx, BMX[h * nb + b]);
    mx = warp_max(mx);
    float4 acc = make_float4(0, 0, 0, 0);
    float den = 0.0f;
    // keys j0 .. j1 - 1 in order, loaded 8 at a time
    const auto run = [&](uint32_t j0, uint32_t j1) {
        for (uint32_t j = j0; j < j1; j += 8) {
            float e[8];
            typename raw4_t<T>::type raw[8];
#pragma unroll
            for (uint32_t u = 0; u < 8; u++) {
                const bool ok = j + u < j1;
                e[u] = ok ? s[key_slot(a, i, j + u)] : 0.0f;
                raw[u] = ok ? ldraw(V + (size_t) key_row(a, j + u) * a.c + h * a.hd + lane * 4) : typename raw4_t<T>::type{};
            }
            float4 v[8];
#pragma unroll
            for (uint32_t u = 0; u < 8; u++) v[u] = cvt4(raw[u]);
#pragma unroll
            for (uint32_t u = 0; u < 8; u++) {
                if (j + u >= j1) break;
                const float w = expf(__fsub_rn(e[u], mx));
                den = __fadd_rn(den, w);
                acc.x = fmaf(w, v[u].x, acc.x); acc.y = fmaf(w, v[u].y, acc.y); acc.z = fmaf(w, v[u].z, acc.z); acc.w = fmaf(w, v[u].w, acc.w);
            }
        }
    };
    for (uint32_t b = ch; b * KB <= i; b += NCH) {
        const uint32_t lo = b * KB, hi = lo + KB;
        run(lo, min(hi, r1));
        run(max(lo, w0), min(hi, i + 1));
    }
    *(float4 *) (P + ((size_t) h * NCH + ch) * a.hd + lane * 4) = acc;
    if (lane == 0) DC[h * NCH + ch] = den;
}

template <typename T>
__global__ void k_mix_step(attn_args a, const float * S, const float * BMX, uint32_t nb, const T * V,
                           float * __restrict__ P, float * __restrict__ DC) {
    pdl_wait();
    mix_step(a, S, BMX, nb, V, P, DC);
}

// Y[h] = (the chains added in order) / (the chains of the weights added in order)
__device__ __forceinline__ void mix_sum(const attn_args & a, const float * P, const float * DC, float * __restrict__ Y) {
    const uint32_t h = blockIdx.x, v = threadIdx.x;
    float tot = 0.0f, den = 0.0f;
    for (uint32_t ch = 0; ch < NCH; ch++) {
        tot = __fadd_rn(tot, P[((size_t) h * NCH + ch) * a.hd + v]);
        den = __fadd_rn(den, DC[h * NCH + ch]);
    }
    Y[(size_t) a.q0 * a.c + h * a.hd + v] = __fdiv_rn(tot, den);
}

__global__ void k_mix_sum(attn_args a, const float * P, const float * DC, float * __restrict__ Y) {
    pdl_wait();
    mix_sum(a, P, DC, Y);
}

// Decode step of several sequences, the query of sequence i in row i: the code of the step above over all of them
struct seq_at {
    const void * k, * v;
    uint32_t     pos, n_ref, lim, ring;
    uint32_t     b0, nb;   // its blocks of 32 keys in the launch
};
struct seqs_args {
    attn_args a;           // what the sequences share
    uint32_t  n;
    seq_at    s[DEC_SEQS];
};

__device__ __forceinline__ attn_args args_of(const seqs_args & A, uint32_t i) {
    attn_args a = A.a;
    const seq_at & s = A.s[i];
    a.q0 = i; a.pos0 = s.pos - i; a.n_ref = s.n_ref; a.lim = s.lim; a.ring = s.ring; a.ld = s.nb * 32;
    return a;
}

template <typename T>
__global__ void k_seqs_scores(seqs_args A, const float * Q, float * __restrict__ S, float * __restrict__ BMX) {
    pdl_wait();
    uint32_t i = 0;
    while (i + 1 < A.n && blockIdx.x >= A.s[i + 1].b0) i++;
    const seq_at & s = A.s[i];
    scores_step(args_of(A, i), Q, (const T *) s.k, S + (size_t) s.b0 * A.a.n_head * 32, BMX + (size_t) s.b0 * A.a.n_head, blockIdx.x - s.b0, s.nb);
}

template <typename T>
__global__ void k_seqs_mix(seqs_args A, const float * S, const float * BMX, float * __restrict__ P, float * __restrict__ DC) {
    pdl_wait();
    const uint32_t i = blockIdx.z, H = A.a.n_head;
    const seq_at & s = A.s[i];
    mix_step(args_of(A, i), S + (size_t) s.b0 * H * 32, BMX + (size_t) s.b0 * H, s.nb, (const T *) s.v, P + (size_t) i * H * NCH * A.a.hd, DC + (size_t) i * H * NCH);
}

__global__ void k_seqs_sum(seqs_args A, const float * P, const float * DC, float * __restrict__ Y) {
    pdl_wait();
    const uint32_t i = blockIdx.y, H = A.a.n_head;
    mix_sum(args_of(A, i), P + (size_t) i * H * NCH * A.a.hd, DC + (size_t) i * H * NCH, Y);
}

// Prefill: Y[q][h] for a tile of 64 queries and the 128 values of a head; a thread 8 queries x 4 values. The weights
// are exp(score - the largest), made as the key blocks come in; the chains run one after the other, each over its key
// blocks, the chains of the weights next to those of weight * value.
__global__ void __launch_bounds__(256) k_mix_tile(attn_args a, const float * __restrict__ S, const float * __restrict__ BMX, const float * __restrict__ V,
                                                  float * __restrict__ Y) {
    __shared__ __align__(16) float es[KB][64 + 4];
    __shared__ __align__(16) float vs[KB][128];
    __shared__ float mxs[64];
    // the tiles with the most keys first
    const uint32_t h = blockIdx.x, r0 = a.q0 + (gridDim.y - 1 - blockIdx.y) * 64, tid = threadIdx.x, tq = tid / 32, tv = tid % 32;
    const uint32_t r_end = min(r0 + 64, a.q0 + a.nq);
    const uint32_t i_lo = a.pos0 + r0, i_hi = a.pos0 + r_end - 1;
    const uint32_t tiles = (a.ld + 63) / 64;
    {   // the largest score of each query, four threads a query
        const uint32_t q = tid / 4, sub = tid % 4, row = r0 + q, i = a.pos0 + row;
        float mx = -INFINITY;
        if (row < r_end) {
            const uint32_t w0 = win_first(a, i);
            for (uint32_t t = sub; t * 64 <= i; t += 4)
                if (t * 64 < a.n_ref || t * 64 + 63 >= w0) mx = fmaxf(mx, BMX[((size_t) (row - a.q0) * a.n_head + h) * tiles + t]);
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        if (sub == 0) mxs[q] = mx;
    }
    float tot[8][4], acc[8][4], dtot[8], dacc[8];
#pragma unroll
    for (int x = 0; x < 8; x++) {
        dtot[x] = 0.0f;
#pragma unroll
        for (int y = 0; y < 4; y++) tot[x][y] = 0.0f;
    }
    const uint32_t w_lo = win_first(a, i_lo);
    for (uint32_t ch = 0; ch < NCH; ch++) {
#pragma unroll
        for (int x = 0; x < 8; x++) {
            dacc[x] = 0.0f;
#pragma unroll
            for (int y = 0; y < 4; y++) acc[x][y] = 0.0f;
        }
        for (uint32_t b = ch; b * KB <= i_hi; b += NCH) {
            const uint32_t lo = b * KB;
            // a block holds a key of the tile if it has a prompt key or reaches the window of the first query
            if (lo >= a.n_ref && lo + KB - 1 < w_lo) continue;
            // every query of the tile has every key of the block
            const bool full = lo + KB - 1 <= i_lo && (lo + KB - 1 < a.n_ref || lo >= win_first(a, i_hi));
            __syncthreads();
            for (uint32_t idx = tid; idx < KB * 64; idx += 256) {
                const uint32_t q = idx / KB, jj = idx % KB, j = lo + jj, row = r0 + q;
                es[jj][q] = row < r_end && key_of(a, a.pos0 + row, j) ? expf(__fsub_rn(S[((size_t) (row - a.q0) * a.n_head + h) * a.ld + j], mxs[q])) : 0.0f;
            }
            for (uint32_t idx = tid; idx < KB * 32; idx += 256) {
                const uint32_t jj = idx / 32, vq = idx % 32, j = lo + jj;
                const float4 v = j <= i_hi ? *(const float4 *) (V + (size_t) key_row(a, j) * a.c + h * a.hd + 4 * vq) : make_float4(0, 0, 0, 0);
                *(float4 *) &vs[jj][4 * vq] = v;
            }
            __syncthreads();
            if (full) {
#pragma unroll 4
                for (uint32_t jj = 0; jj < KB; jj++) {
                    const float4 e0 = *(const float4 *) &es[jj][tq * 8], e1 = *(const float4 *) &es[jj][tq * 8 + 4];
                    const float4 v = *(const float4 *) &vs[jj][tv * 4];
                    const float e[8] = { e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w }, vv[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
                    for (int x = 0; x < 8; x++) {
                        dacc[x] = __fadd_rn(dacc[x], e[x]);
#pragma unroll
                        for (int y = 0; y < 4; y++) acc[x][y] = fmaf(e[x], vv[y], acc[x][y]);
                    }
                }
            } else {
                for (uint32_t jj = 0; jj < KB; jj++) {
                    const uint32_t j = lo + jj;
                    const float4 e0 = *(const float4 *) &es[jj][tq * 8], e1 = *(const float4 *) &es[jj][tq * 8 + 4];
                    const float4 v = *(const float4 *) &vs[jj][tv * 4];
                    const float e[8] = { e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w }, vv[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
                    for (int x = 0; x < 8; x++) {
                        const bool ok = key_of(a, i_lo + tq * 8 + x, j);
                        dacc[x] = ok ? __fadd_rn(dacc[x], e[x]) : dacc[x];
#pragma unroll
                        for (int y = 0; y < 4; y++) acc[x][y] = ok ? fmaf(e[x], vv[y], acc[x][y]) : acc[x][y];
                    }
                }
            }
        }
#pragma unroll
        for (int x = 0; x < 8; x++) {
            dtot[x] = __fadd_rn(dtot[x], dacc[x]);
#pragma unroll
            for (int y = 0; y < 4; y++) tot[x][y] = __fadd_rn(tot[x][y], acc[x][y]);
        }
    }
    for (int x = 0; x < 8; x++) {
        const uint32_t row = r0 + tq * 8 + x;
        if (row >= r_end) break;
        const float den = dtot[x];
        const float4 out = make_float4(__fdiv_rn(tot[x][0], den), __fdiv_rn(tot[x][1], den), __fdiv_rn(tot[x][2], den), __fdiv_rn(tot[x][3], den));
        *(float4 *) (Y + (size_t) row * a.c + h * a.hd + tv * 4) = out;
    }
}

// ---- rope, swiglu

__global__ void k_rope(const float2 * tab, float * A, float * B, uint32_t n_embd, uint32_t hd, uint32_t pos0) {
    const uint32_t pairs = hd / 2, t = blockIdx.x;
    float * base = (blockIdx.y == 0 ? A : B) + (size_t) t * n_embd;
    for (uint32_t p = threadIdx.x; p < n_embd / 2; p += blockDim.x) {
        const uint32_t j = p % pairs, h = p / pairs;
        float * x = base + h * hd + j;
        const float2 cs = tab[(size_t) (pos0 + t) * pairs + j];
        const float x1 = x[0], x2 = x[pairs];
        x[0] = __fsub_rn(__fmul_rn(x1, cs.x), __fmul_rn(x2, cs.y));
        x[pairs] = __fadd_rn(__fmul_rn(x2, cs.x), __fmul_rn(x1, cs.y));
    }
}

// rows i of Q and K rotated for the position of sequence i as k_rope does, K and V then stored in its cache; a block a row
template <typename T>
__global__ void k_seqs_rope(seqs_args A, const float2 * tab, float * Q, float * K, const float * V) {
    pdl_wait();
    const uint32_t i = blockIdx.x, c = A.a.c, hd = A.a.hd, pairs = hd / 2;
    const seq_at & s = A.s[i];
    const size_t row = (size_t) (s.pos < s.n_ref ? s.pos : s.n_ref + (s.pos - s.n_ref) % s.ring) * c;
    T * KC = (T *) s.k + row, * VC = (T *) s.v + row;
    Q += (size_t) i * c; K += (size_t) i * c; V += (size_t) i * c;
    for (uint32_t p = threadIdx.x; p < c / 2; p += blockDim.x) {
        const uint32_t j = p % pairs, at = p / pairs * hd + j;
        const float2 cs = tab[(size_t) s.pos * pairs + j];
        float * X[2] = { Q, K };
#pragma unroll
        for (int t = 0; t < 2; t++) {
            float * x = X[t] + at;
            const float x1 = x[0], x2 = x[pairs];
            x[0] = __fsub_rn(__fmul_rn(x1, cs.x), __fmul_rn(x2, cs.y));
            x[pairs] = __fadd_rn(__fmul_rn(x2, cs.x), __fmul_rn(x1, cs.y));
        }
        st1(KC + at, K[at]); st1(KC + at + pairs, K[at + pairs]);
        st1(VC + at, V[at]); st1(VC + at + pairs, V[at + pairs]);
    }
}

__global__ void k_swiglu(const float4 * G, const float4 * U, float4 * Y, size_t total4, const uint32_t * info, uint32_t c4) {
    pdl_wait();
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total4 || (info && i / c4 >= info[1])) return;
    const float4 g = G[i], u = U[i];
    Y[i] = make_float4(swiglu(g.x, u.x), swiglu(g.y, u.y), swiglu(g.z, u.z), swiglu(g.w, u.w));
}

// ---- feed-forward of one token

constexpr int FI_R = 8, FI_NS = 8;   // rows and stages of a warp of k_ffn_in_step: small units, so the last wave is short

// A block 2 warps x FI_R rows of a slot: warp 0 the up rows, warp 1 the gate rows, then silu(gate) * up
__global__ void __launch_bounds__(64) k_ffn_in_step(const float * x, const uint16_t * wu_e, const uint16_t * wg_e, const uint16_t * wu, const uint16_t * wg,
                                                    const uint32_t * sel, float * A, uint32_t n_in, uint32_t rows, uint32_t n_routed) {
    extern __shared__ __align__(16) float sm[];
    __shared__ float ug[2][FI_R];
    uint32_t * xp = (uint32_t *) sm;
    // the dense slots go first: their weights may be in L2 already
    const uint32_t warp = threadIdx.x / 32, lane = threadIdx.x % 32, slot = (blockIdx.y + n_routed) % gridDim.y, r0 = blockIdx.x * FI_R;
    uint32_t * st = xp + pieces_bytes(n_in) / 4 + warp * (FI_NS * FI_R * MV_LD);
    const bool routed = slot < n_routed;
    if (routed) pdl_wait();   // sel comes from the router; the weights of the other slots load first
    const size_t at = ((size_t) (routed ? sel[slot] : slot - n_routed) * rows + r0) * n_in;
    const uint16_t * w = warp == 0 ? (routed ? wu_e : wu) + at : (routed ? wg_e : wg) + at;
    warp_rows_start<FI_NS, FI_R>(w, n_in, n_in, st);
    if (!routed) pdl_wait();
    make_pieces(x, xp, n_in);
    __syncthreads();
    float out[FI_R / 8][2];
    warp_rows<FI_NS, FI_R>(w, n_in, xp, n_in, st, out);
    if (lane < 4)
#pragma unroll
        for (int j = 0; j < FI_R / 8; j++) { ug[warp][8 * j + 2 * lane] = out[j][0]; ug[warp][8 * j + 2 * lane + 1] = out[j][1]; }
    __syncthreads();
    if (warp == 0 && lane < FI_R) A[(size_t) slot * rows + r0 + lane] = swiglu(ug[1][lane], ug[0][lane]);
}

// D[k][o] = A[k] . WD_E[SEL[k]][o] for the selections k < n_used, A[n_used] . WD[o] for k = n_used (n_ffs inputs);
// a warp MD_R outputs of one k
constexpr int MD_R = 8;
__global__ void __launch_bounds__(32) k_moe_dots_step(const float * A, const uint16_t * wd_e, const uint16_t * wd, const uint32_t * sel, float * D,
                                                      uint32_t n_ff, uint32_t n_ffs, uint32_t n_out, uint32_t n_used) {
    extern __shared__ __align__(16) float sm[];
    const uint32_t k = blockIdx.y, o0 = blockIdx.x * MD_R, lane = threadIdx.x, n = k < n_used ? n_ff : n_ffs;
    if (k < n_used) pdl_wait();   // as in k_ffn_in_step
    uint32_t * xp = (uint32_t *) sm, * st = xp + pieces_bytes(n_ffs) / 4;
    const uint16_t * w = k < n_used ? wd_e + ((size_t) sel[k] * n_out + o0) * n_ff : wd + (size_t) o0 * n_ffs;
    warp_rows_start<MV_NS, MD_R>(w, n, n, st);
    if (k == n_used) pdl_wait();
    make_pieces(A + (size_t) k * n_ff, xp, n);
    __syncwarp();
    float out[MD_R / 8][2];
    warp_rows<MV_NS, MD_R>(w, n, xp, n, st, out);
    if (lane < 4)
#pragma unroll
        for (int j = 0; j < MD_R / 8; j++) {
            D[(size_t) k * n_out + o0 + 8 * j + 2 * lane] = out[j][0];
            D[(size_t) k * n_out + o0 + 8 * j + 2 * lane + 1] = out[j][1];
        }
}

// k_q_step over bf16 weights, for a layer that mixes them with quantized ones
struct dots_args {
    const float *    x;
    uint32_t         x_stride, n_in, n_out;
    const uint16_t * w;
    const uint32_t * sel;
    float *          y;
};
__global__ void __launch_bounds__(32) k_dots_step(dots_args a) {
    extern __shared__ __align__(16) uint32_t xp[];
    pdl_wait();
    const uint32_t k = blockIdx.y, o0 = blockIdx.x * MD_R, lane = threadIdx.x;
    uint32_t * st = xp + pieces_bytes(a.n_in) / 4;
    const uint16_t * w = a.w + ((size_t) (a.sel ? a.sel[k] : k) * a.n_out + o0) * a.n_in;
    warp_rows_start<MV_NS, MD_R>(w, a.n_in, a.n_in, st);
    make_pieces(a.x + (size_t) k * a.x_stride, xp, a.n_in);
    __syncwarp();
    float out[MD_R / 8][2];
    warp_rows<MV_NS, MD_R>(w, a.n_in, xp, a.n_in, st, out);
    if (lane < 4) *(float2 *) (a.y + (size_t) k * a.n_out + o0 + 2 * lane) = make_float2(out[0][0], out[0][1]);
}

// y[o] = (r[o] +) (sum over the selections in rank order of wsel * D[k][o]) + D[n_used][o], as k_mix sums a prefill
__global__ void k_moe_sum_step(const float * D, const float * wsel, const float * r, float * y, uint32_t n_out, uint32_t n_used) {
    pdl_wait();
    const uint32_t o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= n_out) return;
    float m = 0.0f;
    for (uint32_t s = 0; s < n_used; s++) m = fmaf(wsel[s], D[(size_t) s * n_out + o], m);
    m = __fadd_rn(m, D[(size_t) n_used * n_out + o]);
    y[o] = r ? __fadd_rn(r[o], m) : m;
}
// ---- expert routing

// a warp, the token t: the n_used best of L in descending order, ties to the lower index, and their softmax weights;
// two of the 64 experts a lane
__device__ void topk_warp(const float * L, uint32_t * SEL, float * WSEL, uint32_t n_used, uint32_t t) {
    const uint32_t lane = threadIdx.x & 31, e0 = 2 * lane, e1 = e0 + 1;
    float l0 = __ldcg(L + (size_t) t * 64 + e0), l1 = __ldcg(L + (size_t) t * 64 + e1);
    const float m = warp_max(fmaxf(l0, l1));
    const float sum = warp_sum(__fadd_rn(expf(__fsub_rn(l0, m)), expf(__fsub_rn(l1, m))));
    for (uint32_t k = 0; k < n_used; k++) {
        const float bv = warp_max(fmaxf(l0, l1));
        uint32_t best = l0 == bv ? e0 : (l1 == bv ? e1 : NONE);
        for (int s = 16; s; s >>= 1) best = min(best, __shfl_xor_sync(0xffffffffu, best, s));
        if (best == NONE) {   // NaN logits: the lowest expert not picked yet, so the selection stays an index
            best = l0 != -INFINITY ? e0 : (l1 != -INFINITY ? e1 : NONE);
            for (int s = 16; s; s >>= 1) best = min(best, __shfl_xor_sync(0xffffffffu, best, s));
        }
        if (lane == 0) {
            SEL[(size_t) t * n_used + k] = best;
            WSEL[(size_t) t * n_used + k] = __fdiv_rn(expf(__fsub_rn(bv, m)), sum);
        }
        if (best == e0) l0 = -INFINITY;
        if (best == e1) l1 = -INFINITY;
    }
}

// L[t][e] = xn[t] . W[e] for the token t = blockIdx.y and the experts of block blockIdx.x, a warp an expert at a time;
// lane l takes the c / 32 values from l c / 32 on, the lanes are added by a butterfly. With gamma it norms x first
// (and writes xn), else reads xn = x. The last block of a token to finish picks its experts (topk_warp); done counts
// the blocks of a token and is left at 0.
__global__ void __launch_bounds__(256) k_router(const float * X, const float * __restrict__ gamma, float eps, float * __restrict__ XN,
                                                const float * __restrict__ W, float * __restrict__ L, uint32_t * SEL, float * WSEL, uint32_t * done,
                                                uint32_t c, uint32_t n_expert, uint32_t n_used) {
    extern __shared__ __align__(16) float xs[];
    __shared__ bool last;
    const uint32_t t = blockIdx.y, warp = threadIdx.x / 32, lane = threadIdx.x % 32, per = c / 32, nv = per / 4, epb = n_expert / gridDim.x;
    const uint32_t e_first = blockIdx.x * epb + warp, e_end = (blockIdx.x + 1) * epb;
    float4 wv[16];   // per / 4 <= 16: c <= 2048
    const auto load = [&](uint32_t e) {
        const float4 * w = (const float4 *) (W + (size_t) e * c + lane * per);
#pragma unroll
        for (uint32_t u = 0; u < 16; u++) if (u < nv) wv[u] = __ldg(w + u);
    };
    if (e_first < e_end) load(e_first);   // the weights do not wait for x
    pdl_wait();
    if (gamma) {
        if (warp == 0) warp_norm(X + (size_t) t * c, gamma, xs, c, eps);
        __syncthreads();
        if (blockIdx.x == 0) for (uint32_t i = threadIdx.x; i < c; i += blockDim.x) XN[(size_t) t * c + i] = xs[i];
    } else {
        for (uint32_t i = threadIdx.x; i < c; i += blockDim.x) xs[i] = X[(size_t) t * c + i];
        __syncthreads();
    }
    for (uint32_t e = e_first; e < e_end; e += blockDim.x / 32) {
        if (e != e_first) load(e);
        const float4 * x = (const float4 *) (xs + lane * per);
        float p = 0.0f;
#pragma unroll
        for (uint32_t u = 0; u < 16; u++) {
            if (u >= nv) break;
            const float4 xv = x[u];
            p = fmaf(xv.x, wv[u].x, p); p = fmaf(xv.y, wv[u].y, p); p = fmaf(xv.z, wv[u].z, p); p = fmaf(xv.w, wv[u].w, p);
        }
        p = warp_sum(p);
        if (lane == 0) L[(size_t) t * n_expert + e] = p;
    }
    if (gridDim.x > 1) {
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {
            last = atomicAdd(done + t, 1u) == gridDim.x - 1;
            if (last) done[t] = 0;
        }
        __syncthreads();
        if (!last) return;
        __threadfence();
    } else {
        __syncthreads();
    }
    if (warp == 0) topk_warp(L, SEL, WSEL, n_used, t);
}

__device__ __forceinline__ uint32_t selected(const uint32_t * SEL, uint32_t t, uint32_t n_used, uint32_t e) {
    for (uint32_t k = 0; k < n_used; k++) if (SEL[(size_t) t * n_used + k] == e) return k;
    return n_used;
}

// CNT[e] = tokens that picked expert e; a block per expert
__global__ void k_expert_count(const uint32_t * SEL, uint32_t * CNT, uint32_t n_tok, uint32_t n_used) {
    pdl_wait();
    __shared__ uint32_t part[256];
    uint32_t n = 0;
    for (uint32_t t = threadIdx.x; t < n_tok; t += blockDim.x) n += selected(SEL, t, n_used, blockIdx.x) < n_used;
    part[threadIdx.x] = n;
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t s = 0;
        for (uint32_t i = 0; i < blockDim.x; i++) s += part[i];
        CNT[blockIdx.x] = s;
    }
}

// ROW[t * n_used + k] = the row of that selection in the grouped buffers, SRC[row] = its token or NONE for padding,
// TILE[tile] = the expert of a tile, INFO = { tiles, rows } in use. A block per expert, its tokens in order.
__global__ void k_expert_rows(const uint32_t * SEL, const uint32_t * CNT, uint32_t * ROW, uint32_t * SRC, uint32_t * TILE, uint32_t * INFO,
                              uint32_t n_tok, uint32_t n_used, uint32_t n_expert) {
    pdl_wait();
    __shared__ uint32_t part[256];
    const uint32_t TR = tile_rows(n_tok);
    const uint32_t e = blockIdx.x, tid = threadIdx.x, per = (n_tok + blockDim.x - 1) / blockDim.x;
    const uint32_t t_begin = min(tid * per, n_tok), t_end = min(t_begin + per, n_tok);
    uint32_t tile0 = 0;
    for (uint32_t i = 0; i < e; i++) tile0 += (CNT[i] + TR - 1) / TR;
    const uint32_t tiles = (CNT[e] + TR - 1) / TR;
    uint32_t n = 0;
    for (uint32_t t = t_begin; t < t_end; t++) n += selected(SEL, t, n_used, e) < n_used;
    part[tid] = n;
    __syncthreads();
    uint32_t row = tile0 * TR;
    for (uint32_t i = 0; i < tid; i++) row += part[i];
    for (uint32_t t = t_begin; t < t_end; t++) {
        const uint32_t k = selected(SEL, t, n_used, e);
        if (k < n_used) {
            ROW[(size_t) t * n_used + k] = row;
            SRC[row++] = t;
        }
    }
    for (uint32_t i = CNT[e] + tid; i < tiles * TR; i += blockDim.x) SRC[tile0 * TR + i] = NONE;
    for (uint32_t i = tid; i < tiles; i += blockDim.x) TILE[tile0 + i] = e;
    if (e == n_expert - 1 && tid == 0) {
        INFO[0] = tile0 + tiles;
        INFO[1] = (tile0 + tiles) * TR;
    }
}

__global__ void k_gather(const float4 * XN, const uint32_t * SRC, const uint32_t * INFO, float4 * XG, uint32_t c4) {
    pdl_wait();
    const uint32_t row = blockIdx.x;
    if (row >= INFO[1]) return;
    const uint32_t src = SRC[row];
    for (uint32_t i = threadIdx.x; i < c4; i += blockDim.x) XG[(size_t) row * c4 + i] = src == NONE ? make_float4(0, 0, 0, 0) : XN[(size_t) src * c4 + i];
}

// Y[t] = (R[t] +) sum over the selections in rank order of WSEL * DOWN[ROW] (+ SH[t])
__global__ void k_mix(const float * DOWN, const uint32_t * ROW, const float * WSEL, const float * SH, const float * R, float * Y, uint32_t c, uint32_t n_used) {
    pdl_wait();
    const uint32_t t = blockIdx.x;
    for (uint32_t i = threadIdx.x; i < c; i += blockDim.x) {
        float m = 0.0f;
        for (uint32_t k = 0; k < n_used; k++) {
            const size_t s = (size_t) t * n_used + k;
            m = fmaf(WSEL[s], DOWN[(size_t) ROW[s] * c + i], m);
        }
        if (SH) m = __fadd_rn(m, SH[(size_t) t * c + i]);
        Y[(size_t) t * c + i] = R ? __fadd_rn(R[(size_t) t * c + i], m) : m;
    }
}

// ---- greedy choice

__device__ __forceinline__ bool is_banned(const uint32_t * ban, uint32_t n, uint32_t id) {
    uint32_t lo = 0, hi = n;
    while (lo < hi) {
        const uint32_t mid = (lo + hi) / 2;
        if (ban[mid] < id) lo = mid + 1; else hi = mid;
    }
    return lo < n && ban[lo] == id;
}

__device__ __forceinline__ void warp_best(float & bv, uint32_t & bi) {
    const float mv = warp_max(bi == NONE ? -INFINITY : bv);
    uint32_t mi = bi != NONE && bv == mv ? bi : NONE;
    for (int s = 16; s; s >>= 1) mi = min(mi, __shfl_xor_sync(0xffffffffu, mi, s));
    bv = mv;
    bi = mi;
}

__global__ void k_argmax_part(const float * logits, const uint32_t * ban, float * PV, uint32_t * PI, uint32_t n, uint32_t n_banned) {
    pdl_wait();
    const uint32_t per = (n + N_PART - 1) / N_PART, i0 = blockIdx.x * per, i1 = min(i0 + per, n);
    float bv = -INFINITY;
    uint32_t bi = NONE;
    for (uint32_t i = i0 + threadIdx.x; i < i1; i += 32) {
        const float v = logits[i];
        if ((bi == NONE || v > bv) && !is_banned(ban, n_banned, i)) { bv = v; bi = i; }
    }
    warp_best(bv, bi);
    if (threadIdx.x == 0) { PV[blockIdx.x] = bv; PI[blockIdx.x] = bi; }
}

struct bans_at { uint32_t end[DEC_SEQS]; };

// k_argmax_part and k_argmax_final for the logits of several sequences
__global__ void k_seqs_argmax_part(const float * logits, const uint32_t * ban, bans_at b, float * PV, uint32_t * PI, uint32_t n) {
    pdl_wait();
    const uint32_t s = blockIdx.y, b0 = s ? b.end[s - 1] : 0, per = (n + N_PART - 1) / N_PART, i0 = blockIdx.x * per, i1 = min(i0 + per, n);
    logits += (size_t) s * n;
    float bv = -INFINITY;
    uint32_t bi = NONE;
    for (uint32_t i = i0 + threadIdx.x; i < i1; i += 32) {
        const float v = logits[i];
        if ((bi == NONE || v > bv) && !is_banned(ban + b0, b.end[s] - b0, i)) { bv = v; bi = i; }
    }
    warp_best(bv, bi);
    if (threadIdx.x == 0) { PV[s * N_PART + blockIdx.x] = bv; PI[s * N_PART + blockIdx.x] = bi; }
}

__global__ void k_argmax_final(const float * PV, const uint32_t * PI, uint32_t * id) {
    pdl_wait();
    PV += blockIdx.x * N_PART; PI += blockIdx.x * N_PART; id += blockIdx.x;
    float bv = -INFINITY;
    uint32_t bi = NONE;
    for (uint32_t p = threadIdx.x; p < N_PART; p += 32) {
        if (PI[p] != NONE && (bi == NONE || PV[p] > bv)) { bv = PV[p]; bi = PI[p]; }
    }
    warp_best(bv, bi);
    if (threadIdx.x == 0) id[0] = bi;
}

#include "quant.cuh"
#include "fma.cuh"

} // namespace

struct dec_ops {
    gpu *    g = nullptr;
    dec_dims dm = {};
    gbuf     scores, den, part, cnt, info, part_v, part_i, dots;
    size_t   scores_cap = 0;
    uint32_t cap = 0;
    gbuf     row, src, tile;
    gbuf     done;   // blocks of the router of a token that are through
    gbuf     dash_s, dash_kp;   // routed attention: scores and key positions of a pass
    gbuf     sums;              // quantized weights: k_group_sums of a prefill
    size_t   sums_cap = 0;
    gbuf     seq_s, seq_b, seq_p, seq_d, seq_pv, seq_pi;   // steps of several sequences: scores, their maxima, chains, greedy choice
    uint32_t seq_n = 0, seq_keys = 0;
    gbuf     mix_u, mix_k, mix_v;   // of a decode step of a layer that mixes types: the up rows, f32 keys and values
};

bool dec_ops_reads(uint32_t type) { return type == TENSOR_BF16 || quant_format_of(type).n; }

size_t dec_row_bytes(uint32_t type, uint32_t n_in) { return quant_format_of(type).n ? quant_packed_bytes(type, quant_stored_width(type, n_in)) : (size_t) n_in * 2; }

dec_ops * dec_ops_open(gpu * g, const dec_dims & dims) {
    require(dims.n_embd / dims.n_head == 128 && dims.n_expert == 64 && dims.n_used <= 7, "the decoder kernels need heads of 128, 64 experts, at most 7 picks");
    std::unique_ptr<dec_ops, void (*)(dec_ops *)> o(new dec_ops, dec_ops_close);   // closed if an allocation fails
    o->g = g;
    o->dm = dims;
    o->den = gpu_alloc(g, (size_t) NCH * dims.n_head * 4);
    o->part = gpu_alloc(g, (size_t) dims.n_head * NCH * 128 * 4);
    o->cnt = gpu_alloc(g, (size_t) dims.n_expert * 4);
    o->info = gpu_alloc(g, 4 * 4);
    o->part_v = gpu_alloc(g, N_PART * 4);
    o->part_i = gpu_alloc(g, N_PART * 4);
    o->dots = gpu_alloc(g, (size_t) (dims.n_used + 1) * dims.n_embd * 4);
    o->done = gpu_alloc(g, FEW * 4);
    CUDA_CHECK(cudaMemsetAsync(cuda_ptr(g, o->done), 0, FEW * 4, g->stream));
    o->mix_u = gpu_alloc(g, MIX_ROWS * 4);
    o->mix_k = gpu_alloc(g, (size_t) dims.n_embd * 4);
    o->mix_v = gpu_alloc(g, (size_t) dims.n_embd * 4);
    return o.release();
}

void dec_ops_close(dec_ops * o) {
    if (!o) return;
    for (gbuf b : { o->scores, o->den, o->part, o->cnt, o->info, o->part_v, o->part_i, o->dots, o->row, o->src, o->tile, o->done, o->dash_s, o->dash_kp, o->sums, o->mix_u, o->mix_k, o->mix_v, o->seq_s, o->seq_b, o->seq_p, o->seq_d, o->seq_pv, o->seq_pi }) gpu_free(o->g, b);
    delete o;
}

// bytes of scores of a prefill of n positions, and its queries per pass: as many as the budget holds, in whole tiles of 64
static size_t prefill_scores(uint32_t H, uint32_t n, uint32_t & qb) {
    const size_t tiles = (n + 63) / 64, per_q = (size_t) H * (n + tiles) * 4;
    qb = (uint32_t) std::min<size_t>(n, std::max<size_t>(64, S_BUDGET / per_q / 64 * 64));
    return qb * per_q;
}

size_t dec_grouped_rows(const dec_ops * o, uint32_t n) {
    const uint32_t TR = tile_rows(n);
    if (TR == FEW) return (size_t) std::min(n * o->dm.n_used, o->dm.n_expert) * TR;   // a tile an expert
    const size_t r = (size_t) n * o->dm.n_used + (TR - 1) * o->dm.n_expert;
    return (r + TR - 1) / TR * TR;
}

gbuf dec_group_rows(const dec_ops * o) { return o->row; }

void dec_ops_reserve(dec_ops * o, uint32_t n) {
    if (n <= o->cap) return;
    uint32_t qb;
    const size_t scores = prefill_scores(o->dm.n_head, n, qb);
    if (scores > o->scores_cap && !o->dm.dash) {
        gpu_free(o->g, o->scores);
        o->scores_cap = scores;
        o->scores = gpu_alloc(o->g, scores);
    }
    for (gbuf b : { o->row, o->src, o->tile }) gpu_free(o->g, b);
    const size_t grouped = dec_grouped_rows(o, n);
    o->row = gpu_alloc(o->g, (size_t) n * o->dm.n_used * 4);
    o->src = gpu_alloc(o->g, grouped * 4);
    o->tile = gpu_alloc(o->g, grouped / 16 * 4);
    o->cap = n;
}

void op_dec_embed(dec_ops * o, gbuf slots, gweight tok, gbuf global, gbuf tiles, gweight newline, gweight separator, gbuf y, uint32_t n) {
    gpu * g = o->g;
    const uint32_t c4 = o->dm.n_embd / 4;
    pdl_launch(g, k_embed, dim3(n), dim3(std::min(c4, 256u)), 0, cuda_ptr<uint2>(g, slots), tok.type == TENSOR_BF16 ? cuda_ptr<uint16_t>(g, tok.b) : nullptr, global.id ? cuda_ptr<float4>(g, global) : nullptr,
                                                       tiles.id ? cuda_ptr<float4>(g, tiles) : nullptr, cuda_ptr<float4>(g, newline.b), cuda_ptr<float4>(g, separator.b),
                                                       cuda_ptr<float4>(g, y), c4);
    CUDA_LAUNCHED();
    if (tok.type != TENSOR_BF16) with_quant(tok.type, [&](auto q) { launch_q_embed<decltype(q)>(g, cuda_ptr<uint2>(g, slots), cuda_ptr<uint8_t>(g, tok.b), cuda_ptr(g, y), n, c4 * 4); });
}

static void gemv(gpu * g, gbuf x, const gemv_args & a, uint32_t mats, const float * r, uint32_t n_in, uint32_t n_out, const float * gamma = nullptr, float eps = 0) {
    require(n_in % MV_KC == 0 && n_out % 16 == 0, "a matrix shape the step kernels do not take");
    static bool attr = false;
    if (!attr) {
        CUDA_CHECK(cudaFuncSetAttribute(k_gemv<16>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024));
        CUDA_CHECK(cudaFuncSetAttribute(k_gemv_long<1280>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024));
        attr = true;
    }
    if (n_in == 1280 && n_out >= 32768) {   // the head; the width of every model of the family. Small matrices are slower with it
        const size_t smem = (gamma ? n_in * 4 : 0) + pieces_bytes(n_in) + GL_W * GL_STAGES;
        pdl_launch(g, k_gemv_long<1280>, dim3(n_out / (GL_W * GL_R), mats), dim3(32 * GL_W), smem, cuda_ptr(g, x), a, r, n_out, gamma, eps);
        CUDA_LAUNCHED();
        return;
    }
    const size_t smem = (gamma ? n_in * 4 : 0) + pieces_bytes(n_in) + MV_STAGE;
    pdl_launch(g, k_gemv<16>, dim3(n_out / 16, mats), dim3(32), smem, cuda_ptr(g, x), a, r, n_in, n_out, gamma, eps);
    CUDA_LAUNCHED();
}

static void gemm(gpu * g, const float * x, const mm_mats & a, uint32_t mats, const float * r, uint32_t n, uint32_t n_in, uint32_t n_out, bool routed,
                 const uint32_t * tile, const uint32_t * info, uint32_t tr = 0) {
    require(n_in % 32 == 0 && n_out % 64 == 0, "a matrix shape the kernels do not take");
    if (routed && tr == 32) launch_mm<32, 64, 1, 4, 3, 64>(g, n / 32, x, a, mats, r, n, n_in, n_out, tile, info);
    else if (routed || n <= FEW) launch_mm<16, 64, 1, 4, 3, 64>(g, (n + 15) / 16, x, a, mats, r, n, n_in, n_out, tile, info);
    else if (n >= 1024 && n_out % 128 == 0) launch_mm<128, 128, 2, 4, 3>(g, (n + 127) / 128, x, a, mats, r, n, n_in, n_out, nullptr, nullptr);
    else launch_mm<64, 64, 2, 2, 4>(g, (n + 63) / 64, x, a, mats, r, n, n_in, n_out, nullptr, nullptr);
    CUDA_LAUNCHED();
}

// the sums of the groups of 32 inputs the offsets of w are for, or null
static const float * group_sums(dec_ops * o, gbuf x, uint32_t type, uint32_t n, uint32_t n_in, const uint32_t * info) {
    if (type != TENSOR_Q4_K && type != TENSOR_Q5_K && type != TENSOR_Q5_1) return nullptr;
    gpu * g = o->g;
    const size_t total = (size_t) n * (n_in / 32);
    if (total > o->sums_cap) {
        gpu_free(g, o->sums);
        o->sums = gpu_alloc(g, total * 4);
        o->sums_cap = total;
    }
    pdl_launch(g, k_group_sums, dim3((unsigned) ((total + 255) / 256)), dim3(256), 0, cuda_ptr(g, x), cuda_ptr(g, o->sums), total, n_in / 32, info);
    CUDA_LAUNCHED();
    return cuda_ptr(g, o->sums);
}

// y[k][n_out] = x[k] . w[k] for the slots k of a decode step, x[k] = x + k * x_stride; w[k] is matrix sel[k] of the stack, or k
static void dots_step(gpu * g, const float * x, uint32_t x_stride, gweight w, const uint32_t * sel, float * y, uint32_t n_in, uint32_t n_out, uint32_t slots) {
    if (w.type != TENSOR_BF16 || !tensor_cores(g)) {
        q_step_args a = {};
        a.x = x; a.x_stride = x_stride; a.n_out = n_out; a.w = cuda_ptr<uint8_t>(g, w.b); a.sel = sel; a.y = y;
        if (!tensor_cores(g)) { fma_step(g, w.type, a, n_in, slots); return; }
        with_quant(w.type, [&](auto q) { launch_q_step<decltype(q)>(g, a, n_in, slots); });
        return;
    }
    require(n_in % MV_KC == 0 && n_out % MD_R == 0, "a matrix shape the step kernels do not take");
    const dots_args a = { x, x_stride, n_in, n_out, cuda_ptr<uint16_t>(g, w.b), sel, y };
    pdl_launch(g, k_dots_step, dim3(n_out / MD_R, slots), dim3(32), pieces_bytes(n_in) + (size_t) MV_NS * MD_R * MV_LD * 4, a);
    CUDA_LAUNCHED();
}

static void q_linear_step(dec_ops * o, gbuf x, const float * gamma, gweight w, gbuf y, const float * r, uint32_t n_in, uint32_t n_out) {
    gpu * g = o->g;
    q_step_args a = {};
    a.x = cuda_ptr(g, x); a.n_out = n_out; a.gamma = gamma; a.eps = o->dm.eps; a.w = cuda_ptr<uint8_t>(g, w.b); a.y = cuda_ptr(g, y); a.r = r;
    if (!tensor_cores(g)) { fma_step(g, w.type, a, n_in, 1); return; }
    with_quant(w.type, [&](auto q) { launch_q_step<decltype(q)>(g, a, n_in, 1); });
}

// y[i] = (r +) x w[i]^T for m matrices, those of one type in one launch; n > 1 rows, or with tr the grouped rows of the
// routed experts in tiles of tr
static void linears(dec_ops * o, gbuf x, const gweight * w, const gbuf * y, uint32_t m, const float * r, uint32_t n, uint32_t n_in, uint32_t n_out, uint32_t tr = 0) {
    gpu * g = o->g;
    const uint32_t * tile = tr ? cuda_ptr<uint32_t>(g, o->tile) : nullptr, * info = tr ? cuda_ptr<uint32_t>(g, o->info) : nullptr;
    const float * xp = cuda_ptr(g, x), * sums = nullptr;
    bool done[3] = {};
    for (uint32_t i = 0; i < m; i++) {
        if (done[i]) continue;
        mm_mats a = {};
        uint32_t k = 0;
        for (uint32_t j = i; j < m; j++)
            if (w[j].type == w[i].type) { a.w[k] = cuda_ptr<void>(g, w[j].b); a.y[k++] = cuda_ptr(g, y[j]); done[j] = true; }
        if (!tensor_cores(g)) { fma_mm(g, w[i].type, xp, a, k, r, n, n_in, n_out, tile, info, cuda_ptr<uint32_t>(g, o->cnt), tr); continue; }
        if (w[i].type == TENSOR_BF16) { gemm(g, xp, a, k, r, n, n_in, n_out, tr != 0, tile, info, tr); continue; }
        if (!sums) sums = group_sums(o, x, w[i].type, n, n_in, info);
        with_quant(w[i].type, [&](auto q) {
            using Q = decltype(q);
            if (tr == 32) launch_q_mm<Q, 32, 64, 1, 4, 2>(g, xp, sums, a, k, r, n, n_in, n_out, tile, info);
            else if (tr) launch_q_mm<Q, 16, 64, 1, 4, 2>(g, xp, sums, a, k, r, n, n_in, n_out, tile, info);
            else if (n <= FEW) launch_q_mm<Q, 16, 16, 1, 2, 2>(g, xp, sums, a, k, r, n, n_in, n_out, tile, info);   // enough blocks for every SM
            else launch_q_mm<Q, 64, 64, 2, 2, 2>(g, xp, sums, a, k, r, n, n_in, n_out, tile, info);
        });
    }
}

void op_dec_linear(dec_ops * o, gbuf x, gweight w, gbuf y, gbuf r, uint32_t n, uint32_t n_in, uint32_t n_out) {
    gpu * g = o->g;
    const float * rp = r.id ? cuda_ptr(g, r) : nullptr;
    if (n > 1) { linears(o, x, &w, &y, 1, rp, n, n_in, n_out); return; }
    if (w.type != TENSOR_BF16 || !tensor_cores(g)) { q_linear_step(o, x, nullptr, w, y, rp, n_in, n_out); return; }
    gemv_args a = {};
    a.w[0] = cuda_ptr<uint16_t>(g, w.b);
    a.y[0] = cuda_ptr(g, y);
    gemv(g, x, a, 1, rp, n_in, n_out);
}

void op_dec_linears(dec_ops * o, gbuf x, const gweight * w, const gbuf * y, uint32_t m, uint32_t n, uint32_t n_in, uint32_t n_out) {
    linears(o, x, w, y, m, nullptr, n, n_in, n_out);
}

// KC, VC = K, V rounded to f16; K, V the rounded values
__global__ void k_store_kv(float4 * K, float4 * V, __half2 * KC, __half2 * VC, size_t n4) {
    const size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x;
    if (i >= n4) return;
    float4 * X[2] = { K, V };
    __half2 * C[2] = { KC, VC };
#pragma unroll
    for (int t = 0; t < 2; t++) {
        const float4 x = X[t][i];
        const __half2 a = __floats2half2_rn(x.x, x.y), b = __floats2half2_rn(x.z, x.w);
        C[t][2 * i] = a;
        C[t][2 * i + 1] = b;
        const float2 fa = __half22float2(a), fb = __half22float2(b);
        X[t][i] = make_float4(fa.x, fa.y, fb.x, fb.y);
    }
}

void op_dec_store_kv(dec_ops * o, gbuf k, gbuf v, gbuf kc, gbuf vc, uint32_t n) {
    gpu * g = o->g;
    const size_t n4 = (size_t) n * o->dm.n_embd / 4;
    k_store_kv<<<(unsigned) ((n4 + 255) / 256), 256, 0, cuda_stream(g)>>>(cuda_ptr<float4>(g, k), cuda_ptr<float4>(g, v), cuda_ptr<__half2>(g, kc),
                                                                         cuda_ptr<__half2>(g, vc), n4);
    CUDA_LAUNCHED();
}

void op_dec_rmsnorm(dec_ops * o, gbuf x, gweight gamma, gbuf y, uint32_t n) {
    gpu * g = o->g;
    pdl_launch(g, k_norm, dim3((n + 7) / 8), dim3(256), 0, cuda_ptr(g, x), cuda_ptr(g, gamma.b), cuda_ptr(g, y), n, o->dm.n_embd, o->dm.eps);
    CUDA_LAUNCHED();
}

// op_dec_attn_in_step with quantized weights: the matrices of one type in one launch
static void q_attn_in_step(dec_ops * o, gbuf x, gweight gamma, gbuf xn, const gweight (&w)[3], gbuf tab, gbuf q, gbuf k, gbuf v, uint32_t pos) {
    gpu * g = o->g;
    const uint32_t c = o->dm.n_embd, hd = c / o->dm.n_head;
    if (!tensor_cores(g) || w[0].type == TENSOR_BF16 || w[1].type == TENSOR_BF16 || w[2].type == TENSOR_BF16) {
        const bool f16 = o->dm.kv_f16;
        const gbuf ky = f16 ? o->mix_k : k, vy = f16 ? o->mix_v : v;
        op_dec_rmsnorm(o, x, gamma, xn, 1);
        op_dec_linear(o, xn, w[0], q, {}, 1, c, c);
        op_dec_linear(o, xn, w[1], ky, {}, 1, c, c);
        op_dec_linear(o, xn, w[2], vy, {}, 1, c, c);
        op_dec_rope(o, tab, q, ky, 1, pos);
        if (f16) op_dec_store_kv(o, ky, vy, k, v, 1);
        return;
    }
    bool done[3] = {};
    for (uint32_t i = 0; i < 3; i++) {
        if (done[i]) continue;
        q_attn_args a = {};
        uint32_t n = 0;
        for (uint32_t j = i; j < 3; j++)
            if (w[j].type == w[i].type) { a.w[n] = cuda_ptr<uint8_t>(g, w[j].b); a.mat[n++] = j; done[j] = true; }
        with_quant(w[i].type, [&](auto t) {
            using Q = decltype(t);
            if (o->dm.kv_f16) launch_q_attn_in<Q>(g, cuda_ptr(g, x), cuda_ptr(g, gamma.b), o->dm.eps, a, n, cuda_ptr<float2>(g, tab), cuda_ptr(g, q), cuda_ptr<__half>(g, k), cuda_ptr<__half>(g, v), c, hd, pos);
            else launch_q_attn_in<Q>(g, cuda_ptr(g, x), cuda_ptr(g, gamma.b), o->dm.eps, a, n, cuda_ptr<float2>(g, tab), cuda_ptr(g, q), cuda_ptr(g, k), cuda_ptr(g, v), c, hd, pos);
        });
    }
}

void op_dec_attn_in_step(dec_ops * o, gbuf x, gweight gamma, gbuf xn, gweight wq, gweight wk, gweight wv, gbuf tab, gbuf q, gbuf k, gbuf v, uint32_t pos) {
    if (!tensor_cores(o->g) || wq.type != TENSOR_BF16 || wk.type != TENSOR_BF16 || wv.type != TENSOR_BF16) { q_attn_in_step(o, x, gamma, xn, { wq, wk, wv }, tab, q, k, v, pos); return; }
    gpu * g = o->g;
    const uint32_t c = o->dm.n_embd, hd = c / o->dm.n_head;
    const dim3 grid(3 * (c / MV_R)), block(32);
    const size_t smem = c * 4 + pieces_bytes(c) + MV_STAGE;
    if (o->dm.kv_f16)
        pdl_launch(g, k_attn_in_step<__half>, grid, block, smem, cuda_ptr(g, x), cuda_ptr(g, gamma.b), o->dm.eps, cuda_ptr<uint16_t>(g, wq.b), cuda_ptr<uint16_t>(g, wk.b),
                                                              cuda_ptr<uint16_t>(g, wv.b), cuda_ptr<float2>(g, tab), cuda_ptr(g, q), cuda_ptr<__half>(g, k),
                                                              cuda_ptr<__half>(g, v), c, hd, pos);
    else
        pdl_launch(g, k_attn_in_step<float>, grid, block, smem, cuda_ptr(g, x), cuda_ptr(g, gamma.b), o->dm.eps, cuda_ptr<uint16_t>(g, wq.b), cuda_ptr<uint16_t>(g, wk.b),
                                                              cuda_ptr<uint16_t>(g, wv.b), cuda_ptr<float2>(g, tab), cuda_ptr(g, q), cuda_ptr(g, k), cuda_ptr(g, v), c, hd, pos);
    CUDA_LAUNCHED();
}

void op_dec_norm_linear_step(dec_ops * o, gbuf x, gweight gamma, gbuf, gweight w, gbuf y, uint32_t n_out) {
    gpu * g = o->g;
    if (w.type != TENSOR_BF16 || !tensor_cores(g)) { q_linear_step(o, x, cuda_ptr(g, gamma.b), w, y, nullptr, o->dm.n_embd, n_out); return; }
    gemv_args a = {};
    a.w[0] = cuda_ptr<uint16_t>(g, w.b);
    a.y[0] = cuda_ptr(g, y);
    gemv(g, x, a, 1, nullptr, o->dm.n_embd, n_out, cuda_ptr(g, gamma.b), o->dm.eps);
}

void op_dec_rope(dec_ops * o, gbuf tab, gbuf a, gbuf b, uint32_t n, uint32_t pos0) {
    gpu * g = o->g;
    k_rope<<<dim3(n, b.id ? 2 : 1), 256, 0, cuda_stream(g)>>>(cuda_ptr<float2>(g, tab), cuda_ptr(g, a), b.id ? cuda_ptr(g, b) : nullptr, o->dm.n_embd,
                                                             o->dm.n_embd / o->dm.n_head, pos0);
    CUDA_LAUNCHED();
}

void op_dec_attn(dec_ops * o, gbuf q, gbuf k, gbuf v, gbuf y, uint32_t n, uint32_t pos0, uint32_t n_ref, uint32_t lim, uint32_t ring, bool kv16) {
    gpu * g = o->g;
    const uint32_t H = o->dm.n_head, hd = o->dm.n_embd / H;
    attn_args a = {};
    a.c = o->dm.n_embd; a.n_head = H; a.hd = hd; a.pos0 = pos0; a.n_ref = n_ref; a.lim = lim; a.ring = ring;
    a.scale = (float) (1.0 / std::sqrt((double) hd));
    cudaStream_t s = cuda_stream(g);
    const float * Q = cuda_ptr(g, q), * K = cuda_ptr(g, k), * V = cuda_ptr(g, v);
    require(n == 1 || !kv16, "an f16 cache is read by decode steps only");
    float * Y = cuda_ptr(g, y);
    if (n == 1) {
        const uint32_t nk = std::min(pos0 + 1, lim);
        a.q0 = 0; a.nq = 1; a.ld = nk; a.by_pos = 0;
        const uint32_t nb = (nk + 31) / 32;
        const size_t need = ((size_t) H * nk + (size_t) H * nb) * 4;
        // for the most keys of the sequence at its first step, so the later ones can be recorded
        const uint64_t most = std::min<uint64_t>(lim, (uint64_t) n_ref + ring);
        const size_t nk_max = most < UINT32_MAX ? (size_t) most : nk;
        const size_t all = std::max(need, (size_t) H * (nk_max + (nk_max + 31) / 32) * 4);
        if (all > o->scores_cap) {
            gpu_free(g, o->scores);
            o->scores_cap = all;
            o->scores = gpu_alloc(g, o->scores_cap);
            s = cuda_stream(g);
        }
        float * S = cuda_ptr(g, o->scores), * BMX = S + (size_t) H * nk, * D = cuda_ptr(g, o->den), * P = cuda_ptr(g, o->part);
        if (kv16) {
            pdl_launch(g, k_scores_step<__half>, dim3(nb, H), dim3(32), 0, a, Q, cuda_ptr<__half>(g, k), S, BMX);
            pdl_launch(g, k_mix_step<__half>, dim3(H, NCH), dim3(32), 0, a, S, BMX, nb, cuda_ptr<__half>(g, v), P, D);
        } else {
            pdl_launch(g, k_scores_step<float>, dim3(nb, H), dim3(32), 0, a, Q, K, S, BMX);
            pdl_launch(g, k_mix_step<float>, dim3(H, NCH), dim3(32), 0, a, S, BMX, nb, V, P, D);
        }
        pdl_launch(g, k_mix_sum, dim3(H), dim3(hd), 0, a, P, D, Y);
        CUDA_LAUNCHED();
        return;
    }
    require(pos0 == 0 && n - std::min(n, n_ref) <= ring, "a prefill starts at position 0 and fits the cache");
    a.ld = n; a.by_pos = 1;
    uint32_t qb;
    const size_t need_b = prefill_scores(H, n, qb);
    if (need_b > o->scores_cap) {
        gpu_free(g, o->scores);
        o->scores_cap = need_b;
        o->scores = gpu_alloc(g, need_b);
        s = cuda_stream(g);
    }
    float * S = cuda_ptr(g, o->scores), * BMX = S + (size_t) qb * H * n;
    for (uint32_t q0 = 0; q0 < n; q0 += qb) {
        a.q0 = q0; a.nq = std::min(qb, n - q0);
        const uint32_t key_tiles = (std::min(q0 + a.nq, n) + 63) / 64;
        k_scores_tile<<<dim3(key_tiles, H, (a.nq + 63) / 64), 256, 0, s>>>(a, Q, K, S, BMX);
        k_mix_tile<<<dim3(H, (a.nq + 63) / 64), 256, 0, s>>>(a, S, BMX, V, Y);
        CUDA_LAUNCHED();
    }
}

namespace { void dash_reserve(dec_ops * o); }

void op_dec_seqs_reserve(dec_ops * o, uint32_t n, uint32_t n_keys) {
    if (o->dm.dash) { dash_reserve(o); n_keys = 1; }   // the rest for the argmax
    if (n <= o->seq_n && n_keys <= o->seq_keys) return;
    gpu * g = o->g;
    n = std::max(n, o->seq_n); n_keys = std::max(n_keys, o->seq_keys);
    for (gbuf b : { o->seq_s, o->seq_b, o->seq_p, o->seq_d, o->seq_pv, o->seq_pi }) gpu_free(g, b);
    const size_t H = o->dm.n_head, blocks = (size_t) n * ((n_keys + 31) / 32);
    o->seq_s = gpu_alloc(g, blocks * H * 32 * 4);
    o->seq_b = gpu_alloc(g, blocks * H * 4);
    o->seq_p = gpu_alloc(g, (size_t) n * NCH * o->dm.n_embd * 4);
    o->seq_d = gpu_alloc(g, (size_t) n * NCH * H * 4);
    o->seq_pv = gpu_alloc(g, (size_t) n * N_PART * 4);
    o->seq_pi = gpu_alloc(g, (size_t) n * N_PART * 4);
    o->seq_n = n; o->seq_keys = n_keys;
}

void op_dec_seqs_attn(dec_ops * o, gbuf tab, gbuf q, gbuf k, gbuf v, const dec_cache_at * at, gbuf y, uint32_t n, bool kv16) {
    gpu * g = o->g;
    const uint32_t H = o->dm.n_head, hd = o->dm.n_embd / H;
    require(n <= o->seq_n, "more sequences than reserved");
    seqs_args A = {};
    A.a.c = o->dm.n_embd; A.a.n_head = H; A.a.hd = hd; A.a.nq = 1;
    A.a.scale = (float) (1.0 / std::sqrt((double) hd));
    A.n = n;
    uint32_t blocks = 0;
    for (uint32_t i = 0; i < n; i++) {
        const uint32_t nk = std::min(at[i].pos + 1, at[i].lim), nb = (nk + 31) / 32;
        require(nk <= o->seq_keys, "more keys than reserved");
        A.s[i] = { cuda_ptr<void>(g, at[i].k), cuda_ptr<void>(g, at[i].v), at[i].pos, at[i].n_ref, at[i].lim, at[i].ring, blocks, nb };
        blocks += nb;
    }
    float * S = cuda_ptr(g, o->seq_s), * B = cuda_ptr(g, o->seq_b), * P = cuda_ptr(g, o->seq_p), * D = cuda_ptr(g, o->seq_d);
    const auto run = [&](auto t) {
        using T = decltype(t);
        pdl_launch(g, k_seqs_rope<T>, dim3(n), dim3(128), 0, A, cuda_ptr<float2>(g, tab), cuda_ptr(g, q), cuda_ptr(g, k), cuda_ptr(g, v));
        pdl_launch(g, k_seqs_scores<T>, dim3(blocks, H), dim3(32), 0, A, cuda_ptr(g, q), S, B);
        pdl_launch(g, k_seqs_mix<T>, dim3(H, NCH, n), dim3(32), 0, A, S, B, P, D);
    };
    if (kv16) run(__half{}); else run(0.0f);
    pdl_launch(g, k_seqs_sum, dim3(H, n), dim3(hd), 0, A, P, D, cuda_ptr(g, y));
    CUDA_LAUNCHED();
}

void op_dec_seqs_argmax(dec_ops * o, gbuf logits, gbuf ban, const uint32_t * ban_end, gbuf id, uint32_t n, uint32_t n_vocab) {
    gpu * g = o->g;
    require(n <= o->seq_n, "more sequences than reserved");
    bans_at b = {};
    std::copy(ban_end, ban_end + n, b.end);
    pdl_launch(g, k_seqs_argmax_part, dim3(N_PART, n), dim3(32), 0, cuda_ptr(g, logits), cuda_ptr<uint32_t>(g, ban), b, cuda_ptr(g, o->seq_pv), cuda_ptr<uint32_t>(g, o->seq_pi), n_vocab);
    pdl_launch(g, k_argmax_final, dim3(n), dim3(32), 0, cuda_ptr(g, o->seq_pv), cuda_ptr<uint32_t>(g, o->seq_pi), cuda_ptr<uint32_t>(g, id));
    CUDA_LAUNCHED();
}

void op_dec_swiglu(dec_ops * o, gbuf gt, gbuf u, gbuf y, size_t rows, uint32_t c) {
    gpu * g = o->g;
    const size_t total4 = rows * c / 4;
    pdl_launch(g, k_swiglu, dim3((unsigned) ((total4 + 255) / 256)), dim3(256), 0, cuda_ptr<float4>(g, gt), cuda_ptr<float4>(g, u), cuda_ptr<float4>(g, y), total4, nullptr, c / 4);
    CUDA_LAUNCHED();
}

// op_dec_ffn_in_step for slots whose matrices come from one pair: sel[k] of the stacks, or runs of rows without sel
static void q_ffn_in_step(dec_ops * o, gbuf x, gweight wu, gweight wg, const uint32_t * sel, float * a, uint32_t n_in, uint32_t rows, uint32_t slots) {
    gpu * g = o->g;
    if (!slots) return;
    if (wu.type == wg.type && wu.type != TENSOR_BF16 && tensor_cores(g)) {
        with_quant(wu.type, [&](auto q) { launch_q_ffn_in<decltype(q)>(g, cuda_ptr(g, x), cuda_ptr<uint8_t>(g, wu.b), cuda_ptr<uint8_t>(g, wg.b), sel, a, n_in, rows, slots); });
        return;
    }
    require((size_t) slots * rows <= MIX_ROWS, "a feed-forward shape the step kernels do not take");
    float * u = cuda_ptr(g, o->mix_u);
    dots_step(g, cuda_ptr(g, x), 0, wu, sel, u, n_in, rows, slots);
    dots_step(g, cuda_ptr(g, x), 0, wg, sel, a, n_in, rows, slots);
    const size_t total4 = (size_t) slots * rows / 4;
    pdl_launch(g, k_swiglu, dim3((unsigned) ((total4 + 255) / 256)), dim3(256), 0, (const float4 *) a, (const float4 *) u, (float4 *) a, total4, nullptr, rows / 4);
    CUDA_LAUNCHED();
}

void op_dec_ffn_in_step(dec_ops * o, gbuf x, gweight wu_e, gweight wg_e, gweight wu, gweight wg, gbuf sel, gbuf a,
                        uint32_t n_in, uint32_t rows, uint32_t n_routed, uint32_t n_slots) {
    gpu * g = o->g;
    if (!tensor_cores(g) || wu.type != TENSOR_BF16 || wg.type != TENSOR_BF16 || (n_routed && (wu_e.type != TENSOR_BF16 || wg_e.type != TENSOR_BF16))) {
        q_ffn_in_step(o, x, wu_e, wg_e, cuda_ptr<uint32_t>(g, sel), cuda_ptr(g, a), n_in, rows, n_routed);
        q_ffn_in_step(o, x, wu, wg, nullptr, cuda_ptr(g, a) + (size_t) n_routed * rows, n_in, rows, n_slots - n_routed);
        return;
    }
    require(n_in % MV_KC == 0 && rows % FI_R == 0, "a feed-forward shape the step kernels do not take");
    pdl_launch(g, k_ffn_in_step, dim3(rows / FI_R, n_slots), dim3(64), pieces_bytes(n_in) + 2 * (size_t) FI_NS * FI_R * MV_LD * 4, 
        cuda_ptr(g, x), cuda_ptr<uint16_t>(g, wu_e.b), cuda_ptr<uint16_t>(g, wg_e.b), cuda_ptr<uint16_t>(g, wu.b), cuda_ptr<uint16_t>(g, wg.b),
        cuda_ptr<uint32_t>(g, sel), cuda_ptr(g, a), n_in, rows, n_routed);
    CUDA_LAUNCHED();
}

void op_dec_moe_out_step(dec_ops * o, gbuf a, gweight wd_e, gweight wd, gbuf sel, gbuf wsel, gbuf r, gbuf y, uint32_t n_ff, uint32_t n_ffs) {
    gpu * g = o->g;
    const uint32_t c = o->dm.n_embd, nu = o->dm.n_used;
    require(n_ff % MV_KC == 0 && n_ffs % MV_KC == 0 && n_ffs >= n_ff && c % MD_R == 0, "a MoE shape the step kernels do not take");
    float * D = cuda_ptr(g, o->dots);
    if (wd_e.type == TENSOR_BF16 && wd.type == TENSOR_BF16 && tensor_cores(g)) {
        pdl_launch(g, k_moe_dots_step, dim3(c / MD_R, nu + 1), dim3(32), pieces_bytes(n_ffs) + (size_t) MV_NS * MD_R * MV_LD * 4, cuda_ptr(g, a), cuda_ptr<uint16_t>(g, wd_e.b), cuda_ptr<uint16_t>(g, wd.b),
            cuda_ptr<uint32_t>(g, sel), D, n_ff, n_ffs, c, nu);
        CUDA_LAUNCHED();
    } else {
        dots_step(g, cuda_ptr(g, a), n_ff, wd_e, cuda_ptr<uint32_t>(g, sel), D, n_ff, c, nu);
        dots_step(g, cuda_ptr(g, a) + (size_t) nu * n_ff, 0, wd, nullptr, D + (size_t) nu * c, n_ffs, c, 1);
    }
    pdl_launch(g, k_moe_sum_step, dim3((c + 127) / 128), dim3(128), 0, D, cuda_ptr(g, wsel), r.id ? cuda_ptr(g, r) : nullptr, cuda_ptr(g, y), c, nu);
    CUDA_LAUNCHED();
}
static void router(dec_ops * o, gbuf x, const float * gamma, gbuf xn, gweight w, gbuf logits, gbuf sel, gbuf wsel, uint32_t n) {
    gpu * g = o->g;
    require(w.type == TENSOR_F32 && o->dm.n_embd % 128 == 0 && o->dm.n_embd <= 2048, "an f32 router");
    // one token: 2 experts a block, for many blocks; a prefill: a block a token, its 8 warps over the experts
    const uint32_t blocks = n <= FEW ? o->dm.n_expert / 2 : 1;
    pdl_launch(g, k_router, dim3(blocks, n), dim3(n <= FEW ? 64 : 256), o->dm.n_embd * 4, cuda_ptr(g, x), gamma, o->dm.eps, xn.id ? cuda_ptr(g, xn) : nullptr,
                                                                                   cuda_ptr(g, w.b), cuda_ptr(g, logits), cuda_ptr<uint32_t>(g, sel), cuda_ptr(g, wsel),
                                                                                   cuda_ptr<uint32_t>(g, o->done), o->dm.n_embd, o->dm.n_expert, o->dm.n_used);
    CUDA_LAUNCHED();
}

void op_dec_router(dec_ops * o, gbuf xn, gweight w, gbuf logits, gbuf sel, gbuf wsel, uint32_t n) { router(o, xn, nullptr, {}, w, logits, sel, wsel, n); }

void op_dec_norm_router(dec_ops * o, gbuf x, gweight gamma, gbuf xn, gweight w, gbuf logits, gbuf sel, gbuf wsel, uint32_t n) {
    router(o, x, cuda_ptr(o->g, gamma.b), xn, w, logits, sel, wsel, n);
}

void op_dec_group(dec_ops * o, gbuf xn, gbuf sel, gbuf xg, uint32_t n) {
    gpu * g = o->g;
    const uint32_t c = o->dm.n_embd;
    pdl_launch(g, k_expert_count, dim3(o->dm.n_expert), dim3(256), 0, cuda_ptr<uint32_t>(g, sel), cuda_ptr<uint32_t>(g, o->cnt), n, o->dm.n_used);
    pdl_launch(g, k_expert_rows, dim3(o->dm.n_expert), dim3(256), 0, cuda_ptr<uint32_t>(g, sel), cuda_ptr<uint32_t>(g, o->cnt), cuda_ptr<uint32_t>(g, o->row), cuda_ptr<uint32_t>(g, o->src),
                                                 cuda_ptr<uint32_t>(g, o->tile), cuda_ptr<uint32_t>(g, o->info), n, o->dm.n_used, o->dm.n_expert);
    pdl_launch(g, k_gather, dim3((unsigned) dec_grouped_rows(o, n)), dim3(std::min(c / 4, 256u)), 0, cuda_ptr<float4>(g, xn), cuda_ptr<uint32_t>(g, o->src), cuda_ptr<uint32_t>(g, o->info),
                                                                                cuda_ptr<float4>(g, xg), c / 4);
    CUDA_LAUNCHED();
}

void op_dec_routed_in(dec_ops * o, gbuf xg, gweight up_e, gweight gate_e, gbuf u, gbuf a, uint32_t n) {
    gpu * g = o->g;
    const uint32_t f = o->dm.n_ff_exp, rows = (uint32_t) dec_grouped_rows(o, n);
    const gweight w[2] = { up_e, gate_e };
    const gbuf y[2] = { u, a };
    linears(o, xg, w, y, 2, nullptr, rows, o->dm.n_embd, f, tile_rows(n));
    const size_t total4 = (size_t) rows * f / 4;
    pdl_launch(g, k_swiglu, dim3((unsigned) ((total4 + 255) / 256)), dim3(256), 0, cuda_ptr<float4>(g, a), cuda_ptr<float4>(g, u), cuda_ptr<float4>(g, a), total4,
               cuda_ptr<uint32_t>(g, o->info), f / 4);
    CUDA_LAUNCHED();
}

void op_dec_routed_out(dec_ops * o, gbuf a, gweight down_e, gbuf down, uint32_t n) {
    linears(o, a, &down_e, &down, 1, nullptr, (uint32_t) dec_grouped_rows(o, n), o->dm.n_ff_exp, o->dm.n_embd, tile_rows(n));
}
void op_dec_mix(dec_ops * o, gbuf down, gbuf wsel, gbuf sh, gbuf r, gbuf y, uint32_t n) {
    gpu * g = o->g;
    pdl_launch(g, k_mix, dim3(n), dim3(256), 0, cuda_ptr(g, down), cuda_ptr<uint32_t>(g, o->row), cuda_ptr(g, wsel), sh.id ? cuda_ptr(g, sh) : nullptr,
                                         r.id ? cuda_ptr(g, r) : nullptr, cuda_ptr(g, y), o->dm.n_embd, o->dm.n_used);
    CUDA_LAUNCHED();
}

void op_dec_argmax(dec_ops * o, gbuf logits, gbuf ban, uint32_t n_banned, gbuf id, uint32_t n) {
    gpu * g = o->g;
    pdl_launch(g, k_argmax_part, dim3(N_PART), dim3(32), 0, cuda_ptr(g, logits), cuda_ptr<uint32_t>(g, ban), cuda_ptr(g, o->part_v), cuda_ptr<uint32_t>(g, o->part_i), n, n_banned);
    pdl_launch(g, k_argmax_final, dim3(1), dim3(32), 0, cuda_ptr(g, o->part_v), cuda_ptr<uint32_t>(g, o->part_i), cuda_ptr<uint32_t>(g, id));
    CUDA_LAUNCHED();
}

// ---- routed attention (DASH, Unlimited-OCR-2), the sums in the order of the Metal kernels (kernels/dec.metal)

namespace {

constexpr float DASH_INV_SQRT_D = 0.08838834764831845f;   // 1 / sqrt(128), as the reference's float32
constexpr uint32_t DASH_Q_BLOCK = 512;                     // queries of one pass of the attention
constexpr uint32_t DASH_KEYS = DASH_WINDOW + DASH_KEEP * DASH_BLOCK;

__device__ __forceinline__ float dash_dot(const float4 * a, const float4 * b, uint32_t n4) {
    float p = 0;
    for (uint32_t i = 0; i < n4; ++i) {
        const float4 x = a[i], y = b[i];
        p = fmaf(x.x, y.x, p); p = fmaf(x.y, y.y, p); p = fmaf(x.z, y.z, p); p = fmaf(x.w, y.w, p);
    }
    return p;
}

// the pairwise sum of the 32 lanes: 0 + 1, 2 + 3, ..., then those pairwise
__device__ __forceinline__ float dash_pairwise(float v) {
    for (int m = 1; m < 32; m <<= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, m));
    return v;
}

__device__ __forceinline__ float4 dash_pairwise(float4 v) {
    return make_float4(dash_pairwise(v.x), dash_pairwise(v.y), dash_pairwise(v.z), dash_pairwise(v.w));
}

__device__ __forceinline__ uint32_t warp_min_u(uint32_t v) {
    for (int m = 16; m; m >>= 1) v = min(v, __shfl_xor_sync(0xffffffffu, v, m));
    return v;
}

__device__ __forceinline__ float4 fma4(float w, float4 v, float4 a) {
    return make_float4(fmaf(w, v.x, a.x), fmaf(w, v.y, a.y), fmaf(w, v.z, a.z), fmaf(w, v.w, a.w));
}

// KBAR[b]: a warp, lane l writes values 4 l .. 4 l + 3
__device__ __forceinline__ void dash_summary(uint32_t b, const float4 * K, const float4 * HEAD, float4 * KBAR) {
    const uint32_t ti = threadIdx.x;
    const float s = __fmul_rn(dash_dot(K + (size_t) (b * 32 + ti) * 32, HEAD, 32), DASH_INV_SQRT_D);
    const float e = expf(__fsub_rn(s, warp_max(s)));
    const float w = __fdiv_rn(e, dash_pairwise(e));
    float4 acc = make_float4(0, 0, 0, 0);
    for (uint32_t t = 0; t < 32; ++t) acc = fma4(__shfl_sync(0xffffffffu, w, t), K[(size_t) (b * 32 + t) * 32 + ti], acc);
    KBAR[(size_t) b * 32 + ti] = acc;
}

__global__ void k_dash_summary(uint32_t first, uint32_t n_blk, const float4 * K, const float4 * HEAD, float4 * KBAR) {
    if (blockIdx.x < n_blk) dash_summary(first + blockIdx.x, K, HEAD, KBAR);
}

struct dash_route_args { uint32_t pos0, n_pages, n_blocks; float idx_scale, floor, inv_sigma; };

// sel (dash_sel) of the query q at position pos; a warp, lane l the remote blocks l, l + 32, ...; z none or their scores
__device__ __forceinline__ void dash_route(const dash_route_args & a, uint32_t pos, const float4 * q, const float4 * KBAR, const int2 * PAGES, int qp,
                                           uint32_t * sel, float * z_out) {
    __shared__ float xs[4096];
    __shared__ unsigned char cs[4096];
    const uint32_t ti = threadIdx.x, qb = pos / 32, n_rem = qb >= 4 ? qb - 3 : 0;
    if (n_rem == 0) {
        if (ti == 0) sel[0] = 0;
        return;
    }
    // the candidates are prompt blocks: only they get a score, unless there is none
    const uint32_t nb = min(n_rem, a.n_pages);
    uint32_t n_cand = 0;
    for (uint32_t b = ti; b < nb; b += 32) {
        const int2 pg = PAGES[b];
        const bool c = qp >= 0 && pg.x >= 0 && pg.x <= qp && qp <= pg.y;
        cs[b] = c;
        n_cand += c;
    }
    for (int m = 16; m; m >>= 1) n_cand += __shfl_xor_sync(0xffffffffu, n_cand, m);
    const bool all = n_cand == 0;   // no candidate: every remote block is one
    const uint32_t n_scan = all ? n_rem : nb;
    if (all) n_cand = n_rem;
    for (uint32_t b = ti; b < (z_out ? n_rem : n_scan); b += 32) {
        const bool c = all || (b < nb && cs[b]);
        if (!c && !z_out) { xs[b] = -INFINITY; continue; }
        const float z = __fmul_rn(dash_dot(q, KBAR + (size_t) b * 32, 32), DASH_INV_SQRT_D);
        if (z_out) z_out[b] = z;
        xs[b] = c ? __fmul_rn(z, a.idx_scale) : -INFINITY;
    }
    uint32_t m = min(n_cand, DASH_TOP_M);
    float xv[16];
    uint32_t xi[16];
    for (uint32_t r = 0; r < m; ++r) {   // the best left, ties to the lower block
        float best = -INFINITY;
        uint32_t bi = NONE;
        for (uint32_t b = ti; b < n_scan; b += 32) if (xs[b] > best) { best = xs[b]; bi = b; }
        const float bv = warp_max(best);
        const uint32_t pick = warp_min_u(best == bv ? bi : NONE);
        if (pick == NONE) { m = r; break; }   // nothing finite is left
        if (pick % 32 == ti) xs[pick] = -INFINITY;
        xv[r] = bv;
        xi[r] = pick;
    }
    const uint32_t keep = min(m, DASH_KEEP);
    if (m == 0) {
        if (ti == 0) sel[0] = 0;
        return;
    }
    // entmax-1.5 over the m sorted values, in the reference's order
    float x[16], tau[16], s1 = 0, s2 = 0;
    uint32_t support = 0;
    for (uint32_t r = 0; r < m; ++r) {
        x[r] = __fdiv_rn(__fsub_rn(xv[r], xv[0]), 2.0f);
        s1 = __fadd_rn(s1, x[r]);
        s2 = __fadd_rn(s2, __fmul_rn(x[r], x[r]));
        const float rho = (float) (r + 1), mean = __fdiv_rn(s1, rho), msq = __fdiv_rn(s2, rho);
        const float ss = __fmul_rn(rho, __fsub_rn(msq, __fmul_rn(mean, mean)));
        tau[r] = __fsub_rn(mean, __fsqrt_rn(fmaxf(__fdiv_rn(__fsub_rn(1.0f, ss), rho), 0.0f)));
        support += tau[r] <= x[r];
    }
    const float ts = tau[max(support, 1u) - 1];
    float lp[12], mu = 0;
    for (uint32_t r = 0; r < keep; ++r) {
        const float pr = fmaxf(__fsub_rn(x[r], ts), 0.0f);
        lp[r] = logf(fmaxf(__fmul_rn(pr, pr), a.floor));
        mu = __fadd_rn(mu, lp[r]);
    }
    mu = __fdiv_rn(mu, (float) keep);
    if (ti != 0) return;
    for (uint32_t r = 1; r < keep; ++r) {   // ascending by block
        const uint32_t bk = xi[r];
        const float lk = lp[r];
        uint32_t j = r;
        for (; j > 0 && xi[j - 1] > bk; --j) { xi[j] = xi[j - 1]; lp[j] = lp[j - 1]; }
        xi[j] = bk;
        lp[j] = lk;
    }
    sel[0] = keep;
    for (uint32_t r = 0; r < keep; ++r) {
        sel[1 + r] = xi[r];
        sel[13 + r] = __float_as_uint(__fmul_rn(__fsub_rn(lp[r], mu), a.inv_sigma));
    }
}

__global__ void k_dash_route(dash_route_args a, const float4 * IQ, const float4 * KBAR, const int2 * PAGES, const int * QP, uint32_t * SEL, float * Z) {
    const size_t t = blockIdx.x;
    dash_route(a, a.pos0 + (uint32_t) t, IQ + t * 32, KBAR, PAGES, QP[t], SEL + t * 32, Z ? Z + t * a.n_blocks : nullptr);
}

struct dash_attn_args { uint32_t n_embd, n_head, pos0, q0; float scale; };

__device__ __forceinline__ uint32_t dash_window(uint32_t pos) { return pos >= 127 ? pos - 127 : 0; }

__device__ __forceinline__ uint32_t dash_n_keys(const uint32_t * sel, uint32_t pos) {
    const uint32_t ws = dash_window(pos);
    uint32_t n = pos - ws + 1;
    for (uint32_t k = 0; k < sel[0]; ++k) n += min(32u, ws - sel[1 + k] * 32);
    return n;
}

// key m of the list of the query at pos: its position and bias
__device__ __forceinline__ uint32_t dash_key(const uint32_t * sel, uint32_t pos, uint32_t m, float & bias) {
    const uint32_t ws = dash_window(pos);
    for (uint32_t k = 0; k < sel[0]; ++k) {
        const uint32_t first = sel[1 + k] * 32, cnt = min(32u, ws - first);
        if (m < cnt) {
            bias = __uint_as_float(sel[13 + k]);
            return first + m;
        }
        m -= cnt;
    }
    bias = 0;
    return ws + m;
}

// the four values of a key or value from i on, f32 or f16 (the cache)
template <typename T>
__device__ __forceinline__ float4 dash_ld(const T * p, size_t i) { return cvt4(ldraw(p + i)); }

// S[q][h][m] = the score of key m of query q0 + q, KP[q][m] its position; one thread per score
template <typename T>
__device__ __forceinline__ void dash_scores(const dash_attn_args & a, const float4 * Q, const T * K, const uint32_t * SEL, float * S, uint32_t * KP) {
    const uint32_t m = blockIdx.x * blockDim.x + threadIdx.x, h = blockIdx.y, t = a.q0 + blockIdx.z, pos = a.pos0 + t, hd4 = a.n_embd / a.n_head / 4;
    const uint32_t * sel = SEL + (size_t) t * 32;
    if (m >= dash_n_keys(sel, pos)) return;
    float bias;
    const uint32_t j = dash_key(sel, pos, m, bias);
    const float4 * q = Q + ((size_t) t * a.n_head + h) * hd4;
    const T * k = K + ((size_t) j * a.n_head + h) * hd4 * 4;
    float sc = 0;
    for (uint32_t i = 0; i < hd4; ++i) {
        const float4 x = q[i], y = dash_ld(k, (size_t) i * 4);
        sc = fmaf(x.x, y.x, sc); sc = fmaf(x.y, y.y, sc); sc = fmaf(x.z, y.z, sc); sc = fmaf(x.w, y.w, sc);
    }
    S[((size_t) blockIdx.z * a.n_head + h) * DASH_KEYS + m] = __fadd_rn(__fmul_rn(sc, a.scale), bias);
    if (h == 0) KP[(size_t) blockIdx.z * DASH_KEYS + m] = j;
}

// Y[q0 + q][h]: one warp per 8 values of a head, lane l chain l
template <typename T>
__device__ __forceinline__ void dash_mix(const dash_attn_args & a, const float * S, const uint32_t * KP, const T * V, const uint32_t * SEL, float4 * Y) {
    const uint32_t ti = threadIdx.x, h = blockIdx.y, t = a.q0 + blockIdx.z, pos = a.pos0 + t, n_key = dash_n_keys(SEL + (size_t) t * 32, pos);
    const uint32_t c4 = a.n_embd / 4, col = h * (c4 / a.n_head) + blockIdx.x * 2;
    const float * s = S + ((size_t) blockIdx.z * a.n_head + h) * DASH_KEYS;
    const uint32_t * kp = KP + (size_t) blockIdx.z * DASH_KEYS;
    float mx = -INFINITY;
    for (uint32_t m = ti; m < n_key; m += 32) mx = fmaxf(mx, s[m]);
    mx = warp_max(mx);
    float4 y0 = make_float4(0, 0, 0, 0), y1 = y0;
    float den = 0;
    for (uint32_t m = ti; m < n_key; m += 32) {
        const float e = expf(__fsub_rn(s[m], mx));
        const T * v = V + ((size_t) kp[m] * c4 + col) * 4;
        den = __fadd_rn(den, e);
        y0 = fma4(e, dash_ld(v, 0), y0);
        y1 = fma4(e, dash_ld(v, 4), y1);
    }
    den = dash_pairwise(den);
    y0 = dash_pairwise(y0);
    y1 = dash_pairwise(y1);
    if (ti == 0) {
        Y[(size_t) t * c4 + col] = make_float4(__fdiv_rn(y0.x, den), __fdiv_rn(y0.y, den), __fdiv_rn(y0.z, den), __fdiv_rn(y0.w, den));
        Y[(size_t) t * c4 + col + 1] = make_float4(__fdiv_rn(y1.x, den), __fdiv_rn(y1.y, den), __fdiv_rn(y1.z, den), __fdiv_rn(y1.w, den));
    }
}

template <typename T>
__global__ void k_dash_scores(dash_attn_args a, const float4 * Q, const T * K, const uint32_t * SEL, float * S, uint32_t * KP) { dash_scores(a, Q, K, SEL, S, KP); }

template <typename T>
__global__ void k_dash_mix(dash_attn_args a, const float * S, const uint32_t * KP, const T * V, const uint32_t * SEL, float4 * Y) { dash_mix(a, S, KP, V, SEL, Y); }

// ---- a step of several sequences, the query of sequence i in row i

struct dash_seq {
    const void *   k, * v;
    const float4 * ik;
    float4 *       kbar;
    const float2 * rows;
    const int2 *   pages;
    uint32_t       pos, n_pages;
};
struct dash_seqs {
    dash_attn_args  a;
    dash_route_args r;
    dash_seq        s[DEC_SEQS];

    __device__ dash_attn_args attn(uint32_t i) const { dash_attn_args x = a; x.pos0 = s[i].pos - i; return x; }
};

__device__ __forceinline__ void dash_rotate(float * x, uint32_t pairs, float2 cs) {
    const float x1 = x[0], x2 = x[pairs];
    x[0] = __fsub_rn(__fmul_rn(x1, cs.x), __fmul_rn(x2, cs.y));
    x[pairs] = __fadd_rn(__fmul_rn(x2, cs.x), __fmul_rn(x1, cs.y));
}

// q, k and the router's vectors rotated as k_rope does, then k, v and ik stored
template <typename T>
__global__ void k_dash_seqs_rope(dash_seqs A, float * Q, float * K, const float * V, float * IQ, float * IK) {
    pdl_wait();
    const uint32_t i = blockIdx.x, c = A.a.n_embd, hd = c / A.a.n_head, pairs = hd / 2;
    const dash_seq & s = A.s[i];
    T * KC = (T *) s.k + (size_t) s.pos * c, * VC = (T *) s.v + (size_t) s.pos * c;
    float * IKC = (float *) s.ik + (size_t) s.pos * DASH_DIM;
    Q += (size_t) i * c; K += (size_t) i * c; V += (size_t) i * c; IQ += (size_t) i * DASH_DIM; IK += (size_t) i * DASH_DIM;
    for (uint32_t p = threadIdx.x; p < c / 2; p += blockDim.x) {
        const uint32_t j = p % pairs, at = p / pairs * hd + j;
        const float2 cs = s.rows[(size_t) s.pos * pairs + j];
        dash_rotate(Q + at, pairs, cs);
        dash_rotate(K + at, pairs, cs);
        st1(KC + at, K[at]); st1(KC + at + pairs, K[at + pairs]);
        st1(VC + at, V[at]); st1(VC + at + pairs, V[at + pairs]);
        if (p >= DASH_DIM / 2) continue;
        dash_rotate(IQ + p, DASH_DIM / 2, cs);
        dash_rotate(IK + p, DASH_DIM / 2, cs);
        IKC[p] = IK[p];
        IKC[p + DASH_DIM / 2] = IK[p + DASH_DIM / 2];
    }
}

// the summary of the block a position completes, then its selection, which never reads that block
__global__ void k_dash_seqs_route(dash_seqs A, const float4 * IQ, const float4 * HEAD, const int * QP, uint32_t * SEL) {
    pdl_wait();
    const uint32_t i = blockIdx.x;
    const dash_seq & s = A.s[i];
    if ((s.pos + 1) % DASH_BLOCK == 0) dash_summary(s.pos / DASH_BLOCK, s.ik, HEAD, s.kbar);
    dash_route_args r = A.r;
    r.n_pages = s.n_pages;
    dash_route(r, s.pos, IQ + (size_t) i * 32, s.kbar, s.pages, QP[i], SEL + (size_t) i * 32, nullptr);
}

static_assert(DASH_KEYS % 32 == 0, "a block of the step takes 32 keys");

// dash_scores of sequence z, key block x, head y: the keys go through shared memory as in scores_step, the sum is
// that of dash_scores
template <typename T>
__global__ void k_dash_seqs_scores(dash_seqs A, const float4 * Q, const uint32_t * SEL, float * S, uint32_t * KP) {
    pdl_wait();
    __shared__ float ks[32][129];
    __shared__ __align__(16) float qs[DASH_DIM];
    const uint32_t i = blockIdx.z, h = blockIdx.y, lane = threadIdx.x, H = A.a.n_head, pos = A.s[i].pos, m0 = blockIdx.x * 32;
    const uint32_t * sel = SEL + (size_t) i * 32;
    const uint32_t nk = dash_n_keys(sel, pos);
    if (m0 >= nk) return;
    float bias = 0;
    const uint32_t m = m0 + lane, j = m < nk ? dash_key(sel, pos, m, bias) : 0;
    const float * q = (const float *) Q + ((size_t) i * H + h) * DASH_DIM;
    for (uint32_t d = lane; d < DASH_DIM; d += 32) qs[d] = q[d];
    const T * K = (const T *) A.s[i].k + (size_t) h * DASH_DIM + lane * 4;
#pragma unroll
    for (uint32_t r0 = 0; r0 < 32; r0 += 16) {
        typename raw4_t<T>::type raw[16];
#pragma unroll
        for (uint32_t u = 0; u < 16; u++) {
            const uint32_t ju = __shfl_sync(0xffffffffu, j, r0 + u);
            raw[u] = m0 + r0 + u < nk ? ldraw(K + (size_t) ju * H * DASH_DIM) : typename raw4_t<T>::type{};
        }
#pragma unroll
        for (uint32_t u = 0; u < 16; u++) {
            const float4 v = cvt4(raw[u]);
            ks[r0 + u][lane * 4] = v.x; ks[r0 + u][lane * 4 + 1] = v.y; ks[r0 + u][lane * 4 + 2] = v.z; ks[r0 + u][lane * 4 + 3] = v.w;
        }
    }
    __syncwarp();
    float p = 0;
#pragma unroll 16
    for (uint32_t d = 0; d < DASH_DIM; d++) p = fmaf(qs[d], ks[lane][d], p);
    if (m >= nk) return;
    S[((size_t) i * H + h) * DASH_KEYS + m] = __fadd_rn(__fmul_rn(p, A.a.scale), bias);
    if (h == 0) KP[(size_t) i * DASH_KEYS + m] = j;
}

// dash_mix of sequence z, values 32 x .. 32 x + 31 of head y: the rows of 32 keys go through shared memory, lane l
// still takes keys l, l + 32, ...
template <typename T>
__global__ void k_dash_seqs_mix(dash_seqs A, const float * S, const uint32_t * KP, const uint32_t * SEL, float4 * Y) {
    pdl_wait();
    __shared__ uint32_t kps[DASH_KEYS];
    __shared__ float es[DASH_KEYS];
    __shared__ float4 vs[32][9];
    const uint32_t i = blockIdx.z, h = blockIdx.y, lane = threadIdx.x, H = A.a.n_head, c4 = A.a.n_embd / 4;
    const uint32_t nk = dash_n_keys(SEL + (size_t) i * 32, A.s[i].pos), col = h * (c4 / H) + blockIdx.x * 8;
    const float * s = S + ((size_t) i * H + h) * DASH_KEYS;
    const uint32_t * kp = KP + (size_t) i * DASH_KEYS;
    float mx = -INFINITY;
    for (uint32_t m = lane; m < nk; m += 32) { mx = fmaxf(mx, s[m]); kps[m] = kp[m]; }
    mx = warp_max(mx);
    float den = 0;
    for (uint32_t m = lane; m < nk; m += 32) {
        es[m] = expf(__fsub_rn(s[m], mx));
        den = __fadd_rn(den, es[m]);
    }
    __syncwarp();
    const T * V = (const T *) A.s[i].v;
    float4 y[8];
#pragma unroll
    for (uint32_t c = 0; c < 8; c++) y[c] = make_float4(0, 0, 0, 0);
    for (uint32_t m0 = 0; m0 < nk; m0 += 32) {
        typename raw4_t<T>::type raw[8];
#pragma unroll
        for (uint32_t u = 0; u < 8; u++) {
            const uint32_t m = m0 + lane / 8 + 4 * u;
            raw[u] = m < nk ? ldraw(V + ((size_t) kps[m] * c4 + col + lane % 8) * 4) : typename raw4_t<T>::type{};
        }
#pragma unroll
        for (uint32_t u = 0; u < 8; u++) vs[lane / 8 + 4 * u][lane % 8] = cvt4(raw[u]);
        __syncwarp();
        if (m0 + lane < nk) {
            const float e = es[m0 + lane];
#pragma unroll
            for (uint32_t c = 0; c < 8; c++) y[c] = fma4(e, vs[lane][c], y[c]);
        }
        __syncwarp();
    }
    den = dash_pairwise(den);
#pragma unroll
    for (uint32_t c = 0; c < 8; c++) {
        const float4 t = dash_pairwise(y[c]);
        if (lane == 0) Y[(size_t) i * c4 + col + c] = make_float4(__fdiv_rn(t.x, den), __fdiv_rn(t.y, den), __fdiv_rn(t.z, den), __fdiv_rn(t.w, den));
    }
}

static_assert(sizeof(dash_seqs) <= 3500, "kernel arguments are limited to 4 KB");

void dash_reserve(dec_ops * o) {
    if (o->dash_s.id) return;
    const gbuf kp = gpu_alloc(o->g, (size_t) DASH_Q_BLOCK * DASH_KEYS * 4);
    const gbuf s = gpu_try_alloc(o->g, (size_t) DASH_Q_BLOCK * o->dm.n_head * DASH_KEYS * 4);
    if (!s.id) { gpu_free(o->g, kp); throw gpu_error("not enough GPU memory for the routed attention"); }
    o->dash_kp = kp;
    o->dash_s = s;
}

} // namespace

void op_dec_dash_qk(dec_ops * o, gbuf a, gweight ga, gbuf b, gweight gb, gbuf tab, uint32_t n, uint32_t pos0, float eps) {
    gpu * g = o->g;
    pdl_launch(g, k_norm, dim3((n + 7) / 8), dim3(256), 0, cuda_ptr(g, a), cuda_ptr(g, ga.b), cuda_ptr(g, a), n, DASH_DIM, eps);
    pdl_launch(g, k_norm, dim3((n + 7) / 8), dim3(256), 0, cuda_ptr(g, b), cuda_ptr(g, gb.b), cuda_ptr(g, b), n, DASH_DIM, eps);
    k_rope<<<dim3(n, 2), 64, 0, cuda_stream(g)>>>(cuda_ptr<float2>(g, tab), cuda_ptr(g, a), cuda_ptr(g, b), DASH_DIM, DASH_DIM, pos0);
    CUDA_LAUNCHED();
}

void op_dec_dash_summary(dec_ops * o, gbuf keys, gweight head, gbuf kbar, uint32_t first, uint32_t n_blk) {
    gpu * g = o->g;
    k_dash_summary<<<std::max(n_blk, 1u), 32, 0, cuda_stream(g)>>>(first, n_blk, cuda_ptr<float4>(g, keys), cuda_ptr<float4>(g, head.b), cuda_ptr<float4>(g, kbar));
    CUDA_LAUNCHED();
}

void op_dec_dash_route(dec_ops * o, gbuf iq, gbuf kbar, gbuf pages, gbuf qpage, gbuf sel, gbuf z, uint32_t n, uint32_t pos0, uint32_t n_pages,
                       uint32_t n_blocks, float idx_scale, float floor, float inv_sigma) {
    gpu * g = o->g;
    require(n_blocks <= 4096, "the routed attention takes 4096 blocks at most");
    const dash_route_args a = { pos0, n_pages, n_blocks, idx_scale, floor, inv_sigma };
    k_dash_route<<<n, 32, 0, cuda_stream(g)>>>(a, cuda_ptr<float4>(g, iq), cuda_ptr<float4>(g, kbar), pages.id ? cuda_ptr<int2>(g, pages) : nullptr,
                                               cuda_ptr<int>(g, qpage), cuda_ptr<uint32_t>(g, sel), z.id ? cuda_ptr(g, z) : nullptr);
    CUDA_LAUNCHED();
}

void op_dec_dash_attn(dec_ops * o, gbuf q, gbuf k, gbuf v, gbuf sel, gbuf y, uint32_t n, uint32_t pos0, bool kv16) {
    gpu * g = o->g;
    const uint32_t H = o->dm.n_head, hd = o->dm.n_embd / H;
    dash_reserve(o);   // the first call is a prefill's, before any step is recorded
    cudaStream_t s = cuda_stream(g);
    for (uint32_t q0 = 0; q0 < n; q0 += DASH_Q_BLOCK) {
        const uint32_t nq = std::min(DASH_Q_BLOCK, n - q0);
        const dash_attn_args a = { o->dm.n_embd, H, pos0, q0, (float) (1.0 / std::sqrt((double) hd)) };
        const dim3 gs(DASH_KEYS / 128, H, nq), gm(hd / 8, H, nq);
        float * S = cuda_ptr(g, o->dash_s);
        uint32_t * KP = cuda_ptr<uint32_t>(g, o->dash_kp), * SEL = cuda_ptr<uint32_t>(g, sel);
        if (kv16) {
            k_dash_scores<__half><<<gs, 128, 0, s>>>(a, cuda_ptr<float4>(g, q), cuda_ptr<__half>(g, k), SEL, S, KP);
            k_dash_mix<__half><<<gm, 32, 0, s>>>(a, S, KP, cuda_ptr<__half>(g, v), SEL, cuda_ptr<float4>(g, y));
        } else {
            k_dash_scores<float><<<gs, 128, 0, s>>>(a, cuda_ptr<float4>(g, q), cuda_ptr(g, k), SEL, S, KP);
            k_dash_mix<float><<<gm, 32, 0, s>>>(a, S, KP, cuda_ptr(g, v), SEL, cuda_ptr<float4>(g, y));
        }
        CUDA_LAUNCHED();
    }
}

void op_dec_dash_seqs(dec_ops * o, gbuf q, gbuf k, gbuf v, gbuf iq, gbuf ik, gweight gq, gweight gk, gweight head, gbuf qpage, gbuf sel,
                      const dec_dash_at * at, const dec_dash_scale & r, gbuf y, uint32_t n, float eps, bool kv16) {
    gpu * g = o->g;
    const uint32_t c = o->dm.n_embd, H = o->dm.n_head, hd = c / H;
    require(n <= DEC_SEQS && o->dash_s.id && hd == DASH_DIM, "a step the routed attention is not reserved for");
    dash_seqs A = {};
    A.a = { c, H, 0, 0, (float) (1.0 / std::sqrt((double) hd)) };
    A.r = { 0, 0, 0, r.idx_scale, r.floor, r.inv_sigma };
    for (uint32_t i = 0; i < n; i++) {
        require(at[i].pos < 4096 * DASH_BLOCK, "the routed attention takes 4096 blocks at most");
        A.s[i] = { cuda_ptr<void>(g, at[i].k), cuda_ptr<void>(g, at[i].v), cuda_ptr<float4>(g, at[i].ik), cuda_ptr<float4>(g, at[i].kbar),
                   cuda_ptr<float2>(g, at[i].rows), at[i].pages.id ? cuda_ptr<int2>(g, at[i].pages) : nullptr, at[i].pos, at[i].n_pages };
    }
    pdl_launch(g, k_norm, dim3((n + 7) / 8), dim3(256), 0, cuda_ptr(g, iq), cuda_ptr(g, gq.b), cuda_ptr(g, iq), n, DASH_DIM, eps);
    pdl_launch(g, k_norm, dim3((n + 7) / 8), dim3(256), 0, cuda_ptr(g, ik), cuda_ptr(g, gk.b), cuda_ptr(g, ik), n, DASH_DIM, eps);
    float * S = cuda_ptr(g, o->dash_s);
    uint32_t * KP = cuda_ptr<uint32_t>(g, o->dash_kp), * SEL = cuda_ptr<uint32_t>(g, sel);
    const auto run = [&](auto t) {
        using T = decltype(t);
        pdl_launch(g, k_dash_seqs_rope<T>, dim3(n), dim3(128), 0, A, cuda_ptr(g, q), cuda_ptr(g, k), cuda_ptr(g, v), cuda_ptr(g, iq), cuda_ptr(g, ik));
        pdl_launch(g, k_dash_seqs_route, dim3(n), dim3(32), 0, A, cuda_ptr<float4>(g, iq), cuda_ptr<float4>(g, head.b), cuda_ptr<int>(g, qpage), SEL);
        pdl_launch(g, k_dash_seqs_scores<T>, dim3(DASH_KEYS / 32, H, n), dim3(32), 0, A, cuda_ptr<float4>(g, q), SEL, S, KP);
        pdl_launch(g, k_dash_seqs_mix<T>, dim3(hd / 32, H, n), dim3(32), 0, A, S, KP, SEL, cuda_ptr<float4>(g, y));
    };
    if (kv16) run(__half{}); else run(0.0f);
    CUDA_LAUNCHED();
}

} // namespace eng

