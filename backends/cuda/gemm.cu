// op_gemm on CUDA. y[n][n_out] = x[n][n_in] W^T, W as stored.
//
// bf16 weights: the tensor cores. CUDA has no f32 x bf16 instruction, so every activation is cut into PIECES bf16
// pieces, each the rounded remainder of the one before (x = hi + lo, or hi + mid + lo), and every piece goes against
// the exact bf16 weights: each product is exact. Per step of 16 inputs the pieces go through mma.sync m16n8k16 into a
// zeroed f32 fragment, which is then added to the f32 sum with an IEEE add, so the tensor core's own rounding covers
// one step only (accumulating straight into the sum lost 4e-5 on the 3072-wide input of SAM's lin2).
// Measured against the float64 references (op / stage / chained SAM / file to projector output, relative L2; gates
// 1e-5 / 1e-5 / 2e-4 / 3e-4):
//   2 pieces (16 bits of x)  1.7e-6 / 4.8e-6 / 3.2e-5 / 3.2e-5   25.8 TFLOP/s on the encoder shapes
//   3 pieces (all of x)      7.1e-7 / 3.5e-6 / 1.5e-5 / 1.9e-5   18.9 TFLOP/s
//   FFMA, one fma chain      2.8e-6 / 4.0e-6 / 2.6e-5 / 2.6e-5   11.2 TFLOP/s
// Two pieces are as close to the references as the exact f32 chain, gate by gate, and the fastest; that is the build.
// f32 weights (the SAM convolutions), and bf16 ones without tensor cores: the FFMA tiled kernel, one fma chain per
// output in input order.
//
// Both are batch-invariant: an output is the same sequence of operations on its own row of x and column of W,
// whatever n is, wherever the row sits in the batch, and whatever tile shape covers it.
#include "cuda_ctx.h"

#include <cuda_bf16.h>

namespace eng {

namespace {

constexpr int PIECES = 2;

// ---- FFMA tiled kernel: 128 x 128 outputs per block, 8 x 8 per thread, 8 inputs per step

__device__ inline float4 load4(const float * p) { return *(const float4 *) p; }
__device__ inline float4 load4(const uint16_t * p) {
    const uint2 v = *(const uint2 *) p;
    return make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u), __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000u));
}

template <typename T>
__global__ void __launch_bounds__(256) k_gemm_ffma(const float * __restrict__ X, const T * __restrict__ W, float * __restrict__ Y,
                                                    uint32_t n, uint32_t n_in, uint32_t n_out) {
    constexpr int BM = 128, BN = 128, BK = 8;
    __shared__ __align__(16) float As[BK][BM];
    __shared__ __align__(16) float Bs[BK][BN];
    const int tid = threadIdx.x, tx = tid % 16, ty = tid / 16;
    const uint32_t m0 = blockIdx.y * BM, o0 = blockIdx.x * BN;
    const uint32_t lr = tid / 2, lk = (tid % 2) * 4;
    float acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;
    for (uint32_t k0 = 0; k0 < n_in; k0 += BK) {
        const float4 zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 a = m0 + lr < n ? *(const float4 *) (X + (size_t) (m0 + lr) * n_in + k0 + lk) : zero;
        const float4 b = o0 + lr < n_out ? load4(W + (size_t) (o0 + lr) * n_in + k0 + lk) : zero;
        __syncthreads();
        As[lk][lr] = a.x; As[lk + 1][lr] = a.y; As[lk + 2][lr] = a.z; As[lk + 3][lr] = a.w;
        Bs[lk][lr] = b.x; Bs[lk + 1][lr] = b.y; Bs[lk + 2][lr] = b.z; Bs[lk + 3][lr] = b.w;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            float av[8], bv[8];
            *(float4 *) &av[0] = *(const float4 *) &As[k][ty * 4];
            *(float4 *) &av[4] = *(const float4 *) &As[k][64 + ty * 4];
            *(float4 *) &bv[0] = *(const float4 *) &Bs[k][tx * 4];
            *(float4 *) &bv[4] = *(const float4 *) &Bs[k][64 + tx * 4];
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                #pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t r = m0 + (i < 4 ? ty * 4 + i : 64 + ty * 4 + i - 4);
        if (r >= n) continue;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t o = o0 + h * 64 + tx * 4;
            if (o < n_out) *(float4 *) (Y + (size_t) r * n_out + o) = make_float4(acc[i][h * 4], acc[i][h * 4 + 1], acc[i][h * 4 + 2], acc[i][h * 4 + 3]);
        }
    }
}

// ---- tensor-core kernel for bf16 weights

__device__ inline uint32_t bf16_bits(float x) { return (uint32_t) __bfloat16_as_ushort(__float2bfloat16_rn(x)); }
__device__ inline float bf16_val(uint32_t b) { return __uint_as_float(b << 16); }

// x -> PIECES bf16, hi first; the remainders are exact in f32
__device__ inline void split(float x, uint32_t (&p)[PIECES]) {
    #pragma unroll
    for (int i = 0; i < PIECES; ++i) {
        p[i] = bf16_bits(x);
        x -= bf16_val(p[i]);
    }
}

__device__ inline void ldmatrix_x4(uint32_t (&r)[4], const void * p) {
    const uint32_t a = (uint32_t) __cvta_generic_to_shared(p);
#if HAS_MMA
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
#else
    __trap();
#endif
}

__device__ inline void mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if HAS_MMA
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    __trap();
#endif
}

// BM x BN outputs per block of WM x WN warps, 32 inputs per stage; the next stage is loaded into registers while
// the current one is multiplied, x is split when it is stored to shared memory. The pieces go in lo-to-hi order.
template <int BM, int BN, int WM, int WN>
__global__ void __launch_bounds__(WM * WN * 32) k_gemm_mma(const float * __restrict__ X, const uint16_t * __restrict__ W, float * __restrict__ Y,
                                                          uint32_t n, uint32_t n_in, uint32_t n_out) {
    constexpr int NT = WM * WN * 32, BK = 32, LD = BK + 8;   // a row of 80 bytes: ldmatrix rows hit distinct banks
    constexpr int TM = BM / WM, TN = BN / WN, MI = TM / 16, NJ = TN / 8;
    constexpr int A4 = BM * BK / 4 / NT, B8 = BN * BK / 8 / NT;   // float4 of x, uint4 of W per thread and stage
    static_assert(A4 >= 1 && B8 >= 1 && NJ % 2 == 0, "tile shape");
    __shared__ __align__(16) uint16_t As[PIECES][BM][LD];
    __shared__ __align__(16) uint16_t Bs[BN][LD];
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, wm = warp / WN, wn = warp % WN;
    const uint32_t m0 = blockIdx.y * BM, o0 = blockIdx.x * BN;

    float acc[MI][NJ][4];
    #pragma unroll
    for (int i = 0; i < MI; ++i)
        #pragma unroll
        for (int j = 0; j < NJ; ++j)
            #pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][j][c] = 0.0f;

    float4 ra[A4];
    uint4 rb[B8];
    const auto gload = [&](uint32_t k0) {
        #pragma unroll
        for (int j = 0; j < A4; ++j) {
            const int f = tid + NT * j, r = f / (BK / 4), c = f % (BK / 4);
            const uint32_t gr = m0 + r, gk = k0 + c * 4;
            ra[j] = gr < n && gk < n_in ? __ldg((const float4 *) (X + (size_t) gr * n_in + gk)) : make_float4(0, 0, 0, 0);
        }
        #pragma unroll
        for (int j = 0; j < B8; ++j) {
            const int f = tid + NT * j, r = f / (BK / 8), c = f % (BK / 8);
            const uint32_t go = o0 + r, gk = k0 + c * 8;
            rb[j] = go < n_out && gk < n_in ? __ldg((const uint4 *) (W + (size_t) go * n_in + gk)) : make_uint4(0, 0, 0, 0);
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
        #pragma unroll
        for (int j = 0; j < B8; ++j) {
            const int f = tid + NT * j, r = f / (BK / 8), c = f % (BK / 8);
            *(uint4 *) &Bs[r][c * 8] = rb[j];
        }
    };

    gload(0);
    for (uint32_t k0 = 0; k0 < n_in; k0 += BK) {
        __syncthreads();
        sstore();
        __syncthreads();
        if (k0 + BK < n_in) gload(k0 + BK);
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            uint32_t b[NJ][2];
            #pragma unroll
            for (int j = 0; j < NJ; j += 2) {
                uint32_t r[4];
                ldmatrix_x4(r, &Bs[wn * TN + j * 8 + (lane % 8) + (lane / 16) * 8][kk + ((lane / 8) % 2) * 8]);
                b[j][0] = r[0]; b[j][1] = r[1]; b[j + 1][0] = r[2]; b[j + 1][1] = r[3];
            }
            #pragma unroll
            for (int i = 0; i < MI; ++i) {
                uint32_t a[PIECES][4];
                #pragma unroll
                for (int p = 0; p < PIECES; ++p) ldmatrix_x4(a[p], &As[p][wm * TM + i * 16 + lane % 16][kk + (lane / 16) * 8]);
                #pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    float t[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                    #pragma unroll
                    for (int p = PIECES - 1; p >= 0; --p) mma_bf16(t, a[p], b[j][0], b[j][1]);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) acc[i][j][c] += t[c];
                }
            }
        }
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
                if (o < n_out) *(float2 *) (Y + (size_t) r * n_out + o) = make_float2(acc[i][j][2 * h], acc[i][j][2 * h + 1]);
            }
        }
    }
}

} // namespace

void op_gemm(gpu * g, gbuf x, gweight w, gbuf y, uint32_t n, uint32_t n_in, uint32_t n_out) {
    if (n_in % 8 || n_out % 64 || (w.type != TENSOR_BF16 && w.type != TENSOR_F32)) { fprintf(stderr, "op_gemm: unsupported shape or weight type\n"); abort(); }
    if (n == 0) return;
    cudaStream_t s = cuda_stream(g);
    const float * px = cuda_ptr(g, x);
    float * py = cuda_ptr(g, y);
    const dim3 tiles((n_out + 127) / 128, (n + 127) / 128);
    if (w.type == TENSOR_F32) {
        k_gemm_ffma<<<tiles, 256, 0, s>>>(px, (const float *) cuda_ptr(g, w.b), py, n, n_in, n_out);
    } else if (!tensor_cores(g)) {
        k_gemm_ffma<<<tiles, 256, 0, s>>>(px, (const uint16_t *) cuda_ptr<uint16_t>(g, w.b), py, n, n_in, n_out);
    } else if (n >= 1024) {   // smaller tiles where 128 x 128 would leave most of the GPU idle (the CLIP tower)
        k_gemm_mma<128, 128, 2, 4><<<dim3((n_out + 127) / 128, (n + 127) / 128), 256, 0, s>>>(px, cuda_ptr<uint16_t>(g, w.b), py, n, n_in, n_out);
    } else {
        k_gemm_mma<64, 64, 2, 2><<<dim3((n_out + 63) / 64, (n + 63) / 64), 128, 0, s>>>(px, cuda_ptr<uint16_t>(g, w.b), py, n, n_in, n_out);
    }
    CUDA_LAUNCHED();
}

} // namespace eng
