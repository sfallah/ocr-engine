// The matrix kernels of the decoder without tensor cores, for bf16 and block-quantized weights, included by ops_dec.cu.
//
// Summation order, that of the Metal kernels: a dot product over n inputs (n % 64 == 0) is 8 chains over consecutive
// eighths of the inputs, each a fused multiply-add chain from zero, added in order from zero. A quantized weight is the
// f32 value scale * level + offset, rounded once. Both kernels compute exactly this, so a position has the same bits
// from either, at any batch size.

constexpr int FMA_C = 8;   // chains of a row

struct BF16W {
    static constexpr int WORDS = 0;
    __host__ __device__ static constexpr size_t row(uint32_t n) { return (size_t) n * 2; }
};

template <typename F> void with_weights(uint32_t type, F f) {
    if (type == TENSOR_BF16) f(BF16W{});
    else with_quant(type, f);
}

// weights i, i + 1 of a row from its chain of 256 in shared memory; h: the head of their group
template <typename Q> __device__ __forceinline__ float2 weight_pair(const uint32_t * b, const qhead & h, int i) {
    const uint32_t v = Q::pair(b, i % 256 / 32, i % 32);
    const float s = h.s[i % 32 / 16], a0 = bf_lo(v), a1 = bf_hi(v);
    return Q::OFF ? make_float2(fmaf(a0, s, h.o), fmaf(a1, s, h.o)) : make_float2(__fmul_rn(a0, s), __fmul_rn(a1, s));
}

// ---- a chain of a row straight from memory: what a thread holds of it, read as the groups of 32 inputs come

__device__ __forceinline__ uint4 row_seg(const uint8_t * p) { return *(const uint4 *) p; }
__device__ __forceinline__ uint32_t word_of(const uint4 * v, int t) { return t % 4 == 0 ? v[t / 4].x : t % 4 == 1 ? v[t / 4].y : t % 4 == 2 ? v[t / 4].z : v[t / 4].w; }
__device__ __forceinline__ uint32_t half_of(uint4 v, int i) { return (i < 4 ? (i < 2 ? v.x : v.y) : (i < 6 ? v.z : v.w)) >> 16 * (i & 1) & 0xffff; }
__device__ __forceinline__ float f16_of(uint32_t h) { return __half2float(__ushort_as_half((unsigned short) h)); }

// load(): group g of the row w of n inputs, the groups of a chain in order; head(): of that group; levels(): its inputs
// 4 t .. 4 t + 3 as bytes, BIAS too high
template <typename Q> struct qregs;
template <bool HIGH> struct qregs<QK45<HIGH>> {
    using Q = QK45<HIGH>;
    static constexpr float BIAS = 0.0f;
    uint4 b, q[2], h[2];
    __device__ __forceinline__ void load(const uint8_t * w, uint32_t n, uint32_t g, bool first) {
        const int u = g / 8, j = g % 8;
        if (first || j == 0) {
            b = row_seg(w + Q::at(n, u, 0));
            if (HIGH) { h[0] = row_seg(w + Q::at(n, u, 1)); h[1] = row_seg(w + Q::at(n, u, 2)); }
        }
        if (first || j % 2 == 0) { q[0] = row_seg(w + Q::at(n, u, Q::L / 4 + j / 2 * 2)); q[1] = row_seg(w + Q::at(n, u, Q::L / 4 + j / 2 * 2 + 1)); }
    }
    __device__ __forceinline__ qhead head(int, int j) const {
        const uint32_t v[4] = { b.x, b.y, b.z, b.w };
        return Q::head(v, 0, j);
    }
    __device__ __forceinline__ uint32_t levels(int j, int t) const {
        const uint32_t v = word_of(q, t) >> 4 * (j & 1) & 0x0f0f0f0fu;
        return HIGH ? v | (word_of(h, t) >> j & 0x01010101u) << 4 : v;
    }
};
template <> struct qregs<QK6> {
    static constexpr float BIAS = 32.0f;
    float d;
    uint4 s, q[2][2], h[2];
    __device__ __forceinline__ void load(const uint8_t * w, uint32_t n, uint32_t g, bool first) {
        const int u = g / 8, j = g % 8;
        if (first || j == 0) {
            d = f16_of(*(const uint16_t *) (w + QK6::at(n, u, 0) + u % 8 * 2));
            s = row_seg(w + QK6::at(n, u, 13));
        }
        if (first || j % 4 == 0) {
            const int k = j / 4;
#pragma unroll
            for (int i = 0; i < 4; i++) q[i / 2][i % 2] = row_seg(w + QK6::at(n, u, 1 + k * 4 + i));
            h[0] = row_seg(w + QK6::at(n, u, 9 + k * 2)); h[1] = row_seg(w + QK6::at(n, u, 10 + k * 2));
        }
    }
    __device__ __forceinline__ qhead head(int, int j) const {
        const uint32_t v = half_of(s, j);
        return { { __fmul_rn(d, (float) (signed char) (v & 0xff)), __fmul_rn(d, (float) (signed char) (v >> 8)) }, 0.0f };
    }
    __device__ __forceinline__ uint32_t levels(int j, int t) const {
        const uint32_t v = j & 1 ? word_of(q[1], t) : word_of(q[0], t);
        return (v >> (j & 2) * 2 & 0x0f0f0f0fu) | (word_of(h, t) >> (j & 3) * 2 & 0x03030303u) << 4;
    }
};
template <> struct qregs<Q80> {
    static constexpr float BIAS = 128.0f;
    uint4 s, q[2];
    __device__ __forceinline__ void load(const uint8_t * w, uint32_t n, uint32_t g, bool first) {
        const int u = g / 8, j = g % 8;
        if (first || j == 0) s = row_seg(w + Q80::at(n, u, 0));
        q[0] = row_seg(w + Q80::at(n, u, 1 + j * 2)); q[1] = row_seg(w + Q80::at(n, u, 2 + j * 2));
    }
    __device__ __forceinline__ qhead head(int, int j) const { const float v = f16_of(half_of(s, j)); return { { v, v }, 0.0f }; }
    __device__ __forceinline__ uint32_t levels(int, int t) const { return word_of(q, t) ^ 0x80808080u; }
};
template <bool MIN> struct qregs<Q5<MIN>> {   // two groups at once
    using Q = Q5<MIN>;
    static constexpr float BIAS = MIN ? 0.0f : 16.0f;
    uint32_t b[4];
    uint4 q[2];
    __device__ __forceinline__ void load(const uint8_t * w, uint32_t n, uint32_t g, bool first) {
        const int u = g / 8, k = g % 8 / 2;
        if (!first && g % 2) return;
        const uint8_t * p = w + Q::at(n, u, 0) + k * 2 * Q::HEAD;
        if (MIN) { const uint4 v = row_seg(p); b[0] = v.x; b[1] = v.y; b[2] = v.z; b[3] = v.w; }
        else { b[0] = ((const uint32_t *) p)[0]; b[1] = ((const uint32_t *) p)[1]; b[2] = ((const uint32_t *) p)[2]; }
        q[0] = row_seg(w + Q::at(n, u, Q::H / 4 + k * 2)); q[1] = row_seg(w + Q::at(n, u, Q::H / 4 + k * 2 + 1));
    }
    __device__ __forceinline__ qhead head(int, int j) const {
        if (MIN) { const uint32_t v = j & 1 ? b[2] : b[0]; const float s = f16_of(v & 0xffff); return { { s, s }, f16_of(v >> 16) }; }
        const float s = f16_of(j & 1 ? b[1] >> 16 : b[0] & 0xffff);
        return { { s, s }, 0.0f };
    }
    __device__ __forceinline__ uint32_t levels(int j, int t) const {
        const uint32_t v = j & 1 ? word_of(q + 1, t % 4) : word_of(q, t % 4);
        const uint32_t f = MIN ? (j & 1 ? b[3] : b[1]) : (j & 1 ? b[2] : b[0] >> 16 | b[1] << 16);
        const uint32_t h = f >> 4 * t;
        return (v >> t / 4 * 4 & 0x0f0f0f0fu) | (h & 1) << 4 | (h & 2) << 11 | (h & 4) << 18 | (h & 8) << 25;
    }
};

// four weights from their levels: a level at bit 8 of the mantissa is 256 times too high, and s / 256 is exact
template <typename Q> __device__ __forceinline__ float4 weights4(uint32_t v, float s, float o) {
    constexpr float B = qregs<Q>::BIAS, C0 = 8388608.0f + B, C1 = 8388608.0f + 256.0f * B;
    const float s1 = s * 0.00390625f;
    const uint32_t u = v >> 16;
    const float a0 = __uint_as_float(0x4b000000u | (v & 0xffu)) - C0, a1 = __uint_as_float(0x4b000000u | (v & 0xff00u)) - C1;
    const float a2 = __uint_as_float(0x4b000000u | (u & 0xffu)) - C0, a3 = __uint_as_float(0x4b000000u | (u & 0xff00u)) - C1;
    return Q::OFF ? make_float4(fmaf(a0, s, o), fmaf(a1, s1, o), fmaf(a2, s, o), fmaf(a3, s1, o))
                  : make_float4(__fmul_rn(a0, s), __fmul_rn(a1, s1), __fmul_rn(a2, s), __fmul_rn(a3, s1));
}

// p[m] = the chain [at, at + per) of the row w of n weights with x[m] = x + m * ld, m < nr <= M
template <typename Q, int M>
__device__ __forceinline__ void fma_chain(const uint8_t * w, uint32_t n, uint32_t at, uint32_t per, const float * x, uint32_t ld, int nr, float * p) {
#pragma unroll
    for (int m = 0; m < M; m++) p[m] = 0.0f;
    const auto add4 = [&](uint32_t i, float4 v) {
#pragma unroll
        for (int m = 0; m < M; m++) {
            if (m >= nr) break;
            const float4 xv = *(const float4 *) (x + m * ld + i);
            p[m] = fmaf(xv.x, v.x, p[m]); p[m] = fmaf(xv.y, v.y, p[m]); p[m] = fmaf(xv.z, v.z, p[m]); p[m] = fmaf(xv.w, v.w, p[m]);
        }
    };
    if constexpr (Q::WORDS == 0) {
        constexpr int U = 4;   // loads of 8 weights in flight
        const uint4 * wr = (const uint4 *) (w + at * 2);
        const uint32_t n8 = per / 8;
        uint4 v[U], next[U];
#pragma unroll
        for (int i = 0; i < U; i++) if (i < (int) n8) next[i] = wr[i];
        for (uint32_t b = 0; b < n8; b += U) {
#pragma unroll
            for (int i = 0; i < U; i++) v[i] = next[i];
#pragma unroll
            for (int i = 0; i < U; i++) if (b + U + i < n8) next[i] = wr[b + U + i];
#pragma unroll
            for (int i = 0; i < U; i++) {
                if (b + i >= n8) break;
                add4(at + (b + i) * 8, make_float4(bf_lo(v[i].x), bf_hi(v[i].x), bf_lo(v[i].y), bf_hi(v[i].y)));
                add4(at + (b + i) * 8 + 4, make_float4(bf_lo(v[i].z), bf_hi(v[i].z), bf_lo(v[i].w), bf_hi(v[i].w)));
            }
        }
    } else {
        qregs<Q> c;
        const uint32_t end = at + per;
        for (uint32_t g = at / 32; g * 32 < end; g++) {
            c.load(w, n, g, g == at / 32);
            const int j = g % 8;
            const qhead h = c.head(g / 8, j);
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const uint32_t i = g * 32 + k * 8;
                if (i < at || i >= end) continue;
                add4(i, weights4<Q>(c.levels(j, k * 2), h.s[k / 2], h.o));
                add4(i + 4, weights4<Q>(c.levels(j, k * 2 + 1), h.s[k / 2], h.o));
            }
        }
    }
}

__device__ __forceinline__ float chain_sum(float p) {
    float s = 0.0f;
    const uint32_t lane = threadIdx.x % 32;
#pragma unroll
    for (int c = 0; c < FMA_C; c++) s = __fadd_rn(s, __shfl_sync(0xffffffffu, p, (lane & 24) + c));
    return s;
}

// ---- one token: y[k][o] = (r[o] +) x[k] . w[k][o], the arguments of k_q_step. A warp 4 rows, a lane one chain of one row

constexpr uint32_t FMA_X = 2048;   // inputs of the widest x that goes to shared memory

template <typename Q>
__global__ void k_fma_step(q_step_args a, uint32_t n) {
    extern __shared__ __align__(16) float sm[];
    pdl_wait();
    const uint32_t k = blockIdx.y, r0 = blockIdx.x * (blockDim.x / FMA_C), tid = threadIdx.x, r = r0 + tid / FMA_C, per = n / FMA_C;
    const uint8_t * w = a.w + ((size_t) (a.sel ? a.sel[k] : k) * a.n_out + r) * Q::row(n);
    const float * x = a.x + (size_t) k * a.x_stride;
    if (n <= FMA_X) {
        if (!a.gamma) for (uint32_t i = tid; i < n / 4; i += blockDim.x) ((float4 *) sm)[i] = ((const float4 *) x)[i];
        else if (tid < 32) warp_norm(x, a.gamma, sm, n, a.eps);
        x = sm;
        __syncthreads();
    }
    float p[1];
    fma_chain<Q, 1>(w, n, tid % FMA_C * per, per, x, 0, 1, p);
    const float s = chain_sum(p[0]);
    if (tid % FMA_C == 0) a.y[(size_t) k * a.n_out + r] = a.r ? __fadd_rn(a.r[r], s) : s;
}

static void fma_step(gpu * g, uint32_t type, const q_step_args & a, uint32_t n_in, uint32_t slots) {
    require(n_in % 64 == 0 && a.n_out % 16 == 0 && (!a.gamma || (n_in % 128 == 0 && n_in <= FMA_X)), "a matrix shape the step kernels do not take");
    with_weights(type, [&](auto t) {
        pdl_launch(g, k_fma_step<decltype(t)>, dim3(a.n_out / 16, slots), dim3(16 * FMA_C), n_in <= FMA_X ? n_in * 4 : 0, a, n_in);
        CUDA_LAUNCHED();
    });
}

// ---- a few tokens: the same for FMA_M rows of x a block, the weights read once for them. With tile, the rows of the routed
// experts in tiles of FEW, of which cnt[expert] are real; the others are left out

constexpr int FMA_M = 4;

template <typename Q>
__global__ void k_fma_few(const float * X, mm_mats a, const float * R, uint32_t n, uint32_t n_in, uint32_t n_out, const uint32_t * tile, const uint32_t * info, const uint32_t * cnt) {
    extern __shared__ __align__(16) float sm[];
    pdl_wait();
    const uint32_t m0 = blockIdx.y * FMA_M, o = blockIdx.x * (blockDim.x / FMA_C) + threadIdx.x / FMA_C, tid = threadIdx.x, per = n_in / FMA_C;
    int nr = (int) (n - m0);
    uint32_t e = 0;
    if (tile) {
        if (m0 / FEW >= info[0]) return;
        e = tile[m0 / FEW];
        nr = (int) cnt[e] - (int) (m0 % FEW);
        if (nr <= 0) return;
    }
    nr = min(nr, FMA_M);
    const float * x = X + (size_t) m0 * n_in;
    if (n_in <= FMA_X) {
        for (uint32_t i = tid; i < nr * n_in / 4; i += blockDim.x) ((float4 *) sm)[i] = ((const float4 *) x)[i];
        x = sm;
        __syncthreads();
    }
    float p[FMA_M];
    fma_chain<Q, FMA_M>((const uint8_t *) a.w[blockIdx.z] + ((size_t) e * n_out + o) * Q::row(n_in), n_in, tid % FMA_C * per, per, x, n_in, nr, p);
#pragma unroll
    for (int m = 0; m < FMA_M; m++) {
        if (m >= nr) break;
        const float s = chain_sum(p[m]);
        const size_t at = (size_t) (m0 + m) * n_out + o;
        if (tid % FMA_C == 0) a.y[blockIdx.z][at] = R ? __fadd_rn(R[at], s) : s;
    }
}

// ---- many tokens: k_mm with its arguments, BM x 64 outputs a block, 4 x 8 a thread, 32 inputs a stage

template <typename Q, int BM>
__global__ void __launch_bounds__(BM * 2) k_fma_mm(const float * X, mm_mats a, const float * R, uint32_t n, uint32_t n_in, uint32_t n_out,
                                                  const uint32_t * tile, const uint32_t * info) {
    constexpr int BN = 64, BK = 32, NT = BM * 2, XQ = 4, WQ = BN * BK / 4 / NT;   // XQ, WQ: float4 of x and of W a thread and stage
    __shared__ __align__(16) float As[BK][BM];
    __shared__ __align__(16) float Bs[BK][BN];
    __shared__ __align__(16) uint32_t Cs[Q::WORDS ? BN : 1][Q::WORDS ? Q::WORDS : 4];   // a chain of 256 of each row as stored
    pdl_wait();
    if (info && blockIdx.y >= info[0]) return;
    const int tid = threadIdx.x, tx = tid % 8, ty = tid / 8;
    const uint32_t m0 = blockIdx.y * BM, o0 = blockIdx.x * BN;
    const size_t row_bytes = Q::row(n_in);
    const uint8_t * w = (const uint8_t *) a.w[blockIdx.z] + ((tile ? (size_t) tile[blockIdx.y] * n_out : 0) + o0) * row_bytes;
    float acc[4][8], sum[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = sum[i][j] = 0.0f;

    float4 rx[XQ];
    uint2 rw[Q::WORDS ? 1 : WQ];
    const auto load = [&](uint32_t k0) {
#pragma unroll
        for (int j = 0; j < XQ; ++j) {
            const int f = tid * XQ + j;
            const uint32_t r = m0 + f / 8;
            rx[j] = r < n ? *(const float4 *) (X + (size_t) r * n_in + k0 + f % 8 * 4) : make_float4(0, 0, 0, 0);
        }
        if constexpr (Q::WORDS == 0) {
#pragma unroll
            for (int j = 0; j < WQ; ++j) {
                const int f = tid * WQ + j;
                rw[j] = *(const uint2 *) (w + f / 8 * row_bytes + (k0 + f % 8 * 4) * 2);
            }
        }
    };
    const auto put = [](float * s, int ld, float4 v) { s[0] = v.x; s[ld] = v.y; s[2 * ld] = v.z; s[3 * ld] = v.w; };

    uint32_t left = n_in / FMA_C;   // inputs to the end of the chain
    load(0);
    for (uint32_t k0 = 0; k0 < n_in; k0 += BK) {
        __syncthreads();
        if constexpr (Q::WORDS != 0) {
            constexpr int SEG = Q::WORDS / 4;
            if (k0 % 256 == 0) {
                for (int f = tid; f < BN * SEG; f += NT)
                    if (Q::has(n_in, k0 / 256, f % SEG)) ((uint4 *) Cs)[f] = *(const uint4 *) (w + f / SEG * row_bytes + Q::at(n_in, k0 / 256, f % SEG));
                __syncthreads();
            }
        }
#pragma unroll
        for (int j = 0; j < XQ; ++j) {
            const int f = tid * XQ + j;
            put(&As[f % 8 * 4][f / 8], BM, rx[j]);
        }
        if constexpr (Q::WORDS == 0) {
#pragma unroll
            for (int j = 0; j < WQ; ++j) {
                const int f = tid * WQ + j;
                put(&Bs[f % 8 * 4][f / 8], BN, make_float4(bf_lo(rw[j].x), bf_hi(rw[j].x), bf_lo(rw[j].y), bf_hi(rw[j].y)));
            }
        } else {
            qhead h = {};
#pragma unroll
            for (int j = 0; j < WQ; ++j) {
                const int f = tid * WQ + j, i = k0 % 256 + f % 8 * 4;
                if (j % 8 == 0) h = Q::head(Cs[f / 8], k0 / 256, i / 32);
                const float2 v0 = weight_pair<Q>(Cs[f / 8], h, i), v1 = weight_pair<Q>(Cs[f / 8], h, i + 2);
                put(&Bs[f % 8 * 4][f / 8], BN, make_float4(v0.x, v0.y, v1.x, v1.y));
            }
        }
        __syncthreads();
        if (k0 + BK < n_in) load(k0 + BK);
#pragma unroll
        for (int b = 0; b < BK; b += 8) {
#pragma unroll
            for (int k = b; k < b + 8; ++k) {
                float av[4], bv[8];
                *(float4 *) &av[0] = *(const float4 *) &As[k][ty * 4];
                *(float4 *) &bv[0] = *(const float4 *) &Bs[k][tx * 8];
                *(float4 *) &bv[4] = *(const float4 *) &Bs[k][tx * 8 + 4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
            }
            left -= 8;
            if (left == 0) {
                left = n_in / FMA_C;
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) { sum[i][j] = __fadd_rn(sum[i][j], acc[i][j]); acc[i][j] = 0.0f; }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t r = m0 + ty * 4 + i;
        if (r >= n) continue;
#pragma unroll
        for (int h = 0; h < 8; h += 4) {
            const size_t at = (size_t) r * n_out + o0 + tx * 8 + h;
            float4 v = make_float4(sum[i][h], sum[i][h + 1], sum[i][h + 2], sum[i][h + 3]);
            if (R) {
                const float4 q = *(const float4 *) (R + at);
                v = make_float4(__fadd_rn(q.x, v.x), __fadd_rn(q.y, v.y), __fadd_rn(q.z, v.z), __fadd_rn(q.w, v.w));
            }
            *(float4 *) (a.y[blockIdx.z] + at) = v;
        }
    }
}

// tr: the rows of a tile of the routed experts, else 0
static void fma_mm(gpu * g, uint32_t type, const float * x, const mm_mats & a, uint32_t mats, const float * r, uint32_t n, uint32_t n_in, uint32_t n_out,
                   const uint32_t * tile, const uint32_t * info, const uint32_t * cnt, uint32_t tr) {
    require(n_in % 64 == 0 && n_out % 64 == 0, "a matrix shape the kernels do not take");
    with_weights(type, [&](auto t) {
        using Q = decltype(t);
        if (tr == FEW || (!tr && n <= FEW)) {
            pdl_launch(g, k_fma_few<Q>, dim3(n_out / 64, (n + FMA_M - 1) / FMA_M, mats), dim3(64 * FMA_C), n_in <= FMA_X ? FMA_M * n_in * 4 : 0, x, a, r, n, n_in, n_out, tile, info, cnt);
            CUDA_LAUNCHED();
            return;
        }
        const auto run = [&](auto kernel, uint32_t bm) {
            pdl_launch(g, kernel, dim3(n_out / 64, (n + bm - 1) / bm, mats), dim3(bm * 2), 0, x, a, r, n, n_in, n_out, tile, info);
            CUDA_LAUNCHED();
        };
        if (tr == 32) run(k_fma_mm<Q, 32>, 32);
        else run(k_fma_mm<Q, 64>, 64);
    });
}
