// The decoder kernels over block-quantized weights (core/quant.h), included by ops_dec.cu.
//
// Summation order. The inputs of a row are cut into chains of 256 (the last one of a row can be shorter). A chain
// starts from zero and takes its groups of 32 inputs in order:
//   sum = fma(scale, step, sum)          for both steps of 16 inputs of the group
//   sum = fma(offset, X_g, sum)          Q4_K, Q5_K and Q5_1 only; X_g is the sum of the 32 inputs in order
// A step is that of the bf16 kernels, the pieces of x lo to hi through mma.sync into a zeroed fragment, against the
// integer levels q, which bf16 holds exactly. The chains are added in order from zero. The step kernels spread the
// chains over warps, the matrix kernel runs them one after the other: the same bits.
//
// gpu_map lays a row out as quant_pack_row does: the bodies of its blocks, then their heads, so that everything moves
// in aligned copies of 16 bytes. In shared memory a chain of a row is WORDS words, its heads first.

struct qhead { float s[2], o; };   // the scales of the two steps of a group, its offset

__device__ __forceinline__ float half_at(const uint32_t * b, int i) { return __half2float(__ushort_as_half((unsigned short) (b[i / 2] >> 16 * (i & 1) & 0xffff))); }
// the bf16 pair of two levels, the low bytes of v's halves, less `bias`
__device__ __forceinline__ uint32_t level_pair(uint32_t lo, uint32_t hi, float bias) {
    const float a = __uint_as_float(0x4b000000u | lo) - (8388608.0f + bias), c = __uint_as_float(0x4b000000u | hi) - (8388608.0f + bias);
    return __float_as_uint(a) >> 16 | (__float_as_uint(c) & 0xffff0000u);
}

// Per type: n is the width of the row, u a chain, seg 16 bytes of it, j a group of the chain, i < 32 an even input of the
// group. at(): where seg is in the row, has(): whether the row has it.
template <bool HIGH> struct QK45 {   // Q4_K, Q5_K: d, dmin, 6-bit scales and minima, (the fifth bits,) the levels
    static constexpr int BYTES = HIGH ? 176 : 144, WORDS = BYTES / 4, L = HIGH ? 12 : 4;
    static constexpr uint32_t TYPE = HIGH ? TENSOR_Q5_K : TENSOR_Q4_K;
    static constexpr bool OFF = true;
    __host__ __device__ static constexpr size_t row(uint32_t n) { return (size_t) (n + 255) / 256 * BYTES; }
    __device__ __forceinline__ static size_t at(uint32_t, int u, int seg) { return (size_t) u * BYTES + seg * 16; }
    __device__ __forceinline__ static bool has(uint32_t, int, int) { return true; }
    __device__ __forceinline__ static qhead head(const uint32_t * b, int, int j) {
        const int k = 8 * (j & 3);
        const uint32_t t = b[3] >> k;
        const uint32_t sc = j < 4 ? b[1] >> k & 63 : (t & 15) | (b[1] >> k & 0xC0) >> 2, m = j < 4 ? b[2] >> k & 63 : (t >> 4 & 15) | (b[2] >> k & 0xC0) >> 2;
        const float s = __fmul_rn(half_at(b, 0), (float) sc);
        return { { s, s }, -__fmul_rn(half_at(b, 1), (float) m) };
    }
    __device__ __forceinline__ static uint32_t pair(const uint32_t * b, int j, int i) {
        const uint32_t v = b[L + j / 2 * 8 + i / 4] >> (i % 4 * 8 + 4 * (j & 1));
        uint32_t lo = v & 15, hi = v >> 8 & 15;
        if (HIGH) {
            const uint32_t h = b[4 + i / 4] >> (i % 4 * 8 + j);
            lo |= (h & 1) << 4;
            hi |= (h >> 8 & 1) << 4;
        }
        return level_pair(lo, hi, 0.0f);
    }
};

struct QK6 {   // Q6_K: the heads are one f16 a block, 8 to a copy
    static constexpr int WORDS = 4 + 52;
    static constexpr uint32_t TYPE = TENSOR_Q6_K;
    static constexpr bool OFF = false;
    __host__ __device__ static constexpr size_t row(uint32_t n) { return ((size_t) (n + 255) / 256 * 210 + 15) / 16 * 16; }
    __device__ __forceinline__ static size_t at(uint32_t n, int u, int seg) { return seg ? (size_t) u * 208 + (seg - 1) * 16 : (size_t) (n + 255) / 256 * 208 + u / 8 * 16; }
    __device__ __forceinline__ static bool has(uint32_t, int, int) { return true; }
    __device__ __forceinline__ static qhead head(const uint32_t * b, int u, int j) {
        const float d = half_at(b, u % 8);
        const uint32_t v = b[4 + 48 + j / 2] >> 16 * (j & 1);
        return { { __fmul_rn(d, (float) (signed char) (v & 0xff)), __fmul_rn(d, (float) (signed char) (v >> 8 & 0xff)) }, 0.0f };
    }
    __device__ __forceinline__ static uint32_t pair(const uint32_t * b, int j, int i) {
        const uint32_t v = b[4 + j / 4 * 16 + (j & 1) * 8 + i / 4] >> (i % 4 * 8 + (j & 2) * 2);
        const uint32_t h = b[4 + 32 + j / 4 * 8 + i / 4] >> (i % 4 * 8 + (j & 3) * 2);
        return level_pair((v & 15) | (h & 3) << 4, (v >> 8 & 15) | (h >> 8 & 3) << 4, 32.0f);
    }
};

struct Q80 {
    static constexpr int WORDS = 4 + 64;
    static constexpr uint32_t TYPE = TENSOR_Q8_0;
    static constexpr bool OFF = false;
    __host__ __device__ static constexpr size_t row(uint32_t n) { return ((size_t) n / 32 * 34 + 15) / 16 * 16; }
    __device__ __forceinline__ static size_t at(uint32_t n, int u, int seg) { return seg ? (size_t) u * 256 + (seg - 1) * 16 : (size_t) n + u * 16; }
    __device__ __forceinline__ static bool has(uint32_t n, int u, int seg) { return seg == 0 || (uint32_t) (u * 256 + (seg - 1) * 16) < n; }
    __device__ __forceinline__ static qhead head(const uint32_t * b, int, int j) { const float s = half_at(b, j); return { { s, s }, 0.0f }; }
    __device__ __forceinline__ static uint32_t pair(const uint32_t * b, int j, int i) {
        const uint32_t v = (b[4 + j * 8 + i / 4] ^ 0x80808080u) >> i % 4 * 8;
        return level_pair(v & 0xff, v >> 8 & 0xff, 128.0f);
    }
};

template <bool MIN> struct Q5 {   // Q5_0: d, the fifth bits; Q5_1: d, the offset, the fifth bits
    static constexpr int HEAD = MIN ? 8 : 6, H = HEAD * 2, WORDS = H + 32;
    static constexpr uint32_t TYPE = MIN ? TENSOR_Q5_1 : TENSOR_Q5_0;
    static constexpr bool OFF = MIN;
    __host__ __device__ static constexpr size_t row(uint32_t n) { return ((size_t) n / 32 * (16 + HEAD) + 15) / 16 * 16; }
    __device__ __forceinline__ static size_t at(uint32_t n, int u, int seg) {
        return seg < H / 4 ? (size_t) n / 2 + u * (H * 4) + seg * 16 : (size_t) u * 128 + (seg - H / 4) * 16;
    }
    __device__ __forceinline__ static bool has(uint32_t n, int u, int seg) {
        return seg < H / 4 ? (uint32_t) (u * (H * 4) + seg * 16) < n / 32 * HEAD : (uint32_t) (u * 128 + (seg - H / 4) * 16) < n / 2;
    }
    __device__ __forceinline__ static qhead head(const uint32_t * b, int, int j) {
        const float s = half_at(b, j * HEAD / 2);
        return { { s, s }, MIN ? half_at(b, j * HEAD / 2 + 1) : 0.0f };
    }
    __device__ __forceinline__ static uint32_t pair(const uint32_t * b, int j, int i) {
        const uint32_t v = b[H + j * 4 + i % 16 / 4] >> (i % 4 * 8 + i / 16 * 4);
        const int at = j * HEAD / 2 + (MIN ? 2 : 1) + i / 16;   // the half word of the fifth bits
        const uint32_t h = b[at / 2] >> (16 * (at & 1) + i % 16);
        return level_pair((v & 15) | (h & 1) << 4, (v >> 8 & 15) | (h >> 1 & 1) << 4, MIN ? 0.0f : 16.0f);
    }
};

using Q4K = QK45<false>;
using Q5K = QK45<true>;

// f(Q{}) for the struct of a block type
template <typename F> void with_quant(uint32_t type, F f) {
    switch (type) {
        case TENSOR_Q5_0: f(Q5<false>{}); break;
        case TENSOR_Q5_1: f(Q5<true>{}); break;
        case TENSOR_Q8_0: f(Q80{}); break;
        case TENSOR_Q4_K: f(Q4K{}); break;
        case TENSOR_Q5_K: f(Q5K{}); break;
        case TENSOR_Q6_K: f(QK6{}); break;
        default: require(false, "a weight type the kernels do not take");
    }
}

__device__ __forceinline__ float group_sum(const float * x) {
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; i++) { const float4 v = ((const float4 *) x)[i]; s = __fadd_rn(s, v.x); s = __fadd_rn(s, v.y); s = __fadd_rn(s, v.z); s = __fadd_rn(s, v.w); }
    return s;
}

// ---- one token: a block computes RG times 8 consecutive rows of N inputs. A unit is 8 rows x one chain; WARPS warps take
// the units in turns, each through a ring of ST units in shared memory.
template <typename Q, int N, int RG, int WARPS> struct qrows {
    static constexpr int NU = (N + 255) / 256, UN = RG * NU, PER = (UN + WARPS - 1) / WARPS, ST = PER > 2 ? 2 : PER;
    static constexpr int XG = 0, PART = (N / 32 + 3) / 4 * 4, XP = PART + UN * 8, WT = XP + PIECES * N / 2, SIZE = WT + WARPS * ST * 8 * Q::WORDS;   // words
    uint32_t * sm;
    const uint8_t * w[RG];   // the first row of each 8

    __device__ __forceinline__ void issue(int c) const {
        constexpr int SEG = Q::WORDS / 4, COPIES = 8 * SEG;
        const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, u = warp + c * WARPS;
        if (u < UN) {
            uint32_t * s = sm + WT + (warp * ST + c % ST) * 8 * Q::WORDS;
#pragma unroll
            for (int k = 0; k < (COPIES + 31) / 32; k++) {
                const int f = lane + 32 * k, r = f / SEG, seg = f % SEG;
                if (f < COPIES && Q::has(N, u % NU, seg)) cp_async16(s + r * Q::WORDS + seg * 4, w[u / NU] + r * Q::row(N) + Q::at(N, u % NU, seg));
            }
        }
        cp_commit();
    }
    // the weights do not need x
    __device__ __forceinline__ void start() const {
#pragma unroll
        for (int c = 0; c < ST; c++) issue(c);
    }
    // after start(); then row(g, r) is the sum of row r of w[g]
    __device__ __forceinline__ void run(const float * x) const {
        float * xg = (float *) sm;
        const uint32_t * xp = sm + XP;
        make_pieces(x, sm + XP, N);
        if (Q::OFF) for (int k = threadIdx.x; k < N / 32; k += blockDim.x) xg[k] = group_sum(x + k * 32);
        __syncthreads();
        const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, g = lane / 4, t = lane % 4;
        for (int n = 0; n < PER; n++) {
            cp_wait<ST - 1>();
            __syncwarp();
            const int u = warp + n * WARPS, chain = u % NU, nc = chain == NU - 1 ? (N - (NU - 1) * 256) / 64 : 4;
            if (u < UN) {
                const uint32_t * su = sm + WT + (warp * ST + n % ST) * 8 * Q::WORDS, * row = su + g * Q::WORDS;
                float out[2] = { 0.0f, 0.0f };
#pragma unroll
                for (int c = 0; c < 4; c++) {            // two groups, 64 inputs
                    if (c >= nc) break;
                    uint32_t a[4][PIECES][4] = {}, b[4][2];
                    float d[4][4];
                    if (g == 0)
#pragma unroll
                        for (int kb = 0; kb < 4; kb++)
#pragma unroll
                            for (int p = 0; p < PIECES; p++) {
                                const uint32_t * xv = xp + p * (N / 2) + chain * 128 + c * 32 + kb * 8 + t;
                                a[kb][p][0] = xv[0];
                                a[kb][p][2] = xv[4];
                            }
#pragma unroll
                    for (int kb = 0; kb < 4; kb++) {
                        const int j = c * 2 + kb / 2, i = kb % 2 * 16 + 2 * t;
                        b[kb][0] = Q::pair(row, j, i);
                        b[kb][1] = Q::pair(row, j, i + 8);
                        d[kb][0] = d[kb][1] = d[kb][2] = d[kb][3] = 0.0f;
                    }
#pragma unroll
                    for (int p = PIECES - 1; p >= 0; --p)
#pragma unroll
                        for (int kb = 0; kb < 4; kb++) mma_bf16(d[kb], a[kb][p], b[kb][0], b[kb][1]);
                    if (g == 0)
#pragma unroll
                        for (int h = 0; h < 2; h++)
#pragma unroll
                            for (int v = 0; v < 2; v++) {
                                const qhead q = Q::head(su + (2 * t + h) * Q::WORDS, chain, c * 2 + v);
                                out[h] = fmaf(q.s[0], d[2 * v][h], out[h]);
                                out[h] = fmaf(q.s[1], d[2 * v + 1][h], out[h]);
                                if (Q::OFF) out[h] = fmaf(q.o, xg[chain * 8 + 2 * c + v], out[h]);
                            }
                }
                if (g == 0) { float * part = (float *) sm + PART + u * 8; part[2 * t] = out[0]; part[2 * t + 1] = out[1]; }
            }
            __syncwarp();
            if (n + ST < PER) issue(n + ST);
            else cp_commit();
        }
        __syncthreads();
    }
    __device__ __forceinline__ float row(int g, int r) const {
        const float * part = (const float *) sm + PART + g * NU * 8 + r;
        float v = 0.0f;
#pragma unroll
        for (int c = 0; c < NU; c++) v = __fadd_rn(v, part[c * 8]);
        return v;
    }
};
// a warp a chain, up to 8 of them
__host__ __device__ constexpr int q_warps(int n) { return n > 2048 ? 9 : (n + 255) / 256; }

// y[k][o] = (r[o] +) x[k] . w[k][o] for the slots k = blockIdx.y, x[k] = x + k * x_stride (normed first with gamma);
// w[k] = matrix sel[k] of the stack w, or k without sel
struct q_step_args {
    const float *    x;
    uint32_t         x_stride, n_out;
    const float *    gamma;
    float            eps;
    const uint8_t *  w;
    const uint32_t * sel;
    float *          y;
    const float *    r;
};
template <typename Q, int N>
__global__ void __launch_bounds__(32 * q_warps(N)) k_q_step(q_step_args a) {
    extern __shared__ __align__(16) uint32_t sq[];
    using R = qrows<Q, N, 1, q_warps(N)>;
    const uint32_t k = blockIdx.y, r0 = blockIdx.x * 8;
    R q;
    q.sm = sq;
    if (a.sel) pdl_wait();   // else the weights do not depend on the kernel before
    q.w[0] = a.w + ((size_t) (a.sel ? a.sel[k] : k) * a.n_out + r0) * Q::row(N);
    q.start();
    if (!a.sel) pdl_wait();
    const float * x = a.x + (size_t) k * a.x_stride;
    if (a.gamma) {
        float * xs = (float *) sq + R::SIZE;
        if (threadIdx.x < 32) warp_norm(x, a.gamma, xs, N, a.eps);
        __syncthreads();
        x = xs;
    }
    q.run(x);
    for (uint32_t r = threadIdx.x; r < 8; r += blockDim.x) {
        const float v = q.row(0, r);
        a.y[(size_t) k * a.n_out + r0 + r] = a.r ? __fadd_rn(a.r[r0 + r], v) : v;
    }
}

// k_attn_in_step over the matrices mat[0 .. ] of 0 = q, 1 = k, 2 = v: the warps of a block take 16 rows, for q and k 8 rows
// and the 8 they rotate with
struct q_attn_args { const uint8_t * w[3]; uint32_t mat[3]; };
template <typename Q, typename T, int C>
__global__ void __launch_bounds__(32 * 2 * q_warps(C)) k_q_attn_in_step(const float * x, const float * gamma, float eps, q_attn_args a, const float2 * tab, float * q, T * k, T * v,
                                                                       uint32_t hd, uint32_t pos) {
    extern __shared__ __align__(16) uint32_t sq[];
    using R = qrows<Q, C, 2, 2 * q_warps(C)>;
    const uint32_t m = blockIdx.x / (C / 16), b = blockIdx.x % (C / 16), mat = a.mat[m], half = hd / 2;
    const uint32_t j0 = b % (hd / 16) * 8, r0 = mat == 2 ? b * 16 : b / (hd / 16) * hd + j0, up = mat == 2 ? 8 : half;
    R s;
    s.sm = sq;
    s.w[0] = a.w[m] + r0 * Q::row(C);
    s.w[1] = s.w[0] + up * Q::row(C);
    s.start();
    pdl_wait();
    float * xs = (float *) sq + R::SIZE;
    if (threadIdx.x < 32) warp_norm(x, gamma, xs, C, eps);
    __syncthreads();
    s.run(xs);
    if (threadIdx.x >= 8) return;
    const uint32_t r = threadIdx.x;
    const float x1 = s.row(0, r), x2 = s.row(1, r);
    if (mat == 2) { st1(v + r0 + r, x1); st1(v + r0 + up + r, x2); return; }
    const float2 cs = tab[(size_t) pos * half + j0 + r];
    const float y1 = __fsub_rn(__fmul_rn(x1, cs.x), __fmul_rn(x2, cs.y)), y2 = __fadd_rn(__fmul_rn(x2, cs.x), __fmul_rn(x1, cs.y));
    if (mat) { st1(k + r0 + r, y1); st1(k + r0 + half + r, y2); }
    else { q[r0 + r] = y1; q[r0 + half + r] = y2; }
}

// k_ffn_in_step for slots that share a type: A[k][o] = silu(x . wg[k][o]) * (x . wu[k][o]), w[k] = matrix sel[k], or run k of `rows` rows
template <typename Q, int N>
__global__ void __launch_bounds__(32 * 2 * q_warps(N)) k_q_ffn_in_step(const float * x, const uint8_t * wu, const uint8_t * wg, const uint32_t * sel, float * A, uint32_t rows) {
    extern __shared__ __align__(16) uint32_t sq[];
    const uint32_t k = blockIdx.y, r0 = blockIdx.x * 8;
    qrows<Q, N, 2, 2 * q_warps(N)> q;
    q.sm = sq;
    if (sel) pdl_wait();
    const size_t at = ((size_t) (sel ? sel[k] : k) * rows + r0) * Q::row(N);
    q.w[0] = wu + at;
    q.w[1] = wg + at;
    q.start();
    if (!sel) pdl_wait();
    q.run(x);
    if (threadIdx.x < 8) A[(size_t) k * rows + r0 + threadIdx.x] = swiglu(q.row(1, threadIdx.x), q.row(0, threadIdx.x));
}

// ---- prefill

// XG[t][g] = the sum of the 32 inputs of group g of row t; info[1] = rows in use
__global__ void k_group_sums(const float * X, float * XG, size_t total, uint32_t per_row, const uint32_t * info) {
    pdl_wait();
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total && !(info && i / per_row >= info[1])) XG[i] = group_sum(X + i * 32);
}

// k_mm over quantized weights: a group of 32 inputs a stage of x, a chain of 256 a stage of the weights
template <typename Q, int BM, int BN, int WM, int WN, int NSB>
__global__ void __launch_bounds__(WM * WN * 32) k_q_mm(const float * X, const float * XG, mm_mats a,
                                                      const float * R, uint32_t n, uint32_t n_in, uint32_t n_out, const uint32_t * tile, const uint32_t * info) {
    constexpr int NT = WM * WN * 32, BK = 32, LD = BK + 8, TM = BM / WM, TN = BN / WN, MI = TM / 16, NJ = TN / 8, A4 = BM * BK / 4 / NT;
    constexpr int SEG = Q::WORDS / 4, COPIES = BN * SEG;
    static_assert(A4 >= 1, "tile shape");
    extern __shared__ __align__(16) uint16_t smem_q[];
    uint16_t (*As)[BM][LD] = (uint16_t (*)[BM][LD]) smem_q;
    uint32_t (*Bs)[BN][Q::WORDS] = (uint32_t (*)[BN][Q::WORDS]) (smem_q + PIECES * BM * LD);
    if (tile) pdl_wait();   // else the weights do not depend on the kernel before
    if (info && blockIdx.y >= info[0]) return;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, wm = warp / WN, wn = warp % WN;
    const uint32_t m0 = blockIdx.y * BM, o0 = blockIdx.x * BN;
    const size_t row_bytes = Q::row(n_in);
    float * Y = a.y[blockIdx.z];
    const uint8_t * w = (const uint8_t *) a.w[blockIdx.z] + ((tile ? (size_t) tile[blockIdx.y] * n_out : 0) + o0) * row_bytes;
    const int ng = n_in / 32, nu = (n_in + 255) / 256;
    float acc[MI][NJ][4] = {}, sum[MI][NJ][4] = {};
    const auto issue = [&](int u) {
        if (u < nu)
#pragma unroll
            for (int k = 0; k < (COPIES + NT - 1) / NT; ++k) {
                const int f = tid + NT * k, r = f / SEG, s = f % SEG;
                if (f < COPIES && Q::has(n_in, u, s)) cp_async16(&Bs[u % NSB][r][s * 4], w + r * row_bytes + Q::at(n_in, u, s));
            }
        cp_commit();
    };
    float4 ra[A4];
    const auto gload = [&](int kt) {
#pragma unroll
        for (int j = 0; j < A4; ++j) {
            const int f = tid + NT * j, r = f / (BK / 4), c = f % (BK / 4);
            ra[j] = m0 + r < n ? *(const float4 *) (X + (size_t) (m0 + r) * n_in + kt * BK + c * 4) : make_float4(0, 0, 0, 0);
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
    for (int s = 0; s < NSB - 1; ++s) issue(s);
    if (!tile) pdl_wait();
    gload(0);
    for (int kt = 0; kt < ng; ++kt) {
        const int u = kt / 8, j8 = kt % 8;
        sstore();
        if (j8 == 0) cp_wait<NSB - 2>();
        __syncthreads();
        if (kt + 1 < ng) gload(kt + 1);
        if (j8 == 0) issue(u + NSB - 1);       // into the stage read during the chain before
        const uint32_t (*B)[Q::WORDS] = Bs[u % NSB];
        qhead q[NJ][2];
        float xo[MI][2];
#pragma unroll
        for (int j = 0; j < NJ; ++j)
#pragma unroll
            for (int c = 0; c < 2; ++c) q[j][c] = Q::head(B[wn * TN + j * 8 + 2 * (lane % 4) + c], u, j8);
        if (Q::OFF)
#pragma unroll
            for (int i = 0; i < MI; ++i)
#pragma unroll
                for (int h = 0; h < 2; ++h) { const uint32_t r = m0 + wm * TM + i * 16 + lane / 4 + h * 8; xo[i][h] = r < n ? XG[(size_t) r * ng + kt] : 0.0f; }
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            uint32_t b[NJ][2], a[MI][PIECES][4];
            float t[MI][NJ][4];
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                const uint32_t * row = B[wn * TN + j * 8 + lane / 4];
                b[j][0] = Q::pair(row, j8, kk * 16 + 2 * (lane % 4));
                b[j][1] = Q::pair(row, j8, kk * 16 + 2 * (lane % 4) + 8);
            }
#pragma unroll
            for (int i = 0; i < MI; ++i)
#pragma unroll
                for (int p = 0; p < PIECES; ++p) ldmatrix_x4(a[i][p], &As[p][wm * TM + i * 16 + lane % 16][kk * 16 + (lane / 16) * 8]);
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
                    for (int c = 0; c < 4; ++c) acc[i][j][c] = fmaf(q[j][c & 1].s[kk], t[i][j][c], acc[i][j][c]);
        }
        const bool last = j8 == 7 || kt == ng - 1;
        if (Q::OFF || last)
#pragma unroll
            for (int i = 0; i < MI; ++i)
#pragma unroll
                for (int j = 0; j < NJ; ++j)
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (Q::OFF) acc[i][j][c] = fmaf(q[j][c & 1].o, xo[i][c >> 1], acc[i][j][c]);
                        if (last) { sum[i][j][c] = __fadd_rn(sum[i][j][c], acc[i][j][c]); acc[i][j][c] = 0.0f; }
                    }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t r = m0 + wm * TM + i * 16 + lane / 4 + h * 8;
            if (r >= n) continue;
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                const uint32_t o = o0 + wn * TN + j * 8 + (lane % 4) * 2;
                float2 v = make_float2(sum[i][j][2 * h], sum[i][j][2 * h + 1]);
                if (R) { const float2 s = *(const float2 *) (R + (size_t) r * n_out + o); v.x = __fadd_rn(s.x, v.x); v.y = __fadd_rn(s.y, v.y); }
                *(float2 *) (Y + (size_t) r * n_out + o) = v;
            }
        }
}

// the token rows of k_embed, which leaves them out
template <typename Q>
__global__ void __launch_bounds__(256) k_q_embed(const uint2 * slots, const uint8_t * tok, float * y, uint32_t c) {
    extern __shared__ __align__(16) uint32_t sq[];
    constexpr int SEG = Q::WORDS / 4;
    pdl_wait();
    const uint2 s = slots[blockIdx.x];
    if (s.x != SLOT_TOKEN) return;
    const uint8_t * row = tok + s.y * Q::row(c);
    const int nu = (c + 255) / 256;
    for (int f = threadIdx.x; f < nu * SEG; f += blockDim.x)
        if (Q::has(c, f / SEG, f % SEG)) ((uint4 *) sq)[f] = *(const uint4 *) (row + Q::at(c, f / SEG, f % SEG));
    __syncthreads();
    for (uint32_t i = threadIdx.x * 2; i < c; i += blockDim.x * 2) {
        const uint32_t * b = sq + i / 256 * Q::WORDS;
        const int j = i % 256 / 32;
        const qhead q = Q::head(b, i / 256, j);
        const uint32_t v = Q::pair(b, j, i % 32);
        const float sc = q.s[i % 32 / 16], a0 = bf_lo(v), a1 = bf_hi(v);
        *(float2 *) (y + (size_t) blockIdx.x * c + i) = Q::OFF ? make_float2(fmaf(a0, sc, q.o), fmaf(a1, sc, q.o)) : make_float2(__fmul_rn(a0, sc), __fmul_rn(a1, sc));
    }
}

// ---- launches

constexpr int Q_SMEM_MAX = 96 * 1024;

template <typename... P> void allow_smem(void (*k)(P...)) { CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, Q_SMEM_MAX)); }

template <typename Q, int N> void launch_q_step_n(gpu * g, const q_step_args & a, uint32_t slots) {
    using R = qrows<Q, N, 1, q_warps(N)>;
    static_assert((R::SIZE + (N <= 2048 ? N : 0)) * 4 <= Q_SMEM_MAX, "shared memory");
    static bool attr = false;
    if (!attr) { allow_smem(k_q_step<Q, N>); attr = true; }
    pdl_launch(g, k_q_step<Q, N>, dim3(a.n_out / 8, slots), dim3(32 * q_warps(N)), (R::SIZE + (a.gamma ? N : 0)) * 4, a);
    CUDA_LAUNCHED();
}
template <typename Q> void launch_q_step(gpu * g, const q_step_args & a, uint32_t n_in, uint32_t slots) {
    require(a.n_out % 8 == 0 && (!a.gamma || n_in <= 2048), "a matrix shape the step kernels do not take");
    switch (n_in) {   // the widths of the family
        case 896:  launch_q_step_n<Q, 896>(g, a, slots); break;
        case 1280: launch_q_step_n<Q, 1280>(g, a, slots); break;
        case 1792: launch_q_step_n<Q, 1792>(g, a, slots); break;
        case 6848: launch_q_step_n<Q, 6848>(g, a, slots); break;
        default: require(false, "a row width the step kernels do not take");
    }
}

template <typename Q, typename T>
void launch_q_attn_in(gpu * g, const float * x, const float * gamma, float eps, const q_attn_args & a, uint32_t mats, const float2 * tab, float * q, T * k, T * v, uint32_t c, uint32_t hd, uint32_t pos) {
    require(c == 1280, "a row width the step kernels do not take");
    using R = qrows<Q, 1280, 2, 10>;
    static_assert((R::SIZE + 1280) * 4 <= Q_SMEM_MAX, "shared memory");
    static bool attr = false;
    if (!attr) { allow_smem(k_q_attn_in_step<Q, T, 1280>); attr = true; }
    pdl_launch(g, k_q_attn_in_step<Q, T, 1280>, dim3(mats * (c / 16)), dim3(320), (R::SIZE + 1280) * 4, x, gamma, eps, a, tab, q, k, v, hd, pos);
    CUDA_LAUNCHED();
}

template <typename Q> void launch_q_ffn_in(gpu * g, const float * x, const uint8_t * wu, const uint8_t * wg, const uint32_t * sel, float * a, uint32_t n_in, uint32_t rows, uint32_t slots) {
    require(n_in == 1280 && rows % 8 == 0, "a feed-forward shape the step kernels do not take");
    static bool attr = false;
    if (!attr) { allow_smem(k_q_ffn_in_step<Q, 1280>); attr = true; }
    pdl_launch(g, k_q_ffn_in_step<Q, 1280>, dim3(rows / 8, slots), dim3(320), (size_t) qrows<Q, 1280, 2, 10>::SIZE * 4, x, wu, wg, sel, a, rows);
    CUDA_LAUNCHED();
}

template <typename Q, int BM, int BN, int WM, int WN, int NSB>
void launch_q_mm(gpu * g, const float * x, const float * xg, const mm_mats & a, uint32_t mats, const float * r, uint32_t n, uint32_t n_in, uint32_t n_out, const uint32_t * tile, const uint32_t * info) {
    require(n_in % 32 == 0 && n_out % BN == 0, "a matrix shape the kernels do not take");
    constexpr size_t smem = (size_t) PIECES * BM * 40 * 2 + (size_t) NSB * BN * Q::WORDS * 4;
    static_assert(smem <= Q_SMEM_MAX, "shared memory");
    static bool attr = false;
    if (!attr) { allow_smem(k_q_mm<Q, BM, BN, WM, WN, NSB>); attr = true; }
    pdl_launch(g, k_q_mm<Q, BM, BN, WM, WN, NSB>, dim3(n_out / BN, (n + BM - 1) / BM, mats), dim3(WM * WN * 32), smem, x, xg, a, r, n, n_in, n_out, tile, info);
    CUDA_LAUNCHED();
}

template <typename Q> void launch_q_embed(gpu * g, const uint2 * slots, const uint8_t * tok, float * y, uint32_t n, uint32_t c) {
    pdl_launch(g, k_q_embed<Q>, dim3(n), dim3(256), (size_t) (c + 255) / 256 * Q::WORDS * 4, slots, tok, y, c);
    CUDA_LAUNCHED();
}
