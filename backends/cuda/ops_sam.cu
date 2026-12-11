// The ops of ops_sam.h on CUDA. The attention is attn.cuh; the rest moves data, but rel_pos, a dot product per
// value in column order.
#include "attn.cuh"
#include "ops_sam.h"

namespace eng {

namespace {

void require(bool ok, const char * what) {
    if (!ok) { fprintf(stderr, "%s\n", what); abort(); }
}

unsigned blocks(size_t total, unsigned per) { return (unsigned) ((total + per - 1) / per); }

// i counts the values of y: (image, position, column = (channel, ky, kx))
__global__ void k_conv_patches(const float * X, float * Y, uint32_t c, uint32_t side, uint32_t k, uint32_t stride, uint32_t pad, uint32_t so, bool chw, size_t total) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint32_t kk = k * k, ncol = c * kk, col = (uint32_t) (i % ncol);
    const size_t rest = i / ncol;
    const uint32_t pos = (uint32_t) (rest % ((size_t) so * so)), img = (uint32_t) (rest / ((size_t) so * so));
    const uint32_t ch = col / kk, ky = col % kk / k, kx = col % k;
    // unsigned: a position above or left of the image wraps to beyond side
    const uint32_t y = (pos / so) * stride + ky - pad, x = (pos % so) * stride + kx - pad;
    float v = 0.0f;
    if (y < side && x < side) v = X[chw ? (((size_t) img * c + ch) * side + y) * side + x : (((size_t) img * side + y) * side + x) * c + ch];
    Y[i] = v;
}

// i counts float4 of y [m][nw * nw * win * win][c]
__global__ void k_window_partition(const float4 * X, float4 * Y, uint32_t c4, uint32_t side, uint32_t win, uint32_t nw, size_t total) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint32_t col = (uint32_t) (i % c4), per = nw * nw * win * win;
    const size_t tok = i / c4;
    const uint32_t img = (uint32_t) (tok / per), t = (uint32_t) (tok % per);
    const uint32_t b = t / (win * win), p = t % (win * win);
    const uint32_t y = (b / nw) * win + p / win, x = (b % nw) * win + p % win;
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (y < side && x < side) v = X[(((size_t) img * side + y) * side + x) * c4 + col];
    Y[i] = v;
}

// i counts float4 of y [m][side * side][c]
__global__ void k_window_unpartition_add(const float4 * X, const float4 * bias, const float4 * R, float4 * Y, uint32_t c4, uint32_t side, uint32_t win, uint32_t nw,
                                         size_t total) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint32_t col = (uint32_t) (i % c4);
    const size_t tok = i / c4;
    const uint32_t img = (uint32_t) (tok / ((size_t) side * side)), t = (uint32_t) (tok % ((size_t) side * side));
    const uint32_t y = t / side, x = t % side;
    const uint32_t src = ((y / win) * nw + x / win) * win * win + (y % win) * win + x % win;
    const float4 a = X[((size_t) img * nw * nw * win * win + src) * c4 + col], b = bias[col], r = R[i];
    Y[i] = make_float4(r.x + (a.x + b.x), r.y + (a.y + b.y), r.z + (a.z + b.z), r.w + (a.w + b.w));
}

// i counts float4 of one of q, k, v: (window, token, head, 16 of 64)
__global__ void k_qkv_split(const float4 * X, const float4 * bias, float4 * Q, float4 * K, float4 * V, uint32_t n, uint32_t heads, size_t total) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint32_t c4 = heads * 16, col = (uint32_t) (i % c4);
    const size_t row = i / c4;
    const size_t src = row * 3 * c4 + col;
    const size_t dst = (((row / n) * heads + col / 16) * n + row % n) * 16 + col % 16;
    const float4 x = X[src], y = X[src + c4], w = X[src + 2 * c4], bq = bias[col], bk = bias[col + c4], bv = bias[col + 2 * c4];
    Q[dst] = make_float4(x.x + bq.x, x.y + bq.y, x.z + bq.z, x.w + bq.w);
    K[dst] = make_float4(y.x + bk.x, y.y + bk.y, y.z + bk.z, y.w + bk.w);
    V[dst] = make_float4(w.x + bv.x, w.y + bv.y, w.z + bv.z, w.w + bv.w);
}

// A block takes 32 queries of a (window, head), 8 threads a query: the thread holds the query and computes
// rel_h[j] for j = its lane of 8, + 8, ..., each a dot product over the 64 columns in order, then rel_w the same.
// The table of the pass sits in shared memory, rows 68 floats apart so that 8 rows read at once hit distinct banks.
constexpr int REL_Q = 32, REL_LD = 68;

__global__ void __launch_bounds__(256) k_rel_pos(const float * Q, const float * TH, const float * TW, float * RH, float * RW, uint32_t side, uint32_t heads) {
    __shared__ __align__(16) float tab[159 * REL_LD];   // tables of up to 159 rows (grids of 80), 43 KB
    const uint32_t n = side * side, rows = 2 * side - 1, row = (blockIdx.z * heads + blockIdx.y) * n;
    const uint32_t ql = threadIdx.x / 8, jl = threadIdx.x % 8, q = min(blockIdx.x * REL_Q + ql, n - 1);
    const bool live = blockIdx.x * REL_Q + ql < n;
    float4 x[16];
    #pragma unroll
    for (int c = 0; c < 16; ++c) x[c] = __ldg((const float4 *) (Q + (size_t) (row + q) * 64) + c);
    for (int pass = 0; pass < 2; ++pass) {
        const float * T = pass ? TW : TH;
        float * R = pass ? RW : RH;
        if (pass) __syncthreads();
        for (uint32_t i = threadIdx.x; i < rows * 16; i += blockDim.x) *(float4 *) &tab[(i / 16) * REL_LD + (i % 16) * 4] = __ldg((const float4 *) T + i);
        __syncthreads();
        const uint32_t at = (pass ? q % side : q / side) + side - 1;
        for (uint32_t j = jl; j < side; j += 8) {
            const float * t = tab + (at - j) * REL_LD;
            float s = 0.0f;
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                const float4 a = *(const float4 *) (t + 4 * c);
                s = fmaf(x[c].x, a.x, s); s = fmaf(x[c].y, a.y, s); s = fmaf(x[c].z, a.z, s); s = fmaf(x[c].w, a.w, s);
            }
            if (live) R[(size_t) (row + q) * side + j] = s;
        }
    }
}

} // namespace

void op_conv_patches(gpu * g, gbuf x, gbuf y, uint32_t m, uint32_t c, uint32_t side, uint32_t k, uint32_t stride, uint32_t pad, bool chw) {
    const uint32_t so = (side + 2 * pad - k) / stride + 1;
    const size_t total = (size_t) m * so * so * c * k * k;
    k_conv_patches<<<blocks(total, 256), 256, 0, cuda_stream(g)>>>(cuda_ptr(g, x), cuda_ptr(g, y), c, side, k, stride, pad, so, chw, total);
    CUDA_LAUNCHED();
}

void op_window_partition(gpu * g, gbuf x, gbuf y, uint32_t m, uint32_t side, uint32_t win, uint32_t c) {
    const uint32_t nw = (side + win - 1) / win;
    const size_t total = (size_t) m * nw * nw * win * win * (c / 4);
    k_window_partition<<<blocks(total, 256), 256, 0, cuda_stream(g)>>>(cuda_ptr<float4>(g, x), cuda_ptr<float4>(g, y), c / 4, side, win, nw, total);
    CUDA_LAUNCHED();
}

void op_window_unpartition_add(gpu * g, gbuf x, gweight bias, gbuf r, gbuf y, uint32_t m, uint32_t side, uint32_t win, uint32_t c) {
    require(bias.type == TENSOR_F32, "op_window_unpartition_add: the bias must be f32");
    const uint32_t nw = (side + win - 1) / win;
    const size_t total = (size_t) m * side * side * (c / 4);
    k_window_unpartition_add<<<blocks(total, 256), 256, 0, cuda_stream(g)>>>(cuda_ptr<float4>(g, x), cuda_ptr<float4>(g, bias.b), cuda_ptr<float4>(g, r),
                                                                            cuda_ptr<float4>(g, y), c / 4, side, win, nw, total);
    CUDA_LAUNCHED();
}

void op_sam_qkv_split(gpu * g, gbuf x, gweight bias, gbuf q, gbuf k, gbuf v, uint32_t n_win, uint32_t n, uint32_t heads) {
    require(bias.type == TENSOR_F32, "op_sam_qkv_split: the bias must be f32");
    const size_t total = (size_t) n_win * n * heads * 16;
    k_qkv_split<<<blocks(total, 256), 256, 0, cuda_stream(g)>>>(cuda_ptr<float4>(g, x), cuda_ptr<float4>(g, bias.b), cuda_ptr<float4>(g, q), cuda_ptr<float4>(g, k),
                                                               cuda_ptr<float4>(g, v), n, heads, total);
    CUDA_LAUNCHED();
}

void op_sam_rel_pos(gpu * g, gbuf q, gweight tab_h, gweight tab_w, gbuf rel_h, gbuf rel_w, uint32_t n_win, uint32_t side, uint32_t heads) {
    require(tab_h.type == TENSOR_F32 && tab_w.type == TENSOR_F32 && side >= 5 && side <= 80, "op_sam_rel_pos: f32 tables and 5 <= side <= 80 only");
    const dim3 grid((side * side + REL_Q - 1) / REL_Q, heads, n_win);
    k_rel_pos<<<grid, REL_Q * 8, 0, cuda_stream(g)>>>(cuda_ptr(g, q), cuda_ptr(g, tab_h.b), cuda_ptr(g, tab_w.b), cuda_ptr(g, rel_h), cuda_ptr(g, rel_w), side, heads);
    CUDA_LAUNCHED();
}

void op_sam_attn(gpu * g, gbuf q, gbuf k, gbuf v, gbuf rel_h, gbuf rel_w, gbuf row_max, gbuf y, uint32_t n_win, uint32_t side, uint32_t heads, float scale) {
    (void) row_max;   // the softmax is online here
    require(side >= 4, "op_sam_attn: side >= 4 only");
    const uint32_t n = side * side;
    attn_args a = {};
    a.q = cuda_ptr(g, q); a.k = cuda_ptr(g, k); a.v = cuda_ptr(g, v); a.y = cuda_ptr(g, y);
    a.zs = (uint64_t) heads * n * 64; a.hs = (uint64_t) n * 64; a.ld = 64;
    a.ys = (uint64_t) n * heads * 64; a.yhs = 64; a.ldy = heads * 64;
    a.n = n; a.heads = heads; a.scale = scale;
    a.rel_h = cuda_ptr(g, rel_h); a.rel_w = cuda_ptr(g, rel_w); a.side = side;
    attn_launch(g, a, n_win);
}

} // namespace eng
