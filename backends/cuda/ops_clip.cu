// The ops of ops_clip.h on CUDA; the attention is attn.cuh.
#include "attn.cuh"
#include "ops_clip.h"

namespace eng {

namespace {

unsigned blocks(size_t total, unsigned per) { return (unsigned) ((total + per - 1) / per); }

// i counts float4 of the n + 1 rows of every image
__global__ void k_clip_embed(const float4 * X, const float4 * cls, const float4 * pos, float4 * Y, uint32_t c4, uint32_t n, uint32_t stride, size_t total) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint32_t col = (uint32_t) (i % c4);
    const size_t tok = i / c4;
    const uint32_t img = (uint32_t) (tok / (n + 1)), r = (uint32_t) (tok % (n + 1));
    const float4 x = r ? X[((size_t) img * n + r - 1) * c4 + col] : cls[col], p = pos[(size_t) r * c4 + col];
    Y[((size_t) img * stride + r) * c4 + col] = make_float4(x.x + p.x, x.y + p.y, x.z + p.z, x.w + p.w);
}

// i counts float4 of y [m * n][ca + cb]
__global__ void k_clip_concat(const float4 * A, const float4 * B, float4 * Y, uint32_t ca4, uint32_t cb4, uint32_t n, uint32_t stride, size_t total) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint32_t c4 = ca4 + cb4, col = (uint32_t) (i % c4);
    const size_t row = i / c4;
    const uint32_t img = (uint32_t) (row / n), r = (uint32_t) (row % n);
    Y[i] = col < ca4 ? A[((size_t) img * stride + r) * ca4 + col] : B[row * cb4 + col - ca4];
}

} // namespace

void op_clip_embed(gpu * g, gbuf x, gweight class_embd, gweight pos, gbuf y, uint32_t m, uint32_t n, uint32_t c) {
    if (class_embd.type != TENSOR_F32 || pos.type != TENSOR_F32) { fprintf(stderr, "op_clip_embed: the tables must be f32\n"); abort(); }
    const size_t total = (size_t) m * (n + 1) * (c / 4);
    k_clip_embed<<<blocks(total, 256), 256, 0, cuda_stream(g)>>>(cuda_ptr<float4>(g, x), cuda_ptr<float4>(g, class_embd.b), cuda_ptr<float4>(g, pos.b), cuda_ptr<float4>(g, y),
                                                                c / 4, n, (uint32_t) rows8(n + 1), total);
    CUDA_LAUNCHED();
}

void op_clip_attn(gpu * g, gbuf qkv, gbuf y, uint32_t m, uint32_t n, uint32_t heads) {
    const uint32_t c = heads * 64;
    const float * base = cuda_ptr(g, qkv);
    attn_args a = {};
    a.q = base; a.k = base + c; a.v = base + 2 * c; a.y = cuda_ptr(g, y);
    a.zs = rows8(n) * 3 * c; a.hs = 64; a.ld = 3 * c;
    a.ys = rows8(n) * c; a.yhs = 64; a.ldy = c;
    a.n = n; a.heads = heads; a.scale = 0.125f;
    attn_launch(g, a, m);
}

void op_clip_concat(gpu * g, gbuf a, gbuf b, gbuf y, uint32_t m, uint32_t n, uint32_t stride, uint32_t ca, uint32_t cb) {
    const size_t total = (size_t) m * n * ((ca + cb) / 4);
    k_clip_concat<<<blocks(total, 256), 256, 0, cuda_stream(g)>>>(cuda_ptr<float4>(g, a), cuda_ptr<float4>(g, b), cuda_ptr<float4>(g, y), ca / 4, cb / 4, n, stride, total);
    CUDA_LAUNCHED();
}

} // namespace eng
