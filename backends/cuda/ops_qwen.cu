// The ops of ops_qwen.h on CUDA; the attention is attn.cuh.
#include "attn.cuh"
#include "ops_qwen.h"

#include <algorithm>

namespace eng {

namespace {

// one block per row: thread p takes the pairs p, p + blockDim.x, ... of the row's heads
__global__ void k_qwen_rope(const float2 * tab, const float * bias, float * X, uint32_t c, uint32_t n) {
    float * x = X + (size_t) blockIdx.x * c;
    const float2 * t = tab + (size_t) (blockIdx.x % n) * 32;
    for (uint32_t p = threadIdx.x; p < c / 2; p += blockDim.x) {
        const uint32_t j = p % 32, i = p / 32 * 64 + j;
        const float2 cs = t[j];
        const float x1 = __fadd_rn(x[i], bias[i]), x2 = __fadd_rn(x[i + 32], bias[i + 32]);
        x[i] = __fsub_rn(__fmul_rn(x1, cs.x), __fmul_rn(x2, cs.y));
        x[i + 32] = __fadd_rn(__fmul_rn(x2, cs.x), __fmul_rn(x1, cs.y));
    }
}

__device__ __forceinline__ float swiglu(float g, float u) { return __fmul_rn(__fdiv_rn(g, __fadd_rn(1.0f, expf(-g))), u); }

__global__ void k_qwen_swiglu(const float4 * G, const float4 * U, float4 * Y, size_t total4) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total4) return;
    const float4 g = G[i], u = U[i];
    Y[i] = make_float4(swiglu(g.x, u.x), swiglu(g.y, u.y), swiglu(g.z, u.z), swiglu(g.w, u.w));
}

} // namespace

void op_qwen_rope(gpu * g, gbuf x, gweight bias, gbuf tab, uint32_t m, uint32_t n, uint32_t heads) {
    if (bias.type != TENSOR_F32) { fprintf(stderr, "op_qwen_rope: the bias must be f32\n"); abort(); }
    k_qwen_rope<<<m * n, std::min(heads * 32, 256u), 0, cuda_stream(g)>>>(cuda_ptr<float2>(g, tab), cuda_ptr(g, bias.b), cuda_ptr(g, x), heads * 64, n);
    CUDA_LAUNCHED();
}

void op_qwen_attn(gpu * g, gbuf q, gbuf k, gbuf v, gbuf y, uint32_t m, uint32_t n, uint32_t heads, uint32_t kv_heads) {
    if (n % 16 || heads % kv_heads) { fprintf(stderr, "op_qwen_attn: a shape the kernel does not take\n"); abort(); }
    const uint32_t c = heads * 64, ck = kv_heads * 64;
    attn_args a = {};
    a.q = cuda_ptr(g, q); a.k = cuda_ptr(g, k); a.v = cuda_ptr(g, v); a.y = cuda_ptr(g, y);
    a.zs = (uint64_t) n * c; a.hs = 64; a.ld = c;
    a.ys = (uint64_t) n * c; a.yhs = 64; a.ldy = c;
    a.kzs = (uint64_t) n * ck; a.kld = ck; a.kdiv = heads / kv_heads; a.half = n / 2;
    a.n = n; a.heads = heads; a.scale = 0.125f;
    attn_launch_grouped(g, a, m);
}

void op_qwen_swiglu(gpu * g, gbuf gate, gbuf up, gbuf y, uint32_t n, uint32_t c) {
    const size_t total4 = (size_t) n * c / 4;
    k_qwen_swiglu<<<(unsigned) ((total4 + 255) / 256), 256, 0, cuda_stream(g)>>>(cuda_ptr<float4>(g, gate), cuda_ptr<float4>(g, up), cuda_ptr<float4>(g, y), total4);
    CUDA_LAUNCHED();
}

} // namespace eng
