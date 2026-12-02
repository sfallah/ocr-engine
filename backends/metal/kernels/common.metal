#include <metal_stdlib>
#ifdef __HAVE_TENSOR__
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

// Shared kernels of the reference regime: weights as stored, f32 activations and accumulation, every
// reduction in an order that depends only on the shape.

struct GemmArgs { uint n_in; uint n_out; };

// Y[tok][out] = X[tok][in] W^T. One simdgroup computes TT * 8 tokens x OT * 8 outputs; the weights are loaded
// as matrices straight from the model file and widened in the matrix unit. Every output is the same sum in the
// same order whatever the tile shape, so the two shapes below give the same bits; 16 x 32 needs fewer loads
// per product and is the fast one, 8 x 64 takes a last odd block of 8 rows.
#define GEMM(NAME, WT, MT, TT, OT) \
kernel void NAME(constant GemmArgs & a [[buffer(0)]], device const float * X [[buffer(1)]], device const WT * W [[buffer(2)]], \
                 device float * Y [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]]) { \
    const uint t0 = tg.x * 8 * TT, o0 = tg.y * 8 * OT; \
    device const float * x = X + (ulong) t0 * a.n_in; \
    device const WT * w = W + (ulong) o0 * a.n_in; \
    simdgroup_float8x8 mc[TT * OT]; \
    for (uint j = 0; j < TT * OT; ++j) mc[j] = make_filled_simdgroup_matrix<float, 8>(0.0f); \
    for (uint i = 0; i < a.n_in; i += 8) { \
        simdgroup_float8x8 mx[TT]; \
        for (uint t = 0; t < TT; ++t) simdgroup_load(mx[t], x + (ulong) t * 8 * a.n_in + i, a.n_in); \
        for (uint j = 0; j < OT; ++j) { \
            MT mw; \
            simdgroup_load(mw, w + (ulong) j * 8 * a.n_in + i, a.n_in, 0, true); \
            for (uint t = 0; t < TT; ++t) simdgroup_multiply_accumulate(mc[t * OT + j], mx[t], mw, mc[t * OT + j]); \
        } \
    } \
    device float * y = Y + (ulong) t0 * a.n_out + o0; \
    for (uint t = 0; t < TT; ++t) for (uint j = 0; j < OT; ++j) simdgroup_store(mc[t * OT + j], y + (ulong) t * 8 * a.n_out + 8 * j, a.n_out); \
}

#ifdef __HAVE_TENSOR__
// Metal 4: the same 16 x 32 tile through the tensor matmul in exact mode, which gives the same bits and is faster
#define GEMM_TENSOR(NAME, WT) \
kernel void NAME(constant GemmArgs & a [[buffer(0)]], device const float * X [[buffer(1)]], device const WT * W [[buffer(2)]], \
                 device float * Y [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]]) { \
    const int k = a.n_in; \
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(16, 32, static_cast<int>(dynamic_extent), false, true, false), execution_simdgroups<1>> op; \
    auto tx = tensor((device float *) X + (ulong) tg.x * 16 * a.n_in, dextents<int32_t, 2>(k, 16), array<int, 2>({ 1, k })); \
    auto tw = tensor((device WT *) W + (ulong) tg.y * 32 * a.n_in, dextents<int32_t, 2>(k, 32), array<int, 2>({ 1, k })); \
    auto ty = op.get_destination_cooperative_tensor<decltype(tx), decltype(tw), float>(); \
    op.run(tx, tw, ty); \
    ty.store(tensor(Y + (ulong) tg.x * 16 * a.n_out + tg.y * 32, dextents<int32_t, 2>(32, 16), array<int, 2>({ 1, (int) a.n_out }))); \
}
GEMM_TENSOR(gemm_bf16, bfloat)
GEMM_TENSOR(gemm_f32, float)
#else
GEMM(gemm_bf16, bfloat, simdgroup_bfloat8x8, 2, 4)
GEMM(gemm_f32, float, simdgroup_float8x8, 2, 4)
#endif
GEMM(gemm_bf16_tail, bfloat, simdgroup_bfloat8x8, 1, 8)
GEMM(gemm_f32_tail, float, simdgroup_float8x8, 1, 8)

struct NormArgs { uint c; float eps; };

// one simdgroup per row, biased variance
kernel void layernorm(constant NormArgs & a [[buffer(0)]], device const float * X [[buffer(1)]], device const float * G [[buffer(2)]],
                      device const float * B [[buffer(3)]], device float * Y [[buffer(4)]],
                      uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]]) {
    const uint per = a.c / 32, o = ti * per;
    device const float * x = X + (ulong) tg.x * a.c + o;
    device float * y = Y + (ulong) tg.x * a.c + o;
    float s = 0;
    for (uint i = 0; i < per; ++i) s += x[i];
    const float mean = simd_sum(s) / a.c;
    float v = 0;
    for (uint i = 0; i < per; ++i) { const float t = x[i] - mean; v += t * t; }
    const float inv = 1.0f / sqrt(simd_sum(v) / a.c + a.eps);
    for (uint i = 0; i < per; ++i) y[i] = (x[i] - mean) * inv * G[o + i] + B[o + i];
}

kernel void rmsnorm(constant NormArgs & a [[buffer(0)]], device const float * X [[buffer(1)]], device const float * G [[buffer(2)]],
                    device float * Y [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]]) {
    const uint per = a.c / 32, o = ti * per;
    device const float * x = X + (ulong) tg.x * a.c + o;
    device float * y = Y + (ulong) tg.x * a.c + o;
    float s = 0;
    for (uint i = 0; i < per; ++i) s += x[i] * x[i];
    const float inv = 1.0f / sqrt(simd_sum(s) / a.c + a.eps);
    for (uint i = 0; i < per; ++i) y[i] = x[i] * inv * G[o + i];
}

// erf, Abramowitz-Stegun 7.1.26, |err| <= 1.5e-7
static inline float4 erf4(float4 x) {
    const float4 ax = fabs(x);
    const float4 t = 1.0f / (1.0f + 0.3275911f * ax);
    const float4 y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(-ax * ax);
    return sign(x) * y;
}

struct EwArgs { uint c4; uint has_bias; uint act; };

static inline float4 activate(float4 x, uint act) {
    switch (act) {
        case 1: return 0.5f * x * (1.0f + erf4(x * 0.70710678118654752440f));
        case 2: return x / (1.0f + exp(-1.702f * x));
        case 3: return x / (1.0f + exp(-x));
        default: return x;
    }
}

// y = act(x + bias); gid.x counts float4 of the row
kernel void bias_act(constant EwArgs & a [[buffer(0)]], device const float4 * X [[buffer(1)]], device const float4 * bias [[buffer(2)]],
                     device float4 * Y [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
    const ulong i = (ulong) gid.y * a.c4 + gid.x;
    float4 x = X[i];
    if (a.has_bias) x += bias[gid.x];
    Y[i] = activate(x, a.act);
}

// y = r + (x + bias)
kernel void bias_add(constant EwArgs & a [[buffer(0)]], device const float4 * X [[buffer(1)]], device const float4 * bias [[buffer(2)]],
                     device const float4 * R [[buffer(3)]], device float4 * Y [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    const ulong i = (ulong) gid.y * a.c4 + gid.x;
    float4 x = X[i];
    if (a.has_bias) x += bias[gid.x];
    Y[i] = R[i] + x;
}
