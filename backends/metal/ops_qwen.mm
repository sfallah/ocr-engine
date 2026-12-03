// The ops of ops_qwen.h, kernels/qwen.metal
#include "metal_ctx.h"
#include "ops_qwen.h"

namespace eng {

struct QwenRopeArgs { uint32_t c, n; };
struct QwenAttnArgs { uint32_t n, heads, kv_heads; };
struct QwenSwigluArgs { uint32_t c4; };

void op_qwen_rope(gpu * g, gbuf x, gweight bias, gbuf tab, uint32_t m, uint32_t n, uint32_t heads) {
    if (bias.type != TENSOR_F32) { NSLog(@"op_qwen_rope: the bias must be f32"); abort(); }
    id<MTLComputeCommandEncoder> e = metal_encoder(g);
    const QwenRopeArgs a = { heads * 64, n };
    [e setBytes:&a length:sizeof a atIndex:0];
    metal_bind(e, g, tab, 1); metal_bind(e, g, bias.b, 2); metal_bind(e, g, x, 3);
    metal_grid(e, metal_pipeline(g, "qwen.metal", "rope"), heads * 32, m * n);
}

void op_qwen_attn(gpu * g, gbuf q, gbuf k, gbuf v, gbuf y, uint32_t m, uint32_t n, uint32_t heads, uint32_t kv_heads) {
    const NSUInteger scores = 8 * (NSUInteger) n * sizeof(float);   // of one simdgroup: 8 queries against all keys
    if (n % 16 || heads % kv_heads) { NSLog(@"op_qwen_attn: a shape the kernel does not take"); abort(); }
    if (scores > g->dev.maxThreadgroupMemoryLength) { NSLog(@"op_qwen_attn: the scores of %u tokens do not fit the threadgroup memory", n); abort(); }
    id<MTLComputeCommandEncoder> e = metal_encoder(g);
    const QwenAttnArgs a = { n, heads, kv_heads };
    [e setBytes:&a length:sizeof a atIndex:0];
    metal_bind(e, g, q, 1); metal_bind(e, g, k, 2); metal_bind(e, g, v, 3); metal_bind(e, g, y, 4);
    [e setThreadgroupMemoryLength:scores atIndex:0];
    metal_groups(e, metal_pipeline(g, "qwen.metal", "attn"), n / 8, heads, m);
}

void op_qwen_swiglu(gpu * g, gbuf gate, gbuf up, gbuf y, uint32_t n, uint32_t c) {
    id<MTLComputeCommandEncoder> e = metal_encoder(g);
    const QwenSwigluArgs a = { c / 4 };
    [e setBytes:&a length:sizeof a atIndex:0];
    metal_bind(e, g, gate, 1); metal_bind(e, g, up, 2); metal_bind(e, g, y, 3);
    metal_grid(e, metal_pipeline(g, "qwen.metal", "swiglu"), c / 4, n);
}

} // namespace eng
