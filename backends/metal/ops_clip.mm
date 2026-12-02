// The ops of ops_clip.h, kernels/clip.metal
#include "metal_ctx.h"
#include "ops_clip.h"

namespace eng {

struct ClipEmbedArgs { uint32_t c4, n, stride; };
struct ClipAttnArgs { uint32_t n, heads; };
struct ClipConcatArgs { uint32_t ca4, cb4, n, stride; };

void op_clip_embed(gpu * g, gbuf x, gweight class_embd, gweight pos, gbuf y, uint32_t m, uint32_t n, uint32_t c) {
    if (class_embd.type != TENSOR_F32 || pos.type != TENSOR_F32) { NSLog(@"op_clip_embed: the tables must be f32"); abort(); }
    id<MTLComputeCommandEncoder> e = metal_encoder(g);
    const ClipEmbedArgs a = { c / 4, n, (uint32_t) rows8(n + 1) };
    [e setBytes:&a length:sizeof a atIndex:0];
    metal_bind(e, g, x, 1); metal_bind(e, g, class_embd.b, 2); metal_bind(e, g, pos.b, 3); metal_bind(e, g, y, 4);
    metal_grid(e, metal_pipeline(g, "clip.metal", "embed"), c / 4, n + 1, m);
}

void op_clip_attn(gpu * g, gbuf qkv, gbuf y, uint32_t m, uint32_t n, uint32_t heads) {
    const NSUInteger scores = 8 * rows8(n) * sizeof(float);   // of one simdgroup: 8 queries against all keys
    if (scores > g->dev.maxThreadgroupMemoryLength) { NSLog(@"op_clip_attn: the scores of %u tokens do not fit the threadgroup memory", n); abort(); }
    id<MTLComputeCommandEncoder> e = metal_encoder(g);
    const ClipAttnArgs a = { n, heads };
    [e setBytes:&a length:sizeof a atIndex:0];
    metal_bind(e, g, qkv, 1); metal_bind(e, g, y, 2);
    [e setThreadgroupMemoryLength:scores atIndex:0];
    metal_groups(e, metal_pipeline(g, "clip.metal", "attn"), rows8(n) / 8, heads, m);
}

void op_clip_concat(gpu * g, gbuf a, gbuf b, gbuf y, uint32_t m, uint32_t n, uint32_t stride, uint32_t ca, uint32_t cb) {
    id<MTLComputeCommandEncoder> e = metal_encoder(g);
    const ClipConcatArgs args = { ca / 4, cb / 4, n, stride };
    [e setBytes:&args length:sizeof args atIndex:0];
    metal_bind(e, g, a, 1); metal_bind(e, g, b, 2); metal_bind(e, g, y, 3);
    metal_grid(e, metal_pipeline(g, "clip.metal", "concat"), (ca + cb) / 4, n, m);
}

} // namespace eng
