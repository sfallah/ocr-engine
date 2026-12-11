// kernels/sam.metal
#include "metal_ctx.h"
#include "ops_sam.h"

namespace eng {

struct SamPatchArgs { uint32_t c, side, k, stride, pad, so, chw; };
struct SamWinArgs { uint32_t c4, side, win, nw; };
struct SamSplitArgs { uint32_t n, heads; };
struct SamRelArgs { uint32_t side, heads; };
struct SamAttnArgs { uint32_t side, heads; float scale; };

static void require(bool ok, const char * what) {
    if (!ok) { NSLog(@"%s", what); abort(); }
}

void op_conv_patches(gpu * g, gbuf x, gbuf y, uint32_t m, uint32_t c, uint32_t side, uint32_t k, uint32_t stride, uint32_t pad, bool chw) {
    id<MTLComputeCommandEncoder> e = metal_encoder(g);
    const uint32_t so = (side + 2 * pad - k) / stride + 1;
    const SamPatchArgs a = { c, side, k, stride, pad, so, chw };
    [e setBytes:&a length:sizeof a atIndex:0];
    metal_bind(e, g, x, 1); metal_bind(e, g, y, 2);
    metal_grid(e, metal_pipeline(g, "sam.metal", "conv_patches"), c * k, so * so, m);
}

void op_window_partition(gpu * g, gbuf x, gbuf y, uint32_t m, uint32_t side, uint32_t win, uint32_t c) {
    id<MTLComputeCommandEncoder> e = metal_encoder(g);
    const uint32_t nw = (side + win - 1) / win;
    const SamWinArgs a = { c / 4, side, win, nw };
    [e setBytes:&a length:sizeof a atIndex:0];
    metal_bind(e, g, x, 1); metal_bind(e, g, y, 2);
    metal_grid(e, metal_pipeline(g, "sam.metal", "window_partition"), c / 4, nw * nw * win * win, m);
}

void op_window_unpartition_add(gpu * g, gbuf x, gweight bias, gbuf r, gbuf y, uint32_t m, uint32_t side, uint32_t win, uint32_t c) {
    require(bias.type == TENSOR_F32, "op_window_unpartition_add: the bias must be f32");
    id<MTLComputeCommandEncoder> e = metal_encoder(g);
    const SamWinArgs a = { c / 4, side, win, (side + win - 1) / win };
    [e setBytes:&a length:sizeof a atIndex:0];
    metal_bind(e, g, x, 1); metal_bind(e, g, bias.b, 2); metal_bind(e, g, r, 3); metal_bind(e, g, y, 4);
    metal_grid(e, metal_pipeline(g, "sam.metal", "window_unpartition_add"), c / 4, side * side, m);
}

void op_sam_qkv_split(gpu * g, gbuf x, gweight bias, gbuf q, gbuf k, gbuf v, uint32_t n_win, uint32_t n, uint32_t heads) {
    require(bias.type == TENSOR_F32, "op_sam_qkv_split: the bias must be f32");
    id<MTLComputeCommandEncoder> e = metal_encoder(g);
    const SamSplitArgs a = { n, heads };
    [e setBytes:&a length:sizeof a atIndex:0];
    metal_bind(e, g, x, 1); metal_bind(e, g, bias.b, 2); metal_bind(e, g, q, 3); metal_bind(e, g, k, 4); metal_bind(e, g, v, 5);
    metal_grid(e, metal_pipeline(g, "sam.metal", "qkv_split"), heads * 16, n_win * n);
}

void op_sam_rel_pos(gpu * g, gbuf q, gweight tab_h, gweight tab_w, gbuf rel_h, gbuf rel_w, uint32_t n_win, uint32_t side, uint32_t heads) {
    require(tab_h.type == TENSOR_F32 && tab_w.type == TENSOR_F32 && side >= 5 && side <= 80, "op_sam_rel_pos: f32 tables and 5 <= side <= 80 only");
    id<MTLComputeCommandEncoder> e = metal_encoder(g);
    const SamRelArgs a = { side, heads };
    [e setBytes:&a length:sizeof a atIndex:0];
    metal_bind(e, g, q, 1); metal_bind(e, g, tab_h.b, 2); metal_bind(e, g, tab_w.b, 3); metal_bind(e, g, rel_h, 4); metal_bind(e, g, rel_w, 5);
    metal_groups(e, metal_pipeline(g, "sam.metal", "rel_pos"), (side * side + 7) / 8, heads, n_win);
}

void op_sam_attn(gpu * g, gbuf q, gbuf k, gbuf v, gbuf rel_h, gbuf rel_w, gbuf row_max, gbuf y, uint32_t n_win, uint32_t side, uint32_t heads, float scale) {
    require(side >= 4, "op_sam_attn: side >= 4 only");
    id<MTLComputeCommandEncoder> e = metal_encoder(g);
    const SamAttnArgs a = { side, heads, scale };
    [e setBytes:&a length:sizeof a atIndex:0];
    metal_bind(e, g, q, 1); metal_bind(e, g, k, 2); metal_bind(e, g, rel_h, 3); metal_bind(e, g, rel_w, 4); metal_bind(e, g, row_max, 5);
    metal_bind(e, g, v, 6); metal_bind(e, g, y, 7);
    const NSUInteger tiles = (side * side + 7) / 8;
    metal_groups(e, metal_pipeline(g, "sam.metal", "attn_max"), tiles, heads, n_win);
    metal_groups(e, metal_pipeline(g, "sam.metal", "attn_pv"), tiles, heads, n_win);
}

} // namespace eng
