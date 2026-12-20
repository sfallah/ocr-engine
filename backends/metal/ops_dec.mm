// kernels/dec.metal
#include "dec.h"
#include "metal_ctx.h"
#include "ops_dec.h"
#include "quant.h"

#include <memory>
#include <algorithm>
#include <cmath>

namespace eng {

namespace {

const uint32_t N_PART  = 128;   // runs of the vocabulary in the greedy choice
const uint32_t Q_BLOCK = 512;   // queries per attention dispatch, bounds the score scratch
const uint32_t N_UNPACK = 4;    // experts a prefill unpacks at a time

struct EmbedArgs { uint32_t c4; };
struct MmArgs { uint32_t n_in, n_out, routed, res, chunk, e0; };
struct UnpackArgs { uint32_t n_in, n_out, row0, routed, e0; };
struct ChunkArgs { uint32_t per, n_expert, up_blocks, down_blocks; };
struct FewArgs { uint32_t n_in, n_out, routed, res, rows; };
struct SvArgs { uint32_t n_in, n_out, res; };
struct RopeArgs { uint32_t n_embd, head_dim, pos0; };
struct AttnArgs { uint32_t n_embd, n_head, pos0, q0, ld, n_ref, lim, ring; float scale; };
struct RouteArgs { uint32_t n_embd, n_expert, n_used; };
struct GroupArgs { uint32_t n_tok, n_used, n_expert, up_blocks, down_blocks; };
struct RowsArgs { uint32_t c4, grouped, n_used, shared, res; };
struct FfnInArgs { uint32_t n_in, rows, n_routed; };
struct MoeOutArgs { uint32_t n_ff, n_ffs, n_out, n_used, res; };
struct ArgmaxArgs { uint32_t n, n_part, n_banned; };
struct DashSumArgs { uint32_t first, n_blk; };
struct DashRouteArgs { uint32_t pos0, n_pages, n_blocks; float idx_scale, floor, inv_sigma; uint32_t z; };
struct DashAttnArgs { uint32_t n_embd, n_head, pos0, q0; float scale; };

template <typename A>
id<MTLComputeCommandEncoder> bind(gpu * g, const A & a, std::initializer_list<gbuf> bufs) {
    id<MTLComputeCommandEncoder> e = metal_encoder(g);
    [e setBytes:&a length:sizeof a atIndex:0];
    int i = 1;
    for (gbuf b : bufs) metal_bind(e, g, b, i++);
    return e;
}

id<MTLComputePipelineState> kernel(gpu * g, const char * fn, std::initializer_list<uint32_t> types = {}) { return metal_pipeline(g, "dec.metal", fn, types); }

} // namespace

struct dec_ops {
    gpu *    g = nullptr;
    dec_dims dm = {};
    gbuf     scores, den, cnt, ind, part_v, part_i;
    size_t   scores_cap = 0;
    uint32_t cap = 0;            // tokens the grouping buffers are sized for
    gbuf     row, src, tile;     // of the selections grouped by expert
    gbuf     wf;                 // f32 weights a prefill unpacked last
    gbuf     grid, at;           // of the grouped tiles, N_UNPACK experts at a time
    bool     chunked = false;    // grid and at are those of the latest selections
    gbuf     kf, vf;             // f16 cache: the key and value of a decode step in f32
    gbuf     dash_s, dash_kp;    // routed attention: scores and key positions of Q_BLOCK queries
};

bool dec_ops_reads(uint32_t type) { return type == TENSOR_BF16 || quant_format_of(type).n; }

size_t dec_row_bytes(uint32_t type, uint32_t n_in) {
    const quant_format q = quant_format_of(type);
    return q.n ? quant_stored_width(type, n_in) / q.n * q.bytes : (size_t) n_in * 2;
}

dec_ops * dec_ops_open(gpu * g, const dec_dims & dims) {
    std::unique_ptr<dec_ops, void (*)(dec_ops *)> o(new dec_ops, dec_ops_close);   // closed if an allocation fails
    o->g = g;
    o->dm = dims;
    o->part_v = gpu_alloc(g, N_PART * 4);
    o->part_i = gpu_alloc(g, N_PART * 4);
    o->cnt = gpu_alloc(g, (size_t) dims.n_expert * 4);
    o->ind = gpu_alloc(g, 7 * 4);
    o->den = gpu_alloc(g, (size_t) Q_BLOCK * dims.n_head * 4);
    if (dims.kv_f16) {
        o->kf = gpu_alloc(g, (size_t) dims.n_embd * 4);
        o->vf = gpu_alloc(g, (size_t) dims.n_embd * 4);
    }
    return o.release();
}

void dec_ops_close(dec_ops * o) {
    if (!o) return;
    for (gbuf b : { o->scores, o->den, o->cnt, o->ind, o->part_v, o->part_i, o->row, o->src, o->tile, o->kf, o->vf, o->dash_s, o->dash_kp, o->wf, o->grid, o->at }) gpu_free(o->g, b);
    delete o;
}

// every expert's tokens padded to whole tiles
size_t dec_grouped_rows(const dec_ops * o, uint32_t n) { return dec_rows((size_t) n * o->dm.n_used + 15 * o->dm.n_expert); }

gbuf dec_group_rows(const dec_ops * o) { return o->row; }

void dec_ops_reserve(dec_ops * o, uint32_t n) {
    if (n <= o->cap) return;
    const size_t scores = dec_rows(std::min(n, Q_BLOCK)) * o->dm.n_head * n * 4;   // op_dec_attn's, at most
    if (scores > o->scores_cap && !o->dm.dash) {
        gpu_free(o->g, o->scores);
        o->scores = gpu_alloc(o->g, scores);
        o->scores_cap = scores;
    }
    for (gbuf b : { o->row, o->src, o->tile }) gpu_free(o->g, b);
    const size_t grouped = dec_grouped_rows(o, n);
    o->row = gpu_alloc(o->g, (size_t) n * o->dm.n_used * 4);
    o->src = gpu_alloc(o->g, grouped * 4);
    o->tile = gpu_alloc(o->g, grouped / 16 * 4);
    o->cap = n;
}

void op_dec_embed(dec_ops * o, gbuf slots, gweight tok, gbuf global, gbuf tiles, gweight newline, gweight separator, gbuf y, uint32_t n) {
    gpu * g = o->g;
    const EmbedArgs a = { o->dm.n_embd / 4 };
    const gbuf none = newline.b;
    metal_grid(bind(g, a, { slots, tok.b, global.id ? global : none, tiles.id ? tiles : none, newline.b, separator.b, y }),
               kernel(g, "embed", { tok.type }), o->dm.n_embd / 4, n);
}

// so few rows read a quantized matrix as it is stored, more unpack it first
static bool few(uint32_t type, uint32_t n) { return type != TENSOR_BF16 && n <= DEC_SEQS; }

static id<MTLComputeCommandEncoder> bind_few(gpu * g, const FewArgs & a, std::initializer_list<gbuf> bufs) {
    id<MTLComputeCommandEncoder> c = eng::bind(g, a, bufs);
    [c setThreadgroupMemoryLength:32 * 32 * 4 atIndex:0];
    return c;
}

// room for N_UNPACK experts in f32
static size_t unpack_floats(const dec_ops * o) { return (size_t) N_UNPACK * o->dm.n_ff_exp * o->dm.n_embd; }

static void unpack(dec_ops * o, gweight w, const UnpackArgs & a, uint32_t rows, uint32_t n_mat) {
    if (!o->wf.id) o->wf = gpu_alloc(o->g, unpack_floats(o) * 4);
    metal_grid(bind(o->g, a, { w.b, o->wf, o->cnt }), kernel(o->g, "unpack", { w.type }), a.n_in / 32, rows, n_mat);
}

// one row streams, more go through the matrix kernel
void op_dec_linear(dec_ops * o, gbuf x, gweight w, gbuf y, gbuf r, uint32_t n, uint32_t n_in, uint32_t n_out) {
    gpu * g = o->g;
    const gbuf res = r.id ? r : x;
    if (n == 1) {
        const SvArgs a = { n_in, n_out, r.id != 0 };
        metal_groups(bind(g, a, { x, w.b, w.b, w.b, y, y, y, res }), kernel(g, "sv", { w.type }), n_out / 4);
    } else if (few(w.type, n)) {
        const FewArgs a = { n_in, n_out, 0, r.id != 0, n };
        id<MTLComputeCommandEncoder> e = bind_few(g, a, { x, w.b, y, res, x, x });
        [e setComputePipelineState:kernel(g, "few", { w.type })];
        [e dispatchThreadgroups:MTLSizeMake(dec_rows(n) / 16, n_out / 32, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else if (w.type != TENSOR_BF16) {
        const uint32_t fit = (uint32_t) (unpack_floats(o) / n_in / 32 * 32);
        const MmArgs a = { n_in, n_out, 0, r.id != 0, 0, 0 };
        for (uint32_t o0 = 0; o0 < n_out; o0 += fit) {
            const uint32_t rows = std::min(fit, n_out - o0);
            unpack(o, w, { n_in, n_out, o0, 0, 0 }, rows, 1);
            metal_groups(bind(g, a, { x, o->wf, { y.id, y.offset + o0 * 4ull }, { res.id, r.id ? res.offset + o0 * 4ull : res.offset }, x, x }), kernel(g, "mm_f32"),
                         dec_rows(n) / 16, rows / 32);
        }
    } else {
        const MmArgs a = { n_in, n_out, 0, r.id != 0, 0, 0 };
        metal_groups(bind(g, a, { x, w.b, y, res, x, x }), kernel(g, "mm"), dec_rows(n) / 16, n_out / 32);
    }
}

void op_dec_rmsnorm(dec_ops * o, gbuf x, gweight gamma, gbuf y, uint32_t n) { op_rmsnorm(o->g, x, gamma, y, n, o->dm.n_embd, o->dm.eps); }

void op_dec_rope(dec_ops * o, gbuf tab, gbuf a, gbuf b, uint32_t n, uint32_t pos0) {
    const RopeArgs args = { o->dm.n_embd, o->dm.n_embd / o->dm.n_head, pos0 };
    metal_grid(bind(o->g, args, { tab, a, b.id ? b : a }), kernel(o->g, "rope"), o->dm.n_embd / 2, n, b.id ? 2 : 1);
}

// the dispatches of the separate ops, in their order
void op_dec_attn_in_step(dec_ops * o, gbuf x, gweight gamma, gbuf xn, gweight wq, gweight wk, gweight wv, gbuf tab, gbuf q, gbuf k, gbuf v, uint32_t pos) {
    const uint32_t c = o->dm.n_embd;
    const bool f16 = o->dm.kv_f16;
    op_dec_rmsnorm(o, x, gamma, xn, 1);
    const SvArgs a = { c, c, 0 };
    const gbuf ky = f16 ? o->kf : k, vy = f16 ? o->vf : v;
    if (wq.type == wk.type && wq.type == wv.type) {
        metal_groups(bind(o->g, a, { xn, wq.b, wk.b, wv.b, q, ky, vy, xn }), kernel(o->g, "sv", { wq.type }), c / 4, 3);
    } else {
        op_dec_linear(o, xn, wq, q, {}, 1, c, c);
        op_dec_linear(o, xn, wk, ky, {}, 1, c, c);
        op_dec_linear(o, xn, wv, vy, {}, 1, c, c);
    }
    op_dec_rope(o, tab, q, f16 ? o->kf : k, 1, pos);
    if (f16) op_dec_store_kv(o, o->kf, o->vf, k, v, 1);
}

void op_dec_store_kv(dec_ops * o, gbuf k, gbuf v, gbuf kc, gbuf vc, uint32_t n) {
    metal_grid(bind(o->g, 0u, { k, v, kc, vc }), kernel(o->g, "store_kv"), (size_t) n * o->dm.n_embd / 4, 1);
}

void op_dec_norm_linear_step(dec_ops * o, gbuf x, gweight gamma, gbuf xn, gweight w, gbuf y, uint32_t n_out) {
    op_dec_rmsnorm(o, x, gamma, xn, 1);
    op_dec_linear(o, xn, w, y, {}, 1, o->dm.n_embd, n_out);
}

// A prefill runs in tiles of 16 queries: while every query has all the positions up to itself as keys, the matrix
// kernels take the first key_lead keys of a tile. A decode step streams all its keys, and so do the queries of a
// prefill that a window has taken keys from.
void op_dec_attn(dec_ops * o, gbuf q, gbuf k, gbuf v, gbuf y, uint32_t n, uint32_t pos0, uint32_t n_ref, uint32_t lim, uint32_t ring, bool kv16) {
    gpu * g = o->g;
    if (kv16 && n != 1) { fprintf(stderr, "ops_dec: an f16 cache is read by decode steps only\n"); abort(); }
    const uint32_t n_head = o->dm.n_head, ld = std::min(pos0 + n, lim), hd = o->dm.n_embd / n_head;
    // a step asks for the most keys of its sequence, so the buffer does not grow with every one
    const uint64_t most = std::min<uint64_t>(lim, (uint64_t) n_ref + ring);
    const size_t need = dec_rows(std::min(n, Q_BLOCK)) * n_head * (n == 1 && most < UINT32_MAX ? std::max<size_t>(ld, most) : ld) * 4;
    if (need > o->scores_cap) {
        gpu_free(g, o->scores);
        o->scores = gpu_alloc(g, need);
        o->scores_cap = need;
    }
    for (uint32_t q0 = 0; q0 < n; q0 += Q_BLOCK) {
        const uint32_t nq = std::min(Q_BLOCK, n - q0), rows = (uint32_t) dec_rows(nq);
        const AttnArgs a = { o->dm.n_embd, n_head, pos0, q0, ld, n_ref, lim, ring, (float) (1.0 / std::sqrt((double) hd)) };
        if (n == 1 || q0 + rows > lim) {
            metal_grid(bind(g, a, { q, k, o->scores }), kernel(g, kv16 ? "attn_scores_f16" : "attn_scores"), std::min(pos0 + q0 + nq, lim), n_head, nq);
            metal_groups(bind(g, a, { o->scores, v, y }), kernel(g, kv16 ? "attn_mix_f16" : "attn_mix"), hd / 8, n_head, nq);
            continue;
        }
        const uint32_t lead = (q0 + rows - 15) / 32 * 32;   // key_lead of the last tile
        if (lead) metal_groups(bind(g, a, { q, k, o->scores }), kernel(g, "attn_scores_mm"), lead / 32, n_head, rows / 16);
        metal_groups(bind(g, a, { q, k, o->scores, o->den }), kernel(g, "attn_soft"), n_head, nq);
        metal_groups(bind(g, a, { o->scores, v, o->den, y }), kernel(g, "attn_mix_mm"), hd / 32, n_head, rows / 16);
    }
}

void op_dec_swiglu(dec_ops * o, gbuf gt, gbuf u, gbuf y, size_t rows, uint32_t c) {
    const RowsArgs a = { c / 4, 0, 0, 0, 0 };
    metal_grid(bind(o->g, a, { gt, u, o->ind, y }), kernel(o->g, "swiglu_rows"), c / 4, rows);
}

void op_dec_ffn_in_step(dec_ops * o, gbuf x, gweight wu_e, gweight wg_e, gweight wu, gweight wg, gbuf sel, gbuf a,
                        uint32_t n_in, uint32_t rows, uint32_t n_routed, uint32_t n_slots) {
    const FfnInArgs args = { n_in, rows, n_routed };
    metal_groups(bind(o->g, args, { x, wu_e.b, wg_e.b, wu.b, wg.b, sel, a }), kernel(o->g, "ffn_in", { wu_e.type, wg_e.type, wu.type, wg.type }), rows / 4, n_slots);
}

void op_dec_moe_out_step(dec_ops * o, gbuf a, gweight wd_e, gweight wd, gbuf sel, gbuf wsel, gbuf r, gbuf y, uint32_t n_ff, uint32_t n_ffs) {
    const MoeOutArgs args = { n_ff, n_ffs, o->dm.n_embd, o->dm.n_used, r.id != 0 };
    metal_groups(bind(o->g, args, { a, wd_e.b, wd.b, sel, wsel, r.id ? r : a, y }), kernel(o->g, "moe_out", { wd_e.type, wd.type }), o->dm.n_embd);
}

void op_dec_router(dec_ops * o, gbuf xn, gweight router, gbuf logits, gbuf sel, gbuf wsel, uint32_t n) {
    gpu * g = o->g;
    const RouteArgs a = { o->dm.n_embd, o->dm.n_expert, o->dm.n_used };
    metal_groups(bind(g, a, { xn, router.b, logits }), kernel(g, "router"), o->dm.n_expert / 4, n);
    metal_groups(bind(g, a, { logits, sel, wsel }), kernel(g, "topk"), n);
}

void op_dec_norm_router(dec_ops * o, gbuf x, gweight gamma, gbuf xn, gweight router, gbuf logits, gbuf sel, gbuf wsel, uint32_t n) {
    op_dec_rmsnorm(o, x, gamma, xn, n);
    op_dec_router(o, xn, router, logits, sel, wsel, n);
}

void op_dec_group(dec_ops * o, gbuf xn, gbuf sel, gbuf xg, uint32_t n) {
    gpu * g = o->g;
    const uint32_t c = o->dm.n_embd, f = o->dm.n_ff_exp;
    const GroupArgs ga = { n, o->dm.n_used, o->dm.n_expert, f / 32, c / 32 };
    metal_groups(bind(g, ga, { sel, o->cnt }), kernel(g, "expert_count"), o->dm.n_expert);
    metal_groups(bind(g, ga, { sel, o->cnt, o->row, o->src, o->tile, o->ind }), kernel(g, "expert_rows"), o->dm.n_expert);
    o->chunked = false;
    const RowsArgs ra = { c / 4, 1, 0, 0, 0 };
    metal_grid(bind(g, ra, { xn, o->src, o->ind, xg }), kernel(g, "gather_rows"), c / 4, dec_grouped_rows(o, n));
}

static void indirect(gpu * g, id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> fn, gbuf grids, size_t i, uint32_t threads = 32) {
    [e setComputePipelineState:fn];
    [e dispatchThreadgroupsWithIndirectBuffer:g->bufs[grids.id] indirectBufferOffset:grids.offset + i * 12 threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
}

// y = the grouped rows of x by the matrices of their experts; down: the way back from n_ff_exp
static void routed_mm(dec_ops * o, gbuf x, gweight w, gbuf y, uint32_t n, bool down) {
    gpu * g = o->g;
    const uint32_t c = o->dm.n_embd, f = o->dm.n_ff_exp, n_in = down ? f : c, n_out = down ? c : f, n_expert = o->dm.n_expert;
    MmArgs a = { n_in, n_out, 1, 0, 0, 0 };
    if (few(w.type, n)) {
        const FewArgs fa = { n_in, n_out, 1, 0, 0 };
        indirect(g, bind_few(g, fa, { x, w.b, y, x, o->tile, o->cnt }), kernel(g, "few", { w.type }), o->ind, down, 256);
        return;
    }
    if (w.type == TENSOR_BF16) {
        indirect(g, bind(g, a, { x, w.b, y, x, o->tile, o->tile }), kernel(g, "mm"), o->ind, down);
        return;
    }
    const uint32_t n_chunk = (n_expert + N_UNPACK - 1) / N_UNPACK;
    if (!o->grid.id) {
        o->grid = gpu_alloc(g, n_chunk * 24);
        o->at = gpu_alloc(g, n_chunk * 4);
    }
    if (!o->chunked) {
        const ChunkArgs ca = { N_UNPACK, n_expert, f / 32, c / 32 };
        metal_grid(bind(g, ca, { o->cnt, o->grid, o->at }), kernel(g, "expert_chunks"), n_chunk, 1);
        o->chunked = true;
    }
    for (a.chunk = 0; a.chunk < n_chunk; a.chunk++) {
        a.e0 = a.chunk * N_UNPACK;
        unpack(o, w, { n_in, n_out, 0, 1, a.e0 }, n_out, std::min(N_UNPACK, n_expert - a.e0));
        indirect(g, bind(g, a, { x, o->wf, y, x, o->tile, o->at }), kernel(g, "mm_f32"), o->grid, a.chunk * 2 + down);
    }
}

void op_dec_routed_in(dec_ops * o, gbuf xg, gweight up_e, gweight gate_e, gbuf u, gbuf a, uint32_t n) {
    const uint32_t f = o->dm.n_ff_exp;
    const bool apart = (up_e.type == TENSOR_BF16 || few(up_e.type, n)) && (gate_e.type == TENSOR_BF16 || few(gate_e.type, n));
    if (apart) metal_parallel(o->g, true);
    routed_mm(o, xg, up_e, u, n, false);
    routed_mm(o, xg, gate_e, a, n, false);
    if (apart) metal_parallel(o->g, false);
    const RowsArgs ra = { f / 4, 1, 0, 0, 0 };
    metal_grid(bind(o->g, ra, { a, u, o->ind, a }), kernel(o->g, "swiglu_rows"), f / 4, dec_grouped_rows(o, n));
}

void op_dec_routed_out(dec_ops * o, gbuf a, gweight down_e, gbuf down, uint32_t n) {
    routed_mm(o, a, down_e, down, n, true);
}

void op_dec_mix(dec_ops * o, gbuf down, gbuf wsel, gbuf sh, gbuf r, gbuf y, uint32_t n) {
    const RowsArgs a = { o->dm.n_embd / 4, 0, o->dm.n_used, sh.id != 0, r.id != 0 };
    metal_grid(bind(o->g, a, { down, o->row, wsel, sh.id ? sh : down, r.id ? r : down, y }), kernel(o->g, "moe_mix"), o->dm.n_embd / 4, n);
}

void op_dec_linears(dec_ops * o, gbuf x, const gweight * w, const gbuf * y, uint32_t m, uint32_t n, uint32_t n_in, uint32_t n_out) {
    bool apart = true;   // unpack and the one scratch it fills are in order
    for (uint32_t i = 0; i < m; i++) apart = apart && (w[i].type == TENSOR_BF16 || few(w[i].type, n));
    if (apart) metal_parallel(o->g, true);
    for (uint32_t i = 0; i < m; i++) op_dec_linear(o, x, w[i], y[i], {}, n, n_in, n_out);
    if (apart) metal_parallel(o->g, false);
}

void op_dec_argmax(dec_ops * o, gbuf logits, gbuf ban, uint32_t n_banned, gbuf id, uint32_t n) {
    gpu * g = o->g;
    const ArgmaxArgs a = { n, N_PART, n_banned };
    metal_groups(bind(g, a, { logits, ban, o->part_v, o->part_i }), kernel(g, "argmax_part"), N_PART);
    metal_groups(bind(g, a, { o->part_v, o->part_i, id }), kernel(g, "argmax_final"), 1);
}

static gbuf row_of(gbuf b, uint64_t row, uint32_t bytes) { return { b.id, b.offset + row * bytes }; }

static const uint32_t DASH_KEYS = DASH_WINDOW + DASH_KEEP * DASH_BLOCK;

static void dash_reserve(dec_ops * o) {
    if (o->dash_s.id) return;
    const gbuf kp = gpu_alloc(o->g, (size_t) Q_BLOCK * DASH_KEYS * 4);
    const gbuf s = gpu_try_alloc(o->g, (size_t) Q_BLOCK * o->dm.n_head * DASH_KEYS * 4);
    if (!s.id) { gpu_free(o->g, kp); throw gpu_error("not enough GPU memory for the routed attention"); }
    o->dash_kp = kp;
    o->dash_s = s;
}

void op_dec_seqs_reserve(dec_ops * o, uint32_t n, uint32_t n_keys) {
    if (o->dm.dash) { dash_reserve(o); return; }
    const size_t need = (size_t) n * o->dm.n_head * n_keys * 4;
    if (need <= o->scores_cap) return;
    gpu_free(o->g, o->scores);
    o->scores = gpu_alloc(o->g, need);
    o->scores_cap = need;
}

// the ops of a step of one sequence, each for all of them side by side
void op_dec_seqs_attn(dec_ops * o, gbuf tab, gbuf q, gbuf k, gbuf v, const dec_cache_at * at, gbuf y, uint32_t n, bool kv16) {
    gpu * g = o->g;
    const uint32_t f32 = o->dm.n_embd * 4, cell = o->dm.n_embd * (kv16 ? 2 : 4), n_head = o->dm.n_head, hd = o->dm.n_embd / n_head;
    const uint32_t room = (uint32_t) (o->scores_cap / n / 16 * 16);
    metal_parallel(g, true);
    for (uint32_t i = 0; i < n; i++) op_dec_rope(o, tab, row_of(q, i, f32), row_of(k, i, f32), 1, at[i].pos);
    metal_barrier(g);
    for (uint32_t i = 0; i < n; i++) {
        const dec_cache_at & c = at[i];
        const uint32_t row = c.pos < c.n_ref ? c.pos : c.n_ref + (c.pos - c.n_ref) % c.ring;
        metal_grid(bind(g, 0u, { row_of(k, i, f32), row_of(v, i, f32), row_of(c.k, row, cell), row_of(c.v, row, cell) }),
                   kernel(g, kv16 ? "store_kv" : "store_kv_f32"), o->dm.n_embd / 4, 1);
    }
    for (bool mix : { false, true }) {
        metal_barrier(g);
        for (uint32_t i = 0; i < n; i++) {
            const dec_cache_at & c = at[i];
            const uint32_t ld = std::min(c.pos + 1, c.lim);
            const AttnArgs a = { o->dm.n_embd, n_head, c.pos, 0, ld, c.n_ref, c.lim, c.ring, (float) (1.0 / std::sqrt((double) hd)) };
            const gbuf s = row_of(o->scores, i, room);
            if (!mix) metal_grid(bind(g, a, { row_of(q, i, f32), c.k, s }), kernel(g, kv16 ? "attn_scores_f16" : "attn_scores"), ld, n_head, 1);
            else metal_groups(bind(g, a, { s, c.v, row_of(y, i, f32) }), kernel(g, kv16 ? "attn_mix_f16" : "attn_mix"), hd / 8, n_head, 1);
        }
    }
    metal_parallel(g, false);
}

void op_dec_seqs_argmax(dec_ops * o, gbuf logits, gbuf ban, const uint32_t * ban_end, gbuf id, uint32_t n, uint32_t n_vocab) {
    for (uint32_t i = 0; i < n; i++) {
        const uint32_t b0 = i ? ban_end[i - 1] : 0;
        op_dec_argmax(o, row_of(logits, i, n_vocab * 4), ban.id ? row_of(ban, b0, 4) : logits, ban_end[i] - b0, row_of(id, i, 4), n_vocab);
    }
}

void op_dec_dash_qk(dec_ops * o, gbuf a, gweight ga, gbuf b, gweight gb, gbuf tab, uint32_t n, uint32_t pos0, float eps) {
    op_rmsnorm(o->g, a, ga, a, n, DASH_DIM, eps);
    op_rmsnorm(o->g, b, gb, b, n, DASH_DIM, eps);
    const RopeArgs args = { DASH_DIM, DASH_DIM, pos0 };
    metal_grid(bind(o->g, args, { tab, a, b }), kernel(o->g, "rope"), DASH_DIM / 2, n, 2);
}

void op_dec_dash_summary(dec_ops * o, gbuf keys, gweight head, gbuf kbar, uint32_t first, uint32_t n_blk) {
    const DashSumArgs a = { first, n_blk };
    metal_groups(bind(o->g, a, { keys, head.b, kbar }), kernel(o->g, "dash_summary"), std::max(n_blk, 1u));
}

void op_dec_dash_route(dec_ops * o, gbuf iq, gbuf kbar, gbuf pages, gbuf qpage, gbuf sel, gbuf z, uint32_t n, uint32_t pos0, uint32_t n_pages,
                       uint32_t n_blocks, float idx_scale, float floor, float inv_sigma) {
    if (n_blocks > 4096) { fprintf(stderr, "ops_dec: the routed attention takes 4096 blocks at most\n"); abort(); }
    const DashRouteArgs a = { pos0, n_pages, n_blocks, idx_scale, floor, inv_sigma, z.id != 0 };
    metal_groups(bind(o->g, a, { iq, kbar, pages, qpage, sel, z.id ? z : sel }), kernel(o->g, "dash_route"), n);
}

void op_dec_dash_attn(dec_ops * o, gbuf q, gbuf k, gbuf v, gbuf sel, gbuf y, uint32_t n, uint32_t pos0, bool kv16) {
    gpu * g = o->g;
    const uint32_t n_head = o->dm.n_head, hd = o->dm.n_embd / n_head;
    dash_reserve(o);
    for (uint32_t q0 = 0; q0 < n; q0 += Q_BLOCK) {
        const uint32_t nq = std::min(Q_BLOCK, n - q0);
        const DashAttnArgs a = { o->dm.n_embd, n_head, pos0, q0, (float) (1.0 / std::sqrt((double) hd)) };
        metal_grid(bind(g, a, { q, k, sel, o->dash_s, o->dash_kp }), kernel(g, kv16 ? "dash_scores_f16" : "dash_scores"), DASH_KEYS, n_head, nq);
        metal_groups(bind(g, a, { o->dash_s, o->dash_kp, v, sel, y }), kernel(g, kv16 ? "dash_mix_f16" : "dash_mix"), hd / 8, n_head, nq);
    }
}

void op_dec_dash_seqs(dec_ops * o, gbuf q, gbuf k, gbuf v, gbuf iq, gbuf ik, gweight gq, gweight gk, gweight head, gbuf qpage, gbuf sel,
                      const dec_dash_at * at, const dec_dash_scale & r, gbuf y, uint32_t n, float eps, bool kv16) {
    gpu * g = o->g;
    const uint32_t c = o->dm.n_embd, f32 = c * 4, cell = c * (kv16 ? 2 : 4), key = DASH_DIM * 4, n_head = o->dm.n_head, hd = c / n_head;
    metal_parallel(g, true);
    op_rmsnorm(g, iq, gq, iq, n, DASH_DIM, eps);
    op_rmsnorm(g, ik, gk, ik, n, DASH_DIM, eps);
    metal_barrier(g);
    for (uint32_t i = 0; i < n; i++) {
        op_dec_rope(o, at[i].rows, row_of(q, i, f32), row_of(k, i, f32), 1, at[i].pos);
        const RopeArgs a = { DASH_DIM, DASH_DIM, at[i].pos };
        metal_grid(bind(g, a, { at[i].rows, row_of(iq, i, key), row_of(ik, i, key) }), kernel(g, "rope"), DASH_DIM / 2, 1, 2);
    }
    metal_barrier(g);
    for (uint32_t i = 0; i < n; i++) {
        const dec_dash_at & s = at[i];
        metal_grid(bind(g, 0u, { row_of(k, i, f32), row_of(v, i, f32), row_of(s.k, s.pos, cell), row_of(s.v, s.pos, cell) }),
                   kernel(g, kv16 ? "store_kv" : "store_kv_f32"), c / 4, 1);
        metal_grid(bind(g, 0u, { row_of(ik, i, key), row_of(s.ik, s.pos, key) }), kernel(g, "store_row"), DASH_DIM / 4, 1);
    }
    metal_barrier(g);
    for (uint32_t i = 0; i < n; i++)
        if ((at[i].pos + 1) % DASH_BLOCK == 0) op_dec_dash_summary(o, at[i].ik, head, at[i].kbar, at[i].pos / DASH_BLOCK, 1);
    metal_barrier(g);
    for (uint32_t i = 0; i < n; i++)
        op_dec_dash_route(o, row_of(iq, i, key), at[i].kbar, at[i].pages, row_of(qpage, i, 4), row_of(sel, i, sizeof(dash_sel)), {}, 1, at[i].pos, at[i].n_pages,
                          at[i].pos / DASH_BLOCK + 1, r.idx_scale, r.floor, r.inv_sigma);
    for (bool mix : { false, true }) {
        metal_barrier(g);
        for (uint32_t i = 0; i < n; i++) {
            const DashAttnArgs a = { c, n_head, at[i].pos, 0, (float) (1.0 / std::sqrt((double) hd)) };
            const gbuf s = row_of(o->dash_s, i, n_head * DASH_KEYS * 4), kp = row_of(o->dash_kp, i, DASH_KEYS * 4), si = row_of(sel, i, sizeof(dash_sel));
            if (!mix) metal_grid(bind(g, a, { row_of(q, i, f32), at[i].k, si, s, kp }), kernel(g, kv16 ? "dash_scores_f16" : "dash_scores"), DASH_KEYS, n_head, 1);
            else metal_groups(bind(g, a, { s, kp, at[i].v, si, row_of(y, i, f32) }), kernel(g, kv16 ? "dash_mix_f16" : "dash_mix"), hd / 8, n_head, 1);
        }
    }
    metal_parallel(g, false);
}

} // namespace eng
