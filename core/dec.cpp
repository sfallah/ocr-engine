// The decoder on the ops of ops_dec.h: weights, cache and the order of the stages; the kernels are the backend's.
#include "dec.h"
#include "ops_dec.h"
#include "pages.h"
#include "quant.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

namespace eng {

namespace {

const double ROPE_BASE = 10000.0;   // the file has no rope.freq_base

struct layer_w {
    gweight  attn_norm, q, k, v, o, ffn_norm;
    gweight  gate, up, down;               // the dense FFN, or the shared expert of a MoE layer
    uint32_t n_ff = 0;                     // their width
    gweight  router, gate_e, up_e, down_e; // MoE layer only
    gweight  dq, dk, dq_norm, dk_norm, dhead;   // routed attention only
};

} // namespace

uint32_t dec_seq_start = 4096;

// the pages of a prompt, for the routed attention
struct dec_pages {
    page_layout lay;
    std::vector<uint8_t> has_page;   // the prompt has an image block of the page
};

struct dec_seq {
    uint32_t n_ctx = 0;
    gbuf     kc, vc;             // [n_layer][dec_rows(n_ctx)][n_embd], keys rotated; f32 or f16
    uint32_t n_pos = 0;          // positions of the sequence
    uint32_t n_ref = 0;          // the first of them keep their rows of the cache, the later ones share the rows after them as a ring
    uint32_t n_end = 0;          // where the sequence ends
    int32_t  pending = -1;       // chosen token that is not a position yet

    // routed attention (Unlimited-OCR-2)
    gbuf        rows;            // [dec_rows(n_ctx)][head_dim / 2] (cos, sin) of the page coordinates
    gbuf        ikc, kbar;       // [n_layer][dec_rows(n_ctx)][128] router keys, [n_layer][n_ctx / 32 + 1][128] summaries
    gbuf        pages;           // [prompt blocks] int2
    size_t      pages_cap = 0;
    page_cursor cur, cur_before; // at the latest position, and before the latest step
    std::shared_ptr<const dec_pages> of;
};

struct decoder : dec_seq {       // the sequence it computes on
    gpu *     g = nullptr;
    dec_ops * ops = nullptr;
    uint32_t  n_layer = 0, n_embd = 0, n_head = 0, n_vocab = 0, n_expert = 0, n_used = 0, n_ff_exp = 0;
    uint32_t  win = 0, n_seq = 0;   // sliding window, 0 for none; the longest sequence: n_ctx as opened, with a window the model's context
    uint32_t  n_open = 0;           // n_ctx as opened
    float     eps = 0;
    bool      keep = false, keep_picks = false;
    bool      kv16 = false;   // f16 cache
    std::vector<layer_w> layers;
    gweight   tok_embd, out_norm, head, newline, separator;

    gbuf   rope;                 // [n_seq][head_dim / 2] (cos, sin), none with routed attention
    gbuf   hn, logits, id, slot1, ban;
    size_t ban_cap = 0;

    uint32_t          cap = 0;   // rows the scratch below is sized for
    std::vector<gbuf> scratch;
    std::vector<gbuf> hid;       // embeddings and layer outputs; two alternate unless all are kept
    gbuf   slots, xn, q, att, x1, sh, u, gt, xg, down, log, sel, wsel;
    gbuf   picks;                // keep_picks: sel of every layer, sel one of them
    gbuf   kf, vf;               // f16 cache: the keys and values of a prefill in f32, rounded once stored

    gbuf             seq_logits, seq_ids, seq_slots, seq_ban;   // steps of several sequences
    uint32_t         seq_cap = 0;
    size_t           seq_ban_cap = 0;
    uint32_t         seq_warm = 0;    // sequences of the latest step if it was of several
    const dec_seq *  alone = nullptr; // the sequence of the latest step if dec_seqs_next had only this one
    bool     warm = false;       // a step ran since the last prefill
    bool     prof = false;
    double   prof_ms[DEC_T_COUNT] = {};
    dec_watcher watch;

    // routed attention
    bool        dash = false;
    int32_t     page_id = -1, image_id = -1;
    float       dash_eps = 0, inv_sigma = 1;
    std::vector<float> idx_scale, floor;   // per layer
    page_rope   prope;
    gbuf        iq, qp, dsel;              // scratch: router queries, query pages, selections
};

namespace {

gbuf at(gbuf b, size_t floats) { return { b.id, b.offset + floats * 4 }; }

gbuf cache(const decoder * d, gbuf c, uint32_t il, uint32_t row) {
    return { c.id, c.offset + ((size_t) il * dec_rows(d->n_ctx) + row) * d->n_embd * (d->kv16 ? 2 : 4) };
}

uint32_t cache_row(const decoder * d, uint32_t pos) { return pos < d->n_ref ? pos : d->n_ref + (pos - d->n_ref) % (d->n_ctx - d->n_ref); }

// A sequence whose first n_ref positions every later one attends to. With a window it may outgrow the cache, if the
// rows after them hold the window.
void begin(decoder * d, uint32_t n_ref) {
    d->n_ref = std::min(n_ref, d->n_ctx);
    d->n_end = d->dash || (d->win && d->n_ctx - d->n_ref >= d->win) ? d->n_seq : d->n_ctx;
}

gbuf hidden(const decoder * d, uint32_t i) { return d->hid[d->keep ? i : i & 1]; }

gbuf ikc(const dec_seq * s, uint32_t il, uint32_t row) { return at(s->ikc, ((size_t) il * dec_rows(s->n_ctx) + row) * DASH_DIM); }
gbuf kbar(const dec_seq * s, uint32_t il) { return at(s->kbar, (size_t) il * (s->n_ctx / DASH_BLOCK + 1) * DASH_DIM); }

const gbuf & rotation(const decoder * d) { return d->dash ? d->rows : d->rope; }

// the query page the route gets: none if no image block of the prompt holds it (every block is a candidate then)
int32_t route_page(const dec_pages & p, int32_t q) { return q >= 0 && (size_t) q < p.has_page.size() && p.has_page[q] ? q : -1; }

void rope_row(const decoder * d, int32_t tok, int32_t page, float * row) {
    float cs[64], sn[64];
    page_rope_row(d->prope, tok, page, cs, sn);
    for (int j = 0; j < 64; j++) { row[2 * j] = cs[j]; row[2 * j + 1] = sn[j]; }
}

void mark(decoder * d, dec_stage s) {
    if (!d->prof) return;
    gpu_sync(d->g);
    d->prof_ms[s] += gpu_last_ms(d->g);
}

void watch(decoder * d, dec_input what, uint32_t il, gbuf x, uint32_t rows, uint32_t width) {
    if (d->watch && rows > 1) d->watch(what, il, x, rows, width);
}

void reserve(decoder * d, uint32_t n) {
    if (n <= d->cap) return;
    gpu * g = d->g;
    for (gbuf b : d->scratch) gpu_free(g, b);
    d->scratch.clear();
    auto buf = [&](size_t floats) { d->scratch.push_back(gpu_alloc(g, floats * 4)); return d->scratch.back(); };
    const size_t c = d->n_embd, rows = dec_rows(n), grouped = dec_grouped_rows(d->ops, n), picks = (size_t) n * d->n_used;
    size_t wide = grouped * d->n_ff_exp;
    for (const layer_w & w : d->layers) wide = std::max(wide, rows * w.n_ff);
    d->hid.clear();
    for (uint32_t i = 0; i < (d->keep ? d->n_layer + 1 : 2); i++) d->hid.push_back(buf(rows * c));
    d->slots = buf(2 * (size_t) n);
    d->xn = buf(rows * c); d->q = buf(rows * c); d->att = buf(rows * c); d->x1 = buf(rows * c); d->sh = buf(rows * c);
    if (d->kv16) { d->kf = buf(rows * c); d->vf = buf(rows * c); }
    d->u = buf(wide); d->gt = buf(wide);
    d->xg = buf(grouped * c); d->down = buf(grouped * c);
    d->log = buf((size_t) n * d->n_expert);
    d->sel = d->picks = buf(picks * (d->keep_picks ? d->n_layer : 1)); d->wsel = buf(picks);
    if (d->dash) { d->iq = buf(rows * DASH_DIM); d->qp = buf(n); d->dsel = buf((size_t) n * sizeof(dash_sel) / 4); }
    dec_ops_reserve(d->ops, n);
    d->cap = n;
}

void embed_slots(decoder * d, gbuf slots, gbuf global, gbuf tiles, gbuf y, uint32_t n) {
    op_dec_embed(d->ops, slots, d->tok_embd, global, tiles, d->newline, d->separator, y, n);
    mark(d, DEC_T_EMBED);
}

void embed(decoder * d, const prompt_plan & plan, gbuf global, gbuf tiles, gbuf y) {
    std::vector<uint32_t> s;
    for (const prompt_slot & p : plan.slots) { s.push_back(p.kind); s.push_back((uint32_t) p.index); }
    gpu_write(d->g, d->slots, s.data(), s.size() * 4);
    embed_slots(d, d->slots, global, tiles, y, (uint32_t) plan.slots.size());
}

void attn_core(decoder * d, gbuf q, gbuf k, gbuf v, gbuf y, uint32_t n, uint32_t pos0, uint32_t n_ref, uint32_t ring, bool kv16) {
    const uint32_t lim = d->win ? n_ref + d->win : UINT32_MAX;   // keys of a query at most
    op_dec_attn(d->ops, q, k, v, y, n, pos0, n_ref, lim, ring, kv16);
}

void attend(decoder * d, uint32_t il, gbuf r, gbuf y, uint32_t n, uint32_t pos0);

// the router vectors of positions pos0.. from the normed rows xn
void router_vectors(decoder * d, const layer_w & w, gbuf xn, gbuf iq, gbuf ik, uint32_t n, uint32_t pos0) {
    op_dec_linear(d->ops, xn, w.dq, iq, {}, n, d->n_embd, DASH_DIM);
    op_dec_linear(d->ops, xn, w.dk, ik, {}, n, d->n_embd, DASH_DIM);
    op_dec_dash_qk(d->ops, iq, w.dq_norm, ik, w.dk_norm, rotation(d), n, pos0, d->dash_eps);
}

// the summaries of the blocks positions pos0.. complete, then the selections of their queries
void route(decoder * d, uint32_t il, gbuf iq, gbuf keys, gbuf sel, gbuf z, uint32_t n, uint32_t pos0) {
    const uint32_t first = pos0 / DASH_BLOCK, end = (pos0 + n) / DASH_BLOCK;
    op_dec_dash_summary(d->ops, keys, d->layers[il].dhead, kbar(d, il), first, end - first);
    op_dec_dash_route(d->ops, iq, kbar(d, il), d->pages, d->qp, sel, z, n, pos0, (uint32_t) d->of->lay.blk_min.size(), (pos0 + n + DASH_BLOCK - 1) / DASH_BLOCK,
                      d->idx_scale[il], d->floor[il], d->inv_sigma);
}

// y = (r +) the attention of layer il over the normed rows xn, which become positions pos0.. of the cache
void attention(decoder * d, uint32_t il, gbuf xn, gbuf r, gbuf y, uint32_t n, uint32_t pos0) {
    const layer_w & w = d->layers[il];
    const uint32_t c = d->n_embd;
    const uint32_t row = cache_row(d, pos0);
    const gbuf kc = cache(d, d->kc, il, row), vc = cache(d, d->vc, il, row);
    const gbuf k = d->kv16 ? d->kf : kc, v = d->kv16 ? d->vf : vc;
    op_dec_linear(d->ops, xn, w.q, d->q, {}, n, c, c);
    op_dec_linear(d->ops, xn, w.k, k, {}, n, c, c);
    op_dec_linear(d->ops, xn, w.v, v, {}, n, c, c);
    op_dec_rope(d->ops, rotation(d), d->q, k, n, pos0);
    if (d->kv16) op_dec_store_kv(d->ops, k, v, kc, vc, n);
    mark(d, DEC_T_QKV);
    if (d->dash) {
        router_vectors(d, w, xn, d->iq, ikc(d, il, pos0), n, pos0);
        route(d, il, d->iq, ikc(d, il, 0), d->dsel, {}, n, pos0);
        op_dec_dash_attn(d->ops, d->q, cache(d, d->kc, il, 0), cache(d, d->vc, il, 0), d->dsel, d->att, n, pos0, d->kv16);
        mark(d, DEC_T_ATTN);
        watch(d, DEC_IN_ATTN_OUT, il, d->att, n, c);
        op_dec_linear(d->ops, d->att, w.o, y, r, n, c, c);
        mark(d, DEC_T_ATTN_OUT);
        return;
    }
    attend(d, il, r, y, n, pos0);
}

// y = (r +) the attention of layer il over the cache, the queries in d->q, positions pos0.. With an f16 cache a
// prefill (from position 0, its rows in position order) reads its own keys and values in f32, rounded as stored: the
// values a decode step reads from the cache.
void attend(decoder * d, uint32_t il, gbuf r, gbuf y, uint32_t n, uint32_t pos0) {
    const layer_w & w = d->layers[il];
    const uint32_t c = d->n_embd;
    const bool own = d->kv16 && n > 1;
    attn_core(d, d->q, own ? d->kf : cache(d, d->kc, il, 0), own ? d->vf : cache(d, d->vc, il, 0), d->att, n, pos0, d->n_ref,
              std::max(d->n_ctx - d->n_ref, 1u), d->kv16 && !own);
    mark(d, DEC_T_ATTN);
    watch(d, DEC_IN_ATTN_OUT, il, d->att, n, c);
    op_dec_linear(d->ops, d->att, w.o, y, r, n, c, c);
    mark(d, DEC_T_ATTN_OUT);
}

// y = (r +) down(silu(gate xn) * (up xn)) with the dense matrices of the layer
void dense_ffn(decoder * d, const layer_w & w, gbuf xn, gbuf r, gbuf y, uint32_t n) {
    const uint32_t c = d->n_embd;
    if (n == 1) {
        op_dec_ffn_in_step(d->ops, xn, w.up, w.gate, w.up, w.gate, d->sel, d->gt, c, w.n_ff, 0, 1);
    } else {
        const gweight in[2] = { w.up, w.gate };
        const gbuf out[2] = { d->u, d->gt };
        op_dec_linears(d->ops, xn, in, out, 2, n, c, w.n_ff);
        op_dec_swiglu(d->ops, d->gt, d->u, d->gt, n, w.n_ff);
    }
    mark(d, DEC_T_FFN_IN);
    watch(d, DEC_IN_FFN_DOWN, (uint32_t) (&w - d->layers.data()), d->gt, n, w.n_ff);
    op_dec_linear(d->ops, d->gt, w.down, y, r, n, w.n_ff, c);
    mark(d, DEC_T_FFN_OUT);
}

// down = the selected experts of a prefill, on the selections grouped by expert
void routed(decoder * d, const layer_w & w, gbuf xn, gbuf sel, uint32_t n) {
    op_dec_group(d->ops, xn, sel, d->xg, n);
    mark(d, DEC_T_ROUTE);
    op_dec_routed_in(d->ops, d->xg, w.up_e, w.gate_e, d->u, d->gt, n);
    mark(d, DEC_T_FFN_IN);
    watch(d, DEC_IN_EXPERT_DOWN, (uint32_t) (&w - d->layers.data()), d->gt, (uint32_t) dec_grouped_rows(d->ops, n), d->n_ff_exp);
    op_dec_routed_out(d->ops, d->gt, w.down_e, d->down, n);
    mark(d, DEC_T_FFN_OUT);
}

// y = (r +) the weighted sum of down (+ sh)
void mix(decoder * d, gbuf wsel, gbuf sh, gbuf r, gbuf y, uint32_t n) {
    op_dec_mix(d->ops, d->down, wsel, sh, r, y, n);
    mark(d, DEC_T_FFN_OUT);
}

// y = (r +) routed experts + shared expert, the router run already
void moe_routed(decoder * d, const layer_w & w, gbuf xn, gbuf r, gbuf y, uint32_t n) {
    const uint32_t c = d->n_embd, f = d->n_ff_exp;
    if (n > 1) {
        routed(d, w, xn, d->sel, n);
        dense_ffn(d, w, xn, {}, d->sh, n);
        mix(d, d->wsel, d->sh, r, y, n);
        return;
    }
    mark(d, DEC_T_ROUTE);
    op_dec_ffn_in_step(d->ops, xn, w.up_e, w.gate_e, w.up, w.gate, d->sel, d->gt, c, f, d->n_used, d->n_used + w.n_ff / f);
    mark(d, DEC_T_FFN_IN);
    op_dec_moe_out_step(d->ops, d->gt, w.down_e, w.down, d->sel, d->wsel, r, y, f, w.n_ff);
    mark(d, DEC_T_FFN_OUT);
}

void moe(decoder * d, const layer_w & w, gbuf xn, gbuf r, gbuf y, uint32_t n) {
    op_dec_router(d->ops, xn, w.router, d->log, d->sel, d->wsel, n);
    moe_routed(d, w, xn, r, y, n);
}

// A decode step fuses each norm with the op after it; the backend gives the same bits either way.
void layer(decoder * d, uint32_t il, gbuf x, gbuf y, uint32_t n, uint32_t pos0) {
    const layer_w & w = d->layers[il];
    if (d->keep_picks) d->sel = at(d->picks, (size_t) il * n * d->n_used);
    if (n == 1 && !d->dash) {
        const uint32_t r = cache_row(d, pos0);
        op_dec_attn_in_step(d->ops, x, w.attn_norm, d->xn, w.q, w.k, w.v, rotation(d), d->q, cache(d, d->kc, il, r), cache(d, d->vc, il, r), pos0);
        mark(d, DEC_T_QKV);
        attend(d, il, x, d->x1, n, pos0);
    } else {
        op_dec_rmsnorm(d->ops, x, w.attn_norm, d->xn, n);
        watch(d, DEC_IN_ATTN, il, d->xn, n, d->n_embd);
        attention(d, il, d->xn, x, d->x1, n, pos0);
    }
    if (w.router.b.id) {
        op_dec_norm_router(d->ops, d->x1, w.ffn_norm, d->xn, w.router, d->log, d->sel, d->wsel, n);
        watch(d, DEC_IN_FFN, il, d->xn, n, d->n_embd);
        moe_routed(d, w, d->xn, d->x1, y, n);
    } else {
        op_dec_rmsnorm(d->ops, d->x1, w.ffn_norm, d->xn, n);
        watch(d, DEC_IN_FFN, il, d->xn, n, d->n_embd);
        dense_ffn(d, w, d->xn, d->x1, y, n);
    }
}

// n positions from pos0 on, embeddings in hidden(0); leaves the logits of the last one
void forward(decoder * d, uint32_t n, uint32_t pos0) {
    for (uint32_t il = 0; il < d->n_layer; il++) layer(d, il, hidden(d, il), hidden(d, il + 1), n, pos0);
    if (d->watch && n > 1) {
        op_dec_rmsnorm(d->ops, hidden(d, d->n_layer), d->out_norm, d->xn, n);
        watch(d, DEC_IN_HEAD, d->n_layer, d->xn, n, d->n_embd);
    }
    op_dec_norm_linear_step(d->ops, at(hidden(d, d->n_layer), (size_t) (n - 1) * d->n_embd), d->out_norm, d->hn, d->head, d->logits, d->n_vocab);
    mark(d, DEC_T_HEAD);
    d->n_pos = pos0 + n;
}

void seq_free(gpu * g, dec_seq & s) {
    for (gbuf * b : { &s.kc, &s.vc, &s.rows, &s.ikc, &s.kbar }) { gpu_free(g, *b); *b = {}; }
}

// the buffers of a sequence of up to n_ctx positions, all or none
void seq_alloc(const decoder * d, dec_seq & s) {
    const size_t L = d->n_layer, rows = dec_rows(s.n_ctx), kv = L * rows * d->n_embd * (d->kv16 ? 2 : 4);
    std::vector<std::pair<gbuf *, size_t>> need = { { &s.kc, kv }, { &s.vc, kv } };
    if (d->dash) need.insert(need.end(), { { &s.rows, rows * DASH_DIM * 4 }, { &s.ikc, L * rows * DASH_DIM * 4 }, { &s.kbar, L * (s.n_ctx / DASH_BLOCK + 1) * DASH_DIM * 4 } });
    for (auto & [b, bytes] : need) {
        *b = gpu_try_alloc(d->g, bytes);
        if (b->id) continue;
        seq_free(d->g, s);
        s.n_ctx = 0;
        throw gpu_error("not enough GPU memory for the cache of a sequence");
    }
}

// With routed attention the longest sequence takes 4 GB: a cache has dec_seq_start positions and grows. With a window
// it has n_ctx as opened, or the prompt and the window.

// room for a prefill of n positions, the first n_ref of them the prompt, and what comes after it, the contents dropped;
// a much larger cache is given back
void seq_fit(decoder * d, uint32_t n, uint32_t n_ref) {
    if (!d->dash && !d->win) return;
    const uint32_t need = std::min(d->n_seq, d->dash ? n + 1 : std::max(n, std::min(n_ref, n) + d->win));
    const uint32_t want = std::min(d->n_seq, (uint32_t) dec_rows(d->dash ? std::max(dec_seq_start, n + dec_seq_start / 4) : std::max(d->n_open, need)));
    if (d->n_ctx >= need && d->n_ctx <= 2 * want) return;
    seq_free(d->g, *d);
    d->n_ctx = want;
    seq_alloc(d, *d);
}

// room for the next position of s
void seq_grow(const decoder * d, dec_seq & s) {
    if (!d->dash || s.n_pos < s.n_ctx || s.n_pos >= d->n_seq) return;
    dec_seq t;
    t.n_ctx = std::min(d->n_seq, 2 * s.n_ctx);
    seq_alloc(d, t);
    const size_t c = (size_t) d->n_embd * (d->kv16 ? 2 : 4), from = dec_rows(s.n_ctx), to = dec_rows(t.n_ctx);
    const auto copy = [&](gbuf a, gbuf b, size_t row) {
        for (size_t il = 0; il < d->n_layer; il++) gpu_copy(d->g, { a.id, a.offset + il * from * row }, { b.id, b.offset + il * to * row }, s.n_pos * row);
    };
    try {
        copy(s.kc, t.kc, c);
        copy(s.vc, t.vc, c);
        copy(s.ikc, t.ikc, DASH_DIM * 4);
        for (uint32_t il = 0; il < d->n_layer; il++) gpu_copy(d->g, kbar(&s, il), kbar(&t, il), (size_t) (s.n_pos / DASH_BLOCK) * DASH_DIM * 4);
        gpu_copy(d->g, s.rows, t.rows, (size_t) s.n_pos * DASH_DIM * 4);
        seq_free(d->g, s);
    } catch (...) {   // a GPU job failed
        seq_free(d->g, t);
        throw;
    }
    s.n_ctx = t.n_ctx; s.kc = t.kc; s.vc = t.vc; s.rows = t.rows; s.ikc = t.ikc; s.kbar = t.kbar;
}

// the page coordinates of ids: rotation rows and query pages of every position, page ranges of the prompt's blocks
bool coords(decoder * d, const int32_t * ids, uint32_t n, uint32_t n_ref, std::string & err) {
    n_ref = std::min(n_ref, n);
    std::vector<uint8_t> img(n_ref);
    const auto now = std::make_shared<dec_pages>();
    for (uint32_t i = 0; i < n_ref; i++) img[i] = ids[i] == d->image_id;
    if (!page_layout_build(ids, img.data(), n_ref, d->page_id, DASH_BLOCK, now->lay, err)) return false;
    const page_layout & l = now->lay;
    now->has_page.assign(l.n_pages + 1, 0);
    for (size_t b = 0; b < l.blk_min.size(); b++)
        for (int32_t p = l.blk_min[b]; p >= 0 && p <= l.blk_max[b]; p++) now->has_page[p] = 1;
    std::vector<float> tab((size_t) n * 128);
    std::vector<int32_t> qp(n);
    for (uint32_t t = 0; t < n_ref; t++) {
        rope_row(d, l.tok[t], l.page[t], &tab[(size_t) t * 128]);
        qp[t] = route_page(*now, l.query_page[t]);
    }
    d->cur = page_cursor_start(l);
    for (uint32_t t = n_ref; t < n; t++) {   // generated positions: the decode state machine
        page_advance(l, d->cur, ids[t], d->page_id);
        rope_row(d, d->cur.tok, d->cur.page, &tab[(size_t) t * 128]);
        qp[t] = route_page(*now, page_query(l, d->cur));
    }
    d->cur_before = d->cur;
    std::vector<int32_t> pg;
    for (size_t b = 0; b < l.blk_min.size(); b++) { pg.push_back(l.blk_min[b]); pg.push_back(l.blk_max[b]); }
    if (pg.size() > d->pages_cap) {
        gpu_free(d->g, d->pages);
        d->pages = {};
        d->pages_cap = 0;
        d->pages = gpu_alloc(d->g, pg.size() * 4);
        d->pages_cap = pg.size();
    }
    gpu_write(d->g, d->pages, pg.data(), pg.size() * 4);
    gpu_write(d->g, d->rows, tab.data(), tab.size() * 4);
    d->of = now;
    gpu_write(d->g, d->qp, qp.data(), qp.size() * 4);
    return true;
}

// a decode step, row i of it: the next position of s holds id, its rotation row and query page
void step_coords(decoder * d, dec_seq * s, int32_t id, uint32_t i) {
    s->cur_before = s->cur;
    page_advance(s->of->lay, s->cur, id, d->page_id);
    float row[128];
    rope_row(d, s->cur.tok, s->cur.page, row);
    const int32_t qp = route_page(*s->of, page_query(s->of->lay, s->cur));
    gpu_write(d->g, at(s->rows, (size_t) s->n_pos * 128), row, sizeof row);
    gpu_write(d->g, at(d->qp, i), &qp, 4);
}

} // namespace

decoder * dec_open(gpu * g, const gguf_file & lm, gbuf lm_buf, const gguf_file & mm, gbuf mm_buf, uint32_t n_ctx, bool keep_stages, std::string & err,
                   bool kv_f16) {
    std::string_view arch;
    int64_t n_layer = 0, n_embd = 0, n_head = 0, n_vocab = 0, n_expert = 0, n_used = 0, n_dense = 0, n_ff = 0, n_ff_exp = 0, n_shared = 0;
    float eps = 0;
    lm.get_str("general.architecture", arch);
    const std::string p = std::string(arch) + ".";
    if (!lm.get_int(p + "block_count", n_layer) || !lm.get_int(p + "embedding_length", n_embd) || !lm.get_int(p + "attention.head_count", n_head) ||
        !lm.get_int(p + "vocab_size", n_vocab) || !lm.get_int(p + "expert_count", n_expert) || !lm.get_int(p + "expert_used_count", n_used) ||
        !lm.get_int(p + "leading_dense_block_count", n_dense) || !lm.get_int(p + "feed_forward_length", n_ff) ||
        !lm.get_int(p + "expert_feed_forward_length", n_ff_exp) || !lm.get_int(p + "expert_shared_count", n_shared) ||
        !lm.get_f32(p + "attention.layer_norm_rms_epsilon", eps)) {
        err = "the language model lacks a hyperparameter of the decoder";
        return nullptr;
    }
    // a window bounds the cache, so the sequence may be as long as the model's context
    int64_t window = 0, n_seq = n_ctx;
    lm.get_int(p + "attention.sliding_window", window);
    if (window > 0 && !lm.get_int(p + "context_length", n_seq)) {
        err = "the language model has a sliding window but no context length";
        return nullptr;
    }
    // the one shape of the four models; the kernels are written for its widths
    const int64_t n_ffs = n_shared * n_ff_exp, hd = n_head > 0 ? n_embd / n_head : 0;
    if (n_ctx == 0 || n_layer < 1 || n_embd != 1280 || n_ff != 6848 || n_ff_exp != 896 || n_ffs != 1792 || n_vocab % 32 || n_expert != 64 ||
        n_used < 1 || n_used > 7 || hd != 128 || window < 0 || n_seq < 1) {
        err = "the language model has a shape the decoder does not support";
        return nullptr;
    }

    // routed attention: the reference's block, window and budgets, as the kernels have them
    int64_t dash_block = 0;
    const std::string pd = p + "attention.dash.", pr = p + "rope.page2d.";
    const bool dash = lm.get_int(pd + "block_size", dash_block);
    if (dash) {
        int64_t local = 0, top_m = 0, top_k = 0, dim = 0;
        std::string_view stage0, freq;
        lm.get_int(pd + "local_blocks", local); lm.get_int(pd + "top_m", top_m); lm.get_int(pd + "top_k", top_k); lm.get_int(pd + "index_dim", dim);
        lm.get_str(pd + "stage0", stage0); lm.get_str(pr + "token_freq_mode", freq);
        if (dash_block != DASH_BLOCK || local != DASH_LOCAL || top_m != DASH_TOP_M || top_k != DASH_KEEP || dim != DASH_DIM || hd != 128 || stage0 != "head_cls" ||
            freq != "resample" || window != 0 || n_ctx > 4096 * DASH_BLOCK) {
            err = "the language model's routed attention has a form the decoder does not support";
            return nullptr;
        }
    }

    std::unique_ptr<decoder, void (*)(decoder *)> d(new decoder, dec_close);   // closed if an allocation fails
    d->g = g;
    d->n_ctx = (uint32_t) std::min<int64_t>(n_ctx, n_seq); d->n_layer = (uint32_t) n_layer; d->n_embd = (uint32_t) n_embd; d->n_head = (uint32_t) n_head; d->n_vocab = (uint32_t) n_vocab;
    d->n_expert = (uint32_t) n_expert; d->n_used = (uint32_t) n_used; d->n_ff_exp = (uint32_t) n_ff_exp;
    d->win = (uint32_t) window; d->n_seq = (uint32_t) n_seq;
    d->eps = eps;
    d->keep = keep_stages;
    d->kv16 = kv_f16;

    const uint64_t c = n_embd;
    auto tensor = [&](const gguf_file & f, gbuf file, const std::string & name, uint32_t type, std::vector<uint64_t> dims) -> gweight {
        const gguf_tensor * t = f.tensor(name);
        if (!t || t->type != type || (t->dims != dims && !(dims.size() == 1 && t->count() == dims[0]))) {
            if (err.empty()) err = "tensor " + name + " is missing or has an unexpected type or shape";
            return {};
        }
        return gpu_tensor(g, file, *t);
    };
    auto mat = [&](const std::string & name, uint64_t n_in, uint64_t n_out, uint64_t n_mat = 1) -> gweight {
        if (!err.empty()) return {};
        const gguf_tensor * t = lm.tensor(name);
        std::string why;
        if (!t) why = "is missing";
        else if (is_weight_matrix(*t, n_in, n_out, n_mat, why) && !dec_ops_reads(t->type)) why = std::string("is ") + tensor_type_name(t->type) + ", which this backend cannot run yet";
        if (!why.empty()) { err = "tensor " + name + " " + why; return {}; }
        return gpu_tensor(g, lm_buf, *t);
    };
    err.clear();
    for (int64_t il = 0; il < n_layer; il++) {
        const std::string b = "blk." + std::to_string(il) + ".";
        const bool moe = il >= n_dense;
        const char * sfx = moe ? "_shexp.weight" : ".weight";
        layer_w w;
        w.attn_norm = tensor(lm, lm_buf, b + "attn_norm.weight", TENSOR_F32, { c });
        w.q = mat(b + "attn_q.weight", c, c);
        w.k = mat(b + "attn_k.weight", c, c);
        w.v = mat(b + "attn_v.weight", c, c);
        w.o = mat(b + "attn_output.weight", c, c);
        w.ffn_norm = tensor(lm, lm_buf, b + "ffn_norm.weight", TENSOR_F32, { c });
        w.n_ff = (uint32_t) (moe ? n_ffs : n_ff);
        w.gate = mat(b + "ffn_gate" + sfx, c, w.n_ff);
        w.up = mat(b + "ffn_up" + sfx, c, w.n_ff);
        w.down = mat(b + "ffn_down" + sfx, w.n_ff, c);
        if (moe) {
            w.router = tensor(lm, lm_buf, b + "ffn_gate_inp.weight", TENSOR_F32, { c, (uint64_t) n_expert });
            w.gate_e = mat(b + "ffn_gate_exps.weight", c, n_ff_exp, n_expert);
            w.up_e = mat(b + "ffn_up_exps.weight", c, n_ff_exp, n_expert);
            w.down_e = mat(b + "ffn_down_exps.weight", n_ff_exp, c, n_expert);
        }
        if (dash) {
            w.dq = tensor(lm, lm_buf, b + "dash_q.weight", TENSOR_BF16, { c, DASH_DIM });
            w.dk = tensor(lm, lm_buf, b + "dash_k.weight", TENSOR_BF16, { c, DASH_DIM });
            w.dq_norm = tensor(lm, lm_buf, b + "dash_q_norm.weight", TENSOR_F32, { DASH_DIM });
            w.dk_norm = tensor(lm, lm_buf, b + "dash_k_norm.weight", TENSOR_F32, { DASH_DIM });
            w.dhead = tensor(lm, lm_buf, b + "dash_head.weight", TENSOR_F32, { DASH_DIM });
        }
        d->layers.push_back(w);
    }
    d->tok_embd = mat("token_embd.weight", c, n_vocab);
    d->head = mat("output.weight", c, n_vocab);
    d->out_norm = tensor(lm, lm_buf, "output_norm.weight", TENSOR_F32, { c });
    d->separator = tensor(mm, mm_buf, "v.view_seperator", TENSOR_F32, { c });
    // DeepSeek-OCR-2 has no newline, and no plan of it a newline slot: the binding only has to be valid
    d->newline = mm.tensor("v.image_newline") ? tensor(mm, mm_buf, "v.image_newline", TENSOR_F32, { c }) : d->separator;
    if (!err.empty()) return nullptr;

    d->dash = dash;
    if (dash) d->n_ctx = std::min(d->n_ctx, dec_seq_start);
    d->n_open = d->n_ctx;
    seq_alloc(d.get(), *d);

    if (dash) {
        uint64_t n_s = 0, n_f = 0, n_t = 0, n_p = 0;
        const float * sc = (const float *) lm.get_arr(pd + "scale", GGUF_F32, n_s), * fl = (const float *) lm.get_arr(pd + "floor", GGUF_F32, n_f);
        const float * it = (const float *) lm.get_arr(pr + "inv_freq_token", GGUF_F32, n_t), * ip = (const float *) lm.get_arr(pr + "inv_freq_page", GGUF_F32, n_p);
        int64_t img = -1, pg = -1, mod = 0;
        float sigma = 0;
        if (!sc || !fl || !it || !ip || n_s != (uint64_t) n_layer || n_f != (uint64_t) n_layer || n_t + n_p != 64 || !lm.get_int(pd + "image_token_id", img) ||
            !lm.get_int(pd + "page_token_id", pg) || !lm.get_int(pr + "page_mod", mod) || !lm.get_f32(pd + "sigma", sigma) ||
            !lm.get_f32(pd + "norm_epsilon", d->dash_eps) || sigma <= 0) {
            err = "the language model lacks a key of its routed attention";
            return nullptr;
        }
        d->dash = true;
        d->image_id = (int32_t) img; d->page_id = (int32_t) pg;
        d->inv_sigma = (float) (1.0 / sigma);
        for (int64_t il = 0; il < n_layer; il++) {
            d->idx_scale.push_back((float) (sc[il] / std::sqrt((double) DASH_DIM)));
            d->floor.push_back(fl[il]);
        }
        d->prope.inv_tok.assign(it, it + n_t);
        d->prope.inv_page.assign(ip, ip + n_p);
        d->prope.page_mod = (int32_t) mod;
    }

    // Angles in double from the definition, pos * base^(-j / half), then cos and sin rounded once to f32: the
    // table is the float64 reference rounded to f32.
    // With the routed attention the rows follow the page coordinates, and each sequence has its own.
    const uint32_t half = (uint32_t) hd / 2;
    std::vector<float> tab(dash ? 0 : (size_t) n_seq * half * 2);
    for (uint32_t pos = 0; pos < n_seq && !dash; pos++) {
        for (uint32_t j = 0; j < half; j++) {
            const double ang = pos * std::pow(ROPE_BASE, -(double) j / half);
            tab[((size_t) pos * half + j) * 2] = (float) std::cos(ang);
            tab[((size_t) pos * half + j) * 2 + 1] = (float) std::sin(ang);
        }
    }
    if (!dash) {
        d->rope = gpu_alloc(g, tab.size() * 4);
        gpu_write(g, d->rope, tab.data(), tab.size() * 4);
    }

    d->hn = gpu_alloc(g, c * 4);
    d->logits = gpu_alloc(g, (size_t) n_vocab * 4);
    d->id = gpu_alloc(g, 4);
    d->slot1 = gpu_alloc(g, 8);
    d->ban = gpu_alloc(g, 4);
    d->ops = dec_ops_open(g, { d->n_embd, d->n_head, d->n_expert, d->n_used, d->n_ff_exp, d->eps, kv_f16, d->dash });
    reserve(d.get(), 1);
    return d.release();
}

void dec_close(decoder * d) {
    if (!d) return;
    gpu * g = d->g;
    for (gbuf b : d->scratch) gpu_free(g, b);
    for (gbuf b : { d->rope, d->hn, d->logits, d->id, d->slot1, d->ban, d->seq_logits, d->seq_ids, d->seq_slots, d->seq_ban }) gpu_free(g, b);
    seq_free(g, *d);
    gpu_free(g, d->pages);
    dec_ops_close(d->ops);
    delete d;
}

uint32_t dec_n_embd(const decoder * d) { return d->n_embd; }
uint32_t dec_n_vocab(const decoder * d) { return d->n_vocab; }
uint32_t dec_n_layer(const decoder * d) { return d->n_layer; }
uint32_t dec_n_max(const decoder * d) { return d->n_end; }

void dec_reserve(decoder * d, uint32_t n) { reserve(d, std::min(n, d->dash || d->win ? d->n_seq : d->n_ctx)); }

bool dec_prefill(decoder * d, const prompt_plan & plan, gbuf global, gbuf tiles, std::string & err) {
    return dec_prefill_forced(d, plan, global, tiles, (uint32_t) plan.slots.size(), err);
}

bool dec_prefill_forced(decoder * d, const prompt_plan & plan, gbuf global, gbuf tiles, uint32_t n_ref, std::string & err) {
    const size_t n = plan.slots.size();
    const uint32_t most = d->dash || d->win ? d->n_seq : d->n_ctx;
    if (n == 0 || n > most) { err = "the prompt has " + std::to_string(n) + " positions, the context holds " + std::to_string(most); return false; }
    // one global view per separator: with several pages they follow each other in the buffer
    const int32_t n_views = std::max<int32_t>(1, (int32_t) std::count_if(plan.slots.begin(), plan.slots.end(), [](const prompt_slot & s) { return s.kind == SLOT_SEPARATOR; }));
    for (const prompt_slot & s : plan.slots) {
        const bool ok = s.index >= 0 &&
                        (s.kind == SLOT_TOKEN ? (uint32_t) s.index < d->n_vocab :
                         s.kind == SLOT_GLOBAL ? global.id != 0 && s.index < n_views * plan.n_global * plan.n_global :
                         s.kind == SLOT_LOCAL ? tiles.id != 0 : s.kind == SLOT_NEWLINE || s.kind == SLOT_SEPARATOR);
        if (!ok) {
            err = s.kind == SLOT_LOCAL && tiles.id == 0 ? "the prompt has tile features but no tile buffer was given" : "the prompt has a slot outside its sources";
            return false;
        }
    }
    reserve(d, (uint32_t) n);
    d->n_pos = 0;
    d->pending = -1;
    seq_fit(d, (uint32_t) n, n_ref);
    if (d->dash && !coords(d, plan.ids.data(), (uint32_t) n, n_ref, err)) return false;
    begin(d, n_ref);
    embed(d, plan, global, tiles, hidden(d, 0));
    forward(d, (uint32_t) n, 0);
    d->pending = -1;
    d->warm = false;
    return true;
}

int32_t dec_next(decoder * d, const int32_t * banned, size_t n_banned) {
    gpu * g = d->g;
    if (n_banned > d->ban_cap) {
        gpu_free(g, d->ban);
        d->ban_cap = 2 * n_banned;
        d->ban = gpu_alloc(g, d->ban_cap * 4);
    }
    if (n_banned) gpu_write(g, d->ban, banned, n_banned * 4);
    // a step is recorded once the step before it made the allocations a step needs
    const bool record = d->pending >= 0 && d->warm && !d->prof;
    if (d->pending >= 0) {
        if (d->n_pos == d->n_end) return -1;
        seq_grow(d, *d);
        const uint32_t slot[2] = { SLOT_TOKEN, (uint32_t) d->pending };
        gpu_write(g, d->slot1, slot, sizeof slot);
        if (d->dash) step_coords(d, d, d->pending, 0);
        if (record) gpu_record_begin(g);
        embed_slots(d, d->slot1, {}, {}, hidden(d, 0), 1);
        forward(d, 1, d->n_pos);
        d->warm = true;
    }
    op_dec_argmax(d->ops, d->logits, d->ban, (uint32_t) n_banned, d->id, d->n_vocab);
    mark(d, DEC_T_ARGMAX);
    if (record) gpu_record_end(g);
    gpu_read(g, d->id, &d->pending, 4);
    return d->pending;
}

dec_seq * dec_seq_open(decoder * d) {
    std::unique_ptr<dec_seq> s(new dec_seq);
    s->n_ctx = d->n_open;
    seq_alloc(d, *s);
    return s.release();
}

void dec_seq_close(gpu * g, dec_seq * s) {
    if (!s) return;
    seq_free(g, *s);
    gpu_free(g, s->pages);
    delete s;
}

void dec_seq_swap(decoder * d, dec_seq * s) {
    std::swap(static_cast<dec_seq &>(*d), *s);
    d->warm = false;
}

uint32_t dec_seqs_max() { return DEC_SEQS; }
gbuf     dec_seqs_logits(decoder * d) { return d->seq_logits; }

namespace {

// buffers of steps of n sequences, whose keys number n_keys at most
void seqs_reserve(decoder * d, uint32_t n, uint32_t n_keys) {
    gpu * g = d->g;
    reserve(d, n);
    op_dec_seqs_reserve(d->ops, n, n_keys);
    if (n <= d->seq_cap) return;
    for (gbuf b : { d->seq_logits, d->seq_ids, d->seq_slots }) gpu_free(g, b);
    d->seq_cap = 0;
    d->seq_logits = gpu_alloc(g, dec_rows(n) * d->n_vocab * 4);
    d->seq_ids = gpu_alloc(g, n * 4);
    d->seq_slots = gpu_alloc(g, n * 8);
    d->seq_cap = n;
}

// layer() for a step: row i is the next position of sequence i
void seqs_layer(decoder * d, uint32_t il, gbuf x, gbuf y, dec_seq * const * s, uint32_t n) {
    const layer_w & w = d->layers[il];
    const uint32_t c = d->n_embd;
    op_dec_rmsnorm(d->ops, x, w.attn_norm, d->xn, n);
    // k and v of the rows, and the router's keys: in buffers of the feed-forward part, free here
    const gweight in[3] = { w.q, w.k, w.v };
    const gbuf out[3] = { d->q, d->down, d->sh };
    op_dec_linears(d->ops, d->xn, in, out, 3, n, c, c);
    if (d->dash) {
        const gweight rw[2] = { w.dq, w.dk };
        const gbuf ro[2] = { d->iq, d->u };
        op_dec_linears(d->ops, d->xn, rw, ro, 2, n, c, DASH_DIM);
    }
    mark(d, DEC_T_QKV);
    dec_cache_at at[DEC_SEQS];
    dec_dash_at da[DEC_SEQS];
    for (uint32_t i = 0; i < n; i++) {
        const size_t layer = (size_t) il * dec_rows(s[i]->n_ctx) * c * (d->kv16 ? 2 : 4);
        if (d->dash) {
            da[i] = { { s[i]->kc.id, s[i]->kc.offset + layer }, { s[i]->vc.id, s[i]->vc.offset + layer }, ikc(s[i], il, 0), kbar(s[i], il), s[i]->rows, s[i]->pages,
                      s[i]->n_pos, (uint32_t) s[i]->of->lay.blk_min.size() };
            continue;
        }
        at[i] = { { s[i]->kc.id, s[i]->kc.offset + layer }, { s[i]->vc.id, s[i]->vc.offset + layer }, s[i]->n_pos, s[i]->n_ref,
                  d->win ? s[i]->n_ref + d->win : UINT32_MAX, std::max(s[i]->n_ctx - s[i]->n_ref, 1u) };
    }
    if (d->dash) op_dec_dash_seqs(d->ops, d->q, d->down, d->sh, d->iq, d->u, w.dq_norm, w.dk_norm, w.dhead, d->qp, d->dsel, da,
                                  { d->idx_scale[il], d->floor[il], d->inv_sigma }, d->att, n, d->dash_eps, d->kv16);
    else op_dec_seqs_attn(d->ops, d->rope, d->q, d->down, d->sh, at, d->att, n, d->kv16);
    mark(d, DEC_T_ATTN);
    op_dec_linear(d->ops, d->att, w.o, d->x1, x, n, c, c);
    mark(d, DEC_T_ATTN_OUT);
    if (w.router.b.id) {
        op_dec_norm_router(d->ops, d->x1, w.ffn_norm, d->xn, w.router, d->log, d->sel, d->wsel, n);
        moe_routed(d, w, d->xn, d->x1, y, n);
    } else {
        op_dec_rmsnorm(d->ops, d->x1, w.ffn_norm, d->xn, n);
        dense_ffn(d, w, d->xn, d->x1, y, n);
    }
}

} // namespace

void dec_seqs_next(decoder * d, dec_seq * const * s, uint32_t n, const dec_ban * ban, int32_t * id) {
    gpu * g = d->g;
    std::vector<dec_seq *> in;
    std::vector<uint32_t> of, ban_end;
    std::vector<int32_t> bans;
    for (uint32_t i = 0; i < n; i++) {
        id[i] = -1;
        if (s[i]->pending < 0 || s[i]->n_pos == s[i]->n_end) continue;
        in.push_back(s[i]);
        of.push_back(i);
        if (ban) bans.insert(bans.end(), ban[i].ids, ban[i].ids + ban[i].n);
        ban_end.push_back((uint32_t) bans.size());
    }
    n = (uint32_t) in.size();
    if (n == 0) return;
    for (dec_seq * q : in) seq_grow(d, *q);
    if (n == 1) {   // the step of one sequence, recorded as long as it is the same one
        const bool warm = d->warm && d->alone == in[0];
        const dec_seq before = *in[0];
        dec_seq_swap(d, in[0]);
        d->warm = warm;
        try {
            id[of[0]] = dec_next(d, bans.data(), bans.size());
        } catch (...) {
            dec_seq_swap(d, in[0]);
            *in[0] = before;
            throw;
        }
        const bool ran = d->warm;
        dec_seq_swap(d, in[0]);
        d->warm = ran;
        d->alone = in[0];
        d->seq_warm = 0;
        return;
    }
    uint32_t n_keys = 0;
    for (const dec_seq * q : in) n_keys = std::max(n_keys, q->n_ctx);
    seqs_reserve(d, n, n_keys);
    if (bans.size() > d->seq_ban_cap) {
        gpu_free(g, d->seq_ban);
        d->seq_ban_cap = 0;
        d->seq_ban = gpu_alloc(g, 2 * bans.size() * 4);
        d->seq_ban_cap = 2 * bans.size();
    }
    if (bans.size()) gpu_write(g, d->seq_ban, bans.data(), bans.size() * 4);
    std::vector<uint32_t> slots;
    for (const dec_seq * q : in) { slots.push_back(SLOT_TOKEN); slots.push_back((uint32_t) q->pending); }
    gpu_write(g, d->seq_slots, slots.data(), slots.size() * 4);
    // the cursors move with the step: one that throws is taken again
    std::vector<std::pair<page_cursor, page_cursor>> before;
    if (d->dash) for (uint32_t i = 0; i < n; i++) {
        before.push_back({ in[i]->cur, in[i]->cur_before });
        step_coords(d, in[i], in[i]->pending, i);
    }
    std::vector<int32_t> got(n);
    try {
        const bool record = n <= d->seq_warm && !d->prof;
        if (record) gpu_record_begin(g);
        op_dec_embed(d->ops, d->seq_slots, d->tok_embd, {}, {}, d->newline, d->separator, hidden(d, 0), n);
        mark(d, DEC_T_EMBED);
        for (uint32_t il = 0; il < d->n_layer; il++) seqs_layer(d, il, hidden(d, il), hidden(d, il + 1), in.data(), n);
        op_dec_rmsnorm(d->ops, hidden(d, d->n_layer), d->out_norm, d->xn, n);
        op_dec_linear(d->ops, d->xn, d->head, d->seq_logits, {}, n, d->n_embd, d->n_vocab);
        mark(d, DEC_T_HEAD);
        op_dec_seqs_argmax(d->ops, d->seq_logits, d->seq_ban, ban_end.data(), d->seq_ids, n, d->n_vocab);
        mark(d, DEC_T_ARGMAX);
        if (record) gpu_record_end(g);
        gpu_read(g, d->seq_ids, got.data(), n * 4);
        d->seq_warm = std::max(n, record ? d->seq_warm : 0);
    } catch (...) {
        for (size_t i = 0; i < before.size(); i++) { in[i]->cur = before[i].first; in[i]->cur_before = before[i].second; }
        throw;
    }
    for (uint32_t i = 0; i < n; i++) { in[i]->n_pos++; in[i]->pending = id[of[i]] = got[i]; }
    d->warm = false;
}

void dec_replace(decoder * d, int32_t token) { d->pending = token; }
void dec_seq_replace(dec_seq * s, int32_t token) { s->pending = token; }

void dec_rewind(decoder * d, int32_t token) {
    d->n_pos--;
    d->cur = d->cur_before;
    d->pending = token;
}

gbuf dec_logits(decoder * d) { return d->logits; }
gbuf dec_hidden(decoder * d, uint32_t il) { return d->hid[il + 1]; }
gbuf dec_cache(decoder * d, uint32_t il, bool values) { return cache(d, values ? d->vc : d->kc, il, 0); }
uint32_t dec_cache_row(const decoder * d, uint32_t pos) { return cache_row(d, pos); }
gbuf dec_picks(decoder * d) { return d->sel; }

void dec_keep_picks(decoder * d) {
    const uint32_t n = d->cap;
    d->keep_picks = true;
    d->cap = 0;
    reserve(d, n);
}

gbuf dec_layer_picks(decoder * d, uint32_t il, uint32_t n) {
    return d->keep_picks && d->layers[il].router.b.id ? at(d->picks, (size_t) il * n * d->n_used) : gbuf();
}

uint32_t dec_n_used(const decoder * d) { return d->n_used; }

void dec_watch(decoder * d, dec_watcher w) { d->watch = std::move(w); }
gbuf dec_picks_rows(decoder * d) { return dec_group_rows(d->ops); }
uint32_t dec_n_expert(const decoder * d) { return d->n_expert; }
uint32_t dec_n_dense(const decoder * d) {
    uint32_t n = 0;
    while (n < d->n_layer && !d->layers[n].router.b.id) n++;
    return n;
}

void dec_embed(decoder * d, const prompt_plan & plan, gbuf global, gbuf tiles, gbuf y) {
    reserve(d, (uint32_t) plan.slots.size());
    embed(d, plan, global, tiles, y);
}

void dec_linear(decoder * d, uint32_t il, dec_weight w, gbuf x, gbuf y, uint32_t n) {
    const layer_w & l = d->layers[il];
    op_dec_linear(d->ops, x, w == DEC_ATTN_Q ? l.q : w == DEC_ATTN_K ? l.k : w == DEC_ATTN_V ? l.v : l.o, y, {}, n, d->n_embd, d->n_embd);
}

void dec_rope(decoder * d, gbuf x, uint32_t n) { op_dec_rope(d->ops, rotation(d), x, {}, n, 0); }

void dec_attn_core(decoder * d, gbuf q, gbuf k, gbuf v, gbuf y, uint32_t n, uint32_t n_ref) {
    attn_core(d, q, k, v, y, n, 0, std::min(n_ref, n), UINT32_MAX, false);
}

void dec_attn(decoder * d, uint32_t il, gbuf xn, gbuf y, uint32_t n, uint32_t n_ref) {
    reserve(d, n);
    begin(d, n_ref);
    attention(d, il, xn, {}, y, n, 0);
}

void dec_ffn(decoder * d, uint32_t il, gbuf xn, gbuf y, uint32_t n) {
    reserve(d, n);
    dense_ffn(d, d->layers[il], xn, {}, y, n);
}

void dec_router(decoder * d, uint32_t il, gbuf xn, gbuf logits, gbuf ids, gbuf w, uint32_t n) {
    op_dec_router(d->ops, xn, d->layers[il].router, logits, ids, w, n);
}

void dec_routed(decoder * d, uint32_t il, gbuf xn, gbuf ids, gbuf w, gbuf y, uint32_t n) {
    reserve(d, n);
    routed(d, d->layers[il], xn, ids, n);
    mix(d, w, {}, {}, y, n);
}

void dec_moe(decoder * d, uint32_t il, gbuf xn, gbuf y, uint32_t n) {
    reserve(d, n);
    moe(d, d->layers[il], xn, {}, y, n);
}

void dec_layer(decoder * d, uint32_t il, gbuf x, gbuf y, uint32_t n, uint32_t n_ref) {
    reserve(d, n);
    begin(d, n_ref);
    layer(d, il, x, y, n, 0);
}

bool dec_dash_coords(decoder * d, const std::vector<int32_t> & ids, uint32_t n_ref, std::string & err) {
    if (!d->dash) { err = "the decoder has no routed attention"; return false; }
    reserve(d, (uint32_t) ids.size());
    return coords(d, ids.data(), (uint32_t) ids.size(), n_ref, err);
}

void dec_dash_router(decoder * d, uint32_t il, gbuf xn, gbuf iq, gbuf ik, uint32_t n) { router_vectors(d, d->layers[il], xn, iq, ik, n, 0); }

void dec_dash_route(decoder * d, uint32_t il, gbuf iq, gbuf ik, gbuf sel, gbuf z, uint32_t n) { route(d, il, iq, ik, sel, z, n, 0); }

void dec_dash_attn(decoder * d, gbuf q, gbuf k, gbuf v, gbuf sel, gbuf y, uint32_t n) { op_dec_dash_attn(d->ops, q, k, v, sel, y, n, 0, false); }

gbuf dec_dash_sel(decoder * d) { return d->dsel; }

void dec_final_norm(decoder * d, gbuf x, gbuf y, uint32_t n) { op_dec_rmsnorm(d->ops, x, d->out_norm, y, n); }

void dec_head(decoder * d, gbuf x, gbuf logits, uint32_t n) { op_dec_linear(d->ops, x, d->head, logits, {}, n, d->n_embd, d->n_vocab); }

void dec_profile(decoder * d, bool on) {
    d->prof = on;
    if (on) std::fill(d->prof_ms, d->prof_ms + DEC_T_COUNT, 0.0);
}

double dec_profile_ms(const decoder * d, dec_stage s) { return d->prof_ms[s]; }

const char * dec_stage_name(dec_stage s) {
    static const char * const names[DEC_T_COUNT] = { "embedding", "norm + q k v + rope", "attention", "attention output + residual", "norm + router + top-k",
                                                     "ffn up + gate + silu", "ffn down + sum + residual", "final norm + head", "greedy choice" };
    return names[s];
}

} // namespace eng
