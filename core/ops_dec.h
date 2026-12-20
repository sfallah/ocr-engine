// The kernels of the language-model decoder (dec.h), one set per backend. core/dec.cpp holds the weights, the cache
// and the order of the stages; these ops are its dispatches. Tensors are token-major f32 with dec_rows(n) rows.
// Whatever their kernels, the ops of one backend give a position the same bits in a prefill of many positions and
// in a decode step of one (n == 1); dec.h has the rule.
#pragma once

#include "backend.h"

namespace eng {

struct dec_ops;   // the backend's state of one decoder: its kernels' scratch and bookkeeping

struct dec_dims {
    uint32_t n_embd, n_head, n_expert, n_used, n_ff_exp;
    float    eps;      // of the RMS norms
    bool     kv_f16;   // the cache holds f16 keys and values, else f32
    bool     dash = false;   // routed attention only: no scores of a dense prefill
};

// whether the kernels read matrices of this tensor_type
bool      dec_ops_reads(uint32_t type);
// from one row of n_in weights to the next where gpu_map puts them
size_t    dec_row_bytes(uint32_t type, uint32_t n_in);
dec_ops * dec_ops_open(gpu * g, const dec_dims & dims);
void      dec_ops_close(dec_ops * o);
void      dec_ops_reserve(dec_ops * o, uint32_t n);          // for prefills of up to n positions
size_t    dec_grouped_rows(const dec_ops * o, uint32_t n);   // rows of a buffer of the selections of n tokens grouped by expert
gbuf      dec_group_rows(const dec_ops * o);                 // [n][n_used] u32, the row of each selection there after op_dec_group

// y[t] = the row of slot t (kind, index as u32 pairs): token table, global or tile features, newline, separator
void op_dec_embed(dec_ops * o, gbuf slots, gweight tok, gbuf global, gbuf tiles, gweight newline, gweight separator, gbuf y, uint32_t n);

// y = rmsnorm(x) * gamma over rows of n_embd
void op_dec_rmsnorm(dec_ops * o, gbuf x, gweight gamma, gbuf y, uint32_t n);

// y[n][n_out] = (r +) x W^T, W [n_out][n_in]; r none (id 0) or a tensor like y
void op_dec_linear(dec_ops * o, gbuf x, gweight w, gbuf y, gbuf r, uint32_t n, uint32_t n_in, uint32_t n_out);
// y[i] = x w[i]^T for up to 3 matrices of one shape and n > 1 rows
void op_dec_linears(dec_ops * o, gbuf x, const gweight * w, const gbuf * y, uint32_t m, uint32_t n, uint32_t n_in, uint32_t n_out);

// One token at position pos: xn = rmsnorm(x) * gamma, then q, k, v = xn W^T and q, k rotated (op_dec_rope); xn is
// scratch the backend may leave unwritten. k and v are rows of the cache, in its type: f16 ones hold the values rounded
// as op_dec_store_kv rounds them.
void op_dec_attn_in_step(dec_ops * o, gbuf x, gweight gamma, gbuf xn, gweight wq, gweight wk, gweight wv, gbuf tab, gbuf q, gbuf k, gbuf v, uint32_t pos);

// One token: y[n_out] = rmsnorm(x) * gamma W^T; xn scratch as above
void op_dec_norm_linear_step(dec_ops * o, gbuf x, gweight gamma, gbuf xn, gweight w, gbuf y, uint32_t n_out);

// in place over the heads, NEOX pairs (j, j + head_dim / 2); row t of a and of b (none: a only) is position pos0 + t;
// tab[pos][head_dim / 2] holds (cos, sin)
void op_dec_rope(dec_ops * o, gbuf tab, gbuf a, gbuf b, uint32_t n, uint32_t pos0);

// y[n] from the rotated queries q[n] at positions pos0.. and the cache k, v, which hold position j in row j before
// n_ref and in row n_ref + (j - n_ref) % ring from there on. A query at position i sees min(i + 1, lim) keys: the
// positions before n_ref, then the latest ones up to i. More than one query is a prefill from position 0. k and v
// are f16 with kv16 (one query only), else f32.
void op_dec_attn(dec_ops * o, gbuf q, gbuf k, gbuf v, gbuf y, uint32_t n, uint32_t pos0, uint32_t n_ref, uint32_t lim, uint32_t ring, bool kv16);

// ---- a decode step of several sequences: row i of a tensor belongs to sequence i. Its other ops are those of a prefill
// of n rows; the bits of a row are those of the sequence's own step.

const uint32_t DEC_SEQS = 32;   // sequences of a step at most

struct dec_cache_at {
    gbuf     k, v;                     // the cache of the layer, from its row 0
    uint32_t pos, n_ref, lim, ring;    // as op_dec_attn's
};

// buffers for steps of n sequences with up to n_keys keys each, so that the steps allocate nothing
void op_dec_seqs_reserve(dec_ops * o, uint32_t n, uint32_t n_keys);
// q[i] and k[i] rotated for position pos of sequence i (op_dec_rope), k[i] and v[i] stored in its cache in the cache's
// type, then y[i] = the attention of q[i] over that cache (op_dec_attn). q, k are left rotated.
void op_dec_seqs_attn(dec_ops * o, gbuf tab, gbuf q, gbuf k, gbuf v, const dec_cache_at * at, gbuf y, uint32_t n, bool kv16);
// id[i] = op_dec_argmax of logits[i], its banned ids ban[ban_end[i - 1]] .. ban[ban_end[i] - 1]
void op_dec_seqs_argmax(dec_ops * o, gbuf logits, gbuf ban, const uint32_t * ban_end, gbuf id, uint32_t n, uint32_t n_vocab);

// f16 cache: rows kc, vc = the n rows of k, v rounded to f16, to nearest even; k and v are left holding the rounded
// values
void op_dec_store_kv(dec_ops * o, gbuf k, gbuf v, gbuf kc, gbuf vc, uint32_t n);

// y = silu(g) * u over rows x c, in place allowed
void op_dec_swiglu(dec_ops * o, gbuf g, gbuf u, gbuf y, size_t rows, uint32_t c);

// One token: a[slot][row] = silu(x . wg[row]) * (x . wu[row]) for rows of `rows`. Slot s < n_routed takes the
// matrices sel[s] of the expert stacks wu_e, wg_e; the n_slots - n_routed slots after them take consecutive runs
// of `rows` rows of the dense pair wu, wg.
void op_dec_ffn_in_step(dec_ops * o, gbuf x, gweight wu_e, gweight wg_e, gweight wu, gweight wg, gbuf sel, gbuf a,
                        uint32_t n_in, uint32_t rows, uint32_t n_routed, uint32_t n_slots);

// One token: y[o] = (r +) sum over the selections in rank order of wsel[k] * (a[k] . wd_e[sel[k]][o]) + a[n_used] . wd[o],
// a as op_dec_ffn_in_step leaves it (n_ff per routed slot, then n_ffs for the shared expert)
void op_dec_moe_out_step(dec_ops * o, gbuf a, gweight wd_e, gweight wd, gbuf sel, gbuf wsel, gbuf r, gbuf y, uint32_t n_ff, uint32_t n_ffs);

// logits[n][n_expert] = xn . router (f32), then the n_used best per token, ties to the lower index, and their
// softmax weights: sel [n][n_used] u32, wsel [n][n_used]
void op_dec_router(dec_ops * o, gbuf xn, gweight router, gbuf logits, gbuf sel, gbuf wsel, uint32_t n);
// xn = rmsnorm(x) * gamma (written), then op_dec_router on it
void op_dec_norm_router(dec_ops * o, gbuf x, gweight gamma, gbuf xn, gweight router, gbuf logits, gbuf sel, gbuf wsel, uint32_t n);

// The routed experts of a prefill. group: xg = the rows of xn grouped by the experts sel picked (the backend keeps
// where each selection went); routed_in: a = silu(xg gate_e^T) * (xg up_e^T), u scratch; routed_out:
// down = a down_e^T; mix: y = (r +) sum over the selections in rank order of wsel * down[its row] (+ sh).
// sh and r none or tensors [n][n_embd].
void op_dec_group(dec_ops * o, gbuf xn, gbuf sel, gbuf xg, uint32_t n);
void op_dec_routed_in(dec_ops * o, gbuf xg, gweight up_e, gweight gate_e, gbuf u, gbuf a, uint32_t n);
void op_dec_routed_out(dec_ops * o, gbuf a, gweight down_e, gbuf down, uint32_t n);
void op_dec_mix(dec_ops * o, gbuf down, gbuf wsel, gbuf sh, gbuf r, gbuf y, uint32_t n);

// ---- routed attention (DASH, Unlimited-OCR-2). Blocks of DASH_BLOCK positions; a query at position i attends to the
// window (i - DASH_WINDOW, i] and to at most DASH_KEEP remote blocks b <= i / DASH_BLOCK - DASH_LOCAL that the router
// picks. The cache holds position p in row p.

const uint32_t DASH_BLOCK = 32, DASH_LOCAL = 4, DASH_WINDOW = DASH_BLOCK * DASH_LOCAL, DASH_TOP_M = 16, DASH_KEEP = 12, DASH_DIM = 128;

// the remote blocks a query keeps, ascending, with their bias: what op_dec_dash_route writes, op_dec_dash_attn reads
struct dash_sel {
    uint32_t n;
    uint32_t blk[DASH_KEEP];
    float    bias[DASH_KEEP];
    uint32_t pad[7];
};

// In place over rows of DASH_DIM, a the router's queries, b its keys: rmsnorm with gamma ga, gb (eps), then rotated
// as one head with the rows of tab of positions pos0..
void op_dec_dash_qk(dec_ops * o, gbuf a, gweight ga, gbuf b, gweight gb, gbuf tab, uint32_t n, uint32_t pos0, float eps);

// kbar[blk] for the n_blk blocks from first on: the block's keys (rows of keys) weighted by the softmax over the
// block of key . head / sqrt(DASH_DIM). n_blk may be 0.
void op_dec_dash_summary(dec_ops * o, gbuf keys, gweight head, gbuf kbar, uint32_t first, uint32_t n_blk);

// Per query t (position pos0 + t, router query iq[t]): z = iq . kbar[b] / sqrt(DASH_DIM) for its remote blocks;
// candidates are the remote blocks that hold an image position of the query's page qpage[t] (pages: [n_pages][2]
// int, the first and last page of a block's image positions, -1 for none, blocks past n_pages hold none), every
// remote block if qpage[t] < 0 or none of them is one; the DASH_TOP_M best candidates by z * idx_scale, ties to the
// lower block, entmax-1.5 over them, the first DASH_KEEP kept with bias (log(max(p, floor)) - their mean) * inv_sigma.
// sel[n] dash_sel; z none or [n][n_blocks] f32, written for the remote blocks of each query (tests).
void op_dec_dash_route(dec_ops * o, gbuf iq, gbuf kbar, gbuf pages, gbuf qpage, gbuf sel, gbuf z, uint32_t n, uint32_t pos0, uint32_t n_pages,
                       uint32_t n_blocks, float idx_scale, float floor, float inv_sigma);

// y[n] from the rotated queries q[n] at positions pos0.. over the keys of sel: the kept blocks (each before the
// window), then the window, ascending; score = q . k / sqrt(head_dim) + the block's bias, 0 in the window.
// kv16: k and v are the f16 cache.
void op_dec_dash_attn(dec_ops * o, gbuf q, gbuf k, gbuf v, gbuf sel, gbuf y, uint32_t n, uint32_t pos0, bool kv16);

struct dec_dash_at {
    gbuf     k, v, ik, kbar;     // the caches and summaries of the layer, from their row 0
    gbuf     rows, pages;        // the rotation rows of the sequence's positions; pages of op_dec_dash_route
    uint32_t pos, n_pages;
};

struct dec_dash_scale { float idx_scale, floor, inv_sigma; };

// A step of several sequences with routed attention, row i the next position of sequence i: iq and ik as op_dec_dash_qk
// leaves them, q and k rotated, k, v and ik stored in the caches, the summary of a block the position completes, the
// selection and y[i] = the attention, each as the ops above give it. op_dec_seqs_reserve comes first.
void op_dec_dash_seqs(dec_ops * o, gbuf q, gbuf k, gbuf v, gbuf iq, gbuf ik, gweight gq, gweight gk, gweight head, gbuf qpage, gbuf sel,
                      const dec_dash_at * at, const dec_dash_scale & r, gbuf y, uint32_t n, float eps, bool kv16);

// id[0] = the index of the largest of logits[n] that is not in ban (n_banned sorted ids), ties to the lower index;
// 0xffffffff if all are banned
void op_dec_argmax(dec_ops * o, gbuf logits, gbuf ban, uint32_t n_banned, gbuf id, uint32_t n);

} // namespace eng
