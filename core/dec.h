// The language model of DeepSeek-OCR as a stage of the backend: prompt embeddings, prefill, greedy decoding over
// a KV cache. One sequence. Reference regime: weights as stored, f32 activations, f32 cache.
//
// A position gets the same bits whether it is computed in a prefill of many positions or in a decode step:
// every dot product over the weights has one summation order per backend, whichever kernel computes it, and so have
// the sums of the attention, where the position alone decides which keys a chain holds and in which order. The
// matrix kernels of a prefill and the streaming kernels of a decode step both compute exactly that. The orders are
// in the backends' kernels (backends/metal/kernels/dec.metal, backends/cuda/ops_dec.cu); the ops are core/ops_dec.h.
//
// A model with a sliding window (attention.sliding_window = W in its file) attends from a generated position to
// the prompt and to the last W positions, itself among them; inside the prompt attention is causal. Either way
// the keys of a position are summed in position order.
//
// A model with routed attention (attention.dash.* in its file, Unlimited-OCR-2) attends from a position to the 128
// before it and itself, and to at most 12 blocks of 32 positions further back that a router picks per layer
// (ops_dec.h). Positions are rotated by their page coordinates (pages.h); the host writes the rows of the prompt
// before a prefill and the row of a generated position before its step. Prefill and decode run the same kernels.
#pragma once

#include "backend.h"
#include "plan.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace eng {

struct decoder;

// lm and mm are the language-model and mmproj files, bound as lm_buf and mm_buf; both must stay open.
// n_ctx is the number of positions the cache holds: without a window that is the longest sequence. With a window
// the cache keeps the prompt and, in the rows after it, a ring of the latest positions; a prompt that leaves W rows
// lets the sequence grow to the context_length of the model.
// keep_stages gives the output of every layer of a prefill its own buffer, for tests. kv_f16 keeps the cache in f16:
// every key and value rounded once, to nearest even, when it is computed; outside the reference regime.
decoder * dec_open(gpu * g, const gguf_file & lm, gbuf lm_buf, const gguf_file & mm, gbuf mm_buf, uint32_t n_ctx, bool keep_stages, std::string & err,
                   bool kv_f16 = false);
void      dec_close(decoder * d);

uint32_t dec_n_embd(const decoder * d);
uint32_t dec_n_vocab(const decoder * d);
uint32_t dec_n_layer(const decoder * d);
uint32_t dec_n_max(const decoder * d);     // positions the sequence that a prefill started can grow to
void     dec_reserve(decoder * d, uint32_t n);   // scratch for a prefill of n positions, which makes it itself otherwise
// The cache holds n_ctx positions from here on, if that is more than it does, and the sequence is gone. Only a model
// with a window grows: its position table covers the whole context.
void     dec_grow(decoder * d, uint32_t n_ctx);

// Starts the sequence with the positions of the plan. global is [n_global^2][n_embd], the features of the global
// view; tiles is [tiles * n_local^2][n_embd], or none for a plan without tiles.
bool dec_prefill(decoder * d, const prompt_plan & plan, gbuf global, gbuf tiles, std::string & err);

// The most likely token after the sequence that is not in banned (sorted, as ngram_banned leaves it), ties to
// the lower id. The token becomes the next position. -1 if the sequence is at its end or every token is banned.
int32_t dec_next(decoder * d, const int32_t * banned, size_t n_banned);

// ---- several sequences. The decoder computes on one, its own; a dec_seq holds another that waits. A dec_seq outlives
// its decoder: another one opened on the same files with the same n_ctx goes on with it.
struct dec_seq;
dec_seq * dec_seq_open(decoder * d);                // empty; its cache as large as the decoder's, but with routed attention it grows
void      dec_seq_close(gpu * g, dec_seq * s);
void      dec_seq_swap(decoder * d, dec_seq * s);   // the decoder's sequence and s change places

struct dec_ban { const int32_t * ids = nullptr; size_t n = 0; };   // sorted, as dec_next takes them

// dec_next for n waiting sequences in one step, the same bits for each whatever the others are: id[i] follows s[i], -1
// as dec_next's. Each has its first token (dec_next before the swap). ban none or n of them; n up to dec_seqs_max().
// If it throws gpu_error the sequences are as before it, and id is not set.
void     dec_seqs_next(decoder * d, dec_seq * const * s, uint32_t n, const dec_ban * ban, int32_t * id);
uint32_t dec_seqs_max();
gbuf     dec_seqs_logits(decoder * d);   // [n][n_vocab] of that step if it had more than one sequence, for tests

// ---- for tests

// A prefill whose positions from n_ref on are generated ones, as teacher forcing computes them in one pass; the
// plan must fit the cache. With n_ref >= n_ctx no position ever is one: the window is off for the sequence.
bool dec_prefill_forced(decoder * d, const prompt_plan & plan, gbuf global, gbuf tiles, uint32_t n_ref, std::string & err);
extern uint32_t dec_seq_start;   // positions a cache with routed attention starts with, before it grows
// The token the last dec_next chose becomes token: a guard forced it.
void dec_replace(decoder * d, int32_t token);
void dec_seq_replace(dec_seq * s, int32_t token);   // the same for a waiting sequence
// Takes back the latest position, which held token: the next dec_next computes it again.
void dec_rewind(decoder * d, int32_t token);

// [n_vocab], of the position the next token is chosen from
gbuf dec_logits(decoder * d);
// [n][n_embd] after layer il of the last prefill; needs keep_stages
gbuf dec_hidden(decoder * d, uint32_t il);
// [n_ctx][n_embd], the keys (rotated) or the values of layer il (f16 with kv_f16), and the row that holds a position
gbuf     dec_cache(decoder * d, uint32_t il, bool values);
uint32_t dec_cache_row(const decoder * d, uint32_t pos);
// [n][n_used] u32, the experts of the last routing, the best first
gbuf dec_picks(decoder * d);
// From the next prefill on the experts of every layer are kept: those of layer il in the last pass, which had n
// positions (a decode step 1); none for a dense layer.
void     dec_keep_picks(decoder * d);
gbuf     dec_layer_picks(decoder * d, uint32_t il, uint32_t n);
uint32_t dec_n_used(const decoder * d);

// Calibration: a prefill calls the watcher with the input of every matrix a quantizer may touch, rows x width of x,
// which holds them during the call only. il is the layer, for the head the number of layers.
enum dec_input {
    DEC_IN_ATTN,         // q, k, v
    DEC_IN_ATTN_OUT,
    DEC_IN_FFN,          // up and gate of the dense FFN, or of the shared and the routed experts: dec_picks has the experts
    DEC_IN_FFN_DOWN,     // of the dense FFN or the shared expert
    DEC_IN_EXPERT_DOWN,  // of the routed experts, a row per selection: row dec_picks_rows[position][rank]
    DEC_IN_HEAD,
};
using dec_watcher = std::function<void(dec_input what, uint32_t il, gbuf x, uint32_t rows, uint32_t width)>;
void     dec_watch(decoder * d, dec_watcher w);   // none switches it off
gbuf     dec_picks_rows(decoder * d);
uint32_t dec_n_expert(const decoder * d);
uint32_t dec_n_dense(const decoder * d);          // leading layers without routed experts

// The stages on their own. They use the sequence state: start a new sequence afterwards. Positions are 0..n-1,
// generated ones from n_ref on. A token-major buffer of the caller holds dec_rows(n) rows. One row runs the
// kernels of a decode step, more rows those of a prefill.
inline size_t dec_rows(size_t n) { return (n + 15) / 16 * 16; }

enum dec_weight { DEC_ATTN_Q, DEC_ATTN_K, DEC_ATTN_V, DEC_ATTN_OUT };

void dec_embed(decoder * d, const prompt_plan & plan, gbuf global, gbuf tiles, gbuf y);
void dec_linear(decoder * d, uint32_t il, dec_weight w, gbuf x, gbuf y, uint32_t n);
void dec_rope(decoder * d, gbuf x, uint32_t n);                                   // in place
void dec_attn_core(decoder * d, gbuf q, gbuf k, gbuf v, gbuf y, uint32_t n, uint32_t n_ref);   // q and k rotated, k and v f32
void dec_attn(decoder * d, uint32_t il, gbuf xn, gbuf y, uint32_t n, uint32_t n_ref);          // without the residual
void dec_ffn(decoder * d, uint32_t il, gbuf xn, gbuf y, uint32_t n);              // dense layer: its FFN; MoE layer: the shared expert
void dec_router(decoder * d, uint32_t il, gbuf xn, gbuf logits, gbuf ids, gbuf w, uint32_t n);   // [n][n_expert], [n][n_used] u32, [n][n_used]
void dec_routed(decoder * d, uint32_t il, gbuf xn, gbuf ids, gbuf w, gbuf y, uint32_t n);        // prefill kernels for any n
void dec_moe(decoder * d, uint32_t il, gbuf xn, gbuf y, uint32_t n);
void dec_layer(decoder * d, uint32_t il, gbuf x, gbuf y, uint32_t n, uint32_t n_ref);
// Routed attention (a file with attention.dash keys, Unlimited-OCR-2). The page coordinates of the sequence ids,
// positions from n_ref on generated ones: dec_layer, dec_attn and the stages below use them, a prefill sets its own.
bool dec_dash_coords(decoder * d, const std::vector<int32_t> & ids, uint32_t n_ref, std::string & err);
// the router's queries and keys [dec_rows(n)][128] of layer il from the normed rows xn, normed and rotated
void dec_dash_router(decoder * d, uint32_t il, gbuf xn, gbuf iq, gbuf ik, uint32_t n);
// the summaries of the blocks of the keys ik [n][128], then the selections of the queries iq: sel [n] dash_sel,
// z none or [n][n / 32 rounded up] the scores of every query's remote blocks
void dec_dash_route(decoder * d, uint32_t il, gbuf iq, gbuf ik, gbuf sel, gbuf z, uint32_t n);
// the attention of the rotated queries q over the keys k and values v [n][n_embd] (position = row) of the selections sel
void dec_dash_attn(decoder * d, gbuf q, gbuf k, gbuf v, gbuf sel, gbuf y, uint32_t n);
// [n] dash_sel, the selections of the last layer run
gbuf dec_dash_sel(decoder * d);

void dec_final_norm(decoder * d, gbuf x, gbuf y, uint32_t n);
void dec_head(decoder * d, gbuf x, gbuf logits, uint32_t n);                      // [n][n_vocab]

// GPU time by stage. While on, every stage is its own command buffer.
enum dec_stage { DEC_T_EMBED, DEC_T_QKV, DEC_T_ATTN, DEC_T_ATTN_OUT, DEC_T_ROUTE, DEC_T_FFN_IN, DEC_T_FFN_OUT, DEC_T_HEAD, DEC_T_ARGMAX, DEC_T_COUNT };

void         dec_profile(decoder * d, bool on);     // switching it on clears the times
double       dec_profile_ms(const decoder * d, dec_stage s);
const char * dec_stage_name(dec_stage s);

} // namespace eng
