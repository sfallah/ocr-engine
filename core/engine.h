// One page through the whole model: image in, text out. Unlimited-OCR and Unlimited-OCR-2 read several pages as one
// document.
// Views of 1024 pixels and of the model's tile size are set
// up (640, in DeepSeek-OCR-2 768), which covers the release's default tiled mode and its Base mode. DeepSeek-OCR's
// Tiny and Large views are set up on their first page.
#pragma once

#include "guard.h"
#include "image.h"
#include "plan.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace eng {

struct engine;

struct ocr_params {
    std::string prompt = "<image>\nFree OCR.";
    image_mode  mode;
    int         max_new_tokens = INT32_MAX;   // beyond the model's own limit on the sequence (dec_n_max)
    ngram_guard guard;   // over prompt + output; off unless set
    // the guard's window for several pages, 0 for guard.window. Unlimited-OCR-2: the guard sees the output only
    int         guard_window_pages = 0;
    std::string prompt_pages;            // Unlimited-OCR: the prompt for several pages, empty for prompt
    page_mode   pages = PAGES_AUTO;      // tiles for one page, one view a page for several, as the release's crop_mode None
    bool        page_guard = true;       // as many <PAGE> in the output as in the prompt
    int         max_page_tokens = 0;     // of the page guard: a page longer than this ends, 0 = no limit
};

struct ocr_result {
    std::string          text;   // decoded as the release does: special tokens kept, end marker cut, stripped (Unlimited-OCR-2: not stripped)
    std::vector<int32_t> ids;    // generated tokens, the end token included if it was reached
    int    n_prompt = 0;
    bool   hit_limit = false;
    double preprocess_ms = 0, encode_ms = 0, prefill_ms = 0, first_token_ms = 0, decode_ms = 0;   // wall
};

// n_ctx is the number of positions the decoder's cache holds: the longest sequence, or for a model with a
// sliding window the longest prompt plus the window. 0 sizes it for the model's largest page and output; for a
// document of Unlimited-OCR it then grows to the document.
// kv_f16 = 1 keeps that cache in f16 (dec_open): half the memory and faster decoding, outside the reference regime;
// 0 keeps the f32 cache of the reference regime. -1 is the model's default: f32 for Unlimited-OCR-2, f16 otherwise.
engine * engine_open(const std::string & lm_path, const std::string & mmproj_path, uint32_t n_ctx, std::string & err, int kv_f16 = -1);
void     engine_close(engine * e);

// What the model's release runs with: its tiled mode, its prompt, its repetition guard, its output limit.
// The output limits are the HF infer()'s, both the model's context_length:
// DeepSeek-OCR: "Free OCR.", n-grams of 35 over the whole sequence, context_length (8192) new tokens.
// DeepSeek-OCR-2: the same, with tiles of 768.
// Unlimited-OCR: "document parsing.", n-grams of 35 within the last 128 ids, prompt and output together up to
// context_length (32768), the HF max_length. Several pages: "Multi page parsing.", the last 1024 ids.
// Unlimited-OCR-2: "Multi page parsing." after a "<PAGE><image>" a page, n-grams of 35 within the last 128 generated
// ids (1024 for several pages), the page guard with 20000 tokens a page, up to the context (n_ctx, 32768 by default
// of the model's 131072).
ocr_params engine_defaults(const engine * e);

// A mode of the model card by name into p (image_mode_named), or auto: tiles for one page, one view a page for
// several. Only DeepSeek-OCR has tiny, small and large; engine_ocr refuses any mode not named so, except
// for Unlimited-OCR-2, which ignores the mode.
bool engine_mode(const engine * e, const std::string & name, ocr_params & p, std::string & err);

bool engine_ocr(engine * e, const image_u8 & img, const ocr_params & p, ocr_result & out, std::string & err);
// The pages of one document; Unlimited-OCR and Unlimited-OCR-2 take more than one. Unlimited-OCR gives every page of
// several one 1024 view, with prompt_pages and guard_window_pages; PAGES_TILES is refused for them.
bool engine_ocr_pages(engine * e, const std::vector<image_u8> & pages, const ocr_params & p, ocr_result & out, std::string & err);

// Many documents, up to places of them decoded together, each with the result it has alone.
struct ocr_job {
    std::vector<image_u8> pages;
    ocr_params            p;
    uint64_t              id = 0;
};
// The next document into job, or false if there is none now; idle: none is being read, and false ends the run.
using ocr_next = std::function<bool(ocr_job & job, bool idle)>;
// A document is read, or failed with err; they end in any order. decode_ms counts the steps shared with others.
using ocr_done = std::function<void(uint64_t id, bool ok, ocr_result & r, const std::string & err)>;
// After every token of a document, with its ids so far; false stops it, and it ends as failed, "stopped".
using ocr_token = std::function<bool(uint64_t id, const std::vector<int32_t> & ids)>;
// A document without room on the GPU waits until another ends, and fails only if it has none alone. places is at most engine_places_max().
void     engine_ocr_many(engine * e, uint32_t places, const ocr_next & next, const ocr_done & done, const ocr_token & token = nullptr);
uint32_t engine_places_max();

// The text of generated ids, without the end token, not stripped; whether a result's text is stripped
std::string engine_text(const engine * e, const int32_t * ids, size_t n);
bool        engine_strips(const engine * e);

// whether the model's release turns an image by its EXIF orientation (image_load's orient); Unlimited-OCR-2 does not
bool engine_orient(const engine * e);
// page is the <PAGE> its page guard counts, -1 for a model without that guard
struct token_ids { int32_t eos, page, n_vocab; };
token_ids engine_token_ids(const engine * e);
// reads documents of several pages, not only single pages
bool engine_documents(const engine * e);

// ---- for tests
// [rows][n_embd], the features of the global views the decoder got in the last run; empty before a run and for
// Unlimited-OCR-2
std::vector<float> engine_features(engine * e, size_t rows);
// after a run with max_new_tokens = 0 it holds the prompt, and the caller steps it (dec.h)
struct decoder;
struct gpu;
decoder * engine_decoder(engine * e);
gpu *     engine_gpu(engine * e);
// The prompt of the last run and ids after it in one prefill. Of ids that a run generated the last one is no position
// yet; without it the prefill leaves the logits of the run's last step.
bool engine_replay(engine * e, const std::vector<int32_t> & ids, std::string & err);

} // namespace eng
