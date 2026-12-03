// One page through the whole model: image in, text out. Views of 1024 pixels and of the model's tile size are set
// up (640, in DeepSeek-OCR-2 768), which covers the release's default tiled mode and its Base mode.
#pragma once

#include "guard.h"
#include "image.h"

#include <cstdint>
#include <string>
#include <vector>

namespace eng {

struct engine;

struct ocr_params {
    std::string prompt = "<image>\nFree OCR.";
    image_mode  mode;
    int         max_new_tokens = INT32_MAX;   // beyond the model's own limit on the sequence (dec_n_max)
    ngram_guard guard;   // over prompt + output; off unless set
};

struct ocr_result {
    std::string          text;   // decoded as the release does: special tokens kept, end marker cut, stripped
    std::vector<int32_t> ids;    // generated tokens, the end token included if it was reached
    int    n_prompt = 0;
    bool   hit_limit = false;
    double preprocess_ms = 0, encode_ms = 0, prefill_ms = 0, first_token_ms = 0, decode_ms = 0;   // wall
};

// n_ctx is the number of positions the decoder's cache holds: the longest sequence, or for a model with a
// sliding window the longest prompt plus the window. 0 sizes it for the model's largest page and output.
// kv_f16 keeps that cache in f16 (dec_open): half the memory and faster decoding, outside the reference regime;
// false keeps the f32 cache of the reference regime.
engine * engine_open(const std::string & lm_path, const std::string & mmproj_path, uint32_t n_ctx, std::string & err, bool kv_f16 = true);
void     engine_close(engine * e);

// What the model's release runs with: its tiled mode, its prompt, its repetition guard, its output limit.
// The output limits are the HF infer()'s, both the model's context_length:
// DeepSeek-OCR: "Free OCR.", n-grams of 35 over the whole sequence, context_length (8192) new tokens.
// DeepSeek-OCR-2: the same, with tiles of 768.
// Unlimited-OCR: "document parsing.", n-grams of 35 within the last 128 ids, prompt and output together up to
// context_length (32768), the HF max_length.
ocr_params engine_defaults(const engine * e);

bool engine_ocr(engine * e, const image_u8 & img, const ocr_params & p, ocr_result & out, std::string & err);

} // namespace eng
