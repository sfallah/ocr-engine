#include "engine.h"

#include "dec.h"
#include "enc_clip.h"
#include "enc_qwen.h"
#include "enc_sam.h"
#include "plan.h"
#include "tok.h"

#include <chrono>
#include <cstdint>

namespace eng {

struct engine {
    gguf_file lm, mm;
    gpu *     g = nullptr;
    gbuf      lm_buf, mm_buf, pixels, tile_pixels;
    size_t    tile_bytes = 0;
    int       min_tiles = 2, max_tiles = 9;   // of a page, from the mmproj
    int       tile = 640;                     // pixels per side of a tile
    bool      v2 = false;                     // DeepSeek-OCR-2: the Qwen2 tower in place of CLIP, no newlines in the image sequence
    uint32_t  window = 0;                     // sliding window of the decoder, 0 = none
    uint32_t  ctx_len = 0;                    // context_length of the language model
    tokenizer tok;
    enc_sam   sam;
    enc_clip  clip;
    enc_qwen  qwen;
    decoder * dec = nullptr;
    uint32_t  n_ctx = 0;
};

static const uint32_t max_tiles = 32;   // the most any model of the family makes
static const int      max_text = 256;   // prompt tokens around the image that the automatic context allows for

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

engine * engine_open(const std::string & lm_path, const std::string & mmproj_path, uint32_t n_ctx, std::string & err, bool kv_f16) {
    engine * e = new engine;
    bool ok = e->lm.open(lm_path, err) && e->mm.open(mmproj_path, err) && e->tok.load(e->lm, err);
    if (ok) {
        int64_t v = 0;
        std::string_view arch, proj;
        if (e->mm.get_str("clip.projector_type", proj) && proj == "deepseekocr2") {
            e->v2 = true;
            e->tile = 768;
            e->max_tiles = 6;   // of the release's dynamic_preprocess(); the file has no limits
        }
        if (e->mm.get_int("clip.vision.preproc_min_tiles", v)) e->min_tiles = (int) v;
        if (e->mm.get_int("clip.vision.preproc_max_tiles", v)) e->max_tiles = (int) v;
        if (e->lm.get_str("general.architecture", arch) && e->lm.get_int(std::string(arch) + ".attention.sliding_window", v)) e->window = (uint32_t) v;
        if (!e->lm.get_int(std::string(arch) + ".context_length", v) || v < 1) { err = "the language model has no context length"; ok = false; }
        e->ctx_len = (uint32_t) v;
        if (e->max_tiles > (int) max_tiles) { err = "the model makes more tiles than the engine is set up for"; ok = false; }
        // a page of n tiles in one column has 110 n tile positions; the global view and its separator add 273.
        // DeepSeek-OCR-2: 144 a tile and 257.
        const uint32_t n_prompt = (e->v2 ? 144 * e->max_tiles + 257 : 110 * e->max_tiles + 273) + max_text;
        if (n_ctx == 0) n_ctx = (n_prompt + (e->window ? e->window : e->ctx_len) + 15) / 16 * 16;
        e->n_ctx = n_ctx;
    }
    ok = ok && (e->g = gpu_open(err)) != nullptr;
    if (ok) {
        e->lm_buf = gpu_map(e->g, e->lm, err);
        e->mm_buf = gpu_map(e->g, e->mm, err);
        ok = e->lm_buf.id && e->mm_buf.id;
    }
    // the 1024 view, and tiles up to the largest grid the preprocessing makes
    if (e->v2) {
        const uint32_t n = (uint32_t) e->max_tiles;
        ok = ok && enc_sam_init(e->sam, e->g, e->mm, e->mm_buf, { { 1024, 1 }, { 768, n } }, false, err) &&
                   enc_qwen_init(e->qwen, e->g, e->mm, e->mm_buf, { { 256, 1 }, { 144, n } }, false, err);
    } else {
        ok = ok && enc_sam_init(e->sam, e->g, e->mm, e->mm_buf, { { 1024, 1 }, { 640, max_tiles } }, false, err) &&
                   enc_clip_init(e->clip, e->g, e->mm, e->mm_buf, { { 256, 1 }, { 100, max_tiles } }, false, err);
    }
    if (ok) {
        e->pixels = gpu_alloc(e->g, 3ull * 1024 * 1024 * 4);
    }
    ok = ok && (e->dec = dec_open(e->g, e->lm, e->lm_buf, e->mm, e->mm_buf, n_ctx, false, err, kv_f16)) != nullptr;
    if (!ok) { engine_close(e); return nullptr; }
    return e;
}

ocr_params engine_defaults(const engine * e) {
    ocr_params p;
    p.mode.image_size = e->tile;
    p.guard.n = 35;
    if (e->window) {   // the sequence limit of the decoder is the context length, as HF's max_length
        p.prompt = "<image>document parsing.";
        p.guard.window = 128;
    } else {
        p.max_new_tokens = (int) e->ctx_len;   // HF's max_new_tokens
    }
    return p;
}

void engine_close(engine * e) {
    if (!e) return;
    if (e->dec) dec_close(e->dec);
    if (e->g) {
        enc_clip_free(e->clip);
        enc_qwen_free(e->qwen);
        enc_sam_free(e->sam);
        gpu_close(e->g);
    }
    delete e;
}

bool engine_ocr(engine * e, const image_u8 & img, const ocr_params & p, ocr_result & out, std::string & err) {
    out = ocr_result();
    double t0 = now_ms();
    image_views views;
    if (!image_preprocess(img, p.mode, views, err, e->min_tiles, e->max_tiles, e->tile)) return false;
    const view_layout layout = { p.mode.base_size, p.mode.image_size, p.mode.crop_mode, views.cols, views.rows, !e->v2 };
    prompt_plan plan;
    if (!build_prompt(e->tok, p.prompt, &layout, plan, err)) return false;
    out.n_prompt = (int) plan.ids.size();
    if (plan.ids.size() + (e->window ? e->window : 1) > e->n_ctx) { err = "the prompt does not fit the context"; return false; }
    dec_reserve(e->dec, (uint32_t) plan.ids.size());   // so the prefill's time has no allocation in it
    out.preprocess_ms = now_ms() - t0;

    t0 = now_ms();
    const uint32_t n_tiles = views.cols * views.rows > 1 ? views.cols * views.rows : 0;
    if (views.global.size() > 3ull * 1024 * 1024 || n_tiles > max_tiles) { err = "view larger than the engine is set up for"; return false; }
    // the views of one size share the encoders' output
    if (n_tiles && views.global_size == views.tile_size) { err = "a tiled mode needs a global view larger than its tiles"; return false; }
    gpu_write(e->g, e->pixels, views.global.data(), views.global.size() * 4);
    // the second tower: the SAM features of n views of n_pos positions to their rows of the decoder input
    const auto tower = [&](gbuf feat, uint32_t n_pos, uint32_t n) {
        return e->v2 ? enc_qwen_run(e->qwen, feat, n_pos, n, err) : enc_clip_run(e->clip, feat, n_pos, n, err);
    };
    gbuf tiles;
    if (n_tiles) {
        if (views.tiles.size() * 4 > e->tile_bytes) {   // Metal counts a bound buffer in full, so it is only as large as a page needed
            gpu_free(e->g, e->tile_pixels);
            e->tile_bytes = views.tiles.size() * 4;
            e->tile_pixels = gpu_alloc(e->g, e->tile_bytes);
        }
        gpu_write(e->g, e->tile_pixels, views.tiles.data(), views.tiles.size() * 4);
        const uint32_t side = queries_per_side(views.tile_size);
        const gbuf feat = enc_sam_run(e->sam, e->tile_pixels, views.tile_size, n_tiles, err);
        if (!feat.id) return false;
        tiles = tower(feat, side * side, n_tiles);
        if (!tiles.id) return false;
    }
    const uint32_t side = queries_per_side(views.global_size);
    const gbuf feat = enc_sam_run(e->sam, e->pixels, views.global_size, 1, err);
    if (!feat.id) return false;
    const gbuf image = tower(feat, side * side, 1);
    if (!image.id) return false;
    gpu_sync(e->g);
    out.encode_ms = now_ms() - t0;

    t0 = now_ms();
    if (!dec_prefill(e->dec, plan, image, tiles, err)) return false;
    gpu_sync(e->g);
    out.prefill_ms = now_ms() - t0;

    t0 = now_ms();
    std::vector<int32_t> hist = plan.ids, banned;
    const int limit = std::min<int>(p.max_new_tokens, (int) dec_n_max(e->dec) - out.n_prompt);
    bool ended = false;
    while ((int) out.ids.size() < limit && !ended) {
        if (p.guard.n > 0) ngram_banned(p.guard, hist.data(), hist.size(), banned);
        const int32_t id = dec_next(e->dec, banned.data(), banned.size());
        if (id < 0) { err = "no token could be chosen"; return false; }
        if (out.ids.empty()) out.first_token_ms = now_ms() - t0;
        out.ids.push_back(id);
        hist.push_back(id);
        ended = id == e->tok.eos();
    }
    out.decode_ms = now_ms() - t0;
    out.hit_limit = !ended;
    out.text = py_strip(e->tok.decode(out.ids.data(), out.ids.size() - (ended ? 1 : 0)));
    return true;
}

} // namespace eng
