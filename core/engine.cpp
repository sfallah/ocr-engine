#include "engine.h"

#include "dec.h"
#include "enc_clip.h"
#include "enc_qwen.h"
#include "enc_sam.h"
#include "plan.h"
#include "tok.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <deque>

namespace eng {

struct engine {
    gguf_file lm, mm;
    gpu *     g = nullptr;
    gbuf      lm_buf, mm_buf, pixels, tile_pixels;
    size_t    tile_bytes = 0, pixel_bytes = 0;
    bool      all_set_up = false;             // DeepSeek-OCR: the views of Tiny and Large too, from their first page on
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
    uint32_t  n_ctx = 0, n_ctx_open = 0;      // of the decoder now, and as it was opened
    bool      kv_f16 = false;
    bool      views = false;                  // the encoders are set up
    bool      grows = false;                  // n_ctx follows the document, up to the model's context
    prompt_plan plan;                         // of the last run, with its features
    gbuf      image, tiles;
    gbuf      feat;                           // the global views' features of the last run
    bool      dash = false;                   // Unlimited-OCR-2: routed attention, several pages
    int32_t   page_id = -1;
    gbuf      doc_global, doc_tiles;          // the features of a document's pages
    size_t    doc_global_bytes = 0, doc_tiles_bytes = 0;
    std::function<bool(const std::vector<int32_t> &)> token;   // of a document read alone in engine_ocr_many
};

static const uint32_t max_tiles = 32;   // the most any model of the family makes
static const int      max_text = 256;   // prompt tokens around the image that the automatic context allows for

// The encoders and the pixel buffer: the 1024 view, and tiles up to the largest grid the preprocessing makes. With
// all, DeepSeek-OCR's single views of 512 and 1280 too (Small's 640 is the tiles').
static bool set_up_views(engine * e, bool all, std::string & err) {
    e->views = false;
    enc_sam_free(e->sam);
    enc_clip_free(e->clip);
    enc_qwen_free(e->qwen);
    gpu_free(e->g, e->pixels);
    e->pixels = {};
    bool ok;
    if (e->v2) {
        const uint32_t n = (uint32_t) e->max_tiles;
        ok = enc_sam_init(e->sam, e->g, e->mm, e->mm_buf, { { 1024, 1 }, { 768, n } }, false, err) &&
             enc_qwen_init(e->qwen, e->g, e->mm, e->mm_buf, { { 256, 1 }, { 144, n } }, false, err);
    } else {
        std::vector<sam_view> sv = { { 1024, 1 }, { 640, max_tiles } };
        std::vector<clip_view> cv = { { 256, 1 }, { 100, max_tiles } };
        if (all) {
            sv.insert(sv.end(), { { 512, 1 }, { 1280, 1 } });
            cv.insert(cv.end(), { { 64, 1 }, { 400, 1 } });
        }
        ok = enc_sam_init(e->sam, e->g, e->mm, e->mm_buf, sv, false, err) && enc_clip_init(e->clip, e->g, e->mm, e->mm_buf, cv, false, err);
    }
    const uint64_t side = all ? 1280 : 1024;
    e->pixel_bytes = 3 * side * side * 4;
    e->pixels = gpu_try_alloc(e->g, e->pixel_bytes);
    if (ok && !e->pixels.id) { err = "not enough GPU memory for the pixels"; ok = false; }
    e->all_set_up = all && ok;
    e->views = ok;
    return ok;
}

// the encoders and the decoder, at open and again after release()
static bool set_up(engine * e, std::string & err) {
    if (!e->views && !set_up_views(e, false, err)) return false;
    if (!e->dec) e->dec = dec_open(e->g, e->lm, e->lm_buf, e->mm, e->mm_buf, e->n_ctx = e->n_ctx_open, false, err, e->kv_f16);
    return e->dec != nullptr;
}

// the ops of a failed page are over
static void settle(engine * e) {
    try { gpu_sync(e->g); } catch (const gpu_error &) {}
}

// everything a page leaves on the GPU except the model files
static void release(engine * e) {
    settle(e);
    dec_close(e->dec);
    e->dec = nullptr;
    enc_clip_free(e->clip);
    enc_qwen_free(e->qwen);
    enc_sam_free(e->sam);
    for (gbuf * b : { &e->pixels, &e->tile_pixels, &e->doc_global, &e->doc_tiles }) {
        gpu_free(e->g, *b);
        *b = {};
    }
    e->tile_bytes = e->doc_global_bytes = e->doc_tiles_bytes = 0;
    e->image = e->tiles = e->feat = {};
    e->views = e->all_set_up = false;
    e->plan = {};
}

// f() as a run of the engine: out of memory is an error, and the next run sets up anew
template <typename F> static bool run(engine * e, std::string & err, F f) {
    e->feat = {};
    try {
        return set_up(e, err) && f();
    } catch (const gpu_error & x) {
        err = x.what();
    } catch (const std::bad_alloc &) {
        err = "not enough memory";
    }
    release(e);
    return false;
}

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

engine * engine_open(const std::string & lm_path, const std::string & mmproj_path, uint32_t n_ctx, std::string & err, int kv_f16) {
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
        int64_t img = -1, pg = -1;
        const std::string pd = std::string(arch) + ".attention.dash.";
        if (ok && e->lm.get_int(pd + "block_size", v)) {
            e->dash = true;
            e->page_id = e->tok.token_id("<PAGE>");
            if (!e->lm.get_int(pd + "image_token_id", img) || !e->lm.get_int(pd + "page_token_id", pg) || img != e->tok.token_id("<image>") || pg != e->page_id) {
                err = "the routed attention's image and page tokens are not the tokenizer's <image> and <PAGE>";
                ok = false;
            }
            if (n_ctx == 0) n_ctx = std::min<uint32_t>(32768, e->ctx_len);
            if (n_ctx > e->ctx_len) { err = "the context is larger than the model's " + std::to_string(e->ctx_len) + " positions"; ok = false; }
        }
        // a page of n tiles in one column has 110 n tile positions; the global view and its separator add 273.
        // DeepSeek-OCR-2: 144 a tile and 257.
        const uint32_t n_prompt = (e->v2 ? 144 * e->max_tiles + 257 : 110 * e->max_tiles + 273) + max_text;
        e->grows = n_ctx == 0 && e->window;
        if (n_ctx == 0) n_ctx = (n_prompt + (e->window ? e->window : e->ctx_len) + 15) / 16 * 16;
        e->n_ctx_open = n_ctx;
        e->kv_f16 = kv_f16 < 0 ? !e->dash : kv_f16 != 0;
    }
    ok = ok && (e->g = gpu_open(err)) != nullptr;
    if (ok) {
        e->lm_buf = gpu_map(e->g, e->lm, err);
        e->mm_buf = gpu_map(e->g, e->mm, err);
        ok = e->lm_buf.id && e->mm_buf.id;
    }
    ok = ok && run(e, err, [] { return true; });
    if (!ok) { engine_close(e); return nullptr; }
    return e;
}

ocr_params engine_defaults(const engine * e) {
    ocr_params p;
    p.mode.image_size = e->tile;
    p.guard.n = 35;
    if (e->dash) {
        p.prompt = "Multi page parsing.";
        p.guard.window = 128;
        p.guard_window_pages = 1024;
        p.max_page_tokens = 20000;
    } else if (e->window) {   // the sequence limit of the decoder is the context length, as HF's max_length
        p.prompt = "<image>document parsing.";
        p.prompt_pages = "<image>Multi page parsing.";
        p.guard.window = 128;
        p.guard_window_pages = 1024;
    } else {
        p.max_new_tokens = (int) e->ctx_len;   // HF's max_new_tokens
    }
    return p;
}

static bool all_views(const engine * e) { return !e->v2 && !e->window && !e->dash; }

bool engine_mode(const engine * e, const std::string & name, ocr_params & p, std::string & err) {
    if (name == "auto") {
        p.mode = engine_defaults(e).mode;
        p.pages = PAGES_AUTO;
        return true;
    }
    if (!image_mode_named(name, all_views(e), e->tile, p.mode)) { err = "mode " + name + " is not one of this model's"; return false; }
    p.pages = name == "gundam" ? PAGES_TILES : PAGES_BASE;
    return true;
}

static bool known_mode(const engine * e, const image_mode & m) {
    for (const char * name : { "tiny", "small", "base", "large", "gundam" }) {
        image_mode k;
        if (image_mode_named(name, all_views(e), e->tile, k) && k.base_size == m.base_size && k.image_size == m.image_size &&
            k.crop_mode == m.crop_mode) return true;
    }
    return false;
}

void engine_close(engine * e) {
    if (!e) return;
    if (e->dec) dec_close(e->dec);
    if (e->g) {
        enc_clip_free(e->clip);
        enc_qwen_free(e->qwen);
        enc_sam_free(e->sam);
        gpu_free(e->g, e->doc_global);
        gpu_free(e->g, e->doc_tiles);
        gpu_close(e->g);
    }
    delete e;
}

bool engine_orient(const engine * e) { return !e->dash; }

std::vector<float> engine_features(engine * e, size_t rows) {
    if (!e->feat.id) return {};
    std::vector<float> f(rows * dec_n_embd(e->dec));
    gpu_read(e->g, e->feat, f.data(), f.size() * 4);
    return f;
}

decoder * engine_decoder(engine * e) { return e->dec; }
gpu *     engine_gpu(engine * e) { return e->g; }

static bool start(engine * e, const prompt_plan & plan, gbuf image, gbuf tiles, std::string & err) {
    e->plan = plan; e->image = image; e->tiles = tiles;
    return dec_prefill(e->dec, plan, image, tiles, err);
}

static bool replay(engine * e, const std::vector<int32_t> & ids, std::string & err) {
    if (e->plan.ids.empty()) { err = "no run to repeat"; return false; }
    prompt_plan plan = e->plan;
    const uint32_t n_prompt = (uint32_t) plan.ids.size();
    for (int32_t id : ids) {
        plan.ids.push_back(id);
        plan.slots.push_back({ SLOT_TOKEN, id });
    }
    if (e->window && plan.ids.size() > e->n_ctx) {
        e->n_ctx = (uint32_t) std::min<size_t>(dec_rows(plan.ids.size()), e->ctx_len);
        dec_grow(e->dec, e->n_ctx);
    }
    return dec_prefill_forced(e->dec, plan, e->image, e->tiles, n_prompt, err);
}

namespace {

// a sequence that is being generated
struct writing {
    ocr_result           out;
    std::vector<int32_t> hist, banned;   // prompt and output
    ngram_guard          guard;
    int                  limit = 0;
    bool                 ended = false;
    double               t0 = 0;

    bool more() const { return (int) out.ids.size() < limit && !ended; }
    void ban() { if (guard.n > 0) ngram_banned(guard, hist.data(), hist.size(), banned); }
    void add(const engine * e, int32_t id) {
        if (out.ids.empty()) out.first_token_ms = now_ms() - t0;
        out.ids.push_back(id);
        hist.push_back(id);
        ended = id == e->tok.eos();
    }
    void finish(const engine * e) {
        out.decode_ms = now_ms() - t0;
        out.hit_limit = !ended;
        out.text = py_strip(e->tok.decode(out.ids.data(), out.ids.size() - (ended ? 1 : 0)));
    }
};

} // namespace

static bool read_prompt(engine * e, const prompt_plan & plan, gbuf image, gbuf tiles, const ocr_params & p, writing & w, std::string & err);

// one page up to its first token
static bool begin_page(engine * e, const image_u8 & img, const ocr_params & p, writing & w, std::string & err) {
    ocr_result & out = w.out;
    out = ocr_result();
    if (!known_mode(e, p.mode)) { err = "not a mode of this model's card"; return false; }
    // Tiny and Large are set up on their first page, not at open, to save their memory
    if (!p.mode.crop_mode && p.mode.image_size != 1024 && p.mode.image_size != e->tile && !e->all_set_up && !set_up_views(e, true, err)) throw gpu_error(err);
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
    if (views.global.size() * 4 > e->pixel_bytes || n_tiles > max_tiles) { err = "view larger than the engine is set up for"; return false; }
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
    return read_prompt(e, plan, image, tiles, p, w, err);
}

static bool step(engine * e, writing & w, std::string & err) {
    w.ban();
    const int32_t id = dec_next(e->dec, w.banned.data(), w.banned.size());
    if (id < 0) { err = "no token could be chosen"; return false; }
    w.add(e, id);
    if (e->token && !e->token(w.out.ids)) { err = "stopped"; return false; }
    return true;
}

// the prompt through the decoder, and the first token
static bool read_prompt(engine * e, const prompt_plan & plan, gbuf image, gbuf tiles, const ocr_params & p, writing & w, std::string & err) {
    e->feat = image;
    const double t0 = now_ms();
    if (!start(e, plan, image, tiles, err)) return false;
    gpu_sync(e->g);
    w.t0 = now_ms();
    w.out.prefill_ms = w.t0 - t0;
    w.hist = plan.ids;
    w.guard = p.guard;
    w.limit = std::min<int>(p.max_new_tokens, (int) dec_n_max(e->dec) - w.out.n_prompt);
    return !w.more() || step(e, w, err);
}

// then the most likely token the guard allows, up to the end token
static bool write_rest(engine * e, writing & w, std::string & err) {
    while (w.more()) if (!step(e, w, err)) return false;
    w.finish(e);
    return true;
}

static bool ocr_page(engine * e, const image_u8 & img, const ocr_params & p, ocr_result & out, std::string & err) {
    writing w;
    const bool ok = begin_page(e, img, p, w, err) && write_rest(e, w, err);
    out = std::move(w.out);
    return ok;
}

// buf holds at least bytes, its contents dropped
static void grow(gpu * g, gbuf & buf, size_t & cap, size_t bytes) {
    if (bytes <= cap) return;
    gpu_free(g, buf);
    cap = bytes;
    buf = gpu_alloc(g, cap);
}

// Unlimited-OCR, the pages of a document as the release's infer_multi() reads them: a 1024 view a page, each through
// the towers on its own, all at the one <image> of the prompt
static bool ocr_document(engine * e, const std::vector<image_u8> & pages, const ocr_params & p, ocr_result & out, std::string & err) {
    out = ocr_result();
    if (p.pages == PAGES_TILES) { err = "the pages of a document get one view each, tiles are for a single page"; return false; }
    double t0 = now_ms();
    const size_t n = pages.size(), c = dec_n_embd(e->dec), ng = 256;
    prompt_plan plan;
    if (!build_prompt(e->tok, p.prompt_pages.empty() ? p.prompt : p.prompt_pages, std::vector<view_layout>(n, { 1024, 1024, false }), plan, err)) return false;
    out.n_prompt = (int) plan.ids.size();
    // the cache holds the prompt and the window
    const size_t rows = plan.ids.size() + e->window;
    if (rows > e->n_ctx && e->grows && rows <= e->ctx_len) {
        e->n_ctx = (uint32_t) std::min<size_t>(dec_rows(rows), e->ctx_len);
        dec_grow(e->dec, e->n_ctx);
    }
    if (rows > e->n_ctx) {
        err = "the document has " + std::to_string(plan.ids.size()) + " prompt positions and needs " + std::to_string(rows) + ", the context holds " +
              std::to_string(e->grows ? e->ctx_len : e->n_ctx);
        return false;
    }
    dec_reserve(e->dec, (uint32_t) plan.ids.size());
    out.preprocess_ms = now_ms() - t0;

    std::vector<float> glob(n * ng * c);
    for (size_t i = 0; i < n; i++) {
        t0 = now_ms();
        image_views v;
        if (!image_preprocess(pages[i], { 1024, 1024, false }, v, err, e->min_tiles, e->max_tiles, e->tile)) return false;
        out.preprocess_ms += now_ms() - t0;
        t0 = now_ms();
        gpu_write(e->g, e->pixels, v.global.data(), v.global.size() * 4);
        const gbuf feat = enc_sam_run(e->sam, e->pixels, 1024, 1, err);
        const gbuf image = feat.id ? enc_clip_run(e->clip, feat, (uint32_t) ng, 1, err) : gbuf();
        if (!image.id) return false;
        gpu_read(e->g, image, &glob[i * ng * c], ng * c * 4);
        out.encode_ms += now_ms() - t0;
    }
    t0 = now_ms();
    grow(e->g, e->doc_global, e->doc_global_bytes, dec_rows(n * ng) * c * 4);
    gpu_write(e->g, e->doc_global, glob.data(), glob.size() * 4);
    out.encode_ms += now_ms() - t0;

    ocr_params q = p;
    if (p.guard_window_pages > 0) q.guard.window = p.guard_window_pages;
    writing w;
    w.out = std::move(out);
    const bool ok = read_prompt(e, plan, e->doc_global, {}, q, w, err) && write_rest(e, w, err);
    out = std::move(w.out);
    return ok;
}

static bool ocr_pages(engine * e, const std::vector<image_u8> & pages, const ocr_params & p, ocr_result & out, std::string & err) {
    if (!e->dash) {
        if (pages.size() > 1 && e->window) return ocr_document(e, pages, p, out, err);
        if (pages.size() != 1) { err = "the model reads one page at a time"; return false; }
        return ocr_page(e, pages[0], p, out, err);
    }
    out = ocr_result();
    if (pages.empty()) { err = "no page"; return false; }
    double t0 = now_ms();
    const size_t n = pages.size(), c = dec_n_embd(e->dec);
    const bool tiled = p.pages == PAGES_TILES || (p.pages == PAGES_AUTO && n == 1);
    std::vector<image_views> views(n);
    std::vector<view_layout> layouts(n, { 1024, e->tile, true, 1, 1, true });
    prompt_plan plan;
    const auto fits = [&] {
        if (!build_prompt_pages(e->tok, p.prompt, layouts, plan, err)) return false;
        out.n_prompt = (int) plan.ids.size();
        if (plan.ids.size() + 1 <= e->n_ctx) return true;
        err = "the document has " + std::to_string(plan.ids.size()) + " prompt positions, the context holds " + std::to_string(e->n_ctx);
        return false;
    };
    if (!tiled && !fits()) return false;   // one view a page: known before the pages are read
    for (size_t i = 0; i < n; i++) {
        // a page without tiles is padded straight to the global view, as the release does
        const image_mode mode = tiled ? image_mode{ 1024, e->tile, true } : image_mode{ 1024, 1024, false };
        if (!image_preprocess(pages[i], mode, views[i], err, e->min_tiles, e->max_tiles, e->tile)) return false;
        layouts[i] = { 1024, e->tile, true, views[i].cols, views[i].rows, true };
    }
    if (tiled && !fits()) return false;
    dec_reserve(e->dec, (uint32_t) plan.ids.size());
    out.preprocess_ms = now_ms() - t0;

    // Pages through the towers one after the other, their features into the document buffers by way of the host
    // (a copy on the GPU would save the round trip).
    t0 = now_ms();
    const size_t ng = (size_t) plan.n_global * plan.n_global, nl = (size_t) plan.n_local * plan.n_local;
    std::vector<float> glob(n * ng * c), tiles;
    for (size_t i = 0; i < n; i++) {
        const image_views & v = views[i];
        const uint32_t n_tiles = v.cols * v.rows > 1 ? v.cols * v.rows : 0;
        if (n_tiles > max_tiles || v.global_size != 1024) { err = "view larger than the engine is set up for"; return false; }
        if (n_tiles) {
            grow(e->g, e->tile_pixels, e->tile_bytes, v.tiles.size() * 4);
            gpu_write(e->g, e->tile_pixels, v.tiles.data(), v.tiles.size() * 4);
            const gbuf feat = enc_sam_run(e->sam, e->tile_pixels, v.tile_size, n_tiles, err);
            const gbuf t = feat.id ? enc_clip_run(e->clip, feat, (uint32_t) nl, n_tiles, err) : gbuf();
            if (!t.id) return false;
            tiles.resize(tiles.size() + n_tiles * nl * c);
            gpu_read(e->g, t, &tiles[tiles.size() - n_tiles * nl * c], n_tiles * nl * c * 4);
        }
        gpu_write(e->g, e->pixels, v.global.data(), v.global.size() * 4);
        const gbuf feat = enc_sam_run(e->sam, e->pixels, 1024, 1, err);
        const gbuf image = feat.id ? enc_clip_run(e->clip, feat, (uint32_t) ng, 1, err) : gbuf();
        if (!image.id) return false;
        gpu_read(e->g, image, &glob[i * ng * c], ng * c * 4);
        views[i] = image_views();
    }
    grow(e->g, e->doc_global, e->doc_global_bytes, dec_rows(n * ng) * c * 4);
    gpu_write(e->g, e->doc_global, glob.data(), glob.size() * 4);
    if (!tiles.empty()) {
        grow(e->g, e->doc_tiles, e->doc_tiles_bytes, dec_rows(tiles.size() / c) * c * 4);
        gpu_write(e->g, e->doc_tiles, tiles.data(), tiles.size() * 4);
    }
    out.encode_ms = now_ms() - t0;

    t0 = now_ms();
    if (!start(e, plan, e->doc_global, tiles.empty() ? gbuf() : e->doc_tiles, err)) return false;
    gpu_sync(e->g);
    out.prefill_ms = now_ms() - t0;

    // the release's chain on the generated ids: the n-gram guard, the page guard, then the most likely token
    t0 = now_ms();
    ngram_guard ng_guard = p.guard;
    if (n > 1 && p.guard_window_pages > 0) ng_guard.window = p.guard_window_pages;
    page_guard pg;
    pg.expected_pages = p.page_guard ? (int) std::count(plan.ids.begin(), plan.ids.end(), e->page_id) : 0;
    pg.max_page_tokens = p.max_page_tokens;
    pg.page_id = e->page_id;
    pg.eos_id = e->tok.eos();
    std::vector<int32_t> banned;
    const int limit = std::min<int>(p.max_new_tokens, (int) dec_n_max(e->dec) - out.n_prompt);
    bool ended = false;
    while ((int) out.ids.size() < limit && !ended) {
        const int32_t must = guard_chain(ng_guard, pg, out.ids.data(), out.ids.size(), banned);
        int32_t id = dec_next(e->dec, must >= 0 ? nullptr : banned.data(), must >= 0 ? 0 : banned.size());
        if (id < 0) { err = "no token could be chosen"; return false; }
        if (must >= 0) dec_replace(e->dec, id = must);
        if (out.ids.empty()) out.first_token_ms = now_ms() - t0;
        out.ids.push_back(id);
        ended = id == e->tok.eos();
        if (e->token && !e->token(out.ids)) { err = "stopped"; return false; }
    }
    out.decode_ms = now_ms() - t0;
    out.hit_limit = !ended;
    out.text = e->tok.decode(out.ids.data(), out.ids.size() - (ended ? 1 : 0));
    return true;
}

bool engine_ocr(engine * e, const image_u8 & img, const ocr_params & p, ocr_result & out, std::string & err) {
    return run(e, err, [&] { return e->dash ? ocr_pages(e, { img }, p, out, err) : ocr_page(e, img, p, out, err); });
}

bool engine_ocr_pages(engine * e, const std::vector<image_u8> & pages, const ocr_params & p, ocr_result & out, std::string & err) {
    return run(e, err, [&] { return ocr_pages(e, pages, p, out, err); });
}

std::string engine_text(const engine * e, const int32_t * ids, size_t n) { return e->tok.decode(ids, n - (n && ids[n - 1] == e->tok.eos())); }
bool        engine_strips(const engine * e) { return !e->dash; }

uint32_t engine_places_max() { return dec_seqs_max(); }

void engine_ocr_many(engine * e, uint32_t places, const ocr_next & next, const ocr_done & done, const ocr_token & token) {
    struct reading { ocr_job job; writing w; dec_seq * s; };
    std::vector<reading> in;         // in the order they joined
    std::vector<dec_seq *> idle;     // caches without a document
    std::deque<ocr_job> waiting;     // taken from next, but there was no room
    bool full = false;               // no room until a document ends
    bool by_itself = false;          // the first of waiting found no room though no other was read
    places = std::min(std::max(places, 1u), dec_seqs_max());

    const auto fail = [&](const ocr_job & job, const std::string & err) { ocr_result r; done(job.id, false, r, err); };
    const auto close_idle = [&] {
        for (dec_seq * s : idle) dec_seq_close(e->g, s);
        idle.clear();
    };
    const auto wait = [&](ocr_job & job) {
        waiting.push_front(std::move(job));
        full = !in.empty();
        by_itself = in.empty();
    };
    const auto drop_last = [&] {
        reading r = std::move(in.back());
        in.pop_back();
        dec_seq_close(e->g, r.s);
        wait(r.job);
    };
    // after a failure: everything on the GPU anew but the caches of the documents, which go on
    const auto rebuild = [&] {
        settle(e);
        close_idle();
        release(e);
        while (in.size()) {
            std::string err;
            try {
                if (set_up(e, err)) return;
            } catch (const gpu_error &) {} catch (const std::bad_alloc &) {}
            release(e);
            drop_last();
        }
    };
    // a document of several pages may have left a larger cache
    const auto cache_as_opened = [&] { if (e->dec && e->n_ctx != e->n_ctx_open) release(e); };
    const auto alone = [&](const ocr_job & job) {
        close_idle();
        ocr_result r;
        std::string err;
        if (token) e->token = [&](const std::vector<int32_t> & ids) { return token(job.id, ids); };
        const bool ok = engine_ocr_pages(e, job.pages, job.p, r, err);
        e->token = nullptr;
        cache_as_opened();
        done(job.id, ok, r, err);
    };
    const auto join = [&](ocr_job & job) {
        std::string err;
        try {
            if (!set_up(e, err)) throw gpu_error(err);
            if (idle.empty()) {
                try {
                    idle.push_back(dec_seq_open(e->dec));
                } catch (const gpu_error &) {
                    wait(job);
                    return;
                }
            }
            writing w;
            if (!begin_page(e, job.pages[0], job.p, w, err)) { fail(job, err); return; }
            if (token && w.out.ids.size() && !token(job.id, w.out.ids)) { fail(job, "stopped"); return; }
            if (!w.more()) {
                w.finish(e);
                done(job.id, true, w.out, err);
                return;
            }
            dec_seq_swap(e->dec, idle.back());
            in.push_back({ std::move(job), std::move(w), idle.back() });
            idle.pop_back();
            return;
        } catch (const gpu_error &) {} catch (const std::bad_alloc &) {}
        wait(job);
        rebuild();
    };
    const auto step_all = [&] {
        std::vector<dec_seq *> s;
        std::vector<dec_ban> bans;
        std::vector<int32_t> id(in.size());
        for (reading & r : in) {
            r.w.ban();
            s.push_back(r.s);
            bans.push_back({ r.w.banned.data(), r.w.banned.size() });
        }
        bool ok = false;
        try {
            dec_seqs_next(e->dec, s.data(), (uint32_t) s.size(), bans.data(), id.data());
            ok = true;
        } catch (const gpu_error &) {} catch (const std::bad_alloc &) {}
        if (!ok) {
            settle(e);
            drop_last();
            rebuild();
            return;
        }
        for (size_t i = 0; i < in.size(); i++) if (id[i] >= 0) in[i].w.add(e, id[i]);
        for (size_t i = in.size(); i-- > 0;) {
            const bool stop = id[i] >= 0 && token && !token(in[i].job.id, in[i].w.out.ids);
            if (id[i] >= 0 && !stop && in[i].w.more()) continue;
            reading r = std::move(in[i]);
            in.erase(in.begin() + i);
            idle.push_back(r.s);
            full = false;
            if (id[i] < 0 || stop) { fail(r.job, stop ? "stopped" : "no token could be chosen"); continue; }
            r.w.finish(e);
            done(r.job.id, true, r.w.out, "");
        }
    };

    cache_as_opened();
    for (;;) {
        while (in.size() < places && !full) {
            ocr_job job;
            const bool joins = !by_itself && places > 1;
            by_itself = false;
            if (waiting.size()) { job = std::move(waiting.front()); waiting.pop_front(); }
            else if (!next(job, in.empty())) {
                if (in.empty()) { close_idle(); return; }
                break;
            }
            if (joins && job.pages.size() == 1 && !e->dash) join(job);
            else if (in.empty()) alone(job);
            else wait(job);
        }
        if (in.size()) step_all();
    }
}

bool engine_replay(engine * e, const std::vector<int32_t> & ids, std::string & err) {
    return run(e, err, [&] { return replay(e, ids, err); });
}

} // namespace eng
