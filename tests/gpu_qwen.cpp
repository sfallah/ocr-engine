// The Qwen2 tower of DeepSeek-OCR-2 against the HF dumps: the mask rule, every stage of a pass on its own and chained,
// the attention of the first and the last layer, both outputs of a page from its image file, and what has to be the
// same bits: repeated runs, a tile alone and in a batch, the 1024 view with and without the tile view set up.
#include "enc_qwen.h"
#include "enc_sam.h"
#include "image.h"
#include "op_cases.h"
#include "test.h"

#include <algorithm>
#include <chrono>
#include <cstring>

using namespace eng;

namespace {

const uint32_t tile_px = 768, tile_pos = 144, view_px = 1024, view_pos = 256, max_tiles = 6;   // pixels per side, positions
// passes whose tiles must have the bits they have alone: within a chunk, a chunk and one more, the largest
const uint32_t batches[] = { 3, 5, max_tiles };
const double tol = 1e-5, tol_out = 3e-4;
// The attention of the first layer before its output projection is 1e-5 from the HF dump in the float64 reference
// too: HF takes the RoPE angle in float32 (tools/check_ref.py). Measured here 5e-6 .. 1e-5.
const double tol_attn = 3e-5;
const int reps = 5;

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

std::string numbered(const char * prefix, size_t i, const char * suffix) {
    char b[8];
    snprintf(b, sizeof b, "%02zu", i);
    return std::string(prefix) + b + suffix;
}

// the first t images of a dump as rows [t * n][c]; the dump is [T, n, c], or [T, c, H, W] with H W = n
bool rows_of(const std::string & path, size_t t, size_t n, size_t c, std::vector<float> & x) {
    npy_array a;
    if (!npy_load(path, a) || a.descr != "<f4" || a.shape.size() < 3 || a.shape[0] < t) return false;
    const bool chw = a.shape.size() == 4;
    if (chw ? a.shape[1] != c || a.shape[2] * a.shape[3] != n : a.shape[1] != n || a.shape[2] != c) return false;
    x.resize(t * n * c);
    const float * src = a.as<float>();
    if (!chw) { memcpy(x.data(), src, x.size() * 4); return true; }
    for (size_t i = 0; i < t; i++) for (size_t k = 0; k < c; k++) for (size_t p = 0; p < n; p++) x[(i * n + p) * c + k] = src[(i * c + k) * n + p];
    return true;
}

struct fixture {
    gguf_file mm;
    gpu *     g = nullptr;
    gbuf      mm_buf;
    enc_sam   sam;
    enc_qwen  s, p, only;      // every stage kept; as the engine runs it; set up for the 1024 view alone
    gbuf      bx, by, tiles, global;
    size_t    cap = 0;         // of bx and by
    std::vector<float> nan;
    std::string goldens;
};

struct stage {
    std::string name;
    size_t n = 0, c = 0;       // rows of an image, values of a row
    std::vector<float> hf;
    op_diff alone = {}, chained = {};
    double ms = 0;
};

std::vector<float> get(gpu * g, gbuf b, size_t count) {
    std::vector<float> x(count);
    gpu_read(g, b, x.data(), count * 4);
    return x;
}

// One pass of the tower over the dumps of a case: pre is "tile_" for the tiles (the dump may hold the stages of its
// first tiles only) and "" for the global view.
void run_pass(fixture & f, const std::string & dir, const std::string & pre, uint32_t n_pos) {
    gpu * g = f.g;
    enc_qwen & s = f.s;
    std::string err;
    npy_array a;
    const int failed = test_failures;
    CHECK(npy_load(dir + pre + "qwen_in.npy", a) && a.shape.size() == 3);
    if (test_failures > failed) return;
    const uint32_t T = (uint32_t) a.shape[0];
    const size_t seq = 2 * n_pos, w = s.c, n_layers = s.layers.size();
    CHECK(enc_qwen_shape(s, n_pos, T, err));
    if (test_failures > failed) return;

    // the mask HF built: row i sees the keys before max(n_pos, i + 1)
    CHECK(npy_load(dir + pre + "qwen_mask.npy", a) && a.count() == T * seq * seq);
    size_t mask_bad = 0;
    for (size_t i = 0; a.count() == T * seq * seq && i < T * seq; i++) {
        const size_t lim = std::max<size_t>(n_pos, i % seq + 1);
        for (size_t k = 0; k < seq; k++) mask_bad += (a.as<float>()[i * seq + k] == 0.0f) != (k < lim);
    }
    CHECK_EQ(mask_bad, 0u);

    std::vector<stage> st;
    const auto add = [&](const std::string & name, size_t n, size_t c) {
        st.push_back({ name, n, c, {}, {}, {}, 0 });
        CHECK(rows_of(dir + pre + name + ".npy", T, n, c, st.back().hf));
    };
    add("sam_net3_out", n_pos, w);
    add("qwen_in", seq, w);
    for (size_t i = 0; i < n_layers; i++) add(numbered("qwen_layer_", i, "_out"), seq, w);
    add("proj_in", n_pos, w);
    add("proj_out", n_pos, s.c_out);
    if (test_failures > failed) return;
    const size_t s_final = n_layers + 2;

    const auto run = [&](size_t i, gbuf in, gbuf out) {
        if (i == 1) enc_qwen_embed(s, in, out);
        else if (i < s_final) enc_qwen_layer(s, (uint32_t) (i - 2), in, out);
        else if (i == s_final) enc_qwen_final(s, in, out);
        else enc_qwen_project(s, in, out);
    };
    // Each from the HF dump of its input, on buffers full of NaN: a kernel that let a padding row or a masked key
    // into a result, or left part of a result unwritten, fails the comparison.
    for (size_t i = 1; i < st.size(); i++) {
        gpu_write(g, f.bx, f.nan.data(), f.cap);
        gpu_write(g, f.by, f.nan.data(), f.cap);
        gpu_write(g, f.bx, st[i - 1].hf.data(), st[i - 1].hf.size() * 4);
        std::vector<double> ms;
        for (int r = 0; r < reps; r++) {
            run(i, f.bx, f.by);
            gpu_sync(g);
            ms.push_back(gpu_last_ms(g));
        }
        st[i].ms = median(ms);
        st[i].alone = op_compare(get(g, f.by, st[i].hf.size()).data(), st[i].hf.data(), st[i].hf.size());
        CHECK(st[i].alone.rel <= tol);
    }

    // the attention before its output projection, where the dump has the inside of a layer
    std::string detail;
    for (size_t i : { (size_t) 0, n_layers - 1 }) {
        std::vector<float> xn, want;
        if (!rows_of(dir + pre + numbered("qwen_layer_", i, "_norm1_out.npy"), T, seq, w, xn)) continue;
        CHECK(rows_of(dir + pre + numbered("qwen_layer_", i, "_sdpa_out.npy"), T, seq, w, want));
        if (want.empty()) continue;
        gpu_write(g, f.bx, f.nan.data(), f.cap);
        gpu_write(g, f.by, f.nan.data(), f.cap);
        gpu_write(g, f.bx, xn.data(), xn.size() * 4);
        enc_qwen_attn(s, (uint32_t) i, f.bx, f.by);
        gpu_sync(g);
        const op_diff d = op_compare(get(g, f.by, want.size()).data(), want.data(), want.size());
        CHECK(d.rel <= tol_attn);
        char b[96];
        snprintf(b, sizeof b, "  layer %zu attention %.2e (%.2e)", i, d.rel, d.max_abs);
        detail += b;
    }

    // chained from the SAM features, every stage kept
    gpu_write(g, f.bx, st[0].hf.data(), st[0].hf.size() * 4);
    const gbuf out = enc_qwen_run(s, f.bx, n_pos, T, err);
    CHECK(out.id != 0);
    gpu_sync(g);
    for (size_t i = 1; i < st.size(); i++) {
        const gbuf kept = i < s_final ? s.x[i - 1] : i == s_final ? s.proj_in : out;
        st[i].chained = op_compare(get(g, kept, st[i].hf.size()).data(), st[i].hf.data(), st[i].hf.size());
    }
    CHECK(st.back().chained.rel <= tol_out);

    // the same rows from the tower as the engine runs it: two stage buffers, chunks
    const gbuf out_p = enc_qwen_run(f.p, f.bx, n_pos, T, err);
    CHECK(out_p.id != 0);
    gpu_sync(g);
    const size_t n_out = st.back().hf.size();
    const bool same_p = out_p.id && get(g, out_p, n_out) == get(g, out, n_out);
    CHECK(same_p);

    printf("%s pass, %u x %u positions, against the HF dumps, relative L2 (max abs): each stage from the dump of its input (gate %.0e), and chained\n"
           "from %ssam_net3_out (gate %.0e at proj_out); GPU ms of the stage alone, warm, median of %d\n", pre.empty() ? "global" : "tile", T, n_pos, tol,
           pre.c_str(), tol_out, reps);
    double ms_sum = 0, ms_layers = 0, worst = 0;
    for (size_t i = 1; i < st.size(); i++) {
        const bool layer = i >= 2 && i < s_final, shown = !layer || i == 2 || i + 1 == s_final || st[i].alone.rel > tol;
        if (shown) printf("  %-20s %.2e (%.2e)    %.2e (%.2e)    %7.3f%s\n", st[i].name.c_str(), st[i].alone.rel, st[i].alone.max_abs, st[i].chained.rel,
                          st[i].chained.max_abs, st[i].ms, st[i].alone.rel <= tol ? "" : "  FAIL");
        ms_sum += st[i].ms;
        if (layer) { ms_layers += st[i].ms; worst = std::max(worst, st[i].alone.rel); }
    }
    printf("  worst layer on its own %.2e; stages summed %.1f ms, the %zu layers %.1f;%s\n  the tower set up as in the engine: %s\n", worst, ms_sum, n_layers,
           ms_layers, detail.c_str(), same_p ? "identical bits" : "DIFFERENT bits");
}

struct page_out {
    std::vector<float> local, global;
    double ms = 0;
};

// The image side of a page as the engine runs it, in one command buffer: n_tiles tiles from `tiles` if any, then the
// global view if asked for.
page_out encode_page(fixture & f, enc_qwen & q, gbuf tiles, uint32_t n_tiles, bool with_global) {
    std::string err;
    page_out o;
    const auto pass = [&](gbuf pixels, uint32_t size, uint32_t n_pos, uint32_t n, std::vector<float> & out) {
        const gbuf feat = enc_sam_run(f.sam, pixels, size, n, err);
        const gbuf y = feat.id ? enc_qwen_run(q, feat, n_pos, n, err) : gbuf();
        CHECK(y.id != 0);
        if (y.id) out.resize((size_t) n * n_pos * q.c_out);
        return y;
    };
    const gbuf local = n_tiles ? pass(tiles, tile_px, tile_pos, n_tiles, o.local) : gbuf();
    const gbuf global = with_global ? pass(f.global, view_px, view_pos, 1, o.global) : gbuf();
    gpu_sync(f.g);
    o.ms = gpu_last_ms(f.g);
    if (!o.local.empty()) gpu_read(f.g, local, o.local.data(), o.local.size() * 4);
    if (!o.global.empty()) gpu_read(f.g, global, o.global.data(), o.global.size() * 4);
    return o;
}

void run_page(fixture & f, const std::string & name, const std::string & image) {
    gpu * g = f.g;
    const std::string dir = f.goldens + "/" + name + "/";
    const int failed = test_failures;
    std::string err;
    image_u8 img;
    image_views views;
    npy_array pixels, tile_pixels, crop;
    CHECK(image_load(f.goldens + "/image/eval/" + image, img, err) && image_preprocess(img, { (int) view_px, (int) tile_px, true }, views, err, 2, max_tiles, tile_px));
    CHECK(npy_load(dir + "pixels.npy", pixels));
    if (test_failures > failed) return;
    const uint32_t T = views.cols * views.rows > 1 ? (uint32_t) (views.cols * views.rows) : 0;
    // the dump of a page without tiles has no grid
    if (npy_load(dir + "images_spatial_crop.npy", crop)) CHECK(crop.count() == 2 && views.cols == crop.as<int64_t>()[0] && views.rows == crop.as<int64_t>()[1]);
    else CHECK(T == 0);
    CHECK(T <= max_tiles);
    CHECK(views.global.size() * 4 == pixels.data.size() && memcmp(views.global.data(), pixels.data.data(), pixels.data.size()) == 0);
    if (T) {
        CHECK(npy_load(dir + "pixels_tiles.npy", tile_pixels) && views.tile_size == (int) tile_px);
        CHECK(views.tiles.size() * 4 == tile_pixels.data.size() && memcmp(views.tiles.data(), tile_pixels.data.data(), tile_pixels.data.size()) == 0);
    } else {
        CHECK(views.tiles.empty());
    }
    if (test_failures > failed) return;
    printf("%s: %d x %d tiles\n", name.c_str(), views.cols, views.rows);
    if (T) run_pass(f, dir, "tile_", tile_pos);
    run_pass(f, dir, "", view_pos);

    // from the image file, as the engine runs the page
    std::vector<float> want_local, want_global;
    CHECK(rows_of(dir + "proj_out.npy", 1, view_pos, f.p.c_out, want_global));
    if (T) CHECK(rows_of(dir + "tile_proj_out.npy", T, tile_pos, f.p.c_out, want_local));
    if (test_failures > failed) return;
    if (T) gpu_write(g, f.tiles, views.tiles.data(), views.tiles.size() * 4);
    gpu_write(g, f.global, views.global.data(), views.global.size() * 4);
    const page_out first = encode_page(f, f.p, f.tiles, T, true);
    if (first.local.size() != want_local.size() || first.global.size() != want_global.size()) return;
    const op_diff d_local = T ? op_compare(first.local.data(), want_local.data(), want_local.size()) : op_diff{ 0, 0 };
    const op_diff d_global = op_compare(first.global.data(), want_global.data(), want_global.size());
    printf("%s -> tile_proj_out: rel %.2e, max abs %.2e;  -> proj_out: rel %.2e, max abs %.2e (gate %.0e)\n", image.c_str(), d_local.rel, d_local.max_abs,
           d_global.rel, d_global.max_abs, tol_out);
    CHECK(d_local.rel <= tol_out && d_global.rel <= tol_out);

    // the same bits: more runs, one of them on scratch full of NaN
    std::vector<double> page_ms, tiles_ms, global_ms;
    bool again = true;
    for (int r = 0; r < reps; r++) {
        if (r == 1) {
            for (const enc_sam::owned & o : f.sam.bufs) gpu_write(g, o.b, f.nan.data(), o.bytes);
            for (const enc_qwen::owned & o : f.p.bufs) gpu_write(g, o.b, f.nan.data(), o.bytes);
        }
        const page_out o = encode_page(f, f.p, f.tiles, T, true);
        again = again && o.local == first.local && o.global == first.global;
        page_ms.push_back(o.ms);
        if (T) tiles_ms.push_back(encode_page(f, f.p, f.tiles, T, false).ms);
        global_ms.push_back(encode_page(f, f.p, {}, 0, true).ms);
    }
    CHECK(again);

    // a tile alone, and in other passes: the tiles of the page, repeated
    bool alone = true, batched = true;
    const size_t tile_bytes = (size_t) 3 * tile_px * tile_px * 4, tile_out = (size_t) tile_pos * f.p.c_out;
    std::string batch_ms;
    for (uint32_t t = 0; t < T; t++) {
        const page_out o = encode_page(f, f.p, { f.tiles.id, f.tiles.offset + t * tile_bytes }, 1, false);
        alone = alone && o.local.size() == tile_out && memcmp(o.local.data(), &first.local[t * tile_out], tile_out * 4) == 0;
    }
    for (uint32_t t = T; T && t < max_tiles; t++) gpu_write(g, { f.tiles.id, f.tiles.offset + t * tile_bytes }, &views.tiles[(t % T) * tile_bytes / 4], tile_bytes);
    for (uint32_t m : batches) {
        if (!T) break;
        const page_out o = encode_page(f, f.p, f.tiles, m, false);
        for (uint32_t t = 0; t < m; t++) {
            batched = batched && o.local.size() == m * tile_out && memcmp(&o.local[t * tile_out], &first.local[(t % T) * tile_out], tile_out * 4) == 0;
        }
        char b[32];
        snprintf(b, sizeof b, "; %u tiles %.1f", m, o.ms);
        batch_ms += b;
    }
    CHECK(alone);
    CHECK(batched);

    // the global view from a tower that was set up for it alone
    const page_out one = encode_page(f, f.only, {}, 0, true);
    const bool untouched = one.global == first.global;
    CHECK(untouched);
    printf("bits: %d more runs %s, each tile alone %s, in passes of %u, %u and %u %s, global view from a tower set up for it alone %s\n", reps,
           again ? "identical" : "DIFFERENT", alone ? "identical" : "DIFFERENT", batches[0], batches[1], batches[2], batched ? "identical" : "DIFFERENT",
           untouched ? "identical" : "DIFFERENT");
    printf("GPU ms, SAM and tower, one command buffer, warm, median of %d: %u tiles %.1f, global view %.1f, both %.1f%s\n\n", reps, T,
           T ? median(tiles_ms) : 0.0, median(global_ms), median(page_ms), batch_ms.c_str());
}

} // namespace

int main(int argc, char ** argv) {
    fixture f;
    f.goldens = test_arg(argc, argv, 2);
    std::string err;
    bool ok = f.mm.open(test_arg(argc, argv, 1) + "/deepseek-ai/mmproj-deepseek-ocr-2-bf16.gguf", err) && (f.g = gpu_open(err)) != nullptr;
    gpu * g = f.g;
    ok = ok && (f.mm_buf = gpu_map(g, f.mm, err)).id != 0;
    ok = ok && enc_sam_init(f.sam, g, f.mm, f.mm_buf, { { view_px, 1 }, { tile_px, max_tiles } }, false, err);
    ok = ok && enc_qwen_init(f.s, g, f.mm, f.mm_buf, { { tile_pos, max_tiles }, { view_pos, 1 } }, true, err);
    ok = ok && enc_qwen_init(f.p, g, f.mm, f.mm_buf, { { view_pos, 1 }, { tile_pos, max_tiles } }, false, err);
    ok = ok && enc_qwen_init(f.only, g, f.mm, f.mm_buf, { { view_pos, 1 } }, false, err);
    if (!ok) { fprintf(stderr, "%s\n", err.c_str()); return 1; }

    // what a stage reads and writes: the widest is the inside of the feed-forward, which the stages do not hand out
    f.cap = rows8((size_t) max_tiles * 2 * tile_pos) * std::max(f.s.c, f.s.c_out) * 4;
    size_t most = f.cap, sam_bytes = 0, qwen_bytes = 0;
    for (const enc_sam::owned & o : f.sam.bufs) { sam_bytes += o.bytes; most = std::max(most, o.bytes); }
    for (const enc_qwen::owned & o : f.p.bufs) { qwen_bytes += o.bytes; most = std::max(most, o.bytes); }
    f.nan.assign(most / 4, NAN);
    f.bx = gpu_alloc(g, f.cap);
    f.by = gpu_alloc(g, f.cap);
    f.tiles = gpu_alloc(g, (size_t) max_tiles * 3 * tile_px * tile_px * 4);
    f.global = gpu_alloc(g, (size_t) 3 * view_px * view_px * 4);
    printf("buffers of an encoder set up for passes of %u tiles and of the %u view: SAM %.0f MB, Qwen2 tower and projector %.0f MB\n\n", max_tiles, view_px,
           sam_bytes / 1048576.0, qwen_bytes / 1048576.0);

    run_page(f, "v2-test1-view", "test-1.jpeg");
    run_page(f, "v2-positive-tiles", "test-1-positive.png");
    run_page(f, "v2-grid", "test-multi-grid.jpg");
    run_page(f, "v2-webpage", "webpage-tall.png");

    enc_sam_free(f.sam);
    for (enc_qwen * e : { &f.s, &f.p, &f.only }) enc_qwen_free(*e);
    for (gbuf b : { f.bx, f.by, f.tiles, f.global }) gpu_free(g, b);
    gpu_close(g);
    return test_result("gpu_qwen");
}
