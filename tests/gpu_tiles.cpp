// The tile path of the image encoder against the HF dumps of three tiled pages: the resized position tables, every
// stage of the tile pass on its own and chained, both outputs of a page from its image file, and what has to be
// the same bits: repeated runs, a tile alone and in a batch, the 1024 view with and without the tile view set up.
#include "enc_clip.h"
#include "enc_sam.h"
#include "image.h"
#include "op_cases.h"
#include "test.h"

#include <algorithm>
#include <chrono>
#include <cstring>

using namespace eng;

namespace {

const uint32_t tile_px = 640, tile_pos = 100, view_px = 1024, view_pos = 256, max_tiles = 9;   // pixels per side, positions
// As the engine runs it a pass has up to pass_tiles tiles, encoded in chunks. A tile must have the bits it has alone
// in each of these passes: an odd one, the 5 x 6 grid of Unlimited-OCR, the largest.
const uint32_t pass_tiles = 32, batches[] = { max_tiles, 30, pass_tiles };
// The bicubic tables agree with HF's to 1e-7. The linear ones only to 1e-6, and that is HF's side: it computes the
// two weights of an output in float32 from a coordinate of up to 126, which leaves them off by up to 1e-5.
const double tol_table = 2e-6, tol = 1e-5, tol_out = 3e-4;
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

// [T,C,H,W] -> [T * HW][C]
std::vector<float> chw_to_tokens(const npy_array & a) {
    const size_t t = a.shape[0], ch = a.shape[1], hw = a.shape[2] * a.shape[3];
    std::vector<float> x(a.count());
    for (size_t i = 0; i < t; i++) {
        for (size_t k = 0; k < ch; k++) for (size_t p = 0; p < hw; p++) x[(i * hw + p) * ch + k] = a.as<float>()[(i * ch + k) * hw + p];
    }
    return x;
}

// A stage of the tile pass with its HF dump as rows [T * n][c]. On the device image i starts at row i * stride.
struct stage {
    std::string name;
    size_t n = 0, c = 0, stride = 0;
    bool chw = false;   // the dump is [T,c,H,W]
    std::vector<float> hf;
    op_diff alone = {}, chained = {};
    double ms = 0;
};

void put(gpu * g, gbuf b, const stage & st, const float * x, size_t m) {
    for (size_t i = 0; i < m; i++) gpu_write(g, { b.id, b.offset + i * st.stride * st.c * 4 }, x + i * st.n * st.c, st.n * st.c * 4);
}

std::vector<float> get(gpu * g, gbuf b, const stage & st, size_t m) {
    std::vector<float> x(m * st.n * st.c);
    for (size_t i = 0; i < m; i++) gpu_read(g, { b.id, b.offset + i * st.stride * st.c * 4 }, &x[i * st.n * st.c], st.n * st.c * 4);
    return x;
}

struct fixture {
    op_env   env;
    gpu *    g = nullptr;
    enc_sam  s, p, only;        // every stage kept; as the engine runs it; set up for the 1024 view alone
    enc_clip c, pc, only_c;
    std::vector<enc_sam::owned> clip_bufs;   // the buffers of pc
    gbuf     bx, by, bsam, tiles, global;
    size_t   cap = 0;           // of bx and by
    std::vector<float> nan;
    std::string goldens;
};

struct page_out {
    std::vector<float> local, global;
    double ms = 0, wall = 0;
};

// The image side of a page as the engine would run it, in one command buffer: n_tiles tiles from `tiles` if any,
// then the global view if asked for.
page_out encode_page(fixture & f, gbuf tiles, uint32_t n_tiles, bool with_global) {
    std::string err;
    page_out o;
    const auto pass = [&](gbuf pixels, uint32_t size, uint32_t n, std::vector<float> & out) {
        const gbuf feat = enc_sam_run(f.p, pixels, size, n, err);
        const uint32_t side3 = f.p.net3.out(f.p.net2.out(f.p.side)), n_pos = side3 * side3;
        const gbuf y = feat.id ? enc_clip_run(f.pc, feat, n_pos, n, err) : gbuf();
        CHECK(y.id != 0);
        if (y.id) out.resize((size_t) n * n_pos * f.pc.c_out);
        return y;
    };
    const auto t0 = std::chrono::steady_clock::now();
    const gbuf local = n_tiles ? pass(tiles, tile_px, n_tiles, o.local) : gbuf();
    const gbuf global = with_global ? pass(f.global, view_px, 1, o.global) : gbuf();
    gpu_sync(f.g);
    o.wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    o.ms = gpu_last_ms(f.g);
    if (!o.local.empty()) gpu_read(f.g, local, o.local.data(), o.local.size() * 4);
    if (!o.global.empty()) gpu_read(f.g, global, o.global.data(), o.global.size() * 4);
    return o;
}

bool same(const std::vector<float> & a, const std::vector<float> & b) {
    return a.size() == b.size() && memcmp(a.data(), b.data(), a.size() * 4) == 0;
}

void run_page(fixture & f, const std::string & name, const std::string & image) {
    gpu * g = f.g;
    enc_sam & s = f.s;
    enc_clip & c = f.c;
    const std::string dir = f.goldens + "/" + name + "/";
    const int failed = test_failures;
    std::string err;
    npy_array pixels, crop, a;
    CHECK(npy_load(dir + "pixels_tiles.npy", pixels) && npy_load(dir + "images_spatial_crop.npy", crop) && crop.count() == 2);
    const uint32_t T = pixels.shape.empty() ? 0 : (uint32_t) pixels.shape[0];
    CHECK(pixels.count() == (size_t) T * 3 * tile_px * tile_px && T >= 2 && T <= max_tiles);
    if (test_failures > failed) return;
    CHECK(enc_sam_shape(s, tile_px, T, err) && s.side == 40);
    const uint32_t side2 = s.net2.out(s.side), side3 = s.net3.out(side2), n_pos = side3 * side3;
    CHECK(n_pos == tile_pos && enc_clip_shape(c, n_pos, T, err));
    const size_t n = s.side * s.side, w = s.c, n_blocks = s.blocks.size(), n_layers = c.layers.size();
    printf("%s: %lld x %lld tiles\n", name.c_str(), (long long) crop.as<int64_t>()[0], (long long) crop.as<int64_t>()[1]);

    printf("tables as resized on the host against the ones HF used (gate %.0e)\n", tol_table);
    const auto table = [&](const std::string & file, const std::vector<float> & got) {
        CHECK(npy_load(dir + file + ".npy", a) && a.count() == got.size());
        if (a.count() != got.size()) return;
        const op_diff d = op_compare(got.data(), a.as<float>(), got.size());
        printf("  %-32s %8zu values  rel %.2e  max abs %.2e%s\n", file.c_str(), got.size(), d.rel, d.max_abs, d.rel <= tol_table ? "" : "  FAIL");
        CHECK(d.rel <= tol_table);
    };
    const auto device = [&](const gweight & t, size_t count) {
        std::vector<float> x(count);
        gpu_read(g, t.b, x.data(), count * 4);
        return x;
    };
    // [q][k][64] = row q - k + side - 1, as the release gathers a relative table
    const auto gathered = [&](const gweight & t, size_t side) {
        const std::vector<float> tab = device(t, (2 * side - 1) * 64);
        std::vector<float> x(side * side * 64);
        for (size_t q = 0; q < side; q++) for (size_t k = 0; k < side; k++) memcpy(&x[(q * side + k) * 64], &tab[(q + side - 1 - k) * 64], 64 * 4);
        return x;
    };
    table("tile_sam_pos_embed", device(s.cur->pos, n * w));
    table("tile_clip_pos_embed", device(c.cur->pos, (size_t) c.n * c.c));
    for (size_t i : { 2, 0 }) {
        table(numbered("tile_sam_block_", i, "_rel_pos_h"), gathered(s.cur->pos_h[i], s.blocks[i].global ? s.side : s.win));
        table(numbered("tile_sam_block_", i, "_rel_pos_w"), gathered(s.cur->pos_w[i], s.blocks[i].global ? s.side : s.win));
    }

    // the stages: patch embedding, position add, blocks, neck, net_2, net_3, then the tower and the projector
    const size_t s_neck = n_blocks + 2, s_clip = s_neck + 3, s_proj_in = s_clip + 2 + n_layers;
    std::vector<stage> st;
    const size_t n2 = (size_t) side2 * side2, padded = rows8(c.n);
    const auto add = [&](const std::string & stage_name, size_t rows, size_t cols, size_t stride, bool chw) {
        st.push_back({ stage_name, rows, cols, stride, chw, {}, {}, {}, 0 });
    };
    add("sam_patch_embed", n, w, n, false);
    add("sam_block_00_in", n, w, n, false);
    for (size_t i = 0; i < n_blocks; i++) add(numbered("sam_block_", i, "_out"), n, w, n, false);
    add("sam_neck_out", n, s.neck2.c_out, n, true);
    add("sam_net2_out", n2, s.net2.c_out, n2, true);
    add("sam_net3_out", n_pos, s.net3.c_out, n_pos, true);
    add("clip_embeddings", c.n, c.c, padded, false);
    add("clip_pre_ln", c.n, c.c, padded, false);
    for (size_t i = 0; i < n_layers; i++) add(numbered("clip_layer_", i, "_out"), c.n, c.c, padded, false);
    add("proj_in", n_pos, 2 * c.c, n_pos, false);
    add("proj_out", n_pos, c.c_out, n_pos, false);
    for (stage & e : st) {
        CHECK(npy_load(dir + "tile_" + e.name + ".npy", a) && a.count() == T * e.n * e.c);
        if (a.count() == T * e.n * e.c) e.hf = e.chw ? chw_to_tokens(a) : std::vector<float>(a.as<float>(), a.as<float>() + a.count());
    }
    if (test_failures > failed) return;
    gpu_write(g, f.tiles, pixels.data.data(), pixels.data.size());
    put(g, f.bsam, st[s_clip - 1], st[s_clip - 1].hf.data(), T);

    const auto run = [&](size_t i, gbuf in, gbuf out) {
        if (i == 0) enc_sam_patch_embed(s, in, out);
        else if (i == 1) enc_sam_add_pos(s, in, out);
        else if (i < s_neck) enc_sam_block(s, (uint32_t) (i - 2), in, out);
        else if (i == s_neck) enc_sam_neck(s, in, out);
        else if (i == s_neck + 1) enc_sam_conv(s, s.net2, in, false, s.side, out);
        else if (i == s_neck + 2) enc_sam_conv(s, s.net3, in, false, side2, out);
        else if (i == s_clip) enc_clip_embed(c, in, out);
        else if (i == s_clip + 1) enc_clip_pre_ln(c, in, out);
        else if (i < s_proj_in) enc_clip_layer(c, (uint32_t) (i - s_clip - 2), in, out);
        else if (i == s_proj_in) enc_clip_proj_in(c, in, f.bsam, out);
        else enc_clip_project(c, in, out);
    };
    // Each from the HF dump of its input, on buffers full of NaN: a kernel that let a padding row into a result,
    // or left part of a result unwritten, fails the comparison.
    for (size_t i = 0; i < st.size(); i++) {
        gpu_write(g, f.bx, f.nan.data(), f.cap);
        gpu_write(g, f.by, f.nan.data(), f.cap);
        if (i > 0) put(g, f.bx, st[i - 1], st[i - 1].hf.data(), T);
        std::vector<double> ms;
        for (int r = 0; r < reps; r++) {
            run(i, i ? f.bx : f.tiles, f.by);
            gpu_sync(g);
            ms.push_back(gpu_last_ms(g));
        }
        st[i].ms = median(ms);
        st[i].alone = op_compare(get(g, f.by, st[i], T).data(), st[i].hf.data(), st[i].hf.size());
        CHECK(st[i].alone.rel <= tol);
    }

    gbuf feat = enc_sam_run(s, f.tiles, tile_px, T, err);
    const gbuf out = enc_clip_run(c, feat, n_pos, T, err);
    CHECK(feat.id == s.out.id && out.id == c.out.id && out.id != 0);
    for (size_t i = 0; i < st.size(); i++) {
        const gbuf kept = i < s_neck ? s.x[i] : i == s_neck ? s.neck_out : i == s_neck + 1 ? s.net2_out : i == s_neck + 2 ? s.out
                        : i < s_proj_in ? c.x[i - s_clip] : i == s_proj_in ? c.proj_in : c.out;
        st[i].chained = op_compare(get(g, kept, st[i], T).data(), st[i].hf.data(), st[i].hf.size());
    }
    CHECK(st.back().chained.rel <= tol_out);

    printf("tile pass against the HF dumps, relative L2 (max abs): each stage from the dump of its input (gate %.0e), and chained from pixels_tiles\n"
           "(gate %.0e at proj_out); GPU ms of the stage alone, warm, median of %d\n", tol, tol_out, reps);
    printf("  %-20s %-22s %-22s %s\n", "", "per stage", "chained", "ms");
    double ms_sum = 0, ms_window = 0, ms_global = 0, ms_layers = 0;
    for (size_t i = 0; i < st.size(); i++) {
        const bool block = i >= 2 && i < s_neck;
        printf("  %-20s %.2e (%.2e)    %.2e (%.2e)    %7.3f%s\n", st[i].name.c_str(), st[i].alone.rel, st[i].alone.max_abs, st[i].chained.rel, st[i].chained.max_abs,
               st[i].ms, st[i].alone.rel <= tol && (i + 1 < st.size() || st[i].chained.rel <= tol_out) ? "" : "  FAIL");
        ms_sum += st[i].ms;
        if (block) (s.blocks[i - 2].global ? ms_global : ms_window) += st[i].ms;
        if (i >= s_clip + 2 && i < s_proj_in) ms_layers += st[i].ms;
    }
    printf("  stages summed %.1f ms: SAM window blocks %.1f, global blocks %.1f, CLIP layers %.1f, the rest %.1f\n", ms_sum, ms_window, ms_global, ms_layers,
           ms_sum - ms_window - ms_global - ms_layers);

    // from the image file, as the engine would run the page
    image_u8 img;
    image_views views;
    npy_array want_global;
    CHECK(image_load(f.goldens + "/image/eval/" + image, img, err) && image_preprocess(img, image_mode(), views, err));
    CHECK(views.cols == crop.as<int64_t>()[0] && views.rows == crop.as<int64_t>()[1] && (uint32_t) (views.cols * views.rows) == T);
    CHECK(views.tile_size == (int) tile_px && views.global_size == (int) view_px);
    CHECK(npy_load(dir + "proj_out.npy", want_global) && want_global.count() == (size_t) view_pos * c.c_out);
    if (test_failures > failed) return;
    CHECK(views.tiles.size() * 4 == pixels.data.size() && memcmp(views.tiles.data(), pixels.data.data(), pixels.data.size()) == 0);
    gpu_write(g, f.tiles, views.tiles.data(), views.tiles.size() * 4);
    gpu_write(g, f.global, views.global.data(), views.global.size() * 4);
    const page_out first = encode_page(f, f.tiles, T, true);
    if (first.local.size() != st.back().hf.size() || first.global.size() != want_global.count()) return;
    const op_diff d_local = op_compare(first.local.data(), st.back().hf.data(), first.local.size());
    const op_diff d_global = op_compare(first.global.data(), want_global.as<float>(), first.global.size());
    printf("%s -> tile_proj_out: rel %.2e, max abs %.2e;  -> proj_out: rel %.2e, max abs %.2e (gate %.0e)\n", image.c_str(), d_local.rel, d_local.max_abs,
           d_global.rel, d_global.max_abs, tol_out);
    CHECK(d_local.rel <= tol_out && d_global.rel <= tol_out);

    // the same bits: more runs, one of them on scratch full of NaN
    std::vector<double> page_ms, page_wall, tiles_ms, global_ms;
    bool again = true;
    for (int r = 0; r < reps; r++) {
        if (r == 1) {
            for (const enc_sam::owned & o : f.p.bufs) gpu_write(g, o.b, f.nan.data(), o.bytes);
            for (const enc_sam::owned & o : f.clip_bufs) gpu_write(g, o.b, f.nan.data(), o.bytes);
        }
        const page_out o = encode_page(f, f.tiles, T, true);
        again = again && same(o.local, first.local) && same(o.global, first.global);
        page_ms.push_back(o.ms);
        page_wall.push_back(o.wall);
        tiles_ms.push_back(encode_page(f, f.tiles, T, false).ms);
        global_ms.push_back(encode_page(f, {}, 0, true).ms);
    }
    CHECK(again);

    // a tile alone, and in larger passes: the tiles of the page, repeated
    bool alone = true, batched = true;
    const size_t tile_bytes = (size_t) 3 * tile_px * tile_px * 4, tile_out = (size_t) n_pos * c.c_out;
    for (uint32_t t = 0; t < T; t++) {
        const page_out o = encode_page(f, { f.tiles.id, f.tiles.offset + t * tile_bytes }, 1, false);
        alone = alone && o.local.size() == tile_out && memcmp(o.local.data(), &first.local[t * tile_out], tile_out * 4) == 0;
    }
    for (uint32_t t = T; t < pass_tiles; t++) gpu_write(g, { f.tiles.id, f.tiles.offset + t * tile_bytes }, &views.tiles[(t % T) * tile_bytes / 4], tile_bytes);
    std::string batch_ms;
    for (uint32_t m : batches) {
        const page_out o = encode_page(f, f.tiles, m, false);
        for (uint32_t t = 0; t < m; t++) {
            batched = batched && o.local.size() == m * tile_out && memcmp(&o.local[t * tile_out], &first.local[(t % T) * tile_out], tile_out * 4) == 0;
        }
        char b[32];
        snprintf(b, sizeof b, "; %u tiles %.1f", m, o.ms);
        batch_ms += b;
    }
    CHECK(alone);
    CHECK(batched);

    // the global view from an encoder that was set up for it alone
    feat = enc_sam_run(f.only, f.global, view_px, 1, err);
    const gbuf one = enc_clip_run(f.only_c, feat, view_pos, 1, err);
    std::vector<float> global_only(first.global.size());
    CHECK(one.id != 0);
    if (one.id) gpu_read(g, one, global_only.data(), global_only.size() * 4);
    const bool untouched = same(global_only, first.global);
    CHECK(untouched);
    printf("bits: %d more runs %s, each tile alone %s, in passes of %u, %u and %u %s, global view from an encoder set up for it alone %s\n", reps,
           again ? "identical" : "DIFFERENT", alone ? "identical" : "DIFFERENT", batches[0], batches[1], batches[2], batched ? "identical" : "DIFFERENT",
           untouched ? "identical" : "DIFFERENT");
    printf("GPU ms, one command buffer, warm, median of %d: %u tiles %.1f, global view %.1f, both %.1f (wall %.1f)%s\n\n", reps, T,
           median(tiles_ms), median(global_ms), median(page_ms), median(page_wall), batch_ms.c_str());
}

} // namespace

int main(int argc, char ** argv) {
    fixture f;
    f.goldens = test_arg(argc, argv, 2);
    std::string err;
    if (!f.env.open(test_arg(argc, argv, 1), f.goldens, err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
    gpu * g = f.g = f.env.g;
    const std::vector<sam_view> sam_views = { { tile_px, max_tiles }, { view_px, 1 } };
    const std::vector<clip_view> clip_views = { { tile_pos, max_tiles }, { view_pos, 1 } };
    bool ok = enc_sam_init(f.s, g, f.env.mm, f.env.mm_buf, sam_views, true, err) && enc_clip_init(f.c, g, f.env.mm, f.env.mm_buf, clip_views, true, err);
    ok = ok && enc_sam_init(f.p, g, f.env.mm, f.env.mm_buf, { { tile_px, pass_tiles }, { view_px, 1 } }, false, err);
    ok = ok && enc_clip_init(f.pc, g, f.env.mm, f.env.mm_buf, { { tile_pos, pass_tiles }, { view_pos, 1 } }, false, err);
    ok = ok && enc_sam_init(f.only, g, f.env.mm, f.env.mm_buf, { { view_px, 1 } }, false, err);
    ok = ok && enc_clip_init(f.only_c, g, f.env.mm, f.env.mm_buf, { { view_pos, 1 } }, false, err);
    if (!ok) { fprintf(stderr, "%s\n", err.c_str()); return 1; }

    // the buffers of the tower and the projector, as enc_clip_init sizes them
    size_t rows = 0, proj_rows = 0;
    const size_t w = f.pc.c;
    for (const enc_clip::view & v : f.pc.views) {
        rows = std::max(rows, v.chunk * rows8(v.n));
        proj_rows = std::max<size_t>(proj_rows, v.chunk * (v.n - 1));
    }
    for (gbuf b : { f.pc.x[0], f.pc.x[1], f.pc.h, f.pc.mid, f.pc.t }) f.clip_bufs.push_back({ b, rows * w * 4 });
    f.clip_bufs.push_back({ f.pc.wide, rows * std::max<size_t>(3 * w, f.pc.c_ffn) * 4 });
    f.clip_bufs.push_back({ f.pc.proj_in, proj_rows * 2 * w * 4 });
    for (const enc_clip::view & v : f.pc.views) f.clip_bufs.push_back({ v.out, (size_t) v.max_n * (v.n - 1) * f.pc.c_out * 4 });

    // what a stage reads and writes: the widest is the tokens of the SAM grids, as large as the pixels
    f.cap = (size_t) max_tiles * 3 * tile_px * tile_px * 4;
    size_t sam_bytes = 0, clip_bytes = 0, most = f.cap;
    for (const enc_sam::owned & o : f.p.bufs) {
        sam_bytes += o.bytes;
        most = std::max(most, o.bytes);
    }
    for (const enc_sam::owned & o : f.clip_bufs) clip_bytes += o.bytes;
    f.nan.assign(most / 4, NAN);
    f.bx = gpu_alloc(g, f.cap);
    f.by = gpu_alloc(g, f.cap);
    f.bsam = gpu_alloc(g, max_tiles * tile_pos * w * 4);
    f.tiles = gpu_alloc(g, (size_t) pass_tiles * 3 * tile_px * tile_px * 4);
    f.global = gpu_alloc(g, (size_t) 3 * view_px * view_px * 4);
    printf("buffers of an encoder set up for passes of %u tiles and of the %u view: SAM %.0f MB, CLIP and projector %.0f MB\n\n", pass_tiles, view_px,
           sam_bytes / 1048576.0, clip_bytes / 1048576.0);

    run_page(f, "v1-positive-tiles", "test-1-positive.png");
    run_page(f, "v1-grid", "test-multi-grid.jpg");
    run_page(f, "v1-webpage", "webpage-tall.png");

    for (enc_sam * e : { &f.s, &f.p, &f.only }) enc_sam_free(*e);
    for (enc_clip * e : { &f.c, &f.pc, &f.only_c }) enc_clip_free(*e);
    for (gbuf b : { f.bx, f.by, f.bsam, f.tiles, f.global }) gpu_free(g, b);
    return test_result("gpu_tiles");
}
