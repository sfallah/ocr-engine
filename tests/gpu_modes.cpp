// The single views of DeepSeek-OCR's other modes (Tiny 512, Small 640, Large 1280) against the HF fp32 dumps: the
// tables resized for the view, every stage of the encoder on its own and chained, the pixels from the image file, and
// the token ids end to end with the f32 cache.
#include "enc_clip.h"
#include "enc_sam.h"
#include "engine.h"
#include "image.h"
#include "op_cases.h"
#include "test.h"

#include <cstring>

using namespace eng;

namespace {

// as gpu_tiles
const double tol_table = 2e-6, tol = 1e-5, tol_out = 3e-4;

struct set { const char * name, * file, * mode; uint32_t size; int n_prompt; uint64_t metal, sm121, sm89, sm61; };   // fingerprints of proj_out
const set sets[] = {
    { "v1-tiny-positive", "test-1-positive.png", "tiny", 512, 78, 0x65a9db06b9967454ull, 0x4ea9450f9a3ea23cull, 0x49b67354ace46f70ull, 0x0d194109e06841a6ull },
    { "v1-tiny-grid", "test-multi-grid.jpg", "tiny", 512, 78, 0xa3d2d4c39bb65cdaull, 0xf6df4c7e04d84eaaull, 0x8e0e06fad382ad1cull, 0xf2c3cdd22226c438ull },
    { "v1-small-positive", "test-1-positive.png", "small", 640, 116, 0x736b5d5d35d52254ull, 0xb7118f903bd3aae5ull, 0x3366d9aa63dd854dull, 0x352b815b25de6255ull },
    { "v1-small-grid", "test-multi-grid.jpg", "small", 640, 116, 0x6785a79db9665deaull, 0xc3ea33e7fe29f975ull, 0x1b0736f020326cf1ull, 0x47bbe903cc0015c3ull },
    { "v1-large-grid", "test-multi-grid.jpg", "large", 1280, 426, 0x1e4bb61a517ddb5full, 0xbba22dae92d40893ull, 0xb860c81ac7858f32ull, 0xaaaf4ae766b7761full },
    { "v1-large-tables", "paper-tables.png", "large", 1280, 426, 0x09f08db3626f2223ull, 0x585e83cd1e2e7b0full, 0x30029b8a5244b8f5ull, 0x7134d4b7ac2fcb40ull },
};

std::string numbered(const char * prefix, size_t i, const char * suffix) {
    char b[8];
    snprintf(b, sizeof b, "%02zu", i);
    return std::string(prefix) + b + suffix;
}

// [C,H,W] -> [HW][C]
std::vector<float> chw_to_tokens(const npy_array & a) {
    const size_t ch = a.shape[1], hw = a.shape[2] * a.shape[3];
    std::vector<float> x(a.count());
    for (size_t k = 0; k < ch; k++) for (size_t p = 0; p < hw; p++) x[p * ch + k] = a.as<float>()[k * hw + p];
    return x;
}

struct stage {
    std::string name;
    size_t n = 0, c = 0, stride = 0;   // rows of the dump, their width, rows on the device
    bool chw = false;
    std::vector<float> hf;
};

std::vector<float> read(gpu * g, gbuf b, const stage & st) {
    std::vector<float> x(st.n * st.c);
    gpu_read(g, b, x.data(), x.size() * 4);
    return x;
}

void encoder(op_env & env, const set & t, const std::string & goldens) {
    gpu * g = env.g;
    const std::string dir = goldens + "/" + t.name + "/";
    const int failed = test_failures;
    std::string err;
    enc_sam s;
    enc_clip c;
    const uint32_t side = t.size / 16, side3 = side / 4, n_pos = side3 * side3;
    CHECK(enc_sam_init(s, g, env.mm, env.mm_buf, { { t.size, 1 } }, true, err) && enc_clip_init(c, g, env.mm, env.mm_buf, { { n_pos, 1 } }, true, err));
    if (test_failures > failed) { fprintf(stderr, "%s\n", err.c_str()); return; }
    const size_t n = (size_t) side * side, w = s.c, n_blocks = s.blocks.size(), n_layers = c.layers.size();
    printf("%s: %s, %u x %u view\n", t.name, t.mode, t.size, t.size);

    npy_array a;
    const auto table = [&](const std::string & file, const std::vector<float> & got) {
        CHECK(npy_load(dir + file + ".npy", a) && a.count() == got.size());
        if (a.count() != got.size()) return;
        const op_diff d = op_compare(got.data(), a.as<float>(), got.size());
        printf("  table %-26s rel %.2e  max abs %.2e%s\n", file.c_str(), d.rel, d.max_abs, d.rel <= tol_table ? "" : "  FAIL");
        CHECK(d.rel <= tol_table);
    };
    const auto device = [&](const gweight & tw, size_t count) {
        std::vector<float> x(count);
        gpu_read(g, tw.b, x.data(), count * 4);
        return x;
    };
    const auto gathered = [&](const gweight & tw) {
        const std::vector<float> tab = device(tw, (2 * side - 1) * 64);
        std::vector<float> x(n * 64);
        for (size_t q = 0; q < side; q++) for (size_t k = 0; k < side; k++) memcpy(&x[(q * side + k) * 64], &tab[(q + side - 1 - k) * 64], 64 * 4);
        return x;
    };
    table("sam_pos_embed", device(s.cur->pos, n * w));
    table("clip_pos_embed", device(c.cur->pos, (size_t) c.n * c.c));
    table("sam_block_02_rel_pos_h", gathered(s.cur->pos_h[2]));
    table("sam_block_02_rel_pos_w", gathered(s.cur->pos_w[2]));

    const size_t s_neck = n_blocks + 2, s_clip = s_neck + 3, s_proj_in = s_clip + 2 + n_layers, side2 = side / 2, n2 = side2 * side2;
    std::vector<stage> st;
    const auto add = [&](const std::string & name, size_t rows, size_t cols, size_t stride, bool chw) { st.push_back({ name, rows, cols, stride, chw, {} }); };
    add("sam_patch_embed", n, w, n, false);
    add("sam_block_00_in", n, w, n, false);
    for (size_t i = 0; i < n_blocks; i++) add(numbered("sam_block_", i, "_out"), n, w, n, false);
    add("sam_neck_out", n, s.neck2.c_out, n, true);
    add("sam_net2_out", n2, s.net2.c_out, n2, true);
    add("sam_net3_out", n_pos, s.net3.c_out, n_pos, true);
    add("clip_embeddings", c.n, c.c, rows8(c.n), false);
    add("clip_pre_ln", c.n, c.c, rows8(c.n), false);
    for (size_t i = 0; i < n_layers; i++) add(numbered("clip_layer_", i, "_out"), c.n, c.c, rows8(c.n), false);
    add("proj_in", n_pos, 2 * c.c, n_pos, false);
    add("proj_out", n_pos, c.c_out, n_pos, false);
    size_t cap = 0;
    for (stage & e : st) {
        CHECK(npy_load(dir + e.name + ".npy", a) && a.count() == e.n * e.c);
        if (a.count() == e.n * e.c) e.hf = e.chw ? chw_to_tokens(a) : std::vector<float>(a.as<float>(), a.as<float>() + a.count());
        cap = std::max(cap, e.stride * e.c * 4);
    }
    npy_array pixels;
    CHECK(npy_load(dir + "pixels.npy", pixels) && pixels.count() == (size_t) 3 * t.size * t.size);
    if (test_failures > failed) return;
    cap = std::max(cap, pixels.data.size());
    const std::vector<float> nan(cap / 4, NAN);
    const gbuf bx = gpu_alloc(g, cap), by = gpu_alloc(g, cap), bsam = gpu_alloc(g, (size_t) n_pos * s.net3.c_out * 4), px = gpu_alloc(g, pixels.data.size());
    gpu_write(g, px, pixels.data.data(), pixels.data.size());
    gpu_write(g, bsam, st[s_clip - 1].hf.data(), st[s_clip - 1].hf.size() * 4);
    const auto run = [&](size_t i, gbuf in, gbuf out) {
        if (i == 0) enc_sam_patch_embed(s, in, out);
        else if (i == 1) enc_sam_add_pos(s, in, out);
        else if (i < s_neck) enc_sam_block(s, (uint32_t) (i - 2), in, out);
        else if (i == s_neck) enc_sam_neck(s, in, out);
        else if (i == s_neck + 1) enc_sam_conv(s, s.net2, in, false, s.side, out);
        else if (i == s_neck + 2) enc_sam_conv(s, s.net3, in, false, (uint32_t) side2, out);
        else if (i == s_clip) enc_clip_embed(c, in, out);
        else if (i == s_clip + 1) enc_clip_pre_ln(c, in, out);
        else if (i < s_proj_in) enc_clip_layer(c, (uint32_t) (i - s_clip - 2), in, out);
        else if (i == s_proj_in) enc_clip_proj_in(c, in, bsam, out);
        else enc_clip_project(c, in, out);
    };
    // each from the HF dump of its input, on buffers full of NaN
    std::vector<op_diff> alone(st.size()), chained(st.size());
    for (size_t i = 0; i < st.size(); i++) {
        gpu_write(g, bx, nan.data(), cap);
        gpu_write(g, by, nan.data(), cap);
        if (i > 0) gpu_write(g, bx, st[i - 1].hf.data(), st[i - 1].hf.size() * 4);
        run(i, i ? bx : px, by);
        alone[i] = op_compare(read(g, by, st[i]).data(), st[i].hf.data(), st[i].hf.size());
    }
    const gbuf feat = enc_sam_run(s, px, t.size, 1, err);
    const gbuf out = enc_clip_run(c, feat, n_pos, 1, err);
    CHECK(feat.id == s.out.id && out.id == c.out.id && out.id != 0);
    for (size_t i = 0; i < st.size(); i++) {
        const gbuf kept = i < s_neck ? s.x[i] : i == s_neck ? s.neck_out : i == s_neck + 1 ? s.net2_out : i == s_neck + 2 ? s.out
                        : i < s_proj_in ? c.x[i - s_clip] : i == s_proj_in ? c.proj_in : c.out;
        chained[i] = op_compare(read(g, kept, st[i]).data(), st[i].hf.data(), st[i].hf.size());
    }
    printf("  %-20s %-22s %s\n", "stage", "alone (gate 1e-05)", "chained from pixels.npy (gate 3e-04 at proj_out)");
    for (size_t i = 0; i < st.size(); i++) {
        const bool ok = alone[i].rel <= tol && (i + 1 < st.size() || chained[i].rel <= tol_out);
        printf("  %-20s %.2e (%.2e)    %.2e (%.2e)%s\n", st[i].name.c_str(), alone[i].rel, alone[i].max_abs, chained[i].rel, chained[i].max_abs, ok ? "" : "  FAIL");
        CHECK(alone[i].rel <= tol);
    }
    CHECK(chained.back().rel <= tol_out);
    std::vector<float> got(st.back().hf.size());
    gpu_read(g, out, got.data(), got.size() * 4);
    check_fingerprint("  proj_out", fnv1a(got.data(), got.size() * 4), gpu_arch(g), { { "metal Apple M3 Max", t.metal }, { "cuda sm_121", t.sm121 }, { "cuda sm_89", t.sm89 }, { "cuda sm_61", t.sm61 } });

    // the pixels of the image file, as the engine makes them
    image_u8 img;
    image_views views;
    image_mode m;
    CHECK(image_load(goldens + "/image/eval/" + t.file, img, err) && image_mode_named(t.mode, true, 640, m) && image_preprocess(img, m, views, err));
    CHECK(views.cols == 1 && views.rows == 1 && views.global_size == (int) t.size && views.global.size() * 4 == pixels.data.size() &&
          memcmp(views.global.data(), pixels.data.data(), pixels.data.size()) == 0);

    for (gbuf b : { bx, by, bsam, px }) gpu_free(g, b);
    enc_clip_free(c);
    enc_sam_free(s);
}

} // namespace

int main(int argc, char ** argv) {
    const std::string models = test_arg(argc, argv, 1), goldens = test_arg(argc, argv, 2);
    std::string err;
    {
        op_env env;
        if (!env.open(models, goldens, err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
        for (const set & t : sets) encoder(env, t, goldens);
    }

    // end to end from the image file, f32 cache, no guard (the goldens' greedy search), twice
    const std::string dir = models + "/deepseek-ai/";
    engine * e = engine_open(dir + "deepseek-ocr-bf16.gguf", dir + "mmproj-deepseek-ocr-bf16.gguf", 2048, err, false);
    CHECK(e != nullptr);
    if (!e) { fprintf(stderr, "%s\n", err.c_str()); return test_result("gpu_modes"); }
    for (const set & t : sets) {
        ocr_params p;
        p.prompt = "<image>\nFree OCR. ";
        CHECK(engine_mode(e, t.mode, p, err));
        image_u8 img;
        npy_array want;
        CHECK(image_load(goldens + "/image/eval/" + t.file, img, err));
        CHECK(npy_load(goldens + "/" + t.name + "/generated_token_ids.npy", want) && want.descr == "<i8");
        ocr_result a, b;
        CHECK(engine_ocr(e, img, p, a, err));
        size_t first = 0;
        while (first < a.ids.size() && first < want.count() && a.ids[first] == want.as<int64_t>()[first]) first++;
        CHECK_EQ(a.n_prompt, t.n_prompt);
        CHECK(a.ids.size() == want.count() && first == want.count() && !a.hit_limit);
        CHECK(engine_ocr(e, img, p, b, err) && b.ids == a.ids && b.text == a.text);
        const size_t n = a.ids.size();
        printf("%-18s %-5s prompt %d, %zu tokens, equal to HF up to %zu of %zu; encode %.1f ms, prefill %.1f ms, %.1f tok/s\n", t.name, t.mode, a.n_prompt, n,
               first, want.count(), b.encode_ms, b.prefill_ms, n > 1 ? (n - 1) / (b.decode_ms - b.first_token_ms) * 1e3 : 0.0);
    }
    // after the views were set up again for Tiny and Large, the 1024 view and the tiles still give their ids
    for (const char * c : { "v1-test1-view:test-1.jpeg:base", "v1-positive-tiles:test-1-positive.png:gundam" }) {
        const std::string s = c, name = s.substr(0, s.find(':')), rest = s.substr(s.find(':') + 1), file = rest.substr(0, rest.find(':'));
        ocr_params p;
        p.prompt = "<image>\nFree OCR. ";
        CHECK(engine_mode(e, rest.substr(rest.find(':') + 1), p, err));
        image_u8 img;
        npy_array want;
        ocr_result r;
        CHECK(image_load(goldens + "/image/eval/" + file, img, err) && engine_ocr(e, img, p, r, err));
        CHECK(npy_load(goldens + "/" + name + "/generated_token_ids.npy", want) && want.descr == "<i8");
        bool same = r.ids.size() == want.count();
        for (size_t i = 0; same && i < r.ids.size(); i++) same = r.ids[i] == want.as<int64_t>()[i];
        CHECK(same);
        printf("%-18s after the set-up for Tiny and Large: %zu tokens, %s HF\n", name.c_str(), r.ids.size(), same ? "equal to" : "DIFFERENT from");
    }
    engine_close(e);
    return test_result("gpu_modes");
}
