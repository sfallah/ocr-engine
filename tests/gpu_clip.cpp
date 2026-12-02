// The CLIP tower and the projector against the per-op cases and the HF dumps of a real run.
#include "enc_clip.h"
#include "op_cases.h"
#include "ops_clip.h"
#include "test.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <functional>

using namespace eng;

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main(int argc, char ** argv) {
    op_env env;
    std::string err;
    if (!env.open(test_arg(argc, argv, 1), test_arg(argc, argv, 2), err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
    gpu * g = env.g;
    enc_clip c;
    if (!enc_clip_init(c, g, env.mm, env.mm_buf, { { 256, 1 } }, true, err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
    const size_t n = c.n, n_pos = n - 1, w = c.c, n_layers = c.layers.size();
    const double tol = 1e-5, tol_chain = 2e-4;
    const int reps = 9;

    // What a stage reads (bx, and the SAM features in bsam) and writes (by). bx and by start every case full of
    // NaN: a kernel that let a padding row into a result, or left part of a result unwritten, fails the comparison.
    const size_t cap = rows8(n) * std::max<size_t>(3 * w, c.c_ffn) * 4;
    const std::vector<float> nan(cap / 4, NAN);
    gbuf bx = gpu_alloc(g, cap), by = gpu_alloc(g, cap), bsam = gpu_alloc(g, n_pos * w * 4);
    const auto put = [&](const npy_array & a) {
        CHECK(a.data.size() <= cap);
        gpu_write(g, bx, nan.data(), cap);
        gpu_write(g, by, nan.data(), cap);
        if (!a.data.empty() && a.data.size() <= cap) gpu_write(g, bx, a.data.data(), a.data.size());
    };
    // [C,H,W] -> [HW][C]
    const auto put_sam = [&](const npy_array & a) {
        CHECK_EQ(a.count(), n_pos * w);
        if (a.count() != n_pos * w) return;
        std::vector<float> t(a.count());
        for (size_t k = 0; k < w; k++) for (size_t i = 0; i < n_pos; i++) t[i * w + k] = a.as<float>()[k * n_pos + i];
        gpu_write(g, bsam, t.data(), t.size() * 4);
    };
    const auto check = [&](const char * what, const std::string & name, gbuf b, size_t rows, size_t cols, const npy_array & want, double gate) {
        std::vector<float> got(rows * cols);
        CHECK_EQ(want.count(), got.size());
        if (want.count() != got.size()) return op_diff{ INFINITY, INFINITY };
        gpu_read(g, b, got.data(), got.size() * 4);
        const op_diff d = op_compare(got.data(), want.as<float>(), got.size());
        printf("  %-14s %-22s %4zu x %-4zu  rel %.2e  max abs %.2e%s\n", what, name.c_str(), rows, cols, d.rel, d.max_abs, d.rel <= gate ? "" : "  FAIL");
        CHECK(d.rel <= gate);
        return d;
    };

    printf("op cases (gate %.0e)\n", tol);
    int ran = 0;
    npy_array qkv;
    for (const op_case & k : op_cases_load(env.ops)) {
        if (k.op != "clip_embed" && k.op != "clip_attn_core" && k.op != "clip_layer" && k.op != "proj_concat" && k.name != "projector") continue;
        std::map<std::string, npy_array> in;
        npy_array want;
        bool ok = env.load(k.out.at("y"), want);
        for (const auto & f : k.in) ok = ok && env.load(f.second, in[f.first]);
        CHECK(ok);
        if (!ok) continue;
        size_t rows = n, cols = w;
        if (k.op == "clip_embed") {
            put({});
            put_sam(in.at("x"));
            enc_clip_embed(c, bsam, by);
        } else if (k.op == "clip_attn_core") {
            CHECK(k.par.at("heads") == std::to_string(c.heads) && k.par.at("head_dim") == "64" && k.par.at("scale") == "0.125");
            qkv = in.at("qkv");
            put(qkv);
            op_clip_attn(g, bx, by, 1, c.n, c.heads);
        } else if (k.op == "clip_layer") {
            const uint32_t i = (uint32_t) std::stoul(k.name.substr(6));   // clip_l<i>
            CHECK(i < n_layers && k.w[0] == "mmproj:v.blk." + std::to_string(i) + ".ln1.weight");
            if (i >= n_layers) continue;
            put(in.at("x"));
            enc_clip_layer(c, i, bx, by);
        } else if (k.op == "proj_concat") {
            put(in.at("clip"));
            put_sam(in.at("sam"));
            enc_clip_proj_in(c, bx, bsam, by);
            rows = n_pos;
            cols = 2 * w;
        } else {
            put(in.at("x"));
            enc_clip_project(c, bx, by);
            rows = n_pos;
            cols = c.c_out;
        }
        check(k.op.c_str(), k.name, by, rows, cols, want, tol);
        ran++;
    }
    CHECK_EQ(ran, 7);

    // the HF dumps: stage s is the embeddings, the pre-LN, the layers, the projector input, the projector output
    const std::string hf_dir = std::string(argv[2]) + "/v1-test1-view/";
    const size_t n_stages = n_layers + 4, s_proj_in = n_layers + 2, s_out = n_layers + 3;
    std::vector<std::string> names = { "clip_embeddings", "clip_pre_ln" };
    for (size_t i = 0; i < n_layers; i++) { char b[32]; snprintf(b, sizeof b, "clip_layer_%02zu_out", i); names.push_back(b); }
    names.push_back("proj_in");
    names.push_back("proj_out");
    const auto rows = [&](size_t s) { return s < s_proj_in ? n : n_pos; };
    const auto cols = [&](size_t s) { return s < s_proj_in ? w : s == s_proj_in ? 2 * w : (size_t) c.c_out; };
    std::vector<npy_array> hf(n_stages);
    npy_array sam;
    CHECK(npy_load(hf_dir + "sam_net3_out.npy", sam));
    for (size_t s = 0; s < n_stages; s++) CHECK(npy_load(hf_dir + names[s] + ".npy", hf[s]) && hf[s].count() == rows(s) * cols(s));
    put_sam(sam);
    if (test_failures) return test_result("gpu_clip");

    const auto stage = [&](size_t s) {
        if (s == 0) enc_clip_embed(c, bsam, by);
        else if (s == 1) enc_clip_pre_ln(c, bx, by);
        else if (s < s_proj_in) enc_clip_layer(c, (uint32_t) (s - 2), bx, by);
        else if (s == s_proj_in) enc_clip_proj_in(c, bx, bsam, by);
        else enc_clip_project(c, bx, by);
    };

    printf("stages, each from the HF dump of its input (gate %.0e)\n", tol);
    std::vector<op_diff> per_stage(n_stages);
    for (size_t s = 0; s < n_stages; s++) {
        put(s > 0 ? hf[s - 1] : npy_array{});
        stage(s);
        per_stage[s] = check("stage", names[s], by, rows(s), cols(s), hf[s], tol);
    }

    printf("chained from sam_net3_out (gate %.0e)\n", tol_chain);
    gbuf out = enc_clip_run(c, bsam, (uint32_t) n_pos, 1, err);
    CHECK(out.id == c.out.id);
    std::vector<op_diff> chained(n_stages);
    for (size_t s = 0; s < n_stages; s++) {
        const gbuf b = s < s_proj_in ? c.x[s] : s == s_proj_in ? c.proj_in : c.out;
        chained[s] = check("chained", names[s], b, rows(s), cols(s), hf[s], tol_chain);
    }

    // As the engine runs it, on two alternating buffers. Every scratch value has to be written before it is
    // read, padding rows included, so a run on scratch full of NaN must give the same bits.
    enc_clip p;
    CHECK(enc_clip_init(p, g, env.mm, env.mm_buf, { { 256, 1 } }, false, err));
    const size_t out_bytes = n_pos * c.c_out * 4;
    std::vector<float> first(out_bytes / 4), again(out_bytes / 4);
    gpu_read(g, out, first.data(), out_bytes);
    std::vector<double> pass_ms, pass_wall;
    bool same = true;
    for (int r = 0; r < reps + 1; r++) {
        if (r == 1) {
            for (gbuf b : { p.x[0], p.x[1], p.h, p.mid, p.t }) gpu_write(g, b, nan.data(), rows8(n) * w * 4);
            gpu_write(g, p.wide, nan.data(), cap);
            gpu_write(g, p.proj_in, nan.data(), n_pos * 2 * w * 4);
            gpu_write(g, p.out, nan.data(), out_bytes);
        }
        const auto t0 = std::chrono::steady_clock::now();
        out = enc_clip_run(p, bsam, (uint32_t) n_pos, 1, err);
        gpu_sync(g);
        pass_wall.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        pass_ms.push_back(gpu_last_ms(g));
        gpu_read(g, out, again.data(), out_bytes);
        same = same && memcmp(first.data(), again.data(), out_bytes) == 0;
    }
    CHECK(same);
    printf("projector output of %d more runs, one of them on scratch full of NaN: %s\n", reps + 1, same ? "bit-identical" : "DIFFERENT");

    err.clear();
    CHECK(enc_clip_run(p, bsam, 100, 1, err).id == 0 && !err.empty());
    printf("a grid it was not set up for is refused: %s\n", err.c_str());

    const auto worst = [&](const std::vector<op_diff> & d) {
        size_t m = 2;
        for (size_t s = 2; s < s_proj_in; s++) if (d[s].rel > d[m].rel) m = s;
        return m;
    };
    printf("summary against the HF dumps, relative L2 (max abs)\n");
    printf("  %-18s %-25s %s\n", "", "per stage", "chained");
    const auto line = [&](const char * label, size_t s) {
        printf("  %-18s %.2e (%.2e)       %.2e (%.2e)\n", label, per_stage[s].rel, per_stage[s].max_abs, chained[s].rel, chained[s].max_abs);
    };
    line("embeddings", 0);
    line("pre-LN", 1);
    line("layer 0", 2);
    const size_t wp = worst(per_stage), wc = worst(chained);
    printf("  %-18s %.2e (%.2e) at %-2zu %.2e (%.2e) at %zu\n", "worst layer", per_stage[wp].rel, per_stage[wp].max_abs, wp - 2, chained[wc].rel, chained[wc].max_abs, wc - 2);
    line("last layer", s_proj_in - 1);
    line("projector input", s_proj_in);
    line("projector output", s_out);

    // every stage and the attention of a layer alone, each in its own command buffer
    const auto timed = [&](const npy_array & in, const std::function<void()> & f) {
        put(in);
        std::vector<double> ms;
        for (int r = 0; r < reps; r++) { f(); gpu_sync(g); ms.push_back(gpu_last_ms(g)); }
        return median(ms);
    };
    std::vector<double> stage_ms(n_stages);
    for (size_t s = 0; s < n_stages; s++) stage_ms[s] = timed(s > 0 ? hf[s - 1] : npy_array{}, [&] { stage(s); });
    const double attn_ms = timed(qkv, [&] { op_clip_attn(g, bx, by, 1, c.n, c.heads); });
    double layers_ms = 0;
    for (size_t s = 2; s < s_proj_in; s++) layers_ms += stage_ms[s];
    printf("GPU time in ms, warm, median of %d; indicative, the GPU is shared\n", reps);
    printf("  embeddings %.3f   pre-LN %.3f   %zu layers %.2f (%.3f each, of which attention %.3f)   projector input %.3f   projector %.3f\n",
           stage_ms[0], stage_ms[1], n_layers, layers_ms, layers_ms / n_layers, attn_ms, stage_ms[s_proj_in], stage_ms[s_out]);
    printf("  whole pass in one command buffer %.2f   wall, with encoding %.2f\n", median(pass_ms), median(pass_wall));

    enc_clip_free(p);
    enc_clip_free(c);
    for (gbuf b : { bx, by, bsam }) gpu_free(g, b);
    return test_result("gpu_clip");
}
