// The SAM encoder against the per-op cases and the HF dumps of a real run.
#include "enc_sam.h"
#include "op_cases.h"
#include "ops_sam.h"
#include "test.h"

#include <algorithm>
#include <chrono>
#include <cstring>

using namespace eng;

namespace {

// [C,H,W] or [1,C,H,W] -> [HW][C]
std::vector<float> chw_to_tokens(const npy_array & a) {
    const size_t hw = a.shape[a.shape.size() - 1] * a.shape[a.shape.size() - 2], ch = a.count() / hw;
    std::vector<float> t(a.count());
    for (size_t k = 0; k < ch; k++) for (size_t i = 0; i < hw; i++) t[i * ch + k] = a.as<float>()[k * hw + i];
    return t;
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

struct checker {
    gpu * g;
    // reads [n][c] back and compares
    op_diff operator()(const char * what, const std::string & name, gbuf b, size_t n, size_t c, const float * want, double tol) const {
        std::vector<float> got(n * c);
        gpu_read(g, b, got.data(), got.size() * 4);
        const op_diff d = op_compare(got.data(), want, got.size());
        printf("  %-18s %-28s %5zu x %-4zu  rel %.2e  max abs %.2e%s\n", what, name.c_str(), n, c, d.rel, d.max_abs, d.rel <= tol ? "" : "  FAIL");
        CHECK(d.rel <= tol);
        return d;
    }
};

} // namespace

int main(int argc, char ** argv) {
    op_env env;
    std::string err;
    if (!env.open(test_arg(argc, argv, 1), test_arg(argc, argv, 2), err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
    gpu * g = env.g;
    const checker check = { g };
    enc_sam s;
    if (!enc_sam_init(s, g, env.mm, env.mm_buf, { { 1024, 1 } }, true, err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
    const size_t side = s.side, n = side * side, w = s.c, n_blocks = s.blocks.size(), px = side * s.patch.stride;
    const size_t nw = (side + s.win - 1) / s.win, n_part = nw * nw * s.win * s.win;
    const double tol = 1e-5, tol_chain = 2e-4;
    const int reps = 9;
    for (size_t i = 0; i < n_blocks; i++) CHECK_EQ(s.blocks[i].global, i % 3 == 2);

    // the buffers ops and stages are fed from and write to; the widest input is the QKV of the windows.
    // zero stays zero: the bias and the residual of the cases that have none.
    const size_t cap = rows8(n_part) * 3 * w * 4;
    gbuf bx = gpu_alloc(g, cap), by = gpu_alloc(g, cap), bpix = gpu_alloc(g, 3 * px * px * 4), zero = gpu_alloc(g, n * w * 4);
    const gweight no_bias = { zero, TENSOR_F32 };

    printf("op cases (gate %.0e)\n", tol);
    int ran = 0;
    double attn_ms[2] = { 0, 0 };   // windows, global
    for (const op_case & k : op_cases_load(env.ops)) {
        npy_array x, want;
        if (k.op == "conv2d" && k.name.compare(0, 4, "sam_") == 0) {
            CHECK(env.load(k.in.at("x"), x) && env.load(k.out.at("y"), want) && x.shape.size() == 3);
            const enc_sam::conv * cv = nullptr;
            for (const enc_sam::conv * v : { &s.patch, &s.neck0, &s.neck2, &s.net2, &s.net3 }) if (v->w.b.offset == env.weight(k.w[0]).b.offset) cv = v;
            CHECK(cv && k.par.at("k") == std::to_string(cv->k) && k.par.at("stride") == std::to_string(cv->stride) && k.par.at("pad") == std::to_string(cv->pad));
            if (!cv) continue;
            const bool chw = cv == &s.patch;   // the pixels are the one input the encoder takes as [C][H][W]
            const std::vector<float> in = chw ? std::vector<float>(x.as<float>(), x.as<float>() + x.count()) : chw_to_tokens(x);
            const size_t rows = want.count() / cv->c_out;
            gpu_write(g, bx, in.data(), in.size() * 4);
            enc_sam_conv(s, *cv, bx, chw, (uint32_t) x.shape[1], by);
            if (k.par.at("bias") == "1") op_bias_act(g, by, env.weight(k.w[1]), by, (uint32_t) rows, cv->c_out, ACT_NONE);
            check(k.op.c_str(), k.name, by, rows, cv->c_out, chw_to_tokens(want).data(), tol);
        } else if (k.op == "add_pos" || k.op == "window_partition" || k.op == "window_unpartition") {
            CHECK(env.load(k.in.at("x"), x) && env.load(k.out.at("y"), want) && x.count() == (k.op == "window_unpartition" ? n_part : n) * w);
            gpu_write(g, bx, x.data.data(), x.data.size());
            if (k.op == "add_pos") enc_sam_add_pos(s, bx, by);
            else if (k.op == "window_partition") op_window_partition(g, bx, by, 1, s.side, s.win, s.c);
            else op_window_unpartition_add(g, bx, no_bias, zero, by, 1, s.side, s.win, s.c);
            check(k.op.c_str(), k.name, by, want.count() / w, w, want.as<float>(), tol);
        } else if (k.op == "sam_rel_pos" || k.op == "sam_attn_core") {
            npy_array rel_h, rel_w;
            CHECK(env.load(k.in.at("qkv"), x) && x.shape.size() == 4 && x.shape[3] == 3 * w);
            CHECK(k.par.at("heads") == std::to_string(s.heads) && k.par.at("head_dim") == "64");
            const uint32_t n_win = (uint32_t) x.shape[0], sd = (uint32_t) x.shape[1];
            const size_t rows = (size_t) n_win * s.heads * sd * sd;
            gpu_write(g, bx, x.data.data(), x.data.size());
            op_sam_qkv_split(g, bx, no_bias, s.q, s.k, s.v, n_win, sd * sd, s.heads);
            if (k.op == "sam_rel_pos") {
                CHECK(env.load(k.out.at("rel_h"), rel_h) && env.load(k.out.at("rel_w"), rel_w) && rel_h.count() == rows * sd);
                op_sam_rel_pos(g, s.q, env.weight(k.w[0]), env.weight(k.w[1]), s.rel_h, s.rel_w, n_win, sd, s.heads);
                check(k.op.c_str(), k.name + ".rel_h", s.rel_h, rows, sd, rel_h.as<float>(), tol);
                check(k.op.c_str(), k.name + ".rel_w", s.rel_w, rows, sd, rel_w.as<float>(), tol);
            } else {
                CHECK(env.load(k.in.at("rel_h"), rel_h) && env.load(k.in.at("rel_w"), rel_w) && env.load(k.out.at("y"), want) && rel_h.count() == rows * sd);
                gpu_write(g, s.rel_h, rel_h.data.data(), rel_h.data.size());
                gpu_write(g, s.rel_w, rel_w.data.data(), rel_w.data.size());
                std::vector<double> ms;
                for (int r = 0; r < reps; r++) {
                    op_sam_attn(g, s.q, s.k, s.v, s.rel_h, s.rel_w, s.row_max, by, n_win, sd, s.heads, std::stof(k.par.at("scale")));
                    gpu_sync(g);
                    ms.push_back(gpu_last_ms(g));
                }
                attn_ms[n_win == 1] = median(ms);
                check(k.op.c_str(), k.name, by, want.count() / w, w, want.as<float>(), tol);
            }
        } else if (k.op == "sam_attn" || k.op == "sam_block") {
            CHECK(env.load(k.in.at("x"), x) && env.load(k.out.at("y"), want));
            const uint32_t i = (uint32_t) std::stoul(k.name.substr(7));   // sam_blk<i>...
            const size_t rows = x.count() / w;
            gpu_write(g, bx, x.data.data(), x.data.size());
            if (k.op == "sam_attn") {
                CHECK(k.w[0] == "mmproj:v.sam.blk." + std::to_string(i) + ".attn.qkv.weight" && rows == (s.blocks[i].global ? n : n_part));
                enc_sam_attn(s, i, bx, by);
                op_bias_act(g, by, s.blocks[i].out_b, by, (uint32_t) rows, s.c, ACT_NONE);
            } else {
                CHECK(k.w[0] == "mmproj:v.sam.blk." + std::to_string(i) + ".pre_ln.weight" && (k.par.at("window") == "0") == s.blocks[i].global);
                enc_sam_block(s, i, bx, by);
            }
            check(k.op.c_str(), k.name, by, rows, w, want.as<float>(), tol);
        } else {
            continue;
        }
        ran++;
    }
    CHECK_EQ(ran, 16);

    // the HF dumps: stage i is the patch embedding, the position add, the blocks, the neck, net_2, net_3
    const std::string hf_dir = std::string(argv[2]) + "/v1-test1-view/";
    const size_t n_stages = n_blocks + 5, s_neck = n_blocks + 2;
    const uint32_t side2 = s.net2.out(s.side), side3 = s.net3.out(side2);
    std::vector<std::string> names = { "sam_patch_embed", "sam_block_00_in" };
    for (size_t i = 0; i < n_blocks; i++) { char b[32]; snprintf(b, sizeof b, "sam_block_%02zu_out", i); names.push_back(b); }
    for (const char * name : { "sam_neck_out", "sam_net2_out", "sam_net3_out" }) names.push_back(name);
    const auto rows = [&](size_t i) { return i <= s_neck ? n : i == s_neck + 1 ? (size_t) side2 * side2 : (size_t) side3 * side3; };
    const auto cols = [&](size_t i) { return i < s_neck ? w : (size_t) (i == s_neck ? s.neck2 : i == s_neck + 1 ? s.net2 : s.net3).c_out; };
    std::vector<std::vector<float>> hf(n_stages);
    npy_array pixels, a;
    CHECK(npy_load(hf_dir + "pixels.npy", pixels) && pixels.count() == 3 * px * px);
    for (size_t i = 0; i < n_stages; i++) {
        CHECK(npy_load(hf_dir + names[i] + ".npy", a) && a.count() == rows(i) * cols(i));
        hf[i] = i < s_neck ? std::vector<float>(a.as<float>(), a.as<float>() + a.count()) : chw_to_tokens(a);
    }
    if (test_failures) return test_result("gpu_sam");
    gpu_write(g, bpix, pixels.data.data(), pixels.data.size());

    const auto stage = [&](size_t i, gbuf in, gbuf out) {
        if (i == 0) enc_sam_patch_embed(s, in, out);
        else if (i == 1) enc_sam_add_pos(s, in, out);
        else if (i < s_neck) enc_sam_block(s, (uint32_t) (i - 2), in, out);
        else if (i == s_neck) enc_sam_neck(s, in, out);
        else if (i == s_neck + 1) enc_sam_conv(s, s.net2, in, false, s.side, out);
        else enc_sam_conv(s, s.net3, in, false, side2, out);
    };

    printf("stages, each from the HF dump of its input (gate %.0e)\n", tol);
    std::vector<double> stage_ms(n_stages);
    std::vector<op_diff> per_stage(n_stages);
    for (size_t i = 0; i < n_stages; i++) {
        if (i > 0) gpu_write(g, bx, hf[i - 1].data(), hf[i - 1].size() * 4);
        std::vector<double> ms;
        for (int r = 0; r < reps; r++) { stage(i, i ? bx : bpix, by); gpu_sync(g); ms.push_back(gpu_last_ms(g)); }
        stage_ms[i] = median(ms);
        per_stage[i] = check("stage", names[i], by, rows(i), cols(i), hf[i].data(), tol);
    }

    printf("chained from the pixels (gate %.0e)\n", tol_chain);
    const auto kept = [&](const enc_sam & e, size_t i) { return i < s_neck ? e.x[i] : i == s_neck ? e.neck_out : i == s_neck + 1 ? e.net2_out : e.out; };
    gbuf out = enc_sam_run(s, bpix, (uint32_t) px, 1, err);
    CHECK(out.id == s.out.id);
    std::vector<op_diff> chained(n_stages);
    for (size_t i = 0; i < n_stages; i++) chained[i] = check("chained", names[i], kept(s, i), rows(i), cols(i), hf[i].data(), tol_chain);

    // as the engine runs it: the stages in place in one buffer. No result may depend on what scratch held before,
    // the rows that pad a tensor to a tile included, so a run on scratch full of NaN must give the same bits.
    enc_sam p;
    CHECK(enc_sam_init(p, g, env.mm, env.mm_buf, { { 1024, 1 } }, false, err));
    const size_t out_n = rows(n_stages - 1) * cols(n_stages - 1);
    std::vector<float> first(out_n), again(out_n);
    gpu_read(g, out, first.data(), out_n * 4);
    std::vector<double> pass_ms, pass_wall;
    bool same = true;
    for (int r = 0; r < reps + 1; r++) {
        if (r == 1) {
            size_t most = 0;
            for (const enc_sam::owned & o : p.bufs) most = std::max(most, o.bytes);
            const std::vector<float> nan(most / 4, NAN);
            for (const enc_sam::owned & o : p.bufs) gpu_write(g, o.b, nan.data(), o.bytes);
        }
        const auto t0 = std::chrono::steady_clock::now();
        out = enc_sam_run(p, bpix, (uint32_t) px, 1, err);
        gpu_sync(g);
        pass_wall.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        pass_ms.push_back(gpu_last_ms(g));
        gpu_read(g, out, again.data(), out_n * 4);
        same = same && memcmp(first.data(), again.data(), out_n * 4) == 0;
    }
    CHECK(same);
    printf("net_3 output of %d more runs, one on scratch full of NaN: %s\n", reps + 1, same ? "bit-identical" : "DIFFERENT");

    err.clear();
    CHECK(enc_sam_run(p, bpix, 640, 1, err).id == 0 && !err.empty());
    printf("a view size it was not set up for is refused: %s\n", err.c_str());

    printf("summary: relative L2 (max abs) against the HF dumps; GPU ms of the stage, warm, median of %d (indicative: the GPU is shared)\n", reps);
    printf("  %-18s %-22s %-22s %s\n", "", "per stage", "chained", "ms");
    double sum_ms = 0;
    for (size_t i = 0; i < n_stages; i++) {
        printf("  %-18s %.2e (%.2e)    %.2e (%.2e)    %7.3f\n", names[i].c_str(), per_stage[i].rel, per_stage[i].max_abs, chained[i].rel, chained[i].max_abs, stage_ms[i]);
        sum_ms += stage_ms[i];
    }
    printf("  attention alone, of a block's time: windows %.3f ms, global %.3f ms\n", attn_ms[0], attn_ms[1]);
    printf("  whole pass: stages summed %.2f ms, one command buffer %.2f ms, wall %.2f ms\n", sum_ms, median(pass_ms), median(pass_wall));

    enc_sam_free(p);
    enc_sam_free(s);
    for (gbuf b : { bx, by, bpix, zero }) gpu_free(g, b);
    return test_result("gpu_sam");
}
