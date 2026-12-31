// The language-model decoder against the per-op cases and the HF dumps of a real run.
#include "dec.h"
#include "guard.h"
#include "op_cases.h"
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

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ids and masks, whatever integer type they were dumped as
static std::vector<int32_t> ints(const npy_array & a) {
    std::vector<int32_t> v(a.count());
    const size_t item = a.count() ? a.data.size() / a.count() : 0;
    for (size_t i = 0; i < v.size(); i++) v[i] = item == 8 ? (int32_t) a.as<int64_t>()[i] : item == 4 ? a.as<int32_t>()[i] : a.as<uint8_t>()[i];
    return v;
}

static size_t argmax(const float * v, size_t n) { return std::max_element(v, v + n) - v; }

int main(int argc, char ** argv) {
    op_env env;
    std::string err;
    if (!env.open(test_arg(argc, argv, 1), test_arg(argc, argv, 2), err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
    gpu * g = env.g;
    decoder * d = dec_open(g, env.lm, env.lm_buf, env.mm, env.mm_buf, 1024, true, err);
    if (!d) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
    const size_t c = dec_n_embd(d), n_vocab = dec_n_vocab(d), n_layer = dec_n_layer(d);
    const double tol = 1e-5, tol_logits = 3e-4;

    // A device tensor of dec_rows(n) rows. The padding rows hold NaN: a kernel that lets one into a result fails.
    const auto put = [&](const float * x, size_t n, size_t cols) {
        std::vector<float> v(dec_rows(n) * cols, NAN);
        if (x) memcpy(v.data(), x, n * cols * 4);
        gbuf b = gpu_alloc(g, v.size() * 4);
        gpu_write(g, b, v.data(), v.size() * 4);
        return b;
    };
    const auto get = [&](gbuf b, size_t count) {
        std::vector<float> v(count);
        gpu_read(g, b, v.data(), count * 4);
        return v;
    };
    const auto check = [&](const std::string & op, const std::string & name, size_t n, const std::vector<float> & got, const npy_array & want, double gate) {
        CHECK_EQ(want.count(), got.size());
        if (want.count() != got.size()) return op_diff{ INFINITY, INFINITY };
        const op_diff df = op_compare(got.data(), want.as<float>(), got.size());
        printf("  %-14s %-22s n=%-4zu rel %.2e  max abs %.2e%s", op.c_str(), name.c_str(), n, df.rel, df.max_abs, df.rel <= gate ? "" : "  FAIL");
        CHECK(df.rel <= gate);
        return df;
    };

    // ---- 1. per-op cases
    printf("op cases (gate %.0e); \"step\" = rows whose bits the kernels of a decode step reproduce\n", tol);
    int ran = 0, routing_diff = 0;
    double worst = 0;
    for (const op_case & k : op_cases_load(env.ops)) {
        const bool lm = k.name.compare(0, 3, "lm_") == 0;
        const size_t blk = k.w.empty() ? std::string::npos : k.w[0].find("blk.");
        const uint32_t il = blk == std::string::npos ? 0 : (uint32_t) atoi(k.w[0].c_str() + blk + 4);
        const auto has = [&](const char * s) { return k.name.find(s) != std::string::npos; };
        std::map<std::string, npy_array> in;
        npy_array want;
        op_diff df = { 0, 0 };

        // one tensor in, one out; the rows that also run alone, through the step kernels
        std::function<void(gbuf, gbuf, uint32_t)> stage;
        bool first_row_only = false;
        if (k.op == "linear" && lm) {
            const dec_weight w = has("attn_q") ? DEC_ATTN_Q : has("attn_k") ? DEC_ATTN_K : has("attn_v") ? DEC_ATTN_V : DEC_ATTN_OUT;
            stage = [=](gbuf x, gbuf y, uint32_t n) { dec_linear(d, il, w, x, y, n); };
        } else if (k.op == "rmsnorm" && lm) {
            const float eps = std::stof(k.par.at("eps"));
            if (k.name == "lm_final_norm") stage = [=](gbuf x, gbuf y, uint32_t n) { dec_final_norm(d, x, y, n); };
            else stage = [=, &env](gbuf x, gbuf y, uint32_t n) { op_rmsnorm(g, x, env.weight(k.w[0]), y, n, (uint32_t) c, eps); };
        } else if (k.op == "lm_attn") {
            stage = [=](gbuf x, gbuf y, uint32_t n) { dec_attn(d, il, x, y, n, n); };
            first_row_only = true;
        } else if (k.op == "swiglu_ffn") {
            stage = [=](gbuf x, gbuf y, uint32_t n) { dec_ffn(d, il, x, y, n); };
        } else if (k.op == "moe") {
            stage = [=](gbuf x, gbuf y, uint32_t n) { dec_moe(d, il, x, y, n); };
        } else if (k.op == "lm_layer") {
            stage = [=](gbuf x, gbuf y, uint32_t n) { dec_layer(d, il, x, y, n, n); };
            first_row_only = true;
        } else if (k.op == "lm_head") {
            stage = [=](gbuf x, gbuf y, uint32_t n) { dec_head(d, x, y, n); };
        } else if (k.op != "rope" && k.op != "lm_attn_core" && k.op != "moe_router" && k.op != "moe_routed" && k.op != "embed_lookup" &&
                   k.op != "lm_inputs" && k.op != "image_sequence") {
            continue;
        }
        bool ok = true;
        for (const auto & f : k.in) ok = ok && env.load(f.second, in[f.first]);
        ok = ok && env.load(k.out.count("y") ? k.out.at("y") : k.out.at("logits"), want);
        CHECK(ok);
        if (!ok) continue;
        ran++;

        if (stage) {
            const npy_array & x = in.at("x");
            const size_t n = x.shape[0], cin = x.count() / n, cout = want.count() / n;
            gbuf bx = put(x.as<float>(), n, cin), by = put(nullptr, n, cout);
            stage(bx, by, (uint32_t) n);
            const std::vector<float> got = get(by, n * cout);
            df = check(k.op, k.name, n, got, want, tol);
            size_t same = 0, tried = 0;
            for (size_t r : { (size_t) 0, n / 2, n - 1 }) {
                if (first_row_only && r > 0) break;
                gbuf b1 = put(x.as<float>() + r * cin, 1, cin);
                stage(b1, by, 1);
                same += memcmp(get(by, cout).data(), &got[r * cout], cout * 4) == 0;
                tried++;
                gpu_free(g, b1);
            }
            printf("  step %zu/%zu", same, tried);
            // on Metal and in CUDA's fma.cuh a matrix product follows one rule: the same bits
            if (k.op == "linear" || k.op == "lm_head") printf("  bits %016llx", (unsigned long long) fnv1a(got.data(), got.size() * 4));
            CHECK_EQ(same, tried);
            if (k.op == "lm_head") {
                npy_array am;
                CHECK(env.load(k.out.at("argmax"), am));
                size_t hit = 0;
                for (size_t r = 0; r < n; r++) hit += (int32_t) argmax(&got[r * cout], cout) == ints(am)[r];
                printf("  argmax %zu/%zu", hit, n);
                CHECK_EQ(hit, n);
            }
            gpu_free(g, bx);
            gpu_free(g, by);
        } else if (k.op == "rope") {
            const npy_array & x = in.at("x");
            const size_t n = x.shape[0];
            CHECK(k.par.at("pos0") == "0" && k.par.at("heads") == "10" && k.par.at("head_dim") == "128");
            gbuf bx = put(x.as<float>(), n, c);
            dec_rope(d, bx, (uint32_t) n);
            df = check(k.op, k.name, n, get(bx, n * c), want, tol);
            gpu_free(g, bx);
        } else if (k.op == "lm_attn_core") {
            const size_t n = want.shape[0];
            gbuf bq = put(in.at("q").as<float>(), n, c), bk = put(in.at("k").as<float>(), n, c), bv = put(in.at("v").as<float>(), n, c), by = put(nullptr, n, c);
            dec_attn_core(d, bq, bk, bv, by, (uint32_t) n, (uint32_t) n);
            df = check(k.op, k.name, n, get(by, n * c), want, tol);
            for (gbuf b : { bq, bk, bv, by }) gpu_free(g, b);
        } else if (k.op == "moe_router") {
            const npy_array & x = in.at("x");
            npy_array want_ids, want_w, gap;
            CHECK(env.load(k.out.at("top_ids"), want_ids) && env.load(k.out.at("top_w"), want_w) && env.load(k.out.at("gap"), gap));
            const size_t n = x.shape[0], n_expert = want.shape[1], n_used = want_ids.shape[1];
            gbuf bx = put(x.as<float>(), n, c), bl = gpu_alloc(g, n * n_expert * 4), bi = gpu_alloc(g, n * n_used * 4), bw = gpu_alloc(g, n * n_used * 4);
            dec_router(d, il, bx, bl, bi, bw, (uint32_t) n);
            df = check(k.op, k.name, n, get(bl, n * n_expert), want, tol);
            std::vector<int32_t> ids(n * n_used);
            gpu_read(g, bi, ids.data(), ids.size() * 4);
            const std::vector<float> w = get(bw, n * n_used);
            const op_diff dw = op_compare(w.data(), want_w.as<float>(), w.size());
            int diff = 0;
            float diff_gap = 0;
            for (size_t i = 0; i < ids.size(); i++) {
                if (ids[i] == want_ids.as<int32_t>()[i]) continue;
                diff++;
                diff_gap = std::max(diff_gap, gap.as<float>()[i / n_used]);
            }
            printf("  weights rel %.2e  top-%zu ids differ %d of %zu", dw.rel, n_used, diff, ids.size());
            if (diff) printf(" (largest 6th-7th gap among them %.1e)", diff_gap);
            CHECK(dw.rel <= tol);
            CHECK_EQ(diff, 0);
            routing_diff += diff;
            for (gbuf b : { bx, bl, bi, bw }) gpu_free(g, b);
        } else if (k.op == "moe_routed") {
            const npy_array & x = in.at("x");
            const size_t n = x.shape[0], picks = in.at("top_ids").count();
            gbuf bx = put(x.as<float>(), n, c), bi = gpu_alloc(g, picks * 4), bw = gpu_alloc(g, picks * 4), by = put(nullptr, n, c);
            gpu_write(g, bi, in.at("top_ids").data.data(), picks * 4);
            gpu_write(g, bw, in.at("top_w").data.data(), picks * 4);
            dec_routed(d, il, bx, bi, bw, by, (uint32_t) n);
            df = check(k.op, k.name, n, get(by, n * c), want, tol);
            for (gbuf b : { bx, bi, bw, by }) gpu_free(g, b);
        } else {
            // the gather: every case as a plan over its own rows
            prompt_plan plan;
            const npy_array & rows = k.op == "lm_inputs" ? in.at("image") : k.op == "image_sequence" ? in.at("x") : want;
            const size_t n_rows = rows.shape[0];
            if (k.op == "image_sequence") {
                const int side = std::stoi(k.par.at("grid"));
                for (int y = 0; y < side; y++) {
                    for (int x = 0; x < side; x++) plan.slots.push_back({ SLOT_GLOBAL, y * side + x });
                    plan.slots.push_back({ SLOT_NEWLINE, 0 });
                }
                plan.slots.push_back({ SLOT_SEPARATOR, 0 });
            } else {
                const std::vector<int32_t> ids = ints(in.at("ids")), mask = k.op == "lm_inputs" ? ints(in.at("image_mask")) : std::vector<int32_t>(ids.size(), 0);
                int32_t at = 0;
                for (size_t i = 0; i < ids.size(); i++) plan.slots.push_back(mask[i] ? prompt_slot{ SLOT_GLOBAL, at++ } : prompt_slot{ SLOT_TOKEN, ids[i] });
            }
            const size_t n = plan.slots.size();
            gbuf bg = put(rows.as<float>(), n_rows, c), by = put(nullptr, n, c);
            dec_embed(d, plan, bg, {}, by);
            const std::vector<float> got = get(by, n * c);
            df = check(k.op, k.name, n, got, want, 0);
            const bool same = want.count() == got.size() && memcmp(got.data(), want.data.data(), got.size() * 4) == 0;
            printf("  %s", same ? "bit-identical" : "DIFFERENT BITS");
            CHECK(same);
            gpu_free(g, bg);
            gpu_free(g, by);
        }
        printf("\n");
        worst = std::max(worst, df.rel);
    }
    CHECK(ran >= 42);
    printf("worst relative L2 %.2e over %d cases; top-6 selections that differ from the reference: %d\n", worst, ran, routing_diff);

    // ---- the reference run
    const std::string run = test_arg(argc, argv, 2) + "/v1-test1-view/";
    npy_array a_ids, a_mask, a_gen, a_proj, a_inputs, a_logits, a_norm, a_in0;
    CHECK(npy_load(run + "prompt_token_ids.npy", a_ids) && npy_load(run + "images_seq_mask.npy", a_mask) && npy_load(run + "generated_token_ids.npy", a_gen) &&
          npy_load(run + "proj_out.npy", a_proj) && npy_load(run + "lm_inputs_embeds.npy", a_inputs) && npy_load(run + "logits_teacher_forced.npy", a_logits) &&
          npy_load(run + "lm_norm_out.npy", a_norm) && env.load("lm_l0_in.npy", a_in0));
    if (test_failures) return test_result("gpu_dec");
    const std::vector<int32_t> prompt = ints(a_ids), mask = ints(a_mask), gen = ints(a_gen);
    const size_t n_prompt = prompt.size(), n_gen = gen.size(), n_all = n_prompt + n_gen - 1;
    const size_t text_at = std::find(mask.rbegin(), mask.rend(), 1).base() - mask.begin();
    const std::vector<int32_t> text(prompt.begin() + text_at, prompt.end());
    std::vector<int32_t> forced = text;
    forced.insert(forced.end(), gen.begin(), gen.end() - 1);
    view_layout view;
    view.base_size = 1024; view.image_size = 640; view.crop = true;
    prompt_plan plan, plan_forced;
    CHECK(build_prompt(prompt[0], 128815, {}, text, &view, plan, err) && build_prompt(prompt[0], 128815, {}, forced, &view, plan_forced, err));
    CHECK(plan.ids == prompt);
    CHECK_EQ(plan_forced.ids.size(), n_all);
    gbuf bproj = put(a_proj.as<float>(), a_proj.count() / c, c);

    // ---- 2. embedding assembly
    {
        gbuf by = put(nullptr, n_prompt, c);
        dec_embed(d, plan, bproj, {}, by);
        const std::vector<float> got = get(by, n_prompt * c);
        const bool same = a_inputs.count() == got.size() && memcmp(got.data(), a_inputs.data.data(), got.size() * 4) == 0;
        printf("prompt embeddings from the plan and the HF image features, %zu positions: %s\n", n_prompt, same ? "bit-identical to the HF input" : "DIFFERENT");
        CHECK(same);
        gpu_free(g, by);
    }

    // ---- 3. teacher-forced pass
    std::vector<float> forced_logits;
    {
        printf("teacher-forced pass over %zu positions, relative L2 to the HF dumps\n  layer   from the HF input   chained\n", n_all);
        std::vector<npy_array> hf(n_layer);
        for (size_t il = 0; il < n_layer; il++) {
            char name[64];
            snprintf(name, sizeof name, "lm_layer_%02zu_out.npy", il);
            CHECK(npy_load(run + name, hf[il]));
        }
        std::vector<double> alone(n_layer);
        gbuf by = put(nullptr, n_all, c);
        for (size_t il = 0; il < n_layer; il++) {
            gbuf bx = put(il ? hf[il - 1].as<float>() : a_in0.as<float>(), n_all, c);
            dec_layer(d, (uint32_t) il, bx, by, (uint32_t) n_all, (uint32_t) n_all);
            alone[il] = op_compare(get(by, n_all * c).data(), hf[il].as<float>(), n_all * c).rel;
            CHECK(alone[il] <= tol);
            gpu_free(g, bx);
        }
        CHECK(dec_prefill(d, plan_forced, bproj, {}, err));
        for (size_t il = 0; il < n_layer; il++) {
            const double rel = op_compare(get(dec_hidden(d, (uint32_t) il), n_all * c).data(), hf[il].as<float>(), n_all * c).rel;
            printf("  %5zu   %.2e            %.2e%s\n", il, alone[il], rel, alone[il] <= tol ? "" : "  FAIL");
        }
        dec_final_norm(d, dec_hidden(d, (uint32_t) n_layer - 1), by, (uint32_t) n_all);
        const double rel_norm = op_compare(get(by, n_all * c).data(), a_norm.as<float>(), n_all * c).rel;
        gbuf bl = gpu_alloc(g, dec_rows(n_gen) * n_vocab * 4);
        dec_head(d, { by.id, by.offset + (n_prompt - 1) * c * 4 }, bl, (uint32_t) n_gen);
        forced_logits = get(bl, n_gen * n_vocab);
        const op_diff dl = op_compare(forced_logits.data(), a_logits.as<float>(), forced_logits.size());
        size_t hit = 0;
        for (size_t i = 0; i < n_gen; i++) hit += (int32_t) argmax(&forced_logits[i * n_vocab], n_vocab) == gen[i];
        printf("  final norm                     %.2e\n  logits of positions %zu..%zu     %.2e (gate %.0e), max abs %.2e; argmax = generated id on %zu of %zu rows\n",
               rel_norm, n_prompt - 1, n_all - 1, dl.rel, tol_logits, dl.max_abs, hit, n_gen);
        CHECK(rel_norm <= tol_logits && dl.rel <= tol_logits);
        CHECK_EQ(hit, n_gen);

        CHECK(dec_prefill(d, plan_forced, bproj, {}, err));
        dec_final_norm(d, dec_hidden(d, (uint32_t) n_layer - 1), by, (uint32_t) n_all);
        dec_head(d, { by.id, by.offset + (n_prompt - 1) * c * 4 }, bl, (uint32_t) n_gen);
        const bool same = memcmp(get(bl, n_gen * n_vocab).data(), forced_logits.data(), forced_logits.size() * 4) == 0;
        uint64_t hash = 1469598103934665603ull;   // FNV-1a, to compare separate runs
        for (size_t i = 0; i < forced_logits.size() * 4; i++) hash = (hash ^ ((const uint8_t *) forced_logits.data())[i]) * 1099511628211ull;
        printf("  the pass again: logits %s (hash %016llx)\n", same ? "bit-identical" : "DIFFERENT", (unsigned long long) hash);
        CHECK(same);
        check_fingerprint("  teacher-forced logits", hash, gpu_arch(g),
                          { { "metal Apple M3 Max", 0x8ec8e55cc74a2eaeull }, { "cuda sm_89", 0xad7b903ba405de42ull }, { "cuda sm_121", 0xbecb84a227bf2f02ull }, { "cuda sm_61", 0xc97e0aed19aa567dull } });
        gpu_free(g, by);
        gpu_free(g, bl);
    }

    // ---- 4. and 5. decoding with the cache, twice: free, and under the release's repetition guard
    const int32_t eos = gen.back();
    for (int pass = 0; pass < 2; pass++) {
        ngram_guard guard;
        guard.n = pass ? 35 : 0;
        std::vector<int32_t> hist = prompt, out, banned;
        size_t same_bits = 0, banned_total = 0;
        double max_abs = 0;
        std::vector<float> logits(n_vocab);
        CHECK(dec_prefill(d, plan, bproj, {}, err));
        while (out.size() < n_gen + 16) {
            ngram_banned(guard, hist.data(), hist.size(), banned);
            banned_total += banned.size();
            const int32_t id = dec_next(d, banned.data(), banned.size());
            if (out.size() < n_gen) {
                gpu_read(g, dec_logits(d), logits.data(), n_vocab * 4);
                const float * want = &forced_logits[out.size() * n_vocab];
                same_bits += memcmp(logits.data(), want, n_vocab * 4) == 0;
                for (size_t i = 0; i < n_vocab; i++) max_abs = std::max(max_abs, (double) std::fabs(logits[i] - want[i]));
            }
            out.push_back(id);
            hist.push_back(id);
            if (id == eos || id < 0) break;
        }
        printf("decoding %s: %zu tokens, %s the generated ids; step logits bit-identical to the teacher-forced prefill on %zu of %zu positions (max abs diff %.1e); tokens banned %zu\n",
               pass ? "with the n-gram guard (n = 35)" : "without a guard", out.size(), out == gen ? "equal to" : "DIFFERENT FROM", same_bits, n_gen, max_abs, banned_total);
        CHECK(out == gen);
        CHECK_EQ(same_bits, n_gen);
    }

    // ---- 6. speed
    {
        const int reps = 10;
        std::vector<double> wall, gpu_ms;
        for (int r = 0; r < reps; r++) {
            const double t0 = now_ms();
            CHECK(dec_prefill(d, plan, bproj, {}, err));
            gpu_sync(g);
            wall.push_back(now_ms() - t0);
            gpu_ms.push_back(gpu_last_ms(g));
        }
        printf("speed\n  prefill of %zu positions, %d runs: GPU median %.2f ms (min %.2f, max %.2f), wall median %.2f ms = %.0f positions/s\n", n_prompt, reps,
               median(gpu_ms), *std::min_element(gpu_ms.begin(), gpu_ms.end()), *std::max_element(gpu_ms.begin(), gpu_ms.end()), median(wall), n_prompt * 1e3 / median(wall));
        for (int r = 0; r < 3; r++) {
            CHECK(dec_prefill(d, plan, bproj, {}, err));
            dec_next(d, nullptr, 0);
            std::vector<double> step_wall, step_gpu;
            for (size_t i = 1; i < n_gen; i++) {
                const double t0 = now_ms();
                dec_next(d, nullptr, 0);
                step_wall.push_back(now_ms() - t0);
                step_gpu.push_back(gpu_last_ms(g));
            }
            std::vector<double> s = step_wall;
            std::sort(s.begin(), s.end());
            printf("  decode run %d, %zu steps: wall median %.3f ms = %.0f tokens/s (10%% %.3f, 90%% %.3f), GPU median %.3f ms\n", r + 1, s.size(), median(s),
                   1e3 / median(s), s[s.size() / 10], s[s.size() * 9 / 10], median(step_gpu));
        }
        for (int steps = 0; steps < 2; steps++) {
            if (!steps) dec_profile(d, true);
            CHECK(dec_prefill(d, plan, bproj, {}, err));
            if (steps) {
                dec_next(d, nullptr, 0);
                dec_profile(d, true);
                for (size_t i = 1; i < n_gen; i++) dec_next(d, nullptr, 0);
            }
            const double div = steps ? n_gen - 1 : 1;
            double sum = 0;
            for (int s = 0; s < DEC_T_COUNT; s++) sum += dec_profile_ms(d, (dec_stage) s);
            printf("  %s by stage, each its own command buffer (GPU ms, sum %.3f)\n", steps ? "one decode step" : "the prefill", sum / div);
            for (int s = 0; s < DEC_T_COUNT; s++) printf("    %-28s %7.3f  %4.1f%%\n", dec_stage_name((dec_stage) s), dec_profile_ms(d, (dec_stage) s) / div, 100 * dec_profile_ms(d, (dec_stage) s) / sum);
        }
        dec_profile(d, false);
    }

    gpu_free(g, bproj);
    dec_close(d);
    return test_result("gpu_dec");
}
