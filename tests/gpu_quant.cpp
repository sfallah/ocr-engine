// Block-quantized language models. The reference of every golden here is the official code in fp32 with the dequantized
// weights of the same file (tools/dump_quant_op_goldens.py and the dump tools' --lm-gguf).
#include "dec.h"
#include "engine.h"
#include "op_cases.h"
#include "ops_dec.h"
#include "quant.h"
#include "test.h"

#include <algorithm>
#include <cstring>
#include <memory>

using namespace eng;

namespace {

const double tol = 1e-5, tol_logits = 3e-4;
const float  near_tie = 0.01f;   // HF's margin under which another fp32 implementation may choose the other token

std::vector<int32_t> ints(const npy_array & a) {
    std::vector<int32_t> v(a.count());
    const size_t item = a.count() ? a.data.size() / a.count() : 0;
    for (size_t i = 0; i < v.size(); i++) v[i] = item == 8 ? (int32_t) a.as<int64_t>()[i] : item == 4 ? a.as<int32_t>()[i] : a.as<uint8_t>()[i];
    return v;
}

size_t argmax(const float * v, size_t n) { return std::max_element(v, v + n) - v; }

// dec_rows(n) rows, NaN in the padding
gbuf put(gpu * g, const float * x, size_t n, size_t cols) {
    std::vector<float> v(dec_rows(n) * cols, NAN);
    if (x) memcpy(v.data(), x, n * cols * 4);
    const gbuf b = gpu_alloc(g, v.size() * 4);
    gpu_write(g, b, v.data(), v.size() * 4);
    return b;
}

std::vector<float> get(gpu * g, gbuf b, size_t count) {
    std::vector<float> v(count);
    gpu_read(g, b, v.data(), count * 4);
    return v;
}

// ---- 1. one matrix at a time, every type and row width
void op_cases(const std::string & models, const std::string & goldens) {
    std::string err, open;
    gpu * g = gpu_open(err);
    std::unique_ptr<gguf_file> f;
    gbuf file;
    dec_ops * o = dec_ops_open(g, { 1280, 10, 64, 6, 896, 1e-6f, false });
    int ran = 0;
    for (const op_case & k : op_cases_load(goldens + "/ops-quant")) {
        const std::string path = models + "/" + k.par.at("file");
        if (path != open) {
            gpu_free(g, file);
            f.reset(new gguf_file);
            CHECK(f->open(path, err));
            file = gpu_map(g, *f, err);
            open = path;
        }
        npy_array x, want;
        CHECK(npy_load(goldens + "/ops-quant/" + k.in.at("x"), x) && npy_load(goldens + "/ops-quant/" + k.out.at("y"), want));
        const gguf_tensor * t = f->tensor(k.w[0].substr(3));
        CHECK(t != nullptr && file.id);
        if (test_failures) return;
        const size_t n = x.shape[0], n_in = x.count() / n, n_out = want.count() / n;
        gweight w = gpu_tensor(g, file, *t);
        if (k.par.count("expert")) w.b.offset += std::stoul(k.par.at("expert")) * n_out * dec_row_bytes(w.type, (uint32_t) n_in);
        const gbuf bx = put(g, x.as<float>(), n, n_in), by = put(g, nullptr, n, n_out);
        op_dec_linear(o, bx, w, by, {}, (uint32_t) n, (uint32_t) n_in, (uint32_t) n_out);
        const std::vector<float> got = get(g, by, n * n_out);
        const op_diff df = op_compare(got.data(), want.as<float>(), got.size());
        size_t same = 0;
        for (size_t r = 0; r < n; r++) {
            op_dec_linear(o, { bx.id, r * n_in * 4 }, w, by, {}, 1, (uint32_t) n_in, (uint32_t) n_out);
            same += memcmp(get(g, by, n_out).data(), &got[r * n_out], n_out * 4) == 0;
        }
        printf("  %-20s %-5s %4zu -> %-6zu n=%-3zu rel %.2e  step %zu/%zu  bits %016llx\n", k.name.c_str(), tensor_type_name(w.type), n_in, n_out, n, df.rel, same, n,
               (unsigned long long) fnv1a(got.data(), got.size() * 4));
        CHECK(df.rel <= tol);
        CHECK_EQ(same, n);
        gpu_free(g, bx);
        gpu_free(g, by);
        ran++;
    }
    CHECK_EQ(ran, 22);
    dec_ops_close(o);
    gpu_close(g);
}

struct page_set {
    const char * name, * lm, * mmproj, * mode;
    std::vector<const char *> files;
};

// ---- 2. the decoder on HF's image features: the forced pass against the dumps, then the steps against the forced pass
void decoder_pass(const page_set & s, const std::string & models, const std::string & goldens) {
    const std::string dir = goldens + "/" + s.name + "/";
    std::string err;
    npy_array a_prompt, a_gen, a_mask, a_in, a_logits, a_argmax, a_margin, a_out;
    CHECK(npy_load(dir + "prompt_token_ids.npy", a_prompt) && npy_load(dir + "generated_token_ids.npy", a_gen) && npy_load(dir + "images_seq_mask.npy", a_mask) &&
          npy_load(dir + "lm_inputs_embeds.npy", a_in) && npy_load(dir + "logits_teacher_forced.npy", a_logits) && npy_load(dir + "lm_layer_00_out.npy", a_out));
    const std::vector<int32_t> prompt = ints(a_prompt), gen = ints(a_gen), mask = ints(a_mask);
    gpu * g = gpu_open(err);
    gguf_file lm, mm;
    CHECK(lm.open(models + "/" + s.lm, err) && mm.open(models + "/" + s.mmproj, err));
    const gbuf lm_buf = gpu_map(g, lm, err), mm_buf = gpu_map(g, mm, err);
    const size_t n_prompt = prompt.size(), c = 1280, n_all = a_out.count() / c, n_rows = n_all - n_prompt + 1;
    decoder * d = dec_open(g, lm, lm_buf, mm, mm_buf, (uint32_t) dec_rows(n_all + 1), true, err);
    if (!d) { fprintf(stderr, "%s: %s\n", s.name, err.c_str()); CHECK(d != nullptr); gpu_close(g); return; }
    const size_t n_layer = dec_n_layer(d), n_vocab = dec_n_vocab(d);

    prompt_plan plan;   // an image position takes its row of HF's embeddings
    plan.n_global = 64;
    for (size_t i = 0; i < n_prompt; i++) {
        plan.ids.push_back(prompt[i]);
        plan.slots.push_back(mask[i] ? prompt_slot{ SLOT_GLOBAL, (int32_t) i } : prompt_slot{ SLOT_TOKEN, prompt[i] });
    }
    prompt_plan forced = plan;
    for (size_t i = 0; i < n_all - n_prompt; i++) {
        forced.ids.push_back(gen[i]);
        forced.slots.push_back({ SLOT_TOKEN, gen[i] });
    }
    const gbuf feats = put(g, a_in.as<float>(), n_prompt, c), by = put(g, nullptr, n_all, c);
    dec_embed(d, plan, feats, {}, by);
    CHECK(memcmp(get(g, by, n_prompt * c).data(), a_in.data.data(), n_prompt * c * 4) == 0);

    // each layer from HF's input of it, then chained. A position that picks another expert than HF, at a near tie of the
    // router, is left out of the first and counted.
    double alone = 0, chained = 0;
    size_t n_other = 0;
    std::vector<char> moved(n_all, 0);
    std::vector<npy_array> out(n_layer), top(n_layer);
    for (size_t il = 0; il < n_layer; il++) {
        char name[40];
        snprintf(name, sizeof name, "lm_layer_%02zu_out.npy", il);
        CHECK(npy_load(dir + name, out[il]));
        snprintf(name, sizeof name, "lm_layer_%02zu_gate_topk.npy", il);
        npy_load(dir + name, top[il]);   // not for a dense layer, and v1-small-grid-q4 has none
    }
    const auto other_experts = [&](size_t il) {
        std::vector<char> other(n_all, 0);
        if (top[il].data.empty()) return other;
        const std::vector<int32_t> hf = ints(top[il]);
        const size_t k = hf.size() / n_all;
        std::vector<uint32_t> sel(hf.size());
        gpu_read(g, dec_picks(d), sel.data(), sel.size() * 4);
        for (size_t t = 0; t < n_all; t++) {
            uint64_t a = 0, b = 0;
            for (size_t i = 0; i < k; i++) { a |= 1ull << sel[t * k + i]; b |= 1ull << hf[t * k + i]; }
            other[t] = a != b;
        }
        return other;
    };
    const gbuf bx = put(g, nullptr, n_all, c), bz = put(g, nullptr, n_all, c);
    CHECK(dec_dash_coords(d, forced.ids, (uint32_t) n_prompt, err) || err == "the decoder has no routed attention");
    err.clear();
    for (size_t il = 1; il < n_layer; il++) {
        gpu_write(g, bx, out[il - 1].data.data(), n_all * c * 4);
        dec_layer(d, (uint32_t) il, bx, by, (uint32_t) n_all, (uint32_t) n_prompt);
        std::vector<float> got = get(g, by, n_all * c);
        const std::vector<char> other = other_experts(il);
        for (size_t t = 0; t < n_all; t++)
            if (other[t]) { n_other++; memcpy(&got[t * c], out[il].as<float>() + t * c, c * 4); }
        alone = std::max(alone, op_compare(got.data(), out[il].as<float>(), got.size()).rel);
    }
    CHECK(alone <= tol);
    dec_embed(d, forced, feats, {}, bx);
    for (size_t il = 0; il < n_layer; il++) {
        dec_layer(d, (uint32_t) il, il & 1 ? bz : bx, il & 1 ? bx : bz, (uint32_t) n_all, (uint32_t) n_prompt);
        const std::vector<char> other = other_experts(il);
        for (size_t t = 0; t < n_all; t++) moved[t] |= other[t];
        chained = std::max(chained, op_compare(get(g, il & 1 ? bx : bz, n_all * c).data(), out[il].as<float>(), n_all * c).rel);
    }
    const size_t n_moved = std::count(moved.begin(), moved.end(), 1);
    CHECK(chained <= (n_moved ? 1e-2 : 1e-4));
    gpu_free(g, bx);
    gpu_free(g, bz);
    CHECK(dec_prefill_forced(d, forced, feats, {}, (uint32_t) n_prompt, err));
    const bool has_argmax = npy_load(dir + "teacher_forced_argmax.npy", a_argmax) && npy_load(dir + "teacher_forced_margin.npy", a_margin);
    dec_final_norm(d, dec_hidden(d, (uint32_t) n_layer - 1), by, (uint32_t) n_all);
    const size_t chunk = 256, n_ref = a_logits.count() / n_vocab;
    const gbuf bl = gpu_alloc(g, chunk * n_vocab * 4);
    std::vector<uint64_t> hash;
    double num = 0, den = 0;
    size_t hit = 0, ties = 0;
    for (size_t r0 = 0; r0 < n_rows; r0 += chunk) {
        const size_t nr = std::min(chunk, n_rows - r0);
        const gbuf row0 = { by.id, (n_prompt - 1 + r0) * c * 4 };
        dec_head(d, row0, bl, (uint32_t) nr);
        const std::vector<float> got = get(g, bl, nr * n_vocab);
        for (size_t i = 0; i < nr; i++) {
            const float * v = &got[i * n_vocab], * w = r0 + i < n_ref ? a_logits.as<float>() + (r0 + i) * n_vocab : nullptr;
            hash.push_back(fnv1a(v, n_vocab * 4));
            if (w) for (size_t j = 0; j < n_vocab; j++) { num += std::pow((double) v[j] - w[j], 2); den += (double) w[j] * w[j]; }
            const size_t want = has_argmax ? (size_t) a_argmax.as<int64_t>()[r0 + i] : argmax(w, n_vocab);
            const bool same = argmax(v, n_vocab) == want;
            hit += same;
            if (!same) {
                const float m = has_argmax ? a_margin.as<float>()[r0 + i] : INFINITY;
                printf("  %s: another token than HF at row %zu, HF's margin %.5f\n", s.name, r0 + i, m);
                CHECK(m < near_tie);
                ties++;
            }
        }
    }
    const double rel = std::sqrt(num / den);
    CHECK(rel <= tol_logits);

    size_t same = 0;
    CHECK(dec_prefill(d, plan, feats, {}, err));
    for (size_t i = 0; i < n_rows; i++) {
        dec_next(d, nullptr, 0);   // computes the position of the token before
        same += fnv1a(get(g, dec_logits(d), n_vocab).data(), n_vocab * 4) == hash[i];
        if (i < gen.size()) dec_replace(d, gen[i]);
    }
    CHECK_EQ(same, n_rows);
    printf("%-20s %4zu positions: a layer alone rel %.1e (other experts %zu), chained %.1e (%zu), logits rel %.1e, argmax = HF's on %zu of %zu%s; steps with the bits of the forced pass %zu of %zu\n",
           s.name, n_all, alone, n_other, chained, n_moved, rel, hit, n_rows, ties ? " (near ties)" : "", same, n_rows);
    dec_close(d);
    gpu_close(g);
}

// ---- 3. image files to token ids, with the f32 cache
void whole_page(engine * e, const page_set & s, const std::string & goldens) {
    const std::string dir = goldens + "/" + s.name + "/";
    std::string err;
    npy_array want, margin;
    CHECK(npy_load(dir + "generated_token_ids.npy", want));
    std::vector<image_u8> pages(s.files.size());
    for (size_t i = 0; i < pages.size(); i++) CHECK(image_load(goldens + "/image/eval/" + s.files[i], pages[i], err, engine_orient(e)));
    ocr_params p = engine_defaults(e);
    const bool dsocr = strncmp(s.name, "v", 1) == 0;
    if (dsocr) { p.prompt = "<image>\nFree OCR. "; p.guard.n = 0; p.max_new_tokens = 2048; }
    if (s.mode[0]) CHECK(engine_mode(e, s.mode, p, err));
    ocr_result a;
    const bool ran = engine_ocr_pages(e, pages, p, a, err);
    CHECK(ran);
    if (!ran) { fprintf(stderr, "%s: %s\n", s.name, err.c_str()); return; }
    const std::vector<int32_t> ids = ints(want);
    if (a.ids.size() == ids.size() + 1 && !a.hit_limit) a.ids.pop_back();   // Unlimited-OCR-2's HF run leaves the end token out
    size_t first = 0;
    while (first < a.ids.size() && first < ids.size() && a.ids[first] == ids[first]) first++;
    const bool same = first == ids.size() && a.ids.size() == ids.size();
    const bool has = npy_load(dir + "teacher_forced_margin.npy", margin) && first < margin.count();
    CHECK(same || (has && margin.as<float>()[first] < near_tie));
    printf("%-20s %zu tokens (HF %zu), %s\n", s.name, a.ids.size(), ids.size(),
           same ? "ids equal to HF" : ("first difference at " + std::to_string(first) + ", HF margin " + (has ? std::to_string(margin.as<float>()[first]) : "-")).c_str());
}

} // namespace

int main(int argc, char ** argv) {
    const std::string models = test_arg(argc, argv, 1), goldens = test_arg(argc, argv, 2), only = argc > 3 ? argv[3] : "";
    const char * u = "baidu/mmproj-unlimited-ocr-bf16.gguf", * u2 = "baidu/mmproj-unlimited-ocr-2-bf16.gguf";
    const char * v1 = "deepseek-ai/mmproj-deepseek-ocr-bf16.gguf", * v2 = "deepseek-ai/mmproj-deepseek-ocr-2-bf16.gguf";
    const char * grid = "test-multi-grid.jpg", * p1 = "uocr2-paper-p1.png", * p2 = "uocr2-paper-p2.png", * p3 = "uocr2-paper-p3.png";
    const page_set sets[] = {
        { "unl-base-grid-q8", "baidu/unlimited-ocr-q8.gguf", u, "base", { grid } },
        { "unl-base-grid-q6", "baidu/unlimited-ocr-q6.gguf", u, "base", { grid } },
        { "unl-base-grid-q5", "baidu/unlimited-ocr-q5.gguf", u, "base", { grid } },
        { "unl-base-grid-Q4_K_M", "baidu/unlimited-ocr-Q4_K_M.gguf", u, "base", { grid } },
        { "unl-base-grid-Q5_K_M", "baidu/unlimited-ocr-Q5_K_M.gguf", u, "base", { grid } },
        { "unl-base-grid-q4m", "baidu/unlimited-ocr-q4m.gguf", u, "base", { grid } },
        { "unl-base-grid-q4", "baidu/unlimited-ocr-q4.gguf", u, "base", { grid } },
        { "unl-tables-q4", "baidu/unlimited-ocr-q4.gguf", u, "", { "paper-tables.png" } },
        { "unl-doc2-q4", "baidu/unlimited-ocr-q4.gguf", u, "", { p1, p2 } },
        { "unl-doc3-q4", "baidu/unlimited-ocr-q4.gguf", u, "", { p1, p2, p3 } },
        { "unl-rep2-q4", "baidu/unlimited-ocr-q4.gguf", u, "", { p1, p1 } },
        { "unl-far3-q4", "baidu/unlimited-ocr-q4.gguf", u, "", { p1, p2, p1 } },
        { "uocr2-test1-q4", "baidu/unlimited-ocr-2-q4.gguf", u2, "", { "test-1.jpeg" } },
        { "uocr2-doc3-q4", "baidu/unlimited-ocr-2-q4.gguf", u2, "", { p1, p2, p3 } },
        { "uocr2-doc3-q4m", "baidu/unlimited-ocr-2-q4m.gguf", u2, "", { p1, p2, p3 } },
        { "v1-grid-q4m", "deepseek-ai/deepseek-ocr-q4m.gguf", v1, "", { grid } },
        { "v1-grid-q4", "deepseek-ai/deepseek-ocr-q4.gguf", v1, "", { grid } },
        { "v1-small-grid-q4", "deepseek-ai/deepseek-ocr-q4.gguf", v1, "small", { grid } },
        { "v2-grid-q4", "deepseek-ai/deepseek-ocr-2-q4.gguf", v2, "", { grid } },
        { "v2-grid-q4m", "deepseek-ai/deepseek-ocr-2-q4m.gguf", v2, "", { grid } },
    };
    if (only.empty() || only == "ops") op_cases(models, goldens);
    for (const page_set & s : sets) if (only.empty() || only == s.name) decoder_pass(s, models, goldens);
    engine * e = nullptr;
    std::string open;
    for (const page_set & s : sets) {
        if (!only.empty() && only != s.name) continue;
        if (open != s.lm) {
            std::string err;
            if (e) engine_close(e);
            e = engine_open(models + "/" + s.lm, models + "/" + s.mmproj, 0, err, 0);
            CHECK(e != nullptr);
            if (!e) { fprintf(stderr, "%s: %s\n", s.lm, err.c_str()); return test_result("gpu_quant"); }
            open = s.lm;
        }
        whole_page(e, s, goldens);
    }
    if (e) engine_close(e);
    return test_result("gpu_quant");
}
