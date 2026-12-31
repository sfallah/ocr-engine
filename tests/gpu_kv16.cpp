// The decoder with an f16 cache (dec_open kv_f16): a decode step still gives a position the bits of the prefill,
// the reference pages still give the ids of the HF fp32 run, and the f32 keys and values leave f16 its headroom.
#include "dec.h"
#include "engine.h"
#include "op_cases.h"
#include "test.h"

#include <algorithm>
#include <cstring>

using namespace eng;

static std::vector<int32_t> ints(const npy_array & a) {
    std::vector<int32_t> v(a.count());
    const size_t item = a.count() ? a.data.size() / a.count() : 0;
    for (size_t i = 0; i < v.size(); i++) v[i] = item == 8 ? (int32_t) a.as<int64_t>()[i] : item == 4 ? a.as<int32_t>()[i] : a.as<uint8_t>()[i];
    return v;
}

int main(int argc, char ** argv) {
    const std::string models = test_arg(argc, argv, 1), goldens = test_arg(argc, argv, 2);
    std::string err;
    {
        op_env env;
        if (!env.open(models, goldens, err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
        gpu * g = env.g;
        const std::string run = goldens + "/v1-test1-view/";
        npy_array a_ids, a_mask, a_gen, a_proj;
        CHECK(npy_load(run + "prompt_token_ids.npy", a_ids) && npy_load(run + "images_seq_mask.npy", a_mask) && npy_load(run + "generated_token_ids.npy", a_gen) &&
              npy_load(run + "proj_out.npy", a_proj));
        if (test_failures) return test_result("gpu_kv16");
        const std::vector<int32_t> prompt = ints(a_ids), mask = ints(a_mask), gen = ints(a_gen);
        const size_t n_prompt = prompt.size(), n_gen = gen.size(), n_all = n_prompt + n_gen - 1;
        const size_t text_at = std::find(mask.rbegin(), mask.rend(), 1).base() - mask.begin();
        std::vector<int32_t> forced(prompt.begin() + text_at, prompt.end());
        const std::vector<int32_t> text = forced;
        forced.insert(forced.end(), gen.begin(), gen.end() - 1);
        view_layout view;
        view.base_size = 1024; view.image_size = 640; view.crop = true;
        prompt_plan plan, plan_forced;
        CHECK(build_prompt(prompt[0], 128815, {}, text, &view, plan, err) && build_prompt(prompt[0], 128815, {}, forced, &view, plan_forced, err));

        for (int f16 = 0; f16 < 2; f16++) {
            decoder * d = dec_open(g, env.lm, env.lm_buf, env.mm, env.mm_buf, 1024, true, err, f16);
            if (!d) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
            const size_t c = dec_n_embd(d), n_vocab = dec_n_vocab(d), n_layer = dec_n_layer(d);
            gbuf bproj = gpu_alloc(g, a_proj.count() * 4);
            gpu_write(g, bproj, a_proj.as<float>(), a_proj.count() * 4);
            gbuf by = gpu_alloc(g, dec_rows(n_all) * c * 4), bl = gpu_alloc(g, dec_rows(n_gen) * n_vocab * 4);
            CHECK(dec_prefill(d, plan_forced, bproj, {}, err));
            if (!f16) {
                // the largest key and value of the run, against the largest finite f16
                float mk = 0, mv = 0;
                std::vector<float> row(n_all * c);
                for (uint32_t il = 0; il < n_layer; il++)
                    for (int values = 0; values < 2; values++) {
                        gpu_read(g, dec_cache(d, il, values), row.data(), row.size() * 4);
                        for (float x : row) (values ? mv : mk) = std::max(values ? mv : mk, std::fabs(x));
                    }
                printf("f32 cache: largest |key| %.1f, |value| %.1f over %zu positions; f16 holds up to 65504\n", mk, mv, n_all);
                CHECK(mk < 4096 && mv < 4096);
            }
            dec_final_norm(d, dec_hidden(d, (uint32_t) n_layer - 1), by, (uint32_t) n_all);
            dec_head(d, { by.id, by.offset + (n_prompt - 1) * c * 4 }, bl, (uint32_t) n_gen);
            std::vector<float> forced_logits(n_gen * n_vocab), logits(n_vocab);
            gpu_read(g, bl, forced_logits.data(), forced_logits.size() * 4);
            const uint64_t hash = fnv1a(forced_logits.data(), forced_logits.size() * 4);
            if (f16) check_fingerprint("f16 cache: teacher-forced logits", hash, gpu_arch(g),
                                       { { "metal Apple M3 Max", 0x983b3e1d127f8d3eull }, { "cuda sm_89", 0x35c2e9a73cd5483aull }, { "cuda sm_121", 0xb59b76c298bb5c10ull }, { "cuda sm_61", 0xc27c3476a914f237ull } });
            else check_fingerprint("f32 cache: teacher-forced logits", hash, gpu_arch(g),
                                   { { "metal Apple M3 Max", 0x8ec8e55cc74a2eaeull }, { "cuda sm_89", 0xad7b903ba405de42ull }, { "cuda sm_121", 0xbecb84a227bf2f02ull }, { "cuda sm_61", 0xc97e0aed19aa567dull } });

            std::vector<int32_t> out;
            size_t same_bits = 0;
            CHECK(dec_prefill(d, plan, bproj, {}, err));
            while (out.size() < n_gen + 16) {
                const int32_t id = dec_next(d, nullptr, 0);
                if (out.size() < n_gen) {
                    gpu_read(g, dec_logits(d), logits.data(), n_vocab * 4);
                    same_bits += memcmp(logits.data(), &forced_logits[out.size() * n_vocab], n_vocab * 4) == 0;
                }
                out.push_back(id);
                if (id == gen.back() || id < 0) break;
            }
            printf("%s cache: teacher-forced logits hash %016llx; decoding %zu tokens, %s the HF ids; step logits bit-identical to the prefill on %zu of %zu positions\n",
                   f16 ? "f16" : "f32", (unsigned long long) hash, out.size(), out == gen ? "equal to" : "DIFFERENT FROM", same_bits, n_gen);
            CHECK(out == gen);
            CHECK_EQ(same_bits, n_gen);
            for (gbuf b : { bproj, by, bl }) gpu_free(g, b);
            dec_close(d);
        }
    }

    // the reference pages from their image files, twice each; a document's pages separated by commas
    struct page { const char * model, * name, * file, * mode; };
    const page pages[] = {
        { "ds", "v1-test1-view", "test-1.jpeg" }, { "ds", "v1-positive-tiles", "test-1-positive.png" }, { "ds", "v1-grid", "test-multi-grid.jpg" },
        { "ds", "v1-webpage", "webpage-tall.png" }, { "ds", "v1-tiny-positive", "test-1-positive.png", "tiny" }, { "ds", "v1-tiny-grid", "test-multi-grid.jpg", "tiny" },
        { "ds", "v1-small-positive", "test-1-positive.png", "small" }, { "ds", "v1-small-grid", "test-multi-grid.jpg", "small" },
        { "ds", "v1-large-grid", "test-multi-grid.jpg", "large" }, { "ds", "v1-large-tables", "paper-tables.png", "large" },
        { "unl", "unl-test1", "test-1.jpeg" }, { "unl", "unl-tables", "paper-tables.png" },
        { "unl", "unl-doc2", "uocr2-paper-p1.png,uocr2-paper-p2.png" }, { "unl", "unl-doc3", "uocr2-paper-p1.png,uocr2-paper-p2.png,uocr2-paper-p3.png" },
        { "unl", "unl-rep2", "uocr2-paper-p1.png,uocr2-paper-p1.png" }, { "unl", "unl-far3", "uocr2-paper-p1.png,uocr2-paper-p2.png,uocr2-paper-p1.png" },
    };
    engine * e = nullptr;
    std::string cur;
    for (const page & pg : pages) {
        if (cur != pg.model) {
            engine_close(e);
            const std::string dir = models + (pg.model == std::string("ds") ? "/deepseek-ai/deepseek-ocr-bf16.gguf" : "/baidu/unlimited-ocr-bf16.gguf");
            const std::string mm = models + (pg.model == std::string("ds") ? "/deepseek-ai/mmproj-deepseek-ocr-bf16.gguf" : "/baidu/mmproj-unlimited-ocr-bf16.gguf");
            e = engine_open(dir, mm, 0, err);   // the default: f16
            if (!e) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
            cur = pg.model;
        }
        ocr_params p = engine_defaults(e);
        if (pg.model == std::string("ds")) { p.prompt = "<image>\nFree OCR. "; p.guard.n = 0; }
        if (pg.mode) CHECK(engine_mode(e, pg.mode, p, err));
        std::vector<image_u8> img;
        npy_array want, margin;
        for (size_t at = 0, end; at <= strlen(pg.file); at = end + 1) {
            end = std::min(std::string(pg.file).find(',', at), strlen(pg.file));
            img.emplace_back();
            CHECK(image_load(goldens + "/image/eval/" + std::string(pg.file, at, end - at), img.back(), err));
        }
        CHECK(npy_load(goldens + "/" + pg.name + "/generated_token_ids.npy", want));
        const bool have_margin = npy_load(goldens + "/" + pg.name + "/teacher_forced_margin.npy", margin);
        ocr_result a, b;
        CHECK(engine_ocr_pages(e, img, p, a, err));
        size_t first = 0;
        while (first < a.ids.size() && first < want.count() && a.ids[first] == want.as<int64_t>()[first]) first++;
        const bool same = first == want.count() && a.ids.size() == want.count();
        // as in gpu_ocr_unl: a difference only where HF's own top two are nearly tied
        CHECK(same || (have_margin && first < margin.count() && margin.as<float>()[first] < 0.01f));
        CHECK(engine_ocr_pages(e, img, p, b, err) && b.ids == a.ids && b.text == a.text);
        const size_t n = b.ids.size();
        printf("f16 cache %-18s %5zu tokens (HF %5zu), %s; decode %.1f tok/s\n", pg.name, n, want.count(),
               same ? "ids equal to HF" : ("first difference at " + std::to_string(first) + ", HF margin " +
                                           (have_margin && first < margin.count() ? std::to_string(margin.as<float>()[first]) : std::string("-"))).c_str(), n > 1 ? (n - 1) / (b.decode_ms - b.first_token_ms) * 1e3 : 0.0);
    }
    engine_close(e);
    return test_result("gpu_kv16");
}
