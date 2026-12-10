// End to end with Unlimited-OCR-2 and its default, the f32 cache: the page sets of the goldens through the engine against the token
// ids of the HF fp32 run, with the release's prompt and guards.
#include "engine.h"
#include "npy.h"
#include "test.h"

#include <algorithm>

using namespace eng;

int main(int argc, char ** argv) {
    const std::string dir = test_arg(argc, argv, 1) + "/baidu/", goldens = test_arg(argc, argv, 2);
    std::string err;
    engine * e = engine_open(dir + "unlimited-ocr-2-bf16.gguf", dir + "mmproj-unlimited-ocr-2-bf16.gguf", 0, err);   // the default: f32
    CHECK(e != nullptr);
    if (!e) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
    const ocr_params defaults = engine_defaults(e);
    CHECK(defaults.prompt == "Multi page parsing." && defaults.guard.n == 35 && defaults.guard.window == 128 &&
          defaults.guard_window_pages == 1024 && defaults.max_page_tokens == 20000 && defaults.page_guard && !engine_orient(e));

    const struct { const char * name; std::vector<const char *> files; page_mode mode; } sets[] = {
        { "uocr2-test1", { "test-1.jpeg" }, PAGES_AUTO },
        { "uocr2-positive", { "test-1-positive.png" }, PAGES_AUTO },
        { "uocr2-tables", { "paper-tables.png" }, PAGES_AUTO },
        { "uocr2-webpage", { "webpage-tall.png" }, PAGES_AUTO },
        { "uocr2-doc3", { "uocr2-paper-p1.png", "uocr2-paper-p2.png", "uocr2-paper-p3.png" }, PAGES_AUTO },
        { "uocr2-doc2-tiles", { "uocr2-paper-p1.png", "uocr2-paper-p2.png" }, PAGES_TILES },
        { "uocr2-far3", { "uocr2-paper-p1.png", "uocr2-paper-p2.png", "uocr2-paper-p1.png" }, PAGES_AUTO },
    };
    for (const auto & s : sets) {
        std::vector<image_u8> pages(s.files.size());
        for (size_t i = 0; i < pages.size(); i++) CHECK(image_load(goldens + "/image/eval/" + s.files[i], pages[i], err, false));
        npy_array want, margin, prompt;
        const std::string g = goldens + "/" + s.name;
        CHECK(npy_load(g + "/generated_token_ids.npy", want) && want.descr == "<i8");
        CHECK(npy_load(g + "/teacher_forced_margin.npy", margin));
        CHECK(npy_load(g + "/prompt_token_ids.npy", prompt));
        ocr_params p = defaults;
        p.pages = s.mode;
        ocr_result a, b;
        CHECK(engine_ocr_pages(e, pages, p, a, err));
        if (!err.empty()) fprintf(stderr, "%s\n", err.c_str());
        // HF's output ends at EOS, which it leaves out of the ids
        const size_t n = a.ids.size() - (!a.hit_limit && !a.ids.empty() ? 1 : 0);
        size_t first = 0;
        while (first < n && first < want.count() && a.ids[first] == want.as<int64_t>()[first]) first++;
        const bool same = first == want.count() && n == want.count() && !a.hit_limit;
        CHECK((size_t) a.n_prompt == prompt.count());
        CHECK(same || (first < margin.count() && margin.as<float>()[first] < 0.01f));
        CHECK(engine_ocr_pages(e, pages, p, b, err) && b.ids == a.ids && b.text == a.text);
        const size_t m = b.ids.size();
        printf("%-17s %zu page(s), prompt %d, %zu tokens (HF %zu), %s; encode %.1f ms, prefill %.1f ms, %.1f tok/s\n", s.name, pages.size(),
               b.n_prompt, n, want.count(),
               same ? "ids equal to HF" : ("first difference at " + std::to_string(first) + ", HF margin " +
                                           (first < margin.count() ? std::to_string(margin.as<float>()[first]) : std::string("-"))).c_str(),
               b.encode_ms, b.prefill_ms, m > 1 ? (m - 1) / (b.decode_ms - b.first_token_ms) * 1e3 : 0.0);
        FILE * f = fopen((goldens + "/post/engine-" + s.name + ".txt").c_str(), "w");
        if (f) { fputs(b.text.c_str(), f); fclose(f); }
    }
    {   // the page guard: 40 tokens a page, then <PAGE> is forced, the end token after the last page
        std::vector<image_u8> pages(3);
        for (size_t i = 0; i < 3; i++) CHECK(image_load(goldens + "/image/eval/uocr2-paper-p" + std::to_string(i + 1) + ".png", pages[i], err, false));
        ocr_params p = defaults;
        ocr_result full, a, b;
        CHECK(engine_ocr_pages(e, pages, p, full, err));
        p.max_page_tokens = 40;
        CHECK(engine_ocr_pages(e, pages, p, a, err) && engine_ocr_pages(e, pages, p, b, err) && b.ids == a.ids);
        CHECK(a.ids.size() == 3 * 41 + 1 && !a.hit_limit);
        if (a.ids.size() == 124 && full.ids.size() > 41) {
            CHECK(std::equal(a.ids.begin(), a.ids.begin() + 41, full.ids.begin()));   // the same up to the first forced token
            CHECK(a.ids[41] == a.ids[0] && a.ids[82] == a.ids[0]);
        }
        printf("page guard        3 page(s), 40 tokens a page: %zu tokens\n", a.ids.size());
    }
    engine_close(e);
    return test_result("gpu_ocr_uocr2");
}
