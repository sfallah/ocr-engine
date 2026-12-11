// End to end with Unlimited-OCR and the f32 cache: image files through the engine against the token ids of the HF fp32
// run, single pages and documents. gpu_kv16 runs the pages with the default f16 cache.
#include "engine.h"
#include "npy.h"
#include "test.h"

#include <cstring>

using namespace eng;

int main(int argc, char ** argv) {
    const std::string dir = test_arg(argc, argv, 1) + "/baidu/", goldens = test_arg(argc, argv, 2);
    std::string err;
    engine * e = engine_open(dir + "unlimited-ocr-bf16.gguf", dir + "mmproj-unlimited-ocr-bf16.gguf", 0, err, false);   // the f32 cache
    CHECK(e != nullptr);
    if (!e) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
    const ocr_params p = engine_defaults(e);
    CHECK(p.prompt == "<image>document parsing." && p.guard.n == 35 && p.guard.window == 128);
    CHECK(p.prompt_pages == "<image>Multi page parsing." && p.guard_window_pages == 1024);
    {   // DeepSeek-OCR's views of 512, 640 and 1280 are not this model's
        ocr_params q = p;
        CHECK(!engine_mode(e, "tiny", q, err) && !engine_mode(e, "small", q, err) && !engine_mode(e, "large", q, err));
        CHECK(engine_mode(e, "base", q, err) && q.pages == PAGES_BASE && engine_mode(e, "auto", q, err) && q.mode.crop_mode);
    }
    image_u8 test1;
    std::vector<int32_t> test1_ids;

    for (const char * c : { "unl-test1:test-1.jpeg", "unl-tables:paper-tables.png" }) {
        const std::string s = c, name = s.substr(0, s.find(':')), file = s.substr(s.find(':') + 1);
        image_u8 img;
        npy_array want, margin;
        CHECK(image_load(goldens + "/image/eval/" + file, img, err));
        CHECK(npy_load(goldens + "/" + name + "/generated_token_ids.npy", want) && want.descr == "<i8");
        CHECK(npy_load(goldens + "/" + name + "/teacher_forced_margin.npy", margin));
        ocr_result a, b;
        CHECK(engine_ocr(e, img, p, a, err));
        size_t first = 0;
        while (first < a.ids.size() && first < want.count() && a.ids[first] == want.as<int64_t>()[first]) first++;
        const bool same = first == want.count() && a.ids.size() == want.count();
        // another fp32 implementation may leave the HF ids only where HF's own top two are nearly tied
        CHECK(same || (first < margin.count() && margin.as<float>()[first] < 0.01f));
        CHECK(engine_ocr(e, img, p, b, err) && b.ids == a.ids && b.text == a.text);
        if (test1_ids.empty()) { test1 = img; test1_ids = a.ids; }
        const size_t n = b.ids.size();
        printf("%-11s prompt %d, %zu tokens (HF %zu), %s; encode %.1f ms, prefill %.1f ms, %.1f tok/s\n", name.c_str(), b.n_prompt, n, want.count(),
               same ? "ids equal to HF" : ("first difference at " + std::to_string(first) + ", HF margin " + std::to_string(margin.as<float>()[first])).c_str(),
               b.encode_ms, b.prefill_ms, n > 1 ? (n - 1) / (b.decode_ms - b.first_token_ms) * 1e3 : 0.0);
        FILE * f = fopen((goldens + "/post/engine-" + name + ".txt").c_str(), "w");
        if (f) { fputs(b.text.c_str(), f); fclose(f); }
    }

    // Documents as the release's infer_multi() reads them, which is what several pages get. unl-rep2 (a page twice)
    // has 9 tokens that the guard's window of 1024 changes and a window of 128 would not; unl-far3 (pages 1, 2, 1)
    // has 245 that a guard over the whole sequence would change.
    const struct { const char * name; std::vector<int> pages; } docs[] = {
        { "unl-doc2", { 1, 2 } }, { "unl-doc3", { 1, 2, 3 } }, { "unl-rep2", { 1, 1 } }, { "unl-far3", { 1, 2, 1 } } };
    std::vector<image_u8> paper(3);
    for (size_t i = 0; i < 3; i++) CHECK(image_load(goldens + "/image/eval/uocr2-paper-p" + std::to_string(i + 1) + ".png", paper[i], err));
    std::vector<float> doc2;   // the features of the first document's pages
    for (const auto & s : docs) {
        std::vector<image_u8> pages;
        for (int i : s.pages) pages.push_back(paper[i - 1]);
        npy_array want, margin, prompt;
        const std::string g = goldens + "/" + s.name;
        CHECK(npy_load(g + "/generated_token_ids.npy", want) && want.descr == "<i8");
        CHECK(npy_load(g + "/teacher_forced_margin.npy", margin));
        CHECK(npy_load(g + "/prompt_token_ids.npy", prompt));
        ocr_result a, b;
        const bool ran = engine_ocr_pages(e, pages, p, a, err);
        CHECK(ran);
        if (!ran) { fprintf(stderr, "%s: %s\n", s.name, err.c_str()); continue; }
        size_t first = 0;
        while (first < a.ids.size() && first < want.count() && a.ids[first] == want.as<int64_t>()[first]) first++;
        const bool same = first == want.count() && a.ids.size() == want.count();
        CHECK((size_t) a.n_prompt == prompt.count());
        CHECK(same || (first < margin.count() && margin.as<float>()[first] < 0.01f));
        if (doc2.empty()) {
            doc2 = engine_features(e, pages.size() * 256);
            CHECK(engine_ocr_pages(e, pages, p, b, err) && b.ids == a.ids && b.text == a.text);
        }
        const size_t n = a.ids.size();
        printf("%-11s %zu pages, prompt %d, %zu tokens (HF %zu), %s; encode %.1f ms, prefill %.1f ms, %.1f tok/s\n", s.name, pages.size(), a.n_prompt, n,
               want.count(),
               same ? "ids equal to HF" : ("first difference at " + std::to_string(first) + ", HF margin " +
                                           (first < margin.count() ? std::to_string(margin.as<float>()[first]) : std::string("-"))).c_str(),
               a.encode_ms, a.prefill_ms, n > 1 ? (n - 1) / (a.decode_ms - a.first_token_ms) * 1e3 : 0.0);
        FILE * f = fopen((goldens + "/post/engine-" + s.name + ".txt").c_str(), "w");
        if (f) { fputs(a.text.c_str(), f); fclose(f); }
    }
    {   // a page's features in a document are those of the page read alone. One token: only the features are read
        ocr_params q = p;
        q.mode = { 1024, 1024, false };
        q.max_new_tokens = 1;
        ocr_result r;
        bool same = !doc2.empty();
        for (size_t i = 0; i < 2 && same; i++) {
            CHECK(engine_ocr(e, paper[i], q, r, err));
            const std::vector<float> one = engine_features(e, 256);
            same = doc2.size() == 2 * one.size() && memcmp(one.data(), &doc2[i * one.size()], one.size() * 4) == 0;
        }
        CHECK(same);
        printf("the features of a document's pages are those of each page alone: %s\n", same ? "the same bits" : "NO");
    }
    {   // 16 pages are more than the cache the engine opened with holds (4,373 positions and the window): it grows,
        // and a page read after that gets the ids it got before. 64 tokens: what is checked is that the document runs
        std::vector<image_u8> pages;
        for (int i = 0; i < 16; i++) pages.push_back(paper[i % 3]);
        ocr_params q = p;
        q.max_new_tokens = 64;
        ocr_result r, again;
        const bool ran = engine_ocr_pages(e, pages, q, r, err);
        CHECK(ran && r.n_prompt == 16 * 273 + 5 && r.ids.size() == 64 && r.hit_limit);
        if (!ran) fprintf(stderr, "16 pages: %s\n", err.c_str());
        CHECK(engine_ocr(e, test1, p, again, err) && again.ids == test1_ids);
        printf("16 pages     prompt %d on a cache that grew; encode %.1f ms, prefill %.1f ms; unl-test1 after it: %s\n", r.n_prompt, r.encode_ms, r.prefill_ms,
               again.ids == test1_ids ? "the same ids" : "OTHER ids");
        // refused: tiles for the pages of a document, no page
        q = p;
        q.pages = PAGES_TILES;
        CHECK(!engine_ocr_pages(e, { paper[0], paper[1] }, q, r, err));
        CHECK(!engine_ocr_pages(e, {}, p, r, err));
    }
    engine_close(e);

    // a cache of a set size stays: a document that needs more is refused with the numbers
    e = engine_open(dir + "unlimited-ocr-bf16.gguf", dir + "mmproj-unlimited-ocr-bf16.gguf", 1024, err, false);
    CHECK(e != nullptr);
    if (e) {
        ocr_result r;
        CHECK(!engine_ocr_pages(e, std::vector<image_u8>(4, paper[0]), p, r, err) && err.find("1097") != std::string::npos && err.find("1024") != std::string::npos);
        engine_close(e);
    }
    return test_result("gpu_ocr_unl");
}
