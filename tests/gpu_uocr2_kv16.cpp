// Unlimited-OCR-2 end to end with the f16 cache (the engine default): the page sets of the goldens against the token
// ids of the HF fp32 run, with the release's prompt and guards. Where they part, the first position and HF's margin
// there are printed; every run must end with as many <PAGE> as pages and repeat itself bit for bit.
#include "engine.h"
#include "npy.h"
#include "test.h"

using namespace eng;

int main(int argc, char ** argv) {
    const std::string dir = test_arg(argc, argv, 1) + "/baidu/", goldens = test_arg(argc, argv, 2);
    std::string err;
    engine * e = engine_open(dir + "unlimited-ocr-2-bf16.gguf", dir + "mmproj-unlimited-ocr-2-bf16.gguf", 0, err, true);
    CHECK(e != nullptr);
    if (!e) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
    const ocr_params defaults = engine_defaults(e);

    const struct { const char * name; std::vector<const char *> files; page_mode mode; } sets[] = {
        { "uocr2-test1", { "test-1.jpeg" }, PAGES_AUTO },
        { "uocr2-positive", { "test-1-positive.png" }, PAGES_AUTO },
        { "uocr2-tables", { "paper-tables.png" }, PAGES_AUTO },
        { "uocr2-webpage", { "webpage-tall.png" }, PAGES_AUTO },
        { "uocr2-doc3", { "uocr2-paper-p1.png", "uocr2-paper-p2.png", "uocr2-paper-p3.png" }, PAGES_AUTO },
        { "uocr2-doc2-tiles", { "uocr2-paper-p1.png", "uocr2-paper-p2.png" }, PAGES_TILES },
    };
    for (const auto & s : sets) {
        std::vector<image_u8> pages(s.files.size());
        for (size_t i = 0; i < pages.size(); i++) CHECK(image_load(goldens + "/image/eval/" + s.files[i], pages[i], err, false));
        npy_array want, margin;
        const std::string g = goldens + "/" + s.name;
        CHECK(npy_load(g + "/generated_token_ids.npy", want) && want.descr == "<i8");
        CHECK(npy_load(g + "/teacher_forced_margin.npy", margin));
        ocr_params p = defaults;
        p.pages = s.mode;
        ocr_result a, b;
        CHECK(engine_ocr_pages(e, pages, p, a, err));
        CHECK(engine_ocr_pages(e, pages, p, b, err) && b.ids == a.ids && b.text == a.text);
        const size_t n = a.ids.size() - (!a.hit_limit && !a.ids.empty() ? 1 : 0);
        size_t first = 0;
        while (first < n && first < want.count() && a.ids[first] == want.as<int64_t>()[first]) first++;
        const bool same = first == want.count() && n == want.count() && !a.hit_limit;
        size_t n_page = 0;
        for (size_t at = a.text.find("<PAGE>"); at != std::string::npos; at = a.text.find("<PAGE>", at + 1)) n_page++;
        CHECK(!a.hit_limit && n_page == pages.size());
        printf("%-17s %zu page(s), %zu tokens (HF %zu), %s\n", s.name, pages.size(), n, want.count(),
               same ? "ids equal to HF fp32" : ("first difference at " + std::to_string(first) + ", HF margin there " +
                                                (first < margin.count() ? std::to_string(margin.as<float>()[first]) : std::string("-"))).c_str());
        FILE * f = fopen((goldens + "/post/engine-kv16-" + s.name + ".txt").c_str(), "w");
        if (f) { fputs(a.text.c_str(), f); fclose(f); }
    }
    engine_close(e);
    return test_result("gpu_uocr2_kv16");
}
