// DeepSeek-OCR-2 end to end with the f16 cache (the engine default): the four reference pages against the token ids
// of the HF fp32 runs, unguarded up to 2048 tokens, and the two pages the release's guard acts on, guarded. On
// test-1 the guard steps in where v2 no longer reads the page; from there f32 and f16 write different made-up text
// (measured on Metal: 554 and 688 tokens, CER 0.70 and 0.69), so there only the first changed position is checked.
#include "engine.h"
#include "npy.h"
#include "test.h"

using namespace eng;

int main(int argc, char ** argv) {
    const std::string dir = test_arg(argc, argv, 1) + "/deepseek-ai/", goldens = test_arg(argc, argv, 2);
    std::string err;
    engine * e = engine_open(dir + "deepseek-ocr-2-bf16.gguf", dir + "mmproj-deepseek-ocr-2-bf16.gguf", 3200, err, true);   // the f16 cache
    CHECK(e != nullptr);
    if (!e) { fprintf(stderr, "%s\n", err.c_str()); return 1; }

    ocr_params p = engine_defaults(e);
    p.prompt = "<image>\nFree OCR. ";
    p.guard.n = 0;
    p.max_new_tokens = 2048;
    for (const char * name : { "v2-test1-view", "v2-positive-tiles", "v2-grid", "v2-webpage" }) {
        const char * file = std::string(name) == "v2-test1-view" ? "test-1.jpeg" : std::string(name) == "v2-positive-tiles" ? "test-1-positive.png"
                          : std::string(name) == "v2-grid" ? "test-multi-grid.jpg" : "webpage-tall.png";
        image_u8 img;
        npy_array want;
        CHECK(image_load(goldens + "/image/eval/" + file, img, err));
        CHECK(npy_load(goldens + "/" + std::string(name) + "/generated_token_ids.npy", want));
        ocr_result a;
        CHECK(engine_ocr(e, img, p, a, err));
        size_t first = 0;
        while (first < a.ids.size() && first < want.count() && a.ids[first] == want.as<int64_t>()[first]) first++;
        CHECK(first == want.count() && a.ids.size() == want.count());
        printf("%-18s unguarded: %zu tokens (HF %zu), equal to HF up to %zu\n", name, a.ids.size(), want.count(), first);
    }
    p.guard.n = 35;
    struct guarded { const char * name, * file; size_t first, n; bool check_n; };
    for (const guarded & c : { guarded{ "v2-test1-view", "test-1.jpeg", 79, 554, false }, guarded{ "v2-webpage", "webpage-tall.png", 688, 2003, true } }) {
        image_u8 img;
        npy_array plain;
        CHECK(image_load(goldens + "/image/eval/" + c.file, img, err));
        CHECK(npy_load(goldens + "/" + c.name + "/generated_token_ids.npy", plain));
        ocr_result r;
        CHECK(engine_ocr(e, img, p, r, err));
        size_t first = 0;
        while (first < r.ids.size() && first < plain.count() && r.ids[first] == plain.as<int64_t>()[first]) first++;
        CHECK_EQ(first, c.first);
        if (c.check_n) CHECK_EQ(r.ids.size(), c.n);
        printf("%-18s guarded: %zu tokens (HF %zu), the first changed at %zu (HF %zu)\n", c.name, r.ids.size(), c.n, first, c.first);
    }
    engine_close(e);
    return test_result("gpu_ocr2_kv16");
}
