// DeepSeek-OCR-2 end to end with the f32 cache: the image files of the reference runs through the engine give the
// token ids of the HF fp32 runs. One view (test-1), and pages of 2 and 6 tiles. The reference runs are unguarded and
// stop at 2048 tokens; two of the four pages reach that limit, and on those the release's guard is checked too.
#include "engine.h"
#include "npy.h"
#include "test.h"

using namespace eng;

int main(int argc, char ** argv) {
    const std::string dir = test_arg(argc, argv, 1) + "/deepseek-ai/", goldens = test_arg(argc, argv, 2);
    std::string err;
    // the largest page has 6 * 144 + 257 image positions and 5 of text
    engine * e = engine_open(dir + "deepseek-ocr-2-bf16.gguf", dir + "mmproj-deepseek-ocr-2-bf16.gguf", 3200, err, false);   // the f32 cache
    CHECK(e != nullptr);
    if (!e) { fprintf(stderr, "%s\n", err.c_str()); return 1; }

    ocr_params p = engine_defaults(e);
    CHECK(p.mode.image_size == 768 && p.mode.crop_mode && p.guard.n == 35);
    {   // DeepSeek-OCR's views of 512, 640 and 1280 are not this model's
        ocr_params q = p;
        ocr_result r;
        CHECK(!engine_mode(e, "tiny", q, err) && !engine_mode(e, "small", q, err) && !engine_mode(e, "large", q, err));
        CHECK(engine_mode(e, "base", q, err) && q.mode.image_size == 1024 && engine_mode(e, "gundam", q, err) && q.mode.image_size == 768);
        q.mode = { 640, 640, false };
        image_u8 img;
        img.w = img.h = 64;
        img.px.assign(64 * 64 * 3, 255);
        CHECK(!engine_ocr(e, img, q, r, err));
    }
    p.prompt = "<image>\nFree OCR. ";
    p.guard.n = 0;
    p.max_new_tokens = 2048;
    struct page { const char * name, * file; int n_prompt; };
    for (const page & c : { page{ "v2-test1-view", "test-1.jpeg", 262 }, page{ "v2-positive-tiles", "test-1-positive.png", 550 },
                            page{ "v2-grid", "test-multi-grid.jpg", 1126 }, page{ "v2-webpage", "webpage-tall.png", 0 } }) {
        image_u8 img;
        npy_array want, prompt;
        CHECK(image_load(goldens + "/image/eval/" + c.file, img, err));
        CHECK(npy_load(goldens + "/" + c.name + "/generated_token_ids.npy", want) && want.descr == "<i8");
        CHECK(npy_load(goldens + "/" + c.name + "/prompt_token_ids.npy", prompt));
        ocr_result a, b;
        CHECK(engine_ocr(e, img, p, a, err));
        if (!err.empty()) { fprintf(stderr, "%s\n", err.c_str()); err.clear(); }
        CHECK_EQ((size_t) a.n_prompt, prompt.count());
        if (c.n_prompt) CHECK_EQ(a.n_prompt, c.n_prompt);
        size_t n_same = 0;
        for (size_t i = 0; i < a.ids.size() && i < want.count(); i++) n_same += a.ids[i] == want.as<int64_t>()[i];
        CHECK(a.ids.size() == want.count() && n_same == want.count());
        CHECK(a.hit_limit == (want.count() == 2048));
        CHECK(engine_ocr(e, img, p, b, err) && b.ids == a.ids && b.text == a.text);
        const size_t n = b.ids.size();
        printf("%-18s prompt %d, %zu tokens, equal to HF %zu of %zu; encode %.1f ms, prefill %.1f ms, %.1f tok/s\n", c.name, b.n_prompt, n, n_same,
               want.count(), b.encode_ms, b.prefill_ms, n > 1 ? (n - 1) / (b.decode_ms - b.first_token_ms) * 1e3 : 0.0);
    }

    // The release's guard (n-grams of 35 over prompt and output) acts on two of the pages. The guarded HF fp32 runs
    // left their first changed position and their length: the engine keeps the unguarded ids up to that position,
    // changes that one, and ends after as many tokens.
    p.guard.n = 35;
    struct guarded { const char * name, * file; size_t first, n; };
    for (const guarded & c : { guarded{ "v2-test1-view", "test-1.jpeg", 79, 554 }, guarded{ "v2-webpage", "webpage-tall.png", 688, 2003 } }) {
        image_u8 img;
        npy_array plain;
        CHECK(image_load(goldens + "/image/eval/" + c.file, img, err));
        CHECK(npy_load(goldens + "/" + c.name + "/generated_token_ids.npy", plain) && plain.count() > c.first);
        ocr_result r;
        CHECK(engine_ocr(e, img, p, r, err));
        size_t first = 0;
        while (first < r.ids.size() && first < plain.count() && r.ids[first] == plain.as<int64_t>()[first]) first++;
        CHECK_EQ(first, c.first);
        CHECK_EQ(r.ids.size(), c.n);
        CHECK(!r.hit_limit);
        printf("%-18s with the guard: %zu tokens (HF %zu), the first changed at %zu (HF %zu)\n", c.name, r.ids.size(), c.n, first, c.first);
    }
    engine_close(e);
    return test_result("gpu_ocr2");
}
