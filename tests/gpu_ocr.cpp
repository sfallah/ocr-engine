// End to end with the f32 cache: the image file of the reference run through the engine gives the token ids of the HF
// fp32 run. gpu_kv16 runs the pages with the default f16 cache.
#include "engine.h"
#include "npy.h"
#include "test.h"

using namespace eng;

int main(int argc, char ** argv) {
    const std::string dir = test_arg(argc, argv, 1) + "/deepseek-ai/", goldens = test_arg(argc, argv, 2);
    std::string err;
    engine * e = engine_open(dir + "deepseek-ocr-bf16.gguf", dir + "mmproj-deepseek-ocr-bf16.gguf", 2048, err, false);   // the f32 cache
    CHECK(e != nullptr);
    if (!e) { fprintf(stderr, "%s\n", err.c_str()); return 1; }

    image_u8 img;
    CHECK(image_load(goldens + "/image/eval/test-1.jpeg", img, err));
    npy_array want;
    CHECK(npy_load(goldens + "/v1-test1-view/generated_token_ids.npy", want) && want.descr == "<i8");

    ocr_params p;
    p.prompt = "<image>\nFree OCR. ";
    ocr_result first, r;
    for (int run = 0; run < 3; run++) {
        CHECK(engine_ocr(e, img, p, r, err));
        CHECK_EQ(r.n_prompt, 278);
        CHECK_EQ(r.ids.size(), want.count());
        bool same = r.ids.size() == want.count();
        for (size_t i = 0; same && i < r.ids.size(); i++) same = r.ids[i] == want.as<int64_t>()[i];
        CHECK(same);
        CHECK(!r.hit_limit);
        if (run == 0) first = r;
        else CHECK(r.text == first.text && r.ids == first.ids);
        const size_t n = r.ids.size();
        printf("run %d: encode %.1f ms, prefill %.1f ms, first token %.1f ms, %zu tokens at %.1f tok/s\n", run, r.encode_ms, r.prefill_ms,
               r.first_token_ms, n, n > 1 ? (n - 1) / (r.decode_ms - r.first_token_ms) * 1e3 : 0.0);
    }
    CHECK(first.text.compare(0, 16, "MEN WALK ON MOON") == 0);

    // the release's guard changes nothing on this page
    p.guard.n = 35;
    CHECK(engine_ocr(e, img, p, r, err) && r.ids == first.ids);

    // tiled pages, from the image file: the token ids of the HF fp32 run, twice
    p.guard.n = 0;
    for (const char * c : { "v1-positive-tiles:test-1-positive.png", "v1-grid:test-multi-grid.jpg", "v1-webpage:webpage-tall.png" }) {
        const std::string s = c, name = s.substr(0, s.find(':')), file = s.substr(s.find(':') + 1);
        CHECK(image_load(goldens + "/image/eval/" + file, img, err));
        CHECK(npy_load(goldens + "/" + name + "/generated_token_ids.npy", want) && want.descr == "<i8");
        ocr_result a, b;
        CHECK(engine_ocr(e, img, p, a, err));
        size_t n_same = 0;
        for (size_t i = 0; i < a.ids.size() && i < want.count(); i++) n_same += a.ids[i] == want.as<int64_t>()[i];
        CHECK(a.ids.size() == want.count() && n_same == want.count());
        CHECK(engine_ocr(e, img, p, b, err) && b.ids == a.ids && b.text == a.text);
        const size_t n = b.ids.size();
        printf("%-18s prompt %d, %zu tokens, equal to HF %zu of %zu; encode %.1f ms, prefill %.1f ms, %.1f tok/s\n", name.c_str(), b.n_prompt, n, n_same,
               want.count(), b.encode_ms, b.prefill_ms, n > 1 ? (n - 1) / (b.decode_ms - b.first_token_ms) * 1e3 : 0.0);
    }
    engine_close(e);
    return test_result("gpu_ocr");
}
