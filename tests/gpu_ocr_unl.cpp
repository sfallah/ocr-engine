// End to end with Unlimited-OCR and the f32 cache: image files through the engine against the token ids of the HF fp32
// run. gpu_kv16 runs the pages with the default f16 cache.
#include "engine.h"
#include "npy.h"
#include "test.h"

using namespace eng;

int main(int argc, char ** argv) {
    const std::string dir = test_arg(argc, argv, 1) + "/baidu/", goldens = test_arg(argc, argv, 2);
    std::string err;
    engine * e = engine_open(dir + "unlimited-ocr-bf16.gguf", dir + "mmproj-unlimited-ocr-bf16.gguf", 0, err, false);   // the f32 cache
    CHECK(e != nullptr);
    if (!e) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
    const ocr_params p = engine_defaults(e);
    CHECK(p.prompt == "<image>document parsing." && p.guard.n == 35 && p.guard.window == 128);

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
        const size_t n = b.ids.size();
        printf("%-11s prompt %d, %zu tokens (HF %zu), %s; encode %.1f ms, prefill %.1f ms, %.1f tok/s\n", name.c_str(), b.n_prompt, n, want.count(),
               same ? "ids equal to HF" : ("first difference at " + std::to_string(first) + ", HF margin " + std::to_string(margin.as<float>()[first])).c_str(),
               b.encode_ms, b.prefill_ms, n > 1 ? (n - 1) / (b.decode_ms - b.first_token_ms) * 1e3 : 0.0);
        FILE * f = fopen((goldens + "/post/engine-" + name + ".txt").c_str(), "w");
        if (f) { fputs(b.text.c_str(), f); fclose(f); }
    }
    engine_close(e);
    return test_result("gpu_ocr_unl");
}
