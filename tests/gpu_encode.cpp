// The whole image path: file -> pixels -> SAM -> CLIP -> projector, against the HF dump of the projector output.
#include "enc_clip.h"
#include "enc_sam.h"
#include "image.h"
#include "op_cases.h"
#include "test.h"

#include <algorithm>

using namespace eng;

int main(int argc, char ** argv) {
    const std::string goldens = test_arg(argc, argv, 2);
    op_env env;
    std::string err;
    if (!env.open(test_arg(argc, argv, 1), goldens, err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
    gpu * g = env.g;

    enc_sam sam;
    enc_clip clip;
    CHECK(enc_sam_init(sam, g, env.mm, env.mm_buf, { { 1024, 1 } }, false, err));
    CHECK(enc_clip_init(clip, g, env.mm, env.mm_buf, { { 256, 1 } }, false, err));

    image_u8 img;
    image_views views;
    CHECK(image_load(goldens + "/image/eval/test-1.jpeg", img, err));
    CHECK(image_preprocess(img, image_mode(), views, err));
    CHECK(views.cols == 1 && views.rows == 1 && views.global_size == 1024);

    npy_array want;
    CHECK(npy_load(goldens + "/v1-test1-view/proj_out.npy", want));
    const size_t n = 256, c = 1280;
    CHECK_EQ(want.count(), n * c);

    gbuf pixels = gpu_alloc(g, views.global.size() * 4);
    gpu_write(g, pixels, views.global.data(), views.global.size() * 4);
    std::vector<float> got(n * c), first;
    std::vector<double> ms;
    for (int run = 0; run < 7; run++) {
        gbuf feat = enc_sam_run(sam, pixels, 1024, 1, err);
        CHECK(feat.id != 0);
        gbuf out = enc_clip_run(clip, feat, 256, 1, err);
        CHECK(out.id != 0);
        gpu_read(g, out, got.data(), got.size() * 4);
        ms.push_back(gpu_last_ms(g));
        if (run == 0) first = got;
        else CHECK(memcmp(first.data(), got.data(), got.size() * 4) == 0);
    }
    const op_diff d = op_compare(got.data(), want.as<float>(), got.size());
    std::sort(ms.begin() + 1, ms.end());
    check_fingerprint("projector output", fnv1a(got.data(), got.size() * 4), gpu_arch(g),
                      { { "metal Apple M3 Max", 0x1831cd5a91bc3c00ull }, { "cuda sm_89", 0x9bf86070398ef8b3ull }, { "cuda sm_121", 0x79fdf76771f5ce32ull }, { "cuda sm_61", 0x0a20123c6fd7fbe4ull } });
    printf("file -> projector output: rel L2 %.2e, max abs %.2e against the HF fp32 dump (gate 3e-4)\n", d.rel, d.max_abs);
    printf("encode, one command buffer: first run %.1f ms, warm median %.1f ms, min %.1f ms\n", ms[0], ms[1 + (ms.size() - 1) / 2], ms[1]);
    CHECK(d.rel <= 3e-4);
    enc_clip_free(clip);
    enc_sam_free(sam);
    return test_result("gpu_encode");
}
