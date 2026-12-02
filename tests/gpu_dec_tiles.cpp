// The decoder on tiled pages, fed with the HF image features: prompt embeddings bit-equal to the HF run,
// and greedy decoding gives its token ids.
#include "dec.h"
#include "op_cases.h"
#include "plan.h"
#include "test.h"

using namespace eng;

static gbuf upload_rows(gpu * g, const float * x, size_t n, size_t c) {
    gbuf b = gpu_alloc(g, dec_rows(n) * c * 4);
    gpu_write(g, b, x, n * c * 4);
    return b;
}

int main(int argc, char ** argv) {
    const std::string goldens = test_arg(argc, argv, 2);
    op_env env;
    std::string err;
    if (!env.open(test_arg(argc, argv, 1), goldens, err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
    gpu * g = env.g;
    decoder * d = dec_open(g, env.lm, env.lm_buf, env.mm, env.mm_buf, 2048, false, err);
    CHECK(d != nullptr);
    if (!d) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
    const size_t c = dec_n_embd(d);

    for (const char * name : { "v1-positive-tiles", "v1-grid", "v1-webpage" }) {
        const std::string dir = goldens + "/" + name + "/";
        npy_array ids, crop, global, tiles, embeds, gen;
        CHECK(npy_load(dir + "prompt_token_ids.npy", ids) && npy_load(dir + "images_spatial_crop.npy", crop));
        CHECK(npy_load(dir + "proj_out.npy", global) && npy_load(dir + "tile_proj_out.npy", tiles));
        CHECK(npy_load(dir + "lm_inputs_embeds.npy", embeds) && npy_load(dir + "generated_token_ids.npy", gen));
        if (test_failures) break;
        const int cols = (int) crop.as<int64_t>()[0], rows = (int) crop.as<int64_t>()[1];
        const size_t n = ids.count(), n_image = (size_t) (10 * cols + 1) * 10 * rows + 16 * 17 + 1;
        CHECK_EQ(tiles.count(), (size_t) cols * rows * 100 * c);

        std::vector<int32_t> after;
        for (size_t i = 1 + n_image; i < n; i++) after.push_back((int32_t) ids.as<int64_t>()[i]);
        const view_layout v = { 1024, 640, true, cols, rows };
        prompt_plan plan;
        CHECK(build_prompt((int32_t) ids.as<int64_t>()[0], 128815, {}, after, &v, plan, err));
        bool same = plan.ids.size() == n;
        for (size_t i = 0; same && i < n; i++) same = plan.ids[i] == ids.as<int64_t>()[i];
        CHECK(same);

        const gbuf bg = upload_rows(g, global.as<float>(), 256, c), bt = upload_rows(g, tiles.as<float>(), (size_t) cols * rows * 100, c);
        const gbuf y = gpu_alloc(g, dec_rows(n) * c * 4);
        dec_embed(d, plan, bg, bt, y);
        std::vector<float> got(n * c);
        gpu_read(g, y, got.data(), got.size() * 4);
        CHECK(embeds.count() == got.size() && memcmp(got.data(), embeds.as<float>(), got.size() * 4) == 0);

        CHECK(dec_prefill(d, plan, bg, bt, err));
        size_t n_same = 0, n_gen = 0;
        for (; n_gen < gen.count() + 8; n_gen++) {
            const int32_t id = dec_next(d, nullptr, 0);
            if (n_gen < gen.count() && id == gen.as<int64_t>()[n_gen]) n_same++;
            if (id == 1 || id < 0) { n_gen++; break; }
        }
        printf("%-18s grid %d x %d, prompt %zu: embeddings bit-equal %s, generated %zu, equal to HF %zu of %zu\n", name, cols, rows, n,
               test_failures ? "no" : "yes", n_gen, n_same, gen.count());
        CHECK(n_gen == gen.count() && n_same == gen.count());
        gpu_free(g, bg); gpu_free(g, bt); gpu_free(g, y);
    }
    dec_close(d);
    return test_result("gpu_dec_tiles");
}
