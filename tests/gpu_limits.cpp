// What bounds a run: a long output after a short prompt, GPU memory at every allocation of a page, and files the
// engine cannot run
#include "backend.h"
#include "dec.h"
#include "engine.h"
#include "image.h"
#include "plan.h"
#include "test.h"

#include <climits>
#include <unistd.h>

using namespace eng;

namespace {

std::vector<int32_t> steps(decoder * d, uint32_t n_prompt, int n) {
    prompt_plan plan;
    for (uint32_t i = 0; i < n_prompt; i++) {
        plan.ids.push_back(i ? 1000 + (int32_t) i : 0);
        plan.slots.push_back({ SLOT_TOKEN, plan.ids.back() });
    }
    std::string err;
    CHECK(dec_prefill(d, plan, {}, {}, err));
    std::vector<int32_t> ids;
    for (int i = 0; i < n; i++) ids.push_back(dec_next(d, nullptr, 0));
    return ids;
}

ocr_params params(engine * e, const char * mode) {
    ocr_params p = engine_defaults(e);
    std::string err;
    CHECK(engine_mode(e, mode, p, err));
    p.max_new_tokens = 4;   // the buffers are there by then
    return p;
}

// Every allocation of a page fails once, from the second page on those of the set-up too, since a failure releases
// what it finds: an error each time, until the page is read as by an engine without failures.
void out_of_memory(engine * e, const char * name, const char * mode, const std::vector<image_u8> & pages, const std::vector<int32_t> & want) {
    const ocr_params p = params(e, mode);
    std::string err;
    ocr_result r;
    int n = 1, wrong = 0;
    for (;; n++) {
        gpu_fail_in = n;
        err.clear();
        const bool ok = engine_ocr_pages(e, pages, p, r, err), hit = gpu_fail_in == 0;
        gpu_fail_in = 0;
        if (!hit) { CHECK(ok); break; }
        if (ok || err.find("memory") == std::string::npos) wrong++;
    }
    CHECK_EQ(wrong, 0);
    CHECK(n > 1 && r.ids == want);
    printf("%-10s %zu pages %-5s %d allocations failed in turn\n", name, pages.size(), mode, n - 1);
}

struct gguf_out {
    std::string b;
    template <typename T> void put(T v) { b.append((const char *) &v, sizeof v); }
    void str(const std::string & s) { put((uint64_t) s.size()); b += s; }
    void head(uint64_t n_tensors, uint64_t n_kv) { b = "GGUF"; put((uint32_t) 3); put(n_tensors); put(n_kv); }
    void num(const std::string & key, uint32_t v) { str(key); put((uint32_t) GGUF_U32); put(v); }
    void tensor(const std::string & name, std::vector<uint64_t> dims, uint32_t type, uint64_t offset) {
        str(name); put((uint32_t) dims.size()); for (uint64_t d : dims) put(d); put(type); put(offset);
    }
    bool open(gguf_file & f, size_t data_bytes, std::string & err) {
        const std::string path = "/tmp/ocr-engine-test-limits-" + std::to_string(getpid()) + ".gguf";
        FILE * o = fopen(path.c_str(), "wb");
        if (!o) return false;
        fwrite(b.data(), 1, b.size(), o);
        fclose(o);
        const bool ok = truncate(path.c_str(), (off_t) ((b.size() + 31) / 32 * 32 + data_bytes)) == 0 && f.open(path, err);
        remove(path.c_str());
        return ok;
    }
};

void files(gpu * g) {
    std::string err;
    {   // a type the engine does not read (2, Q4_0) at the end of a file, in front of nothing a copy could take
        gguf_out o;
        o.head(2, 0);
        o.tensor("a", { 64, 2 }, TENSOR_Q8_0, 0);
        o.tensor("b", { 1ull << 34 }, 2, 160);
        gguf_file f;
        CHECK(o.open(f, 256, err));
        const gbuf b = gpu_map(g, f, err);
        CHECK(b.id != 0);
        gpu_free(g, b);
    }
    {   // a row wider than the pieces CUDA packs a tensor in
        gguf_out o;
        o.head(1, 0);
        o.tensor("a", { 1ull << 26 }, TENSOR_Q8_0, 0);
        gguf_file f;
        CHECK(o.open(f, (1ull << 26) / 32 * 34, err));
        const gbuf b = gpu_map(g, f, err);
        CHECK(b.id != 0);
        gpu_free(g, b);
    }
    // the models' shape, and others the kernels are not written for
    const struct { const char * key; uint32_t v; } other[] = { { "", 0 }, { "embedding_length", 2560 }, { "attention.head_count", 20 },
        { "feed_forward_length", 6912 }, { "expert_feed_forward_length", 1024 }, { "expert_shared_count", 1 } };
    for (const auto & x : other) {
        std::vector<std::pair<std::string, uint32_t>> kv = { { "block_count", 12 }, { "embedding_length", 1280 }, { "attention.head_count", 10 }, { "vocab_size", 129280 },
            { "expert_count", 64 }, { "expert_used_count", 6 }, { "leading_dense_block_count", 1 }, { "feed_forward_length", 6848 }, { "expert_feed_forward_length", 896 },
            { "expert_shared_count", 2 } };
        gguf_out o;
        o.head(0, kv.size() + 2);
        o.str("general.architecture"); o.put((uint32_t) GGUF_STR); o.str("m");
        o.str("m.attention.layer_norm_rms_epsilon"); o.put((uint32_t) GGUF_F32); o.put(1e-6f);
        for (const auto & [k, v] : kv) o.num("m." + k, k == x.key ? x.v : v);
        gguf_file f;
        CHECK(o.open(f, 32, err));
        err.clear();
        CHECK(dec_open(g, f, {}, f, {}, 64, false, err) == nullptr);
        CHECK(err.find(*x.key ? "shape" : "tensor") != std::string::npos);
    }
}

} // namespace

int main(int argc, char ** argv) {
    const std::string models = test_arg(argc, argv, 1), eval = test_arg(argc, argv, 2) + "/image/eval/";
    std::string err;
    image_u8 page, grid;
    CHECK(image_load(eval + "test-1-positive.png", page, err) && image_load(eval + "test-multi-grid.jpg", grid, err));

    const struct { const char * name, * lm, * mm; } sets[] = {
        { "v1", "deepseek-ai/deepseek-ocr-bf16.gguf", "deepseek-ai/mmproj-deepseek-ocr-bf16.gguf" },
        { "v2", "deepseek-ai/deepseek-ocr-2-bf16.gguf", "deepseek-ai/mmproj-deepseek-ocr-2-bf16.gguf" },
        { "unlimited", "baidu/unlimited-ocr-bf16.gguf", "baidu/mmproj-unlimited-ocr-bf16.gguf" },
        { "unlimited2", "baidu/unlimited-ocr-2-bf16.gguf", "baidu/mmproj-unlimited-ocr-2-bf16.gguf" },
    };
    for (const auto & s : sets) {
        const std::string name = s.name;
        struct run { const char * mode; std::vector<image_u8> pages; std::vector<int32_t> want; };
        std::vector<run> runs = { { "auto", { page }, {} } };
        if (name == "v1") runs.push_back({ "tiny", { page }, {} });
        if (name == "unlimited") runs.push_back({ "auto", std::vector<image_u8>(30, grid), {} });   // more than the cache of the open holds
        if (name == "unlimited2") runs.push_back({ "auto", { page, grid }, {} });
        const auto open = [&] {
            engine * e = engine_open(models + "/" + s.lm, models + "/" + s.mm, 0, err);
            CHECK(e != nullptr);
            if (!e) fprintf(stderr, "%s\n", err.c_str());
            return e;
        };
        engine * e = open();
        if (!e) continue;
        for (run & r : runs) {
            ocr_result o;
            CHECK(engine_ocr_pages(e, r.pages, params(e, r.mode), o, err));
            r.want = o.ids;
        }
        if (name == "v1") {
            files(engine_gpu(e));
            // two positions leave the smallest scores buffer; the same steps again after a prompt that left a large one
            steps(engine_decoder(e), 400, 1);
            const std::vector<int32_t> large = steps(engine_decoder(e), 2, 200);
            engine_close(e);
            if (!(e = open())) continue;
            CHECK(steps(engine_decoder(e), 2, 200) == large);
            // Tiny cannot be set up, nor can the views of before
            ocr_result r;
            gpu_fail_in = 1;
            CHECK(!engine_ocr(e, page, params(e, "tiny"), r, err));
            CHECK(engine_ocr(e, page, params(e, "auto"), r, err) && r.ids == runs[0].want);
            gpu_fail_in = INT_MIN;
            CHECK(!engine_ocr(e, page, params(e, "tiny"), r, err));
            CHECK(!engine_ocr(e, page, params(e, "auto"), r, err));
            gpu_fail_in = 0;
            CHECK(engine_ocr(e, page, params(e, "auto"), r, err) && r.ids == runs[0].want);
        }
        engine_close(e);
        if (!(e = open())) continue;
        for (const run & r : runs) out_of_memory(e, s.name, r.mode, r.pages, r.want);
        engine_close(e);
    }
    engine * e = engine_open(models + "/" + sets[0].lm, models + "/" + sets[0].mm, 2000000000, err);
    CHECK(e == nullptr && err.find("memory") != std::string::npos);
    return test_result("gpu_limits");
}
