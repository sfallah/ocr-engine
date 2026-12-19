#include "gguf.h"
#include "test.h"

using namespace eng;

int main(int argc, char ** argv) {
    const std::string dir = test_arg(argc, argv, 1) + "/deepseek-ai/";
    std::string err;

    gguf_file lm;
    CHECK(lm.open(dir + "deepseek-ocr-bf16.gguf", err));
    if (!err.empty()) { fprintf(stderr, "%s\n", err.c_str()); return 1; }

    std::string_view s;
    CHECK(lm.get_str("general.architecture", s) && s == "deepseek2-ocr");
    CHECK(lm.get_str("tokenizer.ggml.pre", s) && s == "deepseek-v3");
    int64_t v = 0;
    CHECK(lm.get_int("deepseek2-ocr.expert_count", v) && v == 64);
    CHECK(lm.get_int("deepseek2-ocr.block_count", v) && v == 12);
    float eps = 0;
    CHECK(lm.get_f32("deepseek2-ocr.attention.layer_norm_rms_epsilon", eps) && eps > 0.9e-6f && eps < 1.1e-6f);
    std::vector<std::string_view> toks;
    CHECK(lm.get_strs("tokenizer.ggml.tokens", toks));
    CHECK_EQ(toks.size(), (size_t) 129280);
    uint64_t n = 0;
    CHECK(lm.get_arr("tokenizer.ggml.token_type", GGUF_I32, n) != nullptr && n == 129280);
    CHECK(!lm.get_int("no.such.key", v));

    const gguf_tensor * t = lm.tensor("blk.5.ffn_up_exps.weight");
    CHECK(t && t->type == TENSOR_BF16 && t->dims == (std::vector<uint64_t>{ 1280, 896, 64 }));
    t = lm.tensor("blk.5.ffn_gate_inp.weight");
    CHECK(t && t->type == TENSOR_F32 && t->count() == 64 * 1280 && t->offset % 32 == 0);
    CHECK(t && t->data + t->count() * 4 <= lm.base() + lm.size());
    CHECK(lm.tensor("no.such.tensor") == nullptr);
    CHECK_EQ(bf16_to_f32(0x3f80), 1.0f);

    gguf_file mm;
    CHECK(mm.open(dir + "mmproj-deepseek-ocr-bf16.gguf", err));
    CHECK(mm.get_int("clip.vision.sam.block_count", v) && v == 12);
    CHECK_EQ(mm.tensors().size(), (size_t) 476);
    t = mm.tensor("v.sam.blk.2.attn.pos_h.weight");
    CHECK(t && t->dims == (std::vector<uint64_t>{ 64, 127 }));

    gguf_file bad;
    CHECK(!bad.open(dir + "no-such-file.gguf", err));

    // a file with one f32 tensor of 1024 values: whole, cut off, with an alignment of 0, and with other dimensions
    std::vector<uint64_t> read;
    const auto made = [&read](uint32_t align, size_t data_bytes, std::string & err, const std::vector<uint64_t> & dims = { 1024 }, uint32_t type = TENSOR_F32) {
        std::string b = "GGUF";
        const auto put = [&](auto v) { b.append((const char *) &v, sizeof v); };
        const auto put_str = [&](const std::string & s) { put((uint64_t) s.size()); b += s; };
        put((uint32_t) 3); put((uint64_t) 1); put((uint64_t) 1);
        put_str("general.alignment"); put((uint32_t) GGUF_U32); put(align);
        put_str("t"); put((uint32_t) dims.size()); for (uint64_t d : dims) put(d); put(type); put((uint64_t) 0);
        b.resize((b.size() + 31) / 32 * 32 + data_bytes);
        const std::string path = "/tmp/ocr-engine-test-gguf.gguf";
        FILE * f = fopen(path.c_str(), "wb");
        fwrite(b.data(), 1, b.size(), f);
        fclose(f);
        gguf_file g;
        const bool ok = g.open(path, err);
        read = ok ? g.tensor("t")->dims : std::vector<uint64_t>();
        remove(path.c_str());
        return ok;
    };
    CHECK(made(32, 4096, err));
    CHECK(!made(32, 4000, err) && err.find("outside the file") != std::string::npos);
    CHECK(!made(0, 4096, err));
    using dims = std::vector<uint64_t>;
    CHECK(made(32, 4096, err, { 64, 16, 1, 1 }) && read == (dims{ 64, 16 }));   // as llama.cpp v1.2.0 writes a matrix
    CHECK(made(32, 4096, err, { 64, 1, 16, 1 }) && read == (dims{ 64, 1, 16 }));
    CHECK(made(32, 4096, err, { 1024, 1, 1, 1 }) && read == (dims{ 1024 }));
    CHECK(made(32, 4, err, { 1, 1, 1, 1 }) && read == (dims{ 1 }));
    // sizes past 64 bits, rows of no width or of half a block
    CHECK(made(32, 1088, err, { 1024 }, TENSOR_Q8_0));
    CHECK(!made(32, 4096, err, { 1ull << 59, 16 }, TENSOR_Q8_0) && err.find("outside the file") != std::string::npos);
    CHECK(!made(32, 4096, err, { 1ull << 62, 4 }));
    CHECK(!made(32, 4096, err, { 0, 4 }, TENSOR_Q8_0) && !made(32, 4096, err, { 48 }, TENSOR_Q8_0));
    return test_result("gguf");
}
