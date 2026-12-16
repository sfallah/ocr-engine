// Every quantized language model as the loader sees it: the type, shape and padding of each matrix. The files are our
// quantizer's (tools/make_quant_files.sh); those of llama-quantize are read where they exist.
#include "quant.h"
#include "test.h"

#include <set>
#include <unistd.h>

using namespace eng;

static void check_file(const std::string & path, std::set<uint32_t> want) {
    gguf_file f;
    std::string err;
    CHECK(f.open(path, err));
    if (!err.empty()) { fprintf(stderr, "%s\n", err.c_str()); return; }
    std::set<uint32_t> types;
    int n = 0;
    for (const auto & [name, t] : f.tensors()) {
        if (t.type == TENSOR_F32 || name.find("dash_") != std::string::npos) continue;
        const bool down = name.find("ffn_down") != std::string::npos, ffn = name.find("ffn_") != std::string::npos, exps = name.find("_exps") != std::string::npos;
        const uint64_t ff = exps ? 896 : name.find("_shexp") != std::string::npos ? 1792 : 6848;
        const uint64_t n_out = name == "token_embd.weight" || name == "output.weight" ? t.dims[1] : ffn && !down ? ff : 1280;
        if (!is_weight_matrix(t, down ? ff : 1280, n_out, exps ? 64 : 1, err)) { fprintf(stderr, "%s: %s %s\n", path.c_str(), name.c_str(), err.c_str()); CHECK(false); }
        const uint64_t n_in = down ? ff : 1280, width = t.dims[0];
        if (width != n_in) {   // the loader looks at two rows
            const quant_format q = quant_format_of(t.type);
            const size_t row = width / q.n * q.bytes;
            std::vector<float> y(q.n);
            bool zero = true;
            for (uint64_t r = 0; r < t.count() / width; r++) {
                dequantize_row(t.type, t.data + (r + 1) * row - q.bytes, y.data(), q.n);
                for (size_t i = n_in % q.n; i < q.n; i++) zero &= y[i] == 0;
            }
            CHECK(zero);
        }
        types.insert(t.type);
        n++;
    }
    CHECK_EQ(n, 2 + 12 * 4 + 3 + 11 * 6);
    CHECK(types == want);
}

// q4m: the type of each matrix
static void check_mix(const std::string & path) {
    gguf_file f;
    std::string err;
    CHECK(f.open(path, err));
    for (const auto & [name, t] : f.tensors()) {
        if (t.type == TENSOR_F32 || name.find("dash_") != std::string::npos) continue;
        const bool exps = name.find("_exps") != std::string::npos;
        const uint32_t want = name.find("ffn_down_exps") != std::string::npos ? TENSOR_Q5_K : exps || name == "token_embd.weight" ? TENSOR_Q4_K : TENSOR_Q6_K;
        CHECK_EQ(t.type, want);
    }
}

int main(int argc, char ** argv) {
    const std::string dir = test_arg(argc, argv, 1);
    for (const char * m : { "/baidu/unlimited-ocr", "/deepseek-ai/deepseek-ocr", "/deepseek-ai/deepseek-ocr-2", "/baidu/unlimited-ocr-2" }) {
        check_file(dir + m + "-q8.gguf", { TENSOR_Q8_0 });
        check_file(dir + m + "-q6.gguf", { TENSOR_Q6_K });
        check_file(dir + m + "-q5.gguf", { TENSOR_Q5_K });
        check_file(dir + m + "-q4.gguf", { TENSOR_Q4_K });
        check_file(dir + m + "-q4m.gguf", { TENSOR_Q4_K, TENSOR_Q5_K, TENSOR_Q6_K });
        check_mix(dir + m + "-q4m.gguf");
        const std::string theirs = dir + m;
        if (access((theirs + "-q8_0.gguf").c_str(), R_OK) == 0) check_file(theirs + "-q8_0.gguf", { TENSOR_Q8_0 });
        if (access((theirs + "-Q4_K_M.gguf").c_str(), R_OK) == 0) check_file(theirs + "-Q4_K_M.gguf", { TENSOR_Q4_K, TENSOR_Q5_0, TENSOR_Q6_K, TENSOR_Q8_0 });
        if (access((theirs + "-Q5_K_M.gguf").c_str(), R_OK) == 0) check_file(theirs + "-Q5_K_M.gguf", { TENSOR_Q5_K, TENSOR_Q5_1, TENSOR_Q6_K, TENSOR_Q8_0 });
    }
    return test_result("quant_files");
}
