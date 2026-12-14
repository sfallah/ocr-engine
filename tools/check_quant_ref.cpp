// Built and run by check_quant_ref.sh: our quantizer and dequantizer against ggml's, byte for byte, on generated rows
// and on every quantizable tensor of the given bf16 files.
#include "gguf.h"
#include "quant.h"
#include "../tests/quant_rows.h"
#include "../tests/test.h"

#include <cstdlib>
#include <algorithm>
#include <cmath>
#include <map>
#include <thread>

extern "C" {
void quantize_row_q8_0_ref(const float *, void *, int64_t);
void quantize_row_q4_K_ref(const float *, void *, int64_t);
void quantize_row_q5_K_ref(const float *, void *, int64_t);
void quantize_row_q6_K_ref(const float *, void *, int64_t);
void dequantize_row_q8_0(const void *, float *, int64_t);
void dequantize_row_q4_K(const void *, float *, int64_t);
void dequantize_row_q5_K(const void *, float *, int64_t);
void dequantize_row_q6_K(const void *, float *, int64_t);
// what else ggml-quants.c refers to and these functions never call
float ggml_table_f32_f16[1 << 16];
void ggml_abort(const char *, int, const char *, ...) { abort(); }
}

using namespace eng;

struct ref { uint32_t type; void (*q)(const float *, void *, int64_t); void (*dq)(const void *, float *, int64_t); };
static const ref refs[] = { { TENSOR_Q8_0, quantize_row_q8_0_ref, dequantize_row_q8_0 }, { TENSOR_Q6_K, quantize_row_q6_K_ref, dequantize_row_q6_K },
                            { TENSOR_Q5_K, quantize_row_q5_K_ref, dequantize_row_q5_K }, { TENSOR_Q4_K, quantize_row_q4_K_ref, dequantize_row_q4_K } };

struct tally { uint64_t blocks = 0, bad_q = 0, bad_dq = 0; double err = 0, sum = 0; };

static void compare(const ref & r, const float * x, size_t n, tally & t) {
    const quant_format f = quant_format_of(r.type);
    const size_t blocks = n / f.n;
    std::vector<uint8_t> a(blocks * f.bytes), b(a.size());
    std::vector<float> ya(n), yb(n);
    quantize_row(r.type, x, a.data(), n);
    r.q(x, b.data(), n);
    dequantize_row(r.type, b.data(), ya.data(), n);
    r.dq(b.data(), yb.data(), n);
    for (size_t i = 0; i < blocks; i++) {
        t.blocks++;
        t.bad_q += memcmp(&a[i * f.bytes], &b[i * f.bytes], f.bytes) != 0;
        t.bad_dq += memcmp(&ya[i * f.n], &yb[i * f.n], f.n * 4) != 0;
    }
    for (size_t i = 0; i < n; i++) { const double e = (double) ya[i] - x[i]; t.err += e * e; t.sum += (double) x[i] * x[i]; }
}

int main(int argc, char ** argv) {
    uint64_t bad = 0;
    for (uint32_t i = 0; i < 1 << 16; i++) {   // the table ggml_init fills
        const uint32_t e = i >> 10 & 31, m = i & 1023;
        const float v = e == 31 ? (m ? NAN : INFINITY) : e ? ldexpf(1024 + m, (int) e - 25) : ldexpf(m, -24);
        ggml_table_f32_f16[i] = i >> 15 ? -v : v;
    }
    const std::vector<float> rows = quant_rows(100000), pinned = quant_rows(4096);
    for (const ref & r : refs) {
        tally t;
        compare(r, rows.data(), rows.size(), t);
        std::vector<uint8_t> b(pinned.size() / quant_format_of(r.type).n * quant_format_of(r.type).bytes);
        r.q(pinned.data(), b.data(), pinned.size());
        printf("generated rows %s: %llu blocks, %llu differ, %llu dequantize differently; ggml's hash for test_quant %016llx\n", tensor_type_name(r.type),
               (unsigned long long) t.blocks, (unsigned long long) t.bad_q, (unsigned long long) t.bad_dq, (unsigned long long) fnv1a(b.data(), b.size()));
        bad += t.bad_q + t.bad_dq;
    }
    for (int a = 1; a < argc; a++) {
        gguf_file f;
        std::string err;
        if (!f.open(argv[a], err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
        printf("%s\n", argv[a]);
        std::map<std::string, tally> total[4];
        for (const auto & it : f.tensors()) {
            const gguf_tensor & t = it.second;
            if (t.type != TENSOR_BF16 || it.first.find("dash_") != std::string::npos) continue;
            const std::string kind = it.first.compare(0, 4, "blk.") == 0 ? it.first.substr(it.first.find('.', 4) + 1) : it.first;
            for (int k = 0; k < 4; k++) {
                const size_t w = t.dims[0], stored = quant_stored_width(refs[k].type, w), n_rows = t.count() / w;
                const size_t n_th = std::max(1u, std::thread::hardware_concurrency());
                std::vector<tally> part(n_th);
                std::vector<std::thread> pool;
                for (size_t th = 0; th < n_th; th++) pool.emplace_back([&, th] {
                    std::vector<float> x(stored, 0.f);
                    for (size_t r = th; r < n_rows; r += n_th) {
                        for (size_t i = 0; i < w; i++) { uint16_t v; memcpy(&v, t.data + (r * w + i) * 2, 2); x[i] = bf16_to_f32(v); }
                        compare(refs[k], x.data(), stored, part[th]);
                    }
                });
                for (auto & th : pool) th.join();
                tally & s = total[k][kind];
                for (const tally & p : part) { s.blocks += p.blocks; s.bad_q += p.bad_q; s.bad_dq += p.bad_dq; s.err += p.err; s.sum += p.sum; }
            }
        }
        for (int k = 0; k < 4; k++) for (const auto & it : total[k]) {
            const tally & s = it.second;
            printf("  %s %-22s %10llu blocks, %llu differ, %llu dequantize differently, rms error / rms weight %.4f\n", tensor_type_name(refs[k].type), it.first.c_str(),
                   (unsigned long long) s.blocks, (unsigned long long) s.bad_q, (unsigned long long) s.bad_dq, sqrt(s.err / s.sum));
            bad += s.bad_q + s.bad_dq;
        }
    }
    printf("%s\n", bad ? "DIFFERENT" : "EQUAL");
    return bad != 0;
}
