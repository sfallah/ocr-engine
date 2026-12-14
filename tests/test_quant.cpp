#include "quant.h"
#include "bin_reader.h"
#include "quant_rows.h"
#include "test.h"

#include <algorithm>
#include <cstring>

using namespace eng;

int main(int argc, char ** argv) {
    // blocks read as gguf-py reads them (dump_quant_goldens.py)
    bin_reader r(test_arg(argc, argv, 2) + "/quant/cases.bin");
    CHECK(r.ok());
    if (!r.ok()) return test_result("quant");
    const int n_types = r.i32();
    CHECK_EQ(n_types, 6);
    for (int k = 0; k < n_types; k++) {
        const uint32_t type = r.i32();
        const int blocks = r.i32(), n = r.i32(), bytes = r.i32();
        CHECK(quant_format_of(type).n == (uint32_t) n && quant_format_of(type).bytes == (uint32_t) bytes);
        const std::vector<uint8_t> in = r.bytes((size_t) blocks * bytes), want = r.bytes((size_t) blocks * n * 4);
        CHECK(in.size() == (size_t) blocks * bytes && want.size() == (size_t) blocks * n * 4 && blocks > 1000);
        std::vector<float> y((size_t) blocks * n);
        dequantize_row(type, in.data(), y.data(), y.size());
        CHECK(memcmp(y.data(), want.data(), want.size()) == 0);

        // a packed row: the bodies, the heads, zeros
        const size_t width = n == 256 ? 1280 : 896, nb = width / n;
        const quant_split s = quant_split_of(type);
        const size_t packed = quant_packed_bytes(type, width), at = type == TENSOR_Q6_K ? s.body : 0;   // of the head in a block
        CHECK(s.body % 16 == 0 && s.body + s.head == (uint32_t) bytes && packed % 16 == 0 && packed <= nb * bytes * 1.03);
        std::vector<uint8_t> p(packed, 0xff), back(nb * bytes);
        quant_pack_row(type, in.data(), p.data(), width);
        for (size_t b = 0; b < nb; b++)
            for (int i = 0; i < bytes; i++) {
                const bool head = (size_t) i >= at && (size_t) i < at + s.head;
                back[b * bytes + i] = head ? p[nb * s.body + b * s.head + i - at] : p[b * s.body + i - (at == 0 ? s.head : 0)];
            }
        CHECK(memcmp(back.data(), in.data(), back.size()) == 0);
        bool zero = true;
        for (size_t i = nb * bytes; i < packed; i++) zero &= p[i] == 0;
        CHECK(zero);
    }
    const int blocks = r.i32();
    const std::vector<uint8_t> x8 = r.bytes((size_t) blocks * 32 * 4), want8 = r.bytes((size_t) blocks * 34);
    CHECK(blocks > 1000 && want8.size() == (size_t) blocks * 34);
    std::vector<float> xf((size_t) blocks * 32);
    memcpy(xf.data(), x8.data(), x8.size());
    std::vector<uint8_t> q8(want8.size());
    quantize_row(TENSOR_Q8_0, xf.data(), q8.data(), xf.size());
    CHECK(q8 == want8);

    // blocks as ggml writes them: the hashes are ggml's own, printed by tools/check_quant_ref.sh
    const std::vector<float> x = quant_rows(4096);
    const struct { uint32_t type; uint64_t hash; } ggml[] = {
        { TENSOR_Q8_0, 0x7c720e31d8076e4cull }, { TENSOR_Q6_K, 0xf94b81f458225d4aull },
        { TENSOR_Q5_K, 0xdac6cc098edcab55ull }, { TENSOR_Q4_K, 0xe3af00cceed58ad1ull } };
    for (const auto & g : ggml) {
        const quant_format f = quant_format_of(g.type);
        std::vector<uint8_t> q(x.size() / f.n * f.bytes);
        quantize_row(g.type, x.data(), q.data(), x.size());
        CHECK_EQ(fnv1a(q.data(), q.size()), g.hash);

        // the zeros that pad a row of 896 and of 6848 weights read back as zero
        for (size_t width : { 896, 6848 }) {
            std::vector<float> row(quant_stored_width(g.type, width), 0.f), y(row.size(), 1.f);
            std::copy(x.begin(), x.begin() + width, row.begin());
            std::vector<uint8_t> b(row.size() / f.n * f.bytes);
            quantize_row(g.type, row.data(), b.data(), row.size());
            dequantize_row(g.type, b.data(), y.data(), y.size());
            bool zero = true;
            for (size_t i = width; i < y.size(); i++) zero &= y[i] == 0;
            CHECK(zero);
        }
    }
    // the shapes a matrix may have in the file
    const auto fits = [](uint32_t type, std::vector<uint64_t> dims, uint64_t n_mat, const std::vector<uint8_t> & data) {
        gguf_tensor t;
        t.type = type; t.dims = dims; t.data = data.data();
        std::string err;
        const bool ok = is_weight_matrix(t, 896, 2, n_mat, err);
        CHECK(ok == err.empty());
        return ok;
    };
    std::vector<uint8_t> z(2 * 3 * 4 * 210);
    CHECK(fits(TENSOR_BF16, { 896, 2 }, 1, z) && fits(TENSOR_Q8_0, { 896, 2 }, 1, z) && fits(TENSOR_Q5_0, { 896, 2, 3 }, 3, z) && fits(TENSOR_Q5_1, { 896, 2 }, 1, z));
    CHECK(fits(TENSOR_Q4_K, { 1024, 2 }, 1, z) && fits(TENSOR_Q5_K, { 1024, 2, 3 }, 3, z) && fits(TENSOR_Q6_K, { 1024, 2 }, 1, z));
    CHECK(!fits(TENSOR_BF16, { 1024, 2 }, 1, z) && !fits(TENSOR_Q8_0, { 1024, 2 }, 1, z) && !fits(TENSOR_Q4_K, { 1280, 2 }, 1, z) && !fits(TENSOR_Q4_K, { 896, 2 }, 1, z));
    CHECK(!fits(TENSOR_F32, { 896, 2 }, 1, z) && !fits(TENSOR_F16, { 896, 2 }, 1, z) && !fits(2, { 896, 2 }, 1, z));
    CHECK(!fits(TENSOR_Q4_K, { 1024, 3 }, 1, z) && !fits(TENSOR_Q4_K, { 1024, 2, 3 }, 1, z) && !fits(TENSOR_Q4_K, { 1024, 2 }, 3, z) && !fits(TENSOR_Q4_K, {}, 1, z));
    // a weight in the padding of the last row: the last group's scale and one of its levels
    z[2 * 4 * 144 - 144] = 0; z[2 * 4 * 144 - 143] = 0x3c; memset(&z[2 * 4 * 144 - 140], 0xff, 12); z[2 * 4 * 144 - 1] = 0x10;
    CHECK(!fits(TENSOR_Q4_K, { 1024, 2 }, 1, z));

    CHECK_EQ(quant_stored_width(TENSOR_Q4_K, 896), (uint64_t) 1024);
    CHECK_EQ(quant_stored_width(TENSOR_Q4_K, 6848), (uint64_t) 6912);
    CHECK_EQ(quant_stored_width(TENSOR_Q8_0, 6848), (uint64_t) 6848);
    CHECK_EQ(quant_stored_width(TENSOR_BF16, 896), (uint64_t) 896);
    CHECK(quant_format_of(TENSOR_BF16).n == 0);
    return test_result("quant");
}
