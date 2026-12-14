// Rows of 256 weights for the quantizer, the same on every machine (integer generator, exact scaling): what the
// recorded hashes of test_quant and tools/check_quant_ref.sh both run on.
#pragma once

#include <cstdint>
#include <cstring>
#include <vector>

static inline std::vector<float> quant_rows(size_t rows) {
    std::vector<float> x(rows * 256);
    uint64_t s = 1;
    auto next = [&] { s = s * 6364136223846793005ull + 1442695040888963407ull; return (uint32_t) (s >> 33); };
    for (size_t r = 0; r < rows; r++) {
        const uint32_t kind = r % 8;
        for (size_t i = 0; i < 256; i++) {
            float v = 0;
            for (int k = 0; k < 4; k++) v += (float) (next() & 0xffff) - 32767.5f;   // close to normal
            v *= 0x1p-20f;
            if (kind == 1 && next() % 64 == 0) v *= 32;             // outliers
            if (kind == 2 && i / 32 % 3 == 0) v = 0;                // zero groups
            if (kind == 3 && i >= 128 + 64) v = 0;                  // a padded row
            if (kind == 4) v = v < 0 ? -v : v;                      // one sign
            if (kind == 5) v *= i / 16 % 2 ? 0x1p-12f : 1;          // groups of very different size
            if (kind == 6) v *= 0x1p-16f;                           // scales that are subnormal as f16
            if (kind == 7 && r % 16 == 7) v = i < 16 ? 0.25f : 0;   // constant and zero
            uint32_t u;
            memcpy(&u, &v, 4);
            u &= 0xffff0000u;                                       // a bf16 value
            memcpy(&x[r * 256 + i], &u, 4);
        }
    }
    return x;
}
