// Block-quantized weights: the GGUF formats Q8_0, Q6_K, Q5_K and Q4_K, their dequantizer and the quantizer. Q5_0 and
// Q5_1 are read only: llama.cpp's Q4_K_M and Q5_K_M files have them where 256 does not divide a row.
// Within a group of 32 weights (Q6_K: 16) a weight is scale * q + offset; Q8_0 and Q6_K have no offset.
#pragma once

#include "gguf.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace eng {

struct quant_format {
    uint32_t n = 0;       // weights of a block; 0: not a block type
    uint32_t bytes = 0;
};
quant_format quant_format_of(uint32_t type);
const char * tensor_type_name(uint32_t type);

// the width a row of n weights is stored with: zero-padded to whole blocks
uint64_t quant_stored_width(uint32_t type, uint64_t n);

// t holds n_mat matrices (the experts of a layer) of n_out rows of n_in weights, as bf16 or in blocks. The rows of a K
// type may be padded with zeros to whole blocks; no kernel reads the padding, so only that of the first and the last
// row is looked at. On failure err says what t is instead.
bool is_weight_matrix(const gguf_tensor & t, uint64_t n_in, uint64_t n_out, uint64_t n_mat, std::string & err);

// A row as a backend that copies 16 bytes at a time wants it: the bodies of its blocks, multiples of 16 bytes, then
// their heads (Q8_0 and Q6_K: d; Q5_0: d, qh; Q5_1: d, m, qh; Q4_K and Q5_K have none), zeros up to 16 bytes.
struct quant_split { uint32_t body, head; };
quant_split quant_split_of(uint32_t type);
size_t quant_packed_bytes(uint32_t type, size_t n);
void   quant_pack_row(uint32_t type, const uint8_t * in, uint8_t * out, size_t n);

// n weights, a multiple of the block; x is finite. The bytes are the same on every machine. Not for Q5_0 and Q5_1.
void quantize_row(uint32_t type, const float * x, uint8_t * out, size_t n);
void dequantize_row(uint32_t type, const uint8_t * in, float * y, size_t n);

} // namespace eng
