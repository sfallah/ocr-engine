// The ops of the Qwen2 tower of DeepSeek-OCR-2 that the shared set of backend.h does not cover. A tensor holds the
// sequences of m images one after the other, n rows each: the SAM tokens of an image, then as many queries.
// Attention heads are 64 wide.
#pragma once

#include "backend.h"

namespace eng {

// in place: x[m * n][heads * 64] = rot(x + bias). A row is rotated by its position in its sequence, the pairs
// (j, j + 32) of every head by the angle tab[position][j] holds as (cos, sin); bias is f32
void op_qwen_rope(gpu * g, gbuf x, gweight bias, gbuf tab, uint32_t m, uint32_t n, uint32_t heads);

// y[m * n][heads * 64] = softmax(q k^T / 8) v per image and head, heads merged head-major. q is
// [m * n][heads * 64], k and v are [m * n][kv_heads * 64]: query head h reads key head h / (heads / kv_heads).
// Row i of a sequence sees the keys before max(n / 2, i + 1): the SAM tokens see each other, a query sees them and
// the queries up to itself. n % 16 == 0.
void op_qwen_attn(gpu * g, gbuf q, gbuf k, gbuf v, gbuf y, uint32_t m, uint32_t n, uint32_t heads, uint32_t kv_heads);

// y = silu(gate) * up over [n][c], c % 4 == 0, in place allowed
void op_qwen_swiglu(gpu * g, gbuf gate, gbuf up, gbuf y, uint32_t n, uint32_t c);

} // namespace eng
