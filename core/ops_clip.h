// The ops of the CLIP tower and the projector that the shared set of backend.h does not cover.
#pragma once

#include "backend.h"

namespace eng {

// Tensors hold m images: packed, [m * n], or every image padded to whole tiles of 8 rows, [m][rows8(n)].

// y[m][rows8(1 + n)][c]: row 0 of an image = class + pos[0], row 1 + i = its x[i] + pos[1 + i]; x is [m * n][c],
// class and pos are f32, c % 4 == 0
void op_clip_embed(gpu * g, gbuf x, gweight class_embd, gweight pos, gbuf y, uint32_t m, uint32_t n, uint32_t c);

// y[m][rows8(n)][heads * 64] = softmax(q k^T / 8) v per image and head, no mask; qkv[m][rows8(n)][3 * heads * 64]
// is (q | k | v), each head-major. The keys are the n rows of the image: what the padding rows of qkv hold does
// not reach the n rows of y.
void op_clip_attn(gpu * g, gbuf qkv, gbuf y, uint32_t m, uint32_t n, uint32_t heads);

// y[m * n][ca + cb] = (a | b): row i of image j is row j * stride + i of a and row j * n + i of b;
// ca % 4 == 0, cb % 4 == 0
void op_clip_concat(gpu * g, gbuf a, gbuf b, gbuf y, uint32_t m, uint32_t n, uint32_t stride, uint32_t ca, uint32_t cb);

} // namespace eng
