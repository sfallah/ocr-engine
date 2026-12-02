// The ops of the SAM encoder that the shared set of backend.h does not cover. Grids are square and row-major:
// `side` tokens (or pixels) per row and column; a tensor holds the grids of `m` images one after the other.
// Attention heads are 64 wide.
#pragma once

#include "backend.h"

namespace eng {

// The patch rows of a convolution: y[m * so * so][c * k * k], so = (side + 2 pad - k) / stride + 1, zero outside
// the image, the columns in the order (channel, ky, kx) of a stored weight [out][c][k][k].
// x is [m * side * side][c], or [m][c][side][side] with chw.
void op_conv_patches(gpu * g, gbuf x, gbuf y, uint32_t m, uint32_t c, uint32_t side, uint32_t k, uint32_t stride, uint32_t pad, bool chw);

// y[m * nw * nw][win * win][c]: x[m * side * side][c] cut into windows, nw = ceil(side / win) per row, zero where
// a window overhangs its grid; c % 4 == 0
void op_window_partition(gpu * g, gbuf x, gbuf y, uint32_t m, uint32_t side, uint32_t win, uint32_t c);

// the inverse, with the bias and the residual of the branch: y[m * side * side][c] = r + (unpartition(x) + bias)
void op_window_unpartition_add(gpu * g, gbuf x, gweight bias, gbuf r, gbuf y, uint32_t m, uint32_t side, uint32_t win, uint32_t c);

// x[n_win * n][3 * heads * 64] + bias, the last axis (q | k | v) each head-major -> q, k, v [n_win][heads][n][64]
void op_sam_qkv_split(gpu * g, gbuf x, gweight bias, gbuf q, gbuf k, gbuf v, uint32_t n_win, uint32_t n, uint32_t heads);

// The decomposed relative position terms of windows of side x side tokens, from q as split and the f32 tables
// [2 side - 1][64]: rel_h[n_win][heads][side * side][side] at (query, key row kh) = q . tab_h[qh - kh + side - 1],
// rel_w the same over the columns. 5 <= side <= 64.
void op_sam_rel_pos(gpu * g, gbuf q, gweight tab_h, gweight tab_w, gbuf rel_h, gbuf rel_w, uint32_t n_win, uint32_t side, uint32_t heads);

// y[n_win * side * side][heads * 64] = softmax(q k^T * scale + rel_h[key row] + rel_w[key column]) v per window and
// head, heads merged head-major; row_max is scratch [n_win * heads * side * side]. side >= 4.
void op_sam_attn(gpu * g, gbuf q, gbuf k, gbuf v, gbuf rel_h, gbuf rel_w, gbuf row_max, gbuf y, uint32_t n_win, uint32_t side, uint32_t heads, float scale);

} // namespace eng
