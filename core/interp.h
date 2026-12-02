// The two modes of PyTorch's F.interpolate the release resizes its position tables with, align_corners=False.
// The release computes them in float32; here they are computed in double and rounded once.
#pragma once

#include <cstddef>

namespace eng {

// mode='bicubic', antialias=True: src [n_in][n_in][c] -> dst [n_out][n_out][c]
void interp_bicubic_aa(const float * src, size_t n_in, size_t n_out, size_t c, float * dst);

// mode='linear' along the rows of a table: src [n_in][c] -> dst [n_out][c]
void interp_linear(const float * src, size_t n_in, size_t n_out, size_t c, float * dst);

} // namespace eng
