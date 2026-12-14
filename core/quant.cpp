// The scale searches and block layouts are those of ggml (ggml/src/ggml-quants.c, llama.cpp v1.1.0), arithmetic
// unchanged, which tools/check_quant_ref.sh verifies:
//
// MIT License, Copyright (c) 2023-2026 The ggml authors
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
// documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
// rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
// permit persons to whom the Software is furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in all copies or substantial portions of
// the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
// THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
// TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//
// The results depend on every rounding: CMakeLists.txt builds this file without contraction.
#include "quant.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#ifdef __FAST_MATH__
#error "quant.cpp needs IEEE arithmetic"
#endif

namespace eng {

namespace {

const int K = 256;

struct block_q8_0 { uint16_t d; int8_t q[32]; };
struct block_q5_0 { uint16_t d; uint8_t qh[4]; uint8_t q[16]; };
struct block_q5_1 { uint16_t d, m; uint8_t qh[4]; uint8_t q[16]; };
struct block_q4_k { uint16_t d, dmin; uint8_t scales[12]; uint8_t q[K / 2]; };
struct block_q5_k { uint16_t d, dmin; uint8_t scales[12]; uint8_t qh[K / 8]; uint8_t q[K / 2]; };
struct block_q6_k { uint8_t ql[K / 2]; uint8_t qh[K / 4]; int8_t scales[K / 16]; uint16_t d; };
static_assert(sizeof(block_q5_0) == 22 && sizeof(block_q5_1) == 24 && sizeof(block_q8_0) == 34 && sizeof(block_q4_k) == 144 && sizeof(block_q5_k) == 176 && sizeof(block_q6_k) == 210, "block layout");

float    f32_of(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
uint32_t bits_of(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000) << 16, mag = h & 0x7fff;
    if (mag >= 0x7c00) return f32_of(sign | 0x7f800000 | (mag & 0x3ff) << 13);
    if (mag >= 0x0400) return f32_of(sign | ((mag << 13) + (112u << 23)));
    const float f = (float) mag * 0x1p-24f;
    return sign ? -f : f;
}

// to the nearest, ties to even
uint16_t f32_to_f16(float f) {
    const uint32_t u = bits_of(f), sign = u >> 16 & 0x8000, mag = u & 0x7fffffff;
    if (mag > 0x7f800000) return sign | 0x7e00;
    if (mag >= 0x477ff000) return sign | 0x7c00;
    if (mag < 0x38800000) return sign | (uint16_t) (bits_of(f32_of(mag) + 0.5f) - bits_of(0.5f));   // in steps of 2^-24
    const uint32_t m = mag - (112u << 23), rest = m & 0x1fff;
    return sign | (uint16_t) ((m >> 13) + (rest > 0x1000 || (rest == 0x1000 && (m >> 13 & 1))));
}

int nearest_int(float f) {
    return (int) (bits_of(f + 12582912.f) & 0x007fffff) - 0x00400000;
}

// scale of x ~ scale * q with q in [-nmax, nmax), weighted by x^2; L holds q + nmax
float search_scale(int n, int nmax, const float * x, int8_t * L) {
    float max = 0, amax = 0;
    for (int i = 0; i < n; i++) {
        const float ax = fabsf(x[i]);
        if (ax > amax) { amax = ax; max = x[i]; }
    }
    if (amax < 1e-15f) {
        for (int i = 0; i < n; i++) L[i] = 0;
        return 0.f;
    }
    auto level = [&](float iscale, int i) { return std::max(-nmax, std::min(nmax - 1, nearest_int(iscale * x[i]))); };
    float iscale = -nmax / max;
    float sumlx = 0, suml2 = 0;
    for (int i = 0; i < n; i++) {
        const int l = level(iscale, i);
        L[i] = l + nmax;
        const float w = x[i] * x[i];
        sumlx += w * x[i] * l;
        suml2 += w * l * l;
    }
    float scale = suml2 ? sumlx / suml2 : 0.0f;
    float best = scale * sumlx;
    for (int is = -9; is <= 9; is++) {
        if (is == 0) continue;
        iscale = -(nmax + 0.1f * is) / max;
        sumlx = suml2 = 0;
        for (int i = 0; i < n; i++) {
            const int l = level(iscale, i);
            const float w = x[i] * x[i];
            sumlx += w * x[i] * l;
            suml2 += w * l * l;
        }
        if (suml2 > 0 && sumlx * sumlx > best * suml2) {
            for (int i = 0; i < n; i++) L[i] = nmax + level(iscale, i);
            scale = sumlx / suml2;
            best = scale * sumlx;
        }
    }
    return scale;
}

// scale and minimum of 32 weights, x ~ scale * L - neg_min with L in [0, nmax]
float search_scale_min(int nmax, const float * x, const float * weights, uint8_t * L, float & neg_min, float rmin, float rdelta, int nstep) {
    const int n = 32;
    uint8_t Laux[n];
    float min = x[0], max = x[0];
    float sum_w = weights[0], sum_x = sum_w * x[0];
    for (int i = 1; i < n; i++) {
        if (x[i] < min) min = x[i];
        if (x[i] > max) max = x[i];
        const float w = weights[i];
        sum_w += w;
        sum_x += w * x[i];
    }
    if (min > 0) min = 0;
    if (max == min) {
        for (int i = 0; i < n; i++) L[i] = 0;
        neg_min = -min;
        return 0.f;
    }
    float iscale = nmax / (max - min);
    float scale = 1 / iscale;
    float best_error = 0;
    for (int i = 0; i < n; i++) {
        L[i] = std::max(0, std::min(nmax, nearest_int(iscale * (x[i] - min))));
        float diff = scale * L[i] + min - x[i];
        diff = diff * diff;
        best_error += weights[i] * diff;
    }
    for (int is = 0; is <= nstep; is++) {
        iscale = (rmin + rdelta * is + nmax) / (max - min);
        float sum_l = 0, sum_l2 = 0, sum_xl = 0;
        for (int i = 0; i < n; i++) {
            const int l = std::max(0, std::min(nmax, nearest_int(iscale * (x[i] - min))));
            Laux[i] = l;
            const float w = weights[i];
            sum_l += w * l;
            sum_l2 += w * l * l;
            sum_xl += w * l * x[i];
        }
        const float D = sum_w * sum_l2 - sum_l * sum_l;
        if (!(D > 0)) continue;
        float this_scale = (sum_w * sum_xl - sum_x * sum_l) / D;
        float this_min   = (sum_l2 * sum_x - sum_l * sum_xl) / D;
        if (this_min > 0) {
            this_min = 0;
            this_scale = sum_xl / sum_l2;
        }
        float cur_error = 0;
        for (int i = 0; i < n; i++) {
            float diff = this_scale * Laux[i] + this_min - x[i];
            diff = diff * diff;
            cur_error += weights[i] * diff;
        }
        if (cur_error < best_error) {
            memcpy(L, Laux, n);
            best_error = cur_error;
            scale = this_scale;
            min = this_min;
        }
    }
    neg_min = -min;
    return scale;
}

// the 6-bit scale and minimum of group j: groups 0..3 hold theirs whole, and in their top bits those of 4..7
void unpack_scale_min(int j, const uint8_t * s, int & scale, int & min) {
    if (j < 4) {
        scale = s[j] & 63;
        min = s[j + 4] & 63;
    } else {
        scale = (s[j + 4] & 0xF) | (s[j - 4] >> 6) << 4;
        min = (s[j + 4] >> 4) | (s[j] >> 6) << 4;
    }
}

// what Q4_K and Q5_K share: the scales of a block and its 256 levels
template <typename block>
void quantize_groups(const float * x, block & b, uint8_t * L, int nmax, float rmin, int nstep) {
    float mins[8], scales[8], weights[32];
    float max_scale = 0, max_min = 0;
    for (int j = 0; j < 8; j++) {
        const float * g = x + 32 * j;
        float sum_x2 = 0;
        for (int l = 0; l < 32; l++) sum_x2 += g[l] * g[l];
        const float av_x = sqrtf(sum_x2 / 32);
        for (int l = 0; l < 32; l++) weights[l] = av_x + fabsf(g[l]);
        scales[j] = search_scale_min(nmax, g, weights, L + 32 * j, mins[j], rmin, 0.1f, nstep);
        if (scales[j] > max_scale) max_scale = scales[j];
        if (mins[j] > max_min) max_min = mins[j];
    }
    const float inv_scale = max_scale > 0 ? 63.f / max_scale : 0.f;
    const float inv_min   = max_min   > 0 ? 63.f / max_min   : 0.f;
    for (int j = 0; j < 8; j++) {
        const uint8_t ls = std::min<uint8_t>(63, nearest_int(inv_scale * scales[j]));
        const uint8_t lm = std::min<uint8_t>(63, nearest_int(inv_min * mins[j]));
        if (j < 4) {
            b.scales[j] = ls;
            b.scales[j + 4] = lm;
        } else {
            b.scales[j + 4] = (ls & 0xF) | (lm & 0xF) << 4;
            b.scales[j - 4] |= (ls >> 4) << 6;
            b.scales[j] |= (lm >> 4) << 6;
        }
    }
    b.d = f32_to_f16(max_scale / 63.f);
    b.dmin = f32_to_f16(max_min / 63.f);
    for (int j = 0; j < 8; j++) {
        int sc, m;
        unpack_scale_min(j, b.scales, sc, m);
        const float d = f16_to_f32(b.d) * sc;
        if (!d) continue;
        const float dm = f16_to_f32(b.dmin) * m;
        for (int i = 0; i < 32; i++) L[32 * j + i] = std::max(0, std::min(nmax, nearest_int((x[32 * j + i] + dm) / d)));
    }
}

void quantize(const float * x, block_q8_0 & b) {
    float amax = 0;
    for (int j = 0; j < 32; j++) amax = std::max(amax, fabsf(x[j]));
    const float d = amax / 127;
    float id = d ? 1.0f / d : 0.0f;
    if (std::isinf(id)) id = 0;    // d is 0 as f16
    b.d = f32_to_f16(d);
    for (int j = 0; j < 32; j++) b.q[j] = (int8_t) roundf(x[j] * id);
}

void quantize(const float * x, block_q4_k & b) {
    uint8_t L[K];
    quantize_groups(x, b, L, 15, -1.f, 20);
    for (int j = 0; j < K; j += 64)
        for (int l = 0; l < 32; l++) b.q[j / 2 + l] = L[j + l] | L[j + l + 32] << 4;
}

void quantize(const float * x, block_q5_k & b) {
    uint8_t L[K];
    quantize_groups(x, b, L, 31, -0.5f, 15);
    memset(b.qh, 0, sizeof(b.qh));
    for (int s = 0; s < 4; s++)
        for (int l = 0; l < 32; l++) {
            const int l1 = L[64 * s + l], l2 = L[64 * s + l + 32];
            b.q[32 * s + l] = (l1 & 0xF) | (l2 & 0xF) << 4;
            b.qh[l] |= (l1 >> 4 | (l2 >> 4) << 1) << 2 * s;
        }
}

void quantize(const float * x, block_q6_k & b) {
    int8_t L[K];
    float scales[16];
    float max_scale = 0, max_abs_scale = 0;
    for (int j = 0; j < 16; j++) {
        scales[j] = search_scale(16, 32, x + 16 * j, L + 16 * j);
        if (fabsf(scales[j]) > max_abs_scale) { max_abs_scale = fabsf(scales[j]); max_scale = scales[j]; }
    }
    if (max_abs_scale < 1e-15f) { memset((void *) &b, 0, sizeof(b)); return; }
    const float iscale = -128.f / max_scale;
    b.d = f32_to_f16(1 / iscale);
    for (int j = 0; j < 16; j++) b.scales[j] = std::min(127, nearest_int(iscale * scales[j]));
    for (int j = 0; j < 16; j++) {
        const float d = f16_to_f32(b.d) * b.scales[j];
        if (!d) continue;
        for (int i = 0; i < 16; i++) L[16 * j + i] = std::max(-32, std::min(31, nearest_int(x[16 * j + i] / d))) + 32;
    }
    for (int h = 0; h < 2; h++)
        for (int l = 0; l < 32; l++) {
            const int8_t * q = L + 128 * h + l;
            b.ql[64 * h + l]      = (q[0]  & 0xF) | (q[64] & 0xF) << 4;
            b.ql[64 * h + l + 32] = (q[32] & 0xF) | (q[96] & 0xF) << 4;
            b.qh[32 * h + l] = q[0] >> 4 | (q[32] >> 4) << 2 | (q[64] >> 4) << 4 | (q[96] >> 4) << 6;
        }
}

void dequantize(const block_q8_0 & b, float * y) {
    const float d = f16_to_f32(b.d);
    for (int j = 0; j < 32; j++) y[j] = d * b.q[j];
}

template <typename block> int level_q5(const block & b, int j) { return (b.q[j % 16] >> 4 * (j / 16) & 0xF) | (b.qh[j / 8] >> j % 8 & 1) << 4; }

void dequantize(const block_q5_0 & b, float * y) {
    const float d = f16_to_f32(b.d);
    for (int j = 0; j < 32; j++) y[j] = d * (level_q5(b, j) - 16);
}

void dequantize(const block_q5_1 & b, float * y) {
    const float d = f16_to_f32(b.d), m = f16_to_f32(b.m);
    for (int j = 0; j < 32; j++) y[j] = d * level_q5(b, j) + m;
}

template <typename block, typename level>
void dequantize_groups(const block & b, float * y, level q) {
    for (int j = 0; j < 8; j++) {
        int sc, m;
        unpack_scale_min(j, b.scales, sc, m);
        const float d = f16_to_f32(b.d) * sc, dm = f16_to_f32(b.dmin) * m;
        for (int i = 0; i < 32; i++) y[32 * j + i] = d * q(j, i) - dm;
    }
}

void dequantize(const block_q4_k & b, float * y) {
    dequantize_groups(b, y, [&](int j, int i) { return b.q[32 * (j / 2) + i] >> 4 * (j & 1) & 0xF; });
}

void dequantize(const block_q5_k & b, float * y) {
    dequantize_groups(b, y, [&](int j, int i) { return (b.q[32 * (j / 2) + i] >> 4 * (j & 1) & 0xF) | (b.qh[i] >> j & 1) << 4; });
}

void dequantize(const block_q6_k & b, float * y) {
    for (int i = 0; i < K; i++) {
        const int h = i / 128, g = i / 32 % 4, l = i % 32;
        const int lo = b.ql[64 * h + 32 * (g & 1) + l] >> 4 * (g >> 1) & 0xF, hi = b.qh[32 * h + l] >> 2 * g & 3;
        y[i] = f16_to_f32(b.d) * b.scales[i / 16] * ((lo | hi << 4) - 32);
    }
}

template <typename block> void quantize_blocks(const float * x, uint8_t * out, size_t n, size_t per) {
    for (size_t i = 0; i < n / per; i++) {
        block b;
        quantize(x + i * per, b);
        memcpy(out + i * sizeof(b), &b, sizeof(b));
    }
}

template <typename block> void dequantize_blocks(const uint8_t * in, float * y, size_t n, size_t per) {
    for (size_t i = 0; i < n / per; i++) {
        block b;
        memcpy(&b, in + i * sizeof(b), sizeof(b));
        dequantize(b, y + i * per);
    }
}

} // namespace

quant_format quant_format_of(uint32_t type) {
    switch (type) {
        case TENSOR_Q8_0: return { 32, sizeof(block_q8_0) };
        case TENSOR_Q5_0: return { 32, sizeof(block_q5_0) };
        case TENSOR_Q5_1: return { 32, sizeof(block_q5_1) };
        case TENSOR_Q4_K: return { K, sizeof(block_q4_k) };
        case TENSOR_Q5_K: return { K, sizeof(block_q5_k) };
        case TENSOR_Q6_K: return { K, sizeof(block_q6_k) };
        default: return {};
    }
}

const char * tensor_type_name(uint32_t type) {
    switch (type) {
        case TENSOR_F32:  return "F32";
        case TENSOR_F16:  return "F16";
        case TENSOR_BF16: return "BF16";
        case TENSOR_Q8_0: return "Q8_0";
        case TENSOR_Q5_0: return "Q5_0";
        case TENSOR_Q5_1: return "Q5_1";
        case TENSOR_Q4_K: return "Q4_K";
        case TENSOR_Q5_K: return "Q5_K";
        case TENSOR_Q6_K: return "Q6_K";
        default: return "unknown";
    }
}

uint64_t quant_stored_width(uint32_t type, uint64_t n) {
    const uint64_t per = quant_format_of(type).n;
    return per ? (n + per - 1) / per * per : n;
}

bool is_weight_matrix(const gguf_tensor & t, uint64_t n_in, uint64_t n_out, uint64_t n_mat, std::string & err) {
    const quant_format f = quant_format_of(t.type);
    if (!f.n && t.type != TENSOR_BF16) { err = std::string("is ") + tensor_type_name(t.type) + " (type " + std::to_string(t.type) + "), not bf16 or a block type the engine reads"; return false; }
    const uint64_t width = t.dims.empty() ? 0 : t.dims[0], rest = t.dims.size() > 1 ? t.dims[1] : 1, mats = t.dims.size() > 2 ? t.dims[2] : 1;
    const bool padded = f.n == (uint32_t) K && width == quant_stored_width(t.type, n_in) && width != n_in;
    if (t.dims.size() > 3 || rest != n_out || mats != n_mat || (width != n_in && !padded) || (f.n && width % f.n)) {
        err = "has the shape";
        for (size_t i = 0; i < t.dims.size(); i++) err += (i ? " x " : " ") + std::to_string(t.dims[i]);
        err += ", not " + std::to_string(n_in) + " x " + std::to_string(n_out) + (n_mat > 1 ? " x " + std::to_string(n_mat) : "");
        return false;
    }
    if (!padded) return true;
    const size_t row = width / f.n * f.bytes, last = row - f.bytes, from = n_in % K;
    float y[K];
    for (uint64_t r : { (uint64_t) 0, n_out * n_mat - 1 }) {
        dequantize_row(t.type, t.data + r * row + last, y, K);
        for (size_t i = from; i < (size_t) K; i++)
            if (y[i] != 0) { err = "has weights where row " + std::to_string(r) + " should be padded with zeros"; return false; }
    }
    return true;
}

quant_split quant_split_of(uint32_t type) {
    const uint32_t bytes = quant_format_of(type).bytes, head = type == TENSOR_Q5_0 ? 6 : type == TENSOR_Q5_1 ? 8 : type == TENSOR_Q8_0 || type == TENSOR_Q6_K ? 2 : 0;
    return { bytes - head, head };
}

size_t quant_packed_bytes(uint32_t type, size_t n) {
    const quant_format f = quant_format_of(type);
    return (n / f.n * f.bytes + 15) / 16 * 16;
}

void quant_pack_row(uint32_t type, const uint8_t * in, uint8_t * out, size_t n) {
    const quant_format f = quant_format_of(type);
    const quant_split s = quant_split_of(type);
    const size_t blocks = n / f.n, used = blocks * f.bytes;
    const bool head_last = type == TENSOR_Q6_K;
    for (size_t i = 0; i < blocks; i++, in += f.bytes) {
        memcpy(out + i * s.body, in + (head_last ? 0 : s.head), s.body);
        memcpy(out + blocks * s.body + i * s.head, in + (head_last ? s.body : 0), s.head);
    }
    memset(out + used, 0, quant_packed_bytes(type, n) - used);
}

void quantize_row(uint32_t type, const float * x, uint8_t * out, size_t n) {
    switch (type) {
        case TENSOR_Q8_0: quantize_blocks<block_q8_0>(x, out, n, 32); break;
        case TENSOR_Q4_K: quantize_blocks<block_q4_k>(x, out, n, K); break;
        case TENSOR_Q5_K: quantize_blocks<block_q5_k>(x, out, n, K); break;
        case TENSOR_Q6_K: quantize_blocks<block_q6_k>(x, out, n, K); break;
    }
}

void dequantize_row(uint32_t type, const uint8_t * in, float * y, size_t n) {
    switch (type) {
        case TENSOR_Q8_0: dequantize_blocks<block_q8_0>(in, y, n, 32); break;
        case TENSOR_Q5_0: dequantize_blocks<block_q5_0>(in, y, n, 32); break;
        case TENSOR_Q5_1: dequantize_blocks<block_q5_1>(in, y, n, 32); break;
        case TENSOR_Q4_K: dequantize_blocks<block_q4_k>(in, y, n, K); break;
        case TENSOR_Q5_K: dequantize_blocks<block_q5_k>(in, y, n, K); break;
        case TENSOR_Q6_K: dequantize_blocks<block_q6_k>(in, y, n, K); break;
    }
}

} // namespace eng
