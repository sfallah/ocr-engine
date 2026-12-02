#include "interp.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace eng {

namespace {

// Keys' cubic convolution kernel with a = -0.5
double cubic(double x) {
    const double a = -0.5;
    x = std::fabs(x);
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    return 0.0;
}

// what an output of one axis reads: w.size() inputs from `first` on
struct taps {
    size_t first = 0;
    std::vector<double> w;
};

// An output is centred at scale * (i + 0.5) and the kernel is stretched by the scale when the axis shrinks.
// Inputs beyond the ends are left out, not repeated, and the weights that remain are divided by their sum.
std::vector<taps> aa_taps(size_t n_in, size_t n_out) {
    const double scale = (double) n_in / n_out, inv = scale >= 1.0 ? 1.0 / scale : 1.0, support = scale >= 1.0 ? 2.0 * scale : 2.0;
    std::vector<taps> t(n_out);
    for (size_t i = 0; i < n_out; i++) {
        const double center = scale * (i + 0.5);
        const size_t last = std::min((size_t) (center + support + 0.5), n_in);
        t[i].first = (size_t) std::max(center - support + 0.5, 0.0);
        double sum = 0;
        for (size_t j = t[i].first; j < last; j++) {
            t[i].w.push_back(cubic((j - center + 0.5) * inv));
            sum += t[i].w.back();
        }
        for (double & w : t[i].w) w /= sum;
    }
    return t;
}

} // namespace

void interp_bicubic_aa(const float * src, size_t n_in, size_t n_out, size_t c, float * dst) {
    const std::vector<taps> t = aa_taps(n_in, n_out);
    std::vector<double> rows(n_in * n_out * c);   // [n_in][n_out][c]: every row resized
    for (size_t y = 0; y < n_in; y++) {
        for (size_t x = 0; x < n_out; x++) {
            double * d = &rows[(y * n_out + x) * c];
            for (size_t j = 0; j < t[x].w.size(); j++) {
                const float * s = src + (y * n_in + t[x].first + j) * c;
                for (size_t k = 0; k < c; k++) d[k] += t[x].w[j] * s[k];
            }
        }
    }
    std::vector<double> acc(c);
    for (size_t y = 0; y < n_out; y++) {
        for (size_t x = 0; x < n_out; x++) {
            std::fill(acc.begin(), acc.end(), 0.0);
            for (size_t j = 0; j < t[y].w.size(); j++) {
                const double * s = &rows[((t[y].first + j) * n_out + x) * c];
                for (size_t k = 0; k < c; k++) acc[k] += t[y].w[j] * s[k];
            }
            float * d = dst + (y * n_out + x) * c;
            for (size_t k = 0; k < c; k++) d[k] = (float) acc[k];
        }
    }
}

void interp_linear(const float * src, size_t n_in, size_t n_out, size_t c, float * dst) {
    const double scale = (double) n_in / n_out;
    for (size_t i = 0; i < n_out; i++) {
        // the two inputs around scale * (i + 0.5) - 0.5, whatever the scale: no antialiasing
        const double x = std::max(scale * (i + 0.5) - 0.5, 0.0);
        const size_t i0 = std::min((size_t) x, n_in - 1), i1 = std::min(i0 + 1, n_in - 1);
        const double w1 = x - i0, w0 = 1.0 - w1;
        for (size_t k = 0; k < c; k++) dst[i * c + k] = (float) (w0 * src[i0 * c + k] + w1 * src[i1 * c + k]);
    }
}

} // namespace eng
