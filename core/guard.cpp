#include "guard.h"

#include <algorithm>

namespace eng {

void ngram_banned(const ngram_guard & g, const int32_t * hist, size_t len, std::vector<int32_t> & banned) {
    banned.clear();
    if (g.n <= 0 || len < (size_t) g.n) return;
    const size_t k = g.n - 1;
    const int32_t * prefix = hist + len - k;
    const size_t start = g.window > 0 && len > (size_t) g.window ? len - g.window : 0;
    for (size_t i = start; i + g.n <= len; i++) {
        if (std::equal(prefix, prefix + k, hist + i)) banned.push_back(hist[i + k]);
    }
    std::sort(banned.begin(), banned.end());
    banned.erase(std::unique(banned.begin(), banned.end()), banned.end());
    for (int32_t w : g.whitelist) {
        const auto it = std::lower_bound(banned.begin(), banned.end(), w);
        if (it != banned.end() && *it == w) banned.erase(it);
    }
}

} // namespace eng
