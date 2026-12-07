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

page_action page_guard_step(const page_guard & g, const int32_t * gen, size_t n, int32_t & forced) {
    if (g.expected_pages <= 0) return PAGE_FREE;
    int    marks = 0;
    size_t page_len = n;   // tokens after the last <PAGE>, all of them before the first
    for (size_t i = 0; i < n; i++) {
        if (gen[i] == g.page_id) { marks++; page_len = n - 1 - i; }
    }
    if (marks > g.expected_pages) { forced = g.eos_id; return PAGE_FORCE; }
    if (g.max_page_tokens > 0 && page_len >= (size_t) g.max_page_tokens) {
        forced = marks < g.expected_pages ? g.page_id : g.eos_id;
        return PAGE_FORCE;
    }
    return marks < g.expected_pages ? PAGE_BAN_EOS : PAGE_FREE;
}

int32_t guard_chain(const ngram_guard & ng, const page_guard & pg, const int32_t * gen, size_t n, std::vector<int32_t> & banned) {
    banned.clear();
    if (ng.n > 0) ngram_banned(ng, gen, n, banned);
    int32_t forced = -1;
    switch (page_guard_step(pg, gen, n, forced)) {
    case PAGE_FORCE:
        return std::binary_search(banned.begin(), banned.end(), forced) ? 0 : forced;
    case PAGE_BAN_EOS: {
        const auto it = std::lower_bound(banned.begin(), banned.end(), pg.eos_id);
        if (it == banned.end() || *it != pg.eos_id) banned.insert(it, pg.eos_id);
        return -1;
    }
    default:
        return -1;
    }
}

} // namespace eng
