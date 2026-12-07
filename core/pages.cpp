#include "pages.h"

#include <algorithm>
#include <cmath>

namespace eng {

bool page_layout_build(const int32_t * ids, const uint8_t * image, size_t n, int32_t page_id, int32_t block_size,
                       page_layout & out, std::string & err) {
    if (block_size <= 0) { err = "pages: block size must be positive"; return false; }
    std::vector<int32_t> cum(n);
    int64_t last = -1;
    for (size_t i = 0; i < n; i++) {
        cum[i] = (i ? cum[i - 1] : 0) + (ids[i] == page_id);
        if (image[i]) last = (int64_t) i;
    }
    if (last < 0 || cum[last] == 0) { err = "pages: the prompt needs a <PAGE> before its last image position"; return false; }
    page_layout l;
    l.block_size = block_size;
    l.n_pages = cum[last];
    l.marks = n ? cum[n - 1] : 0;
    l.pf_cnt.assign(l.n_pages + 1, 0);
    l.tok.resize(n); l.page.resize(n); l.query_page.resize(n);
    std::vector<int32_t> count(l.marks + 1, 0);
    for (size_t i = 0; i < n; i++) {
        const bool pre = (int64_t) i <= last;
        const int32_t p = pre ? cum[i] : std::max(cum[i] - l.n_pages, 0), q = pre ? cum[i] - 1 : cum[i] - 1 - l.n_pages;
        l.page[i] = p;
        l.tok[i] = count[p]++;
        l.query_page[i] = std::max(q, -1);
        if (pre) l.pf_cnt[p]++;
    }
    // a page's image positions run longer than a block, so a block's pages are a range with none missing
    const size_t nblk = (n + block_size - 1) / block_size;
    l.blk_min.assign(nblk, -1); l.blk_max.assign(nblk, -1);
    for (size_t i = 0; i < n; i++) {
        if (!image[i] || cum[i] == 0) continue;
        const size_t b = i / block_size;
        if (l.blk_min[b] < 0) l.blk_min[b] = cum[i] - 1;
        l.blk_max[b] = cum[i] - 1;
    }
    out = std::move(l);
    return true;
}

page_cursor page_cursor_start(const page_layout & l) {
    page_cursor c;
    if (!l.tok.empty()) { c.tok = l.tok.back(); c.page = l.page.back(); }
    c.marks = l.marks;
    return c;
}

void page_advance(const page_layout & l, page_cursor & c, int32_t id, int32_t page_id) {
    if (id != page_id) { c.tok++; return; }
    c.marks++;
    c.page = std::min(c.page + 1, l.n_pages);
    c.tok = l.pf_cnt[c.page];
}

int32_t page_query(const page_layout & l, const page_cursor & c) { return std::max(c.marks - 1 - l.n_pages, -1); }

void page_candidates(const page_layout & l, int32_t query_page, int32_t nblk, uint8_t * out) {
    bool any = false;
    for (int32_t b = 0; b < nblk; b++) {
        const bool in = query_page >= 0 && b < (int32_t) l.blk_min.size() && l.blk_min[b] >= 0
                        && l.blk_min[b] <= query_page && query_page <= l.blk_max[b];
        out[b] = in;
        any |= in;
    }
    if (!any) std::fill(out, out + nblk, 1);
}

void page_rope_row(const page_rope & r, int32_t tok, int32_t page, float * cos, float * sin) {
    const size_t nt = r.inv_tok.size();
    const float t = (float) tok, p = (float) (r.page_mod > 0 ? page % r.page_mod : page);
    for (size_t j = 0; j < nt + r.inv_page.size(); j++) {
        const float a = j < nt ? t * r.inv_tok[j] : p * r.inv_page[j - nt];
        cos[j] = (float) std::cos((double) a);
        sin[j] = (float) std::sin((double) a);
    }
}

} // namespace eng
