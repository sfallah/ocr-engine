// Unlimited-OCR-2's page coordinates, from the token ids alone: the (token, page) pair each position is rotated by,
// and the page each query routes in, with the image blocks of that page as its candidates.
// Prompt positions follow the reference's prefill formula; generated ones its decode state machine.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace eng {

struct page_layout {
    int32_t block_size = 0;
    int32_t n_pages = 0;                  // <PAGE> up to the last image position
    std::vector<int32_t> pf_cnt;          // [n_pages + 1] positions of each page up to the last image position
    std::vector<int32_t> tok, page;       // [n] coordinates of the prompt positions
    std::vector<int32_t> query_page;      // [n] page a prompt query routes in, -1 for none
    std::vector<int32_t> blk_min, blk_max;   // [prompt blocks] pages of the block's image positions, -1 for none
    int32_t marks = 0;                    // <PAGE> in the whole prompt
};

// image marks the image positions; the prompt needs a <PAGE> before its last one
bool page_layout_build(const int32_t * ids, const uint8_t * image, size_t n, int32_t page_id, int32_t block_size,
                       page_layout & out, std::string & err);

// the coordinates of the last position so far and the <PAGE> count up to it
struct page_cursor { int32_t tok = 0, page = 0, marks = 0; };

page_cursor page_cursor_start(const page_layout & l);   // at the last prompt position
// the next position holds id: <PAGE> moves to the next page (at most the prompt's last) at that page's count
void page_advance(const page_layout & l, page_cursor & c, int32_t id, int32_t page_id);
int32_t page_query(const page_layout & l, const page_cursor & c);   // the page the cursor's position routes in

// out[nblk]: the blocks holding an image position of query_page; every block if it is -1 or no block holds one
void page_candidates(const page_layout & l, int32_t query_page, int32_t nblk, uint8_t * out);

struct page_rope {
    std::vector<float> inv_tok, inv_page;   // the frequencies of the token and the page pairs
    int32_t page_mod = 0;
};

// cos, sin [inv_tok + inv_page]: the angle formed in float32 as the reference forms it, its cos and sin rounded
void page_rope_row(const page_rope & r, int32_t tok, int32_t page, float * cos, float * sin);

} // namespace eng
