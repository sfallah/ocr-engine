// Repetition guard: the tokens that would complete an n-gram already present in the history.
// window == 0 with the prompt in the history is HF generate's no_repeat_ngram_size;
// window > 0 with a whitelist and only generated tokens in the history is the release's vLLM processor.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace eng {

struct ngram_guard {
    int n = 0;                        // 0 = off
    int window = 0;                   // only n-grams that start within the last `window` tokens count
    std::vector<int32_t> whitelist;   // never banned
};

// banned comes back sorted and unique
void ngram_banned(const ngram_guard & g, const int32_t * hist, size_t len, std::vector<int32_t> & banned);

// Unlimited-OCR-2's page count guard (_uocr_page_count_guard): the output has as many <PAGE> as the prompt has pages.
// While fewer are written EOS is banned; after max_page_tokens tokens of one page the next <PAGE> (or EOS after the
// last page) is forced; once more are written only EOS is left.
struct page_guard {
    int     expected_pages = 0;    // 0 = off
    int     max_page_tokens = 0;   // 0 = no limit
    int32_t page_id = -1, eos_id = -1;
};

enum page_action : uint8_t { PAGE_FREE, PAGE_BAN_EOS, PAGE_FORCE };

// what the guard does before the token after the generated ids gen[0..n); PAGE_FORCE sets forced
page_action page_guard_step(const page_guard & g, const int32_t * gen, size_t n, int32_t & forced);

// One step of the release's chain: the n-gram guard over the generated ids, then the page guard, then argmax.
// Returns the token the chain must give, or -1 if it is the argmax of the logits over the tokens not in banned
// (sorted; EOS is added when the page guard bans it). A forced token the n-gram guard has banned leaves every logit
// at -inf, and the release's argmax then gives id 0.
int32_t guard_chain(const ngram_guard & ng, const page_guard & pg, const int32_t * gen, size_t n, std::vector<int32_t> & banned);

} // namespace eng
