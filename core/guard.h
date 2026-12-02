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

} // namespace eng
