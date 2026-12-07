#include "guard.h"
#include "bin_reader.h"
#include "test.h"

#include <algorithm>
#include <cstring>

using namespace eng;

int main(int argc, char ** argv) {
    const std::string goldens = test_arg(argc, argv, 2);
    bin_reader r(goldens + "/guard/cases.bin");
    CHECK(r.ok());
    if (!r.ok()) return test_result("guard");
    const int n_cases = r.i32();
    CHECK(n_cases > 1000);
    int with_bans = 0;
    std::vector<int32_t> banned;
    for (int c = 0; c < n_cases; c++) {
        ngram_guard g;
        g.n = r.i32(); g.window = r.i32();
        g.whitelist = r.i32s();
        const std::vector<int32_t> hist = r.i32s(), want = r.i32s();
        ngram_banned(g, hist.data(), hist.size(), banned);
        CHECK(banned == want);
        with_bans += !want.empty();
    }
    CHECK(with_bans > 100);

    // Unlimited-OCR-2: the release's chain on random steps (dump_uocr2_host_goldens.py), a vocabulary of 300
    bin_reader c(goldens + "/uocr2-host/guard/cases.bin");
    CHECK(c.ok());
    int n_chain = 0, n_forced = 0, n_ban_eos = 0, n_zero = 0, n_ngram = 0;
    if (c.ok()) {
        n_chain = c.i32();
        page_guard pg;
        pg.page_id = c.i32(); pg.eos_id = c.i32();
        for (int k = 0; k < n_chain; k++) {
            ngram_guard ng;
            ng.n = c.i32(); ng.window = c.i32();
            pg.expected_pages = c.i32(); pg.max_page_tokens = c.i32();
            const std::vector<int32_t> bits = c.i32s();
            const std::vector<int32_t> gen = c.i32s();
            const int32_t want = c.i32(), action = c.i32();
            std::vector<float> logits(bits.size());
            memcpy(logits.data(), bits.data(), bits.size() * 4);
            int32_t got = guard_chain(ng, pg, gen.data(), gen.size(), banned);
            if (got < 0) {
                for (int32_t t = 0; t < (int32_t) logits.size(); t++)
                    if (!std::binary_search(banned.begin(), banned.end(), t) && (got < 0 || logits[t] > logits[got])) got = t;
            } else {
                n_forced++;
                n_zero += got == 0;
            }
            CHECK_EQ(got, want);
            int32_t forced;
            const page_action pa = page_guard_step(pg, gen.data(), gen.size(), forced);
            CHECK_EQ(pa == PAGE_FORCE, (action & 4) != 0);
            n_ban_eos += pa == PAGE_BAN_EOS;
            n_ngram += (action & 1) != 0;
        }
    }
    CHECK(n_chain >= 3000 && n_forced > 100 && n_ban_eos > 100 && n_zero >= 3 && n_ngram > 100);
    printf("guard: unlimited-ocr-2 chain %d cases: %d forced (%d of them id 0), %d with EOS banned, %d where the n-gram ban moved the argmax\n",
           n_chain, n_forced, n_zero, n_ban_eos, n_ngram);

    ngram_guard off;
    const int32_t h[] = { 1, 2, 1, 2 };
    ngram_banned(off, h, 4, banned);
    CHECK(banned.empty());
    return test_result("guard");
}
