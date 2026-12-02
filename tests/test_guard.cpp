#include "guard.h"
#include "bin_reader.h"
#include "test.h"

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

    ngram_guard off;
    const int32_t h[] = { 1, 2, 1, 2 };
    ngram_banned(off, h, 4, banned);
    CHECK(banned.empty());
    return test_result("guard");
}
