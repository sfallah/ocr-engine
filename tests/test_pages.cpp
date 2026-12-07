// Unlimited-OCR-2 page coordinates against <goldens>/uocr2-host/pages (dump_uocr2_host_goldens.py): each case is a
// prompt and generated ids fed back, with the reference's prefill formula, decode state machine and candidates.
#include "pages.h"
#include "gguf.h"
#include "npy.h"
#include "test.h"

#include <cmath>
#include <cstring>

using namespace eng;

static std::vector<int64_t> load_i64(const std::string & path, std::vector<size_t> * shape = nullptr) {
    npy_array a;
    if (!npy_load(path, a) || (a.descr != "<i8" && a.descr != "|b1")) { CHECK(false); return {}; }
    if (shape) *shape = a.shape;
    std::vector<int64_t> v(a.count());
    for (size_t i = 0; i < v.size(); i++) v[i] = a.descr == "<i8" ? a.as<int64_t>()[i] : a.data[i];
    return v;
}

static uint32_t ulps(float a, float b) {
    int32_t x, y;
    memcpy(&x, &a, 4); memcpy(&y, &b, 4);
    if (x < 0) x = INT32_MIN - x;
    if (y < 0) y = INT32_MIN - y;
    return (uint32_t) std::abs((int64_t) x - y);
}

int main(int argc, char ** argv) {
    const std::string dir = test_arg(argc, argv, 2) + "/uocr2-host/pages/";
    const int32_t PAGE = 128827, IMAGE = 128815, BS = 32;
    std::string err;

    gguf_file f;
    page_rope rope;
    CHECK(f.open(test_arg(argc, argv, 1) + "/baidu/unlimited-ocr-2-bf16.gguf", err));
    uint64_t nt = 0, np = 0;
    const float * it = (const float *) f.get_arr("unlimited-ocr-2.rope.page2d.inv_freq_token", GGUF_F32, nt);
    const float * ip = (const float *) f.get_arr("unlimited-ocr-2.rope.page2d.inv_freq_page", GGUF_F32, np);
    int64_t mod = 0;
    CHECK(it && ip && nt + np == 64 && f.get_int("unlimited-ocr-2.rope.page2d.page_mod", mod));
    if (it && ip) { rope.inv_tok.assign(it, it + nt); rope.inv_page.assign(ip, ip + np); rope.page_mod = (int32_t) mod; }

    int n_cases = 0, n_decode = 0, rows = 0, rows_exact = 0;
    uint32_t worst_ulp = 0;
    for (const char * name : { "one_page_tiles", "three_pages", "two_pages_tiles", "three_pages_extra" }) {
        const std::string p = dir + name + "_";
        const std::vector<int64_t> ids64 = load_i64(p + "ids.npy"), npr = load_i64(p + "n_prompt.npy");
        const std::vector<int64_t> tok = load_i64(p + "tok.npy"), page = load_i64(p + "page.npy"), pf = load_i64(p + "pf_cnt.npy");
        const std::vector<int64_t> qp = load_i64(p + "query_page.npy"), dtok = load_i64(p + "decode_tok.npy"), dpage = load_i64(p + "decode_page.npy");
        std::vector<size_t> cs, as;
        const std::vector<int64_t> cand = load_i64(p + "prefill_cand.npy", &cs), allow = load_i64(p + "decode_allow.npy", &as);
        npy_array hc, hs;
        CHECK(npy_load(p + "rope_cos.npy", hc) && npy_load(p + "rope_sin.npy", hs) && hc.descr == "<f4");
        if (ids64.empty() || npr.size() != 1 || cs.size() != 2 || as.size() != 2 || hc.count() != ids64.size() * 64) continue;
        n_cases++;
        const size_t S = ids64.size(), n = (size_t) npr[0];
        std::vector<int32_t> ids(ids64.begin(), ids64.end());
        std::vector<uint8_t> image(n);
        for (size_t i = 0; i < n; i++) image[i] = ids[i] == IMAGE;

        page_layout l;
        CHECK(page_layout_build(ids.data(), image.data(), n, PAGE, BS, l, err));
        bool same = l.tok.size() == n;
        for (size_t i = 0; same && i < n; i++) same = l.tok[i] == tok[i] && l.page[i] == page[i] && l.query_page[i] == qp[i];
        CHECK(same);
        same = pf.size() >= l.pf_cnt.size();   // the reference's whole-sequence formula may count pages the prompt has not
        for (size_t k = 0; same && k < pf.size(); k++) same = pf[k] == (k < l.pf_cnt.size() ? l.pf_cnt[k] : 0);
        CHECK(same);

        // prefill candidates of every query, over the blocks of the whole sequence
        const int32_t nblk = (int32_t) cs[1];
        std::vector<uint8_t> row(std::max<size_t>(nblk, as[1]));
        same = cs[0] == S;
        for (size_t i = 0; same && i < S; i++) {
            page_candidates(l, (int32_t) qp[i], nblk, row.data());
            for (int32_t b = 0; same && b < nblk; b++) same = row[b] == cand[i * nblk + b];
        }
        CHECK(same);

        // decode: the state machine and the candidate row a token at a time
        page_cursor c = page_cursor_start(l);
        CHECK_EQ(page_query(l, c), qp[n - 1]);
        same = as[0] == S - n && dtok.size() == S - n;
        for (size_t j = 0; same && j < S - n; j++) {
            page_advance(l, c, ids[n + j], PAGE);
            same = c.tok == dtok[j] && c.page == dpage[j] && page_query(l, c) == qp[n + j];
            const int32_t nb = (int32_t) ((n + j + 1 + BS - 1) / BS);
            page_candidates(l, page_query(l, c), nb, row.data());
            for (size_t b = 0; same && b < as[1]; b++) same = allow[j * as[1] + b] == ((int32_t) b < nb && row[b]);
            n_decode++;
        }
        CHECK(same);

        // rotation rows of the formula's coordinates: correctly rounded, within an ulp of HF's float32 cos and sin
        float co[64], si[64];
        for (size_t i = 0; i < S; i++) {
            page_rope_row(rope, (int32_t) tok[i], (int32_t) page[i], co, si);
            bool exact = true;
            for (int j = 0; j < 64; j++) {
                const float a = j < 63 ? (float) tok[i] * rope.inv_tok[j] : (float) (page[i] % mod) * rope.inv_page[0];
                CHECK(co[j] == (float) std::cos((double) a) && si[j] == (float) std::sin((double) a));
                const uint32_t u = std::max(ulps(co[j], hc.as<float>()[i * 64 + j]), ulps(si[j], hs.as<float>()[i * 64 + j]));
                worst_ulp = std::max(worst_ulp, u);
                exact &= u == 0;
            }
            rows++;
            rows_exact += exact;
        }
    }
    CHECK_EQ(n_cases, 4);
    CHECK(worst_ulp <= 1);

    // no <PAGE> before the last image position: the reference falls back to a rotation the engine does not have
    page_layout l;
    const int32_t bad[] = { 0, IMAGE, PAGE, 5 };
    const uint8_t img[] = { 0, 1, 0, 0 };
    CHECK(!page_layout_build(bad, img, 4, PAGE, BS, l, err));
    printf("pages: %d cases, %d decode steps; rotation rows: %d of %d equal to HF's float32 ones, the rest within %u ulp\n",
           n_cases, n_decode, rows_exact, rows, worst_ulp);
    return test_result("pages");
}
