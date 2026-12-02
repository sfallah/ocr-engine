#include "plan.h"
#include "tok.h"
#include "bin_reader.h"
#include "npy.h"
#include "test.h"

using namespace eng;

int main(int argc, char ** argv) {
    const std::string goldens = test_arg(argc, argv, 2);
    std::string err;

    CHECK_EQ(queries_per_side(1024), 16);
    CHECK_EQ(queries_per_side(640), 10);
    CHECK_EQ(queries_per_side(512), 8);
    CHECK_EQ(queries_per_side(1280), 20);

    bin_reader r(goldens + "/plan/cases.bin");
    CHECK(r.ok());
    if (!r.ok()) return test_result("plan");
    const int n_cases = r.i32();
    CHECK(n_cases > 50);
    for (int c = 0; c < n_cases; c++) {
        view_layout v;
        v.base_size = r.i32(); v.image_size = r.i32(); v.crop = r.i32() != 0; v.cols = r.i32(); v.rows = r.i32();
        const std::vector<int32_t> before = r.i32s(), after = r.i32s(), ids = r.i32s();
        const std::vector<uint8_t> mask = r.bytes(ids.size()), kinds = r.bytes(ids.size());
        const std::vector<int32_t> index = r.i32s(ids.size());
        prompt_plan p;
        CHECK(build_prompt(0, 128815, before, after, &v, p, err));
        CHECK(p.ids == ids);
        CHECK_EQ(p.slots.size(), ids.size());
        bool same = p.slots.size() == ids.size();
        for (size_t i = 0; same && i < ids.size(); i++) {
            same = p.slots[i].kind == kinds[i] && p.slots[i].index == index[i] && (p.slots[i].kind != SLOT_TOKEN) == (mask[i] != 0);
        }
        CHECK(same);
    }

    // the real run: BOS, one 1024 view, "\nFree OCR."
    npy_array ids, mask;
    CHECK(npy_load(goldens + "/v1-test1-view/prompt_token_ids.npy", ids));
    CHECK(npy_load(goldens + "/v1-test1-view/images_seq_mask.npy", mask));
    if (ids.descr == "<i8" && mask.count() == ids.count()) {
        const int64_t * id = ids.as<int64_t>();
        const size_t n = ids.count();
        std::vector<int32_t> after;
        for (size_t i = 274; i < n; i++) after.push_back((int32_t) id[i]);
        view_layout v;
        prompt_plan p;
        CHECK(build_prompt((int32_t) id[0], 128815, {}, after, &v, p, err));
        CHECK_EQ(p.ids.size(), n);
        bool same = p.ids.size() == n;
        for (size_t i = 0; same && i < n; i++) same = p.ids[i] == id[i] && (p.slots[i].kind != SLOT_TOKEN) == (mask.data[i] != 0);
        CHECK(same);
        CHECK_EQ(p.n_global, 16);

        // the same from the prompt string, through the tokenizer, with the trailing space the eval harness passes
        gguf_file lm;
        tokenizer tok;
        CHECK(lm.open(test_arg(argc, argv, 1) + "/deepseek-ai/deepseek-ocr-bf16.gguf", err) && tok.load(lm, err));
        prompt_plan q;
        CHECK(build_prompt(tok, "<image>\nFree OCR. ", &v, q, err));
        CHECK(q.ids == p.ids);
        CHECK(build_prompt(tok, " \t<image>\n<|grounding|>Convert the document to markdown.\xc2\xa0\n", &v, q, err));
        std::vector<int32_t> want(274, 128815);
        want[0] = tok.bos();
        for (int32_t id : tok.encode("\n<|grounding|>Convert the document to markdown.", false, true)) want.push_back(id);
        CHECK(q.ids == want);
        CHECK(!build_prompt(tok, "Free OCR.", &v, q, err));
        CHECK(!build_prompt(tok, "<image>a<image>", &v, q, err));
        CHECK(!build_prompt(tok, "<image>", nullptr, q, err));
        CHECK(build_prompt(tok, "\x1f hello\xe3\x80\x80", nullptr, q, err) && q.ids == tok.encode("hello", true, true));
    } else {
        CHECK(false);
    }

    prompt_plan p;
    CHECK(build_prompt(0, 128815, {}, { 5, 6 }, nullptr, p, err) && p.ids == (std::vector<int32_t>{ 0, 5, 6 }));
    view_layout bad;
    bad.crop = false; bad.cols = 2;
    CHECK(!build_prompt(0, 128815, {}, {}, &bad, p, err));
    return test_result("plan");
}
