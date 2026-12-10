#include "plan.h"
#include "tok.h"
#include "bin_reader.h"
#include "npy.h"
#include "test.h"

#include <algorithm>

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

    // Unlimited-OCR-2: pages of these sizes, each view mode, against _uocr_build_inputs (dump_uocr2_host_goldens.py)
    {
        gguf_file lm2;
        tokenizer tok2;
        CHECK(lm2.open(test_arg(argc, argv, 1) + "/baidu/unlimited-ocr-2-bf16.gguf", err) && tok2.load(lm2, err));
        const std::string dir = goldens + "/uocr2-host/plan/";
        int n_sets = 0, n_tiled = 0;
        for (const char * set : { "test1", "positive", "tables", "webpage", "doc3", "tiny", "wide", "mixed" }) {
            for (const char * m : { "auto", "tiles", "base" }) {
                const std::string p = dir + set + "_" + m + "_";
                npy_array sz, gi, gm, gs;
                if (!npy_load(p + "sizes.npy", sz) || !npy_load(p + "ids.npy", gi) || !npy_load(p + "mask.npy", gm) || !npy_load(p + "spatial.npy", gs)
                    || sz.descr != "<i4" || gi.descr != "<i8" || gs.descr != "<i8" || gm.count() != gi.count()) { CHECK(false); continue; }
                n_sets++;
                std::vector<std::pair<int, int>> sizes;
                for (size_t i = 0; i < sz.shape[0]; i++) sizes.emplace_back(sz.as<int32_t>()[2 * i], sz.as<int32_t>()[2 * i + 1]);
                const page_mode mode = m[0] == 'a' ? PAGES_AUTO : m[0] == 't' ? PAGES_TILES : PAGES_BASE;
                const std::vector<view_layout> views = page_views(sizes, mode);
                bool same = gs.count() == 2 * views.size();
                for (size_t i = 0; same && i < views.size(); i++) {
                    same = views[i].cols == gs.as<int64_t>()[2 * i] && views[i].rows == gs.as<int64_t>()[2 * i + 1];
                    n_tiled += views[i].cols * views[i].rows > 1;
                }
                CHECK(same);
                std::string prompt;
                for (size_t i = 0; i < sizes.size(); i++) prompt += "<PAGE><image>";
                prompt_plan q;
                CHECK(build_prompt_pages(tok2, prompt + "Multi page parsing.", views, q, err));
                same = q.ids.size() == gi.count();
                for (size_t i = 0; same && i < q.ids.size(); i++)
                    same = q.ids[i] == gi.as<int64_t>()[i] && (q.slots[i].kind != SLOT_TOKEN) == (gm.data[i] != 0);
                CHECK(same);
                // the release's conveniences give the same prompt
                prompt_plan r;
                CHECK(build_prompt_pages(tok2, "Multi page parsing.", views, r, err) && r.ids == q.ids);
                CHECK(build_prompt_pages(tok2, "", views, r, err) && r.ids == q.ids);
                if (views.size() > 1) CHECK(build_prompt_pages(tok2, "<image>Multi page parsing.", views, r, err) && r.ids == q.ids);
                // every feature of the document's buffers is placed exactly once
                std::vector<int> seen_g(views.size() * q.n_global * q.n_global), seen_l;
                for (const view_layout & v : views) seen_l.resize(seen_l.size() + (v.cols * v.rows > 1 ? v.cols * v.rows * q.n_local * q.n_local : 0));
                same = true;
                for (const prompt_slot & s : q.slots) {
                    std::vector<int> & seen = s.kind == SLOT_GLOBAL ? seen_g : seen_l;
                    if (s.kind != SLOT_GLOBAL && s.kind != SLOT_LOCAL) continue;
                    same &= s.index >= 0 && (size_t) s.index < seen.size() && ++seen[s.index] == 1;
                }
                for (int c : seen_g) same &= c == 1;
                for (int c : seen_l) same &= c == 1;
                CHECK(same);
            }
        }
        CHECK(n_sets == 24 && n_tiled > 5);
        const std::vector<view_layout> two = page_views({ { 640, 640 }, { 640, 640 } }, PAGES_BASE);
        prompt_plan r;
        CHECK(!build_prompt_pages(tok2, "<image><PAGE><image>x", two, r, err));       // an <image> without its <PAGE>
        CHECK(build_prompt_pages(tok2, "<PAGE><image>x", page_views({ { 9, 9 }, { 9, 9 }, { 9, 9 } }, PAGES_BASE), r, err)
              && std::count_if(r.slots.begin(), r.slots.end(), [](const prompt_slot & s) { return s.kind == SLOT_SEPARATOR; }) == 3);    // one <image> for three pages
        CHECK(!build_prompt_pages(tok2, "<PAGE><image><PAGE><image>x<image>", two, r, err));   // 3 <image>, 2 pages
        CHECK(!build_prompt_pages(tok2, "x<image>", {}, r, err));
        CHECK(build_prompt_pages(tok2, "x", {}, r, err) && r.ids == (std::vector<int32_t>{ tok2.bos(), tok2.token_id("x") }));
        printf("plan: unlimited-ocr-2 %d page sets x modes, %d tiled pages\n", n_sets, n_tiled);
    }

    // Unlimited-OCR, a document: one 1024 view a page, all pages at the one <image> (infer_multi, dump_plan_goldens.py)
    {
        bin_reader d(goldens + "/plan/pages.bin");
        CHECK(d.ok());
        const int n_docs = d.ok() ? d.i32() : 0;
        CHECK(n_docs >= 18);
        int n_long = 0;
        for (int c = 0; c < n_docs; c++) {
            view_layout v;
            v.base_size = v.image_size = d.i32(); v.crop = false;
            const int n = d.i32();
            std::vector<std::vector<int32_t>> texts(n + 1);
            texts.front() = d.i32s(); texts.back() = d.i32s();
            const std::vector<int32_t> ids = d.i32s();
            const std::vector<uint8_t> mask = d.bytes(ids.size()), kinds = d.bytes(ids.size());
            const std::vector<int32_t> index = d.i32s(ids.size());
            prompt_plan q;
            CHECK(build_prompt(0, 128815, texts, std::vector<view_layout>(n, v), q, err));
            bool same = q.ids == ids && q.slots.size() == ids.size();
            for (size_t i = 0; same && i < ids.size(); i++) {
                same = q.slots[i].kind == kinds[i] && q.slots[i].index == index[i] && (q.slots[i].kind != SLOT_TOKEN) == (mask[i] != 0);
            }
            CHECK(same);
            n_long += n > 1;
        }
        CHECK(n_long >= 15);

        // the real prompt of two pages, from the string
        gguf_file lm1;
        tokenizer tok1;
        npy_array gi, gm;
        CHECK(lm1.open(test_arg(argc, argv, 1) + "/baidu/unlimited-ocr-bf16.gguf", err) && tok1.load(lm1, err));
        CHECK(npy_load(goldens + "/unl-doc2/prompt_token_ids.npy", gi) && npy_load(goldens + "/unl-doc2/images_seq_mask.npy", gm));
        if (gi.descr == "<i8" && gm.count() == gi.count() && gi.count() == 551) {
            const std::vector<int32_t> want(gi.as<int64_t>(), gi.as<int64_t>() + gi.count());
            view_layout v;
            v.image_size = 1024; v.crop = false;
            const std::vector<view_layout> two(2, v);
            prompt_plan q;
            // white space around the prompt goes, as HF strips it (measured on infer_multi)
            for (const char * s : { "<image>Multi page parsing.", "<image>Multi page parsing. ", " \t<image>Multi page parsing.\n",
                                    "\n<image>Multi page parsing.\xc2\xa0\n" }) {
                CHECK(build_prompt(tok1, s, two, q, err) && q.ids == want);
                bool same = q.slots.size() == want.size();
                for (size_t i = 0; same && i < want.size(); i++) same = (q.slots[i].kind != SLOT_TOKEN) == (gm.data[i] != 0);
                CHECK(same);
            }
            // white space inside stays, text in front of the marker stands in front of the pages (ids as HF gives them)
            CHECK(build_prompt(tok1, "<image>\nMulti page parsing.", two, q, err) && q.ids.size() == 552 && q.ids[547] == 201 && q.ids[548] == want[547]);
            CHECK(build_prompt(tok1, "<image> Multi page parsing.", two, q, err) && q.ids.size() == 551 && q.ids[547] == 17209);
            CHECK(build_prompt(tok1, "Read: <image>Multi page parsing.", two, q, err) && q.ids.size() == 554
                  && q.ids[1] == 8158 && q.ids[2] == 28 && q.ids[3] == 223 && q.ids[4] == 128815 && q.ids[549] == 128815 && q.ids[550] == want[547]);
            CHECK(!build_prompt(tok1, "<image>Multi<image> page parsing.", two, q, err));   // HF drops the text after a second marker
            CHECK(!build_prompt(tok1, "Multi page parsing.", two, q, err));
            CHECK(!build_prompt(tok1, "<image>Multi page parsing.", std::vector<view_layout>(), q, err));
        } else {
            CHECK(false);
        }
        printf("plan: unlimited-ocr %d documents, %d of several pages\n", n_docs, n_long);
    }

    prompt_plan p;
    CHECK(build_prompt(0, 128815, {}, { 5, 6 }, nullptr, p, err) && p.ids == (std::vector<int32_t>{ 0, 5, 6 }));
    view_layout bad;
    bad.crop = false; bad.cols = 2;
    CHECK(!build_prompt(0, 128815, {}, {}, &bad, p, err));
    return test_result("plan");
}
