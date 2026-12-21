// Many documents over several places: each gets what it gets alone, whatever is read with it, which document fails and
// wherever the memory ends.
#include "backend.h"
#include "dec.h"
#include "engine.h"
#include "image.h"
#include "test.h"

#include <climits>
#include <algorithm>

using namespace eng;

namespace {

struct doc {
    std::vector<image_u8> pages;
    int                   max_tokens = 0;   // 0: the model's limit
    std::vector<int32_t>  ids = {};
    std::string           text = "", err = "";   // an error if it fails alone
};

ocr_params params(engine * e, const doc & d) {
    ocr_params p = engine_defaults(e);
    if (d.max_tokens) p.max_new_tokens = d.max_tokens;
    return p;
}

void alone(engine * e, std::vector<doc> & docs) {
    for (doc & d : docs) {
        ocr_result r;
        if (!engine_ocr_pages(e, d.pages, params(e, d), r, d.err)) { CHECK(!d.err.empty()); continue; }
        d.ids = r.ids;
        d.text = r.text;
    }
}

struct tally { size_t right = 0, wrong = 0, no_memory = 0, faults = 0; };

// the documents from the k-th on, then the first ones; fail is called before every document
tally many(engine * e, const std::vector<doc> & docs, uint32_t places, size_t k, const std::function<void(size_t)> & before = nullptr) {
    tally t;
    std::vector<int> seen(docs.size());
    size_t n = 0;
    engine_ocr_many(e, places, [&](ocr_job & job, bool) {
        if (n == docs.size()) return false;
        if (before) before(n);
        job.id = (n++ + k) % docs.size();
        job.pages = docs[job.id].pages;
        job.p = params(e, docs[job.id]);
        return true;
    }, [&](uint64_t id, bool ok, ocr_result & r, const std::string & err) {
        const doc & d = docs[id];
        seen[id]++;
        if (ok ? d.err.empty() && r.ids == d.ids && r.text == d.text : err == d.err) t.right++;
        else if (!ok && err.find("memory") != std::string::npos) t.no_memory++;
        else if (!ok && (!err.compare(0, 6, "Metal ") || !err.compare(0, 5, "CUDA "))) t.faults++;
        else { t.wrong++; printf("document %d: %s\n", (int) id, ok ? "another text" : err.c_str()); }
    });
    CHECK(std::count(seen.begin(), seen.end(), 1) == (long) docs.size());
    return t;
}

image_u8 part(const image_u8 & im, int w, int h) {
    image_u8 p;
    p.w = std::min(w, im.w); p.h = std::min(h, im.h);
    for (int y = 0; y < p.h; y++) p.px.insert(p.px.end(), &im.px[(size_t) y * im.w * 3], &im.px[(size_t) y * im.w * 3] + p.w * 3);
    return p;
}

} // namespace

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const std::string models = test_arg(argc, argv, 1) + "/", eval = test_arg(argc, argv, 2) + "/image/eval/";
    const std::string only = argc > 3 ? argv[3] : "";
    const bool whole = argc <= 4;   // a fourth argument: the failures only
    std::string err;
    std::vector<image_u8> im(5);
    const char * files[] = { "webpage-tall.png", "test-multi-grid.jpg", "test-1-positive.png", "paper-tables.png", "test-1.jpeg" };
    for (size_t i = 0; i < im.size(); i++) CHECK(image_load(eval + files[i], im[i], err));
    const image_u8 small = part(im[2], 400, 300), other = part(im[4], 500, 300);

    const struct { const char * name, * lm, * mm; bool docs; } sets[] = {
        { "v1", "deepseek-ai/deepseek-ocr-bf16.gguf", "deepseek-ai/mmproj-deepseek-ocr-bf16.gguf", false },
        { "v1-q4m", "deepseek-ai/deepseek-ocr-q4m.gguf", "deepseek-ai/mmproj-deepseek-ocr-bf16.gguf", false },
        { "v2", "deepseek-ai/deepseek-ocr-2-bf16.gguf", "deepseek-ai/mmproj-deepseek-ocr-2-bf16.gguf", false },
        { "unlimited", "baidu/unlimited-ocr-bf16.gguf", "baidu/mmproj-unlimited-ocr-bf16.gguf", true },
        { "unlimited2", "baidu/unlimited-ocr-2-bf16.gguf", "baidu/mmproj-unlimited-ocr-2-bf16.gguf", true },
    };
    for (const auto & s : sets) {
        if (!only.empty() && only != s.name) continue;
        const bool dash = std::string(s.name) == "unlimited2";
        dec_seq_start = dash ? 64 : 4096;   // its caches grow again and again
        engine * e = engine_open(models + s.lm, models + s.mm, 0, err);
        CHECK(e != nullptr);
        if (!e) { fprintf(stderr, "%s\n", err.c_str()); continue; }
        std::vector<doc> docs;
        for (const image_u8 & i : im) docs.push_back({ { i }, dash ? 500 : 0 });
        docs.push_back({ { small }, 1 });
        docs.push_back({ { small }, 0 });
        docs.push_back({ {}, 0 });   // no page
        docs.push_back({ { im[2], im[1] }, 60 });   // several pages: an error but for the Unlimited-OCRs
        if (!whole) docs.clear();
        alone(e, docs);
        size_t failed = 0;
        for (const doc & d : docs) failed += !d.err.empty();
        if (whole) CHECK_EQ(failed, (size_t) (s.docs ? 1 : 2));
        for (uint32_t places : { 2u, 8u, 16u }) {
            if (!whole) continue;
            const tally t = many(e, docs, places, places);
            CHECK_EQ(t.right, docs.size());
        }
        if (whole) {   // some are stopped on the way, the others do not notice
            std::vector<int> ended(docs.size());
            std::vector<size_t> last(docs.size());
            size_t n = 0, wrong = 0;
            const auto stops = [&](uint64_t id) { return docs[id].ids.size() > 30 && (id % 2 == 0 || docs[id].pages.size() > 1); };
            engine_ocr_many(e, 4, [&](ocr_job & job, bool) {
                if (n == docs.size()) return false;
                job.id = n++;
                job.pages = docs[job.id].pages;
                job.p = params(e, docs[job.id]);
                return true;
            }, [&](uint64_t id, bool ok, ocr_result & r, const std::string & err) {
                ended[id]++;
                if (stops(id)) wrong += ok || err != "stopped" || last[id] != 20;
                else wrong += ok ? r.ids != docs[id].ids : err != docs[id].err;
            }, [&](uint64_t id, const std::vector<int32_t> & ids) {
                wrong += ids.size() != ++last[id] || ids.back() != docs[id].ids[ids.size() - 1];
                return !(stops(id) && ids.size() == 20);
            });
            CHECK_EQ(wrong, (size_t) 0);
            CHECK(std::count(ended.begin(), ended.end(), 1) == (long) docs.size());
        }
        // every allocation fails once; then all of them from some document on
        if (std::string(s.name) == "v1" || std::string(s.name) == "unlimited" || dash) {
            std::vector<doc> few = { { { small }, dash ? 40 : 12 }, { { im[1] }, 4 }, { { other }, dash ? 30 : 9 }, { { small }, 6 } };
            if (s.docs) few.push_back({ { small, other }, 5 });
            if (s.docs && !dash) few.push_back({ std::vector<image_u8>(16, small), 3 });   // larger than the cache as opened
            alone(e, few);
            // a new engine each time, whose buffers still have to grow
            const auto reopen = [&] {
                engine_close(e);
                e = engine_open(models + s.lm, models + s.mm, 0, err);
                CHECK(e != nullptr);
                return e != nullptr;
            };
            int n = 1;
            for (; reopen(); n++) {
                gpu_fail_in = n;
                const tally t = many(e, few, 3, 0);
                const bool hit = gpu_fail_in == 0;
                gpu_fail_in = 0;
                CHECK_EQ(t.right, few.size());
                if (!hit) { CHECK_EQ(t.right, few.size()); break; }
            }
            if (!e) continue;
            printf("%-10s %d allocations failed in turn\n", s.name, n - 1);
            for (size_t from = 0; from < few.size() && reopen(); from++) {
                const tally t = many(e, few, 3, 0, [&](size_t i) { if (i == from) gpu_fail_in = INT_MIN; });
                gpu_fail_in = 0;
                CHECK_EQ(t.wrong, (size_t) 0);
                const tally again = many(e, few, 3, 0);
                CHECK_EQ(again.right, few.size());
            }
            // every GPU job fails once in turn; then all of them from some document on
            int faults = 0;
            for (int n = 1; e; n++, faults++) {
                gpu_fault_in = n;
                const tally t = many(e, few, 3, 0);
                const bool hit = gpu_fault_in == 0;
                gpu_fault_in = 0;
                CHECK_EQ(t.right, few.size());
                if (!hit) break;
            }
            printf("%-10s %d GPU jobs failed in turn\n", s.name, faults);
            for (size_t from = 0; e && from < few.size(); from++) {
                const tally t = many(e, few, 3, 0, [&](size_t i) { if (i == from) gpu_fault_in = INT_MIN; });
                gpu_fault_in = 0;
                CHECK(t.wrong == 0 && t.faults >= few.size() - from && t.right + t.faults == few.size());
                const tally again = many(e, few, 3, 0);
                CHECK_EQ(again.right, few.size());
            }
        }
        if (e) engine_close(e);
        printf("%s done\n", s.name);
    }
    return test_result("gpu_many");
}
