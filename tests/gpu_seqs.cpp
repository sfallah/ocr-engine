// Several sequences in one decode step: every page gets the logits, bit for bit, and the tokens it gets alone, whatever
// shares its steps. Pages of different lengths, in changing order, joining and leaving on the way.
#include "dec.h"
#include "engine.h"
#include "image.h"
#include "test.h"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <random>

using namespace eng;

namespace {

struct page {
    image_u8             img;
    std::vector<int32_t> ids;
    std::vector<uint64_t> hash;   // of the logits each token after the first was chosen from, read alone
};

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// the prompt of the page in the decoder's own sequence, and its first token
int32_t start(engine * e, const page & p) {
    ocr_params q = engine_defaults(e);
    q.max_new_tokens = 0;
    ocr_result r;
    std::string err;
    CHECK(engine_ocr(e, p.img, q, r, err));
    return dec_next(engine_decoder(e), nullptr, 0);
}

uint64_t hash(gpu * g, gbuf b, size_t row, size_t n) {
    std::vector<float> x(n);
    gpu_read(g, { b.id, b.offset + row * n * 4 }, x.data(), n * 4);
    return fnv1a(x.data(), n * 4);
}

struct timing { double all = 0, full = 0; size_t steps = 0, tokens = 0, full_steps = 0; };   // full: the steps with every place taken

struct run { dec_seq * s; const page * p; size_t at; };

// the pages over `slots` sequences, the next page joins where one ended; with check the logits are compared
timing together(engine * e, std::vector<const page *> todo, uint32_t slots, size_t limit, bool check, double * stages = nullptr) {
    decoder * d = engine_decoder(e);
    gpu * g = engine_gpu(e);
    const size_t v = dec_n_vocab(d);
    std::vector<run> runs;
    std::vector<dec_seq *> free;
    for (uint32_t i = 0; i < slots; i++) free.push_back(dec_seq_open(d));
    size_t wrong = 0, n = 0;
    timing t;
    while (runs.size() || todo.size()) {
        while (free.size() && todo.size()) {
            const page * p = todo.back();
            todo.pop_back();
            const int32_t first = start(e, *p);
            wrong += p->ids.size() && first != p->ids[0];
            dec_seq_swap(d, free.back());
            runs.push_back({ free.back(), p, 1 });
            free.pop_back();
            if (check && n % 3) break;   // not all at once
        }
        if (check) std::rotate(runs.begin(), runs.begin() + n % runs.size(), runs.end());
        std::vector<dec_seq *> s;
        for (const run & r : runs) s.push_back(r.s);
        std::vector<int32_t> id(s.size());
        const double t0 = now();
        if (stages) dec_profile(d, true);
        dec_seqs_next(d, s.data(), (uint32_t) s.size(), nullptr, id.data());
        const double took = now() - t0;
        t.all += took;
        if (s.size() == slots) { t.full += took; t.full_steps++; }
        if (stages) {
            for (int k = 0; k < DEC_T_COUNT; k++) stages[k] += dec_profile_ms(d, (dec_stage) k);
            dec_profile(d, false);
        }
        t.steps++; t.tokens += s.size(); n++;
        for (size_t i = 0; i < runs.size(); i++) {
            const bool known = runs[i].p->ids.size() > 0;   // else the page ends where it ends
            wrong += known && id[i] != runs[i].p->ids[runs[i].at];
            if (!known && id[i] == 1) runs[i].at = limit;
            if (check && hash(g, s.size() > 1 ? dec_seqs_logits(d) : dec_logits(d), s.size() > 1 ? i : 0, v) != runs[i].p->hash[runs[i].at - 1] && !wrong++)
                printf("first other logits: token %zu of a page, row %zu of %zu, step %zu\n", runs[i].at, i, s.size(), n);
            runs[i].at++;
        }
        for (size_t i = runs.size(); i-- > 0;) {
            const size_t n_ids = runs[i].p->ids.size();
            if (runs[i].at < (n_ids ? std::min(limit, n_ids) : limit)) continue;
            free.push_back(runs[i].s);
            runs.erase(runs.begin() + i);
        }
    }
    for (dec_seq * s : free) dec_seq_close(d, s);
    CHECK_EQ(wrong, (size_t) 0);
    return t;
}

void model(const std::string & name, const std::string & lm, const std::string & mm, const std::string & eval, int kv16, size_t limit) {
    std::string err;
    engine * e = engine_open(lm, mm, 0, err, kv16);
    CHECK(e != nullptr);
    if (!e) { fprintf(stderr, "%s\n", err.c_str()); return; }
    decoder * d = engine_decoder(e);
    gpu * g = engine_gpu(e);
    std::vector<page> pages(4);
    const char * files[] = { "webpage-tall.png", "test-multi-grid.jpg", "test-1-positive.png", "paper-tables.png" };
    for (size_t k = 0; k < pages.size(); k++) {
        page & p = pages[k];
        CHECK(image_load(eval + files[k], p.img, err));
        for (bool check : { false, true }) {
            std::vector<int32_t> ids = { start(e, p) };
            while (ids.size() < limit && ids.back() != 1) {
                ids.push_back(dec_next(d, nullptr, 0));
                if (check) p.hash.push_back(hash(g, dec_logits(d), 0, dec_n_vocab(d)));
            }
            if (!check) p.ids = ids;
            else CHECK(p.ids == ids);
        }
    }
    std::vector<const page *> mix, many;
    for (int k = 0; k < 2; k++) for (const page & p : pages) mix.push_back(&p);
    for (int k = 0; k < 5; k++) for (const page & p : pages) many.push_back(&p);
    together(e, mix, 6, limit, true);                        // places taken over by the next page
    together(e, many, 20, std::min<size_t>(limit, 40), true);   // past the 16 rows of the small tiles
    engine_close(e);
}

// the pages of a folder, each once, over 1 to 16 places, and where the time of a step goes; no page twice, since copies
// in step pick the same experts
void speed(const std::string & lm, const std::string & mm, const std::string & dir, size_t n_pages, std::vector<uint32_t> places, bool brief) {
    std::string err;
    engine * e = engine_open(lm, mm, 0, err, 1);
    CHECK(e != nullptr);
    if (!e) return;
    decoder * d = engine_decoder(e);
    std::vector<std::string> files;
    for (const auto & f : std::filesystem::directory_iterator(dir)) files.push_back(f.path().string());
    std::sort(files.begin(), files.end());
    std::mt19937 rng(1);
    for (size_t i = files.size(); i > 1; i--) std::swap(files[i - 1], files[rng() % i]);
    std::vector<page> pages;
    const size_t limit = 3000;
    for (const std::string & f : files) {
        page p;
        if (pages.size() == n_pages || !image_load(f, p.img, err)) continue;
        if (places[0] != 1) { pages.push_back(std::move(p)); continue; }   // no tokens to compare with
        p.ids = { start(e, p) };
        while (p.ids.size() < limit && p.ids.back() != 1) p.ids.push_back(dec_next(d, nullptr, 0));
        if (p.ids.size() < limit) pages.push_back(std::move(p));
        else printf("left out, it does not end: %s\n", f.c_str());
    }
    std::vector<const page *> all;
    size_t tokens = 0;
    for (const page & p : pages) { all.push_back(&p); tokens += p.ids.size(); }
    printf("%zu pages, %zu tokens\n", pages.size(), tokens);
    std::vector<std::vector<double>> stages;
    for (uint32_t slots : places) {
        const timing t = brief ? timing() : together(e, all, slots, limit, false);
        if (!brief) printf("%2u places %5.0f tok/s, %5.2f ms a step while full (%zu steps); %5.0f tok/s in all\n", slots, slots * t.full_steps / t.full, t.full / t.full_steps * 1e3,
               t.full_steps, t.tokens / t.all);
        std::vector<double> ms(DEC_T_COUNT);
        const timing q = together(e, { all.begin(), all.begin() + std::min<size_t>(slots, all.size()) }, slots, 150, false, ms.data());
        for (double & x : ms) x /= q.steps;
        const timing w = together(e, { all.begin(), all.begin() + std::min<size_t>(slots, all.size()) }, slots, 150, false);
        double sum = 0;
        for (double x : ms) sum += x;
        printf("          the first 150 steps: %.2f ms a step, %.2f while full (%zu), the stages below add up to %.2f\n", w.all / w.steps * 1e3, w.full / w.full_steps * 1e3, w.full_steps, sum);
        stages.push_back(ms);
    }
    printf("ms a step with a sync after every stage, at these places\n");
    for (int k = 0; k < DEC_T_COUNT; k++) {
        printf("  %-28s", dec_stage_name((dec_stage) k));
        for (const auto & ms : stages) printf(" %7.3f", ms[k]);
        printf("\n");
    }
    engine_close(e);
}

} // namespace

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const std::string m = test_arg(argc, argv, 1) + "/", eval = test_arg(argc, argv, 2) + "/image/eval/";
    const std::string ds = m + "deepseek-ai/", bd = m + "baidu/";
    const size_t limit = argc > 3 ? atoi(argv[3]) : 4096;
    const std::string only = argc > 4 ? argv[4] : "";
    if (argc > 6) {   // <limit> <decoder> <folder> <pages> [places ...]; limit > 0: the first 150 steps only
        std::vector<uint32_t> places;
        for (int i = 7; i < argc; i++) places.push_back(atoi(argv[i]));
        if (places.empty()) places = { 1, 2, 4, 8, 16 };
        speed(m + only, ds + "mmproj-deepseek-ocr-bf16.gguf", argv[5], atoi(argv[6]), places, limit > 0);
        return test_result("gpu_seqs");
    }
    const auto want = [&](const char * n) { return only.empty() || only == n; };
    if (want("v1")) model("v1", ds + "deepseek-ocr-bf16.gguf", ds + "mmproj-deepseek-ocr-bf16.gguf", eval, 1, limit);
    if (only == "v1-f32") model("v1-f32", ds + "deepseek-ocr-bf16.gguf", ds + "mmproj-deepseek-ocr-bf16.gguf", eval, 0, limit);
    if (want("unlimited")) model("unlimited", bd + "unlimited-ocr-bf16.gguf", bd + "mmproj-unlimited-ocr-bf16.gguf", eval, 1, limit);
    if (want("v1-q4m")) model("v1-q4m", ds + "deepseek-ocr-q4m.gguf", ds + "mmproj-deepseek-ocr-bf16.gguf", eval, 1, limit);
    return test_result("gpu_seqs");
}
