// ocr-stats <page>... --lm <bf16.gguf> --mmproj <mmproj.gguf> --out <stats.gguf> [--counts file.tsv] [--mode name] [--prompt text] [--kv-f32 | --kv-f16]
// How strongly a model uses each input of its matrices, for a quantizer that weights its errors. A page is an image
// file, or a directory whose images in name order are the pages of one document.
//
// The model reads a page as ocr does, with its guard. Then the prompt and the text go through the decoder once more,
// and each matrix adds up the squares of its inputs over the positions; the matrices of a routed expert over the
// positions the router sent to it. The head, and the last layer but for its keys and values, count from the last
// position of the prompt on: what they compute before it reaches no output. A page that does not end by itself is
// left out.
//
// The file has the layout of llama.cpp's importance matrices: per matrix <name>.in_sum2 and <name>.counts, f32, a row
// per expert. --counts writes how many positions each expert got.
#include "dec.h"
#include "engine.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <string>
#include <vector>

using namespace eng;
namespace fs = std::filesystem;

namespace {

struct stat {
    uint32_t              width = 0;
    std::vector<double>   sum2;     // [matrices][width]
    std::vector<uint64_t> counts;   // per matrix
};

struct collector {
    decoder * d;
    gpu *     g;
    uint32_t  n_prompt = 0;
    std::map<std::string, stat> stats;
    std::vector<uint64_t> prompt, text;   // [layer][expert] positions
    std::vector<float>    x;
    std::vector<uint32_t> sel, row;

    stat & get(const std::string & name, uint32_t width, uint32_t n_mat) {
        stat & s = stats[name];
        s.width = width;
        s.sum2.resize((size_t) n_mat * width);
        s.counts.resize(n_mat);
        return s;
    }
    void add(stat & s, uint32_t mat, const float * v) {
        double * a = &s.sum2[(size_t) mat * s.width];
        for (uint32_t j = 0; j < s.width; j++) a[j] += (double) v[j] * v[j];
        s.counts[mat]++;
    }
    void add_rows(const std::string & name, uint32_t width, uint32_t first, uint32_t n) {
        stat & s = get(name, width, 1);
        for (uint32_t t = first; t < n; t++) add(s, 0, &x[(size_t) t * width]);
    }
    void operator()(dec_input what, uint32_t il, gbuf b, uint32_t rows, uint32_t width) {
        x.resize((size_t) rows * width);
        gpu_read(g, b, x.data(), x.size() * 4);
        const uint32_t n_layer = dec_n_layer(d), n_used = dec_n_used(d), n_expert = dec_n_expert(d);
        const uint32_t first = il + 1 >= n_layer ? n_prompt - 1 : 0;
        const std::string blk = "blk." + std::to_string(il) + ".";
        const bool moe = il >= dec_n_dense(d);
        const std::string sfx = moe ? "_shexp.weight" : ".weight";
        switch (what) {
            case DEC_IN_ATTN:
                add_rows(blk + "attn_q.weight", width, first, rows);
                for (const char * m : { "attn_k.weight", "attn_v.weight" }) add_rows(blk + m, width, 0, rows);
                break;
            case DEC_IN_ATTN_OUT: add_rows(blk + "attn_output.weight", width, first, rows); break;
            case DEC_IN_FFN_DOWN: add_rows(blk + "ffn_down" + sfx, width, first, rows); break;
            case DEC_IN_HEAD:     add_rows("output.weight", width, first, rows); break;
            case DEC_IN_FFN: {
                for (const char * m : { "ffn_up", "ffn_gate" }) add_rows(blk + m + sfx, width, first, rows);
                if (!moe) break;
                sel.resize((size_t) rows * n_used);
                gpu_read(g, dec_picks(d), sel.data(), sel.size() * 4);
                stat & s = get(blk + "ffn_up_exps.weight", width, n_expert);
                prompt.resize((size_t) n_layer * n_expert);
                text.resize(prompt.size());
                for (uint32_t t = first; t < rows; t++)
                    for (uint32_t k = 0; k < n_used; k++) {
                        const uint32_t e = sel[(size_t) t * n_used + k];
                        add(s, e, &x[(size_t) t * width]);
                        (t < n_prompt ? prompt : text)[(size_t) il * n_expert + e]++;
                    }
                stats[blk + "ffn_gate_exps.weight"] = s;
                break;
            }
            case DEC_IN_EXPERT_DOWN: {   // right after the DEC_IN_FFN of the layer: sel is its
                row.resize(sel.size());
                gpu_read(g, dec_picks_rows(d), row.data(), row.size() * 4);
                stat & s = get(blk + "ffn_down_exps.weight", width, n_expert);
                for (size_t i = (size_t) first * n_used; i < sel.size(); i++) add(s, sel[i], &x[(size_t) row[i] * width]);
                break;
            }
        }
    }
};

template <typename T> void put(std::string & s, T v) { s.append((const char *) &v, sizeof(v)); }
void put_str(std::string & s, const std::string & v) { put<uint64_t>(s, v.size()); s += v; }

bool write_stats(const std::string & path, const std::map<std::string, stat> & stats, const std::vector<std::string> & pages) {
    std::string head = "GGUF", data;
    put<uint32_t>(head, 3);
    put<uint64_t>(head, stats.size() * 2);
    put<uint64_t>(head, 4);
    put_str(head, "general.type"); put<uint32_t>(head, GGUF_STR); put_str(head, "imatrix");
    put_str(head, "imatrix.datasets"); put<uint32_t>(head, GGUF_ARR); put<uint32_t>(head, GGUF_STR); put<uint64_t>(head, pages.size());
    for (const std::string & p : pages) put_str(head, p);
    put_str(head, "imatrix.chunk_count"); put<uint32_t>(head, GGUF_U32); put<uint32_t>(head, (uint32_t) pages.size());
    put_str(head, "imatrix.chunk_size"); put<uint32_t>(head, GGUF_U32); put<uint32_t>(head, 1);
    const auto tensor = [&](const std::string & name, uint64_t width, uint64_t rows) {
        put_str(head, name);
        put<uint32_t>(head, 2);
        put<uint64_t>(head, width);
        put<uint64_t>(head, rows);
        put<uint32_t>(head, TENSOR_F32);
        put<uint64_t>(head, data.size());
    };
    const auto pad = [](std::string & s) { s.resize((s.size() + 31) / 32 * 32, '\0'); };
    for (const auto & it : stats) {
        const stat & s = it.second;
        tensor(it.first + ".in_sum2", s.width, s.counts.size());
        for (double v : s.sum2) put<float>(data, (float) v);
        pad(data);
        tensor(it.first + ".counts", 1, s.counts.size());
        for (uint64_t v : s.counts) put<float>(data, (float) v);
        pad(data);
    }
    pad(head);
    std::ofstream f(path, std::ios::binary);
    f << head << data;
    f.close();
    return (bool) f;
}

bool is_image(const fs::path & p) {
    std::string x = p.extension().string();
    std::transform(x.begin(), x.end(), x.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    return x == ".png" || x == ".jpg" || x == ".jpeg";
}

} // namespace

int main(int argc, char ** argv) {
    std::string lm, mmproj, mode, prompt, out, counts, err;
    std::vector<std::string> inputs, used;
    int kv_f16 = -1;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto val = [&]() -> const char * {
            if (i + 1 >= argc) { fprintf(stderr, "%s needs a value\n", a.c_str()); exit(2); }
            return argv[++i];
        };
        if (a == "--lm") lm = val();
        else if (a == "--mmproj") mmproj = val();
        else if (a == "--mode") mode = val();
        else if (a == "--prompt") prompt = val();
        else if (a == "--out") out = val();
        else if (a == "--counts") counts = val();
        else if (a == "--kv-f32") kv_f16 = 0;
        else if (a == "--kv-f16") kv_f16 = 1;
        else if (a[0] != '-') inputs.push_back(a);
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (inputs.empty() || lm.empty() || mmproj.empty() || out.empty()) {
        fprintf(stderr, "usage: %s <image or directory>... --lm <bf16.gguf> --mmproj <mmproj.gguf> --out <stats.gguf> [--counts file.tsv] [--mode name] [--prompt text] [--kv-f32 | --kv-f16]\n", argv[0]);
        return 2;
    }
    engine * e = engine_open(lm, mmproj, 0, err, kv_f16);
    if (!e) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
    ocr_params par = engine_defaults(e);
    if (!mode.empty() && !engine_mode(e, mode, par, err)) { fprintf(stderr, "%s\n", err.c_str()); return 2; }
    if (!prompt.empty()) par.prompt = par.prompt_pages = prompt;

    decoder * d = engine_decoder(e);
    collector c;
    c.d = d;
    c.g = engine_gpu(e);
    std::vector<float> last(dec_n_vocab(d)), again(last.size());
    bool ok = true;
    printf("%-32s %7s %7s  %s\n", "page", "prompt", "text", "replay");
    for (const std::string & in : inputs) {
        std::vector<fs::path> files = { in };
        if (fs::is_directory(in)) {
            files.clear();
            for (const auto & f : fs::directory_iterator(in)) if (is_image(f.path())) files.push_back(f.path());
            std::sort(files.begin(), files.end());
        }
        const fs::path clean = fs::path(in).lexically_normal();
        const std::string name = (clean.has_filename() ? clean : clean.parent_path()).filename().string();
        std::vector<image_u8> pages(files.size());
        bool run = !files.empty();
        if (!run) err = "no images";
        for (size_t i = 0; i < files.size() && run; i++) run = image_load(files[i].string(), pages[i], err, engine_orient(e));
        ocr_result r;
        if (!run || !engine_ocr_pages(e, pages, par, r, err)) { fprintf(stderr, "%s: %s\n", name.c_str(), err.c_str()); ok = false; continue; }
        if (r.hit_limit) { printf("%-32s %7d %7zu  left out: the text did not end by itself\n", name.c_str(), r.n_prompt, r.ids.size()); fflush(stdout); continue; }
        gpu_read(c.g, dec_logits(d), last.data(), last.size() * 4);

        c.n_prompt = (uint32_t) r.n_prompt;
        dec_watch(d, std::ref(c));
        const bool replayed = engine_replay(e, { r.ids.begin(), r.ids.end() - 1 }, err);
        dec_watch(d, nullptr);
        if (!replayed) { fprintf(stderr, "%s: %s\n", name.c_str(), err.c_str()); return 1; }   // the sums hold a part of the page
        // the pass has to end in the bits the decode steps ended in
        gpu_read(c.g, dec_logits(d), again.data(), again.size() * 4);
        const bool same = !memcmp(last.data(), again.data(), last.size() * 4);
        ok = ok && same;
        printf("%-32s %7d %7zu  %s\n", name.c_str(), r.n_prompt, r.ids.size(), same ? "same bits" : "OTHER BITS");
        fflush(stdout);
        used.push_back(name);
    }
    if (used.empty()) { fprintf(stderr, "no page was read\n"); return 1; }
    for (const auto & it : c.stats)
        for (double v : it.second.sum2) if (!std::isfinite(v)) { fprintf(stderr, "%s has an input that is not finite\n", it.first.c_str()); return 1; }

    const uint32_t n_expert = dec_n_expert(d);
    printf("\npositions an expert got, %zu pages\n%5s %9s %9s %9s  %4s %5s %6s\n", used.size(), "layer", "least", "median", "most", "none", "< 100", "< 1000");
    for (uint32_t il = dec_n_dense(d); il < dec_n_layer(d); il++) {
        std::vector<uint64_t> n = c.stats["blk." + std::to_string(il) + ".ffn_up_exps.weight"].counts;
        std::sort(n.begin(), n.end());
        const auto below = [&](uint64_t v) { return (long) (std::lower_bound(n.begin(), n.end(), v) - n.begin()); };
        printf("%5u %9llu %9llu %9llu  %4ld %5ld %6ld\n", il, (unsigned long long) n[0], (unsigned long long) n[n.size() / 2], (unsigned long long) n.back(), below(1), below(100), below(1000));
    }
    if (!counts.empty()) {
        std::ofstream f(counts);
        f << "layer\texpert\tprompt\ttext\n";
        for (size_t i = (size_t) dec_n_dense(d) * n_expert; i < c.prompt.size(); i++)
            f << i / n_expert << '\t' << i % n_expert << '\t' << c.prompt[i] << '\t' << c.text[i] << '\n';
    }
    if (!write_stats(out, c.stats, used)) { fprintf(stderr, "cannot write %s\n", out.c_str()); ok = false; }
    engine_close(e);
    return ok ? 0 : 1;
}
