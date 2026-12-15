// ocr-compare <page>... --ref <bf16.gguf> --lm <quantized.gguf> [--lm ...] --mmproj <mmproj.gguf> [--mode name] [--prompt text]
//     [--guard n] [--kv-f32 | --kv-f16] [--out dir] [--no-text]
// How far quantized weights move a language model. A page is an image file, or a directory whose images in name order
// are the pages of one document.
//
// 1. Per token. The reference file reads the page as ocr does, with its guard. All files then step through that text
// together, and every position compares their logits, which no guard has touched:
//   KL       sum of p_ref * log(p_ref / p), in nats: mean, 99th percentile, largest
//   top      positions with the reference's most likely token; margin: the reference's lead (logits) of its first over
//            its second token, the largest where the top token differs
//   nll      mean -log p of the reference text, and what it is for the reference itself
//   experts  (position, MoE layer) pairs with the same set of experts, over the generated positions
// 2. Finished text. Every file reads the page on its own with the guard: tokens, the first that differs, and the
// character error rate against the reference's text. LIMIT marks an output that did not end by itself.
//
// --out writes every position (tsv) and every text.
#include "dec.h"
#include "engine.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace eng;
namespace fs = std::filesystem;

namespace {

struct model {
    std::string name;
    engine *    e = nullptr;
    decoder *   d = nullptr;
    gpu *       g = nullptr;
    std::vector<float>    logits;
    std::vector<double>   logp;
    std::vector<uint64_t> experts;   // per MoE layer, one bit each
    size_t top = 0;
};

struct row {
    int32_t id;
    size_t  top_ref, top;
    double  margin, kl, logp_ref, logp;
    int     same, layers;   // MoE layers with the same experts, of layers
};

struct text_row { size_t n_ref, n, first, edits, chars; bool same, limit; };

// the logits and experts of the position the last dec_next computed
void read(model & m, bool step) {
    gpu_read(m.g, dec_logits(m.d), m.logits.data(), m.logits.size() * 4);
    m.top = std::max_element(m.logits.begin(), m.logits.end()) - m.logits.begin();
    const double best = m.logits[m.top];
    double sum = 0;
    for (float v : m.logits) sum += std::exp(v - best);
    const double log_sum = std::log(sum);
    for (size_t i = 0; i < m.logits.size(); i++) m.logp[i] = m.logits[i] - best - log_sum;
    m.experts.clear();
    for (uint32_t il = 0; step && il < dec_n_layer(m.d); il++) {
        const gbuf b = dec_layer_picks(m.d, il, 1);
        if (!b.id) continue;
        uint32_t sel[8];
        gpu_read(m.g, b, sel, dec_n_used(m.d) * 4);
        uint64_t set = 0;
        for (uint32_t k = 0; k < dec_n_used(m.d); k++) set |= 1ull << sel[k];
        m.experts.push_back(set);
    }
}

double margin(const model & m) {
    float second = -INFINITY;
    for (size_t i = 0; i < m.logits.size(); i++) if (i != m.top) second = std::max(second, m.logits[i]);
    return (double) m.logits[m.top] - second;
}

row compare(const model & ref, const model & m, int32_t id) {
    row r = { id, ref.top, m.top, margin(ref), 0, ref.logp[id], m.logp[id], 0, (int) ref.experts.size() };
    for (size_t i = 0; i < ref.logp.size(); i++) r.kl += std::exp(ref.logp[i]) * (ref.logp[i] - m.logp[i]);
    for (size_t i = 0; i < ref.experts.size(); i++) r.same += ref.experts[i] == m.experts[i];
    return r;
}

std::vector<uint32_t> code_points(const std::string & s) {
    std::vector<uint32_t> v;
    for (unsigned char c : s) {
        if ((c & 0xc0) == 0x80 && !v.empty()) v.back() = v.back() << 8 | c;
        else v.push_back(c);
    }
    return v;
}

size_t edit_distance(const std::vector<uint32_t> & a, const std::vector<uint32_t> & b) {
    std::vector<size_t> d(b.size() + 1);
    for (size_t j = 0; j <= b.size(); j++) d[j] = j;
    for (size_t i = 1; i <= a.size(); i++) {
        size_t diag = d[0];
        d[0] = i;
        for (size_t j = 1; j <= b.size(); j++) {
            const size_t up = d[j];
            d[j] = std::min({ up + 1, d[j - 1] + 1, diag + (a[i - 1] != b[j - 1]) });
            diag = up;
        }
    }
    return d[b.size()];
}

void print_tokens(const std::string & page, const std::string & file, const std::vector<row> & rows) {
    std::vector<double> kl;
    double sum = 0, nll_ref = 0, nll = 0, worst = 0;
    size_t top = 0, same = 0, layers = 0;
    for (const row & r : rows) {
        kl.push_back(r.kl);
        sum += r.kl; nll_ref -= r.logp_ref; nll -= r.logp;
        if (r.top == r.top_ref) top++;
        else worst = std::max(worst, r.margin);
        same += r.same; layers += r.layers;
    }
    std::sort(kl.begin(), kl.end());
    const double n = (double) rows.size();
    printf("%-28s %-28s %6zu  %.2e %.2e %.2e  %7.3f%% %4zu %7.3f  %.5f %.5f  %7.3f%%\n", page.c_str(), file.c_str(), rows.size(), sum / n,
           kl[(size_t) std::ceil(0.99 * n) - 1], kl.back(), 100 * top / n, rows.size() - top, worst, nll_ref / n, nll / n, layers ? 100.0 * same / layers : 100.0);
}

void print_text(const std::string & page, const std::string & file, const text_row & t) {
    printf("%-28s %-28s %6zu %6zu  %-6s %6s  %.4f%s%s\n", page.c_str(), file.c_str(), t.n_ref, t.n, t.same ? "same" : "other", t.same ? "-" : std::to_string(t.first).c_str(),
           t.chars ? (double) t.edits / t.chars : (double) (t.edits > 0), t.limit ? "  LIMIT" : "", t.n <= 1 && t.n_ref > 1 ? "  EMPTY" : "");
}

bool is_image(const fs::path & p) {
    std::string x = p.extension().string();
    std::transform(x.begin(), x.end(), x.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    return x == ".png" || x == ".jpg" || x == ".jpeg";
}

} // namespace

int main(int argc, char ** argv) {
    std::string ref, mmproj, mode, prompt, out, err;
    std::vector<std::string> lms, inputs;
    int guard = -1, kv_f16 = -1;
    bool text = true;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto val = [&]() -> const char * {
            if (i + 1 >= argc) { fprintf(stderr, "%s needs a value\n", a.c_str()); exit(2); }
            return argv[++i];
        };
        if (a == "--ref") ref = val();
        else if (a == "--lm") lms.push_back(val());
        else if (a == "--mmproj") mmproj = val();
        else if (a == "--mode") mode = val();
        else if (a == "--prompt") prompt = val();
        else if (a == "--guard") guard = atoi(val());
        else if (a == "--out") out = val();
        else if (a == "--kv-f32") kv_f16 = 0;
        else if (a == "--kv-f16") kv_f16 = 1;
        else if (a == "--no-text") text = false;
        else if (a[0] != '-') inputs.push_back(a);
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (inputs.empty() || ref.empty() || lms.empty() || mmproj.empty()) {
        fprintf(stderr, "usage: %s <image or directory>... --ref <bf16.gguf> --lm <quantized.gguf> [--lm ...] --mmproj <mmproj.gguf> [--mode name] [--prompt text] [--guard n] [--kv-f32 | --kv-f16] [--out dir] [--no-text]\n", argv[0]);
        return 2;
    }
    if (!out.empty()) fs::create_directories(out);

    std::vector<model> ms;   // the reference first
    std::vector<std::string> paths = { ref };
    paths.insert(paths.end(), lms.begin(), lms.end());
    for (const std::string & p : paths) {
        model m;
        m.name = fs::path(p).stem().string();
        m.e = engine_open(p, mmproj, 0, err, kv_f16);
        if (!m.e) { fprintf(stderr, "%s: %s\n", p.c_str(), err.c_str()); return 1; }
        m.d = engine_decoder(m.e);
        m.g = engine_gpu(m.e);
        dec_keep_picks(m.d);
        m.logits.resize(dec_n_vocab(m.d));
        m.logp.resize(m.logits.size());
        ms.push_back(std::move(m));
    }
    ocr_params par = engine_defaults(ms[0].e);
    if (!mode.empty() && !engine_mode(ms[0].e, mode, par, err)) { fprintf(stderr, "%s\n", err.c_str()); return 2; }
    if (!prompt.empty()) par.prompt = par.prompt_pages = prompt;
    if (guard >= 0) par.guard.n = guard;

    std::vector<std::vector<row>> all(ms.size());
    std::vector<std::string> names;
    std::vector<std::vector<text_row>> texts;
    bool ok = true;
    printf("%-28s %-28s %6s  %-8s %-8s %-8s  %8s %4s %7s  %-7s %-7s  %8s\n", "page", "file", "tokens", "KL mean", "KL 99%", "KL max", "same top", "diff", "margin", "nll ref", "nll", "experts");
    for (const std::string & in : inputs) {
        std::vector<fs::path> files = { in };
        if (fs::is_directory(in)) {
            files.clear();
            for (const auto & f : fs::directory_iterator(in)) if (is_image(f.path())) files.push_back(f.path());
            std::sort(files.begin(), files.end());
        }
        const fs::path clean = fs::path(in).lexically_normal();
        const std::string name = (clean.has_filename() ? clean : clean.parent_path()).filename().string();
        const auto failed = [&](const std::string & why) { fprintf(stderr, "%s: %s\n", name.c_str(), why.c_str()); ok = false; };
        std::vector<image_u8> pages(files.size());
        bool loaded = !files.empty();
        if (!loaded) err = "no images";
        for (size_t i = 0; i < files.size() && loaded; i++) loaded = image_load(files[i].string(), pages[i], err, engine_orient(ms[0].e));
        ocr_result want;
        if (!loaded || !engine_ocr_pages(ms[0].e, pages, par, want, err)) { failed(err); continue; }

        ocr_params prefill = par;
        prefill.max_new_tokens = 0;
        bool ran = true;
        for (model & m : ms) {
            ocr_result r;
            if (ran && !engine_ocr_pages(m.e, pages, prefill, r, err)) { failed(m.name + ": " + err); ran = false; }
        }
        if (!ran) continue;
        std::vector<std::vector<row>> rows(ms.size());
        size_t forced = 0;
        for (size_t i = 0; i < want.ids.size(); i++) {
            for (model & m : ms) {
                dec_next(m.d, nullptr, 0);   // computes the position of the token before
                read(m, i > 0);
                dec_replace(m.d, want.ids[i]);
            }
            forced += (int32_t) ms[0].top != want.ids[i];
            for (size_t k = 1; k < ms.size(); k++) rows[k].push_back(compare(ms[0], ms[k], want.ids[i]));
        }
        for (size_t k = 1; k < ms.size(); k++) {
            print_tokens(name, ms[k].name, rows[k]);
            all[k].insert(all[k].end(), rows[k].begin(), rows[k].end());
            if (out.empty()) continue;
            std::ofstream f(fs::path(out) / (name + "." + ms[k].name + ".tsv"));
            f.precision(9);
            f << "position\tid\ttop_ref\ttop\tmargin_ref\tkl\tlogp_ref\tlogp\tsame_experts\tlayers\n";
            for (size_t i = 0; i < rows[k].size(); i++) {
                const row & r = rows[k][i];
                f << i << '\t' << r.id << '\t' << r.top_ref << '\t' << r.top << '\t' << r.margin << '\t' << r.kl << '\t' << r.logp_ref << '\t' << r.logp << '\t' << r.same << '\t' << r.layers << '\n';
            }
        }
        if (forced) printf("%-28s the guard chose %zu tokens of the reference text\n", name.c_str(), forced);
        if (want.hit_limit) printf("%-28s the reference text did not end by itself\n", name.c_str());
        fflush(stdout);
        if (!out.empty()) std::ofstream(fs::path(out) / (name + "." + ms[0].name + ".txt"), std::ios::binary) << want.text;
        if (!text) continue;

        const std::vector<uint32_t> a = code_points(want.text);
        std::vector<text_row> ts(ms.size());
        for (size_t k = 1; k < ms.size() && ran; k++) {
            ocr_result r;
            if (!engine_ocr_pages(ms[k].e, pages, par, r, err)) { failed(ms[k].name + ": " + err); ran = false; break; }
            size_t first = 0;
            while (first < r.ids.size() && first < want.ids.size() && r.ids[first] == want.ids[first]) first++;
            ts[k] = { want.ids.size(), r.ids.size(), first, edit_distance(a, code_points(r.text)), a.size(), r.ids == want.ids, r.hit_limit };
            if (!out.empty()) std::ofstream(fs::path(out) / (name + "." + ms[k].name + ".txt"), std::ios::binary) << r.text;
        }
        if (ran) { names.push_back(name); texts.push_back(ts); }
    }
    for (size_t k = 1; k < ms.size(); k++) if (!all[k].empty()) print_tokens("ALL", ms[k].name, all[k]);

    if (!texts.empty()) {
        printf("\n%-28s %-28s %6s %6s  %-6s %6s  %s\n", "page", "file", "ref", "tokens", "ids", "first", "CER to ref");
        for (size_t i = 0; i < texts.size(); i++) for (size_t k = 1; k < ms.size(); k++) print_text(names[i], ms[k].name, texts[i][k]);
        for (size_t k = 1; k < ms.size(); k++) {
            size_t same = 0, limit = 0, edits = 0, chars = 0;
            for (const auto & t : texts) { same += t[k].same; limit += t[k].limit; edits += t[k].edits; chars += t[k].chars; }
            printf("%-28s %-28s same ids on %zu of %zu, %zu at the limit, CER %.4f\n", "ALL", ms[k].name.c_str(), same, texts.size(), limit, chars ? (double) edits / chars : 0.0);
        }
    }
    for (model & m : ms) engine_close(m.e);
    return ok ? 0 : 1;
}
