// The sliding window of Unlimited-OCR. The keys a position attends to, read off the computation: NaN in a key or
// value reaches exactly the queries that use it. One pass over prompt + generated tokens and real decoding against
// the HF dumps of two pages. The ring cache: every decode step against that pass, bit for bit, and a sequence that
// runs to the end of the context. A document longer than the cache a decoder opened with.
#include "dec.h"
#include "guard.h"
#include "npy.h"
#include "plan.h"
#include "test.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>

using namespace eng;

namespace {

const int32_t image_token = 128815, eos = 1;
const ngram_guard release_guard = { 35, 128, {} };   // of the release, over prompt + output
// A stage from the HF input, the logits of the chained pass, and the top-2 margin below which HF's own choice of a
// token is within what the logits agree to.
const double tol = 1e-5, tol_logits = 3e-4, small_margin = 1e-3;

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// of the bits of n floats, n even
uint64_t fnv(const float * x, size_t n) {
    uint64_t h = 1469598103934665603ull, w;
    for (size_t i = 0; i < n; i += 2) {
        memcpy(&w, x + i, 8);
        h = (h ^ w) * 1099511628211ull;
    }
    return h;
}

gbuf row_at(gbuf b, size_t row, size_t c) { return { b.id, b.offset + row * c * 4 }; }

std::string numbered(const char * prefix, size_t i, const char * suffix) {
    char b[8];
    snprintf(b, sizeof b, "%02zu", i);
    return std::string(prefix) + b + suffix;
}

struct diff { double rel, max_abs; };

// relative L2 and largest difference of n rows of c values, over the rows that are not skipped
diff compare(const float * a, const float * ref, size_t n, size_t c, const char * skip) {
    double mx = 0, num = 0, den = 0;
    for (size_t i = 0; i < n * c; i++) {
        if (skip && skip[i / c]) continue;
        const double d = (double) a[i] - ref[i];
        mx = std::max(mx, std::fabs(d));
        num += d * d;
        den += (double) ref[i] * ref[i];
    }
    return { den > 0 ? std::sqrt(num / den) : std::sqrt(num), mx };
}

// Positions whose experts in the last routing are not the ones HF picked there, none for a layer without a gate.
// Where the last score picked and the first one left out tie, HF's own passes pick differently.
std::vector<char> other_experts(gpu * g, decoder * d, const npy_array & hf, size_t n) {
    std::vector<char> other(n, 0);
    if (hf.shape.size() != 2 || hf.shape[0] != n) return other;
    const size_t k = hf.shape[1];
    std::vector<uint32_t> sel(n * k);
    gpu_read(g, dec_picks(d), sel.data(), sel.size() * 4);
    for (size_t t = 0; t < n; t++) {
        uint64_t ours = 0, theirs = 0;
        for (size_t i = 0; i < k; i++) {
            ours |= 1ull << sel[t * k + i];
            theirs |= 1ull << hf.as<int64_t>()[t * k + i];
        }
        other[t] = ours != theirs;
    }
    return other;
}

struct page {
    std::string name, dir;
    std::vector<int32_t> prompt, gen;   // gen: of the HF run
    prompt_plan plan;
    gbuf global, tiles;
    std::vector<uint64_t> hash;         // of the logits each generated token was chosen from here
};

bool load_page(gpu * g, const std::string & dir, size_t c, page & p) {
    npy_array ids, gen, crop, global, tiles;
    if (!npy_load(dir + "prompt_token_ids.npy", ids) || !npy_load(dir + "generated_token_ids.npy", gen) || !npy_load(dir + "proj_out.npy", global)) return false;
    p.dir = dir;
    for (size_t i = 0; i < ids.count(); i++) p.prompt.push_back((int32_t) ids.as<int64_t>()[i]);
    for (size_t i = 0; i < gen.count(); i++) p.gen.push_back((int32_t) gen.as<int64_t>()[i]);
    // a single view is dumped without its 1 x 1 grid
    const bool grid = npy_load(dir + "images_spatial_crop.npy", crop);
    const view_layout v = { 1024, 640, true, grid ? (int) crop.as<int64_t>()[0] : 1, grid ? (int) crop.as<int64_t>()[1] : 1 };
    const auto first = std::find(p.prompt.begin(), p.prompt.end(), image_token), last = std::find(p.prompt.rbegin(), p.prompt.rend(), image_token).base();
    std::string err;
    if (first == p.prompt.end() || !build_prompt(p.prompt[0], image_token, { p.prompt.begin() + 1, first }, { last, p.prompt.end() }, &v, p.plan, err) ||
        p.plan.ids != p.prompt || global.count() != (size_t) p.plan.n_global * p.plan.n_global * c) return false;
    p.global = gpu_alloc(g, dec_rows(global.count() / c) * c * 4);
    gpu_write(g, p.global, global.data.data(), global.count() * 4);
    if (p.plan.n_local) {
        const size_t n = (size_t) v.cols * v.rows * p.plan.n_local * p.plan.n_local;
        if (!npy_load(dir + "tile_proj_out.npy", tiles) || tiles.count() != n * c) return false;
        p.tiles = gpu_alloc(g, dec_rows(n) * c * 4);
        gpu_write(g, p.tiles, tiles.data.data(), tiles.count() * 4);
    }
    return true;
}

// the prompt followed by the tokens that were generated, all but the last
prompt_plan forced_plan(const page & p, const std::vector<int32_t> & gen) {
    prompt_plan f = p.plan;
    for (size_t i = 0; i + 1 < gen.size(); i++) {
        f.ids.push_back(gen[i]);
        f.slots.push_back({ SLOT_TOKEN, gen[i] });
    }
    return f;
}

// Greedy decoding of a prefilled sequence under the release's guard. step(i, id, banned) runs while the logits token i
// was chosen from are in place. endless: the end token is banned and decoding goes on until the decoder ends it.
typedef std::function<void(size_t, int32_t, const std::vector<int32_t> &)> step_fn;

std::vector<int32_t> decode(decoder * d, const page & p, size_t max_new, bool endless, const step_fn & step) {
    std::vector<int32_t> hist = p.prompt, out, banned;
    while (out.size() < max_new) {
        ngram_banned(release_guard, hist.data(), hist.size(), banned);
        if (endless && !std::binary_search(banned.begin(), banned.end(), eos)) banned.insert(std::lower_bound(banned.begin(), banned.end(), eos), eos);
        const int32_t id = dec_next(d, banned.data(), banned.size());
        if (id < 0) break;
        step(out.size(), id, banned);
        out.push_back(id);
        hist.push_back(id);
        if (id == eos) break;
    }
    return out;
}

// row(r, logits) for the n positions from `first` on of the last prefill of d, which keeps its stages
void head_rows(gpu * g, decoder * d, size_t n_all, size_t first, size_t n, const std::function<void(size_t, const float *)> & row) {
    const size_t chunk = 256, c = dec_n_embd(d), n_vocab = dec_n_vocab(d);
    const gbuf bn = gpu_alloc(g, (n_all + 16) * c * 4), bl = gpu_alloc(g, chunk * n_vocab * 4);
    std::vector<float> logits(chunk * n_vocab);
    dec_final_norm(d, dec_hidden(d, dec_n_layer(d) - 1), bn, (uint32_t) n_all);
    for (size_t r = 0; r < n; r += chunk) {
        const size_t nr = std::min(chunk, n - r);
        dec_head(d, row_at(bn, first + r, c), bl, (uint32_t) nr);
        gpu_read(g, bl, logits.data(), nr * n_vocab * 4);
        for (size_t i = 0; i < nr; i++) row(r + i, &logits[i * n_vocab]);
    }
    gpu_free(g, bn);
    gpu_free(g, bl);
}

// NaN in rows of the cache, and the rows as they were
struct poison {
    gpu * g;
    decoder * d;
    size_t c;
    std::vector<float> nan;
    std::vector<std::pair<gbuf, std::vector<float>>> saved;

    poison(gpu * g, decoder * d) : g(g), d(d), c(dec_n_embd(d)), nan(c, NAN) {}
    void put(uint32_t il, bool values, uint32_t row) {
        const gbuf b = row_at(dec_cache(d, il, values), row, c);
        saved.push_back({ b, std::vector<float>(c) });
        gpu_read(g, b, saved.back().second.data(), c * 4);
        gpu_write(g, b, nan.data(), c * 4);
    }
    void all_layers(uint32_t row) {
        for (uint32_t il = 0; il < dec_n_layer(d); il++) for (int values = 0; values < 2; values++) put(il, values, row);
    }
    void restore() {
        for (const auto & s : saved) gpu_write(g, s.first, s.second.data(), c * 4);
        saved.clear();
    }
};

} // namespace

int main(int argc, char ** argv) {
    const std::string models = test_arg(argc, argv, 1), goldens = test_arg(argc, argv, 2);
    std::string err;
    gpu * g = gpu_open(err);
    gguf_file lm, mm;
    if (!g || !lm.open(models + "/baidu/unlimited-ocr-bf16.gguf", err) || !mm.open(models + "/baidu/mmproj-unlimited-ocr-bf16.gguf", err)) {
        fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    const gbuf lm_buf = gpu_map(g, lm, err), mm_buf = gpu_map(g, mm, err);
    int64_t window = 0, context = 0;
    CHECK(lm_buf.id && mm_buf.id && lm.get_int("deepseek2-ocr.attention.sliding_window", window) && lm.get_int("deepseek2-ocr.context_length", context));
    if (test_failures) return test_result("gpu_dec_rswa");
    const uint32_t W = (uint32_t) window, n_seq = (uint32_t) context;
    const auto open = [&](size_t n_ctx, bool keep) {
        decoder * d = dec_open(g, lm, lm_buf, mm, mm_buf, (uint32_t) n_ctx, keep, err);
        if (!d) { fprintf(stderr, "%s\n", err.c_str()); exit(1); }
        return d;
    };
    decoder * small = open(16, false);
    const size_t c = dec_n_embd(small), n_vocab = dec_n_vocab(small);
    const uint32_t n_layer = dec_n_layer(small);
    std::vector<float> logits(n_vocab);
    printf("window %u, context %u\n", W, n_seq);

    // ---- 1. the keys of every query of a prefill: NaN in one key or value at a time, and the queries it reaches
    {
        const uint32_t n = 2 * W + 77;
        std::vector<float> x[3], y0(n * c), y(n * c);
        const std::vector<float> nan(c, NAN);
        gbuf b[3];
        uint32_t seed = 1;
        for (int t = 0; t < 3; t++) {
            x[t].resize(dec_rows(n) * c);
            for (float & v : x[t]) v = (int32_t) (seed = seed * 1664525u + 1013904223u) * (1.0f / 2147483648.0f);
            b[t] = gpu_alloc(g, x[t].size() * 4);
            gpu_write(g, b[t], x[t].data(), x[t].size() * 4);
        }
        const gbuf by = gpu_alloc(g, dec_rows(n) * c * 4);
        for (uint32_t n_ref : { 41u, W + 9, n }) {
            dec_attn_core(small, b[0], b[1], b[2], by, n, n_ref);
            gpu_read(g, by, y0.data(), n * c * 4);
            size_t wrong = 0, in_set = 0;
            for (int t = 1; t < 3; t++) {
                for (uint32_t j = 0; j < n; j++) {
                    gpu_write(g, row_at(b[t], j, c), nan.data(), c * 4);
                    dec_attn_core(small, b[0], b[1], b[2], by, n, n_ref);
                    gpu_read(g, by, y.data(), n * c * 4);
                    gpu_write(g, row_at(b[t], j, c), &x[t][j * c], c * 4);
                    for (uint32_t i = 0; i < n; i++) {
                        const bool reached = memcmp(&y[i * c], &y0[i * c], c * 4) != 0, rule = j <= i && (j < n_ref || j + W > i);
                        wrong += reached != rule;
                        in_set += rule;
                    }
                }
            }
            printf("attention of %u positions, n_ref %u: of %u x %u (query, key) pairs %zu are in the rule's set; the pairs a NaN in the key / in the value "
                   "reaches differ from it in %zu\n", n, n_ref, n, n, in_set / 2, wrong);
            CHECK_EQ(wrong, (size_t) 0);
        }
        for (gbuf f : { b[0], b[1], b[2], by }) gpu_free(g, f);
        dec_close(small);
    }

    // ---- the two pages, from the HF image features
    std::vector<page> pages(2);
    pages[0].name = "unl-test1";
    pages[1].name = "unl-tables";
    for (page & p : pages) {
        CHECK(load_page(g, goldens + "/" + p.name + "/", c, p));
        if (test_failures) return test_result("gpu_dec_rswa");
        const size_t P = p.prompt.size(), G = p.gen.size(), n_all = P + G - 1;
        const prompt_plan forced = forced_plan(p, p.gen);
        decoder * line = open(n_all, true);
        std::vector<float> ref(G * n_vocab);   // logits of the pass over all positions, by generated token
        printf("%s: prompt %zu, %zu tokens generated by HF\n", p.name.c_str(), P, G);

        // ---- 2. prompt + generated tokens in one pass, the positions after the prompt as generated ones, against HF's
        {
            npy_array a_embeds, a_norm, a_logits, a_argmax, a_margin;
            std::vector<npy_array> hf(n_layer), picks(n_layer);
            bool ok = npy_load(p.dir + "lm_inputs_embeds.npy", a_embeds) && npy_load(p.dir + "lm_norm_out.npy", a_norm) &&
                      npy_load(p.dir + "logits_teacher_forced.npy", a_logits) && npy_load(p.dir + "teacher_forced_argmax.npy", a_argmax) &&
                      npy_load(p.dir + "teacher_forced_margin.npy", a_margin);
            for (size_t il = 0; il < n_layer; il++) {
                ok = ok && npy_load(p.dir + numbered("lm_layer_", il, "_out.npy"), hf[il]) && hf[il].count() == n_all * c;
                npy_load(p.dir + numbered("lm_layer_", il, "_gate_topk.npy"), picks[il]);   // a dense layer has none
            }
            ok = ok && a_embeds.count() == P * c && a_norm.count() == n_all * c && a_logits.count() % n_vocab == 0 && a_argmax.count() == G && a_margin.count() == G;
            CHECK(ok);
            if (!ok) return test_result("gpu_dec_rswa");

            gbuf bx = gpu_alloc(g, dec_rows(n_all) * c * 4), by = gpu_alloc(g, dec_rows(n_all) * c * 4), ba = gpu_alloc(g, dec_rows(n_all) * c * 4),
                 bb = gpu_alloc(g, dec_rows(n_all) * c * 4);
            std::vector<float> emb(n_all * c), got(n_all * c);
            const auto read = [&](gbuf b) {
                gpu_read(g, b, got.data(), got.size() * 4);
                return got.data();
            };
            dec_embed(line, forced, p.global, p.tiles, ba);
            gpu_read(g, ba, emb.data(), emb.size() * 4);
            const bool same = memcmp(emb.data(), a_embeds.data.data(), P * c * 4) == 0;
            printf("  prompt embeddings from the plan and the HF image features: %s\n", same ? "bit-identical to the HF input" : "DIFFERENT");
            CHECK(same);

            printf("  pass over %zu positions with n_ref = %zu, relative L2 to the HF dumps; \"other\" = positions where the experts are not HF's,\n"
                   "  left out of the column before it (chained: in this layer or one before)\n"
                   "  layer   from the HF input   other   chained    other   chained, every position\n", n_all, P);
            std::vector<char> moved(n_all, 0);
            std::string list_alone, list_chained;
            size_t n_alone = 0;
            const auto count = [&](const std::vector<char> & v) { return (size_t) std::count(v.begin(), v.end(), 1); };
            for (uint32_t il = 0; il < n_layer; il++) {
                gpu_write(g, bx, il ? hf[il - 1].data.data() : (const uint8_t *) emb.data(), n_all * c * 4);
                dec_layer(line, il, bx, by, (uint32_t) n_all, (uint32_t) P);
                const std::vector<char> other = other_experts(g, line, picks[il], n_all);
                const diff alone = compare(read(by), hf[il].as<float>(), n_all, c, other.data());
                dec_layer(line, il, ba, bb, (uint32_t) n_all, (uint32_t) P);
                const std::vector<char> other_chained = other_experts(g, line, picks[il], n_all);
                for (size_t t = 0; t < n_all; t++) {
                    if (other[t]) list_alone += " " + std::to_string(il) + ":" + std::to_string(t);
                    if (other_chained[t]) list_chained += " " + std::to_string(il) + ":" + std::to_string(t);
                    moved[t] |= other_chained[t];
                }
                n_alone += count(other);
                const diff chained = compare(read(bb), hf[il].as<float>(), n_all, c, moved.data()), every = compare(got.data(), hf[il].as<float>(), n_all, c, nullptr);
                printf("  %5u   %.2e          %5zu   %.2e   %5zu   %.2e%s\n", il, alone.rel, count(other), chained.rel, count(moved), every.rel, alone.rel <= tol ? "" : "  FAIL");
                CHECK(alone.rel <= tol);
                std::swap(ba, bb);
            }
            gpu_write(g, bx, hf[n_layer - 1].data.data(), n_all * c * 4);
            dec_final_norm(line, bx, by, (uint32_t) n_all);
            const diff norm_alone = compare(read(by), a_norm.as<float>(), n_all, c, nullptr);
            dec_final_norm(line, ba, by, (uint32_t) n_all);
            const diff norm_chained = compare(read(by), a_norm.as<float>(), n_all, c, moved.data()), norm_every = compare(got.data(), a_norm.as<float>(), n_all, c, nullptr);
            printf("  norm    %.2e                  %.2e           %.2e\n", norm_alone.rel, norm_chained.rel, norm_every.rel);
            CHECK(norm_alone.rel <= tol);
            printf("  (layer:position) with other experts, from the HF input: %zu%s\n  chained: %zu%s\n", n_alone, list_alone.c_str(), count(moved), list_chained.c_str());

            // the same pass as a prefill, twice
            uint64_t last[2];
            for (int run = 0; run < 2; run++) {
                CHECK(dec_prefill_forced(line, forced, p.global, p.tiles, (uint32_t) P, err));
                last[run] = fnv(read(dec_hidden(line, n_layer - 1)), got.size());
            }
            gpu_read(g, ba, emb.data(), emb.size() * 4);
            const bool same_chain = memcmp(emb.data(), got.data(), got.size() * 4) == 0;
            gpu_read(g, dec_logits(line), logits.data(), n_vocab * 4);
            head_rows(g, line, n_all, P - 1, G, [&](size_t r, const float * x) { memcpy(&ref[r * n_vocab], x, n_vocab * 4); });
            const bool same_head = memcmp(logits.data(), &ref[(G - 1) * n_vocab], n_vocab * 4) == 0;
            printf("  as one prefill: the bits of the chained layers %s, twice the same bits %s, its logits those of the head's last row %s\n",
                   same_chain ? "yes" : "NO", last[0] == last[1] ? "yes" : "NO", same_head ? "yes" : "NO");
            CHECK(same_chain && last[0] == last[1] && same_head);

            const size_t n_rows = a_logits.count() / n_vocab;
            const diff dl = compare(ref.data(), a_logits.as<float>(), n_rows, n_vocab, moved.data() + P - 1), dl_every = compare(ref.data(), a_logits.as<float>(), n_rows, n_vocab, nullptr);
            size_t n_other = 0, n_far = 0;
            printf("  logits of the first %zu generated positions: relative L2 %.2e (gate %.0e), max abs %.2e; with the %zu rows of other experts %.2e, max abs %.2e\n",
                   n_rows, dl.rel, tol_logits, dl.max_abs, (size_t) std::count(moved.begin() + P - 1, moved.begin() + P - 1 + n_rows, 1), dl_every.rel, dl_every.max_abs);
            CHECK(dl.rel <= tol_logits);
            for (size_t t = 0; t < G; t++) {
                const int64_t ours = std::max_element(&ref[t * n_vocab], &ref[(t + 1) * n_vocab]) - &ref[t * n_vocab], theirs = a_argmax.as<int64_t>()[t];
                if (ours == theirs) continue;
                const float margin = a_margin.as<float>()[t];
                printf("  argmax at generated position %zu: %lld, HF %lld with a top-2 margin of %.2e\n", t, (long long) ours, (long long) theirs, margin);
                n_other++;
                n_far += margin >= small_margin;
            }
            printf("  argmax at all %zu generated positions: %zu differ from HF's\n", G, n_other);
            CHECK_EQ(n_far, (size_t) 0);
            for (gbuf f : { bx, by, ba, bb }) gpu_free(g, f);
        }

        // ---- 3. decoding on a cache of the prompt and a ring of W rows
        decoder * tight = open(P + W, false);
        std::vector<int32_t> out;
        {
            size_t same = 0, n_banned = 0;
            std::string changed;
            CHECK(dec_prefill(tight, p.plan, p.global, p.tiles, err));
            CHECK_EQ(dec_n_max(tight), n_seq);
            out = decode(tight, p, G + 16, false, [&](size_t i, int32_t id, const std::vector<int32_t> & banned) {
                gpu_read(g, dec_logits(tight), logits.data(), n_vocab * 4);
                p.hash.push_back(fnv(logits.data(), n_vocab));
                same += i < G && memcmp(logits.data(), &ref[i * n_vocab], n_vocab * 4) == 0;
                n_banned += !banned.empty();
                if (std::max_element(logits.begin(), logits.end()) - logits.begin() != id) changed += " " + std::to_string(i);
            });
            printf("  decoding under the guard on a cache of %zu positions: %zu tokens, %s the HF ids; step logits bit-identical to the pass over all positions on\n"
                   "  %zu of %zu; the guard banned tokens at %zu steps, the most likely one at:%s\n", P + W, out.size(), out == p.gen ? "equal to" : "DIFFERENT FROM",
                   same, G, n_banned, changed.empty() ? " none" : changed.c_str());
            CHECK(out == p.gen);
            CHECK_EQ(same, G);
        }

        // ---- 4. again on rings of two sizes: every step against that pass, and the rows of the cache a step reads
        for (size_t ring : { (size_t) W, (size_t) W + 61 }) {
            decoder * d = ring == W ? tight : open(P + ring, false);
            const size_t n_ctx = P + ring, deep = (G - 2) / 61 * 61;
            poison nan(g, d);
            std::vector<float> clean(n_vocab);
            size_t same = 0, same_run = 0, steps = 0, outside_same = 0, inside = 0, inside_changed = 0, swept = 0, swept_changed = 0, intact = 0;
            int32_t prev = -1;
            CHECK(dec_prefill(d, p.plan, p.global, p.tiles, err));
            const std::vector<int32_t> again = decode(d, p, out.size(), false, [&](size_t i, int32_t id, const std::vector<int32_t> & banned) {
                gpu_read(g, dec_logits(d), clean.data(), n_vocab * 4);
                same += i < G && memcmp(clean.data(), &ref[i * n_vocab], n_vocab * 4) == 0;
                same_run += fnv(clean.data(), n_vocab) == p.hash[i];
                // the step that chose token i computed position pos from token i - 1
                const size_t s = i - 1, pos = P + s;
                if (i > 0 && (s <= W + 1 || (s + 2 >= ring && s <= ring + 2) || s % 61 == 0)) {
                    const auto redo = [&] {
                        dec_rewind(d, prev);
                        const int32_t t = dec_next(d, banned.data(), banned.size());
                        gpu_read(g, dec_logits(d), logits.data(), n_vocab * 4);
                        nan.restore();
                        return t == id && memcmp(logits.data(), clean.data(), n_vocab * 4) == 0;
                    };
                    std::vector<uint32_t> set;
                    std::vector<char> in_set(n_ctx, 0);   // by row
                    for (uint32_t j = 0; j < pos; j++) {
                        if (j < P || j + W > pos) {
                            set.push_back(j);
                            in_set[dec_cache_row(d, j)] = 1;
                        }
                    }
                    for (uint32_t r = 0; r < n_ctx; r++) if (!in_set[r]) nan.all_layers(r);
                    outside_same += redo();
                    const uint32_t keys[] = { 0, (uint32_t) P - 1, set[std::min(P, set.size() - 1)], set.back(), set[s * 7919 % set.size()] };
                    for (size_t k = 0; k < 5; k++) {
                        nan.put((uint32_t) (s + k) % n_layer, (s + k) / n_layer & 1, dec_cache_row(d, keys[k]));
                        inside_changed += !redo();
                        inside++;
                    }
                    if (s == 0 || s == W || s == deep) {
                        for (size_t k = 0; k < set.size(); k += set.size() / 512 + 1) {
                            nan.all_layers(dec_cache_row(d, set[k]));
                            swept_changed += !redo();
                            swept++;
                        }
                    }
                    intact += redo();
                    steps++;
                }
                prev = id;
            });
            printf("  again on a ring of %zu rows: tokens %s, step logits bit-identical to the pass over all positions on %zu of %zu, to the first run on %zu\n", ring,
                   again == out ? "equal" : "DIFFERENT", same, G, same_run);
            printf("    %zu steps (the first %u, the ring's first wrap, every 61st): NaN in every row outside the rule's set, all layers: logits bit-identical on %zu;\n"
                   "    NaN in one key or value of the set, one layer: logits changed on %zu of %zu; at steps 0, %u, %zu NaN in one position of the set at a time,\n"
                   "    1 in %zu of them: changed on %zu of %zu; without NaN again: the same logits and token on %zu\n", steps, W + 2, outside_same, inside_changed,
                   inside, W, deep, (P + W) / 512 + 1, swept_changed, swept, intact);
            CHECK(again == out);
            CHECK_EQ(same, G);
            CHECK_EQ(same_run, out.size());
            CHECK(steps > W + 2);
            CHECK_EQ(outside_same, steps);
            CHECK_EQ(inside_changed, inside);
            CHECK_EQ(swept_changed, swept);
            CHECK_EQ(intact, steps);
            dec_close(d);
        }
        dec_close(line);
    }

    // ---- 5. the single view with plain causal attention: where it leaves the window's run
    {
        const page & p = pages[0];
        const size_t P = p.prompt.size(), G = p.gen.size(), n_ctx = P + G + 64;
        decoder * d = open(n_ctx, false);
        size_t same_logits = 0;
        CHECK(dec_prefill_forced(d, p.plan, p.global, p.tiles, UINT32_MAX, err));
        CHECK_EQ(dec_n_max(d), n_ctx);
        const std::vector<int32_t> out = decode(d, p, G + 64, false, [&](size_t i, int32_t, const std::vector<int32_t> &) {
            gpu_read(g, dec_logits(d), logits.data(), n_vocab * 4);
            same_logits += same_logits == i && i < G && fnv(logits.data(), n_vocab) == p.hash[i];
        });
        const size_t at = std::mismatch(out.begin(), out.end(), p.gen.begin(), p.gen.end()).first - out.begin();
        printf("%s with plain causal attention: the logits of the first %zu steps are the window's bit for bit (%u see every position);", p.name.c_str(),
               same_logits, W + 1);
        if (at == G && out.size() == G) printf(" all %zu tokens the same\n", G);
        else printf(" %zu tokens are HF's, then %d against %d; %zu tokens against %zu\n", at, at < out.size() ? out[at] : -1, at < G ? p.gen[at] : -1, out.size(), G);
        CHECK_EQ(same_logits, (size_t) W + 1);
        dec_close(d);
    }

    // ---- 6. the end of the sequence. A cache one row short of the window ends it; on the ring of W rows it goes to
    // the end of the context (the end token banned), the first positions against a prefill of them without a ring.
    {
        const page & p = pages[0];
        const size_t P = p.prompt.size(), G = p.gen.size(), n_line = 8192;
        decoder * d = open(P + W - 1, false);
        size_t same = 0;
        CHECK(dec_prefill(d, p.plan, p.global, p.tiles, err));
        CHECK_EQ(dec_n_max(d), P + W - 1);
        const size_t n_short = decode(d, p, SIZE_MAX, true, [&](size_t i, int32_t, const std::vector<int32_t> &) {
            gpu_read(g, dec_logits(d), logits.data(), n_vocab * 4);
            same += fnv(logits.data(), n_vocab) == p.hash[i];
        }).size();
        printf("%s on a cache of %zu positions, one short of the window: the sequence ends after %zu tokens, their logits those of the ring on %zu\n",
               p.name.c_str(), P + W - 1, n_short, same);
        CHECK_EQ(n_short, (size_t) W);
        CHECK_EQ(same, (size_t) W);
        dec_close(d);

        d = open(P + W, false);
        std::vector<uint64_t> hash;
        CHECK(dec_prefill(d, p.plan, p.global, p.tiles, err));
        const double t0 = now_ms();
        const std::vector<int32_t> out = decode(d, p, SIZE_MAX, true, [&](size_t i, int32_t, const std::vector<int32_t> &) {
            if (P + i > n_line) return;
            gpu_read(g, dec_logits(d), logits.data(), n_vocab * 4);
            hash.push_back(fnv(logits.data(), n_vocab));
        });
        const double seconds = (now_ms() - t0) / 1e3;
        dec_close(d);
        // the last token chosen has no position left
        CHECK_EQ(out.size(), n_seq - P + 1);
        CHECK(std::equal(p.hash.begin(), p.hash.end(), hash.begin()));

        decoder * line = open(n_line, true);
        same = 0;
        CHECK(dec_prefill_forced(line, forced_plan(p, { out.begin(), out.begin() + hash.size() }), p.global, p.tiles, (uint32_t) P, err));
        head_rows(g, line, n_line, P - 1, hash.size(), [&](size_t r, const float * x) { same += fnv(x, n_vocab) == hash[r]; });
        printf("%s on a cache of %zu positions: %zu tokens in %.0f s, the sequence ends at position %u; the first %zu steps took the logits of the %zu tokens\n"
               "  of the run above; step logits bit-identical to a prefill of the first %zu positions on %zu of %zu\n", p.name.c_str(), P + W, out.size(),
               seconds, n_seq, G, G, n_line, same, hash.size());
        CHECK_EQ(same, hash.size());
        dec_close(line);
    }

    // ---- 7. a document of 20 pages (the HF features of one page, 5,465 positions) on a cache opened for one page:
    // it grows. The first pages alone give the bits of the document's first rows, decode steps those of one pass.
    {
        const size_t n_pages = 20, n_first = 3, P = 273 * n_pages + 5, n_steps = 4;
        npy_array feat;
        CHECK(npy_load(goldens + "/unl-doc2/proj_out.npy", feat) && feat.count() == 256 * c);
        if (test_failures) return test_result("gpu_dec_rswa");
        std::vector<float> all(n_pages * feat.count());
        for (size_t i = 0; i < n_pages; i++) memcpy(&all[i * feat.count()], feat.data.data(), feat.count() * 4);
        const gbuf global = gpu_alloc(g, dec_rows(n_pages * 256) * c * 4);
        gpu_write(g, global, all.data(), all.size() * 4);
        std::vector<std::vector<int32_t>> texts(n_pages + 1);
        texts.back() = { 37460, 4366, 76466, 16 };   // "Multi page parsing."
        view_layout v;
        v.image_size = 1024; v.crop = false;
        prompt_plan doc;
        CHECK(build_prompt(0, image_token, texts, std::vector<view_layout>(n_pages, v), doc, err) && doc.ids.size() == P);
        prompt_plan head = doc;
        head.ids.resize(1 + 273 * n_first);
        head.slots.resize(head.ids.size());

        const size_t n_open = 4192;   // what the engine opens this model with
        decoder * d = open(n_open, true);
        std::vector<float> part(head.ids.size() * c), full(P * c);
        CHECK(dec_prefill(d, head, global, {}, err));
        gpu_read(g, dec_hidden(d, n_layer - 1), part.data(), part.size() * 4);
        CHECK(!dec_prefill(d, doc, global, {}, err));
        dec_grow(d, (uint32_t) (P + W));
        CHECK(dec_prefill(d, doc, global, {}, err));
        CHECK_EQ(dec_n_max(d), n_seq);
        gpu_read(g, dec_hidden(d, n_layer - 1), full.data(), full.size() * 4);
        const bool same_rows = memcmp(part.data(), full.data(), part.size() * 4) == 0;
        CHECK(same_rows);
        prompt_plan forced = doc;
        std::vector<uint64_t> hash;
        for (size_t i = 0; i < n_steps; i++) {
            const int32_t id = dec_next(d, nullptr, 0);
            gpu_read(g, dec_logits(d), logits.data(), n_vocab * 4);
            hash.push_back(fnv(logits.data(), n_vocab));
            if (i + 1 < n_steps) { forced.ids.push_back(id); forced.slots.push_back({ SLOT_TOKEN, id }); }
        }
        dec_close(d);

        decoder * line = open(P + n_steps, true);
        size_t same = 0;
        CHECK(dec_prefill_forced(line, forced, global, {}, (uint32_t) P, err));
        head_rows(g, line, forced.ids.size(), P - 1, n_steps, [&](size_t r, const float * x) { same += fnv(x, n_vocab) == hash[r]; });
        printf("a document of %zu pages, %zu positions, on a cache opened with %zu that grew to %zu: the rows of its first %zu pages alone %s;\n"
               "  step logits bit-identical to one pass on %zu of %zu\n", n_pages, P, n_open, P + W, n_first, same_rows ? "the same bits" : "OTHER bits", same, n_steps);
        CHECK_EQ(same, n_steps);
        dec_close(line);
        gpu_free(g, global);
    }

    // ---- 8. speed
    for (const page & p : pages) {
        const size_t P = p.prompt.size(), G = p.gen.size();
        const int reps = 10, runs = 3;
        decoder * d = open(P + W, false);
        std::vector<double> wall, gpu_ms;
        for (int r = 0; r < reps; r++) {
            const double t0 = now_ms();
            CHECK(dec_prefill(d, p.plan, p.global, p.tiles, err));
            gpu_sync(g);
            wall.push_back(now_ms() - t0);
            gpu_ms.push_back(gpu_last_ms(g));
        }
        printf("speed, %s\n  prefill of %zu positions, %d runs: GPU median %.2f ms (min %.2f, max %.2f), wall median %.2f ms = %.0f positions/s\n", p.name.c_str(), P,
               reps, median(gpu_ms), *std::min_element(gpu_ms.begin(), gpu_ms.end()), *std::max_element(gpu_ms.begin(), gpu_ms.end()), median(wall),
               P * 1e3 / median(wall));
        // wall time of a token by the number of tokens before it, the guard included; the last run without the window
        decoder * line = open(P + G, false);
        printf("  ms per token, median  ");
        for (size_t lo = 1; lo < G; lo *= 2) printf("%6zu+", lo);
        printf("     all   tokens/s\n");
        for (int r = 0; r <= runs; r++) {
            decoder * dr = r < runs ? d : line;
            std::vector<double> ms;
            CHECK(dec_prefill_forced(dr, p.plan, p.global, p.tiles, r < runs ? (uint32_t) P : UINT32_MAX, err));
            gpu_sync(g);
            double t0 = now_ms();
            decode(dr, p, G, false, [&](size_t i, int32_t, const std::vector<int32_t> &) {
                const double t = now_ms();
                if (i) ms.push_back(t - t0);
                t0 = t;
            });
            printf("  %-22s", r < runs ? "window" : "plain causal");
            for (size_t lo = 1; lo <= ms.size(); lo *= 2) printf(" %6.3f", median({ ms.begin() + lo - 1, ms.begin() + std::min(2 * lo - 1, ms.size()) }));
            double sum = 0;
            for (double v : ms) sum += v;
            printf("  %6.3f   %.0f\n", median(ms), ms.size() * 1e3 / sum);
        }
        dec_close(line);
        for (int steps = 0; steps < 2; steps++) {
            if (!steps) dec_profile(d, true);
            CHECK(dec_prefill(d, p.plan, p.global, p.tiles, err));
            if (steps) {
                dec_next(d, nullptr, 0);
                dec_profile(d, true);
                for (size_t i = 1; i < G; i++) dec_next(d, nullptr, 0);
            }
            const double div = steps ? G - 1 : 1;
            double sum = 0;
            for (int st = 0; st < DEC_T_COUNT; st++) sum += dec_profile_ms(d, (dec_stage) st);
            printf("  %s by stage, each its own command buffer (GPU ms, sum %.3f)\n", steps ? "one decode step" : "the prefill", sum / div);
            for (int st = 0; st < DEC_T_COUNT; st++) {
                printf("    %-28s %7.3f  %4.1f%%\n", dec_stage_name((dec_stage) st), dec_profile_ms(d, (dec_stage) st) / div, 100 * dec_profile_ms(d, (dec_stage) st) / sum);
            }
        }
        dec_close(d);
    }

    for (page & p : pages) { gpu_free(g, p.global); gpu_free(g, p.tiles); }
    gpu_close(g);
    return test_result("gpu_dec_rswa");
}
