// The routed attention of Unlimited-OCR-2 (DASH) against the HF dumps of three page sets: each new stage from the
// HF input of a detail layer, the keys a position attends to read off the computation (NaN in a key or value
// reaches exactly the queries that use it), one pass over prompt + generated tokens, real decoding under the
// release's guards bit for bit against that pass, and a shorter pass against the first rows of a longer one.
#include "dec.h"
#include "guard.h"
#include "npy.h"
#include "ops_dec.h"
#include "plan.h"
#include "test.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>

using namespace eng;

namespace {

const int32_t image_token = 128815, page_token = 128827, eos = 1;
// a stage from the HF input, the logits of the chained pass, the top-2 margin below which HF's own choice is within
// what the logits agree to, a bias against HF's, and the score gap at the cut below which a block may go either way
const double tol = 1e-5, tol_logits = 3e-4, small_margin = 1e-3, tol_bias = 1e-3, tie_gap = 1e-5;
const int detail[] = { 0, 5, 11 };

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

struct page_set {
    std::string name, dir;
    std::vector<int32_t> prompt, gen, all;   // gen: of the HF fp32 run, without the end token
    size_t n_views = 0;
    prompt_plan plan, forced;                // forced: prompt + every generated token
    gbuf global, tiles;
};

// The plan from the prompt ids and the grids; the image features from the HF rows of the image positions.
bool load_set(gpu * g, const std::string & dir, size_t c, page_set & p) {
    npy_array ids, gen, crop, emb;
    if (!npy_load(dir + "prompt_token_ids.npy", ids) || !npy_load(dir + "generated_token_ids.npy", gen) || !npy_load(dir + "images_spatial_crop.npy", crop) ||
        !npy_load(dir + "image_embeds.npy", emb))
        return false;
    p.dir = dir;
    for (size_t i = 0; i < ids.count(); i++) p.prompt.push_back((int32_t) ids.as<int64_t>()[i]);
    for (size_t i = 0; i < gen.count(); i++) p.gen.push_back((int32_t) gen.as<int64_t>()[i]);
    p.all = p.prompt;
    p.all.insert(p.all.end(), p.gen.begin(), p.gen.end());
    std::vector<std::vector<int32_t>> texts(1);
    std::vector<view_layout> views;
    for (size_t i = 1; i < p.prompt.size(); i++) {
        if (p.prompt[i] != image_token) { texts.back().push_back(p.prompt[i]); continue; }
        while (i + 1 < p.prompt.size() && p.prompt[i + 1] == image_token) i++;
        const size_t k = views.size();
        if (2 * k + 1 >= crop.count()) return false;
        views.push_back({ 1024, 640, true, (int) crop.as<int64_t>()[2 * k], (int) crop.as<int64_t>()[2 * k + 1] });
        texts.emplace_back();
    }
    p.n_views = views.size();
    std::string err;
    if (!build_prompt(p.prompt[0], image_token, texts, views, p.plan, err) || p.plan.ids != p.prompt) return false;
    size_t n_tiles = 0;
    for (const view_layout & v : views) n_tiles += v.cols * v.rows > 1 ? (size_t) v.cols * v.rows * p.plan.n_local * p.plan.n_local : 0;
    std::vector<float> gl(views.size() * p.plan.n_global * p.plan.n_global * c), tl(n_tiles * c);
    size_t e = 0;
    for (const prompt_slot & s : p.plan.slots) {
        if (s.kind == SLOT_TOKEN) continue;
        if (e >= emb.shape[0]) return false;
        const float * row = emb.as<float>() + e++ * c;
        if (s.kind == SLOT_GLOBAL) memcpy(&gl[(size_t) s.index * c], row, c * 4);
        if (s.kind == SLOT_LOCAL) memcpy(&tl[(size_t) s.index * c], row, c * 4);
    }
    if (e != emb.shape[0]) return false;
    p.global = gpu_alloc(g, dec_rows(gl.size() / c) * c * 4);
    gpu_write(g, p.global, gl.data(), gl.size() * 4);
    if (n_tiles) {
        p.tiles = gpu_alloc(g, dec_rows(n_tiles) * c * 4);
        gpu_write(g, p.tiles, tl.data(), tl.size() * 4);
    }
    p.forced = p.plan;
    for (int32_t id : p.gen) {
        p.forced.ids.push_back(id);
        p.forced.slots.push_back({ SLOT_TOKEN, id });
    }
    return true;
}

// [heads][n][hd] -> [n][heads * hd]
std::vector<float> merge_heads(const npy_array & a) {
    const size_t h = a.shape[0], n = a.shape[1], hd = a.shape[2];
    std::vector<float> out(n * h * hd);
    for (size_t i = 0; i < h; i++)
        for (size_t t = 0; t < n; t++) memcpy(&out[(t * h + i) * hd], a.as<float>() + (i * n + t) * hd, hd * 4);
    return out;
}

// the HF route of a layer as selections: its valid blocks ascending with their bias
std::vector<dash_sel> hf_sel(const npy_array & topi, const npy_array & bias, const npy_array & valid) {
    const size_t n = topi.shape[0], k = topi.shape[1];
    std::vector<dash_sel> out(n);
    for (size_t t = 0; t < n; t++) {
        std::vector<std::pair<uint32_t, float>> v;
        for (size_t j = 0; j < k; j++)
            if (valid.data[t * k + j]) v.push_back({ (uint32_t) topi.as<int32_t>()[t * k + j], bias.as<float>()[t * k + j] });
        std::sort(v.begin(), v.end());
        dash_sel & s = out[t];
        memset(&s, 0, sizeof s);
        s.n = (uint32_t) v.size();
        for (size_t j = 0; j < v.size(); j++) { s.blk[j] = v[j].first; s.bias[j] = v[j].second; }
    }
    return out;
}

bool same_blocks(const dash_sel & a, const dash_sel & b) { return a.n == b.n && std::equal(a.blk, a.blk + a.n, b.blk); }

// Positions whose experts in the last routing are not the ones HF picked there, none for a layer without a gate.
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

} // namespace

int main(int argc, char ** argv) {
    const std::string models = test_arg(argc, argv, 1), goldens = test_arg(argc, argv, 2);
    std::string err;
    gpu * g = gpu_open(err);
    gguf_file lm, mm;
    if (!g || !lm.open(models + "/baidu/unlimited-ocr-2-bf16.gguf", err) || !mm.open(models + "/baidu/mmproj-unlimited-ocr-2-bf16.gguf", err)) {
        fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    const gbuf lm_buf = gpu_map(g, lm, err), mm_buf = gpu_map(g, mm, err);
    CHECK(lm_buf.id && mm_buf.id);
    if (test_failures) return test_result("gpu_dec_dash");
    const auto open = [&](size_t n_ctx, bool keep) {
        decoder * d = dec_open(g, lm, lm_buf, mm, mm_buf, (uint32_t) n_ctx, keep, err);
        if (!d) { fprintf(stderr, "%s\n", err.c_str()); exit(1); }
        return d;
    };

    for (const char * name : { "uocr2-test1", "uocr2-doc3", "uocr2-doc2-tiles" }) {
        page_set p;
        p.name = name;
        decoder * line = open(16, true);
        const size_t c = dec_n_embd(line), n_vocab = dec_n_vocab(line);
        const uint32_t n_layer = dec_n_layer(line);
        dec_close(line);
        CHECK(load_set(g, goldens + "/" + name + "/", c, p));
        if (test_failures) return test_result("gpu_dec_dash");
        const size_t P = p.prompt.size(), G = p.gen.size(), S = P + G, nblk = (S + DASH_BLOCK - 1) / DASH_BLOCK;
        printf("%s: %zu pages, prompt %zu, %zu tokens generated by HF\n", name, p.n_views, P, G);
        line = open(S, true);

        const size_t rows = dec_rows(S);
        gbuf ba = gpu_alloc(g, rows * c * 4), bb = gpu_alloc(g, rows * c * 4), bx = gpu_alloc(g, rows * c * 4), by = gpu_alloc(g, rows * c * 4);
        gbuf bq = gpu_alloc(g, rows * DASH_DIM * 4), bk = gpu_alloc(g, rows * DASH_DIM * 4), bsel = gpu_alloc(g, S * sizeof(dash_sel)),
             bz = gpu_alloc(g, S * nblk * 4);
        std::vector<float> got(S * c);
        const auto read = [&](gbuf b, size_t floats) {
            got.resize(floats);
            gpu_read(g, b, got.data(), floats * 4);
            return got.data();
        };

        // the embeddings, and the page coordinates of prompt + generated tokens for the stages below
        npy_array a_embeds;
        CHECK(npy_load(p.dir + "lm_inputs_embeds.npy", a_embeds) && a_embeds.count() == S * c);
        dec_embed(line, p.forced, p.global, p.tiles, ba);
        const bool same_emb = a_embeds.count() == S * c && memcmp(read(ba, S * c), a_embeds.data.data(), S * c * 4) == 0;
        printf("  embeddings of prompt + generated tokens from the plan and the HF image features: %s\n", same_emb ? "bit-identical to the HF input" : "DIFFERENT");
        CHECK(same_emb);
        CHECK(dec_dash_coords(line, p.all, (uint32_t) P, err));

        // ---- 1. each new stage from the HF input of a detail layer
        printf("  stage from the HF input, relative L2   router q   router k   scores    attention\n");
        for (int il : detail) {
            npy_array xn, iq, ik, zs, cand, topi, bias, valid, qr, kr, v, core;
            const std::string pf = p.dir + numbered("lm_layer_", il, "_");
            bool ok = npy_load(pf + "attn_in.npy", xn) && npy_load(pf + "idx_q.npy", iq) && npy_load(pf + "idx_k.npy", ik) && npy_load(pf + "block_scores.npy", zs) &&
                      npy_load(pf + "cand.npy", cand) && npy_load(pf + "q_rot.npy", qr) && npy_load(pf + "k_rot.npy", kr) && npy_load(pf + "v.npy", v) &&
                      npy_load(pf + "attn_core_out.npy", core) && npy_load(p.dir + numbered("route_", il, "_topi.npy"), topi) &&
                      npy_load(p.dir + numbered("route_", il, "_bias.npy"), bias) && npy_load(p.dir + numbered("route_", il, "_valid.npy"), valid);
            ok = ok && xn.count() == S * c && iq.count() == S * DASH_DIM && zs.shape.size() == 2 && zs.shape[1] == nblk;
            CHECK(ok);
            if (!ok) continue;
            gpu_write(g, bx, xn.data.data(), S * c * 4);
            dec_dash_router(line, il, bx, bq, bk, (uint32_t) S);
            const diff dq = compare(read(bq, S * DASH_DIM), iq.as<float>(), S, DASH_DIM, nullptr);
            const diff dk = compare(read(bk, S * DASH_DIM), ik.as<float>(), S, DASH_DIM, nullptr);

            // the route from HF's router vectors
            gpu_write(g, bq, iq.data.data(), S * DASH_DIM * 4);
            gpu_write(g, bk, ik.data.data(), S * DASH_DIM * 4);
            dec_dash_route(line, il, bq, bk, bsel, bz, (uint32_t) S);
            std::vector<float> z(read(bz, S * nblk), got.data() + S * nblk);
            std::vector<dash_sel> ours(S);
            gpu_read(g, bsel, ours.data(), S * sizeof(dash_sel));
            // without the scores, as the engine routes: the same bits
            std::vector<dash_sel> plain(S);
            memset(plain.data(), 0xff, S * sizeof(dash_sel));
            gpu_write(g, bsel, plain.data(), S * sizeof(dash_sel));
            dec_dash_route(line, il, bq, bk, bsel, {}, (uint32_t) S);
            gpu_read(g, bsel, plain.data(), S * sizeof(dash_sel));
            size_t n_plain = 0;
            for (size_t t = 0; t < S; t++)
                n_plain += !same_blocks(plain[t], ours[t]) || memcmp(plain[t].bias, ours[t].bias, ours[t].n * sizeof(float));
            CHECK_EQ(n_plain, (size_t) 0);
            const std::vector<dash_sel> theirs = hf_sel(topi, bias, valid);
            std::vector<float> zr, zh;
            for (size_t t = 0; t < S; t++)
                for (size_t b = 0; b + DASH_LOCAL <= t / DASH_BLOCK; b++) { zr.push_back(z[t * nblk + b]); zh.push_back(zs.as<float>()[t * nblk + b]); }
            const diff dz = compare(zr.data(), zh.data(), zr.size(), 1, nullptr);
            size_t n_other = 0, n_tie = 0;
            double worst_bias = 0, widest = 0;
            for (size_t t = 0; t < S; t++) {
                if (!same_blocks(ours[t], theirs[t])) {
                    // the gap at the cut of the kept blocks, on our scores of HF's candidates
                    std::vector<float> xs;
                    for (size_t b = 0; b + DASH_LOCAL <= t / DASH_BLOCK; b++) if (cand.data[t * nblk + b]) xs.push_back(z[t * nblk + b]);
                    if (xs.empty()) for (size_t b = 0; b + DASH_LOCAL <= t / DASH_BLOCK; b++) xs.push_back(z[t * nblk + b]);
                    std::sort(xs.rbegin(), xs.rend());
                    const double gap = xs.size() > DASH_KEEP ? xs[DASH_KEEP - 1] - xs[DASH_KEEP] : INFINITY;
                    n_other++;
                    n_tie += gap < tie_gap;
                    widest = std::max(widest, gap);
                    continue;
                }
                for (uint32_t j = 0; j < ours[t].n; j++) worst_bias = std::max(worst_bias, std::fabs((double) ours[t].bias[j] - theirs[t].bias[j]));
            }

            // the attention from HF's rotated queries, keys, values and route
            const std::vector<float> q = merge_heads(qr), k = merge_heads(kr);
            gpu_write(g, ba, q.data(), S * c * 4);
            gpu_write(g, bb, k.data(), S * c * 4);
            gpu_write(g, bx, v.data.data(), S * c * 4);
            gpu_write(g, bsel, theirs.data(), S * sizeof(dash_sel));
            dec_dash_attn(line, ba, bb, bx, bsel, by, (uint32_t) S);
            const diff da = compare(read(by, S * c), core.as<float>(), S, c, nullptr);
            printf("  layer %2d                               %.2e   %.2e   %.2e  %.2e\n", il, dq.rel, dk.rel, dz.rel, da.rel);
            printf("    route: kept blocks those of HF at %zu of %zu positions, bias at most %.1e off; the %zu others are ties at the cut (gap < %.0e): %zu\n",
                   S - n_other, S, worst_bias, n_other, tie_gap, n_tie);
            CHECK(dq.rel <= tol && dk.rel <= tol && dz.rel <= tol && da.rel <= tol);
            CHECK(worst_bias <= tol_bias);
            CHECK_EQ(n_tie, n_other);

            // ---- 2. the keys of every query, on the first positions of the middle detail layer
            if (il != 5 || p.name != "uocr2-test1") continue;
            const size_t n = std::min<size_t>(S, 1000);
            std::vector<float> y0(n * c), y(n * c), nan(c, NAN);
            dec_dash_attn(line, ba, bb, bx, bsel, by, (uint32_t) n);
            gpu_read(g, by, y0.data(), n * c * 4);
            size_t wrong = 0, in_set = 0, keys = 0;
            for (int t = 0; t < 2; t++) {
                const gbuf kv = t ? bx : bb;
                const std::vector<float> & src = t ? std::vector<float>(v.as<float>(), v.as<float>() + n * c) : k;
                for (size_t j = 0; j < n; j += 3) {
                    gpu_write(g, row_at(kv, j, c), nan.data(), c * 4);
                    dec_dash_attn(line, ba, bb, bx, bsel, by, (uint32_t) n);
                    gpu_read(g, by, y.data(), n * c * 4);
                    gpu_write(g, row_at(kv, j, c), &src[j * c], c * 4);
                    keys++;
                    for (size_t i = 0; i < n; i++) {
                        const dash_sel & s = theirs[i];
                        bool rule = j <= i && j + DASH_WINDOW > i;
                        for (uint32_t b = 0; b < s.n; b++) rule |= j / DASH_BLOCK == s.blk[b];
                        const bool reached = memcmp(&y[i * c], &y0[i * c], c * 4) != 0;
                        wrong += reached != rule;
                        in_set += rule;
                    }
                }
            }
            printf("  keys of %zu queries: NaN in %zu keys / values one at a time; (query, key) pairs in the route's set %zu, where the NaN reaches\n"
                   "  differs from it in %zu\n", n, keys, in_set, wrong);
            CHECK_EQ(wrong, (size_t) 0);
        }

        // ---- 3. prompt + generated tokens in one pass against HF's
        npy_array a_norm, a_logits, a_argmax, a_margin;
        std::vector<npy_array> hf(n_layer), picks(n_layer), routes(3 * n_layer);
        bool ok = npy_load(p.dir + "lm_norm_out.npy", a_norm) && npy_load(p.dir + "logits_teacher_forced.npy", a_logits) &&
                  npy_load(p.dir + "teacher_forced_argmax.npy", a_argmax) && npy_load(p.dir + "teacher_forced_margin.npy", a_margin);
        for (size_t il = 0; il < n_layer; il++) {
            ok = ok && npy_load(p.dir + numbered("lm_layer_", il, "_out.npy"), hf[il]) && hf[il].count() == S * c;
            ok = ok && npy_load(p.dir + numbered("route_", il, "_topi.npy"), routes[3 * il]) && npy_load(p.dir + numbered("route_", il, "_bias.npy"), routes[3 * il + 1]) &&
                 npy_load(p.dir + numbered("route_", il, "_valid.npy"), routes[3 * il + 2]);
            npy_load(p.dir + numbered("lm_layer_", il, "_gate_topk.npy"), picks[il]);   // a dense layer has none
        }
        ok = ok && a_norm.count() == S * c && a_logits.count() % n_vocab == 0 && a_argmax.count() == G + 1 && a_margin.count() == G + 1;
        CHECK(ok);
        if (!ok) return test_result("gpu_dec_dash");
        printf("  pass over %zu positions, relative L2 to the HF dumps; \"other\" = positions where the experts or the kept blocks are not HF's,\n"
               "  left out of the column before it (chained: in this layer or one before)\n"
               "  layer   from the HF input   other   chained    other   chained, every position\n", S);
        dec_embed(line, p.forced, p.global, p.tiles, ba);
        std::vector<char> moved(S, 0);
        std::vector<dash_sel> sel(S);
        const auto others = [&](size_t il) {
            std::vector<char> o = other_experts(g, line, picks[il], S);
            gpu_read(g, dec_dash_sel(line), sel.data(), S * sizeof(dash_sel));
            const std::vector<dash_sel> theirs = hf_sel(routes[3 * il], routes[3 * il + 1], routes[3 * il + 2]);
            for (size_t t = 0; t < S; t++) o[t] |= !same_blocks(sel[t], theirs[t]);
            return o;
        };
        const auto count = [&](const std::vector<char> & v) { return (size_t) std::count(v.begin(), v.end(), 1); };
        for (uint32_t il = 0; il < n_layer; il++) {
            if (il) gpu_write(g, bx, hf[il - 1].data.data(), S * c * 4);
            dec_layer(line, il, il ? bx : ba, by, (uint32_t) S, (uint32_t) P);
            const std::vector<char> other = others(il);
            const diff alone = compare(read(by, S * c), hf[il].as<float>(), S, c, other.data());
            dec_layer(line, il, ba, bb, (uint32_t) S, (uint32_t) P);
            const std::vector<char> other_chained = others(il);
            for (size_t t = 0; t < S; t++) moved[t] |= other_chained[t];
            const diff chained = compare(read(bb, S * c), hf[il].as<float>(), S, c, moved.data()), every = compare(got.data(), hf[il].as<float>(), S, c, nullptr);
            printf("  %5u   %.2e          %5zu   %.2e   %5zu   %.2e%s\n", il, alone.rel, count(other), chained.rel, count(moved), every.rel, alone.rel <= tol ? "" : "  FAIL");
            CHECK(alone.rel <= tol);
            std::swap(ba, bb);
        }
        gpu_write(g, bx, hf[n_layer - 1].data.data(), S * c * 4);
        dec_final_norm(line, bx, by, (uint32_t) S);
        const diff norm_alone = compare(read(by, S * c), a_norm.as<float>(), S, c, nullptr);
        printf("  norm    %.2e\n", norm_alone.rel);
        CHECK(norm_alone.rel <= tol);

        // the same pass as a prefill, twice; then its logits
        std::vector<float> chained(read(ba, S * c), got.data() + S * c);
        uint64_t last[2];
        for (int run = 0; run < 2; run++) {
            CHECK(dec_prefill_forced(line, p.forced, p.global, p.tiles, (uint32_t) P, err));
            last[run] = fnv(read(dec_hidden(line, n_layer - 1), S * c), S * c);
        }
        const bool same_chain = memcmp(chained.data(), got.data(), S * c * 4) == 0;
        std::vector<float> full_last(got);
        std::vector<uint64_t> ref_hash(G + 1);
        std::vector<int64_t> ref_argmax(G + 1);
        const size_t n_rows = a_logits.count() / n_vocab;
        std::vector<float> ref(n_rows * n_vocab);
        head_rows(g, line, S, P - 1, G + 1, [&](size_t r, const float * x) {
            ref_hash[r] = fnv(x, n_vocab);
            ref_argmax[r] = std::max_element(x, x + n_vocab) - x;
            if (r < n_rows) memcpy(&ref[r * n_vocab], x, n_vocab * 4);
        });
        printf("  as one prefill: the bits of the chained layers %s, twice the same bits %s\n", same_chain ? "yes" : "NO", last[0] == last[1] ? "yes" : "NO");
        CHECK(same_chain && last[0] == last[1]);
        const diff dl = compare(ref.data(), a_logits.as<float>(), n_rows, n_vocab, moved.data() + P - 1), dl_every = compare(ref.data(), a_logits.as<float>(), n_rows, n_vocab, nullptr);
        printf("  logits of the first %zu generated positions: relative L2 %.2e (gate %.0e), max abs %.2e; every row %.2e\n", n_rows, dl.rel, tol_logits, dl.max_abs, dl_every.rel);
        CHECK(dl.rel <= tol_logits);
        size_t n_argmax = 0, n_far = 0;
        for (size_t t = 0; t <= G; t++) {
            const int64_t theirs = a_argmax.as<int64_t>()[t];
            if (ref_argmax[t] == theirs) continue;
            const float margin = a_margin.as<float>()[t];
            printf("  argmax at generated position %zu: %lld, HF %lld with a top-2 margin of %.2e\n", t, (long long) ref_argmax[t], (long long) theirs, margin);
            n_argmax++;
            n_far += margin >= small_margin;
        }
        printf("  argmax at all %zu generated positions: %zu differ from HF's\n", G + 1, n_argmax);
        CHECK_EQ(n_far, (size_t) 0);

        // ---- 4. decoding under the release's guards, every step against that pass
        {
            decoder * d = open(S + 16, false);
            ngram_guard ng = { 35, p.n_views > 1 ? 1024 : 128, {} };
            page_guard pg;
            pg.expected_pages = (int) p.n_views; pg.max_page_tokens = 20000; pg.page_id = page_token; pg.eos_id = eos;
            std::vector<int32_t> out, banned;
            std::vector<float> logits(n_vocab);
            size_t same = 0, forced_steps = 0, n_banned = 0;
            CHECK(dec_prefill(d, p.plan, p.global, p.tiles, err));
            while (out.size() < G + 8) {
                const int32_t must = guard_chain(ng, pg, out.data(), out.size(), banned);
                if (must >= 0) { forced_steps++; break; }
                const int32_t id = dec_next(d, banned.data(), banned.size());
                if (id < 0) break;
                gpu_read(g, dec_logits(d), logits.data(), n_vocab * 4);
                same += out.size() <= G && fnv(logits.data(), n_vocab) == ref_hash[out.size()];
                n_banned += !banned.empty();
                out.push_back(id);
                if (id == eos) break;
            }
            std::vector<int32_t> want = p.gen;
            want.push_back(eos);
            const size_t at = std::mismatch(out.begin(), out.end(), want.begin(), want.end()).first - out.begin();
            printf("  decoding under the guards: %zu tokens, %s HF's (first difference at %zu); step logits bit-identical to the pass on %zu of %zu;\n"
                   "  tokens banned at %zu steps, a forced token at %zu\n", out.size(), out == want ? "equal to" : "DIFFERENT FROM", at, same, G + 1, n_banned, forced_steps);
            CHECK(out == want);
            CHECK_EQ(same, G + 1);
            CHECK_EQ(forced_steps, (size_t) 0);
            dec_close(d);
        }

        // ---- 5. the prompt and the first m generated tokens: the first rows of the pass over all of them
        {
            const size_t m = G / 2;
            prompt_plan part = p.plan;
            for (size_t i = 0; i < m; i++) { part.ids.push_back(p.gen[i]); part.slots.push_back({ SLOT_TOKEN, p.gen[i] }); }
            CHECK(dec_prefill_forced(line, part, p.global, p.tiles, (uint32_t) P, err));
            const bool same = memcmp(read(dec_hidden(line, n_layer - 1), (P + m) * c), full_last.data(), (P + m) * c * 4) == 0;
            printf("  a pass over the prompt and the first %zu generated tokens: the last layer's bits those of the pass over all %s\n", m, same ? "yes" : "NO");
            CHECK(same);
        }

        for (gbuf f : { ba, bb, bx, by, bq, bk, bsel, bz, p.global, p.tiles }) gpu_free(g, f);
        dec_close(line);
    }
    gpu_close(g);
    return test_result("gpu_dec_dash");
}
