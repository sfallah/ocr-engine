#include "enc_clip.h"

#include "interp.h"
#include "ops_clip.h"

#include <algorithm>
#include <cmath>

namespace eng {

namespace {

const float ln_eps = 1e-5f;   // not in the file: its layer_norm_epsilon is SAM's
// Images of a pass that are encoded at once. A chunk costs about 3 ms of GPU time on top of its images: chunks of
// 2 tiles, which fit the scratch of the 1024 view, are 0.75 ms a tile slower than these, which take 6 MiB more;
// chunks of 8 gain another 0.35 ms a tile for 18 MiB.
const uint32_t chunk = 4;

// a tensor of exactly these dims (fastest axis first); a matrix may be bf16, anything else is f32
bool resolve(const gguf_file & f, gbuf file, const std::string & name, const std::vector<uint64_t> & dims, bool matrix, gweight & w, std::string & err) {
    const gguf_tensor * t = f.tensor(name);
    if (!t || t->dims != dims || (t->type != TENSOR_F32 && !(matrix && t->type == TENSOR_BF16))) {
        err = "CLIP: " + name + " is missing or has an unexpected shape or type";
        return false;
    }
    w = gpu_tensor(file, *t);
    return true;
}

// the rows that hold the tokens of the pass, up to the last token of the last image
uint32_t rows(const enc_clip & c) { return (c.n_img - 1) * (uint32_t) rows8(c.n) + c.n; }

// the view of a grid that takes n images, at once or in one pass
const enc_clip::view * find_view(const enc_clip & c, uint32_t n_pos, uint32_t n, bool at_once, std::string & err) {
    for (const enc_clip::view & v : c.views) {
        if (v.n == n_pos + 1 && n >= 1 && n <= (at_once ? v.chunk : v.max_n)) return &v;
    }
    err = "CLIP: not set up for a pass of " + std::to_string(n) + " x " + std::to_string(n_pos) + " positions";
    return nullptr;
}

void set_shape(enc_clip & c, const enc_clip::view & v, uint32_t n) {
    c.cur = &v;
    c.n_img = n;
    c.n = v.n;
    c.out = v.out;
}

} // namespace

bool enc_clip_init(enc_clip & c, gpu * g, const gguf_file & f, gbuf file, const std::vector<clip_view> & views, bool keep_stages, std::string & err) {
    int64_t heads = 0, n_layers = 0;
    if (!f.get_int("clip.vision.attention.head_count", heads) || !f.get_int("clip.vision.block_count", n_layers) || heads <= 0 || n_layers <= 0) {
        err = "CLIP: no head count or block count in the file";
        return false;
    }
    // the sizes come from the tensors: the file's feed_forward_length is not the FFN width
    const auto count = [&](const char * name) { const gguf_tensor * t = f.tensor(name); return t ? t->count() : 0; };
    const uint64_t w = count("v.class_embd"), n = w ? count("v.position_embd.weight") / w : 0;
    const uint64_t ffn = count("v.blk.0.ffn_up.bias"), out = count("mm.model.fc.bias");
    const auto vec = [&](const std::string & name, uint64_t len, gweight & v) { return resolve(f, file, name, { len }, false, v, err); };
    const auto mat = [&](const std::string & name, uint64_t n_in, uint64_t n_out, gweight & m) { return resolve(f, file, name, { n_in, n_out }, true, m, err); };
    gweight pos;   // class row, then the grid of the file
    if (!vec("v.class_embd", w, c.class_embd) || !resolve(f, file, "v.position_embd.weight", { w, n }, false, pos, err)
        || !vec("v.pre_ln.weight", w, c.pre_ln_w) || !vec("v.pre_ln.bias", w, c.pre_ln_b)
        || !mat("mm.model.fc.weight", 2 * w, out, c.proj_w) || !vec("mm.model.fc.bias", out, c.proj_b)) return false;
    c.layers.clear();
    for (int64_t i = 0; i < n_layers; i++) {
        const std::string p = "v.blk." + std::to_string(i) + ".";
        enc_clip::layer & l = c.layers.emplace_back();
        if (!vec(p + "ln1.weight", w, l.ln1_w) || !vec(p + "ln1.bias", w, l.ln1_b)
            || !mat(p + "attn_qkv.weight", w, 3 * w, l.qkv_w) || !vec(p + "attn_qkv.bias", 3 * w, l.qkv_b)
            || !mat(p + "attn_out.weight", w, w, l.out_w) || !vec(p + "attn_out.bias", w, l.out_b)
            || !vec(p + "ln2.weight", w, l.ln2_w) || !vec(p + "ln2.bias", w, l.ln2_b)
            || !mat(p + "ffn_up.weight", w, ffn, l.up_w) || !vec(p + "ffn_up.bias", ffn, l.up_b)
            || !mat(p + "ffn_down.weight", ffn, w, l.down_w) || !vec(p + "ffn_down.bias", w, l.down_b)) return false;
    }
    const uint64_t side = (uint64_t) std::llround(std::sqrt((double) (n ? n - 1 : 0)));
    if (w != (uint64_t) heads * 64 || n < 2 || side * side != n - 1 || ffn % 64 || out % 64) {
        err = "CLIP: unsupported sizes (the kernels take heads of 64 and widths in multiples of 64, the position table is for a square grid)";
        return false;
    }
    c.g = g;
    c.c = (uint32_t) w;
    c.c_ffn = (uint32_t) ffn;
    c.c_out = (uint32_t) out;
    c.heads = (uint32_t) heads;

    // every buffer for the chunk of the view that needs it largest; a view keeps the output of a pass until its
    // next one, so the rows of the tiles and of the global view of a page are there together
    const auto bytes = [](size_t rows, size_t cols) { return rows8(rows) * cols * 4; };
    size_t n_rows = 0, n_out = 0;
    bool short_of_memory = false;
    const auto get = [&](size_t len) { const gbuf b = gpu_try_alloc(g, len); short_of_memory |= !b.id; return b; };
    for (const clip_view & cv : views) {
        enc_clip::view v;
        v.n = cv.n_pos + 1;
        v.max_n = cv.max_n;
        v.chunk = keep_stages ? v.max_n : std::min(v.max_n, chunk);
        v.pos = pos;
        const uint64_t vside = (uint64_t) std::llround(std::sqrt((double) cv.n_pos));
        if (!vside || vside * vside != cv.n_pos || !v.max_n) {
            err = "CLIP: cannot be set up for views of " + std::to_string(cv.n_pos) + " positions (square grids only)";
            return false;
        }
        if (v.n != n) {
            const float * stored = (const float *) (f.base() + pos.b.offset - file.offset);
            std::vector<float> tab(v.n * w);
            std::copy(stored, stored + w, tab.begin());
            interp_bicubic_aa(stored + w, side, vside, w, &tab[w]);
            v.table = get(tab.size() * 4);
            if (v.table.id) gpu_write(g, v.table, tab.data(), tab.size() * 4);
            v.pos.b = v.table;
        }
        // 8 rows to spare: a chunk is written in whole tiles of 8 rows wherever it starts
        v.out = get(bytes((size_t) v.max_n * cv.n_pos + 8, out));
        c.views.push_back(v);
        n_rows = std::max(n_rows, v.chunk * rows8(v.n));
        n_out = std::max(n_out, (size_t) v.chunk * cv.n_pos);
    }
    if (!enc_clip_shape(c, views.empty() ? 0 : views[0].n_pos, 1, err)) return false;
    c.x.resize(keep_stages ? c.layers.size() + 2 : 2);
    for (gbuf & b : c.x) b = get(bytes(n_rows, w));
    c.h = get(bytes(n_rows, w));
    c.mid = get(bytes(n_rows, w));
    c.t = get(bytes(n_rows, w));
    c.wide = get(bytes(n_rows, std::max(3 * w, ffn)));
    c.proj_in = get(bytes(n_out, 2 * w));
    if (short_of_memory) err = "CLIP: not enough GPU memory for these views";
    return !short_of_memory;
}

void enc_clip_free(enc_clip & c) {
    for (gbuf b : c.x) gpu_free(c.g, b);
    for (gbuf b : { c.h, c.mid, c.t, c.wide, c.proj_in }) gpu_free(c.g, b);
    for (const enc_clip::view & v : c.views) for (gbuf b : { v.table, v.out }) gpu_free(c.g, b);
    c = {};
}

bool enc_clip_shape(enc_clip & c, uint32_t n_pos, uint32_t n, std::string & err) {
    const enc_clip::view * v = find_view(c, n_pos, n, true, err);
    if (v) set_shape(c, *v, n);
    return v != nullptr;
}

void enc_clip_embed(enc_clip & c, gbuf sam, gbuf y) {
    op_clip_embed(c.g, sam, c.class_embd, c.cur->pos, y, c.n_img, c.n - 1, c.c);
}

void enc_clip_pre_ln(enc_clip & c, gbuf x, gbuf y) {
    op_layernorm(c.g, x, c.pre_ln_w, c.pre_ln_b, y, rows(c), c.c, ln_eps);
}

void enc_clip_layer(enc_clip & c, uint32_t i, gbuf x, gbuf y) {
    const enc_clip::layer & l = c.layers[i];
    gpu * g = c.g;
    const uint32_t n = rows(c), w = c.c;
    op_layernorm(g, x, l.ln1_w, l.ln1_b, c.h, n, w, ln_eps);
    op_gemm(g, c.h, l.qkv_w, c.wide, n, w, 3 * w);
    op_bias_act(g, c.wide, l.qkv_b, c.wide, n, 3 * w, ACT_NONE);
    op_clip_attn(g, c.wide, c.h, c.n_img, c.n, c.heads);
    op_gemm(g, c.h, l.out_w, c.t, n, w, w);
    op_bias_add(g, c.t, l.out_b, x, c.mid, n, w);
    op_layernorm(g, c.mid, l.ln2_w, l.ln2_b, c.h, n, w, ln_eps);
    op_gemm(g, c.h, l.up_w, c.wide, n, w, c.c_ffn);
    op_bias_act(g, c.wide, l.up_b, c.wide, n, c.c_ffn, ACT_QUICK_GELU);
    op_gemm(g, c.wide, l.down_w, c.t, n, c.c_ffn, w);
    op_bias_add(g, c.t, l.down_b, c.mid, y, n, w);
}

void enc_clip_proj_in(enc_clip & c, gbuf x, gbuf sam, gbuf y) {
    op_clip_concat(c.g, { x.id, x.offset + c.c * 4 }, sam, y, c.n_img, c.n - 1, (uint32_t) rows8(c.n), c.c, c.c);
}

void enc_clip_project(enc_clip & c, gbuf x, gbuf y) {
    const uint32_t n = c.n_img * (c.n - 1);
    op_gemm(c.g, x, c.proj_w, y, n, 2 * c.c, c.c_out);
    op_bias_act(c.g, y, c.proj_b, y, n, c.c_out, ACT_NONE);
}

gbuf enc_clip_run(enc_clip & c, gbuf sam, uint32_t n_pos, uint32_t n_img, std::string & err) {
    const enc_clip::view * v = find_view(c, n_pos, n_img, false, err);
    if (!v) return {};
    const size_t k = c.x.size(), n_layers = c.layers.size();
    const uint64_t in = (uint64_t) n_pos * c.c * 4, out = (uint64_t) n_pos * c.c_out * 4;   // bytes of an image
    for (uint32_t done = 0; done < n_img; done += c.n_img) {
        set_shape(c, *v, std::min(v->chunk, n_img - done));
        const gbuf x = { sam.id, sam.offset + done * in };
        enc_clip_embed(c, x, c.x[0]);
        enc_clip_pre_ln(c, c.x[0], c.x[1]);
        for (size_t i = 0; i < n_layers; i++) enc_clip_layer(c, (uint32_t) i, c.x[(i + 1) % k], c.x[(i + 2) % k]);
        enc_clip_proj_in(c, c.x[(n_layers + 1) % k], x, c.proj_in);
        enc_clip_project(c, c.proj_in, { c.out.id, c.out.offset + done * out });
    }
    return c.out;
}

} // namespace eng
