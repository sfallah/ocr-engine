#include "enc_sam.h"

#include "interp.h"
#include "ops_sam.h"

#include <algorithm>

namespace eng {

namespace {

const float attn_scale = 0.125f;   // 1 / sqrt(64): the attention ops are built for heads of 64
// Images of a pass that are encoded at once: two 640 tiles fit the scratch of one 1024 view, and larger chunks
// were not faster.
const uint32_t chunk = 2;

// a tensor of exactly these dims (fastest axis first); a matrix may be bf16, anything else is f32
bool bind(const gguf_file & f, gbuf file, const std::string & name, const std::vector<uint64_t> & dims, bool matrix, gweight & w, std::string & err) {
    const gguf_tensor * t = f.tensor(name);
    if (!t || t->dims != dims || (t->type != TENSOR_F32 && !(matrix && t->type == TENSOR_BF16))) {
        err = "SAM: " + name + " is missing or has an unexpected shape or type";
        return false;
    }
    w = gpu_tensor(file, *t);
    return true;
}

// a square kernel whose patch rows and outputs fit op_gemm; stride and padding are not in the file
bool bind_conv(const gguf_file & f, gbuf file, const std::string & name, uint32_t stride, uint32_t pad, enc_sam::conv & cv, std::string & err) {
    const gguf_tensor * t = f.tensor(name);
    if (!t || t->dims.size() != 4 || t->dims[0] != t->dims[1] || (t->type != TENSOR_F32 && t->type != TENSOR_BF16)
        || t->dims[0] * t->dims[1] * t->dims[2] % 8 || t->dims[3] % 64) {
        err = "SAM: " + name + " is missing or has an unexpected shape or type";
        return false;
    }
    cv.w = gpu_tensor(file, *t);
    cv.k = (uint32_t) t->dims[0];
    cv.c_in = (uint32_t) t->dims[2];
    cv.c_out = (uint32_t) t->dims[3];
    cv.stride = stride;
    cv.pad = pad;
    return true;
}

// the view of a size that takes n images, at once or in one pass
const enc_sam::view * find_view(const enc_sam & s, uint32_t size, uint32_t n, bool at_once, std::string & err) {
    for (const enc_sam::view & v : s.views) {
        if (v.side * s.patch.stride == size && n >= 1 && n <= (at_once ? v.chunk : v.max_n)) return &v;
    }
    err = "SAM: not set up for a pass of " + std::to_string(n) + " x " + std::to_string(size) + " x " + std::to_string(size) + " pixels";
    return nullptr;
}

void set_shape(enc_sam & s, const enc_sam::view & v, uint32_t n) {
    s.cur = &v;
    s.n_img = n;
    s.side = v.side;
}

} // namespace

bool enc_sam_init(enc_sam & s, gpu * g, const gguf_file & f, gbuf file, const std::vector<sam_view> & views, bool keep_stages, std::string & err) {
    int64_t heads = 0, n_blocks = 0, c = 0, win = 0;
    f.get_int("clip.vision.sam.head_count", heads);
    f.get_int("clip.vision.sam.block_count", n_blocks);
    f.get_int("clip.vision.sam.embedding_length", c);
    f.get_int("clip.vision.window_size", win);
    const gguf_tensor * pos = f.tensor("v.sam.pos_embd.weight"), * lin1_b = f.tensor("v.sam.blk.0.mlp.lin1.bias");
    const uint64_t side = pos && pos->dims.size() == 4 ? pos->dims[1] : 0, c_ffn = lin1_b ? lin1_b->count() : 0;
    if (!f.get_f32("clip.vision.attention.layer_norm_epsilon", s.eps) || heads <= 0 || n_blocks <= 0 || c != heads * 64
        || win < 5 || (uint64_t) win > side || side > 64 || !c_ffn || c_ffn % 64) {
        err = "SAM: unsupported geometry (heads of 64, a grid of at most 64 x 64, windows of at least 5 x 5, widths in multiples of 64)";
        return false;
    }
    s.g = g;
    s.win = (uint32_t) win;
    s.c = (uint32_t) c;
    s.c_ffn = (uint32_t) c_ffn;
    s.heads = (uint32_t) heads;

    const auto vec = [&](const std::string & name, uint64_t n, gweight & w) { return bind(f, file, name, { n }, false, w, err); };
    const auto mat = [&](const std::string & name, uint64_t n_in, uint64_t n_out, gweight & w) { return bind(f, file, name, { n_in, n_out }, true, w, err); };
    const size_t w = s.c, ffn = s.c_ffn;
    if (!bind_conv(f, file, "v.sam.patch_embd.weight", 16, 0, s.patch, err) || !bind_conv(f, file, "v.sam.neck.0.weight", 1, 0, s.neck0, err)
        || !bind_conv(f, file, "v.sam.neck.2.weight", 1, 1, s.neck2, err) || !bind_conv(f, file, "v.sam.net_2.weight", 2, 1, s.net2, err)
        || !bind_conv(f, file, "v.sam.net_3.weight", 2, 1, s.net3, err)) return false;
    if (s.patch.c_in != 3 || s.patch.k != s.patch.stride || s.patch.c_out != w || s.neck0.c_in != w || s.neck2.c_in != s.neck0.c_out
        || s.net2.c_in != s.neck2.c_out || s.net3.c_in != s.net2.c_out) {
        err = "SAM: the convolutions do not chain";
        return false;
    }
    enc_sam::view stored;   // the grid of the file
    stored.side = (uint32_t) side;
    stored.pos_h.resize(n_blocks);
    stored.pos_w.resize(n_blocks);
    if (!vec("v.sam.patch_embd.bias", w, s.patch_b) || !bind(f, file, "v.sam.pos_embd.weight", { w, side, side, 1 }, false, stored.pos, err)
        || !vec("v.sam.neck.1.weight", s.neck0.c_out, s.neck_ln1_w) || !vec("v.sam.neck.1.bias", s.neck0.c_out, s.neck_ln1_b)
        || !vec("v.sam.neck.3.weight", s.neck2.c_out, s.neck_ln2_w) || !vec("v.sam.neck.3.bias", s.neck2.c_out, s.neck_ln2_b)) return false;
    s.blocks.resize(n_blocks);
    for (int64_t i = 0; i < n_blocks; i++) {
        const std::string p = "v.sam.blk." + std::to_string(i) + ".";
        enc_sam::block & b = s.blocks[i];
        // a block is global when its tables are stored for the whole grid
        const gguf_tensor * tab = f.tensor(p + "attn.pos_h.weight");
        const uint64_t rows = tab && tab->dims.size() == 2 ? tab->dims[1] : 0;
        b.global = rows == 2 * side - 1;
        if (!b.global && rows != 2 * (uint64_t) win - 1) {
            err = "SAM: " + p + "attn.pos_h.weight has " + std::to_string(rows) + " rows, for neither the grid of the file nor a window";
            return false;
        }
        if (!vec(p + "pre_ln.weight", w, b.ln1_w) || !vec(p + "pre_ln.bias", w, b.ln1_b)
            || !mat(p + "attn.qkv.weight", w, 3 * w, b.qkv_w) || !vec(p + "attn.qkv.bias", 3 * w, b.qkv_b)
            || !bind(f, file, p + "attn.pos_h.weight", { 64, rows }, false, stored.pos_h[i], err)
            || !bind(f, file, p + "attn.pos_w.weight", { 64, rows }, false, stored.pos_w[i], err)
            || !mat(p + "attn.out.weight", w, w, b.out_w) || !vec(p + "attn.out.bias", w, b.out_b)
            || !vec(p + "post_ln.weight", w, b.ln2_w) || !vec(p + "post_ln.bias", w, b.ln2_b)
            || !mat(p + "mlp.lin1.weight", w, ffn, b.lin1_w) || !vec(p + "mlp.lin1.bias", ffn, b.lin1_b)
            || !mat(p + "mlp.lin2.weight", ffn, w, b.lin2_w) || !vec(p + "mlp.lin2.bias", w, b.lin2_b)) return false;
    }

    // the tables of a view: the absolute one resized as an image, those of the global blocks along their rows
    const auto host = [&](const gweight & t) { return (const float *) (f.base() + t.b.offset - file.offset); };
    bool short_of_memory = false;
    const auto get = [&](size_t len) { const gbuf b = gpu_try_alloc(g, len); short_of_memory |= !b.id; return b; };
    for (const sam_view & sv : views) {
        enc_sam::view v = stored;
        v.side = sv.size / s.patch.stride;
        v.max_n = sv.max_n;
        v.chunk = keep_stages ? v.max_n : std::min(v.max_n, chunk);
        if (sv.size % s.patch.stride || v.side < s.win || v.side > 80 || !v.max_n) {
            err = "SAM: cannot be set up for views of " + std::to_string(sv.size) + " x " + std::to_string(sv.size)
                + " pixels (grids of at most 80 x 80 tokens, not smaller than a window)";
            return false;
        }
        if (v.side != stored.side) {
            const size_t n_pos = (size_t) v.side * v.side * w, rows = 2 * v.side - 1;
            const size_t n_global = std::count_if(s.blocks.begin(), s.blocks.end(), [](const enc_sam::block & b) { return b.global; });
            std::vector<float> tab(n_pos + n_global * 2 * rows * 64);
            v.tables = get(tab.size() * 4);
            v.pos.b = v.tables;
            interp_bicubic_aa(host(stored.pos), side, v.side, w, tab.data());
            size_t at = n_pos;
            for (int64_t i = 0; i < n_blocks; i++) {
                if (!s.blocks[i].global) continue;
                for (std::vector<gweight> * t : { &v.pos_h, &v.pos_w }) {
                    interp_linear(host((*t)[i]), 2 * side - 1, rows, 64, &tab[at]);
                    (*t)[i].b = { v.tables.id, at * 4 };
                    at += rows * 64;
                }
            }
            if (v.tables.id) gpu_write(g, v.tables, tab.data(), tab.size() * 4);
        }
        s.views.push_back(v);
    }
    if (!enc_sam_shape(s, views.empty() ? 0 : views[0].size, 1, err)) return false;

    // every buffer for the chunk of the view that needs it largest, the output for the pass
    const auto alloc = [&](size_t bytes) { s.bufs.push_back({ get(bytes), bytes }); return s.bufs.back().b; };
    // tokens of the grids and of their windows, positions of net_2 and net_3, values of wide and of rel_h per head
    size_t n = 0, n_part = 0, n2 = 0, n3 = 0, n_wide = 0, n_rel = 0;
    for (const enc_sam::view & v : s.views) {
        const auto patch_rows = [&](const enc_sam::conv & cv, uint32_t in) { const size_t so = cv.out(in); return rows8(v.chunk * so * so) * cv.c_in * cv.k * cv.k; };
        const uint32_t s2 = s.net2.out(v.side), s3 = s.net3.out(s2), nw = (v.side + s.win - 1) / s.win;
        const size_t vn = (size_t) v.chunk * v.side * v.side, vn_part = (size_t) v.chunk * nw * nw * s.win * s.win;
        n = std::max(n, vn);
        n_part = std::max(n_part, vn_part);
        n2 = std::max(n2, (size_t) v.chunk * s2 * s2);
        n3 = std::max(n3, (size_t) v.max_n * s3 * s3);
        n_wide = std::max({ n_wide, rows8(vn_part) * 3 * w, rows8(vn) * ffn, patch_rows(s.patch, v.side * s.patch.stride),
                            patch_rows(s.neck2, v.side), patch_rows(s.net2, v.side), patch_rows(s.net3, s2) });
        n_rel = std::max({ n_rel, vn * v.side, vn_part * s.win });
    }
    const size_t tokens = rows8(n_part) * std::max({ w, (size_t) s.neck0.c_out, (size_t) s.neck2.c_out }) * 4;
    s.x.resize(keep_stages ? n_blocks + 2 : 1);
    for (gbuf & b : s.x) b = alloc(rows8(n) * w * 4);
    s.neck_out = alloc(rows8(n) * s.neck2.c_out * 4);
    s.net2_out = alloc(rows8(n2) * s.net2.c_out * 4);
    // 8 rows to spare: a chunk is written in whole tiles of 8 rows wherever it starts
    s.out = alloc((rows8(n3) + 8) * s.net3.c_out * 4);
    for (gbuf * b : { &s.h, &s.t, &s.o, &s.mid }) *b = alloc(tokens);
    s.wide = alloc(n_wide * 4);
    for (gbuf * b : { &s.q, &s.k, &s.v }) *b = alloc(n_part * w * 4);
    for (gbuf * b : { &s.rel_h, &s.rel_w }) *b = alloc(n_rel * s.heads * 4);
    s.row_max = alloc(n_part * s.heads * 4);
    if (short_of_memory) err = "SAM: not enough GPU memory for these views";
    return !short_of_memory;
}

void enc_sam_free(enc_sam & s) {
    for (const enc_sam::owned & o : s.bufs) gpu_free(s.g, o.b);
    for (const enc_sam::view & v : s.views) gpu_free(s.g, v.tables);
    s = {};
}

bool enc_sam_shape(enc_sam & s, uint32_t size, uint32_t n, std::string & err) {
    const enc_sam::view * v = find_view(s, size, n, true, err);
    if (v) set_shape(s, *v, n);
    return v != nullptr;
}

void enc_sam_conv(enc_sam & s, const enc_sam::conv & cv, gbuf x, bool chw, uint32_t side, gbuf y) {
    const uint32_t so = cv.out(side), n_in = cv.c_in * cv.k * cv.k;
    if (chw || cv.k > 1 || cv.stride > 1) {
        op_conv_patches(s.g, x, s.wide, s.n_img, cv.c_in, side, cv.k, cv.stride, cv.pad, chw);
        x = s.wide;
    }
    op_gemm(s.g, x, cv.w, y, s.n_img * so * so, n_in, cv.c_out);
}

void enc_sam_patch_embed(enc_sam & s, gbuf pixels, gbuf y) {
    enc_sam_conv(s, s.patch, pixels, true, s.side * s.patch.stride, y);
    op_bias_act(s.g, y, s.patch_b, y, s.n_img * s.side * s.side, s.c, ACT_NONE);
}

void enc_sam_add_pos(enc_sam & s, gbuf x, gbuf y) {
    const uint64_t image = (uint64_t) s.side * s.side * s.c * 4;
    for (uint32_t i = 0; i < s.n_img; i++) {
        op_bias_add(s.g, { x.id, x.offset + i * image }, {}, s.cur->pos.b, { y.id, y.offset + i * image }, s.side * s.side, s.c);
    }
}

void enc_sam_attn(enc_sam & s, uint32_t i, gbuf x, gbuf y) {
    const enc_sam::block & b = s.blocks[i];
    gpu * g = s.g;
    const uint32_t w = s.c, side = b.global ? s.side : s.win, nw = b.global ? 1 : (s.side + s.win - 1) / s.win;
    const uint32_t n_win = s.n_img * nw * nw, n = n_win * side * side;
    op_gemm(g, x, b.qkv_w, s.wide, n, w, 3 * w);
    op_sam_qkv_split(g, s.wide, b.qkv_b, s.q, s.k, s.v, n_win, side * side, s.heads);
    op_sam_rel_pos(g, s.q, s.cur->pos_h[i], s.cur->pos_w[i], s.rel_h, s.rel_w, n_win, side, s.heads);
    op_sam_attn(g, s.q, s.k, s.v, s.rel_h, s.rel_w, s.row_max, s.o, n_win, side, s.heads, attn_scale);
    op_gemm(g, s.o, b.out_w, y, n, w, w);
}

void enc_sam_block(enc_sam & s, uint32_t i, gbuf x, gbuf y) {
    const enc_sam::block & b = s.blocks[i];
    gpu * g = s.g;
    const uint32_t n = s.n_img * s.side * s.side, w = s.c;
    op_layernorm(g, x, b.ln1_w, b.ln1_b, s.h, n, w, s.eps);
    if (b.global) {
        enc_sam_attn(s, i, s.h, s.t);
        op_bias_add(g, s.t, b.out_b, x, s.mid, n, w);
    } else {   // the windows are cut after the norm, so their padding is zero
        op_window_partition(g, s.h, s.t, s.n_img, s.side, s.win, w);
        enc_sam_attn(s, i, s.t, s.h);
        op_window_unpartition_add(g, s.h, b.out_b, x, s.mid, s.n_img, s.side, s.win, w);
    }
    op_layernorm(g, s.mid, b.ln2_w, b.ln2_b, s.h, n, w, s.eps);
    op_gemm(g, s.h, b.lin1_w, s.wide, n, w, s.c_ffn);
    op_bias_act(g, s.wide, b.lin1_b, s.wide, n, s.c_ffn, ACT_GELU_ERF);
    op_gemm(g, s.wide, b.lin2_w, s.t, n, s.c_ffn, w);
    op_bias_add(g, s.t, b.lin2_b, s.mid, y, n, w);
}

void enc_sam_neck(enc_sam & s, gbuf x, gbuf y) {
    const uint32_t n = s.n_img * s.side * s.side;
    enc_sam_conv(s, s.neck0, x, false, s.side, s.h);
    op_layernorm(s.g, s.h, s.neck_ln1_w, s.neck_ln1_b, s.t, n, s.neck0.c_out, s.eps);
    enc_sam_conv(s, s.neck2, s.t, false, s.side, s.h);
    op_layernorm(s.g, s.h, s.neck_ln2_w, s.neck_ln2_b, y, n, s.neck2.c_out, s.eps);
}

gbuf enc_sam_run(enc_sam & s, gbuf pixels, uint32_t size, uint32_t n_img, std::string & err) {
    const enc_sam::view * v = find_view(s, size, n_img, false, err);
    if (!v) return {};
    const size_t k = s.x.size(), n = s.blocks.size();
    const uint32_t side3 = s.net3.out(s.net2.out(v->side));
    const uint64_t in = (uint64_t) s.patch.c_in * size * size * 4, out = (uint64_t) side3 * side3 * s.net3.c_out * 4;   // bytes of an image
    for (uint32_t done = 0; done < n_img; done += s.n_img) {
        set_shape(s, *v, std::min(v->chunk, n_img - done));
        enc_sam_patch_embed(s, { pixels.id, pixels.offset + done * in }, s.x[0]);
        enc_sam_add_pos(s, s.x[0], s.x[1 % k]);
        for (size_t i = 0; i < n; i++) enc_sam_block(s, (uint32_t) i, s.x[(i + 1) % k], s.x[(i + 2) % k]);
        enc_sam_neck(s, s.x[(n + 1) % k], s.neck_out);
        enc_sam_conv(s, s.net2, s.neck_out, false, s.side, s.net2_out);
        enc_sam_conv(s, s.net3, s.net2_out, false, s.net2.out(s.side), { s.out.id, s.out.offset + done * out });
    }
    return s.out;
}

} // namespace eng
