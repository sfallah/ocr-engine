#include "enc_qwen.h"

#include "ops_qwen.h"

#include <algorithm>
#include <cmath>

namespace eng {

namespace {

const double rope_base = 1000000.0;   // not in the file
// Images of a pass that are encoded at once.
const uint32_t chunk = 4;

// a tensor of exactly these dims (fastest axis first); a matrix is bf16, anything else is f32
bool resolve(const gguf_file & f, gbuf file, const std::string & name, const std::vector<uint64_t> & dims, bool matrix, gweight & w, std::string & err) {
    const gguf_tensor * t = f.tensor(name);
    if (!t || t->dims != dims || t->type != (matrix ? TENSOR_BF16 : TENSOR_F32)) {
        err = "Qwen2 tower: " + name + " is missing or has an unexpected shape or type";
        return false;
    }
    w = gpu_tensor(file, *t);
    return true;
}

// the view of a grid that takes n images, at once or in one pass
const enc_qwen::view * find_view(const enc_qwen & e, uint32_t n_pos, uint32_t n, bool at_once, std::string & err) {
    for (const enc_qwen::view & v : e.views) {
        if (v.n == n_pos && n >= 1 && n <= (at_once ? v.chunk : v.max_n)) return &v;
    }
    err = "Qwen2 tower: not set up for a pass of " + std::to_string(n) + " x " + std::to_string(n_pos) + " positions";
    return nullptr;
}

void set_shape(enc_qwen & e, const enc_qwen::view & v, uint32_t n) {
    e.cur = &v;
    e.n_img = n;
    e.n = v.n;
    e.out = v.out;
}

} // namespace

bool enc_qwen_init(enc_qwen & e, gpu * g, const gguf_file & f, gbuf file, const std::vector<qwen_view> & views, bool keep_stages, std::string & err) {
    int64_t heads = 0, kv_heads = 0, n_layers = 0;
    if (!f.get_int("clip.vision.attention.head_count", heads) || !f.get_int("clip.vision.attention.head_count_kv", kv_heads)
        || !f.get_int("clip.vision.block_count", n_layers) || !f.get_f32("clip.vision.attention.layer_norm_epsilon", e.eps)
        || heads <= 0 || kv_heads <= 0 || heads % kv_heads || n_layers <= 0) {
        err = "Qwen2 tower: no head counts, block count or norm epsilon in the file";
        return false;
    }
    // the sizes come from the tensors
    const auto count = [&](const char * name) { const gguf_tensor * t = f.tensor(name); return t ? t->count() : 0; };
    const uint64_t w = count("v.post_ln.weight"), kv = (uint64_t) kv_heads * 64, ffn = w ? count("v.blk.0.ffn_gate.weight") / w : 0, out = count("mm.model.fc.bias");
    if (w != (uint64_t) heads * 64 || !ffn || ffn % 64 || !out || out % 64) {
        err = "Qwen2 tower: unsupported sizes (the kernels take heads of 64 and widths in multiples of 64)";
        return false;
    }
    const auto vec = [&](const std::string & name, uint64_t len, gweight & v) { return resolve(f, file, name, { len }, false, v, err); };
    const auto mat = [&](const std::string & name, uint64_t n_in, uint64_t n_out, gweight & m) { return resolve(f, file, name, { n_in, n_out }, true, m, err); };
    if (!vec("v.post_ln.weight", w, e.post_ln) || !mat("mm.model.fc.weight", w, out, e.proj_w) || !vec("mm.model.fc.bias", out, e.proj_b)) return false;
    e.layers.clear();
    for (int64_t i = 0; i < n_layers; i++) {
        const std::string p = "v.blk." + std::to_string(i) + ".";
        enc_qwen::layer & l = e.layers.emplace_back();
        if (!vec(p + "ln1.weight", w, l.ln1) || !mat(p + "attn_q.weight", w, w, l.q_w) || !vec(p + "attn_q.bias", w, l.q_b)
            || !mat(p + "attn_k.weight", w, kv, l.k_w) || !vec(p + "attn_k.bias", kv, l.k_b)
            || !mat(p + "attn_v.weight", w, kv, l.v_w) || !vec(p + "attn_v.bias", kv, l.v_b)
            || !mat(p + "attn_out.weight", w, w, l.out_w) || !vec(p + "ln2.weight", w, l.ln2)
            || !mat(p + "ffn_gate.weight", w, ffn, l.gate_w) || !mat(p + "ffn_up.weight", w, ffn, l.up_w)
            || !mat(p + "ffn_down.weight", ffn, w, l.down_w)) return false;
    }
    e.g = g;
    e.c = (uint32_t) w;
    e.c_kv = (uint32_t) kv;
    e.c_ffn = (uint32_t) ffn;
    e.c_out = (uint32_t) out;
    e.heads = (uint32_t) heads;
    e.kv_heads = (uint32_t) kv_heads;

    // every buffer for the chunk of the view that needs it largest; a view keeps the output of a pass until its
    // next one, so the rows of the tiles and of the global view of a page are there together
    const auto bytes = [](size_t rows, size_t cols) { return rows8(rows) * cols * 4; };
    size_t n_rows = 0, n_out = 0, n_seq = 0;
    for (const qwen_view & qv : views) {
        enc_qwen::view v;
        v.n = qv.n_pos;
        v.max_n = qv.max_n;
        v.chunk = keep_stages ? v.max_n : std::min(v.max_n, chunk);
        // the table of the view: the one of the file with its number of rows
        const gguf_tensor * tab = nullptr;
        for (const auto & [name, t] : f.tensors()) {
            if (name.compare(0, 17, "v.resample_query_") == 0 && t.dims == std::vector<uint64_t>{ w, qv.n_pos } && (t.type == TENSOR_BF16 || t.type == TENSOR_F32)) tab = &t;
        }
        if (!tab || qv.n_pos % 8 || !v.max_n) {
            err = "Qwen2 tower: cannot be set up for views of " + std::to_string(qv.n_pos) + " positions (the file has no queries for them)";
            return false;
        }
        std::vector<float> q(tab->count());
        const uint8_t * src = f.base() + tab->offset;
        for (size_t i = 0; i < q.size(); i++) q[i] = tab->type == TENSOR_BF16 ? bf16_to_f32(((const uint16_t *) src)[i]) : ((const float *) src)[i];
        v.queries = gpu_alloc(g, q.size() * 4);
        gpu_write(g, v.queries, q.data(), q.size() * 4);
        // 8 rows to spare: a chunk is written in whole tiles of 8 rows wherever it starts
        e.bufs.push_back({ v.out = gpu_alloc(g, bytes((size_t) v.max_n * v.n + 8, out)), bytes((size_t) v.max_n * v.n + 8, out) });
        e.views.push_back(v);
        n_rows = std::max(n_rows, (size_t) v.chunk * 2 * v.n);
        n_out = std::max(n_out, (size_t) v.chunk * v.n);
        n_seq = std::max(n_seq, (size_t) 2 * v.n);
    }
    if (!enc_qwen_shape(e, views.empty() ? 0 : views[0].n_pos, 1, err)) return false;

    // Angles in double from the definition, pos * base^(-j / 32), then cos and sin rounded once to f32
    std::vector<float> tab(n_seq * 64);
    for (size_t pos = 0; pos < n_seq; pos++) {
        for (size_t j = 0; j < 32; j++) {
            const double ang = pos * std::pow(rope_base, -(double) j / 32);
            tab[(pos * 32 + j) * 2] = (float) std::cos(ang);
            tab[(pos * 32 + j) * 2 + 1] = (float) std::sin(ang);
        }
    }
    e.rope = gpu_alloc(g, tab.size() * 4);
    gpu_write(g, e.rope, tab.data(), tab.size() * 4);

    const auto alloc = [&](size_t rows, size_t cols) {
        e.bufs.push_back({ gpu_alloc(g, bytes(rows, cols)), bytes(rows, cols) });
        return e.bufs.back().b;
    };
    e.x.resize(keep_stages ? e.layers.size() + 1 : 2);
    for (gbuf & b : e.x) b = alloc(n_rows, w);
    for (gbuf * b : { &e.h, &e.mid, &e.t, &e.q }) *b = alloc(n_rows, w);
    for (gbuf * b : { &e.k, &e.v }) *b = alloc(n_rows, kv);
    for (gbuf * b : { &e.gate, &e.up }) *b = alloc(n_rows, ffn);
    e.proj_in = alloc(n_out, w);
    return true;
}

void enc_qwen_free(enc_qwen & e) {
    for (const enc_qwen::owned & o : e.bufs) gpu_free(e.g, o.b);
    gpu_free(e.g, e.rope);
    for (const enc_qwen::view & v : e.views) gpu_free(e.g, v.queries);
    e = {};
}

bool enc_qwen_shape(enc_qwen & e, uint32_t n_pos, uint32_t n, std::string & err) {
    const enc_qwen::view * v = find_view(e, n_pos, n, true, err);
    if (v) set_shape(e, *v, n);
    return v != nullptr;
}

void enc_qwen_embed(enc_qwen & e, gbuf sam, gbuf y) {
    const uint64_t half = (uint64_t) e.n * e.c * 4;
    for (uint32_t i = 0; i < e.n_img; i++) {
        op_bias_act(e.g, { sam.id, sam.offset + i * half }, {}, { y.id, y.offset + 2 * i * half }, e.n, e.c, ACT_NONE);
        op_bias_act(e.g, e.cur->queries, {}, { y.id, y.offset + (2 * i + 1) * half }, e.n, e.c, ACT_NONE);
    }
}

void enc_qwen_attn(enc_qwen & e, uint32_t i, gbuf xn, gbuf y) {
    const enc_qwen::layer & l = e.layers[i];
    gpu * g = e.g;
    const uint32_t seq = 2 * e.n, n = e.n_img * seq;
    op_gemm(g, xn, l.q_w, e.q, n, e.c, e.c);
    op_gemm(g, xn, l.k_w, e.k, n, e.c, e.c_kv);
    op_gemm(g, xn, l.v_w, e.v, n, e.c, e.c_kv);
    op_qwen_rope(g, e.q, l.q_b, e.rope, e.n_img, seq, e.heads);
    op_qwen_rope(g, e.k, l.k_b, e.rope, e.n_img, seq, e.kv_heads);
    op_bias_act(g, e.v, l.v_b, e.v, n, e.c_kv, ACT_NONE);
    op_qwen_attn(g, e.q, e.k, e.v, y, e.n_img, seq, e.heads, e.kv_heads);
}

void enc_qwen_layer(enc_qwen & e, uint32_t i, gbuf x, gbuf y) {
    const enc_qwen::layer & l = e.layers[i];
    gpu * g = e.g;
    const uint32_t n = e.n_img * 2 * e.n, w = e.c;
    op_rmsnorm(g, x, l.ln1, e.h, n, w, e.eps);
    enc_qwen_attn(e, i, e.h, e.t);
    op_gemm(g, e.t, l.out_w, e.h, n, w, w);
    op_bias_add(g, e.h, {}, x, e.mid, n, w);
    op_rmsnorm(g, e.mid, l.ln2, e.h, n, w, e.eps);
    op_gemm(g, e.h, l.gate_w, e.gate, n, w, e.c_ffn);
    op_gemm(g, e.h, l.up_w, e.up, n, w, e.c_ffn);
    op_qwen_swiglu(g, e.gate, e.up, e.gate, n, e.c_ffn);
    op_gemm(g, e.gate, l.down_w, e.t, n, e.c_ffn, w);
    op_bias_add(g, e.t, {}, e.mid, y, n, w);
}

void enc_qwen_final(enc_qwen & e, gbuf x, gbuf y) {
    const uint64_t half = (uint64_t) e.n * e.c * 4;
    for (uint32_t i = 0; i < e.n_img; i++) {
        op_rmsnorm(e.g, { x.id, x.offset + (2 * i + 1) * half }, e.post_ln, { y.id, y.offset + i * half }, e.n, e.c, e.eps);
    }
}

void enc_qwen_project(enc_qwen & e, gbuf x, gbuf y) {
    const uint32_t n = e.n_img * e.n;
    op_gemm(e.g, x, e.proj_w, y, n, e.c, e.c_out);
    op_bias_act(e.g, y, e.proj_b, y, n, e.c_out, ACT_NONE);
}

gbuf enc_qwen_run(enc_qwen & e, gbuf sam, uint32_t n_pos, uint32_t n_img, std::string & err) {
    const enc_qwen::view * v = find_view(e, n_pos, n_img, false, err);
    if (!v) return {};
    const size_t k = e.x.size(), n_layers = e.layers.size();
    const uint64_t in = (uint64_t) n_pos * e.c * 4, out = (uint64_t) n_pos * e.c_out * 4;   // bytes of an image
    for (uint32_t done = 0; done < n_img; done += e.n_img) {
        set_shape(e, *v, std::min(v->chunk, n_img - done));
        enc_qwen_embed(e, { sam.id, sam.offset + done * in }, e.x[0]);
        for (size_t i = 0; i < n_layers; i++) enc_qwen_layer(e, (uint32_t) i, e.x[i % k], e.x[(i + 1) % k]);
        enc_qwen_final(e, e.x[n_layers % k], e.proj_in);
        enc_qwen_project(e, e.proj_in, { e.out.id, e.out.offset + done * out });
    }
    return e.out;
}

} // namespace eng
