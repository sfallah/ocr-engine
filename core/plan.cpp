#include "plan.h"

#include "tok.h"

namespace eng {

namespace {

// what Python's str.strip() removes
bool py_space(uint32_t c) {
    return (c >= 0x09 && c <= 0x0d) || (c >= 0x1c && c <= 0x20) || c == 0x85 || c == 0xa0 || c == 0x1680 ||
           (c >= 0x2000 && c <= 0x200a) || c == 0x2028 || c == 0x2029 || c == 0x202f || c == 0x205f || c == 0x3000;
}

// code point of the UTF-8 sequence of n bytes at p, n <= 3 is all the strip set needs
uint32_t code_point(const unsigned char * p, size_t n) {
    if (n == 1) return p[0];
    if (n == 2) return (p[0] & 0x1fu) << 6 | (p[1] & 0x3fu);
    if (n == 3) return (p[0] & 0x0fu) << 12 | (p[1] & 0x3fu) << 6 | (p[2] & 0x3fu);
    return 0xffffffffu;
}

} // namespace

std::string_view py_strip(std::string_view s) {
    const unsigned char * p = (const unsigned char *) s.data();
    size_t b = 0, e = s.size();
    while (b < e) {
        const size_t n = p[b] < 0x80 ? 1 : (p[b] >> 5) == 0x6 ? 2 : (p[b] >> 4) == 0xe ? 3 : 4;
        if (b + n > e || !py_space(code_point(p + b, n))) break;
        b += n;
    }
    while (e > b) {
        size_t n = 1;
        while (n < 4 && e - n > b && (p[e - n] & 0xc0) == 0x80) n++;
        if (!py_space(code_point(p + e - n, n))) break;
        e -= n;
    }
    return s.substr(b, e - b);
}

int queries_per_side(int size) {
    return (size / 16 + 3) / 4;
}

bool build_prompt(int32_t bos, int32_t image_token, const std::vector<int32_t> & text_before, const std::vector<int32_t> & text_after,
                  const view_layout * v, prompt_plan & out, std::string & err) {
    out = prompt_plan();
    auto add = [&](int32_t id, uint8_t kind, int32_t index) {
        out.ids.push_back(id);
        out.slots.push_back({ kind, index });
    };
    auto text = [&](const std::vector<int32_t> & t) { for (int32_t id : t) add(id, SLOT_TOKEN, id); };

    add(bos, SLOT_TOKEN, bos);
    text(text_before);
    if (v) {
        if (v->base_size < 16 || v->image_size < 16 || v->cols < 1 || v->rows < 1) { err = "invalid view layout"; return false; }
        const bool tiles = v->crop && (v->cols > 1 || v->rows > 1);
        if (!v->crop && (v->cols != 1 || v->rows != 1)) { err = "tiles need crop mode"; return false; }
        const int ng = queries_per_side(v->crop ? v->base_size : v->image_size);
        const int nl = tiles ? queries_per_side(v->image_size) : 0;
        out.n_global = ng;
        out.n_local = nl;
        // the release puts the tiles first, then the global view, then the separator
        if (v->lines) {   // the tiles woven into one grid, a newline after every row of it and of the global view
            for (int y = 0; y < v->rows * nl; y++) {
                for (int x = 0; x < v->cols * nl; x++) {
                    const int tile = (y / nl) * v->cols + x / nl;
                    add(image_token, SLOT_LOCAL, tile * nl * nl + (y % nl) * nl + x % nl);
                }
                add(image_token, SLOT_NEWLINE, 0);
            }
            for (int y = 0; y < ng; y++) {
                for (int x = 0; x < ng; x++) add(image_token, SLOT_GLOBAL, y * ng + x);
                add(image_token, SLOT_NEWLINE, 0);
            }
        } else {          // the features as the tower gives them, tile after tile
            for (int i = 0; i < v->cols * v->rows * nl * nl; i++) add(image_token, SLOT_LOCAL, i);
            for (int i = 0; i < ng * ng; i++) add(image_token, SLOT_GLOBAL, i);
        }
        add(image_token, SLOT_SEPARATOR, 0);
    }
    text(text_after);
    return true;
}

bool build_prompt(const tokenizer & tok, std::string_view prompt, const view_layout * v, prompt_plan & out, std::string & err) {
    static const std::string_view marker = "<image>";
    prompt = py_strip(prompt);
    const size_t at = prompt.find(marker);
    if (v == nullptr) {
        if (at != std::string_view::npos) { err = "the prompt has an image marker but there is no image"; return false; }
        return build_prompt(tok.bos(), -1, {}, tok.encode(prompt, false, true), nullptr, out, err);
    }
    if (at == std::string_view::npos || prompt.find(marker, at + marker.size()) != std::string_view::npos) {
        err = "the prompt must hold <image> exactly once";
        return false;
    }
    return build_prompt(tok.bos(), tok.token_id(marker), tok.encode(prompt.substr(0, at), false, true),
                        tok.encode(prompt.substr(at + marker.size()), false, true), v, out, err);
}

} // namespace eng
