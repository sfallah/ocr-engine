#include "plan.h"

#include "image.h"
#include "tok.h"

#include <algorithm>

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

// the positions of one view; its features start at global_at and tile_at of the document's buffers
static bool add_view(prompt_plan & out, int32_t image_token, const view_layout * v, int32_t global_at, int32_t tile_at, std::string & err) {
    auto add = [&](uint8_t kind, int32_t index) {
        out.ids.push_back(image_token);
        out.slots.push_back({ kind, index });
    };
    if (v->base_size < 16 || v->image_size < 16 || v->cols < 1 || v->rows < 1) { err = "invalid view layout"; return false; }
    const bool tiles = v->crop && (v->cols > 1 || v->rows > 1);
    if (!v->crop && (v->cols != 1 || v->rows != 1)) { err = "tiles need crop mode"; return false; }
    const int ng = queries_per_side(v->crop ? v->base_size : v->image_size);
    const int nl = tiles ? queries_per_side(v->image_size) : 0;
    out.n_global = ng;
    out.n_local = std::max(out.n_local, nl);
    // the release puts the tiles first, then the global view, then the separator
    if (v->lines) {   // the tiles woven into one grid, a newline after every row of it and of the global view
        for (int y = 0; y < v->rows * nl; y++) {
            for (int x = 0; x < v->cols * nl; x++) {
                const int tile = (y / nl) * v->cols + x / nl;
                add(SLOT_LOCAL, tile_at + tile * nl * nl + (y % nl) * nl + x % nl);
            }
            add(SLOT_NEWLINE, 0);
        }
        for (int y = 0; y < ng; y++) {
            for (int x = 0; x < ng; x++) add(SLOT_GLOBAL, global_at + y * ng + x);
            add(SLOT_NEWLINE, 0);
        }
    } else {          // the features as the tower gives them, tile after tile
        for (int i = 0; i < v->cols * v->rows * nl * nl; i++) add(SLOT_LOCAL, tile_at + i);
        for (int i = 0; i < ng * ng; i++) add(SLOT_GLOBAL, global_at + i);
    }
    add(SLOT_SEPARATOR, 0);
    return true;
}

bool build_prompt(int32_t bos, int32_t image_token, const std::vector<int32_t> & text_before, const std::vector<int32_t> & text_after,
                  const view_layout * v, prompt_plan & out, std::string & err) {
    if (v) return build_prompt(bos, image_token, { text_before, text_after }, std::vector<view_layout>{ *v }, out, err);
    std::vector<int32_t> text = text_before;
    text.insert(text.end(), text_after.begin(), text_after.end());
    return build_prompt(bos, image_token, { text }, std::vector<view_layout>(), out, err);
}

bool build_prompt(int32_t bos, int32_t image_token, const std::vector<std::vector<int32_t>> & texts, const std::vector<view_layout> & pages,
                  prompt_plan & out, std::string & err) {
    out = prompt_plan();
    if (texts.size() != pages.size() + 1) { err = "a prompt needs one text piece more than it has views"; return false; }
    auto text = [&](const std::vector<int32_t> & t) {
        for (int32_t id : t) {
            out.ids.push_back(id);
            out.slots.push_back({ SLOT_TOKEN, id });
        }
    };
    text({ bos });
    int32_t global_at = 0, tile_at = 0;
    for (size_t i = 0; i < pages.size(); i++) {
        text(texts[i]);
        if (!add_view(out, image_token, &pages[i], global_at, tile_at, err)) return false;
        global_at += out.n_global * out.n_global;
        if (pages[i].crop && (pages[i].cols > 1 || pages[i].rows > 1)) tile_at += pages[i].cols * pages[i].rows * out.n_local * out.n_local;
    }
    text(texts.back());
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
    return build_prompt(tok, prompt, std::vector<view_layout>{ *v }, out, err);
}

bool build_prompt(const tokenizer & tok, std::string_view prompt, const std::vector<view_layout> & pages, prompt_plan & out, std::string & err) {
    static const std::string_view marker = "<image>";
    prompt = py_strip(prompt);
    const size_t at = prompt.find(marker);
    if (at == std::string_view::npos || prompt.find(marker, at + marker.size()) != std::string_view::npos) {
        err = "the prompt must hold <image> exactly once";
        return false;
    }
    if (pages.empty()) { err = "no pages"; return false; }
    std::vector<std::vector<int32_t>> texts(pages.size() + 1);
    texts.front() = tok.encode(prompt.substr(0, at), false, true);
    texts.back() = tok.encode(prompt.substr(at + marker.size()), false, true);
    return build_prompt(tok.bos(), tok.token_id(marker), texts, pages, out, err);
}

std::vector<view_layout> page_views(const std::vector<std::pair<int, int>> & sizes, page_mode mode, int max_tiles) {
    const bool tiled = mode == PAGES_TILES || (mode == PAGES_AUTO && sizes.size() == 1);
    std::vector<view_layout> out(sizes.size());
    for (size_t i = 0; i < sizes.size(); i++) {
        const int w = sizes[i].first, h = sizes[i].second;
        if (tiled && (w > out[i].image_size || h > out[i].image_size)) image_grid(w, h, out[i].cols, out[i].rows, 2, max_tiles, out[i].image_size);
    }
    return out;
}

bool build_prompt_pages(const tokenizer & tok, std::string_view prompt, const std::vector<view_layout> & pages, prompt_plan & out, std::string & err) {
    static const std::string_view marker = "<image>", page = "<PAGE>";
    const size_t n = pages.size();
    std::string p(prompt.empty() && n ? "Multi page parsing." : prompt);
    size_t n_marks = 0;
    for (size_t at = p.find(marker); at != std::string::npos; at = p.find(marker, at + marker.size())) n_marks++;
    std::string pages_marked;
    for (size_t i = 0; i < n; i++) pages_marked += std::string(page) + std::string(marker);
    if (n && n_marks == 0) {
        p = pages_marked + p;
    } else if (n > 1 && n_marks == 1) {
        p.replace(p.find(marker), marker.size(), pages_marked);
    } else if (n_marks != n) {
        err = "the prompt has " + std::to_string(n_marks) + " <image> but there are " + std::to_string(n) + " pages";
        return false;
    }
    const int32_t page_id = tok.token_id(page);
    std::vector<std::vector<int32_t>> texts;
    size_t from = 0;
    for (size_t at = p.find(marker); at != std::string::npos; at = p.find(marker, from)) {
        texts.push_back(tok.encode(std::string_view(p).substr(from, at - from), false, true));
        if (texts.back().empty() || texts.back().back() != page_id) { err = "every <image> must directly follow a <PAGE>"; return false; }
        from = at + marker.size();
    }
    texts.push_back(tok.encode(std::string_view(p).substr(from), false, true));
    return build_prompt(tok.bos(), tok.token_id(marker), texts, pages, out, err);
}

} // namespace eng
