#include "post.h"

#include "plan.h"

#include <cstdlib>

namespace eng {

namespace {

const std::string_view REF = "<|ref|>", REF_END = "<|/ref|>", DET = "<|det|>", DET_END = "<|/det|>";

bool is_space(char c) { return c == ' ' || (c >= '\t' && c <= '\r'); }
bool is_word(char c) { return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_'; }

// [x1, y1, x2, y2] or a list of those, integers only
std::vector<int> parse_boxes(std::string_view s) {
    std::vector<int> v;
    int depth = 0, max_depth = 0, in_box = 0;
    bool want_number = false, ok = true;
    size_t i = 0;
    auto skip = [&]() { while (i < s.size() && is_space(s[i])) i++; };
    skip();
    while (ok && i < s.size()) {
        const char c = s[i];
        if (c == '[') {
            depth++; in_box = 0; want_number = true; i++;
            if (depth > max_depth) max_depth = depth;
            ok = depth <= 2;
        } else if (c == ']') {
            ok = depth > 0 && (in_box == 4 || (depth == 1 && max_depth == 2 && !want_number));
            depth--; in_box = 0; want_number = false; i++;
        } else if (c == ',') {
            ok = depth > 0 && !want_number;
            want_number = true; i++;
        } else if ((c >= '0' && c <= '9') || c == '-' || c == '+') {
            char * end;
            const long n = strtol(s.data() + i, &end, 10);
            ok = want_number && end != s.data() + i && depth == max_depth && (size_t) (end - s.data()) <= s.size();
            v.push_back((int) n);
            in_box++; want_number = false;
            i = end - s.data();
        } else {
            ok = false;
        }
        skip();
        if (depth == 0 && i < s.size()) ok = false;
        if (depth == 1 && max_depth == 2 && c == ']') want_number = false;
    }
    if (!ok || depth != 0 || v.empty() || v.size() % 4 != 0) v.clear();
    return v;
}

} // namespace

std::vector<ground_item> parse_grounding(std::string_view text) {
    std::vector<ground_item> items;
    // <|ref|>(.*?)<|/ref|><|det|>(.*?)<|/det|>
    for (size_t at = text.find(REF); at != std::string_view::npos; ) {
        const size_t label = at + REF.size();
        size_t mid = label, close = std::string_view::npos;
        while ((mid = text.find(REF_END, mid)) != std::string_view::npos) {
            if (text.compare(mid + REF_END.size(), DET.size(), DET) == 0) {
                close = text.find(DET_END, mid + REF_END.size() + DET.size());
                break;   // a later <|/ref|><|det|> cannot find a close tag this one does not
            }
            mid++;
        }
        if (mid == std::string_view::npos || close == std::string_view::npos) { at = text.find(REF, at + 1); continue; }
        ground_item it;
        it.label = std::string(text.substr(label, mid - label));
        const size_t box = mid + REF_END.size() + DET.size();
        it.box_text = std::string(text.substr(box, close - box));
        it.box = parse_boxes(it.box_text);
        it.begin = at;
        it.end = close + DET_END.size();
        at = text.find(REF, it.end);
        items.push_back(std::move(it));
    }
    // <|det|>\s*([A-Za-z_][\w-]*)\s*(\[[^\]]+\])\s*<|/det|>
    for (size_t at = text.find(DET); at != std::string_view::npos; ) {
        size_t i = at + DET.size();
        const auto skip = [&]() { while (i < text.size() && is_space(text[i])) i++; };
        skip();
        const size_t label = i;
        if (i < text.size() && is_word(text[i]) && !(text[i] >= '0' && text[i] <= '9')) {
            while (i < text.size() && (is_word(text[i]) || text[i] == '-')) i++;
        }
        const size_t label_end = i;
        skip();
        const size_t box = i;
        const size_t box_end = i < text.size() && text[i] == '[' ? text.find(']', i + 1) : std::string_view::npos;
        bool ok = label_end > label && box_end != std::string_view::npos && box_end > box + 1;
        if (ok) {
            i = box_end + 1;
            skip();
            ok = text.compare(i, DET_END.size(), DET_END) == 0;
        }
        if (!ok) { at = text.find(DET, at + 1); continue; }
        ground_item it;
        it.label = std::string(text.substr(label, label_end - label));
        it.box_text = std::string(text.substr(box, box_end + 1 - box));
        it.box = parse_boxes(it.box_text);
        it.begin = at;
        it.end = i + DET_END.size();
        at = text.find(DET, it.end);
        items.push_back(std::move(it));
    }
    return items;
}

std::string strip_grounding(std::string_view text) {
    std::string out;
    size_t i = 0;
    while (i < text.size()) {
        const bool ref = text.compare(i, REF.size(), REF) == 0, det = !ref && text.compare(i, DET.size(), DET) == 0;
        if (ref || det) {
            const std::string_view end_tag = ref ? REF_END : DET_END;
            const size_t close = text.find(end_tag, i + REF.size());
            if (close != std::string_view::npos) { i = close + end_tag.size(); continue; }
        }
        out.push_back(text[i++]);
    }
    return out;
}

// str.replace()
static void replace_all(std::string & s, std::string_view what, std::string_view with) {
    for (size_t at = s.find(what); at != std::string::npos; at = s.find(what, at + with.size())) s.replace(at, what.size(), with);
}

std::string plain_pages(std::string_view text, size_t n_pages) {
    static const std::string_view PAGE = "<PAGE>", REF_IMAGE = "<|ref|>image<|/ref|>";
    std::string out;
    size_t n = 0;
    for (size_t at = text.find(PAGE); at != std::string_view::npos; n++) {
        const size_t from = at + PAGE.size();
        at = text.find(PAGE, from);
        std::string page(py_strip(text.substr(from, at == std::string_view::npos ? at : at - from)));
        if (n < n_pages) {
            std::vector<std::string> image, other;
            for (const ground_item & it : parse_grounding(page)) {
                const std::string m = page.substr(it.begin, it.end - it.begin);
                (py_strip(it.label) == "image" || m.find(REF_IMAGE) != std::string::npos ? image : other).push_back(m);
            }
            for (const std::string & m : image) replace_all(page, m, "");
            for (const std::string & m : other) {
                replace_all(page, m, "");
                replace_all(page, "\\coloneqq", ":=");
                replace_all(page, "\\eqqcolon", "=:");
            }
        }
        out += (n ? "\n<PAGE>\n" : "<PAGE>\n") + page;
    }
    return n ? out : "<PAGE>\n";
}

} // namespace eng
