// The layout markup in the models' output, as the release's re_match() reads it.
#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace eng {

struct ground_item {
    std::string      label;        // "table", "text", ...; in the <|ref|> form, the referenced text
    std::string      box_text;     // what stands where the boxes are, as written
    std::vector<int> box;          // x1, y1, x2, y2 per box on the model's 0..999 grid; empty if box_text is not that
    size_t           begin = 0;    // the markup's bytes in the text
    size_t           end = 0;
};

// First every <|ref|>label<|/ref|><|det|>boxes<|/det|>, then every <|det|>label [x1, y1, x2, y2]<|/det|>,
// each group in text order: the list re_match() builds. Labels and spaces are matched as ASCII.
std::vector<ground_item> parse_grounding(std::string_view text);

// The text without its <|ref|>..<|/ref|> and <|det|>..<|/det|> spans, which is what the eval scores
std::string strip_grounding(std::string_view text);

} // namespace eng
