// Prompt layout as the HF release builds it: the token id of every position, and where the embedding of
// every position comes from.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace eng {

class tokenizer;

struct view_layout {
    int  base_size  = 1024;    // side of the global view
    int  image_size = 640;     // side of a tile; without crop, side of the only view
    bool crop       = true;
    int  cols = 1, rows = 1;   // tile grid, 1 x 1 means no tiles
    bool lines      = true;    // a newline ends every image row and the tiles are woven into one grid; DeepSeek-OCR-2
                               // has neither: tile after tile, then the global view
};

enum slot_kind : uint8_t { SLOT_TOKEN, SLOT_GLOBAL, SLOT_LOCAL, SLOT_NEWLINE, SLOT_SEPARATOR };

struct prompt_slot {
    uint8_t kind;
    int32_t index;   // token id, or feature index: row-major in the view, tiles as tile * n * n + y * n + x
};

struct prompt_plan {
    std::vector<int32_t>     ids;    // image positions hold the image token, as in HF's input_ids
    std::vector<prompt_slot> slots;
    int n_global = 0;                // features per side of the global view
    int n_local  = 0;                // features per side of one tile, 0 without tiles
    // with several views the global views follow each other in one buffer, as do the tiles of all of them
};

// what Python's str.strip() gives; the release strips the prompt and the decoded output with it
std::string_view py_strip(std::string_view s);

// features per side for a view of this size
int queries_per_side(int size);

// text_before and text_after are the token ids around the image marker; v == nullptr builds a text-only prompt
bool build_prompt(int32_t bos, int32_t image_token, const std::vector<int32_t> & text_before, const std::vector<int32_t> & text_after,
                  const view_layout * v, prompt_plan & out, std::string & err);

// texts and views alternate: texts[0], pages[0], texts[1], ..., texts.back(), with BOS in front
bool build_prompt(int32_t bos, int32_t image_token, const std::vector<std::vector<int32_t>> & texts, const std::vector<view_layout> & pages,
                  prompt_plan & out, std::string & err);

// The release's prompt handling: strip the prompt, split it at the image marker, encode the parts without BOS,
// put BOS in front. With a view the prompt must hold "<image>" exactly once, without a view not at all.
bool build_prompt(const tokenizer & tok, std::string_view prompt, const view_layout * v, prompt_plan & out, std::string & err);

// The same for the pages of a document, as Unlimited-OCR's infer_multi() places them: all at the one "<image>"
bool build_prompt(const tokenizer & tok, std::string_view prompt, const std::vector<view_layout> & pages, prompt_plan & out, std::string & err);

// Unlimited-OCR-2: every page one view, a 1024 global view and tiles of 640 (2 to max_tiles of them) for a page
// larger than a tile when tiled; auto tiles a single page only, as the release's crop_mode None does
enum page_mode { PAGES_AUTO, PAGES_TILES, PAGES_BASE };
std::vector<view_layout> page_views(const std::vector<std::pair<int, int>> & sizes, page_mode mode, int max_tiles = 16);

// Unlimited-OCR-2's prompt handling (infer, _uocr_build_inputs): no strip, the prompt split at every <image>.
// Without <image> the pages come first as "<PAGE><image>" each; one <image> with several pages becomes one of those
// per page; an empty prompt is "Multi page parsing.". Every <image> must directly follow a <PAGE>.
bool build_prompt_pages(const tokenizer & tok, std::string_view prompt, const std::vector<view_layout> & pages, prompt_plan & out, std::string & err);

} // namespace eng
