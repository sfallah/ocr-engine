// The CLIP-L tower of DeepSeek-OCR and the projector: the SAM features of a batch of views in, their rows of the
// decoder input out. The tower's patch embedding is the SAM output (its own patch convolution is unused), there is
// no post-LN and the last layer is used whole. The position table is stored for one grid (16 x 16, the 1024 view)
// and is used as stored for it; for any other grid it is resized once, on the host, when the tower is set up for
// the grid. An image of a batch is encoded as it would be alone.
#pragma once

#include "backend.h"

#include <string>
#include <vector>

namespace eng {

// a view to set the tower up for: the positions of its square grid, and the most images of one pass
struct clip_view { uint32_t n_pos = 0, max_n = 0; };

struct enc_clip {
    struct layer { gweight ln1_w, ln1_b, qkv_w, qkv_b, out_w, out_b, ln2_w, ln2_b, up_w, up_b, down_w, down_b; };
    struct view {
        uint32_t n = 0;             // tokens of an image: class + positions
        uint32_t max_n = 0;         // images of one pass, at most
        uint32_t chunk = 0;         // of them encoded at once, at most
        gweight  pos;               // [n][c]
        gbuf     table;             // holds the resized one; none for the grid of the file
        gbuf     out;               // [max_n * (n - 1)][c_out]
    };

    gpu *    g = nullptr;
    std::vector<view> views;
    const view * cur = nullptr;     // the shape of the stages: their view,
    uint32_t n_img = 0;             // their images, a chunk of a pass,
    uint32_t n = 0;                 // and the view's tokens of an image
    uint32_t c = 0, c_ffn = 0, c_out = 0;
    uint32_t heads = 0;
    gweight  class_embd, pre_ln_w, pre_ln_b, proj_w, proj_b;
    std::vector<layer> layers;

    // Sized for the largest chunk of the views. The tokens of an image are a tensor of their own, [rows8(n)][c],
    // so image i starts at row i * rows8(n); the projector's rows are packed, [n_img * (n - 1)].
    std::vector<gbuf> x;            // stages: embeddings, pre-LN, layers; two alternate unless all are kept
    gbuf h, mid, t, wide;           // scratch of a layer
    gbuf proj_in, out;              // [n_img * (n - 1)][2 c]; the view's own, which holds a whole pass
};

// f is the mmproj file and file its binding. keep_stages gives every stage its own buffer in x and makes a pass
// one chunk, for tests. The shape is left at one image of the first view.
bool enc_clip_init(enc_clip & c, gpu * g, const gguf_file & f, gbuf file, const std::vector<clip_view> & views, bool keep_stages, std::string & err);
void enc_clip_free(enc_clip & c);

// The shape of the stages that follow: n images of n_pos positions, a chunk of the view at most. False and err if
// the tower was not set up for it.
bool enc_clip_shape(enc_clip & c, uint32_t n_pos, uint32_t n, std::string & err);

// sam is [n * n_pos][c], image after image, positions row-major, n up to the view's max_n. Encodes the whole pass,
// chunk after chunk, and returns c.out, [n * n_pos][c_out], valid after gpu_sync and until the next run of a view
// with these positions; id 0 and err if the tower was not set up for the pass. The shape is left at the last chunk.
gbuf enc_clip_run(enc_clip & c, gbuf sam, uint32_t n_pos, uint32_t n, std::string & err);

// the stages of the pass, each into a buffer of the caller
void enc_clip_embed(enc_clip & c, gbuf sam, gbuf y);                // [n_img][rows8(n)][c], as every stage of the tower
void enc_clip_pre_ln(enc_clip & c, gbuf x, gbuf y);
void enc_clip_layer(enc_clip & c, uint32_t i, gbuf x, gbuf y);
void enc_clip_proj_in(enc_clip & c, gbuf x, gbuf sam, gbuf y);      // (x without the class rows | sam)
void enc_clip_project(enc_clip & c, gbuf x, gbuf y);

} // namespace eng
