// The SAM image encoder of DeepSeek-OCR: the normalized pixels of a batch of square views in, their net_3 features
// out. The position tables are stored for one view size (1024 x 1024 pixels, 64 x 64 tokens) and are used as
// stored for it. For any other size the release resizes them on every pass; here that is done once, on the host,
// when the encoder is set up for the size. An image of a batch is encoded as it would be alone.
#pragma once

#include "backend.h"

#include <string>
#include <vector>

namespace eng {

// a view size to set the encoder up for: pixels per row and column, and the most images of one pass
struct sam_view { uint32_t size = 0, max_n = 0; };

struct enc_sam {
    struct conv {
        gweight  w;                 // [c_out][c_in][k][k] as stored: the matrix [c_out][c_in k k] its patch rows are multiplied with
        uint32_t c_in = 0, c_out = 0, k = 0, stride = 0, pad = 0;
        uint32_t out(uint32_t side) const { return (side + 2 * pad - k) / stride + 1; }
    };
    struct block {
        gweight ln1_w, ln1_b, qkv_w, qkv_b, out_w, out_b, ln2_w, ln2_b, lin1_w, lin1_b, lin2_w, lin2_b;
        bool    global = false;     // attention over the whole grid; the other blocks attend within windows
    };
    struct view {
        uint32_t side = 0;          // tokens per row and column
        uint32_t max_n = 0;         // images of one pass, at most
        uint32_t chunk = 0;         // of them encoded at once, at most
        gweight  pos;               // [side * side][c]
        std::vector<gweight> pos_h, pos_w;   // of every block: [2 side - 1][64] for a global one, as stored for the others
        gbuf     tables;            // holds the resized ones; none for the grid of the file
    };
    struct owned { gbuf b; size_t bytes = 0; };

    gpu *    g = nullptr;
    std::vector<view> views;
    const view * cur = nullptr;     // the shape of the stages: their view,
    uint32_t n_img = 0;             // their images, a chunk of a pass,
    uint32_t side = 0;              // and the view's tokens per row and column
    uint32_t win = 0;               // tokens per row and column of a window
    uint32_t c = 0, c_ffn = 0, heads = 0;
    float    eps = 0;               // of every LayerNorm
    conv     patch, neck0, neck2, net2, net3;
    gweight  patch_b, neck_ln1_w, neck_ln1_b, neck_ln2_w, neck_ln2_b;
    std::vector<block> blocks;

    // Token-major, image after image, positions row-major. Sized for the largest chunk of the views, but for
    // out, which holds a whole pass.
    std::vector<gbuf> x;            // [n_img * side * side][c] stages: patch embedding, position add, blocks; one buffer, in place, unless all are kept
    gbuf neck_out, net2_out, out;
    gbuf h, t, o, mid, wide;        // scratch of a block and of the convolutions
    gbuf q, k, v, rel_h, rel_w, row_max;
    std::vector<owned> bufs;        // every buffer above
};

// f is the mmproj file and file its binding. keep_stages gives every stage its own buffer in x and makes a pass
// one chunk, for tests. The shape is left at one image of the first view.
bool enc_sam_init(enc_sam & s, gpu * g, const gguf_file & f, gbuf file, const std::vector<sam_view> & views, bool keep_stages, std::string & err);
void enc_sam_free(enc_sam & s);

// The shape of the stages that follow: n images of size x size pixels, a chunk of the view at most. False and err
// if the encoder was not set up for it.
bool enc_sam_shape(enc_sam & s, uint32_t size, uint32_t n, std::string & err);

// pixels is [n][3][size][size], normalized, n up to the view's max_n. Encodes the whole pass, chunk after chunk,
// and returns s.out, [n * positions][net3.c_out] with the positions of the last convolution, valid after gpu_sync
// and until the next run; id 0 and err if the encoder was not set up for the pass. The shape is left at the last chunk.
gbuf enc_sam_run(enc_sam & s, gbuf pixels, uint32_t size, uint32_t n, std::string & err);

// the stages of the pass, each into a buffer of the caller
void enc_sam_patch_embed(enc_sam & s, gbuf pixels, gbuf y);        // [n_img * side * side][c]
void enc_sam_add_pos(enc_sam & s, gbuf x, gbuf y);                 // in place allowed
void enc_sam_block(enc_sam & s, uint32_t i, gbuf x, gbuf y);       // in place allowed
void enc_sam_neck(enc_sam & s, gbuf x, gbuf y);                    // [n_img * side * side][neck2.c_out]

// y[n_img * so * so][c_out] with so = cv.out(side), no bias; x is [n_img * side * side][c_in], or
// [n_img][c_in][side][side] with chw
void enc_sam_conv(enc_sam & s, const enc_sam::conv & cv, gbuf x, bool chw, uint32_t side, gbuf y);

// The attention of block i up to its output projection, without the projection's bias: x and y are [n][c], the
// tokens of the grids for a global block, of the windows for the others.
void enc_sam_attn(enc_sam & s, uint32_t i, gbuf x, gbuf y);

} // namespace eng
