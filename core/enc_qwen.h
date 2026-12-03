// The Qwen2 tower of DeepSeek-OCR-2 and the projector: the SAM features of a batch of views in, their rows of the
// decoder input out. The sequence of an image is its SAM tokens followed by as many learned queries, at positions
// 0, 1, ...; the SAM tokens attend each other, a query attends them and the queries up to itself. The output is
// the rows of the queries after the final norm, projected. The file has a query table per view size (16 x 16, the
// 1024 view, and 12 x 12, a 768 tile). An image of a batch is encoded as it would be alone.
#pragma once

#include "backend.h"

#include <string>
#include <vector>

namespace eng {

// a view to set the tower up for: the positions of its grid, and the most images of one pass
struct qwen_view { uint32_t n_pos = 0, max_n = 0; };

struct enc_qwen {
    struct layer { gweight ln1, q_w, q_b, k_w, k_b, v_w, v_b, out_w, ln2, gate_w, up_w, down_w; };
    struct view {
        uint32_t n = 0;             // positions of an image; its sequence has 2 n rows
        uint32_t max_n = 0;         // images of one pass, at most
        uint32_t chunk = 0;         // of them encoded at once, at most
        gbuf     queries;           // [n][c] f32
        gbuf     out;               // [max_n * n][c_out]
    };

    struct owned { gbuf b; size_t bytes = 0; };

    gpu *    g = nullptr;
    std::vector<view> views;
    std::vector<owned> bufs;        // what a pass writes: the stages, the scratch, the outputs of the views
    const view * cur = nullptr;     // the shape of the stages: their view,
    uint32_t n_img = 0;             // their images, a chunk of a pass,
    uint32_t n = 0;                 // and the view's positions of an image
    uint32_t c = 0, c_kv = 0, c_ffn = 0, c_out = 0;
    uint32_t heads = 0, kv_heads = 0;
    float    eps = 0;               // of every RMSNorm
    gweight  post_ln, proj_w, proj_b;
    std::vector<layer> layers;
    gbuf     rope;                  // [2 n][32] (cos, sin) for the longest sequence

    // Sized for the largest chunk of the views: [n_img * 2 n] rows, image after image.
    std::vector<gbuf> x;            // stages: the sequence, layers; two alternate unless all are kept
    gbuf h, mid, t, q, k, v, gate, up;   // scratch of a layer
    gbuf proj_in, out;              // [n_img * n][c]; the view's own, which holds a whole pass
};

// f is the mmproj file and file its binding. keep_stages gives every stage its own buffer in x and makes a pass
// one chunk, for tests. The shape is left at one image of the first view.
bool enc_qwen_init(enc_qwen & e, gpu * g, const gguf_file & f, gbuf file, const std::vector<qwen_view> & views, bool keep_stages, std::string & err);
void enc_qwen_free(enc_qwen & e);

// The shape of the stages that follow: n images of n_pos positions, a chunk of the view at most. False and err if
// the tower was not set up for it.
bool enc_qwen_shape(enc_qwen & e, uint32_t n_pos, uint32_t n, std::string & err);

// sam is [n * n_pos][c], image after image, positions row-major, n up to the view's max_n. Encodes the whole pass,
// chunk after chunk, and returns e.out, [n * n_pos][c_out], valid after gpu_sync and until the next run of a view
// with these positions; id 0 and err if the tower was not set up for the pass. The shape is left at the last chunk.
gbuf enc_qwen_run(enc_qwen & e, gbuf sam, uint32_t n_pos, uint32_t n, std::string & err);

// the stages of the pass, each into a buffer of the caller
void enc_qwen_embed(enc_qwen & e, gbuf sam, gbuf y);                // [n_img * 2 n][c], as every stage of the tower
void enc_qwen_attn(enc_qwen & e, uint32_t i, gbuf xn, gbuf y);      // the normed input to the attention before its output projection
void enc_qwen_layer(enc_qwen & e, uint32_t i, gbuf x, gbuf y);
void enc_qwen_final(enc_qwen & e, gbuf x, gbuf y);                  // [n_img * n][c]: the rows of the queries, normed
void enc_qwen_project(enc_qwen & e, gbuf x, gbuf y);                // [n_img * n][c_out]

} // namespace eng
