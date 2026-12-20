// Image preprocessing of the DeepSeek-OCR family, pixel-exact with the PIL / torchvision path of the release.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace eng {

struct image_u8 {
    int w = 0;
    int h = 0;
    std::vector<uint8_t> px;   // RGB, rows top to bottom
};

// infer(base_size, image_size, crop_mode) of the release; the default is the tiled mode of DeepSeek-OCR and
// Unlimited-OCR. DeepSeek-OCR-2 cuts tiles of 768: its tiled mode is { 1024, 768, true }.
struct image_mode {
    int  base_size = 1024;
    int  image_size = 640;
    bool crop_mode = true;
};

// The modes of the model cards by name. DeepSeek-OCR (its HF model card, all_views): tiny 512, small 640, base 1024 and
// large 1280, one view each, and gundam, a 1024 view with tiles. The other models: base and gundam only. tile is the
// model's tile side. False for any other name.
bool image_mode_named(const std::string & name, bool all_views, int tile, image_mode & mode);

// float32 as ToTensor + Normalize leave it; the release casts to bfloat16 before the encoder
struct image_views {
    int global_size = 0;
    int tile_size = 0;
    int cols = 1;                // tile grid; 1 x 1 means no tiles
    int rows = 1;
    std::vector<float> global;   // [3, global_size, global_size]
    std::vector<float> tiles;    // [cols * rows, 3, tile_size, tile_size], tiles row by row
};

// PNG or JPEG file, as load_image() + convert("RGB") of the release: orientation applied, alpha dropped.
// Unlimited-OCR-2's release opens the file without applying the orientation: orient false.
bool image_load(const std::string & path, image_u8 & img, std::string & err, bool orient = true);
// the same of a file's bytes
bool image_read(const std::vector<uint8_t> & file, image_u8 & img, std::string & err, bool orient = true);

// PIL Image.resize((w, h)) of an RGB image, i.e. bicubic, as Pillow 12.2 or later computes it
bool image_resize(const image_u8 & src, int w, int h, image_u8 & dst, std::string & err);

// PIL ImageOps.pad(src, (size, size), color=(127, 127, 127))
bool image_pad(const image_u8 & src, int size, image_u8 & dst, std::string & err);

// tile grid dynamic_preprocess(min_num, max_num) picks for an image of this size. The limits of the tile count and
// the side of a tile are the model's: 2 and 9 of 640 in DeepSeek-OCR, 2 and 32 of 640 in Unlimited-OCR, 2 and 6 of
// 768 in DeepSeek-OCR-2.
void image_grid(int w, int h, int & cols, int & rows, int min_tiles = 2, int max_tiles = 9, int tile = 640);

// torchvision ToTensor + Normalize(0.5, 0.5): dst is [3, h, w]
void image_normalize(const image_u8 & src, float * dst);

// tile is the side of the model's tiles, which is also the largest view the release stretches instead of padding
bool image_preprocess(const image_u8 & img, const image_mode & mode, image_views & out, std::string & err, int min_tiles = 2, int max_tiles = 9,
                      int tile = 640);

} // namespace eng
