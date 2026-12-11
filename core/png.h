// PNG files as the release reads them, with Pillow 12.3.0: Image.open(), ImageOps.exif_transpose() and convert("RGB").
// PngImagePlugin and ImageFile.load() are ported; the pixels go through Pillow's own C code, with the zlib-ng of
// Pillow's wheel. Text chunks inflate with zlib 1.3.2, as Python's zlib module does.
// Not for two threads at once: Pillow's C code allocates from one global arena.
#pragma once

#include "image.h"

#include <cstdint>
#include <string>
#include <vector>

namespace eng {

// false where the release raises. orientation is what exif_transpose() applies, 0 for none; with transpose false the
// page is read as Image.open().convert("RGB") alone.
bool png_read(const std::vector<uint8_t> & data, bool transpose, image_u8 & img, int & orientation, std::string & err);

// Orientation tag of an EXIF block (getexif()): -1 if there is none, -2 if PIL raises on the block
int exif_orientation(const uint8_t * p, size_t n);
// The match of PIL's tiff:Orientation(="|>)([0-9]) in an XMP packet, 0 if there is none
int xmp_orientation(const uint8_t * p, size_t n);

} // namespace eng
