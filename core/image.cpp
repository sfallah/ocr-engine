#include "image.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <csetjmp>
#include <cstdio>
#include <cstring>
#include <string_view>
#include <utility>

#include <jpeglib.h>
#include <jerror.h>

#ifndef LIBJPEG_TURBO_VERSION
#error "libjpeg-turbo is required: other libjpeg implementations do not decode to the pixels PIL gets"
#endif

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_STATIC
#define STBI_ONLY_PNG
#define STBI_NO_STDIO
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "stb_image.h"
#pragma GCC diagnostic pop

namespace eng {

namespace {

// int(0.5 * 255) in every channel, so the padding is not exactly zero after normalization
const uint8_t pad_gray = 127;
// PIL refuses to open anything larger (twice its MAX_IMAGE_PIXELS)
const int64_t max_pixels = 2 * (int64_t) 89478485;

bool valid(const image_u8 & img) {
    return img.w > 0 && img.h > 0 && img.px.size() == (size_t) img.w * img.h * 3;
}

// Python's round()
double round_half_even(double x) {
    const double f = std::floor(x);
    const double d = x - f;
    return d > 0.5 || (d == 0.5 && std::fmod(f, 2.0) != 0.0) ? f + 1.0 : f;
}

bool read_file(const std::string & path, std::vector<uint8_t> & data) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) return false;
    uint8_t buf[1 << 16];
    for (size_t n; (n = fread(buf, 1, sizeof(buf), f)) > 0;) data.insert(data.end(), buf, buf + n);
    const bool ok = !ferror(f);
    fclose(f);
    return ok;
}

struct jpeg_state {
    jpeg_error_mgr         err;       // first member: libjpeg hands its address back to jpeg_fail
    jpeg_decompress_struct cinfo;
    jmp_buf                jump;
    char                   msg[JMSG_LENGTH_MAX];
    bool                   complete;  // failed only for lack of data, after the last row
};

void jpeg_fail(j_common_ptr cinfo) {
    jpeg_state * s = (jpeg_state *) cinfo->err;
    s->err.format_message(cinfo, s->msg);
    s->complete = s->err.msg_code == JERR_INPUT_EOF && s->cinfo.output_height > 0 && s->cinfo.output_scanline == s->cinfo.output_height;
    longjmp(s->jump, 1);
}

void jpeg_quiet(j_common_ptr) {}

// libjpeg would invent the missing data and go on; PIL needs every row to come from the file
boolean jpeg_out_of_data(j_decompress_ptr cinfo) {
    ERREXIT(cinfo, JERR_INPUT_EOF);
    return FALSE;
}

// libjpeg is used from jpeg_state down to decode_jpeg() and nowhere else. The decoder output, n bytes per pixel,
// goes to img.px. Decoder settings as PIL has them: library defaults (slow integer DCT, fancy upsampling), the
// colour space the library detects, output gray / RGB / CMYK by component count. All state belongs to the
// caller: what this function changed in its own locals would be lost when libjpeg jumps back to the setjmp.
bool read_jpeg(jpeg_state & s, const std::vector<uint8_t> & data, image_u8 & img, int & n) {
    s.complete = false;
    s.cinfo.err = jpeg_std_error(&s.err);
    s.err.error_exit = jpeg_fail;
    s.err.output_message = jpeg_quiet;
    // as PIL: a file that ends after its last row is fine, any other error is not
    if (setjmp(s.jump)) return s.complete;
    jpeg_create_decompress(&s.cinfo);
    jpeg_mem_src(&s.cinfo, data.data(), (unsigned long) data.size());
    s.cinfo.src->fill_input_buffer = jpeg_out_of_data;
    jpeg_read_header(&s.cinfo, TRUE);
    n = s.cinfo.num_components;
    if (s.cinfo.data_precision != 8 || (n != 1 && n != 3 && n != 4) || (int64_t) s.cinfo.image_width * s.cinfo.image_height > max_pixels) {
        snprintf(s.msg, sizeof(s.msg), "unsupported JPEG (precision, component count or size)");
        return false;
    }
    s.cinfo.out_color_space = n == 1 ? JCS_GRAYSCALE : n == 3 ? JCS_RGB : JCS_CMYK;
    jpeg_start_decompress(&s.cinfo);
    img.w = s.cinfo.output_width;
    img.h = s.cinfo.output_height;
    img.px.resize((size_t) img.w * img.h * std::max(n, 3));
    while (s.cinfo.output_scanline < s.cinfo.output_height) {
        JSAMPROW row = img.px.data() + (size_t) s.cinfo.output_scanline * img.w * n;
        jpeg_read_scanlines(&s.cinfo, &row, 1);
    }
    jpeg_finish_decompress(&s.cinfo);
    return true;
}

bool decode_jpeg(const std::vector<uint8_t> & data, image_u8 & img, std::string & err) {
    jpeg_state s;
    int n = 0;
    const bool ok = read_jpeg(s, data, img, n);
    jpeg_destroy_decompress(&s.cinfo);
    if (!ok) { err = s.msg; return false; }
    const size_t count = (size_t) img.w * img.h;
    uint8_t * p = img.px.data();
    if (n == 1) {
        for (size_t i = count; i-- > 0;) p[3 * i] = p[3 * i + 1] = p[3 * i + 2] = p[i];
    } else if (n == 4) {
        // PIL takes every 4-channel JPEG as inverted (Adobe) CMYK, then converts with its own CMYK -> RGB
        for (size_t i = 0; i < count; i++) {
            const int k = p[4 * i + 3];
            for (int c = 0; c < 3; c++) {
                const int t = (255 - p[4 * i + c]) * k + 128;
                p[3 * i + c] = (uint8_t) (k - (((t >> 8) + t) >> 8));
            }
        }
        img.px.resize(count * 3);
    }
    return true;
}

bool decode_png(const std::vector<uint8_t> & data, image_u8 & img, std::string & err) {
    const int len = (int) std::min(data.size(), (size_t) INT_MAX);
    int w = 0, h = 0, comp = 0;
    if (!stbi_info_from_memory(data.data(), len, &w, &h, &comp) || (int64_t) w * h > max_pixels) {
        err = "unsupported PNG";
        return false;
    }
    const size_t count = (size_t) w * h;
    img.px.resize(count * 3);
    if (comp == 1 && stbi_is_16_bit_from_memory(data.data(), len)) {
        // PIL opens 16-bit gray as I;16, and its conversion to RGB saturates at 255 instead of scaling
        stbi_us * p = stbi_load_16_from_memory(data.data(), len, &w, &h, &comp, 1);
        if (!p) { err = stbi_failure_reason(); return false; }
        for (size_t i = 0; i < count; i++) img.px[3 * i] = img.px[3 * i + 1] = img.px[3 * i + 2] = (uint8_t) std::min<int>(p[i], 255);
        stbi_image_free(p);
    } else {
        stbi_uc * p = stbi_load_from_memory(data.data(), len, &w, &h, &comp, 3);
        if (!p) { err = stbi_failure_reason(); return false; }
        memcpy(img.px.data(), p, count * 3);
        stbi_image_free(p);
    }
    img.w = w;
    img.h = h;
    return true;
}

// Orientation tag of the first IFD of an EXIF block: -1 if there is none, 0 if PIL fails on the block and so
// leaves the image as it is
int exif_orientation(const uint8_t * p, size_t n) {
    while (n >= 6 && memcmp(p, "Exif\0\0", 6) == 0) { p += 6; n -= 6; }
    if (n == 0) return -1;
    if (n < 8) return 0;
    const bool le = p[0] == 'I';
    auto rd = [&](size_t at, int bytes) {
        uint32_t v = 0;
        for (int i = 0; i < bytes; i++) v |= (uint32_t) p[at + i] << (8 * (le ? i : bytes - 1 - i));
        return v;
    };
    if (p[0] != p[1] || (p[0] != 'I' && p[0] != 'M') || rd(2, 2) != 42) return 0;
    const size_t ifd = rd(4, 4);
    if (ifd > n - 2) return -1;
    const size_t count = rd(ifd, 2);
    for (size_t e = ifd + 2; e + 12 <= n && e < ifd + 2 + count * 12; e += 12) {
        if (rd(e, 2) != 0x0112) continue;
        // SHORT or LONG; PIL takes the first value, which sits at an offset when they need more than 4 bytes
        const uint32_t type = rd(e + 2, 2);
        const int unit = type == 3 ? 2 : type == 4 ? 4 : 0;
        const uint64_t size = (uint64_t) unit * rd(e + 4, 4);
        const uint64_t at = size > 4 ? rd(e + 8, 4) : e + 8;
        return size == 0 || at + size > n ? -1 : (int) rd((size_t) at, unit);
    }
    return -1;
}

// The match of PIL's tiff:Orientation(="|>)([0-9]) in an XMP packet, 0 if there is none
int xmp_orientation(const uint8_t * p, size_t n) {
    const std::string_view s((const char *) p, n), key = "tiff:Orientation";
    for (size_t at = s.find(key); at != s.npos; at = s.find(key, at + 1)) {
        size_t v = at + key.size();
        if (s.compare(v, 2, "=\"") == 0) v += 2;
        else if (s.compare(v, 1, ">") == 0) v += 1;
        else continue;
        if (v < n && s[v] >= '0' && s[v] <= '9') return s[v] - '0';
    }
    return 0;
}

// What PIL's getexif() reports: the EXIF tag (JPEG APP1, PNG eXIf), else the XMP packet (APP1, uncompressed iTXt)
int find_orientation(const std::vector<uint8_t> & d, bool png) {
    static const char itxt[] = "XML:com.adobe.xmp\0";   // keyword, its terminator, compression flag 0
    static const char xap[] = "http://ns.adobe.com/xap/1.0/";
    const uint8_t * p = d.data(), * exif = nullptr, * xmp = nullptr;
    const size_t n = d.size();
    size_t exif_n = 0, xmp_n = 0;
    if (png) {
        for (size_t i = 8; i + 12 <= n;) {
            const size_t len = (size_t) p[i] << 24 | p[i + 1] << 16 | p[i + 2] << 8 | p[i + 3];
            if (len > n - i - 12) break;
            const uint8_t * s = p + i + 8;
            if (memcmp(s - 4, "eXIf", 4) == 0) {
                exif = s;
                exif_n = len;
            } else if (memcmp(s - 4, "iTXt", 4) == 0 && len > sizeof(itxt) && memcmp(s, itxt, sizeof(itxt)) == 0) {
                xmp = s + sizeof(itxt);
                xmp_n = len - sizeof(itxt);
            }
            i += 12 + len;
        }
    } else {
        for (size_t i = 2; i + 4 <= n && p[i] == 0xFF && p[i + 1] != 0xDA;) {
            if (p[i + 1] == 0xFF) { i++; continue; }
            const size_t len = (size_t) p[i + 2] << 8 | p[i + 3];
            if (len < 2 || len > n - i - 2) break;
            const uint8_t * s = p + i + 4;
            if (p[i + 1] == 0xE1 && !exif && len >= 8 && memcmp(s, "Exif\0\0", 6) == 0) {
                exif = s;
                exif_n = len - 2;
            } else if (p[i + 1] == 0xE1 && len - 2 >= sizeof(xap) && memcmp(s, xap, sizeof(xap)) == 0) {
                xmp = s + sizeof(xap);
                xmp_n = len - 2 - sizeof(xap);
            }
            i += 2 + len;
        }
    }
    const int o = exif ? exif_orientation(exif, exif_n) : -1;
    return o >= 0 ? o : xmp ? xmp_orientation(xmp, xmp_n) : 0;
}

// The transposition PIL's exif_transpose() applies for orientations 2 to 8
void apply_orientation(image_u8 & img, int o) {
    if (o < 2 || o > 8) return;
    const bool swap = o >= 5;
    const bool flip_x = o == 2 || o == 3 || o == 7 || o == 8;
    const bool flip_y = o == 3 || o == 4 || o == 6 || o == 7;
    image_u8 out;
    out.w = swap ? img.h : img.w;
    out.h = swap ? img.w : img.h;
    out.px.resize(img.px.size());
    for (int y = 0; y < out.h; y++) {
        for (int x = 0; x < out.w; x++) {
            int sx = swap ? y : x, sy = swap ? x : y;
            if (flip_x) sx = img.w - 1 - sx;
            if (flip_y) sy = img.h - 1 - sy;
            memcpy(&out.px[((size_t) y * out.w + x) * 3], &img.px[((size_t) sy * img.w + sx) * 3], 3);
        }
    }
    img = std::move(out);
}

// Resize is PIL's ImagingResample, 8-bit path. Fixed point: 8 bits of result plus 2 of headroom for the overshoot.
const int precision_bits = 32 - 8 - 2;

struct resample_plan {
    int ksize = 0;
    std::vector<int>     bounds;   // per output index: first source index, tap count
    std::vector<int32_t> kk;       // per output index: ksize fixed-point weights
};

double bicubic(double x) {
    const double a = -0.5;
    if (x < 0.0) x = -x;
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
    if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
    return 0.0;
}

// The expressions and their order are PIL's: the weights are doubles and one changed bit can move a pixel
resample_plan make_plan(int in_size, int out_size) {
    resample_plan p;
    const double scale = (double) in_size / out_size;
    const double filterscale = std::max(scale, 1.0);
    const double support = 2.0 * filterscale;
    p.ksize = (int) std::ceil(support) * 2 + 1;
    p.bounds.resize((size_t) out_size * 2);
    p.kk.assign((size_t) out_size * p.ksize, 0);
    std::vector<double> k(p.ksize);
    for (int xx = 0; xx < out_size; xx++) {
        const double center = (xx + 0.5) * scale;
        const double ss = 1.0 / filterscale;
        int xmin = (int) (center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = (int) (center + support + 0.5);
        if (xmax > in_size) xmax = in_size;
        xmax -= xmin;
        double ww = 0.0;
        for (int x = 0; x < xmax; x++) {
            const double w = bicubic((x + xmin - center + 0.5) * ss);
            k[x] = w;
            ww += w;
        }
        int32_t * kk = &p.kk[(size_t) xx * p.ksize];
        for (int x = 0; x < xmax; x++) {
            if (ww != 0.0) k[x] /= ww;
            kk[x] = k[x] < 0 ? (int) (-0.5 + k[x] * (1 << precision_bits)) : (int) (0.5 + k[x] * (1 << precision_bits));
        }
        p.bounds[(size_t) xx * 2] = xmin;
        p.bounds[(size_t) xx * 2 + 1] = xmax;
    }
    return p;
}

inline uint8_t clip8(int32_t v) {
    return v < 0 ? 0 : (v >> precision_bits) > 255 ? 255 : (uint8_t) (v >> precision_bits);
}

void resample_width(const image_u8 & src, int w, image_u8 & dst) {
    const resample_plan p = make_plan(src.w, w);
    dst.w = w;
    dst.h = src.h;
    dst.px.resize((size_t) w * src.h * 3);
    for (int y = 0; y < src.h; y++) {
        const uint8_t * in = &src.px[(size_t) y * src.w * 3];
        uint8_t * out = &dst.px[(size_t) y * w * 3];
        for (int x = 0; x < w; x++, out += 3) {
            const int32_t * k = &p.kk[(size_t) x * p.ksize];
            const uint8_t * s = in + (size_t) p.bounds[(size_t) x * 2] * 3;
            int32_t r = 1 << (precision_bits - 1), g = r, b = r;
            for (int i = 0; i < p.bounds[(size_t) x * 2 + 1]; i++, s += 3) {
                r += s[0] * k[i];
                g += s[1] * k[i];
                b += s[2] * k[i];
            }
            out[0] = clip8(r);
            out[1] = clip8(g);
            out[2] = clip8(b);
        }
    }
}

void resample_height(const image_u8 & src, int h, image_u8 & dst) {
    const resample_plan p = make_plan(src.h, h);
    const size_t stride = (size_t) src.w * 3;
    dst.w = src.w;
    dst.h = h;
    dst.px.resize(stride * h);
    std::vector<int32_t> acc(stride);
    for (int y = 0; y < h; y++) {
        std::fill(acc.begin(), acc.end(), 1 << (precision_bits - 1));
        const int32_t * k = &p.kk[(size_t) y * p.ksize];
        const uint8_t * s = &src.px[(size_t) p.bounds[(size_t) y * 2] * stride];
        for (int i = 0; i < p.bounds[(size_t) y * 2 + 1]; i++, s += stride) {
            for (size_t j = 0; j < stride; j++) acc[j] += s[j] * k[i];
        }
        uint8_t * out = &dst.px[(size_t) y * stride];
        for (size_t j = 0; j < stride; j++) out[j] = clip8(acc[j]);
    }
}

void normalize(const image_u8 & src, int x0, int y0, int w, int h, float * dst) {
    // one float32 operation per step, as torch: x / 255, then (x - 0.5) / 0.5
    float lut[256];
    for (int i = 0; i < 256; i++) lut[i] = ((float) i / 255.0f - 0.5f) / 0.5f;
    const size_t plane = (size_t) w * h;
    for (int y = 0; y < h; y++) {
        const uint8_t * s = &src.px[((size_t) (y + y0) * src.w + x0) * 3];
        float * d = dst + (size_t) y * w;
        for (int x = 0; x < w; x++, s += 3) {
            d[x] = lut[s[0]];
            d[x + plane] = lut[s[1]];
            d[x + 2 * plane] = lut[s[2]];
        }
    }
}

} // namespace

bool image_load(const std::string & path, image_u8 & img, std::string & err, bool orient) {
    std::vector<uint8_t> data;
    if (!read_file(path, data)) { err = "cannot read " + path; return false; }
    const bool png = data.size() >= 8 && memcmp(data.data(), "\x89PNG\r\n\x1a\n", 8) == 0;
    const bool jpeg = data.size() >= 3 && data[0] == 0xFF && data[1] == 0xD8 && data[2] == 0xFF;
    image_u8 out;
    std::string why = "not a PNG or JPEG file";
    if (!(png ? decode_png(data, out, why) : (jpeg && decode_jpeg(data, out, why)))) {
        err = path + ": " + why;
        return false;
    }
    if (orient) apply_orientation(out, find_orientation(data, png));
    img = std::move(out);
    return true;
}

bool image_resize(const image_u8 & src, int w, int h, image_u8 & dst, std::string & err) {
    if (!valid(src) || w < 1 || h < 1) { err = "resize: empty image or target"; return false; }
    // One pass per side that changes, each rounded to 8 bits. Width goes first, except that Pillow (12.2 on)
    // starts with the height of a very tall image that gets shorter.
    const bool height_first = (int64_t) src.h > (int64_t) src.w * 100 && h < src.h;
    image_u8 a, b;
    const image_u8 * cur = &src;
    if (height_first) { resample_height(*cur, h, a); cur = &a; }
    if (w != src.w) { resample_width(*cur, w, b); cur = &b; }
    if (h != cur->h) { resample_height(*cur, h, a); cur = &a; }
    if (cur == &src) dst = src;
    else dst = std::move(cur == &a ? a : b);
    return true;
}

bool image_pad(const image_u8 & src, int size, image_u8 & dst, std::string & err) {
    if (!valid(src)) { err = "pad: empty image"; return false; }
    // ImageOps.contain(): the longer side fills the square, the other one is rounded half to even
    int w = size, h = size;
    if (src.w > src.h) h = (int) round_half_even((double) src.h / src.w * size);
    else if (src.h > src.w) w = (int) round_half_even((double) src.w / src.h * size);
    image_u8 fit;
    if (!image_resize(src, w, h, fit, err)) return false;
    if (w != size || h != size) {
        // centred, the odd pixel going where round half to even puts it
        const int x0 = (int) round_half_even((size - w) * 0.5);
        const int y0 = (int) round_half_even((size - h) * 0.5);
        image_u8 out;
        out.w = out.h = size;
        out.px.assign((size_t) size * size * 3, pad_gray);
        for (int y = 0; y < h; y++) memcpy(&out.px[((size_t) (y + y0) * size + x0) * 3], &fit.px[(size_t) y * w * 3], (size_t) w * 3);
        fit = std::move(out);
    }
    dst = std::move(fit);
    return true;
}

void image_grid(int w, int h, int & cols, int & rows, int min_tiles, int max_tiles, int tile_size) {
    const double aspect = (double) w / h;
    double best = INFINITY;
    cols = rows = 1;
    // candidates by ascending tile count, as the release sorts them
    for (int n = min_tiles; n <= max_tiles; n++) {
        for (int i = 1; i <= n; i++) {
            if (n % i != 0) continue;
            const int j = n / i;
            const double diff = std::fabs(aspect - (double) i / j);
            // on a tie the later candidate wins if the image covers more than half of its tiles
            if (diff < best || (diff == best && (double) w * h > 0.5 * tile_size * tile_size * n)) {
                best = diff;
                cols = i;
                rows = j;
            }
        }
    }
}

void image_normalize(const image_u8 & src, float * dst) {
    normalize(src, 0, 0, src.w, src.h, dst);
}

// tile_size is the default of the release's dynamic_preprocess(), which infer() does not override. In infer() a
// view of up to that size is the stretched image, a larger one is fitted and padded.
bool image_preprocess(const image_u8 & img, const image_mode & mode, image_views & out, std::string & err, int min_tiles, int max_tiles, int tile_size) {
    if (!valid(img)) { err = "preprocess: empty image"; return false; }
    image_views v;
    image_u8 view;
    if (mode.crop_mode) {
        // the release cuts tiles of the model's size whatever image_size says; any other value only breaks its token count
        if (mode.image_size != tile_size) { err = "preprocess: crop mode needs image_size " + std::to_string(tile_size); return false; }
        // with fewer than two tiles allowed the release can pick a grid of one, which it then does not use
        if (min_tiles < 2 || max_tiles < min_tiles) { err = "preprocess: crop mode needs tile limits 2 <= min <= max"; return false; }
        if (img.w > tile_size || img.h > tile_size) {
            image_grid(img.w, img.h, v.cols, v.rows, min_tiles, max_tiles, tile_size);
            image_u8 grid;
            if (!image_resize(img, v.cols * tile_size, v.rows * tile_size, grid, err)) return false;
            const size_t tile = (size_t) 3 * tile_size * tile_size;
            v.tile_size = tile_size;
            v.tiles.resize(tile * v.cols * v.rows);
            for (int t = 0; t < v.cols * v.rows; t++) {
                normalize(grid, t % v.cols * tile_size, t / v.cols * tile_size, tile_size, tile_size, &v.tiles[t * tile]);
            }
        }
        if (!image_pad(img, mode.base_size, view, err)) return false;
    } else if (mode.image_size <= tile_size) {
        if (!image_resize(img, mode.image_size, mode.image_size, view, err)) return false;
    } else if (!image_pad(img, mode.image_size, view, err)) {
        return false;
    }
    v.global_size = view.w;
    v.global.resize((size_t) 3 * view.w * view.h);
    image_normalize(view, v.global.data());
    out = std::move(v);
    return true;
}

} // namespace eng
