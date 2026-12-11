#include "png.h"
#include "pillow/pil.h"

#include <algorithm>
#include <cstring>
#include <memory>
#include <string_view>
#include <utility>

#include <zlib.h>

namespace eng {

namespace {

using sv = std::string_view;

// Image.open() refuses anything larger (twice MAX_IMAGE_PIXELS)
const int64_t max_pixels = 2 * (int64_t) 89478485;

uint32_t be32(const char * p) {
    const uint8_t * u = (const uint8_t *) p;
    return (uint32_t) u[0] << 24 | (uint32_t) u[1] << 16 | (uint32_t) u[2] << 8 | u[3];
}

enum class pmode : uint8_t { none, b1, l, i16, rgb, p, la, rgba, pa };

struct png_mode { uint8_t depth, color; pmode mode; const char * rawmode; };

// _MODES
const png_mode modes[] = {
    { 1, 0, pmode::b1, "1" },          { 2, 0, pmode::l, "L;2" },      { 4, 0, pmode::l, "L;4" },
    { 8, 0, pmode::l, "L" },           { 16, 0, pmode::i16, "I;16B" }, { 8, 2, pmode::rgb, "RGB" },
    { 16, 2, pmode::rgb, "RGB;16B" },  { 1, 3, pmode::p, "P;1" },      { 2, 3, pmode::p, "P;2" },
    { 4, 3, pmode::p, "P;4" },         { 8, 3, pmode::p, "P" },        { 8, 4, pmode::la, "LA" },
    { 16, 4, pmode::rgba, "LA;16B" },  { 8, 6, pmode::rgba, "RGBA" },  { 16, 6, pmode::rgba, "RGBA;16B" },
};

const char * mode_name(pmode m) {
    static const char * names[] = { "", "1", "L", "I;16", "RGB", "P", "LA", "RGBA", "PA" };
    return names[(int) m];
}

// _safe_zlib_decompress(): zlib.decompressobj().decompress(s, 1 MiB). 1 with what it inflates (a cut stream gives what
// it holds, bytes after the end are ignored), 0 on a zlib error, -1 if more than 1 MiB would come out (ValueError)
int inflate_text(sv in, std::string & out) {
    static const size_t max_out = 1 << 20;   // MAX_TEXT_CHUNK
    out.assign(max_out, '\0');
    z_stream z = {};
    if (inflateInit(&z) != Z_OK) return 0;
    z.next_in = (Bytef *) const_cast<char *>(in.data());
    z.avail_in = (uInt) in.size();
    z.next_out = (Bytef *) out.data();
    z.avail_out = (uInt) max_out;
    const int r = inflate(&z, Z_SYNC_FLUSH);
    out.resize(max_out - z.avail_out);
    const bool tail = z.avail_in > 0;
    inflateEnd(&z);
    if (r == Z_STREAM_END) return 1;
    if (r != Z_OK && r != Z_BUF_ERROR) return 0;
    return z.avail_out == 0 && tail ? -1 : 1;
}

// Python's strict UTF-8 decoding: whether s is valid, and its number of characters
bool utf8_chars(sv s, size_t & chars) {
    chars = 0;
    for (size_t i = 0; i < s.size(); chars++) {
        const uint8_t c = (uint8_t) s[i];
        const int k = c < 0x80 ? 0 : c >= 0xC2 && c <= 0xDF ? 1 : c >= 0xE0 && c <= 0xEF ? 2 : c >= 0xF0 && c <= 0xF4 ? 3 : -1;
        if (k < 0 || i + k >= s.size() + (k == 0)) return false;
        // the second byte excludes overlong forms, surrogates and code points past U+10FFFF
        const uint8_t lo = c == 0xE0 ? 0xA0 : c == 0xF0 ? 0x90 : 0x80, hi = c == 0xED ? 0x9F : c == 0xF4 ? 0x8F : 0xBF;
        for (int j = 1; j <= k; j++) {
            const uint8_t b = (uint8_t) s[i + j];
            if (b < (j == 1 ? lo : 0x80) || b > (j == 1 ? hi : 0xBF)) return false;
        }
        i += k + 1;
    }
    return true;
}

// bytes.fromhex("".join(text.split("\n")[3:])): false where Python raises
bool raw_profile_bytes(const std::string & text, std::string & out) {
    out.clear();
    size_t at = 0;
    for (int k = 0; k < 3; k++) {
        at = text.find('\n', at);
        if (at == std::string::npos) return true;
        at++;
    }
    std::string s;
    for (size_t i = at; i < text.size(); i++) if (text[i] != '\n') s += text[i];
    const auto space = [](char c) { return c == ' ' || (c >= '\t' && c <= '\r'); };
    const auto hex = [](char c) { return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1; };
    for (size_t i = 0; i < s.size();) {
        if (space(s[i])) {
            while (i < s.size() && space(s[i])) i++;
            if (i == s.size()) break;
        }
        const int a = hex(s[i]), b = i + 1 < s.size() ? hex(s[i + 1]) : -1;
        if (a < 0 || b < 0) return false;
        out += (char) (a * 16 + b);
        i += 2;
    }
    return true;
}

// _simple_palette: ^\xff*\x00\xff*$, where $ also matches before a final newline
bool simple_palette(sv s) {
    if (!s.empty() && s.back() == '\n') {
        sv t = s.substr(0, s.size() - 1);
        if (std::count(t.begin(), t.end(), '\0') == 1 && std::count(t.begin(), t.end(), '\xff') == (long) t.size() - 1) return true;
    }
    return std::count(s.begin(), s.end(), '\0') == 1 && std::count(s.begin(), s.end(), '\xff') == (long) s.size() - 1;
}

// What a chunk handler did: returned, raised EOFError (image data or IEND), has no handler, raised anything else
enum class step { ok, eof, unknown, fail };

struct chunk {
    char id[5] = {};
    size_t pos = 0;
    uint32_t len = 0;
    bool is(const char * c) const { return memcmp(id, c, 4) == 0; }
};

struct text_value { bool set = false, str = false; std::string v; };

// The file object and PngStream with the parts of PngImageFile that read it
struct png_file {
    const char * d = nullptr;
    size_t n = 0, at = 0;
    std::string err;

    uint32_t w = 0, h = 0;
    pmode mode = pmode::none;
    const char * rawmode = "";
    bool interlace = false, has_bbox = false, default_image = false;
    uint64_t bbox[4] = {};
    enum { none, as_int, as_bytes, as_tuple } trns = none;
    uint32_t trns_rgb[3] = {};
    text_value exif, raw_profile, xml, xmp;
    bool tile = false;
    uint64_t tile_box[4] = {};
    size_t tile_pos = 0;
    bool has_palette = false;
    std::string palette;
    bool has_frames = false, has_seq = false;
    uint32_t frames = 0, seq = 0;
    uint64_t text_memory = 0;

    sv read(uint64_t k) {
        k = std::min<uint64_t>(k, n - at);
        const sv s(d + at, (size_t) k);
        at += (size_t) k;
        return s;
    }

    // ImageFile._safe_read(): OSError if the file ends first
    bool safe_read(uint64_t k, sv & s) {
        s = read(k);
        return s.size() == k || fail("truncated chunk");
    }

    bool fail(const char * why) {
        err = why;
        return false;
    }

    step raise(const char * why) {
        err = why;
        return step::fail;
    }

    // ChunkStream.read(): false where it raises (struct.error on a short header, SyntaxError on a bad chunk id)
    bool next(chunk & c) {
        const sv s = read(8);
        if (s.size() < 8) return fail("broken PNG file (chunk header)");
        c.len = be32(s.data());
        c.pos = at;
        for (int k = 0; k < 4; k++) {
            const char x = s[4 + k];
            if (!((x >= 'a' && x <= 'z') || (x >= 'A' && x <= 'Z') || (x >= '0' && x <= '9') || x == '_')) return fail("broken PNG file (chunk id)");
            c.id[k] = x;
        }
        return true;
    }

    void put(const std::string & key, std::string v, bool str) {
        text_value * t = key == "exif" ? &exif : key == "Raw profile type exif" ? &raw_profile : key == "XML:com.adobe.xmp" ? &xml : key == "xmp" ? &xmp : nullptr;
        if (t) *t = { true, str, std::move(v) };
    }

    // check_text_memory()
    bool text(uint64_t chars) {
        text_memory += chars;
        return text_memory <= 64ull << 20;
    }

    step image_data(size_t pos) {
        tile = true;
        if (has_bbox) {
            std::copy(bbox, bbox + 4, tile_box);
        } else {
            if (has_frames) default_image = true;
            tile_box[0] = tile_box[1] = 0;
            tile_box[2] = w;
            tile_box[3] = h;
        }
        tile_pos = pos;
        return step::eof;
    }

    // PngStream.call(): the chunk_* handler for c, s the data it read
    step call(const chunk & c, sv & s) {
        s = {};
        if (c.is("IDAT")) return image_data(c.pos);
        if (c.is("IEND")) return step::eof;
        if (c.is("fdAT")) {
            if (c.len < 4) return raise("APNG contains truncated fDAT chunk");
            if (!safe_read(4, s)) return step::fail;
            const uint32_t q = be32(s.data());
            if (!has_seq || (uint64_t) seq + 1 != q) return raise("APNG contains frame sequence errors");
            seq = q;
            return image_data(c.pos + 4);
        }
        static const char * known[] = { "iCCP", "IHDR", "PLTE", "tRNS", "gAMA", "cHRM", "sRGB", "pHYs", "tEXt", "zTXt", "iTXt", "eXIf", "acTL", "fcTL" };
        if (std::none_of(std::begin(known), std::end(known), [&](const char * k) { return c.is(k); })) return step::unknown;
        if (!safe_read(c.len, s)) return step::fail;
        const size_t len = s.size();
        const uint8_t * u = (const uint8_t *) s.data();
        if (c.is("iCCP")) {
            // s[s.find(b"\0") + 1], the compression method; a zlib error leaves the profile out
            const size_t i = s.find('\0');
            const size_t cm = i == sv::npos ? 0 : i + 1;
            if (cm >= len) return raise("iCCP chunk without compression method");
            if (u[cm] != 0) return raise("Unknown compression method in iCCP chunk");
            std::string out;
            if (inflate_text(s.substr(cm + 1), out) < 0) return raise("Decompressed data too large for PngImagePlugin.MAX_TEXT_CHUNK");
        } else if (c.is("IHDR")) {
            if (len < 13) return raise("Truncated IHDR chunk");
            w = be32(s.data());
            h = be32(s.data() + 4);
            for (const png_mode & m : modes) {
                if (m.depth == u[8] && m.color == u[9]) {
                    mode = m.mode;
                    rawmode = m.rawmode;
                }
            }
            if (u[12]) interlace = true;
            if (u[11]) return raise("unknown filter category");
        } else if (c.is("PLTE")) {
            if (mode == pmode::p) {
                has_palette = true;
                palette.assign(s);
            }
        } else if (c.is("tRNS")) {
            if (mode == pmode::p) {
                trns = simple_palette(s) ? as_int : as_bytes;
            } else if (mode == pmode::b1 || mode == pmode::l || mode == pmode::i16) {
                if (len < 2) return raise("tRNS too short");
                trns = as_int;
            } else if (mode == pmode::rgb) {
                if (len < 6) return raise("tRNS too short");
                trns = as_tuple;
                for (int k = 0; k < 3; k++) trns_rgb[k] = (uint32_t) u[2 * k] << 8 | u[2 * k + 1];
            }
        } else if (c.is("gAMA")) {
            if (len < 4) return raise("gAMA too short");
        } else if (c.is("cHRM")) {
            if (len % 4) return raise("cHRM size not a multiple of 4");
        } else if (c.is("sRGB")) {
            if (len < 1) return raise("Truncated sRGB chunk");
        } else if (c.is("pHYs")) {
            if (len < 9) return raise("Truncated pHYs chunk");
        } else if (c.is("eXIf")) {
            put("exif", std::string("Exif\0\0", 6) + std::string(s), false);
        } else if (c.is("acTL")) {
            if (len < 8) return raise("APNG contains truncated acTL chunk");
            const uint32_t n = be32(s.data());
            // a second acTL or a bad count: a warning, and the default image
            if (has_frames) {
                has_frames = false;
            } else if (n != 0 && n <= 0x80000000u) {
                has_frames = true;
                frames = n;
            }
        } else if (c.is("fcTL")) {
            if (len < 26) return raise("APNG contains truncated fcTL chunk");
            const uint32_t q = be32(s.data());
            if ((!has_seq && q != 0) || (has_seq && (uint64_t) seq + 1 != q)) return raise("APNG contains frame sequence errors");
            seq = q;
            has_seq = true;
            const uint64_t fw = be32(s.data() + 4), fh = be32(s.data() + 8), px = be32(s.data() + 12), py = be32(s.data() + 16);
            if (px + fw > w || py + fh > h) return raise("APNG contains invalid frames");
            has_bbox = true;
            bbox[0] = px;
            bbox[1] = py;
            bbox[2] = px + fw;
            bbox[3] = py + fh;
        } else {
            const std::string body(s);
            const size_t nul = body.find('\0');
            const std::string key = body.substr(0, nul), rest = nul == std::string::npos ? "" : body.substr(nul + 1);
            if (c.is("tEXt")) {
                if (!key.empty()) {
                    put(key, rest, key != "exif");
                    if (!text(rest.size())) return raise("Too much memory used in text chunks");
                }
            } else if (c.is("zTXt")) {
                if (!rest.empty() && rest[0] != 0) return raise("Unknown compression method in zTXt chunk");
                std::string v;
                const int r = inflate_text(rest.empty() ? sv() : sv(rest).substr(1), v);
                if (r < 0) return raise("Decompressed data too large for PngImagePlugin.MAX_TEXT_CHUNK");
                if (r == 0) v.clear();
                if (!key.empty()) {
                    const size_t chars = v.size();
                    put(key, std::move(v), true);
                    if (!text(chars)) return raise("Too much memory used in text chunks");
                }
            } else if (nul != std::string::npos && rest.size() >= 2) {   // iTXt; a split that fails ignores the chunk
                const bool compressed = rest[0] != 0, deflate = rest[1] == 0;
                const size_t a = rest.find('\0', 2), b = a == std::string::npos ? a : rest.find('\0', a + 1);
                if (b == std::string::npos || (compressed && !deflate)) return step::ok;
                std::string v = rest.substr(b + 1);
                if (compressed) {
                    std::string z;
                    const int r = inflate_text(v, z);
                    if (r < 0) return raise("Decompressed data too large for PngImagePlugin.MAX_TEXT_CHUNK");
                    if (r == 0) return step::ok;
                    v = std::move(z);
                }
                if (key == "XML:com.adobe.xmp") xmp = { true, false, v };
                size_t c1, c2, chars;
                if (utf8_chars(sv(rest).substr(2, a - 2), c1) && utf8_chars(sv(rest).substr(a + 1, b - a - 1), c2) && utf8_chars(v, chars)) {
                    put(key, std::move(v), true);
                    if (!text(chars)) return raise("Too much memory used in text chunks");
                }
            }
        }
        return step::ok;
    }
};

// getexif() after the load: info["exif"], else "Raw profile type exif", else the XMP rule. -2 where it raises.
int orientation_of(const png_file & f) {
    int o = -1;
    std::string block;
    if (f.exif.set) {
        if (f.exif.str && !f.exif.v.empty()) return -2;   // Exif.load() of a str
        o = exif_orientation((const uint8_t *) f.exif.v.data(), f.exif.v.size());
    } else if (f.raw_profile.set) {
        if (!raw_profile_bytes(f.raw_profile.v, block)) return -2;
        o = exif_orientation((const uint8_t *) block.data(), block.size());
    }
    if (o != -1) return o;
    // info["XML:com.adobe.xmp"] if not empty, else info["xmp"], which must be bytes for the search
    if (!f.xml.v.empty()) return xmp_orientation((const uint8_t *) f.xml.v.data(), f.xml.v.size());
    if (f.xmp.v.empty()) return 0;
    return f.xmp.str ? -2 : xmp_orientation((const uint8_t *) f.xmp.v.data(), f.xmp.v.size());
}

bool read_png(png_file & f, bool transpose, image_u8 & img, int & orientation) {
    // Image.open(): _open() reads up to the image data, CRC checked
    if (f.read(8) != sv("\x89PNG\r\n\x1a\n", 8)) return f.fail("not a PNG file");
    chunk c;
    for (;;) {
        if (!f.next(c)) return false;
        sv s;
        const step st = f.call(c, s);
        if (st == step::fail) return false;
        if (st == step::eof) break;
        if (st == step::unknown && !f.safe_read(c.len, s)) return false;
        const sv crc = f.read(4);
        if (crc.size() < 4 || (uint32_t) crc32(crc32(0, (const Bytef *) c.id, 4), (const Bytef *) s.data(), (uInt) s.size()) != be32(crc.data())) {
            return f.fail("broken PNG file (bad header checksum)");
        }
    }
    uint64_t idat = c.is("fdAT") ? c.len - 4 : c.len;
    // what the image keeps from _open(); load_end() goes on changing PngStream
    const uint32_t w = f.w, h = f.h;
    const bool has_palette = f.has_palette;
    const std::string palette = f.palette;
    if (f.mode == pmode::none || w == 0 || h == 0) return f.fail("not identified by this driver");
    if ((uint64_t) w * h > (uint64_t) max_pixels) return f.fail("more pixels than Pillow opens (decompression bomb)");
    const bool animated = (f.has_frames ? f.frames : 1) + (f.has_frames && f.default_image) > 1;

    // ImageFile.load(). load_prepare(): a new image, all zero, and a P image installs its palette
    if (!f.tile) return f.fail("cannot load this image");
    const std::unique_ptr<pil_png, void (*)(pil_png *)> im(pil_new(mode_name(f.mode), (int) w, (int) h), pil_free);
    if (!im) return f.fail("out of memory");
    const auto put = [&]() {
        const char * e = pil_putpalette(im.get(), (const unsigned char *) palette.data(), palette.size());
        return e ? f.fail(e) : true;
    };
    if (f.mode == pmode::p && has_palette && !put()) return false;
    // decoder.setimage(), with the extents as C ints
    int e[4];
    for (int k = 0; k < 4; k++) e[k] = (int) (uint32_t) f.tile_box[k];
    if (const char * why = pil_setimage(im.get(), f.rawmode, e[0], e[1], e[2], e[3], f.interlace)) return f.fail(why);
    f.at = f.tile_pos;
    for (;;) {
        // load_read(MAXBLOCK): the rest of this chunk, else the next IDAT, DDAT or fdAT chunk
        while (idat == 0) {
            f.read(4);
            chunk d;
            if (!f.next(d)) return false;
            if (!d.is("IDAT") && !d.is("DDAT") && !d.is("fdAT")) return f.fail("image file is truncated");
            sv t;
            if (d.is("fdAT") && f.call(d, t) == step::fail) return false;
            idat = d.is("fdAT") ? d.len - 4 : d.len;
        }
        const uint64_t k = std::min<uint64_t>(65536, idat);
        idat -= k;
        const sv s = f.read(k);
        if (s.empty()) return f.fail("image file is truncated");
        if (pil_decode(im.get(), (const uint8_t *) s.data(), (int) s.size()) < 0) break;
    }
    // load_end(): the chunks up to IEND, no CRC; a broken chunk header ends the reading
    f.read(idat);
    for (;;) {
        f.read(4);
        chunk d;
        if (!f.next(d) || d.is("IEND") || (d.is("fcTL") && animated)) break;
        sv t;
        const step st = f.call(d, t);
        if (st == step::fail) return false;
        if (st == step::eof && !f.safe_read(d.is("fdAT") ? d.len - 4 : d.len, t)) return false;
        if (st == step::unknown && !f.safe_read(d.len, t)) return false;
    }
    const int ec = pil_errcode(im.get());
    if (ec < 0) return f.fail(ec == -2 ? "broken data stream" : ec == -3 ? "unknown filter type" : "decoder error");
    // Image.load(): a palette read for a P image, kept when the mode changed, goes to the image now
    if (has_palette && !pil_is(im.get(), "P") && !put()) return false;

    // exif_transpose() reads the orientation after the load; where getexif() raises, load_image() opens the file again
    // and leaves the page unturned
    bool fresh = !transpose;
    if (transpose) {
        const int o = orientation_of(f);
        if (o == -2) fresh = true;
        else orientation = o;
    }
    // convert("RGB") with a colour key on a P image: without a palette (a fresh open with no PLTE) the release fails an
    // assert; a 16-bit key gets a palette entry where one is free, and bytes() refuses its values
    if (pil_is(im.get(), "P") && (f.trns == png_file::as_int || f.trns == png_file::as_tuple)) {
        if (fresh && !has_palette) return f.fail("convert(): transparency on a P image without palette");
        if (f.trns == png_file::as_tuple && std::max({ f.trns_rgb[0], f.trns_rgb[1], f.trns_rgb[2] }) > 255) {
            bool spare = (has_palette ? palette.size() : 0) / 3 < 256;
            if (spare || pil_unused_index(im.get())) return f.fail("convert(): transparency colour out of range");
        }
    }

    img.w = (int) w;
    img.h = (int) h;
    img.px.resize((size_t) w * h * 3);
    if (!pil_to_rgb(im.get(), img.px.data())) return f.fail("conversion not supported");
    return true;
}

} // namespace

bool png_read(const std::vector<uint8_t> & data, bool transpose, image_u8 & img, int & orientation, std::string & err) {
    png_file f;
    f.d = (const char *) data.data();
    f.n = data.size();
    orientation = 0;
    if (read_png(f, transpose, img, orientation)) return true;
    err = f.err;
    return false;
}

} // namespace eng
