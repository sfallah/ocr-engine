// Every line of <goldens>/image/index.txt is one case written by tools/dump_image_goldens.py; all compares are exact.
#include "image.h"
#include "npy.h"
#include "test.h"

#include <fstream>
#include <map>
#include <sstream>
#include <utility>

using namespace eng;

static std::string root;
static std::map<std::string, std::pair<int, int>> groups;   // cases, failed

static void record(const std::string & group, bool ok, const std::string & what) {
    test_checks++;
    groups[group].first++;
    if (ok) return;
    test_failures++;
    groups[group].second++;
    fprintf(stderr, "FAILED %s\n", what.c_str());
}

static std::string at(const std::string & rel) {
    return rel[0] == '/' ? rel : root + rel;
}

static bool load_u8(const std::string & rel, image_u8 & img) {
    npy_array a;
    if (!npy_load(at(rel), a) || a.descr != "|u1" || a.shape.size() != 3 || a.shape[2] != 3) return false;
    img.h = (int) a.shape[0];
    img.w = (int) a.shape[1];
    img.px = std::move(a.data);
    return true;
}

static bool same_u8(const image_u8 & img, const std::string & rel) {
    image_u8 ref;
    return load_u8(rel, ref) && ref.w == img.w && ref.h == img.h && ref.px == img.px;
}

// bit compare; lead is the first dimension of the reference, 0 for any
static bool same_f32(const std::vector<float> & v, const std::string & rel, size_t lead, int side) {
    npy_array a;
    return npy_load(at(rel), a) && a.descr == "<f4" && a.shape.size() >= 3 && (lead == 0 || a.shape[0] == lead)
        && a.shape.back() == (size_t) side && a.count() == v.size() && memcmp(a.data.data(), v.data(), v.size() * sizeof(float)) == 0;
}

static bool case_resize(std::istringstream & in) {
    std::string src_rel, out_rel, err;
    int w = 0, h = 0;
    in >> src_rel >> w >> h >> out_rel;
    image_u8 src, dst;
    return load_u8(src_rel, src) && image_resize(src, w, h, dst, err) && same_u8(dst, out_rel);
}

static bool case_pad(std::istringstream & in) {
    std::string src_rel, out_rel, err;
    int size = 0;
    in >> src_rel >> size >> out_rel;
    image_u8 src, dst;
    if (!load_u8(src_rel, src)) return false;
    const bool ok = image_pad(src, size, dst, err);
    return out_rel == "error" ? !ok : ok && same_u8(dst, out_rel);
}

// a line ends with the tile limits of its case, or leaves them at the defaults
static bool case_pipeline(std::istringstream & in) {
    std::string src_rel, view_rel, tiles_rel, err;
    int base = 0, size = 0, crop = 0, cols = 0, rows = 0, lo = 0, hi = 0;
    in >> src_rel >> base >> size >> crop >> cols >> rows >> view_rel >> tiles_rel;
    image_u8 src;
    image_views v;
    if (!load_u8(src_rel, src)) return false;
    const image_mode mode = { base, size, crop != 0 };
    if (!(in >> lo >> hi ? image_preprocess(src, mode, v, err, lo, hi) : image_preprocess(src, mode, v, err))) return false;
    if (v.cols != cols || v.rows != rows || v.global_size != (crop ? base : size)) return false;
    if (!same_f32(v.global, view_rel, 0, v.global_size)) return false;
    if (tiles_rel == "-") return v.tiles.empty() && cols == 1 && rows == 1;
    return v.tile_size == 640 && same_f32(v.tiles, tiles_rel, (size_t) cols * rows, 640);
}

static bool case_normalize(std::istringstream & in) {
    std::string src_rel, out_rel;
    in >> src_rel >> out_rel;
    image_u8 src;
    if (!load_u8(src_rel, src)) return false;
    std::vector<float> v((size_t) 3 * src.w * src.h);
    image_normalize(src, v.data());
    return same_f32(v, out_rel, 3, src.w);
}

static bool case_decode(std::istringstream & in, bool orient) {
    std::string path, ref, err;
    in >> path >> ref;
    image_u8 img;
    const bool ok = image_load(at(path), img, err, orient);
    std::ifstream f(at(path), std::ios::binary);
    const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)), {});
    image_u8 mem;
    std::string why;
    CHECK(image_read(bytes, mem, why, orient) == ok && mem.w == img.w && mem.h == img.h && mem.px == img.px);
    return ref == "error" ? !ok : ok && same_u8(img, ref);
}

static void sweep_grid(const std::string & group, std::istringstream & in) {
    std::string rel;
    int lo = 0, hi = 0;
    in >> rel;
    const bool limits = (bool) (in >> lo >> hi);
    npy_array a;
    const bool ok = npy_load(at(rel), a) && a.descr == "<i4" && a.shape.size() == 2 && a.shape[1] == 4;
    if (!ok) record(group, false, rel);
    for (size_t i = 0; ok && i < a.shape[0]; i++) {
        const int32_t * r = a.as<int32_t>() + i * 4;
        int cols = 0, rows = 0;
        if (limits) image_grid(r[0], r[1], cols, rows, lo, hi);
        else image_grid(r[0], r[1], cols, rows);
        record(group, cols == r[2] && rows == r[3], group + " " + std::to_string(r[0]) + "x" + std::to_string(r[1]));
    }
}

int main(int argc, char ** argv) {
    root = test_arg(argc, argv, 2) + "/image/";
    std::ifstream index(root + "index.txt");
    CHECK(index.good());
    for (std::string line; std::getline(index, line);) {
        std::istringstream in(line);
        std::string group, op;
        in >> group;
        op = group;
        if (group == "anchor") in >> op;   // the release run, through the same cases
        if (op.compare(0, 4, "grid") == 0) sweep_grid(group, in);
        else if (op == "resize") record(group, case_resize(in), line);
        else if (op == "pad") record(group, case_pad(in), line);
        else if (op.compare(0, 8, "pipeline") == 0) record(group, case_pipeline(in), line);
        else if (op == "normalize") record(group, case_normalize(in), line);
        else if (op == "decode_xfail") record(group, !case_decode(in, true), line + " (no longer differs: make it a decode case)");
        else if (op.compare(0, 6, "decode") == 0) record(group, case_decode(in, op != "decode_png_plain"), line);
        else record(group, false, line);
    }

    // without orientation every exif_* file gives the pixels it stores, those of exif_1
    int n_raw = 0;
    for (const char * f : { "exif_2", "exif_3", "exif_4", "exif_5", "exif_6", "exif_7", "exif_8", "exif_1_xmp_6", "exif_be_6",
                            "exif_two_segments_6" }) {
        image_u8 raw;
        std::string e;
        CHECK(image_load(root + "decode/" + f + ".jpg", raw, e, false) && same_u8(raw, "decode/exif_1.jpg.npy"));
        n_raw++;
    }
    for (const char * f : { "exif_2", "exif_3", "exif_4", "exif_5", "exif_6", "exif_7", "exif_8", "exif_9", "exif_after_idat", "exif_be_7",
                            "exif_be_long_8", "exif_byte_6", "exif_far_values_8", "exif_long_5", "exif_two_values_6", "exif_no_values_xmp_6" }) {
        image_u8 raw;
        std::string e;
        CHECK(image_load(root + "decode/" + f + ".png", raw, e, false) && same_u8(raw, "decode/exif_1.png.npy"));
        n_raw++;
    }
    printf("  %-13s %5d cases\n", "no orient", n_raw);

    image_u8 img, same;
    image_views v;
    std::string err;
    CHECK(!image_load(root + "no-such-file.png", img, err));
    CHECK(!image_load(root + "index.txt", img, err));
    img.w = img.h = 8;
    img.px.assign(8 * 8 * 3, 200);
    CHECK(!image_preprocess(img, { 1024, 512, true }, v, err));
    CHECK(!image_preprocess(img, image_mode(), v, err, 1, 9) && !image_preprocess(img, image_mode(), v, err, 3, 2));
    CHECK(!image_preprocess(image_u8(), image_mode(), v, err));
    CHECK(!image_resize(img, 0, 8, same, err));
    CHECK(image_resize(img, 5, 3, img, err) && img.w == 5 && img.h == 3 && img.px == std::vector<uint8_t>(5 * 3 * 3, 200));

    // the modes of DeepSeek-OCR's HF model card; the other models have base and gundam only
    const auto named = [](const char * name, bool all, int tile, image_mode want) {
        image_mode m = { 1, 1, false };
        return image_mode_named(name, all, tile, m) && m.base_size == want.base_size && m.image_size == want.image_size &&
               m.crop_mode == want.crop_mode;
    };
    image_mode m;
    CHECK(named("tiny", true, 640, { 512, 512, false }) && named("small", true, 640, { 640, 640, false }));
    CHECK(named("base", true, 640, { 1024, 1024, false }) && named("large", true, 640, { 1280, 1280, false }));
    CHECK(named("gundam", true, 640, { 1024, 640, true }));
    CHECK(named("base", false, 768, { 1024, 1024, false }) && named("gundam", false, 768, { 1024, 768, true }));
    CHECK(!image_mode_named("tiny", false, 768, m) && !image_mode_named("small", false, 640, m) && !image_mode_named("large", false, 640, m));
    CHECK(!image_mode_named("auto", true, 640, m) && !image_mode_named("Tiny", true, 640, m) && !image_mode_named("", true, 640, m));

    for (const auto & g : groups) printf("  %-13s %5d cases, %d failed\n", g.first.c_str(), g.second.first, g.second.second);
    return test_result("image");
}
