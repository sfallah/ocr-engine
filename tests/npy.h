// Reads .npy reference dumps (C order, little endian) for the tests.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct npy_array {
    std::string          descr;   // "<f4", "<i4", "<i8", "|u1", ...
    std::vector<size_t>  shape;
    std::vector<uint8_t> data;

    size_t count() const { size_t n = 1; for (auto d : shape) n *= d; return n; }
    template <typename T> const T * as() const { return (const T *) data.data(); }
};

static inline bool npy_load(const std::string & path, npy_array & a) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) return false;
    uint8_t h[12];
    bool ok = fread(h, 1, 10, f) == 10 && memcmp(h, "\x93NUMPY", 6) == 0;
    size_t hlen = 0;
    if (ok && h[6] == 1) {
        hlen = h[8] | (h[9] << 8);
    } else if (ok) {
        ok = fread(h + 10, 1, 2, f) == 2;
        hlen = h[8] | (h[9] << 8) | (h[10] << 16) | ((size_t) h[11] << 24);
    }
    std::string hdr(hlen, '\0');
    ok = ok && fread(&hdr[0], 1, hlen, f) == hlen;
    const size_t d = hdr.find("'descr': '"), s = hdr.find("'shape': (");
    ok = ok && d != std::string::npos && s != std::string::npos && hdr.find("'fortran_order': False") != std::string::npos;
    if (ok) {
        a.descr = hdr.substr(d + 10, hdr.find('\'', d + 10) - d - 10);
        a.shape.clear();
        const char * p = hdr.c_str() + s + 10;
        while (*p && *p != ')') {
            char * end;
            const unsigned long long v = strtoull(p, &end, 10);
            if (end == p) { p++; continue; }
            a.shape.push_back(v);
            p = end;
        }
        const size_t item = a.descr.size() >= 3 ? (size_t) atoi(a.descr.c_str() + 2) : 0;
        a.data.resize(a.count() * item);
        ok = item > 0 && a.descr[0] != '>' && fread(a.data.data(), 1, a.data.size(), f) == a.data.size();
    }
    fclose(f);
    return ok;
}
