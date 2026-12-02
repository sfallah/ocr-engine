// Little-endian reader for the binary case files written by the tools.
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

struct bin_reader {
    FILE * f;
    explicit bin_reader(const std::string & path) : f(fopen(path.c_str(), "rb")) {}
    ~bin_reader() { if (f) fclose(f); }
    bool ok() const { return f != nullptr; }
    int32_t i32() { int32_t v = 0; if (fread(&v, 4, 1, f) != 1) v = 0; return v; }
    std::vector<int32_t> i32s() {
        std::vector<int32_t> v(i32());
        if (!v.empty() && fread(v.data(), 4, v.size(), f) != v.size()) v.clear();
        return v;
    }
    std::vector<int32_t> i32s(size_t n) {
        std::vector<int32_t> v(n);
        if (n && fread(v.data(), 4, n, f) != n) v.clear();
        return v;
    }
    std::vector<uint8_t> bytes(size_t n) {
        std::vector<uint8_t> v(n);
        if (n && fread(v.data(), 1, n, f) != n) v.clear();
        return v;
    }
};
