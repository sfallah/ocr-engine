#include "gguf.h"
#include "quant.h"

#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace eng {

namespace {

const size_t scalar_size[] = { 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8 };

// bytes of a tensor's data: 0 for a type the engine does not read, UINT64_MAX past 64 bits
uint64_t tensor_bytes(const gguf_tensor & t) {
    uint64_t n = 1, b = 0;
    for (uint64_t d : t.dims) if (__builtin_mul_overflow(n, d, &n)) return UINT64_MAX;
    switch (t.type) {
        case TENSOR_F32: return __builtin_mul_overflow(n, 4, &b) ? UINT64_MAX : b;
        case TENSOR_F16: case TENSOR_BF16: return __builtin_mul_overflow(n, 2, &b) ? UINT64_MAX : b;
        default: break;
    }
    const quant_format f = quant_format_of(t.type);
    return __builtin_mul_overflow(n / (f.n ? f.n : 1), f.bytes, &b) ? UINT64_MAX : b;   // bytes is 0 too
}

struct cursor {
    const uint8_t * base;
    size_t          size;
    size_t          pos;
    bool            ok = true;

    bool need(size_t n) {
        if (!ok || n > size - pos) { ok = false; return false; }
        return true;
    }
    template <typename T> T rd() {
        T v{};
        if (need(sizeof(T))) { memcpy(&v, base + pos, sizeof(T)); pos += sizeof(T); }
        return v;
    }
    std::string_view str() {
        const uint64_t n = rd<uint64_t>();
        if (!need(n)) return {};
        std::string_view s((const char *) base + pos, n);
        pos += n;
        return s;
    }
    void skip(uint32_t type) {
        if (type == GGUF_STR) { str(); return; }
        if (type > GGUF_F64 || type == GGUF_ARR) { ok = false; return; }
        if (need(scalar_size[type])) pos += scalar_size[type];
    }
};

} // namespace

gguf_file::~gguf_file() {
    if (base_) munmap((void *) base_, size_);
}

bool gguf_file::open(const std::string & path, std::string & err) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { err = "cannot open " + path; return false; }
    struct stat st;
    fstat(fd, &st);
    void * m = mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (m == MAP_FAILED) { err = "cannot map " + path; return false; }
    base_ = (const uint8_t *) m;
    size_ = st.st_size;

    cursor c{ base_, size_, 0 };
    if (!c.need(8) || memcmp(base_, "GGUF", 4) != 0) { err = path + ": not a GGUF file"; return false; }
    c.pos = 4;
    if (c.rd<uint32_t>() != 3) { err = path + ": only GGUF version 3 is supported"; return false; }
    const uint64_t n_tensors = c.rd<uint64_t>(), n_kv = c.rd<uint64_t>();

    for (uint64_t i = 0; i < n_kv && c.ok; i++) {
        const std::string key(c.str());
        gguf_kv kv;
        kv.type = c.rd<uint32_t>();
        if (kv.type == GGUF_ARR) {
            kv.elem_type = c.rd<uint32_t>();
            kv.count = c.rd<uint64_t>();
            kv.data = base_ + c.pos;
            if (kv.elem_type == GGUF_STR) {
                for (uint64_t j = 0; j < kv.count && c.ok; j++) c.str();
            } else if (kv.elem_type <= GGUF_F64 && kv.elem_type != GGUF_ARR && kv.count <= (size_ - c.pos) / scalar_size[kv.elem_type] &&
                       c.need(kv.count * scalar_size[kv.elem_type])) {
                c.pos += kv.count * scalar_size[kv.elem_type];
            } else {
                c.ok = false;
            }
        } else {
            kv.data = base_ + c.pos;
            c.skip(kv.type);
        }
        kvs_.emplace(key, kv);
    }
    kv_end_ = c.pos;

    struct info { std::string name; gguf_tensor t; };
    std::vector<info> infos;
    for (uint64_t i = 0; i < n_tensors && c.ok; i++) {
        info in;
        in.name = std::string(c.str());
        const uint32_t nd = c.rd<uint32_t>();
        for (uint32_t d = 0; d < nd && c.ok; d++) in.t.dims.push_back(c.rd<uint64_t>());
        while (in.t.dims.size() > 1 && in.t.dims.back() == 1) in.t.dims.pop_back();   // llama.cpp v1.2.0 writes every tensor with four
        in.t.type = c.rd<uint32_t>();
        in.t.offset = c.rd<uint64_t>();
        infos.push_back(std::move(in));
    }
    if (!c.ok) { err = path + ": truncated or malformed header"; return false; }

    int64_t align = 32;
    get_int("general.alignment", align);
    if (align <= 0 || align > (1 << 20) || (align & (align - 1))) { err = path + ": general.alignment is not a power of two"; return false; }
    const size_t data = (c.pos + align - 1) / align * align;
    data_ = data;
    for (auto & in : infos) {
        const uint32_t block = quant_format_of(in.t.type).n;
        if (block && (in.t.dims.empty() || in.t.dims[0] == 0 || in.t.dims[0] % block)) { err = path + ": the rows of tensor " + in.name + " are not whole blocks"; return false; }
        const uint64_t bytes = tensor_bytes(in.t);
        if (data > size_ || in.t.offset > size_ - data || bytes > size_ - data - in.t.offset) {
            err = path + ": tensor " + in.name + " lies outside the file";
            return false;
        }
        in.t.offset += data;
        in.t.data = base_ + in.t.offset;
        tensors_.emplace(std::move(in.name), std::move(in.t));
    }
    return true;
}

const gguf_tensor * gguf_file::tensor(const std::string & name) const {
    const auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

const gguf_kv * gguf_file::kv(const std::string & key) const {
    const auto it = kvs_.find(key);
    return it == kvs_.end() ? nullptr : &it->second;
}

bool gguf_file::get_int(const std::string & key, int64_t & v) const {
    const gguf_kv * k = kv(key);
    if (!k) return false;
    switch (k->type) {
        case GGUF_U8: case GGUF_BOOL: v = *k->data; return true;
        case GGUF_I8:  v = (int8_t) *k->data; return true;
        case GGUF_U16: { uint16_t x; memcpy(&x, k->data, 2); v = x; return true; }
        case GGUF_I16: { int16_t  x; memcpy(&x, k->data, 2); v = x; return true; }
        case GGUF_U32: { uint32_t x; memcpy(&x, k->data, 4); v = x; return true; }
        case GGUF_I32: { int32_t  x; memcpy(&x, k->data, 4); v = x; return true; }
        case GGUF_U64: { uint64_t x; memcpy(&x, k->data, 8); v = (int64_t) x; return true; }
        case GGUF_I64: memcpy(&v, k->data, 8); return true;
        default: return false;
    }
}

bool gguf_file::get_f32(const std::string & key, float & v) const {
    const gguf_kv * k = kv(key);
    if (!k || k->type != GGUF_F32) return false;
    memcpy(&v, k->data, 4);
    return true;
}

bool gguf_file::get_str(const std::string & key, std::string_view & v) const {
    const gguf_kv * k = kv(key);
    if (!k || k->type != GGUF_STR) return false;
    uint64_t n;
    memcpy(&n, k->data, 8);
    v = std::string_view((const char *) k->data + 8, n);
    return true;
}

bool gguf_file::get_strs(const std::string & key, std::vector<std::string_view> & v) const {
    const gguf_kv * k = kv(key);
    if (!k || k->type != GGUF_ARR || k->elem_type != GGUF_STR) return false;
    v.clear();
    v.reserve(k->count);
    const uint8_t * p = k->data;
    for (uint64_t i = 0; i < k->count; i++) {
        uint64_t n;
        memcpy(&n, p, 8);
        v.emplace_back((const char *) p + 8, n);
        p += 8 + n;
    }
    return true;
}

const uint8_t * gguf_file::get_arr(const std::string & key, gguf_type elem, uint64_t & n) const {
    const gguf_kv * k = kv(key);
    if (!k || k->type != GGUF_ARR || k->elem_type != elem) return nullptr;
    n = k->count;
    return k->data;
}

} // namespace eng
