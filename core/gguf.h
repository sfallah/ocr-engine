// Read-only GGUF v3: the file is mapped, tensors and metadata are views into the mapping.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace eng {

enum gguf_type : uint32_t {
    GGUF_U8, GGUF_I8, GGUF_U16, GGUF_I16, GGUF_U32, GGUF_I32, GGUF_F32, GGUF_BOOL, GGUF_STR, GGUF_ARR, GGUF_U64, GGUF_I64, GGUF_F64,
};

enum tensor_type : uint32_t { TENSOR_F32 = 0, TENSOR_F16 = 1, TENSOR_Q5_0 = 6, TENSOR_Q5_1 = 7, TENSOR_Q8_0 = 8, TENSOR_Q4_K = 12, TENSOR_Q5_K = 13, TENSOR_Q6_K = 14, TENSOR_BF16 = 30 };

struct gguf_tensor {
    const uint8_t * data = nullptr;
    uint64_t        offset = 0;      // from the start of the file
    uint32_t        type = 0;
    std::vector<uint64_t> dims;      // dims[0] is the fastest axis; no trailing 1

    uint64_t count() const { uint64_t n = 1; for (auto d : dims) n *= d; return n; }
};

struct gguf_kv {
    uint32_t        type = 0;
    uint32_t        elem_type = 0;   // arrays only
    uint64_t        count = 0;       // arrays only
    const uint8_t * data = nullptr;  // the value, or the first array element
};

class gguf_file {
public:
    gguf_file() = default;
    ~gguf_file();
    gguf_file(const gguf_file &) = delete;
    gguf_file & operator=(const gguf_file &) = delete;

    bool open(const std::string & path, std::string & err);

    const gguf_tensor * tensor(const std::string & name) const;
    const gguf_kv *     kv(const std::string & key) const;

    // any integer or bool value, widened
    bool get_int(const std::string & key, int64_t & v) const;
    bool get_f32(const std::string & key, float & v) const;
    bool get_str(const std::string & key, std::string_view & v) const;
    // array of strings, as views into the mapping
    bool get_strs(const std::string & key, std::vector<std::string_view> & v) const;
    // array of fixed-size scalars of exactly this type; nullptr if missing or of another type
    const uint8_t * get_arr(const std::string & key, gguf_type elem, uint64_t & n) const;

    const uint8_t * base() const { return base_; }
    size_t          size() const { return size_; }
    size_t          data_offset() const { return data_; }   // where the tensor data starts in the file
    size_t          kv_end() const { return kv_end_; }      // the keys are the bytes from 24 to here
    const std::unordered_map<std::string, gguf_tensor> & tensors() const { return tensors_; }

private:
    const uint8_t * base_ = nullptr;
    size_t          size_ = 0, data_ = 0, kv_end_ = 0;
    std::unordered_map<std::string, gguf_tensor> tensors_;
    std::unordered_map<std::string, gguf_kv>     kvs_;
};

// bf16 is the upper half of an f32
inline float bf16_to_f32(uint16_t v) {
    union { uint32_t u; float f; } x = { (uint32_t) v << 16 };
    return x.f;
}

} // namespace eng
