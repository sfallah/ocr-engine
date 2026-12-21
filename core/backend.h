// What the host needs from the GPU. One backend is linked per build: Metal on macOS, CUDA on Linux.
// Ops are encoded in call order and run at the latest by gpu_sync. Tensors are f32, token-major [n][c];
// a buffer that holds one has rows8(n) rows, because the matrix kernels work on tiles of 8 rows.
#pragma once

#include "gguf.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>

namespace eng {

struct gpu;

struct gbuf {
    uint32_t id = 0;       // 0 = none
    uint64_t offset = 0;   // bytes
};

// a tensor of a mapped model file
struct gweight {
    gbuf     b;
    uint32_t type = 0;     // tensor_type
};

inline size_t rows8(size_t n) { return (n + 7) / 8 * 8; }

gpu * gpu_open(std::string & err);
void  gpu_close(gpu * g);
// what the bits of a result depend on besides the code: "cuda sm_89", "metal <device name>"
std::string gpu_arch(gpu * g);

// out of GPU memory, or a GPU job failed; what was allocated stays, and the ops encoded so far are of no use
struct gpu_error : std::runtime_error { using std::runtime_error::runtime_error; };
// After some errors the GPU cannot be used again in this process (CUDA's sticky errors: a kernel that read outside its
// memory, an assert, an ECC error). f is called with the error on the thread that met it, then the program ends.
void  gpu_on_fatal(std::function<void(const std::string &)> f);
extern std::atomic<int> gpu_fault_in;       // for tests: the n-th sync from now fails as a failed GPU job does; below 0: the next -n do
extern bool gpu_fault_fatal;                // for tests: and the GPU cannot go on
inline bool gpu_test_fault() {              // of the backends: whether this sync fails for a test
    const int n = gpu_fault_in;
    if (n == 0) return false;
    gpu_fault_in = n > 0 ? n - 1 : n + 1;
    return n < 0 || n == 1;
}

gbuf  gpu_alloc(gpu * g, size_t bytes);     // zeroed; throws gpu_error
gbuf  gpu_try_alloc(gpu * g, size_t bytes); // zeroed; none if out of memory
extern int gpu_fail_in;                     // for tests: the n-th allocation from now fails; below 0: the next -n do
void  gpu_free(gpu * g, gbuf b);            // nothing if it is free already
void  gpu_write(gpu * g, gbuf b, const void * src, size_t bytes);
void  gpu_read(gpu * g, gbuf b, void * dst, size_t bytes);   // syncs first
void  gpu_copy(gpu * g, gbuf from, gbuf to, size_t bytes);
void  gpu_sync(gpu * g);                    // run what was encoded and wait; throws gpu_error if it failed
double gpu_last_ms(const gpu * g);          // GPU time of the last sync

// The ops encoded between the two run as one replay (CUDA: a graph, updated in place when the ops repeat with new
// arguments); nothing in between may allocate, copy or sync. Metal encodes them as usual.
void  gpu_record_begin(gpu * g);
void  gpu_record_end(gpu * g);

// the whole file on the device, without a copy where the backend can; the file must stay open
gbuf  gpu_map(gpu * g, const gguf_file & f, std::string & err);
inline gweight gpu_tensor(gbuf file, const gguf_tensor & t) { return { { file.id, file.offset + t.offset }, t.type }; }   // of a file without block-quantized tensors
gweight gpu_tensor(gpu * g, gbuf file, const gguf_tensor & t);   // of any file: CUDA lays quantized ones out anew

// y[n][n_out] = x[n][n_in] W^T with W [n_out][n_in] as stored, bf16 or f32; n_in % 8 == 0, n_out % 64 == 0
void op_gemm(gpu * g, gbuf x, gweight w, gbuf y, uint32_t n, uint32_t n_in, uint32_t n_out);

// per row over c values, c % 32 == 0; gamma and beta are f32 vectors
void op_layernorm(gpu * g, gbuf x, gweight gamma, gweight beta, gbuf y, uint32_t n, uint32_t c, float eps);
void op_rmsnorm(gpu * g, gbuf x, gweight gamma, gbuf y, uint32_t n, uint32_t c, float eps);

enum act_kind : uint32_t { ACT_NONE, ACT_GELU_ERF, ACT_QUICK_GELU, ACT_SILU };

// elementwise over [n][c], c % 4 == 0, in place allowed; bias is an f32 vector or none (id 0)
void op_bias_act(gpu * g, gbuf x, gweight bias, gbuf y, uint32_t n, uint32_t c, act_kind act);   // y = act(x + bias)
void op_bias_add(gpu * g, gbuf x, gweight bias, gbuf r, gbuf y, uint32_t n, uint32_t c);         // y = r + (x + bias)

} // namespace eng
