// Internals of the CUDA backend, shared by its .cu files.
#pragma once

#include "backend.h"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <unordered_map>
#include <utility>
#include <vector>

#define CUDA_CHECK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) eng::cuda_failed(e_, __FILE__, __LINE__, #x); } while (0)

namespace eng {

struct gpu {
    int                  dev = 0;
    int                  level = 0;         // __CUDA_ARCH__ of the kernels the driver chose for this card
    cudaStream_t         stream = nullptr;
    cudaEvent_t          t0 = nullptr, t1 = nullptr;
    bool                 pending = false;   // work queued since the last sync
    bool                 recording = false;
    cudaGraphExec_t      replay = nullptr;  // the last recorded ops
    std::vector<char *>  bufs;              // index = gbuf.id, slot 0 unused
    std::vector<uint32_t> free_ids;
    std::unordered_map<uint32_t, std::unordered_map<uint64_t, uint64_t>> packed;   // model files laid out anew: a tensor's offset in the file -> in the buffer
    double               last_ms = 0;
};

// An error of one call leaves the GPU as it was and throws gpu_error; after a sticky one every call fails, and the
// program ends. dead: it is sticky.
[[noreturn]] void cuda_failed(cudaError_t e, const char * file, int line, const char * call, bool dead = false);

// the stream ops queue their kernels on; the first op after a sync starts the timing of gpu_last_ms
inline cudaStream_t cuda_stream(gpu * g) {
    if (!g->pending) { CUDA_CHECK(cudaEventRecord(g->t0, g->stream)); g->pending = true; }
    return g->stream;
}

template <typename T = float> inline T * cuda_ptr(gpu * g, gbuf b) { return (T *) (g->bufs[b.id] + b.offset); }

// check a launch at once, so an error names the op that caused it
#define CUDA_LAUNCHED() CUDA_CHECK(cudaGetLastError())

// The matrix kernels on tensor cores need bf16 mma.sync and cp.async (compute capability 8.0). Code for older cards has
// neither and takes the kernels of plain f32 arithmetic, which stay below 48 KB of shared memory. OCR_MMA=0 takes them
// on any card. A tensor-core kernel launched on an older card traps.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define HAS_MMA 1
#else
#define HAS_MMA 0
#endif

inline bool tensor_cores(const gpu * g) {
    static const bool off = [] { const char * e = getenv("OCR_MMA"); return e && atoi(e) == 0; }();
    return g->level >= 800 && !off;
}

// PDL (programmatic dependent launch, Hopper and newer): a kernel launched with pdl_launch starts while the kernel
// before it ends, so its launch and set-up overlap that kernel's last blocks. It must call pdl_wait() before it
// touches memory, which returns once the kernel before has finished. Order and results do not change.
// What the kernel before wrote must not be read with __ldg or through a const __restrict__ pointer, which compiles to
// the same load (ld.global.nc): ptxas may move it in front of the wait. tests/cuda_pdl_loads.py looks for such loads.
__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

inline bool pdl_on(gpu * g) {   // OCR_PDL=0 turns it off
    static const bool off = [] { const char * e = getenv("OCR_PDL"); return e && atoi(e) == 0; }();
    return g->level >= 900 && !off;
}

template <typename... P, typename... A>
void pdl_launch(gpu * g, void (*k)(P...), dim3 grid, dim3 block, size_t smem, A &&... a) {
    cudaLaunchAttribute at;
    at.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t c = {};
    c.gridDim = grid;
    c.blockDim = block;
    c.dynamicSmemBytes = smem;
    c.stream = cuda_stream(g);
    c.attrs = &at;
    c.numAttrs = pdl_on(g) ? 1 : 0;
    CUDA_CHECK(cudaLaunchKernelEx(&c, k, std::forward<A>(a)...));
}

} // namespace eng
