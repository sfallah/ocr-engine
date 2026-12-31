// The CUDA backend: buffers, the model files on the device, and the shared ops of backend.h.
#include "cuda_ctx.h"
#include "quant.h"

#include <algorithm>
#include <cstring>
#include <thread>

namespace eng {

static __global__ void k_level(int * level) {
#ifdef __CUDA_ARCH__
    *level = __CUDA_ARCH__;
#endif
}

std::string gpu_arch(gpu * g) {
    cudaDeviceProp p;
    CUDA_CHECK(cudaGetDeviceProperties(&p, g->dev));
    return "cuda sm_" + std::to_string(p.major * 10 + p.minor) + (p.major >= 8 && !tensor_cores(g) ? " fma" : "");
}

gpu * gpu_open(std::string & err) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) { err = "no CUDA device"; return nullptr; }
    gpu * g = new gpu;
    CUDA_CHECK(cudaSetDevice(g->dev));
    CUDA_CHECK(cudaStreamCreateWithFlags(&g->stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreate(&g->t0));
    CUDA_CHECK(cudaEventCreate(&g->t1));
    g->bufs.push_back(nullptr);
    int * level;
    CUDA_CHECK(cudaMalloc(&level, sizeof(int)));
    k_level<<<1, 1, 0, g->stream>>>(level);
    CUDA_LAUNCHED();
    CUDA_CHECK(cudaMemcpyAsync(&g->level, level, sizeof(int), cudaMemcpyDeviceToHost, g->stream));
    CUDA_CHECK(cudaStreamSynchronize(g->stream));
    CUDA_CHECK(cudaFree(level));
    return g;
}

void gpu_close(gpu * g) {
    if (!g) return;
    gpu_sync(g);
    if (g->replay) cudaGraphExecDestroy(g->replay);
    for (char * p : g->bufs) if (p) cudaFree(p);
    cudaEventDestroy(g->t0);
    cudaEventDestroy(g->t1);
    cudaStreamDestroy(g->stream);
    delete g;
}

static gbuf add_buffer(gpu * g, char * p) {
    if (!g->free_ids.empty()) {
        const uint32_t id = g->free_ids.back();
        g->free_ids.pop_back();
        g->bufs[id] = p;
        return { id, 0 };
    }
    g->bufs.push_back(p);
    return { (uint32_t) g->bufs.size() - 1, 0 };
}

int gpu_fail_in = 0;
std::atomic<int> gpu_fault_in{0};
bool gpu_fault_fatal = false;
static std::function<void(const std::string &)> on_fatal;
static thread_local gpu * capturing = nullptr;

void gpu_on_fatal(std::function<void(const std::string &)> f) { on_fatal = std::move(f); }

void cuda_failed(cudaError_t e, const char * file, int line, const char * call, bool dead) {
    const std::string why = std::string("CUDA error: ") + cudaGetErrorString(e) + " in " + call + " at " + file + ":" + std::to_string(line);
    cudaGetLastError();
    // a recording the error broke off ends, and nothing recorded before is replayed
    if (gpu * g = capturing) {
        capturing = nullptr;
        g->recording = false;
        cudaGraph_t graph = nullptr;
        if (cudaStreamEndCapture(g->stream, &graph) == cudaSuccess && graph) cudaGraphDestroy(graph);
        if (g->replay) cudaGraphExecDestroy(g->replay);
        g->replay = nullptr;
        cudaGetLastError();
    }
    if (!dead && cudaDeviceSynchronize() == cudaSuccess) throw gpu_error(why);
    fprintf(stderr, "%s; the GPU cannot go on\n", why.c_str());
    if (on_fatal) on_fatal(why);
    abort();
}

gbuf gpu_try_alloc(gpu * g, size_t bytes) {
    if (gpu_fail_in < 0 ? gpu_fail_in++ : gpu_fail_in && --gpu_fail_in == 0) return {};
    gpu_sync(g);   // first: it can throw
    char * p = nullptr;
    if (cudaMalloc(&p, bytes ? bytes : 16) != cudaSuccess) { cudaGetLastError(); return {}; }
    CUDA_CHECK(cudaMemsetAsync(p, 0, bytes ? bytes : 16, g->stream));
    CUDA_CHECK(cudaStreamSynchronize(g->stream));
    return add_buffer(g, p);
}

gbuf gpu_alloc(gpu * g, size_t bytes) {
    const gbuf b = gpu_try_alloc(g, bytes);
    if (!b.id) throw gpu_error("not enough GPU memory for a buffer of " + std::to_string(bytes) + " bytes");
    return b;
}

void gpu_free(gpu * g, gbuf b) {
    if (b.id == 0 || !g->bufs[b.id]) return;
    gpu_sync(g);
    CUDA_CHECK(cudaFree(g->bufs[b.id]));
    g->bufs[b.id] = nullptr;
    g->packed.erase(b.id);
    g->free_ids.push_back(b.id);
}

void gpu_write(gpu * g, gbuf b, const void * src, size_t bytes) {
    gpu_sync(g);
    CUDA_CHECK(cudaMemcpyAsync(cuda_ptr<char>(g, b), src, bytes, cudaMemcpyHostToDevice, g->stream));
    CUDA_CHECK(cudaStreamSynchronize(g->stream));
}

void gpu_read(gpu * g, gbuf b, void * dst, size_t bytes) {
    gpu_sync(g);
    CUDA_CHECK(cudaMemcpyAsync(dst, cuda_ptr<char>(g, b), bytes, cudaMemcpyDeviceToHost, g->stream));
    CUDA_CHECK(cudaStreamSynchronize(g->stream));
}

void gpu_copy(gpu * g, gbuf from, gbuf to, size_t bytes) {
    gpu_sync(g);
    CUDA_CHECK(cudaMemcpyAsync(cuda_ptr<char>(g, to), cuda_ptr<char>(g, from), bytes, cudaMemcpyDeviceToDevice, cuda_stream(g)));
}

void gpu_record_begin(gpu * g) {
    cuda_stream(g);   // the timing event stays outside the graph
    CUDA_CHECK(cudaStreamBeginCapture(g->stream, cudaStreamCaptureModeThreadLocal));
    g->recording = true;
    capturing = g;
}

void gpu_record_end(gpu * g) {
    cudaGraph_t graph;
    CUDA_CHECK(cudaStreamEndCapture(g->stream, &graph));
    g->recording = false;
    capturing = nullptr;
    cudaGraphExecUpdateResultInfo info;
    if (g->replay && cudaGraphExecUpdate(g->replay, graph, &info) != cudaSuccess) {
        cudaGetLastError();
        CUDA_CHECK(cudaGraphExecDestroy(g->replay));
        g->replay = nullptr;
    }
    if (!g->replay) CUDA_CHECK(cudaGraphInstantiate(&g->replay, graph, 0));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaGraphLaunch(g->replay, g->stream));
}

void gpu_sync(gpu * g) {
    if (g->recording) { fprintf(stderr, "a sync, copy or allocation while ops are recorded\n"); abort(); }
    if (!g->pending) return;
    CUDA_CHECK(cudaEventRecord(g->t1, g->stream));
    CUDA_CHECK(cudaEventSynchronize(g->t1));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, g->t0, g->t1));
    g->last_ms = ms;
    g->pending = false;
    if (gpu_test_fault()) cuda_failed(cudaErrorLaunchFailure, __FILE__, __LINE__, "a fault for a test", gpu_fault_fatal);
}

double gpu_last_ms(const gpu * g) { return g->last_ms; }

// A file with block-quantized tensors: their rows as quant_pack_row lays them out, each tensor on 128 bytes
static gbuf map_packed(gpu * g, const gguf_file & f, std::string & err) {
    size_t CHUNK = 64u << 20;
    std::vector<const gguf_tensor *> ts;
    // a tensor the engine does not read stays out: its size is unknown, and who needs it reports its type
    for (const auto & t : f.tensors()) {
        const uint32_t type = t.second.type;
        if (type == TENSOR_F32 || type == TENSOR_F16 || type == TENSOR_BF16 || quant_format_of(type).n) ts.push_back(&t.second);
    }
    std::sort(ts.begin(), ts.end(), [](const gguf_tensor * a, const gguf_tensor * b) { return a->offset < b->offset; });
    struct place { size_t at, row_in, row_out, rows; };
    std::vector<place> ps;
    size_t total = 0;
    std::unordered_map<uint64_t, uint64_t> at;
    for (const gguf_tensor * t : ts) {
        const quant_format q = quant_format_of(t->type);
        place p = { total, 0, 0, 1 };
        if (q.n) {
            p.row_in = t->dims[0] / q.n * q.bytes; p.row_out = quant_packed_bytes(t->type, t->dims[0]); p.rows = t->count() / t->dims[0];
        } else {
            p.row_in = p.row_out = t->count() * (t->type == TENSOR_F32 ? 4 : 2);
        }
        if (q.n) CHUNK = std::max(CHUNK, p.row_out);
        at[t->offset] = total;
        ps.push_back(p);
        total += (p.rows * p.row_out + 127) / 128 * 128;
    }
    char * d = nullptr, * host = nullptr;
    if (cudaMalloc(&d, total) != cudaSuccess) { cudaGetLastError(); err = "not enough device memory for the model file"; return {}; }
    if (cudaMallocHost(&host, CHUNK) != cudaSuccess) { cudaGetLastError(); cudaFree(d); err = "not enough host memory to load the model file"; return {}; }
    gpu_sync(g);
    const size_t n_thread = std::min<size_t>(8, std::max(1u, std::thread::hardware_concurrency()));
    for (size_t i = 0; i < ts.size(); i++) {
        const place & p = ps[i];
        const bool block = quant_format_of(ts[i]->type).n;
        if (!block) {
            CUDA_CHECK(cudaMemcpyAsync(d + p.at, ts[i]->data, p.row_in, cudaMemcpyHostToDevice, g->stream));
            CUDA_CHECK(cudaStreamSynchronize(g->stream));
            continue;
        }
        const size_t per = CHUNK / p.row_out;
        for (size_t r0 = 0; r0 < p.rows; r0 += per) {
            const size_t rows = std::min(per, p.rows - r0), part = (rows + n_thread - 1) / n_thread;
            const auto pack = [&](size_t k) {
                for (size_t r = k * part; r < std::min(rows, (k + 1) * part); r++) quant_pack_row(ts[i]->type, ts[i]->data + (r0 + r) * p.row_in, (uint8_t *) host + r * p.row_out, ts[i]->dims[0]);
            };
            std::vector<std::thread> pool;
            for (size_t k = 1; k < n_thread && rows >= 1024; k++) pool.emplace_back(pack, k);
            if (pool.empty()) for (size_t k = 0; k < n_thread; k++) pack(k);
            else pack(0);
            for (std::thread & t : pool) t.join();
            CUDA_CHECK(cudaMemcpyAsync(d + p.at + r0 * p.row_out, host, rows * p.row_out, cudaMemcpyHostToDevice, g->stream));
            CUDA_CHECK(cudaStreamSynchronize(g->stream));
        }
    }
    CUDA_CHECK(cudaFreeHost(host));
    const gbuf b = add_buffer(g, d);
    g->packed[b.id] = std::move(at);
    return b;
}

gweight gpu_tensor(gpu * g, gbuf file, const gguf_tensor & t) {
    const auto p = g->packed.find(file.id);
    return { { file.id, p != g->packed.end() ? p->second.at(t.offset) : file.offset + t.offset }, t.type };
}

// a copy: the device cannot read the host mapping at full speed. Copies and fills go through the backend's stream:
// a pageable cudaMemcpy on the legacy stream may return before its DMA is done and is not ordered with it.
gbuf gpu_map(gpu * g, const gguf_file & f, std::string & err) {
    for (const auto & t : f.tensors()) if (quant_format_of(t.second.type).n) return map_packed(g, f, err);
    // the tensors of a file share one offset mod 32 or more; the file goes where they start on 128 bytes, since the
    // GB10 streams weights 3 % slower half a line off and 35 % slower at 32 or 96
    const size_t pad = (128 - f.data_offset() % 128) % 128;
    char * p = nullptr;
    if (cudaMalloc(&p, pad + f.size()) != cudaSuccess) { cudaGetLastError(); err = "not enough device memory for the model file"; return {}; }
    // On the GB10 the copy of a mapping with only some pages in place (the header that was read) runs at 0.3 GB/s;
    // with every page in place it runs at full speed.
    volatile uint8_t sink = 0;
    for (size_t i = 0; i < f.size(); i += 4096) sink += ((const uint8_t *) f.base())[i];
    gpu_sync(g);
    CUDA_CHECK(cudaMemcpyAsync(p + pad, f.base(), f.size(), cudaMemcpyHostToDevice, g->stream));
    CUDA_CHECK(cudaStreamSynchronize(g->stream));
    gbuf b = add_buffer(g, p);
    b.offset = pad;
    return b;
}

// ---- shared ops but the GEMM (gemm.cu). Reference regime: weights as stored, f32 activations and accumulation,
// every reduction in an order that depends only on the shape.

// one warp per row: lane l sums its consecutive c / 32 values in order, then the 32 lanes by a butterfly
__device__ inline float warp_sum(float s) {
    for (int m = 16; m; m >>= 1) s += __shfl_xor_sync(0xffffffffu, s, m);
    return s;
}

__global__ void k_layernorm(const float * X, const float * G, const float * B, float * Y, uint32_t c, float eps) {
    const uint32_t per = c / 32, o = threadIdx.x * per;
    const float * x = X + (size_t) blockIdx.x * c + o;
    float * y = Y + (size_t) blockIdx.x * c + o;
    float s = 0;
    for (uint32_t i = 0; i < per; ++i) s += x[i];
    const float mean = warp_sum(s) / c;
    float v = 0;
    for (uint32_t i = 0; i < per; ++i) { const float t = x[i] - mean; v += t * t; }
    const float inv = 1.0f / sqrtf(warp_sum(v) / c + eps);
    for (uint32_t i = 0; i < per; ++i) y[i] = (x[i] - mean) * inv * G[o + i] + B[o + i];
}

__global__ void k_rmsnorm(const float * X, const float * G, float * Y, uint32_t c, float eps) {
    const uint32_t per = c / 32, o = threadIdx.x * per;
    const float * x = X + (size_t) blockIdx.x * c + o;
    float * y = Y + (size_t) blockIdx.x * c + o;
    float s = 0;
    for (uint32_t i = 0; i < per; ++i) s += x[i] * x[i];
    const float inv = 1.0f / sqrtf(warp_sum(s) / c + eps);
    for (uint32_t i = 0; i < per; ++i) y[i] = x[i] * inv * G[o + i];
}

// Rows of a multiple of 128 values, up to 2048: 8 rows a block, lane l holds float4 l, l + 32, ... of its row in
// registers, and sums them in that order before the butterfly.
constexpr int LN_V = 16;

__global__ void __launch_bounds__(256) k_layernorm4(const float4 * X, const float4 * G, const float4 * B, float4 * Y, uint32_t n, uint32_t c, float eps) {
    const uint32_t r = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32, c4 = c / 4, per = c4 / 32;
    if (r >= n) return;
    const float4 * x = X + (size_t) r * c4;
    float4 v[LN_V];
    float s = 0;
    #pragma unroll
    for (int i = 0; i < LN_V; ++i) {
        if (i < (int) per) { v[i] = x[lane + 32 * i]; s += v[i].x; s += v[i].y; s += v[i].z; s += v[i].w; }
    }
    const float mean = warp_sum(s) / c;
    float q = 0;
    #pragma unroll
    for (int i = 0; i < LN_V; ++i) {
        if (i < (int) per) {
            v[i].x -= mean; v[i].y -= mean; v[i].z -= mean; v[i].w -= mean;
            q += v[i].x * v[i].x; q += v[i].y * v[i].y; q += v[i].z * v[i].z; q += v[i].w * v[i].w;
        }
    }
    const float inv = 1.0f / sqrtf(warp_sum(q) / c + eps);
    float4 * y = Y + (size_t) r * c4;
    #pragma unroll
    for (int i = 0; i < LN_V; ++i) {
        if (i < (int) per) {
            const float4 gm = G[lane + 32 * i], bt = B[lane + 32 * i];
            y[lane + 32 * i] = make_float4(v[i].x * inv * gm.x + bt.x, v[i].y * inv * gm.y + bt.y, v[i].z * inv * gm.z + bt.z, v[i].w * inv * gm.w + bt.w);
        }
    }
}

void op_layernorm(gpu * g, gbuf x, gweight gamma, gweight beta, gbuf y, uint32_t n, uint32_t c, float eps) {
    if (c % 128 == 0 && c / 128 <= LN_V) {
        k_layernorm4<<<(n + 7) / 8, 256, 0, cuda_stream(g)>>>(cuda_ptr<float4>(g, x), cuda_ptr<float4>(g, gamma.b), cuda_ptr<float4>(g, beta.b), cuda_ptr<float4>(g, y), n, c, eps);
    } else {
        k_layernorm<<<n, 32, 0, cuda_stream(g)>>>(cuda_ptr(g, x), cuda_ptr(g, gamma.b), cuda_ptr(g, beta.b), cuda_ptr(g, y), c, eps);
    }
    CUDA_LAUNCHED();
}

void op_rmsnorm(gpu * g, gbuf x, gweight gamma, gbuf y, uint32_t n, uint32_t c, float eps) {
    k_rmsnorm<<<n, 32, 0, cuda_stream(g)>>>(cuda_ptr(g, x), cuda_ptr(g, gamma.b), cuda_ptr(g, y), c, eps);
    CUDA_LAUNCHED();
}

__device__ inline float activate(float x, uint32_t act) {
    switch (act) {
        case ACT_GELU_ERF:   return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
        case ACT_QUICK_GELU: return x / (1.0f + expf(-1.702f * x));
        case ACT_SILU:       return x / (1.0f + expf(-x));
        default:             return x;
    }
}

// elementwise over float4; c % 4 == 0
__global__ void k_bias_act(const float4 * X, const float4 * bias, float4 * Y, size_t total, uint32_t c4, uint32_t act) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float4 x = X[i];
    if (bias) { const float4 b = bias[i % c4]; x.x += b.x; x.y += b.y; x.z += b.z; x.w += b.w; }
    Y[i] = make_float4(activate(x.x, act), activate(x.y, act), activate(x.z, act), activate(x.w, act));
}

__global__ void k_bias_add(const float4 * X, const float4 * bias, const float4 * R, float4 * Y, size_t total, uint32_t c4) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float4 x = X[i];
    if (bias) { const float4 b = bias[i % c4]; x.x += b.x; x.y += b.y; x.z += b.z; x.w += b.w; }
    const float4 r = R[i];
    Y[i] = make_float4(r.x + x.x, r.y + x.y, r.z + x.z, r.w + x.w);
}

void op_bias_act(gpu * g, gbuf x, gweight bias, gbuf y, uint32_t n, uint32_t c, act_kind act) {
    const size_t total = (size_t) n * c / 4;
    k_bias_act<<<(unsigned) ((total + 255) / 256), 256, 0, cuda_stream(g)>>>(cuda_ptr<float4>(g, x), bias.b.id ? cuda_ptr<float4>(g, bias.b) : nullptr, cuda_ptr<float4>(g, y),
                                                                            total, c / 4, act);
    CUDA_LAUNCHED();
}

void op_bias_add(gpu * g, gbuf x, gweight bias, gbuf r, gbuf y, uint32_t n, uint32_t c) {
    const size_t total = (size_t) n * c / 4;
    k_bias_add<<<(unsigned) ((total + 255) / 256), 256, 0, cuda_stream(g)>>>(cuda_ptr<float4>(g, x), bias.b.id ? cuda_ptr<float4>(g, bias.b) : nullptr, cuda_ptr<float4>(g, r),
                                                                            cuda_ptr<float4>(g, y), total, c / 4);
    CUDA_LAUNCHED();
}

} // namespace eng
