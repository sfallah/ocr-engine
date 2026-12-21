#include "metal_ctx.h"

#include <cstdio>
#include <cstdlib>
#include <mach/vm_page_size.h>

namespace eng {

// kernels/*.metal
static const std::unordered_map<std::string, const char *> kernel_source = {
#include "kernels.inc"
};

std::string gpu_arch(gpu * g) { return std::string("metal ") + [g->dev.name UTF8String]; }

gpu * gpu_open(std::string & err) {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) { err = "no Metal device"; return nullptr; }
    gpu * g = new gpu;
    g->dev = dev;
    g->queue = [dev newCommandQueue];
    g->bufs.push_back(nil);
    return g;
}

void gpu_close(gpu * g) {
    if (!g) return;
    gpu_sync(g);
    delete g;
}

static gbuf add_buffer(gpu * g, id<MTLBuffer> b) {
    if (!g->free_ids.empty()) {
        const uint32_t id = g->free_ids.back();
        g->free_ids.pop_back();
        g->bufs[id] = b;
        return { id, 0 };
    }
    g->bufs.push_back(b);
    return { (uint32_t) g->bufs.size() - 1, 0 };
}

int gpu_fail_in = 0;
std::atomic<int> gpu_fault_in{0};
bool gpu_fault_fatal = false;
static std::function<void(const std::string &)> on_fatal;

void gpu_on_fatal(std::function<void(const std::string &)> f) { on_fatal = std::move(f); }

gbuf gpu_try_alloc(gpu * g, size_t bytes) {
    if (gpu_fail_in < 0 ? gpu_fail_in++ : gpu_fail_in && --gpu_fail_in == 0) return {};
    // past this size the system swaps before it refuses
    if (g->dev.currentAllocatedSize + bytes > g->dev.recommendedMaxWorkingSetSize) return {};
    id<MTLBuffer> b = [g->dev newBufferWithLength:bytes ? bytes : 16 options:MTLResourceStorageModeShared];
    return b ? add_buffer(g, b) : gbuf{};
}

gbuf gpu_alloc(gpu * g, size_t bytes) {
    const gbuf b = gpu_try_alloc(g, bytes);
    if (!b.id) throw gpu_error("not enough GPU memory for a buffer of " + std::to_string(bytes) + " bytes");
    return b;
}

void gpu_free(gpu * g, gbuf b) {
    if (b.id == 0 || !g->bufs[b.id]) return;
    gpu_sync(g);
    g->bufs[b.id] = nil;
    g->free_ids.push_back(b.id);
}

// contents leaves the buffer in the autorelease pool
void gpu_write(gpu * g, gbuf b, const void * src, size_t bytes) { @autoreleasepool {
    gpu_sync(g);
    memcpy((uint8_t *) g->bufs[b.id].contents + b.offset, src, bytes);
} }

void gpu_read(gpu * g, gbuf b, void * dst, size_t bytes) { @autoreleasepool {
    gpu_sync(g);
    memcpy(dst, (const uint8_t *) g->bufs[b.id].contents + b.offset, bytes);
} }

void gpu_copy(gpu * g, gbuf from, gbuf to, size_t bytes) { @autoreleasepool {
    gpu_read(g, from, (uint8_t *) g->bufs[to.id].contents + to.offset, bytes);
} }

// Metal hands out autoreleased command buffers and encoders, and a C++ program has no pool that drains them
void gpu_sync(gpu * g) { @autoreleasepool {
    if (!g->cb) return;
    [g->enc endEncoding];
    [g->cb commit];
    [g->cb waitUntilCompleted];
    id<MTLCommandBuffer> cb = g->cb;
    g->enc = nil;
    g->cb = nil;
    if (cb.status == MTLCommandBufferStatusError) throw gpu_error(std::string("Metal command buffer failed: ") + cb.error.localizedDescription.UTF8String);
    if (gpu_test_fault()) {
        const std::string why = "Metal command buffer failed: a fault for a test";
        if (!gpu_fault_fatal) throw gpu_error(why);
        fprintf(stderr, "%s; the GPU cannot go on\n", why.c_str());
        if (on_fatal) on_fatal(why);
        abort();
    }
    g->last_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
} }

double gpu_last_ms(const gpu * g) { return g->last_ms; }

void gpu_record_begin(gpu *) {}
void gpu_record_end(gpu *) {}

gbuf gpu_map(gpu * g, const gguf_file & f, std::string & err) {
    const size_t len = (f.size() + vm_page_size - 1) / vm_page_size * vm_page_size;
    id<MTLBuffer> b = [g->dev newBufferWithBytesNoCopy:(void *) f.base() length:len options:MTLResourceStorageModeShared deallocator:nil];
    if (!b) { err = "cannot bind the model file to the device"; return {}; }
    return add_buffer(g, b);
}

gweight gpu_tensor(gpu *, gbuf file, const gguf_tensor & t) { return { { file.id, file.offset + t.offset }, t.type }; }

id<MTLComputeCommandEncoder> metal_encoder(gpu * g) {
    if (!g->cb) @autoreleasepool {
        g->cb = [g->queue commandBuffer];
        g->enc = [g->cb computeCommandEncoder];
    }
    return g->enc;
}

void metal_parallel(gpu * g, bool on) { @autoreleasepool {
    [metal_encoder(g) endEncoding];
    g->enc = [g->cb computeCommandEncoderWithDispatchType:on ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial];
} }

id<MTLComputePipelineState> metal_pipeline(gpu * g, const char * file, const char * fn, std::initializer_list<uint32_t> consts) {
    std::string key = std::string(file) + ":" + fn;
    for (uint32_t c : consts) key += "," + std::to_string(c);
    const auto it = g->pipelines.find(key);
    if (it != g->pipelines.end()) return it->second;
    id<MTLLibrary> lib = nil;
    const auto lt = g->libs.find(file);
    if (lt != g->libs.end()) {
        lib = lt->second;
    } else {
        NSError * e = nil;
        NSString * src = [NSString stringWithUTF8String:kernel_source.at(file)];
        MTLCompileOptions * opt = [MTLCompileOptions new];
        // the reference regime: no reassociation, and exp / sqrt / ... in their precise variants
        opt.mathMode = MTLMathModeSafe;
        opt.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        lib = [g->dev newLibraryWithSource:src options:opt error:&e];
        if (!lib) { NSLog(@"%s: %@", file, e); abort(); }
        g->libs[file] = lib;
    }
    NSError * e = nil;
    id<MTLFunction> f = nil;
    if (consts.size()) {
        MTLFunctionConstantValues * v = [MTLFunctionConstantValues new];
        [v setConstantValues:consts.begin() type:MTLDataTypeUInt withRange:NSMakeRange(0, consts.size())];
        f = [lib newFunctionWithName:[NSString stringWithUTF8String:fn] constantValues:v error:&e];
    } else {
        f = [lib newFunctionWithName:[NSString stringWithUTF8String:fn]];
    }
    id<MTLComputePipelineState> p = f ? [g->dev newComputePipelineStateWithFunction:f error:&e] : nil;
    if (!p) { NSLog(@"%s: no kernel %s: %@", file, fn, e); abort(); }
    g->pipelines[key] = p;
    return p;
}

// ---- shared ops, kernels/common.metal

struct GemmArgs { uint32_t n_in, n_out; };
struct NormArgs { uint32_t c; float eps; };
struct EwArgs { uint32_t c4, has_bias, act; };

void op_gemm(gpu * g, gbuf x, gweight w, gbuf y, uint32_t n, uint32_t n_in, uint32_t n_out) {
    if (n_in % 8 || n_out % 64 || (w.type != TENSOR_BF16 && w.type != TENSOR_F32)) { NSLog(@"op_gemm: unsupported shape or weight type"); abort(); }
    id<MTLComputeCommandEncoder> e = metal_encoder(g);
    const GemmArgs a = { n_in, n_out };
    [e setBytes:&a length:sizeof a atIndex:0];
    const bool bf = w.type == TENSOR_BF16;
    const uint32_t blocks = rows8(n) / 8;
    metal_bind(e, g, w.b, 2);
    if (blocks > 1) {
        metal_bind(e, g, x, 1); metal_bind(e, g, y, 3);
        metal_groups(e, metal_pipeline(g, "common.metal", bf ? "gemm_bf16" : "gemm_f32"), blocks / 2, n_out / 32);
    }
    if (blocks & 1) {
        const uint64_t row = (blocks - 1) * 8ull * 4;
        metal_bind(e, g, { x.id, x.offset + row * n_in }, 1); metal_bind(e, g, { y.id, y.offset + row * n_out }, 3);
        metal_groups(e, metal_pipeline(g, "common.metal", bf ? "gemm_bf16_tail" : "gemm_f32_tail"), 1, n_out / 64);
    }
}

void op_layernorm(gpu * g, gbuf x, gweight gamma, gweight beta, gbuf y, uint32_t n, uint32_t c, float eps) {
    id<MTLComputeCommandEncoder> e = metal_encoder(g);
    const NormArgs a = { c, eps };
    [e setBytes:&a length:sizeof a atIndex:0];
    metal_bind(e, g, x, 1); metal_bind(e, g, gamma.b, 2); metal_bind(e, g, beta.b, 3); metal_bind(e, g, y, 4);
    metal_groups(e, metal_pipeline(g, "common.metal", "layernorm"), n);
}

void op_rmsnorm(gpu * g, gbuf x, gweight gamma, gbuf y, uint32_t n, uint32_t c, float eps) {
    id<MTLComputeCommandEncoder> e = metal_encoder(g);
    const NormArgs a = { c, eps };
    [e setBytes:&a length:sizeof a atIndex:0];
    metal_bind(e, g, x, 1); metal_bind(e, g, gamma.b, 2); metal_bind(e, g, y, 3);
    metal_groups(e, metal_pipeline(g, "common.metal", "rmsnorm"), n);
}

void op_bias_act(gpu * g, gbuf x, gweight bias, gbuf y, uint32_t n, uint32_t c, act_kind act) {
    id<MTLComputeCommandEncoder> e = metal_encoder(g);
    const EwArgs a = { c / 4, bias.b.id != 0, act };
    [e setBytes:&a length:sizeof a atIndex:0];
    metal_bind(e, g, x, 1); metal_bind(e, g, bias.b.id ? bias.b : x, 2); metal_bind(e, g, y, 3);
    metal_grid(e, metal_pipeline(g, "common.metal", "bias_act"), c / 4, n);
}

void op_bias_add(gpu * g, gbuf x, gweight bias, gbuf r, gbuf y, uint32_t n, uint32_t c) {
    id<MTLComputeCommandEncoder> e = metal_encoder(g);
    const EwArgs a = { c / 4, bias.b.id != 0, ACT_NONE };
    [e setBytes:&a length:sizeof a atIndex:0];
    metal_bind(e, g, x, 1); metal_bind(e, g, bias.b.id ? bias.b : x, 2); metal_bind(e, g, r, 3); metal_bind(e, g, y, 4);
    metal_grid(e, metal_pipeline(g, "common.metal", "bias_add"), c / 4, n);
}

} // namespace eng
