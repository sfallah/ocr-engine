// Internals of the Metal backend, shared by its .mm files.
#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend.h"

#include <initializer_list>
#include <string>
#include <unordered_map>
#include <vector>

namespace eng {

struct gpu {
    id<MTLDevice>                dev;
    id<MTLCommandQueue>          queue;
    id<MTLCommandBuffer>         cb;    // open while ops are being encoded
    id<MTLComputeCommandEncoder> enc;
    std::vector<id<MTLBuffer>>   bufs;  // index = gbuf.id, slot 0 unused
    std::vector<uint32_t>        free_ids;
    std::unordered_map<std::string, id<MTLLibrary>>              libs;       // by kernel file
    std::unordered_map<std::string, id<MTLComputePipelineState>> pipelines;  // by "file:function", then the constants
    double      last_ms = 0;
};

// the encoder ops add their dispatches to; opens a command buffer if none is open
id<MTLComputeCommandEncoder> metal_encoder(gpu * g);

// kernel `fn` of kernels/<file>, compiled on first use, with the uint function constants 0, 1, ... = consts; aborts
// with the compiler's message on an error
id<MTLComputePipelineState> metal_pipeline(gpu * g, const char * file, const char * fn, std::initializer_list<uint32_t> consts = {});

// on: the dispatches from here on may run side by side, but for metal_barrier between them
void metal_parallel(gpu * g, bool on);
inline void metal_barrier(gpu * g) { [g->enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; }

inline void metal_bind(id<MTLComputeCommandEncoder> e, gpu * g, gbuf b, int index) {
    [e setBuffer:g->bufs[b.id] offset:b.offset atIndex:index];
}

// one thread per grid cell
inline void metal_grid(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> p, NSUInteger w, NSUInteger h, NSUInteger d = 1) {
    const NSUInteger tw = p.threadExecutionWidth;
    const NSUInteger th = h > 1 ? p.maxTotalThreadsPerThreadgroup / tw : 1;
    [e setComputePipelineState:p];
    [e dispatchThreads:MTLSizeMake(w, h, d) threadsPerThreadgroup:MTLSizeMake(tw, th, 1)];
}

// one simdgroup of 32 threads per grid cell
inline void metal_groups(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> p, NSUInteger w, NSUInteger h = 1, NSUInteger d = 1) {
    [e setComputePipelineState:p];
    [e dispatchThreadgroups:MTLSizeMake(w, h, d) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

} // namespace eng
