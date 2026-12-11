#include <metal_stdlib>
using namespace metal;

// Kernels of the SAM encoder in the reference regime. Grids are square and row-major, tokens are [token][channel],
// attention tensors [window][head][token][64]: the head width is fixed by the eight 8x8 matrices of a tile.
// Where a grid is the unit, gid.z counts the images of the batch.

struct SamPatchArgs { uint c; uint side; uint k; uint stride; uint pad; uint so; uint chw; };

// Patch rows of a convolution: gid.y is the output position, gid.x = channel * k + ky, a thread copies one kernel row.
kernel void conv_patches(constant SamPatchArgs & a [[buffer(0)]], device const float * X [[buffer(1)]], device float * Y [[buffer(2)]],
                         uint3 gid [[thread_position_in_grid]]) {
    const uint ch = gid.x / a.k;
    // unsigned: a position above or left of the image wraps to beyond side
    const uint y = (gid.y / a.so) * a.stride + gid.x % a.k - a.pad, x0 = (gid.y % a.so) * a.stride - a.pad;
    device float * dst = Y + (((ulong) gid.z * a.so * a.so + gid.y) * a.c * a.k + gid.x) * a.k;
    for (uint kx = 0; kx < a.k; ++kx) {
        const uint x = x0 + kx;
        float v = 0;
        if (y < a.side && x < a.side) {
            v = X[a.chw ? (((ulong) gid.z * a.c + ch) * a.side + y) * a.side + x : (((ulong) gid.z * a.side + y) * a.side + x) * a.c + ch];
        }
        dst[kx] = v;
    }
}

struct SamWinArgs { uint c4; uint side; uint win; uint nw; };

// gid.x counts float4 of a row, gid.y the tokens of the window layout of an image
kernel void window_partition(constant SamWinArgs & a [[buffer(0)]], device const float4 * X [[buffer(1)]], device float4 * Y [[buffer(2)]],
                             uint3 gid [[thread_position_in_grid]]) {
    const uint b = gid.y / (a.win * a.win), p = gid.y % (a.win * a.win);
    const uint y = (b / a.nw) * a.win + p / a.win, x = (b % a.nw) * a.win + p % a.win;
    float4 v = 0;
    if (y < a.side && x < a.side) v = X[(((ulong) gid.z * a.side + y) * a.side + x) * a.c4 + gid.x];
    Y[((ulong) gid.z * a.nw * a.nw * a.win * a.win + gid.y) * a.c4 + gid.x] = v;
}

// y = r + (unpartition(x) + bias); gid.y counts the tokens of the grid of an image
kernel void window_unpartition_add(constant SamWinArgs & a [[buffer(0)]], device const float4 * X [[buffer(1)]], device const float4 * bias [[buffer(2)]],
                                   device const float4 * R [[buffer(3)]], device float4 * Y [[buffer(4)]], uint3 gid [[thread_position_in_grid]]) {
    const uint y = gid.y / a.side, x = gid.y % a.side;
    const uint src = ((y / a.win) * a.nw + x / a.win) * a.win * a.win + (y % a.win) * a.win + x % a.win;
    const ulong i = ((ulong) gid.z * a.side * a.side + gid.y) * a.c4 + gid.x;
    Y[i] = R[i] + (X[((ulong) gid.z * a.nw * a.nw * a.win * a.win + src) * a.c4 + gid.x] + bias[gid.x]);
}

struct SamSplitArgs { uint n; uint heads; };

// (x + bias)[window][token][q | k | v][head][64] -> Q, K, V [window][head][token][64]; gid.x counts float4 of one of the three
kernel void qkv_split(constant SamSplitArgs & a [[buffer(0)]], device const float4 * X [[buffer(1)]], device const float4 * bias [[buffer(2)]],
                      device float4 * Q [[buffer(3)]], device float4 * K [[buffer(4)]], device float4 * V [[buffer(5)]],
                      uint2 gid [[thread_position_in_grid]]) {
    const uint c4 = a.heads * 16;
    const ulong src = (ulong) gid.y * 3 * c4 + gid.x;
    const ulong dst = ((ulong) ((gid.y / a.n) * a.heads + gid.x / 16) * a.n + gid.y % a.n) * 16 + gid.x % 16;
    Q[dst] = X[src] + bias[gid.x];
    K[dst] = X[src + c4] + bias[gid.x + c4];
    V[dst] = X[src + 2 * c4] + bias[gid.x + 2 * c4];
}

// The attention kernels work on tiles: one simdgroup per 8 queries of a (window, head), 4 threads per query.
// Where the token count is no multiple of the tile, the last tile is moved back to end with the last token and
// the tokens it repeats are skipped, so no kernel reads or writes a row that is not a token.

struct SamRelArgs { uint side; uint heads; };

// rel_h[query][kh] = q . tab_h[qh - kh + side - 1], rel_w[query][kw] = q . tab_w[qw - kw + side - 1]. A tile
// multiplies its queries with the whole tables, then every query picks its side entries of each.
kernel void rel_pos(constant SamRelArgs & a [[buffer(0)]], device const float * Q [[buffer(1)]], device const float * TH [[buffer(2)]],
                    device const float * TW [[buffer(3)]], device float * RH [[buffer(4)]], device float * RW [[buffer(5)]],
                    uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]]) {
    threadgroup float gh[8 * 160], gw[8 * 160];   // tables of up to 159 rows (grids of 80)
    const uint n = a.side * a.side, rows = 2 * a.side - 1, row = (tg.z * a.heads + tg.y) * n;
    const uint q0 = min(tg.x * 8, n - 8), ql = ti / 4, q = q0 + ql;
    simdgroup_float8x8 mq[8];
    for (uint i = 0; i < 8; ++i) simdgroup_load(mq[i], Q + (ulong) (row + q0) * 64 + 8 * i, 64);
    for (uint j = 0; j < rows; j += 8) {
        const uint r = min(j, rows - 8);   // the last block is moved back to end with the table
        simdgroup_float8x8 sh = make_filled_simdgroup_matrix<float, 8>(0.0f), sw = make_filled_simdgroup_matrix<float, 8>(0.0f), t;
        for (uint i = 0; i < 8; ++i) {
            simdgroup_load(t, TH + r * 64 + 8 * i, 64, 0, true);
            simdgroup_multiply_accumulate(sh, mq[i], t, sh);
            simdgroup_load(t, TW + r * 64 + 8 * i, 64, 0, true);
            simdgroup_multiply_accumulate(sw, mq[i], t, sw);
        }
        simdgroup_store(sh, gh + r, 160);
        simdgroup_store(sw, gw + r, 160);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (q < tg.x * 8) return;
    threadgroup const float * ph = gh + ql * 160 + q / a.side + a.side - 1;
    threadgroup const float * pw = gw + ql * 160 + q % a.side + a.side - 1;
    device float * rh = RH + (ulong) (row + q) * a.side;
    device float * rw = RW + (ulong) (row + q) * a.side;
    for (uint k = ti % 4; k < a.side; k += 4) { rh[k] = ph[-(int) k]; rw[k] = pw[-(int) k]; }
}

struct SamAttnArgs { uint side; uint heads; float scale; };

// S[8 queries][16 keys] = Q K^T for the 16 keys at kp
static inline void tile_scores(simdgroup_float8x8 mq[8], device const float * kp, threadgroup float * s) {
    simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8>(0.0f), s1 = make_filled_simdgroup_matrix<float, 8>(0.0f), mk;
    for (uint i = 0; i < 8; ++i) {
        simdgroup_load(mk, kp + 8 * i, 64, 0, true);
        simdgroup_multiply_accumulate(s0, mq[i], mk, s0);
        simdgroup_load(mk, kp + 512 + 8 * i, 64, 0, true);
        simdgroup_multiply_accumulate(s1, mq[i], mk, s1);
    }
    simdgroup_store(s0, s, 16);
    simdgroup_store(s1, s + 8, 16);
}

// The softmax is exact and in two passes over the keys, 16 per step, a thread taking 4 of them: the scores are
// computed twice and never stored. Pass 1: M[window][head][query] = the largest biased score of the row.
kernel void attn_max(constant SamAttnArgs & a [[buffer(0)]], device const float * Q [[buffer(1)]], device const float * K [[buffer(2)]],
                     device const float * RH [[buffer(3)]], device const float * RW [[buffer(4)]], device float * M [[buffer(5)]],
                     uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]]) {
    threadgroup float s[128];
    const uint n = a.side * a.side, row = (tg.z * a.heads + tg.y) * n;
    const uint q0 = min(tg.x * 8, n - 8), ql = ti / 4, q = q0 + ql, c0 = ti % 4 * 4;
    const bool live = q >= tg.x * 8;
    simdgroup_float8x8 mq[8];
    for (uint i = 0; i < 8; ++i) simdgroup_load(mq[i], Q + (ulong) (row + q0) * 64 + 8 * i, 64);
    device const float * rh = RH + (ulong) (row + q) * a.side;
    device const float * rw = RW + (ulong) (row + q) * a.side;
    float mx = -INFINITY;
    for (uint kb = 0; kb < n; kb += 16) {
        const uint k0 = min(kb, n - 16);
        tile_scores(mq, K + (ulong) (row + k0) * 64, s);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint kh = (k0 + c0) / a.side, kw = (k0 + c0) % a.side;
        for (uint j = c0; j < c0 + 4; ++j) {
            if (live && k0 + j >= kb) mx = max(mx, s[ql * 16 + j] * a.scale + rh[kh] + rw[kw]);
            if (++kw == a.side) { kw = 0; ++kh; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    mx = quad_max(mx);
    if (live && c0 == 0) M[row + q] = mx;
}

// Pass 2: p = exp(score - max), Y[window][query][head][64] = (P V) / sum(p)
kernel void attn_pv(constant SamAttnArgs & a [[buffer(0)]], device const float * Q [[buffer(1)]], device const float * K [[buffer(2)]],
                    device const float * RH [[buffer(3)]], device const float * RW [[buffer(4)]], device const float * M [[buffer(5)]],
                    device const float * V [[buffer(6)]], device float * Y [[buffer(7)]],
                    uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_simdgroup]]) {
    threadgroup float s[128], acc[512];
    const uint n = a.side * a.side, row = (tg.z * a.heads + tg.y) * n;
    const uint q0 = min(tg.x * 8, n - 8), ql = ti / 4, q = q0 + ql, c0 = ti % 4 * 4;
    const bool live = q >= tg.x * 8;
    simdgroup_float8x8 mq[8], mo[8];
    for (uint i = 0; i < 8; ++i) {
        simdgroup_load(mq[i], Q + (ulong) (row + q0) * 64 + 8 * i, 64);
        mo[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
    device const float * rh = RH + (ulong) (row + q) * a.side;
    device const float * rw = RW + (ulong) (row + q) * a.side;
    const float mx = M[row + q];
    float sum = 0;
    for (uint kb = 0; kb < n; kb += 16) {
        const uint k0 = min(kb, n - 16);
        tile_scores(mq, K + (ulong) (row + k0) * 64, s);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint kh = (k0 + c0) / a.side, kw = (k0 + c0) % a.side;
        for (uint j = c0; j < c0 + 4; ++j) {
            float p = 0;
            if (live && k0 + j >= kb) p = exp(s[ql * 16 + j] * a.scale + rh[kh] + rw[kw] - mx);
            sum += p;
            s[ql * 16 + j] = p;
            if (++kw == a.side) { kw = 0; ++kh; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 p0, p1, mv;
        simdgroup_load(p0, s, 16);
        simdgroup_load(p1, s + 8, 16);
        device const float * vp = V + (ulong) (row + k0) * 64;
        for (uint i = 0; i < 8; ++i) {
            simdgroup_load(mv, vp + 8 * i, 64);
            simdgroup_multiply_accumulate(mo[i], p0, mv, mo[i]);
            simdgroup_load(mv, vp + 512 + 8 * i, 64);
            simdgroup_multiply_accumulate(mo[i], p1, mv, mo[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < 8; ++i) simdgroup_store(mo[i], acc + 8 * i, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = 1.0f / quad_sum(sum);
    if (!live) return;
    device float * y = Y + ((ulong) (tg.z * n + q) * a.heads + tg.y) * 64 + c0 * 4;
    for (uint i = 0; i < 16; ++i) y[i] = acc[ql * 64 + c0 * 4 + i] * inv;
}
