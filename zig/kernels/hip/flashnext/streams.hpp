#pragma once

#include "../ops/common.hpp"

// Flash Next's residual streams: the hyper-connection norm, gates and mix, and the n-gram (PLE) gate and conv.

namespace {

constexpr int kFnThreads = 256;
constexpr int kFnWaves = kFnThreads / 32;
// The widest stream a thread walks in registers: dims / kFnThreads values each.
constexpr int kFnPer = 16;
// The hyper-connection norm's block: a stream's dims over 1024 threads, four values each at most.
constexpr int kNormThreads = 1024;
constexpr int kNormPer = 4;

// A block's sum of a value a thread (`scratch`: a value a wave): each wave by a fixed xor tree, then waves in order.
__device__ float fn_block_sum(float v, float* scratch) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) v += __shfl_xor(v, mask, 32);
    const int wave = threadIdx.x >> 5, waves = (blockDim.x + 31) >> 5;
    __syncthreads();
    if ((threadIdx.x & 31) == 0) scratch[wave] = v;
    __syncthreads();
    float total = 0.f;
    for (int w = 0; w < waves; ++w) total += scratch[w];
    return total;
}

// Vectorized BF16 helpers: 4 contiguous BF16 values packed in uint2 (8 bytes = 1 coalesced load/store).
__device__ __forceinline__ float4 load_bf16x4(const uint16_t* p) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    return make_float4(bf16_to_float(static_cast<uint16_t>(u.x)),
                       bf16_to_float(static_cast<uint16_t>(u.x >> 16)),
                       bf16_to_float(static_cast<uint16_t>(u.y)),
                       bf16_to_float(static_cast<uint16_t>(u.y >> 16)));
}

__device__ __forceinline__ void store_bf16x4(uint16_t* p, float4 v) {
    const uint32_t lo = static_cast<uint32_t>(float_to_bf16(v.x)) | (static_cast<uint32_t>(float_to_bf16(v.y)) << 16);
    const uint32_t hi = static_cast<uint32_t>(float_to_bf16(v.z)) | (static_cast<uint32_t>(float_to_bf16(v.w)) << 16);
    *reinterpret_cast<uint2*>(p) = make_uint2(lo, hi);
}

// 0-ULP bit-exact 2-token/512-thread HC norm (gufo #1829 HcCombineVec4):
// Matches tf_fn_hc_norm (1024-thread, 32-wave reduction) bit-for-bit by having each of the 8 waves per half-block
// process 4 original 32-thread waves (128-byte coalesced loads) and storing into scratch[half][4*wave + q].
// Both 256-thread halves read the exact same scale[s * dims + d] simultaneously in L1 cache.
template <int kHalves>
__device__ __forceinline__ void hc_norm_vec4_body(const void* h, const void* branch, const void* inject, void* h_out,
                                                  void* x_out, const float* scale, int rows, int streams, int dims,
                                                  float eps) {
    __shared__ float scratch[kHalves][32];
    const int tx = threadIdx.x & 255;
    const int half = threadIdx.x >> 8;
    const int lane = tx & 31;
    const int wave = tx >> 5;
    const int r_raw = blockIdx.y * kHalves + half;
    const bool live_tok = r_raw < rows;
    const int r = live_tok ? r_raw : rows - 1;
    const uint16_t* h16 = static_cast<const uint16_t*>(h);
    const uint16_t* b16 = static_cast<const uint16_t*>(branch);
    const uint16_t* inj16 = static_cast<const uint16_t*>(inject);
    uint16_t* ho16 = static_cast<uint16_t*>(h_out);
    uint16_t* xo16 = static_cast<uint16_t*>(x_out);

    // Preload branch values once per token for all 4 streams (dims <= 4096 => at most 4 steps of 1024).
    float bv[4][4];
    if (b16 != nullptr) {
        const long long brow = static_cast<long long>(r) * dims;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int ot = (wave * 4 + q) * 32 + lane;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int d = ot + j * 1024;
                bv[q][j] = (d < dims) ? bf16_to_float(b16[brow + d]) : 0.f;
            }
        }
    }
    for (int s = blockIdx.x; s < streams; s += gridDim.x) {
        const long long base = (static_cast<long long>(r) * streams + s) * dims;
        const float g = b16 != nullptr ? bf16_to_float(inj16[static_cast<long long>(r) * streams + s]) : 0.f;
        float v[4][4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int ot = (wave * 4 + q) * 32 + lane;
            float wsum = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int d = ot + j * 1024;
                if (d >= dims) { v[q][j] = 0.f; continue; }
                float x = bf16_to_float(h16[base + d]);
                if (b16 != nullptr) x = rounded(x + rounded(bv[q][j] * g, 2), 2);
                v[q][j] = x;
                wsum += x * x;
            }
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) wsum += __shfl_xor(wsum, mask, 32);
            if (lane == 0) scratch[half][wave * 4 + q] = wsum;
        }
        __syncthreads();
        float total = 0.f;
#pragma unroll
        for (int ow = 0; ow < 32; ++ow) total += scratch[half][ow];
        const float rinv = rsqrtf(total / static_cast<float>(dims) + eps);
        const float* sc = scale + static_cast<long long>(s) * dims;
        if (live_tok) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int ot = (wave * 4 + q) * 32 + lane;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int d = ot + j * 1024;
                    if (d >= dims) continue;
                    if (ho16 != nullptr) ho16[base + d] = float_to_bf16(v[q][j]);
                    xo16[base + d] = float_to_bf16((v[q][j] * rinv) * sc[d]);
                }
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(512)
tf_fn_hc_norm_vec2(const void* h, const void* branch, const void* inject, void* h_out, void* x_out, const float* scale,
                   int rows, int streams, int dims, float eps) {
    hc_norm_vec4_body<2>(h, branch, inject, h_out, x_out, scale, rows, streams, dims, eps);
}

// Block (x, r): for streams s = x, x + gridDim.x, ...: h_s += round(branch * inject[s]) (tp: `world` fp32 shares,
// summed in order), then x = h rinv scale. A block takes all of a row's streams on a grid one wide, so the branch's
// shares are read once a row; each stream keeps its own thread-to-value map and sum tree, so its bits do not depend
// on the grid.
extern "C" __global__ void __launch_bounds__(kNormThreads)
tf_fn_hc_norm(const void* h, const void* branch, const void* inject, void* h_out, void* x_out, const float* scale,
              int kind, int streams, int dims, float eps, int world, long long stride) {
    __shared__ float scratch[kNormThreads / 32];
    const int r = blockIdx.y;
    // the branch's value at each of a thread's dims, rounded as one add would round it
    float b[kNormPer];
#pragma unroll
    for (int j = 0; j < kNormPer; ++j) {
        const int d = threadIdx.x + j * kNormThreads;
        b[j] = 0.f;
        if (branch == nullptr || d >= dims) continue;
        const long long at = static_cast<long long>(r) * dims + d;
        if (world > 0) {
            float t = 0.f;
            for (int w = 0; w < world; ++w) t += static_cast<const float*>(branch)[w * stride + at];
            b[j] = rounded(t, kind);
        } else {
            b[j] = load(branch, kind, at);
        }
    }
    for (int s = blockIdx.x; s < streams; s += gridDim.x) {
        const long long base = (static_cast<long long>(r) * streams + s) * dims;
        const float g = branch != nullptr ? load(inject, kind, static_cast<long long>(r) * streams + s) : 0.f;
        float v[kNormPer];
        float sum = 0.f;
#pragma unroll
        for (int j = 0; j < kNormPer; ++j) {
            const int d = threadIdx.x + j * kNormThreads;
            v[j] = 0.f;
            if (d >= dims) continue;
            float x = load(h, kind, base + d);
            if (branch != nullptr) x = rounded(x + rounded(b[j] * g, kind), kind);
            v[j] = x;
            sum += x * x;
        }
        sum = fn_block_sum(sum, scratch);
        const float rinv = rsqrtf(sum / static_cast<float>(dims) + eps);
#pragma unroll
        for (int j = 0; j < kNormPer; ++j) {
            const int d = threadIdx.x + j * kNormThreads;
            if (d >= dims) continue;
            if (h_out != nullptr) store(h_out, kind, base + d, v[j]);
            store(x_out, kind, base + d, (v[j] * rinv) * scale[s * dims + d]);
        }
    }
}

// From z [rows, low (+ streams with inject)] / streams: silu for the up projection, 2 sigmoid for the inject gates.
// kind == 102 indicates z is pre-rounded BF16 (0-ULP bit-identical to rounded(z_f32[i], 2), halves DRAM bandwidth).
extern "C" __global__ void tf_fn_hc_gates(const float* z, void* act, void* inject, int kind, int rows, int low,
                                          int streams) {
    const long long i = gid();
    const int width = low + (inject != nullptr ? streams : 0);
    if (i >= static_cast<long long>(rows) * width) return;
    const int r = static_cast<int>(i / width), c = static_cast<int>(i % width);
    const bool z_bf16 = (kind == 102);
    const int eff_kind = z_bf16 ? 2 : kind;
    const float zv = z_bf16 ? bf16_to_float(reinterpret_cast<const uint16_t*>(z)[i]) : rounded(z[i], eff_kind);
    const float v = rounded(zv / static_cast<float>(streams), eff_kind);
    if (c < low) store(act, eff_kind, static_cast<long long>(r) * low + c, silu(v));
    else store(inject, eff_kind, static_cast<long long>(r) * streams + c - low, 2.f * rounded(sigmoid(v), eff_kind));
}

// Row r of x normed over all its `width` values (fp32 sums: each thread's strided values, then the block's sum).
extern "C" __global__ void __launch_bounds__(kFnThreads)
tf_fn_rms_wide(const void* x, const float* scale, void* y, int kind, int width, float eps) {
    __shared__ float scratch[kFnWaves];
    const long long base = static_cast<long long>(blockIdx.x) * width;
    float sum = 0.f;
    for (int i = threadIdx.x; i < width; i += kFnThreads) {
        const float v = load(x, kind, base + i);
        sum += v * v;
    }
    const float rinv = rsqrtf(fn_block_sum(sum, scratch) / static_cast<float>(width) + eps);
    for (int i = threadIdx.x; i < width; i += kFnThreads) {
        store(y, kind, base + i, (load(x, kind, base + i) * rinv) * scale[i]);
    }
}

// tf_fn_rms_wide at Flash Next's bf16 MTP width in two launches with its bits: each wave's sum, then y over groups.
constexpr int kWideWidth = 10240;
constexpr int kWidePer = kWideWidth / kFnThreads;
constexpr int kWideApply = 64;

// Group (w, r): wave w of tf_fn_rms_wide's block on row r, its threads' strided squares and xor tree as it forms them.
extern "C" __global__ void __launch_bounds__(32) tf_fn_rms_wide_waves(const uint16_t* x, float* waves) {
    const long long base = static_cast<long long>(blockIdx.y) * kWideWidth + blockIdx.x * 32 + threadIdx.x;
    float v[kWidePer];
#pragma unroll
    for (int j = 0; j < kWidePer; ++j) v[j] = bf16_to_float(x[base + j * kFnThreads]);
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < kWidePer; ++j) sum += v[j] * v[j];
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) sum += __shfl_xor(sum, mask, 32);
    if (threadIdx.x == 0) waves[blockIdx.y * kFnWaves + blockIdx.x] = sum;
}

// y = (x rinv) scale as tf_fn_rms_wide stores it (rinv from the row's waves in order, `width` is kWideWidth), a value a
// thread over rows * kWideWidth / kWideApply groups.
extern "C" __global__ void __launch_bounds__(kWideApply)
tf_fn_rms_wide_apply(const uint16_t* x, const float* waves, const float* scale, uint16_t* y, int width, float eps) {
    const long long i = static_cast<long long>(blockIdx.x) * kWideApply + threadIdx.x;
    const long long r = i / kWideWidth;
    float total = 0.f;
    for (int w = 0; w < kFnWaves; ++w) total += waves[r * kFnWaves + w];
    const float rinv = rsqrtf(total / static_cast<float>(width) + eps);
    y[i] = float_to_bf16((bf16_to_float(x[i]) * rinv) * scale[i % kWideWidth]);
}

// mixed[r, d] = mean over the streams (in order) of round(sigmoid(round(g)) * x): g the up projection's fp32 sums.
extern "C" __global__ void tf_fn_hc_mix(const float* g, const void* x, void* mixed, int kind, int rows, int streams,
                                        int dims) {
    const long long i = gid();
    if (i >= static_cast<long long>(rows) * dims) return;
    const long long r = i / dims;
    const int d = static_cast<int>(i % dims);
    float total = 0.f;
    for (int s = 0; s < streams; ++s) {
        const long long at = (r * streams + s) * dims + d;
        const float gate = rounded(sigmoid(rounded(g[at], kind)), kind);
        total += rounded(gate * load(x, kind, at), kind);
    }
    store(mixed, kind, i, total / static_cast<float>(streams));
}

// 4-wide vectorized BF16 tf_fn_hc_mix: 0-ULP bit-exact with tf_fn_hc_mix, 4x fewer memory transactions.
// Negative `streams` indicates `g` is stored as pre-rounded BF16 (0-ULP bit-exact, halves g DRAM traffic).
extern "C" __global__ void tf_fn_hc_mix_bf16x4(const float* g, const void* x, void* mixed, int rows, int streams,
                                               int dims) {
    const long long vi = gid();
    const int nvec = dims >> 2;
    if (vi >= static_cast<long long>(rows) * nvec) return;
    const bool g_bf16 = (streams < 0);
    const int n_streams = g_bf16 ? -streams : streams;
    const long long r = vi / nvec;
    const int d4 = static_cast<int>(vi - r * nvec) << 2;
    const uint16_t* x16 = static_cast<const uint16_t*>(x);
    const uint16_t* g16 = reinterpret_cast<const uint16_t*>(g);
    uint16_t* m16 = static_cast<uint16_t*>(mixed);
    float4 total = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int s = 0; s < n_streams; ++s) {
        const long long at = (r * n_streams + s) * dims + d4;
        const float4 gv = g_bf16 ? load_bf16x4(g16 + at) : *reinterpret_cast<const float4*>(g + at);
        const float4 xv = load_bf16x4(x16 + at);
        total.x += rounded(rounded(sigmoid(g_bf16 ? gv.x : rounded(gv.x, 2)), 2) * xv.x, 2);
        total.y += rounded(rounded(sigmoid(g_bf16 ? gv.y : rounded(gv.y, 2)), 2) * xv.y, 2);
        total.z += rounded(rounded(sigmoid(g_bf16 ? gv.z : rounded(gv.z, 2)), 2) * xv.z, 2);
        total.w += rounded(rounded(sigmoid(g_bf16 ? gv.w : rounded(gv.w, 2)), 2) * xv.w, 2);
    }
    const float inv = 1.f / static_cast<float>(n_streams);
    store_bf16x4(m16 + (vi << 2),
                 make_float4(total.x * inv, total.y * inv, total.z * inv, total.w * inv));
}

// Block (s, r): gated = sigmoid(signed sqrt(k . q / sqrt(dims))) v, k and q normed; normed is the conv input.
extern "C" __global__ void __launch_bounds__(kFnThreads)
tf_fn_ple_gate(const void* kv, const void* h, const float* key_scale, const float* query_scale, const float* conv_scale,
               void* gated, void* normed, int kind, int streams, int dims, float eps) {
    __shared__ float scratch[kFnWaves];
    const int s = blockIdx.x, r = blockIdx.y;
    const long long wide = static_cast<long long>(streams) * dims;
    const long long krow = r * (wide + dims), hrow = r * wide;
    float k[kFnPer], q[kFnPer], v[kFnPer];
    float sk = 0.f, sq = 0.f;
#pragma unroll
    for (int j = 0; j < kFnPer; ++j) {
        const int d = threadIdx.x + j * kFnThreads;
        k[j] = q[j] = v[j] = 0.f;
        if (d >= dims) continue;
        k[j] = load(kv, kind, krow + static_cast<long long>(s) * dims + d);
        q[j] = load(h, kind, hrow + static_cast<long long>(s) * dims + d);
        v[j] = load(kv, kind, krow + wide + d);
        sk += k[j] * k[j];
        sq += q[j] * q[j];
    }
    const float rk = rsqrtf(fn_block_sum(sk, scratch) / static_cast<float>(dims) + eps);
    const float rq = rsqrtf(fn_block_sum(sq, scratch) / static_cast<float>(dims) + eps);
    float dot = 0.f;
#pragma unroll
    for (int j = 0; j < kFnPer; ++j) {
        const int d = threadIdx.x + j * kFnThreads;
        if (d >= dims) continue;
        const float kn = rounded((k[j] * rk) * key_scale[s * dims + d], kind);
        const float qn = rounded((q[j] * rq) * query_scale[s * dims + d], kind);
        dot += rounded(kn * qn, kind);
    }
    dot = fn_block_sum(dot, scratch);
    const float g1 = rounded(rounded(dot, kind) / rounded(sqrtf(static_cast<float>(dims)), kind), kind);
    const float root = rounded(sqrtf(fmaxf(fabsf(g1), 1e-6f)), kind);
    const float g2 = rounded(g1 < 0.f ? -root : (g1 > 0.f ? root : 0.f), kind);
    const float gate = rounded(sigmoid(g2), kind);
    float sc = 0.f;
#pragma unroll
    for (int j = 0; j < kFnPer; ++j) {
        v[j] = rounded(gate * v[j], kind);
        sc += v[j] * v[j];
    }
    const float rc = rsqrtf(fn_block_sum(sc, scratch) / static_cast<float>(dims) + eps);
#pragma unroll
    for (int j = 0; j < kFnPer; ++j) {
        const int d = threadIdx.x + j * kFnThreads;
        if (d >= dims) continue;
        const long long at = hrow + static_cast<long long>(s) * dims + d;
        store(gated, kind, at, v[j]);
        store(normed, kind, at, (v[j] * rc) * conv_scale[s * dims + d]);
    }
}

// Channel c of row r: out = h + (gated + silu(conv)), the dilated causal conv over cin, which holds the tail first.
extern "C" __global__ void tf_fn_ple_conv(const void* cin, const float* weight, const void* gated, const void* h,
                                          void* out, int kind, int rows, int width, int taps, int dilation) {
    const long long i = gid();
    if (i >= static_cast<long long>(rows) * width) return;
    const long long r = i / width;
    const int c = static_cast<int>(i % width);
    float y = 0.f;
    for (int j = 0; j < taps; ++j) y = fmaf(weight[c * taps + j], load(cin, kind, (r + dilation * j) * width + c), y);
    const float yb = rounded(y, kind);
    const float act = rounded(yb * rounded(sigmoid(yb), kind), kind);
    store(out, kind, i, load(h, kind, i) + rounded(load(gated, kind, i) + act, kind));
}

// Exact rank-2 post-branch orthogonal projection: y[r, j] -= scale * (d0 * b0[j] + d1 * b1[j])
// Active iff row_active[r] != 0; inactive rows exit immediately (0-byte base parity, HIP-Graph safe).
extern "C" __global__ void tf_fn_rank2_project(void* y, const float* b0, const float* b1,
                                               const unsigned char* row_active, float scale, int kind,
                                               int rows, int dims) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows) return;
    if (row_active[r] == 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const long long base = static_cast<long long>(r) * dims;
    float s0 = 0.f;
    float s1 = 0.f;
    for (int j = tid; j < dims; j += kFnThreads) {
        const float v = load(y, kind, base + j);
        s0 += v * b0[j];
        s1 += v * b1[j];
    }
    __shared__ float scratch0[kFnWaves];
    __shared__ float scratch1[kFnWaves];
    const float c0 = fn_block_sum(s0, scratch0) * scale;
    const float c1 = fn_block_sum(s1, scratch1) * scale;
    for (int j = tid; j < dims; j += kFnThreads) {
        const float v = load(y, kind, base + j);
        store(y, kind, base + j, v - (c0 * b0[j] + c1 * b1[j]));
    }
}

}  // namespace
