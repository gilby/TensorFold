#pragma once

#include "../common/arch.hpp"
#include "../ops/common.hpp"

// sparse_parts with the same fp32 operations in the same order: 16-bit staging, a lane a key and several heads.

namespace {

constexpr int kLanesTiles = 1;
constexpr int kLanesRow = kSparseMostDims + 8;

template <int kKind>
__device__ __forceinline__ float lanes_widen(uint32_t h) {
    if constexpr (kKind == 1) return __half2float(__ushort_as_half(static_cast<uint16_t>(h)));
    return bf16_to_float(static_cast<uint16_t>(h));
}

// Block (g, r, p) as sparse_parts over a kKind cache (1 fp16, 2 bf16): a lane a key and kHeads heads, 2 dims a thread.
template <int kSparseGroup, int kKind>
__device__ void sparse_lanes(const float* q, const void* k, const void* v, const int* ids, long long id_stride,
                             const int* count, const int* sparse, float* parts_o, float* parts_ms, int heads,
                             int kv_heads, int dims, long long cap, float scale, int parts) {
    constexpr int kWavesTile = kSparseWaves / kLanesTiles;
    constexpr int kHeads = (kSparseGroup + kWavesTile - 1) / kWavesTile;
    constexpr int kHalf = (kSparseGroup + 1) / 2;
    __shared__ __attribute__((aligned(16))) float qs[kSparseGroup][kSparseMostDims];
    __shared__ __attribute__((aligned(16))) uint16_t kv[kLanesTiles][kSparseTile][kLanesRow];
    __shared__ __attribute__((aligned(16))) float ps[kLanesTiles][kSparseGroup][kSparseTile];
    __shared__ float tree[kLanesTiles][kSparseGroup], tops[kLanesTiles][kSparseGroup], sums[kLanesTiles][kSparseGroup];
    __shared__ float fs[kLanesTiles][kSparseGroup], m[kSparseGroup], l[kSparseGroup];
    __shared__ long long keys[kLanesTiles][kSparseTile];
    const int g = blockIdx.x, r = blockIdx.y, part = blockIdx.z;
    const int group = heads / kv_heads;
    const int t = threadIdx.x, lane = t & 31, wave = t >> 5;
    const int n = count[r];
    const bool listed = ids != nullptr && sparse != nullptr && sparse[r] != 0;
    const int lo = static_cast<int>(static_cast<long long>(part) * n / parts);
    const int hi = static_cast<int>(static_cast<long long>(part + 1) * n / parts);
    const long long head_base = static_cast<long long>(g) * cap * dims;
    const uint16_t* k16 = static_cast<const uint16_t*>(k);
    const uint16_t* v16 = static_cast<const uint16_t*>(v);
#if TF_DEVICE_BF16_DOT2
    const bool use_bf16_dot2 = (kKind == 2 && gridDim.y >= 16);
#else
    const bool use_bf16_dot2 = false;
#endif
    uint16_t* qs16 = reinterpret_cast<uint16_t*>(&qs[0][0]);
    for (int i = t; i < kSparseGroup * dims; i += kSparseWaves * 32) {
        const int h = i / dims, d = i % dims;
        const float qv = h < group ? q[(static_cast<long long>(r) * heads + g * group + h) * dims + d] * scale : 0.f;
        if (use_bf16_dot2) qs16[h * kSparseMostDims + d] = float_to_bf16(qv);
        else qs[h][d] = qv;
    }
    if (t < kSparseGroup) {
        m[t] = -INFINITY;
        l[t] = 0.f;
#pragma unroll
        for (int s = 0; s < kLanesTiles; ++s) fs[s][t] = 0.f;
    }
    for (int i = t; i < kLanesTiles * kSparseGroup * kSparseTile; i += kSparseWaves * 32) {
        const int s = i / (kSparseGroup * kSparseTile);
        const int h = (i / kSparseTile) % kSparseGroup;
        const int j = i % kSparseTile;
        ps[s][h][j] = 0.f;
    }
    // scores: this wave's tile and first head; values: this thread's dim pair and first head
    const int slot = wave / kWavesTile, h0 = (wave % kWavesTile) * kHeads;
    const int dp = (t & 127) * 2, hv0 = (t >> 7) * kHalf;
    float o[kHalf][2];
#pragma unroll
    for (int h = 0; h < kHalf; ++h) o[h][0] = o[h][1] = 0.f;
    const int chunks = dims / 8;
    for (int t0 = lo; t0 < hi; t0 += kLanesTiles * kSparseTile) {
        int tn[kLanesTiles];
#pragma unroll
        for (int s = 0; s < kLanesTiles; ++s) tn[s] = max(0, min(kSparseTile, hi - t0 - s * kSparseTile));
        __syncthreads();
        if (t < kLanesTiles * kSparseTile) {
            const int s = t / kSparseTile, j = t % kSparseTile, at = t0 + s * kSparseTile + j;
            if (j < tn[s]) keys[s][j] = listed ? ids[r * id_stride + at] : at;
        }
        __syncthreads();
        for (int i = t; i < kLanesTiles * kSparseTile * chunks; i += kSparseWaves * 32) {
            const int s = i / (kSparseTile * chunks), j = (i / chunks) % kSparseTile, c = i % chunks;
            *reinterpret_cast<uint4*>(&kv[s][j][c * 8]) =
                j < tn[s] ? *reinterpret_cast<const uint4*>(k16 + head_base + keys[s][j] * dims + c * 8)
                          : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
        float sc[kHeads];
#pragma unroll
        for (int a = 0; a < kHeads; ++a) sc[a] = 0.f;
        const bool live = lane < tn[slot];
        if (tn[slot] > 0) {
#if TF_DEVICE_BF16_DOT2
            if (use_bf16_dot2) {
                typedef __bf16 bf16x2_t __attribute__((ext_vector_type(2)));
#pragma unroll 4
                for (int d = 0; d < dims; d += 8) {
                    const uint4 w = *reinterpret_cast<const uint4*>(&kv[slot][lane][d]);
                    const bf16x2_t k01 = __builtin_bit_cast(bf16x2_t, w.x);
                    const bf16x2_t k23 = __builtin_bit_cast(bf16x2_t, w.y);
                    const bf16x2_t k45 = __builtin_bit_cast(bf16x2_t, w.z);
                    const bf16x2_t k67 = __builtin_bit_cast(bf16x2_t, w.w);
#pragma unroll
                    for (int a = 0; a < kHeads; ++a) {
                        const int hi_a = min(h0 + a, kSparseGroup - 1);
                        const uint4 qv = *reinterpret_cast<const uint4*>(&qs16[hi_a * kSparseMostDims + d]);
                        sc[a] = __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(bf16x2_t, qv.x), k01, sc[a], false);
                        sc[a] = __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(bf16x2_t, qv.y), k23, sc[a], false);
                        sc[a] = __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(bf16x2_t, qv.z), k45, sc[a], false);
                        sc[a] = __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(bf16x2_t, qv.w), k67, sc[a], false);
                    }
                }
            } else
#endif
            {
#pragma unroll 4
                for (int d = 0; d < dims; d += 8) {
                    const uint4 w = *reinterpret_cast<const uint4*>(&kv[slot][lane][d]);
                    const float k0 = lanes_widen<kKind>(w.x & 0xffff), k1 = lanes_widen<kKind>(w.x >> 16);
                    const float k2 = lanes_widen<kKind>(w.y & 0xffff), k3 = lanes_widen<kKind>(w.y >> 16);
                    const float k4 = lanes_widen<kKind>(w.z & 0xffff), k5 = lanes_widen<kKind>(w.z >> 16);
                    const float k6 = lanes_widen<kKind>(w.w & 0xffff), k7 = lanes_widen<kKind>(w.w >> 16);
#pragma unroll
                    for (int a = 0; a < kHeads; ++a) {
                        const int hi_a = min(h0 + a, kSparseGroup - 1);
                        const float4 x0 = *reinterpret_cast<const float4*>(&qs[hi_a][d]);
                        const float4 x1 = *reinterpret_cast<const float4*>(&qs[hi_a][d + 4]);
                        sc[a] = fmaf(x0.x, k0, sc[a]);
                        sc[a] = fmaf(x0.y, k1, sc[a]);
                        sc[a] = fmaf(x0.z, k2, sc[a]);
                        sc[a] = fmaf(x0.w, k3, sc[a]);
                        sc[a] = fmaf(x1.x, k4, sc[a]);
                        sc[a] = fmaf(x1.y, k5, sc[a]);
                        sc[a] = fmaf(x1.z, k6, sc[a]);
                        sc[a] = fmaf(x1.w, k7, sc[a]);
                    }
                }
            }
#pragma unroll
            for (int a = 0; a < kHeads; ++a) {
                float top = live ? sc[a] : -INFINITY;
#pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1) top = fmaxf(top, __shfl_xor(top, mask, 32));
                if (lane == 0 && h0 + a < group) tree[slot][h0 + a] = top;
            }
        }
        __syncthreads();
        // values replace the keys; each tile's top is folded into the running max in tile order
        for (int i = t; i < kLanesTiles * kSparseTile * chunks; i += kSparseWaves * 32) {
            const int s = i / (kSparseTile * chunks), j = (i / chunks) % kSparseTile, c = i % chunks;
            if (j < tn[s])
                *reinterpret_cast<uint4*>(&kv[s][j][c * 8]) =
                    *reinterpret_cast<const uint4*>(v16 + head_base + keys[s][j] * dims + c * 8);
        }
        if (tn[slot] > 0) {
#pragma unroll
            for (int a = 0; a < kHeads; ++a) {
                const int h = h0 + a;
                if (h >= group) continue;
                float top = fmaxf(tree[0][h], m[h]);
                for (int s = 1; s <= slot; ++s) top = fmaxf(tree[s][h], top);
                const float e = live ? expf(sc[a] - top) : 0.f;
                float sum = e;
#pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1) sum += __shfl_xor(sum, mask, 32);
                ps[slot][h][lane] = e;
                if (lane == 0) {
                    tops[slot][h] = top;
                    sums[slot][h] = sum;
                }
            }
        }
        __syncthreads();
        if (t < group) {
#pragma unroll
            for (int s = 0; s < kLanesTiles; ++s) {
                if (tn[s] == 0) break;
                const float top = tops[s][t];
                const float f = expf(m[t] - top);
                fs[s][t] = f;
                l[t] = l[t] * f + sums[s][t];
                m[t] = top;
            }
        }
        __syncthreads();
        if (dp < dims) {
#pragma unroll
            for (int s = 0; s < kLanesTiles; ++s) {
                if (tn[s] == 0) break;
#pragma unroll
                for (int h = 0; h < kHalf; ++h) {
                    const float f = fs[s][hv0 + h];
                    o[h][0] *= f;
                    o[h][1] *= f;
                }
                for (int j = 0; j < tn[s]; ++j) {
                    const uint32_t w = *reinterpret_cast<const uint32_t*>(&kv[s][j][dp]);
                    const float v0 = lanes_widen<kKind>(w & 0xffff), v1 = lanes_widen<kKind>(w >> 16);
#pragma unroll
                    for (int h = 0; h < kHalf; ++h) {
                        const float p = ps[s][hv0 + h][j];
                        o[h][0] += p * v0;
                        o[h][1] += p * v1;
                    }
                }
            }
        }
    }
    __syncthreads();
    for (int h = 0; h < kHalf; ++h) {
        if (hv0 + h >= group || dp >= dims) continue;
        const long long out = (static_cast<long long>(r) * heads + g * group + hv0 + h) * parts + part;
        parts_o[out * dims + dp] = o[h][0];
        parts_o[out * dims + dp + 1] = o[h][1];
    }
    if (t < group) {
        const long long out = (static_cast<long long>(r) * heads + g * group + t) * parts + part;
        parts_ms[out * 2] = m[t];
        parts_ms[out * 2 + 1] = l[t];
    }
}

extern "C" __global__ void __launch_bounds__(kSparseWaves * 32, 2)
tf_fn_sparse_lanes6_f16(const float* q, const void* k, const void* v, const int* ids, long long id_stride,
                          const int* count, const int* sparse, float* parts_o, float* parts_ms, int heads,
                          int kv_heads, int dims, long long cap, float scale, int parts) {
    sparse_lanes<6, 1>(q, k, v, ids, id_stride, count, sparse, parts_o, parts_ms, heads, kv_heads, dims, cap, scale,
                           parts);
}

extern "C" __global__ void __launch_bounds__(kSparseWaves * 32, 2)
tf_fn_sparse_lanes6_bf16(const float* q, const void* k, const void* v, const int* ids, long long id_stride,
                          const int* count, const int* sparse, float* parts_o, float* parts_ms, int heads,
                          int kv_heads, int dims, long long cap, float scale, int parts) {
    sparse_lanes<6, 2>(q, k, v, ids, id_stride, count, sparse, parts_o, parts_ms, heads, kv_heads, dims, cap, scale,
                           parts);
}

extern "C" __global__ void __launch_bounds__(kSparseWaves * 32, 2)
tf_fn_sparse_lanes8_f16(const float* q, const void* k, const void* v, const int* ids, long long id_stride,
                        const int* count, const int* sparse, float* parts_o, float* parts_ms, int heads, int kv_heads,
                        int dims, long long cap, float scale, int parts) {
    sparse_lanes<8, 1>(q, k, v, ids, id_stride, count, sparse, parts_o, parts_ms, heads, kv_heads, dims, cap, scale,
                       parts);
}

extern "C" __global__ void __launch_bounds__(kSparseWaves * 32, 2)
tf_fn_sparse_lanes8_bf16(const float* q, const void* k, const void* v, const int* ids, long long id_stride,
                         const int* count, const int* sparse, float* parts_o, float* parts_ms, int heads, int kv_heads,
                         int dims, long long cap, float scale, int parts) {
    sparse_lanes<8, 2>(q, k, v, ids, id_stride, count, sparse, parts_o, parts_ms, heads, kv_heads, dims, cap, scale,
                       parts);
}

extern "C" __global__ void __launch_bounds__(kSparseWaves * 32, 2)
tf_fn_sparse_lanes12_f16(const float* q, const void* k, const void* v, const int* ids, long long id_stride,
                          const int* count, const int* sparse, float* parts_o, float* parts_ms, int heads,
                          int kv_heads, int dims, long long cap, float scale, int parts) {
    sparse_lanes<12, 1>(q, k, v, ids, id_stride, count, sparse, parts_o, parts_ms, heads, kv_heads, dims, cap, scale,
                           parts);
}

extern "C" __global__ void __launch_bounds__(kSparseWaves * 32, 2)
tf_fn_sparse_lanes12_bf16(const float* q, const void* k, const void* v, const int* ids, long long id_stride,
                          const int* count, const int* sparse, float* parts_o, float* parts_ms, int heads,
                          int kv_heads, int dims, long long cap, float scale, int parts) {
    sparse_lanes<12, 2>(q, k, v, ids, id_stride, count, sparse, parts_o, parts_ms, heads, kv_heads, dims, cap, scale,
                           parts);
}

// Q8_g32 variant of sparse_lanes: int8_t K/V + f16 scale per 32 dims (halves KV DRAM reads and GTT footprint).
template <int kSparseGroup>
__device__ void sparse_lanes_q8(const float* q, const int8_t* k, const uint16_t* ks, const int8_t* v,
                                const uint16_t* vs, const int* ids, long long id_stride, const int* count,
                                const int* sparse, float* parts_o, float* parts_ms, int heads, int kv_heads, int dims,
                                long long cap, float scale, int parts) {
    constexpr int kWavesTile = kSparseWaves;
    constexpr int kHeads = (kSparseGroup + kWavesTile - 1) / kWavesTile;
    constexpr int kHalf = (kSparseGroup + 1) / 2;
    constexpr int kRowQ8 = kSparseMostDims + 16;
    __shared__ __attribute__((aligned(16))) float qs[kSparseGroup][kSparseMostDims];
    __shared__ __attribute__((aligned(16))) int8_t kv[kSparseTile][kRowQ8];
    __shared__ float kvs[kSparseTile][8];
    __shared__ __attribute__((aligned(16))) float ps[kSparseGroup][kSparseTile];
    __shared__ float tree[kSparseGroup], tops[kSparseGroup], sums[kSparseGroup];
    __shared__ float fs[kSparseGroup], m[kSparseGroup], l[kSparseGroup];
    __shared__ long long keys[kSparseTile];
    const int g = blockIdx.x, r = blockIdx.y, part = blockIdx.z;
    const int group = heads / kv_heads;
    const int t = threadIdx.x, lane = t & 31, wave = t >> 5;
    const int n = count[r];
    const bool listed = ids != nullptr && sparse != nullptr && sparse[r] != 0;
    const int lo = static_cast<int>(static_cast<long long>(part) * n / parts);
    const int hi = static_cast<int>(static_cast<long long>(part + 1) * n / parts);
    const int groups = dims >> 5;
    const long long head_base = static_cast<long long>(g) * cap * dims;
    const long long s_head_base = static_cast<long long>(g) * cap * groups;
    for (int i = t; i < kSparseGroup * dims; i += kSparseWaves * 32) {
        const int h = i / dims, d = i % dims;
        qs[h][d] = h < group ? q[(static_cast<long long>(r) * heads + g * group + h) * dims + d] * scale : 0.f;
    }
    if (t < kSparseGroup) {
        m[t] = -INFINITY;
        l[t] = 0.f;
        fs[t] = 0.f;
    }
    for (int i = t; i < kSparseGroup * kSparseTile; i += kSparseWaves * 32) {
        ps[i / kSparseTile][i % kSparseTile] = 0.f;
    }
    const int h0 = wave * kHeads;
    const int dp = (t & 127) * 2, hv0 = (t >> 7) * kHalf;
    float o[kHalf][2];
#pragma unroll
    for (int h = 0; h < kHalf; ++h) o[h][0] = o[h][1] = 0.f;
    const int chunks = dims / 16;  // 16 int8s per uint4 load
    for (int t0 = lo; t0 < hi; t0 += kSparseTile) {
        const int tn = max(0, min(kSparseTile, hi - t0));
        __syncthreads();
        if (t < kSparseTile && t < tn) keys[t] = listed ? ids[r * id_stride + t0 + t] : (t0 + t);
        __syncthreads();
        for (int i = t; i < kSparseTile * chunks; i += kSparseWaves * 32) {
            const int j = i / chunks, c = i % chunks;
            *reinterpret_cast<uint4*>(&kv[j][c * 16]) =
                j < tn ? *reinterpret_cast<const uint4*>(k + head_base + keys[j] * dims + c * 16)
                       : make_uint4(0, 0, 0, 0);
        }
        if (t < kSparseTile * groups) {
            const int j = t / groups, grp = t % groups;
            kvs[j][grp] = j < tn ? __half2float(__ushort_as_half(ks[s_head_base + keys[j] * groups + grp])) : 0.f;
        }
        __syncthreads();
        float sc[kHeads];
#pragma unroll
        for (int a = 0; a < kHeads; ++a) sc[a] = 0.f;
        const bool live = lane < tn;
        if (tn > 0) {
#pragma unroll 4
            for (int d = 0; d < dims; d += 4) {
                const uint32_t w = *reinterpret_cast<const uint32_t*>(&kv[lane][d]);
                const float ksc = kvs[lane][d >> 5];
                const float k0 = static_cast<float>(static_cast<int8_t>(w & 0xff)) * ksc;
                const float k1 = static_cast<float>(static_cast<int8_t>((w >> 8) & 0xff)) * ksc;
                const float k2 = static_cast<float>(static_cast<int8_t>((w >> 16) & 0xff)) * ksc;
                const float k3 = static_cast<float>(static_cast<int8_t>(w >> 24)) * ksc;
#pragma unroll
                for (int a = 0; a < kHeads; ++a) {
                    const float4 x = *reinterpret_cast<const float4*>(&qs[min(h0 + a, kSparseGroup - 1)][d]);
                    sc[a] += x.x * k0;
                    sc[a] += x.y * k1;
                    sc[a] += x.z * k2;
                    sc[a] += x.w * k3;
                }
            }
#pragma unroll
            for (int a = 0; a < kHeads; ++a) {
                float top = live ? sc[a] : -INFINITY;
#pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1) top = fmaxf(top, __shfl_xor(top, mask, 32));
                if (lane == 0 && h0 + a < group) tree[h0 + a] = top;
            }
        }
        __syncthreads();
        for (int i = t; i < kSparseTile * chunks; i += kSparseWaves * 32) {
            const int j = i / chunks, c = i % chunks;
            if (j < tn)
                *reinterpret_cast<uint4*>(&kv[j][c * 16]) =
                    *reinterpret_cast<const uint4*>(v + head_base + keys[j] * dims + c * 16);
        }
        if (t < kSparseTile * groups) {
            const int j = t / groups, grp = t % groups;
            if (j < tn) kvs[j][grp] = __half2float(__ushort_as_half(vs[s_head_base + keys[j] * groups + grp]));
        }
        if (tn > 0) {
#pragma unroll
            for (int a = 0; a < kHeads; ++a) {
                const int h = h0 + a;
                if (h >= group) continue;
                const float top = fmaxf(tree[h], m[h]);
                const float e = live ? expf(sc[a] - top) : 0.f;
                float sum = e;
#pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1) sum += __shfl_xor(sum, mask, 32);
                ps[h][lane] = e;
                if (lane == 0) {
                    tops[h] = top;
                    sums[h] = sum;
                }
            }
        }
        __syncthreads();
        if (t < group && tn > 0) {
            const float top = tops[t];
            const float f = expf(m[t] - top);
            fs[t] = f;
            l[t] = l[t] * f + sums[t];
            m[t] = top;
        }
        __syncthreads();
        if (dp < dims && tn > 0) {
#pragma unroll
            for (int h = 0; h < kHalf; ++h) {
                const float f = fs[hv0 + h];
                o[h][0] *= f;
                o[h][1] *= f;
            }
            const int grp = dp >> 5;
            for (int j = 0; j < tn; ++j) {
                const float vsc = kvs[j][grp];
                const float v0 = static_cast<float>(kv[j][dp]) * vsc;
                const float v1 = static_cast<float>(kv[j][dp + 1]) * vsc;
#pragma unroll
                for (int h = 0; h < kHalf; ++h) {
                    const float p = ps[hv0 + h][j];
                    o[h][0] += p * v0;
                    o[h][1] += p * v1;
                }
            }
        }
    }
    __syncthreads();
    for (int h = 0; h < kHalf; ++h) {
        if (hv0 + h >= group || dp >= dims) continue;
        const long long out = (static_cast<long long>(r) * heads + g * group + hv0 + h) * parts + part;
        parts_o[out * dims + dp] = o[h][0];
        parts_o[out * dims + dp + 1] = o[h][1];
    }
    if (t < group) {
        const long long out = (static_cast<long long>(r) * heads + g * group + t) * parts + part;
        parts_ms[out * 2] = m[t];
        parts_ms[out * 2 + 1] = l[t];
    }
}

extern "C" __global__ void __launch_bounds__(kSparseWaves * 32, 2)
tf_fn_sparse_lanes6_q8(const float* q, const int8_t* k, const uint16_t* ks, const int8_t* v, const uint16_t* vs,
                       const int* ids, long long id_stride, const int* count, const int* sparse, float* parts_o,
                       float* parts_ms, int heads, int kv_heads, int dims, long long cap, float scale, int parts) {
    sparse_lanes_q8<6>(q, k, ks, v, vs, ids, id_stride, count, sparse, parts_o, parts_ms, heads, kv_heads, dims, cap,
                       scale, parts);
}

extern "C" __global__ void __launch_bounds__(kSparseWaves * 32, 2)
tf_fn_sparse_lanes8_q8(const float* q, const int8_t* k, const uint16_t* ks, const int8_t* v, const uint16_t* vs,
                       const int* ids, long long id_stride, const int* count, const int* sparse, float* parts_o,
                       float* parts_ms, int heads, int kv_heads, int dims, long long cap, float scale, int parts) {
    sparse_lanes_q8<8>(q, k, ks, v, vs, ids, id_stride, count, sparse, parts_o, parts_ms, heads, kv_heads, dims, cap,
                       scale, parts);
}

extern "C" __global__ void __launch_bounds__(kSparseWaves * 32, 2)
tf_fn_sparse_lanes12_q8(const float* q, const int8_t* k, const uint16_t* ks, const int8_t* v, const uint16_t* vs,
                        const int* ids, long long id_stride, const int* count, const int* sparse, float* parts_o,
                        float* parts_ms, int heads, int kv_heads, int dims, long long cap, float scale, int parts) {
    sparse_lanes_q8<12>(q, k, ks, v, vs, ids, id_stride, count, sparse, parts_o, parts_ms, heads, kv_heads, dims, cap,
                        scale, parts);
}

// SiOQ v0.8: 4-head x 2-dim-half Shared-KV Tiled Wave32 BF16 WMMA FlashAttention (dims=256, group=8).
// BQ=16, BKV=16, 256 threads (8 Wave32s), 48 KiB LDS (1 CTA/CU = 8 waves/CU), HALVES K/V DRAM reads vs 2-head!
template <bool IS_Q8>
__device__ void sparse_flash_wmma_body(const float* __restrict__ q, const void* __restrict__ k_raw,
                                       const uint16_t* __restrict__ ks, const void* __restrict__ v_raw,
                                       const uint16_t* __restrict__ vs, float* __restrict__ out, int rows,
                                       int start_pos, int heads, int kv_heads, long long cap, float scale) {
#if TF_DEVICE_WMMA_GFX11
    typedef __bf16 bf16x16_t __attribute__((ext_vector_type(16)));
    typedef float f32x8_t __attribute__((ext_vector_type(8)));
    const int q_base = static_cast<int>(blockIdx.x) * 16;
    if (q_base >= rows) return;
    const int group = heads / kv_heads;
    const int quads = (group + 3) >> 2;
    const int kv = static_cast<int>(blockIdx.y) / quads;
    const int quad = static_cast<int>(blockIdx.y) % quads;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_w = lane >> 4;
    const int wave_h = wave >> 1;  // 0..3 (4 heads share each K/V tile!)
    const int wave_d = wave & 1;   // 0 (dims 0..127) or 1 (dims 128..255)
    const int h_loc = quad * 4 + wave_h;
    const int head = kv * group + h_loc;
    const int q_cnt = min(16, rows - q_base);
    const int hi_tile = start_pos + q_base + q_cnt;
    const long long head_base = static_cast<long long>(kv) * cap * 256;
    const long long s_head_base = static_cast<long long>(kv) * cap * 8;

    __shared__ __attribute__((aligned(16))) __bf16 smQ[4][16][256];
    __shared__ union {
        __attribute__((aligned(16))) __bf16 smK[16][256];
        __attribute__((aligned(16))) __bf16 smV_T[256][20];
    } smKV;
    __shared__ float smS[4][16][16];
    __shared__ __attribute__((aligned(16))) __bf16 smP[4][16][16];
    __shared__ float smRsc[4][16];
    __shared__ float smMass[4][16];

    auto f2b = [](float x) -> __bf16 {
        uint16_t u = float_to_bf16(x);
        return __builtin_bit_cast(__bf16, u);
    };

    for (int r = 0; r < 16; ++r) {
        if (r < q_cnt && h_loc < group) {
            const float4 qv = *reinterpret_cast<const float4*>(
                q + (static_cast<long long>(q_base + r) * heads + head) * 256 + wave_d * 128 + lane * 4);
            smQ[wave_h][r][wave_d * 128 + lane * 4 + 0] = f2b(qv.x * scale);
            smQ[wave_h][r][wave_d * 128 + lane * 4 + 1] = f2b(qv.y * scale);
            smQ[wave_h][r][wave_d * 128 + lane * 4 + 2] = f2b(qv.z * scale);
            smQ[wave_h][r][wave_d * 128 + lane * 4 + 3] = f2b(qv.w * scale);
        } else {
            const __bf16 z = f2b(0.f);
            smQ[wave_h][r][wave_d * 128 + lane * 4 + 0] = z;
            smQ[wave_h][r][wave_d * 128 + lane * 4 + 1] = z;
            smQ[wave_h][r][wave_d * 128 + lane * 4 + 2] = z;
            smQ[wave_h][r][wave_d * 128 + lane * 4 + 3] = z;
        }
    }

    float top[8], mass[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        top[i] = -INFINITY;
        mass[i] = 0.f;
    }
    f32x8_t o_acc[8];
#pragma unroll
    for (int dn = 0; dn < 8; ++dn) o_acc[dn] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    // 256 threads cooperatively load 16 rows x 256 elems = 16 elems/thread (2x faster than 128 threads!)
    const int kr = tid >> 4;         // 0..15
    const int kc = (tid & 15) << 4;  // 0, 16, .., 240
    const int grp = kc >> 5;         // 0..7 (exact 32-elem Q8_g32 group!)
    const uint16_t* k16 = static_cast<const uint16_t*>(k_raw);
    const uint16_t* v16 = static_cast<const uint16_t*>(v_raw);
    const int8_t* kq8 = static_cast<const int8_t*>(k_raw);
    const int8_t* vq8 = static_cast<const int8_t*>(v_raw);

    for (int k0 = 0; k0 < hi_tile; k0 += 16) {
        const int cnt = min(16, hi_tile - k0);
        if (kr < cnt) {
            const long long at = head_base + static_cast<long long>(k0 + kr) * 256 + kc;
            if constexpr (!IS_Q8) {
                const uint4* src = reinterpret_cast<const uint4*>(k16 + at);
                uint4* dst = reinterpret_cast<uint4*>(&smKV.smK[kr][kc]);
                dst[0] = src[0];
                dst[1] = src[1];
            } else {
                const float ksc = __half2float(__ushort_as_half(ks[s_head_base + static_cast<long long>(k0 + kr) * 8 + grp]));
                const uint4 r4 = *reinterpret_cast<const uint4*>(kq8 + at);
                const uint32_t ws[4] = {r4.x, r4.y, r4.z, r4.w};
#pragma unroll
                for (int wj = 0; wj < 4; ++wj) {
                    const uint32_t kp = ws[wj];
                    const int c0 = kc + wj * 4;
                    smKV.smK[kr][c0 + 0] = f2b(static_cast<float>(static_cast<int8_t>(kp & 0xff)) * ksc);
                    smKV.smK[kr][c0 + 1] = f2b(static_cast<float>(static_cast<int8_t>((kp >> 8) & 0xff)) * ksc);
                    smKV.smK[kr][c0 + 2] = f2b(static_cast<float>(static_cast<int8_t>((kp >> 16) & 0xff)) * ksc);
                    smKV.smK[kr][c0 + 3] = f2b(static_cast<float>(static_cast<int8_t>(kp >> 24)) * ksc);
                }
            }
        } else {
            uint4* dst = reinterpret_cast<uint4*>(&smKV.smK[kr][kc]);
            dst[0] = make_uint4(0, 0, 0, 0);
            dst[1] = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        f32x8_t s_frag = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int kd = 0; kd < 128; kd += 16) {
            const bf16x16_t qf = *reinterpret_cast<const bf16x16_t*>(&smQ[wave_h][lane16][wave_d * 128 + kd]);
            const bf16x16_t kf = *reinterpret_cast<const bf16x16_t*>(&smKV.smK[lane16][wave_d * 128 + kd]);
            s_frag = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(qf, kf, s_frag);
        }
        if (wave_d == 1) {
#pragma unroll
            for (int i = 0; i < 8; ++i) smS[wave_h][2 * i + half_w][lane16] = s_frag[i];
        }
        __syncthreads();

        if (wave_d == 0) {
            const int pos_k = k0 + lane16;
            const bool k_in = lane16 < cnt;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r_loc = 2 * i + half_w;
                const int pos_q = start_pos + q_base + r_loc;
                const bool valid = k_in && (r_loc < q_cnt) && (pos_k <= pos_q);
                const float sc = valid ? (s_frag[i] + smS[wave_h][r_loc][lane16]) : -INFINITY;
                float rmax = sc;
                rmax = fmaxf(rmax, __shfl_xor(rmax, 8, 32));
                rmax = fmaxf(rmax, __shfl_xor(rmax, 4, 32));
                rmax = fmaxf(rmax, __shfl_xor(rmax, 2, 32));
                rmax = fmaxf(rmax, __shfl_xor(rmax, 1, 32));
                float new_top = fmaxf(top[i], rmax);
                float rsc = (top[i] == -INFINITY || rmax == -INFINITY) ? (top[i] == -INFINITY ? 0.f : 1.f)
                                                                       : expf(top[i] - new_top);
                float w = (valid && new_top > -INFINITY) ? expf(sc - new_top) : 0.f;
                float wsum = w;
                wsum += __shfl_xor(wsum, 8, 32);
                wsum += __shfl_xor(wsum, 4, 32);
                wsum += __shfl_xor(wsum, 2, 32);
                wsum += __shfl_xor(wsum, 1, 32);
                mass[i] = mass[i] * rsc + wsum;
                top[i] = new_top;
                smP[wave_h][r_loc][lane16] = f2b(w);
                if (lane16 == 0) {
                    smRsc[wave_h][r_loc] = rsc;
                    smMass[wave_h][r_loc] = mass[i];
                }
            }
        }
        if (kr < cnt) {
            const long long at = head_base + static_cast<long long>(k0 + kr) * 256 + kc;
            if constexpr (!IS_Q8) {
                const uint4* vsrc = reinterpret_cast<const uint4*>(v16 + at);
#pragma unroll
                for (int q4 = 0; q4 < 2; ++q4) {
                    const uint4 u = vsrc[q4];
                    const uint32_t ws[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
                    for (int wj = 0; wj < 4; ++wj) {
                        const int c0 = kc + q4 * 8 + wj * 2;
                        smKV.smV_T[c0 + 0][kr] = __builtin_bit_cast(__bf16, static_cast<uint16_t>(ws[wj] & 0xffffu));
                        smKV.smV_T[c0 + 1][kr] = __builtin_bit_cast(__bf16, static_cast<uint16_t>(ws[wj] >> 16));
                    }
                }
            } else {
                const float vsc = __half2float(__ushort_as_half(vs[s_head_base + static_cast<long long>(k0 + kr) * 8 + grp]));
                const uint4 r4 = *reinterpret_cast<const uint4*>(vq8 + at);
                const uint32_t ws[4] = {r4.x, r4.y, r4.z, r4.w};
#pragma unroll
                for (int wj = 0; wj < 4; ++wj) {
                    const uint32_t vp = ws[wj];
                    const int c0 = kc + wj * 4;
                    smKV.smV_T[c0 + 0][kr] = f2b(static_cast<float>(static_cast<int8_t>(vp & 0xff)) * vsc);
                    smKV.smV_T[c0 + 1][kr] = f2b(static_cast<float>(static_cast<int8_t>((vp >> 8) & 0xff)) * vsc);
                    smKV.smV_T[c0 + 2][kr] = f2b(static_cast<float>(static_cast<int8_t>((vp >> 16) & 0xff)) * vsc);
                    smKV.smV_T[c0 + 3][kr] = f2b(static_cast<float>(static_cast<int8_t>(vp >> 24)) * vsc);
                }
            }
        } else {
            const __bf16 z = f2b(0.f);
#pragma unroll
            for (int j = 0; j < 16; ++j) smKV.smV_T[kc + j][kr] = z;
        }
        __syncthreads();

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float rsc = smRsc[wave_h][2 * i + half_w];
#pragma unroll
            for (int dn = 0; dn < 8; ++dn) o_acc[dn][i] *= rsc;
        }
        const bf16x16_t pf = *reinterpret_cast<const bf16x16_t*>(&smP[wave_h][lane16][0]);
#pragma unroll
        for (int dn = 0; dn < 8; ++dn) {
            const bf16x16_t vf = *reinterpret_cast<const bf16x16_t*>(&smKV.smV_T[wave_d * 128 + dn * 16 + lane16][0]);
            o_acc[dn] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pf, vf, o_acc[dn]);
        }
        __syncthreads();
    }

    if (h_loc >= group) return;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r_loc = 2 * i + half_w;
        if (r_loc >= q_cnt) continue;
        const float lv = smMass[wave_h][r_loc];
        const float inv_m = lv > 0.f ? (1.f / lv) : 0.f;
        float* dst = out + (static_cast<long long>(q_base + r_loc) * heads + head) * 256 + wave_d * 128;
#pragma unroll
        for (int dn = 0; dn < 8; ++dn) dst[dn * 16 + lane16] = o_acc[dn][i] * inv_m;
    }
#else
    (void)q; (void)k_raw; (void)ks; (void)v_raw; (void)vs; (void)out;
    (void)rows; (void)start_pos; (void)heads; (void)kv_heads; (void)cap; (void)scale;
    __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256)
tf_fn_sparse_flash_wmma_bf16(const float* q, const void* k, const void* v, float* out, int rows, int start_pos,
                             int heads, int kv_heads, long long cap, float scale) {
    sparse_flash_wmma_body<false>(q, k, nullptr, v, nullptr, out, rows, start_pos, heads, kv_heads, cap, scale);
}

extern "C" __global__ void __launch_bounds__(256)
tf_fn_sparse_flash_wmma_q8(const float* q, const int8_t* k, const uint16_t* ks, const int8_t* v, const uint16_t* vs,
                           float* out, int rows, int start_pos, int heads, int kv_heads, long long cap, float scale) {
    sparse_flash_wmma_body<true>(q, k, ks, v, vs, out, rows, start_pos, heads, kv_heads, cap, scale);
}

}  // namespace
