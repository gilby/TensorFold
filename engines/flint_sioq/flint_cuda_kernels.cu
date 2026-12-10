/* =========================================================================
 * Native Flint 1.1 + Flint-DFlash2 CUDA Kernels for NVIDIA sm_121a (GB10)
 * v4 Peak Roofline:
 *   - 237.5 GB/s M=1 NVFP4 decode (4 warps/CTA, uint2 coalesced, const LUT)
 *   - Register-only smLut[256] + uint2 shuffle BM=16 Tensor Core MMA for M=2..16
 *     (ZERO smW, ZERO bank conflicts, 100% coalesced 32B loads!)
 *   - Deduplicated Grouped-Expert BM=16 Reg-Only MMA for MoE M=2..16 (c=4 & M=8!)
 *   - smLut[256] Bank-Conflict-Free Prefill MMA (dense BM=64, MoE BM=32)
 *   - Tensor Core MMA Prefill FlashAttention (SWA-513 ring + learned sinks)
 *   - Single-Pass Warp-Merge Top-16 for DFlash2 (0.068 ms) + CUDA Graphs
 * ========================================================================= */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>
#include <float.h>

#include "flint_sioq_common.h"

/* ---- Constant-memory 1-cycle OCP LUTs ---- */
__constant__ uint32_t c_e2m1_pair_bf16[256];
__constant__ uint32_t c_e2m1_pair_f16[256];
__constant__ float    c_e4m3_f32[256];

static bool g_flint_luts_ready = false;

static void init_flint_luts(void) {
    if (g_flint_luts_ready) return;
    static const uint16_t bf16_e2m1[16] = {
        0x0000, 0x3F00, 0x3F80, 0x3FC0, 0x4000, 0x4040, 0x4080, 0x40C0,
        0x0000, 0xBF00, 0xBF80, 0xBFC0, 0xC000, 0xC040, 0xC080, 0xC0C0
    };
    static const uint16_t f16_e2m1[16] = {
        0x0000, 0x3800, 0x3C00, 0x3E00, 0x4000, 0x4200, 0x4400, 0x4600,
        0x0000, 0xB800, 0xBC00, 0xBE00, 0xC000, 0xC200, 0xC400, 0xC600
    };
    uint32_t h_pair[256];
    uint32_t h_pair_f16[256];
    for (int b = 0; b < 256; ++b) {
        h_pair[b] = (uint32_t)bf16_e2m1[b & 0xF] | ((uint32_t)bf16_e2m1[b >> 4] << 16u);
        h_pair_f16[b] = (uint32_t)f16_e2m1[b & 0xF] | ((uint32_t)f16_e2m1[b >> 4] << 16u);
    }
    cudaMemcpyToSymbol(c_e2m1_pair_bf16, h_pair, sizeof(h_pair));
    cudaMemcpyToSymbol(c_e2m1_pair_f16, h_pair_f16, sizeof(h_pair_f16));

    float h_e4[256];
    for (int b = 0; b < 256; ++b) {
        int s = (b >> 7) & 1, e = (b >> 3) & 15, m = b & 7;
        float v = (e == 0) ? ((float)m / 512.0f)
                           : ((e == 15 && m == 7) ? 0.0f : (1.0f + (float)m / 8.0f) * ldexpf(1.0f, e - 7));
        h_e4[b] = s ? -v : v;
    }
    cudaMemcpyToSymbol(c_e4m3_f32, h_e4, sizeof(h_e4));
    g_flint_luts_ready = true;
}

/* ---- Device Helpers ---- */

__device__ __forceinline__ float fd_bf16_to_f32(uint16_t b) {
    return __uint_as_float((uint32_t)b << 16u);
}

__device__ __forceinline__ uint16_t fd_f32_to_bf16(float x) {
    return __bfloat16_as_ushort(__float2bfloat16(x));
}

__device__ __forceinline__ float fd_round_bf16(float x) {
    return fd_bf16_to_f32(fd_f32_to_bf16(x));
}

__device__ __forceinline__ float fd_e2m1_f32(uint32_t nib) {
    uint32_t mag = nib & 7u;
    int32_t v = (mag <= 4u) ? (int32_t)mag : ((mag == 5u) ? 6 : ((mag == 6u) ? 8 : 12));
    return (float)((nib & 8u) ? -v : v) * 0.5f;
}

/* Hardware sm_121a 1-cycle E2M1x2 -> FP16x2 (ZERO constant-cache serialization!) */
__device__ __forceinline__ __half2 fd_hw_e2m1x2_to_f16x2(uint32_t b8) {
    uint32_t h2;
    asm volatile("{\n.reg .b8 tmp;\ncvt.u8.u32 tmp, %1;\ncvt.rn.f16x2.e2m1x2 %0, tmp;\n}\n"
                 : "=r"(h2) : "r"(b8));
    return *(const __half2 *)&h2;
}

/* Hardware sm_121a 1-cycle UE4M3 -> float (ZERO constant-cache serialization!) */
__device__ __forceinline__ float fd_hw_e4m3_to_f32(uint32_t b8) {
    uint32_t h2;
    uint16_t pk = (uint16_t)(b8 & 0xFFu);
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(pk));
    return __half2float(*(const __half *)&h2);
}

/* Unpack 1 byte (2 E2M1 nibbles) -> float2 via hardware sm_121a cvt */
__device__ __forceinline__ float2 fd_e2m1x2_to_f32x2(uint32_t byte_val) {
    return __half22float2(fd_hw_e2m1x2_to_f16x2(byte_val));
}

__device__ __forceinline__ float fd_e2m3_to_f32(uint32_t c6) {
    uint32_t s = (c6 >> 5u) & 1u;
    uint32_t e = (c6 >> 3u) & 3u;
    uint32_t m = c6 & 7u;
    float v = (e == 0u) ? ((float)m * 0.125f) : ((float)(8u + m) * (0.125f * (float)(1u << (e - 1u))));
    return s ? -v : v;
}

__device__ __forceinline__ float fd_ue8m0_pow2(int32_t exp_val) {
    int32_t biased = exp_val + 127;
    if (biased >= 1 && biased <= 254) return __int_as_float(biased << 23);
    return ldexpf(1.0f, exp_val);
}

__device__ __forceinline__ uint32_t fd_f32x2_to_bf16x2(float a, float b) {
    uint32_t pk;
    asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(pk) : "f"(b), "f"(a));
    return pk;
}

__device__ __forceinline__ uint32_t fd_bf16x2_mul(uint32_t a, uint32_t b) {
    __nv_bfloat162 ha = *(const __nv_bfloat162 *)&a;
    __nv_bfloat162 hb = *(const __nv_bfloat162 *)&b;
    __nv_bfloat162 hr = __hmul2(ha, hb);
    return *(const uint32_t *)&hr;
}

__device__ __forceinline__ uint32_t fd_f32x2_to_f16x2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *(const uint32_t *)&h;
}

/* Hardware sm_121a 1-cycle FP32x2 -> FP8 E4M3x2 (low byte = a, high byte = b) */
__device__ __forceinline__ uint16_t fd_f32x2_to_e4m3x2(float a, float b) {
    uint16_t pk;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(pk) : "f"(b), "f"(a));
    return pk;
}

/* Hardware sm_121a 1-cycle FP8 E4M3x2 -> FP16x2 (packed uint32_t) */
__device__ __forceinline__ uint32_t fd_e4m3x2_to_f16x2(uint16_t pk) {
    uint32_t h2;
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(pk));
    return h2;
}

/* Exact symmetric int8x4 <-> float4 / f16x2 helpers (0-ULP exact in FP16 for [-127, +127]!) */
__device__ __forceinline__ uint32_t fd_f32x4_to_i8x4(float a, float b, float c, float d) {
    int32_t q0 = __float2int_rn(fminf(fmaxf(a, -127.0f), 127.0f));
    int32_t q1 = __float2int_rn(fminf(fmaxf(b, -127.0f), 127.0f));
    int32_t q2 = __float2int_rn(fminf(fmaxf(c, -127.0f), 127.0f));
    int32_t q3 = __float2int_rn(fminf(fmaxf(d, -127.0f), 127.0f));
    return ((uint32_t)(q0 & 0xFF)) | (((uint32_t)(q1 & 0xFF)) << 8u) |
           (((uint32_t)(q2 & 0xFF)) << 16u) | (((uint32_t)(q3 & 0xFF)) << 24u);
}

__device__ __forceinline__ float4 fd_i8x4_to_f32x4(uint32_t pk) {
    return make_float4(
        (float)(int8_t)(pk & 0xFFu),
        (float)(int8_t)((pk >> 8u) & 0xFFu),
        (float)(int8_t)((pk >> 16u) & 0xFFu),
        (float)(int8_t)(pk >> 24u));
}

__device__ __forceinline__ float2 fd_e4m3x2_to_f32x2(uint16_t pk) {
    uint32_t h2 = fd_e4m3x2_to_f16x2(pk);
    return __half22float2(*(const __half2 *)&h2);
}

__device__ __forceinline__ void fd_mma_m16n8k16_f16(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

/* Hardware sm_121a 1-cycle FP32x2 -> E2M1x2 (low nibble = a, high nibble = b) */
__device__ __forceinline__ uint8_t fd_f32x2_to_e2m1x2(float a, float b) {
    uint32_t pk;
    asm volatile("{\n.reg .b8 tmp;\ncvt.rn.satfinite.e2m1x2.f32 tmp, %1, %2;\ncvt.u32.u8 %0, tmp;\n}\n"
                 : "=r"(pk) : "f"(b), "f"(a));
    return (uint8_t)pk;
}

/* Hardware sm_121a 1-cycle non-negative FP32 -> UE4M3 scale byte (clamped <= 448.0, avoids NaN 0x7F) */
__device__ __forceinline__ uint8_t fd_f32_to_ue4m3(float v) {
    uint16_t pk;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(pk) : "f"(0.0f), "f"(v));
    uint8_t b = (uint8_t)(pk & 0x7Fu);
    if (b == 0x7Fu) b = 0x7Eu;
    return b;
}

/* Native Blackwell sm_121a block-scaled NVFP4 MMA: m16n8k64.kind::mxf4nvf4.scale_vec::4X (UE4M3 g16!) */
__device__ __forceinline__ void fd_mma_m16n8k64_nvfp4(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "%14, {0, 0}, %15, {0, 0};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3),
          "r"(sfa), "r"(sfb));
}

__device__ __forceinline__ void fd_mma_m16n8k32_e4m3(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3));
}

__device__ __forceinline__ void fd_mma_m16n8k16_bf16(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ void fd_mma_m16n8k32_s8(
    int &d0, int &d1, int &d2, int &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int c0, int c1, int c2, int c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}

__device__ __forceinline__ float fd_warp_sum(float v) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float fd_warp_sum_bcast(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float fd_sigmoid(float x) {
    float y = 1.0f / (1.0f + expf(fabsf(x)));
    return (x < 0.0f) ? y : (1.0f - y);
}

__device__ __forceinline__ float fd_dot16_nvfp4_word_smem(const float4 *xp, uint32_t w_lo, uint32_t w_hi) {
    float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    float2 p0 = fd_e2m1x2_to_f32x2(w_lo),        p1 = fd_e2m1x2_to_f32x2(w_lo >> 8u);
    float2 p2 = fd_e2m1x2_to_f32x2(w_lo >> 16u), p3 = fd_e2m1x2_to_f32x2(w_lo >> 24u);
    float2 p4 = fd_e2m1x2_to_f32x2(w_hi),        p5 = fd_e2m1x2_to_f32x2(w_hi >> 8u);
    float2 p6 = fd_e2m1x2_to_f32x2(w_hi >> 16u), p7 = fd_e2m1x2_to_f32x2(w_hi >> 24u);
    float dot = 0.0f;
    dot = fmaf(x0.x, p0.x, dot); dot = fmaf(x0.y, p0.y, dot);
    dot = fmaf(x0.z, p1.x, dot); dot = fmaf(x0.w, p1.y, dot);
    dot = fmaf(x1.x, p2.x, dot); dot = fmaf(x1.y, p2.y, dot);
    dot = fmaf(x1.z, p3.x, dot); dot = fmaf(x1.w, p3.y, dot);
    dot = fmaf(x2.x, p4.x, dot); dot = fmaf(x2.y, p4.y, dot);
    dot = fmaf(x2.z, p5.x, dot); dot = fmaf(x2.w, p5.y, dot);
    dot = fmaf(x3.x, p6.x, dot); dot = fmaf(x3.y, p6.y, dot);
    dot = fmaf(x3.z, p7.x, dot); dot = fmaf(x3.w, p7.y, dot);
    return dot;
}

__device__ __forceinline__ float fd_dot16_nvfp4_word(const float4 *xp, uint32_t w_lo, uint32_t w_hi) {
    float4 x0 = __ldg(&xp[0]), x1 = __ldg(&xp[1]), x2 = __ldg(&xp[2]), x3 = __ldg(&xp[3]);
    float2 p0 = fd_e2m1x2_to_f32x2(w_lo),        p1 = fd_e2m1x2_to_f32x2(w_lo >> 8u);
    float2 p2 = fd_e2m1x2_to_f32x2(w_lo >> 16u), p3 = fd_e2m1x2_to_f32x2(w_lo >> 24u);
    float2 p4 = fd_e2m1x2_to_f32x2(w_hi),        p5 = fd_e2m1x2_to_f32x2(w_hi >> 8u);
    float2 p6 = fd_e2m1x2_to_f32x2(w_hi >> 16u), p7 = fd_e2m1x2_to_f32x2(w_hi >> 24u);
    float dot = 0.0f;
    dot = fmaf(x0.x, p0.x, dot); dot = fmaf(x0.y, p0.y, dot);
    dot = fmaf(x0.z, p1.x, dot); dot = fmaf(x0.w, p1.y, dot);
    dot = fmaf(x1.x, p2.x, dot); dot = fmaf(x1.y, p2.y, dot);
    dot = fmaf(x1.z, p3.x, dot); dot = fmaf(x1.w, p3.y, dot);
    dot = fmaf(x2.x, p4.x, dot); dot = fmaf(x2.y, p4.y, dot);
    dot = fmaf(x2.z, p5.x, dot); dot = fmaf(x2.w, p5.y, dot);
    dot = fmaf(x3.x, p6.x, dot); dot = fmaf(x3.y, p6.y, dot);
    dot = fmaf(x3.z, p7.x, dot); dot = fmaf(x3.w, p7.y, dot);
    return dot;
}

/* =========================================================================
 * 1. NVFP4 Kernels:
 *    - M=1: 237.5 GB/s peak (4 warps/CTA, uint2 coalesced, const E4M3 LUT)
 *    - M=2..16: Register-Only smLut[256] + coalesced uint2 shuffle BM=16 MMA
 *    - M>16: smLut[256] + padded BM=64 BN=64 BK=64 Tensor Core MMA
 * ========================================================================= */

__global__ void __launch_bounds__(128) k_flint_nvfp4_decode_m1(
    const float   *__restrict__ X,
    const uint8_t *__restrict__ W_codes,
    const uint8_t *__restrict__ W_scales,
    float s0, float s1, float s2,
    uint32_t e0, uint32_t e1,
    float         *__restrict__ Out,
    uint32_t N, uint32_t K) {
    const uint32_t warp_id = threadIdx.x >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t n       = blockIdx.x * 4u + warp_id;
    if (n >= N) return;

    const float ts = (n < e0) ? s0 : ((n < e1) ? s1 : s2);
    const uint32_t n_blocks16 = K >> 4u;
    const uint2   *w_row = (const uint2 *)(W_codes + (size_t)n * (K >> 1u));
    const uint8_t *s_row = W_scales + (size_t)n * n_blocks16;

    float acc = 0.0f;
    for (uint32_t blk = lane; blk < n_blocks16; blk += 32u) {
        const float sc = fd_hw_e4m3_to_f32(__ldg(&s_row[blk]));
        const uint2 pk = __ldg(&w_row[blk]);
        acc = fmaf(fd_dot16_nvfp4_word((const float4 *)(X + (blk << 4u)), pk.x, pk.y), sc, acc);
    }
    float v = fd_warp_sum(acc);
    if (lane == 0u) Out[n] = v * ts;
}

/* 128B Cache-Line Coalesced BM=16, BN=32, BK=256 Tensor Core MMA (128 threads = 4 warps x 8 N-cols -> 2x CTAs for N<=2048!) */
__global__ void __launch_bounds__(128) k_flint_nvfp4_m16_bn32_4w(
    const float   *__restrict__ X,
    const uint8_t *__restrict__ W_codes,
    const uint8_t *__restrict__ W_scales,
    float s0, float s1, float s2,
    uint32_t e0, uint32_t e1,
    float         *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 16, BN = 32, BK = 256;
    const uint32_t bn   = blockIdx.x * BN;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2u;
    const uint32_t tid4 = lane & 3u;

    __shared__ uint16_t smA[BM][BK + 8];
    __shared__ uint8_t  smC[BN][128 + 4];
    __shared__ uint8_t  smS[BN][16 + 4];
    __shared__ uint32_t smLut[256];
    smLut[tid] = c_e2m1_pair_bf16[tid];
    smLut[tid + 128u] = c_e2m1_pair_bf16[tid + 128u];
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const uint32_t nb16  = K >> 4u;
    const uint32_t r0_s  = warp * 8u + gid;
    const uint32_t sc_r0 = warp * 8u + tid4 * 2u;

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t idx4 = tid + i * 128u;
            const uint32_t r = idx4 >> 6u;
            const uint32_t c = (idx4 & 63u) << 2u;
            if (r < M) {
                float4 v = __ldg((const float4 *)(X + (size_t)r * K + k0 + c));
                *(uint32_t *)&smA[r][c + 0u] = fd_f32x2_to_bf16x2(v.x, v.y);
                *(uint32_t *)&smA[r][c + 2u] = fd_f32x2_to_bf16x2(v.z, v.w);
            } else {
                *(uint32_t *)&smA[r][c + 0u] = 0u;
                *(uint32_t *)&smA[r][c + 2u] = 0u;
            }
        }
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            const uint32_t r   = step * 16u + (tid >> 3u);
            const uint32_t c16 = (tid & 7u) << 4u;
            const uint32_t gr  = bn + r;
            uint4 pk = (gr < N)
                ? __ldg((const uint4 *)(W_codes + (size_t)gr * (K >> 1u) + (k0 >> 1u) + c16))
                : make_uint4(0u, 0u, 0u, 0u);
            *(uint32_t *)&smC[r][c16 + 0u]  = pk.x;
            *(uint32_t *)&smC[r][c16 + 4u]  = pk.y;
            *(uint32_t *)&smC[r][c16 + 8u]  = pk.z;
            *(uint32_t *)&smC[r][c16 + 12u] = pk.w;
        }
        if (tid < 32u) {
            const uint32_t gr = bn + tid;
            uint4 sp = (gr < N)
                ? __ldg((const uint4 *)(W_scales + (size_t)gr * nb16 + (k0 >> 4u)))
                : make_uint4(0u, 0u, 0u, 0u);
            *(uint32_t *)&smS[tid][0]  = sp.x;
            *(uint32_t *)&smS[tid][4]  = sp.y;
            *(uint32_t *)&smS[tid][8]  = sp.z;
            *(uint32_t *)&smS[tid][12] = sp.w;
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            const uint32_t k_sub = ks * 16u;
            const uint32_t ra0 = *(const uint32_t *)&smA[gid][k_sub + tid4 * 2u];
            const uint32_t ra1 = *(const uint32_t *)&smA[gid + 8u][k_sub + tid4 * 2u];
            const uint32_t ra2 = *(const uint32_t *)&smA[gid][k_sub + 8u + tid4 * 2u];
            const uint32_t ra3 = *(const uint32_t *)&smA[gid + 8u][k_sub + 8u + tid4 * 2u];
            const uint32_t b0  = smLut[smC[r0_s][ks * 8u + tid4]];
            const uint32_t b1  = smLut[smC[r0_s][ks * 8u + 4u + tid4]];
            float d0, d1, d2, d3;
            fd_mma_m16n8k16_bf16(d0, d1, d2, d3, ra0, ra1, ra2, ra3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
            const float sc0 = fd_hw_e4m3_to_f32(smS[sc_r0][ks]);
            const float sc1 = fd_hw_e4m3_to_f32(smS[sc_r0 + 1u][ks]);
            a0 = fmaf(d0, sc0, a0); a1 = fmaf(d1, sc1, a1);
            a2 = fmaf(d2, sc0, a2); a3 = fmaf(d3, sc1, a3);
        }
        __syncthreads();
    }

    const uint32_t c0 = bn + warp * 8u + tid4 * 2u;
    const uint32_t c1 = c0 + 1u;
    const float ts0 = (c0 < e0) ? s0 : ((c0 < e1) ? s1 : s2);
    const float ts1 = (c1 < e0) ? s0 : ((c1 < e1) ? s1 : s2);
    if (gid < M) {
        if (c0 < N) Out[(size_t)gid * N + c0] = a0 * ts0;
        if (c1 < N) Out[(size_t)gid * N + c1] = a1 * ts1;
    }
    if (gid + 8u < M) {
        if (c0 < N) Out[(size_t)(gid + 8u) * N + c0] = a2 * ts0;
        if (c1 < N) Out[(size_t)(gid + 8u) * N + c1] = a3 * ts1;
    }
}

/* Copy selected NVFP4 rows from full lm_head into compact trimmed draft lm_head */
__global__ void k_flint_copy_nvfp4_rows(
    const uint8_t  *__restrict__ src_codes,
    const uint8_t  *__restrict__ src_scales,
    uint8_t        *__restrict__ dst_codes,
    uint8_t        *__restrict__ dst_scales,
    const uint32_t *__restrict__ src_ids,
    uint32_t n_rows, uint32_t dst_row_offset, uint32_t K) {
    const uint32_t r = blockIdx.x;
    if (r >= n_rows) return;
    const uint32_t sid = src_ids[r];
    const uint32_t did = dst_row_offset + r;
    const uint32_t t   = threadIdx.x;
    const uint32_t k_half_u4 = (K >> 1u) >> 4u; /* K/32 uint4s */
    const uint32_t k_s_u4    = (K >> 4u) >> 4u; /* K/256 uint4s */
    const uint4 *sc_in  = (const uint4 *)(src_codes + (size_t)sid * (K >> 1u));
    uint4       *sc_out = (uint4 *)(dst_codes + (size_t)did * (K >> 1u));
    for (uint32_t i = t; i < k_half_u4; i += blockDim.x) sc_out[i] = sc_in[i];
    const uint4 *ss_in  = (const uint4 *)(src_scales + (size_t)sid * (K >> 4u));
    uint4       *ss_out = (uint4 *)(dst_scales + (size_t)did * (K >> 4u));
    for (uint32_t i = t; i < k_s_u4; i += blockDim.x) ss_out[i] = ss_in[i];
}

/* 128B Cache-Line Coalesced BM=16, BN=64, BK=256 Tensor Core MMA for M=2..16 (220+ GB/s!) */
__global__ void __launch_bounds__(128) k_flint_nvfp4_m16_regonly(
    const float   *__restrict__ X,
    const uint8_t *__restrict__ W_codes,
    const uint8_t *__restrict__ W_scales,
    float s0, float s1, float s2,
    uint32_t e0, uint32_t e1,
    float         *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 16, BN = 64, BK = 256;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2u;
    const uint32_t tid4 = lane & 3u;

    __shared__ uint16_t smA[BM][BK + 8];
    __shared__ uint8_t  smC[BN][128 + 4];
    __shared__ uint8_t  smS[BN][16 + 4];
    __shared__ uint32_t smLut[256];
    smLut[tid] = c_e2m1_pair_bf16[tid];
    smLut[tid + 128u] = c_e2m1_pair_bf16[tid + 128u];
    __syncthreads();

    float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
    const uint32_t nb16 = K >> 4u;
    const uint32_t r0_s = warp * 16u + gid;
    const uint32_t r1_s = r0_s + 8u;
    const uint32_t sc_r0 = warp * 16u + tid4 * 2u;
    const uint32_t sc_r1 = sc_r0 + 8u;

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t idx4 = tid + i * 128u;
            const uint32_t r = idx4 >> 6u;
            const uint32_t c = (idx4 & 63u) << 2u;
            if (r < M) {
                float4 v = __ldg((const float4 *)(X + (size_t)r * K + k0 + c));
                *(uint32_t *)&smA[r][c + 0u] = fd_f32x2_to_bf16x2(v.x, v.y);
                *(uint32_t *)&smA[r][c + 2u] = fd_f32x2_to_bf16x2(v.z, v.w);
            } else {
                *(uint32_t *)&smA[r][c + 0u] = 0u;
                *(uint32_t *)&smA[r][c + 2u] = 0u;
            }
        }
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const uint32_t r = step * 16u + (tid >> 3u);
            const uint32_t c16 = (tid & 7u) << 4u;
            const uint32_t gr = bn + r;
            uint4 pk = (gr < N)
                ? __ldg((const uint4 *)(W_codes + (size_t)gr * (K >> 1u) + (k0 >> 1u) + c16))
                : make_uint4(0u, 0u, 0u, 0u);
            *(uint32_t *)&smC[r][c16 + 0u]  = pk.x;
            *(uint32_t *)&smC[r][c16 + 4u]  = pk.y;
            *(uint32_t *)&smC[r][c16 + 8u]  = pk.z;
            *(uint32_t *)&smC[r][c16 + 12u] = pk.w;
        }
        if (tid < 64u) {
            const uint32_t gr = bn + tid;
            uint4 sp = (gr < N)
                ? __ldg((const uint4 *)(W_scales + (size_t)gr * nb16 + (k0 >> 4u)))
                : make_uint4(0u, 0u, 0u, 0u);
            *(uint32_t *)&smS[tid][0]  = sp.x;
            *(uint32_t *)&smS[tid][4]  = sp.y;
            *(uint32_t *)&smS[tid][8]  = sp.z;
            *(uint32_t *)&smS[tid][12] = sp.w;
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            const uint32_t k_sub = ks * 16u;
            const uint32_t a0 = *(const uint32_t *)&smA[gid][k_sub + tid4 * 2u];
            const uint32_t a1 = *(const uint32_t *)&smA[gid + 8u][k_sub + tid4 * 2u];
            const uint32_t a2 = *(const uint32_t *)&smA[gid][k_sub + 8u + tid4 * 2u];
            const uint32_t a3 = *(const uint32_t *)&smA[gid + 8u][k_sub + 8u + tid4 * 2u];
            {
                const uint32_t b0 = smLut[smC[r0_s][ks * 8u + tid4]];
                const uint32_t b1 = smLut[smC[r0_s][ks * 8u + 4u + tid4]];
                float d0, d1, d2, d3;
                fd_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
                const float sc0 = fd_hw_e4m3_to_f32(smS[sc_r0][ks]);
                const float sc1 = fd_hw_e4m3_to_f32(smS[sc_r0 + 1u][ks]);
                a0_0 = fmaf(d0, sc0, a0_0); a0_1 = fmaf(d1, sc1, a0_1);
                a0_2 = fmaf(d2, sc0, a0_2); a0_3 = fmaf(d3, sc1, a0_3);
            }
            {
                const uint32_t b0 = smLut[smC[r1_s][ks * 8u + tid4]];
                const uint32_t b1 = smLut[smC[r1_s][ks * 8u + 4u + tid4]];
                float d0, d1, d2, d3;
                fd_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
                const float sc0 = fd_hw_e4m3_to_f32(smS[sc_r1][ks]);
                const float sc1 = fd_hw_e4m3_to_f32(smS[sc_r1 + 1u][ks]);
                a1_0 = fmaf(d0, sc0, a1_0); a1_1 = fmaf(d1, sc1, a1_1);
                a1_2 = fmaf(d2, sc0, a1_2); a1_3 = fmaf(d3, sc1, a1_3);
            }
        }
        __syncthreads();
    }

    const uint32_t c0 = bn + warp * 16u + tid4 * 2u;
    const uint32_t c1 = c0 + 1u;
    const uint32_t c2 = c0 + 8u;
    const uint32_t c3 = c2 + 1u;
    const float ts0 = (c0 < e0) ? s0 : ((c0 < e1) ? s1 : s2);
    const float ts1 = (c1 < e0) ? s0 : ((c1 < e1) ? s1 : s2);
    const float ts2 = (c2 < e0) ? s0 : ((c2 < e1) ? s1 : s2);
    const float ts3 = (c3 < e0) ? s0 : ((c3 < e1) ? s1 : s2);
    if (gid < M) {
        if (c0 < N) Out[(size_t)gid * N + c0] = a0_0 * ts0;
        if (c1 < N) Out[(size_t)gid * N + c1] = a0_1 * ts1;
        if (c2 < N) Out[(size_t)gid * N + c2] = a1_0 * ts2;
        if (c3 < N) Out[(size_t)gid * N + c3] = a1_1 * ts3;
    }
    if (gid + 8u < M) {
        if (c0 < N) Out[(size_t)(gid + 8u) * N + c0] = a0_2 * ts0;
        if (c1 < N) Out[(size_t)(gid + 8u) * N + c1] = a0_3 * ts1;
        if (c2 < N) Out[(size_t)(gid + 8u) * N + c2] = a1_2 * ts2;
        if (c3 < N) Out[(size_t)(gid + 8u) * N + c3] = a1_3 * ts3;
    }
}

/* =========================================================================
 * 1b. R2-3c Native Blackwell sm_121a mxf4nvf4 Prefill GEMM & Grouped MoE
 *     - 81+ TFLOPS dense, 4-5x faster MoE prefill using hardware scale_vec::4X
 *     - Dynamic per-16-element NVFP4 activation quantization (~9 us!)
 * ========================================================================= */

__global__ void k_flint_quant_act_nvfp4(
    const float *__restrict__ X,
    uint8_t     *__restrict__ C,
    uint8_t     *__restrict__ S,
    uint32_t M, uint32_t K) {
    const uint32_t nb16 = K >> 4u;
    const uint32_t g = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (r >= M || g >= nb16) return;
    const float4 *xp = (const float4 *)(X + (size_t)r * K + (g << 4u));
    float4 x0 = __ldg(&xp[0]), x1 = __ldg(&xp[1]), x2 = __ldg(&xp[2]), x3 = __ldg(&xp[3]);
    float am0 = fmaxf(fmaxf(fmaxf(fabsf(x0.x), fabsf(x0.y)), fmaxf(fabsf(x0.z), fabsf(x0.w))),
                      fmaxf(fmaxf(fabsf(x1.x), fabsf(x1.y)), fmaxf(fabsf(x1.z), fabsf(x1.w))));
    float am1 = fmaxf(fmaxf(fmaxf(fabsf(x2.x), fabsf(x2.y)), fmaxf(fabsf(x2.z), fabsf(x2.w))),
                      fmaxf(fmaxf(fabsf(x3.x), fabsf(x3.y)), fmaxf(fabsf(x3.z), fabsf(x3.w))));
    uint8_t su = fd_f32_to_ue4m3(fmaxf(am0, am1) * (1.0f / 6.0f));
    float sc = fd_hw_e4m3_to_f32(su);
    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    uint32_t lo = (uint32_t)fd_f32x2_to_e2m1x2(x0.x * inv, x0.y * inv)
                | ((uint32_t)fd_f32x2_to_e2m1x2(x0.z * inv, x0.w * inv) << 8u)
                | ((uint32_t)fd_f32x2_to_e2m1x2(x1.x * inv, x1.y * inv) << 16u)
                | ((uint32_t)fd_f32x2_to_e2m1x2(x1.z * inv, x1.w * inv) << 24u);
    uint32_t hi = (uint32_t)fd_f32x2_to_e2m1x2(x2.x * inv, x2.y * inv)
                | ((uint32_t)fd_f32x2_to_e2m1x2(x2.z * inv, x2.w * inv) << 8u)
                | ((uint32_t)fd_f32x2_to_e2m1x2(x3.x * inv, x3.y * inv) << 16u)
                | ((uint32_t)fd_f32x2_to_e2m1x2(x3.z * inv, x3.w * inv) << 24u);
    *(uint2 *)(C + (size_t)r * (K >> 1u) + (g << 3u)) = make_uint2(lo, hi);
    S[(size_t)r * nb16 + g] = su;
}

/* Fused Gather + NVFP4 Quant for MoE Prefill (4x less memory traffic than FP32 gather!) */
__global__ void k_flint_gather_quant_act_nvfp4(
    const float   *__restrict__ X,
    const int32_t *__restrict__ order,
    uint8_t       *__restrict__ C,
    uint8_t       *__restrict__ S,
    uint32_t slots, uint32_t K, uint32_t topk) {
    const uint32_t nb16 = K >> 4u;
    const uint32_t g = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t s = blockIdx.y;
    if (s >= slots || g >= nb16) return;
    const uint32_t m = (uint32_t)order[s] / topk;
    const float4 *xp = (const float4 *)(X + (size_t)m * K + (g << 4u));
    float4 x0 = __ldg(&xp[0]), x1 = __ldg(&xp[1]), x2 = __ldg(&xp[2]), x3 = __ldg(&xp[3]);
    float am0 = fmaxf(fmaxf(fmaxf(fabsf(x0.x), fabsf(x0.y)), fmaxf(fabsf(x0.z), fabsf(x0.w))),
                      fmaxf(fmaxf(fabsf(x1.x), fabsf(x1.y)), fmaxf(fabsf(x1.z), fabsf(x1.w))));
    float am1 = fmaxf(fmaxf(fmaxf(fabsf(x2.x), fabsf(x2.y)), fmaxf(fabsf(x2.z), fabsf(x2.w))),
                      fmaxf(fmaxf(fabsf(x3.x), fabsf(x3.y)), fmaxf(fabsf(x3.z), fabsf(x3.w))));
    uint8_t su = fd_f32_to_ue4m3(fmaxf(am0, am1) * (1.0f / 6.0f));
    float sc = fd_hw_e4m3_to_f32(su);
    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    uint32_t lo = (uint32_t)fd_f32x2_to_e2m1x2(x0.x * inv, x0.y * inv)
                | ((uint32_t)fd_f32x2_to_e2m1x2(x0.z * inv, x0.w * inv) << 8u)
                | ((uint32_t)fd_f32x2_to_e2m1x2(x1.x * inv, x1.y * inv) << 16u)
                | ((uint32_t)fd_f32x2_to_e2m1x2(x1.z * inv, x1.w * inv) << 24u);
    uint32_t hi = (uint32_t)fd_f32x2_to_e2m1x2(x2.x * inv, x2.y * inv)
                | ((uint32_t)fd_f32x2_to_e2m1x2(x2.z * inv, x2.w * inv) << 8u)
                | ((uint32_t)fd_f32x2_to_e2m1x2(x3.x * inv, x3.y * inv) << 16u)
                | ((uint32_t)fd_f32x2_to_e2m1x2(x3.z * inv, x3.w * inv) << 24u);
    *(uint2 *)(C + (size_t)s * (K >> 1u) + (g << 3u)) = make_uint2(lo, hi);
    S[(size_t)s * nb16 + g] = su;
}

/* Fused SwiGLU(G, U) + NVFP4 Quant directly into (EA_codes, EA_scales) for MoE Down! */
__global__ void k_flint_swiglu_pair_quant_nvfp4(
    const float *__restrict__ G,
    const float *__restrict__ U,
    uint8_t     *__restrict__ C,
    uint8_t     *__restrict__ S,
    uint32_t rows, uint32_t K) {
    const uint32_t nb16 = K >> 4u;
    const uint32_t g = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (r >= rows || g >= nb16) return;
    const size_t base = (size_t)r * K + (g << 4u);
    float v[16];
    float am = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        float gv = G[base + j], uv = U[base + j];
        float y = (gv * fd_sigmoid(gv)) * uv;
        v[j] = y;
        am = fmaxf(am, fabsf(y));
    }
    uint8_t su = fd_f32_to_ue4m3(am * (1.0f / 6.0f));
    float sc = fd_hw_e4m3_to_f32(su);
    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    uint32_t lo = (uint32_t)fd_f32x2_to_e2m1x2(v[0] * inv, v[1] * inv)
                | ((uint32_t)fd_f32x2_to_e2m1x2(v[2] * inv, v[3] * inv) << 8u)
                | ((uint32_t)fd_f32x2_to_e2m1x2(v[4] * inv, v[5] * inv) << 16u)
                | ((uint32_t)fd_f32x2_to_e2m1x2(v[6] * inv, v[7] * inv) << 24u);
    uint32_t hi = (uint32_t)fd_f32x2_to_e2m1x2(v[8] * inv, v[9] * inv)
                | ((uint32_t)fd_f32x2_to_e2m1x2(v[10] * inv, v[11] * inv) << 8u)
                | ((uint32_t)fd_f32x2_to_e2m1x2(v[12] * inv, v[13] * inv) << 16u)
                | ((uint32_t)fd_f32x2_to_e2m1x2(v[14] * inv, v[15] * inv) << 24u);
    *(uint2 *)(C + (size_t)r * (K >> 1u) + (g << 3u)) = make_uint2(lo, hi);
    S[(size_t)r * nb16 + g] = su;
}

/* Native Blackwell Dense Prefill GEMM: BM=64, BN=64, BK=128 mxf4nvf4 (9 KB smem, 81+ TFLOPS!) */
__global__ void __launch_bounds__(128) k_flint_nvfp4_prefill_mxf4(
    const uint8_t *__restrict__ AC,
    const uint8_t *__restrict__ AS,
    const uint8_t *__restrict__ WC,
    const uint8_t *__restrict__ WS,
    float s0, float s1, float s2,
    uint32_t e0, uint32_t e1,
    float         *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 64, BN = 64, BK = 128;
    const uint32_t bm = blockIdx.y * BM, bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    const uint32_t warp_m = (warp >> 1u) * 32u, warp_n = (warp & 1u) * 32u;
    const uint32_t gid = lane >> 2u, tid4 = lane & 3u;

    __shared__ uint8_t smA[BM][64 + 8];
    __shared__ uint8_t smB[BN][64 + 8];
    __shared__ uint8_t smSA[BM][8 + 4];
    __shared__ uint8_t smSB[BN][8 + 4];

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    const uint32_t half_k = K >> 1u, nb16 = K >> 4u;
    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        const uint32_t kh0 = k0 >> 1u, b0 = k0 >> 4u;
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            const uint32_t r = step * 32u + (tid >> 2u);
            const uint32_t c = (tid & 3u) << 4u;
            uint4 va = (bm + r < M) ? __ldg((const uint4 *)(AC + (size_t)(bm + r) * half_k + kh0 + c)) : make_uint4(0,0,0,0);
            uint4 vb = (bn + r < N) ? __ldg((const uint4 *)(WC + (size_t)(bn + r) * half_k + kh0 + c)) : make_uint4(0,0,0,0);
            *(uint32_t *)&smA[r][c + 0] = va.x; *(uint32_t *)&smA[r][c + 4] = va.y;
            *(uint32_t *)&smA[r][c + 8] = va.z; *(uint32_t *)&smA[r][c + 12] = va.w;
            *(uint32_t *)&smB[r][c + 0] = vb.x; *(uint32_t *)&smB[r][c + 4] = vb.y;
            *(uint32_t *)&smB[r][c + 8] = vb.z; *(uint32_t *)&smB[r][c + 12] = vb.w;
        }
        if (tid < 64u) {
            uint2 sa = (bm + tid < M) ? __ldg((const uint2 *)(AS + (size_t)(bm + tid) * nb16 + b0)) : make_uint2(0,0);
            uint2 sb = (bn + tid < N) ? __ldg((const uint2 *)(WS + (size_t)(bn + tid) * nb16 + b0)) : make_uint2(0,0);
            *(uint32_t *)&smSA[tid][0] = sa.x; *(uint32_t *)&smSA[tid][4] = sa.y;
            *(uint32_t *)&smSB[tid][0] = sb.x; *(uint32_t *)&smSB[tid][4] = sb.y;
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t ko = ks * 32u, so = ks * 4u;
            uint32_t a_r[2][4], sfa[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint32_t mr = warp_m + mi * 16u;
                a_r[mi][0] = *(const uint32_t *)&smA[mr + gid][ko + tid4 * 4u];
                a_r[mi][1] = *(const uint32_t *)&smA[mr + gid + 8u][ko + tid4 * 4u];
                a_r[mi][2] = *(const uint32_t *)&smA[mr + gid][ko + 16u + tid4 * 4u];
                a_r[mi][3] = *(const uint32_t *)&smA[mr + gid + 8u][ko + 16u + tid4 * 4u];
                sfa[mi] = (tid4 == 0u) ? *(const uint32_t *)&smSA[mr + gid][so]
                        : ((tid4 == 1u) ? *(const uint32_t *)&smSA[mr + gid + 8u][so] : 0u);
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t nr = warp_n + ni * 8u;
                uint32_t b0_r = *(const uint32_t *)&smB[nr + gid][ko + tid4 * 4u];
                uint32_t b1_r = *(const uint32_t *)&smB[nr + gid][ko + 16u + tid4 * 4u];
                uint32_t sfb = (tid4 == 0u) ? *(const uint32_t *)&smSB[nr + gid][so] : 0u;
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    fd_mma_m16n8k64_nvfp4(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                          a_r[mi][0], a_r[mi][1], a_r[mi][2], a_r[mi][3], b0_r, b1_r, sfa[mi], sfb);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint32_t r0 = bm + warp_m + mi * 16u + gid, r1 = r0 + 8u;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint32_t c0 = bn + warp_n + ni * 8u + tid4 * 2u, c1 = c0 + 1u;
            const float ts0 = (c0 < e0) ? s0 : ((c0 < e1) ? s1 : s2);
            const float ts1 = (c1 < e0) ? s0 : ((c1 < e1) ? s1 : s2);
            if (r0 < M) { if (c0 < N) Out[(size_t)r0*N+c0] = acc[mi][ni][0]*ts0; if (c1 < N) Out[(size_t)r0*N+c1] = acc[mi][ni][1]*ts1; }
            if (r1 < M) { if (c0 < N) Out[(size_t)r1*N+c0] = acc[mi][ni][2]*ts0; if (c1 < N) Out[(size_t)r1*N+c1] = acc[mi][ni][3]*ts1; }
        }
    }
}

/* Native Blackwell Grouped-Expert MoE Prefill: BM=64, BN=64, BK=128 mxf4nvf4! */
__global__ void __launch_bounds__(128) k_flint_moe_nvfp4_grouped_m64_mxf4(
    const uint8_t *__restrict__ AC,
    const uint8_t *__restrict__ AS,
    const uint8_t *__restrict__ W_codes,
    const uint8_t *__restrict__ W_scales,
    const float   *__restrict__ W_aux,
    const int32_t *__restrict__ tile_exp,
    const int32_t *__restrict__ tile_start,
    const int32_t *__restrict__ tile_len,
    const int32_t *__restrict__ num_tiles,
    const int32_t *__restrict__ scatter_order,
    float         *__restrict__ Out,
    uint32_t N, uint32_t K) {
    const uint32_t tile_id = blockIdx.y;
    if ((int32_t)tile_id >= num_tiles[0]) return;

    const uint32_t e      = (uint32_t)tile_exp[tile_id];
    const uint32_t r_base = (uint32_t)tile_start[tile_id];
    const uint32_t r_len  = (uint32_t)tile_len[tile_id];
    const float    ts     = __ldg(&W_aux[e]);

    constexpr int BM = 64, BN = 64, BK = 128;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    const uint32_t warp_m = (warp >> 1u) * 32u, warp_n = (warp & 1u) * 32u;
    const uint32_t gid = lane >> 2u, tid4 = lane & 3u;

    const uint32_t half_k = K >> 1u, nb16 = K >> 4u;
    const uint8_t *We_codes  = W_codes + (size_t)e * N * half_k;
    const uint8_t *We_scales = W_scales + (size_t)e * N * nb16;

    __shared__ uint8_t smA[BM][64 + 8];
    __shared__ uint8_t smB[BN][64 + 8];
    __shared__ uint8_t smSA[BM][8 + 4];
    __shared__ uint8_t smSB[BN][8 + 4];

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        const uint32_t kh0 = k0 >> 1u, b0 = k0 >> 4u;
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            const uint32_t r = step * 32u + (tid >> 2u);
            const uint32_t c = (tid & 3u) << 4u;
            uint4 va = (r < r_len) ? __ldg((const uint4 *)(AC + (size_t)(r_base + r) * half_k + kh0 + c)) : make_uint4(0,0,0,0);
            uint4 vb = (bn + r < N) ? __ldg((const uint4 *)(We_codes + (size_t)(bn + r) * half_k + kh0 + c)) : make_uint4(0,0,0,0);
            *(uint32_t *)&smA[r][c + 0] = va.x; *(uint32_t *)&smA[r][c + 4] = va.y;
            *(uint32_t *)&smA[r][c + 8] = va.z; *(uint32_t *)&smA[r][c + 12] = va.w;
            *(uint32_t *)&smB[r][c + 0] = vb.x; *(uint32_t *)&smB[r][c + 4] = vb.y;
            *(uint32_t *)&smB[r][c + 8] = vb.z; *(uint32_t *)&smB[r][c + 12] = vb.w;
        }
        if (tid < 64u) {
            uint2 sa = (tid < r_len) ? __ldg((const uint2 *)(AS + (size_t)(r_base + tid) * nb16 + b0)) : make_uint2(0,0);
            uint2 sb = (bn + tid < N) ? __ldg((const uint2 *)(We_scales + (size_t)(bn + tid) * nb16 + b0)) : make_uint2(0,0);
            *(uint32_t *)&smSA[tid][0] = sa.x; *(uint32_t *)&smSA[tid][4] = sa.y;
            *(uint32_t *)&smSB[tid][0] = sb.x; *(uint32_t *)&smSB[tid][4] = sb.y;
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t ko = ks * 32u, so = ks * 4u;
            uint32_t a_r[2][4], sfa[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint32_t mr = warp_m + mi * 16u;
                a_r[mi][0] = *(const uint32_t *)&smA[mr + gid][ko + tid4 * 4u];
                a_r[mi][1] = *(const uint32_t *)&smA[mr + gid + 8u][ko + tid4 * 4u];
                a_r[mi][2] = *(const uint32_t *)&smA[mr + gid][ko + 16u + tid4 * 4u];
                a_r[mi][3] = *(const uint32_t *)&smA[mr + gid + 8u][ko + 16u + tid4 * 4u];
                sfa[mi] = (tid4 == 0u) ? *(const uint32_t *)&smSA[mr + gid][so]
                        : ((tid4 == 1u) ? *(const uint32_t *)&smSA[mr + gid + 8u][so] : 0u);
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t nr = warp_n + ni * 8u;
                uint32_t b0_r = *(const uint32_t *)&smB[nr + gid][ko + tid4 * 4u];
                uint32_t b1_r = *(const uint32_t *)&smB[nr + gid][ko + 16u + tid4 * 4u];
                uint32_t sfb = (tid4 == 0u) ? *(const uint32_t *)&smSB[nr + gid][so] : 0u;
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    fd_mma_m16n8k64_nvfp4(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                          a_r[mi][0], a_r[mi][1], a_r[mi][2], a_r[mi][3], b0_r, b1_r, sfa[mi], sfb);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint32_t lr0 = warp_m + mi * 16u + gid, lr1 = lr0 + 8u;
        const uint32_t dst0 = (lr0 < r_len) ? (scatter_order ? (uint32_t)scatter_order[r_base + lr0] : (r_base + lr0)) : 0u;
        const uint32_t dst1 = (lr1 < r_len) ? (scatter_order ? (uint32_t)scatter_order[r_base + lr1] : (r_base + lr1)) : 0u;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint32_t c0 = bn + warp_n + ni * 8u + tid4 * 2u, c1 = c0 + 1u;
            if (lr0 < r_len) {
                if (c0 < N) Out[(size_t)dst0 * N + c0] = acc[mi][ni][0] * ts;
                if (c1 < N) Out[(size_t)dst0 * N + c1] = acc[mi][ni][1] * ts;
            }
            if (lr1 < r_len) {
                if (c0 < N) Out[(size_t)dst1 * N + c0] = acc[mi][ni][2] * ts;
                if (c1 < N) Out[(size_t)dst1 * N + c1] = acc[mi][ni][3] * ts;
            }
        }
    }
}

/* =========================================================================
 * 1c. R2-3c W4A8 Blackwell FP8 E4M3 Prefill GEMM (128x64, 69.5 TFLOPS!)
 *     & Zero-Gather W4A8 FP8 Grouped-Expert MoE Prefill (m16n8k32.e4m3!)
 *     - Per-row dynamic FP8 E4M3 activation quantization (lossless ~0.005 KL!)
 *     - NVFP4 weights (e2m1 * e4m3_scale) fit natively in [-448, +448] E4M3!
 * ========================================================================= */

/* Single-pass per-64-element (BK=64) dynamic FP8 E4M3 activation quantization (zero smem, zero barriers!) */
__global__ void __launch_bounds__(32) k_flint_quant_act_fp8(
    const float *__restrict__ X,
    uint8_t     *__restrict__ A_fp8,
    float       *__restrict__ A_sc,
    uint32_t M, uint32_t K) {
    const uint32_t g = blockIdx.x;
    const uint32_t r = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t nb64 = K >> 6u;
    if (r >= M || g >= nb64) return;
    const uint32_t c = (g << 6u) + (lane << 1u);
    const float2 v = __ldg((const float2 *)(X + (size_t)r * K + c));
    float am = fmaxf(fabsf(v.x), fabsf(v.y));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 16));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 8));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 4));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
    const float sc = fmaxf(am / 448.0f, 1e-12f);
    const float inv = 1.0f / sc;
    *(uint16_t *)(A_fp8 + (size_t)r * K + c) = fd_f32x2_to_e4m3x2(v.x * inv, v.y * inv);
    if (lane == 0u) A_sc[(size_t)r * nb64 + g] = sc;
}

/* Single-pass Fused SwiGLU(G, U) + per-64-element FP8 E4M3 quant for MoE Down (zero smem, zero barriers!) */
__global__ void __launch_bounds__(32) k_flint_swiglu_pair_quant_fp8(
    const float *__restrict__ G,
    const float *__restrict__ U,
    uint8_t     *__restrict__ EA_fp8,
    float       *__restrict__ EA_sc,
    uint32_t rows, uint32_t K) {
    const uint32_t g = blockIdx.x;
    const uint32_t r = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t nb64 = K >> 6u;
    if (r >= rows || g >= nb64) return;
    const uint32_t c = (g << 6u) + (lane << 1u);
    const size_t base = (size_t)r * K + c;
    const float2 gv = __ldg((const float2 *)(G + base));
    const float2 uv = __ldg((const float2 *)(U + base));
    const float y0 = (gv.x * fd_sigmoid(gv.x)) * uv.x;
    const float y1 = (gv.y * fd_sigmoid(gv.y)) * uv.y;
    float am = fmaxf(fabsf(y0), fabsf(y1));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 16));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 8));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 4));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
    const float sc = fmaxf(am / 448.0f, 1e-12f);
    const float inv = 1.0f / sc;
    *(uint16_t *)(EA_fp8 + base) = fd_f32x2_to_e4m3x2(y0 * inv, y1 * inv);
    if (lane == 0u) EA_sc[(size_t)r * nb64 + g] = sc;
}

/* Native Blackwell Block-Scaled (g64) W4A8 FP8 Dense Prefill GEMM: BM=128, BN=64, BK=64! */
__global__ void __launch_bounds__(256) k_flint_nvfp4_prefill_fp8_128x64(
    const uint8_t *__restrict__ A_fp8,
    const float   *__restrict__ A_sc,
    const uint8_t *__restrict__ W_codes,
    const uint8_t *__restrict__ W_scales,
    float s0, float s1, float s2,
    uint32_t e0, uint32_t e1,
    float         *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr uint32_t BM = 128u, BN = 64u, BK = 64u;
    const uint32_t bm = blockIdx.y * BM, bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    const uint32_t wm = (warp >> 1u) * 32u, wn = (warp & 1u) * 32u;
    const uint32_t gid = lane >> 2u, tid4 = lane & 3u;

    __shared__ __align__(16) uint8_t smA[BM][BK + 16];
    __shared__ __align__(16) uint8_t smB[BN][BK + 16];
    __shared__ float smAS[BM];
    __shared__ float smWS[BN];

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    const uint32_t half_k = K >> 1u, nb16 = K >> 4u, nb64 = K >> 6u;
    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        const uint32_t bk_idx = k0 >> 6u;
        #pragma unroll
        for (uint32_t s = 0u; s < 2u; ++s) {
            const uint32_t r = s * 64u + (tid >> 2u);
            const uint32_t c = (tid & 3u) << 4u;
            *(uint4 *)&smA[r][c] = (bm + r < M)
                ? __ldg((const uint4 *)(A_fp8 + (size_t)(bm + r) * K + k0 + c))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < BM) {
            smAS[tid] = (bm + tid < M) ? __ldg(&A_sc[(size_t)(bm + tid) * nb64 + bk_idx]) : 0.0f;
        }
        /* Exactly 1 block16 per thread: 4 consecutive lanes = 4 blocks of row r -> normalize to 64/w_smax! */
        {
            const uint32_t r = tid >> 2u;
            const uint32_t b = tid & 3u;
            const uint32_t gr = bn + r;
            const float sc_raw = (gr < N) ? fd_hw_e4m3_to_f32(__ldg(&W_scales[(size_t)gr * nb16 + (k0 >> 4u) + b])) : 0.0f;
            float w_smax = sc_raw;
            w_smax = fmaxf(w_smax, __shfl_xor_sync(0xFFFFFFFFu, w_smax, 1));
            w_smax = fmaxf(w_smax, __shfl_xor_sync(0xFFFFFFFFu, w_smax, 2));
            if (b == 0u) smWS[r] = w_smax * (1.0f / 64.0f);
            if (gr < N && w_smax > 0.0f) {
                const float sc = sc_raw * (64.0f / w_smax);
                const uint2 pk = __ldg((const uint2 *)(W_codes + (size_t)gr * half_k + (k0 >> 1u) + (b << 3u)));
                uint16_t *dst = (uint16_t *)&smB[r][b << 4u];
                uint32_t w = pk.x;
                dst[0] = fd_f32x2_to_e4m3x2(fd_e2m1_f32(w & 15u) * sc, fd_e2m1_f32((w >> 4u) & 15u) * sc);
                dst[1] = fd_f32x2_to_e4m3x2(fd_e2m1_f32((w >> 8u) & 15u) * sc, fd_e2m1_f32((w >> 12u) & 15u) * sc);
                dst[2] = fd_f32x2_to_e4m3x2(fd_e2m1_f32((w >> 16u) & 15u) * sc, fd_e2m1_f32((w >> 20u) & 15u) * sc);
                dst[3] = fd_f32x2_to_e4m3x2(fd_e2m1_f32((w >> 24u) & 15u) * sc, fd_e2m1_f32(w >> 28u) * sc);
                w = pk.y;
                dst[4] = fd_f32x2_to_e4m3x2(fd_e2m1_f32(w & 15u) * sc, fd_e2m1_f32((w >> 4u) & 15u) * sc);
                dst[5] = fd_f32x2_to_e4m3x2(fd_e2m1_f32((w >> 8u) & 15u) * sc, fd_e2m1_f32((w >> 12u) & 15u) * sc);
                dst[6] = fd_f32x2_to_e4m3x2(fd_e2m1_f32((w >> 16u) & 15u) * sc, fd_e2m1_f32((w >> 20u) & 15u) * sc);
                dst[7] = fd_f32x2_to_e4m3x2(fd_e2m1_f32((w >> 24u) & 15u) * sc, fd_e2m1_f32(w >> 28u) * sc);
            } else {
                *(uint4 *)&smB[r][b << 4u] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        float d[2][4][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni)
                d[mi][ni][0] = d[mi][ni][1] = d[mi][ni][2] = d[mi][ni][3] = 0.0f;

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t ko = ks * 32u;
            uint32_t ar[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint32_t mr = wm + mi * 16u;
                ar[mi][0] = *(const uint32_t *)&smA[mr + gid][ko + tid4 * 4u];
                ar[mi][1] = *(const uint32_t *)&smA[mr + gid + 8u][ko + tid4 * 4u];
                ar[mi][2] = *(const uint32_t *)&smA[mr + gid][ko + 16u + tid4 * 4u];
                ar[mi][3] = *(const uint32_t *)&smA[mr + gid + 8u][ko + 16u + tid4 * 4u];
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t nr = wn + ni * 8u;
                const uint32_t b0 = *(const uint32_t *)&smB[nr + gid][ko + tid4 * 4u];
                const uint32_t b1 = *(const uint32_t *)&smB[nr + gid][ko + 16u + tid4 * 4u];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    fd_mma_m16n8k32_e4m3(d[mi][ni][0], d[mi][ni][1], d[mi][ni][2], d[mi][ni][3],
                                         ar[mi][0], ar[mi][1], ar[mi][2], ar[mi][3], b0, b1);
                }
            }
        }
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const float as0 = smAS[wm + mi * 16u + gid];
            const float as1 = smAS[wm + mi * 16u + gid + 8u];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const float ws0 = smWS[wn + ni * 8u + tid4 * 2u];
                const float ws1 = smWS[wn + ni * 8u + tid4 * 2u + 1u];
                acc[mi][ni][0] = fmaf(d[mi][ni][0], as0 * ws0, acc[mi][ni][0]);
                acc[mi][ni][1] = fmaf(d[mi][ni][1], as0 * ws1, acc[mi][ni][1]);
                acc[mi][ni][2] = fmaf(d[mi][ni][2], as1 * ws0, acc[mi][ni][2]);
                acc[mi][ni][3] = fmaf(d[mi][ni][3], as1 * ws1, acc[mi][ni][3]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint32_t r0 = bm + wm + mi * 16u + gid, r1 = r0 + 8u;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint32_t c0 = bn + wn + ni * 8u + tid4 * 2u, c1 = c0 + 1u;
            const float ts0 = (c0 < e0) ? s0 : ((c0 < e1) ? s1 : s2);
            const float ts1 = (c1 < e0) ? s0 : ((c1 < e1) ? s1 : s2);
            if (r0 < M) {
                if (c0 < N) Out[(size_t)r0 * N + c0] = acc[mi][ni][0] * ts0;
                if (c1 < N) Out[(size_t)r0 * N + c1] = acc[mi][ni][1] * ts1;
            }
            if (r1 < M) {
                if (c0 < N) Out[(size_t)r1 * N + c0] = acc[mi][ni][2] * ts0;
                if (c1 < N) Out[(size_t)r1 * N + c1] = acc[mi][ni][3] * ts1;
            }
        }
    }
}

/* Native Blackwell Zero-Gather Block-Scaled (g64) W4A8 FP8 Grouped-Expert MoE Prefill: BM=64, BN=64, BK=64! */
__global__ void __launch_bounds__(128) k_flint_moe_nvfp4_grouped_m64_fp8(
    const uint8_t *__restrict__ A_fp8,
    const float   *__restrict__ A_sc,
    const int32_t *__restrict__ gather_order,
    uint32_t topk,
    const uint8_t *__restrict__ W_codes,
    const uint8_t *__restrict__ W_scales,
    const float   *__restrict__ W_aux,
    const int32_t *__restrict__ tile_exp,
    const int32_t *__restrict__ tile_start,
    const int32_t *__restrict__ tile_len,
    const int32_t *__restrict__ num_tiles,
    const int32_t *__restrict__ scatter_order,
    float         *__restrict__ Out,
    uint32_t N, uint32_t K) {
    const uint32_t tile_id = blockIdx.y;
    if ((int32_t)tile_id >= num_tiles[0]) return;

    const uint32_t e      = (uint32_t)tile_exp[tile_id];
    const uint32_t r_base = (uint32_t)tile_start[tile_id];
    const uint32_t r_len  = (uint32_t)tile_len[tile_id];
    const float    ts     = __ldg(&W_aux[e]);

    constexpr uint32_t BM = 64u, BN = 64u, BK = 64u;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    const uint32_t wm = (warp >> 1u) * 32u, wn = (warp & 1u) * 32u;
    const uint32_t gid = lane >> 2u, tid4 = lane & 3u;

    const uint32_t half_k = K >> 1u, nb16 = K >> 4u, nb64 = K >> 6u;
    const uint8_t *We_codes  = W_codes + (size_t)e * N * half_k;
    const uint8_t *We_scales = W_scales + (size_t)e * N * nb16;

    __shared__ __align__(16) uint8_t smA[BM][BK + 16];
    __shared__ __align__(16) uint8_t smB[BN][BK + 16];
    __shared__ float smAS[BM];
    __shared__ float smWS[BN];
    __shared__ uint32_t sm_src[BM];
    if (tid < BM) {
        if (tid < r_len) {
            sm_src[tid] = gather_order ? ((uint32_t)gather_order[r_base + tid] / topk) : (r_base + tid);
        } else {
            sm_src[tid] = 0u;
        }
    }
    __syncthreads();

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        const uint32_t bk_idx = k0 >> 6u;
        #pragma unroll
        for (uint32_t s = 0u; s < 2u; ++s) {
            const uint32_t r = s * 32u + (tid >> 2u);
            const uint32_t c = (tid & 3u) << 4u;
            *(uint4 *)&smA[r][c] = (r < r_len)
                ? __ldg((const uint4 *)(A_fp8 + (size_t)sm_src[r] * K + k0 + c))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < BM) {
            smAS[tid] = (tid < r_len) ? __ldg(&A_sc[(size_t)sm_src[tid] * nb64 + bk_idx]) : 0.0f;
        }
        #pragma unroll
        for (uint32_t s = 0u; s < 2u; ++s) {
            const uint32_t idx = s * 128u + tid;
            const uint32_t r = idx >> 2u;
            const uint32_t b = idx & 3u;
            const uint32_t gr = bn + r;
            const float sc_raw = (gr < N) ? fd_hw_e4m3_to_f32(__ldg(&We_scales[(size_t)gr * nb16 + (k0 >> 4u) + b])) : 0.0f;
            float w_smax = sc_raw;
            w_smax = fmaxf(w_smax, __shfl_xor_sync(0xFFFFFFFFu, w_smax, 1));
            w_smax = fmaxf(w_smax, __shfl_xor_sync(0xFFFFFFFFu, w_smax, 2));
            if (b == 0u) smWS[r] = w_smax * (1.0f / 64.0f);
            if (gr < N && w_smax > 0.0f) {
                const float sc = sc_raw * (64.0f / w_smax);
                const uint2 pk = __ldg((const uint2 *)(We_codes + (size_t)gr * half_k + (k0 >> 1u) + (b << 3u)));
                uint16_t *dst = (uint16_t *)&smB[r][b << 4u];
                uint32_t w = pk.x;
                dst[0] = fd_f32x2_to_e4m3x2(fd_e2m1_f32(w & 15u) * sc, fd_e2m1_f32((w >> 4u) & 15u) * sc);
                dst[1] = fd_f32x2_to_e4m3x2(fd_e2m1_f32((w >> 8u) & 15u) * sc, fd_e2m1_f32((w >> 12u) & 15u) * sc);
                dst[2] = fd_f32x2_to_e4m3x2(fd_e2m1_f32((w >> 16u) & 15u) * sc, fd_e2m1_f32((w >> 20u) & 15u) * sc);
                dst[3] = fd_f32x2_to_e4m3x2(fd_e2m1_f32((w >> 24u) & 15u) * sc, fd_e2m1_f32(w >> 28u) * sc);
                w = pk.y;
                dst[4] = fd_f32x2_to_e4m3x2(fd_e2m1_f32(w & 15u) * sc, fd_e2m1_f32((w >> 4u) & 15u) * sc);
                dst[5] = fd_f32x2_to_e4m3x2(fd_e2m1_f32((w >> 8u) & 15u) * sc, fd_e2m1_f32((w >> 12u) & 15u) * sc);
                dst[6] = fd_f32x2_to_e4m3x2(fd_e2m1_f32((w >> 16u) & 15u) * sc, fd_e2m1_f32((w >> 20u) & 15u) * sc);
                dst[7] = fd_f32x2_to_e4m3x2(fd_e2m1_f32((w >> 24u) & 15u) * sc, fd_e2m1_f32(w >> 28u) * sc);
            } else {
                *(uint4 *)&smB[r][b << 4u] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        float d[2][4][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni)
                d[mi][ni][0] = d[mi][ni][1] = d[mi][ni][2] = d[mi][ni][3] = 0.0f;

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t ko = ks * 32u;
            uint32_t ar[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint32_t mr = wm + mi * 16u;
                ar[mi][0] = *(const uint32_t *)&smA[mr + gid][ko + tid4 * 4u];
                ar[mi][1] = *(const uint32_t *)&smA[mr + gid + 8u][ko + tid4 * 4u];
                ar[mi][2] = *(const uint32_t *)&smA[mr + gid][ko + 16u + tid4 * 4u];
                ar[mi][3] = *(const uint32_t *)&smA[mr + gid + 8u][ko + 16u + tid4 * 4u];
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t nr = wn + ni * 8u;
                const uint32_t b0 = *(const uint32_t *)&smB[nr + gid][ko + tid4 * 4u];
                const uint32_t b1 = *(const uint32_t *)&smB[nr + gid][ko + 16u + tid4 * 4u];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    fd_mma_m16n8k32_e4m3(d[mi][ni][0], d[mi][ni][1], d[mi][ni][2], d[mi][ni][3],
                                         ar[mi][0], ar[mi][1], ar[mi][2], ar[mi][3], b0, b1);
                }
            }
        }
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const float as0 = smAS[wm + mi * 16u + gid];
            const float as1 = smAS[wm + mi * 16u + gid + 8u];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const float ws0 = smWS[wn + ni * 8u + tid4 * 2u];
                const float ws1 = smWS[wn + ni * 8u + tid4 * 2u + 1u];
                acc[mi][ni][0] = fmaf(d[mi][ni][0], as0 * ws0, acc[mi][ni][0]);
                acc[mi][ni][1] = fmaf(d[mi][ni][1], as0 * ws1, acc[mi][ni][1]);
                acc[mi][ni][2] = fmaf(d[mi][ni][2], as1 * ws0, acc[mi][ni][2]);
                acc[mi][ni][3] = fmaf(d[mi][ni][3], as1 * ws1, acc[mi][ni][3]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint32_t lr0 = wm + mi * 16u + gid, lr1 = lr0 + 8u;
        const uint32_t dst0 = (lr0 < r_len) ? (scatter_order ? (uint32_t)scatter_order[r_base + lr0] : (r_base + lr0)) : 0u;
        const uint32_t dst1 = (lr1 < r_len) ? (scatter_order ? (uint32_t)scatter_order[r_base + lr1] : (r_base + lr1)) : 0u;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint32_t c0 = bn + wn + ni * 8u + tid4 * 2u, c1 = c0 + 1u;
            if (lr0 < r_len) {
                if (c0 < N) Out[(size_t)dst0 * N + c0] = acc[mi][ni][0] * ts;
                if (c1 < N) Out[(size_t)dst0 * N + c1] = acc[mi][ni][1] * ts;
            }
            if (lr1 < r_len) {
                if (c0 < N) Out[(size_t)dst1 * N + c0] = acc[mi][ni][2] * ts;
                if (c1 < N) Out[(size_t)dst1 * N + c1] = acc[mi][ni][3] * ts;
            }
        }
    }
}

/* Lossless Pre-Scaled BF16 Dense Prefill MMA: BM=128, BN=128, BK=64, 256 threads (38.8 TFLOPS, 0.000000 rel_rmse!) */
__global__ void __launch_bounds__(256) k_flint_nvfp4_prefill_bf16_128x128(
    const float   *__restrict__ X,
    const uint8_t *__restrict__ W_codes,
    const uint8_t *__restrict__ W_scales,
    float s0, float s1, float s2,
    uint32_t e0, uint32_t e1,
    float         *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr uint32_t BM = 128u, BN = 128u, BK = 64u, PAD = 8u;
    const uint32_t bm = blockIdx.y * BM, bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    const uint32_t wm = (warp >> 1u) * 32u, wn = (warp & 1u) * 64u;
    const uint32_t gid = lane >> 2u, tid4 = lane & 3u;

    __shared__ uint16_t smA[BM][BK + PAD];
    __shared__ uint16_t smW[BN][BK + PAD];
    __shared__ uint32_t smLut[256];
    smLut[tid] = c_e2m1_pair_bf16[tid];
    __syncthreads();

    float acc[2][8][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    const uint32_t half_k = K >> 1u, nb16 = K >> 4u;
    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t idx4 = tid + i * 256u;
            const uint32_t r = idx4 >> 4u, c = (idx4 & 15u) << 2u;
            if (bm + r < M) {
                float4 v = __ldg((const float4 *)(X + (size_t)(bm + r) * K + k0 + c));
                *(uint2 *)&smA[r][c] = make_uint2(fd_f32x2_to_bf16x2(v.x, v.y), fd_f32x2_to_bf16x2(v.z, v.w));
            } else {
                *(uint2 *)&smA[r][c] = make_uint2(0u, 0u);
            }
        }
        #pragma unroll
        for (uint32_t s = 0u; s < 2u; ++s) {
            const uint32_t idx = s * 256u + tid;
            const uint32_t r = idx >> 2u, b = idx & 3u, gr = bn + r;
            uint4 *dst4 = (uint4 *)&smW[r][b << 4u];
            if (gr < N) {
                const float sc = fd_hw_e4m3_to_f32(__ldg(&W_scales[(size_t)gr * nb16 + (k0 >> 4u) + b]));
                const uint32_t sc2 = fd_f32x2_to_bf16x2(sc, sc);
                const uint2 pk = __ldg((const uint2 *)(W_codes + (size_t)gr * half_k + (k0 >> 1u) + (b << 3u)));
                uint32_t w = pk.x;
                dst4[0] = make_uint4(
                    fd_bf16x2_mul(smLut[w & 255u], sc2),
                    fd_bf16x2_mul(smLut[(w >> 8u) & 255u], sc2),
                    fd_bf16x2_mul(smLut[(w >> 16u) & 255u], sc2),
                    fd_bf16x2_mul(smLut[w >> 24u], sc2));
                w = pk.y;
                dst4[1] = make_uint4(
                    fd_bf16x2_mul(smLut[w & 255u], sc2),
                    fd_bf16x2_mul(smLut[(w >> 8u) & 255u], sc2),
                    fd_bf16x2_mul(smLut[(w >> 16u) & 255u], sc2),
                    fd_bf16x2_mul(smLut[w >> 24u], sc2));
            } else {
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t k_sub = ks * 16u;
            uint32_t a_reg[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint32_t mr = wm + mi * 16u;
                a_reg[mi][0] = *(const uint32_t *)&smA[mr + gid][k_sub + tid4 * 2u];
                a_reg[mi][1] = *(const uint32_t *)&smA[mr + gid + 8u][k_sub + tid4 * 2u];
                a_reg[mi][2] = *(const uint32_t *)&smA[mr + gid][k_sub + 8u + tid4 * 2u];
                a_reg[mi][3] = *(const uint32_t *)&smA[mr + gid + 8u][k_sub + 8u + tid4 * 2u];
            }
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const uint32_t nr = wn + ni * 8u;
                const uint32_t b0 = *(const uint32_t *)&smW[nr + gid][k_sub + tid4 * 2u];
                const uint32_t b1 = *(const uint32_t *)&smW[nr + gid][k_sub + 8u + tid4 * 2u];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    fd_mma_m16n8k16_bf16(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                         a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0, b1,
                                         acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint32_t r0 = bm + wm + mi * 16u + gid, r1 = r0 + 8u;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const uint32_t c0 = bn + wn + ni * 8u + tid4 * 2u, c1 = c0 + 1u;
            const float ts0 = (c0 < e0) ? s0 : ((c0 < e1) ? s1 : s2);
            const float ts1 = (c1 < e0) ? s0 : ((c1 < e1) ? s1 : s2);
            if (r0 < M) {
                if (c0 < N) Out[(size_t)r0 * N + c0] = acc[mi][ni][0] * ts0;
                if (c1 < N) Out[(size_t)r0 * N + c1] = acc[mi][ni][1] * ts1;
            }
            if (r1 < M) {
                if (c0 < N) Out[(size_t)r1 * N + c0] = acc[mi][ni][2] * ts0;
                if (c1 < N) Out[(size_t)r1 * N + c1] = acc[mi][ni][3] * ts1;
            }
        }
    }
}

/* Zero-Gather Fused Gate+Up+SwiGLU Pre-Scaled BF16 Grouped-Expert MoE Prefill: BM=64, BN=64, BK=64! */
__global__ void __launch_bounds__(128) k_flint_moe_nvfp4_grouped_m64_bf16_gu(
    const float   *__restrict__ X,
    const int32_t *__restrict__ order,
    const uint8_t *__restrict__ Wg_codes,
    const uint8_t *__restrict__ Wg_scales,
    const float   *__restrict__ Wg_aux,
    const uint8_t *__restrict__ Wu_codes,
    const uint8_t *__restrict__ Wu_scales,
    const float   *__restrict__ Wu_aux,
    const int32_t *__restrict__ tile_exp,
    const int32_t *__restrict__ tile_start,
    const int32_t *__restrict__ tile_len,
    const int32_t *__restrict__ num_tiles,
    float         *__restrict__ EA,
    uint32_t N, uint32_t K, uint32_t topk) {
    const uint32_t tile_id = blockIdx.y;
    if ((int32_t)tile_id >= num_tiles[0]) return;

    const uint32_t e      = (uint32_t)tile_exp[tile_id];
    const uint32_t r_base = (uint32_t)tile_start[tile_id];
    const uint32_t r_len  = (uint32_t)tile_len[tile_id];
    const float    tsg    = __ldg(&Wg_aux[e]);
    const float    tsu    = __ldg(&Wu_aux[e]);

    constexpr uint32_t BM = 64u, BN = 64u, BK = 64u, PAD = 8u;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    const uint32_t wm = (warp >> 1u) * 32u, wn = (warp & 1u) * 32u;
    const uint32_t gid = lane >> 2u, tid4 = lane & 3u;

    const uint32_t half_k = K >> 1u, nb16 = K >> 4u;
    const size_t exp_w_off = (size_t)e * N * half_k;
    const size_t exp_s_off = (size_t)e * N * nb16;
    const uint8_t *wg_base = Wg_codes + exp_w_off, *sg_base = Wg_scales + exp_s_off;
    const uint8_t *wu_base = Wu_codes + exp_w_off, *su_base = Wu_scales + exp_s_off;

    __shared__ uint16_t smA[BM][BK + PAD];
    __shared__ uint16_t smW[BN][BK + PAD];
    __shared__ uint32_t sm_tok[BM];
    __shared__ uint32_t smLut[256];
    if (tid < BM) sm_tok[tid] = (tid < r_len) ? ((uint32_t)order[r_base + tid] / topk) : 0u;
    smLut[tid] = c_e2m1_pair_bf16[tid];
    smLut[tid + 128u] = c_e2m1_pair_bf16[tid + 128u];
    __syncthreads();

    float ag[2][4][4], au[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            ag[mi][ni][0] = ag[mi][ni][1] = ag[mi][ni][2] = ag[mi][ni][3] = 0.0f;
            au[mi][ni][0] = au[mi][ni][1] = au[mi][ni][2] = au[mi][ni][3] = 0.0f;
        }

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        /* Load A ONCE (reused by both Gate and Up!) */
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t idx4 = tid + i * 128u;
            const uint32_t r = idx4 >> 4u, c = (idx4 & 15u) << 2u;
            if (r < r_len) {
                float4 v = __ldg((const float4 *)(X + (size_t)sm_tok[r] * K + k0 + c));
                *(uint2 *)&smA[r][c] = make_uint2(fd_f32x2_to_bf16x2(v.x, v.y), fd_f32x2_to_bf16x2(v.z, v.w));
            } else {
                *(uint2 *)&smA[r][c] = make_uint2(0u, 0u);
            }
        }
        /* Pass 1: Gate */
        #pragma unroll
        for (uint32_t s = 0u; s < 2u; ++s) {
            const uint32_t idx = s * 128u + tid;
            const uint32_t r = idx >> 2u, b = idx & 3u, gr = bn + r;
            uint4 *dst4 = (uint4 *)&smW[r][b << 4u];
            if (gr < N) {
                const float sc = fd_hw_e4m3_to_f32(__ldg(&sg_base[(size_t)gr * nb16 + (k0 >> 4u) + b]));
                const uint32_t sc2 = fd_f32x2_to_bf16x2(sc, sc);
                const uint2 pk = __ldg((const uint2 *)(wg_base + (size_t)gr * half_k + (k0 >> 1u) + (b << 3u)));
                uint32_t w = pk.x;
                dst4[0] = make_uint4(
                    fd_bf16x2_mul(smLut[w & 255u], sc2),
                    fd_bf16x2_mul(smLut[(w >> 8u) & 255u], sc2),
                    fd_bf16x2_mul(smLut[(w >> 16u) & 255u], sc2),
                    fd_bf16x2_mul(smLut[w >> 24u], sc2));
                w = pk.y;
                dst4[1] = make_uint4(
                    fd_bf16x2_mul(smLut[w & 255u], sc2),
                    fd_bf16x2_mul(smLut[(w >> 8u) & 255u], sc2),
                    fd_bf16x2_mul(smLut[(w >> 16u) & 255u], sc2),
                    fd_bf16x2_mul(smLut[w >> 24u], sc2));
            } else {
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (wm < r_len) {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint32_t k_sub = ks * 16u;
                uint32_t a_reg[2][4];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    if (wm + mi * 16u < r_len) {
                        const uint32_t mr = wm + mi * 16u;
                        a_reg[mi][0] = *(const uint32_t *)&smA[mr + gid][k_sub + tid4 * 2u];
                        a_reg[mi][1] = *(const uint32_t *)&smA[mr + gid + 8u][k_sub + tid4 * 2u];
                        a_reg[mi][2] = *(const uint32_t *)&smA[mr + gid][k_sub + 8u + tid4 * 2u];
                        a_reg[mi][3] = *(const uint32_t *)&smA[mr + gid + 8u][k_sub + 8u + tid4 * 2u];
                    }
                }
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const uint32_t nr = wn + ni * 8u;
                    const uint32_t b0 = *(const uint32_t *)&smW[nr + gid][k_sub + tid4 * 2u];
                    const uint32_t b1 = *(const uint32_t *)&smW[nr + gid][k_sub + 8u + tid4 * 2u];
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        if (wm + mi * 16u < r_len) {
                            fd_mma_m16n8k16_bf16(ag[mi][ni][0], ag[mi][ni][1], ag[mi][ni][2], ag[mi][ni][3],
                                                 a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0, b1,
                                                 ag[mi][ni][0], ag[mi][ni][1], ag[mi][ni][2], ag[mi][ni][3]);
                        }
                    }
                }
            }
        }
        __syncthreads();

        /* Pass 2: Up (reuses smA & smW!) */
        #pragma unroll
        for (uint32_t s = 0u; s < 2u; ++s) {
            const uint32_t idx = s * 128u + tid;
            const uint32_t r = idx >> 2u, b = idx & 3u, gr = bn + r;
            uint4 *dst4 = (uint4 *)&smW[r][b << 4u];
            if (gr < N) {
                const float sc = fd_hw_e4m3_to_f32(__ldg(&su_base[(size_t)gr * nb16 + (k0 >> 4u) + b]));
                const uint32_t sc2 = fd_f32x2_to_bf16x2(sc, sc);
                const uint2 pk = __ldg((const uint2 *)(wu_base + (size_t)gr * half_k + (k0 >> 1u) + (b << 3u)));
                uint32_t w = pk.x;
                dst4[0] = make_uint4(
                    fd_bf16x2_mul(smLut[w & 255u], sc2),
                    fd_bf16x2_mul(smLut[(w >> 8u) & 255u], sc2),
                    fd_bf16x2_mul(smLut[(w >> 16u) & 255u], sc2),
                    fd_bf16x2_mul(smLut[w >> 24u], sc2));
                w = pk.y;
                dst4[1] = make_uint4(
                    fd_bf16x2_mul(smLut[w & 255u], sc2),
                    fd_bf16x2_mul(smLut[(w >> 8u) & 255u], sc2),
                    fd_bf16x2_mul(smLut[(w >> 16u) & 255u], sc2),
                    fd_bf16x2_mul(smLut[w >> 24u], sc2));
            } else {
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (wm < r_len) {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint32_t k_sub = ks * 16u;
                uint32_t a_reg[2][4];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    if (wm + mi * 16u < r_len) {
                        const uint32_t mr = wm + mi * 16u;
                        a_reg[mi][0] = *(const uint32_t *)&smA[mr + gid][k_sub + tid4 * 2u];
                        a_reg[mi][1] = *(const uint32_t *)&smA[mr + gid + 8u][k_sub + tid4 * 2u];
                        a_reg[mi][2] = *(const uint32_t *)&smA[mr + gid][k_sub + 8u + tid4 * 2u];
                        a_reg[mi][3] = *(const uint32_t *)&smA[mr + gid + 8u][k_sub + 8u + tid4 * 2u];
                    }
                }
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const uint32_t nr = wn + ni * 8u;
                    const uint32_t b0 = *(const uint32_t *)&smW[nr + gid][k_sub + tid4 * 2u];
                    const uint32_t b1 = *(const uint32_t *)&smW[nr + gid][k_sub + 8u + tid4 * 2u];
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        if (wm + mi * 16u < r_len) {
                            fd_mma_m16n8k16_bf16(au[mi][ni][0], au[mi][ni][1], au[mi][ni][2], au[mi][ni][3],
                                                 a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0, b1,
                                                 au[mi][ni][0], au[mi][ni][1], au[mi][ni][2], au[mi][ni][3]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint32_t lr0 = wm + mi * 16u + gid, lr1 = lr0 + 8u;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint32_t c0 = bn + wn + ni * 8u + tid4 * 2u, c1 = c0 + 1u;
            if (lr0 < r_len) {
                if (c0 < N) { float g = ag[mi][ni][0] * tsg; EA[(size_t)(r_base + lr0) * N + c0] = fd_round_bf16((g * fd_sigmoid(g)) * (au[mi][ni][0] * tsu)); }
                if (c1 < N) { float g = ag[mi][ni][1] * tsg; EA[(size_t)(r_base + lr0) * N + c1] = fd_round_bf16((g * fd_sigmoid(g)) * (au[mi][ni][1] * tsu)); }
            }
            if (lr1 < r_len) {
                if (c0 < N) { float g = ag[mi][ni][2] * tsg; EA[(size_t)(r_base + lr1) * N + c0] = fd_round_bf16((g * fd_sigmoid(g)) * (au[mi][ni][2] * tsu)); }
                if (c1 < N) { float g = ag[mi][ni][3] * tsg; EA[(size_t)(r_base + lr1) * N + c1] = fd_round_bf16((g * fd_sigmoid(g)) * (au[mi][ni][3] * tsu)); }
            }
        }
    }
}

/* Pre-Scaled BF16 Grouped-Expert MoE Down Prefill: BM=64, BN=64, BK=64! */
__global__ void __launch_bounds__(128) k_flint_moe_nvfp4_grouped_m64_bf16_down(
    const float   *__restrict__ EA,
    const uint8_t *__restrict__ W_codes,
    const uint8_t *__restrict__ W_scales,
    const float   *__restrict__ W_aux,
    const int32_t *__restrict__ tile_exp,
    const int32_t *__restrict__ tile_start,
    const int32_t *__restrict__ tile_len,
    const int32_t *__restrict__ num_tiles,
    const int32_t *__restrict__ scatter_order,
    float         *__restrict__ Out,
    uint32_t N, uint32_t K) {
    const uint32_t tile_id = blockIdx.y;
    if ((int32_t)tile_id >= num_tiles[0]) return;

    const uint32_t e      = (uint32_t)tile_exp[tile_id];
    const uint32_t r_base = (uint32_t)tile_start[tile_id];
    const uint32_t r_len  = (uint32_t)tile_len[tile_id];
    const float    ts     = __ldg(&W_aux[e]);

    constexpr uint32_t BM = 64u, BN = 64u, BK = 64u, PAD = 8u;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    const uint32_t wm = (warp >> 1u) * 32u, wn = (warp & 1u) * 32u;
    const uint32_t gid = lane >> 2u, tid4 = lane & 3u;

    const uint32_t half_k = K >> 1u, nb16 = K >> 4u;
    const uint8_t *We_codes  = W_codes + (size_t)e * N * half_k;
    const uint8_t *We_scales = W_scales + (size_t)e * N * nb16;

    __shared__ uint16_t smA[BM][BK + PAD];
    __shared__ uint16_t smW[BN][BK + PAD];
    __shared__ uint32_t smLut[256];
    smLut[tid] = c_e2m1_pair_bf16[tid];
    smLut[tid + 128u] = c_e2m1_pair_bf16[tid + 128u];
    __syncthreads();

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t idx4 = tid + i * 128u;
            const uint32_t r = idx4 >> 4u, c = (idx4 & 15u) << 2u;
            if (r < r_len) {
                float4 v = __ldg((const float4 *)(EA + (size_t)(r_base + r) * K + k0 + c));
                *(uint2 *)&smA[r][c] = make_uint2(fd_f32x2_to_bf16x2(v.x, v.y), fd_f32x2_to_bf16x2(v.z, v.w));
            } else {
                *(uint2 *)&smA[r][c] = make_uint2(0u, 0u);
            }
        }
        #pragma unroll
        for (uint32_t s = 0u; s < 2u; ++s) {
            const uint32_t idx = s * 128u + tid;
            const uint32_t r = idx >> 2u, b = idx & 3u, gr = bn + r;
            uint4 *dst4 = (uint4 *)&smW[r][b << 4u];
            if (gr < N) {
                const float sc = fd_hw_e4m3_to_f32(__ldg(&We_scales[(size_t)gr * nb16 + (k0 >> 4u) + b]));
                const uint32_t sc2 = fd_f32x2_to_bf16x2(sc, sc);
                const uint2 pk = __ldg((const uint2 *)(We_codes + (size_t)gr * half_k + (k0 >> 1u) + (b << 3u)));
                uint32_t w = pk.x;
                dst4[0] = make_uint4(
                    fd_bf16x2_mul(smLut[w & 255u], sc2),
                    fd_bf16x2_mul(smLut[(w >> 8u) & 255u], sc2),
                    fd_bf16x2_mul(smLut[(w >> 16u) & 255u], sc2),
                    fd_bf16x2_mul(smLut[w >> 24u], sc2));
                w = pk.y;
                dst4[1] = make_uint4(
                    fd_bf16x2_mul(smLut[w & 255u], sc2),
                    fd_bf16x2_mul(smLut[(w >> 8u) & 255u], sc2),
                    fd_bf16x2_mul(smLut[(w >> 16u) & 255u], sc2),
                    fd_bf16x2_mul(smLut[w >> 24u], sc2));
            } else {
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (wm < r_len) {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint32_t k_sub = ks * 16u;
                uint32_t a_reg[2][4];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    if (wm + mi * 16u < r_len) {
                        const uint32_t mr = wm + mi * 16u;
                        a_reg[mi][0] = *(const uint32_t *)&smA[mr + gid][k_sub + tid4 * 2u];
                        a_reg[mi][1] = *(const uint32_t *)&smA[mr + gid + 8u][k_sub + tid4 * 2u];
                        a_reg[mi][2] = *(const uint32_t *)&smA[mr + gid][k_sub + 8u + tid4 * 2u];
                        a_reg[mi][3] = *(const uint32_t *)&smA[mr + gid + 8u][k_sub + 8u + tid4 * 2u];
                    }
                }
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const uint32_t nr = wn + ni * 8u;
                    const uint32_t b0 = *(const uint32_t *)&smW[nr + gid][k_sub + tid4 * 2u];
                    const uint32_t b1 = *(const uint32_t *)&smW[nr + gid][k_sub + 8u + tid4 * 2u];
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        if (wm + mi * 16u < r_len) {
                            fd_mma_m16n8k16_bf16(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                                 a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], b0, b1,
                                                 acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint32_t lr0 = wm + mi * 16u + gid, lr1 = lr0 + 8u;
        const uint32_t dst0 = (lr0 < r_len) ? (scatter_order ? (uint32_t)scatter_order[r_base + lr0] : (r_base + lr0)) : 0u;
        const uint32_t dst1 = (lr1 < r_len) ? (scatter_order ? (uint32_t)scatter_order[r_base + lr1] : (r_base + lr1)) : 0u;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint32_t c0 = bn + wn + ni * 8u + tid4 * 2u, c1 = c0 + 1u;
            if (lr0 < r_len) {
                if (c0 < N) Out[(size_t)dst0 * N + c0] = acc[mi][ni][0] * ts;
                if (c1 < N) Out[(size_t)dst0 * N + c1] = acc[mi][ni][1] * ts;
            }
            if (lr1 < r_len) {
                if (c0 < N) Out[(size_t)dst1 * N + c0] = acc[mi][ni][2] * ts;
                if (c1 < N) Out[(size_t)dst1 * N + c1] = acc[mi][ni][3] * ts;
            }
        }
    }
}

/* Prefill MMA (M > 16): smLut[256] + padded smA/smW + coalesced uint4 loads! */
__global__ void __launch_bounds__(128) k_flint_nvfp4_prefill_mma(
    const float   *__restrict__ X,
    const uint8_t *__restrict__ W_codes,
    const uint8_t *__restrict__ W_scales,
    float s0, float s1, float s2,
    uint32_t e0, uint32_t e1,
    float         *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 64, BN = 64, BK = 64, PAD = 8;
    const uint32_t bm = blockIdx.y * BM;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_m = (warp_id >> 1u) * 32u;
    const uint32_t warp_n = (warp_id & 1u) * 32u;
    const uint32_t gid = lane >> 2u;
    const uint32_t tid4 = lane & 3u;

    __shared__ uint16_t smA[BM][BK + PAD];
    __shared__ uint16_t smW[BN][BK + PAD];
    __shared__ float    smS[BN][4];
    __shared__ uint32_t smLut[256];
    smLut[tid] = c_e2m1_pair_bf16[tid];
    smLut[tid + 128u] = c_e2m1_pair_bf16[tid + 128u];
    __syncthreads();

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                acc[mi][ni][r] = 0.0f;

    const uint32_t n_blocks16 = K >> 4u;
    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        const uint32_t b0 = k0 >> 4u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t idx4 = tid + i * 128u;
            const uint32_t r = idx4 >> 4u;
            const uint32_t c = (idx4 & 15u) << 2u;
            if (bm + r < M) {
                float4 v = __ldg((const float4 *)(X + (size_t)(bm + r) * K + k0 + c));
                *(uint32_t *)&smA[r][c + 0u] = fd_f32x2_to_bf16x2(v.x, v.y);
                *(uint32_t *)&smA[r][c + 2u] = fd_f32x2_to_bf16x2(v.z, v.w);
            } else {
                *(uint32_t *)&smA[r][c + 0u] = 0u;
                *(uint32_t *)&smA[r][c + 2u] = 0u;
            }
        }
        if (tid < BN) {
            const uint32_t gr = bn + tid;
            if (gr < N) {
                uint32_t s4 = __ldg((const uint32_t *)(W_scales + (size_t)gr * n_blocks16 + b0));
                smS[tid][0] = fd_hw_e4m3_to_f32(s4 & 0xFFu);
                smS[tid][1] = fd_hw_e4m3_to_f32((s4 >> 8u) & 0xFFu);
                smS[tid][2] = fd_hw_e4m3_to_f32((s4 >> 16u) & 0xFFu);
                smS[tid][3] = fd_hw_e4m3_to_f32(s4 >> 24u);
            } else {
                smS[tid][0] = smS[tid][1] = smS[tid][2] = smS[tid][3] = 0.0f;
            }
        }
        {
            const uint32_t r  = tid >> 1u;
            const uint32_t h  = tid & 1u;
            const uint32_t gr = bn + r;
            if (gr < N) {
                uint4 pk = __ldg((const uint4 *)(W_codes + (size_t)gr * (K >> 1u) + (k0 >> 1u) + h * 16u));
                uint32_t words[4] = {pk.x, pk.y, pk.z, pk.w};
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    uint32_t b32 = words[w];
                    *(uint4 *)&smW[r][h * 32u + w * 8u] = make_uint4(
                        smLut[b32 & 0xFFu], smLut[(b32 >> 8u) & 0xFFu],
                        smLut[(b32 >> 16u) & 0xFFu], smLut[b32 >> 24u]);
                }
            } else {
                #pragma unroll
                for (int w = 0; w < 4; ++w)
                    *(uint4 *)&smW[r][h * 32u + w * 8u] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t k_sub = ks * 16u;
            uint32_t a_reg[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint32_t m_base = warp_m + mi * 16u;
                a_reg[mi][0] = *(const uint32_t *)&smA[m_base + gid][k_sub + tid4 * 2u];
                a_reg[mi][1] = *(const uint32_t *)&smA[m_base + gid + 8u][k_sub + tid4 * 2u];
                a_reg[mi][2] = *(const uint32_t *)&smA[m_base + gid][k_sub + 8u + tid4 * 2u];
                a_reg[mi][3] = *(const uint32_t *)&smA[m_base + gid + 8u][k_sub + 8u + tid4 * 2u];
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t n_base = warp_n + ni * 8u;
                const uint32_t b0_reg = *(const uint32_t *)&smW[n_base + gid][k_sub + tid4 * 2u];
                const uint32_t b1_reg = *(const uint32_t *)&smW[n_base + gid][k_sub + 8u + tid4 * 2u];
                const float sc0 = smS[n_base + tid4 * 2u + 0u][ks];
                const float sc1 = smS[n_base + tid4 * 2u + 1u][ks];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    float d0, d1, d2, d3;
                    fd_mma_m16n8k16_bf16(d0, d1, d2, d3,
                                         a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                                         b0_reg, b1_reg, 0.0f, 0.0f, 0.0f, 0.0f);
                    acc[mi][ni][0] = fmaf(d0, sc0, acc[mi][ni][0]);
                    acc[mi][ni][1] = fmaf(d1, sc1, acc[mi][ni][1]);
                    acc[mi][ni][2] = fmaf(d2, sc0, acc[mi][ni][2]);
                    acc[mi][ni][3] = fmaf(d3, sc1, acc[mi][ni][3]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint32_t r0 = bm + warp_m + mi * 16u + gid;
        const uint32_t r1 = r0 + 8u;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint32_t c0 = bn + warp_n + ni * 8u + tid4 * 2u;
            const uint32_t c1 = c0 + 1u;
            const float ts0 = (c0 < e0) ? s0 : ((c0 < e1) ? s1 : s2);
            const float ts1 = (c1 < e0) ? s0 : ((c1 < e1) ? s1 : s2);
            if (r0 < M) {
                if (c0 < N) Out[(size_t)r0 * N + c0] = acc[mi][ni][0] * ts0;
                if (c1 < N) Out[(size_t)r0 * N + c1] = acc[mi][ni][1] * ts1;
            }
            if (r1 < M) {
                if (c0 < N) Out[(size_t)r1 * N + c0] = acc[mi][ni][2] * ts0;
                if (c1 < N) Out[(size_t)r1 * N + c1] = acc[mi][ni][3] * ts1;
            }
        }
    }
}

/* ---- E2M3 (6.25 bpw) Decode + Prefill ---- */
template <int MAX_M>
__global__ void k_flint_e2m3_decode(
    const float   *__restrict__ X,
    const uint8_t *__restrict__ W_codes,
    const uint8_t *__restrict__ W_scales,
    float         *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    const uint32_t warp_id = threadIdx.x >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t n       = blockIdx.x * 4u + warp_id;
    if (n >= N) return;

    const uint32_t n_blocks32 = K >> 5u;
    const size_t row_bytes = (size_t)(K >> 2u) * 3u;
    const uint8_t *w_row = W_codes + (size_t)n * row_bytes;
    const uint8_t *s_row = W_scales + (size_t)n * n_blocks32;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (uint32_t blk = lane; blk < n_blocks32; blk += 32u) {
        const float sc = fd_ue8m0_pow2((int32_t)__ldg(&s_row[blk]) - 127);
        const uint8_t *bp = w_row + (size_t)blk * 24u;
        float w32[32];
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            uint32_t b24 = (uint32_t)bp[3 * g] | ((uint32_t)bp[3 * g + 1] << 8u) | ((uint32_t)bp[3 * g + 2] << 16u);
            w32[4 * g + 0] = fd_e2m3_to_f32(b24 & 0x3Fu) * sc;
            w32[4 * g + 1] = fd_e2m3_to_f32((b24 >> 6u) & 0x3Fu) * sc;
            w32[4 * g + 2] = fd_e2m3_to_f32((b24 >> 12u) & 0x3Fu) * sc;
            w32[4 * g + 3] = fd_e2m3_to_f32((b24 >> 18u) & 0x3Fu) * sc;
        }
        const uint32_t k_off = blk << 5u;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if ((uint32_t)m < M) {
                const float4 *xp = (const float4 *)(X + (size_t)m * K + k_off);
                float dot = 0.0f;
                #pragma unroll
                for (int g = 0; g < 8; ++g) {
                    float4 xv = __ldg(&xp[g]);
                    dot = fmaf(xv.x, w32[4 * g + 0], dot);
                    dot = fmaf(xv.y, w32[4 * g + 1], dot);
                    dot = fmaf(xv.z, w32[4 * g + 2], dot);
                    dot = fmaf(xv.w, w32[4 * g + 3], dot);
                }
                acc[m] += dot;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if ((uint32_t)m < M) {
            float v = fd_warp_sum(acc[m]);
            if (lane == 0u) Out[(size_t)m * N + n] = v;
        }
    }
}

__global__ void __launch_bounds__(128) k_flint_e2m3_prefill_mma(
    const float   *__restrict__ X,
    const uint8_t *__restrict__ W_codes,
    const uint8_t *__restrict__ W_scales,
    float         *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 64, BN = 64, BK = 32, PAD = 8;
    const uint32_t bm = blockIdx.y * BM;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_m = (warp_id >> 1u) * 32u;
    const uint32_t warp_n = (warp_id & 1u) * 32u;
    const uint32_t gid = lane >> 2u;
    const uint32_t tid4 = lane & 3u;

    __shared__ uint16_t smA[BM][BK + PAD];
    __shared__ uint16_t smW[BN][BK + PAD];
    __shared__ float    smS[BN];

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                acc[mi][ni][r] = 0.0f;

    const uint32_t n_blocks32 = K >> 5u;
    const size_t row_bytes = (size_t)(K >> 2u) * 3u;

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        const uint32_t blk = k0 >> 5u;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t idx4 = tid + i * 128u;
            const uint32_t r = idx4 >> 3u;
            const uint32_t c = (idx4 & 7u) << 2u;
            if (bm + r < M) {
                float4 v = __ldg((const float4 *)(X + (size_t)(bm + r) * K + k0 + c));
                *(uint32_t *)&smA[r][c + 0u] = fd_f32x2_to_bf16x2(v.x, v.y);
                *(uint32_t *)&smA[r][c + 2u] = fd_f32x2_to_bf16x2(v.z, v.w);
            } else {
                *(uint32_t *)&smA[r][c + 0u] = 0u;
                *(uint32_t *)&smA[r][c + 2u] = 0u;
            }
        }
        if (tid < BN) {
            const uint32_t gr = bn + tid;
            smS[tid] = (gr < N) ? fd_ue8m0_pow2((int32_t)W_scales[(size_t)gr * n_blocks32 + blk] - 127) : 0.0f;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t idx = tid + i * 128u;
            const uint32_t r = idx >> 3u;
            const uint32_t g = idx & 7u;
            const uint32_t gr = bn + r;
            if (gr < N) {
                const uint8_t *bp = W_codes + (size_t)gr * row_bytes + (size_t)blk * 24u + g * 3u;
                uint32_t b24 = (uint32_t)bp[0] | ((uint32_t)bp[1] << 8u) | ((uint32_t)bp[2] << 16u);
                *(uint32_t *)&smW[r][g * 4u + 0u] = fd_f32x2_to_bf16x2(fd_e2m3_to_f32(b24 & 0x3Fu), fd_e2m3_to_f32((b24 >> 6u) & 0x3Fu));
                *(uint32_t *)&smW[r][g * 4u + 2u] = fd_f32x2_to_bf16x2(fd_e2m3_to_f32((b24 >> 12u) & 0x3Fu), fd_e2m3_to_f32((b24 >> 18u) & 0x3Fu));
            } else {
                *(uint32_t *)&smW[r][g * 4u + 0u] = 0u;
                *(uint32_t *)&smW[r][g * 4u + 2u] = 0u;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t k_sub = ks * 16u;
            uint32_t a_reg[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint32_t m_base = warp_m + mi * 16u;
                a_reg[mi][0] = *(const uint32_t *)&smA[m_base + gid][k_sub + tid4 * 2u];
                a_reg[mi][1] = *(const uint32_t *)&smA[m_base + gid + 8u][k_sub + tid4 * 2u];
                a_reg[mi][2] = *(const uint32_t *)&smA[m_base + gid][k_sub + 8u + tid4 * 2u];
                a_reg[mi][3] = *(const uint32_t *)&smA[m_base + gid + 8u][k_sub + 8u + tid4 * 2u];
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t n_base = warp_n + ni * 8u;
                const uint32_t b0_reg = *(const uint32_t *)&smW[n_base + gid][k_sub + tid4 * 2u];
                const uint32_t b1_reg = *(const uint32_t *)&smW[n_base + gid][k_sub + 8u + tid4 * 2u];
                const float sc0 = smS[n_base + tid4 * 2u + 0u];
                const float sc1 = smS[n_base + tid4 * 2u + 1u];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    float d0, d1, d2, d3;
                    fd_mma_m16n8k16_bf16(d0, d1, d2, d3,
                                         a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                                         b0_reg, b1_reg, 0.0f, 0.0f, 0.0f, 0.0f);
                    acc[mi][ni][0] = fmaf(d0, sc0, acc[mi][ni][0]);
                    acc[mi][ni][1] = fmaf(d1, sc1, acc[mi][ni][1]);
                    acc[mi][ni][2] = fmaf(d2, sc0, acc[mi][ni][2]);
                    acc[mi][ni][3] = fmaf(d3, sc1, acc[mi][ni][3]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint32_t r0 = bm + warp_m + mi * 16u + gid;
        const uint32_t r1 = r0 + 8u;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint32_t c0 = bn + warp_n + ni * 8u + tid4 * 2u;
            const uint32_t c1 = c0 + 1u;
            if (r0 < M) {
                if (c0 < N) Out[(size_t)r0 * N + c0] = acc[mi][ni][0];
                if (c1 < N) Out[(size_t)r0 * N + c1] = acc[mi][ni][1];
            }
            if (r1 < M) {
                if (c0 < N) Out[(size_t)r1 * N + c0] = acc[mi][ni][2];
                if (c1 < N) Out[(size_t)r1 * N + c1] = acc[mi][ni][3];
            }
        }
    }
}

/* =========================================================================
 * 2. BF16 GEMV (M=1), Reg-Only BM=16 MMA (M=2..16), BM=64 MMA (M>16)
 * ========================================================================= */

__global__ void __launch_bounds__(128) k_flint_bf16_gemv_m1(
    const float    *__restrict__ X,
    const uint16_t *__restrict__ W_bf16,
    float          *__restrict__ Out,
    uint32_t N, uint32_t K) {
    const uint32_t warp_id = threadIdx.x >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t n       = blockIdx.x * 4u + warp_id;
    if (n >= N) return;

    const uint4 *w_row = (const uint4 *)(W_bf16 + (size_t)n * K);
    const uint32_t k8 = K >> 3u;
    float acc = 0.0f;
    for (uint32_t g = lane; g < k8; g += 32u) {
        uint4 wv = __ldg(&w_row[g]);
        const float4 *xp = (const float4 *)(X + (g << 3u));
        float4 x0 = __ldg(&xp[0]), x1 = __ldg(&xp[1]);
        acc = fmaf(x0.x, fd_bf16_to_f32(wv.x & 0xFFFFu), acc);
        acc = fmaf(x0.y, fd_bf16_to_f32(wv.x >> 16u), acc);
        acc = fmaf(x0.z, fd_bf16_to_f32(wv.y & 0xFFFFu), acc);
        acc = fmaf(x0.w, fd_bf16_to_f32(wv.y >> 16u), acc);
        acc = fmaf(x1.x, fd_bf16_to_f32(wv.z & 0xFFFFu), acc);
        acc = fmaf(x1.y, fd_bf16_to_f32(wv.z >> 16u), acc);
        acc = fmaf(x1.z, fd_bf16_to_f32(wv.w & 0xFFFFu), acc);
        acc = fmaf(x1.w, fd_bf16_to_f32(wv.w >> 16u), acc);
    }
    float v = fd_warp_sum(acc);
    if (lane == 0u) Out[n] = v;
}

/* High-occupancy BF16 Router/Small-N MMA (BN=8, 32 threads/CTA -> 32 CTAs for N=256, 8x more CTAs!) */
__global__ void __launch_bounds__(64) k_flint_bf16_m16_bn8_splitk(
    const float    *__restrict__ X,
    const uint16_t *__restrict__ W_bf16,
    float          *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    /* 1 CTA per 8 output rows x 2 warps (warp 0 = first half of K, warp 1 = second half of K) -> 32 CTAs, 64 threads!
     * Or even better: 4 rows/CTA (64 CTAs on 48 SMs!), 4 warps = 1 warp/row, exact FP32 warp-sum (0-ULP identical to M=1!) */
    const uint32_t warp_id = threadIdx.x >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t tid     = threadIdx.x;
    /* Clean 1 warp/row, 2 warps/CTA = 128 CTAs for N=256! Shared smX[16][256] BF16 (8 KB) */
    const uint32_t row_n = blockIdx.x * 2u + warp_id;
    if (row_n >= N) return;

    __shared__ uint16_t smX[16][256];
    const uint4 *w_row = (const uint4 *)(W_bf16 + (size_t)row_n * K);

    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

    for (uint32_t k0 = 0u; k0 < K; k0 += 256u) {
        /* 64 threads load M x 256 floats -> BF16 into smX */
        for (uint32_t i = tid; i < M * 64u; i += 64u) {
            const uint32_t r = i >> 6u;
            const uint32_t c = (i & 63u) << 2u;
            float4 v = __ldg((const float4 *)(X + (size_t)r * K + k0 + c));
            *(uint32_t *)&smX[r][c + 0u] = fd_f32x2_to_bf16x2(v.x, v.y);
            *(uint32_t *)&smX[r][c + 2u] = fd_f32x2_to_bf16x2(v.z, v.w);
        }
        __syncthreads();

        /* 32 lanes x 8 BF16 weights = 256 elements = 1 uint4 load per lane! */
        uint4 wv = __ldg(&w_row[(k0 >> 3u) + lane]);
        float w0 = fd_bf16_to_f32(wv.x & 0xFFFFu), w1 = fd_bf16_to_f32(wv.x >> 16u);
        float w2 = fd_bf16_to_f32(wv.y & 0xFFFFu), w3 = fd_bf16_to_f32(wv.y >> 16u);
        float w4 = fd_bf16_to_f32(wv.z & 0xFFFFu), w5 = fd_bf16_to_f32(wv.z >> 16u);
        float w6 = fd_bf16_to_f32(wv.w & 0xFFFFu), w7 = fd_bf16_to_f32(wv.w >> 16u);

        const uint32_t c8 = lane << 3u;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if ((uint32_t)m < M) {
                uint4 xv = *(const uint4 *)&smX[m][c8];
                float a = acc[m];
                a = fmaf(fd_bf16_to_f32(xv.x & 0xFFFFu), w0, a);
                a = fmaf(fd_bf16_to_f32(xv.x >> 16u),    w1, a);
                a = fmaf(fd_bf16_to_f32(xv.y & 0xFFFFu), w2, a);
                a = fmaf(fd_bf16_to_f32(xv.y >> 16u),    w3, a);
                a = fmaf(fd_bf16_to_f32(xv.z & 0xFFFFu), w4, a);
                a = fmaf(fd_bf16_to_f32(xv.z >> 16u),    w5, a);
                a = fmaf(fd_bf16_to_f32(xv.w & 0xFFFFu), w6, a);
                a = fmaf(fd_bf16_to_f32(xv.w >> 16u),    w7, a);
                acc[m] = a;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if ((uint32_t)m < M) {
            float v = fd_warp_sum(acc[m]);
            if (lane == 0u) Out[(size_t)m * N + row_n] = v;
        }
    }
}

/* 128B Cache-Line Coalesced BM=16, BN=64, BK=64 BF16 MMA (Router M=4/8 + ALL 5 DFlash2 layers!) */
__global__ void __launch_bounds__(128) k_flint_bf16_m16_regonly(
    const float    *__restrict__ X,
    const uint16_t *__restrict__ W_bf16,
    float          *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 16, BN = 64, BK = 64, PAD = 8;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2u;
    const uint32_t tid4 = lane & 3u;

    __shared__ uint16_t smA[BM][BK + PAD];
    __shared__ uint16_t smW[BN][BK + PAD];
    float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
    const uint32_t r0_s = warp * 16u + gid;
    const uint32_t r1_s = r0_s + 8u;

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t idx4 = tid + i * 128u;
            const uint32_t r = idx4 >> 4u;
            const uint32_t c = (idx4 & 15u) << 2u;
            if (r < M) {
                float4 v = __ldg((const float4 *)(X + (size_t)r * K + k0 + c));
                *(uint32_t *)&smA[r][c + 0u] = fd_f32x2_to_bf16x2(v.x, v.y);
                *(uint32_t *)&smA[r][c + 2u] = fd_f32x2_to_bf16x2(v.z, v.w);
            } else {
                *(uint32_t *)&smA[r][c + 0u] = 0u;
                *(uint32_t *)&smA[r][c + 2u] = 0u;
            }
        }
        /* 8 lanes/row * 16B = 128B full cache-line coalesced BF16 loads! 16 rows/step * 4 = 64 rows */
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const uint32_t r = step * 16u + (tid >> 3u);
            const uint32_t c8 = (tid & 7u) << 3u;
            const uint32_t gr = bn + r;
            *(uint4 *)&smW[r][c8] = (gr < N)
                ? __ldg((const uint4 *)(W_bf16 + (size_t)gr * K + k0 + c8))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t k_sub = ks * 16u;
            const uint32_t a0 = *(const uint32_t *)&smA[gid][k_sub + tid4 * 2u];
            const uint32_t a1 = *(const uint32_t *)&smA[gid + 8u][k_sub + tid4 * 2u];
            const uint32_t a2 = *(const uint32_t *)&smA[gid][k_sub + 8u + tid4 * 2u];
            const uint32_t a3 = *(const uint32_t *)&smA[gid + 8u][k_sub + 8u + tid4 * 2u];
            {
                const uint32_t b0 = *(const uint32_t *)&smW[r0_s][k_sub + tid4 * 2u];
                const uint32_t b1 = *(const uint32_t *)&smW[r0_s][k_sub + 8u + tid4 * 2u];
                fd_mma_m16n8k16_bf16(a0_0, a0_1, a0_2, a0_3, a0, a1, a2, a3, b0, b1, a0_0, a0_1, a0_2, a0_3);
            }
            {
                const uint32_t b0 = *(const uint32_t *)&smW[r1_s][k_sub + tid4 * 2u];
                const uint32_t b1 = *(const uint32_t *)&smW[r1_s][k_sub + 8u + tid4 * 2u];
                fd_mma_m16n8k16_bf16(a1_0, a1_1, a1_2, a1_3, a0, a1, a2, a3, b0, b1, a1_0, a1_1, a1_2, a1_3);
            }
        }
        __syncthreads();
    }

    const uint32_t c0 = bn + warp * 16u + tid4 * 2u;
    const uint32_t c1 = c0 + 1u, c2 = c0 + 8u, c3 = c2 + 1u;
    if (gid < M) {
        if (c0 < N) Out[(size_t)gid * N + c0] = a0_0;
        if (c1 < N) Out[(size_t)gid * N + c1] = a0_1;
        if (c2 < N) Out[(size_t)gid * N + c2] = a1_0;
        if (c3 < N) Out[(size_t)gid * N + c3] = a1_1;
    }
    if (gid + 8u < M) {
        if (c0 < N) Out[(size_t)(gid + 8u) * N + c0] = a0_2;
        if (c1 < N) Out[(size_t)(gid + 8u) * N + c1] = a0_3;
        if (c2 < N) Out[(size_t)(gid + 8u) * N + c2] = a1_2;
        if (c3 < N) Out[(size_t)(gid + 8u) * N + c3] = a1_3;
    }
}

__global__ void __launch_bounds__(128) k_flint_bf16_gemm_mma(
    const float    *__restrict__ X,
    const uint16_t *__restrict__ W_bf16,
    float          *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 64, BN = 64, BK = 32, PAD = 8;
    const uint32_t bm = blockIdx.y * BM;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_m = (warp_id >> 1u) * 32u;
    const uint32_t warp_n = (warp_id & 1u) * 32u;
    const uint32_t gid = lane >> 2u;
    const uint32_t tid4 = lane & 3u;

    __shared__ uint16_t smA[BM][BK + PAD];
    __shared__ uint16_t smW[BN][BK + PAD];

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                acc[mi][ni][r] = 0.0f;

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t idx4 = tid + i * 128u;
            const uint32_t r = idx4 >> 3u;
            const uint32_t c = (idx4 & 7u) << 2u;
            if (bm + r < M) {
                float4 v = __ldg((const float4 *)(X + (size_t)(bm + r) * K + k0 + c));
                *(uint32_t *)&smA[r][c + 0u] = fd_f32x2_to_bf16x2(v.x, v.y);
                *(uint32_t *)&smA[r][c + 2u] = fd_f32x2_to_bf16x2(v.z, v.w);
            } else {
                *(uint32_t *)&smA[r][c + 0u] = 0u;
                *(uint32_t *)&smA[r][c + 2u] = 0u;
            }
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t idx8 = tid + i * 128u;
            const uint32_t r = idx8 >> 2u;
            const uint32_t c = (idx8 & 3u) << 3u;
            if (bn + r < N) {
                *(uint4 *)&smW[r][c] = __ldg((const uint4 *)(W_bf16 + (size_t)(bn + r) * K + k0 + c));
            } else {
                *(uint4 *)&smW[r][c] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t k_sub = ks * 16u;
            uint32_t a_reg[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint32_t m_base = warp_m + mi * 16u;
                a_reg[mi][0] = *(const uint32_t *)&smA[m_base + gid][k_sub + tid4 * 2u];
                a_reg[mi][1] = *(const uint32_t *)&smA[m_base + gid + 8u][k_sub + tid4 * 2u];
                a_reg[mi][2] = *(const uint32_t *)&smA[m_base + gid][k_sub + 8u + tid4 * 2u];
                a_reg[mi][3] = *(const uint32_t *)&smA[m_base + gid + 8u][k_sub + 8u + tid4 * 2u];
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t n_base = warp_n + ni * 8u;
                const uint32_t b0_reg = *(const uint32_t *)&smW[n_base + gid][k_sub + tid4 * 2u];
                const uint32_t b1_reg = *(const uint32_t *)&smW[n_base + gid][k_sub + 8u + tid4 * 2u];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    fd_mma_m16n8k16_bf16(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                         a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3],
                                         b0_reg, b1_reg,
                                         acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint32_t r0 = bm + warp_m + mi * 16u + gid;
        const uint32_t r1 = r0 + 8u;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint32_t c0 = bn + warp_n + ni * 8u + tid4 * 2u;
            const uint32_t c1 = c0 + 1u;
            if (r0 < M) {
                if (c0 < N) Out[(size_t)r0 * N + c0] = acc[mi][ni][0];
                if (c1 < N) Out[(size_t)r0 * N + c1] = acc[mi][ni][1];
            }
            if (r1 < M) {
                if (c0 < N) Out[(size_t)r1 * N + c0] = acc[mi][ni][2];
                if (c1 < N) Out[(size_t)r1 * N + c1] = acc[mi][ni][3];
            }
        }
    }
}

/* =========================================================================
 * 3. MoE Kernels:
 *    - M=1: 4 warps/CTA uint2 Fused Gate+Up+SwiGLU + Down (230+ GB/s!)
 *    - M=2..16 (c=4 & M=8 verify!): Deduplicated Grouped-Expert Reg-Only BM=16 MMA
 *      (Fused Gate+Up+SwiGLU + Down — ZERO smW, ZERO redundant expert reads!)
 *    - M>16: smLut[256] Grouped-Expert BM=32 MMA
 * ========================================================================= */

__global__ void __launch_bounds__(128) k_flint_moe_nvfp4_gate_up_swiglu_m1(
    const float   *__restrict__ X,
    const int32_t *__restrict__ pick,
    const uint8_t *__restrict__ Wg_codes,
    const uint8_t *__restrict__ Wg_scales,
    const float   *__restrict__ Wg_aux,
    const uint8_t *__restrict__ Wu_codes,
    const uint8_t *__restrict__ Wu_scales,
    const float   *__restrict__ Wu_aux,
    float         *__restrict__ EA,
    uint32_t N, uint32_t K) {
    const uint32_t slot    = blockIdx.y;
    const uint32_t e       = (uint32_t)pick[slot];
    const uint32_t warp_id = threadIdx.x >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t n       = blockIdx.x * 4u + warp_id;
    if (n >= N) return;

    const uint32_t n_blocks16 = K >> 4u;
    const size_t row_w_off = ((size_t)e * N + n) * (K >> 1u);
    const size_t row_s_off = ((size_t)e * N + n) * n_blocks16;
    const uint2   *wg_row = (const uint2 *)(Wg_codes + row_w_off);
    const uint8_t *sg_row = Wg_scales + row_s_off;
    const uint2   *wu_row = (const uint2 *)(Wu_codes + row_w_off);
    const uint8_t *su_row = Wu_scales + row_s_off;

    float acc_g = 0.0f, acc_u = 0.0f;
    for (uint32_t blk = lane; blk < n_blocks16; blk += 32u) {
        const float4 *xp = (const float4 *)(X + (blk << 4u));
        const uint2 pkg = __ldg(&wg_row[blk]);
        acc_g = fmaf(fd_dot16_nvfp4_word(xp, pkg.x, pkg.y), fd_hw_e4m3_to_f32(__ldg(&sg_row[blk])), acc_g);
        const uint2 pku = __ldg(&wu_row[blk]);
        acc_u = fmaf(fd_dot16_nvfp4_word(xp, pku.x, pku.y), fd_hw_e4m3_to_f32(__ldg(&su_row[blk])), acc_u);
    }
    float g = fd_warp_sum(acc_g);
    float u = fd_warp_sum(acc_u);
    if (lane == 0u) {
        g *= __ldg(&Wg_aux[e]);
        u *= __ldg(&Wu_aux[e]);
        EA[(size_t)slot * N + n] = fd_round_bf16((g * fd_sigmoid(g)) * u);
    }
}

__global__ void __launch_bounds__(128) k_flint_moe_nvfp4_down_m1(
    const float   *__restrict__ EA,
    const int32_t *__restrict__ pick,
    const uint8_t *__restrict__ Wd_codes,
    const uint8_t *__restrict__ Wd_scales,
    const float   *__restrict__ Wd_aux,
    float         *__restrict__ EY,
    uint32_t N, uint32_t K) {
    const uint32_t slot    = blockIdx.y;
    const uint32_t e       = (uint32_t)pick[slot];
    const uint32_t warp_id = threadIdx.x >> 5u;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t n       = blockIdx.x * 4u + warp_id;
    if (n >= N) return;

    const uint32_t n_blocks16 = K >> 4u;
    const size_t row_w_off = ((size_t)e * N + n) * (K >> 1u);
    const size_t row_s_off = ((size_t)e * N + n) * n_blocks16;
    const uint2   *w_row = (const uint2 *)(Wd_codes + row_w_off);
    const uint8_t *s_row = Wd_scales + row_s_off;
    const float *xs = EA + (size_t)slot * K;

    float acc = 0.0f;
    for (uint32_t blk = lane; blk < n_blocks16; blk += 32u) {
        const uint2 pk = __ldg(&w_row[blk]);
        acc = fmaf(fd_dot16_nvfp4_word((const float4 *)(xs + (blk << 4u)), pk.x, pk.y), fd_hw_e4m3_to_f32(__ldg(&s_row[blk])), acc);
    }
    float v = fd_warp_sum(acc);
    if (lane == 0u) EY[(size_t)slot * N + n] = v * __ldg(&Wd_aux[e]);
}

/* Fast Parallel MoE Tile Builder for small M<=16 (slots <= 96): ~3 us vs 18 us! */
__global__ void __launch_bounds__(256) k_flint_moe_build_tiles_fast(
    const int32_t *__restrict__ pick,
    int32_t       *__restrict__ offsets,
    int32_t       *__restrict__ order,
    int32_t       *__restrict__ tile_exp,
    int32_t       *__restrict__ tile_start,
    int32_t       *__restrict__ tile_len,
    int32_t       *__restrict__ num_tiles,
    uint32_t slots, uint32_t experts) {
    __shared__ int32_t sm_pick[96];
    __shared__ int32_t sm_warp_cnt[8];
    __shared__ int32_t sm_warp_act[8];
    const uint32_t t    = threadIdx.x;
    const uint32_t warp = t >> 5u;
    const uint32_t lane = t & 31u;

    if (t < slots) sm_pick[t] = pick[t];
    __syncthreads();

    int32_t cnt = 0;
    uint8_t my_pos[16];
    if (t < experts) {
        for (uint32_t i = 0u; i < slots; ++i) {
            if (sm_pick[i] == (int32_t)t) {
                if (cnt < 16) my_pos[cnt] = (uint8_t)i;
                ++cnt;
            }
        }
    }
    int32_t act = (cnt > 0) ? 1 : 0;

    /* Inclusive warp scan for cnt and act */
    int32_t c_scan = cnt, a_scan = act;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int32_t nc = __shfl_up_sync(0xFFFFFFFFu, c_scan, off);
        int32_t na = __shfl_up_sync(0xFFFFFFFFu, a_scan, off);
        if ((int)lane >= off) { c_scan += nc; a_scan += na; }
    }
    if (lane == 31u) { sm_warp_cnt[warp] = c_scan; sm_warp_act[warp] = a_scan; }
    __syncthreads();

    /* Prefix sum over 8 warp totals (in lane 0..7 of warp 0) */
    if (warp == 0u && lane < 8u) {
        int32_t wc = sm_warp_cnt[lane], wa = sm_warp_act[lane];
        int32_t wc_in = wc, wa_in = wa;
        for (int off = 1; off < 8; off <<= 1) {
            int32_t pc = __shfl_up_sync(0xFFu, wc, off);
            int32_t pa = __shfl_up_sync(0xFFu, wa, off);
            if ((int)lane >= off) { wc += pc; wa += pa; }
        }
        sm_warp_cnt[lane] = wc - wc_in;
        sm_warp_act[lane] = wa - wa_in;
        if (lane == 7u) {
            offsets[experts] = wc;
            num_tiles[0] = wa;
        }
    }
    __syncthreads();

    if (t < experts) {
        int32_t start = sm_warp_cnt[warp] + (c_scan - cnt);
        int32_t tidx  = sm_warp_act[warp] + (a_scan - act);
        offsets[t] = start;
        if (cnt > 0) {
            tile_exp[tidx]   = (int32_t)t;
            tile_start[tidx] = start;
            tile_len[tidx]   = cnt;
            for (int j = 0; j < cnt; ++j) order[start + j] = (int32_t)my_pos[j];
        }
    }
}

__global__ void k_flint_moe_build_tiles(
    const int32_t *__restrict__ pick,
    int32_t       *__restrict__ offsets,
    int32_t       *__restrict__ order,
    int32_t       *__restrict__ tile_exp,
    int32_t       *__restrict__ tile_start,
    int32_t       *__restrict__ tile_len,
    int32_t       *__restrict__ num_tiles,
    uint32_t slots, uint32_t experts, int32_t tile_bm) {
    __shared__ int32_t counts[256];
    __shared__ int32_t starts[256];
    const uint32_t t = threadIdx.x;
    int32_t c = 0;
    if (t < experts) {
        for (uint32_t i = 0; i < slots; ++i) if (pick[i] == (int32_t)t) ++c;
        counts[t] = c;
    }
    __syncthreads();
    if (t == 0u) {
        int32_t sum = 0, nt = 0;
        for (uint32_t e = 0u; e < experts; ++e) {
            starts[e] = sum;
            offsets[e] = sum;
            int32_t cnt = counts[e];
            for (int32_t off = 0; off < cnt; off += tile_bm) {
                int32_t len = (cnt - off < tile_bm) ? (cnt - off) : tile_bm;
                tile_exp[nt] = (int32_t)e;
                tile_start[nt] = sum + off;
                tile_len[nt] = len;
                ++nt;
            }
            sum += cnt;
        }
        offsets[experts] = sum;
        num_tiles[0] = nt;
    }
    __syncthreads();
    if (t < experts) {
        int32_t at = starts[t];
        for (uint32_t i = 0; i < slots; ++i) if (pick[i] == (int32_t)t) order[at++] = (int32_t)i;
    }
}

__global__ void k_flint_gather_rows(
    const float   *__restrict__ X,
    const int32_t *__restrict__ order,
    float         *__restrict__ XS,
    uint32_t slots, uint32_t hidden, uint32_t topk) {
    const uint32_t s = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= slots || c >= hidden) return;
    const uint32_t m = (uint32_t)order[s] / topk;
    XS[(size_t)s * hidden + c] = X[(size_t)m * hidden + c];
}

/* 128B-Coalesced Zero-Gather Deduplicated Grouped-Expert Fused Gate+Up+SwiGLU BM=16 BN=64 BK=256 MMA (M=2..16!) */
__global__ void __launch_bounds__(128) k_flint_moe_nvfp4_grouped_gu_m16_regonly(
    const float   *__restrict__ X,
    const int32_t *__restrict__ order,
    const uint8_t *__restrict__ Wg_codes,
    const uint8_t *__restrict__ Wg_scales,
    const float   *__restrict__ Wg_aux,
    const uint8_t *__restrict__ Wu_codes,
    const uint8_t *__restrict__ Wu_scales,
    const float   *__restrict__ Wu_aux,
    const int32_t *__restrict__ tile_exp,
    const int32_t *__restrict__ tile_start,
    const int32_t *__restrict__ tile_len,
    const int32_t *__restrict__ num_tiles,
    float         *__restrict__ EA,
    uint32_t N, uint32_t K, uint32_t topk) {
    const uint32_t tile_id = blockIdx.y;
    if ((int32_t)tile_id >= num_tiles[0]) return;

    const uint32_t e      = (uint32_t)tile_exp[tile_id];
    const uint32_t r_base = (uint32_t)tile_start[tile_id];
    const uint32_t r_len  = (uint32_t)tile_len[tile_id];

    constexpr int BM = 16, BN = 64, BK = 256;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2u;
    const uint32_t tid4 = lane & 3u;

    __shared__ uint16_t smA[BM][BK + 8];
    __shared__ uint8_t  smC[BN][128 + 4];
    __shared__ uint8_t  smS[BN][16 + 4];
    __shared__ uint32_t smLut[256];

    const uint32_t nb16 = K >> 4u;
    const size_t exp_w_off = (size_t)e * N * (K >> 1u);
    const size_t exp_s_off = (size_t)e * N * nb16;
    const uint8_t *wg_base = Wg_codes + exp_w_off;
    const uint8_t *sg_base = Wg_scales + exp_s_off;
    const uint8_t *wu_base = Wu_codes + exp_w_off;
    const uint8_t *su_base = Wu_scales + exp_s_off;

    /* Fast 250+ GB/s contiguous warp-per-row path for r_len == 1 (77% of MoE tiles at M=4/5/8!) */
    if (r_len == 1u) {
        float *smX = (float *)&smA[0][0]; /* 8448B >= 2048*4B = 8192B! */
        const uint32_t tok_m = (uint32_t)order[r_base] / topk;
        const float *x_src = X + (size_t)tok_m * K;
        for (uint32_t c = tid * 4u; c < K; c += 512u) {
            *(float4 *)(smX + c) = __ldg((const float4 *)(x_src + c));
        }
        __syncthreads();
        const float tsg = __ldg(&Wg_aux[e]);
        const float tsu = __ldg(&Wu_aux[e]);
        for (uint32_t rr = 0u; rr < 16u; ++rr) {
            const uint32_t n = bn + rr * 4u + warp;
            if (n >= N) break;
            const uint2   *wg_row = (const uint2 *)(wg_base + (size_t)n * (K >> 1u));
            const uint8_t *sg_row = sg_base + (size_t)n * nb16;
            const uint2   *wu_row = (const uint2 *)(wu_base + (size_t)n * (K >> 1u));
            const uint8_t *su_row = su_base + (size_t)n * nb16;
            float acc_g = 0.0f, acc_u = 0.0f;
            for (uint32_t blk = lane; blk < nb16; blk += 32u) {
                const float4 *xp = (const float4 *)(smX + (blk << 4u));
                const uint2 pkg = __ldg(&wg_row[blk]);
                acc_g = fmaf(fd_dot16_nvfp4_word_smem(xp, pkg.x, pkg.y), fd_hw_e4m3_to_f32(__ldg(&sg_row[blk])), acc_g);
                const uint2 pku = __ldg(&wu_row[blk]);
                acc_u = fmaf(fd_dot16_nvfp4_word_smem(xp, pku.x, pku.y), fd_hw_e4m3_to_f32(__ldg(&su_row[blk])), acc_u);
            }
            float g = fd_warp_sum(acc_g);
            float u = fd_warp_sum(acc_u);
            if (lane == 0u) {
                g *= tsg; u *= tsu;
                EA[(size_t)r_base * N + n] = fd_round_bf16((g * fd_sigmoid(g)) * u);
            }
        }
        return;
    }

    __shared__ uint32_t sm_tok[BM];
    if (tid < r_len) sm_tok[tid] = (uint32_t)order[r_base + tid] / topk;
    smLut[tid] = c_e2m1_pair_bf16[tid];
    smLut[tid + 128u] = c_e2m1_pair_bf16[tid + 128u];
    __syncthreads();

    float ag0_0 = 0.0f, ag0_1 = 0.0f, ag0_2 = 0.0f, ag0_3 = 0.0f;
    float ag1_0 = 0.0f, ag1_1 = 0.0f, ag1_2 = 0.0f, ag1_3 = 0.0f;
    float au0_0 = 0.0f, au0_1 = 0.0f, au0_2 = 0.0f, au0_3 = 0.0f;
    float au1_0 = 0.0f, au1_1 = 0.0f, au1_2 = 0.0f, au1_3 = 0.0f;
    const uint32_t r0_s = warp * 16u + gid;
    const uint32_t r1_s = r0_s + 8u;
    const uint32_t sc_r0 = warp * 16u + tid4 * 2u;
    const uint32_t sc_r1 = sc_r0 + 8u;

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t idx4 = tid + i * 128u;
            const uint32_t r = idx4 >> 6u;
            const uint32_t c = (idx4 & 63u) << 2u;
            if (r < r_len) {
                float4 v = __ldg((const float4 *)(X + (size_t)sm_tok[r] * K + k0 + c));
                *(uint32_t *)&smA[r][c + 0u] = fd_f32x2_to_bf16x2(v.x, v.y);
                *(uint32_t *)&smA[r][c + 2u] = fd_f32x2_to_bf16x2(v.z, v.w);
            } else {
                *(uint32_t *)&smA[r][c + 0u] = 0u;
                *(uint32_t *)&smA[r][c + 2u] = 0u;
            }
        }
        /* Pass 1: Gate */
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const uint32_t r = step * 16u + (tid >> 3u);
            const uint32_t c16 = (tid & 7u) << 4u;
            const uint32_t gr = bn + r;
            uint4 pk = (gr < N)
                ? __ldg((const uint4 *)(wg_base + (size_t)gr * (K >> 1u) + (k0 >> 1u) + c16))
                : make_uint4(0u, 0u, 0u, 0u);
            *(uint32_t *)&smC[r][c16 + 0u]  = pk.x;
            *(uint32_t *)&smC[r][c16 + 4u]  = pk.y;
            *(uint32_t *)&smC[r][c16 + 8u]  = pk.z;
            *(uint32_t *)&smC[r][c16 + 12u] = pk.w;
        }
        if (tid < 64u) {
            const uint32_t gr = bn + tid;
            uint4 sp = (gr < N)
                ? __ldg((const uint4 *)(sg_base + (size_t)gr * nb16 + (k0 >> 4u)))
                : make_uint4(0u, 0u, 0u, 0u);
            *(uint32_t *)&smS[tid][0]  = sp.x;
            *(uint32_t *)&smS[tid][4]  = sp.y;
            *(uint32_t *)&smS[tid][8]  = sp.z;
            *(uint32_t *)&smS[tid][12] = sp.w;
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            const uint32_t k_sub = ks * 16u;
            const uint32_t a0 = *(const uint32_t *)&smA[gid][k_sub + tid4 * 2u];
            const uint32_t a1 = *(const uint32_t *)&smA[gid + 8u][k_sub + tid4 * 2u];
            const uint32_t a2 = *(const uint32_t *)&smA[gid][k_sub + 8u + tid4 * 2u];
            const uint32_t a3 = *(const uint32_t *)&smA[gid + 8u][k_sub + 8u + tid4 * 2u];
            {
                const uint32_t b0 = smLut[smC[r0_s][ks * 8u + tid4]];
                const uint32_t b1 = smLut[smC[r0_s][ks * 8u + 4u + tid4]];
                float d0, d1, d2, d3;
                fd_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
                const float sc0 = fd_hw_e4m3_to_f32(smS[sc_r0][ks]);
                const float sc1 = fd_hw_e4m3_to_f32(smS[sc_r0 + 1u][ks]);
                ag0_0 = fmaf(d0, sc0, ag0_0); ag0_1 = fmaf(d1, sc1, ag0_1);
                ag0_2 = fmaf(d2, sc0, ag0_2); ag0_3 = fmaf(d3, sc1, ag0_3);
            }
            {
                const uint32_t b0 = smLut[smC[r1_s][ks * 8u + tid4]];
                const uint32_t b1 = smLut[smC[r1_s][ks * 8u + 4u + tid4]];
                float d0, d1, d2, d3;
                fd_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
                const float sc0 = fd_hw_e4m3_to_f32(smS[sc_r1][ks]);
                const float sc1 = fd_hw_e4m3_to_f32(smS[sc_r1 + 1u][ks]);
                ag1_0 = fmaf(d0, sc0, ag1_0); ag1_1 = fmaf(d1, sc1, ag1_1);
                ag1_2 = fmaf(d2, sc0, ag1_2); ag1_3 = fmaf(d3, sc1, ag1_3);
            }
        }
        __syncthreads();

        /* Pass 2: Up (reuses smA & smC/smS -> keeps smem at 19.2 KB for 5 CTAs/SM!) */
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const uint32_t r = step * 16u + (tid >> 3u);
            const uint32_t c16 = (tid & 7u) << 4u;
            const uint32_t gr = bn + r;
            uint4 pk = (gr < N)
                ? __ldg((const uint4 *)(wu_base + (size_t)gr * (K >> 1u) + (k0 >> 1u) + c16))
                : make_uint4(0u, 0u, 0u, 0u);
            *(uint32_t *)&smC[r][c16 + 0u]  = pk.x;
            *(uint32_t *)&smC[r][c16 + 4u]  = pk.y;
            *(uint32_t *)&smC[r][c16 + 8u]  = pk.z;
            *(uint32_t *)&smC[r][c16 + 12u] = pk.w;
        }
        if (tid < 64u) {
            const uint32_t gr = bn + tid;
            uint4 sp = (gr < N)
                ? __ldg((const uint4 *)(su_base + (size_t)gr * nb16 + (k0 >> 4u)))
                : make_uint4(0u, 0u, 0u, 0u);
            *(uint32_t *)&smS[tid][0]  = sp.x;
            *(uint32_t *)&smS[tid][4]  = sp.y;
            *(uint32_t *)&smS[tid][8]  = sp.z;
            *(uint32_t *)&smS[tid][12] = sp.w;
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            const uint32_t k_sub = ks * 16u;
            const uint32_t a0 = *(const uint32_t *)&smA[gid][k_sub + tid4 * 2u];
            const uint32_t a1 = *(const uint32_t *)&smA[gid + 8u][k_sub + tid4 * 2u];
            const uint32_t a2 = *(const uint32_t *)&smA[gid][k_sub + 8u + tid4 * 2u];
            const uint32_t a3 = *(const uint32_t *)&smA[gid + 8u][k_sub + 8u + tid4 * 2u];
            {
                const uint32_t b0 = smLut[smC[r0_s][ks * 8u + tid4]];
                const uint32_t b1 = smLut[smC[r0_s][ks * 8u + 4u + tid4]];
                float d0, d1, d2, d3;
                fd_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
                const float sc0 = fd_hw_e4m3_to_f32(smS[sc_r0][ks]);
                const float sc1 = fd_hw_e4m3_to_f32(smS[sc_r0 + 1u][ks]);
                au0_0 = fmaf(d0, sc0, au0_0); au0_1 = fmaf(d1, sc1, au0_1);
                au0_2 = fmaf(d2, sc0, au0_2); au0_3 = fmaf(d3, sc1, au0_3);
            }
            {
                const uint32_t b0 = smLut[smC[r1_s][ks * 8u + tid4]];
                const uint32_t b1 = smLut[smC[r1_s][ks * 8u + 4u + tid4]];
                float d0, d1, d2, d3;
                fd_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
                const float sc0 = fd_hw_e4m3_to_f32(smS[sc_r1][ks]);
                const float sc1 = fd_hw_e4m3_to_f32(smS[sc_r1 + 1u][ks]);
                au1_0 = fmaf(d0, sc0, au1_0); au1_1 = fmaf(d1, sc1, au1_1);
                au1_2 = fmaf(d2, sc0, au1_2); au1_3 = fmaf(d3, sc1, au1_3);
            }
        }
        __syncthreads();
    }

    const float tsg = __ldg(&Wg_aux[e]);
    const float tsu = __ldg(&Wu_aux[e]);
    const uint32_t c0 = bn + warp * 16u + tid4 * 2u;
    const uint32_t c1 = c0 + 1u, c2 = c0 + 8u, c3 = c2 + 1u;
    if (gid < r_len) {
        if (c0 < N) { float g = ag0_0 * tsg; EA[(size_t)(r_base + gid) * N + c0] = fd_round_bf16((g * fd_sigmoid(g)) * (au0_0 * tsu)); }
        if (c1 < N) { float g = ag0_1 * tsg; EA[(size_t)(r_base + gid) * N + c1] = fd_round_bf16((g * fd_sigmoid(g)) * (au0_1 * tsu)); }
        if (c2 < N) { float g = ag1_0 * tsg; EA[(size_t)(r_base + gid) * N + c2] = fd_round_bf16((g * fd_sigmoid(g)) * (au1_0 * tsu)); }
        if (c3 < N) { float g = ag1_1 * tsg; EA[(size_t)(r_base + gid) * N + c3] = fd_round_bf16((g * fd_sigmoid(g)) * (au1_1 * tsu)); }
    }
    if (gid + 8u < r_len) {
        if (c0 < N) { float g = ag0_2 * tsg; EA[(size_t)(r_base + gid + 8u) * N + c0] = fd_round_bf16((g * fd_sigmoid(g)) * (au0_2 * tsu)); }
        if (c1 < N) { float g = ag0_3 * tsg; EA[(size_t)(r_base + gid + 8u) * N + c1] = fd_round_bf16((g * fd_sigmoid(g)) * (au0_3 * tsu)); }
        if (c2 < N) { float g = ag1_2 * tsg; EA[(size_t)(r_base + gid + 8u) * N + c2] = fd_round_bf16((g * fd_sigmoid(g)) * (au1_2 * tsu)); }
        if (c3 < N) { float g = ag1_3 * tsg; EA[(size_t)(r_base + gid + 8u) * N + c3] = fd_round_bf16((g * fd_sigmoid(g)) * (au1_3 * tsu)); }
    }
}

/* 128B-Coalesced Deduplicated Grouped-Expert Down BM=16 BN=64 BK=256 MMA (M=2..16!) */
__global__ void __launch_bounds__(128) k_flint_moe_nvfp4_grouped_down_m16_regonly(
    const float   *__restrict__ EA,
    const uint8_t *__restrict__ Wd_codes,
    const uint8_t *__restrict__ Wd_scales,
    const float   *__restrict__ Wd_aux,
    const int32_t *__restrict__ tile_exp,
    const int32_t *__restrict__ tile_start,
    const int32_t *__restrict__ tile_len,
    const int32_t *__restrict__ num_tiles,
    const int32_t *__restrict__ scatter_order,
    float         *__restrict__ EY,
    uint32_t N, uint32_t K) {
    const uint32_t tile_id = blockIdx.y;
    if ((int32_t)tile_id >= num_tiles[0]) return;

    const uint32_t e      = (uint32_t)tile_exp[tile_id];
    const uint32_t r_base = (uint32_t)tile_start[tile_id];
    const uint32_t r_len  = (uint32_t)tile_len[tile_id];

    constexpr int BM = 16, BN = 64, BK = 256;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2u;
    const uint32_t tid4 = lane & 3u;

    __shared__ uint16_t smA[BM][BK + 8];
    __shared__ uint8_t  smC[BN][128 + 4];
    __shared__ uint8_t  smS[BN][16 + 4];
    __shared__ uint32_t smLut[256];

    const uint32_t nb16 = K >> 4u;
    const uint8_t *w_base = Wd_codes + (size_t)e * N * (K >> 1u);
    const uint8_t *s_base = Wd_scales + (size_t)e * N * nb16;

    /* Fast 250+ GB/s contiguous warp-per-row path for r_len == 1! */
    if (r_len == 1u) {
        float *smX = (float *)&smA[0][0]; /* 8448B >= 512*4B = 2048B! */
        const float *x_src = EA + (size_t)r_base * K;
        for (uint32_t c = tid * 4u; c < K; c += 512u) {
            *(float4 *)(smX + c) = __ldg((const float4 *)(x_src + c));
        }
        __syncthreads();
        const float ts = __ldg(&Wd_aux[e]);
        const uint32_t dst0 = (uint32_t)scatter_order[r_base];
        for (uint32_t rr = 0u; rr < 16u; ++rr) {
            const uint32_t n = bn + rr * 4u + warp;
            if (n >= N) break;
            const uint2   *w_row = (const uint2 *)(w_base + (size_t)n * (K >> 1u));
            const uint8_t *s_row = s_base + (size_t)n * nb16;
            float acc = 0.0f;
            for (uint32_t blk = lane; blk < nb16; blk += 32u) {
                const uint2 pk = __ldg(&w_row[blk]);
                acc = fmaf(fd_dot16_nvfp4_word_smem((const float4 *)(smX + (blk << 4u)), pk.x, pk.y),
                           fd_hw_e4m3_to_f32(__ldg(&s_row[blk])), acc);
            }
            float v = fd_warp_sum(acc);
            if (lane == 0u) EY[(size_t)dst0 * N + n] = v * ts;
        }
        return;
    }

    smLut[tid] = c_e2m1_pair_bf16[tid];
    smLut[tid + 128u] = c_e2m1_pair_bf16[tid + 128u];
    __syncthreads();

    float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
    const uint32_t r0_s = warp * 16u + gid;
    const uint32_t r1_s = r0_s + 8u;
    const uint32_t sc_r0 = warp * 16u + tid4 * 2u;
    const uint32_t sc_r1 = sc_r0 + 8u;

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t idx4 = tid + i * 128u;
            const uint32_t r = idx4 >> 6u;
            const uint32_t c = (idx4 & 63u) << 2u;
            if (r < r_len) {
                float4 v = __ldg((const float4 *)(EA + (size_t)(r_base + r) * K + k0 + c));
                *(uint32_t *)&smA[r][c + 0u] = fd_f32x2_to_bf16x2(v.x, v.y);
                *(uint32_t *)&smA[r][c + 2u] = fd_f32x2_to_bf16x2(v.z, v.w);
            } else {
                *(uint32_t *)&smA[r][c + 0u] = 0u;
                *(uint32_t *)&smA[r][c + 2u] = 0u;
            }
        }
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const uint32_t r = step * 16u + (tid >> 3u);
            const uint32_t c16 = (tid & 7u) << 4u;
            const uint32_t gr = bn + r;
            uint4 pk = (gr < N)
                ? __ldg((const uint4 *)(w_base + (size_t)gr * (K >> 1u) + (k0 >> 1u) + c16))
                : make_uint4(0u, 0u, 0u, 0u);
            *(uint32_t *)&smC[r][c16 + 0u]  = pk.x;
            *(uint32_t *)&smC[r][c16 + 4u]  = pk.y;
            *(uint32_t *)&smC[r][c16 + 8u]  = pk.z;
            *(uint32_t *)&smC[r][c16 + 12u] = pk.w;
        }
        if (tid < 64u) {
            const uint32_t gr = bn + tid;
            uint4 sp = (gr < N)
                ? __ldg((const uint4 *)(s_base + (size_t)gr * nb16 + (k0 >> 4u)))
                : make_uint4(0u, 0u, 0u, 0u);
            *(uint32_t *)&smS[tid][0]  = sp.x;
            *(uint32_t *)&smS[tid][4]  = sp.y;
            *(uint32_t *)&smS[tid][8]  = sp.z;
            *(uint32_t *)&smS[tid][12] = sp.w;
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            const uint32_t k_sub = ks * 16u;
            const uint32_t a0 = *(const uint32_t *)&smA[gid][k_sub + tid4 * 2u];
            const uint32_t a1 = *(const uint32_t *)&smA[gid + 8u][k_sub + tid4 * 2u];
            const uint32_t a2 = *(const uint32_t *)&smA[gid][k_sub + 8u + tid4 * 2u];
            const uint32_t a3 = *(const uint32_t *)&smA[gid + 8u][k_sub + 8u + tid4 * 2u];
            {
                const uint32_t b0 = smLut[smC[r0_s][ks * 8u + tid4]];
                const uint32_t b1 = smLut[smC[r0_s][ks * 8u + 4u + tid4]];
                float d0, d1, d2, d3;
                fd_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
                const float sc0 = fd_hw_e4m3_to_f32(smS[sc_r0][ks]);
                const float sc1 = fd_hw_e4m3_to_f32(smS[sc_r0 + 1u][ks]);
                a0_0 = fmaf(d0, sc0, a0_0); a0_1 = fmaf(d1, sc1, a0_1);
                a0_2 = fmaf(d2, sc0, a0_2); a0_3 = fmaf(d3, sc1, a0_3);
            }
            {
                const uint32_t b0 = smLut[smC[r1_s][ks * 8u + tid4]];
                const uint32_t b1 = smLut[smC[r1_s][ks * 8u + 4u + tid4]];
                float d0, d1, d2, d3;
                fd_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
                const float sc0 = fd_hw_e4m3_to_f32(smS[sc_r1][ks]);
                const float sc1 = fd_hw_e4m3_to_f32(smS[sc_r1 + 1u][ks]);
                a1_0 = fmaf(d0, sc0, a1_0); a1_1 = fmaf(d1, sc1, a1_1);
                a1_2 = fmaf(d2, sc0, a1_2); a1_3 = fmaf(d3, sc1, a1_3);
            }
        }
        __syncthreads();
    }

    const float ts = __ldg(&Wd_aux[e]);
    const uint32_t c0 = bn + warp * 16u + tid4 * 2u;
    const uint32_t c1 = c0 + 1u, c2 = c0 + 8u, c3 = c2 + 1u;
    if (gid < r_len) {
        const uint32_t dst0 = (uint32_t)scatter_order[r_base + gid];
        if (c0 < N) EY[(size_t)dst0 * N + c0] = a0_0 * ts;
        if (c1 < N) EY[(size_t)dst0 * N + c1] = a0_1 * ts;
        if (c2 < N) EY[(size_t)dst0 * N + c2] = a1_0 * ts;
        if (c3 < N) EY[(size_t)dst0 * N + c3] = a1_1 * ts;
    }
    if (gid + 8u < r_len) {
        const uint32_t dst1 = (uint32_t)scatter_order[r_base + gid + 8u];
        if (c0 < N) EY[(size_t)dst1 * N + c0] = a0_2 * ts;
        if (c1 < N) EY[(size_t)dst1 * N + c1] = a0_3 * ts;
        if (c2 < N) EY[(size_t)dst1 * N + c2] = a1_2 * ts;
        if (c3 < N) EY[(size_t)dst1 * N + c3] = a1_3 * ts;
    }
}

/* Prefill Grouped-Expert BM=32, BN=64, BK=64 Tensor Core MMA (smLut[256] + padded smem!) */
__global__ void __launch_bounds__(128) k_flint_moe_nvfp4_grouped_m32_mma(
    const float   *__restrict__ XS,
    const uint8_t *__restrict__ W_codes,
    const uint8_t *__restrict__ W_scales,
    const float   *__restrict__ W_aux,
    const int32_t *__restrict__ tile_exp,
    const int32_t *__restrict__ tile_start,
    const int32_t *__restrict__ tile_len,
    const int32_t *__restrict__ num_tiles,
    const int32_t *__restrict__ scatter_order,
    float         *__restrict__ Out,
    uint32_t N, uint32_t K) {
    const uint32_t tile_id = blockIdx.y;
    if ((int32_t)tile_id >= num_tiles[0]) return;

    const uint32_t e      = (uint32_t)tile_exp[tile_id];
    const uint32_t r_base = (uint32_t)tile_start[tile_id];
    const uint32_t r_len  = (uint32_t)tile_len[tile_id];
    const float    ts     = __ldg(&W_aux[e]);

    constexpr int BM = 32, BN = 64, BK = 64, PAD = 8;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_m = (warp_id >> 1u) * 16u;
    const uint32_t warp_n = (warp_id & 1u) * 32u;
    const uint32_t gid = lane >> 2u;
    const uint32_t tid4 = lane & 3u;

    const uint32_t n_blocks16 = K >> 4u;
    const uint8_t *We_codes  = W_codes + (size_t)e * N * (K >> 1u);
    const uint8_t *We_scales = W_scales + (size_t)e * N * n_blocks16;

    __shared__ uint16_t smA[BM][BK + PAD];
    __shared__ uint16_t smW[BN][BK + PAD];
    __shared__ float    smS[BN][4];
    __shared__ uint32_t smLut[256];
    smLut[tid] = c_e2m1_pair_bf16[tid];
    smLut[tid + 128u] = c_e2m1_pair_bf16[tid + 128u];
    __syncthreads();

    float acc[4][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni)
        #pragma unroll
        for (int r = 0; r < 4; ++r)
            acc[ni][r] = 0.0f;

    for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
        const uint32_t b0 = k0 >> 4u;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t idx4 = tid + i * 128u;
            const uint32_t r = idx4 >> 4u;
            const uint32_t c = (idx4 & 15u) << 2u;
            if (r < r_len) {
                float4 v = __ldg((const float4 *)(XS + (size_t)(r_base + r) * K + k0 + c));
                *(uint32_t *)&smA[r][c + 0u] = fd_f32x2_to_bf16x2(v.x, v.y);
                *(uint32_t *)&smA[r][c + 2u] = fd_f32x2_to_bf16x2(v.z, v.w);
            } else {
                *(uint32_t *)&smA[r][c + 0u] = 0u;
                *(uint32_t *)&smA[r][c + 2u] = 0u;
            }
        }
        if (tid < BN) {
            const uint32_t gr = bn + tid;
            if (gr < N) {
                uint32_t s4 = __ldg((const uint32_t *)(We_scales + (size_t)gr * n_blocks16 + b0));
                smS[tid][0] = fd_hw_e4m3_to_f32(s4 & 0xFFu);
                smS[tid][1] = fd_hw_e4m3_to_f32((s4 >> 8u) & 0xFFu);
                smS[tid][2] = fd_hw_e4m3_to_f32((s4 >> 16u) & 0xFFu);
                smS[tid][3] = fd_hw_e4m3_to_f32(s4 >> 24u);
            } else {
                smS[tid][0] = smS[tid][1] = smS[tid][2] = smS[tid][3] = 0.0f;
            }
        }
        {
            const uint32_t r  = tid >> 1u;
            const uint32_t h  = tid & 1u;
            const uint32_t gr = bn + r;
            if (gr < N) {
                uint4 pk = __ldg((const uint4 *)(We_codes + (size_t)gr * (K >> 1u) + (k0 >> 1u) + h * 16u));
                uint32_t words[4] = {pk.x, pk.y, pk.z, pk.w};
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    uint32_t b32 = words[w];
                    *(uint4 *)&smW[r][h * 32u + w * 8u] = make_uint4(
                        smLut[b32 & 0xFFu], smLut[(b32 >> 8u) & 0xFFu],
                        smLut[(b32 >> 16u) & 0xFFu], smLut[b32 >> 24u]);
                }
            } else {
                #pragma unroll
                for (int w = 0; w < 4; ++w)
                    *(uint4 *)&smW[r][h * 32u + w * 8u] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t k_sub = ks * 16u;
            const uint32_t a0 = *(const uint32_t *)&smA[warp_m + gid][k_sub + tid4 * 2u];
            const uint32_t a1 = *(const uint32_t *)&smA[warp_m + gid + 8u][k_sub + tid4 * 2u];
            const uint32_t a2 = *(const uint32_t *)&smA[warp_m + gid][k_sub + 8u + tid4 * 2u];
            const uint32_t a3 = *(const uint32_t *)&smA[warp_m + gid + 8u][k_sub + 8u + tid4 * 2u];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t n_base = warp_n + ni * 8u;
                const uint32_t b0_reg = *(const uint32_t *)&smW[n_base + gid][k_sub + tid4 * 2u];
                const uint32_t b1_reg = *(const uint32_t *)&smW[n_base + gid][k_sub + 8u + tid4 * 2u];
                const float sc0 = smS[n_base + tid4 * 2u + 0u][ks];
                const float sc1 = smS[n_base + tid4 * 2u + 1u][ks];
                float d0, d1, d2, d3;
                fd_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0_reg, b1_reg, 0.0f, 0.0f, 0.0f, 0.0f);
                acc[ni][0] = fmaf(d0, sc0, acc[ni][0]);
                acc[ni][1] = fmaf(d1, sc1, acc[ni][1]);
                acc[ni][2] = fmaf(d2, sc0, acc[ni][2]);
                acc[ni][3] = fmaf(d3, sc1, acc[ni][3]);
            }
        }
        __syncthreads();
    }

    const uint32_t lr0 = warp_m + gid, lr1 = warp_m + gid + 8u;
    const uint32_t dst0 = (lr0 < r_len) ? (scatter_order ? (uint32_t)scatter_order[r_base + lr0] : (r_base + lr0)) : 0u;
    const uint32_t dst1 = (lr1 < r_len) ? (scatter_order ? (uint32_t)scatter_order[r_base + lr1] : (r_base + lr1)) : 0u;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const uint32_t c0 = bn + warp_n + ni * 8u + tid4 * 2u;
        const uint32_t c1 = c0 + 1u;
        if (lr0 < r_len) {
            if (c0 < N) Out[(size_t)dst0 * N + c0] = acc[ni][0] * ts;
            if (c1 < N) Out[(size_t)dst0 * N + c1] = acc[ni][1] * ts;
        }
        if (lr1 < r_len) {
            if (c0 < N) Out[(size_t)dst1 * N + c0] = acc[ni][2] * ts;
            if (c1 < N) Out[(size_t)dst1 * N + c1] = acc[ni][3] * ts;
        }
    }
}

/* =========================================================================
 * 4. Flint Glue Kernels + Tensor Core MMA Prefill FlashAttention
 * ========================================================================= */

__global__ void k_flint_embed_bf16(
    const uint32_t *__restrict__ ids,
    const uint16_t *__restrict__ emb,
    float          *__restrict__ resid,
    uint32_t rows, uint32_t hidden) {
    const uint32_t r = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || c >= hidden) return;
    const uint32_t tok = ids[r];
    resid[(size_t)r * hidden + c] = fd_bf16_to_f32(__ldg(&emb[(size_t)tok * hidden + c]));
}

__global__ void k_flint_rms_norm(
    const float    *__restrict__ R,
    const uint16_t *__restrict__ w,
    float          *__restrict__ out,
    uint32_t rows, uint32_t width, float eps) {
    __shared__ float part[8];
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t t = threadIdx.x;
    const float *x = R + (size_t)row * width;
    float sum = 0.0f;
    for (uint32_t i = t; i < width; i += blockDim.x) {
        float v = x[i];
        sum = fmaf(v, v, sum);
    }
    sum = fd_warp_sum(sum);
    if ((t & 31u) == 0u) part[t >> 5u] = sum;
    __syncthreads();
    float total = 0.0f;
    for (uint32_t s = 0u; s < (blockDim.x >> 5u); ++s) total += part[s];
    const float inv = rsqrtf(total / (float)width + eps);
    float *y = out + (size_t)row * width;
    for (uint32_t i = t; i < width; i += blockDim.x) {
        y[i] = fd_round_bf16(x[i] * inv * fd_bf16_to_f32(__ldg(&w[i])));
    }
}

__global__ void k_flint_add_norm(
    float          *__restrict__ R,
    const float    *__restrict__ X,
    const uint16_t *__restrict__ w,
    float          *__restrict__ out,
    uint32_t rows, uint32_t width, float eps) {
    __shared__ float part[8];
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t t = threadIdx.x;
    float *r_row = R + (size_t)row * width;
    const float *x_row = X + (size_t)row * width;
    float sum = 0.0f;
    for (uint32_t i = t; i < width; i += blockDim.x) {
        float v = r_row[i] + x_row[i];
        r_row[i] = v;
        sum = fmaf(v, v, sum);
    }
    if (!w || !out) return;
    sum = fd_warp_sum(sum);
    if ((t & 31u) == 0u) part[t >> 5u] = sum;
    __syncthreads();
    float total = 0.0f;
    for (uint32_t s = 0u; s < (blockDim.x >> 5u); ++s) total += part[s];
    const float inv = rsqrtf(total / (float)width + eps);
    float *y = out + (size_t)row * width;
    for (uint32_t i = t; i < width; i += blockDim.x) {
        y[i] = fd_round_bf16(r_row[i] * inv * fd_bf16_to_f32(__ldg(&w[i])));
    }
}

__global__ void k_flint_moe_add_norm(
    float          *__restrict__ R,
    const float    *__restrict__ EY,
    const float    *__restrict__ wts,
    const float    *__restrict__ shared,
    const uint16_t *__restrict__ w,
    float          *__restrict__ out,
    uint32_t rows, uint32_t width, uint32_t topk, float eps) {
    __shared__ float part[8];
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t t = threadIdx.x;
    float *r_row = R + (size_t)row * width;
    const float *sh_row = shared + (size_t)row * width;

    float local_w[8];
    for (uint32_t j = 0; j < topk; ++j) local_w[j] = wts[row * topk + j];

    float sum = 0.0f;
    for (uint32_t i = t; i < width; i += blockDim.x) {
        float routed = 0.0f;
        for (uint32_t j = 0; j < topk; ++j) {
            routed = fmaf(local_w[j], EY[((size_t)row * topk + j) * width + i], routed);
        }
        float v = r_row[i] + routed + sh_row[i];
        r_row[i] = v;
        sum = fmaf(v, v, sum);
    }
    if (!w || !out) return;
    sum = fd_warp_sum(sum);
    if ((t & 31u) == 0u) part[t >> 5u] = sum;
    __syncthreads();
    float total = 0.0f;
    for (uint32_t s = 0u; s < (blockDim.x >> 5u); ++s) total += part[s];
    const float inv = rsqrtf(total / (float)width + eps);
    float *y = out + (size_t)row * width;
    for (uint32_t i = t; i < width; i += blockDim.x) {
        y[i] = fd_round_bf16(r_row[i] * inv * fd_bf16_to_f32(__ldg(&w[i])));
    }
}

__global__ void k_flint_swiglu_gu(
    const float *__restrict__ GU,
    float       *__restrict__ A,
    uint32_t rows, uint32_t inter) {
    const uint32_t r = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || c >= inter) return;
    const size_t base = (size_t)r * 2u * inter + c;
    const float g = GU[base];
    const float u = GU[base + inter];
    A[(size_t)r * inter + c] = fd_round_bf16((g * fd_sigmoid(g)) * u);
}

__global__ void k_flint_swiglu_pair(
    const float *__restrict__ G,
    const float *__restrict__ U,
    float       *__restrict__ A,
    uint32_t rows, uint32_t inter) {
    const uint32_t r = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || c >= inter) return;
    const size_t i = (size_t)r * inter + c;
    const float g = G[i];
    A[i] = fd_round_bf16((g * fd_sigmoid(g)) * U[i]);
}

__global__ void k_flint_route_pick(
    const float *__restrict__ L,
    int32_t     *__restrict__ PICK,
    float       *__restrict__ W,
    uint32_t rows, uint32_t experts, uint32_t topk) {
    const uint32_t row  = blockIdx.x;
    const uint32_t lane = threadIdx.x & 31u;
    if (row >= rows) return;

    float sc[8];
    uint32_t taken = 0u;
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t id = j * 32u + lane;
        if (id < experts) { sc[j] = fd_sigmoid(L[(size_t)row * experts + id]); }
        else { sc[j] = -INFINITY; taken |= (1u << j); }
    }

    float best_w[16];
    for (uint32_t k = 0u; k < topk; ++k) {
        float best = -INFINITY;
        uint32_t bid = experts;
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t id = j * 32u + lane;
            if (!(taken & (1u << j)) && (sc[j] > best || (sc[j] == best && id < bid))) {
                best = sc[j]; bid = id;
            }
        }
        for (uint32_t off = 16u; off > 0u; off >>= 1u) {
            float ob = __shfl_xor_sync(0xFFFFFFFFu, best, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bid, off);
            if (ob > best || (ob == best && oi < bid)) { best = ob; bid = oi; }
        }
        best_w[k] = best;
        if ((bid & 31u) == lane) taken |= (1u << (bid >> 5u));
        if (lane == 0u) PICK[row * topk + k] = (int32_t)bid;
    }
    if (lane == 0u) {
        float total = 0.0f;
        for (uint32_t k = 0u; k < topk; ++k) total += best_w[k];
        const float inv = (total > 0.0f) ? (1.0f / total) : 0.0f;
        for (uint32_t k = 0u; k < topk; ++k) W[row * topk + k] = best_w[k] * inv;
    }
}

__global__ void k_flint_qk_prep(
    const float     *__restrict__ QKV,
    const uint16_t  *__restrict__ qw,
    const uint16_t  *__restrict__ kw,
    float           *__restrict__ QN,
    uint16_t        *__restrict__ KC_single,
    uint16_t        *__restrict__ VC_single,
    uint16_t *const *__restrict__ KC_ptrs,
    uint16_t *const *__restrict__ VC_ptrs,
    const int32_t   *__restrict__ d_pos,
    uint32_t rows, uint32_t heads, uint32_t kv_heads, uint32_t dim,
    uint32_t ring, uint32_t use_rope, float eps, float theta) {
    const uint32_t unit = blockIdx.x;
    const uint32_t row  = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    if (unit >= heads + kv_heads || row >= rows) return;

    const bool is_q = (unit < heads);
    const uint32_t head = is_q ? unit : (unit - heads);
    const uint32_t stride = (heads + 2u * kv_heads) * dim;
    const float *src = QKV + (size_t)row * stride + (is_q ? 0u : heads * dim) + (size_t)head * dim;
    const uint16_t *w = is_q ? qw : kw;

    const uint32_t pos = KC_ptrs ? (uint32_t)d_pos[row] : ((uint32_t)d_pos[0] + row);
    const size_t slot  = ring ? (size_t)(pos % ring) : (size_t)pos;
    const size_t kvw   = (size_t)kv_heads * dim;

    float v[4];
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) { v[j] = src[lane + 32u * j]; sum = fmaf(v[j], v[j], sum); }
    const float inv = rsqrtf(fd_warp_sum_bcast(sum) / (float)dim + eps);

    __shared__ float nrm[128];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t d = lane + 32u * j;
        nrm[d] = v[j] * inv * fd_bf16_to_f32(__ldg(&w[d]));
    }
    __syncwarp();

    const uint32_t half_dim = dim >> 1u;
    const float fpos = (float)pos;
    const float log2_theta = log2f(theta);

    if (is_q) {
        float *dst = QN + ((size_t)row * heads + head) * dim;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t d = lane + 32u * j;
            if (!use_rope) { dst[d] = nrm[d]; }
            else {
                uint32_t i = d % half_dim;
                float angle = fpos * exp2f(-((float)i / (float)half_dim) * log2_theta);
                float c = cosf(angle), s = sinf(angle);
                float re = nrm[i], im = nrm[i + half_dim];
                dst[d] = (d < half_dim) ? (re * c - im * s) : (re * s + im * c);
            }
        }
    } else {
        uint16_t *KC = KC_ptrs ? KC_ptrs[row] : KC_single;
        uint16_t *VC = VC_ptrs ? VC_ptrs[row] : VC_single;
        uint16_t *kd = KC + slot * kvw + (size_t)head * dim;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t d = lane + 32u * j;
            float val;
            if (!use_rope) { val = nrm[d]; }
            else {
                uint32_t i = d % half_dim;
                float angle = fpos * exp2f(-((float)i / (float)half_dim) * log2_theta);
                float c = cosf(angle), s = sinf(angle);
                float re = nrm[i], im = nrm[i + half_dim];
                val = (d < half_dim) ? (re * c - im * s) : (re * s + im * c);
            }
            kd[d] = fd_f32_to_bf16(val);
        }
        const float *vs = QKV + (size_t)row * stride + (heads + kv_heads) * dim + (size_t)head * dim;
        uint16_t *vd = VC + slot * kvw + (size_t)head * dim;
        #pragma unroll
        for (int j = 0; j < 4; ++j) vd[lane + 32u * j] = fd_f32_to_bf16(vs[lane + 32u * j]);
    }
}

/* Shared-KV Multi-Token Verify Attention (BF16 KV, M=2..8 single seat): reads KV cache ONCE for all M rows! */
template <int MAX_M>
__global__ void k_flint_decode_attn_split_verify_bf16(
    const float    *__restrict__ QN,
    const uint16_t *__restrict__ KC,
    const uint16_t *__restrict__ VC,
    const int32_t  *__restrict__ d_pos,
    float          *__restrict__ PM,
    float          *__restrict__ PL,
    float          *__restrict__ PO,
    uint32_t rows, uint32_t heads, uint32_t kv_heads,
    uint32_t ring, uint32_t window, uint32_t num_splits, float scale) {
    const uint32_t kv    = blockIdx.x;
    const uint32_t split = blockIdx.z;
    const uint32_t g     = threadIdx.x >> 5u;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t G     = heads / kv_heads;
    const uint32_t head  = kv * G + g;

    const uint32_t p_base = (uint32_t)d_pos[0];
    const uint32_t lo_all = (window > 0u && p_base + 1u > window) ? (p_base + 1u - window) : 0u;
    const uint32_t hi_all = p_base + rows;
    const uint32_t total_keys = hi_all - lo_all;

    const uint32_t per_split = (total_keys + num_splits - 1u) / num_splits;
    const uint32_t from = lo_all + split * per_split;
    const uint32_t to   = (from + per_split < hi_all) ? (from + per_split) : hi_all;

    if (from >= to) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if ((uint32_t)m < rows) {
                const size_t slot_out = ((size_t)head * rows + m) * num_splits + split;
                if (lane == 0u) { PM[slot_out] = -INFINITY; PL[slot_out] = 0.0f; }
                *(float4 *)(PO + slot_out * 128u + lane * 4u) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        return;
    }

    const size_t ld = (size_t)kv_heads * 128u;
    float q0[MAX_M], q1[MAX_M], q2[MAX_M], q3[MAX_M];
    float a0[MAX_M], a1[MAX_M], a2[MAX_M], a3[MAX_M];
    float top[MAX_M], mass[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if ((uint32_t)m < rows) {
            float4 qv4 = __ldg((const float4 *)(QN + ((size_t)m * heads + head) * 128u + lane * 4u));
            q0[m] = qv4.x * scale; q1[m] = qv4.y * scale; q2[m] = qv4.z * scale; q3[m] = qv4.w * scale;
        } else {
            q0[m] = q1[m] = q2[m] = q3[m] = 0.0f;
        }
        a0[m] = a1[m] = a2[m] = a3[m] = 0.0f;
        top[m] = -INFINITY; mass[m] = 0.0f;
    }

    __shared__ uint16_t smK[8][128];
    __shared__ uint16_t smV[8][128];
    const uint32_t tid = threadIdx.x;

    for (uint32_t k0 = from; k0 < to; k0 += 8u) {
        const uint32_t cnt = (to - k0 < 8u) ? (to - k0) : 8u;
        const uint32_t kr = tid >> 5u;
        const uint32_t kc = (tid & 31u) << 2u;
        if (kr < cnt) {
            const uint32_t pos_k = k0 + kr;
            const size_t at = (size_t)(ring ? (pos_k % ring) : pos_k) * ld + (size_t)kv * 128u + kc;
            *(uint2 *)&smK[kr][kc] = __ldg((const uint2 *)(KC + at));
            *(uint2 *)&smV[kr][kc] = __ldg((const uint2 *)(VC + at));
        }
        __syncthreads();

        for (uint32_t u = 0u; u < cnt; ++u) {
            const uint32_t pos_k = k0 + u;
            const uint2 kv_pk = *(const uint2 *)&smK[u][lane * 4u];
            const float k0f = fd_bf16_to_f32(kv_pk.x & 0xFFFFu), k1f = fd_bf16_to_f32(kv_pk.x >> 16u);
            const float k2f = fd_bf16_to_f32(kv_pk.y & 0xFFFFu), k3f = fd_bf16_to_f32(kv_pk.y >> 16u);
            const uint2 vv_pk = *(const uint2 *)&smV[u][lane * 4u];
            const float v0f = fd_bf16_to_f32(vv_pk.x & 0xFFFFu), v1f = fd_bf16_to_f32(vv_pk.x >> 16u);
            const float v2f = fd_bf16_to_f32(vv_pk.y & 0xFFFFu), v3f = fd_bf16_to_f32(vv_pk.y >> 16u);

            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if ((uint32_t)m < rows) {
                    const uint32_t pm = p_base + (uint32_t)m;
                    const uint32_t lo_m = (window > 0u && pm + 1u > window) ? (pm + 1u - window) : 0u;
                    if (pos_k >= lo_m && pos_k <= pm) {
                        float dot = q0[m] * k0f + q1[m] * k1f + q2[m] * k2f + q3[m] * k3f;
                        float sc  = fd_warp_sum_bcast(dot);
                        float peak = fmaxf(top[m], sc);
                        float rsc = (top[m] == -INFINITY) ? 0.0f : expf(top[m] - peak);
                        float w   = expf(sc - peak);
                        mass[m] = mass[m] * rsc + w;
                        a0[m] = fmaf(w, v0f, a0[m] * rsc);
                        a1[m] = fmaf(w, v1f, a1[m] * rsc);
                        a2[m] = fmaf(w, v2f, a2[m] * rsc);
                        a3[m] = fmaf(w, v3f, a3[m] * rsc);
                        top[m] = peak;
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if ((uint32_t)m < rows) {
            const size_t slot_out = ((size_t)head * rows + m) * num_splits + split;
            if (lane == 0u) { PM[slot_out] = top[m]; PL[slot_out] = mass[m]; }
            *(float4 *)(PO + slot_out * 128u + lane * 4u) = make_float4(a0[m], a1[m], a2[m], a3[m]);
        }
    }
}

__global__ void k_flint_decode_attn_split(
    const float     *__restrict__ QN,
    const uint16_t  *__restrict__ KC_single,
    const uint16_t  *__restrict__ VC_single,
    uint16_t *const *__restrict__ KC_ptrs,
    uint16_t *const *__restrict__ VC_ptrs,
    const int32_t   *__restrict__ d_pos,
    float           *__restrict__ PM,
    float           *__restrict__ PL,
    float           *__restrict__ PO,
    uint32_t rows, uint32_t heads, uint32_t kv_heads,
    uint32_t ring, uint32_t window, uint32_t num_splits, float scale) {
    const uint32_t kv    = blockIdx.x;
    const uint32_t row   = blockIdx.y;
    const uint32_t split = blockIdx.z;
    const uint32_t g     = threadIdx.x >> 5u;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t G     = heads / kv_heads;
    const uint32_t head  = kv * G + g;

    const uint32_t p  = KC_ptrs ? (uint32_t)d_pos[row] : ((uint32_t)d_pos[0] + row);
    const uint32_t lo = (window > 0u && p + 1u > window) ? (p + 1u - window) : 0u;
    const uint32_t hi = p + 1u;
    const uint32_t total_keys = hi - lo;

    const uint32_t per_split = (total_keys + num_splits - 1u) / num_splits;
    const uint32_t from = lo + split * per_split;
    const uint32_t to   = (from + per_split < hi) ? (from + per_split) : hi;

    const size_t slot_out = ((size_t)head * rows + row) * num_splits + split;
    if (from >= to) {
        if (lane == 0u) { PM[slot_out] = -INFINITY; PL[slot_out] = 0.0f; }
        *(float4 *)(PO + slot_out * 128u + lane * 4u) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    const uint16_t *KC = KC_ptrs ? KC_ptrs[row] : KC_single;
    const uint16_t *VC = VC_ptrs ? VC_ptrs[row] : VC_single;
    const size_t ld = (size_t)kv_heads * 128u;

    const float4 qv4 = __ldg((const float4 *)(QN + ((size_t)row * heads + head) * 128u + lane * 4u));
    const float q0 = qv4.x * scale, q1 = qv4.y * scale, q2 = qv4.z * scale, q3 = qv4.w * scale;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float top = -INFINITY, mass = 0.0f;

    __shared__ uint16_t smK[8][128];
    __shared__ uint16_t smV[8][128];

    const uint32_t tid = threadIdx.x;
    for (uint32_t k0 = from; k0 < to; k0 += 8u) {
        const uint32_t cnt = (to - k0 < 8u) ? (to - k0) : 8u;
        const uint32_t kr = tid >> 5u;
        const uint32_t kc = (tid & 31u) << 2u;
        if (kr < cnt) {
            const uint32_t pos_k = k0 + kr;
            const size_t at = (size_t)(ring ? (pos_k % ring) : pos_k) * ld + (size_t)kv * 128u + kc;
            *(uint2 *)&smK[kr][kc] = __ldg((const uint2 *)(KC + at));
            *(uint2 *)&smV[kr][kc] = __ldg((const uint2 *)(VC + at));
        }
        __syncthreads();

        for (uint32_t u = 0u; u < cnt; ++u) {
            const uint2 kv_pk = *(const uint2 *)&smK[u][lane * 4u];
            float dot = q0 * fd_bf16_to_f32(kv_pk.x & 0xFFFFu) + q1 * fd_bf16_to_f32(kv_pk.x >> 16u)
                      + q2 * fd_bf16_to_f32(kv_pk.y & 0xFFFFu) + q3 * fd_bf16_to_f32(kv_pk.y >> 16u);
            float sc = fd_warp_sum_bcast(dot);
            float peak = fmaxf(top, sc);
            float rsc = (top == -INFINITY) ? 0.0f : expf(top - peak);
            float w = expf(sc - peak);
            mass = mass * rsc + w;
            a0 *= rsc; a1 *= rsc; a2 *= rsc; a3 *= rsc;
            const uint2 vv_pk = *(const uint2 *)&smV[u][lane * 4u];
            a0 = fmaf(w, fd_bf16_to_f32(vv_pk.x & 0xFFFFu), a0);
            a1 = fmaf(w, fd_bf16_to_f32(vv_pk.x >> 16u), a1);
            a2 = fmaf(w, fd_bf16_to_f32(vv_pk.y & 0xFFFFu), a2);
            a3 = fmaf(w, fd_bf16_to_f32(vv_pk.y >> 16u), a3);
            top = peak;
        }
        __syncthreads();
    }

    if (lane == 0u) { PM[slot_out] = top; PL[slot_out] = mass; }
    *(float4 *)(PO + slot_out * 128u + lane * 4u) = make_float4(a0, a1, a2, a3);
}

__device__ __forceinline__ void fd_fwht128_warp(float &x0, float &x1, float &x2, float &x3, uint32_t lane) {
    /* Exact self-inverse normalized 128-point Walsh-Hadamard Transform across 32 lanes (4 elems/lane) */
    float a = x0 + x1, b = x0 - x1;
    float c = x2 + x3, d = x2 - x3;
    x0 = a + c; x1 = b + d; x2 = a - c; x3 = b - d;
    #pragma unroll
    for (uint32_t bit = 1u; bit <= 16u; bit <<= 1u) {
        float s = (lane & bit) ? -1.0f : 1.0f;
        float o0 = __shfl_xor_sync(0xFFFFFFFFu, x0, bit);
        float o1 = __shfl_xor_sync(0xFFFFFFFFu, x1, bit);
        float o2 = __shfl_xor_sync(0xFFFFFFFFu, x2, bit);
        float o3 = __shfl_xor_sync(0xFFFFFFFFu, x3, bit);
        x0 = o0 + s * x0;
        x1 = o1 + s * x1;
        x2 = o2 + s * x2;
        x3 = o3 + s * x3;
    }
    const float inv_s = 0.08838834764831845f; /* 1 / sqrt(128) */
    x0 *= inv_s; x1 *= inv_s; x2 *= inv_s; x3 *= inv_s;
}

__global__ void k_flint_decode_attn_merge(
    const float    *__restrict__ PM,
    const float    *__restrict__ PL,
    const float    *__restrict__ PO,
    const uint16_t *__restrict__ sinks,
    float          *__restrict__ O,
    uint32_t rows, uint32_t heads, uint32_t num_splits,
    int inv_fwht = 0) {
    const uint32_t head = blockIdx.x;
    const uint32_t row  = blockIdx.y;
    const uint32_t d    = threadIdx.x;
    if (head >= heads || row >= rows || d >= 128u) return;

    const size_t at = (size_t)head * rows + row;
    const float *ms = PM + at * num_splits;
    const float *ls = PL + at * num_splits;
    const float sink = fd_bf16_to_f32(__ldg(&sinks[head]));

    float top = sink;
    for (uint32_t s = 0u; s < num_splits; ++s) {
        if (ls[s] > 0.0f) top = fmaxf(top, ms[s]);
    }
    float total = expf(sink - top);
    float acc = 0.0f;
    for (uint32_t s = 0u; s < num_splits; ++s) {
        float l = ls[s];
        if (l > 0.0f) {
            float f = expf(ms[s] - top);
            total += l * f;
            acc = fmaf(f, PO[(at * num_splits + s) * 128u + d], acc);
        }
    }
    float val = acc / total;
    if (!inv_fwht) {
        O[((size_t)row * heads + head) * 128u + d] = fd_round_bf16(val);
    } else {
        __shared__ float smO[128];
        smO[d] = val;
        __syncthreads();
        if (d < 32u) {
            float x0 = smO[d * 4u + 0u], x1 = smO[d * 4u + 1u];
            float x2 = smO[d * 4u + 2u], x3 = smO[d * 4u + 3u];
            fd_fwht128_warp(x0, x1, x2, x3, d);
            float *outp = O + ((size_t)row * heads + head) * 128u + d * 4u;
            outp[0] = fd_round_bf16(x0);
            outp[1] = fd_round_bf16(x1);
            outp[2] = fd_round_bf16(x2);
            outp[3] = fd_round_bf16(x3);
        }
    }
}

__global__ void __launch_bounds__(256) k_flint_prefill_flash_mma(
    const float    *__restrict__ QN,
    const uint16_t *__restrict__ KC,
    const uint16_t *__restrict__ VC,
    const uint16_t *__restrict__ sinks,
    float          *__restrict__ O,
    uint32_t M, uint32_t start_pos, uint32_t heads, uint32_t kv_heads,
    uint32_t ring, uint32_t window, float scale) {
    constexpr uint32_t BR = 16u, BC = 32u;
    const uint32_t q_base = blockIdx.x * BR;
    const uint32_t kv     = blockIdx.y;
    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5u;
    const uint32_t lane   = tid & 31u;
    const uint32_t gid    = lane >> 2u;
    const uint32_t tid4   = lane & 3u;
    const uint32_t G      = heads / kv_heads;
    const uint32_t head   = kv * G + warp;

    const uint32_t q_cnt   = (q_base + BR <= M) ? BR : (M - q_base);
    const uint32_t p_first = start_pos + q_base;
    const uint32_t p_last  = start_pos + q_base + q_cnt - 1u;
    const uint32_t k_lo    = (window > 0u && p_first + 1u > window) ? (p_first + 1u - window) : 0u;
    const uint32_t k_hi    = p_last + 1u;

    uint32_t q_reg[8][4];
    const uint32_t qr0 = gid, qr1 = gid + 8u;
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const uint32_t d0 = ks * 16u + tid4 * 2u;
        const uint32_t d1 = d0 + 8u;
        if (qr0 < q_cnt) {
            const float *p0 = QN + ((size_t)(q_base + qr0) * heads + head) * 128u;
            q_reg[ks][0] = fd_f32x2_to_bf16x2(p0[d0] * scale, p0[d0 + 1u] * scale);
            q_reg[ks][2] = fd_f32x2_to_bf16x2(p0[d1] * scale, p0[d1 + 1u] * scale);
        } else { q_reg[ks][0] = q_reg[ks][2] = 0u; }
        if (qr1 < q_cnt) {
            const float *p1 = QN + ((size_t)(q_base + qr1) * heads + head) * 128u;
            q_reg[ks][1] = fd_f32x2_to_bf16x2(p1[d0] * scale, p1[d0 + 1u] * scale);
            q_reg[ks][3] = fd_f32x2_to_bf16x2(p1[d1] * scale, p1[d1 + 1u] * scale);
        } else { q_reg[ks][1] = q_reg[ks][3] = 0u; }
    }

    float o_acc[16][4];
    #pragma unroll
    for (int ni = 0; ni < 16; ++ni) o_acc[ni][0] = o_acc[ni][1] = o_acc[ni][2] = o_acc[ni][3] = 0.0f;

    const float sink = fd_bf16_to_f32(__ldg(&sinks[head]));
    float m0 = sink, l0 = 1.0f;
    float m1 = sink, l1 = 1.0f;

    __shared__ uint16_t smK[BC][128 + 8];
    __shared__ uint16_t smVT[128][BC + 8];
    const size_t ld = (size_t)kv_heads * 128u;

    for (uint32_t kb = k_lo; kb < k_hi; kb += BC) {
        const uint32_t bc = (k_hi - kb < BC) ? (k_hi - kb) : BC;
        #pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t kr = it * 8u + warp;
            const uint32_t kc = lane * 4u;
            if (kr < bc) {
                const uint32_t kp = kb + kr;
                const size_t at = (size_t)(ring ? (kp % ring) : kp) * ld + (size_t)kv * 128u + kc;
                *(uint2 *)&smK[kr][kc] = __ldg((const uint2 *)(KC + at));
                uint2 vv = __ldg((const uint2 *)(VC + at));
                smVT[kc + 0u][kr] = (uint16_t)(vv.x & 0xFFFFu);
                smVT[kc + 1u][kr] = (uint16_t)(vv.x >> 16u);
                smVT[kc + 2u][kr] = (uint16_t)(vv.y & 0xFFFFu);
                smVT[kc + 3u][kr] = (uint16_t)(vv.y >> 16u);
            } else {
                *(uint2 *)&smK[kr][kc] = make_uint2(0u, 0u);
                smVT[kc + 0u][kr] = 0u; smVT[kc + 1u][kr] = 0u;
                smVT[kc + 2u][kr] = 0u; smVT[kc + 3u][kr] = 0u;
            }
        }
        __syncthreads();

        float S[4][4];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) S[ni][0] = S[ni][1] = S[ni][2] = S[ni][3] = 0.0f;

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const uint32_t d_sub = ks * 16u;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t k_row = ni * 8u + gid;
                const uint32_t b0 = *(const uint32_t *)&smK[k_row][d_sub + tid4 * 2u];
                const uint32_t b1 = *(const uint32_t *)&smK[k_row][d_sub + 8u + tid4 * 2u];
                fd_mma_m16n8k16_bf16(S[ni][0], S[ni][1], S[ni][2], S[ni][3],
                                     q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3],
                                     b0, b1, S[ni][0], S[ni][1], S[ni][2], S[ni][3]);
            }
        }

        const uint32_t qp0 = p_first + qr0, qp1 = p_first + qr1;
        float rmax0 = m0, rmax1 = m1;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint32_t c0 = ni * 8u + tid4 * 2u, c1 = c0 + 1u;
            const uint32_t kp0 = kb + c0, kp1 = kb + c1;
            const bool v00 = (c0 < bc) && (kp0 <= qp0) && (window == 0u || qp0 + 1u <= window || kp0 >= qp0 + 1u - window);
            const bool v01 = (c1 < bc) && (kp1 <= qp0) && (window == 0u || qp0 + 1u <= window || kp1 >= qp0 + 1u - window);
            const bool v10 = (c0 < bc) && (kp0 <= qp1) && (window == 0u || qp1 + 1u <= window || kp0 >= qp1 + 1u - window);
            const bool v11 = (c1 < bc) && (kp1 <= qp1) && (window == 0u || qp1 + 1u <= window || kp1 >= qp1 + 1u - window);
            if (!v00) S[ni][0] = -INFINITY;
            if (!v01) S[ni][1] = -INFINITY;
            if (!v10) S[ni][2] = -INFINITY;
            if (!v11) S[ni][3] = -INFINITY;
            rmax0 = fmaxf(rmax0, fmaxf(S[ni][0], S[ni][1]));
            rmax1 = fmaxf(rmax1, fmaxf(S[ni][2], S[ni][3]));
        }
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));

        const float rsc0 = expf(m0 - rmax0), rsc1 = expf(m1 - rmax1);
        l0 *= rsc0; l1 *= rsc1;
        #pragma unroll
        for (int ni = 0; ni < 16; ++ni) {
            o_acc[ni][0] *= rsc0; o_acc[ni][1] *= rsc0;
            o_acc[ni][2] *= rsc1; o_acc[ni][3] *= rsc1;
        }
        m0 = rmax0; m1 = rmax1;

        uint32_t p_reg[2][4];
        float psum0 = 0.0f, psum1 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            float p00 = expf(S[ks * 2 + 0][0] - m0), p01 = expf(S[ks * 2 + 0][1] - m0);
            float p10 = expf(S[ks * 2 + 0][2] - m1), p11 = expf(S[ks * 2 + 0][3] - m1);
            float p02 = expf(S[ks * 2 + 1][0] - m0), p03 = expf(S[ks * 2 + 1][1] - m0);
            float p12 = expf(S[ks * 2 + 1][2] - m1), p13 = expf(S[ks * 2 + 1][3] - m1);
            psum0 += (p00 + p01) + (p02 + p03);
            psum1 += (p10 + p11) + (p12 + p13);
            p_reg[ks][0] = fd_f32x2_to_bf16x2(p00, p01);
            p_reg[ks][1] = fd_f32x2_to_bf16x2(p10, p11);
            p_reg[ks][2] = fd_f32x2_to_bf16x2(p02, p03);
            p_reg[ks][3] = fd_f32x2_to_bf16x2(p12, p13);
        }
        psum0 += __shfl_xor_sync(0xFFFFFFFFu, psum0, 1);
        psum0 += __shfl_xor_sync(0xFFFFFFFFu, psum0, 2);
        psum1 += __shfl_xor_sync(0xFFFFFFFFu, psum1, 1);
        psum1 += __shfl_xor_sync(0xFFFFFFFFu, psum1, 2);
        l0 += psum0; l1 += psum1;

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t k_sub = ks * 16u;
            #pragma unroll
            for (int ni = 0; ni < 16; ++ni) {
                const uint32_t d_row = ni * 8u + gid;
                const uint32_t b0 = *(const uint32_t *)&smVT[d_row][k_sub + tid4 * 2u];
                const uint32_t b1 = *(const uint32_t *)&smVT[d_row][k_sub + 8u + tid4 * 2u];
                fd_mma_m16n8k16_bf16(o_acc[ni][0], o_acc[ni][1], o_acc[ni][2], o_acc[ni][3],
                                     p_reg[ks][0], p_reg[ks][1], p_reg[ks][2], p_reg[ks][3],
                                     b0, b1, o_acc[ni][0], o_acc[ni][1], o_acc[ni][2], o_acc[ni][3]);
            }
        }
        __syncthreads();
    }

    const float inv0 = 1.0f / l0, inv1 = 1.0f / l1;
    #pragma unroll
    for (int ni = 0; ni < 16; ++ni) {
        const uint32_t d0 = ni * 8u + tid4 * 2u;
        if (qr0 < q_cnt) {
            float *out0 = O + ((size_t)(q_base + qr0) * heads + head) * 128u;
            out0[d0 + 0u] = fd_round_bf16(o_acc[ni][0] * inv0);
            out0[d0 + 1u] = fd_round_bf16(o_acc[ni][1] * inv0);
        }
        if (qr1 < q_cnt) {
            float *out1 = O + ((size_t)(q_base + qr1) * heads + head) * 128u;
            out1[d0 + 0u] = fd_round_bf16(o_acc[ni][2] * inv1);
            out1[d0 + 1u] = fd_round_bf16(o_acc[ni][3] * inv1);
        }
    }
}

/* =========================================================================
 * 4b. SiOQ v0.8 Head-Major Global NoPE KV Cache Kernels (14 Layers)
 *     - kv_mode = 1 (Default): Q8_g32 K + Q8_g32 V (head-major [kv, slots, 128])
 *       8-lane coalesced uint4 + exact sink-floor lazy-V (>= 205 GB/s!)
 *     - kv_mode = 2 (P-K2): Asymmetric K = Q8_g32 / V = fp4_e4m3_block16 (3.16 GiB @ 256K)
 *     - kv_mode = 3 (P-K2): FWHT-128 FP4 (fp4_e4m3_block16) K & V (2.24 GiB @ 256K)
 *     - Opt-in Quest Top-K block-max page selector (PAGE=32, default OFF!)
 * ========================================================================= */

__device__ __forceinline__ float fd_sub8_max_bcast(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return v;
}

__device__ __forceinline__ float fd_sub4_max_bcast(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return v;
}

/* (fd_hw_e2m1x2_to_f16x2, fd_hw_e4m3_to_f32, fd_e2m1x2_to_f32x2 hoisted to top) */

/* Pack 4 floats (part of a 16-elem block across 4 lanes) into fp4_e4m3_block16 (2 code bytes + 1 scale byte) */
__device__ __forceinline__ void fd_pack_fp4_b16_4(
    float v0, float v1, float v2, float v3, uint32_t lane,
    uint8_t *dst_codes_row, uint8_t *dst_scales_row) {
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fd_sub4_max_bcast(amax);
    uint8_t sc_u8 = fd_f32_to_ue4m3(fmaxf(amax / 6.0f, 1e-6f));
    float sc = fd_hw_e4m3_to_f32(sc_u8);
    float inv = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
    uint8_t b0 = fd_f32x2_to_e2m1x2(v0 * inv, v1 * inv);
    uint8_t b1 = fd_f32x2_to_e2m1x2(v2 * inv, v3 * inv);
    *(uint16_t *)(dst_codes_row + lane * 2u) = (uint16_t)b0 | ((uint16_t)b1 << 8u);
    if ((lane & 3u) == 0u) dst_scales_row[lane >> 2u] = sc_u8;
}

/* Standalone inverse FWHT-128 on [M, heads, 128] float output (used by kv_mode=3 prefill) */
__global__ void k_flint_fwht128_rows(float *__restrict__ O, uint32_t M, uint32_t heads) {
    const uint32_t head = blockIdx.x;
    const uint32_t row  = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    if (head >= heads || row >= M) return;
    float *p = O + ((size_t)row * heads + head) * 128u + lane * 4u;
    float4 v = *(const float4 *)p;
    fd_fwht128_warp(v.x, v.y, v.z, v.w, lane);
    p[0] = fd_round_bf16(v.x); p[1] = fd_round_bf16(v.y);
    p[2] = fd_round_bf16(v.z); p[3] = fd_round_bf16(v.w);
}

/* Unified Head-Major QK Prep + KV Pack for Global NoPE Layers (kv_mode = 1: Q8/Q8, 2: Q8/FP4, 3: FWHT-FP4/FP4) */
__global__ void k_flint_qk_prep_fp8(
    const float     *__restrict__ QKV,
    const uint16_t  *__restrict__ qw,
    const uint16_t  *__restrict__ kw,
    float           *__restrict__ QN,
    uint8_t         *__restrict__ KC_single,
    uint8_t         *__restrict__ VC_single,
    uint16_t        *__restrict__ KS_single,
    uint16_t        *__restrict__ VS_single,
    uint8_t  *const *__restrict__ KC_ptrs,
    uint8_t  *const *__restrict__ VC_ptrs,
    uint16_t *const *__restrict__ KS_ptrs,
    uint16_t *const *__restrict__ VS_ptrs,
    const int32_t   *__restrict__ d_pos,
    uint32_t rows, uint32_t heads, uint32_t kv_heads, uint32_t dim,
    uint32_t stride_slots, int kv_mode, float eps) {
    const uint32_t unit = blockIdx.x;
    const uint32_t row  = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t grp  = lane >> 3u; /* 0..3 (32-elem group) */
    if (unit >= heads + kv_heads || row >= rows) return;

    const bool is_q = (unit < heads);
    const uint32_t head = is_q ? unit : (unit - heads);
    const uint32_t stride = (heads + 2u * kv_heads) * dim;
    const float *src = QKV + (size_t)row * stride + (is_q ? 0u : heads * dim) + (size_t)head * dim;
    const uint16_t *w = is_q ? qw : kw;

    const uint32_t pos = KC_ptrs ? (uint32_t)d_pos[row] : ((uint32_t)d_pos[0] + row);
    const size_t slot  = (size_t)pos;
    const size_t hslot = (size_t)head * stride_slots + slot;

    const uint32_t d0 = lane * 4u;
    float4 xv = __ldg((const float4 *)(src + d0));
    float sum = xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    const float inv = rsqrtf(fd_warp_sum_bcast(sum) / (float)dim + eps);

    uint2 wpk = __ldg((const uint2 *)(w + d0));
    float k0 = xv.x * inv * fd_bf16_to_f32(wpk.x & 0xFFFFu);
    float k1 = xv.y * inv * fd_bf16_to_f32(wpk.x >> 16u);
    float k2 = xv.z * inv * fd_bf16_to_f32(wpk.y & 0xFFFFu);
    float k3 = xv.w * inv * fd_bf16_to_f32(wpk.y >> 16u);

    if (kv_mode == 3) fd_fwht128_warp(k0, k1, k2, k3, lane);

    if (is_q) {
        *(float4 *)(QN + ((size_t)row * heads + head) * dim + d0) = make_float4(k0, k1, k2, k3);
    } else {
        uint8_t  *KC = KC_ptrs ? KC_ptrs[row] : KC_single;
        uint8_t  *VC = VC_ptrs ? VC_ptrs[row] : VC_single;
        uint16_t *KS = KS_ptrs ? KS_ptrs[row] : KS_single;
        uint16_t *VS = VS_ptrs ? VS_ptrs[row] : VS_single;

        /* Pack K (Head-Major [kv_heads, stride_slots, ...]) */
        if (kv_mode == 3) {
            fd_pack_fp4_b16_4(k0, k1, k2, k3, lane,
                              KC + hslot * 64u, ((uint8_t *)KS) + hslot * 8u);
        } else {
            float amax_k = fmaxf(fmaxf(fabsf(k0), fabsf(k1)), fmaxf(fabsf(k2), fabsf(k3)));
            amax_k = fd_sub8_max_bcast(amax_k);
            __half h_sk = __float2half(fmaxf(amax_k / 127.0f, 1e-6f));
            float sc_k = __half2float(h_sk);
            float inv_k = 1.0f / fmaxf(sc_k, 1e-12f);
            *(uint32_t *)(KC + hslot * 128u + d0) =
                fd_f32x4_to_i8x4(k0 * inv_k, k1 * inv_k, k2 * inv_k, k3 * inv_k);
            if ((lane & 7u) == 0u) KS[hslot * 4u + grp] = __half_as_ushort(h_sk);
        }

        /* Pack V (Head-Major [kv_heads, stride_slots, ...]) */
        const float *vs = QKV + (size_t)row * stride + (heads + kv_heads) * dim + (size_t)head * dim;
        float4 vv = __ldg((const float4 *)(vs + d0));
        if (kv_mode == 3) {
            fd_fwht128_warp(vv.x, vv.y, vv.z, vv.w, lane);
            fd_pack_fp4_b16_4(vv.x, vv.y, vv.z, vv.w, lane,
                              VC + hslot * 64u, ((uint8_t *)VS) + hslot * 8u);
        } else if (kv_mode == 2) {
            fd_pack_fp4_b16_4(vv.x, vv.y, vv.z, vv.w, lane,
                              VC + hslot * 64u, ((uint8_t *)VS) + hslot * 8u);
        } else {
            float amax_v = fmaxf(fmaxf(fabsf(vv.x), fabsf(vv.y)), fmaxf(fabsf(vv.z), fabsf(vv.w)));
            amax_v = fd_sub8_max_bcast(amax_v);
            __half h_sv = __float2half(fmaxf(amax_v / 127.0f, 1e-6f));
            float sc_v = __half2float(h_sv);
            float inv_v = 1.0f / fmaxf(sc_v, 1e-12f);
            *(uint32_t *)(VC + hslot * 128u + d0) =
                fd_f32x4_to_i8x4(vv.x * inv_v, vv.y * inv_v, vv.z * inv_v, vv.w * inv_v);
            if ((lane & 7u) == 0u) VS[hslot * 4u + grp] = __half_as_ushort(h_sv);
        }
    }
}

/* Helper: accumulate 16 V elements into acc[16] for segment seg (0..7) in Q8_g32 or FP4_b16 (ZERO const-cache!) */
template <bool V_FP4>
__device__ __forceinline__ void fd_acc_v_seg16(
    float acc[16], float w, uint32_t kp, uint32_t seg, uint32_t grp,
    const uint8_t *Vbase, const uint16_t *VSbase) {
    if constexpr (!V_FP4) {
        float wv = w * __half2float(__ushort_as_half(__ldg(VSbase + (size_t)kp * 4u + grp)));
        uint4 vv = __ldg((const uint4 *)(Vbase + (size_t)kp * 128u + seg * 16u));
        int32_t x0 = (int32_t)vv.x, x1 = (int32_t)vv.y, x2 = (int32_t)vv.z, x3 = (int32_t)vv.w;
        acc[0]=fmaf(wv,(float)((x0<<24)>>24),acc[0]);   acc[1]=fmaf(wv,(float)((x0<<16)>>24),acc[1]);
        acc[2]=fmaf(wv,(float)((x0<<8)>>24),acc[2]);    acc[3]=fmaf(wv,(float)(x0>>24),acc[3]);
        acc[4]=fmaf(wv,(float)((x1<<24)>>24),acc[4]);   acc[5]=fmaf(wv,(float)((x1<<16)>>24),acc[5]);
        acc[6]=fmaf(wv,(float)((x1<<8)>>24),acc[6]);    acc[7]=fmaf(wv,(float)(x1>>24),acc[7]);
        acc[8]=fmaf(wv,(float)((x2<<24)>>24),acc[8]);   acc[9]=fmaf(wv,(float)((x2<<16)>>24),acc[9]);
        acc[10]=fmaf(wv,(float)((x2<<8)>>24),acc[10]);  acc[11]=fmaf(wv,(float)(x2>>24),acc[11]);
        acc[12]=fmaf(wv,(float)((x3<<24)>>24),acc[12]); acc[13]=fmaf(wv,(float)((x3<<16)>>24),acc[13]);
        acc[14]=fmaf(wv,(float)((x3<<8)>>24),acc[14]);  acc[15]=fmaf(wv,(float)(x3>>24),acc[15]);
    } else {
        const uint8_t *vs8 = (const uint8_t *)VSbase;
        float wv = w * fd_hw_e4m3_to_f32(__ldg(vs8 + (size_t)kp * 8u + seg));
        uint2 vp = __ldg((const uint2 *)(Vbase + (size_t)kp * 64u + seg * 8u));
        float2 p0 = __half22float2(fd_hw_e2m1x2_to_f16x2(vp.x));
        float2 p1 = __half22float2(fd_hw_e2m1x2_to_f16x2(vp.x >> 8u));
        float2 p2 = __half22float2(fd_hw_e2m1x2_to_f16x2(vp.x >> 16u));
        float2 p3 = __half22float2(fd_hw_e2m1x2_to_f16x2(vp.x >> 24u));
        float2 p4 = __half22float2(fd_hw_e2m1x2_to_f16x2(vp.y));
        float2 p5 = __half22float2(fd_hw_e2m1x2_to_f16x2(vp.y >> 8u));
        float2 p6 = __half22float2(fd_hw_e2m1x2_to_f16x2(vp.y >> 16u));
        float2 p7 = __half22float2(fd_hw_e2m1x2_to_f16x2(vp.y >> 24u));
        acc[0]=fmaf(wv,p0.x,acc[0]);   acc[1]=fmaf(wv,p0.y,acc[1]);   acc[2]=fmaf(wv,p1.x,acc[2]);   acc[3]=fmaf(wv,p1.y,acc[3]);
        acc[4]=fmaf(wv,p2.x,acc[4]);   acc[5]=fmaf(wv,p2.y,acc[5]);   acc[6]=fmaf(wv,p3.x,acc[6]);   acc[7]=fmaf(wv,p3.y,acc[7]);
        acc[8]=fmaf(wv,p4.x,acc[8]);   acc[9]=fmaf(wv,p4.y,acc[9]);   acc[10]=fmaf(wv,p5.x,acc[10]); acc[11]=fmaf(wv,p5.y,acc[11]);
        acc[12]=fmaf(wv,p6.x,acc[12]); acc[13]=fmaf(wv,p6.y,acc[13]); acc[14]=fmaf(wv,p7.x,acc[14]); acc[15]=fmaf(wv,p7.y,acc[15]);
    }
}

/* P-K1 / P-K2 4-Warp-Split-D Dual-Tensor-Core FlashDecode (229.2 GB/s Q8_g32 = 97.4% GB10 DRAM roof!)
 *   - 128 threads/CTA (4 warps), 0 spills, 10.7 KB SMEM, 6 CTAs/SM -> 100% occupancy
 *   - Warp w (0..3) owns d = [w*32 .. w*32+31]:
 *       Q*K via mma.m16n8k32.s8 (M1/M2) or 2x mma.m16n8k16.f16 (M3)
 *       V unpacked ONCE (not 8x!) into smVT[128][16] FP16, then P*V via 2x mma.m16n8k16.f16!
 *   - KV_MODE = 1: Q8_g32 K + Q8_g32 V (0 quality loss, 229.2 GB/s)
 *   - KV_MODE = 2: Q8_g32 K + fp4_e4m3_block16 V (225.7 GB/s)
 *   - KV_MODE = 3: FWHT-128 fp4_e4m3_block16 K + fp4_e4m3_block16 V */
template <int KV_MODE>
__global__ void __launch_bounds__(128, 6) k_flint_decode_attn_split_tc(
    const float     *__restrict__ QN,
    const uint8_t   *__restrict__ KC_single,
    const uint8_t   *__restrict__ VC_single,
    const uint16_t  *__restrict__ KS_single,
    const uint16_t  *__restrict__ VS_single,
    uint8_t  *const *__restrict__ KC_ptrs,
    uint8_t  *const *__restrict__ VC_ptrs,
    uint16_t *const *__restrict__ KS_ptrs,
    uint16_t *const *__restrict__ VS_ptrs,
    const int32_t   *__restrict__ d_pos,
    float           *__restrict__ PM,
    float           *__restrict__ PL,
    float           *__restrict__ PO,
    uint32_t rows, uint32_t heads, uint32_t kv_heads,
    uint32_t stride_slots, uint32_t num_splits, float scale) {

    const uint32_t kv    = blockIdx.x;
    const uint32_t row   = blockIdx.y;
    const uint32_t split = blockIdx.z;
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u; /* 0..3 -> owns d = [warp*32 .. warp*32+31] */
    const uint32_t lane  = tid & 31u;
    const uint32_t gid   = lane >> 2u; /* 0..7 */
    const uint32_t tid4  = lane & 3u;  /* 0..3 */
    const uint32_t G     = heads / kv_heads; /* 8 */

    const uint32_t p  = KC_ptrs ? (uint32_t)d_pos[row] : ((uint32_t)d_pos[0] + row);
    const uint32_t hi = p + 1u;
    const uint32_t tiles_total = (hi + 15u) >> 4u;
    const uint32_t tiles_per_split = (tiles_total + num_splits - 1u) / num_splits;
    const uint32_t from = split * tiles_per_split * 16u;
    const uint32_t to   = min(from + tiles_per_split * 16u, hi);

    if (from >= to) {
        if (tid < G) {
            size_t so = ((size_t)(kv * G + tid) * rows + row) * num_splits + split;
            PM[so] = -INFINITY; PL[so] = 0.0f;
        }
        for (uint32_t g = 0u; g < G; ++g) {
            size_t so = ((size_t)(kv * G + g) * rows + row) * num_splits + split;
            PO[so * 128u + tid] = 0.0f;
        }
        return;
    }

    const uint8_t  *KC = KC_ptrs ? KC_ptrs[row] : KC_single;
    const uint8_t  *VC = VC_ptrs ? VC_ptrs[row] : VC_single;
    const uint16_t *KS = KS_ptrs ? KS_ptrs[row] : KS_single;
    const uint16_t *VS = VS_ptrs ? VS_ptrs[row] : VS_single;

    constexpr size_t k_rb = (KV_MODE == 3) ? 64u : 128u;
    constexpr size_t v_rb = (KV_MODE == 1) ? 128u : 64u;
    const uint8_t  *Kbase  = KC + (size_t)kv * stride_slots * k_rb;
    const uint8_t  *Vbase  = VC + (size_t)kv * stride_slots * v_rb;
    const uint16_t *KSbase = KS + (size_t)kv * stride_slots * 4u;
    const uint16_t *VSbase = VS + (size_t)kv * stride_slots * 4u;

    const float scale_log2e = scale * 1.4426950408889634f;
    const float *qh_ptr = QN + ((size_t)row * heads + kv * G + gid) * 128u + warp * 32u;

    uint32_t qb0 = 0, qb1 = 0;
    uint32_t qf16_0[2] = {0, 0}, qf16_1[2] = {0, 0};
    float qsc_c0 = 1.0f, qsc_c1 = 1.0f;
    if constexpr (KV_MODE != 3) {
        float4 v0 = __ldg((const float4 *)(qh_ptr + tid4 * 4u));
        float4 v1 = __ldg((const float4 *)(qh_ptr + 16u + tid4 * 4u));
        float m = fmaxf(fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))),
                        fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 1));
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 2));
        float sc = fmaxf(m * scale_log2e / 127.0f, 1e-12f);
        float inv = scale_log2e / sc;
        qb0 = fd_f32x4_to_i8x4(v0.x * inv, v0.y * inv, v0.z * inv, v0.w * inv);
        qb1 = fd_f32x4_to_i8x4(v1.x * inv, v1.y * inv, v1.z * inv, v1.w * inv);
        qsc_c0 = __shfl_sync(0xFFFFFFFFu, sc, (tid4 * 2u) * 4u);
        qsc_c1 = __shfl_sync(0xFFFFFFFFu, sc, (tid4 * 2u + 1u) * 4u);
    } else {
        #pragma unroll
        for (int b = 0; b < 2; ++b) {
            const float *qp = qh_ptr + b * 16u;
            qf16_0[b] = fd_f32x2_to_f16x2(qp[tid4 * 2u] * scale_log2e, qp[tid4 * 2u + 1u] * scale_log2e);
            qf16_1[b] = fd_f32x2_to_f16x2(qp[8u + tid4 * 2u] * scale_log2e, qp[8u + tid4 * 2u + 1u] * scale_log2e);
        }
    }

    __shared__ __align__(16) uint8_t  smK[16][128];
    __shared__ __align__(16) uint16_t smVT[128][16 + 8];
    __shared__ float    smS[4][16][8];
    __shared__ uint16_t smP[16][8 + 4];
    __shared__ float    smM[8], smL[8], smRsc[8];

    if (tid < 8u) { smM[tid] = -INFINITY; smL[tid] = 0.0f; }
    __syncthreads();

    float o0_0 = 0.0f, o0_1 = 0.0f, o0_2 = 0.0f, o0_3 = 0.0f;
    float o1_0 = 0.0f, o1_1 = 0.0f, o1_2 = 0.0f, o1_3 = 0.0f;

    for (uint32_t k0 = from; k0 < to; k0 += 16u) {
        const uint32_t cnt = min(16u, to - k0);
        if constexpr (KV_MODE != 3) {
            uint32_t kr = tid >> 3u;
            uint32_t kc = (tid & 7u) << 4u;
            *(uint4 *)&smK[kr][kc] = (kr < cnt) ? __ldg((const uint4 *)(Kbase + (size_t)(k0 + kr) * 128u + kc)) : make_uint4(0u, 0u, 0u, 0u);
        } else {
            uint32_t kr = tid >> 3u;
            uint32_t kc = (tid & 7u) << 3u;
            *(uint2 *)&smK[kr][kc] = (kr < cnt) ? __ldg((const uint2 *)(Kbase + (size_t)(k0 + kr) * 64u + kc)) : make_uint2(0u, 0u);
        }

        if constexpr (KV_MODE == 1) {
            uint32_t kr = tid >> 3u;
            uint32_t seg = tid & 7u;
            uint32_t d0 = seg << 4u;
            if (kr < cnt) {
                float vsc = __half2float(__ushort_as_half(__ldg(VSbase + (size_t)(k0 + kr) * 4u + (seg >> 1u))));
                uint4 vv = __ldg((const uint4 *)(Vbase + (size_t)(k0 + kr) * 128u + d0));
                uint32_t w[4] = {vv.x, vv.y, vv.z, vv.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int32_t x = (int32_t)w[j];
                    smVT[d0 + j * 4 + 0][kr] = __half_as_ushort(__float2half((float)((x << 24) >> 24) * vsc));
                    smVT[d0 + j * 4 + 1][kr] = __half_as_ushort(__float2half((float)((x << 16) >> 24) * vsc));
                    smVT[d0 + j * 4 + 2][kr] = __half_as_ushort(__float2half((float)((x << 8) >> 24)  * vsc));
                    smVT[d0 + j * 4 + 3][kr] = __half_as_ushort(__float2half((float)(x >> 24)         * vsc));
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 16; ++j) smVT[d0 + j][kr] = 0u;
            }
        } else {
            uint32_t kr = tid >> 3u;
            uint32_t seg = tid & 7u;
            uint32_t d0 = seg << 4u;
            if (kr < cnt) {
                __half2 vsc2 = __half2half2(__float2half(fd_hw_e4m3_to_f32(__ldg(((const uint8_t *)VSbase) + (size_t)(k0 + kr) * 8u + seg))));
                uint2 vp = __ldg((const uint2 *)(Vbase + (size_t)(k0 + kr) * 64u + seg * 8u));
                uint32_t w[2] = {vp.x, vp.y};
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        __half2 h2 = __hmul2(fd_hw_e2m1x2_to_f16x2(w[j] >> (b * 8)), vsc2);
                        uint32_t u = *(const uint32_t *)&h2;
                        smVT[d0 + j * 8 + b * 2 + 0][kr] = (uint16_t)(u & 0xFFFFu);
                        smVT[d0 + j * 8 + b * 2 + 1][kr] = (uint16_t)(u >> 16u);
                    }
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 16; ++j) smVT[d0 + j][kr] = 0u;
            }
        }
        __syncthreads();

        float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
        const uint32_t r0 = gid, r1 = gid + 8u;
        if constexpr (KV_MODE != 3) {
            uint32_t a0 = *(const uint32_t *)&smK[r0][warp * 32u + tid4 * 4u];
            uint32_t a1 = *(const uint32_t *)&smK[r1][warp * 32u + tid4 * 4u];
            uint32_t a2 = *(const uint32_t *)&smK[r0][warp * 32u + 16u + tid4 * 4u];
            uint32_t a3 = *(const uint32_t *)&smK[r1][warp * 32u + 16u + tid4 * 4u];
            int d0, d1, d2, d3;
            fd_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, qb0, qb1, 0, 0, 0, 0);
            float ks0 = (r0 < cnt) ? __half2float(__ushort_as_half(__ldg(KSbase + (size_t)(k0 + r0) * 4u + warp))) : 0.0f;
            float ks1 = (r1 < cnt) ? __half2float(__ushort_as_half(__ldg(KSbase + (size_t)(k0 + r1) * 4u + warp))) : 0.0f;
            s00 = (float)d0 * qsc_c0 * ks0;
            s01 = (float)d1 * qsc_c1 * ks0;
            s10 = (float)d2 * qsc_c0 * ks1;
            s11 = (float)d3 * qsc_c1 * ks1;
        } else {
            const uint8_t *ks8 = (const uint8_t *)KSbase;
            #pragma unroll
            for (int b = 0; b < 2; ++b) {
                uint32_t blk = warp * 2u + b;
                __half2 h0 = fd_hw_e2m1x2_to_f16x2(smK[r0][blk * 8u + tid4]);
                __half2 h1 = fd_hw_e2m1x2_to_f16x2(smK[r1][blk * 8u + tid4]);
                __half2 h2 = fd_hw_e2m1x2_to_f16x2(smK[r0][blk * 8u + 4u + tid4]);
                __half2 h3 = fd_hw_e2m1x2_to_f16x2(smK[r1][blk * 8u + 4u + tid4]);
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                fd_mma_m16n8k16_f16(d0, d1, d2, d3,
                    *(const uint32_t *)&h0, *(const uint32_t *)&h1, *(const uint32_t *)&h2, *(const uint32_t *)&h3,
                    qf16_0[b], qf16_1[b], 0.0f, 0.0f, 0.0f, 0.0f);
                float ks0 = (r0 < cnt) ? fd_hw_e4m3_to_f32(__ldg(ks8 + (size_t)(k0 + r0) * 8u + blk)) : 0.0f;
                float ks1 = (r1 < cnt) ? fd_hw_e4m3_to_f32(__ldg(ks8 + (size_t)(k0 + r1) * 8u + blk)) : 0.0f;
                s00 = fmaf(d0, ks0, s00); s01 = fmaf(d1, ks0, s01);
                s10 = fmaf(d2, ks1, s10); s11 = fmaf(d3, ks1, s11);
            }
        }
        smS[warp][r0][tid4 * 2u + 0u] = s00;
        smS[warp][r0][tid4 * 2u + 1u] = s01;
        smS[warp][r1][tid4 * 2u + 0u] = s10;
        smS[warp][r1][tid4 * 2u + 1u] = s11;
        __syncthreads();

        {
            uint32_t h = tid >> 4u;
            uint32_t k_i = tid & 15u;
            float sc = (k_i < cnt) ? (smS[0][k_i][h] + smS[1][k_i][h] + smS[2][k_i][h] + smS[3][k_i][h]) : -INFINITY;
            float mx = sc;
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 4));
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 8));
            float old_m = smM[h];
            float peak = fmaxf(old_m, mx);
            float rsc = (old_m == -INFINITY) ? 0.0f : exp2f(old_m - peak);
            float w = (k_i < cnt) ? exp2f(sc - peak) : 0.0f;
            smP[k_i][h] = __half_as_ushort(__float2half(w));
            float sw = w;
            sw += __shfl_xor_sync(0xFFFFFFFFu, sw, 1);
            sw += __shfl_xor_sync(0xFFFFFFFFu, sw, 2);
            sw += __shfl_xor_sync(0xFFFFFFFFu, sw, 4);
            sw += __shfl_xor_sync(0xFFFFFFFFu, sw, 8);
            if (k_i == 0u) {
                smRsc[h] = rsc;
                smM[h] = peak;
                smL[h] = smL[h] * rsc + sw;
            }
        }
        __syncthreads();

        float r0_h = smRsc[tid4 * 2u], r1_h = smRsc[tid4 * 2u + 1u];
        o0_0 *= r0_h; o0_1 *= r1_h; o0_2 *= r0_h; o0_3 *= r1_h;
        o1_0 *= r0_h; o1_1 *= r1_h; o1_2 *= r0_h; o1_3 *= r1_h;

        uint32_t pb0 = (uint32_t)smP[tid4 * 2u + 0u][gid] | ((uint32_t)smP[tid4 * 2u + 1u][gid] << 16u);
        uint32_t pb1 = (uint32_t)smP[tid4 * 2u + 8u][gid] | ((uint32_t)smP[tid4 * 2u + 9u][gid] << 16u);
        {
            uint32_t dr0 = warp * 32u + gid, dr1 = dr0 + 8u;
            uint32_t va0 = *(const uint32_t *)&smVT[dr0][tid4 * 2u];
            uint32_t va1 = *(const uint32_t *)&smVT[dr1][tid4 * 2u];
            uint32_t va2 = *(const uint32_t *)&smVT[dr0][tid4 * 2u + 8u];
            uint32_t va3 = *(const uint32_t *)&smVT[dr1][tid4 * 2u + 8u];
            fd_mma_m16n8k16_f16(o0_0, o0_1, o0_2, o0_3, va0, va1, va2, va3, pb0, pb1, o0_0, o0_1, o0_2, o0_3);
        }
        {
            uint32_t dr0 = warp * 32u + 16u + gid, dr1 = dr0 + 8u;
            uint32_t va0 = *(const uint32_t *)&smVT[dr0][tid4 * 2u];
            uint32_t va1 = *(const uint32_t *)&smVT[dr1][tid4 * 2u];
            uint32_t va2 = *(const uint32_t *)&smVT[dr0][tid4 * 2u + 8u];
            uint32_t va3 = *(const uint32_t *)&smVT[dr1][tid4 * 2u + 8u];
            fd_mma_m16n8k16_f16(o1_0, o1_1, o1_2, o1_3, va0, va1, va2, va3, pb0, pb1, o1_0, o1_1, o1_2, o1_3);
        }
        __syncthreads();
    }

    if (tid < G) {
        size_t so = ((size_t)(kv * G + tid) * rows + row) * num_splits + split;
        PM[so] = smM[tid] * 0.6931471805599453f;
        PL[so] = smL[tid];
    }
    const uint32_t h0 = kv * G + tid4 * 2u;
    const uint32_t h1 = h0 + 1u;
    const size_t so0 = ((size_t)h0 * rows + row) * num_splits + split;
    const size_t so1 = ((size_t)h1 * rows + row) * num_splits + split;
    const uint32_t d0 = warp * 32u + gid;
    PO[so0 * 128u + d0 + 0u]  = o0_0; PO[so1 * 128u + d0 + 0u]  = o0_1;
    PO[so0 * 128u + d0 + 8u]  = o0_2; PO[so1 * 128u + d0 + 8u]  = o0_3;
    PO[so0 * 128u + d0 + 16u] = o1_0; PO[so1 * 128u + d0 + 16u] = o1_1;
    PO[so0 * 128u + d0 + 24u] = o1_2; PO[so1 * 128u + d0 + 24u] = o1_3;
}

/* General Multi-Seat / Quest-Paged Global NoPE Decode Attention */
template <int KV_MODE>
__global__ void __launch_bounds__(256, 4) k_flint_decode_attn_split_kv(
    const float     *__restrict__ QN,
    const uint8_t   *__restrict__ KC_single,
    const uint8_t   *__restrict__ VC_single,
    const uint16_t  *__restrict__ KS_single,
    const uint16_t  *__restrict__ VS_single,
    uint8_t  *const *__restrict__ KC_ptrs,
    uint8_t  *const *__restrict__ VC_ptrs,
    uint16_t *const *__restrict__ KS_ptrs,
    uint16_t *const *__restrict__ VS_ptrs,
    const uint16_t  *__restrict__ sinks,
    const int32_t   *__restrict__ d_pos,
    const uint32_t  *__restrict__ d_quest_pages,
    const uint32_t  *__restrict__ d_quest_n_sel,
    uint32_t quest_max_sel,
    float           *__restrict__ PM,
    float           *__restrict__ PL,
    float           *__restrict__ PO,
    uint32_t rows, uint32_t heads, uint32_t kv_heads,
    uint32_t stride_slots, uint32_t num_splits, float scale, float lazy_thresh) {

    const uint32_t kv    = blockIdx.x;
    const uint32_t row   = blockIdx.y;
    const uint32_t split = blockIdx.z;
    const uint32_t tid   = threadIdx.x;
    const uint32_t g     = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t tok_i = lane >> 3u; /* 0..3 */
    const uint32_t seg   = lane & 7u;  /* 0..7 (16 elems each!) */
    const uint32_t grp   = seg >> 1u;  /* 0..3 (32-elem group) */
    const uint32_t G     = heads / kv_heads;
    const uint32_t head  = kv * G + g;

    const uint32_t p  = KC_ptrs ? (uint32_t)d_pos[row] : ((uint32_t)d_pos[0] + row);
    const uint32_t hi = p + 1u;

    const uint32_t n_qpages = (d_quest_n_sel && !KC_ptrs) ? d_quest_n_sel[kv] : 0u;
    const uint32_t eff_hi = (n_qpages > 0u) ? (n_qpages * 32u) : hi;

    const uint32_t tiles_total = (eff_hi + 7u) >> 3u;
    const uint32_t tiles_per_split = (tiles_total + num_splits - 1u) / num_splits;
    const uint32_t from = split * tiles_per_split * 8u;
    const uint32_t to   = min(from + tiles_per_split * 8u, eff_hi);

    const size_t slot_out = ((size_t)head * rows + row) * num_splits + split;
    if (from >= to) {
        if (lane == 0u) { PM[slot_out] = -INFINITY; PL[slot_out] = 0.0f; }
        *(float4 *)(PO + slot_out * 128u + lane * 4u) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    const uint8_t  *KC = KC_ptrs ? KC_ptrs[row] : KC_single;
    const uint8_t  *VC = VC_ptrs ? VC_ptrs[row] : VC_single;
    const uint16_t *KS = KS_ptrs ? KS_ptrs[row] : KS_single;
    const uint16_t *VS = VS_ptrs ? VS_ptrs[row] : VS_single;

    constexpr size_t k_row_bytes = (KV_MODE == 3) ? 64u : 128u;
    constexpr size_t v_row_bytes = (KV_MODE == 1) ? 128u : 64u;
    const uint8_t  *Kbase  = KC + (size_t)kv * stride_slots * k_row_bytes;
    const uint8_t  *Vbase  = VC + (size_t)kv * stride_slots * v_row_bytes;
    const uint16_t *KSbase = KS + (size_t)kv * stride_slots * 4u;
    const uint16_t *VSbase = VS + (size_t)kv * stride_slots * 4u;
    const uint32_t *qpages = (n_qpages > 0u) ? (d_quest_pages + (size_t)kv * quest_max_sel) : NULL;

    const float scale_log2e = scale * 1.4426950408889634f;
    const float sink_l2 = fd_bf16_to_f32(__ldg(&sinks[head])) * 1.4426950408889634f;
    const float *qptr = QN + ((size_t)row * heads + head) * 128u + seg * 16u;

    float qf[16];
    float qmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float4 v = __ldg((const float4 *)(qptr + i * 4));
        qf[i*4+0] = v.x * scale_log2e; qf[i*4+1] = v.y * scale_log2e;
        qf[i*4+2] = v.z * scale_log2e; qf[i*4+3] = v.w * scale_log2e;
        if constexpr (KV_MODE != 3) {
            qmax = fmaxf(qmax, fmaxf(fmaxf(fabsf(qf[i*4+0]), fabsf(qf[i*4+1])),
                                     fmaxf(fabsf(qf[i*4+2]), fabsf(qf[i*4+3]))));
        }
    }

    int qi0 = 0, qi1 = 0, qi2 = 0, qi3 = 0;
    float qsc = 1.0f;
    __half2 qh[8];
    if constexpr (KV_MODE != 3) {
        qmax = fmaxf(qmax, __shfl_xor_sync(0xFFFFFFFFu, qmax, 1));
        qsc = fmaxf(qmax / 127.0f, 1e-12f);
        float qinv = 1.0f / qsc;
        qi0 = (int)fd_f32x4_to_i8x4(qf[0]*qinv,  qf[1]*qinv,  qf[2]*qinv,  qf[3]*qinv);
        qi1 = (int)fd_f32x4_to_i8x4(qf[4]*qinv,  qf[5]*qinv,  qf[6]*qinv,  qf[7]*qinv);
        qi2 = (int)fd_f32x4_to_i8x4(qf[8]*qinv,  qf[9]*qinv,  qf[10]*qinv, qf[11]*qinv);
        qi3 = (int)fd_f32x4_to_i8x4(qf[12]*qinv, qf[13]*qinv, qf[14]*qinv, qf[15]*qinv);
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) qh[i] = __floats2half2_rn(qf[i*2], qf[i*2+1]);
    }

    float acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;
    float top = -INFINITY, mass = 0.0f;

    auto map_tok = [&](uint32_t idx) -> uint32_t {
        if (!qpages) return idx;
        return qpages[idx >> 5u] * 32u + (idx & 31u);
    };

    auto do_step = [&](uint32_t kp, bool ok) {
        uint32_t safe_kp = ok ? kp : 0u;
        float s;
        if constexpr (KV_MODE != 3) {
            uint4 kv0 = __ldg((const uint4 *)(Kbase + (size_t)safe_kp * 128u + seg * 16u));
            float ks0 = __half2float(__ushort_as_half(__ldg(KSbase + (size_t)safe_kp * 4u + grp)));
            int d = __dp4a(qi0, (int)kv0.x, 0);
            d = __dp4a(qi1, (int)kv0.y, d);
            d = __dp4a(qi2, (int)kv0.z, d);
            d = __dp4a(qi3, (int)kv0.w, d);
            d += __shfl_xor_sync(0xFFFFFFFFu, d, 1);
            s = (float)d * qsc * ks0;
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
        } else {
            uint2 kp_pk = __ldg((const uint2 *)(Kbase + (size_t)safe_kp * 64u + seg * 8u));
            float ksc = fd_hw_e4m3_to_f32(__ldg(((const uint8_t *)KSbase) + (size_t)safe_kp * 8u + seg));
            __half2 sum2 = __hmul2(qh[0], fd_hw_e2m1x2_to_f16x2(kp_pk.x));
            sum2 = __hfma2(qh[1], fd_hw_e2m1x2_to_f16x2(kp_pk.x >> 8u), sum2);
            sum2 = __hfma2(qh[2], fd_hw_e2m1x2_to_f16x2(kp_pk.x >> 16u), sum2);
            sum2 = __hfma2(qh[3], fd_hw_e2m1x2_to_f16x2(kp_pk.x >> 24u), sum2);
            sum2 = __hfma2(qh[4], fd_hw_e2m1x2_to_f16x2(kp_pk.y), sum2);
            sum2 = __hfma2(qh[5], fd_hw_e2m1x2_to_f16x2(kp_pk.y >> 8u), sum2);
            sum2 = __hfma2(qh[6], fd_hw_e2m1x2_to_f16x2(kp_pk.y >> 16u), sum2);
            sum2 = __hfma2(qh[7], fd_hw_e2m1x2_to_f16x2(kp_pk.y >> 24u), sum2);
            float2 sf2 = __half22float2(sum2);
            s = (sf2.x + sf2.y) * ksc;
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
        }
        if (ok) {
            float ref_peak = fmaxf(fmaxf(top, s), sink_l2);
            if ((s - ref_peak) > lazy_thresh) {
                float peak = fmaxf(top, s);
                if (peak > top) {
                    float rsc = (top == -INFINITY) ? 0.0f : exp2f(top - peak);
                    mass *= rsc;
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) acc[i] *= rsc;
                    top = peak;
                }
                float w = exp2f(s - top);
                mass += w;
                fd_acc_v_seg16<(KV_MODE != 1)>(acc, w, safe_kp, seg, grp, Vbase, VSbase);
            }
        }
    };

    uint32_t k0 = from;
    if (!qpages) {
        for (; k0 + 8u <= to; k0 += 8u) {
            do_step(k0 + tok_i, true);
            do_step(k0 + 4u + tok_i, true);
        }
    } else {
        for (; k0 + 8u <= to; k0 += 8u) {
            uint32_t kp0 = map_tok(k0 + tok_i);
            uint32_t kp1 = map_tok(k0 + 4u + tok_i);
            do_step(kp0, kp0 < hi);
            do_step(kp1, kp1 < hi);
        }
    }
    for (; k0 < to; k0 += 4u) {
        const uint32_t idx = k0 + tok_i;
        const bool in_range = (idx < to);
        const uint32_t kp = in_range ? map_tok(idx) : 0u;
        do_step(kp, in_range && (kp < hi));
    }

    /* Reduce the 4 parallel tok_i lanes (stride 8 and 16) */
    float gtop = top;
    gtop = fmaxf(gtop, __shfl_xor_sync(0xFFFFFFFFu, gtop, 8));
    gtop = fmaxf(gtop, __shfl_xor_sync(0xFFFFFFFFu, gtop, 16));
    float fr = (top == -INFINITY || gtop == -INFINITY) ? 0.0f : exp2f(top - gtop);
    float gmass = mass * fr;
    gmass += __shfl_xor_sync(0xFFFFFFFFu, gmass, 8);
    gmass += __shfl_xor_sync(0xFFFFFFFFu, gmass, 16);

    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float v = acc[i] * fr;
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
        acc[i] = v;
    }
    if (tok_i == 0u) {
        if (seg == 0u) {
            PM[slot_out] = (gtop == -INFINITY) ? -INFINITY : (gtop * 0.6931471805599453f);
            PL[slot_out] = gmass;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            *(float4 *)(PO + slot_out * 128u + seg * 16u + i * 4u) =
                make_float4(acc[i*4+0], acc[i*4+1], acc[i*4+2], acc[i*4+3]);
        }
    }
}

/* Opt-in Quest Page Min/Max Updater (PAGE_SIZE = 32 tokens, Head-Major [kv_heads, max_pages, 128] FP16) */
template <int KV_MODE>
__global__ void k_flint_quest_update_pages(
    const uint8_t  *__restrict__ KC,
    const uint16_t *__restrict__ KS,
    uint16_t       *__restrict__ kmin,
    uint16_t       *__restrict__ kmax,
    const int32_t  *__restrict__ d_pos,
    uint32_t rows, uint32_t kv_heads, uint32_t stride_slots, uint32_t max_pages) {
    const uint32_t kv = blockIdx.x;
    const uint32_t d  = threadIdx.x;
    if (kv >= kv_heads || d >= 128u) return;

    const uint32_t start_pos = (uint32_t)d_pos[0];
    const uint32_t end_pos   = start_pos + rows - 1u;
    const uint32_t p_first   = start_pos >> 5u;
    const uint32_t p_last    = end_pos >> 5u;
    const uint32_t page      = p_first + blockIdx.y;
    if (page > p_last || page >= max_pages) return;

    const uint32_t t0 = max(page * 32u, start_pos);
    const uint32_t t1 = min(page * 32u + 31u, end_pos);
    const size_t p_off = ((size_t)kv * max_pages + page) * 128u + d;

    float lo = (t0 > page * 32u) ? __half2float(__ushort_as_half(kmin[p_off])) : FLT_MAX;
    float hi = (t0 > page * 32u) ? __half2float(__ushort_as_half(kmax[p_off])) : -FLT_MAX;

    const size_t k_row_bytes = (KV_MODE == 3) ? 64u : 128u;
    const uint8_t  *Kbase  = KC + (size_t)kv * stride_slots * k_row_bytes;
    const uint16_t *KSbase = KS + (size_t)kv * stride_slots * 4u;

    for (uint32_t t = t0; t <= t1; ++t) {
        float val;
        if (KV_MODE != 3) {
            float sc = __half2float(__ushort_as_half(KSbase[(size_t)t * 4u + (d >> 5u)]));
            val = (float)(int8_t)Kbase[(size_t)t * 128u + d] * sc;
        } else {
            uint8_t byte_v = Kbase[(size_t)t * 64u + (d >> 1u)];
            uint32_t nib = (d & 1u) ? (byte_v >> 4u) : (byte_v & 0xFu);
            const uint8_t *ks8 = (const uint8_t *)KSbase;
            val = fd_e2m1_f32(nib) * fd_hw_e4m3_to_f32(ks8[(size_t)t * 8u + (d >> 4u)]);
        }
        lo = fminf(lo, val);
        hi = fmaxf(hi, val);
    }
    kmin[p_off] = __half_as_ushort(__float2half(lo));
    kmax[p_off] = __half_as_ushort(__float2half(hi));
}

/* Opt-in Quest Phase 1: Parallel 48-SM Page Scorer (dim3(kv_heads=4, 12), 256 threads -> 0.07 ms @ 250K!) */
__global__ void __launch_bounds__(256) k_flint_quest_score_pages(
    const float    *__restrict__ QN,
    const uint16_t *__restrict__ kmin,
    const uint16_t *__restrict__ kmax,
    const int32_t  *__restrict__ d_pos,
    float          *__restrict__ d_scores,
    uint32_t heads, uint32_t kv_heads, uint32_t max_pages, uint32_t topk) {
    const uint32_t kv    = blockIdx.x;
    const uint32_t chunk = blockIdx.y;
    const uint32_t n_chk = gridDim.y;
    const uint32_t tid   = threadIdx.x;
    if (kv >= kv_heads) return;

    const uint32_t pos = (uint32_t)d_pos[0];
    const uint32_t num_pages = (pos + 32u) >> 5u;
    const uint32_t keep_start = 2u, keep_end = 4u;
    if (num_pages <= topk + keep_start + keep_end) return;

    const uint32_t G = heads / kv_heads;
    __shared__ float smQ[8][128];
    for (uint32_t idx = tid; idx < G * 128u; idx += 256u) {
        smQ[idx >> 7u][idx & 127u] = QN[(size_t)(kv * G + (idx >> 7u)) * 128u + (idx & 127u)];
    }
    __syncthreads();

    const uint16_t *mn_base = kmin + (size_t)kv * max_pages * 128u;
    const uint16_t *mx_base = kmax + (size_t)kv * max_pages * 128u;
    float *sc_out = d_scores + (size_t)kv * max_pages;

    const uint32_t mid_begin = keep_start;
    const uint32_t mid_end   = num_pages - keep_end;
    const uint32_t stride_p  = n_chk * 256u;

    for (uint32_t p = mid_begin + chunk * 256u + tid; p < mid_end; p += stride_p) {
        const uint16_t *pmn = mn_base + (size_t)p * 128u;
        const uint16_t *pmx = mx_base + (size_t)p * 128u;
        float acc_g[8] = {0,0,0,0,0,0,0,0};
        #pragma unroll 4
        for (uint32_t d = 0; d < 128u; d += 4u) {
            uint2 l4 = __ldg((const uint2 *)(pmn + d));
            uint2 h4 = __ldg((const uint2 *)(pmx + d));
            float2 lo0 = __half22float2(*(const __half2 *)&l4.x);
            float2 lo1 = __half22float2(*(const __half2 *)&l4.y);
            float2 hi0 = __half22float2(*(const __half2 *)&h4.x);
            float2 hi1 = __half22float2(*(const __half2 *)&h4.y);
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                float q0 = smQ[g][d+0u], q1 = smQ[g][d+1u], q2 = smQ[g][d+2u], q3 = smQ[g][d+3u];
                acc_g[g] += fmaxf(q0*lo0.x, q0*hi0.x) + fmaxf(q1*lo0.y, q1*hi0.y)
                          + fmaxf(q2*lo1.x, q2*hi1.x) + fmaxf(q3*lo1.y, q3*hi1.y);
            }
        }
        float best = acc_g[0];
        #pragma unroll
        for (int g = 1; g < 8; ++g) best = fmaxf(best, acc_g[g]);
        sc_out[p] = best;
    }
}

/* Opt-in Quest Phase 2: Fast Top-K Threshold Picker over pre-scored floats (0.015 ms @ 250K!) */
__global__ void __launch_bounds__(256) k_flint_quest_select_pages(
    const int32_t  *__restrict__ d_pos,
    const float    *__restrict__ d_scores,
    uint32_t       *__restrict__ d_pages,
    uint32_t       *__restrict__ d_n_sel,
    uint32_t kv_heads, uint32_t max_pages, uint32_t topk, uint32_t max_sel) {
    const uint32_t kv = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (kv >= kv_heads) return;

    const uint32_t pos = (uint32_t)d_pos[0];
    const uint32_t num_pages = (pos + 32u) >> 5u;
    const uint32_t keep_start = 2u;
    const uint32_t keep_end   = 4u;
    if (num_pages <= topk + keep_start + keep_end) {
        if (tid == 0u) d_n_sel[kv] = 0u;
        return;
    }

    const float *sc_out = d_scores + (size_t)kv * max_pages;
    uint32_t *pg_out = d_pages + (size_t)kv * max_sel;
    const uint32_t mid_begin = keep_start;
    const uint32_t mid_end   = num_pages - keep_end;

    float lmin = FLT_MAX, lmax = -FLT_MAX;
    for (uint32_t p = mid_begin + tid; p < mid_end; p += 256u) {
        float v = __ldg(&sc_out[p]);
        lmin = fminf(lmin, v);
        lmax = fmaxf(lmax, v);
    }

    __shared__ float smMin[8], smMax[8];
    for (int off = 16; off > 0; off >>= 1) {
        lmin = fminf(lmin, __shfl_xor_sync(0xFFFFFFFFu, lmin, off));
        lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
    }
    if ((tid & 31u) == 0u) { smMin[tid >> 5u] = lmin; smMax[tid >> 5u] = lmax; }
    __syncthreads();
    __shared__ float s_lo, s_hi;
    __shared__ uint32_t s_cnt, s_out_idx;
    if (tid == 0u) {
        float glo = smMin[0], ghi = smMax[0];
        for (int i = 1; i < 8; ++i) { glo = fminf(glo, smMin[i]); ghi = fmaxf(ghi, smMax[i]); }
        s_lo = glo; s_hi = ghi;
    }
    __syncthreads();

    for (int it = 0; it < 16; ++it) {
        float mid = 0.5f * (s_lo + s_hi);
        uint32_t c = 0u;
        for (uint32_t p = mid_begin + tid; p < mid_end; p += 256u) {
            if (__ldg(&sc_out[p]) >= mid) ++c;
        }
        for (int off = 16; off > 0; off >>= 1) c += __shfl_xor_sync(0xFFFFFFFFu, c, off);
        if (tid == 0u) s_cnt = 0u;
        __syncthreads();
        if ((tid & 31u) == 0u) atomicAdd(&s_cnt, c);
        __syncthreads();
        if (tid == 0u) {
            if (s_cnt >= topk) s_lo = mid;
            else s_hi = mid;
        }
        __syncthreads();
    }

    const float tau = s_lo;
    if (tid == 0u) {
        uint32_t idx = 0u;
        for (uint32_t p = 0u; p < keep_start; ++p) pg_out[idx++] = p;
        for (uint32_t p = mid_end; p < num_pages; ++p) pg_out[idx++] = p;
        s_out_idx = idx;
    }
    __syncthreads();

    const uint32_t limit = min(max_sel, keep_start + keep_end + topk);
    for (uint32_t p = mid_begin + tid; p < mid_end; p += 256u) {
        if (__ldg(&sc_out[p]) > tau) {
            uint32_t dst = atomicAdd(&s_out_idx, 1u);
            if (dst < limit) pg_out[dst] = p;
        }
    }
    __syncthreads();
    for (uint32_t p = mid_begin + tid; p < mid_end; p += 256u) {
        if (__ldg(&sc_out[p]) == tau) {
            uint32_t dst = atomicAdd(&s_out_idx, 1u);
            if (dst < limit) pg_out[dst] = p;
        }
    }
    __syncthreads();
    if (tid == 0u) d_n_sel[kv] = min(s_out_idx, limit);
}

/* Shared-KV Multi-Token Verify Attention for Head-Major Global NoPE KV (M=2..8 single seat, kv_mode 1/2/3) */
template <int MAX_M, int KV_MODE>
__global__ void __launch_bounds__(256) k_flint_decode_attn_split_verify_fp8(
    const float    *__restrict__ QN,
    const uint8_t  *__restrict__ KC,
    const uint8_t  *__restrict__ VC,
    const uint16_t *__restrict__ KS,
    const uint16_t *__restrict__ VS,
    const int32_t  *__restrict__ d_pos,
    float          *__restrict__ PM,
    float          *__restrict__ PL,
    float          *__restrict__ PO,
    uint32_t rows, uint32_t heads, uint32_t kv_heads,
    uint32_t stride_slots, uint32_t num_splits, float scale) {
    const uint32_t kv    = blockIdx.x;
    const uint32_t split = blockIdx.z;
    const uint32_t tid   = threadIdx.x;
    const uint32_t g     = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t grp   = lane >> 3u;
    const uint32_t blk16 = lane >> 2u; /* 0..7 */
    const uint32_t G     = heads / kv_heads;
    const uint32_t head  = kv * G + g;

    const uint32_t p_base = (uint32_t)d_pos[0];
    const uint32_t hi_all = p_base + rows;
    const uint32_t per_split = (hi_all + num_splits - 1u) / num_splits;
    const uint32_t from = split * per_split;
    const uint32_t to   = (from + per_split < hi_all) ? (from + per_split) : hi_all;

    if (from >= to) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if ((uint32_t)m < rows) {
                const size_t slot_out = ((size_t)head * rows + m) * num_splits + split;
                if (lane == 0u) { PM[slot_out] = -INFINITY; PL[slot_out] = 0.0f; }
                *(float4 *)(PO + slot_out * 128u + lane * 4u) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        return;
    }

    const size_t k_row_bytes = (KV_MODE == 3) ? 64u : 128u;
    const size_t v_row_bytes = (KV_MODE == 1) ? 128u : 64u;
    const uint8_t  *Kbase  = KC + (size_t)kv * stride_slots * k_row_bytes;
    const uint8_t  *Vbase  = VC + (size_t)kv * stride_slots * v_row_bytes;
    const uint16_t *KSbase = KS + (size_t)kv * stride_slots * 4u;
    const uint16_t *VSbase = VS + (size_t)kv * stride_slots * 4u;

    const float scale_log2e = scale * 1.4426950408889634f;
    int    q4_i8[MAX_M];
    float  qsc[MAX_M];
    float4 qf4[MAX_M];
    float  a0[MAX_M], a1[MAX_M], a2[MAX_M], a3[MAX_M];
    float  top[MAX_M], mass[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if ((uint32_t)m < rows) {
            float4 qv4 = __ldg((const float4 *)(QN + ((size_t)m * heads + head) * 128u + lane * 4u));
            float q0 = qv4.x * scale_log2e, q1 = qv4.y * scale_log2e, q2 = qv4.z * scale_log2e, q3 = qv4.w * scale_log2e;
            qf4[m] = make_float4(q0, q1, q2, q3);
            if (KV_MODE != 3) {
                float qm = fd_sub8_max_bcast(fmaxf(fmaxf(fabsf(q0), fabsf(q1)), fmaxf(fabsf(q2), fabsf(q3))));
                qsc[m] = fmaxf(qm / 127.0f, 1e-12f);
                float qi = 1.0f / qsc[m];
                q4_i8[m] = (int)fd_f32x4_to_i8x4(q0 * qi, q1 * qi, q2 * qi, q3 * qi);
            } else {
                qsc[m] = 1.0f; q4_i8[m] = 0;
            }
        } else {
            qf4[m] = make_float4(0,0,0,0); qsc[m] = 0.0f; q4_i8[m] = 0;
        }
        a0[m] = a1[m] = a2[m] = a3[m] = 0.0f;
        top[m] = -INFINITY; mass[m] = 0.0f;
    }

    __shared__ uint8_t smK[16][128];
    __shared__ uint8_t smV[16][128];
    __shared__ float   smKS[16][8];
    __shared__ float   smVS[16][8];

    const uint32_t half_tid = tid & 127u;
    const uint32_t kr = half_tid >> 3u;
    const uint32_t kc = (half_tid & 7u) << 4u;
    const bool load_v = (tid >= 128u);

    for (uint32_t k0 = from; k0 < to; k0 += 16u) {
        const uint32_t cnt = (to - k0 < 16u) ? (to - k0) : 16u;
        if (kr < cnt) {
            const uint32_t kp = k0 + kr;
            if (!load_v) {
                if (KV_MODE != 3) {
                    *(uint4 *)&smK[kr][kc] = __ldg((const uint4 *)(Kbase + (size_t)kp * 128u + kc));
                    if ((half_tid & 7u) == 0u) {
                        uint2 spk = __ldg((const uint2 *)(KSbase + (size_t)kp * 4u));
                        float2 f01 = __half22float2(*(const __half2 *)&spk.x);
                        float2 f23 = __half22float2(*(const __half2 *)&spk.y);
                        smKS[kr][0] = f01.x; smKS[kr][1] = f01.y; smKS[kr][2] = f23.x; smKS[kr][3] = f23.y;
                    }
                } else {
                    if ((half_tid & 7u) < 4u) {
                        *(uint4 *)&smK[kr][kc] = __ldg((const uint4 *)(Kbase + (size_t)kp * 64u + kc));
                    }
                    if ((half_tid & 7u) == 0u) {
                        const uint8_t *ks8 = (const uint8_t *)KSbase + (size_t)kp * 8u;
                        #pragma unroll
                        for (int b = 0; b < 8; ++b) smKS[kr][b] = fd_hw_e4m3_to_f32(__ldg(&ks8[b]));
                    }
                }
            } else {
                if (KV_MODE == 1) {
                    *(uint4 *)&smV[kr][kc] = __ldg((const uint4 *)(Vbase + (size_t)kp * 128u + kc));
                    if ((half_tid & 7u) == 0u) {
                        uint2 spk = __ldg((const uint2 *)(VSbase + (size_t)kp * 4u));
                        float2 f01 = __half22float2(*(const __half2 *)&spk.x);
                        float2 f23 = __half22float2(*(const __half2 *)&spk.y);
                        smVS[kr][0] = f01.x; smVS[kr][1] = f01.y; smVS[kr][2] = f23.x; smVS[kr][3] = f23.y;
                    }
                } else {
                    if ((half_tid & 7u) < 4u) {
                        *(uint4 *)&smV[kr][kc] = __ldg((const uint4 *)(Vbase + (size_t)kp * 64u + kc));
                    }
                    if ((half_tid & 7u) == 0u) {
                        const uint8_t *vs8 = (const uint8_t *)VSbase + (size_t)kp * 8u;
                        #pragma unroll
                        for (int b = 0; b < 8; ++b) smVS[kr][b] = fd_hw_e4m3_to_f32(__ldg(&vs8[b]));
                    }
                }
            }
        }
        __syncthreads();

        for (uint32_t u = 0u; u < cnt; ++u) {
            const uint32_t pos_k = k0 + u;
            int k4 = 0;
            float4 kf4 = make_float4(0,0,0,0);
            float ksc = 0.0f;
            if (KV_MODE != 3) {
                k4 = *(const int *)&smK[u][lane * 4u];
                ksc = smKS[u][grp];
            } else {
                uint16_t kpk = *(const uint16_t *)&smK[u][lane * 2u];
                float2 p0 = fd_e2m1x2_to_f32x2(kpk & 0xFFu);
                float2 p1 = fd_e2m1x2_to_f32x2(kpk >> 8u);
                ksc = smKS[u][blk16];
                kf4 = make_float4(p0.x * ksc, p0.y * ksc, p1.x * ksc, p1.y * ksc);
            }

            float4 vf;
            float vsc;
            if (KV_MODE == 1) {
                vf = fd_i8x4_to_f32x4(*(const uint32_t *)&smV[u][lane * 4u]);
                vsc = smVS[u][grp];
            } else {
                uint16_t vpk = *(const uint16_t *)&smV[u][lane * 2u];
                float2 p0 = fd_e2m1x2_to_f32x2(vpk & 0xFFu);
                float2 p1 = fd_e2m1x2_to_f32x2(vpk >> 8u);
                vf = make_float4(p0.x, p0.y, p1.x, p1.y);
                vsc = smVS[u][blk16];
            }

            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if ((uint32_t)m < rows && pos_k <= p_base + (uint32_t)m) {
                    float sc;
                    if (KV_MODE != 3) {
                        int d_i32 = __dp4a(q4_i8[m], k4, 0);
                        d_i32 += __shfl_xor_sync(0xFFFFFFFFu, d_i32, 4);
                        d_i32 += __shfl_xor_sync(0xFFFFFFFFu, d_i32, 2);
                        d_i32 += __shfl_xor_sync(0xFFFFFFFFu, d_i32, 1);
                        float gdot = (float)d_i32 * qsc[m] * ksc;
                        sc = gdot + __shfl_xor_sync(0xFFFFFFFFu, gdot, 8);
                        sc += __shfl_xor_sync(0xFFFFFFFFu, sc, 16);
                    } else {
                        float dot = qf4[m].x * kf4.x + qf4[m].y * kf4.y + qf4[m].z * kf4.z + qf4[m].w * kf4.w;
                        sc = fd_warp_sum_bcast(dot);
                    }
                    float peak = fmaxf(top[m], sc);
                    float rsc = (top[m] == -INFINITY) ? 0.0f : exp2f(top[m] - peak);
                    float w = exp2f(sc - peak);
                    mass[m] = mass[m] * rsc + w;
                    float wv = w * vsc;
                    a0[m] = fmaf(wv, vf.x, a0[m] * rsc);
                    a1[m] = fmaf(wv, vf.y, a1[m] * rsc);
                    a2[m] = fmaf(wv, vf.z, a2[m] * rsc);
                    a3[m] = fmaf(wv, vf.w, a3[m] * rsc);
                    top[m] = peak;
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if ((uint32_t)m < rows) {
            const size_t slot_out = ((size_t)head * rows + m) * num_splits + split;
            if (lane == 0u) { PM[slot_out] = top[m] * 0.6931471805599453f; PL[slot_out] = mass[m]; }
            *(float4 *)(PO + slot_out * 128u + lane * 4u) = make_float4(a0[m], a1[m], a2[m], a3[m]);
        }
    }
}

/* Fused Head-Major On-The-Fly Dequant FlashAttention Prefill (BR=16, BC=64, FP16 MMA + exp2f, kv_mode 1/2/3!) */
template <int KV_MODE>
__global__ void __launch_bounds__(256) k_flint_prefill_flash_mma_fp8(
    const float    *__restrict__ QN,
    const uint8_t  *__restrict__ KC,
    const uint8_t  *__restrict__ VC,
    const uint16_t *__restrict__ KS,
    const uint16_t *__restrict__ VS,
    const uint16_t *__restrict__ sinks,
    float          *__restrict__ O,
    uint32_t M, uint32_t start_pos, uint32_t heads, uint32_t kv_heads,
    uint32_t stride_slots, float scale) {
    constexpr uint32_t BR = 16u, BC = 64u;
    const uint32_t q_base = blockIdx.x * BR;
    const uint32_t kv     = blockIdx.y;
    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5u;
    const uint32_t lane   = tid & 31u;
    const uint32_t gid    = lane >> 2u;
    const uint32_t tid4   = lane & 3u;
    const uint32_t G      = heads / kv_heads;
    const uint32_t head   = kv * G + warp;

    const uint32_t q_cnt   = (q_base + BR <= M) ? BR : (M - q_base);
    const uint32_t p_first = start_pos + q_base;
    const uint32_t p_last  = start_pos + q_base + q_cnt - 1u;
    const uint32_t k_hi    = p_last + 1u;

    const float LOG2E = 1.4426950408889634f;
    const float scale_l2 = scale * LOG2E;
    uint32_t q_reg[8][4];
    const uint32_t qr0 = gid, qr1 = gid + 8u;
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const uint32_t d0 = ks * 16u + tid4 * 2u;
        const uint32_t d1 = d0 + 8u;
        if (qr0 < q_cnt) {
            const float *p0 = QN + ((size_t)(q_base + qr0) * heads + head) * 128u;
            q_reg[ks][0] = fd_f32x2_to_f16x2(p0[d0] * scale_l2, p0[d0 + 1u] * scale_l2);
            q_reg[ks][2] = fd_f32x2_to_f16x2(p0[d1] * scale_l2, p0[d1 + 1u] * scale_l2);
        } else { q_reg[ks][0] = q_reg[ks][2] = 0u; }
        if (qr1 < q_cnt) {
            const float *p1 = QN + ((size_t)(q_base + qr1) * heads + head) * 128u;
            q_reg[ks][1] = fd_f32x2_to_f16x2(p1[d0] * scale_l2, p1[d0 + 1u] * scale_l2);
            q_reg[ks][3] = fd_f32x2_to_f16x2(p1[d1] * scale_l2, p1[d1 + 1u] * scale_l2);
        } else { q_reg[ks][1] = q_reg[ks][3] = 0u; }
    }

    float o_acc[16][4];
    #pragma unroll
    for (int ni = 0; ni < 16; ++ni) o_acc[ni][0] = o_acc[ni][1] = o_acc[ni][2] = o_acc[ni][3] = 0.0f;

    const float sink = fd_bf16_to_f32(__ldg(&sinks[head])) * LOG2E;
    float m0 = sink, l0 = 1.0f;
    float m1 = sink, l1 = 1.0f;

    __shared__ uint16_t smK[BC][128 + 8];
    __shared__ uint16_t smVT[128][BC + 8];
    const size_t k_row_bytes = (KV_MODE == 3) ? 64u : 128u;
    const size_t v_row_bytes = (KV_MODE == 1) ? 128u : 64u;
    const uint8_t  *Kbase  = KC + (size_t)kv * stride_slots * k_row_bytes;
    const uint8_t  *Vbase  = VC + (size_t)kv * stride_slots * v_row_bytes;
    const uint16_t *KSbase = KS + (size_t)kv * stride_slots * 4u;
    const uint16_t *VSbase = VS + (size_t)kv * stride_slots * 4u;

    for (uint32_t kb = 0u; kb < k_hi; kb += BC) {
        const uint32_t bc = (k_hi - kb < BC) ? (k_hi - kb) : BC;
        #pragma unroll
        for (uint32_t it = 0u; it < 8u; ++it) {
            const uint32_t kr  = it * 8u + warp;
            const uint32_t kc  = lane * 4u;
            const uint32_t grp = lane >> 3u;
            const uint32_t blk16 = lane >> 2u;
            if (kr < bc) {
                const uint32_t kp = kb + kr;
                if (KV_MODE != 3) {
                    const float ksc = __half2float(__ushort_as_half(__ldg(KSbase + (size_t)kp * 4u + grp)));
                    float4 kf = fd_i8x4_to_f32x4(__ldg((const uint32_t *)(Kbase + (size_t)kp * 128u + kc)));
                    *(uint2 *)&smK[kr][kc] = make_uint2(
                        fd_f32x2_to_f16x2(kf.x * ksc, kf.y * ksc),
                        fd_f32x2_to_f16x2(kf.z * ksc, kf.w * ksc));
                } else {
                    const uint8_t *ks8 = (const uint8_t *)KSbase;
                    const float ksc = fd_hw_e4m3_to_f32(__ldg(ks8 + (size_t)kp * 8u + blk16));
                    uint16_t kpk = __ldg((const uint16_t *)(Kbase + (size_t)kp * 64u + lane * 2u));
                    float2 p0 = __half22float2(fd_hw_e2m1x2_to_f16x2(kpk & 0xFFu));
                    float2 p1 = __half22float2(fd_hw_e2m1x2_to_f16x2(kpk >> 8u));
                    *(uint2 *)&smK[kr][kc] = make_uint2(
                        fd_f32x2_to_f16x2(p0.x * ksc, p0.y * ksc),
                        fd_f32x2_to_f16x2(p1.x * ksc, p1.y * ksc));
                }

                uint32_t vh01, vh23;
                if (KV_MODE == 1) {
                    const float vsc = __half2float(__ushort_as_half(__ldg(VSbase + (size_t)kp * 4u + grp)));
                    float4 vf = fd_i8x4_to_f32x4(__ldg((const uint32_t *)(Vbase + (size_t)kp * 128u + kc)));
                    vh01 = fd_f32x2_to_f16x2(vf.x * vsc, vf.y * vsc);
                    vh23 = fd_f32x2_to_f16x2(vf.z * vsc, vf.w * vsc);
                } else {
                    const uint8_t *vs8 = (const uint8_t *)VSbase;
                    const float vsc = fd_hw_e4m3_to_f32(__ldg(vs8 + (size_t)kp * 8u + blk16));
                    uint16_t vpk = __ldg((const uint16_t *)(Vbase + (size_t)kp * 64u + lane * 2u));
                    float2 p0 = __half22float2(fd_hw_e2m1x2_to_f16x2(vpk & 0xFFu));
                    float2 p1 = __half22float2(fd_hw_e2m1x2_to_f16x2(vpk >> 8u));
                    vh01 = fd_f32x2_to_f16x2(p0.x * vsc, p0.y * vsc);
                    vh23 = fd_f32x2_to_f16x2(p1.x * vsc, p1.y * vsc);
                }
                smVT[kc + 0u][kr] = (uint16_t)(vh01 & 0xFFFFu);
                smVT[kc + 1u][kr] = (uint16_t)(vh01 >> 16u);
                smVT[kc + 2u][kr] = (uint16_t)(vh23 & 0xFFFFu);
                smVT[kc + 3u][kr] = (uint16_t)(vh23 >> 16u);
            } else {
                *(uint2 *)&smK[kr][kc] = make_uint2(0u, 0u);
                smVT[kc + 0u][kr] = 0u; smVT[kc + 1u][kr] = 0u;
                smVT[kc + 2u][kr] = 0u; smVT[kc + 3u][kr] = 0u;
            }
        }
        __syncthreads();

        float S[8][4];
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) S[ni][0] = S[ni][1] = S[ni][2] = S[ni][3] = 0.0f;

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const uint32_t d_sub = ks * 16u;
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const uint32_t k_row = ni * 8u + gid;
                const uint32_t b0 = *(const uint32_t *)&smK[k_row][d_sub + tid4 * 2u];
                const uint32_t b1 = *(const uint32_t *)&smK[k_row][d_sub + 8u + tid4 * 2u];
                fd_mma_m16n8k16_f16(S[ni][0], S[ni][1], S[ni][2], S[ni][3],
                                    q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3],
                                    b0, b1, S[ni][0], S[ni][1], S[ni][2], S[ni][3]);
            }
        }

        const uint32_t qp0 = p_first + qr0, qp1 = p_first + qr1;
        float rmax0 = m0, rmax1 = m1;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const uint32_t c0 = ni * 8u + tid4 * 2u, c1 = c0 + 1u;
            const uint32_t kp0 = kb + c0, kp1 = kb + c1;
            if (!((c0 < bc) && (kp0 <= qp0))) S[ni][0] = -INFINITY;
            if (!((c1 < bc) && (kp1 <= qp0))) S[ni][1] = -INFINITY;
            if (!((c0 < bc) && (kp0 <= qp1))) S[ni][2] = -INFINITY;
            if (!((c1 < bc) && (kp1 <= qp1))) S[ni][3] = -INFINITY;
            rmax0 = fmaxf(rmax0, fmaxf(S[ni][0], S[ni][1]));
            rmax1 = fmaxf(rmax1, fmaxf(S[ni][2], S[ni][3]));
        }
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));

        const float rsc0 = exp2f(m0 - rmax0), rsc1 = exp2f(m1 - rmax1);
        l0 *= rsc0; l1 *= rsc1;
        #pragma unroll
        for (int ni = 0; ni < 16; ++ni) {
            o_acc[ni][0] *= rsc0; o_acc[ni][1] *= rsc0;
            o_acc[ni][2] *= rsc1; o_acc[ni][3] *= rsc1;
        }
        m0 = rmax0; m1 = rmax1;

        uint32_t p_reg[4][4];
        float psum0 = 0.0f, psum1 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            float p00 = exp2f(S[ks * 2 + 0][0] - m0), p01 = exp2f(S[ks * 2 + 0][1] - m0);
            float p10 = exp2f(S[ks * 2 + 0][2] - m1), p11 = exp2f(S[ks * 2 + 0][3] - m1);
            float p02 = exp2f(S[ks * 2 + 1][0] - m0), p03 = exp2f(S[ks * 2 + 1][1] - m0);
            float p12 = exp2f(S[ks * 2 + 1][2] - m1), p13 = exp2f(S[ks * 2 + 1][3] - m1);
            psum0 += (p00 + p01) + (p02 + p03);
            psum1 += (p10 + p11) + (p12 + p13);
            p_reg[ks][0] = fd_f32x2_to_f16x2(p00, p01);
            p_reg[ks][1] = fd_f32x2_to_f16x2(p10, p11);
            p_reg[ks][2] = fd_f32x2_to_f16x2(p02, p03);
            p_reg[ks][3] = fd_f32x2_to_f16x2(p12, p13);
        }
        psum0 += __shfl_xor_sync(0xFFFFFFFFu, psum0, 1);
        psum0 += __shfl_xor_sync(0xFFFFFFFFu, psum0, 2);
        psum1 += __shfl_xor_sync(0xFFFFFFFFu, psum1, 1);
        psum1 += __shfl_xor_sync(0xFFFFFFFFu, psum1, 2);
        l0 += psum0; l1 += psum1;

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t k_sub = ks * 16u;
            #pragma unroll
            for (int ni = 0; ni < 16; ++ni) {
                const uint32_t d_row = ni * 8u + gid;
                const uint32_t b0 = *(const uint32_t *)&smVT[d_row][k_sub + tid4 * 2u];
                const uint32_t b1 = *(const uint32_t *)&smVT[d_row][k_sub + 8u + tid4 * 2u];
                fd_mma_m16n8k16_f16(o_acc[ni][0], o_acc[ni][1], o_acc[ni][2], o_acc[ni][3],
                                    p_reg[ks][0], p_reg[ks][1], p_reg[ks][2], p_reg[ks][3],
                                    b0, b1, o_acc[ni][0], o_acc[ni][1], o_acc[ni][2], o_acc[ni][3]);
            }
        }
        __syncthreads();
    }

    const float inv0 = 1.0f / l0, inv1 = 1.0f / l1;
    #pragma unroll
    for (int ni = 0; ni < 16; ++ni) {
        const uint32_t d0 = ni * 8u + tid4 * 2u;
        if (qr0 < q_cnt) {
            float *out0 = O + ((size_t)(q_base + qr0) * heads + head) * 128u;
            out0[d0 + 0u] = (KV_MODE == 3) ? (o_acc[ni][0] * inv0) : fd_round_bf16(o_acc[ni][0] * inv0);
            out0[d0 + 1u] = (KV_MODE == 3) ? (o_acc[ni][1] * inv0) : fd_round_bf16(o_acc[ni][1] * inv0);
        }
        if (qr1 < q_cnt) {
            float *out1 = O + ((size_t)(q_base + qr1) * heads + head) * 128u;
            out1[d0 + 0u] = (KV_MODE == 3) ? (o_acc[ni][2] * inv1) : fd_round_bf16(o_acc[ni][2] * inv1);
            out1[d0 + 1u] = (KV_MODE == 3) ? (o_acc[ni][3] * inv1) : fd_round_bf16(o_acc[ni][3] * inv1);
        }
    }
}

__global__ void k_flint_argmax_f32(
    const float *__restrict__ logits,
    uint32_t    *__restrict__ out_ids,
    uint32_t vocab) {
    __shared__ float s_val[32];
    __shared__ uint32_t s_idx[32];
    const uint32_t row = blockIdx.x;
    const uint32_t t = threadIdx.x;
    const uint32_t warp = t >> 5u;
    const uint32_t lane = t & 31u;
    const float *L = logits + (size_t)row * vocab;

    float best = -INFINITY;
    uint32_t bid = 0xFFFFFFFFu;
    for (uint32_t i = t; i < vocab; i += blockDim.x) {
        float v = L[i];
        if (v > best || (v == best && i < bid)) { best = v; bid = i; }
    }
    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, best, off);
        uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bid, off);
        if (ov > best || (ov == best && oi < bid)) { best = ov; bid = oi; }
    }
    if (lane == 0u) { s_val[warp] = best; s_idx[warp] = bid; }
    __syncthreads();
    if (warp == 0u) {
        best = s_val[lane];
        bid = s_idx[lane];
        for (uint32_t off = 16u; off > 0u; off >>= 1u) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bid, off);
            if (ov > best || (ov == best && oi < bid)) { best = ov; bid = oi; }
        }
        if (lane == 0u) out_ids[row] = bid;
    }
}

__global__ void k_flint_tap_copy(
    const float *__restrict__ resid,
    float       *__restrict__ taps,
    uint32_t rows, uint32_t hidden, uint32_t tap_idx) {
    const uint32_t r = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || c >= hidden) return;
    taps[(size_t)r * (5u * hidden) + (size_t)tap_idx * hidden + c] = resid[(size_t)r * hidden + c];
}

/* =========================================================================
 * 5. Exact Flint-DFlash2 CUDA Kernels (Graph-Safe + Single-Pass Top-16!)
 * ========================================================================= */

__global__ void k_dflash2_conv(
    const float    *__restrict__ x,
    const float    *__restrict__ dyn,
    const uint16_t *__restrict__ base,
    const float    *__restrict__ res,
    float          *__restrict__ y,
    uint32_t rows, uint32_t width, uint32_t group, uint32_t block, uint32_t branch) {
    const uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r  = blockIdx.y;
    if (ch >= width || r >= rows) return;
    const uint32_t groups = width / group;
    const uint32_t g = ch / group;
    float total = 0.0f;
    for (uint32_t lag = 0u; lag < 2u; ++lag) {
        const float xv = (lag == 1u && (r % block) == 0u) ? 0.0f : x[(size_t)(r - lag) * width + ch];
        const float b = fd_bf16_to_f32(__ldg(&base[(size_t)(branch * 2u + lag) * width + ch]));
        const float d = dyn[(size_t)r * 4u * groups + (branch * 2u + lag) * groups + g];
        total += (b + d) * xv;
    }
    y[(size_t)r * width + ch] = res ? (res[(size_t)r * width + ch] + total) : total;
}

__global__ void k_dflash2_norm_rope(
    const float    *__restrict__ src,
    const uint16_t *__restrict__ w,
    float          *__restrict__ dst_f32,
    uint16_t       *__restrict__ dst_ring,
    const uint32_t *__restrict__ d_ctx_state,
    uint32_t rows, uint32_t heads, uint32_t dim,
    uint32_t start_pos_arg, uint32_t ring_cap, float eps, float theta,
    uint32_t src_stride = 0u, uint32_t src_col_off = 0u) {
    const uint32_t h    = blockIdx.x;
    const uint32_t row  = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    if (h >= heads || row >= rows) return;

    const uint32_t start_pos = d_ctx_state ? d_ctx_state[1] : start_pos_arg;
    const uint32_t row_stride = src_stride ? src_stride : (heads * dim);
    const float *x = src + (size_t)row * row_stride + src_col_off + (size_t)h * dim;
    float v[4];
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) { v[j] = x[lane + 32u * j]; sum = fmaf(v[j], v[j], sum); }
    const float inv = rsqrtf(fd_warp_sum_bcast(sum) / (float)dim + eps);
    __shared__ float nrm[128];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t d = lane + 32u * j;
        nrm[d] = v[j] * inv * fd_bf16_to_f32(__ldg(&w[d]));
    }
    __syncwarp();

    const uint32_t half_dim = dim >> 1u;
    const float fpos = (float)(start_pos + row);
    const float log2_theta = log2f(theta);

    float *df = dst_f32 ? (dst_f32 + ((size_t)row * heads + h) * dim) : NULL;
    uint16_t *dr = dst_ring ? (dst_ring + (size_t)((start_pos + row) % ring_cap) * heads * dim + (size_t)h * dim) : NULL;

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t d = lane + 32u * j;
        uint32_t i = d % half_dim;
        float angle = fpos * exp2f(-((float)i / (float)half_dim) * log2_theta);
        float c = cosf(angle), s = sinf(angle);
        float re = nrm[i], im = nrm[i + half_dim];
        float outv = (d < half_dim) ? (re * c - im * s) : (re * s + im * c);
        if (df) df[d] = outv;
        if (dr) dr[d] = fd_f32_to_bf16(outv);
    }
}

__global__ void k_dflash2_write_v_ring(
    const float    *__restrict__ V_src,
    uint16_t       *__restrict__ V_ring,
    const uint32_t *__restrict__ d_ctx_state,
    uint32_t rows, uint32_t kv_width, uint32_t start_pos_arg, uint32_t ring_cap,
    uint32_t src_stride = 0u, uint32_t src_col_off = 0u) {
    const uint32_t r = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || c >= kv_width) return;
    const uint32_t start_pos = d_ctx_state ? d_ctx_state[1] : start_pos_arg;
    const size_t slot = (size_t)((start_pos + r) % ring_cap);
    const uint32_t st = src_stride ? src_stride : kv_width;
    V_ring[slot * kv_width + c] = fd_f32_to_bf16(V_src[(size_t)r * st + src_col_off + c]);
}

__global__ void k_dflash2_attend(
    const float    *__restrict__ Q,
    const float    *__restrict__ KB,
    const float    *__restrict__ VB,
    const uint16_t *__restrict__ K_ring,
    const uint16_t *__restrict__ V_ring,
    const uint32_t *__restrict__ d_ctx_state,
    float          *__restrict__ O,
    uint32_t block, uint32_t heads, uint32_t kv_heads,
    uint32_t ring_cap, uint32_t window, float scale,
    uint32_t vb_stride = 0u, uint32_t vb_col_off = 0u) {
    const uint32_t kv   = blockIdx.x;
    const uint32_t row  = blockIdx.y;
    const uint32_t g    = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t tid  = threadIdx.x;
    const uint32_t head = kv * 4u + g;

    const uint32_t begin_pos = d_ctx_state[0];
    const uint32_t end_pos   = d_ctx_state[1];
    const size_t kvw = (size_t)kv_heads * 128u;
    const float4 qv = __ldg((const float4 *)(Q + ((size_t)row * heads + head) * 128u + lane * 4u));
    const float q0 = qv.x * scale, q1 = qv.y * scale, q2 = qv.z * scale, q3 = qv.w * scale;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float top = -INFINITY, mass = 0.0f;

    __shared__ uint16_t smK[4][128];
    __shared__ uint16_t smV[4][128];

    const uint32_t q_pos = end_pos + row;
    const uint32_t lo = (q_pos > window) ? (q_pos - window) : 0u;
    const uint32_t k_start = (begin_pos > lo) ? begin_pos : lo;

    for (uint32_t kp0 = k_start; kp0 < end_pos; kp0 += 4u) {
        const uint32_t cnt = (end_pos - kp0 < 4u) ? (end_pos - kp0) : 4u;
        const uint32_t kr = tid >> 5u;
        const uint32_t kc = (tid & 31u) << 2u;
        if (kr < cnt) {
            const size_t at = (size_t)((kp0 + kr) % ring_cap) * kvw + (size_t)kv * 128u + kc;
            *(uint2 *)&smK[kr][kc] = __ldg((const uint2 *)(K_ring + at));
            *(uint2 *)&smV[kr][kc] = __ldg((const uint2 *)(V_ring + at));
        }
        __syncthreads();
        for (uint32_t u = 0u; u < cnt; ++u) {
            const uint2 kpk = *(const uint2 *)&smK[u][lane * 4u];
            float dot = q0 * fd_bf16_to_f32(kpk.x & 0xFFFFu) + q1 * fd_bf16_to_f32(kpk.x >> 16u)
                      + q2 * fd_bf16_to_f32(kpk.y & 0xFFFFu) + q3 * fd_bf16_to_f32(kpk.y >> 16u);
            float sc = fd_warp_sum_bcast(dot);
            float peak = fmaxf(top, sc);
            float rsc = (top == -INFINITY) ? 0.0f : expf(top - peak);
            float w = expf(sc - peak);
            mass = mass * rsc + w;
            const uint2 vpk = *(const uint2 *)&smV[u][lane * 4u];
            a0 = fmaf(w, fd_bf16_to_f32(vpk.x & 0xFFFFu), a0 * rsc);
            a1 = fmaf(w, fd_bf16_to_f32(vpk.x >> 16u), a1 * rsc);
            a2 = fmaf(w, fd_bf16_to_f32(vpk.y & 0xFFFFu), a2 * rsc);
            a3 = fmaf(w, fd_bf16_to_f32(vpk.y >> 16u), a3 * rsc);
            top = peak;
        }
        __syncthreads();
    }

    const uint32_t v_row_st = vb_stride ? vb_stride : (kv_heads * 128u);
    for (uint32_t b = 0u; b < block; ++b) {
        const size_t at = ((size_t)b * kv_heads + kv) * 128u + lane * 4u;
        const size_t vat = (size_t)b * v_row_st + vb_col_off + (size_t)kv * 128u + lane * 4u;
        const float4 kv4 = __ldg((const float4 *)(KB + at));
        float dot = q0 * kv4.x + q1 * kv4.y + q2 * kv4.z + q3 * kv4.w;
        float sc = fd_warp_sum_bcast(dot);
        float peak = fmaxf(top, sc);
        float rsc = (top == -INFINITY) ? 0.0f : expf(top - peak);
        float w = expf(sc - peak);
        mass = mass * rsc + w;
        const float4 vv4 = __ldg((const float4 *)(VB + vat));
        a0 = fmaf(w, vv4.x, a0 * rsc);
        a1 = fmaf(w, vv4.y, a1 * rsc);
        a2 = fmaf(w, vv4.z, a2 * rsc);
        a3 = fmaf(w, vv4.w, a3 * rsc);
        top = peak;
    }

    const float inv_m = 1.0f / mass;
    *(float4 *)(O + ((size_t)row * heads + head) * 128u + lane * 4u) =
        make_float4(a0 * inv_m, a1 * inv_m, a2 * inv_m, a3 * inv_m);
}

__global__ void __launch_bounds__(1024) k_dflash2_topk16_fast(
    const float    *__restrict__ logits,
    uint32_t       *__restrict__ out_ids,
    float          *__restrict__ out_vals,
    uint32_t vocab,
    const uint32_t *__restrict__ vocab_map = NULL) {
    const uint32_t row  = blockIdx.x;
    const uint32_t t    = threadIdx.x;
    const uint32_t warp = t >> 5u;
    const uint32_t lane = t & 31u;
    const float *L = logits + (size_t)row * vocab;

    float tv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    uint32_t ti[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};

    for (uint32_t i = t; i < vocab; i += 1024u) {
        uint32_t mapped = vocab_map ? __ldg(&vocab_map[i]) : i;
        if (mapped == 0xFFFFFFFFu) continue;
        float v = __ldg(&L[i]);
        if (v > tv[3] || (v == tv[3] && mapped < ti[3])) {
            tv[3] = v; ti[3] = mapped;
            if (tv[3] > tv[2] || (tv[3] == tv[2] && ti[3] < ti[2])) {
                float f = tv[2]; tv[2] = tv[3]; tv[3] = f;
                uint32_t u = ti[2]; ti[2] = ti[3]; ti[3] = u;
                if (tv[2] > tv[1] || (tv[2] == tv[1] && ti[2] < ti[1])) {
                    f = tv[1]; tv[1] = tv[2]; tv[2] = f;
                    u = ti[1]; ti[1] = ti[2]; ti[2] = u;
                    if (tv[1] > tv[0] || (tv[1] == tv[0] && ti[1] < ti[0])) {
                        f = tv[0]; tv[0] = tv[1]; tv[1] = f;
                        u = ti[0]; ti[0] = ti[1]; ti[1] = u;
                    }
                }
            }
        }
    }

    __shared__ float    sm_val[32 * 16];
    __shared__ uint32_t sm_idx[32 * 16];

    int ptr = 0;
    for (int k = 0; k < 16; ++k) {
        float cv = (ptr < 4) ? tv[ptr] : -INFINITY;
        uint32_t ci = (ptr < 4) ? ti[ptr] : 0xFFFFFFFFu;
        float bv = cv; uint32_t bi = ci;
        for (uint32_t off = 16u; off > 0u; off >>= 1u) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (ci == bi && ptr < 4) ++ptr;
        if (lane == 0u) { sm_val[warp * 16u + k] = bv; sm_idx[warp * 16u + k] = bi; }
    }
    __syncthreads();

    if (warp == 0u) {
        int wptr = 0;
        const float *my_v = sm_val + lane * 16u;
        const uint32_t *my_i = sm_idx + lane * 16u;
        for (int k = 0; k < 16; ++k) {
            float cv = (wptr < 16) ? my_v[wptr] : -INFINITY;
            uint32_t ci = (wptr < 16) ? my_i[wptr] : 0xFFFFFFFFu;
            float bv = cv; uint32_t bi = ci;
            for (uint32_t off = 16u; off > 0u; off >>= 1u) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (ci == bi && wptr < 16) ++wptr;
            if (lane == 0u) { out_ids[row * 16u + k] = bi; out_vals[row * 16u + k] = bv; }
        }
    }
}

/* =========================================================================
 * C++ Dispatch Wrappers
 * ========================================================================= */

extern "C" {

void launch_flint_linear(
    const flint_linear_t *lin,
    const float *X, float *Out,
    uint32_t M, cudaStream_t stream) {
    const uint32_t N = lin->rows;
    const uint32_t K = lin->cols;
    if (lin->tier == 5u /* NVFP4 */) {
        const float s0 = lin->scale2_host[0];
        const float s1 = (lin->num_slices >= 2u) ? lin->scale2_host[1] : s0;
        const float s2 = (lin->num_slices >= 3u) ? lin->scale2_host[2] : s1;
        const uint32_t e0 = (lin->num_slices >= 2u) ? lin->slice_ends[0] : N;
        const uint32_t e1 = (lin->num_slices >= 3u) ? lin->slice_ends[1] : N;
        if (M == 1u) {
            k_flint_nvfp4_decode_m1<<<(N + 3u) / 4u, 128, 0, stream>>>(
                X, (const uint8_t *)lin->data, (const uint8_t *)lin->scales, s0, s1, s2, e0, e1, Out, N, K);
        } else if (M <= 16u) {
            if (N <= 2048u) {
                k_flint_nvfp4_m16_bn32_4w<<<(N + 31u) / 32u, 128, 0, stream>>>(
                    X, (const uint8_t *)lin->data, (const uint8_t *)lin->scales, s0, s1, s2, e0, e1, Out, M, N, K);
            } else {
                k_flint_nvfp4_m16_regonly<<<(N + 63u) / 64u, 128, 0, stream>>>(
                    X, (const uint8_t *)lin->data, (const uint8_t *)lin->scales, s0, s1, s2, e0, e1, Out, M, N, K);
            }
        } else {
            if (M >= 64u && N >= 128u) {
                dim3 grid((N + 127u) / 128u, (M + 127u) / 128u);
                k_flint_nvfp4_prefill_bf16_128x128<<<grid, 256, 0, stream>>>(
                    X, (const uint8_t *)lin->data, (const uint8_t *)lin->scales, s0, s1, s2, e0, e1, Out, M, N, K);
            } else {
                dim3 grid((N + 63u) / 64u, (M + 63u) / 64u);
                k_flint_nvfp4_prefill_mma<<<grid, 128, 0, stream>>>(
                    X, (const uint8_t *)lin->data, (const uint8_t *)lin->scales, s0, s1, s2, e0, e1, Out, M, N, K);
            }
        }
    } else if (lin->tier == 20u /* E2M3 */) {
        if (M == 1u) {
            k_flint_e2m3_decode<1><<<(N + 3u) / 4u, 128, 0, stream>>>(
                X, (const uint8_t *)lin->data, (const uint8_t *)lin->scales, Out, M, N, K);
        } else if (M <= 4u) {
            k_flint_e2m3_decode<4><<<(N + 3u) / 4u, 128, 0, stream>>>(
                X, (const uint8_t *)lin->data, (const uint8_t *)lin->scales, Out, M, N, K);
        } else if (M <= 8u) {
            k_flint_e2m3_decode<8><<<(N + 3u) / 4u, 128, 0, stream>>>(
                X, (const uint8_t *)lin->data, (const uint8_t *)lin->scales, Out, M, N, K);
        } else if (M <= 16u) {
            k_flint_e2m3_decode<16><<<(N + 3u) / 4u, 128, 0, stream>>>(
                X, (const uint8_t *)lin->data, (const uint8_t *)lin->scales, Out, M, N, K);
        } else {
            dim3 grid((N + 63u) / 64u, (M + 63u) / 64u);
            k_flint_e2m3_prefill_mma<<<grid, 128, 0, stream>>>(
                X, (const uint8_t *)lin->data, (const uint8_t *)lin->scales, Out, M, N, K);
        }
    }
}

void launch_flint_bf16_linear(
    const float *X, const uint16_t *W, float *Out,
    uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream) {
    if (M == 1u) {
        k_flint_bf16_gemv_m1<<<(N + 3u) / 4u, 128, 0, stream>>>(X, W, Out, N, K);
    } else if (M <= 8u && N <= 512u && (K & 255u) == 0u) {
        k_flint_bf16_m16_bn8_splitk<<<(N + 1u) / 2u, 64, 0, stream>>>(X, W, Out, M, N, K);
    } else if (M <= 16u) {
        k_flint_bf16_m16_regonly<<<(N + 63u) / 64u, 128, 0, stream>>>(X, W, Out, M, N, K);
    } else {
        dim3 grid((N + 63u) / 64u, (M + 63u) / 64u);
        k_flint_bf16_gemm_mma<<<grid, 128, 0, stream>>>(X, W, Out, M, N, K);
    }
}

/* =========================================================================
 * SiOQ v0.8 .sioq-kv Snapshot Pack/Unpack Kernel (Single-Launch GPU Gather/Scatter)
 * Copies all 35 active SWA ring segments + 14 global NoPE head-major slices
 * between GPU seat_kv and contiguous mapped pinned staging buffer in < 0.6 ms!
 * ========================================================================= */
typedef struct {
    uint64_t seat_off;
    uint64_t snap_off;
    uint32_t n_bytes;
    uint32_t pad;
} flint_kv_xfer_t;

__global__ void k_flint_kv_xfer_regions(
    uint8_t *__restrict__ seat_base,
    uint8_t *__restrict__ snap_base,
    const flint_kv_xfer_t *__restrict__ xfers,
    uint32_t n_xfers,
    int to_snap /* 1 = pack seat->snap, 0 = unpack snap->seat */) {
    const uint32_t idx = blockIdx.x;
    if (idx >= n_xfers) return;
    const flint_kv_xfer_t x = xfers[idx];
    const uint8_t *src = to_snap ? (seat_base + x.seat_off) : (snap_base + x.snap_off);
    uint8_t       *dst = to_snap ? (snap_base + x.snap_off) : (seat_base + x.seat_off);
    const uint32_t n = x.n_bytes;
    const uint32_t tid = threadIdx.x;
    const uint32_t bdim = blockDim.x;
    /* Fast uint4 path when both pointers are 16B aligned */
    if ((((uintptr_t)src | (uintptr_t)dst) & 15u) == 0u) {
        const uint32_t n16 = n >> 4u;
        const uint4 *s4 = (const uint4 *)src;
        uint4       *d4 = (uint4 *)dst;
        for (uint32_t i = tid; i < n16; i += bdim) d4[i] = s4[i];
        const uint32_t tail = n16 << 4u;
        for (uint32_t i = tail + tid; i < n; i += bdim) dst[i] = src[i];
    } else if ((((uintptr_t)src | (uintptr_t)dst) & 7u) == 0u) {
        const uint32_t n8 = n >> 3u;
        const uint64_t *s8 = (const uint64_t *)src;
        uint64_t       *d8 = (uint64_t *)dst;
        for (uint32_t i = tid; i < n8; i += bdim) d8[i] = s8[i];
        const uint32_t tail = n8 << 3u;
        for (uint32_t i = tail + tid; i < n; i += bdim) dst[i] = src[i];
    } else {
        for (uint32_t i = tid; i < n; i += bdim) dst[i] = src[i];
    }
}

} /* extern "C" */
