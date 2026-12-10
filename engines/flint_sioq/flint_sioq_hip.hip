/* =========================================================================
 * Native Flint 1.1 + Flint-DFlash2 ROCm/HIP Engine (AMD gfx1151 Strix Halo)
 * Backed by SiOQ v0.7 zero-copy mmap weight format (layout_abi = 4)
 * ========================================================================= */

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "sioq_format.h"
#include "sioq_gfx115x.h"
#include "flint_sioq_common.h"

#include "flint_hip_kernels.hip"

/* =========================================================================
 * SiOQ v0.8.0 Hadamard Direct-to-INT8 Kernels (FWHT-128 + HINT8 + HINT4_U4)
 *   - Native RDNA 3.5 v_dot4_i32_iu8 (decode/verify) & v_wmma_i32_16x16x16_iu8_w32
 *   - 0-ULP bit-exact parity between M=1 decode and M=2..8 DFlash2 verify
 *   - Zero FP16 weight detour, zero affine bias terms (bi * sum_x)
 * ========================================================================= */

#define FLINT_HINT_DEFAULT_SEED 0x510C000800000001ULL

static __device__ __forceinline__ int32_t hd_sdot4(uint32_t a4, uint32_t b4, int32_t acc) {
    return __builtin_amdgcn_sudot4(true, (int)a4, true, (int)b4, acc, false);
}

/* Unnormalized in-register Wave32 128-point FWHT (4 elements/lane: 4*lane + 0..3) */
static __device__ __forceinline__ void hd_wave_fwht128_unnorm(
    float &v0, float &v1, float &v2, float &v3, uint32_t lane) {
    float a0 = v0 + v1, a1 = v0 - v1;
    float a2 = v2 + v3, a3 = v2 - v3;
    float b0 = a0 + a2, b2 = a0 - a2;
    float b1 = a1 + a3, b3 = a1 - a3;
    #pragma unroll
    for (int d = 1; d <= 16; d <<= 1) {
        float o0 = __shfl_xor(b0, d, 32);
        float o1 = __shfl_xor(b1, d, 32);
        float o2 = __shfl_xor(b2, d, 32);
        float o3 = __shfl_xor(b3, d, 32);
        bool hi = ((lane & (uint32_t)d) != 0u);
        b0 = hi ? (o0 - b0) : (b0 + o0);
        b1 = hi ? (o1 - b1) : (b1 + o1);
        b2 = hi ? (o2 - b2) : (b2 + o2);
        b3 = hi ? (o3 - b3) : (b3 + o3);
    }
    v0 = b0; v1 = b1; v2 = b2; v3 = b3;
}

/* Online Activation FWHT-128 + Per-128 Symmetric INT8 Quantization (zero LDS, zero barriers!) */
__global__ void __launch_bounds__(128) k_flint_hip_fwht128_quant_i8(
    const float *__restrict__ X,
    const float *__restrict__ signs,
    int8_t      *__restrict__ X_i8,
    float       *__restrict__ X_sc,
    uint32_t M, uint32_t K) {
    const uint32_t n_blk = K >> 7u;
    const uint32_t blk   = blockIdx.x * 4u + (threadIdx.x >> 5u);
    const uint32_t row   = blockIdx.y;
    const uint32_t lane  = threadIdx.x & 31u;
    if (row >= M || blk >= n_blk) return;

    const uint32_t k0 = (blk << 7u) + (lane << 2u);
    const float4 xv = *(const float4 *)(X + (size_t)row * K + k0);
    const float4 sg = *(const float4 *)(signs + k0);
    float v0 = xv.x * sg.x, v1 = xv.y * sg.y, v2 = xv.z * sg.z, v3 = xv.w * sg.w;

    hd_wave_fwht128_unnorm(v0, v1, v2, v3, lane);

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));

    const float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    if (lane == 0u) {
        /* Fold 1/sqrt(128) normalization into per-128 activation scale */
        X_sc[(size_t)row * n_blk + blk] = amax * (1.0f / (127.0f * 11.313708498984761f));
    }
    *(uint32_t *)(X_i8 + (size_t)row * K + k0) = hd_quant_f4_to_i8x4(make_float4(v0, v1, v2, v3), inv_sc);
}

/* Gather already-rotated INT8 activations & per-128 scales for MoE prefill (4x less DRAM than FP32!) */
__global__ void __launch_bounds__(256) k_flint_hip_gather_i8_rot(
    const int8_t  *__restrict__ X_i8,
    const float   *__restrict__ X_sc,
    const int32_t *__restrict__ order,
    int8_t        *__restrict__ XS_i8,
    float         *__restrict__ XS_sc,
    uint32_t slots, uint32_t K, uint32_t topk) {
    const uint32_t s_row = blockIdx.y;
    const uint32_t tid   = blockIdx.x * 256u + threadIdx.x;
    const uint32_t k_u4  = K >> 4u;
    const uint32_t n_blk = K >> 7u;
    if (s_row >= slots) return;
    const uint32_t src_tok = (uint32_t)order[s_row] / topk;
    if (tid < k_u4) {
        ((uint4 *)(XS_i8 + (size_t)s_row * K))[tid] = ((const uint4 *)(X_i8 + (size_t)src_tok * K))[tid];
    }
    if (tid < n_blk) {
        XS_sc[(size_t)s_row * n_blk + tid] = X_sc[(size_t)src_tok * n_blk + tid];
    }
}

/* Requantize HINT8 target lm_head -> unrotated Q4_g64 draft lm_head (runs once in ~3ms at dflash_init) */
__global__ void __launch_bounds__(32) k_flint_hip_requant_hint8_to_q4_g64(
    const int8_t   *__restrict__ W_i8,
    const uint16_t *__restrict__ W_sc_f16,
    const float    *__restrict__ signs,
    uint8_t        *__restrict__ out_codes,
    uint32_t       *__restrict__ out_sb,
    uint32_t N, uint32_t K) {
    const uint32_t row   = blockIdx.x;
    const uint32_t blk   = blockIdx.y;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t n_blk = K >> 7u;
    if (row >= N || blk >= n_blk) return;

    const uint32_t k0 = (blk << 7u) + (lane << 2u);
    const int8_t *wp = W_i8 + (size_t)row * K + k0;
    const float wsc = hd_f16_to_f32(W_sc_f16[(size_t)row * n_blk + blk]);
    float v0 = (float)wp[0] * wsc;
    float v1 = (float)wp[1] * wsc;
    float v2 = (float)wp[2] * wsc;
    float v3 = (float)wp[3] * wsc;

    hd_wave_fwht128_unnorm(v0, v1, v2, v3, lane);
    const float4 sg = *(const float4 *)(signs + k0);
    const float inv_s = 0.08838834764831845f;
    v0 *= inv_s * sg.x;
    v1 *= inv_s * sg.y;
    v2 *= inv_s * sg.z;
    v3 *= inv_s * sg.w;

    /* 2 groups of 64: lanes 0..15 = group 2*blk, lanes 16..31 = group 2*blk+1 */
    float vmin = fminf(fminf(v0, v1), fminf(v2, v3));
    float vmax = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
    vmin = fminf(vmin, __shfl_xor(vmin, 8, 32));
    vmin = fminf(vmin, __shfl_xor(vmin, 4, 32));
    vmin = fminf(vmin, __shfl_xor(vmin, 2, 32));
    vmin = fminf(vmin, __shfl_xor(vmin, 1, 32));
    vmax = fmaxf(vmax, __shfl_xor(vmax, 8, 32));
    vmax = fmaxf(vmax, __shfl_xor(vmax, 4, 32));
    vmax = fmaxf(vmax, __shfl_xor(vmax, 2, 32));
    vmax = fmaxf(vmax, __shfl_xor(vmax, 1, 32));

    uint16_t bi16 = hd_f32_to_f16_u16(fmaxf(-65504.0f, fminf(65504.0f, vmin)));
    float bi = hd_f16_to_f32(bi16);
    float span = fmaxf(vmax - bi, 0.0f);
    uint16_t sc16 = hd_f32_to_f16_u16(fminf(65504.0f, span * (1.0f / 15.0f)));
    float sc = hd_f16_to_f32(sc16);
    float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

    int q0 = max(0, min(15, __float2int_rn((v0 - bi) * inv_sc)));
    int q1 = max(0, min(15, __float2int_rn((v1 - bi) * inv_sc)));
    int q2 = max(0, min(15, __float2int_rn((v2 - bi) * inv_sc)));
    int q3 = max(0, min(15, __float2int_rn((v3 - bi) * inv_sc)));

    uint8_t *cdst = out_codes + (size_t)row * (K >> 1u) + (k0 >> 1u);
    cdst[0] = (uint8_t)(q0 | (q1 << 4));
    cdst[1] = (uint8_t)(q2 | (q3 << 4));
    if ((lane & 15u) == 0u) {
        const uint32_t grp = (blk << 1u) + (lane >> 4u);
        out_sb[(size_t)row * (K >> 6u) + grp] = (uint32_t)sc16 | ((uint32_t)bi16 << 16u);
    }
}

/* ---- HINT8 Decode (M=1 2-row prefetched & M=2..8, 0-ULP bit-exact!) ---- */

__global__ void __launch_bounds__(128) k_flint_hip_hint8_decode_m1_2row(
    const int8_t   *__restrict__ X_i8,
    const float    *__restrict__ X_sc,
    const int8_t   *__restrict__ W_i8,
    const uint16_t *__restrict__ W_sc_f16,
    float          *__restrict__ Out,
    uint32_t N, uint32_t K) {
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n0   = (blockIdx.x * 4u + wave) * 2u;
    if (n0 >= N) return;
    const uint32_t n1   = n0 + 1u;
    const bool has1     = (n1 < N);

    const uint32_t sub    = lane & 7u;  /* 0..7 -> 16 bytes (uint4) */
    const uint32_t b_lane = lane >> 3u; /* 0..3 -> 4 blocks of 128 per step */
    const uint32_t n_blk  = K >> 7u;
    const uint4    *w0_u4 = (const uint4 *)(W_i8 + (size_t)n0 * K);
    const uint16_t *s0_p  = W_sc_f16 + (size_t)n0 * n_blk;
    const uint4    *w1_u4 = (const uint4 *)(W_i8 + (size_t)n1 * K);
    const uint16_t *s1_p  = W_sc_f16 + (size_t)n1 * n_blk;

    float acc0 = 0.0f, acc1 = 0.0f;
    uint4 w0 = make_uint4(0u, 0u, 0u, 0u), w1 = make_uint4(0u, 0u, 0u, 0u);
    uint16_t sc0_h = 0u, sc1_h = 0u;
    if (b_lane < n_blk) {
        w0 = w0_u4[(size_t)b_lane * 8u + sub];
        sc0_h = s0_p[b_lane];
        if (has1) {
            w1 = w1_u4[(size_t)b_lane * 8u + sub];
            sc1_h = s1_p[b_lane];
        }
    }

    for (uint32_t b0 = 0u; b0 < n_blk; b0 += 4u) {
        const uint32_t blk  = b0 + b_lane;
        const uint32_t nblk = blk + 4u;
        uint4 nw0 = make_uint4(0u, 0u, 0u, 0u), nw1 = make_uint4(0u, 0u, 0u, 0u);
        uint16_t nsc0_h = 0u, nsc1_h = 0u;
        if (nblk < n_blk) {
            nw0 = w0_u4[(size_t)nblk * 8u + sub];
            nsc0_h = s0_p[nblk];
            if (has1) {
                nw1 = w1_u4[(size_t)nblk * 8u + sub];
                nsc1_h = s1_p[nblk];
            }
        }
        if (blk < n_blk) {
            const uint4 a = ((const uint4 *)X_i8)[(size_t)blk * 8u + sub];
            const float a_sc = X_sc[blk];
            int32_t d0 = hd_sdot4(a.x, w0.x, hd_sdot4(a.y, w0.y, hd_sdot4(a.z, w0.z, hd_sdot4(a.w, w0.w, 0))));
            acc0 = fmaf(hd_f16_to_f32(sc0_h) * a_sc, (float)d0, acc0);
            if (has1) {
                int32_t d1 = hd_sdot4(a.x, w1.x, hd_sdot4(a.y, w1.y, hd_sdot4(a.z, w1.z, hd_sdot4(a.w, w1.w, 0))));
                acc1 = fmaf(hd_f16_to_f32(sc1_h) * a_sc, (float)d1, acc1);
            }
        }
        w0 = nw0; sc0_h = nsc0_h;
        w1 = nw1; sc1_h = nsc1_h;
    }

    float v0 = hd_wave_sum(acc0);
    if (lane == 0u) Out[n0] = v0;
    if (has1) {
        float v1 = hd_wave_sum(acc1);
        if (lane == 0u) Out[n1] = v1;
    }
}

template <int MAX_M>
__global__ void __launch_bounds__(128) k_flint_hip_hint8_decode_m(
    const int8_t   *__restrict__ X_i8,
    const float    *__restrict__ X_sc,
    const int8_t   *__restrict__ W_i8,
    const uint16_t *__restrict__ W_sc_f16,
    float          *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    const uint32_t tid  = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t n    = blockIdx.x * 4u + wave;

    const uint32_t sub    = lane & 7u;
    const uint32_t b_lane = ((lane >> 3u) + wave) & 3u;
    const uint32_t sm_lane = (b_lane << 3u) | sub;
    const uint32_t n_blk  = K >> 7u;
    const uint4    *w_u4  = (const uint4 *)(W_i8 + (size_t)n * K);
    const uint16_t *s_p   = W_sc_f16 + (size_t)n * n_blk;

    /* For M>=2, stage X_i8[0..M-1][b0..b0+3] (512B/row) + X_sc into LDS once per 4-block step
     * so all 4 waves read X from LDS (zero VMEM contention) while keeping 0-ULP parity with M=1! */
    __shared__ __attribute__((aligned(16))) uint4 smX[MAX_M][32];
    __shared__ float smXSc[MAX_M][4];

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    const uint32_t n_steps = (n_blk + 3u) >> 2u;
    const uint32_t step_off = blockIdx.x % n_steps;
    for (uint32_t stp = 0u; stp < n_steps; ++stp) {
        const uint32_t b0 = ((stp + step_off) % n_steps) << 2u;
        const uint32_t blk = b0 + b_lane;
        if constexpr (MAX_M > 1) {
            /* 128 threads cooperatively load M * 32 uint4s (M <= 8 -> <= 2 loads/thread!) */
            const uint32_t total_u4 = M * 32u;
            for (uint32_t idx = tid; idx < total_u4; idx += 128u) {
                const uint32_t mr = idx >> 5u;
                const uint32_t lc = idx & 31u;
                const uint32_t lb = b0 + (lc >> 3u);
                if (lb < n_blk) {
                    smX[mr][lc] = ((const uint4 *)(X_i8 + (size_t)mr * K))[(size_t)lb * 8u + (lc & 7u)];
                    if ((lc & 7u) == 0u) smXSc[mr][lc >> 3u] = X_sc[(size_t)mr * n_blk + lb];
                }
            }
            __syncthreads();
        }
        if (n < N && blk < n_blk) {
            const uint4 w = w_u4[(size_t)blk * 8u + sub];
            const float w_sc = hd_f16_to_f32(s_p[blk]);
            if constexpr (MAX_M == 1) {
                const uint4 a = ((const uint4 *)X_i8)[(size_t)blk * 8u + sub];
                const float a_sc = X_sc[blk];
                int32_t d = hd_sdot4(a.x, w.x, hd_sdot4(a.y, w.y, hd_sdot4(a.z, w.z, hd_sdot4(a.w, w.w, 0))));
                acc[0] = fmaf(w_sc * a_sc, (float)d, acc[0]);
            } else {
                #pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if ((uint32_t)m < M) {
                        const uint4 a = smX[m][sm_lane];
                        const float a_sc = smXSc[m][b_lane];
                        int32_t d = hd_sdot4(a.x, w.x, hd_sdot4(a.y, w.y, hd_sdot4(a.z, w.z, hd_sdot4(a.w, w.w, 0))));
                        acc[m] = fmaf(w_sc * a_sc, (float)d, acc[m]);
                    }
                }
            }
        }
        if constexpr (MAX_M > 1) {
            __syncthreads();
        }
    }

    if (n < N) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if ((uint32_t)m < M) {
                float v = hd_wave_sum(acc[m]);
                if (lane == 0u) Out[(size_t)m * N + n] = v;
            }
        }
    }
}

/* HINT8 M=9..16 Wave32 iu8 WMMA (BM=16, BN=64, BK=128) */
__global__ void __launch_bounds__(128) k_flint_hip_hint8_m16_iu8_wmma(
    const int8_t   *__restrict__ X_i8,
    const float    *__restrict__ X_sc,
    const int8_t   *__restrict__ W_i8,
    const uint16_t *__restrict__ W_sc_f16,
    float          *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    const uint32_t bn     = blockIdx.x * 64u;
    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5u;
    const uint32_t lane   = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t half_w = lane >> 4u;
    const uint32_t n_blk  = K >> 7u;
    const uint32_t gr     = bn + wave * 16u + lane16;

    __shared__ __attribute__((aligned(16))) int8_t smA[16][128];
    __shared__ float smASc[16];

    h_f32x8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const uint32_t ar = tid >> 3u; /* 0..15 */
    const uint32_t ac = tid & 7u;  /* 0..7 -> 16B each */
    const uint32_t swiz_r = lane16 & 7u;

    for (uint32_t b = 0u; b < n_blk; ++b) {
        uint4 av = (ar < M) ? ((const uint4 *)(X_i8 + (size_t)ar * K + (b << 7u)))[ac] : make_uint4(0u, 0u, 0u, 0u);
        *(uint4 *)&smA[ar][(ac ^ (ar & 7u)) << 4u] = av;
        if (ac == 0u) smASc[ar] = (ar < M) ? X_sc[(size_t)ar * n_blk + b] : 0.0f;
        __syncthreads();

        h_i32x8 iq = {0, 0, 0, 0, 0, 0, 0, 0};
        const uint4 *wp_base = (const uint4 *)(W_i8 + (size_t)gr * K + (b << 7u));
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            uint4 wh0 = make_uint4(0u, 0u, 0u, 0u), wh1 = make_uint4(0u, 0u, 0u, 0u);
            if (gr < N) {
                const uint32_t off = (uint32_t)kh * 4u + half_w * 2u;
                wh0 = wp_base[off + 0u];
                wh1 = wp_base[off + 1u];
            }
            uint4 oh0 = make_uint4(__shfl_xor(wh0.x, 16, 32), __shfl_xor(wh0.y, 16, 32),
                                   __shfl_xor(wh0.z, 16, 32), __shfl_xor(wh0.w, 16, 32));
            uint4 oh1 = make_uint4(__shfl_xor(wh1.x, 16, 32), __shfl_xor(wh1.y, 16, 32),
                                   __shfl_xor(wh1.z, 16, 32), __shfl_xor(wh1.w, 16, 32));
            uint4 wk[4] = {
                (half_w == 0u) ? wh0 : oh0,
                (half_w == 0u) ? wh1 : oh1,
                (half_w == 0u) ? oh0 : wh0,
                (half_w == 0u) ? oh1 : wh1,
            };
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint32_t swiz = (((uint32_t)(kh * 4 + ks)) ^ swiz_r) << 4u;
                uint4 a0 = *(const uint4 *)&smA[lane16][swiz];
                h_i32x4 af = {(int)a0.x, (int)a0.y, (int)a0.z, (int)a0.w};
                h_i32x4 bf = {(int)wk[ks].x, (int)wk[ks].y, (int)wk[ks].z, (int)wk[ks].w};
                iq = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af, true, bf, iq, false);
            }
        }
        const float w_sc = (gr < N) ? hd_f16_to_f32(W_sc_f16[(size_t)gr * n_blk + b]) : 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t ml = (uint32_t)(2 * i) + half_w;
            acc[i] = fmaf(w_sc * smASc[ml], (float)iq[i], acc[i]);
        }
        __syncthreads();
    }

    if (gr < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t row = (uint32_t)(2 * i) + half_w;
            if (row < M) Out[(size_t)row * N + gr] = acc[i];
        }
    }
}

/* HINT8 Prefill (M>=17): BM=64, BN=64, BK=128 Double-Buffered Native iu8 WMMA (zero weight unpack!) */
__global__ void __launch_bounds__(128) k_flint_hip_hint8_prefill_iu8_wmma(
    const int8_t   *__restrict__ X_i8,
    const float    *__restrict__ X_sc,
    const int8_t   *__restrict__ W_i8,
    const uint16_t *__restrict__ W_sc_f16,
    float          *__restrict__ Out,
    uint32_t M, uint32_t N, uint32_t K) {
    constexpr int BM = 64, BN = 64;
    const uint32_t bm     = blockIdx.y * BM;
    const uint32_t bn     = blockIdx.x * BN;
    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5u;
    const uint32_t lane   = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t half_w = lane >> 4u;
    const uint32_t wave_m = (wave >> 1u) * 32u;
    const uint32_t wave_n = (wave & 1u) * 32u;
    const uint32_t n_blk  = K >> 7u;

    __shared__ __attribute__((aligned(16))) int8_t smA[2][BM][128];
    __shared__ float smASc[2][BM];

    h_f32x8 acc[2][2];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni)
            acc[mi][ni] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const uint32_t ar = tid >> 1u; /* 0..63 */
    const uint32_t ah = tid & 1u;  /* 0 or 1 -> 64B (4 uint4) per thread */
    const uint32_t gr0 = bn + wave_n + lane16;
    const uint32_t gr1 = bn + wave_n + 16u + lane16;
    const uint32_t swiz_r = lane16 & 7u;
    const bool xlive = (bm + ar < M);

    for (uint32_t b = 0u; b < n_blk; ++b) {
        const uint32_t buf = b & 1u;
        const uint32_t k0  = b << 7u;

        if (xlive) {
            const uint4 *xp = (const uint4 *)(X_i8 + (size_t)(bm + ar) * K + k0 + ah * 64u);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                *(uint4 *)&smA[buf][ar][((ah * 4u + (uint32_t)j) ^ (ar & 7u)) << 4u] = xp[j];
            }
            if (ah == 0u) smASc[buf][ar] = X_sc[(size_t)(bm + ar) * n_blk + b];
        } else {
            const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                *(uint4 *)&smA[buf][ar][((ah * 4u + (uint32_t)j) ^ (ar & 7u)) << 4u] = z4;
            }
            if (ah == 0u) smASc[buf][ar] = 0.0f;
        }
        __syncthreads();

        h_i32x8 iq[2][2];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni)
                iq[mi][ni] = {0, 0, 0, 0, 0, 0, 0, 0};

        const uint4 *w0_base = (const uint4 *)(W_i8 + (size_t)gr0 * K + k0);
        const uint4 *w1_base = (const uint4 *)(W_i8 + (size_t)gr1 * K + k0);

        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const uint32_t off = (uint32_t)kh * 4u + half_w * 2u;
            uint4 w0a = (gr0 < N) ? w0_base[off + 0u] : make_uint4(0u, 0u, 0u, 0u);
            uint4 w0b = (gr0 < N) ? w0_base[off + 1u] : make_uint4(0u, 0u, 0u, 0u);
            uint4 w1a = (gr1 < N) ? w1_base[off + 0u] : make_uint4(0u, 0u, 0u, 0u);
            uint4 w1b = (gr1 < N) ? w1_base[off + 1u] : make_uint4(0u, 0u, 0u, 0u);

            uint4 o0a = make_uint4(__shfl_xor(w0a.x, 16, 32), __shfl_xor(w0a.y, 16, 32),
                                   __shfl_xor(w0a.z, 16, 32), __shfl_xor(w0a.w, 16, 32));
            uint4 o0b = make_uint4(__shfl_xor(w0b.x, 16, 32), __shfl_xor(w0b.y, 16, 32),
                                   __shfl_xor(w0b.z, 16, 32), __shfl_xor(w0b.w, 16, 32));
            uint4 o1a = make_uint4(__shfl_xor(w1a.x, 16, 32), __shfl_xor(w1a.y, 16, 32),
                                   __shfl_xor(w1a.z, 16, 32), __shfl_xor(w1a.w, 16, 32));
            uint4 o1b = make_uint4(__shfl_xor(w1b.x, 16, 32), __shfl_xor(w1b.y, 16, 32),
                                   __shfl_xor(w1b.z, 16, 32), __shfl_xor(w1b.w, 16, 32));

            uint4 b0_k[4] = {
                (half_w == 0u) ? w0a : o0a, (half_w == 0u) ? w0b : o0b,
                (half_w == 0u) ? o0a : w0a, (half_w == 0u) ? o0b : w0b,
            };
            uint4 b1_k[4] = {
                (half_w == 0u) ? w1a : o1a, (half_w == 0u) ? w1b : o1b,
                (half_w == 0u) ? o1a : w1a, (half_w == 0u) ? o1b : w1b,
            };

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint32_t swiz = (((uint32_t)(kh * 4 + ks)) ^ swiz_r) << 4u;
                uint4 a0 = *(const uint4 *)&smA[buf][wave_m + lane16][swiz];
                uint4 a1 = *(const uint4 *)&smA[buf][wave_m + 16u + lane16][swiz];
                h_i32x4 af0 = {(int)a0.x, (int)a0.y, (int)a0.z, (int)a0.w};
                h_i32x4 af1 = {(int)a1.x, (int)a1.y, (int)a1.z, (int)a1.w};
                h_i32x4 bf0 = {(int)b0_k[ks].x, (int)b0_k[ks].y, (int)b0_k[ks].z, (int)b0_k[ks].w};
                h_i32x4 bf1 = {(int)b1_k[ks].x, (int)b1_k[ks].y, (int)b1_k[ks].z, (int)b1_k[ks].w};
                iq[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af0, true, bf0, iq[0][0], false);
                iq[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af0, true, bf1, iq[0][1], false);
                iq[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af1, true, bf0, iq[1][0], false);
                iq[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af1, true, bf1, iq[1][1], false);
            }
        }

        const float sc0 = (gr0 < N) ? hd_f16_to_f32(W_sc_f16[(size_t)gr0 * n_blk + b]) : 0.0f;
        const float sc1 = (gr1 < N) ? hd_f16_to_f32(W_sc_f16[(size_t)gr1 * n_blk + b]) : 0.0f;
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t ml = wave_m + (uint32_t)mi * 16u + (uint32_t)(2 * i) + half_w;
                const float a_sc = smASc[buf][ml];
                acc[mi][0][i] = fmaf(sc0 * a_sc, (float)iq[mi][0][i], acc[mi][0][i]);
                acc[mi][1][i] = fmaf(sc1 * a_sc, (float)iq[mi][1][i], acc[mi][1][i]);
            }
        }
    }

    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const uint32_t col = bn + wave_n + (uint32_t)ni * 16u + lane16;
        if (col >= N) continue;
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t row = bm + wave_m + (uint32_t)mi * 16u + (uint32_t)(2 * i) + half_w;
                if (row < M) Out[(size_t)row * N + col] = acc[mi][ni][i];
            }
        }
    }
}

/* ---- HINT4_U4_LINEAR (SIOQ_TIER_HINT4_G16) SWAR Unpack Helpers ---- */

/* Unpack 16 biased 4-bit nibbles (q4 + 8) -> 4 packed signed int8x4 words (q4 in [-7..7]) */
static __device__ __forceinline__ void hd_unpack_hint4_u2_q4(
    uint2 pk, uint32_t &w03, uint32_t &w47, uint32_t &w8b, uint32_t &wcf) {
    uint32_t lo0 = ((pk.x & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
    uint32_t hi0 = (((pk.x >> 4u) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
    w03 = __byte_perm(lo0, hi0, 0x5140u);
    w47 = __byte_perm(lo0, hi0, 0x7362u);
    uint32_t lo1 = ((pk.y & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
    uint32_t hi1 = (((pk.y >> 4u) & 0x0F0F0F0Fu) + 0x78787878u) ^ 0x80808080u;
    w8b = __byte_perm(lo1, hi1, 0x5140u);
    wcf = __byte_perm(lo1, hi1, 0x7362u);
}

/* Unpack 16 biased nibbles * integer sub-scale m in [1..16] -> exact signed int8x16 ([-112..112])! */
static __device__ __forceinline__ h_i32x4 hd_unpack_hint4_u2_i8x16_scaled(uint2 pk, uint32_t m) {
    const uint32_t bias4 = (128u - 8u * m) * 0x01010101u;
    uint32_t lo0 = (((pk.x & 0x0F0F0F0Fu) * m) + bias4) ^ 0x80808080u;
    uint32_t hi0 = ((((pk.x >> 4u) & 0x0F0F0F0Fu) * m) + bias4) ^ 0x80808080u;
    int w03 = (int)__byte_perm(lo0, hi0, 0x5140u);
    int w47 = (int)__byte_perm(lo0, hi0, 0x7362u);
    uint32_t lo1 = (((pk.y & 0x0F0F0F0Fu) * m) + bias4) ^ 0x80808080u;
    uint32_t hi1 = ((((pk.y >> 4u) & 0x0F0F0F0Fu) * m) + bias4) ^ 0x80808080u;
    int w8b = (int)__byte_perm(lo1, hi1, 0x5140u);
    int wcf = (int)__byte_perm(lo1, hi1, 0x7362u);
    return {w03, w47, w8b, wcf};
}

static __device__ __forceinline__ int32_t hd_dot16_hint4_u2_m(uint4 a, uint2 pk, uint32_t m) {
    uint32_t w03, w47, w8b, wcf;
    hd_unpack_hint4_u2_q4(pk, w03, w47, w8b, wcf);
    int32_t d = hd_sdot4(a.x, w03, hd_sdot4(a.y, w47, hd_sdot4(a.z, w8b, hd_sdot4(a.w, wcf, 0))));
    return d * (int32_t)m;
}

/* ---- HINT4 MoE M=1 Decode (Gate+Up+SwiGLU & 4-row Prefetched Down) ---- */

__global__ void __launch_bounds__(128) k_flint_hip_moe_hint4_gate_up_swiglu_m1(
    const int8_t   *__restrict__ X_i8,
    const float    *__restrict__ X_sc,
    const int32_t  *__restrict__ pick,
    const uint8_t  *__restrict__ Wg_codes,
    const uint32_t *__restrict__ Wg_subs,
    const uint16_t *__restrict__ Wg_sup,
    const uint8_t  *__restrict__ Wu_codes,
    const uint32_t *__restrict__ Wu_subs,
    const uint16_t *__restrict__ Wu_sup,
    float          *__restrict__ EA,
    uint32_t N, uint32_t K) {
    const uint32_t slot = blockIdx.y;
    const uint32_t e    = (uint32_t)pick[slot];
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 4u + wave;
    if (n >= N) return;

    const uint32_t sg     = lane & 7u;  /* 0..7 sub-block within 128 */
    const uint32_t b_lane = lane >> 3u; /* 0..3 -> 4 blocks of 128 per step */
    const uint32_t n_blk  = K >> 7u;
    const size_t row_w_off   = ((size_t)e * N + n) * (K >> 1u);
    const size_t row_blk_off = ((size_t)e * N + n) * n_blk;

    const uint2    *wg_u2  = (const uint2 *)(Wg_codes + row_w_off);
    const uint32_t *wg_sub = Wg_subs + row_blk_off;
    const uint16_t *wg_sup = Wg_sup  + row_blk_off;
    const uint2    *wu_u2  = (const uint2 *)(Wu_codes + row_w_off);
    const uint32_t *wu_sub = Wu_subs + row_blk_off;
    const uint16_t *wu_sup = Wu_sup  + row_blk_off;

    float ag = 0.0f, au = 0.0f;
    for (uint32_t b0 = 0u; b0 < n_blk; b0 += 4u) {
        const uint32_t blk = b0 + b_lane;
        if (blk < n_blk) {
            const uint4 a = ((const uint4 *)X_i8)[(size_t)blk * 8u + sg];
            const float a_sc = X_sc[blk];
            const uint32_t mg = ((wg_sub[blk] >> (sg << 2u)) & 0xFu) + 1u;
            const int32_t dg  = hd_dot16_hint4_u2_m(a, wg_u2[(size_t)blk * 8u + sg], mg);
            ag = fmaf(hd_f16_to_f32(wg_sup[blk]) * a_sc, (float)dg, ag);

            const uint32_t mu = ((wu_sub[blk] >> (sg << 2u)) & 0xFu) + 1u;
            const int32_t du  = hd_dot16_hint4_u2_m(a, wu_u2[(size_t)blk * 8u + sg], mu);
            au = fmaf(hd_f16_to_f32(wu_sup[blk]) * a_sc, (float)du, au);
        }
    }
    float gv = hd_wave_sum(ag);
    float uv = hd_wave_sum(au);
    if (lane == 0u) {
        EA[(size_t)slot * N + n] = hd_round_bf16((gv * hd_sigmoid(gv)) * uv);
    }
}

__global__ void __launch_bounds__(128) k_flint_hip_moe_hint4_down_m1_prefetch(
    const int8_t   *__restrict__ EA_i8,
    const float    *__restrict__ EA_sc,
    const int32_t  *__restrict__ pick,
    const uint8_t  *__restrict__ Wd_codes,
    const uint32_t *__restrict__ Wd_subs,
    const uint16_t *__restrict__ Wd_sup,
    float          *__restrict__ EY,
    uint32_t N, uint32_t K) {
    const uint32_t slot = blockIdx.y;
    const uint32_t e    = (uint32_t)pick[slot];
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n0   = (blockIdx.x * 4u + wave) * 4u;
    if (n0 >= N) return;

    const uint32_t sg     = lane & 7u;
    const uint32_t b_lane = lane >> 3u;
    const uint32_t n_blk  = K >> 7u; /* 4 for K=512 */
    const size_t row_w_str = K >> 1u;
    const uint8_t  *w_base   = Wd_codes + (size_t)e * N * row_w_str;
    const uint32_t *sub_base = Wd_subs  + (size_t)e * N * n_blk;
    const uint16_t *sup_base = Wd_sup   + (size_t)e * N * n_blk;

    if (n_blk == 4u) {
        const uint4 a = ((const uint4 *)(EA_i8 + (size_t)slot * K))[lane];
        const float a_sc = EA_sc[(size_t)slot * 4u + b_lane];
        uint2 pk[4];
        uint32_t subw[4];
        uint16_t suph[4];
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            uint32_t n = n0 + (uint32_t)rr;
            if (n < N) {
                pk[rr]   = ((const uint2 *)(w_base + (size_t)n * row_w_str))[lane];
                subw[rr] = sub_base[(size_t)n * 4u + b_lane];
                suph[rr] = sup_base[(size_t)n * 4u + b_lane];
            } else {
                pk[rr] = make_uint2(0u, 0u); subw[rr] = 0u; suph[rr] = 0u;
            }
        }
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            uint32_t n = n0 + (uint32_t)rr;
            if (n >= N) break;
            uint32_t m = ((subw[rr] >> (sg << 2u)) & 0xFu) + 1u;
            int32_t d = hd_dot16_hint4_u2_m(a, pk[rr], m);
            float v = hd_wave_sum((hd_f16_to_f32(suph[rr]) * a_sc) * (float)d);
            if (lane == 0u) EY[(size_t)slot * N + n] = v;
        }
        return;
    }

    for (uint32_t rr = 0u; rr < 4u; ++rr) {
        uint32_t n = n0 + rr;
        if (n >= N) break;
        const uint2 *w_u2 = (const uint2 *)(w_base + (size_t)n * row_w_str);
        const uint32_t *sub_r = sub_base + (size_t)n * n_blk;
        const uint16_t *sup_r = sup_base + (size_t)n * n_blk;
        float acc = 0.0f;
        for (uint32_t b0 = 0u; b0 < n_blk; b0 += 4u) {
            const uint32_t blk = b0 + b_lane;
            if (blk < n_blk) {
                const uint4 a = ((const uint4 *)(EA_i8 + (size_t)slot * K))[(size_t)blk * 8u + sg];
                const float a_sc = EA_sc[(size_t)slot * n_blk + blk];
                uint32_t m = ((sub_r[blk] >> (sg << 2u)) & 0xFu) + 1u;
                int32_t d = hd_dot16_hint4_u2_m(a, w_u2[(size_t)blk * 8u + sg], m);
                acc = fmaf(hd_f16_to_f32(sup_r[blk]) * a_sc, (float)d, acc);
            }
        }
        float v = hd_wave_sum(acc);
        if (lane == 0u) EY[(size_t)slot * N + n] = v;
    }
}

/* ---- HINT4 MoE M=2..8 Grouped Small (0-ULP Bit-Exact vs M=1!) ---- */

__global__ void __launch_bounds__(128) k_flint_hip_moe_hint4_grouped_gu_small(
    const int8_t   *__restrict__ X_i8,
    const float    *__restrict__ X_sc,
    const int32_t  *__restrict__ order,
    const uint8_t  *__restrict__ Wg_codes,
    const uint32_t *__restrict__ Wg_subs,
    const uint16_t *__restrict__ Wg_sup,
    const uint8_t  *__restrict__ Wu_codes,
    const uint32_t *__restrict__ Wu_subs,
    const uint16_t *__restrict__ Wu_sup,
    const int32_t  *__restrict__ tile_exp,
    const int32_t  *__restrict__ tile_start,
    const int32_t  *__restrict__ tile_len,
    const int32_t  *__restrict__ num_tiles,
    float          *__restrict__ EA,
    uint32_t N, uint32_t K, uint32_t topk) {
    const uint32_t tile_id = blockIdx.y;
    if ((int32_t)tile_id >= num_tiles[0]) return;

    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n    = blockIdx.x * 4u + wave;
    if (n >= N) return;

    const uint32_t e      = (uint32_t)tile_exp[tile_id];
    const uint32_t r_base = (uint32_t)tile_start[tile_id];
    const uint32_t r_len  = (uint32_t)tile_len[tile_id];
    const uint32_t sg     = lane & 7u;
    const uint32_t b_lane = lane >> 3u;
    const uint32_t n_blk  = K >> 7u;
    const size_t row_w_off   = ((size_t)e * N + n) * (K >> 1u);
    const size_t row_blk_off = ((size_t)e * N + n) * n_blk;

    const uint2    *wg_u2  = (const uint2 *)(Wg_codes + row_w_off);
    const uint32_t *wg_sub = Wg_subs + row_blk_off;
    const uint16_t *wg_sup = Wg_sup  + row_blk_off;
    const uint2    *wu_u2  = (const uint2 *)(Wu_codes + row_w_off);
    const uint32_t *wu_sub = Wu_subs + row_blk_off;
    const uint16_t *wu_sup = Wu_sup  + row_blk_off;

    if (r_len == 1u) {
        const uint32_t m0 = (uint32_t)order[r_base] / topk;
        const uint4 *x0 = (const uint4 *)(X_i8 + (size_t)m0 * K);
        const float *s0 = X_sc + (size_t)m0 * n_blk;
        float ag = 0.0f, au = 0.0f;
        for (uint32_t b0 = 0u; b0 < n_blk; b0 += 4u) {
            const uint32_t blk = b0 + b_lane;
            if (blk < n_blk) {
                const uint4 a = x0[(size_t)blk * 8u + sg];
                const float a_sc = s0[blk];
                const uint32_t mg = ((wg_sub[blk] >> (sg << 2u)) & 0xFu) + 1u;
                ag = fmaf(hd_f16_to_f32(wg_sup[blk]) * a_sc, (float)hd_dot16_hint4_u2_m(a, wg_u2[(size_t)blk * 8u + sg], mg), ag);
                const uint32_t mu = ((wu_sub[blk] >> (sg << 2u)) & 0xFu) + 1u;
                au = fmaf(hd_f16_to_f32(wu_sup[blk]) * a_sc, (float)hd_dot16_hint4_u2_m(a, wu_u2[(size_t)blk * 8u + sg], mu), au);
            }
        }
        float gv = hd_wave_sum(ag), uv = hd_wave_sum(au);
        if (lane == 0u) EA[(size_t)r_base * N + n] = hd_round_bf16((gv * hd_sigmoid(gv)) * uv);
        return;
    }

    if (r_len == 2u) {
        const uint32_t m0 = (uint32_t)order[r_base + 0u] / topk;
        const uint32_t m1 = (uint32_t)order[r_base + 1u] / topk;
        const uint4 *x0 = (const uint4 *)(X_i8 + (size_t)m0 * K), *x1 = (const uint4 *)(X_i8 + (size_t)m1 * K);
        const float *s0 = X_sc + (size_t)m0 * n_blk, *s1 = X_sc + (size_t)m1 * n_blk;
        float ag0 = 0.f, ag1 = 0.f, au0 = 0.f, au1 = 0.f;
        for (uint32_t b0 = 0u; b0 < n_blk; b0 += 4u) {
            const uint32_t blk = b0 + b_lane;
            if (blk < n_blk) {
                const size_t idx = (size_t)blk * 8u + sg;
                const uint4 a0 = x0[idx], a1 = x1[idx];
                const float sc0 = s0[blk], sc1 = s1[blk];
                {
                    uint32_t w03, w47, w8b, wcf;
                    hd_unpack_hint4_u2_q4(wg_u2[idx], w03, w47, w8b, wcf);
                    int32_t m = (int32_t)(((wg_sub[blk] >> (sg << 2u)) & 0xFu) + 1u);
                    float sup = hd_f16_to_f32(wg_sup[blk]);
                    ag0 = fmaf(sup * sc0, (float)(hd_sdot4(a0.x, w03, hd_sdot4(a0.y, w47, hd_sdot4(a0.z, w8b, hd_sdot4(a0.w, wcf, 0)))) * m), ag0);
                    ag1 = fmaf(sup * sc1, (float)(hd_sdot4(a1.x, w03, hd_sdot4(a1.y, w47, hd_sdot4(a1.z, w8b, hd_sdot4(a1.w, wcf, 0)))) * m), ag1);
                }
                {
                    uint32_t w03, w47, w8b, wcf;
                    hd_unpack_hint4_u2_q4(wu_u2[idx], w03, w47, w8b, wcf);
                    int32_t m = (int32_t)(((wu_sub[blk] >> (sg << 2u)) & 0xFu) + 1u);
                    float sup = hd_f16_to_f32(wu_sup[blk]);
                    au0 = fmaf(sup * sc0, (float)(hd_sdot4(a0.x, w03, hd_sdot4(a0.y, w47, hd_sdot4(a0.z, w8b, hd_sdot4(a0.w, wcf, 0)))) * m), au0);
                    au1 = fmaf(sup * sc1, (float)(hd_sdot4(a1.x, w03, hd_sdot4(a1.y, w47, hd_sdot4(a1.z, w8b, hd_sdot4(a1.w, wcf, 0)))) * m), au1);
                }
            }
        }
        float gv0 = hd_wave_sum(ag0), uv0 = hd_wave_sum(au0);
        float gv1 = hd_wave_sum(ag1), uv1 = hd_wave_sum(au1);
        if (lane == 0u) {
            EA[(size_t)(r_base + 0u) * N + n] = hd_round_bf16((gv0 * hd_sigmoid(gv0)) * uv0);
            EA[(size_t)(r_base + 1u) * N + n] = hd_round_bf16((gv1 * hd_sigmoid(gv1)) * uv1);
        }
        return;
    }

    uint32_t m_idx[8];
    for (uint32_t r = 0u; r < r_len; ++r) m_idx[r] = (uint32_t)order[r_base + r] / topk;
    float ag[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float au[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (uint32_t b0 = 0u; b0 < n_blk; b0 += 4u) {
        const uint32_t blk = b0 + b_lane;
        if (blk < n_blk) {
            const size_t idx = (size_t)blk * 8u + sg;
            {
                uint32_t w03, w47, w8b, wcf;
                hd_unpack_hint4_u2_q4(wg_u2[idx], w03, w47, w8b, wcf);
                int32_t m = (int32_t)(((wg_sub[blk] >> (sg << 2u)) & 0xFu) + 1u);
                float sup = hd_f16_to_f32(wg_sup[blk]);
                for (uint32_t r = 0u; r < r_len; ++r) {
                    const uint4 a = ((const uint4 *)(X_i8 + (size_t)m_idx[r] * K))[idx];
                    const float a_sc = X_sc[(size_t)m_idx[r] * n_blk + blk];
                    int32_t d = hd_sdot4(a.x, w03, hd_sdot4(a.y, w47, hd_sdot4(a.z, w8b, hd_sdot4(a.w, wcf, 0)))) * m;
                    ag[r] = fmaf(sup * a_sc, (float)d, ag[r]);
                }
            }
            {
                uint32_t w03, w47, w8b, wcf;
                hd_unpack_hint4_u2_q4(wu_u2[idx], w03, w47, w8b, wcf);
                int32_t m = (int32_t)(((wu_sub[blk] >> (sg << 2u)) & 0xFu) + 1u);
                float sup = hd_f16_to_f32(wu_sup[blk]);
                for (uint32_t r = 0u; r < r_len; ++r) {
                    const uint4 a = ((const uint4 *)(X_i8 + (size_t)m_idx[r] * K))[idx];
                    const float a_sc = X_sc[(size_t)m_idx[r] * n_blk + blk];
                    int32_t d = hd_sdot4(a.x, w03, hd_sdot4(a.y, w47, hd_sdot4(a.z, w8b, hd_sdot4(a.w, wcf, 0)))) * m;
                    au[r] = fmaf(sup * a_sc, (float)d, au[r]);
                }
            }
        }
    }
    for (uint32_t r = 0u; r < r_len; ++r) {
        float gv = hd_wave_sum(ag[r]), uv = hd_wave_sum(au[r]);
        if (lane == 0u) EA[(size_t)(r_base + r) * N + n] = hd_round_bf16((gv * hd_sigmoid(gv)) * uv);
    }
}

__global__ void __launch_bounds__(128) k_flint_hip_moe_hint4_grouped_down_small(
    const int8_t   *__restrict__ EA_i8,
    const float    *__restrict__ EA_sc,
    const uint8_t  *__restrict__ Wd_codes,
    const uint32_t *__restrict__ Wd_subs,
    const uint16_t *__restrict__ Wd_sup,
    const int32_t  *__restrict__ tile_exp,
    const int32_t  *__restrict__ tile_start,
    const int32_t  *__restrict__ tile_len,
    const int32_t  *__restrict__ num_tiles,
    const int32_t  *__restrict__ scatter_order,
    float          *__restrict__ EY,
    uint32_t N, uint32_t K) {
    const uint32_t tile_id = blockIdx.y;
    if ((int32_t)tile_id >= num_tiles[0]) return;

    const uint32_t e      = (uint32_t)tile_exp[tile_id];
    const uint32_t r_base = (uint32_t)tile_start[tile_id];
    const uint32_t r_len  = (uint32_t)tile_len[tile_id];
    const uint32_t wave   = threadIdx.x >> 5u;
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t sg     = lane & 7u;
    const uint32_t b_lane = lane >> 3u;
    const uint32_t n0     = (blockIdx.x * 4u + wave) * 4u;
    if (n0 >= N) return;

    const uint32_t n_blk   = K >> 7u; /* 4 for K=512 */
    const size_t row_w_str = K >> 1u;
    const uint8_t  *w_base   = Wd_codes + (size_t)e * N * row_w_str;
    const uint32_t *sub_base = Wd_subs  + (size_t)e * N * n_blk;
    const uint16_t *sup_base = Wd_sup   + (size_t)e * N * n_blk;

    if (n_blk == 4u) {
        uint2 pk[4]; uint32_t subw[4]; uint16_t suph[4];
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            uint32_t n = n0 + (uint32_t)rr;
            if (n < N) {
                pk[rr]   = ((const uint2 *)(w_base + (size_t)n * row_w_str))[lane];
                subw[rr] = sub_base[(size_t)n * 4u + b_lane];
                suph[rr] = sup_base[(size_t)n * 4u + b_lane];
            } else {
                pk[rr] = make_uint2(0u, 0u); subw[rr] = 0u; suph[rr] = 0u;
            }
        }
        for (uint32_t r = 0u; r < r_len; ++r) {
            const uint32_t s_row = r_base + r;
            const uint32_t dst_slot = (uint32_t)scatter_order[s_row];
            const uint4 a = ((const uint4 *)(EA_i8 + (size_t)s_row * K))[lane];
            const float a_sc = EA_sc[(size_t)s_row * 4u + b_lane];
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                uint32_t n = n0 + (uint32_t)rr;
                if (n >= N) break;
                uint32_t m = ((subw[rr] >> (sg << 2u)) & 0xFu) + 1u;
                int32_t d = hd_dot16_hint4_u2_m(a, pk[rr], m);
                float v = hd_wave_sum((hd_f16_to_f32(suph[rr]) * a_sc) * (float)d);
                if (lane == 0u) EY[(size_t)dst_slot * N + n] = v;
            }
        }
        return;
    }

    for (uint32_t rr = 0u; rr < 4u; ++rr) {
        uint32_t n = n0 + rr;
        if (n >= N) break;
        const uint2 *w_u2 = (const uint2 *)(w_base + (size_t)n * row_w_str);
        const uint32_t *sub_r = sub_base + (size_t)n * n_blk;
        const uint16_t *sup_r = sup_base + (size_t)n * n_blk;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (uint32_t b0 = 0u; b0 < n_blk; b0 += 4u) {
            const uint32_t blk = b0 + b_lane;
            if (blk < n_blk) {
                const size_t idx = (size_t)blk * 8u + sg;
                uint32_t w03, w47, w8b, wcf;
                hd_unpack_hint4_u2_q4(w_u2[idx], w03, w47, w8b, wcf);
                int32_t m = (int32_t)(((sub_r[blk] >> (sg << 2u)) & 0xFu) + 1u);
                float sup = hd_f16_to_f32(sup_r[blk]);
                for (uint32_t r = 0u; r < r_len; ++r) {
                    const uint32_t s_row = r_base + r;
                    const uint4 a = ((const uint4 *)(EA_i8 + (size_t)s_row * K))[idx];
                    const float a_sc = EA_sc[(size_t)s_row * n_blk + blk];
                    int32_t d = hd_sdot4(a.x, w03, hd_sdot4(a.y, w47, hd_sdot4(a.z, w8b, hd_sdot4(a.w, wcf, 0)))) * m;
                    acc[r] = fmaf(sup * a_sc, (float)d, acc[r]);
                }
            }
        }
        for (uint32_t r = 0u; r < r_len; ++r) {
            float v = hd_wave_sum(acc[r]);
            if (lane == 0u) EY[(size_t)scatter_order[r_base + r] * N + n] = v;
        }
    }
}

/* ---- HINT4 MoE Prefill (M>=9): BM=64, BN=64, BK=128 Native iu8 WMMA ---- */

__global__ void __launch_bounds__(128) k_flint_hip_moe_hint4_grouped_gu_m64_iu8_wmma(
    const int8_t   *__restrict__ XS_i8,
    const float    *__restrict__ XS_sc,
    const uint8_t  *__restrict__ Wg_codes,
    const uint32_t *__restrict__ Wg_subs,
    const uint16_t *__restrict__ Wg_sup,
    const uint8_t  *__restrict__ Wu_codes,
    const uint32_t *__restrict__ Wu_subs,
    const uint16_t *__restrict__ Wu_sup,
    const int32_t  *__restrict__ tile_exp,
    const int32_t  *__restrict__ tile_start,
    const int32_t  *__restrict__ tile_len,
    const int32_t  *__restrict__ num_tiles,
    float          *__restrict__ EA,
    uint32_t N, uint32_t K) {
    const uint32_t tile_id = blockIdx.y;
    if ((int32_t)tile_id >= num_tiles[0]) return;

    const uint32_t e      = (uint32_t)tile_exp[tile_id];
    const uint32_t r_base = (uint32_t)tile_start[tile_id];
    const uint32_t r_len  = (uint32_t)tile_len[tile_id];

    constexpr int BM = 64, BN = 64;
    const uint32_t bn     = blockIdx.x * BN;
    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5u;
    const uint32_t lane   = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t half_w = lane >> 4u;
    const uint32_t wave_m = (wave >> 1u) * 32u;
    const uint32_t wave_n = (wave & 1u) * 32u;
    const uint32_t n_blk  = K >> 7u;
    const size_t row_w_str = K >> 1u;

    const size_t exp_w_off   = (size_t)e * N * row_w_str;
    const size_t exp_blk_off = (size_t)e * N * n_blk;
    const uint8_t  *wg_base   = Wg_codes + exp_w_off;
    const uint32_t *subg_base = Wg_subs  + exp_blk_off;
    const uint16_t *supg_base = Wg_sup   + exp_blk_off;
    const uint8_t  *wu_base   = Wu_codes + exp_w_off;
    const uint32_t *subu_base = Wu_subs  + exp_blk_off;
    const uint16_t *supu_base = Wu_sup   + exp_blk_off;

    __shared__ __attribute__((aligned(16))) int8_t smA[2][BM][128];
    __shared__ float smASc[2][BM];

    h_f32x8 acc_g[2][2], acc_u[2][2];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            acc_g[mi][ni] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            acc_u[mi][ni] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }

    const uint32_t ar = tid >> 1u;
    const uint32_t ah = tid & 1u;
    const uint32_t gr0 = bn + wave_n + lane16;
    const uint32_t gr1 = bn + wave_n + 16u + lane16;
    const uint32_t swiz_r = lane16 & 7u;
    const bool xlive = (ar < r_len);
    const bool live1 = (wave_m + 16u < r_len);

    for (uint32_t b = 0u; b < n_blk; ++b) {
        const uint32_t buf = b & 1u;
        const uint32_t k0  = b << 7u;

        if (xlive) {
            const uint4 *xp = (const uint4 *)(XS_i8 + (size_t)(r_base + ar) * K + k0 + ah * 64u);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                *(uint4 *)&smA[buf][ar][((ah * 4u + (uint32_t)j) ^ (ar & 7u)) << 4u] = xp[j];
            }
            if (ah == 0u) smASc[buf][ar] = XS_sc[(size_t)(r_base + ar) * n_blk + b];
        } else {
            const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                *(uint4 *)&smA[buf][ar][((ah * 4u + (uint32_t)j) ^ (ar & 7u)) << 4u] = z4;
            }
            if (ah == 0u) smASc[buf][ar] = 0.0f;
        }
        __syncthreads();

        /* Gate projection (2x K=64 halves -> zero VGPR spill!) */
        {
            uint32_t subg0 = (gr0 < N) ? subg_base[(size_t)gr0 * n_blk + b] : 0u;
            uint32_t subg1 = (gr1 < N) ? subg_base[(size_t)gr1 * n_blk + b] : 0u;
            float supg0 = (gr0 < N) ? hd_f16_to_f32(supg_base[(size_t)gr0 * n_blk + b]) : 0.0f;
            float supg1 = (gr1 < N) ? hd_f16_to_f32(supg_base[(size_t)gr1 * n_blk + b]) : 0.0f;
            h_i32x8 iq00={0,0,0,0,0,0,0,0}, iq01={0,0,0,0,0,0,0,0};
            h_i32x8 iq10={0,0,0,0,0,0,0,0}, iq11={0,0,0,0,0,0,0,0};
            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                const size_t w_off = (k0 >> 1u) + (size_t)kh * 32u + half_w * 16u;
                uint4 g0h = (gr0 < N) ? *(const uint4 *)(wg_base + (size_t)gr0 * row_w_str + w_off) : make_uint4(0u,0u,0u,0u);
                uint4 g1h = (gr1 < N) ? *(const uint4 *)(wg_base + (size_t)gr1 * row_w_str + w_off) : make_uint4(0u,0u,0u,0u);
                uint4 og0 = make_uint4(__shfl_xor(g0h.x,16,32), __shfl_xor(g0h.y,16,32), __shfl_xor(g0h.z,16,32), __shfl_xor(g0h.w,16,32));
                uint4 og1 = make_uint4(__shfl_xor(g1h.x,16,32), __shfl_xor(g1h.y,16,32), __shfl_xor(g1h.z,16,32), __shfl_xor(g1h.w,16,32));
                uint2 g0_pk[4] = {
                    make_uint2((half_w==0u)?g0h.x:og0.x, (half_w==0u)?g0h.y:og0.y),
                    make_uint2((half_w==0u)?g0h.z:og0.z, (half_w==0u)?g0h.w:og0.w),
                    make_uint2((half_w==0u)?og0.x:g0h.x, (half_w==0u)?og0.y:g0h.y),
                    make_uint2((half_w==0u)?og0.z:g0h.z, (half_w==0u)?og0.w:g0h.w),
                };
                uint2 g1_pk[4] = {
                    make_uint2((half_w==0u)?g1h.x:og1.x, (half_w==0u)?g1h.y:og1.y),
                    make_uint2((half_w==0u)?g1h.z:og1.z, (half_w==0u)?g1h.w:og1.w),
                    make_uint2((half_w==0u)?og1.x:g1h.x, (half_w==0u)?og1.y:g1h.y),
                    make_uint2((half_w==0u)?og1.z:g1h.z, (half_w==0u)?og1.w:g1h.w),
                };
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const uint32_t ksub = (uint32_t)(kh * 4 + ks);
                    const uint32_t swiz = (ksub ^ swiz_r) << 4u;
                    uint4 a0 = *(const uint4 *)&smA[buf][wave_m + lane16][swiz];
                    h_i32x4 af0 = {(int)a0.x, (int)a0.y, (int)a0.z, (int)a0.w};
                    uint32_t m0 = ((subg0 >> (ksub * 4u)) & 0xFu) + 1u;
                    uint32_t m1 = ((subg1 >> (ksub * 4u)) & 0xFu) + 1u;
                    h_i32x4 bf0 = hd_unpack_hint4_u2_i8x16_scaled(g0_pk[ks], m0);
                    h_i32x4 bf1 = hd_unpack_hint4_u2_i8x16_scaled(g1_pk[ks], m1);
                    iq00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af0, true, bf0, iq00, false);
                    iq01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af0, true, bf1, iq01, false);
                    if (live1) {
                        uint4 a1 = *(const uint4 *)&smA[buf][wave_m + 16u + lane16][swiz];
                        h_i32x4 af1 = {(int)a1.x, (int)a1.y, (int)a1.z, (int)a1.w};
                        iq10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af1, true, bf0, iq10, false);
                        iq11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af1, true, bf1, iq11, false);
                    }
                }
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t ml0 = wave_m + (uint32_t)(2 * i) + half_w;
                const float asc0 = smASc[buf][ml0];
                acc_g[0][0][i] = fmaf(supg0 * asc0, (float)iq00[i], acc_g[0][0][i]);
                acc_g[0][1][i] = fmaf(supg1 * asc0, (float)iq01[i], acc_g[0][1][i]);
                if (live1) {
                    const float asc1 = smASc[buf][ml0 + 16u];
                    acc_g[1][0][i] = fmaf(supg0 * asc1, (float)iq10[i], acc_g[1][0][i]);
                    acc_g[1][1][i] = fmaf(supg1 * asc1, (float)iq11[i], acc_g[1][1][i]);
                }
            }
        }
        /* Up projection (2x K=64 halves -> zero VGPR spill!) */
        {
            uint32_t subu0 = (gr0 < N) ? subu_base[(size_t)gr0 * n_blk + b] : 0u;
            uint32_t subu1 = (gr1 < N) ? subu_base[(size_t)gr1 * n_blk + b] : 0u;
            float supu0 = (gr0 < N) ? hd_f16_to_f32(supu_base[(size_t)gr0 * n_blk + b]) : 0.0f;
            float supu1 = (gr1 < N) ? hd_f16_to_f32(supu_base[(size_t)gr1 * n_blk + b]) : 0.0f;
            h_i32x8 iq00={0,0,0,0,0,0,0,0}, iq01={0,0,0,0,0,0,0,0};
            h_i32x8 iq10={0,0,0,0,0,0,0,0}, iq11={0,0,0,0,0,0,0,0};
            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                const size_t w_off = (k0 >> 1u) + (size_t)kh * 32u + half_w * 16u;
                uint4 u0h = (gr0 < N) ? *(const uint4 *)(wu_base + (size_t)gr0 * row_w_str + w_off) : make_uint4(0u,0u,0u,0u);
                uint4 u1h = (gr1 < N) ? *(const uint4 *)(wu_base + (size_t)gr1 * row_w_str + w_off) : make_uint4(0u,0u,0u,0u);
                uint4 ou0 = make_uint4(__shfl_xor(u0h.x,16,32), __shfl_xor(u0h.y,16,32), __shfl_xor(u0h.z,16,32), __shfl_xor(u0h.w,16,32));
                uint4 ou1 = make_uint4(__shfl_xor(u1h.x,16,32), __shfl_xor(u1h.y,16,32), __shfl_xor(u1h.z,16,32), __shfl_xor(u1h.w,16,32));
                uint2 u0_pk[4] = {
                    make_uint2((half_w==0u)?u0h.x:ou0.x, (half_w==0u)?u0h.y:ou0.y),
                    make_uint2((half_w==0u)?u0h.z:ou0.z, (half_w==0u)?u0h.w:ou0.w),
                    make_uint2((half_w==0u)?ou0.x:u0h.x, (half_w==0u)?ou0.y:u0h.y),
                    make_uint2((half_w==0u)?ou0.z:u0h.z, (half_w==0u)?ou0.w:u0h.w),
                };
                uint2 u1_pk[4] = {
                    make_uint2((half_w==0u)?u1h.x:ou1.x, (half_w==0u)?u1h.y:ou1.y),
                    make_uint2((half_w==0u)?u1h.z:ou1.z, (half_w==0u)?u1h.w:ou1.w),
                    make_uint2((half_w==0u)?ou1.x:u1h.x, (half_w==0u)?ou1.y:u1h.y),
                    make_uint2((half_w==0u)?ou1.z:u1h.z, (half_w==0u)?ou1.w:u1h.w),
                };
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const uint32_t ksub = (uint32_t)(kh * 4 + ks);
                    const uint32_t swiz = (ksub ^ swiz_r) << 4u;
                    uint4 a0 = *(const uint4 *)&smA[buf][wave_m + lane16][swiz];
                    h_i32x4 af0 = {(int)a0.x, (int)a0.y, (int)a0.z, (int)a0.w};
                    uint32_t m0 = ((subu0 >> (ksub * 4u)) & 0xFu) + 1u;
                    uint32_t m1 = ((subu1 >> (ksub * 4u)) & 0xFu) + 1u;
                    h_i32x4 bf0 = hd_unpack_hint4_u2_i8x16_scaled(u0_pk[ks], m0);
                    h_i32x4 bf1 = hd_unpack_hint4_u2_i8x16_scaled(u1_pk[ks], m1);
                    iq00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af0, true, bf0, iq00, false);
                    iq01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af0, true, bf1, iq01, false);
                    if (live1) {
                        uint4 a1 = *(const uint4 *)&smA[buf][wave_m + 16u + lane16][swiz];
                        h_i32x4 af1 = {(int)a1.x, (int)a1.y, (int)a1.z, (int)a1.w};
                        iq10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af1, true, bf0, iq10, false);
                        iq11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af1, true, bf1, iq11, false);
                    }
                }
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t ml0 = wave_m + (uint32_t)(2 * i) + half_w;
                const float asc0 = smASc[buf][ml0];
                acc_u[0][0][i] = fmaf(supu0 * asc0, (float)iq00[i], acc_u[0][0][i]);
                acc_u[0][1][i] = fmaf(supu1 * asc0, (float)iq01[i], acc_u[0][1][i]);
                if (live1) {
                    const float asc1 = smASc[buf][ml0 + 16u];
                    acc_u[1][0][i] = fmaf(supu0 * asc1, (float)iq10[i], acc_u[1][0][i]);
                    acc_u[1][1][i] = fmaf(supu1 * asc1, (float)iq11[i], acc_u[1][1][i]);
                }
            }
        }
    }

    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const uint32_t col = bn + wave_n + (uint32_t)ni * 16u + lane16;
        if (col >= N) continue;
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t r = wave_m + (uint32_t)mi * 16u + (uint32_t)(2 * i) + half_w;
                if (r < r_len) {
                    float gv = acc_g[mi][ni][i];
                    EA[(size_t)(r_base + r) * N + col] = hd_round_bf16((gv * hd_sigmoid(gv)) * acc_u[mi][ni][i]);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(128) k_flint_hip_moe_hint4_grouped_down_m64_iu8_wmma(
    const int8_t   *__restrict__ EA_i8,
    const float    *__restrict__ EA_sc,
    const uint8_t  *__restrict__ Wd_codes,
    const uint32_t *__restrict__ Wd_subs,
    const uint16_t *__restrict__ Wd_sup,
    const int32_t  *__restrict__ tile_exp,
    const int32_t  *__restrict__ tile_start,
    const int32_t  *__restrict__ tile_len,
    const int32_t  *__restrict__ num_tiles,
    const int32_t  *__restrict__ scatter_order,
    float          *__restrict__ EY,
    uint32_t N, uint32_t K) {
    const uint32_t tile_id = blockIdx.y;
    if ((int32_t)tile_id >= num_tiles[0]) return;

    const uint32_t e      = (uint32_t)tile_exp[tile_id];
    const uint32_t r_base = (uint32_t)tile_start[tile_id];
    const uint32_t r_len  = (uint32_t)tile_len[tile_id];

    constexpr int BM = 64, BN = 64;
    const uint32_t bn     = blockIdx.x * BN;
    const uint32_t tid    = threadIdx.x;
    const uint32_t wave   = tid >> 5u;
    const uint32_t lane   = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t half_w = lane >> 4u;
    const uint32_t wave_m = (wave >> 1u) * 32u;
    const uint32_t wave_n = (wave & 1u) * 32u;
    const uint32_t n_blk  = K >> 7u;
    const size_t row_w_str = K >> 1u;

    const uint8_t  *w_base   = Wd_codes + (size_t)e * N * row_w_str;
    const uint32_t *sub_base = Wd_subs  + (size_t)e * N * n_blk;
    const uint16_t *sup_base = Wd_sup   + (size_t)e * N * n_blk;

    __shared__ __attribute__((aligned(16))) int8_t smA[2][BM][128];
    __shared__ float smASc[2][BM];

    h_f32x8 acc[2][2];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni)
            acc[mi][ni] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const uint32_t ar = tid >> 1u;
    const uint32_t ah = tid & 1u;
    const uint32_t gr0 = bn + wave_n + lane16;
    const uint32_t gr1 = bn + wave_n + 16u + lane16;
    const uint32_t swiz_r = lane16 & 7u;
    const bool xlive = (ar < r_len);
    const bool live1 = (wave_m + 16u < r_len);

    for (uint32_t b = 0u; b < n_blk; ++b) {
        const uint32_t buf = b & 1u;
        const uint32_t k0  = b << 7u;

        if (xlive) {
            const uint4 *xp = (const uint4 *)(EA_i8 + (size_t)(r_base + ar) * K + k0 + ah * 64u);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                *(uint4 *)&smA[buf][ar][((ah * 4u + (uint32_t)j) ^ (ar & 7u)) << 4u] = xp[j];
            }
            if (ah == 0u) smASc[buf][ar] = EA_sc[(size_t)(r_base + ar) * n_blk + b];
        } else {
            const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                *(uint4 *)&smA[buf][ar][((ah * 4u + (uint32_t)j) ^ (ar & 7u)) << 4u] = z4;
            }
            if (ah == 0u) smASc[buf][ar] = 0.0f;
        }
        __syncthreads();

        uint32_t sub0 = (gr0 < N) ? sub_base[(size_t)gr0 * n_blk + b] : 0u;
        uint32_t sub1 = (gr1 < N) ? sub_base[(size_t)gr1 * n_blk + b] : 0u;
        float sup0 = (gr0 < N) ? hd_f16_to_f32(sup_base[(size_t)gr0 * n_blk + b]) : 0.0f;
        float sup1 = (gr1 < N) ? hd_f16_to_f32(sup_base[(size_t)gr1 * n_blk + b]) : 0.0f;
        h_i32x8 iq00={0,0,0,0,0,0,0,0}, iq01={0,0,0,0,0,0,0,0};
        h_i32x8 iq10={0,0,0,0,0,0,0,0}, iq11={0,0,0,0,0,0,0,0};
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const size_t w_off = (k0 >> 1u) + (size_t)kh * 32u + half_w * 16u;
            uint4 w0h = (gr0 < N) ? *(const uint4 *)(w_base + (size_t)gr0 * row_w_str + w_off) : make_uint4(0u,0u,0u,0u);
            uint4 w1h = (gr1 < N) ? *(const uint4 *)(w_base + (size_t)gr1 * row_w_str + w_off) : make_uint4(0u,0u,0u,0u);
            uint4 ow0 = make_uint4(__shfl_xor(w0h.x,16,32), __shfl_xor(w0h.y,16,32), __shfl_xor(w0h.z,16,32), __shfl_xor(w0h.w,16,32));
            uint4 ow1 = make_uint4(__shfl_xor(w1h.x,16,32), __shfl_xor(w1h.y,16,32), __shfl_xor(w1h.z,16,32), __shfl_xor(w1h.w,16,32));
            uint2 w0_pk[4] = {
                make_uint2((half_w==0u)?w0h.x:ow0.x, (half_w==0u)?w0h.y:ow0.y),
                make_uint2((half_w==0u)?w0h.z:ow0.z, (half_w==0u)?w0h.w:ow0.w),
                make_uint2((half_w==0u)?ow0.x:w0h.x, (half_w==0u)?ow0.y:w0h.y),
                make_uint2((half_w==0u)?ow0.z:w0h.z, (half_w==0u)?ow0.w:w0h.w),
            };
            uint2 w1_pk[4] = {
                make_uint2((half_w==0u)?w1h.x:ow1.x, (half_w==0u)?w1h.y:ow1.y),
                make_uint2((half_w==0u)?w1h.z:ow1.z, (half_w==0u)?w1h.w:ow1.w),
                make_uint2((half_w==0u)?ow1.x:w1h.x, (half_w==0u)?ow1.y:w1h.y),
                make_uint2((half_w==0u)?ow1.z:w1h.z, (half_w==0u)?ow1.w:w1h.w),
            };
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint32_t ksub = (uint32_t)(kh * 4 + ks);
                const uint32_t swiz = (ksub ^ swiz_r) << 4u;
                uint4 a0 = *(const uint4 *)&smA[buf][wave_m + lane16][swiz];
                h_i32x4 af0 = {(int)a0.x, (int)a0.y, (int)a0.z, (int)a0.w};
                uint32_t m0 = ((sub0 >> (ksub * 4u)) & 0xFu) + 1u;
                uint32_t m1 = ((sub1 >> (ksub * 4u)) & 0xFu) + 1u;
                h_i32x4 bf0 = hd_unpack_hint4_u2_i8x16_scaled(w0_pk[ks], m0);
                h_i32x4 bf1 = hd_unpack_hint4_u2_i8x16_scaled(w1_pk[ks], m1);
                iq00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af0, true, bf0, iq00, false);
                iq01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af0, true, bf1, iq01, false);
                if (live1) {
                    uint4 a1 = *(const uint4 *)&smA[buf][wave_m + 16u + lane16][swiz];
                    h_i32x4 af1 = {(int)a1.x, (int)a1.y, (int)a1.z, (int)a1.w};
                    iq10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af1, true, bf0, iq10, false);
                    iq11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af1, true, bf1, iq11, false);
                }
            }
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t ml0 = wave_m + (uint32_t)(2 * i) + half_w;
            const float asc0 = smASc[buf][ml0];
            acc[0][0][i] = fmaf(sup0 * asc0, (float)iq00[i], acc[0][0][i]);
            acc[0][1][i] = fmaf(sup1 * asc0, (float)iq01[i], acc[0][1][i]);
            if (live1) {
                const float asc1 = smASc[buf][ml0 + 16u];
                acc[1][0][i] = fmaf(sup0 * asc1, (float)iq10[i], acc[1][0][i]);
                acc[1][1][i] = fmaf(sup1 * asc1, (float)iq11[i], acc[1][1][i]);
            }
        }
    }

    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const uint32_t col = bn + wave_n + (uint32_t)ni * 16u + lane16;
        if (col >= N) continue;
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t r = wave_m + (uint32_t)mi * 16u + (uint32_t)(2 * i) + half_w;
                if (r < r_len) {
                    const uint32_t dst_slot = (uint32_t)scatter_order[r_base + r];
                    EY[(size_t)dst_slot * N + col] = acc[mi][ni][i];
                }
            }
        }
    }
}

#define HIP_CHECK(call) do { \
    hipError_t _e = (call); \
    if (_e != hipSuccess) { \
        fprintf(stderr, "[flint_sioq_hip] HIP error %s at %s:%d\n", \
                hipGetErrorString(_e), __FILE__, __LINE__); \
        return -1; \
    } \
} while (0)

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* =========================================================================
 * Minimal Safe Safetensors Reader (for Flint-DFlash2 model.safetensors)
 * ========================================================================= */

typedef struct {
    char name[160];
    size_t offset;
    size_t nbytes;
} sf_entry_t;

typedef struct {
    void *mapped;
    size_t file_size;
    size_t data_base;
    sf_entry_t entries[128];
    uint32_t count;
} sf_file_t;

static int sf_open(const char *path, sf_file_t *sf) {
    memset(sf, 0, sizeof(*sf));
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 16) { close(fd); return -1; }
    sf->file_size = (size_t)st.st_size;
    sf->mapped = mmap(NULL, sf->file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (sf->mapped == MAP_FAILED) { sf->mapped = NULL; return -1; }

    uint64_t hlen = 0;
    memcpy(&hlen, sf->mapped, 8);
    if (hlen == 0 || 8 + hlen > sf->file_size) { munmap(sf->mapped, sf->file_size); sf->mapped = NULL; return -1; }
    sf->data_base = 8 + (size_t)hlen;

    const char *hdr = (const char *)sf->mapped + 8;
    const char *p = hdr;
    const char *end = hdr + hlen;

    while (p < end && sf->count < 128) {
        const char *q0 = (const char *)memchr(p, '"', (size_t)(end - p));
        if (!q0) break;
        const char *q1 = (const char *)memchr(q0 + 1, '"', (size_t)(end - (q0 + 1)));
        if (!q1) break;
        size_t klen = (size_t)(q1 - (q0 + 1));
        const char *after = q1 + 1;
        while (after < end && (*after == ' ' || *after == '\t' || *after == '\n' || *after == '\r')) ++after;
        if (after >= end || *after != ':') { p = q1 + 1; continue; }
        ++after;
        while (after < end && (*after == ' ' || *after == '\t' || *after == '\n' || *after == '\r')) ++after;
        if (after >= end || *after != '{') { p = q1 + 1; continue; }

        const char *obj_end = after;
        int depth = 0;
        while (obj_end < end) {
            if (*obj_end == '{') ++depth;
            else if (*obj_end == '}') { if (--depth == 0) break; }
            ++obj_end;
        }
        if (klen > 0 && klen < sizeof(sf->entries[0].name) &&
            !(klen == 12 && memcmp(q0 + 1, "__metadata__", 12) == 0)) {
            const char *doff = strstr(after, "\"data_offsets\"");
            if (doff && doff < obj_end) {
                const char *br = strchr(doff, '[');
                if (br && br < obj_end) {
                    unsigned long long o0 = 0, o1 = 0;
                    if (sscanf(br + 1, " %llu , %llu", &o0, &o1) == 2 && o1 >= o0) {
                        sf_entry_t *e = &sf->entries[sf->count++];
                        memcpy(e->name, q0 + 1, klen);
                        e->name[klen] = '\0';
                        e->offset = (size_t)o0;
                        e->nbytes = (size_t)(o1 - o0);
                    }
                }
            }
        }
        p = obj_end + 1;
    }
    return 0;
}

static void sf_close(sf_file_t *sf) {
    if (sf->mapped) { munmap(sf->mapped, sf->file_size); sf->mapped = NULL; }
}

static const void *sf_get(const sf_file_t *sf, const char *name, size_t *out_bytes) {
    for (uint32_t i = 0; i < sf->count; ++i) {
        if (strcmp(sf->entries[i].name, name) == 0) {
            if (out_bytes) *out_bytes = sf->entries[i].nbytes;
            return (const uint8_t *)sf->mapped + sf->data_base + sf->entries[i].offset;
        }
    }
    return NULL;
}

/* =========================================================================
 * Runtime Structures
 * ========================================================================= */

static const uint32_t FLINT_TAP_IDS[FLINT_NUM_TAPS] = {5, 15, 26, 36, 46};
static const uint32_t FLINT_EOS_IDS[4] = {150001, 150003, 150005, 150018};
static const uint32_t PREFILL_CHUNK = 2048;
static const uint32_t SWA_RING_SLOTS = 1600;
static const uint32_t DECODE_SPLITS_SWA  = 8;
static const uint32_t DECODE_SPLITS_FULL = 64;

#define FLINT_MAX_EXTRA_VOCAB 2048u
#define FLINT_RECALL_MAX_HIST 32768u

typedef struct {
    const uint16_t *input_norm;
    const uint16_t *post_norm;
    const uint16_t *attn_conv_base;
    const uint16_t *q_norm;
    const uint16_t *k_norm;
    const uint16_t *mlp_conv_base;
    /* R2-3a Q4_g64 quantized drafter projections (or BF16 pointers if q4_enabled=false) */
    flint_linear_t attn_conv_proj;
    flint_linear_t q_proj;
    flint_linear_t k_proj;
    flint_linear_t v_proj;
    flint_linear_t o_proj;
    flint_linear_t mlp_conv_proj;
    flint_linear_t gate_proj;
    flint_linear_t up_proj;
    flint_linear_t down_proj;
} dflash_layer_t;

typedef struct {
    bool enabled;
    bool q4_enabled;
    uint32_t trim_base_vocab; /* e.g., 32768 (0 = disable vocab trimming) */
    uint32_t recall_min_match;/* e.g., 8 (0 = disable context-copy Recall) */
    bool adaptive_verify;     /* shared-cost adaptive verify_m in {2,3,4,5} */
    sf_file_t sf;
    uint8_t *dev_weights;     /* compact BF16 small tensors (or full BF16 if !q4_enabled) */
    size_t dev_weight_bytes;
    uint8_t *dev_q4_pool;     /* quantized Q4_g64 DFlash2 body + draft lm_head */
    size_t dev_q4_bytes;

    flint_linear_t fc;
    flint_linear_t lm_head_q4;
    const uint16_t *hidden_norm;
    const uint16_t *norm;
    const uint16_t *hidden_proj;
    const uint16_t *pred_cb_host;
    const uint16_t *succ_cb_host;
    dflash_layer_t layers[FLINT_DFLASH_LAYERS];

    /* Per-session dynamic trimmed vocab table (base [0..trim_base_vocab) + specials + recent high IDs) */
    uint32_t h_extra_ids[FLINT_MAX_EXTRA_VOCAB];
    uint32_t extra_count;
    bool extra_dirty;
    uint8_t seen_high_bits[150144 / 8 + 8];
    uint32_t *d_extra_ids;

    uint32_t ring_cap;
    uint32_t window;
    uint32_t mask_token_id;
    uint16_t *kv_ring[FLINT_MAX_SEATS];
    uint32_t ctx_begin[FLINT_MAX_SEATS];
    uint32_t ctx_end[FLINT_MAX_SEATS];
    uint32_t *d_ctx_state;

    float *d_hidden, *d_normed, *d_dyn, *d_conv;
    float *d_q, *d_qn, *d_k, *d_kn, *d_v, *d_attn, *d_o;
    float *d_gate, *d_up, *d_act, *d_final, *d_proj, *d_logits;
    uint32_t *d_ids, *d_cand_ids;
    float *d_cand_vals;

    hipGraphExec_t graph_propose[FLINT_MAX_SEATS];
    bool graph_propose_ready[FLINT_MAX_SEATS];
} dflash_state_t;

struct flint_engine {
    flint_config_t cfg;
    sioq_gfx115x_reader_t *reader;
    sioq_reader_t *core_reader;
    uint8_t *shard_dev[SIOQ_MAX_SHARDS];
    uint32_t shard_count;
    bool zero_copy_mmap;

    const uint16_t *embed;
    const uint16_t *final_norm;
    flint_linear_t lm_head;
    flint_layer_weights_t layers[FLINT_MAX_LAYERS];

    uint32_t max_context;
    uint32_t max_seats;
    bool use_graphs;
    bool kv_q8_global;
    uint32_t kv_mode; /* 0=bf16, 1=q8, 2=q8v4, 3=fwht4 */
    bool prefill_bm64_hoisted;
    bool grammar_force;
    uint8_t weights_sha256[32];
    double load_s;

    uint8_t *seat_kv[FLINT_MAX_SEATS];
    size_t layer_k_off[FLINT_MAX_LAYERS];
    size_t layer_v_off[FLINT_MAX_LAYERS];
    size_t layer_ks_off[FLINT_MAX_LAYERS];
    size_t layer_vs_off[FLINT_MAX_LAYERS];
    size_t kv_bytes_per_seat;
    size_t swa_kv_bytes;
    size_t full_kv_bytes;
    uint32_t seat_len[FLINT_MAX_SEATS];

    void **d_seat_k_ptrs[FLINT_MAX_LAYERS];
    void **d_seat_v_ptrs[FLINT_MAX_LAYERS];
    uint16_t **d_seat_ks_ptrs[FLINT_MAX_LAYERS];
    uint16_t **d_seat_vs_ptrs[FLINT_MAX_LAYERS];

    uint32_t *d_ids;
    int32_t  *d_pos;
    uint32_t *d_argmax;
    float *d_resid, *d_x, *d_qkv, *d_qn, *d_o, *d_y, *d_shared, *d_gu, *d_act;
    float *d_router_logits;
    int32_t *d_pick;
    float *d_wts, *d_xs, *d_eg, *d_eu, *d_ea, *d_ey;
    int8_t *d_x_i8, *d_xs_i8, *d_ea_i8;
    float  *d_x_sc, *d_x_sum, *d_xs_sc, *d_xs_sum, *d_ea_sc, *d_ea_sum;
    float  *d_hint_signs;
    uint64_t hint_rot_seed;
    int32_t *d_offsets, *d_order, *d_tile_exp, *d_tile_start, *d_tile_len, *d_num_tiles;
    float *d_pm, *d_pl, *d_po, *d_logits, *d_taps;

    hipStream_t stream;

    hipGraphExec_t graph_m1[FLINT_MAX_SEATS];
    bool graph_m1_ready[FLINT_MAX_SEATS];
    hipGraphExec_t graph_m8_verify[FLINT_MAX_SEATS];
    bool graph_m8_ready[FLINT_MAX_SEATS];
    uint32_t dflash_verify_m;
    hipGraphExec_t graph_c4;
    bool graph_c4_ready;

    dflash_state_t df;
};

static bool is_eos_tok(uint32_t t) {
    return t == FLINT_EOS_IDS[0] || t == FLINT_EOS_IDS[1] ||
           t == FLINT_EOS_IDS[2] || t == FLINT_EOS_IDS[3];
}

static void init_flint_default_config(flint_config_t *c) {
    memset(c, 0, sizeof(*c));
    c->hidden = 2048; c->layers = 49; c->vocab = 150144;
    c->heads = 32; c->kv_heads = 4; c->head_dim = 128;
    c->intermediate = 6144; c->moe_intermediate = 512; c->shared_intermediate = 1024;
    c->experts = 256; c->topk = 6; c->window = 513; c->max_context = 262144;
    c->eps = 1e-6f; c->rope_theta = 10000.0f;

    static const int full_ids[] = {0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 48};
    for (uint32_t i = 0; i < c->layers; ++i) {
        c->is_sliding[i] = 1; c->use_rope[i] = 1; c->is_moe[i] = (i >= 2) ? 1 : 0;
    }
    for (size_t j = 0; j < sizeof(full_ids) / sizeof(full_ids[0]); ++j) {
        c->is_sliding[full_ids[j]] = 0; c->use_rope[full_ids[j]] = 0;
    }
}

static int bind_sioq_bf16(const flint_engine_t *eng, const char *name, const uint16_t **out_ptr) {
    const sioq_reader_t *core = eng->zero_copy_mmap ? sioq_gfx115x_reader_core(eng->reader) : eng->core_reader;
    const sioq_tensor_desc_t *desc = sioq_reader_find_tensor(core, name);
    if (!desc) { fprintf(stderr, "[flint_sioq_hip] missing tensor: %s\n", name); return -1; }
    const void *d = NULL;
    if (eng->zero_copy_mmap) {
        if (sioq_gfx115x_tensor_dev_views(eng->reader, desc, &d, NULL, NULL) != SIOQ_OK || !d) return -1;
    } else {
        d = eng->shard_dev[desc->shard_index] + desc->data_offset;
    }
    *out_ptr = (const uint16_t *)d;
    return 0;
}

static int bind_sioq_linear(flint_engine_t *eng, const char *name, flint_linear_t *lin) {
    const sioq_reader_t *core = eng->zero_copy_mmap ? sioq_gfx115x_reader_core(eng->reader) : eng->core_reader;
    const sioq_tensor_desc_t *desc = sioq_reader_find_tensor(core, name);
    if (!desc) { fprintf(stderr, "[flint_sioq_hip] missing linear: %s\n", name); return -1; }
    memset(lin, 0, sizeof(*lin));
    lin->tier = desc->tier;
    lin->rows = desc->rows;
    lin->cols = desc->cols;
    lin->num_experts = desc->num_experts;
    if ((desc->tier == (uint32_t)SIOQ_TIER_A8_PREFILL || desc->tier == (uint32_t)SIOQ_TIER_HINT4_G16) &&
        desc->rot_seed_right != 0ULL) {
        if (eng->hint_rot_seed == 0ULL) eng->hint_rot_seed = desc->rot_seed_right;
    }
    if (eng->zero_copy_mmap) {
        if (sioq_gfx115x_tensor_dev_views(eng->reader, desc, &lin->data, &lin->scales, &lin->aux) != SIOQ_OK) return -1;
    } else {
        const uint8_t *base = eng->shard_dev[desc->shard_index];
        lin->data   = desc->data_bytes  ? (const void *)(base + desc->data_offset)  : NULL;
        lin->scales = desc->scale_bytes ? (const void *)(base + desc->scale_offset) : NULL;
        lin->aux    = desc->aux_bytes   ? (const void *)(base + desc->aux_offset)   : NULL;
    }
    return 0;
}

/* =========================================================================
 * Flint-DFlash2 Init (R2-3a Q4_g64 Quant + Vocab-Trimmed Draft lm_head),
 * Absorb, Propose, and Short-Match Context-Copy Recall (HIP)
 * ========================================================================= */

static void dflash_linear_forward(const flint_linear_t *lin, const float *X, float *Out, uint32_t M, hipStream_t st) {
    if (lin->tier == 21u) {
        launch_flint_hip_linear(lin, X, Out, M, st);
    } else {
        launch_flint_hip_bf16_linear(X, (const uint16_t *)lin->data, Out, M, lin->rows, lin->cols, st);
    }
}

static void dflash_reset_vocab_table(dflash_state_t *df, uint32_t full_vocab) {
    memset(df->seen_high_bits, 0, sizeof(df->seen_high_bits));
    df->extra_count = 0;
    /* Always include all special tokens [150000..full_vocab) in the trimmed draft vocab! */
    const uint32_t sp0 = (df->trim_base_vocab < 150000u) ? 150000u : df->trim_base_vocab;
    for (uint32_t id = sp0; id < full_vocab && df->extra_count < FLINT_MAX_EXTRA_VOCAB; ++id) {
        df->h_extra_ids[df->extra_count++] = id;
        df->seen_high_bits[id >> 3u] |= (uint8_t)(1u << (id & 7u));
    }
    df->extra_dirty = true;
}

static inline void dflash_note_token(dflash_state_t *df, uint32_t tok, uint32_t full_vocab) {
    if (df->trim_base_vocab == 0u || tok < df->trim_base_vocab || tok >= full_vocab) return;
    if (df->extra_count >= FLINT_MAX_EXTRA_VOCAB) return;
    uint8_t mask = (uint8_t)(1u << (tok & 7u));
    if (!(df->seen_high_bits[tok >> 3u] & mask)) {
        df->seen_high_bits[tok >> 3u] |= mask;
        df->h_extra_ids[df->extra_count++] = tok;
        df->extra_dirty = true;
    }
}

static int dflash_init(flint_engine_t *eng, const char *dflash_dir) {
    dflash_state_t *df = &eng->df;
    memset(df, 0, sizeof(*df));
    char path[1024];
    snprintf(path, sizeof(path), "%s/model.safetensors", dflash_dir);
    if (sf_open(path, &df->sf) != 0) {
        fprintf(stderr, "[flint_sioq_hip] failed to open DFlash2: %s\n", path);
        return -1;
    }

    const char *q4_env = getenv("FLINT_DFLASH_Q4");
    df->q4_enabled = !(q4_env && strcmp(q4_env, "0") == 0);

    const char *trim_env = getenv("FLINT_DRAFT_TRIM_VOCAB");
    df->trim_base_vocab = 32768u;
    if (trim_env) {
        int tv = atoi(trim_env);
        df->trim_base_vocab = (tv <= 0) ? 0u : (uint32_t)tv;
        if (df->trim_base_vocab > eng->cfg.vocab) df->trim_base_vocab = 0u;
    }

    const char *rec_env = getenv("FLINT_RECALL_MIN_MATCH");
    df->recall_min_match = 8u;
    if (rec_env) {
        int rm = atoi(rec_env);
        df->recall_min_match = (rm <= 0) ? 0u : (uint32_t)rm;
    }

    const char *adp_env = getenv("FLINT_ADAPTIVE_VERIFY");
    df->adaptive_verify = !(adp_env && strcmp(adp_env, "0") == 0);

    /* Stage full safetensors payload to temporary GPU buffer for 3ms GPU quantization */
    size_t raw_bytes = df->sf.file_size - df->sf.data_base;
    uint8_t *d_raw = NULL;
    HIP_CHECK(hipMalloc(&d_raw, raw_bytes));
    HIP_CHECK(hipMemcpy(d_raw, (const uint8_t *)df->sf.mapped + df->sf.data_base, raw_bytes, hipMemcpyHostToDevice));

    auto get_raw = [&](const char *name, size_t *out_nb) -> const uint16_t * {
        size_t nb = 0;
        const void *hp = sf_get(&df->sf, name, &nb);
        if (!hp) { fprintf(stderr, "[dflash2_hip] missing key: %s\n", name); return NULL; }
        if (out_nb) *out_nb = nb;
        size_t rel = (size_t)((const uint8_t *)hp - ((const uint8_t *)df->sf.mapped + df->sf.data_base));
        return (const uint16_t *)(d_raw + rel);
    };

    df->pred_cb_host = (const uint16_t *)sf_get(&df->sf, "candidate_selector.predecessor_codebook", NULL);
    df->succ_cb_host = (const uint16_t *)sf_get(&df->sf, "candidate_selector.successor_codebook", NULL);
    if (!df->pred_cb_host || !df->succ_cb_host) { (void)hipFree(d_raw); return -1; }

    auto align256 = [](size_t x) -> size_t { return (x + 255u) & ~(size_t)255u; };

    if (!df->q4_enabled) {
        /* Fallback: keep full BF16 buffer resident */
        df->dev_weights = d_raw;
        df->dev_weight_bytes = raw_bytes;
        auto bind_bf = [&](const char *name, uint32_t N, uint32_t K, flint_linear_t *lin) -> int {
            const uint16_t *p = get_raw(name, NULL);
            if (!p) return -1;
            memset(lin, 0, sizeof(*lin));
            lin->tier = 0u; lin->rows = N; lin->cols = K; lin->data = p;
            return 0;
        };
        if (bind_bf("fc.weight", 2048, 10240, &df->fc) != 0) return -1;
        df->hidden_norm = get_raw("hidden_norm.weight", NULL);
        df->norm = get_raw("norm.weight", NULL);
        df->hidden_proj = get_raw("candidate_selector.hidden_projection.weight", NULL);
        for (int i = 0; i < FLINT_DFLASH_LAYERS; ++i) {
            char k[128];
            dflash_layer_t *L = &df->layers[i];
            snprintf(k, sizeof(k), "layers.%d.input_layernorm.weight", i); L->input_norm = get_raw(k, NULL);
            snprintf(k, sizeof(k), "layers.%d.post_attention_layernorm.weight", i); L->post_norm = get_raw(k, NULL);
            snprintf(k, sizeof(k), "layers.%d.attention_conv.base_kernel", i); L->attn_conv_base = get_raw(k, NULL);
            snprintf(k, sizeof(k), "layers.%d.self_attn.q_norm.weight", i); L->q_norm = get_raw(k, NULL);
            snprintf(k, sizeof(k), "layers.%d.self_attn.k_norm.weight", i); L->k_norm = get_raw(k, NULL);
            snprintf(k, sizeof(k), "layers.%d.mlp_conv.base_kernel", i); L->mlp_conv_base = get_raw(k, NULL);
            snprintf(k, sizeof(k), "layers.%d.attention_conv.kernel_projection.weight", i); if (bind_bf(k, 512, 2048, &L->attn_conv_proj) != 0) return -1;
            snprintf(k, sizeof(k), "layers.%d.self_attn.q_proj.weight", i); if (bind_bf(k, 4096, 2048, &L->q_proj) != 0) return -1;
            snprintf(k, sizeof(k), "layers.%d.self_attn.k_proj.weight", i); if (bind_bf(k, 1024, 2048, &L->k_proj) != 0) return -1;
            snprintf(k, sizeof(k), "layers.%d.self_attn.v_proj.weight", i); if (bind_bf(k, 1024, 2048, &L->v_proj) != 0) return -1;
            snprintf(k, sizeof(k), "layers.%d.self_attn.o_proj.weight", i); if (bind_bf(k, 2048, 4096, &L->o_proj) != 0) return -1;
            snprintf(k, sizeof(k), "layers.%d.mlp_conv.kernel_projection.weight", i); if (bind_bf(k, 512, 2048, &L->mlp_conv_proj) != 0) return -1;
            snprintf(k, sizeof(k), "layers.%d.mlp.gate_proj.weight", i); if (bind_bf(k, 6144, 2048, &L->gate_proj) != 0) return -1;
            snprintf(k, sizeof(k), "layers.%d.mlp.up_proj.weight", i); if (bind_bf(k, 6144, 2048, &L->up_proj) != 0) return -1;
            snprintf(k, sizeof(k), "layers.%d.mlp.down_proj.weight", i); if (bind_bf(k, 2048, 6144, &L->down_proj) != 0) return -1;
        }
    } else {
        /* R2-3a: Compact BF16 small tensors (~1.2 MiB) + GPU-quantized Q4_g64 DFlash2 body (174.4 MiB) + Q4_g64 draft lm_head (173.0 MiB)! */
        df->dev_weight_bytes = 4ULL * 1024ULL * 1024ULL;
        HIP_CHECK(hipMalloc(&df->dev_weights, df->dev_weight_bytes));
        size_t sm_off = 0;
        auto copy_small = [&](const char *name) -> const uint16_t * {
            size_t nb = 0;
            const uint16_t *src = get_raw(name, &nb);
            if (!src || sm_off + nb > df->dev_weight_bytes) return NULL;
            uint16_t *dst = (uint16_t *)(df->dev_weights + sm_off);
            (void)hipMemcpyAsync(dst, src, nb, hipMemcpyDeviceToDevice, eng->stream);
            sm_off = align256(sm_off + nb);
            return dst;
        };

        auto q4_bytes = [&](uint32_t N, uint32_t K) -> size_t {
            return align256((size_t)N * (K >> 1u)) + align256((size_t)N * (K >> 6u) * 4u);
        };
        size_t pool_sz = q4_bytes(2048, 10240)
            + (size_t)FLINT_DFLASH_LAYERS * (
                q4_bytes(512, 2048) + q4_bytes(4096, 2048) + q4_bytes(1024, 2048) +
                q4_bytes(1024, 2048) + q4_bytes(2048, 4096) + q4_bytes(512, 2048) +
                q4_bytes(6144, 2048) + q4_bytes(6144, 2048) + q4_bytes(2048, 6144))
            + q4_bytes(eng->cfg.vocab, eng->cfg.hidden) + 4096u;
        df->dev_q4_bytes = pool_sz;
        HIP_CHECK(hipMalloc(&df->dev_q4_pool, pool_sz));
        size_t q4_off = 0;

        auto quant_bf = [&](const char *name, uint32_t N, uint32_t K, flint_linear_t *lin) -> int {
            const uint16_t *src = get_raw(name, NULL);
            if (!src) return -1;
            uint8_t  *codes = df->dev_q4_pool + q4_off; q4_off = align256(q4_off + (size_t)N * (K >> 1u));
            uint32_t *sb    = (uint32_t *)(df->dev_q4_pool + q4_off); q4_off = align256(q4_off + (size_t)N * (K >> 6u) * 4u);
            hipLaunchKernelGGL(k_flint_hip_quant_bf16_to_q4_g64, dim3(N, K >> 6u), dim3(32), 0, eng->stream,
                               src, codes, sb, N, K);
            memset(lin, 0, sizeof(*lin));
            lin->tier = 21u; lin->rows = N; lin->cols = K; lin->data = codes; lin->scales = sb;
            return 0;
        };

        df->hidden_norm = copy_small("hidden_norm.weight");
        df->norm = copy_small("norm.weight");
        df->hidden_proj = copy_small("candidate_selector.hidden_projection.weight");
        if (!df->hidden_norm || !df->norm || !df->hidden_proj) { (void)hipFree(d_raw); return -1; }
        if (quant_bf("fc.weight", 2048, 10240, &df->fc) != 0) { (void)hipFree(d_raw); return -1; }

        for (int i = 0; i < FLINT_DFLASH_LAYERS; ++i) {
            char k[128];
            dflash_layer_t *L = &df->layers[i];
            snprintf(k, sizeof(k), "layers.%d.input_layernorm.weight", i); L->input_norm = copy_small(k);
            snprintf(k, sizeof(k), "layers.%d.post_attention_layernorm.weight", i); L->post_norm = copy_small(k);
            snprintf(k, sizeof(k), "layers.%d.attention_conv.base_kernel", i); L->attn_conv_base = copy_small(k);
            snprintf(k, sizeof(k), "layers.%d.self_attn.q_norm.weight", i); L->q_norm = copy_small(k);
            snprintf(k, sizeof(k), "layers.%d.self_attn.k_norm.weight", i); L->k_norm = copy_small(k);
            snprintf(k, sizeof(k), "layers.%d.mlp_conv.base_kernel", i); L->mlp_conv_base = copy_small(k);
            snprintf(k, sizeof(k), "layers.%d.attention_conv.kernel_projection.weight", i); if (quant_bf(k, 512, 2048, &L->attn_conv_proj) != 0) { (void)hipFree(d_raw); return -1; }
            snprintf(k, sizeof(k), "layers.%d.self_attn.q_proj.weight", i); if (quant_bf(k, 4096, 2048, &L->q_proj) != 0) { (void)hipFree(d_raw); return -1; }
            snprintf(k, sizeof(k), "layers.%d.self_attn.k_proj.weight", i); if (quant_bf(k, 1024, 2048, &L->k_proj) != 0) { (void)hipFree(d_raw); return -1; }
            snprintf(k, sizeof(k), "layers.%d.self_attn.v_proj.weight", i); if (quant_bf(k, 1024, 2048, &L->v_proj) != 0) { (void)hipFree(d_raw); return -1; }
            snprintf(k, sizeof(k), "layers.%d.self_attn.o_proj.weight", i); if (quant_bf(k, 2048, 4096, &L->o_proj) != 0) { (void)hipFree(d_raw); return -1; }
            snprintf(k, sizeof(k), "layers.%d.mlp_conv.kernel_projection.weight", i); if (quant_bf(k, 512, 2048, &L->mlp_conv_proj) != 0) { (void)hipFree(d_raw); return -1; }
            snprintf(k, sizeof(k), "layers.%d.mlp.gate_proj.weight", i); if (quant_bf(k, 6144, 2048, &L->gate_proj) != 0) { (void)hipFree(d_raw); return -1; }
            snprintf(k, sizeof(k), "layers.%d.mlp.up_proj.weight", i); if (quant_bf(k, 6144, 2048, &L->up_proj) != 0) { (void)hipFree(d_raw); return -1; }
            snprintf(k, sizeof(k), "layers.%d.mlp.down_proj.weight", i); if (quant_bf(k, 2048, 6144, &L->down_proj) != 0) { (void)hipFree(d_raw); return -1; }
            if (!L->input_norm || !L->post_norm || !L->attn_conv_base || !L->mlp_conv_base) { (void)hipFree(d_raw); return -1; }
        }

        /* Requantize Q6_g64 or HINT8 target lm_head -> Q4_g64 draft lm_head (target lm_head untouched = 0-byte parity!) */
        if (eng->lm_head.tier == 22u || eng->lm_head.tier == (uint32_t)SIOQ_TIER_A8_PREFILL) {
            const uint32_t V = eng->cfg.vocab, H = eng->cfg.hidden;
            uint8_t  *lcodes = df->dev_q4_pool + q4_off; q4_off = align256(q4_off + (size_t)V * (H >> 1u));
            uint32_t *lsb    = (uint32_t *)(df->dev_q4_pool + q4_off); q4_off = align256(q4_off + (size_t)V * (H >> 6u) * 4u);
            if (eng->lm_head.tier == 22u) {
                hipLaunchKernelGGL(k_flint_hip_requant_q6_to_q4_g64, dim3(V, H >> 6u), dim3(32), 0, eng->stream,
                                   (const uint8_t *)eng->lm_head.data, (const uint32_t *)eng->lm_head.scales,
                                   lcodes, lsb, V, H);
            } else {
                hipLaunchKernelGGL(k_flint_hip_requant_hint8_to_q4_g64, dim3(V, H >> 7u), dim3(32), 0, eng->stream,
                                   (const int8_t *)eng->lm_head.data, (const uint16_t *)eng->lm_head.scales,
                                   eng->d_hint_signs, lcodes, lsb, V, H);
            }
            memset(&df->lm_head_q4, 0, sizeof(df->lm_head_q4));
            df->lm_head_q4.tier = 21u; df->lm_head_q4.rows = V; df->lm_head_q4.cols = H;
            df->lm_head_q4.data = lcodes; df->lm_head_q4.scales = lsb;
        }
        HIP_CHECK(hipStreamSynchronize(eng->stream));
        (void)hipFree(d_raw);
    }

    df->window = 2048; df->ring_cap = 2064; df->mask_token_id = 150019;
    const size_t ring_elems = (size_t)FLINT_DFLASH_LAYERS * 2u * df->ring_cap * 1024u;
    for (uint32_t s = 0; s < eng->max_seats; ++s) {
        HIP_CHECK(hipMalloc(&df->kv_ring[s], ring_elems * sizeof(uint16_t)));
    }
    HIP_CHECK(hipMalloc(&df->d_ctx_state, 2 * sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&df->d_extra_ids, FLINT_MAX_EXTRA_VOCAB * sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&df->d_hidden, (size_t)PREFILL_CHUNK * 2048 * sizeof(float)));
    HIP_CHECK(hipMalloc(&df->d_normed, (size_t)PREFILL_CHUNK * 2048 * sizeof(float)));
    HIP_CHECK(hipMalloc(&df->d_dyn, 8ULL * 512 * sizeof(float)));
    HIP_CHECK(hipMalloc(&df->d_conv, 8ULL * 2048 * sizeof(float)));
    HIP_CHECK(hipMalloc(&df->d_q, 8ULL * 4096 * sizeof(float)));
    HIP_CHECK(hipMalloc(&df->d_qn, 8ULL * 4096 * sizeof(float)));
    HIP_CHECK(hipMalloc(&df->d_k, (size_t)PREFILL_CHUNK * 1024 * sizeof(float)));
    HIP_CHECK(hipMalloc(&df->d_kn, 8ULL * 1024 * sizeof(float)));
    HIP_CHECK(hipMalloc(&df->d_v, (size_t)PREFILL_CHUNK * 1024 * sizeof(float)));
    HIP_CHECK(hipMalloc(&df->d_attn, 8ULL * 4096 * sizeof(float)));
    HIP_CHECK(hipMalloc(&df->d_o, 8ULL * 2048 * sizeof(float)));
    HIP_CHECK(hipMalloc(&df->d_gate, 8ULL * 6144 * sizeof(float)));
    HIP_CHECK(hipMalloc(&df->d_up, 8ULL * 6144 * sizeof(float)));
    HIP_CHECK(hipMalloc(&df->d_act, 8ULL * 6144 * sizeof(float)));
    HIP_CHECK(hipMalloc(&df->d_final, 7ULL * 2048 * sizeof(float)));
    HIP_CHECK(hipMalloc(&df->d_proj, 7ULL * 256 * sizeof(float)));
    HIP_CHECK(hipMalloc(&df->d_logits, 7ULL * eng->cfg.vocab * sizeof(float)));
    HIP_CHECK(hipMalloc(&df->d_ids, 8 * sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&df->d_cand_ids, 7 * 16 * sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&df->d_cand_vals, 7 * 16 * sizeof(float)));
    dflash_reset_vocab_table(df, eng->cfg.vocab);
    df->enabled = true;
    return 0;
}

static void dflash_absorb(flint_engine_t *eng, uint32_t seat,
                          const float *d_taps, uint32_t n_rows, uint32_t start_pos) {
    dflash_state_t *df = &eng->df;
    if (!df->enabled || n_rows == 0) return;
    hipStream_t st = eng->stream;

    dflash_linear_forward(&df->fc, d_taps, df->d_hidden, n_rows, st);
    hipLaunchKernelGGL(k_flint_hip_rms_norm, dim3(n_rows), dim3(256), 0, st,
                       df->d_hidden, df->hidden_norm, df->d_normed, n_rows, 2048, eng->cfg.eps);

    const size_t layer_stride = (size_t)2u * df->ring_cap * 1024u;
    const size_t v_off = (size_t)df->ring_cap * 1024u;
    for (int l = 0; l < FLINT_DFLASH_LAYERS; ++l) {
        const dflash_layer_t *L = &df->layers[l];
        uint16_t *k_ring = df->kv_ring[seat] + (size_t)l * layer_stride;
        uint16_t *v_ring = k_ring + v_off;

        dflash_linear_forward(&L->k_proj, df->d_normed, df->d_k, n_rows, st);
        hipLaunchKernelGGL(k_dflash2_hip_norm_rope, dim3(8, n_rows), dim3(32), 0, st,
                           df->d_k, L->k_norm, (float *)NULL, k_ring, (const uint32_t *)NULL, n_rows, 8, 128,
                           start_pos, df->ring_cap, eng->cfg.eps, eng->cfg.rope_theta);

        dflash_linear_forward(&L->v_proj, df->d_normed, df->d_v, n_rows, st);
        hipLaunchKernelGGL(k_dflash2_hip_write_v_ring, dim3((1024 + 255) / 256, n_rows), dim3(256), 0, st,
                           df->d_v, v_ring, n_rows, 1024, start_pos, df->ring_cap);
    }

    if (df->ctx_end[seat] == 0 && start_pos > 0) df->ctx_begin[seat] = start_pos;
    df->ctx_end[seat] = start_pos + n_rows;
    if (df->ctx_end[seat] > df->window && df->ctx_end[seat] - df->window > df->ctx_begin[seat]) {
        df->ctx_begin[seat] = df->ctx_end[seat] - df->window;
    }
}

static inline float host_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16u;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static void launch_flint_hip_linear_prefill(
    flint_engine_t *eng, const flint_linear_t *lin, const float *X, float *Out,
    uint32_t M, bool reuse_xi8, hipStream_t st);

static void encode_dflash_propose(flint_engine_t *eng, uint32_t seat,
                                  uint32_t num_drafts, bool use_trim_vocab) {
    dflash_state_t *df = &eng->df;
    hipStream_t st = eng->stream;
    const uint32_t B = FLINT_DFLASH_BLOCK;
    const size_t layer_stride = (size_t)2u * df->ring_cap * 1024u;
    const size_t v_off = (size_t)df->ring_cap * 1024u;
    const float scale = 1.0f / sqrtf(128.0f);

    hipLaunchKernelGGL(k_flint_hip_embed_bf16, dim3(2048 / 256, B), dim3(256), 0, st,
                       df->d_ids, eng->embed, df->d_hidden, B, 2048);

    for (int l = 0; l < FLINT_DFLASH_LAYERS; ++l) {
        const dflash_layer_t *L = &df->layers[l];
        const uint16_t *k_ring = df->kv_ring[seat] + (size_t)l * layer_stride;
        const uint16_t *v_ring = k_ring + v_off;

        hipLaunchKernelGGL(k_flint_hip_rms_norm, dim3(B), dim3(256), 0, st,
                           df->d_hidden, L->input_norm, df->d_normed, B, 2048, eng->cfg.eps);
        dflash_linear_forward(&L->attn_conv_proj, df->d_normed, df->d_dyn, B, st);
        hipLaunchKernelGGL(k_dflash2_hip_conv, dim3(2048 / 256, B), dim3(256), 0, st,
                           df->d_normed, df->d_dyn, L->attn_conv_base, (const float *)NULL, df->d_conv, B, 2048, 16, B, 0);

        dflash_linear_forward(&L->q_proj, df->d_conv, df->d_q, B, st);
        dflash_linear_forward(&L->k_proj, df->d_conv, df->d_k, B, st);
        dflash_linear_forward(&L->v_proj, df->d_conv, df->d_v, B, st);

        hipLaunchKernelGGL(k_dflash2_hip_norm_rope, dim3(32, B), dim3(32), 0, st,
                           df->d_q, L->q_norm, df->d_qn, (uint16_t *)NULL, df->d_ctx_state, B, 32, 128, 0, 0, eng->cfg.eps, eng->cfg.rope_theta);
        hipLaunchKernelGGL(k_dflash2_hip_norm_rope, dim3(8, B), dim3(32), 0, st,
                           df->d_k, L->k_norm, df->d_kn, (uint16_t *)NULL, df->d_ctx_state, B, 8, 128, 0, 0, eng->cfg.eps, eng->cfg.rope_theta);

        hipLaunchKernelGGL(k_dflash2_hip_attend, dim3(8, B), dim3(128), 0, st,
                           df->d_qn, df->d_kn, df->d_v, k_ring, v_ring, df->d_ctx_state, df->d_attn,
                           B, 32, 8, df->ring_cap, df->window, scale);

        dflash_linear_forward(&L->o_proj, df->d_attn, df->d_o, B, st);
        hipLaunchKernelGGL(k_dflash2_hip_conv, dim3(2048 / 256, B), dim3(256), 0, st,
                           df->d_o, df->d_dyn, L->attn_conv_base, df->d_hidden, df->d_hidden, B, 2048, 16, B, 1);

        hipLaunchKernelGGL(k_flint_hip_rms_norm, dim3(B), dim3(256), 0, st,
                           df->d_hidden, L->post_norm, df->d_normed, B, 2048, eng->cfg.eps);
        dflash_linear_forward(&L->mlp_conv_proj, df->d_normed, df->d_dyn, B, st);
        hipLaunchKernelGGL(k_dflash2_hip_conv, dim3(2048 / 256, B), dim3(256), 0, st,
                           df->d_normed, df->d_dyn, L->mlp_conv_base, (const float *)NULL, df->d_conv, B, 2048, 16, B, 0);

        dflash_linear_forward(&L->gate_proj, df->d_conv, df->d_gate, B, st);
        dflash_linear_forward(&L->up_proj, df->d_conv, df->d_up, B, st);
        hipLaunchKernelGGL(k_flint_hip_swiglu_pair, dim3(6144 / 256, B), dim3(256), 0, st,
                           df->d_gate, df->d_up, df->d_act, B, 6144);
        dflash_linear_forward(&L->down_proj, df->d_act, df->d_o, B, st);
        hipLaunchKernelGGL(k_dflash2_hip_conv, dim3(2048 / 256, B), dim3(256), 0, st,
                           df->d_o, df->d_dyn, L->mlp_conv_base, df->d_hidden, df->d_hidden, B, 2048, 16, B, 1);
    }

    /* Project ONLY the num_drafts rows needed for this round! */
    const uint32_t ND = (num_drafts >= 1u && num_drafts <= 7u) ? num_drafts : 7u;
    hipLaunchKernelGGL(k_flint_hip_rms_norm, dim3(ND), dim3(256), 0, st,
                       df->d_hidden + 2048, df->norm, df->d_final, ND, 2048, eng->cfg.eps);
    uint32_t active_vocab = eng->cfg.vocab;
    if (df->lm_head_q4.tier == 21u) {
        if (use_trim_vocab && df->trim_base_vocab > 0u) {
            active_vocab = df->trim_base_vocab + df->extra_count;
            launch_flint_hip_q4_indexed_lmhead(
                df->d_final, (const uint8_t *)df->lm_head_q4.data, (const uint32_t *)df->lm_head_q4.scales,
                df->d_extra_ids, df->d_logits, ND, df->trim_base_vocab, active_vocab, 2048, st);
        } else {
            launch_flint_hip_q4_indexed_lmhead(
                df->d_final, (const uint8_t *)df->lm_head_q4.data, (const uint32_t *)df->lm_head_q4.scales,
                df->d_extra_ids, df->d_logits, ND, eng->cfg.vocab, eng->cfg.vocab, 2048, st);
        }
    } else {
        launch_flint_hip_linear_prefill(eng, &eng->lm_head, df->d_final, df->d_logits, ND, false, st);
    }
    launch_flint_hip_bf16_linear(df->d_final, df->hidden_proj, df->d_proj, ND, 256, 2048, st);
    hipLaunchKernelGGL(k_dflash2_hip_topk16_fast, dim3(ND), dim3(1024), 0, st,
                       df->d_logits, df->d_cand_ids, df->d_cand_vals, active_vocab);
}

static int dflash_propose_chain(flint_engine_t *eng, uint32_t seat,
                                uint32_t anchor, uint32_t num_drafts,
                                bool use_trim_vocab, uint32_t out_draft[7]) {
    dflash_state_t *df = &eng->df;
    hipStream_t st = eng->stream;
    const uint32_t ND = (num_drafts >= 1u && num_drafts <= 7u) ? num_drafts : 7u;
    uint32_t h_ids[8];
    h_ids[0] = anchor;
    for (int i = 1; i < 8; ++i) h_ids[i] = df->mask_token_id;
    uint32_t h_ctx[2] = {df->ctx_begin[seat], df->ctx_end[seat]};
    HIP_CHECK(hipMemcpyAsync(df->d_ids, h_ids, sizeof(h_ids), hipMemcpyHostToDevice, st));
    HIP_CHECK(hipMemcpyAsync(df->d_ctx_state, h_ctx, sizeof(h_ctx), hipMemcpyHostToDevice, st));
    if (use_trim_vocab && df->trim_base_vocab > 0u && df->extra_dirty && df->extra_count > 0u) {
        HIP_CHECK(hipMemcpyAsync(df->d_extra_ids, df->h_extra_ids, df->extra_count * sizeof(uint32_t), hipMemcpyHostToDevice, st));
        df->extra_dirty = false;
    }

    encode_dflash_propose(eng, seat, ND, use_trim_vocab);

    uint32_t h_cids[7 * 16];
    float h_cvals[7 * 16];
    float h_proj[7 * 256];
    HIP_CHECK(hipMemcpyAsync(h_cids, df->d_cand_ids, (size_t)ND * 16u * sizeof(uint32_t), hipMemcpyDeviceToHost, st));
    HIP_CHECK(hipMemcpyAsync(h_cvals, df->d_cand_vals, (size_t)ND * 16u * sizeof(float), hipMemcpyDeviceToHost, st));
    HIP_CHECK(hipMemcpyAsync(h_proj, df->d_proj, (size_t)ND * 256u * sizeof(float), hipMemcpyDeviceToHost, st));
    HIP_CHECK(hipStreamSynchronize(st));

    const bool remap = (use_trim_vocab && df->trim_base_vocab > 0u && df->lm_head_q4.tier == 21u);
    uint32_t parent = anchor;
    for (uint32_t d = 0u; d < ND; ++d) {
        const uint16_t *p_row = df->pred_cb_host + (size_t)parent * FLINT_DFLASH_RANK;
        const float *proj_row = h_proj + d * FLINT_DFLASH_RANK;
        float weighted_p[FLINT_DFLASH_RANK];
        for (int r = 0; r < FLINT_DFLASH_RANK; ++r) weighted_p[r] = host_bf16_to_f32(p_row[r]) * proj_row[r];
        double best_sc = -1e30;
        uint32_t best_tok = 0u;
        for (int i = 0; i < 16; ++i) {
            uint32_t raw_id = h_cids[d * 16u + i];
            uint32_t tok = (remap && raw_id >= df->trim_base_vocab) ? df->h_extra_ids[raw_id - df->trim_base_vocab] : raw_id;
            if (i == 0) best_tok = tok;
            const uint16_t *s_row = df->succ_cb_host + (size_t)tok * FLINT_DFLASH_RANK;
            double edge = 0.0;
            for (int r = 0; r < FLINT_DFLASH_RANK; ++r) edge += (double)weighted_p[r] * (double)host_bf16_to_f32(s_row[r]);
            double sc = (double)h_cvals[d * 16u + i] + 0.6 * edge;
            if (sc > best_sc) { best_sc = sc; best_tok = tok; }
        }
        out_draft[d] = best_tok;
        parent = best_tok;
    }
    return 0;
}

/* =========================================================================
 * SiOQ v0.8 O(1) SamLookup Suffix Automaton + gufo #1855 Grammar-Forced Verify
 *   - Replaces O(N) scan with O(1) incremental 4-gram hash-indexed suffix lookup
 *     (< 5 us even at 131K tokens, zero GPU DRAM cost!)
 *   - Also checks deterministic Flint XML tool-call structural transitions!
 * ========================================================================= */

#define FLINT_SAM_BUCKETS 65536u
#define FLINT_SAM_MASK    (FLINT_SAM_BUCKETS - 1u)

typedef struct {
    uint32_t *hist;
    int32_t  *head; /* [FLINT_SAM_BUCKETS] latest end-pos of 4-gram */
    int32_t  *prev; /* [cap] previous occurrence link */
    uint32_t len;
    uint32_t cap;
} flint_sam_t;

static inline uint32_t sam_hash4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    uint64_t h = 14695981039346656037ULL;
    h = (h ^ a) * 1099511628211ULL;
    h = (h ^ b) * 1099511628211ULL;
    h = (h ^ c) * 1099511628211ULL;
    h = (h ^ d) * 1099511628211ULL;
    return (uint32_t)((h ^ (h >> 32)) & FLINT_SAM_MASK);
}

static void sam_init(flint_sam_t *sam, uint32_t cap) {
    memset(sam, 0, sizeof(*sam));
    if (cap < 64u) cap = 64u;
    sam->hist = (uint32_t *)malloc((size_t)cap * sizeof(uint32_t));
    sam->head = (int32_t *)malloc((size_t)FLINT_SAM_BUCKETS * sizeof(int32_t));
    sam->prev = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
    if (!sam->hist || !sam->head || !sam->prev) {
        free(sam->hist); free(sam->head); free(sam->prev);
        memset(sam, 0, sizeof(*sam));
        return;
    }
    memset(sam->head, -1, (size_t)FLINT_SAM_BUCKETS * sizeof(int32_t));
    sam->cap = cap;
    sam->len = 0u;
}

static void sam_free(flint_sam_t *sam) {
    free(sam->hist); free(sam->head); free(sam->prev);
    memset(sam, 0, sizeof(*sam));
}

static inline void sam_push(flint_sam_t *sam, uint32_t tok) {
    if (!sam->hist || sam->len >= sam->cap) return;
    const uint32_t pos = sam->len++;
    sam->hist[pos] = tok;
    if (pos >= 3u) {
        const uint32_t b = sam_hash4(sam->hist[pos - 3u], sam->hist[pos - 2u], sam->hist[pos - 1u], tok);
        sam->prev[pos] = sam->head[b];
        sam->head[b] = (int32_t)pos;
    } else {
        sam->prev[pos] = -1;
    }
}

static uint32_t sam_lookup_propose(const flint_sam_t *sam, uint32_t min_match,
                                   uint32_t max_draft, uint32_t out_draft[7]) {
    if (!sam->hist || min_match < 4u || sam->len < min_match + 2u) return 0u;
    const uint32_t cur = sam->len - 1u;
    const uint32_t b = sam_hash4(sam->hist[cur - 3u], sam->hist[cur - 2u], sam->hist[cur - 1u], sam->hist[cur]);
    /* Skip head[b] itself (which is cur) and walk at most 16 chain entries -> strict O(1) < 2 us! */
    int32_t pos = sam->prev[cur];
    for (int steps = 0; pos >= (int32_t)(min_match - 1u) && steps < 16; ++steps, pos = sam->prev[pos]) {
        if (sam->hist[pos] == sam->hist[cur] &&
            sam->hist[pos - 1] == sam->hist[cur - 1] &&
            sam->hist[pos - 2] == sam->hist[cur - 2] &&
            sam->hist[pos - 3] == sam->hist[cur - 3]) {
            bool ok = true;
            for (uint32_t j = 4u; j < min_match; ++j) {
                if (sam->hist[(uint32_t)pos - j] != sam->hist[cur - j]) { ok = false; break; }
            }
            if (ok) {
                uint32_t avail = cur - (uint32_t)pos;
                uint32_t nd = (avail < max_draft) ? avail : max_draft;
                for (uint32_t k = 0u; k < nd; ++k) out_draft[k] = sam->hist[(uint32_t)pos + 1u + k];
                return nd;
            }
        }
    }
    return 0u;
}

/* gufo #1855 Grammar-Forced Structural Propose for Flint XML tool-calling tags:
 * Flint special IDs: <tool_call>=150008, </tool_call>=150009, <arg_key>=150010, </arg_key>=150011,
 * <arg_value>=150012, </arg_value>=150013 -> deterministic </arg_key> -> <arg_value> transition! */
static uint32_t grammar_try_propose(const flint_sam_t *sam, uint32_t max_draft, uint32_t out_draft[7]) {
    if (!sam->hist || sam->len < 2u || max_draft < 1u) return 0u;
    const uint32_t last = sam->hist[sam->len - 1u];
    if (last == 150011u /* </arg_key> */) {
        out_draft[0] = 150012u; /* <arg_value> is 100% grammar-forced! */
        return 1u;
    }
    return 0u;
}

/* =========================================================================
 * Core Flint 1.1 Forward Pass (HIP Wave32 + SiOQ v0.8 Hoisted BM=64 iu8)
 * ========================================================================= */

static void launch_flint_hip_linear_prefill(
    flint_engine_t *eng, const flint_linear_t *lin, const float *X, float *Out,
    uint32_t M, bool reuse_xi8, hipStream_t st) {
    if (lin->tier == (uint32_t)SIOQ_TIER_A8_PREFILL /* HINT8 */) {
        if (!reuse_xi8) {
            const uint32_t n_blk = lin->cols >> 7u;
            hipLaunchKernelGGL(k_flint_hip_fwht128_quant_i8, dim3((n_blk + 3u) / 4u, M), dim3(128), 0, st,
                               X, eng->d_hint_signs, eng->d_x_i8, eng->d_x_sc, M, lin->cols);
        }
        if (M == 1u) {
            hipLaunchKernelGGL(k_flint_hip_hint8_decode_m<1>, dim3((lin->rows + 3u) / 4u), dim3(128), 0, st,
                               eng->d_x_i8, eng->d_x_sc, (const int8_t *)lin->data, (const uint16_t *)lin->scales,
                               Out, M, lin->rows, lin->cols);
        } else if (M == 2u) {
            hipLaunchKernelGGL(k_flint_hip_hint8_decode_m<2>, dim3((lin->rows + 3u) / 4u), dim3(128), 0, st,
                               eng->d_x_i8, eng->d_x_sc, (const int8_t *)lin->data, (const uint16_t *)lin->scales,
                               Out, M, lin->rows, lin->cols);
        } else if (M == 3u) {
            hipLaunchKernelGGL(k_flint_hip_hint8_decode_m<3>, dim3((lin->rows + 3u) / 4u), dim3(128), 0, st,
                               eng->d_x_i8, eng->d_x_sc, (const int8_t *)lin->data, (const uint16_t *)lin->scales,
                               Out, M, lin->rows, lin->cols);
        } else if (M == 4u) {
            hipLaunchKernelGGL(k_flint_hip_hint8_decode_m<4>, dim3((lin->rows + 3u) / 4u), dim3(128), 0, st,
                               eng->d_x_i8, eng->d_x_sc, (const int8_t *)lin->data, (const uint16_t *)lin->scales,
                               Out, M, lin->rows, lin->cols);
        } else if (M == 5u) {
            hipLaunchKernelGGL(k_flint_hip_hint8_decode_m<5>, dim3((lin->rows + 3u) / 4u), dim3(128), 0, st,
                               eng->d_x_i8, eng->d_x_sc, (const int8_t *)lin->data, (const uint16_t *)lin->scales,
                               Out, M, lin->rows, lin->cols);
        } else if (M <= 8u) {
            hipLaunchKernelGGL(k_flint_hip_hint8_decode_m<8>, dim3((lin->rows + 3u) / 4u), dim3(128), 0, st,
                               eng->d_x_i8, eng->d_x_sc, (const int8_t *)lin->data, (const uint16_t *)lin->scales,
                               Out, M, lin->rows, lin->cols);
        } else if (M <= 16u) {
            hipLaunchKernelGGL(k_flint_hip_hint8_m16_iu8_wmma, dim3((lin->rows + 63u) / 64u), dim3(128), 0, st,
                               eng->d_x_i8, eng->d_x_sc, (const int8_t *)lin->data, (const uint16_t *)lin->scales,
                               Out, M, lin->rows, lin->cols);
        } else {
            hipLaunchKernelGGL(k_flint_hip_hint8_prefill_iu8_wmma,
                               dim3((lin->rows + 63u) / 64u, (M + 63u) / 64u), dim3(128), 0, st,
                               eng->d_x_i8, eng->d_x_sc, (const int8_t *)lin->data, (const uint16_t *)lin->scales,
                               Out, M, lin->rows, lin->cols);
        }
        return;
    }
    if (M >= 64u && lin->tier == 22u && (g_flint_prefill_iu8 & 1) && eng->prefill_bm64_hoisted) {
        if (!reuse_xi8) {
            const uint32_t ng = lin->cols >> 6u;
            hipLaunchKernelGGL(k_flint_hip_quant_x_i8_g64, dim3((ng + 7u) / 8u, M), dim3(256), 0, st,
                               X, eng->d_x_i8, eng->d_x_sc, eng->d_x_sum, M, lin->cols);
        }
        hipLaunchKernelGGL(k_flint_hip_q6_prefill_hoisted_iu8_wmma,
                           dim3((lin->rows + 63u) / 64u, (M + 63u) / 64u), dim3(128), 0, st,
                           eng->d_x_i8, eng->d_x_sc, eng->d_x_sum,
                           (const uint8_t *)lin->data, (const uint32_t *)lin->scales,
                           Out, M, lin->rows, lin->cols);
        return;
    }
    launch_flint_hip_linear(lin, X, Out, M, st);
}

static void encode_flint_forward(
    flint_engine_t *eng, uint32_t seat, bool multi_seat, uint32_t M,
    uint32_t prefill_pos, bool collect_taps, bool compute_all_logits, bool do_argmax) {
    const flint_config_t *c = &eng->cfg;
    hipStream_t st = eng->stream;
    const uint32_t H = c->hidden;
    const float scale = 1.0f / sqrtf((float)c->head_dim);

    hipLaunchKernelGGL(k_flint_hip_embed_bf16, dim3((H + 255u) / 256u, M), dim3(256), 0, st,
                       eng->d_ids, eng->embed, eng->d_resid, M, H);
    hipLaunchKernelGGL(k_flint_hip_rms_norm, dim3(M), dim3(256), 0, st,
                       eng->d_resid, eng->layers[0].input_norm, eng->d_x, M, H, c->eps);

    uint32_t next_tap_idx = 0;
    for (uint32_t i = 0; i < c->layers; ++i) {
        const flint_layer_weights_t *L = &eng->layers[i];
        const uint32_t ring = c->is_sliding[i] ? SWA_RING_SLOTS : 0u;
        const uint32_t window = c->is_sliding[i] ? c->window : 0u;
        const uint32_t g_kv_mode = (!c->is_sliding[i]) ? eng->kv_mode : 0u;

        launch_flint_hip_linear_prefill(eng, &L->qkv, eng->d_x, eng->d_qkv, M, false, st);
        if (g_kv_mode == 1u) {
            int8_t   *kc_q8 = multi_seat ? NULL : (int8_t *)(eng->seat_kv[seat] + eng->layer_k_off[i]);
            int8_t   *vc_q8 = multi_seat ? NULL : (int8_t *)(eng->seat_kv[seat] + eng->layer_v_off[i]);
            uint16_t *ks_f  = multi_seat ? NULL : (uint16_t *)(eng->seat_kv[seat] + eng->layer_ks_off[i]);
            uint16_t *vs_f  = multi_seat ? NULL : (uint16_t *)(eng->seat_kv[seat] + eng->layer_vs_off[i]);
            int8_t *const *kc_ptrs   = multi_seat ? (int8_t *const *)eng->d_seat_k_ptrs[i] : NULL;
            int8_t *const *vc_ptrs   = multi_seat ? (int8_t *const *)eng->d_seat_v_ptrs[i] : NULL;
            uint16_t *const *ks_ptrs = multi_seat ? eng->d_seat_ks_ptrs[i] : NULL;
            uint16_t *const *vs_ptrs = multi_seat ? eng->d_seat_vs_ptrs[i] : NULL;

            hipLaunchKernelGGL(k_flint_hip_qk_prep_q8, dim3(c->heads + c->kv_heads, M), dim3(32), 0, st,
                               eng->d_qkv, L->q_norm, L->k_norm, eng->d_qn,
                               kc_q8, vc_q8, ks_f, vs_f, kc_ptrs, vc_ptrs, ks_ptrs, vs_ptrs,
                               eng->d_pos, M, c->heads, c->kv_heads, c->head_dim, c->eps);

            if (M <= 16u) {
                const uint32_t nsplits = (!multi_seat && eng->seat_len[seat] >= 4096u) ? 40u : 16u;
                hipLaunchKernelGGL(k_flint_hip_decode_attn_split_q8, dim3(c->kv_heads, M, nsplits), dim3(256), 0, st,
                                   eng->d_qn, kc_q8, vc_q8, ks_f, vs_f, kc_ptrs, vc_ptrs, ks_ptrs, vs_ptrs,
                                   L->sinks, eng->d_pos, eng->d_pm, eng->d_pl, eng->d_po,
                                   M, c->heads, c->kv_heads, nsplits, scale);
                hipLaunchKernelGGL(k_flint_hip_decode_attn_merge, dim3(c->heads, M), dim3(128), 0, st,
                                   eng->d_pm, eng->d_pl, eng->d_po, L->sinks, eng->d_o, M, c->heads, nsplits);
            } else {
                hipLaunchKernelGGL(k_flint_hip_prefill_flash_wmma<true>, dim3((M + 15u) / 16u, c->kv_heads * 2u), dim3(128), 0, st,
                                   eng->d_qn, (const uint16_t *)NULL, (const uint16_t *)NULL,
                                   kc_q8, vc_q8, ks_f, vs_f, L->sinks, eng->d_o,
                                   M, prefill_pos, c->heads, c->kv_heads, 0u, 0u, scale);
            }
        } else if (g_kv_mode == 2u || g_kv_mode == 3u) {
            uint8_t  *kc_v4 = multi_seat ? NULL : (uint8_t *)(eng->seat_kv[seat] + eng->layer_k_off[i]);
            uint8_t  *vc_v4 = multi_seat ? NULL : (uint8_t *)(eng->seat_kv[seat] + eng->layer_v_off[i]);
            uint16_t *ks_f  = multi_seat ? NULL : (uint16_t *)(eng->seat_kv[seat] + eng->layer_ks_off[i]);
            uint16_t *vs_f  = multi_seat ? NULL : (uint16_t *)(eng->seat_kv[seat] + eng->layer_vs_off[i]);
            uint8_t *const *kc_ptrs  = multi_seat ? (uint8_t *const *)eng->d_seat_k_ptrs[i] : NULL;
            uint8_t *const *vc_ptrs  = multi_seat ? (uint8_t *const *)eng->d_seat_v_ptrs[i] : NULL;
            uint16_t *const *ks_ptrs = multi_seat ? eng->d_seat_ks_ptrs[i] : NULL;
            uint16_t *const *vs_ptrs = multi_seat ? eng->d_seat_vs_ptrs[i] : NULL;

            if (g_kv_mode == 2u) {
                hipLaunchKernelGGL(k_flint_hip_qk_prep_v4<false>, dim3(c->heads + c->kv_heads, M), dim3(32), 0, st,
                                   eng->d_qkv, L->q_norm, L->k_norm, eng->d_qn,
                                   kc_v4, vc_v4, ks_f, vs_f, kc_ptrs, vc_ptrs, ks_ptrs, vs_ptrs,
                                   eng->d_pos, M, c->heads, c->kv_heads, c->head_dim, c->eps);
            } else {
                hipLaunchKernelGGL(k_flint_hip_qk_prep_v4<true>, dim3(c->heads + c->kv_heads, M), dim3(32), 0, st,
                                   eng->d_qkv, L->q_norm, L->k_norm, eng->d_qn,
                                   kc_v4, vc_v4, ks_f, vs_f, kc_ptrs, vc_ptrs, ks_ptrs, vs_ptrs,
                                   eng->d_pos, M, c->heads, c->kv_heads, c->head_dim, c->eps);
            }

            if (M <= 16u) {
                const uint32_t nsplits = (!multi_seat && eng->seat_len[seat] >= 4096u) ? 40u : 16u;
                if (g_kv_mode == 2u) {
                    hipLaunchKernelGGL(k_flint_hip_decode_attn_split_v4<false>, dim3(c->kv_heads, M, nsplits), dim3(256), 0, st,
                                       eng->d_qn, kc_v4, vc_v4, ks_f, vs_f, kc_ptrs, vc_ptrs, ks_ptrs, vs_ptrs,
                                       L->sinks, eng->d_pos, eng->d_pm, eng->d_pl, eng->d_po,
                                       M, c->heads, c->kv_heads, nsplits, scale);
                } else {
                    hipLaunchKernelGGL(k_flint_hip_decode_attn_split_v4<true>, dim3(c->kv_heads, M, nsplits), dim3(256), 0, st,
                                       eng->d_qn, kc_v4, vc_v4, ks_f, vs_f, kc_ptrs, vc_ptrs, ks_ptrs, vs_ptrs,
                                       L->sinks, eng->d_pos, eng->d_pm, eng->d_pl, eng->d_po,
                                       M, c->heads, c->kv_heads, nsplits, scale);
                }
                hipLaunchKernelGGL(k_flint_hip_decode_attn_merge, dim3(c->heads, M), dim3(128), 0, st,
                                   eng->d_pm, eng->d_pl, eng->d_po, L->sinks, eng->d_o, M, c->heads, nsplits);
            } else {
                if (g_kv_mode == 2u) {
                    hipLaunchKernelGGL(k_flint_hip_prefill_flash_wmma_v4<false>, dim3((M + 15u) / 16u, c->kv_heads * 2u), dim3(128), 0, st,
                                       eng->d_qn, kc_v4, vc_v4, ks_f, vs_f, L->sinks, eng->d_o,
                                       M, prefill_pos, c->heads, c->kv_heads, scale);
                } else {
                    hipLaunchKernelGGL(k_flint_hip_prefill_flash_wmma_v4<true>, dim3((M + 15u) / 16u, c->kv_heads * 2u), dim3(128), 0, st,
                                       eng->d_qn, kc_v4, vc_v4, ks_f, vs_f, L->sinks, eng->d_o,
                                       M, prefill_pos, c->heads, c->kv_heads, scale);
                }
            }
        } else {
            uint16_t *kc = multi_seat ? NULL : (uint16_t *)(eng->seat_kv[seat] + eng->layer_k_off[i]);
            uint16_t *vc = multi_seat ? NULL : (uint16_t *)(eng->seat_kv[seat] + eng->layer_v_off[i]);
            uint16_t *const *kc_ptrs = multi_seat ? (uint16_t *const *)eng->d_seat_k_ptrs[i] : NULL;
            uint16_t *const *vc_ptrs = multi_seat ? (uint16_t *const *)eng->d_seat_v_ptrs[i] : NULL;

            if (M <= 16u) {
                hipLaunchKernelGGL(k_flint_hip_qk_prep, dim3(c->heads + c->kv_heads, M), dim3(32), 0, st,
                                   eng->d_qkv, L->q_norm, L->k_norm, eng->d_qn,
                                   kc, vc, kc_ptrs, vc_ptrs, eng->d_pos, 0u,
                                   M, c->heads, c->kv_heads, c->head_dim, ring, c->use_rope[i], c->eps, c->rope_theta);
                const uint32_t nsplits = c->is_sliding[i] ? DECODE_SPLITS_SWA : ((!multi_seat && eng->seat_len[seat] >= 4096u) ? DECODE_SPLITS_FULL : 16u);
                hipLaunchKernelGGL(k_flint_hip_decode_attn_split, dim3(c->kv_heads, M, nsplits), dim3(256), 0, st,
                                   eng->d_qn, kc, vc, kc_ptrs, vc_ptrs, eng->d_pos,
                                   eng->d_pm, eng->d_pl, eng->d_po,
                                   M, c->heads, c->kv_heads, ring, window, nsplits, scale);
                hipLaunchKernelGGL(k_flint_hip_decode_attn_merge, dim3(c->heads, M), dim3(128), 0, st,
                                   eng->d_pm, eng->d_pl, eng->d_po, L->sinks, eng->d_o, M, c->heads, nsplits);
            } else {
                /* Sub-chunk SWA attention to <= 1024 rows so 1024 + 513 = 1537 <= SWA_RING_SLOTS (1600),
                 * keeping the 109.38 MiB SWA ring untouched while MoE & dense GEMMs run at full M=2048! */
                const uint32_t max_sub = c->is_sliding[i] ? 1024u : M;
                const size_t qkv_stride = (size_t)(c->heads + 2u * c->kv_heads) * c->head_dim;
                const size_t q_stride   = (size_t)c->heads * c->head_dim;
                for (uint32_t off = 0u; off < M; off += max_sub) {
                    const uint32_t sub_m = (M - off < max_sub) ? (M - off) : max_sub;
                    hipLaunchKernelGGL(k_flint_hip_qk_prep, dim3(c->heads + c->kv_heads, sub_m), dim3(32), 0, st,
                                       eng->d_qkv + (size_t)off * qkv_stride, L->q_norm, L->k_norm,
                                       eng->d_qn + (size_t)off * q_stride,
                                       kc, vc, (uint16_t *const *)NULL, (uint16_t *const *)NULL, eng->d_pos, off,
                                       sub_m, c->heads, c->kv_heads, c->head_dim, ring, c->use_rope[i], c->eps, c->rope_theta);
                    hipLaunchKernelGGL(k_flint_hip_prefill_flash_wmma<false>, dim3((sub_m + 15u) / 16u, c->kv_heads * 2u), dim3(128), 0, st,
                                       eng->d_qn + (size_t)off * q_stride, kc, vc,
                                       (const int8_t *)NULL, (const int8_t *)NULL,
                                       (const uint16_t *)NULL, (const uint16_t *)NULL, L->sinks,
                                       eng->d_o + (size_t)off * q_stride,
                                       sub_m, prefill_pos + off, c->heads, c->kv_heads, ring, window, scale);
                }
            }
        }

        launch_flint_hip_linear_prefill(eng, &L->o_proj, eng->d_o, eng->d_y, M, false, st);
        hipLaunchKernelGGL(k_flint_hip_add_norm, dim3(M), dim3(256), 0, st,
                           eng->d_resid, eng->d_y, L->post_norm, eng->d_x, M, H, c->eps);

        const uint16_t *next_in_norm = (i + 1u < c->layers) ? eng->layers[i + 1u].input_norm : NULL;
        float *next_x = (i + 1u < c->layers) ? eng->d_x : NULL;

        if (!c->is_moe[i]) {
            launch_flint_hip_linear_prefill(eng, &L->dense_gu, eng->d_x, eng->d_gu, M, false, st);
            hipLaunchKernelGGL(k_flint_hip_swiglu_gu, dim3((c->intermediate + 255u) / 256u, M), dim3(256), 0, st,
                               eng->d_gu, eng->d_act, M, c->intermediate);
            launch_flint_hip_linear_prefill(eng, &L->dense_down, eng->d_act, eng->d_y, M, false, st);
            hipLaunchKernelGGL(k_flint_hip_add_norm, dim3(M), dim3(256), 0, st,
                               eng->d_resid, eng->d_y, next_in_norm, next_x, M, H, c->eps);
        } else {
            launch_flint_hip_bf16_linear(eng->d_x, L->router, eng->d_router_logits, M, c->experts, H, st);
            hipLaunchKernelGGL(k_flint_hip_route_pick, dim3(M), dim3(32), 0, st,
                               eng->d_router_logits, eng->d_pick, eng->d_wts, M, c->experts, c->topk);

            const uint32_t slots = M * c->topk;
            bool moe_shared_reuse_xi8 = false;
            if (L->exp_gate.tier == (uint32_t)SIOQ_TIER_HINT4_G16) {
                /* Rotate + INT8 quantize d_x ONCE and share across exp_gate, exp_up, AND shared_gu! */
                const uint32_t n_blk_h = H >> 7u;
                hipLaunchKernelGGL(k_flint_hip_fwht128_quant_i8, dim3((n_blk_h + 3u) / 4u, M), dim3(128), 0, st,
                                   eng->d_x, eng->d_hint_signs, eng->d_x_i8, eng->d_x_sc, M, H);
                moe_shared_reuse_xi8 = (L->shared_gu.tier == (uint32_t)SIOQ_TIER_A8_PREFILL);
                const uint32_t n_blk_e = c->moe_intermediate >> 7u;

                if (M == 1u) {
                    hipLaunchKernelGGL(k_flint_hip_moe_hint4_gate_up_swiglu_m1,
                                       dim3((c->moe_intermediate + 3u) / 4u, slots), dim3(128), 0, st,
                                       eng->d_x_i8, eng->d_x_sc, eng->d_pick,
                                       (const uint8_t *)L->exp_gate.data, (const uint32_t *)L->exp_gate.scales, (const uint16_t *)L->exp_gate.aux,
                                       (const uint8_t *)L->exp_up.data,   (const uint32_t *)L->exp_up.scales,   (const uint16_t *)L->exp_up.aux,
                                       eng->d_ea, c->moe_intermediate, H);
                    hipLaunchKernelGGL(k_flint_hip_fwht128_quant_i8, dim3((n_blk_e + 3u) / 4u, slots), dim3(128), 0, st,
                                       eng->d_ea, eng->d_hint_signs, eng->d_ea_i8, eng->d_ea_sc, slots, c->moe_intermediate);
                    hipLaunchKernelGGL(k_flint_hip_moe_hint4_down_m1_prefetch,
                                       dim3((H + 15u) / 16u, slots), dim3(128), 0, st,
                                       eng->d_ea_i8, eng->d_ea_sc, eng->d_pick,
                                       (const uint8_t *)L->exp_down.data, (const uint32_t *)L->exp_down.scales, (const uint16_t *)L->exp_down.aux,
                                       eng->d_ey, H, c->moe_intermediate);
                } else if (M <= 8u) {
                    const uint32_t max_tiles = slots;
                    hipLaunchKernelGGL(k_flint_hip_moe_build_tiles_small, dim3(1), dim3(32), 0, st,
                                       eng->d_pick, eng->d_order,
                                       eng->d_tile_exp, eng->d_tile_start, eng->d_tile_len, eng->d_num_tiles,
                                       slots);
                    hipLaunchKernelGGL(k_flint_hip_moe_hint4_grouped_gu_small,
                                       dim3((c->moe_intermediate + 3u) / 4u, max_tiles), dim3(128), 0, st,
                                       eng->d_x_i8, eng->d_x_sc, eng->d_order,
                                       (const uint8_t *)L->exp_gate.data, (const uint32_t *)L->exp_gate.scales, (const uint16_t *)L->exp_gate.aux,
                                       (const uint8_t *)L->exp_up.data,   (const uint32_t *)L->exp_up.scales,   (const uint16_t *)L->exp_up.aux,
                                       eng->d_tile_exp, eng->d_tile_start, eng->d_tile_len, eng->d_num_tiles,
                                       eng->d_ea, c->moe_intermediate, H, c->topk);
                    hipLaunchKernelGGL(k_flint_hip_fwht128_quant_i8, dim3((n_blk_e + 3u) / 4u, slots), dim3(128), 0, st,
                                       eng->d_ea, eng->d_hint_signs, eng->d_ea_i8, eng->d_ea_sc, slots, c->moe_intermediate);
                    hipLaunchKernelGGL(k_flint_hip_moe_hint4_grouped_down_small,
                                       dim3((H + 15u) / 16u, max_tiles), dim3(128), 0, st,
                                       eng->d_ea_i8, eng->d_ea_sc,
                                       (const uint8_t *)L->exp_down.data, (const uint32_t *)L->exp_down.scales, (const uint16_t *)L->exp_down.aux,
                                       eng->d_tile_exp, eng->d_tile_start, eng->d_tile_len, eng->d_num_tiles,
                                       eng->d_order, eng->d_ey, H, c->moe_intermediate);
                } else {
                    const uint32_t max_tiles = c->experts + (slots + 63u) / 64u;
                    hipLaunchKernelGGL(k_flint_hip_moe_build_tiles, dim3(1), dim3(256), 0, st,
                                       eng->d_pick, eng->d_offsets, eng->d_order,
                                       eng->d_tile_exp, eng->d_tile_start, eng->d_tile_len, eng->d_num_tiles,
                                       slots, c->experts, 64);
                    hipLaunchKernelGGL(k_flint_hip_gather_i8_rot, dim3(((H >> 4u) + 255u) / 256u, slots), dim3(256), 0, st,
                                       eng->d_x_i8, eng->d_x_sc, eng->d_order, eng->d_xs_i8, eng->d_xs_sc, slots, H, c->topk);
                    hipLaunchKernelGGL(k_flint_hip_moe_hint4_grouped_gu_m64_iu8_wmma,
                                       dim3((c->moe_intermediate + 63u) / 64u, max_tiles), dim3(128), 0, st,
                                       eng->d_xs_i8, eng->d_xs_sc,
                                       (const uint8_t *)L->exp_gate.data, (const uint32_t *)L->exp_gate.scales, (const uint16_t *)L->exp_gate.aux,
                                       (const uint8_t *)L->exp_up.data,   (const uint32_t *)L->exp_up.scales,   (const uint16_t *)L->exp_up.aux,
                                       eng->d_tile_exp, eng->d_tile_start, eng->d_tile_len, eng->d_num_tiles,
                                       eng->d_ea, c->moe_intermediate, H);
                    hipLaunchKernelGGL(k_flint_hip_fwht128_quant_i8, dim3((n_blk_e + 3u) / 4u, slots), dim3(128), 0, st,
                                       eng->d_ea, eng->d_hint_signs, eng->d_ea_i8, eng->d_ea_sc, slots, c->moe_intermediate);
                    hipLaunchKernelGGL(k_flint_hip_moe_hint4_grouped_down_m64_iu8_wmma,
                                       dim3((H + 63u) / 64u, max_tiles), dim3(128), 0, st,
                                       eng->d_ea_i8, eng->d_ea_sc,
                                       (const uint8_t *)L->exp_down.data, (const uint32_t *)L->exp_down.scales, (const uint16_t *)L->exp_down.aux,
                                       eng->d_tile_exp, eng->d_tile_start, eng->d_tile_len, eng->d_num_tiles,
                                       eng->d_order, eng->d_ey, H, c->moe_intermediate);
                }
            } else if (M == 1u) {
                hipLaunchKernelGGL(k_flint_hip_moe_q4_gate_up_swiglu_m1, dim3((c->moe_intermediate + 3u) / 4u, slots), dim3(128), 0, st,
                                   eng->d_x, eng->d_pick,
                                   (const uint8_t *)L->exp_gate.data, (const uint32_t *)L->exp_gate.scales,
                                   (const uint8_t *)L->exp_up.data, (const uint32_t *)L->exp_up.scales,
                                   eng->d_ea, c->moe_intermediate, H);
                hipLaunchKernelGGL(k_flint_hip_moe_q4_down_m1_prefetch, dim3((H + 15u) / 16u, slots), dim3(128), 0, st,
                                   eng->d_ea, eng->d_pick,
                                   (const uint8_t *)L->exp_down.data, (const uint32_t *)L->exp_down.scales,
                                   eng->d_ey, H, c->moe_intermediate);
            } else if (M <= 8u) {
                const uint32_t max_tiles = slots;
                hipLaunchKernelGGL(k_flint_hip_moe_build_tiles_small, dim3(1), dim3(32), 0, st,
                                   eng->d_pick, eng->d_order,
                                   eng->d_tile_exp, eng->d_tile_start, eng->d_tile_len, eng->d_num_tiles,
                                   slots);
                hipLaunchKernelGGL(k_flint_hip_moe_q4_grouped_gu_small, dim3((c->moe_intermediate + 3u) / 4u, max_tiles), dim3(128), 0, st,
                                   eng->d_x, eng->d_order,
                                   (const uint8_t *)L->exp_gate.data, (const uint32_t *)L->exp_gate.scales,
                                   (const uint8_t *)L->exp_up.data, (const uint32_t *)L->exp_up.scales,
                                   eng->d_tile_exp, eng->d_tile_start, eng->d_tile_len, eng->d_num_tiles,
                                   eng->d_ea, c->moe_intermediate, H, c->topk);
                hipLaunchKernelGGL(k_flint_hip_moe_q4_grouped_down_small, dim3((H + 15u) / 16u, max_tiles), dim3(128), 0, st,
                                   eng->d_ea,
                                   (const uint8_t *)L->exp_down.data, (const uint32_t *)L->exp_down.scales,
                                   eng->d_tile_exp, eng->d_tile_start, eng->d_tile_len, eng->d_num_tiles,
                                   eng->d_order, eng->d_ey, H, c->moe_intermediate);
            } else if (M <= 16u) {
                const uint32_t max_tiles = slots;
                hipLaunchKernelGGL(k_flint_hip_moe_build_tiles, dim3(1), dim3(256), 0, st,
                                   eng->d_pick, eng->d_offsets, eng->d_order,
                                   eng->d_tile_exp, eng->d_tile_start, eng->d_tile_len, eng->d_num_tiles,
                                   slots, c->experts, 16);
                hipLaunchKernelGGL(k_flint_hip_gather_rows, dim3((H + 255u) / 256u, slots), dim3(256), 0, st,
                                   eng->d_x, eng->d_order, eng->d_xs, slots, H, c->topk);
                hipLaunchKernelGGL(k_flint_hip_moe_q4_grouped_gu_m16, dim3((c->moe_intermediate + 63u) / 64u, max_tiles), dim3(128), 0, st,
                                   eng->d_xs,
                                   (const uint8_t *)L->exp_gate.data, (const uint32_t *)L->exp_gate.scales,
                                   (const uint8_t *)L->exp_up.data, (const uint32_t *)L->exp_up.scales,
                                   eng->d_tile_exp, eng->d_tile_start, eng->d_tile_len, eng->d_num_tiles,
                                   eng->d_ea, c->moe_intermediate, H);
                hipLaunchKernelGGL(k_flint_hip_moe_q4_grouped_down_m16, dim3((H + 63u) / 64u, max_tiles), dim3(128), 0, st,
                                   eng->d_ea,
                                   (const uint8_t *)L->exp_down.data, (const uint32_t *)L->exp_down.scales,
                                   eng->d_tile_exp, eng->d_tile_start, eng->d_tile_len, eng->d_num_tiles,
                                   eng->d_order, eng->d_ey, H, c->moe_intermediate);
            } else if (M >= 64u && (g_flint_prefill_iu8 & 2) && eng->prefill_bm64_hoisted) {
                /* SiOQ v0.8 BM=64 Hoisted-i8 Grouped MoE: 2x weight reuse, 4x less XS/EA DRAM, zero K-loop quant! */
                const uint32_t max_tiles = c->experts + (slots + 63u) / 64u;
                hipLaunchKernelGGL(k_flint_hip_moe_build_tiles, dim3(1), dim3(256), 0, st,
                                   eng->d_pick, eng->d_offsets, eng->d_order,
                                   eng->d_tile_exp, eng->d_tile_start, eng->d_tile_len, eng->d_num_tiles,
                                   slots, c->experts, 64);
                hipLaunchKernelGGL(k_flint_hip_gather_quant_i8, dim3(((H >> 6u) + 7u) / 8u, slots), dim3(256), 0, st,
                                   eng->d_x, eng->d_order, eng->d_xs_i8, eng->d_xs_sc, eng->d_xs_sum, slots, H, c->topk);
                hipLaunchKernelGGL(k_flint_hip_moe_q4_grouped_gu_m64_iu8_wmma,
                                   dim3((c->moe_intermediate + 63u) / 64u, max_tiles), dim3(128), 0, st,
                                   eng->d_xs_i8, eng->d_xs_sc, eng->d_xs_sum,
                                   (const uint8_t *)L->exp_gate.data, (const uint32_t *)L->exp_gate.scales,
                                   (const uint8_t *)L->exp_up.data, (const uint32_t *)L->exp_up.scales,
                                   eng->d_tile_exp, eng->d_tile_start, eng->d_tile_len, eng->d_num_tiles,
                                   eng->d_ea_i8, eng->d_ea_sc, eng->d_ea_sum, c->moe_intermediate, H);
                hipLaunchKernelGGL(k_flint_hip_moe_q4_grouped_down_m64_iu8_wmma,
                                   dim3((H + 63u) / 64u, max_tiles), dim3(128), 0, st,
                                   eng->d_ea_i8, eng->d_ea_sc, eng->d_ea_sum,
                                   (const uint8_t *)L->exp_down.data, (const uint32_t *)L->exp_down.scales,
                                   eng->d_tile_exp, eng->d_tile_start, eng->d_tile_len, eng->d_num_tiles,
                                   eng->d_order, eng->d_ey, H, c->moe_intermediate);
            } else if (M >= 64u && (g_flint_prefill_iu8 & 2)) {
                const uint32_t max_tiles = c->experts + (slots + 31u) / 32u;
                hipLaunchKernelGGL(k_flint_hip_moe_build_tiles, dim3(1), dim3(256), 0, st,
                                   eng->d_pick, eng->d_offsets, eng->d_order,
                                   eng->d_tile_exp, eng->d_tile_start, eng->d_tile_len, eng->d_num_tiles,
                                   slots, c->experts, 32);
                hipLaunchKernelGGL(k_flint_hip_gather_rows, dim3((H + 255u) / 256u, slots), dim3(256), 0, st,
                                   eng->d_x, eng->d_order, eng->d_xs, slots, H, c->topk);
                hipLaunchKernelGGL(k_flint_hip_moe_q4_grouped_gu_m32_iu8_wmma, dim3((c->moe_intermediate + 63u) / 64u, max_tiles), dim3(128), 0, st,
                                   eng->d_xs,
                                   (const uint8_t *)L->exp_gate.data, (const uint32_t *)L->exp_gate.scales,
                                   (const uint8_t *)L->exp_up.data, (const uint32_t *)L->exp_up.scales,
                                   eng->d_tile_exp, eng->d_tile_start, eng->d_tile_len, eng->d_num_tiles,
                                   eng->d_ea, c->moe_intermediate, H);
                if (g_flint_prefill_iu8 & 4) {
                    hipLaunchKernelGGL(k_flint_hip_moe_q4_grouped_m32_wmma, dim3((H + 63u) / 64u, max_tiles), dim3(128), 0, st,
                                       eng->d_ea, (const uint8_t *)L->exp_down.data, (const uint32_t *)L->exp_down.scales,
                                       eng->d_tile_exp, eng->d_tile_start, eng->d_tile_len, eng->d_num_tiles,
                                       eng->d_order, eng->d_ey, H, c->moe_intermediate);
                } else {
                    hipLaunchKernelGGL(k_flint_hip_moe_q4_grouped_down_m32_iu8_wmma, dim3((H + 63u) / 64u, max_tiles), dim3(128), 0, st,
                                       eng->d_ea, (const uint8_t *)L->exp_down.data, (const uint32_t *)L->exp_down.scales,
                                       eng->d_tile_exp, eng->d_tile_start, eng->d_tile_len, eng->d_num_tiles,
                                       eng->d_order, eng->d_ey, H, c->moe_intermediate);
                }
            } else {
                const uint32_t max_tiles = c->experts + (slots + 31u) / 32u;
                hipLaunchKernelGGL(k_flint_hip_moe_build_tiles, dim3(1), dim3(256), 0, st,
                                   eng->d_pick, eng->d_offsets, eng->d_order,
                                   eng->d_tile_exp, eng->d_tile_start, eng->d_tile_len, eng->d_num_tiles,
                                   slots, c->experts, 32);
                hipLaunchKernelGGL(k_flint_hip_gather_rows, dim3((H + 255u) / 256u, slots), dim3(256), 0, st,
                                   eng->d_x, eng->d_order, eng->d_xs, slots, H, c->topk);
                hipLaunchKernelGGL(k_flint_hip_moe_q4_grouped_m32_wmma, dim3((c->moe_intermediate + 63u) / 64u, max_tiles), dim3(128), 0, st,
                                   eng->d_xs, (const uint8_t *)L->exp_gate.data, (const uint32_t *)L->exp_gate.scales,
                                   eng->d_tile_exp, eng->d_tile_start, eng->d_tile_len, eng->d_num_tiles,
                                   (const int32_t *)NULL, eng->d_eg, c->moe_intermediate, H);
                hipLaunchKernelGGL(k_flint_hip_moe_q4_grouped_m32_wmma, dim3((c->moe_intermediate + 63u) / 64u, max_tiles), dim3(128), 0, st,
                                   eng->d_xs, (const uint8_t *)L->exp_up.data, (const uint32_t *)L->exp_up.scales,
                                   eng->d_tile_exp, eng->d_tile_start, eng->d_tile_len, eng->d_num_tiles,
                                   (const int32_t *)NULL, eng->d_eu, c->moe_intermediate, H);
                hipLaunchKernelGGL(k_flint_hip_swiglu_pair, dim3((c->moe_intermediate + 255u) / 256u, slots), dim3(256), 0, st,
                                   eng->d_eg, eng->d_eu, eng->d_ea, slots, c->moe_intermediate);
                hipLaunchKernelGGL(k_flint_hip_moe_q4_grouped_m32_wmma, dim3((H + 63u) / 64u, max_tiles), dim3(128), 0, st,
                                   eng->d_ea, (const uint8_t *)L->exp_down.data, (const uint32_t *)L->exp_down.scales,
                                   eng->d_tile_exp, eng->d_tile_start, eng->d_tile_len, eng->d_num_tiles,
                                   eng->d_order, eng->d_ey, H, c->moe_intermediate);
            }

            launch_flint_hip_linear_prefill(eng, &L->shared_gu, eng->d_x, eng->d_gu, M, moe_shared_reuse_xi8, st);
            hipLaunchKernelGGL(k_flint_hip_swiglu_gu, dim3((c->shared_intermediate + 255u) / 256u, M), dim3(256), 0, st,
                               eng->d_gu, eng->d_act, M, c->shared_intermediate);
            launch_flint_hip_linear_prefill(eng, &L->shared_down, eng->d_act, eng->d_shared, M, false, st);

            hipLaunchKernelGGL(k_flint_hip_moe_add_norm, dim3(M), dim3(256), 0, st,
                               eng->d_resid, eng->d_ey, eng->d_wts, eng->d_shared,
                               next_in_norm, next_x, M, H, c->topk, c->eps);
        }

        if (collect_taps && next_tap_idx < FLINT_NUM_TAPS && i == FLINT_TAP_IDS[next_tap_idx]) {
            hipLaunchKernelGGL(k_flint_hip_tap_copy, dim3((H + 255u) / 256u, M), dim3(256), 0, st,
                               eng->d_resid, eng->d_taps, M, H, next_tap_idx);
            ++next_tap_idx;
        }
    }

    if (compute_all_logits) {
        hipLaunchKernelGGL(k_flint_hip_rms_norm, dim3(M), dim3(256), 0, st,
                           eng->d_resid, eng->final_norm, eng->d_x, M, H, c->eps);
        launch_flint_hip_linear_prefill(eng, &eng->lm_head, eng->d_x, eng->d_logits, M, false, st);
        if (do_argmax) hipLaunchKernelGGL(k_flint_hip_argmax_f32, dim3(M), dim3(1024), 0, st, eng->d_logits, eng->d_argmax, c->vocab);
    } else {
        hipLaunchKernelGGL(k_flint_hip_rms_norm, dim3(1), dim3(256), 0, st,
                           eng->d_resid + (size_t)(M - 1u) * H, eng->final_norm, eng->d_x, 1, H, c->eps);
        launch_flint_hip_linear_prefill(eng, &eng->lm_head, eng->d_x, eng->d_logits, 1, false, st);
        if (do_argmax) hipLaunchKernelGGL(k_flint_hip_argmax_f32, dim3(1), dim3(1024), 0, st, eng->d_logits, eng->d_argmax, c->vocab);
    }
}

/* =========================================================================
 * Public C API (Identical to CUDA libflint_sioq.so!)
 * ========================================================================= */

extern "C" {

flint_engine_t *flint_engine_create(const char *sioq_dir, const char *dflash_dir,
                                    uint32_t max_context, uint32_t max_seats, int use_graphs) {
    double t0 = now_sec();
    flint_engine_t *eng = (flint_engine_t *)calloc(1, sizeof(flint_engine_t));
    if (!eng) return NULL;

    init_flint_default_config(&eng->cfg);
    eng->max_context = (max_context > 0 && max_context <= 262144u) ? max_context : 32768u;
    eng->max_seats = (max_seats > 0 && max_seats <= FLINT_MAX_SEATS) ? max_seats : 1u;
    /* On ROCm 7.1 gfx1151, direct stream launch beats HIP graph replay by ~10%; allow opt-in via FLINT_HIP_GRAPHS=1 */
    const char *gr_env = getenv("FLINT_HIP_GRAPHS");
    eng->use_graphs = (use_graphs != 0) && (gr_env && strcmp(gr_env, "1") == 0);

    if (hipStreamCreate(&eng->stream) != hipSuccess) { free(eng); return NULL; }

    /* On AMD Strix Halo 115 GiB GTT, zero-copy mmap + hipHostRegisterMapped is default!
     * Set FLINT_MMAP_ZERO_COPY=0 to copy shards into hipMalloc GTT instead. */
    const char *zc_env = getenv("FLINT_MMAP_ZERO_COPY");
    eng->zero_copy_mmap = !(zc_env && strcmp(zc_env, "0") == 0);

    const char *kvq8_env = getenv("FLINT_KV_Q8");
    eng->kv_q8_global = !(kvq8_env && strcmp(kvq8_env, "0") == 0);
    eng->kv_mode = eng->kv_q8_global ? 1u : 0u;
    const char *kvm_env = getenv("FLINT_KV_MODE");
    if (kvm_env) {
        if (strcmp(kvm_env, "bf16") == 0) { eng->kv_mode = 0u; eng->kv_q8_global = false; }
        else if (strcmp(kvm_env, "q8") == 0) { eng->kv_mode = 1u; eng->kv_q8_global = true; }
        else if (strcmp(kvm_env, "q8v4") == 0) { eng->kv_mode = 2u; eng->kv_q8_global = true; }
        else if (strcmp(kvm_env, "fwht4") == 0) { eng->kv_mode = 3u; eng->kv_q8_global = true; }
    }
    const char *bm64_env = getenv("FLINT_PREFILL_BM64");
    eng->prefill_bm64_hoisted = !(bm64_env && strcmp(bm64_env, "0") == 0);
    const char *gf_env = getenv("FLINT_GRAMMAR_FORCE");
    eng->grammar_force = !(gf_env && strcmp(gf_env, "0") == 0);

    const char *iu8_env = getenv("FLINT_PREFILL_IU8");
    g_flint_prefill_iu8 = 3; /* bit0=Q6 iu8, bit1=MoE iu8, bit2=MoE down BF16 */
    if (iu8_env) {
        int v = atoi(iu8_env);
        g_flint_prefill_iu8 = (v == 1) ? 3 : v;
    }

    const char *vm_env = getenv("FLINT_DFLASH_VERIFY_M");
    eng->dflash_verify_m = 5u;
    if (vm_env) {
        int vm = atoi(vm_env);
        if (vm >= 2 && vm <= 8) eng->dflash_verify_m = (uint32_t)vm;
    }

    if (eng->zero_copy_mmap) {
        if (sioq_gfx115x_reader_open(sioq_dir, &eng->reader) != SIOQ_OK) {
            fprintf(stderr, "[flint_sioq_hip] sioq_gfx115x_reader_open failed for %s\n", sioq_dir);
            flint_engine_destroy(eng); return NULL;
        }
    } else {
        if (sioq_reader_open(sioq_dir, &eng->core_reader) != SIOQ_OK) {
            fprintf(stderr, "[flint_sioq_hip] sioq_reader_open failed for %s\n", sioq_dir);
            flint_engine_destroy(eng); return NULL;
        }
        eng->shard_count = sioq_reader_shard_count(eng->core_reader);
        for (uint32_t s = 0; s < eng->shard_count; ++s) {
            const void *base = NULL;
            size_t sz = 0;
            if (sioq_reader_shard_mapping(eng->core_reader, s, &base, &sz) != SIOQ_OK || !base || !sz) {
                flint_engine_destroy(eng); return NULL;
            }
            if (hipMalloc(&eng->shard_dev[s], sz) != hipSuccess) {
                flint_engine_destroy(eng); return NULL;
            }
            const size_t CHUNK = 64ULL * 1024ULL * 1024ULL;
            for (size_t off = 0; off < sz; off += CHUNK) {
                size_t n = (sz - off < CHUNK) ? (sz - off) : CHUNK;
                if (hipMemcpy(eng->shard_dev[s] + off, (const uint8_t *)base + off, n, hipMemcpyHostToDevice) != hipSuccess) {
                    flint_engine_destroy(eng); return NULL;
                }
                (void)madvise((void *)((const uint8_t *)base + off), n, MADV_DONTNEED);
            }
        }
    }

    const flint_config_t *c = &eng->cfg;
    const uint32_t q_dim = c->heads * c->head_dim;
    const uint32_t kv_dim = c->kv_heads * c->head_dim;
    {
        /* Copy provenance weights_sha256 from shard 0 header for .sioq-kv cache binding */
        const sioq_reader_t *core = eng->zero_copy_mmap ? sioq_gfx115x_reader_core(eng->reader) : eng->core_reader;
        const void *s0_base = NULL; size_t s0_sz = 0;
        if (core && sioq_reader_shard_mapping(core, 0, &s0_base, &s0_sz) == SIOQ_OK && s0_base && s0_sz >= sizeof(sioq_file_header_t)) {
            const sioq_file_header_t *hdr = (const sioq_file_header_t *)s0_base;
            memcpy(eng->weights_sha256, hdr->weights_sha256, 32);
        }
    }

    if (bind_sioq_bf16(eng, "model.embed_tokens.weight", &eng->embed) != 0) goto fail;
    if (bind_sioq_bf16(eng, "model.norm.weight", &eng->final_norm) != 0) goto fail;
    if (bind_sioq_linear(eng, "lm_head", &eng->lm_head) != 0) goto fail;

    for (uint32_t i = 0; i < c->layers; ++i) {
        char k[128];
        flint_layer_weights_t *L = &eng->layers[i];
        snprintf(k, sizeof(k), "model.layers.%u.input_layernorm.weight", i);
        if (bind_sioq_bf16(eng, k, &L->input_norm) != 0) goto fail;
        snprintf(k, sizeof(k), "model.layers.%u.post_attention_layernorm.weight", i);
        if (bind_sioq_bf16(eng, k, &L->post_norm) != 0) goto fail;
        snprintf(k, sizeof(k), "model.layers.%u.self_attn.q_norm.weight", i);
        if (bind_sioq_bf16(eng, k, &L->q_norm) != 0) goto fail;
        snprintf(k, sizeof(k), "model.layers.%u.self_attn.k_norm.weight", i);
        if (bind_sioq_bf16(eng, k, &L->k_norm) != 0) goto fail;
        snprintf(k, sizeof(k), "model.layers.%u.self_attn.softmax_offset", i);
        if (bind_sioq_bf16(eng, k, &L->sinks) != 0) goto fail;
        snprintf(k, sizeof(k), "model.layers.%u.self_attn.qkv_proj", i);
        if (bind_sioq_linear(eng, k, &L->qkv) != 0) goto fail;
        snprintf(k, sizeof(k), "model.layers.%u.self_attn.o_proj", i);
        if (bind_sioq_linear(eng, k, &L->o_proj) != 0) goto fail;

        if (!c->is_moe[i]) {
            snprintf(k, sizeof(k), "model.layers.%u.mlp.gate_up_proj", i);
            if (bind_sioq_linear(eng, k, &L->dense_gu) != 0) goto fail;
            snprintf(k, sizeof(k), "model.layers.%u.mlp.down_proj", i);
            if (bind_sioq_linear(eng, k, &L->dense_down) != 0) goto fail;
        } else {
            snprintf(k, sizeof(k), "model.layers.%u.mlp.gate.weight", i);
            if (bind_sioq_bf16(eng, k, &L->router) != 0) goto fail;
            snprintf(k, sizeof(k), "model.layers.%u.mlp.shared_expert.gate_up_proj", i);
            if (bind_sioq_linear(eng, k, &L->shared_gu) != 0) goto fail;
            snprintf(k, sizeof(k), "model.layers.%u.mlp.shared_expert.down_proj", i);
            if (bind_sioq_linear(eng, k, &L->shared_down) != 0) goto fail;
            snprintf(k, sizeof(k), "model.layers.%u.mlp.experts.gate_proj", i);
            if (bind_sioq_linear(eng, k, &L->exp_gate) != 0) goto fail;
            snprintf(k, sizeof(k), "model.layers.%u.mlp.experts.up_proj", i);
            if (bind_sioq_linear(eng, k, &L->exp_up) != 0) goto fail;
            snprintf(k, sizeof(k), "model.layers.%u.mlp.experts.down_proj", i);
            if (bind_sioq_linear(eng, k, &L->exp_down) != 0) goto fail;
        }
    }

    {
        size_t off_bytes = 0;
        const size_t kvw = (size_t)c->kv_heads * c->head_dim;
        for (uint32_t i = 0; i < c->layers; ++i) {
            if (c->is_sliding[i]) {
                size_t slots = (size_t)SWA_RING_SLOTS;
                size_t kv_b = slots * kvw * sizeof(uint16_t);
                eng->layer_k_off[i] = off_bytes; off_bytes += kv_b;
                eng->layer_v_off[i] = off_bytes; off_bytes += kv_b;
                eng->layer_ks_off[i] = 0; eng->layer_vs_off[i] = 0;
                eng->swa_kv_bytes += kv_b * 2u;
            } else if (eng->kv_mode == 1u) {
                size_t slots = (size_t)eng->max_context;
                size_t kv_b  = slots * kvw * sizeof(int8_t);
                size_t sc_b  = slots * (size_t)c->kv_heads * 4u * sizeof(uint16_t);
                eng->layer_k_off[i]  = off_bytes; off_bytes += kv_b;
                eng->layer_v_off[i]  = off_bytes; off_bytes += kv_b;
                eng->layer_ks_off[i] = off_bytes; off_bytes += sc_b;
                eng->layer_vs_off[i] = off_bytes; off_bytes += sc_b;
                eng->full_kv_bytes  += (kv_b + sc_b) * 2u;
            } else if (eng->kv_mode == 2u) {
                /* Asymmetric Q8V4: K=Q8_g32 (128B/head), V=Q4_g32 (64B/head) */
                size_t slots = (size_t)eng->max_context;
                size_t k_b   = slots * kvw * sizeof(int8_t);
                size_t v_b   = slots * (kvw >> 1u);
                size_t sc_b  = slots * (size_t)c->kv_heads * 4u * sizeof(uint16_t);
                eng->layer_k_off[i]  = off_bytes; off_bytes += k_b;
                eng->layer_v_off[i]  = off_bytes; off_bytes += v_b;
                eng->layer_ks_off[i] = off_bytes; off_bytes += sc_b;
                eng->layer_vs_off[i] = off_bytes; off_bytes += sc_b;
                eng->full_kv_bytes  += k_b + v_b + sc_b * 2u;
            } else if (eng->kv_mode == 3u) {
                /* FWHT-128 Q4_g32: K=Q4_g32 (64B/head), V=Q4_g32 (64B/head) */
                size_t slots = (size_t)eng->max_context;
                size_t kv_b  = slots * (kvw >> 1u);
                size_t sc_b  = slots * (size_t)c->kv_heads * 4u * sizeof(uint16_t);
                eng->layer_k_off[i]  = off_bytes; off_bytes += kv_b;
                eng->layer_v_off[i]  = off_bytes; off_bytes += kv_b;
                eng->layer_ks_off[i] = off_bytes; off_bytes += sc_b;
                eng->layer_vs_off[i] = off_bytes; off_bytes += sc_b;
                eng->full_kv_bytes  += (kv_b + sc_b) * 2u;
            } else {
                size_t slots = (size_t)eng->max_context;
                size_t kv_b = slots * kvw * sizeof(uint16_t);
                eng->layer_k_off[i] = off_bytes; off_bytes += kv_b;
                eng->layer_v_off[i] = off_bytes; off_bytes += kv_b;
                eng->layer_ks_off[i] = 0; eng->layer_vs_off[i] = 0;
                eng->full_kv_bytes += kv_b * 2u;
            }
        }
        eng->kv_bytes_per_seat = off_bytes;
        for (uint32_t s = 0; s < eng->max_seats; ++s) {
            if (hipMalloc(&eng->seat_kv[s], eng->kv_bytes_per_seat) != hipSuccess) goto fail;
        }
        for (uint32_t i = 0; i < c->layers; ++i) {
            void *hk[FLINT_MAX_SEATS], *hv[FLINT_MAX_SEATS];
            uint16_t *hks[FLINT_MAX_SEATS], *hvs[FLINT_MAX_SEATS];
            for (uint32_t s = 0; s < eng->max_seats; ++s) {
                hk[s]  = eng->seat_kv[s] + eng->layer_k_off[i];
                hv[s]  = eng->seat_kv[s] + eng->layer_v_off[i];
                hks[s] = (uint16_t *)(eng->seat_kv[s] + eng->layer_ks_off[i]);
                hvs[s] = (uint16_t *)(eng->seat_kv[s] + eng->layer_vs_off[i]);
            }
            if (hipMalloc(&eng->d_seat_k_ptrs[i], eng->max_seats * sizeof(void *)) != hipSuccess) goto fail;
            if (hipMalloc(&eng->d_seat_v_ptrs[i], eng->max_seats * sizeof(void *)) != hipSuccess) goto fail;
            (void)hipMemcpy(eng->d_seat_k_ptrs[i], hk, eng->max_seats * sizeof(void *), hipMemcpyHostToDevice);
            (void)hipMemcpy(eng->d_seat_v_ptrs[i], hv, eng->max_seats * sizeof(void *), hipMemcpyHostToDevice);
            if (!c->is_sliding[i] && eng->kv_q8_global) {
                if (hipMalloc(&eng->d_seat_ks_ptrs[i], eng->max_seats * sizeof(uint16_t *)) != hipSuccess) goto fail;
                if (hipMalloc(&eng->d_seat_vs_ptrs[i], eng->max_seats * sizeof(uint16_t *)) != hipSuccess) goto fail;
                (void)hipMemcpy(eng->d_seat_ks_ptrs[i], hks, eng->max_seats * sizeof(uint16_t *), hipMemcpyHostToDevice);
                (void)hipMemcpy(eng->d_seat_vs_ptrs[i], hvs, eng->max_seats * sizeof(uint16_t *), hipMemcpyHostToDevice);
            }
        }
    }

    {
        const size_t R = PREFILL_CHUNK;
        const size_t SL = R * c->topk;
        const size_t MT = c->experts + (SL + 31u) / 32u + 32u;
        if (hipMalloc(&eng->d_ids, R * sizeof(uint32_t)) != hipSuccess) goto fail;
        if (hipMalloc(&eng->d_pos, FLINT_MAX_SEATS * sizeof(int32_t)) != hipSuccess) goto fail;
        if (hipMalloc(&eng->d_argmax, 16 * sizeof(uint32_t)) != hipSuccess) goto fail;
        if (hipMalloc(&eng->d_resid, R * c->hidden * sizeof(float)) != hipSuccess) goto fail;
        if (hipMalloc(&eng->d_x, R * c->hidden * sizeof(float)) != hipSuccess) goto fail;
        if (hipMalloc(&eng->d_qkv, R * (q_dim + 2 * kv_dim) * sizeof(float)) != hipSuccess) goto fail;
        if (hipMalloc(&eng->d_qn, R * q_dim * sizeof(float)) != hipSuccess) goto fail;
        if (hipMalloc(&eng->d_o, R * q_dim * sizeof(float)) != hipSuccess) goto fail;
        if (hipMalloc(&eng->d_y, R * c->hidden * sizeof(float)) != hipSuccess) goto fail;
        if (hipMalloc(&eng->d_shared, R * c->hidden * sizeof(float)) != hipSuccess) goto fail;
        if (hipMalloc(&eng->d_gu, R * 2u * c->intermediate * sizeof(float)) != hipSuccess) goto fail;
        if (hipMalloc(&eng->d_act, R * c->intermediate * sizeof(float)) != hipSuccess) goto fail;
        if (hipMalloc(&eng->d_router_logits, R * c->experts * sizeof(float)) != hipSuccess) goto fail;
        if (hipMalloc(&eng->d_pick, SL * sizeof(int32_t)) != hipSuccess) goto fail;
        if (hipMalloc(&eng->d_wts, SL * sizeof(float)) != hipSuccess) goto fail;
        if (hipMalloc(&eng->d_xs, SL * c->hidden * sizeof(float)) != hipSuccess) goto fail;
        if (hipMalloc(&eng->d_eg, SL * c->moe_intermediate * sizeof(float)) != hipSuccess) goto fail;
        if (hipMalloc(&eng->d_eu, SL * c->moe_intermediate * sizeof(float)) != hipSuccess) goto fail;
        if (hipMalloc(&eng->d_ea, SL * c->moe_intermediate * sizeof(float)) != hipSuccess) goto fail;
        if (hipMalloc(&eng->d_ey, SL * c->hidden * sizeof(float)) != hipSuccess) goto fail;
        /* SiOQ v0.8 hoisted int8 prefill activation buffers (~32 MiB total) */
        const size_t max_k = (c->intermediate > (c->heads * c->head_dim)) ? c->intermediate : (c->heads * c->head_dim);
        if (hipMalloc(&eng->d_x_i8,  R * max_k * sizeof(int8_t)) != hipSuccess) goto fail;
        if (hipMalloc(&eng->d_x_sc,  R * (max_k >> 6u) * sizeof(float)) != hipSuccess) goto fail;
        if (hipMalloc(&eng->d_x_sum, R * (max_k >> 6u) * sizeof(float)) != hipSuccess) goto fail;
        if (hipMalloc(&eng->d_xs_i8,  SL * c->hidden * sizeof(int8_t)) != hipSuccess) goto fail;
        if (hipMalloc(&eng->d_xs_sc,  SL * (c->hidden >> 6u) * sizeof(float)) != hipSuccess) goto fail;
        if (hipMalloc(&eng->d_xs_sum, SL * (c->hidden >> 6u) * sizeof(float)) != hipSuccess) goto fail;
        if (hipMalloc(&eng->d_ea_i8,  SL * c->moe_intermediate * sizeof(int8_t)) != hipSuccess) goto fail;
        if (hipMalloc(&eng->d_ea_sc,  SL * (c->moe_intermediate >> 6u) * sizeof(float)) != hipSuccess) goto fail;
        if (hipMalloc(&eng->d_ea_sum, SL * (c->moe_intermediate >> 6u) * sizeof(float)) != hipSuccess) goto fail;
        /* SiOQ v0.8.0 deterministic FWHT-128 splitmix64 sign vector (64 bits/step, matches sioq_gen_signs) */
        {
            const uint32_t sn = (max_k < 8192u) ? 8192u : (uint32_t)max_k;
            float *h_sg = (float *)malloc((size_t)sn * sizeof(float));
            if (!h_sg) goto fail;
            uint64_t z = (eng->hint_rot_seed != 0ULL) ? eng->hint_rot_seed : FLINT_HINT_DEFAULT_SEED;
            uint64_t bits = 0ULL;
            for (uint32_t k = 0u; k < sn; ++k) {
                if ((k & 63u) == 0u) {
                    z += 0x9E3779B97F4A7C15ULL;
                    uint64_t xv = z;
                    xv = (xv ^ (xv >> 30u)) * 0xBF58476D1CE4E5B9ULL;
                    xv = (xv ^ (xv >> 27u)) * 0x94D049BB133111EBULL;
                    bits = xv ^ (xv >> 31u);
                }
                h_sg[k] = ((bits >> (k & 63u)) & 1ULL) ? 1.0f : -1.0f;
            }
            if (hipMalloc(&eng->d_hint_signs, (size_t)sn * sizeof(float)) != hipSuccess) { free(h_sg); goto fail; }
            if (hipMemcpy(eng->d_hint_signs, h_sg, (size_t)sn * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) { free(h_sg); goto fail; }
            free(h_sg);
        }
        if (hipMalloc(&eng->d_offsets, (c->experts + 1u) * sizeof(int32_t)) != hipSuccess) goto fail;
        if (hipMalloc(&eng->d_order, SL * sizeof(int32_t)) != hipSuccess) goto fail;
        if (hipMalloc(&eng->d_tile_exp, MT * sizeof(int32_t)) != hipSuccess) goto fail;
        if (hipMalloc(&eng->d_tile_start, MT * sizeof(int32_t)) != hipSuccess) goto fail;
        if (hipMalloc(&eng->d_tile_len, MT * sizeof(int32_t)) != hipSuccess) goto fail;
        if (hipMalloc(&eng->d_num_tiles, sizeof(int32_t)) != hipSuccess) goto fail;
        if (hipMalloc(&eng->d_pm, 16ULL * c->heads * DECODE_SPLITS_FULL * sizeof(float)) != hipSuccess) goto fail;
        if (hipMalloc(&eng->d_pl, 16ULL * c->heads * DECODE_SPLITS_FULL * sizeof(float)) != hipSuccess) goto fail;
        if (hipMalloc(&eng->d_po, 16ULL * c->heads * DECODE_SPLITS_FULL * 128ULL * sizeof(float)) != hipSuccess) goto fail;
        if (hipMalloc(&eng->d_logits, 16ULL * c->vocab * sizeof(float)) != hipSuccess) goto fail;
        if (hipMalloc(&eng->d_taps, R * FLINT_NUM_TAPS * c->hidden * sizeof(float)) != hipSuccess) goto fail;
    }

    if (dflash_dir && dflash_dir[0]) {
        if (dflash_init(eng, dflash_dir) != 0) goto fail;
    }

    eng->load_s = now_sec() - t0;
    return eng;

fail:
    flint_engine_destroy(eng);
    return NULL;
}

void flint_engine_destroy(flint_engine_t *eng) {
    if (!eng) return;
    for (uint32_t s = 0; s < FLINT_MAX_SEATS; ++s) {
        if (eng->graph_m1_ready[s]) (void)hipGraphExecDestroy(eng->graph_m1[s]);
        if (eng->graph_m8_ready[s]) (void)hipGraphExecDestroy(eng->graph_m8_verify[s]);
        if (eng->df.graph_propose_ready[s]) (void)hipGraphExecDestroy(eng->df.graph_propose[s]);
        if (eng->seat_kv[s]) (void)hipFree(eng->seat_kv[s]);
        if (eng->df.kv_ring[s]) (void)hipFree(eng->df.kv_ring[s]);
    }
    if (eng->graph_c4_ready) (void)hipGraphExecDestroy(eng->graph_c4);
    for (uint32_t i = 0; i < FLINT_MAX_LAYERS; ++i) {
        if (eng->d_seat_k_ptrs[i]) (void)hipFree(eng->d_seat_k_ptrs[i]);
        if (eng->d_seat_v_ptrs[i]) (void)hipFree(eng->d_seat_v_ptrs[i]);
        if (eng->d_seat_ks_ptrs[i]) (void)hipFree(eng->d_seat_ks_ptrs[i]);
        if (eng->d_seat_vs_ptrs[i]) (void)hipFree(eng->d_seat_vs_ptrs[i]);
    }
    (void)hipFree(eng->d_ids); (void)hipFree(eng->d_pos); (void)hipFree(eng->d_argmax);
    (void)hipFree(eng->d_resid); (void)hipFree(eng->d_x); (void)hipFree(eng->d_qkv);
    (void)hipFree(eng->d_qn); (void)hipFree(eng->d_o); (void)hipFree(eng->d_y);
    (void)hipFree(eng->d_shared); (void)hipFree(eng->d_gu); (void)hipFree(eng->d_act);
    (void)hipFree(eng->d_router_logits); (void)hipFree(eng->d_pick); (void)hipFree(eng->d_wts);
    (void)hipFree(eng->d_xs); (void)hipFree(eng->d_eg); (void)hipFree(eng->d_eu);
    (void)hipFree(eng->d_ea); (void)hipFree(eng->d_ey); (void)hipFree(eng->d_offsets);
    (void)hipFree(eng->d_x_i8); (void)hipFree(eng->d_x_sc); (void)hipFree(eng->d_x_sum);
    (void)hipFree(eng->d_xs_i8); (void)hipFree(eng->d_xs_sc); (void)hipFree(eng->d_xs_sum);
    (void)hipFree(eng->d_ea_i8); (void)hipFree(eng->d_ea_sc); (void)hipFree(eng->d_ea_sum);
    (void)hipFree(eng->d_hint_signs);
    (void)hipFree(eng->d_order); (void)hipFree(eng->d_tile_exp); (void)hipFree(eng->d_tile_start);
    (void)hipFree(eng->d_tile_len); (void)hipFree(eng->d_num_tiles);
    (void)hipFree(eng->d_pm); (void)hipFree(eng->d_pl); (void)hipFree(eng->d_po);
    (void)hipFree(eng->d_logits); (void)hipFree(eng->d_taps);

    if (eng->df.dev_weights) (void)hipFree(eng->df.dev_weights);
    if (eng->df.dev_q4_pool) (void)hipFree(eng->df.dev_q4_pool);
    (void)hipFree(eng->df.d_extra_ids);
    (void)hipFree(eng->df.d_ctx_state);
    (void)hipFree(eng->df.d_hidden); (void)hipFree(eng->df.d_normed); (void)hipFree(eng->df.d_dyn);
    (void)hipFree(eng->df.d_conv); (void)hipFree(eng->df.d_q); (void)hipFree(eng->df.d_qn);
    (void)hipFree(eng->df.d_k); (void)hipFree(eng->df.d_kn); (void)hipFree(eng->df.d_v);
    (void)hipFree(eng->df.d_attn); (void)hipFree(eng->df.d_o); (void)hipFree(eng->df.d_gate);
    (void)hipFree(eng->df.d_up); (void)hipFree(eng->df.d_act); (void)hipFree(eng->df.d_final);
    (void)hipFree(eng->df.d_proj); (void)hipFree(eng->df.d_logits); (void)hipFree(eng->df.d_ids);
    (void)hipFree(eng->df.d_cand_ids); (void)hipFree(eng->df.d_cand_vals);
    sf_close(&eng->df.sf);

    for (uint32_t s = 0; s < eng->shard_count; ++s) {
        if (eng->shard_dev[s]) (void)hipFree(eng->shard_dev[s]);
    }
    if (eng->core_reader) sioq_reader_close(eng->core_reader);
    if (eng->reader) sioq_gfx115x_reader_close(eng->reader);
    if (eng->stream) (void)hipStreamDestroy(eng->stream);
    free(eng);
}

void flint_engine_reset_seat(flint_engine_t *eng, uint32_t seat) {
    if (!eng || seat >= eng->max_seats) return;
    eng->seat_len[seat] = 0;
    eng->df.ctx_begin[seat] = 0;
    eng->df.ctx_end[seat] = 0;
}

void flint_engine_get_info(const flint_engine_t *eng, flint_stats_t *out_info) {
    if (!eng || !out_info) return;
    memset(out_info, 0, sizeof(*out_info));
    out_info->load_s = eng->load_s;
    out_info->kv_bytes_per_seat = eng->kv_bytes_per_seat;
    out_info->swa_kv_bytes_per_seat = eng->swa_kv_bytes;
    out_info->full_kv_bytes_per_seat = eng->full_kv_bytes;
}

void flint_engine_set_verify_m(flint_engine_t *eng, uint32_t verify_m) {
    if (!eng || verify_m < 2u || verify_m > 8u || eng->dflash_verify_m == verify_m) return;
    for (uint32_t s = 0; s < FLINT_MAX_SEATS; ++s) {
        if (eng->graph_m8_ready[s]) {
            (void)hipGraphExecDestroy(eng->graph_m8_verify[s]);
            eng->graph_m8_ready[s] = false;
        }
    }
    eng->dflash_verify_m = verify_m;
}

int flint_engine_prefill(flint_engine_t *eng, uint32_t seat,
                         const uint32_t *tokens, uint32_t n_tokens,
                         int collect_taps, float *out_logits) {
    if (!eng || seat >= eng->max_seats || n_tokens == 0) return -1;
    if (eng->seat_len[seat] + n_tokens > eng->max_context) return -1;

    const uint32_t end_total = eng->seat_len[seat] + n_tokens;
    const uint32_t df_win_start = (end_total > 2048u) ? (end_total - 2048u) : 0u;
    uint32_t done = 0;
    while (done < n_tokens) {
        uint32_t chunk = n_tokens - done;
        if (chunk > PREFILL_CHUNK) chunk = PREFILL_CHUNK;
        uint32_t start_pos = eng->seat_len[seat];
        int32_t h_pos = (int32_t)start_pos;
        bool want_taps = (collect_taps != 0) && eng->df.enabled && (start_pos + chunk > df_win_start);
        bool is_last = (done + chunk == n_tokens);

        HIP_CHECK(hipMemcpyAsync(eng->d_ids, tokens + done, chunk * sizeof(uint32_t), hipMemcpyHostToDevice, eng->stream));
        HIP_CHECK(hipMemcpyAsync(eng->d_pos, &h_pos, sizeof(int32_t), hipMemcpyHostToDevice, eng->stream));

        encode_flint_forward(eng, seat, false, chunk, start_pos, want_taps, false, is_last);
        if (want_taps) dflash_absorb(eng, seat, eng->d_taps, chunk, start_pos);
        eng->seat_len[seat] += chunk;
        done += chunk;
    }

    if (out_logits) {
        HIP_CHECK(hipMemcpyAsync(out_logits, eng->d_logits, (size_t)eng->cfg.vocab * sizeof(float),
                                 hipMemcpyDeviceToHost, eng->stream));
    }
    HIP_CHECK(hipStreamSynchronize(eng->stream));
    return 0;
}

int flint_engine_step_greedy(flint_engine_t *eng, uint32_t seat,
                             uint32_t token_id, int collect_taps,
                             uint32_t *out_next_token, float *out_logits) {
    if (!eng || seat >= eng->max_seats || eng->seat_len[seat] >= eng->max_context) return -1;
    int32_t h_pos = (int32_t)eng->seat_len[seat];
    HIP_CHECK(hipMemcpyAsync(eng->d_ids, &token_id, sizeof(uint32_t), hipMemcpyHostToDevice, eng->stream));
    HIP_CHECK(hipMemcpyAsync(eng->d_pos, &h_pos, sizeof(int32_t), hipMemcpyHostToDevice, eng->stream));

    if (eng->use_graphs && !collect_taps) {
        if (!eng->graph_m1_ready[seat]) {
            hipGraph_t g = NULL;
            HIP_CHECK(hipStreamBeginCapture(eng->stream, hipStreamCaptureModeGlobal));
            encode_flint_forward(eng, seat, false, 1, 0, false, false, true);
            HIP_CHECK(hipStreamEndCapture(eng->stream, &g));
            HIP_CHECK(hipGraphInstantiate(&eng->graph_m1[seat], g, NULL, NULL, 0));
            (void)hipGraphDestroy(g);
            eng->graph_m1_ready[seat] = true;
        }
        HIP_CHECK(hipGraphLaunch(eng->graph_m1[seat], eng->stream));
    } else {
        encode_flint_forward(eng, seat, false, 1, 0, collect_taps != 0, false, true);
        if (collect_taps && eng->df.enabled) dflash_absorb(eng, seat, eng->d_taps, 1, eng->seat_len[seat]);
    }

    uint32_t next_tok = 0;
    HIP_CHECK(hipMemcpyAsync(&next_tok, eng->d_argmax, sizeof(uint32_t), hipMemcpyDeviceToHost, eng->stream));
    if (out_logits) {
        HIP_CHECK(hipMemcpyAsync(out_logits, eng->d_logits, (size_t)eng->cfg.vocab * sizeof(float),
                                 hipMemcpyDeviceToHost, eng->stream));
    }
    HIP_CHECK(hipStreamSynchronize(eng->stream));
    eng->seat_len[seat] += 1;
    if (out_next_token) *out_next_token = next_tok;
    return 0;
}

int flint_engine_generate_plain(flint_engine_t *eng, uint32_t seat,
                                const uint32_t *prompt, uint32_t n_prompt,
                                uint32_t max_new, int stop_on_eos,
                                uint32_t *out_tokens, flint_stats_t *out_stats) {
    flint_engine_reset_seat(eng, seat);
    double tp0 = now_sec();
    if (flint_engine_prefill(eng, seat, prompt, n_prompt, 0, NULL) != 0) return -1;
    uint32_t next_tok = 0;
    HIP_CHECK(hipMemcpy(&next_tok, eng->d_argmax, sizeof(uint32_t), hipMemcpyDeviceToHost));
    double tp1 = now_sec();

    uint32_t gen = 0;
    if (max_new > 0) out_tokens[gen++] = next_tok;
    double td0 = now_sec();
    while (gen < max_new) {
        if (stop_on_eos && is_eos_tok(next_tok)) break;
        if (flint_engine_step_greedy(eng, seat, next_tok, 0, &next_tok, NULL) != 0) return -1;
        out_tokens[gen++] = next_tok;
    }
    double td1 = now_sec();

    if (out_stats) {
        flint_engine_get_info(eng, out_stats);
        out_stats->prefill_s = tp1 - tp0;
        out_stats->decode_s = td1 - td0;
        out_stats->prompt_tokens = n_prompt;
        out_stats->generated_tokens = gen;
    }
    return (int)gen;
}

int flint_engine_generate_dflash(flint_engine_t *eng, uint32_t seat,
                                 const uint32_t *prompt, uint32_t n_prompt,
                                 uint32_t max_new, int stop_on_eos,
                                 uint32_t *out_tokens, flint_stats_t *out_stats) {
    if (!eng->df.enabled) return flint_engine_generate_plain(eng, seat, prompt, n_prompt, max_new, stop_on_eos, out_tokens, out_stats);
    flint_engine_reset_seat(eng, seat);
    dflash_state_t *df = &eng->df;
    dflash_reset_vocab_table(df, eng->cfg.vocab);
    for (uint32_t i = 0u; i < n_prompt; ++i) dflash_note_token(df, prompt[i], eng->cfg.vocab);

    /* SiOQ v0.8 O(1) SamLookup Suffix Automaton (< 5 us even at 131K tokens!) */
    uint32_t sam_cap = n_prompt + max_new + 16u;
    if (sam_cap > 262144u) sam_cap = 262144u;
    flint_sam_t sam;
    sam_init(&sam, sam_cap);
    if (sam.hist) {
        uint32_t start_i = (n_prompt > sam_cap - max_new - 8u && sam_cap > max_new + 8u) ? (n_prompt - (sam_cap - max_new - 8u)) : 0u;
        for (uint32_t i = start_i; i < n_prompt; ++i) sam_push(&sam, prompt[i]);
    }

    double tp0 = now_sec();
    if (flint_engine_prefill(eng, seat, prompt, n_prompt, 1, NULL) != 0) { sam_free(&sam); return -1; }
    uint32_t anchor = 0;
    HIP_CHECK(hipMemcpy(&anchor, eng->d_argmax, sizeof(uint32_t), hipMemcpyDeviceToHost));
    double tp1 = now_sec();

    uint32_t gen = 0, rounds = 0, total_accepted = 0;
    if (max_new > 0) out_tokens[gen++] = anchor;
    dflash_note_token(df, anchor, eng->cfg.vocab);
    sam_push(&sam, anchor);

    /* R2-3a/v0.8 Shared-Cost Adaptive Verify Depth Controller (verify_m in {2,3,4,5}) */
    double p_hat = 0.72;
    double t_ms[6] = {0.0, 14.5, 22.0, 24.5, 27.5, 30.8};
    uint32_t prev_acc = 1u;
    bool prev_recall_miss = false;

    double td0 = now_sec();
    while (gen < max_new) {
        if (stop_on_eos && is_eos_tok(anchor)) break;
        const uint32_t remain_ctx = (eng->max_context > eng->seat_len[seat]) ? (eng->max_context - eng->seat_len[seat]) : 0u;
        if (remain_ctx < 2u) break;

        double tr0 = now_sec();
        uint32_t draft[7];
        uint32_t VM = eng->dflash_verify_m;
        bool used_recall = false;

        /* 1. Try O(1) SamLookup Context-Copy Recall (min_match=8, < 2 us, 0.00 ms GPU cost!) */
        uint32_t recall_nd = 0u;
        if (sam.hist && df->recall_min_match > 0u && !prev_recall_miss) {
            uint32_t max_rec = (remain_ctx > 6u) ? 5u : (remain_ctx - 1u);
            recall_nd = sam_lookup_propose(&sam, df->recall_min_match, max_rec, draft);
        }

        if (recall_nd >= 2u) {
            used_recall = true;
            VM = recall_nd + 1u;
        } else {
            /* 1b. gufo #1855 Grammar-Forced deterministic XML structural token */
            uint32_t gram_nd = 0u;
            if (eng->grammar_force && sam.hist) {
                gram_nd = grammar_try_propose(&sam, (remain_ctx > 6u) ? 5u : (remain_ctx - 1u), draft);
            }
            if (gram_nd >= 1u) {
                used_recall = true;
                VM = gram_nd + 1u;
            } else {
                /* 2. Select adaptive verify_m in {2, 3, 4, 5} maximizing E[step(m)] / T(m) */
                if (df->adaptive_verify) {
                    uint32_t best_m = 4u;
                    double best_tps = -1.0;
                    uint32_t max_m = (p_hat > 0.72) ? 5u : 4u;
                    if (max_m > remain_ctx) max_m = remain_ctx;
                    for (uint32_t m = 2u; m <= max_m; ++m) {
                        double e_step = 1.0, pp = p_hat;
                        for (uint32_t k = 1u; k < m; ++k) { e_step += pp; pp *= p_hat; }
                        double tps = e_step / t_ms[m];
                        if (tps > best_tps) { best_tps = tps; best_m = m; }
                    }
                    VM = best_m;
                }
                if (VM > remain_ctx) VM = remain_ctx;
                if (VM < 2u) VM = 2u;
                const uint32_t ND = VM - 1u;
                bool use_trim = (df->trim_base_vocab > 0u) && !(prev_acc == 0u && anchor >= df->trim_base_vocab && anchor < 150000u);
                if (dflash_propose_chain(eng, seat, anchor, ND, use_trim, draft) != 0) { sam_free(&sam); return -1; }
            }
        }

        const uint32_t ND = VM - 1u;
        uint32_t verify_ids[8];
        verify_ids[0] = anchor;
        for (uint32_t k = 0; k < ND; ++k) verify_ids[k + 1] = draft[k];

        int32_t h_pos = (int32_t)eng->seat_len[seat];
        HIP_CHECK(hipMemcpyAsync(eng->d_ids, verify_ids, VM * sizeof(uint32_t), hipMemcpyHostToDevice, eng->stream));
        HIP_CHECK(hipMemcpyAsync(eng->d_pos, &h_pos, sizeof(int32_t), hipMemcpyHostToDevice, eng->stream));

        encode_flint_forward(eng, seat, false, VM, 0, true, true, true);

        uint32_t target_preds[8];
        HIP_CHECK(hipMemcpyAsync(target_preds, eng->d_argmax, VM * sizeof(uint32_t), hipMemcpyDeviceToHost, eng->stream));
        HIP_CHECK(hipStreamSynchronize(eng->stream));

        uint32_t acc = 0;
        while (acc < ND && target_preds[acc] == draft[acc]) ++acc;
        uint32_t commit_rows = acc + 1u;
        dflash_absorb(eng, seat, eng->d_taps, commit_rows, eng->seat_len[seat]);
        eng->seat_len[seat] += commit_rows;

        double tr_ms = (now_sec() - tr0) * 1000.0;
        if (!used_recall && VM >= 2u && VM <= 5u && tr_ms > 5.0 && tr_ms < 200.0) {
            double pred_m = t_ms[VM];
            double err = tr_ms - pred_m;
            for (uint32_t m = 2u; m <= 5u; ++m) {
                t_ms[m] += (m == VM ? 0.25 : 0.12) * err;
                if (t_ms[m] < 16.0) t_ms[m] = 16.0;
            }
            double obs_p = (acc == ND) ? fmin(0.92, (double)(acc + 0.7) / (double)(acc + 1.0))
                                       : ((double)acc / (double)(acc + 1u));
            p_hat = 0.80 * p_hat + 0.20 * obs_p;
        }
        prev_acc = acc;
        prev_recall_miss = (used_recall && acc == 0u);

        bool hit_eos = false;
        for (uint32_t k = 0; k < acc && gen < max_new; ++k) {
            uint32_t t = draft[k];
            out_tokens[gen++] = t;
            dflash_note_token(df, t, eng->cfg.vocab);
            sam_push(&sam, t);
            if (stop_on_eos && is_eos_tok(t)) { hit_eos = true; break; }
        }
        uint32_t bonus = target_preds[acc];
        if (!hit_eos && gen < max_new) {
            out_tokens[gen++] = bonus;
            dflash_note_token(df, bonus, eng->cfg.vocab);
            sam_push(&sam, bonus);
            if (stop_on_eos && is_eos_tok(bonus)) hit_eos = true;
        }
        anchor = bonus;
        ++rounds;
        total_accepted += acc;
        if (hit_eos) break;
    }
    double td1 = now_sec();
    sam_free(&sam);

    if (out_stats) {
        flint_engine_get_info(eng, out_stats);
        out_stats->prefill_s = tp1 - tp0;
        out_stats->decode_s = td1 - td0;
        out_stats->prompt_tokens = n_prompt;
        out_stats->generated_tokens = gen;
        out_stats->verify_rounds = rounds;
        out_stats->accepted_drafts = total_accepted;
    }
    return (int)gen;
}

int flint_engine_generate_concurrent(flint_engine_t *eng, uint32_t n_seats,
                                     const uint32_t *const *prompts, const uint32_t *prompt_lens,
                                     uint32_t max_new, int stop_on_eos,
                                     uint32_t **out_tokens, uint32_t *out_lens,
                                     flint_stats_t *out_stats) {
    if (!eng || n_seats == 0 || n_seats > eng->max_seats || n_seats > 16) return -1;

    uint32_t cur_tok[16];
    uint32_t gen[16] = {0};
    bool done[16] = {false};

    double tp0 = now_sec();
    uint32_t total_prompt = 0;
    for (uint32_t s = 0; s < n_seats; ++s) {
        flint_engine_reset_seat(eng, s);
        if (flint_engine_prefill(eng, s, prompts[s], prompt_lens[s], 0, NULL) != 0) return -1;
        HIP_CHECK(hipMemcpy(&cur_tok[s], eng->d_argmax, sizeof(uint32_t), hipMemcpyDeviceToHost));
        if (max_new > 0) out_tokens[s][gen[s]++] = cur_tok[s];
        if (stop_on_eos && is_eos_tok(cur_tok[s])) done[s] = true;
        total_prompt += prompt_lens[s];
    }
    double tp1 = now_sec();

    double td0 = now_sec();
    for (uint32_t step = 1; step < max_new; ++step) {
        bool any = false;
        int32_t h_pos[16];
        for (uint32_t s = 0; s < n_seats; ++s) {
            if (!done[s]) any = true;
            h_pos[s] = (int32_t)eng->seat_len[s];
        }
        if (!any) break;

        HIP_CHECK(hipMemcpyAsync(eng->d_ids, cur_tok, n_seats * sizeof(uint32_t), hipMemcpyHostToDevice, eng->stream));
        HIP_CHECK(hipMemcpyAsync(eng->d_pos, h_pos, n_seats * sizeof(int32_t), hipMemcpyHostToDevice, eng->stream));

        if (eng->use_graphs && n_seats == 4) {
            if (!eng->graph_c4_ready) {
                hipGraph_t g = NULL;
                HIP_CHECK(hipStreamBeginCapture(eng->stream, hipStreamCaptureModeGlobal));
                encode_flint_forward(eng, 0, true, 4, 0, false, true, true);
                HIP_CHECK(hipStreamEndCapture(eng->stream, &g));
                HIP_CHECK(hipGraphInstantiate(&eng->graph_c4, g, NULL, NULL, 0));
                (void)hipGraphDestroy(g);
                eng->graph_c4_ready = true;
            }
            HIP_CHECK(hipGraphLaunch(eng->graph_c4, eng->stream));
        } else {
            encode_flint_forward(eng, 0, true, n_seats, 0, false, true, true);
        }

        uint32_t next_toks[16];
        HIP_CHECK(hipMemcpyAsync(next_toks, eng->d_argmax, n_seats * sizeof(uint32_t), hipMemcpyDeviceToHost, eng->stream));
        HIP_CHECK(hipStreamSynchronize(eng->stream));

        for (uint32_t s = 0; s < n_seats; ++s) {
            if (!done[s]) {
                eng->seat_len[s] += 1;
                cur_tok[s] = next_toks[s];
                out_tokens[s][gen[s]++] = cur_tok[s];
                if (stop_on_eos && is_eos_tok(cur_tok[s])) done[s] = true;
            }
        }
    }
    double td1 = now_sec();

    uint32_t total_gen = 0;
    for (uint32_t s = 0; s < n_seats; ++s) {
        if (out_lens) out_lens[s] = gen[s];
        total_gen += gen[s];
    }
    if (out_stats) {
        flint_engine_get_info(eng, out_stats);
        out_stats->prefill_s = tp1 - tp0;
        out_stats->decode_s = td1 - td0;
        out_stats->prompt_tokens = total_prompt;
        out_stats->generated_tokens = total_gen;
    }
    return (int)total_gen;
}

/* =========================================================================
 * SiOQ v0.8 Decoupled .sioq-kv ("SIOQKV01") NVMe Prefix Cache
 *   - 0600 owner-only permissions
 *   - Full integrity key: (weights_sha256, kv_mode, engine_kv_abi_hash,
 *     tokenizer_hash, prefix_hash_128, payload_crc32c)
 *   - Saves/loads ONLY live [0..seat_len) global KV + active SWA ring!
 * ========================================================================= */

typedef struct __attribute__((packed)) {
    char     magic[8];            /* "SIOQKV01" */
    uint32_t version;             /* 8 */
    uint32_t kv_mode;             /* 0=bf16, 1=q8, 2=q8v4, 3=fwht4 */
    uint32_t seat_len;
    uint32_t swa_slots;
    uint32_t df_ctx_begin;
    uint32_t df_ctx_end;
    uint8_t  weights_sha256[32];
    uint64_t engine_kv_abi_hash;
    uint64_t tokenizer_hash;
    uint64_t prefix_hash_lo;
    uint64_t prefix_hash_hi;
    uint64_t payload_bytes;
    uint32_t payload_crc32c;
    uint32_t header_crc32c;
} sioq_kv_hdr_t;

static uint32_t flint_crc32c(uint32_t crc, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    crc = ~crc;
#if defined(__SSE4_2__) && defined(__x86_64__)
    while (len >= 8u) {
        uint64_t v;
        memcpy(&v, p, 8u);
        crc = (uint32_t)__builtin_ia32_crc32di((uint64_t)crc, v);
        p += 8u; len -= 8u;
    }
    while (len > 0u) {
        crc = __builtin_ia32_crc32qi(crc, *p++);
        --len;
    }
#else
    for (size_t i = 0; i < len; ++i) {
        crc ^= p[i];
        for (int b = 0; b < 8; ++b) crc = (crc >> 1) ^ (0x82F63B78u & (uint32_t)(-(int32_t)(crc & 1u)));
    }
#endif
    return ~crc;
}

uint64_t flint_engine_kv_abi_hash(const flint_engine_t *eng) {
    if (!eng) return 0ULL;
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
    mix(0x53494F514B563038ULL); /* SIOQKV08 */
    mix(eng->kv_mode);
    mix(eng->cfg.layers);
    mix(eng->cfg.kv_heads);
    mix(eng->cfg.head_dim);
    mix(eng->cfg.window);
    mix(SWA_RING_SLOTS);
    mix(eng->df.enabled ? 1u : 0u);
    return h;
}

static int write_all_fd(int fd, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    while (n > 0) {
        ssize_t w = write(fd, p, n);
        if (w <= 0) return -1;
        p += (size_t)w; n -= (size_t)w;
    }
    return 0;
}

static int read_all_fd(int fd, void *buf, size_t n) {
    uint8_t *p = (uint8_t *)buf;
    while (n > 0) {
        ssize_t r = read(fd, p, n);
        if (r <= 0) return -1;
        p += (size_t)r; n -= (size_t)r;
    }
    return 0;
}

int flint_engine_kv_save(flint_engine_t *eng, uint32_t seat, const char *path,
                         uint64_t prefix_hash_lo, uint64_t prefix_hash_hi,
                         uint64_t tokenizer_hash) {
    if (!eng || seat >= eng->max_seats || !path || eng->seat_len[seat] == 0u) return -1;
    HIP_CHECK(hipStreamSynchronize(eng->stream));
    const flint_config_t *c = &eng->cfg;
    const uint32_t slen = eng->seat_len[seat];
    const uint32_t swa_win = c->window + 1u;
    const uint32_t swa_save = (slen < swa_win) ? slen : swa_win;
    const uint32_t swa_first_pos = slen - swa_save;
    const uint32_t swa_slot0 = swa_first_pos % SWA_RING_SLOTS;
    const uint32_t swa_part1 = (swa_slot0 + swa_save <= SWA_RING_SLOTS) ? swa_save : (SWA_RING_SLOTS - swa_slot0);
    const uint32_t swa_part2 = swa_save - swa_part1;
    const size_t kvw = (size_t)c->kv_heads * c->head_dim;

    /* Compute compact payload bytes (ONLY active SWA window + live global slots!) */
    size_t total = 0;
    for (uint32_t i = 0; i < c->layers; ++i) {
        if (c->is_sliding[i]) {
            total += 2u * (size_t)swa_save * kvw * sizeof(uint16_t);
        } else if (eng->kv_mode == 1u) {
            total += 2u * ((size_t)slen * kvw + (size_t)slen * c->kv_heads * 4u * sizeof(uint16_t));
        } else if (eng->kv_mode == 2u) {
            total += (size_t)slen * kvw + (size_t)slen * (kvw >> 1u) + 2u * (size_t)slen * c->kv_heads * 4u * sizeof(uint16_t);
        } else if (eng->kv_mode == 3u) {
            total += 2u * ((size_t)slen * (kvw >> 1u) + (size_t)slen * c->kv_heads * 4u * sizeof(uint16_t));
        } else {
            total += 2u * (size_t)slen * kvw * sizeof(uint16_t);
        }
    }
    uint8_t *buf = (uint8_t *)malloc(total);
    if (!buf) return -1;
    size_t off = 0;
    const uint8_t *kv_dev = eng->seat_kv[seat];
    const size_t swa_slot_b = kvw * sizeof(uint16_t);
    for (uint32_t i = 0; i < c->layers; ++i) {
        if (c->is_sliding[i]) {
            size_t b1 = (size_t)swa_part1 * swa_slot_b;
            size_t b2 = (size_t)swa_part2 * swa_slot_b;
            (void)hipMemcpyAsync(buf + off, kv_dev + eng->layer_k_off[i] + (size_t)swa_slot0 * swa_slot_b, b1, hipMemcpyDeviceToHost, eng->stream); off += b1;
            if (b2) { (void)hipMemcpyAsync(buf + off, kv_dev + eng->layer_k_off[i], b2, hipMemcpyDeviceToHost, eng->stream); off += b2; }
            (void)hipMemcpyAsync(buf + off, kv_dev + eng->layer_v_off[i] + (size_t)swa_slot0 * swa_slot_b, b1, hipMemcpyDeviceToHost, eng->stream); off += b1;
            if (b2) { (void)hipMemcpyAsync(buf + off, kv_dev + eng->layer_v_off[i], b2, hipMemcpyDeviceToHost, eng->stream); off += b2; }
        } else if (eng->kv_mode == 1u || eng->kv_mode == 2u || eng->kv_mode == 3u) {
            size_t kb = (size_t)slen * ((eng->kv_mode == 3u) ? (kvw >> 1u) : kvw);
            size_t vb = (size_t)slen * ((eng->kv_mode == 1u) ? kvw : (kvw >> 1u));
            size_t sb = (size_t)slen * c->kv_heads * 4u * sizeof(uint16_t);
            (void)hipMemcpyAsync(buf + off, kv_dev + eng->layer_k_off[i],  kb, hipMemcpyDeviceToHost, eng->stream); off += kb;
            (void)hipMemcpyAsync(buf + off, kv_dev + eng->layer_v_off[i],  vb, hipMemcpyDeviceToHost, eng->stream); off += vb;
            (void)hipMemcpyAsync(buf + off, kv_dev + eng->layer_ks_off[i], sb, hipMemcpyDeviceToHost, eng->stream); off += sb;
            (void)hipMemcpyAsync(buf + off, kv_dev + eng->layer_vs_off[i], sb, hipMemcpyDeviceToHost, eng->stream); off += sb;
        } else {
            size_t b = (size_t)slen * kvw * sizeof(uint16_t);
            (void)hipMemcpyAsync(buf + off, kv_dev + eng->layer_k_off[i], b, hipMemcpyDeviceToHost, eng->stream); off += b;
            (void)hipMemcpyAsync(buf + off, kv_dev + eng->layer_v_off[i], b, hipMemcpyDeviceToHost, eng->stream); off += b;
        }
    }
    HIP_CHECK(hipStreamSynchronize(eng->stream));

    sioq_kv_hdr_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, "SIOQKV01", 8);
    hdr.version = 8u;
    hdr.kv_mode = eng->kv_mode;
    hdr.seat_len = slen;
    hdr.swa_slots = swa_save;
    hdr.df_ctx_begin = eng->df.ctx_begin[seat];
    hdr.df_ctx_end = eng->df.ctx_end[seat];
    memcpy(hdr.weights_sha256, eng->weights_sha256, 32);
    hdr.engine_kv_abi_hash = flint_engine_kv_abi_hash(eng);
    hdr.tokenizer_hash = tokenizer_hash;
    hdr.prefix_hash_lo = prefix_hash_lo;
    hdr.prefix_hash_hi = prefix_hash_hi;
    hdr.payload_bytes = (uint64_t)total;
    hdr.payload_crc32c = flint_crc32c(0u, buf, total);
    hdr.header_crc32c = flint_crc32c(0u, &hdr, sizeof(hdr) - sizeof(uint32_t));

    int fd = open(path, O_CREAT | O_WRONLY | O_TRUNC, 0600);
    if (fd < 0) { free(buf); return -1; }
    int rc = (write_all_fd(fd, &hdr, sizeof(hdr)) == 0 && write_all_fd(fd, buf, total) == 0) ? 0 : -1;
    close(fd);
    free(buf);
    return rc;
}

int flint_engine_kv_load(flint_engine_t *eng, uint32_t seat, const char *path,
                         uint64_t prefix_hash_lo, uint64_t prefix_hash_hi,
                         uint64_t tokenizer_hash, uint32_t *out_seat_len) {
    if (!eng || seat >= eng->max_seats || !path) return -1;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    sioq_kv_hdr_t hdr;
    if (read_all_fd(fd, &hdr, sizeof(hdr)) != 0) { close(fd); return -1; }
    if (memcmp(hdr.magic, "SIOQKV01", 8) != 0 || hdr.version != 8u) { close(fd); return -2; }
    uint32_t hcrc = flint_crc32c(0u, &hdr, sizeof(hdr) - sizeof(uint32_t));
    if (hcrc != hdr.header_crc32c) { close(fd); return -3; }
    /* Strict ABI + provenance + tokenizer + prefix verification! */
    if (hdr.kv_mode != eng->kv_mode ||
        hdr.engine_kv_abi_hash != flint_engine_kv_abi_hash(eng) ||
        hdr.tokenizer_hash != tokenizer_hash ||
        hdr.prefix_hash_lo != prefix_hash_lo ||
        hdr.prefix_hash_hi != prefix_hash_hi ||
        memcmp(hdr.weights_sha256, eng->weights_sha256, 32) != 0 ||
        hdr.seat_len == 0u || hdr.seat_len > eng->max_context) {
        close(fd);
        return -4;
    }
    struct stat fst;
    if (fstat(fd, &fst) != 0 || (size_t)fst.st_size < sizeof(sioq_kv_hdr_t) + (size_t)hdr.payload_bytes) {
        close(fd); return -1;
    }
    const size_t file_sz = (size_t)fst.st_size;
    void *mapped = mmap(NULL, file_sz, PROT_READ, MAP_PRIVATE | MAP_POPULATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) return -1;
    const uint8_t *buf = (const uint8_t *)mapped + sizeof(sioq_kv_hdr_t);

    /* Register mapped file pages for direct zero-copy DMA and overlap HW-CRC32C with GPU H2D transfer! */
    const bool registered = (hipHostRegister(mapped, file_sz, hipHostRegisterReadOnly) == hipSuccess);

    const flint_config_t *c = &eng->cfg;
    const uint32_t slen = hdr.seat_len;
    const uint32_t swa_save = hdr.swa_slots;
    const uint32_t swa_first_pos = slen - swa_save;
    const uint32_t swa_slot0 = swa_first_pos % SWA_RING_SLOTS;
    const uint32_t swa_part1 = (swa_slot0 + swa_save <= SWA_RING_SLOTS) ? swa_save : (SWA_RING_SLOTS - swa_slot0);
    const uint32_t swa_part2 = swa_save - swa_part1;
    const size_t kvw = (size_t)c->kv_heads * c->head_dim;
    const size_t swa_slot_b = kvw * sizeof(uint16_t);
    size_t off = 0;
    uint8_t *kv_dev = eng->seat_kv[seat];
    for (uint32_t i = 0; i < c->layers; ++i) {
        if (c->is_sliding[i]) {
            size_t b1 = (size_t)swa_part1 * swa_slot_b;
            size_t b2 = (size_t)swa_part2 * swa_slot_b;
            (void)hipMemcpyAsync(kv_dev + eng->layer_k_off[i] + (size_t)swa_slot0 * swa_slot_b, buf + off, b1, hipMemcpyHostToDevice, eng->stream); off += b1;
            if (b2) { (void)hipMemcpyAsync(kv_dev + eng->layer_k_off[i], buf + off, b2, hipMemcpyHostToDevice, eng->stream); off += b2; }
            (void)hipMemcpyAsync(kv_dev + eng->layer_v_off[i] + (size_t)swa_slot0 * swa_slot_b, buf + off, b1, hipMemcpyHostToDevice, eng->stream); off += b1;
            if (b2) { (void)hipMemcpyAsync(kv_dev + eng->layer_v_off[i], buf + off, b2, hipMemcpyHostToDevice, eng->stream); off += b2; }
        } else if (eng->kv_mode == 1u || eng->kv_mode == 2u || eng->kv_mode == 3u) {
            size_t kb = (size_t)slen * ((eng->kv_mode == 3u) ? (kvw >> 1u) : kvw);
            size_t vb = (size_t)slen * ((eng->kv_mode == 1u) ? kvw : (kvw >> 1u));
            size_t sb = (size_t)slen * c->kv_heads * 4u * sizeof(uint16_t);
            (void)hipMemcpyAsync(kv_dev + eng->layer_k_off[i],  buf + off, kb, hipMemcpyHostToDevice, eng->stream); off += kb;
            (void)hipMemcpyAsync(kv_dev + eng->layer_v_off[i],  buf + off, vb, hipMemcpyHostToDevice, eng->stream); off += vb;
            (void)hipMemcpyAsync(kv_dev + eng->layer_ks_off[i], buf + off, sb, hipMemcpyHostToDevice, eng->stream); off += sb;
            (void)hipMemcpyAsync(kv_dev + eng->layer_vs_off[i], buf + off, sb, hipMemcpyHostToDevice, eng->stream); off += sb;
        } else {
            size_t b = (size_t)slen * kvw * sizeof(uint16_t);
            (void)hipMemcpyAsync(kv_dev + eng->layer_k_off[i], buf + off, b, hipMemcpyHostToDevice, eng->stream); off += b;
            (void)hipMemcpyAsync(kv_dev + eng->layer_v_off[i], buf + off, b, hipMemcpyHostToDevice, eng->stream); off += b;
        }
    }
    const uint32_t pcrc = flint_crc32c(0u, buf, (size_t)hdr.payload_bytes);
    HIP_CHECK(hipStreamSynchronize(eng->stream));
    if (registered) (void)hipHostUnregister(mapped);
    munmap(mapped, file_sz);
    if (pcrc != hdr.payload_crc32c) {
        flint_engine_reset_seat(eng, seat);
        return -5;
    }
    eng->seat_len[seat] = slen;
    eng->df.ctx_begin[seat] = hdr.df_ctx_begin;
    eng->df.ctx_end[seat] = hdr.df_ctx_end;
    if (out_seat_len) *out_seat_len = slen;
    return 0;
}

} /* extern "C" */

#ifdef FLINT_BUILD_CLI
int main(int argc, char **argv) {
    const char *model_dir = NULL, *dflash_dir = NULL;
    uint32_t max_ctx = 32768, max_seats = 4, gen_tokens = 128;
    int use_graphs = 1;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_dir = argv[++i];
        else if (strcmp(argv[i], "--dflash") == 0 && i + 1 < argc) dflash_dir = argv[++i];
        else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) max_ctx = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--gen") == 0 && i + 1 < argc) gen_tokens = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--no-graphs") == 0) use_graphs = 0;
    }
    if (!model_dir) { fprintf(stderr, "Usage: %s --model <sioq_dir> [--dflash <dir>]\n", argv[0]); return 1; }
    flint_engine_t *eng = flint_engine_create(model_dir, dflash_dir, max_ctx, max_seats, use_graphs);
    if (!eng) return 1;
    flint_stats_t info;
    flint_engine_get_info(eng, &info);
    printf("[flint_sioq_hip] Loaded in %.3f s | KV/seat=%.2f MiB (SWA=%.2f, Full=%.2f) | zero_copy=%d\n",
           info.load_s, info.kv_bytes_per_seat / 1048576.0, info.swa_kv_bytes_per_seat / 1048576.0,
           info.full_kv_bytes_per_seat / 1048576.0, eng->zero_copy_mmap ? 1 : 0);
    uint32_t prompt[16] = {150000, 1000, 2000, 3000, 4000, 5000, 6000, 7000,
                           8000, 9000, 10000, 11000, 12000, 13000, 14000, 15000};
    uint32_t *out = (uint32_t *)malloc(gen_tokens * sizeof(uint32_t));
    flint_stats_t st;
    flint_engine_generate_plain(eng, 0, prompt, 16, 16, 0, out, &st);
    flint_engine_generate_plain(eng, 0, prompt, 16, gen_tokens, 0, out, &st);
    printf("[c=1 plain] %u toks in %.3f s -> %.1f tok/s\n", st.generated_tokens, st.decode_s,
           (double)(st.generated_tokens - 1) / st.decode_s);
    free(out);
    flint_engine_destroy(eng);
    return 0;
}
#endif
