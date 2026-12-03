#ifndef SIOQ_METAL_COMMON_H
#define SIOQ_METAL_COMMON_H

#include <metal_stdlib>
#include <metal_simdgroup>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

using SioqDE2 = dextents<int32_t, 2>;

// ============================================================================
// SIOQ v6 Shared Constants & Flags (matching include/sioq_format.h)
// ============================================================================

constant uint SIOQ_INT8_K_MAX_CONST       = 131008u; // Exact int32 overflow safety guard
constant uint SIOQ_FLAG_OPEN_CHAIN        = (1u << 0u);
constant uint SIOQ_FLAG_RAW_UE8M0         = (1u << 1u);
constant uint SIOQ_FLAG_CB_EXLR8_E4M3     = (1u << 2u);
constant uint SIOQ_FLAG_STREAM_BENCH      = (1u << 3u);
constant uint SIOQ_FLAG_STATE12           = (1u << 4u);
constant uint SIOQ_FLAG_DIRECT_ROWS       = (1u << 5u);
constant uint SIOQ_FLAG_ROW_MAJOR_FP4     = (1u << 6u); // Row-major MXFP4 expert layout
constant uint SIOQ_FLAG_CB_TFQ5_WEYL16    = (1u << 7u); // Weyl Golden-Angle 16b codebook
constant uint SIOQ_FLAG_SUBNORMAL_4096    = (1u << 8u); // Subnormal *4096.0f epilogue fold
constant uint SIOQ_FLAG_PAIR_MAJOR        = (1u << 9u); // [OT/2][IT][2][n] pair-major tiles
constant uint SIOQ_FLAG_PER_EXPERT_TIER   = (1u << 10u); // Heterogeneous mixed-tier MoE bank

// Matches sioq_format.zig: Tier enum values
constant ushort SIOQ_TIER_NATIVE_MXFP4     = 4u;
constant ushort SIOQ_TIER_TRELLIS_RING128  = 6u;
constant ushort SIOQ_TIER_TRELLIS_OPEN_SEG = 7u;

// Matches include/sioq_format.h: sioq_expert_tier_entry_t (32 bytes)
struct SioqExpertTierEntry {
    uint   expert_id;
    ushort sub_tier;
    ushort rate_q4;
    ushort codebook;
    ushort flags;
    uint   data_bytes;
    ulong  data_rel_off;
    uint   scale_rel_off;
    uint   scale_bytes;
};

// Matches include/sioq_scheduler.h: sioq_moe_job_t (16 bytes)
struct SioqMoeJob {
    uint expert_id;     // Sorted ascending for contiguous weight DRAM access
    uint token_offset;  // Start index into grouped_rows[]
    uint token_count;   // Active rows routed to this expert (1..R)
    uint m_tiles;       // ceil(token_count / 16) NAX M=16 tiles
};

// Shared GEMM parameter block (48 bytes, 4-byte aligned)
struct SioqGemmParams {
    uint  M;              // Total rows in activation matrix A
    uint  N;              // Output channels (multiple of 32)
    uint  K;              // Input channels (multiple of 128 for trellis, 64 for L0/P3)
    uint  R_tile;         // Rows per threadgroup M-tile (<= 64, e.g. 16, 32, 64)
    uint  row_offset;     // Row offset into A (for c8w row-slot invariance tests)
    uint  rate_q4;        // Quarter-step trellis rate in {8,9,10,11,12,13,14,16}
    uint  flags;          // SIOQ_FLAG_* bitmask
    uint  stride_expert;  // Byte stride between stacked MoE experts
    uint  num_jobs;       // Active SioqMoeJob count (for MoE indirect)
    float global_scale;   // Global FP32 tensor scale (e.g. NVFP4 phi, default 1.0f)
    uint  iters;          // Compute-bench loop iterations (default 1)
    uint  slice_bytes;    // Per-simdgroup weight slice bytes in stream-bench mode
};

// Compile-time M-tile count (1=16r, 2=32r, 4=64r) bound via MTLFunctionConstantValues(0)
// so register accumulators C[SIOQ_TM][16] never spill to thread-local stack memory.
constant uint SIOQ_TM [[function_constant(0)]];

// ============================================================================
// 1. Procedural 16-bit Hash -> FP16 Codebook (4-op, 1-multiply half2 sum)
//    Matches src/core/sioq_math.c:sioq_codebook_eval() bit-for-bit!
// ============================================================================

inline half sioq_hash16_to_half(ushort state16) {
    uint x = uint(state16) * 0xCBAC1FEDu;
    x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
    const half2 h = as_type<half2>(x);
    return h.x + h.y;
}

inline half2 sioq_hash16_to_half2(ushort s0, ushort s1) {
    return half2(sioq_hash16_to_half(s0), sioq_hash16_to_half(s1));
}

// SIOQ v6 Weyl Golden-Angle 16-bit Gaussian codebook (matches sioq_math.c:SIOQ_CB_TFQ5_WEYL16)
inline half sioq_weyl16_to_half(ushort state16) {
    uint x = (uint(state16 ^ 0x5A5Au) * 0x61C88647u) + 0x9E3779B9u;
    x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
    const half2 h = as_type<half2>(x);
    return h.x + h.y;
}

// ============================================================================
// 2. Verified 2-op SWAR Uniform 4-bit [0..15] -> Signed INT8 [-8..+7]
//    Matches include/sioq_math.h:sioq_swar_u4_to_i8x4() bit-for-bit!
// ============================================================================

inline uint sioq_swar_u4_to_i8x4(uint nib) {
    return (nib + 0x78787878u) ^ 0x80808080u;
}

// ============================================================================
// 3. Pre-M5 Lane Remap Permutation S(l)
//    Matches include/sioq_math.h:sioq_lane_remap_m1_m4() bit-for-bit!
// ============================================================================

inline uint sioq_lane_remap_m1_m4(uint lane) {
    return (lane & ~9u) | ((lane >> 3u) & 1u) | ((lane & 1u) << 3u);
}

// ============================================================================
// 4. Branchless Prefix-Masked Popcount UE8M0 Scale Decoder
//    Matches include/sioq_packers.h: 16 scales/uint32, 128 scales/superblock
// ============================================================================

inline uchar sioq_ue8m0_decode_byte(device const uint*  words,
                                    device const uint*  sb_offsets,
                                    device const uchar* exceptions,
                                    constant uchar      dict[3],
                                    uint                idx) {
    const uint w_idx = idx >> 4u;
    const uint b     = idx & 15u;
    const uint w     = words[w_idx];
    const uint code2 = (w >> (2u * b)) & 3u;
    if (code2 < 3u) {
        return dict[code2];
    }
    const uint sb      = idx >> 7u;
    const uint w_base  = sb << 3u;
    const uint w_in_sb = w_idx & 7u;
    uint rank = sb_offsets[sb];
    for (uint k = 0u; k < w_in_sb; ++k) {
        const uint pw = words[w_base + k];
        rank += popcount((pw & (pw >> 1u)) & 0x55555555u);
    }
    const uint esc_bits = (w & (w >> 1u)) & 0x55555555u;
    const uint mask     = (1u << (2u * b)) - 1u;
    rank += popcount(esc_bits & mask);
    return exceptions[rank];
}

inline float sioq_ue8m0_to_float(uchar code) {
    if (code == 0u)   return 0x1p-127f;
    if (code == 255u) return NAN;
    return as_type<float>(uint(code) << 23u);
}

inline float sioq_ue8m0_decode(device const uint*  words,
                               device const uint*  sb_offsets,
                               device const uchar* exceptions,
                               constant uchar      dict[3],
                               uint                idx) {
    const uchar code = sioq_ue8m0_decode_byte(words, sb_offsets, exceptions, dict, idx);
    return sioq_ue8m0_to_float(code);
}

// ============================================================================
// 5. Coalesced 32-Lane Stripe Loader for 32x128 Super-Groups
//    Matches src/core/sioq_math.c:sioq_stripe_pack_32x128() bit-for-bit!
// ============================================================================

template <uint RATE_Q4>
inline void sioq_load_stripe_32x128(const device uint* group_base,
                                    uint               lane,
                                    thread uint        out_words[RATE_Q4]) {
    uint w_off  = 0u;
    uint in_off = 0u;

    // 1. Full uint4 stripes (4 words/lane = 512 B/stripe across 32 lanes)
    constexpr uint n_vec4 = RATE_Q4 >> 2u;
    #pragma unroll
    for (uint s = 0u; s < n_vec4; ++s) {
        const uint4 v = ((const device uint4*)(group_base + in_off))[lane];
        out_words[w_off + 0u] = v.x;
        out_words[w_off + 1u] = v.y;
        out_words[w_off + 2u] = v.z;
        out_words[w_off + 3u] = v.w;
        w_off  += 4u;
        in_off += 128u;
    }

    // 2. Optional uint2 stripe (2 words/lane = 256 B across 32 lanes)
    if constexpr ((RATE_Q4 & 2u) != 0u) {
        const uint2 v = ((const device uint2*)(group_base + in_off))[lane];
        out_words[w_off + 0u] = v.x;
        out_words[w_off + 1u] = v.y;
        w_off  += 2u;
        in_off += 64u;
    }

    // 3. Optional uint stripe (1 word/lane = 128 B across 32 lanes)
    if constexpr ((RATE_Q4 & 1u) != 0u) {
        out_words[w_off] = group_base[in_off + lane];
    }
}

// ============================================================================
// 6. Quarter-Step Trellis Rate Helpers & Sliding-Window Bit Extraction
//    Patterns match include/sioq_format.h & include/sioq_trellis.h:
//      6:{1,2,1,2}  7:{1,2,2,2}  8:{2,2,2,2}  9:{2,2,2,3} 10:{2,3,2,3}
//     11:{2,3,3,3} 12:{3,3,3,3} 13:{3,3,3,4} 14:{3,4,3,4} 16:{4,4,4,4} 20:{5,5,5,5}
// ============================================================================

template <uint RATE_Q4>
inline constexpr uint sioq_rate_step_bits(uint sub) {
    constexpr uint k0 = (RATE_Q4 == 20u) ? 5u : ((RATE_Q4 >= 16u) ? 4u : ((RATE_Q4 >= 12u) ? 3u : ((RATE_Q4 >= 8u) ? 2u : 1u)));
    constexpr uint k1 = (RATE_Q4 == 20u) ? 5u : ((RATE_Q4 >= 16u) ? 4u : ((RATE_Q4 == 14u) ? 4u : ((RATE_Q4 >= 10u) ? 3u : 2u)));
    constexpr uint k2 = (RATE_Q4 == 20u) ? 5u : ((RATE_Q4 >= 16u) ? 4u : ((RATE_Q4 >= 11u) ? 3u : ((RATE_Q4 >= 7u) ? 2u : 1u)));
    constexpr uint k3 = RATE_Q4 - k0 - k1 - k2;
    return (sub == 0u) ? k0 : ((sub == 1u) ? k1 : ((sub == 2u) ? k2 : k3));
}

template <uint RATE_Q4>
inline constexpr uint sioq_rate_bit_offset(uint step) {
    constexpr uint k0 = sioq_rate_step_bits<RATE_Q4>(0u);
    constexpr uint k1 = sioq_rate_step_bits<RATE_Q4>(1u);
    constexpr uint k2 = sioq_rate_step_bits<RATE_Q4>(2u);
    const uint grp  = step >> 2u;
    const uint sub  = step & 3u;
    const uint pref = (sub == 0u) ? 0u
                    : (sub == 1u) ? k0
                    : (sub == 2u) ? (k0 + k1)
                                  : (k0 + k1 + k2);
    return grp * RATE_Q4 + pref;
}

// Reverse sliding-window bit offset for closed ring128 (matches sioq_trellis.c).
// Every step's 16-bit state is a stateless contiguous window starting at rev_pos!
template <uint RATE_Q4>
inline constexpr uint sioq_rate_rev_bit_offset(uint step) {
    return (RATE_Q4 * 32u) - (sioq_rate_bit_offset<RATE_Q4>(step) + sioq_rate_step_bits<RATE_Q4>(step & 3u));
}

inline ushort sioq_read_u16_window(const thread uint* wd, uint bit_pos) {
    const uint q  = bit_pos >> 5u;
    const uint sh = bit_pos & 31u;
    const uint w  = (sh == 0u)  ? wd[q]
                  : (sh <= 16u) ? (wd[q] >> sh)
                                : ((wd[q] >> sh) | (wd[q + 1u] << (32u - sh)));
    return ushort(w & 0xFFFFu);
}

inline uint sioq_read_nbits(const thread uint* wd, uint bit_pos, uint nbits) {
    const uint q  = bit_pos >> 5u;
    const uint sh = bit_pos & 31u;
    const uint w  = (sh + nbits <= 32u) ? (wd[q] >> sh)
                                        : ((wd[q] >> sh) | (wd[q + 1u] << (32u - sh)));
    return w & ((1u << nbits) - 1u);
}

// ============================================================================
// 7. Exact In-Register 1D Orthonormal FWHT-128 across 32 Simdgroup Lanes
//    Each lane holds 4 contiguous floats [4*lane .. 4*lane + 3].
//    Matches src/core/sioq_math.c:sioq_fwht128_1d() stage-for-stage!
// ============================================================================

inline float4 sioq_simd_fwht128(float4 v, uint lane) {
    // Local butterfly stage h = 1
    const float a0 = v.x + v.y;
    const float a1 = v.x - v.y;
    const float a2 = v.z + v.w;
    const float a3 = v.z - v.w;
    // Local butterfly stage h = 2
    float4 x = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
    // 5 inter-lane stages h = 4, 8, 16, 32, 64 via simd_shuffle_xor
    #pragma unroll
    for (uint mask = 1u; mask <= 16u; mask <<= 1u) {
        const float4 peer = simd_shuffle_xor(x, ushort(mask));
        x = ((lane & mask) == 0u) ? (x + peer) : (peer - x);
    }
    return x * 0.088388347648318443f;
}

// Exact O(1) SplitMix64 sign generator matching sioq_gen_signs / sioq_format.genSigns bit-for-bit.
inline ulong sioq_splitmix64_word(ulong seed, ulong word_idx) {
    ulong z = seed + (word_idx + 1ul) * 0x9E3779B97F4A7C15ul;
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ul;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBul;
    return z ^ (z >> 31u);
}

// Four +/-1.0f signs for 128-block `blk` and SIMD lane `lane` (elements blk*128 + lane*4 + {0,1,2,3}).
inline float4 sioq_sign_block_f4(ulong seed, uint blk, uint lane) {
    const ulong word_idx = (ulong(blk) << 1ul) + ulong(lane >> 4u);
    const ulong bits     = sioq_splitmix64_word(seed, word_idx);
    const uint  shift    = (lane & 15u) << 2u;
    const uint  nib      = uint((bits >> shift) & 0xFul);
    return float4(
        ((nib & 1u) != 0u) ? 1.0f : -1.0f,
        ((nib & 2u) != 0u) ? 1.0f : -1.0f,
        ((nib & 4u) != 0u) ? 1.0f : -1.0f,
        ((nib & 8u) != 0u) ? 1.0f : -1.0f);
}

// ============================================================================
// 8. Exact FP8 E4M3FN & FP4 E2M1 -> FP16 Bit Decoders (for L0 Register Kernels)
// ============================================================================

inline half2 sioq_fp8_e4m3x2_to_half2(ushort2 bytes_u16) {
    const ushort2 mag  = bytes_u16 & ushort2(0x7Fu);
    const ushort2 norm = (mag << ushort2(7u)) + ushort2(0x2000u);
    const ushort2 sub  = as_type<ushort2>(half2(mag) * half2(half(0x1p-9f)));
    const ushort2 hh   = select(norm, sub, mag < ushort2(8u));
    const ushort2 bits = hh | ((bytes_u16 & ushort2(0x80u)) << ushort2(8u));
    return as_type<half2>(bits);
}

// Branchless 3-op bitwise SWAR FP8 E4M3 (normal range) -> half2 for peak register bench
inline half2 sioq_fp8_e4m3_lo2_fast(uint v) {
    const uint u  = (v & 0x000000FFu) | ((v & 0x0000FF00u) << 8u);
    const uint hh = (((u & 0x007F007Fu) << 7u) + 0x20002000u) | ((u & 0x00800080u) << 8u);
    return as_type<half2>(hh);
}

inline half2 sioq_fp8_e4m3_hi2_fast(uint v) {
    const uint u  = ((v >> 16u) & 0x000000FFu) | ((v >> 8u) & 0x00FF0000u);
    const uint hh = (((u & 0x007F007Fu) << 7u) + 0x20002000u) | ((u & 0x00800080u) << 8u);
    return as_type<half2>(hh);
}

inline half2 sioq_fp4_e2m1x2_to_half2(ushort2 nibs_u16) {
    const ushort2 mg   = nibs_u16 & ushort2(7u);
    const ushort2 hh   = select((mg << ushort2(9u)) + ushort2(0x3800u),
                                mg * ushort2(0x3800u),
                                mg < ushort2(2u));
    const ushort2 bits = hh | ((nibs_u16 & ushort2(8u)) << ushort2(12u));
    return as_type<half2>(bits);
}

#endif // SIOQ_METAL_COMMON_H
