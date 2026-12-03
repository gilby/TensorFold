// ============================================================================
// SIOQ v5 Tier-T Unified M5 NAX Kernels (ring128 & open_seg)
// ----------------------------------------------------------------------------
// Enforces the SIOQ v5 0-ULP arithmetic contract:
//   - Hardware tensor_inline M=16, N=32, K=32 quarter pairs (multiply +
//     multiply_accumulate = exact 0-ULP match to K=64 internal FP32 NAX sum)
//   - Odd-bank padded right tile stride SIOQ_B_STRIDE = 34 half (17 half2
//     4-byte banks, gcd(17, 32) = 1 -> ZERO threadgroup SRAM bank conflicts!)
//   - 16-byte aligned left tile stride SIOQ_A_STRIDE = 40 half (2x uint4
//     coalesced vector loads per 16x32 MoE tile)
//   - Compact TG SRAM: 8.5 KiB in Dense/Paired (3 TGs/core) and 13.5 KiB in
//     MoE Indirect (2 TGs/core) on Apple M5
//   - Compile-time bit-offset & paired-step shift-register trellis decode
// ============================================================================

#include "sioq_common.h"

constant constexpr uint SIOQ_B_STRIDE = 34u; // 68 B = 17 banks (0-way bank conflict!)
constant constexpr uint SIOQ_A_STRIDE = 40u; // 80 B = 5x uint4 (16B aligned)

template <uint BIT_POS>
inline ushort sioq_read_u16_window_ct(const thread uint* wd) {
    constexpr uint q  = BIT_POS >> 5u;
    constexpr uint sh = BIT_POS & 31u;
    if constexpr (sh == 0u) {
        return ushort(wd[q] & 0xFFFFu);
    } else if constexpr (sh <= 16u) {
        return ushort((wd[q] >> sh) & 0xFFFFu);
    } else {
        return ushort(((wd[q] >> sh) | (wd[q + 1u] << (32u - sh))) & 0xFFFFu);
    }
}

template <uint BIT_POS, uint NBITS>
inline uint sioq_read_nbits_ct(const thread uint* wd) {
    constexpr uint q    = BIT_POS >> 5u;
    constexpr uint sh   = BIT_POS & 31u;
    constexpr uint mask = (1u << NBITS) - 1u;
    if constexpr (sh == 0u) {
        return wd[q] & mask;
    } else if constexpr (sh + NBITS <= 32u) {
        return (wd[q] >> sh) & mask;
    } else {
        return ((wd[q] >> sh) | (wd[q + 1u] << (32u - sh))) & mask;
    }
}

// Decode one K=32 quarter (QUARTER_IDX in {0, 1, 2, 3}) of a lane's 128-weight
// trellis chain into the 16 half2 slots of the padded threadgroup tile row.
// For open_seg, `state` is pre-shifted by `lsh = state12 ? 4u : 0u` before
// quarter 0 so every step updates `state = ushort((uint(state) << k) | (bits << lsh))`
// with zero masking or select instructions.
template <uint RATE_Q4, bool OPEN_CHAIN, uint QUARTER_IDX, uint P>
inline void sioq_trellis_pair_ct(const thread uint* wd,
                                 thread ushort&     state,
                                 uint               lsh,
                                 ushort             r_mask,
                                 threadgroup half2* b2,
                                 bool               use_weyl16 = false) {
    constexpr uint s0_step = (QUARTER_IDX << 5u) + (P << 1u);
    if constexpr (!OPEN_CHAIN) {
        constexpr uint rev0 = sioq_rate_rev_bit_offset<RATE_Q4>(s0_step);
        constexpr uint rev1 = sioq_rate_rev_bit_offset<RATE_Q4>(s0_step + 1u);
        const ushort st0 = ushort((sioq_read_u16_window_ct<rev0>(wd) & r_mask) << lsh);
        const ushort st1 = ushort((sioq_read_u16_window_ct<rev1>(wd) & r_mask) << lsh);
        b2[P] = use_weyl16 ? half2(sioq_weyl16_to_half(st0), sioq_weyl16_to_half(st1)) : sioq_hash16_to_half2(st0, st1);
    } else {
        constexpr uint k0   = sioq_rate_step_bits<RATE_Q4>(s0_step & 3u);
        constexpr uint k1   = sioq_rate_step_bits<RATE_Q4>((s0_step + 1u) & 3u);
        constexpr uint pos0 = sioq_rate_bit_offset<RATE_Q4>(s0_step);
        const uint pair  = sioq_read_nbits_ct<pos0, k0 + k1>(wd);
        const uint bits0 = pair & ((1u << k0) - 1u);
        const uint bits1 = pair >> k0;
        state = ushort((uint(state) << k0) | (bits0 << lsh));
        const ushort st0 = state;
        state = ushort((uint(state) << k1) | (bits1 << lsh));
        const ushort st1 = state;
        b2[P] = use_weyl16 ? half2(sioq_weyl16_to_half(st0), sioq_weyl16_to_half(st1)) : sioq_hash16_to_half2(st0, st1);
    }
}

template <uint RATE_Q4, bool OPEN_CHAIN, uint QUARTER_IDX>
inline void sioq_trellis_decode_k32(const thread uint* wd,
                                    thread ushort&     state,
                                    uint               lsh,
                                    ushort             r_mask,
                                    threadgroup half2* b2,
                                    bool               use_weyl16 = false) {
    #define SIOQ_DECODE_P(P) sioq_trellis_pair_ct<RATE_Q4, OPEN_CHAIN, QUARTER_IDX, P>(wd, state, lsh, r_mask, b2, use_weyl16)
    SIOQ_DECODE_P( 0u); SIOQ_DECODE_P( 1u); SIOQ_DECODE_P( 2u); SIOQ_DECODE_P( 3u);
    SIOQ_DECODE_P( 4u); SIOQ_DECODE_P( 5u); SIOQ_DECODE_P( 6u); SIOQ_DECODE_P( 7u);
    SIOQ_DECODE_P( 8u); SIOQ_DECODE_P( 9u); SIOQ_DECODE_P(10u); SIOQ_DECODE_P(11u);
    SIOQ_DECODE_P(12u); SIOQ_DECODE_P(13u); SIOQ_DECODE_P(14u); SIOQ_DECODE_P(15u);
    #undef SIOQ_DECODE_P
}

inline void sioq_stage_moe_a_k32(const device half* A,
                                 const thread uint  src_rows[16],
                                 uint               rem_toks,
                                 uint               K,
                                 uint               k_col,
                                 uint               lane,
                                 threadgroup half*  tg_a) {
    const uint r0  = lane >> 2u;
    const uint r1  = r0 + 8u;
    const uint sub = lane & 3u;
    const uint4 v0 = (r0 < rem_toks)
        ? ((const device uint4*)(A + ulong(src_rows[r0]) * ulong(K) + ulong(k_col)))[sub]
        : uint4(0u);
    const uint4 v1 = (r1 < rem_toks)
        ? ((const device uint4*)(A + ulong(src_rows[r1]) * ulong(K) + ulong(k_col)))[sub]
        : uint4(0u);
    *(threadgroup uint4*)(tg_a + r0 * SIOQ_A_STRIDE + (sub << 3u)) = v0;
    *(threadgroup uint4*)(tg_a + r1 * SIOQ_A_STRIDE + (sub << 3u)) = v1;
}

inline void sioq_stage_moe_a_k32_tg(const device half*      A,
                                    const threadgroup uint* src_rows,
                                    uint                    rem_toks,
                                    uint                    K,
                                    uint                    k_col,
                                    uint                    lane,
                                    threadgroup half*       tg_a) {
    const uint r0  = lane >> 2u;
    const uint r1  = r0 + 8u;
    const uint sub = lane & 3u;
    const uint4 v0 = (r0 < rem_toks)
        ? ((const device uint4*)(A + ulong(src_rows[r0]) * ulong(K) + ulong(k_col)))[sub]
        : uint4(0u);
    const uint4 v1 = (r1 < rem_toks)
        ? ((const device uint4*)(A + ulong(src_rows[r1]) * ulong(K) + ulong(k_col)))[sub]
        : uint4(0u);
    *(threadgroup uint4*)(tg_a + r0 * SIOQ_A_STRIDE + (sub << 3u)) = v0;
    *(threadgroup uint4*)(tg_a + r1 * SIOQ_A_STRIDE + (sub << 3u)) = v1;
}

// ============================================================================
// 1. Unified Tier-T Dense GEMM Kernel (ring128 & open_seg, all 8 rates)
//    Grid: (N / 32, ceil(R / R_tile), 1), Threads/TG: (128, 1, 1)
// ============================================================================

template <uint RATE_Q4, bool OPEN_CHAIN>
kernel void sioq_lane_gemm_tmpl(
    device const half*       A          [[buffer(0)]],
    device const uint*       W_striped  [[buffer(1)]],
    device const half*       tile_scale [[buffer(2)]],
    device const ushort*     open_seeds [[buffer(3)]],
    device float*            C_out      [[buffer(4)]],
    constant SioqGemmParams& params     [[buffer(5)]],
    uint3                    tgid       [[threadgroup_position_in_grid]],
    uint                     sgi        [[simdgroup_index_in_threadgroup]],
    uint                     lane       [[thread_index_in_simdgroup]])
{
    // 8,704 B TG SRAM (3 TGs/core): 4 SGs x 32x34 half right tile during K-loop,
    // then aliased to 4 x 512 float (8,192 B) for fixed ascending-K fp32 exit joins.
    alignas(16) threadgroup half tg_sram[4 * 32 * SIOQ_B_STRIDE];
    threadgroup half* tg_b = tg_sram + sgi * (32u * SIOQ_B_STRIDE);

    constexpr auto shape_mul = matmul2d_descriptor(
        16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto shape_mac = matmul2d_descriptor(
        16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape_mul, execution_simdgroup> op_mul;
    matmul2d<shape_mac, execution_simdgroup> op_mac;

    const uint n_tile     = tgid.x;
    const uint n_base     = n_tile << 5u;
    const uint r_tile     = SIOQ_TM << 4u;
    const uint row_base   = params.row_offset + tgid.y * r_tile;
    const uint total_g128 = params.K >> 7u;
    const uint iters      = max(1u, params.iters);
    const bool bench_stream = (params.flags & SIOQ_FLAG_STREAM_BENCH) != 0u;

    const uint g_start = (total_g128 * sgi) >> 2u;
    const uint g_end   = (total_g128 * (sgi + 1u)) >> 2u;

    tensor<device half, SioqDE2, tensor_inline> a_ten(
        (metal::__tensor_detail::__tensor_data_handle_t<device half>)A,
        SioqDE2(int32_t(bench_stream ? 64u : params.K), int32_t(params.M)));
    auto a0 = a_ten.slice(0, 0);

    tensor<threadgroup half, SioqDE2, tensor_inline> b_tg(
        (metal::__tensor_detail::__tensor_data_handle_t<threadgroup half>)tg_b,
        SioqDE2(32, 32),
        array<int32_t, 2>({1, int32_t(SIOQ_B_STRIDE)}));
    auto P = op_mul.template get_destination_cooperative_tensor<
                 metal::remove_addrspace_t<decltype(a0)>,
                 metal::remove_addrspace_t<decltype(b_tg)>,
                 float>();
    const uint pc = P.get_capacity();
    threadgroup half2* b2 = (threadgroup half2*)(tg_b + lane * SIOQ_B_STRIDE);

    float C[4][16];
    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        if (m < SIOQ_TM) {
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) {
                C[m][j] = 0.0f;
            }
        }
    }

    constexpr uint GROUP_WORDS = 32u * RATE_Q4;
    const ulong w_tile_word_base = bench_stream
        ? (ulong(tgid.x * 4u + sgi) * ulong(params.slice_bytes >> 2u))
        : (ulong(n_tile) * ulong(total_g128) * ulong(GROUP_WORDS));
    const bool   state12    = (params.flags & SIOQ_FLAG_STATE12) != 0u;
    const bool   use_weyl16 = (params.flags & SIOQ_FLAG_CB_TFQ5_WEYL16) != 0u;
    const uint   lsh        = state12 ? 4u : 0u;
    const ushort r_mask     = state12 ? ushort(0x0FFFu) : ushort(0xFFFFu);

    if (g_start < g_end) {
        uint nxt[RATE_Q4];
        {
            const ulong off0 = bench_stream ? 0ul : (ulong(g_start) * ulong(GROUP_WORDS));
            sioq_load_stripe_32x128<RATE_Q4>(W_striped + w_tile_word_base + off0, lane, nxt);
        }

        for (uint it = 0u; it < iters; ++it) {
            for (uint g = g_start; g < g_end; ++g) {
                uint wd[RATE_Q4 + 1u];
                #pragma unroll
                for (uint w = 0u; w < RATE_Q4; ++w) {
                    wd[w] = nxt[w];
                }
                wd[RATE_Q4] = wd[0];

                const bool has_next_g = (g + 1u < g_end);
                if (has_next_g || (it + 1u < iters)) {
                    const uint gn = has_next_g ? (g + 1u) : g_start;
                    const ulong offn = bench_stream
                        ? (ulong(gn - g_start) * ulong(GROUP_WORDS))
                        : (ulong(gn) * ulong(GROUP_WORDS));
                    sioq_load_stripe_32x128<RATE_Q4>(W_striped + w_tile_word_base + offn, lane, nxt);
                }

                const float sc = bench_stream
                    ? 0x1p-6f
                    : float(tile_scale[(n_base >> 7u) * total_g128 + g]);

                ushort open_st = 0u;
                if constexpr (OPEN_CHAIN) {
                    const ushort raw_seed = bench_stream
                        ? ushort(lane * 17u + g)
                        : open_seeds[(n_base + lane) * total_g128 + g];
                    open_st = ushort(uint(raw_seed) << lsh);
                }

                // Half 0 (k = 0..31, 32..63)
                {
                    float H[4][16];
                    sioq_trellis_decode_k32<RATE_Q4, OPEN_CHAIN, 0u>(wd, open_st, lsh, r_mask, b2, use_weyl16);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    const int k_q0 = bench_stream ? 0 : int(g << 7u);
                    #pragma unroll
                    for (uint m = 0u; m < 4u; ++m) {
                        if (m < SIOQ_TM) {
                            auto x = a_ten.slice(k_q0, int(row_base + (m << 4u)));
                            op_mul.run(x, b_tg, P);
                            #pragma unroll
                            for (uint j = 0u; j < pc; ++j) {
                                H[m][j] = P[j];
                            }
                        }
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);

                    sioq_trellis_decode_k32<RATE_Q4, OPEN_CHAIN, 1u>(wd, open_st, lsh, r_mask, b2, use_weyl16);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    const int k_q1 = bench_stream ? 0 : int((g << 7u) + 32u);
                    #pragma unroll
                    for (uint m = 0u; m < 4u; ++m) {
                        if (m < SIOQ_TM) {
                            #pragma unroll
                            for (uint j = 0u; j < pc; ++j) {
                                P[j] = H[m][j];
                            }
                            auto x = a_ten.slice(k_q1, int(row_base + (m << 4u)));
                            op_mac.run(x, b_tg, P);
                            #pragma unroll
                            for (uint j = 0u; j < pc; ++j) {
                                C[m][j] = fma(sc, P[j], C[m][j]);
                            }
                        }
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }

                // Half 1 (k = 64..95, 96..127)
                {
                    float H[4][16];
                    sioq_trellis_decode_k32<RATE_Q4, OPEN_CHAIN, 2u>(wd, open_st, lsh, r_mask, b2, use_weyl16);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    const int k_q2 = bench_stream ? 0 : int((g << 7u) + 64u);
                    #pragma unroll
                    for (uint m = 0u; m < 4u; ++m) {
                        if (m < SIOQ_TM) {
                            auto x = a_ten.slice(k_q2, int(row_base + (m << 4u)));
                            op_mul.run(x, b_tg, P);
                            #pragma unroll
                            for (uint j = 0u; j < pc; ++j) {
                                H[m][j] = P[j];
                            }
                        }
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);

                    sioq_trellis_decode_k32<RATE_Q4, OPEN_CHAIN, 3u>(wd, open_st, lsh, r_mask, b2, use_weyl16);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    const int k_q3 = bench_stream ? 0 : int((g << 7u) + 96u);
                    #pragma unroll
                    for (uint m = 0u; m < 4u; ++m) {
                        if (m < SIOQ_TM) {
                            #pragma unroll
                            for (uint j = 0u; j < pc; ++j) {
                                P[j] = H[m][j];
                            }
                            auto x = a_ten.slice(k_q3, int(row_base + (m << 4u)));
                            op_mac.run(x, b_tg, P);
                            #pragma unroll
                            for (uint j = 0u; j < pc; ++j) {
                                C[m][j] = fma(sc, P[j], C[m][j]);
                            }
                        }
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* tg_partials = (threadgroup float*)tg_sram;
    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        if (m >= SIOQ_TM) break;
        #pragma unroll
        for (uint j = 0u; j < pc; ++j) {
            const auto idx = P.get_multidimensional_index(j);
            tg_partials[sgi * 512u + uint(idx[1]) * 32u + uint(idx[0])] = C[m][j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgi == 0u) {
            const uint col_local  = lane;
            const uint col_global = n_base + col_local;
            for (uint r_loc = 0u; r_loc < 16u; ++r_loc) {
                const uint elem = r_loc * 32u + col_local;
                float acc = tg_partials[0u * 512u + elem];
                acc += tg_partials[1u * 512u + elem];
                acc += tg_partials[2u * 512u + elem];
                acc += tg_partials[3u * 512u + elem];

                if (bench_stream) {
                    if (r_loc == 0u && m == 0u) {
                        C_out[tgid.x * 32u + col_local] = acc;
                    }
                } else {
                    const uint r_global = row_base + (m << 4u) + r_loc;
                    if (r_global < params.M && col_global < params.N) {
                        C_out[ulong(r_global) * ulong(params.N) + ulong(col_global)] = acc;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define SIOQ_INSTANTIATE_LANE(NAME, RQ4, OPEN_F)                                \
    template [[host_name("sioq_lane_" #NAME)]]                                  \
    kernel void sioq_lane_gemm_tmpl<RQ4, OPEN_F>(                               \
        device const half*, device const uint*, device const half*,             \
        device const ushort*, device float*, constant SioqGemmParams&,          \
        uint3, uint, uint);

SIOQ_INSTANTIATE_LANE(ring128_200,  8u, false)
SIOQ_INSTANTIATE_LANE(ring128_225,  9u, false)
SIOQ_INSTANTIATE_LANE(ring128_250, 10u, false)
SIOQ_INSTANTIATE_LANE(ring128_275, 11u, false)
SIOQ_INSTANTIATE_LANE(ring128_300, 12u, false)
SIOQ_INSTANTIATE_LANE(ring128_325, 13u, false)
SIOQ_INSTANTIATE_LANE(ring128_350, 14u, false)
SIOQ_INSTANTIATE_LANE(ring128_400, 16u, false)

SIOQ_INSTANTIATE_LANE(open_200,  8u, true)
SIOQ_INSTANTIATE_LANE(open_225,  9u, true)
SIOQ_INSTANTIATE_LANE(open_250, 10u, true)
SIOQ_INSTANTIATE_LANE(open_275, 11u, true)
SIOQ_INSTANTIATE_LANE(open_300, 12u, true)
SIOQ_INSTANTIATE_LANE(open_325, 13u, true)
SIOQ_INSTANTIATE_LANE(open_350, 14u, true)
SIOQ_INSTANTIATE_LANE(open_400, 16u, true)

// ============================================================================
// 2. Paired w1 (Gate) + w3 (Up) SwiGLU Input-Reuse Kernel: silu(gate) * up
// ============================================================================

template <uint RATE_Q4, bool OPEN_CHAIN>
inline void sioq_lane_paired_gate_up_impl(
    device const half*       A,
    device const uint*       W_gate,
    device const half*       scale_gate,
    device const uint*       W_up,
    device const half*       scale_up,
    device float*            C_out,
    constant SioqGemmParams& params,
    threadgroup half*        tg_sram,
    uint3                    tgid,
    uint                     sgi,
    uint                     lane)
{
    constexpr auto shape_mul = matmul2d_descriptor(
        16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto shape_mac = matmul2d_descriptor(
        16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape_mul, execution_simdgroup> op_mul;
    matmul2d<shape_mac, execution_simdgroup> op_mac;

    const uint n_tile     = tgid.x;
    const uint n_base     = n_tile << 5u;
    const uint r_tile     = SIOQ_TM << 4u;
    const uint row_base   = params.row_offset + tgid.y * r_tile;
    const uint total_g128 = params.K >> 7u;
    const uint iters      = max(1u, params.iters);
    const bool bench_stream = (params.flags & SIOQ_FLAG_STREAM_BENCH) != 0u;

    const uint g_start = (total_g128 * sgi) >> 2u;
    const uint g_end   = (total_g128 * (sgi + 1u)) >> 2u;

    tensor<device half, SioqDE2, tensor_inline> a_ten(
        (metal::__tensor_detail::__tensor_data_handle_t<device half>)A,
        SioqDE2(int32_t(bench_stream ? 64u : params.K), int32_t(params.M)));
    auto a0 = a_ten.slice(0, 0);

    threadgroup half* tg_b = tg_sram + sgi * (32u * SIOQ_B_STRIDE);
    tensor<threadgroup half, SioqDE2, tensor_inline> b_tg(
        (metal::__tensor_detail::__tensor_data_handle_t<threadgroup half>)tg_b,
        SioqDE2(32, 32),
        array<int32_t, 2>({1, int32_t(SIOQ_B_STRIDE)}));
    auto P = op_mul.template get_destination_cooperative_tensor<
                 metal::remove_addrspace_t<decltype(a0)>,
                 metal::remove_addrspace_t<decltype(b_tg)>,
                 float>();
    const uint pc = P.get_capacity();
    threadgroup half2* b2 = (threadgroup half2*)(tg_b + lane * SIOQ_B_STRIDE);

    float C_gate[4][16];
    float C_up[4][16];
    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        if (m < SIOQ_TM) {
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) {
                C_gate[m][j] = 0.0f;
                C_up[m][j]   = 0.0f;
            }
        }
    }

    constexpr uint GROUP_WORDS = 32u * RATE_Q4;
    const ulong w_tile_base = bench_stream
        ? (ulong(tgid.x * 4u + sgi) * ulong(params.slice_bytes >> 2u))
        : (ulong(n_tile) * ulong(total_g128) * ulong(GROUP_WORDS));
    const bool   state12    = (params.flags & SIOQ_FLAG_STATE12) != 0u;
    const bool   use_weyl16 = (params.flags & SIOQ_FLAG_CB_TFQ5_WEYL16) != 0u;
    const uint   lsh        = state12 ? 4u : 0u;
    const ushort r_mask     = state12 ? ushort(0x0FFFu) : ushort(0xFFFFu);

    for (uint it = 0u; it < iters; ++it) {
        for (uint g = g_start; g < g_end; ++g) {
            const ulong goff = bench_stream
                ? (ulong(g - g_start) * ulong(GROUP_WORDS))
                : (ulong(g) * ulong(GROUP_WORDS));
            const float sc_g = bench_stream ? 0x1p-6f : float(scale_gate[(n_base >> 7u) * total_g128 + g]);
            const float sc_u = bench_stream ? 0x1p-6f : float(scale_up[(n_base >> 7u) * total_g128 + g]);
            ushort dummy_st_g = 0u;
            ushort dummy_st_u = 0u;

            {
                uint wd_g[RATE_Q4 + 1u];
                sioq_load_stripe_32x128<RATE_Q4>(W_gate + w_tile_base + goff, lane, wd_g);
                wd_g[RATE_Q4] = wd_g[0];
                float H[4][16];

                sioq_trellis_decode_k32<RATE_Q4, OPEN_CHAIN, 0u>(wd_g, dummy_st_g, lsh, r_mask, b2, use_weyl16);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                const int k0 = bench_stream ? 0 : int(g << 7u);
                #pragma unroll
                for (uint m = 0u; m < 4u; ++m) {
                    if (m < SIOQ_TM) {
                        auto x = a_ten.slice(k0, int(row_base + (m << 4u)));
                        op_mul.run(x, b_tg, P);
                        #pragma unroll
                        for (uint j = 0u; j < pc; ++j) H[m][j] = P[j];
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                sioq_trellis_decode_k32<RATE_Q4, OPEN_CHAIN, 1u>(wd_g, dummy_st_g, lsh, r_mask, b2, use_weyl16);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                const int k1 = bench_stream ? 0 : int((g << 7u) + 32u);
                #pragma unroll
                for (uint m = 0u; m < 4u; ++m) {
                    if (m < SIOQ_TM) {
                        #pragma unroll
                        for (uint j = 0u; j < pc; ++j) P[j] = H[m][j];
                        auto x = a_ten.slice(k1, int(row_base + (m << 4u)));
                        op_mac.run(x, b_tg, P);
                        #pragma unroll
                        for (uint j = 0u; j < pc; ++j) C_gate[m][j] = fma(sc_g, P[j], C_gate[m][j]);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                sioq_trellis_decode_k32<RATE_Q4, OPEN_CHAIN, 2u>(wd_g, dummy_st_g, lsh, r_mask, b2, use_weyl16);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                const int k2 = bench_stream ? 0 : int((g << 7u) + 64u);
                #pragma unroll
                for (uint m = 0u; m < 4u; ++m) {
                    if (m < SIOQ_TM) {
                        auto x = a_ten.slice(k2, int(row_base + (m << 4u)));
                        op_mul.run(x, b_tg, P);
                        #pragma unroll
                        for (uint j = 0u; j < pc; ++j) H[m][j] = P[j];
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                sioq_trellis_decode_k32<RATE_Q4, OPEN_CHAIN, 3u>(wd_g, dummy_st_g, lsh, r_mask, b2, use_weyl16);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                const int k3 = bench_stream ? 0 : int((g << 7u) + 96u);
                #pragma unroll
                for (uint m = 0u; m < 4u; ++m) {
                    if (m < SIOQ_TM) {
                        #pragma unroll
                        for (uint j = 0u; j < pc; ++j) P[j] = H[m][j];
                        auto x = a_ten.slice(k3, int(row_base + (m << 4u)));
                        op_mac.run(x, b_tg, P);
                        #pragma unroll
                        for (uint j = 0u; j < pc; ++j) C_gate[m][j] = fma(sc_g, P[j], C_gate[m][j]);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }

            {
                uint wd_u[RATE_Q4 + 1u];
                sioq_load_stripe_32x128<RATE_Q4>(W_up + w_tile_base + goff, lane, wd_u);
                wd_u[RATE_Q4] = wd_u[0];
                float H[4][16];

                sioq_trellis_decode_k32<RATE_Q4, OPEN_CHAIN, 0u>(wd_u, dummy_st_u, lsh, r_mask, b2, use_weyl16);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                const int k0 = bench_stream ? 0 : int(g << 7u);
                #pragma unroll
                for (uint m = 0u; m < 4u; ++m) {
                    if (m < SIOQ_TM) {
                        auto x = a_ten.slice(k0, int(row_base + (m << 4u)));
                        op_mul.run(x, b_tg, P);
                        #pragma unroll
                        for (uint j = 0u; j < pc; ++j) H[m][j] = P[j];
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                sioq_trellis_decode_k32<RATE_Q4, OPEN_CHAIN, 1u>(wd_u, dummy_st_u, lsh, r_mask, b2, use_weyl16);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                const int k1 = bench_stream ? 0 : int((g << 7u) + 32u);
                #pragma unroll
                for (uint m = 0u; m < 4u; ++m) {
                    if (m < SIOQ_TM) {
                        #pragma unroll
                        for (uint j = 0u; j < pc; ++j) P[j] = H[m][j];
                        auto x = a_ten.slice(k1, int(row_base + (m << 4u)));
                        op_mac.run(x, b_tg, P);
                        #pragma unroll
                        for (uint j = 0u; j < pc; ++j) C_up[m][j] = fma(sc_u, P[j], C_up[m][j]);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                sioq_trellis_decode_k32<RATE_Q4, OPEN_CHAIN, 2u>(wd_u, dummy_st_u, lsh, r_mask, b2, use_weyl16);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                const int k2 = bench_stream ? 0 : int((g << 7u) + 64u);
                #pragma unroll
                for (uint m = 0u; m < 4u; ++m) {
                    if (m < SIOQ_TM) {
                        auto x = a_ten.slice(k2, int(row_base + (m << 4u)));
                        op_mul.run(x, b_tg, P);
                        #pragma unroll
                        for (uint j = 0u; j < pc; ++j) H[m][j] = P[j];
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                sioq_trellis_decode_k32<RATE_Q4, OPEN_CHAIN, 3u>(wd_u, dummy_st_u, lsh, r_mask, b2, use_weyl16);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                const int k3 = bench_stream ? 0 : int((g << 7u) + 96u);
                #pragma unroll
                for (uint m = 0u; m < 4u; ++m) {
                    if (m < SIOQ_TM) {
                        #pragma unroll
                        for (uint j = 0u; j < pc; ++j) P[j] = H[m][j];
                        auto x = a_ten.slice(k3, int(row_base + (m << 4u)));
                        op_mac.run(x, b_tg, P);
                        #pragma unroll
                        for (uint j = 0u; j < pc; ++j) C_up[m][j] = fma(sc_u, P[j], C_up[m][j]);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    // Two-stage exit join reusing 8 KiB tg_partials so total TG SRAM stays 8,704 B (3 TGs/core!)
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* tg_partials = (threadgroup float*)tg_sram;
    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        if (m >= SIOQ_TM) break;
        #pragma unroll
        for (uint j = 0u; j < pc; ++j) {
            const auto idx = P.get_multidimensional_index(j);
            tg_partials[sgi * 512u + uint(idx[1]) * 32u + uint(idx[0])] = C_gate[m][j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float g_vals[16];
        if (sgi == 0u) {
            #pragma unroll
            for (uint r_loc = 0u; r_loc < 16u; ++r_loc) {
                const uint elem = r_loc * 32u + lane;
                float gv = tg_partials[0u * 512u + elem];
                gv += tg_partials[1u * 512u + elem];
                gv += tg_partials[2u * 512u + elem];
                gv += tg_partials[3u * 512u + elem];
                g_vals[r_loc] = gv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint j = 0u; j < pc; ++j) {
            const auto idx = P.get_multidimensional_index(j);
            tg_partials[sgi * 512u + uint(idx[1]) * 32u + uint(idx[0])] = C_up[m][j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgi == 0u) {
            const uint col_local  = lane;
            const uint col_global = n_base + col_local;
            for (uint r_loc = 0u; r_loc < 16u; ++r_loc) {
                const uint elem = r_loc * 32u + col_local;
                float u_val = tg_partials[0u * 512u + elem];
                u_val += tg_partials[1u * 512u + elem];
                u_val += tg_partials[2u * 512u + elem];
                u_val += tg_partials[3u * 512u + elem];

                const float g_val  = g_vals[r_loc];
                const float swiglu = (g_val / (1.0f + exp(-g_val))) * u_val;

                if (bench_stream) {
                    if (r_loc == 0u && m == 0u) {
                        C_out[tgid.x * 32u + col_local] = swiglu;
                    }
                } else {
                    const uint r_global = row_base + (m << 4u) + r_loc;
                    if (r_global < params.M && col_global < params.N) {
                        C_out[ulong(r_global) * ulong(params.N) + ulong(col_global)] = swiglu;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void sioq_lane_paired_gate_up(
    device const half*       A          [[buffer(0)]],
    device const uint*       W_gate     [[buffer(1)]],
    device const half*       scale_gate [[buffer(2)]],
    device const uint*       W_up       [[buffer(3)]],
    device const half*       scale_up   [[buffer(4)]],
    device float*            C_out      [[buffer(5)]],
    constant SioqGemmParams& params     [[buffer(6)]],
    uint3                    tgid       [[threadgroup_position_in_grid]],
    uint                     sgi        [[simdgroup_index_in_threadgroup]],
    uint                     lane       [[thread_index_in_simdgroup]])
{
    alignas(16) threadgroup half tg_sram[4 * 32 * SIOQ_B_STRIDE]; // 8,704 B -> 3 TGs/core
    switch (params.rate_q4) {
        case  8u: sioq_lane_paired_gate_up_impl< 8u, false>(A, W_gate, scale_gate, W_up, scale_up, C_out, params, tg_sram, tgid, sgi, lane); break;
        case  9u: sioq_lane_paired_gate_up_impl< 9u, false>(A, W_gate, scale_gate, W_up, scale_up, C_out, params, tg_sram, tgid, sgi, lane); break;
        case 10u: sioq_lane_paired_gate_up_impl<10u, false>(A, W_gate, scale_gate, W_up, scale_up, C_out, params, tg_sram, tgid, sgi, lane); break;
        case 11u: sioq_lane_paired_gate_up_impl<11u, false>(A, W_gate, scale_gate, W_up, scale_up, C_out, params, tg_sram, tgid, sgi, lane); break;
        case 13u: sioq_lane_paired_gate_up_impl<13u, false>(A, W_gate, scale_gate, W_up, scale_up, C_out, params, tg_sram, tgid, sgi, lane); break;
        case 14u: sioq_lane_paired_gate_up_impl<14u, false>(A, W_gate, scale_gate, W_up, scale_up, C_out, params, tg_sram, tgid, sgi, lane); break;
        case 16u: sioq_lane_paired_gate_up_impl<16u, false>(A, W_gate, scale_gate, W_up, scale_up, C_out, params, tg_sram, tgid, sgi, lane); break;
        default:  sioq_lane_paired_gate_up_impl<12u, false>(A, W_gate, scale_gate, W_up, scale_up, C_out, params, tg_sram, tgid, sgi, lane); break;
    }
}

// ============================================================================
// 3. M=16 NAX Grouped MoE Indirect Kernel (Decode & Prefill)
//    - Specialized compile-time kernels `sioq_lane_moe_{ring128,open}_{200..400}`
//      (zero runtime rate switch or open_chain branch!) + generic fallback
//      `sioq_lane_moe_m16_indirect`
//    - 13.5 KiB total TG SRAM (5,120 B tg_a + 8,704 B tg_b <= 16 KiB -> 2 TGs/core!)
//    - Software-pipelined stripe prefetch + 2x uint4 vector gather loads +
//      zero-bank-conflict SIOQ_B_STRIDE = 34 hardware tensor_inline DMA
// ============================================================================

template <uint RATE_Q4, bool OPEN_CHAIN, bool MIXED = false>
inline void sioq_lane_moe_m16_tmpl_impl(
    device const half*                 A,
    device const uint*                 W_bank,
    device const half*                 tile_scales_bank,
    device const SioqMoeJob*           jobs,
    device const uint*                 grouped_rows,
    device const float*                grouped_weights,
    device float*                      C_out,
    device const ushort*               open_seeds_bank,
    constant SioqGemmParams&           params,
    threadgroup half*                  tg_b_all,
    uint3                              tgid,
    uint                               sgi,
    uint                               lane,
    device const SioqExpertTierEntry*  tier_table = nullptr)
{
    const uint job_idx = tgid.y;
    if (job_idx >= params.num_jobs) {
        return;
    }

    const SioqMoeJob job = jobs[job_idx];
    if (job.token_count == 0u || job.m_tiles == 0u) {
        return;
    }

    const uint n_tile     = tgid.x;
    const uint n_base     = n_tile << 5u;
    const uint total_g128 = params.K >> 7u;
    const uint g_start    = (total_g128 * sgi) >> 2u;
    const uint g_end      = (total_g128 * (sgi + 1u)) >> 2u;

    constexpr auto shape_mul = matmul2d_descriptor(
        16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto shape_mac = matmul2d_descriptor(
        16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape_mul, execution_simdgroup> op_mul;
    matmul2d<shape_mac, execution_simdgroup> op_mac;

    // 0 B tg_a! Only 8,704 B tg_b -> 3 TGs/core (12 simdgroups/core) occupancy on Apple M5!
    const uint hx = (lane & 8u) + ((lane & 1u) << 2u);
    const uint hy = ((lane & 16u) >> 2u) | ((lane >> 1u) & 3u);

    threadgroup half* tg_b = tg_b_all + sgi * (32u * SIOQ_B_STRIDE);
    tensor<threadgroup half, SioqDE2, tensor_inline> b_tg(
        (metal::__tensor_detail::__tensor_data_handle_t<threadgroup half>)tg_b,
        SioqDE2(32, 32),
        array<int32_t, 2>({1, int32_t(SIOQ_B_STRIDE)}));
    auto left = op_mul.template get_left_input_cooperative_tensor<half, half, float>();
    auto P    = op_mul.template get_destination_cooperative_tensor<
                    metal::remove_addrspace_t<decltype(left)>,
                    metal::remove_addrspace_t<decltype(b_tg)>,
                    float>();
    const uint pc         = P.get_capacity();
    threadgroup half2* b2 = (threadgroup half2*)(tg_b + lane * SIOQ_B_STRIDE);
    threadgroup float* tg_partials = (threadgroup float*)tg_b_all;

    constexpr uint GROUP_WORDS = 32u * RATE_Q4;
    const ulong  expert_word_base  = MIXED
        ? (tier_table[job.expert_id].data_rel_off >> 2ul)
        : (ulong(job.expert_id) * ulong(params.stride_expert >> 2u));
    const ulong  tile_word_base    = expert_word_base + ulong(n_tile) * ulong(total_g128) * ulong(GROUP_WORDS);
    const ulong  expert_scale_base = MIXED
        ? (ulong(tier_table[job.expert_id].scale_rel_off) >> 1ul)
        : (ulong(job.expert_id) * ulong((params.N + 127u) >> 7u) * ulong(total_g128));
    const ulong  expert_seed_base  = ulong(job.expert_id) * ulong(params.N) * ulong(total_g128);
    const uint   ef                = MIXED ? (uint(tier_table[job.expert_id].flags) | (params.flags & SIOQ_FLAG_STATE12)) : params.flags;
    const bool   state12           = (ef & SIOQ_FLAG_STATE12) != 0u;
    const bool   use_weyl16        = MIXED
        ? ((tier_table[job.expert_id].codebook == 1u) || ((ef & SIOQ_FLAG_CB_TFQ5_WEYL16) != 0u))
        : ((params.flags & SIOQ_FLAG_CB_TFQ5_WEYL16) != 0u);
    const uint   lsh               = state12 ? 4u : 0u;
    const ushort r_mask            = state12 ? ushort(0x0FFFu) : ushort(0xFFFFu);
    const bool   direct_rows       = (params.flags & SIOQ_FLAG_DIRECT_ROWS) != 0u;

    for (uint mt = 0u; mt < job.m_tiles; ++mt) {
        const uint tok_base = mt << 4u;
        const uint rem_toks = (tok_base < job.token_count)
                            ? min(16u, job.token_count - tok_base)
                            : 0u;

        const bool v0_ok = (hy < rem_toks);
        const bool v1_ok = (hy + 8u < rem_toks);
        const uint sr0   = v0_ok ? (direct_rows ? (job.token_offset + tok_base + hy)      : grouped_rows[job.token_offset + tok_base + hy])      : 0u;
        const uint sr1   = v1_ok ? (direct_rows ? (job.token_offset + tok_base + hy + 8u) : grouped_rows[job.token_offset + tok_base + hy + 8u]) : 0u;
        const ulong rb0  = ulong(sr0) * ulong(params.K);
        const ulong rb1  = ulong(sr1) * ulong(params.K);

        float C[16];
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            C[j] = 0.0f;
        }

        if (g_start < g_end) {
            uint nxt[RATE_Q4];
            sioq_load_stripe_32x128<RATE_Q4>(
                W_bank + tile_word_base + ulong(g_start) * ulong(GROUP_WORDS), lane, nxt);

            for (uint g = g_start; g < g_end; ++g) {
                uint wd[RATE_Q4 + 1u];
                #pragma unroll
                for (uint w = 0u; w < RATE_Q4; ++w) {
                    wd[w] = nxt[w];
                }
                wd[RATE_Q4] = wd[0];

                if (g + 1u < g_end) {
                    sioq_load_stripe_32x128<RATE_Q4>(
                        W_bank + tile_word_base + ulong(g + 1u) * ulong(GROUP_WORDS), lane, nxt);
                }

                const float sc = float(tile_scales_bank[expert_scale_base + ulong(n_base >> 7u) * ulong(total_g128) + ulong(g)]);
                ushort open_st = 0u;
                if constexpr (OPEN_CHAIN) {
                    const ushort raw_seed = open_seeds_bank[expert_seed_base + ulong(n_base + lane) * ulong(total_g128) + ulong(g)];
                    open_st = ushort(uint(raw_seed) << lsh);
                }

                const uint k_base = g << 7u;

                #define SIOQ_LOAD_LEFT(KCOL) do { \
                    const half4 a0 = v0_ok ? *(const device half4*)(A + rb0 + ulong((KCOL) + hx))       : half4(0.0h); \
                    const half4 a1 = v0_ok ? *(const device half4*)(A + rb0 + ulong((KCOL) + 16u + hx)) : half4(0.0h); \
                    const half4 b0 = v1_ok ? *(const device half4*)(A + rb1 + ulong((KCOL) + hx))       : half4(0.0h); \
                    const half4 b1 = v1_ok ? *(const device half4*)(A + rb1 + ulong((KCOL) + 16u + hx)) : half4(0.0h); \
                    left[0]  = a0.x; left[1]  = a0.y; left[2]  = a0.z; left[3]  = a0.w; \
                    left[4]  = b0.x; left[5]  = b0.y; left[6]  = b0.z; left[7]  = b0.w; \
                    left[8]  = a1.x; left[9]  = a1.y; left[10] = a1.z; left[11] = a1.w; \
                    left[12] = b1.x; left[13] = b1.y; left[14] = b1.z; left[15] = b1.w; \
                } while (0)

                // Half 0 (k = 0..31, 32..63)
                {
                    sioq_trellis_decode_k32<RATE_Q4, OPEN_CHAIN, 0u>(wd, open_st, lsh, r_mask, b2, use_weyl16);
                    SIOQ_LOAD_LEFT(k_base);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    op_mul.run(left, b_tg, P);
                    simdgroup_barrier(mem_flags::mem_threadgroup);

                    sioq_trellis_decode_k32<RATE_Q4, OPEN_CHAIN, 1u>(wd, open_st, lsh, r_mask, b2, use_weyl16);
                    SIOQ_LOAD_LEFT(k_base + 32u);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    op_mac.run(left, b_tg, P);
                    #pragma unroll
                    for (uint j = 0u; j < pc; ++j) {
                        C[j] = fma(sc, P[j], C[j]);
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }

                // Half 1 (k = 64..95, 96..127)
                {
                    sioq_trellis_decode_k32<RATE_Q4, OPEN_CHAIN, 2u>(wd, open_st, lsh, r_mask, b2, use_weyl16);
                    SIOQ_LOAD_LEFT(k_base + 64u);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    op_mul.run(left, b_tg, P);
                    simdgroup_barrier(mem_flags::mem_threadgroup);

                    sioq_trellis_decode_k32<RATE_Q4, OPEN_CHAIN, 3u>(wd, open_st, lsh, r_mask, b2, use_weyl16);
                    SIOQ_LOAD_LEFT(k_base + 96u);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    op_mac.run(left, b_tg, P);
                    #pragma unroll
                    for (uint j = 0u; j < pc; ++j) {
                        C[j] = fma(sc, P[j], C[j]);
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }

                #undef SIOQ_LOAD_LEFT
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint j = 0u; j < pc; ++j) {
            const auto idx = P.get_multidimensional_index(j);
            tg_partials[sgi * 512u + uint(idx[1]) * 32u + uint(idx[0])] = C[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgi == 0u) {
            const uint col_local  = lane;
            const uint col_global = n_base + col_local;
            if (col_global < params.N) {
                for (uint r_loc = 0u; r_loc < rem_toks; ++r_loc) {
                    const uint elem = r_loc * 32u + col_local;
                    float acc = tg_partials[0u * 512u + elem];
                    acc += tg_partials[1u * 512u + elem];
                    acc += tg_partials[2u * 512u + elem];
                    acc += tg_partials[3u * 512u + elem];
                    const uint assign_idx = job.token_offset + tok_base + r_loc;
                    const float gw = grouped_weights[assign_idx];
                    C_out[ulong(assign_idx) * ulong(params.N) + ulong(col_global)] = acc * gw;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <uint RATE_Q4, bool OPEN_CHAIN>
kernel void sioq_lane_moe_m16_tmpl(
    device const half*       A                [[buffer(0)]],
    device const uint*       W_bank           [[buffer(1)]],
    device const half*       tile_scales_bank [[buffer(2)]],
    device const SioqMoeJob* jobs             [[buffer(3)]],
    device const uint*       grouped_rows     [[buffer(4)]],
    device const float*      grouped_weights  [[buffer(5)]],
    device float*            C_out            [[buffer(6)]],
    constant SioqGemmParams& params           [[buffer(7)]],
    device const ushort*     open_seeds_bank  [[buffer(8)]],
    uint3                    tgid             [[threadgroup_position_in_grid]],
    uint                     sgi              [[simdgroup_index_in_threadgroup]],
    uint                     lane             [[thread_index_in_simdgroup]])
{
    alignas(16) threadgroup half tg_b[4 * 32 * SIOQ_B_STRIDE]; // 8,704 B -> 3 TGs/core!
    sioq_lane_moe_m16_tmpl_impl<RATE_Q4, OPEN_CHAIN>(
        A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights,
        C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane);
}

#define SIOQ_INSTANTIATE_MOE(NAME, RQ4, OPEN_F)                                 \
    template [[host_name("sioq_lane_moe_" #NAME)]]                              \
    kernel void sioq_lane_moe_m16_tmpl<RQ4, OPEN_F>(                            \
        device const half*, device const uint*, device const half*,             \
        device const SioqMoeJob*, device const uint*, device const float*,      \
        device float*, constant SioqGemmParams&, device const ushort*,          \
        uint3, uint, uint);

SIOQ_INSTANTIATE_MOE(ring128_200,  8u, false)
SIOQ_INSTANTIATE_MOE(ring128_225,  9u, false)
SIOQ_INSTANTIATE_MOE(ring128_250, 10u, false)
SIOQ_INSTANTIATE_MOE(ring128_275, 11u, false)
SIOQ_INSTANTIATE_MOE(ring128_300, 12u, false)
SIOQ_INSTANTIATE_MOE(ring128_325, 13u, false)
SIOQ_INSTANTIATE_MOE(ring128_350, 14u, false)
SIOQ_INSTANTIATE_MOE(ring128_400, 16u, false)

SIOQ_INSTANTIATE_MOE(open_200,  8u, true)
SIOQ_INSTANTIATE_MOE(open_225,  9u, true)
SIOQ_INSTANTIATE_MOE(open_250, 10u, true)
SIOQ_INSTANTIATE_MOE(open_275, 11u, true)
SIOQ_INSTANTIATE_MOE(open_300, 12u, true)
SIOQ_INSTANTIATE_MOE(open_325, 13u, true)
SIOQ_INSTANTIATE_MOE(open_350, 14u, true)
SIOQ_INSTANTIATE_MOE(open_400, 16u, true)

template <uint RATE_Q4, bool OPEN_CHAIN>
kernel void sioq_lane_moe_dual_gu_tmpl(
    device const half*       A_gate          [[buffer(0)]],
    device const half*       A_up            [[buffer(1)]],
    device const uint*       W_gate          [[buffer(2)]],
    device const half*       scale_gate      [[buffer(3)]],
    device const ushort*     seeds_gate      [[buffer(4)]],
    device const uint*       W_up            [[buffer(5)]],
    device const half*       scale_up        [[buffer(6)]],
    device const ushort*     seeds_up        [[buffer(7)]],
    device const SioqMoeJob* jobs            [[buffer(8)]],
    device const uint*       grouped_rows    [[buffer(9)]],
    device const float*      grouped_weights [[buffer(10)]],
    device float*            C_gate          [[buffer(11)]],
    device float*            C_up            [[buffer(12)]],
    constant SioqGemmParams& params          [[buffer(13)]],
    uint3                    tgid            [[threadgroup_position_in_grid]],
    uint                     sgi             [[simdgroup_index_in_threadgroup]],
    uint                     lane            [[thread_index_in_simdgroup]])
{
    alignas(16) threadgroup half tg_b[4 * 32 * SIOQ_B_STRIDE]; // 8,704 B -> 3 TGs/core!
    const uint n_tiles_one = params.N >> 5u;
    const bool is_up       = (tgid.x >= n_tiles_one);
    const uint local_nt    = is_up ? (tgid.x - n_tiles_one) : tgid.x;
    sioq_lane_moe_m16_tmpl_impl<RATE_Q4, OPEN_CHAIN>(
        is_up ? A_up       : A_gate,
        is_up ? W_up       : W_gate,
        is_up ? scale_up   : scale_gate,
        jobs,
        grouped_rows,
        grouped_weights,
        is_up ? C_up       : C_gate,
        is_up ? seeds_up   : seeds_gate,
        params,
        tg_b,
        uint3(local_nt, tgid.y, tgid.z),
        sgi,
        lane);
}

#define SIOQ_INSTANTIATE_MOE_DUAL(NAME, RQ4, OPEN_F)                            \
    template [[host_name("sioq_lane_moe_dual_" #NAME)]]                         \
    kernel void sioq_lane_moe_dual_gu_tmpl<RQ4, OPEN_F>(                        \
        device const half*, device const half*,                                 \
        device const uint*, device const half*, device const ushort*,           \
        device const uint*, device const half*, device const ushort*,           \
        device const SioqMoeJob*, device const uint*, device const float*,      \
        device float*, device float*, constant SioqGemmParams&,                 \
        uint3, uint, uint);

SIOQ_INSTANTIATE_MOE_DUAL(ring128_200,  8u, false)
SIOQ_INSTANTIATE_MOE_DUAL(ring128_225,  9u, false)
SIOQ_INSTANTIATE_MOE_DUAL(ring128_250, 10u, false)
SIOQ_INSTANTIATE_MOE_DUAL(ring128_275, 11u, false)
SIOQ_INSTANTIATE_MOE_DUAL(ring128_300, 12u, false)
SIOQ_INSTANTIATE_MOE_DUAL(ring128_325, 13u, false)
SIOQ_INSTANTIATE_MOE_DUAL(ring128_350, 14u, false)
SIOQ_INSTANTIATE_MOE_DUAL(ring128_400, 16u, false)

SIOQ_INSTANTIATE_MOE_DUAL(open_200,  8u, true)
SIOQ_INSTANTIATE_MOE_DUAL(open_225,  9u, true)
SIOQ_INSTANTIATE_MOE_DUAL(open_250, 10u, true)
SIOQ_INSTANTIATE_MOE_DUAL(open_275, 11u, true)
SIOQ_INSTANTIATE_MOE_DUAL(open_300, 12u, true)
SIOQ_INSTANTIATE_MOE_DUAL(open_325, 13u, true)
SIOQ_INSTANTIATE_MOE_DUAL(open_350, 14u, true)
SIOQ_INSTANTIATE_MOE_DUAL(open_400, 16u, true)

// ============================================================================
// 3b. Spill-Free M=32 (2-Tile Weight-Reuse, 0 B tg_a, 3 TGs/Core) Prompt MoE
//     - 8,704 B TG SRAM (<= 10.6 KiB -> 3 TGs/core = 12 simdgroups/core!)
//     - Only 48 float accumulator VGPRs (C[2][16] + H0[16]; Tile 1's Q0 result
//       lives directly inside P[0..15]!) -> ZERO register spilling!
// ============================================================================

template <uint RATE_Q4, bool OPEN_CHAIN, bool MIXED = false>
inline void sioq_lane_moe_m64_tmpl_impl(
    device const half*                 A,
    device const uint*                 W_bank,
    device const half*                 tile_scales_bank,
    device const SioqMoeJob*           jobs,
    device const uint*                 grouped_rows,
    device const float*                grouped_weights,
    device float*                      C_out,
    device const ushort*               open_seeds_bank,
    constant SioqGemmParams&           params,
    threadgroup half*                  tg_b_all,
    uint3                              tgid,
    uint                               sgi,
    uint                               lane,
    device const SioqExpertTierEntry*  tier_table = nullptr)
{
    const uint job_idx = tgid.y;
    if (job_idx >= params.num_jobs) return;

    const SioqMoeJob job = jobs[job_idx];
    if (job.token_count == 0u || job.m_tiles == 0u) return;

    const uint n_tile     = tgid.x;
    const uint n_base     = n_tile << 5u;
    const uint total_g128 = params.K >> 7u;
    const uint g_start    = (total_g128 * sgi) >> 2u;
    const uint g_end      = (total_g128 * (sgi + 1u)) >> 2u;

    constexpr auto shape_mul = matmul2d_descriptor(
        16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto shape_mac = matmul2d_descriptor(
        16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape_mul, execution_simdgroup> op_mul;
    matmul2d<shape_mac, execution_simdgroup> op_mac;

    const uint hx = (lane & 8u) + ((lane & 1u) << 2u);
    const uint hy = ((lane & 16u) >> 2u) | ((lane >> 1u) & 3u);

    threadgroup half* tg_b = tg_b_all + sgi * (32u * SIOQ_B_STRIDE);
    tensor<threadgroup half, SioqDE2, tensor_inline> b_tg(
        (metal::__tensor_detail::__tensor_data_handle_t<threadgroup half>)tg_b,
        SioqDE2(32, 32),
        array<int32_t, 2>({1, int32_t(SIOQ_B_STRIDE)}));
    auto left = op_mul.template get_left_input_cooperative_tensor<half, half, float>();
    auto P    = op_mul.template get_destination_cooperative_tensor<
                    metal::remove_addrspace_t<decltype(left)>,
                    metal::remove_addrspace_t<decltype(b_tg)>,
                    float>();
    const uint pc         = P.get_capacity();
    threadgroup half2* b2 = (threadgroup half2*)(tg_b + lane * SIOQ_B_STRIDE);
    threadgroup float* tg_partials = (threadgroup float*)tg_b_all;

    constexpr uint GROUP_WORDS = 32u * RATE_Q4;
    const ulong  expert_word_base  = MIXED
        ? (tier_table[job.expert_id].data_rel_off >> 2ul)
        : (ulong(job.expert_id) * ulong(params.stride_expert >> 2u));
    const ulong  tile_word_base    = expert_word_base + ulong(n_tile) * ulong(total_g128) * ulong(GROUP_WORDS);
    const ulong  expert_scale_base = MIXED
        ? (ulong(tier_table[job.expert_id].scale_rel_off) >> 1ul)
        : (ulong(job.expert_id) * ulong((params.N + 127u) >> 7u) * ulong(total_g128));
    const ulong  expert_seed_base  = ulong(job.expert_id) * ulong(params.N) * ulong(total_g128);
    const uint   ef                = MIXED ? (uint(tier_table[job.expert_id].flags) | (params.flags & SIOQ_FLAG_STATE12)) : params.flags;
    const bool   state12           = (ef & SIOQ_FLAG_STATE12) != 0u;
    const bool   use_weyl16        = MIXED
        ? ((tier_table[job.expert_id].codebook == 1u) || ((ef & SIOQ_FLAG_CB_TFQ5_WEYL16) != 0u))
        : ((params.flags & SIOQ_FLAG_CB_TFQ5_WEYL16) != 0u);
    const uint   lsh               = state12 ? 4u : 0u;
    const ushort r_mask            = state12 ? ushort(0x0FFFu) : ushort(0xFFFFu);
    const bool   direct_rows       = (params.flags & SIOQ_FLAG_DIRECT_ROWS) != 0u;

    for (uint mt_base = 0u; mt_base < job.m_tiles; mt_base += 2u) {
        const uint nt       = min(2u, job.m_tiles - mt_base);
        const uint blk_base = mt_base << 4u;
        const uint blk_toks = (blk_base < job.token_count) ? min(32u, job.token_count - blk_base) : 0u;

        const bool v00_ok = (hy < blk_toks);
        const bool v01_ok = (hy + 8u < blk_toks);
        const bool v10_ok = (16u + hy < blk_toks);
        const bool v11_ok = (24u + hy < blk_toks);

        const uint sr00 = v00_ok ? (direct_rows ? (job.token_offset + blk_base + hy)       : grouped_rows[job.token_offset + blk_base + hy])       : 0u;
        const uint sr01 = v01_ok ? (direct_rows ? (job.token_offset + blk_base + hy + 8u)  : grouped_rows[job.token_offset + blk_base + hy + 8u])  : 0u;
        const uint sr10 = v10_ok ? (direct_rows ? (job.token_offset + blk_base + 16u + hy) : grouped_rows[job.token_offset + blk_base + 16u + hy]) : 0u;
        const uint sr11 = v11_ok ? (direct_rows ? (job.token_offset + blk_base + 24u + hy) : grouped_rows[job.token_offset + blk_base + 24u + hy]) : 0u;

        const ulong rb00 = ulong(sr00) * ulong(params.K);
        const ulong rb01 = ulong(sr01) * ulong(params.K);
        const ulong rb10 = ulong(sr10) * ulong(params.K);
        const ulong rb11 = ulong(sr11) * ulong(params.K);

        float C[2][16];
        #pragma unroll
        for (uint m = 0u; m < 2u; ++m) {
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) C[m][j] = 0.0f;
        }

        if (g_start < g_end) {
            uint nxt[RATE_Q4];
            sioq_load_stripe_32x128<RATE_Q4>(
                W_bank + tile_word_base + ulong(g_start) * ulong(GROUP_WORDS), lane, nxt);

            for (uint g = g_start; g < g_end; ++g) {
                uint wd[RATE_Q4 + 1u];
                #pragma unroll
                for (uint w = 0u; w < RATE_Q4; ++w) wd[w] = nxt[w];
                wd[RATE_Q4] = wd[0];

                if (g + 1u < g_end) {
                    sioq_load_stripe_32x128<RATE_Q4>(
                        W_bank + tile_word_base + ulong(g + 1u) * ulong(GROUP_WORDS), lane, nxt);
                }

                const float sc = float(tile_scales_bank[expert_scale_base + ulong(n_base >> 7u) * ulong(total_g128) + ulong(g)]);
                ushort open_st = 0u;
                if constexpr (OPEN_CHAIN) {
                    const ushort raw_seed = open_seeds_bank[expert_seed_base + ulong(n_base + lane) * ulong(total_g128) + ulong(g)];
                    open_st = ushort(uint(raw_seed) << lsh);
                }
                const uint k_base = g << 7u;

                #define SIOQ_LOAD_M_LEFT(RB0, RB1, OK0, OK1, KCOL) do { \
                    const half4 a0 = (OK0) ? *(const device half4*)(A + (RB0) + ulong((KCOL) + hx))       : half4(0.0h); \
                    const half4 a1 = (OK0) ? *(const device half4*)(A + (RB0) + ulong((KCOL) + 16u + hx)) : half4(0.0h); \
                    const half4 b0 = (OK1) ? *(const device half4*)(A + (RB1) + ulong((KCOL) + hx))       : half4(0.0h); \
                    const half4 b1 = (OK1) ? *(const device half4*)(A + (RB1) + ulong((KCOL) + 16u + hx)) : half4(0.0h); \
                    left[0]  = a0.x; left[1]  = a0.y; left[2]  = a0.z; left[3]  = a0.w; \
                    left[4]  = b0.x; left[5]  = b0.y; left[6]  = b0.z; left[7]  = b0.w; \
                    left[8]  = a1.x; left[9]  = a1.y; left[10] = a1.z; left[11] = a1.w; \
                    left[12] = b1.x; left[13] = b1.y; left[14] = b1.z; left[15] = b1.w; \
                } while (0)

                // Half 0 (k = 0..31, 32..63)
                {
                    float H0[16];
                    sioq_trellis_decode_k32<RATE_Q4, OPEN_CHAIN, 0u>(wd, open_st, lsh, r_mask, b2, use_weyl16);
                    SIOQ_LOAD_M_LEFT(rb00, rb01, v00_ok, v01_ok, k_base);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    op_mul.run(left, b_tg, P);
                    if (nt == 2u) {
                        #pragma unroll
                        for (uint j = 0u; j < pc; ++j) H0[j] = P[j];
                        SIOQ_LOAD_M_LEFT(rb10, rb11, v10_ok, v11_ok, k_base);
                        op_mul.run(left, b_tg, P);
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);

                    sioq_trellis_decode_k32<RATE_Q4, OPEN_CHAIN, 1u>(wd, open_st, lsh, r_mask, b2, use_weyl16);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    if (nt == 2u) {
                        SIOQ_LOAD_M_LEFT(rb10, rb11, v10_ok, v11_ok, k_base + 32u);
                        op_mac.run(left, b_tg, P);
                        #pragma unroll
                        for (uint j = 0u; j < pc; ++j) C[1][j] = fma(sc, P[j], C[1][j]);
                        #pragma unroll
                        for (uint j = 0u; j < pc; ++j) P[j] = H0[j];
                    }
                    SIOQ_LOAD_M_LEFT(rb00, rb01, v00_ok, v01_ok, k_base + 32u);
                    op_mac.run(left, b_tg, P);
                    #pragma unroll
                    for (uint j = 0u; j < pc; ++j) C[0][j] = fma(sc, P[j], C[0][j]);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }

                // Half 1 (k = 64..95, 96..127)
                {
                    float H0[16];
                    sioq_trellis_decode_k32<RATE_Q4, OPEN_CHAIN, 2u>(wd, open_st, lsh, r_mask, b2, use_weyl16);
                    SIOQ_LOAD_M_LEFT(rb00, rb01, v00_ok, v01_ok, k_base + 64u);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    op_mul.run(left, b_tg, P);
                    if (nt == 2u) {
                        #pragma unroll
                        for (uint j = 0u; j < pc; ++j) H0[j] = P[j];
                        SIOQ_LOAD_M_LEFT(rb10, rb11, v10_ok, v11_ok, k_base + 64u);
                        op_mul.run(left, b_tg, P);
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);

                    sioq_trellis_decode_k32<RATE_Q4, OPEN_CHAIN, 3u>(wd, open_st, lsh, r_mask, b2, use_weyl16);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    if (nt == 2u) {
                        SIOQ_LOAD_M_LEFT(rb10, rb11, v10_ok, v11_ok, k_base + 96u);
                        op_mac.run(left, b_tg, P);
                        #pragma unroll
                        for (uint j = 0u; j < pc; ++j) C[1][j] = fma(sc, P[j], C[1][j]);
                        #pragma unroll
                        for (uint j = 0u; j < pc; ++j) P[j] = H0[j];
                    }
                    SIOQ_LOAD_M_LEFT(rb00, rb01, v00_ok, v01_ok, k_base + 96u);
                    op_mac.run(left, b_tg, P);
                    #pragma unroll
                    for (uint j = 0u; j < pc; ++j) C[0][j] = fma(sc, P[j], C[0][j]);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }

                #undef SIOQ_LOAD_M_LEFT
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint m = 0u; m < nt; ++m) {
            const uint rem_m = min(16u, blk_toks - (m << 4u));
            #pragma unroll
            for (uint j = 0u; j < pc; ++j) {
                const auto idx = P.get_multidimensional_index(j);
                tg_partials[sgi * 512u + uint(idx[1]) * 32u + uint(idx[0])] = C[m][j];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sgi == 0u) {
                const uint col_local  = lane;
                const uint col_global = n_base + col_local;
                if (col_global < params.N) {
                    for (uint r_loc = 0u; r_loc < rem_m; ++r_loc) {
                        const uint elem = r_loc * 32u + col_local;
                        float acc = tg_partials[0u * 512u + elem];
                        acc += tg_partials[1u * 512u + elem];
                        acc += tg_partials[2u * 512u + elem];
                        acc += tg_partials[3u * 512u + elem];
                        const uint assign_idx = job.token_offset + blk_base + (m << 4u) + r_loc;
                        const float gw = grouped_weights[assign_idx];
                        C_out[ulong(assign_idx) * ulong(params.N) + ulong(col_global)] = acc * gw;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

template <uint RATE_Q4, bool OPEN_CHAIN>
kernel void sioq_lane_moe_m64_tmpl(
    device const half*       A                [[buffer(0)]],
    device const uint*       W_bank           [[buffer(1)]],
    device const half*       tile_scales_bank [[buffer(2)]],
    device const SioqMoeJob* jobs             [[buffer(3)]],
    device const uint*       grouped_rows     [[buffer(4)]],
    device const float*      grouped_weights  [[buffer(5)]],
    device float*            C_out            [[buffer(6)]],
    constant SioqGemmParams& params           [[buffer(7)]],
    device const ushort*     open_seeds_bank  [[buffer(8)]],
    uint3                    tgid             [[threadgroup_position_in_grid]],
    uint                     sgi              [[simdgroup_index_in_threadgroup]],
    uint                     lane             [[thread_index_in_simdgroup]])
{
    alignas(16) threadgroup half tg_b[4 * 32 * SIOQ_B_STRIDE]; // 8,704 B -> 3 TGs/core!
    sioq_lane_moe_m64_tmpl_impl<RATE_Q4, OPEN_CHAIN>(
        A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights,
        C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane);
}

template <uint RATE_Q4, bool OPEN_CHAIN>
kernel void sioq_lane_moe_m64_dual_gu_tmpl(
    device const half*       A_gate          [[buffer(0)]],
    device const half*       A_up            [[buffer(1)]],
    device const uint*       W_gate          [[buffer(2)]],
    device const half*       scale_gate      [[buffer(3)]],
    device const ushort*     seeds_gate      [[buffer(4)]],
    device const uint*       W_up            [[buffer(5)]],
    device const half*       scale_up        [[buffer(6)]],
    device const ushort*     seeds_up        [[buffer(7)]],
    device const SioqMoeJob* jobs            [[buffer(8)]],
    device const uint*       grouped_rows    [[buffer(9)]],
    device const float*      grouped_weights [[buffer(10)]],
    device float*            C_gate          [[buffer(11)]],
    device float*            C_up            [[buffer(12)]],
    constant SioqGemmParams& params          [[buffer(13)]],
    uint3                    tgid            [[threadgroup_position_in_grid]],
    uint                     sgi             [[simdgroup_index_in_threadgroup]],
    uint                     lane            [[thread_index_in_simdgroup]])
{
    alignas(16) threadgroup half tg_b[4 * 32 * SIOQ_B_STRIDE]; // 8,704 B -> 3 TGs/core!
    const uint n_tiles_one = params.N >> 5u;
    const bool is_up       = (tgid.x >= n_tiles_one);
    const uint local_nt    = is_up ? (tgid.x - n_tiles_one) : tgid.x;
    sioq_lane_moe_m64_tmpl_impl<RATE_Q4, OPEN_CHAIN>(
        is_up ? A_up       : A_gate,
        is_up ? W_up       : W_gate,
        is_up ? scale_up   : scale_gate,
        jobs,
        grouped_rows,
        grouped_weights,
        is_up ? C_up       : C_gate,
        is_up ? seeds_up   : seeds_gate,
        params,
        tg_b,
        uint3(local_nt, tgid.y, tgid.z),
        sgi,
        lane);
}

#define SIOQ_INSTANTIATE_MOE_M64(NAME, RQ4, OPEN_F)                             \
    template [[host_name("sioq_lane_moe_m64_" #NAME)]]                          \
    kernel void sioq_lane_moe_m64_tmpl<RQ4, OPEN_F>(                            \
        device const half*, device const uint*, device const half*,             \
        device const SioqMoeJob*, device const uint*, device const float*,      \
        device float*, constant SioqGemmParams&, device const ushort*,          \
        uint3, uint, uint);                                                     \
    template [[host_name("sioq_lane_moe_m64_dual_" #NAME)]]                     \
    kernel void sioq_lane_moe_m64_dual_gu_tmpl<RQ4, OPEN_F>(                    \
        device const half*, device const half*,                                 \
        device const uint*, device const half*, device const ushort*,           \
        device const uint*, device const half*, device const ushort*,           \
        device const SioqMoeJob*, device const uint*, device const float*,      \
        device float*, device float*, constant SioqGemmParams&,                 \
        uint3, uint, uint);

SIOQ_INSTANTIATE_MOE_M64(ring128_200,  8u, false)
SIOQ_INSTANTIATE_MOE_M64(ring128_225,  9u, false)
SIOQ_INSTANTIATE_MOE_M64(ring128_250, 10u, false)
SIOQ_INSTANTIATE_MOE_M64(ring128_275, 11u, false)
SIOQ_INSTANTIATE_MOE_M64(ring128_300, 12u, false)
SIOQ_INSTANTIATE_MOE_M64(ring128_325, 13u, false)
SIOQ_INSTANTIATE_MOE_M64(ring128_350, 14u, false)
SIOQ_INSTANTIATE_MOE_M64(ring128_400, 16u, false)

SIOQ_INSTANTIATE_MOE_M64(open_200,  8u, true)
SIOQ_INSTANTIATE_MOE_M64(open_225,  9u, true)
SIOQ_INSTANTIATE_MOE_M64(open_250, 10u, true)
SIOQ_INSTANTIATE_MOE_M64(open_275, 11u, true)
SIOQ_INSTANTIATE_MOE_M64(open_300, 12u, true)
SIOQ_INSTANTIATE_MOE_M64(open_325, 13u, true)
SIOQ_INSTANTIATE_MOE_M64(open_350, 14u, true)
SIOQ_INSTANTIATE_MOE_M64(open_400, 16u, true)

kernel void sioq_lane_moe_m16_indirect(
    device const half*       A                [[buffer(0)]],
    device const uint*       W_bank           [[buffer(1)]],
    device const half*       tile_scales_bank [[buffer(2)]],
    device const SioqMoeJob* jobs             [[buffer(3)]],
    device const uint*       grouped_rows     [[buffer(4)]],
    device const float*      grouped_weights  [[buffer(5)]],
    device float*            C_out            [[buffer(6)]],
    constant SioqGemmParams& params           [[buffer(7)]],
    device const ushort*     open_seeds_bank  [[buffer(8)]],
    uint3                    tgid             [[threadgroup_position_in_grid]],
    uint                     sgi              [[simdgroup_index_in_threadgroup]],
    uint                     lane             [[thread_index_in_simdgroup]])
{
    alignas(16) threadgroup half tg_b[4 * 32 * SIOQ_B_STRIDE];
    const bool open_chain = (params.flags & SIOQ_FLAG_OPEN_CHAIN) != 0u;
    if (open_chain) {
        switch (params.rate_q4) {
            case  8u: sioq_lane_moe_m16_tmpl_impl< 8u, true>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane); break;
            case  9u: sioq_lane_moe_m16_tmpl_impl< 9u, true>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane); break;
            case 10u: sioq_lane_moe_m16_tmpl_impl<10u, true>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane); break;
            case 11u: sioq_lane_moe_m16_tmpl_impl<11u, true>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane); break;
            case 13u: sioq_lane_moe_m16_tmpl_impl<13u, true>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane); break;
            case 14u: sioq_lane_moe_m16_tmpl_impl<14u, true>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane); break;
            case 16u: sioq_lane_moe_m16_tmpl_impl<16u, true>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane); break;
            default:  sioq_lane_moe_m16_tmpl_impl<12u, true>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane); break;
        }
    } else {
        switch (params.rate_q4) {
            case  8u: sioq_lane_moe_m16_tmpl_impl< 8u, false>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane); break;
            case  9u: sioq_lane_moe_m16_tmpl_impl< 9u, false>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane); break;
            case 10u: sioq_lane_moe_m16_tmpl_impl<10u, false>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane); break;
            case 11u: sioq_lane_moe_m16_tmpl_impl<11u, false>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane); break;
            case 13u: sioq_lane_moe_m16_tmpl_impl<13u, false>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane); break;
            case 14u: sioq_lane_moe_m16_tmpl_impl<14u, false>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane); break;
            case 16u: sioq_lane_moe_m16_tmpl_impl<16u, false>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane); break;
            default:  sioq_lane_moe_m16_tmpl_impl<12u, false>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane); break;
        }
    }
}

// R46.2: Live Tier.mixed_expert_bank (`var_hot_v61`) grouped trellis dispatch:
// reads `SioqExpertTierEntry[job.expert_id]`, skips hot MXFP4 experts (sub_tier != 12/13),
// and dynamically selects per-expert rate (`2.50b` q4=10, `3.00b` q4=12, etc.) + byte offsets!
kernel void sioq_lane_moe_m16_mixed(
    device const half*                 A                [[buffer(0)]],
    device const uint*                 W_bank           [[buffer(1)]],
    device const half*                 tile_scales_bank [[buffer(2)]],
    device const SioqMoeJob*           jobs             [[buffer(3)]],
    device const uint*                 grouped_rows     [[buffer(4)]],
    device const float*                grouped_weights  [[buffer(5)]],
    device float*                      C_out            [[buffer(6)]],
    constant SioqGemmParams&           params           [[buffer(7)]],
    device const ushort*               open_seeds_bank  [[buffer(8)]],
    device const SioqExpertTierEntry*  tier_table       [[buffer(9)]],
    uint3                              tgid             [[threadgroup_position_in_grid]],
    uint                               sgi              [[simdgroup_index_in_threadgroup]],
    uint                               lane             [[thread_index_in_simdgroup]])
{
    if (tgid.y >= params.num_jobs) return;
    const SioqMoeJob job = jobs[tgid.y];
    if (job.token_count == 0u || job.m_tiles == 0u) return;
    const SioqExpertTierEntry te = tier_table[job.expert_id];
    if (te.sub_tier != SIOQ_TIER_TRELLIS_RING128 && te.sub_tier != SIOQ_TIER_TRELLIS_OPEN_SEG) return; // hot MXFP4 handled by l0_mxfp4_moe_m16_mixed
    alignas(16) threadgroup half tg_b[4 * 32 * SIOQ_B_STRIDE];
    if (te.sub_tier == SIOQ_TIER_TRELLIS_OPEN_SEG) {
        switch (te.rate_q4) {
            case  8u: sioq_lane_moe_m16_tmpl_impl< 8u, true, true>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane, tier_table); break;
            case  9u: sioq_lane_moe_m16_tmpl_impl< 9u, true, true>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane, tier_table); break;
            case 10u: sioq_lane_moe_m16_tmpl_impl<10u, true, true>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane, tier_table); break;
            case 11u: sioq_lane_moe_m16_tmpl_impl<11u, true, true>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane, tier_table); break;
            case 13u: sioq_lane_moe_m16_tmpl_impl<13u, true, true>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane, tier_table); break;
            case 14u: sioq_lane_moe_m16_tmpl_impl<14u, true, true>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane, tier_table); break;
            case 16u: sioq_lane_moe_m16_tmpl_impl<16u, true, true>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane, tier_table); break;
            default:  sioq_lane_moe_m16_tmpl_impl<12u, true, true>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane, tier_table); break;
        }
    } else {
        switch (te.rate_q4) {
            case  8u: sioq_lane_moe_m16_tmpl_impl< 8u, false, true>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane, tier_table); break;
            case  9u: sioq_lane_moe_m16_tmpl_impl< 9u, false, true>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane, tier_table); break;
            case 10u: sioq_lane_moe_m16_tmpl_impl<10u, false, true>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane, tier_table); break;
            case 11u: sioq_lane_moe_m16_tmpl_impl<11u, false, true>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane, tier_table); break;
            case 13u: sioq_lane_moe_m16_tmpl_impl<13u, false, true>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane, tier_table); break;
            case 14u: sioq_lane_moe_m16_tmpl_impl<14u, false, true>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane, tier_table); break;
            case 16u: sioq_lane_moe_m16_tmpl_impl<16u, false, true>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane, tier_table); break;
            default:  sioq_lane_moe_m16_tmpl_impl<12u, false, true>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane, tier_table); break;
        }
    }
}

// R49.1: Dual Gate+Up (w1 + w3 in ONE launch, grid.x = 2 * (N/32)) for Tier.mixed_expert_bank cold trellis experts!
kernel void sioq_lane_moe_m16_dual_mixed(
    device const half*                 A_gate           [[buffer(0)]],
    device const half*                 A_up             [[buffer(1)]],
    device const uint*                 W_gate           [[buffer(2)]],
    device const half*                 scale_gate       [[buffer(3)]],
    device const ushort*               seeds_gate       [[buffer(4)]],
    device const SioqExpertTierEntry*  tier_gate        [[buffer(5)]],
    device const uint*                 W_up             [[buffer(6)]],
    device const half*                 scale_up         [[buffer(7)]],
    device const ushort*               seeds_up         [[buffer(8)]],
    device const SioqExpertTierEntry*  tier_up          [[buffer(9)]],
    device const SioqMoeJob*           jobs             [[buffer(10)]],
    device const uint*                 grouped_rows     [[buffer(11)]],
    device const float*                grouped_weights  [[buffer(12)]],
    device float*                      C_gate           [[buffer(13)]],
    device float*                      C_up             [[buffer(14)]],
    constant SioqGemmParams&           params           [[buffer(15)]],
    uint3                              tgid             [[threadgroup_position_in_grid]],
    uint                               sgi              [[simdgroup_index_in_threadgroup]],
    uint                               lane             [[thread_index_in_simdgroup]])
{
    if (tgid.y >= params.num_jobs) return;
    const SioqMoeJob job = jobs[tgid.y];
    if (job.token_count == 0u || job.m_tiles == 0u) return;
    const uint n_tiles_one = params.N >> 5u;
    const bool is_up = (tgid.x >= n_tiles_one);
    const uint local_nt = is_up ? (tgid.x - n_tiles_one) : tgid.x;
    device const SioqExpertTierEntry* tt = is_up ? tier_up : tier_gate;
    const SioqExpertTierEntry te = tt[job.expert_id];
    if (te.sub_tier != SIOQ_TIER_TRELLIS_RING128 && te.sub_tier != SIOQ_TIER_TRELLIS_OPEN_SEG) return;
    alignas(16) threadgroup half tg_b[4 * 32 * SIOQ_B_STRIDE];
    const uint3 ltg = uint3(local_nt, tgid.y, tgid.z);
    device const half*   A_p = is_up ? A_up       : A_gate;
    device const uint*   W_p = is_up ? W_up       : W_gate;
    device const half*   S_p = is_up ? scale_up   : scale_gate;
    device const ushort* O_p = is_up ? seeds_up   : seeds_gate;
    device float*        C_p = is_up ? C_up       : C_gate;
    if (te.sub_tier == SIOQ_TIER_TRELLIS_OPEN_SEG) {
        switch (te.rate_q4) {
            case  8u: sioq_lane_moe_m16_tmpl_impl< 8u, true, true>(A_p, W_p, S_p, jobs, grouped_rows, grouped_weights, C_p, O_p, params, tg_b, ltg, sgi, lane, tt); break;
            case  9u: sioq_lane_moe_m16_tmpl_impl< 9u, true, true>(A_p, W_p, S_p, jobs, grouped_rows, grouped_weights, C_p, O_p, params, tg_b, ltg, sgi, lane, tt); break;
            case 10u: sioq_lane_moe_m16_tmpl_impl<10u, true, true>(A_p, W_p, S_p, jobs, grouped_rows, grouped_weights, C_p, O_p, params, tg_b, ltg, sgi, lane, tt); break;
            case 11u: sioq_lane_moe_m16_tmpl_impl<11u, true, true>(A_p, W_p, S_p, jobs, grouped_rows, grouped_weights, C_p, O_p, params, tg_b, ltg, sgi, lane, tt); break;
            case 13u: sioq_lane_moe_m16_tmpl_impl<13u, true, true>(A_p, W_p, S_p, jobs, grouped_rows, grouped_weights, C_p, O_p, params, tg_b, ltg, sgi, lane, tt); break;
            case 14u: sioq_lane_moe_m16_tmpl_impl<14u, true, true>(A_p, W_p, S_p, jobs, grouped_rows, grouped_weights, C_p, O_p, params, tg_b, ltg, sgi, lane, tt); break;
            case 16u: sioq_lane_moe_m16_tmpl_impl<16u, true, true>(A_p, W_p, S_p, jobs, grouped_rows, grouped_weights, C_p, O_p, params, tg_b, ltg, sgi, lane, tt); break;
            default:  sioq_lane_moe_m16_tmpl_impl<12u, true, true>(A_p, W_p, S_p, jobs, grouped_rows, grouped_weights, C_p, O_p, params, tg_b, ltg, sgi, lane, tt); break;
        }
    } else {
        switch (te.rate_q4) {
            case  8u: sioq_lane_moe_m16_tmpl_impl< 8u, false, true>(A_p, W_p, S_p, jobs, grouped_rows, grouped_weights, C_p, O_p, params, tg_b, ltg, sgi, lane, tt); break;
            case  9u: sioq_lane_moe_m16_tmpl_impl< 9u, false, true>(A_p, W_p, S_p, jobs, grouped_rows, grouped_weights, C_p, O_p, params, tg_b, ltg, sgi, lane, tt); break;
            case 10u: sioq_lane_moe_m16_tmpl_impl<10u, false, true>(A_p, W_p, S_p, jobs, grouped_rows, grouped_weights, C_p, O_p, params, tg_b, ltg, sgi, lane, tt); break;
            case 11u: sioq_lane_moe_m16_tmpl_impl<11u, false, true>(A_p, W_p, S_p, jobs, grouped_rows, grouped_weights, C_p, O_p, params, tg_b, ltg, sgi, lane, tt); break;
            case 13u: sioq_lane_moe_m16_tmpl_impl<13u, false, true>(A_p, W_p, S_p, jobs, grouped_rows, grouped_weights, C_p, O_p, params, tg_b, ltg, sgi, lane, tt); break;
            case 14u: sioq_lane_moe_m16_tmpl_impl<14u, false, true>(A_p, W_p, S_p, jobs, grouped_rows, grouped_weights, C_p, O_p, params, tg_b, ltg, sgi, lane, tt); break;
            case 16u: sioq_lane_moe_m16_tmpl_impl<16u, false, true>(A_p, W_p, S_p, jobs, grouped_rows, grouped_weights, C_p, O_p, params, tg_b, ltg, sgi, lane, tt); break;
            default:  sioq_lane_moe_m16_tmpl_impl<12u, false, true>(A_p, W_p, S_p, jobs, grouped_rows, grouped_weights, C_p, O_p, params, tg_b, ltg, sgi, lane, tt); break;
        }
    }
}

// R49.2: M=32/64 High-AI Mixed-Bank Trellis Prompt MoE (single + dual Gate+Up)
kernel void sioq_lane_moe_m64_mixed(
    device const half*                 A                [[buffer(0)]],
    device const uint*                 W_bank           [[buffer(1)]],
    device const half*                 tile_scales_bank [[buffer(2)]],
    device const SioqMoeJob*           jobs             [[buffer(3)]],
    device const uint*                 grouped_rows     [[buffer(4)]],
    device const float*                grouped_weights  [[buffer(5)]],
    device float*                      C_out            [[buffer(6)]],
    constant SioqGemmParams&           params           [[buffer(7)]],
    device const ushort*               open_seeds_bank  [[buffer(8)]],
    device const SioqExpertTierEntry*  tier_table       [[buffer(9)]],
    uint3                              tgid             [[threadgroup_position_in_grid]],
    uint                               sgi              [[simdgroup_index_in_threadgroup]],
    uint                               lane             [[thread_index_in_simdgroup]])
{
    if (tgid.y >= params.num_jobs) return;
    const SioqMoeJob job = jobs[tgid.y];
    if (job.token_count == 0u || job.m_tiles == 0u) return;
    const SioqExpertTierEntry te = tier_table[job.expert_id];
    if (te.sub_tier != SIOQ_TIER_TRELLIS_RING128 && te.sub_tier != SIOQ_TIER_TRELLIS_OPEN_SEG) return;
    alignas(16) threadgroup half tg_b[4 * 32 * SIOQ_B_STRIDE];
    if (te.sub_tier == SIOQ_TIER_TRELLIS_OPEN_SEG) {
        switch (te.rate_q4) {
            case  8u: sioq_lane_moe_m64_tmpl_impl< 8u, true, true>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane, tier_table); break;
            case  9u: sioq_lane_moe_m64_tmpl_impl< 9u, true, true>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane, tier_table); break;
            case 10u: sioq_lane_moe_m64_tmpl_impl<10u, true, true>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane, tier_table); break;
            case 11u: sioq_lane_moe_m64_tmpl_impl<11u, true, true>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane, tier_table); break;
            case 13u: sioq_lane_moe_m64_tmpl_impl<13u, true, true>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane, tier_table); break;
            case 14u: sioq_lane_moe_m64_tmpl_impl<14u, true, true>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane, tier_table); break;
            case 16u: sioq_lane_moe_m64_tmpl_impl<16u, true, true>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane, tier_table); break;
            default:  sioq_lane_moe_m64_tmpl_impl<12u, true, true>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane, tier_table); break;
        }
    } else {
        switch (te.rate_q4) {
            case  8u: sioq_lane_moe_m64_tmpl_impl< 8u, false, true>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane, tier_table); break;
            case  9u: sioq_lane_moe_m64_tmpl_impl< 9u, false, true>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane, tier_table); break;
            case 10u: sioq_lane_moe_m64_tmpl_impl<10u, false, true>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane, tier_table); break;
            case 11u: sioq_lane_moe_m64_tmpl_impl<11u, false, true>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane, tier_table); break;
            case 13u: sioq_lane_moe_m64_tmpl_impl<13u, false, true>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane, tier_table); break;
            case 14u: sioq_lane_moe_m64_tmpl_impl<14u, false, true>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane, tier_table); break;
            case 16u: sioq_lane_moe_m64_tmpl_impl<16u, false, true>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane, tier_table); break;
            default:  sioq_lane_moe_m64_tmpl_impl<12u, false, true>(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, tg_b, tgid, sgi, lane, tier_table); break;
        }
    }
}

kernel void sioq_lane_moe_m64_dual_mixed(
    device const half*                 A_gate           [[buffer(0)]],
    device const half*                 A_up             [[buffer(1)]],
    device const uint*                 W_gate           [[buffer(2)]],
    device const half*                 scale_gate       [[buffer(3)]],
    device const ushort*               seeds_gate       [[buffer(4)]],
    device const SioqExpertTierEntry*  tier_gate        [[buffer(5)]],
    device const uint*                 W_up             [[buffer(6)]],
    device const half*                 scale_up         [[buffer(7)]],
    device const ushort*               seeds_up         [[buffer(8)]],
    device const SioqExpertTierEntry*  tier_up          [[buffer(9)]],
    device const SioqMoeJob*           jobs             [[buffer(10)]],
    device const uint*                 grouped_rows     [[buffer(11)]],
    device const float*                grouped_weights  [[buffer(12)]],
    device float*                      C_gate           [[buffer(13)]],
    device float*                      C_up             [[buffer(14)]],
    constant SioqGemmParams&           params           [[buffer(15)]],
    uint3                              tgid             [[threadgroup_position_in_grid]],
    uint                               sgi              [[simdgroup_index_in_threadgroup]],
    uint                               lane             [[thread_index_in_simdgroup]])
{
    if (tgid.y >= params.num_jobs) return;
    const SioqMoeJob job = jobs[tgid.y];
    if (job.token_count == 0u || job.m_tiles == 0u) return;
    const uint n_tiles_one = params.N >> 5u;
    const bool is_up = (tgid.x >= n_tiles_one);
    const uint local_nt = is_up ? (tgid.x - n_tiles_one) : tgid.x;
    device const SioqExpertTierEntry* tt = is_up ? tier_up : tier_gate;
    const SioqExpertTierEntry te = tt[job.expert_id];
    if (te.sub_tier != SIOQ_TIER_TRELLIS_RING128 && te.sub_tier != SIOQ_TIER_TRELLIS_OPEN_SEG) return;
    alignas(16) threadgroup half tg_b[4 * 32 * SIOQ_B_STRIDE];
    const uint3 ltg = uint3(local_nt, tgid.y, tgid.z);
    device const half*   A_p = is_up ? A_up       : A_gate;
    device const uint*   W_p = is_up ? W_up       : W_gate;
    device const half*   S_p = is_up ? scale_up   : scale_gate;
    device const ushort* O_p = is_up ? seeds_up   : seeds_gate;
    device float*        C_p = is_up ? C_up       : C_gate;
    if (te.sub_tier == SIOQ_TIER_TRELLIS_OPEN_SEG) {
        switch (te.rate_q4) {
            case  8u: sioq_lane_moe_m64_tmpl_impl< 8u, true, true>(A_p, W_p, S_p, jobs, grouped_rows, grouped_weights, C_p, O_p, params, tg_b, ltg, sgi, lane, tt); break;
            case  9u: sioq_lane_moe_m64_tmpl_impl< 9u, true, true>(A_p, W_p, S_p, jobs, grouped_rows, grouped_weights, C_p, O_p, params, tg_b, ltg, sgi, lane, tt); break;
            case 10u: sioq_lane_moe_m64_tmpl_impl<10u, true, true>(A_p, W_p, S_p, jobs, grouped_rows, grouped_weights, C_p, O_p, params, tg_b, ltg, sgi, lane, tt); break;
            case 11u: sioq_lane_moe_m64_tmpl_impl<11u, true, true>(A_p, W_p, S_p, jobs, grouped_rows, grouped_weights, C_p, O_p, params, tg_b, ltg, sgi, lane, tt); break;
            case 13u: sioq_lane_moe_m64_tmpl_impl<13u, true, true>(A_p, W_p, S_p, jobs, grouped_rows, grouped_weights, C_p, O_p, params, tg_b, ltg, sgi, lane, tt); break;
            case 14u: sioq_lane_moe_m64_tmpl_impl<14u, true, true>(A_p, W_p, S_p, jobs, grouped_rows, grouped_weights, C_p, O_p, params, tg_b, ltg, sgi, lane, tt); break;
            case 16u: sioq_lane_moe_m64_tmpl_impl<16u, true, true>(A_p, W_p, S_p, jobs, grouped_rows, grouped_weights, C_p, O_p, params, tg_b, ltg, sgi, lane, tt); break;
            default:  sioq_lane_moe_m64_tmpl_impl<12u, true, true>(A_p, W_p, S_p, jobs, grouped_rows, grouped_weights, C_p, O_p, params, tg_b, ltg, sgi, lane, tt); break;
        }
    } else {
        switch (te.rate_q4) {
            case  8u: sioq_lane_moe_m64_tmpl_impl< 8u, false, true>(A_p, W_p, S_p, jobs, grouped_rows, grouped_weights, C_p, O_p, params, tg_b, ltg, sgi, lane, tt); break;
            case  9u: sioq_lane_moe_m64_tmpl_impl< 9u, false, true>(A_p, W_p, S_p, jobs, grouped_rows, grouped_weights, C_p, O_p, params, tg_b, ltg, sgi, lane, tt); break;
            case 10u: sioq_lane_moe_m64_tmpl_impl<10u, false, true>(A_p, W_p, S_p, jobs, grouped_rows, grouped_weights, C_p, O_p, params, tg_b, ltg, sgi, lane, tt); break;
            case 11u: sioq_lane_moe_m64_tmpl_impl<11u, false, true>(A_p, W_p, S_p, jobs, grouped_rows, grouped_weights, C_p, O_p, params, tg_b, ltg, sgi, lane, tt); break;
            case 13u: sioq_lane_moe_m64_tmpl_impl<13u, false, true>(A_p, W_p, S_p, jobs, grouped_rows, grouped_weights, C_p, O_p, params, tg_b, ltg, sgi, lane, tt); break;
            case 14u: sioq_lane_moe_m64_tmpl_impl<14u, false, true>(A_p, W_p, S_p, jobs, grouped_rows, grouped_weights, C_p, O_p, params, tg_b, ltg, sgi, lane, tt); break;
            case 16u: sioq_lane_moe_m64_tmpl_impl<16u, false, true>(A_p, W_p, S_p, jobs, grouped_rows, grouped_weights, C_p, O_p, params, tg_b, ltg, sgi, lane, tt); break;
            default:  sioq_lane_moe_m64_tmpl_impl<12u, false, true>(A_p, W_p, S_p, jobs, grouped_rows, grouped_weights, C_p, O_p, params, tg_b, ltg, sgi, lane, tt); break;
        }
    }
}

// ============================================================================
// 4. Hardware Right Cooperative Tensor Layout Probe (32 lanes x 64 half slots)
// ============================================================================

kernel void sioq_probe_cb_layout(
    device ushort* out_nk [[buffer(0)]],
    uint           lane   [[thread_index_in_simdgroup]])
{
    constexpr auto shape = matmul2d_descriptor(
        16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<shape, execution_simdgroup> op;
    auto cb = op.template get_right_input_cooperative_tensor<half, half, float>();
    const uint cap = cb.get_capacity();
    for (uint i = 0u; i < cap; ++i) {
        const auto idx = cb.get_multidimensional_index(i);
        out_nk[lane * 64u + i] = ushort((uint(idx[1]) << 8u) | uint(idx[0]));
    }
}
