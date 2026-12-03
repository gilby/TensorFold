// ============================================================================
// SIOQ v5 Profile P3 (Uniform-4b SWAR INT8) & Fused RotAddNorm Kernels
// ----------------------------------------------------------------------------
// 1. sioq_p3_uniform4_int8         : Exact row-major Uniform-4b SWAR INT8
//                                    (int8_t x reg int8_t -> int32_t, K=64/call,
//                                     2-op SWAR, K <= 131,008 exact, 0-ULP vs CPU)
// 2. sioq_p3_uniform4_int8_striped : Zero-TG-mem striped SWAR INT8 (217 TOPS peak)
// 3. sioq_fused_rot_add_norm       : One-dispatch residual += x; RMSNorm; D_R * H_128
//                                    via sioq_simd_fwht128 + optional P3 INT8 quant
// ============================================================================

#include "sioq_common.h"

struct SioqRotAddNormParams {
    uint  num_rows;
    uint  hidden_dim;  // Multiple of 128
    float eps;         // RMSNorm epsilon (e.g. 1e-6f)
    uint  emit_int8;   // 1 = also write row-local INT8 + fp32 row_scales for P3
};

// ============================================================================
// 1. Profile P3 Uniform-4b SWAR INT8 GEMM (Portable 0-ULP Exact)
//    Weight layout: [N, K/2] row-major packed u4 (matching sioq_quantize_p3_uniform4)
//    Grid: (N / 32, ceil(R / R_tile), 1), Threads/TG: (128, 1, 1)
// ============================================================================

kernel void sioq_p3_uniform4_int8(
    device const int8_t*     A_i8           [[buffer(0)]],
    device const uchar*      W_u4           [[buffer(1)]],
    device const float*      act_row_scales [[buffer(2)]],
    device const float*      w_row_scales   [[buffer(3)]],
    device float*            C_out          [[buffer(4)]],
    constant SioqGemmParams& params         [[buffer(5)]],
    uint3                    tgid           [[threadgroup_position_in_grid]],
    uint                     sgi            [[simdgroup_index_in_threadgroup]],
    uint                     lane           [[thread_index_in_simdgroup]])
{
    // Exact int32 overflow safety guard (max |dot| <= 131008 * 128 * 8 << INT32_MAX)
    if (params.K > SIOQ_INT8_K_MAX_CONST) {
        return;
    }

    // Per-SG 2 KiB weight unpack scratch (8 KiB total) + 8 KiB exit join buffer = 16 KiB TG
    threadgroup int8_t  tg_w[4][32 * 64];
    threadgroup int32_t tg_partials_i32[4][16 * 32];

    constexpr auto shape = matmul2d_descriptor(
        16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<shape, execution_simdgroup> op;

    const uint n_tile    = tgid.x;
    const uint n_base    = n_tile << 5u;
    const uint r_tile    = SIOQ_TM << 4u;
    const uint row_base  = params.row_offset + tgid.y * r_tile;
    const uint total_g64 = params.K >> 6u;
    const uint iters     = max(1u, params.iters);
    const bool bench_stream = (params.flags & SIOQ_FLAG_STREAM_BENCH) != 0u;

    const uint g_start = (total_g64 * sgi) >> 2u;
    const uint g_end   = (total_g64 * (sgi + 1u)) >> 2u;

    tensor<device int8_t, SioqDE2, tensor_inline> a_ten(
        (metal::__tensor_detail::__tensor_data_handle_t<device int8_t>)A_i8,
        SioqDE2(int32_t(bench_stream ? 64u : params.K), int32_t(params.M)));
    auto a0 = a_ten.slice(0, 0);

    auto cb = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto P  = op.template get_destination_cooperative_tensor<
                  metal::remove_addrspace_t<decltype(a0)>,
                  metal::remove_addrspace_t<decltype(cb)>,
                  int32_t>();
    const uint cb_cap = cb.get_capacity();
    const uint pc     = P.get_capacity();
    thread uint* bw   = (thread uint*)&cb[0];

    int32_t C[4][16];
    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        if (m < SIOQ_TM) {
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) {
                C[m][j] = 0;
            }
        }
    }

    const ulong row_bytes = ulong(params.K >> 1u);
    constexpr ulong BLK_BYTES = 32ul * 64ul / 2ul; // 1024 B
    const ulong stream_base = ulong(tgid.x * 4u + sgi) * ulong(params.slice_bytes);

    for (uint it = 0u; it < iters; ++it) {
        for (uint g = g_start; g < g_end; ++g) {
            if (bench_stream) {
                // Direct register SWAR unpack (matches stage3 VAR=3 LTI=1)
                const device uint4* wp4 = (const device uint4*)(W_u4 + stream_base + ulong(g - g_start) * BLK_BYTES);
                const uint4 v0 = wp4[lane];
                const uint4 v1 = wp4[32u + lane];
                const uint wd[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
                #pragma unroll
                for (uint w = 0u; w < 8u; ++w) {
                    const uint lo = wd[w] & 0x0F0F0F0Fu;
                    const uint hi = (wd[w] >> 4u) & 0x0F0F0F0Fu;
                    bw[2u * w + 0u] = sioq_swar_u4_to_i8x4(lo);
                    bw[2u * w + 1u] = sioq_swar_u4_to_i8x4(hi);
                }
            } else {
                // Row-major exact parity unpack via 2-op SWAR into per-SG scratch
                const uint row_n = n_base + lane;
                if (row_n < params.N) {
                    const device uint* src_w = (const device uint*)(W_u4 + ulong(row_n) * row_bytes + ulong(g) * 32ul);
                    threadgroup int8_t* dst_row = &tg_w[sgi][lane * 64u];
                    #pragma unroll
                    for (uint w = 0u; w < 8u; ++w) {
                        const uint word  = src_w[w];
                        const uint lo_i8 = sioq_swar_u4_to_i8x4(word & 0x0F0F0F0Fu);
                        const uint hi_i8 = sioq_swar_u4_to_i8x4((word >> 4u) & 0x0F0F0F0Fu);
                        const uint base_k = w << 3u;
                        #pragma unroll
                        for (uint b = 0u; b < 4u; ++b) {
                            dst_row[base_k + (b << 1u) + 0u] = int8_t((lo_i8 >> (8u * b)) & 0xFFu);
                            dst_row[base_k + (b << 1u) + 1u] = int8_t((hi_i8 >> (8u * b)) & 0xFFu);
                        }
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                #pragma unroll
                for (uint i = 0u; i < cb_cap; ++i) {
                    const auto idx = cb.get_multidimensional_index(i);
                    cb[i] = tg_w[sgi][uint(idx[1]) * 64u + uint(idx[0])];
                }
            }

            const int k_col = bench_stream ? 0 : int(g << 6u);
            #pragma unroll
            for (uint m = 0u; m < 4u; ++m) {
                if (m < SIOQ_TM) {
                    auto x = a_ten.slice(k_col, int(row_base + (m << 4u)));
                    op.run(x, cb, P);
                    #pragma unroll
                    for (uint j = 0u; j < pc; ++j) {
                        C[m][j] += P[j];
                    }
                }
            }
        }
    }

    // Exact int32 join across the 4 simdgroups + fp32 row-scale epilogue
    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        if (m >= SIOQ_TM) break;
        #pragma unroll
        for (uint j = 0u; j < pc; ++j) {
            const auto idx = P.get_multidimensional_index(j);
            tg_partials_i32[sgi][uint(idx[1]) * 32u + uint(idx[0])] = C[m][j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgi == 0u) {
            const uint col_local  = lane;
            const uint col_global = n_base + col_local;
            const float w_sc = (!bench_stream && col_global < params.N) ? w_row_scales[col_global] : 1.0f;

            for (uint r_loc = 0u; r_loc < 16u; ++r_loc) {
                const uint elem = r_loc * 32u + col_local;
                int32_t acc = tg_partials_i32[0][elem];
                acc += tg_partials_i32[1][elem];
                acc += tg_partials_i32[2][elem];
                acc += tg_partials_i32[3][elem];

                if (bench_stream) {
                    if (r_loc == 0u && m == 0u) {
                        C_out[tgid.x * 32u + col_local] = float(acc);
                    }
                } else {
                    const uint r_global = row_base + (m << 4u) + r_loc;
                    if (r_global < params.M && col_global < params.N) {
                        // Deterministic order matching CPU reference for 0-ULP parity
                        const float a_sc = act_row_scales[r_global];
                        C_out[ulong(r_global) * ulong(params.N) + ulong(col_global)] =
                            (float(acc) * a_sc) * w_sc;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 2. Profile P3 Pre-Striped SWAR INT8 Peak Kernel (Zero TG mem inside K-loop)
// ============================================================================

kernel void sioq_p3_uniform4_int8_striped(
    device const int8_t*     A_i8           [[buffer(0)]],
    device const uint*       W_u4_striped   [[buffer(1)]],
    device const float*      act_row_scales [[buffer(2)]],
    device const float*      w_row_scales   [[buffer(3)]],
    device float*            C_out          [[buffer(4)]],
    constant SioqGemmParams& params         [[buffer(5)]],
    uint3                    tgid           [[threadgroup_position_in_grid]],
    uint                     sgi            [[simdgroup_index_in_threadgroup]],
    uint                     lane           [[thread_index_in_simdgroup]])
{
    if (params.K > SIOQ_INT8_K_MAX_CONST) {
        return;
    }

    threadgroup int32_t tg_partials_i32[4][16 * 32];

    constexpr auto shape = matmul2d_descriptor(
        16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<shape, execution_simdgroup> op;

    const uint n_tile    = tgid.x;
    const uint n_base    = n_tile << 5u;
    const uint r_tile    = SIOQ_TM << 4u;
    const uint row_base  = params.row_offset + tgid.y * r_tile;
    const uint total_g64 = params.K >> 6u;
    const uint iters     = max(1u, params.iters);
    const bool bench_stream = (params.flags & SIOQ_FLAG_STREAM_BENCH) != 0u;

    const uint g_start = (total_g64 * sgi) >> 2u;
    const uint g_end   = (total_g64 * (sgi + 1u)) >> 2u;

    tensor<device int8_t, SioqDE2, tensor_inline> a_ten(
        (metal::__tensor_detail::__tensor_data_handle_t<device int8_t>)A_i8,
        SioqDE2(int32_t(bench_stream ? 64u : params.K), int32_t(params.M)));
    auto a0 = a_ten.slice(0, 0);

    auto cb = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto P  = op.template get_destination_cooperative_tensor<
                  metal::remove_addrspace_t<decltype(a0)>,
                  metal::remove_addrspace_t<decltype(cb)>,
                  int32_t>();
    const uint pc   = P.get_capacity();
    thread uint* bw = (thread uint*)&cb[0];

    int32_t C[4][16];
    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        if (m < SIOQ_TM) {
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) {
                C[m][j] = 0;
            }
        }
    }

    constexpr ulong BLK_WORDS = 32ul * 8ul; // 256 uint32 words = 1024 B
    const ulong tile_word_base = bench_stream
        ? (ulong(tgid.x * 4u + sgi) * ulong(params.slice_bytes >> 2u))
        : (ulong(n_tile) * ulong(total_g64) * BLK_WORDS);

    if (g_start < g_end) {
        const ulong woff0 = bench_stream ? 0ul : (ulong(g_start) * BLK_WORDS);
        const device uint4* wp0 = (const device uint4*)(W_u4_striped + tile_word_base + woff0);
        uint4 nxt0 = wp0[lane];
        uint4 nxt1 = wp0[32u + lane];

        for (uint it = 0u; it < iters; ++it) {
            for (uint g = g_start; g < g_end; ++g) {
                const uint4 v0 = nxt0;
                const uint4 v1 = nxt1;
                const bool has_next_g = (g + 1u < g_end);
                if (has_next_g || (it + 1u < iters)) {
                    const uint gn = has_next_g ? (g + 1u) : g_start;
                    const ulong woffn = bench_stream
                        ? (ulong(gn - g_start) * BLK_WORDS)
                        : (ulong(gn) * BLK_WORDS);
                    const device uint4* wpn = (const device uint4*)(W_u4_striped + tile_word_base + woffn);
                    nxt0 = wpn[lane];
                    nxt1 = wpn[32u + lane];
                }
                const uint wd[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};

                #pragma unroll
                for (uint w = 0u; w < 8u; ++w) {
                    const uint lo = wd[w] & 0x0F0F0F0Fu;
                    const uint hi = (wd[w] >> 4u) & 0x0F0F0F0Fu;
                    bw[2u * w + 0u] = sioq_swar_u4_to_i8x4(lo);
                    bw[2u * w + 1u] = sioq_swar_u4_to_i8x4(hi);
                }

                const int k_col = bench_stream ? 0 : int(g << 6u);
                #pragma unroll
                for (uint m = 0u; m < 4u; ++m) {
                    if (m < SIOQ_TM) {
                        auto x = a_ten.slice(k_col, int(row_base + (m << 4u)));
                        op.run(x, cb, P);
                        #pragma unroll
                        for (uint j = 0u; j < pc; ++j) {
                            C[m][j] += P[j];
                        }
                    }
                }
            }
        }
    }

    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        if (m >= SIOQ_TM) break;
        #pragma unroll
        for (uint j = 0u; j < pc; ++j) {
            const auto idx = P.get_multidimensional_index(j);
            tg_partials_i32[sgi][uint(idx[1]) * 32u + uint(idx[0])] = C[m][j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgi == 0u) {
            const uint col_local  = lane;
            const uint col_global = n_base + col_local;
            const float w_sc = (!bench_stream && col_global < params.N) ? w_row_scales[col_global] : 1.0f;

            for (uint r_loc = 0u; r_loc < 16u; ++r_loc) {
                const uint elem = r_loc * 32u + col_local;
                int32_t acc = tg_partials_i32[0][elem];
                acc += tg_partials_i32[1][elem];
                acc += tg_partials_i32[2][elem];
                acc += tg_partials_i32[3][elem];

                if (bench_stream) {
                    if (r_loc == 0u && m == 0u) {
                        C_out[tgid.x * 32u + col_local] = float(acc);
                    }
                } else {
                    const uint r_global = row_base + (m << 4u) + r_loc;
                    if (r_global < params.M && col_global < params.N) {
                        const float a_sc = act_row_scales[r_global];
                        C_out[ulong(r_global) * ulong(params.N) + ulong(col_global)] =
                            (float(acc) * a_sc) * w_sc;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 3. Fused RotAddNorm Kernel (1 Dispatch):
//    residual += x; RMSNorm; D_R * H_128 via sioq_simd_fwht128
//    + optional row-local INT8 quantization output for Profile P3.
//    Grid: (num_rows, 1, 1), Threads/TG: (128, 1, 1) (4 simdgroups x 32 lanes)
// ============================================================================

kernel void sioq_fused_rot_add_norm(
    device half*                 residual       [[buffer(0)]],
    device const half*           x_in           [[buffer(1)]],
    device const half*           norm_weight    [[buffer(2)]],
    device const float*          signs_right    [[buffer(3)]],
    device half*                 out_half       [[buffer(4)]],
    device int8_t*               out_int8       [[buffer(5)]],
    device float*                out_row_scales [[buffer(6)]],
    constant SioqRotAddNormParams& params       [[buffer(7)]],
    uint                         row            [[threadgroup_position_in_grid]],
    uint                         sgi            [[simdgroup_index_in_threadgroup]],
    uint                         lane           [[thread_index_in_simdgroup]])
{
    if (row >= params.num_rows) {
        return;
    }

    threadgroup float tg_ss[4];
    threadgroup float tg_amax[4];

    const uint D       = params.hidden_dim;
    const uint n_blk   = D >> 7u; // D / 128
    const ulong base   = ulong(row) * ulong(D);

    device half4*        res4 = (device half4*)(residual + base);
    device const half4*  x4   = (device const half4*)(x_in + base);
    device const half4*  w4   = (device const half4*)norm_weight;
    device const float4* s4   = (device const float4*)signs_right;
    device half4*        oh4  = (device half4*)(out_half + base);

    // Pass 1: In-place residual += x and sum-of-squares accumulation
    float local_ss = 0.0f;
    for (uint blk = sgi; blk < n_blk; blk += 4u) {
        const uint idx4 = (blk << 5u) + lane; // blk * 32 + lane
        const float4 h  = float4(res4[idx4]) + float4(x4[idx4]);
        res4[idx4] = half4(h);
        local_ss += dot(h, h);
    }

    const float sg_ss = simd_sum(local_ss);
    if (lane == 0u) {
        tg_ss[sgi] = sg_ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float total_ss = ((tg_ss[0] + tg_ss[1]) + tg_ss[2]) + tg_ss[3];
    const float inv_rms  = rsqrt(total_ss / float(D) + params.eps);

    // Pass 2: RMSNorm * D_R -> in-register 1D FWHT-128 -> out_half (+ amax if P3 INT8)
    float local_amax = 0.0f;
    for (uint blk = sgi; blk < n_blk; blk += 4u) {
        const uint idx4 = (blk << 5u) + lane;
        const float4 h  = float4(res4[idx4]);
        const float4 nw = float4(w4[idx4]);
        const float4 sg = s4[idx4];
        const float4 v  = (h * inv_rms) * nw * sg;
        const float4 yr = sioq_simd_fwht128(v, lane);
        oh4[idx4] = half4(yr);

        if (params.emit_int8 != 0u) {
            const float4 ay = abs(yr);
            local_amax = max(local_amax, max(max(ay.x, ay.y), max(ay.z, ay.w)));
        }
    }

    // Pass 3 (optional): Row-local symmetric INT8 quantization for Profile P3
    if (params.emit_int8 != 0u) {
        const float sg_amax = simd_max(local_amax);
        if (lane == 0u) {
            tg_amax[sgi] = sg_amax;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float row_amax  = max(max(tg_amax[0], tg_amax[1]), max(tg_amax[2], tg_amax[3]));
        const float row_scale = (row_amax > 0.0f) ? (row_amax / 127.0f) : 1.0f;
        const float inv_scale = 1.0f / row_scale;

        if (sgi == 0u && lane == 0u) {
            out_row_scales[row] = row_scale;
        }

        device char4* oi4 = (device char4*)(out_int8 + base);
        for (uint blk = sgi; blk < n_blk; blk += 4u) {
            const uint idx4 = (blk << 5u) + lane;
            const float4 qf = clamp(rint(float4(oh4[idx4]) * inv_scale),
                                    float4(-127.0f), float4(127.0f));
            oi4[idx4] = char4(int8_t(qf.x), int8_t(qf.y), int8_t(qf.z), int8_t(qf.w));
        }
    }
}
