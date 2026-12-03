// ============================================================================
// SIOQ v0.6.3 Apple M1/M2/M3/M4 Pure Metal 3.2 Kernels (Non-NAX Fallback)
// ----------------------------------------------------------------------------
// Zero Metal 4.1 / MetalPerformancePrimitives / NAX dependencies!
// Compiles cleanly under `-std=metal3.2` on M1/M2/M3/M4 (and M5 for A/B).
//
// Kernels:
//   1. sioq_m3_make_decode_indirect      : Indirect grid for vec16 decode
//   2. sioq_m3_make_pf_tiles             : BM=32 tile table + indirect grid
//   3. sioq_m3_make_hybrid_indirect      : Hybrid vec16 (cnt<thresh) + sgm32x64 (cnt>=thresh)
//   4. sioq_m3_mxfp4_dec_up_vec16        : Direct-BF16 coalesced 16-lane MXFP4 Up + SwiGLU (0-ULP vs M5)
//   5. sioq_m3_mxfp4_dec_down_vec16      : Direct-half coalesced 16-lane MXFP4 Down -> weighted BF16 (0-ULP vs M5)
//   6. sioq_m3_mxfp4_pf_up_sgm32x64      : Metal 3.2 simdgroup_matrix<half,8,8> MXFP4 Up + SwiGLU (BM=32, BN=64, BK=32)
//   7. sioq_m3_mxfp4_pf_down_sgm32x64    : Metal 3.2 simdgroup_matrix<half,8,8> MXFP4 Down -> weighted BF16
//   8. sioq_m3_i8h_vec16_dec_f32         : Zero-copy 703 MiB INT8 output head (vec16)
//   9. sioq_m3_fp4h_vec16_dec_f32        : Zero-copy 355 MiB FP4H output head (vec16)
//  10. sioq_m3_topk_cand_extract         : Direct-UMA exact GPU Top-K candidate extractor
//  11. sioq_m3_route_hist_accum          : Router activation histogram accumulator
// ============================================================================

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>

using namespace metal;

constant uint SIOQ_M3_FLAG_RAW_UE8M0     = (1u << 1u);
constant uint SIOQ_M3_FLAG_ROW_MAJOR_FP4 = (1u << 6u);

struct SioqL0FusedUpArgs {
    uint  K;
    uint  N;
    uint  topk;
    uint  stride1;
    uint  stride3;
    uint  flags1;
    uint  flags3;
    uint  use_slots;
    float limit;
    float w1_f0;
    float w1_f1;
    float w1_f2;
    float w3_f0;
    float w3_f1;
    float w3_f2;
    uint  pad0;
};

struct SioqL0FusedDownArgs {
    uint  K;
    uint  N;
    uint  stride2;
    uint  flags2;
    uint  use_slots;
    float w2_f0;
    float w2_f1;
    float w2_f2;
};

struct SioqL0TileIndirectArgs {
    uint grid_x_up;
    uint grid_x_down;
    uint pad0;
    uint pad1;
};

struct SioqL0HybridIndirectArgs {
    uint grid_x_vec16_up;
    uint grid_x_vec16_down;
    uint grid_x_nax_up;
    uint grid_x_nax_down;
    uint thresh;
    uint tile_r;
    uint pad0;
    uint pad1;
};

struct SioqL0Fp8Blk32Args {
    uint K;
    uint N;
    uint R;
    uint x_row_stride;
    uint y_row_stride;
    uint pad0;
    long xs;
    long ws;
    long ss;
    long ys;
};

struct SioqTopkCandArgs {
    uint vocab;
    uint k_want;
    uint k_stride;
    uint pad0;
};

// ============================================================================
// Shared pure Metal 3.2 helpers
// ============================================================================

inline float sioq_m3_ue8m0_to_float(uchar code) {
    if (code == 0u)   return 0x1p-127f;
    if (code == 255u) return NAN;
    return as_type<float>(uint(code) << 23u);
}

inline float sioq_m3_ue8m0_decode_escape(
    device const uint*  words,
    device const uint*  sb_offsets,
    device const uchar* exceptions,
    uint                idx,
    uint                w,
    uint                b)
{
    const uint sb      = idx >> 7u;
    const uint w_base  = sb << 3u;
    const uint w_in_sb = (idx >> 4u) & 7u;
    uint rank = sb_offsets[sb];
    for (uint k = 0u; k < w_in_sb; ++k) {
        const uint pw = words[w_base + k];
        rank += popcount((pw & (pw >> 1u)) & 0x55555555u);
    }
    const uint esc_bits = (w & (w >> 1u)) & 0x55555555u;
    const uint mask     = (1u << (2u * b)) - 1u;
    rank += popcount(esc_bits & mask);
    return sioq_m3_ue8m0_to_float(exceptions[rank]);
}

inline float sioq_m3_scale_from_word_x16384(
    device const uint*  words,
    device const uint*  sb_offsets,
    device const uchar* exc,
    uint                sidx,
    uint                word,
    uint                b,
    float               f0_s,
    float               f1_s,
    float               f2_s)
{
    const uint code2 = (word >> (2u * b)) & 3u;
    return (code2 == 0u) ? f0_s
         : (code2 == 1u) ? f1_s
         : (code2 == 2u) ? f2_s
         : (sioq_m3_ue8m0_decode_escape(words, sb_offsets, exc, sidx, word, b) * 16384.0f);
}

inline float sioq_m3_scale_cached(
    device const uint*  words,
    device const uint*  sb_offsets,
    device const uchar* exceptions,
    uint                sidx,
    bool                raw_ue,
    float               f0,
    float               f1,
    float               f2,
    thread uint&        my_widx,
    thread uint&        my_word)
{
    if (raw_ue) {
        return sioq_m3_ue8m0_to_float(exceptions[sidx]);
    }
    const uint widx = sidx >> 4u;
    if (widx != my_widx) {
        my_widx = widx;
        my_word = words[widx];
    }
    const uint b     = sidx & 15u;
    const uint code2 = (my_word >> (2u * b)) & 3u;
    return (code2 == 0u) ? f0
         : (code2 == 1u) ? f1
         : (code2 == 2u) ? f2
         : sioq_m3_ue8m0_decode_escape(words, sb_offsets, exceptions, sidx, my_word, b);
}

inline void sioq_m3_fp4_word_scaled(uint u, thread float (&w)[8]) {
    const half2 a = as_type<half2>(((u << 9u) & 0x0E000E00u) | ((u << 12u) & 0x80008000u));
    const half2 b = as_type<half2>(((u << 5u) & 0x0E000E00u) | ((u << 8u)  & 0x80008000u));
    const half2 c = as_type<half2>(((u << 1u) & 0x0E000E00u) | ((u << 4u)  & 0x80008000u));
    const half2 d = as_type<half2>(((u >> 3u) & 0x0E000E00u) | (u          & 0x80008000u));
    w[0] = float(a.x); w[4] = float(a.y);
    w[1] = float(b.x); w[5] = float(b.y);
    w[2] = float(c.x); w[6] = float(c.y);
    w[3] = float(d.x); w[7] = float(d.y);
}

// Decode 8 FP4 E2M1 weights from `u` scaled by `sc_x = ue8m0 * 16384.0f * 16.0f` into `half` column slice
inline void sioq_m3_fp4_word_to_tg_col(
    uint                u,
    float               sc_x,
    threadgroup half*   dst_col_base,
    uint                k_base)
{
    const half2 a = as_type<half2>(((u << 9u) & 0x0E000E00u) | ((u << 12u) & 0x80008000u));
    const half2 b = as_type<half2>(((u << 5u) & 0x0E000E00u) | ((u << 8u)  & 0x80008000u));
    const half2 c = as_type<half2>(((u << 1u) & 0x0E000E00u) | ((u << 4u)  & 0x80008000u));
    const half2 d = as_type<half2>(((u >> 3u) & 0x0E000E00u) | (u          & 0x80008000u));
    const half2 h04 = half2(float2(a) * sc_x);
    const half2 h15 = half2(float2(b) * sc_x);
    const half2 h26 = half2(float2(c) * sc_x);
    const half2 h37 = half2(float2(d) * sc_x);
    dst_col_base[(k_base + 0u) * 64u] = h04.x;
    dst_col_base[(k_base + 1u) * 64u] = h15.x;
    dst_col_base[(k_base + 2u) * 64u] = h26.x;
    dst_col_base[(k_base + 3u) * 64u] = h37.x;
    dst_col_base[(k_base + 4u) * 64u] = h04.y;
    dst_col_base[(k_base + 5u) * 64u] = h15.y;
    dst_col_base[(k_base + 6u) * 64u] = h26.y;
    dst_col_base[(k_base + 7u) * 64u] = h37.y;
}

inline float sioq_m3_xtree16(float v) {
    v += simd_shuffle_xor(v, 1u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 8u);
    return v;
}

// ============================================================================
// 1-3. Indirect Dispatch & Tile Builders
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(32)]]
void sioq_m3_make_decode_indirect(
    device const uint*              nslots       [[buffer(0)]],
    device uint*                    indirect_buf [[buffer(1)]],
    constant SioqL0TileIndirectArgs& a           [[buffer(2)]],
    uint                            tid          [[thread_index_in_simdgroup]])
{
    if (tid != 0u) return;
    const uint ns = nslots[0];
    indirect_buf[0]  = a.grid_x_up;
    indirect_buf[1]  = ns;
    indirect_buf[2]  = 1u;
    indirect_buf[3]  = 0u;
    indirect_buf[4]  = a.grid_x_down;
    indirect_buf[5]  = ns;
    indirect_buf[6]  = 1u;
    indirect_buf[7]  = 0u;
    indirect_buf[8]  = a.pad0;
    indirect_buf[9]  = ns;
    indirect_buf[10] = 1u;
    indirect_buf[11] = 0u;
}

[[kernel, max_total_threads_per_threadgroup(32)]]
void sioq_m3_make_pf_tiles(
    device const uint*              slots        [[buffer(0)]],
    device const uint*              nslots       [[buffer(1)]],
    device uint4*                   tiles        [[buffer(2)]],
    device uint*                    indirect_buf [[buffer(3)]],
    constant SioqL0TileIndirectArgs& a           [[buffer(4)]],
    uint                            tid          [[thread_index_in_simdgroup]])
{
    if (tid != 0u) return;
    const uint ns = nslots[0];
    const uint tile_r = (a.pad1 != 0u) ? a.pad1 : 32u;
    uint n = 0u;
    for (uint s = 0u; s < ns; ++s) {
        const uint e     = slots[3u * s + 0u];
        const uint first = slots[3u * s + 1u];
        const uint cnt   = slots[3u * s + 2u];
        for (uint r = 0u; r < cnt; r += tile_r) {
            tiles[1u + n] = uint4(e, first + r, min(tile_r, cnt - r), 0u);
            ++n;
        }
    }
    tiles[0] = uint4(n, 0u, 0u, 0u);
    indirect_buf[0] = a.grid_x_up;
    indirect_buf[1] = n;
    indirect_buf[2] = 1u;
    indirect_buf[3] = 0u;
    indirect_buf[4] = a.grid_x_down;
    indirect_buf[5] = n;
    indirect_buf[6] = 1u;
    indirect_buf[7] = 0u;
}

[[kernel, max_total_threads_per_threadgroup(32)]]
void sioq_m3_make_hybrid_indirect(
    device const uint*                 slots        [[buffer(0)]],
    device const uint*                 nslots       [[buffer(1)]],
    device uint*                       small_slots  [[buffer(2)]],
    device uint4*                      sgm_tiles    [[buffer(3)]],
    device uint*                       indirect_buf [[buffer(4)]],
    constant SioqL0HybridIndirectArgs& a            [[buffer(5)]],
    uint                               tid          [[thread_index_in_simdgroup]])
{
    if (tid != 0u) return;
    const uint ns = nslots[0];
    const uint thresh = (a.thresh != 0u) ? a.thresh : 9u;
    const uint raw_tr = a.tile_r & 0x7FFFFFFFu;
    const uint tile_r = (raw_tr != 0u) ? raw_tr : 32u;
    uint n_small = 0u;
    uint n_tiles = 0u;
    for (uint s = 0u; s < ns; ++s) {
        const uint e     = slots[3u * s + 0u];
        const uint first = slots[3u * s + 1u];
        const uint cnt   = slots[3u * s + 2u];
        if (cnt == 0u) continue;
        const bool promote = (thresh == 1u) || (cnt >= thresh);
        if (!promote) {
            small_slots[3u * n_small + 0u] = e;
            small_slots[3u * n_small + 1u] = first;
            small_slots[3u * n_small + 2u] = cnt;
            ++n_small;
        } else {
            for (uint r = 0u; r < cnt; r += tile_r) {
                sgm_tiles[1u + n_tiles] = uint4(e, first + r, min(tile_r, cnt - r), 0u);
                ++n_tiles;
            }
        }
    }
    sgm_tiles[0]     = uint4(n_tiles, n_small, 0u, 0u);
    indirect_buf[0]  = a.grid_x_vec16_up;
    indirect_buf[1]  = n_small;
    indirect_buf[2]  = 1u;
    indirect_buf[3]  = 0u;
    indirect_buf[4]  = a.grid_x_vec16_down;
    indirect_buf[5]  = n_small;
    indirect_buf[6]  = 1u;
    indirect_buf[7]  = 0u;
    indirect_buf[8]  = a.grid_x_nax_up;
    indirect_buf[9]  = n_tiles;
    indirect_buf[10] = 1u;
    indirect_buf[11] = 0u;
    indirect_buf[12] = a.grid_x_nax_down;
    indirect_buf[13] = n_tiles;
    indirect_buf[14] = 1u;
    indirect_buf[15] = 0u;
}

// ============================================================================
// 4-5. Direct 16-Lane MXFP4 Decode Up & Down (0-ULP identical to M5 vec16)
// ============================================================================

template <uint RP>
inline void sioq_m3_dec_up_rows_q(
    device const bfloat* X_bf16,
    uint4                q1,
    uint4                q3,
    thread const uint    (&src)[RP],
    uint                 K,
    uint                 g,
    thread float         (&p1)[RP],
    thread float         (&p3)[RP])
{
    #pragma unroll
    for (uint r = 0u; r < RP; ++r) { p1[r] = 0.0f; p3[r] = 0.0f; }

    #pragma unroll
    for (uint w_i = 0u; w_i < 4u; ++w_i) {
        const uint u1 = (w_i == 0u) ? q1.x : (w_i == 1u) ? q1.y : (w_i == 2u) ? q1.z : q1.w;
        const uint u3 = (w_i == 0u) ? q3.x : (w_i == 1u) ? q3.y : (w_i == 2u) ? q3.z : q3.w;
        float w1[8], w3[8];
        sioq_m3_fp4_word_scaled(u1, w1);
        sioq_m3_fp4_word_scaled(u3, w3);
        const ulong k_off = ulong(g << 5u) + ulong(w_i << 3u);
        #pragma unroll
        for (uint r = 0u; r < RP; ++r) {
            device const bfloat4* x = (device const bfloat4*)(X_bf16 + ulong(src[r]) * ulong(K) + k_off);
            const float4 xa  = float4(x[0]);
            const float4 xb4 = float4(x[1]);
            p1[r] = fma(xa.x, w1[0], p1[r]); p3[r] = fma(xa.x, w3[0], p3[r]);
            p1[r] = fma(xa.y, w1[1], p1[r]); p3[r] = fma(xa.y, w3[1], p3[r]);
            p1[r] = fma(xa.z, w1[2], p1[r]); p3[r] = fma(xa.z, w3[2], p3[r]);
            p1[r] = fma(xa.w, w1[3], p1[r]); p3[r] = fma(xa.w, w3[3], p3[r]);
            p1[r] = fma(xb4.x, w1[4], p1[r]); p3[r] = fma(xb4.x, w3[4], p3[r]);
            p1[r] = fma(xb4.y, w1[5], p1[r]); p3[r] = fma(xb4.y, w3[5], p3[r]);
            p1[r] = fma(xb4.z, w1[6], p1[r]); p3[r] = fma(xb4.z, w3[6], p3[r]);
            p1[r] = fma(xb4.w, w1[7], p1[r]); p3[r] = fma(xb4.w, w3[7], p3[r]);
        }
    }
}

template <uint RP>
inline void sioq_m3_dec_up_vec16_pass(
    device const bfloat*        X_bf16,
    device const uchar*         wp1,
    device const uint*          w1_ue_words,
    device const uint*          w1_ue_sb,
    device const uchar*         w1_ue_exc,
    device const uchar*         wp3,
    device const uint*          w3_ue_words,
    device const uint*          w3_ue_sb,
    device const uchar*         w3_ue_exc,
    device const uint*          pairs,
    device half*                act_out,
    constant SioqL0FusedUpArgs& a,
    uint                        first,
    uint                        r0,
    uint                        rn,
    uint                        n,
    uint                        sc_base,
    uint                        c)
{
    uint src[RP];
    #pragma unroll
    for (uint r = 0u; r < RP; ++r) src[r] = pairs[first + r0 + min(r, rn - 1u)] / a.topk;

    const uint K = a.K;
    const uint G = K >> 5u;
    const bool raw1 = (a.flags1 & SIOQ_M3_FLAG_RAW_UE8M0) != 0u;
    const bool raw3 = (a.flags3 & SIOQ_M3_FLAG_RAW_UE8M0) != 0u;
    const float w1_s0 = a.w1_f0 * 16384.0f, w1_s1 = a.w1_f1 * 16384.0f, w1_s2 = a.w1_f2 * 16384.0f;
    const float w3_s0 = a.w3_f0 * 16384.0f, w3_s1 = a.w3_f1 * 16384.0f, w3_s2 = a.w3_f2 * 16384.0f;

    float acc1[RP], acc3[RP];
    #pragma unroll
    for (uint r = 0u; r < RP; ++r) { acc1[r] = 0.0f; acc3[r] = 0.0f; }

    if (c < G) {
        if (!raw1 && !raw3) {
            uint4 q1 = *(device const uint4*)(wp1 + ulong(c) * 16ul);
            uint4 q3 = *(device const uint4*)(wp3 + ulong(c) * 16ul);
            uint sw1 = w1_ue_words[(sc_base + c) >> 4u];
            uint sw3 = w3_ue_words[(sc_base + c) >> 4u];
            for (uint g = c; g < G; g += 16u) {
                const uint gn = g + 16u;
                uint4 q1_nxt = uint4(0u), q3_nxt = uint4(0u);
                uint sw1_nxt = 0u, sw3_nxt = 0u;
                if (gn < G) {
                    q1_nxt  = *(device const uint4*)(wp1 + ulong(gn) * 16ul);
                    q3_nxt  = *(device const uint4*)(wp3 + ulong(gn) * 16ul);
                    sw1_nxt = w1_ue_words[(sc_base + gn) >> 4u];
                    sw3_nxt = w3_ue_words[(sc_base + gn) >> 4u];
                }
                const uint sidx = sc_base + g;
                const float sc1 = sioq_m3_scale_from_word_x16384(w1_ue_words, w1_ue_sb, w1_ue_exc, sidx, sw1, sidx & 15u, w1_s0, w1_s1, w1_s2);
                const float sc3 = sioq_m3_scale_from_word_x16384(w3_ue_words, w3_ue_sb, w3_ue_exc, sidx, sw3, sidx & 15u, w3_s0, w3_s1, w3_s2);
                float p1[RP], p3[RP];
                sioq_m3_dec_up_rows_q<RP>(X_bf16, q1, q3, src, K, g, p1, p3);
                #pragma unroll
                for (uint r = 0u; r < RP; ++r) {
                    acc1[r] = fma(p1[r], sc1, acc1[r]);
                    acc3[r] = fma(p3[r], sc3, acc3[r]);
                }
                q1 = q1_nxt; q3 = q3_nxt;
                sw1 = sw1_nxt; sw3 = sw3_nxt;
            }
        } else if (raw1 && raw3) {
            uint4 q1 = *(device const uint4*)(wp1 + ulong(c) * 16ul);
            uint4 q3 = *(device const uint4*)(wp3 + ulong(c) * 16ul);
            uchar r1 = w1_ue_exc[sc_base + c];
            uchar r3 = w3_ue_exc[sc_base + c];
            for (uint g = c; g < G; g += 16u) {
                const uint gn = g + 16u;
                uint4 q1_nxt = uint4(0u), q3_nxt = uint4(0u);
                uchar r1_nxt = 0u, r3_nxt = 0u;
                if (gn < G) {
                    q1_nxt = *(device const uint4*)(wp1 + ulong(gn) * 16ul);
                    q3_nxt = *(device const uint4*)(wp3 + ulong(gn) * 16ul);
                    r1_nxt = w1_ue_exc[sc_base + gn];
                    r3_nxt = w3_ue_exc[sc_base + gn];
                }
                const float sc1 = (r1 >= 1u && r1 <= 240u) ? as_type<float>((uint(r1) + 14u) << 23u) : (sioq_m3_ue8m0_to_float(r1) * 16384.0f);
                const float sc3 = (r3 >= 1u && r3 <= 240u) ? as_type<float>((uint(r3) + 14u) << 23u) : (sioq_m3_ue8m0_to_float(r3) * 16384.0f);
                float p1[RP], p3[RP];
                sioq_m3_dec_up_rows_q<RP>(X_bf16, q1, q3, src, K, g, p1, p3);
                #pragma unroll
                for (uint r = 0u; r < RP; ++r) {
                    acc1[r] = fma(p1[r], sc1, acc1[r]);
                    acc3[r] = fma(p3[r], sc3, acc3[r]);
                }
                q1 = q1_nxt; q3 = q3_nxt;
                r1 = r1_nxt; r3 = r3_nxt;
            }
        } else {
            uint4 q1 = *(device const uint4*)(wp1 + ulong(c) * 16ul);
            uint4 q3 = *(device const uint4*)(wp3 + ulong(c) * 16ul);
            uchar r1 = raw1 ? w1_ue_exc[sc_base + c] : 0u;
            uchar r3 = raw3 ? w3_ue_exc[sc_base + c] : 0u;
            for (uint g = c; g < G; g += 16u) {
                const uint gn = g + 16u;
                uint4 q1_nxt = uint4(0u), q3_nxt = uint4(0u);
                uchar r1_nxt = 0u, r3_nxt = 0u;
                if (gn < G) {
                    q1_nxt = *(device const uint4*)(wp1 + ulong(gn) * 16ul);
                    q3_nxt = *(device const uint4*)(wp3 + ulong(gn) * 16ul);
                    if (raw1) r1_nxt = w1_ue_exc[sc_base + gn];
                    if (raw3) r3_nxt = w3_ue_exc[sc_base + gn];
                }
                const uint sidx = sc_base + g;
                const float sc1 = raw1
                    ? (sioq_m3_ue8m0_to_float(r1) * 16384.0f)
                    : sioq_m3_scale_from_word_x16384(w1_ue_words, w1_ue_sb, w1_ue_exc, sidx, w1_ue_words[sidx >> 4u], sidx & 15u, w1_s0, w1_s1, w1_s2);
                const float sc3 = raw3
                    ? (sioq_m3_ue8m0_to_float(r3) * 16384.0f)
                    : sioq_m3_scale_from_word_x16384(w3_ue_words, w3_ue_sb, w3_ue_exc, sidx, w3_ue_words[sidx >> 4u], sidx & 15u, w3_s0, w3_s1, w3_s2);
                float p1[RP], p3[RP];
                sioq_m3_dec_up_rows_q<RP>(X_bf16, q1, q3, src, K, g, p1, p3);
                #pragma unroll
                for (uint r = 0u; r < RP; ++r) {
                    acc1[r] = fma(p1[r], sc1, acc1[r]);
                    acc3[r] = fma(p3[r], sc3, acc3[r]);
                }
                q1 = q1_nxt; q3 = q3_nxt;
                r1 = r1_nxt; r3 = r3_nxt;
            }
        }
    }

    #pragma unroll
    for (uint r = 0u; r < RP; ++r) {
        float g_val = sioq_m3_xtree16(acc1[r]);
        float u_val = sioq_m3_xtree16(acc3[r]);
        if (c == 0u && r < rn) {
            if (a.limit > 0.0f) {
                g_val = min(g_val, a.limit);
                u_val = clamp(u_val, -a.limit, a.limit);
            }
            act_out[ulong(first + r0 + r) * ulong(a.N) + ulong(n)] = half((g_val / (1.0f + exp(-g_val))) * u_val);
        }
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void sioq_m3_mxfp4_dec_up_vec16(
    device const bfloat*        X_bf16      [[buffer(0)]],
    device const uchar*         W1_fp4      [[buffer(1)]],
    device const uint*          w1_ue_words [[buffer(2)]],
    device const uint*          w1_ue_sb    [[buffer(3)]],
    device const uchar*         w1_ue_exc   [[buffer(4)]],
    device const uchar*         W3_fp4      [[buffer(5)]],
    device const uint*          w3_ue_words [[buffer(6)]],
    device const uint*          w3_ue_sb    [[buffer(7)]],
    device const uchar*         w3_ue_exc   [[buffer(8)]],
    device const uint*          slots       [[buffer(9)]],
    device const uint*          nslots      [[buffer(10)]],
    device const uint*          pairs       [[buffer(11)]],
    device half*                act_out     [[buffer(12)]],
    constant SioqL0FusedUpArgs& a           [[buffer(13)]],
    uint2                       tg          [[threadgroup_position_in_grid]],
    uint                        sg          [[simdgroup_index_in_threadgroup]],
    uint                        lane        [[thread_index_in_simdgroup]])
{
    if (tg.y >= nslots[0]) return;
    const uint n = (tg.x << 3u) + (sg << 1u) + (lane >> 4u);
    if (n >= a.N) return;
    const uint count = slots[3u * tg.y + 2u];
    if (count == 0u) return;

    const uint expert_id = slots[3u * tg.y + 0u];
    const uint first     = slots[3u * tg.y + 1u];
    const uint c         = lane & 15u;
    const uint G         = a.K >> 5u;
    const ulong rowb     = ulong(a.K >> 1u);
    device const uchar* wp1 = W1_fp4 + ulong(expert_id) * ulong(a.stride1) + ulong(n) * rowb;
    device const uchar* wp3 = W3_fp4 + ulong(expert_id) * ulong(a.stride3) + ulong(n) * rowb;
    const uint sc_base = uint(ulong(expert_id) * ulong(a.N) * ulong(G) + ulong(n) * ulong(G));

    for (uint r0 = 0u, rp = 0u; r0 < count; r0 += rp) {
        const uint rem = count - r0;
        if (rem == 1u) {
            rp = 1u;
            sioq_m3_dec_up_vec16_pass<1u>(X_bf16, wp1, w1_ue_words, w1_ue_sb, w1_ue_exc, wp3, w3_ue_words, w3_ue_sb, w3_ue_exc, pairs, act_out, a, first, r0, 1u, n, sc_base, c);
        } else if (rem == 2u) {
            rp = 2u;
            sioq_m3_dec_up_vec16_pass<2u>(X_bf16, wp1, w1_ue_words, w1_ue_sb, w1_ue_exc, wp3, w3_ue_words, w3_ue_sb, w3_ue_exc, pairs, act_out, a, first, r0, 2u, n, sc_base, c);
        } else if (rem <= 4u) {
            rp = 4u;
            sioq_m3_dec_up_vec16_pass<4u>(X_bf16, wp1, w1_ue_words, w1_ue_sb, w1_ue_exc, wp3, w3_ue_words, w3_ue_sb, w3_ue_exc, pairs, act_out, a, first, r0, rem, n, sc_base, c);
        } else {
            rp = 8u;
            sioq_m3_dec_up_vec16_pass<8u>(X_bf16, wp1, w1_ue_words, w1_ue_sb, w1_ue_exc, wp3, w3_ue_words, w3_ue_sb, w3_ue_exc, pairs, act_out, a, first, r0, min(8u, rem), n, sc_base, c);
        }
    }
}

template <uint RP>
inline void sioq_m3_dec_down_rows_q(
    device const half* act_half,
    uint4              q2,
    thread const uint  (&src)[RP],
    uint               K,
    uint               g,
    thread float       (&p)[RP])
{
    #pragma unroll
    for (uint r = 0u; r < RP; ++r) p[r] = 0.0f;

    #pragma unroll
    for (uint w_i = 0u; w_i < 4u; ++w_i) {
        const uint u = (w_i == 0u) ? q2.x : (w_i == 1u) ? q2.y : (w_i == 2u) ? q2.z : q2.w;
        float w[8];
        sioq_m3_fp4_word_scaled(u, w);
        const ulong k_off = ulong(g << 5u) + ulong(w_i << 3u);
        #pragma unroll
        for (uint r = 0u; r < RP; ++r) {
            device const half4* x = (device const half4*)(act_half + ulong(src[r]) * ulong(K) + k_off);
            const float4 xa  = float4(x[0]);
            const float4 xb4 = float4(x[1]);
            p[r] = fma(xa.x, w[0], p[r]);
            p[r] = fma(xa.y, w[1], p[r]);
            p[r] = fma(xa.z, w[2], p[r]);
            p[r] = fma(xa.w, w[3], p[r]);
            p[r] = fma(xb4.x, w[4], p[r]);
            p[r] = fma(xb4.y, w[5], p[r]);
            p[r] = fma(xb4.z, w[6], p[r]);
            p[r] = fma(xb4.w, w[7], p[r]);
        }
    }
}

template <uint RP>
inline void sioq_m3_dec_down_vec16_pass(
    device const half*            act_half,
    device const uchar*           wp2,
    device const uint*            w2_ue_words,
    device const uint*            w2_ue_sb,
    device const uchar*           w2_ue_exc,
    device const uint*            pairs,
    device const float*           route_wts,
    device bfloat*                eout_bf16,
    constant SioqL0FusedDownArgs& a,
    uint                          first,
    uint                          r0,
    uint                          rn,
    uint                          n,
    uint                          sc_base,
    uint                          c)
{
    uint src[RP];
    #pragma unroll
    for (uint r = 0u; r < RP; ++r) src[r] = first + r0 + min(r, rn - 1u);

    const uint K = a.K;
    const uint G = K >> 5u;
    const bool raw2 = (a.flags2 & SIOQ_M3_FLAG_RAW_UE8M0) != 0u;
    const float w2_s0 = a.w2_f0 * 16384.0f, w2_s1 = a.w2_f1 * 16384.0f, w2_s2 = a.w2_f2 * 16384.0f;

    float acc[RP];
    #pragma unroll
    for (uint r = 0u; r < RP; ++r) acc[r] = 0.0f;

    if (c < G) {
        if (!raw2) {
            uint4 q2 = *(device const uint4*)(wp2 + ulong(c) * 16ul);
            uint sw2 = w2_ue_words[(sc_base + c) >> 4u];
            for (uint g = c; g < G; g += 16u) {
                const uint gn = g + 16u;
                const uint4 q2_nxt = (gn < G) ? *(device const uint4*)(wp2 + ulong(gn) * 16ul) : uint4(0u);
                const uint sw2_nxt = (gn < G) ? w2_ue_words[(sc_base + gn) >> 4u] : 0u;
                const uint sidx = sc_base + g;
                const float sc2 = sioq_m3_scale_from_word_x16384(w2_ue_words, w2_ue_sb, w2_ue_exc, sidx, sw2, sidx & 15u, w2_s0, w2_s1, w2_s2);
                float p[RP];
                sioq_m3_dec_down_rows_q<RP>(act_half, q2, src, K, g, p);
                #pragma unroll
                for (uint r = 0u; r < RP; ++r) acc[r] = fma(p[r], sc2, acc[r]);
                q2 = q2_nxt;
                sw2 = sw2_nxt;
            }
        } else {
            uint4 q2 = *(device const uint4*)(wp2 + ulong(c) * 16ul);
            uchar r2 = w2_ue_exc[sc_base + c];
            for (uint g = c; g < G; g += 16u) {
                const uint gn = g + 16u;
                const uint4 q2_nxt = (gn < G) ? *(device const uint4*)(wp2 + ulong(gn) * 16ul) : uint4(0u);
                const uchar r2_nxt = (gn < G) ? w2_ue_exc[sc_base + gn] : 0u;
                const float sc2 = (r2 >= 1u && r2 <= 240u) ? as_type<float>((uint(r2) + 14u) << 23u) : (sioq_m3_ue8m0_to_float(r2) * 16384.0f);
                float p[RP];
                sioq_m3_dec_down_rows_q<RP>(act_half, q2, src, K, g, p);
                #pragma unroll
                for (uint r = 0u; r < RP; ++r) acc[r] = fma(p[r], sc2, acc[r]);
                q2 = q2_nxt;
                r2 = r2_nxt;
            }
        }
    }

    #pragma unroll
    for (uint r = 0u; r < RP; ++r) {
        const float v = sioq_m3_xtree16(acc[r]);
        if (c == 0u && r < rn) {
            const uint pos = first + r0 + r;
            eout_bf16[ulong(pos) * ulong(a.N) + ulong(n)] = bfloat(v * route_wts[pairs[pos]]);
        }
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void sioq_m3_mxfp4_dec_down_vec16(
    device const half*            act_half    [[buffer(0)]],
    device const uchar*           W2_fp4      [[buffer(1)]],
    device const uint*            w2_ue_words [[buffer(2)]],
    device const uint*            w2_ue_sb    [[buffer(3)]],
    device const uchar*           w2_ue_exc   [[buffer(4)]],
    device const uint*            slots       [[buffer(5)]],
    device const uint*            nslots      [[buffer(6)]],
    device const uint*            pairs       [[buffer(7)]],
    device const float*           route_wts   [[buffer(8)]],
    device bfloat*                eout_bf16   [[buffer(9)]],
    constant SioqL0FusedDownArgs& a           [[buffer(10)]],
    uint2                         tg          [[threadgroup_position_in_grid]],
    uint                          sg          [[simdgroup_index_in_threadgroup]],
    uint                          lane        [[thread_index_in_simdgroup]])
{
    if (tg.y >= nslots[0]) return;
    const uint n = (tg.x << 3u) + (sg << 1u) + (lane >> 4u);
    if (n >= a.N) return;
    const uint count = slots[3u * tg.y + 2u];
    if (count == 0u) return;

    const uint expert_id = slots[3u * tg.y + 0u];
    const uint first     = slots[3u * tg.y + 1u];
    const uint c         = lane & 15u;
    const uint G         = a.K >> 5u;
    const ulong rowb     = ulong(a.K >> 1u);
    device const uchar* wp2 = W2_fp4 + ulong(expert_id) * ulong(a.stride2) + ulong(n) * rowb;
    const uint sc_base = uint(ulong(expert_id) * ulong(a.N) * ulong(G) + ulong(n) * ulong(G));

    for (uint r0 = 0u, rp = 0u; r0 < count; r0 += rp) {
        const uint rem = count - r0;
        if (rem == 1u) {
            rp = 1u;
            sioq_m3_dec_down_vec16_pass<1u>(act_half, wp2, w2_ue_words, w2_ue_sb, w2_ue_exc, pairs, route_wts, eout_bf16, a, first, r0, 1u, n, sc_base, c);
        } else if (rem == 2u) {
            rp = 2u;
            sioq_m3_dec_down_vec16_pass<2u>(act_half, wp2, w2_ue_words, w2_ue_sb, w2_ue_exc, pairs, route_wts, eout_bf16, a, first, r0, 2u, n, sc_base, c);
        } else if (rem <= 4u) {
            rp = 4u;
            sioq_m3_dec_down_vec16_pass<4u>(act_half, wp2, w2_ue_words, w2_ue_sb, w2_ue_exc, pairs, route_wts, eout_bf16, a, first, r0, rem, n, sc_base, c);
        } else {
            rp = 8u;
            sioq_m3_dec_down_vec16_pass<8u>(act_half, wp2, w2_ue_words, w2_ue_sb, w2_ue_exc, pairs, route_wts, eout_bf16, a, first, r0, min(8u, rem), n, sc_base, c);
        }
    }
}

// ============================================================================
// 6-7. Native Metal 3.2 `simdgroup_matrix<half, 8, 8>` MXFP4 Prefill MoE
//      BM = 32, BN = 64, BK = 32 (4 simdgroups = 128 threads, 2x2 spatial grid)
//      16 KiB TG SRAM (Up) / 8 KiB TG SRAM (Down) -> 2-4 TGs/core on M3 Ultra!
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(128)]]
void sioq_m3_mxfp4_pf_up_sgm32x64(
    device const bfloat*        X_bf16      [[buffer(0)]],
    device const uchar*         W1_fp4      [[buffer(1)]],
    device const uint*          w1_ue_words [[buffer(2)]],
    device const uint*          w1_ue_sb    [[buffer(3)]],
    device const uchar*         w1_ue_exc   [[buffer(4)]],
    device const uchar*         W3_fp4      [[buffer(5)]],
    device const uint*          w3_ue_words [[buffer(6)]],
    device const uint*          w3_ue_sb    [[buffer(7)]],
    device const uchar*         w3_ue_exc   [[buffer(8)]],
    device const uint*          tiles_u32   [[buffer(9)]],
    device const uint*          nslots      [[buffer(10)]],
    device const uint*          pairs       [[buffer(11)]],
    device half*                act_out     [[buffer(12)]],
    constant SioqL0FusedUpArgs& a           [[buffer(13)]],
    uint2                       tg          [[threadgroup_position_in_grid]],
    uint                        t           [[thread_index_in_threadgroup]],
    uint                        sg          [[simdgroup_index_in_threadgroup]])
{
    (void)nslots;
    union SmemUp {
        struct {
            half x[32u * 32u];   //  2 KiB
            half w1[32u * 64u];  //  4 KiB ([K][N] row-major)
            half w3[32u * 64u];  //  4 KiB ([K][N] row-major)
        } k;
        struct {
            float g[32u * 64u];  //  8 KiB
            float u[32u * 64u];  //  8 KiB
        } out;
    };
    threadgroup SmemUp smem; // 16 KiB total -> 2 TGs/core on M3!

    device const uint4* tiles = (device const uint4*)tiles_u32;
    if (tg.y >= tiles[0].x) return;
    const uint4 tile     = tiles[1u + tg.y];
    const uint expert_id = tile.x;
    const uint first     = tile.y;
    const uint nr        = tile.z;
    const uint n_base    = tg.x << 6u;
    if (n_base >= a.N || nr == 0u) return;

    const uint K = a.K;
    const uint G = K >> 5u;

    // X loader coordinates: each of 128 threads loads 2 half4s (8 elements)
    const uint x_row0 = t >> 3u;           // 0..15
    const uint x_row1 = x_row0 + 16u;      // 16..31
    const uint x_col4 = (t & 7u) << 2u;    // 0, 4, ..., 28
    const uint src0   = (x_row0 < nr) ? (pairs[first + x_row0] / a.topk) : 0u;
    const uint src1   = (x_row1 < nr) ? (pairs[first + x_row1] / a.topk) : 0u;

    // W loader coordinates: threads 0..63 load W1 col 0..63; threads 64..127 load W3 col 0..63
    const bool is_w3   = (t >= 64u);
    const uint w_col   = t & 63u;
    const uint n_glob  = n_base + w_col;
    const bool w_live  = (n_glob < a.N);
    const uint w_flags = is_w3 ? a.flags3 : a.flags1;
    const bool raw_ue  = (w_flags & SIOQ_M3_FLAG_RAW_UE8M0) != 0u;
    const bool rm_fp4  = (w_flags & SIOQ_M3_FLAG_ROW_MAJOR_FP4) != 0u;
    const float f0     = is_w3 ? a.w3_f0 : a.w1_f0;
    const float f1     = is_w3 ? a.w3_f1 : a.w1_f1;
    const float f2     = is_w3 ? a.w3_f2 : a.w1_f2;

    device const uchar* W_bank   = is_w3 ? (W3_fp4 + ulong(expert_id) * ulong(a.stride3))
                                         : (W1_fp4 + ulong(expert_id) * ulong(a.stride1));
    device const uint*  ue_words = is_w3 ? w3_ue_words : w1_ue_words;
    device const uint*  ue_sb    = is_w3 ? w3_ue_sb    : w1_ue_sb;
    device const uchar* ue_exc   = is_w3 ? w3_ue_exc   : w1_ue_exc;
    threadgroup half*   w_dst    = (is_w3 ? smem.k.w3 : smem.k.w1) + w_col;

    const ulong rowb      = ulong(K >> 1u);
    const ulong w_rm_base = ulong(n_glob) * rowb;
    const ulong w_bk_base = ulong(n_glob >> 5u) * ulong(G) * 512ul + ulong(n_glob & 31u) * 16ul;
    const uint  sc_base   = uint(ulong(expert_id) * ulong(a.N) * ulong(G) + ulong(n_glob) * ulong(G));

    uint my_widx = 0xFFFFFFFFu;
    uint my_word = 0u;

    const uint sg_m  = sg >> 1u;       // 0..1 (16 rows each)
    const uint sg_n  = sg & 1u;        // 0..1 (32 cols each)
    const uint m0    = sg_m << 4u;     // 0 or 16
    const uint n0_sg = sg_n << 5u;     // 0 or 32

    simdgroup_matrix<float, 8, 8> acc_g[2][4];
    simdgroup_matrix<float, 8, 8> acc_u[2][4];
    #pragma unroll
    for (uint mi = 0u; mi < 2u; ++mi) {
        #pragma unroll
        for (uint ni = 0u; ni < 4u; ++ni) {
            acc_g[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_u[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint g = 0u; g < G; ++g) {
        const ulong k_off = ulong(g << 5u);

        // Load X tile (32 x 32 bfloat -> half)
        *(threadgroup half4*)(&smem.k.x[x_row0 * 32u + x_col4]) = (x_row0 < nr)
            ? half4(*(device const bfloat4*)(X_bf16 + ulong(src0) * ulong(K) + k_off + ulong(x_col4)))
            : half4(0.0h);
        *(threadgroup half4*)(&smem.k.x[x_row1 * 32u + x_col4]) = (x_row1 < nr)
            ? half4(*(device const bfloat4*)(X_bf16 + ulong(src1) * ulong(K) + k_off + ulong(x_col4)))
            : half4(0.0h);

        // Load & dequant W1 + W3 tiles (32 x 64 each, biased by 16.0x to preserve exact FP16 normal range)
        if (w_live) {
            const float sc   = sioq_m3_scale_cached(ue_words, ue_sb, ue_exc, sc_base + g, raw_ue, f0, f1, f2, my_widx, my_word);
            const float sc_x = sc * (16384.0f * 16.0f);
            const ulong w_at = rm_fp4 ? (w_rm_base + ulong(g) * 16ul) : (w_bk_base + ulong(g) * 512ul);
            const uint4 q    = *(device const uint4*)(W_bank + w_at);
            sioq_m3_fp4_word_to_tg_col(q.x, sc_x, w_dst, 0u);
            sioq_m3_fp4_word_to_tg_col(q.y, sc_x, w_dst, 8u);
            sioq_m3_fp4_word_to_tg_col(q.z, sc_x, w_dst, 16u);
            sioq_m3_fp4_word_to_tg_col(q.w, sc_x, w_dst, 24u);
        } else {
            #pragma unroll
            for (uint k = 0u; k < 32u; ++k) w_dst[k * 64u] = half(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_matrix<half, 8, 8> A0, A1;
            simdgroup_load(A0, &smem.k.x[(m0 + 0u) * 32u + ks], 32u, ulong2(0, 0), false);
            simdgroup_load(A1, &smem.k.x[(m0 + 8u) * 32u + ks], 32u, ulong2(0, 0), false);

            #pragma unroll
            for (uint ni = 0u; ni < 4u; ++ni) {
                simdgroup_matrix<half, 8, 8> B1, B3;
                simdgroup_load(B1, &smem.k.w1[ks * 64u + n0_sg + ni * 8u], 64u, ulong2(0, 0), false);
                simdgroup_load(B3, &smem.k.w3[ks * 64u + n0_sg + ni * 8u], 64u, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(acc_g[0][ni], A0, B1, acc_g[0][ni]);
                simdgroup_multiply_accumulate(acc_g[1][ni], A1, B1, acc_g[1][ni]);
                simdgroup_multiply_accumulate(acc_u[0][ni], A0, B3, acc_u[0][ni]);
                simdgroup_multiply_accumulate(acc_u[1][ni], A1, B3, acc_u[1][ni]);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store FP32 accumulators to shared union & run fused clamped SwiGLU epilogue
    #pragma unroll
    for (uint mi = 0u; mi < 2u; ++mi) {
        #pragma unroll
        for (uint ni = 0u; ni < 4u; ++ni) {
            simdgroup_store(acc_g[mi][ni], &smem.out.g[(m0 + mi * 8u) * 64u + n0_sg + ni * 8u], 64u, ulong2(0, 0), false);
            simdgroup_store(acc_u[mi][ni], &smem.out.u[(m0 + mi * 8u) * 64u + n0_sg + ni * 8u], 64u, ulong2(0, 0), false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = t; idx < 32u * 64u; idx += 128u) {
        const uint r   = idx >> 6u;
        const uint col = idx & 63u;
        if (r < nr && (n_base + col) < a.N) {
            float gv = smem.out.g[idx] * 0.0625f;
            float uv = smem.out.u[idx] * 0.0625f;
            if (a.limit > 0.0f) {
                gv = min(gv, a.limit);
                uv = clamp(uv, -a.limit, a.limit);
            }
            act_out[ulong(first + r) * ulong(a.N) + ulong(n_base + col)] = half((gv / (1.0f + exp(-gv))) * uv);
        }
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void sioq_m3_mxfp4_pf_down_sgm32x64(
    device const half*            act_half    [[buffer(0)]],
    device const uchar*           W2_fp4      [[buffer(1)]],
    device const uint*            w2_ue_words [[buffer(2)]],
    device const uint*            w2_ue_sb    [[buffer(3)]],
    device const uchar*           w2_ue_exc   [[buffer(4)]],
    device const uint*            tiles_u32   [[buffer(5)]],
    device const uint*            nslots      [[buffer(6)]],
    device const uint*            pairs       [[buffer(7)]],
    device const float*           route_wts   [[buffer(8)]],
    device bfloat*                eout_bf16   [[buffer(9)]],
    constant SioqL0FusedDownArgs& a           [[buffer(10)]],
    uint2                         tg          [[threadgroup_position_in_grid]],
    uint                          t           [[thread_index_in_threadgroup]],
    uint                          sg          [[simdgroup_index_in_threadgroup]])
{
    (void)nslots;
    union SmemDown {
        struct {
            half x[32u * 32u];   // 2 KiB
            half w2[32u * 64u];  // 4 KiB ([K][N] row-major)
        } k;
        float y[32u * 64u];      // 8 KiB
    };
    threadgroup SmemDown smem; // 8 KiB total -> 4 TGs/core on M3!

    device const uint4* tiles = (device const uint4*)tiles_u32;
    if (tg.y >= tiles[0].x) return;
    const uint4 tile     = tiles[1u + tg.y];
    const uint expert_id = tile.x;
    const uint first     = tile.y;
    const uint nr        = tile.z;
    const uint n_base    = tg.x << 6u;
    if (n_base >= a.N || nr == 0u) return;

    const uint K = a.K;
    const uint G = K >> 5u;

    const uint x_row0 = t >> 3u;
    const uint x_row1 = x_row0 + 16u;
    const uint x_col4 = (t & 7u) << 2u;

    // 2 threads per W2 column: t in 0..63 handles k=0..15, t in 64..127 handles k=16..31
    const uint w_col   = t & 63u;
    const uint half_k  = t >> 6u; // 0 or 1
    const uint n_glob  = n_base + w_col;
    const bool w_live  = (n_glob < a.N);
    const bool raw_ue  = (a.flags2 & SIOQ_M3_FLAG_RAW_UE8M0) != 0u;
    const bool rm_fp4  = (a.flags2 & SIOQ_M3_FLAG_ROW_MAJOR_FP4) != 0u;

    device const uchar* W2_bank = W2_fp4 + ulong(expert_id) * ulong(a.stride2);
    threadgroup half*   w_dst   = smem.k.w2 + w_col;
    const ulong rowb            = ulong(K >> 1u);
    const ulong w_rm_base       = ulong(n_glob) * rowb + ulong(half_k) * 8ul;
    const ulong w_bk_base       = ulong(n_glob >> 5u) * ulong(G) * 512ul + ulong(n_glob & 31u) * 16ul + ulong(half_k) * 8ul;
    const uint  sc_base         = uint(ulong(expert_id) * ulong(a.N) * ulong(G) + ulong(n_glob) * ulong(G));

    uint my_widx = 0xFFFFFFFFu;
    uint my_word = 0u;

    const uint sg_m  = sg >> 1u;
    const uint sg_n  = sg & 1u;
    const uint m0    = sg_m << 4u;
    const uint n0_sg = sg_n << 5u;

    simdgroup_matrix<float, 8, 8> acc[2][4];
    #pragma unroll
    for (uint mi = 0u; mi < 2u; ++mi) {
        #pragma unroll
        for (uint ni = 0u; ni < 4u; ++ni) {
            acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint g = 0u; g < G; ++g) {
        const ulong k_off = ulong(g << 5u);

        *(threadgroup half4*)(&smem.k.x[x_row0 * 32u + x_col4]) = (x_row0 < nr)
            ? *(device const half4*)(act_half + ulong(first + x_row0) * ulong(K) + k_off + ulong(x_col4))
            : half4(0.0h);
        *(threadgroup half4*)(&smem.k.x[x_row1 * 32u + x_col4]) = (x_row1 < nr)
            ? *(device const half4*)(act_half + ulong(first + x_row1) * ulong(K) + k_off + ulong(x_col4))
            : half4(0.0h);

        if (w_live) {
            const float sc   = sioq_m3_scale_cached(w2_ue_words, w2_ue_sb, w2_ue_exc, sc_base + g, raw_ue, a.w2_f0, a.w2_f1, a.w2_f2, my_widx, my_word);
            const float sc_x = sc * (16384.0f * 16.0f);
            const ulong w_at = rm_fp4 ? (w_rm_base + ulong(g) * 16ul) : (w_bk_base + ulong(g) * 512ul);
            const uint2 q2   = *(device const uint2*)(W2_bank + w_at);
            sioq_m3_fp4_word_to_tg_col(q2.x, sc_x, w_dst, (half_k << 4u) + 0u);
            sioq_m3_fp4_word_to_tg_col(q2.y, sc_x, w_dst, (half_k << 4u) + 8u);
        } else {
            const uint kb = half_k << 4u;
            #pragma unroll
            for (uint k = 0u; k < 16u; ++k) w_dst[(kb + k) * 64u] = half(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_matrix<half, 8, 8> A0, A1;
            simdgroup_load(A0, &smem.k.x[(m0 + 0u) * 32u + ks], 32u, ulong2(0, 0), false);
            simdgroup_load(A1, &smem.k.x[(m0 + 8u) * 32u + ks], 32u, ulong2(0, 0), false);

            #pragma unroll
            for (uint ni = 0u; ni < 4u; ++ni) {
                simdgroup_matrix<half, 8, 8> B2;
                simdgroup_load(B2, &smem.k.w2[ks * 64u + n0_sg + ni * 8u], 64u, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(acc[0][ni], A0, B2, acc[0][ni]);
                simdgroup_multiply_accumulate(acc[1][ni], A1, B2, acc[1][ni]);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint mi = 0u; mi < 2u; ++mi) {
        #pragma unroll
        for (uint ni = 0u; ni < 4u; ++ni) {
            simdgroup_store(acc[mi][ni], &smem.y[(m0 + mi * 8u) * 64u + n0_sg + ni * 8u], 64u, ulong2(0, 0), false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = t; idx < 32u * 64u; idx += 128u) {
        const uint r   = idx >> 6u;
        const uint col = idx & 63u;
        if (r < nr && (n_base + col) < a.N) {
            const uint pos = first + r;
            const float wt = route_wts[pairs[pos]];
            eout_bf16[ulong(pos) * ulong(a.N) + ulong(n_base + col)] = bfloat(smem.y[idx] * 0.0625f * wt);
        }
    }
}

// ============================================================================
// 8-9. Zero-Copy Output Heads: INT8 (703 MiB) & FP4H (355 MiB) vec16
// ============================================================================

template <uint RP>
inline void sioq_m3_i8h_vec16_pass(
    device const bfloat*         X,
    device const uchar*          wp,
    device const half*           Sn_base,
    device float*                Y,
    device const float*          x_nrm,
    device const float*          err_v,
    device float*                lg_in,
    constant SioqL0Fp8Blk32Args& a,
    uint                         r0,
    uint                         rn,
    uint                         n,
    uint                         G,
    uint                         c)
{
    const ulong xrs = ulong(a.x_row_stride);
    const ulong yrs = ulong(a.y_row_stride);
    const uint nr = n & 31u;

    float acc[RP];
    #pragma unroll
    for (uint r = 0u; r < RP; ++r) acc[r] = 0.0f;

    if (c < G) {
        uint4 q0 = *(device const uint4*)(wp + ulong(c) * 32ul);
        uint4 q1 = *(device const uint4*)(wp + ulong(c) * 32ul + 16ul);
        for (uint g = c; g < G; g += 16u) {
            const uint gn = g + 16u;
            uint4 q0_nxt = uint4(0u), q1_nxt = uint4(0u);
            if (gn < G) {
                q0_nxt = *(device const uint4*)(wp + ulong(gn) * 32ul);
                q1_nxt = *(device const uint4*)(wp + ulong(gn) * 32ul + 16ul);
            }
            const float sc = float(Sn_base[ulong(g) * 32ul + ulong(nr)]);
            const float4 w0 = float4(as_type<char4>(q0.x));
            const float4 w1 = float4(as_type<char4>(q0.y));
            const float4 w2 = float4(as_type<char4>(q0.z));
            const float4 w3 = float4(as_type<char4>(q0.w));
            const float4 w4 = float4(as_type<char4>(q1.x));
            const float4 w5 = float4(as_type<char4>(q1.y));
            const float4 w6 = float4(as_type<char4>(q1.z));
            const float4 w7 = float4(as_type<char4>(q1.w));
            const ulong k_off = ulong(g << 5u);
            #pragma unroll
            for (uint r = 0u; r < RP; ++r) {
                const uint row = min(r0 + r, a.R - 1u);
                device const bfloat4* x = (device const bfloat4*)(X + ulong(row) * xrs + k_off);
                float p = 0.0f;
                const float4 x0 = float4(x[0]); p = fma(x0.x, w0.x, fma(x0.y, w0.y, fma(x0.z, w0.z, fma(x0.w, w0.w, p))));
                const float4 x1 = float4(x[1]); p = fma(x1.x, w1.x, fma(x1.y, w1.y, fma(x1.z, w1.z, fma(x1.w, w1.w, p))));
                const float4 x2 = float4(x[2]); p = fma(x2.x, w2.x, fma(x2.y, w2.y, fma(x2.z, w2.z, fma(x2.w, w2.w, p))));
                const float4 x3 = float4(x[3]); p = fma(x3.x, w3.x, fma(x3.y, w3.y, fma(x3.z, w3.z, fma(x3.w, w3.w, p))));
                const float4 x4 = float4(x[4]); p = fma(x4.x, w4.x, fma(x4.y, w4.y, fma(x4.z, w4.z, fma(x4.w, w4.w, p))));
                const float4 x5 = float4(x[5]); p = fma(x5.x, w5.x, fma(x5.y, w5.y, fma(x5.z, w5.z, fma(x5.w, w5.w, p))));
                const float4 x6 = float4(x[6]); p = fma(x6.x, w6.x, fma(x6.y, w6.y, fma(x6.z, w6.z, fma(x6.w, w6.w, p))));
                const float4 x7 = float4(x[7]); p = fma(x7.x, w7.x, fma(x7.y, w7.y, fma(x7.z, w7.z, fma(x7.w, w7.w, p))));
                acc[r] = fma(p, sc, acc[r]);
            }
            q0 = q0_nxt;
            q1 = q1_nxt;
        }
    }

    const bool cert_mode = (a.pad0 & 1u) != 0u;
    const bool scatter   = (a.pad0 & 2u) != 0u;
    const float ev = cert_mode ? err_v[n] : 0.0f;

    #pragma unroll
    for (uint r = 0u; r < RP; ++r) {
        const float v = sioq_m3_xtree16(acc[r]);
        if (c == 0u && r < rn) {
            const uint row = r0 + r;
            const ulong out_at = ulong(row) * yrs + ulong(n);
            Y[out_at] = cert_mode ? (v + x_nrm[row] * ev) : v;
            if (scatter) lg_in[out_at] = -INFINITY;
        }
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void sioq_m3_i8h_vec16_dec_f32(
    device const bfloat*         X     [[buffer(0)]],
    device const uchar*          W_i8  [[buffer(1)]],
    device const half*           S_f16 [[buffer(2)]],
    device float*                Y     [[buffer(3)]],
    constant SioqL0Fp8Blk32Args& a     [[buffer(4)]],
    device const float*          x_nrm [[buffer(5)]],
    device const float*          err_v [[buffer(6)]],
    device float*                lg_in [[buffer(7)]],
    uint                         tg_x  [[threadgroup_position_in_grid]],
    uint                         sg    [[simdgroup_index_in_threadgroup]],
    uint                         lane  [[thread_index_in_simdgroup]])
{
    const uint n = (tg_x << 3u) + (sg << 1u) + (lane >> 4u);
    if (n >= a.N || a.R == 0u) return;
    const uint c = lane & 15u;
    const uint G = a.K >> 5u;

    device const uchar* wp = W_i8 + ulong(n) * ulong(a.K);
    device const half* Sn_base = S_f16 + ulong(n >> 5u) * ulong(G) * 32ul;

    for (uint r0 = 0u, rp = 0u; r0 < a.R; r0 += rp) {
        const uint rem = a.R - r0;
        if (rem == 1u) {
            rp = 1u;
            sioq_m3_i8h_vec16_pass<1u>(X, wp, Sn_base, Y, x_nrm, err_v, lg_in, a, r0, 1u, n, G, c);
        } else if (rem == 2u) {
            rp = 2u;
            sioq_m3_i8h_vec16_pass<2u>(X, wp, Sn_base, Y, x_nrm, err_v, lg_in, a, r0, 2u, n, G, c);
        } else if (rem <= 4u) {
            rp = 4u;
            sioq_m3_i8h_vec16_pass<4u>(X, wp, Sn_base, Y, x_nrm, err_v, lg_in, a, r0, rem, n, G, c);
        } else {
            rp = 8u;
            sioq_m3_i8h_vec16_pass<8u>(X, wp, Sn_base, Y, x_nrm, err_v, lg_in, a, r0, min(8u, rem), n, G, c);
        }
    }
}

template <uint RP>
inline void sioq_m3_fp4h_vec16_pass(
    device const bfloat*         X,
    device const uchar*          wp,
    device const half*           Sn_base,
    device float*                Y,
    device const float*          x_nrm,
    device const float*          err_v,
    device float*                lg_in,
    constant SioqL0Fp8Blk32Args& a,
    uint                         r0,
    uint                         rn,
    uint                         n,
    uint                         G,
    uint                         c)
{
    const ulong xrs = ulong(a.x_row_stride);
    const ulong yrs = ulong(a.y_row_stride);
    const uint nr = n & 31u;

    float acc[RP];
    #pragma unroll
    for (uint r = 0u; r < RP; ++r) acc[r] = 0.0f;

    if (c < G) {
        uint4 q = *(device const uint4*)(wp + ulong(c) * 16ul);
        for (uint g = c; g < G; g += 16u) {
            const uint gn = g + 16u;
            const uint4 q_nxt = (gn < G) ? *(device const uint4*)(wp + ulong(gn) * 16ul) : uint4(0u);
            const float sc = float(Sn_base[ulong(g) * 32ul + ulong(nr)]) * 16384.0f;
            float p[RP];
            #pragma unroll
            for (uint r = 0u; r < RP; ++r) p[r] = 0.0f;
            #pragma unroll
            for (uint w_i = 0u; w_i < 4u; ++w_i) {
                const uint u = (w_i == 0u) ? q.x : (w_i == 1u) ? q.y : (w_i == 2u) ? q.z : q.w;
                float w[8];
                sioq_m3_fp4_word_scaled(u, w);
                const ulong k_off = ulong(g << 5u) + ulong(w_i << 3u);
                #pragma unroll
                for (uint r = 0u; r < RP; ++r) {
                    const uint row = min(r0 + r, a.R - 1u);
                    device const bfloat4* x = (device const bfloat4*)(X + ulong(row) * xrs + k_off);
                    const float4 xa = float4(x[0]);
                    const float4 xb = float4(x[1]);
                    p[r] = fma(xa.x, w[0], p[r]);
                    p[r] = fma(xa.y, w[1], p[r]);
                    p[r] = fma(xa.z, w[2], p[r]);
                    p[r] = fma(xa.w, w[3], p[r]);
                    p[r] = fma(xb.x, w[4], p[r]);
                    p[r] = fma(xb.y, w[5], p[r]);
                    p[r] = fma(xb.z, w[6], p[r]);
                    p[r] = fma(xb.w, w[7], p[r]);
                }
            }
            #pragma unroll
            for (uint r = 0u; r < RP; ++r) acc[r] = fma(p[r], sc, acc[r]);
            q = q_nxt;
        }
    }

    const bool cert_mode = (a.pad0 & 1u) != 0u;
    const bool scatter   = (a.pad0 & 2u) != 0u;
    const float ev = cert_mode ? err_v[n] : 0.0f;

    #pragma unroll
    for (uint r = 0u; r < RP; ++r) {
        const float v = sioq_m3_xtree16(acc[r]);
        if (c == 0u && r < rn) {
            const uint row = r0 + r;
            const ulong out_at = ulong(row) * yrs + ulong(n);
            Y[out_at] = cert_mode ? (v + x_nrm[row] * ev) : v;
            if (scatter) lg_in[out_at] = -INFINITY;
        }
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void sioq_m3_fp4h_vec16_dec_f32(
    device const bfloat*         X     [[buffer(0)]],
    device const uchar*          W_fp4 [[buffer(1)]],
    device const half*           S_f16 [[buffer(2)]],
    device float*                Y     [[buffer(3)]],
    constant SioqL0Fp8Blk32Args& a     [[buffer(4)]],
    device const float*          x_nrm [[buffer(5)]],
    device const float*          err_v [[buffer(6)]],
    device float*                lg_in [[buffer(7)]],
    uint                         tg_x  [[threadgroup_position_in_grid]],
    uint                         sg    [[simdgroup_index_in_threadgroup]],
    uint                         lane  [[thread_index_in_simdgroup]])
{
    const uint n = (tg_x << 3u) + (sg << 1u) + (lane >> 4u);
    if (n >= a.N || a.R == 0u) return;
    const uint c = lane & 15u;
    const uint G = a.K >> 5u;

    device const uchar* wp = W_fp4 + ulong(n) * ulong(a.K >> 1u);
    device const half* Sn_base = S_f16 + ulong(n >> 5u) * ulong(G) * 32ul;

    for (uint r0 = 0u, rp = 0u; r0 < a.R; r0 += rp) {
        const uint rem = a.R - r0;
        if (rem == 1u) {
            rp = 1u;
            sioq_m3_fp4h_vec16_pass<1u>(X, wp, Sn_base, Y, x_nrm, err_v, lg_in, a, r0, 1u, n, G, c);
        } else if (rem == 2u) {
            rp = 2u;
            sioq_m3_fp4h_vec16_pass<2u>(X, wp, Sn_base, Y, x_nrm, err_v, lg_in, a, r0, 2u, n, G, c);
        } else if (rem <= 4u) {
            rp = 4u;
            sioq_m3_fp4h_vec16_pass<4u>(X, wp, Sn_base, Y, x_nrm, err_v, lg_in, a, r0, rem, n, G, c);
        } else {
            rp = 8u;
            sioq_m3_fp4h_vec16_pass<8u>(X, wp, Sn_base, Y, x_nrm, err_v, lg_in, a, r0, min(8u, rem), n, G, c);
        }
    }
}

// ============================================================================
// 10-11. Direct-UMA Top-K Candidate Extractor & Router Histogram Accumulator
// ============================================================================

inline uint sioq_m3_topk_float_to_mono(float v) {
    const uint b = as_type<uint>(v + 0.0f);
    return ((b & 0x80000000u) == 0u) ? (b | 0x80000000u) : ~b;
}

inline bool sioq_m3_topk_finite(float v) {
    return (as_type<uint>(v) & 0x7f800000u) != 0x7f800000u;
}

[[kernel, max_total_threads_per_threadgroup(1024)]]
void sioq_m3_topk_cand_extract(
    device const float*       LOGITS   [[buffer(0)]],
    device uint*              OUT_CNT  [[buffer(1)]],
    device float*             OUT_VALS [[buffer(2)]],
    device uint*              OUT_IDS  [[buffer(3)]],
    constant SioqTopkCandArgs& a       [[buffer(4)]],
    uint                      row      [[threadgroup_position_in_grid]],
    uint                      tid      [[thread_index_in_threadgroup]],
    uint                      lane     [[thread_index_in_simdgroup]],
    uint                      simd     [[simdgroup_index_in_threadgroup]])
{
    threadgroup atomic_uint hist[2048];
    threadgroup uint sg_sum[32];
    threadgroup float cand_v[256];
    threadgroup uint cand_i[256];
    threadgroup float out_v[72];
    threadgroup uint out_i[72];
    threadgroup atomic_uint bad_f;
    threadgroup atomic_uint cnt_f;
    threadgroup uint cut1, above1, cut2, use_l2, bail;

    const uint K = min(max(a.k_want, 1u), 72u);
    const uint V = a.vocab;
    device const float* x = LOGITS + ulong(row) * ulong(V);

    if (K == 1u) {
        threadgroup float pv[32];
        threadgroup uint  pi[32];
        threadgroup uint  pb[32];
        float bv = -INFINITY;
        uint bi = 0xFFFFFFFFu;
        uint bad = 0u;
        const uint V4 = V & ~3u;
        for (uint i = tid * 4u; i < V4; i += 4096u) {
            const float4 q = *(device const float4*)(x + i);
            const float vals[4] = {q.x, q.y, q.z, q.w};
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const float v = vals[j];
                if (!sioq_m3_topk_finite(v)) {
                    bad = 1u;
                } else if (v > bv || (v == bv && (i + j) < bi)) {
                    bv = v; bi = i + j;
                }
            }
        }
        for (uint i = V4 + tid; i < V; i += 1024u) {
            const float v = x[i];
            if (!sioq_m3_topk_finite(v)) bad = 1u;
            else if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
        }
        for (ushort off = 16u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_down(bv, off);
            const uint  oi = simd_shuffle_down(bi, off);
            bad |= simd_shuffle_down(bad, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) { pv[simd] = bv; pi[simd] = bi; pb[simd] = bad; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0u) {
            bv = pv[lane]; bi = pi[lane]; bad = pb[lane];
            for (ushort off = 16u; off > 0u; off >>= 1u) {
                const float ov = simd_shuffle_down(bv, off);
                const uint  oi = simd_shuffle_down(bi, off);
                bad |= simd_shuffle_down(bad, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0u) {
                if (bad != 0u || bi == 0xFFFFFFFFu) {
                    OUT_CNT[row] = 0u;
                } else {
                    OUT_VALS[ulong(row) * ulong(a.k_stride)] = bv;
                    OUT_IDS[ulong(row) * ulong(a.k_stride)] = bi;
                    OUT_CNT[row] = 1u;
                }
            }
        }
        return;
    }

    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&hist[tid + 1024u], 0u, memory_order_relaxed);
    if (tid == 0u) {
        atomic_store_explicit(&bad_f, 0u, memory_order_relaxed);
        atomic_store_explicit(&cnt_f, 0u, memory_order_relaxed);
        cut2 = 0u;
        use_l2 = 0u;
        bail = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint V4 = V & ~3u;
    for (uint i = tid * 4u; i < V4; i += 4096u) {
        const float4 q = *(device const float4*)(x + i);
        const float vals[4] = {q.x, q.y, q.z, q.w};
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            if (!sioq_m3_topk_finite(vals[j])) {
                atomic_store_explicit(&bad_f, 1u, memory_order_relaxed);
            } else {
                atomic_fetch_add_explicit(&hist[sioq_m3_topk_float_to_mono(vals[j]) >> 21u], 1u, memory_order_relaxed);
            }
        }
    }
    for (uint i = V4 + tid; i < V; i += 1024u) {
        const float v = x[i];
        if (!sioq_m3_topk_finite(v)) atomic_store_explicit(&bad_f, 1u, memory_order_relaxed);
        else atomic_fetch_add_explicit(&hist[sioq_m3_topk_float_to_mono(v) >> 21u], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (atomic_load_explicit(&bad_f, memory_order_relaxed) != 0u) {
        if (tid == 0u) OUT_CNT[row] = 0u;
        return;
    }

    const uint bin_base = (31u - simd) * 64u + lane * 2u;
    const uint ssum = simd_sum(atomic_load_explicit(&hist[bin_base], memory_order_relaxed) +
                               atomic_load_explicit(&hist[bin_base + 1u], memory_order_relaxed));
    if (lane == 0u) sg_sum[simd] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint acc = 0u;
        uint chosen_sg = 31u;
        for (uint s = 0u; s < 32u; ++s) {
            if (acc + sg_sum[s] >= K) { chosen_sg = s; break; }
            acc += sg_sum[s];
        }
        const uint hi_bin = (31u - chosen_sg) * 64u + 63u;
        const uint lo_bin = (31u - chosen_sg) * 64u;
        uint cb = lo_bin, ceq = 0u;
        for (int b = int(hi_bin); b >= int(lo_bin); --b) {
            const uint c = atomic_load_explicit(&hist[uint(b)], memory_order_relaxed);
            if (acc + c >= K) { cb = uint(b); ceq = c; break; }
            acc += c;
        }
        cut1 = cb; above1 = acc;
        if (acc + ceq > 256u) use_l2 = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (use_l2 != 0u) {
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&hist[tid + 1024u], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint c1 = cut1;
        for (uint i = tid; i < V; i += 1024u) {
            const uint m = sioq_m3_topk_float_to_mono(x[i]);
            if ((m >> 21u) == c1) {
                atomic_fetch_add_explicit(&hist[(m >> 10u) & 2047u], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint ssumb = simd_sum(atomic_load_explicit(&hist[bin_base], memory_order_relaxed) +
                                    atomic_load_explicit(&hist[bin_base + 1u], memory_order_relaxed));
        if (lane == 0u) sg_sum[simd] = ssumb;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint acc = above1;
            uint chosen_sg = 31u;
            for (uint s = 0u; s < 32u; ++s) {
                if (acc + sg_sum[s] >= K) { chosen_sg = s; break; }
                acc += sg_sum[s];
            }
            const uint hi_bin = (31u - chosen_sg) * 64u + 63u;
            const uint lo_bin = (31u - chosen_sg) * 64u;
            uint cb = lo_bin, ceq = 0u;
            for (int b = int(hi_bin); b >= int(lo_bin); --b) {
                const uint c = atomic_load_explicit(&hist[uint(b)], memory_order_relaxed);
                if (acc + c >= K) { cb = uint(b); ceq = c; break; }
                acc += c;
            }
            cut2 = cb;
            if (acc + ceq > 256u) bail = 1u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (bail != 0u) {
            if (tid == 0u) OUT_CNT[row] = 0u;
            return;
        }
    }

    const uint c1 = cut1, c2 = cut2;
    const bool l2 = (use_l2 != 0u);
    for (uint i = tid * 4u; i < V4; i += 4096u) {
        const float4 q = *(device const float4*)(x + i);
        const float vals[4] = {q.x, q.y, q.z, q.w};
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint m = sioq_m3_topk_float_to_mono(vals[j]);
            const uint b1 = m >> 21u;
            const bool take = l2 ? (b1 > c1 || (b1 == c1 && ((m >> 10u) & 2047u) >= c2)) : (b1 >= c1);
            if (take) {
                const uint pos = atomic_fetch_add_explicit(&cnt_f, 1u, memory_order_relaxed);
                if (pos < 256u) { cand_v[pos] = vals[j]; cand_i[pos] = i + j; }
            }
        }
    }
    for (uint i = V4 + tid; i < V; i += 1024u) {
        const float v = x[i];
        const uint m = sioq_m3_topk_float_to_mono(v);
        const uint b1 = m >> 21u;
        const bool take = l2 ? (b1 > c1 || (b1 == c1 && ((m >> 10u) & 2047u) >= c2)) : (b1 >= c1);
        if (take) {
            const uint pos = atomic_fetch_add_explicit(&cnt_f, 1u, memory_order_relaxed);
            if (pos < 256u) { cand_v[pos] = v; cand_i[pos] = i; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint N = atomic_load_explicit(&cnt_f, memory_order_relaxed);
    if (N > 256u || N < K) {
        if (tid == 0u) OUT_CNT[row] = 0u;
        return;
    }

    if (tid < N) {
        const float mv = cand_v[tid];
        const uint  mi = cand_i[tid];
        const uint  mm = sioq_m3_topk_float_to_mono(mv);
        uint rank = 0u;
        for (uint j = 0u; j < N; ++j) {
            const uint om = sioq_m3_topk_float_to_mono(cand_v[j]);
            if (om > mm || (om == mm && cand_i[j] < mi)) rank++;
        }
        if (rank < K) { out_v[rank] = mv; out_i[rank] = mi; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < K) {
        OUT_VALS[ulong(row) * ulong(a.k_stride) + ulong(tid)] = out_v[tid];
        OUT_IDS[ulong(row) * ulong(a.k_stride) + ulong(tid)] = out_i[tid];
    }
    if (tid == 0u) OUT_CNT[row] = K;
}

[[kernel, max_total_threads_per_threadgroup(32)]]
void sioq_m3_route_hist_accum(
    device const uint*  slots  [[buffer(0)]],
    device const uint*  nslots [[buffer(1)]],
    device atomic_uint* hist   [[buffer(2)]],
    constant uint&      base   [[buffer(3)]],
    uint                tid    [[thread_index_in_simdgroup]])
{
    const uint ns = nslots[0];
    for (uint s = tid; s < ns; s += 32u) {
        const uint e   = slots[3u * s + 0u];
        const uint cnt = slots[3u * s + 2u];
        if (e < 384u) atomic_fetch_add_explicit(hist + base + e, cnt, memory_order_relaxed);
    }
}

// ============================================================================
// 12. Fused Wave-3 Decode Down + Shared[1] FP8 + Combpost + HC_Post
//     Single-launch R==1 and R=1..6 (+ optional next_pre -> HN_OUT)
//     Zero s.eout / s.sout HBM round-trips, -40 barriers/step, 0-ULP vs unfused!
// ============================================================================

struct SioqL0FusedDownCombArgs {
    uint  K;
    uint  N;
    uint  stride2;
    uint  flags2;
    float w2_f0;
    float w2_f1;
    float w2_f2;
    uint  topk;
    uint  per_group;
    uint  groups;
    uint  has_shared;
    uint  pad0;
};

struct SioqL0FusedDownCombR6Args {
    uint  K;
    uint  N;
    uint  stride2;
    uint  flags2;
    float w2_f0;
    float w2_f1;
    float w2_f2;
    uint  rows;
    uint  topk;
    uint  per_group;
    uint  groups;
    uint  has_shared;
    uint  has_next_pre;
    uint  pad0;
};

inline float sioq_m3_fp8_e4m3_exact_dot32(
    device const bfloat* x_bf16,
    uint4                r0,
    uint4                r1,
    uint                 sc_code,
    uint                 g)
{
    const uint4 m0 = (r0 & 0x7F7F7F7Fu) + 0x01010101u;
    const uint4 m1 = (r1 & 0x7F7F7F7Fu) + 0x01010101u;
    const bool fast = (sc_code >= 24u) && (sc_code <= 247u) && !any(((m0 | m1) & 0x80808080u) != 0u);
    float acc = 0.0f;
    if (fast) {
        const float x256 = sioq_m3_ue8m0_to_float(uchar(sc_code)) * 256.0f;
        const device uint2* X2 = (const device uint2*)x_bf16;
        #pragma unroll
        for (uint h = 0u; h < 2u; ++h) {
            const uint4 raw = (h == 0u) ? r0 : r1;
            #pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                const uint word = raw[q];
                const half2 ha = as_type<half2>(((word & 0x007F007Fu) << 7u) | ((word & 0x00800080u) << 8u));
                const uint word_hi = word >> 8u;
                const half2 hb = as_type<half2>(((word_hi & 0x007F007Fu) << 7u) | ((word_hi & 0x00800080u) << 8u));
                const uint2 xq = X2[ulong(g) * 8ul + ulong(h) * 4ul + ulong(q)];
                const float x0 = as_type<float>((xq.x & 0xFFFFu) << 16u);
                const float x1 = as_type<float>((xq.x >> 16u) << 16u);
                const float x2 = as_type<float>((xq.y & 0xFFFFu) << 16u);
                const float x3 = as_type<float>((xq.y >> 16u) << 16u);
                acc = fma(x0, float(ha.x), acc);
                acc = fma(x1, float(hb.x), acc);
                acc = fma(x2, float(ha.y), acc);
                acc = fma(x3, float(hb.y), acc);
            }
        }
        acc *= x256;
    } else {
        const float scale = (sc_code == 255u) ? NAN : sioq_m3_ue8m0_to_float(uchar(sc_code));
        #pragma unroll
        for (uint h = 0u; h < 2u; ++h) {
            const uint4 raw = (h == 0u) ? r0 : r1;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                #pragma unroll
                for (uint b = 0u; b < 4u; ++b) {
                    const uint code = (raw[j] >> (8u * b)) & 0xFFu;
                    const float mv = float(as_type<half>(ushort((code & 0x7Fu) << 7u))) * 256.0f;
                    const float sv = (code & 0x80u) ? -mv : mv;
                    const float wv = ((code & 0x7Fu) == 0x7Fu) ? NAN : (sv * scale);
                    const float xv = float(x_bf16[ulong(g) * 32ul + ulong(h) * 16ul + ulong(j) * 4ul + ulong(b)]);
                    acc = fma(xv, wv, acc);
                }
            }
        }
    }
    return acc;
}

#pragma clang fp contract(off)
inline void sioq_m3_hc_post_exact_row0(
    float                part0,
    bfloat               sh_bf16,
    device const bfloat* RES,
    device const float*  POST,
    device const float*  COMB,
    device bfloat*       Y_out,
    uint                 N,
    uint                 n)
{
    const bfloat bv = bfloat(part0 + float(sh_bf16));
    const float b = float(bv);
    const device bfloat* res = RES + ulong(n);
    const device float* cm = COMB;
    const float r3 = float(res[3u * ulong(N)]);
    for (uint k = 0u; k < 4u; ++k) {
        const float mm = ((cm[k] * float(res[0]) + cm[4u + k] * float(res[N])) +
                          cm[8u + k] * float(res[2u * ulong(N)])) + cm[12u + k] * r3;
        Y_out[ulong(k) * ulong(N) + ulong(n)] = bfloat(POST[k] * b + mm);
    }
}

inline void sioq_m3_hc_post_exact_row_r(
    uint                 r,
    float                part0,
    bfloat               sh_bf16,
    device const bfloat* RES,
    device const float*  POST,
    device const float*  COMB,
    device bfloat*       Y_out,
    device const float*  NEXT_PRE,
    device bfloat*       HN_OUT,
    uint                 has_next_pre,
    uint                 N,
    uint                 n)
{
    const bfloat bv = bfloat(part0 + float(sh_bf16));
    const float b = float(bv);
    const ulong r4 = ulong(r) * 4ul * ulong(N);
    const device bfloat* res = RES + r4 + ulong(n);
    const device float* cm = COMB + ulong(r) * 16ul;
    const device float* po = POST + ulong(r) * 4ul;
    const float r0 = float(res[0]);
    const float r1 = float(res[N]);
    const float r2 = float(res[2ul * ulong(N)]);
    const float r3 = float(res[3ul * ulong(N)]);
    bfloat yv[4];
    #pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        const float mm = ((cm[k] * r0 + cm[4u + k] * r1) + cm[8u + k] * r2) + cm[12u + k] * r3;
        yv[k] = bfloat(po[k] * b + mm);
        Y_out[r4 + ulong(k) * ulong(N) + ulong(n)] = yv[k];
    }
    if (has_next_pre != 0u) {
        const device float* pr = NEXT_PRE + ulong(r) * 4ul;
        const float hv = ((pr[0] * float(yv[0]) + pr[1] * float(yv[1])) + pr[2] * float(yv[2])) + pr[3] * float(yv[3]);
        HN_OUT[ulong(r) * ulong(N) + ulong(n)] = bfloat(hv);
    }
}
#pragma clang fp contract(on)

[[kernel, max_total_threads_per_threadgroup(128)]]
void sioq_m3_mxfp4_dec_down_shared_combpost_vec16(
    device const half*                act_half    [[buffer(0)]],
    device const uchar*               W2_fp4      [[buffer(1)]],
    device const uint*                w2_ue_words [[buffer(2)]],
    device const uint*                w2_ue_sb    [[buffer(3)]],
    device const uchar*               w2_ue_exc   [[buffer(4)]],
    device const uint*                ids         [[buffer(5)]],
    device const uint*                where       [[buffer(6)]],
    device const float*               route_wts   [[buffer(7)]],
    device const bfloat*              sh_act      [[buffer(8)]],
    device const uchar*               sh_W        [[buffer(9)]],
    device const uchar*               sh_S        [[buffer(10)]],
    device const bfloat*              RES         [[buffer(11)]],
    device const float*               POST        [[buffer(12)]],
    device const float*               COMB        [[buffer(13)]],
    device bfloat*                    Y_out       [[buffer(14)]],
    constant SioqL0FusedDownCombArgs& a           [[buffer(15)]],
    uint                              tg_x        [[threadgroup_position_in_grid]],
    uint                              sg          [[simdgroup_index_in_threadgroup]],
    uint                              lane        [[thread_index_in_simdgroup]])
{
    const uint n = (tg_x << 3u) + (sg << 1u) + (lane >> 4u);
    if (n >= a.N) return;
    const uint c = lane & 15u;
    const uint half_base = lane & 16u;
    const uint K = a.K;
    const uint G = K >> 5u;

    bfloat sh_bf16 = bfloat(0.0f);
    if (a.has_shared != 0u) {
        const uint n_tiles = (G + 7u) >> 3u;
        device const uchar* wp_sh = sh_W + ulong(n) * ulong(K);
        device const uchar* sp_sh = sh_S + ulong(n >> 5u) * ulong(G);
        float my_tile_root = 0.0f;
        for (uint t_pair = 0u; t_pair < n_tiles; t_pair += 2u) {
            const uint tile = t_pair + (c >> 3u);
            const uint g = (tile << 3u) + (c & 7u);
            float gacc = 0.0f;
            if (g < G) {
                const uint4 r0 = *(device const uint4*)(wp_sh + ulong(g) * 32ul);
                const uint4 r1 = *(device const uint4*)(wp_sh + ulong(g) * 32ul + 16ul);
                gacc = sioq_m3_fp8_e4m3_exact_dot32(sh_act, r0, r1, uint(sp_sh[g]), g);
            }
            gacc += simd_shuffle_xor(gacc, 1u);
            gacc += simd_shuffle_xor(gacc, 2u);
            gacc += simd_shuffle_xor(gacc, 4u);
            const float r_even = simd_shuffle(gacc, ushort(half_base | 0u));
            const float r_odd  = simd_shuffle(gacc, ushort(half_base | 8u));
            if (c == t_pair) my_tile_root = r_even;
            if (c == t_pair + 1u) my_tile_root = r_odd;
        }
        sh_bf16 = bfloat(sioq_m3_xtree16(my_tile_root));
    }

    const bool raw2 = (a.flags2 & SIOQ_M3_FLAG_RAW_UE8M0) != 0u;
    const float w2_s0 = a.w2_f0 * 16384.0f, w2_s1 = a.w2_f1 * 16384.0f, w2_s2 = a.w2_f2 * 16384.0f;
    const ulong rowb = ulong(K >> 1u);

    float part[8];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) part[i] = 0.0f;

    for (uint k = 0u; k < a.topk; ++k) {
        const uint pos = where[k];
        if (pos == 0xFFFFFFFFu) continue;
        const uint eid = ids[k];
        device const uchar* wp2 = W2_fp4 + ulong(eid) * ulong(a.stride2) + ulong(n) * rowb;
        const uint sc_base = uint(ulong(eid) * ulong(a.N) * ulong(G) + ulong(n) * ulong(G));

        float acc = 0.0f;
        uint src1[1] = { pos };
        if (c < G) {
            uint4 q2 = *(device const uint4*)(wp2 + ulong(c) * 16ul);
            for (uint g = c; g < G; g += 16u) {
                const uint gn = g + 16u;
                const uint4 q2_nxt = (gn < G) ? *(device const uint4*)(wp2 + ulong(gn) * 16ul) : uint4(0u);
                const uint sidx = sc_base + g;
                const uchar r2 = raw2 ? w2_ue_exc[sidx] : 0u;
                const float sc2 = raw2
                    ? ((r2 >= 1u && r2 <= 240u) ? as_type<float>((uint(r2) + 14u) << 23u) : (sioq_m3_ue8m0_to_float(r2) * 16384.0f))
                    : sioq_m3_scale_from_word_x16384(w2_ue_words, w2_ue_sb, w2_ue_exc, sidx, w2_ue_words[sidx >> 4u], sidx & 15u, w2_s0, w2_s1, w2_s2);
                float p[1];
                sioq_m3_dec_down_rows_q<1u>(act_half, q2, src1, K, g, p);
                acc = fma(p[0], sc2, acc);
                q2 = q2_nxt;
            }
        }
        const float v = sioq_m3_xtree16(acc);
        if (c == 0u) {
            const bfloat out_bf = bfloat(v * route_wts[k]);
            const uint grp = eid / a.per_group;
            part[grp] = fma(1.0f, float(out_bf), part[grp]);
        }
    }

    if (c == 0u) {
        for (uint w = a.groups; w > 1u; w >>= 1u) {
            for (uint i = 0u; i < (w >> 1u); ++i) part[i] = part[2u * i] + part[2u * i + 1u];
        }
        sioq_m3_hc_post_exact_row0(part[0], sh_bf16, RES, POST, COMB, Y_out, a.N, n);
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void sioq_m3_mxfp4_dec_down_shared_combpost_r6_vec16(
    device const half*                  act_half    [[buffer(0)]],
    device const uchar*                 W2_fp4      [[buffer(1)]],
    device const uint*                  w2_ue_words [[buffer(2)]],
    device const uint*                  w2_ue_sb    [[buffer(3)]],
    device const uchar*                 w2_ue_exc   [[buffer(4)]],
    device const uint*                  slots       [[buffer(5)]],
    device const uint*                  nslots      [[buffer(6)]],
    device const uint*                  pairs       [[buffer(7)]],
    device const uint*                  ids         [[buffer(8)]],
    device const float*                 route_wts   [[buffer(9)]],
    device const bfloat*                sh_act      [[buffer(10)]],
    device const uchar*                 sh_W        [[buffer(11)]],
    device const uchar*                 sh_S        [[buffer(12)]],
    device const bfloat*                RES         [[buffer(13)]],
    device const float*                 POST        [[buffer(14)]],
    device const float*                 COMB        [[buffer(15)]],
    device bfloat*                      Y_out       [[buffer(16)]],
    device const float*                 NEXT_PRE    [[buffer(17)]],
    device bfloat*                      HN_OUT      [[buffer(18)]],
    constant SioqL0FusedDownCombR6Args& a           [[buffer(19)]],
    uint                                tg_x        [[threadgroup_position_in_grid]],
    uint                                sg          [[simdgroup_index_in_threadgroup]],
    uint                                lane        [[thread_index_in_simdgroup]])
{
    const uint col_in_tg = (sg << 1u) + (lane >> 4u);
    const uint n = (tg_x << 3u) + col_in_tg;
    if (n >= a.N) return;
    const uint c = lane & 15u;
    const uint half_base = lane & 16u;
    const uint K = a.K;
    const uint G = K >> 5u;
    const uint R = min(a.rows, 6u);
    const uint topk = min(a.topk, 8u);

    threadgroup bfloat tg_eout[8][6][8];
    if (c == 0u) {
        for (uint r = 0u; r < R; ++r) {
            for (uint k = 0u; k < topk; ++k) tg_eout[col_in_tg][r][k] = bfloat(0.0f);
        }
    }

    bfloat sh_bf[6];
    #pragma unroll
    for (uint r = 0u; r < 6u; ++r) sh_bf[r] = bfloat(0.0f);
    if (a.has_shared != 0u) {
        const uint n_tiles = (G + 7u) >> 3u;
        device const uchar* wp_sh = sh_W + ulong(n) * ulong(K);
        device const uchar* sp_sh = sh_S + ulong(n >> 5u) * ulong(G);
        float my_tile_root[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint t_pair = 0u; t_pair < n_tiles; t_pair += 2u) {
            const uint tile = t_pair + (c >> 3u);
            const uint g = (tile << 3u) + (c & 7u);
            uint4 r0 = uint4(0u), r1 = uint4(0u);
            uint spv = 0u;
            if (g < G) {
                r0 = *(device const uint4*)(wp_sh + ulong(g) * 32ul);
                r1 = *(device const uint4*)(wp_sh + ulong(g) * 32ul + 16ul);
                spv = uint(sp_sh[g]);
            }
            for (uint r = 0u; r < R; ++r) {
                float gacc = (g < G) ? sioq_m3_fp8_e4m3_exact_dot32(sh_act + ulong(r) * ulong(K), r0, r1, spv, g) : 0.0f;
                gacc += simd_shuffle_xor(gacc, 1u);
                gacc += simd_shuffle_xor(gacc, 2u);
                gacc += simd_shuffle_xor(gacc, 4u);
                const float r_even = simd_shuffle(gacc, ushort(half_base | 0u));
                const float r_odd  = simd_shuffle(gacc, ushort(half_base | 8u));
                if (c == t_pair) my_tile_root[r] = r_even;
                if (c == t_pair + 1u) my_tile_root[r] = r_odd;
            }
        }
        for (uint r = 0u; r < R; ++r) sh_bf[r] = bfloat(sioq_m3_xtree16(my_tile_root[r]));
    }

    const bool raw2 = (a.flags2 & SIOQ_M3_FLAG_RAW_UE8M0) != 0u;
    const float w2_s0 = a.w2_f0 * 16384.0f, w2_s1 = a.w2_f1 * 16384.0f, w2_s2 = a.w2_f2 * 16384.0f;
    const ulong rowb = ulong(K >> 1u);
    const uint ns = nslots[0];

    for (uint s = 0u; s < ns; ++s) {
        const uint eid   = slots[3u * s + 0u];
        const uint first = slots[3u * s + 1u];
        const uint cnt   = min(slots[3u * s + 2u], 6u);
        if (cnt == 0u) continue;
        device const uchar* wp2 = W2_fp4 + ulong(eid) * ulong(a.stride2) + ulong(n) * rowb;
        const uint sc_base = uint(ulong(eid) * ulong(a.N) * ulong(G) + ulong(n) * ulong(G));

        uint src[6];
        #pragma unroll
        for (uint j = 0u; j < 6u; ++j) src[j] = first + min(j, cnt - 1u);

        float acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (c < G) {
            uint4 q2 = *(device const uint4*)(wp2 + ulong(c) * 16ul);
            for (uint g = c; g < G; g += 16u) {
                const uint gn = g + 16u;
                const uint4 q2_nxt = (gn < G) ? *(device const uint4*)(wp2 + ulong(gn) * 16ul) : uint4(0u);
                const uint sidx = sc_base + g;
                const uchar r2 = raw2 ? w2_ue_exc[sidx] : 0u;
                const float sc2 = raw2
                    ? ((r2 >= 1u && r2 <= 240u) ? as_type<float>((uint(r2) + 14u) << 23u) : (sioq_m3_ue8m0_to_float(r2) * 16384.0f))
                    : sioq_m3_scale_from_word_x16384(w2_ue_words, w2_ue_sb, w2_ue_exc, sidx, w2_ue_words[sidx >> 4u], sidx & 15u, w2_s0, w2_s1, w2_s2);
                if (cnt == 1u) {
                    const uint s1[1] = {src[0]};
                    float p[1];
                    sioq_m3_dec_down_rows_q<1u>(act_half, q2, s1, K, g, p);
                    acc[0] = fma(p[0], sc2, acc[0]);
                } else if (cnt == 2u) {
                    const uint s2[2] = {src[0], src[1]};
                    float p[2];
                    sioq_m3_dec_down_rows_q<2u>(act_half, q2, s2, K, g, p);
                    acc[0] = fma(p[0], sc2, acc[0]);
                    acc[1] = fma(p[1], sc2, acc[1]);
                } else if (cnt <= 4u) {
                    const uint s4[4] = {src[0], src[1], src[2], src[3]};
                    float p[4];
                    sioq_m3_dec_down_rows_q<4u>(act_half, q2, s4, K, g, p);
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) acc[j] = fma(p[j], sc2, acc[j]);
                } else {
                    float p[6];
                    sioq_m3_dec_down_rows_q<6u>(act_half, q2, src, K, g, p);
                    #pragma unroll
                    for (uint j = 0u; j < 6u; ++j) acc[j] = fma(p[j], sc2, acc[j]);
                }
                q2 = q2_nxt;
            }
        }
        for (uint j = 0u; j < cnt; ++j) {
            const float v = sioq_m3_xtree16(acc[j]);
            if (c == 0u) {
                const uint pair = pairs[first + j];
                const uint row  = pair / a.topk;
                const uint ks   = pair - row * a.topk;
                tg_eout[col_in_tg][row][ks] = bfloat(v * route_wts[pair]);
            }
        }
    }

    if (c == 0u) {
        for (uint r = 0u; r < R; ++r) {
            float part[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (uint k = 0u; k < topk; ++k) {
                const uint eid = ids[r * a.topk + k];
                const uint grp = eid / a.per_group;
                part[grp] = fma(1.0f, float(tg_eout[col_in_tg][r][k]), part[grp]);
            }
            for (uint w = a.groups; w > 1u; w >>= 1u) {
                for (uint i = 0u; i < (w >> 1u); ++i) part[i] = part[2u * i] + part[2u * i + 1u];
            }
            sioq_m3_hc_post_exact_row_r(r, part[0], sh_bf[r], RES, POST, COMB, Y_out, NEXT_PRE, HN_OUT, a.has_next_pre, a.N, n);
        }
    }
}

// ============================================================================
// 13. SIOQ-256G Pure Metal 3.2 FWHT-128 & MoE Bridge Kernels
// ============================================================================

constant uint   SIOQ_M3_FLAG_OPEN_CHAIN       = (1u << 0u);
constant uint   SIOQ_M3_FLAG_STATE12          = (1u << 4u);
constant uint   SIOQ_M3_FLAG_DIRECT_ROWS      = (1u << 5u);
constant uint   SIOQ_M3_FLAG_CB_TFQ5_WEYL16   = (1u << 7u);

constant ushort SIOQ_M3_TIER_NATIVE_MXFP4     = 4u;
constant ushort SIOQ_M3_TIER_TRELLIS_RING128  = 6u;
constant ushort SIOQ_M3_TIER_TRELLIS_OPEN_SEG = 7u;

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

struct SioqMoeJob {
    uint expert_id;
    uint token_offset;
    uint token_count;
    uint m_tiles;
};

struct SioqGemmParams {
    uint  M;
    uint  N;
    uint  K;
    uint  R_tile;
    uint  row_offset;
    uint  rate_q4;
    uint  flags;
    uint  stride_expert;
    uint  num_jobs;
    float global_scale;
    uint  iters;
    uint  slice_bytes;
};

struct SioqRotBridgeArgs {
    uint  rows;
    uint  cols;
    uint  ldx;
    uint  ldo;
    ulong seed0;
    ulong seed1;
    ulong seed2;
    float lim;
    uint  flags;
};

struct SioqJobBridgeArgs {
    uint rows;
    uint cols;
    uint s0;
    uint s1;
    uint topk;
    uint experts;
    uint max_jobs;
    uint flags;
};

struct SioqMixedVec16Args {
    uint  K;
    uint  N;
    uint  num_jobs;
    float limit;
    uint  flags;
    uint  pad0;
};

inline float4 sioq_m3_simd_fwht128(float4 v, uint lane) {
    const float a0 = v.x + v.y;
    const float a1 = v.x - v.y;
    const float a2 = v.z + v.w;
    const float a3 = v.z - v.w;
    float4 x = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
    #pragma unroll
    for (uint mask = 1u; mask <= 16u; mask <<= 1u) {
        const float4 peer = simd_shuffle_xor(x, ushort(mask));
        x = ((lane & mask) == 0u) ? (x + peer) : (peer - x);
    }
    return x * 0.088388347648318443f;
}

inline ulong sioq_m3_splitmix64_word(ulong seed, ulong word_idx) {
    ulong z = seed + (word_idx + 1ul) * 0x9E3779B97F4A7C15ul;
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ul;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBul;
    return z ^ (z >> 31u);
}

inline float4 sioq_m3_sign_block_f4(ulong seed, uint blk, uint lane) {
    const ulong word_idx = (ulong(blk) << 1ul) + ulong(lane >> 4u);
    const ulong bits     = sioq_m3_splitmix64_word(seed, word_idx);
    const uint  shift    = (lane & 15u) << 2u;
    const uint  nib      = uint((bits >> shift) & 0xFul);
    return float4(
        ((nib & 1u) != 0u) ? 1.0f : -1.0f,
        ((nib & 2u) != 0u) ? 1.0f : -1.0f,
        ((nib & 4u) != 0u) ? 1.0f : -1.0f,
        ((nib & 8u) != 0u) ? 1.0f : -1.0f);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void sioq_m3_bf16_rot_to_half(
    device const bfloat*        in   [[buffer(0)]],
    device half*                out  [[buffer(1)]],
    constant SioqRotBridgeArgs& a    [[buffer(2)]],
    uint2                       tgid [[threadgroup_position_in_grid]],
    uint                        sgi  [[simdgroup_index_in_threadgroup]],
    uint                        lane [[thread_index_in_simdgroup]])
{
    const uint row   = tgid.y;
    const uint n_blk = (a.cols + 127u) >> 7u;
    const uint blk   = (tgid.x << 2u) + sgi;
    if (row >= a.rows || blk >= n_blk) return;

    const uint  col0     = (blk << 7u) + (lane << 2u);
    const ulong in_base  = ulong(row) * ulong(a.ldx) + ulong(col0);
    const ulong out_base = ulong(row) * ulong(a.ldo) + ulong(col0);

    float4 v = float4(0.0f);
    if (col0 + 3u < a.cols) {
        v = float4(float(in[in_base + 0ul]), float(in[in_base + 1ul]), float(in[in_base + 2ul]), float(in[in_base + 3ul]));
    } else {
        if (col0 + 0u < a.cols) v.x = float(in[in_base + 0ul]);
        if (col0 + 1u < a.cols) v.y = float(in[in_base + 1ul]);
        if (col0 + 2u < a.cols) v.z = float(in[in_base + 2ul]);
    }
    if ((a.flags & 1u) != 0u) {
        v = sioq_m3_simd_fwht128(v * sioq_m3_sign_block_f4(a.seed0, blk, lane), lane);
    }
    if (col0 + 3u < a.cols) {
        out[out_base + 0ul] = half(v.x);
        out[out_base + 1ul] = half(v.y);
        out[out_base + 2ul] = half(v.z);
        out[out_base + 3ul] = half(v.w);
    } else {
        if (col0 + 0u < a.cols) out[out_base + 0ul] = half(v.x);
        if (col0 + 1u < a.cols) out[out_base + 1ul] = half(v.y);
        if (col0 + 2u < a.cols) out[out_base + 2ul] = half(v.z);
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void sioq_m3_f32_unrot_to_bf16(
    device const float*         in   [[buffer(0)]],
    device bfloat*              out  [[buffer(1)]],
    constant SioqRotBridgeArgs& a    [[buffer(2)]],
    uint2                       tgid [[threadgroup_position_in_grid]],
    uint                        sgi  [[simdgroup_index_in_threadgroup]],
    uint                        lane [[thread_index_in_simdgroup]])
{
    const uint row   = tgid.y;
    const uint n_blk = (a.cols + 127u) >> 7u;
    const uint blk   = (tgid.x << 2u) + sgi;
    if (row >= a.rows || blk >= n_blk) return;

    const uint  col0     = (blk << 7u) + (lane << 2u);
    const ulong in_base  = ulong(row) * ulong(a.ldx) + ulong(col0);
    const ulong out_base = ulong(row) * ulong(a.ldo) + ulong(col0);

    float4 v = float4(0.0f);
    if (col0 + 3u < a.cols) {
        v = float4(in[in_base + 0ul], in[in_base + 1ul], in[in_base + 2ul], in[in_base + 3ul]);
    } else {
        if (col0 + 0u < a.cols) v.x = in[in_base + 0ul];
        if (col0 + 1u < a.cols) v.y = in[in_base + 1ul];
        if (col0 + 2u < a.cols) v.z = in[in_base + 2ul];
    }
    if ((a.flags & 1u) != 0u) {
        v = sioq_m3_simd_fwht128(v, lane) * sioq_m3_sign_block_f4(a.seed0, blk, lane);
    }
    if (col0 + 3u < a.cols) {
        out[out_base + 0ul] = bfloat(v.x);
        out[out_base + 1ul] = bfloat(v.y);
        out[out_base + 2ul] = bfloat(v.z);
        out[out_base + 3ul] = bfloat(v.w);
    } else {
        if (col0 + 0u < a.cols) out[out_base + 0ul] = bfloat(v.x);
        if (col0 + 1u < a.cols) out[out_base + 1ul] = bfloat(v.y);
        if (col0 + 2u < a.cols) out[out_base + 2ul] = bfloat(v.z);
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void sioq_m3_rot_swiglu_rot_half(
    device const float*         gate_in [[buffer(0)]],
    device const float*         up_in   [[buffer(1)]],
    device half*                act_out [[buffer(2)]],
    constant SioqRotBridgeArgs& a       [[buffer(3)]],
    uint2                       tgid    [[threadgroup_position_in_grid]],
    uint                        sgi     [[simdgroup_index_in_threadgroup]],
    uint                        lane    [[thread_index_in_simdgroup]])
{
    const uint row   = tgid.y;
    const uint n_blk = (a.cols + 127u) >> 7u;
    const uint blk   = (tgid.x << 2u) + sgi;
    if (row >= a.rows || blk >= n_blk) return;

    const uint  col0 = (blk << 7u) + (lane << 2u);
    const ulong base = ulong(row) * ulong(a.cols) + ulong(col0);

    float4 g = float4(0.0f);
    float4 u = float4(0.0f);
    if (col0 + 3u < a.cols) {
        g = float4(gate_in[base + 0ul], gate_in[base + 1ul], gate_in[base + 2ul], gate_in[base + 3ul]);
        u = float4(up_in[base + 0ul],   up_in[base + 1ul],   up_in[base + 2ul],   up_in[base + 3ul]);
    } else {
        if (col0 + 0u < a.cols) { g.x = gate_in[base + 0ul]; u.x = up_in[base + 0ul]; }
        if (col0 + 1u < a.cols) { g.y = gate_in[base + 1ul]; u.y = up_in[base + 1ul]; }
        if (col0 + 2u < a.cols) { g.z = gate_in[base + 2ul]; u.z = up_in[base + 2ul]; }
    }
    if ((a.flags & 1u) != 0u) g = sioq_m3_simd_fwht128(g, lane) * sioq_m3_sign_block_f4(a.seed0, blk, lane);
    if ((a.flags & 2u) != 0u) u = sioq_m3_simd_fwht128(u, lane) * sioq_m3_sign_block_f4(a.seed1, blk, lane);
    if (a.lim > 0.0f) {
        g = min(g, float4(a.lim));
        u = clamp(u, float4(-a.lim), float4(a.lim));
    }
    float4 act = (g / (float4(1.0f) + exp(-g))) * u;
    if ((a.flags & 4u) != 0u) act = sioq_m3_simd_fwht128(act * sioq_m3_sign_block_f4(a.seed2, blk, lane), lane);
    if (col0 + 3u < a.cols) {
        act_out[base + 0ul] = half(act.x);
        act_out[base + 1ul] = half(act.y);
        act_out[base + 2ul] = half(act.z);
        act_out[base + 3ul] = half(act.w);
    } else {
        if (col0 + 0u < a.cols) act_out[base + 0ul] = half(act.x);
        if (col0 + 1u < a.cols) act_out[base + 1ul] = half(act.y);
        if (col0 + 2u < a.cols) act_out[base + 2ul] = half(act.z);
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void sioq_m3_dsv41_plan_to_jobs(
    device const uint*          slots            [[buffer(0)]],
    device const uint*          nslots           [[buffer(1)]],
    device const uint*          pairs            [[buffer(2)]],
    device const float*         wts              [[buffer(3)]],
    device SioqMoeJob*          jobs             [[buffer(4)]],
    device uint*                grouped_rows     [[buffer(5)]],
    device float*               grouped_wts_ones [[buffer(6)]],
    device float*               grouped_wts_rt   [[buffer(7)]],
    constant SioqJobBridgeArgs& a                [[buffer(8)]],
    uint                        tid              [[thread_index_in_threadgroup]],
    uint                        nt               [[threads_per_threadgroup]])
{
    const uint ns = nslots[0];
    const uint total_slots = a.rows * a.topk;
    for (uint u = tid; u < a.max_jobs; u += nt) {
        if (u < ns) {
            const uint cnt = slots[3u * u + 2u];
            jobs[u].expert_id    = slots[3u * u + 0u];
            jobs[u].token_offset = slots[3u * u + 1u];
            jobs[u].token_count  = cnt;
            jobs[u].m_tiles      = (cnt + 15u) >> 4u;
        } else {
            jobs[u].expert_id    = 0u;
            jobs[u].token_offset = 0u;
            jobs[u].token_count  = 0u;
            jobs[u].m_tiles      = 0u;
        }
    }
    for (uint pos = tid; pos < total_slots; pos += nt) {
        const uint p = pairs[pos];
        grouped_rows[pos]     = p / a.topk;
        grouped_wts_ones[pos] = 1.0f;
        grouped_wts_rt[pos]   = wts[p];
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void sioq_m3_dsv41_plan_to_jobs_mixed(
    device const uint*                slots            [[buffer(0)]],
    device const uint*                nslots           [[buffer(1)]],
    device const uint*                pairs            [[buffer(2)]],
    device const float*               wts              [[buffer(3)]],
    device const SioqExpertTierEntry* tier_table       [[buffer(4)]],
    device SioqMoeJob*                jobs             [[buffer(5)]],
    device uint*                      grouped_rows     [[buffer(6)]],
    device float*                     grouped_wts_ones [[buffer(7)]],
    device float*                     grouped_wts_rt   [[buffer(8)]],
    device uint*                      slot_is_rot      [[buffer(9)]],
    constant SioqJobBridgeArgs&       a                [[buffer(10)]],
    uint                              tid              [[thread_index_in_threadgroup]],
    uint                              nt               [[threads_per_threadgroup]])
{
    const uint ns = nslots[0];
    const uint total_slots = a.rows * a.topk;
    for (uint u = tid; u < a.max_jobs; u += nt) {
        if (u < ns) {
            const uint eid = slots[3u * u + 0u];
            const uint off = slots[3u * u + 1u];
            const uint cnt = slots[3u * u + 2u];
            jobs[u].expert_id    = eid;
            jobs[u].token_offset = off;
            jobs[u].token_count  = cnt;
            jobs[u].m_tiles      = (cnt + 15u) >> 4u;
            const uint is_rot = (tier_table[eid].sub_tier != SIOQ_M3_TIER_NATIVE_MXFP4) ? 1u : 0u;
            for (uint k = 0u; k < cnt; ++k) slot_is_rot[off + k] = is_rot;
        } else {
            jobs[u].expert_id    = 0u;
            jobs[u].token_offset = 0u;
            jobs[u].token_count  = 0u;
            jobs[u].m_tiles      = 0u;
        }
    }
    for (uint pos = tid; pos < total_slots; pos += nt) {
        const uint p = pairs[pos];
        grouped_rows[pos]     = p / a.topk;
        grouped_wts_ones[pos] = 1.0f;
        grouped_wts_rt[pos]   = wts[p];
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void sioq_m3_rot_swiglu_rot_half_mixed(
    device const float*         gate_in     [[buffer(0)]],
    device const float*         up_in       [[buffer(1)]],
    device half*                act_out     [[buffer(2)]],
    device const uint*          slot_is_rot [[buffer(3)]],
    constant SioqRotBridgeArgs& a           [[buffer(4)]],
    uint2                       tgid        [[threadgroup_position_in_grid]],
    uint                        sgi         [[simdgroup_index_in_threadgroup]],
    uint                        lane        [[thread_index_in_simdgroup]])
{
    const uint row   = tgid.y;
    const uint n_blk = (a.cols + 127u) >> 7u;
    const uint blk   = (tgid.x << 2u) + sgi;
    if (row >= a.rows || blk >= n_blk) return;

    const bool do_rot = (slot_is_rot[row] != 0u);
    if (!do_rot && (a.flags & 8u) != 0u) return;
    const uint  col0 = (blk << 7u) + (lane << 2u);
    const ulong base = ulong(row) * ulong(a.cols) + ulong(col0);

    float4 g = float4(0.0f);
    float4 u = float4(0.0f);
    if (col0 + 3u < a.cols) {
        g = float4(gate_in[base + 0ul], gate_in[base + 1ul], gate_in[base + 2ul], gate_in[base + 3ul]);
        u = float4(up_in[base + 0ul],   up_in[base + 1ul],   up_in[base + 2ul],   up_in[base + 3ul]);
    } else {
        if (col0 + 0u < a.cols) { g.x = gate_in[base + 0ul]; u.x = up_in[base + 0ul]; }
        if (col0 + 1u < a.cols) { g.y = gate_in[base + 1ul]; u.y = up_in[base + 1ul]; }
        if (col0 + 2u < a.cols) { g.z = gate_in[base + 2ul]; u.z = up_in[base + 2ul]; }
    }
    if (do_rot && (a.flags & 1u) != 0u) g = sioq_m3_simd_fwht128(g, lane) * sioq_m3_sign_block_f4(a.seed0, blk, lane);
    if (do_rot && (a.flags & 2u) != 0u) u = sioq_m3_simd_fwht128(u, lane) * sioq_m3_sign_block_f4(a.seed1, blk, lane);
    if (a.lim > 0.0f) {
        g = min(g, float4(a.lim));
        u = clamp(u, float4(-a.lim), float4(a.lim));
    }
    float4 act = (g / (float4(1.0f) + exp(-g))) * u;
    if (do_rot && (a.flags & 4u) != 0u) act = sioq_m3_simd_fwht128(act * sioq_m3_sign_block_f4(a.seed2, blk, lane), lane);
    if (col0 + 3u < a.cols) {
        act_out[base + 0ul] = half(act.x);
        act_out[base + 1ul] = half(act.y);
        act_out[base + 2ul] = half(act.z);
        act_out[base + 3ul] = half(act.w);
    } else {
        if (col0 + 0u < a.cols) act_out[base + 0ul] = half(act.x);
        if (col0 + 1u < a.cols) act_out[base + 1ul] = half(act.y);
        if (col0 + 2u < a.cols) act_out[base + 2ul] = half(act.z);
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void sioq_m3_f32_unrot_to_bf16_mixed(
    device const float*         in          [[buffer(0)]],
    device bfloat*              out         [[buffer(1)]],
    device const uint*          slot_is_rot [[buffer(2)]],
    constant SioqRotBridgeArgs& a           [[buffer(3)]],
    uint2                       tgid        [[threadgroup_position_in_grid]],
    uint                        sgi         [[simdgroup_index_in_threadgroup]],
    uint                        lane        [[thread_index_in_simdgroup]])
{
    const uint row   = tgid.y;
    const uint n_blk = (a.cols + 127u) >> 7u;
    const uint blk   = (tgid.x << 2u) + sgi;
    if (row >= a.rows || blk >= n_blk) return;

    const bool do_rot = (slot_is_rot[row] != 0u);
    if (!do_rot && (a.flags & 8u) != 0u) return;
    const uint  col0     = (blk << 7u) + (lane << 2u);
    const ulong in_base  = ulong(row) * ulong(a.ldx) + ulong(col0);
    const ulong out_base = ulong(row) * ulong(a.ldo) + ulong(col0);

    float4 v = float4(0.0f);
    if (col0 + 3u < a.cols) {
        v = float4(in[in_base + 0ul], in[in_base + 1ul], in[in_base + 2ul], in[in_base + 3ul]);
    } else {
        if (col0 + 0u < a.cols) v.x = in[in_base + 0ul];
        if (col0 + 1u < a.cols) v.y = in[in_base + 1ul];
        if (col0 + 2u < a.cols) v.z = in[in_base + 2ul];
    }
    if (do_rot && (a.flags & 1u) != 0u) {
        v = sioq_m3_simd_fwht128(v, lane) * sioq_m3_sign_block_f4(a.seed0, blk, lane);
    }
    if (col0 + 3u < a.cols) {
        out[out_base + 0ul] = bfloat(v.x);
        out[out_base + 1ul] = bfloat(v.y);
        out[out_base + 2ul] = bfloat(v.z);
        out[out_base + 3ul] = bfloat(v.w);
    } else {
        if (col0 + 0u < a.cols) out[out_base + 0ul] = bfloat(v.x);
        if (col0 + 1u < a.cols) out[out_base + 1ul] = bfloat(v.y);
        if (col0 + 2u < a.cols) out[out_base + 2ul] = bfloat(v.z);
    }
}

// ============================================================================
// 14. SIOQ-256G Mixed-Bank Hot MXFP4 Kernels (vec16 Decode + sgm32x64 Prefill)
// ============================================================================

inline void sioq_m3_mixed_decode_ue_hdr(
    device const uchar*           sc_base,
    uint                          scale_bytes,
    uint                          num_scales,
    thread bool&                  raw_ue,
    thread float&                 f0,
    thread float&                 f1,
    thread float&                 f2,
    device const uint* thread&    ue_words,
    device const uint* thread&    ue_sb,
    device const uchar* thread&   ue_exc)
{
    uchar d0 = 120u, d1 = 121u, d2 = 122u;
    raw_ue = true;
    ue_words = (device const uint*)sc_base;
    ue_sb    = (device const uint*)sc_base;
    ue_exc   = sc_base;
    if (scale_bytes == num_scales) {
        raw_ue = true;
        ue_exc = sc_base;
    } else if (scale_bytes >= 4u) {
        d0 = sc_base[0];
        d1 = sc_base[1];
        d2 = sc_base[2];
        if ((sc_base[3] & 1u) != 0u) {
            raw_ue = true;
            ue_exc = sc_base + 4u;
        } else {
            const uint n_words = (num_scales + 15u) >> 4u;
            const uint n_sbs   = (num_scales + 127u) >> 7u;
            const uint w_bytes = n_words << 2u;
            const uint s_bytes = n_sbs << 2u;
            raw_ue   = false;
            ue_words = (device const uint*)(sc_base + 4u);
            ue_sb    = (device const uint*)(sc_base + 4u + w_bytes);
            ue_exc   = sc_base + 4u + w_bytes + s_bytes;
        }
    }
    f0 = sioq_m3_ue8m0_to_float(d0);
    f1 = sioq_m3_ue8m0_to_float(d1);
    f2 = sioq_m3_ue8m0_to_float(d2);
}

template <uint RP>
inline void sioq_m3_mixed_up_vec16_pass(
    device const bfloat*        X_bf16,
    device const uchar*         wp1,
    ulong                       g_stride1,
    bool                        raw1,
    float                       w1_s0, float w1_s1, float w1_s2,
    device const uint*          w1_words,
    device const uint*          w1_sb,
    device const uchar*         w1_exc,
    device const uchar*         wp3,
    ulong                       g_stride3,
    bool                        raw3,
    float                       w3_s0, float w3_s1, float w3_s2,
    device const uint*          w3_words,
    device const uint*          w3_sb,
    device const uchar*         w3_exc,
    device const uint*          grouped_rows,
    device half*                act_out,
    uint                        K,
    uint                        N,
    float                       lim,
    uint                        first,
    uint                        r0,
    uint                        rn,
    uint                        n,
    uint                        sc_base,
    uint                        c)
{
    uint src[RP];
    #pragma unroll
    for (uint r = 0u; r < RP; ++r) src[r] = grouped_rows[first + r0 + min(r, rn - 1u)];

    const uint G = K >> 5u;
    float acc1[RP], acc3[RP];
    #pragma unroll
    for (uint r = 0u; r < RP; ++r) { acc1[r] = 0.0f; acc3[r] = 0.0f; }

    if (c < G) {
        uint4 q1 = *(device const uint4*)(wp1 + ulong(c) * g_stride1);
        uint4 q3 = *(device const uint4*)(wp3 + ulong(c) * g_stride3);
        for (uint g = c; g < G; g += 16u) {
            const uint gn = g + 16u;
            uint4 q1_nxt = uint4(0u), q3_nxt = uint4(0u);
            if (gn < G) {
                q1_nxt = *(device const uint4*)(wp1 + ulong(gn) * g_stride1);
                q3_nxt = *(device const uint4*)(wp3 + ulong(gn) * g_stride3);
            }
            const uint sidx = sc_base + g;
            const float sc1 = raw1
                ? (sioq_m3_ue8m0_to_float(w1_exc[sidx]) * 16384.0f)
                : sioq_m3_scale_from_word_x16384(w1_words, w1_sb, w1_exc, sidx, w1_words[sidx >> 4u], sidx & 15u, w1_s0, w1_s1, w1_s2);
            const float sc3 = raw3
                ? (sioq_m3_ue8m0_to_float(w3_exc[sidx]) * 16384.0f)
                : sioq_m3_scale_from_word_x16384(w3_words, w3_sb, w3_exc, sidx, w3_words[sidx >> 4u], sidx & 15u, w3_s0, w3_s1, w3_s2);
            float p1[RP], p3[RP];
            sioq_m3_dec_up_rows_q<RP>(X_bf16, q1, q3, src, K, g, p1, p3);
            #pragma unroll
            for (uint r = 0u; r < RP; ++r) {
                acc1[r] = fma(p1[r], sc1, acc1[r]);
                acc3[r] = fma(p3[r], sc3, acc3[r]);
            }
            q1 = q1_nxt;
            q3 = q3_nxt;
        }
    }

    #pragma unroll
    for (uint r = 0u; r < RP; ++r) {
        float g_val = sioq_m3_xtree16(acc1[r]);
        float u_val = sioq_m3_xtree16(acc3[r]);
        if (c == 0u && r < rn) {
            if (lim > 0.0f) {
                g_val = min(g_val, lim);
                u_val = clamp(u_val, -lim, lim);
            }
            act_out[ulong(first + r0 + r) * ulong(N) + ulong(n)] = half((g_val / (1.0f + exp(-g_val))) * u_val);
        }
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void sioq_m3_mxfp4_vec16_up_mixed(
    device const bfloat*               X_bf16       [[buffer(0)]],
    device const uchar*                W1_bank      [[buffer(1)]],
    device const uchar*                S1_bank      [[buffer(2)]],
    device const SioqExpertTierEntry*  tier1        [[buffer(3)]],
    device const uchar*                W3_bank      [[buffer(4)]],
    device const uchar*                S3_bank      [[buffer(5)]],
    device const SioqExpertTierEntry*  tier3        [[buffer(6)]],
    device const SioqMoeJob*           jobs         [[buffer(7)]],
    device const uint*                 grouped_rows [[buffer(8)]],
    device half*                       act_out      [[buffer(9)]],
    constant SioqMixedVec16Args&       a            [[buffer(10)]],
    uint2                              tg           [[threadgroup_position_in_grid]],
    uint                               sg           [[simdgroup_index_in_threadgroup]],
    uint                               lane         [[thread_index_in_simdgroup]])
{
    if (tg.y >= a.num_jobs) return;
    const SioqMoeJob job = jobs[tg.y];
    if (job.token_count == 0u) return;
    const SioqExpertTierEntry te1 = tier1[job.expert_id];
    if (te1.sub_tier != SIOQ_M3_TIER_NATIVE_MXFP4) return;
    const SioqExpertTierEntry te3 = tier3[job.expert_id];
    if (te3.sub_tier != SIOQ_M3_TIER_NATIVE_MXFP4) return;

    const uint n = (tg.x << 3u) + (sg << 1u) + (lane >> 4u);
    if (n >= a.N) return;
    const uint c = lane & 15u;
    const uint G = a.K >> 5u;
    const uint num_scales = a.N * G;

    const bool rm1 = ((a.flags & SIOQ_M3_FLAG_ROW_MAJOR_FP4) != 0u) || ((te1.flags & SIOQ_M3_FLAG_ROW_MAJOR_FP4) != 0u);
    const bool rm3 = ((a.flags & SIOQ_M3_FLAG_ROW_MAJOR_FP4) != 0u) || ((te3.flags & SIOQ_M3_FLAG_ROW_MAJOR_FP4) != 0u);
    const ulong g_stride1 = rm1 ? 16ul : 512ul;
    const ulong g_stride3 = rm3 ? 16ul : 512ul;
    device const uchar* wp1 = W1_bank + te1.data_rel_off + (rm1
        ? (ulong(n) * ulong(a.K >> 1u))
        : (ulong(n >> 5u) * ulong(G) * 512ul + ulong(n & 31u) * 16ul));
    device const uchar* wp3 = W3_bank + te3.data_rel_off + (rm3
        ? (ulong(n) * ulong(a.K >> 1u))
        : (ulong(n >> 5u) * ulong(G) * 512ul + ulong(n & 31u) * 16ul));

    bool raw1, raw3;
    float f10, f11, f12, f30, f31, f32;
    device const uint*  w1_words, *w1_sb, *w3_words, *w3_sb;
    device const uchar* w1_exc, *w3_exc;
    sioq_m3_mixed_decode_ue_hdr(S1_bank + ulong(te1.scale_rel_off), te1.scale_bytes, num_scales, raw1, f10, f11, f12, w1_words, w1_sb, w1_exc);
    sioq_m3_mixed_decode_ue_hdr(S3_bank + ulong(te3.scale_rel_off), te3.scale_bytes, num_scales, raw3, f30, f31, f32, w3_words, w3_sb, w3_exc);
    const float w1_s0 = f10 * 16384.0f, w1_s1 = f11 * 16384.0f, w1_s2 = f12 * 16384.0f;
    const float w3_s0 = f30 * 16384.0f, w3_s1 = f31 * 16384.0f, w3_s2 = f32 * 16384.0f;

    const uint sc_base = n * G;
    const uint first = job.token_offset;
    const uint count = job.token_count;

    for (uint r0 = 0u, rp = 0u; r0 < count; r0 += rp) {
        const uint rem = count - r0;
        if (rem == 1u) {
            rp = 1u;
            sioq_m3_mixed_up_vec16_pass<1u>(X_bf16, wp1, g_stride1, raw1, w1_s0, w1_s1, w1_s2, w1_words, w1_sb, w1_exc, wp3, g_stride3, raw3, w3_s0, w3_s1, w3_s2, w3_words, w3_sb, w3_exc, grouped_rows, act_out, a.K, a.N, a.limit, first, r0, 1u, n, sc_base, c);
        } else if (rem == 2u) {
            rp = 2u;
            sioq_m3_mixed_up_vec16_pass<2u>(X_bf16, wp1, g_stride1, raw1, w1_s0, w1_s1, w1_s2, w1_words, w1_sb, w1_exc, wp3, g_stride3, raw3, w3_s0, w3_s1, w3_s2, w3_words, w3_sb, w3_exc, grouped_rows, act_out, a.K, a.N, a.limit, first, r0, 2u, n, sc_base, c);
        } else if (rem <= 4u) {
            rp = 4u;
            sioq_m3_mixed_up_vec16_pass<4u>(X_bf16, wp1, g_stride1, raw1, w1_s0, w1_s1, w1_s2, w1_words, w1_sb, w1_exc, wp3, g_stride3, raw3, w3_s0, w3_s1, w3_s2, w3_words, w3_sb, w3_exc, grouped_rows, act_out, a.K, a.N, a.limit, first, r0, rem, n, sc_base, c);
        } else {
            rp = 8u;
            sioq_m3_mixed_up_vec16_pass<8u>(X_bf16, wp1, g_stride1, raw1, w1_s0, w1_s1, w1_s2, w1_words, w1_sb, w1_exc, wp3, g_stride3, raw3, w3_s0, w3_s1, w3_s2, w3_words, w3_sb, w3_exc, grouped_rows, act_out, a.K, a.N, a.limit, first, r0, min(8u, rem), n, sc_base, c);
        }
    }
}

template <uint RP>
inline void sioq_m3_mixed_down_vec16_pass(
    device const half*          act_half,
    device const uchar*         wp2,
    ulong                       g_stride2,
    bool                        raw2,
    float                       w2_s0, float w2_s1, float w2_s2,
    device const uint*          w2_words,
    device const uint*          w2_sb,
    device const uchar*         w2_exc,
    device const float*         grouped_weights,
    device bfloat*              eout_bf16,
    uint                        K,
    uint                        N,
    uint                        first,
    uint                        r0,
    uint                        rn,
    uint                        n,
    uint                        sc_base,
    uint                        c)
{
    uint src[RP];
    #pragma unroll
    for (uint r = 0u; r < RP; ++r) src[r] = first + r0 + min(r, rn - 1u);

    const uint G = K >> 5u;
    float acc[RP];
    #pragma unroll
    for (uint r = 0u; r < RP; ++r) acc[r] = 0.0f;

    if (c < G) {
        uint4 q2 = *(device const uint4*)(wp2 + ulong(c) * g_stride2);
        for (uint g = c; g < G; g += 16u) {
            const uint gn = g + 16u;
            const uint4 q2_nxt = (gn < G) ? *(device const uint4*)(wp2 + ulong(gn) * g_stride2) : uint4(0u);
            const uint sidx = sc_base + g;
            const float sc2 = raw2
                ? (sioq_m3_ue8m0_to_float(w2_exc[sidx]) * 16384.0f)
                : sioq_m3_scale_from_word_x16384(w2_words, w2_sb, w2_exc, sidx, w2_words[sidx >> 4u], sidx & 15u, w2_s0, w2_s1, w2_s2);
            float p[RP];
            sioq_m3_dec_down_rows_q<RP>(act_half, q2, src, K, g, p);
            #pragma unroll
            for (uint r = 0u; r < RP; ++r) acc[r] = fma(p[r], sc2, acc[r]);
            q2 = q2_nxt;
        }
    }

    #pragma unroll
    for (uint r = 0u; r < RP; ++r) {
        const float v = sioq_m3_xtree16(acc[r]);
        if (c == 0u && r < rn) {
            const uint pos = first + r0 + r;
            eout_bf16[ulong(pos) * ulong(N) + ulong(n)] = bfloat(v * grouped_weights[pos]);
        }
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void sioq_m3_mxfp4_vec16_down_mixed(
    device const half*                 act_half        [[buffer(0)]],
    device const uchar*                W2_bank         [[buffer(1)]],
    device const uchar*                S2_bank         [[buffer(2)]],
    device const SioqExpertTierEntry*  tier2           [[buffer(3)]],
    device const SioqMoeJob*           jobs            [[buffer(4)]],
    device const float*                grouped_weights [[buffer(5)]],
    device bfloat*                     eout_bf16       [[buffer(6)]],
    constant SioqMixedVec16Args&       a               [[buffer(7)]],
    uint2                              tg              [[threadgroup_position_in_grid]],
    uint                               sg              [[simdgroup_index_in_threadgroup]],
    uint                               lane            [[thread_index_in_simdgroup]])
{
    if (tg.y >= a.num_jobs) return;
    const SioqMoeJob job = jobs[tg.y];
    if (job.token_count == 0u) return;
    const SioqExpertTierEntry te2 = tier2[job.expert_id];
    if (te2.sub_tier != SIOQ_M3_TIER_NATIVE_MXFP4) return;

    const uint n = (tg.x << 3u) + (sg << 1u) + (lane >> 4u);
    if (n >= a.N) return;
    const uint c = lane & 15u;
    const uint G = a.K >> 5u;
    const uint num_scales = a.N * G;

    const bool rm2 = ((a.flags & SIOQ_M3_FLAG_ROW_MAJOR_FP4) != 0u) || ((te2.flags & SIOQ_M3_FLAG_ROW_MAJOR_FP4) != 0u);
    const ulong g_stride2 = rm2 ? 16ul : 512ul;
    device const uchar* wp2 = W2_bank + te2.data_rel_off + (rm2
        ? (ulong(n) * ulong(a.K >> 1u))
        : (ulong(n >> 5u) * ulong(G) * 512ul + ulong(n & 31u) * 16ul));

    bool raw2;
    float f20, f21, f22;
    device const uint*  w2_words, *w2_sb;
    device const uchar* w2_exc;
    sioq_m3_mixed_decode_ue_hdr(S2_bank + ulong(te2.scale_rel_off), te2.scale_bytes, num_scales, raw2, f20, f21, f22, w2_words, w2_sb, w2_exc);
    const float w2_s0 = f20 * 16384.0f, w2_s1 = f21 * 16384.0f, w2_s2 = f22 * 16384.0f;

    const uint sc_base = n * G;
    const uint first = job.token_offset;
    const uint count = job.token_count;

    for (uint r0 = 0u, rp = 0u; r0 < count; r0 += rp) {
        const uint rem = count - r0;
        if (rem == 1u) {
            rp = 1u;
            sioq_m3_mixed_down_vec16_pass<1u>(act_half, wp2, g_stride2, raw2, w2_s0, w2_s1, w2_s2, w2_words, w2_sb, w2_exc, grouped_weights, eout_bf16, a.K, a.N, first, r0, 1u, n, sc_base, c);
        } else if (rem == 2u) {
            rp = 2u;
            sioq_m3_mixed_down_vec16_pass<2u>(act_half, wp2, g_stride2, raw2, w2_s0, w2_s1, w2_s2, w2_words, w2_sb, w2_exc, grouped_weights, eout_bf16, a.K, a.N, first, r0, 2u, n, sc_base, c);
        } else if (rem <= 4u) {
            rp = 4u;
            sioq_m3_mixed_down_vec16_pass<4u>(act_half, wp2, g_stride2, raw2, w2_s0, w2_s1, w2_s2, w2_words, w2_sb, w2_exc, grouped_weights, eout_bf16, a.K, a.N, first, r0, rem, n, sc_base, c);
        } else {
            rp = 8u;
            sioq_m3_mixed_down_vec16_pass<8u>(act_half, wp2, g_stride2, raw2, w2_s0, w2_s1, w2_s2, w2_words, w2_sb, w2_exc, grouped_weights, eout_bf16, a.K, a.N, first, r0, min(8u, rem), n, sc_base, c);
        }
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void sioq_m3_mxfp4_pf_up_sgm32x64_mixed(
    device const bfloat*               X_bf16       [[buffer(0)]],
    device const uchar*                W1_bank      [[buffer(1)]],
    device const uchar*                S1_bank      [[buffer(2)]],
    device const SioqExpertTierEntry*  tier1        [[buffer(3)]],
    device const uchar*                W3_bank      [[buffer(4)]],
    device const uchar*                S3_bank      [[buffer(5)]],
    device const SioqExpertTierEntry*  tier3        [[buffer(6)]],
    device const SioqMoeJob*           jobs         [[buffer(7)]],
    device const uint*                 grouped_rows [[buffer(8)]],
    device half*                       act_out      [[buffer(9)]],
    constant SioqMixedVec16Args&       a            [[buffer(10)]],
    uint2                              tg           [[threadgroup_position_in_grid]],
    uint                               t            [[thread_index_in_threadgroup]],
    uint                               sg           [[simdgroup_index_in_threadgroup]])
{
    union SmemUpM {
        struct {
            half x[32u * 32u];
            half w1[32u * 64u];
            half w3[32u * 64u];
        } k;
        struct {
            float g[32u * 64u];
            float u[32u * 64u];
        } out;
    };
    threadgroup SmemUpM smem;

    if (tg.y >= a.num_jobs) return;
    const SioqMoeJob job = jobs[tg.y];
    if (job.token_count == 0u) return;
    const SioqExpertTierEntry te1 = tier1[job.expert_id];
    if (te1.sub_tier != SIOQ_M3_TIER_NATIVE_MXFP4) return;
    const SioqExpertTierEntry te3 = tier3[job.expert_id];
    if (te3.sub_tier != SIOQ_M3_TIER_NATIVE_MXFP4) return;

    const uint n_base = tg.x << 6u;
    if (n_base >= a.N) return;
    const uint K = a.K;
    const uint G = K >> 5u;
    const uint num_scales = a.N * G;

    const bool is_w3  = (t >= 64u);
    const uint w_col  = t & 63u;
    const uint n_glob = n_base + w_col;
    const bool w_live = (n_glob < a.N);
    const SioqExpertTierEntry te = is_w3 ? te3 : te1;
    const bool rm_fp4 = ((a.flags & SIOQ_M3_FLAG_ROW_MAJOR_FP4) != 0u) || ((te.flags & SIOQ_M3_FLAG_ROW_MAJOR_FP4) != 0u);

    device const uchar* W_e = (is_w3 ? W3_bank : W1_bank) + te.data_rel_off;
    device const uchar* S_e = (is_w3 ? S3_bank : S1_bank) + ulong(te.scale_rel_off);
    bool raw_ue;
    float f0, f1, f2;
    device const uint*  ue_words, *ue_sb;
    device const uchar* ue_exc;
    sioq_m3_mixed_decode_ue_hdr(S_e, te.scale_bytes, num_scales, raw_ue, f0, f1, f2, ue_words, ue_sb, ue_exc);

    threadgroup half* w_dst = (is_w3 ? smem.k.w3 : smem.k.w1) + w_col;
    const ulong w_rm_base   = ulong(n_glob) * ulong(K >> 1u);
    const ulong w_bk_base   = ulong(n_glob >> 5u) * ulong(G) * 512ul + ulong(n_glob & 31u) * 16ul;
    const uint  sc_base     = n_glob * G;

    const uint x_row0 = t >> 3u;
    const uint x_row1 = x_row0 + 16u;
    const uint x_col4 = (t & 7u) << 2u;
    const uint m0     = (sg >> 1u) << 4u;
    const uint n0_sg  = (sg & 1u) << 5u;

    for (uint r0 = 0u; r0 < job.token_count; r0 += 32u) {
        const uint nr   = min(32u, job.token_count - r0);
        const uint src0 = (x_row0 < nr) ? grouped_rows[job.token_offset + r0 + x_row0] : 0u;
        const uint src1 = (x_row1 < nr) ? grouped_rows[job.token_offset + r0 + x_row1] : 0u;

        simdgroup_matrix<float, 8, 8> acc_g[2][4];
        simdgroup_matrix<float, 8, 8> acc_u[2][4];
        #pragma unroll
        for (uint mi = 0u; mi < 2u; ++mi) {
            #pragma unroll
            for (uint ni = 0u; ni < 4u; ++ni) {
                acc_g[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                acc_u[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }

        uint my_widx = 0xFFFFFFFFu;
        uint my_word = 0u;
        for (uint g = 0u; g < G; ++g) {
            const ulong k_off = ulong(g << 5u);
            *(threadgroup half4*)(&smem.k.x[x_row0 * 32u + x_col4]) = (x_row0 < nr)
                ? half4(*(device const bfloat4*)(X_bf16 + ulong(src0) * ulong(K) + k_off + ulong(x_col4)))
                : half4(0.0h);
            *(threadgroup half4*)(&smem.k.x[x_row1 * 32u + x_col4]) = (x_row1 < nr)
                ? half4(*(device const bfloat4*)(X_bf16 + ulong(src1) * ulong(K) + k_off + ulong(x_col4)))
                : half4(0.0h);

            if (w_live) {
                const float sc   = sioq_m3_scale_cached(ue_words, ue_sb, ue_exc, sc_base + g, raw_ue, f0, f1, f2, my_widx, my_word);
                const float sc_x = sc * (16384.0f * 16.0f);
                const ulong w_at = rm_fp4 ? (w_rm_base + ulong(g) * 16ul) : (w_bk_base + ulong(g) * 512ul);
                const uint4 q    = *(device const uint4*)(W_e + w_at);
                sioq_m3_fp4_word_to_tg_col(q.x, sc_x, w_dst, 0u);
                sioq_m3_fp4_word_to_tg_col(q.y, sc_x, w_dst, 8u);
                sioq_m3_fp4_word_to_tg_col(q.z, sc_x, w_dst, 16u);
                sioq_m3_fp4_word_to_tg_col(q.w, sc_x, w_dst, 24u);
            } else {
                #pragma unroll
                for (uint k = 0u; k < 32u; ++k) w_dst[k * 64u] = half(0.0h);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_matrix<half, 8, 8> A0, A1;
                simdgroup_load(A0, &smem.k.x[(m0 + 0u) * 32u + ks], 32u, ulong2(0, 0), false);
                simdgroup_load(A1, &smem.k.x[(m0 + 8u) * 32u + ks], 32u, ulong2(0, 0), false);
                #pragma unroll
                for (uint ni = 0u; ni < 4u; ++ni) {
                    simdgroup_matrix<half, 8, 8> B1, B3;
                    simdgroup_load(B1, &smem.k.w1[ks * 64u + n0_sg + ni * 8u], 64u, ulong2(0, 0), false);
                    simdgroup_load(B3, &smem.k.w3[ks * 64u + n0_sg + ni * 8u], 64u, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(acc_g[0][ni], A0, B1, acc_g[0][ni]);
                    simdgroup_multiply_accumulate(acc_g[1][ni], A1, B1, acc_g[1][ni]);
                    simdgroup_multiply_accumulate(acc_u[0][ni], A0, B3, acc_u[0][ni]);
                    simdgroup_multiply_accumulate(acc_u[1][ni], A1, B3, acc_u[1][ni]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma unroll
        for (uint mi = 0u; mi < 2u; ++mi) {
            #pragma unroll
            for (uint ni = 0u; ni < 4u; ++ni) {
                simdgroup_store(acc_g[mi][ni], &smem.out.g[(m0 + mi * 8u) * 64u + n0_sg + ni * 8u], 64u, ulong2(0, 0), false);
                simdgroup_store(acc_u[mi][ni], &smem.out.u[(m0 + mi * 8u) * 64u + n0_sg + ni * 8u], 64u, ulong2(0, 0), false);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = t; idx < 32u * 64u; idx += 128u) {
            const uint r   = idx >> 6u;
            const uint col = idx & 63u;
            if (r < nr && (n_base + col) < a.N) {
                float gv = smem.out.g[idx] * 0.0625f;
                float uv = smem.out.u[idx] * 0.0625f;
                if (a.limit > 0.0f) {
                    gv = min(gv, a.limit);
                    uv = clamp(uv, -a.limit, a.limit);
                }
                act_out[ulong(job.token_offset + r0 + r) * ulong(a.N) + ulong(n_base + col)] = half((gv / (1.0f + exp(-gv))) * uv);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void sioq_m3_mxfp4_pf_down_sgm32x64_mixed(
    device const half*                 act_half        [[buffer(0)]],
    device const uchar*                W2_bank         [[buffer(1)]],
    device const uchar*                S2_bank         [[buffer(2)]],
    device const SioqExpertTierEntry*  tier2           [[buffer(3)]],
    device const SioqMoeJob*           jobs            [[buffer(4)]],
    device const float*                grouped_weights [[buffer(5)]],
    device bfloat*                     eout_bf16       [[buffer(6)]],
    constant SioqMixedVec16Args&       a               [[buffer(7)]],
    uint2                              tg              [[threadgroup_position_in_grid]],
    uint                               t               [[thread_index_in_threadgroup]],
    uint                               sg              [[simdgroup_index_in_threadgroup]])
{
    union SmemDownM {
        struct {
            half x[32u * 32u];
            half w2[32u * 64u];
        } k;
        float y[32u * 64u];
    };
    threadgroup SmemDownM smem;

    if (tg.y >= a.num_jobs) return;
    const SioqMoeJob job = jobs[tg.y];
    if (job.token_count == 0u) return;
    const SioqExpertTierEntry te2 = tier2[job.expert_id];
    if (te2.sub_tier != SIOQ_M3_TIER_NATIVE_MXFP4) return;

    const uint n_base = tg.x << 6u;
    if (n_base >= a.N) return;
    const uint K = a.K;
    const uint G = K >> 5u;
    const uint num_scales = a.N * G;

    const uint w_col  = t & 63u;
    const uint half_k = t >> 6u;
    const uint n_glob = n_base + w_col;
    const bool w_live = (n_glob < a.N);
    const bool rm_fp4 = ((a.flags & SIOQ_M3_FLAG_ROW_MAJOR_FP4) != 0u) || ((te2.flags & SIOQ_M3_FLAG_ROW_MAJOR_FP4) != 0u);

    device const uchar* W2_e = W2_bank + te2.data_rel_off;
    bool raw_ue;
    float f0, f1, f2;
    device const uint*  ue_words, *ue_sb;
    device const uchar* ue_exc;
    sioq_m3_mixed_decode_ue_hdr(S2_bank + ulong(te2.scale_rel_off), te2.scale_bytes, num_scales, raw_ue, f0, f1, f2, ue_words, ue_sb, ue_exc);

    threadgroup half* w_dst = smem.k.w2 + w_col;
    const ulong w_rm_base   = ulong(n_glob) * ulong(K >> 1u) + ulong(half_k) * 8ul;
    const ulong w_bk_base   = ulong(n_glob >> 5u) * ulong(G) * 512ul + ulong(n_glob & 31u) * 16ul + ulong(half_k) * 8ul;
    const uint  sc_base     = n_glob * G;

    const uint x_row0 = t >> 3u;
    const uint x_row1 = x_row0 + 16u;
    const uint x_col4 = (t & 7u) << 2u;
    const uint m0     = (sg >> 1u) << 4u;
    const uint n0_sg  = (sg & 1u) << 5u;

    for (uint r0 = 0u; r0 < job.token_count; r0 += 32u) {
        const uint nr = min(32u, job.token_count - r0);
        simdgroup_matrix<float, 8, 8> acc[2][4];
        #pragma unroll
        for (uint mi = 0u; mi < 2u; ++mi) {
            #pragma unroll
            for (uint ni = 0u; ni < 4u; ++ni) {
                acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }

        uint my_widx = 0xFFFFFFFFu;
        uint my_word = 0u;
        for (uint g = 0u; g < G; ++g) {
            const ulong k_off = ulong(g << 5u);
            *(threadgroup half4*)(&smem.k.x[x_row0 * 32u + x_col4]) = (x_row0 < nr)
                ? *(device const half4*)(act_half + ulong(job.token_offset + r0 + x_row0) * ulong(K) + k_off + ulong(x_col4))
                : half4(0.0h);
            *(threadgroup half4*)(&smem.k.x[x_row1 * 32u + x_col4]) = (x_row1 < nr)
                ? *(device const half4*)(act_half + ulong(job.token_offset + r0 + x_row1) * ulong(K) + k_off + ulong(x_col4))
                : half4(0.0h);

            if (w_live) {
                const float sc   = sioq_m3_scale_cached(ue_words, ue_sb, ue_exc, sc_base + g, raw_ue, f0, f1, f2, my_widx, my_word);
                const float sc_x = sc * (16384.0f * 16.0f);
                const ulong w_at = rm_fp4 ? (w_rm_base + ulong(g) * 16ul) : (w_bk_base + ulong(g) * 512ul);
                const uint2 q2   = *(device const uint2*)(W2_e + w_at);
                sioq_m3_fp4_word_to_tg_col(q2.x, sc_x, w_dst, (half_k << 4u) + 0u);
                sioq_m3_fp4_word_to_tg_col(q2.y, sc_x, w_dst, (half_k << 4u) + 8u);
            } else {
                const uint kb = half_k << 4u;
                #pragma unroll
                for (uint k = 0u; k < 16u; ++k) w_dst[(kb + k) * 64u] = half(0.0h);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_matrix<half, 8, 8> A0, A1;
                simdgroup_load(A0, &smem.k.x[(m0 + 0u) * 32u + ks], 32u, ulong2(0, 0), false);
                simdgroup_load(A1, &smem.k.x[(m0 + 8u) * 32u + ks], 32u, ulong2(0, 0), false);
                #pragma unroll
                for (uint ni = 0u; ni < 4u; ++ni) {
                    simdgroup_matrix<half, 8, 8> B2;
                    simdgroup_load(B2, &smem.k.w2[ks * 64u + n0_sg + ni * 8u], 64u, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(acc[0][ni], A0, B2, acc[0][ni]);
                    simdgroup_multiply_accumulate(acc[1][ni], A1, B2, acc[1][ni]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma unroll
        for (uint mi = 0u; mi < 2u; ++mi) {
            #pragma unroll
            for (uint ni = 0u; ni < 4u; ++ni) {
                simdgroup_store(acc[mi][ni], &smem.y[(m0 + mi * 8u) * 64u + n0_sg + ni * 8u], 64u, ulong2(0, 0), false);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = t; idx < 32u * 64u; idx += 128u) {
            const uint r   = idx >> 6u;
            const uint col = idx & 63u;
            if (r < nr && (n_base + col) < a.N) {
                const uint pos = job.token_offset + r0 + r;
                eout_bf16[ulong(pos) * ulong(a.N) + ulong(n_base + col)] = bfloat(smem.y[idx] * 0.0625f * grouped_weights[pos]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 15. SIOQ-256G Pure Metal 3.2 FP16 Trellis Kernels (ring128 & open_seg)
//     - Hybrid per-job dispatch:
//       * cnt <= 8 (decode): zero-barrier in-register SIMD FMA (100% coalesced
//         32-lane stripes + L1 uniform half4 activation broadcast, 4 KiB TG SRAM)
//       * cnt > 8 (prefill): Metal 3.2 `simdgroup_matrix<half, 8, 8>` with
//         conflict-free [K=32][N=34] TG staging & exact FP32 group scaling
//     - Runtime-rate decoder: zero template blowup, <0.5s Metal compile,
//       supports ALL rates {6..16,20}, EXL3 hash16 & Weyl16, 12b & 16b states!
// ============================================================================

inline half sioq_m3_hash16_to_half(ushort state16) {
    uint x = uint(state16) * 0xCBAC1FEDu;
    x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
    const half2 h = as_type<half2>(x);
    return h.x + h.y;
}

inline half sioq_m3_weyl16_to_half(ushort state16) {
    uint x = (uint(state16 ^ 0x5A5Au) * 0x61C88647u) + 0x9E3779B9u;
    x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
    const half2 h = as_type<half2>(x);
    return h.x + h.y;
}

inline void sioq_m3_load_stripe_32x128_rt(const device uint* group_base, uint rate_q4, uint lane, thread uint* out_words) {
    uint w_off  = 0u;
    uint in_off = 0u;
    const uint n_vec4 = rate_q4 >> 2u;
    for (uint s = 0u; s < n_vec4; ++s) {
        const uint4 v = ((const device uint4*)(group_base + in_off))[lane];
        out_words[w_off + 0u] = v.x;
        out_words[w_off + 1u] = v.y;
        out_words[w_off + 2u] = v.z;
        out_words[w_off + 3u] = v.w;
        w_off  += 4u;
        in_off += 128u;
    }
    if ((rate_q4 & 2u) != 0u) {
        const uint2 v = ((const device uint2*)(group_base + in_off))[lane];
        out_words[w_off + 0u] = v.x;
        out_words[w_off + 1u] = v.y;
        w_off  += 2u;
        in_off += 64u;
    }
    if ((rate_q4 & 1u) != 0u) {
        out_words[w_off] = group_base[in_off + lane];
    }
}

inline void sioq_m3_rate_pattern_rt(uint rate_q4, thread uint (&kp)[4]) {
    const uint k0 = (rate_q4 == 20u) ? 5u : ((rate_q4 >= 16u) ? 4u : ((rate_q4 >= 12u) ? 3u : ((rate_q4 >= 8u) ? 2u : 1u)));
    const uint k1 = (rate_q4 == 20u) ? 5u : ((rate_q4 >= 16u) ? 4u : ((rate_q4 == 14u) ? 4u : ((rate_q4 >= 10u) ? 3u : 2u)));
    const uint k2 = (rate_q4 == 20u) ? 5u : ((rate_q4 >= 16u) ? 4u : ((rate_q4 >= 11u) ? 3u : ((rate_q4 >= 7u) ? 2u : 1u)));
    kp[0] = k0;
    kp[1] = k1;
    kp[2] = k2;
    kp[3] = rate_q4 - k0 - k1 - k2;
}

inline ushort sioq_m3_read_u16_window_rt(const thread uint* wd, uint bit_pos) {
    const uint q  = bit_pos >> 5u;
    const uint sh = bit_pos & 31u;
    const uint w  = (sh == 0u)  ? wd[q]
                  : (sh <= 16u) ? (wd[q] >> sh)
                                : ((wd[q] >> sh) | (wd[q + 1u] << (32u - sh)));
    return ushort(w & 0xFFFFu);
}

inline uint sioq_m3_read_nbits_rt(const thread uint* wd, uint bit_pos, uint nbits) {
    const uint q  = bit_pos >> 5u;
    const uint sh = bit_pos & 31u;
    const uint w  = (sh + nbits <= 32u) ? (wd[q] >> sh)
                                        : ((wd[q] >> sh) | (wd[q + 1u] << (32u - sh)));
    return w & ((1u << nbits) - 1u);
}

inline half sioq_m3_trellis_step_val(
    const thread uint* wd,
    uint               total_bits,
    thread uint&       bit_pos,
    uint               kb,
    bool               open_chain,
    thread ushort&     open_st,
    uint               lsh,
    ushort             r_mask,
    bool               use_weyl16)
{
    ushort st;
    if (!open_chain) {
        const uint rev = total_bits - (bit_pos + kb);
        st = ushort((sioq_m3_read_u16_window_rt(wd, rev) & r_mask) << lsh);
    } else {
        const uint bits = sioq_m3_read_nbits_rt(wd, bit_pos, kb);
        open_st = ushort((uint(open_st) << kb) | (bits << lsh));
        st = open_st;
    }
    bit_pos += kb;
    return use_weyl16 ? sioq_m3_weyl16_to_half(st) : sioq_m3_hash16_to_half(st);
}

template <uint RP>
inline void sioq_m3_trellis_dec_pass(
    device const half*       A,
    device const uint*       W_bank,
    device const half*       tile_scales_bank,
    device const ushort*     open_seeds_bank,
    device const uint*       grouped_rows,
    device const float*      grouped_weights,
    device float*            C_out,
    SioqMoeJob               job,
    constant SioqGemmParams& params,
    uint                     rate_q4,
    bool                     open_chain,
    ulong                    tile_word_base,
    ulong                    expert_scale_base,
    ulong                    expert_seed_base,
    uint                     n_base,
    uint                     total_g128,
    uint                     g_start,
    uint                     g_end,
    uint                     lsh,
    ushort                   r_mask,
    bool                     use_weyl16,
    bool                     direct_rows,
    threadgroup float*       tg_part,
    uint                     sgi,
    uint                     lane)
{
    const uint group_words = 32u * rate_q4;
    const uint total_bits  = 32u * rate_q4;
    uint kp[4];
    sioq_m3_rate_pattern_rt(rate_q4, kp);

    const uint cnt = job.token_count;
    ulong rb[RP];
    #pragma unroll
    for (uint r = 0u; r < RP; ++r) {
        const uint rr = min(r, cnt - 1u);
        const uint sr = direct_rows ? (job.token_offset + rr) : grouped_rows[job.token_offset + rr];
        rb[r] = ulong(sr) * ulong(params.K);
    }

    float acc[RP];
    #pragma unroll
    for (uint r = 0u; r < RP; ++r) acc[r] = 0.0f;

    if (g_start < g_end) {
        uint wd[21];
        for (uint g = g_start; g < g_end; ++g) {
            sioq_m3_load_stripe_32x128_rt(W_bank + tile_word_base + ulong(g) * ulong(group_words), rate_q4, lane, wd);
            wd[rate_q4] = wd[0];

            const float sc = float(tile_scales_bank[expert_scale_base + ulong(n_base >> 7u) * ulong(total_g128) + ulong(g)]);
            ushort open_st = 0u;
            if (open_chain) {
                const ushort raw_seed = open_seeds_bank[expert_seed_base + ulong(n_base + lane) * ulong(total_g128) + ulong(g)];
                open_st = ushort(uint(raw_seed) << lsh);
            }

            float gacc[RP];
            #pragma unroll
            for (uint r = 0u; r < RP; ++r) gacc[r] = 0.0f;

            uint bit_pos = 0u;
            const uint k_base = g << 7u;
            for (uint grp4 = 0u; grp4 < 32u; ++grp4) {
                const float w0 = float(sioq_m3_trellis_step_val(wd, total_bits, bit_pos, kp[0], open_chain, open_st, lsh, r_mask, use_weyl16));
                const float w1 = float(sioq_m3_trellis_step_val(wd, total_bits, bit_pos, kp[1], open_chain, open_st, lsh, r_mask, use_weyl16));
                const float w2 = float(sioq_m3_trellis_step_val(wd, total_bits, bit_pos, kp[2], open_chain, open_st, lsh, r_mask, use_weyl16));
                const float w3 = float(sioq_m3_trellis_step_val(wd, total_bits, bit_pos, kp[3], open_chain, open_st, lsh, r_mask, use_weyl16));
                const ulong ko = ulong(k_base + (grp4 << 2u));
                #pragma unroll
                for (uint r = 0u; r < RP; ++r) {
                    const half4 av = *(device const half4*)(A + rb[r] + ko);
                    gacc[r] = fma(float(av.x), w0, gacc[r]);
                    gacc[r] = fma(float(av.y), w1, gacc[r]);
                    gacc[r] = fma(float(av.z), w2, gacc[r]);
                    gacc[r] = fma(float(av.w), w3, gacc[r]);
                }
            }
            #pragma unroll
            for (uint r = 0u; r < RP; ++r) acc[r] = fma(sc, gacc[r], acc[r]);
        }
    }

    #pragma unroll
    for (uint r = 0u; r < RP; ++r) {
        if (r < cnt) tg_part[sgi * 256u + r * 32u + lane] = acc[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgi == 0u) {
        const uint col_global = n_base + lane;
        if (col_global < params.N) {
            for (uint r = 0u; r < cnt; ++r) {
                const uint elem = r * 32u + lane;
                const float tot = (tg_part[0u * 256u + elem] + tg_part[1u * 256u + elem]) +
                                  (tg_part[2u * 256u + elem] + tg_part[3u * 256u + elem]);
                const uint assign_idx = job.token_offset + r;
                C_out[ulong(assign_idx) * ulong(params.N) + ulong(col_global)] = tot * grouped_weights[assign_idx];
            }
        }
    }
}

inline void sioq_m3_stage_trellis_a_k32(
    device const half* A,
    thread const uint  (&src_rows)[16],
    uint               rem_m,
    uint               K,
    uint               k_col,
    uint               lane,
    threadgroup half*  tg_a)
{
    const uint r0  = lane >> 2u;
    const uint r1  = r0 + 8u;
    const uint sub = lane & 3u;
    const uint4 v0 = (r0 < rem_m) ? ((device const uint4*)(A + ulong(src_rows[r0]) * ulong(K) + ulong(k_col)))[sub] : uint4(0u);
    const uint4 v1 = (r1 < rem_m) ? ((device const uint4*)(A + ulong(src_rows[r1]) * ulong(K) + ulong(k_col)))[sub] : uint4(0u);
    *(threadgroup uint4*)(tg_a + r0 * 34u + (sub << 3u)) = v0;
    *(threadgroup uint4*)(tg_a + r1 * 34u + (sub << 3u)) = v1;
}

inline void sioq_m3_trellis_moe_rt_impl(
    device const half*                 A,
    device const uint*                 W_bank,
    device const half*                 tile_scales_bank,
    device const SioqMoeJob*           jobs,
    device const uint*                 grouped_rows,
    device const float*                grouped_weights,
    device float*                      C_out,
    device const ushort*               open_seeds_bank,
    constant SioqGemmParams&           params,
    uint                               rate_q4,
    bool                               open_chain,
    bool                               is_mixed,
    threadgroup half*                  tg_b_all,
    threadgroup half*                  tg_a_all,
    uint3                              tgid,
    uint                               sgi,
    uint                               lane,
    device const SioqExpertTierEntry*  tier_table = nullptr)
{
    if (tgid.y >= params.num_jobs) return;
    const SioqMoeJob job = jobs[tgid.y];
    if (job.token_count == 0u || job.m_tiles == 0u) return;

    const uint n_tile     = tgid.x;
    const uint n_base     = n_tile << 5u;
    if (n_base >= params.N) return;
    const uint total_g128  = params.K >> 7u;
    const uint g_start     = (total_g128 * sgi) >> 2u;
    const uint g_end       = (total_g128 * (sgi + 1u)) >> 2u;
    const uint group_words = 32u * rate_q4;
    const uint total_bits  = 32u * rate_q4;

    const ulong expert_word_base  = is_mixed
        ? (tier_table[job.expert_id].data_rel_off >> 2ul)
        : (ulong(job.expert_id) * ulong(params.stride_expert >> 2u));
    const ulong tile_word_base    = expert_word_base + ulong(n_tile) * ulong(total_g128) * ulong(group_words);
    const ulong expert_scale_base = is_mixed
        ? (ulong(tier_table[job.expert_id].scale_rel_off) >> 1ul)
        : (ulong(job.expert_id) * ulong((params.N + 127u) >> 7u) * ulong(total_g128));
    const ulong expert_seed_base  = ulong(job.expert_id) * ulong(params.N) * ulong(total_g128);
    const uint  ef                = is_mixed ? (uint(tier_table[job.expert_id].flags) | (params.flags & SIOQ_M3_FLAG_STATE12)) : params.flags;
    const bool  state12           = (ef & SIOQ_M3_FLAG_STATE12) != 0u;
    const bool  use_weyl16        = is_mixed
        ? ((tier_table[job.expert_id].codebook == 1u) || ((ef & SIOQ_M3_FLAG_CB_TFQ5_WEYL16) != 0u))
        : ((params.flags & SIOQ_M3_FLAG_CB_TFQ5_WEYL16) != 0u);
    const uint   lsh         = state12 ? 4u : 0u;
    const ushort r_mask      = state12 ? ushort(0x0FFFu) : ushort(0xFFFFu);
    const bool   direct_rows = (params.flags & SIOQ_M3_FLAG_DIRECT_ROWS) != 0u;

    // Fast Decode Path (cnt <= 8): zero-barrier in-register SIMD FMA
    if (job.token_count <= 8u) {
        threadgroup float* tg_part = (threadgroup float*)tg_b_all;
        if (job.token_count == 1u) {
            sioq_m3_trellis_dec_pass<1u>(A, W_bank, tile_scales_bank, open_seeds_bank, grouped_rows, grouped_weights, C_out, job, params, rate_q4, open_chain, tile_word_base, expert_scale_base, expert_seed_base, n_base, total_g128, g_start, g_end, lsh, r_mask, use_weyl16, direct_rows, tg_part, sgi, lane);
        } else if (job.token_count == 2u) {
            sioq_m3_trellis_dec_pass<2u>(A, W_bank, tile_scales_bank, open_seeds_bank, grouped_rows, grouped_weights, C_out, job, params, rate_q4, open_chain, tile_word_base, expert_scale_base, expert_seed_base, n_base, total_g128, g_start, g_end, lsh, r_mask, use_weyl16, direct_rows, tg_part, sgi, lane);
        } else if (job.token_count <= 4u) {
            sioq_m3_trellis_dec_pass<4u>(A, W_bank, tile_scales_bank, open_seeds_bank, grouped_rows, grouped_weights, C_out, job, params, rate_q4, open_chain, tile_word_base, expert_scale_base, expert_seed_base, n_base, total_g128, g_start, g_end, lsh, r_mask, use_weyl16, direct_rows, tg_part, sgi, lane);
        } else {
            sioq_m3_trellis_dec_pass<8u>(A, W_bank, tile_scales_bank, open_seeds_bank, grouped_rows, grouped_weights, C_out, job, params, rate_q4, open_chain, tile_word_base, expert_scale_base, expert_seed_base, n_base, total_g128, g_start, g_end, lsh, r_mask, use_weyl16, direct_rows, tg_part, sgi, lane);
        }
        return;
    }

    // High-Token Prefill Path (cnt > 8): Metal 3.2 `simdgroup_matrix<half, 8, 8>` (16x32/SG, exact FP32 group scale)
    uint kp[4];
    sioq_m3_rate_pattern_rt(rate_q4, kp);

    threadgroup half*  tg_b        = tg_b_all + sgi * (32u * 34u);
    threadgroup half*  tg_a        = tg_a_all + sgi * (16u * 34u);
    threadgroup float* tg_sg_h     = (threadgroup float*)tg_b;
    threadgroup float* tg_partials = (threadgroup float*)tg_b_all;

    for (uint mt = 0u; mt < job.m_tiles; ++mt) {
        const uint blk_base = mt << 4u;
        const uint rem_m    = min(16u, job.token_count - blk_base);
        uint src_rows[16];
        #pragma unroll
        for (uint r = 0u; r < 16u; ++r) {
            src_rows[r] = (r < rem_m)
                ? (direct_rows ? (job.token_offset + blk_base + r) : grouped_rows[job.token_offset + blk_base + r])
                : 0u;
        }

        float C_reg[16];
        #pragma unroll
        for (uint r = 0u; r < 16u; ++r) C_reg[r] = 0.0f;

        if (g_start < g_end) {
            uint wd[21];
            for (uint g = g_start; g < g_end; ++g) {
                sioq_m3_load_stripe_32x128_rt(W_bank + tile_word_base + ulong(g) * ulong(group_words), rate_q4, lane, wd);
                wd[rate_q4] = wd[0];

                const float sc = float(tile_scales_bank[expert_scale_base + ulong(n_base >> 7u) * ulong(total_g128) + ulong(g)]);
                ushort open_st = 0u;
                if (open_chain) {
                    const ushort raw_seed = open_seeds_bank[expert_seed_base + ulong(n_base + lane) * ulong(total_g128) + ulong(g)];
                    open_st = ushort(uint(raw_seed) << lsh);
                }

                simdgroup_matrix<float, 8, 8> H[2][4];
                #pragma unroll
                for (uint mi = 0u; mi < 2u; ++mi) {
                    #pragma unroll
                    for (uint ni = 0u; ni < 4u; ++ni) {
                        H[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    }
                }

                uint bit_pos = 0u;
                const uint k_base = g << 7u;
                for (uint q = 0u; q < 4u; ++q) {
                    threadgroup half* tg_b_col = tg_b + lane;
                    for (uint grp4 = 0u; grp4 < 8u; ++grp4) {
                        const uint kb0 = grp4 << 2u;
                        tg_b_col[(kb0 + 0u) * 34u] = sioq_m3_trellis_step_val(wd, total_bits, bit_pos, kp[0], open_chain, open_st, lsh, r_mask, use_weyl16);
                        tg_b_col[(kb0 + 1u) * 34u] = sioq_m3_trellis_step_val(wd, total_bits, bit_pos, kp[1], open_chain, open_st, lsh, r_mask, use_weyl16);
                        tg_b_col[(kb0 + 2u) * 34u] = sioq_m3_trellis_step_val(wd, total_bits, bit_pos, kp[2], open_chain, open_st, lsh, r_mask, use_weyl16);
                        tg_b_col[(kb0 + 3u) * 34u] = sioq_m3_trellis_step_val(wd, total_bits, bit_pos, kp[3], open_chain, open_st, lsh, r_mask, use_weyl16);
                    }
                    sioq_m3_stage_trellis_a_k32(A, src_rows, rem_m, params.K, k_base + (q << 5u), lane, tg_a);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    #pragma unroll
                    for (uint ks = 0u; ks < 32u; ks += 8u) {
                        simdgroup_matrix<half, 8, 8> A0, A1;
                        simdgroup_load(A0, tg_a + 0u * 34u + ks, 34u, ulong2(0, 0), false);
                        simdgroup_load(A1, tg_a + 8u * 34u + ks, 34u, ulong2(0, 0), false);
                        #pragma unroll
                        for (uint ni = 0u; ni < 4u; ++ni) {
                            simdgroup_matrix<half, 8, 8> B;
                            simdgroup_load(B, tg_b + ks * 34u + ni * 8u, 34u, ulong2(0, 0), false);
                            simdgroup_multiply_accumulate(H[0][ni], A0, B, H[0][ni]);
                            simdgroup_multiply_accumulate(H[1][ni], A1, B, H[1][ni]);
                        }
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }

                #pragma unroll
                for (uint mi = 0u; mi < 2u; ++mi) {
                    #pragma unroll
                    for (uint ni = 0u; ni < 4u; ++ni) {
                        simdgroup_store(H[mi][ni], tg_sg_h + (mi * 8u) * 32u + ni * 8u, 32u, ulong2(0, 0), false);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint r = 0u; r < rem_m; ++r) {
                    C_reg[r] = fma(sc, tg_sg_h[r * 32u + lane], C_reg[r]);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < rem_m; ++r) {
            tg_partials[sgi * 512u + r * 32u + lane] = C_reg[r];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgi == 0u) {
            const uint col_global = n_base + lane;
            if (col_global < params.N) {
                for (uint r = 0u; r < rem_m; ++r) {
                    const uint elem = r * 32u + lane;
                    const float tot = (tg_partials[0u * 512u + elem] + tg_partials[1u * 512u + elem]) +
                                      (tg_partials[2u * 512u + elem] + tg_partials[3u * 512u + elem]);
                    const uint assign_idx = job.token_offset + blk_base + r;
                    C_out[ulong(assign_idx) * ulong(params.N) + ulong(col_global)] = tot * grouped_weights[assign_idx];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void sioq_m3_trellis_moe_indirect(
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
    alignas(16) threadgroup half tg_b[4u * 32u * 34u];
    alignas(16) threadgroup half tg_a[4u * 16u * 34u];
    const bool open_chain = (params.flags & SIOQ_M3_FLAG_OPEN_CHAIN) != 0u;
    const uint rq4 = (params.rate_q4 >= 6u && params.rate_q4 <= 20u) ? params.rate_q4 : 12u;
    sioq_m3_trellis_moe_rt_impl(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, rq4, open_chain, false, tg_b, tg_a, tgid, sgi, lane);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void sioq_m3_trellis_moe_mixed(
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
    if (te.sub_tier != SIOQ_M3_TIER_TRELLIS_RING128 && te.sub_tier != SIOQ_M3_TIER_TRELLIS_OPEN_SEG) return;
    alignas(16) threadgroup half tg_b[4u * 32u * 34u];
    alignas(16) threadgroup half tg_a[4u * 16u * 34u];
    const bool open_chain = (te.sub_tier == SIOQ_M3_TIER_TRELLIS_OPEN_SEG);
    const uint rq4 = (te.rate_q4 >= 6u && te.rate_q4 <= 20u) ? uint(te.rate_q4) : 12u;
    sioq_m3_trellis_moe_rt_impl(A, W_bank, tile_scales_bank, jobs, grouped_rows, grouped_weights, C_out, open_seeds_bank, params, rq4, open_chain, true, tg_b, tg_a, tgid, sgi, lane, tier_table);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void sioq_m3_trellis_moe_dual_mixed(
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
    const uint n_tiles_one = (params.N + 31u) >> 5u;
    const bool is_up       = (tgid.x >= n_tiles_one);
    const uint local_nt    = is_up ? (tgid.x - n_tiles_one) : tgid.x;
    device const SioqExpertTierEntry* tt = is_up ? tier_up : tier_gate;
    const SioqExpertTierEntry te = tt[job.expert_id];
    if (te.sub_tier != SIOQ_M3_TIER_TRELLIS_RING128 && te.sub_tier != SIOQ_M3_TIER_TRELLIS_OPEN_SEG) return;
    alignas(16) threadgroup half tg_b[4u * 32u * 34u];
    alignas(16) threadgroup half tg_a[4u * 16u * 34u];
    const uint3 ltg      = uint3(local_nt, tgid.y, tgid.z);
    device const half*   A_p = is_up ? A_up       : A_gate;
    device const uint*   W_p = is_up ? W_up       : W_gate;
    device const half*   S_p = is_up ? scale_up   : scale_gate;
    device const ushort* O_p = is_up ? seeds_up   : seeds_gate;
    device float*        C_p = is_up ? C_up       : C_gate;
    const bool open_chain = (te.sub_tier == SIOQ_M3_TIER_TRELLIS_OPEN_SEG);
    const uint rq4 = (te.rate_q4 >= 6u && te.rate_q4 <= 20u) ? uint(te.rate_q4) : 12u;
    sioq_m3_trellis_moe_rt_impl(A_p, W_p, S_p, jobs, grouped_rows, grouped_weights, C_p, O_p, params, rq4, open_chain, true, tg_b, tg_a, ltg, sgi, lane, tt);
}
