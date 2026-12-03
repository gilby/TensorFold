// Direct TFQ5 v5 (.tffp5) and FITQ v1.0 (.fitq) DeepSeek-V4.1-Flash MoE Metal kernels.
// Supports grouped-expert decode (R=1..16) and batched/NAX prefill (R>16) on Apple Silicon.
#include <metal_stdlib>
using namespace metal;

#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
typedef metal::extents<int32_t, dynamic_extent, dynamic_extent> ExtDE2;
typedef tensor<threadgroup half,    ExtDE2, tensor_inline> TgHalf2D;
typedef tensor<threadgroup int8_t,  ExtDE2, tensor_inline> TgInt8_2D;
typedef tensor<threadgroup float,   ExtDE2, tensor_inline> TgFloat2D;
typedef tensor<threadgroup int32_t, ExtDE2, tensor_inline> TgInt2D;
#endif

#define TFQ_UNROLL _Pragma("clang loop unroll(full)")

// ============================================================================
// Common tile-builder for grouped MoE indirect dispatch
// ============================================================================

struct Dsv41ExtTileArgs {
    uint grid_x_up;
    uint grid_x_down;
    uint tile_r;
    uint max_tiles;
};

[[kernel, max_total_threads_per_threadgroup(32)]]
void tf_dsv41_ext_make_tiles(
    device const uint*       slots        [[buffer(0)]],
    device const uint*       nslots       [[buffer(1)]],
    device uint4*            tiles        [[buffer(2)]],
    device uint*             indirect_buf [[buffer(3)]],
    constant Dsv41ExtTileArgs& a          [[buffer(4)]],
    uint                     tid          [[thread_index_in_simdgroup]])
{
    if (tid != 0u) return;
    const uint ns = nslots[0];
    const uint tile_r = (a.tile_r != 0u) ? a.tile_r : 32u;
    uint n = 0u;
    for (uint s = 0u; s < ns; ++s) {
        const uint e     = slots[3u * s + 0u];
        const uint first = slots[3u * s + 1u];
        const uint cnt   = slots[3u * s + 2u];
        for (uint r = 0u; r < cnt; r += tile_r) {
            if (n < a.max_tiles) {
                tiles[1u + n] = uint4(e, first + r, min(tile_r, cnt - r), 0u);
            }
            ++n;
        }
    }
    const uint clamped = min(n, a.max_tiles);
    tiles[0] = uint4(clamped, 0u, 0u, 0u);
    // [0..3]: up indirect args; [4..7]: down indirect args; [8..11]: rot_quant_act indirect args (tile_r, clamped, 1)
    indirect_buf[0] = a.grid_x_up;
    indirect_buf[1] = clamped;
    indirect_buf[2] = 1u;
    indirect_buf[3] = 0u;
    indirect_buf[4] = a.grid_x_down;
    indirect_buf[5] = clamped;
    indirect_buf[6] = 1u;
    indirect_buf[7] = 0u;
    indirect_buf[8] = tile_r;
    indirect_buf[9] = clamped;
    indirect_buf[10] = 1u;
    indirect_buf[11] = 0u;
}

// ============================================================================
// Part 1: Direct TFQ5 v5 (.tffp5) Grouped MoE Kernels
// ============================================================================

struct Dsv41Tfq5ExpertMeta {
    ulong gate_word_off, up_word_off, down_word_off;
    uint  gate_sc_off, up_sc_off, down_sc_off;
    uint  gate_su_off, gate_sv_off, up_su_off, up_sv_off, down_su_off, down_sv_off;
    uint  gate_rate_x2, up_rate_x2, down_rate_x2, flags;
    uint  pad0;
};

struct Dsv41Tfq5MoeArgs {
    uint  dims;
    uint  inter;
    uint  experts;
    uint  topk;
    float swiglu_limit;
    uint  pad0, pad1, pad2;
};

inline void dsv41_tfq5_fwht128_simd4(thread float4& v, uint lane) {
    TFQ_UNROLL
    for (ushort d = 1; d <= 16; d <<= 1) {
        const float ox = simd_shuffle_xor(v.x, d);
        const float oy = simd_shuffle_xor(v.y, d);
        const float oz = simd_shuffle_xor(v.z, d);
        const float ow = simd_shuffle_xor(v.w, d);
        const bool lo = (lane & d) == 0u;
        v.x = lo ? (v.x + ox) : (ox - v.x);
        v.y = lo ? (v.y + oy) : (oy - v.y);
        v.z = lo ? (v.z + oz) : (oz - v.z);
        v.w = lo ? (v.w + ow) : (ow - v.w);
    }
    const float a0 = v.x + v.y, b0 = v.x - v.y;
    const float a1 = v.z + v.w, b1 = v.z - v.w;
    constexpr float inv = 0.08838834764831845f; // 1 / sqrt(128)
    v = float4((a0 + a1) * inv, (b0 + b1) * inv, (a0 - a1) * inv, (b0 - b1) * inv);
}

inline float4 dsv41_tfq5_mul_h4(float4 v, const device half* vec, uint base_off, uint col, bool enabled) {
    if (!enabled) return v;
    const half4 h = *reinterpret_cast<const device half4*>(vec + base_off + col);
    return v * float4(h);
}

inline float dsv41_clamped_swiglu(float g, float u, float limit) {
    if (limit > 0.0f) {
        g = min(g, limit);
        u = clamp(u, -limit, limit);
    }
    return metal::precise::divide(g, 1.0f + metal::precise::exp(-g)) * u;
}

template <uint RATE_X2>
inline uint dsv41_tfq5_vw(const device uint* tw, uint idx) {
    constexpr uint nwords = 4u * RATE_X2;
    if (idx == 0u) return 0x5A5Au;
    return (idx <= nwords) ? tw[idx - 1u] : 0u;
}

template <uint RATE_X2, uint RB>
inline void dsv41_tfq5_block_accum_rb(
    const device uint* blk_w,
    float fsc,
    constant half* lut2048,
    const threadgroup float* s_xrot, // [RB][128]
    uint rb_n,
    uint sg,
    uint lane,
    thread float* acc_lo,
    thread float* acc_hi)
{
    constexpr uint tw = 4u * RATE_X2;
    constexpr uint k_even = RATE_X2 >> 1;
    constexpr uint k_odd = (RATE_X2 + 1u) >> 1;
    const uint t = lane & 3u;
    const uint b0 = 16u + 4u * lane * RATE_X2 + k_even;
    const uint widx = b0 >> 5;
    const uint off = b0 & 31u;

    float blo[RB], bhi[RB];
    TFQ_UNROLL
    for (uint r = 0u; r < RB; ++r) { blo[r] = 0.0f; bhi[r] = 0.0f; }

    TFQ_UNROLL
    for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
        const device uint* tw_ptr = blk_w + (8u * tc8 + sg) * tw;
        const uint t0 = dsv41_tfq5_vw<RATE_X2>(tw_ptr, widx);
        const uint t1 = dsv41_tfq5_vw<RATE_X2>(tw_ptr, widx + 1u);
        const uint t2 = dsv41_tfq5_vw<RATE_X2>(tw_ptr, widx + 2u);
        const ulong hi = (ulong(t0) << 32) | ulong(t1);
        const ulong bits = off ? ((hi << off) | (ulong(t2) >> (32u - off))) : hi;
        half w[8];
        TFQ_UNROLL
        for (uint pair = 0u; pair < 4u; ++pair) {
            const uint s_e = uint((bits >> (48u - pair * RATE_X2)) & 0xFFFFul);
            const uint s_o = uint((bits >> (48u - pair * RATE_X2 - k_odd)) & 0xFFFFul);
            w[2u * pair]      = lut2048[(s_e * 0x61C88647u) >> 21];
            w[2u * pair + 1u] = lut2048[(s_o * 0x61C88647u) >> 21];
        }
        const uint x_col = tc8 * 16u + 2u * t;
        TFQ_UNROLL
        for (uint r = 0u; r < RB; ++r) {
            if (r < rb_n) {
                const threadgroup float* xp = s_xrot + r * 128u + x_col;
                const float2 x01 = *reinterpret_cast<const threadgroup float2*>(xp);
                const float2 x89 = *reinterpret_cast<const threadgroup float2*>(xp + 8u);
                blo[r] = fma(float(w[3]), x89.y, fma(float(w[2]), x89.x, fma(float(w[1]), x01.y, fma(float(w[0]), x01.x, blo[r]))));
                bhi[r] = fma(float(w[7]), x89.y, fma(float(w[6]), x89.x, fma(float(w[5]), x01.y, fma(float(w[4]), x01.x, bhi[r]))));
            }
        }
    }
    TFQ_UNROLL
    for (uint r = 0u; r < RB; ++r) {
        acc_lo[r] = fma(blo[r], fsc, acc_lo[r]);
        acc_hi[r] = fma(bhi[r], fsc, acc_hi[r]);
    }
}

template <uint RB>
inline void dsv41_tfq5_block_dispatch_rb(
    uint rate_x2, const device uint* row_w, uint bc, float fsc, constant half* lut2048,
    const threadgroup float* s_xrot, uint rb_n, uint sg, uint lane,
    thread float* acc_lo, thread float* acc_hi)
{
    const device uint* blk_w = row_w + ulong(bc) * (256ul * rate_x2);
    switch (rate_x2) {
        case 3u:  dsv41_tfq5_block_accum_rb<3,  RB>(blk_w, fsc, lut2048, s_xrot, rb_n, sg, lane, acc_lo, acc_hi); break;
        case 4u:  dsv41_tfq5_block_accum_rb<4,  RB>(blk_w, fsc, lut2048, s_xrot, rb_n, sg, lane, acc_lo, acc_hi); break;
        case 5u:  dsv41_tfq5_block_accum_rb<5,  RB>(blk_w, fsc, lut2048, s_xrot, rb_n, sg, lane, acc_lo, acc_hi); break;
        case 6u:  dsv41_tfq5_block_accum_rb<6,  RB>(blk_w, fsc, lut2048, s_xrot, rb_n, sg, lane, acc_lo, acc_hi); break;
        case 7u:  dsv41_tfq5_block_accum_rb<7,  RB>(blk_w, fsc, lut2048, s_xrot, rb_n, sg, lane, acc_lo, acc_hi); break;
        case 8u:  dsv41_tfq5_block_accum_rb<8,  RB>(blk_w, fsc, lut2048, s_xrot, rb_n, sg, lane, acc_lo, acc_hi); break;
        case 9u:  dsv41_tfq5_block_accum_rb<9,  RB>(blk_w, fsc, lut2048, s_xrot, rb_n, sg, lane, acc_lo, acc_hi); break;
        case 10u: dsv41_tfq5_block_accum_rb<10, RB>(blk_w, fsc, lut2048, s_xrot, rb_n, sg, lane, acc_lo, acc_hi); break;
        default: break;
    }
}

// Grouped TFQ5 MoE gate+up+SwiGLU (handles RB=4 tokens per pass per expert tile).
[[kernel, max_total_threads_per_threadgroup(256)]]
void tf_dsv41_tfq5_moe_up(
    const device uint*                 words   [[buffer(0)]],
    const device half*                 scales  [[buffer(1)]],
    const device half*                 su_sv   [[buffer(2)]],
    const device Dsv41Tfq5ExpertMeta*  metas   [[buffer(3)]],
    constant half*                     lut2048 [[buffer(4)]],
    const device bfloat*               X       [[buffer(5)]],
    const device uint4*                tiles   [[buffer(6)]],
    const device uint*                 pairs   [[buffer(7)]],
    device bfloat*                     act_out [[buffer(8)]],
    constant Dsv41Tfq5MoeArgs&         a       [[buffer(9)]],
    uint                               sg      [[simdgroup_index_in_threadgroup]],
    uint                               lane    [[thread_index_in_simdgroup]],
    uint2                              tg      [[threadgroup_position_in_grid]])
{
    const uint br = tg.x;
    const uint tile_idx = tg.y;
    if (tile_idx >= tiles[0].x) return;
    const uint4 tile = tiles[1u + tile_idx];
    const uint eid   = tile.x;
    const uint first = tile.y;
    const uint nr    = tile.z;
    if (eid >= a.experts || nr == 0u || br * 128u >= a.inter) return;

    const Dsv41Tfq5ExpertMeta em = metas[eid];
    const uint nbc = a.dims >> 7;
    const bool g_has_su = (em.flags & 1u) != 0u, g_has_sv = (em.flags & 2u) != 0u;
    const bool u_has_su = (em.flags & 4u) != 0u, u_has_sv = (em.flags & 8u) != 0u;
    const bool same_su = (!g_has_su && !u_has_su) || (g_has_su && u_has_su && em.gate_su_off == em.up_su_off);

    const device uint* g_row_w  = words  + em.gate_word_off + ulong(br) * nbc * (256ul * em.gate_rate_x2);
    const device uint* u_row_w  = words  + em.up_word_off   + ulong(br) * nbc * (256ul * em.up_rate_x2);
    const device half* g_row_sc = scales + em.gate_sc_off   + ulong(br) * nbc;
    const device half* u_row_sc = scales + em.up_sc_off     + ulong(br) * nbc;

    constexpr uint RB = 4u;
    threadgroup float s_xg[RB * 128];
    threadgroup float s_xu[RB * 128];
    threadgroup float s_yg[RB * 128];
    threadgroup float s_yu[RB * 128];

    const uint g_row = lane >> 2, t = lane & 3u;

    for (uint r0 = 0u; r0 < nr; r0 += RB) {
        const uint rb_n = min(RB, nr - r0);
        uint src_rows[RB];
        TFQ_UNROLL
        for (uint r = 0u; r < RB; ++r) {
            src_rows[r] = (r < rb_n) ? (pairs[first + r0 + r] / a.topk) : 0u;
        }

        float glo[RB], ghi[RB], ulo[RB], uhi[RB];
        TFQ_UNROLL
        for (uint r = 0u; r < RB; ++r) { glo[r] = 0.0f; ghi[r] = 0.0f; ulo[r] = 0.0f; uhi[r] = 0.0f; }

        for (uint bc = 0u; bc < nbc; ++bc) {
            if (sg < rb_n) {
                const uint col = bc * 128u + lane * 4u;
                const device bfloat* xp = X + ulong(src_rows[sg]) * a.dims + col;
                float4 vx = float4(float(xp[0]), float(xp[1]), float(xp[2]), float(xp[3]));
                vx = dsv41_tfq5_mul_h4(vx, su_sv, em.gate_su_off, col, g_has_su);
                dsv41_tfq5_fwht128_simd4(vx, lane);
                *reinterpret_cast<threadgroup float4*>(s_xg + sg * 128u + lane * 4u) = vx;
            } else if (!same_su && sg >= 4u && (sg - 4u) < rb_n) {
                const uint r = sg - 4u;
                const uint col = bc * 128u + lane * 4u;
                const device bfloat* xp = X + ulong(src_rows[r]) * a.dims + col;
                float4 vx = float4(float(xp[0]), float(xp[1]), float(xp[2]), float(xp[3]));
                vx = dsv41_tfq5_mul_h4(vx, su_sv, em.up_su_off, col, u_has_su);
                dsv41_tfq5_fwht128_simd4(vx, lane);
                *reinterpret_cast<threadgroup float4*>(s_xu + r * 128u + lane * 4u) = vx;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            dsv41_tfq5_block_dispatch_rb<RB>(em.gate_rate_x2, g_row_w, bc, float(g_row_sc[bc]), lut2048, s_xg, rb_n, sg, lane, glo, ghi);
            const threadgroup float* xu_ptr = same_su ? s_xg : s_xu;
            dsv41_tfq5_block_dispatch_rb<RB>(em.up_rate_x2, u_row_w, bc, float(u_row_sc[bc]), lut2048, xu_ptr, rb_n, sg, lane, ulo, uhi);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        TFQ_UNROLL
        for (uint r = 0u; r < RB; ++r) {
            glo[r] += simd_shuffle_xor(glo[r], ushort(1)); glo[r] += simd_shuffle_xor(glo[r], ushort(2));
            ghi[r] += simd_shuffle_xor(ghi[r], ushort(1)); ghi[r] += simd_shuffle_xor(ghi[r], ushort(2));
            ulo[r] += simd_shuffle_xor(ulo[r], ushort(1)); ulo[r] += simd_shuffle_xor(ulo[r], ushort(2));
            uhi[r] += simd_shuffle_xor(uhi[r], ushort(1)); uhi[r] += simd_shuffle_xor(uhi[r], ushort(2));
            if (t == 0u && r < rb_n) {
                s_yg[r * 128u + sg * 16u + g_row]      = glo[r];
                s_yg[r * 128u + sg * 16u + g_row + 8u] = ghi[r];
                s_yu[r * 128u + sg * 16u + g_row]      = ulo[r];
                s_yu[r * 128u + sg * 16u + g_row + 8u] = uhi[r];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg < rb_n) {
            float4 vg = *reinterpret_cast<const threadgroup float4*>(s_yg + sg * 128u + lane * 4u);
            float4 vu = *reinterpret_cast<const threadgroup float4*>(s_yu + sg * 128u + lane * 4u);
            dsv41_tfq5_fwht128_simd4(vg, lane);
            dsv41_tfq5_fwht128_simd4(vu, lane);
            const uint col = br * 128u + lane * 4u;
            vg = dsv41_tfq5_mul_h4(vg, su_sv, em.gate_sv_off, col, g_has_sv);
            vu = dsv41_tfq5_mul_h4(vu, su_sv, em.up_sv_off, col, u_has_sv);
            const uint pos = first + r0 + sg;
            device bfloat* dst = act_out + ulong(pos) * a.inter + col;
            dst[0] = bfloat(dsv41_clamped_swiglu(vg.x, vu.x, a.swiglu_limit));
            dst[1] = bfloat(dsv41_clamped_swiglu(vg.y, vu.y, a.swiglu_limit));
            dst[2] = bfloat(dsv41_clamped_swiglu(vg.z, vu.z, a.swiglu_limit));
            dst[3] = bfloat(dsv41_clamped_swiglu(vg.w, vu.w, a.swiglu_limit));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Grouped TFQ5 MoE down projection + routing weight multiply -> eout_bf16[pos, dims].
[[kernel, max_total_threads_per_threadgroup(256)]]
void tf_dsv41_tfq5_moe_down(
    const device uint*                 words     [[buffer(0)]],
    const device half*                 scales    [[buffer(1)]],
    const device half*                 su_sv     [[buffer(2)]],
    const device Dsv41Tfq5ExpertMeta*  metas     [[buffer(3)]],
    constant half*                     lut2048   [[buffer(4)]],
    const device bfloat*               act_in    [[buffer(5)]],
    const device uint4*                tiles     [[buffer(6)]],
    const device uint*                 pairs     [[buffer(7)]],
    const device float*                route_wts [[buffer(8)]],
    device bfloat*                     eout_bf16 [[buffer(9)]],
    constant Dsv41Tfq5MoeArgs&         a         [[buffer(10)]],
    uint                               sg        [[simdgroup_index_in_threadgroup]],
    uint                               lane      [[thread_index_in_simdgroup]],
    uint2                              tg        [[threadgroup_position_in_grid]])
{
    const uint br = tg.x;
    const uint tile_idx = tg.y;
    if (tile_idx >= tiles[0].x) return;
    const uint4 tile = tiles[1u + tile_idx];
    const uint eid   = tile.x;
    const uint first = tile.y;
    const uint nr    = tile.z;
    if (eid >= a.experts || nr == 0u || br * 128u >= a.dims) return;

    const Dsv41Tfq5ExpertMeta em = metas[eid];
    const uint nbc = a.inter >> 7;
    const bool d_has_su = (em.flags & 16u) != 0u, d_has_sv = (em.flags & 32u) != 0u;

    const device uint* d_row_w  = words  + em.down_word_off + ulong(br) * nbc * (256ul * em.down_rate_x2);
    const device half* d_row_sc = scales + em.down_sc_off   + ulong(br) * nbc;

    constexpr uint RB = 4u;
    threadgroup float s_xrot[RB * 128];
    threadgroup float s_yrot[RB * 128];

    const uint g_row = lane >> 2, t = lane & 3u;

    for (uint r0 = 0u; r0 < nr; r0 += RB) {
        const uint rb_n = min(RB, nr - r0);
        float acc_lo[RB], acc_hi[RB];
        TFQ_UNROLL
        for (uint r = 0u; r < RB; ++r) { acc_lo[r] = 0.0f; acc_hi[r] = 0.0f; }

        for (uint bc = 0u; bc < nbc; ++bc) {
            if (sg < rb_n) {
                const uint col = bc * 128u + lane * 4u;
                const uint pos = first + r0 + sg;
                const device bfloat* ap = act_in + ulong(pos) * a.inter + col;
                float4 vx = float4(float(ap[0]), float(ap[1]), float(ap[2]), float(ap[3]));
                vx = dsv41_tfq5_mul_h4(vx, su_sv, em.down_su_off, col, d_has_su);
                dsv41_tfq5_fwht128_simd4(vx, lane);
                *reinterpret_cast<threadgroup float4*>(s_xrot + sg * 128u + lane * 4u) = vx;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            dsv41_tfq5_block_dispatch_rb<RB>(em.down_rate_x2, d_row_w, bc, float(d_row_sc[bc]), lut2048, s_xrot, rb_n, sg, lane, acc_lo, acc_hi);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        TFQ_UNROLL
        for (uint r = 0u; r < RB; ++r) {
            acc_lo[r] += simd_shuffle_xor(acc_lo[r], ushort(1)); acc_lo[r] += simd_shuffle_xor(acc_lo[r], ushort(2));
            acc_hi[r] += simd_shuffle_xor(acc_hi[r], ushort(1)); acc_hi[r] += simd_shuffle_xor(acc_hi[r], ushort(2));
            if (t == 0u && r < rb_n) {
                s_yrot[r * 128u + sg * 16u + g_row]      = acc_lo[r];
                s_yrot[r * 128u + sg * 16u + g_row + 8u] = acc_hi[r];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg < rb_n) {
            float4 vy = *reinterpret_cast<const threadgroup float4*>(s_yrot + sg * 128u + lane * 4u);
            dsv41_tfq5_fwht128_simd4(vy, lane);
            const uint col = br * 128u + lane * 4u;
            vy = dsv41_tfq5_mul_h4(vy, su_sv, em.down_sv_off, col, d_has_sv);
            const uint pos = first + r0 + sg;
            const float rw = route_wts[pairs[pos]];
            vy *= rw;
            device bfloat* dst = eout_bf16 + ulong(pos) * a.dims + col;
            dst[0] = bfloat(vy.x);
            dst[1] = bfloat(vy.y);
            dst[2] = bfloat(vy.z);
            dst[3] = bfloat(vy.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#if __METAL_VERSION__ >= 400
// M5 NAX FP16 prefill kernels for TFQ5 MoE (BM=32, BN=128 per threadgroup, 8 simdgroups -> 32x16 per sg).
template <uint RATE_X2>
inline void dsv41_tfq5_nax_decode_tile16(
    const device uint* tw_ptr, constant half* lut2048,
    threadgroup half* w16, uint lane)
{
    constexpr uint k_even = RATE_X2 >> 1;
    constexpr uint k_odd  = (RATE_X2 + 1u) >> 1;
    const uint b0 = 16u + 4u * lane * RATE_X2 + k_even;
    const uint widx = b0 >> 5;
    const uint off  = b0 & 31u;
    const uint t0 = dsv41_tfq5_vw<RATE_X2>(tw_ptr, widx);
    const uint t1 = dsv41_tfq5_vw<RATE_X2>(tw_ptr, widx + 1u);
    const uint t2 = dsv41_tfq5_vw<RATE_X2>(tw_ptr, widx + 2u);
    const ulong hi = (ulong(t0) << 32) | ulong(t1);
    const ulong bits = off ? ((hi << off) | (ulong(t2) >> (32u - off))) : hi;
    const uint t = lane & 3u;
    const uint g = lane >> 2;
    TFQ_UNROLL
    for (uint pair = 0u; pair < 4u; ++pair) {
        const uint s_e = uint((bits >> (48u - pair * RATE_X2)) & 0xFFFFul);
        const uint s_o = uint((bits >> (48u - pair * RATE_X2 - k_odd)) & 0xFFFFul);
        const uint n0 = 2u * pair;
        const uint n1 = n0 + 1u;
        const uint out0 = g + 8u * (n0 >> 2);
        const uint in0  = 2u * t + (n0 & 1u) + 8u * ((n0 >> 1) & 1u);
        const uint out1 = g + 8u * (n1 >> 2);
        const uint in1  = 2u * t + (n1 & 1u) + 8u * ((n1 >> 1) & 1u);
        // Stored transposed [16_K][16_N] for NAX A[32,16] * B[16,16] -> C[32,16]
        w16[in0 * 16u + out0] = lut2048[(s_e * 0x61C88647u) >> 21];
        w16[in1 * 16u + out1] = lut2048[(s_o * 0x61C88647u) >> 21];
    }
}

inline void dsv41_tfq5_nax_decode_tile16_dyn(
    uint rate_x2, const device uint* blk_w, uint tc8, uint sg,
    constant half* lut2048, threadgroup half* w16, uint lane)
{
    const uint tw = 4u * rate_x2;
    const device uint* tw_ptr = blk_w + (8u * tc8 + sg) * tw;
    switch (rate_x2) {
        case 3u:  dsv41_tfq5_nax_decode_tile16<3>(tw_ptr,  lut2048, w16, lane); break;
        case 4u:  dsv41_tfq5_nax_decode_tile16<4>(tw_ptr,  lut2048, w16, lane); break;
        case 5u:  dsv41_tfq5_nax_decode_tile16<5>(tw_ptr,  lut2048, w16, lane); break;
        case 6u:  dsv41_tfq5_nax_decode_tile16<6>(tw_ptr,  lut2048, w16, lane); break;
        case 7u:  dsv41_tfq5_nax_decode_tile16<7>(tw_ptr,  lut2048, w16, lane); break;
        case 8u:  dsv41_tfq5_nax_decode_tile16<8>(tw_ptr,  lut2048, w16, lane); break;
        case 9u:  dsv41_tfq5_nax_decode_tile16<9>(tw_ptr,  lut2048, w16, lane); break;
        case 10u: dsv41_tfq5_nax_decode_tile16<10>(tw_ptr, lut2048, w16, lane); break;
        default: break;
    }
}

union Tfq5NaxSm {
    struct {
        half x[32 * 128];      // 8 KiB
        half w16[8 * 256];     // 4 KiB
        float acc_g[32 * 128]; // 16 KiB -> total 28 KiB!
    } st;
};

[[kernel, max_total_threads_per_threadgroup(256)]]
void tf_dsv41_tfq5_moe_pf_up(
    const device uint*                 words   [[buffer(0)]],
    const device half*                 scales  [[buffer(1)]],
    const device half*                 su_sv   [[buffer(2)]],
    const device Dsv41Tfq5ExpertMeta*  metas   [[buffer(3)]],
    constant half*                     lut2048 [[buffer(4)]],
    const device bfloat*               X       [[buffer(5)]],
    const device uint4*                tiles   [[buffer(6)]],
    const device uint*                 pairs   [[buffer(7)]],
    device bfloat*                     act_out [[buffer(8)]],
    constant Dsv41Tfq5MoeArgs&         a       [[buffer(9)]],
    uint                               sg      [[simdgroup_index_in_threadgroup]],
    uint                               lane    [[thread_index_in_simdgroup]],
    uint2                              tg      [[threadgroup_position_in_grid]])
{
    const uint br = tg.x;
    const uint tile_idx = tg.y;
    if (tile_idx >= tiles[0].x) return;
    const uint4 tile = tiles[1u + tile_idx];
    const uint eid   = tile.x;
    const uint first = tile.y;
    const uint nr    = min(tile.z, 32u);
    if (eid >= a.experts || nr == 0u || br * 128u >= a.inter) return;

    const Dsv41Tfq5ExpertMeta em = metas[eid];
    const uint nbc = a.dims >> 7;
    const bool g_has_su = (em.flags & 1u) != 0u, g_has_sv = (em.flags & 2u) != 0u;
    const bool u_has_su = (em.flags & 4u) != 0u, u_has_sv = (em.flags & 8u) != 0u;
    const bool same_su = (!g_has_su && !u_has_su) || (g_has_su && u_has_su && em.gate_su_off == em.up_su_off);

    const device uint* g_row_w  = words  + em.gate_word_off + ulong(br) * nbc * (256ul * em.gate_rate_x2);
    const device uint* u_row_w  = words  + em.up_word_off   + ulong(br) * nbc * (256ul * em.up_rate_x2);
    const device half* g_row_sc = scales + em.gate_sc_off   + ulong(br) * nbc;
    const device half* u_row_sc = scales + em.up_sc_off     + ulong(br) * nbc;

    threadgroup Tfq5NaxSm sm;

    TgHalf2D  tA_all((metal::__tensor_detail::__tensor_data_handle_t<threadgroup half>)sm.st.x, ExtDE2(128, 32));
    TgHalf2D  tB((metal::__tensor_detail::__tensor_data_handle_t<threadgroup half>)(sm.st.w16 + sg * 256u), ExtDE2(16, 16));
    TgFloat2D tg_g((metal::__tensor_detail::__tensor_data_handle_t<threadgroup float>)sm.st.acc_g, ExtDE2(128, 32));
    auto a_s0 = tA_all.slice(0, 0);

    constexpr auto desc = matmul2d_descriptor(32, 16, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> mm;
    auto acc_g = mm.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a_s0)>, TgHalf2D, float>();
    auto acc_u = mm.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a_s0)>, TgHalf2D, float>();
    TFQ_UNROLL for (short i = 0; i < acc_g.get_capacity(); ++i) {
        if (acc_g.is_valid_element(i)) acc_g[i] = 0.0f;
        if (acc_u.is_valid_element(i)) acc_u[i] = 0.0f;
    }

    for (uint bc = 0u; bc < nbc; ++bc) {
        // Load & FWHT-128 X for gate (32 rows across 8 simdgroups -> 4 rows/sg)
        TFQ_UNROLL
        for (uint k = 0u; k < 4u; ++k) {
            const uint r = sg + 8u * k;
            float4 vx = float4(0.0f);
            if (r < nr) {
                const uint src = pairs[first + r] / a.topk;
                const uint col = bc * 128u + lane * 4u;
                const device bfloat* xp = X + ulong(src) * a.dims + col;
                vx = float4(float(xp[0]), float(xp[1]), float(xp[2]), float(xp[3]));
                vx = dsv41_tfq5_mul_h4(vx, su_sv, em.gate_su_off, col, g_has_su);
                dsv41_tfq5_fwht128_simd4(vx, lane);
            }
            *reinterpret_cast<threadgroup half4*>(sm.st.x + r * 128u + lane * 4u) = half4(vx);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Gate NAX matmul across 8 tc8 tiles
        auto part_g = mm.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a_s0)>, TgHalf2D, float>();
        TFQ_UNROLL for (short i = 0; i < part_g.get_capacity(); ++i) if (part_g.is_valid_element(i)) part_g[i] = 0.0f;
        const device uint* g_blk = g_row_w + ulong(bc) * (256ul * em.gate_rate_x2);
        const float g_sc = float(g_row_sc[bc]);
        TFQ_UNROLL
        for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            dsv41_tfq5_nax_decode_tile16_dyn(em.gate_rate_x2, g_blk, tc8, sg, lut2048, sm.st.w16 + sg * 256u, lane);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            auto a_s = tA_all.slice(int(tc8 * 16u), 0);
            mm.run(a_s, tB, part_g);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        TFQ_UNROLL for (short i = 0; i < acc_g.get_capacity(); ++i) {
            if (acc_g.is_valid_element(i)) acc_g[i] = fma(g_sc, part_g[i], acc_g[i]);
        }

        // If !same_su, reload X with up_su
        if (!same_su) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            TFQ_UNROLL
            for (uint k = 0u; k < 4u; ++k) {
                const uint r = sg + 8u * k;
                float4 vx = float4(0.0f);
                if (r < nr) {
                    const uint src = pairs[first + r] / a.topk;
                    const uint col = bc * 128u + lane * 4u;
                    const device bfloat* xp = X + ulong(src) * a.dims + col;
                    vx = float4(float(xp[0]), float(xp[1]), float(xp[2]), float(xp[3]));
                    vx = dsv41_tfq5_mul_h4(vx, su_sv, em.up_su_off, col, u_has_su);
                    dsv41_tfq5_fwht128_simd4(vx, lane);
                }
                *reinterpret_cast<threadgroup half4*>(sm.st.x + r * 128u + lane * 4u) = half4(vx);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Up NAX matmul across 8 tc8 tiles
        auto part_u = mm.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a_s0)>, TgHalf2D, float>();
        TFQ_UNROLL for (short i = 0; i < part_u.get_capacity(); ++i) if (part_u.is_valid_element(i)) part_u[i] = 0.0f;
        const device uint* u_blk = u_row_w + ulong(bc) * (256ul * em.up_rate_x2);
        const float u_sc = float(u_row_sc[bc]);
        TFQ_UNROLL
        for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            dsv41_tfq5_nax_decode_tile16_dyn(em.up_rate_x2, u_blk, tc8, sg, lut2048, sm.st.w16 + sg * 256u, lane);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            auto a_s = tA_all.slice(int(tc8 * 16u), 0);
            mm.run(a_s, tB, part_u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        TFQ_UNROLL for (short i = 0; i < acc_u.get_capacity(); ++i) {
            if (acc_u.is_valid_element(i)) acc_u[i] = fma(u_sc, part_u[i], acc_u[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store acc_g [32, 128] into sm.st.acc_g (16 KiB)
    acc_g.store(tg_g.slice(int(sg * 16u), 0));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Apply inv-FWHT-128 + sv to gate in place in sm.st.acc_g
    const uint out_col = br * 128u + lane * 4u;
    TFQ_UNROLL
    for (uint k = 0u; k < 4u; ++k) {
        const uint r = sg + 8u * k;
        if (r < nr) {
            float4 vg = *reinterpret_cast<const threadgroup float4*>(sm.st.acc_g + r * 128u + lane * 4u);
            dsv41_tfq5_fwht128_simd4(vg, lane);
            vg = dsv41_tfq5_mul_h4(vg, su_sv, em.gate_sv_off, out_col, g_has_sv);
            *reinterpret_cast<threadgroup float4*>(sm.st.acc_g + r * 128u + lane * 4u) = vg;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Save gate in registers per sg (4 rows x float4 = 16 floats)
    float4 vg_reg[4];
    TFQ_UNROLL
    for (uint k = 0u; k < 4u; ++k) {
        const uint r = sg + 8u * k;
        vg_reg[k] = (r < nr) ? *reinterpret_cast<const threadgroup float4*>(sm.st.acc_g + r * 128u + lane * 4u) : float4(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Now store acc_u [32, 128] into sm.st.acc_g!
    acc_u.store(tg_g.slice(int(sg * 16u), 0));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    TFQ_UNROLL
    for (uint k = 0u; k < 4u; ++k) {
        const uint r = sg + 8u * k;
        if (r < nr) {
            float4 vu = *reinterpret_cast<const threadgroup float4*>(sm.st.acc_g + r * 128u + lane * 4u);
            dsv41_tfq5_fwht128_simd4(vu, lane);
            vu = dsv41_tfq5_mul_h4(vu, su_sv, em.up_sv_off, out_col, u_has_sv);
            const float4 vg = vg_reg[k];
            const uint pos = first + r;
            device bfloat* dst = act_out + ulong(pos) * a.inter + out_col;
            dst[0] = bfloat(dsv41_clamped_swiglu(vg.x, vu.x, a.swiglu_limit));
            dst[1] = bfloat(dsv41_clamped_swiglu(vg.y, vu.y, a.swiglu_limit));
            dst[2] = bfloat(dsv41_clamped_swiglu(vg.z, vu.z, a.swiglu_limit));
            dst[3] = bfloat(dsv41_clamped_swiglu(vg.w, vu.w, a.swiglu_limit));
        }
    }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void tf_dsv41_tfq5_moe_pf_down(
    const device uint*                 words     [[buffer(0)]],
    const device half*                 scales    [[buffer(1)]],
    const device half*                 su_sv     [[buffer(2)]],
    const device Dsv41Tfq5ExpertMeta*  metas     [[buffer(3)]],
    constant half*                     lut2048   [[buffer(4)]],
    const device bfloat*               act_in    [[buffer(5)]],
    const device uint4*                tiles     [[buffer(6)]],
    const device uint*                 pairs     [[buffer(7)]],
    const device float*                route_wts [[buffer(8)]],
    device bfloat*                     eout_bf16 [[buffer(9)]],
    constant Dsv41Tfq5MoeArgs&         a         [[buffer(10)]],
    uint                               sg        [[simdgroup_index_in_threadgroup]],
    uint                               lane      [[thread_index_in_simdgroup]],
    uint2                              tg        [[threadgroup_position_in_grid]])
{
    const uint br = tg.x;
    const uint tile_idx = tg.y;
    if (tile_idx >= tiles[0].x) return;
    const uint4 tile = tiles[1u + tile_idx];
    const uint eid   = tile.x;
    const uint first = tile.y;
    const uint nr    = min(tile.z, 32u);
    if (eid >= a.experts || nr == 0u || br * 128u >= a.dims) return;

    const Dsv41Tfq5ExpertMeta em = metas[eid];
    const uint nbc = a.inter >> 7;
    const bool d_has_su = (em.flags & 16u) != 0u, d_has_sv = (em.flags & 32u) != 0u;

    const device uint* d_row_w  = words  + em.down_word_off + ulong(br) * nbc * (256ul * em.down_rate_x2);
    const device half* d_row_sc = scales + em.down_sc_off   + ulong(br) * nbc;

    threadgroup Tfq5NaxSm sm;
    TgHalf2D  tA_all((metal::__tensor_detail::__tensor_data_handle_t<threadgroup half>)sm.st.x, ExtDE2(128, 32));
    TgHalf2D  tB((metal::__tensor_detail::__tensor_data_handle_t<threadgroup half>)(sm.st.w16 + sg * 256u), ExtDE2(16, 16));
    TgFloat2D tg_y((metal::__tensor_detail::__tensor_data_handle_t<threadgroup float>)sm.st.acc_g, ExtDE2(128, 32));
    auto a_s0 = tA_all.slice(0, 0);

    constexpr auto desc = matmul2d_descriptor(32, 16, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> mm;
    auto acc = mm.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a_s0)>, TgHalf2D, float>();
    TFQ_UNROLL for (short i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    for (uint bc = 0u; bc < nbc; ++bc) {
        TFQ_UNROLL
        for (uint k = 0u; k < 4u; ++k) {
            const uint r = sg + 8u * k;
            float4 vx = float4(0.0f);
            if (r < nr) {
                const uint pos = first + r;
                const uint col = bc * 128u + lane * 4u;
                const device bfloat* ap = act_in + ulong(pos) * a.inter + col;
                vx = dsv41_tfq5_mul_h4(float4(float(ap[0]), float(ap[1]), float(ap[2]), float(ap[3])), su_sv, em.down_su_off, col, d_has_su);
                dsv41_tfq5_fwht128_simd4(vx, lane);
            }
            *reinterpret_cast<threadgroup half4*>(sm.st.x + r * 128u + lane * 4u) = half4(vx);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto part = mm.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a_s0)>, TgHalf2D, float>();
        TFQ_UNROLL for (short i = 0; i < part.get_capacity(); ++i) if (part.is_valid_element(i)) part[i] = 0.0f;
        const device uint* d_blk = d_row_w + ulong(bc) * (256ul * em.down_rate_x2);
        const float d_sc = float(d_row_sc[bc]);
        TFQ_UNROLL
        for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            dsv41_tfq5_nax_decode_tile16_dyn(em.down_rate_x2, d_blk, tc8, sg, lut2048, sm.st.w16 + sg * 256u, lane);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            auto a_s = tA_all.slice(int(tc8 * 16u), 0);
            mm.run(a_s, tB, part);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        TFQ_UNROLL for (short i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) acc[i] = fma(d_sc, part[i], acc[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    acc.store(tg_y.slice(int(sg * 16u), 0));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint out_col = br * 128u + lane * 4u;
    TFQ_UNROLL
    for (uint k = 0u; k < 4u; ++k) {
        const uint r = sg + 8u * k;
        if (r < nr) {
            float4 vy = *reinterpret_cast<const threadgroup float4*>(sm.st.acc_g + r * 128u + lane * 4u);
            dsv41_tfq5_fwht128_simd4(vy, lane);
            vy = dsv41_tfq5_mul_h4(vy, su_sv, em.down_sv_off, out_col, d_has_sv);
            const uint pos = first + r;
            vy *= route_wts[pairs[pos]];
            device bfloat* dst = eout_bf16 + ulong(pos) * a.dims + out_col;
            dst[0] = bfloat(vy.x);
            dst[1] = bfloat(vy.y);
            dst[2] = bfloat(vy.z);
            dst[3] = bfloat(vy.w);
        }
    }
}
#endif

// ============================================================================
// Part 2: Direct FITQ v1.0 (.fitq) Grouped MoE Kernels (All 7 codes t2..t6)
// ============================================================================

struct Dsv41FitqExpertMeta {
    ulong gu_streams_word_off;   // u32 word offset into payload for gate_up streams
    ulong gu_srow_half_off;      // fp16 offset into payload for gate_up s_row [2*I]
    ulong gu_out_signs_word_off; // u32 word offset (~0ull if rot_out == 1)
    ulong gu_sign_in_word_off;   // u32 word offset (~0ull if rot_in == 1)
    ulong dn_streams_word_off;   // u32 word offset into payload for down streams
    ulong dn_srow_half_off;      // fp16 offset into payload for down s_row [D]
    ulong dn_out_signs_word_off; // u32 word offset (~0ull if rot_out == 1)
    ulong dn_sign_in_word_off;   // u32 word offset (~0ull if rot_in == 1)
    float gu_unit;
    float dn_unit;
    uint  gu_code;               // 0=t2, 1=t2p5, 2=t3, 3=t3p5, 4=t4, 5=t5, 6=t6
    uint  dn_code;
    uint  gu_rot_in;
    uint  gu_rot_out;
    uint  dn_rot_in;
    uint  dn_rot_out;
};

struct Dsv41FitqMoeArgs {
    uint  dims;
    uint  inter;
    uint  experts;
    uint  topk;
    uint  rows;
    uint  rot_in;
    float swiglu_limit;
    uint  pad0;
    ulong shared_sign_in_word_off;
};

struct Dsv41FitqActMeta {
    float scale_x; // amax / 127.0f
    int   sum_a;   // sum_j a_j
};

constant uint FITQ_SYA_K[4] = { 0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu };
constant uint FITQ_K0[4]    = { 0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u };
constant uint FITQ_K1[4]    = { 0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u };

// Code constants indexed by code_id in 0..6 (t2, t2p5, t3, t3p5, t4, t5, t6)
constant uint FITQ_W_WORDS[7] = { 16u, 20u, 24u, 28u, 32u, 40u, 48u };
constant uint FITQ_C256[7]    = { 32347u, 32347u, 32347u, 5376u, 7296u, 29312u, 28800u };

inline float fitq_sign_bit(const device uint* signs_base, ulong word_off, uint idx) {
    if (word_off == ~0ul) return 1.0f;
    const uint w = signs_base[word_off + (idx >> 5u)];
    return ((w >> (idx & 31u)) & 1u) ? -1.0f : 1.0f;
}

// Generic power-of-2 Sylvester FWHT on threadgroup float buf[block], block in {1, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096}.
// Executed cooperatively by 256 threads in the threadgroup.
inline void fitq_fwht_tg_256(threadgroup float* buf, uint block, uint tid) {
    if (block <= 1u) return;
    const uint half_b = block >> 1u;
    for (uint h = 1u; h < block; h <<= 1u) {
        const uint mask = h - 1u;
        for (uint p = tid; p < half_b; p += 256u) {
            const uint i = ((p & ~mask) << 1u) | (p & mask);
            const float a = buf[i];
            const float b = buf[i + h];
            buf[i]     = a + b;
            buf[i + h] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv = metal::precise::divide(1.0f, metal::precise::sqrt(float(block)));
    for (uint i = tid; i < block; i += 256u) {
        buf[i] *= inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// SIMDgroup-local power-of-2 Sylvester FWHT for rot_out <= 128 (32 threads, 4 elems/lane -> 128 elems max).
inline void fitq_fwht_simd_out128(thread float4& v, uint rot_out, uint lane) {
    if (rot_out <= 1u) return;
    // Within each lane (4 consecutive elements: stride 1 and 2)
    if (rot_out >= 2u) {
        const float a0 = v.x + v.y, b0 = v.x - v.y;
        const float a1 = v.z + v.w, b1 = v.z - v.w;
        v = float4(a0, b0, a1, b1);
    }
    if (rot_out >= 4u) {
        const float a0 = v.x + v.z, b0 = v.x - v.z;
        const float a1 = v.y + v.w, b1 = v.y - v.w;
        v = float4(a0, a1, b0, b1);
    }
    const uint lane_span = rot_out >> 2u; // number of lanes per block: 4 for 16, 8 for 32, 16 for 64, 32 for 128
    for (ushort d = 1; d < ushort(lane_span); d <<= 1) {
        const float ox = simd_shuffle_xor(v.x, d);
        const float oy = simd_shuffle_xor(v.y, d);
        const float oz = simd_shuffle_xor(v.z, d);
        const float ow = simd_shuffle_xor(v.w, d);
        const bool lo = (lane & d) == 0u;
        v.x = lo ? (v.x + ox) : (ox - v.x);
        v.y = lo ? (v.y + oy) : (oy - v.y);
        v.z = lo ? (v.z + oz) : (oz - v.z);
        v.w = lo ? (v.w + ow) : (ow - v.w);
    }
    v *= metal::precise::divide(1.0f, metal::precise::sqrt(float(rot_out)));
}

// Pre-pass: rotate hn2[R, D] by shared layer sign_in + had_{rot_in} and quantize to FITQ §9.2 A8 int8.
[[kernel, max_total_threads_per_threadgroup(256)]]
void tf_dsv41_fitq_rot_quant_x(
    const device bfloat*         X          [[buffer(0)]],
    const device uint*           payload_u  [[buffer(1)]],
    device char*                 x_q8       [[buffer(2)]],
    device Dsv41FitqActMeta*     x_meta     [[buffer(3)]],
    constant Dsv41FitqMoeArgs&   a          [[buffer(4)]],
    uint                         tid        [[thread_index_in_threadgroup]],
    uint                         sg         [[simdgroup_index_in_threadgroup]],
    uint                         lane       [[thread_index_in_simdgroup]],
    uint                         row        [[threadgroup_position_in_grid]])
{
    if (row >= a.rows) return;
    const uint D = a.dims;
    const uint b = max(a.rot_in, 1u); // <= 4096 (for DSV4.1 D=5120, b=1024)

    // For D=5120 we keep the rotated vector in a 5120-float TG buffer (20 KiB) so amax is computed in one pass!
    threadgroup float s_x[5120];
    threadgroup float s_red[8];
    threadgroup int   s_sum[8];

    const device bfloat* xrow = X + ulong(row) * D;
    for (uint i = tid; i < D; i += 256u) {
        s_x[i] = float(xrow[i]) * fitq_sign_bit(payload_u, a.shared_sign_in_word_off, i);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (b > 1u) {
        for (uint off = 0u; off < D; off += b) {
            fitq_fwht_tg_256(s_x + off, b, tid);
        }
    }

    float local_max = 1e-8f;
    for (uint i = tid; i < D; i += 256u) {
        local_max = max(local_max, fabs(s_x[i]));
    }
    local_max = simd_max(local_max);
    if (lane == 0u) s_red[sg] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float m = (lane < 8u) ? s_red[lane] : 1e-8f;
        m = simd_max(m);
        if (lane == 0u) s_red[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float amax = s_red[0];
    const float inv_s = metal::precise::divide(127.0f, amax);
    device char* dst = x_q8 + ulong(row) * D;
    int local_sum = 0;
    for (uint i = tid; i < D; i += 256u) {
        const int q = clamp(int(rint(s_x[i] * inv_s)), -127, 127);
        dst[i] = char(q);
        local_sum += q;
    }
    local_sum = simd_sum(local_sum);
    if (lane == 0u) s_sum[sg] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        int tot = (lane < 8u) ? s_sum[lane] : 0;
        tot = simd_sum(tot);
        if (lane == 0u) {
            x_meta[row].scale_x = amax * (1.0f / 127.0f);
            x_meta[row].sum_a   = tot;
        }
    }
}

// Exact FITQ §6.1–§6.3 single step (4 horizontal u8 values packed in uint32) from 16x16 tile words.
template <uint CODE>
inline uint fitq_decode_step(const device uint* tw, uint t) {
    // Code table: 0=t2, 1=t2p5, 2=t3, 3=t3p5, 4=t4, 5=t5, 6=t6
    constexpr bool is_split = (CODE >= 3u);
    constexpr uint kS = (CODE == 0u) ? 8u : (CODE == 1u) ? 10u : (CODE == 2u) ? 12u : (CODE == 3u) ? 6u : 8u;
    constexpr uint L  = (CODE == 3u) ? 24u : 32u;
    constexpr uint B  = 64u * kS;
    constexpr uint Wc = B >> 5u;

    const uint s0  = ((t + 1u) * kS + B - L) % B;
    const uint j   = s0 >> 5u;
    const uint off = s0 & 31u;
    const uint w0  = tw[j];
    const uint w1  = tw[(j + 1u < Wc) ? (j + 1u) : 0u];
    const ulong comb = (ulong(w0) << 32u) | ulong(w1);
    constexpr uint mask = (L == 24u) ? 0x00FFFFFFu : 0xFFFFFFFFu;
    const uint state = uint((comb >> (64u - off - L)) & ulong(mask));

    if (!is_split) {
        const uint r1 = state * FITQ_SYA_K[t & 3u];
        return ((r1 & 0x87878787u) * 0x11u) + r1;
    } else {
        const device uint* wf = tw + Wc;
        const uint A = state * FITQ_K0[t & 3u];
        uint c = (A & 0x0F0F0F0Fu) + ((A >> 4u) & 0x0F0F0F0Fu);
        if (CODE != 3u) {
            const uint B_ = state * FITQ_K1[t & 3u];
            c += (B_ & 0x0F0F0F0Fu);
        }
        uint f = 0u;
        if (CODE == 3u || CODE == 4u) {
            f = (wf[t >> 2u] >> (2u * (t & 3u))) & 0x03030303u;
        } else if (CODE == 6u) {
            f = (wf[t >> 1u] >> (4u * (t & 1u))) & 0x0F0F0F0Fu;
        } else { // CODE == 5u (t5, f_bits=3)
            const uint g = t >> 3u;
            const uint s = t & 7u;
            const uint f0 = wf[3u * g + 0u];
            const uint f1 = wf[3u * g + 1u];
            const uint f2 = wf[3u * g + 2u];
            if      (s == 0u) f =  f0 & 0x07070707u;
            else if (s == 1u) f = (f0 >> 3u) & 0x07070707u;
            else if (s == 2u) f =  f1 & 0x07070707u;
            else if (s == 3u) f = (f1 >> 3u) & 0x07070707u;
            else if (s == 4u) f =  f2 & 0x07070707u;
            else if (s == 5u) f = (f2 >> 3u) & 0x07070707u;
            else if (s == 6u) f = ((f0 >> 6u) & 0x03030303u) | ((f1 >> 4u) & 0x04040404u);
            else              f = ((f1 >> 7u) & 0x01010101u) | ((f2 >> 5u) & 0x06060606u);
        }
        constexpr uint sc    = (CODE <= 4u) ? 1u : 4u;
        constexpr uint delta = (CODE <= 4u) ? 4u : (CODE == 5u) ? 7u : 3u;
        return sc * c + delta * f;
    }
}

inline uint fitq_decode_step_dyn(uint code, const device uint* tw, uint t) {
    switch (code) {
        case 0u: return fitq_decode_step<0>(tw, t);
        case 1u: return fitq_decode_step<1>(tw, t);
        case 2u: return fitq_decode_step<2>(tw, t);
        case 3u: return fitq_decode_step<3>(tw, t);
        case 4u: return fitq_decode_step<4>(tw, t);
        case 5u: return fitq_decode_step<5>(tw, t);
        case 6u: return fitq_decode_step<6>(tw, t);
        default: return 0u;
    }
}

inline int fitq_dot4_i8_u8(char4 a, uint q_word) {
    const int q0 = int(q_word & 0xFFu) - 128;
    const int q1 = int((q_word >> 8u) & 0xFFu) - 128;
    const int q2 = int((q_word >> 16u) & 0xFFu) - 128;
    const int q3 = int((q_word >> 24u) & 0xFFu) - 128;
    return int(a.x) * q0 + int(a.y) * q1 + int(a.z) * q2 + int(a.w) * q3;
}

// Grouped FITQ MoE gate_up + SwiGLU (decode + batched verify, 128 output rows = 8 tiles x 16 rows per TG).
// Gate block br (0..I/128-1) computes BOTH gate rows [br*128 .. br*128+127] AND up rows [I + br*128 .. I + br*128+127]
// from the stacked FITQ gate_up [2*I, D] record, sharing x_q8 in registers!
[[kernel, max_total_threads_per_threadgroup(256)]]
void tf_dsv41_fitq_moe_up(
    const device uint*                 payload_u [[buffer(0)]],
    const device half*                 payload_h [[buffer(1)]],
    const device Dsv41FitqExpertMeta*  metas     [[buffer(2)]],
    const device char*                 x_q8      [[buffer(3)]],
    const device Dsv41FitqActMeta*     x_meta    [[buffer(4)]],
    const device uint4*                tiles     [[buffer(5)]],
    const device uint*                 pairs     [[buffer(6)]],
    device bfloat*                     act_out   [[buffer(7)]],
    constant Dsv41FitqMoeArgs&         a         [[buffer(8)]],
    uint                               sg        [[simdgroup_index_in_threadgroup]],
    uint                               lane      [[thread_index_in_simdgroup]],
    uint2                              tg        [[threadgroup_position_in_grid]])
{
    const uint br = tg.x;
    const uint tile_idx = tg.y;
    if (tile_idx >= tiles[0].x) return;
    const uint4 tile = tiles[1u + tile_idx];
    const uint eid   = tile.x;
    const uint first = tile.y;
    const uint nr    = tile.z;
    if (eid >= a.experts || nr == 0u || br * 128u >= a.inter) return;

    const Dsv41FitqExpertMeta em = metas[eid];
    const uint code = em.gu_code;
    const uint W_words = FITQ_W_WORDS[code];
    const int  c_adj   = 32768 - int(FITQ_C256[code]);
    const uint ntc     = a.dims >> 4u; // D / 16 = 320
    const uint up_tr0  = (a.inter >> 4u) + br * 8u;
    const uint g_tr0   = br * 8u;

    // 8 simdgroups = 8 16-row tiles (128 rows). Within each sg (32 lanes):
    // row_in_tile = lane >> 1 (0..15), half_k = lane & 1 (0: cols 0..7 -> steps 0,1; 1: cols 8..15 -> steps 2,3).
    const uint lr  = lane >> 1u;  // 0..15
    const uint hk  = lane & 1u;   // 0 or 1
    const uint g_row = br * 128u + sg * 16u + lr;
    const uint u_row = a.inter + g_row;

    const float g_srow = float(payload_h[em.gu_srow_half_off + g_row]) * em.gu_unit;
    const float u_srow = float(payload_h[em.gu_srow_half_off + u_row]) * em.gu_unit;

    const device uint* g_tile_base = payload_u + em.gu_streams_word_off + ulong(g_tr0 + sg) * ntc * W_words;
    const device uint* u_tile_base = payload_u + em.gu_streams_word_off + ulong(up_tr0 + sg) * ntc * W_words;

    constexpr uint RB = 4u;
    threadgroup float s_yg[RB * 128];
    threadgroup float s_yu[RB * 128];

    for (uint r0 = 0u; r0 < nr; r0 += RB) {
        const uint rb_n = min(RB, nr - r0);
        uint src_rows[RB];
        Dsv41FitqActMeta am[RB];
        TFQ_UNROLL
        for (uint r = 0u; r < RB; ++r) {
            src_rows[r] = (r < rb_n) ? (pairs[first + r0 + r] / a.topk) : 0u;
            am[r] = (r < rb_n) ? x_meta[src_rows[r]] : Dsv41FitqActMeta{ 0.0f, 0 };
        }

        int acc_g[RB], acc_u[RB];
        TFQ_UNROLL
        for (uint r = 0u; r < RB; ++r) { acc_g[r] = 0; acc_u[r] = 0; }

        const uint step0 = lr * 4u + hk * 2u;
        const uint step1 = step0 + 1u;

        for (uint tc = 0u; tc < ntc; ++tc) {
            const device uint* tw_g = g_tile_base + ulong(tc) * W_words;
            const device uint* tw_u = u_tile_base + ulong(tc) * W_words;
            const uint qg0 = fitq_decode_step_dyn(code, tw_g, step0);
            const uint qg1 = fitq_decode_step_dyn(code, tw_g, step1);
            const uint qu0 = fitq_decode_step_dyn(code, tw_u, step0);
            const uint qu1 = fitq_decode_step_dyn(code, tw_u, step1);
            const uint col = tc * 16u + hk * 8u;

            TFQ_UNROLL
            for (uint r = 0u; r < RB; ++r) {
                if (r < rb_n) {
                    const device char* xp = x_q8 + ulong(src_rows[r]) * a.dims + col;
                    const char4 a0 = *reinterpret_cast<const device char4*>(xp);
                    const char4 a1 = *reinterpret_cast<const device char4*>(xp + 4u);
                    acc_g[r] += fitq_dot4_i8_u8(a0, qg0) + fitq_dot4_i8_u8(a1, qg1);
                    acc_u[r] += fitq_dot4_i8_u8(a0, qu0) + fitq_dot4_i8_u8(a1, qu1);
                }
            }
        }

        TFQ_UNROLL
        for (uint r = 0u; r < RB; ++r) {
            acc_g[r] += simd_shuffle_xor(acc_g[r], ushort(1));
            acc_u[r] += simd_shuffle_xor(acc_u[r], ushort(1));
            if (hk == 0u && r < rb_n) {
                const float cg = float(long(acc_g[r]) * 256l + long(c_adj) * long(am[r].sum_a)) * (1.0f / 256.0f);
                const float cu = float(long(acc_u[r]) * 256l + long(c_adj) * long(am[r].sum_a)) * (1.0f / 256.0f);
                s_yg[r * 128u + sg * 16u + lr] = cg * am[r].scale_x * g_srow;
                s_yu[r * 128u + sg * 16u + lr] = cu * am[r].scale_x * u_srow;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg < rb_n) {
            float4 vg = *reinterpret_cast<const threadgroup float4*>(s_yg + sg * 128u + lane * 4u);
            float4 vu = *reinterpret_cast<const threadgroup float4*>(s_yu + sg * 128u + lane * 4u);
            fitq_fwht_simd_out128(vg, em.gu_rot_out, lane);
            fitq_fwht_simd_out128(vu, em.gu_rot_out, lane);
            const uint col = br * 128u + lane * 4u;
            const uint ucol = a.inter + col;
            vg *= float4(
                fitq_sign_bit(payload_u, em.gu_out_signs_word_off, col + 0u),
                fitq_sign_bit(payload_u, em.gu_out_signs_word_off, col + 1u),
                fitq_sign_bit(payload_u, em.gu_out_signs_word_off, col + 2u),
                fitq_sign_bit(payload_u, em.gu_out_signs_word_off, col + 3u));
            vu *= float4(
                fitq_sign_bit(payload_u, em.gu_out_signs_word_off, ucol + 0u),
                fitq_sign_bit(payload_u, em.gu_out_signs_word_off, ucol + 1u),
                fitq_sign_bit(payload_u, em.gu_out_signs_word_off, ucol + 2u),
                fitq_sign_bit(payload_u, em.gu_out_signs_word_off, ucol + 3u));
            const uint pos = first + r0 + sg;
            device bfloat* dst = act_out + ulong(pos) * a.inter + col;
            dst[0] = bfloat(dsv41_clamped_swiglu(vg.x, vu.x, a.swiglu_limit));
            dst[1] = bfloat(dsv41_clamped_swiglu(vg.y, vu.y, a.swiglu_limit));
            dst[2] = bfloat(dsv41_clamped_swiglu(vg.z, vu.z, a.swiglu_limit));
            dst[3] = bfloat(dsv41_clamped_swiglu(vg.w, vu.w, a.swiglu_limit));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Pre-pass for down: rotate act_in[pos, I] by expert's own dn_sign_in + had_{dn_rot_in} -> act_q8[pos, I] + act_meta[pos].
[[kernel, max_total_threads_per_threadgroup(256)]]
void tf_dsv41_fitq_rot_quant_act(
    const device bfloat*               act_in    [[buffer(0)]],
    const device uint*                 payload_u [[buffer(1)]],
    const device Dsv41FitqExpertMeta*  metas     [[buffer(2)]],
    const device uint4*                tiles     [[buffer(3)]],
    device char*                       act_q8    [[buffer(4)]],
    device Dsv41FitqActMeta*           act_meta  [[buffer(5)]],
    constant Dsv41FitqMoeArgs&         a         [[buffer(6)]],
    uint                               tid       [[thread_index_in_threadgroup]],
    uint                               sg        [[simdgroup_index_in_threadgroup]],
    uint                               lane      [[thread_index_in_simdgroup]],
    uint2                              tg        [[threadgroup_position_in_grid]])
{
    const uint tile_idx = tg.y;
    if (tile_idx >= tiles[0].x) return;
    const uint4 tile = tiles[1u + tile_idx];
    const uint eid   = tile.x;
    const uint first = tile.y;
    const uint nr    = tile.z;
    const uint r     = tg.x;
    if (eid >= a.experts || r >= nr) return;

    const Dsv41FitqExpertMeta em = metas[eid];
    const uint I = a.inter;
    const uint b = max(em.dn_rot_in, 1u);
    const uint pos = first + r;

    threadgroup float s_x[3072]; // supports I <= 3072 (DSV4.1 I = 2304 -> 9 KiB)
    threadgroup float s_red[8];
    threadgroup int   s_sum[8];

    const device bfloat* xrow = act_in + ulong(pos) * I;
    for (uint i = tid; i < I; i += 256u) {
        s_x[i] = float(xrow[i]) * fitq_sign_bit(payload_u, em.dn_sign_in_word_off, i);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (b > 1u) {
        for (uint off = 0u; off < I; off += b) {
            fitq_fwht_tg_256(s_x + off, b, tid);
        }
    }

    float local_max = 1e-8f;
    for (uint i = tid; i < I; i += 256u) local_max = max(local_max, fabs(s_x[i]));
    local_max = simd_max(local_max);
    if (lane == 0u) s_red[sg] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float m = (lane < 8u) ? s_red[lane] : 1e-8f;
        m = simd_max(m);
        if (lane == 0u) s_red[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float amax = s_red[0];
    const float inv_s = metal::precise::divide(127.0f, amax);
    device char* dst = act_q8 + ulong(pos) * I;
    int local_sum = 0;
    for (uint i = tid; i < I; i += 256u) {
        const int q = clamp(int(rint(s_x[i] * inv_s)), -127, 127);
        dst[i] = char(q);
        local_sum += q;
    }
    local_sum = simd_sum(local_sum);
    if (lane == 0u) s_sum[sg] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        int tot = (lane < 8u) ? s_sum[lane] : 0;
        tot = simd_sum(tot);
        if (lane == 0u) {
            act_meta[pos].scale_x = amax * (1.0f / 127.0f);
            act_meta[pos].sum_a   = tot;
        }
    }
}

// Grouped FITQ MoE down projection + routing weight multiply -> eout_bf16[pos, dims].
[[kernel, max_total_threads_per_threadgroup(256)]]
void tf_dsv41_fitq_moe_down(
    const device uint*                 payload_u [[buffer(0)]],
    const device half*                 payload_h [[buffer(1)]],
    const device Dsv41FitqExpertMeta*  metas     [[buffer(2)]],
    const device char*                 act_q8    [[buffer(3)]],
    const device Dsv41FitqActMeta*     act_meta  [[buffer(4)]],
    const device uint4*                tiles     [[buffer(5)]],
    const device uint*                 pairs     [[buffer(6)]],
    const device float*                route_wts [[buffer(7)]],
    device bfloat*                     eout_bf16 [[buffer(8)]],
    constant Dsv41FitqMoeArgs&         a         [[buffer(9)]],
    uint                               sg        [[simdgroup_index_in_threadgroup]],
    uint                               lane      [[thread_index_in_simdgroup]],
    uint2                              tg        [[threadgroup_position_in_grid]])
{
    const uint br = tg.x;
    const uint tile_idx = tg.y;
    if (tile_idx >= tiles[0].x) return;
    const uint4 tile = tiles[1u + tile_idx];
    const uint eid   = tile.x;
    const uint first = tile.y;
    const uint nr    = tile.z;
    if (eid >= a.experts || nr == 0u || br * 128u >= a.dims) return;

    const Dsv41FitqExpertMeta em = metas[eid];
    const uint code = em.dn_code;
    const uint W_words = FITQ_W_WORDS[code];
    const int  c_adj   = 32768 - int(FITQ_C256[code]);
    const uint ntc     = a.inter >> 4u; // I / 16 = 144

    const uint lr = lane >> 1u;
    const uint hk = lane & 1u;
    const uint d_row = br * 128u + sg * 16u + lr;
    const float d_srow = float(payload_h[em.dn_srow_half_off + d_row]) * em.dn_unit;
    const device uint* d_tile_base = payload_u + em.dn_streams_word_off + ulong(br * 8u + sg) * ntc * W_words;

    constexpr uint RB = 4u;
    threadgroup float s_y[RB * 128];

    for (uint r0 = 0u; r0 < nr; r0 += RB) {
        const uint rb_n = min(RB, nr - r0);
        Dsv41FitqActMeta am[RB];
        TFQ_UNROLL
        for (uint r = 0u; r < RB; ++r) {
            am[r] = (r < rb_n) ? act_meta[first + r0 + r] : Dsv41FitqActMeta{ 0.0f, 0 };
        }

        int acc[RB];
        TFQ_UNROLL for (uint r = 0u; r < RB; ++r) acc[r] = 0;

        const uint step0 = lr * 4u + hk * 2u;
        const uint step1 = step0 + 1u;

        for (uint tc = 0u; tc < ntc; ++tc) {
            const device uint* tw_d = d_tile_base + ulong(tc) * W_words;
            const uint q0 = fitq_decode_step_dyn(code, tw_d, step0);
            const uint q1 = fitq_decode_step_dyn(code, tw_d, step1);
            const uint col = tc * 16u + hk * 8u;
            TFQ_UNROLL
            for (uint r = 0u; r < RB; ++r) {
                if (r < rb_n) {
                    const device char* xp = act_q8 + ulong(first + r0 + r) * a.inter + col;
                    const char4 a0 = *reinterpret_cast<const device char4*>(xp);
                    const char4 a1 = *reinterpret_cast<const device char4*>(xp + 4u);
                    acc[r] += fitq_dot4_i8_u8(a0, q0) + fitq_dot4_i8_u8(a1, q1);
                }
            }
        }

        TFQ_UNROLL
        for (uint r = 0u; r < RB; ++r) {
            acc[r] += simd_shuffle_xor(acc[r], ushort(1));
            if (hk == 0u && r < rb_n) {
                const float cd = float(long(acc[r]) * 256l + long(c_adj) * long(am[r].sum_a)) * (1.0f / 256.0f);
                s_y[r * 128u + sg * 16u + lr] = cd * am[r].scale_x * d_srow;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg < rb_n) {
            float4 vy = *reinterpret_cast<const threadgroup float4*>(s_y + sg * 128u + lane * 4u);
            fitq_fwht_simd_out128(vy, em.dn_rot_out, lane);
            const uint col = br * 128u + lane * 4u;
            vy *= float4(
                fitq_sign_bit(payload_u, em.dn_out_signs_word_off, col + 0u),
                fitq_sign_bit(payload_u, em.dn_out_signs_word_off, col + 1u),
                fitq_sign_bit(payload_u, em.dn_out_signs_word_off, col + 2u),
                fitq_sign_bit(payload_u, em.dn_out_signs_word_off, col + 3u));
            const uint pos = first + r0 + sg;
            vy *= route_wts[pairs[pos]];
            device bfloat* dst = eout_bf16 + ulong(pos) * a.dims + col;
            dst[0] = bfloat(vy.x);
            dst[1] = bfloat(vy.y);
            dst[2] = bfloat(vy.z);
            dst[3] = bfloat(vy.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#if __METAL_VERSION__ >= 400
// M5 NAX INT8xINT8->INT32 prefill kernels for FITQ MoE (BM=32, BN=128, BK=32 -> 292 TOPS INT8 NAX!).
struct FitqNaxSm {
    int8_t x[32 * 32];       // 1 KiB (32 rows x 32 cols = 2 tc tiles)
    int8_t w16[8 * 16 * 32]; // 4 KiB (8 sgs x [32_K][16_N] transposed for NAX)
    float  y[32 * 128];      // 16 KiB -> total 21 KiB!
};

inline void fitq_nax_decode_16x32(
    uint code, const device uint* tile_base, uint tc_pair, uint W_words,
    threadgroup int8_t* w_dst, uint lane)
{
    // 32 lanes decode 2 tiles (tc = tc_pair*2 and tc_pair*2+1):
    // each lane decodes 2 steps of tile 0 + 2 steps of tile 1 -> 16 bytes!
    // lane -> lr = lane >> 1 (0..15), hk = lane & 1 (0..1) -> steps 4*lr + 2*hk + {0,1}
    const uint lr = lane >> 1u;
    const uint hk = lane & 1u;
    const uint s0 = lr * 4u + hk * 2u;
    const uint s1 = s0 + 1u;
    const device uint* tw0 = tile_base + ulong(tc_pair * 2u) * W_words;
    const device uint* tw1 = tw0 + W_words;
    const uint q00 = fitq_decode_step_dyn(code, tw0, s0);
    const uint q01 = fitq_decode_step_dyn(code, tw0, s1);
    const uint q10 = fitq_decode_step_dyn(code, tw1, s0);
    const uint q11 = fitq_decode_step_dyn(code, tw1, s1);
    const uint k0 = hk * 8u;
    // Store transposed [32_K][16_N] -> w_dst[k * 16 + lr]
    w_dst[(k0 + 0u) * 16u + lr] = char(int(q00 & 0xFFu) - 128);
    w_dst[(k0 + 1u) * 16u + lr] = char(int((q00 >> 8u) & 0xFFu) - 128);
    w_dst[(k0 + 2u) * 16u + lr] = char(int((q00 >> 16u) & 0xFFu) - 128);
    w_dst[(k0 + 3u) * 16u + lr] = char(int((q00 >> 24u) & 0xFFu) - 128);
    w_dst[(k0 + 4u) * 16u + lr] = char(int(q01 & 0xFFu) - 128);
    w_dst[(k0 + 5u) * 16u + lr] = char(int((q01 >> 8u) & 0xFFu) - 128);
    w_dst[(k0 + 6u) * 16u + lr] = char(int((q01 >> 16u) & 0xFFu) - 128);
    w_dst[(k0 + 7u) * 16u + lr] = char(int((q01 >> 24u) & 0xFFu) - 128);
    const uint k1 = 16u + k0;
    w_dst[(k1 + 0u) * 16u + lr] = char(int(q10 & 0xFFu) - 128);
    w_dst[(k1 + 1u) * 16u + lr] = char(int((q10 >> 8u) & 0xFFu) - 128);
    w_dst[(k1 + 2u) * 16u + lr] = char(int((q10 >> 16u) & 0xFFu) - 128);
    w_dst[(k1 + 3u) * 16u + lr] = char(int((q10 >> 24u) & 0xFFu) - 128);
    w_dst[(k1 + 4u) * 16u + lr] = char(int(q11 & 0xFFu) - 128);
    w_dst[(k1 + 5u) * 16u + lr] = char(int((q11 >> 8u) & 0xFFu) - 128);
    w_dst[(k1 + 6u) * 16u + lr] = char(int((q11 >> 16u) & 0xFFu) - 128);
    w_dst[(k1 + 7u) * 16u + lr] = char(int((q11 >> 24u) & 0xFFu) - 128);
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void tf_dsv41_fitq_moe_pf_up(
    const device uint*                 payload_u [[buffer(0)]],
    const device half*                 payload_h [[buffer(1)]],
    const device Dsv41FitqExpertMeta*  metas     [[buffer(2)]],
    const device char*                 x_q8      [[buffer(3)]],
    const device Dsv41FitqActMeta*     x_meta    [[buffer(4)]],
    const device uint4*                tiles     [[buffer(5)]],
    const device uint*                 pairs     [[buffer(6)]],
    device bfloat*                     act_out   [[buffer(7)]],
    constant Dsv41FitqMoeArgs&         a         [[buffer(8)]],
    uint                               sg        [[simdgroup_index_in_threadgroup]],
    uint                               lane      [[thread_index_in_simdgroup]],
    uint                               tid       [[thread_index_in_threadgroup]],
    uint2                              tg        [[threadgroup_position_in_grid]])
{
    const uint br = tg.x;
    const uint tile_idx = tg.y;
    if (tile_idx >= tiles[0].x) return;
    const uint4 tile = tiles[1u + tile_idx];
    const uint eid   = tile.x;
    const uint first = tile.y;
    const uint nr    = min(tile.z, 32u);
    if (eid >= a.experts || nr == 0u || br * 128u >= a.inter) return;

    const Dsv41FitqExpertMeta em = metas[eid];
    const uint code = em.gu_code;
    const uint W_words = FITQ_W_WORDS[code];
    const int  c_adj   = 32768 - int(FITQ_C256[code]);
    const uint ntc     = a.dims >> 4u;
    const uint ntc_p   = ntc >> 1u; // D / 32 = 160
    const uint g_tr0   = br * 8u;
    const uint u_tr0   = (a.inter >> 4u) + br * 8u;

    const device uint* g_tile_base = payload_u + em.gu_streams_word_off + ulong(g_tr0 + sg) * ntc * W_words;
    const device uint* u_tile_base = payload_u + em.gu_streams_word_off + ulong(u_tr0 + sg) * ntc * W_words;

    threadgroup FitqNaxSm sm;
    TgInt8_2D tA((metal::__tensor_detail::__tensor_data_handle_t<threadgroup int8_t>)sm.x, ExtDE2(32, 32));
    TgInt8_2D tB((metal::__tensor_detail::__tensor_data_handle_t<threadgroup int8_t>)(sm.w16 + sg * 512u), ExtDE2(16, 32));
    threadgroup int* sm_i = reinterpret_cast<threadgroup int*>(sm.y);
    TgInt2D tg_i((metal::__tensor_detail::__tensor_data_handle_t<threadgroup int32_t>)sm_i, ExtDE2(128, 32));

    constexpr auto desc = matmul2d_descriptor(32, 16, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> mm;
    auto acc_g = mm.template get_destination_cooperative_tensor<TgInt8_2D, TgInt8_2D, int32_t>();
    auto acc_u = mm.template get_destination_cooperative_tensor<TgInt8_2D, TgInt8_2D, int32_t>();
    TFQ_UNROLL for (short i = 0; i < acc_g.get_capacity(); ++i) {
        if (acc_g.is_valid_element(i)) acc_g[i] = 0;
        if (acc_u.is_valid_element(i)) acc_u[i] = 0;
    }

    const uint xr = tid >> 3u;           // 0..31
    const uint xc = (tid & 7u) << 2u;    // 0, 4, ..., 28
    const uint src_r = (xr < nr) ? (pairs[first + xr] / a.topk) : 0u;

    for (uint tp = 0u; tp < ntc_p; ++tp) {
        char4 xv = char4(0);
        if (xr < nr) xv = *reinterpret_cast<const device char4*>(x_q8 + ulong(src_r) * a.dims + tp * 32u + xc);
        *reinterpret_cast<threadgroup char4*>(sm.x + xr * 32u + xc) = xv;
        fitq_nax_decode_16x32(code, g_tile_base, tp, W_words, sm.w16 + sg * 512u, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        mm.run(tA, tB, acc_g);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        fitq_nax_decode_16x32(code, u_tile_base, tp, W_words, sm.w16 + sg * 512u, lane);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        mm.run(tA, tB, acc_u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reuse sm.y as int[32*128] to store acc_g, convert to float y_tilde, apply inv-FWHT + out_signs
    acc_g.store(tg_i.slice(int(sg * 16u), 0));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint out_col = br * 128u + lane * 4u;
    const float4 g_sr = float4(
        float(payload_h[em.gu_srow_half_off + out_col + 0u]),
        float(payload_h[em.gu_srow_half_off + out_col + 1u]),
        float(payload_h[em.gu_srow_half_off + out_col + 2u]),
        float(payload_h[em.gu_srow_half_off + out_col + 3u])) * em.gu_unit;
    const float4 g_os = float4(
        fitq_sign_bit(payload_u, em.gu_out_signs_word_off, out_col + 0u),
        fitq_sign_bit(payload_u, em.gu_out_signs_word_off, out_col + 1u),
        fitq_sign_bit(payload_u, em.gu_out_signs_word_off, out_col + 2u),
        fitq_sign_bit(payload_u, em.gu_out_signs_word_off, out_col + 3u));

    float4 vg_reg[4];
    TFQ_UNROLL
    for (uint k = 0u; k < 4u; ++k) {
        const uint r = sg + 8u * k;
        if (r < nr) {
            const uint sr = pairs[first + r] / a.topk;
            const Dsv41FitqActMeta am = x_meta[sr];
            const int4 iv = *reinterpret_cast<const threadgroup int4*>(sm_i + r * 128u + lane * 4u);
            float4 vg = float4(
                float(long(iv.x) * 256l + long(c_adj) * long(am.sum_a)),
                float(long(iv.y) * 256l + long(c_adj) * long(am.sum_a)),
                float(long(iv.z) * 256l + long(c_adj) * long(am.sum_a)),
                float(long(iv.w) * 256l + long(c_adj) * long(am.sum_a))) * (am.scale_x * (1.0f / 256.0f)) * g_sr;
            fitq_fwht_simd_out128(vg, em.gu_rot_out, lane);
            vg_reg[k] = vg * g_os;
        } else {
            vg_reg[k] = float4(0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    acc_u.store(tg_i.slice(int(sg * 16u), 0));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint ucol = a.inter + out_col;
    const float4 u_sr = float4(
        float(payload_h[em.gu_srow_half_off + ucol + 0u]),
        float(payload_h[em.gu_srow_half_off + ucol + 1u]),
        float(payload_h[em.gu_srow_half_off + ucol + 2u]),
        float(payload_h[em.gu_srow_half_off + ucol + 3u])) * em.gu_unit;
    const float4 u_os = float4(
        fitq_sign_bit(payload_u, em.gu_out_signs_word_off, ucol + 0u),
        fitq_sign_bit(payload_u, em.gu_out_signs_word_off, ucol + 1u),
        fitq_sign_bit(payload_u, em.gu_out_signs_word_off, ucol + 2u),
        fitq_sign_bit(payload_u, em.gu_out_signs_word_off, ucol + 3u));

    TFQ_UNROLL
    for (uint k = 0u; k < 4u; ++k) {
        const uint r = sg + 8u * k;
        if (r < nr) {
            const uint sr = pairs[first + r] / a.topk;
            const Dsv41FitqActMeta am = x_meta[sr];
            const int4 iv = *reinterpret_cast<const threadgroup int4*>(sm_i + r * 128u + lane * 4u);
            float4 vu = float4(
                float(long(iv.x) * 256l + long(c_adj) * long(am.sum_a)),
                float(long(iv.y) * 256l + long(c_adj) * long(am.sum_a)),
                float(long(iv.z) * 256l + long(c_adj) * long(am.sum_a)),
                float(long(iv.w) * 256l + long(c_adj) * long(am.sum_a))) * (am.scale_x * (1.0f / 256.0f)) * u_sr;
            fitq_fwht_simd_out128(vu, em.gu_rot_out, lane);
            vu *= u_os;
            const float4 vg = vg_reg[k];
            const uint pos = first + r;
            device bfloat* dst = act_out + ulong(pos) * a.inter + out_col;
            dst[0] = bfloat(dsv41_clamped_swiglu(vg.x, vu.x, a.swiglu_limit));
            dst[1] = bfloat(dsv41_clamped_swiglu(vg.y, vu.y, a.swiglu_limit));
            dst[2] = bfloat(dsv41_clamped_swiglu(vg.z, vu.z, a.swiglu_limit));
            dst[3] = bfloat(dsv41_clamped_swiglu(vg.w, vu.w, a.swiglu_limit));
        }
    }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void tf_dsv41_fitq_moe_pf_down(
    const device uint*                 payload_u [[buffer(0)]],
    const device half*                 payload_h [[buffer(1)]],
    const device Dsv41FitqExpertMeta*  metas     [[buffer(2)]],
    const device char*                 act_q8    [[buffer(3)]],
    const device Dsv41FitqActMeta*     act_meta  [[buffer(4)]],
    const device uint4*                tiles     [[buffer(5)]],
    const device uint*                 pairs     [[buffer(6)]],
    const device float*                route_wts [[buffer(7)]],
    device bfloat*                     eout_bf16 [[buffer(8)]],
    constant Dsv41FitqMoeArgs&         a         [[buffer(9)]],
    uint                               sg        [[simdgroup_index_in_threadgroup]],
    uint                               lane      [[thread_index_in_simdgroup]],
    uint                               tid       [[thread_index_in_threadgroup]],
    uint2                              tg        [[threadgroup_position_in_grid]])
{
    const uint br = tg.x;
    const uint tile_idx = tg.y;
    if (tile_idx >= tiles[0].x) return;
    const uint4 tile = tiles[1u + tile_idx];
    const uint eid   = tile.x;
    const uint first = tile.y;
    const uint nr    = min(tile.z, 32u);
    if (eid >= a.experts || nr == 0u || br * 128u >= a.dims) return;

    const Dsv41FitqExpertMeta em = metas[eid];
    const uint code = em.dn_code;
    const uint W_words = FITQ_W_WORDS[code];
    const int  c_adj   = 32768 - int(FITQ_C256[code]);
    const uint ntc     = a.inter >> 4u;
    const uint ntc_p   = ntc >> 1u; // I / 32 = 72
    const device uint* d_tile_base = payload_u + em.dn_streams_word_off + ulong(br * 8u + sg) * ntc * W_words;

    threadgroup FitqNaxSm sm;
    TgInt8_2D tA((metal::__tensor_detail::__tensor_data_handle_t<threadgroup int8_t>)sm.x, ExtDE2(32, 32));
    TgInt8_2D tB((metal::__tensor_detail::__tensor_data_handle_t<threadgroup int8_t>)(sm.w16 + sg * 512u), ExtDE2(16, 32));
    threadgroup int* sm_i = reinterpret_cast<threadgroup int*>(sm.y);
    TgInt2D tg_i((metal::__tensor_detail::__tensor_data_handle_t<threadgroup int32_t>)sm_i, ExtDE2(128, 32));

    constexpr auto desc = matmul2d_descriptor(32, 16, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> mm;
    auto acc = mm.template get_destination_cooperative_tensor<TgInt8_2D, TgInt8_2D, int32_t>();
    TFQ_UNROLL for (short i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0;

    const uint xr = tid >> 3u;
    const uint xc = (tid & 7u) << 2u;

    for (uint tp = 0u; tp < ntc_p; ++tp) {
        char4 xv = char4(0);
        if (xr < nr) xv = *reinterpret_cast<const device char4*>(act_q8 + ulong(first + xr) * a.inter + tp * 32u + xc);
        *reinterpret_cast<threadgroup char4*>(sm.x + xr * 32u + xc) = xv;
        fitq_nax_decode_16x32(code, d_tile_base, tp, W_words, sm.w16 + sg * 512u, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        mm.run(tA, tB, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    acc.store(tg_i.slice(int(sg * 16u), 0));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint out_col = br * 128u + lane * 4u;
    const float4 d_sr = float4(
        float(payload_h[em.dn_srow_half_off + out_col + 0u]),
        float(payload_h[em.dn_srow_half_off + out_col + 1u]),
        float(payload_h[em.dn_srow_half_off + out_col + 2u]),
        float(payload_h[em.dn_srow_half_off + out_col + 3u])) * em.dn_unit;
    const float4 d_os = float4(
        fitq_sign_bit(payload_u, em.dn_out_signs_word_off, out_col + 0u),
        fitq_sign_bit(payload_u, em.dn_out_signs_word_off, out_col + 1u),
        fitq_sign_bit(payload_u, em.dn_out_signs_word_off, out_col + 2u),
        fitq_sign_bit(payload_u, em.dn_out_signs_word_off, out_col + 3u));

    TFQ_UNROLL
    for (uint k = 0u; k < 4u; ++k) {
        const uint r = sg + 8u * k;
        if (r < nr) {
            const uint pos = first + r;
            const Dsv41FitqActMeta am = act_meta[pos];
            const int4 iv = *reinterpret_cast<const threadgroup int4*>(sm_i + r * 128u + lane * 4u);
            float4 vy = float4(
                float(long(iv.x) * 256l + long(c_adj) * long(am.sum_a)),
                float(long(iv.y) * 256l + long(c_adj) * long(am.sum_a)),
                float(long(iv.z) * 256l + long(c_adj) * long(am.sum_a)),
                float(long(iv.w) * 256l + long(c_adj) * long(am.sum_a))) * (am.scale_x * (1.0f / 256.0f)) * d_sr;
            fitq_fwht_simd_out128(vy, em.dn_rot_out, lane);
            vy *= d_os * route_wts[pairs[pos]];
            device bfloat* dst = eout_bf16 + ulong(pos) * a.dims + out_col;
            dst[0] = bfloat(vy.x);
            dst[1] = bfloat(vy.y);
            dst[2] = bfloat(vy.z);
            dst[3] = bfloat(vy.w);
        }
    }
}
#endif
