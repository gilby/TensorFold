// ============================================================================
// SIOQ v5 Fused 2D FWHT-128 Bridge & MoE Job Builder Kernels
// ----------------------------------------------------------------------------
// Zero extra memory round-trips: fuses bf16<->half/f32 casting, exact
// in-register 128-point orthonormal FWHT-128 with O(1) SplitMix64 sign
// generation (bit-for-bit match to sioq_gen_signs), clamped fp32 SwiGLU,
// and pick-order MoE scatter.
// ============================================================================

#include "sioq_common.h"

struct SioqRotBridgeArgs {
    uint  rows;
    uint  cols;
    uint  ldx;
    uint  ldo;
    ulong seed0;  // rot_seed_right (input) or rot_seed_left (output / gate)
    ulong seed1;  // rot_seed_left (up) for fused SwiGLU
    ulong seed2;  // rot_seed_right (down) for fused SwiGLU
    float lim;    // SwiGLU clamp limit (>0 enables clamp)
    uint  flags;  // bit0: rot0 active, bit1: rot1 active, bit2: rot2 active
};

struct SioqJobBridgeArgs {
    uint rows;
    uint cols;
    uint s0;      // slice start (for chunked sorted MoE)
    uint s1;      // slice end   (for chunked sorted MoE)
    uint topk;
    uint experts;
    uint max_jobs;
    uint flags;
};

// 1. Fused bf16 -> D_R * H_128 -> half
//    Grid: (ceil(ceil(cols / 128) / 4), rows, 1), TG: (128, 1, 1)
kernel void sioq_bf16_rot_to_half(
    device const bfloat*         in   [[buffer(0)]],
    device half*                 out  [[buffer(1)]],
    constant SioqRotBridgeArgs&  a    [[buffer(2)]],
    uint2                        tgid [[threadgroup_position_in_grid]],
    uint                         sgi  [[simdgroup_index_in_threadgroup]],
    uint                         lane [[thread_index_in_simdgroup]])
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
        v = float4(
            float(in[in_base + 0ul]),
            float(in[in_base + 1ul]),
            float(in[in_base + 2ul]),
            float(in[in_base + 3ul]));
    } else {
        if (col0 + 0u < a.cols) v.x = float(in[in_base + 0ul]);
        if (col0 + 1u < a.cols) v.y = float(in[in_base + 1ul]);
        if (col0 + 2u < a.cols) v.z = float(in[in_base + 2ul]);
    }

    if ((a.flags & 1u) != 0u) {
        const float4 sg = sioq_sign_block_f4(a.seed0, blk, lane);
        v = sioq_simd_fwht128(v * sg, lane);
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

// 1b. Fused dual-seed bf16 -> (D_R_gate * H_128 -> out_gate, D_R_up * H_128 -> out_up) in ONE read of `in`!
//     Grid: (ceil(ceil(cols / 128) / 4), rows, 1), TG: (128, 1, 1)
kernel void sioq_bf16_rot2_to_half(
    device const bfloat*         in       [[buffer(0)]],
    device half*                 out_gate [[buffer(1)]],
    device half*                 out_up   [[buffer(2)]],
    constant SioqRotBridgeArgs&  a        [[buffer(3)]],
    uint2                        tgid     [[threadgroup_position_in_grid]],
    uint                         sgi      [[simdgroup_index_in_threadgroup]],
    uint                         lane     [[thread_index_in_simdgroup]])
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
        v = float4(
            float(in[in_base + 0ul]),
            float(in[in_base + 1ul]),
            float(in[in_base + 2ul]),
            float(in[in_base + 3ul]));
    } else {
        if (col0 + 0u < a.cols) v.x = float(in[in_base + 0ul]);
        if (col0 + 1u < a.cols) v.y = float(in[in_base + 1ul]);
        if (col0 + 2u < a.cols) v.z = float(in[in_base + 2ul]);
    }

    float4 vg = v;
    float4 vu = v;
    if ((a.flags & 1u) != 0u) {
        vg = sioq_simd_fwht128(v * sioq_sign_block_f4(a.seed0, blk, lane), lane);
    }
    if ((a.flags & 2u) != 0u) {
        vu = sioq_simd_fwht128(v * sioq_sign_block_f4(a.seed1, blk, lane), lane);
    }

    if (col0 + 3u < a.cols) {
        out_gate[out_base + 0ul] = half(vg.x);
        out_gate[out_base + 1ul] = half(vg.y);
        out_gate[out_base + 2ul] = half(vg.z);
        out_gate[out_base + 3ul] = half(vg.w);
        out_up[out_base + 0ul]   = half(vu.x);
        out_up[out_base + 1ul]   = half(vu.y);
        out_up[out_base + 2ul]   = half(vu.z);
        out_up[out_base + 3ul]   = half(vu.w);
    } else {
        if (col0 + 0u < a.cols) { out_gate[out_base + 0ul] = half(vg.x); out_up[out_base + 0ul] = half(vu.x); }
        if (col0 + 1u < a.cols) { out_gate[out_base + 1ul] = half(vg.y); out_up[out_base + 1ul] = half(vu.y); }
        if (col0 + 2u < a.cols) { out_gate[out_base + 2ul] = half(vg.z); out_up[out_base + 2ul] = half(vu.z); }
    }
}

// 2. Fused f32 -> H_128 * D_L -> bf16
//    Grid: (ceil(ceil(cols / 128) / 4), rows, 1), TG: (128, 1, 1)
kernel void sioq_f32_unrot_to_bf16(
    device const float*          in   [[buffer(0)]],
    device bfloat*               out  [[buffer(1)]],
    constant SioqRotBridgeArgs&  a    [[buffer(2)]],
    uint2                        tgid [[threadgroup_position_in_grid]],
    uint                         sgi  [[simdgroup_index_in_threadgroup]],
    uint                         lane [[thread_index_in_simdgroup]])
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
        const float4 sg = sioq_sign_block_f4(a.seed0, blk, lane);
        v = sioq_simd_fwht128(v, lane) * sg;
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

// 3. Fused unrot(gate) + unrot(up) -> clamped fp32 SwiGLU -> rot(down) -> half
//    Single kernel launch, zero extra memory round-trip!
//    Grid: (ceil(ceil(cols / 128) / 4), rows, 1), TG: (128, 1, 1)
kernel void sioq_rot_swiglu_rot_half(
    device const float*          gate_in [[buffer(0)]],
    device const float*          up_in   [[buffer(1)]],
    device half*                 act_out [[buffer(2)]],
    constant SioqRotBridgeArgs&  a       [[buffer(3)]],
    uint2                        tgid    [[threadgroup_position_in_grid]],
    uint                         sgi     [[simdgroup_index_in_threadgroup]],
    uint                         lane    [[thread_index_in_simdgroup]])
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

    // Un-rotate gate (H_128 * D_L_gate) and up (H_128 * D_L_up)
    if ((a.flags & 1u) != 0u) {
        g = sioq_simd_fwht128(g, lane) * sioq_sign_block_f4(a.seed0, blk, lane);
    }
    if ((a.flags & 2u) != 0u) {
        u = sioq_simd_fwht128(u, lane) * sioq_sign_block_f4(a.seed1, blk, lane);
    }

    // Exact fp32 clamped SwiGLU
    if (a.lim > 0.0f) {
        g = min(g, float4(a.lim));
        u = clamp(u, float4(-a.lim), float4(a.lim));
    }
    float4 act = (g / (float4(1.0f) + exp(-g))) * u;

    // Rotate for down projection input (D_R_down * H_128)
    if ((a.flags & 4u) != 0u) {
        act = sioq_simd_fwht128(act * sioq_sign_block_f4(a.seed2, blk, lane), lane);
    }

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

// 3b. Fused unrot(gate) + unrot(up) -> clamped fp32 SwiGLU -> linear bf16 act_out (sorted-expert order for affine down_proj)
//     Grid: (ceil(ceil(cols / 128) / 4), rows, 1), TG: (128, 1, 1)
kernel void sioq_rot_swiglu_bf16(
    device const float*          gate_in [[buffer(0)]],
    device const float*          up_in   [[buffer(1)]],
    device bfloat*               act_out [[buffer(2)]],
    constant SioqRotBridgeArgs&  a       [[buffer(3)]],
    uint2                        tgid    [[threadgroup_position_in_grid]],
    uint                         sgi     [[simdgroup_index_in_threadgroup]],
    uint                         lane    [[thread_index_in_simdgroup]])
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

    if ((a.flags & 1u) != 0u) {
        g = sioq_simd_fwht128(g, lane) * sioq_sign_block_f4(a.seed0, blk, lane);
    }
    if ((a.flags & 2u) != 0u) {
        u = sioq_simd_fwht128(u, lane) * sioq_sign_block_f4(a.seed1, blk, lane);
    }

    if (a.lim > 0.0f) {
        g = min(g, float4(a.lim));
        u = clamp(u, float4(-a.lim), float4(a.lim));
    }
    const float4 act = (g / (float4(1.0f) + exp(-g))) * u;

    if (col0 + 3u < a.cols) {
        act_out[base + 0ul] = bfloat(act.x);
        act_out[base + 1ul] = bfloat(act.y);
        act_out[base + 2ul] = bfloat(act.z);
        act_out[base + 3ul] = bfloat(act.w);
    } else {
        if (col0 + 0u < a.cols) act_out[base + 0ul] = bfloat(act.x);
        if (col0 + 1u < a.cols) act_out[base + 1ul] = bfloat(act.y);
        if (col0 + 2u < a.cols) act_out[base + 2ul] = bfloat(act.z);
    }
}

// 3c. Fused unrot(gate) + unrot(up) -> clamped fp32 SwiGLU -> scatter to pick-ordered bf16 act_out (decode affine down_proj)
//     Grid: (ceil(ceil(cols / 128) / 4), rows, 1), TG: (128, 1, 1)
kernel void sioq_rot_swiglu_scatter_bf16(
    device const float*          gate_in       [[buffer(0)]],
    device const float*          up_in         [[buffer(1)]],
    device const uint*           grouped_picks [[buffer(2)]],
    device bfloat*               act_out       [[buffer(3)]],
    constant SioqRotBridgeArgs&  a             [[buffer(4)]],
    uint2                        tgid          [[threadgroup_position_in_grid]],
    uint                         sgi           [[simdgroup_index_in_threadgroup]],
    uint                         lane          [[thread_index_in_simdgroup]])
{
    const uint row   = tgid.y;
    const uint n_blk = (a.cols + 127u) >> 7u;
    const uint blk   = (tgid.x << 2u) + sgi;
    if (row >= a.rows || blk >= n_blk) return;

    const uint  p        = grouped_picks[row];
    const uint  col0     = (blk << 7u) + (lane << 2u);
    const ulong in_base  = ulong(row) * ulong(a.cols) + ulong(col0);
    const ulong out_base = ulong(p) * ulong(a.cols) + ulong(col0);

    float4 g = float4(0.0f);
    float4 u = float4(0.0f);
    if (col0 + 3u < a.cols) {
        g = float4(gate_in[in_base + 0ul], gate_in[in_base + 1ul], gate_in[in_base + 2ul], gate_in[in_base + 3ul]);
        u = float4(up_in[in_base + 0ul],   up_in[in_base + 1ul],   up_in[in_base + 2ul],   up_in[in_base + 3ul]);
    } else {
        if (col0 + 0u < a.cols) { g.x = gate_in[in_base + 0ul]; u.x = up_in[in_base + 0ul]; }
        if (col0 + 1u < a.cols) { g.y = gate_in[in_base + 1ul]; u.y = up_in[in_base + 1ul]; }
        if (col0 + 2u < a.cols) { g.z = gate_in[in_base + 2ul]; u.z = up_in[in_base + 2ul]; }
    }

    if ((a.flags & 1u) != 0u) {
        g = sioq_simd_fwht128(g, lane) * sioq_sign_block_f4(a.seed0, blk, lane);
    }
    if ((a.flags & 2u) != 0u) {
        u = sioq_simd_fwht128(u, lane) * sioq_sign_block_f4(a.seed1, blk, lane);
    }

    if (a.lim > 0.0f) {
        g = min(g, float4(a.lim));
        u = clamp(u, float4(-a.lim), float4(a.lim));
    }
    const float4 act = (g / (float4(1.0f) + exp(-g))) * u;

    if (col0 + 3u < a.cols) {
        act_out[out_base + 0ul] = bfloat(act.x);
        act_out[out_base + 1ul] = bfloat(act.y);
        act_out[out_base + 2ul] = bfloat(act.z);
        act_out[out_base + 3ul] = bfloat(act.w);
    } else {
        if (col0 + 0u < a.cols) act_out[out_base + 0ul] = bfloat(act.x);
        if (col0 + 1u < a.cols) act_out[out_base + 1ul] = bfloat(act.y);
        if (col0 + 2u < a.cols) act_out[out_base + 2ul] = bfloat(act.z);
    }
}

// 4. Fused unrot(down_f32) -> scatter directly to pick-ordered bf16 ye
//    Grid: (ceil(ceil(cols / 128) / 4), rows, 1), TG: (128, 1, 1)
kernel void sioq_unrot_scatter_ye(
    device const float*          grouped_out   [[buffer(0)]],
    device const uint*           grouped_picks [[buffer(1)]],
    device bfloat*               ye_out        [[buffer(2)]],
    constant SioqRotBridgeArgs&  a             [[buffer(3)]],
    uint2                        tgid          [[threadgroup_position_in_grid]],
    uint                         sgi           [[simdgroup_index_in_threadgroup]],
    uint                         lane          [[thread_index_in_simdgroup]])
{
    const uint row   = tgid.y;
    const uint n_blk = (a.cols + 127u) >> 7u;
    const uint blk   = (tgid.x << 2u) + sgi;
    if (row >= a.rows || blk >= n_blk) return;

    const uint  p        = grouped_picks[row];
    const uint  col0     = (blk << 7u) + (lane << 2u);
    const ulong in_base  = ulong(row) * ulong(a.cols) + ulong(col0);
    const ulong out_base = ulong(p) * ulong(a.cols) + ulong(col0);

    float4 v = float4(0.0f);
    if (col0 + 3u < a.cols) {
        v = float4(grouped_out[in_base + 0ul], grouped_out[in_base + 1ul], grouped_out[in_base + 2ul], grouped_out[in_base + 3ul]);
    } else {
        if (col0 + 0u < a.cols) v.x = grouped_out[in_base + 0ul];
        if (col0 + 1u < a.cols) v.y = grouped_out[in_base + 1ul];
        if (col0 + 2u < a.cols) v.z = grouped_out[in_base + 2ul];
    }

    if ((a.flags & 1u) != 0u) {
        v = sioq_simd_fwht128(v, lane) * sioq_sign_block_f4(a.seed0, blk, lane);
    }

    if (col0 + 3u < a.cols) {
        ye_out[out_base + 0ul] = bfloat(v.x);
        ye_out[out_base + 1ul] = bfloat(v.y);
        ye_out[out_base + 2ul] = bfloat(v.z);
        ye_out[out_base + 3ul] = bfloat(v.w);
    } else {
        if (col0 + 0u < a.cols) ye_out[out_base + 0ul] = bfloat(v.x);
        if (col0 + 1u < a.cols) ye_out[out_base + 1ul] = bfloat(v.y);
        if (col0 + 2u < a.cols) ye_out[out_base + 2ul] = bfloat(v.z);
    }
}

#pragma clang fp contract(off)
inline float sioq_mul_add_nc(float acc, float a, float b) { return a * b + acc; }
#pragma clang fp contract(on)

// 4b. Fused unrot(down_f32) + exact non-contracted fp32 weighted combine + shared ys add -> branch_out
//     Matches unrot_scatter_ye + moe_combine.metal bit-for-bit (0-ULP) while eliminating [rows*topk, hidden] ye!
//     Grid: (ceil(ceil(cols / 128) / 4), rows, 1), TG: (128, 1, 1)
kernel void sioq_unrot_combine_branch(
    device const float*          grouped_out    [[buffer(0)]],
    device const uint*           pick_to_assign [[buffer(1)]],
    device const float*          wts            [[buffer(2)]],
    device const bfloat*         ys_in          [[buffer(3)]],
    device bfloat*               branch_out     [[buffer(4)]],
    constant SioqRotBridgeArgs&  a              [[buffer(5)]],
    uint2                        tgid           [[threadgroup_position_in_grid]],
    uint                         sgi            [[simdgroup_index_in_threadgroup]],
    uint                         lane           [[thread_index_in_simdgroup]])
{
    const uint row   = tgid.y;
    const uint n_blk = (a.cols + 127u) >> 7u;
    const uint blk   = (tgid.x << 2u) + sgi;
    if (row >= a.rows || blk >= n_blk) return;

    const uint  topk     = a.ldx;
    const uint  col0     = (blk << 7u) + (lane << 2u);
    const ulong out_base = ulong(row) * ulong(a.cols) + ulong(col0);
    const bool  rot      = (a.flags & 1u) != 0u;
    const float4 sg      = rot ? sioq_sign_block_f4(a.seed0, blk, lane) : float4(1.0f);

    float4 acc = float4(0.0f);
    for (uint k = 0u; k < topk; ++k) {
        const uint  p       = row * topk + k;
        const uint  asn     = pick_to_assign[p];
        const float wk      = wts[p];
        const ulong in_base = ulong(asn) * ulong(a.cols) + ulong(col0);

        float4 v = float4(0.0f);
        if (col0 + 3u < a.cols) {
            v = float4(grouped_out[in_base + 0ul], grouped_out[in_base + 1ul], grouped_out[in_base + 2ul], grouped_out[in_base + 3ul]);
        } else {
            if (col0 + 0u < a.cols) v.x = grouped_out[in_base + 0ul];
            if (col0 + 1u < a.cols) v.y = grouped_out[in_base + 1ul];
            if (col0 + 2u < a.cols) v.z = grouped_out[in_base + 2ul];
        }

        if (rot) {
            v = sioq_simd_fwht128(v, lane) * sg;
        }

        const float y0 = float(bfloat(v.x));
        const float y1 = float(bfloat(v.y));
        const float y2 = float(bfloat(v.z));
        const float y3 = float(bfloat(v.w));
        if (k == 0u) {
            acc = float4(wk * y0, wk * y1, wk * y2, wk * y3);
        } else {
            acc.x = sioq_mul_add_nc(acc.x, wk, y0);
            acc.y = sioq_mul_add_nc(acc.y, wk, y1);
            acc.z = sioq_mul_add_nc(acc.z, wk, y2);
            acc.w = sioq_mul_add_nc(acc.w, wk, y3);
        }
    }

    if (col0 + 3u < a.cols) {
        branch_out[out_base + 0ul] = bfloat(acc.x) + ys_in[out_base + 0ul];
        branch_out[out_base + 1ul] = bfloat(acc.y) + ys_in[out_base + 1ul];
        branch_out[out_base + 2ul] = bfloat(acc.z) + ys_in[out_base + 2ul];
        branch_out[out_base + 3ul] = bfloat(acc.w) + ys_in[out_base + 3ul];
    } else {
        if (col0 + 0u < a.cols) branch_out[out_base + 0ul] = bfloat(acc.x) + ys_in[out_base + 0ul];
        if (col0 + 1u < a.cols) branch_out[out_base + 1ul] = bfloat(acc.y) + ys_in[out_base + 1ul];
        if (col0 + 2u < a.cols) branch_out[out_base + 2ul] = bfloat(acc.z) + ys_in[out_base + 2ul];
    }
}

// 5. GLM parallel decode job builder: (uids, umem, ucount, wts) -> compact SioqMoeJob[] + grouped_*[] + indirect_args[12] + pick_to_assign[]
//    Grid: (1, 1, 1), TG: (128, 1, 1)
kernel void sioq_glm_build_decode_jobs(
    device const int*            uids           [[buffer(0)]],
    device const int*            umem           [[buffer(1)]],
    device const int*            ucount         [[buffer(2)]],
    device const float*          wts            [[buffer(3)]],
    device SioqMoeJob*           jobs           [[buffer(4)]],
    device uint*                 grouped_rows   [[buffer(5)]],
    device float*                grouped_wts    [[buffer(6)]],
    device uint*                 grouped_picks  [[buffer(7)]],
    constant SioqJobBridgeArgs&  a              [[buffer(8)]],
    device uint*                 indirect_args  [[buffer(9)]],
    device uint*                 pick_to_assign [[buffer(10)]],
    uint                         tid            [[thread_index_in_threadgroup]],
    uint                         sgi            [[simdgroup_index_in_threadgroup]],
    uint                         lane           [[thread_index_in_simdgroup]])
{
    threadgroup uint tg_sg_tot[4];
    threadgroup uint tg_run_off;
    threadgroup uint tg_active_jobs;
    if (a.topk == 0u) {
        if (tid == 0u) {
            for (uint i = 0u; i < 12u; ++i) indirect_args[i] = 0u;
        }
        return;
    }
    const uint max_jobs  = (a.max_jobs > 0u) ? min(a.max_jobs, 8192u) : 8192u;
    const uint max_slots = a.rows * a.topk;
    for (uint i = tid; i < max_slots; i += 128u) {
        pick_to_assign[i] = 0u;
    }
    if (tid == 0u) {
        tg_run_off     = 0u;
        tg_active_jobs = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint nu  = uint(max(0, ucount[0]));
    const uint lim = min(nu, max_slots);

    for (uint base = 0u; base < lim; base += 128u) {
        const uint u = base + tid;
        int  mp[16];
        uint cnt = 0u;
        if (u < lim) {
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) {
                const int p = umem[u * 16u + j];
                mp[j] = p;
                if (p >= 0 && cnt == j) {
                    cnt = j + 1u;
                }
            }
        }

        const uint act      = (cnt > 0u) ? 1u : 0u;
        const uint sg_off   = simd_prefix_exclusive_sum(cnt);
        const uint sg_tot   = simd_sum(cnt);
        const uint sg_j_off = simd_prefix_exclusive_sum(act);
        const uint sg_j_tot = simd_sum(act);
        if (lane == 0u) {
            tg_sg_tot[sgi] = (sg_j_tot << 16u) | (sg_tot & 0xFFFFu);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint blk_off   = tg_run_off;
        uint blk_j_off = tg_active_jobs;
        for (uint s = 0u; s < sgi; ++s) {
            const uint packed_s = tg_sg_tot[s];
            blk_off   += (packed_s & 0xFFFFu);
            blk_j_off += (packed_s >> 16u);
        }
        const uint my_off   = blk_off + sg_off;
        const uint my_j_idx = blk_j_off + sg_j_off;

        if (cnt > 0u && my_j_idx < max_jobs) {
            jobs[my_j_idx].expert_id    = uint(uids[u]);
            jobs[my_j_idx].token_offset = my_off;
            jobs[my_j_idx].token_count  = cnt;
            jobs[my_j_idx].m_tiles      = (cnt + 15u) >> 4u;
            for (uint j = 0u; j < cnt; ++j) {
                const uint up   = uint(mp[j]);
                const uint slot = my_off + j;
                if (slot < max_slots && up < max_slots) {
                    grouped_rows[slot]  = up / a.topk;
                    grouped_wts[slot]   = (a.flags != 0u) ? wts[up] : 1.0f;
                    grouped_picks[slot] = up;
                    pick_to_assign[up]  = slot;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint tot_tok = 0u;
            uint tot_job = 0u;
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                tot_tok += (tg_sg_tot[s] & 0xFFFFu);
                tot_job += (tg_sg_tot[s] >> 16u);
            }
            tg_run_off     += tot_tok;
            tg_active_jobs = min(max_jobs, tg_active_jobs + tot_job);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        const uint nj = tg_active_jobs;
        indirect_args[ 0] = a.s0 >> 5u;         // single gate/up: inter / 32
        indirect_args[ 1] = nj;
        indirect_args[ 2] = 1u;
        indirect_args[ 3] = 0u;
        indirect_args[ 4] = a.cols >> 5u;       // down: hidden / 32
        indirect_args[ 5] = nj;
        indirect_args[ 6] = 1u;
        indirect_args[ 7] = 0u;
        indirect_args[ 8] = (a.s0 << 1u) >> 5u; // dual gate+up: (2 * inter) / 32
        indirect_args[ 9] = nj;
        indirect_args[10] = 1u;
        indirect_args[11] = 0u;
    }
}

// 6. GLM parallel sorted prompt job builder (compacts active experts + coalesces slot gather + emits indirect_args[8])
//    Grid: (1, 1, 1), TG: (256, 1, 1)
kernel void sioq_glm_build_sorted_jobs(
    device const int*            offsets        [[buffer(0)]],
    device const int*            order          [[buffer(1)]],
    device SioqMoeJob*           jobs           [[buffer(2)]],
    device uint*                 grouped_rows   [[buffer(3)]],
    device float*                grouped_wts    [[buffer(4)]],
    device uint*                 grouped_picks  [[buffer(5)]],
    constant SioqJobBridgeArgs&  a              [[buffer(6)]],
    device uint*                 indirect_args  [[buffer(7)]],
    device uint*                 pick_to_assign [[buffer(8)]],
    uint                         tid            [[thread_index_in_threadgroup]],
    uint                         sgi            [[simdgroup_index_in_threadgroup]],
    uint                         lane           [[thread_index_in_simdgroup]])
{
    threadgroup uint tg_sg_cnt[8];
    threadgroup uint tg_active_jobs;
    if (tid == 0u) {
        tg_active_jobs = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_slots = a.rows * a.topk;
    const uint slice_cnt   = (a.s1 > a.s0) ? (a.s1 - a.s0) : 0u;

    // 1. Coalesced parallel fill of grouped_rows / grouped_wts / grouped_picks / pick_to_assign across all 256 threads
    for (uint loc = tid; loc < slice_cnt; loc += 256u) {
        const uint p        = uint(order[a.s0 + loc]);
        grouped_rows[loc]   = p / a.topk;
        grouped_wts[loc]    = 1.0f;
        grouped_picks[loc]  = p;
        pick_to_assign[p]   = loc;
    }

    // 2. Parallel prefix compaction of non-empty experts, splitting >32-token experts into M=32 2-tile jobs!
    for (uint base = 0u; base < a.experts; base += 256u) {
        const uint e = base + tid;
        uint cnt     = 0u;
        uint c_start = 0u;
        if (e < a.experts) {
            const uint e_start = uint(offsets[e]);
            const uint e_end   = (e + 1u < a.experts) ? uint(offsets[e + 1u]) : total_slots;
            c_start = max(e_start, a.s0);
            const uint c_end = min(e_end, a.s1);
            cnt = (c_end > c_start) ? (c_end - c_start) : 0u;
        }

        const uint n_ck   = (cnt + 31u) >> 5u;
        const uint sg_off = simd_prefix_exclusive_sum(n_ck);
        const uint sg_tot = simd_sum(n_ck);
        if (lane == 0u) {
            tg_sg_cnt[sgi] = sg_tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint my_idx = tg_active_jobs + sg_off;
        for (uint s = 0u; s < sgi; ++s) {
            my_idx += tg_sg_cnt[s];
        }
        for (uint ck = 0u; ck < n_ck; ++ck) {
            const uint sub_off = ck << 5u;
            const uint sub_cnt = min(32u, cnt - sub_off);
            const uint j_idx   = my_idx + ck;
            if (j_idx < 8192u) {
                jobs[j_idx].expert_id    = e;
                jobs[j_idx].token_offset = (c_start - a.s0) + sub_off;
                jobs[j_idx].token_count  = sub_cnt;
                jobs[j_idx].m_tiles      = (sub_cnt + 15u) >> 4u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint blk_tot = 0u;
            #pragma unroll
            for (uint s = 0u; s < 8u; ++s) {
                blk_tot += tg_sg_cnt[s];
            }
            tg_active_jobs = min(8192u, tg_active_jobs + blk_tot);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        const uint nj = tg_active_jobs;
        indirect_args[ 0] = a.max_jobs >> 5u;         // single gate/up: inter / 32
        indirect_args[ 1] = nj;
        indirect_args[ 2] = 1u;
        indirect_args[ 3] = 0u;
        indirect_args[ 4] = a.cols >> 5u;             // down: hidden / 32
        indirect_args[ 5] = nj;
        indirect_args[ 6] = 1u;
        indirect_args[ 7] = 0u;
        indirect_args[ 8] = (a.max_jobs << 1u) >> 5u; // dual gate+up: (2 * inter) / 32
        indirect_args[ 9] = nj;
        indirect_args[10] = 1u;
        indirect_args[11] = 0u;
    }
}

// 7. DeepSeek-V4.1 plan -> SioqMoeJob[] + grouped_rows[] + grouped_wts_{ones,route}[]
//    Consumes tf_dsv41_route_plan's (slots[3*u], nslots[0], pairs[pos], wts[p]).
//    Grid: (1, 1, 1), TG: (128, 1, 1)
kernel void sioq_dsv41_plan_to_jobs(
    device const uint*           slots            [[buffer(0)]],
    device const uint*           nslots           [[buffer(1)]],
    device const uint*           pairs            [[buffer(2)]],
    device const float*          wts              [[buffer(3)]],
    device SioqMoeJob*           jobs             [[buffer(4)]],
    device uint*                 grouped_rows     [[buffer(5)]],
    device float*                grouped_wts_ones [[buffer(6)]],
    device float*                grouped_wts_rt   [[buffer(7)]],
    constant SioqJobBridgeArgs&  a                [[buffer(8)]],
    uint                         tid              [[thread_index_in_threadgroup]],
    uint                         nt               [[threads_per_threadgroup]])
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

// 7b. R46.2: Mixed-expert-bank plan -> jobs + per-slot `slot_is_rot` (0 = hot MXFP4, 1 = cold trellis FWHT)
kernel void sioq_dsv41_plan_to_jobs_mixed(
    device const uint*                 slots            [[buffer(0)]],
    device const uint*                 nslots           [[buffer(1)]],
    device const uint*                 pairs            [[buffer(2)]],
    device const float*                wts              [[buffer(3)]],
    device const SioqExpertTierEntry*  tier_table       [[buffer(4)]],
    device SioqMoeJob*                 jobs             [[buffer(5)]],
    device uint*                       grouped_rows     [[buffer(6)]],
    device float*                      grouped_wts_ones [[buffer(7)]],
    device float*                      grouped_wts_rt   [[buffer(8)]],
    device uint*                       slot_is_rot      [[buffer(9)]],
    constant SioqJobBridgeArgs&        a                [[buffer(10)]],
    uint                               tid              [[thread_index_in_threadgroup]],
    uint                               nt               [[threads_per_threadgroup]])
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
            const uint is_rot = (tier_table[eid].sub_tier != SIOQ_TIER_NATIVE_MXFP4) ? 1u : 0u;
            for (uint k = 0u; k < cnt; ++k) {
                slot_is_rot[off + k] = is_rot;
            }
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

// 7c. R46.2: Mixed-expert-bank SwiGLU bridge (hot MXFP4 slots skip FWHT; cold trellis slots run FWHT)
kernel void sioq_rot_swiglu_rot_half_mixed(
    device const float*          gate_in     [[buffer(0)]],
    device const float*          up_in       [[buffer(1)]],
    device half*                 act_out     [[buffer(2)]],
    device const uint*           slot_is_rot [[buffer(3)]],
    constant SioqRotBridgeArgs&  a           [[buffer(4)]],
    uint2                        tgid        [[threadgroup_position_in_grid]],
    uint                         sgi         [[simdgroup_index_in_threadgroup]],
    uint                         lane        [[thread_index_in_simdgroup]])
{
    const uint row   = tgid.y;
    const uint n_blk = (a.cols + 127u) >> 7u;
    const uint blk   = (tgid.x << 2u) + sgi;
    if (row >= a.rows || blk >= n_blk) return;

    const bool do_rot = (slot_is_rot[row] != 0u);
    if (!do_rot && (a.flags & 8u) != 0u) return; // R49: hot MXFP4 already wrote act_out directly via vec16_up_mixed!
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

    if (do_rot && (a.flags & 1u) != 0u) g = sioq_simd_fwht128(g, lane) * sioq_sign_block_f4(a.seed0, blk, lane);
    if (do_rot && (a.flags & 2u) != 0u) u = sioq_simd_fwht128(u, lane) * sioq_sign_block_f4(a.seed1, blk, lane);

    if (a.lim > 0.0f) {
        g = min(g, float4(a.lim));
        u = clamp(u, float4(-a.lim), float4(a.lim));
    }
    float4 act = (g / (float4(1.0f) + exp(-g))) * u;

    if (do_rot && (a.flags & 4u) != 0u) act = sioq_simd_fwht128(act * sioq_sign_block_f4(a.seed2, blk, lane), lane);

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

// 7d. R46.2: Mixed-expert-bank output bridge (hot MXFP4 slots cast f32->bf16; cold trellis slots unrot H_128*D_L->bf16)
kernel void sioq_f32_unrot_to_bf16_mixed(
    device const float*          in          [[buffer(0)]],
    device bfloat*               out         [[buffer(1)]],
    device const uint*           slot_is_rot [[buffer(2)]],
    constant SioqRotBridgeArgs&  a           [[buffer(3)]],
    uint2                        tgid        [[threadgroup_position_in_grid]],
    uint                         sgi         [[simdgroup_index_in_threadgroup]],
    uint                         lane        [[thread_index_in_simdgroup]])
{
    const uint row   = tgid.y;
    const uint n_blk = (a.cols + 127u) >> 7u;
    const uint blk   = (tgid.x << 2u) + sgi;
    if (row >= a.rows || blk >= n_blk) return;

    const bool do_rot = (slot_is_rot[row] != 0u);
    if (!do_rot && (a.flags & 8u) != 0u) return; // R49: hot MXFP4 already wrote eout directly via vec16_down_mixed!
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
        const float4 sg = sioq_sign_block_f4(a.seed0, blk, lane);
        v = sioq_simd_fwht128(v, lane) * sg;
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
// 8. GLM-5.3-Flash SLC-Resident FP4+FP16 NAX Head & Certified Exact Q8G64 Head
//    - Stage 0 (`sioq_glm_cert_xnorm`): computes exact L2 norm `||x_r||_2` +
//      resets `indirect[0..7] = 0` & `cert_stats[0] = 1`
//    - Stage 1 (`sioq_glm_fp4h_dec_f32` with `flags & 1`): M5 NAX FP4+FP16
//      (`340.9 MiB` < 512 MiB SLC!) computes `ub[r, v] = W_hat_v.x_r + ||x_r||*err_v`
//    - Stage 2 (`sioq_glm_cert_shortlist128`): selects 128 top-UB candidates +
//      exact max UB `ub_out[r]` across all remaining `N - 128` tokens
//    - Stage 3 (`sioq_glm_cert_refine_q8g64`): evaluates 0-ULP bit-identical
//      `tf_rp_rows<1, 1, 8, false>` dot products on ONLY the 128 candidates
//    - Stage 4 (`sioq_glm_cert_decide`): checks `win_bf - bf_margin > ub_out[r]`
//      for all `r = 0..R-1`; writes `picks[r]` directly when certified, or arms
//      zero-sync `dispatchIndirect` for `glm_rows_q8` + `glm_argmax` on near-ties!
// ============================================================================

struct SioqGlmFp4Args {
    uint K;
    uint N;
    uint R;
    uint x_row_stride;
    uint y_row_stride;
    uint flags; // bit 0: cert_mode (adds ||x_r||_2 * err_v)
    uint pad0;
    uint pad1;
};

template <typename OutT>
inline void sioq_glm_fp4h_dec_impl(
    device const bfloat*       X,
    device const uchar*        W_fp4,
    device const half*         S_f16,
    device OutT*               Y,
    constant SioqGlmFp4Args&   a,
    device const float*        x_nrm,
    device const float*        err_v,
    threadgroup float*         tg_part,
    uint2                      tg,
    uint                       c,
    uint                       lane)
{
    constexpr auto shape = matmul2d_descriptor(
        16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<shape, execution_simdgroup> op;
    typedef tensor<device metal_fp4_e2m1_format, SioqDE2, tensor_inline> BT;

    const uint n0     = tg.x << 5u;
    const uint r_base = tg.y << 4u;
    if (n0 >= a.N || r_base >= a.R) return;

    const uint G       = a.K >> 5u;
    const uint g_start = (G * c) >> 2u;
    const uint g_end   = (G * (c + 1u)) >> 2u;

    const uint hx = (lane & 8u) + ((lane & 1u) << 2u);
    const uint hy = ((lane & 16u) >> 2u) | ((lane >> 1u) & 3u);

    const ulong rb0 = ulong(min(r_base + hy,      a.R - 1u)) * ulong(a.x_row_stride);
    const ulong rb1 = ulong(min(r_base + hy + 8u, a.R - 1u)) * ulong(a.x_row_stride);

    device const uchar* rm = W_fp4 + ulong(n0) * ulong(a.K >> 1u);
    BT b_rm((metal::__tensor_detail::__tensor_data_handle_t<device metal_fp4_e2m1_format>)(rm),
            SioqDE2(int32_t(a.K), 32));
    device const half* Sn_base = S_f16 + ulong(tg.x) * ulong(G) * 32ul;

    auto left = op.template get_left_input_cooperative_tensor<half, metal_fp4_e2m1_format, float>();
    auto acc  = op.template get_destination_cooperative_tensor<
                    metal::remove_addrspace_t<decltype(left)>,
                    metal::remove_addrspace_t<BT>,
                    float>();

    float cur[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) cur[i] = 0.0f;

    const bool  cert_mode = (a.flags & 1u) != 0u;
    const float x_pre     = cert_mode ? 16.0f : 1.0f;
    for (uint g = g_start; g < g_end; ++g) {
        const ulong k_off = ulong(g << 5u);
        const bfloat4 a0 = *(device const bfloat4*)(X + rb0 + k_off + ulong(hx));
        const bfloat4 a1 = *(device const bfloat4*)(X + rb0 + k_off + ulong(16u + hx));
        const bfloat4 b0 = *(device const bfloat4*)(X + rb1 + k_off + ulong(hx));
        const bfloat4 b1 = *(device const bfloat4*)(X + rb1 + k_off + ulong(16u + hx));
        if (cert_mode) {
            left[0]  = half(clamp(float(a0.x) * x_pre, -65504.0f, 65504.0f));
            left[1]  = half(clamp(float(a0.y) * x_pre, -65504.0f, 65504.0f));
            left[2]  = half(clamp(float(a0.z) * x_pre, -65504.0f, 65504.0f));
            left[3]  = half(clamp(float(a0.w) * x_pre, -65504.0f, 65504.0f));
            left[4]  = half(clamp(float(b0.x) * x_pre, -65504.0f, 65504.0f));
            left[5]  = half(clamp(float(b0.y) * x_pre, -65504.0f, 65504.0f));
            left[6]  = half(clamp(float(b0.z) * x_pre, -65504.0f, 65504.0f));
            left[7]  = half(clamp(float(b0.w) * x_pre, -65504.0f, 65504.0f));
            left[8]  = half(clamp(float(a1.x) * x_pre, -65504.0f, 65504.0f));
            left[9]  = half(clamp(float(a1.y) * x_pre, -65504.0f, 65504.0f));
            left[10] = half(clamp(float(a1.z) * x_pre, -65504.0f, 65504.0f));
            left[11] = half(clamp(float(a1.w) * x_pre, -65504.0f, 65504.0f));
            left[12] = half(clamp(float(b1.x) * x_pre, -65504.0f, 65504.0f));
            left[13] = half(clamp(float(b1.y) * x_pre, -65504.0f, 65504.0f));
            left[14] = half(clamp(float(b1.z) * x_pre, -65504.0f, 65504.0f));
            left[15] = half(clamp(float(b1.w) * x_pre, -65504.0f, 65504.0f));
        } else {
            left[0]  = half(a0.x); left[1]  = half(a0.y); left[2]  = half(a0.z); left[3]  = half(a0.w);
            left[4]  = half(b0.x); left[5]  = half(b0.y); left[6]  = half(b0.z); left[7]  = half(b0.w);
            left[8]  = half(a1.x); left[9]  = half(a1.y); left[10] = half(a1.z); left[11] = half(a1.w);
            left[12] = half(b1.x); left[13] = half(b1.y); left[14] = half(b1.z); left[15] = half(b1.w);
        }

        auto wg = b_rm.slice<32, 32>(int(k_off), 0);
        op.run(left, wg, acc);

        const float ms = (n0 + lane < a.N) ? float(Sn_base[ulong(g) * 32ul + ulong(lane)]) : 0.0f;
        float sc[8];
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) sc[j] = simd_shuffle(ms, ushort(hx + (j & 3u) + ((j >> 2u) << 4u)));
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) cur[i] = fma(acc[i], sc[(i & 3u) | ((i >> 1u) & 4u)], cur[i]);
    }

    const uint sub_r = min(16u, a.R - r_base);
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        const uint lr = hy + (((i >> 2u) & 1u) << 3u);
        if (lr < sub_r) {
            const uint col = hx + (i & 3u) + ((i >> 3u) << 4u);
            tg_part[c * 512u + lr * 32u + col] = cur[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float ev_col = (cert_mode && (n0 + lane < a.N)) ? err_v[n0 + lane] : 0.0f;
    for (uint lr = c; lr < sub_r; lr += 4u) {
        const uint elem = lr * 32u + lane;
        const float s01 = tg_part[0u * 512u + elem] + tg_part[1u * 512u + elem];
        const float s23 = tg_part[2u * 512u + elem] + tg_part[3u * 512u + elem];
        float out_v = s01 + s23;
        if (cert_mode) {
            const float xn = x_nrm[r_base + lr];
            out_v = isfinite(xn) ? fma(xn, ev_col, out_v * (1.0f / 16.0f)) : INFINITY;
        }
        if (n0 + lane < a.N) {
            Y[ulong(r_base + lr) * ulong(a.y_row_stride) + ulong(n0 + lane)] = OutT(out_v);
        }
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void sioq_glm_fp4h_dec_f32(
    device const bfloat*     X     [[buffer(0)]],
    device const uchar*      W_fp4 [[buffer(1)]],
    device const half*       S_f16 [[buffer(2)]],
    device float*            Y     [[buffer(3)]],
    constant SioqGlmFp4Args& a     [[buffer(4)]],
    device const float*      x_nrm [[buffer(5)]],
    device const float*      err_v [[buffer(6)]],
    uint2                    tg    [[threadgroup_position_in_grid]],
    uint                     c     [[simdgroup_index_in_threadgroup]],
    uint                     lane  [[thread_index_in_simdgroup]])
{
    threadgroup float tg_part[4 * 16 * 32]; // 8 KiB -> 3 TGs/core on M5!
    sioq_glm_fp4h_dec_impl<float>(X, W_fp4, S_f16, Y, a, x_nrm, err_v, tg_part, tg, c, lane);
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void sioq_glm_fp4h_dec_bf16(
    device const bfloat*     X     [[buffer(0)]],
    device const uchar*      W_fp4 [[buffer(1)]],
    device const half*       S_f16 [[buffer(2)]],
    device bfloat*           Y     [[buffer(3)]],
    constant SioqGlmFp4Args& a     [[buffer(4)]],
    device const float*      x_nrm [[buffer(5)]],
    device const float*      err_v [[buffer(6)]],
    uint2                    tg    [[threadgroup_position_in_grid]],
    uint                     c     [[simdgroup_index_in_threadgroup]],
    uint                     lane  [[thread_index_in_simdgroup]])
{
    threadgroup float tg_part[4 * 16 * 32]; // 8 KiB -> 3 TGs/core on M5!
    sioq_glm_fp4h_dec_impl<bfloat>(X, W_fp4, S_f16, Y, a, x_nrm, err_v, tg_part, tg, c, lane);
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void sioq_glm_cert_xnorm(
    device const bfloat*     X          [[buffer(0)]],
    device float*            x_norm     [[buffer(1)]],
    device uint*             indirect   [[buffer(2)]],
    device uint*             cert_stats [[buffer(3)]],
    constant SioqGlmFp4Args& a          [[buffer(4)]],
    uint                     r          [[threadgroup_position_in_grid]],
    uint                     t          [[thread_index_in_threadgroup]],
    uint                     sg         [[simdgroup_index_in_threadgroup]],
    uint                     lane       [[thread_index_in_simdgroup]])
{
    threadgroup float tg_sq[8];
    threadgroup float tg_mx[8];
    if (r == 0u && t < 12u) {
        indirect[t] = 0u;
        if (t == 0u) cert_stats[0] = 1u;
    }
    if (r >= a.R) return;

    device const bfloat* xr = X + ulong(r) * ulong(a.x_row_stride);
    float sq = 0.0f;
    float mx = 0.0f;
    for (uint k = t; k < a.K; k += 256u) {
        const float v = float(xr[k]);
        sq = fma(v, v, sq);
        mx = (v == v) ? fmax(mx, fabs(v)) : INFINITY;
    }
    sq = simd_sum(sq);
    mx = simd_max(mx);
    if (lane == 0u) {
        tg_sq[sg] = sq;
        tg_mx[sg] = mx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float tot_sq = simd_sum((lane < 8u) ? tg_sq[lane] : 0.0f);
        const float tot_mx = simd_max((lane < 8u) ? tg_mx[lane] : 0.0f);
        if (lane == 0u) {
            x_norm[r] = (isfinite(tot_sq) && isfinite(tot_mx) && tot_mx <= 4000.0f)
                ? (precise::sqrt(tot_sq) * 1.001f + 1.0e-5f)
                : INFINITY;
        }
    }
}

[[kernel, max_total_threads_per_threadgroup(1024)]]
void sioq_glm_cert_shortlist128(
    device const float*      UB       [[buffer(0)]],
    device uint*             cand_idx [[buffer(1)]],
    device float*            ub_out   [[buffer(2)]],
    constant SioqGlmFp4Args& a        [[buffer(3)]],
    uint                     r        [[threadgroup_position_in_grid]],
    uint                     t        [[thread_index_in_threadgroup]],
    uint                     sg       [[simdgroup_index_in_threadgroup]],
    uint                     lane     [[thread_index_in_simdgroup]])
{
    threadgroup float tg_rem[32];
    if (r >= a.R) return;

    device const float* row = UB + ulong(r) * ulong(a.y_row_stride);
    float u0 = -INFINITY, u1 = -INFINITY, u_rest = -INFINITY;
    uint  i0 = 0xFFFFFFFFu, i1 = 0xFFFFFFFFu;

    for (uint v = t; v < a.N; v += 1024u) {
        const float raw = row[v];
        const float uv  = (raw == raw) ? raw : INFINITY;
        if (uv > u0) {
            u_rest = fmax(u_rest, u1);
            u1 = u0; i1 = i0;
            u0 = uv; i0 = v;
        } else if (uv > u1) {
            u_rest = fmax(u_rest, u1);
            u1 = uv; i1 = v;
        } else {
            u_rest = fmax(u_rest, uv);
        }
    }

    for (uint step = 0u; step < 4u; ++step) {
        float bu = u0;
        uint  bi = i0;
        for (ushort off = 16u; off > 0u; off >>= 1u) {
            const float ou = simd_shuffle_xor(bu, off);
            const uint  oi = simd_shuffle_xor(bi, off);
            if (oi < a.N && (bi >= a.N || ou > bu || (ou == bu && oi < bi))) {
                bu = ou;
                bi = oi;
            }
        }
        if (lane == 0u) {
            cand_idx[r * 128u + sg * 4u + step] = (bi < a.N) ? bi : 0u;
        }
        if (bi < a.N && i0 == bi) {
            u0 = u1;
            i0 = i1;
            u1 = -INFINITY;
            i1 = 0xFFFFFFFFu;
        }
    }

    float my_rem = fmax(fmax(u0, u1), u_rest);
    if (my_rem != my_rem) my_rem = INFINITY;
    const float sg_rem = simd_max(my_rem);
    if (lane == 0u) tg_rem[sg] = sg_rem;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float r_rem = simd_max(tg_rem[lane]);
        if (lane == 0u) ub_out[r] = r_rem;
    }
}

// 0-ULP bit-identical replication of `glm_rows_q8` (`tf_rp_rows<1, 1, 8, false>`, group=64)
// on ONLY the 128 shortlisted candidates (`32` TGs * `4` SGs = `128` SGs per row `r`, 0 B TG SRAM!).
[[kernel, max_total_threads_per_threadgroup(128)]]
void sioq_glm_cert_refine_q8g64(
    device const bfloat*     X          [[buffer(0)]],
    device const uchar*      W_q8       [[buffer(1)]],
    device const bfloat*     S_bf       [[buffer(2)]],
    device const bfloat*     B_bf       [[buffer(3)]],
    device const uint*       cand_idx   [[buffer(4)]],
    device float*            cand_exact [[buffer(5)]],
    constant SioqGlmFp4Args& a          [[buffer(6)]],
    uint2                    tg         [[threadgroup_position_in_grid]],
    uint                     sgi        [[simdgroup_index_in_threadgroup]],
    uint                     lane       [[thread_index_in_simdgroup]])
{
    const uint cand_slot = (tg.x << 2u) + sgi;
    const uint r         = tg.y;
    if (cand_slot >= 128u || r >= a.R) return;

    const uint vn = min(cand_idx[r * 128u + cand_slot], a.N - 1u);
    const uint kg = a.K >> 6u;
    const uint full = (a.K >> 9u) << 9u;

    device const uchar*  w  = W_q8 + ulong(vn) * ulong(a.K) + ulong(lane * 16u);
    device const bfloat* sc = S_bf + ulong(vn) * ulong(kg)  + ulong(lane >> 2u);
    device const bfloat* bi = B_bf + ulong(vn) * ulong(kg)  + ulong(lane >> 2u);
    device const bfloat* xr = X    + ulong(r)  * ulong(a.x_row_stride) + ulong(lane * 16u);

    float acc = 0.0f;
    for (uint k0 = 0u; k0 <= full; k0 += 512u) {
        if (k0 == full && !(full < a.K && lane < ((a.K - full) >> 4u))) break;
        device const bfloat* xp = xr + k0;
        float xt[16];
        float sum = 0.0f;
        for (int i = 0; i < 16; i += 4) {
            const bfloat v0 = xp[i], v1 = xp[i + 1], v2 = xp[i + 2], v3 = xp[i + 3];
            sum += float(v0); sum += float(v1); sum += float(v2); sum += float(v3);
            xt[i] = float(v0); xt[i + 1] = float(v1); xt[i + 2] = float(v2); xt[i + 3] = float(v3);
        }
        float accum = 0.0f;
        for (int i = 0; i < 4; i++) {
            accum += (xt[4 * i] * float(w[4 * i]) + xt[4 * i + 1] * float(w[4 * i + 1]) +
                      xt[4 * i + 2] * float(w[4 * i + 2]) + xt[4 * i + 3] * float(w[4 * i + 3]));
        }
        acc += float(sc[0]) * accum + sum * float(bi[0]);
        w  += 512u;
        sc += 8u;
        bi += 8u;
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        cand_exact[r * 128u + cand_slot] = acc;
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void sioq_glm_cert_decide(
    device const uint*       cand_idx   [[buffer(0)]],
    device const float*      cand_exact [[buffer(1)]],
    device const float*      ub_out     [[buffer(2)]],
    device uint*             picks_out  [[buffer(3)]],
    device uint*             cert_stats [[buffer(4)]],
    device uint*             indirect   [[buffer(5)]],
    constant SioqGlmFp4Args& a          [[buffer(6)]],
    device uint*             fb_rows    [[buffer(7)]],
    uint                     t          [[thread_index_in_threadgroup]],
    uint                     c          [[simdgroup_index_in_threadgroup]],
    uint                     lane       [[thread_index_in_simdgroup]])
{
    threadgroup float tg_val[4];
    threadgroup uint  tg_id[4];

    uint n_fb = 0u;
    for (uint r = 0u; r < a.R; ++r) {
        const float raw_v = cand_exact[r * 128u + t];
        uint  bi = cand_idx[r * 128u + t];
        float bv = -INFINITY;
        if ((raw_v == raw_v) && bi < a.N) {
            bv = float(bfloat(raw_v));
        } else {
            bi = a.N;
        }
        for (ushort off = 16u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_xor(bv, off);
            const uint  oi = simd_shuffle_xor(bi, off);
            if (oi < a.N && (bi >= a.N || ov > bv || (ov == bv && oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) {
            tg_val[c] = bv;
            tg_id[c]  = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0u) {
            float win_v = tg_val[0];
            uint  win_i = tg_id[0];
            for (uint q = 1u; q < 4u; ++q) {
                const float ov = tg_val[q];
                const uint  oi = tg_id[q];
                if (oi < a.N && (win_i >= a.N || ov > win_v || (ov == win_v && oi < win_i))) {
                    win_v = ov;
                    win_i = oi;
                }
            }
            picks_out[r] = (win_i < a.N) ? win_i : 0u;
            const float ubo = ub_out[r];
            // Full 1-ULP bfloat safety margin: guarantees NO non-shortlisted token can round to >= win_v in bfloat!
            const float bf_margin = fmax(fabs(win_v) * 0x1p-7f, 1.0e-5f);
            if (!(win_i < a.N && isfinite(win_v) && isfinite(ubo) && (win_v - bf_margin > ubo))) {
                fb_rows[n_fb] = r;
                n_fb += 1u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (t == 0u) {
        cert_stats[3]  = n_fb;
        cert_stats[4] += (a.R - n_fb); // cumulative certified rows
        cert_stats[5] += n_fb;         // cumulative fallback rows
        if (n_fb > 0u) {
            cert_stats[0]  = 0u;
            cert_stats[2] += 1u;
            // Arm selective fallback `sioq_glm_cert_fallback_q8g64`: Grid ((N + 3) / 4, 1, 1)
            indirect[0] = (a.N + 3u) >> 2u;
            indirect[1] = 1u;
            indirect[2] = 1u;
            // Arm `glm_argmax` over ONLY the `n_fb` uncertified rows: Grid (n_fb, 1, 1)
            indirect[4] = n_fb;
            indirect[5] = 1u;
            indirect[6] = 1u;
            // Arm `sioq_glm_cert_scatter_fb`: Grid (1, 1, 1)
            indirect[8]  = 1u;
            indirect[9]  = 1u;
            indirect[10] = 1u;
        } else {
            cert_stats[1] += 1u;
        }
    }
}

// Selective per-row exact 0-ULP Q8G64 fallback: evaluates ONLY the `n_fb = cert_stats[3]` uncertified rows
// (`fb_rows[0..n_fb-1]`) in 4-row / 1-row weight-reusing passes into compact `logits_out[0..n_fb-1, 0..N-1]`!
[[kernel, max_total_threads_per_threadgroup(64)]]
void sioq_glm_cert_fallback_q8g64(
    device const bfloat*     X          [[buffer(0)]],
    device const uchar*      W_q8       [[buffer(1)]],
    device const bfloat*     S_bf       [[buffer(2)]],
    device const bfloat*     B_bf       [[buffer(3)]],
    device const uint*       fb_rows    [[buffer(4)]],
    device const uint*       cert_stats [[buffer(5)]],
    device bfloat*           logits_out [[buffer(6)]],
    constant SioqGlmFp4Args& a          [[buffer(7)]],
    uint                     tg_x       [[threadgroup_position_in_grid]],
    uint                     sgi        [[simdgroup_index_in_threadgroup]],
    uint                     lane       [[thread_index_in_simdgroup]])
{
    const uint n_fb = cert_stats[3];
    const uint col0 = (tg_x * 2u + sgi) * 2u;
    if (n_fb == 0u || col0 >= a.N) return;

    const uint cols = min(2u, a.N - col0);
    const uint kg   = a.K >> 6u;
    const uint full = (a.K >> 9u) << 9u;

    device const uchar*  wr = W_q8 + ulong(col0) * ulong(a.K) + ulong(lane * 16u);
    device const bfloat* sr = S_bf + ulong(col0) * ulong(kg)  + ulong(lane >> 2u);
    device const bfloat* br = B_bf + ulong(col0) * ulong(kg)  + ulong(lane >> 2u);

    uint m = 0u;
    for (; m + 4u <= n_fb; m += 4u) {
        const ulong r0 = ulong(fb_rows[m + 0u]) * ulong(a.x_row_stride) + ulong(lane * 16u);
        const ulong r1 = ulong(fb_rows[m + 1u]) * ulong(a.x_row_stride) + ulong(lane * 16u);
        const ulong r2 = ulong(fb_rows[m + 2u]) * ulong(a.x_row_stride) + ulong(lane * 16u);
        const ulong r3 = ulong(fb_rows[m + 3u]) * ulong(a.x_row_stride) + ulong(lane * 16u);
        float acc[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
        device const uchar*  w  = wr;
        device const bfloat* sc = sr;
        device const bfloat* bi = br;
        for (uint k0 = 0u; k0 <= full; k0 += 512u) {
            if (k0 == full && !(full < a.K && lane < ((a.K - full) >> 4u))) break;
            const ulong rows_off[4] = {r0 + k0, r1 + k0, r2 + k0, r3 + k0};
            float xt[4][16];
            float sum[4];
            for (uint b = 0u; b < 4u; ++b) {
                device const bfloat* xp = X + rows_off[b];
                float s = 0.0f;
                for (int i = 0; i < 16; i += 4) {
                    const bfloat v0 = xp[i], v1 = xp[i + 1], v2 = xp[i + 2], v3 = xp[i + 3];
                    s += float(v0); s += float(v1); s += float(v2); s += float(v3);
                    xt[b][i] = float(v0); xt[b][i + 1] = float(v1); xt[b][i + 2] = float(v2); xt[b][i + 3] = float(v3);
                }
                sum[b] = s;
            }
            for (uint j = 0u; j < cols; ++j) {
                device const uchar* wj = w + ulong(j) * ulong(a.K);
                float q[16];
                for (int i = 0; i < 16; ++i) q[i] = float(wj[i]);
                const float sc_j = float(sc[ulong(j) * ulong(kg)]);
                const float bi_j = float(bi[ulong(j) * ulong(kg)]);
                for (uint b = 0u; b < 4u; ++b) {
                    float accum = 0.0f;
                    for (int i = 0; i < 4; ++i) {
                        accum += (xt[b][4 * i] * q[4 * i] + xt[b][4 * i + 1] * q[4 * i + 1] +
                                  xt[b][4 * i + 2] * q[4 * i + 2] + xt[b][4 * i + 3] * q[4 * i + 3]);
                    }
                    acc[b][j] += sc_j * accum + sum[b] * bi_j;
                }
            }
            w  += 512u;
            sc += 8u;
            bi += 8u;
        }
        for (uint j = 0u; j < cols; ++j) {
            for (uint b = 0u; b < 4u; ++b) acc[b][j] = simd_sum(acc[b][j]);
        }
        if (lane == 0u) {
            for (uint b = 0u; b < 4u; ++b) {
                for (uint j = 0u; j < cols; ++j) {
                    logits_out[ulong(m + b) * ulong(a.N) + ulong(col0 + j)] = bfloat(acc[b][j]);
                }
            }
        }
    }

    for (; m < n_fb; ++m) {
        const ulong r0 = ulong(fb_rows[m]) * ulong(a.x_row_stride) + ulong(lane * 16u);
        float acc0 = 0.0f, acc1 = 0.0f;
        device const uchar*  w  = wr;
        device const bfloat* sc = sr;
        device const bfloat* bi = br;
        for (uint k0 = 0u; k0 <= full; k0 += 512u) {
            if (k0 == full && !(full < a.K && lane < ((a.K - full) >> 4u))) break;
            device const bfloat* xp = X + r0 + k0;
            float xt[16];
            float sum = 0.0f;
            for (int i = 0; i < 16; i += 4) {
                const bfloat v0 = xp[i], v1 = xp[i + 1], v2 = xp[i + 2], v3 = xp[i + 3];
                sum += float(v0); sum += float(v1); sum += float(v2); sum += float(v3);
                xt[i] = float(v0); xt[i + 1] = float(v1); xt[i + 2] = float(v2); xt[i + 3] = float(v3);
            }
            {
                float accum = 0.0f;
                for (int i = 0; i < 4; ++i) {
                    accum += (xt[4 * i] * float(w[4 * i]) + xt[4 * i + 1] * float(w[4 * i + 1]) +
                              xt[4 * i + 2] * float(w[4 * i + 2]) + xt[4 * i + 3] * float(w[4 * i + 3]));
                }
                acc0 += float(sc[0]) * accum + sum * float(bi[0]);
            }
            if (cols > 1u) {
                device const uchar* w1 = w + ulong(a.K);
                float accum = 0.0f;
                for (int i = 0; i < 4; ++i) {
                    accum += (xt[4 * i] * float(w1[4 * i]) + xt[4 * i + 1] * float(w1[4 * i + 1]) +
                              xt[4 * i + 2] * float(w1[4 * i + 2]) + xt[4 * i + 3] * float(w1[4 * i + 3]));
                }
                acc1 += float(sc[kg]) * accum + sum * float(bi[kg]);
            }
            w  += 512u;
            sc += 8u;
            bi += 8u;
        }
        acc0 = simd_sum(acc0);
        acc1 = simd_sum(acc1);
        if (lane == 0u) {
            logits_out[ulong(m) * ulong(a.N) + ulong(col0)] = bfloat(acc0);
            if (cols > 1u) logits_out[ulong(m) * ulong(a.N) + ulong(col0 + 1u)] = bfloat(acc1);
        }
    }
}

[[kernel, max_total_threads_per_threadgroup(32)]]
void sioq_glm_cert_scatter_fb(
    device const uint* fb_rows    [[buffer(0)]],
    device const uint* fb_picks   [[buffer(1)]],
    device const uint* cert_stats [[buffer(2)]],
    device uint*       picks_out  [[buffer(3)]],
    uint               t          [[thread_index_in_threadgroup]])
{
    const uint n_fb = cert_stats[3];
    for (uint i = t; i < n_fb; i += 32u) {
        picks_out[fb_rows[i]] = fb_picks[i];
    }
}
