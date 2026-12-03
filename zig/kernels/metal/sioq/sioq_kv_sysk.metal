// ============================================================================
// SIOQ v5 KV-Cache & Shared 'sysk' Prefix Attention Kernels
// ----------------------------------------------------------------------------
// 1. sioq_attn_sysk_stage1       : Prefix-first batched Q_all[R_q] @ K_sysk^T
//                                  (1x KV DRAM read across up to 16 seats),
//                                  writes unnormalized (O_p, m_p, l_p) in fp32.
// 2. sioq_attn_sysk_stage2_merge : Per-seat private tail attention + exact fp32
//                                  online softmax merge (boundary-invariant at
//                                  c = 1..16).
// 3. sioq_attn_k8v16_decode      : Group-32 INT8 key + FP16 value decode
//                                  attention kernel for Phase-1 microbenchmarking.
// ============================================================================

#include "sioq_common.h"

constant uint SIOQ_ATTN_MAX_G32 = 8u;   // Supports head_dim up to 256 (8 x 32)
constant uint SIOQ_ATTN_BK      = 16u;  // Prefix K/V tile length (16 tokens)

struct SioqAttnParams {
    uint  num_seats;     // Concurrent seats c (e.g. 1..16)
    uint  num_q_heads;   // H_q
    uint  num_kv_heads;  // H_kv (GQA group = H_q / H_kv)
    uint  head_dim;      // D_h (multiple of 32, <= 256)
    uint  prefix_len;    // Shared 'sysk' prefix length L_sysk
    uint  max_seq_len;   // Stride in tokens for K_tail/V_tail or K8V16 buffer
    float attn_scale;    // 1.0f / sqrt(head_dim)
    uint  reserved;
};

// ============================================================================
// 1. Stage 1: Shared 'sysk' Prefix Attention (1x KV Read across c <= 16 seats)
//    Q_all  : [num_seats, num_q_heads, head_dim] half
//    K_sysk : [num_kv_heads, prefix_len, head_dim] half
//    V_sysk : [num_kv_heads, prefix_len, head_dim] half
//    O_p    : [num_seats, num_q_heads, head_dim] float (unnormalized sum p_i*v_i)
//    m_p    : [num_seats, num_q_heads] float
//    l_p    : [num_seats, num_q_heads] float
//    Grid   : (num_kv_heads, gqa_group, ceil(num_seats / 16))
//    TG     : (128, 1, 1) -> 4 simdgroups x 4 seats/SG = 16 seats per TG
// ============================================================================

kernel void sioq_attn_sysk_stage1(
    device const half*       Q_all  [[buffer(0)]],
    device const half*       K_sysk [[buffer(1)]],
    device const half*       V_sysk [[buffer(2)]],
    device float*            O_p    [[buffer(3)]],
    device float*            m_p    [[buffer(4)]],
    device float*            l_p    [[buffer(5)]],
    constant SioqAttnParams& params [[buffer(6)]],
    uint3                    tgid   [[threadgroup_position_in_grid]],
    uint                     tid    [[thread_index_in_threadgroup]],
    uint                     sgi    [[simdgroup_index_in_threadgroup]],
    uint                     lane   [[thread_index_in_simdgroup]])
{
    // 16 tokens x 256 head_dim x 2B x 2 (K + V) = 16 KiB TG memory
    threadgroup half tg_k[SIOQ_ATTN_BK * 256u];
    threadgroup half tg_v[SIOQ_ATTN_BK * 256u];

    const uint kv_head   = tgid.x;
    const uint gqa_group = params.num_q_heads / params.num_kv_heads;
    const uint q_head    = kv_head * gqa_group + tgid.y;
    const uint k_splits  = max(1u, params.reserved);
    const uint split_id  = tgid.z % k_splits;
    const uint seat_base = (tgid.z / k_splits) * 16u;
    const uint D_h       = params.head_dim;
    const uint n_g32     = D_h >> 5u; // D_h / 32 (<= 8)

    if (kv_head >= params.num_kv_heads || q_head >= params.num_q_heads) {
        return;
    }

    // Each simdgroup owns 4 seats: seat_base + sgi*4 + [0..3]
    float q_reg[4][SIOQ_ATTN_MAX_G32];
    float o_reg[4][SIOQ_ATTN_MAX_G32];
    float m_reg[4];
    float l_reg[4];

    #pragma unroll
    for (uint ls = 0u; ls < 4u; ++ls) {
        const uint seat = seat_base + (sgi << 2u) + ls;
        m_reg[ls] = -INFINITY;
        l_reg[ls] = 0.0f;
        const ulong q_off = (ulong(seat) * ulong(params.num_q_heads) + ulong(q_head)) * ulong(D_h);
        for (uint g = 0u; g < n_g32; ++g) {
            q_reg[ls][g] = (seat < params.num_seats) ? float(Q_all[q_off + (g << 5u) + lane]) : 0.0f;
            o_reg[ls][g] = 0.0f;
        }
    }

    const ulong kv_head_base = ulong(kv_head) * ulong(params.prefix_len) * ulong(D_h);
    const uint p_start = (params.prefix_len * split_id) / k_splits;
    const uint p_end   = (params.prefix_len * (split_id + 1u)) / k_splits;

    // Stream shared K_sysk & V_sysk chunk ONCE across all 16 seats in strictly ascending order
    for (uint t0 = p_start; t0 < p_end; t0 += SIOQ_ATTN_BK) {
        const uint tile_len = min(SIOQ_ATTN_BK, p_end - t0);
        const uint total_elems = tile_len * D_h;

        // Cooperative coalesced load of K_sysk and V_sysk tile
        for (uint idx = tid; idx < total_elems; idx += 128u) {
            const uint tk = idx / D_h;
            const uint d  = idx - tk * D_h;
            const ulong g_off = kv_head_base + ulong(t0 + tk) * ulong(D_h) + ulong(d);
            tg_k[tk * D_h + d] = K_sysk[g_off];
            tg_v[tk * D_h + d] = V_sysk[g_off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint tk = 0u; tk < tile_len; ++tk) {
            const uint row_off = tk * D_h;
            float k_val[SIOQ_ATTN_MAX_G32];
            float v_val[SIOQ_ATTN_MAX_G32];
            for (uint g = 0u; g < n_g32; ++g) {
                const uint d = (g << 5u) + lane;
                k_val[g] = float(tg_k[row_off + d]);
                v_val[g] = float(tg_v[row_off + d]);
            }

            #pragma unroll
            for (uint ls = 0u; ls < 4u; ++ls) {
                const uint seat = seat_base + (sgi << 2u) + ls;
                if (seat < params.num_seats) {
                    float dot_part = 0.0f;
                    for (uint g = 0u; g < n_g32; ++g) {
                        dot_part = fma(q_reg[ls][g], k_val[g], dot_part);
                    }
                    const float score = simd_sum(dot_part) * params.attn_scale;
                    const float m_new = max(m_reg[ls], score);
                    const float alpha = (l_reg[ls] > 0.0f) ? exp(m_reg[ls] - m_new) : 0.0f;
                    const float p     = exp(score - m_new);
                    l_reg[ls] = fma(l_reg[ls], alpha, p);
                    m_reg[ls] = m_new;
                    for (uint g = 0u; g < n_g32; ++g) {
                        o_reg[ls][g] = fma(p, v_val[g], o_reg[ls][g] * alpha);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Write unnormalized fp32 prefix accumulators indexed by (seat, q_head, split_id)
    #pragma unroll
    for (uint ls = 0u; ls < 4u; ++ls) {
        const uint seat = seat_base + (sgi << 2u) + ls;
        if (seat < params.num_seats) {
            const ulong meta_idx = (ulong(seat) * ulong(params.num_q_heads) + ulong(q_head)) * ulong(k_splits) + ulong(split_id);
            const ulong out_off  = meta_idx * ulong(D_h);
            for (uint g = 0u; g < n_g32; ++g) {
                O_p[out_off + (g << 5u) + lane] = o_reg[ls][g];
            }
            if (lane == 0u) {
                m_p[meta_idx] = m_reg[ls];
                l_p[meta_idx] = l_reg[ls];
            }
        }
    }
}

// ============================================================================
// 2. Stage 2: Per-Seat Tail Attention + Exact fp32 Online Softmax Merge
//    Merges Stage-1 (O_p, m_p, l_p) with seat-private tail (O_t, m_t, l_t):
//      m = max(m_p, m_t)
//      l = l_p * exp(m_p - m) + l_t * exp(m_t - m)
//      O = (O_p * exp(m_p - m) + O_t * exp(m_t - m)) / l
//    100% boundary-invariant across concurrency c = 1..16.
//    Grid: (num_q_heads, num_seats, 1), TG: (128, 1, 1)
// ============================================================================

kernel void sioq_attn_sysk_stage2_merge(
    device const half*       Q_all        [[buffer(0)]],
    device const half*       K_tail       [[buffer(1)]],
    device const half*       V_tail       [[buffer(2)]],
    device const uint*       tail_offsets [[buffer(3)]],
    device const uint*       tail_lens    [[buffer(4)]],
    device const float*      O_p          [[buffer(5)]],
    device const float*      m_p          [[buffer(6)]],
    device const float*      l_p          [[buffer(7)]],
    device half*             O_out        [[buffer(8)]],
    constant SioqAttnParams& params       [[buffer(9)]],
    uint2                    tgid         [[threadgroup_position_in_grid]],
    uint                     sgi          [[simdgroup_index_in_threadgroup]],
    uint                     lane         [[thread_index_in_simdgroup]])
{
    threadgroup float tg_o[4][256u];
    threadgroup float tg_m[4];
    threadgroup float tg_l[4];

    const uint q_head = tgid.x;
    const uint seat   = tgid.y;
    if (q_head >= params.num_q_heads || seat >= params.num_seats) {
        return;
    }

    const uint gqa_group = params.num_q_heads / params.num_kv_heads;
    const uint kv_head   = q_head / gqa_group;
    const uint D_h       = params.head_dim;
    const uint n_g32     = D_h >> 5u;

    const ulong meta_idx = ulong(seat) * ulong(params.num_q_heads) + ulong(q_head);
    const ulong q_off    = meta_idx * ulong(D_h);

    float q_reg[SIOQ_ATTN_MAX_G32];
    float o_reg[SIOQ_ATTN_MAX_G32];
    for (uint g = 0u; g < n_g32; ++g) {
        q_reg[g] = float(Q_all[q_off + (g << 5u) + lane]);
        o_reg[g] = 0.0f;
    }

    const uint t_base_tok = tail_offsets[seat];
    const uint L_t        = tail_lens[seat];
    const uint t_start    = (L_t * sgi) >> 2u;
    const uint t_end      = (L_t * (sgi + 1u)) >> 2u;

    const ulong kv_head_stride = ulong(kv_head) * ulong(params.max_seq_len) * ulong(D_h);

    float m_loc = -INFINITY;
    float l_loc = 0.0f;

    for (uint t = t_start; t < t_end; ++t) {
        const ulong tok_off = kv_head_stride + ulong(t_base_tok + t) * ulong(D_h);
        float dot_part = 0.0f;
        for (uint g = 0u; g < n_g32; ++g) {
            dot_part = fma(q_reg[g], float(K_tail[tok_off + (g << 5u) + lane]), dot_part);
        }
        const float score = simd_sum(dot_part) * params.attn_scale;
        const float m_new = max(m_loc, score);
        const float alpha = (l_loc > 0.0f) ? exp(m_loc - m_new) : 0.0f;
        const float p     = exp(score - m_new);
        l_loc = fma(l_loc, alpha, p);
        m_loc = m_new;
        for (uint g = 0u; g < n_g32; ++g) {
            o_reg[g] = fma(p, float(V_tail[tok_off + (g << 5u) + lane]), o_reg[g] * alpha);
        }
    }

    for (uint g = 0u; g < n_g32; ++g) {
        tg_o[sgi][(g << 5u) + lane] = o_reg[g];
    }
    if (lane == 0u) {
        tg_m[sgi] = m_loc;
        tg_l[sgi] = l_loc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Simdgroup 0 performs fixed-order exact fp32 merge of tail chunks + Stage-1 prefix
    if (sgi == 0u) {
        // 1. Reduce the 4 tail chunks into exact (O_t, m_t, l_t)
        float m_t = tg_m[0];
        m_t = max(m_t, tg_m[1]);
        m_t = max(m_t, tg_m[2]);
        m_t = max(m_t, tg_m[3]);

        float e_sg[4];
        float l_t = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            e_sg[s] = (tg_l[s] > 0.0f) ? exp(tg_m[s] - m_t) : 0.0f;
            l_t = fma(tg_l[s], e_sg[s], l_t);
        }

        // 2. Exact fp32 online softmax merge across all k_splits prefix chunks + seat tail
        const uint k_splits = max(1u, params.reserved);
        const ulong split_base = meta_idx * ulong(k_splits);
        float m = m_t;
        for (uint sp = 0u; sp < k_splits; ++sp) {
            m = max(m, m_p[split_base + sp]);
        }
        const float et = (l_t > 0.0f) ? exp(m_t - m) : 0.0f;
        float l = l_t * et;
        for (uint sp = 0u; sp < k_splits; ++sp) {
            const float lp = l_p[split_base + sp];
            if (lp > 0.0f) {
                l = fma(lp, exp(m_p[split_base + sp] - m), l);
            }
        }
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;

        for (uint g = 0u; g < n_g32; ++g) {
            const uint d = (g << 5u) + lane;
            float ot = tg_o[0][d] * e_sg[0];
            ot = fma(tg_o[1][d], e_sg[1], ot);
            ot = fma(tg_o[2][d], e_sg[2], ot);
            ot = fma(tg_o[3][d], e_sg[3], ot);

            float acc = ot * et;
            for (uint sp = 0u; sp < k_splits; ++sp) {
                const float lp = l_p[split_base + sp];
                if (lp > 0.0f) {
                    const float ep = exp(m_p[split_base + sp] - m);
                    acc = fma(O_p[(split_base + sp) * ulong(D_h) + d], ep, acc);
                }
            }
            O_out[q_off + d] = half(acc * inv_l);
        }
    }
}

// ============================================================================
// 3. Group-32 INT8 Key + FP16 Value Decode Attention (K8V16)
//    K_i8     : [num_kv_heads, max_seq_len, head_dim] int8_t
//    K_scales : [num_kv_heads, max_seq_len, head_dim / 32] half
//    V_f16    : [num_kv_heads, max_seq_len, head_dim] half
//    Grid     : (num_q_heads, num_seats, 1), TG: (128, 1, 1)
// ============================================================================

kernel void sioq_attn_k8v16_decode(
    device const half*       Q_f16    [[buffer(0)]],
    device const int8_t*     K_i8     [[buffer(1)]],
    device const half*       K_scales [[buffer(2)]],
    device const half*       V_f16    [[buffer(3)]],
    device const uint*       seq_lens [[buffer(4)]],
    device half*             O_out    [[buffer(5)]],
    constant SioqAttnParams& params   [[buffer(6)]],
    uint2                    tgid     [[threadgroup_position_in_grid]],
    uint                     sgi      [[simdgroup_index_in_threadgroup]],
    uint                     lane     [[thread_index_in_simdgroup]])
{
    threadgroup float tg_o[4][256u];
    threadgroup float tg_m[4];
    threadgroup float tg_l[4];

    const uint q_head = tgid.x;
    const uint seat   = tgid.y;
    if (q_head >= params.num_q_heads || seat >= params.num_seats) {
        return;
    }

    const uint gqa_group = params.num_q_heads / params.num_kv_heads;
    const uint kv_head   = q_head / gqa_group;
    const uint D_h       = params.head_dim;
    const uint n_g32     = D_h >> 5u;

    const ulong q_off = (ulong(seat) * ulong(params.num_q_heads) + ulong(q_head)) * ulong(D_h);
    float q_reg[SIOQ_ATTN_MAX_G32];
    float o_reg[SIOQ_ATTN_MAX_G32];
    for (uint g = 0u; g < n_g32; ++g) {
        q_reg[g] = float(Q_f16[q_off + (g << 5u) + lane]);
        o_reg[g] = 0.0f;
    }

    const uint seq_len = seq_lens[seat];
    const uint t_start = (seq_len * sgi) >> 2u;
    const uint t_end   = (seq_len * (sgi + 1u)) >> 2u;

    const ulong head_tok_base = (ulong(seat) * ulong(params.num_kv_heads) + ulong(kv_head))
                              * ulong(params.max_seq_len);

    float m_loc = -INFINITY;
    float l_loc = 0.0f;

    for (uint t = t_start; t < t_end; ++t) {
        const ulong tok_idx = head_tok_base + ulong(t);
        const ulong kv_off  = tok_idx * ulong(D_h);
        const ulong sc_off  = tok_idx * ulong(n_g32);

        float dot_part = 0.0f;
        for (uint g = 0u; g < n_g32; ++g) {
            // Uniform broadcast of Group-32 fp16 key scale across all 32 lanes
            const float k_sc = float(K_scales[sc_off + g]);
            const float k_dq = float(K_i8[kv_off + (g << 5u) + lane]) * k_sc;
            dot_part = fma(q_reg[g], k_dq, dot_part);
        }
        const float score = simd_sum(dot_part) * params.attn_scale;
        const float m_new = max(m_loc, score);
        const float alpha = (l_loc > 0.0f) ? exp(m_loc - m_new) : 0.0f;
        const float p     = exp(score - m_new);
        l_loc = fma(l_loc, alpha, p);
        m_loc = m_new;

        for (uint g = 0u; g < n_g32; ++g) {
            o_reg[g] = fma(p, float(V_f16[kv_off + (g << 5u) + lane]), o_reg[g] * alpha);
        }
    }

    for (uint g = 0u; g < n_g32; ++g) {
        tg_o[sgi][(g << 5u) + lane] = o_reg[g];
    }
    if (lane == 0u) {
        tg_m[sgi] = m_loc;
        tg_l[sgi] = l_loc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgi == 0u) {
        float m_all = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
        float e_sg[4];
        float l_all = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            e_sg[s] = (tg_l[s] > 0.0f) ? exp(tg_m[s] - m_all) : 0.0f;
            l_all = fma(tg_l[s], e_sg[s], l_all);
        }
        const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;

        for (uint g = 0u; g < n_g32; ++g) {
            const uint d = (g << 5u) + lane;
            float acc = tg_o[0][d] * e_sg[0];
            acc = fma(tg_o[1][d], e_sg[1], acc);
            acc = fma(tg_o[2][d], e_sg[2], acc);
            acc = fma(tg_o[3][d], e_sg[3], acc);
            O_out[q_off + d] = half(acc * inv_l);
        }
    }
}

// ============================================================================
// 4. FP16 Baseline Decode Attention (Control for Gate 5-6 K8V16 / K4V8 A/B)
// ============================================================================

kernel void sioq_attn_fp16_decode(
    device const half*       Q_f16    [[buffer(0)]],
    device const half*       K_f16    [[buffer(1)]],
    device const half*       V_f16    [[buffer(2)]],
    device const uint*       seq_lens [[buffer(3)]],
    device half*             O_out    [[buffer(4)]],
    constant SioqAttnParams& params   [[buffer(5)]],
    uint2                    tgid     [[threadgroup_position_in_grid]],
    uint                     sgi      [[simdgroup_index_in_threadgroup]],
    uint                     lane     [[thread_index_in_simdgroup]])
{
    threadgroup float tg_o[4][256u];
    threadgroup float tg_m[4];
    threadgroup float tg_l[4];

    const uint q_head = tgid.x;
    const uint seat   = tgid.y;
    if (q_head >= params.num_q_heads || seat >= params.num_seats) return;

    const uint gqa_group = params.num_q_heads / params.num_kv_heads;
    const uint kv_head   = q_head / gqa_group;
    const uint D_h       = params.head_dim;
    const uint n_g32     = D_h >> 5u;

    const ulong q_off = (ulong(seat) * ulong(params.num_q_heads) + ulong(q_head)) * ulong(D_h);
    float q_reg[SIOQ_ATTN_MAX_G32];
    float o_reg[SIOQ_ATTN_MAX_G32];
    for (uint g = 0u; g < n_g32; ++g) {
        q_reg[g] = float(Q_f16[q_off + (g << 5u) + lane]);
        o_reg[g] = 0.0f;
    }

    const uint seq_len = seq_lens[seat];
    const uint t_start = (seq_len * sgi) >> 2u;
    const uint t_end   = (seq_len * (sgi + 1u)) >> 2u;
    const ulong head_tok_base = (ulong(seat) * ulong(params.num_kv_heads) + ulong(kv_head))
                              * ulong(params.max_seq_len);

    float m_loc = -INFINITY;
    float l_loc = 0.0f;
    for (uint t = t_start; t < t_end; ++t) {
        const ulong kv_off = (head_tok_base + ulong(t)) * ulong(D_h);
        float dot_part = 0.0f;
        for (uint g = 0u; g < n_g32; ++g) {
            dot_part = fma(q_reg[g], float(K_f16[kv_off + (g << 5u) + lane]), dot_part);
        }
        const float score = simd_sum(dot_part) * params.attn_scale;
        const float m_new = max(m_loc, score);
        const float alpha = (l_loc > 0.0f) ? exp(m_loc - m_new) : 0.0f;
        const float p     = exp(score - m_new);
        l_loc = fma(l_loc, alpha, p);
        m_loc = m_new;
        for (uint g = 0u; g < n_g32; ++g) {
            o_reg[g] = fma(p, float(V_f16[kv_off + (g << 5u) + lane]), o_reg[g] * alpha);
        }
    }

    for (uint g = 0u; g < n_g32; ++g) tg_o[sgi][(g << 5u) + lane] = o_reg[g];
    if (lane == 0u) { tg_m[sgi] = m_loc; tg_l[sgi] = l_loc; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgi == 0u) {
        float m_all = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
        float e_sg[4];
        float l_all = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            e_sg[s] = (tg_l[s] > 0.0f) ? exp(tg_m[s] - m_all) : 0.0f;
            l_all = fma(tg_l[s], e_sg[s], l_all);
        }
        const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        for (uint g = 0u; g < n_g32; ++g) {
            const uint d = (g << 5u) + lane;
            float acc = tg_o[0][d] * e_sg[0];
            acc = fma(tg_o[1][d], e_sg[1], acc);
            acc = fma(tg_o[2][d], e_sg[2], acc);
            acc = fma(tg_o[3][d], e_sg[3], acc);
            O_out[q_off + d] = half(acc * inv_l);
        }
    }
}

// ============================================================================
// 5. Group-32 INT4 Key + INT8 Value Decode Attention (K4V8)
//    K_u4     : [num_seats * num_kv_heads, max_seq_len, head_dim / 2] uchar
//    K_scales : [num_seats * num_kv_heads, max_seq_len, head_dim / 32] half
//    V_i8     : [num_seats * num_kv_heads, max_seq_len, head_dim] int8_t
//    V_scales : [num_seats * num_kv_heads, max_seq_len, head_dim / 32] half
// ============================================================================

kernel void sioq_attn_k4v8_decode(
    device const half*       Q_f16    [[buffer(0)]],
    device const uchar*      K_u4     [[buffer(1)]],
    device const half*       K_scales [[buffer(2)]],
    device const int8_t*     V_i8     [[buffer(3)]],
    device const half*       V_scales [[buffer(4)]],
    device const uint*       seq_lens [[buffer(5)]],
    device half*             O_out    [[buffer(6)]],
    constant SioqAttnParams& params   [[buffer(7)]],
    uint2                    tgid     [[threadgroup_position_in_grid]],
    uint                     sgi      [[simdgroup_index_in_threadgroup]],
    uint                     lane     [[thread_index_in_simdgroup]])
{
    threadgroup float tg_o[4][256u];
    threadgroup float tg_m[4];
    threadgroup float tg_l[4];

    const uint q_head = tgid.x;
    const uint seat   = tgid.y;
    if (q_head >= params.num_q_heads || seat >= params.num_seats) return;

    const uint gqa_group = params.num_q_heads / params.num_kv_heads;
    const uint kv_head   = q_head / gqa_group;
    const uint D_h       = params.head_dim;
    const uint n_g32     = D_h >> 5u;

    const ulong q_off = (ulong(seat) * ulong(params.num_q_heads) + ulong(q_head)) * ulong(D_h);
    float q_reg[SIOQ_ATTN_MAX_G32];
    float o_reg[SIOQ_ATTN_MAX_G32];
    for (uint g = 0u; g < n_g32; ++g) {
        q_reg[g] = float(Q_f16[q_off + (g << 5u) + lane]);
        o_reg[g] = 0.0f;
    }

    const uint seq_len = seq_lens[seat];
    const uint t_start = (seq_len * sgi) >> 2u;
    const uint t_end   = (seq_len * (sgi + 1u)) >> 2u;
    const ulong head_tok_base = (ulong(seat) * ulong(params.num_kv_heads) + ulong(kv_head))
                              * ulong(params.max_seq_len);

    float m_loc = -INFINITY;
    float l_loc = 0.0f;
    for (uint t = t_start; t < t_end; ++t) {
        const ulong tok_idx = head_tok_base + ulong(t);
        const ulong v_off   = tok_idx * ulong(D_h);
        const ulong k_off   = tok_idx * ulong(D_h >> 1u);
        const ulong sc_off  = tok_idx * ulong(n_g32);

        float dot_part = 0.0f;
        for (uint g = 0u; g < n_g32; ++g) {
            const float k_sc = float(K_scales[sc_off + g]);
            const uchar b    = K_u4[k_off + (g << 4u) + (lane >> 1u)];
            const int   nib  = int(((lane & 1u) == 0u) ? (b & 0x0Fu) : (b >> 4u)) - 8;
            dot_part = fma(q_reg[g], float(nib) * k_sc, dot_part);
        }
        const float score = simd_sum(dot_part) * params.attn_scale;
        const float m_new = max(m_loc, score);
        const float alpha = (l_loc > 0.0f) ? exp(m_loc - m_new) : 0.0f;
        const float p     = exp(score - m_new);
        l_loc = fma(l_loc, alpha, p);
        m_loc = m_new;
        for (uint g = 0u; g < n_g32; ++g) {
            const float v_sc = float(V_scales[sc_off + g]);
            const float v_dq = float(V_i8[v_off + (g << 5u) + lane]) * v_sc;
            o_reg[g] = fma(p, v_dq, o_reg[g] * alpha);
        }
    }

    for (uint g = 0u; g < n_g32; ++g) tg_o[sgi][(g << 5u) + lane] = o_reg[g];
    if (lane == 0u) { tg_m[sgi] = m_loc; tg_l[sgi] = l_loc; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgi == 0u) {
        float m_all = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
        float e_sg[4];
        float l_all = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            e_sg[s] = (tg_l[s] > 0.0f) ? exp(tg_m[s] - m_all) : 0.0f;
            l_all = fma(tg_l[s], e_sg[s], l_all);
        }
        const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        for (uint g = 0u; g < n_g32; ++g) {
            const uint d = (g << 5u) + lane;
            float acc = tg_o[0][d] * e_sg[0];
            acc = fma(tg_o[1][d], e_sg[1], acc);
            acc = fma(tg_o[2][d], e_sg[2], acc);
            acc = fma(tg_o[3][d], e_sg[3], acc);
            O_out[q_off + d] = half(acc * inv_l);
        }
    }
}
