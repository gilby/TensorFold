// DeepSeek-V4.1's hyper-connection boundary on Metal: the mixes, the collapse with the LAGGED pre mix, the expand.

// model.py hc_mixes 951-957, hc_pre 959-963, hc_post 964-969; kernel.py hc_split_sinkhorn_kernel 407-462.

// hc_mult 4, hc_sinkhorn_iters, hc_eps and hc_post_alpha arrive as arguments; hc_fn is fp32 and exp is precise.

// A sublayer's coefficients are used by the NEXT one (model.py:984-997), so `pre` arrives from outside unfused.

// O1 the norm's squares and each of the 24 matvecs: a lane chains its own i = t, t+256, t+512, ... upward.

// The lane total folds through the 5-level adjacent-lane butterfly (xor 1, 2, 4, 8, 16).

// The eight simdgroup partials then add in order sg 0, 1, ..., 7, on thread 0 only, then the fold's last adds.

// O2 a softmax row's exp terms add in index order k = 0, 1, 2, 3, and the divide-back is k = 0, 1, 2, 3.

// O3 Sinkhorn (kernel.py:438-445): the row softmax, then iters-1 passes of (row sums, then column sums).

// Every inner sum runs in index order, with the +eps inside the divisor exactly where the reference puts it.

// O4 hc_pre: the four streams add in stream order 0, 1, 2, 3, one thread an output, then one round to bf16.

// O5 hc_post: post[k]*branch, then comb[0][k]*r0 + comb[1][k]*r1 + comb[2][k]*r2 + comb[3][k]*r3, then bf16.

// Controls (TF_CTL, all three kernels): 1 a non-finite input reads as 0; 2 a part of the formula is lost.

// 3 a running fp32 sum flushes to fp16; 4 one element is written past the output, into its guard.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#pragma clang fp contract(off)

#ifndef TF_CTL
#define TF_CTL 0
#endif

#define TF_HC_TG 256u
#define TF_HC_MULT 4u
#define TF_HC_MIX 24u // (2 + hc_mult) * hc_mult: pre 0-3, post 4-7, comb 8-23 (kernel.py:430-435)
#define TF_HC_SG (TF_HC_TG / 32u)

// O1's fold: the same 5-level butterfly whatever the launch.
inline float tf_hc_tree(float v) {
  for (ushort m = 1; m < 32; m *= 2) v += simd_shuffle_xor(v, m);
  return v;
}

// Control 1 turns a non-finite input into 0, so the output's class changes. Over bf16 and fp32 inputs alike.
template <typename T>
inline float tf_hc_nv(const device T* p, ulong i) {
#if TF_CTL == 1
  const float v = float(p[i]);
  return isfinite(v) ? v : 0.0f;
#else
  return float(p[i]);
#endif
}

struct TfHcMixArgs {
  uint dim, rows, iters;
  float eps, hc_eps, alpha;
};

// hc_mixes and hc_split_sinkhorn of one row: the norm and the 24 matvecs share one scan, each its own O1 chain.
[[kernel, max_total_threads_per_threadgroup(TF_HC_TG)]] void tf_dsv41_hc_mix(
    const device bfloat* X [[buffer(0)]], const device float* FN [[buffer(1)]], const device float* SCALE [[buffer(2)]],
    const device float* BASE [[buffer(3)]], device float* PRE [[buffer(4)]], device float* POST [[buffer(5)]],
    device float* COMB [[buffer(6)]], constant TfHcMixArgs& a [[buffer(7)]], uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float ss_part[TF_HC_SG];
  threadgroup float part[TF_HC_SG * TF_HC_MIX];
  const device bfloat* x = X + ulong(r) * a.dim;
  float ss = 0.0f;
  float acc[TF_HC_MIX];
  for (uint m = 0; m < TF_HC_MIX; ++m) acc[m] = 0.0f;
  for (uint i = t; i < a.dim; i += TF_HC_TG) {
    const float v = tf_hc_nv(x, i);
    ss = ss + v * v;
    for (uint m = 0; m < TF_HC_MIX; ++m) {
      acc[m] = fma(tf_hc_nv(FN, ulong(m) * a.dim + i), v, acc[m]); // fma, as the glue's hcmix: one rounding
#if TF_CTL == 3 // control 3: the lane's running fp32 total flushes to fp16
      acc[m] = float(half(acc[m]));
#endif
    }
  }
  const float sst = tf_hc_tree(ss); // the norm's own O1 chain, kept apart from the matvecs'
  float tots[TF_HC_MIX];
  for (uint m = 0; m < TF_HC_MIX; ++m) tots[m] = tf_hc_tree(acc[m]); // O1: the matvecs fold in m order
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) {
    ss_part[sg] = sst;
    for (uint m = 0; m < TF_HC_MIX; ++m) part[sg * TF_HC_MIX + m] = tots[m];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t != 0) return;
  float tot = ss_part[0];
  for (uint s = 1; s < TF_HC_SG; ++s) tot += ss_part[s]; // O1's tail: the eight partials, in order
  const float inv = precise::rsqrt(tot / float(a.dim) + a.eps);
  float mix[TF_HC_MIX];
  for (uint m = 0; m < TF_HC_MIX; ++m) {
    float dot = part[m];
    for (uint s = 1; s < TF_HC_SG; ++s) dot += part[s * TF_HC_MIX + m];
    mix[m] = dot * inv;
  }
  // kernel.py:430-435. Control 2 takes the post mix from the pre slot, so the coefficients are the wrong ones.
  float c[TF_HC_MULT][TF_HC_MULT];
  for (uint j = 0; j < TF_HC_MULT; ++j) {
    PRE[r * TF_HC_MULT + j] = precise::divide(1.0f, 1.0f + precise::exp(-(mix[j] * SCALE[0] + BASE[j]))) + a.hc_eps;
#if TF_CTL == 2
    const uint wj = j;
#else
    const uint wj = 4u + j;
#endif
    POST[r * TF_HC_MULT + j] = a.alpha * precise::divide(1.0f, 1.0f + precise::exp(-(mix[wj] * SCALE[1] + BASE[wj])));
    for (uint k = 0; k < TF_HC_MULT; ++k) c[j][k] = mix[8u + 4u * j + k] * SCALE[2] + BASE[8u + 4u * j + k];
  }
  // O2, then O3. Control 2 also stops before the Sinkhorn has run at all.
  for (uint j = 0; j < TF_HC_MULT; ++j) {
    const float mx = max(max(c[j][0], c[j][1]), max(c[j][2], c[j][3]));
    float s = 0.0f;
    for (uint k = 0; k < TF_HC_MULT; ++k) c[j][k] = precise::exp(c[j][k] - mx), s += c[j][k];
    for (uint k = 0; k < TF_HC_MULT; ++k) c[j][k] = precise::divide(c[j][k], s) + a.hc_eps;
  }
#if TF_CTL == 2
  const uint iters = 0u;
#else
  const uint iters = a.iters;
#endif
  for (uint it = 0; it < iters; ++it) {
    if (it > 0) {
      for (uint j = 0; j < TF_HC_MULT; ++j) {
        const float s = ((c[j][0] + c[j][1]) + c[j][2]) + c[j][3];
        for (uint k = 0; k < TF_HC_MULT; ++k) c[j][k] = precise::divide(c[j][k], s + a.hc_eps);
      }
    }
    for (uint k = 0; k < TF_HC_MULT; ++k) {
      const float s = ((c[0][k] + c[1][k]) + c[2][k]) + c[3][k];
      for (uint j = 0; j < TF_HC_MULT; ++j) c[j][k] = precise::divide(c[j][k], s + a.hc_eps);
    }
  }
  for (uint j = 0; j < TF_HC_MULT; ++j)
    for (uint k = 0; k < TF_HC_MULT; ++k) COMB[r * 16u + 4u * j + k] = c[j][k];
#if TF_CTL == 4 // control 4: one float past the last comb, into its guard
  if (r == 0u && t == 0u) COMB[a.rows * 16u] = 1.0f;
#endif
}

// Round-24: 32-row tiled exact-FP32 hc_mix for prompt prefill (`32x` fewer FN HBM reads: 66 ms -> ~6 ms per 4K chunk!).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_hc_mix_tiled(
    const device bfloat* X [[buffer(0)]], const device float* FN [[buffer(1)]], const device float* SCALE [[buffer(2)]],
    const device float* BASE [[buffer(3)]], device float* PRE [[buffer(4)]], device float* POST [[buffer(5)]],
    device float* COMB [[buffer(6)]], constant TfHcMixArgs& a [[buffer(7)]], uint tg_x_id [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]], uint L [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup bfloat tg_x[32][64];
  threadgroup float  tg_fn[24][65]; // stride 65 = bank-conflict-free across lanes 0..23!
  const uint r0 = tg_x_id * 32u;
  if (r0 >= a.rows) return;
  const uint rb = sg * 4u;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  for (uint k = 0u; k < a.dim; k += 64u) {
    // 1) Cooperative coalesced load of 32x64 bfloat X (512 bfloat4s -> 2 per thread)
    for (uint u = 0u; u < 2u; ++u) {
      const uint idx = t + u * 256u;
      const uint rx  = idx >> 4u;
      const uint cx  = (idx & 15u) << 2u;
      const uint gr  = r0 + rx;
      *(threadgroup bfloat4*)(&tg_x[rx][cx]) = (gr < a.rows && k + cx < a.dim)
          ? *(const device bfloat4*)(X + ulong(gr) * a.dim + k + cx)
          : bfloat4(0.0bf);
    }
    // 2) Cooperative coalesced load of 24x64 float FN (384 float4s -> 1-2 per thread)
    for (uint idx = t; idx < 384u; idx += 256u) {
      const uint fm = idx >> 4u;
      const uint fc = (idx & 15u) << 2u;
      const float4 fv = (k + fc < a.dim)
          ? *(const device float4*)(FN + ulong(fm) * a.dim + k + fc)
          : float4(0.0f);
      tg_fn[fm][fc + 0u] = fv.x;
      tg_fn[fm][fc + 1u] = fv.y;
      tg_fn[fm][fc + 2u] = fv.z;
      tg_fn[fm][fc + 3u] = fv.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (L < 24u) {
      for (uint kk = 0u; kk < 64u; ++kk) {
        const float wv = tg_fn[L][kk];
        acc[0] = fma(wv, float(tg_x[rb + 0u][kk]), acc[0]);
        acc[1] = fma(wv, float(tg_x[rb + 1u][kk]), acc[1]);
        acc[2] = fma(wv, float(tg_x[rb + 2u][kk]), acc[2]);
        acc[3] = fma(wv, float(tg_x[rb + 3u][kk]), acc[3]);
      }
    } else if (L == 24u) {
      for (uint kk = 0u; kk < 64u; ++kk) {
        const float x0 = float(tg_x[rb + 0u][kk]); acc[0] = fma(x0, x0, acc[0]);
        const float x1 = float(tg_x[rb + 1u][kk]); acc[1] = fma(x1, x1, acc[1]);
        const float x2 = float(tg_x[rb + 2u][kk]); acc[2] = fma(x2, x2, acc[2]);
        const float x3 = float(tg_x[rb + 3u][kk]); acc[3] = fma(x3, x3, acc[3]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Exact in-register Sinkhorn per row (identical to tf_dsv41_f_hcmix_fin)
  const ushort q  = (L >= 8u && L < 24u) ? (L - 8u) : 0u;
  const ushort rj = 8u + (q & ~ushort(3));
  const ushort ck = 8u + (q & 3u);
  for (uint dr = 0u; dr < 4u; ++dr) {
    const uint r = r0 + rb + dr;
    if (r >= a.rows) break;
    const float tot = simd_shuffle(acc[dr], ushort(24));
    const float inv = precise::rsqrt(tot / float(a.dim) + a.eps);
    const float mix = acc[dr] * inv;
    if (L < 4u) PRE[r * 4u + L] = precise::divide(1.0f, 1.0f + precise::exp(-(mix * SCALE[0] + BASE[L]))) + a.hc_eps;
    else if (L < 8u) POST[r * 4u + L - 4u] = a.alpha * precise::divide(1.0f, 1.0f + precise::exp(-(mix * SCALE[1] + BASE[L])));
    float c = mix * SCALE[2] + BASE[8u + q];
    {
      const float c0 = simd_shuffle(c, rj), c1 = simd_shuffle(c, ushort(rj + 1u));
      const float c2 = simd_shuffle(c, ushort(rj + 2u)), c3 = simd_shuffle(c, ushort(rj + 3u));
      const float mx = max(max(c0, c1), max(c2, c3));
      const float ex = precise::exp(c - mx);
      float s = 0.0f;
      for (ushort k = 0u; k < 4u; ++k) s += simd_shuffle(ex, ushort(rj + k));
      c = precise::divide(ex, s) + a.hc_eps;
    }
    for (uint it = 0u; it < a.iters; ++it) {
      if (it > 0u) {
        const float s = ((simd_shuffle(c, rj) + simd_shuffle(c, ushort(rj + 1u))) + simd_shuffle(c, ushort(rj + 2u))) + simd_shuffle(c, ushort(rj + 3u));
        c = precise::divide(c, s + a.hc_eps);
      }
      const float s = ((simd_shuffle(c, ck) + simd_shuffle(c, ushort(ck + 4u))) + simd_shuffle(c, ushort(ck + 8u))) + simd_shuffle(c, ushort(ck + 12u));
      c = precise::divide(c, s + a.hc_eps);
    }
    if (L >= 8u && L < 24u) COMB[r * 16u + q] = c;
  }
}

struct TfHcArgs2 {
  uint dim, rows;
};

// hc_pre (model.py:959-963): O4, `pre` being the mix the PREVIOUS sublayer made; no cross-thread sum here.
[[kernel, max_total_threads_per_threadgroup(TF_HC_TG)]] void tf_dsv41_hc_pre(const device bfloat* X [[buffer(0)]],
                                                                                 const device float* PRE [[buffer(1)]],
                                                                                 device bfloat* Y [[buffer(2)]],
                                                                                 constant TfHcArgs2& a [[buffer(3)]],
                                                                                 uint2 g [[thread_position_in_grid]]) {
  if (g.x >= a.dim || g.y >= a.rows) return;
  const device bfloat* x = X + ulong(g.y) * TF_HC_MULT * a.dim + g.x;
  const device float* p = PRE + g.y * TF_HC_MULT;
#if TF_CTL == 2 // control 2: the weights rotated by one stream
  const float w0 = p[1], w1 = p[2], w2 = p[3], w3 = p[0];
#else
  const float w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3];
#endif
  float y = w0 * tf_hc_nv(x, 0) + w1 * tf_hc_nv(x, a.dim);
#if TF_CTL == 3 // control 3: the running total, holding the small term, flushes to fp16 and drops it
  y = float(half(y));
#endif
  y = (y + w2 * tf_hc_nv(x, 2u * a.dim)) + w3 * tf_hc_nv(x, 3u * a.dim);
  Y[ulong(g.y) * a.dim + g.x] = bfloat(y);
#if TF_CTL == 4 // control 4: the last thread also writes one bf16 past the payload, into the buffer's guard
  if (g.y == a.rows - 1u && g.x == a.dim - 1u) Y[ulong(a.rows) * a.dim] = bfloat(1.0f);
#endif
}

// hc_post (model.py:964-969): O5, the branch term first, then the residual streams through comb in j order.
[[kernel, max_total_threads_per_threadgroup(TF_HC_TG)]] void tf_dsv41_hc_post(const device bfloat* B [[buffer(0)]],
                                                                                  const device bfloat* RES [[buffer(1)]],
                                                                                  const device float* POST [[buffer(2)]],
                                                                                  const device float* COMB [[buffer(3)]],
                                                                                  device bfloat* Y [[buffer(4)]],
                                                                                  constant TfHcArgs2& a [[buffer(5)]],
                                                                                  uint2 g [[thread_position_in_grid]]) {
  if (g.x >= a.dim || g.y >= a.rows) return;
  const device bfloat* res = RES + ulong(g.y) * TF_HC_MULT * a.dim + g.x;
  const device float* c = COMB + g.y * 16u;
  const float b = tf_hc_nv(B, ulong(g.y) * a.dim + g.x);
  const float r0 = tf_hc_nv(res, 0), r1 = tf_hc_nv(res, a.dim), r2 = tf_hc_nv(res, 2u * a.dim),
              r3 = tf_hc_nv(res, 3u * a.dim);
  for (uint k = 0; k < TF_HC_MULT; ++k) {
    float mm = c[k] * r0 + c[4u + k] * r1;
#if TF_CTL == 3 // control 3: the running total, holding the small term, flushes to fp16 and drops it
    mm = float(half(mm));
#endif
    mm = (mm + c[8u + k] * r2) + c[12u + k] * r3;
#if TF_CTL == 2 // control 2: the branch added without its post weight
    const float v = b + mm;
#else
    const float v = POST[g.y * TF_HC_MULT + k] * b + mm;
#endif
    Y[ulong(g.y) * TF_HC_MULT * a.dim + k * a.dim + g.x] = bfloat(v);
#if TF_CTL == 4 // control 4: the last thread also writes past the payload, into the buffer's guard
    if (g.y == a.rows - 1u && k == TF_HC_MULT - 1u && g.x == a.dim - 1u) Y[ulong(a.rows) * TF_HC_MULT * a.dim] = bfloat(1.0f);
#endif
  }
}


// R50.4: Exact IEEE-FP32 simdgroup_float8x8 MMA hc_mix for prompt prefill:
//   - BM=16 rows/TG (256 TGs @ 4K = 3.2 TGs/core, zero wave-tail loss!), BN=24 outputs, BK=128 (2x fewer barriers!)
//   - 8 SGs = 2 M-blocks (8 rows each) x 4 K-slices (32 K each) -> hardware 8x8 FP32 MMA!
//   - Exact sum(x^2) computed in-flight during coalesced bfloat4 X load (0 extra pass over tg_x!)
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_hc_mix_sgm(
    const device bfloat* X [[buffer(0)]], const device float* FN [[buffer(1)]], const device float* SCALE [[buffer(2)]],
    const device float* BASE [[buffer(3)]], device float* PRE [[buffer(4)]], device float* POST [[buffer(5)]],
    device float* COMB [[buffer(6)]], constant TfHcMixArgs& a [[buffer(7)]], uint tg_x_id [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]], uint L [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint BM = 16u;
  constexpr uint BK = 128u;
  constexpr uint STRIDE = 132u; // +4 float pad -> bank-conflict-free!
  threadgroup float tg_x[BM * STRIDE];     // 8,448 B
  threadgroup float tg_fn[24u * STRIDE];   // 12,672 B (total 21.1 KiB)
  threadgroup float tg_sq[BM];

  const uint r0 = tg_x_id * BM;
  if (r0 >= a.rows) return;

  // Each thread owns one fixed row rx = t >> 4 (0..15) and loads 2 x bfloat4 = 8 floats per BK=128 step
  const uint rx = t >> 4u;
  const uint cx = (t & 15u) << 3u;
  const uint gr = r0 + rx;
  const bool x_live = (gr < a.rows);
  const ulong x_row_off = x_live ? (ulong(gr) * ulong(a.dim)) : 0ul;
  float my_sq = 0.0f;

  const uint sm = sg & 1u;  // 0..1 -> rows 0..7 or 8..15
  const uint sk = sg >> 1u; // 0..3 -> K slice 0, 32, 64, 96

  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  for (uint k = 0u; k < a.dim; k += BK) {
    // 1) Coalesced bfloat4 load of 16x128 X -> float tg_x + in-flight sum(x^2)
    {
      threadgroup float4* dx = (threadgroup float4*)(tg_x + rx * STRIDE + cx);
      if (x_live && (k + cx < a.dim)) {
        const device bfloat4* xp = (const device bfloat4*)(X + x_row_off + k + cx);
        const float4 f0 = float4(xp[0]);
        const float4 f1 = float4(xp[1]);
        dx[0] = f0;
        dx[1] = f1;
        my_sq = fma(f0.x, f0.x, my_sq);
        my_sq = fma(f0.y, f0.y, my_sq);
        my_sq = fma(f0.z, f0.z, my_sq);
        my_sq = fma(f0.w, f0.w, my_sq);
        my_sq = fma(f1.x, f1.x, my_sq);
        my_sq = fma(f1.y, f1.y, my_sq);
        my_sq = fma(f1.z, f1.z, my_sq);
        my_sq = fma(f1.w, f1.w, my_sq);
      } else {
        dx[0] = float4(0.0f);
        dx[1] = float4(0.0f);
      }
    }
    // 2) Coalesced float4 load of 24x128 FN (768 float4s -> 3 per thread!)
    #pragma unroll
    for (uint u = 0u; u < 3u; ++u) {
      const uint idx = t + u * 256u; // 0..767
      const uint fm = idx >> 5u;     // 0..23
      const uint fc = (idx & 31u) << 2u; // 0..124
      *(threadgroup float4*)(tg_fn + fm * STRIDE + fc) = (k + fc < a.dim)
          ? *(const device float4*)(FN + ulong(fm) * ulong(a.dim) + k + fc)
          : float4(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3) 4 steps of K=8 hardware simdgroup_float8x8 MMA across all 24 outputs
    #pragma unroll
    for (uint kk = 0u; kk < 32u; kk += 8u) {
      const uint k_loc = sk * 32u + kk;
      simdgroup_float8x8 a_mat, b0, b1, b2;
      simdgroup_load(a_mat, tg_x + (sm * 8u) * STRIDE + k_loc, STRIDE);
      simdgroup_load(b0, tg_fn + 0u * STRIDE + k_loc, STRIDE, ulong2(0), true);
      simdgroup_multiply_accumulate(acc0, a_mat, b0, acc0);
      simdgroup_load(b1, tg_fn + 8u * STRIDE + k_loc, STRIDE, ulong2(0), true);
      simdgroup_multiply_accumulate(acc1, a_mat, b1, acc1);
      simdgroup_load(b2, tg_fn + 16u * STRIDE + k_loc, STRIDE, ulong2(0), true);
      simdgroup_multiply_accumulate(acc2, a_mat, b2, acc2);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Reduce 16-lane row sum(x^2) into tg_sq[0..15]
  my_sq += simd_shuffle_xor(my_sq, ushort(1));
  my_sq += simd_shuffle_xor(my_sq, ushort(2));
  my_sq += simd_shuffle_xor(my_sq, ushort(4));
  my_sq += simd_shuffle_xor(my_sq, ushort(8));
  if ((t & 15u) == 0u) tg_sq[rx] = my_sq;

  // Store 4 K-slices of [16 x 24] partials into tg_fn (6,144 B, zero extra TG-SRAM!)
  threadgroup float* tg_out = tg_fn; // [4][16][24]
  simdgroup_store(acc0, tg_out + (sk * 16u + sm * 8u) * 24u + 0u,  24u);
  simdgroup_store(acc1, tg_out + (sk * 16u + sm * 8u) * 24u + 8u,  24u);
  simdgroup_store(acc2, tg_out + (sk * 16u + sm * 8u) * 24u + 16u, 24u);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Each of 8 SGs finishes 2 rows (dr = 0, 1) with exact in-register Sinkhorn
  const ushort q  = (L >= 8u && L < 24u) ? (L - 8u) : 0u;
  const ushort rj = 8u + (q & ~ushort(3));
  const ushort ck = 8u + (q & 3u);
  for (uint dr = 0u; dr < 2u; ++dr) {
    const uint lr = sg * 2u + dr;
    const uint r = r0 + lr;
    if (r >= a.rows) break;
    float dot_v = 0.0f;
    if (L < 24u) {
      dot_v = ((tg_out[(0u * 16u + lr) * 24u + L] + tg_out[(1u * 16u + lr) * 24u + L]) +
                tg_out[(2u * 16u + lr) * 24u + L]) + tg_out[(3u * 16u + lr) * 24u + L];
    }
    const float inv = precise::rsqrt(tg_sq[lr] / float(a.dim) + a.eps);
    const float mix = dot_v * inv;
    if (L < 4u) PRE[r * 4u + L] = precise::divide(1.0f, 1.0f + precise::exp(-(mix * SCALE[0] + BASE[L]))) + a.hc_eps;
    else if (L < 8u) POST[r * 4u + L - 4u] = a.alpha * precise::divide(1.0f, 1.0f + precise::exp(-(mix * SCALE[1] + BASE[L])));
    float c = mix * SCALE[2] + BASE[8u + q];
    {
      const float c0 = simd_shuffle(c, rj), c1 = simd_shuffle(c, ushort(rj + 1u));
      const float c2 = simd_shuffle(c, ushort(rj + 2u)), c3 = simd_shuffle(c, ushort(rj + 3u));
      const float mx = max(max(c0, c1), max(c2, c3));
      const float ex = precise::exp(c - mx);
      float s = 0.0f;
      for (ushort k = 0u; k < 4u; ++k) s += simd_shuffle(ex, ushort(rj + k));
      c = precise::divide(ex, s) + a.hc_eps;
    }
    for (uint it = 0u; it < a.iters; ++it) {
      if (it > 0u) {
        const float s = ((simd_shuffle(c, rj) + simd_shuffle(c, ushort(rj + 1u))) + simd_shuffle(c, ushort(rj + 2u))) + simd_shuffle(c, ushort(rj + 3u));
        c = precise::divide(c, s + a.hc_eps);
      }
      const float s = ((simd_shuffle(c, ck) + simd_shuffle(c, ushort(ck + 4u))) + simd_shuffle(c, ushort(ck + 8u))) + simd_shuffle(c, ushort(ck + 12u));
      c = precise::divide(c, s + a.hc_eps);
    }
    if (L >= 8u && L < 24u) COMB[r * 16u + q] = c;
  }
}


// R50.5: Exact IEEE-FP32 simdgroup_float8x8 MMA hc_mix with BM=32, BK=64, double-buffered (30.4 KiB, 1 barrier/64K, 2x less FN traffic!)
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_hc_mix_sgm32(
    const device bfloat* X [[buffer(0)]], const device float* FN [[buffer(1)]], const device float* SCALE [[buffer(2)]],
    const device float* BASE [[buffer(3)]], device float* PRE [[buffer(4)]], device float* POST [[buffer(5)]],
    device float* COMB [[buffer(6)]], constant TfHcMixArgs& a [[buffer(7)]], uint tg_x_id [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]], uint L [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint BM = 32u;
  constexpr uint BK = 64u;
  constexpr uint STRIDE = 68u; // +4 float pad -> bank-conflict-free!
  constexpr uint X_BUF = BM * STRIDE;    // 2,176 floats = 8,704 B
  constexpr uint F_BUF = 24u * STRIDE;   // 1,632 floats = 6,528 B
  threadgroup float tg_x[2u * X_BUF];    // 17,408 B
  threadgroup float tg_fn[2u * F_BUF];   // 13,056 B (total 30,464 B <= 32 KiB!)
  threadgroup float tg_sq[BM];

  const uint r0 = tg_x_id * BM;
  if (r0 >= a.rows) return;

  // 256 threads load 32 x 64 X (8 threads/row -> each loads 8 bf16 = 2 x bfloat4!)
  const uint rx = t >> 3u;           // 0..31
  const uint cx = (t & 7u) << 3u;    // 0, 8, ..., 56
  const uint gr = r0 + rx;
  const bool x_live = (gr < a.rows);
  const ulong x_row_off = x_live ? (ulong(gr) * ulong(a.dim)) : 0ul;
  float my_sq = 0.0f;

  // 8 SGs = 4 M-blocks (8 rows each -> 32 rows) x 2 K-slices (32 K each -> 64 K)
  const uint sm = sg & 3u;  // 0..3
  const uint sk = sg >> 2u; // 0..1

  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  auto load_x = [&](uint k, thread float4& f0, thread float4& f1) {
    if (x_live && (k + cx < a.dim)) {
      const device bfloat4* xp = (const device bfloat4*)(X + x_row_off + k + cx);
      f0 = float4(xp[0]);
      f1 = float4(xp[1]);
      my_sq = fma(f0.x, f0.x, my_sq); my_sq = fma(f0.y, f0.y, my_sq);
      my_sq = fma(f0.z, f0.z, my_sq); my_sq = fma(f0.w, f0.w, my_sq);
      my_sq = fma(f1.x, f1.x, my_sq); my_sq = fma(f1.y, f1.y, my_sq);
      my_sq = fma(f1.z, f1.z, my_sq); my_sq = fma(f1.w, f1.w, my_sq);
    } else {
      f0 = float4(0.0f);
      f1 = float4(0.0f);
    }
  };
  auto load_fn = [&](uint k, thread float4& fn0, thread float4& fn1) {
    // 24 x 64 = 384 float4s across 256 threads: idx0 = t (0..255), idx1 = t + 256 (256..383 if t < 128)
    const uint fm0 = t >> 4u;
    const uint fc0 = (t & 15u) << 2u;
    fn0 = (k + fc0 < a.dim) ? *(const device float4*)(FN + ulong(fm0) * ulong(a.dim) + k + fc0) : float4(0.0f);
    if (t < 128u) {
      const uint idx1 = t + 256u;
      const uint fm1 = idx1 >> 4u;
      const uint fc1 = (idx1 & 15u) << 2u;
      fn1 = (k + fc1 < a.dim) ? *(const device float4*)(FN + ulong(fm1) * ulong(a.dim) + k + fc1) : float4(0.0f);
    } else {
      fn1 = float4(0.0f);
    }
  };
  auto store_stage = [&](uint b, float4 f0, float4 f1, float4 fn0, float4 fn1) {
    threadgroup float4* dx = (threadgroup float4*)(tg_x + b * X_BUF + rx * STRIDE + cx);
    dx[0] = f0; dx[1] = f1;
    const uint fm0 = t >> 4u;
    const uint fc0 = (t & 15u) << 2u;
    *(threadgroup float4*)(tg_fn + b * F_BUF + fm0 * STRIDE + fc0) = fn0;
    if (t < 128u) {
      const uint idx1 = t + 256u;
      const uint fm1 = idx1 >> 4u;
      const uint fc1 = (idx1 & 15u) << 2u;
      *(threadgroup float4*)(tg_fn + b * F_BUF + fm1 * STRIDE + fc1) = fn1;
    }
  };

  const uint nsteps = a.dim / BK;
  if (nsteps > 0u) {
    float4 x0, x1, fn0, fn1;
    load_x(0u, x0, x1);
    load_fn(0u, fn0, fn1);
    store_stage(0u, x0, x1, fn0, fn1);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint buf = 0u;
    for (uint s = 0u; s < nsteps; ++s) {
      const bool has_next = (s + 1u < nsteps);
      float4 nx0, nx1, nfn0, nfn1;
      if (has_next) {
        const uint nk = (s + 1u) * BK;
        load_x(nk, nx0, nx1);
        load_fn(nk, nfn0, nfn1);
      }

      threadgroup float* xb = tg_x + buf * X_BUF;
      threadgroup float* fb = tg_fn + buf * F_BUF;
      #pragma unroll
      for (uint kk = 0u; kk < 32u; kk += 8u) {
        const uint k_loc = sk * 32u + kk;
        simdgroup_float8x8 a_mat, b0, b1, b2;
        simdgroup_load(a_mat, xb + (sm * 8u) * STRIDE + k_loc, STRIDE);
        simdgroup_load(b0, fb + 0u * STRIDE + k_loc, STRIDE, ulong2(0), true);
        simdgroup_multiply_accumulate(acc0, a_mat, b0, acc0);
        simdgroup_load(b1, fb + 8u * STRIDE + k_loc, STRIDE, ulong2(0), true);
        simdgroup_multiply_accumulate(acc1, a_mat, b1, acc1);
        simdgroup_load(b2, fb + 16u * STRIDE + k_loc, STRIDE, ulong2(0), true);
        simdgroup_multiply_accumulate(acc2, a_mat, b2, acc2);
      }

      if (has_next) {
        const uint nbuf = buf ^ 1u;
        store_stage(nbuf, nx0, nx1, nfn0, nfn1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf = nbuf;
      }
    }
  }

  // Reduce 8-lane row sum(x^2) into tg_sq[0..31]
  my_sq += simd_shuffle_xor(my_sq, ushort(1));
  my_sq += simd_shuffle_xor(my_sq, ushort(2));
  my_sq += simd_shuffle_xor(my_sq, ushort(4));
  if ((t & 7u) == 0u) tg_sq[rx] = my_sq;

  // Store 2 K-slices of [32 x 24] partials into tg_fn (6,144 B, zero extra TG-SRAM!)
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* tg_out = tg_fn; // [2][32][24]
  simdgroup_store(acc0, tg_out + (sk * 32u + sm * 8u) * 24u + 0u,  24u);
  simdgroup_store(acc1, tg_out + (sk * 32u + sm * 8u) * 24u + 8u,  24u);
  simdgroup_store(acc2, tg_out + (sk * 32u + sm * 8u) * 24u + 16u, 24u);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Each of 8 SGs finishes 4 rows (dr = 0..3) with exact in-register Sinkhorn
  const ushort q  = (L >= 8u && L < 24u) ? (L - 8u) : 0u;
  const ushort rj = 8u + (q & ~ushort(3));
  const ushort ck = 8u + (q & 3u);
  for (uint dr = 0u; dr < 4u; ++dr) {
    const uint lr = sg * 4u + dr;
    const uint r = r0 + lr;
    if (r >= a.rows) break;
    float dot_v = 0.0f;
    if (L < 24u) {
      dot_v = tg_out[(0u * 32u + lr) * 24u + L] + tg_out[(1u * 32u + lr) * 24u + L];
    }
    const float inv = precise::rsqrt(tg_sq[lr] / float(a.dim) + a.eps);
    const float mix = dot_v * inv;
    if (L < 4u) PRE[r * 4u + L] = precise::divide(1.0f, 1.0f + precise::exp(-(mix * SCALE[0] + BASE[L]))) + a.hc_eps;
    else if (L < 8u) POST[r * 4u + L - 4u] = a.alpha * precise::divide(1.0f, 1.0f + precise::exp(-(mix * SCALE[1] + BASE[L])));
    float c = mix * SCALE[2] + BASE[8u + q];
    {
      const float c0 = simd_shuffle(c, rj), c1 = simd_shuffle(c, ushort(rj + 1u));
      const float c2 = simd_shuffle(c, ushort(rj + 2u)), c3 = simd_shuffle(c, ushort(rj + 3u));
      const float mx = max(max(c0, c1), max(c2, c3));
      const float ex = precise::exp(c - mx);
      float s = 0.0f;
      for (ushort k = 0u; k < 4u; ++k) s += simd_shuffle(ex, ushort(rj + k));
      c = precise::divide(ex, s) + a.hc_eps;
    }
    for (uint it = 0u; it < a.iters; ++it) {
      if (it > 0u) {
        const float s = ((simd_shuffle(c, rj) + simd_shuffle(c, ushort(rj + 1u))) + simd_shuffle(c, ushort(rj + 2u))) + simd_shuffle(c, ushort(rj + 3u));
        c = precise::divide(c, s + a.hc_eps);
      }
      const float s = ((simd_shuffle(c, ck) + simd_shuffle(c, ushort(ck + 4u))) + simd_shuffle(c, ushort(ck + 8u))) + simd_shuffle(c, ushort(ck + 12u));
      c = precise::divide(c, s + a.hc_eps);
    }
    if (L >= 8u && L < 24u) COMB[r * 16u + q] = c;
  }
}


// R62.2: Exact IEEE-FP32 simdgroup_float8x8 MMA hc_mix with BM=32, BK=64, single-buffered 15.0 KiB TG-SRAM
// (<= 16 KiB -> 2 TGs/core occupancy on M5 + 2x less FN traffic than BM=16 sgm!)
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_hc_mix_sgm32_lo(
    const device bfloat* X [[buffer(0)]], const device float* FN [[buffer(1)]], const device float* SCALE [[buffer(2)]],
    const device float* BASE [[buffer(3)]], device float* PRE [[buffer(4)]], device float* POST [[buffer(5)]],
    device float* COMB [[buffer(6)]], constant TfHcMixArgs& a [[buffer(7)]], uint tg_x_id [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]], uint L [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint BM = 32u;
  constexpr uint BK = 64u;
  constexpr uint STRIDE = 68u;
  threadgroup float tg_x[BM * STRIDE];    // 8,704 B
  threadgroup float tg_fn[24u * STRIDE];  // 6,528 B
  threadgroup float tg_sq[BM];            //   128 B (total 15,360 B = 15.0 KiB!)

  const uint r0 = tg_x_id * BM;
  if (r0 >= a.rows) return;

  const uint rx = t >> 3u;           // 0..31
  const uint cx = (t & 7u) << 3u;    // 0, 8, ..., 56
  const uint gr = r0 + rx;
  const bool x_live = (gr < a.rows);
  const ulong x_row_off = x_live ? (ulong(gr) * ulong(a.dim)) : 0ul;
  float my_sq = 0.0f;

  const uint sm = sg & 3u;  // 0..3 -> rows 0..7, 8..15, 16..23, 24..31
  const uint sk = sg >> 2u; // 0..1 -> K slice 0, 32

  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const uint fm0 = t >> 4u;
  const uint fc0 = (t & 15u) << 2u;
  const uint idx1 = t + 256u;
  const uint fm1 = idx1 >> 4u;
  const uint fc1 = (idx1 & 15u) << 2u;

  for (uint k = 0u; k < a.dim; k += BK) {
    {
      threadgroup float4* dx = (threadgroup float4*)(tg_x + rx * STRIDE + cx);
      if (x_live && (k + cx < a.dim)) {
        const device bfloat4* xp = (const device bfloat4*)(X + x_row_off + k + cx);
        const float4 f0 = float4(xp[0]);
        const float4 f1 = float4(xp[1]);
        dx[0] = f0;
        dx[1] = f1;
        my_sq = fma(f0.x, f0.x, my_sq); my_sq = fma(f0.y, f0.y, my_sq);
        my_sq = fma(f0.z, f0.z, my_sq); my_sq = fma(f0.w, f0.w, my_sq);
        my_sq = fma(f1.x, f1.x, my_sq); my_sq = fma(f1.y, f1.y, my_sq);
        my_sq = fma(f1.z, f1.z, my_sq); my_sq = fma(f1.w, f1.w, my_sq);
      } else {
        dx[0] = float4(0.0f);
        dx[1] = float4(0.0f);
      }
    }
    *(threadgroup float4*)(tg_fn + fm0 * STRIDE + fc0) =
        (k + fc0 < a.dim) ? *(const device float4*)(FN + ulong(fm0) * ulong(a.dim) + k + fc0) : float4(0.0f);
    if (t < 128u) {
      *(threadgroup float4*)(tg_fn + fm1 * STRIDE + fc1) =
          (k + fc1 < a.dim) ? *(const device float4*)(FN + ulong(fm1) * ulong(a.dim) + k + fc1) : float4(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint kk = 0u; kk < 32u; kk += 8u) {
      const uint k_loc = sk * 32u + kk;
      simdgroup_float8x8 a_mat, b0, b1, b2;
      simdgroup_load(a_mat, tg_x + (sm * 8u) * STRIDE + k_loc, STRIDE);
      simdgroup_load(b0, tg_fn + 0u * STRIDE + k_loc, STRIDE, ulong2(0), true);
      simdgroup_multiply_accumulate(acc0, a_mat, b0, acc0);
      simdgroup_load(b1, tg_fn + 8u * STRIDE + k_loc, STRIDE, ulong2(0), true);
      simdgroup_multiply_accumulate(acc1, a_mat, b1, acc1);
      simdgroup_load(b2, tg_fn + 16u * STRIDE + k_loc, STRIDE, ulong2(0), true);
      simdgroup_multiply_accumulate(acc2, a_mat, b2, acc2);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  my_sq += simd_shuffle_xor(my_sq, ushort(1));
  my_sq += simd_shuffle_xor(my_sq, ushort(2));
  my_sq += simd_shuffle_xor(my_sq, ushort(4));
  if ((t & 7u) == 0u) tg_sq[rx] = my_sq;

  threadgroup float* tg_out = tg_fn; // [2][32][24] = 6,144 B <= 6,528 B
  simdgroup_store(acc0, tg_out + (sk * 32u + sm * 8u) * 24u + 0u,  24u);
  simdgroup_store(acc1, tg_out + (sk * 32u + sm * 8u) * 24u + 8u,  24u);
  simdgroup_store(acc2, tg_out + (sk * 32u + sm * 8u) * 24u + 16u, 24u);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const ushort q  = (L >= 8u && L < 24u) ? (L - 8u) : 0u;
  const ushort rj = 8u + (q & ~ushort(3));
  const ushort ck = 8u + (q & 3u);
  for (uint dr = 0u; dr < 4u; ++dr) {
    const uint lr = sg * 4u + dr;
    const uint r = r0 + lr;
    if (r >= a.rows) break;
    float dot_v = 0.0f;
    if (L < 24u) {
      dot_v = tg_out[(0u * 32u + lr) * 24u + L] + tg_out[(1u * 32u + lr) * 24u + L];
    }
    const float inv = precise::rsqrt(tg_sq[lr] / float(a.dim) + a.eps);
    const float mix = dot_v * inv;
    if (L < 4u) PRE[r * 4u + L] = precise::divide(1.0f, 1.0f + precise::exp(-(mix * SCALE[0] + BASE[L]))) + a.hc_eps;
    else if (L < 8u) POST[r * 4u + L - 4u] = a.alpha * precise::divide(1.0f, 1.0f + precise::exp(-(mix * SCALE[1] + BASE[L])));
    float c = mix * SCALE[2] + BASE[8u + q];
    {
      const float c0 = simd_shuffle(c, rj), c1 = simd_shuffle(c, ushort(rj + 1u));
      const float c2 = simd_shuffle(c, ushort(rj + 2u)), c3 = simd_shuffle(c, ushort(rj + 3u));
      const float mx = max(max(c0, c1), max(c2, c3));
      const float ex = precise::exp(c - mx);
      float s = 0.0f;
      for (ushort k = 0u; k < 4u; ++k) s += simd_shuffle(ex, ushort(rj + k));
      c = precise::divide(ex, s) + a.hc_eps;
    }
    for (uint it = 0u; it < a.iters; ++it) {
      if (it > 0u) {
        const float s = ((simd_shuffle(c, rj) + simd_shuffle(c, ushort(rj + 1u))) + simd_shuffle(c, ushort(rj + 2u))) + simd_shuffle(c, ushort(rj + 3u));
        c = precise::divide(c, s + a.hc_eps);
      }
      const float s = ((simd_shuffle(c, ck) + simd_shuffle(c, ushort(ck + 4u))) + simd_shuffle(c, ushort(ck + 8u))) + simd_shuffle(c, ushort(ck + 12u));
      c = precise::divide(c, s + a.hc_eps);
    }
    if (L >= 8u && L < 24u) COMB[r * 16u + q] = c;
  }
}
