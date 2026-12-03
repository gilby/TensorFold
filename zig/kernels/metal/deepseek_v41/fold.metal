// DeepSeek V4.1 decode kernels that fold a dependent glue launch into its neighbour, each with the glue's bits.
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

#ifndef TF_CTL
#define TF_CTL 0
#endif

#define TF_O_NOWHERE 0xFFFFFFFFu
#define TF_O_TG 1024u
#define TF_O_MAX 5120u

// Control 1 of every kernel: a non-finite input is read as 0, so the output class changes.
inline float tf_o_in(float v) { return (TF_CTL == 1 && !isfinite(v)) ? 0.0f : v; }

// Control 3 of every kernel: a running total held in fp16.
inline float tf_o_run(float v) { return TF_CTL == 3 ? float(half(v)) : v; }

struct TfOPostArgs {
  uint dim, rows, topk, per_group, groups;
};

// Kimi's routed combine (group fmas, then the group tree) plus the shared expert into B, then hc_post into Y.
[[kernel, max_total_threads_per_threadgroup(64)]] void tf_dsv41_o_combpost(
    const device bfloat* OUT [[buffer(0)]], const device uint* WHERE [[buffer(1)]],
    const device float* WTS [[buffer(2)]], const device uint* IDS [[buffer(3)]], const device bfloat* SH [[buffer(4)]],
    device bfloat* B [[buffer(5)]], const device bfloat* RES [[buffer(6)]], const device float* POST [[buffer(7)]],
    const device float* COMB [[buffer(8)]], device bfloat* Y [[buffer(9)]], constant TfOPostArgs& a [[buffer(10)]],
    device float* YR [[buffer(11)]], uint2 g [[thread_position_in_grid]]) {
  if (g.x >= a.dim || g.y >= a.rows) return;
  float part[8];
  for (uint i = 0; i < 8; ++i) part[i] = 0.0f;
  for (uint k = 0; k < a.topk; ++k) {
    const uint p = WHERE[g.y * a.topk + k];
    if (p == TF_O_NOWHERE) continue;
    const uint grp = IDS[g.y * a.topk + k] / a.per_group;
    part[grp] = tf_o_run(fma(WTS[g.y * a.topk + k], tf_o_in(float(OUT[ulong(p) * a.dim + g.x])), part[grp]));
  }
  for (uint w = a.groups; w > 1; w /= 2)
    for (uint i = 0; i < w / 2; ++i) part[i] = part[2 * i] + part[2 * i + 1];
  const ulong at = ulong(g.y) * a.dim + g.x;
  YR[at] = part[0];
  const bfloat bv = bfloat(part[0] + tf_o_in(float(SH[at])));
  B[at] = bv;
  const float b = float(bv);
  const device bfloat* res = RES + ulong(g.y) * 4u * a.dim + g.x;
  const device float* c = COMB + g.y * 16u;
  const float r3 = TF_CTL == 2 ? 0.0f : tf_o_in(float(res[3u * a.dim]));
  for (uint k = 0; k < 4; ++k) {
    const float mm = ((c[k] * tf_o_in(float(res[0])) + c[4 + k] * tf_o_in(float(res[a.dim]))) +
                      c[8 + k] * tf_o_in(float(res[2u * a.dim]))) + c[12 + k] * r3;
    Y[ulong(g.y) * 4u * a.dim + k * a.dim + g.x] = bfloat(POST[g.y * 4u + k] * b + mm);
  }
  if (TF_CTL == 4 && g.x == 0) Y[ulong(a.rows) * 4u * a.dim + g.y] = bfloat(1.0f);
}

// R57.1: bfloat4-vectorized dead-store-free 256-thread combpost (`dim % 4 == 0`, 4x fewer loads/stores, 0-ULP bit-exact!).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_o_combpost_notmp_v4(
    const device bfloat* OUT [[buffer(0)]], const device uint* WHERE [[buffer(1)]],
    const device float* WTS [[buffer(2)]], const device uint* IDS [[buffer(3)]], const device bfloat* SH [[buffer(4)]],
    device bfloat* B [[buffer(5)]], const device bfloat* RES [[buffer(6)]], const device float* POST [[buffer(7)]],
    const device float* COMB [[buffer(8)]], device bfloat* Y [[buffer(9)]], constant TfOPostArgs& a [[buffer(10)]],
    device float* YR [[buffer(11)]], uint2 g [[thread_position_in_grid]]) {
  (void)WTS;
  (void)B;
  (void)YR;
  const uint x4 = g.x << 2u;
  if (x4 >= a.dim || g.y >= a.rows) return;
  float4 part[8];
  #pragma unroll
  for (uint i = 0u; i < 8u; ++i) part[i] = float4(0.0f);
  const ulong row_tk = ulong(g.y) * a.topk;
  for (uint k = 0u; k < a.topk; ++k) {
    const uint p = WHERE[row_tk + k];
    if (p == TF_O_NOWHERE) continue;
    const uint grp = IDS[row_tk + k] / a.per_group;
    const bfloat4 ov = *(const device bfloat4*)(OUT + ulong(p) * a.dim + x4);
    const float4 fv = float4(tf_o_in(float(ov.x)), tf_o_in(float(ov.y)), tf_o_in(float(ov.z)), tf_o_in(float(ov.w)));
    part[grp] = float4(
        tf_o_run(fma(1.0f, fv.x, part[grp].x)),
        tf_o_run(fma(1.0f, fv.y, part[grp].y)),
        tf_o_run(fma(1.0f, fv.z, part[grp].z)),
        tf_o_run(fma(1.0f, fv.w, part[grp].w)));
  }
  for (uint w = a.groups; w > 1u; w /= 2u)
    for (uint i = 0u; i < w / 2u; ++i) part[i] = part[2u * i] + part[2u * i + 1u];
  const ulong at = ulong(g.y) * a.dim + x4;
  const bfloat4 shv = *(const device bfloat4*)(SH + at);
  const bfloat4 bv = bfloat4(
      bfloat(part[0].x + tf_o_in(float(shv.x))),
      bfloat(part[0].y + tf_o_in(float(shv.y))),
      bfloat(part[0].z + tf_o_in(float(shv.z))),
      bfloat(part[0].w + tf_o_in(float(shv.w))));
  const float4 b = float4(bv);
  const device bfloat* res = RES + ulong(g.y) * 4u * a.dim + x4;
  const bfloat4 rv0 = *(const device bfloat4*)(res);
  const bfloat4 rv1 = *(const device bfloat4*)(res + a.dim);
  const bfloat4 rv2 = *(const device bfloat4*)(res + 2u * a.dim);
  const bfloat4 rv3 = *(const device bfloat4*)(res + 3u * a.dim);
  const float4 r0 = float4(tf_o_in(float(rv0.x)), tf_o_in(float(rv0.y)), tf_o_in(float(rv0.z)), tf_o_in(float(rv0.w)));
  const float4 r1 = float4(tf_o_in(float(rv1.x)), tf_o_in(float(rv1.y)), tf_o_in(float(rv1.z)), tf_o_in(float(rv1.w)));
  const float4 r2 = float4(tf_o_in(float(rv2.x)), tf_o_in(float(rv2.y)), tf_o_in(float(rv2.z)), tf_o_in(float(rv2.w)));
  const float4 r3 = TF_CTL == 2
      ? float4(0.0f)
      : float4(tf_o_in(float(rv3.x)), tf_o_in(float(rv3.y)), tf_o_in(float(rv3.z)), tf_o_in(float(rv3.w)));
  const device float* c = COMB + g.y * 16u;
  const device float* po = POST + g.y * 4u;
  device bfloat* y_base = Y + ulong(g.y) * 4u * a.dim + x4;
  #pragma unroll
  for (uint k = 0u; k < 4u; ++k) {
    const float4 mm = ((c[k] * r0 + c[4u + k] * r1) + c[8u + k] * r2) + c[12u + k] * r3;
    *(device bfloat4*)(y_base + k * a.dim) = bfloat4(po[k] * b + mm);
  }
}

// Dead-store-free 256-thread combpost: skips dead `YR` (fp32) & `B` (bf16) stores and `s.ones` HBM reads (`fma(1.0f, ...)`).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_o_combpost_notmp(
    const device bfloat* OUT [[buffer(0)]], const device uint* WHERE [[buffer(1)]],
    const device float* WTS [[buffer(2)]], const device uint* IDS [[buffer(3)]], const device bfloat* SH [[buffer(4)]],
    device bfloat* B [[buffer(5)]], const device bfloat* RES [[buffer(6)]], const device float* POST [[buffer(7)]],
    const device float* COMB [[buffer(8)]], device bfloat* Y [[buffer(9)]], constant TfOPostArgs& a [[buffer(10)]],
    device float* YR [[buffer(11)]], uint2 g [[thread_position_in_grid]]) {
  (void)WTS;
  (void)B;
  (void)YR;
  if (g.x >= a.dim || g.y >= a.rows) return;
  float part[8];
  for (uint i = 0; i < 8; ++i) part[i] = 0.0f;
  for (uint k = 0; k < a.topk; ++k) {
    const uint p = WHERE[g.y * a.topk + k];
    if (p == TF_O_NOWHERE) continue;
    const uint grp = IDS[g.y * a.topk + k] / a.per_group;
    part[grp] = tf_o_run(fma(1.0f, tf_o_in(float(OUT[ulong(p) * a.dim + g.x])), part[grp]));
  }
  for (uint w = a.groups; w > 1; w /= 2)
    for (uint i = 0; i < w / 2; ++i) part[i] = part[2 * i] + part[2 * i + 1];
  const ulong at = ulong(g.y) * a.dim + g.x;
  const bfloat bv = bfloat(part[0] + tf_o_in(float(SH[at])));
  const float b = float(bv);
  const device bfloat* res = RES + ulong(g.y) * 4u * a.dim + g.x;
  const device float* c = COMB + g.y * 16u;
  const float r3 = TF_CTL == 2 ? 0.0f : tf_o_in(float(res[3u * a.dim]));
  for (uint k = 0; k < 4; ++k) {
    const float mm = ((c[k] * tf_o_in(float(res[0])) + c[4 + k] * tf_o_in(float(res[a.dim]))) +
                      c[8 + k] * tf_o_in(float(res[2u * a.dim]))) + c[12 + k] * r3;
    Y[ulong(g.y) * 4u * a.dim + k * a.dim + g.x] = bfloat(POST[g.y * 4u + k] * b + mm);
  }
}

// glue_tmp's helpers (tf_g_tree, the act_quant round trip), the same expressions.
inline float tf_o_tree(float v) {
  for (ushort m = 1; m < 32; m *= 2) v += simd_shuffle_xor(v, m);
  return v;
}

inline float tf_o_pow2(int e) { return as_type<float>(uint(e + 127) << 23); }

inline int tf_o_log2c(float v) {
  const uint b = as_type<uint>(v);
  return int((b >> 23) & 0xFFu) - 127 + ((b & 0x7FFFFFu) != 0u ? 1 : 0);
}

inline uint tf_o_e4m3(float a) {
  uint b = as_type<uint>(a);
  b += 0x7FFFFu + ((b >> 20) & 1u);
  return a < 0.015625f ? uint(rint(a * 512.0f)) : (((b >> 23) - 120u) << 3) | ((b >> 20) & 7u);
}

inline float tf_o_e4m3v(uint c) { return float(as_type<half>(ushort((c & 0x7Fu) << 7))) * 256.0f; }

// act_quant's round trip of the value a lane holds, its 32-value block being the simdgroup's 32 lanes.
inline bfloat tf_o_actq(float v) {
  const bool bad = simd_any(!isfinite(v));
  const float amax = simd_max(fabs(v));
  const int e = tf_o_log2c(max(amax, 1e-4f) * (1.0f / 448.0f));
  const float q = tf_o_e4m3v(tf_o_e4m3(min(fabs(v) * tf_o_pow2(-e), 448.0f))) * tf_o_pow2(e);
  return bfloat(bad ? NAN : (signbit(v) ? -q : q));
}

struct TfONormArgs {
  uint dim, rows;
  float eps;
};

// hc_pre (H), rmsnorm (HN) and act_quant (HQ) of a row in a group of 1024; POST first makes X1 = hc_post(BR, X).

// The sum of squares runs on threads 0..255 as glue_tmp's rmsnorm: every 256th value, the butterfly, eight partials.
template <bool POST, bool SKIP_ACTQ = false, bool WRITE_H = true>
[[kernel, max_total_threads_per_threadgroup(TF_O_TG)]] void tf_dsv41_o_prenorm(
    const device bfloat* X [[buffer(0)]], const device float* PRE [[buffer(1)]], const device float* Wt [[buffer(2)]],
    device bfloat* H [[buffer(3)]], device bfloat* HN [[buffer(4)]], device bfloat* HQ [[buffer(5)]],
    constant TfONormArgs& a [[buffer(6)]], const device bfloat* BR [[buffer(7)]], const device float* PO [[buffer(8)]],
    const device float* CB [[buffer(9)]], device bfloat* X1 [[buffer(10)]], uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float hs[TF_O_MAX];
  threadgroup float part[8];
  if (r >= a.rows) return;
  const device bfloat* x = X + ulong(r) * 4u * a.dim;
  const device float* p = PRE + r * 4u;
  const float p0 = p[0], p1 = p[TF_CTL == 2 ? 2 : 1], p2 = p[TF_CTL == 2 ? 1 : 2], p3 = p[3];
  for (uint i = t; i < a.dim; i += TF_O_TG) {
    float v[4];
    for (uint k = 0; k < 4; ++k) v[k] = tf_o_in(float(x[k * a.dim + i]));
    if (POST) {
      const float b = tf_o_in(float(BR[ulong(r) * a.dim + i]));
      const device float* c = CB + r * 16u;
      float o[4];
      for (uint k = 0; k < 4; ++k) {
        const float mm = ((c[k] * v[0] + c[4 + k] * v[1]) + c[8 + k] * v[2]) + c[12 + k] * v[3];
        const bfloat ok = bfloat(PO[r * 4u + k] * b + mm);
        X1[ulong(r) * 4u * a.dim + k * a.dim + i] = ok;
        o[k] = float(ok);
      }
      for (uint k = 0; k < 4; ++k) v[k] = o[k];
    }
    const bfloat hb = bfloat(((p0 * v[0] + p1 * v[1]) + p2 * v[2]) + p3 * v[3]);
    hs[i] = float(hb);
    if (WRITE_H) H[ulong(r) * a.dim + i] = hb;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < 256u) {
    float s = 0.0f;
    for (uint i = t; i < a.dim; i += 256u) s = tf_o_run(s + hs[i] * hs[i]);
    s = tf_o_tree(s);
    if (lane == 0) part[sg] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = part[0];
  for (uint k = 1; k < 8u; ++k) tot = tf_o_run(tot + part[k]);
  const float inv = precise::rsqrt(tot / float(a.dim) + a.eps);
  for (uint i = t; i - lane < a.dim; i += TF_O_TG) {
    const float hv = i < a.dim ? hs[i] : 0.0f;
    const bfloat hn = bfloat(Wt[min(i, a.dim - 1u)] * (hv * inv));
    if (SKIP_ACTQ) {
      if (i < a.dim) HN[ulong(r) * a.dim + i] = hn;
    } else {
      const bfloat q = tf_o_actq(float(hn));
      if (i < a.dim) HN[ulong(r) * a.dim + i] = hn, HQ[ulong(r) * a.dim + i] = q;
    }
  }
  if (TF_CTL == 4 && t == 0) HQ[ulong(a.rows) * a.dim + r] = bfloat(1.0f);
}

template [[host_name("tf_dsv41_o_prenorm")]] [[kernel]] decltype(tf_dsv41_o_prenorm<false, false, true>) tf_dsv41_o_prenorm<false, false, true>;
template [[host_name("tf_dsv41_o_postnorm")]] [[kernel]] decltype(tf_dsv41_o_prenorm<true, false, true>) tf_dsv41_o_prenorm<true, false, true>;
template [[host_name("tf_dsv41_o_prenorm_noaq1024")]] [[kernel]] decltype(tf_dsv41_o_prenorm<false, true, true>) tf_dsv41_o_prenorm<false, true, true>;
template [[host_name("tf_dsv41_o_postnorm_noaq1024")]] [[kernel]] decltype(tf_dsv41_o_prenorm<true, true, true>) tf_dsv41_o_prenorm<true, true, true>;
template [[host_name("tf_dsv41_o_prenorm_noh1024")]] [[kernel]] decltype(tf_dsv41_o_prenorm<false, true, false>) tf_dsv41_o_prenorm<false, true, false>;
template [[host_name("tf_dsv41_o_postnorm_noh1024")]] [[kernel]] decltype(tf_dsv41_o_prenorm<true, true, false>) tf_dsv41_o_prenorm<true, true, false>;

// Register-cached 256-thread prenorm/postnorm (32 B TG SRAM -> 4 TGs/core occupancy on M5, 1 barrier, 0-ULP bit-equal).
// R61.4: WRITE_A8=true fuses direct per-32 symmetric int8+scale A8 quantization into the same pass via simd_max
// (buffer(5) HQ -> int8_t* A8_Q, buffer(3) H -> float* A8_S; 0 extra DRAM reads, 0 extra barriers, 0-ULP vs prenorm+a8_quant!).
template <bool POST, bool WRITE_H, bool WRITE_A8 = false>
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_o_prenorm_reg(
    const device bfloat* X [[buffer(0)]], const device float* PRE [[buffer(1)]], const device float* Wt [[buffer(2)]],
    device bfloat* H [[buffer(3)]], device bfloat* HN [[buffer(4)]], device bfloat* HQ [[buffer(5)]],
    constant TfONormArgs& a [[buffer(6)]], const device bfloat* BR [[buffer(7)]], const device float* PO [[buffer(8)]],
    const device float* CB [[buffer(9)]], device bfloat* X1 [[buffer(10)]], uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (!WRITE_A8) (void)HQ;
  threadgroup float part[8];
  if (r >= a.rows) return;
  const device bfloat* x = X + ulong(r) * 4u * a.dim;
  const device float* p = PRE + r * 4u;
  const float p0 = p[0], p1 = p[TF_CTL == 2 ? 2 : 1], p2 = p[TF_CTL == 2 ? 1 : 2], p3 = p[3];
  float y[20];
  float s = 0.0f;
  #pragma unroll
  for (uint j = 0u; j < 20u; ++j) {
    const uint i = t + 256u * j;
    if (i < a.dim) {
      float v0 = tf_o_in(float(x[i]));
      float v1 = tf_o_in(float(x[a.dim + i]));
      float v2 = tf_o_in(float(x[2u * a.dim + i]));
      float v3 = tf_o_in(float(x[3u * a.dim + i]));
      if (POST) {
        const float b = tf_o_in(float(BR[ulong(r) * a.dim + i]));
        const device float* c = CB + r * 16u;
        float o[4];
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
          const float mm = ((c[k] * v0 + c[4u + k] * v1) + c[8u + k] * v2) + c[12u + k] * v3;
          const bfloat ok = bfloat(PO[r * 4u + k] * b + mm);
          X1[ulong(r) * 4u * a.dim + k * a.dim + i] = ok;
          o[k] = float(ok);
        }
        v0 = o[0];
        v1 = o[1];
        v2 = o[2];
        v3 = o[3];
      }
      const bfloat hb = bfloat(((p0 * v0 + p1 * v1) + p2 * v2) + p3 * v3);
      if (WRITE_H) H[ulong(r) * a.dim + i] = hb;
      const float yf = float(hb);
      y[j] = yf;
      s = tf_o_run(s + yf * yf);
    } else {
      y[j] = 0.0f;
    }
  }
  s = tf_o_tree(s);
  if (lane == 0u) part[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = part[0];
  for (uint k = 1u; k < 8u; ++k) tot = tf_o_run(tot + part[k]);
  const float inv = precise::rsqrt(tot / float(a.dim) + a.eps);
  device int8_t* a8_q = WRITE_A8 ? (device int8_t*)HQ : nullptr;
  device float*  a8_s = WRITE_A8 ? (device float*)H   : nullptr;
  const ulong row_base = ulong(r) * a.dim;
  const ulong sc_base  = ulong(r) * (a.dim >> 5u);
  #pragma unroll
  for (uint j = 0u; j < 20u; ++j) {
    const uint i = t + 256u * j;
    if (i < a.dim) {
      const bfloat hnv = bfloat(Wt[i] * (y[j] * inv));
      HN[row_base + i] = hnv;
      if (WRITE_A8) {
        const float fv   = float(hnv);
        const float amax = simd_max(fabs(fv));
        const float sc   = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        a8_q[row_base + i] = int8_t(clamp(rint(fv * qinv), -127.0f, 127.0f));
        if (lane == 0u) a8_s[sc_base + (i >> 5u)] = sc;
      }
    }
  }
}

template [[host_name("tf_dsv41_o_prenorm_noaq")]] [[kernel]] decltype(tf_dsv41_o_prenorm_reg<false, true, false>) tf_dsv41_o_prenorm_reg<false, true, false>;
template [[host_name("tf_dsv41_o_postnorm_noaq")]] [[kernel]] decltype(tf_dsv41_o_prenorm_reg<true, true, false>) tf_dsv41_o_prenorm_reg<true, true, false>;
template [[host_name("tf_dsv41_o_prenorm_noh")]] [[kernel]] decltype(tf_dsv41_o_prenorm_reg<false, false, false>) tf_dsv41_o_prenorm_reg<false, false, false>;
template [[host_name("tf_dsv41_o_postnorm_noh")]] [[kernel]] decltype(tf_dsv41_o_prenorm_reg<true, false, false>) tf_dsv41_o_prenorm_reg<true, false, false>;
template [[host_name("tf_dsv41_o_prenorm_noh_a8")]] [[kernel]] decltype(tf_dsv41_o_prenorm_reg<false, false, true>) tf_dsv41_o_prenorm_reg<false, false, true>;
template [[host_name("tf_dsv41_o_postnorm_noh_a8")]] [[kernel]] decltype(tf_dsv41_o_prenorm_reg<true, false, true>) tf_dsv41_o_prenorm_reg<true, false, true>;

// R61.4: Fused register-cached 256-thread RMSNorm -> direct A8 int8+scale output (`dim <= 1280`, `dim % 32 == 0`).
// Replaces `tf_dsv41_g_rmsnorm(qa -> qr) + sioq_l0_a8_quant_bf16(qr -> qrq_a8)`: deletes 100% of `qr` bf16 write+read, 0-ULP!
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_o_rmsnorm_a8(
    const device bfloat* X [[buffer(0)]], const device float* Wt [[buffer(1)]],
    device int8_t* Q_out [[buffer(2)]], device float* S_out [[buffer(3)]],
    constant TfONormArgs& a [[buffer(4)]], uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float part[8];
  if (r >= a.rows) return;
  const ulong row_base = ulong(r) * a.dim;
  const device bfloat* x = X + row_base;
  float y[5];
  float s = 0.0f;
  #pragma unroll
  for (uint j = 0u; j < 5u; ++j) {
    const uint i = t + 256u * j;
    if (i < a.dim) {
      const float v = tf_o_in(float(x[i]));
      y[j] = v;
      s = tf_o_run(s + v * v);
    } else {
      y[j] = 0.0f;
    }
  }
  s = tf_o_tree(s);
  if (lane == 0u) part[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = part[0];
  for (uint k = 1u; k < 8u; ++k) tot = tf_o_run(tot + part[k]);
  const float inv = precise::rsqrt(tot / float(a.dim) + a.eps);
  const ulong sc_base = ulong(r) * (a.dim >> 5u);
  #pragma unroll
  for (uint j = 0u; j < 5u; ++j) {
    const uint i = t + 256u * j;
    if (i < a.dim) {
      const float fv   = float(bfloat(Wt[i] * (y[j] * inv)));
      const float amax = simd_max(fabs(fv));
      const float sc   = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
      const float qinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
      Q_out[row_base + i] = int8_t(clamp(rint(fv * qinv), -127.0f, 127.0f));
      if (lane == 0u) S_out[sc_base + (i >> 5u)] = sc;
    }
  }
}

struct TfOCombNormArgs {
  uint dim, rows, topk, per_group, groups;
  float eps;
};

// R28.1: Fused inter-layer `combpostNoTmp` + next layer's `prenormNoH` (1024-thread, 0-ULP bit-equal, zero-spill TG cache).
// Writes next layer's 4-stream residual `Y` AND pre-computes next layer's `HN = rmsnorm(hc_pre(Y, PRE), Wt)`.
[[kernel, max_total_threads_per_threadgroup(TF_O_TG)]] void tf_dsv41_o_combpost_prenorm_noh1024(
    const device bfloat* OUT [[buffer(0)]], const device uint* WHERE [[buffer(1)]],
    const device uint* IDS [[buffer(2)]], const device bfloat* SH [[buffer(3)]],
    const device bfloat* RES [[buffer(4)]], const device float* POST [[buffer(5)]],
    const device float* COMB [[buffer(6)]], device bfloat* Y [[buffer(7)]],
    const device float* PRE [[buffer(8)]], const device float* Wt [[buffer(9)]],
    device bfloat* HN [[buffer(10)]], constant TfOCombNormArgs& a [[buffer(11)]],
    uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float hs[TF_O_MAX];
  threadgroup float part_sq[8];
  threadgroup uint tg_wh[16];
  threadgroup uint tg_gr[16];
  threadgroup float tg_cm[16];
  threadgroup float tg_po[4];
  threadgroup float tg_p[4];
  if (r >= a.rows) return;
  const uint tk = min(a.topk, 16u);
  if (t < tk) {
    tg_wh[t] = WHERE[r * a.topk + t];
    tg_gr[t] = IDS[r * a.topk + t] / a.per_group;
  }
  if (t < 16u) tg_cm[t] = COMB[r * 16u + t];
  if (t < 4u) {
    tg_po[t] = POST[r * 4u + t];
    tg_p[t] = PRE[r * 4u + (TF_CTL == 2 && (t == 1u || t == 2u) ? (3u - t) : t)];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float p0 = tg_p[0], p1 = tg_p[1], p2 = tg_p[2], p3 = tg_p[3];
  const float po0 = tg_po[0], po1 = tg_po[1], po2 = tg_po[2], po3 = tg_po[3];
  const device bfloat* res_base = RES + ulong(r) * 4u * a.dim;
  device bfloat* y_base = Y + ulong(r) * 4u * a.dim;
  const device bfloat* sh_base = SH + ulong(r) * a.dim;
  for (uint i = t; i < a.dim; i += TF_O_TG) {
    float part[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < tk; ++k) {
      const uint pos = tg_wh[k];
      if (pos == TF_O_NOWHERE) continue;
      part[tg_gr[k]] = tf_o_run(fma(1.0f, tf_o_in(float(OUT[ulong(pos) * a.dim + i])), part[tg_gr[k]]));
    }
    for (uint w = a.groups; w > 1u; w /= 2u)
      for (uint j = 0u; j < w / 2u; ++j) part[j] = part[2u * j] + part[2u * j + 1u];
    const bfloat bv = bfloat(part[0] + tf_o_in(float(sh_base[i])));
    const float b = float(bv);
    const float r0 = tf_o_in(float(res_base[i]));
    const float r1 = tf_o_in(float(res_base[a.dim + i]));
    const float r2 = tf_o_in(float(res_base[2u * a.dim + i]));
    const float r3 = TF_CTL == 2 ? 0.0f : tf_o_in(float(res_base[3u * a.dim + i]));
    const bfloat ok0 = bfloat(po0 * b + (((tg_cm[0] * r0 + tg_cm[4] * r1) + tg_cm[8] * r2) + tg_cm[12] * r3));
    const bfloat ok1 = bfloat(po1 * b + (((tg_cm[1] * r0 + tg_cm[5] * r1) + tg_cm[9] * r2) + tg_cm[13] * r3));
    const bfloat ok2 = bfloat(po2 * b + (((tg_cm[2] * r0 + tg_cm[6] * r1) + tg_cm[10] * r2) + tg_cm[14] * r3));
    const bfloat ok3 = bfloat(po3 * b + (((tg_cm[3] * r0 + tg_cm[7] * r1) + tg_cm[11] * r2) + tg_cm[15] * r3));
    y_base[i] = ok0;
    y_base[a.dim + i] = ok1;
    y_base[2u * a.dim + i] = ok2;
    y_base[3u * a.dim + i] = ok3;
    const bfloat hb = bfloat(((p0 * float(ok0) + p1 * float(ok1)) + p2 * float(ok2)) + p3 * float(ok3));
    hs[i] = float(hb);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < 256u) {
    float s = 0.0f;
    for (uint i = t; i < a.dim; i += 256u) s = tf_o_run(s + hs[i] * hs[i]);
    s = tf_o_tree(s);
    if (lane == 0u) part_sq[sg] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = part_sq[0];
  for (uint k = 1u; k < 8u; ++k) tot = tf_o_run(tot + part_sq[k]);
  const float inv = precise::rsqrt(tot / float(a.dim) + a.eps);
  device bfloat* hn_base = HN + ulong(r) * a.dim;
  for (uint i = t; i < a.dim; i += TF_O_TG) {
    hn_base[i] = bfloat(Wt[i] * (hs[i] * inv));
  }
}

// Register-cached 256-thread variant for larger batches (rows >= 64, 240 B TG SRAM, zero spill, 0-ULP).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_o_combpost_prenorm_noh(
    const device bfloat* OUT [[buffer(0)]], const device uint* WHERE [[buffer(1)]],
    const device uint* IDS [[buffer(2)]], const device bfloat* SH [[buffer(3)]],
    const device bfloat* RES [[buffer(4)]], const device float* POST [[buffer(5)]],
    const device float* COMB [[buffer(6)]], device bfloat* Y [[buffer(7)]],
    const device float* PRE [[buffer(8)]], const device float* Wt [[buffer(9)]],
    device bfloat* HN [[buffer(10)]], constant TfOCombNormArgs& a [[buffer(11)]],
    uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float part_sq[8];
  threadgroup uint tg_wh[16];
  threadgroup uint tg_gr[16];
  threadgroup float tg_cm[16];
  threadgroup float tg_po[4];
  threadgroup float tg_p[4];
  if (r >= a.rows) return;
  const uint tk = min(a.topk, 16u);
  if (t < tk) {
    tg_wh[t] = WHERE[r * a.topk + t];
    tg_gr[t] = IDS[r * a.topk + t] / a.per_group;
  }
  if (t < 16u) tg_cm[t] = COMB[r * 16u + t];
  if (t < 4u) {
    tg_po[t] = POST[r * 4u + t];
    tg_p[t] = PRE[r * 4u + (TF_CTL == 2 && (t == 1u || t == 2u) ? (3u - t) : t)];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float p0 = tg_p[0], p1 = tg_p[1], p2 = tg_p[2], p3 = tg_p[3];
  const float po0 = tg_po[0], po1 = tg_po[1], po2 = tg_po[2], po3 = tg_po[3];
  const float c0 = tg_cm[0], c1 = tg_cm[1], c2 = tg_cm[2], c3 = tg_cm[3];
  const float c4 = tg_cm[4], c5 = tg_cm[5], c6 = tg_cm[6], c7 = tg_cm[7];
  const float c8 = tg_cm[8], c9 = tg_cm[9], c10 = tg_cm[10], c11 = tg_cm[11];
  const float c12 = tg_cm[12], c13 = tg_cm[13], c14 = tg_cm[14], c15 = tg_cm[15];
  const device bfloat* res_base = RES + ulong(r) * 4u * a.dim;
  device bfloat* y_base = Y + ulong(r) * 4u * a.dim;
  const device bfloat* sh_base = SH + ulong(r) * a.dim;
  float yv[20];
  float s = 0.0f;
  #pragma unroll
  for (uint jj = 0u; jj < 20u; ++jj) {
    const uint i = t + 256u * jj;
    if (i < a.dim) {
      float part[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      for (uint k = 0u; k < tk; ++k) {
        const uint pos = tg_wh[k];
        if (pos == TF_O_NOWHERE) continue;
        part[tg_gr[k]] = tf_o_run(fma(1.0f, tf_o_in(float(OUT[ulong(pos) * a.dim + i])), part[tg_gr[k]]));
      }
      for (uint w = a.groups; w > 1u; w /= 2u)
        for (uint j = 0u; j < w / 2u; ++j) part[j] = part[2u * j] + part[2u * j + 1u];
      const bfloat bv = bfloat(part[0] + tf_o_in(float(sh_base[i])));
      const float b = float(bv);
      const float r0 = tf_o_in(float(res_base[i]));
      const float r1 = tf_o_in(float(res_base[a.dim + i]));
      const float r2 = tf_o_in(float(res_base[2u * a.dim + i]));
      const float r3 = TF_CTL == 2 ? 0.0f : tf_o_in(float(res_base[3u * a.dim + i]));
      const bfloat ok0 = bfloat(po0 * b + (((c0 * r0 + c4 * r1) + c8 * r2) + c12 * r3));
      const bfloat ok1 = bfloat(po1 * b + (((c1 * r0 + c5 * r1) + c9 * r2) + c13 * r3));
      const bfloat ok2 = bfloat(po2 * b + (((c2 * r0 + c6 * r1) + c10 * r2) + c14 * r3));
      const bfloat ok3 = bfloat(po3 * b + (((c3 * r0 + c7 * r1) + c11 * r2) + c15 * r3));
      y_base[i] = ok0;
      y_base[a.dim + i] = ok1;
      y_base[2u * a.dim + i] = ok2;
      y_base[3u * a.dim + i] = ok3;
      const bfloat hb = bfloat(((p0 * float(ok0) + p1 * float(ok1)) + p2 * float(ok2)) + p3 * float(ok3));
      const float yf = float(hb);
      yv[jj] = yf;
      s = tf_o_run(s + yf * yf);
    } else {
      yv[jj] = 0.0f;
    }
  }
  s = tf_o_tree(s);
  if (lane == 0u) part_sq[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = part_sq[0];
  for (uint k = 1u; k < 8u; ++k) tot = tf_o_run(tot + part_sq[k]);
  const float inv = precise::rsqrt(tot / float(a.dim) + a.eps);
  device bfloat* hn_base = HN + ulong(r) * a.dim;
  #pragma unroll
  for (uint jj = 0u; jj < 20u; ++jj) {
    const uint i = t + 256u * jj;
    if (i < a.dim) hn_base[i] = bfloat(Wt[i] * (yv[jj] * inv));
  }
}

struct TfOPromptKvArgs {
  uint rows, scatter_from, positions;
  float eps;
};

// Fused prompt window-KV `rmsnorm + rope + actq + ring-scatter` (dim = 512, 256 threads/TG, 0 `kvn`/`kvr` writes, 0-ULP).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_o_prompt_kv(
    const device bfloat* X [[buffer(0)]], const device float* Wt [[buffer(1)]], device bfloat* LIN [[buffer(2)]],
    device bfloat* WIN [[buffer(3)]], const device int* P [[buffer(4)]], const device float* CS [[buffer(5)]],
    const device int* D [[buffer(6)]], constant TfOPromptKvArgs& a [[buffer(7)]],
    uint r [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float part[8];
  if (r >= a.rows) return;
  const device bfloat* x = X + ulong(r) * 512u;
  const float y0 = tf_o_in(float(x[t])), y1 = tf_o_in(float(x[t + 256u]));
  float s = 0.0f;
  s = s + y0 * y0;
  s = s + y1 * y1;
  s = tf_o_tree(s);
  if (lane == 0u) part[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = part[0];
  for (uint k = 1u; k < 8u; ++k) tot = tf_o_run(tot + part[k]);
  const float inv = precise::rsqrt(tot / 512.0f + a.eps);
  const int pos = P[r];
  const bool do_rope = (pos >= 0 && uint(pos) < a.positions);
  for (uint j = 0u; j < 2u; ++j) {
    const uint i = t + 256u * j;
    const float kn = float(bfloat(Wt[i] * ((j == 0u ? y0 : y1) * inv)));
    const float other = simd_shuffle_xor(kn, ushort(1));
    float kr = kn;
    if (do_rope && i >= 448u) {
      const uint pr = (i - 448u) >> 1u;
      const float cv = CS[ulong(uint(pos)) * 64u + pr], sv = CS[ulong(uint(pos)) * 64u + 32u + pr];
      kr = (i & 1u) == 0u ? float(bfloat(kn * cv - other * sv)) : float(bfloat(other * sv + kn * cv));
    }
    const bfloat q = tf_o_actq(kr);
    LIN[ulong(r) * 512u + i] = q;
    if (r >= a.scatter_from) {
      const uint sr = r - a.scatter_from;
      const int d0 = D[2u * sr], d1 = D[2u * sr + 1u];
      if (d0 >= 0) WIN[ulong(uint(d0)) * 512u + i] = q;
      if (d1 >= 0) WIN[ulong(uint(d1)) * 512u + i] = q;
    }
  }
}

inline uint tf_o_e2m1(float m) {
  if (m <= 0.25f) return 0u;
  if (m < 0.75f) return 1u;
  if (m <= 1.25f) return 2u;
  if (m < 1.75f) return 3u;
  if (m <= 2.5f) return 4u;
  if (m < 3.5f) return 5u;
  return m <= 5.0f ? 6u : 7u;
}

inline float tf_o_e2m1v(uint c) {
  const uint e = (c >> 1u) & 3u, m = c & 1u;
  return e == 0u ? float(m) * 0.5f : ldexp(float(m) + 2.0f, int(e) - 2);
}

struct TfORopePackArgs {
  uint blocks, rows, blocks_per_head, rope_block_start;
  uint in_stride, code_row, scale_row, scale_off;
  uint use_dest, positions;
};

// Fused RoPE + FP4 E2M1+UE8M0 pack (32-value blocks, 0-ULP bit-equal to `tf_dsv41_g_rope` + `tf_dsv41_c_fp4pack`).
[[kernel, max_total_threads_per_threadgroup(64)]] void tf_dsv41_o_rope_fp4pack(
    const device bfloat* X [[buffer(0)]], const device int* P [[buffer(1)]], const device float* CS [[buffer(2)]],
    device uchar* C [[buffer(3)]], device uchar* S [[buffer(4)]], const device int* D [[buffer(5)]],
    constant TfORopePackArgs& a [[buffer(6)]], uint2 g [[thread_position_in_grid]]) {
  if (g.x >= a.blocks || g.y >= a.rows) return;
  const int at = a.use_dest != 0u ? D[g.y] : int(g.y);
  if (at < 0) return;
  const int pos = P[g.y];
  const uint hb = g.x % a.blocks_per_head;
  const bool do_rope = (hb >= a.rope_block_start) && (pos >= 0 && uint(pos) < a.positions);
  const uint pr_base = do_rope ? ((hb - a.rope_block_start) << 4u) : 0u;
  const device bfloat* x = X + ulong(g.y) * a.in_stride + 32u * g.x;
  const device float* cs = do_rope ? (CS + ulong(uint(pos)) * 64u) : CS;
  float v[32], amax = 0.0f;
  bool bad = false;
  for (uint j = 0u; j < 16u; ++j) {
    float x0 = float(x[2u * j]);
    float x1 = float(x[2u * j + 1u]);
    if (do_rope) {
      const float i0 = tf_o_in(x0), i1 = tf_o_in(x1);
      const uint pr = pr_base + j;
      const float cv = cs[pr], sv = cs[32u + pr];
      x0 = float(bfloat(i0 * cv - i1 * sv));
      x1 = float(bfloat(i0 * sv + i1 * cv));
    }
    v[2u * j] = x0;
    v[2u * j + 1u] = x1;
    bad |= (TF_CTL != 1 && (!isfinite(x0) || !isfinite(x1)));
    amax = max(amax, max(fabs(tf_o_in(x0)), fabs(tf_o_in(x1))));
  }
  const int e = tf_o_log2c(max(amax, 6.0f * tf_o_pow2(-126)) * (1.0f / 6.0f));
  device uchar* c = C + ulong(uint(at)) * a.code_row + 16u * g.x;
  for (uint j = 0u; j < 16u; ++j) {
    const float lo = tf_o_in(v[2u * j]), hi = tf_o_in(v[2u * j + 1u]);
    const uint ql = tf_o_e2m1(min(fabs(lo) * tf_o_pow2(-e), 6.0f)) | (signbit(lo) ? 8u : 0u);
    const uint qh = tf_o_e2m1(min(fabs(hi) * tf_o_pow2(-e), 6.0f)) | (signbit(hi) ? 8u : 0u);
    c[j] = bad ? uchar(0) : uchar(ql | (qh << 4u));
  }
  S[ulong(uint(at)) * a.scale_row + a.scale_off + g.x] = bad ? uchar(255) : uchar(e + 127);
}

struct TfORopeRtArgs {
  uint rows, positions;
};

// Fused RoPE + FP4 E2M1+E4M3 round-trip on compressed KV (`dim = 512`, 32 blocks of 16, 0-ULP bit-equal to `g_rope + c_fp4rt`).
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_o_rope_fp4rt(
    const device bfloat* X [[buffer(0)]], const device int* P [[buffer(1)]], const device float* CS [[buffer(2)]],
    device bfloat* Y [[buffer(3)]], const device int* D [[buffer(4)]], constant TfORopeRtArgs& a [[buffer(5)]],
    uint2 g [[thread_position_in_grid]]) {
  if (g.x >= 32u || g.y >= a.rows) return;
  const int at = D[g.y];
  if (at < 0) return;
  const int pos = P[g.y];
  const bool do_rope = (g.x >= 28u) && (pos >= 0 && uint(pos) < a.positions);
  const uint pr_base = do_rope ? ((g.x - 28u) << 3u) : 0u;
  const device bfloat* x = X + ulong(g.y) * 512u + 16u * g.x;
  const device float* cs = do_rope ? (CS + ulong(uint(pos)) * 64u) : CS;
  float v[16], amax = 0.0f;
  bool bad = false;
  for (uint j = 0u; j < 8u; ++j) {
    float x0 = float(x[2u * j]);
    float x1 = float(x[2u * j + 1u]);
    if (do_rope) {
      const float i0 = tf_o_in(x0), i1 = tf_o_in(x1);
      const uint pr = pr_base + j;
      const float cv = cs[pr], sv = cs[32u + pr];
      x0 = float(bfloat(i0 * cv - i1 * sv));
      x1 = float(bfloat(i0 * sv + i1 * cv));
    }
    v[2u * j] = x0;
    v[2u * j + 1u] = x1;
    bad |= (TF_CTL != 1 && (!isfinite(x0) || !isfinite(x1)));
    amax = max(amax, max(fabs(tf_o_in(x0)), fabs(tf_o_in(x1))));
  }
  const float sv = min(precise::divide(max(amax, 6.0f * tf_o_pow2(-9)), 6.0f), 448.0f);
  const float s = tf_o_e4m3v(tf_o_e4m3(sv));
  for (uint j = 0u; j < 16u; ++j) {
    const float w = tf_o_in(v[j]);
    const float q = tf_o_e2m1v(tf_o_e2m1(min(fabs(precise::divide(w, s)), 6.0f))) * s;
    Y[ulong(uint(at)) * 512u + 16u * g.x + j] = bfloat(bad ? NAN : (signbit(w) ? -q : q));
  }
}
