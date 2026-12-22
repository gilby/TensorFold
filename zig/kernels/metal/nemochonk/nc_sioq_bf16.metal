// NemoChonk SiOQ v0.9.8 direct-BF16 strided + TGSM-LUT HI6_LUT64 decode and NAX prefill.
#include "nc_common.h"
#include "experts_common.h"
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

#ifndef HINT_UNROLL
#define HINT_UNROLL _Pragma("clang loop unroll(full)")
#endif

struct SioqV09GemmArgs {
  uint M;
  uint N;
  uint K;
  uint rate_q4;
};

struct NcSioqBf16GemmArgs {
  uint  M;
  uint  N;
  uint  K;
  uint  y_stride;
  float clamp_scale;
  uint  _pad;
};

inline float nc_sioq_half_simd_sum_f(float v) {
  v += simd_shuffle_xor(v, 8u);
  v += simd_shuffle_xor(v, 4u);
  v += simd_shuffle_xor(v, 2u);
  v += simd_shuffle_xor(v, 1u);
  return v;
}

inline float2 nc_sioq_half_simd_sum2_f(float2 v) {
  v += simd_shuffle_xor(v, 8u);
  v += simd_shuffle_xor(v, 4u);
  v += simd_shuffle_xor(v, 2u);
  v += simd_shuffle_xor(v, 1u);
  return v;
}

inline float4 nc_sioq_half_simd_sum4_f(float4 v) {
  v += simd_shuffle_xor(v, 8u);
  v += simd_shuffle_xor(v, 4u);
  v += simd_shuffle_xor(v, 2u);
  v += simd_shuffle_xor(v, 1u);
  return v;
}

// Direct-BF16 strided + TGSM-LUT HI6_LUT64 decode and 64x64 NAX prefill.

inline void nc_sioq_hi6_lut64_unpack_tg_f4(
    const threadgroup float* tg_lut,
    uint32_t l32,
    uint32_t h16,
    thread float4& w0,
    thread float4& w1) {
  w0 = float4(
      tg_lut[((l32 >>  0u) & 15u) | (((h16 >>  0u) & 3u) << 4u)],
      tg_lut[((l32 >>  4u) & 15u) | (((h16 >>  2u) & 3u) << 4u)],
      tg_lut[((l32 >>  8u) & 15u) | (((h16 >>  4u) & 3u) << 4u)],
      tg_lut[((l32 >> 12u) & 15u) | (((h16 >>  6u) & 3u) << 4u)]);
  w1 = float4(
      tg_lut[((l32 >> 16u) & 15u) | (((h16 >>  8u) & 3u) << 4u)],
      tg_lut[((l32 >> 20u) & 15u) | (((h16 >> 10u) & 3u) << 4u)],
      tg_lut[((l32 >> 24u) & 15u) | (((h16 >> 12u) & 3u) << 4u)],
      tg_lut[((l32 >> 28u) & 15u) | (((h16 >> 14u) & 3u) << 4u)]);
}

template <uint TM, bool UNROLL2, bool OUT_BF16>
inline void nc_sioq_hi6_lut64_decode_tg_impl(
    const device int8_t*     act_i8,
    const device float*      act_scales_b,
    const device uint32_t*   lo4_32,
    const device uint16_t*   hi2_16,
    const device half*       s_row,
    const threadgroup float* tg_lut,
    device void*             out_ptr,
    uint y_stride, float clamp_scale, uint K, uint nb, uint n, bool valid_n, uint l16) {
  float facc[TM];
  #pragma unroll
  for (uint m = 0u; m < TM; ++m) facc[m] = 0.0f;

  uint kb = 0u;
  if constexpr (UNROLL2) {
    for (; kb + 1u < nb; kb += 2u) {
      const uint ko0 = kb * 128u + l16 * 8u;
      const uint ko1 = ko0 + 128u;
      const uint32_t l0 = valid_n ? lo4_32[kb * 16u + l16] : 0u;
      const uint32_t h0 = valid_n ? uint(hi2_16[kb * 16u + l16]) : 0u;
      const uint32_t l1 = valid_n ? lo4_32[(kb + 1u) * 16u + l16] : 0u;
      const uint32_t h1 = valid_n ? uint(hi2_16[(kb + 1u) * 16u + l16]) : 0u;
      float4 w00, w01, w10, w11;
      nc_sioq_hi6_lut64_unpack_tg_f4(tg_lut, l0, h0, w00, w01);
      nc_sioq_hi6_lut64_unpack_tg_f4(tg_lut, l1, h1, w10, w11);
      const float ws0 = valid_n ? float(s_row[kb]) : 0.0f;
      const float ws1 = valid_n ? float(s_row[kb + 1u]) : 0.0f;

      float d0[TM], d1[TM];
      #pragma unroll
      for (uint m = 0u; m < TM; ++m) {
        const uint2 au0 = *(const device uint2*)(act_i8 + size_t(m) * K + ko0);
        d0[m] = metal::dot(float4(as_type<char4>(au0.x)), w00) +
                metal::dot(float4(as_type<char4>(au0.y)), w01);
      }
      #pragma unroll
      for (uint m = 0u; m < TM; ++m) {
        const uint2 au1 = *(const device uint2*)(act_i8 + size_t(m) * K + ko1);
        d1[m] = metal::dot(float4(as_type<char4>(au1.x)), w10) +
                metal::dot(float4(as_type<char4>(au1.y)), w11);
      }

      uint mi = 0u;
      #pragma unroll
      for (; mi + 4u <= TM; mi += 4u) {
        const float4 s0 = nc_sioq_half_simd_sum4_f(float4(d0[mi], d0[mi + 1u], d0[mi + 2u], d0[mi + 3u]));
        const float4 s1 = nc_sioq_half_simd_sum4_f(float4(d1[mi], d1[mi + 1u], d1[mi + 2u], d1[mi + 3u]));
        d0[mi + 0u] = s0.x; d0[mi + 1u] = s0.y; d0[mi + 2u] = s0.z; d0[mi + 3u] = s0.w;
        d1[mi + 0u] = s1.x; d1[mi + 1u] = s1.y; d1[mi + 2u] = s1.z; d1[mi + 3u] = s1.w;
      }
      #pragma unroll
      for (; mi + 2u <= TM; mi += 2u) {
        const float2 s0 = nc_sioq_half_simd_sum2_f(float2(d0[mi], d0[mi + 1u]));
        const float2 s1 = nc_sioq_half_simd_sum2_f(float2(d1[mi], d1[mi + 1u]));
        d0[mi + 0u] = s0.x; d0[mi + 1u] = s0.y;
        d1[mi + 0u] = s1.x; d1[mi + 1u] = s1.y;
      }
      if (mi < TM) {
        d0[mi] = nc_sioq_half_simd_sum_f(d0[mi]);
        d1[mi] = nc_sioq_half_simd_sum_f(d1[mi]);
      }

      #pragma unroll
      for (uint m = 0u; m < TM; ++m) {
        facc[m] += (d0[m] * act_scales_b[size_t(m) * nb + kb]) * ws0;
        facc[m] += (d1[m] * act_scales_b[size_t(m) * nb + kb + 1u]) * ws1;
      }
    }
  }

  for (; kb < nb; ++kb) {
    const uint ko = kb * 128u + l16 * 8u;
    const uint32_t l32 = valid_n ? lo4_32[kb * 16u + l16] : 0u;
    const uint32_t h16 = valid_n ? uint(hi2_16[kb * 16u + l16]) : 0u;
    float4 w0, w1;
    nc_sioq_hi6_lut64_unpack_tg_f4(tg_lut, l32, h16, w0, w1);
    const float ws = valid_n ? float(s_row[kb]) : 0.0f;

    float ds[TM];
    #pragma unroll
    for (uint m = 0u; m < TM; ++m) {
      const uint2 au = *(const device uint2*)(act_i8 + size_t(m) * K + ko);
      ds[m] = metal::dot(float4(as_type<char4>(au.x)), w0) +
              metal::dot(float4(as_type<char4>(au.y)), w1);
    }

    uint mi = 0u;
    #pragma unroll
    for (; mi + 4u <= TM; mi += 4u) {
      const float4 s4 = nc_sioq_half_simd_sum4_f(float4(ds[mi], ds[mi + 1u], ds[mi + 2u], ds[mi + 3u]));
      ds[mi + 0u] = s4.x; ds[mi + 1u] = s4.y; ds[mi + 2u] = s4.z; ds[mi + 3u] = s4.w;
    }
    #pragma unroll
    for (; mi + 2u <= TM; mi += 2u) {
      const float2 s2 = nc_sioq_half_simd_sum2_f(float2(ds[mi], ds[mi + 1u]));
      ds[mi + 0u] = s2.x; ds[mi + 1u] = s2.y;
    }
    if (mi < TM) {
      ds[mi] = nc_sioq_half_simd_sum_f(ds[mi]);
    }

    #pragma unroll
    for (uint m = 0u; m < TM; ++m) {
      facc[m] += (ds[m] * act_scales_b[size_t(m) * nb + kb]) * ws;
    }
  }

  if (valid_n && l16 == 0u) {
    if constexpr (OUT_BF16) {
      device bfloat* out_bf = (device bfloat*)out_ptr;
      #pragma unroll
      for (uint m = 0u; m < TM; ++m) {
        float v = facc[m];
        if (clamp_scale > 0.0f) v = nc_clamped_relu2(v, clamp_scale);
        out_bf[size_t(m) * y_stride + n] = bfloat(v);
      }
    } else {
      device float* out_f = (device float*)out_ptr;
      #pragma unroll
      for (uint m = 0u; m < TM; ++m) out_f[size_t(m) * y_stride + n] = facc[m];
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void nc_sioq_hi6_lut64_decode_bf16(
    const device int8_t*       act_i8        [[buffer(0)]],
    const device float*        act_scales_b  [[buffer(1)]],
    const device uint8_t*      codes         [[buffer(2)]],
    const device uint8_t*      scales_packed [[buffer(3)]],
    device bfloat*             out_bf        [[buffer(4)]],
    constant NcSioqBf16GemmArgs& a           [[buffer(5)]],
    uint3 tgid                               [[threadgroup_position_in_grid]],
    uint  sg                                 [[simdgroup_index_in_threadgroup]],
    uint  lane                               [[thread_index_in_simdgroup]]) {
  threadgroup float tg_lut[64];
  const uint t = sg * 32u + lane;
  if (t < 64u) tg_lut[t] = float(((const device int8_t*)scales_packed)[t]);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (a.M == 0u || a.M > 8u) return;
  const uint half_sg   = lane >> 4u;
  const uint l16       = lane & 15u;
  const uint n_sg_base = tgid.x * 8u + sg * 2u;
  if (n_sg_base >= a.N) return;
  const uint n         = n_sg_base + half_sg;
  const bool valid_n   = (n < a.N);
  const uint n_safe    = valid_n ? n : 0u;

  const uint K = a.K;
  const uint nb = K >> 7u;
  const uint lo_bytes = K >> 1u;
  const uint row_bytes = lo_bytes + (K >> 2u);
  const device uint32_t* lo4_32 = (const device uint32_t*)(codes + size_t(n_safe) * row_bytes);
  const device uint16_t* hi2_16 = (const device uint16_t*)(codes + size_t(n_safe) * row_bytes + lo_bytes);
  const device half*     s_row  = (const device half*)(scales_packed + 64u) + size_t(n_safe) * nb;

  switch (a.M) {
    case 1u: nc_sioq_hi6_lut64_decode_tg_impl<1u, true,  true>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, tg_lut, out_bf, a.y_stride, a.clamp_scale, K, nb, n, valid_n, l16); break;
    case 2u: nc_sioq_hi6_lut64_decode_tg_impl<2u, true,  true>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, tg_lut, out_bf, a.y_stride, a.clamp_scale, K, nb, n, valid_n, l16); break;
    case 3u: nc_sioq_hi6_lut64_decode_tg_impl<3u, true,  true>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, tg_lut, out_bf, a.y_stride, a.clamp_scale, K, nb, n, valid_n, l16); break;
    case 4u: nc_sioq_hi6_lut64_decode_tg_impl<4u, true,  true>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, tg_lut, out_bf, a.y_stride, a.clamp_scale, K, nb, n, valid_n, l16); break;
    case 5u: nc_sioq_hi6_lut64_decode_tg_impl<5u, false, true>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, tg_lut, out_bf, a.y_stride, a.clamp_scale, K, nb, n, valid_n, l16); break;
    case 6u: nc_sioq_hi6_lut64_decode_tg_impl<6u, false, true>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, tg_lut, out_bf, a.y_stride, a.clamp_scale, K, nb, n, valid_n, l16); break;
    case 7u: nc_sioq_hi6_lut64_decode_tg_impl<7u, false, true>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, tg_lut, out_bf, a.y_stride, a.clamp_scale, K, nb, n, valid_n, l16); break;
    default: nc_sioq_hi6_lut64_decode_tg_impl<8u, false, true>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, tg_lut, out_bf, a.y_stride, a.clamp_scale, K, nb, n, valid_n, l16); break;
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void nc_sioq_hi6_lut64_decode_f32_tg(
    const device int8_t*       act_i8        [[buffer(0)]],
    const device float*        act_scales_b  [[buffer(1)]],
    const device uint8_t*      codes         [[buffer(2)]],
    const device uint8_t*      scales_packed [[buffer(3)]],
    device float*              out_f         [[buffer(4)]],
    constant SioqV09GemmArgs&  a             [[buffer(5)]],
    uint3 tgid                               [[threadgroup_position_in_grid]],
    uint  sg                                 [[simdgroup_index_in_threadgroup]],
    uint  lane                               [[thread_index_in_simdgroup]]) {
  threadgroup float tg_lut[64];
  const uint t = sg * 32u + lane;
  if (t < 64u) tg_lut[t] = float(((const device int8_t*)scales_packed)[t]);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (a.M == 0u || a.M > 8u) return;
  const uint half_sg   = lane >> 4u;
  const uint l16       = lane & 15u;
  const uint n_sg_base = tgid.x * 8u + sg * 2u;
  if (n_sg_base >= a.N) return;
  const uint n         = n_sg_base + half_sg;
  const bool valid_n   = (n < a.N);
  const uint n_safe    = valid_n ? n : 0u;

  const uint K = a.K;
  const uint nb = K >> 7u;
  const uint lo_bytes = K >> 1u;
  const uint row_bytes = lo_bytes + (K >> 2u);
  const device uint32_t* lo4_32 = (const device uint32_t*)(codes + size_t(n_safe) * row_bytes);
  const device uint16_t* hi2_16 = (const device uint16_t*)(codes + size_t(n_safe) * row_bytes + lo_bytes);
  const device half*     s_row  = (const device half*)(scales_packed + 64u) + size_t(n_safe) * nb;

  switch (a.M) {
    case 1u: nc_sioq_hi6_lut64_decode_tg_impl<1u, true,  false>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, tg_lut, out_f, a.N, 0.0f, K, nb, n, valid_n, l16); break;
    case 2u: nc_sioq_hi6_lut64_decode_tg_impl<2u, true,  false>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, tg_lut, out_f, a.N, 0.0f, K, nb, n, valid_n, l16); break;
    case 3u: nc_sioq_hi6_lut64_decode_tg_impl<3u, true,  false>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, tg_lut, out_f, a.N, 0.0f, K, nb, n, valid_n, l16); break;
    case 4u: nc_sioq_hi6_lut64_decode_tg_impl<4u, true,  false>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, tg_lut, out_f, a.N, 0.0f, K, nb, n, valid_n, l16); break;
    case 5u: nc_sioq_hi6_lut64_decode_tg_impl<5u, false, false>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, tg_lut, out_f, a.N, 0.0f, K, nb, n, valid_n, l16); break;
    case 6u: nc_sioq_hi6_lut64_decode_tg_impl<6u, false, false>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, tg_lut, out_f, a.N, 0.0f, K, nb, n, valid_n, l16); break;
    case 7u: nc_sioq_hi6_lut64_decode_tg_impl<7u, false, false>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, tg_lut, out_f, a.N, 0.0f, K, nb, n, valid_n, l16); break;
    default: nc_sioq_hi6_lut64_decode_tg_impl<8u, false, false>(act_i8, act_scales_b, lo4_32, hi2_16, s_row, tg_lut, out_f, a.N, 0.0f, K, nb, n, valid_n, l16); break;
  }
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_sioq_hi6_lut64_prefill_bf16(
    const device int8_t*         act_i8        [[buffer(0)]],
    const device float*          act_scales_b  [[buffer(1)]],
    const device uint8_t*        codes         [[buffer(2)]],
    const device uint8_t*        scales_packed [[buffer(3)]],
    device bfloat*               out_bf        [[buffer(4)]],
    constant NcSioqBf16GemmArgs& a             [[buffer(5)]],
    uint3 tgid                                 [[threadgroup_position_in_grid]],
    uint  sg                                   [[simdgroup_index_in_threadgroup]],
    uint  lane                                 [[thread_index_in_simdgroup]]) {
  const uint col0 = tgid.x * 64u;
  const uint row0 = tgid.y * 64u;
  if (row0 >= a.M || col0 >= a.N) return;
  const uint live_rows = metal::min(64u, a.M - row0);
  const uint live_cols = metal::min(64u, a.N - col0);
  const uint nb = a.K >> 7u;

  threadgroup int8_t tg_a[64 * 128];
  threadgroup int8_t tg_w[64 * 128];
  threadgroup float  tg_as[64];
  threadgroup float  tg_ws[64];
  threadgroup int8_t tg_lut[64];

  const uint t = sg * 32u + lane;
  if (t < 64u) tg_lut[t] = ((const device int8_t*)scales_packed)[t];

  const uint r_loc = t >> 1u;
  const uint half_k = t & 1u;
  const uint tm = 32u * (sg >> 1u);
  const uint tn = 32u * (sg & 1u);

  constexpr auto shape_mul = matmul2d_descriptor(32, 32, 128, false, true, false,
                                                 matmul2d_descriptor::mode::multiply);
  matmul2d<shape_mul, execution_simdgroup> op_mul;
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> a_ten(tg_a, dextents<int32_t, 2>(128, 64));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten(tg_w, dextents<int32_t, 2>(128, 64));

  auto a_sl = a_ten.template slice<128, 32>(0, int32_t(tm));
  auto b_sl = b_ten.template slice<128, 32>(0, int32_t(tn));
  auto blk_acc = op_mul.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_sl)>,
      metal::remove_addrspace_t<decltype(b_sl)>, int32_t>();
  const uint cap = blk_acc.get_capacity();
  float f_acc[32];
  HINT_UNROLL for (uint e = 0u; e < cap; ++e) f_acc[e] = 0.0f;

  const uint r_src_a = row0 + (r_loc < live_rows ? r_loc : 0u);
  const uint wr_src  = col0 + (r_loc < live_cols ? r_loc : 0u);
  const uint lo_bytes = a.K >> 1u;
  const uint row_bytes = lo_bytes + (a.K >> 2u);
  const device uint8_t* lo4_row = codes + size_t(wr_src) * row_bytes;
  const device uint8_t* hi2_row = lo4_row + lo_bytes;
  const device half*    scales_f16 = (const device half*)(scales_packed + 64u);

  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint kb = 0u; kb < nb; ++kb) {
    const device uint4* src_a4 = (const device uint4*)(act_i8 + size_t(r_src_a) * a.K + size_t(kb) * 128u + half_k * 64u);
    threadgroup uint4*  dst_a4 = (threadgroup uint4*)(tg_a + r_loc * 128u + half_k * 64u);
    dst_a4[0] = src_a4[0]; dst_a4[1] = src_a4[1]; dst_a4[2] = src_a4[2]; dst_a4[3] = src_a4[3];
    if (t < 64u) {
      tg_as[t] = (t < live_rows) ? act_scales_b[size_t(row0 + t) * nb + kb] : 0.0f;
      tg_ws[t] = (t < live_cols) ? float(scales_f16[size_t(col0 + t) * nb + kb]) : 0.0f;
    }

    threadgroup char4* dst4 = (threadgroup char4*)(tg_w + r_loc * 128u + half_k * 64u);
    const device uint4* lo4_v = (const device uint4*)(lo4_row + size_t(kb) * 64u + half_k * 32u);
    const device uint2* hi2_v = (const device uint2*)(hi2_row + size_t(kb) * 32u + half_k * 16u);
    HINT_UNROLL
    for (uint b = 0u; b < 2u; ++b) {
      const uint4 lq = lo4_v[b];
      const uint2 hq = hi2_v[b];
      const uint32_t lv[4] = { lq.x, lq.y, lq.z, lq.w };
      const uint32_t hv[4] = { hq.x & 0xFFFFu, hq.x >> 16u, hq.y & 0xFFFFu, hq.y >> 16u };
      HINT_UNROLL
      for (uint j = 0u; j < 4u; ++j) {
        const uint32_t l32 = lv[j];
        const uint32_t h16 = hv[j];
        const uint base = (b * 4u + j) * 2u;
        dst4[base + 0u] = char4(
            tg_lut[((l32 >>  0u) & 15u) | (((h16 >>  0u) & 3u) << 4u)],
            tg_lut[((l32 >>  4u) & 15u) | (((h16 >>  2u) & 3u) << 4u)],
            tg_lut[((l32 >>  8u) & 15u) | (((h16 >>  4u) & 3u) << 4u)],
            tg_lut[((l32 >> 12u) & 15u) | (((h16 >>  6u) & 3u) << 4u)]);
        dst4[base + 1u] = char4(
            tg_lut[((l32 >> 16u) & 15u) | (((h16 >>  8u) & 3u) << 4u)],
            tg_lut[((l32 >> 20u) & 15u) | (((h16 >> 10u) & 3u) << 4u)],
            tg_lut[((l32 >> 24u) & 15u) | (((h16 >> 12u) & 3u) << 4u)],
            tg_lut[((l32 >> 28u) & 15u) | (((h16 >> 14u) & 3u) << 4u)]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    op_mul.run(a_sl, b_sl, blk_acc);

    HINT_UNROLL
    for (uint e = 0u; e < cap; ++e) {
      const auto idx = blk_acc.get_multidimensional_index(e);
      f_acc[e] += (float(blk_acc[e]) * tg_as[tm + uint(idx[1])]) * tg_ws[tn + uint(idx[0])];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  HINT_UNROLL
  for (uint e = 0u; e < cap; ++e) {
    const auto idx = blk_acc.get_multidimensional_index(e);
    const uint cc = tn + uint(idx[0]);
    const uint rr = tm + uint(idx[1]);
    if (cc < live_cols && rr < live_rows) {
      float v = f_acc[e];
      if (a.clamp_scale > 0.0f) v = nc_clamped_relu2(v, a.clamp_scale);
      out_bf[size_t(row0 + rr) * a.y_stride + (col0 + cc)] = bfloat(v);
    }
  }
}
#endif // __METAL_VERSION__ >= 400
