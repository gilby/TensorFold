// NemoChonk SiOQ v0.9.8 0-ULP 4-SG K-split small-M NAX HI6_LUT64 kernels (M=2..16).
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

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
// 4-SG K-split small-M NAX HI6_LUT64 GEMM (0-ULP exact, TILE_M=8 or 16).
template <uint TILE_M, bool OUT_BF16>
inline void nc_sioq_hi6_lut64_ksplit4_nax_impl(
    const device int8_t*      act_i8,
    const device float*       act_scales_b,
    const device uint8_t*     codes,
    const device uint8_t*     scales_packed,
    device void*              out_ptr,
    uint M, uint N, uint K, uint y_stride, float clamp_scale,
    uint tgid_x, uint sg, uint lane,
    threadgroup int8_t        (*tg_a)[TILE_M * 128],
    threadgroup int8_t        (*tg_w)[16 * 128],
    threadgroup float         (*tg_as)[TILE_M],
    threadgroup float         (*tg_ws)[16],
    threadgroup int8_t*       tg_lut,
    threadgroup float         (*tg_red)[TILE_M * 16]) {
  using namespace mpp::tensor_ops;
  const uint col0 = tgid_x * 16u;
  if (col0 >= N || M == 0u || (K & 127u) != 0u) return;
  const uint live_rows = metal::min(TILE_M, M);
  const uint live_cols = metal::min(16u, N - col0);
  const uint nb = K >> 7u;

  const uint t = sg * 32u + lane;
  if (t < 64u) tg_lut[t] = ((const device int8_t*)scales_packed)[t];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto shape_mul = matmul2d_descriptor(TILE_M, 16, 128, false, true, false,
                                                 matmul2d_descriptor::mode::multiply);
  matmul2d<shape_mul, execution_simdgroup> op_mul;
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> a_ten(tg_a[sg], dextents<int32_t, 2>(128, TILE_M));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten(tg_w[sg], dextents<int32_t, 2>(128, 16));

  auto a_sl = a_ten.template slice<128, TILE_M>(0, 0);
  auto b_sl = b_ten.template slice<128, 16>(0, 0);
  auto blk_acc = op_mul.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_sl)>,
      metal::remove_addrspace_t<decltype(b_sl)>, int32_t>();
  const uint cap = blk_acc.get_capacity();
  float f_acc[TILE_M];
  HINT_UNROLL for (uint e = 0u; e < cap; ++e) f_acc[e] = 0.0f;

  const uint r_loc = lane >> 1u;
  const uint half_k = lane & 1u;
  const uint wr_src = col0 + (r_loc < live_cols ? r_loc : 0u);
  const uint lo_bytes = K >> 1u;
  const uint row_bytes = lo_bytes + (K >> 2u);
  const device uint8_t* lo4_row = codes + size_t(wr_src) * row_bytes;
  const device uint8_t* hi2_row = lo4_row + lo_bytes;
  const device half* scales_f16 = (const device half*)(scales_packed + 64u);

  for (uint kb = sg; kb < nb; kb += 4u) {
    const uint ar0 = lane >> 3u;
    const uint ac  = (lane & 7u) * 16u;
    HINT_UNROLL
    for (uint rbase = 0u; rbase < TILE_M; rbase += 4u) {
      if (rbase == 0u || rbase < live_rows) {
        const uint ar = rbase + ar0;
        const uint sr = (ar < live_rows) ? ar : 0u;
        *(threadgroup uint4*)(tg_a[sg] + ar * 128u + ac) = *(const device uint4*)(act_i8 + size_t(sr) * K + size_t(kb) * 128u + ac);
      }
    }
    if (lane < 16u) tg_ws[sg][lane] = (lane < live_cols) ? float(scales_f16[size_t(col0 + lane) * nb + kb]) : 0.0f;
    if (lane < TILE_M) tg_as[sg][lane] = (lane < live_rows) ? act_scales_b[size_t(lane) * nb + kb] : 0.0f;

    threadgroup char4* dst4 = (threadgroup char4*)(tg_w[sg] + r_loc * 128u + half_k * 64u);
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
    simdgroup_barrier(mem_flags::mem_threadgroup);
    op_mul.run(a_sl, b_sl, blk_acc);
    HINT_UNROLL
    for (uint e = 0u; e < cap; ++e) {
      const auto idx = blk_acc.get_multidimensional_index(e);
      f_acc[e] += (float(blk_acc[e]) * tg_as[sg][uint(idx[1])]) * tg_ws[sg][uint(idx[0])];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  HINT_UNROLL
  for (uint e = 0u; e < cap; ++e) {
    if (blk_acc.is_valid_element(e)) {
      const auto idx = blk_acc.get_multidimensional_index(e);
      tg_red[sg][uint(idx[1]) * 16u + uint(idx[0])] = f_acc[e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint idx = t; idx < live_rows * 16u; idx += 128u) {
    const uint rr = idx >> 4u;
    const uint cc = idx & 15u;
    if (cc < live_cols) {
      float v = tg_red[0][idx] + tg_red[1][idx] + tg_red[2][idx] + tg_red[3][idx];
      if constexpr (OUT_BF16) {
        if (clamp_scale > 0.0f) v = nc_clamped_relu2(v, clamp_scale);
        ((device bfloat*)out_ptr)[size_t(rr) * y_stride + (col0 + cc)] = bfloat(v);
      } else {
        ((device float*)out_ptr)[size_t(rr) * y_stride + (col0 + cc)] = v;
      }
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void nc_sioq_hi6_lut64_nax_m8_bf16(
    const device int8_t*        act_i8        [[buffer(0)]],
    const device float*         act_scales_b  [[buffer(1)]],
    const device uint8_t*       codes         [[buffer(2)]],
    const device uint8_t*       scales_packed [[buffer(3)]],
    device bfloat*              out_bf        [[buffer(4)]],
    constant NcSioqBf16GemmArgs& a            [[buffer(5)]],
    uint3 tgid                                [[threadgroup_position_in_grid]],
    uint  sg                                  [[simdgroup_index_in_threadgroup]],
    uint  lane                                [[thread_index_in_simdgroup]]) {
  threadgroup int8_t tg_a[4][8 * 128];
  threadgroup int8_t tg_w[4][16 * 128];
  threadgroup float  tg_as[4][8];
  threadgroup float  tg_ws[4][16];
  threadgroup int8_t tg_lut[64];
  threadgroup float  tg_red[4][8 * 16];
  nc_sioq_hi6_lut64_ksplit4_nax_impl<8u, true>(act_i8, act_scales_b, codes, scales_packed, out_bf, a.M, a.N, a.K, a.y_stride, a.clamp_scale, tgid.x, sg, lane, tg_a, tg_w, tg_as, tg_ws, tg_lut, tg_red);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void nc_sioq_hi6_lut64_nax_m8_f32(
    const device int8_t*        act_i8        [[buffer(0)]],
    const device float*         act_scales_b  [[buffer(1)]],
    const device uint8_t*       codes         [[buffer(2)]],
    const device uint8_t*       scales_packed [[buffer(3)]],
    device float*               out_f32       [[buffer(4)]],
    constant SioqV09GemmArgs&   a             [[buffer(5)]],
    uint3 tgid                                [[threadgroup_position_in_grid]],
    uint  sg                                  [[simdgroup_index_in_threadgroup]],
    uint  lane                                [[thread_index_in_simdgroup]]) {
  threadgroup int8_t tg_a[4][8 * 128];
  threadgroup int8_t tg_w[4][16 * 128];
  threadgroup float  tg_as[4][8];
  threadgroup float  tg_ws[4][16];
  threadgroup int8_t tg_lut[64];
  threadgroup float  tg_red[4][8 * 16];
  nc_sioq_hi6_lut64_ksplit4_nax_impl<8u, false>(act_i8, act_scales_b, codes, scales_packed, out_f32, a.M, a.N, a.K, a.N, 0.0f, tgid.x, sg, lane, tg_a, tg_w, tg_as, tg_ws, tg_lut, tg_red);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void nc_sioq_hi6_lut64_nax_m16_bf16(
    const device int8_t*        act_i8        [[buffer(0)]],
    const device float*         act_scales_b  [[buffer(1)]],
    const device uint8_t*       codes         [[buffer(2)]],
    const device uint8_t*       scales_packed [[buffer(3)]],
    device bfloat*              out_bf        [[buffer(4)]],
    constant NcSioqBf16GemmArgs& a            [[buffer(5)]],
    uint3 tgid                                [[threadgroup_position_in_grid]],
    uint  sg                                  [[simdgroup_index_in_threadgroup]],
    uint  lane                                [[thread_index_in_simdgroup]]) {
  threadgroup int8_t tg_a[4][16 * 128];
  threadgroup int8_t tg_w[4][16 * 128];
  threadgroup float  tg_as[4][16];
  threadgroup float  tg_ws[4][16];
  threadgroup int8_t tg_lut[64];
  threadgroup float  tg_red[4][16 * 16];
  nc_sioq_hi6_lut64_ksplit4_nax_impl<16u, true>(act_i8, act_scales_b, codes, scales_packed, out_bf, a.M, a.N, a.K, a.y_stride, a.clamp_scale, tgid.x, sg, lane, tg_a, tg_w, tg_as, tg_ws, tg_lut, tg_red);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void nc_sioq_hi6_lut64_nax_m16_f32(
    const device int8_t*        act_i8        [[buffer(0)]],
    const device float*         act_scales_b  [[buffer(1)]],
    const device uint8_t*       codes         [[buffer(2)]],
    const device uint8_t*       scales_packed [[buffer(3)]],
    device float*               out_f32       [[buffer(4)]],
    constant SioqV09GemmArgs&   a             [[buffer(5)]],
    uint3 tgid                                [[threadgroup_position_in_grid]],
    uint  sg                                  [[simdgroup_index_in_threadgroup]],
    uint  lane                                [[thread_index_in_simdgroup]]) {
  threadgroup int8_t tg_a[4][16 * 128];
  threadgroup int8_t tg_w[4][16 * 128];
  threadgroup float  tg_as[4][16];
  threadgroup float  tg_ws[4][16];
  threadgroup int8_t tg_lut[64];
  threadgroup float  tg_red[4][16 * 16];
  nc_sioq_hi6_lut64_ksplit4_nax_impl<16u, false>(act_i8, act_scales_b, codes, scales_packed, out_f32, a.M, a.N, a.K, a.N, 0.0f, tgid.x, sg, lane, tg_a, tg_w, tg_as, tg_ws, tg_lut, tg_red);
}
#endif // __METAL_VERSION__ >= 400
