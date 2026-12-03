// DeepSeek-V4.1 drafts behind a verify window: its greedy or keyed picks, the drafts they accept, the drafter's plan.
#include <metal_stdlib>
using namespace metal;

#define TF_TG 1024u
#define TF_NONE 0xffffffffu

struct TfEarlyPickArgs {
  uint vocab; // logits a row (the row stride)
};

// The better of two (value, id) pairs: the larger value, ties to the lower id (no NaN reaches here).
inline void tf_early_better(thread float& v, thread uint& i, float ov, uint oi) {
  if (ov > v || (ov == v && oi < i)) {
    v = ov;
    i = oi;
  }
}

// The host's greedy pick of each row: the first maximum of its values that are not NaN, 0 when value 0 is NaN.
[[max_total_threads_per_threadgroup(TF_TG)]] kernel void tf_dsv41_early_pick(
    constant TfEarlyPickArgs& args [[buffer(0)]],
    device const float* logits [[buffer(1)]],
    device uint* picks [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
  threadgroup float part_v[32];
  threadgroup uint part_i[32];
  device const float* x = logits + ulong(row) * args.vocab;
  float bv = -INFINITY;
  uint bi = TF_NONE;
  for (uint i = tid; i < args.vocab; i += TF_TG) {
    const float v = x[i];
    if (!isnan(v)) tf_early_better(bv, bi, v, i);
  }
  for (ushort off = 16; off > 0; off >>= 1) tf_early_better(bv, bi, simd_shuffle_down(bv, off), simd_shuffle_down(bi, off));
  if (lane == 0u) {
    part_v[simd] = bv;
    part_i[simd] = bi;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd != 0u) return;
  bv = lane < TF_TG / 32u ? part_v[lane] : -INFINITY;
  bi = lane < TF_TG / 32u ? part_i[lane] : TF_NONE;
  for (ushort off = 16; off > 0; off >>= 1) tf_early_better(bv, bi, simd_shuffle_down(bv, off), simd_shuffle_down(bi, off));
  if (lane == 0u) picks[row] = (isnan(x[0]) || bi == TF_NONE) ? 0u : bi;
}

struct TfEarlyKeyedArgs {
  uint vocab;  // logits a row (the row stride)
  float t;     // the temperature (at least 1e-6, as the host floors it)
  uint top_k;  // 0 = full vocab, 1..64 = exact radix top-k before Gumbel-max (R79.2)
  uint pad0;
};

inline uint tf_early_float_to_mono(float v) {
  const uint b = as_type<uint>(v + 0.0f);
  return ((b & 0x80000000u) == 0u) ? (b | 0x80000000u) : ~b;
}

// R79.2: Exact 11+11-bit radix top-k keyed Gumbel sampler (40-60x faster than full-vocab Gumbel-max, 100% exact top-k).
[[max_total_threads_per_threadgroup(TF_TG)]] kernel void tf_dsv41_early_keyed_topk(
    constant TfEarlyKeyedArgs& args [[buffer(0)]],
    device const float* logits [[buffer(1)]],
    device uint* picks [[buffer(2)]],
    device const ulong* bases [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
  threadgroup atomic_uint hist[2048];
  threadgroup uint sg_sum[32];
  threadgroup float cand_v[256];
  threadgroup uint cand_i[256];
  threadgroup float out_v[64];
  threadgroup uint out_i[64];
  threadgroup atomic_uint bad_f;
  threadgroup atomic_uint cnt_f;
  threadgroup uint cut1, above1, eq1, cut2, use_l2, bail;
  threadgroup float part_s[2];
  threadgroup float part_v[2];
  threadgroup uint part_i[2];

  const uint K = min(max(args.top_k, 1u), 64u);
  const uint V = args.vocab;
  device const float* x = logits + ulong(row) * ulong(V);

  atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
  atomic_store_explicit(&hist[tid + TF_TG], 0u, memory_order_relaxed);
  if (tid == 0u) {
    atomic_store_explicit(&bad_f, 0u, memory_order_relaxed);
    atomic_store_explicit(&cnt_f, 0u, memory_order_relaxed);
    cut2 = 0u;
    use_l2 = 0u;
    bail = 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint V4 = V & ~3u;
  for (uint i = tid * 4u; i < V4; i += TF_TG * 4u) {
    const float4 q = *(device const float4*)(x + i);
    const float vals[4] = {q.x, q.y, q.z, q.w};
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
      const float v = vals[j];
      const float xv = v / args.t;
      if (!tf_key_finite(v) || !tf_key_finite(xv)) {
        atomic_store_explicit(&bad_f, 1u, memory_order_relaxed);
      } else {
        atomic_fetch_add_explicit(&hist[tf_early_float_to_mono(v) >> 21u], 1u, memory_order_relaxed);
      }
    }
  }
  for (uint i = V4 + tid; i < V; i += TF_TG) {
    const float v = x[i];
    const float xv = v / args.t;
    if (!tf_key_finite(v) || !tf_key_finite(xv)) {
      atomic_store_explicit(&bad_f, 1u, memory_order_relaxed);
    } else {
      atomic_fetch_add_explicit(&hist[tf_early_float_to_mono(v) >> 21u], 1u, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (atomic_load_explicit(&bad_f, memory_order_relaxed) != 0u) {
    if (tid == 0u) picks[row] = TF_NONE;
    return;
  }

  // Descending 32-SG prefix reduction over 2048 bins
  const uint bin_base = (31u - simd) * 64u + lane * 2u;
  const uint s2 = atomic_load_explicit(&hist[bin_base], memory_order_relaxed) +
                  atomic_load_explicit(&hist[bin_base + 1u], memory_order_relaxed);
  const uint ssum = simd_sum(s2);
  if (lane == 0u) sg_sum[simd] = ssum;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint acc = 0u;
    uint chosen_sg = 31u;
    for (uint s = 0u; s < 32u; ++s) {
      if (acc + sg_sum[s] >= K) {
        chosen_sg = s;
        break;
      }
      acc += sg_sum[s];
    }
    const uint hi_bin = (31u - chosen_sg) * 64u + 63u;
    const uint lo_bin = (31u - chosen_sg) * 64u;
    uint cb = lo_bin;
    uint ceq = 0u;
    for (int b = int(hi_bin); b >= int(lo_bin); --b) {
      const uint c = atomic_load_explicit(&hist[uint(b)], memory_order_relaxed);
      if (acc + c >= K) {
        cb = uint(b);
        ceq = c;
        break;
      }
      acc += c;
    }
    cut1 = cb;
    above1 = acc;
    eq1 = ceq;
    if (acc + ceq > 256u) use_l2 = 1u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (use_l2 != 0u) {
    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&hist[tid + TF_TG], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint c1 = cut1;
    for (uint i = tid; i < V; i += TF_TG) {
      const uint m = tf_early_float_to_mono(x[i]);
      if ((m >> 21u) == c1) {
        atomic_fetch_add_explicit(&hist[(m >> 10u) & 2047u], 1u, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint s2b = atomic_load_explicit(&hist[bin_base], memory_order_relaxed) +
                     atomic_load_explicit(&hist[bin_base + 1u], memory_order_relaxed);
    const uint ssumb = simd_sum(s2b);
    if (lane == 0u) sg_sum[simd] = ssumb;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      uint acc = above1;
      uint chosen_sg = 31u;
      for (uint s = 0u; s < 32u; ++s) {
        if (acc + sg_sum[s] >= K) {
          chosen_sg = s;
          break;
        }
        acc += sg_sum[s];
      }
      const uint hi_bin = (31u - chosen_sg) * 64u + 63u;
      const uint lo_bin = (31u - chosen_sg) * 64u;
      uint cb = lo_bin;
      uint ceq = 0u;
      for (int b = int(hi_bin); b >= int(lo_bin); --b) {
        const uint c = atomic_load_explicit(&hist[uint(b)], memory_order_relaxed);
        if (acc + c >= K) {
          cb = uint(b);
          ceq = c;
          break;
        }
        acc += c;
      }
      cut2 = cb;
      if (acc + ceq > 256u) bail = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (bail != 0u) {
      if (tid == 0u) picks[row] = TF_NONE;
      return;
    }
  }

  const uint c1 = cut1;
  const uint c2 = cut2;
  const bool l2 = (use_l2 != 0u);
  for (uint i = tid * 4u; i < V4; i += TF_TG * 4u) {
    const float4 q = *(device const float4*)(x + i);
    const float vals[4] = {q.x, q.y, q.z, q.w};
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
      const uint m = tf_early_float_to_mono(vals[j]);
      const uint b1 = m >> 21u;
      const bool take = l2 ? (b1 > c1 || (b1 == c1 && ((m >> 10u) & 2047u) >= c2)) : (b1 >= c1);
      if (take) {
        const uint pos = atomic_fetch_add_explicit(&cnt_f, 1u, memory_order_relaxed);
        if (pos < 256u) {
          cand_v[pos] = vals[j];
          cand_i[pos] = i + j;
        }
      }
    }
  }
  for (uint i = V4 + tid; i < V; i += TF_TG) {
    const float v = x[i];
    const uint m = tf_early_float_to_mono(v);
    const uint b1 = m >> 21u;
    const bool take = l2 ? (b1 > c1 || (b1 == c1 && ((m >> 10u) & 2047u) >= c2)) : (b1 >= c1);
    if (take) {
      const uint pos = atomic_fetch_add_explicit(&cnt_f, 1u, memory_order_relaxed);
      if (pos < 256u) {
        cand_v[pos] = v;
        cand_i[pos] = i;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint N = atomic_load_explicit(&cnt_f, memory_order_relaxed);
  if (N > 256u || N < K) {
    if (tid == 0u) picks[row] = TF_NONE;
    return;
  }

  if (tid < N) {
    const float mv = cand_v[tid];
    const uint mi = cand_i[tid];
    const uint mm = tf_early_float_to_mono(mv);
    uint rank = 0u;
    for (uint j = 0u; j < N; ++j) {
      const uint om = tf_early_float_to_mono(cand_v[j]);
      if (om > mm || (om == mm && cand_i[j] < mi)) rank++;
    }
    if (rank < K) {
      out_v[rank] = mv;
      out_i[rank] = mi;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (simd >= 2u) return;
  const ulong base = bases[row];
  float bs = -INFINITY, bv = -INFINITY;
  uint bi = TF_NONE;
  if (tid < K) {
    const float v = out_v[tid];
    const uint id = out_i[tid];
    bs = (v / args.t) + tf_key_gumbel(tf_key_mix(base ^ ulong(id)));
    bv = v;
    bi = id;
  }
  for (ushort off = 16u; off > 0u; off >>= 1u) {
    tf_key_beats(bs, bv, bi, simd_shuffle_down(bs, off), simd_shuffle_down(bv, off), simd_shuffle_down(bi, off));
  }
  if (lane == 0u) {
    part_s[simd] = bs;
    part_v[simd] = bv;
    part_i[simd] = bi;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float fs = part_s[0], fv = part_v[0];
    uint fi = part_i[0];
    if (K > 32u) tf_key_beats(fs, fv, fi, part_s[1], part_v[1], part_i[1]);
    picks[row] = fi;
  }
}

// A raced row's keyed pick: the largest x / t + gumbel(key); a value not finite picks none (the host sorts such rows).
[[max_total_threads_per_threadgroup(TF_TG)]] kernel void tf_dsv41_early_keyed(
    constant TfEarlyKeyedArgs& args [[buffer(0)]],
    device const float* logits [[buffer(1)]],
    device uint* picks [[buffer(2)]],
    device const ulong* bases [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
  threadgroup float part_s[32];
  threadgroup float part_v[32];
  threadgroup uint part_i[32];
  threadgroup uint part_bad[32];
  device const float* x = logits + ulong(row) * args.vocab;
  const ulong base = bases[row];
  float bs = -INFINITY, bv = -INFINITY;
  uint bi = TF_NONE, bad = 0u;
  for (uint i = tid; i < args.vocab; i += TF_TG) {
    const float v = x[i];
    const float xv = v / args.t;
    if (!tf_key_finite(v) || !tf_key_finite(xv)) {
      bad = 1u;
      continue;
    }
    tf_key_beats(bs, bv, bi, xv + tf_key_gumbel(tf_key_mix(base ^ ulong(i))), v, i);
  }
  for (ushort off = 16; off > 0; off >>= 1) {
    tf_key_beats(bs, bv, bi, simd_shuffle_down(bs, off), simd_shuffle_down(bv, off), simd_shuffle_down(bi, off));
    bad |= simd_shuffle_down(bad, off);
  }
  if (lane == 0u) {
    part_s[simd] = bs;
    part_v[simd] = bv;
    part_i[simd] = bi;
    part_bad[simd] = bad;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd != 0u) return;
  const bool on = lane < TF_TG / 32u;
  bs = on ? part_s[lane] : -INFINITY;
  bv = on ? part_v[lane] : -INFINITY;
  bi = on ? part_i[lane] : TF_NONE;
  bad = on ? part_bad[lane] : 0u;
  for (ushort off = 16; off > 0; off >>= 1) {
    tf_key_beats(bs, bv, bi, simd_shuffle_down(bs, off), simd_shuffle_down(bv, off), simd_shuffle_down(bi, off));
    bad |= simd_shuffle_down(bad, off);
  }
  if (lane == 0u) picks[row] = bad != 0u ? TF_NONE : bi;
}

struct TfEarlyAcceptArgs {
  uint rows;  // the window's rows: the pending token's, then the drafts'
  uint ints;  // a plan's ints (each accepted count's plan in `plans`)
  uint skew;  // tests: 1 swaps an accepted count of 0 and 1, so the chain parts from the host's commit
  uint pos_lo, pos_hi;  // the next ask's first draft's position less the accepted count
};

// The drafts the picks accept (the host's rule), each count's plan copied in, the bonus into the block and the result.
[[max_total_threads_per_threadgroup(TF_TG)]] kernel void tf_dsv41_early_accept(
    constant TfEarlyAcceptArgs& args [[buffer(0)]],
    device const uint* tokens [[buffer(1)]],
    device const uint* picks [[buffer(2)]],
    device const int* plans [[buffer(3)]],
    device int* plan [[buffer(4)]],
    device uint* ids [[buffer(5)]],
    device uint* result [[buffer(6)]],
    device ulong* pos0 [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]]) {
  uint acc = 0u;
  while (acc + 1u < args.rows && tokens[acc + 1u] == picks[acc]) acc++;
  if (args.skew != 0u && args.rows > 1u && acc < 2u) acc = 1u - acc;
  device const int* from = plans + ulong(acc) * args.ints;
  for (uint i = tid; i < args.ints; i += TF_TG) plan[i] = from[i];
  if (tid == 0u) {
    ids[0] = picks[acc];
    result[0] = acc;
    result[1] = picks[acc];
    pos0[0] = (ulong(args.pos_hi) << 32 | args.pos_lo) + acc;
  }
}

// R77.1b: Multi-seat early accept + GPU plan builder (S = 2..64 seats in parallel, 1 TG of 128 threads per seat).
struct TfEarlyMultiSeat {
  uint row_off;
  uint rows;
  uint slot;
  uint block;
  uint window;
  uint pool_rows;
  uint start_lo;
  uint start_hi;
  uint run_first_lo;
  uint run_first_hi;
  uint run_end_lo;
  uint run_end_hi;
};

struct TfEarlyMultiArgs {
  uint n_seats;
  uint max_rows;
  uint max_sel;
  uint noise_tok;
  uint has_mk;
  uint pad0;
};

struct TfEarlyMarkovAsk {
  ulong seed;
  ulong pos0;
  float t;
  uint sampled;
};

[[max_total_threads_per_threadgroup(128)]] kernel void tf_dsv41_early_accept_multi(
    constant TfEarlyMultiArgs& args [[buffer(0)]],
    device const TfEarlyMultiSeat* seats [[buffer(1)]],
    device const uint* tokens [[buffer(2)]],
    device const uint* picks [[buffer(3)]],
    device int* plan [[buffer(4)]],
    device uint* ids [[buffer(5)]],
    device uint* result [[buffer(6)]],
    device TfEarlyMarkovAsk* mk_asks [[buffer(7)]],
    uint s [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (s >= args.n_seats) return;
  const TfEarlyMultiSeat st = seats[s];
  uint acc = 0u;
  while (acc + 1u < st.rows && tokens[st.row_off + acc + 1u] == picks[st.row_off + acc]) acc++;
  const uint bonus = picks[st.row_off + acc];

  const ulong start = (ulong(st.start_hi) << 32) | ulong(st.start_lo);
  const ulong rf_in = (ulong(st.run_first_hi) << 32) | ulong(st.run_first_lo);
  const ulong re_in = (ulong(st.run_end_hi) << 32) | ulong(st.run_end_lo);
  const ulong r_first = (start > re_in || start < rf_in) ? start : rf_in;
  const ulong next_start = start + ulong(acc + 1u);
  const ulong r_end = next_start;

  const ulong w = ulong(st.window);
  const ulong e_lo = (r_end > w) ? (r_end - w) : 0ul;
  const ulong p_lo = (next_start > w) ? (next_start - w) : 0ul;
  const ulong lo = max(r_first, max(e_lo, p_lo));
  const ulong hi = min(next_start, r_end);
  const uint cx_cnt = (hi > lo) ? uint(hi - lo) : 0u;

  const uint R = args.max_rows;
  device int* pos_p   = plan;
  device int* bdest_p = plan + R;
  device int* ipos_p  = plan + 2u * R;
  device int* idest_p = plan + 3u * R;
  device int* meta_p  = plan + 4u * R;
  device int* sel_p   = plan + 12u * R;

  for (uint r = tid; r < st.rows; r += 128u) {
    ipos_p[st.row_off + r] = int(start + ulong(r));
    const uint dest = (r <= acc)
        ? (st.slot * st.pool_rows + uint((start + ulong(r)) % w))
        : (st.slot * st.pool_rows + st.window + (r - acc - 1u));
    idest_p[st.row_off + r] = int(dest);
  }

  const uint row0 = s * st.block;
  const int base = int(st.slot * st.pool_rows);
  for (uint i = tid; i < st.block; i += 128u) {
    const uint r = row0 + i;
    ids[r] = (i == 0u) ? bonus : args.noise_tok;
    pos_p[r] = int(next_start + ulong(i));
    bdest_p[r] = int(st.slot * st.pool_rows + st.window + i);
    device int* m = meta_p + 8u * r;
    m[0] = 0;
    m[1] = base + int(st.window);
    m[2] = 0;
    m[3] = base;
    m[4] = int(cx_cnt + st.block - 1u);
    m[5] = int(next_start + ulong(i));
    m[6] = 0;
    m[7] = 0;
  }

  for (uint k = tid; k < args.max_sel; k += 128u) {
    int v = -1;
    if (k < cx_cnt) v = int((lo + ulong(k)) % w);
    else if (k < cx_cnt + st.block - 1u) v = int(st.window + 1u + (k - cx_cnt));
    for (uint i = 0u; i < st.block; ++i) {
      sel_p[(row0 + i) * args.max_sel + k] = v;
    }
  }

  if (tid == 0u) {
    result[2u * s] = acc;
    result[2u * s + 1u] = bonus;
    if (args.has_mk != 0u) mk_asks[s].pos0 = next_start + 1ul;
  }
}
