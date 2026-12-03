// DeepSeek V4.1 CSA2 attention over one shared latent row (key and value), as a decode launch or a prompt launch.

// Key order, whatever the launch: the window by absolute position ascending, then selected rows in index order.

// Five chunks: the window, then the selected rows in runs of 128 (a negative index is skipped).

// A chunk is an fp32 online softmax from zero state, one key at a time; chunks with keys join in order, then the sink.
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

#ifndef TF_CTL
#define TF_CTL 0
#endif

#define TF_ATTN_D 512u
#define TF_ATTN_WIN 128u
#define TF_ATTN_SEL 512u
#define TF_ATTN_RUN 128u
#define TF_ATTN_NCH 5u
#define TF_ATTN_HS 1u
#define TF_ATTN_KU 2u
#define TF_ATTN_RR 2u
#define TF_ATTN_HG 4u
#define TF_ATTN_PH 2u
#define TF_ATTN_NEG (-1e30f)

struct TfAttnArgs {
  uint rows, heads;
  float scale;
  uint pad;
};

// A row's record (ints): position, window row base, window base position (-1: ring of 128), cache row base, count.

// `rope` is added to the position for the RoPE row alone (a draft row's window holds one key at position 0).
struct TfAttnMeta {
  int pos, wofs, wbase, cofs, ncomp, rope, p1, p2;
};

// One lane's 16 dims of a key: 32 bytes of bf16.
struct TfKey {
  uint4 a, b;
};

struct TfQ {
  float v[TF_ATTN_HS][16];
};

// A chunk's softmax state of HS heads: running max, sum, weighted sum, and how many keys it has met.
template <uint HS>
struct TfAccN {
  float m[HS];
  float l[HS];
  float acc[HS][16];
  uint n;
};
typedef TfAccN<TF_ATTN_HS> TfAcc;

// The two bf16 halves of a word widened through the bfloat type (exact: a bf16 value is an fp32 value).
inline float tf_attn_lo(uint w) { return float(as_type<bfloat2>(w).x); }
inline float tf_attn_hi(uint w) { return float(as_type<bfloat2>(w).y); }

inline void tf_attn_x16(TfKey k, thread float* x) {
  for (uint j = 0; j < 4; ++j) {
    x[2 * j] = tf_attn_lo(k.a[j]);
    x[2 * j + 1] = tf_attn_hi(k.a[j]);
    x[8 + 2 * j] = tf_attn_lo(k.b[j]);
    x[8 + 2 * j + 1] = tf_attn_hi(k.b[j]);
  }
}

template <uint HS>
inline void tf_attn_zero(thread TfAccN<HS>& s) {
  for (uint hh = 0; hh < HS; ++hh) {
    s.m[hh] = TF_ATTN_NEG;
    s.l[hh] = 0.0f;
    for (uint i = 0; i < 16; ++i) s.acc[hh][i] = 0.0f;
  }
  s.n = 0;
}

// The lane's 16 q dims of each head.
inline void tf_attn_loadq(thread TfQ& q, const device uint4* Q, uint r, uint h0, uint heads, uint lane) {
  for (uint hh = 0; hh < TF_ATTN_HS; ++hh) {
    const ulong at = (ulong(r) * heads + h0 + hh) * (TF_ATTN_D / 8) + 2 * lane;
    tf_attn_x16(TfKey{Q[at], Q[at + 1]}, q.v[hh]);
  }
}

inline float tf_attn_step(float acc, float q, float k) {
  const float r = fma(q, k, acc);
  return TF_CTL == 3 ? float(half(r)) : r;
}

// Online softmax, one key: the max moves only upward, and then l and acc are rescaled by exp(old - new).
inline void tf_attn_update(thread TfAcc& s, uint hh, float sc, thread const float* x) {
  if (TF_CTL == 1 && sc != sc) return;
  float m = s.m[hh];
  if (sc > m) {
    const float a = precise::exp(m - sc);
    s.l[hh] = s.l[hh] * a;
    for (uint i = 0; i < 16; ++i) s.acc[hh][i] = s.acc[hh][i] * a;
    s.m[hh] = sc;
    m = sc;
  }
  const float p = precise::exp(sc - m);
  s.l[hh] = s.l[hh] + p;
  for (uint i = 0; i < 16; ++i) s.acc[hh][i] = fma(p, x[i], s.acc[hh][i]);
}

// One lane's partial dot of a key with q: its 16 FMAs in dim order.
inline float tf_attn_dot(thread const float* q, TfKey k) {
  float x[16];
  tf_attn_x16(k, x);
  float v = 0.0f;
  for (uint i = 0; i < 16; ++i) v = tf_attn_step(v, q[i], x[i]);
  return v;
}

// The two lane sums of two keys added across the simdgroup in the adjacent-pair order; lane l ends holding key l & 1.
inline float tf_attn_reduce2(float v0, float v1, uint lane) {
  const bool b0 = (lane & 1u) != 0;
  float w = (b0 ? v1 : v0) + simd_shuffle_xor(b0 ? v0 : v1, 1);
  for (uint m = 2; m < 32; m *= 2) w += simd_shuffle_xor(w, m);
  return w;
}

// Two keys: the scores in the fixed lane order, then softmax key by key; a block that never raises the max shares exps.
inline void tf_attn_batch(thread TfAcc& s, thread const TfQ& q, thread const TfKey* k, uint valid, float scale,
                          uint lane) {
  const float w = tf_attn_reduce2(tf_attn_dot(q.v[0], k[0]), tf_attn_dot(q.v[0], k[1]), lane) * scale;
  const bool mine = ((valid >> (lane & 1u)) & 1u) != 0;
  if (!simd_any(mine && w > s.m[0])) {
    const float p = precise::exp(w - s.m[0]);
    for (uint u = 0; u < TF_ATTN_KU; ++u)
      if ((valid >> u) & 1u) {
        float x[16];
        tf_attn_x16(k[u], x);
        const float pu = simd_broadcast(p, u);
        s.l[0] = s.l[0] + pu;
        for (uint i = 0; i < 16; ++i) s.acc[0][i] = fma(pu, x[i], s.acc[0][i]);
        s.n += 1;
      }
    return;
  }
  for (uint u = 0; u < TF_ATTN_KU; ++u)
    if ((valid >> u) & 1u) {
      float x[16];
      tf_attn_x16(k[u], x);
      tf_attn_update(s, 0, simd_broadcast(w, u), x);
      s.n += 1;
    }
}

inline uint tf_attn_window_row(thread const TfAttnMeta& m, int t) {
  return uint(m.wofs + (m.wbase < 0 ? (t & int(TF_ATTN_WIN - 1)) : t - m.wbase));
}

// The window keys at positions t .. t + KU - 1 (those past the row's own position are absent).
inline uint tf_attn_load_window(thread TfKey* k, const device uint4* W, thread const TfAttnMeta& m, int lo, int t,
                                uint lane) {
  uint valid = 0;
  for (uint u = 0; u < TF_ATTN_KU; ++u) {
    const bool ok = t + int(u) <= m.pos;
    const ulong at = ulong(tf_attn_window_row(m, ok ? t + int(u) : lo)) * (TF_ATTN_D / 8) + 2 * lane;
    k[u] = TfKey{W[at], W[at + 1]};
    valid |= (ok ? 1u : 0u) << u;
  }
  return valid;
}

// The selected rows i .. i + KU - 1 of a run ending at `end`: their key registers, and a bit for each that exists.
template <typename IP>
inline uint tf_attn_load_selected(thread TfKey* k, const device uint4* C, IP I,
                                  thread const TfAttnMeta& m, int i, int end, uint lane) {
  uint valid = 0;
  for (uint u = 0; u < TF_ATTN_KU; ++u) {
    const int j = i + int(u);
    const int idx = j < end ? I[j] : -1;
    const bool ok = idx >= 0 && !(TF_CTL == 2 && j == m.ncomp - 1);
    const ulong at = ulong(ok ? m.cofs + idx : m.cofs) * (TF_ATTN_D / 8) + 2 * lane;
    k[u] = TfKey{C[at], C[at + 1]};
    valid |= (ok ? 1u : 0u) << u;
  }
  return valid;
}

// Selected run `run` (0..3) into a zeroed state; PF loads the next step's keys before this step's math.

// `I` is the row's index list, staged in threadgroup memory.
template <bool PF = false, typename IP = const device int*>
inline void tf_attn_selected(thread TfAcc& s, thread const TfQ& q, const device uint4* C, IP I,
                             thread const TfAttnMeta& m, uint run, float scale, uint lane) {
  const int end = min(m.ncomp, int((run + 1) * TF_ATTN_RUN));
  if (PF) {
    int i = int(run * TF_ATTN_RUN);
    if (i >= end) return;
    TfKey k[TF_ATTN_KU];
    uint valid = tf_attn_load_selected(k, C, I, m, i, end, lane);
    for (; i < end; i += int(TF_ATTN_KU)) {
      TfKey kn[TF_ATTN_KU];
      const uint vn = i + int(TF_ATTN_KU) < end ? tf_attn_load_selected(kn, C, I, m, i + int(TF_ATTN_KU), end, lane) : 0u;
      tf_attn_batch(s, q, k, valid, scale, lane);
      for (uint u = 0; u < TF_ATTN_KU; ++u) k[u] = kn[u];
      valid = vn;
    }
    return;
  }
  for (int i = int(run * TF_ATTN_RUN); i < end; i += int(TF_ATTN_KU)) {
    TfKey k[TF_ATTN_KU];
    const uint valid = tf_attn_load_selected(k, C, I, m, i, end, lane);
    tf_attn_batch(s, q, k, valid, scale, lane);
  }
}

// The window chunk of a decode row; PF loads the next step's keys before this step's math.
template <bool PF = false>
inline void tf_attn_window(thread TfAcc& s, thread const TfQ& q, const device uint4* W, thread const TfAttnMeta& m,
                           float scale, uint lane) {
  const int lo = max(m.pos - int(TF_ATTN_WIN) + 1, 0);
  if (PF) {
    TfKey k[TF_ATTN_KU];
    uint valid = tf_attn_load_window(k, W, m, lo, lo, lane);
    for (int t = lo; t <= m.pos; t += int(TF_ATTN_KU)) {
      TfKey kn[TF_ATTN_KU];
      const int tn = t + int(TF_ATTN_KU);
      const uint vn = tn <= m.pos ? tf_attn_load_window(kn, W, m, lo, tn, lane) : 0u;
      tf_attn_batch(s, q, k, valid, scale, lane);
      for (uint u = 0; u < TF_ATTN_KU; ++u) k[u] = kn[u];
      valid = vn;
    }
    return;
  }
  for (int t = lo; t <= m.pos; t += int(TF_ATTN_KU)) {
    TfKey k[TF_ATTN_KU];
    const uint valid = tf_attn_load_window(k, W, m, lo, t, lane);
    tf_attn_batch(s, q, k, valid, scale, lane);
  }
}

// A chunk's (max, sum, weighted sum) joined to the running result of head hh: both rescaled to the larger max.
template <uint HS>
inline void tf_attn_join(thread TfAccN<HS>& t, uint hh, float mc, float lc, thread const float* ac) {
  const float nm = mc > t.m[hh] ? mc : t.m[hh];
  const float a = precise::exp(t.m[hh] - nm);
  const float b = precise::exp(mc - nm);
  const float l1 = t.l[hh] * a;
  const float l2 = lc * b;
  t.l[hh] = l1 + l2;
  for (uint i = 0; i < 16; ++i) {
    const float x1 = t.acc[hh][i] * a;
    const float x2 = ac[i] * b;
    t.acc[hh][i] = x1 + x2;
  }
  t.m[hh] = nm;
}

// Sink, normalisation, the inverse RoPE of the last 64 dims and the store of a head's row.
template <typename T, uint HS>
inline void tf_attn_store(thread TfAccN<HS>& s, uint hh, float sink, const device float* cs, device T* out, uint lane) {
  const float m = s.m[hh];
  const float top = sink > m ? sink : m;
  const float af = precise::exp(m - top);
  const float e = precise::exp(sink - top);
  const float den = fma(s.l[hh], af, e);
  float x[16];
  for (uint i = 0; i < 16; ++i) x[i] = (s.acc[hh][i] * af) / den;
  if (lane >= 28) {
    for (uint i = 0; i < 16; i += 2) {
      const uint pr = 8 * (lane - 28) + i / 2;
      const float c = cs[pr], sn = cs[32 + pr];
      const float ne = fma(x[i], c, x[i + 1] * sn);
      const float no = fma(x[i + 1], c, -(x[i] * sn));
      x[i] = ne;
      x[i + 1] = no;
    }
  }
  for (uint i = 0; i < 16; ++i) out[16 * lane + i] = T(x[i]);
}

#define TF_ATTN_ARGS                                                                                              \
  const device uint4* Q [[buffer(0)]], const device uint4* W [[buffer(1)]], const device uint4* C [[buffer(2)]], \
      const device int* I [[buffer(3)]], const device TfAttnMeta* M [[buffer(4)]],                               \
      const device float* SK [[buffer(5)]], const device float* CS [[buffer(6)]], device T* O [[buffer(7)]],     \
      constant TfAttnArgs& a [[buffer(8)]]

// Decode: a threadgroup is one row, HS heads and a simdgroup for each of the five chunks; simdgroup 0 joins them.

// A decode threadgroup's shared memory: chunks 1..4 states (chunk 0 stays in sg 0 registers!), counts, and staged indices.
template <uint NCH, uint HS>
struct TfAttnDecSharedN {
  float tacc[NCH - 1][HS][TF_ATTN_D];
  float tml[NCH - 1][HS][2];
  uint tn[NCH - 1];
  int tidx[(NCH - 1) * TF_ATTN_RUN];
};
typedef TfAttnDecSharedN<TF_ATTN_NCH, TF_ATTN_HS> TfAttnDecShared;

template <uint HS>
struct TfQN {
  float v[HS][16];
};

template <uint HS>
inline void tf_attn_loadq_n(thread TfQN<HS>& q, const device uint4* Q, uint r, uint h0, uint heads, uint lane) {
  for (uint hh = 0; hh < HS; ++hh) {
    const ulong at = (ulong(r) * heads + h0 + hh) * (TF_ATTN_D / 8) + 2 * lane;
    tf_attn_x16(TfKey{Q[at], Q[at + 1]}, q.v[hh]);
  }
}

template <uint HS>
inline void tf_attn_update_n(thread TfAccN<HS>& s, uint hh, float sc, thread const float* x) {
  if (TF_CTL == 1 && sc != sc) return;
  float m = s.m[hh];
  if (sc > m) {
    const float a = precise::exp(m - sc);
    s.l[hh] = s.l[hh] * a;
    for (uint i = 0; i < 16; ++i) s.acc[hh][i] = s.acc[hh][i] * a;
    s.m[hh] = sc;
    m = sc;
  }
  const float p = precise::exp(sc - m);
  s.l[hh] = s.l[hh] + p;
  for (uint i = 0; i < 16; ++i) s.acc[hh][i] = fma(p, x[i], s.acc[hh][i]);
}

// R55.1: 0-ULP multi-head (HS heads/SG) key-sharing batch: ZERO x[2][16] spill!
// Decodes one TfKey at a time into x[16], sharing the decoded bf16->fp32 values across all HS heads!
template <uint HS>
inline void tf_attn_batch_n(thread TfAccN<HS>& s, thread const TfQN<HS>& q, thread const TfKey* k, uint valid, float scale,
                            uint lane) {
  if (HS == 1u) {
    const float w = tf_attn_reduce2(tf_attn_dot(q.v[0], k[0]), tf_attn_dot(q.v[0], k[1]), lane) * scale;
    const bool mine = ((valid >> (lane & 1u)) & 1u) != 0;
    if (!simd_any(mine && w > s.m[0])) {
      const float p = precise::exp(w - s.m[0]);
      for (uint u = 0; u < TF_ATTN_KU; ++u)
        if ((valid >> u) & 1u) {
          float x[16];
          tf_attn_x16(k[u], x);
          const float pu = simd_broadcast(p, u);
          s.l[0] = s.l[0] + pu;
          for (uint i = 0; i < 16; ++i) s.acc[0][i] = fma(pu, x[i], s.acc[0][i]);
          s.n += 1;
        }
      return;
    }
    for (uint u = 0; u < TF_ATTN_KU; ++u)
      if ((valid >> u) & 1u) {
        float x[16];
        tf_attn_x16(k[u], x);
        tf_attn_update_n(s, 0, simd_broadcast(w, u), x);
        s.n += 1;
      }
    return;
  }
  float v0[HS], v1[HS];
  {
    float x[16];
    tf_attn_x16(k[0], x);
    for (uint hh = 0; hh < HS; ++hh) {
      float v = 0.0f;
      for (uint i = 0; i < 16; ++i) v = tf_attn_step(v, q.v[hh][i], x[i]);
      v0[hh] = v;
    }
  }
  {
    float x[16];
    tf_attn_x16(k[1], x);
    for (uint hh = 0; hh < HS; ++hh) {
      float v = 0.0f;
      for (uint i = 0; i < 16; ++i) v = tf_attn_step(v, q.v[hh][i], x[i]);
      v1[hh] = v;
    }
  }
  float w[HS], p_fast[HS];
  bool fast[HS];
  const bool mine = ((valid >> (lane & 1u)) & 1u) != 0;
  for (uint hh = 0; hh < HS; ++hh) {
    w[hh] = tf_attn_reduce2(v0[hh], v1[hh], lane) * scale;
    fast[hh] = !simd_any(mine && w[hh] > s.m[hh]);
    p_fast[hh] = fast[hh] ? precise::exp(w[hh] - s.m[hh]) : 0.0f;
  }
  for (uint u = 0; u < TF_ATTN_KU; ++u)
    if ((valid >> u) & 1u) {
      float x[16];
      tf_attn_x16(k[u], x);
      for (uint hh = 0; hh < HS; ++hh) {
        if (fast[hh]) {
          const float pu = simd_broadcast(p_fast[hh], u);
          s.l[hh] = s.l[hh] + pu;
          for (uint i = 0; i < 16; ++i) s.acc[hh][i] = fma(pu, x[i], s.acc[hh][i]);
        } else {
          tf_attn_update_n(s, hh, simd_broadcast(w[hh], u), x);
        }
      }
      s.n += 1;
    }
}

template <uint HS, bool PF = false, typename IP = const device int*>
inline void tf_attn_selected_n(thread TfAccN<HS>& s, thread const TfQN<HS>& q, const device uint4* C, IP I,
                               thread const TfAttnMeta& m, uint run, float scale, uint lane) {
  const int end = min(m.ncomp, int((run + 1) * TF_ATTN_RUN));
  if (PF) {
    int i = int(run * TF_ATTN_RUN);
    if (i >= end) return;
    TfKey k[TF_ATTN_KU];
    uint valid = tf_attn_load_selected(k, C, I, m, i, end, lane);
    for (; i < end; i += int(TF_ATTN_KU)) {
      TfKey kn[TF_ATTN_KU];
      const uint vn = i + int(TF_ATTN_KU) < end ? tf_attn_load_selected(kn, C, I, m, i + int(TF_ATTN_KU), end, lane) : 0u;
      tf_attn_batch_n<HS>(s, q, k, valid, scale, lane);
      for (uint u = 0; u < TF_ATTN_KU; ++u) k[u] = kn[u];
      valid = vn;
    }
    return;
  }
  for (int i = int(run * TF_ATTN_RUN); i < end; i += int(TF_ATTN_KU)) {
    TfKey k[TF_ATTN_KU];
    const uint valid = tf_attn_load_selected(k, C, I, m, i, end, lane);
    tf_attn_batch_n<HS>(s, q, k, valid, scale, lane);
  }
}

template <uint HS, bool PF = false>
inline void tf_attn_window_n(thread TfAccN<HS>& s, thread const TfQN<HS>& q, const device uint4* W, thread const TfAttnMeta& m,
                             float scale, uint lane) {
  const int lo = max(m.pos - int(TF_ATTN_WIN) + 1, 0);
  if (PF) {
    TfKey k[TF_ATTN_KU];
    uint valid = tf_attn_load_window(k, W, m, lo, lo, lane);
    for (int t = lo; t <= m.pos; t += int(TF_ATTN_KU)) {
      TfKey kn[TF_ATTN_KU];
      const int tn = t + int(TF_ATTN_KU);
      const uint vn = tn <= m.pos ? tf_attn_load_window(kn, W, m, lo, tn, lane) : 0u;
      tf_attn_batch_n<HS>(s, q, k, valid, scale, lane);
      for (uint u = 0; u < TF_ATTN_KU; ++u) k[u] = kn[u];
      valid = vn;
    }
    return;
  }
  for (int t = lo; t <= m.pos; t += int(TF_ATTN_KU)) {
    TfKey k[TF_ATTN_KU];
    const uint valid = tf_attn_load_window(k, W, m, lo, t, lane);
    tf_attn_batch_n<HS>(s, q, k, valid, scale, lane);
  }
}

// A selected run's simdgroup first copies its 128 indices to threadgroup memory, so no key load waits on an index load.
// R55.1: sg == 0 skips wasted tacc/tml/tn TG writes (-2 KiB SRAM); idle sg >= 1 early-out before tidx/Q loads!
template <typename T, bool PF, uint NCH = TF_ATTN_NCH, uint HS = TF_ATTN_HS>
inline void tf_attn_dec_row(const device uint4* Q, const device uint4* W, const device uint4* C, const device int* I,
                            const device TfAttnMeta* M, const device float* SK, const device float* CS, device T* O,
                            constant TfAttnArgs& a, uint2 tg, uint sg, uint lane,
                            threadgroup TfAttnDecSharedN<NCH, HS>& sh) {
  threadgroup auto& tacc = sh.tacc;
  threadgroup auto& tml = sh.tml;
  threadgroup auto& tn = sh.tn;
  threadgroup auto& tidx = sh.tidx;
  const uint r = tg.x, h0 = tg.y * HS;
  if (r >= a.rows || h0 >= a.heads) return;
  const TfAttnMeta m = M[r];
  if (sg != 0 && int((sg - 1) * TF_ATTN_RUN) >= m.ncomp) {
    if (lane == 0) tn[sg - 1] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return;
  }
  if (sg != 0)
    for (uint u = 0; u < TF_ATTN_RUN / 32; ++u) {
      const uint j = (sg - 1) * TF_ATTN_RUN + 32 * u + lane;
      tidx[j] = I[ulong(r) * TF_ATTN_SEL + j];
    }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  TfQN<HS> q;
  tf_attn_loadq_n<HS>(q, Q, r, h0, a.heads, lane);
  TfAccN<HS> s;
  tf_attn_zero(s);
  if (sg == 0) tf_attn_window_n<HS, PF>(s, q, W, m, a.scale, lane);
  else tf_attn_selected_n<HS, PF>(s, q, C, (const threadgroup int*)tidx, m, sg - 1, a.scale, lane);
  if (sg != 0) {
    const uint c = sg - 1;
    for (uint hh = 0; hh < HS; ++hh)
      for (uint i = 0; i < 16; ++i) tacc[c][hh][16 * lane + i] = s.acc[hh][i];
    if (lane < 2 * HS) tml[c][lane / 2][lane % 2] = (lane % 2) ? s.l[lane / 2] : s.m[lane / 2];
    if (lane == 0) tn[c] = s.n;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) return;
  for (uint c = 0; c < NCH - 1; ++c) {
    if (tn[c] == 0) continue;
    for (uint hh = 0; hh < HS; ++hh) {
      float ac[16];
      for (uint i = 0; i < 16; ++i) ac[i] = tacc[c][hh][16 * lane + i];
      tf_attn_join(s, hh, tml[c][hh][0], tml[c][hh][1], ac);
    }
  }
  for (uint hh = 0; hh < HS; ++hh)
    tf_attn_store(s, hh, SK[h0 + hh], CS + ulong(m.pos + m.rope) * 64, O + (ulong(r) * a.heads + h0 + hh) * TF_ATTN_D,
                  lane);
  if (TF_CTL == 4 && r == 0 && h0 == 0 && lane == 0) O[ulong(a.rows) * a.heads * TF_ATTN_D] = T(1.0f);
}

template <typename T, bool PF>
[[kernel, max_total_threads_per_threadgroup(32 * TF_ATTN_NCH)]] void tf_dsv41_attn_dec(
    TF_ATTN_ARGS, uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup TfAttnDecShared sh;
  tf_attn_dec_row<T, PF>(Q, W, C, I, M, SK, CS, O, a, tg, sg, lane, sh);
}

// Decode rows of several slots in one launch, each over its slot's window and compressed rows; control 6: slot 0's.
template <typename T, bool PF>
[[kernel, max_total_threads_per_threadgroup(32 * TF_ATTN_NCH)]] void tf_dsv41_attn_dec_segs(
    const device uint4* Q [[buffer(0)]], const device int* I [[buffer(3)]], const device TfAttnMeta* M [[buffer(4)]],
    const device float* SK [[buffer(5)]], const device float* CS [[buffer(6)]], device T* O [[buffer(7)]],
    constant TfAttnArgs& a [[buffer(8)]], const device TfDsv41Seg* SG [[buffer(9)]],
    const device int* RS [[buffer(10)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup TfAttnDecShared sh;
  const TfDsv41Seg s = SG[(TF_CTL == 6 || tg.x >= a.rows) ? 0 : RS[tg.x]];
  tf_attn_dec_row<T, PF>(Q, (const device uint4*)s.window, (const device uint4*)s.comp, I, M, SK, CS, O, a, tg, sg, lane,
                         sh);
}

// Prompt: a threadgroup is RR consecutive rows by HG pairs of heads; a simdgroup is one row and PH heads.

// A simdgroup's heads share each key's loads; keys come from device memory, a run's indices four at a time.

// One key for PH heads, lane l holding head l % PH's score: a head whose max rose is rescaled, then each head adds it.

// The steps and their order are tf_attn_update's, so each head's sums carry the decode kernel's bits.
inline void tf_attn_pkey(thread TfAccN<TF_ATTN_PH>& s, thread const float (*q)[16], TfKey k, float scale, uint lane) {
  float x[16], v[TF_ATTN_PH];
  tf_attn_x16(k, x);
  for (uint hh = 0; hh < TF_ATTN_PH; ++hh) {
    v[hh] = 0.0f;
    for (uint i = 0; i < 16; ++i) v[hh] = tf_attn_step(v[hh], q[hh][i], x[i]);
  }
  const float w = tf_attn_reduce2(v[0], v[1], lane) * scale;
  if (TF_CTL == 1 && simd_any(w != w)) return;
  const uint mine = lane % TF_ATTN_PH;
  float mm = s.m[0];
  for (uint hh = 1; hh < TF_ATTN_PH; ++hh) mm = mine == hh ? s.m[hh] : mm;
  const bool rise = w > mm;
  if (simd_any(rise)) {
    const float a = precise::exp(mm - w);
    for (uint hh = 0; hh < TF_ATTN_PH; ++hh)
      if (simd_broadcast(rise ? 1u : 0u, hh) != 0) {
        const float ah = simd_broadcast(a, hh);
        s.l[hh] = s.l[hh] * ah;
        for (uint i = 0; i < 16; ++i) s.acc[hh][i] = s.acc[hh][i] * ah;
        s.m[hh] = simd_broadcast(w, hh);
      }
    mm = rise ? w : mm;
  }
  const float p = precise::exp(w - mm);
  for (uint hh = 0; hh < TF_ATTN_PH; ++hh) {
    const float ph = simd_broadcast(p, hh);
    s.l[hh] = s.l[hh] + ph;
    for (uint i = 0; i < 16; ++i) s.acc[hh][i] = fma(ph, x[i], s.acc[hh][i]);
  }
  s.n += 1;
}

template <typename T>
[[kernel, max_total_threads_per_threadgroup(32 * TF_ATTN_RR * TF_ATTN_HG)]] void tf_dsv41_attn_pre(
    TF_ATTN_ARGS, uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint ra = sg / TF_ATTN_HG, r = tg.x * TF_ATTN_RR + ra;
  const uint h0 = (tg.y * TF_ATTN_HG + sg % TF_ATTN_HG) * TF_ATTN_PH;
  if (r >= a.rows || h0 >= a.heads) return;
  const uint nh = min(TF_ATTN_PH, a.heads - h0);
  const TfAttnMeta m = M[r];
  const float scale = (TF_CTL == 5 && ra == 1) ? a.scale * 1.0000001f : a.scale;
  float q[TF_ATTN_PH][16];
  for (uint hh = 0; hh < TF_ATTN_PH; ++hh) {
    const ulong at = (ulong(r) * a.heads + h0 + min(hh, nh - 1)) * (TF_ATTN_D / 8) + 2 * lane;
    tf_attn_x16(TfKey{Q[at], Q[at + 1]}, q[hh]);
  }
  TfAccN<TF_ATTN_PH> s;
  tf_attn_zero(s);
  const int lo = max(m.pos - int(TF_ATTN_WIN) + 1, 0);
  const device uint4* wk = W + ulong(m.wofs + lo - m.wbase) * (TF_ATTN_D / 8) + 2 * lane;
  for (int t = lo; t <= m.pos; ++t, wk += TF_ATTN_D / 8) tf_attn_pkey(s, q, TfKey{wk[0], wk[1]}, scale, lane);
  const device int4* ix = (const device int4*)(I + ulong(r) * TF_ATTN_SEL);
  const device uint4* ck = C + ulong(m.cofs) * (TF_ATTN_D / 8) + 2 * lane;
  for (uint run = 0; run < TF_ATTN_NCH - 1; ++run) {
    if (int(run * TF_ATTN_RUN) >= m.ncomp) break;
    const int end = min(m.ncomp, int((run + 1) * TF_ATTN_RUN));
    TfAccN<TF_ATTN_PH> c;
    tf_attn_zero(c);
    for (int j = int(run * TF_ATTN_RUN); j < end; j += 4) {
      const int4 iv = ix[j / 4];
      for (uint u = 0; u < 4; ++u) {
        const int jj = j + int(u);
        if (jj >= end || iv[u] < 0 || (TF_CTL == 2 && jj == m.ncomp - 1)) continue;
        const device uint4* kp = ck + uint(iv[u]) * (TF_ATTN_D / 8);
        tf_attn_pkey(c, q, TfKey{kp[0], kp[1]}, scale, lane);
      }
    }
    if (c.n == 0) continue;
    for (uint hh = 0; hh < TF_ATTN_PH; ++hh) tf_attn_join(s, hh, c.m[hh], c.l[hh], c.acc[hh]);
  }
  for (uint hh = 0; hh < nh; ++hh)
    tf_attn_store(s, hh, SK[h0 + hh], CS + ulong(m.pos) * 64, O + (ulong(r) * a.heads + h0 + hh) * TF_ATTN_D, lane);
}

template [[host_name("tf_dsv41_attn_dec_bf16")]] [[kernel]] decltype(tf_dsv41_attn_dec<bfloat, false>) tf_dsv41_attn_dec<bfloat, false>;
template [[host_name("tf_dsv41_attn_dec_f32")]] [[kernel]] decltype(tf_dsv41_attn_dec<float, false>) tf_dsv41_attn_dec<float, false>;
template [[host_name("tf_dsv41_attn_dec_pf_bf16")]] [[kernel]] decltype(tf_dsv41_attn_dec<bfloat, true>) tf_dsv41_attn_dec<bfloat, true>;
template [[host_name("tf_dsv41_attn_dec_pf_f32")]] [[kernel]] decltype(tf_dsv41_attn_dec<float, true>) tf_dsv41_attn_dec<float, true>;
template [[host_name("tf_dsv41_attn_pre_bf16")]] [[kernel]] decltype(tf_dsv41_attn_pre<bfloat>) tf_dsv41_attn_pre<bfloat>;
template [[host_name("tf_dsv41_attn_pre_f32")]] [[kernel]] decltype(tf_dsv41_attn_pre<float>) tf_dsv41_attn_pre<float>;
template [[host_name("tf_dsv41_attn_dec_segs_bf16")]] [[kernel]] decltype(tf_dsv41_attn_dec_segs<bfloat, false>) tf_dsv41_attn_dec_segs<bfloat, false>;
template [[host_name("tf_dsv41_attn_dec_segs_pf_bf16")]] [[kernel]] decltype(tf_dsv41_attn_dec_segs<bfloat, true>) tf_dsv41_attn_dec_segs<bfloat, true>;


// R51.1: 0-ULP SWA-only decode attention (`ratio == 0`, 32/40 layers where `m.ncomp == 0` always!):
//   - 1 simdgroup (32 threads/TG), 0 B threadgroup SRAM (vs 12.3 KiB), 0 barriers, 0 tidx reads, 0 tacc writes!
//   - Calls the exact same tf_attn_loadq -> tf_attn_window<PF> -> tf_attn_store -> 0-ULP bit-identical!
template <typename T, bool PF>
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_attn_dec_swa(
    TF_ATTN_ARGS, uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  (void)C; (void)I;
  const uint r = tg.x, h0 = tg.y * TF_ATTN_HS;
  if (r >= a.rows || h0 >= a.heads) return;
  const TfAttnMeta m = M[r];
  TfQ q;
  tf_attn_loadq(q, Q, r, h0, a.heads, lane);
  TfAcc s;
  tf_attn_zero(s);
  tf_attn_window<PF>(s, q, W, m, a.scale, lane);
  for (uint hh = 0; hh < TF_ATTN_HS; ++hh)
    tf_attn_store(s, hh, SK[h0 + hh], CS + ulong(m.pos + m.rope) * 64, O + (ulong(r) * a.heads + h0 + hh) * TF_ATTN_D, lane);
}

template <typename T, bool PF>
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_attn_dec_segs_swa(
    const device uint4* Q [[buffer(0)]], const device int* I [[buffer(3)]], const device TfAttnMeta* M [[buffer(4)]],
    const device float* SK [[buffer(5)]], const device float* CS [[buffer(6)]], device T* O [[buffer(7)]],
    constant TfAttnArgs& a [[buffer(8)]], const device TfDsv41Seg* SG [[buffer(9)]],
    const device int* RS [[buffer(10)]], uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  (void)I;
  const uint r = tg.x, h0 = tg.y * TF_ATTN_HS;
  if (r >= a.rows || h0 >= a.heads) return;
  const TfDsv41Seg seg = SG[(TF_CTL == 6 || tg.x >= a.rows) ? 0 : RS[tg.x]];
  const TfAttnMeta m = M[r];
  TfQ q;
  tf_attn_loadq(q, Q, r, h0, a.heads, lane);
  TfAcc s;
  tf_attn_zero(s);
  tf_attn_window<PF>(s, q, (const device uint4*)seg.window, m, a.scale, lane);
  for (uint hh = 0; hh < TF_ATTN_HS; ++hh)
    tf_attn_store(s, hh, SK[h0 + hh], CS + ulong(m.pos + m.rope) * 64, O + (ulong(r) * a.heads + h0 + hh) * TF_ATTN_D, lane);
}

template [[host_name("tf_dsv41_attn_dec_swa_bf16")]] [[kernel]] decltype(tf_dsv41_attn_dec_swa<bfloat, false>) tf_dsv41_attn_dec_swa<bfloat, false>;
template [[host_name("tf_dsv41_attn_dec_swa_pf_bf16")]] [[kernel]] decltype(tf_dsv41_attn_dec_swa<bfloat, true>) tf_dsv41_attn_dec_swa<bfloat, true>;
template [[host_name("tf_dsv41_attn_dec_segs_swa_bf16")]] [[kernel]] decltype(tf_dsv41_attn_dec_segs_swa<bfloat, false>) tf_dsv41_attn_dec_segs_swa<bfloat, false>;
template [[host_name("tf_dsv41_attn_dec_segs_swa_pf_bf16")]] [[kernel]] decltype(tf_dsv41_attn_dec_segs_swa<bfloat, true>) tf_dsv41_attn_dec_segs_swa<bfloat, true>;


// R55.1: 0-ULP 2-SG short-context (`max_keys <= 128`, 64t, 2.56 KiB SRAM) & HS=2 key-sharing (2x less KV BW at R>=4) kernels!
template <typename T, bool PF, uint NCH, uint HS>
[[kernel, max_total_threads_per_threadgroup(32 * NCH)]] void tf_dsv41_attn_dec_cfg(
    TF_ATTN_ARGS, uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup TfAttnDecSharedN<NCH, HS> sh;
  tf_attn_dec_row<T, PF, NCH, HS>(Q, W, C, I, M, SK, CS, O, a, tg, sg, lane, sh);
}

template <typename T, bool PF, uint NCH, uint HS>
[[kernel, max_total_threads_per_threadgroup(32 * NCH)]] void tf_dsv41_attn_dec_segs_cfg(
    const device uint4* Q [[buffer(0)]], const device int* I [[buffer(3)]], const device TfAttnMeta* M [[buffer(4)]],
    const device float* SK [[buffer(5)]], const device float* CS [[buffer(6)]], device T* O [[buffer(7)]],
    constant TfAttnArgs& a [[buffer(8)]], const device TfDsv41Seg* SG [[buffer(9)]],
    const device int* RS [[buffer(10)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup TfAttnDecSharedN<NCH, HS> sh;
  const TfDsv41Seg s = SG[(TF_CTL == 6 || tg.x >= a.rows) ? 0 : RS[tg.x]];
  tf_attn_dec_row<T, PF, NCH, HS>(Q, (const device uint4*)s.window, (const device uint4*)s.comp, I, M, SK, CS, O, a, tg,
                                  sg, lane, sh);
}

template <typename T, bool PF, uint HS>
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_attn_dec_swa_cfg(
    TF_ATTN_ARGS, uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  (void)C; (void)I;
  const uint r = tg.x, h0 = tg.y * HS;
  if (r >= a.rows || h0 >= a.heads) return;
  const TfAttnMeta m = M[r];
  TfQN<HS> q;
  tf_attn_loadq_n<HS>(q, Q, r, h0, a.heads, lane);
  TfAccN<HS> s;
  tf_attn_zero(s);
  tf_attn_window_n<HS, PF>(s, q, W, m, a.scale, lane);
  for (uint hh = 0; hh < HS; ++hh)
    tf_attn_store(s, hh, SK[h0 + hh], CS + ulong(m.pos + m.rope) * 64, O + (ulong(r) * a.heads + h0 + hh) * TF_ATTN_D, lane);
}

template <typename T, bool PF, uint HS>
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_attn_dec_segs_swa_cfg(
    const device uint4* Q [[buffer(0)]], const device int* I [[buffer(3)]], const device TfAttnMeta* M [[buffer(4)]],
    const device float* SK [[buffer(5)]], const device float* CS [[buffer(6)]], device T* O [[buffer(7)]],
    constant TfAttnArgs& a [[buffer(8)]], const device TfDsv41Seg* SG [[buffer(9)]],
    const device int* RS [[buffer(10)]], uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  (void)I;
  const uint r = tg.x, h0 = tg.y * HS;
  if (r >= a.rows || h0 >= a.heads) return;
  const TfDsv41Seg seg = SG[(TF_CTL == 6 || tg.x >= a.rows) ? 0 : RS[tg.x]];
  const TfAttnMeta m = M[r];
  TfQN<HS> q;
  tf_attn_loadq_n<HS>(q, Q, r, h0, a.heads, lane);
  TfAccN<HS> s;
  tf_attn_zero(s);
  tf_attn_window_n<HS, PF>(s, q, (const device uint4*)seg.window, m, a.scale, lane);
  for (uint hh = 0; hh < HS; ++hh)
    tf_attn_store(s, hh, SK[h0 + hh], CS + ulong(m.pos + m.rope) * 64, O + (ulong(r) * a.heads + h0 + hh) * TF_ATTN_D, lane);
}

template [[host_name("tf_dsv41_attn_dec_2sg_pf_bf16")]] [[kernel]] decltype(tf_dsv41_attn_dec_cfg<bfloat, true, 2u, 1u>) tf_dsv41_attn_dec_cfg<bfloat, true, 2u, 1u>;
template [[host_name("tf_dsv41_attn_dec_segs_2sg_pf_bf16")]] [[kernel]] decltype(tf_dsv41_attn_dec_segs_cfg<bfloat, true, 2u, 1u>) tf_dsv41_attn_dec_segs_cfg<bfloat, true, 2u, 1u>;
template [[host_name("tf_dsv41_attn_dec_hs2_pf_bf16")]] [[kernel]] decltype(tf_dsv41_attn_dec_cfg<bfloat, true, 5u, 2u>) tf_dsv41_attn_dec_cfg<bfloat, true, 5u, 2u>;
template [[host_name("tf_dsv41_attn_dec_segs_hs2_pf_bf16")]] [[kernel]] decltype(tf_dsv41_attn_dec_segs_cfg<bfloat, true, 5u, 2u>) tf_dsv41_attn_dec_segs_cfg<bfloat, true, 5u, 2u>;
template [[host_name("tf_dsv41_attn_dec_2sg_hs2_pf_bf16")]] [[kernel]] decltype(tf_dsv41_attn_dec_cfg<bfloat, true, 2u, 2u>) tf_dsv41_attn_dec_cfg<bfloat, true, 2u, 2u>;
template [[host_name("tf_dsv41_attn_dec_segs_2sg_hs2_pf_bf16")]] [[kernel]] decltype(tf_dsv41_attn_dec_segs_cfg<bfloat, true, 2u, 2u>) tf_dsv41_attn_dec_segs_cfg<bfloat, true, 2u, 2u>;
template [[host_name("tf_dsv41_attn_dec_swa_hs2_pf_bf16")]] [[kernel]] decltype(tf_dsv41_attn_dec_swa_cfg<bfloat, true, 2u>) tf_dsv41_attn_dec_swa_cfg<bfloat, true, 2u>;
template [[host_name("tf_dsv41_attn_dec_segs_swa_hs2_pf_bf16")]] [[kernel]] decltype(tf_dsv41_attn_dec_segs_swa_cfg<bfloat, true, 2u>) tf_dsv41_attn_dec_segs_swa_cfg<bfloat, true, 2u>;
template [[host_name("tf_dsv41_attn_dec_swa_hs4_pf_bf16")]] [[kernel]] decltype(tf_dsv41_attn_dec_swa_cfg<bfloat, true, 4u>) tf_dsv41_attn_dec_swa_cfg<bfloat, true, 4u>;
template [[host_name("tf_dsv41_attn_dec_segs_swa_hs4_pf_bf16")]] [[kernel]] decltype(tf_dsv41_attn_dec_segs_swa_cfg<bfloat, true, 4u>) tf_dsv41_attn_dec_segs_swa_cfg<bfloat, true, 4u>;


// R59.3: 0-ULP 1-SG (`32t`, 0 B TG-SRAM, 0 barriers) compressed-KV decode attention!
// Runs exact window + chunked selected runs in registers and merges via `tf_attn_join` -> 0-ULP bit-identical to 2sg/5sg!
template <typename T, bool PF>
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_attn_dec_1sg(
    TF_ATTN_ARGS, uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint r = tg.x, h0 = tg.y * TF_ATTN_HS;
  if (r >= a.rows || h0 >= a.heads) return;
  const TfAttnMeta m = M[r];
  TfQN<TF_ATTN_HS> q;
  tf_attn_loadq_n<TF_ATTN_HS>(q, Q, r, h0, a.heads, lane);
  TfAccN<TF_ATTN_HS> s;
  tf_attn_zero(s);
  tf_attn_window_n<TF_ATTN_HS, PF>(s, q, W, m, a.scale, lane);
  if (m.ncomp > 0) {
    const device int* row_i = I + ulong(r) * TF_ATTN_SEL;
    for (uint run = 0; run < TF_ATTN_NCH - 1 && int(run * TF_ATTN_RUN) < m.ncomp; ++run) {
      TfAccN<TF_ATTN_HS> c;
      tf_attn_zero(c);
      tf_attn_selected_n<TF_ATTN_HS, PF>(c, q, C, row_i, m, run, a.scale, lane);
      if (c.n > 0) {
        for (uint hh = 0; hh < TF_ATTN_HS; ++hh) tf_attn_join(s, hh, c.m[hh], c.l[hh], c.acc[hh]);
      }
    }
  }
  for (uint hh = 0; hh < TF_ATTN_HS; ++hh)
    tf_attn_store(s, hh, SK[h0 + hh], CS + ulong(m.pos + m.rope) * 64, O + (ulong(r) * a.heads + h0 + hh) * TF_ATTN_D, lane);
}

template <typename T, bool PF>
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_attn_dec_segs_1sg(
    const device uint4* Q [[buffer(0)]], const device int* I [[buffer(3)]], const device TfAttnMeta* M [[buffer(4)]],
    const device float* SK [[buffer(5)]], const device float* CS [[buffer(6)]], device T* O [[buffer(7)]],
    constant TfAttnArgs& a [[buffer(8)]], const device TfDsv41Seg* SG [[buffer(9)]],
    const device int* RS [[buffer(10)]], uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint r = tg.x, h0 = tg.y * TF_ATTN_HS;
  if (r >= a.rows || h0 >= a.heads) return;
  const TfDsv41Seg seg = SG[(TF_CTL == 6 || tg.x >= a.rows) ? 0 : RS[tg.x]];
  const TfAttnMeta m = M[r];
  TfQN<TF_ATTN_HS> q;
  tf_attn_loadq_n<TF_ATTN_HS>(q, Q, r, h0, a.heads, lane);
  TfAccN<TF_ATTN_HS> s;
  tf_attn_zero(s);
  tf_attn_window_n<TF_ATTN_HS, PF>(s, q, (const device uint4*)seg.window, m, a.scale, lane);
  if (m.ncomp > 0) {
    const device int* row_i = I + ulong(r) * TF_ATTN_SEL;
    const device uint4* C = (const device uint4*)seg.comp;
    for (uint run = 0; run < TF_ATTN_NCH - 1 && int(run * TF_ATTN_RUN) < m.ncomp; ++run) {
      TfAccN<TF_ATTN_HS> c;
      tf_attn_zero(c);
      tf_attn_selected_n<TF_ATTN_HS, PF>(c, q, C, row_i, m, run, a.scale, lane);
      if (c.n > 0) {
        for (uint hh = 0; hh < TF_ATTN_HS; ++hh) tf_attn_join(s, hh, c.m[hh], c.l[hh], c.acc[hh]);
      }
    }
  }
  for (uint hh = 0; hh < TF_ATTN_HS; ++hh)
    tf_attn_store(s, hh, SK[h0 + hh], CS + ulong(m.pos + m.rope) * 64, O + (ulong(r) * a.heads + h0 + hh) * TF_ATTN_D, lane);
}

template [[host_name("tf_dsv41_attn_dec_1sg_pf_bf16")]] [[kernel]] decltype(tf_dsv41_attn_dec_1sg<bfloat, true>) tf_dsv41_attn_dec_1sg<bfloat, true>;
template [[host_name("tf_dsv41_attn_dec_segs_1sg_pf_bf16")]] [[kernel]] decltype(tf_dsv41_attn_dec_segs_1sg<bfloat, true>) tf_dsv41_attn_dec_segs_1sg<bfloat, true>;
