//! One layer over a prompt chunk's rows: window keys from row k, the rest from row o, as layer.zig and attn.zig do.
const std = @import("std");
const mtl = @import("metal");
const Config = @import("dsv41").config.Config;
const ctx_ = @import("ctx.zig");
const weights = @import("weights.zig");
const pipelines = @import("pipelines.zig");
const kv = @import("kv.zig");
const rope = @import("rope.zig");
const ps = @import("prompt_scratch.zig");
const pc = @import("prompt_chunk.zig");

const Ref = ctx_.Ref;
const g = pipelines.glue;
const mv_mma = pipelines.mv_mma;
const cl = @import("calls.zig");
const cp = pipelines.compress;
const attn = pipelines.attn;
const ix = pipelines.index;
const cand = pipelines.cand;
const ex = pipelines.experts;
const xm = pipelines.xmma;
const mma = pipelines.fp8_mma;
const cv = ctx_.cv;
const plus = ctx_.plus;
const whole = ctx_.whole;
const back = ps.back;

/// A chunk's shared state: row r of every buffer (scratch and streams) is position a + r, for positions [a, b).
pub const Px = struct {
    c: *const Config,
    p: *const pipelines.Pipelines,
    s: *const ps.Scratch,
    slot: *const kv.Slot,
    tables: *const rope.Tables,
    a: u32,
    b: u32,
    /// start position of the current attention/dense micro-slab (`<= s.slab` rows; equals `a` when single-slab)
    slab_a: u32 = 0,
    /// R80.3 (H7): optional Chunk handle allowing moe() to switch encoder to .concurrent for routed || shared overlap
    ch: ?*pc.Chunk = null,
    /// routed experts on the decode row kernels, expert_rows a launch (the reference for the grouped kernels)
    expert_loop: bool = false,
    /// a timing harness's cut: encode stops with `error.Stopped` once this stage is encoded
    stop: Stage = .none,

    /// Position `pos`'s row of a pass-wide buffer of `bytes` a row.
    pub fn at(x: *const Px, r: Ref, pos: u32, bytes: usize) Ref {
        return plus(r, @as(usize, pos - x.a) * bytes);
    }

    /// Position `pos`'s row of a slab-local attention/dense buffer (`<= s.slab` rows).
    pub fn atSlab(x: *const Px, r: Ref, pos: u32, bytes: usize) Ref {
        return plus(r, @as(usize, pos - x.slab_a) * bytes);
    }

    /// Position `pos`'s record in the run starting at int `base` (a ratio's run: base + (ratio - 1) * rows).
    pub fn rec(x: *const Px, base: usize, pos: u32) Ref {
        return x.s.metaAt(base + pos - x.a);
    }

    pub fn byRatio(x: *const Px, base: usize, ratio: u32, pos: u32) Ref {
        return x.rec(base + (ratio - 1) * x.s.rows, pos);
    }

    pub fn table(x: *const Px, layer: u32) Ref {
        return .{ .buf = x.tables.of(if (x.c.compressRatio(layer) > 0) .compressed else .window) };
    }

    /// Partition an unused 2-byte/elem scratch buffer (`R * cols * 2`) into `int8` payload + aligned `f32` per-32 scales.
    fn a8Parts(buf: Ref, max_rows: u32, cols: u32, row_off: u32) struct { q: Ref, s: Ref } {
        const q_bytes = std.mem.alignForward(usize, @as(usize, max_rows) * cols, 256);
        return .{
            .q = plus(buf, @as(usize, row_off) * cols),
            .s = plus(buf, q_bytes + @as(usize, row_off) * (cols / 32) * 4),
        };
    }

    /// A dense FP8 projection by the prompt MMA tiles (or M5 NAX `metal_fp8_e4m3_format` when SIOQ active).
    fn proj(x: *const Px, e: mtl.ComputeEncoder, in: Ref, w: weights.Fp8, out: Ref, rows: u32) !void {
        if (x.p.sioq) |*nx| {
            if (nx.has_nax) {
                pipelines.sioq.encodeL0Fp8Blk32Prompt(nx, e, in, w.w, w.s, out, w.k, w.n, rows, false, .{});
                return;
            }
        }
        try mma.encode(&x.p.mma, e, cv(mma.Ref, in), cv(mma.Ref, w.w), cv(mma.Ref, w.s), cv(mma.Ref, out), .{ .k = w.k, .n = w.n, .rows = rows, .out = .bf16 });
    }

    /// A bf16-weight prompt matvec: M5 NAX spatial `bfloat x device bfloat` when SIOQ active, else MMA / glue.mv.
    fn mv(x: *const Px, e: mtl.ComputeEncoder, in: Ref, w: Ref, out: Ref, rows: u32, k: u32, n: u32, f32_out: bool) !void {
        if (rows == 0) return;
        if (x.p.sioq) |*nx| {
            if (nx.has_nax and rows >= 256 and k % 32 == 0 and n % 32 == 0) {
                pipelines.sioq.encodeL0Bf16Prompt(nx, e, in, w, out, k, n, rows, f32_out);
                return;
            }
        }
        if (rows >= 16 and k >= 32) {
            return mv_mma.encode(&x.p.mv_mma, e, cv(mv_mma.Ref, in), cv(mv_mma.Ref, w), cv(mv_mma.Ref, out), .{ .k = k, .n = n, .rows = rows, .out = if (f32_out) .f32 else .bf16 });
        }
        return g.mv(&x.p.glue, e, in, w, out, rows, k, n, f32_out);
    }
};

/// The points a timing harness may cut a layer at; each is the end of the stage it names.
pub const Stage = enum { none, attn_in, kv, q, ix_proj, ix_score, ix_select, core, out, ffn_in, route, xe_plan, xe_up, xe_down, experts, shared };

fn cut(x: *const Px, st: Stage) !void {
    if (x.stop == st) return error.Stopped;
}

/// A layer's streams, row r at position a + r: x [4][hidden] bf16 and pre [4] fp32 in, and the same out.
pub const Io = struct { x: Ref, pre: Ref, x_out: Ref, pre_out: Ref };

/// Window keys of positions [k, b), everything else for [o, b) (k <= o); `compress`: the KV source's compressor too.
pub const Rows = struct {
    k: u32,
    o: u32,
    compress: bool = true,
    /// R80.1 (D3 mega_mhc): next non-Engram layer to fuse combpost + next hc_mix + slab-0 prenorm into.
    next_layer: ?*const weights.Layer = null,
    /// R80.1: true if previous layer's fused combpost already wrote `s.mix_a` (all rows) and slab-0 `s.hn`.
    pre_fused: bool = false,
};

fn hc(c: *const Config) cl.Hc {
    return .{ .dim = c.hc_mult * c.hidden, .iters = c.hc_sinkhorn_iters, .eps = c.eps, .hc_eps = c.hc_eps, .alpha = c.hc_post_alpha };
}

/// The attention input of rows [from, b): the layer's mixes, hc pre and the norm into slab-local hn (and optionally fused A8 hq).
fn attnInput(x: *const Px, e: mtl.ComputeEncoder, w: *const weights.Layer, io: Io, from: u32, write_a8: bool, pre_mix_done: bool, pre_hn_done: bool) void {
    if (pre_hn_done and !write_a8) return;
    const c = x.c;
    const s = x.s;
    const H = c.hidden;
    const n = x.b - from;
    const mix = [3]Ref{ x.at(s.mix_a[0], from, 16), x.at(s.mix_a[1], from, 16), x.at(s.mix_a[2], from, 64) };
    if (!pre_mix_done) {
        if (x.p.sioq) |*nx| {
            if (nx.use_fused_hc_norm and !write_a8 and n >= 512 and c.hc_mult == 4 and H % 64 == 0) {
                pipelines.sioq.encodeL0Dsv41FusedHcMixPrenorm(
                    nx,
                    e,
                    x.at(io.x, from, 8 * H),
                    w.hc_attn,
                    x.at(io.pre, from, 16),
                    w.attn_norm,
                    mix,
                    x.atSlab(s.hn, from, 2 * H),
                    n,
                    H,
                    c.hc_sinkhorn_iters,
                    c.eps,
                    c.hc_eps,
                    c.hc_post_alpha,
                );
                return;
            }
        }
        if (x.p.sioq != null) {
            cl.hcmixTiled(x.p, e, x.at(io.x, from, 8 * H), w.hc_attn, mix, n, hc(c));
        } else {
            cl.hcmix(x.p, e, x.at(io.x, from, 8 * H), w.hc_attn, mix, n, hc(c));
        }
    }
    if (x.p.sioq != null and H >= 256 and H <= pipelines.fold.max_dim and H % 32 == 0) {
        const o_fold = pipelines.fold;
        const hn_ref = cv(o_fold.Ref, x.atSlab(s.hn, from, 2 * H));
        if (write_a8) {
            const hq_k = Px.a8Parts(s.hq, s.slab, H, from - x.slab_a);
            o_fold.prenormNoHA8(&x.p.fold, e, cv(o_fold.Ref, x.at(io.x, from, 8 * H)), cv(o_fold.Ref, x.at(io.pre, from, 16)), cv(o_fold.Ref, w.attn_norm), hn_ref, cv(o_fold.Ref, hq_k.q), cv(o_fold.Ref, hq_k.s), n, H, c.eps) catch unreachable;
        } else {
            o_fold.prenormNoH(&x.p.fold, e, cv(o_fold.Ref, x.at(io.x, from, 8 * H)), cv(o_fold.Ref, x.at(io.pre, from, 16)), cv(o_fold.Ref, w.attn_norm), hn_ref, hn_ref, hn_ref, n, H, c.eps) catch unreachable;
        }
    } else {
        cl.hcpre(x.p, e, x.at(io.x, from, 8 * H), x.at(io.pre, from, 16), x.atSlab(s.h, from, 2 * H), n, H);
        g.rmsnorm(&x.p.glue, e, x.atSlab(s.h, from, 2 * H), w.attn_norm, x.atSlab(s.hn, from, 2 * H), n, H, c.eps);
    }
}

/// FFN input bridge for rows [o, b): slab-local `aout` + pass-wide `mix_a`/`io.x` -> pass-wide `x1`, `hn2` (and optionally fused A8 `hq2`), `io.pre_out`, `mix_f`.
fn ffnInput(x: *const Px, e: mtl.ComputeEncoder, w: *const weights.Layer, io: Io, o: u32, a8_row_off: ?u32) !void {
    const c = x.c;
    const s = x.s;
    const gp = &x.p.glue;
    const H = c.hidden;
    const n = x.b - o;
    if (n == 0) return;
    const mix = [3]Ref{ x.at(io.pre_out, o, 16), x.at(s.mix_f[1], o, 16), x.at(s.mix_f[2], o, 64) };
    if (x.p.sioq) |*nx| {
        if (nx.use_fused_hc_norm and a8_row_off == null and n >= 512 and c.hc_mult == 4 and H % 64 == 0) {
            pipelines.sioq.encodeL0Dsv41FusedHcMixPostnorm(
                nx,
                e,
                x.at(io.x, o, 8 * H),
                w.hc_ffn,
                x.at(s.mix_a[0], o, 16),
                w.ffn_norm,
                mix,
                x.at(s.hn2, o, 2 * H),
                x.atSlab(s.aout, o, 2 * H),
                x.at(s.mix_a[1], o, 16),
                x.at(s.mix_a[2], o, 64),
                x.at(s.x1, o, 8 * H),
                n,
                H,
                c.hc_sinkhorn_iters,
                c.eps,
                c.hc_eps,
                c.hc_post_alpha,
            );
            return;
        }
    }
    if (x.p.sioq != null and H >= 256 and H <= pipelines.fold.max_dim and H % 32 == 0) {
        const o_fold = pipelines.fold;
        const post: o_fold.Post = .{
            .branch = cv(o_fold.Ref, x.atSlab(s.aout, o, 2 * H)),
            .post = cv(o_fold.Ref, x.at(s.mix_a[1], o, 16)),
            .comb = cv(o_fold.Ref, x.at(s.mix_a[2], o, 64)),
            .x1 = cv(o_fold.Ref, x.at(s.x1, o, 8 * H)),
        };
        const hn2_ref = cv(o_fold.Ref, x.at(s.hn2, o, 2 * H));
        if (a8_row_off) |row_off| {
            const hq2_a8 = Px.a8Parts(s.hq2, s.rows, H, row_off);
            try o_fold.prenormPostNoHA8(&x.p.fold, e, cv(o_fold.Ref, x.at(io.x, o, 8 * H)), cv(o_fold.Ref, x.at(s.mix_a[0], o, 16)), cv(o_fold.Ref, w.ffn_norm), hn2_ref, cv(o_fold.Ref, hq2_a8.q), cv(o_fold.Ref, hq2_a8.s), post, n, H, c.eps);
        } else {
            try o_fold.prenormPostNoH(&x.p.fold, e, cv(o_fold.Ref, x.at(io.x, o, 8 * H)), cv(o_fold.Ref, x.at(s.mix_a[0], o, 16)), cv(o_fold.Ref, w.ffn_norm), hn2_ref, hn2_ref, hn2_ref, post, n, H, c.eps);
        }
        cl.hcmixTiled(x.p, e, x.at(s.x1, o, 8 * H), w.hc_ffn, mix, n, hc(c));
    } else {
        cl.hcpost(x.p, e, x.atSlab(s.aout, o, 2 * H), x.at(io.x, o, 8 * H), x.at(s.mix_a[1], o, 16), x.at(s.mix_a[2], o, 64), x.at(s.x1, o, 8 * H), n, H);
        cl.hcmix(x.p, e, x.at(s.x1, o, 8 * H), w.hc_ffn, mix, n, hc(c));
        cl.hcpre(x.p, e, x.at(s.x1, o, 8 * H), x.at(s.mix_a[0], o, 16), x.at(s.h2, o, 2 * H), n, H);
        g.rmsnorm(gp, e, x.at(s.h2, o, 2 * H), w.ffn_norm, x.at(s.hn2, o, 2 * H), n, H, c.eps);
    }
}

/// hc pre, attention (streamed in <= s.slab micro-slabs!), hc post, hc pre, full-pass MoE, hc post for rows [o, b).
pub fn encode(x: *const Px, e: mtl.ComputeEncoder, w: *const weights.Layer, io: Io, rows: Rows) !void {
    _ = try encodeEx(x, e, w, io, rows);
}

/// Same as `encode`, returning `true` when R80.1 fused `combpost + next_hcmix + slab-0 prenorm` ran for `rows.next_layer`.
pub fn encodeEx(x: *const Px, e: mtl.ComputeEncoder, w: *const weights.Layer, io: Io, rows: Rows) !bool {
    const c = x.c;
    const s = x.s;
    const H = c.hidden;
    if (rows.k > rows.o or rows.o > x.b or rows.k < x.a or rows.k >= x.b) return error.BadRows;
    if (x.b > x.slot.limit or x.b > x.tables.positions) return error.PastLimit;
    // R61.4: prenorm_noh_a8 (0.87x) & postnorm_noh_a8 (0.98x) regressed vs unfused char4 a8_quant due to scalar int8 stores + reg cliff;
    // keep them off by default while keeping rmsnorm_a8 (q_norm, 1.07x, deletes qr write+read) enabled!
    const fuse_hq2_a8 = false;
    // R29.1: Align slabs to `x.a + k*s.slab` so `sx.slab_a == meta.wbase` for EVERY row (including `seg > 0` / tail cone!).
    if (x.b - x.a <= s.slab) {
        var sx = x.*;
        sx.slab_a = x.a;
        const fuse_hq_k = false;
        const pre_hn_ok = rows.pre_fused and rows.k == x.a;
        attnInput(&sx, e, w, io, rows.k, fuse_hq_k, rows.pre_fused, pre_hn_ok);
        try cut(&sx, .attn_in);
        try attention(&sx, e, w, rows, fuse_hq_k);
        const o = rows.o;
        const n = x.b - o;
        if (n == 0) return false;
        try ffnInput(&sx, e, w, io, o, if (fuse_hq2_a8) @as(?u32, 0) else null);
        try cut(&sx, .ffn_in);
        const mr = try moe(x, e, w, io, o, fuse_hq2_a8, if (o == x.a) rows.next_layer else null);
        if (!mr.combpost_done) {
            cl.hcpost(x.p, mr.e, x.at(s.mout, o, 2 * H), x.at(s.x1, o, 8 * H), x.at(s.mix_f[1], o, 16), x.at(s.mix_f[2], o, 64), x.at(io.x_out, o, 8 * H), n, H);
        }
        return mr.next_fused;
    }
    // R29.1: Streamed-scratch multi-slab encoder pass! Causal attention + dense stay <= 4K rows (warm in SLC/L2),
    // then MoE runs ONCE across ALL 16K rows (`M_e = 256` -> 4x fewer MoE DRAM reads & unlocks 205.9 TF A8 MoE!).
    var slab_idx: u32 = (rows.k - x.a) / s.slab;
    while (true) {
        const slab_start = x.a + slab_idx * s.slab;
        if (slab_start >= x.b) break;
        const sub_a = @max(rows.k, slab_start);
        const sub_b = @min(x.b, slab_start + s.slab);
        const sub_o = @min(sub_b, @max(rows.o, sub_a));
        var sx = x.*;
        sx.b = sub_b;
        sx.slab_a = slab_start;
        const fuse_hq_k = false;
        const pre_hn_ok = rows.pre_fused and slab_idx == 0 and sub_a == x.a;
        attnInput(&sx, e, w, io, sub_a, fuse_hq_k, rows.pre_fused, pre_hn_ok);
        try cut(&sx, .attn_in);
        try attention(&sx, e, w, .{ .k = sub_a, .o = sub_o, .compress = rows.compress }, fuse_hq_k);
        if (sub_o < sub_b) try ffnInput(&sx, e, w, io, sub_o, if (fuse_hq2_a8) @as(?u32, sub_o - rows.o) else null);
        slab_idx += 1;
    }
    const o = rows.o;
    const n = x.b - o;
    if (n == 0) return false;
    try cut(x, .ffn_in);
    const mr = try moe(x, e, w, io, o, fuse_hq2_a8, if (o == x.a) rows.next_layer else null);
    if (!mr.combpost_done) {
        cl.hcpost(x.p, mr.e, x.at(s.mout, o, 2 * H), x.at(s.x1, o, 8 * H), x.at(s.mix_f[1], o, 16), x.at(s.mix_f[2], o, 64), x.at(io.x_out, o, 8 * H), n, H);
    }
    return mr.next_fused;
}

/// The KV source's publish for every chunk row: its attention input and compressor (streamed in <= s.slab slabs).
pub fn publish(x: *const Px, e: mtl.ComputeEncoder, w: *const weights.Layer, io: Io) !void {
    const ratio = x.c.compressRatio(w.layer);
    if (!x.c.isKvSource(w.layer)) return error.NotKvSource;
    var sub_a = x.a;
    while (sub_a < x.b) {
        const sub_b = @min(x.b, sub_a + x.s.slab);
        var sx = x.*;
        sx.b = sub_b;
        sx.slab_a = sub_a;
        attnInput(&sx, e, w, io, sub_a, false, false, false);
        try compress(&sx, e, w, ratio, sub_a);
        sub_a = sub_b;
    }
}

/// q for rows [o, b), window keys for [k, b) through the linear window, compressor, indexer, attention, output.
fn attention(x: *const Px, e: mtl.ComputeEncoder, w: *const weights.Layer, rows: Rows, fused_hq_k: bool) !void {
    const c = x.c;
    const s = x.s;
    const gp = &x.p.glue;
    const l = w.layer;
    const D = c.head_dim;
    const H = c.hidden;
    const k = rows.k;
    const o = rows.o;
    const nk = x.b - k;
    const no = x.b - o;
    const table = x.table(l);
    const pos = x.s.rec.pos;
    const has_sioq = x.p.sioq != null;
    if (!has_sioq) try cl.actqRows(x.p, e, x.atSlab(s.hn, k, 2 * H), x.atSlab(s.hq, k, 2 * H), nk, H);
    // the window: the ring's positions before k, then the keys of [k, b), all at row back + t - slab_a
    const region = &x.slot.regions[l];
    const nw = kv.windowSlots(c);
    const g0 = k -| back;
    if (k > g0) g.scatter(gp, e, plus(whole(region.window), @as(usize, g0 % nw) * D * 2), s.lin, s.metaAt(s.rec.iota + back + g0 - x.slab_a), k - g0, D * 2, 1);
    const h_in_k = if (has_sioq) x.atSlab(s.hn, k, 2 * H) else x.atSlab(s.hq, k, 2 * H);
    const use_a8_k = has_sioq and x.p.sioq.?.prefill_a8 and w.wkv.w_i8 != null and nk >= 128 and H % 32 == 0 and D % 32 == 0;
    if (use_a8_k) {
        const nx = &x.p.sioq.?;
        const hq_k = Px.a8Parts(s.hq, s.slab, H, k - x.slab_a);
        if (!fused_hq_k) {
            pipelines.sioq.encodeL0A8Quant(nx, e, h_in_k, hq_k.q, hq_k.s, H, nk, .{});
        }
        pipelines.sioq.encodeL0Fp8A8Prompt(nx, e, hq_k.q, hq_k.s, w.wkv.w_i8.?, w.wkv.s, x.atSlab(s.kv, k, 2 * D), w.wkv.k, w.wkv.n, nk, false, .{});
    } else {
        try x.proj(e, h_in_k, w.wkv, x.atSlab(s.kv, k, 2 * D), nk);
    }
    const lin = plus(s.lin, @as(usize, back) * D * 2);
    const m = @min(nk, nw);
    if (has_sioq and D == 512) {
        const o_fold = pipelines.fold;
        o_fold.promptKv(
            &x.p.fold,
            e,
            cv(o_fold.Ref, x.atSlab(s.kv, k, 2 * D)),
            cv(o_fold.Ref, w.kv_norm),
            cv(o_fold.Ref, x.atSlab(lin, k, 2 * D)),
            cv(o_fold.Ref, whole(region.window)),
            cv(o_fold.Ref, x.rec(pos, k)),
            cv(o_fold.Ref, table),
            cv(o_fold.Ref, x.s.metaAt(s.rec.wdest + 2 * (x.b - m - x.a))),
            nk,
            nk - m,
            @intCast(x.tables.positions),
            c.eps,
        );
    } else {
        g.rmsnorm(gp, e, x.atSlab(s.kv, k, 2 * D), w.kv_norm, x.atSlab(s.kvn, k, 2 * D), nk, D, c.eps);
        try g.rope(gp, e, x.atSlab(s.kvn, k, 2 * D), x.atSlab(s.kvr, k, 2 * D), x.rec(pos, k), table, nk, 1, D, @intCast(x.tables.positions));
        try cl.actqRows(x.p, e, x.atSlab(s.kvr, k, 2 * D), x.atSlab(lin, k, 2 * D), nk, D);
        // the last window slots' worth of keys into both mirror slots of the ring
        g.scatter(gp, e, x.atSlab(lin, x.b - m, 2 * D), whole(region.window), x.s.metaAt(s.rec.wdest + 2 * (x.b - m - x.a)), 2 * m, D * 2, 2);
    }
    const ratio = c.compressRatio(l);
    if (ratio > 0 and c.isKvSource(l) and rows.compress) try compress(x, e, w, ratio, k);
    try cut(x, .kv);
    if (no == 0) return;
    // q: wq_a, q_norm, wq_b and RoPE on each head's last 64 dims
    const h_in_o = if (has_sioq) x.atSlab(s.hn, o, 2 * H) else x.atSlab(s.hq, o, 2 * H);
    const use_a8_o = has_sioq and x.p.sioq.?.prefill_a8 and w.wq_b.w_i8 != null and no >= 128;
    if (use_a8_k and w.wq_a.w_i8 != null and no >= 128) {
        const nx = &x.p.sioq.?;
        const hq_o = Px.a8Parts(s.hq, s.slab, H, o - x.slab_a);
        pipelines.sioq.encodeL0Fp8A8Prompt(nx, e, hq_o.q, hq_o.s, w.wq_a.w_i8.?, w.wq_a.s, x.atSlab(s.qa, o, 2 * c.q_lora), w.wq_a.k, w.wq_a.n, no, false, .{});
    } else {
        try x.proj(e, h_in_o, w.wq_a, x.atSlab(s.qa, o, 2 * c.q_lora), no);
    }
    const QH = c.heads * D;
    const fuse_qr_a8 = use_a8_o and x.p.sioq.?.use_a8_fused_out and x.stop == .none and c.q_lora <= 1280 and c.q_lora % 32 == 0 and QH % 32 == 0 and (w.ix_wq_b == null or w.ix_wq_b.?.w_i8 != null);
    if (fuse_qr_a8) {
        const o_fold = pipelines.fold;
        const qrq_o = Px.a8Parts(s.qrq, s.slab, c.q_lora, o - x.slab_a);
        o_fold.rmsnormA8(&x.p.fold, e, cv(o_fold.Ref, x.atSlab(s.qa, o, 2 * c.q_lora)), cv(o_fold.Ref, w.q_norm), cv(o_fold.Ref, qrq_o.q), cv(o_fold.Ref, qrq_o.s), no, c.q_lora, c.eps) catch unreachable;
    } else if (has_sioq) {
        g.rmsnorm(gp, e, x.atSlab(s.qa, o, 2 * c.q_lora), w.q_norm, x.atSlab(s.qr, o, 2 * c.q_lora), no, c.q_lora, c.eps);
    } else {
        try cl.normq(x.p, e, x.atSlab(s.qa, o, 2 * c.q_lora), w.q_norm, x.atSlab(s.qr, o, 2 * c.q_lora), x.atSlab(s.qrq, o, 2 * c.q_lora), no, c.q_lora, c.eps);
    }
    const qr_in = if (has_sioq) x.atSlab(s.qr, o, 2 * c.q_lora) else x.atSlab(s.qrq, o, 2 * c.q_lora);
    if (use_a8_o and c.q_lora % 32 == 0 and QH % 32 == 0) {
        const nx = &x.p.sioq.?;
        const qrq_o = Px.a8Parts(s.qrq, s.slab, c.q_lora, o - x.slab_a);
        if (!fuse_qr_a8) {
            pipelines.sioq.encodeL0A8Quant(nx, e, qr_in, qrq_o.q, qrq_o.s, c.q_lora, no, .{});
        }
        pipelines.sioq.encodeL0Fp8A8Prompt(nx, e, qrq_o.q, qrq_o.s, w.wq_b.w_i8.?, w.wq_b.s, x.atSlab(s.q, o, 2 * QH), w.wq_b.k, w.wq_b.n, no, false, .{});
    } else {
        try x.proj(e, qr_in, w.wq_b, x.atSlab(s.q, o, 2 * QH), no);
    }
    const skip_q_rope = has_sioq and x.p.sioq.?.has_nax and x.stop != .q and D == 512;
    if (!skip_q_rope) {
        try g.rope(gp, e, x.atSlab(s.q, o, 2 * QH), x.atSlab(s.qrope, o, 2 * QH), x.rec(pos, o), table, no, c.heads, D, @intCast(x.tables.positions));
    }
    try cut(x, .q);
    if (ratio > 0 and c.isIndexSource(l)) try indexer(x, e, w, ratio, o);
    const src = x.slot.source(c, l);
    var fused_o_a8 = false;
    if (x.p.sioq != null and x.p.sioq.?.has_nax) {
        const nx = &x.p.sioq.?;
        const kg = c.heads / c.o_groups * D;
        fused_o_a8 = nx.prefill_a8 and nx.prefill_a8_attn and nx.attn_flash128 == .off and nx.use_attn_a8_pipe and !nx.use_attn_a8_i8pv and nx.use_a8_fused_out and nx.use_attn_nax64 and c.heads > 32 and x.stop != .core and w.wo_a.w_i8 != null and w.wo_b.w_i8 != null and no >= 128 and kg % 32 == 0 and c.o_lora % 32 == 0;
        if (fused_o_a8) {
            const oq_a8 = Px.a8Parts(s.oq, s.slab, QH, 0);
            pipelines.sioq.encodeL0Dsv41AttnPreRopeA8Out(
                nx,
                e,
                if (skip_q_rope) x.atSlab(s.q, o, 2 * QH) else x.atSlab(s.qrope, o, 2 * QH),
                s.lin,
                if (src) |r| kv.poolRef(r) else whole(region.window),
                x.at(s.sel, o, 4 * attn.max_selected),
                s.metaAt((if (ratio > 0) s.rec.comp else s.rec.swa) + 8 * (o - x.a)),
                w.sink,
                table,
                oq_a8.q,
                oq_a8.s,
                no,
                c.heads,
                attn.scale(),
                skip_q_rope,
            );
        } else {
            pipelines.sioq.encodeL0Dsv41AttnPreRope(
                nx,
                e,
                if (skip_q_rope) x.atSlab(s.q, o, 2 * QH) else x.atSlab(s.qrope, o, 2 * QH),
                s.lin,
                if (src) |r| kv.poolRef(r) else whole(region.window),
                x.at(s.sel, o, 4 * attn.max_selected),
                s.metaAt((if (ratio > 0) s.rec.comp else s.rec.swa) + 8 * (o - x.a)),
                w.sink,
                table,
                x.atSlab(s.o, o, 2 * QH),
                no,
                c.heads,
                attn.scale(),
                skip_q_rope,
            );
        }
    } else {
        const b: attn.Bind = .{
            .q = cv(attn.Ref, x.atSlab(s.qrope, o, 2 * QH)),
            .w = cv(attn.Ref, s.lin),
            .c = cv(attn.Ref, if (src) |r| kv.poolRef(r) else whole(region.window)),
            .i = cv(attn.Ref, x.at(s.sel, o, 4 * attn.max_selected)),
            .m = cv(attn.Ref, s.metaAt((if (ratio > 0) s.rec.comp else s.rec.swa) + 8 * (o - x.a))),
            .sk = cv(attn.Ref, w.sink),
            .cs = cv(attn.Ref, table),
            .o = cv(attn.Ref, x.atSlab(s.o, o, 2 * QH)),
        };
        try attn.encodePrompt(&x.p.attn, e, b, .{ .rows = no, .heads = c.heads, .out = .bf16 });
    }
    try cut(x, .core);
    try output(x, e, w, o, fused_o_a8);
}

/// The KV source's compressor over rows [from, b): pooled latents, the index keys and the FP4 pool rows.
fn compress(x: *const Px, e: mtl.ComputeEncoder, w: *const weights.Layer, ratio: u32, from: u32) !void {
    const c = x.c;
    const s = x.s;
    const gp = &x.p.glue;
    const n = x.b - from;
    const D = c.head_dim;
    const H = c.hidden;
    const region = &x.slot.regions[w.layer];
    const hn = x.atSlab(s.hn, from, 2 * H);
    const lat = x.atSlab(s.lat, from, 2 * D);
    if (ratio == 1) {
        try x.mv(e, hn, w.comp_wkv.?, lat, n, H, D, false);
    } else {
        try x.mv(e, hn, w.comp_wkv.?, x.atSlab(s.cf, from, 4 * D), n, H, D, true);
        try x.mv(e, hn, w.comp_wgate.?, x.atSlab(s.cg, from, 4 * D), n, H, D, true);
        cp.pool2(&x.p.compress, e, x.atSlab(s.cf, from, 4 * D), x.atSlab(s.cg, from, 4 * D), whole(region.carry.?), x.rec(s.rec.pos, from), lat, n, D);
    }
    const latn = x.atSlab(s.latn, from, 2 * D);
    g.rmsnorm(gp, e, lat, w.comp_norm.?, latn, n, D, c.eps);
    const cpos = x.byRatio(s.rec.cpos, ratio, from);
    const dest = x.byRatio(s.rec.dest, ratio, from);
    const table = x.table(w.layer);
    const IXD = c.index_dim;
    try x.mv(e, latn, w.ix_wk.?, x.atSlab(s.ik, from, 2 * IXD), n, D, IXD, false);
    g.rmsnorm(gp, e, x.atSlab(s.ik, from, 2 * IXD), w.ix_k_norm.?, x.atSlab(s.ikn, from, 2 * IXD), n, IXD, c.eps);
    const keys = kv.keysRef(region);
    if (x.p.sioq != null and IXD == 128 and D == 512) {
        const o_fold = pipelines.fold;
        o_fold.ropeFp4Pack(
            &x.p.fold,
            e,
            cv(o_fold.Ref, x.atSlab(s.ikn, from, 2 * IXD)),
            cv(o_fold.Ref, cpos),
            cv(o_fold.Ref, table),
            cv(o_fold.Ref, keys),
            cv(o_fold.Ref, keys),
            n,
            @intCast(x.tables.positions),
            .{ .blocks = IXD / 32, .blocks_per_head = 4, .rope_block_start = 2, .in_stride = IXD, .code_row = 68, .scale_row = 68, .scale_off = IXD / 2, .dest = cv(o_fold.Ref, dest) },
        );
        o_fold.ropeFp4Rt(
            &x.p.fold,
            e,
            cv(o_fold.Ref, latn),
            cv(o_fold.Ref, cpos),
            cv(o_fold.Ref, table),
            cv(o_fold.Ref, kv.poolRef(region)),
            cv(o_fold.Ref, dest),
            n,
            @intCast(x.tables.positions),
        );
    } else {
        try g.rope(gp, e, x.atSlab(s.ikn, from, 2 * IXD), x.atSlab(s.ikr, from, 2 * IXD), cpos, table, n, 1, IXD, @intCast(x.tables.positions));
        cp.fp4pack(&x.p.compress, e, x.atSlab(s.ikr, from, 2 * IXD), keys, keys, n, .{ .blocks = IXD / 32, .in_stride = IXD, .code_row = 68, .scale_row = 68, .scale_off = IXD / 2, .dest = dest });
        try g.rope(gp, e, latn, x.atSlab(s.latr, from, 2 * D), cpos, table, n, 1, D, @intCast(x.tables.positions));
        cp.fp4rt(&x.p.compress, e, x.atSlab(s.latr, from, 2 * D), kv.poolRef(region), dest, n, D);
    }
}

/// The selection of rows [o, b): FP4 queries and weights, then scores, candidates and the top-512 a few rows at a time.
fn indexer(x: *const Px, e: mtl.ComputeEncoder, w: *const weights.Layer, ratio: u32, o: u32) !void {
    const c = x.c;
    const s = x.s;
    const gp = &x.p.glue;
    const n = x.b - o;
    const IX = c.index_heads * c.index_dim;
    const qr_in = if (x.p.sioq != null) x.atSlab(s.qr, o, 2 * c.q_lora) else x.atSlab(s.qrq, o, 2 * c.q_lora);
    if (x.p.sioq != null and x.p.sioq.?.prefill_a8 and w.ix_wq_b.?.w_i8 != null and n >= 128 and c.q_lora % 32 == 0 and IX % 32 == 0) {
        const nx = &x.p.sioq.?;
        const qrq_o = Px.a8Parts(s.qrq, s.slab, c.q_lora, o - x.slab_a);
        pipelines.sioq.encodeL0Fp8A8Prompt(nx, e, qrq_o.q, qrq_o.s, w.ix_wq_b.?.w_i8.?, w.ix_wq_b.?.s, x.atSlab(s.ixq, o, 2 * IX), w.ix_wq_b.?.k, w.ix_wq_b.?.n, n, false, .{});
    } else {
        try x.proj(e, qr_in, w.ix_wq_b.?, x.atSlab(s.ixq, o, 2 * IX), n);
    }
    if (x.p.sioq != null and c.index_dim == 128) {
        const o_fold = pipelines.fold;
        o_fold.ropeFp4Pack(
            &x.p.fold,
            e,
            cv(o_fold.Ref, x.atSlab(s.ixq, o, 2 * IX)),
            cv(o_fold.Ref, x.rec(s.rec.pos, o)),
            cv(o_fold.Ref, x.table(w.layer)),
            cv(o_fold.Ref, x.atSlab(s.ixqc, o, IX / 2)),
            cv(o_fold.Ref, x.atSlab(s.ixqs, o, IX / 32)),
            n,
            @intCast(x.tables.positions),
            .{ .blocks = IX / 32, .blocks_per_head = 4, .rope_block_start = 2, .in_stride = IX, .code_row = IX / 2, .scale_row = IX / 32 },
        );
    } else {
        try g.rope(gp, e, x.atSlab(s.ixq, o, 2 * IX), x.atSlab(s.ixqr, o, 2 * IX), x.rec(s.rec.pos, o), x.table(w.layer), n, c.index_heads, c.index_dim, @intCast(x.tables.positions));
        cp.fp4pack(&x.p.compress, e, x.atSlab(s.ixqr, o, 2 * IX), x.atSlab(s.ixqc, o, IX / 2), x.atSlab(s.ixqs, o, IX / 32), n, .{ .blocks = IX / 32, .in_stride = IX, .code_row = IX / 2, .scale_row = IX / 32 });
    }
    try x.mv(e, x.atSlab(s.hn, o, 2 * c.hidden), w.ix_wp.?, x.atSlab(s.ixw, o, 2 * c.index_heads), n, c.hidden, c.index_heads, false);
    const src = x.slot.source(c, w.layer).?;
    const masked = c.usesCandidates(w.layer);
    try cut(x, .ix_proj);
    var t = o;
    while (t < x.b) : (t += s.ix_rows) {
        const rows = @min(s.ix_rows, x.b - t);
        const keys = (t + rows) / ratio;
        if (keys > s.keys) return error.PastLimit;
        const vis = x.byRatio(s.rec.vis, ratio, t);
        const cmask = x.at(s.cmask, t, s.blocks);
        if (keys > 0) {
            if (x.p.sioq != null and x.p.sioq.?.use_ix_nax and rows >= 16) {
                pipelines.sioq.encodeL0Dsv41IxScoresNax(
                    &x.p.sioq.?,
                    e,
                    x.atSlab(s.ixqc, t, IX / 2),
                    x.atSlab(s.ixqs, t, IX / 32),
                    x.atSlab(s.ixw, t, 2 * c.index_heads),
                    kv.keysRef(src),
                    s.scores,
                    if (masked) cmask else s.scores,
                    rows,
                    keys,
                    t + 1,
                    ratio,
                    if (masked) s.blocks else 0,
                );
            } else {
                try ix.encode(&x.p.index, e, cv(ix.Ref, x.atSlab(s.ixqc, t, IX / 2)), cv(ix.Ref, x.atSlab(s.ixqs, t, IX / 32)), cv(ix.Ref, x.atSlab(s.ixw, t, 2 * c.index_heads)), cv(ix.Ref, kv.keysRef(src)), cv(ix.Ref, s.scores), cv(ix.Ref, if (masked) cmask else s.scores), .{
                    .rows = rows,
                    .keys = keys,
                    .start = t + 1,
                    .ratio = ratio,
                    .mask_stride = if (masked) s.blocks else 0,
                });
            }
            if (c.isCandidateSource(w.layer)) cand.encode(x.p.cand, e, s.scores, vis, s.bscore, cmask, rows, keys, s.blocks, c.candidate_blocks);
        }
        if (x.stop != .ix_score) g.topk512(x.p.topk512, e, s.scores, vis, x.at(s.sel, t, 4 * attn.max_selected), rows, @max(keys, 1));
    }
    if (x.stop != .ix_score) {
        if (x.p.sioq) |*nx| {
            if (nx.has_nax) {
                if (pipelines.sioq.dflyStageOf(w.layer)) |si| {
                    if (x.slot.dfly_sel) |ds| {
                        const save_from = @max(o, x.b -| @as(u32, @intCast(pipelines.sioq.dfly_ring_rows)));
                        pipelines.sioq.encodeDfly2SaveSel(nx, e, x.at(s.sel, save_from, 4 * attn.max_selected), ds, save_from, x.b - save_from, si);
                    }
                }
            }
        }
    }
    try cut(x, .ix_score);
    try cut(x, .ix_select);
}

/// o [rows][heads][512] of rows [o, b) to aout: act_quant per group, wo_a group by group, act_quant, then wo_b.
fn output(x: *const Px, e: mtl.ComputeEncoder, w: *const weights.Layer, o: u32, fused_o_a8: bool) !void {
    const c = x.c;
    const s = x.s;
    const R = x.b - o;
    const G = c.o_groups;
    const kg = c.heads / G * c.head_dim;
    const ol = c.o_lora;
    if (x.p.sioq != null and x.p.sioq.?.has_nax) {
        const nx = &x.p.sioq.?;
        const wo_batch: pipelines.sioq.Fp8Batch = .{
            .n = G,
            .x_row_stride = G * kg,
            .y_row_stride = G * ol,
            .xs = @as(i64, kg) * 2,
            .ws = @as(i64, ol) * kg,
            .ss = @as(i64, ol / 32) * (kg / 32),
            .ys = @as(i64, ol) * 2,
        };
        if (nx.prefill_a8 and w.wo_a.w_i8 != null and w.wo_b.w_i8 != null and R >= 128 and kg % 32 == 0 and ol % 32 == 0) {
            const oq_a8 = Px.a8Parts(s.oq, s.slab, G * kg, 0);
            if (!fused_o_a8) {
                pipelines.sioq.encodeL0A8Quant(nx, e, x.atSlab(s.o, o, 2 * c.heads * c.head_dim), oq_a8.q, oq_a8.s, kg, R, wo_batch);
            }
            const oa_a8 = Px.a8Parts(s.oa, s.slab, G * ol, 0);
            if (nx.use_a8_fused_out and nx.a8_pf_mode == .off and R >= 256) {
                pipelines.sioq.encodeL0Fp8A8PromptA8Out(nx, e, oq_a8.q, oq_a8.s, w.wo_a.w_i8.?, w.wo_a.s, oa_a8.q, oa_a8.s, kg, ol, R, wo_batch);
            } else {
                pipelines.sioq.encodeL0Fp8A8Prompt(nx, e, oq_a8.q, oq_a8.s, w.wo_a.w_i8.?, w.wo_a.s, s.ob, kg, ol, R, false, wo_batch);
                pipelines.sioq.encodeL0A8Quant(nx, e, s.ob, oa_a8.q, oa_a8.s, w.wo_b.k, R, .{});
            }
            pipelines.sioq.encodeL0Fp8A8Prompt(nx, e, oa_a8.q, oa_a8.s, w.wo_b.w_i8.?, w.wo_b.s, x.atSlab(s.aout, o, 2 * c.hidden), w.wo_b.k, w.wo_b.n, R, false, .{});
        } else {
            // Round-3 bypass: 1 batched strided M5 NAX FP8 wo_a (s.o -> s.ob, 0 actq, 0 transpose) then NAX wo_b!
            pipelines.sioq.encodeL0Fp8Blk32Prompt(nx, e, x.atSlab(s.o, o, 2 * c.heads * c.head_dim), w.wo_a.w, w.wo_a.s, s.ob, kg, ol, R, false, wo_batch);
            pipelines.sioq.encodeL0Fp8Blk32Prompt(nx, e, s.ob, w.wo_b.w, w.wo_b.s, x.atSlab(s.aout, o, 2 * c.hidden), w.wo_b.k, w.wo_b.n, R, false, .{});
        }
        try cut(x, .out);
        return;
    }
    try cl.actq(x.p, e, x.atSlab(s.o, o, 2 * c.heads * c.head_dim), s.oq, .{ .k = kg, .nb = R, .na = G, .sa = kg, .sb = c.heads * c.head_dim, .ta = R * kg, .tb = kg });
    for (0..G) |gi| {
        const wg: weights.Fp8 = .{ .w = plus(w.wo_a.w, gi * ol * kg), .s = plus(w.wo_a.s, gi * ol / 32 * (kg / 32)), .k = kg, .n = ol };
        try x.proj(e, plus(s.oq, gi * R * kg * 2), wg, plus(s.oa, gi * R * ol * 2), R);
    }
    try cl.actq(x.p, e, s.oa, s.ob, .{ .k = ol, .nb = R, .na = G, .sa = R * ol, .sb = ol, .ta = ol, .tb = G * ol });
    try x.proj(e, s.ob, w.wo_b, x.atSlab(s.aout, o, 2 * c.hidden), R);
    try cut(x, .out);
}

const MoeResult = struct { e: mtl.ComputeEncoder, combpost_done: bool, next_fused: bool };

/// The MoE of rows [o, b): the route, the routed experts, the shared expert and their join into mout (or fused combpostNoTmp / mega_mhc into io.x_out).
fn moe(x: *const Px, e_in: mtl.ComputeEncoder, w: *const weights.Layer, io: Io, o: u32, fused_hq2_a8: bool, next_layer: ?*const weights.Layer) !MoeResult {
    var e = e_in;
    const c = x.c;
    const s = x.s;
    const R = x.b - o;
    const H = c.hidden;
    const W = c.expert_width;
    const K = c.topk;
    const hn2 = x.at(s.hn2, o, 2 * H);
    try x.mv(e, hn2, w.gate_w, x.at(s.logits, o, 4 * c.experts), R, H, c.experts, true);
    g.route(x.p.route, e, .{ .logits = x.at(s.logits, o, 4 * c.experts), .bias = w.gate_b, .bias_vl = w.gate_bvl orelse w.gate_b, .image = x.at(s.image, o, 1), .picks = x.at(s.picks, o, 4 * K), .weights = x.at(s.wts, o, 4 * K) }, R, K, c.routed_scale);
    try cut(x, .route);
    ex.use(e, w.backing());
    const table: ex.Ref = .{ .buf = w.table };
    const has_sioq_experts = if (w.sioq) |*nl| (nl.hasExperts() and x.p.sioq != null) else false;
    const has_tfq5_experts = w.tfq5 != null and x.p.tfq5 != null;
    const has_fitq_experts = w.fitq != null and x.p.fitq != null;
    const has_sioq_shared = if (w.sioq) |*nl| (nl.hasShared() and x.p.sioq != null) else false;
    const use_a8_moe = x.p.sioq != null and x.p.sioq.?.prefill_a8 and R >= 256 and H % 32 == 0 and W % 32 == 0;
    if (use_a8_moe and !fused_hq2_a8) {
        const nx = &x.p.sioq.?;
        const hq2_a8 = Px.a8Parts(s.hq2, s.rows, H, 0);
        pipelines.sioq.encodeL0A8Quant(nx, e, hn2, hq2_a8.q, hq2_a8.s, H, R, .{});
    }
    const can_fuse_combpost = has_sioq_experts and x.p.sioq != null and x.stop == .none and pipelines.sioq.canUseL0Fused(&w.sioq.?);
    // R80.3 (H7): Overlap shared SwiGLU || routed Up and shared[1] || routed Down on a Metal 4 .concurrent encoder!
    const do_concurrent = x.ch != null and can_fuse_combpost and !has_sioq_shared and !use_a8_moe and
        pipelines.sioq.canUseConcurrentPromptMoe(&x.p.sioq.?, &w.sioq.?, R);
    if (do_concurrent) {
        const nx = &x.p.sioq.?;
        const nl = &w.sioq.?;
        const dcall: ex.Call = .{ .rows = R, .k = H, .n = W, .experts = c.experts, .topk = K };
        const route: ex.Route = .{
            .ids = cv(ex.Ref, x.at(s.picks, o, 4 * K)),
            .weights = cv(ex.Ref, x.at(s.wts, o, 4 * K)),
            .slots = cv(ex.Ref, s.plan[0]),
            .nslots = cv(ex.Ref, s.plan[1]),
            .pairs = cv(ex.Ref, s.plan[2]),
            .where = cv(ex.Ref, s.plan[3]),
        };
        ex.plan(&x.p.experts, e, route, dcall);
        if (nx.route_hist_buf != null) pipelines.sioq.encodeRouteHistAccum(nx, e, s.plan[0], s.plan[1], nl.layer);
        pipelines.sioq.encodeL0FusedPromptMoeBuildTiles(nx, e, nl, s.plan[0], s.plan[1], s.xtiles);
        const ce = x.ch.?.switchConcurrent();
        // Wave 1 (concurrent): Routed Up (rfuse128) || Shared SwiGLU
        pipelines.sioq.encodeL0FusedPromptMoeUpOnly(nx, ce, nl, hn2, s.plan[1], s.plan[2], s.xtiles, s.act, K, c.swiglu_limit);
        pipelines.sioq.encodeL0Fp8SwigluPrompt(nx, ce, hn2, w.shared[0].w, w.shared[0].s, w.shared[2].w, w.shared[2].s, x.at(s.sact, o, 2 * W), H, W, R, c.swiglu_limit);
        ce.barrier();
        // Wave 2 (concurrent): Routed Down (down_swz32) || Shared Down (shared[1])
        pipelines.sioq.encodeL0FusedPromptMoeDownOnly(nx, ce, nl, s.act, s.plan[1], s.plan[2], x.at(s.wts, o, 4 * K), s.xtiles, s.eout);
        try x.proj(ce, x.at(s.sact, o, 2 * W), w.shared[1], x.at(s.sout, o, 2 * H), R);
        e = x.ch.?.switchSerial();
    } else {
        if (has_sioq_experts) {
            try expertsSioq(x, e, &w.sioq.?, o, can_fuse_combpost, use_a8_moe);
        } else if (has_tfq5_experts) {
            try expertsTfq5(x, e, &w.tfq5.?, o);
        } else if (has_fitq_experts) {
            try expertsFitq(x, e, &w.fitq.?, o);
        } else if (x.expert_loop) {
            try expertsLoop(x, e, o, table);
        } else {
            try expertsMma(x, e, o, table);
        }
        try cut(x, .experts);
        if (has_sioq_shared) {
            const nx = &x.p.sioq.?;
            var t = o;
            while (t < x.b) : (t += pipelines.sioq.max_moe_rows) {
                const sub_r = @min(pipelines.sioq.max_moe_rows, x.b - t);
                pipelines.sioq.encodeSharedExpert(nx, e, &w.sioq.?, x.at(s.hn2, t, 2 * H), x.at(s.sout, t, 2 * H), sub_r, c.swiglu_limit, false);
            }
        } else if (x.p.sioq != null and x.p.sioq.?.has_nax) {
            const nx = &x.p.sioq.?;
            if (use_a8_moe and w.shared[0].w_i8 != null and w.shared[1].w_i8 != null and w.shared[2].w_i8 != null) {
                const hq2_a8 = Px.a8Parts(s.hq2, s.rows, H, 0);
                const sact_a8 = Px.a8Parts(s.sactq, s.rows, W, 0);
                if (nx.use_a8_swiglu_fused_out and nx.use_a8_swiglu_ten64 and R >= 256) {
                    pipelines.sioq.encodeL0Fp8A8SwigluPromptA8Out(nx, e, hq2_a8.q, hq2_a8.s, w.shared[0].w_i8.?, w.shared[0].s, w.shared[2].w_i8.?, w.shared[2].s, sact_a8.q, sact_a8.s, H, W, R, c.swiglu_limit);
                } else {
                    pipelines.sioq.encodeL0Fp8A8SwigluPrompt(nx, e, hq2_a8.q, hq2_a8.s, w.shared[0].w_i8.?, w.shared[0].s, w.shared[2].w_i8.?, w.shared[2].s, x.at(s.sact, o, 2 * W), H, W, R, c.swiglu_limit);
                    pipelines.sioq.encodeL0A8Quant(nx, e, x.at(s.sact, o, 2 * W), sact_a8.q, sact_a8.s, W, R, .{});
                }
                pipelines.sioq.encodeL0Fp8A8Prompt(nx, e, sact_a8.q, sact_a8.s, w.shared[1].w_i8.?, w.shared[1].s, x.at(s.sout, o, 2 * H), w.shared[1].k, w.shared[1].n, R, false, .{});
            } else {
                pipelines.sioq.encodeL0Fp8SwigluPrompt(nx, e, hn2, w.shared[0].w, w.shared[0].s, w.shared[2].w, w.shared[2].s, x.at(s.sact, o, 2 * W), H, W, R, c.swiglu_limit);
                try x.proj(e, x.at(s.sact, o, 2 * W), w.shared[1], x.at(s.sout, o, 2 * H), R);
            }
        } else {
            const sh_in = if (x.p.sioq != null) hn2 else x.at(s.hq2, o, 2 * H);
            const sh_act = if (x.p.sioq != null) x.at(s.sact, o, 2 * W) else x.at(s.sactq, o, 2 * W);
            if (x.p.sioq == null) try cl.actqRows(x.p, e, hn2, x.at(s.hq2, o, 2 * H), R, H);
            try x.proj(e, sh_in, w.shared[0], x.at(s.sg, o, 2 * W), R);
            try x.proj(e, sh_in, w.shared[2], x.at(s.su, o, 2 * W), R);
            cl.swiglu(x.p, e, x.at(s.sg, o, 2 * W), x.at(s.su, o, 2 * W), x.at(s.sact, o, 2 * W), x.at(s.sactq, o, 2 * W), R * W, c.swiglu_limit);
            try x.proj(e, sh_act, w.shared[1], x.at(s.sout, o, 2 * H), R);
        }
    }
    if (can_fuse_combpost) {
        const dcall: ex.Call = .{ .rows = R, .k = H, .n = W, .experts = c.experts, .topk = K };
        const per_grp = ex.perGroup(dcall);
        const grps = c.experts / per_grp;
        // R80.1 (D3 Full mega_mhc): Fuse combpostNoTmp + next layer's hc_mix (all R rows) + slab-0 prenorm!
        if (next_layer) |nw| {
            const nx = &x.p.sioq.?;
            if (nx.use_fused_combpost_hc and o == x.a and R >= 512 and c.hc_mult == 4 and H % 64 == 0 and K <= 8 and grps <= 8) {
                const next_mix = [3]Ref{ x.at(s.mix_a[0], o, 16), x.at(s.mix_a[1], o, 16), x.at(s.mix_a[2], o, 64) };
                pipelines.sioq.encodeL0Dsv41FusedCombpostHcMix(
                    nx,
                    e,
                    s.eout,
                    s.plan[3],
                    x.at(s.picks, o, 4 * K),
                    x.at(s.sout, o, 2 * H),
                    x.at(s.x1, o, 8 * H),
                    x.at(s.mix_f[1], o, 16),
                    x.at(s.mix_f[2], o, 64),
                    x.at(io.x_out, o, 8 * H),
                    nw.hc_attn,
                    x.at(io.pre_out, o, 16),
                    nw.attn_norm,
                    next_mix,
                    s.hn,
                    R,
                    @min(R, s.slab),
                    H,
                    K,
                    per_grp,
                    grps,
                    c.hc_sinkhorn_iters,
                    c.eps,
                    c.hc_eps,
                    c.hc_post_alpha,
                );
                return .{ .e = e, .combpost_done = true, .next_fused = true };
            }
        }
        // Round-24: Single-launch fold.combpostNoTmp (replaces ex.combine + cl.join + cl.hcpost, -252 MB/layer, 0-ULP!)
        const o_fold = pipelines.fold;
        const r: o_fold.Routed = .{
            .out = cv(o_fold.Ref, s.eout),
            .where = cv(o_fold.Ref, s.plan[3]),
            .weights = cv(o_fold.Ref, s.ones),
            .ids = cv(o_fold.Ref, x.at(s.picks, o, 4 * K)),
            .sum = cv(o_fold.Ref, x.at(s.yr, o, 4 * H)),
            .topk = K,
            .per_group = per_grp,
        };
        o_fold.combpostNoTmp(
            &x.p.fold,
            e,
            r,
            cv(o_fold.Ref, x.at(s.sout, o, 2 * H)),
            cv(o_fold.Ref, x.at(s.mout, o, 2 * H)),
            cv(o_fold.Ref, x.at(s.x1, o, 8 * H)),
            cv(o_fold.Ref, x.at(s.mix_f[1], o, 16)),
            cv(o_fold.Ref, x.at(s.mix_f[2], o, 64)),
            cv(o_fold.Ref, x.at(io.x_out, o, 8 * H)),
            R,
            H,
        );
        return .{ .e = e, .combpost_done = true, .next_fused = false };
    }
    cl.join(x.p, e, x.at(s.yr, o, 4 * H), x.at(s.sout, o, 2 * H), x.at(s.mout, o, 2 * H), R * H);
    try cut(x, .shared);
    return .{ .e = e, .combpost_done = false, .next_fused = false };
}

/// Routed experts of rows [o, b) on SIOQ v5 Metal 4.1 (512 GiB L0 MXFP4+UE8M0 or 256 GiB P1 ring128/open_seg + 2D FWHT-128).
fn expertsSioq(x: *const Px, e: mtl.ComputeEncoder, nl: *const weights.sioq_weights.Layer, o: u32, skip_combine: bool, use_a8_moe: bool) !void {
    const c = x.c;
    const s = x.s;
    const H = c.hidden;
    const W = c.expert_width;
    const K = c.topk;
    const nx = &x.p.sioq.?;
    if (pipelines.sioq.canUseL0Fused(nl)) {
        // Round-1 B1+B2+B3: full-chunk single-pass L0 fused NAX MoE (zero 64-row chunking, direct bf16->half->bf16, indirect dispatch)
        const R = x.b - o;
        const dcall: ex.Call = .{ .rows = R, .k = H, .n = W, .experts = c.experts, .topk = K };
        const route: ex.Route = .{
            .ids = cv(ex.Ref, x.at(s.picks, o, 4 * K)),
            .weights = cv(ex.Ref, x.at(s.wts, o, 4 * K)),
            .slots = cv(ex.Ref, s.plan[0]),
            .nslots = cv(ex.Ref, s.plan[1]),
            .pairs = cv(ex.Ref, s.plan[2]),
            .where = cv(ex.Ref, s.plan[3]),
        };
        ex.plan(&x.p.experts, e, route, dcall);
        if (nx.route_hist_buf != null) pipelines.sioq.encodeRouteHistAccum(nx, e, s.plan[0], s.plan[1], nl.layer);
        if (R <= 96) {
            pipelines.sioq.encodeL0FusedDecodeUp(nx, e, nl, x.at(s.hn2, o, 2 * H), s.plan[0], s.plan[1], s.plan[2], s.act, R, K, c.experts, c.swiglu_limit);
            pipelines.sioq.encodeL0FusedDecodeDown(nx, e, nl, s.act, s.plan[0], s.plan[1], s.plan[2], x.at(s.wts, o, 4 * K), s.eout, R, K, c.experts);
        } else if (use_a8_moe and nx.useA8Moe(R) and (nl.w1_experts.?.flags & weights.sioq_weights.flag_row_major_fp4) != 0 and
            (nl.w3_experts.?.flags & weights.sioq_weights.flag_row_major_fp4) != 0 and
            (nl.w2_experts.?.flags & weights.sioq_weights.flag_row_major_fp4) != 0)
        {
            const act_a8 = Px.a8Parts(s.act, s.rows * K, W, 0);
            if (nx.use_a8_moe_staged and H % 64 == 0 and W % 64 == 0) {
                pipelines.sioq.encodeL0FusedPromptMoeA8Staged(nx, e, nl, x.at(s.hn2, o, 2 * H), s.plan[0], s.plan[1], s.plan[2], x.at(s.wts, o, 4 * K), s.xtiles, act_a8.q, act_a8.s, s.eout, K, c.swiglu_limit);
            } else {
                const hq2_a8 = Px.a8Parts(s.hq2, s.rows, H, 0);
                pipelines.sioq.encodeL0FusedPromptMoeA8(nx, e, nl, hq2_a8.q, hq2_a8.s, s.plan[0], s.plan[1], s.plan[2], x.at(s.wts, o, 4 * K), s.xtiles, act_a8.q, act_a8.s, s.eout, K, c.swiglu_limit);
            }
        } else {
            pipelines.sioq.encodeL0FusedPromptMoeRows(nx, e, nl, x.at(s.hn2, o, 2 * H), s.plan[0], s.plan[1], s.plan[2], x.at(s.wts, o, 4 * K), s.xtiles, s.act, s.eout, R, K, c.swiglu_limit);
        }
        if (!skip_combine) {
            ex.combine(&x.p.experts, e, cv(ex.Ref, s.eout), route, cv(ex.Ref, s.ones), cv(ex.Ref, x.at(s.yr, o, 4 * H)), true, dcall);
        }
        return;
    }
    const chunk_rows: u32 = @max(@as(u32, 1), @min(pipelines.sioq.max_moe_rows, pipelines.sioq.max_moe_slots / @max(K, 1)));
    var t = o;
    while (t < x.b) : (t += chunk_rows) {
        const sub_r = @min(chunk_rows, x.b - t);
        const dcall: ex.Call = .{ .rows = sub_r, .k = H, .n = W, .experts = c.experts, .topk = K };
        const route: ex.Route = .{
            .ids = cv(ex.Ref, x.at(s.picks, t, 4 * K)),
            .weights = cv(ex.Ref, x.at(s.wts, t, 4 * K)),
            .slots = cv(ex.Ref, s.plan[0]),
            .nslots = cv(ex.Ref, s.plan[1]),
            .pairs = cv(ex.Ref, s.plan[2]),
            .where = cv(ex.Ref, s.plan[3]),
        };
        ex.plan(&x.p.experts, e, route, dcall);
        if (nx.route_hist_buf != null) pipelines.sioq.encodeRouteHistAccum(nx, e, s.plan[0], s.plan[1], nl.layer);
        pipelines.sioq.encodeMoeBlock(nx, e, nl, x.at(s.hn2, t, 2 * H), s.plan[0], s.plan[1], s.plan[2], x.at(s.wts, t, 4 * K), s.eout, sub_r, K, c.experts, c.swiglu_limit, false);
        ex.combine(&x.p.experts, e, cv(ex.Ref, s.eout), route, cv(ex.Ref, s.ones), cv(ex.Ref, x.at(s.yr, t, 4 * H)), true, dcall);
    }
}

fn expertsTfq5(x: *const Px, e: mtl.ComputeEncoder, tl: *const weights.tfq5_dsv41.Layer, o: u32) !void {
    const c = x.c;
    const s = x.s;
    const H = c.hidden;
    const W = c.expert_width;
    const K = c.topk;
    const chunk_rows: u32 = @min(@as(u32, 1024), pipelines.max_rows);
    var t = o;
    while (t < x.b) : (t += chunk_rows) {
        const sub_r = @min(chunk_rows, x.b - t);
        const dcall: ex.Call = .{ .rows = sub_r, .k = H, .n = W, .experts = c.experts, .topk = K };
        const route: ex.Route = .{
            .ids = cv(ex.Ref, x.at(s.picks, t, 4 * K)),
            .weights = cv(ex.Ref, x.at(s.wts, t, 4 * K)),
            .slots = cv(ex.Ref, s.plan[0]),
            .nslots = cv(ex.Ref, s.plan[1]),
            .pairs = cv(ex.Ref, s.plan[2]),
            .where = cv(ex.Ref, s.plan[3]),
        };
        ex.plan(&x.p.experts, e, route, dcall);
        e.barrier();
        pipelines.tfq5.encodeMoe(&x.p.tfq5.?, e, tl, x.at(s.hn2, t, 2 * H), s.plan[0], s.plan[1], s.plan[2], x.at(s.wts, t, 4 * K), s.act, s.eout, sub_r, K, c.swiglu_limit);
        e.barrier();
        ex.combine(&x.p.experts, e, cv(ex.Ref, s.eout), route, cv(ex.Ref, s.ones), cv(ex.Ref, x.at(s.yr, t, 4 * H)), true, dcall);
    }
}

fn expertsFitq(x: *const Px, e: mtl.ComputeEncoder, fl: *const weights.fitq_dsv41.Layer, o: u32) !void {
    const c = x.c;
    const s = x.s;
    const H = c.hidden;
    const W = c.expert_width;
    const K = c.topk;
    const chunk_rows: u32 = @min(@as(u32, 1024), pipelines.max_rows);
    var t = o;
    while (t < x.b) : (t += chunk_rows) {
        const sub_r = @min(chunk_rows, x.b - t);
        const dcall: ex.Call = .{ .rows = sub_r, .k = H, .n = W, .experts = c.experts, .topk = K };
        const route: ex.Route = .{
            .ids = cv(ex.Ref, x.at(s.picks, t, 4 * K)),
            .weights = cv(ex.Ref, x.at(s.wts, t, 4 * K)),
            .slots = cv(ex.Ref, s.plan[0]),
            .nslots = cv(ex.Ref, s.plan[1]),
            .pairs = cv(ex.Ref, s.plan[2]),
            .where = cv(ex.Ref, s.plan[3]),
        };
        ex.plan(&x.p.experts, e, route, dcall);
        e.barrier();
        pipelines.fitq.encodeMoe(&x.p.fitq.?, e, fl, x.at(s.hn2, t, 2 * H), s.plan[0], s.plan[1], s.plan[2], x.at(s.wts, t, 4 * K), s.act, s.eout, sub_r, K, c.swiglu_limit);
        e.barrier();
        ex.combine(&x.p.experts, e, cv(ex.Ref, s.eout), route, cv(ex.Ref, s.ones), cv(ex.Ref, x.at(s.yr, t, 4 * H)), true, dcall);
    }
}

/// Routed experts of rows [o, b) on the decode row kernels, ps.expert_rows a launch.
fn expertsLoop(x: *const Px, e: mtl.ComputeEncoder, o: u32, table: ex.Ref) !void {
    const c = x.c;
    const s = x.s;
    const H = c.hidden;
    const W = c.expert_width;
    const K = c.topk;
    var t = o;
    while (t < x.b) : (t += ps.expert_rows) {
        const call: ex.Call = .{ .rows = @min(ps.expert_rows, x.b - t), .k = H, .n = W, .experts = c.experts };
        try ex.check(call);
        const route: ex.Route = .{ .ids = cv(ex.Ref, x.at(s.picks, t, 4 * K)), .weights = cv(ex.Ref, x.at(s.wts, t, 4 * K)), .slots = cv(ex.Ref, s.plan[0]), .nslots = cv(ex.Ref, s.plan[1]), .pairs = cv(ex.Ref, s.plan[2]), .where = cv(ex.Ref, s.plan[3]) };
        ex.plan(&x.p.experts, e, route, call);
        ex.up(&x.p.experts, e, cv(ex.Ref, x.at(s.hn2, t, 2 * H)), table, route, cv(ex.Ref, s.act), call);
        ex.down(&x.p.experts, e, cv(ex.Ref, s.act), table, route, cv(ex.Ref, s.eout), call);
        ex.combine(&x.p.experts, e, cv(ex.Ref, s.eout), route, cv(ex.Ref, s.ones), cv(ex.Ref, x.at(s.yr, t, 4 * H)), true, call);
    }
}

/// Routed experts of rows [o, b) in one grouped MXFP4 pass: plan, tiles, act_quant, gate and up, down, combine.
fn expertsMma(x: *const Px, e: mtl.ComputeEncoder, o: u32, table: ex.Ref) !void {
    const c = x.c;
    const s = x.s;
    const H = c.hidden;
    const K = c.topk;
    const R = x.b - o;
    const call: xm.Call = .{ .rows = R, .k = H, .n = c.expert_width, .experts = c.experts };
    try xm.check(call);
    const route: ex.Route = .{ .ids = cv(ex.Ref, x.at(s.picks, o, 4 * K)), .weights = cv(ex.Ref, x.at(s.wts, o, 4 * K)), .slots = cv(ex.Ref, s.plan[0]), .nslots = cv(ex.Ref, s.plan[1]), .pairs = cv(ex.Ref, s.plan[2]), .where = cv(ex.Ref, s.plan[3]) };
    const dcall: ex.Call = .{ .rows = R, .k = H, .n = c.expert_width, .experts = c.experts };
    ex.plan(&x.p.experts, e, route, dcall);
    const xp = &x.p.xmma;
    xm.tiles(xp, e, route, cv(xm.Ref, s.xtiles));
    xm.quant(xp, e, cv(xm.Ref, x.at(s.hn2, o, 2 * H)), cv(xm.Ref, s.xcodes), cv(xm.Ref, s.xscales), call);
    try cut(x, .xe_plan);
    xm.up(xp, e, cv(xm.Ref, s.xcodes), cv(xm.Ref, s.xscales), table, route, cv(xm.Ref, s.xtiles), cv(xm.Ref, s.act), call);
    try cut(x, .xe_up);
    xm.down(xp, e, cv(xm.Ref, s.act), cv(xm.Ref, s.xdq), table, cv(xm.Ref, s.xtiles), cv(xm.Ref, s.eout), call);
    try cut(x, .xe_down);
    ex.combine(&x.p.experts, e, cv(ex.Ref, s.eout), route, cv(ex.Ref, s.ones), cv(ex.Ref, x.at(s.yr, o, 4 * H)), true, dcall);
}
