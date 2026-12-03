//! The DSpark drafter's encoders: the main rows into the key rings, a draft block's stages, and its head.
const std = @import("std");
const mtl = @import("metal");
const ctx_ = @import("ctx.zig");
const weights = @import("weights.zig");
const dw = @import("dspark_weights.zig");
const pipelines = @import("pipelines.zig");
const layer = @import("layer.zig");
const layer_attn = @import("attn.zig");
const moe = @import("moe.zig");
const forward = @import("forward.zig");

const Ctx = ctx_.Ctx;
const Ref = ctx_.Ref;
const g = pipelines.glue;
const cl = @import("calls.zig");
const attn = pipelines.attn;
const plus = ctx_.plus;

/// A key of rows (a block's or main rows): wkv, kv_norm, RoPE, act_quant of `hq` [rows][hidden], into pool rows `dest`.
pub fn keys(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, hq: Ref, ring: mtl.Buffer, pos: Ref, dest: Ref) !void {
    try x.proj(e, hq, w.wkv, x.s.kv, false);
    e.barrier();
    try keyStore(x, e, w, ring, pos, dest);
}

/// The key's second half: kv_norm, RoPE and act_quant of s.kv into the ring's pool rows `dest`.
fn keyStore(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, ring: mtl.Buffer, pos: Ref, dest: Ref) !void {
    const s = x.s;
    const f = pipelines.fused;
    const cv = ctx_.cv;
    const k: f.Kv = .{ .kv = cv(f.Ref, s.kv), .w = cv(f.Ref, w.kv_norm), .kvn = cv(f.Ref, s.kvn), .kvr = cv(f.Ref, s.kvr), .kvq = cv(f.Ref, s.kvq), .ring = .{ .buf = ring }, .pos = cv(f.Ref, pos), .table = cv(f.Ref, x.table(w.layer)), .dest = cv(f.Ref, dest), .reps = 1 };
    try cl.key(x.p, e, k, x.rows, x.c.head_dim, x.c.eps);
}

/// The main rows' shared part: act_quant (into `quant`), main_proj, main_norm and act_quant again, into s.hq (or direct bf16 s.hn on SIOQ).
pub fn mainRows(x: *const Ctx, e: mtl.ComputeEncoder, d: *const dw.Weights, taps: Ref, quant: Ref) !void {
    const c = x.c;
    const s = x.s;
    if (x.p.sioq) |*nx| {
        if (nx.has_nax) {
            pipelines.sioq.encodeL0Fp8Blk32Dec(nx, e, taps, d.main_proj.w, d.main_proj.s, s.h, d.main_proj.k, d.main_proj.n, x.rows, false, .{ .scale_guard = true });
        } else {
            try x.proj(e, taps, d.main_proj, s.h, false);
        }
        e.barrier();
        g.rmsnorm(&x.p.glue, e, s.h, d.main_norm, s.hn, x.rows, c.hidden, c.eps);
        return;
    }
    try cl.actqRows(x.p, e, taps, quant, x.rows, d.main_proj.k);
    try x.proj(e, quant, d.main_proj, s.h, false);
    try cl.normq(x.p, e, s.h, d.main_norm, s.hn, s.hq, x.rows, c.hidden, c.eps);
}

/// Main rows into every stage's ring: `mainRows`, then each stage's key of the result.
pub fn ingest(x: *const Ctx, e: mtl.ComputeEncoder, d: *const dw.Weights, taps: Ref, quant: Ref, rings: []const mtl.Buffer, pos: Ref, dest: Ref) !void {
    try mainRows(x, e, d, taps, quant);
    e.barrier();
    const h_in = if (x.p.sioq != null) x.s.hn else x.s.hq;
    for (d.stages, rings, 0..) |*w, ring, si| {
        try keys(x, e, w, h_in, ring, pos, dest);
        if (si + 1 < d.stages.len) e.barrier();
    }
}

/// A draft launch's rows: their positions, and where their keys, attention records and selected keys are.
pub const Rows = struct {
    pos: Ref,
    dest: Ref,
    meta: Ref,
    sel: Ref,
};

/// A stage's attention: q and the block's keys, then each row over its context and the block, barriers between.
/// Optional `fin` rides an in-flight `hc_attn` mix finish concurrently inside Wave 2 (R48.1).
fn attention(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, ring: mtl.Buffer, rows: Rows, fin: ?pipelines.fused.Mix) !void {
    const c = x.c;
    const s = x.s;
    const gp = &x.p.glue;
    const R = x.rows;
    const D = c.head_dim;
    const table = x.table(w.layer);
    // wq_a and the key's wkv both read hq (or hn on SIOQ); q_norm beside the key's norm, RoPE and ring write
    const q_in = if (x.p.sioq != null) s.hn else s.hq;
    try x.proj(e, q_in, w.wq_a, s.qa, false);
    try x.proj(e, q_in, w.wkv, s.kv, false);
    e.barrier();
    if (fin) |m| {
        if (x.p.sioq != null and (m.h.dim & 3) == 0) {
            pipelines.fused.mixFinish32(&x.p.fused, e, m, R);
        } else {
            pipelines.fused.mixFinish(&x.p.fused, e, m, R);
        }
    }
    if (x.p.sioq != null) {
        g.rmsnorm(gp, e, s.qa, w.q_norm, s.qr, R, c.q_lora, c.eps);
    } else {
        try cl.normq(x.p, e, s.qa, w.q_norm, s.qr, s.qrq, R, c.q_lora, c.eps);
    }
    try keyStore(x, e, w, ring, rows.pos, rows.dest);
    e.barrier();
    const qr_in = if (x.p.sioq != null) s.qr else s.qrq;
    const fp8 = pipelines.fp8;
    const fuse_nax64_rope = if (x.p.sioq) |*nx|
        (nx.useDecNaxProj(R) and nx.use_nax64_dec and D == 512 and w.wq_b.k % 32 == 0 and w.wq_b.n % 64 == 0)
    else
        false;
    const fuse_wq_b_rope = !fuse_nax64_rope and x.p.sioq != null and !x.p.sioq.?.useDecNaxProj(R) and R <= 5 and D >= 64 and D % 4 == 0 and fp8.splitOf(w.wq_b.k) == 4 and
        !pipelines.fp8_tile.takes(.{ .k = w.wq_b.k, .n = w.wq_b.n, .rows = R, .out = .bf16 }, 1);
    if (fuse_nax64_rope) {
        pipelines.sioq.encodeL0Fp8Blk32Nax64RopeDec(&x.p.sioq.?, e, qr_in, w.wq_b.w, w.wq_b.s, s.qrope, rows.pos, table, w.wq_b.k, w.wq_b.n, R, @intCast(x.tables.positions));
        e.barrier();
    } else if (fuse_wq_b_rope) {
        try fp8.encodeWholeRope(&x.p.fp8, e, ctx_.cv(fp8.Ref, qr_in), ctx_.cv(fp8.Ref, w.wq_b.w), ctx_.cv(fp8.Ref, w.wq_b.s), ctx_.cv(fp8.Ref, s.qrope), ctx_.cv(fp8.Ref, rows.pos), ctx_.cv(fp8.Ref, table), w.wq_b.k, w.wq_b.n, R, D, @intCast(x.tables.positions));
        e.barrier();
    } else {
        try x.proj(e, qr_in, w.wq_b, s.q, false);
        e.barrier();
        try g.rope(gp, e, s.q, s.qrope, rows.pos, table, R, c.heads, D, @intCast(x.tables.positions));
        e.barrier();
    }
    if (x.p.sioq) |*nx| {
        if (nx.useDecNaxProj(R) and nx.attn_dec_nax_min > 0 and R >= nx.attn_dec_nax_min and D == 512) {
            pipelines.sioq.encodeL0Dsv41AttnPreRopeEx(
                nx,
                e,
                s.qrope,
                .{ .buf = ring },
                .{ .buf = ring },
                rows.sel,
                rows.meta,
                w.sink,
                table,
                s.o,
                R,
                c.heads,
                attn.scale(),
                false,
                false,
            );
            e.barrier();
            try layer_attn.output(x, e, w);
            return;
        }
    }
    const b: attn.Bind = .{
        .q = ctx_.cv(attn.Ref, s.qrope),
        .w = .{ .buf = ring },
        .c = .{ .buf = ring },
        .i = ctx_.cv(attn.Ref, rows.sel),
        .m = ctx_.cv(attn.Ref, rows.meta),
        .sk = ctx_.cv(attn.Ref, w.sink),
        .cs = ctx_.cv(attn.Ref, table),
        .o = ctx_.cv(attn.Ref, s.o),
    };
    try attn.encodeDecode(&x.p.attn, e, b, .{ .rows = R, .heads = c.heads, .out = .bf16 });
    e.barrier();
    try layer_attn.output(x, e, w);
}

/// The route's shape of a stage: the drafter's own experts and picks.
pub fn shape(x: *const Ctx) !moe.Shape {
    return .{ .experts = x.c.dspark_experts, .topk = x.c.dspark_topk, .route = x.p.route_dspark orelse return error.NoDspark, .plan = x.p.gate_plan_dspark, .plan_256 = x.p.gate_plan_dspark_256 };
}

/// One stage as layer.encode runs a layer, with the draft attention and the drafter's MoE.
pub fn stage(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, io: layer.Io, ring: mtl.Buffer, rows: Rows) !void {
    const s = x.s;
    if (io.pre_done and layer.isWide(x.c.hidden)) {
        const f_p = pipelines.fused;
        const cr = ctx_.cv;
        const h = layer.hc(x);
        const ma: f_p.Mix = .{
            .x = cr(f_p.Ref, io.x),
            .w = .{ cr(f_p.Ref, w.hc_attn[0]), cr(f_p.Ref, w.hc_attn[1]), cr(f_p.Ref, w.hc_attn[2]) },
            .out = .{ cr(f_p.Ref, s.mix_a[0]), cr(f_p.Ref, s.mix_a[1]), cr(f_p.Ref, s.mix_a[2]) },
            .part = cr(f_p.Ref, s.hcp),
            .h = .{ .dim = h.dim, .iters = h.iters, .eps = h.eps, .hc_eps = h.hc_eps, .alpha = h.alpha },
        };
        if (x.p.sioq != null and (h.dim & 3) == 0) {
            f_p.mixSums32(&x.p.fused, e, ma, x.rows);
        } else {
            f_p.mixSums(&x.p.fused, e, ma, x.rows);
        }
        try attention(x, e, w, ring, rows, ma);
    } else {
        const ma = try layer.mixNorm(x, e, io.x, w.hc_attn, s.mix_a, io.pre, w.attn_norm, .{ s.h, s.hn, s.hq });
        e.barrier();
        layer.mixFin(x, e, ma);
        try attention(x, e, w, ring, rows, null);
    }
    e.barrier();
    try layer.ffn(x, e, w, io, try shape(x));
}

/// The block's token ids into all four streams of streams[0] (the shared embedding), the pre mix one-hot.
pub fn embed(x: *const Ctx, e: mtl.ComputeEncoder, top: *const weights.Top, b: *const forward.Bufs) !void {
    try g.embed(&x.p.glue, e, top.embed, b.ids, b.streams[0], b.pres[0], x.rows, x.c.hidden, x.c.vocab);
}

/// The last stage's streams collapsed (hf, the confidence head's input), the drafter's norm, its SLC FP4H / FP8 or bf16 head.
pub fn head(x: *const Ctx, e: mtl.ComputeEncoder, top: *const weights.Top, d: *const dw.Weights, b: *const forward.Bufs) !void {
    const c = x.c;
    const gp = &x.p.glue;
    const last = d.stages.len % 2;
    const o = pipelines.fold;
    if (x.p.sioq != null and c.hidden <= o.max_dim and c.hidden >= 256 and c.hidden % 32 == 0) {
        try o.prenormNoAq(&x.p.fold, e, ctx_.cv(o.Ref, b.streams[last]), ctx_.cv(o.Ref, b.pres[last]), ctx_.cv(o.Ref, d.norm), ctx_.cv(o.Ref, b.hf), ctx_.cv(o.Ref, b.hfn), ctx_.cv(o.Ref, b.hfn), x.rows, c.hidden, c.eps);
    } else {
        cl.hcpre(x.p, e, b.streams[last], b.pres[last], b.hf, x.rows, c.hidden);
        e.barrier();
        g.rmsnorm(gp, e, b.hf, d.norm, b.hfn, x.rows, c.hidden, c.eps);
    }
    e.barrier();
    if (x.p.sioq) |*nx| {
        if (d.fp4_head) |fh| {
            pipelines.sioq.encodeL0Fp4hVec16DecF32(nx, e, b.hfn, fh.w, fh.s, b.logits, c.hidden, c.vocab, x.rows);
            return;
        }
        if (top.fp4_w) |fw| {
            if (top.cert_is_i8) {
                pipelines.sioq.encodeL0I8hDecF32(nx, e, b.hfn, fw, top.fp4_s.?, b.logits, c.hidden, c.vocab, x.rows);
            } else {
                pipelines.sioq.encodeL0Fp4hVec16DecF32(nx, e, b.hfn, fw, top.fp4_s.?, b.logits, c.hidden, c.vocab, x.rows);
            }
            return;
        }
    }
    if (d.head) |h| return x.proj(e, b.hfn, h.fp8, b.logits, true);
    if (x.p.sioq) |*nx| {
        if (nx.has_nax and x.rows <= 384 and c.hidden % 32 == 0 and c.vocab % 32 == 0) {
            pipelines.sioq.encodeL0Bf16DecF32(nx, e, b.hfn, top.head, b.logits, c.hidden, c.vocab, x.rows);
            return;
        }
    }
    try g.mv(gp, e, b.hfn, top.head, b.logits, x.rows, c.hidden, c.vocab, true);
}
