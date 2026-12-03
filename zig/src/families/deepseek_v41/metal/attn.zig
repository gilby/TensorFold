//! A layer's CSA2 attention for one launch's rows, in model.py's order: q and window KV, compressor, indexer, output.
const std = @import("std");
const mtl = @import("metal");
const ctx_ = @import("ctx.zig");
const weights = @import("weights.zig");
const scratch = @import("scratch.zig");
const pipelines = @import("pipelines.zig");
const indexer = @import("indexer.zig");
const segs_ = @import("segs.zig");
const each = @import("attn_segs.zig");
const kv = @import("kv.zig");

const Ctx = ctx_.Ctx;
const Ref = ctx_.Ref;
const Meta = scratch.Meta;
const g = pipelines.glue;
const cp = pipelines.compress;
const f = pipelines.fused;
const attn = pipelines.attn;
const cv = ctx_.cv;
const plus = ctx_.plus;
const whole = ctx_.whole;

/// hn and hq [rows][hidden] to aout [rows][hidden]: q, window key, compressor and indexer in barrier-separated waves.
pub fn encode(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer) !void {
    return encodeWithMix(x, e, w, null);
}

/// Same as `encode`, riding an in-flight `hc_attn` mix finish (`fin`) concurrently inside Wave 2 (R28.1).
pub fn encodeWithMix(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, fin: ?f.Mix) !void {
    const c = x.c;
    const s = x.s;
    const gp = &x.p.glue;
    const R = x.rows;
    const l = w.layer;
    const D = c.head_dim;
    const pos = x.meta(Meta.pos);
    const table = x.table(l);
    const ratio = c.compressRatio(l);
    const kv_src = ratio > 0 and c.isKvSource(l);
    const ix_src = ratio > 0 and c.isIndexSource(l);
    var buf: [ctx_.max_segs]Ctx = undefined;
    const segs = x.parts(&buf);
    // rows of several slots: each slot-bound stage is one dispatch over the layer's slot table
    const tab: ?Ref = if (segs_.many(x)) try segs_.table(x, l) else null;
    // every reader of hq and hn: wq_a, wkv, the compressor's linears, the index weights
    const q_in = if (x.p.sioq != null) s.hn else s.hq;
    try x.proj(e, q_in, w.wq_a, s.qa, false);
    try x.proj(e, q_in, w.wkv, s.kv, false);
    if (kv_src) try compressIn(x, e, w, ratio);
    if (ix_src) try g.mv(gp, e, s.hn, w.ix_wp.?, s.ixw, R, c.hidden, c.index_heads, false);
    e.barrier();
    if (fin) |m| {
        if (x.p.sioq != null and (m.h.dim & 3) == 0) {
            f.mixFinish32(&x.p.fused, e, m, R);
        } else {
            f.mixFinish(&x.p.fused, e, m, R);
        }
    }
    // q_norm; the window key (kv_norm, RoPE, act_quant) into both mirror slots of the ring; the ratio-2 pool
    if (x.p.sioq != null) {
        g.rmsnorm(gp, e, s.qa, w.q_norm, s.qr, R, c.q_lora, c.eps);
    } else {
        try f.normq(&x.p.fused, e, cv(f.Ref, s.qa), cv(f.Ref, w.q_norm), cv(f.Ref, s.qr), cv(f.Ref, s.qrq), R, c.q_lora, c.eps);
    }
    if (tab) |t| try each.kv(x, e, w, t) else for (segs) |*px| {
        const region = &px.slot.regions[l];
        const k: f.Kv = .{
            .kv = cv(f.Ref, px.row(s.kv, D * 2)),
            .w = cv(f.Ref, w.kv_norm),
            .kvn = cv(f.Ref, px.row(s.kvn, D * 2)),
            .kvr = cv(f.Ref, px.row(s.kvr, D * 2)),
            .kvq = cv(f.Ref, px.row(s.kvq, D * 2)),
            .ring = .{ .buf = region.window },
            .pos = cv(f.Ref, px.meta(Meta.pos)),
            .table = cv(f.Ref, table),
            .dest = cv(f.Ref, px.metaRow(Meta.wdest, 2)),
            .reps = 2,
        };
        try f.kv(&x.p.fused, e, k, px.rows, D, c.eps);
    }
    if (kv_src and ratio != 1) {
        if (tab) |t| each.pool(x, e, t) else pool(x, e, w, segs);
    }
    e.barrier();
    // wq_b (with R28.3 fused q_rope epilogue at R=1..5 or R44.1 N=64 M5 NAX fused q_rope at R=1..64!)
    const qr_in = if (x.p.sioq != null) s.qr else s.qrq;
    const fp8 = pipelines.fp8;
    const fuse_nax64_rope = if (x.p.sioq) |*nx|
        (nx.useDecNaxProj(R) and nx.use_nax64_dec and !x.prefill_batch and D == 512 and w.wq_b.k % 32 == 0 and w.wq_b.n % 64 == 0)
    else
        false;
    const fuse_wq_b_rope = !fuse_nax64_rope and x.p.sioq != null and !x.p.sioq.?.useDecNaxProj(R) and !x.prefill_batch and R <= 5 and D >= 64 and D % 4 == 0 and fp8.splitOf(w.wq_b.k) == 4 and
        !pipelines.fp8_tile.takes(.{ .k = w.wq_b.k, .n = w.wq_b.n, .rows = R, .out = .bf16 }, 1);
    if (fuse_nax64_rope) {
        pipelines.sioq.encodeL0Fp8Blk32Nax64RopeDec(&x.p.sioq.?, e, qr_in, w.wq_b.w, w.wq_b.s, s.qrope, pos, table, w.wq_b.k, w.wq_b.n, R, @intCast(x.tables.positions));
    } else if (fuse_wq_b_rope) {
        try fp8.encodeWholeRope(&x.p.fp8, e, cv(fp8.Ref, qr_in), cv(fp8.Ref, w.wq_b.w), cv(fp8.Ref, w.wq_b.s), cv(fp8.Ref, s.qrope), cv(fp8.Ref, pos), cv(fp8.Ref, table), w.wq_b.k, w.wq_b.n, R, D, @intCast(x.tables.positions));
    } else {
        try x.proj(e, qr_in, w.wq_b, s.q, false);
    }
    if (ix_src) try x.proj(e, qr_in, w.ix_wq_b.?, s.ixq, false);
    if (kv_src) g.rmsnorm(gp, e, s.lat, w.comp_norm.?, s.latn, R, D, c.eps);
    e.barrier();
    // RoPE on each head's last 64 dims (skipped when fused into wq_b!), the index queries' RoPE; the latent's index key and its RoPE
    if (!fuse_nax64_rope and !fuse_wq_b_rope) {
        try g.rope(gp, e, s.q, s.qrope, pos, table, R, c.heads, D, @intCast(x.tables.positions));
    }
    const cpos = x.byRatio(Meta.cpos, if (ratio > 0) ratio else 1);
    const fuse_ixq_rope_fp4 = x.p.sioq != null and c.index_dim == 128;
    const fuse_kv_rope_fp4 = x.p.sioq != null and tab == null and !x.prefill_batch and c.index_dim == 128 and D == 512;
    if (ix_src) {
        if (fuse_ixq_rope_fp4) {
            const o_fold = pipelines.fold;
            const qdim = c.index_heads * c.index_dim;
            o_fold.ropeFp4Pack(
                &x.p.fold,
                e,
                cv(o_fold.Ref, s.ixq),
                cv(o_fold.Ref, pos),
                cv(o_fold.Ref, table),
                cv(o_fold.Ref, s.ixqc),
                cv(o_fold.Ref, s.ixqs),
                R,
                @intCast(x.tables.positions),
                .{ .blocks = qdim / 32, .blocks_per_head = 4, .rope_block_start = 2, .in_stride = qdim, .code_row = qdim / 2, .scale_row = qdim / 32 },
            );
        } else {
            try g.rope(gp, e, s.ixq, s.ixqr, pos, table, R, c.index_heads, c.index_dim, @intCast(x.tables.positions));
        }
    }
    if (kv_src) {
        try g.mv(gp, e, s.latn, w.ix_wk.?, s.ik, R, D, c.index_dim, false);
        if (fuse_kv_rope_fp4) {
            const o_fold = pipelines.fold;
            for (segs) |*px| {
                o_fold.ropeFp4Rt(
                    &x.p.fold,
                    e,
                    cv(o_fold.Ref, px.row(s.latn, D * 2)),
                    cv(o_fold.Ref, px.byRatio(Meta.cpos, ratio)),
                    cv(o_fold.Ref, table),
                    cv(o_fold.Ref, kv.poolRef(&px.slot.regions[l])),
                    cv(o_fold.Ref, px.byRatio(Meta.dest, ratio)),
                    px.rows,
                    @intCast(x.tables.positions),
                );
            }
        } else {
            try g.rope(gp, e, s.latn, s.latr, cpos, table, R, 1, D, @intCast(x.tables.positions));
        }
    }
    if ((ix_src and !fuse_ixq_rope_fp4) or kv_src) e.barrier();
    if (ix_src and !fuse_ixq_rope_fp4) {
        const qdim = c.index_heads * c.index_dim;
        cp.fp4pack(&x.p.compress, e, s.ixqr, s.ixqc, s.ixqs, R, .{ .blocks = qdim / 32, .in_stride = qdim, .code_row = qdim / 2, .scale_row = qdim / 32 });
    }
    if (kv_src) {
        g.rmsnorm(gp, e, s.ik, w.ix_k_norm.?, s.ikn, R, c.index_dim, c.eps);
        if (!fuse_kv_rope_fp4) {
            if (tab) |t| each.roundTrip(x, e, ratio, t) else for (segs) |*px| {
                cp.fp4rt(&x.p.compress, e, px.row(s.latr, D * 2), kv.poolRef(&px.slot.regions[l]), px.byRatio(Meta.dest, ratio), px.rows, D);
            }
        }
        e.barrier();
        if (fuse_kv_rope_fp4) {
            const o_fold = pipelines.fold;
            for (segs) |*px| {
                const keys = kv.keysRef(&px.slot.regions[l]);
                o_fold.ropeFp4Pack(
                    &x.p.fold,
                    e,
                    cv(o_fold.Ref, px.row(s.ikn, c.index_dim * 2)),
                    cv(o_fold.Ref, px.byRatio(Meta.cpos, ratio)),
                    cv(o_fold.Ref, table),
                    cv(o_fold.Ref, keys),
                    cv(o_fold.Ref, keys),
                    px.rows,
                    @intCast(x.tables.positions),
                    .{ .blocks = c.index_dim / 32, .blocks_per_head = 4, .rope_block_start = 2, .in_stride = c.index_dim, .code_row = 68, .scale_row = 68, .scale_off = c.index_dim / 2, .dest = cv(o_fold.Ref, px.byRatio(Meta.dest, ratio)) },
                );
            }
        } else {
            try g.rope(gp, e, s.ikn, s.ikr, cpos, table, R, 1, c.index_dim, @intCast(x.tables.positions));
            e.barrier();
            if (tab) |t| each.pack(x, e, ratio, t) else for (segs) |*px| {
                const keys = kv.keysRef(&px.slot.regions[l]);
                const p: cp.Pack = .{ .blocks = c.index_dim / 32, .in_stride = c.index_dim, .code_row = 68, .scale_row = 68, .scale_off = c.index_dim / 2, .dest = px.byRatio(Meta.dest, ratio) };
                cp.fp4pack(&x.p.compress, e, px.row(s.ikr, c.index_dim * 2), keys, keys, px.rows, p);
            }
        }
    }
    // R28.3 / R48.1: on SWA-only layers (`!ix_src and !kv_src`) when `wq_b + q_rope` is fused (either fp8_rows or nax64), nothing ran after line 104's barrier!
    if ((!fuse_wq_b_rope and !fuse_nax64_rope) or ix_src or kv_src) e.barrier();
    if (ix_src) try indexer.select(x, e, w, ratio, tab);
    // sparse attention over the window and the selected compressed rows, each slot's rows over its own state
    if (tab) |t| try each.attend(x, e, w, ratio, t) else for (segs) |*px| {
        const region = &px.slot.regions[l];
        const src = px.slot.source(c, l);
        const b: attn.Bind = .{
            .q = cv(attn.Ref, px.row(s.qrope, c.heads * D * 2)),
            .w = .{ .buf = region.window },
            .c = cv(attn.Ref, if (src) |r| kv.poolRef(r) else whole(region.window)),
            .i = cv(attn.Ref, px.row(s.sel, attn.max_selected * 4)),
            .m = cv(attn.Ref, px.metaRow(if (ratio > 0) Meta.attn_comp else Meta.attn_swa, 8)),
            .sk = cv(attn.Ref, w.sink),
            .cs = cv(attn.Ref, table),
            .o = cv(attn.Ref, px.row(s.o, c.heads * D * 2)),
        };
        if (x.p.sioq) |*nx| {
            // P1-04: Never run decode NAX MLA during prefill_batch or when DEC_NAX_PROJ is off (preserves Class A
            // `alone == batch`), and pass allow_a8=false so `--prompt-precision int8` never leaks A8 MLA into decode.
            if (!x.prefill_batch and nx.useDecNaxProj(px.rows) and nx.attn_dec_nax_min > 0 and px.rows >= nx.attn_dec_nax_min and D == 512) {
                pipelines.sioq.encodeL0Dsv41AttnPreRopeEx(
                    nx,
                    e,
                    px.row(s.qrope, c.heads * D * 2),
                    .{ .buf = region.window },
                    if (src) |r| kv.poolRef(r) else whole(region.window),
                    px.row(s.sel, attn.max_selected * 4),
                    px.metaRow(if (ratio > 0) Meta.attn_comp else Meta.attn_swa, 8),
                    w.sink,
                    table,
                    px.row(s.o, c.heads * D * 2),
                    px.rows,
                    c.heads,
                    attn.scale(),
                    false,
                    false,
                );
                continue;
            }
        }
        if (ratio == 0) {
            try attn.encodeDecodeSwa(&x.p.attn, e, b, .{ .rows = px.rows, .heads = c.heads, .out = .bf16 });
        } else {
            try attn.encodeDecodeComp(&x.p.attn, e, b, .{ .rows = px.rows, .heads = c.heads, .out = .bf16 }, px.keys(ratio));
        }
    }
    e.barrier();
    try output(x, e, w);
}

/// The KV source's compressor linears on hn (bf16 in the release): a bf16 latent at ratio 1, fp32 kv and gate above.
fn compressIn(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, ratio: u32) !void {
    const c = x.c;
    const s = x.s;
    const gp = &x.p.glue;
    if (ratio == 1) return g.mv(gp, e, s.hn, w.comp_wkv.?, s.lat, x.rows, c.hidden, c.head_dim, false);
    try g.mv(gp, e, s.hn, w.comp_wkv.?, s.cf, x.rows, c.hidden, c.head_dim, true);
    try g.mv(gp, e, s.hn, w.comp_wgate.?, s.cg, x.rows, c.hidden, c.head_dim, true);
}

/// The ratio-2 pool of each slot's rows over its carry into the latent, and the inputs kept to undo a draft row.
fn pool(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, segs: []const Ctx) void {
    const s = x.s;
    const gp = &x.p.glue;
    const D = x.c.head_dim;
    for (segs) |*px| {
        const region = &px.slot.regions[w.layer];
        const cf = px.row(s.cf, D * 4);
        const cg = px.row(s.cg, D * 4);
        cp.pool2(&x.p.compress, e, cf, cg, whole(region.carry.?), px.meta(Meta.pos), px.row(s.lat, D * 2), px.rows, D);
        // the inputs kept per row, so a rejected draft row's carry can be undone (kv.rewindCarry)
        if (region.inputs) |b| {
            g.scatter(gp, e, cf, whole(b), px.meta(Meta.iota), px.rows, D * 4, 1);
            g.scatter(gp, e, cg, plus(whole(b), pipelines.max_rows * D * 4), px.meta(Meta.iota), px.rows, D * 4, 1);
        }
    }
}

/// o [rows][heads][512]: act_quant per group, wo_a group by group (block-diagonal), act_quant, then wo_b.
pub fn output(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer) !void {
    const c = x.c;
    const s = x.s;
    const R = x.rows;
    const G = c.o_groups;
    const kg = c.heads / G * c.head_dim;
    const ol = c.o_lora;
    if (x.p.sioq != null) {
        // Round-22b 0-ULP invariant strided bypass: fp8_rows (915-950 GB/s at R=1..5) + fp8_tile (MMA at R=6..16) directly s.o -> s.ob -> s.aout (0 actq, 0 transpose, -2 barriers/layer!)
        const wg: weights.Fp8 = .{ .w = w.wo_a.w, .s = w.wo_a.s, .k = kg, .n = ol };
        try x.projBatch(e, s.o, wg, s.ob, false, .{
            .n = G,
            .x_row_stride = G * kg,
            .y_row_stride = G * ol,
            .xs = @as(i64, kg) * 2,
            .ws = @as(i64, ol) * kg,
            .ss = @as(i64, ol / 32) * (kg / 32),
            .ys = @as(i64, ol) * 2,
        });
        e.barrier();
        try x.proj(e, s.ob, w.wo_b, s.aout, false);
        return;
    }
    try f.actq(&x.p.fused, e, cv(f.Ref, s.o), cv(f.Ref, s.oq), g.Strides{ .k = kg, .nb = R, .na = G, .sa = kg, .sb = c.heads * c.head_dim, .ta = R * kg, .tb = kg });
    e.barrier();
    // wo_a's groups in one dispatch: group gi's input, weight rows, scales and output a fixed stride on
    const wg: weights.Fp8 = .{ .w = w.wo_a.w, .s = w.wo_a.s, .k = kg, .n = ol };
    try x.projBatch(e, s.oq, wg, s.oa, false, .{ .n = G, .xs = R * kg * 2, .ws = ol * kg, .ss = ol / 32 * (kg / 32), .ys = R * ol * 2 });
    e.barrier();
    try f.actq(&x.p.fused, e, cv(f.Ref, s.oa), cv(f.Ref, s.ob), g.Strides{ .k = ol, .nb = R, .na = G, .sa = R * ol, .sb = ol, .ta = ol, .tb = G * ol });
    e.barrier();
    try x.proj(e, s.ob, w.wo_b, s.aout, false);
}
