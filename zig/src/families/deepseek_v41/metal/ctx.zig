//! What a layer's encoders share in one launch: the config, kernels, buffers, the slot's state and the rows' geometry.
const std = @import("std");
const mtl = @import("metal");
const Config = @import("dsv41").config.Config;
const pipelines = @import("pipelines.zig");
const scratch = @import("scratch.zig");
const kv = @import("kv.zig");
const rope = @import("rope.zig");
const weights = @import("weights.zig");

pub const Ref = pipelines.glue.Ref;
const fp8 = pipelines.fp8;

/// One slot's rows of a launch: its state, first position and row count; rows follow in order from row `r0`.
pub const Seg = struct { slot: *const kv.Slot, p0: u32, r0: u32, n: u32 };
/// Maximum distinct slot segments in a single launch (bounds stack buffers for `Ctx.parts`).
pub const max_segs = 64;

pub const Ctx = struct {
    c: *const Config,
    p: *const pipelines.Pipelines,
    s: *const scratch.Scratch,
    slot: *const kv.Slot,
    tables: *const rope.Tables,
    /// the launch's first position and its row count (consecutive positions of one stream)
    p0: u32,
    rows: u32,
    /// rows of several slots, one segment each in row order (empty: the launch is one stream's `p0`, `rows`)
    segs: []const Seg = &.{},
    /// first row of this context inside the launch's buffers (nonzero only in a segment's context of `parts`)
    r0: u32 = 0,
    /// certified exact greedy head mode: 0 = full logits, 1 = certified greedy, 2 = certified greedy + scatter to `b.logits`
    cert_head: u2 = 0,
    /// R79.2: GPU radix top-K candidate count to extract directly into UMA after lm_head (0 = disabled, 1..72 = active)
    topk_cand_k: u32 = 0,
    /// R33.1: batch-size-invariant M5 NAX prefill path (0-ULP identical across rows = 1..448, alone == prefillMany)
    prefill_batch: bool = false,

    /// Total rows of the launch.
    pub fn total(x: *const Ctx) u32 {
        return if (x.segs.len == 0) x.rows else x.segs[x.segs.len - 1].r0 + x.segs[x.segs.len - 1].n;
    }

    /// The contexts of the slot-bound stages: one a segment, each over its rows only (just this one without segments).
    pub fn parts(x: *const Ctx, out: *[max_segs]Ctx) []const Ctx {
        if (x.segs.len == 0) {
            out[0] = x.*;
            return out[0..1];
        }
        std.debug.assert(x.segs.len <= max_segs);
        const n = @min(x.segs.len, max_segs);
        for (x.segs[0..n], 0..) |sg, i| {
            out[i] = x.*;
            out[i].slot = sg.slot;
            out[i].p0 = sg.p0;
            out[i].rows = sg.n;
            out[i].r0 = sg.r0;
            out[i].segs = &.{};
        }
        return out[0..n];
    }

    /// A row-indexed buffer at this context's first row, `bytes` a row.
    pub fn row(x: *const Ctx, r: Ref, bytes: usize) Ref {
        return plus(r, @as(usize, x.r0) * bytes);
    }

    /// The row records at Meta index `at`, `stride` entries a row, from this context's first row.
    pub fn metaRow(x: *const Ctx, at: usize, stride: usize) Ref {
        return x.s.metaAt(at + stride * x.r0);
    }

    /// A dense FP8 projection of the launch's rows: x [rows][k] bf16 to y [rows][n].
    pub fn proj(x: *const Ctx, e: mtl.ComputeEncoder, in: Ref, w: weights.Fp8, out: Ref, f32_out: bool) !void {
        try x.projBatch(e, in, w, out, f32_out, .{});
    }

    /// SIOQ v5 Metal 4.1 dense projection dispatch (L0 FP8/MXFP4, P1 ring128 3.00b, or P3 SWAR INT8).
    pub fn projSioq(x: *const Ctx, e: mtl.ComputeEncoder, in_half: Ref, w: weights.sioq_weights.TensorView, out_f32: Ref) !void {
        const nx = if (x.p.sioq) |*p| p else return error.UnsupportedFormat;
        switch (w.tier) {
            .native_fp8_e4m3 => pipelines.sioq.encodeL0Fp8(nx, e, in_half, w, out_f32, x.rows),
            .native_mxfp4 => pipelines.sioq.encodeL0Mxfp4(nx, e, in_half, w, out_f32, x.rows),
            .trellis_ring128 => pipelines.sioq.encodeRing128(nx, e, in_half, w, out_f32, x.rows),
            else => return error.UnsupportedFormat,
        }
    }

    /// `proj` over a batch of same-shape launches in one dispatch; the kernel by row count, a row's bits the same.
    pub fn projBatch(x: *const Ctx, e: mtl.ComputeEncoder, in: Ref, w: weights.Fp8, out: Ref, f32_out: bool, b: fp8.Batch) !void {
        if (x.prefill_batch) {
            if (x.p.sioq) |*nx| {
                if (nx.has_nax) {
                    pipelines.sioq.encodeL0Fp8Blk32PfBatch(nx, e, in, w.w, w.s, out, w.k, w.n, x.rows, f32_out, .{
                        .n = b.n,
                        .xs = b.xs,
                        .ws = b.ws,
                        .ss = b.ss,
                        .ys = b.ys,
                        .x_row_stride = b.x_row_stride,
                        .y_row_stride = b.y_row_stride,
                    });
                    return;
                }
            }
        }
        if (x.p.sioq) |*nx| {
            // R36.1 / R48.2 (`TF_DSV41_DEC_NAX_PROJ=1` for R>=1, or `TF_DSV41_DEC_HYBRID_NAX=1` for R>=5): M5 NAX dense FP8.
            if (nx.useDecNaxProj(x.rows) and w.n * b.n >= nx.dec_nax_min_n and w.k % 32 == 0 and w.n % 32 == 0) {
                pipelines.sioq.encodeL0Fp8Blk32Dec(nx, e, in, w.w, w.s, out, w.k, w.n, x.rows, f32_out, .{
                    .n = b.n,
                    .xs = b.xs,
                    .ws = b.ws,
                    .ss = b.ss,
                    .ys = b.ys,
                    .x_row_stride = b.x_row_stride,
                    .y_row_stride = b.y_row_stride,
                });
                return;
            }
        }
        const t = pipelines.fp8_tile;
        // Round-22b: fp8_rows (915-950 GB/s FP8_FOLD vector at R=1..5) + fp8_tile (simdgroup MMA at R=6..16) are 0-ULP bit-equal across ALL R=1..32!
        if (x.rows > 16) {
            const elem_bytes: usize = if (f32_out) 4 else 2;
            const xrs: usize = if (b.x_row_stride != 0) b.x_row_stride else w.k;
            const yrs: usize = if (b.y_row_stride != 0) b.y_row_stride else w.n;
            var r0: u32 = 0;
            while (r0 < x.rows) : (r0 += 16) {
                const sub_r = @min(@as(u32, 16), x.rows - r0);
                const sub_in = plus(in, @as(usize, r0) * xrs * 2);
                const sub_out = plus(out, @as(usize, r0) * yrs * elem_bytes);
                const tc_sub: t.Call = .{ .k = w.k, .n = w.n, .rows = sub_r, .out = if (f32_out) .f32 else .bf16 };
                if (t.takes(tc_sub, b.n)) {
                    try t.encode(&x.p.tile, e, cv(t.Ref, sub_in), cv(t.Ref, w.w), cv(t.Ref, w.s), cv(t.Ref, sub_out), tc_sub, .{ .n = b.n, .xs = b.xs, .ws = b.ws, .ss = b.ss, .ys = b.ys, .x_row_stride = b.x_row_stride, .y_row_stride = b.y_row_stride });
                } else {
                    const call_sub: fp8.Call = .{ .k = w.k, .n = w.n, .rows = sub_r, .split = fp8.splitOf(w.k), .out = if (f32_out) .f32 else .bf16 };
                    try fp8.encodeWhole(&x.p.fp8, e, cv(fp8.Ref, sub_in), cv(fp8.Ref, w.w), cv(fp8.Ref, w.s), cv(fp8.Ref, sub_out), call_sub, b);
                }
            }
            return;
        }
        const tc: t.Call = .{ .k = w.k, .n = w.n, .rows = x.rows, .out = if (f32_out) .f32 else .bf16 };
        if (t.takes(tc, b.n)) return t.encode(&x.p.tile, e, cv(t.Ref, in), cv(t.Ref, w.w), cv(t.Ref, w.s), cv(t.Ref, out), tc, .{ .n = b.n, .xs = b.xs, .ws = b.ws, .ss = b.ss, .ys = b.ys, .x_row_stride = b.x_row_stride, .y_row_stride = b.y_row_stride });
        const call: fp8.Call = .{ .k = w.k, .n = w.n, .rows = x.rows, .split = fp8.splitOf(w.k), .out = if (f32_out) .f32 else .bf16 };
        try fp8.encodeWhole(&x.p.fp8, e, cv(fp8.Ref, in), cv(fp8.Ref, w.w), cv(fp8.Ref, w.s), cv(fp8.Ref, out), call, b);
    }

    /// The row records of a compress ratio (1 or 2) at Meta index `base`.
    pub fn byRatio(x: *const Ctx, base: usize, ratio: u32) Ref {
        return x.s.metaAt(base + (ratio - 1) * pipelines.max_rows + x.r0);
    }

    pub fn meta(x: *const Ctx, at: usize) Ref {
        return x.s.metaAt(at + x.r0);
    }

    pub fn table(x: *const Ctx, layer: u32) Ref {
        return .{ .buf = x.tables.of(if (x.c.compressRatio(layer) > 0) .compressed else .window) };
    }

    /// Keys the launch's last row reaches at a compress ratio.
    pub fn keys(x: *const Ctx, ratio: u32) u32 {
        return (x.p0 + x.rows) / ratio;
    }
};

/// A buffer place as another helper's Ref type.
pub fn cv(comptime T: type, r: Ref) T {
    return .{ .buf = r.buf, .off = r.off };
}

/// A buffer at an offset from a place.
pub fn plus(r: Ref, bytes: usize) Ref {
    return .{ .buf = r.buf, .off = r.off + bytes };
}

pub fn whole(b: mtl.Buffer) Ref {
    return .{ .buf = b };
}

test "a launch's keys follow its last row" {
    const c: Config = .{};
    var x: Ctx = undefined;
    x.c = &c;
    x.p0 = 9;
    x.rows = 4;
    try std.testing.expectEqual(@as(u32, 13), x.keys(1));
    try std.testing.expectEqual(@as(u32, 6), x.keys(2));
}
