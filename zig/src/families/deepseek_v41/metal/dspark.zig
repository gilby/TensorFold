//! The DSpark drafter on Metal: per-slot key rings, main rows absorbed from the taps, blocks of drafts proposed.
const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const ctx_ = @import("ctx.zig");
const kv = @import("kv.zig");
const rope = @import("rope.zig");
const scratch = @import("scratch.zig");
const weights = @import("weights.zig");
const pipelines = @import("pipelines.zig");
const layer = @import("layer.zig");
const forward = @import("forward.zig");
const plan_ = @import("dspark_plan.zig");
const dw = @import("dspark_weights.zig");
const st = @import("dspark_stage.zig");
const undo_ = @import("dspark_undo.zig");
const mkv = @import("markov.zig");
const picks_ = @import("early_picks.zig");
const round_prof = @import("round_prof.zig");

const Config = host.config.Config;
const Params = host.dspark.Params;
const Ctx = ctx_.Ctx;
const Ref = ctx_.Ref;
const R = pipelines.max_rows;

pub const Weights = dw.Weights;
pub const dspark_head = @import("dspark_head.zig");
pub const loadWeights = dw.load;
pub const loadWeightsWithSioq = dw.loadWithSioq;
pub const Run = plan_.Run;

pub const Error = error{ Slots, NotAPrefix, DuplicateSlot, BadOutput, PastLimit, NoDspark };

/// A slot's committed rows from the target: bf16 [rows][targets * hidden] at `off` of `buf` (the slot's taps).
pub const Taps = struct { buf: mtl.Buffer, off: usize = 0, rows: u32 };

/// R35.1: One slot's ingest request for multi-slot batched ingest (`Pass.ingestManyQueued`).
pub const IngestItem = struct { slot: u32, start: u64, taps: Taps, rows: []const u32 };

/// R35.2: Optional Markov shortlist coverage diagnostic counters (`TF_DSV41_MARKOV_DIAG=1`).
const MarkovDiag = struct {
    enabled: bool = false,
    total: u64 = 0,
    top64: u64 = 0,
    top128: u64 = 0,
    top256: u64 = 0,
    top512: u64 = 0,
    top1024: u64 = 0,

    fn init() MarkovDiag {
        const raw = std.c.getenv("TF_DSV41_MARKOV_DIAG") orelse return .{};
        const s = std.mem.span(raw);
        return .{ .enabled = s.len > 0 and !std.mem.eql(u8, s, "0") };
    }

    fn record(d: *MarkovDiag, row_logits: []const f32, tok: u32) void {
        if (!d.enabled or tok >= row_logits.len) return;
        const v_tok = row_logits[tok];
        var higher: u32 = 0;
        for (row_logits, 0..) |v, id| {
            if (v > v_tok or (v == v_tok and id < tok)) {
                higher += 1;
                if (higher >= 1024) break;
            }
        }
        d.total += 1;
        if (higher < 64) d.top64 += 1;
        if (higher < 128) d.top128 += 1;
        if (higher < 256) d.top256 += 1;
        if (higher < 512) d.top512 += 1;
        if (higher < 1024) d.top1024 += 1;
        if (d.total % 500 == 0) d.report();
    }

    fn report(d: *const MarkovDiag) void {
        if (!d.enabled or d.total == 0) return;
        const f = @as(f64, @floatFromInt(d.total));
        std.log.info("dspark markov shortlist diag (n={d}): top64={d:.2}% top128={d:.2}% top256={d:.2}% top512={d:.2}% top1024={d:.2}%", .{
            d.total,
            100.0 * @as(f64, @floatFromInt(d.top64)) / f,
            100.0 * @as(f64, @floatFromInt(d.top128)) / f,
            100.0 * @as(f64, @floatFromInt(d.top256)) / f,
            100.0 * @as(f64, @floatFromInt(d.top512)) / f,
            100.0 * @as(f64, @floatFromInt(d.top1024)) / f,
        });
    }
};

/// One slot of a pass: its anchor (the pending token) at `start` and the keyed draft parameters.
pub const Ask = struct { slot: u32, anchor: u32, start: u64, params: Params };

/// One slot's results: `block` drafts and confidences; `cand` and `base` (candidate ids, base logits) for trees.
pub const Proposal = struct { drafts: []u32, conf: []f32, cand: ?[]i32 = null, base: ?[]f32 = null };

/// A launch prepared for a group of asks: its rows (`n` an ask) and their positions; the records in the plan buffer.
pub const Launch = struct {
    rows: u32,
    n: u32,
    asks: []const Ask,
    /// asks whose chain runs on the GPU behind the head (the whole vocabulary; greedy, or keyed rows the host races)
    gpu: bool = false,
    at: [R]u32 = undefined,
};

pub const Options = struct {
    /// slots with rings
    slots: u32,
    /// candidates a draft row keeps from its base logits (the Markov bias is added to these only)
    candidates: u32 = 64,
    /// the drafts of a pass for a slot whose last window verified fewer (0: every pass makes the config's block)
    narrow: u32 = 0,
    /// chains on the GPU over the whole vocabulary (the release's rule) in place of the candidates' chain
    gpu_chain: bool = false,
};

/// The GPU chain's kernels, the heads' tables on the device and its results.
const Chain = struct {
    p: mkv.Pipelines,
    t: mkv.Tables,
    o: mkv.Out,

    fn init(device: mtl.Device, m: host.dspark.Markov) !Chain {
        var p = try mkv.Pipelines.load(device, m.rank);
        errdefer p.deinit();
        var t = try mkv.Tables.init(device, m.w1, m.w2, m.conf.?);
        errdefer t.deinit();
        return .{ .p = p, .t = t, .o = try mkv.Out.init(device) };
    }

    fn deinit(ch: *Chain) void {
        ch.p.deinit();
        ch.t.deinit();
        ch.o.deinit();
    }
};

/// The drafter's state and working buffers; the config, kernels, scratch, rope tables and heads are borrowed.
pub const Pass = struct {
    a: std.mem.Allocator,
    c: *const Config,
    p: *const pipelines.Pipelines,
    s: *const scratch.Scratch,
    tables: *const rope.Tables,
    top: *const weights.Top,
    w: *const Weights,
    device: mtl.Device,
    queue: mtl.Queue,
    opt: Options,
    /// TF_DSV41_ROUND_PROF: where the passes book their times (null: no clock reads)
    prof: ?*round_prof.RoundProf = null,
    b: forward.Bufs,
    plan: plan_.Plan,
    /// act_quant of the taps rows [16][targets * hidden]
    quant: mtl.Buffer,
    /// one ring buffer a stage: [slots][window + block][head_dim] bf16
    rings: []mtl.Buffer,
    runs: []Run,
    /// each slot's last window verified `narrow` drafts or more (its passes make the whole block)
    wide: []bool,
    /// each slot's ring rows its last ingest overwrote (put back when a commit cuts that ingest's window)
    undo: undo_.Undo,
    /// the context-free slot the layer encoders' Ctx names (the drafter reads its own rings)
    noslot: kv.Slot,
    /// the drafter's weights and buffers held resident on the queue (null: no residency sets on this OS)
    resident: ?mtl.ResidencySet = null,
    /// command buffers committed and not yet waited for (`settle` waits), in commit order
    queued: [4]?mtl.CommandBuffer = @splat(null),
    timing: [4]?Timing = @splat(null),
    /// a pass queued by `begin` that `collect` finishes
    begun: ?Begun = null,
    /// chains on the GPU (Options.gpu_chain, with a confidence head of a rank the kernels take)
    mk: ?Chain = null,
    /// R35.2: optional Markov shortlist coverage diagnostic (`TF_DSV41_MARKOV_DIAG=1`)
    mk_diag: MarkovDiag = .{},

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, c: *const Config, p: *const pipelines.Pipelines, s: *const scratch.Scratch, tables: *const rope.Tables, top: *const weights.Top, w: *const Weights, opt: Options) !*Pass {
        if (c.mtp_layers == 0 or p.route_dspark == null or w.stages.len != c.mtp_layers) return error.NoDspark;
        if (opt.slots == 0 or c.dspark_block == 0 or c.dspark_block > R or opt.candidates == 0) return error.Slots;
        const x = try a.create(Pass);
        errdefer a.destroy(x);
        x.* = .{ .a = a, .c = c, .p = p, .s = s, .tables = tables, .top = top, .w = w, .device = device, .queue = queue, .opt = opt, .b = undefined, .plan = undefined, .quant = undefined, .rings = undefined, .runs = undefined, .wide = undefined, .undo = undefined, .noslot = .{ .regions = &.{}, .limit = 0, .a = a }, .mk_diag = MarkovDiag.init() };
        x.b = try forward.Bufs.init(device, c);
        errdefer x.b.deinit();
        x.plan = try plan_.Plan.init(device);
        errdefer x.plan.deinit();
        x.quant = try device.buffer(@as(usize, R) * c.dspark_targets.len * c.hidden * 2, mtl.ResourceOptions.shared);
        errdefer x.quant.deinit();
        x.rings = try a.alloc(mtl.Buffer, c.mtp_layers);
        errdefer a.free(x.rings);
        var made: usize = 0;
        errdefer for (x.rings[0..made]) |r| r.deinit();
        const bytes = @as(usize, opt.slots) * plan_.poolRows(c) * c.head_dim * 2;
        for (x.rings) |*r| {
            r.* = try device.buffer(bytes, mtl.ResourceOptions.shared);
            @memset(r.contents()[0..bytes], 0);
            made += 1;
        }
        x.runs = try a.alloc(Run, opt.slots);
        errdefer a.free(x.runs);
        @memset(x.runs, .{});
        x.wide = try a.alloc(bool, opt.slots);
        errdefer a.free(x.wide);
        @memset(x.wide, false);
        x.undo = try undo_.Undo.init(a, c, x.rings, opt.slots);
        errdefer x.undo.deinit();
        if (opt.gpu_chain and w.conf != null and mkv.takes(c.dspark_markov_rank)) x.mk = try Chain.init(device, w.markov(c));
        x.resident = x.holdResident();
        return x;
    }

    /// Every buffer a pass binds, resident in one set on the queue (outside one, an ingest waited up to 0.6 s).
    fn holdResident(x: *const Pass) ?mtl.ResidencySet {
        const set = x.device.residencySet(64) catch return null;
        for (x.rings) |r| set.add(r);
        for ([_]mtl.Buffer{ x.quant, x.plan.buf, x.b.buf, x.w.arena }) |b| set.add(b);
        for (x.w.stages) |*l| {
            set.add(l.arena);
            set.add(l.table);
            for (l.backing()) |b| set.add(b);
        }
        if (x.w.head) |h| set.add(h.buf);
        if (x.w.fp4_head) |fh| set.add(fh.buf);
        if (x.top.fp4_buf) |fb| set.add(fb);
        if (x.top.fp4_w) |fw| set.add(fw.buf);
        if (x.top.fp4_s) |fs| set.add(fs.buf);
        if (x.mk) |*m| for ([_]mtl.Buffer{ m.t.buf, m.o.buf }) |b| set.add(b);
        set.commit();
        set.requestResidency();
        x.queue.addResidencySet(set);
        std.log.info("dsv41 drafter: {d:.1} GiB kept resident in its own set", .{mtl.ResidencySet.gibs(set.allocatedSize())});
        return set;
    }

    pub fn deinit(x: *Pass) void {
        x.mk_diag.report();
        x.settle() catch {};
        if (x.resident) |set| {
            x.queue.removeResidencySet(set);
            set.deinit();
        }
        x.undo.deinit();
        if (x.mk) |*m| m.deinit();
        for (x.rings) |r| r.deinit();
        x.a.free(x.rings);
        x.a.free(x.runs);
        x.a.free(x.wide);
        x.quant.deinit();
        x.plan.deinit();
        x.b.deinit();
        x.a.destroy(x);
    }

    /// The launch context of `rows` rows (the drafter reads its own rings, so no slot and no first position).
    pub fn ctx(x: *const Pass, rows: u32) Ctx {
        return .{ .c = x.c, .p = x.p, .s = x.s, .slot = &x.noslot, .tables = x.tables, .p0 = 0, .rows = rows };
    }

    /// The heads the family's chain and trees read.
    pub fn markov(x: *const Pass) host.dspark.Markov {
        return x.w.markov(x.c);
    }

    /// After a slot's verify window of `rows`: whether its next passes make the whole block or the narrow one.
    pub fn note(x: *Pass, slot: u32, rows: u32) void {
        if (slot < x.wide.len) x.wide[slot] = rows > x.opt.narrow;
    }

    /// The drafts a pass makes for a slot: the whole block after a wide window, else the narrow one.
    pub fn blockOf(x: *const Pass, slot: u32) u32 {
        if (x.opt.narrow == 0 or x.opt.narrow >= x.c.dspark_block) return x.c.dspark_block;
        return if (slot < x.wide.len and x.wide[slot]) x.c.dspark_block else x.opt.narrow;
    }

    /// The drafts a pass makes for these asks: `@max` when `asks.len >= 4` and unified rows `<= 64` (R77.1a:
    /// avoids 2x serial DSpark weight sweeps at c=4..8, +13.3% structured c=8 / +7.8% c=8 GM!), else `@min`.
    pub fn blockFor(x: *const Pass, asks: []const Ask) u32 {
        if (asks.len >= 4) {
            const split_narrow = if (std.c.getenv("TF_DSV41_DSPARK_SPLIT_NARROW")) |v| v[0] != '0' else false;
            if (!split_narrow) {
                var n: u32 = 1;
                for (asks) |a| n = @max(n, x.blockOf(a.slot));
                n = @min(n, x.c.dspark_block);
                if (asks.len * n <= 64) return n;
            }
        }
        var n = x.c.dspark_block;
        for (asks) |a| n = @min(n, x.blockOf(a.slot));
        return n;
    }

    /// A new request on the slot: its context restarts at position 0.
    pub fn reset(x: *Pass, slot: u32) void {
        if (slot < x.runs.len) x.runs[slot] = .{};
        if (slot < x.wide.len) x.wide[slot] = false;
        x.undo.forget(slot);
    }

    /// The slot's context restarts after `at` (rows that are not on the device).
    pub fn restart(x: *Pass, slot: u32, at: u64) void {
        if (slot < x.runs.len) x.runs[slot] = .{ .first = at, .end = at };
        x.undo.forget(slot);
    }

    /// Timing attached to a queued command buffer until its existing wait.
    const Timing = struct { start: u64, events: [2]round_prof.Event };

    /// The buffer is committed and kept for `settle` (the queue runs buffers in order).
    fn queue1(x: *Pass, comptime F: type, f: F, kind: mtl.DispatchType, events: [2]round_prof.Event) !void {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const t0 = if (x.prof) |q| q.clock() else 0;
        const cb = x.queue.commandBuffer();
        const e = cb.compute(kind);
        f.encode(e) catch |err| {
            e.end();
            return err;
        };
        e.end();
        try x.hold(cb, if (x.prof != null) .{ .start = t0, .events = events } else null);
    }

    /// Commits `cb` and keeps it until `settle` (a full list is settled first).
    fn hold(x: *Pass, cb: mtl.CommandBuffer, timing: ?Timing) !void {
        if (x.queued[x.queued.len - 1] != null) try x.settle();
        cb.commit();
        for (&x.queued, &x.timing) |*q, *tm| if (q.* == null) {
            tm.* = timing;
            q.* = cb.retain();
            return;
        };
        unreachable;
    }

    /// Waits for every queued command buffer (the last one: the queue runs them in order) and checks each.
    pub fn settle(x: *Pass) !void {
        var last: ?mtl.CommandBuffer = null;
        for (x.queued) |q| if (q) |cb| {
            last = cb;
        };
        if (last) |cb| cb.wait();
        var failed = false;
        for (&x.queued, &x.timing) |*q, *tm| if (q.*) |cb| {
            if (tm.*) |t| {
                const p = x.prof.?;
                p.event(t.events[0], p.clock() -| t.start);
                p.event(t.events[1], round_prof.secondsNs(cb.gpuSeconds()));
            }
            if (cb.failure()) |msg| {
                std.debug.print("dspark command buffer failed: {s}\n", .{msg});
                failed = true;
            }
            cb.release();
            q.* = null;
            tm.* = null;
        };
        if (failed) return error.CommandBufferFailed;
    }

    // ingest -------------------------------------------------------------------------------------------------------

    /// Committed rows into the slot's rings: `taps` rows `rows[i]` (a contiguous run) land at positions start + i.
    pub fn ingest(x: *Pass, slot: u32, start: u64, taps: Taps, rows: []const u32) !void {
        try x.ingestQueued(slot, start, taps, rows);
        try x.settle();
    }

    /// R35.1: Batched multi-slot ingest into the drafter rings in ONE command buffer (one `settle`, GPU blit into
    /// `x.quant` staging buffer, and ONE batched `st.ingest` reading `main_proj` + `wkv` once across all seats!).
    pub fn ingestManyQueued(x: *Pass, items: []const IngestItem) !void {
        if (items.len == 0) return;
        if (items.len == 1 or x.p.sioq == null) {
            for (items) |it| try x.ingestQueued(it.slot, it.start, it.taps, it.rows);
            return;
        }
        // Env kill-switch for A/B benchmarking (`TF_DSV41_DSPARK_INGEST_BATCH=0`).
        const disable_batch = if (std.c.getenv("TF_DSV41_DSPARK_INGEST_BATCH")) |v| std.mem.eql(u8, std.mem.span(v), "0") else false;
        if (disable_batch) {
            for (items) |it| try x.ingestQueued(it.slot, it.start, it.taps, it.rows);
            return;
        }
        const row_bytes = x.c.dspark_targets.len * x.c.hidden * 2;
        var idx: usize = 0;
        while (idx < items.len) {
            const first = items[idx];
            if (first.slot >= x.runs.len) return error.Slots;
            if (first.rows.len == 0) {
                idx += 1;
                continue;
            }
            const sp0 = ingestSpan(first.rows.len, x.c.window);
            if (sp0.count > R) {
                try x.ingestQueued(first.slot, first.start, first.taps, first.rows);
                idx += 1;
                continue;
            }
            // Pack consecutive items with distinct slots and total rows <= R into one GPU command buffer.
            var seen_mask: u64 = 0;
            var batch_end: usize = idx;
            var total_rows: u32 = 0;
            while (batch_end < items.len) : (batch_end += 1) {
                const it = items[batch_end];
                if (it.slot >= x.runs.len) return error.Slots;
                if (it.rows.len == 0) continue;
                for (it.rows, 0..) |r, i| if (r != it.rows[0] + i) return error.NotAPrefix;
                if (it.rows[it.rows.len - 1] >= it.taps.rows) return error.NotAPrefix;
                const sp = ingestSpan(it.rows.len, x.c.window);
                if (it.start + sp.skip + sp.count > x.tables.positions) return error.PastLimit;
                if (sp.count > R) break;
                const slot_bit: u64 = if (it.slot < 64) (@as(u64, 1) << @intCast(it.slot)) else 0;
                if (slot_bit == 0 or (seen_mask & slot_bit) != 0) break;
                if (total_rows + @as(u32, @intCast(sp.count)) > R) break;
                seen_mask |= slot_bit;
                total_rows += @intCast(sp.count);
            }
            if (batch_end == idx) {
                try x.ingestQueued(first.slot, first.start, first.taps, first.rows);
                idx += 1;
                continue;
            }
            const sub = items[idx..batch_end];
            if (sub.len == 1) {
                try x.ingestQueued(sub[0].slot, sub[0].start, sub[0].taps, sub[0].rows);
                idx = batch_end;
                continue;
            }
            // One settle for the entire multi-seat batch, save undo, write combined plan, blit taps -> quant, one st.ingest!
            try x.settle();
            var row_off: u32 = 0;
            for (sub) |it| {
                if (it.rows.len == 0) continue;
                const sp = ingestSpan(it.rows.len, x.c.window);
                const keep: u32 = @intCast(sp.count);
                x.undo.settle(it.slot, it.start + it.rows.len);
                x.undo.save(it.slot, it.start + sp.skip, keep);
                try x.plan.writeIngestAt(x.c, row_off, it.slot, it.start + sp.skip, keep);
                row_off += keep;
            }
            const refs = x.plan.ingestRefs();
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const t0 = if (x.prof) |q| q.clock() else 0;
            const cb = x.queue.commandBuffer();
            const bl = cb.blit();
            var dst_row: usize = 0;
            for (sub) |it| {
                if (it.rows.len == 0) continue;
                const sp = ingestSpan(it.rows.len, x.c.window);
                const src_row: usize = it.rows[sp.skip];
                bl.copy(it.taps.buf, it.taps.off + src_row * row_bytes, x.quant, dst_row * row_bytes, sp.count * row_bytes);
                dst_row += sp.count;
            }
            bl.end();
            const e = cb.compute(.concurrent);
            const cx = x.ctx(total_rows);
            st.ingest(&cx, e, x.w, .{ .buf = x.quant }, .{ .buf = x.quant }, x.rings, refs.pos, refs.dest) catch |err| {
                e.end();
                return err;
            };
            e.end();
            try x.hold(cb, if (x.prof != null) .{ .start = t0, .events = .{ .ingest_wall, .ingest_gpu } } else null);
            for (sub) |it| {
                if (it.rows.len == 0) continue;
                const sp = ingestSpan(it.rows.len, x.c.window);
                x.runs[it.slot].land(it.start + sp.skip, sp.count);
            }
            idx = batch_end;
        }
    }

    /// `ingest` whose last launch is left queued (`settle` waits); the taps must stay as they are until then.
    pub fn ingestQueued(x: *Pass, slot: u32, start: u64, taps: Taps, rows: []const u32) !void {
        if (slot >= x.runs.len) return error.Slots;
        if (rows.len == 0) return;
        for (rows, 0..) |r, i| if (r != rows[0] + i) return error.NotAPrefix;
        if (rows[rows.len - 1] >= taps.rows) return error.NotAPrefix;
        // older rows than the window are never read
        const sp = ingestSpan(rows.len, x.c.window);
        const keep = sp.count;
        const skip = sp.skip;
        // the rings as the GPU leaves them: a cut window's rows from this ingest's end put back, its own rows kept
        try x.settle();
        x.undo.settle(slot, start + rows.len);
        x.undo.save(slot, start + skip, @intCast(keep));
        var at: usize = 0;
        while (at < keep) : (at += R) {
            const n: u32 = @intCast(@min(R, keep - at));
            const row0: usize = rows[skip] + at;
            try x.ingestRows(slot, start + skip + at, taps, row0, n);
        }
        x.runs[slot].land(start + skip, keep);
    }

    /// `n` main rows from taps row `row0`, landing at `start` (queued; a queued ingest still reads the plan's rows).
    fn ingestRows(x: *Pass, slot: u32, start: u64, taps: Taps, row0: usize, n: u32) !void {
        if (start + n > x.tables.positions) return error.PastLimit;
        try x.settle();
        try x.plan.writeIngest(x.c, slot, start, n);
        const row_bytes = x.c.dspark_targets.len * x.c.hidden * 2;
        const refs = x.plan.ingestRefs();
        const job = struct {
            x: *const Pass,
            n: u32,
            taps: Ref,
            refs: @TypeOf(refs),
            fn encode(j: @This(), e: mtl.ComputeEncoder) !void {
                const cx = j.x.ctx(j.n);
                try st.ingest(&cx, e, j.x.w, j.taps, .{ .buf = j.x.quant }, j.x.rings, j.refs.pos, j.refs.dest);
            }
        };
        try x.queue1(job, .{ .x = x, .n = n, .taps = .{ .buf = taps.buf, .off = taps.off + row0 * row_bytes }, .refs = refs }, .concurrent, .{ .ingest_wall, .ingest_gpu });
    }

    /// The ingest's encoders for `n` rows of `taps` (from its first row) with the plan's ingest rows, in `e` (serial).
    pub fn encodeIngest(x: *const Pass, e: mtl.ComputeEncoder, taps: Taps, n: u32) !void {
        const cx = x.ctx(n);
        const refs = x.plan.ingestRefs();
        try st.ingest(&cx, e, x.w, .{ .buf = taps.buf, .off = taps.off }, .{ .buf = x.quant }, x.rings, refs.pos, refs.dest);
    }

    // propose ------------------------------------------------------------------------------------------------------

    /// Whether an ask's drafts can be drawn by the full-vocab GPU Markov chain: greedy (`!p.sampled` or `top_k == 1`),
    /// or keyed (`raced` or `racedEarly` for `top_k > 1`, where full-vocab Markov bigram scoring beats pre-Markov
    /// top-64 truncation by +5.1% acceptance while target verification stays 100% lossless, KL = 0.0).
    pub fn drawsOnGpu(x: *const Pass, p: Params) bool {
        return x.mk != null and (!p.sampled or p.top_k == 1 or picks_.racedEarly(p.sampling().?, x.c.vocab));
    }

    /// The most slots a launch carries (rows are limited to 16).
    pub fn group(x: *const Pass) u32 {
        return @max(1, R / x.c.dspark_block);
    }

    /// The plan and the block ids of a launch for these asks (at most `group`, distinct slots).
    pub fn prepare(x: *Pass, asks: []const Ask) !Launch {
        const n = x.blockFor(asks);
        if (asks.len == 0 or asks.len > x.group()) return error.Slots;
        var l: Launch = .{ .rows = @intCast(asks.len * n), .n = n, .asks = asks, .gpu = x.mk != null };
        for (asks) |a| l.gpu = l.gpu and x.drawsOnGpu(a.params);
        if (l.gpu) for (asks, x.mk.?.o.asks()[0..asks.len]) |a, *k| {
            k.* = askOf(a.params);
        };
        for (asks) |a| if (a.slot < x.runs.len and x.undo.pending(a.slot, a.start)) try x.settle();
        const ids: []u32 = @alignCast(std.mem.bytesAsSlice(u32, x.b.bytes(x.b.ids, 4 * l.rows)));
        for (asks, 0..) |a, j| {
            if (a.slot >= x.runs.len) return error.Slots;
            // a block reads the context before it: rows a cut window's ingest wrote from its start on put back
            x.undo.settle(a.slot, a.start);
            x.runs[a.slot].cut(a.start);
            for (asks[0..j]) |o| if (o.slot == a.slot) return error.DuplicateSlot;
            if (a.start + n > x.tables.positions or a.anchor >= x.c.vocab) return error.PastLimit;
            try x.plan.writeBlock(x.c, @intCast(j), a.slot, a.start, x.runs[a.slot], n);
            host.dspark.blockIds(.{ .block = n, .noise = x.c.dspark_noise_token }, a.anchor, ids[j * n ..][0..n]);
            for (0..n) |i| l.at[j * n + i] = @intCast(a.start + i);
        }
        return l;
    }

    pub fn rowsOf(x: *const Pass) st.Rows {
        const refs = x.plan.refs();
        return .{ .pos = refs.pos, .dest = refs.dest, .meta = refs.meta, .sel = refs.sel };
    }

    /// The stage's input and output streams: stage i reads streams[i % 2], writes the other.
    pub fn io(x: *const Pass, i: usize) layer.Io {
        const a = i % 2;
        return .{ .x = x.b.streams[a], .pre = x.b.pres[a], .x_out = x.b.streams[1 - a], .pre_out = x.b.pres[1 - a] };
    }

    pub fn encodeEmbed(x: *const Pass, e: mtl.ComputeEncoder, l: *const Launch) !void {
        const cx = x.ctx(l.rows);
        try st.embed(&cx, e, x.top, &x.b);
    }

    pub fn encodeStage(x: *const Pass, e: mtl.ComputeEncoder, l: *const Launch, i: usize) !void {
        const cx = x.ctx(l.rows);
        try st.stage(&cx, e, &x.w.stages[i], x.io(i), x.rings[i], x.rowsOf());
    }

    pub fn encodeHead(x: *const Pass, e: mtl.ComputeEncoder, l: *const Launch) !void {
        const cx = x.ctx(l.rows);
        try st.head(&cx, e, x.top, x.w, &x.b);
    }

    /// The whole launch: embed, every stage, the head, a barrier wherever a step reads the one before (concurrent).
    pub fn encodeAll(x: *const Pass, e: mtl.ComputeEncoder, l: *const Launch) !void {
        try x.encodeEmbed(e, l);
        e.barrier();
        const cx = x.ctx(l.rows);
        const fuse_next = x.p.sioq != null and layer.isWide(x.c.hidden);
        const rows_of = x.rowsOf();
        for (0..x.w.stages.len) |i| {
            var sio = x.io(i);
            if (fuse_next) {
                if (i > 0) sio.pre_done = true;
                if (i + 1 < x.w.stages.len) {
                    sio.next_norm = .{ .pre = sio.pre_out, .w = x.w.stages[i + 1].attn_norm, .hn = x.s.hn };
                }
            }
            try st.stage(&cx, e, &x.w.stages[i], sio, x.rings[i], rows_of);
        }
        try x.encodeHead(e, l);
        if (!l.gpu) {
            // R70.1a: GPU exact top-K (K <= 64) candidate extractor eliminates the 41 MiB/round serial CPU logit scan on sampled top_k/top_p streams!
            const use_gpu_cand = if (std.c.getenv("TF_DSV41_GPU_CAND")) |v| v[0] != '0' else true;
            if (use_gpu_cand and x.opt.candidates <= mkv.Out.cand_max_k) {
                if (x.mk) |*m| {
                    e.barrier();
                    mkv.encodeCandTop64(&m.p, e, &m.o, ctx_.cv(mkv.Ref, x.b.logits), x.c.vocab, l.rows, @min(x.opt.candidates, x.c.vocab));
                }
            }
            return;
        }
        const m = &(x.mk orelse return error.NoGpuChain);
        const n = l.n;
        e.barrier();
        mkv.encode(&m.p, e, &m.t, &m.o, ctx_.cv(mkv.Ref, x.b.logits), ctx_.cv(mkv.Ref, x.b.hf), ctx_.cv(mkv.Ref, x.b.ids), x.c.vocab, x.c.hidden, l.rows / n, n);
    }

    /// Candidates and the Markov chain over a launch's head outputs, each ask's results into `out` (its order).
    pub fn finish(x: *Pass, l: *const Launch, out: []Proposal) !void {
        const start = if (x.prof) |p| p.clock() else 0;
        defer if (x.prof) |p| p.event(.finish, p.clock() -| start);
        const n: usize = l.n;
        const B: usize = x.c.dspark_block;
        const k: usize = @min(x.opt.candidates, x.c.vocab);
        const D: usize = x.c.hidden;
        const V: usize = x.c.vocab;
        if (out.len != l.asks.len) return error.BadOutput;
        var arena = std.heap.ArenaAllocator.init(x.a);
        defer arena.deinit();
        const sa = arena.allocator();
        const logits = x.b.logitsOf(x.c, l.rows);
        const hf: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, x.b.bytes(x.b.hf, 2 * l.rows * D)));
        const cand = try sa.alloc(i32, l.rows * k);
        const base = try sa.alloc(f32, l.rows * k);
        const hid = try sa.alloc(f32, n * D);
        const mk = x.markov();
        if (l.gpu) return x.finishGpu(l, out, logits, k, cand, base);
        const use_gpu_cand = (if (std.c.getenv("TF_DSV41_GPU_CAND")) |v| v[0] != '0' else true) and x.opt.candidates <= mkv.Out.cand_max_k and x.mk != null;
        if (use_gpu_cand) {
            const m = &x.mk.?;
            const g_ids = m.o.candIds(l.rows, k);
            const g_vals = m.o.candVals(l.rows, k);
            const g_ok = m.o.candOk(l.rows);
            for (0..l.rows) |r| {
                if (g_ok[r] != 0) {
                    @memcpy(cand[r * k ..][0..k], g_ids[r * k ..][0..k]);
                    @memcpy(base[r * k ..][0..k], g_vals[r * k ..][0..k]);
                } else {
                    try host.dspark.candidates(sa, logits[r * V ..][0..V], 0, cand[r * k ..][0..k], base[r * k ..][0..k]);
                }
            }
        } else {
            try host.dspark.candidateRows(logits, V, k, cand, base);
        }
        for (l.asks, out, 0..) |a, *o, j| {
            if (o.drafts.len != B or o.conf.len != B) return error.BadOutput;
            const cd = cand[j * n * k ..][0 .. n * k];
            const cv = base[j * n * k ..][0 .. n * k];
            for (hid[0 .. n * D], hf[j * n * D ..][0 .. n * D]) |*h, v| h.* = host.dspark.bf16(v);
            try host.dspark.chain(sa, mk, cd, cv, k, a.anchor, a.params, if (mk.conf != null) hid[0 .. n * D] else null, o.drafts[0..n], o.conf[0..n]);
            // a narrow pass's missing drafts never land: no confidence, so no depth verifies them
            @memset(o.drafts[n..], o.drafts[n - 1]);
            @memset(o.conf[n..], 0);
            if (o.cand) |t| {
                if (t.len != B * k) return error.BadOutput;
                @memcpy(t[0..cd.len], cd);
                @memset(t[cd.len..], -1);
            }
            if (o.base) |t| {
                if (t.len != B * k) return error.BadOutput;
                @memcpy(t[0..cv.len], cv);
                @memset(t[cv.len..], -std.math.inf(f32));
            }
        }
    }

    /// A GPU chain's results: each ask's drafts and confidences as its kernels left them; candidates only for trees.
    fn finishGpu(x: *Pass, l: *const Launch, out: []Proposal, logits: []const f32, k: usize, cand: []i32, base: []f32) !void {
        const n: usize = l.n;
        const B: usize = x.c.dspark_block;
        const m = &x.mk.?;
        const drafts = m.o.drafts(l.rows);
        const conf = m.o.conf(l.rows);
        for (out, 0..) |*o, j| {
            if (o.drafts.len != B or o.conf.len != B) return error.BadOutput;
            @memcpy(o.drafts[0..n], drafts[j * n ..][0..n]);
            @memcpy(o.conf[0..n], conf[j * n ..][0..n]);
            @memset(o.drafts[n..], o.drafts[n - 1]);
            @memset(o.conf[n..], 0);
            if (x.mk_diag.enabled) {
                for (0..n) |i| {
                    const row_idx = j * n + i;
                    x.mk_diag.record(logits[row_idx * x.c.vocab ..][0..x.c.vocab], drafts[row_idx]);
                }
            }
            if (o.cand == null and o.base == null) continue;
            const cd = cand[j * n * k ..][0 .. n * k];
            const cv = base[j * n * k ..][0 .. n * k];
            try host.dspark.candidateRows(logits[j * n * x.c.vocab ..][0 .. n * x.c.vocab], x.c.vocab, k, cd, cv);
            if (o.cand) |t| {
                @memcpy(t[0..cd.len], cd);
                @memset(t[cd.len..], -1);
            }
            if (o.base) |t| {
                @memcpy(t[0..cv.len], cv);
                @memset(t[cv.len..], -std.math.inf(f32));
            }
        }
    }

    /// Drafts for every ask: width-bucketed when narrow & wide slots mix (fixing blockFor @min convoy),
    /// then groups of at most `group` slots, one launch each; `out[i]` answers `asks[i]`.
    pub fn propose(x: *Pass, asks: []const Ask, out: []Proposal) !void {
        if (out.len != asks.len) return error.BadOutput;
        // R33.2 / R77.1a: Partition wide vs narrow asks unless `asks.len >= 4` fits cleanly in a single <=64-row DSpark pass!
        const split_narrow = if (std.c.getenv("TF_DSV41_DSPARK_SPLIT_NARROW")) |v| v[0] != '0' else false;
        var max_b: u32 = 1;
        for (asks) |a| max_b = @max(max_b, x.blockOf(a.slot));
        max_b = @min(max_b, x.c.dspark_block);
        const unify_wide = !split_narrow and asks.len >= 4 and asks.len * max_b <= 64;
        if (asks.len > 1 and !unify_wide and x.opt.narrow > 0 and x.opt.narrow < x.c.dspark_block and asks.len <= 64) {
            const first_b = x.blockOf(asks[0].slot);
            var mixed = false;
            for (asks[1..]) |a| if (x.blockOf(a.slot) != first_b) {
                mixed = true;
                break;
            };
            if (mixed) {
                var w_asks: [64]Ask = undefined;
                var w_out: [64]Proposal = undefined;
                var w_idx: [64]usize = undefined;
                var n_asks: [64]Ask = undefined;
                var n_out: [64]Proposal = undefined;
                var n_idx: [64]usize = undefined;
                var nw: usize = 0;
                var nn: usize = 0;
                for (asks, out, 0..) |a, o, i| {
                    if (x.blockOf(a.slot) == x.c.dspark_block) {
                        w_asks[nw] = a;
                        w_out[nw] = o;
                        w_idx[nw] = i;
                        nw += 1;
                    } else {
                        n_asks[nn] = a;
                        n_out[nn] = o;
                        n_idx[nn] = i;
                        nn += 1;
                    }
                }
                if (nw > 0) {
                    try x.proposeUniform(w_asks[0..nw], w_out[0..nw]);
                    for (0..nw) |k| out[w_idx[k]] = w_out[k];
                }
                if (nn > 0) {
                    try x.proposeUniform(n_asks[0..nn], n_out[0..nn]);
                    for (0..nn) |k| out[n_idx[k]] = n_out[k];
                }
                return;
            }
        }
        try x.proposeUniform(asks, out);
    }

    fn proposeUniform(x: *Pass, asks: []const Ask, out: []Proposal) !void {
        const g = x.group();
        var at: usize = 0;
        while (at < asks.len) : (at += g) {
            const m = @min(g, asks.len - at);
            const l = try x.prepare(asks[at..][0..m]);
            const job = struct {
                x: *const Pass,
                l: *const Launch,
                fn encode(j: @This(), e: mtl.ComputeEncoder) !void {
                    try j.x.encodeAll(e, j.l);
                }
            };
            x.queue.roundBegin("dspark_propose");
            defer x.queue.roundEnd();
            try x.queue1(job, .{ .x = x, .l = &l }, .concurrent, .{ .propose_wall, .propose_gpu });
            try x.settle();
            try x.finish(&l, out[at..][0..m]);
        }
    }

    /// A pass of one launch queued (`collect` finishes it); more asks than a launch holds: false, nothing queued.
    pub fn begin(x: *Pass, asks: []const Ask) !bool {
        if (x.begun != null) return error.PassBegun;
        if (asks.len == 0 or asks.len > x.group()) return false;
        x.begun = .{ .n = asks.len, .l = undefined };
        const b = &x.begun.?;
        @memcpy(b.asks[0..asks.len], asks);
        b.l = x.prepare(b.asks[0..b.n]) catch |e| {
            x.begun = null;
            return e;
        };
        const job = struct {
            x: *const Pass,
            l: *const Launch,
            fn encode(j: @This(), e: mtl.ComputeEncoder) !void {
                try j.x.encodeAll(e, j.l);
            }
        };
        x.queue1(job, .{ .x = x, .l = &b.l }, .concurrent, .{ .propose_wall, .propose_gpu }) catch |e| {
            x.begun = null;
            return e;
        };
        return true;
    }

    /// The begun pass's results, in its asks' order.
    pub fn collect(x: *Pass, out: []Proposal) !void {
        if (x.begun == null) return error.NothingBegun;
        defer x.begun = null;
        try x.settle();
        try x.finish(&x.begun.?.l, out);
    }

    /// One slot's context for a block starting at `start`, as the attention reads it.
    pub fn context(x: *const Pass, slot: u32, start: u64) plan_.Context {
        return x.runs[slot].context(x.c.window, start);
    }
};

/// An ask's draws as the GPU chain reads them (the host's keyed rule: the seed, T floored at 1e-6, pos0 + i).
pub fn askOf(p: Params) mkv.Ask {
    return .{ .seed = p.seed, .pos0 = p.pos0, .t = @floatCast(@max(p.temperature, 1e-6)), .sampled = @intFromBool(p.sampled and p.top_k != 1) };
}

/// A queued pass: its asks (the launch's own copy) and launch.
pub const Begun = struct { asks: [R]Ask = undefined, n: usize, l: Launch };

/// Which committed rows an ingest writes: only the last `window` (older ones are never read).
pub fn ingestSpan(n: usize, window: usize) struct { skip: usize, count: usize } {
    const skip = n -| window;
    return .{ .skip = skip, .count = n - skip };
}

test "an ingest keeps the last window of its rows" {
    const s = ingestSpan(300, 128);
    try std.testing.expectEqual(@as(usize, 172), s.skip);
    try std.testing.expectEqual(@as(usize, 128), s.count);
    try std.testing.expectEqual(@as(usize, 0), ingestSpan(5, 128).skip);
}
