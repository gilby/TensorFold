//! Drafts behind the verify: a window's picks (greedy or keyed), acceptance, ingest and next pass queued on the GPU.
//! Supports both single-seat (S = 1) and multi-seat (R77.1b: S = 2..64) behind-verify speculative DSpark chains.
const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const dspark = @import("dspark.zig");
const plan_ = @import("dspark_plan.zig");
const pipelines = @import("pipelines.zig");
const picks_ = @import("early_picks.zig");
const round_prof = @import("round_prof.zig");

const iface = host.iface;
const lanes = host.lanes;
const R = pipelines.max_rows;
const Plan = plan_.Plan;
const threads = 1024;
const max_seats = 64;
pub const raced = picks_.raced;

pub const Stats = struct {
    /// chains queued behind a window (`keyed`: of sampled windows; `multi`: multi-seat chains S >= 2)
    queued: u64 = 0,
    multi: u64 = 0,
    keyed: u64 = 0,
    used: u64 = 0,
    dropped: u64 = 0,
    /// chains whose accepted count a test swapped (`skew_every`)
    skewed: u64 = 0,
};

/// A window about to be verified whose slot may draft behind it (Pass.arm).
const Arm = struct { slot: u32, start: u64, rows: u32 };

/// One seat inside a queued behind-verify chain (1..64 seats).
const ChainSeat = struct {
    slot: u32,
    start: u64,
    rows: u32,
    taps: mtl.Buffer,
    deferred: ?u32 = null,
};

/// GPU struct for `tf_dsv41_early_accept_multi` (matches `early.metal`'s `TfEarlyMultiSeat` byte-for-byte).
const MultiSeat = extern struct {
    row_off: u32,
    rows: u32,
    slot: u32,
    block: u32,
    window: u32,
    pool_rows: u32,
    start_lo: u32,
    start_hi: u32,
    run_first_lo: u32,
    run_first_hi: u32,
    run_end_lo: u32,
    run_end_hi: u32,
};

const MultiArgs = extern struct {
    n_seats: u32,
    max_rows: u32,
    max_sel: u32,
    noise_tok: u32,
    has_mk: u32,
    pad0: u32 = 0,
};

/// A chain queued behind a window: its seats, command buffer, and what the lanes asked of it since.
const Chain = struct {
    seats: [max_seats]ChainSeat = undefined,
    n_seats: usize = 0,
    /// its pass's chain runs on the GPU (dspark.Pass.drawsOnGpu)
    gpu: bool,
    /// the drafts its pass makes per seat
    block: u32,
    cb: mtl.CommandBuffer,
    profile_start: u64,
    /// the pass the lanes began over it
    asks: [max_seats]dspark.Ask = undefined,
    n_asks: usize = 0,
};

pub const Early = struct {
    a: std.mem.Allocator,
    x: *dspark.Pass,
    picks: picks_.Picks,
    /// tokens [R] u32, picks [R] u32, result [64*2] u32, bases [R] u64, multi_seats [64] MultiSeat
    state: mtl.Buffer,
    /// the plan of each accepted count for single-seat: [R][Plan.ints] i32
    plans: mtl.Buffer,
    armed: [max_seats]Arm = undefined,
    n_armed: usize = 0,
    arm_overflow: bool = false,
    chain: ?Chain = null,
    stats: Stats = .{},
    use_multi: bool = true,
    /// tests: every this many chains (0: none) the GPU swaps an accepted count of 0 and 1, so the chain is dropped
    skew_every: u32 = 0,

    const tokens_at = 0;
    const picks_at = 4 * R;
    const result_at = 8 * R;
    const bases_at = 8 * R + max_seats * 8;
    const seats_at = bases_at + 8 * R;
    const state_bytes = seats_at + max_seats * @sizeOf(MultiSeat);

    pub fn init(a: std.mem.Allocator, x: *dspark.Pass) !*Early {
        var picks = try picks_.Picks.init(x.device);
        errdefer picks.deinit();
        const state = try x.device.buffer(state_bytes, mtl.ResourceOptions.shared);
        errdefer state.deinit();
        const plans = try x.device.buffer(@as(usize, R) * Plan.ints * 4, mtl.ResourceOptions.shared);
        errdefer plans.deinit();
        @memset(plans.contents()[0 .. @as(usize, R) * Plan.ints * 4], 0);
        if (x.resident) |set| {
            set.add(state);
            set.add(plans);
            set.commit();
        }
        const e = try a.create(Early);
        // R77.1b + R79.2: Multi-seat behind-verify Early (S = 2..64, ~94-99% chain hit rate) with coalesced 1-launch
        // 11+11-bit radix top-K `tf_dsv41_early_keyed_topk`. Kept opt-in (`TF_DSV41_EARLY_MULTI=1`): now that R79.2
        // `GPU_TOPK_SAMPLE` cuts CPU `choose()` from 1.85ms -> 0.046ms (40x), Early has <50us of CPU wall left to hide
        // while adding GPU contention at c=64 (814.7 -> 726.6 tok/s), though it still lifts c=32 (632 -> 680 tok/s).
        const allow_multi = if (std.c.getenv("TF_DSV41_EARLY_MULTI")) |v| v[0] != '0' else false;
        e.* = .{ .a = a, .x = x, .picks = picks, .state = state, .plans = plans, .use_multi = allow_multi };
        return e;
    }

    pub fn deinit(e: *Early) void {
        e.drain() catch {};
        if (e.x.resident) |set| {
            set.remove(e.state);
            set.remove(e.plans);
            set.commit();
        }
        e.picks.deinit();
        e.state.deinit();
        e.plans.deinit();
        e.a.destroy(e);
    }

    // the window ---------------------------------------------------------------------------------------------------

    /// Before a window: `slot`'s rows from `start` may draft behind it (a keyed window's sampling is read at `queue`).
    pub fn arm(e: *Early, slot: u32, start: u64, rows: u32, sampled: bool) void {
        _ = sampled;
        if (e.n_armed >= max_seats) {
            e.arm_overflow = true;
            return;
        }
        e.armed[e.n_armed] = .{ .slot = slot, .start = start, .rows = rows };
        e.n_armed += 1;
    }

    fn findArmed(e: *const Early, slot: u32, start: u64, rows: u32) bool {
        for (e.armed[0..e.n_armed]) |ar| {
            if (ar.slot == slot and ar.start == start and ar.rows == rows) return true;
        }
        return false;
    }

    /// Right after a window's command buffers: its slot(s)' chain (picks, accepted drafts, ingest and pass), when armed.
    pub fn queue(e: *Early, group: []const iface.Segment, logits: mtl.Buffer, logits_off: usize, taps: []const mtl.Buffer) void {
        const n_armed = e.n_armed;
        const overflow = e.arm_overflow;
        defer {
            e.n_armed = 0;
            e.arm_overflow = false;
        }
        if (n_armed == 0 or overflow or group.len == 0 or group.len > max_seats or taps.len != group.len or e.chain != null) return;
        if (group.len == 1) {
            if (n_armed != 1) return;
            e.queueSingle(group[0], logits, logits_off, taps[0], e.armed[0]);
            return;
        }
        if (!e.use_multi or n_armed != group.len) return;
        e.queueMulti(group, logits, logits_off, taps);
    }

    fn queueSingle(e: *Early, g: iface.Segment, logits: mtl.Buffer, logits_off: usize, taps: mtl.Buffer, armed: Arm) void {
        const x = e.x;
        const c = x.c;
        const B = x.blockOf(g.slot);
        const n: u32 = @intCast(g.tokens.len);
        if (g.slot != armed.slot or g.start != armed.start or n != armed.rows or g.slot >= x.runs.len) return;
        const keyed = if (g.sampling) |s| s.temperature > 0 else false;
        if (keyed and !picks_.racedEarly(g.sampling.?, c.vocab)) return;
        if (g.draws.len != n) return;
        // rows past the accepted ones land in the block's own rows, which every pass writes before it reads them
        if (n == 0 or n > c.dspark_block + 1 or n > R or g.start + n + B > x.tables.positions) return;
        // the slot's rows from the window on as the drafter last had them (a cut window's put back), then kept again
        x.undo.settle(g.slot, g.start);
        e.stageSingle(g, n, B) catch return;
        x.undo.save(g.slot, g.start, n);
        const skew = e.skew_every > 0 and n > 1 and (e.stats.queued + 1) % e.skew_every == 0;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const started = if (x.prof) |p| p.clock() else 0;
        const use_gpu = x.drawsOnGpu(host.dspark.Params.of(g.sampling, 0));
        const cb = x.queue.commandBuffer();
        // a buffer never committed never runs: the rings stay as they are
        e.encodeSingle(cb, logits, logits_off, taps, g.start, n, B, skew, if (keyed) g.sampling.? else null, use_gpu) catch return;
        cb.commit();
        e.stats.skewed += @intFromBool(skew);
        e.stats.keyed += @intFromBool(keyed);
        var ch: Chain = .{ .gpu = use_gpu, .block = B, .cb = cb.retain(), .profile_start = started, .n_seats = 1 };
        ch.seats[0] = .{ .slot = g.slot, .start = g.start, .rows = n, .taps = taps };
        e.chain = ch;
        e.stats.queued += 1;
    }

    fn queueMulti(e: *Early, group: []const iface.Segment, logits: mtl.Buffer, logits_off: usize, taps: []const mtl.Buffer) void {
        const x = e.x;
        const c = x.c;
        const S = group.len;
        if (S > x.group()) return;
        // Choose uniform block width matching dspark.Pass.blockFor (R77.1a unified @max for S >= 4, @min for S < 4)
        var B: u32 = if (S >= 4) 1 else c.dspark_block;
        var total_rows: u32 = 0;
        var seen_mask: u64 = 0;
        var any_keyed = false;
        const use_gpu0 = x.drawsOnGpu(host.dspark.Params.of(group[0].sampling, 0));
        for (group) |g| {
            const n: u32 = @intCast(g.tokens.len);
            if (n == 0 or n > c.dspark_block + 1 or g.draws.len != n or g.slot >= x.runs.len or g.slot >= 64) return;
            if (!e.findArmed(g.slot, g.start, n)) return;
            const bit = @as(u64, 1) << @intCast(g.slot);
            if ((seen_mask & bit) != 0) return;
            seen_mask |= bit;
            const keyed = if (g.sampling) |s| s.temperature > 0 else false;
            if (keyed and !picks_.racedEarly(g.sampling.?, c.vocab)) return;
            if (keyed) any_keyed = true;
            if (x.drawsOnGpu(host.dspark.Params.of(g.sampling, 0)) != use_gpu0) return;
            const bi = x.blockOf(g.slot);
            B = if (S >= 4) @max(B, bi) else @min(B, bi);
            total_rows += n;
        }
        B = @min(B, c.dspark_block);
        if (B == 0 or total_rows > R or S * B > R) return;
        for (group) |g| {
            const n: u32 = @intCast(g.tokens.len);
            if (g.start + n + B > x.tables.positions) return;
        }
        // Stage tokens, key bases, MultiSeat descriptors, and Markov asks
        const ids = e.state.slice(u32, R);
        const bases_u64: []u64 = @alignCast(std.mem.bytesAsSlice(u64, e.state.contents()[bases_at..][0 .. 8 * R]));
        const seats_gpu: []MultiSeat = @alignCast(std.mem.bytesAsSlice(MultiSeat, e.state.contents()[seats_at..][0 .. max_seats * @sizeOf(MultiSeat)]));
        var row_off: u32 = 0;
        const pool_rows = plan_.poolRows(c);
        for (group, 0..) |g, si| {
            const n: u32 = @intCast(g.tokens.len);
            x.undo.settle(g.slot, g.start);
            for (ids[row_off..][0..n], g.tokens) |*o, t| o.* = t;
            if (g.sampling) |s| picks_.bases(s, g.draws, bases_u64[row_off..][0..n]);
            if (x.mk) |*m| m.o.asks()[si] = dspark.askOf(host.dspark.Params.of(g.sampling, 0));
            const run = x.runs[g.slot];
            seats_gpu[si] = .{
                .row_off = row_off,
                .rows = n,
                .slot = g.slot,
                .block = B,
                .window = c.window,
                .pool_rows = pool_rows,
                .start_lo = @truncate(g.start),
                .start_hi = @truncate(g.start >> 32),
                .run_first_lo = @truncate(run.first),
                .run_first_hi = @truncate(run.first >> 32),
                .run_end_lo = @truncate(run.end),
                .run_end_hi = @truncate(run.end >> 32),
            };
            row_off += n;
        }
        for (group) |g| x.undo.save(g.slot, g.start, @intCast(g.tokens.len));

        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const started = if (x.prof) |p| p.clock() else 0;
        const cb = x.queue.commandBuffer();
        e.encodeMulti(cb, group, logits, logits_off, taps, total_rows, B, use_gpu0) catch return;
        cb.commit();

        e.stats.keyed += @intFromBool(any_keyed);
        e.stats.multi += 1;
        e.stats.queued += 1;
        var ch: Chain = .{ .gpu = use_gpu0, .block = B, .cb = cb.retain(), .profile_start = started, .n_seats = S };
        for (group, taps, 0..) |g, tb, si| {
            ch.seats[si] = .{ .slot = g.slot, .start = g.start, .rows = @intCast(g.tokens.len), .taps = tb };
        }
        e.chain = ch;
    }

    /// The host's part of a single-seat chain: ids (and keyed rows' key bases), each accepted count's plan, the block.
    fn stageSingle(e: *Early, g: iface.Segment, n: u32, B: u32) !void {
        const x = e.x;
        const c = x.c;
        const ids = e.state.slice(u32, R);
        for (ids[0..n], g.tokens) |*o, t| o.* = t;
        if (g.sampling) |s| picks_.bases(s, g.draws, @alignCast(std.mem.bytesAsSlice(u64, e.state.contents()[bases_at..][0 .. 8 * n])));
        // the GPU chain's draws for the next ask: its first draft's position is the accept's (pos_base + accepted)
        if (x.mk) |*m| m.o.asks()[0] = dspark.askOf(host.dspark.Params.of(g.sampling, 0));
        const all = e.plans.slice(i32, @as(usize, R) * Plan.ints);
        for (0..n) |acc| {
            const m = all[acc * Plan.ints ..][0..Plan.ints];
            for (0..n) |r| {
                m[Plan.ipos + r] = @intCast(g.start + r);
                const dest = if (r <= acc) plan_.ringRow(c, g.slot, g.start + r) else plan_.blockRow(c, g.slot, @intCast(r - acc - 1));
                m[Plan.idest + r] = @intCast(dest);
            }
            var run = x.runs[g.slot];
            run.land(g.start, acc + 1);
            try Plan.writeBlockTo(m, c, 0, g.slot, g.start + acc + 1, run, B);
        }
        const block: []u32 = @alignCast(std.mem.bytesAsSlice(u32, x.b.bytes(x.b.ids, 4 * B)));
        host.dspark.blockIds(.{ .block = B, .noise = c.dspark_noise_token }, 0, block);
    }

    /// Single-seat chain encoders: picks, accept, ingest (serial), DSpark pass (concurrent).
    fn encodeSingle(e: *Early, cb: mtl.CommandBuffer, logits: mtl.Buffer, logits_off: usize, taps: mtl.Buffer, start: u64, n: u32, B: u32, skew: bool, smp: ?lanes.Sampling, use_gpu: bool) !void {
        const x = e.x;
        const se = cb.compute(.serial);
        e.picks.encode(se, .{ .buf = logits, .off = logits_off }, .{ .buf = e.state, .off = picks_at }, .{ .buf = e.state, .off = bases_at }, n, x.c.vocab, smp);
        se.setPipeline(e.picks.accept);
        const pos_base = start + 2;
        se.setValue([5]u32{ n, Plan.ints, @intFromBool(skew), @truncate(pos_base), @truncate(pos_base >> 32) }, 0);
        se.setBuffer(e.state, tokens_at, 1);
        se.setBuffer(e.state, picks_at, 2);
        se.setBuffer(e.plans, 0, 3);
        se.setBuffer(x.plan.buf, 0, 4);
        se.setBuffer(x.b.ids.buf, x.b.ids.off, 5);
        se.setBuffer(e.state, result_at, 6);
        if (x.mk) |*m| se.setBuffer(m.o.buf, @import("markov.zig").Out.asks_at + 8, 7) else se.setBuffer(e.state, result_at + 8, 7);
        se.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(threads, 1, 1));
        const ok = x.encodeIngest(se, .{ .buf = taps, .rows = n }, n);
        se.end();
        try ok;
        const ce = cb.compute(.concurrent);
        const l: dspark.Launch = .{ .rows = B, .n = B, .asks = &.{}, .gpu = use_gpu };
        const done = x.encodeAll(ce, &l);
        ce.end();
        try done;
    }

    /// Multi-seat chain encoders: blit S taps -> x.quant, picks, accept_multi (writes plan+ids+asks), batched ingest, DSpark pass.
    fn encodeMulti(e: *Early, cb: mtl.CommandBuffer, group: []const iface.Segment, logits: mtl.Buffer, logits_off: usize, taps: []const mtl.Buffer, total_rows: u32, B: u32, use_gpu: bool) !void {
        const x = e.x;
        const c = x.c;
        const row_bytes = c.dspark_targets.len * c.hidden * 2;
        const bl = cb.blit();
        var dst_row: usize = 0;
        for (group, taps) |g, tb| {
            const n = g.tokens.len;
            bl.copy(tb, 0, x.quant, dst_row * row_bytes, n * row_bytes);
            dst_row += n;
        }
        bl.end();

        const se = cb.compute(.serial);
        var all_greedy = true;
        for (group) |g| if (g.sampling) |s| if (s.temperature > 0 and s.top_k != 1) {
            all_greedy = false;
        };
        if (all_greedy) {
            e.picks.encode(se, .{ .buf = logits, .off = logits_off }, .{ .buf = e.state, .off = picks_at }, .{ .buf = e.state, .off = bases_at }, total_rows, c.vocab, null);
        } else {
            // R79.2: Coalesce contiguous seats with matching (temperature, top_k) into a single wide GPU launch!
            var r_off: usize = 0;
            var gi: usize = 0;
            while (gi < group.len) {
                const s0 = group[gi].sampling;
                const k0 = if (s0) |s| s.temperature > 0 and s.top_k != 1 else false;
                var run_rows: u32 = @intCast(group[gi].tokens.len);
                var gj = gi + 1;
                while (gj < group.len) : (gj += 1) {
                    const sj = group[gj].sampling;
                    const kj = if (sj) |s| s.temperature > 0 and s.top_k != 1 else false;
                    if (kj != k0) break;
                    if (k0 and (sj.?.temperature != s0.?.temperature or sj.?.top_k != s0.?.top_k)) break;
                    run_rows += @intCast(group[gj].tokens.len);
                }
                e.picks.encode(
                    se,
                    .{ .buf = logits, .off = logits_off + r_off * @as(usize, c.vocab) * 4 },
                    .{ .buf = e.state, .off = picks_at + r_off * 4 },
                    .{ .buf = e.state, .off = bases_at + r_off * 8 },
                    run_rows,
                    c.vocab,
                    if (k0) s0.? else null,
                );
                r_off += run_rows;
                gi = gj;
            }
        }
        se.setPipeline(e.picks.accept_multi);
        se.setValue(MultiArgs{
            .n_seats = @intCast(group.len),
            .max_rows = R,
            .max_sel = pipelines.attn.max_selected,
            .noise_tok = c.dspark_noise_token,
            .has_mk = @intFromBool(x.mk != null),
        }, 0);
        se.setBuffer(e.state, seats_at, 1);
        se.setBuffer(e.state, tokens_at, 2);
        se.setBuffer(e.state, picks_at, 3);
        se.setBuffer(x.plan.buf, 0, 4);
        se.setBuffer(x.b.ids.buf, x.b.ids.off, 5);
        se.setBuffer(e.state, result_at, 6);
        if (x.mk) |*m| se.setBuffer(m.o.buf, @import("markov.zig").Out.asks_at, 7) else se.setBuffer(e.state, result_at, 7);
        se.dispatchGroups(mtl.Size.of(@intCast(group.len), 1, 1), mtl.Size.of(128, 1, 1));
        const ok = x.encodeIngest(se, .{ .buf = x.quant, .rows = total_rows }, total_rows);
        se.end();
        try ok;

        const ce = cb.compute(.concurrent);
        const l: dspark.Launch = .{ .rows = @intCast(group.len * B), .n = B, .asks = &.{}, .gpu = use_gpu };
        const done = x.encodeAll(ce, &l);
        ce.end();
        try done;
    }

    // the lanes' asks ----------------------------------------------------------------------------------------------

    /// An ingest of a queued chain seat's window rows 0 .. m - 1 from its taps: left to the chain (true), or not ours.
    pub fn covers(e: *Early, slot: u32, start: u64, taps: mtl.Buffer, off: usize, rows: []const u32) bool {
        const ch = &(e.chain orelse return false);
        if (off != 0 or rows.len == 0) return false;
        for (ch.seats[0..ch.n_seats]) |*st| {
            if (st.slot != slot) continue;
            if (st.start != start or st.deferred != null or taps.id != st.taps.id or rows.len > st.rows) return false;
            for (rows, 0..) |r, i| if (r != i) return false;
            st.deferred = @intCast(rows.len);
            return true;
        }
        return false;
    }

    /// The lanes begin the pass after the deferred rows: the chain's own (true), or not ours.
    pub fn begin(e: *Early, asks: []const iface.Ask) bool {
        const ch = &(e.chain orelse return false);
        if (ch.n_asks != 0 or asks.len != ch.n_seats) return false;
        for (asks, ch.seats[0..ch.n_seats]) |k, st| {
            const m = st.deferred orelse return false;
            if (k.slot != st.slot or k.start != st.start + m) return false;
        }
        for (asks, ch.asks[0..asks.len]) |k, *dst| {
            dst.* = .{ .slot = k.slot, .anchor = k.anchor, .start = k.start, .params = k.params };
        }
        ch.n_asks = asks.len;
        return true;
    }

    /// The begun pass's results: the chain's when its picks accepted the rows the host kept, else the host's own pass.
    pub fn collect(e: *Early, out: []dspark.Proposal) !void {
        const ch = e.chain orelse return error.NothingBegun;
        if (ch.n_asks == 0 or ch.n_asks != ch.n_seats) return error.NothingBegun;
        e.chain = null;
        var got_buf: [max_seats]Got = undefined;
        try e.wait(ch, got_buf[0..ch.n_seats]);
        var all_match = true;
        for (ch.seats[0..ch.n_seats], ch.asks[0..ch.n_seats], got_buf[0..ch.n_seats]) |st, ask, got| {
            const m = st.deferred.?;
            if (got.acc + 1 != m or got.bonus != ask.anchor) {
                all_match = false;
                break;
            }
        }
        if (all_match) {
            for (ch.seats[0..ch.n_seats]) |st| e.keepSeat(st, st.deferred.?);
            const l: dspark.Launch = .{ .rows = @intCast(ch.n_seats * ch.block), .n = ch.block, .asks = ch.asks[0..ch.n_seats], .gpu = ch.gpu };
            try e.x.finish(&l, out);
            e.stats.used += 1;
            return;
        }
        e.stats.dropped += 1;
        for (ch.seats[0..ch.n_seats], got_buf[0..ch.n_seats]) |st, got| {
            const m = st.deferred.?;
            if (got.acc + 1 == m) e.keepSeat(st, m) else try e.replaceSeat(st, m);
        }
        try e.x.propose(ch.asks[0..ch.n_seats], out);
    }

    /// The queued chain finished and settled: deferred ingests kept or redone, every other ring row put back.
    pub fn drain(e: *Early) !void {
        const ch = e.chain orelse return;
        e.chain = null;
        var got_buf: [max_seats]Got = undefined;
        try e.wait(ch, got_buf[0..ch.n_seats]);
        if (ch.n_asks > 0) e.stats.dropped += 1;
        for (ch.seats[0..ch.n_seats], got_buf[0..ch.n_seats]) |st, got| {
            const m = st.deferred orelse {
                e.x.undo.settle(st.slot, st.start);
                continue;
            };
            if (got.acc + 1 == m) e.keepSeat(st, m) else try e.replaceSeat(st, m);
        }
    }

    const Got = struct { acc: u32, bonus: u32 };

    fn wait(e: *Early, ch: Chain, out_got: []Got) !void {
        defer ch.cb.release();
        ch.cb.wait();
        if (e.x.prof) |p| {
            p.event(.chain_wall, p.clock() -| ch.profile_start);
            p.event(.chain_gpu, round_prof.secondsNs(ch.cb.gpuSeconds()));
        }
        if (ch.cb.failure()) |msg| {
            std.debug.print("dsv41 early drafts: command buffer failed: {s}\n", .{msg});
            return error.CommandBufferFailed;
        }
        const r = e.state.slice(u32, result_at / 4 + max_seats * 2)[result_at / 4 ..];
        for (ch.seats[0..ch.n_seats], out_got, 0..) |st, *g, si| {
            g.* = .{ .acc = @min(r[2 * si], st.rows - 1), .bonus = r[2 * si + 1] };
        }
    }

    /// The chain's ingest is the host's: its ring rows landed, kept in case a later commit is shorter.
    fn keepSeat(e: *Early, st: ChainSeat, m: u32) void {
        e.x.runs[st.slot].land(st.start, m);
        e.x.undo.shrink(st.slot, m);
    }

    /// The chain's picks accepted other rows than the host keeps (`m`): its rows put back, the host's ingested.
    fn replaceSeat(e: *Early, st: ChainSeat, m: u32) !void {
        e.x.undo.settle(st.slot, st.start);
        var rows: [R]u32 = undefined;
        for (rows[0..m], 0..) |*r, i| r.* = @intCast(i);
        try e.x.ingest(st.slot, st.start, .{ .buf = st.taps, .rows = st.rows }, rows[0..m]);
    }

    pub fn describe(e: *const Early, buf: []u8) []const u8 {
        const s = e.stats;
        return std.fmt.bufPrint(buf, "drafts behind the verify: {d} queued ({d} multi, {d} keyed), {d} used, {d} dropped; {d} drafter ring rows put back", .{ s.queued, s.multi, s.keyed, s.used, s.dropped, e.x.undo.restored }) catch buf[0..0];
    }
};
