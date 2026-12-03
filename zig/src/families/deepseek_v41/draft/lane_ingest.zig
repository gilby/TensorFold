//! The drafter's committed rows for the lanes: a window's kept rows, after any rows that were left for later.
const iface = @import("iface.zig");
const branches = @import("branches.zig");
const ln = @import("lanes.zig");

pub const BatchItem = struct { st: *ln.St, start: u64, rows: []const u32 };

/// A round's kept rows into the drafter: first the rows a skipped absorb left out (`catchUp`), then these.
pub fn ingest(x: *ln.Lanes, st: *ln.St, start: u64, rows: []const u32) !void {
    try catchUp(x, st, start, start + rows.len);
    st.ring_end = start + rows.len;
    const span = iface.ingestSpan(rows.len, x.opts.shape.window);
    if (span.count == 0) return;
    const taps = x.target.taps(st.slot);
    const m = taps.map orelse return x.pass.ingest(st.slot, start + span.skip, taps, rows[span.skip..]);
    // a tree resolved as chains: the path's rows in the taps of the chain that holds it
    var mapped: [branches.max_rows]u32 = undefined;
    if (span.count > mapped.len) return error.TreeRows;
    for (rows[span.skip..], mapped[0..span.count]) |r, *o| {
        if (r >= m.len or m[r] == branches.unrun) return error.TreeTaps;
        o.* = m[r];
    }
    try x.pass.ingest(st.slot, start + span.skip, taps, mapped[0..span.count]);
}

/// R35.1: Batched multi-seat ingest into the drafter: runs any deferred `catchUp` first, then submits all seats in ONE `pass.ingestMany`.
pub fn ingestMany(x: *ln.Lanes, batch: []const BatchItem) !void {
    if (batch.len == 0) return;
    if (batch.len == 1) return ingest(x, batch[0].st, batch[0].start, batch[0].rows);
    const a = x.scratch.allocator();
    // 1. Collect any catchUp rows first (also batched when multiple seats lagged!).
    var catch_items: [64]iface.IngestItem = undefined;
    var n_catch: usize = 0;
    for (batch) |it| {
        const from = it.st.ring_end orelse continue;
        const end = it.start + it.rows.len;
        const lo = @max(from, end -| x.opts.shape.window);
        if (lo >= it.start) continue;
        const n: u32 = @intCast(it.start - lo);
        const taps = x.target.history(it.st.slot, lo, n) orelse return error.HistoryLost;
        const rows = try a.alloc(u32, n);
        for (rows, 0..) |*r, i| r.* = @intCast(i);
        if (n_catch == catch_items.len) {
            try x.pass.ingestMany(catch_items[0..n_catch]);
            n_catch = 0;
        }
        catch_items[n_catch] = .{ .slot = it.st.slot, .start = lo, .taps = taps, .rows = rows };
        n_catch += 1;
    }
    if (n_catch > 0) try x.pass.ingestMany(catch_items[0..n_catch]);
    // 2. Submit all current-round kept rows in one batched `pass.ingestMany`.
    var items: [64]iface.IngestItem = undefined;
    var n_items: usize = 0;
    for (batch) |it| {
        it.st.ring_end = it.start + it.rows.len;
        const span = iface.ingestSpan(it.rows.len, x.opts.shape.window);
        if (span.count == 0) continue;
        const taps = x.target.taps(it.st.slot);
        var use_rows = it.rows[span.skip..];
        if (taps.map) |m| {
            if (span.count > branches.max_rows) return error.TreeRows;
            const mapped = try a.alloc(u32, span.count);
            for (it.rows[span.skip..], mapped) |r, *o| {
                if (r >= m.len or m[r] == branches.unrun) return error.TreeTaps;
                o.* = m[r];
            }
            use_rows = mapped;
        }
        if (n_items == items.len) {
            try x.pass.ingestMany(items[0..n_items]);
            n_items = 0;
        }
        items[n_items] = .{ .slot = it.st.slot, .start = it.start + span.skip, .taps = taps, .rows = use_rows };
        n_items += 1;
    }
    if (n_items > 0) try x.pass.ingestMany(items[0..n_items]);
}

/// Absorb skipped: the rows stay in the target's history, and the next ingest takes them from there.
pub fn deferred(x: *const ln.Lanes) bool {
    return x.target.keepsHistory();
}

/// The committed rows between the drafter's end and `start`, the last `window` before `end` only (all it reads).
fn catchUp(x: *ln.Lanes, st: *ln.St, start: u64, end: u64) !void {
    const from = st.ring_end orelse return;
    const lo = @max(from, end -| x.opts.shape.window);
    if (lo >= start) return;
    const n: u32 = @intCast(start - lo);
    const taps = x.target.history(st.slot, lo, n) orelse return error.HistoryLost;
    const rows = try x.scratch.allocator().alloc(u32, n);
    for (rows, 0..) |*r, i| r.* = @intCast(i);
    try x.pass.ingest(st.slot, lo, taps, rows);
}
