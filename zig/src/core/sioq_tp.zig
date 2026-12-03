//! SIOQ v6.1 128-aligned Tensor-Parallel & EP-in-TP sharding helpers (TP = 1/2/4/8).
//! Adopted from TensorFold TFQ5 (#5632/#5636) for Tier-3 (2x 256 GiB TB5 RDMA TP=2)
//! and 4/8-node deployments: Col-TP, Row-TP, EP-in-TP, per-rowblk mixed table slicing,
//! mixed-expert bank slicing, and deterministic FWHT-128 sign slice extraction.
const std = @import("std");
const fmt = @import("sioq_format.zig");

pub const Mode = enum(u8) {
    replicate = 0,
    col = 1,
    row = 2,
    ep_in_tp = 3,
};

pub const Slice = struct {
    mode: Mode,
    rank: u32,
    world: u32,
    row_start: u32 = 0,
    row_count: u32 = 0,
    col_start: u32 = 0,
    col_count: u32 = 0,
    expert_start: u32 = 0,
    expert_count: u32 = 1,
    data_byte_off: u64 = 0,
    data_byte_len: u64 = 0,
    scale_idx_off: u32 = 0,
    scale_count: u32 = 0,
};

fn validWorld(world: u32) bool {
    return world == 1 or world == 2 or world == 4 or world == 8;
}

/// 128-aligned Col-TP slice (splits output rows N across `world` ranks).
/// Pass `rb_entries` for `Tier.mixed_rowblk_bank` or `null` for uniform rate.
pub fn planCol(
    rows: u32,
    cols: u32,
    uniform_rate: fmt.RateQ4,
    rb_entries: ?[]const fmt.RowblkRateEntry,
    rank: u32,
    world: u32,
) fmt.Error!Slice {
    if (!validWorld(world) or rank >= world) return error.InvalidArg;
    if (rows == 0 or cols == 0 or (cols & 127) != 0 or (rows % world) != 0) return error.InvalidArg;
    const local_rows = rows / world;
    if ((local_rows & 127) != 0) return error.InvalidArg;

    const row_start = rank * local_rows;
    const g128 = cols >> 7;
    const rb_start = row_start >> 7;
    const rb_count = local_rows >> 7;

    var sl: Slice = .{
        .mode = .col,
        .rank = rank,
        .world = world,
        .row_start = row_start,
        .row_count = local_rows,
        .col_start = 0,
        .col_count = cols,
        .expert_start = 0,
        .expert_count = 1,
        .scale_idx_off = rb_start * g128,
        .scale_count = rb_count * g128,
    };

    if (rb_entries) |ents| {
        if (rb_start + rb_count > ents.len) return error.InvalidArg;
        var total_bytes: u64 = 0;
        for (0..rb_count) |b| {
            const rq = fmt.RateQ4.fromU16(ents[rb_start + b].rate_q4) orelse return error.InvalidArg;
            total_bytes += 4 * @as(u64, g128) * fmt.ring128GroupBytes(rq);
        }
        sl.data_byte_off = ents[rb_start].data_rel_off;
        sl.data_byte_len = total_bytes;
    } else {
        const rb_bytes: u64 = 4 * @as(u64, g128) * fmt.ring128GroupBytes(uniform_rate);
        sl.data_byte_off = @as(u64, rb_start) * rb_bytes;
        sl.data_byte_len = @as(u64, rb_count) * rb_bytes;
    }
    return sl;
}

/// 128-aligned Row-TP slice (splits input cols K across `world` ranks).
pub fn planRow(
    rows: u32,
    cols: u32,
    uniform_rate: fmt.RateQ4,
    rank: u32,
    world: u32,
) fmt.Error!Slice {
    if (!validWorld(world) or rank >= world) return error.InvalidArg;
    if (rows == 0 or (rows & 127) != 0 or cols == 0 or (cols % world) != 0) return error.InvalidArg;
    const local_cols = cols / world;
    if ((local_cols & 127) != 0) return error.InvalidArg;

    const col_start = rank * local_cols;
    const local_g128 = local_cols >> 7;
    const n_tiles32 = rows >> 5;
    const n_rb128 = rows >> 7;
    const grp_b: u64 = fmt.ring128GroupBytes(uniform_rate);

    return .{
        .mode = .row,
        .rank = rank,
        .world = world,
        .row_start = 0,
        .row_count = rows,
        .col_start = col_start,
        .col_count = local_cols,
        .expert_start = 0,
        .expert_count = 1,
        .data_byte_off = @as(u64, col_start >> 7) * grp_b,
        .data_byte_len = @as(u64, n_tiles32) * @as(u64, local_g128) * grp_b,
        .scale_idx_off = col_start >> 7,
        .scale_count = n_rb128 * local_g128,
    };
}

/// Even EP-in-TP expert range slice over `num_experts` (supports `Tier.mixed_expert_bank`).
pub fn planExperts(
    num_experts: u32,
    expert_entries: ?[]const fmt.ExpertTierEntry,
    uniform_expert_bytes: u64,
    uniform_expert_scales: u32,
    rank: u32,
    world: u32,
) fmt.Error!Slice {
    if (!validWorld(world) or rank >= world) return error.InvalidArg;
    if (num_experts == 0 or (num_experts % world) != 0) return error.InvalidArg;

    const local_e = num_experts / world;
    const e_start = rank * local_e;
    var sl: Slice = .{
        .mode = .ep_in_tp,
        .rank = rank,
        .world = world,
        .expert_start = e_start,
        .expert_count = local_e,
    };
    if (expert_entries) |ents| {
        if (e_start + local_e > ents.len) return error.InvalidArg;
        var min_d: u64 = std.math.maxInt(u64);
        var max_d_end: u64 = 0;
        var min_s: u32 = std.math.maxInt(u32);
        var max_s_end: u64 = 0;
        for (ents[e_start .. e_start + local_e]) |ent| {
            const d_end = std.math.add(u64, ent.data_rel_off, ent.data_bytes) catch return error.Overflow;
            const s_end = std.math.add(u64, ent.scale_rel_off, ent.scale_bytes) catch return error.Overflow;
            if (ent.data_rel_off < min_d) min_d = ent.data_rel_off;
            if (d_end > max_d_end) max_d_end = d_end;
            if (ent.scale_rel_off < min_s) min_s = ent.scale_rel_off;
            if (s_end > max_s_end) max_s_end = s_end;
        }
        sl.data_byte_off = min_d;
        sl.data_byte_len = max_d_end - min_d;
        sl.scale_idx_off = min_s;
        sl.scale_count = std.math.cast(u32, max_s_end - min_s) orelse return error.Overflow;
    } else {
        sl.data_byte_off = @as(u64, e_start) * uniform_expert_bytes;
        sl.data_byte_len = @as(u64, local_e) * uniform_expert_bytes;
        sl.scale_idx_off = e_start * uniform_expert_scales;
        sl.scale_count = local_e * uniform_expert_scales;
    }
    return sl;
}

/// Slice and rebase a per-128-row-block rate table for a Col-TP rank.
pub fn sliceRowblkTable(
    src: []const fmt.RowblkRateEntry,
    col_slice: Slice,
    out: []fmt.RowblkRateEntry,
) fmt.Error!void {
    if (col_slice.mode != .col) return error.InvalidArg;
    const rb_start = col_slice.row_start >> 7;
    const rb_count = col_slice.row_count >> 7;
    if (rb_start + rb_count > src.len or out.len < rb_count) return error.InvalidArg;
    for (0..rb_count) |b| {
        var ent = src[rb_start + b];
        if (ent.data_rel_off < col_slice.data_byte_off) return error.InvalidArg;
        ent.rowblk_id = @intCast(b);
        ent.data_rel_off -= col_slice.data_byte_off;
        out[b] = ent;
    }
}

/// Slice and rebase a `Tier.mixed_expert_bank` descriptor table for an EP-in-TP rank.
pub fn sliceExpertBank(
    src: []const fmt.ExpertTierEntry,
    ep_slice: Slice,
    out: []fmt.ExpertTierEntry,
) fmt.Error!void {
    if (ep_slice.mode != .ep_in_tp) return error.InvalidArg;
    if (ep_slice.expert_start + ep_slice.expert_count > src.len or out.len < ep_slice.expert_count) {
        return error.InvalidArg;
    }
    for (0..ep_slice.expert_count) |i| {
        var ent = src[ep_slice.expert_start + i];
        if (ent.data_rel_off < ep_slice.data_byte_off or ent.scale_rel_off < ep_slice.scale_idx_off) {
            return error.InvalidArg;
        }
        ent.expert_id = @intCast(i);
        ent.data_rel_off -= ep_slice.data_byte_off;
        ent.scale_rel_off -= ep_slice.scale_idx_off;
        out[i] = ent;
    }
}

/// Extract deterministic FWHT-128 sign slice `[start .. start + out.len)` matching `fmt.genSigns`.
pub fn genSignsSlice(gpa: std.mem.Allocator, seed: u64, total_len: usize, start: usize, out: []f32) !void {
    if (start > total_len or out.len > total_len - start) return error.InvalidArg;
    if (out.len == 0) return;
    const full = try gpa.alloc(f32, total_len);
    defer gpa.free(full);
    fmt.genSigns(seed, full);
    @memcpy(out, full[start .. start + out.len]);
}
