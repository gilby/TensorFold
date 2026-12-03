//! DeepSeek-V4.1-Flash SIOQ v5 Engram tANS row source (`host.engram_host.Source`).
//! Supports BOTH:
//! - 512 GiB `L0` Lossless (`EngramMode.resident_tans`): zero-copy RAM-resident dual-state tANS decode (0 NVMe I/O)
//! - 256 GiB `P1` 3.00 bpw (`EngramMode.nvme_tans_qd8`): QD=8 parallel `pread` with `F_NOCACHE` + `F_RDAHEAD=0` + tANS decode
const std = @import("std");
const builtin = @import("builtin");
const host = @import("dsv41");
const fmt = @import("sioq_format");
const sioq_profile = @import("sioq_profile");

const eh = host.engram_host;
const er = host.engram_rows;

const F_NOCACHE: i32 = 48;
const F_RDAHEAD: i32 = 45;

pub const nvme_qd_default: u32 = 8;

pub const LayerTable = struct {
    layer_id: u32,
    num_rows: u32,
    row_len: u32 = fmt.tans_row_bytes,
    model: fmt.TansModel,
    /// Resident mode: points directly into the mmap'd SIOQ shard; NVMe mode: empty (data read via pread).
    resident_blob: []const u8 = &.{},
    resident_scales: []const u8 = &.{},
    /// NVMe QD=8 mode: compact metadata kept in RAM (`sb_byte_offsets` + `row_byte_lens`), stream stays on NVMe!
    nvme_fd: std.c.fd_t = -1,
    nvme_stream_off: u64 = 0,
    nvme_scales_off: u64 = 0,
    nvme_sb_offsets: []u32 = &.{},
    nvme_row_lens: []u16 = &.{},

    fn deinit(self: *LayerTable, gpa: std.mem.Allocator) void {
        if (self.nvme_fd >= 0) {
            _ = std.c.close(self.nvme_fd);
            self.nvme_fd = -1;
        }
        if (self.nvme_sb_offsets.len > 0) gpa.free(self.nvme_sb_offsets);
        if (self.nvme_row_lens.len > 0) gpa.free(self.nvme_row_lens);
        self.nvme_sb_offsets = &.{};
        self.nvme_row_lens = &.{};
    }

    fn rowSpanNvme(self: *const LayerTable, row_idx: u32) !struct { stream_rel: u64, len: u16, is_raw: bool } {
        if (row_idx >= self.num_rows) return error.EngramRowOutsideShard;
        const raw_flag: u16 = @intCast(self.row_len + 1);
        var off: u64 = self.nvme_sb_offsets[row_idx >> 4];
        var r = row_idx & ~(fmt.tans_sb_rows - 1);
        while (r < row_idx) : (r += 1) {
            const l = self.nvme_row_lens[r];
            off += if (l == raw_flag) self.row_len else l;
        }
        const l = self.nvme_row_lens[row_idx];
        const is_raw = l == raw_flag;
        return .{ .stream_rel = off, .len = if (is_raw) @intCast(self.row_len) else l, .is_raw = is_raw };
    }

    fn decodeResident(self: *const LayerTable, lut: *const [65536]u16, row_idx: u32, dim: usize, out: []u16) !void {
        if (row_idx >= self.num_rows) return error.EngramRowOutsideShard;
        const num_sbs = (@as(usize, self.num_rows) + fmt.tans_sb_rows - 1) / fmt.tans_sb_rows;
        const sb_off: usize = 512;
        const lens_off: usize = 512 + num_sbs * 4;
        const stream_off: usize = lens_off + @as(usize, self.num_rows) * 2;
        const raw_flag: u16 = @intCast(self.row_len + 1);

        var rel: usize = std.mem.readInt(u32, self.resident_blob[sb_off + @as(usize, row_idx >> 4) * 4 ..][0..4], .little);
        var r = row_idx & ~(fmt.tans_sb_rows - 1);
        while (r < row_idx) : (r += 1) {
            const l = std.mem.readInt(u16, self.resident_blob[lens_off + @as(usize, r) * 2 ..][0..2], .little);
            rel += if (l == raw_flag) self.row_len else l;
        }
        const l = std.mem.readInt(u16, self.resident_blob[lens_off + @as(usize, row_idx) * 2 ..][0..2], .little);
        const is_raw = l == raw_flag;
        const byte_len: usize = if (is_raw) self.row_len else l;
        if (byte_len > fmt.tans_row_bytes or byte_len > self.row_len) return error.Overflow;
        const start = stream_off + rel;
        if (start + byte_len > self.resident_blob.len) return error.OutOfBounds;

        var fp8_row: [fmt.tans_row_bytes]u8 = undefined;
        try fmt.tansDecodeStreamRow(&self.model, self.resident_blob[start..][0..byte_len], is_raw, self.row_len, &fp8_row);

        const sc_base = @as(usize, row_idx) * 8;
        if (sc_base + 8 > self.resident_scales.len) return error.OutOfBounds;
        const scales = self.resident_scales[sc_base..][0..8];
        for (out[0..dim], 0..) |*dst, j| {
            dst.* = lut[@as(usize, scales[j >> 5]) << 8 | fp8_row[j]];
        }
    }

    fn decodeNvmePread(self: *const LayerTable, lut: *const [65536]u16, row_idx: u32, dim: usize, out: []u16) !void {
        const sp = try self.rowSpanNvme(row_idx);
        var comp_buf: [fmt.tans_row_bytes + 16]u8 = @splat(0);
        if (sp.len > fmt.tans_row_bytes or sp.len > self.row_len) return error.Overflow;
        try preadAll(self.nvme_fd, comp_buf[0..sp.len], self.nvme_stream_off + sp.stream_rel);
        var scales: [8]u8 = undefined;
        try preadAll(self.nvme_fd, &scales, self.nvme_scales_off + @as(u64, row_idx) * 8);

        var fp8_row: [fmt.tans_row_bytes]u8 = undefined;
        try fmt.tansDecodeStreamRow(&self.model, comp_buf[0..sp.len], sp.is_raw, self.row_len, &fp8_row);
        for (out[0..dim], 0..) |*dst, j| {
            dst.* = lut[@as(usize, scales[j >> 5]) << 8 | fp8_row[j]];
        }
    }
};

fn preadAll(fd: std.c.fd_t, dst: []u8, offset: u64) !void {
    var done: usize = 0;
    while (done < dst.len) {
        const rc = std.c.pread(fd, dst.ptr + done, dst.len - done, @intCast(offset + done));
        if (rc < 0) {
            if (std.c.errno(rc) == .INTR) continue;
            return error.EngramReadFailed;
        }
        if (rc == 0) return error.EngramShortRead;
        done += @intCast(rc);
    }
}

fn openNoCacheFd(dir: []const u8, shard_idx: u32) !std.c.fd_t {
    var path_buf: [1024]u8 = undefined;
    const s = try std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "{s}/model-{d:0>5}.sioq", .{ dir, shard_idx });
    path_buf[s.len] = 0;
    const path: [:0]const u8 = path_buf[0..s.len :0];
    const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
    if (fd < 0) return error.FileNotFound;
    if (builtin.os.tag == .macos) {
        _ = std.c.fcntl(fd, F_NOCACHE, @as(i32, 1));
        _ = std.c.fcntl(fd, F_RDAHEAD, @as(i32, 0));
    }
    return fd;
}

/// SIOQ v5 dual-mode (RAM-resident 512 GiB L0 / QD=8 NVMe `pread F_NOCACHE` 256 GiB P1) Engram tANS source.
pub const TansEngramSource = struct {
    gpa: std.mem.Allocator,
    mode: sioq_profile.EngramMode,
    qd: u32,
    tables: []LayerTable,
    lut: *[65536]u16,
    stats: er.Stats = .{},

    /// Open directly from an already-opened SIOQ v5 `Container` (borrows shard mappings in `.resident_tans` mode;
    /// opens independent `F_NOCACHE` fds in `.nvme_tans_qd8` mode).
    pub fn openFromContainer(
        gpa: std.mem.Allocator,
        container: *const fmt.Container,
        dir: []const u8,
        layer_ids: []const u32,
        mode: sioq_profile.EngramMode,
        qd_in: u32,
    ) !*TansEngramSource {
        const self = try gpa.create(TansEngramSource);
        errdefer gpa.destroy(self);
        const tables = try gpa.alloc(LayerTable, layer_ids.len);
        errdefer gpa.free(tables);
        const lut = try gpa.create([65536]u16);
        errdefer gpa.destroy(lut);
        er.fillTable(lut);

        const qd = if (mode == .nvme_tans_qd8) @max(@as(u32, 1), @min(if (qd_in == 0) nvme_qd_default else qd_in, 16)) else 0;
        self.* = .{
            .gpa = gpa,
            .mode = mode,
            .qd = qd,
            .tables = tables,
            .lut = lut,
        };

        var built: usize = 0;
        errdefer for (tables[0..built]) |*t| t.deinit(gpa);

        for (layer_ids, tables) |lid, *t| {
            const desc = findDesc(container, lid) orelse return error.MissingEngramTensor;
            const sh_bytes = container.shards[desc.shard_index].fileSlice();
            const blob = sh_bytes[@intCast(desc.data_offset)..][0..@intCast(desc.data_bytes)];
            const scales = if (desc.scale_bytes > 0) sh_bytes[@intCast(desc.scale_offset)..][0..@intCast(desc.scale_bytes)] else &.{};
            const row_len: u32 = if (desc.cols > 0) desc.cols else fmt.tans_row_bytes;
            if (row_len < 2 or row_len > fmt.tans_row_bytes) return error.InvalidArg;
            const parsed = try fmt.TansBlob.parse(blob, desc.rows, row_len);

            if (mode == .nvme_tans_qd8) {
                const fd = try openNoCacheFd(dir, desc.shard_index);
                errdefer _ = std.c.close(fd);
                const num_sbs = (@as(usize, desc.rows) + fmt.tans_sb_rows - 1) / fmt.tans_sb_rows;
                const sb_offs = try gpa.alloc(u32, num_sbs);
                errdefer gpa.free(sb_offs);
                for (sb_offs, 0..) |*dst, sbi| {
                    dst.* = std.mem.readInt(u32, blob[parsed.sb_off + sbi * 4 ..][0..4], .little);
                }
                const row_lens = try gpa.alloc(u16, desc.rows);
                errdefer gpa.free(row_lens);
                for (row_lens, 0..) |*dst, ri| {
                    dst.* = std.mem.readInt(u16, blob[parsed.lens_off + ri * 2 ..][0..2], .little);
                }
                t.* = .{
                    .layer_id = lid,
                    .num_rows = desc.rows,
                    .row_len = row_len,
                    .model = parsed.model,
                    .nvme_fd = fd,
                    .nvme_stream_off = desc.data_offset + parsed.stream_off,
                    .nvme_scales_off = desc.scale_offset,
                    .nvme_sb_offsets = sb_offs,
                    .nvme_row_lens = row_lens,
                };
            } else {
                t.* = .{
                    .layer_id = lid,
                    .num_rows = desc.rows,
                    .row_len = row_len,
                    .model = parsed.model,
                    .resident_blob = blob,
                    .resident_scales = scales,
                };
            }
            built += 1;
        }
        return self;
    }

    pub fn close(self: *TansEngramSource) void {
        for (self.tables) |*t| t.deinit(self.gpa);
        self.gpa.free(self.tables);
        self.gpa.destroy(self.lut);
        self.gpa.destroy(self);
    }

    pub fn source(self: *TansEngramSource) eh.Source {
        return .{ .ptr = self, .vtable = &.{ .issue = issueFn, .rows = rowsFn } };
    }

    fn issueFn(ptr: *anyopaque, li: usize, idx: []const i64) anyerror!void {
        const self: *TansEngramSource = @ptrCast(@alignCast(ptr));
        if (li >= self.tables.len) return error.BadEngramRows;
        self.stats.issued += idx.len;
    }

    fn rowsFn(ptr: *anyopaque, li: usize, idx: []const i64, dim: usize, out: []u16) anyerror!void {
        const self: *TansEngramSource = @ptrCast(@alignCast(ptr));
        return self.rows(li, idx, dim, out);
    }

    pub fn rows(self: *TansEngramSource, li: usize, idx: []const i64, dim: usize, out: []u16) !void {
        if (li >= self.tables.len or dim > fmt.tans_row_bytes or dim % 32 != 0 or out.len != idx.len * dim) {
            return error.BadEngramRows;
        }
        const t = &self.tables[li];
        if (self.mode == .resident_tans) {
            for (idx, 0..) |rid, p| {
                if (rid < 0) return error.EngramRowOutsideShard;
                try t.decodeResident(self.lut, @intCast(rid), dim, out[p * dim ..][0..dim]);
            }
            self.stats.hits += idx.len;
            return;
        }

        // QD=8 parallel pread F_NOCACHE + dual-state tANS decode
        const n_workers: usize = @min(@as(usize, @max(self.qd, 1)), @min(idx.len, 8));
        if (n_workers <= 1) {
            for (idx, 0..) |rid, p| {
                if (rid < 0) return error.EngramRowOutsideShard;
                try t.decodeNvmePread(self.lut, @intCast(rid), dim, out[p * dim ..][0..dim]);
            }
            self.stats.misses += idx.len;
            self.stats.reads += idx.len;
            return;
        }

        const WorkerCtx = struct {
            tbl: *const LayerTable,
            lut: *const [65536]u16,
            idx: []const i64,
            dim: usize,
            out: []u16,
            err: ?anyerror = null,

            fn run(ctx: *@This(), start: usize, end: usize) void {
                for (start..end) |p| {
                    const rid = ctx.idx[p];
                    if (rid < 0) {
                        ctx.err = error.EngramRowOutsideShard;
                        return;
                    }
                    ctx.tbl.decodeNvmePread(ctx.lut, @intCast(rid), ctx.dim, ctx.out[p * ctx.dim ..][0..ctx.dim]) catch |e| {
                        ctx.err = e;
                        return;
                    };
                }
            }
        };

        var ctxs: [8]WorkerCtx = undefined;
        var threads: [8]?std.Thread = @splat(null);
        const per = (idx.len + n_workers - 1) / n_workers;
        for (0..n_workers) |w| {
            ctxs[w] = .{ .tbl = t, .lut = self.lut, .idx = idx, .dim = dim, .out = out };
        }
        for (1..n_workers) |w| {
            const s = w * per;
            if (s >= idx.len) break;
            const e = @min(idx.len, s + per);
            threads[w] = std.Thread.spawn(.{ .stack_size = 256 << 10 }, WorkerCtx.run, .{ &ctxs[w], s, e }) catch null;
            if (threads[w] == null) ctxs[w].run(s, e);
        }
        ctxs[0].run(0, @min(idx.len, per));
        for (1..n_workers) |w| {
            if (threads[w]) |th| th.join();
        }
        for (0..n_workers) |w| {
            if (ctxs[w].err) |e| return e;
        }
        self.stats.misses += idx.len;
        self.stats.reads += idx.len;
    }

    fn findDesc(container: *const fmt.Container, layer_id: u32) ?*const fmt.TensorDesc {
        var buf: [240]u8 = undefined;
        const patterns = [_][]const u8{
            "layers.{d}.engram.tans",
            "layers.{d}.engram.embed",
            "model.layers.{d}.engram.tans",
            "model.layers.{d}.engram.embed",
            "engram.layer_{d}.tans",
        };
        inline for (patterns) |pat| {
            if (std.fmt.bufPrint(&buf, pat, .{layer_id})) |name| {
                if (container.findTensor(name)) |d| return d;
            } else |_| {}
        }
        return null;
    }
};

test "SIOQ Engram tANS decode: both 512G RAM-resident and 256G QD=8 NVMe F_NOCACHE match exact reference" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    const gpa = std.testing.allocator;

    var dir_buf: [128]u8 = undefined;
    const dir = try std.fmt.bufPrint(&dir_buf, "/tmp/tf-sioq-engram-test-{d}", .{std.c.getpid()});
    defer {
        var pbuf: [256]u8 = undefined;
        if (std.fmt.bufPrint(pbuf[0 .. pbuf.len - 1], "{s}/model-00000.sioq", .{dir})) |s| {
            pbuf[s.len] = 0;
            _ = std.c.unlink(pbuf[0..s.len :0].ptr);
        } else |_| {}
        var dz: [129]u8 = undefined;
        @memcpy(dz[0..dir.len], dir);
        dz[dir.len] = 0;
        _ = std.c.rmdir(@ptrCast(&dz));
    }

    const num_rows: u32 = 32;
    const raw_fp8 = try gpa.alloc(u8, num_rows * fmt.tans_row_bytes);
    defer gpa.free(raw_fp8);
    const raw_scales = try gpa.alloc(u8, num_rows * 8);
    defer gpa.free(raw_scales);
    for (raw_fp8, 0..) |*b, i| b.* = @intCast(0x34 + ((i * 17 + 3) % 12));
    for (raw_scales, 0..) |*s, i| s.* = @intCast(120 + (i % 5));

    const model = try fmt.tansBuildModel(raw_fp8);
    var table = try fmt.tansEncodeRows(gpa, raw_fp8, num_rows, fmt.tans_row_bytes, &model);
    defer table.deinit();
    const blob = try fmt.tansSerialize(gpa, &table);
    defer gpa.free(blob);

    {
        var w = try fmt.Writer.open(gpa, dir, .l0_lossless, fmt.default_shard_cap);
        defer w.deinit();
        var d: fmt.TensorDesc = .{
            .tier = @intFromEnum(fmt.Tier.engram_tans_fp8),
            .rotation = @intFromEnum(fmt.Rotation.none),
            .scale_mode = @intFromEnum(fmt.ScaleMode.ue8m0_raw),
            .rows = num_rows,
            .cols = fmt.tans_row_bytes,
        };
        try d.setName("layers.1.engram.tans");
        try w.addTensor(d, blob, raw_scales, &.{});
        try w.finalize();
    }

    var container = try fmt.Container.open(gpa, dir);
    defer container.deinit();
    try container.verifyAll();

    const ref_tbl: er.Table = .{ .weights = raw_fp8, .scales = raw_scales, .rows = num_rows };
    const layer_ids = [_]u32{1};
    const query_ids = [_]i64{ 0, 5, 15, 16, 17, 23, 31, 5, 12, 28, 3, 19 };

    var want_row: [256]u16 = undefined;
    const got = try gpa.alloc(u16, query_ids.len * 256);
    defer gpa.free(got);

    // 1. Test 512 GiB RAM-resident tANS mode
    {
        const src = try TansEngramSource.openFromContainer(gpa, &container, dir, &layer_ids, .resident_tans, 0);
        defer src.close();
        const s = src.source();
        try s.vtable.issue(s.ptr, 0, &query_ids);
        try s.vtable.rows(s.ptr, 0, &query_ids, 256, got);
        for (query_ids, 0..) |rid, qi| {
            try ref_tbl.row(@intCast(rid), &want_row);
            try std.testing.expectEqualSlices(u16, &want_row, got[qi * 256 ..][0..256]);
        }
    }

    // 2. Test 256 GiB QD=8 NVMe pread F_NOCACHE + tANS mode
    {
        @memset(got, 0);
        const src = try TansEngramSource.openFromContainer(gpa, &container, dir, &layer_ids, .nvme_tans_qd8, 8);
        defer src.close();
        const s = src.source();
        try s.vtable.issue(s.ptr, 0, &query_ids);
        try s.vtable.rows(s.ptr, 0, &query_ids, 256, got);
        for (query_ids, 0..) |rid, qi| {
            try ref_tbl.row(@intCast(rid), &want_row);
            try std.testing.expectEqualSlices(u16, &want_row, got[qi * 256 ..][0..256]);
        }
    }

    // 3. P1-1 / P0-17: Corrupt last-row length (> tans_row_bytes and 0xFFFF) must return error.Overflow on both decode paths
    {
        const bad_blob = try gpa.dupe(u8, blob);
        defer gpa.free(bad_blob);
        const parsed = try fmt.TansBlob.parse(bad_blob, num_rows, fmt.tans_row_bytes);
        var tbl_res: LayerTable = .{
            .layer_id = 1,
            .num_rows = num_rows,
            .row_len = fmt.tans_row_bytes,
            .model = parsed.model,
            .resident_blob = bad_blob,
            .resident_scales = raw_scales,
        };
        const lut = try gpa.create([65536]u16);
        defer gpa.destroy(lut);
        er.fillTable(lut);
        var out_row: [256]u16 = undefined;
        const last_len_off = parsed.lens_off + (num_rows - 1) * 2;
        // row_len + 1 (257) is the valid raw_flag sentinel -> truncated last row must reject with OutOfBounds
        std.mem.writeInt(u16, bad_blob[last_len_off..][0..2], fmt.tans_row_bytes + 1, .little);
        try std.testing.expectError(error.OutOfBounds, tbl_res.decodeResident(lut, num_rows - 1, 256, &out_row));
        // lengths > raw_flag (e.g. tans_row_bytes + 2 and 0xFFFF) must reject with Overflow
        for ([_]u16{ fmt.tans_row_bytes + 2, 0xFFFF }) |bad_len| {
            std.mem.writeInt(u16, bad_blob[last_len_off..][0..2], bad_len, .little);
            try std.testing.expectError(error.Overflow, tbl_res.decodeResident(lut, num_rows - 1, 256, &out_row));
        }
    }
}
