//! Direct zero-copy TFQ5 v5 (`.tffp5` + `pw_v5_tables.bin`) loader and grouped Metal MoE dispatch for DeepSeek-V4.1-Flash.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const tfq5 = @import("tfq3_format").tfq5;
const glue = @import("glue.zig");

pub const Ref = glue.Ref;

pub const TileArgs = extern struct {
    grid_x_up: u32,
    grid_x_down: u32,
    tile_r: u32,
    max_tiles: u32,
};

pub const MoeArgs = extern struct {
    dims: u32,
    inter: u32,
    experts: u32,
    topk: u32,
    swiglu_limit: f32,
    pad0: u32 = 0,
    pad1: u32 = 0,
    pad2: u32 = 0,
};

/// Mapped read-only `.tffp5` shard wrapped zero-copy into a Metal buffer.
pub const MappedShard = struct {
    raw_map: []align(std.heap.page_size_min) u8,
    file_len: usize,
    buf: mtl.Buffer,

    pub fn open(device: mtl.Device, path: []const u8) !MappedShard {
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        if (path.len >= path_buf.len) return error.NameTooLong;
        @memcpy(path_buf[0..path.len], path);
        path_buf[path.len] = 0;
        const fd = std.c.open(@ptrCast(path_buf[0..path.len :0]), .{ .ACCMODE = .RDONLY });
        if (fd < 0) return error.FileNotFound;
        defer _ = std.c.close(fd);

        var st: std.c.Stat = undefined;
        if (std.c.fstat(fd, &st) != 0) return error.InvalidTfq5Shard;
        const file_len: usize = std.math.cast(usize, st.size) orelse return error.InvalidTfq5Shard;
        if (file_len < tfq5.align_16k) return error.InvalidTfq5Shard;

        const page = std.heap.pageSize();
        const map_len = std.mem.alignForward(usize, file_len, page);
        const raw_map = try std.posix.mmap(null, map_len, .{ .READ = true }, .{ .TYPE = .PRIVATE }, fd, 0);
        errdefer std.posix.munmap(raw_map);

        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const buf = try device.bufferNoCopy(@ptrCast(raw_map.ptr), map_len, opts);
        return .{ .raw_map = raw_map, .file_len = file_len, .buf = buf };
    }

    pub fn fileSlice(self: *const MappedShard) []const u8 {
        return self.raw_map[0..self.file_len];
    }

    pub fn deinit(self: *MappedShard) void {
        self.buf.deinit();
        std.posix.munmap(self.raw_map);
    }
};

/// Per-layer zero-copy TFQ5 MoE view attached to `weights.Layer`.
pub const Layer = struct {
    layer: u32,
    words: Ref,
    scales: Ref,
    su_sv: Ref,
    metas: Ref,
    lut_fp16: Ref,
    num_experts: u32,
    dims: u32,
    inter: u32,
};

/// Whole-model TFQ5 v5 MoE pack (`pw_v5_tables.bin` + `moe_L{00..L-1}.tffp5`).
pub const Pack = struct {
    gpa: std.mem.Allocator,
    tables_buf: mtl.Buffer,
    shards: []?MappedShard,
    meta_bufs: []?mtl.Buffer,
    layers: []?Layer,
    total_bytes: u64 = 0,
    num_shards: u32 = 0,

    /// True if `dir` contains `pw_v5_tables.bin` (with `PWV5` v5 magic) and `moe_L00.tffp5` (or `layer_00.tffp5`).
    pub fn hasPack(dir: []const u8) bool {
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const tbl_path = std.fmt.bufPrint(&pbuf, "{s}/pw_v5_tables.bin", .{dir}) catch return false;
        if (!checkMagic(tbl_path, tfq5.magic_pwv5)) return false;
        const s0 = std.fmt.bufPrint(&pbuf, "{s}/moe_L00.tffp5", .{dir}) catch return false;
        if (checkMagic(s0, tfq5.magic_tfp5)) return true;
        const s1 = std.fmt.bufPrint(&pbuf, "{s}/layer_00.tffp5", .{dir}) catch return false;
        return checkMagic(s1, tfq5.magic_tfp5);
    }

    fn checkMagic(path: []const u8, want_magic: u32) bool {
        var zbuf: [std.fs.max_path_bytes]u8 = undefined;
        if (path.len >= zbuf.len) return false;
        @memcpy(zbuf[0..path.len], path);
        zbuf[path.len] = 0;
        const fd = std.c.open(@ptrCast(zbuf[0..path.len :0]), .{ .ACCMODE = .RDONLY });
        if (fd < 0) return false;
        defer _ = std.c.close(fd);
        var hdr: [8]u8 = undefined;
        const n = std.c.read(fd, &hdr, hdr.len);
        if (n != hdr.len) return false;
        return std.mem.readInt(u32, hdr[0..4], .little) == want_magic and
            std.mem.readInt(u32, hdr[4..8], .little) == tfq5.format_version;
    }

    fn findLayerPath(gpa: std.mem.Allocator, dir: []const u8, layer: usize) !?[]u8 {
        const p0 = try std.fmt.allocPrint(gpa, "{s}/moe_L{d:0>2}.tffp5", .{ dir, layer });
        if (checkMagic(p0, tfq5.magic_tfp5)) return p0;
        gpa.free(p0);
        const p1 = try std.fmt.allocPrint(gpa, "{s}/layer_{d:0>2}.tffp5", .{ dir, layer });
        if (checkMagic(p1, tfq5.magic_tfp5)) return p1;
        gpa.free(p1);
        return null;
    }

    pub fn open(
        gpa: std.mem.Allocator,
        io: std.Io,
        device: mtl.Device,
        dir: []const u8,
        num_layers: u32,
        num_experts: u32,
        hidden: u32,
        inter: u32,
    ) !Pack {
        const tbl_path = try std.fs.path.join(gpa, &.{ dir, "pw_v5_tables.bin" });
        defer gpa.free(tbl_path);
        const tbl_bytes = try std.Io.Dir.cwd().readFileAlloc(io, tbl_path, gpa, .limited(32 << 10));
        defer gpa.free(tbl_bytes);
        _ = try tfq5.validatePwV5Tables(tbl_bytes);

        const tables_buf = try device.buffer(tbl_bytes.len, mtl.ResourceOptions.shared);
        errdefer tables_buf.deinit();
        @memcpy(tables_buf.contents()[0..tbl_bytes.len], tbl_bytes);

        const shards = try gpa.alloc(?MappedShard, num_layers);
        errdefer gpa.free(shards);
        @memset(shards, null);

        const meta_bufs = try gpa.alloc(?mtl.Buffer, num_layers);
        errdefer gpa.free(meta_bufs);
        @memset(meta_bufs, null);

        const layers = try gpa.alloc(?Layer, num_layers);
        errdefer gpa.free(layers);
        @memset(layers, null);

        var pack: Pack = .{
            .gpa = gpa,
            .tables_buf = tables_buf,
            .shards = shards,
            .meta_bufs = meta_bufs,
            .layers = layers,
            .total_bytes = tbl_bytes.len,
        };
        errdefer pack.deinit();

        const verify_xxh = std.c.getenv("TF_TFQ5_VERIFY") != null;
        for (0..num_layers) |l| {
            const path_opt = try findLayerPath(gpa, dir, l);
            const path = path_opt orelse continue;
            defer gpa.free(path);

            var ms = try MappedShard.open(device, path);
            errdefer ms.deinit();

            const parsed = if (verify_xxh)
                try tfq5.validateTfp5Shard(ms.fileSlice())
            else
                try parseTfp5Fast(ms.fileSlice());
            const metas = try tfq5.mixed.buildMoeMetas(gpa, parsed, num_experts, hidden, inter, 0, num_experts);
            defer gpa.free(metas);

            const meta_bytes = std.mem.sliceAsBytes(metas);
            const mbuf = try device.buffer(meta_bytes.len, mtl.ResourceOptions.shared);
            errdefer mbuf.deinit();
            @memcpy(mbuf.contents()[0..meta_bytes.len], meta_bytes);

            const h = parsed.header;
            pack.shards[l] = ms;
            pack.meta_bufs[l] = mbuf;
            pack.layers[l] = .{
                .layer = @intCast(l),
                .words = .{ .buf = ms.buf, .off = @intCast(h.off_weights) },
                .scales = .{ .buf = ms.buf, .off = @intCast(h.off_scales) },
                .su_sv = .{ .buf = ms.buf, .off = @intCast(h.off_su_sv) },
                .metas = .{ .buf = mbuf, .off = 0 },
                .lut_fp16 = .{ .buf = pack.tables_buf, .off = tfq5.lut_fp16_offset },
                .num_experts = num_experts,
                .dims = hidden,
                .inter = inter,
            };
            pack.total_bytes += ms.file_len + meta_bytes.len;
            pack.num_shards += 1;
        }
        std.log.info("dsv41 metal: zero-copy loaded TFQ5 v5 pack ({d} layer shards, {d} MiB)", .{
            pack.num_shards,
            pack.total_bytes >> 20,
        });
        return pack;
    }

    /// Fast header & geometry validation (skips full 190 GiB XXH64 scan on boot unless `TF_TFQ5_VERIFY=1`).
    fn parseTfp5Fast(bytes: []const u8) !tfq5.Tfp5Shard {
        if (bytes.len < @sizeOf(tfq5.Tfp5Header)) return error.InvalidTfq5Shard;
        const h = std.mem.bytesToValue(tfq5.Tfp5Header, bytes[0..@sizeOf(tfq5.Tfp5Header)]);
        if (h.magic != tfq5.magic_tfp5 or h.version != tfq5.format_version or h.num_tensors == 0) {
            return error.InvalidTfq5Shard;
        }
        const meta_start = @sizeOf(tfq5.Tfp5Header);
        const meta_end = meta_start + @as(usize, h.num_tensors) * @sizeOf(tfq5.Tfp5TensorMeta);
        if (meta_end > h.off_scales or h.off_scales > h.off_su_sv or h.off_su_sv > h.off_weights) {
            return error.InvalidTfq5Shard;
        }
        const w_end: usize = @intCast(h.off_weights + h.total_weight_words * 4);
        const s_end: usize = @intCast(h.off_scales + h.total_scale_halfs * 2);
        if (w_end > bytes.len or s_end > h.off_su_sv) return error.InvalidTfq5Shard;
        return .{
            .bytes = bytes,
            .header = h,
            .metas = std.mem.bytesAsSlice(tfq5.Tfp5TensorMeta, bytes[meta_start..meta_end]),
            .scales = std.mem.bytesAsSlice(u16, bytes[@intCast(h.off_scales)..s_end]),
            .su_sv = std.mem.bytesAsSlice(u16, bytes[@intCast(h.off_su_sv)..@intCast(h.off_weights)]),
            .weights = std.mem.bytesAsSlice(u32, bytes[@intCast(h.off_weights)..w_end]),
        };
    }

    pub fn layerView(self: *const Pack, layer: u32) ?Layer {
        if (layer >= self.layers.len) return null;
        return self.layers[layer];
    }

    pub fn appendBuffers(self: *const Pack, a: std.mem.Allocator, out: *std.ArrayList(mtl.Buffer)) !void {
        try out.append(a, self.tables_buf);
        for (self.shards) |ms_opt| if (ms_opt) |ms| try out.append(a, ms.buf);
        for (self.meta_bufs) |mb_opt| if (mb_opt) |mb| try out.append(a, mb);
    }

    pub fn deinit(self: *Pack) void {
        for (self.shards) |*ms_opt| if (ms_opt.*) |*ms| ms.deinit();
        for (self.meta_bufs) |mb_opt| if (mb_opt) |mb| mb.deinit();
        self.gpa.free(self.shards);
        self.gpa.free(self.meta_bufs);
        self.gpa.free(self.layers);
        self.tables_buf.deinit();
    }
};

pub const Pipelines = struct {
    make_tiles: mtl.Pipeline,
    moe_up: mtl.Pipeline,
    moe_down: mtl.Pipeline,
    moe_pf_up: ?mtl.Pipeline = null,
    moe_pf_down: ?mtl.Pipeline = null,
    indirect_buf: mtl.Buffer,
    tiles_buf: mtl.Buffer,
    has_nax: bool = false,

    pub const max_tiles: u32 = 8192;

    pub fn load(device: mtl.Device) !Pipelines {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const has_nax = device.tensorUnits() and std.c.getenv("TF_DSV41_FORCE_M3") == null;
        const opts: mtl.CompileOptions = .{
            .math_mode = .safe,
            .math_functions = .fast,
            .language = if (has_nax) mtl.types.languageVersion(4, 1) else mtl.types.languageVersion(3, 2),
        };
        const lib = mtl.Library.fromSource(device, sources.sioq.tfq5_fitq_dsv41, opts) catch
            try mtl.Library.fromSource(device, sources.sioq.tfq5_fitq_dsv41, mtl.CompileOptions.mlx());
        defer lib.deinit();

        const make_tiles = try mtl.Pipeline.init(device, lib, "tf_dsv41_ext_make_tiles", false);
        errdefer make_tiles.deinit();
        const moe_up = try mtl.Pipeline.init(device, lib, "tf_dsv41_tfq5_moe_up", false);
        errdefer moe_up.deinit();
        const moe_down = try mtl.Pipeline.init(device, lib, "tf_dsv41_tfq5_moe_down", false);
        errdefer moe_down.deinit();

        var pf_up: ?mtl.Pipeline = null;
        var pf_down: ?mtl.Pipeline = null;
        if (has_nax) {
            pf_up = try mtl.Pipeline.init(device, lib, "tf_dsv41_tfq5_moe_pf_up", false);
            errdefer if (pf_up) |p| p.deinit();
            pf_down = try mtl.Pipeline.init(device, lib, "tf_dsv41_tfq5_moe_pf_down", false);
            errdefer if (pf_down) |p| p.deinit();
        }

        const indirect_buf = try device.buffer(64, mtl.ResourceOptions.shared);
        errdefer indirect_buf.deinit();
        const tiles_buf = try device.buffer((@as(usize, max_tiles) + 1) * 16, mtl.ResourceOptions.shared);
        errdefer tiles_buf.deinit();

        return .{
            .make_tiles = make_tiles,
            .moe_up = moe_up,
            .moe_down = moe_down,
            .moe_pf_up = pf_up,
            .moe_pf_down = pf_down,
            .indirect_buf = indirect_buf,
            .tiles_buf = tiles_buf,
            .has_nax = has_nax,
        };
    }

    pub fn deinit(self: *Pipelines) void {
        self.tiles_buf.deinit();
        self.indirect_buf.deinit();
        if (self.moe_pf_down) |p| p.deinit();
        if (self.moe_pf_up) |p| p.deinit();
        self.moe_down.deinit();
        self.moe_up.deinit();
        self.make_tiles.deinit();
    }
};

/// Encodes grouped TFQ5 MoE (`make_tiles` -> `up+SwiGLU` -> `down*wts -> eout`).
pub fn encodeMoe(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    lyr: *const Layer,
    hn2: Ref,
    slots: Ref,
    nslots: Ref,
    pairs: Ref,
    wts: Ref,
    act: Ref,
    eout: Ref,
    rows: u32,
    topk: u32,
    swiglu_limit: f32,
) void {
    const use_nax = p.has_nax and p.moe_pf_up != null and p.moe_pf_down != null and rows >= 16;
    const tile_r: u32 = if (use_nax) 32 else 4;
    const tile_args: TileArgs = .{
        .grid_x_up = lyr.inter >> 7,
        .grid_x_down = lyr.dims >> 7,
        .tile_r = tile_r,
        .max_tiles = Pipelines.max_tiles,
    };
    e.setPipeline(p.make_tiles);
    e.setBuffer(slots.buf, slots.off, 0);
    e.setBuffer(nslots.buf, nslots.off, 1);
    e.setBuffer(p.tiles_buf, 0, 2);
    e.setBuffer(p.indirect_buf, 0, 3);
    e.setValue(tile_args, 4);
    e.dispatchGroups(.{ .width = 1 }, .{ .width = 32 });
    e.barrier();

    const args: MoeArgs = .{
        .dims = lyr.dims,
        .inter = lyr.inter,
        .experts = lyr.num_experts,
        .topk = topk,
        .swiglu_limit = swiglu_limit,
    };

    e.setPipeline(if (use_nax) p.moe_pf_up.? else p.moe_up);
    e.setBuffer(lyr.words.buf, lyr.words.off, 0);
    e.setBuffer(lyr.scales.buf, lyr.scales.off, 1);
    e.setBuffer(lyr.su_sv.buf, lyr.su_sv.off, 2);
    e.setBuffer(lyr.metas.buf, lyr.metas.off, 3);
    e.setBuffer(lyr.lut_fp16.buf, lyr.lut_fp16.off, 4);
    e.setBuffer(hn2.buf, hn2.off, 5);
    e.setBuffer(p.tiles_buf, 0, 6);
    e.setBuffer(pairs.buf, pairs.off, 7);
    e.setBuffer(act.buf, act.off, 8);
    e.setValue(args, 9);
    e.dispatchIndirect(p.indirect_buf, 0, mtl.Size.of(256, 1, 1));
    e.barrier();

    e.setPipeline(if (use_nax) p.moe_pf_down.? else p.moe_down);
    e.setBuffer(lyr.words.buf, lyr.words.off, 0);
    e.setBuffer(lyr.scales.buf, lyr.scales.off, 1);
    e.setBuffer(lyr.su_sv.buf, lyr.su_sv.off, 2);
    e.setBuffer(lyr.metas.buf, lyr.metas.off, 3);
    e.setBuffer(lyr.lut_fp16.buf, lyr.lut_fp16.off, 4);
    e.setBuffer(act.buf, act.off, 5);
    e.setBuffer(p.tiles_buf, 0, 6);
    e.setBuffer(pairs.buf, pairs.off, 7);
    e.setBuffer(wts.buf, wts.off, 8);
    e.setBuffer(eout.buf, eout.off, 9);
    e.setValue(args, 10);
    e.dispatchIndirect(p.indirect_buf, 16, mtl.Size.of(256, 1, 1));
}
