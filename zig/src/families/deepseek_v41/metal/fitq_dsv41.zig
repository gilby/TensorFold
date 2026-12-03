//! Direct zero-copy FITQ v1.0 (`.fitq`) loader and grouped A8/INT8 NAX Metal MoE dispatch for DeepSeek-V4.1-Flash.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const fitq = @import("fitq_format");
const glue = @import("glue.zig");
const tfq5_dsv41 = @import("tfq5_dsv41.zig");

pub const Ref = glue.Ref;

pub const ExpertMeta = extern struct {
    gu_streams_word_off: u64,
    gu_srow_half_off: u64,
    gu_out_signs_word_off: u64,
    gu_sign_in_word_off: u64,
    dn_streams_word_off: u64,
    dn_srow_half_off: u64,
    dn_out_signs_word_off: u64,
    dn_sign_in_word_off: u64,
    gu_unit: f32,
    dn_unit: f32,
    gu_code: u32,
    dn_code: u32,
    gu_rot_in: u32,
    gu_rot_out: u32,
    dn_rot_in: u32,
    dn_rot_out: u32,
};

comptime {
    std.debug.assert(@sizeOf(ExpertMeta) == 96);
}

pub const MoeArgs = extern struct {
    dims: u32,
    inter: u32,
    experts: u32,
    topk: u32,
    rows: u32,
    rot_in: u32,
    swiglu_limit: f32,
    pad0: u32 = 0,
    shared_sign_in_word_off: u64,
};

pub const ActMeta = extern struct {
    scale_x: f32,
    sum_a: i32,
};

/// Per-layer zero-copy FITQ MoE view attached to `weights.Layer`.
pub const Layer = struct {
    layer: u32,
    payload: Ref,
    metas: Ref,
    shared_sign_in_word_off: u64,
    shared_rot_in: u32,
    num_experts: u32,
    dims: u32,
    inter: u32,
};

/// Whole-model zero-copy FITQ v1.0 container wrapped into a single Metal buffer.
pub const Pack = struct {
    gpa: std.mem.Allocator,
    container: fitq.Container,
    file_buf: mtl.Buffer,
    meta_bufs: []?mtl.Buffer,
    layers: []?Layer,
    total_bytes: u64 = 0,
    loaded_layers: u32 = 0,

    pub fn hasPack(dir: []const u8) bool {
        return fitq.Container.hasFitq(dir);
    }

    pub fn open(
        gpa: std.mem.Allocator,
        device: mtl.Device,
        dir: []const u8,
        num_layers: u32,
        num_experts: u32,
        hidden: u32,
        inter: u32,
    ) !Pack {
        const verify_hashes = std.c.getenv("TF_FITQ_VERIFY") != null;
        var container = try fitq.Container.open(gpa, dir, .{ .verify_hashes = verify_hashes });
        errdefer container.deinit();

        const mapped = container.mappedBytes();
        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const file_buf = try device.bufferNoCopy(@constCast(@ptrCast(mapped.ptr)), mapped.len, opts);
        errdefer file_buf.deinit();

        const meta_bufs = try gpa.alloc(?mtl.Buffer, num_layers);
        errdefer gpa.free(meta_bufs);
        @memset(meta_bufs, null);

        const layers = try gpa.alloc(?Layer, num_layers);
        errdefer gpa.free(layers);
        @memset(layers, null);

        var pack: Pack = .{
            .gpa = gpa,
            .container = container,
            .file_buf = file_buf,
            .meta_bufs = meta_bufs,
            .layers = layers,
            .total_bytes = container.file_size,
        };
        errdefer pack.deinit();

        const lpfx = pack.container.names.layers;
        const epfx = pack.container.names.experts;
        const payload_ref: Ref = .{ .buf = pack.file_buf, .off = pack.container.payload_offset };

        var name_buf: [256]u8 = undefined;
        const metas_tmp = try gpa.alloc(ExpertMeta, num_experts);
        defer gpa.free(metas_tmp);

        for (0..num_layers) |l| {
            var found_all = true;
            var shared_sign_off: u64 = ~@as(u64, 0);
            var shared_rot_in: u32 = 1;

            for (0..num_experts) |e_idx| {
                const gu_name = try std.fmt.bufPrint(&name_buf, "{s}{d}.{s}.{d}.gate_up", .{ lpfx, l, epfx, e_idx });
                const gu = pack.container.findTensor(gu_name) orelse {
                    found_all = false;
                    break;
                };
                const dn_name = try std.fmt.bufPrint(&name_buf, "{s}{d}.{s}.{d}.down", .{ lpfx, l, epfx, e_idx });
                const dn = pack.container.findTensor(dn_name) orelse {
                    found_all = false;
                    break;
                };
                if (gu.kind != .packed_mat or dn.kind != .packed_mat) return error.InvalidFitqRecord;
                if (gu.shape[0] != @as(u64, inter) * 2 or gu.shape[1] != hidden) return error.InvalidFitqShape;
                if (dn.shape[0] != hidden or dn.shape[1] != inter) return error.InvalidFitqShape;

                const gu_sin = try resolveSignOff(&pack.container, gu);
                const dn_sin = try resolveSignOff(&pack.container, dn);
                if (e_idx == 0) {
                    shared_sign_off = gu_sin;
                    shared_rot_in = gu.rot_in;
                } else if (gu_sin != shared_sign_off or gu.rot_in != shared_rot_in) {
                    return error.InvalidFitqRotationGroup;
                }

                metas_tmp[e_idx] = .{
                    .gu_streams_word_off = gu.streams.?.off / 4,
                    .gu_srow_half_off = gu.s_row.?.off / 2,
                    .gu_out_signs_word_off = if (gu.out_signs) |os| os.off / 4 else ~@as(u64, 0),
                    .gu_sign_in_word_off = gu_sin,
                    .dn_streams_word_off = dn.streams.?.off / 4,
                    .dn_srow_half_off = dn.s_row.?.off / 2,
                    .dn_out_signs_word_off = if (dn.out_signs) |os| os.off / 4 else ~@as(u64, 0),
                    .dn_sign_in_word_off = dn_sin,
                    .gu_unit = gu.unit,
                    .dn_unit = dn.unit,
                    .gu_code = @intFromEnum(gu.code.?),
                    .dn_code = @intFromEnum(dn.code.?),
                    .gu_rot_in = gu.rot_in,
                    .gu_rot_out = gu.rot_out,
                    .dn_rot_in = dn.rot_in,
                    .dn_rot_out = dn.rot_out,
                };
            }
            if (!found_all) continue;

            const mb_bytes = std.mem.sliceAsBytes(metas_tmp);
            const mbuf = try device.buffer(mb_bytes.len, mtl.ResourceOptions.shared);
            errdefer mbuf.deinit();
            @memcpy(mbuf.contents()[0..mb_bytes.len], mb_bytes);

            pack.meta_bufs[l] = mbuf;
            pack.layers[l] = .{
                .layer = @intCast(l),
                .payload = payload_ref,
                .metas = .{ .buf = mbuf, .off = 0 },
                .shared_sign_in_word_off = shared_sign_off,
                .shared_rot_in = shared_rot_in,
                .num_experts = num_experts,
                .dims = hidden,
                .inter = inter,
            };
            pack.total_bytes += mb_bytes.len;
            pack.loaded_layers += 1;
        }
        std.log.info("dsv41 metal: zero-copy loaded FITQ v1.0 pack ({d} layers, {d} MiB)", .{
            pack.loaded_layers,
            pack.total_bytes >> 20,
        });
        return pack;
    }

    fn resolveSignOff(container: *const fitq.Container, rec: *const fitq.TensorRecord) !u64 {
        if (rec.rot_in <= 1) return ~@as(u64, 0);
        const sname = rec.sign_in orelse return error.MissingFitqSignIn;
        const srec = container.findTensor(sname) orelse return error.MissingFitqSignIn;
        if (srec.kind != .signs or srec.bits == null) return error.InvalidFitqRecord;
        return srec.bits.?.off / 4;
    }

    pub fn layerView(self: *const Pack, layer: u32) ?Layer {
        if (layer >= self.layers.len) return null;
        return self.layers[layer];
    }

    pub fn appendBuffers(self: *const Pack, a: std.mem.Allocator, out: *std.ArrayList(mtl.Buffer)) !void {
        try out.append(a, self.file_buf);
        for (self.meta_bufs) |mb_opt| if (mb_opt) |mb| try out.append(a, mb);
    }

    pub fn deinit(self: *Pack) void {
        for (self.meta_bufs) |mb_opt| if (mb_opt) |mb| mb.deinit();
        self.gpa.free(self.meta_bufs);
        self.gpa.free(self.layers);
        self.file_buf.deinit();
        self.container.deinit();
    }
};

pub const Pipelines = struct {
    make_tiles: mtl.Pipeline,
    rot_quant_x: mtl.Pipeline,
    moe_up: mtl.Pipeline,
    rot_quant_act: mtl.Pipeline,
    moe_down: mtl.Pipeline,
    moe_pf_up: ?mtl.Pipeline = null,
    moe_pf_down: ?mtl.Pipeline = null,
    indirect_buf: mtl.Buffer,
    tiles_buf: mtl.Buffer,
    x_q8_buf: mtl.Buffer,
    x_meta_buf: mtl.Buffer,
    act_q8_buf: mtl.Buffer,
    act_meta_buf: mtl.Buffer,
    has_nax: bool = false,
    max_rows: u32,
    max_slots: u32,

    pub const max_tiles: u32 = 8192;

    pub fn load(device: mtl.Device, max_rows: u32, dims: u32, inter: u32, topk: u32) !Pipelines {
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
        const rot_quant_x = try mtl.Pipeline.init(device, lib, "tf_dsv41_fitq_rot_quant_x", false);
        errdefer rot_quant_x.deinit();
        const moe_up = try mtl.Pipeline.init(device, lib, "tf_dsv41_fitq_moe_up", false);
        errdefer moe_up.deinit();
        const rot_quant_act = try mtl.Pipeline.init(device, lib, "tf_dsv41_fitq_rot_quant_act", false);
        errdefer rot_quant_act.deinit();
        const moe_down = try mtl.Pipeline.init(device, lib, "tf_dsv41_fitq_moe_down", false);
        errdefer moe_down.deinit();

        var pf_up: ?mtl.Pipeline = null;
        var pf_down: ?mtl.Pipeline = null;
        if (has_nax) {
            pf_up = try mtl.Pipeline.init(device, lib, "tf_dsv41_fitq_moe_pf_up", false);
            errdefer if (pf_up) |p| p.deinit();
            pf_down = try mtl.Pipeline.init(device, lib, "tf_dsv41_fitq_moe_pf_down", false);
            errdefer if (pf_down) |p| p.deinit();
        }

        const max_slots = max_rows * topk;
        const indirect_buf = try device.buffer(64, mtl.ResourceOptions.shared);
        errdefer indirect_buf.deinit();
        const tiles_buf = try device.buffer((@as(usize, max_tiles) + 1) * 16, mtl.ResourceOptions.shared);
        errdefer tiles_buf.deinit();
        const x_q8_buf = try device.buffer(@as(usize, max_rows) * dims, mtl.ResourceOptions.private);
        errdefer x_q8_buf.deinit();
        const x_meta_buf = try device.buffer(@as(usize, max_rows) * @sizeOf(ActMeta), mtl.ResourceOptions.private);
        errdefer x_meta_buf.deinit();
        const act_q8_buf = try device.buffer(@as(usize, max_slots) * inter, mtl.ResourceOptions.private);
        errdefer act_q8_buf.deinit();
        const act_meta_buf = try device.buffer(@as(usize, max_slots) * @sizeOf(ActMeta), mtl.ResourceOptions.private);
        errdefer act_meta_buf.deinit();

        return .{
            .make_tiles = make_tiles,
            .rot_quant_x = rot_quant_x,
            .moe_up = moe_up,
            .rot_quant_act = rot_quant_act,
            .moe_down = moe_down,
            .moe_pf_up = pf_up,
            .moe_pf_down = pf_down,
            .indirect_buf = indirect_buf,
            .tiles_buf = tiles_buf,
            .x_q8_buf = x_q8_buf,
            .x_meta_buf = x_meta_buf,
            .act_q8_buf = act_q8_buf,
            .act_meta_buf = act_meta_buf,
            .has_nax = has_nax,
            .max_rows = max_rows,
            .max_slots = max_slots,
        };
    }

    pub fn deinit(self: *Pipelines) void {
        self.act_meta_buf.deinit();
        self.act_q8_buf.deinit();
        self.x_meta_buf.deinit();
        self.x_q8_buf.deinit();
        self.tiles_buf.deinit();
        self.indirect_buf.deinit();
        if (self.moe_pf_down) |p| p.deinit();
        if (self.moe_pf_up) |p| p.deinit();
        self.moe_down.deinit();
        self.rot_quant_act.deinit();
        self.moe_up.deinit();
        self.rot_quant_x.deinit();
        self.make_tiles.deinit();
    }
};

/// Encodes grouped FITQ v1.0 A8/INT8 MoE (`rot_quant_x` + `make_tiles` -> `up+SwiGLU` -> `rot_quant_act` -> `down*wts`).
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
    const tile_args: tfq5_dsv41.TileArgs = .{
        .grid_x_up = lyr.inter >> 7,
        .grid_x_down = lyr.dims >> 7,
        .tile_r = tile_r,
        .max_tiles = Pipelines.max_tiles,
    };
    const args: MoeArgs = .{
        .dims = lyr.dims,
        .inter = lyr.inter,
        .experts = lyr.num_experts,
        .topk = topk,
        .rows = rows,
        .rot_in = lyr.shared_rot_in,
        .swiglu_limit = swiglu_limit,
        .shared_sign_in_word_off = lyr.shared_sign_in_word_off,
    };

    // Wave 1: build expert tiles + rotate/quantize hn2[0..rows] by layer's shared sign_in & rot_in
    e.setPipeline(p.make_tiles);
    e.setBuffer(slots.buf, slots.off, 0);
    e.setBuffer(nslots.buf, nslots.off, 1);
    e.setBuffer(p.tiles_buf, 0, 2);
    e.setBuffer(p.indirect_buf, 0, 3);
    e.setValue(tile_args, 4);
    e.dispatchGroups(.{ .width = 1 }, .{ .width = 32 });

    e.setPipeline(p.rot_quant_x);
    e.setBuffer(hn2.buf, hn2.off, 0);
    e.setBuffer(lyr.payload.buf, lyr.payload.off, 1);
    e.setBuffer(p.x_q8_buf, 0, 2);
    e.setBuffer(p.x_meta_buf, 0, 3);
    e.setValue(args, 4);
    e.dispatchGroups(.{ .width = rows }, .{ .width = 256 });
    e.barrier();

    // Wave 2: gate_up + inv-FWHT + out_signs + clamped SwiGLU -> act
    e.setPipeline(if (use_nax) p.moe_pf_up.? else p.moe_up);
    e.setBuffer(lyr.payload.buf, lyr.payload.off, 0);
    e.setBuffer(lyr.payload.buf, lyr.payload.off, 1);
    e.setBuffer(lyr.metas.buf, lyr.metas.off, 2);
    e.setBuffer(p.x_q8_buf, 0, 3);
    e.setBuffer(p.x_meta_buf, 0, 4);
    e.setBuffer(p.tiles_buf, 0, 5);
    e.setBuffer(pairs.buf, pairs.off, 6);
    e.setBuffer(act.buf, act.off, 7);
    e.setValue(args, 8);
    e.dispatchIndirect(p.indirect_buf, 0, mtl.Size.of(256, 1, 1));
    e.barrier();

    // Wave 3: rotate/quantize act[pos] per expert's own down sign_in & rot_in
    e.setPipeline(p.rot_quant_act);
    e.setBuffer(act.buf, act.off, 0);
    e.setBuffer(lyr.payload.buf, lyr.payload.off, 1);
    e.setBuffer(lyr.metas.buf, lyr.metas.off, 2);
    e.setBuffer(p.tiles_buf, 0, 3);
    e.setBuffer(p.act_q8_buf, 0, 4);
    e.setBuffer(p.act_meta_buf, 0, 5);
    e.setValue(args, 6);
    e.dispatchIndirect(p.indirect_buf, 32, mtl.Size.of(256, 1, 1));
    e.barrier();

    // Wave 4: down + inv-FWHT + out_signs + route_wts -> eout
    e.setPipeline(if (use_nax) p.moe_pf_down.? else p.moe_down);
    e.setBuffer(lyr.payload.buf, lyr.payload.off, 0);
    e.setBuffer(lyr.payload.buf, lyr.payload.off, 1);
    e.setBuffer(lyr.metas.buf, lyr.metas.off, 2);
    e.setBuffer(p.act_q8_buf, 0, 3);
    e.setBuffer(p.act_meta_buf, 0, 4);
    e.setBuffer(p.tiles_buf, 0, 5);
    e.setBuffer(pairs.buf, pairs.off, 6);
    e.setBuffer(wts.buf, wts.off, 7);
    e.setBuffer(eout.buf, eout.off, 8);
    e.setValue(args, 9);
    e.dispatchIndirect(p.indirect_buf, 16, mtl.Size.of(256, 1, 1));
}
