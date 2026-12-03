//! DeepSeek-V4.1-Flash SIOQ v5 multi-shard zero-copy loader supporting both:
//! - 512 GiB M5 Ultra: L0 lossless (FP8 + MXFP4 + packed UE8M0 + resident tANS Engram, 0 NVMe I/O)
//! - 256 GiB M5 Ultra: P1 3.00 bpw ring128/open_seg backbone + lossless L0 DSpark MTP + QD=8 async NVMe tANS Engram
const std = @import("std");
const mtl = @import("metal");
pub const fmt = @import("sioq_format");
const sioq_profile = @import("sioq_profile");
const glue = @import("glue.zig");

pub const Ref = glue.Ref;

pub const flag_open_seg: u32 = 1 << 0;
pub const flag_raw_ue8m0: u32 = 1 << 1;
pub const flag_state12: u32 = 1 << 4;
pub const flag_direct_rows: u32 = 1 << 5;
pub const flag_row_major_fp4: u32 = 1 << 6;

/// Zero-copy tensor reference backed by a SIOQ v5 mapped shard buffer.
pub const TensorView = struct {
    data: Ref,
    scales: Ref,
    aux: ?Ref = null,
    tier: fmt.Tier,
    rate_q4: u16,
    rows: u32,
    cols: u32,
    num_experts: u32 = 1,
    stride_expert: u32 = 0,
    flags: u32 = 0,
    rot_seed_left: u64 = 0,
    rot_seed_right: u64 = 0,
    rotated: bool = false,
    ue8m0_dict: [3]u8 = .{ 120, 121, 122 },
    ue8m0_words_off: usize = 0,
    ue8m0_sb_off: usize = 0,
    ue8m0_exc_off: usize = 0,
    ue8m0_exc_in_aux: bool = false,
    global_scale: f32 = 1.0,
    shard_index: u32 = 0,
    data_offset: u64 = 0,
    data_bytes: u64 = 0,
    scale_offset: u64 = 0,
    scale_bytes: u64 = 0,
    scale_mode: fmt.ScaleMode = .none,
};

/// Engram backing store: resident tANS table on 512 GiB or QD=8 async NVMe handle on 256 GiB.
pub const EngramStore = struct {
    mode: sioq_profile.EngramMode = .none,
    nvme_qd: u32 = 0,
    nvme_ms_per_layer: f64 = 0.0,
    tans_view: ?TensorView = null,
    nvme_dir: ?[]const u8 = null,

    pub fn isResident(self: EngramStore) bool {
        return self.mode == .resident_tans and self.tans_view != null;
    }

    pub fn usesNvme(self: EngramStore) bool {
        return self.mode == .nvme_tans_qd8 and self.nvme_qd > 0;
    }
};

/// Per-layer SIOQ v5 tensor bindings for DeepSeek-V4.1-Flash (backbone or DSpark MTP).
pub const Layer = struct {
    layer: u32,
    is_mtp: bool = false,
    profile: fmt.Profile,
    backbone_tier: fmt.Tier,
    rate_q4: fmt.RateQ4 = .r300,
    w1_experts: ?TensorView = null,
    w3_experts: ?TensorView = null,
    w2_experts: ?TensorView = null,
    shared_w1: ?TensorView = null,
    shared_w2: ?TensorView = null,
    shared_w3: ?TensorView = null,
    engram: EngramStore = .{},

    pub fn hasExperts(self: *const Layer) bool {
        return self.w1_experts != null and self.w3_experts != null and self.w2_experts != null;
    }

    pub fn hasShared(self: *const Layer) bool {
        return self.shared_w1 != null and self.shared_w2 != null and self.shared_w3 != null;
    }

    pub fn usesL0Mxfp4(self: *const Layer) bool {
        return self.backbone_tier == .native_mxfp4 or self.is_mtp;
    }

    pub fn usesP1Trellis(self: *const Layer) bool {
        return (self.backbone_tier == .trellis_ring128 or self.backbone_tier == .trellis_open_seg) and !self.is_mtp;
    }

    pub fn usesP1Ring128(self: *const Layer) bool {
        return self.backbone_tier == .trellis_ring128 and !self.is_mtp;
    }

    pub fn usesMixedBank(self: *const Layer) bool {
        return self.backbone_tier == .mixed_expert_bank and !self.is_mtp;
    }
};

/// Multi-shard zero-copy SIOQ v5 checkpoint pack for DeepSeek-V4.1-Flash.
pub const Pack = struct {
    gpa: std.mem.Allocator,
    container: fmt.Container,
    shard_bufs: []mtl.Buffer,
    plan: sioq_profile.ProfilePlan,
    dir: []u8,

    pub fn hasPack(dir: []const u8) bool {
        return fmt.hasContainer(dir);
    }

    pub fn open(gpa: std.mem.Allocator, device: mtl.Device, dir: []const u8) !Pack {
        var container = try fmt.Container.open(gpa, dir);
        errdefer container.deinit();
        if (@import("builtin").is_test or std.c.getenv("SIOQ_VERIFY_PAYLOAD") != null) {
            try container.verifyAll();
        }

        const tier = sioq_profile.detectHost(std.mem.span(device.name()));
        const plan = if (container.header.version_major >= fmt.version_major_v6)
            sioq_profile.selectV6(.deepseek_v41_flash, tier)
        else
            sioq_profile.select(.deepseek_v41_flash, tier);
        std.log.info("dsv41 metal: opened SIOQ v0.{d}.{d} container ({d} shards, {d} tensors, flags=0x{x})", .{
            container.header.version_major,
            container.header.version_minor,
            container.shards.len,
            container.descs.len,
            container.header.flags,
        });

        const shard_bufs = try gpa.alloc(mtl.Buffer, container.shards.len);
        errdefer gpa.free(shard_bufs);
        var built: usize = 0;
        errdefer for (shard_bufs[0..built]) |b| b.deinit();

        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        for (container.shards, 0..) |sh, i| {
            shard_bufs[i] = try device.bufferNoCopy(@ptrCast(sh.bytes.ptr), sh.bytes.len, opts);
            built += 1;
        }

        const dir_copy = try gpa.dupe(u8, dir);
        errdefer gpa.free(dir_copy);

        return .{
            .gpa = gpa,
            .container = container,
            .shard_bufs = shard_bufs,
            .plan = plan,
            .dir = dir_copy,
        };
    }

    pub fn deinit(self: *Pack) void {
        for (self.shard_bufs) |b| b.deinit();
        self.gpa.free(self.shard_bufs);
        self.gpa.free(self.dir);
        self.container.deinit();
    }

    pub fn viewOf(self: *const Pack, desc: *const fmt.TensorDesc) TensorView {
        const buf = self.shard_bufs[desc.shard_index];
        const data_ref: Ref = .{ .buf = buf, .off = @intCast(desc.data_offset) };
        const scale_ref: Ref = if (desc.scale_bytes > 0) .{ .buf = buf, .off = @intCast(desc.scale_offset) } else data_ref;
        const aux_ref: ?Ref = if (desc.aux_bytes > 0) .{ .buf = buf, .off = @intCast(desc.aux_offset) } else null;
        const n_exp = @max(desc.num_experts, 1);
        var is_stacked_row_major_fp4 = false;
        const out_rows: u32 = blk: {
            if (n_exp <= 1 or desc.cols == 0) break :blk desc.rows;
            if (desc.tier == @intFromEnum(fmt.Tier.native_mxfp4)) {
                const expected_total_rows = (desc.data_bytes * 2) / desc.cols;
                if (desc.rows == expected_total_rows) {
                    is_stacked_row_major_fp4 = true;
                    break :blk desc.rows / n_exp;
                }
            } else if (desc.tier == @intFromEnum(fmt.Tier.trellis_ring128) or desc.tier == @intFromEnum(fmt.Tier.trellis_open_seg)) {
                const grp_bytes = fmt.ring128GroupBytes(fmt.RateQ4.fromU16(desc.rate_q4) orelse .r300);
                const cols_g = desc.cols / 128;
                if (cols_g > 0 and grp_bytes > 0) {
                    const expected_total_rows = (desc.data_bytes / (@as(u64, cols_g) * grp_bytes)) * 32;
                    if (desc.rows == expected_total_rows) break :blk desc.rows / n_exp;
                }
            }
            break :blk desc.rows;
        };
        const stride: u32 = @intCast(desc.data_bytes / n_exp);
        var flags: u32 = 0;
        if (desc.tier == @intFromEnum(fmt.Tier.trellis_open_seg)) flags |= flag_open_seg;
        if (desc.state_bits == 12) flags |= flag_state12;
        if (desc.tier == @intFromEnum(fmt.Tier.native_mxfp4) and (desc.reserved[0] == 1 or is_stacked_row_major_fp4)) flags |= flag_row_major_fp4;

        const rotated = desc.rotation == @intFromEnum(fmt.Rotation.fwht128_2d_signs);
        const scale_mode: fmt.ScaleMode = @enumFromInt(desc.scale_mode);

        var ue_dict = [3]u8{ 120, 121, 122 };
        var ue_words_off: usize = 0;
        var ue_sb_off: usize = 0;
        var ue_exc_off: usize = 0;
        var ue_exc_in_aux = false;

        if (desc.tier == @intFromEnum(fmt.Tier.native_mxfp4) and desc.scale_bytes > 0) {
            const sh = self.container.shards[desc.shard_index].fileSlice();
            const sb = sh[@intCast(desc.scale_offset)..][0..@intCast(desc.scale_bytes)];
            const num_scales: usize = @as(usize, n_exp) * @as(usize, out_rows) * (@as(usize, desc.cols) / 32);
            const lay = fmt.ue8m0ParseHeader(sb, num_scales, @intCast(desc.aux_bytes), scale_mode);
            ue_dict = lay.dict;
            ue_words_off = lay.words_off;
            ue_sb_off = lay.sb_off;
            ue_exc_off = lay.exc_off;
            ue_exc_in_aux = lay.exc_in_aux;
            if (lay.is_raw) flags |= flag_raw_ue8m0;
        } else if (scale_mode == .ue8m0_raw) {
            flags |= flag_raw_ue8m0;
        }

        return .{
            .data = data_ref,
            .scales = scale_ref,
            .aux = aux_ref,
            .tier = @enumFromInt(desc.tier),
            .rate_q4 = desc.rate_q4,
            .rows = out_rows,
            .cols = desc.cols,
            .num_experts = n_exp,
            .stride_expert = stride,
            .flags = flags,
            .rot_seed_left = if (rotated) desc.rot_seed_left else 0,
            .rot_seed_right = if (rotated) desc.rot_seed_right else 0,
            .rotated = rotated,
            .ue8m0_dict = ue_dict,
            .ue8m0_words_off = ue_words_off,
            .ue8m0_sb_off = ue_sb_off,
            .ue8m0_exc_off = ue_exc_off,
            .ue8m0_exc_in_aux = ue_exc_in_aux,
            .shard_index = desc.shard_index,
            .data_offset = desc.data_offset,
            .data_bytes = desc.data_bytes,
            .scale_offset = desc.scale_offset,
            .scale_bytes = desc.scale_bytes,
            .scale_mode = scale_mode,
        };
    }

    fn findLayerTensor(self: *const Pack, prefix: []const u8, layer: u32, suffix: []const u8) ?TensorView {
        var buf: [240]u8 = undefined;
        if (std.fmt.bufPrint(&buf, "{s}.{d}.{s}", .{ prefix, layer, suffix })) |name| {
            if (self.container.findTensor(name)) |desc| return self.viewOf(desc);
        } else |_| {}
        if (std.fmt.bufPrint(&buf, "model.{s}.{d}.{s}", .{ prefix, layer, suffix })) |name| {
            if (self.container.findTensor(name)) |desc| return self.viewOf(desc);
        } else |_| {}
        return null;
    }

    /// Find an Engram tANS table descriptor for backbone `layer_id`.
    pub fn findEngramDesc(self: *const Pack, layer_id: u32) ?*const fmt.TensorDesc {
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
                if (self.container.findTensor(name)) |d| return d;
            } else |_| {}
        }
        return null;
    }

    /// Whether this SIOQ pack contains tANS Engram tables for every layer in `layer_ids`.
    pub fn hasEngramTans(self: *const Pack, layer_ids: []const u32) bool {
        if (layer_ids.len == 0) return false;
        for (layer_ids) |lid| {
            if (self.findEngramDesc(lid) == null) return false;
        }
        return true;
    }

    /// Resolve a backbone (`layer < backbone_layers`) or lossless L0 DSpark MTP layer from the SIOQ container.
    pub fn layerView(self: *const Pack, layer: u32, backbone_layers: u32) Layer {
        const is_mtp = layer >= backbone_layers;
        const prefix = if (is_mtp) "mtp" else "layers";
        const idx = if (is_mtp) layer - backbone_layers else layer;

        const w1 = self.findLayerTensor(prefix, idx, "ffn.experts.w1");
        const w3 = self.findLayerTensor(prefix, idx, "ffn.experts.w3");
        const w2 = self.findLayerTensor(prefix, idx, "ffn.experts.w2");

        const detected_tier: fmt.Tier = if (w1) |t| t.tier else if (is_mtp) .native_mxfp4 else self.plan.backbone_tier;
        const detected_rate: fmt.RateQ4 = if (w1) |t| (fmt.RateQ4.fromU16(t.rate_q4) orelse .r300) else (self.plan.backbone_rate orelse .r300);

        var engram: EngramStore = .{
            .mode = self.plan.engram_mode,
            .nvme_qd = self.plan.nvme_qd,
            .nvme_ms_per_layer = self.plan.nvme_ms_per_layer,
            .nvme_dir = if (self.plan.engram_mode == .nvme_tans_qd8) self.dir else null,
        };
        if (!is_mtp) {
            if (self.findEngramDesc(idx)) |ed| {
                engram.tans_view = self.viewOf(ed);
            }
        }

        return .{
            .layer = layer,
            .is_mtp = is_mtp,
            .profile = self.container.profile,
            .backbone_tier = detected_tier,
            .rate_q4 = detected_rate,
            .w1_experts = w1,
            .w3_experts = w3,
            .w2_experts = w2,
            .shared_w1 = self.findLayerTensor(prefix, idx, "ffn.shared_experts.w1"),
            .shared_w2 = self.findLayerTensor(prefix, idx, "ffn.shared_experts.w2"),
            .shared_w3 = self.findLayerTensor(prefix, idx, "ffn.shared_experts.w3"),
            .engram = engram,
        };
    }
};

test "DeepSeek-V4.1 SIOQ layer mode selection separates 512G L0 and 256G P1 + L0 MTP" {
    const l512: Layer = .{ .layer = 0, .is_mtp = false, .profile = .l0_lossless, .backbone_tier = .native_mxfp4 };
    try std.testing.expect(l512.usesL0Mxfp4());
    try std.testing.expect(!l512.usesP1Trellis());

    const l256_bb: Layer = .{ .layer = 0, .is_mtp = false, .profile = .p1_trellis, .backbone_tier = .trellis_ring128, .rate_q4 = .r300 };
    try std.testing.expect(l256_bb.usesP1Trellis());
    try std.testing.expect(l256_bb.usesP1Ring128());
    try std.testing.expect(!l256_bb.usesL0Mxfp4());

    const l256_open: Layer = .{ .layer = 0, .is_mtp = false, .profile = .p1_trellis, .backbone_tier = .trellis_open_seg, .rate_q4 = .r300 };
    try std.testing.expect(l256_open.usesP1Trellis());
    try std.testing.expect(!l256_open.usesL0Mxfp4());

    // DSpark MTP always stays lossless L0 even on the 256 GiB profile
    const l256_mtp: Layer = .{ .layer = 40, .is_mtp = true, .profile = .p1_trellis, .backbone_tier = .native_mxfp4 };
    try std.testing.expect(l256_mtp.usesL0Mxfp4());
    try std.testing.expect(!l256_mtp.usesP1Trellis());
}
