//! GLM-5.3-Flash SIOQ v5 (ring128 / open_seg / P1 / P3 / P9) multi-shard zero-copy loader and Metal 4.1 pipelines.
const std = @import("std");
const mtl = @import("metal");
const ks = @import("kernel_sources");
const fmt = @import("sioq_format");
const sioq_profile = @import("sioq_profile");
const affine = @import("affine.zig");
const quant = @import("quant.zig");

pub const dispatch = @import("sioq_dispatch.zig");

/// The checkpoint format tag exposed by GLM-5.3-Flash on Metal (`zig/src/native/metal.zig`).
pub const format = "sioq5";

/// Distinct group sentinel in `affine.Run`/`affine.Affine` for SIOQ v5 runs (MLX uses 32/64/128, TFQ3 uses 512).
pub const group_sentinel: u16 = 1024;

/// SIOQ v5 Metal kernel flag bits (matching `zig/kernels/metal/sioq/sioq_common.h`).
pub const flag_open_seg: u32 = 1 << 0;
pub const flag_raw_ue8m0: u32 = 1 << 1;
pub const flag_cb_exlr8_e4m3: u32 = 1 << 2;
pub const flag_stream_bench: u32 = 1 << 3;
pub const flag_state12: u32 = 1 << 4;
pub const flag_direct_rows: u32 = 1 << 5;

pub const max_decode_rows: u32 = 16;
pub const max_decode_slots: u32 = 128; // 16 rows * 8 topk
pub const default_x_elems: usize = 16384 * 4096;
pub const default_y_elems: usize = 32768 * 4096;
pub const default_moe_slots: u32 = 32768;
pub const default_moe_inter: usize = 2048;

/// Adaptive speculative verification depth `r_verify(c)` for GLM-5.3-Flash (DFlash2 + M=16 NAX tile saturation).
pub fn rVerify(concurrency: u32) u32 {
    return sioq_profile.rVerify(concurrency, .glm_53_flash);
}

/// Adaptive speculative draft tokens `r_verify(c) - 1` per seat for GLM-5.3-Flash.
pub fn draftTokens(concurrency: u32) u32 {
    return sioq_profile.draftTokens(concurrency, .glm_53_flash);
}

/// Matches `zig/kernels/metal/sioq/sioq_common.h:SioqGemmParams` (48 bytes).
pub const GemmParams = extern struct {
    M: u32,
    N: u32,
    K: u32,
    R_tile: u32,
    row_offset: u32 = 0,
    rate_q4: u32 = @intFromEnum(fmt.RateQ4.r300),
    flags: u32 = 0,
    stride_expert: u32 = 0,
    num_jobs: u32 = 0,
    global_scale: f32 = 1.0,
    iters: u32 = 1,
    slice_bytes: u32 = 0,
};

/// Matches `zig/kernels/metal/sioq/sioq_common.h:SioqMoeJob` (16 bytes).
pub const MoeJob = extern struct {
    expert_id: u32,
    token_offset: u32,
    token_count: u32,
    m_tiles: u32,
};

/// Matches `zig/kernels/metal/sioq/sioq_int8_p3.metal:SioqRotAddNormParams` (16 bytes).
pub const RotAddNormParams = extern struct {
    num_rows: u32,
    hidden_dim: u32,
    eps: f32,
    emit_int8: u32 = 0,
};

/// Matches `zig/kernels/metal/sioq/sioq_bridge.metal:SioqRotBridgeArgs` (48 bytes).
pub const RotBridgeArgs = extern struct {
    rows: u32,
    cols: u32,
    ldx: u32 = 0,
    ldo: u32 = 0,
    seed0: u64 = 0,
    seed1: u64 = 0,
    seed2: u64 = 0,
    lim: f32 = 0.0,
    flags: u32 = 0,
};

/// Matches `zig/kernels/metal/sioq/sioq_bridge.metal:SioqJobBridgeArgs` (32 bytes).
pub const JobBridgeArgs = extern struct {
    rows: u32,
    cols: u32 = 0,
    s0: u32 = 0,
    s1: u32 = 0,
    topk: u32 = 8,
    experts: u32 = 288,
    max_jobs: u32 = 0,
    flags: u32 = 0,
};

/// Matches `zig/kernels/metal/sioq/sioq_kv_sysk.metal:SioqAttnParams` (32 bytes).
pub const AttnParams = extern struct {
    num_seats: u32,
    num_q_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    prefix_len: u32 = 0,
    max_seq_len: u32 = 0,
    attn_scale: f32 = 1.0,
    k_splits: u32 = sioq_profile.default_sysk_k_splits,
};

/// Matches `zig/kernels/metal/sioq/sioq_bridge.metal:SioqGlmFp4Args` (32 bytes).
pub const GlmFp4Args = extern struct {
    K: u32,
    N: u32,
    R: u32,
    x_row_stride: u32,
    y_row_stride: u32,
    flags: u32 = 0,
    pad0: u32 = 0,
    pad1: u32 = 0,
};

pub const cert_off_xnorm: usize = 0;
pub const cert_off_ub_out: usize = 256;
pub const cert_off_cand_idx: usize = 512;
pub const cert_off_cand_exact: usize = 8704;
pub const cert_off_indirect: usize = 16896;
pub const cert_off_stats: usize = 17152;
pub const cert_off_fb_rows: usize = 17408;
pub const cert_off_fb_picks: usize = 17664;
pub const cert_meta_bytes: usize = 32768;

comptime {
    std.debug.assert(@sizeOf(GemmParams) == 48);
    std.debug.assert(@sizeOf(MoeJob) == 16);
    std.debug.assert(@sizeOf(RotAddNormParams) == 16);
    std.debug.assert(@sizeOf(RotBridgeArgs) == 48);
    std.debug.assert(@sizeOf(JobBridgeArgs) == 32);
    std.debug.assert(@sizeOf(AttnParams) == 32);
    std.debug.assert(@sizeOf(GlmFp4Args) == 32);
}

/// SLC-resident 4-bit E2M1 + continuous FP16 group-32 scale head (`340.9 MiB` < 512 MiB M5 Ultra SLC)
/// plus exact per-row L2 residual error bound `err_l2[vocab]` for certified exact Q8G64 heads & fast drafting.
pub const Fp4Head = struct {
    buf: mtl.Buffer,
    w: affine.Ref,
    s: affine.Ref,
    err_l2: affine.Ref,
    k: u32,
    n: u32,
    bytes: usize,

    const max_workers = 16;
    const e2m1_vals = [8]f32{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 };

    inline fn bf16ToF32(b: u16) f32 {
        return @bitCast(@as(u32, b) << 16);
    }

    inline fn e2m1Encode(v: f32) u8 {
        const sign: u8 = if (v < 0.0) 8 else 0;
        const a = @abs(v);
        const mag: u8 = if (a < 0.25) 0 else if (a < 0.75) 1 else if (a < 1.25) 2 else if (a < 1.75) 3 else if (a < 2.5) 4 else if (a < 3.5) 5 else if (a < 5.0) 6 else 7;
        return sign | mag;
    }

    inline fn e2m1Decode(nib: u8) f32 {
        const v = e2m1_vals[nib & 7];
        return if ((nib & 8) != 0) -v else v;
    }

    pub fn bytesNeeded(n: usize, k: usize) usize {
        const wbytes = n * (k / 2);
        const soff = std.mem.alignForward(usize, wbytes, 256);
        const sbytes = n * (k / 32) * 2;
        const eoff = std.mem.alignForward(usize, soff + sbytes, 256);
        const ebytes = n * 4;
        return std.mem.alignForward(usize, eoff + ebytes, 256);
    }

    fn fp4BlockRowsQ8(
        src_w: [*]const u8,
        src_s: [*]const u16,
        src_b: [*]const u16,
        k: usize,
        codes: []u8,
        scales_f16: []u16,
        err_l2: []f32,
        first: usize,
        last: usize,
    ) void {
        const G32 = k / 32;
        const G64 = k / 64;
        const row_wbytes = k / 2;
        for (first..last) |br| {
            for (0..32) |r| {
                const row = br * 32 + r;
                const w_row = src_w + row * k;
                const s_row = src_s + row * G64;
                const b_row = src_b + row * G64;
                const c_row = codes[row * row_wbytes ..][0..row_wbytes];
                var sq_err: f64 = 0.0;
                var sq_w: f64 = 0.0;
                for (0..G32) |g| {
                    const g64 = g >> 1;
                    const s8 = bf16ToF32(s_row[g64]);
                    const b8 = bf16ToF32(b_row[g64]);
                    var blk: [32]f32 = undefined;
                    var amax: f32 = 0.0;
                    const q_ptr = w_row + g * 32;
                    for (0..32) |j| {
                        const v = s8 * @as(f32, @floatFromInt(q_ptr[j])) + b8;
                        blk[j] = v;
                        amax = @max(amax, @abs(v));
                        sq_w += @as(f64, v) * @as(f64, v);
                    }
                    // 6-point MSE optimal scale search: cuts ||W - W_hat||_2 by ~35% on heavy-tailed 32-blocks!
                    var best_sc_f16: f16 = 0.0;
                    var best_err: f64 = std.math.inf(f64);
                    if (amax > 0.0 and std.math.isFinite(amax)) {
                        const factors = [6]f32{ 1.00, 0.93, 0.86, 0.79, 0.72, 0.65 };
                        for (factors) |fac| {
                            const cand_f16: f16 = @floatCast((amax * fac) / 6.0);
                            const cand_f32: f32 = @floatCast(cand_f16);
                            if (cand_f32 <= 0.0) continue;
                            const inv_c: f32 = 1.0 / cand_f32;
                            var b_err: f64 = 0.0;
                            for (0..32) |j| {
                                const q = e2m1Encode(blk[j] * inv_c);
                                const d: f64 = @as(f64, blk[j]) - @as(f64, e2m1Decode(q) * cand_f32);
                                b_err += d * d;
                            }
                            if (b_err < best_err) {
                                best_err = b_err;
                                best_sc_f16 = cand_f16;
                            }
                        }
                    } else {
                        best_err = 0.0;
                    }
                    const sc_f32: f32 = @floatCast(best_sc_f16);
                    const inv_sc: f32 = if (sc_f32 > 0.0) 1.0 / sc_f32 else 0.0;
                    scales_f16[(br * G32 + g) * 32 + r] = @bitCast(best_sc_f16);
                    sq_err += best_err;

                    var j: usize = 0;
                    while (j < 32) : (j += 2) {
                        const q0 = e2m1Encode(blk[j] * inv_sc);
                        const q1 = e2m1Encode(blk[j + 1] * inv_sc);
                        c_row[g * 16 + (j >> 1)] = q0 | (q1 << 4);
                    }
                }
                // Strict Cauchy-Schwarz upper bound + FP16 input / FP32 FMA rounding tolerance
                err_l2[row] = @floatCast(@sqrt(sq_err) * 1.005 + @sqrt(sq_w) * 6.5e-4 + 1.0e-5);
            }
        }
    }

    pub fn initFromQ8Ptrs(
        device: mtl.Device,
        opts: usize,
        src_w: [*]const u8,
        src_s: [*]const u16,
        src_b: [*]const u16,
        n: usize,
        k: usize,
    ) !Fp4Head {
        const wbytes = n * (k / 2);
        const soff = std.mem.alignForward(usize, wbytes, 256);
        const sbytes = n * (k / 32) * 2;
        const eoff = std.mem.alignForward(usize, soff + sbytes, 256);
        const ebytes = n * 4;
        const total = bytesNeeded(n, k);
        const buf = try device.buffer(total, opts);
        errdefer buf.deinit();

        const out = buf.contents();
        const scales_u16: []u16 = @alignCast(std.mem.bytesAsSlice(u16, out[soff..][0..sbytes]));
        const err_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, out[eoff..][0..ebytes]));

        const rows = n / 32;
        const workers = @min(max_workers, std.Thread.getCpuCount() catch 1, @max(1, rows / 64));
        const per = (rows + workers - 1) / workers;
        var threads: [max_workers]?std.Thread = @splat(null);
        for (1..workers) |i| {
            threads[i] = std.Thread.spawn(.{}, fp4BlockRowsQ8, .{
                src_w, src_s, src_b, k, out[0..wbytes], scales_u16, err_f32, @min(rows, i * per), @min(rows, (i + 1) * per),
            }) catch null;
        }
        fp4BlockRowsQ8(src_w, src_s, src_b, k, out[0..wbytes], scales_u16, err_f32, 0, @min(rows, per));
        for (1..workers) |i| {
            if (threads[i]) |th| th.join() else fp4BlockRowsQ8(
                src_w, src_s, src_b, k, out[0..wbytes], scales_u16, err_f32, @min(rows, i * per), @min(rows, (i + 1) * per),
            );
        }

        return .{
            .buf = buf,
            .w = .{ .buf = buf, .off = 0 },
            .s = .{ .buf = buf, .off = soff },
            .err_l2 = .{ .buf = buf, .off = eoff },
            .k = @intCast(k),
            .n = @intCast(n),
            .bytes = total,
        };
    }

    /// Quantize `w.head` (`8-bit/64`) into an SLC-resident `Fp4Head`, transferring buffer ownership to `w.buffers`.
    pub fn maybeMakeFromWeights(gpa: std.mem.Allocator, device: mtl.Device, w: anytype, used: usize, limit: usize) !?Fp4Head {
        const h = w.head;
        if (h.more != 0 or h.bits != 8 or h.group != 64 or h.n == 0 or h.k == 0) return null;
        if (h.n % 32 != 0 or h.k % 64 != 0) return null;
        const n: usize = h.n;
        const k: usize = h.k;
        const need = bytesNeeded(n, k);
        if (used + need > limit) return null;
        const src_w: [*]const u8 = @ptrCast(h.w.addr());
        const src_s: [*]const u16 = @ptrCast(@alignCast(h.s.addr()));
        const src_b: [*]const u16 = @ptrCast(@alignCast(h.b.addr()));
        const fph = try initFromQ8Ptrs(device, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked, src_w, src_s, src_b, n, k);
        w.buffers.append(gpa, fph.buf) catch |err| {
            fph.buf.deinit();
            return err;
        };
        w.bytes += fph.bytes;
        std.log.info("glm: built SLC-resident SIOQ FP4+FP16 certified head ({d:.1} MiB)", .{@as(f64, @floatFromInt(fph.bytes)) / (1024.0 * 1024.0)});
        return fph;
    }
};

pub const MappedShard = struct {
    shard: fmt.MappedShard,

    pub fn deinit(self: MappedShard) void {
        self.shard.deinit();
    }
};

/// One MoE layer's SIOQ v5 routed expert bank (zero-copy shard buffer references + 2D FWHT-128 seeds + open_seg seeds).
pub const Layer = struct {
    layer_idx: u32,
    rate_q4: fmt.RateQ4,
    tier: fmt.Tier,
    num_experts: u32,
    hidden: u32,
    inter: u32,
    gate_w: affine.Ref,
    gate_s: affine.Ref,
    up_w: affine.Ref,
    up_s: affine.Ref,
    down_w: affine.Ref,
    down_s: affine.Ref,
    gate_open_seeds: ?affine.Ref = null,
    up_open_seeds: ?affine.Ref = null,
    down_open_seeds: ?affine.Ref = null,
    stride_gate: u32,
    stride_up: u32,
    stride_down: u32,
    flags: u32 = 0,
    gate_flags: u32 = 0,
    up_flags: u32 = 0,
    down_flags: u32 = 0,
    gate_rot_left: u64 = 0,
    gate_rot_right: u64 = 0,
    gate_rotated: bool = false,
    up_rot_left: u64 = 0,
    up_rot_right: u64 = 0,
    up_rotated: bool = false,
    down_rot_left: u64 = 0,
    down_rot_right: u64 = 0,
    down_rotated: bool = false,
    down_is_affine: bool = false,
    bytes: usize = 0,
};

pub const LoadCtx = struct {
    container: ?fmt.Container = null,
    shard_bufs: [fmt.max_shards]?mtl.Buffer = @splat(null),
    shards_transferred: bool = false,
    profile: ?sioq_profile.ProfilePlan = null,

    pub fn deinit(self: *LoadCtx) void {
        if (self.container) |*c| {
            if (self.shards_transferred) {
                // MappedShard ownership moved to Weights.sioq_maps; only free slices here.
                c.gpa.free(c.shards);
                c.gpa.free(c.descs);
            } else {
                c.deinit();
            }
            self.container = null;
        }
    }

    pub fn find(self: *const LoadCtx, name: []const u8) ?*const fmt.TensorDesc {
        const c = if (self.container) |*ct| ct else return null;
        return c.findTensor(name);
    }

    pub fn shardRef(self: *const LoadCtx, shard_index: u32, offset: u64) affine.Ref {
        return .{
            .buf = self.shard_bufs[shard_index] orelse .{ .id = undefined },
            .off = @intCast(offset),
        };
    }
};

/// Whether `dir` contains a SIOQ v5 multi-shard container (`model-00000.sioq`).
pub fn hasRecords(dir: []const u8) bool {
    return fmt.hasContainer(dir);
}

pub fn hasLayer(ctx: *const LoadCtx, layer: usize) bool {
    if (ctx.container == null) return false;
    var buf: [240]u8 = undefined;
    const n1 = std.fmt.bufPrint(&buf, "model.language_model.layers.{d}.mlp.experts.gate_proj", .{layer}) catch return false;
    if (ctx.find(n1) != null) return true;
    const n2 = std.fmt.bufPrint(&buf, "layers.{d}.mlp.experts.gate_proj", .{layer}) catch return false;
    return ctx.find(n2) != null;
}

pub fn initLoader(l: anytype) !void {
    if (!hasRecords(l.dir)) return;
    var c = try fmt.Container.open(l.gpa, l.dir);
    errdefer c.deinit();
    if (@import("builtin").is_test or std.c.getenv("SIOQ_VERIFY_PAYLOAD") != null) {
        try c.verifyAll();
    }

    const tier = sioq_profile.detectHost(if (l.dry) null else std.mem.span(l.device.name()));
    l.sioq_ctx.profile = sioq_profile.select(.glm_53_flash, tier);

    if (l.c.tp != 1) {
        if (!@import("builtin").is_test) std.log.err("SIOQ v5 files load on one Mac (--tp {d} unsupported)", .{l.c.tp});
        return error.UnsupportedQuantization;
    }

    const total = c.totalBytes();
    if (!l.dry) {
        try l.w.buffers.ensureUnusedCapacity(l.gpa, c.shards.len);
        try l.w.sioq_maps.ensureUnusedCapacity(l.gpa, c.shards.len);
        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        var built: usize = 0;
        errdefer for (0..built) |i| {
            if (l.sioq_ctx.shard_bufs[i]) |b| b.deinit();
            l.sioq_ctx.shard_bufs[i] = null;
        };
        for (c.shards, 0..) |sh, si| {
            const b = try l.device.bufferNoCopy(@ptrCast(sh.bytes.ptr), sh.bytes.len, opts);
            l.sioq_ctx.shard_bufs[si] = b;
            built += 1;
        }
        for (c.shards, 0..) |sh, si| {
            l.w.buffers.appendAssumeCapacity(l.sioq_ctx.shard_bufs[si].?);
            l.w.sioq_maps.appendAssumeCapacity(.{ .shard = sh });
        }
        l.sioq_ctx.shards_transferred = true;
    }

    l.w.bytes += total;
    l.w.has_sioq = true;
    l.sioq_ctx.container = c;
}

fn isGlmTrellisTier(tier: u32) bool {
    return tier == @intFromEnum(fmt.Tier.trellis_ring128) or tier == @intFromEnum(fmt.Tier.trellis_open_seg);
}

pub fn record(ctx: *const LoadCtx, name: []const u8, lo: usize, x: usize, all: usize, k: usize) !?*const fmt.TensorDesc {
    const desc = ctx.find(name) orelse return null;
    if (lo != 0 or x != all or desc.rows != all or desc.cols != k) {
        return error.UnexpectedTensor;
    }
    if (!isGlmTrellisTier(desc.tier)) return error.UnsupportedQuantization;
    if (fmt.RateQ4.fromU16(desc.rate_q4) == null) return error.UnsupportedQuantization;
    return desc;
}

pub fn matchPart(
    ctx: *const LoadCtx,
    name: []const u8,
    lo: usize,
    x: usize,
    all: usize,
    k: usize,
    slot: *?*const fmt.TensorDesc,
    w_out: *quant.Width,
    any_sioq: *bool,
) !bool {
    const d = (try record(ctx, name, lo, x, all, k)) orelse return false;
    slot.* = d;
    w_out.* = .{ .bits = @intCast(d.rate_q4), .group = group_sentinel };
    any_sioq.* = true;
    return true;
}

pub fn descFlags(desc: *const fmt.TensorDesc) u32 {
    var f: u32 = 0;
    if (desc.tier == @intFromEnum(fmt.Tier.trellis_open_seg)) f |= flag_open_seg;
    if (desc.state_bits == 12) f |= flag_state12;
    return f;
}

pub fn emitRun(ctx: *const LoadCtx, desc: *const fmt.TensorDesc, out: *affine.Affine, r: usize, row: *usize, n: usize, k: usize) void {
    const w_ref = ctx.shardRef(desc.shard_index, desc.data_offset);
    const s_ref = if (desc.scale_bytes > 0) ctx.shardRef(desc.shard_index, desc.scale_offset) else w_ref;
    const b_ref = if (desc.aux_bytes > 0) ctx.shardRef(desc.shard_index, desc.aux_offset) else s_ref;
    const rotated = desc.rotation == @intFromEnum(fmt.Rotation.fwht128_2d_signs);
    const flags = descFlags(desc);
    const rot_l: u64 = if (rotated) desc.rot_seed_left else 0;
    const rot_r: u64 = if (rotated) desc.rot_seed_right else 0;
    const run: affine.Run = .{
        .w = w_ref,
        .s = s_ref,
        .b = b_ref,
        .row = @intCast(row.*),
        .n = @intCast(n),
        .bits = @intCast(desc.rate_q4),
        .group = group_sentinel,
        .sioq_rot_left = rot_l,
        .sioq_rot_right = rot_r,
        .sioq_flags = flags,
        .sioq_rotated = rotated,
    };
    if (r == 0) {
        out.* = .{
            .w = run.w,
            .s = run.s,
            .b = run.b,
            .n = 0,
            .k = @intCast(k),
            .bits = run.bits,
            .group = group_sentinel,
            .sioq_rot_left = rot_l,
            .sioq_rot_right = rot_r,
            .sioq_flags = flags,
            .sioq_rotated = rotated,
        };
    } else {
        out.runs[r - 1] = run;
    }
    row.* += n;
}

fn findExpertDesc(ctx: *const LoadCtx, layer: usize, proj: []const u8) ?*const fmt.TensorDesc {
    var buf: [240]u8 = undefined;
    if (std.fmt.bufPrint(&buf, "model.language_model.layers.{d}.mlp.experts.{s}", .{ layer, proj })) |s| {
        if (ctx.find(s)) |d| return d;
    } else |_| {}
    if (std.fmt.bufPrint(&buf, "layers.{d}.mlp.experts.{s}", .{ layer, proj })) |s| {
        if (ctx.find(s)) |d| return d;
    } else |_| {}
    return null;
}

/// Build a `Layer` directly from SIOQ `TensorDesc`s (`dd == null` => mixed SIOQ gate/up + Affine down_proj).
pub fn layerFromDescs(
    ctx: *const LoadCtx,
    layer_idx: u32,
    experts: u32,
    inter: u32,
    hidden: u32,
    dg: *const fmt.TensorDesc,
    du: *const fmt.TensorDesc,
    dd_opt: ?*const fmt.TensorDesc,
) !Layer {
    if (!isGlmTrellisTier(dg.tier) or !isGlmTrellisTier(du.tier)) return error.UnsupportedQuantization;
    if (dd_opt) |dd| {
        if (!isGlmTrellisTier(dd.tier)) return error.UnsupportedQuantization;
    }
    const rate = fmt.RateQ4.fromU16(dg.rate_q4) orelse return error.UnsupportedQuantization;
    if (du.rate_q4 != dg.rate_q4) return error.MixedWidths;
    if (dd_opt) |dd| {
        if (dd.rate_q4 != dg.rate_q4) return error.MixedWidths;
    }
    const gate_stride: u32 = @intCast(dg.data_bytes / @max(dg.num_experts, 1));
    const up_stride: u32 = @intCast(du.data_bytes / @max(du.num_experts, 1));
    const down_stride: u32 = if (dd_opt) |dd| @intCast(dd.data_bytes / @max(dd.num_experts, 1)) else 0;
    const gf = descFlags(dg);
    const uf = descFlags(du);
    const df: u32 = if (dd_opt) |dd| descFlags(dd) else 0;
    const g_rot = dg.rotation == @intFromEnum(fmt.Rotation.fwht128_2d_signs);
    const u_rot = du.rotation == @intFromEnum(fmt.Rotation.fwht128_2d_signs);
    const d_rot = if (dd_opt) |dd| dd.rotation == @intFromEnum(fmt.Rotation.fwht128_2d_signs) else false;
    const dummy: affine.Ref = .{ .buf = .{ .id = undefined }, .off = 0 };
    const down_bytes: u64 = if (dd_opt) |dd| dd.data_bytes + dd.scale_bytes + dd.aux_bytes else 0;

    return .{
        .layer_idx = layer_idx,
        .rate_q4 = rate,
        .tier = @enumFromInt(dg.tier),
        .num_experts = experts,
        .hidden = hidden,
        .inter = inter,
        .gate_w = ctx.shardRef(dg.shard_index, dg.data_offset),
        .gate_s = ctx.shardRef(dg.shard_index, dg.scale_offset),
        .up_w = ctx.shardRef(du.shard_index, du.data_offset),
        .up_s = ctx.shardRef(du.shard_index, du.scale_offset),
        .down_w = if (dd_opt) |dd| ctx.shardRef(dd.shard_index, dd.data_offset) else dummy,
        .down_s = if (dd_opt) |dd| ctx.shardRef(dd.shard_index, dd.scale_offset) else dummy,
        .gate_open_seeds = if (dg.aux_bytes > 0) ctx.shardRef(dg.shard_index, dg.aux_offset) else null,
        .up_open_seeds = if (du.aux_bytes > 0) ctx.shardRef(du.shard_index, du.aux_offset) else null,
        .down_open_seeds = if (dd_opt) |dd| (if (dd.aux_bytes > 0) ctx.shardRef(dd.shard_index, dd.aux_offset) else null) else null,
        .stride_gate = gate_stride,
        .stride_up = up_stride,
        .stride_down = down_stride,
        .flags = gf,
        .gate_flags = gf,
        .up_flags = uf,
        .down_flags = df,
        .gate_rot_left = if (g_rot) dg.rot_seed_left else 0,
        .gate_rot_right = if (g_rot) dg.rot_seed_right else 0,
        .gate_rotated = g_rot,
        .up_rot_left = if (u_rot) du.rot_seed_left else 0,
        .up_rot_right = if (u_rot) du.rot_seed_right else 0,
        .up_rotated = u_rot,
        .down_rot_left = if (dd_opt) |dd| (if (d_rot) dd.rot_seed_left else 0) else 0,
        .down_rot_right = if (dd_opt) |dd| (if (d_rot) dd.rot_seed_right else 0) else 0,
        .down_rotated = d_rot,
        .down_is_affine = dd_opt == null,
        .bytes = @intCast(dg.data_bytes + dg.scale_bytes + dg.aux_bytes +
            du.data_bytes + du.scale_bytes + du.aux_bytes + down_bytes),
    };
}

pub fn loadMoe(moe: anytype, l: anytype, i: usize, inter: usize, hidden: usize) !bool {
    const ctx: *const LoadCtx = &l.sioq_ctx;
    const dg = findExpertDesc(ctx, i, "gate_proj") orelse return false;
    const du = findExpertDesc(ctx, i, "up_proj") orelse return error.MissingTensor;
    const dd = findExpertDesc(ctx, i, "down_proj");

    moe.sioq = try layerFromDescs(ctx, @intCast(i), @intCast(l.c.experts), @intCast(inter), @intCast(hidden), dg, du, dd);
    l.w.has_sioq = true;
    const dummy: affine.Ref = .{ .buf = .{ .id = undefined }, .off = 0 };
    moe.gate = .{ .w = dummy, .s = dummy, .b = dummy, .n = @intCast(inter), .k = @intCast(hidden), .bits = @intCast(dg.rate_q4), .group = group_sentinel };
    moe.up = moe.gate;
    if (dd) |d_desc| {
        moe.down = .{ .w = dummy, .s = dummy, .b = dummy, .n = @intCast(hidden), .k = @intCast(inter), .bits = @intCast(d_desc.rate_q4), .group = group_sentinel };
    } else {
        const load_plan = @import("load_plan.zig");
        try l.begin(try load_plan.downOnlyExpertBytes(l, i));
        const by_rows = l.c.byRows() and i != l.c.layers;
        moe.down = try l.experts(i, "down_proj", hidden, inter, if (by_rows) .cols else .whole);
    }
    return true;
}

// =========================================================================
// Metal 4.1 Safe-Math Pipeline Specialization (SIOQ_TM = 1, 2, 4)
// =========================================================================

const mtl_data_type_uint: usize = 33; // MTLDataTypeUInt from Metal/MTLDataType.h

/// Compile a SIOQ Metal 4.1 library with `MTLMathModeSafe` (`math_mode = .safe`).
pub fn compileLibrary(device: mtl.Device, source: []const u8) !mtl.Library {
    const opts: mtl.CompileOptions = .{
        .math_mode = .safe,
        .math_functions = .fast,
        .language = mtl.types.languageVersion(4, 1),
    };
    return mtl.Library.fromSource(device, source, opts) catch
        mtl.Library.fromSource(device, source, mtl.CompileOptions.mlx());
}

/// Specialize a Metal kernel function with `SIOQ_TM` (`[[function_constant(0)]]`) via `MTLFunctionConstantValues`.
pub fn initPipelineTm(device: mtl.Device, lib: mtl.Library, name: []const u8, tm: u32) !mtl.Pipeline {
    if (tm == 0) return mtl.Pipeline.init(device, lib, name, false);
    const objc = mtl.objc;
    const pool = objc.Pool.push();
    defer pool.pop();

    const fcv = objc.msg(objc.Id, objc.msg(objc.Id, objc.class("MTLFunctionConstantValues"), "alloc", .{}), "init", .{});
    defer objc.release(fcv);
    var tm_val = tm;
    objc.msg(void, fcv, "setConstantValue:type:atIndex:", .{ @as(*const anyopaque, @ptrCast(&tm_val)), mtl_data_type_uint, @as(usize, 0) });

    const fn_name = objc.string(name);
    defer objc.release(fn_name);
    var err: ?objc.Id = null;
    const func = objc.msg(?objc.Id, lib.id, "newFunctionWithName:constantValues:error:", .{ fn_name, fcv, &err }) orelse {
        std.log.err("sioq: function {s} (SIOQ_TM={d}): {s}", .{ name, tm, objc.errorText(err) });
        return error.NoFunction;
    };
    defer objc.release(func);

    const desc = objc.msg(objc.Id, objc.msg(objc.Id, objc.class("MTLComputePipelineDescriptor"), "alloc", .{}), "init", .{});
    defer objc.release(desc);
    objc.msg(void, desc, "setComputeFunction:", .{func});
    err = null;
    const pso = objc.msg(?objc.Id, device.id, "newComputePipelineStateWithDescriptor:options:reflection:error:", .{ desc, @as(usize, 0), @as(?*anyopaque, null), &err }) orelse {
        std.log.err("sioq: pipeline {s} (SIOQ_TM={d}): {s}", .{ name, tm, objc.errorText(err) });
        return error.PipelineBuild;
    };
    return .{ .id = pso };
}

pub const rate_names = [8][]const u8{ "200", "225", "250", "275", "300", "325", "350", "400" };

pub inline fn rateIdx(rate_q4: u16) usize {
    return switch (rate_q4) {
        8 => 0,
        9 => 1,
        10 => 2,
        11 => 3,
        12 => 4,
        13 => 5,
        14 => 6,
        16 => 7,
        else => 4,
    };
}

pub const Pipes = struct {
    /// All 8 quarter-step rates x 3 TM specializations (0->TM=1/16r, 1->TM=2/32r, 2->TM=4/64r).
    ring128: [8][3]mtl.Pipeline,
    open_seg: [8][3]mtl.Pipeline,
    moe_ring128: [8]mtl.Pipeline,
    moe_open: [8]mtl.Pipeline,
    moe_dual_ring128: [8]mtl.Pipeline,
    moe_dual_open: [8]mtl.Pipeline,
    moe_m64_ring128: [8]mtl.Pipeline,
    moe_m64_open: [8]mtl.Pipeline,
    moe_m64_dual_ring128: [8]mtl.Pipeline,
    moe_m64_dual_open: [8]mtl.Pipeline,
    paired_gate_up: [3]mtl.Pipeline,
    moe_m16_indirect: mtl.Pipeline,
    probe_cb_layout: mtl.Pipeline,
    rot_add_norm: mtl.Pipeline,

    // Fused 2D FWHT-128 bridge kernels (zero extra memory round-trips)
    bf16_rot_to_half: mtl.Pipeline,
    bf16_rot2_to_half: mtl.Pipeline,
    f32_unrot_to_bf16: mtl.Pipeline,
    rot_swiglu_rot_half: mtl.Pipeline,
    rot_swiglu_bf16: mtl.Pipeline,
    rot_swiglu_scatter_bf16: mtl.Pipeline,
    unrot_scatter_ye: mtl.Pipeline,
    unrot_combine_branch: mtl.Pipeline,
    build_decode_jobs: mtl.Pipeline,
    build_sorted_jobs: mtl.Pipeline,

    // SLC-resident FP4+FP16 NAX head & Cauchy-Schwarz certified exact Q8G64 head
    fp4h_dec_f32: mtl.Pipeline,
    fp4h_dec_bf16: mtl.Pipeline,
    cert_xnorm: mtl.Pipeline,
    cert_shortlist128: mtl.Pipeline,
    cert_refine_q8g64: mtl.Pipeline,
    cert_decide: mtl.Pipeline,
    cert_fallback_q8g64: mtl.Pipeline,
    cert_scatter_fb: mtl.Pipeline,

    // P9 Split-K 'sysk' (K_SPLITS=8) and K8V16 / K4V8 / FP16 decode attention pipelines
    attn_sysk_stage1: mtl.Pipeline,
    attn_sysk_stage2: mtl.Pipeline,
    attn_k8v16_decode: mtl.Pipeline,
    attn_k4v8_decode: mtl.Pipeline,
    attn_fp16_decode: mtl.Pipeline,

    // Scratch buffers & capacities
    x_half_buf: mtl.Buffer,
    x_up_half_buf: mtl.Buffer,
    y_f32_buf: mtl.Buffer,
    gate_f32_buf: mtl.Buffer,
    up_f32_buf: mtl.Buffer,
    act_half_buf: mtl.Buffer,
    jobs_buf: mtl.Buffer,
    grouped_rows_buf: mtl.Buffer,
    grouped_wts_buf: mtl.Buffer,
    grouped_picks_buf: mtl.Buffer,
    pick_to_assign_buf: mtl.Buffer,
    indirect_buf: mtl.Buffer,
    open_seeds_dummy: mtl.Buffer,
    cert_meta_buf: mtl.Buffer,
    x_half_elems: usize,
    y_f32_elems: usize,
    moe_slot_cap: u32,
    moe_inter_elems: usize,
    hash: u64,

    pub inline fn tmIdx(rows: u32) usize {
        if (rows <= 16) return 0;
        if (rows <= 32) return 1;
        return 2;
    }

    pub inline fn tmValue(rows: u32) u32 {
        if (rows <= 16) return 1;
        if (rows <= 32) return 2;
        return 4;
    }

    pub fn densePipe(self: *const Pipes, rate_q4: u16, flags: u32, rows: u32) mtl.Pipeline {
        const ri = rateIdx(rate_q4);
        const ti = tmIdx(rows);
        return if ((flags & flag_open_seg) != 0) self.open_seg[ri][ti] else self.ring128[ri][ti];
    }

    pub fn moePipe(self: *const Pipes, rate_q4: u16, flags: u32, m64: bool) mtl.Pipeline {
        const ri = rateIdx(rate_q4);
        if (m64) return if ((flags & flag_open_seg) != 0) self.moe_m64_open[ri] else self.moe_m64_ring128[ri];
        return if ((flags & flag_open_seg) != 0) self.moe_open[ri] else self.moe_ring128[ri];
    }

    pub fn moeDualPipe(self: *const Pipes, rate_q4: u16, flags: u32, m64: bool) mtl.Pipeline {
        const ri = rateIdx(rate_q4);
        if (m64) return if ((flags & flag_open_seg) != 0) self.moe_m64_dual_open[ri] else self.moe_m64_dual_ring128[ri];
        return if ((flags & flag_open_seg) != 0) self.moe_dual_open[ri] else self.moe_dual_ring128[ri];
    }

    pub fn init(device: mtl.Device) !Pipes {
        return initWithCaps(device, default_x_elems, default_y_elems, default_moe_slots, default_moe_inter);
    }

    pub fn initWithCaps(device: mtl.Device, x_elems: usize, y_elems: usize, moe_slots: u32, moe_inter: usize) !Pipes {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();

        var h = std.hash.Wyhash.init(0x4E415851);
        h.update(ks.sioq.lane);
        h.update(ks.sioq.int8_p3);
        h.update(ks.sioq.bridge);
        h.update(ks.sioq.kv_sysk);

        const lane_lib = try compileLibrary(device, ks.sioq.lane);
        defer lane_lib.deinit();
        const p3_lib = try compileLibrary(device, ks.sioq.int8_p3);
        defer p3_lib.deinit();
        const br_lib = try compileLibrary(device, ks.sioq.bridge);
        defer br_lib.deinit();
        const kv_lib = try compileLibrary(device, ks.sioq.kv_sysk);
        defer kv_lib.deinit();

        const tms = [3]u32{ 1, 2, 4 };
        var p: Pipes = undefined;
        var built_count: usize = 0;
        var built: [256]mtl.Pipeline = undefined;
        errdefer for (built[0..built_count]) |pl| pl.deinit();

        const add = struct {
            fn f(dev: mtl.Device, lib: mtl.Library, name: []const u8, tm: u32, arr: *[256]mtl.Pipeline, cnt: *usize) !mtl.Pipeline {
                const pl = try initPipelineTm(dev, lib, name, tm);
                arr[cnt.*] = pl;
                cnt.* += 1;
                return pl;
            }
        }.f;

        inline for (rate_names, 0..) |rn, ri| {
            for (tms, 0..) |tm, ti| {
                p.ring128[ri][ti] = try add(device, lane_lib, "sioq_lane_ring128_" ++ rn, tm, &built, &built_count);
                p.open_seg[ri][ti] = try add(device, lane_lib, "sioq_lane_open_" ++ rn, tm, &built, &built_count);
            }
            p.moe_ring128[ri] = try add(device, lane_lib, "sioq_lane_moe_ring128_" ++ rn, 0, &built, &built_count);
            p.moe_open[ri] = try add(device, lane_lib, "sioq_lane_moe_open_" ++ rn, 0, &built, &built_count);
            p.moe_dual_ring128[ri] = try add(device, lane_lib, "sioq_lane_moe_dual_ring128_" ++ rn, 0, &built, &built_count);
            p.moe_dual_open[ri] = try add(device, lane_lib, "sioq_lane_moe_dual_open_" ++ rn, 0, &built, &built_count);
            p.moe_m64_ring128[ri] = try add(device, lane_lib, "sioq_lane_moe_m64_ring128_" ++ rn, 0, &built, &built_count);
            p.moe_m64_open[ri] = try add(device, lane_lib, "sioq_lane_moe_m64_open_" ++ rn, 0, &built, &built_count);
            p.moe_m64_dual_ring128[ri] = try add(device, lane_lib, "sioq_lane_moe_m64_dual_ring128_" ++ rn, 0, &built, &built_count);
            p.moe_m64_dual_open[ri] = try add(device, lane_lib, "sioq_lane_moe_m64_dual_open_" ++ rn, 0, &built, &built_count);
        }
        for (tms, 0..) |tm, i| {
            p.paired_gate_up[i] = try add(device, lane_lib, "sioq_lane_paired_gate_up", tm, &built, &built_count);
        }
        p.moe_m16_indirect = try add(device, lane_lib, "sioq_lane_moe_m16_indirect", 1, &built, &built_count);
        p.probe_cb_layout = try add(device, lane_lib, "sioq_probe_cb_layout", 0, &built, &built_count);
        p.rot_add_norm = try add(device, p3_lib, "sioq_fused_rot_add_norm", 0, &built, &built_count);

        p.bf16_rot_to_half = try add(device, br_lib, "sioq_bf16_rot_to_half", 0, &built, &built_count);
        p.bf16_rot2_to_half = try add(device, br_lib, "sioq_bf16_rot2_to_half", 0, &built, &built_count);
        p.f32_unrot_to_bf16 = try add(device, br_lib, "sioq_f32_unrot_to_bf16", 0, &built, &built_count);
        p.rot_swiglu_rot_half = try add(device, br_lib, "sioq_rot_swiglu_rot_half", 0, &built, &built_count);
        p.rot_swiglu_bf16 = try add(device, br_lib, "sioq_rot_swiglu_bf16", 0, &built, &built_count);
        p.rot_swiglu_scatter_bf16 = try add(device, br_lib, "sioq_rot_swiglu_scatter_bf16", 0, &built, &built_count);
        p.unrot_scatter_ye = try add(device, br_lib, "sioq_unrot_scatter_ye", 0, &built, &built_count);
        p.unrot_combine_branch = try add(device, br_lib, "sioq_unrot_combine_branch", 0, &built, &built_count);
        p.build_decode_jobs = try add(device, br_lib, "sioq_glm_build_decode_jobs", 0, &built, &built_count);
        p.build_sorted_jobs = try add(device, br_lib, "sioq_glm_build_sorted_jobs", 0, &built, &built_count);
        p.fp4h_dec_f32 = try add(device, br_lib, "sioq_glm_fp4h_dec_f32", 0, &built, &built_count);
        p.fp4h_dec_bf16 = try add(device, br_lib, "sioq_glm_fp4h_dec_bf16", 0, &built, &built_count);
        p.cert_xnorm = try add(device, br_lib, "sioq_glm_cert_xnorm", 0, &built, &built_count);
        p.cert_shortlist128 = try add(device, br_lib, "sioq_glm_cert_shortlist128", 0, &built, &built_count);
        p.cert_refine_q8g64 = try add(device, br_lib, "sioq_glm_cert_refine_q8g64", 0, &built, &built_count);
        p.cert_decide = try add(device, br_lib, "sioq_glm_cert_decide", 0, &built, &built_count);
        p.cert_fallback_q8g64 = try add(device, br_lib, "sioq_glm_cert_fallback_q8g64", 0, &built, &built_count);
        p.cert_scatter_fb = try add(device, br_lib, "sioq_glm_cert_scatter_fb", 0, &built, &built_count);

        p.attn_sysk_stage1 = try add(device, kv_lib, "sioq_attn_sysk_stage1", 0, &built, &built_count);
        p.attn_sysk_stage2 = try add(device, kv_lib, "sioq_attn_sysk_stage2_merge", 0, &built, &built_count);
        p.attn_k8v16_decode = try add(device, kv_lib, "sioq_attn_k8v16_decode", 0, &built, &built_count);
        p.attn_k4v8_decode = try add(device, kv_lib, "sioq_attn_k4v8_decode", 0, &built, &built_count);
        p.attn_fp16_decode = try add(device, kv_lib, "sioq_attn_fp16_decode", 0, &built, &built_count);

        const priv = mtl.ResourceOptions.private;
        const inter_elems = @as(usize, moe_slots) * moe_inter;
        p.x_half_buf = try device.buffer(x_elems * 2, priv);
        errdefer p.x_half_buf.deinit();
        p.x_up_half_buf = try device.buffer(x_elems * 2, priv);
        errdefer p.x_up_half_buf.deinit();
        p.y_f32_buf = try device.buffer(y_elems * 4, priv);
        errdefer p.y_f32_buf.deinit();
        p.gate_f32_buf = try device.buffer(inter_elems * 4, priv);
        errdefer p.gate_f32_buf.deinit();
        p.up_f32_buf = try device.buffer(inter_elems * 4, priv);
        errdefer p.up_f32_buf.deinit();
        p.act_half_buf = try device.buffer(inter_elems * 2, priv);
        errdefer p.act_half_buf.deinit();
        p.jobs_buf = try device.buffer(@as(usize, 8192) * @sizeOf(MoeJob), priv);
        errdefer p.jobs_buf.deinit();
        p.grouped_rows_buf = try device.buffer(@as(usize, moe_slots) * 4, priv);
        errdefer p.grouped_rows_buf.deinit();
        p.grouped_wts_buf = try device.buffer(@as(usize, moe_slots) * 4, priv);
        errdefer p.grouped_wts_buf.deinit();
        p.grouped_picks_buf = try device.buffer(@as(usize, moe_slots) * 4, priv);
        errdefer p.grouped_picks_buf.deinit();
        p.pick_to_assign_buf = try device.buffer(@max(@as(usize, moe_slots), 512) * 4, priv);
        errdefer p.pick_to_assign_buf.deinit();
        p.indirect_buf = try device.buffer(256, priv);
        errdefer p.indirect_buf.deinit();
        p.open_seeds_dummy = try device.buffer(256, priv);
        errdefer p.open_seeds_dummy.deinit();
        p.cert_meta_buf = try device.buffer(cert_meta_bytes, mtl.ResourceOptions.shared);
        errdefer p.cert_meta_buf.deinit();
        @memset(p.cert_meta_buf.contents()[0..cert_meta_bytes], 0);

        p.x_half_elems = x_elems;
        p.y_f32_elems = y_elems;
        p.moe_slot_cap = moe_slots;
        p.moe_inter_elems = inter_elems;
        p.hash = h.final();
        return p;
    }

    pub fn appendBuffers(self: *const Pipes, gpa: std.mem.Allocator, list: *std.ArrayList(mtl.Buffer)) !void {
        try list.appendSlice(gpa, &.{
            self.x_half_buf,
            self.x_up_half_buf,
            self.y_f32_buf,
            self.gate_f32_buf,
            self.up_f32_buf,
            self.act_half_buf,
            self.jobs_buf,
            self.grouped_rows_buf,
            self.grouped_wts_buf,
            self.grouped_picks_buf,
            self.pick_to_assign_buf,
            self.indirect_buf,
            self.open_seeds_dummy,
            self.cert_meta_buf,
        });
    }

    pub fn deinit(self: *Pipes) void {
        const stats: [*]const u32 = @ptrCast(@alignCast(self.cert_meta_buf.contents() + cert_off_stats));
        const n_cert = stats[1];
        const n_fb = stats[2];
        const r_cert = stats[4];
        const r_fb = stats[5];
        if (!@import("builtin").is_test and (n_cert + n_fb > 0)) {
            const wpct = 100.0 * @as(f64, @floatFromInt(n_cert)) / @as(f64, @floatFromInt(n_cert + n_fb));
            const rpct = if (r_cert + r_fb > 0) 100.0 * @as(f64, @floatFromInt(r_cert)) / @as(f64, @floatFromInt(r_cert + r_fb)) else 0.0;
            std.log.info("glm cert_head: windows {d}/{d} ({d:.2}%) | rows {d}/{d} ({d:.2}% certified)", .{ n_cert, n_cert + n_fb, wpct, r_cert, r_cert + r_fb, rpct });
        }
        for (&self.ring128) |*arr| for (arr) |pl| pl.deinit();
        for (&self.open_seg) |*arr| for (arr) |pl| pl.deinit();
        for (self.moe_ring128) |pl| pl.deinit();
        for (self.moe_open) |pl| pl.deinit();
        for (self.moe_dual_ring128) |pl| pl.deinit();
        for (self.moe_dual_open) |pl| pl.deinit();
        for (self.moe_m64_ring128) |pl| pl.deinit();
        for (self.moe_m64_open) |pl| pl.deinit();
        for (self.moe_m64_dual_ring128) |pl| pl.deinit();
        for (self.moe_m64_dual_open) |pl| pl.deinit();
        for (self.paired_gate_up) |pl| pl.deinit();
        self.moe_m16_indirect.deinit();
        self.probe_cb_layout.deinit();
        self.rot_add_norm.deinit();
        self.bf16_rot_to_half.deinit();
        self.bf16_rot2_to_half.deinit();
        self.f32_unrot_to_bf16.deinit();
        self.rot_swiglu_rot_half.deinit();
        self.rot_swiglu_bf16.deinit();
        self.rot_swiglu_scatter_bf16.deinit();
        self.unrot_scatter_ye.deinit();
        self.unrot_combine_branch.deinit();
        self.build_decode_jobs.deinit();
        self.build_sorted_jobs.deinit();
        self.fp4h_dec_f32.deinit();
        self.fp4h_dec_bf16.deinit();
        self.cert_xnorm.deinit();
        self.cert_shortlist128.deinit();
        self.cert_refine_q8g64.deinit();
        self.cert_decide.deinit();
        self.cert_fallback_q8g64.deinit();
        self.cert_scatter_fb.deinit();
        self.attn_sysk_stage1.deinit();
        self.attn_sysk_stage2.deinit();
        self.attn_k8v16_decode.deinit();
        self.attn_k4v8_decode.deinit();
        self.attn_fp16_decode.deinit();
        self.x_half_buf.deinit();
        self.x_up_half_buf.deinit();
        self.y_f32_buf.deinit();
        self.gate_f32_buf.deinit();
        self.up_f32_buf.deinit();
        self.act_half_buf.deinit();
        self.jobs_buf.deinit();
        self.grouped_rows_buf.deinit();
        self.grouped_wts_buf.deinit();
        self.grouped_picks_buf.deinit();
        self.pick_to_assign_buf.deinit();
        self.indirect_buf.deinit();
        self.open_seeds_dummy.deinit();
        self.cert_meta_buf.deinit();
    }
};

test "SIOQ GLM ABI structs, TM selection, and P9 adaptive r_verify match Metal 4.1 contract" {
    try std.testing.expectEqual(@as(usize, 48), @sizeOf(GemmParams));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(MoeJob));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(RotAddNormParams));
    try std.testing.expectEqual(@as(usize, 48), @sizeOf(RotBridgeArgs));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(JobBridgeArgs));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(AttnParams));
    try std.testing.expectEqualStrings("sioq5", format);
    try std.testing.expectEqual(@as(u32, 1), Pipes.tmValue(1));
    try std.testing.expectEqual(@as(u32, 1), Pipes.tmValue(16));
    try std.testing.expectEqual(@as(u32, 2), Pipes.tmValue(24));
    try std.testing.expectEqual(@as(u32, 4), Pipes.tmValue(64));
    try std.testing.expectEqual(@as(u32, 16), rVerify(1));
    try std.testing.expectEqual(@as(u32, 4), rVerify(4));
    try std.testing.expectEqual(@as(u32, 1), rVerify(16));
}
