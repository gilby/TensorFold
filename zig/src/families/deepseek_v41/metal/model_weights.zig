//! The whole release checkpoint for one Mac: every layer and the top tensors over mapped shards in one residency set.
const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const weights = @import("weights.zig");
const mapped = @import("mapped.zig");
const forward = @import("forward.zig");
const sioq_weights = @import("sioq_weights.zig");
const tfq5_dsv41 = @import("tfq5_dsv41.zig");
const fitq_dsv41 = @import("fitq_dsv41.zig");
const sioq_ops = @import("sioq_ops.zig");
const dspark_head = @import("dspark_head.zig");

pub const Map = mapped.Map;

/// What loading kept resident and how: shard bytes wrapped in place, bytes copied into arenas.
pub const Report = struct {
    shards: u32,
    /// whole-page bytes of the shard buffers in the residency set
    shard_bytes: u64,
    zero_copy_tensors: u64,
    zero_copy_bytes: u64,
    refused_tensors: u64,
    refused_bytes: u64,
    /// the layers' and top's own buffers: converted tensors, refused copies, the expert address tables
    arena_bytes: u64,

    pub fn resident(r: Report) u64 {
        return r.shard_bytes + r.arena_bytes;
    }
};

pub const Model = struct {
    a: std.mem.Allocator,
    map: Map,
    top: weights.Top,
    layers: []weights.Layer,
    /// null when the weights exceed the load limit: they are then not kept wired between requests
    resident: ?mtl.resident.Resident,
    /// Optional SIOQ v5 zero-copy shard pack (owned here when loaded via `loadWithSioq`).
    sioq_pack: ?sioq_weights.Pack = null,
    /// Optional direct TFQ5 v5 (`.tffp5`) zero-copy shard pack.
    tfq5_pack: ?tfq5_dsv41.Pack = null,
    /// Optional direct FITQ v1.0 (`.fitq`) zero-copy container pack.
    fitq_pack: ?fitq_dsv41.Pack = null,
    /// Optional pre-converted int8 dense weight shadow for `--prompt-precision int8` (`~6.48 GiB`, allocated only when opted in).
    a8_buf: ?mtl.Buffer = null,

    /// Maps the shards `pack` holds and loads every layer; `limit` bounds the residency set (null: 70% of RAM).
    pub fn load(a: std.mem.Allocator, io: std.Io, device: mtl.Device, queue: mtl.Queue, pack: *const host.pack.Pack, c: *const host.config.Config, limit: ?u64) !*Model {
        return loadWithSioq(a, io, device, queue, pack, c, limit, null);
    }

    /// As `load`, additionally opening a SIOQ v5 multi-shard container from `sioq_dir` (when non-null),
    /// attaching `sioq_weights.Layer` views to every backbone layer, and holding its shards resident.
    pub fn loadWithSioq(
        a: std.mem.Allocator,
        io: std.Io,
        device: mtl.Device,
        queue: mtl.Queue,
        pack: *const host.pack.Pack,
        c: *const host.config.Config,
        limit: ?u64,
        sioq_dir: ?[]const u8,
    ) !*Model {
        const m = try a.create(Model);
        errdefer a.destroy(m);
        m.a = a;
        m.sioq_pack = null;
        m.tfq5_pack = null;
        m.fitq_pack = null;
        m.a8_buf = null;
        if (sioq_dir) |nd| {
            if (c.format == .sioq5 and sioq_weights.Pack.hasPack(nd)) {
                m.sioq_pack = try sioq_weights.Pack.open(a, device, nd);
            } else if (c.format == .tfq5 and tfq5_dsv41.Pack.hasPack(nd)) {
                m.tfq5_pack = try tfq5_dsv41.Pack.open(a, io, device, nd, c.layers, c.experts, c.hidden, c.expert_width);
            } else if (c.format == .fitq and fitq_dsv41.Pack.hasPack(nd)) {
                m.fitq_pack = try fitq_dsv41.Pack.open(a, device, nd, c.layers, c.experts, c.hidden, c.expert_width);
            }
        }
        errdefer if (m.sioq_pack) |*np| np.deinit();
        errdefer if (m.tfq5_pack) |*tp| tp.deinit();
        errdefer if (m.fitq_pack) |*fp| fp.deinit();
        const has_ext_pack = m.sioq_pack != null or m.tfq5_pack != null or m.fitq_pack != null;
        m.map = try Map.openOpts(a, device, pack, has_ext_pack);
        errdefer m.map.deinit();
        m.layers = try a.alloc(weights.Layer, c.layers);
        errdefer a.free(m.layers);
        var made: usize = 0;
        errdefer for (m.layers[0..made]) |*l| l.deinit();
        const np_ptr: ?*const sioq_weights.Pack = if (m.sioq_pack) |*np| np else null;
        const tp_ptr: ?*const tfq5_dsv41.Pack = if (m.tfq5_pack) |*tp| tp else null;
        const fp_ptr: ?*const fitq_dsv41.Pack = if (m.fitq_pack) |*fp| fp else null;
        for (m.layers, 0..) |*l, i| {
            l.* = try weights.loadFromWithExt(a, io, device, pack, c, @intCast(i), &m.map, np_ptr, tp_ptr, fp_ptr);
            made += 1;
        }
        m.top = try weights.loadTopFrom(a, io, device, pack, c, &m.map);
        errdefer m.top.deinit();
        if ((c.format == .sioq5 or c.format == .tfq5 or c.format == .fitq) and c.vocab % 32 == 0 and c.hidden % 32 == 0) {
            const use_fp4 = if (std.c.getenv("TF_DSV41_CERT_FP4")) |v| v[0] != '0' else false;
            var loaded_v6_i8h = false;
            if (!use_fp4) {
                if (m.sioq_pack) |*np| {
                    if (np.container.findTensor("lm_head.i8h")) |desc| {
                        if (desc.tier == @intFromEnum(sioq_weights.fmt.Tier.i8_head) and
                            desc.rows == c.vocab and desc.cols == c.hidden and
                            desc.data_bytes == @as(u64, c.vocab) * c.hidden and
                            desc.scale_bytes == @as(u64, c.vocab) * (c.hidden / 32) * 2 and
                            desc.aux_bytes == @as(u64, c.vocab) * 4)
                        {
                            const v = np.viewOf(desc);
                            m.top.fp4_buf = null; // zero-copy backed by np.shard_bufs[desc.shard_index]
                            m.top.fp4_w = v.data;
                            m.top.fp4_s = v.scales;
                            m.top.fp4_err = v.aux.?;
                            m.top.cert_is_i8 = true;
                            loaded_v6_i8h = true;
                            std.log.info("dsv41 metal: zero-copy loaded SIOQ v0.6 lm_head.i8h from shard {d} ({d} MiB)", .{
                                desc.shard_index,
                                (desc.data_bytes + desc.scale_bytes + desc.aux_bytes) >> 20,
                            });
                        }
                    }
                }
            }
            if (use_fp4) {
                if (m.sioq_pack) |*np| {
                    if (np.container.findTensor("lm_head.fp4h")) |desc| {
                        if (desc.tier == @intFromEnum(sioq_weights.fmt.Tier.fp4_head) and
                            desc.rows == c.vocab and desc.cols == c.hidden and
                            desc.data_bytes == @as(u64, c.vocab) * (c.hidden / 2) and
                            desc.scale_bytes == @as(u64, c.vocab) * (c.hidden / 32) * 2 and
                            desc.aux_bytes == @as(u64, c.vocab) * 4)
                        {
                            const v = np.viewOf(desc);
                            m.top.fp4_buf = null; // zero-copy backed by np.shard_bufs[desc.shard_index]
                            m.top.fp4_w = v.data;
                            m.top.fp4_s = v.scales;
                            m.top.fp4_err = v.aux.?;
                            m.top.cert_is_i8 = false;
                            loaded_v6_i8h = true;
                            std.log.info("dsv41 metal: zero-copy loaded SIOQ v0.6.2 lm_head.fp4h from shard {d} ({d} MiB)", .{
                                desc.shard_index,
                                (desc.data_bytes + desc.scale_bytes + desc.aux_bytes) >> 20,
                            });
                        }
                    }
                }
            }
            if (!loaded_v6_i8h) {
                const head_elems = @as(usize, c.vocab) * c.hidden;
                const head_src: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, (m.top.head.buf.contents() + m.top.head.off)[0 .. head_elems * 2]));
                const fh = if (use_fp4)
                    try dspark_head.initFp4FromBf16(device, head_src, c.vocab, c.hidden)
                else
                    try dspark_head.initI8FromBf16(device, head_src, c.vocab, c.hidden);
                m.top.fp4_buf = fh.buf;
                m.top.fp4_w = fh.w;
                m.top.fp4_s = fh.s;
                m.top.fp4_err = fh.err_l2;
                m.top.cert_is_i8 = !use_fp4;
            }
        }
        var bufs: std.ArrayList(mtl.Buffer) = .empty;
        defer bufs.deinit(a);
        try m.map.buffers(a, &bufs);
        if (m.sioq_pack) |*np| {
            const nvme_engram = np.plan.engram_mode == .nvme_tans_qd8;
            for (np.shard_bufs, 0..) |sb, si| {
                if (nvme_engram) {
                    var has_non_engram = false;
                    for (np.container.descs) |d| {
                        if (d.shard_index == si and d.tier != @intFromEnum(sioq_weights.fmt.Tier.engram_tans_fp8)) {
                            has_non_engram = true;
                            break;
                        }
                    }
                    if (!has_non_engram) continue;
                }
                try bufs.append(a, sb);
            }
        }
        if (m.tfq5_pack) |*tp| try tp.appendBuffers(a, &bufs);
        if (m.fitq_pack) |*fp| try fp.appendBuffers(a, &bufs);
        for (m.layers) |l| try bufs.appendSlice(a, &.{ l.arena, l.table });
        try bufs.append(a, m.top.arena);
        if (m.top.fp4_buf) |fb| try bufs.append(a, fb);
        m.resident = try mtl.resident.Resident.holdUnder(a, io, device, queue, bufs.items, "dsv41 weights", limit);
        return m;
    }

    /// One-time GPU conversion of all dense FP8 weights to pre-converted `int8` shadow (~15 ms on M5 Ultra -> 292 TFLOPS A8 prefill!).
    pub fn prepareA8(m: *Model, device: mtl.Device, queue: mtl.Queue, nx: *const sioq_ops.Pipelines) !void {
        if (m.a8_buf != null) return;
        const F = struct {
            fn bytes(w: weights.Fp8) usize {
                return std.mem.alignForward(usize, @as(usize, w.k) * w.n, 256);
            }
        };
        var total: usize = 0;
        for (m.layers) |*l| {
            total += F.bytes(l.wkv) + F.bytes(l.wq_a) + F.bytes(l.wq_b) + F.bytes(l.wo_a) + F.bytes(l.wo_b);
            if (l.ix_wq_b) |ixw| total += F.bytes(ixw);
            for (l.shared) |sh| total += F.bytes(sh);
            if (l.engram) |eng| total += F.bytes(eng.wkv);
        }
        if (total == 0) return;
        const buf = try device.buffer(total, mtl.ResourceOptions.private);
        errdefer buf.deinit();
        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        var off: usize = 0;
        const bindOne = struct {
            fn go(p: *const sioq_ops.Pipelines, e: mtl.ComputeEncoder, b: mtl.Buffer, o: *usize, fp: *weights.Fp8) void {
                const sz = @as(usize, fp.k) * fp.n;
                const dst: weights.Ref = .{ .buf = b, .off = o.* };
                fp.w_i8 = dst;
                sioq_ops.encodeL0Fp8ToI8Convert(p, e, fp.w, dst, sz);
                o.* += std.mem.alignForward(usize, sz, 256);
            }
        }.go;
        for (m.layers) |*l| {
            bindOne(nx, enc, buf, &off, &l.wkv);
            bindOne(nx, enc, buf, &off, &l.wq_a);
            bindOne(nx, enc, buf, &off, &l.wq_b);
            bindOne(nx, enc, buf, &off, &l.wo_a);
            bindOne(nx, enc, buf, &off, &l.wo_b);
            if (l.ix_wq_b) |*ixw| bindOne(nx, enc, buf, &off, ixw);
            for (&l.shared) |*sh| bindOne(nx, enc, buf, &off, sh);
            if (l.engram) |*eng| bindOne(nx, enc, buf, &off, &eng.wkv);
        }
        enc.end();
        cb.commit();
        cb.wait();
        m.a8_buf = buf;
        if (m.resident) |*r| r.addNow(&.{buf});
        std.log.info("dsv41 metal: pre-converted {d} MiB dense FP8 weights -> wired int8 shadow for A8 prefill", .{total >> 20});
    }

    /// Releases the residency set, the layers' and top's buffers, then the mapping.
    pub fn deinit(m: *Model) void {
        if (m.resident) |*r| r.deinit();
        if (m.a8_buf) |ab| ab.deinit();
        for (m.layers) |*l| l.deinit();
        m.top.deinit();
        m.map.deinit();
        if (m.sioq_pack) |*np| np.deinit();
        if (m.tfq5_pack) |*tp| tp.deinit();
        if (m.fitq_pack) |*fp| fp.deinit();
        m.a.free(m.layers);
        m.a.destroy(m);
    }

    /// The forward's view of the weights.
    pub fn view(m: *const Model) forward.Model {
        return .{ .top = &m.top, .layers = m.layers };
    }

    pub fn report(m: *const Model) Report {
        const s = m.map.stats;
        var arena: u64 = m.top.arena.length();
        for (m.layers) |l| arena += l.arena.length() + l.table.length();
        var sioq_shards: u32 = 0;
        var sioq_bytes: u64 = 0;
        if (m.sioq_pack) |*np| {
            sioq_shards += @intCast(np.shard_bufs.len);
            sioq_bytes += np.container.totalBytes();
        }
        if (m.tfq5_pack) |*tp| {
            sioq_shards += tp.num_shards;
            sioq_bytes += tp.total_bytes;
        }
        if (m.fitq_pack) |*fp| {
            sioq_shards += 1;
            sioq_bytes += fp.total_bytes;
        }
        return .{
            .shards = s.shards + sioq_shards,
            .shard_bytes = s.wired + sioq_bytes,
            .zero_copy_tensors = s.tensors,
            .zero_copy_bytes = s.bytes + sioq_bytes,
            .refused_tensors = s.refused,
            .refused_bytes = s.refused_bytes,
            .arena_bytes = arena,
        };
    }
};
